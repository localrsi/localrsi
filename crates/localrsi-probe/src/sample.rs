//! Host values for the governor.

use std::{
    process::{Command, Stdio},
    sync::Mutex,
    time::{Duration, Instant},
};

use localrsi_types::hardware::{HostSample, ThermalState};
use sysinfo::{ProcessRefreshKind, ProcessesToUpdate, System};

/// Values that need a child process, which can take longer than a sample may.
#[derive(Debug, Clone, Copy, Default)]
struct SlowValues {
    free_disk_bytes: Option<u64>,
    thermal: Option<ThermalState>,
    on_battery: Option<bool>,
    battery_percent: Option<u8>,
}

struct Cache {
    values: SlowValues,
    started: Option<Instant>,
}

/// Age at which the next sample starts a refresh.
const REFRESH: Duration = Duration::from_secs(5);

static CACHE: Mutex<Cache> = Mutex::new(Cache {
    values: SlowValues {
        free_disk_bytes: None,
        thermal: None,
        on_battery: None,
        battery_percent: None,
    },
    started: None,
});

/// For [`HostPort::sample`](localrsi_types::hardware::HostPort::sample). Blocking, below 5 ms.
/// Values it cannot read are `None`.
///
/// Memory is read now. Disk, temperature and battery come from the last background refresh, so
/// they are `None` in the first sample of a process and at most a few seconds old after that.
#[must_use]
pub fn sample_host() -> HostSample {
    let slow = slow_values();
    let mut sample = HostSample {
        free_disk_bytes: slow.free_disk_bytes,
        thermal: slow.thermal,
        on_battery: slow.on_battery,
        battery_percent: slow.battery_percent,
        ..HostSample::default()
    };
    if let Ok(mut system) = System::new() {
        system.refresh_memory();
        sample.available_bytes = Some(system.available_memory());
        sample.swap_used_bytes = Some(system.used_swap());
        if let Ok(pid) = sysinfo::get_current_pid() {
            let memory = ProcessRefreshKind::nothing().with_memory();
            system.refresh_processes_specifics(ProcessesToUpdate::Some(&[pid]), true, memory);
            sample.rss_bytes = system.process(pid).map(sysinfo::Process::memory);
        }
    }
    sample
}

/// Resident set of process `pid` and of every live process whose parent chain leads to it, in
/// bytes, read by the operating system and not by the process itself. `None` when `pid` is not
/// running or cannot be read. Blocking, a few milliseconds: call it from `spawn_blocking`.
///
/// A supervisor uses this to enforce a memory ceiling on a child independently of what the child
/// reports about itself (`11e` section 4, 11c memory).
#[must_use]
pub fn process_tree_rss_bytes(pid: u32) -> Option<u64> {
    let mut system = System::new().ok()?;
    let memory = ProcessRefreshKind::nothing().with_memory();
    system.refresh_processes_specifics(ProcessesToUpdate::All, true, memory);
    let root = sysinfo::Pid::from_u32(pid);
    let mut total = system.process(root)?.memory();
    for (other, process) in system.processes() {
        if *other == root {
            continue;
        }
        let mut parent = process.parent();
        let mut hops = 0;
        while let Some(up) = parent {
            if up == root {
                total = total.saturating_add(process.memory());
                break;
            }
            hops += 1;
            if hops > 64 {
                break;
            }
            parent = system.process(up).and_then(sysinfo::Process::parent);
        }
    }
    Some(total)
}

/// The cached values. Starts a refresh when they are old, without waiting for it.
fn slow_values() -> SlowValues {
    let Ok(mut cache) = CACHE.lock() else {
        return SlowValues::default();
    };
    if cache.started.is_none_or(|start| start.elapsed() > REFRESH) {
        cache.started = Some(Instant::now());
        // Without a thread the values just stay as they are.
        let _ = std::thread::Builder::new()
            .name("host-sample".to_owned())
            .spawn(|| {
                let values = read_slow_values();
                if let Ok(mut cache) = CACHE.lock() {
                    cache.values = values;
                }
            });
    }
    cache.values
}

fn run(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program)
        .args(args)
        .env("LC_ALL", "C")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    String::from_utf8(output.stdout).ok()
}

fn read_slow_values() -> SlowValues {
    let free_disk_bytes = run("df", &["-Pk", "."]).and_then(|text| crate::facts::free_disk(&text));
    let (thermal, battery) = if cfg!(target_os = "macos") {
        let level = run(
            "/usr/bin/notifyutil",
            &["-g", "com.apple.system.thermalpressurelevel"],
        );
        let power = run("/usr/bin/pmset", &["-g", "batt"]);
        (
            level.and_then(|text| thermal_pressure(&text)),
            power.map(|text| macos_battery(&text)),
        )
    } else {
        (None, Some(linux_battery(&read_power_supplies())))
    };
    let (on_battery, battery_percent) = battery.unwrap_or_default();
    SlowValues {
        free_disk_bytes,
        thermal,
        on_battery,
        battery_percent,
    }
}

/// `OSThermalPressureLevel`: nominal, moderate, heavy, trapping, sleeping.
fn thermal_pressure(text: &str) -> Option<ThermalState> {
    match text.split_whitespace().nth(1)?.parse::<u32>().ok()? {
        0 => Some(ThermalState::Nominal),
        1 => Some(ThermalState::Fair),
        2 => Some(ThermalState::Serious),
        _ => Some(ThermalState::Critical),
    }
}

type Battery = (Option<bool>, Option<u8>);

/// `pmset -g batt`. A Mac without a battery reports AC power and no percentage.
fn macos_battery(text: &str) -> Battery {
    let on_battery = text
        .lines()
        .next()
        .filter(|line| line.contains("drawing from"))
        .map(|line| line.contains("'Battery Power'"));
    let percent = text.split_whitespace().find_map(|word| {
        let digits = word.trim_end_matches(';').strip_suffix('%')?;
        digits.parse().ok().filter(|percent| *percent <= 100)
    });
    (on_battery, percent)
}

struct PowerSupply {
    kind: String,
    status: String,
    capacity: Option<u8>,
}

fn read_power_supplies() -> Vec<PowerSupply> {
    let Ok(entries) = std::fs::read_dir("/sys/class/power_supply") else {
        return vec![];
    };
    entries
        .flatten()
        .map(|entry| {
            let read = |name: &str| {
                std::fs::read_to_string(entry.path().join(name))
                    .map(|text| text.trim().to_owned())
                    .unwrap_or_default()
            };
            // Mice and headsets have batteries too, with scope `Device`.
            let own = read("scope") != "Device";
            PowerSupply {
                kind: if own { read("type") } else { String::new() },
                status: read("status"),
                capacity: read("capacity").parse().ok(),
            }
        })
        .collect()
}

fn linux_battery(supplies: &[PowerSupply]) -> Battery {
    match supplies.iter().find(|supply| supply.kind == "Battery") {
        Some(battery) => (Some(battery.status == "Discharging"), battery.capacity),
        None => (Some(false), None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_resident_set_of_a_process_tree_is_read_from_outside() {
        let own = process_tree_rss_bytes(std::process::id()).unwrap();
        assert!(own > 1 << 20, "{own}");
        let mut child = Command::new("/bin/sleep").arg("5").spawn().unwrap();
        let with_child = process_tree_rss_bytes(std::process::id()).unwrap();
        let _ = child.kill();
        let _ = child.wait();
        assert!(with_child > 0);
        assert_eq!(process_tree_rss_bytes(u32::MAX - 7), None);
    }

    #[test]
    fn a_sample_has_the_memory_of_this_process() {
        let sample = sample_host();
        assert!(sample.rss_bytes.unwrap() > 1 << 20);
        assert!(sample.available_bytes.unwrap() > 0);
    }

    #[test]
    fn slow_values_arrive_after_the_first_sample() {
        let deadline = Instant::now() + Duration::from_secs(20);
        while sample_host().free_disk_bytes.is_none() {
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(20));
        }
        let sample = sample_host();
        assert!(sample.free_disk_bytes.unwrap() > 0 && sample.on_battery.is_some());
        assert_eq!(sample.thermal.is_some(), cfg!(target_os = "macos"));
    }

    #[test]
    fn thermal_pressure_levels() {
        let level = |n: &str| thermal_pressure(&format!("com.apple.system.x {n}\n"));
        assert_eq!(level("0"), Some(ThermalState::Nominal));
        assert_eq!(level("1"), Some(ThermalState::Fair));
        assert_eq!(level("2"), Some(ThermalState::Serious));
        assert_eq!(level("4"), Some(ThermalState::Critical));
        assert_eq!(level("x"), None);
        assert_eq!(thermal_pressure(""), None);
    }

    #[test]
    fn battery_states() {
        let laptop = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t18%; \
                      discharging; 0:34 remaining present: true\n";
        assert_eq!(macos_battery(laptop), (Some(true), Some(18)));
        let desktop = "Now drawing from 'AC Power'\n";
        assert_eq!(macos_battery(desktop), (Some(false), None));
        assert_eq!(macos_battery(""), (None, None));

        let supply = |kind: &str, status: &str| PowerSupply {
            kind: kind.into(),
            status: status.into(),
            capacity: Some(40),
        };
        let supplies = [supply("Mains", ""), supply("Battery", "Discharging")];
        assert_eq!(linux_battery(&supplies), (Some(true), Some(40)));
        assert_eq!(
            linux_battery(&[supply("Battery", "Charging")]),
            (Some(false), Some(40))
        );
        assert_eq!(linux_battery(&[]), (Some(false), None));
    }
}
