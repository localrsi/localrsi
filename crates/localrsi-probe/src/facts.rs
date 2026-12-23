//! Turns raw platform output into a [`HardwareProfile`]. No I/O: tests feed it fixtures.

use localrsi_types::{error::ProbeError, hardware::*, schema};
use serde_json::Value;

use crate::cgroup;

const GIB: u64 = 1 << 30;

/// The `sysctl` names behind the macOS part of a profile.
pub const SYSCTL_NAMES: [&str; 10] = [
    "kern.osproductversion",
    "hw.memsize",
    "hw.optional.arm64",
    "hw.physicalcpu",
    "machdep.cpu.brand_string",
    "iogpu.wired_limit_mb",
    "hw.perflevel0.name",
    "hw.perflevel0.physicalcpu",
    "hw.perflevel1.name",
    "hw.perflevel1.physicalcpu",
];

/// What the platform said. `None` means the source is absent or failed.
#[derive(Debug, Clone, Default)]
pub struct RawFacts {
    /// `std::env::consts::OS` and `ARCH`.
    pub os: String,
    pub arch: String,
    /// Fallbacks from `sysinfo`.
    pub os_version: Option<String>,
    pub ram_bytes: Option<u64>,
    pub physical_cores: Option<u32>,
    /// `sysctl` with [`SYSCTL_NAMES`].
    pub sysctl: Option<String>,
    /// `system_profiler -json SPThunderboltDataType SPDisplaysDataType`.
    pub profiler: Option<String>,
    /// Metal's `recommendedMaxWorkingSetSize`.
    pub metal_working_set: Option<u64>,
    /// `df -Pk` of the working directory.
    pub df: Option<String>,
    /// `/proc/meminfo`.
    pub meminfo: Option<String>,
    /// The limit files of the control groups this process is in.
    pub memory_limits: Vec<String>,
    /// `/sys/devices/cpu_atom/cpus`: the efficiency cores of a hybrid x86 CPU.
    pub efficiency_cpus: Option<String>,
    /// `nvidia-smi` with [`NVIDIA_QUERY`].
    pub nvidia_smi: Option<String>,
    /// `ibv_devices`.
    pub ibv_devices: Option<String>,
    /// `rdma_ctl status`.
    pub rdma_ctl: Option<String>,
    pub backends: Vec<BackendInstall>,
}

pub const NVIDIA_QUERY: [&str; 2] = [
    "--query-gpu=name,memory.total,memory.free,driver_version",
    "--format=csv,noheader,nounits",
];

fn unavailable(fact: &str, reason: &str) -> ProbeError {
    ProbeError::Unavailable {
        fact: fact.to_owned(),
        reason: reason.to_owned(),
    }
}

impl RawFacts {
    /// Fails only without RAM or disk figures, which every machine has.
    ///
    /// `ram_bytes` is what this process may use: in a container with a memory limit, the limit
    /// and not the RAM of the host, which would make every plan too large (P2-L18).
    pub fn profile(self) -> Result<HardwareProfile, ProbeError> {
        let ram_bytes = self
            .sysctl("hw.memsize")
            .and_then(|text| text.parse().ok())
            .or_else(|| self.meminfo.as_deref().and_then(total_memory))
            .or(self.ram_bytes)
            .filter(|bytes| *bytes > 0)
            .ok_or_else(|| unavailable("ram", "the system reports no memory size"))?;
        let limit = cgroup::smallest_limit(self.memory_limits.iter().map(String::as_str));
        let ram_bytes = limit.map_or(ram_bytes, |limit| limit.min(ram_bytes));
        let free_disk_bytes = self
            .df
            .as_deref()
            .and_then(free_disk)
            .ok_or_else(|| unavailable("free disk", "`df` gave no usable answer"))?;
        let (performance_cores, efficiency_cores) = self.cores();
        let (accelerator, gpu_ceiling) = self.gpu(ram_bytes);
        let os_version = self
            .sysctl("kern.osproductversion")
            .map(str::to_owned)
            .or_else(|| self.os_version.clone())
            .unwrap_or_else(|| "unknown".to_owned());
        let rdma = self.rdma(&os_version);
        Ok(HardwareProfile {
            schema_version: schema::HARDWARE_PROFILE,
            os: self.os,
            os_version,
            arch: self.arch,
            performance_cores,
            efficiency_cores,
            ram_bytes,
            free_disk_bytes,
            accelerator,
            gpu_ceiling,
            rdma,
            backends: self.backends,
        })
    }

    /// The value in a `name: value` line. A name this machine lacks has no line.
    fn sysctl(&self, name: &str) -> Option<&str> {
        self.sysctl.as_deref()?.lines().find_map(|line| {
            let (key, value) = line.split_once(':')?;
            (key == name).then(|| value.trim())
        })
    }

    fn sysctl_number(&self, name: &str) -> Option<u32> {
        self.sysctl(name)?.parse().ok()
    }

    fn cores(&self) -> (u32, u32) {
        let mut fast = 0;
        let mut efficient = 0;
        for level in ["hw.perflevel0", "hw.perflevel1"] {
            let count = self
                .sysctl_number(&format!("{level}.physicalcpu"))
                .unwrap_or(0);
            if self.sysctl(&format!("{level}.name")) == Some("Efficiency") {
                efficient += count;
            } else {
                fast += count;
            }
        }
        if fast + efficient > 0 {
            return (fast, efficient);
        }
        let all = self
            .sysctl_number("hw.physicalcpu")
            .or(self.physical_cores)
            .unwrap_or(1)
            .max(1);
        let efficient = self.efficiency_cpus.as_deref().map_or(0, count_cpus);
        // Fewer than all: an inconsistent answer must not leave a machine without fast cores.
        let efficient = if efficient < all { efficient } else { 0 };
        (all - efficient, efficient)
    }

    fn gpu(&self, ram: u64) -> (Accelerator, Option<MemoryCeiling>) {
        if self.sysctl("hw.optional.arm64") == Some("1") {
            let accelerator = Accelerator::AppleGpu {
                chip: self
                    .sysctl("machdep.cpu.brand_string")
                    .unwrap_or("Apple Silicon")
                    .to_owned(),
                gpu_cores: self
                    .profiler
                    .as_deref()
                    .and_then(gpu_cores)
                    .unwrap_or_default(),
            };
            return (accelerator, Some(self.metal_ceiling(ram)));
        }
        self.nvidia_smi
            .as_deref()
            .and_then(|text| nvidia(text, ram))
            .map_or((Accelerator::None, None), |(gpu, ceiling)| {
                (gpu, Some(ceiling))
            })
    }

    /// A limit the user set wins, because the kernel enforces it. Then Metal's own figure. Then
    /// an estimate, labeled as one.
    fn metal_ceiling(&self, ram: u64) -> MemoryCeiling {
        let limit = self
            .sysctl("iogpu.wired_limit_mb")
            .and_then(|text| text.parse::<u64>().ok())
            .filter(|mib| *mib > 0)
            .map(|mib| mib.saturating_mul(1 << 20));
        match limit.or(self.metal_working_set).filter(|bytes| *bytes > 0) {
            Some(bytes) => MemoryCeiling {
                bytes: bytes.min(ram),
                measured: true,
            },
            None => estimated_metal_ceiling(ram),
        }
    }

    fn rdma(&self, os_version: &str) -> RdmaStatus {
        let is_mac = self.os == "macos";
        let generation = self
            .profiler
            .as_deref()
            .and_then(thunderbolt_generation)
            .unwrap_or(0);
        let os_supported = is_mac && version_at_least(os_version, (26, 2));
        let devices = self.ibv_devices.as_deref().map(rdma_devices);
        let enabled = devices.as_ref().map(|devices| {
            self.rdma_ctl
                .as_deref()
                .map_or(!devices.is_empty(), |status| status.trim() == "enabled")
        });
        let mut blockers = vec![];
        if is_mac {
            match generation {
                5.. => {}
                0 => blockers.push("needs Thunderbolt 5, no Thunderbolt port found".to_owned()),
                other => blockers.push(format!("needs Thunderbolt 5, found Thunderbolt {other}")),
            }
            if !os_supported {
                blockers.push(format!("needs macOS 26.2 or later, found {os_version}"));
            }
            if enabled != Some(true) {
                blockers.push(
                    "RDMA is off: turn it on in Settings, or with `rdma_ctl enable` in macOS \
                     Recovery"
                        .to_owned(),
                );
            }
        } else {
            blockers.push("needs a Mac with Thunderbolt 5".to_owned());
        }
        RdmaStatus {
            thunderbolt_generation: generation,
            os_supported,
            enabled,
            devices: devices.unwrap_or_default(),
            blockers,
        }
    }
}

/// PRD §3.1: 0.74 of RAM was measured at 18 GB. Sources conflict below 64 GB, so the lower
/// fraction counts there.
#[must_use]
pub fn estimated_metal_ceiling(ram: u64) -> MemoryCeiling {
    let percent = if ram == 18 * GIB {
        74
    } else if ram < 64 * GIB {
        66
    } else {
        75
    };
    MemoryCeiling {
        bytes: ram / 100 * percent,
        measured: false,
    }
}

fn total_memory(meminfo: &str) -> Option<u64> {
    let line = meminfo.lines().find(|line| line.starts_with("MemTotal:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    kib.checked_mul(1024)
}

/// The `Available` column of `df -Pk`. The file system name may contain spaces, so count from
/// the percentage.
pub(crate) fn free_disk(df: &str) -> Option<u64> {
    let columns: Vec<&str> = df.lines().nth(1)?.split_whitespace().collect();
    let used = columns
        .iter()
        .position(|column| column.strip_suffix('%').is_some_and(is_number))?;
    let kib: u64 = columns.get(used.checked_sub(1)?)?.parse().ok()?;
    kib.checked_mul(1024)
}

fn is_number(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit())
}

/// Length of a CPU list such as `16-23,30`.
fn count_cpus(list: &str) -> u32 {
    list.trim()
        .split(',')
        .filter_map(|range| {
            let (first, last) = range.split_once('-').unwrap_or((range, range));
            let (first, last): (u32, u32) = (first.parse().ok()?, last.parse().ok()?);
            last.checked_sub(first)?.checked_add(1)
        })
        .fold(0, u32::saturating_add)
}

/// The cards of the model with the most free memory. The ceiling is per device, so it is the
/// smallest of the group.
fn nvidia(text: &str, ram: u64) -> Option<(Accelerator, MemoryCeiling)> {
    struct Card<'a> {
        name: &'a str,
        driver: &'a str,
        ceiling: MemoryCeiling,
    }
    let mib = |text: &str| Some(text.parse::<u64>().ok()?.saturating_mul(1 << 20));
    let cards: Vec<Card> = text
        .lines()
        .filter_map(|line| {
            let mut columns = line.split(',').map(str::trim);
            let (name, total, free, driver) = (
                columns.next()?,
                columns.next()?,
                columns.next()?,
                columns.next()?,
            );
            let ceiling = match (mib(free), mib(total)) {
                (Some(bytes), _) => MemoryCeiling {
                    bytes,
                    measured: true,
                },
                (None, Some(total)) => MemoryCeiling {
                    bytes: total / 100 * 94,
                    measured: false,
                },
                // Boards that share RAM with the CPU report `[N/A]`.
                (None, None) => MemoryCeiling {
                    bytes: ram / 100 * 66,
                    measured: false,
                },
            };
            Some(Card {
                name,
                driver,
                ceiling,
            })
        })
        .collect();
    let best = cards.iter().max_by_key(|card| card.ceiling.bytes)?;
    let group = || cards.iter().filter(|card| card.name == best.name);
    let ceiling = group()
        .map(|card| card.ceiling)
        .min_by_key(|ceiling| ceiling.bytes)?;
    let accelerator = Accelerator::Nvidia {
        name: best.name.to_owned(),
        count: u32::try_from(group().count()).unwrap_or(u32::MAX),
        driver: best.driver.to_owned(),
    };
    Some((accelerator, ceiling))
}

fn profiler_items(json: &str, section: &str) -> Vec<Value> {
    let Ok(Value::Object(mut sections)) = serde_json::from_str(json) else {
        return vec![];
    };
    match sections.remove(section) {
        Some(Value::Array(items)) => items,
        _ => vec![],
    }
}

fn gpu_cores(profiler: &str) -> Option<u32> {
    profiler_items(profiler, "SPDisplaysDataType")
        .iter()
        .find_map(|gpu| gpu.get("sppci_cores")?.as_str()?.parse().ok())
}

/// From the speed of the fastest port of this Mac, not from its model name. Attached devices are
/// nested deeper and do not count.
fn thunderbolt_generation(profiler: &str) -> Option<u8> {
    profiler_items(profiler, "SPThunderboltDataType")
        .iter()
        .filter_map(Value::as_object)
        .flat_map(|bus| bus.values())
        .filter_map(|port| gigabits(port.get("current_speed_key")?.as_str()?))
        .max()
        .map(|speed| match speed {
            80.. => 5,
            40.. => 4,
            20.. => 2,
            _ => 1,
        })
}

/// `40` from `Up to 40 Gb/s`.
fn gigabits(text: &str) -> Option<u32> {
    let end = text.find("Gb/s")?;
    text[..end].split_whitespace().last()?.parse().ok()
}

/// First column of the table below the dashes.
fn rdma_devices(text: &str) -> Vec<String> {
    text.lines()
        .skip_while(|line| !line.trim_start().starts_with("---"))
        .skip(1)
        .filter_map(|line| line.split_whitespace().next())
        .map(str::to_owned)
        .collect()
}

fn version_at_least(version: &str, wanted: (u32, u32)) -> bool {
    let mut parts = version.split('.').map(|part| part.parse().unwrap_or(0));
    (parts.next().unwrap_or(0), parts.next().unwrap_or(0)) >= wanted
}
