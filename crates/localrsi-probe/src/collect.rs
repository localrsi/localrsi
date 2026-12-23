//! Reads the platform. Everything here only gathers text; [`RawFacts`] interprets it.

use std::{ffi::OsStr, process::Stdio, time::Duration};

use sysinfo::System;
use tokio::{process::Command, task::spawn_blocking, time::timeout};

use crate::{
    backends, cgroup, disk,
    facts::{NVIDIA_QUERY, RawFacts, SYSCTL_NAMES},
    program::{NVIDIA_SMI, Paths, installed},
};

/// `system_profiler` takes 0.3 s on an idle Mac and several times that on a busy one.
const COMMAND_TIMEOUT: Duration = Duration::from_secs(10);

/// Standard output, even after a failure: `sysctl` prints what it knows and then fails for one
/// unknown name.
async fn run<A: AsRef<OsStr>>(program: &str, args: impl IntoIterator<Item = A>) -> Option<String> {
    let output = Command::new(program)
        .args(args)
        .env("LC_ALL", "C")
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .output();
    let output = timeout(COMMAND_TIMEOUT, output).await.ok()?.ok()?;
    String::from_utf8(output.stdout)
        .ok()
        .filter(|text| !text.trim().is_empty())
}

async fn on_macos<A: AsRef<OsStr>>(
    program: &str,
    args: impl IntoIterator<Item = A>,
) -> Option<String> {
    if cfg!(target_os = "macos") {
        run(program, args).await
    } else {
        None
    }
}

/// The first of `paths` that exists.
async fn run_first(paths: Paths, args: [&str; 2]) -> Option<String> {
    run(installed(paths)?, args).await
}

/// What the memory limits of this process say, outermost last. Empty outside of Linux.
async fn memory_limits() -> Vec<String> {
    let (membership, mounts) =
        tokio::join!(read("/proc/self/cgroup"), read("/proc/self/mountinfo"));
    let files =
        cgroup::memory_limit_files(&membership.unwrap_or_default(), &mounts.unwrap_or_default());
    let mut limits = vec![];
    for file in files {
        limits.extend(tokio::fs::read_to_string(file).await.ok());
    }
    limits
}

async fn read(path: &str) -> Option<String> {
    tokio::fs::read_to_string(path).await.ok()
}

#[cfg(target_os = "macos")]
fn metal_working_set() -> Option<u64> {
    use objc2_metal::MTLDevice;
    objc2_metal::MTLCreateSystemDefaultDevice().map(|gpu| gpu.recommendedMaxWorkingSetSize())
}

#[cfg(not(target_os = "macos"))]
fn metal_working_set() -> Option<u64> {
    None
}

fn from_sysinfo() -> (Option<String>, Option<u64>, Option<u32>) {
    let ram = System::new().ok().map(|mut system| {
        system.refresh_memory();
        system.total_memory()
    });
    let cores = System::physical_core_count().ok();
    (
        System::os_version().ok(),
        ram,
        cores.and_then(|count| u32::try_from(count).ok()),
    )
}

pub async fn collect() -> RawFacts {
    let profiler_sections = ["-json", "SPThunderboltDataType", "SPDisplaysDataType"];
    let (sysctl, profiler, ibv_devices, rdma_ctl, free_disk_bytes, nvidia_smi) = tokio::join!(
        on_macos("/usr/sbin/sysctl", SYSCTL_NAMES),
        on_macos("/usr/sbin/system_profiler", profiler_sections),
        on_macos("/usr/bin/ibv_devices", [""; 0]),
        on_macos("/usr/bin/rdma_ctl", ["status"]),
        disk::free_bytes_within(COMMAND_TIMEOUT),
        async {
            if cfg!(target_os = "macos") {
                None
            } else {
                run_first(NVIDIA_SMI, NVIDIA_QUERY).await
            }
        },
    );
    let (meminfo, memory_limits, efficiency_cpus, backends, metal, fallback) = tokio::join!(
        read("/proc/meminfo"),
        memory_limits(),
        read("/sys/devices/cpu_atom/cpus"),
        backends::detect(),
        spawn_blocking(metal_working_set),
        spawn_blocking(from_sysinfo),
    );
    let (os_version, ram_bytes, physical_cores) = fallback.unwrap_or_default();
    RawFacts {
        os: std::env::consts::OS.to_owned(),
        arch: std::env::consts::ARCH.to_owned(),
        os_version,
        ram_bytes,
        physical_cores,
        sysctl,
        profiler,
        metal_working_set: metal.ok().flatten(),
        free_disk_bytes,
        meminfo,
        memory_limits,
        efficiency_cpus,
        nvidia_smi,
        ibv_devices,
        rdma_ctl,
        backends,
    }
}
