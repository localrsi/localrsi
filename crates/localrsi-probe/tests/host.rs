//! FR-001 to FR-005 on the machine that runs the tests. Prints the profile with `--nocapture`.
#![allow(clippy::unwrap_used)]

use std::time::Instant;

use localrsi_probe::{FixedProbe, SystemProbe, TablePlanner, catalog, sample_host};
use localrsi_types::hardware::{Accelerator, HardwareProbe, TierPlanner};

#[tokio::test]
async fn fr_001_this_machine_has_a_profile_and_a_plan() {
    let start = Instant::now();
    let profile = SystemProbe.profile().await.unwrap();
    println!("{}", serde_json::to_string_pretty(&profile).unwrap());
    println!("probed in {:?}", start.elapsed());
    assert!(profile.performance_cores > 0 && profile.free_disk_bytes > 0);
    // In a container the profile has the memory limit, and the sample the memory of the host.
    let available = sample_host().available_bytes.unwrap();
    assert!(available <= profile.ram_bytes || cfg!(target_os = "linux"));
    assert_ne!(profile.os_version, "unknown");

    let plan = TablePlanner.plan(&profile, &catalog());
    println!("{}", serde_json::to_string_pretty(&plan).unwrap());
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        assert!(matches!(
            &profile.accelerator,
            Accelerator::AppleGpu { chip, .. } if chip.starts_with("Apple M")
        ));
        let ceiling = profile.gpu_ceiling.unwrap();
        assert!(ceiling.bytes > profile.ram_bytes / 2 && ceiling.bytes <= profile.ram_bytes);
    }

    // A plan depends on the profile alone.
    let copy = FixedProbe(profile.clone()).profile().await.unwrap();
    assert_eq!(TablePlanner.plan(&copy, &catalog()), plan);
}

/// `HostPort::sample` must stay below 5 ms. Only the best of several runs says something on a
/// busy machine.
#[test]
fn a_sample_is_fast() {
    let best = (0..20)
        .map(|_| {
            let start = Instant::now();
            std::hint::black_box(sample_host());
            start.elapsed()
        })
        .min()
        .unwrap();
    println!("sample_host: {best:?}");
    assert!(best.as_millis() < 5, "{best:?}");
}
