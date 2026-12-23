//! FR-001 to FR-005 on golden fixtures of every PRD §3.5 machine, from raw command output to the
//! finished plan.

use localrsi_types::{cluster::ClusterMode, hardware::*, inference::*};
use proptest::prelude::*;

use crate::{
    advise_cluster, catalog,
    facts::{RawFacts, estimated_metal_ceiling},
    planner::{TablePlanner, inference_budget, slots, trainable, training_budget},
    training_preflight,
};

const GIB: u64 = 1 << 30;
const DF: &str = "Filesystem   1024-blocks      Used Available Capacity  Mounted on\n\
                  /dev/disk 3s5   971350180 811318920 135196776    86%    /System/Volumes/Data\n";

fn gib(value: f64) -> u64 {
    (value * GIB as f64) as u64
}

struct Mac {
    chip: &'static str,
    cores: (u32, u32),
    gpu_cores: u32,
    ram_gib: u64,
    /// Link speed that `system_profiler` prints.
    gigabits: u32,
    os: &'static str,
    /// `None`: Metal did not answer.
    metal: Option<u64>,
    wired_limit_mb: u64,
    rdma: Option<&'static str>,
}

const M3_PRO: Mac = Mac {
    chip: "Apple M3 Pro",
    cores: (6, 6),
    gpu_cores: 18,
    ram_gib: 18,
    gigabits: 40,
    os: "27.3",
    metal: Some(14_302_248_960),
    wired_limit_mb: 0,
    rdma: Some("disabled"),
};
const M4_PRO: Mac = Mac {
    chip: "Apple M4 Pro",
    cores: (10, 4),
    gpu_cores: 20,
    ram_gib: 32,
    gigabits: 80,
    metal: None,
    ..M3_PRO
};
const M4_MAX: Mac = Mac {
    chip: "Apple M4 Max",
    cores: (12, 4),
    gpu_cores: 40,
    ram_gib: 64,
    gigabits: 120,
    metal: None,
    rdma: Some("enabled"),
    ..M3_PRO
};
const M4_MAX_128: Mac = Mac {
    ram_gib: 128,
    ..M4_MAX
};
const M2_ULTRA: Mac = Mac {
    chip: "Apple M2 Ultra",
    cores: (16, 8),
    gpu_cores: 76,
    ram_gib: 192,
    metal: None,
    ..M3_PRO
};

impl Mac {
    fn facts(&self) -> RawFacts {
        let sysctl = format!(
            "kern.osproductversion: {}\nhw.memsize: {}\nhw.optional.arm64: 1\nhw.physicalcpu: {}\n\
             machdep.cpu.brand_string: {}\niogpu.wired_limit_mb: {}\n\
             hw.perflevel0.name: Performance\nhw.perflevel0.physicalcpu: {}\n\
             hw.perflevel1.name: Efficiency\nhw.perflevel1.physicalcpu: {}\n",
            self.os,
            self.ram_gib * GIB,
            self.cores.0 + self.cores.1,
            self.chip,
            self.wired_limit_mb,
            self.cores.0,
            self.cores.1,
        );
        // The attached dock is slower than the port it hangs on, and nested below it.
        let profiler = format!(
            r#"{{"SPThunderboltDataType":[
                {{"_name":"thunderboltusb4_bus_1","receptacle_1_tag":{{"current_speed_key":"Up to {} Gb/s"}},
                  "_items":[{{"_name":"dock","port_upstream_tag":{{"current_speed_key":"Up to 200 Gb/s"}}}}]}},
                {{"_name":"thunderboltusb4_bus_0","receptacle_1_tag":{{"current_speed_key":"Up to 20 Gb/s"}}}}],
              "SPDisplaysDataType":[{{"_name":"{}","sppci_cores":"{}"}}]}}"#,
            self.gigabits, self.chip, self.gpu_cores
        );
        let table = "    device          \t   node GUID\n    ------          \t----------------\n";
        let device = if self.rdma == Some("enabled") {
            "    rdma_en2        \t0123456789abcdef\n"
        } else {
            ""
        };
        RawFacts {
            os: "macos".into(),
            arch: "aarch64".into(),
            sysctl: Some(sysctl),
            profiler: Some(profiler),
            metal_working_set: self.metal,
            df: Some(DF.into()),
            ibv_devices: self.rdma.map(|_| format!("{table}{device}")),
            rdma_ctl: self.rdma.map(|state| format!("{state}\n")),
            ..RawFacts::default()
        }
    }

    fn profile(&self) -> HardwareProfile {
        self.facts().profile().unwrap()
    }
}

fn linux(nvidia_smi: Option<&str>) -> RawFacts {
    RawFacts {
        os: "linux".into(),
        arch: "x86_64".into(),
        os_version: Some("24.04".into()),
        physical_cores: Some(16),
        meminfo: Some("MemTotal:       65536000 kB\nMemFree: 1 kB\n".into()),
        efficiency_cpus: Some("16-23\n".into()),
        nvidia_smi: nvidia_smi.map(str::to_owned),
        df: Some(DF.into()),
        ..RawFacts::default()
    }
}

/// A container with 8 GiB on a host with 62.5 GiB gets the plan of a small machine.
#[test]
fn p2_l18_the_plan_uses_the_memory_limit_of_the_container() {
    let limited = |limits: &[&str]| {
        let facts = RawFacts {
            memory_limits: limits.iter().map(|text| (*text).to_owned()).collect(),
            ..linux(None)
        };
        facts.profile().unwrap()
    };
    let host = 65_536_000 * 1024;
    let small = limited(&["max\n", "8589934592\n", "17179869184\n"]);
    assert_eq!(small.ram_bytes, 8 * GIB);
    assert!(plan(&small).inference_budget_bytes < plan(&limited(&[])).inference_budget_bytes);
    assert_eq!(limited(&["max\n"]).ram_bytes, host);
    assert_eq!(limited(&["9223372036854771712\n"]).ram_bytes, host);
    // A limit above the RAM does not add any.
    assert_eq!(limited(&["1099511627776\n"]).ram_bytes, host);
}

/// A card with 0.94 of its memory free, the PRD §3.1 assumption.
fn rtx(name: &str, gib: u64) -> HardwareProfile {
    let total = gib * 1024;
    let line = format!("{name}, {total}, {}, 595.10\n", total * 94 / 100);
    linux(Some(&line)).profile().unwrap()
}

fn plan(profile: &HardwareProfile) -> TierPlan {
    TablePlanner.plan(profile, &catalog())
}

fn model(id: &str) -> ModelDescriptor {
    catalog().into_iter().find(|model| model.id == id).unwrap()
}

/// `name*` marks a tight fit.
fn cell(profile: &HardwareProfile, tier: ResearchTier) -> String {
    let models = trainable(profile, &catalog(), tier);
    let names: Vec<String> = models
        .iter()
        .map(|fit| fit.model.clone() + if fit.tight { "*" } else { "" })
        .collect();
    names.join(" ")
}

// --- FR-001, FR-002, FR-005: facts -------------------------------------------------------------

#[test]
fn fr_001_m3_pro_facts() {
    let profile = M3_PRO.profile();
    assert_eq!(profile.os_version, "27.3");
    assert_eq!(
        (profile.performance_cores, profile.efficiency_cores),
        (6, 6)
    );
    assert_eq!(profile.ram_bytes, 18 * GIB);
    assert_eq!(profile.free_disk_bytes, 135_196_776 * 1024);
    assert_eq!(
        profile.accelerator,
        Accelerator::AppleGpu {
            chip: "Apple M3 Pro".into(),
            gpu_cores: 18
        }
    );
    let json = serde_json::to_string(&profile).unwrap();
    assert_eq!(
        serde_json::from_str::<HardwareProfile>(&json).unwrap(),
        profile
    );
}

#[test]
fn fr_001_two_fast_core_levels_are_both_fast() {
    let mut facts = M4_MAX.facts();
    facts.sysctl = facts.sysctl.map(|text| {
        text.replace("level1.name: Efficiency", "level1.name: Performance")
            .replace("level0.name: Performance", "level0.name: Super")
    });
    let profile = facts.profile().unwrap();
    assert_eq!(
        (profile.performance_cores, profile.efficiency_cores),
        (16, 0)
    );
}

#[test]
fn fr_001_linux_and_nvidia_facts() {
    let two = "NVIDIA GeForce RTX 4090, 24564, 23028, 595.10\n\
               NVIDIA GeForce RTX 4090, 24564, 20000, 595.10\n\
               NVIDIA T400, 2048, 1900, 595.10\n";
    let profile = linux(Some(two)).profile().unwrap();
    assert_eq!(profile.ram_bytes, 65_536_000 * 1024);
    assert_eq!(
        (profile.performance_cores, profile.efficiency_cores),
        (8, 8)
    );
    assert_eq!(
        profile.accelerator,
        Accelerator::Nvidia {
            name: "NVIDIA GeForce RTX 4090".into(),
            count: 2,
            driver: "595.10".into()
        }
    );
    // FR-002: free VRAM of the fuller card, because the ceiling is per device.
    let ceiling = profile.gpu_ceiling.unwrap();
    assert_eq!((ceiling.bytes, ceiling.measured), (20_000 << 20, true));
    assert_eq!(profile.rdma.thunderbolt_generation, 0);
    assert!(!profile.rdma.blockers.is_empty());
}

#[test]
fn fr_002_nvidia_without_free_memory_is_estimated() {
    let ceiling = |text: &str| linux(Some(text)).profile().unwrap().gpu_ceiling.unwrap();
    let card = ceiling("RTX 4090, 24564, [N/A], 595.10");
    assert_eq!(card.bytes / (1 << 20), 24_564 * 94 / 100);
    assert!(!card.measured);
    let shared = ceiling("NVIDIA GB10, [N/A], [N/A], 595.10");
    assert!(!shared.measured && shared.bytes < 65_536_000 * 1024 * 2 / 3);
}

#[test]
fn fr_001_missing_sources_are_facts_not_errors() {
    for text in [
        None,
        Some(""),
        Some("NVIDIA-SMI has failed because"),
        Some("a,b\n,,"),
    ] {
        let profile = linux(text).profile().unwrap();
        assert_eq!(profile.accelerator, Accelerator::None, "{text:?}");
        assert_eq!(profile.gpu_ceiling, None);
    }
    let mut facts = M3_PRO.facts();
    facts.profiler = Some("not json".into());
    facts.metal_working_set = None;
    facts.ibv_devices = None;
    facts.rdma_ctl = None;
    let profile = facts.profile().unwrap();
    assert_eq!(profile.rdma.thunderbolt_generation, 0);
    assert_eq!(profile.rdma.enabled, None);
    assert!(!profile.gpu_ceiling.unwrap().measured);

    // Without any RAM or disk figure there is no profile.
    let bare = RawFacts::default().profile().unwrap_err();
    assert!(bare.to_string().contains("ram"));
    let mut facts = M3_PRO.facts();
    facts.df = None;
    assert!(facts.profile().unwrap_err().to_string().contains("disk"));
}

#[test]
fn fr_002_the_ceiling_comes_from_the_best_source() {
    let ceiling = |mac: &Mac| mac.profile().gpu_ceiling.unwrap();
    let measured = ceiling(&M3_PRO);
    assert_eq!((measured.bytes, measured.measured), (14_302_248_960, true));

    let raised = ceiling(&Mac {
        wired_limit_mb: 15_000,
        ..M3_PRO
    });
    assert_eq!((raised.bytes, raised.measured), (15_000 << 20, true));
    let absurd = ceiling(&Mac {
        wired_limit_mb: 1 << 40,
        ..M3_PRO
    });
    assert_eq!(absurd.bytes, 18 * GIB);

    // The fallback agrees with the measurement within 1%.
    let estimate = estimated_metal_ceiling(18 * GIB);
    assert!(!estimate.measured);
    assert!(estimate.bytes.abs_diff(measured.bytes) * 100 < measured.bytes);
    for (ram, expected) in [(32, 21.1), (64, 48.0), (128, 96.0), (192, 144.0)] {
        let bytes = estimated_metal_ceiling(ram * GIB).bytes;
        assert!((bytes as f64 / GIB as f64 - expected).abs() < 0.05, "{ram}");
    }
}

#[test]
fn fr_005_thunderbolt_macos_and_rdma_are_reported_apart() {
    let rdma = M2_ULTRA.profile().rdma;
    assert_eq!(rdma.thunderbolt_generation, 4);
    assert!(rdma.os_supported);
    assert_eq!(rdma.enabled, Some(false));
    assert!(rdma.blockers[0].contains("needs Thunderbolt 5, found Thunderbolt 4"));

    let rdma = M4_MAX.profile().rdma;
    assert_eq!(rdma.thunderbolt_generation, 5);
    assert_eq!(rdma.devices, ["rdma_en2"]);
    assert_eq!((rdma.enabled, rdma.blockers), (Some(true), vec![]));

    for (os, supported) in [
        ("26.1.9", false),
        ("26.2", true),
        ("27", true),
        ("15.7", false),
    ] {
        let rdma = Mac { os, ..M4_MAX }.profile().rdma;
        assert_eq!(rdma.os_supported, supported, "{os}");
        assert_eq!(rdma.blockers.is_empty(), supported, "{os}");
    }
    let rdma = Mac {
        rdma: Some("disabled"),
        ..M4_MAX
    }
    .profile()
    .rdma;
    assert_eq!(rdma.blockers.len(), 1);
}

// --- FR-003: PRD sections 3.4 and 3.5 ----------------------------------------------------------

#[test]
fn fr_003_reproduces_every_cell_of_section_3_4() {
    // Slots with fp16 and with 4-bit KV, in catalog order. `None` is a dash.
    type Row = [Option<(u64, u64)>; 7];
    let s = |fp16, q4| Some((fp16, q4));
    let expected: [Row; 8] = [
        [s(7, 25), s(5, 19), None, None, None, None, None],
        [
            s(13, 46),
            s(11, 40),
            s(3, 13),
            s(1, 4),
            s(3, 7),
            s(4, 15),
            None,
        ],
        [
            s(33, 119),
            s(31, 112),
            s(21, 78),
            s(31, 112),
            s(38, 88),
            s(132, 472),
            s(16, 57),
        ],
        [
            s(69, 248),
            s(67, 241),
            s(54, 194),
            s(86, 306),
            s(102, 233),
            s(362, 1288),
            s(45, 160),
        ],
        [
            s(106, 377),
            s(104, 370),
            s(87, 310),
            s(140, 499),
            s(166, 378),
            s(592, 2104),
            s(74, 263),
        ],
        [
            s(14, 50),
            s(12, 43),
            s(4, 16),
            s(2, 10),
            s(5, 11),
            s(11, 39),
            s(0, 2),
        ],
        [
            s(19, 70),
            s(18, 64),
            s(9, 34),
            s(11, 40),
            s(15, 34),
            s(47, 167),
            s(5, 18),
        ],
        [
            s(31, 111),
            s(29, 104),
            s(20, 71),
            s(28, 101),
            s(34, 79),
            s(119, 423),
            s(14, 51),
        ],
    ];
    for ((name, profile), row) in machines().iter().zip(expected) {
        let budget = inference_budget(profile.gpu_ceiling.unwrap().bytes);
        for (model, cell) in catalog().iter().zip(row) {
            let found = slots(model, budget, false).zip(slots(model, budget, true));
            assert_eq!(found, cell, "{name}, {}", model.id);
        }
    }
}

fn machines() -> [(&'static str, HardwareProfile); 8] {
    [
        ("Mac 18", M3_PRO.profile()),
        ("Mac 32", M4_PRO.profile()),
        ("Mac 64", M4_MAX.profile()),
        ("Mac 128", M4_MAX_128.profile()),
        ("Mac 192", M2_ULTRA.profile()),
        ("RTX 24", rtx("NVIDIA GeForce RTX 4090", 24)),
        ("RTX 32", rtx("NVIDIA GeForce RTX 5090", 32)),
        ("RTX 48", rtx("NVIDIA RTX 6000 Ada Generation", 48)),
    ]
}

#[test]
fn fr_003_reproduces_every_cell_of_section_3_5() {
    const ALL: &str = "qwen3-4b qwen3-8b mistral-small-24b qwen3-30b-a3b qwen3.8-27b \
                       muse-glimmer-1.5-30b gemma-4-31b";
    let muse = "muse-glimmer-1.5-30b";
    let expected = [
        ("qwen3-8b", "qwen3-4b qwen3-8b", "qwen3-4b", "qwen3-4b"),
        (
            "qwen3-8b",
            "qwen3-4b qwen3-8b",
            "qwen3-4b qwen3-8b",
            "qwen3-4b qwen3-8b",
        ),
        (
            muse,
            &format!("{ALL}*"),
            "qwen3-4b qwen3-8b mistral-small-24b qwen3.8-27b*",
            "qwen3-4b qwen3-8b",
        ),
        (muse, ALL, ALL, ALL),
        (muse, ALL, ALL, ALL),
        (
            "qwen3-8b",
            "qwen3-4b qwen3-8b qwen3-30b-a3b*",
            "qwen3-4b qwen3-8b",
            "qwen3-4b qwen3-8b",
        ),
        (
            muse,
            &ALL.replace("30b g", "30b* g").replace("31b", "31b*"),
            "qwen3-4b qwen3-8b mistral-small-24b*",
            "qwen3-4b qwen3-8b",
        ),
        (
            muse,
            ALL,
            ALL,
            &ALL.replace("a3b", "a3b*").replace("31b", "31b*"),
        ),
    ];
    for ((name, profile), (swarm, tier1, tier2, tier3)) in machines().iter().zip(expected) {
        let plan = plan(profile);
        assert_eq!(plan.swarm_model.as_deref(), Some(swarm), "{name}");
        assert_eq!(cell(profile, ResearchTier::Tier1Rft), tier1, "{name}");
        assert_eq!(cell(profile, ResearchTier::Tier2Grpo), tier2, "{name}");
        assert_eq!(cell(profile, ResearchTier::Tier3SelfPlay), tier3, "{name}");
        // One assignment per tier, ascending, and Mode 4A everywhere.
        let tiers: Vec<_> = plan.assignments.iter().map(|fit| fit.tier).collect();
        assert_eq!(
            tiers,
            [
                ResearchTier::Tier0Gepa,
                ResearchTier::Tier1Rft,
                ResearchTier::Tier2Grpo,
                ResearchTier::Tier3SelfPlay,
                ResearchTier::Tier4Cluster
            ],
            "{name}"
        );
    }
}

#[test]
fn fr_003_m3_pro_plan_and_what_blocks_the_next_step() {
    let plan = plan(&M3_PRO.profile());
    assert_eq!(
        (plan.slots, plan.context_tokens, plan.kv_4bit),
        (5, 8192, false)
    );
    let model_at = |tier| {
        let fit = plan
            .assignments
            .iter()
            .find(|fit| fit.tier == tier)
            .unwrap();
        fit.model.as_str()
    };
    assert_eq!(model_at(ResearchTier::Tier1Rft), "qwen3-8b");
    assert_eq!(model_at(ResearchTier::Tier2Grpo), "qwen3-4b");
    // D-11: no 24B model on 18 GB, for anything.
    for id in ["mistral-small-24b", "muse-glimmer-1.5-30b"] {
        assert!(plan.assignments.iter().all(|fit| fit.model != id));
    }
    let first = &plan.blocked[0];
    assert_eq!(first.tier, ResearchTier::Tier0Gepa);
    assert_eq!(
        first.constraint,
        "GPU memory: mistral-small-24b has 12.4 GiB of weights against an inference budget of \
         10.3 GiB"
    );
    assert!(first.needed_bytes > first.available_bytes);
    let grpo = plan
        .blocked
        .iter()
        .find(|blocked| blocked.tier == ResearchTier::Tier2Grpo)
        .unwrap();
    assert!(grpo.constraint.contains("training qwen3-8b needs 11.5 GiB"));
}

#[test]
fn fr_003_muse_glimmer_gets_4bit_kv_only_through_llama_cpp() {
    // 48 GB: the weights fit, but fp16 KV leaves fewer slots than the cap.
    let profile = Mac {
        ram_gib: 48,
        ..M4_MAX
    }
    .profile();
    let muse = model("muse-glimmer-1.5-30b");
    assert_eq!(muse.backend, BackendKind::LlamaCpp);
    let quantized = plan(&profile);
    assert_eq!(quantized.swarm_model.as_deref(), Some(muse.id.as_str()));
    assert!(quantized.kv_4bit);

    let mut other = catalog();
    for model in &mut other {
        model.backend = BackendKind::MlxLm;
        model.capabilities.kv_4bit = true;
    }
    let full = TablePlanner.plan(&profile, &other);
    assert!(!full.kv_4bit && full.slots < quantized.slots);
    // With room to spare, fp16 stays.
    assert!(!plan(&M4_MAX.profile()).kv_4bit);
    assert_eq!(plan(&M2_ULTRA.profile()).slots, 128);
}

#[test]
fn fr_003_cpu_only_laptop_gets_a_plan() {
    let mut facts = linux(None);
    facts.meminfo = Some("MemTotal: 16777216 kB\n".into());
    let plan = plan(&facts.profile().unwrap());
    assert_eq!(plan.swarm_model.as_deref(), Some("qwen3-4b"));
    assert_eq!((plan.slots, plan.training_budget_bytes), (2, 0));
    let blocked: Vec<_> = plan.blocked.iter().map(|blocked| blocked.tier).collect();
    for tier in [
        ResearchTier::Tier1Rft,
        ResearchTier::Tier2Grpo,
        ResearchTier::Tier3SelfPlay,
    ] {
        assert!(blocked.contains(&tier));
    }
    assert!(plan.blocked[1].constraint.starts_with("GPU:"));
}

#[test]
fn fr_003_models_that_are_not_local_are_not_planned() {
    let mut remote = model("qwen3-4b");
    remote.backend = BackendKind::RemoteApi;
    let plan = TablePlanner.plan(&M4_MAX.profile(), &[remote]);
    assert_eq!((plan.swarm_model, plan.slots), (None, 0));
    assert!(plan.assignments.is_empty());
}

// --- Preflight and clusters --------------------------------------------------------------------

#[test]
fn fr_069_estimate_refuses_before_anything_is_loaded() {
    let profile = M3_PRO.profile();
    let host = |available: f64| HostSample {
        available_bytes: Some(gib(available)),
        ..HostSample::default()
    };
    let small = model("qwen3-4b");
    let tier = ResearchTier::Tier2Grpo;
    assert_eq!(
        training_preflight(&profile, &small, tier, &host(8.0)),
        Ok(6_000_000_000)
    );
    // It fits the machine, but other programs hold the memory: this would swap.
    let refused = training_preflight(&profile, &small, tier, &host(3.0)).unwrap_err();
    assert!(refused.constraint.starts_with("Free memory"));
    assert_eq!(refused.available_bytes, Some(gib(3.0)));
    // It does not fit the machine.
    let large = model("mistral-small-24b");
    let refused = training_preflight(&profile, &large, tier, &host(18.0)).unwrap_err();
    assert_eq!(
        refused.available_bytes,
        Some(training_budget(14_302_248_960))
    );
    // RAM does not matter for a card with its own memory.
    let card = rtx("NVIDIA GeForce RTX 4090", 24);
    assert!(training_preflight(&card, &small, tier, &host(1.0)).is_ok());
    let cpu = linux(None).profile().unwrap();
    assert!(training_preflight(&cpu, &small, tier, &host(60.0)).is_err());
    assert!(training_preflight(&profile, &small, ResearchTier::Tier0Gepa, &host(9.0)).is_err());
}

#[test]
fn fr_005_four_macs_on_a_lan_use_mode_a() {
    let nodes = [&M3_PRO, &M2_ULTRA, &M4_MAX, &M4_PRO].map(Mac::profile);
    let advice = advise_cluster(&nodes, &catalog()).unwrap();
    assert_eq!(advice.mode, ClusterMode::AsyncLan);
    assert_eq!(advice.trainer, 1);
    assert_eq!(advice.training.len(), 3);
    // The 18 GB worker sets the rollout model.
    assert_eq!(advice.rollout_model.as_deref(), Some("qwen3-8b"));
    assert!(advice.jaccl_blockers[0].starts_with("machine 1: needs Thunderbolt 5"));

    // Four M2 Ultra: plenty of memory, but Thunderbolt 4.
    let ultras = [(); 4].map(|()| M2_ULTRA.profile());
    let advice = advise_cluster(&ultras, &catalog()).unwrap();
    assert_eq!((advice.mode, advice.trainer), (ClusterMode::AsyncLan, 0));
}

#[test]
fn fr_005_thunderbolt_5_macs_use_mode_b() {
    let m3_ultra = Mac {
        chip: "Apple M3 Ultra",
        cores: (24, 8),
        ram_gib: 256,
        ..M4_MAX
    };
    let nodes = [&M4_MAX_128, &M4_MAX_128, &m3_ultra, &M4_MAX_128].map(Mac::profile);
    let advice = advise_cluster(&nodes, &catalog()).unwrap();
    assert_eq!(advice.mode, ClusterMode::JacclDataParallel);
    assert_eq!((advice.trainer, advice.jaccl_blockers), (2, vec![]));

    // RDMA off on one machine, or a fifth machine, falls back to Mode A.
    let off = Mac {
        rdma: Some("disabled"),
        ..M4_MAX_128
    };
    let nodes = [&M4_MAX_128, &off].map(Mac::profile);
    let advice = advise_cluster(&nodes, &catalog()).unwrap();
    assert_eq!(advice.mode, ClusterMode::AsyncLan);
    assert!(advice.jaccl_blockers[0].starts_with("machine 2: RDMA is off"));
    let five = [(); 5].map(|()| M4_MAX_128.profile());
    let advice = advise_cluster(&five, &catalog()).unwrap();
    assert_eq!(advice.mode, ClusterMode::AsyncLan);
    assert_eq!(advise_cluster(&nodes[..1], &catalog()), None);
}

// --- Invariants --------------------------------------------------------------------------------

proptest! {
    #![proptest_config(ProptestConfig { failure_persistence: None, ..ProptestConfig::default() })]

    /// NFR-004: no plan exceeds its budget, on any amount of memory, and more memory never
    /// takes a tier away.
    #[test]
    fn nfr_004_plans_stay_inside_the_budget(ceiling in 0u64..600 * GIB, more in 0u64..64 * GIB, apple: bool) {
        let profile = |bytes| {
            let mut profile = if apple { M4_MAX.profile() } else { rtx("NVIDIA RTX", 24) };
            profile.gpu_ceiling = Some(MemoryCeiling { bytes, measured: true });
            profile
        };
        let small = plan(&profile(ceiling));
        prop_assert!(small.slots <= 128);
        for fit in &small.assignments {
            let budget = match fit.tier {
                ResearchTier::Tier0Gepa | ResearchTier::Tier4Cluster => small.inference_budget_bytes,
                _ => small.training_budget_bytes,
            };
            prop_assert!(fit.estimated_peak_bytes <= budget && budget < ceiling);
            prop_assert_eq!(fit.tight, fit.estimated_peak_bytes > (u128::from(budget) * 9 / 10) as u64);
        }
        if let Some(id) = &small.swarm_model {
            let chosen = model(id);
            let used = chosen.footprint.weights_bytes
                + u64::from(small.slots) * crate::planner::slot_bytes(&chosen, small.kv_4bit);
            prop_assert!(small.slots > 0 && used <= small.inference_budget_bytes);
        }
        for blocked in &small.blocked {
            prop_assert!(blocked.needed_bytes.is_none() || blocked.needed_bytes > blocked.available_bytes);
        }
        let large = plan(&profile(ceiling + more));
        prop_assert!(large.assignments.len() >= small.assignments.len());
    }

    #[test]
    fn fr_001_hostile_tool_output_never_panics(text in "\\PC{0,80}", lines in "[a-z0-9:%,. \\-\n]{0,80}") {
        for text in [text, lines] {
            let facts = RawFacts {
                sysctl: Some(text.clone()),
                profiler: Some(text.clone()),
                df: Some(text.clone()),
                meminfo: Some(text.clone()),
                memory_limits: vec![text.clone()],
                efficiency_cpus: Some(text.clone()),
                nvidia_smi: Some(text.clone()),
                ibv_devices: Some(text.clone()),
                rdma_ctl: Some(text),
                ram_bytes: Some(1),
                ..linux(None)
            };
            let _ = facts.profile();
        }
    }
}
