//! FR-083, TR-46, ARC-65 to ARC-68: hardware gates, cabling, hostfile and commands.

mod common;

use std::path::Path;

use common::*;
use localrsi_cluster::jaccl::*;
use localrsi_types::{
    cluster::*, error::ClusterError, hardware::HardwareProfile, id::*, inference::BackendKind,
    time::UnixMillis,
};

fn node(name: &str, address: &str, hardware: HardwareProfile) -> ClusterNode {
    ClusterNode {
        schema_version: 1,
        node_id: NodeId::derive(&[name.as_bytes()]),
        name: name.to_owned(),
        role: NodeRole::RolloutWorker,
        state: NodeState::Ready,
        address: address.to_owned(),
        certificate_fingerprint: ContentHash([0; 32]),
        hardware,
        slots: 1,
        adapter_version: 0,
        logprob_drift: None,
        link_bytes_per_second: 0,
        last_heartbeat: UnixMillis(0),
    }
}

const PORTS: [&str; 3] = ["rdma_en3", "rdma_en4", "rdma_en5"];

/// `count` Macs, each wired to every other one. On Mac `i`, the ports face the others in order.
fn mesh(count: usize) -> (Vec<ClusterNode>, MeshEvidence) {
    let names = ["mac-a", "mac-b", "mac-c", "mac-d"];
    let nodes: Vec<_> = (0..count)
        .map(|i| {
            let address = if i == 0 {
                "10.0.0.1:7900".to_owned()
            } else {
                format!("{}.local:7900", names[i])
            };
            let ports = &PORTS[..count - 1];
            node(
                names[i],
                &address,
                hardware("Apple M4 Max", 5, "26.2", ports),
            )
        })
        .collect();
    let mut evidence = MeshEvidence::default();
    for i in 0..count {
        evidence
            .mlx_versions
            .insert(names[i].to_owned(), "0.33.0".to_owned());
        for j in i + 1..count {
            evidence.cable((names[i], PORTS[j - 1]), (names[j], PORTS[i]));
        }
    }
    (nodes, evidence)
}

fn reason(result: Result<impl std::fmt::Debug, ClusterError>) -> String {
    match result {
        Err(ClusterError::RdmaUnavailable { reason }) => reason,
        other => panic!("expected RdmaUnavailable, got {other:?}"),
    }
}

#[test]
fn two_macs_give_the_hostfile_of_the_specification() {
    let (nodes, evidence) = mesh(2);
    let plan = plan_mesh(&nodes, &evidence).unwrap();
    let hosts: serde_json::Value = serde_json::from_str(&plan.hostfile_json).unwrap();
    assert_eq!(
        hosts,
        serde_json::json!([
            {"ssh": "10.0.0.1", "ips": ["10.0.0.1"], "rdma": [null, "rdma_en3"]},
            {"ssh": "mac-b.local", "ips": [], "rdma": ["rdma_en3", null]}
        ])
    );
    assert_eq!(plan.ranks, 2);
    assert_eq!(
        plan.launch_args,
        ["--backend", "jaccl", "--hostfile", HOSTFILE]
    );
}

#[test]
fn four_macs_form_a_full_mesh_and_the_plan_is_deterministic() {
    let (nodes, evidence) = mesh(4);
    assert_eq!(evidence.cables.len(), 6);
    let plan = plan_mesh(&nodes, &evidence).unwrap();
    let hosts: serde_json::Value = serde_json::from_str(&plan.hostfile_json).unwrap();
    for (i, host) in hosts.as_array().unwrap().iter().enumerate() {
        let devices = host["rdma"].as_array().unwrap();
        assert_eq!(devices.len(), 4);
        for (j, device) in devices.iter().enumerate() {
            assert_eq!(device.is_null(), i == j, "{i} {j}");
        }
        assert_eq!(host["ips"].as_array().unwrap().len(), usize::from(i == 0));
    }
    // The order and direction in which cables were seen change nothing.
    let mut shuffled = evidence.clone();
    shuffled.cables.reverse();
    for cable in &mut shuffled.cables {
        *cable = (cable.1.clone(), cable.0.clone());
    }
    assert_eq!(plan_mesh(&nodes, &shuffled).unwrap(), plan);

    // The tool that finds the cables writes this format, and reading it back agrees.
    let mut read = MeshEvidence::from_hostfile(&nodes, &plan.hostfile_json).unwrap();
    read.mlx_versions = evidence.mlx_versions;
    assert_eq!(plan_mesh(&nodes, &read).unwrap(), plan);
}

#[test]
fn every_missing_cable_is_named() {
    let (nodes, mut evidence) = mesh(4);
    // A ring: 4 cables, both diagonals missing.
    evidence.cables.retain(|(a, b)| {
        let pair = (a.node.as_str(), b.node.as_str());
        pair != ("mac-a", "mac-c") && pair != ("mac-b", "mac-d")
    });
    let reason = reason(plan_mesh(&nodes, &evidence));
    assert!(reason.contains("mac-a to mac-c") && reason.contains("mac-b to mac-d"));
    assert!(!reason.contains("mac-a to mac-b"), "{reason}");
}

#[test]
fn an_m2_ultra_is_sent_to_mode_a() {
    let (mut nodes, evidence) = mesh(2);
    let mut studio = hardware("Apple M2 Ultra", 4, "26.2", &PORTS);
    studio.ram_bytes = 192 << 30;
    nodes[1].hardware = studio;
    for result in [plan_mesh(&nodes, &evidence), plan(&nodes)] {
        let reason = reason(result);
        for part in [
            "mac-b",
            "Apple M2 Ultra",
            "Thunderbolt 4",
            "Thunderbolt 5",
            "Mode A",
            "--cluster lan",
        ] {
            assert!(reason.contains(part), "{part}: {reason}");
        }
    }
}

#[test]
fn each_condition_of_tr_46_is_checked() {
    let check = |expected: &str, change: &dyn Fn(&mut Vec<ClusterNode>, &mut MeshEvidence)| {
        let (mut nodes, mut evidence) = mesh(3);
        change(&mut nodes, &mut evidence);
        let reason = reason(plan_mesh(&nodes, &evidence));
        assert!(reason.contains(expected), "{expected}: {reason}");
    };
    check("26.2 or later", &|nodes, _| {
        nodes[1].hardware.os_version = "26.1".to_owned();
    });
    check("26.2 or later", &|nodes, _| {
        nodes[1].hardware.os_version = "15.7.1".to_owned();
    });
    check("rdma_ctl enable", &|nodes, _| {
        nodes[2].hardware.rdma.enabled = Some(false);
    });
    check("RDMA is off on mac-c", &|nodes, _| {
        nodes[2].hardware.rdma.enabled = None;
    });
    check("lists 1 RDMA devices on mac-a", &|nodes, _| {
        nodes[0].hardware.rdma.devices.truncate(1);
    });
    check("does not run macOS", &|nodes, _| {
        nodes[0].hardware.os = "linux".to_owned();
    });
    check("no Thunderbolt port", &|nodes, _| {
        nodes[0].hardware.rdma.thunderbolt_generation = 0;
    });
    check("MLX versions differ", &|_, evidence| {
        evidence
            .mlx_versions
            .insert("mac-b".to_owned(), "0.32.0".to_owned());
    });
    check("MLX version on mac-b is unknown", &|_, evidence| {
        evidence.mlx_versions.remove("mac-b");
    });
    check("does not list rdma_en9", &|_, evidence| {
        evidence.cables[0].0.device = "rdma_en9".to_owned();
    });
    check("unknown Mac", &|_, evidence| {
        evidence.cables[0].0.node = "mac-x".to_owned();
    });
    check("to itself", &|_, evidence| {
        evidence.cables[0].1 = Port {
            node: "mac-a".to_owned(),
            device: "rdma_en4".to_owned(),
        };
    });
    // One port cannot face two Macs, as behind a hub.
    check("two cables", &|_, evidence| {
        evidence.cables[1].0 = evidence.cables[0].0.clone();
    });
    check("2 to 4 Macs", &|nodes, _| nodes.truncate(1));
    check("two nodes", &|nodes, _| {
        nodes[1].name = "mac-a".to_owned();
    });
    check("IP address", &|nodes, _| {
        nodes[0].address = "mac-a.local:7900".to_owned();
    });
    check("cannot reach", &|_, evidence| {
        evidence.first_ip = Some("127.0.0.1".parse().unwrap());
    });
    // `ssh` would read it as an option.
    check("host name", &|nodes, _| {
        nodes[1].address = "-oProxyCommand=x:1".to_owned();
    });

    let (mut nodes, _) = mesh(4);
    nodes.push(node("mac-e", "mac-e.local:1", m4_max()));
    assert!(reason(plan(&nodes)).contains("2 to 4 Macs"));
}

/// A node list alone never proves the cabling, so `plan` does not say that it did.
#[test]
fn a_plan_without_cabling_evidence_fails_closed() {
    let (nodes, _) = mesh(2);
    let reason = reason(plan(&nodes));
    assert!(reason.contains("cabling is unknown") && reason.contains("mlx.distributed_config"));
}

#[test]
fn arc_68_the_fast_synch_variable_is_rejected_and_removed_on_every_rank() {
    let (nodes, evidence) = mesh(2);
    let plan = plan_mesh(&nodes, &evidence).unwrap();
    let variable = |name: &str| [(name.to_owned(), "1".to_owned())];
    assert!(reason(RankEnvironment::new(variable(FORBIDDEN_ENV))).contains("must stay unset"));
    assert!(RankEnvironment::new(variable("A B")).is_err());
    // `mlx.launch` also reads variables from the hostfile.
    let sneaky = format!(
        r#"{{"hosts": {}, "envs": ["{FORBIDDEN_ENV}=1"]}}"#,
        plan.hostfile_json
    );
    assert!(reason(MeshEvidence::from_hostfile(&nodes, &sneaky)).contains("must stay unset"));
    let harmless = format!(r#"{{"hosts": {}, "envs": ["A=1"]}}"#, plan.hostfile_json);
    MeshEvidence::from_hostfile(&nodes, &harmless).unwrap();

    let job = DataParallelJob {
        worker: vec!["rlvr-mlx".to_owned()],
        global_batch: 8,
        environment: RankEnvironment::new(variable("MLX_MAX_OPS_PER_BUFFER")).unwrap(),
    };
    let spec = data_parallel(&plan, Path::new("/x/hosts.json"), job).unwrap();
    assert_eq!(spec.env_remove, [FORBIDDEN_ENV]);
    assert_eq!(
        spec.args,
        [
            "--backend",
            "jaccl",
            "--hostfile",
            "/x/hosts.json",
            "--env",
            "MLX_MAX_OPS_PER_BUFFER=1",
            "--",
            "env",
            "-u",
            "MLX_METAL_FAST_SYNCH",
            "rlvr-mlx"
        ]
    );
}

#[test]
fn n_14_modes_b_and_c_are_separate_commands_over_one_plan() {
    let (nodes, evidence) = mesh(4);
    let plan = plan_mesh(&nodes, &evidence).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let hostfile = plan.write_hostfile(dir.path()).unwrap();
    assert_eq!(
        std::fs::read_to_string(&hostfile).unwrap(),
        plan.hostfile_json
    );

    let training = |worker: &[&str], global_batch| {
        data_parallel(
            &plan,
            &hostfile,
            DataParallelJob {
                worker: worker.iter().map(|&part| part.to_owned()).collect(),
                global_batch,
                environment: RankEnvironment::default(),
            },
        )
    };
    let b = training(&["python", "-m", "rlvr_mlx"], 16).unwrap();
    assert_eq!(b.mode, ClusterMode::JacclDataParallel);
    assert_eq!((b.endpoint, b.backend), (None, None));
    assert!(reason(training(&["python"], 6)).contains("shared evenly"));
    for bad in [&[][..], &["-i"], &["A=1", "sh"]] {
        assert!(training(bad, 4).is_err());
    }

    let teach = |model: &str, port| {
        teacher(
            &plan,
            &hostfile,
            TeacherJob {
                model: model.to_owned(),
                port,
                environment: RankEnvironment::default(),
            },
        )
    };
    let c = teach("big model", 8_080).unwrap();
    assert_eq!(c.mode, ClusterMode::ShardedInference);
    assert_eq!(c.endpoint.as_deref(), Some("http://127.0.0.1:8080"));
    assert_eq!(c.backend, Some(BackendKind::ClusterShard));
    assert_eq!(c.program, "mlx.launch");
    // One argument, whatever it contains.
    assert!(c.args.contains(&"big model".to_owned()));
    assert!(teach("--trust-remote-code", 8_080).is_err());
    assert!(teach("m", 0).is_err());
}
