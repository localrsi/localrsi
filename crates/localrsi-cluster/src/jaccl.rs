//! Modes B and C: preflight, hostfile and command for `mlx.launch --backend jaccl` (FR-083).
//!
//! Nothing here starts a process, opens a connection or changes a setting. The caller runs the
//! returned [`LaunchSpec`] without a shell.
//!
//! | Command | Function | Job |
//! | :--- | :--- | :--- |
//! | `cluster jaccl plan` | [`plan_mesh`] | Checks only |
//! | `train --cluster jaccl` (Mode B) | [`plan`] | Checks and hostfile, then refused. [`data_parallel`] is the command for a trainer that adds gradients across Macs, which v0.1 does not have |
//! | `cluster jaccl launch` (Mode C) | [`teacher`] | Inference with one model sharded over all Macs |

use std::{
    collections::BTreeMap,
    net::IpAddr,
    path::{Path, PathBuf},
};

use localrsi_types::{
    cluster::{ClusterMode, ClusterNode},
    error::ClusterError,
    inference::BackendKind,
};
use serde::{Deserialize, Serialize};

use crate::{
    files,
    identity::{file_error, transport},
};

/// Name of the hostfile inside the directory given to [`MeshPlan::write_hostfile`].
pub const HOSTFILE: &str = "jaccl-hosts.json";
/// MLX can deadlock with it, so it stays unset on every rank (ARC-68, `07` N-17).
pub const FORBIDDEN_ENV: &str = "MLX_METAL_FAST_SYNCH";
const PROGRAM: &str = "mlx.launch";
/// A full mesh of 4 Macs needs 6 cables and 3 ports per Mac. More do not fit.
const NODES: std::ops::RangeInclusive<usize> = 2..=4;
const MACOS_MIN: (u32, u32) = (26, 2);
const ENABLE_RDMA: &str = "turn it on in Settings, or run `rdma_ctl enable` in macOS Recovery and \
                           restart; `localrsi` never changes this setting";
const USE_MODE_A: &str =
    "use Mode A instead, which runs on any LAN: `localrsi train --cluster lan`";

/// A validated full mesh. Contains hostfile JSON for `mlx.launch --backend jaccl`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshPlan {
    pub hostfile_json: String,
    pub ranks: u32,
    /// Arguments for `mlx.launch`, without a shell. The hostfile is named relative to the
    /// directory of [`MeshPlan::write_hostfile`].
    pub launch_args: Vec<String>,
}

/// One end of a cable.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Port {
    /// [`ClusterNode::name`].
    pub node: String,
    /// RDMA device, for example `rdma_en5`.
    pub device: String,
}

/// What [`ClusterNode`] cannot say: which Mac is wired to which, and the MLX version of each.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MeshEvidence {
    /// Observed cables. The order of the two ends does not matter.
    pub cables: Vec<(Port, Port)>,
    /// `mlx` version by node name.
    pub mlx_versions: BTreeMap<String, String>,
    /// Address of the first node that all others reach. `None`: the address in its record.
    pub first_ip: Option<IpAddr>,
}

impl MeshEvidence {
    /// Reads the cabling from the hostfile that `mlx.distributed_config --over thunderbolt
    /// --backend jaccl --output <file>` writes, which finds the cables on the machines
    /// themselves. `nodes` must be in the order of the hostfile.
    pub fn from_hostfile(nodes: &[ClusterNode], json: &str) -> Result<Self, ClusterError> {
        let file: Hostfile =
            serde_json::from_str(json).map_err(|_| unusable("the hostfile is not valid JSON"))?;
        let (hosts, environment) = match file {
            Hostfile::List(hosts) => (hosts, vec![]),
            Hostfile::Object { hosts, envs } => (hosts, envs),
        };
        for entry in &environment {
            check_variable(entry.split('=').next().unwrap_or(entry))?;
        }
        if hosts.len() != nodes.len() {
            return Err(unusable(format!(
                "the hostfile names {} Macs, the cluster has {}",
                hosts.len(),
                nodes.len()
            )));
        }
        let mut evidence = Self::default();
        for (i, (node, host)) in nodes.iter().zip(&hosts).enumerate() {
            if host.ssh != ssh_name(node)? && host.ssh != node.name {
                return Err(unusable(format!(
                    "the hostfile has `{}` where the cluster has {}",
                    host.ssh, node.name
                )));
            }
            if i == 0 {
                evidence.first_ip = host.ips.first().and_then(|ip| ip.parse().ok());
            }
            // Each pair once. A missing device on either side leaves the cable out, and the plan
            // then names it.
            for (j, peer) in hosts.iter().enumerate().skip(i + 1) {
                if let (Some(here), Some(there)) = (host.facing(j), peer.facing(i)) {
                    evidence.cable((&node.name, here), (&nodes[j].name, there));
                }
            }
        }
        Ok(evidence)
    }

    /// Adds a cable between `(node, device)` and `(node, device)`.
    pub fn cable(&mut self, a: (&str, &str), b: (&str, &str)) {
        let port = |(node, device): (&str, &str)| Port {
            node: node.to_owned(),
            device: device.to_owned(),
        };
        self.cables.push((port(a), port(b)));
    }
}

/// A list, or an object with defaults for the launcher.
#[derive(Deserialize)]
#[serde(untagged)]
enum Hostfile {
    List(Vec<Host>),
    Object {
        hosts: Vec<Host>,
        #[serde(default)]
        envs: Vec<String>,
    },
}

/// `rdma[j]` is the device of this Mac that faces Mac `j`.
#[derive(Debug, Serialize, Deserialize)]
struct Host {
    ssh: String,
    #[serde(default)]
    ips: Vec<String>,
    #[serde(default)]
    rdma: Vec<Option<Devices>>,
}

impl Host {
    fn facing(&self, peer: usize) -> Option<&str> {
        self.rdma.get(peer)?.as_ref()?.first()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
enum Devices {
    One(String),
    /// Several cables to one peer. The first is used.
    Many(Vec<String>),
}

impl Devices {
    fn first(&self) -> Option<&str> {
        match self {
            Self::One(device) => Some(device),
            Self::Many(devices) => devices.first().map(String::as_str),
        }
    }
}

fn unusable(reason: impl Into<String>) -> ClusterError {
    ClusterError::RdmaUnavailable {
        reason: reason.into(),
    }
}

fn check_variable(name: &str) -> Result<(), ClusterError> {
    if name.trim() == FORBIDDEN_ENV {
        return Err(unusable(format!(
            "`{FORBIDDEN_ENV}` must stay unset: MLX can deadlock with it"
        )));
    }
    let plain = |byte: u8| byte.is_ascii_alphanumeric() || byte == b'_';
    if name.is_empty() || !name.bytes().all(plain) {
        return Err(unusable("an environment variable has an invalid name"));
    }
    Ok(())
}

fn at_least(version: &str, wanted: (u32, u32)) -> bool {
    let mut parts = version.split('.').map(|part| part.parse().unwrap_or(0));
    (parts.next().unwrap_or(0), parts.next().unwrap_or(0)) >= wanted
}

/// Host part of [`ClusterNode::address`]. `mlx.launch` hands it to `ssh`, so it may not look like
/// an option or contain anything but a host name or an address.
fn ssh_name(node: &ClusterNode) -> Result<String, ClusterError> {
    let address = node.address.as_str();
    let host = match address.parse::<std::net::SocketAddr>() {
        Ok(address) => address.ip().to_string(),
        Err(_) => address
            .rsplit_once(':')
            .map_or(address, |(host, _)| host)
            .to_owned(),
    };
    let plain =
        |byte: u8| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-' | b'_' | b':');
    if host.is_empty() || host.starts_with('-') || !host.bytes().all(plain) {
        return Err(unusable(format!("{} has no usable host name", node.name)));
    }
    Ok(host)
}

/// TR-46 for one machine.
fn check_node(node: &ClusterNode, peers: usize) -> Result<(), ClusterError> {
    let name = &node.name;
    let hardware = &node.hardware;
    let rdma = &hardware.rdma;
    if hardware.os != "macos" {
        return Err(unusable(format!("{name} does not run macOS; {USE_MODE_A}")));
    }
    match rdma.thunderbolt_generation {
        5.. => {}
        0 => {
            return Err(unusable(format!(
                "{name} has no Thunderbolt port and Mode B needs Thunderbolt 5; {USE_MODE_A}"
            )));
        }
        other => {
            // The common surprise: a 192 GB Mac Studio.
            let known = match &hardware.accelerator {
                localrsi_types::hardware::Accelerator::AppleGpu { chip, .. } => {
                    format!(" ({chip})")
                }
                _ => String::new(),
            };
            return Err(unusable(format!(
                "{name}{known} has Thunderbolt {other}, and RDMA needs Thunderbolt 5 on every \
                 Mac (M4 Pro, M4 Max, M3 Ultra or later); {USE_MODE_A}"
            )));
        }
    }
    if !at_least(&hardware.os_version, MACOS_MIN) || !rdma.os_supported {
        return Err(unusable(format!(
            "{name} runs macOS {}, and RDMA over Thunderbolt needs {}.{} or later",
            hardware.os_version, MACOS_MIN.0, MACOS_MIN.1
        )));
    }
    if rdma.enabled != Some(true) {
        return Err(unusable(format!("RDMA is off on {name}: {ENABLE_RDMA}")));
    }
    if rdma.devices.len() < peers {
        return Err(unusable(format!(
            "`ibv_devices` lists {} RDMA devices on {name}, and a direct cable to each of its \
             {peers} peers needs {peers}",
            rdma.devices.len()
        )));
    }
    Ok(())
}

fn check_nodes(nodes: &[ClusterNode]) -> Result<(), ClusterError> {
    if !NODES.contains(&nodes.len()) {
        return Err(unusable(format!(
            "JACCL runs on {} to {} Macs, not on {}",
            NODES.start(),
            NODES.end(),
            nodes.len()
        )));
    }
    for (i, node) in nodes.iter().enumerate() {
        if nodes[..i].iter().any(|other| other.name == node.name) {
            return Err(unusable(format!("two nodes are called {}", node.name)));
        }
        check_node(node, nodes.len() - 1)?;
    }
    Ok(())
}

/// TR-46 preflight. Returns the first unmet condition as `RdmaUnavailable`.
///
/// A [`ClusterNode`] does not say which Macs are wired to each other. So this function finds every
/// problem of a single machine, and otherwise reports that the cabling is unknown. It never calls
/// an unchecked mesh valid. [`plan_mesh`] takes the missing facts.
pub fn plan(nodes: &[ClusterNode]) -> Result<MeshPlan, ClusterError> {
    check_nodes(nodes)?;
    Err(unusable(
        "every Mac qualifies, but the cabling is unknown: run `mlx.distributed_config --over \
         thunderbolt --backend jaccl --output <file>` and plan again with its hostfile",
    ))
}

/// The complete TR-46 preflight. The same input gives the same bytes.
pub fn plan_mesh(nodes: &[ClusterNode], evidence: &MeshEvidence) -> Result<MeshPlan, ClusterError> {
    check_nodes(nodes)?;
    check_versions(nodes, evidence)?;
    let matrix = devices(nodes, evidence)?;
    let first_ip = match evidence.first_ip {
        Some(ip) => ip,
        None => ssh_name(&nodes[0])?.parse().map_err(|_| {
            unusable(format!(
                "{} needs an IP address that every other Mac reaches",
                nodes[0].name
            ))
        })?,
    };
    if first_ip.is_loopback() || first_ip.is_unspecified() {
        return Err(unusable(format!(
            "the other Macs cannot reach {} at {first_ip}",
            nodes[0].name
        )));
    }
    let hosts = nodes
        .iter()
        .zip(matrix)
        .enumerate()
        .map(|(rank, (node, rdma))| {
            Ok(Host {
                ssh: ssh_name(node)?,
                // Only rank 0 is contacted by address.
                ips: if rank == 0 {
                    vec![first_ip.to_string()]
                } else {
                    vec![]
                },
                rdma: rdma
                    .into_iter()
                    .map(|device| device.map(Devices::One))
                    .collect(),
            })
        })
        .collect::<Result<Vec<_>, ClusterError>>()?;
    Ok(MeshPlan {
        hostfile_json: serde_json::to_string_pretty(&hosts).map_err(transport)?,
        ranks: u32::try_from(nodes.len()).map_err(transport)?,
        launch_args: launch_args(HOSTFILE),
    })
}

fn launch_args(hostfile: &str) -> Vec<String> {
    ["--backend", "jaccl", "--hostfile", hostfile]
        .map(str::to_owned)
        .to_vec()
}

fn check_versions(nodes: &[ClusterNode], evidence: &MeshEvidence) -> Result<(), ClusterError> {
    let mut first: Option<(&str, &str)> = None;
    for node in nodes {
        let version = evidence
            .mlx_versions
            .get(&node.name)
            .ok_or_else(|| unusable(format!("the MLX version on {} is unknown", node.name)))?;
        match first {
            None => first = Some((&node.name, version)),
            Some((_, known)) if known == version => {}
            Some((other, known)) => {
                return Err(unusable(format!(
                    "MLX versions differ: {known} on {other}, {version} on {}",
                    node.name
                )));
            }
        }
    }
    Ok(())
}

/// `matrix[i][j]`: device of node `i` that faces node `j`. Names every missing cable.
fn devices(
    nodes: &[ClusterNode],
    evidence: &MeshEvidence,
) -> Result<Vec<Vec<Option<String>>>, ClusterError> {
    let count = nodes.len();
    let mut matrix = vec![vec![None; count]; count];
    let mut used: Vec<&Port> = vec![];
    // Sorted, so the order in which cables were observed does not matter.
    let mut cables: Vec<(&Port, &Port)> = evidence
        .cables
        .iter()
        .map(|(a, b)| if a <= b { (a, b) } else { (b, a) })
        .collect();
    cables.sort();
    cables.dedup();
    for (a, b) in cables {
        let place = |port: &Port| {
            let index = nodes
                .iter()
                .position(|node| node.name == port.node)
                .ok_or_else(|| unusable(format!("a cable ends at unknown Mac {}", port.node)))?;
            if nodes[index].hardware.rdma.devices.contains(&port.device) {
                Ok(index)
            } else {
                Err(unusable(format!(
                    "`ibv_devices` on {} does not list {}",
                    port.node, port.device
                )))
            }
        };
        let (i, j) = (place(a)?, place(b)?);
        if i == j {
            return Err(unusable(format!("a cable connects {} to itself", a.node)));
        }
        for port in [a, b] {
            if used.contains(&port) {
                return Err(unusable(format!(
                    "{} on {} is reported for two cables; JACCL needs a direct cable, not a \
                     chain or a hub",
                    port.device, port.node
                )));
            }
            used.push(port);
        }
        // A second cable between the same pair is allowed and not needed.
        if matrix[i][j].is_none() {
            matrix[i][j] = Some(a.device.clone());
            matrix[j][i] = Some(b.device.clone());
        }
    }
    let missing: Vec<String> = (0..count)
        .flat_map(|i| (i + 1..count).map(move |j| (i, j)))
        .filter(|(i, j)| matrix[*i][*j].is_none())
        .map(|(i, j)| format!("{} to {}", nodes[i].name, nodes[j].name))
        .collect();
    if missing.is_empty() {
        Ok(matrix)
    } else {
        Err(unusable(format!(
            "JACCL needs a direct Thunderbolt 5 cable between every pair; missing: {}",
            missing.join(", ")
        )))
    }
}

/// A process to start, as an argument list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LaunchSpec {
    pub mode: ClusterMode,
    pub program: String,
    pub args: Vec<String>,
    /// Remove these from the environment of the launcher. The ranks run on other machines with
    /// their own login environment, so `args` removes them there as well.
    pub env_remove: Vec<String>,
    /// OpenAI-compatible endpoint of a sharded model. `None` for training.
    pub endpoint: Option<String>,
    /// How the endpoint is registered with the inference router.
    pub backend: Option<BackendKind>,
}

/// Variables for all ranks, checked against [`FORBIDDEN_ENV`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RankEnvironment(BTreeMap<String, String>);

impl RankEnvironment {
    pub fn new(
        variables: impl IntoIterator<Item = (String, String)>,
    ) -> Result<Self, ClusterError> {
        let variables: BTreeMap<_, _> = variables.into_iter().collect();
        for (name, value) in &variables {
            check_variable(name)?;
            if value.contains(['\0', '\n']) {
                return Err(unusable(format!("the value of `{name}` is not one line")));
            }
        }
        Ok(Self(variables))
    }
}

impl MeshPlan {
    /// Writes [`HOSTFILE`] into `dir` and returns its path. Blocking.
    pub fn write_hostfile(&self, dir: &Path) -> Result<PathBuf, ClusterError> {
        files::private_dir(dir)
            .and_then(|()| files::write_atomic(dir, HOSTFILE, self.hostfile_json.as_bytes()))
            .map_err(|error| file_error(HOSTFILE, &error))
    }

    /// `mlx.launch --backend jaccl --hostfile <file> [--env K=V] -- env -u <forbidden> <command>`.
    ///
    /// `mlx.launch` passes everything after `--` to each rank, where `env -u` removes the variable
    /// that a login shell of that Mac may have set.
    fn command(
        &self,
        mode: ClusterMode,
        hostfile: &Path,
        environment: &RankEnvironment,
        command: Vec<String>,
    ) -> Result<LaunchSpec, ClusterError> {
        let hostfile = hostfile
            .to_str()
            .ok_or_else(|| unusable("the hostfile path is not UTF-8"))?;
        let mut args = launch_args(hostfile);
        for (name, value) in &environment.0 {
            args.extend(["--env".to_owned(), format!("{name}={value}")]);
        }
        args.extend(["--", "env", "-u", FORBIDDEN_ENV].map(str::to_owned));
        args.extend(command);
        Ok(LaunchSpec {
            mode,
            program: PROGRAM.to_owned(),
            args,
            env_remove: vec![FORBIDDEN_ENV.to_owned()],
            endpoint: None,
            backend: None,
        })
    }
}

/// Mode B: every Mac holds the whole model, and `all_sum` adds the LoRA gradients (TR-48).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataParallelJob {
    /// Command of the `rlvr-mlx` worker, which every rank runs. Rank 0 talks to the core.
    pub worker: Vec<String>,
    /// Sequences per step over all ranks together. Must divide evenly.
    pub global_batch: u32,
    pub environment: RankEnvironment,
}

/// Command of Mode B. Nothing runs it in v0.1: `rlvr-mlx` trains on one Mac (`11`, M-3).
pub fn data_parallel(
    plan: &MeshPlan,
    hostfile: &Path,
    job: DataParallelJob,
) -> Result<LaunchSpec, ClusterError> {
    if job.worker.first().is_none_or(|program| {
        // It would be read as an option of `env`, or as an assignment.
        program.is_empty() || program.starts_with('-') || program.contains('=')
    }) {
        return Err(unusable("the training worker has no valid command"));
    }
    if job.global_batch == 0 || !job.global_batch.is_multiple_of(plan.ranks) {
        return Err(unusable(format!(
            "a batch of {} sequences cannot be shared evenly by {} Macs",
            job.global_batch, plan.ranks
        )));
    }
    plan.command(
        ClusterMode::JacclDataParallel,
        hostfile,
        &job.environment,
        job.worker,
    )
}

/// Mode C: a model too large for one Mac, as the teacher of `TrainMethod::Distill` or as a swarm
/// model. Never used for training.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TeacherJob {
    /// Model name or path, as `mlx_lm` takes it.
    pub model: String,
    pub port: u16,
    pub environment: RankEnvironment,
}

/// `cluster jaccl launch`. The endpoint is on the loopback address of the first Mac, which must
/// be the one that runs `localrsi`.
pub fn teacher(
    plan: &MeshPlan,
    hostfile: &Path,
    job: TeacherJob,
) -> Result<LaunchSpec, ClusterError> {
    if job.model.is_empty() || job.model.starts_with('-') || job.model.contains(['\0', '\n']) {
        return Err(unusable("the model name is not valid"));
    }
    if job.port == 0 {
        return Err(unusable("the teacher needs a fixed port"));
    }
    let port = job.port.to_string();
    let command = [
        "python",
        "-m",
        "mlx_lm",
        "server",
        "--model",
        &job.model,
        "--host",
        "127.0.0.1",
        "--port",
        &port,
    ]
    .map(str::to_owned)
    .to_vec();
    let spec = plan.command(
        ClusterMode::ShardedInference,
        hostfile,
        &job.environment,
        command,
    )?;
    Ok(LaunchSpec {
        endpoint: Some(format!("http://127.0.0.1:{port}")),
        backend: Some(BackendKind::ClusterShard),
        ..spec
    })
}
