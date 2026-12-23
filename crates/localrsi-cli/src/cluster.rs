//! `cluster` (PRD section 2.8, FR-078 to FR-083).
//!
//! `init` runs the coordinator's pairing window; `train --cluster` binds the same address for a
//! job. Workers hold an identity and a model, never data (`04` section 9).

use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use localrsi_cluster::{
    Coordinator, CoordinatorConfig,
    jaccl::{self, MeshEvidence, MeshPlan},
};
use localrsi_types::{
    cluster::ClusterNode,
    id::{RunId, TrainingJobId},
    store::ProjectStore,
};

use crate::{
    app::App,
    cli::{BackendArgs, ClusterCommand, Exit, JacclCommand, ProviderArg},
    exit::refuse,
};

/// Cluster gRPC; pairing listens one port above (FR-078).
pub const DEFAULT_BIND: &str = "0.0.0.0:7979";
const BIND_VARIABLE: &str = "LOCALRSI_CLUSTER_BIND";
/// Versions a rollout may lag behind the trainer (TR-41).
pub const MAX_STALENESS: u64 = 2;
const TEACHER_PORT: u16 = 8090;

pub fn bind_address() -> anyhow::Result<SocketAddr> {
    let text = std::env::var(BIND_VARIABLE).unwrap_or_else(|_| DEFAULT_BIND.to_owned());
    text.parse()
        .map_err(|_| refuse(Exit::Usage, format!("{BIND_VARIABLE} is not host:port")))
}

pub fn identity_dir(app: &App) -> PathBuf {
    app.project.join("cluster").join("coordinator")
}

fn worker_dir(app: &App) -> PathBuf {
    app.project.join("cluster").join("worker")
}

/// The project registry, through a run of its own so that no discovery lock is taken.
pub async fn project_store(app: &App) -> anyhow::Result<Arc<dyn ProjectStore>> {
    let registry = RunId::derive(&[b"cluster registry"]);
    let stores = localrsi_swarm::open_sqlite(&app.project, registry, app.clock.clone()).await?;
    Ok(stores.project)
}

pub async fn run(app: &App, command: ClusterCommand) -> anyhow::Result<Exit> {
    match command {
        ClusterCommand::Init => init(app).await,
        ClusterCommand::Join { coordinator, code } => join(app, &coordinator, &code).await,
        ClusterCommand::Status => status(app).await,
        ClusterCommand::Jaccl(JacclCommand::Plan { hostfile }) => {
            let plan = mesh(app, hostfile.as_deref()).await?;
            let written = write_hostfile(app, &plan)?;
            app.emit(&serde_json::json!({
                "ranks": plan.ranks,
                "hostfile": written,
                "launch_args": plan.launch_args,
            }))?;
            app.say(format!(
                "full mesh of {} Macs; hostfile {}\n{}",
                plan.ranks,
                written.display(),
                plan.hostfile_json
            ));
            Ok(Exit::Success)
        }
        ClusterCommand::Jaccl(JacclCommand::Launch { model }) => launch(app, model).await,
    }
}

async fn init(app: &App) -> anyhow::Result<Exit> {
    let project = project_store(app).await?;
    let coordinator = Coordinator::bind(
        CoordinatorConfig {
            bind: bind_address()?,
            identity_dir: identity_dir(app),
            job_id: TrainingJobId::derive(&[b"pairing", &app.seed.to_le_bytes()]),
            max_staleness: MAX_STALENESS,
        },
        project.clone(),
        app.clock.clone(),
    )
    .await?
    .with_redactor(app.redactor.clone());
    let code = coordinator.invite().await?;
    let pairing = coordinator
        .pairing_address()
        .map_or_else(|| "?".to_owned(), |address| address.to_string());
    app.emit(&serde_json::json!({
        "code": code,
        "pairing_address": pairing,
        "valid_seconds": localrsi_cluster::CODE_VALID.as_secs(),
    }))?;
    // The code goes to the terminal only: it is a one-time secret for a person to copy.
    eprintln!(
        "join code: {code}\non each worker: localrsi cluster join {pairing} --code {code}\n\
         the code is valid for {} minutes; Ctrl-C ends pairing",
        localrsi_cluster::CODE_VALID.as_secs() / 60
    );
    let mut seen = project.nodes().await?.len();
    let deadline = tokio::time::Instant::now() + localrsi_cluster::CODE_VALID;
    loop {
        tokio::select! {
            () = app.cancel.cancelled() => break,
            () = tokio::time::sleep_until(deadline) => break,
            () = tokio::time::sleep(Duration::from_secs(1)) => {}
        }
        let nodes = project.nodes().await?;
        for node in nodes.iter().skip(seen) {
            app.note(format!("paired {} at {}", node.name, node.address));
        }
        seen = nodes.len();
    }
    coordinator.shutdown().await;
    app.say(format!("{seen} paired nodes"));
    Ok(Exit::Success)
}

fn node_name() -> String {
    std::env::var("LOCALRSI_NODE_NAME")
        .or_else(|_| std::env::var("HOSTNAME"))
        .unwrap_or_else(|_| "worker".to_owned())
}

async fn join(app: &App, coordinator: &str, code: &str) -> anyhow::Result<Exit> {
    let address = tokio::net::lookup_host(coordinator)
        .await
        .map_err(|_| refuse(Exit::Usage, "the coordinator is not host:port"))?
        .next()
        .ok_or_else(|| refuse(Exit::Usage, "the coordinator address does not resolve"))?;
    let dir = worker_dir(app);
    app.private_dir(&dir)?;
    localrsi_cluster::join(address, code, &node_name(), dir.clone()).await?;
    let cluster = localrsi_cluster::joined_coordinator(&dir)?;
    app.say(format!("paired with {cluster}"));
    let (hardware, plan) = crate::probe::detect().await?;
    let local = BackendArgs {
        provider: ProviderArg::Local,
        endpoint: None,
        api_key_env: None,
        max_dollars: None,
        hybrid_frontier: None,
    };
    let backends = match crate::model::connect(app, &local, None, Some(&hardware), Some(&plan))
        .await
    {
        Ok(backends) => backends,
        Err(error) => {
            app.note(format!(
                    "no local model to serve ({error:#}); start one and run `localrsi cluster join` again"
                ));
            return Ok(Exit::Success);
        }
    };
    app.note("serving rollouts; Ctrl-C stops");
    localrsi_cluster::serve_worker(cluster, dir, backends.primary, hardware, app.cancel.clone())
        .await?;
    Ok(Exit::Success)
}

async fn status(app: &App) -> anyhow::Result<Exit> {
    let nodes = project_store(app).await?.nodes().await?;
    app.emit(&nodes)?;
    if nodes.is_empty() {
        app.say("no paired nodes; run `localrsi cluster init`");
        return Ok(Exit::Success);
    }
    let mut table = format!(
        "{:<20} {:<16} {:<9} {:>5} {:>8} {:>12}\n",
        "node", "role", "state", "slots", "adapter", "link MB/s"
    );
    for node in &nodes {
        table.push_str(&format!(
            "{:<20} {:<16} {:<9} {:>5} {:>8} {:>12.1}\n",
            node.name,
            format!("{:?}", node.role),
            format!("{:?}", node.state),
            node.slots,
            node.adapter_version,
            node.link_bytes_per_second as f64 / 1e6
        ));
    }
    app.say(table.trim_end());
    Ok(Exit::Success)
}

/// FR-083: every check of TR-46, on the paired nodes and the cabling evidence.
pub async fn mesh(app: &App, hostfile: Option<&Path>) -> anyhow::Result<MeshPlan> {
    let nodes: Vec<ClusterNode> = project_store(app).await?.nodes().await?;
    let plan = match hostfile {
        Some(file) => {
            let json = std::fs::read_to_string(file)
                .map_err(|_| refuse(Exit::Usage, format!("{} cannot be read", file.display())))?;
            let evidence = MeshEvidence::from_hostfile(&nodes, &json)?;
            jaccl::plan_mesh(&nodes, &evidence)
        }
        None => jaccl::plan(&nodes),
    };
    plan.map_err(|error| {
        refuse(
            Exit::Preflight,
            format!(
                "{error}\nRDMA over Thunderbolt 5 is enabled by you, never by localrsi: use the \
                 switch in System Settings (macOS 26.2+), or `rdma_ctl enable` from macOS Recovery"
            ),
        )
    })
}

fn write_hostfile(app: &App, plan: &MeshPlan) -> anyhow::Result<PathBuf> {
    Ok(plan.write_hostfile(&app.project.join("cluster"))?)
}

async fn launch(app: &App, model: String) -> anyhow::Result<Exit> {
    let plan = mesh(app, None).await?;
    let hostfile = write_hostfile(app, &plan)?;
    let spec = jaccl::teacher(
        &plan,
        &hostfile,
        jaccl::TeacherJob {
            model,
            port: TEACHER_PORT,
            environment: jaccl::RankEnvironment::default(),
        },
    )?;
    let mut command = tokio::process::Command::new(&spec.program);
    command.args(&spec.args).kill_on_drop(true);
    for name in &spec.env_remove {
        command.env_remove(name);
    }
    let mut child = command
        .spawn()
        .map_err(|_| refuse(Exit::Preflight, format!("`{}` cannot start", spec.program)))?;
    app.say(format!(
        "sharded model serving at {}; Ctrl-C stops",
        spec.endpoint.as_deref().unwrap_or("?")
    ));
    tokio::select! {
        () = app.cancel.cancelled() => {
            child.kill().await?;
            Ok(Exit::Success)
        }
        status = child.wait() => {
            let status = status?;
            Ok(if status.success() { Exit::Success } else { Exit::Failure })
        }
    }
}
