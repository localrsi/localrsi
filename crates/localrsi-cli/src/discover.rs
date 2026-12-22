//! `discover`, from `Connect` to `Report`.

use std::{num::NonZeroUsize, path::PathBuf, sync::Arc};

use localrsi_data_fabric as fabric;
use localrsi_types::{
    hardware::{HostPort, HostSample},
    id::{ContentHash, RunId},
    redact::Redactor,
    sandbox::SandboxExecutor,
    store::NewRun,
    swarm::{RunConfig, RunPhase, RunReceipt, SwarmConfig, SwarmEvent},
    time::{Clock, UnixMillis},
    verify::Verifier,
};
use tokio::sync::broadcast;
use tokio_util::sync::CancellationToken;

struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> UnixMillis {
        let elapsed = std::time::UNIX_EPOCH.elapsed().unwrap_or_default();
        UnixMillis(i64::try_from(elapsed.as_millis()).unwrap_or(i64::MAX))
    }
}

/// Process and system values come from `localrsi-probe`, data-plane bytes from the fabric.
struct HostMonitor {
    data_plane: fabric::DataPlane,
}

impl HostPort for HostMonitor {
    fn sample(&self) -> HostSample {
        HostSample {
            data_plane_bytes: self.data_plane.resident_bytes(),
            ..localrsi_probe::sample_host()
        }
    }

    fn limit_memo(&self, percent: u8) {
        self.data_plane.limit_memo(percent);
    }
}

pub async fn discover(
    config: SwarmConfig,
    source: fabric::SourceConfig,
    model: localrsi_types::inference::ModelDescriptor,
    project_dir: PathBuf,
    cancel: CancellationToken,
) -> anyhow::Result<RunReceipt> {
    let clock: Arc<dyn Clock> = Arc::new(SystemClock);
    let redactor: Arc<dyn Redactor> = Arc::new(localrsi_redact::ByteRedactor);
    let verifier: Arc<dyn Verifier> = Arc::new(localrsi_verifier::StandardVerifier);
    let sandbox: Arc<dyn SandboxExecutor> = Arc::new(localrsi_sandbox::WorkerSandbox::new(
        std::env::current_exe()?,
        NonZeroUsize::MIN,
    ));

    let run = RunConfig::Discover {
        config: Box::new(config.clone()),
    };
    let config_hash = ContentHash::of_json("localrsi.config.v1", &run)?;
    let run_id = RunId::derive(&[
        &config_hash.0,
        &config.seed.to_le_bytes(),
        &0u32.to_le_bytes(),
    ]);
    let stores = localrsi_swarm::open_sqlite(&project_dir, run_id, clock.clone()).await?;
    stores
        .runs
        .create_run(&NewRun {
            run_id,
            config: run,
            config_hash,
            code_version: env!("CARGO_PKG_VERSION").to_owned(),
        })
        .await?;
    let lease = stores.runs.acquire_lease(run_id, "cli", 15_000).await?;

    let open = fabric::open(
        source,
        fabric::FabricDeps {
            redactor: redactor.clone(),
            sandbox: sandbox.clone(),
            clock: clock.clone(),
            memo: Some(stores.memo.clone()),
            memo_memory_bytes: 64 << 20,
        },
    )
    .await?;
    stores
        .runs
        .advance_phase(&lease, RunPhase::Connect, RunPhase::Seal)
        .await?;
    let split = open.propose_split(config.seed, config.split)?;
    let dataset = open.catalog().dataset_fingerprint;
    let sealed = open.seal(split, false).await?;
    anyhow::ensure!(
        // Strongest level first in the ordering.
        sealed.report.isolation <= config.min_isolation,
        "vault isolation is weaker than required"
    );
    stores
        .runs
        .seal(&lease, dataset, sealed.report.split_hash)
        .await?;

    let backend = localrsi_inference::connect(
        model,
        localrsi_inference::ConnectOptions {
            egress: config.egress,
            api_key: None,
            max_slots: 128,
            redactor: redactor.clone(),
        },
    )
    .await?;
    let mut nonce_key = [0u8; 32];
    getrandom::fill(&mut nonce_key)?;
    // The ticket moves into the gate here. No other value in this function can reach the vault,
    // and nothing is open yet.
    let gate = localrsi_swarm::Gate::new(
        sealed.vault,
        stores.clone(),
        lease.clone(),
        verifier.clone(),
    );
    let (events, observer) = broadcast::channel::<SwarmEvent>(1024);
    let (snapshots, snapshot_source) = localrsi_swarm::snapshot_channel(run_id);
    let (control, commands) = localrsi_swarm::command_channel();
    let tui = tokio::spawn(localrsi_tui::run(
        run_id,
        stores.runs.clone(),
        Some(localrsi_tui::LiveView {
            events: observer,
            snapshots: snapshot_source,
            control,
        }),
    ));
    let receipt = localrsi_swarm::discover(
        config,
        localrsi_swarm::SwarmDeps {
            stores,
            lease,
            discovery: sealed.discovery,
            routes: vec![localrsi_swarm::Route {
                backend,
                adapter: None,
                max_lanes: 16,
                cost_milli: 1_000,
                falsify: true,
            }],
            sandbox,
            verifier,
            redactor,
            clock,
            host: Arc::new(HostMonitor {
                data_plane: sealed.data_plane,
            }),
            nonce_key,
            events,
            snapshots,
            commands,
        },
        gate,
        cancel,
    )
    .await?;
    tui.await??;
    Ok(receipt)
}
