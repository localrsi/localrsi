//! The source of a run, opened before the run has a name.
//!
//! The ID of a run is derived from its data (`11`, H-1), so the data is read first. Until then the
//! copies that the fabric makes of it are in a private directory of the project that no run owns.

use std::{
    fs::{File, TryLockError},
    path::{Path, PathBuf},
    sync::Arc,
};

use localrsi_data_fabric as fabric;
use localrsi_sandbox::WorkerSandbox;
use localrsi_swarm::store::private;
use localrsi_types::{
    id::{ContentHash, RunId},
    store::{MemoStore, RunRecord},
    swarm::{RunReceipt, RunStatus},
};

use crate::{
    app::{App, executable},
    cli::Exit,
    discover::read_receipt,
    exit::refuse,
    host::Footprint,
};

/// `opening/<n>`, held by one process at a time. A process that was killed leaves its copies, and
/// the next one that opens a source there clears them first.
pub struct Slot {
    dir: PathBuf,
    /// Released by the kernel when the process ends.
    _lock: File,
}

impl Slot {
    pub fn take(app: &App) -> anyhow::Result<Self> {
        let root = app.project.join("opening");
        for n in 0u32.. {
            let dir = root.join(n.to_string());
            app.private_dir(&dir)?;
            let lock = private::create(&dir.join("lock"))?;
            match lock.try_lock() {
                Ok(()) => return Ok(Self { dir, _lock: lock }),
                Err(TryLockError::WouldBlock) => {}
                Err(TryLockError::Error(error)) => return Err(error.into()),
            }
        }
        Err(refuse(Exit::Failure, "no free directory to open a source"))
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Opens the source of `config`, whose `run_dir` is [`Slot::dir`].
    pub async fn open(
        self,
        app: &App,
        config: fabric::SourceConfig,
        pins: fabric::SplitPins,
        memo_bytes: u64,
    ) -> anyhow::Result<Opened> {
        let before = Footprint::now();
        let source = fabric::open_pinned(config, pins, deps(app, None, memo_bytes)?).await?;
        Ok(Opened {
            source,
            before,
            slot: self,
        })
    }
}

/// An open source without a run.
pub struct Opened {
    source: fabric::OpenSource,
    /// Memory of the process before the source was opened. What came after is data plane.
    pub before: Option<Footprint>,
    slot: Slot,
}

impl Opened {
    pub fn identity(&self) -> ContentHash {
        self.source.identity()
    }

    /// Hands the source to its run. Keep the slot until the source is sealed.
    pub fn enter(
        self,
        run_dir: &Path,
        memo: Arc<dyn MemoStore>,
    ) -> (fabric::OpenSource, Option<Slot>) {
        (self.source.into_run(run_dir, memo), Some(self.slot))
    }
}

/// What the fabric needs to open and seal a source. SBX-13: the Vault Gate has a sandbox of its
/// own, one worker per job, no message text.
pub fn deps(
    app: &App,
    memo: Option<Arc<dyn MemoStore>>,
    memo_memory_bytes: u64,
) -> anyhow::Result<fabric::FabricDeps> {
    Ok(fabric::FabricDeps {
        redactor: app.redactor.clone(),
        sandbox: Arc::new(WorkerSandbox::for_gate(executable()?)),
        clock: app.clock.clone(),
        memo,
        memo_memory_bytes,
    })
}

/// The ID of a run: its configuration, its seed, its command and the data it reads.
pub fn run_id(config_hash: ContentHash, seed: u64, command: u32, source: ContentHash) -> RunId {
    RunId::derive(&[
        &config_hash.0,
        &seed.to_le_bytes(),
        &command.to_le_bytes(),
        &source.0,
    ])
}

/// The stored receipt of a run that is complete. Refused with the policy exit when the source that
/// is open now is not the data the receipt speaks about (`11`, H-1).
pub fn finished(
    run_dir: &Path,
    record: &RunRecord,
    dataset: ContentHash,
) -> anyhow::Result<Option<RunReceipt>> {
    if record.status != RunStatus::Completed || !run_dir.join("receipt.json").exists() {
        return Ok(None);
    }
    let receipt = read_receipt(run_dir)?;
    if record.dataset_fingerprint != Some(dataset) || receipt.dataset_fingerprint != dataset {
        return Err(refuse(
            Exit::Policy,
            format!(
                "run {} is complete, and the source is no longer the data it was made from. Its \
                 receipt is not a result for this data; start a new run",
                record.run.run_id
            ),
        ));
    }
    Ok(Some(receipt))
}
