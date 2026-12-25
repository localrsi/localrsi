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
use localrsi_swarm::{Population, PopulationRule, Stores, store::private};
use localrsi_types::{
    id::{ContentHash, RunId},
    store::{MemoStore, RunRecord},
    swarm::{RunReceipt, RunStatus},
};

use crate::{
    app::{App, executable, write_atomic},
    cli::Exit,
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

/// Joins the lineage of a sealed source to every earlier one of the same data, before anything is
/// charged (VLT-51, VLT-55).
pub async fn inherit(
    app: &App,
    stores: &Stores,
    sealed: &fabric::SealedSource,
) -> anyhow::Result<()> {
    let lineage = sealed.report.lineage;
    stores
        .inherit_lineages(lineage, &sealed.former_lineages)
        .await?;
    let rule = PopulationRule {
        version: fabric::POPULATION_VERSION,
        compare: |one, other| match fabric::compare_populations(one, other) {
            fabric::Population::Same => Population::Same,
            fabric::Population::NotExcluded => Population::NotExcluded,
            fabric::Population::Other => Population::Other,
        },
    };
    let kin = stores
        .inherit_populations(lineage, &sealed.populations, rule)
        .await?;
    // Not how many tests, and nothing about the rows.
    if kin.not_excluded > 0 {
        app.note(format!(
            "the Vault ledger cannot tell whether this data is new or {} earlier version(s) of it \
             with other columns, so their tests and looks count here too (VLT-55); use another \
             `--project` for unrelated data",
            kin.not_excluded
        ));
    }
    Ok(())
}

const RECEIPT: &str = "receipt.json";

/// What a command that would return a stored receipt has in front of it.
pub struct Asked {
    /// Of the configuration and of the source as it is open now ([`run_id`]).
    pub run_id: RunId,
    pub config_hash: ContentHash,
    pub dataset: ContentHash,
}

/// The receipt of a run that is complete, from its store. Refused with the policy exit unless
/// everything that names the run is what it was (`11`, H-1): the configuration, the data, the
/// ontology, the server and `--snapshot`. That is asked of every run that is complete, whatever its
/// directory holds: without `receipt.json` such a run used to go on, and another ontology got the
/// old result (`11f`, H-1). A copy in the directory has to say the same as the store.
pub async fn finished(
    run_dir: &Path,
    stores: &Stores,
    record: &RunRecord,
    asked: &Asked,
) -> anyhow::Result<Option<RunReceipt>> {
    if record.status != RunStatus::Completed {
        return Ok(None);
    }
    let run = &record.run;
    let changed = |why: &str| {
        refuse(
            Exit::Policy,
            format!(
                "run {} is complete, and {why}. Its receipt is not a result for this; start a new \
                 run",
                run.run_id
            ),
        )
    };
    if record.dataset_fingerprint != Some(asked.dataset) {
        return Err(changed("the source is no longer the data it was made from"));
    }
    if run.config_hash != asked.config_hash {
        return Err(changed("this command has another configuration"));
    }
    if run.run_id != asked.run_id {
        return Err(changed(
            "the reviewed ontology, the server or `--snapshot` is not what it was made with",
        ));
    }
    let Some(stored) = stores.closing_receipt(run.run_id).await? else {
        return Err(changed("its store has no receipt"));
    };
    let receipt: RunReceipt = serde_json::from_str(&stored)?;
    let own = receipt.run_id == run.run_id
        && receipt.config_hash == run.config_hash
        && receipt.config == run.config
        && receipt.dataset_fingerprint == asked.dataset
        && record.split_hash == Some(receipt.split_hash);
    if !own {
        return Err(changed("the receipt in its store is that of another run"));
    }
    let copy = match std::fs::read(run_dir.join(RECEIPT)) {
        Ok(copy) => serde_json::from_slice(&copy).ok(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Some(receipt)),
        Err(error) => return Err(error.into()),
    };
    if copy.as_ref() != Some(&receipt) {
        return Err(changed(
            "the receipt in its directory is that of another run, or was changed",
        ));
    }
    Ok(Some(receipt))
}

/// Writes the copy of the receipt again if it is gone.
pub fn restore(run_dir: &Path, receipt: &RunReceipt) -> anyhow::Result<()> {
    let path = run_dir.join(RECEIPT);
    if path.exists() {
        return Ok(());
    }
    write_atomic(&path, &serde_json::to_vec_pretty(receipt)?)
}
