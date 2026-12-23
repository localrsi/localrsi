//! The Sealed Vault as a capability: a ticket that opens once, and an open vault that reads once.

use std::{future::Future, pin::Pin};

use async_trait::async_trait;
use localrsi_types::{
    data::{LabeledHoldout, VaultEvidence, VaultSplitReport},
    error::{DataError, StoreError},
    id::{ContentHash, RunId},
    store::{RunStore, VaultCharge, VaultLedger},
    swarm::RunPhase,
    verify::{FrozenComparison, FrozenFinalists, StatTest},
};

/// The Sealed Vault, as a capability that can be used once.
///
/// Not `Clone`, `Debug` or `Serialize`. Both reads consume it. It lives in this crate, not in
/// `localrsi-types`, so `localrsi-verifier`, `localrsi-specialize`, `localrsi-inference` and
/// `localrsi-cluster` cannot name it: they do not depend on this crate.
#[async_trait]
pub trait SealedVault: Send + Sync {
    fn report(&self) -> &VaultSplitReport;

    /// Runs each frozen measurement and its vault checks once, in finalist order. `tests` is
    /// `Verifier::vault_tests` for the charge: a finalist without a test gets an entry without a
    /// sample or checks, and none of its queries runs (P2-M4).
    async fn evaluate(
        self: Box<Self>,
        frozen: &FrozenFinalists,
        tests: &[Option<StatTest>],
    ) -> Result<Vec<VaultEvidence>, DataError>;

    async fn open_comparison(
        self: Box<Self>,
        frozen: &FrozenComparison,
    ) -> Result<LabeledHoldout, DataError>;
}

/// A right to open the Vault later. Holds a location, not a resource:
/// no file, connection, pool or `SessionContext` exists until `open` succeeds.
#[async_trait]
pub trait VaultTicket: Send + Sync {
    fn report(&self) -> &VaultSplitReport;

    /// Reads the run, the freeze and the charge from disk and compares them. The caller cannot
    /// supply them, so a bug in the caller cannot open the Vault early.
    async fn open(
        self: Box<Self>,
        run: RunId,
        runs: &dyn RunStore,
        ledger: &dyn VaultLedger,
    ) -> Result<Box<dyn SealedVault>, DataError>;
}

/// Proof that the stored run, freeze and ledger charge agree. Only [`VaultPermit::check`] makes
/// one, and it cannot be copied.
pub struct VaultPermit {
    freeze_hash: ContentHash,
    charge: VaultCharge,
}

fn refuse(reason: &str) -> DataError {
    DataError::Split {
        reason: format!("the vault stays closed: {reason}"),
    }
}

fn unreadable(_: StoreError) -> DataError {
    refuse("the run or its ledger entry cannot be read")
}

impl VaultPermit {
    /// The conditions of `VaultTicket::open` (`03`, section 5.2): the stored phase is `Gate`, a
    /// freeze exists, its body hashes to `freeze_hash`, its split and vault are the ticket's, and
    /// the ledger was charged for it with the same `m_run`. A freeze without finalists is not a
    /// use of the vault, so it opens nothing.
    pub async fn check(
        report: &VaultSplitReport,
        run: RunId,
        runs: &dyn RunStore,
        ledger: &dyn VaultLedger,
    ) -> Result<Self, DataError> {
        let record = runs.run(run).await.map_err(unreadable)?;
        if record.run.run_id != run || record.phase != RunPhase::Gate {
            return Err(refuse("the run is not in phase gate"));
        }
        let frozen = runs.frozen(run).await.map_err(unreadable)?;
        let (Some(frozen), Some(freeze_hash)) = (frozen, record.freeze_hash) else {
            return Err(refuse("the run has no freeze"));
        };
        if hash_freeze(&frozen)? != freeze_hash || frozen.run_id != run {
            return Err(refuse("the freeze does not match its hash"));
        }
        if frozen.split_hash != report.split_hash
            || record.split_hash != Some(report.split_hash)
            || frozen.vault_fingerprint != report.vault_fingerprint
        {
            return Err(refuse("the freeze is for another split or vault"));
        }
        if frozen.finalists.is_empty() {
            return Err(refuse("there are no finalists"));
        }
        let charge = ledger.find(freeze_hash).await.map_err(unreadable)?;
        let charge = charge.ok_or_else(|| refuse("the ledger was not charged"))?;
        if charge.m_run != frozen.m_run {
            return Err(refuse("the ledger charge is for another number of tests"));
        }
        Ok(Self {
            freeze_hash,
            charge,
        })
    }

    #[must_use]
    pub fn freeze_hash(&self) -> ContentHash {
        self.freeze_hash
    }

    #[must_use]
    pub fn charge(&self) -> VaultCharge {
        self.charge
    }
}

fn hash_freeze(frozen: &FrozenFinalists) -> Result<ContentHash, DataError> {
    ContentHash::of_json("localrsi.freeze.v1", frozen)
        .map_err(|_| refuse("the freeze cannot be hashed"))
}

type Opening = Pin<Box<dyn Future<Output = Result<Box<dyn SealedVault>, DataError>> + Send>>;
type Opener = Box<dyn FnOnce(VaultPermit) -> Opening + Send + Sync>;

/// A [`VaultTicket`] that runs the checks, then calls `opener` once.
///
/// `opener` holds the location of the vault and creates the first resource. It gets the
/// [`VaultPermit`], so it cannot run before the checks have passed. The vault it returns is
/// bound to the freeze that was checked: `evaluate` refuses any other list of finalists.
pub struct GateTicket {
    report: VaultSplitReport,
    opener: Opener,
}

impl GateTicket {
    pub fn new<F, Fut>(report: VaultSplitReport, opener: F) -> Self
    where
        F: FnOnce(VaultPermit) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Box<dyn SealedVault>, DataError>> + Send + 'static,
    {
        Self {
            report,
            opener: Box::new(move |permit| Box::pin(opener(permit))),
        }
    }
}

#[async_trait]
impl VaultTicket for GateTicket {
    fn report(&self) -> &VaultSplitReport {
        &self.report
    }

    async fn open(
        self: Box<Self>,
        run: RunId,
        runs: &dyn RunStore,
        ledger: &dyn VaultLedger,
    ) -> Result<Box<dyn SealedVault>, DataError> {
        let permit = VaultPermit::check(&self.report, run, runs, ledger).await?;
        let freeze_hash = permit.freeze_hash;
        let vault = (self.opener)(permit).await?;
        if *vault.report() != self.report {
            return Err(refuse("the opened vault is not the one on the ticket"));
        }
        Ok(Box::new(BoundVault { freeze_hash, vault }))
    }
}

struct BoundVault {
    freeze_hash: ContentHash,
    vault: Box<dyn SealedVault>,
}

#[async_trait]
impl SealedVault for BoundVault {
    fn report(&self) -> &VaultSplitReport {
        self.vault.report()
    }

    async fn evaluate(
        self: Box<Self>,
        frozen: &FrozenFinalists,
        tests: &[Option<StatTest>],
    ) -> Result<Vec<VaultEvidence>, DataError> {
        if hash_freeze(frozen)? != self.freeze_hash {
            return Err(refuse("these finalists were not frozen"));
        }
        if tests.len() != frozen.finalists.len() {
            return Err(refuse("one test per finalist is chosen before it opens"));
        }
        self.vault.evaluate(frozen, tests).await
    }

    /// Refused. The checks above cover a freeze of finalists, and `RunStore` stores no frozen
    /// comparison to check against.
    async fn open_comparison(
        self: Box<Self>,
        _frozen: &FrozenComparison,
    ) -> Result<LabeledHoldout, DataError> {
        Err(refuse("this ticket was charged for finalists"))
    }
}
