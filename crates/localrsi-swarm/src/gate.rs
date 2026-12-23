//! The Vault Gate: freeze, charge, open, evaluate, certify (spec `08`, sections 6.1 and 6.3).
//!
//! [`next`] decides the order from what is on disk. Production and the simulation share it. No
//! agent, model client or prompt can reach anything in this file.

use std::sync::{Arc, Mutex, PoisonError};

use async_trait::async_trait;
use localrsi_sql_vault::VaultTicket;
use localrsi_types::{
    data::{VaultEvidence, VaultSplitReport},
    error::{LocalRsiError, NumError, StoreError, SwarmError, VerifyError},
    id::{ContentHash, HypothesisId},
    num::{PValue, UnitF64},
    store::{Lease, VaultCharge, VaultClaim},
    swarm::RunPhase,
    verify::{
        Certification, CertificationInput, DiscoveryScreen, FrozenComparison, FrozenFinalists,
        PairedComparison, Predictor, VaultGate, Verifier,
    },
};

use crate::Stores;

/// What is on disk, and what this process has in memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct GateProgress {
    pub(crate) frozen: bool,
    /// The stored phase is `Gate`.
    pub(crate) in_gate: bool,
    pub(crate) charged: bool,
    /// The evidence is in memory. It is never written, so a crash loses it.
    pub(crate) evaluated: bool,
    pub(crate) certified: bool,
    pub(crate) finalists: usize,
    /// The planted bug of section 11.3.
    #[cfg(test)]
    pub(crate) opens_early: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GateStep {
    Freeze,
    Advance,
    Charge,
    /// Open the ticket and evaluate every finalist once.
    Open,
    Certify,
    Done,
}

/// Each step is durable before the next one starts. After a crash, the same steps are found again.
pub(crate) const fn next(progress: &GateProgress) -> GateStep {
    if progress.certified {
        return GateStep::Done;
    }
    if !progress.frozen {
        return GateStep::Freeze;
    }
    if !progress.in_gate {
        return GateStep::Advance;
    }
    #[cfg(test)]
    if progress.opens_early && !progress.evaluated && progress.finalists > 0 {
        return GateStep::Open;
    }
    if !progress.charged {
        return GateStep::Charge;
    }
    // Without finalists the Vault stays closed and no look is used.
    if progress.finalists > 0 && !progress.evaluated {
        return GateStep::Open;
    }
    GateStep::Certify
}

/// Stage 1 of the two-stage protocol (spec `05`, section 5): at most `max` of the survivors whose
/// Discovery p-value is at most `min(0.05, max / M)`, in order of their IDs. Ties at the cut go to
/// the smaller ID. A function of Discovery results only.
pub(crate) fn screen(
    survivors: impl IntoIterator<Item = (PValue, HypothesisId)>,
    m_run: u64,
    max: u32,
) -> Result<(DiscoveryScreen, Vec<HypothesisId>), NumError> {
    let share = f64::from(max) / m_run.max(1) as f64;
    let screen = DiscoveryScreen {
        max_finalists: max,
        p_threshold: UnitF64::new(share.min(0.05))?,
    };
    // Compared as logarithms, because tiny p-values underflow to 0.
    let limit = screen.p_threshold.get().log10();
    let mut chosen: Vec<_> = survivors
        .into_iter()
        .filter(|(p, _)| p.log10_p() <= limit)
        .collect();
    chosen.sort_by(|(p, id), (q, other)| p.log10_p().total_cmp(&q.log10_p()).then(id.cmp(other)));
    chosen.truncate(max as usize);
    let mut ids: Vec<HypothesisId> = chosen.into_iter().map(|(_, id)| id).collect();
    ids.sort_unstable();
    Ok((screen, ids))
}

pub(crate) fn freeze_hash(frozen: &FrozenFinalists) -> Result<ContentHash, StoreError> {
    Ok(ContentHash::of_json("localrsi.freeze.v1", frozen)?)
}

/// Implements [`VaultGate`]. The only owner of the vault.
pub struct Gate {
    /// Taken by the one opening.
    ticket: Mutex<Option<Box<dyn VaultTicket>>>,
    report: VaultSplitReport,
    stores: Stores,
    lease: Lease,
    verifier: Arc<dyn Verifier>,
}

impl Gate {
    /// Opens nothing. The vault is opened inside `certify` and `compare`, after the charge.
    #[must_use]
    pub fn new(
        ticket: Box<dyn VaultTicket>,
        stores: Stores,
        lease: Lease,
        verifier: Arc<dyn Verifier>,
    ) -> Self {
        let report = ticket.report().clone();
        Self {
            ticket: Mutex::new(Some(ticket)),
            report,
            stores,
            lease,
            verifier,
        }
    }

    /// Which split the ticket is for. Holds no value of the Vault.
    pub(crate) const fn report(&self) -> &VaultSplitReport {
        &self.report
    }

    /// Section 6.3, tier B. A repeat returns the stored charge.
    async fn charge(
        &self,
        frozen: &FrozenFinalists,
        freeze_hash: ContentHash,
    ) -> Result<VaultCharge, SwarmError> {
        let tests = self.stores.control.hypothesis_ids(frozen.run_id).await?;
        if tests.len() as u64 != frozen.m_run {
            return Err(illegal("M changed after the freeze", "charge"));
        }
        let claim = VaultClaim {
            freeze_hash,
            run_id: frozen.run_id,
            vault_fingerprint: self.report.vault_fingerprint,
            lineage: self.report.lineage,
            // The report does not say which times the vault covers, so it counts as overlapping
            // every other vault of its lineage. That can only raise M.
            time_range: None,
            m_run: frozen.m_run,
            finalists: frozen.finalists.len() as u64,
            tests,
        };
        Ok(self.stores.vault_ledger.charge(&claim).await?)
    }

    async fn evaluate(
        &self,
        frozen: &FrozenFinalists,
        charge: VaultCharge,
    ) -> Result<Vec<VaultEvidence>, SwarmError> {
        // P2-M4: the resamples of this look are fixed before the Vault opens. A finalist that
        // would need too many is refused here, and none of its queries runs.
        let tests = self
            .verifier
            .vault_tests(frozen, charge.m_prior, charge.uses_prior)?;
        let ticket = self
            .ticket
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let ticket = ticket.ok_or_else(|| illegal("the vault ticket was used", "open"))?;
        let (runs, ledger) = (&*self.stores.runs, &*self.stores.vault_ledger);
        let vault = ticket.open(frozen.run_id, runs, ledger).await?;
        // Both are boxed already, because `VaultTicket` and `SealedVault` are object-safe.
        let evidence = vault.evaluate(frozen, &tests).await?;
        if evidence.len() != frozen.finalists.len() {
            let key = "one result per finalist".to_owned();
            return Err(VerifyError::MissingEvidence { key }.into());
        }
        for (finalist, found) in frozen.finalists.iter().zip(&evidence) {
            let hypothesis = finalist.registration.hypothesis_id;
            if (hypothesis, finalist.registration.claim_hash)
                != (found.hypothesis_id, found.claim_hash)
            {
                return Err(VerifyError::EvidenceMismatch { hypothesis }.into());
            }
        }
        Ok(evidence)
    }

    async fn judge(
        &self,
        frozen: &FrozenFinalists,
        freeze_hash: ContentHash,
        charge: VaultCharge,
        evidence: Vec<VaultEvidence>,
    ) -> Result<Certification, SwarmError> {
        let (verifier, frozen) = (Arc::clone(&self.verifier), frozen.clone());
        let isolation = self.report.isolation;
        let judged = tokio::task::spawn_blocking(move || {
            verifier.certify(&CertificationInput {
                frozen: &frozen,
                freeze_hash,
                isolation,
                m_prior: charge.m_prior,
                uses_prior: charge.uses_prior,
                evidence: &evidence,
            })
        });
        Ok(judged.await.map_err(|_| SwarmError::Cancelled)??)
    }
}

fn illegal(from: &str, to: &str) -> SwarmError {
    StoreError::IllegalTransition {
        from: from.to_owned(),
        to: to.to_owned(),
    }
    .into()
}

#[async_trait]
impl VaultGate for Gate {
    async fn certify(&self, frozen: &FrozenFinalists) -> Result<Certification, SwarmError> {
        let hash = freeze_hash(frozen)?;
        let stores = &self.stores;
        let run = stores.runs.run(frozen.run_id).await?;
        let mut charge = stores.vault_ledger.find(hash).await?;
        let mut evidence: Option<Vec<VaultEvidence>> = None;
        let mut progress = GateProgress {
            frozen: run.freeze_hash == Some(hash),
            in_gate: matches!(run.phase, RunPhase::Gate | RunPhase::Report),
            charged: charge.is_some(),
            finalists: frozen.finalists.len(),
            ..GateProgress::default()
        };
        loop {
            // A certification of another freeze cannot exist: a run has at most one freeze.
            let stored = stores.control.certification(frozen.run_id).await?;
            progress.certified = progress.frozen && stored.is_some();
            match (next(&progress), charge) {
                (GateStep::Done, _) => {
                    return stored.ok_or_else(|| illegal("certified", "no certificates"));
                }
                (GateStep::Freeze, _) => {
                    return Err(illegal("these finalists are not frozen", "charge"));
                }
                (GateStep::Advance, _) => {
                    return Err(illegal("the run is not in phase gate", "charge"));
                }
                (GateStep::Charge, _) | (_, None) => {
                    charge = Some(self.charge(frozen, hash).await?);
                    progress.charged = true;
                }
                (GateStep::Open, Some(charge)) => {
                    evidence = Some(Box::pin(self.evaluate(frozen, charge)).await?);
                    progress.evaluated = true;
                }
                (GateStep::Certify, Some(charge)) => {
                    let evidence = evidence.take().unwrap_or_default();
                    let certification =
                        Box::pin(self.judge(frozen, hash, charge, evidence)).await?;
                    stores
                        .runs
                        .put_certification(&self.lease, &certification)
                        .await?;
                }
            }
        }
    }

    /// Not possible yet: `VaultTicket` checks a freeze of finalists, and `RunStore` has no way to
    /// store a frozen comparison that it could check instead. So the vault stays closed.
    async fn compare(
        &self,
        _frozen: &FrozenComparison,
        _candidate: &dyn Predictor,
        _baseline: &dyn Predictor,
    ) -> Result<PairedComparison, SwarmError> {
        let feature = "Gate::compare: the stores cannot hold a frozen comparison";
        Err(LocalRsiError::NotImplemented { feature }.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_order_is_fixed_and_a_crash_repeats_only_the_evaluation() {
        let mut progress = GateProgress {
            finalists: 3,
            ..GateProgress::default()
        };
        let mut steps = Vec::new();
        loop {
            let step = next(&progress);
            steps.push(step);
            match step {
                GateStep::Freeze => progress.frozen = true,
                GateStep::Advance => progress.in_gate = true,
                GateStep::Charge => progress.charged = true,
                GateStep::Open => progress.evaluated = true,
                GateStep::Certify => progress.certified = true,
                GateStep::Done => break,
            }
        }
        use GateStep::*;
        assert_eq!(steps, [Freeze, Advance, Charge, Open, Certify, Done]);

        let resumed = GateProgress {
            evaluated: false,
            certified: false,
            ..progress
        };
        assert_eq!(next(&resumed), Open);
        assert_eq!(
            next(&GateProgress {
                finalists: 0,
                ..resumed
            }),
            Certify,
            "no look is used"
        );
    }

    fn id(byte: u8) -> HypothesisId {
        HypothesisId([byte; 16])
    }

    #[test]
    fn the_screen_scales_with_every_test_that_ran() {
        let p = |log10| PValue::from_log10(log10).unwrap();
        let survivors = || {
            [
                (p(-3.0), id(9)),
                (p(-400.0), id(7)),
                (p(-2.0), id(1)),
                (p(-3.0), id(2)),
            ]
        };
        let (screen_all, all) = screen(survivors(), 100, 64).unwrap();
        assert_eq!(screen_all.p_threshold.get(), 0.05);
        assert_eq!(all, [id(1), id(2), id(7), id(9)]);
        // 64 / 32,000 = 0.002.
        let (_, strict) = screen(survivors(), 32_000, 64).unwrap();
        assert_eq!(strict, [id(2), id(7), id(9)]);
        // Ties at the cut go to the smaller ID.
        let (_, two) = screen(survivors(), 100, 2).unwrap();
        assert_eq!(two, [id(2), id(7)]);
        assert_eq!(screen([], 0, 64).unwrap().1, []);
    }
}
