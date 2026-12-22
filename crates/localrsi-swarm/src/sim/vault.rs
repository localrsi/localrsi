//! The Vault behind the production order of steps, and the prompts that must not know about it
//! (INV-05, INV-06, INV-07).

use std::collections::HashMap;

use localrsi_types::{
    data::{OntologyGraph, VisibleSchema},
    id::{ContentHash, HypothesisId},
    num::PValue,
    swarm::HypothesisStatus,
    verify::{Direction, FalsifierKind, MinEffect},
};

use super::{
    content::{self, Dice, Text},
    oracle::{Check, Inv, ensure},
    world::World,
};
use crate::{
    core::{
        event::Record,
        note::Note,
        state::{Mutant, SwarmState},
    },
    gate::{self, GateProgress, GateStep},
    runtime::{
        brief::{SkepticBrief, tests as sample},
        prompt::note_text,
    },
    search::island::tests::source,
};

/// Planted in everything that a Scout can phrase: statement, comments, aliases, transform source.
const SCOUT_MARK: &str = "SCOUT-4d1f";
/// Planted in every value of the Vault.
const VAULT_MARK: &str = "VAULT-9c02";

/// The part of the disk that the gate writes. A crash and a power loss leave it as it is, because
/// every step of the gate is synced.
#[derive(Default)]
pub(super) struct GateDisk {
    pub(super) frozen: Option<Vec<HypothesisId>>,
    pub(super) freeze_hash: Option<ContentHash>,
    m_run: u64,
    in_gate: bool,
    /// `vault-ledger.db`: `m_run` of the charge and the size of its manifest.
    charge: Option<(u64, u64)>,
    certificates: Option<Vec<(HypothesisId, bool)>>,
    log_at_freeze: usize,
}

/// Counts every access.
#[derive(Default)]
struct SimVault {
    openings: u32,
    /// Evaluations per finalist in the current opening.
    evaluated: HashMap<HypothesisId, u32>,
}

/// Which finalists a state leads to. Compared between replays (INV-10).
pub(super) fn finalists(state: &SwarmState) -> Vec<HypothesisId> {
    let survivors = state
        .hyps
        .rows
        .iter()
        .filter(|row| row.status == HypothesisStatus::Survived);
    let survivors = survivors.map(|row| {
        (
            PValue::from_log10(-f64::from(row.log10p_milli) / 1_000.0).unwrap(),
            row.id,
        )
    });
    gate::screen(survivors, state.counters.m_run, 64).unwrap().1
}

pub(super) struct Readers {
    schema: VisibleSchema,
    ontology: OntologyGraph,
}

impl Readers {
    pub(super) fn new(tables: usize) -> Self {
        let chain: Vec<_> = (1..tables).map(|table| (table, table / 2, 0.9)).collect();
        let (schema, ontology) = source(tables, 3, &chain);
        Self { schema, ontology }
    }
}

impl World {
    /// INV-07, for every message that the reducer writes, as the production code renders it.
    pub(super) fn read_prompts(&self, records: &[Record]) -> Check {
        for record in records {
            let Record::Note { note, .. } = record else {
                continue;
            };
            let brief = match &**note {
                Note::Brief { hypothesis, focus } => Some(self.brief(*hypothesis, *focus)?),
                _ => None,
            };
            let text = note_text(note, &self.state().header.space, brief.as_deref(), "");
            ensure(!text.contains(VAULT_MARK), Inv::Isolation, || {
                "a prompt shows a value of the Vault".to_owned()
            })?;
            if brief.is_some() {
                ensure(!text.contains(SCOUT_MARK), Inv::Isolation, || {
                    "a Skeptic reads words of the Scout".to_owned()
                })?;
                let cards = &self.state().board.cards;
                let shown = cards
                    .iter()
                    .find(|card| text.contains(&card.fact.render(&self.state().header.space)));
                ensure(shown.is_none(), Inv::Isolation, || {
                    "a Skeptic reads a card".to_owned()
                })?;
            }
        }
        Ok(())
    }

    fn brief(&self, target: HypothesisId, focus: [u8; 2]) -> Check<String> {
        let state = self.state();
        let Some(row) = state.hyps.find(target).and_then(|row| state.hyps.get(row)) else {
            return Err((
                Inv::ExactM,
                "a Skeptic got a claim that does not exist".to_owned(),
            ));
        };
        let space = &state.header.space;
        let table = space.name(row.entity);
        let mut claim = sample::claim(&format!("{SCOUT_MARK} says it is certain"), table, None);
        claim.lineage.measure = space.name(row.measure).to_owned();
        claim.direction = Direction::Greater;
        claim.min_effect = MinEffect::Relative {
            value: localrsi_types::num::FiniteF64::new(0.01).unwrap(),
        };
        // The Scout wrote `SELECT ... AS <mark> /* <mark> */`. The fingerprint has neutral names.
        let sql = format!(
            "SELECT avg(t1.{}) AS c1 FROM {table} AS t1",
            claim.lineage.measure
        );
        let brief = SkepticBrief::new(
            &state.witness(),
            &claim.lineage,
            &claim.test,
            claim.direction,
            &claim.min_effect,
            &sample::fingerprint(&sql, &[table]),
            None,
            &sample::result(-f64::from(row.log10p_milli) / 1_000.0, 0.3),
            &sample::report(target, ContentHash([0; 32])),
            &self.readers.schema,
            &self.readers.ontology,
            focus.map(|index| FalsifierKind::ALL[usize::from(index)]),
        );
        let mut text = brief
            .and_then(|brief| brief.render())
            .map_err(|error| (Inv::Isolation, error.to_string()))?;
        if self.setup.mutant == Some(Mutant::LeakStatement) {
            text.push_str(claim.statement.get());
        }
        Ok(text)
    }

    /// From the end of the search to the certificates, with a crash before or after any step.
    pub(super) fn pass_gate(&mut self) -> Check {
        let state = &self.kernel.as_ref().unwrap().state;
        let (list, m_run) = (finalists(state), state.counters.m_run);
        let mut dice = Dice::new(&[self.setup.seed, 105]);
        // The freeze consumes the state and everything that can talk to a model.
        self.kernel = None;
        let crashes = self.setup.profile.crashes != super::profile::CrashPlan::None;
        let mut vault = SimVault::default();
        let mut evaluated = false;
        for _ in 0..64 {
            let gate = &mut self.disk.gate;
            let progress = GateProgress {
                frozen: gate.frozen.is_some(),
                in_gate: gate.in_gate,
                charged: gate.charge.is_some(),
                evaluated,
                certified: gate.certificates.is_some(),
                finalists: list.len(),
                opens_early: self.setup.mutant == Some(Mutant::OpenBeforeCharge),
            };
            // A crash before the step, or after it when its result was not reported yet.
            let (before, after) = (crashes && dice.chance(1_000), crashes && dice.chance(1_000));
            if before {
                evaluated = false;
                self.report.crashes += 1;
                continue;
            }
            match gate::next(&progress) {
                GateStep::Freeze => {
                    let bytes: Vec<u8> = list.iter().flat_map(|id| id.0).collect();
                    gate.freeze_hash = Some(ContentHash::of_parts(
                        "sim.freeze",
                        &[&m_run.to_le_bytes(), &bytes],
                    ));
                    (gate.frozen, gate.m_run) = (Some(list.clone()), m_run);
                    gate.log_at_freeze = self.disk.log.len();
                }
                GateStep::Advance => gate.in_gate = true,
                GateStep::Charge => {
                    let manifest = self.disk.tables.m_run();
                    ensure(manifest == gate.m_run, Inv::ExactM, || {
                        format!("{manifest} tests are charged for M = {}", gate.m_run)
                    })?;
                    gate.charge.get_or_insert((gate.m_run, manifest));
                }
                GateStep::Open => {
                    let gate = &self.disk.gate;
                    let allowed = gate.frozen.is_some() && gate.in_gate && gate.charge.is_some();
                    ensure(allowed, Inv::ClosedVault, || {
                        "the Vault was opened before the charge".to_owned()
                    })?;
                    vault.openings += 1;
                    vault.evaluated.clear();
                    for finalist in gate.frozen.iter().flatten() {
                        *vault.evaluated.entry(*finalist).or_default() += 1;
                    }
                    evaluated = true;
                }
                GateStep::Certify => {
                    let once = list
                        .iter()
                        .all(|finalist| vault.evaluated.get(finalist) == Some(&1));
                    ensure(
                        once && vault.evaluated.len() == list.len(),
                        Inv::ClosedVault,
                        || "a finalist was not evaluated exactly once".to_owned(),
                    )?;
                    let real = |id: &HypothesisId| {
                        self.texts.values().any(|text| {
                            matches!(text, Text::Claim(facts)
                            if facts.hypothesis == *id && content::is_real(self.setup.seed, facts))
                        })
                    };
                    let certificates = list.iter().map(|id| (*id, real(id))).collect();
                    self.disk.gate.certificates = Some(certificates);
                }
                GateStep::Done => break,
            }
            if after {
                evaluated = false;
                self.report.crashes += 1;
            }
        }
        // Late answers of the search arrive while the gate works. Nothing listens any more.
        self.drain()?;
        let gate = &self.disk.gate;
        ensure(gate.certificates.is_some(), Inv::NoDeadlock, || {
            "the gate did not finish".to_owned()
        })?;
        ensure(
            self.disk.log.len() == gate.log_at_freeze,
            Inv::ClosedVault,
            || "an agent acted after the freeze".to_owned(),
        )?;
        ensure(
            list.is_empty() == (vault.openings == 0),
            Inv::ClosedVault,
            || "a look was used without finalists, or the reverse".to_owned(),
        )?;
        let certificates = gate.certificates.iter().flatten();
        self.report.finalists = list.len() as u32;
        self.report.true_finalists = certificates.filter(|(_, real)| *real).count() as u32;
        self.report.openings = vault.openings;
        Ok(())
    }
}
