//! The simulated database: the log, and the tables of `03` with their constraints.

use std::collections::{HashMap, HashSet};

use localrsi_types::{
    id::{AgentId, ContentHash, HypothesisId, StepId},
    swarm::StepKind,
};

use crate::{
    core::{
        event::{EpochSummary, Record, Stamped},
        fsm,
        reducer::chain,
        state::SwarmState,
    },
    runtime::kernel::Batch,
};

const ZERO: ContentHash = ContentHash([0; 32]);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StepStatus {
    Started,
    Ok,
    Error,
    Quarantined,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Step {
    pub(super) status: StepStatus,
    kind: StepKind,
    attempt: u8,
    reserved: (u64, u64),
    charged: (u64, u64),
    visible: Option<u32>,
    applied: Option<u32>,
}

#[derive(Debug, Clone, Copy)]
struct Agent {
    messages: u32,
    head: ContentHash,
    ended: bool,
}

/// What `state.db` holds besides the log.
#[derive(Default)]
pub(super) struct Tables {
    pub(super) steps: HashMap<StepId, Step>,
    agents: HashMap<AgentId, Agent>,
    pub(super) hypotheses: HashSet<HypothesisId>,
    sealed: HashSet<ContentHash>,
    pub(super) implicit: u64,
    pub(super) epochs: Vec<EpochSummary>,
    reserved: (u64, u64),
    settled: (u64, u64),
}

impl Tables {
    pub(super) fn m_run(&self) -> u64 {
        self.hypotheses.len() as u64 + self.implicit
    }

    /// The checks are those of the schema: keys, references, states and conditions.
    fn apply(&mut self, record: &Record) -> Result<(), String> {
        let fail = |what: &str| Err(format!("{what}: {record:?}"));
        match record {
            Record::Agent(row) => {
                let agent = self.agents.entry(row.agent).or_insert(Agent {
                    messages: 0,
                    head: ZERO,
                    ended: false,
                });
                if agent.ended {
                    return fail("an ended agent changed");
                }
                agent.ended = row.phase.is_terminal();
            }
            Record::Note {
                agent,
                position,
                hash,
                ..
            }
            | Record::Message {
                agent,
                position,
                hash,
            } => {
                let Some(agent) = self.agents.get_mut(agent) else {
                    return fail("a message without its agent");
                };
                if agent.messages != *position {
                    return fail("a gap in a transcript");
                }
                agent.messages += 1;
                agent.head = chain(agent.head, *hash);
            }
            Record::OpenStep(step) => {
                if !self.agents.contains_key(&step.agent) {
                    return fail("a step without its agent");
                }
                let row = Step {
                    status: StepStatus::Started,
                    kind: step.kind,
                    attempt: 1,
                    reserved: (step.spend, step.tokens),
                    charged: (0, 0),
                    visible: step.visible_epoch,
                    applied: None,
                };
                self.reserve(row.reserved);
                if self.steps.insert(step.step, row).is_some() {
                    return fail("a step was opened twice");
                }
            }
            Record::ChargeStep { step, lost, tokens } => {
                let Some(row) = self
                    .steps
                    .get_mut(step)
                    .filter(|row| row.status == StepStatus::Started)
                else {
                    return fail("a charge for a step that is not running");
                };
                let reserved = std::mem::take(&mut row.reserved);
                let charged = (reserved.0 + lost, reserved.1 + tokens);
                row.charged = (row.charged.0 + charged.0, row.charged.1 + charged.1);
                self.settle(reserved, charged);
            }
            Record::RetryStep {
                step,
                spend,
                tokens,
                attempt,
            } => {
                let Some(row) = self
                    .steps
                    .get_mut(step)
                    .filter(|row| row.status == StepStatus::Started)
                else {
                    return fail("a retry of a step that is not running");
                };
                if row.attempt != *attempt || row.reserved != (0, 0) {
                    return fail("a retry with a wrong attempt or an open reservation");
                }
                row.attempt = attempt + 1;
                row.reserved = (*spend, *tokens);
                self.reserve((*spend, *tokens));
            }
            Record::EndStep(end) => {
                let Some(row) = self
                    .steps
                    .get_mut(&end.step)
                    .filter(|row| row.status == StepStatus::Started)
                else {
                    return fail("a step ended twice");
                };
                if end.output.is_some() == end.error.is_some() {
                    return fail("a step has an output or an error, not both");
                }
                row.status = if end.output.is_some() {
                    StepStatus::Ok
                } else {
                    StepStatus::Error
                };
                let reserved = std::mem::take(&mut row.reserved);
                row.charged = (row.charged.0 + end.spend, row.charged.1 + end.tokens);
                self.settle(reserved, (end.spend, end.tokens));
            }
            Record::QuarantineStep { step } => {
                let Some(row) = self
                    .steps
                    .get_mut(step)
                    .filter(|row| row.status == StepStatus::Started)
                else {
                    return fail("a quarantine of a step that is not running");
                };
                row.status = StepStatus::Quarantined;
                let reserved = std::mem::take(&mut row.reserved);
                self.settle(reserved, reserved);
            }
            Record::ApplyTurn { step, epoch } => {
                let Some(row) = self.steps.get_mut(step) else {
                    return fail("a turn without its step");
                };
                if row.kind != StepKind::Model
                    || row.status == StepStatus::Started
                    || row.applied.is_some()
                {
                    return fail("a turn was applied twice or too early");
                }
                if row.visible.is_none_or(|visible| visible >= *epoch) {
                    return fail("a turn was applied before what it saw");
                }
                row.applied = Some(*epoch);
            }
            Record::Register { hypothesis, .. } => {
                self.hypotheses.insert(*hypothesis);
            }
            Record::Implicit { sealed, count } => {
                if self.sealed.insert(*sealed) {
                    self.implicit += u64::from(*count);
                }
            }
            Record::Status { hypothesis, .. }
            | Record::Elite {
                elite: hypothesis, ..
            } => {
                if !self.hypotheses.contains(hypothesis) {
                    return fail("a hypothesis that was never registered");
                }
            }
            Record::Epoch(summary) => {
                if self.epochs.last().map_or(0, |last| last.epoch) + 1 != summary.epoch {
                    return fail("an epoch is missing");
                }
                self.epochs.push(**summary);
            }
            _ => {}
        }
        Ok(())
    }

    fn reserve(&mut self, amount: (u64, u64)) {
        self.reserved = (self.reserved.0 + amount.0, self.reserved.1 + amount.1);
    }

    fn settle(&mut self, reserved: (u64, u64), used: (u64, u64)) {
        self.reserved = (self.reserved.0 - reserved.0, self.reserved.1 - reserved.1);
        self.settled = (self.settled.0 + used.0, self.settled.1 + used.1);
    }

    /// INV-09: the state that a log gives and the tables that were written with it agree.
    pub(super) fn matches(&self, state: &SwarmState) -> Result<(), String> {
        let budget = &state.budget;
        let of_state = [
            state.counters.m_run,
            state.hyps.rows.len() as u64,
            budget.spend_settled,
            budget.tokens_settled,
            budget.spend_reserved,
            budget.tokens_reserved,
            u64::from(state.epoch) - 1,
        ];
        let of_disk = [
            self.m_run(),
            self.hypotheses.len() as u64,
            self.settled.0,
            self.settled.1,
            self.reserved.0,
            self.reserved.1,
            self.epochs.len() as u64,
        ];
        if of_state != of_disk {
            return Err(format!("state {of_state:?} and tables {of_disk:?} differ"));
        }
        for slot in state.slots.iter().filter(|slot| !slot.is_vacant()) {
            let Some(agent) = self.agents.get(&slot.agent_id) else {
                return Err("a live agent has no row".to_owned());
            };
            if (agent.head, agent.messages)
                != (slot.transcript_head, u32::from(slot.transcript_len))
            {
                return Err("a transcript differs from its rolling hash".to_owned());
            }
            if agent.ended != fsm::is_terminal(slot.state) {
                return Err(format!(
                    "the row of an agent in {:?} is out of date",
                    slot.state
                ));
            }
        }
        Ok(())
    }

    /// Budget totals against the sum over steps.
    pub(super) fn balance(&self) -> Result<(), String> {
        let sum = |part: fn(&Step) -> (u64, u64)| {
            self.steps
                .values()
                .map(part)
                .fold((0, 0), |sum, add| (sum.0 + add.0, sum.1 + add.1))
        };
        if sum(|step| step.reserved) != self.reserved {
            return Err("reservations do not match the open steps".to_owned());
        }
        Ok(())
    }

    pub(super) fn open_steps(&self) -> usize {
        self.steps
            .values()
            .filter(|step| step.status == StepStatus::Started)
            .count()
    }
}

#[derive(Default)]
pub(super) struct SimDisk {
    pub(super) log: Vec<Stamped>,
    /// Length of the log that survives power loss.
    synced: usize,
    pub(super) tables: Tables,
    pub(super) gate: super::vault::GateDisk,
}

impl SimDisk {
    pub(super) fn commit(&mut self, batch: Batch) -> Result<(), String> {
        for entry in batch.entries {
            if entry.event.lsn != self.log.len() as u64 + 1 {
                return Err("the log has a gap".to_owned());
            }
            for record in &entry.records {
                self.tables.apply(record)?;
            }
            self.log.push(entry.event);
        }
        if batch.barrier {
            self.synced = self.log.len();
        }
        Ok(())
    }

    /// Commits since the last barrier are gone. The tables are written again from the shorter log.
    pub(super) fn lose_power(&mut self) {
        self.log.truncate(self.synced);
        self.tables = Tables::default();
    }

    pub(super) fn sync(&mut self) {
        self.synced = self.log.len();
    }

    pub(super) fn rewrite(&mut self, records: &[Record]) -> Result<(), String> {
        records
            .iter()
            .try_for_each(|record| self.tables.apply(record))
    }
}
