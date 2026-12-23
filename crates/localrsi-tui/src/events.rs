//! Bounded event log with a filter and a scroll position that survives new events.

use std::collections::VecDeque;

use localrsi_types::{
    control::{CommandAck, ControlCommand},
    swarm::{SwarmEvent, SwarmEventKind},
    time::UnixMillis,
    verify::VaultVerdict,
};

use crate::{
    fmt::{clean, short, words},
    meter,
};

/// About 0.5 MB. Older events are in `run_events`.
pub const LOG_CAPACITY: usize = 2_048;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    Run,
    Agent,
    Finding,
    Archive,
    Vault,
    Control,
    Error,
}

impl Class {
    pub const ALL: [Self; 7] = [
        Self::Run,
        Self::Agent,
        Self::Finding,
        Self::Archive,
        Self::Vault,
        Self::Control,
        Self::Error,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Run => "run",
            Self::Agent => "agent",
            Self::Finding => "finding",
            Self::Archive => "archive",
            Self::Vault => "vault",
            Self::Control => "control",
            Self::Error => "error",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventRow {
    pub seq: u64,
    pub at: UnixMillis,
    pub class: Class,
    pub text: String,
}

#[must_use]
pub fn command_text(command: &ControlCommand) -> String {
    match command {
        ControlCommand::Pause => "pause".to_owned(),
        ControlCommand::Resume => "resume".to_owned(),
        ControlCommand::BoostIsland {
            island,
            factor_milli: 1_000,
            ..
        } => format!("unmute island {island}"),
        ControlCommand::BoostIsland {
            island,
            factor_milli,
            epochs,
        } => format!(
            "boost island {island} ×{}.{} for {epochs} epochs",
            factor_milli / 1_000,
            factor_milli / 100 % 10
        ),
        ControlCommand::MuteIsland {
            island,
            epochs: None,
        } => format!("mute island {island}"),
        ControlCommand::MuteIsland {
            island,
            epochs: Some(epochs),
        } => format!("mute island {island} for {epochs} epochs"),
        ControlCommand::SetLlmConcurrency { lanes } => format!("set {lanes} LLM lanes"),
        ControlCommand::TriggerEarlyFreeze => "early freeze".to_owned(),
        ControlCommand::DrainGracefully => "drain".to_owned(),
        ControlCommand::DumpDiagnostics => "write diagnostics".to_owned(),
    }
}

fn describe(kind: &SwarmEventKind) -> (Class, String) {
    use SwarmEventKind as K;
    match kind {
        K::PhaseEntered { phase } => (Class::Run, format!("phase {}", words(phase))),
        K::StatusChanged { status, budget } => {
            let why = budget
                .map(|b| format!(", {} budget is used up", words(&b)))
                .unwrap_or_default();
            (Class::Run, format!("run {}{why}", words(status)))
        }
        K::AgentAdvanced {
            agent_id,
            role,
            island,
            phase,
            step,
        } => (
            Class::Agent,
            format!(
                "{} {} on island {island}, step {step}: {}",
                words(role),
                short(agent_id),
                words(phase)
            ),
        ),
        K::StepCompleted {
            step_id,
            step_kind,
            error: Some(error),
            ..
        } => (
            Class::Error,
            format!(
                "{} step {} failed, {} [{}]: {}",
                words(step_kind),
                short(step_id),
                words(&error.class),
                error.code,
                error.message
            ),
        ),
        K::StepCompleted {
            step_id,
            step_kind,
            usage,
            error: None,
        } => (
            Class::Agent,
            format!(
                "{} step {} done, {} prompt ({} cached) + {} tokens",
                words(step_kind),
                short(step_id),
                usage.prompt_tokens,
                usage.cached_prompt_tokens,
                usage.completion_tokens
            ),
        ),
        K::HypothesisRegistered { hypothesis_id, m } => (
            Class::Finding,
            format!("registered {}, M = {m}", short(hypothesis_id)),
        ),
        K::HypothesisStatusChanged {
            hypothesis_id,
            status,
        } => (
            Class::Finding,
            format!("{} is now {}", short(hypothesis_id), words(status)),
        ),
        K::CellImproved { key, elite, score } => (
            Class::Archive,
            format!(
                "island {} {}/{} {} band {}: elite {} at {:.3}",
                key.island,
                key.entity,
                key.measure_family,
                key.method,
                key.effect_band,
                short(elite),
                score.get()
            ),
        ),
        K::CellVacated { key, elite } => (
            Class::Archive,
            format!(
                "island {} {}/{} {} band {}: elite {} removed",
                key.island,
                key.entity,
                key.measure_family,
                key.method,
                key.effect_band,
                short(elite)
            ),
        ),
        K::Refuted {
            hypothesis_id,
            check,
        } => (
            Class::Finding,
            format!("refuted {}: {}", short(hypothesis_id), words(check)),
        ),
        K::FinalistsFrozen {
            freeze_hash,
            finalists,
            m_run,
        } => (
            Class::Vault,
            format!(
                "froze {finalists} finalists, M = {m_run}, {}",
                short(freeze_hash)
            ),
        ),
        K::Certified {
            hypothesis_id,
            verdict,
        } => {
            let word = if *verdict == VaultVerdict::Certified {
                "certified".to_owned()
            } else {
                format!("not certified, {}", words(verdict))
            };
            (
                Class::Vault,
                format!("vault: {} {word}", short(hypothesis_id)),
            )
        }
        K::ProgramCompiled {
            program_id,
            finding,
        } => (
            Class::Run,
            format!("compiled {finding} into program {}", short(program_id)),
        ),
        K::AgentStopped { agent_id, reason } => (
            Class::Agent,
            format!("{} stopped: {}", short(agent_id), words(reason)),
        ),
        K::EpochClosed { epoch, turns, .. } => (
            Class::Run,
            format!("epoch {epoch} closed after {turns} turns"),
        ),
        K::Migrated { from, to, elites } => (
            Class::Archive,
            format!("{} elites moved from island {from} to {to}", elites.len()),
        ),
        K::BackendChanged {
            route,
            breaker,
            lanes,
        } => (
            Class::Control,
            format!("route {route}: breaker {}, {lanes} lanes", words(breaker)),
        ),
        K::OperatorCommand {
            actor,
            command,
            ack,
            ..
        } => (
            Class::Control,
            format!(
                "{}: {}, {}",
                words(actor),
                command_text(command),
                ack_text(ack)
            ),
        ),
    }
}

#[must_use]
pub fn ack_text(ack: &CommandAck) -> String {
    match ack {
        CommandAck::Applied { .. } => "applied".to_owned(),
        CommandAck::Scheduled { epoch, .. } => format!("applies at the close of epoch {epoch}"),
        CommandAck::Refused { reason } => format!("refused, {}", words(reason)),
    }
}

/// Rows have consecutive IDs from `first_id` on. `visible` holds the IDs that pass the filter.
#[derive(Debug, Default)]
pub struct EventLog {
    rows: VecDeque<EventRow>,
    first_id: u64,
    visible: VecDeque<u64>,
    class: Option<Class>,
    needle: String,
    /// Last row on screen. `None` follows the tail.
    anchor: Option<u64>,
}

impl EventLog {
    pub fn push(&mut self, event: &SwarmEvent) {
        let (class, text) = describe(&event.kind);
        let row = EventRow {
            seq: event.seq,
            at: event.at,
            class,
            text: clean(&text),
        };
        let id = self.first_id + self.rows.len() as u64;
        if self.passes(&row) {
            self.visible.push_back(id);
        }
        self.rows.push_back(row);
        if self.rows.len() > LOG_CAPACITY {
            self.rows.pop_front();
            if self.visible.front() == Some(&self.first_id) {
                self.visible.pop_front();
            }
            self.first_id += 1;
        }
    }

    pub fn heap_bytes(&self) -> usize {
        let text: usize = self.rows.iter().map(|row| row.text.capacity()).sum();
        meter::deque(&self.rows) + meter::deque(&self.visible) + text
    }

    fn passes(&self, row: &EventRow) -> bool {
        self.class.is_none_or(|class| class == row.class)
            && (self.needle.is_empty() || row.text.to_lowercase().contains(&self.needle))
    }

    fn refilter(&mut self) {
        self.visible = (self.first_id..)
            .zip(&self.rows)
            .filter(|(_, row)| self.passes(row))
            .map(|(id, _)| id)
            .collect();
    }

    #[must_use]
    pub fn needle(&self) -> &str {
        &self.needle
    }

    pub fn set_needle(&mut self, needle: &str) {
        self.needle = needle.to_lowercase();
        self.refilter();
    }

    #[must_use]
    pub fn class(&self) -> Option<Class> {
        self.class
    }

    /// All, then each class in turn.
    pub fn next_class(&mut self) {
        self.class = match self.class {
            None => Class::ALL.first().copied(),
            Some(class) => Class::ALL
                .iter()
                .skip_while(|c| **c != class)
                .nth(1)
                .copied(),
        };
        self.refilter();
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    #[must_use]
    pub fn matching(&self) -> usize {
        self.visible.len()
    }

    #[must_use]
    pub fn is_following(&self) -> bool {
        self.anchor.is_none()
    }

    pub fn follow(&mut self) {
        self.anchor = None;
    }

    pub fn hold(&mut self) {
        if self.anchor.is_none() {
            self.anchor = self.visible.back().copied();
        }
    }

    /// One past the index in `visible` of the last row on screen.
    fn end(&self) -> usize {
        match self.anchor {
            None => self.visible.len(),
            Some(id) => self.visible.partition_point(|v| *v <= id),
        }
    }

    /// Negative scrolls to older events. Holds the position from then on.
    pub fn scroll(&mut self, by: isize) {
        let last = self.visible.len().saturating_sub(1);
        let target = self
            .end()
            .saturating_sub(1)
            .saturating_add_signed(by)
            .min(last);
        self.anchor = self.visible.get(target).copied().or(self.anchor);
    }

    /// Rows below the screen while the position is held.
    #[must_use]
    pub fn below(&self) -> usize {
        self.visible.len() - self.end()
    }

    /// The `height` rows that end at the scroll position, or the oldest ones.
    pub fn page(&self, height: usize) -> impl Iterator<Item = &EventRow> {
        let end = self.end().max(height.min(self.visible.len()));
        self.visible
            .range(end.saturating_sub(height)..end)
            .filter_map(|id| self.rows.get((id - self.first_id) as usize))
    }
}

#[cfg(test)]
mod tests {
    use localrsi_types::{id::RunId, schema};

    use super::*;

    fn event(seq: u64) -> SwarmEvent {
        SwarmEvent {
            schema_version: schema::SWARM_EVENT,
            run_id: RunId([0; 16]),
            seq,
            at: UnixMillis(0),
            kind: if seq.is_multiple_of(2) {
                SwarmEventKind::EpochClosed {
                    epoch: seq as u32,
                    turns: 1,
                    search_hash: localrsi_types::id::ContentHash([0; 32]),
                }
            } else {
                SwarmEventKind::Migrated {
                    from: 1,
                    to: 2,
                    elites: vec![],
                }
            },
        }
    }

    fn page(log: &EventLog, height: usize) -> Vec<u64> {
        log.page(height).map(|row| row.seq).collect()
    }

    #[test]
    fn follows_holds_and_jumps_back() {
        let mut log = EventLog::default();
        log.scroll(-3);
        assert!(log.page(5).next().is_none());
        log.follow();
        (1..=10).for_each(|seq| log.push(&event(seq)));
        assert_eq!(page(&log, 3), [8, 9, 10]);
        log.scroll(-2);
        assert_eq!(page(&log, 3), [6, 7, 8]);
        (11..=20).for_each(|seq| log.push(&event(seq)));
        assert_eq!(page(&log, 3), [6, 7, 8]);
        assert_eq!(log.below(), 12);
        log.scroll(-100);
        assert_eq!(page(&log, 3), [1, 2, 3]);
        log.scroll(100);
        assert_eq!(page(&log, 3), [18, 19, 20]);
        assert!(!log.is_following());
        log.follow();
        log.push(&event(21));
        assert_eq!(page(&log, 1), [21]);
    }

    #[test]
    fn stays_bounded_and_survives_eviction_of_the_anchor() {
        let mut log = EventLog::default();
        (1..=10).for_each(|seq| log.push(&event(seq)));
        log.scroll(-5);
        (11..=10_000).for_each(|seq| log.push(&event(seq)));
        assert_eq!(log.len(), LOG_CAPACITY);
        assert_eq!(log.matching(), LOG_CAPACITY);
        assert_eq!(page(&log, 2), [7_953, 7_954]);
    }

    #[test]
    fn filters_apply_to_old_and_new_rows() {
        let mut log = EventLog::default();
        (1..=10).for_each(|seq| log.push(&event(seq)));
        log.set_needle("EPOCH 1");
        assert_eq!(page(&log, 9), [10]);
        log.push(&event(12));
        assert_eq!(page(&log, 9), [10, 12]);
        log.set_needle("");
        let mut seen = 0;
        for _ in Class::ALL {
            log.next_class();
            seen += log.matching();
        }
        assert_eq!(seen, log.len());
        log.next_class();
        assert_eq!(log.class(), None);
        assert_eq!(log.matching(), log.len());
    }
}
