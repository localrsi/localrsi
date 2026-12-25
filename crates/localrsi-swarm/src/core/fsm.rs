//! The agent state machine (spec `08`, section 2.4) as one constant table (CP-09).
//!
//! A trigger here is an outcome that the reducer has already resolved, for example "the turn is
//! complete and its rung is used up". The table then says whether that outcome may happen in the
//! current state. The guards themselves are in `reducer.rs`.

use localrsi_types::swarm::{AgentPhase, StopReason};

use super::arena::SlotState;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Trigger {
    /// T-02.
    Allot,
    /// T-03.
    Grant,
    /// T-04.
    Started,
    /// T-05, T-07.
    ToSql,
    /// T-06, T-12.
    ToTransform,
    /// T-09, T-13.
    ToVerify,
    /// T-08, T-10, T-14, T-17: the turn is complete and turns are left in the rung.
    TurnDone,
    /// T-08, T-10, T-15, T-17: the turn is complete and the rung is used up.
    RungDone,
    /// T-16, T-17, CP-06.
    LimitReached,
    /// T-11.
    Answered,
    /// T-18.
    Retry,
    /// T-19.
    Permanent,
    /// T-20 for a model step.
    TimerModel,
    /// T-20 for a tool step.
    TimerSql,
    TimerTransform,
    TimerVerify,
    /// T-21.
    Promote,
    /// T-22.
    Prune,
    /// T-23.
    Hold,
    /// T-24.
    Release,
    ReleaseAtRung,
    /// T-25: the agent has no effect in flight.
    StopPruned,
    StopBudget,
    StopCancelled,
    /// T-26: the agent has one, so only the flag is set.
    StopInFlight,
    /// T-27: that effect has ended.
    StoppedPruned,
    StoppedBudget,
    StoppedCancelled,
    /// T-28.
    AttemptLimit,
    /// T-29.
    HoldInFlight,
    /// T-30.
    HoldDone,
    /// CP-08: an illegal event stops its agent.
    Illegal,
}

pub(crate) const TRIGGERS: usize = Trigger::Illegal as usize + 1;
pub(crate) const STATES: usize = SlotState::Cancelled as usize + 1;

use SlotState as S;
use Trigger as T;

/// A model call is in flight.
const MODEL: &[S] = &[S::Leased, S::Generating];
/// A tool effect is in flight.
const TOOL: &[S] = &[S::AwaitSql, S::AwaitTransform, S::AwaitVerify];
const IN_FLIGHT: &[S] = &[
    S::Leased,
    S::Generating,
    S::AwaitSql,
    S::AwaitTransform,
    S::AwaitVerify,
];
/// Where a turn can become complete.
const COMPLETING: &[S] = &[
    S::Generating,
    S::AwaitSql,
    S::AwaitTransform,
    S::AwaitVerify,
];
const IDLE: &[S] = &[S::Parked, S::Ready, S::Backoff, S::AtRung];
const RESTING: &[S] = &[S::Parked, S::Ready, S::Backoff, S::AtRung, S::Held];
const LIVE: &[S] = &[
    S::Parked,
    S::Ready,
    S::Leased,
    S::Generating,
    S::AwaitSql,
    S::AwaitTransform,
    S::AwaitVerify,
    S::Backoff,
    S::AtRung,
    S::Held,
];

/// `None` as the target means "unchanged".
const ROWS: &[(T, &[S], Option<S>)] = &[
    (T::Allot, &[S::Parked], Some(S::Ready)),
    (T::Grant, &[S::Ready], Some(S::Leased)),
    (T::Started, &[S::Leased], Some(S::Generating)),
    (T::ToSql, &[S::Generating], Some(S::AwaitSql)),
    (
        T::ToTransform,
        &[S::Generating, S::AwaitSql],
        Some(S::AwaitTransform),
    ),
    (
        T::ToVerify,
        &[S::Generating, S::AwaitSql, S::AwaitTransform],
        Some(S::AwaitVerify),
    ),
    (T::TurnDone, COMPLETING, Some(S::Ready)),
    (T::RungDone, COMPLETING, Some(S::AtRung)),
    (T::LimitReached, COMPLETING, Some(S::BudgetExhausted)),
    (T::Answered, &[S::Generating], Some(S::Finished)),
    (T::Retry, IN_FLIGHT, Some(S::Backoff)),
    (T::Permanent, MODEL, Some(S::Failed)),
    (T::TimerModel, &[S::Backoff], Some(S::Ready)),
    (T::TimerSql, &[S::Backoff], Some(S::AwaitSql)),
    (T::TimerTransform, &[S::Backoff], Some(S::AwaitTransform)),
    (T::TimerVerify, &[S::Backoff], Some(S::AwaitVerify)),
    (T::Promote, &[S::AtRung], Some(S::Parked)),
    (T::Prune, &[S::AtRung], Some(S::Pruned)),
    (T::Hold, IDLE, Some(S::Held)),
    (T::Release, &[S::Held], Some(S::Parked)),
    (T::ReleaseAtRung, &[S::Held], Some(S::AtRung)),
    (T::StopPruned, RESTING, Some(S::Pruned)),
    (T::StopBudget, RESTING, Some(S::BudgetExhausted)),
    (T::StopCancelled, RESTING, Some(S::Cancelled)),
    (T::StopInFlight, IN_FLIGHT, None),
    (T::StoppedPruned, IN_FLIGHT, Some(S::Pruned)),
    (T::StoppedBudget, IN_FLIGHT, Some(S::BudgetExhausted)),
    (T::StoppedCancelled, IN_FLIGHT, Some(S::Cancelled)),
    (T::AttemptLimit, IN_FLIGHT, Some(S::Quarantined)),
    (T::HoldInFlight, IN_FLIGHT, None),
    (T::HoldDone, COMPLETING, Some(S::Held)),
    (T::Illegal, LIVE, Some(S::Failed)),
];

const _: () = assert!(TOOL.len() + MODEL.len() == IN_FLIGHT.len());

/// `TABLE[state][trigger]`. `None` is an illegal pair.
pub(crate) const TABLE: [[Option<SlotState>; TRIGGERS]; STATES] = {
    let mut table = [[None; TRIGGERS]; STATES];
    let mut row = 0;
    while row < ROWS.len() {
        let (trigger, from, to) = ROWS[row];
        let mut index = 0;
        while index < from.len() {
            let state = from[index];
            table[state as usize][trigger as usize] = Some(match to {
                Some(next) => next,
                None => state,
            });
            index += 1;
        }
        row += 1;
    }
    table
};

#[must_use]
pub(crate) const fn next(state: SlotState, trigger: Trigger) -> Option<SlotState> {
    TABLE[state as usize][trigger as usize]
}

#[must_use]
pub(crate) const fn is_terminal(state: SlotState) -> bool {
    state as u8 >= S::Finished as u8
}

/// A model call or a tool is running for the agent.
#[must_use]
pub(crate) const fn in_flight(state: SlotState) -> bool {
    matches!(
        state,
        S::Leased | S::Generating | S::AwaitSql | S::AwaitTransform | S::AwaitVerify
    )
}

/// Part of the bounded active set (section 3.1).
#[must_use]
pub(crate) const fn is_active(state: SlotState) -> bool {
    in_flight(state) || matches!(state, S::Ready | S::Backoff)
}

/// The coarser durable phase. `from_tool` says where a `Backoff` came from.
#[must_use]
pub(crate) const fn durable_phase(state: SlotState, from_tool: Option<SlotState>) -> AgentPhase {
    match state {
        S::Parked | S::Ready | S::AtRung | S::Held => AgentPhase::Ready,
        S::Leased | S::Generating => AgentPhase::AwaitingModel,
        S::AwaitSql | S::AwaitTransform => AgentPhase::AwaitingTool,
        S::AwaitVerify => AgentPhase::AwaitingVerifier,
        S::Backoff => match from_tool {
            Some(S::AwaitVerify) => AgentPhase::AwaitingVerifier,
            Some(_) => AgentPhase::AwaitingTool,
            None => AgentPhase::AwaitingModel,
        },
        S::Finished => AgentPhase::Finished,
        S::Pruned | S::Cancelled => AgentPhase::Cancelled,
        S::BudgetExhausted => AgentPhase::BudgetExhausted,
        S::Quarantined => AgentPhase::Quarantined,
        S::Failed => AgentPhase::Failed,
    }
}

/// The terminal class of a stop. `started` is false for an agent that never took a turn: section
/// 5.2 lists those as `Cancelled` when the budget ends the run.
#[must_use]
pub(crate) const fn stop_triggers(reason: StopReason, started: bool) -> (Trigger, Trigger) {
    match reason {
        StopReason::RungPruned
        | StopReason::NoveltyStall
        | StopReason::InvalidActions
        | StopReason::Security
        | StopReason::Invalidated => (T::StopPruned, T::StoppedPruned),
        StopReason::RunBudget if started => (T::StopBudget, T::StoppedBudget),
        StopReason::RunBudget
        | StopReason::PhaseEnded
        | StopReason::Operator
        | StopReason::Shutdown => (T::StopCancelled, T::StoppedCancelled),
    }
}

/// `AgentSlot::stop`. 0 is "not stopped".
#[must_use]
pub(crate) const fn stop_code(reason: StopReason) -> u8 {
    reason as u8 + 1
}

/// `AgentSlot::stop` of an agent that an illegal event ends (CP-08) as soon as its turn has. No
/// [`StopReason`] has it.
pub(crate) const STOP_ILLEGAL: u8 = 10;

/// How a stop with this code ends an effect in flight (T-27).
#[must_use]
pub(crate) const fn stopped(code: u8) -> Option<Trigger> {
    match (code, stop_reason(code)) {
        (STOP_ILLEGAL, _) => Some(T::Illegal),
        (_, Some(reason)) => Some(stop_triggers(reason, true).1),
        (_, None) => None,
    }
}

#[must_use]
pub(crate) const fn stop_reason(code: u8) -> Option<StopReason> {
    const ALL: [StopReason; 9] = [
        StopReason::RungPruned,
        StopReason::NoveltyStall,
        StopReason::InvalidActions,
        StopReason::Security,
        StopReason::Invalidated,
        StopReason::RunBudget,
        StopReason::PhaseEnded,
        StopReason::Operator,
        StopReason::Shutdown,
    ];
    if code == 0 || code as usize > ALL.len() {
        return None;
    }
    Some(ALL[code as usize - 1])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Section 2.4, written out a second time by hand. Rows are states and columns are triggers,
    /// both in declaration order. `.` is illegal, a letter names the next state.
    ///
    /// Letters: P parked, r ready, L leased, G generating, S await_sql, T await_transform,
    /// V await_verify, B backoff, R at_rung, H held, F finished, p pruned, b budget_exhausted,
    /// q quarantined, f failed, c cancelled.
    const SPEC: [(&str, &str); STATES] = [
        // start  tool  done   err  timer  rung hold stop  stopped hold ill
        ("parked", "r.. ... .... .. .... .. H.. pbc ..... .. f"),
        ("ready", ".L. ... .... .. .... .. H.. pbc ..... .. f"),
        ("leased", "..G ... .... Bf .... .. ... ... Lpbcq L. f"),
        ("generating", "... STV rRbF Bf .... .. ... ... Gpbcq GH f"),
        ("await_sql", "... .TV rRb. B. .... .. ... ... Spbcq SH f"),
        (
            "await_transform",
            "... ..V rRb. B. .... .. ... ... Tpbcq TH f",
        ),
        ("await_verify", "... ... rRb. B. .... .. ... ... Vpbcq VH f"),
        ("backoff", "... ... .... .. rSTV .. H.. pbc ..... .. f"),
        ("at_rung", "... ... .... .. .... Pp H.. pbc ..... .. f"),
        ("held", "... ... .... .. .... .. .PR pbc ..... .. f"),
        ("finished", "................................"),
        ("pruned", "................................"),
        ("budget_exhausted", "................................"),
        ("quarantined", "................................"),
        ("failed", "................................"),
        ("cancelled", "................................"),
    ];

    const LETTERS: &str = "PrLGSTVBRHFpbqfc";

    fn state(index: usize) -> SlotState {
        const ALL: [SlotState; STATES] = [
            S::Parked,
            S::Ready,
            S::Leased,
            S::Generating,
            S::AwaitSql,
            S::AwaitTransform,
            S::AwaitVerify,
            S::Backoff,
            S::AtRung,
            S::Held,
            S::Finished,
            S::Pruned,
            S::BudgetExhausted,
            S::Quarantined,
            S::Failed,
            S::Cancelled,
        ];
        assert_eq!(ALL[index] as usize, index);
        ALL[index]
    }

    #[test]
    fn cp_08_transition_table() {
        let mut legal = 0;
        for (from, (name, row)) in SPEC.iter().enumerate() {
            let cells: Vec<char> = row.chars().filter(|c| *c != ' ').collect();
            assert_eq!(cells.len(), TRIGGERS, "{name}");
            for (trigger, cell) in cells.into_iter().enumerate() {
                let expected = LETTERS.find(cell).map(state);
                assert_eq!(TABLE[from][trigger], expected, "{name}, trigger {trigger}");
                legal += usize::from(expected.is_some());
            }
        }
        assert_eq!(legal, TABLE.iter().flatten().flatten().count());
        assert_eq!(STATES * TRIGGERS, 512);
    }

    #[test]
    fn no_trigger_leaves_a_terminal_state() {
        for (from, row) in TABLE.iter().enumerate() {
            if is_terminal(state(from)) {
                assert!(row.iter().all(Option::is_none));
            } else {
                // Every live state has a way to a terminal one, so no agent can be stuck.
                assert!(row.iter().flatten().any(|next| is_terminal(*next)));
            }
        }
    }

    #[test]
    fn stop_codes_round_trip() {
        assert_eq!(stop_reason(0), None);
        assert_eq!(stop_reason(STOP_ILLEGAL), None);
        assert_eq!(stopped(0), None);
        assert_eq!(stopped(STOP_ILLEGAL), Some(Trigger::Illegal));
        for code in 1..=9 {
            let reason = stop_reason(code).unwrap();
            assert_eq!(stop_code(reason), code);
        }
        assert_eq!(stop_triggers(StopReason::RunBudget, true).0, T::StopBudget);
        assert_eq!(
            stop_triggers(StopReason::RunBudget, false).0,
            T::StopCancelled
        );
    }
}
