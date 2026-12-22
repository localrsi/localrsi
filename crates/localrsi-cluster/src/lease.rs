//! Lease table of model turns (spec `08`, section 9.1). No I/O, no clock, no lock of its own.
//!
//! ```text
//! Queued ──claim──► Leased(node, token, expires) ──submit(token)──► receipt
//!    ▲                 │
//!    └── expired, returned, node lost
//! ```
//!
//! Every grant takes a new `lease_epoch` from one counter that only grows. A step has at most one
//! current token, and accepting a result removes the lease in the same call, so no result is
//! applied twice, whatever a slow or partitioned worker does later.

use std::collections::{BTreeSet, HashMap, VecDeque};

use localrsi_types::{
    cluster::RolloutTask,
    id::{AgentId, ContentHash, NodeId, StepId},
    inference::PlacementHint,
};
use tokio::sync::mpsc::UnboundedSender;

use crate::proto;

/// A lease ends this long after the last heartbeat (CP-142).
pub(crate) const LEASE_MS: u32 = 6_000;
/// A warm turn waits this long for the node that holds its prefix.
const STEAL_AFTER_MS: i64 = 2_000;
/// A turn whose lease expired this often takes its worker down with it.
const LEASES_MAX: u32 = 5;
/// Receipts kept to answer repeated submissions (CP-141).
const RECEIPTS_MAX: usize = 8_192;
const HOMES_MAX: usize = 4_096;
/// Recent prefixes remembered per node, as many as a worker may report.
pub(crate) const PREFIXES_MAX: usize = 64;

/// Compared for equality. A worker cannot make one; it only returns what it was given.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct LeaseToken {
    pub run_epoch: u64,
    pub lease_epoch: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct Turn {
    pub task: RolloutTask,
    pub run_epoch: u64,
    pub json_schema: Option<String>,
    pub token_logprobs: bool,
    pub hint: Option<PlacementHint>,
    /// By the coordinator's clock.
    pub deadline: Option<i64>,
}

/// What the owner of a turn hears about it.
#[derive(Debug)]
pub(crate) enum TurnEvent {
    /// May come again after a lease was lost.
    Granted,
    /// Last event.
    Settled(Settled),
    /// Last event.
    Failed(TurnFailure),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TurnFailure {
    /// Lost [`LEASES_MAX`] leases.
    Exhausted,
    /// No node holds the adapter version any more.
    StaleAdapter { version: u64, current: u64 },
}

#[derive(Debug)]
pub(crate) struct Settled {
    pub node: NodeId,
    pub result: proto::submit_turn_result_request::Result,
    pub granted: i64,
    pub finished: i64,
}

struct Lease {
    node: NodeId,
    token: LeaseToken,
    expires: i64,
    granted: i64,
}

struct Entry {
    turn: Turn,
    /// Place in the queue. A requeued turn keeps it, so it runs before younger turns.
    ticket: u64,
    queued_at: i64,
    lease: Option<Lease>,
    expiries: u32,
    events: UnboundedSender<TurnEvent>,
}

#[derive(Clone, Copy)]
struct Receipt {
    node: NodeId,
    token: LeaseToken,
    content: ContentHash,
}

#[derive(Debug)]
pub(crate) struct Grant {
    pub task: RolloutTask,
    pub token: LeaseToken,
    pub json_schema: Option<String>,
    pub token_logprobs: bool,
    pub deadline_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Verdict {
    Accepted,
    Duplicate,
    Fenced,
}

/// Counters since the coordinator started.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LeaseStats {
    pub granted: u64,
    pub accepted: u64,
    pub duplicate: u64,
    /// Results refused because their token was not current.
    pub fenced: u64,
    pub expired: u64,
    /// Returned by a draining worker, or taken from a lost node.
    pub returned: u64,
    pub revoked: u64,
    /// Granted to a node other than the one that ran the agent last.
    pub stolen: u64,
    /// Completion tokens of fenced results (CP-144).
    pub wasted_tokens: u64,
}

pub(crate) struct LeaseTable {
    entries: HashMap<StepId, Entry>,
    queue: BTreeSet<(u64, StepId)>,
    next_ticket: u64,
    lease_epoch: u64,
    receipts: HashMap<StepId, Receipt>,
    receipt_order: VecDeque<StepId>,
    homes: HashMap<AgentId, NodeId>,
    home_order: VecDeque<AgentId>,
    prefixes: HashMap<NodeId, VecDeque<u64>>,
    /// The newest time seen, so a clock that is set back cannot extend a lease twice.
    now: i64,
    pub stats: LeaseStats,
}

impl LeaseTable {
    /// `start` is the number of coordinator starts. It fills the upper half of every
    /// `lease_epoch`, so tokens of two processes differ even if a caller repeats a `run_epoch`.
    pub fn new(start: u64) -> Self {
        Self {
            entries: HashMap::new(),
            queue: BTreeSet::new(),
            next_ticket: 0,
            lease_epoch: start << 32,
            receipts: HashMap::new(),
            receipt_order: VecDeque::new(),
            homes: HashMap::new(),
            home_order: VecDeque::new(),
            prefixes: HashMap::new(),
            now: i64::MIN,
            stats: LeaseStats::default(),
        }
    }

    #[cfg(test)]
    pub fn queued(&self) -> usize {
        self.queue.len()
    }

    fn advance(&mut self, now: i64) -> i64 {
        self.now = self.now.max(now);
        self.now
    }

    /// Returns the ticket that [`Self::cancel`] needs. `None`: the step is already open.
    pub fn enqueue(
        &mut self,
        turn: Turn,
        now: i64,
        events: UnboundedSender<TurnEvent>,
    ) -> Option<u64> {
        let now = self.advance(now);
        let step = turn.task.step_id;
        if self.entries.contains_key(&step) {
            return None;
        }
        let ticket = self.next_ticket;
        self.next_ticket += 1;
        self.queue.insert((ticket, step));
        self.entries.insert(
            step,
            Entry {
                turn,
                ticket,
                queued_at: now,
                lease: None,
                expiries: 0,
                events,
            },
        );
        Some(ticket)
    }

    /// At most `lanes` turns for `node`: first those whose agent ran there, warm ones before
    /// others, then those that share a prefix with it, then those without a node, then those that
    /// waited too long for their own node.
    pub fn claim(
        &mut self,
        node: NodeId,
        lanes: u32,
        reported: &[u64],
        now: i64,
        serves: impl Fn(u64) -> bool,
        online: impl Fn(NodeId) -> bool,
    ) -> Vec<Grant> {
        self.expire(now);
        let now = self.now;
        let known = self.prefixes.get(&node);
        let shares = |hint: &PlacementHint| {
            hint.prefix.iter().any(|prefix| {
                *prefix != 0
                    && (reported.contains(prefix)
                        || known.is_some_and(|known| known.contains(prefix)))
            })
        };
        let mut found: Vec<(u8, u64, StepId)> = Vec::new();
        for (ticket, step) in &self.queue {
            let Some(entry) = self.entries.get(step) else {
                continue;
            };
            if !serves(entry.turn.task.adapter_version) {
                continue;
            }
            let hint = entry.turn.hint.as_ref();
            let home = hint
                .and_then(|hint| self.homes.get(&hint.affinity))
                .filter(|home| online(**home));
            let warm = hint.is_some_and(|hint| hint.warm);
            let rank = match home {
                Some(home) if *home == node => u8::from(!warm),
                Some(_) if warm && now - entry.queued_at < STEAL_AFTER_MS => continue,
                Some(_) => 4,
                None if hint.is_some_and(shares) => 2,
                None => 3,
            };
            found.push((rank, *ticket, *step));
        }
        found.sort_unstable();
        found.truncate(lanes as usize);
        found
            .into_iter()
            .filter_map(|(rank, _, step)| self.grant(node, step, rank == 4))
            .collect()
    }

    fn grant(&mut self, node: NodeId, step: StepId, stolen: bool) -> Option<Grant> {
        let now = self.now;
        let entry = self.entries.get_mut(&step)?;
        self.queue.remove(&(entry.ticket, step));
        self.lease_epoch += 1;
        let token = LeaseToken {
            run_epoch: entry.turn.run_epoch,
            lease_epoch: self.lease_epoch,
        };
        entry.lease = Some(Lease {
            node,
            token,
            expires: now + i64::from(LEASE_MS),
            granted: now,
        });
        // The owner may be gone. Its guard then cancels the step.
        entry.events.send(TurnEvent::Granted).ok();
        self.stats.granted += 1;
        self.stats.stolen += u64::from(stolen);
        let turn = entry.turn.clone();
        if let Some(hint) = &turn.hint {
            self.remember(node, hint);
        }
        let left = turn.deadline.map_or(i64::MAX, |deadline| deadline - now);
        Some(Grant {
            deadline_ms: u64::try_from(left).unwrap_or(0),
            task: turn.task,
            token,
            json_schema: turn.json_schema,
            token_logprobs: turn.token_logprobs,
        })
    }

    fn remember(&mut self, node: NodeId, hint: &PlacementHint) {
        if self.homes.insert(hint.affinity, node).is_none() {
            self.home_order.push_back(hint.affinity);
            if self.home_order.len() > HOMES_MAX
                && let Some(oldest) = self.home_order.pop_front()
            {
                self.homes.remove(&oldest);
            }
        }
        let recent = self.prefixes.entry(node).or_default();
        for prefix in hint.prefix.into_iter().filter(|prefix| *prefix != 0) {
            recent.retain(|known| *known != prefix);
            recent.push_front(prefix);
        }
        recent.truncate(PREFIXES_MAX);
    }

    /// `true` extends the lease. `false` tells the worker to stop and discard (CP-142).
    pub fn heartbeat(&mut self, node: NodeId, step: StepId, token: LeaseToken, now: i64) -> bool {
        self.expire(now);
        let expires = self.now + i64::from(LEASE_MS);
        match self.current(node, step, token) {
            Some(lease) => {
                lease.expires = expires;
                true
            }
            None => false,
        }
    }

    fn current(&mut self, node: NodeId, step: StepId, token: LeaseToken) -> Option<&mut Lease> {
        self.entries
            .get_mut(&step)?
            .lease
            .as_mut()
            .filter(|lease| lease.node == node && lease.token == token)
    }

    /// The turn that `submit` with the same arguments would settle.
    pub fn held(
        &mut self,
        node: NodeId,
        step: StepId,
        token: LeaseToken,
        now: i64,
    ) -> Option<&Turn> {
        self.expire(now);
        self.current(node, step, token)?;
        self.entries.get(&step).map(|entry| &entry.turn)
    }

    /// CP-140: checks the token, settles the step and tells its owner, all in one call.
    pub fn submit(
        &mut self,
        node: NodeId,
        step: StepId,
        token: LeaseToken,
        content: ContentHash,
        result: proto::submit_turn_result_request::Result,
        now: i64,
    ) -> Verdict {
        self.expire(now);
        let granted = self.current(node, step, token).map(|lease| lease.granted);
        if let Some(granted) = granted
            && let Some(entry) = self.entries.remove(&step)
        {
            self.keep_receipt(
                step,
                Receipt {
                    node,
                    token,
                    content,
                },
            );
            self.stats.accepted += 1;
            let settled = Settled {
                node,
                result,
                granted,
                finished: self.now,
            };
            entry.events.send(TurnEvent::Settled(settled)).ok();
            return Verdict::Accepted;
        }
        let repeated = self.receipts.get(&step).is_some_and(|receipt| {
            receipt.node == node && receipt.token == token && receipt.content == content
        });
        if repeated {
            self.stats.duplicate += 1;
            return Verdict::Duplicate;
        }
        self.stats.fenced += 1;
        if let proto::submit_turn_result_request::Result::Output(output) = &result {
            self.stats.wasted_tokens += u64::from(output.completion_tokens);
        }
        Verdict::Fenced
    }

    fn keep_receipt(&mut self, step: StepId, receipt: Receipt) {
        if self.receipts.insert(step, receipt).is_none() {
            self.receipt_order.push_back(step);
            if self.receipt_order.len() > RECEIPTS_MAX
                && let Some(oldest) = self.receipt_order.pop_front()
            {
                self.receipts.remove(&oldest);
            }
        }
    }

    /// Whether `node` delivered the accepted result of `step`.
    pub fn produced(&self, node: NodeId, step: StepId) -> bool {
        self.receipts
            .get(&step)
            .is_some_and(|receipt| receipt.node == node)
    }

    /// The worker gives a turn back. A token that is not current changes nothing.
    pub fn give_back(&mut self, node: NodeId, step: StepId, token: LeaseToken, now: i64) -> bool {
        self.expire(now);
        let held = self.current(node, step, token).is_some();
        if held {
            self.stats.returned += 1;
            self.requeue(step);
        }
        held
    }

    fn requeue(&mut self, step: StepId) {
        if let Some(entry) = self.entries.get_mut(&step) {
            entry.lease = None;
            entry.queued_at = self.now;
            self.queue.insert((entry.ticket, step));
        }
    }

    /// All leases of a lost or revoked node go back to the queue.
    pub fn node_lost(&mut self, node: NodeId, now: i64) -> usize {
        self.expire(now);
        self.prefixes.remove(&node);
        let steps = self.leased(|lease| lease.node == node);
        self.stats.returned += steps.len() as u64;
        for step in &steps {
            self.requeue(*step);
        }
        steps.len()
    }

    /// Requeues every expired lease. Every other call does this first, so an expired token is
    /// never accepted, even when no reaper ran in between.
    pub fn expire(&mut self, now: i64) -> usize {
        let now = self.advance(now);
        let steps = self.leased(|lease| lease.expires <= now);
        self.stats.expired += steps.len() as u64;
        for step in &steps {
            let exhausted = self.entries.get_mut(step).is_some_and(|entry| {
                entry.expiries += 1;
                entry.expiries >= LEASES_MAX
            });
            if exhausted {
                self.fail(*step, TurnFailure::Exhausted);
            } else {
                self.requeue(*step);
            }
        }
        steps.len()
    }

    fn leased(&self, which: impl Fn(&Lease) -> bool) -> Vec<StepId> {
        self.entries
            .iter()
            .filter(|(_, entry)| entry.lease.as_ref().is_some_and(&which))
            .map(|(step, _)| *step)
            .collect()
    }

    fn fail(&mut self, step: StepId, failure: TurnFailure) {
        if let Some(entry) = self.entries.remove(&step) {
            self.queue.remove(&(entry.ticket, step));
            entry.events.send(TurnEvent::Failed(failure)).ok();
        }
    }

    /// Fails queued turns whose adapter version no node can serve.
    pub fn fail_unservable(&mut self, current: u64, servable: impl Fn(u64) -> bool) {
        let lost: Vec<(StepId, u64)> = self
            .queue
            .iter()
            .filter_map(|(_, step)| {
                let version = self.entries.get(step)?.turn.task.adapter_version;
                (!servable(version)).then_some((*step, version))
            })
            .collect();
        for (step, version) in lost {
            self.fail(step, TurnFailure::StaleAdapter { version, current });
        }
    }

    /// The owner no longer wants the turn. Returns the lease to revoke on its node.
    pub fn cancel(&mut self, step: StepId, ticket: u64) -> Option<(NodeId, LeaseToken)> {
        if self.entries.get(&step)?.ticket != ticket {
            return None;
        }
        self.queue.remove(&(ticket, step));
        let lease = self.entries.remove(&step)?.lease?;
        self.stats.revoked += 1;
        Some((lease.node, lease.token))
    }
}

#[cfg(test)]
mod tests {
    use localrsi_types::{inference::SamplingParams, num::FiniteF64};
    use proto::submit_turn_result_request::Result as Outcome;
    use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};

    use super::*;

    const A: NodeId = NodeId([1; 16]);
    const B: NodeId = NodeId([2; 16]);

    fn step(n: u8) -> StepId {
        StepId([n; 16])
    }

    fn turn(n: u8) -> Turn {
        Turn {
            task: RolloutTask {
                step_id: step(n),
                model: "m".to_owned(),
                adapter_version: 0,
                messages: vec![],
                sampling: SamplingParams {
                    temperature: FiniteF64::new(1.0).unwrap(),
                    top_p: FiniteF64::new(1.0).unwrap(),
                    max_tokens: 8,
                    stop: vec![],
                    seed: None,
                },
            },
            run_epoch: 3,
            json_schema: None,
            token_logprobs: false,
            hint: None,
            deadline: None,
        }
    }

    fn output(tokens: u32) -> Outcome {
        Outcome::Output(proto::TurnOutput {
            completion_tokens: tokens,
            ..Default::default()
        })
    }

    fn content(n: u8) -> ContentHash {
        ContentHash([n; 32])
    }

    fn claim(table: &mut LeaseTable, node: NodeId, lanes: u32, now: i64) -> Vec<Grant> {
        table.claim(node, lanes, &[], now, |_| true, |_| true)
    }

    fn add(table: &mut LeaseTable, turn: Turn, now: i64) -> (u64, UnboundedReceiver<TurnEvent>) {
        let (sender, receiver) = unbounded_channel();
        (table.enqueue(turn, now, sender).unwrap(), receiver)
    }

    fn settled(events: &mut UnboundedReceiver<TurnEvent>) -> usize {
        std::iter::from_fn(|| events.try_recv().ok())
            .filter(|event| matches!(event, TurnEvent::Settled(_)))
            .count()
    }

    #[test]
    fn cp_140_a_late_result_is_fenced_and_the_new_lease_wins_once() {
        let mut table = LeaseTable::new(1);
        let (_, mut events) = add(&mut table, turn(1), 0);
        let old = claim(&mut table, A, 1, 0)[0].token;
        // Nobody ran the reaper. The submission itself notices the expiry.
        let late = table.submit(A, step(1), old, content(1), output(5), 6_000);
        assert_eq!(late, Verdict::Fenced);
        let new = claim(&mut table, B, 1, 6_001)[0].token;
        assert!(new > old);
        assert_eq!(
            table.submit(A, step(1), old, content(1), output(5), 6_002),
            Verdict::Fenced
        );
        // CP-146: a stolen token is useless on another node.
        assert_eq!(
            table.submit(A, step(1), new, content(1), output(5), 6_003),
            Verdict::Fenced
        );
        assert_eq!(
            table.submit(B, step(1), new, content(2), output(7), 6_004),
            Verdict::Accepted
        );
        // CP-141
        assert_eq!(
            table.submit(B, step(1), new, content(2), output(7), 6_005),
            Verdict::Duplicate
        );
        assert_eq!(
            table.submit(B, step(1), new, content(3), output(7), 6_006),
            Verdict::Fenced,
            "same token, other content"
        );
        assert_eq!(settled(&mut events), 1);
        assert_eq!(table.stats.wasted_tokens, 5 + 5 + 5 + 7);
        assert!(table.produced(B, step(1)) && !table.produced(A, step(1)));
    }

    #[test]
    fn cp_142_heartbeats_extend_a_lease_until_they_stop() {
        let mut table = LeaseTable::new(1);
        let (_, _events) = add(&mut table, turn(1), 0);
        let token = claim(&mut table, A, 1, 0)[0].token;
        for now in [2_000, 7_999, 13_998] {
            assert!(table.heartbeat(A, step(1), token, now), "{now}");
        }
        assert!(!table.heartbeat(B, step(1), token, 13_999), "other node");
        assert!(!table.heartbeat(A, step(1), token, 19_998), "expired");
        // The clock was set back. The lease stays lost.
        assert!(!table.heartbeat(A, step(1), token, 0));
        assert_eq!((table.queued(), table.stats.expired), (1, 1));
    }

    #[test]
    fn a_requeued_turn_keeps_its_place_and_a_poison_turn_ends() {
        let mut table = LeaseTable::new(1);
        let (_, mut first) = add(&mut table, turn(1), 0);
        let (_, _second) = add(&mut table, turn(2), 0);
        let mut now = 0;
        for _ in 0..LEASES_MAX {
            let grants = claim(&mut table, A, 1, now);
            assert_eq!(grants[0].task.step_id, step(1));
            now += i64::from(LEASE_MS);
        }
        assert_eq!(table.expire(now), 1);
        let last = std::iter::from_fn(|| first.try_recv().ok()).last();
        assert!(matches!(
            last,
            Some(TurnEvent::Failed(TurnFailure::Exhausted))
        ));
        assert_eq!(claim(&mut table, A, 9, now)[0].task.step_id, step(2));
    }

    #[test]
    fn returned_lost_and_cancelled_turns() {
        let mut table = LeaseTable::new(1);
        let (_, _one) = add(&mut table, turn(1), 0);
        let (ticket, _two) = add(&mut table, turn(2), 0);
        let grants = claim(&mut table, A, 2, 0);
        assert!(!table.give_back(B, step(1), grants[0].token, 1));
        assert!(table.give_back(A, step(1), grants[0].token, 1));
        assert!(!table.give_back(A, step(1), grants[0].token, 1));
        assert_eq!(table.cancel(step(2), ticket + 1), None, "a newer owner");
        assert_eq!(table.cancel(step(2), ticket), Some((A, grants[1].token)));
        assert_eq!(
            table.submit(A, step(2), grants[1].token, content(1), output(1), 2),
            Verdict::Fenced
        );
        assert_eq!(claim(&mut table, A, 2, 3).len(), 1);
        assert_eq!(table.node_lost(A, 4), 1);
        assert_eq!(table.queued(), 1);
        let (sender, _receiver) = unbounded_channel();
        assert_eq!(table.enqueue(turn(1), 5, sender), None, "already open");
    }

    #[test]
    fn a_warm_turn_waits_for_its_node_and_is_then_stolen() {
        let hinted = |n: u8, warm| {
            let mut turn = turn(n);
            turn.hint = Some(PlacementHint {
                affinity: AgentId([9; 16]),
                prefix: [7, 8, 0, 0],
                warm,
            });
            turn
        };
        let mut table = LeaseTable::new(1);
        let (_, _a) = add(&mut table, hinted(1, false), 0);
        let token = claim(&mut table, A, 1, 0)[0].token;
        table.submit(A, step(1), token, content(1), output(1), 1);

        let (_, _b) = add(&mut table, hinted(2, true), 10);
        let (_, _c) = add(&mut table, turn(3), 10);
        // A takes its own warm turn before the older queue order would matter to B.
        assert!(
            claim(&mut table, B, 9, 11)
                .iter()
                .all(|grant| grant.task.step_id == step(3))
        );
        assert!(claim(&mut table, B, 1, 2_009).is_empty());
        assert_eq!(claim(&mut table, B, 1, 2_010)[0].task.step_id, step(2));
        assert_eq!(table.stats.stolen, 1);

        // Its node is gone, so nobody waits.
        let (_, _d) = add(&mut table, hinted(4, true), 3_000);
        let grants = table.claim(A, 1, &[], 3_000, |_| true, |node| node != B);
        assert_eq!(grants[0].task.step_id, step(4));
    }

    #[test]
    fn only_a_node_with_the_adapter_version_gets_the_turn() {
        let mut table = LeaseTable::new(1);
        let mut old = turn(1);
        old.task.adapter_version = 4;
        let (_, mut events) = add(&mut table, old, 0);
        assert!(table.claim(A, 1, &[], 0, |v| v == 5, |_| true).is_empty());
        table.fail_unservable(5, |version| version >= 5);
        assert!(matches!(
            events.try_recv(),
            Ok(TurnEvent::Failed(TurnFailure::StaleAdapter {
                version: 4,
                current: 5
            }))
        ));
        assert_eq!(table.queued(), 0);
    }

    #[test]
    fn cp_145_tokens_of_two_processes_never_meet() {
        let (mut old, mut new) = (LeaseTable::new(1), LeaseTable::new(2));
        let (_, _a) = add(&mut old, turn(1), 0);
        let (_, _b) = add(&mut new, turn(1), 0);
        let stale = claim(&mut old, A, 1, 0)[0].token;
        let fresh = claim(&mut new, A, 1, 0)[0].token;
        assert!(fresh > stale);
        assert_eq!(
            new.submit(A, step(1), stale, content(1), output(1), 1),
            Verdict::Fenced
        );
    }

    /// `lease_model` of spec `08`, section 11.1: random claims, heartbeats, expiries, losses,
    /// restarts and late results against a model that knows only the rule "the newest token,
    /// before its expiry, once".
    #[test]
    fn lease_model() {
        #[derive(Clone, Copy)]
        struct Known {
            node: NodeId,
            step: StepId,
            token: LeaseToken,
        }
        for seed in 0..64_u64 {
            // SplitMix64.
            let mut state = seed;
            let mut random = |below: u64| {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                (z ^ (z >> 31)) % below
            };
            let nodes = [A, B, NodeId([3; 16])];
            let (mut now, mut start) = (0_i64, 1);
            let mut table = LeaseTable::new(start);
            let mut issued: Vec<Known> = vec![];
            // Current token and expiry per step. Absent: queued or done.
            let mut current: HashMap<StepId, (NodeId, LeaseToken, i64)> = HashMap::new();
            let mut owners: HashMap<StepId, UnboundedReceiver<TurnEvent>> = HashMap::new();
            let mut settled_steps: HashMap<StepId, usize> = HashMap::new();
            for n in 0..12 {
                owners.insert(step(n), add(&mut table, turn(n), now).1);
            }
            for _ in 0..400 {
                now += i64::try_from(random(1_500)).unwrap();
                current.retain(|_, (_, _, expires)| *expires > now);
                let node = nodes[usize::try_from(random(3)).unwrap()];
                match random(10) {
                    0..3 => {
                        for grant in claim(&mut table, node, 2, now) {
                            let known = Known {
                                node,
                                step: grant.task.step_id,
                                token: grant.token,
                            };
                            assert!(!current.contains_key(&known.step), "two live leases");
                            assert!(issued.iter().all(|old| old.token < known.token));
                            current.insert(known.step, (node, known.token, now + 6_000));
                            issued.push(known);
                        }
                    }
                    3 => {
                        table.node_lost(node, now);
                        current.retain(|_, (holder, _, _)| *holder != node);
                    }
                    4 if random(12) == 0 => {
                        start += 1;
                        table = LeaseTable::new(start);
                        current.clear();
                        for (step, owner) in &mut owners {
                            *settled_steps.entry(*step).or_default() += settled(owner);
                        }
                        owners.retain(|step, _| settled_steps.get(step).is_none_or(|n| *n == 0));
                        for (step, owner) in &mut owners {
                            *owner = add(&mut table, turn(step.0[0]), now).1;
                        }
                    }
                    _ if issued.is_empty() => {}
                    action => {
                        let pick = usize::try_from(random(issued.len() as u64)).unwrap();
                        let known = issued[pick];
                        let live = current.get(&known.step).is_some_and(|(node, token, _)| {
                            *node == known.node && *token == known.token
                        });
                        if action < 7 {
                            let held = table.heartbeat(known.node, known.step, known.token, now);
                            assert_eq!(held, live, "seed {seed}");
                            if live && let Some(lease) = current.get_mut(&known.step) {
                                lease.2 = now + 6_000;
                            }
                        } else {
                            let verdict = table.submit(
                                known.node,
                                known.step,
                                known.token,
                                content(0),
                                output(1),
                                now,
                            );
                            assert_eq!(verdict == Verdict::Accepted, live, "seed {seed}");
                            if live {
                                current.remove(&known.step);
                            }
                        }
                    }
                }
            }
            for (step, owner) in &mut owners {
                *settled_steps.entry(*step).or_default() += settled(owner);
            }
            assert!(
                settled_steps.values().all(|count| *count <= 1),
                "seed {seed}"
            );
        }
    }
}
