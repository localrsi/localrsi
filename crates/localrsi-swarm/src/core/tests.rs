//! Rules of the reducer, one at a time, on the production kernel without anything around it.

use std::path::Path;

use localrsi_types::{
    control::{CommandAck, CommandActor, CommandRefusal, ControlCommand},
    error::ErrorClass,
    id::{ContentHash, HypothesisId},
    swarm::{HypothesisStatus, StopReason},
    verify::Direction,
};

use super::{
    arena::SlotState,
    event::{
        Action, BackendChange, ClaimFacts, ControlEvent, Fault, Method, StopScope, TurnKey,
        TurnOutcome, TurnResult, Usage,
    },
    fsm, hash,
    state::{RunHeader, SwarmState, payload_digest, tests::header},
};
use crate::runtime::kernel::Kernel;

/// A disk that never waits and a world that only answers when it is told to.
struct Rig {
    kernel: Kernel,
    now: i64,
    /// Time from one event to the next.
    step: i64,
    /// Model calls without an answer, in the order of their dispatch.
    calls: Vec<TurnKey>,
    tools: Vec<TurnKey>,
}

impl Rig {
    fn new(header: RunHeader) -> Self {
        let kernel = Kernel::open(header, 0, None).unwrap();
        let mut rig = Self {
            kernel,
            now: 0,
            step: 10,
            calls: vec![],
            tools: vec![],
        };
        rig.settle();
        rig
    }

    fn state(&self) -> &SwarmState {
        &self.kernel.state
    }

    /// Until the kernel has nothing more to decide or to write.
    fn settle(&mut self) {
        loop {
            self.kernel.drive(self.now).unwrap();
            if self.kernel.take(self.now + 1_000).is_none() {
                return;
            }
            for action in self.kernel.committed() {
                match action {
                    Action::Send { key, .. } => self.calls.push(key),
                    Action::Query { key, .. }
                    | Action::Transform { key, .. }
                    | Action::Test { key, .. }
                    | Action::Check { key, .. } => {
                        self.tools.push(key);
                    }
                    _ => {}
                }
            }
        }
    }

    fn feed(&mut self, event: ControlEvent) {
        self.now += self.step;
        self.kernel.ingest(event, self.now, None).unwrap();
        self.settle();
    }

    fn end(&mut self, key: TurnKey, outcome: TurnOutcome) {
        self.calls.retain(|call| *call != key);
        if !matches!(outcome.result, TurnResult::Error { .. }) {
            self.feed(ControlEvent::TurnStarted { key });
        }
        self.feed(ControlEvent::TurnEnded {
            key,
            outcome: Box::new(outcome),
        });
    }

    fn answer(&mut self, key: TurnKey, result: TurnResult) {
        let usage = Usage {
            prompt: 100,
            cached: 0,
            completion: 20,
        };
        self.end(
            key,
            TurnOutcome {
                usage,
                spend: 0,
                output: ContentHash([8; 32]),
                output_bytes: 60,
                decode_ms: self.step as u32,
                result,
            },
        );
    }

    fn fail(&mut self, key: TurnKey, fault: Fault) {
        self.end(
            key,
            TurnOutcome::failed(ErrorClass::Transient, fault, Usage::default()),
        );
    }

    fn state_of(&self, key: TurnKey) -> SlotState {
        self.state().slots[key.slot as usize].state
    }

    fn lanes(&self) -> u32 {
        self.state().routes[0].lanes
    }
}

fn claim(byte: u8) -> TurnResult {
    TurnResult::Claim(ClaimFacts {
        hypothesis: HypothesisId([byte; 16]),
        claim_hash: ContentHash([byte; 32]),
        sketch: u64::from_le_bytes([byte.wrapping_mul(37); 8]),
        coarse: u32::from(byte),
        entity: 0,
        measure: 1,
        method: Method::of(&localrsi_types::verify::StatTest::WelchT),
        direction: Direction::Greater,
        complexity: 2,
        transform: false,
    })
}

#[test]
fn fr_035_oom_halves_lanes() {
    let mut rig = Rig::new(header(1, 64, 4, 8, 8));
    assert_eq!((rig.calls.len(), rig.lanes()), (8, 8));
    for expected in [4, 2, 1, 1] {
        let key = rig.calls[0];
        rig.fail(key, Fault::OutOfMemory);
        assert_eq!(rig.lanes(), expected);
        assert_eq!(
            rig.state_of(key),
            SlotState::Backoff,
            "the agent is not at fault"
        );
    }
    assert!(
        rig.state().routes[0].breaker.admits(),
        "and the server is not broken"
    );
    // Calls in flight go on. Nothing new starts while they hold more than the one lane.
    assert_eq!(rig.calls.len(), 4);
    let key = rig.calls[0];
    rig.answer(
        key,
        TurnResult::Invalid {
            security: false,
            cause: None,
        },
    );
    assert_eq!(rig.calls.len(), 3);
}

#[test]
fn fr_037_inflight_keeps_adapter() {
    let mut rig = Rig::new(header(1, 32, 2, 8, 4));
    let (old, new) = (rig.calls.clone(), ContentHash([77; 32]));
    let version = |rig: &Rig, key: TurnKey| rig.state().slots[key.slot as usize].adapter_version;
    rig.feed(ControlEvent::Backend {
        route: 0,
        change: BackendChange::AdapterReady {
            version: 5,
            adapter: new,
        },
    });
    let mut switched = false;
    for _ in 0..400 {
        // The four calls from before stay open to the end.
        let Some(key) = rig
            .calls
            .iter()
            .copied()
            .find(|key| !old[1..].contains(key))
        else {
            break;
        };
        assert!(old[1..].iter().all(|key| version(&rig, *key) == 0));
        let current = rig.state().routes[0].adapter_version;
        assert!(version(&rig, key) <= current);
        switched |= version(&rig, key) == 5;
        rig.answer(key, TurnResult::Answer);
        rig.now += 20_000;
        rig.settle();
    }
    // Whoever was not in flight follows once an epoch has closed.
    assert_eq!(
        rig.state().routes[0].adapter_version == 5,
        rig.state().epoch > 1
    );
    assert!(switched, "a new call uses the new adapter");
    let state = rig.state();
    assert_eq!(
        (state.adapter_of(0, 5), state.adapter_of(0, 0)),
        (Some(new), None),
        "both stay known while one is in use"
    );
}

#[test]
fn fr_045_limits_end_agent() {
    let mut header = header(1, 8, 2, 4, 1);
    header.limits.max_steps = 3;
    header.policy.pruning = false;
    let mut rig = Rig::new(header);
    let mut turns = std::collections::BTreeMap::new();
    while let Some(key) = rig.calls.first().copied() {
        *turns
            .entry(rig.state().slots[key.slot as usize].agent_id)
            .or_insert(0) += 1;
        let query = turns.values().sum::<u32>() % 2 == 0;
        rig.answer(
            key,
            if query {
                TurnResult::Query
            } else {
                TurnResult::Invalid {
                    security: false,
                    cause: None,
                }
            },
        );
        if let Some(key) = rig.tools.pop() {
            let outcome = super::event::ToolOutcome {
                message: ContentHash([6; 32]),
                message_bytes: 40,
                elapsed_ms: 3,
                memo: false,
                deadline: false,
                result: super::event::ToolResult::Queried {
                    sealed: ContentHash([5; 32]),
                    implicit: 0,
                    dead_join: None,
                    receipt: ContentHash([4; 32]),
                },
            };
            rig.feed(ControlEvent::ToolEnded {
                key,
                outcome: Box::new(outcome),
            });
        }
        rig.now += 40_000;
        rig.settle();
    }
    assert_eq!(turns.len(), 8);
    assert!(turns.values().all(|turns| *turns <= 3), "{turns:?}");
    assert!(turns.values().any(|turns| *turns == 3), "{turns:?}");
    assert_eq!((rig.state().live(), rig.state().in_flight()), (0, 0));
}

#[test]
fn cp_67_pruning_keeps_m() {
    let mut rig = Rig::new(header(1, 64, 4, 8, 8));
    let keys = rig.calls.clone();
    for (at, key) in keys.iter().take(4).enumerate() {
        rig.answer(*key, claim(at as u8 + 1));
    }
    assert_eq!(
        (rig.state().counters.m_run, rig.tools.len()),
        (4, 4),
        "counted before anything is measured"
    );
    for key in &keys[..4] {
        let scope = StopScope::Agent {
            slot: key.slot,
            generation: key.generation,
        };
        rig.feed(ControlEvent::Stop {
            scope,
            reason: StopReason::RungPruned,
        });
    }
    // The query of a stopped agent still has to report that it ended.
    for key in std::mem::take(&mut rig.tools) {
        let ended = crate::runtime::tool::failure(
            key,
            &crate::runtime::engine::Failed::new(ErrorClass::Cancelled, Default::default()),
            1,
        );
        rig.feed(ended);
    }
    let state = rig.state();
    assert_eq!(state.counters.m_run, 4);
    assert_eq!(state.hyps.rows.len(), 4);
    // Open until the Freeze, which closes them without a result (CP-39).
    assert!(
        state
            .hyps
            .rows
            .iter()
            .all(|row| row.status == HypothesisStatus::Registered)
    );
    // The same hypothesis from someone else is not a new one.
    let other = rig.calls[0];
    rig.answer(other, claim(2));
    assert_eq!(rig.state().counters.m_run, 4);
}

/// The result of a lease that was given to somebody else names a turn that is over.
#[test]
fn cp_140_fenced_result_ignored() {
    let mut rig = Rig::new(header(1, 32, 2, 8, 4));
    let key = rig.calls[0];
    rig.fail(key, Fault::Connect);
    // Whatever waits for its time stays asleep, so only the result can change something.
    rig.step = 0;
    let before = |rig: &Rig| {
        let (state, slot) = (rig.state(), &rig.state().slots[key.slot as usize]);
        let slot = (
            slot.state,
            slot.generation,
            slot.turn,
            slot.step_id,
            slot.retries,
            slot.wasted_tokens,
            slot.transcript_len,
        );
        (
            hash::search_hash(state),
            state.counters.turns,
            state.in_flight(),
            slot,
            state.budget,
        )
    };
    let (known, calls) = (before(&rig), rig.calls.clone());
    rig.answer(key, claim(9));
    assert!(
        before(&rig) == known && rig.calls == calls && rig.tools.is_empty(),
        "{:?}\n{known:?}",
        before(&rig)
    );
    assert_eq!(
        (rig.state().counters.m_run, rig.state().counters.stale),
        (0, 2)
    );
    // The same for a slot that has a new tenant.
    let old = TurnKey {
        generation: key.generation.wrapping_sub(1),
        ..rig.calls[0]
    };
    rig.answer(old, claim(9));
    assert!(before(&rig) == known);
    assert_eq!(
        (rig.state().counters.m_run, rig.state().counters.stale),
        (0, 4)
    );
}

fn read(key: TurnKey) -> ControlEvent {
    ControlEvent::CallEnded {
        key,
        usage: Usage {
            prompt: 100,
            cached: 0,
            completion: 20,
        },
        decode_ms: 5,
    }
}

/// NFR-011: a lane goes to the next agent when its call has ended, not when the answer has been read.
#[test]
fn nfr_011_a_lane_is_free_while_the_answer_is_read() {
    let mut header = header(1, 64, 4, 8, 2);
    header.routes[0].lane_cache = false;
    let mut rig = Rig::new(header);
    assert_eq!((rig.calls.len(), rig.state().in_flight()), (2, 2));
    let key = rig.calls[0];
    rig.feed(ControlEvent::TurnStarted { key });
    let learned = |rig: &Rig| rig.state().slots[key.slot as usize].kv_tokens;
    let before = learned(&rig);
    rig.feed(read(key));
    assert_eq!(rig.calls.len(), 3, "the lane has its next call");
    assert_eq!(rig.state_of(key), SlotState::Generating, "its turn goes on");
    assert_ne!(learned(&rig), before);
    // It has no second lane to give back, and what it cost is counted once.
    let after = (learned(&rig), rig.state().counters.stale);
    rig.feed(read(key));
    assert_eq!(rig.calls.len(), 3);
    assert_eq!(rig.state().counters.stale, after.1 + 1);
    let spent = rig.state().budget.tokens_settled;
    rig.calls.retain(|call| *call != key);
    rig.feed(ControlEvent::TurnEnded {
        key,
        outcome: Box::new(TurnOutcome {
            usage: Usage {
                prompt: 100,
                cached: 0,
                completion: 20,
            },
            spend: 0,
            output: ContentHash([8; 32]),
            output_bytes: 60,
            decode_ms: 5,
            result: claim(1),
        }),
    });
    assert_eq!((rig.calls.len(), rig.tools.len()), (2, 1));
    assert_eq!(rig.state().budget.tokens_settled, spent + 120);
    assert_eq!(rig.state().counters.m_run, 1);
    // Late, for a turn that is over.
    rig.feed(read(key));
    assert_eq!(rig.calls.len(), 2);
    assert_eq!(rig.state().counters.stale, after.1 + 2);
}

/// Where the cache is in the lane, the lane may wait for its agent, and the answer decides that.
#[test]
fn a_lane_with_a_cache_waits_for_the_answer() {
    let mut rig = Rig::new(header(1, 64, 4, 8, 2));
    assert!(rig.state().header.routes[0].lane_cache);
    let key = rig.calls[0];
    rig.feed(ControlEvent::TurnStarted { key });
    rig.feed(read(key));
    assert_eq!((rig.calls.len(), rig.state().counters.stale), (2, 1));
}

#[test]
fn cp_161_command_idempotent() {
    let mut rig = Rig::new(header(1, 32, 2, 8, 4));
    let boost = |id, factor_milli| ControlEvent::Operator {
        id,
        actor: CommandActor::Tui,
        command: Box::new(ControlCommand::BoostIsland {
            island: 1,
            factor_milli,
            epochs: 4,
        }),
    };
    rig.feed(boost(7, 2_000));
    let first = (
        rig.state().commands.clone(),
        rig.state().islands[1].boost_milli,
    );
    assert_eq!(first.1, 2_000);
    // Sent again after a lost answer, even with other contents.
    rig.feed(boost(7, 4_000));
    assert_eq!(
        (
            rig.state().commands.clone(),
            rig.state().islands[1].boost_milli
        ),
        first
    );
    rig.feed(boost(8, 4_000));
    assert_eq!(
        (
            rig.state().commands.len(),
            rig.state().islands[1].boost_milli
        ),
        (2, 4_000)
    );
}

/// `10b`: IDs are per sender, and the ring is only a cache, so what falls out of it is not known
/// to the reducer. The coordinator asks the store before it logs a command.
#[test]
fn astra_10b_the_ring_of_answers_is_a_cache() {
    let mut rig = Rig::new(header(1, 32, 2, 8, 4));
    let command = |id, actor| ControlEvent::Operator {
        id,
        actor,
        command: Box::new(ControlCommand::DumpDiagnostics),
    };
    rig.feed(command(1, CommandActor::Tui));
    rig.feed(command(1, CommandActor::Signal));
    assert_eq!(rig.state().commands.len(), 2);
    for id in 2..200 {
        rig.feed(command(id, CommandActor::Tui));
    }
    assert_eq!(rig.state().commands.len(), super::state::COMMANDS);
    assert!(rig.state().answered(CommandActor::Tui, 1).is_none());
    let known = *rig.state().answered(CommandActor::Tui, 199).unwrap();
    assert_eq!(
        known.repeat(payload_digest(&ControlCommand::DumpDiagnostics)),
        known.ack
    );
    assert_eq!(
        known.repeat(payload_digest(&ControlCommand::Pause)),
        CommandAck::Refused {
            reason: CommandRefusal::Conflict
        }
    );
}

#[test]
fn every_command_has_a_digest_of_its_own() {
    let mute = |epochs| ControlCommand::MuteIsland { island: 1, epochs };
    let boost = |island, factor_milli, epochs| ControlCommand::BoostIsland {
        island,
        factor_milli,
        epochs,
    };
    let all = [
        ControlCommand::Pause,
        ControlCommand::Resume,
        ControlCommand::TriggerEarlyFreeze,
        ControlCommand::DrainGracefully,
        ControlCommand::DumpDiagnostics,
        ControlCommand::SetLlmConcurrency { lanes: 1 },
        ControlCommand::SetLlmConcurrency { lanes: u32::MAX },
        mute(None),
        mute(Some(u32::MAX)),
        mute(Some(1)),
        boost(1, 2, 3),
        boost(3, 2, 1),
    ];
    let digests: std::collections::BTreeSet<_> = all
        .iter()
        .map(|command| payload_digest(command).0)
        .collect();
    assert_eq!(digests.len(), all.len());
}

/// `10b`: with the larger of the two waits, everyone that one limit refused came back together,
/// 30 s later, and was refused again.
#[test]
fn astra_10b_jitter_comes_on_top_of_the_servers_wait() {
    const ASKED: u32 = 30_000;
    let mut rig = Rig::new(header(1, 64, 4, 8, 8));
    let mut waits = std::collections::BTreeSet::new();
    for key in rig.calls.clone() {
        let mut outcome =
            TurnOutcome::failed(ErrorClass::Transient, Fault::RateLimited, Usage::default());
        let TurnResult::Error { retry_after_ms, .. } = &mut outcome.result else {
            unreachable!()
        };
        *retry_after_ms = ASKED;
        rig.end(key, outcome);
        assert_eq!(rig.state_of(key), SlotState::Backoff);
        waits.insert(rig.state().slots[key.slot as usize].tool_started_ms - rig.now);
    }
    // The first try waits up to 2 s more than the server asked for.
    let (least, most) = (*waits.first().unwrap(), *waits.last().unwrap());
    assert!(
        least > i64::from(ASKED) && most <= i64::from(ASKED) + 2_000,
        "{waits:?}"
    );
    assert!(waits.len() >= 7 && most - least > 500, "{waits:?}");
}

/// `10b`: when the table of counted queries was full, the groups of a new query were shown and
/// not counted, so every table agreed with a wrong `M`.
#[test]
fn astra_10b_what_cannot_be_counted_is_not_shown() {
    use super::{event::ToolOutcome, event::ToolResult, hyps::MAX_SEALED};
    let hash = |n: usize| ContentHash::of_parts("test", &[&n.to_le_bytes()]);
    let mut rig = Rig::new(header(1, 32, 2, 8, 4));
    for n in 0..MAX_SEALED {
        let _ = rig.kernel.state.hyps.count_sealed(hash(n));
    }
    let mut explore = |sealed: usize| {
        let key = rig.calls[0];
        rig.answer(key, TurnResult::Query);
        let tool = rig.tools.pop().unwrap();
        let before = rig.state().slots[key.slot as usize].generation;
        rig.feed(ControlEvent::ToolEnded {
            key: tool,
            outcome: Box::new(ToolOutcome {
                message: ContentHash([6; 32]),
                message_bytes: 40,
                elapsed_ms: 3,
                memo: false,
                deadline: false,
                result: ToolResult::Queried {
                    sealed: hash(sealed),
                    implicit: 5,
                    dead_join: None,
                    receipt: ContentHash([4; 32]),
                },
            }),
        });
        let slot = &rig.state().slots[key.slot as usize];
        let goes_on = slot.generation == before && !super::fsm::is_terminal(slot.state);
        let counters = &rig.state().counters;
        (goes_on, counters.m_run, counters.uncountable)
    };
    assert_eq!(explore(3), (true, 0, 0), "known, so it is shown again");
    assert_eq!(
        explore(MAX_SEALED),
        (false, 0, 1),
        "new, and nobody sees it"
    );
}

/// Section 12.6: these modules have no I/O, no clock, no lock and no float, so equal logs give
/// equal states on every machine. Iteration over a `HashMap` would be a clock of its own.
#[test]
fn pure_core() {
    const FORBIDDEN: [&str; 13] = [
        "tokio",
        "sqlx",
        "std::fs",
        "std::io",
        "std::net",
        "std::thread",
        "std::env",
        "SystemTime",
        "Instant::",
        "Mutex",
        "RwLock",
        "HashMap",
        "HashSet",
    ];
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut seen = 0;
    let files = ["core", "search", "scheduler"]
        .into_iter()
        .flat_map(|dir| std::fs::read_dir(source.join(dir)).unwrap());
    let files = files.map(|file| file.unwrap().path());
    let pure = ["kernel.rs", "breaker.rs", "budget.rs", "memory.rs"]
        .map(|name| source.join("runtime").join(name));
    for path in files
        .chain(pure)
        .filter(|path| !path.ends_with("core/tests.rs"))
    {
        let text = std::fs::read_to_string(&path).unwrap();
        seen += 1;
        // The unit tests at the end of a file may do what they like.
        let text = text
            .split("#[cfg(test)]\nmod tests")
            .next()
            .unwrap()
            .split("#[cfg(test)]\npub(crate) mod tests")
            .next()
            .unwrap();
        for (number, line) in text.lines().enumerate() {
            let code = line.split("//").next().unwrap();
            let words: Vec<&str> = code
                .split(|char: char| !char.is_alphanumeric() && char != '_')
                .collect();
            let float = words.contains(&"f64") || words.contains(&"f32");
            let found = FORBIDDEN
                .iter()
                .find(|name| code.contains(**name))
                .copied()
                .or(float.then_some("a float"));
            let allowed = path.ends_with("core/event.rs") && found == Some("a float");
            assert!(
                found.is_none() || allowed,
                "{}:{} uses {found:?}: {line}",
                path.display(),
                number + 1
            );
        }
    }
    assert!(seen > 25, "{seen}");
}

#[test]
fn every_end_is_terminal() {
    let mut rig = Rig::new(header(3, 24, 2, 6, 4));
    rig.feed(ControlEvent::Stop {
        scope: StopScope::Run,
        reason: StopReason::Shutdown,
    });
    for key in rig.calls.clone() {
        rig.answer(key, TurnResult::Cancelled);
    }
    let state = rig.state();
    assert!(
        state
            .slots
            .iter()
            .filter(|slot| !slot.is_vacant())
            .all(|slot| fsm::is_terminal(slot.state))
    );
    assert_eq!(state.live(), 0);
}
