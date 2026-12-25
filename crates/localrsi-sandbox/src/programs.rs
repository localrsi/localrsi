//! What a run remembers about its programs, in bounded memory (`11b`, P2-L2).

use std::collections::HashMap;

use async_trait::async_trait;
use localrsi_types::{error::StoreError, id::ContentHash};

pub(crate) const CRASHES_UNTIL_BLOCKED: u32 = 2;
/// Programs that are remembered although they may be forgotten. About half a megabyte.
const MAX_OPEN: usize = 4_096;
/// Forgotten at once, so that the search for them is paid for once in so many programs.
const BATCH: usize = MAX_OPEN / 8;

/// Where a run keeps how often each of its programs has crashed (FR-032). A process that resumes the
/// run asks for it, so that no program gets a second first crash (`11f`, P2-L2).
#[async_trait]
pub trait CrashLog: Send + Sync {
    /// How often `code` has crashed in this run.
    async fn crashes(&self, code: ContentHash) -> Result<u32, StoreError>;

    /// Adds a crash. Returns how many there are with it, once they survive the process.
    async fn crashed(&self, code: ContentHash) -> Result<u32, StoreError>;
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Program {
    pub(crate) crashes: u32,
    /// The log of the run has these crashes.
    pub(crate) logged: bool,
    /// SBX-15. `None` before two runs were compared.
    pub(crate) deterministic: Option<bool>,
}

impl Program {
    pub(crate) const fn is_blocked(self) -> bool {
        self.crashes >= CRASHES_UNTIL_BLOCKED
    }

    /// Nobody else knows its crashes.
    const fn must_stay(self) -> bool {
        self.crashes > 0 && !self.logged
    }
}

/// The programs that were used last, and every crash that no log has (FR-032).
///
/// A program that is forgotten is compared with itself once more when it comes back, and the log is
/// asked for its crashes. Without a log, one that has crashed is never forgotten: its next crash has
/// to block it, however many others crashed in between (`11f`, P2-L2). Each has cost a worker
/// process, which bounds how many there can be.
#[derive(Debug, Default)]
pub(crate) struct Programs {
    known: HashMap<ContentHash, (Program, u64)>,
    pinned: usize,
    /// Counts uses. The larger, the later.
    clock: u64,
}

impl Programs {
    /// `None` if it was never seen or is forgotten.
    pub(crate) fn get(&mut self, code: ContentHash) -> Option<Program> {
        self.clock += 1;
        let (program, used) = self.known.get_mut(&code)?;
        *used = self.clock;
        Some(*program)
    }

    pub(crate) fn change(
        &mut self,
        code: ContentHash,
        change: impl FnOnce(&mut Program),
    ) -> Program {
        self.clock += 1;
        let (program, used) = self.known.entry(code).or_default();
        let before = program.must_stay();
        change(program);
        *used = self.clock;
        let program = *program;
        self.pinned += usize::from(program.must_stay());
        self.pinned -= usize::from(before);
        if self.known.len() - self.pinned > MAX_OPEN {
            self.forget();
        }
        program
    }

    fn forget(&mut self) {
        let open = self.known.iter().filter(|(_, (p, _))| !p.must_stay());
        let mut open: Vec<_> = open.map(|(code, (_, used))| (*used, *code)).collect();
        if open.len() > BATCH {
            // Uses are counted, so no two are equal, and the hash decides nothing.
            open.select_nth_unstable_by_key(BATCH, |(used, _)| *used);
            open.truncate(BATCH);
        }
        for (_, code) in open {
            self.known.remove(&code);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn code(n: usize) -> ContentHash {
        ContentHash::of_parts("test", &[&n.to_le_bytes()])
    }

    #[test]
    fn p2_l2_programs_are_bounded_and_blocked_ones_stay() {
        let mut programs = Programs::default();
        let crash = |p: &mut Program| p.crashes += 1;
        for n in 0..10 {
            programs.change(code(n), crash);
            assert!(programs.change(code(n), crash).is_blocked());
        }
        programs.change(code(10), crash);
        let favourite = code(11);
        programs.change(favourite, |p| p.deterministic = Some(true));
        for n in 100..100 + 5 * MAX_OPEN {
            programs.change(code(n), |p| p.deterministic = Some(true));
            let favourite = programs.get(favourite).unwrap();
            assert_eq!(favourite.deterministic, Some(true), "in use");
            assert!(programs.known.len() <= MAX_OPEN + 11);
        }
        assert!(programs.known.len() > MAX_OPEN - BATCH);
        assert_eq!(programs.pinned, 11);
        assert!((0..10).all(|n| programs.get(code(n)).unwrap().is_blocked()));
        // Its first crash was long ago. The second one blocks it.
        assert!(programs.change(code(10), crash).is_blocked());
        assert_eq!(programs.get(code(100)), None, "forgotten");
        let last = programs.get(code(99 + 5 * MAX_OPEN)).unwrap();
        assert_eq!(last.deterministic, Some(true));
    }

    /// `11f`, P2-L2: with a log the memory is bounded whatever crashes, because nothing is lost
    /// when a program is forgotten.
    #[test]
    fn p2_l2_logged_crashes_may_be_forgotten() {
        let mut programs = Programs::default();
        for n in 0..3 * MAX_OPEN {
            programs.change(code(n), |p| (p.crashes, p.logged) = (1, true));
            assert!(programs.known.len() <= MAX_OPEN);
        }
        assert_eq!((programs.pinned, programs.get(code(0))), (0, None));
        // One that the log could not take stays.
        programs.change(code(0), |p| p.crashes = 1);
        for n in MAX_OPEN..3 * MAX_OPEN {
            programs.change(code(n), |p| (p.crashes, p.logged) = (1, true));
        }
        assert_eq!(programs.get(code(0)).unwrap().crashes, 1);
    }

    /// `11f`, P2-L2: more first crashes than there is place for programs without one. Every
    /// second crash still blocks.
    #[test]
    fn p2_l2_no_first_crash_is_forgotten() {
        let mut programs = Programs::default();
        let crash = |p: &mut Program| p.crashes += 1;
        let many = MAX_OPEN + 1;
        for n in 0..many {
            assert!(!programs.change(code(n), crash).is_blocked());
        }
        // Programs that work push none of them out either.
        for n in many..3 * many {
            programs.change(code(n), |p| p.deterministic = Some(true));
        }
        assert_eq!(programs.pinned, many);
        assert!(programs.known.len() <= many + MAX_OPEN);
        for n in 0..many {
            assert!(programs.change(code(n), crash).is_blocked(), "{n}");
        }
        assert_eq!(programs.pinned, many);
    }
}
