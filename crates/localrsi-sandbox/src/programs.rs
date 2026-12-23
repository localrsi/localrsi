//! What a run remembers about its programs, in bounded memory (`11b`, P2-L2).

use std::collections::HashMap;

use localrsi_types::id::ContentHash;

pub(crate) const CRASHES_UNTIL_BLOCKED: u8 = 2;
/// Programs that are remembered without being blocked. About half a megabyte.
const MAX_OPEN: usize = 4_096;
/// Forgotten at once, so that the search for them is paid for once in so many programs.
const BATCH: usize = MAX_OPEN / 8;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Program {
    pub(crate) crashes: u8,
    /// SBX-15. `None` before two runs were compared.
    pub(crate) deterministic: Option<bool>,
}

impl Program {
    pub(crate) const fn is_blocked(self) -> bool {
        self.crashes >= CRASHES_UNTIL_BLOCKED
    }
}

/// The programs that were used last, and every blocked one (FR-032).
///
/// A program that is forgotten is compared with itself once more when it comes back. One that has
/// crashed goes after all that have not, because its next crash has to block it. A blocked one
/// has cost two workers, which bounds how many there can be.
#[derive(Debug, Default)]
pub(crate) struct Programs {
    known: HashMap<ContentHash, (Program, u64)>,
    blocked: usize,
    /// Counts uses. The larger, the later.
    clock: u64,
}

impl Programs {
    pub(crate) fn get(&mut self, code: ContentHash) -> Program {
        self.clock += 1;
        let Some((program, used)) = self.known.get_mut(&code) else {
            return Program::default();
        };
        *used = self.clock;
        *program
    }

    pub(crate) fn change(
        &mut self,
        code: ContentHash,
        change: impl FnOnce(&mut Program),
    ) -> Program {
        self.clock += 1;
        let (program, used) = self.known.entry(code).or_default();
        let before = program.is_blocked();
        change(program);
        *used = self.clock;
        let program = *program;
        self.blocked += usize::from(program.is_blocked());
        self.blocked -= usize::from(before);
        if self.known.len() - self.blocked > MAX_OPEN {
            self.forget();
        }
        program
    }

    fn forget(&mut self) {
        let open = self.known.iter().filter(|(_, (p, _))| !p.is_blocked());
        let mut open: Vec<_> = open
            .map(|(code, (p, used))| (p.crashes, *used, *code))
            .collect();
        if open.len() > BATCH {
            // Uses are counted, so no two are equal, and the hash decides nothing.
            open.select_nth_unstable_by_key(BATCH, |(crashes, used, _)| (*crashes, *used));
            open.truncate(BATCH);
        }
        for (_, _, code) in open {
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
            assert_eq!(programs.get(favourite).deterministic, Some(true), "in use");
            assert!(programs.known.len() <= MAX_OPEN + 10);
        }
        assert!(programs.known.len() > MAX_OPEN - BATCH);
        assert_eq!(programs.blocked, 10);
        assert!((0..10).all(|n| programs.get(code(n)).is_blocked()));
        // Its first crash was long ago. The second one blocks it.
        assert!(programs.change(code(10), crash).is_blocked());
        assert_eq!(programs.get(code(100)), Program::default(), "forgotten");
        assert_eq!(
            programs.get(code(99 + 5 * MAX_OPEN)).deterministic,
            Some(true)
        );
    }
}
