//! Prefix and adapter affinity inside one flow (spec `08`, section 3.4).

use crate::core::{
    arena::{AgentSlot, NONE},
    state::{OpenRoutes, RouteState},
};

/// Entries of a flow that are compared.
pub(crate) const LOOK: usize = 16;
/// An entry that was passed over this often is taken next (CP-32).
pub(crate) const MAX_BYPASS: u16 = 8;
/// Typical tokens of the shared levels 1 to 3.
const LEVEL_TOKENS: [u32; 3] = [900, 6_900, 7_300];

/// The last 64 prefixes sent to a backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Recent {
    pub(crate) prefixes: [u64; 64],
    pub(crate) next: u8,
}

impl Default for Recent {
    fn default() -> Self {
        Self {
            prefixes: [0; 64],
            next: 0,
        }
    }
}

impl Recent {
    /// Level 3 names the whole shared part, so levels 1 and 2 are kept only when they are new.
    pub(crate) fn push(&mut self, prefix: &[u64; 4]) {
        for level in prefix.iter().take(3) {
            if !self.prefixes.contains(level) {
                self.prefixes[usize::from(self.next)] = *level;
                self.next = (self.next + 1) % 64;
            }
        }
    }

    pub(crate) fn clear(&mut self) {
        *self = Self::default();
    }

    /// Shared tokens that are expected in the cache.
    fn shared(&self, prefix: &[u64; 4]) -> u32 {
        let longest = (0..3)
            .rev()
            .find(|level| self.prefixes.contains(&prefix[*level]));
        longest.map_or(0, |level| LEVEL_TOKENS[level])
    }
}

/// Expected cached tokens of an agent's next prompt.
#[must_use]
pub(crate) fn expected_cached(route: &RouteState, slot: &AgentSlot) -> u32 {
    let own = route.kv.resident(slot.kv_tokens, slot.kv_stamp);
    own.max(route.recent.shared(&slot.prefix))
}

/// The entry of the flow to serve next, among the routes in `open`. Ties go to the entry that
/// waits longest. Those in `taken` count as gone. `None` when no entry can run on an open route.
#[must_use]
pub(crate) fn choose(
    slots: &[AgentSlot],
    routes: &[RouteState],
    head: u32,
    open: OpenRoutes,
    limit_bypass: bool,
    taken: &[u32],
) -> Option<u32> {
    let mut best: Option<(u32, u32)> = None;
    let mut at = head;
    // The shared part is equal for all entries with the same prefix, so it is looked up once.
    let mut memo: [(u64, u32); 4] = [(0, 0); 4];
    let mut known = 0;
    for _ in 0..LOOK {
        let Some(slot) = slots.get(at as usize) else {
            break;
        };
        if open.allows(slot)
            && !taken.contains(&at)
            && let Some(route) = routes.get(usize::from(slot.backend))
        {
            if limit_bypass && slot.bypassed >= MAX_BYPASS {
                return Some(at);
            }
            let shared = match memo[..known].iter().find(|entry| entry.0 == slot.prefix[2]) {
                Some(entry) => entry.1,
                None => {
                    let shared = route.recent.shared(&slot.prefix);
                    if known < memo.len() {
                        memo[known] = (slot.prefix[2], shared);
                        known += 1;
                    }
                    shared
                }
            };
            let cached = shared.max(route.kv.resident(slot.kv_tokens, slot.kv_stamp));
            // Entries come in order of `ready_lsn`, so only a strictly better one wins.
            if best.is_none_or(|(tokens, _)| cached > tokens) {
                best = Some((cached, at));
            }
        }
        at = slot.queue_next;
        if at == NONE {
            break;
        }
    }
    best.map(|(_, slot)| slot)
}
