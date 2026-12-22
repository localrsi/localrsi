//! Prefix hashes (`08`, CP-30) and the slot table for `llama-server`.

use std::sync::{Arc, Mutex, PoisonError};

use localrsi_types::{
    id::{AgentId, ContentHash},
    inference::{ChatMessage, ChatRole},
};

/// Hash of a prompt up to and including `level`: the first 8 bytes of
/// `of_parts("localrsi.prefix.v1", [previous, level])`. The first level has an empty `previous`.
#[must_use]
pub fn prompt_prefix_hash(previous: Option<u64>, level: &[u8]) -> u64 {
    let previous = previous.map(u64::to_le_bytes);
    let previous = previous.as_ref().map_or(&[][..], |bytes| bytes);
    let hash = ContentHash::of_parts("localrsi.prefix.v1", &[previous, level]).0;
    let mut first = [0; 8];
    first.copy_from_slice(&hash[..8]);
    u64::from_le_bytes(first)
}

/// Stands in for [`PlacementHint::prefix`](localrsi_types::inference::PlacementHint) when a
/// request has none: levels are messages 1, 2, 3 and the rest. The first one includes model and
/// adapter, so two adapters never share a prefix.
pub(crate) fn prefix_of(
    model: &str,
    adapter: Option<ContentHash>,
    messages: &[ChatMessage],
) -> [u64; 4] {
    let mut level = Vec::new();
    let add = |level: &mut Vec<u8>, part: &[u8]| {
        level.extend_from_slice(&(part.len() as u64).to_le_bytes());
        level.extend_from_slice(part);
    };
    add(&mut level, model.as_bytes());
    add(&mut level, adapter.as_ref().map_or(&[], |hash| &hash.0));
    let mut previous = None;
    let mut rest = messages;
    std::array::from_fn(|at| {
        let take = if at == 3 {
            rest.len()
        } else {
            rest.len().min(1)
        };
        let (now, later) = rest.split_at(take);
        rest = later;
        for message in now {
            add(&mut level, role_name(message.role).as_bytes());
            add(&mut level, message.content.get().as_bytes());
        }
        let hash = prompt_prefix_hash(previous, &level);
        level.clear();
        previous = Some(hash);
        hash
    })
}

pub(crate) const fn role_name(role: ChatRole) -> &'static str {
    match role {
        ChatRole::System => "system",
        ChatRole::User => "user",
        ChatRole::Assistant => "assistant",
        ChatRole::Tool => "tool",
    }
}

#[derive(Default, Clone)]
struct Slot {
    busy: bool,
    agent: Option<AgentId>,
    prefix: [u64; 4],
    last_used: u64,
}

#[derive(Default)]
struct Table {
    slots: Vec<Slot>,
    clock: u64,
}

/// Which server slot holds whose KV cache. `llama-server` queues a request for a busy `id_slot`,
/// so only free slots are named.
#[derive(Default)]
pub(crate) struct SlotTable(Mutex<Table>);

pub(crate) struct SlotLease {
    table: Arc<SlotTable>,
    pub id: u32,
}

impl SlotTable {
    pub fn new(slots: u32) -> Arc<Self> {
        Arc::new(Self(Mutex::new(Table {
            slots: vec![Slot::default(); slots as usize],
            clock: 0,
        })))
    }

    fn with<T>(&self, f: impl FnOnce(&mut Table) -> T) -> T {
        f(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner))
    }

    /// The free slot with the longest shared prefix. The agent's own slot wins a tie, then the
    /// one unused for longest.
    pub fn take(self: &Arc<Self>, agent: Option<AgentId>, prefix: [u64; 4]) -> Option<SlotLease> {
        self.with(|table| {
            table.clock += 1;
            let score = |slot: &Slot| {
                let shared = slot
                    .prefix
                    .iter()
                    .zip(&prefix)
                    .take_while(|(a, b)| a == b)
                    .count();
                let own = shared > 0 && agent.is_some() && slot.agent == agent;
                (own, shared, std::cmp::Reverse(slot.last_used))
            };
            let (id, slot) = table
                .slots
                .iter_mut()
                .enumerate()
                .filter(|(_, slot)| !slot.busy)
                .max_by_key(|(id, slot)| (score(slot), std::cmp::Reverse(*id)))?;
            *slot = Slot {
                busy: true,
                agent,
                prefix,
                last_used: table.clock,
            };
            Some(id as u32)
        })
        .map(|id| SlotLease {
            table: self.clone(),
            id,
        })
    }

    /// After a crash or an out-of-memory response nothing is cached.
    pub fn forget(&self) {
        self.with(|table| {
            for slot in &mut table.slots {
                slot.agent = None;
                slot.prefix = [0; 4];
            }
        });
    }
}

impl Drop for SlotLease {
    fn drop(&mut self) {
        self.table.with(|table| {
            if let Some(slot) = table.slots.get_mut(self.id as usize) {
                slot.busy = false;
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use localrsi_types::redact::Redacted;

    use super::*;

    fn message(role: ChatRole, text: &'static str) -> ChatMessage {
        ChatMessage {
            role,
            content: Redacted::literal(text),
            tool_call_id: None,
        }
    }

    #[test]
    fn cp_30_prefixes_are_cumulative_and_separate_adapters() {
        let system = message(ChatRole::System, "rules");
        let turns = [
            system.clone(),
            message(ChatRole::User, "schema"),
            message(ChatRole::User, "role"),
            message(ChatRole::Assistant, "a"),
            message(ChatRole::User, "b"),
        ];
        let long = prefix_of("m", None, &turns);
        assert_eq!(long, prefix_of("m", None, &turns));
        let short = prefix_of("m", None, &turns[..4]);
        assert_eq!(long[..3], short[..3]);
        assert_ne!(long[3], short[3]);
        let other = prefix_of("m", Some(ContentHash([1; 32])), &turns);
        assert!(long.iter().zip(&other).all(|(a, b)| a != b));
        assert_eq!(
            prompt_prefix_hash(None, b"x"),
            prompt_prefix_hash(None, b"x")
        );
        assert_ne!(
            prompt_prefix_hash(None, b"x"),
            prompt_prefix_hash(Some(0), b"x")
        );
    }

    #[test]
    fn an_agent_returns_to_its_slot_and_never_waits_for_it() {
        let table = SlotTable::new(2);
        let (a, b) = (AgentId([1; 16]), AgentId([2; 16]));
        let first = table.take(Some(a), [1, 2, 3, 4]).unwrap();
        let second = table.take(Some(b), [1, 2, 3, 9]).unwrap();
        assert_ne!(first.id, second.id);
        assert!(table.take(Some(a), [1, 2, 3, 4]).is_none(), "all busy");
        let (slot_a, slot_b) = (first.id, second.id);
        drop((first, second));
        assert_eq!(table.take(Some(b), [1, 2, 3, 10]).unwrap().id, slot_b);
        let held = table.take(Some(a), [1, 2, 3, 5]).unwrap();
        assert_eq!(held.id, slot_a);
        assert_eq!(table.take(Some(a), [1, 2, 3, 6]).unwrap().id, slot_b);
        drop(held);
        table.forget();
        // Nothing is known, so the slot that was used least recently is taken.
        assert_eq!(table.take(Some(b), [1, 2, 3, 10]).unwrap().id, slot_a);
    }
}
