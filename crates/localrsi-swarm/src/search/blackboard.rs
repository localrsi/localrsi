//! Shared facts (spec `08`, section 4.4). A card is made by code from a verifier or query
//! receipt. No agent can write one, and nothing from the Vault can become one.

use localrsi_types::{
    id::{ContentHash, HypothesisId},
    time::UnixMillis,
    verify::{CheckId, Direction},
};
use serde::{Deserialize, Serialize};

use super::island::{Focus, SearchSpace};
use crate::core::event::ReducerError;

pub(crate) const MAX_CARDS: usize = 256;
/// An island keeps at least this many.
const PROTECTED: usize = 8;
const EXPIRY: u32 = 40;
/// CP-52, over the whole life of an agent.
pub(crate) const CARDS_PER_AGENT: usize = 12;
pub(crate) const FIRST_CARDS: usize = 6;
/// About 600 tokens at 2.5 bytes each (CP-53).
pub(crate) const BYTES_PER_AGENT: usize = 1_500;
const VERIFIED_PER_AGENT: usize = 2;

/// Lent only by `SwarmState` and by `Engines`, and only before the freeze (section 4.4, barriers
/// 1 and 2). The freeze consumes both, so no value of this type exists while the Vault is open.
#[derive(Clone, Copy)]
pub(crate) struct DiscoveryWitness<'a>(std::marker::PhantomData<&'a ()>);

impl<'a> DiscoveryWitness<'a> {
    pub(crate) const fn lent_by(_: &'a crate::core::state::SwarmState) -> Self {
        Self(std::marker::PhantomData)
    }

    pub(crate) const fn lent_by_search(_: &'a crate::runtime::engine::Engines) -> Self {
        Self(std::marker::PhantomData)
    }
}

/// Which rows a receipt was computed from. There is no variant for the Vault or the inner
/// holdout (barrier 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum CardPartition {
    #[default]
    Discovery,
    Fit,
}

impl CardPartition {
    /// `None` for every partition that must stay closed.
    pub(crate) const fn of(partition: localrsi_types::data::Partition) -> Option<Self> {
        use localrsi_types::data::Partition;
        match partition {
            Partition::Discovery => Some(Self::Discovery),
            Partition::Fit { .. } => Some(Self::Fit),
            Partition::InnerHoldout { .. } | Partition::SealedVault | Partition::Unfiltered => None,
        }
    }
}

/// Numbers and interned identifiers of the visible schema only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "fact", rename_all = "snake_case")]
pub(crate) enum CardFact {
    EtlOutage {
        table: u16,
        check: CheckId,
        window: Option<(UnixMillis, UnixMillis)>,
        /// Rows against normal, in thousandths.
        ratio_milli: Option<u32>,
    },
    LeakyColumn {
        table: u16,
        column: u16,
        check: CheckId,
    },
    Confounder {
        table: u16,
        measure: u16,
        stratum: Option<u16>,
        reversed: bool,
    },
    DeadJoin {
        from: u16,
        to: u16,
        overlap_milli: u16,
    },
    NullArea {
        entity: u16,
        measure: u16,
        family: u8,
        tests: u16,
    },
    Verified {
        hypothesis: HypothesisId,
        entity: u16,
        measure: u16,
        effect_band: u8,
        direction: Direction,
    },
}

const FAMILY_NAMES: [&str; 5] = [
    "group difference",
    "proportion",
    "association",
    "trend",
    "prediction",
];

pub(crate) fn family_name(family: u8) -> &'static str {
    FAMILY_NAMES
        .get(usize::from(family))
        .copied()
        .unwrap_or("other")
}

impl CardFact {
    /// `Verified` weighs least on purpose: good news attracts everyone.
    const fn weight(&self) -> u64 {
        match self {
            Self::EtlOutage { .. } => 8,
            Self::LeakyColumn { .. } | Self::Confounder { .. } => 6,
            Self::DeadJoin { .. } => 4,
            Self::NullArea { .. } => 3,
            Self::Verified { .. } => 2,
        }
    }

    pub(crate) const fn kind(&self) -> &'static str {
        match self {
            Self::EtlOutage { .. } => "etl_outage",
            Self::LeakyColumn { .. } => "leaky_column",
            Self::Confounder { .. } => "confounder",
            Self::DeadJoin { .. } => "dead_join",
            Self::NullArea { .. } => "null_area",
            Self::Verified { .. } => "verified",
        }
    }

    const fn entities(&self) -> (u16, Option<u16>) {
        match self {
            Self::EtlOutage { table, .. }
            | Self::LeakyColumn { table, .. }
            | Self::Confounder { table, .. } => (*table, None),
            Self::DeadJoin { from, to, .. } => (*from, Some(*to)),
            Self::NullArea { entity, .. } | Self::Verified { entity, .. } => (*entity, None),
        }
    }

    const fn is_verified(&self) -> bool {
        matches!(self, Self::Verified { .. })
    }

    /// CP-54: fixed templates. The only text from the data source is identifiers.
    pub(crate) fn render(&self, space: &SearchSpace) -> String {
        let name = |index: u16| space.name(index);
        match self {
            Self::EtlOutage {
                table,
                check,
                window,
                ratio_milli,
            } => {
                let what = match check {
                    CheckId::RowCountCliff => "row count fell",
                    CheckId::MissingPartition => "a partition is missing",
                    CheckId::NullSpike => "nulls spiked",
                    CheckId::DuplicateSurge => "duplicate keys surged",
                    _ => "ingestion looks broken",
                };
                let ratio = ratio_milli.map_or(String::new(), |milli| {
                    format!(" to {}% of normal", milli / 10)
                });
                let when = window.map_or(String::new(), |(from, until)| {
                    format!(", {} to {}", day(from), day(until))
                });
                format!("{}: {what}{ratio}{when}", name(*table))
            }
            Self::LeakyColumn { table, column, .. } => {
                format!(
                    "{}.{}: known only after the outcome, do not use it as a feature",
                    name(*table),
                    name(*column)
                )
            }
            Self::Confounder {
                table,
                measure,
                stratum,
                reversed,
            } => {
                let effect = if *reversed { "reverses" } else { "disappears" };
                let by = stratum.map_or("a third variable", name);
                format!(
                    "{}.{}: the effect {effect} within levels of {by}",
                    name(*table),
                    name(*measure)
                )
            }
            Self::DeadJoin {
                from,
                to,
                overlap_milli,
            } => format!(
                "{} and {}: joining matches {}.{}% of the smaller side",
                name(*from),
                name(*to),
                overlap_milli / 10,
                overlap_milli % 10
            ),
            Self::NullArea {
                entity,
                measure,
                family,
                tests,
            } => format!(
                "{}.{}: {tests} {} tests found nothing",
                name(*entity),
                name(*measure),
                family_name(*family)
            ),
            Self::Verified {
                entity,
                measure,
                effect_band,
                direction,
                ..
            } => {
                let sign = match direction {
                    Direction::Less => "lower",
                    Direction::Greater => "higher",
                    Direction::TwoSided => "different",
                };
                format!(
                    "{}.{}: {sign}, effect band {effect_band} of 9, survived its checks",
                    name(*entity),
                    name(*measure)
                )
            }
        }
    }
}

/// `YYYY-MM-DD` of a UTC time, by the civil-calendar algorithm of Howard Hinnant.
pub(crate) fn day(at: UnixMillis) -> String {
    let days = at.0.div_euclid(86_400_000) + 719_468;
    let era = days.div_euclid(146_097);
    let of_era = days.rem_euclid(146_097);
    let year_of_era = (of_era - of_era / 1_460 + of_era / 36_524 - of_era / 146_096) / 365;
    let of_year = of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted = (5 * of_year + 2) / 153;
    let day = of_year - (153 * shifted + 2) / 5 + 1;
    let month = if shifted < 10 {
        shifted + 3
    } else {
        shifted - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

/// At most 512 bytes in the store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Card {
    pub(crate) id: [u8; 16],
    pub(crate) fact: CardFact,
    pub(crate) partition: CardPartition,
    pub(crate) receipt: ContentHash,
    pub(crate) island: u8,
    /// Ordinals of the agents that confirmed it, 0 = none, saturating.
    supporters: [u32; 8],
    pub(crate) created: u32,
    pub(crate) confirmed: u32,
    /// Insertion number from 1, so that an agent sees a card once.
    pub(crate) serial: u16,
}

impl Card {
    pub(crate) fn from_receipt(
        _: &DiscoveryWitness<'_>,
        fact: CardFact,
        partition: CardPartition,
        receipt: ContentHash,
        island: u8,
        epoch: u32,
    ) -> Result<Self, ReducerError> {
        let hash =
            ContentHash::of_json("localrsi.card.v1", &fact).map_err(|_| ReducerError::Invalid {
                reason: "a card cannot be encoded",
            })?;
        let mut id = [0; 16];
        id.copy_from_slice(&hash.0[..16]);
        Ok(Self {
            id,
            fact,
            partition,
            receipt,
            island,
            supporters: [0; 8],
            created: epoch,
            confirmed: epoch,
            serial: 0,
        })
    }

    pub(crate) fn support(&self) -> u32 {
        self.supporters.iter().filter(|agent| **agent != 0).count() as u32
    }

    fn add_supporter(&mut self, agent: u32) {
        let agent = agent.saturating_add(1);
        if !self.supporters.contains(&agent)
            && let Some(free) = self.supporters.iter_mut().find(|known| **known == 0)
        {
            *free = agent;
        }
    }

    fn rank(&self, epoch: u32, matching: u64) -> u64 {
        let support = u64::from(self.support().min(7));
        let age = (epoch.saturating_sub(self.confirmed) / 8).min(8);
        // Scaled by 256, so that the shift for age loses no order.
        (self.fact.weight() * (1 + support) * matching * 256) >> age
    }

    fn expired(&self, epoch: u32) -> bool {
        // Discovery data is fixed, so an outage in it stays true.
        !matches!(self.fact, CardFact::EtlOutage { .. })
            && epoch.saturating_sub(self.confirmed) > EXPIRY
    }
}

#[derive(Default)]
pub(crate) struct Board {
    /// Sorted by ID.
    pub(crate) cards: Vec<Card>,
    serial: u16,
}

pub(crate) enum Inserted {
    New(Card),
    Confirmed(Card),
}

impl Board {
    pub(crate) fn new() -> Self {
        Self {
            cards: Vec::with_capacity(MAX_CARDS + 1),
            serial: 0,
        }
    }

    /// Adds a card or confirms the one with the same fact.
    pub(crate) fn insert(&mut self, mut card: Card, agent: u32, epoch: u32) -> Inserted {
        match self.cards.binary_search_by(|known| known.id.cmp(&card.id)) {
            Ok(index) => {
                let known = &mut self.cards[index];
                known.add_supporter(agent);
                known.confirmed = epoch;
                Inserted::Confirmed(known.clone())
            }
            Err(index) => {
                self.serial = self.serial.checked_add(1).unwrap_or(1);
                card.serial = self.serial;
                card.add_supporter(agent);
                self.cards.insert(index, card.clone());
                Inserted::New(card)
            }
        }
    }

    /// Drops expired cards, then the lowest ranks above the capacity. Returns their IDs.
    pub(crate) fn evict(&mut self, epoch: u32) -> Vec<[u8; 16]> {
        let mut gone = Vec::new();
        self.cards.retain(|card| {
            let expired = card.expired(epoch);
            if expired {
                gone.push(card.id);
            }
            !expired
        });
        while self.cards.len() > MAX_CARDS {
            let mut per_island = [0usize; 256];
            for card in &self.cards {
                per_island[usize::from(card.island)] += 1;
            }
            let droppable = |card: &Card| per_island[usize::from(card.island)] > PROTECTED;
            let worst = (0..self.cards.len())
                .filter(|index| droppable(&self.cards[*index]))
                .min_by_key(|index| (self.cards[*index].rank(epoch, 1), self.cards[*index].id));
            // 16 islands protect at most 128 cards, so one is always droppable.
            gone.push(self.cards.remove(worst.unwrap_or(0)).id);
        }
        gone
    }

    /// The best cards for an agent that it has not seen, within its remaining budget (CP-52).
    pub(crate) fn select(
        &self,
        space: &SearchSpace,
        focus: Focus,
        epoch: u32,
        request: &Selection<'_>,
    ) -> (Vec<(u16, CardFact)>, usize) {
        let cluster = space.cluster(focus.entity);
        let matching = |card: &Card| {
            let (entity, other) = card.fact.entities();
            if entity == focus.entity || other == Some(focus.entity) {
                4
            } else if space.cluster(entity) == cluster {
                2
            } else {
                1
            }
        };
        let mut ranked: Vec<(u64, &Card)> = self
            .cards
            .iter()
            .filter(|card| !request.seen.contains(&card.serial))
            .filter(|card| !(card.fact.is_verified() && request.withhold_verified))
            .map(|card| (card.rank(epoch, matching(card)), card))
            .collect();
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.id.cmp(&b.1.id)));
        let (mut chosen, mut bytes, mut verified) = (Vec::new(), 0, 0);
        for (_, card) in ranked {
            if chosen.len() == request.count {
                break;
            }
            if card.fact.is_verified() && verified == VERIFIED_PER_AGENT {
                continue;
            }
            let length = card.fact.render(space).len() + 1;
            if bytes + length > request.bytes {
                continue;
            }
            bytes += length;
            verified += usize::from(card.fact.is_verified());
            chosen.push((card.serial, card.fact));
        }
        (chosen, bytes)
    }

    pub(crate) fn bytes(&self) -> usize {
        self.cards.capacity() * size_of::<Card>()
    }
}

pub(crate) struct Selection<'a> {
    pub(crate) count: usize,
    pub(crate) bytes: usize,
    pub(crate) seen: &'a [u16],
    /// The entropy guard reports a collapse (section 4.5).
    pub(crate) withhold_verified: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::state::tests::small_state;

    const HASH: ContentHash = ContentHash([1; 32]);

    fn card(fact: CardFact, island: u8, epoch: u32) -> Card {
        let state = small_state();
        let witness = DiscoveryWitness::lent_by(&state);
        Card::from_receipt(
            &witness,
            fact,
            CardPartition::Discovery,
            HASH,
            island,
            epoch,
        )
        .unwrap()
    }

    fn null_area(measure: u16) -> CardFact {
        CardFact::NullArea {
            entity: 1,
            measure,
            family: 0,
            tests: 5,
        }
    }

    fn verified(n: u8) -> CardFact {
        CardFact::Verified {
            hypothesis: HypothesisId([n; 16]),
            entity: 1,
            measure: 2,
            effect_band: 3,
            direction: Direction::Greater,
        }
    }

    #[test]
    fn support_counts_distinct_agents() {
        let mut board = Board::new();
        for agent in [4, 4, 5, 4] {
            board.insert(card(null_area(1), 0, 1), agent, 2);
        }
        assert_eq!((board.cards.len(), board.cards[0].support()), (1, 2));
        for agent in 0..50 {
            board.insert(card(null_area(1), 0, 1), agent, 3);
        }
        assert_eq!(board.cards[0].support(), 8);
    }

    #[test]
    fn capacity_expiry_and_island_protection_hold() {
        let mut board = Board::new();
        for n in 0..8 {
            board.insert(card(null_area(1_000 + n), 3, 1), 0, 1);
        }
        for n in 0..400 {
            board.insert(card(null_area(n), 0, 2), 0, 2);
            board.evict(2);
            assert!(board.cards.len() <= MAX_CARDS);
        }
        assert_eq!(
            board.cards.iter().filter(|card| card.island == 3).count(),
            8
        );
        let outage = CardFact::EtlOutage {
            table: 0,
            check: CheckId::RowCountCliff,
            window: Some((UnixMillis(0), UnixMillis(1))),
            ratio_milli: Some(120),
        };
        board.insert(card(outage, 0, 2), 0, 2);
        board.evict(43);
        assert_eq!(board.cards.len(), 1, "only the outage does not expire");
    }

    #[test]
    fn cp_52_card_budget() {
        let mut board = Board::new();
        for n in 0..100 {
            board.insert(card(null_area(n), 0, 1), 0, 1);
            board.insert(card(verified(n as u8), 0, 1), 0, 1);
        }
        let space = SearchSpace::default();
        let focus = Focus {
            entity: 1,
            measure: 1,
            family: 0,
        };
        let mut seen: Vec<u16> = Vec::new();
        let mut bytes = 0;
        for count in [FIRST_CARDS, 3, 3, 0] {
            let request = Selection {
                count,
                bytes: BYTES_PER_AGENT - bytes,
                seen: &seen,
                withhold_verified: false,
            };
            let (cards, used) = board.select(&space, focus, 1, &request);
            bytes += used;
            for (serial, _) in cards {
                assert!(!seen.contains(&serial), "a card is sent once");
                seen.push(serial);
            }
        }
        assert_eq!(seen.len(), CARDS_PER_AGENT);
        assert!(bytes <= BYTES_PER_AGENT);
        let request = Selection {
            count: 100,
            bytes: BYTES_PER_AGENT,
            seen: &[],
            withhold_verified: false,
        };
        let (cards, bytes) = board.select(&space, focus, 1, &request);
        assert!(bytes <= BYTES_PER_AGENT);
        assert!(
            cards.len() > CARDS_PER_AGENT,
            "only the bytes are the limit here"
        );
        let mut news = Board::new();
        for n in 0..9 {
            news.insert(card(verified(n), 0, 1), 0, 1);
        }
        assert_eq!(
            news.select(&space, focus, 1, &request).0.len(),
            2,
            "good news attracts everyone"
        );
        let request = Selection {
            withhold_verified: true,
            ..request
        };
        assert!(news.select(&space, focus, 1, &request).0.is_empty());
    }

    #[test]
    fn closed_partitions_have_no_card() {
        use localrsi_types::data::Partition;
        assert!(CardPartition::of(Partition::Discovery).is_some());
        assert!(CardPartition::of(Partition::Fit { fold: 1 }).is_some());
        for closed in [
            Partition::SealedVault,
            Partition::InnerHoldout { fold: 0 },
            Partition::Unfiltered,
        ] {
            assert_eq!(CardPartition::of(closed), None);
        }
    }

    #[test]
    fn templates_name_the_fact() {
        let space = SearchSpace {
            names: vec!["amount".into(), "orders".into(), "region".into()],
            ..SearchSpace::default()
        };
        let outage = CardFact::EtlOutage {
            table: 1,
            check: CheckId::RowCountCliff,
            window: Some((UnixMillis(1_709_424_000_000), UnixMillis(1_709_596_800_000))),
            ratio_milli: Some(120),
        };
        assert_eq!(
            outage.render(&space),
            "orders: row count fell to 12% of normal, 2024-03-03 to 2024-03-05"
        );
        let confounder = CardFact::Confounder {
            table: 1,
            measure: 0,
            stratum: Some(2),
            reversed: true,
        };
        assert_eq!(
            confounder.render(&space),
            "orders.amount: the effect reverses within levels of region"
        );
        assert_eq!(day(UnixMillis(-1)), "1969-12-31");
        assert_eq!(day(UnixMillis(951_782_400_000)), "2000-02-29");
    }

    /// The store refuses more than 512 bytes.
    #[test]
    fn the_largest_card_fits() {
        let outage = CardFact::EtlOutage {
            table: u16::MAX,
            check: CheckId::MissingPartition,
            window: Some((UnixMillis(i64::MIN), UnixMillis(i64::MIN))),
            ratio_milli: Some(u32::MAX),
        };
        for fact in [outage, verified(255)] {
            assert!(serde_json::to_string(&fact).unwrap().len() <= 512);
        }
        assert!(size_of::<Card>() <= 512);
    }
}
