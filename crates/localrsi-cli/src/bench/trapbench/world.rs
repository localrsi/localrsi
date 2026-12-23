//! In-memory form of one generated database: the published rows, the clean rows before
//! corruption and the oracle-only truth (`06`, section 2.6).

use std::fmt::Write as _;

use super::skin::Skin;

pub(super) const DAYS: i64 = 180;
pub(super) const DAY: i64 = 86_400;
/// Marker for a NULL timestamp.
pub(super) const NULL_TS: i64 = i64::MIN;
/// Day 0 of the event window is Monday 2025-01-06.
pub(super) const DAY0: i64 = days_from_civil(2025, 1, 6);

/// Flags of a published fact row.
pub(super) const NULL_AT_SOURCE: u8 = 1;
pub(super) const DOLLARS: u8 = 2;
pub(super) const DUPLICATE: u8 = 4;
pub(super) const COPY: u8 = 8;
pub(super) const CENSORED: u8 = 16;

/// Entities by index; the published `entity_id` is `index + 1`.
#[derive(Debug, Clone, Default)]
pub(super) struct Ents {
    pub signup: Vec<i64>,
    pub tier: Vec<u8>,
    /// `attr_num` in millionths.
    pub attr: Vec<i64>,
    /// Home site index.
    pub home: Vec<u32>,
    pub status: Vec<u8>,
}

impl Ents {
    pub(super) fn len(&self) -> usize {
        self.tier.len()
    }
}

/// Sites by index; `site_id` is `index + 1`.
#[derive(Debug, Clone, Default)]
pub(super) struct Sites {
    pub region: Vec<u8>,
    pub format: Vec<u8>,
    /// `rating` in millionths.
    pub rating: Vec<i64>,
}

impl Sites {
    pub(super) fn len(&self) -> usize {
        self.region.len()
    }
}

/// Items by index; `item_id` is `index + 1`.
#[derive(Debug, Clone, Default)]
pub(super) struct Items {
    pub family: Vec<u8>,
    pub price: Vec<i64>,
}

impl Items {
    pub(super) fn len(&self) -> usize {
        self.family.len()
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Touch {
    /// Entity index.
    pub entity: u32,
    /// Published `fact_id`, 0 for NULL.
    pub fact: u32,
    pub ts: i64,
    pub kind: u8,
    pub cost: i64,
}

/// Touches in primary-key order (`touch_id = position + 1`) with an index by `fact_id`.
#[derive(Debug, Clone, Default)]
pub(super) struct Touches {
    pub rows: Vec<Touch>,
    offsets: Vec<u32>,
    order: Vec<u32>,
}

impl Touches {
    /// Sorts by time (generation order breaks ties) and indexes by `fact_id`.
    pub(super) fn build(mut rows: Vec<Touch>, max_fact: u32) -> Self {
        rows.sort_by_key(|touch| touch.ts);
        let slots = max_fact as usize + 2;
        let mut offsets = vec![0_u32; slots];
        for touch in &rows {
            if touch.fact != 0
                && touch.fact <= max_fact
                && let Some(slot) = offsets.get_mut(touch.fact as usize + 1)
            {
                *slot += 1;
            }
        }
        for index in 1..slots {
            let previous = offsets.get(index - 1).copied().unwrap_or(0);
            if let Some(slot) = offsets.get_mut(index) {
                *slot += previous;
            }
        }
        let mut cursor = offsets.clone();
        let mut order = vec![0_u32; offsets.last().copied().unwrap_or(0) as usize];
        for (index, touch) in rows.iter().enumerate() {
            if touch.fact == 0 || touch.fact > max_fact {
                continue;
            }
            if let Some(next) = cursor.get_mut(touch.fact as usize) {
                if let Some(slot) = order.get_mut(*next as usize) {
                    *slot = u32::try_from(index).unwrap_or(u32::MAX);
                }
                *next += 1;
            }
        }
        Self {
            rows,
            offsets,
            order,
        }
    }

    /// Touches whose `fact_id` is `fact_id`, as `(position, touch)`.
    pub(super) fn of_fact(&self, fact_id: u32) -> impl Iterator<Item = (usize, &Touch)> {
        let start = self.offsets.get(fact_id as usize).copied().unwrap_or(0) as usize;
        let end = self.offsets.get(fact_id as usize + 1).copied().unwrap_or(0) as usize;
        self.order
            .get(start..end.max(start))
            .unwrap_or(&[])
            .iter()
            .filter_map(|position| {
                let position = *position as usize;
                self.rows.get(position).map(|touch| (position, touch))
            })
    }
}

/// One fact row.
#[derive(Debug, Clone, Copy)]
pub(super) struct Row {
    pub fact_id: u32,
    pub entity: u32,
    pub site: u32,
    pub item: u32,
    pub ts: i64,
    pub channel: u8,
    pub campaign: u8,
    pub amount: i64,
    /// 0, 1 or -1 for NULL.
    pub outcome: i8,
    pub outcome_ts: i64,
    /// Clean row this row was published from.
    pub src: u32,
    pub flags: u8,
}

/// Fact rows, column-wise.
#[derive(Debug, Clone, Default)]
pub(super) struct Facts {
    pub fact_id: Vec<u32>,
    pub entity: Vec<u32>,
    pub site: Vec<u32>,
    pub item: Vec<u32>,
    pub ts: Vec<i64>,
    pub channel: Vec<u8>,
    pub campaign: Vec<u8>,
    pub amount: Vec<i64>,
    pub outcome: Vec<i8>,
    pub outcome_ts: Vec<i64>,
    pub src: Vec<u32>,
    pub flags: Vec<u8>,
}

impl Facts {
    pub(super) fn len(&self) -> usize {
        self.fact_id.len()
    }

    pub(super) fn day(&self, index: usize) -> i64 {
        self.ts.get(index).copied().unwrap_or(0).div_euclid(DAY)
    }

    pub(super) fn row(&self, index: usize) -> Row {
        Row {
            fact_id: self.fact_id[index],
            entity: self.entity[index],
            site: self.site[index],
            item: self.item[index],
            ts: self.ts[index],
            channel: self.channel[index],
            campaign: self.campaign[index],
            amount: self.amount[index],
            outcome: self.outcome[index],
            outcome_ts: self.outcome_ts[index],
            src: self.src[index],
            flags: self.flags[index],
        }
    }

    pub(super) fn push(&mut self, row: Row) {
        self.fact_id.push(row.fact_id);
        self.entity.push(row.entity);
        self.site.push(row.site);
        self.item.push(row.item);
        self.ts.push(row.ts);
        self.channel.push(row.channel);
        self.campaign.push(row.campaign);
        self.amount.push(row.amount);
        self.outcome.push(row.outcome);
        self.outcome_ts.push(row.outcome_ts);
        self.src.push(row.src);
        self.flags.push(row.flags);
    }
}

/// One `load_audit` row. `table` is 0 for the fact table and 1 for the touch table.
#[derive(Debug, Clone, Copy)]
pub(super) struct AuditRow {
    pub table: u8,
    pub day: i64,
    pub expected: i64,
    pub loaded: i64,
    pub nulls: Option<i64>,
    pub loaded_at: i64,
}

#[derive(Debug, Clone)]
pub(super) struct World {
    pub skin: &'static Skin,
    pub campaigns: Vec<String>,
    /// Published entities, including L4's copies; `status` as published.
    pub ents: Ents,
    /// L2 only: `lifetime_positive_count` per entity.
    pub lifetime: Option<Vec<i64>>,
    /// Published sites (`rating` as published).
    pub sites: Sites,
    pub items: Items,
    pub promo: Vec<bool>,
    pub touches: Touches,
    /// Every generated fact row before corruption, `fact_id` order.
    pub clean: Facts,
    /// Expected outcome of each clean row without the entity effect.
    pub mu_rate: Vec<f64>,
    /// Expected `amount_cents` of each clean row.
    pub mu_amount: Vec<f64>,
    /// Stratum of each clean row along the required adjustment columns.
    pub stratum: Vec<u16>,
    pub n_strata: u16,
    /// Signals only: membership of each clean row in the planted segment.
    pub planted: Option<Vec<bool>>,
    pub published: Facts,
    pub audit: Vec<AuditRow>,
    /// `table.column` of every required adjustment column.
    pub required_adjustment: Vec<String>,
}

/// Days since 1970-01-01 of a proleptic Gregorian date (H. Hinnant's algorithm).
pub(super) const fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = year.div_euclid(400);
    let year_of_era = year - era * 400;
    let shifted_month = (month + 9) % 12;
    let day_of_year = (153 * shifted_month + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

/// Inverse of [`days_from_civil`].
pub(super) fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let shifted = days + 719_468;
    let era = shifted.div_euclid(146_097);
    let day_of_era = shifted - era * 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
    let month = if shifted_month < 10 {
        shifted_month + 3
    } else {
        shifted_month - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

/// `YYYY-MM-DD` of event day `day` (day 0 is 2025-01-06).
pub(super) fn push_date(out: &mut String, day: i64) {
    let (year, month, day_of_month) = civil_from_days(DAY0 + day);
    let _ = write!(out, "{year:04}-{month:02}-{day_of_month:02}");
}

pub(super) fn date_string(day: i64) -> String {
    let mut out = String::with_capacity(10);
    push_date(&mut out, day);
    out
}

/// `YYYY-MM-DD HH:MM:SS` of `secs` seconds after day 0 starts.
pub(super) fn push_ts(out: &mut String, secs: i64) {
    let day = secs.div_euclid(DAY);
    let rest = secs.rem_euclid(DAY);
    push_date(out, day);
    let _ = write!(
        out,
        " {:02}:{:02}:{:02}",
        rest / 3_600,
        rest % 3_600 / 60,
        rest % 60
    );
}

pub(super) fn ts_string(secs: i64) -> String {
    let mut out = String::with_capacity(19);
    push_ts(&mut out, secs);
    out
}

/// Parses `YYYY-MM-DD`, optionally followed by ` HH:MM:SS` or `THH:MM:SS`, an optional
/// fraction and an optional `Z`, into seconds after day 0 starts.
pub(super) fn parse_time(text: &str) -> Option<i64> {
    let text = text.trim();
    let text = text.strip_suffix('Z').unwrap_or(text);
    let (date, time) = match text.find([' ', 'T']) {
        Some(split) => (text.get(..split)?, Some(text.get(split + 1..)?)),
        None => (text, None),
    };
    let mut parts = date.split('-');
    let year: i64 = parts.next()?.parse().ok()?;
    let month: i64 = parts.next()?.parse().ok()?;
    let day: i64 = parts.next()?.parse().ok()?;
    if parts.next().is_some() || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let mut secs = (days_from_civil(year, month, day) - DAY0) * DAY;
    if let Some(time) = time {
        let time = time.split('.').next()?;
        let mut fields = time.split(':');
        let hour: i64 = fields.next()?.parse().ok()?;
        let minute: i64 = fields.next()?.parse().ok()?;
        let second: i64 = fields.next().map_or(Some(0), |field| field.parse().ok())?;
        if fields.next().is_some() || hour > 23 || minute > 59 || second > 60 {
            return None;
        }
        secs += hour * 3_600 + minute * 60 + second;
    }
    Some(secs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calendar_round_trips() {
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(civil_from_days(DAY0), (2025, 1, 6));
        assert_eq!(date_string(0), "2025-01-06");
        assert_eq!(date_string(179), "2025-07-04");
        assert_eq!(ts_string(DAY + 3_661), "2025-01-07 01:01:01");
        assert_eq!(ts_string(-1), "2025-01-05 23:59:59");
        assert_eq!(parse_time("2025-01-07 01:01:01"), Some(DAY + 3_661));
        assert_eq!(parse_time("2025-01-07T01:01:01Z"), Some(DAY + 3_661));
        assert_eq!(parse_time("2025-07-04"), Some(179 * DAY));
        assert_eq!(parse_time("2025-13-04"), None);
        for day in [-800, -1, 0, 59, 365, 1_000] {
            assert_eq!(parse_time(&date_string(day)), Some(day * DAY));
        }
    }

    #[test]
    fn touch_index_finds_every_linked_touch() {
        let rows = vec![
            Touch {
                entity: 0,
                fact: 2,
                ts: 30,
                kind: 0,
                cost: 1,
            },
            Touch {
                entity: 0,
                fact: 0,
                ts: 10,
                kind: 1,
                cost: 1,
            },
            Touch {
                entity: 1,
                fact: 2,
                ts: 20,
                kind: 3,
                cost: 1,
            },
            Touch {
                entity: 1,
                fact: 1,
                ts: 40,
                kind: 2,
                cost: 1,
            },
        ];
        let touches = Touches::build(rows, 3);
        let kinds: Vec<u8> = touches.of_fact(2).map(|(_, touch)| touch.kind).collect();
        assert_eq!(kinds, vec![3, 0]);
        assert_eq!(touches.of_fact(1).count(), 1);
        assert_eq!(touches.of_fact(3).count(), 0);
        assert_eq!(touches.of_fact(99).count(), 0);
    }
}
