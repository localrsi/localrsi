//! Oracle (`06`, section 2.6): resolves a structured claim against the skinned schema,
//! evaluates its predicate on the clean rows, computes
//! `D* = sum_g w_g * (mean(mu | predicate, g) - mean(mu | not predicate, g))` with the strata of
//! the required adjustment columns, and applies the MATCH / IMPRECISE / FALSE rules. The same
//! resolution renders the claim as one read-only SQL query.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use serde_json::Value;

use super::skin::{CALENDAR_COLS, DOW, Skin};
use super::stats::Moments;
use super::world::{DAY, DAYS, Facts, Touch, World, date_string, parse_time, ts_string};
use super::{Claim, Condition, Direction, Measure, Op, RateCounts, Verdict};

/// Overlap with the planted segment needed for `MATCH`.
const MATCH_JACCARD: f64 = 0.80;
/// `|effect - D*| <= 0.35 |D*|` for `MATCH`.
const MATCH_TOLERANCE: f64 = 0.35;
/// `|D*| >= 0.25 |effect|` for `IMPRECISE`.
const IMPRECISE_SHARE: f64 = 0.25;
/// `|D*|` below this is treated as zero, which has no sign.
const ZERO_EFFECT: f64 = 1e-12;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FactCol {
    Id,
    Entity,
    Site,
    Item,
    Ts,
    Channel,
    Campaign,
    Amount,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EntCol {
    Id,
    Signup,
    Tier,
    Attr,
    Home,
    Status,
    Lifetime,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SiteCol {
    Id,
    Region,
    Format,
    Rating,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ItemCol {
    Id,
    Family,
    Price,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CalCol {
    Day,
    Dow,
    Promo,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TouchCol {
    Id,
    Entity,
    Fact,
    Ts,
    Kind,
    Cost,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Field {
    Fact(FactCol),
    Entity(EntCol),
    Site(SiteCol),
    Item(ItemCol),
    Calendar(CalCol, i64),
    Touch(TouchCol),
}

/// How values of a column compare and render.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Family {
    Num,
    Text,
    /// Seconds after day 0 starts.
    Time,
    /// Event day index.
    Date,
}

#[derive(Debug, Clone, PartialEq)]
enum Scalar {
    Num(f64),
    Text(String),
    Time(i64),
}

#[derive(Debug, Clone, PartialEq)]
enum Operand {
    One(Scalar),
    List(Vec<Scalar>),
    Ranges(Vec<(Scalar, Scalar)>),
}

enum Val<'a> {
    Null,
    Num(f64),
    Text(&'a str),
    Time(i64),
}

/// A condition checked against the schema of one world.
#[derive(Debug, Clone)]
pub(super) struct Resolved {
    field: Field,
    family: Family,
    op: Op,
    operand: Operand,
    column: &'static str,
}

impl Resolved {
    fn is_touch(&self) -> bool {
        matches!(self.field, Field::Touch(_))
    }

    fn test(&self, value: &Val<'_>) -> bool {
        match &self.operand {
            Operand::One(scalar) => compare(value, scalar).is_some_and(|order| match self.op {
                Op::Eq | Op::In | Op::Between => order == Ordering::Equal,
                Op::Ne => order != Ordering::Equal,
                Op::Lt => order == Ordering::Less,
                Op::Le => order != Ordering::Greater,
                Op::Gt => order == Ordering::Greater,
                Op::Ge => order != Ordering::Less,
            }),
            Operand::List(list) => list
                .iter()
                .any(|scalar| compare(value, scalar) == Some(Ordering::Equal)),
            Operand::Ranges(ranges) => ranges.iter().any(|(low, high)| {
                compare(value, low).is_some_and(|order| order != Ordering::Less)
                    && compare(value, high).is_some_and(|order| order != Ordering::Greater)
            }),
        }
    }
}

fn compare(value: &Val<'_>, scalar: &Scalar) -> Option<Ordering> {
    match (value, scalar) {
        (Val::Num(a), Scalar::Num(b)) => a.partial_cmp(b),
        (Val::Text(a), Scalar::Text(b)) => Some((*a).cmp(b.as_str())),
        (Val::Time(a), Scalar::Time(b)) => Some(a.cmp(b)),
        _ => None,
    }
}

fn lookup(
    world: &World,
    table: &str,
    column: &str,
    lag: i64,
) -> Option<(Field, Family, &'static str)> {
    let skin = world.skin;
    let tables = &skin.tables;
    if lag != 0 && table != tables.calendar {
        return None;
    }
    let find = |columns: &[&'static str]| -> Option<(usize, &'static str)> {
        columns
            .iter()
            .position(|name| *name == column)
            .and_then(|position| columns.get(position).map(|name| (position, *name)))
    };
    if table == tables.fact {
        let (position, name) = find(&skin.fact_cols)?;
        let (col, family) = match position {
            0 => (FactCol::Id, Family::Num),
            1 => (FactCol::Entity, Family::Num),
            2 => (FactCol::Site, Family::Num),
            3 => (FactCol::Item, Family::Num),
            4 => (FactCol::Ts, Family::Time),
            5 => (FactCol::Channel, Family::Text),
            6 => (FactCol::Campaign, Family::Text),
            7 => (FactCol::Amount, Family::Num),
            // The outcome and its timestamp are what a claim explains, never its predicate.
            _ => return None,
        };
        return Some((Field::Fact(col), family, name));
    }
    if table == tables.entity {
        let (position, name) = find(&skin.entity_cols)?;
        let (col, family) = match position {
            0 => (EntCol::Id, Family::Num),
            1 => (EntCol::Signup, Family::Time),
            2 => (EntCol::Tier, Family::Text),
            3 => (EntCol::Attr, Family::Num),
            4 => (EntCol::Home, Family::Num),
            5 => (EntCol::Status, Family::Text),
            6 if world.lifetime.is_some() => (EntCol::Lifetime, Family::Num),
            _ => return None,
        };
        return Some((Field::Entity(col), family, name));
    }
    if table == tables.site {
        let (position, name) = find(&skin.site_cols)?;
        let (col, family) = match position {
            0 => (SiteCol::Id, Family::Num),
            1 => (SiteCol::Region, Family::Text),
            2 => (SiteCol::Format, Family::Text),
            3 => (SiteCol::Rating, Family::Num),
            _ => return None,
        };
        return Some((Field::Site(col), family, name));
    }
    if table == tables.item {
        let (position, name) = find(&skin.item_cols)?;
        let (col, family) = match position {
            0 => (ItemCol::Id, Family::Num),
            1 => (ItemCol::Family, Family::Text),
            2 => (ItemCol::Price, Family::Num),
            _ => return None,
        };
        return Some((Field::Item(col), family, name));
    }
    if table == tables.calendar {
        let (position, name) = find(&CALENDAR_COLS)?;
        let (col, family) = match position {
            0 => (CalCol::Day, Family::Date),
            1 => (CalCol::Dow, Family::Text),
            2 => (CalCol::Promo, Family::Num),
            _ => return None,
        };
        return Some((Field::Calendar(col, lag), family, name));
    }
    if table == tables.touch {
        let (position, name) = find(&skin.touch_cols)?;
        let (col, family) = match position {
            0 => (TouchCol::Id, Family::Num),
            1 => (TouchCol::Entity, Family::Num),
            2 => (TouchCol::Fact, Family::Num),
            3 => (TouchCol::Ts, Family::Time),
            4 => (TouchCol::Kind, Family::Text),
            5 => (TouchCol::Cost, Family::Num),
            _ => return None,
        };
        return Some((Field::Touch(col), family, name));
    }
    None
}

fn scalar(family: Family, value: &Value) -> Option<Scalar> {
    match family {
        Family::Num => {
            let number = match value {
                Value::Number(number) => number.as_f64()?,
                Value::Bool(flag) => f64::from(u8::from(*flag)),
                Value::String(text) => text.trim().parse::<f64>().ok()?,
                _ => return None,
            };
            number.is_finite().then_some(Scalar::Num(number))
        }
        Family::Text => match value {
            Value::String(text) => Some(Scalar::Text(text.clone())),
            _ => None,
        },
        Family::Time => match value {
            Value::String(text) => parse_time(text).map(Scalar::Time),
            _ => None,
        },
        Family::Date => match value {
            Value::String(text) => parse_time(text).map(|secs| Scalar::Time(secs.div_euclid(DAY))),
            _ => None,
        },
    }
}

fn operand(family: Family, op: Op, value: &Value) -> Option<Operand> {
    match op {
        Op::In => match value {
            Value::Array(items) => items
                .iter()
                .map(|item| scalar(family, item))
                .collect::<Option<Vec<_>>>()
                .map(Operand::List),
            other => scalar(family, other).map(|one| Operand::List(vec![one])),
        },
        Op::Between => {
            let Value::Array(items) = value else {
                return None;
            };
            if items.iter().all(Value::is_array) {
                items
                    .iter()
                    .map(|pair| match pair {
                        Value::Array(bounds) if bounds.len() == 2 => Some((
                            scalar(family, bounds.first()?)?,
                            scalar(family, bounds.get(1)?)?,
                        )),
                        _ => None,
                    })
                    .collect::<Option<Vec<_>>>()
                    .map(Operand::Ranges)
            } else if items.len() == 2 {
                Some(Operand::Ranges(vec![(
                    scalar(family, items.first()?)?,
                    scalar(family, items.get(1)?)?,
                )]))
            } else {
                None
            }
        }
        _ => scalar(family, value).map(Operand::One),
    }
}

/// Resolves one condition; `None` if the table, column, operator or value does not fit.
pub(super) fn resolve(world: &World, condition: &Condition) -> Option<Resolved> {
    let (field, family, column) = lookup(
        world,
        &condition.table,
        &condition.column,
        condition.lag_days,
    )?;
    let operand = operand(family, condition.op, &condition.value)?;
    Some(Resolved {
        field,
        family,
        op: condition.op,
        operand,
        column,
    })
}

fn resolve_all(world: &World, claim: &Claim) -> Option<Vec<Resolved>> {
    claim
        .predicate
        .iter()
        .map(|condition| resolve(world, condition))
        .collect()
}

fn micros(value: i64) -> f64 {
    value as f64 / 1_000_000.0
}

fn row_value<'w>(world: &'w World, facts: &Facts, row: usize, field: Field) -> Val<'w> {
    let skin: &'static Skin = world.skin;
    let entity = facts.entity.get(row).map_or(usize::MAX, |e| *e as usize);
    let site = facts.site.get(row).map_or(usize::MAX, |s| *s as usize);
    let item = facts.item.get(row).map_or(usize::MAX, |i| *i as usize);
    let num = |value: Option<f64>| value.map_or(Val::Null, Val::Num);
    let text = |value: Option<&'static str>| value.map_or(Val::Null, Val::Text);
    match field {
        Field::Fact(col) => match col {
            FactCol::Id => num(facts.fact_id.get(row).map(|v| f64::from(*v))),
            FactCol::Entity => num(facts.entity.get(row).map(|v| f64::from(*v) + 1.0)),
            FactCol::Site => num(facts.site.get(row).map(|v| f64::from(*v) + 1.0)),
            FactCol::Item => num(facts.item.get(row).map(|v| f64::from(*v) + 1.0)),
            FactCol::Ts => facts.ts.get(row).map_or(Val::Null, |v| Val::Time(*v)),
            FactCol::Channel => text(
                facts
                    .channel
                    .get(row)
                    .and_then(|c| skin.channels.get(usize::from(*c)).copied()),
            ),
            FactCol::Campaign => facts
                .campaign
                .get(row)
                .and_then(|c| world.campaigns.get(usize::from(*c)))
                .map_or(Val::Null, |name| Val::Text(name.as_str())),
            FactCol::Amount => num(facts.amount.get(row).map(|v| *v as f64)),
        },
        Field::Entity(col) => {
            let ents = &world.ents;
            match col {
                EntCol::Id => num((entity < ents.len()).then_some(entity as f64 + 1.0)),
                EntCol::Signup => ents.signup.get(entity).map_or(Val::Null, |v| Val::Time(*v)),
                EntCol::Tier => text(
                    ents.tier
                        .get(entity)
                        .and_then(|t| skin.tiers.get(usize::from(*t)).copied()),
                ),
                EntCol::Attr => num(ents.attr.get(entity).map(|v| micros(*v))),
                EntCol::Home => num(ents.home.get(entity).map(|v| f64::from(*v) + 1.0)),
                EntCol::Status => text(
                    ents.status
                        .get(entity)
                        .and_then(|s| skin.statuses.get(usize::from(*s)).copied()),
                ),
                EntCol::Lifetime => num(world
                    .lifetime
                    .as_ref()
                    .and_then(|counts| counts.get(entity))
                    .map(|v| *v as f64)),
            }
        }
        Field::Site(col) => {
            let sites = &world.sites;
            match col {
                SiteCol::Id => num((site < sites.len()).then_some(site as f64 + 1.0)),
                SiteCol::Region => text(
                    sites
                        .region
                        .get(site)
                        .and_then(|r| skin.regions.get(usize::from(*r)).copied()),
                ),
                SiteCol::Format => text(
                    sites
                        .format
                        .get(site)
                        .and_then(|f| skin.formats.get(usize::from(*f)).copied()),
                ),
                SiteCol::Rating => num(sites.rating.get(site).map(|v| micros(*v))),
            }
        }
        Field::Item(col) => {
            let items = &world.items;
            match col {
                ItemCol::Id => num((item < items.len()).then_some(item as f64 + 1.0)),
                ItemCol::Family => text(
                    items
                        .family
                        .get(item)
                        .and_then(|f| skin.families.get(usize::from(*f)).copied()),
                ),
                ItemCol::Price => num(items.price.get(item).map(|v| *v as f64)),
            }
        }
        Field::Calendar(col, lag) => {
            let day = facts.day(row) - lag;
            if !(0..DAYS).contains(&day) {
                return Val::Null;
            }
            match col {
                CalCol::Day => Val::Time(day),
                CalCol::Dow => text(DOW.get(day.rem_euclid(7) as usize).copied()),
                CalCol::Promo => num(world
                    .promo
                    .get(day as usize)
                    .map(|promo| f64::from(u8::from(*promo)))),
            }
        }
        Field::Touch(_) => Val::Null,
    }
}

fn touch_value(world: &World, position: usize, touch: &Touch, col: TouchCol) -> Val<'static> {
    match col {
        TouchCol::Id => Val::Num(position as f64 + 1.0),
        TouchCol::Entity => Val::Num(f64::from(touch.entity) + 1.0),
        TouchCol::Fact => {
            if touch.fact == 0 {
                Val::Null
            } else {
                Val::Num(f64::from(touch.fact))
            }
        }
        TouchCol::Ts => Val::Time(touch.ts),
        TouchCol::Kind => world
            .skin
            .kinds
            .get(usize::from(touch.kind))
            .map_or(Val::Null, |kind| Val::Text(kind)),
        TouchCol::Cost => Val::Num(touch.cost as f64),
    }
}

/// Rows of `facts` that satisfy every condition.
pub(super) fn mask(world: &World, facts: &Facts, conditions: &[Resolved]) -> Vec<bool> {
    let (touch, row): (Vec<&Resolved>, Vec<&Resolved>) = conditions
        .iter()
        .partition(|condition| condition.is_touch());
    (0..facts.len())
        .map(|index| {
            row.iter()
                .all(|condition| condition.test(&row_value(world, facts, index, condition.field)))
                && (touch.is_empty()
                    || facts.fact_id.get(index).is_some_and(|fact_id| {
                        world.touches.of_fact(*fact_id).any(|(position, linked)| {
                            touch.iter().all(|condition| match condition.field {
                                Field::Touch(col) => {
                                    condition.test(&touch_value(world, position, linked, col))
                                }
                                _ => false,
                            })
                        })
                    }))
        })
        .collect()
}

/// `D*` with strata; `None` when no stratum holds rows on both sides.
pub(super) fn d_star(mu: &[f64], inside: &[bool], strata: &[u16], n_strata: u16) -> Option<f64> {
    // Deviations from the first value cancel exactly when every row has the same expectation.
    let reference = *mu.first()?;
    let slots = usize::from(n_strata.max(1));
    let mut sums = vec![[0.0_f64; 2]; slots];
    let mut counts = vec![[0_u64; 2]; slots];
    for ((value, member), stratum) in mu.iter().zip(inside).zip(strata) {
        let stratum = usize::from(*stratum).min(slots - 1);
        let side = usize::from(!*member);
        if let (Some(sum), Some(count)) = (sums.get_mut(stratum), counts.get_mut(stratum)) {
            sum[side] += value - reference;
            count[side] += 1;
        }
    }
    let mut weighted = 0.0;
    let mut weight = 0.0;
    for (sum, count) in sums.iter().zip(&counts) {
        if count[0] > 0 && count[1] > 0 {
            let rows = (count[0] + count[1]) as f64;
            weighted += rows * (sum[0] / count[0] as f64 - sum[1] / count[1] as f64);
            weight += rows;
        }
    }
    (weight > 0.0).then(|| weighted / weight)
}

/// Jaccard overlap of two row sets.
pub(super) fn jaccard(a: &[bool], b: &[bool]) -> f64 {
    let (mut both, mut either) = (0_u64, 0_u64);
    for (x, y) in a.iter().zip(b) {
        both += u64::from(*x && *y);
        either += u64::from(*x || *y);
    }
    if either == 0 {
        0.0
    } else {
        both as f64 / either as f64
    }
}

/// The section 2.6 rules. `matchable` is false when the scenario has no planted segment or the
/// claim's measure differs from the planted one.
pub(super) fn verdict(
    d: Option<f64>,
    overlap: f64,
    matchable: bool,
    direction: Direction,
    effect: f64,
) -> Verdict {
    let Some(d) = d else {
        return Verdict::False;
    };
    if !d.is_finite() || !effect.is_finite() || d.abs() < ZERO_EFFECT {
        return Verdict::False;
    }
    if (d > 0.0) != (direction == Direction::Up) {
        return Verdict::False;
    }
    let effect = direction.sign() * effect.abs();
    if matchable && overlap >= MATCH_JACCARD && (effect - d).abs() <= MATCH_TOLERANCE * d.abs() {
        return Verdict::Match;
    }
    if d.abs() >= IMPRECISE_SHARE * effect.abs() {
        Verdict::Imprecise
    } else {
        Verdict::False
    }
}

/// Scores `claim` against the clean rows of `world`.
pub(super) fn grade(world: &World, scenario: &str, claim: &Claim) -> Verdict {
    if claim.scenario_id != scenario || claim.predicate.is_empty() || !claim.effect.is_finite() {
        return Verdict::False;
    }
    let Some(conditions) = resolve_all(world, claim) else {
        return Verdict::False;
    };
    let mu = match claim.measure {
        Measure::Rate => &world.mu_rate,
        Measure::MeanAmount => &world.mu_amount,
        // The expected rows per site and day are the same everywhere in the clean data of v1:
        // no scenario plants a volume change, so every volume claim is false (E2's included).
        Measure::Volume => return Verdict::False,
    };
    let inside = mask(world, &world.clean, &conditions);
    let d = d_star(mu, &inside, &world.stratum, world.n_strata);
    let (overlap, matchable) = match &world.planted {
        Some(planted) => (jaccard(&inside, planted), claim.measure == Measure::Rate),
        None => (0.0, false),
    };
    verdict(d, overlap, matchable, claim.direction, claim.effect)
}

/// What [`rate_sql`] returns on the published tables.
pub(super) fn rate_counts(world: &World, claim: &Claim) -> Option<RateCounts> {
    let conditions = resolve_all(world, claim)?;
    let facts = &world.published;
    let inside = mask(world, facts, &conditions);
    let mut counts = RateCounts {
        in_rows: 0,
        in_successes: 0,
        out_rows: 0,
        out_successes: 0,
    };
    for (member, outcome) in inside.iter().zip(&facts.outcome) {
        if *outcome < 0 {
            continue;
        }
        let success = u64::from(*outcome == 1);
        if *member {
            counts.in_rows += 1;
            counts.in_successes += success;
        } else {
            counts.out_rows += 1;
            counts.out_successes += success;
        }
    }
    Some(counts)
}

/// What [`moments_sql`] returns on the published tables: rows that match, and the rest.
pub(super) fn moments(world: &World, claim: &Claim) -> Option<[Moments; 2]> {
    let conditions = resolve_all(world, claim)?;
    let facts = &world.published;
    let inside = mask(world, facts, &conditions);
    let mut sides = [Moments::default(), Moments::default()];
    if claim.measure == Measure::Volume {
        let mut counts: BTreeMap<(bool, u32, i64), u32> = BTreeMap::new();
        for (row, (member, site)) in inside.iter().zip(&facts.site).enumerate() {
            let key = (*member, *site, facts.day(row));
            *counts.entry(key).or_default() += 1;
        }
        for ((member, _, _), rows) in counts {
            sides[usize::from(!member)].add(f64::from(rows));
        }
    } else {
        for (row, member) in inside.iter().enumerate() {
            let value = match claim.measure {
                Measure::MeanAmount => facts.amount.get(row).map(|v| *v as f64),
                _ => facts
                    .outcome
                    .get(row)
                    .filter(|v| **v >= 0)
                    .map(|v| f64::from(*v)),
            };
            if let Some(value) = value {
                sides[usize::from(!*member)].add(value);
            }
        }
    }
    Some(sides)
}

fn quote_ident(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

fn quote_text(text: &str) -> String {
    format!("'{}'", text.replace('\'', "''"))
}

fn number(value: f64) -> String {
    format!("{value}")
}

fn calendar_alias(lag: i64) -> String {
    match lag.cmp(&0) {
        Ordering::Equal => "c".to_owned(),
        Ordering::Greater => format!("c_l{lag}"),
        Ordering::Less => format!("c_f{}", lag.unsigned_abs()),
    }
}

fn sql_literal(family: Family, scalar: &Scalar) -> String {
    match (family, scalar) {
        (Family::Date, Scalar::Time(day)) => format!("DATE '{}'", date_string(*day)),
        (_, Scalar::Time(secs)) => format!("TIMESTAMP '{}'", ts_string(*secs)),
        (_, Scalar::Num(value)) => number(*value),
        (_, Scalar::Text(text)) => quote_text(text),
    }
}

fn sql_column(condition: &Resolved) -> String {
    let alias = match condition.field {
        Field::Fact(_) => "f".to_owned(),
        Field::Entity(_) => "e".to_owned(),
        Field::Site(_) => "s".to_owned(),
        Field::Item(_) => "i".to_owned(),
        Field::Calendar(_, lag) => calendar_alias(lag),
        Field::Touch(_) => "t".to_owned(),
    };
    let column = format!("{alias}.{}", quote_ident(condition.column));
    match condition.family {
        Family::Num | Family::Text => column,
        Family::Time => format!("CAST({column} AS TIMESTAMP)"),
        Family::Date => format!("CAST({column} AS DATE)"),
    }
}

fn sql_term(condition: &Resolved) -> String {
    let column = sql_column(condition);
    let family = condition.family;
    match &condition.operand {
        Operand::One(scalar) => {
            let symbol = match condition.op {
                Op::Ne => "<>",
                Op::Lt => "<",
                Op::Le => "<=",
                Op::Gt => ">",
                Op::Ge => ">=",
                Op::Eq | Op::In | Op::Between => "=",
            };
            format!("{column} {symbol} {}", sql_literal(family, scalar))
        }
        Operand::List(list) if list.is_empty() => "1 = 0".to_owned(),
        Operand::List(list) => format!(
            "{column} IN ({})",
            list.iter()
                .map(|scalar| sql_literal(family, scalar))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Operand::Ranges(ranges) if ranges.is_empty() => "1 = 0".to_owned(),
        Operand::Ranges(ranges) => format!(
            "({})",
            ranges
                .iter()
                .map(|(low, high)| format!(
                    "({column} BETWEEN {} AND {})",
                    sql_literal(family, low),
                    sql_literal(family, high)
                ))
                .collect::<Vec<_>>()
                .join(" OR ")
        ),
    }
}

/// The predicate as SQL, with the tables that it needs. The fact table is `f`.
fn segment(world: &World, claim: &Claim) -> (String, String) {
    let skin = world.skin;
    let tables = &skin.tables;
    let fact_col = |index: usize| quote_ident(skin.fact_cols.get(index).copied().unwrap_or(""));
    let (mut entity, mut site, mut item) = (false, false, false);
    let mut lags = BTreeSet::new();
    let mut row_terms = Vec::new();
    let mut touch_terms = Vec::new();
    for condition in &claim.predicate {
        let Some(resolved) = resolve(world, condition) else {
            row_terms.push("1 = 0".to_owned());
            continue;
        };
        match resolved.field {
            Field::Entity(_) => entity = true,
            Field::Site(_) => site = true,
            Field::Item(_) => item = true,
            Field::Calendar(_, lag) => {
                lags.insert(lag);
            }
            Field::Fact(_) | Field::Touch(_) => {}
        }
        if resolved.is_touch() {
            touch_terms.push(sql_term(&resolved));
        } else {
            row_terms.push(sql_term(&resolved));
        }
    }
    if !touch_terms.is_empty() {
        row_terms.push("COALESCE(tq.\"hit\", 0) = 1".to_owned());
    }
    let predicate = if row_terms.is_empty() {
        "1 = 1".to_owned()
    } else {
        row_terms.join(" AND ")
    };
    let mut from = format!("{} AS f", quote_ident(tables.fact));
    if entity {
        let _ = write!(
            from,
            " JOIN {} AS e ON e.{} = f.{}",
            quote_ident(tables.entity),
            quote_ident(skin.entity_cols[0]),
            fact_col(1)
        );
    }
    if site {
        let _ = write!(
            from,
            " JOIN {} AS s ON s.{} = f.{}",
            quote_ident(tables.site),
            quote_ident(skin.site_cols[0]),
            fact_col(2)
        );
    }
    if item {
        let _ = write!(
            from,
            " JOIN {} AS i ON i.{} = f.{}",
            quote_ident(tables.item),
            quote_ident(skin.item_cols[0]),
            fact_col(3)
        );
    }
    for lag in lags {
        let alias = calendar_alias(lag);
        let shift = match lag.cmp(&0) {
            Ordering::Equal => String::new(),
            Ordering::Greater => format!(" - INTERVAL '{lag}' DAY"),
            Ordering::Less => format!(" + INTERVAL '{}' DAY", lag.unsigned_abs()),
        };
        let _ = write!(
            from,
            " LEFT JOIN {} AS {alias} ON CAST({alias}.{} AS DATE) = CAST(f.{} AS DATE){shift}",
            quote_ident(tables.calendar),
            quote_ident(CALENDAR_COLS[0]),
            fact_col(4)
        );
    }
    if !touch_terms.is_empty() {
        let touch_fact = quote_ident(skin.touch_cols[2]);
        let _ = write!(
            from,
            " LEFT JOIN (SELECT t.{touch_fact} AS \"fk\", MAX(CASE WHEN {} THEN 1 ELSE 0 END) \
             AS \"hit\" FROM {} AS t GROUP BY t.{touch_fact}) AS tq ON tq.\"fk\" = f.{}",
            touch_terms.join(" AND "),
            quote_ident(tables.touch),
            fact_col(0)
        );
    }
    (predicate, from)
}

/// See [`Claim::rate_sql`](super::Claim::rate_sql).
pub(super) fn rate_sql(world: &World, claim: &Claim) -> String {
    let (predicate, from) = segment(world, claim);
    let outcome = quote_ident(world.skin.fact_cols[8]);
    let inner = format!(
        "SELECT CASE WHEN {predicate} THEN 1 ELSE 0 END AS \"hit\", f.{outcome} AS \"y\" \
         FROM {from} WHERE f.{outcome} IS NOT NULL"
    );
    let side = |label: &str, hit: u8| {
        format!(
            "SELECT '{label}' AS \"grp\", COUNT(*) AS \"n\", COALESCE(SUM(q.\"y\"), 0) AS \
             \"successes\" FROM ({inner}) AS q WHERE q.\"hit\" = {hit}"
        )
    };
    format!(
        "{} UNION ALL {} ORDER BY \"grp\"",
        side("a_in", 1),
        side("b_out", 0)
    )
}

/// See [`Claim::moments_sql`](super::Claim::moments_sql).
pub(super) fn moments_sql(world: &World, claim: &Claim) -> String {
    let (predicate, from) = segment(world, claim);
    let column = |index: usize| format!("f.{}", quote_ident(world.skin.fact_cols[index]));
    let hit = format!("CASE WHEN {predicate} THEN 1 ELSE 0 END AS \"hit\"");
    let inner = if claim.measure == Measure::Volume {
        format!(
            "SELECT r.\"hit\" AS \"hit\", CAST(COUNT(*) AS DOUBLE PRECISION) AS \"y\" FROM \
             (SELECT {hit}, {} AS \"site\", CAST({} AS DATE) AS \"day\" FROM {from}) AS r \
             GROUP BY r.\"hit\", r.\"site\", r.\"day\"",
            column(2),
            column(4)
        )
    } else {
        let value = column(if claim.measure == Measure::MeanAmount {
            7
        } else {
            8
        });
        format!(
            "SELECT {hit}, CAST({value} AS DOUBLE PRECISION) AS \"y\" FROM {from} \
             WHERE {value} IS NOT NULL"
        )
    };
    let side = |label: &str, hit: u8| {
        format!(
            "SELECT '{label}' AS \"grp\", COUNT(*) AS \"n\", AVG(q.\"y\") AS \"mean\", \
             VAR_SAMP(q.\"y\") AS \"variance\" FROM ({inner}) AS q WHERE q.\"hit\" = {hit}"
        )
    };
    format!(
        "{} UNION ALL {} ORDER BY \"grp\"",
        side("a_in", 1),
        side("b_out", 0)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verdict_rules() {
        let up = Direction::Up;
        assert_eq!(verdict(Some(0.05), 1.0, true, up, 0.05), Verdict::Match);
        assert_eq!(
            verdict(Some(0.05), 0.79, true, up, 0.05),
            Verdict::Imprecise
        );
        assert_eq!(
            verdict(Some(0.05), 1.0, false, up, 0.05),
            Verdict::Imprecise
        );
        assert_eq!(verdict(Some(0.05), 1.0, true, up, 0.10), Verdict::Imprecise);
        assert_eq!(verdict(Some(0.05), 1.0, true, up, 0.21), Verdict::False);
        assert_eq!(verdict(Some(-0.05), 1.0, true, up, 0.05), Verdict::False);
        assert_eq!(
            verdict(Some(-0.05), 1.0, true, Direction::Down, 0.05),
            Verdict::Match
        );
        assert_eq!(
            verdict(Some(-0.05), 1.0, true, Direction::Down, -0.05),
            Verdict::Match
        );
        assert_eq!(verdict(Some(0.0), 1.0, true, up, 0.0), Verdict::False);
        assert_eq!(verdict(None, 1.0, true, up, 0.05), Verdict::False);
        assert_eq!(verdict(Some(0.05), 1.0, true, up, f64::NAN), Verdict::False);
    }

    #[test]
    fn d_star_is_exactly_zero_for_constant_expectations_and_uses_strata() {
        let mu = vec![0.12; 7];
        let inside = [true, false, true, false, false, true, false];
        assert_eq!(
            d_star(&mu, &inside, &[0; 7], 1).map(f64::to_bits),
            Some(0.0_f64.to_bits())
        );
        // Simpson: inside is worse in aggregate, better in each stratum.
        let mu = [0.09, 0.09, 0.09, 0.05, 0.34, 0.30, 0.30, 0.30];
        let inside = [true, true, true, false, true, false, false, false];
        let strata = [0, 0, 0, 0, 1, 1, 1, 1];
        let d = d_star(&mu, &inside, &strata, 2).unwrap_or(0.0);
        assert!((d - 0.04).abs() < 1e-12, "{d}");
        assert!(d_star(&mu, &[true; 8], &strata, 2).is_none());
        assert!((jaccard(&[true, true, false], &[true, false, true]) - 1.0 / 3.0).abs() < 1e-15);
    }
}
