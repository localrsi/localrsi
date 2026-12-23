//! Chooses the split and the class of every table (FR-020, FR-021, spec `04` section 3).
//!
//! A pure function of the survey, the seed and the reviewed ontology. A table that cannot be
//! classified gets no entry and is invisible.

use std::collections::BTreeMap;

use localrsi_types::{
    data::{
        DISCOVERY_PERCENT, InnerFold, InnerSplit, SplitRule, TableClass, TableRef, TableSplit,
        VaultSplitSpec,
    },
    error::DataError,
    id::ContentHash,
    schema,
    swarm::SplitPreference,
    time::UnixMillis,
};

use crate::{
    names,
    ontology::{Overrides, Placement},
    reason::split as split_error,
    survey::{Link, Survey, is_key_type},
};

const DAY_MS: i64 = 86_400_000;
const MAX_HOPS: usize = 4;
/// FR-020: the accepted share of Discovery.
const SHARE: std::ops::RangeInclusive<f64> = 0.55..=0.65;
/// With fewer entities, the two sides could not both be used.
const MIN_ENTITIES: u64 = 10;

pub(crate) const fn is_static(class: &TableClass) -> bool {
    matches!(class, TableClass::Static { .. })
}

pub(crate) fn split_hash(split: &VaultSplitSpec) -> Result<ContentHash, DataError> {
    ContentHash::of_json("localrsi.split.v1", split)
        .map_err(|_| split_error("the split cannot be hashed"))
}

/// Spec `04`, section 3.4.
pub(crate) fn salt(seed: u64, dataset: ContentHash) -> String {
    let mut material = seed.to_le_bytes().to_vec();
    material.extend_from_slice(&dataset.0);
    let key = blake3::derive_key("localrsi vault split v1", &material);
    ContentHash(key).to_string()[..32].to_owned()
}

/// Class of each table, by position. `None` is hidden.
type Classes = Vec<Option<TableClass>>;

struct Cut {
    cutoff_ms: i64,
    share: f64,
}

/// The smallest UTC day boundary with at least 60% of the rows before it.
fn cut(days: &[(i64, u64)]) -> Option<Cut> {
    let total = days.iter().map(|(_, rows)| rows).sum::<u64>();
    let mut before = 0;
    for (day, rows) in days {
        before += rows;
        if before * 100 >= total * u64::from(DISCOVERY_PERCENT) {
            return Some(Cut {
                cutoff_ms: (day + 1).checked_mul(DAY_MS)?,
                share: before as f64 / total as f64,
            });
        }
    }
    None
}

pub(crate) fn propose(
    survey: &Survey,
    overrides: &Overrides,
    seed: u64,
    preference: SplitPreference,
    dataset: ContentHash,
) -> Result<VaultSplitSpec, DataError> {
    let temporal = || temporal(survey, overrides);
    let entity = || entity(survey, overrides, seed, dataset);
    let (rule, classes) = match preference {
        SplitPreference::Temporal => temporal().map(|(rule, classes, _)| (rule, classes))?,
        SplitPreference::Entity => entity()?,
        SplitPreference::Auto => match temporal() {
            Ok((rule, classes, share)) if SHARE.contains(&share) => (rule, classes),
            Ok((rule, classes, _)) => entity().unwrap_or((rule, classes)),
            Err(reason) => entity().map_err(|_| reason)?,
        },
    };
    let tables = survey.tables.iter().zip(classes);
    let tables = tables.filter_map(|(table, class)| {
        Some(TableSplit {
            table: table.schema.table.clone(),
            class: class?,
        })
    });
    Ok(VaultSplitSpec {
        schema_version: schema::VAULT_SPLIT,
        seed,
        rule,
        tables: tables.collect(),
    })
}

/// The proposed split keeps the operator's columns (`11b`, P2-H1): a pinned group alone is the
/// entity column of an entity split, and a pinned time is the column of a temporal split. With
/// both, every divided table is split by that time and has the group, so that
/// [`crate::isolate`] can keep each entity on one side of the cutoff.
pub(crate) fn check_pins(
    survey: &Survey,
    split: &VaultSplitSpec,
    pins: &crate::fabric::SplitPins,
) -> Result<(), DataError> {
    let keyed = |column: &str, entity: bool| {
        split.tables.iter().any(|entry| match &entry.class {
            TableClass::Entity { column: c } => entity && c == column,
            TableClass::Temporal { column: c } => !entity && c == column,
            _ => false,
        })
    };
    match (&pins.group, &pins.time) {
        (Some(group), Some(time)) => {
            if !matches!(split.rule, SplitRule::Temporal { .. }) || !keyed(time, false) {
                return Err(split_error(format!(
                    "no split keeps each `{group}` on one side of a cutoff in `{time}`: the time \
                     must be on most rows and on more than a few days"
                )));
            }
            let mut key = None;
            for entry in split.tables.iter().filter(|e| !is_static(&e.class)) {
                let table = survey.position(&entry.table).map(|at| &survey.tables[at]);
                let grouped = table.is_some_and(|table| table.column_type(group).is_some());
                let timed =
                    matches!(&entry.class, TableClass::Temporal { column } if column == time);
                if !grouped || !timed {
                    return Err(split_error(both_needed(&entry.table, group, time)));
                }
                // Entities are matched across tables, so the values have to compare as they are.
                let this = table.and_then(|table| table.column_type(group));
                if *key.get_or_insert(this) != this {
                    return Err(split_error(format!(
                        "`{group}` has another type in `{}` than in the other tables, so its \
                         values cannot be matched (VLT-04)",
                        entry.table
                    )));
                }
            }
        }
        (Some(group), None) => {
            if !matches!(split.rule, SplitRule::Entity { .. }) || !keyed(group, true) {
                return Err(split_error(format!(
                    "the split cannot be made by entity `{group}`; check that it identifies at \
                     least 10 groups"
                )));
            }
        }
        (None, Some(time)) => {
            if !matches!(split.rule, SplitRule::Temporal { .. }) || !keyed(time, false) {
                return Err(split_error(format!(
                    "the split cannot be made in time by `{time}`; it needs a time on most rows \
                     and on more than a few days"
                )));
            }
        }
        (None, None) => {}
    }
    Ok(())
}

/// Why `--group` and `--time` cannot hold together for `table`.
pub(crate) fn both_needed(table: &TableRef, group: &str, time: &str) -> String {
    format!(
        "--group and --time together keep each entity on one side of a cutoff in time, which needs \
         `{group}` and `{time}` in every table; `{table}` lacks one of them. Join them into one \
         table, or use one of the flags"
    )
}

fn temporal(
    survey: &Survey,
    overrides: &Overrides,
) -> Result<(SplitRule, Classes, f64), DataError> {
    let anchor = survey.anchor.as_ref();
    let anchor = anchor.ok_or_else(|| {
        split_error("no table has a native time column for events; use an entity split")
    })?;
    let cut = cut(&anchor.days).ok_or_else(|| split_error("the event table is empty"))?;
    if cut.cutoff_ms > anchor.upper_ms {
        return Err(split_error(
            "all events are on too few days for a temporal split",
        ));
    }
    let mut classes = pinned(survey, overrides, |placement| match placement {
        Placement::Temporal { column } => Some(TableClass::Temporal {
            column: column.clone(),
        }),
        _ => None,
    })?;
    for (class, table) in classes.iter_mut().zip(&survey.tables) {
        if let (Slot::Open, Some(column)) = (&*class, &table.event_time) {
            *class = Slot::Set(TableClass::Temporal {
                column: column.clone(),
            });
        }
    }
    let rule = SplitRule::Temporal {
        cutoff: UnixMillis(cut.cutoff_ms),
        upper: UnixMillis(anchor.upper_ms),
        embargo_ms: overrides.embargo_ms,
    };
    Ok((rule, finish(survey, classes), cut.share))
}

enum Slot {
    Open,
    Set(TableClass),
    Hidden,
}

/// Classes from the ontology file. `own` translates the kind that belongs to the policy.
fn pinned(
    survey: &Survey,
    overrides: &Overrides,
    own: impl Fn(&Placement) -> Option<TableClass>,
) -> Result<Vec<Slot>, DataError> {
    survey
        .tables
        .iter()
        .map(|table| {
            let Some(placement) = overrides.placements.get(&table.schema.table) else {
                return Ok(Slot::Open);
            };
            Ok(match placement {
                Placement::Hidden => Slot::Hidden,
                Placement::Static { reason } => Slot::Set(TableClass::Static {
                    reason: reason.clone(),
                }),
                Placement::Inherits {
                    columns,
                    parent,
                    parent_columns,
                } => Slot::Set(TableClass::Inherits {
                    columns: columns.clone(),
                    parent: parent.clone(),
                    parent_columns: parent_columns.clone(),
                }),
                // A class of the other policy says nothing about this one.
                other => own(other).map_or(Slot::Open, Slot::Set),
            })
        })
        .collect()
}

/// Spreads classes along foreign keys, then decides about reference tables.
fn finish(survey: &Survey, slots: Vec<Slot>) -> Classes {
    let mut hidden = vec![false; slots.len()];
    let mut classes = slots
        .into_iter()
        .zip(&mut hidden)
        .map(|(slot, hidden)| match slot {
            Slot::Open => None,
            Slot::Set(class) => Some(class),
            Slot::Hidden => {
                *hidden = true;
                None
            }
        })
        .collect::<Classes>();
    // Each round adds the tables that are one hop further from a key.
    for _ in 0..MAX_HOPS {
        let mut next = Vec::new();
        for link in &survey.links {
            let placed = matches!(&classes[link.to], Some(class) if !is_static(class));
            let open = classes[link.from].is_none() && !hidden[link.from];
            let first = !next.iter().any(|(from, _)| *from == link.from);
            if placed && open && first && link.from != link.to {
                next.push((link.from, inherits(survey, link)));
            }
        }
        if next.is_empty() {
            break;
        }
        for (from, class) in next {
            classes[from] = Some(class);
        }
    }
    for at in 0..classes.len() {
        if classes[at].is_none() && !hidden[at] && looks_static(survey, at) {
            classes[at] = Some(TableClass::Static {
                reason: "inferred: other tables refer to it, and it has no time, no entity and \
                         no column that looks updated"
                    .to_owned(),
            });
        }
    }
    // A chain that is too long, or that ends at a table that was hidden.
    for at in 0..classes.len() {
        if !anchored(survey, &classes, at) {
            classes[at] = None;
        }
    }
    classes
}

fn inherits(survey: &Survey, link: &Link) -> TableClass {
    TableClass::Inherits {
        columns: link.from_columns.clone(),
        parent: survey.tables[link.to].schema.table.clone(),
        parent_columns: link.to_columns.clone(),
    }
}

fn anchored(survey: &Survey, classes: &Classes, start: usize) -> bool {
    let mut at = start;
    for _ in 0..=MAX_HOPS {
        match &classes[at] {
            None => return at == start,
            Some(TableClass::Inherits { parent, .. }) => match survey.position(parent) {
                Some(parent) => at = parent,
                None => return false,
            },
            Some(TableClass::Static { .. }) => return at == start,
            Some(_) => return true,
        }
    }
    false
}

/// FR-021. Mutable columns reveal the future, so such a table stays hidden until the operator
/// has classified it.
fn looks_static(survey: &Survey, at: usize) -> bool {
    let table = &survey.tables[at];
    let referenced = survey
        .links
        .iter()
        .any(|link| link.to == at && link.from != at);
    let mut columns = table.schema.columns.iter();
    referenced
        && table.event_time.is_none()
        && !columns.any(|column| names::is_mutable_on_parent(&column.name))
}

/// Columns that identify the same kind of thing.
struct Domain {
    name: String,
    columns: BTreeMap<usize, String>,
    distinct: u64,
}

fn domains(survey: &Survey) -> Vec<Domain> {
    let mut found = Vec::new();
    let usable = |table: usize, column: &str| {
        survey.tables[table]
            .column_type(column)
            .is_some_and(is_key_type)
    };
    let mut linked = Vec::new();
    for (root, table) in survey.tables.iter().enumerate() {
        let Some(key) = table.single_key().filter(|key| usable(root, key)) else {
            continue;
        };
        let mut columns = BTreeMap::from([(root, key.to_owned())]);
        for link in &survey.links {
            if link.to == root
                && link.to_columns == [key]
                && let [column] = link.from_columns.as_slice()
                && usable(link.from, column)
            {
                // With a buyer and a seller, the first one counts.
                columns.entry(link.from).or_insert_with(|| column.clone());
                linked.push((link.from, column.clone()));
            }
        }
        let distinct = table.keys.get(key).map_or(0, |facts| facts.distinct);
        found.push(Domain {
            name: table.schema.table.name.clone(),
            columns,
            distinct,
        });
    }
    // Keys of things that have no table of their own.
    let mut loose = BTreeMap::<String, Domain>::new();
    for (at, table) in survey.tables.iter().enumerate() {
        for (column, facts) in &table.keys {
            let own = table.single_key() == Some(column.as_str());
            let known = linked
                .iter()
                .any(|(from, name)| *from == at && name == column);
            if own || known || !names::is_key(column) {
                continue;
            }
            let name = names::words(column).join("_");
            let domain = loose.entry(name.clone()).or_insert(Domain {
                name,
                columns: BTreeMap::new(),
                distinct: 0,
            });
            domain.columns.insert(at, column.clone());
            domain.distinct = domain.distinct.max(facts.distinct);
        }
    }
    found.extend(loose.into_values());
    found
}

fn entity(
    survey: &Survey,
    overrides: &Overrides,
    seed: u64,
    dataset: ContentHash,
) -> Result<(SplitRule, Classes), DataError> {
    let place = |domain: &Domain| -> Result<Classes, DataError> {
        let mut slots = pinned(survey, overrides, |placement| match placement {
            Placement::Entity { column } => Some(TableClass::Entity {
                column: column.clone(),
            }),
            _ => None,
        })?;
        for (at, column) in &domain.columns {
            if matches!(slots[*at], Slot::Open) {
                slots[*at] = Slot::Set(TableClass::Entity {
                    column: column.clone(),
                });
            }
        }
        Ok(finish(survey, slots))
    };
    let total = survey
        .tables
        .iter()
        .map(|table| table.rows)
        .sum::<u64>()
        .max(1);
    let mut best: Option<((bool, u64, u64), Classes)> = None;
    let mut candidates = domains(survey);
    let primary = overrides.primary_entity.as_ref();
    if let Some(primary) = primary {
        let root = survey.position(primary);
        candidates.retain(|domain| {
            root.is_some_and(|root| {
                domain.name == primary.name && domain.columns.contains_key(&root)
            })
        });
    }
    let by_hand = overrides.placements.values();
    let by_hand = by_hand
        .filter(|place| matches!(place, Placement::Entity { .. }))
        .count()
        > 0;
    if by_hand {
        candidates = vec![Domain {
            name: String::new(),
            columns: BTreeMap::new(),
            distinct: u64::MAX,
        }];
    }
    for domain in candidates {
        if domain.distinct < MIN_ENTITIES {
            continue;
        }
        let classes = place(&domain)?;
        let placed = classes.iter().zip(&survey.tables);
        let placed = placed.filter(|(class, _)| class.as_ref().is_some_and(|c| !is_static(c)));
        let covered = placed.map(|(_, table)| table.rows).sum::<u64>();
        // In percent, so that a few rows more do not outweigh the number of entities.
        let covered = covered.saturating_mul(100) / total;
        let subject = names::is_subject(&domain.name) && covered >= 50;
        let score = (subject, covered, domain.distinct);
        if best.as_ref().is_none_or(|(old, _)| score > *old) {
            best = Some((score, classes));
        }
    }
    let (_, classes) = best.ok_or_else(|| {
        split_error(
            "no column identifies at least 10 entities; name the entity in the ontology file",
        )
    })?;
    for (class, table) in classes.iter().zip(&survey.tables) {
        if let Some(TableClass::Entity { column }) = class
            && table.keys.get(column).is_some_and(|facts| facts.collides)
        {
            return Err(split_error(format!(
                "values of {}.{column} differ only by case or spaces, so one entity could be on \
                 both sides; normalize them first",
                table.schema.table
            )));
        }
    }
    let rule = SplitRule::Entity {
        salt: salt(seed, dataset),
    };
    Ok((rule, classes))
}

/// VLT-05: columns that a temporal split must withhold, because they were computed or changed
/// after the row was created.
pub(crate) fn withheld_by_split(
    survey: &Survey,
    split: &VaultSplitSpec,
) -> Vec<(TableRef, String)> {
    if matches!(split.rule, SplitRule::Entity { .. }) {
        return Vec::new();
    }
    let temporal = |at: usize| {
        let table = &survey.tables[at].schema.table;
        let mut entries = split.tables.iter();
        entries.any(|entry| {
            entry.table == *table && matches!(entry.class, TableClass::Temporal { .. })
        })
    };
    let mut withheld = Vec::new();
    for (at, table) in survey.tables.iter().enumerate() {
        let parent = temporal(at)
            && survey
                .links
                .iter()
                .any(|link| link.to == at && link.from != at && temporal(link.from));
        for column in &table.schema.columns {
            let name = &column.name;
            let key = table.keys.contains_key(name) && names::is_key(name);
            let used = table.event_time.as_ref() == Some(name) || key;
            let mutable = names::is_mutable(name) || (parent && names::is_mutable_on_parent(name));
            if mutable && !used {
                withheld.push((table.schema.table.clone(), name.clone()));
            }
        }
    }
    withheld
}

/// Four inner folds (spec `05`, section 9.6).
pub(crate) fn inner_split(
    survey: &Survey,
    split: &VaultSplitSpec,
) -> Result<InnerSplit, DataError> {
    let folds = match &split.rule {
        SplitRule::Entity { .. } => [(0, 15), (15, 30), (30, 45), (45, DISCOVERY_PERCENT)]
            .map(|(low, high)| InnerFold::Entity { low, high })
            .to_vec(),
        SplitRule::Temporal {
            cutoff, embargo_ms, ..
        } => {
            let embargo = i64::try_from(*embargo_ms)
                .map_err(|_| split_error("the embargo is out of range"))?;
            let end = cutoff.0.saturating_sub(embargo);
            let anchor = survey.anchor.as_ref();
            let days = anchor.map_or(&[][..], |anchor| &anchor.days);
            forward_chaining(days, end, embargo)?
        }
    };
    Ok(InnerSplit {
        schema_version: schema::INNER_SPLIT,
        split_hash: split_hash(split)?,
        folds,
    })
}

/// Cuts Discovery into five blocks. Fold `f` fits on the first `f + 1` and scores the next one.
fn forward_chaining(
    days: &[(i64, u64)],
    end: i64,
    embargo: i64,
) -> Result<Vec<InnerFold>, DataError> {
    let inside = days.iter().filter(|(day, _)| (day + 1) * DAY_MS <= end);
    let inside = inside.copied().collect::<Vec<_>>();
    let start = inside.first().map_or(end, |(day, _)| day * DAY_MS);
    let total = inside.iter().map(|(_, rows)| rows).sum::<u64>();
    // Ends of the first four blocks, each with a fifth of the rows.
    let mut ends = Vec::new();
    let mut before = 0;
    for (day, rows) in &inside {
        before += rows;
        while ends.len() < 4 && before * 5 >= total * (ends.len() as u64 + 1) {
            ends.push((day + 1) * DAY_MS);
        }
    }
    ends.push(end);
    let rising = |ends: &[i64]| ends.windows(2).all(|pair| pair[1] > pair[0]);
    if ends.len() != 5 || !rising(&ends) || ends[0] <= start {
        // A few busy days: blocks of equal length.
        let step = (end - start) / 5;
        ends = (1..=4)
            .map(|block| start + block * step)
            .chain([end])
            .collect();
    }
    if !rising(&ends) || ends[0] - embargo <= start {
        return Err(split_error("Discovery is too short for four inner folds"));
    }
    let folds = ends.windows(2).map(|pair| InnerFold::Temporal {
        fit_before: UnixMillis(pair[0] - embargo),
        from: UnixMillis(pair[0]),
        until: UnixMillis(pair[1]),
    });
    Ok(folds.collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cutoff_is_the_first_day_boundary_with_60_percent() {
        let days = (0..10).map(|day| (day, 10)).collect::<Vec<_>>();
        let cut = cut(&days).unwrap();
        assert_eq!((cut.cutoff_ms, cut.share), (6 * DAY_MS, 0.6));
        assert!(super::cut(&[]).is_none());
        // One busy day pushes the share up.
        let cut = super::cut(&[(0, 1), (1, 98), (2, 1)]).unwrap();
        assert_eq!((cut.cutoff_ms, cut.share), (2 * DAY_MS, 0.99));
    }

    #[test]
    fn the_salt_depends_on_seed_and_dataset() {
        let (a, b) = (ContentHash([1; 32]), ContentHash([2; 32]));
        assert_eq!(salt(7, a).len(), 32);
        assert_eq!(salt(7, a), salt(7, a));
        assert_ne!(salt(7, a), salt(8, a));
        assert_ne!(salt(7, a), salt(7, b));
    }

    #[test]
    fn inner_folds_stay_inside_discovery_and_respect_the_embargo() {
        let days = (0..100i64)
            .map(|day| (day, 1 + day.unsigned_abs() % 3))
            .collect::<Vec<_>>();
        for embargo in [0, 3 * DAY_MS] {
            let end = 60 * DAY_MS - embargo;
            let folds = forward_chaining(&days, end, embargo).unwrap();
            assert_eq!(folds.len(), 4);
            let mut previous = 0;
            for fold in folds {
                let InnerFold::Temporal {
                    fit_before,
                    from,
                    until,
                } = fold
                else {
                    panic!("temporal fold expected");
                };
                assert_eq!(from.0 - fit_before.0, embargo);
                assert!(fit_before.0 > 0 && from.0 >= previous && until > from);
                assert!(until.0 <= end);
                previous = until.0;
            }
            assert_eq!(previous, end);
        }
        assert!(forward_chaining(&[(5, 9)], 6 * DAY_MS, DAY_MS).is_err());
        assert!(forward_chaining(&[], 0, 0).is_err());
    }
}
