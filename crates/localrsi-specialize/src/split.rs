//! Split discipline (SP-04): the Vault keeps 40%, the rest is Fit 60%, Calibration 20% and
//! Validation 20%. Entities, exact duplicates and near-duplicates are assigned as a whole.

use std::collections::{BTreeMap, HashMap, HashSet};

use localrsi_types::{error::SwarmError, id::ContentHash, specialize::SplitSizes};

use crate::math::insufficient;

/// Where a labelled row goes. `Vault` appears only in the plan of a whole file: the rows
/// themselves are sealed by the data plane before this crate sees any.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub(crate) enum Part {
    Fit,
    Validation,
    Calibration,
    Vault,
}

/// Which rows were handed in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Scope {
    /// The whole file, before sealing: all four parts.
    WholeFile,
    /// Discovery rows only. The sealed Vault has this many rows.
    Development { vault_rows: u64 },
}

impl Scope {
    /// Parts in time order, with their share in thousandths. Calibration is the most recent block
    /// before the Vault (CP-07).
    fn shares(self) -> &'static [(Part, u64)] {
        match self {
            Self::WholeFile => &[
                (Part::Fit, 360),
                (Part::Validation, 120),
                (Part::Calibration, 120),
                (Part::Vault, 400),
            ],
            Self::Development { .. } => &[
                (Part::Fit, 600),
                (Part::Validation, 200),
                (Part::Calibration, 200),
            ],
        }
    }
}

/// Rows that a model may be fitted on. Created only by [`Split`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct FitRows(Vec<usize>);

/// Rows that choose a model. Never used to calibrate one (CP-02).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ValidationRows(Vec<usize>);

/// Rows that calibrate a chosen model, and nothing else (CP-01).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CalibrationRows(Vec<usize>);

macro_rules! rows {
    ($($name:ident),+) => {$(
        impl $name {
            pub fn rows(&self) -> &[usize] {
                &self.0
            }
        }
    )+};
}
rows!(FitRows, ValidationRows, CalibrationRows);

#[derive(Debug, Clone)]
pub(crate) struct Split {
    /// `None` for a row without a usable label, group or time, and for a row that a split in time
    /// left out ([`Split::straddling`], [`Split::purged`]).
    pub parts: Vec<Option<Part>>,
    /// Rows of units with times in more than one part.
    pub straddling: u64,
    /// Rows of units that end within the purge gap before a later part.
    pub purged: u64,
    pub sizes: SplitSizes,
    pub hash: ContentHash,
}

impl Split {
    fn select(&self, part: Part) -> Vec<usize> {
        (0..self.parts.len())
            .filter(|row| self.parts[*row] == Some(part))
            .collect()
    }

    pub fn fit(&self) -> FitRows {
        FitRows(self.select(Part::Fit))
    }

    pub fn validation(&self) -> ValidationRows {
        ValidationRows(self.select(Part::Validation))
    }

    pub fn calibration(&self) -> CalibrationRows {
        CalibrationRows(self.select(Part::Calibration))
    }
}

/// Disjoint sets with path halving.
pub(crate) struct Clusters(Vec<usize>);

impl Clusters {
    pub fn new(rows: usize) -> Self {
        Self((0..rows).collect())
    }

    pub fn find(&mut self, mut row: usize) -> usize {
        while self.0[row] != row {
            self.0[row] = self.0[self.0[row]];
            row = self.0[row];
        }
        row
    }

    /// The smaller row becomes the root, so the result does not depend on the order of calls.
    pub fn join(&mut self, a: usize, b: usize) {
        let (a, b) = (self.find(a), self.find(b));
        self.0[a.max(b)] = a.min(b);
    }
}

pub(crate) struct SplitInput<'a> {
    pub seed: u64,
    pub scope: Scope,
    pub dataset: ContentHash,
    /// Rows that can be used at all.
    pub usable: &'a [bool],
    pub clusters: Clusters,
    /// Entity of each row, when groups are declared.
    pub groups: Option<&'a [Option<u32>]>,
    /// Set for a temporal split.
    pub times: Option<&'a [Option<f64>]>,
    /// Class of each row, for stratification.
    pub classes: Option<&'a [Option<u32>]>,
    /// The groups are series of a forecast, with `times`. Every series then keeps its history:
    /// the origin rolls forward inside each group, at common time boundaries, and the last step
    /// before every boundary is purged. Series cross the development parts by design, and the
    /// Vault stays split by entity (`11b`, P2-M7).
    pub series: bool,
}

fn stratified(input: &SplitInput<'_>, units: &BTreeMap<usize, Vec<usize>>) -> HashMap<usize, Part> {
    let shares = input.scope.shares();
    let class_of = |row: usize| input.classes.and_then(|c| c[row]).unwrap_or(0) as usize;
    let classes = units
        .values()
        .flatten()
        .map(|r| class_of(*r) + 1)
        .max()
        .unwrap_or(1);
    let mut totals = vec![0.0f64; classes];
    for row in units.values().flatten() {
        totals[class_of(*row)] += 1.0;
    }
    let rows: f64 = totals.iter().sum();
    // Large units first: they are the hard ones to place. Then a seeded, content-free order.
    let mut order: Vec<(usize, [u8; 32], usize)> = units
        .iter()
        .map(|(root, members)| {
            let key = ContentHash::of_parts(
                "localrsi.split_order.v1",
                &[
                    &input.seed.to_le_bytes(),
                    &input.dataset.0,
                    &(*root as u64).to_le_bytes(),
                ],
            );
            (usize::MAX - members.len(), key.0, *root)
        })
        .collect();
    order.sort_unstable();
    let mut have = vec![(0.0f64, vec![0.0f64; classes]); shares.len()];
    let mut out = HashMap::with_capacity(units.len());
    for (_, _, root) in order {
        let members = &units[&root];
        let mut counts: BTreeMap<usize, f64> = BTreeMap::new();
        for row in members {
            *counts.entry(class_of(*row)).or_default() += 1.0;
        }
        let size = members.len() as f64;
        let mut best = (f64::NEG_INFINITY, 0);
        for (index, (_, share)) in shares.iter().enumerate() {
            let share = *share as f64 / 1000.0;
            let room = 1.0 - have[index].0 / (rows * share);
            let class_room: f64 = counts
                .iter()
                .map(|(class, n)| {
                    n / size * (1.0 - have[index].1[*class] / (totals[*class] * share))
                })
                .sum();
            if room + class_room > best.0 {
                best = (room + class_room, index);
            }
        }
        let slot = &mut have[best.1];
        slot.0 += size;
        for (class, n) in counts {
            slot.1[class] += n;
        }
        out.insert(root, shares[best.1].0);
    }
    out
}

/// First time of each part, in the order of the scope. Blocks of rows in time order; equal times
/// stay together. A part that gets no row starts at infinity.
fn boundaries(
    scope: Scope,
    units: &BTreeMap<usize, Vec<usize>>,
    times: &[Option<f64>],
) -> Vec<f64> {
    let mut order: Vec<f64> = units
        .values()
        .flatten()
        .filter_map(|row| times[*row])
        .collect();
    order.sort_by(f64::total_cmp);
    let shares = scope.shares();
    let mut starts = vec![f64::INFINITY; shares.len()];
    starts[0] = f64::NEG_INFINITY;
    let (mut part, mut limit) = (0, shares[0].1);
    let mut previous = f64::NEG_INFINITY;
    for (seen, time) in order.iter().enumerate() {
        while (seen * 1000) as u64 >= order.len() as u64 * limit
            && *time > previous
            && part + 1 < shares.len()
        {
            part += 1;
            starts[part] = *time;
            limit += shares[part].1;
        }
        previous = *time;
    }
    starts
}

/// Where a split in time puts a unit.
enum Place {
    In(Part),
    /// Its rows lie in more than one part.
    Straddles,
    /// It ends less than the gap before a later part.
    Purged,
}

/// Places a unit by its complete interval `[first, last]`, never by one of its rows (`11e`,
/// P2-M7). A unit is a set of copies, so whichever part it went to, a unit across a boundary
/// would put an old row into a later part, or a later row into an earlier one, beside its copy.
/// It is rejected. With a gap, a unit that ends too close before a boundary is purged, so that
/// no lag of a later row reaches it.
fn place(scope: Scope, starts: &[f64], gap: Option<f64>, (first, last): (f64, f64)) -> Place {
    let part_of = |time: f64| starts.iter().rposition(|start| *start <= time).unwrap_or(0);
    let part = part_of(last);
    if part_of(first) != part {
        return Place::Straddles;
    }
    let near = |start: &f64| last < *start && gap.is_some_and(|gap| *start - last <= gap);
    if starts[part + 1..].iter().any(near) {
        return Place::Purged;
    }
    Place::In(scope.shares()[part].0)
}

/// The median step between consecutive times of one series, or of all rows without groups.
fn step(
    units: &BTreeMap<usize, Vec<usize>>,
    groups: Option<&[Option<u32>]>,
    times: &[Option<f64>],
) -> f64 {
    let mut series: BTreeMap<Option<u32>, Vec<f64>> = BTreeMap::new();
    for row in units.values().flatten() {
        if let Some(at) = times[*row] {
            let group = groups.and_then(|groups| groups[*row]);
            series.entry(group).or_default().push(at);
        }
    }
    let mut steps = vec![];
    for values in series.values_mut() {
        values.sort_by(f64::total_cmp);
        steps.extend(values.windows(2).map(|w| w[1] - w[0]).filter(|d| *d > 0.0));
    }
    steps.sort_by(f64::total_cmp);
    steps.get(steps.len() / 2).copied().unwrap_or(0.0)
}

/// Number of keys that occur in more than one part.
pub(crate) fn shared(parts: &[Option<Part>], keys: &[Option<u32>]) -> u64 {
    let mut first: HashMap<u32, Part> = HashMap::new();
    let mut crossing: HashSet<u32> = HashSet::new();
    for (part, key) in parts.iter().zip(keys) {
        if let (Some(part), Some(key)) = (part, key)
            && *first.entry(*key).or_insert(*part) != *part
        {
            crossing.insert(*key);
        }
    }
    crossing.len() as u64
}

pub(crate) fn split(mut input: SplitInput<'_>) -> Result<Split, SwarmError> {
    let rows = input.usable.len();
    let series = input.series && input.times.is_some();
    if let Some(groups) = input.groups.filter(|_| !series) {
        let mut first: HashMap<u32, usize> = HashMap::new();
        for row in (0..rows).filter(|row| input.usable[*row]) {
            if let Some(group) = groups[row] {
                let root = *first.entry(group).or_insert(row);
                input.clusters.join(root, row);
            }
        }
    }
    let mut units: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for row in (0..rows).filter(|row| input.usable[*row]) {
        units.entry(input.clusters.find(row)).or_default().push(row);
    }
    let (mut straddling, mut purged) = (0, 0);
    let assigned = match input.times {
        Some(times) => {
            let starts = boundaries(input.scope, &units, times);
            let gap = series.then(|| step(&units, input.groups, times));
            let mut assigned = HashMap::with_capacity(units.len());
            for (root, members) in &units {
                let own = members.iter().filter_map(|row| times[*row]);
                let span = own.fold((f64::INFINITY, f64::NEG_INFINITY), |(first, last), at| {
                    (first.min(at), last.max(at))
                });
                match place(input.scope, &starts, gap, span) {
                    Place::In(part) => {
                        assigned.insert(*root, part);
                    }
                    Place::Straddles => straddling += members.len() as u64,
                    Place::Purged => purged += members.len() as u64,
                }
            }
            assigned
        }
        None => stratified(&input, &units),
    };
    let mut parts = vec![None; rows];
    for (root, members) in &units {
        for row in members {
            parts[*row] = assigned.get(root).copied();
        }
    }
    let count = |part| parts.iter().filter(|p| **p == Some(part)).count() as u64;
    let sizes = SplitSizes {
        fit_rows: count(Part::Fit),
        calibration_rows: count(Part::Calibration),
        validation_rows: count(Part::Validation),
        vault_rows: match input.scope {
            Scope::WholeFile => count(Part::Vault),
            Scope::Development { vault_rows } => vault_rows,
        },
        groups_shared: input.groups.map_or(0, |groups| shared(&parts, groups)),
    };
    if [
        sizes.fit_rows,
        sizes.calibration_rows,
        sizes.validation_rows,
    ]
    .contains(&0)
    {
        let what = if straddling > 0 {
            "a split in time into Fit, Calibration and Validation, without rows whose copies lie \
             on both sides of a boundary"
        } else {
            "a split into Fit, Calibration and Validation without shared entities"
        };
        return Err(insufficient(
            what,
            input.scope.shares().len() as u64,
            assigned.len() as u64,
        ));
    }
    let tags: Vec<u8> = parts
        .iter()
        .map(|part| part.map_or(255, |p| p as u8))
        .collect();
    let hash = ContentHash::of_parts(
        "localrsi.specialize_split.v1",
        &[&input.seed.to_le_bytes(), &input.dataset.0, &tags],
    );
    Ok(Split {
        parts,
        straddling,
        purged,
        sizes,
        hash,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use proptest::prelude::*;

    use super::*;

    fn input<'a>(rows: usize, usable: &'a [bool], scope: Scope) -> SplitInput<'a> {
        SplitInput {
            seed: 7,
            scope,
            dataset: ContentHash::of_parts("test", &[]),
            usable,
            clusters: Clusters::new(rows),
            groups: None,
            times: None,
            classes: None,
            series: false,
        }
    }

    /// P2-M7: a forecast with groups rolls the origin forward inside every series. Each series
    /// has Fit history before Validation, no Fit row is newer than a later part, and the step
    /// before each boundary is purged.
    #[test]
    fn p2_m7_series_keep_their_history_and_a_purge_gap() {
        let (shops, days) = (12u32, 100usize);
        let rows = shops as usize * days;
        let usable = vec![true; rows];
        let groups: Vec<Option<u32>> = (0..rows).map(|r| Some((r / days) as u32)).collect();
        let times: Vec<Option<f64>> = (0..rows).map(|r| Some((r % days) as f64)).collect();
        let split = split(SplitInput {
            groups: Some(&groups),
            times: Some(&times),
            series: true,
            ..input(rows, &usable, Scope::Development { vault_rows: 0 })
        })
        .unwrap();
        let day_of = |part: Part| {
            let rows = (0..rows).filter(|r| split.parts[*r] == Some(part));
            rows.map(|r| times[r].unwrap() as u64)
                .collect::<BTreeSet<_>>()
        };
        let (fit, validation, calibration) = (
            day_of(Part::Fit),
            day_of(Part::Validation),
            day_of(Part::Calibration),
        );
        let (fit_end, validation_start) = (*fit.last().unwrap(), *validation.first().unwrap());
        let (validation_end, calibration_start) =
            (*validation.last().unwrap(), *calibration.first().unwrap());
        // One step of one day is purged before each boundary.
        assert_eq!(validation_start - fit_end, 2, "{fit:?} {validation:?}");
        assert_eq!(calibration_start - validation_end, 2);
        // Every shop is in every part: each series has its own history.
        for part in [Part::Fit, Part::Validation, Part::Calibration] {
            let shops_in = (0..rows)
                .filter(|r| split.parts[*r] == Some(part))
                .map(|r| groups[r])
                .collect::<BTreeSet<_>>();
            assert_eq!(shops_in.len(), shops as usize);
        }
        assert_eq!(split.sizes.groups_shared, u64::from(shops));
        // Before, groups won over time: every shop in one part, so Validation shops had no Fit
        // history at all.
        let whole = split_of(&groups, &usable);
        assert_eq!(whole.sizes.groups_shared, 0);
    }

    /// The counterexample of `11e` on P2-M7: copies on days 1 and 100 are one unit. Placed by its
    /// latest day it entered a later part and took day 1 with it, while day 50 stayed in Fit.
    #[test]
    fn p2_m7_a_unit_across_a_time_boundary_is_rejected_whole() {
        let days = 120usize;
        let usable = vec![true; days];
        let times: Vec<Option<f64>> = (0..days).map(|r| Some(r as f64)).collect();
        for series in [false, true] {
            for scope in [Scope::WholeFile, Scope::Development { vault_rows: 0 }] {
                let mut request = input(days, &usable, scope);
                request.clusters.join(1, 100);
                request.times = Some(&times);
                request.series = series;
                let split = split(request).unwrap();
                assert_eq!((split.parts[1], split.parts[100]), (None, None));
                assert_eq!(split.straddling, 2);
                // Whatever is left is in time order, without exception.
                let mut end = f64::NEG_INFINITY;
                for (part, _) in scope.shares() {
                    let of: Vec<f64> = (0..days)
                        .filter(|r| split.parts[*r] == Some(*part))
                        .filter_map(|r| times[r])
                        .collect();
                    let first = of.iter().copied().fold(f64::INFINITY, f64::min);
                    assert!(end < first, "{part:?} starts at {first}, after {end}");
                    end = of.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                }
                assert_eq!(split.parts[50].is_some(), split.parts[51].is_some());
            }
        }
    }

    /// Copies that lie in one block stay together there, and a unit is purged as a whole when its
    /// last row, not its first, comes too close to the next part.
    #[test]
    fn p2_m7_the_purge_uses_the_whole_interval_of_a_unit() {
        let days = 100usize;
        let usable = vec![true; days];
        let times: Vec<Option<f64>> = (0..days).map(|r| Some(r as f64)).collect();
        let mut request = input(days, &usable, Scope::Development { vault_rows: 0 });
        request.clusters.join(3, 59);
        request.clusters.join(5, 40);
        request.times = Some(&times);
        request.series = true;
        let split = split(request).unwrap();
        // Validation starts on day 60, so day 59 is within one step of it.
        assert_eq!(split.parts[60], Some(Part::Validation));
        assert_eq!((split.parts[3], split.parts[59]), (None, None));
        assert_eq!(split.parts[5], Some(Part::Fit));
        assert_eq!(split.parts[40], Some(Part::Fit));
        assert_eq!((split.straddling, split.purged), (0, 3));
    }

    fn split_of(groups: &[Option<u32>], usable: &[bool]) -> Split {
        split(SplitInput {
            groups: Some(groups),
            ..input(groups.len(), usable, Scope::Development { vault_rows: 0 })
        })
        .unwrap()
    }

    #[test]
    fn sp04_shares_are_40_and_60_20_20() {
        let usable = vec![true; 10_000];
        let whole = split(input(10_000, &usable, Scope::WholeFile))
            .unwrap()
            .sizes;
        assert_eq!(
            [
                whole.fit_rows,
                whole.calibration_rows,
                whole.validation_rows,
                whole.vault_rows
            ],
            [3_600, 1_200, 1_200, 4_000]
        );
        let scope = Scope::Development { vault_rows: 9 };
        let development = split(input(10_000, &usable, scope)).unwrap().sizes;
        assert_eq!(
            [
                development.fit_rows,
                development.calibration_rows,
                development.validation_rows
            ],
            [6_000, 2_000, 2_000]
        );
        assert_eq!(development.vault_rows, 9);
    }

    #[test]
    fn fr063_strata_keep_a_rare_class_in_every_part() {
        let usable = vec![true; 2_000];
        let classes: Vec<Option<u32>> = (0..2_000).map(|i| Some(u32::from(i % 20 == 0))).collect();
        let mut request = input(2_000, &usable, Scope::WholeFile);
        request.classes = Some(&classes);
        let split = split(request).unwrap();
        for (part, wanted) in [
            (Part::Fit, 36),
            (Part::Calibration, 12),
            (Part::Validation, 12),
        ] {
            let rare = (0..2_000)
                .filter(|r| split.parts[*r] == Some(part) && classes[*r] == Some(1))
                .count();
            assert!(rare.abs_diff(wanted) <= 1, "{part:?} has {rare}");
        }
    }

    #[test]
    fn temporal_parts_are_ordered_and_equal_times_stay_together() {
        let usable = vec![true; 1_000];
        let times: Vec<Option<f64>> = (0..1_000)
            .map(|i| Some(f64::from((i * 7 % 1_000) / 9)))
            .collect();
        let mut request = input(1_000, &usable, Scope::Development { vault_rows: 0 });
        request.times = Some(&times);
        let split = split(request).unwrap();
        let range = |part| {
            let of: Vec<f64> = (0..1_000)
                .filter(|r| split.parts[*r] == Some(part))
                .filter_map(|r| times[r])
                .collect();
            (
                of.iter().copied().fold(f64::MAX, f64::min),
                of.iter().copied().fold(f64::MIN, f64::max),
            )
        };
        let (fit, validation, calibration) = (
            range(Part::Fit),
            range(Part::Validation),
            range(Part::Calibration),
        );
        assert!(fit.1 < validation.0 && validation.1 < calibration.0);
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(64))]

        /// FR-063: whatever the groups and duplicate links, nothing is shared.
        #[test]
        fn fr063_no_group_and_no_cluster_is_ever_shared(
            seed: u64,
            groups in prop::collection::vec(prop::option::of(0u32..40), 60..400),
            links in prop::collection::vec((0usize..60, 0usize..60), 0..20),
            temporal: bool,
        ) {
            let rows = groups.len();
            let usable: Vec<bool> = groups.iter().map(Option::is_some).collect();
            let times: Vec<Option<f64>> = (0..rows).map(|r| Some((r / 3) as f64)).collect();
            let mut clusters = Clusters::new(rows);
            for (a, b) in links.iter().filter(|(a, b)| usable[*a] && usable[*b]) {
                clusters.join(*a, *b);
            }
            let request = SplitInput {
                seed,
                scope: Scope::WholeFile,
                dataset: ContentHash::of_parts("test", &[]),
                usable: &usable,
                clusters,
                groups: Some(&groups),
                times: temporal.then_some(times.as_slice()),
                classes: None,
                series: false,
            };
            if let Ok(split) = split(request) {
                if temporal {
                    // P2-M7: no row of a part is newer than a row of a later part.
                    for (a, first) in split.parts.iter().enumerate() {
                        for (b, second) in split.parts.iter().enumerate() {
                            let (Some(first), Some(second)) = (first, second) else {
                                continue;
                            };
                            let order = Scope::WholeFile.shares();
                            let at = |part| order.iter().position(|(p, _)| *p == part);
                            if at(*first) < at(*second) {
                                prop_assert!(times[a] < times[b], "{} {}", a, b);
                            }
                        }
                    }
                }
                prop_assert_eq!(split.sizes.groups_shared, 0);
                prop_assert_eq!(shared(&split.parts, &groups), 0);
                for (a, b) in links.iter().filter(|(a, b)| usable[*a] && usable[*b]) {
                    prop_assert_eq!(split.parts[*a], split.parts[*b]);
                }
                let mut all = split.fit().0;
                all.extend(split.calibration().0);
                all.extend(split.validation().0);
                let unique: HashSet<usize> = all.iter().copied().collect();
                prop_assert_eq!(unique.len(), all.len());
            }
        }
    }
}
