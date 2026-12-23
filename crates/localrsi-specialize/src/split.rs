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
    /// `None` for a row without a usable label, group or time.
    pub parts: Vec<Option<Part>>,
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

/// Blocks in time order. Equal times stay together, and a cluster goes where its latest row goes,
/// so no fit row is newer than a later part.
fn temporal(
    scope: Scope,
    units: &BTreeMap<usize, Vec<usize>>,
    times: &[Option<f64>],
) -> HashMap<usize, Part> {
    let mut latest: Vec<(f64, usize, usize)> = units
        .iter()
        .map(|(root, rows)| {
            let last = rows
                .iter()
                .filter_map(|row| times[*row])
                .fold(f64::NEG_INFINITY, f64::max);
            (last, *root, rows.len())
        })
        .collect();
    latest.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let rows: u64 = latest.iter().map(|(_, _, n)| *n as u64).sum();
    let shares = scope.shares();
    let (mut out, mut seen, mut part, mut limit) = (HashMap::new(), 0u64, 0, shares[0].1);
    let mut previous = f64::NEG_INFINITY;
    for (time, root, size) in latest {
        while seen * 1000 >= rows * limit && time > previous && part + 1 < shares.len() {
            part += 1;
            limit += shares[part].1;
        }
        out.insert(root, shares[part].0);
        seen += size as u64;
        previous = time;
    }
    out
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

/// Removes the units of a part whose latest time is less than `gap` before the first time of a
/// later part, so that no lag reaches across a boundary (`11b`, P2-M7).
fn purged(
    mut assigned: HashMap<usize, Part>,
    units: &BTreeMap<usize, Vec<usize>>,
    times: &[Option<f64>],
    gap: f64,
) -> HashMap<usize, Part> {
    let latest = |root: &usize| {
        units[root]
            .iter()
            .filter_map(|row| times[*row])
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let mut starts: BTreeMap<Part, f64> = BTreeMap::new();
    for (root, part) in &assigned {
        let at = latest(root);
        let start = starts.entry(*part).or_insert(at);
        *start = start.min(at);
    }
    assigned.retain(|root, part| {
        let at = latest(root);
        !starts
            .iter()
            .any(|(other, start)| other > part && at < *start && *start - at <= gap)
    });
    assigned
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
    let assigned = match input.times {
        Some(times) if series => {
            let gap = step(&units, input.groups, times);
            purged(temporal(input.scope, &units, times), &units, times, gap)
        }
        Some(times) => temporal(input.scope, &units, times),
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
        return Err(insufficient(
            "a split into Fit, Calibration and Validation without shared entities",
            input.scope.shares().len() as u64,
            units.len() as u64,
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
    Ok(Split { parts, sizes, hash })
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
