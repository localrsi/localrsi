//! FB-1: outages, null spikes, duplicate loads, unit breaks, outcomes that are still to come, and
//! rates that moved with their denominator.

use std::collections::{BTreeMap, BTreeSet};

use localrsi_types::{error::VerifyError, verify::*};

use super::{
    Finding,
    evidence::{Cell, Exposure, Frame, Levels, cells, contrast},
    is_volume,
    plan::{INCIDENT_ROWS, INCIDENT_SHARE, REFERENCE_KEY},
    repeat::{Answer, repeat},
};
use crate::math::ln_normal_sf;

/// Comparable partitions per baseline.
const COMPARABLE: usize = 8;
const DAY_SECONDS: i64 = 86_400;
const LN_P_05: f64 = -2.995_732_273_553_991;
const LN_P_1E6: f64 = -13.815_510_557_964_274;

/// One exposure level in one partition.
#[derive(Debug, Clone, Copy, Default)]
struct Partition {
    rows: f64,
    keys: f64,
    missing_feature: f64,
    outcome: Cell,
}

impl Partition {
    fn add(&mut self, other: Self) {
        self.rows += other.rows;
        self.keys += other.keys;
        self.missing_feature += other.missing_feature;
        self.outcome.add(other.outcome);
    }
}

type Series = BTreeMap<i64, Partition>;

/// Everything FB-1 and the shifted windows of FB-5 need.
pub(super) struct History {
    unit: Unit,
    levels: BTreeMap<Levels, Series>,
    total: Series,
    /// Every partition of the range, also those without rows.
    calendar: Vec<i64>,
    /// The claim's window in partitions, half open, if the data has partitions before it.
    window: Option<(i64, i64)>,
}

#[derive(Debug, Clone, Copy)]
struct Unit {
    seconds: i64,
    /// Partitions between two comparable ones: a week, or one partition for weekly data.
    period: i64,
}

impl Unit {
    fn parse(name: &str) -> Option<Self> {
        let (seconds, period) = match name {
            "hour" => (3_600, 168),
            "day" => (DAY_SECONDS, 7),
            "week" => (604_800, 1),
            _ => return None,
        };
        Some(Self { seconds, period })
    }
}

impl History {
    pub(super) fn read(claim: &Claim, evidence: &EvidenceSet) -> Result<Self, VerifyError> {
        let missing = || VerifyError::MissingEvidence {
            key: "fb1.series".to_owned(),
        };
        let (name, frame) = Frame::all(evidence, "fb1.series.")
            .next()
            .ok_or_else(missing)?;
        let unit = Unit::parse(name).ok_or_else(missing)?;
        // A row without a time has no bucket; it is not a row of 1970 (P2-H4).
        let buckets = frame.optional_numbers("bucket")?;
        let (rows, keys, nulls) = (
            frame.sums("n_rows")?,
            frame.sums("n_keys")?,
            frame.sums("x_null")?,
        );
        let mut levels: BTreeMap<Levels, Series> = BTreeMap::new();
        let mut total = Series::new();
        for (i, (level, outcome)) in cells(&frame)?.into_iter().enumerate() {
            let Some(bucket) = buckets.get(i).copied().flatten() else {
                continue;
            };
            let bucket = bucket as i64;
            let partition = Partition {
                rows: rows[i],
                keys: keys[i],
                missing_feature: nulls[i],
                outcome,
            };
            let series = levels.entry(level).or_default();
            series.entry(bucket).or_default().add(partition);
            total.entry(bucket).or_default().add(partition);
        }
        let first_last = total
            .keys()
            .next()
            .copied()
            .zip(total.keys().next_back().copied());
        let calendar = first_last.map_or(Vec::new(), |(a, b)| (a..=b).take(1 << 20).collect());
        let window = claim.lineage.window.map(|(a, b)| {
            let step = unit.seconds * 1000;
            // A partition belongs to the window if any part of it does.
            (a.0.div_euclid(step), (b.0 - 1).div_euclid(step) + 1)
        });
        // On the Vault side of a temporal split the baseline is not there.
        let window = window.filter(|(start, end)| {
            let before = calendar.iter().filter(|b| *b < start).count() as i64;
            before >= 4 * unit.period.min(7) && calendar.iter().any(|b| (start..end).contains(&b))
        });
        Ok(Self {
            unit,
            levels,
            total,
            calendar,
            window,
        })
    }

    fn inside(&self, bucket: i64) -> bool {
        self.window
            .is_none_or(|(start, end)| (start..end).contains(&bucket))
    }

    /// Up to 8 partitions with the same weekday and hour: before the window if there is one,
    /// else the nearest ones.
    fn comparable(&self, bucket: i64) -> Vec<i64> {
        let (Some(first), Some(last)) = (self.calendar.first(), self.calendar.last()) else {
            return Vec::new();
        };
        let period = self.unit.period;
        let mut found: Vec<i64> = (1..=(last - first) / period)
            .flat_map(|k| [bucket - k * period, bucket + k * period])
            .filter(|b| b >= first && b <= last)
            .filter(|b| self.window.is_none_or(|(start, _)| *b < start))
            .take(COMPARABLE)
            .collect();
        found.sort_unstable();
        found
    }

    /// Totals inside and outside the window for the rows of `exposure`, without `excluded`.
    fn effect(
        &self,
        exposure: &Exposure,
        excluded: &BTreeSet<i64>,
        shift: (i64, i64),
    ) -> (Cell, Cell) {
        let (mut a, mut b) = (Cell::default(), Cell::default());
        for (level, series) in &self.levels {
            let exposed = exposure.holds(level);
            for (bucket, partition) in series {
                if excluded.contains(bucket) {
                    continue;
                }
                match self.window {
                    // Before against during, for the exposed rows only.
                    Some((start, end)) => {
                        let (start, end) = (start + shift.0, end + shift.1);
                        if exposed && (start..end).contains(bucket) {
                            a.add(partition.outcome);
                        } else if exposed && *bucket < start {
                            b.add(partition.outcome);
                        }
                    }
                    None if exposed => a.add(partition.outcome),
                    None => b.add(partition.outcome),
                }
            }
        }
        (a, b)
    }

    /// The condition whose rows show the strongest effect.
    fn strongest(&self) -> Option<(Exposure, f64)> {
        let mut candidates = Exposure::candidates(self.levels.keys());
        if self.window.is_some() {
            candidates.push(Exposure::EVERYTHING);
        } else {
            candidates.retain(|c| *c != Exposure::EVERYTHING);
        }
        candidates
            .into_iter()
            .filter_map(|exposure| {
                let (a, b) = self.effect(&exposure, &BTreeSet::new(), (0, 0));
                Some((exposure, contrast(a, b)?.t.abs()))
            })
            .reduce(|best, next| if next.1 > best.1 { next } else { best })
    }

    /// FB-5: does the sign hold when the window moves by one period at either end? A window of two
    /// days or more moves by a day even if its partitions are hours.
    /// `None` if the claim has no window.
    pub(super) fn stable_window(&self) -> Option<bool> {
        let (start, end) = self.window?;
        let day = DAY_SECONDS / self.unit.seconds;
        let step = if day > 1 && end - start >= 2 * day {
            day
        } else {
            1
        };
        let (exposure, _) = self.strongest()?;
        let sign = |shift| {
            let (a, b) = self.effect(&exposure, &BTreeSet::new(), shift);
            contrast(a, b).map(|w| w.t.signum())
        };
        let original = sign((0, 0))?;
        // A one-partition window can shrink to nothing. That variant says nothing.
        let stable = [(-1, 0), (1, 0), (0, -1), (0, 1), (1, 1), (-1, -1)]
            .into_iter()
            .filter_map(|(a, b)| sign((a * step, b * step)))
            .all(|variant| variant == original);
        Some(stable)
    }
}

/// Partitions with each kind of defect.
#[derive(Debug, Default)]
struct Flags {
    gap: BTreeSet<i64>,
    nulls: BTreeSet<i64>,
    duplicates: BTreeSet<i64>,
    cliff: BTreeSet<i64>,
    short: BTreeSet<i64>,
}

impl Flags {
    fn all(&self) -> BTreeSet<i64> {
        [
            &self.gap,
            &self.nulls,
            &self.duplicates,
            &self.cliff,
            &self.short,
        ]
        .into_iter()
        .flatten()
        .copied()
        .collect()
    }

    fn primary(&self, inside: impl Fn(i64) -> bool) -> CheckId {
        let hit = |set: &BTreeSet<i64>| set.iter().any(|b| inside(*b));
        if hit(&self.gap) {
            CheckId::MissingPartition
        } else if hit(&self.nulls) {
            CheckId::NullSpike
        } else if hit(&self.duplicates) {
            CheckId::DuplicateSurge
        } else {
            CheckId::RowCountCliff
        }
    }
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    match values.len() {
        0 => 0.0,
        n if n % 2 == 1 => values[n / 2],
        n => f64::midpoint(values[n / 2 - 1], values[n / 2]),
    }
}

/// `ln p` of the pooled two-proportion test for `a > b`.
fn ln_p_rate_above((xa, na): (f64, f64), (xb, nb): (f64, f64)) -> f64 {
    let pooled = (xa + xb) / (na + nb);
    let error = (pooled * (1.0 - pooled) * (1.0 / na + 1.0 / nb)).sqrt();
    if error > 0.0 {
        ln_normal_sf((xa / na - xb / nb) / error)
    } else {
        0.0
    }
}

fn flag(history: &History, series: &Series, flags: &mut Flags) {
    let at = |bucket: &i64| series.get(bucket).copied().unwrap_or_default();
    let last = history.calendar.last();
    let mut run = Run::default();
    for bucket in &history.calendar {
        let comparable = history.comparable(*bucket);
        if comparable.len() < 4 {
            continue;
        }
        let mut counts: Vec<f64> = comparable.iter().map(|b| at(b).rows).collect();
        let med = median(&mut counts);
        let now = at(bucket);
        // Step 5: the newest partition may still be loading.
        if Some(bucket) == last && now.rows < 0.9 * med {
            continue;
        }
        // Below 5 rows per partition no count is unusual.
        if med >= 5.0 {
            let mut distances: Vec<f64> = counts.iter().map(|c| (c - med).abs()).collect();
            let scale = (1.4826 * median(&mut distances))
                .max(med.sqrt())
                .max(0.05 * med);
            let distance = now.rows - med;
            let far = now.rows < 0.5 * med || now.rows > 2.0 * med;
            if now.rows == 0.0 && med >= 20.0 {
                flags.gap.insert(*bucket);
            } else if (distance / scale).abs() > 6.0 && far {
                flags.cliff.insert(*bucket);
            }
            if far && (run.buckets.is_empty() || distance * run.distance > 0.0) {
                run.extend(*bucket, distance, scale);
            } else {
                run.close(flags);
                if far {
                    run.extend(*bucket, distance, scale);
                }
            }
        }
        if now.rows == 0.0 {
            continue;
        }
        let mut base = Partition::default();
        for b in &comparable {
            base.add(at(b));
        }
        if base.rows == 0.0 {
            continue;
        }
        for (missing, base_missing) in [
            (now.rows - now.outcome.n, base.rows - base.outcome.n),
            (now.missing_feature, base.missing_feature),
        ] {
            let (rate, base_rate) = (missing / now.rows, base_missing / base.rows);
            if rate - base_rate > 0.10
                && rate > 3.0 * base_rate
                && ln_p_rate_above((missing, now.rows), (base_missing, base.rows)) < LN_P_1E6
            {
                flags.nulls.insert(*bucket);
            }
        }
        let duplicate = |p: &Partition| (1.0 - p.keys / p.rows).max(0.0);
        let (rate, base_rate) = (duplicate(&now), duplicate(&base));
        // Beyond the thresholds of the spec, two rows: one repeated key is not a surge.
        if rate - base_rate > 0.01 && rate > 3.0 * base_rate && now.rows - now.keys >= 2.0 {
            flags.duplicates.insert(*bucket);
        }
    }
    run.close(flags);
}

/// Consecutive partitions that all miss their baseline by a factor of two on the same side.
///
/// Below 36 rows per partition no single one can reach `|z| > 6`, because the scale is at least
/// `√med`. A week without half of its rows is still no accident, so a run is judged as a whole.
#[derive(Debug, Default)]
struct Run {
    buckets: Vec<i64>,
    distance: f64,
    variance: f64,
}

impl Run {
    fn extend(&mut self, bucket: i64, distance: f64, scale: f64) {
        self.buckets.push(bucket);
        self.distance += distance;
        self.variance += scale * scale;
    }

    fn close(&mut self, flags: &mut Flags) {
        let run = std::mem::take(self);
        if run.buckets.len() > 1 && run.distance.abs() > 6.0 * run.variance.sqrt() {
            let cliffs = run.buckets.into_iter().filter(|b| !flags.gap.contains(b));
            flags.cliff.extend(cliffs);
        }
    }
}

pub(super) fn check(claim: &Claim, evidence: &EvidenceSet) -> Result<Finding, VerifyError> {
    if claim.lineage.event_time.is_none() {
        return Ok(Finding::not_applicable(
            "The table has no event time, so it has no partitions to compare.",
        ));
    }
    for (_, frame) in Frame::all(evidence, "fb1.") {
        if frame.truncated() {
            return Ok(Finding::unresolved(
                "The partition counts were cut at the row limit.",
            ));
        }
    }
    let history = History::read(claim, evidence)?;
    let mut flags = Flags::default();
    flag(&history, &history.total, &mut flags);
    let total_gaps = flags.gap.clone();
    for series in history.levels.values() {
        flag(&history, series, &mut flags);
    }
    if is_volume(claim) {
        // One segment without rows may have left; only a partition without any was not loaded.
        let segments: Vec<i64> = flags.gap.difference(&total_gaps).copied().collect();
        flags.gap = total_gaps;
        flags.cliff.extend(segments);
    }
    // The load audit names partitions that are known to be incomplete.
    for (_, frame) in Frame::all(evidence, "fb1.manifest.") {
        let (expected, loaded) = (frame.sums("expected")?, frame.sums("loaded")?);
        for (i, bucket) in frame.optional_numbers("bucket")?.into_iter().enumerate() {
            if let Some(bucket) = bucket
                && loaded[i] < 0.99 * expected[i]
            {
                flags.short.insert(bucket as i64);
            }
        }
    }
    let known: BTreeSet<i64> = history.calendar.iter().copied().collect();
    let flagged: BTreeSet<i64> = flags.all().intersection(&known).copied().collect();
    let in_window = flagged.iter().filter(|b| history.inside(**b)).count();
    let describe = |finding: Finding| {
        finding
            .with("partitions", history.calendar.len() as f64)
            .with("flagged_partitions", flagged.len() as f64)
            .with("flagged_in_window", in_window as f64)
            .with("missing_partitions", flags.gap.len() as f64)
            .with("null_spikes", flags.nulls.len() as f64)
            .with("duplicate_surges", flags.duplicates.len() as f64)
            .with("row_count_cliffs", flags.cliff.len() as f64)
            .with("short_loads", flags.short.len() as f64)
    };
    if is_volume(claim) {
        return volume(&history, &flags, in_window, evidence).map(describe);
    }
    if let Some(finding) = denominator(&history) {
        return Ok(describe(finding));
    }
    let finding = if flagged.is_empty() {
        Finding::pass("No partition has an unusual row count, null rate or duplicate rate.")
    } else {
        without_flagged(&history, &flags, &flagged)
    };
    repaired(evidence, &flags, &flagged, finding).map(describe)
}

/// The claim's own query, without the rows of each defect that has a repair.
///
/// `finding` compares partitions by the lineage, so it misses a claim whose condition the lineage
/// cannot express, and a defect that a partition count does not show.
fn repaired(
    evidence: &EvidenceSet,
    flags: &Flags,
    flagged: &BTreeSet<i64>,
    finding: Finding,
) -> Result<Finding, VerifyError> {
    if matches!(finding.verdict, Verdict::Reject { .. }) {
        return Ok(finding);
    }
    let mut stands = BTreeSet::new();
    for (name, check, explanation) in [
        (
            "nulls",
            CheckId::NullSpike,
            "The effect goes away without the days on which unknown outcomes were stored as a value.",
        ),
        (
            "distinct",
            CheckId::DuplicateSurge,
            "The effect goes away when rows that were loaded twice count once.",
        ),
        (
            "loaded",
            CheckId::RowCountCliff,
            "The effect goes away without the days that were loaded in part.",
        ),
        (
            "mature",
            CheckId::MissingPartition,
            "The effect goes away without the newest rows, whose outcomes are still to come.",
        ),
    ] {
        let answer = repeat(evidence, "fb1", name, name == "mature")?;
        if let Answer::Fails(change) = answer {
            return Ok(Finding::reject(check, explanation).changed(Some(change)));
        }
        if answer.stands() {
            stands.insert(name);
        }
    }
    let mut finding = finding;
    // The partitions are suspicious and the lineage could not answer. The claim itself did, if
    // every one of them has a defect with a repair.
    let answered = flagged.iter().all(|b| {
        (flags.short.contains(b) && stands.contains("loaded"))
            || (flags.duplicates.contains(b)
                && stands.contains("distinct")
                && ![&flags.gap, &flags.nulls, &flags.cliff]
                    .iter()
                    .any(|other| other.contains(b)))
    });
    if matches!(finding.verdict, Verdict::Unresolved { .. }) && !flagged.is_empty() && answered {
        let metrics = finding.metrics;
        finding = Finding::pass(
            "Some partitions have a load defect, and the claim holds without their rows.",
        );
        finding.metrics = metrics;
    }
    // Last, because no other repair says anything about these values.
    if let Some(unit) = UnitBreak::find(evidence)? {
        let answer = repeat(evidence, "fb1", &format!("scaled_{}", unit.side), false)?;
        // Taking rows out only answers something if the shifted ones are out.
        let removed = unit.covered >= UnitBreak::MIN_COVERED;
        let found = match answer {
            Answer::Fails(change) if unit.corroborated => Some(
                Finding::reject(
                    CheckId::RowCountCliff,
                    "The effect goes away without a block of values that are in another unit.",
                )
                .changed(Some(change)),
            ),
            Answer::Fails(change) => Some(
                Finding::unresolved(
                    "The effect needs a few values that are a power of ten off on some days, and \
                     the data does not say whether they are real or in another unit.",
                )
                .changed(Some(change)),
            ),
            Answer::Same | Answer::Holds(_) if removed => None,
            _ => Some(Finding::unresolved(
                "A block of values is in another unit, and the claim could not be repeated \
                 without it.",
            )),
        };
        // What is refuted already stays refuted.
        let found = found.filter(|_| !matches!(finding.verdict, Verdict::Reject { .. }));
        finding = unit.describe(found.unwrap_or(finding));
    }
    Ok(finding)
}

/// A block of rows whose values are in another unit, like cents among dollars.
///
/// A value that is 100 or 1,000 times larger or smaller than usual can be real. A group of them is
/// a unit if it lies around exactly that factor, and if it came in a block of days: a heavy tail
/// or a shop with another currency is spread over the whole range like everything else.
#[derive(Debug, Clone, Copy, PartialEq)]
struct UnitBreak {
    /// Powers of ten: 2 for cents among dollars.
    factor: f64,
    rows: f64,
    /// `low` or `high`: the side of the usual values that the shifted ones are on.
    side: &'static str,
    /// Days with more of them than chance puts there. The repair removes them on these days.
    days: f64,
    /// Share of the shifted rows that are on those days.
    covered: f64,
    /// The block is usual values in another unit: it went on for days, has enough rows to have a
    /// spread, the spread is that of the usual values, its rows took the place of usual ones, and
    /// either nearly all rows of its days moved or its rows are off their own reference in the
    /// unit of the outcome. Ten expensive orders on one day have none of that, and thirty that
    /// replaced ordinary ones on three days only the first four (P5-C2a-fix4 #6): a query cannot
    /// tell them from an error.
    corroborated: bool,
    /// Usual rows that the days of the block lack against a typical day, as a share of its shifted
    /// rows. A unit break turns usual rows into shifted ones and leaves the day as large as ever;
    /// real purchases at a hundred times the price come on top of a full day (P5-C2a-fix3 #6).
    displaced: f64,
    /// Share of all rows of the days of the block that are shifted to its side.
    bulk: f64,
    /// Share of the shifted rows on those days that are off their own reference by the same
    /// rule, if a reference in the unit of the outcome explains its usual rows.
    referenced: Option<f64>,
}

impl UnitBreak {
    const MIN_ROWS: f64 = 10.0;
    const MIN_COVERED: f64 = 0.8;
    const SUSTAINED_ROWS: f64 = 30.0;
    const SUSTAINED_DAYS: f64 = 3.0;
    /// At least this share of the shifted rows must be missing among the usual ones.
    const MIN_DISPLACED: f64 = 0.5;
    /// Days without the block, to say how many rows a day has.
    const TYPICAL_DAYS: usize = 7;
    /// A whole day in another unit: at most a tenth of its rows keep the usual scale.
    const BULK_SHARE: f64 = 0.9;
    /// Shifted rows that must have a reference, and that must be off it.
    const REFERENCED_SHARE: f64 = 0.8;
    /// The ratio to the reference must spread at most this share of the outcome's own spread, or
    /// the reference does not say what a value should be.
    const REFERENCE_SPREAD: f64 = 0.5;

    fn find(evidence: &EvidenceSet) -> Result<Option<Self>, VerifyError> {
        let Ok(frame) = Frame::get(evidence, "fb1.scale.day") else {
            return Ok(None);
        };
        let column = |sum: &str, side: &str| frame.sums(&format!("{sum}_{side}"));
        let usual = column("n", "usual")?;
        let sides = [column("n", "low")?, column("n", "high")?];
        let all: Vec<f64> = (0..usual.len())
            .map(|i| usual[i] + sides[0][i] + sides[1][i])
            .collect();
        let total: f64 = all.iter().sum();
        // Two rows of one day, if days were drawn like those of all rows.
        let pair: f64 = all.iter().map(|n| (n / total).powi(2)).sum();
        let spread = |name: &str| -> Result<(f64, f64), VerifyError> {
            let (n, s, q): (f64, f64, f64) = (
                column("n", name)?.iter().sum(),
                column("s", name)?.iter().sum(),
                column("s2", name)?.iter().sum(),
            );
            Ok((s / n, (q / n - (s / n).powi(2)).max(0.0).sqrt()))
        };
        for (side, name) in sides.iter().zip(["low", "high"]) {
            let rows: f64 = side.iter().sum();
            if rows < Self::MIN_ROWS {
                continue;
            }
            let ((mean, deviation), (_, usually)) = (spread(name)?, spread("usual")?);
            let factor = mean.abs().round();
            let unit = (2.0..=3.0).contains(&factor)
                && (mean.abs() - factor).abs() <= 0.15
                && deviation <= 1.5 * usually + 0.05;
            let pairs: f64 = side.iter().map(|n| n * (n - 1.0)).sum();
            let expected = rows * (rows - 1.0) * pair;
            let error = (2.0 * expected * (1.0 - pair)).sqrt();
            let block = pairs > 1.5 * expected && pairs - expected > 6.0 * error;
            if unit && block {
                // The same rule as in the repair ([`super::plan`]).
                let incident = |(n, all): (&f64, &f64)| {
                    *n >= INCIDENT_ROWS && n * total > INCIDENT_SHARE * rows * all
                };
                let on: Vec<usize> = (0..side.len())
                    .filter(|&day| incident((&side[day], &all[day])))
                    .collect();
                let inside: f64 = on.iter().map(|&day| side[day]).sum();
                let days = on.len() as f64;
                let displaced = Self::displaced(&usual, &all, &on, inside);
                let rows_on: f64 = on.iter().map(|&day| all[day]).sum();
                let bulk = if rows_on > 0.0 { inside / rows_on } else { 0.0 };
                let buckets = frame.optional_numbers("bucket")?;
                let days_on: BTreeSet<i64> = on
                    .iter()
                    .filter_map(|&day| buckets.get(day).copied().flatten())
                    .map(|bucket| bucket as i64)
                    .collect();
                let referenced = Self::referenced(evidence, name, &days_on, inside)?;
                let unit_like = bulk >= Self::BULK_SHARE
                    || referenced.is_some_and(|share| share >= Self::REFERENCED_SHARE);
                return Ok(Some(Self {
                    factor: factor.copysign(mean),
                    rows,
                    side: name,
                    days,
                    covered: inside / rows,
                    corroborated: days >= Self::SUSTAINED_DAYS
                        && inside >= Self::SUSTAINED_ROWS
                        && deviation >= 0.5 * usually
                        && displaced >= Self::MIN_DISPLACED
                        && unit_like,
                    displaced,
                    bulk,
                    referenced,
                }));
            }
        }
        Ok(None)
    }

    /// The usual rows that the days `on` lack against the median day without the block, as a
    /// share of the `shifted` rows on them. 0 if too few other days say what a day holds.
    fn displaced(usual: &[f64], all: &[f64], on: &[usize], shifted: f64) -> f64 {
        let mut others: Vec<f64> = (0..all.len())
            .filter(|day| !on.contains(day))
            .map(|day| all[day])
            .collect();
        if others.len() < Self::TYPICAL_DAYS || shifted <= 0.0 {
            return 0.0;
        }
        others.sort_by(f64::total_cmp);
        let middle = others.len() / 2;
        let typical = f64::midpoint(others[(others.len() - 1) / 2], others[middle]);
        let lacking = crate::math::sum(on.iter().map(|&day| typical - usual[day]));
        lacking / shifted
    }

    /// Of the `shifted` rows on `days`, the share that is off its own reference on the same side
    /// ([`REFERENCE_KEY`]). `None` without a reference, if one that explains the usual rows
    /// lacks for too many of them, or if it does not explain the usual rows: then it says
    /// nothing about what a value should have been.
    fn referenced(
        evidence: &EvidenceSet,
        side: &str,
        days: &BTreeSet<i64>,
        shifted: f64,
    ) -> Result<Option<f64>, VerifyError> {
        let Ok(frame) = Frame::get(evidence, REFERENCE_KEY) else {
            return Ok(None);
        };
        let total = |name: &str| -> Result<f64, VerifyError> { Ok(frame.sums(name)?.iter().sum()) };
        let spread = |n: f64, sum: f64, squares: f64| {
            (n > 1.0).then(|| (squares / n - (sum / n).powi(2)).max(0.0).sqrt())
        };
        let n = total("n_usual")?;
        let own = spread(n, total("s_usual")?, total("s2_usual")?);
        let ratio = spread(n, total("q_usual")?, total("q2_usual")?);
        let explains = matches!((own, ratio), (Some(own), Some(ratio))
            if own > 0.0 && ratio <= Self::REFERENCE_SPREAD * own);
        if !explains {
            return Ok(None);
        }
        let buckets = frame.optional_numbers("bucket")?;
        let (found, off) = (
            frame.sums(&format!("n_{side}"))?,
            frame.sums(&format!("r_{side}"))?,
        );
        let (mut with, mut disagree) = (0.0, 0.0);
        for (i, bucket) in buckets.into_iter().enumerate() {
            if bucket.is_some_and(|bucket| days.contains(&(bucket as i64))) {
                with += found[i];
                disagree += off[i];
            }
        }
        Ok((shifted > 0.0 && with >= Self::REFERENCED_SHARE * shifted).then(|| disagree / with))
    }

    fn describe(self, finding: Finding) -> Finding {
        let finding = match self.referenced {
            Some(share) => finding.with("unit_break_referenced", share),
            None => finding,
        };
        finding
            .with("unit_break_bulk", self.bulk)
            .with("unit_break_rows", self.rows)
            .with("unit_break_days", self.days)
            .with("unit_break_covered", self.covered)
            .with("unit_break_displaced", self.displaced)
            .with("unit_factor", 10f64.powf(self.factor))
    }
}

/// Step 7: a rate or a mean must survive the removal of the suspicious partitions.
fn without_flagged(history: &History, flags: &Flags, flagged: &BTreeSet<i64>) -> Finding {
    let check = flags.primary(|b| history.inside(b));
    let Some((exposure, _)) = history.strongest() else {
        return Finding::unresolved(
            "Partitions are suspicious, and the lineage gives no comparison to repeat without them.",
        );
    };
    let measure = |excluded: &BTreeSet<i64>| {
        let (a, b) = history.effect(&exposure, excluded, (0, 0));
        contrast(a, b).map(|w| (a.arm().mean - b.arm().mean, w.ln_p))
    };
    let Some((before, ln_p)) = measure(&BTreeSet::new()) else {
        return Finding::unresolved("Too few rows to repeat the comparison.");
    };
    if ln_p > LN_P_05 {
        return Finding::unresolved(
            "Partitions are suspicious, and the comparison is too weak to judge without them.",
        );
    }
    let Some((after, ln_p)) = measure(flagged) else {
        return Finding::reject(
            check,
            "Every partition behind the effect has a load defect.",
        )
        .with("effect", before);
    };
    let finding = if after.abs() < 0.5 * before.abs()
        || after.signum() != before.signum()
        || ln_p > LN_P_05
    {
        Finding::reject(
            check,
            "The effect goes away without the partitions that have a load defect.",
        )
    } else {
        Finding::pass("Some partitions have a load defect, and the effect holds without them.")
    };
    finding
        .with("effect", before)
        .with("effect_without_flagged", after)
}

/// The rate moved because its denominator did: positives per partition stayed level. Rows were
/// filtered, truncated or defined differently, and nothing says that behaviour changed.
fn denominator(history: &History) -> Option<Finding> {
    let (start, end) = history.window?;
    let (exposure, _) = history.strongest()?;
    let (during, before) = history.effect(&exposure, &BTreeSet::new(), (0, 0));
    if !during.is_binary() || !before.is_binary() || during.sum < 10.0 || before.sum < 10.0 {
        return None;
    }
    let count = |from: i64, until: i64| {
        history
            .calendar
            .iter()
            .filter(|b| (from..until).contains(*b))
            .count() as f64
    };
    let (days, days_before) = (count(start, end), count(i64::MIN, start));
    let ratio = |now: f64, then: f64| (now / days) / (then / days_before);
    let (rows, positives) = (ratio(during.n, before.n), ratio(during.sum, before.sum));
    let rate = positives / rows;
    let z = |now: f64, then: f64| {
        (now / days - then / days_before)
            / (now / (days * days) + then / (days_before * days_before)).sqrt()
    };
    let moved = rows.ln().abs() >= 0.1 && z(during.n, before.n).abs() > 6.0;
    let level =
        positives.ln().abs() < 0.25 * rate.ln().abs() && z(during.sum, before.sum).abs() < 1.96;
    let significant = contrast(during, before)?.ln_p < LN_P_05;
    (moved && level && significant).then(|| {
        Finding::reject(
            CheckId::RowCountCliff,
            "The rate moved with its denominator, while positives per partition stayed level.",
        )
        .with("denominator_ratio", rows)
        .with("numerator_ratio", positives)
        .with("rate_ratio", rate)
    })
}

/// Step 8: a count cannot be repeated without the suspicious partitions, because a real drop
/// would be removed with them.
fn volume(
    history: &History,
    flags: &Flags,
    in_window: usize,
    evidence: &EvidenceSet,
) -> Result<Finding, VerifyError> {
    if in_window == 0 {
        return Ok(Finding::pass(
            "No partition of the window has an unusual row count or duplicate rate.",
        ));
    }
    let check = flags.primary(|b| history.inside(b));
    let short = flags.short.iter().any(|b| history.inside(*b));
    if check != CheckId::RowCountCliff || short {
        return Ok(Finding::reject(
            check,
            "The row count changed where partitions are missing, repeated or incomplete.",
        ));
    }
    let cliffs: Vec<i64> = flags
        .cliff
        .iter()
        .copied()
        .filter(|b| history.inside(*b))
        .collect();
    let change = |rows: &dyn Fn(i64) -> f64| {
        let now: f64 = cliffs.iter().map(|b| rows(*b)).sum();
        let then: f64 = cliffs
            .iter()
            .map(|b| {
                let mut counts: Vec<f64> = history.comparable(*b).into_iter().map(rows).collect();
                median(&mut counts)
            })
            .sum();
        (then > 0.0).then(|| now / then)
    };
    let of = |series: &Series, b: i64| series.get(&b).map_or(0.0, |p| p.rows);
    let Some(overall) = change(&|b| of(&history.total, b)) else {
        return Ok(Finding::unresolved("The baseline has no rows."));
    };
    let ratios: Vec<f64> = history
        .levels
        .values()
        .filter_map(|series| change(&|b| of(series, b)))
        .collect();
    let same = ratios
        .iter()
        .filter(|r| (*r / overall - 1.0).abs() <= 0.1)
        .count();
    let uniform = same as f64 >= 0.9 * ratios.len() as f64;
    let mut sibling = None;
    for (_, frame) in Frame::all(evidence, "fb1.sibling.") {
        let buckets = frame.optional_numbers("bucket")?.into_iter();
        let counts: BTreeMap<i64, f64> = buckets
            .zip(frame.sums("n_rows")?)
            .filter_map(|(bucket, n)| Some((bucket? as i64, n)))
            .collect();
        sibling = change(&|b| counts.get(&b).copied().unwrap_or(0.0));
    }
    let still = sibling.is_some_and(|ratio| (ratio - 1.0).abs() <= 0.1);
    let finding = if uniform && still {
        Finding::reject(
            CheckId::RowCountCliff,
            "All segments fell or rose by one factor, while a related table did not move.",
        )
    } else {
        Finding::unresolved("A sudden change in row count may be real or an outage.")
    };
    Ok(finding
        .with("row_count_ratio", overall)
        .with("sibling_ratio", sibling.unwrap_or(f64::NAN)))
}
