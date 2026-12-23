//! FB-2: effects that reverse or disappear within strata.

use std::collections::{BTreeMap, BTreeSet};

use localrsi_types::{error::VerifyError, verify::*};

use super::{
    Finding,
    evidence::{Cell, Exposure, Frame, TOO_MANY_LEVELS, by_level, cells, contrast},
    is_volume,
};
use crate::{
    math::{Z95, sum},
    stats::Arm,
    stats::cramers_v,
};

const KEEP: usize = 20;
const PAIR_FROM: usize = 5;
const MIN_ARM: f64 = 30.0;

/// Exposed and other rows of one stratum.
#[derive(Debug, Clone, Copy, Default)]
struct Stratum {
    exposed: Cell,
    rest: Cell,
}

struct Candidate {
    key: String,
    strata: BTreeMap<String, Stratum>,
    /// `min(V(X, Z), V(Y, Z))`.
    strength: f64,
}

/// What stratifying by one column shows.
#[derive(Debug, Clone, Copy)]
struct Standardized {
    effect: f64,
    error: f64,
    /// Weight of the strata whose sign differs from the overall sign.
    reversed: f64,
    strata: usize,
}

/// A stratum whose child rows have more levels than a set holds: its levels are not the
/// strata they say (P5-C2a-fix3 #4).
fn too_many_levels(frame: &Frame<'_>) -> Result<bool, VerifyError> {
    let levels = frame.text("z")?;
    Ok(levels
        .iter()
        .any(|z| z.split('|').any(|part| part == TOO_MANY_LEVELS)))
}

fn read(frame: &Frame<'_>, exposure: &Exposure) -> Result<BTreeMap<String, Stratum>, VerifyError> {
    let mut strata: BTreeMap<String, Stratum> = BTreeMap::new();
    for (z, (levels, cell)) in frame.text("z")?.into_iter().zip(cells(frame)?) {
        let stratum = strata.entry(z).or_default();
        if exposure.holds(&levels) {
            stratum.exposed.add(cell);
        } else {
            stratum.rest.add(cell);
        }
    }
    Ok(strata)
}

/// Bias-corrected association of the stratum with the exposure and with the outcome.
fn strength(strata: &BTreeMap<String, Stratum>) -> f64 {
    let groups: Vec<Cell> = strata
        .values()
        .map(|s| [s.exposed, s.rest].into_iter().collect())
        .collect();
    let all: Cell = groups.iter().copied().collect();
    let k = groups.len();
    if k < 2 || all.n < 2.0 {
        return 0.0;
    }
    let v = |rows: Vec<(f64, f64)>| {
        let (a, b) = (sum(rows.iter().map(|r| r.0)), sum(rows.iter().map(|r| r.1)));
        let x2 = sum(rows.iter().flat_map(|(x, y)| {
            [(x, a), (y, b)].map(|(observed, total)| {
                let expected = (x + y) * total / (a + b);
                if expected > 0.0 {
                    (observed - expected).powi(2) / expected
                } else {
                    0.0
                }
            })
        }));
        cramers_v(x2, a + b, rows.len(), 2).0
    };
    let with_exposure = v(strata.values().map(|s| (s.exposed.n, s.rest.n)).collect());
    let with_outcome = if all.is_binary() {
        v(groups.iter().map(|g| (g.sum, g.n - g.sum)).collect())
    } else {
        // Correlation ratio with the same kind of correction.
        let mean = all.sum / all.n;
        let total = all.squares - all.sum * mean;
        let between = sum(groups
            .iter()
            .filter(|g| g.n > 0.0)
            .map(|g| g.n * (g.sum / g.n - mean).powi(2)));
        let share = if total > 0.0 { between / total } else { 0.0 };
        let corrected = 1.0 - (1.0 - share) * (all.n - 1.0) / (all.n - k as f64).max(1.0);
        corrected.max(0.0).sqrt()
    };
    with_exposure.min(with_outcome)
}

/// Steps 3 and 4. `None` if the usable strata cover less than 80% of the rows.
fn standardize(strata: &BTreeMap<String, Stratum>, overall: f64) -> Option<Standardized> {
    let rows = sum(strata.values().map(|s| s.exposed.n + s.rest.n));
    let usable: Vec<(&Stratum, f64)> = strata
        .values()
        .filter(|s| s.exposed.n >= MIN_ARM && s.rest.n >= MIN_ARM)
        .map(|s| (s, s.exposed.n + s.rest.n))
        .collect();
    let covered = sum(usable.iter().map(|(_, n)| *n));
    if usable.len() < 2 || covered < 0.8 * rows {
        return None;
    }
    let parts: Vec<(f64, f64, f64)> = usable
        .iter()
        .map(|(s, n)| {
            let (a, b) = (s.exposed.arm(), s.rest.arm());
            let variance = |arm: Arm| arm.variance / arm.n;
            (n / covered, a.mean - b.mean, variance(a) + variance(b))
        })
        .collect();
    Some(Standardized {
        effect: sum(parts.iter().map(|(w, d, _)| w * d)),
        error: sum(parts.iter().map(|(w, _, v)| w * w * v)).sqrt(),
        reversed: sum(parts
            .iter()
            .filter(|(_, d, _)| *d * overall < 0.0)
            .map(|(w, _, _)| *w)),
        strata: parts.len(),
    })
}

/// Steps 5 and 6.
fn verdict(s: &Standardized, overall: f64) -> Option<CheckId> {
    if s.reversed > 0.5 && s.effect * overall < 0.0 {
        return Some(CheckId::SignReversal);
    }
    let includes_zero = s.effect.abs() <= Z95 * s.error;
    (s.effect.abs() < 0.25 * overall.abs() && includes_zero).then_some(CheckId::Confounded)
}

fn mantel_haenszel(strata: &BTreeMap<String, Stratum>) -> f64 {
    let part = |pick: fn(&Cell, &Cell) -> f64| {
        sum(strata.values().map(|s| {
            let n = s.exposed.n + s.rest.n;
            if n > 0.0 {
                pick(&s.exposed, &s.rest) / n
            } else {
                0.0
            }
        }))
    };
    part(|a, b| a.sum * (b.n - b.sum)) / part(|a, b| (a.n - a.sum) * b.sum)
}

fn describe(check: CheckId, candidate: &Candidate, s: &Standardized, overall: f64) -> Finding {
    let explanation = if check == CheckId::SignReversal {
        "The effect has the opposite sign in most of the data once it is split by a third column."
    } else {
        "The effect disappears once it is compared within the levels of a third column."
    };
    let all: Cell = candidate
        .strata
        .values()
        .flat_map(|s| [s.exposed, s.rest])
        .collect();
    let mut finding = Finding::reject(check, explanation)
        .with("effect", overall)
        .with("effect_standardized", s.effect)
        .with("effect_standardized_se", s.error)
        .with("reversed_weight", s.reversed)
        .with("strata", s.strata as f64)
        .with(format!("strength[{}]", candidate.key), candidate.strength);
    if all.is_binary() {
        finding = finding.with(
            "mantel_haenszel_odds_ratio",
            mantel_haenszel(&candidate.strata),
        );
    }
    finding
}

/// A mean of per-entity rates that disagrees with the ratio of sums: the gap comes from how rows
/// are spread over entities, so the entity's size is the confounder.
fn weighting(
    frame: &Frame<'_>,
    exposure: &Exposure,
    overall: f64,
) -> Result<Option<Finding>, VerifyError> {
    if !frame.has("sum_rate") {
        return Ok(None);
    }
    let levels: Vec<_> = cells(frame)?
        .into_iter()
        .map(|(levels, _)| levels)
        .collect();
    let (n, sums, squares) = (
        frame.sums("entities")?,
        frame.sums("sum_rate")?,
        frame.sums("sum_rate2")?,
    );
    let entities: Vec<Cell> = n
        .into_iter()
        .zip(sums)
        .zip(squares)
        .map(|((n, sum), squares)| Cell { n, sum, squares })
        .collect();
    let (a, b) = exposure.split(levels.iter().zip(entities));
    let (rows_a, rows_b) =
        exposure.split(cells(frame)?.iter().map(|(levels, cell)| (levels, *cell)));
    let (Some(by_entity), Some(by_row)) = (contrast(a, b), contrast(rows_a, rows_b)) else {
        return Ok(None);
    };
    let average = a.arm().mean - b.arm().mean;
    let check = if by_entity.t.abs() <= 3.0 {
        None
    } else if average * overall < 0.0 && by_row.t.abs() > 3.0 {
        Some(CheckId::SignReversal)
    } else if overall.abs() < 0.25 * average.abs() && by_row.t.abs() < Z95 {
        Some(CheckId::Confounded)
    } else {
        None
    };
    Ok(check.map(|check| {
        Finding::reject(
            check,
            "The average of per-entity rates and the ratio of sums disagree.",
        )
        .with("effect", overall)
        .with("effect_of_entity_means", average)
    }))
}

pub(super) fn check(claim: &Claim, evidence: &EvidenceSet) -> Result<Finding, VerifyError> {
    if is_volume(claim) {
        return Ok(Finding::not_applicable(
            "A row count has no outcome to compare within strata.",
        ));
    }
    if claim.lineage.features.is_empty() && claim.lineage.window.is_none() {
        return Ok(Finding::unresolved(
            "The claim names no exposure: neither a feature nor a window.",
        ));
    }
    // P5-C2a-fix3 #4: the claim's own groups, as its sealed SQL forms them, or nothing. A
    // contrast rebuilt from the lineage, or the strongest of several, is not the one tested.
    const NO_COHORT: &str = "The claim's own groups could not be followed from its SQL to the rows \
                             of its table, so no stratum compares them.";
    let base = Frame::get(evidence, "fb2.base")?;
    if base.truncated() {
        return Ok(Finding::unresolved("The exposure has too many levels."));
    }
    let flags = if base.has("cohort") {
        base.sums("cohort")?
    } else {
        Vec::new()
    };
    if flags.is_empty() || flags.iter().any(|flag| *flag != 1.0) {
        return Ok(Finding::unresolved(NO_COHORT));
    }
    let totals = by_level(cells(&base)?);
    // One contrast serves every stratum below: the claim's.
    let Some(exposure) = Exposure::of_claim(&totals) else {
        return Ok(Finding::unresolved(
            "The claim's SQL does not compare exactly two groups with data.",
        ));
    };
    let (a, b) = exposure.split(totals.iter().map(|(l, c)| (l, *c)));
    let overall = a.arm().mean - b.arm().mean;
    if let Some(finding) = weighting(&base, &exposure, overall)? {
        return Ok(finding);
    }
    let mut truncated = 0usize;
    let mut candidates = Vec::new();
    for (key, frame) in Frame::all(evidence, "fb2.z.") {
        if frame.truncated() || too_many_levels(&frame)? {
            // More levels than a stratum may have.
            truncated += 1;
            continue;
        }
        let strata = read(&frame, &exposure)?;
        // 50 levels and null.
        if (2..=51).contains(&strata.len()) {
            candidates.push(Candidate {
                key: key.to_owned(),
                strength: strength(&strata),
                strata,
            });
        }
    }
    candidates.sort_by(|a, b| {
        b.strength
            .total_cmp(&a.strength)
            .then_with(|| a.key.cmp(&b.key))
    });
    candidates.truncate(KEEP);
    let mut informative = 0usize;
    for candidate in &candidates {
        let Some(s) = standardize(&candidate.strata, overall) else {
            continue;
        };
        informative += 1;
        if let Some(check) = verdict(&s, overall) {
            return Ok(describe(check, candidate, &s, overall));
        }
    }
    // Step 7. Two weak confounders can hide what only their combination shows.
    let index = |key: &str| key.split(':').next().unwrap_or_default().to_owned();
    let top: BTreeSet<String> = candidates
        .iter()
        .take(PAIR_FROM)
        .map(|c| index(&c.key))
        .collect();
    let mut pairs = 0usize;
    for (key, frame) in Frame::all(evidence, "fb2.pair.") {
        let numbers = index(key);
        let inside = numbers.split('.').all(|n| top.contains(n));
        if !inside || frame.truncated() || too_many_levels(&frame)? {
            continue;
        }
        let strata = read(&frame, &exposure)?;
        let Some(s) = standardize(&strata, overall) else {
            continue;
        };
        pairs += 1;
        if let Some(check) = verdict(&s, overall) {
            let candidate = Candidate {
                key: key.to_owned(),
                strength: strength(&strata),
                strata,
            };
            return Ok(describe(check, &candidate, &s, overall));
        }
    }
    // "Within every stratum" says nothing if no stratum could be read (P2-L5). Why does not
    // matter: arms that are too small for two strata of `MIN_ARM` rows, strata that hold one arm
    // each, too many levels, or no column to split by. Confounding is not excluded, and an effect
    // that nobody compared within anything must not count as one that survived it.
    if informative == 0 && pairs == 0 {
        let smaller = a.n.min(b.n);
        let reason = if candidates.is_empty() && truncated == 0 {
            "The tables have no other column that the comparison could be split by."
        } else if smaller < 2.0 * MIN_ARM {
            "The smaller arm has too few rows to be compared within two strata."
        } else {
            "No candidate stratum had enough data to compare within it."
        };
        return Ok(Finding::unresolved(reason)
            .with("effect", overall)
            .with("smaller_arm_rows", smaller)
            .with("candidates", candidates.len() as f64)
            .with("candidates_truncated", truncated as f64));
    }
    Ok(
        Finding::pass("The effect keeps its sign and size within every candidate stratum.")
            .with("effect", overall)
            .with("candidates", candidates.len() as f64)
            .with("candidates_informative", informative as f64)
            .with("candidates_truncated", truncated as f64)
            .with("pairs", pairs as f64),
    )
}
