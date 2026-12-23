//! Reference values of the batteries. The planted traps are in `tests/falsifiers.rs`.

use std::{collections::BTreeMap, sync::Arc};

use arrow_array::{ArrayRef, Float64Array};
use localrsi_types::{data::TableRef, num::FiniteF64, redact::Redacted, verify::*};

use super::{NaiveForecast, best_naive_forecast, simpson};
use crate::testing::{real, table, text, whole};

/// Kidney stones, treatment A against B: A is better for small and for large stones, and worse in
/// the table that mixes them.
#[test]
fn fb_simpson_kidney_vector() {
    let claim = Claim {
        statement: Redacted::literal("treatment A works less often"),
        lineage: ClaimLineage {
            entity: TableRef {
                schema: None,
                name: "stones".to_owned(),
            },
            entity_key: vec!["patient".to_owned()],
            measure: "success".to_owned(),
            features: vec!["treatment".to_owned()],
            event_time: None,
            window: None,
        },
        measurement: Measurement {
            sql: Redacted::literal("SELECT 1"),
            transform: None,
            shape: SampleShape::GroupedCounts,
        },
        test: StatTest::ChiSquare,
        direction: Direction::TwoSided,
        min_effect: MinEffect::Relative {
            value: FiniteF64::ZERO,
        },
    };
    let evidence: EvidenceSet = BTreeMap::from([
        (
            "fb2.base".to_owned(),
            table(vec![
                ("x1", text(["=A", "=B"])),
                ("x2", text(["", ""])),
                ("cohort", whole([1, 1])),
                ("n", whole([350, 350])),
                ("sum_y", real([273.0, 289.0])),
                ("sum_y2", real([273.0, 289.0])),
            ]),
        ),
        (
            "fb2.z.00:stones.size".to_owned(),
            table(vec![
                ("x1", text(["=A", "=A", "=B", "=B"])),
                ("x2", text(["", "", "", ""])),
                ("z", text(["=large", "=small", "=large", "=small"])),
                ("n", whole([263, 87, 80, 270])),
                ("sum_y", real([192.0, 81.0, 55.0, 234.0])),
                ("sum_y2", real([192.0, 81.0, 55.0, 234.0])),
            ]),
        ),
    ]);
    let finding = simpson::check(&claim, &evidence).unwrap();
    assert_eq!(
        finding.verdict,
        Verdict::Reject {
            check: CheckId::SignReversal
        }
    );
    let value = |name: &str| finding.metrics[name].get();
    // Which arm counts as exposed is a matter of the sign.
    let sign = -value("effect").signum();
    for (name, expected) in [("effect", -0.045_714), ("effect_standardized", 0.053_671)] {
        let found = sign * value(name);
        assert!((found - expected).abs() < 1e-6, "{name}: {found}");
    }
    assert_eq!(value("reversed_weight"), 1.0);
    let ratio = value("mantel_haenszel_odds_ratio").powf(sign);
    assert!((ratio - 1.446_847).abs() < 1e-6, "{ratio}");
}

/// P2-L5: with strata that no comparison can use, FB-2 never says the effect holds within them.
#[test]
fn fb_simpson_without_a_usable_stratum_is_not_a_pass() {
    let mut claim = forecast_claim();
    claim.test = StatTest::ChiSquare;
    claim.measurement.shape = SampleShape::GroupedCounts;
    let evidence = |a: [i64; 2], b: [i64; 2]| -> EvidenceSet {
        // Arm A succeeds 60% of the time and arm B 50%, in every stratum.
        let rate = |n: [i64; 2], p: f64| [p * n[0] as f64, p * n[1] as f64];
        let (ra, rb) = (rate(a, 0.6), rate(b, 0.5));
        BTreeMap::from([
            (
                "fb2.base".to_owned(),
                table(vec![
                    ("x1", text(["=A", "=B"])),
                    ("x2", text(["", ""])),
                    ("cohort", whole([1, 1])),
                    ("n", whole([a[0] + a[1], b[0] + b[1]])),
                    ("sum_y", real([ra[0] + ra[1], rb[0] + rb[1]])),
                    ("sum_y2", real([ra[0] + ra[1], rb[0] + rb[1]])),
                ]),
            ),
            (
                "fb2.z.00:sales.size".to_owned(),
                table(vec![
                    ("x1", text(["=A", "=A", "=B", "=B"])),
                    ("x2", text(["", "", "", ""])),
                    ("z", text(["=large", "=small", "=large", "=small"])),
                    ("n", whole([a[0], a[1], b[0], b[1]])),
                    ("sum_y", real([ra[0], ra[1], rb[0], rb[1]])),
                    ("sum_y2", real([ra[0], ra[1], rb[0], rb[1]])),
                ]),
            ),
        ])
    };
    // Exposure nested in the stratum: each stratum has one arm of 10 rows.
    let nested = simpson::check(&claim, &evidence([340, 10], [10, 340])).unwrap();
    assert!(
        matches!(nested.verdict, Verdict::Unresolved { .. }),
        "{nested:?}"
    );
    assert!(nested.applicable);
    // An arm of 40 rows can never fill two strata of 30. That it is small excludes nothing.
    let small = simpson::check(&claim, &evidence([20, 20], [330, 330])).unwrap();
    assert!(
        small.applicable && matches!(small.verdict, Verdict::Unresolved { .. }),
        "{small:?}"
    );
    assert_eq!(small.metrics["smaller_arm_rows"].get(), 40.0);
    // Two strata that can be compared decide as before.
    let usable = simpson::check(&claim, &evidence([200, 150], [150, 200])).unwrap();
    assert_eq!(usable.verdict, Verdict::Pass, "{usable:?}");
    assert!(usable.applicable);
}

/// `11e`, P2-L5: 50 rows per arm, split 45:5 and 5:45. A is lower in both strata and higher in the
/// table that mixes them. The arms are too small for the reversal to be proven, and that is no
/// reason to pass it, on Discovery or on the Vault.
#[test]
fn fb_a_small_reversal_is_unresolved_and_blocks_on_both_sides() {
    let mut claim = forecast_claim();
    claim.test = StatTest::WelchT;
    claim.measurement.shape = SampleShape::GroupedMoments;
    // Means 9 and 10 in the first stratum, 0 and 1 in the second; every value is its mean ± 1.
    let squares = |n: f64, mean: f64| n * (mean * mean + 1.0);
    let base = table(vec![
        ("x1", text(["=A", "=B"])),
        ("x2", text(["", ""])),
        ("cohort", whole([1, 1])),
        ("n", whole([50, 50])),
        ("sum_y", real([405.0, 95.0])),
        (
            "sum_y2",
            real([
                squares(45.0, 9.0) + squares(5.0, 0.0),
                squares(5.0, 10.0) + squares(45.0, 1.0),
            ]),
        ),
    ]);
    let strata = table(vec![
        ("x1", text(["=A", "=A", "=B", "=B"])),
        ("x2", text(["", "", "", ""])),
        ("z", text(["=1", "=2", "=1", "=2"])),
        ("n", whole([45, 5, 5, 45])),
        ("sum_y", real([405.0, 0.0, 50.0, 45.0])),
        (
            "sum_y2",
            real([
                squares(45.0, 9.0),
                squares(5.0, 0.0),
                squares(5.0, 10.0),
                squares(45.0, 1.0),
            ]),
        ),
    ]);
    let evidence: EvidenceSet = BTreeMap::from([
        ("fb2.base".to_owned(), base),
        ("fb2.z.00:sales.size".to_owned(), strata),
    ]);
    let found = simpson::check(&claim, &evidence).unwrap();
    assert!(
        found.applicable && matches!(found.verdict, Verdict::Unresolved { .. }),
        "{found:?}"
    );
    // The mixed table says A is higher by 6.2.
    assert!((found.metrics["effect"].get().abs() - 6.2).abs() < 1e-9);
    // The Vault asks the same question and gets the same answer.
    let plan = EvidencePlan {
        claim_hash: localrsi_types::id::ContentHash([0; 32]),
        queries: Vec::new(),
    };
    let vault = super::on_vault(&claim, &plan, &evidence).unwrap();
    let simpson = vault
        .iter()
        .find(|r| r.falsifier == FalsifierKind::SimpsonParadox)
        .unwrap();
    assert!(matches!(simpson.verdict, Verdict::Unresolved { .. }));

    // Candidates that were cut at the row limit, and no candidate at all, exclude nothing either.
    let mut cut = evidence.clone();
    cut.get_mut("fb2.z.00:sales.size")
        .unwrap()
        .receipt
        .truncated = true;
    let mut none = evidence;
    none.remove("fb2.z.00:sales.size");
    for evidence in [cut, none] {
        let found = simpson::check(&claim, &evidence).unwrap();
        assert!(
            found.applicable && matches!(found.verdict, Verdict::Unresolved { .. }),
            "{found:?}"
        );
    }
}

/// P5-C2a-fix3 #4: FB-2 compares the claim's own two groups, or nothing. It never picks the
/// strongest of several contrasts, never reads a base that is not the claim's groups, and never
/// uses a stratum whose child rows had more levels than a set holds.
#[test]
fn fb_simpson_compares_only_the_claims_own_two_groups() {
    let mut claim = forecast_claim();
    claim.test = StatTest::WelchT;
    claim.measurement.shape = SampleShape::GroupedMoments;
    let base = |x1: Vec<&str>, cohort: Option<i64>| {
        let k = x1.len();
        let mut columns = vec![
            ("x1", text(x1)),
            ("x2", text(vec![""; k])),
            ("n", whole(vec![200; k])),
            ("sum_y", real((0..k).map(|i| 60.0 + 20.0 * i as f64))),
            ("sum_y2", real((0..k).map(|i| 60.0 + 20.0 * i as f64))),
        ];
        if let Some(flag) = cohort {
            columns.push(("cohort", whole(vec![flag; k])));
        }
        table(columns)
    };
    // The same gap in both strata: the effect holds within them.
    let strata = |z: [&str; 2]| {
        table(vec![
            ("x1", text(["=a", "=a", "=b", "=b"])),
            ("x2", text(["", "", "", ""])),
            ("z", text([z[0], z[1], z[0], z[1]])),
            ("n", whole([100, 100, 100, 100])),
            ("sum_y", real([30.0, 30.0, 40.0, 40.0])),
            ("sum_y2", real([30.0, 30.0, 40.0, 40.0])),
        ])
    };
    let check = |base: localrsi_types::data::QueryResult, z: [&str; 2]| {
        let evidence: EvidenceSet = BTreeMap::from([
            ("fb2.base".to_owned(), base),
            ("fb2.z.00:sales.size".to_owned(), strata(z)),
        ]);
        simpson::check(&claim, &evidence).unwrap()
    };
    let exact = check(base(vec!["=a", "=b"], Some(1)), ["=large", "=small"]);
    assert_eq!(exact.verdict, Verdict::Pass, "{exact:?}");
    let unresolved = |finding: &super::Finding, why: &str| match &finding.verdict {
        Verdict::Unresolved { reason } => assert!(reason.contains(why), "{reason}"),
        other => panic!("{other:?}"),
    };
    // Three groups: one of them against the rest would be a contrast nobody tested.
    let three = check(base(vec!["=a", "=b", "=c"], Some(1)), ["=large", "=small"]);
    unresolved(&three, "exactly two groups");
    // Levels that the lineage rebuilt, or a planner that found no groups.
    unresolved(
        &check(base(vec!["=a", "=b"], None), ["=large", "=small"]),
        "own groups",
    );
    unresolved(
        &check(base(vec!["=a", "=b"], Some(0)), ["=large", "=small"]),
        "own groups",
    );
    // Child rows with more levels than a set holds stratify nothing.
    let overflow = check(base(vec!["=a", "=b"], Some(1)), ["&-1", "&3"]);
    assert!(
        matches!(overflow.verdict, Verdict::Unresolved { .. }),
        "{overflow:?}"
    );
    assert_eq!(overflow.metrics["candidates_truncated"].get(), 1.0);
}

#[test]
fn fb_naive_forecasts() {
    let series = |f: &dyn Fn(usize) -> f64, n: usize| -> Vec<FiniteF64> {
        (0..n).map(|i| FiniteF64::new(f(i)).unwrap()).collect()
    };
    let best = |f: &dyn Fn(usize) -> f64, season| {
        let (rule, values) = best_naive_forecast(&series(f, 70), 10, season).unwrap();
        let errors = values
            .iter()
            .enumerate()
            .map(|(h, v)| (v.get() - f(70 + h)).abs())
            .fold(0.0, f64::max);
        (rule, errors)
    };
    let (rule, error) = best(&|i| [5.0, 1.0, 1.0, 2.0, 9.0, 4.0, 4.0][i % 7], 7);
    assert_eq!((rule, error), (NaiveForecast::SeasonalNaive, 0.0));
    let (rule, error) = best(&|i| 3.0 + 0.5 * i as f64, 1);
    assert_eq!(rule, NaiveForecast::Drift);
    assert!(error < 1e-9);
    // Majority class of a rare label.
    let (rule, _) = best(&|i| f64::from(u8::from(i % 10 == 3)), 1);
    assert_eq!(rule, NaiveForecast::Median);
    for (n, horizon, season) in [(4, 1, 1), (10, 0, 1), (10, 1, 0)] {
        assert!(best_naive_forecast(&series(&|i| i as f64, n), horizon, season).is_err());
    }
}

fn forecast_claim() -> Claim {
    Claim {
        statement: Redacted::literal("the model beats a naive forecast"),
        lineage: ClaimLineage {
            entity: TableRef {
                schema: None,
                name: "sales".to_owned(),
            },
            entity_key: vec!["store".to_owned()],
            measure: "revenue".to_owned(),
            features: vec!["promo".to_owned()],
            event_time: None,
            window: None,
        },
        measurement: Measurement {
            sql: Redacted::literal("SELECT block, outcome, prediction FROM forecasts"),
            transform: None,
            shape: SampleShape::PairedLosses,
        },
        test: StatTest::PairedSkill {
            resamples: 999,
            seed: 1,
        },
        direction: Direction::Greater,
        min_effect: MinEffect::Relative {
            value: FiniteF64::ZERO,
        },
    }
}

fn losses(outcome: &[f64], prediction: &[Option<f64>]) -> EvidenceSet {
    let blocks = (0..outcome.len()).map(|i| i.to_string());
    let prediction: ArrayRef = Arc::new(Float64Array::from(prediction.to_vec()));
    BTreeMap::from([(
        "fb4.losses".to_owned(),
        table(vec![
            ("block", text(blocks)),
            ("outcome", real(outcome.iter().copied())),
            ("prediction", prediction),
        ]),
    )])
}

/// P2-H4. The claim gives outcomes and predictions; the verifier computes both losses, and a row
/// without a prediction is not a perfect one.
#[test]
fn fb_forecast_claims_cannot_supply_their_baseline_or_hide_losses() {
    let id = localrsi_types::id::HypothesisId([9; 16]);
    let claim = forecast_claim();
    // A noisy level: the best simple rule is a mean and misses by the noise.
    let outcome: Vec<f64> = (0..80)
        .map(|i| 100.0 + 10.0 * (i as f64 * 1.7).sin())
        .collect();
    let perfect: Vec<Option<f64>> = outcome.iter().copied().map(Some).collect();
    let pass = super::baseline::check(id, &claim, &losses(&outcome, &perfect)).unwrap();
    assert_eq!(pass.verdict, Verdict::Pass, "{pass:?}");
    // A constant far from every outcome loses to the simple rule.
    let constant = vec![Some(0.0); outcome.len()];
    let below = super::baseline::check(id, &claim, &losses(&outcome, &constant)).unwrap();
    assert_eq!(
        below.verdict,
        Verdict::Reject {
            check: CheckId::BelowBaseline
        }
    );
    // The repro: no prediction on the hard half of the rows.
    let hidden: Vec<Option<f64>> = perfect
        .iter()
        .enumerate()
        .map(|(i, p)| if i % 2 == 0 { *p } else { None })
        .collect();
    let finding = super::baseline::check(id, &claim, &losses(&outcome, &hidden)).unwrap();
    assert!(
        matches!(finding.verdict, Verdict::Unresolved { .. }),
        "{finding:?}"
    );
    assert_eq!(finding.metrics["rows_missing"].get(), 40.0);
    // One missing row in 80 is dropped in pairs and counted.
    let mut one = perfect.clone();
    one[40] = None;
    let finding = super::baseline::check(id, &claim, &losses(&outcome, &one)).unwrap();
    assert_eq!(finding.verdict, Verdict::Pass);
    assert_eq!(finding.metrics["rows_missing"].get(), 1.0);
    // A query that brings its own baseline loss is not read at all.
    let own: EvidenceSet = BTreeMap::from([(
        "fb4.losses".to_owned(),
        table(vec![
            ("block", text((0..80).map(|i| i.to_string()))),
            ("model_loss", real(vec![0.0; 80])),
            ("baseline_loss", real(vec![1.0; 80])),
        ]),
    )]);
    let finding = super::baseline::check(id, &claim, &own).unwrap();
    assert!(matches!(finding.verdict, Verdict::Unresolved { .. }));
}

fn forecast(labels: &[&str], outcome: &[f64], prediction: &[f64]) -> super::Finding {
    let id = localrsi_types::id::HypothesisId([9; 16]);
    let evidence = BTreeMap::from([(
        "fb4.losses".to_owned(),
        table(vec![
            ("block", text(labels)),
            ("outcome", real(outcome.iter().copied())),
            ("prediction", real(prediction.iter().copied())),
        ]),
    )]);
    super::baseline::check(id, &forecast_claim(), &evidence).unwrap()
}

/// `11e`, P2-H4: blocks were put in the byte order of their labels, `1, 10, 11, 2`, so the simple
/// rules saw a scrambled series and a prediction that only follows the trend looked skillful.
#[test]
fn fb_forecast_blocks_are_ordered_by_time_and_not_by_their_bytes() {
    // A straight line. The rule that goes on by the last step makes almost no error.
    let labels: Vec<String> = (1..=40).map(|i| i.to_string()).collect();
    let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
    let wobble = |i: usize| ((i * 7919) % 13) as f64 / 13.0 - 0.5;
    let outcome: Vec<f64> = (0..40).map(|i| 5.0 * i as f64 + wobble(i)).collect();
    // As good as drift, and far better than any rule on a scrambled series.
    let prediction: Vec<f64> = (0..40)
        .map(|i| 5.0 * i as f64 + 2.0 * wobble(i + 5))
        .collect();
    let found = forecast(&labels, &outcome, &prediction);
    assert_eq!(
        found.verdict,
        Verdict::Reject {
            check: CheckId::BelowBaseline
        },
        "{found:?}"
    );
    // The rows may come in any order.
    let mut order: Vec<usize> = (0..40).collect();
    order.sort_by_key(|i| labels[*i]);
    assert_ne!(order, (0..40).collect::<Vec<_>>());
    let pick = |values: &[f64]| order.iter().map(|i| values[*i]).collect::<Vec<f64>>();
    let sorted: Vec<&str> = order.iter().map(|i| labels[*i]).collect();
    let again = forecast(&sorted, &pick(&outcome), &pick(&prediction));
    assert_eq!(again.verdict, found.verdict);
    assert_eq!(again.metrics["skill"], found.metrics["skill"]);
}

/// `11e`, P2-H4: the season was always 1. A series that repeats every second block is known two
/// blocks ahead, and predicting it is no skill.
#[test]
fn fb_forecast_seasons_come_from_the_series() {
    let labels: Vec<String> = (0..40).map(|i| i.to_string()).collect();
    let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
    let mut random = crate::math::Random::new("test.season", &[]);
    for season in [2usize, 3, 7] {
        // Knows the season, and errs like the seasonal rule: by another draw of the noise.
        let mut series = || -> Vec<f64> {
            (0..40)
                .map(|i| if i % season == 0 { 100.0 } else { 0.0 } + random.normal())
                .collect()
        };
        let (outcome, prediction) = (series(), series());
        let found = forecast(&labels, &outcome, &prediction);
        assert_eq!(
            found.verdict,
            Verdict::Reject {
                check: CheckId::BelowBaseline
            },
            "season {season}: {found:?}"
        );
    }
    // A perfect series leaves nothing to predict.
    let exact: Vec<f64> = (0..40).map(|i| (i % 2) as f64).collect();
    let found = forecast(&labels, &exact, &exact);
    assert!(!matches!(found.verdict, Verdict::Pass), "{found:?}");
}

/// P5-C2a-fix3 #7: whole-number labels had only the seasons 2 to 7, so a prediction that knew the
/// day of an hourly series beat every simple rule. A day is 24 hours, whatever the labels count,
/// and the event times of the blocks name steps that are on no usual clock.
#[test]
fn fix3_7_hourly_whole_numbers_have_the_season_of_a_day() {
    let hours: Vec<String> = (0..480).map(|hour| hour.to_string()).collect();
    let hours: Vec<&str> = hours.iter().map(String::as_str).collect();
    let mut random = crate::math::Random::new("test.fix3.7", &[]);
    let mut daily = |season: usize| -> Vec<f64> {
        (0..480)
            .map(|i| 50.0 * (std::f64::consts::TAU * (i % season) as f64 / season as f64).sin())
            .map(|value| value + random.normal())
            .collect()
    };
    // Knows the hour of the day, and errs like the seasonal rule: by another draw of the noise.
    let (outcome, prediction) = (daily(24), daily(24));
    let found = forecast(&hours, &outcome, &prediction);
    let below = Verdict::Reject {
        check: CheckId::BelowBaseline,
    };
    assert_eq!(found.verdict, below, "{found:?}");
    // Blocks of 2.4 hours are 10 to a day, and no usual season is a multiple of 10. Only their
    // event times say what they are.
    let (outcome, prediction) = (daily(10), daily(10));
    let without = forecast(&hours, &outcome, &prediction);
    assert_eq!(without.verdict, Verdict::Pass, "{without:?}");
    let id = localrsi_types::id::HypothesisId([9; 16]);
    let starts =
        |late: f64| (0..480).map(move |i| 1.7e9 + i as f64 * 8_640.0 + late * (i % 5) as f64);
    let evidence = BTreeMap::from([
        (
            "fb4.losses".to_owned(),
            table(vec![
                ("block", text(&hours)),
                ("outcome", real(outcome.iter().copied())),
                ("prediction", real(prediction.iter().copied())),
            ]),
        ),
        (
            super::plan::BLOCKS_KEY.to_owned(),
            table(vec![
                ("block", text(&hours)),
                ("first", real(starts(300.0))),
                ("last", real(starts(300.0).map(|t| t + 1_500.0))),
            ]),
        ),
    ]);
    assert!(super::baseline::chronology(&evidence).unwrap().is_none());
    let with = super::baseline::check(id, &forecast_claim(), &evidence).unwrap();
    assert_eq!(with.verdict, below, "{with:?}");
}

/// P5-C2a-fix4 #7 (Astra's repro): `y = (t % 24)^2` for `t in 0..34` repeats every 24 hours.
/// A season took part only if half of the history came after it, so the daily season of 34
/// hourly blocks, with 10 blocks a day apart, was never a baseline, and a prediction that knew
/// the hour passed. Every season with 8 such pairs takes part now, scored on its own blocks.
#[test]
fn fix4_7_a_daily_season_of_34_hourly_blocks_is_a_baseline() {
    let hours: Vec<String> = (0..34).map(|t| t.to_string()).collect();
    let daily = |t: usize| ((t % 24) * (t % 24)) as f64;
    // The seasonal rule makes no error on the 10 blocks after the first day.
    let exact: Vec<f64> = (0..34).map(daily).collect();
    let losses = super::forecast_losses(&hours, &exact, &exact).unwrap();
    assert_eq!(losses.baseline_total(), 0.0);
    let labels: Vec<&str> = hours.iter().map(String::as_str).collect();
    let found = forecast(&labels, &exact, &exact);
    assert_eq!(
        found.verdict,
        Verdict::Reject {
            check: CheckId::TrivialTask
        },
        "{found:?}"
    );
    // With a little noise, a prediction that knows the hour errs like the seasonal rule, and
    // does not beat it.
    let wobble = |i: usize| ((i * 7919) % 13) as f64 / 13.0 - 0.5;
    let outcome: Vec<f64> = (0..34).map(|t| daily(t) + wobble(t)).collect();
    let prediction: Vec<f64> = (0..34).map(|t| daily(t) + wobble(t + 5)).collect();
    let found = forecast(&labels, &outcome, &prediction);
    assert_eq!(
        found.verdict,
        Verdict::Reject {
            check: CheckId::BelowBaseline
        },
        "{found:?}"
    );
    // Its p over the 10 blocks after the first day does not reach the one-sided 0.025.
    assert!(found.metrics["skill_p"].get() > 0.025, "{found:?}");
}

/// P5-C2a-fix4 #7 (shared suffix): every candidate rule must be scored on the same shared suffix
/// (`common_start..`). When `y = t^2` during the first 24 hours and then `y = (22 + t % 2)^2` for
/// the final 10 hours with prediction `y + 1`, the 2-hour seasonal baseline is exact on the shared
/// final 10 blocks and must win over drift instead of being penalized by warmup hours 5..23.
#[test]
fn fix4_7_all_rules_are_scored_on_the_same_shared_suffix() {
    let hours: Vec<String> = (0..34).map(|t| t.to_string()).collect();
    let labels: Vec<&str> = hours.iter().map(String::as_str).collect();
    let outcome: Vec<f64> = (0..34)
        .map(|t| {
            let base = if t < 24 { t } else { 22 + (t % 2) };
            (base * base) as f64
        })
        .collect();
    let prediction: Vec<f64> = outcome.iter().map(|y| y + 1.0).collect();
    let losses = super::forecast_losses(&hours, &outcome, &prediction).unwrap();
    assert_eq!(losses.baseline_total(), 0.0);
    let found = forecast(&labels, &outcome, &prediction);
    assert_eq!(
        found.verdict,
        Verdict::Reject {
            check: CheckId::TrivialTask
        },
        "{found:?}"
    );
    // A single late event in the final hourly block (`+3590 s`) must not skew cadence inference
    // to an adjacent non-standard week divisor (such as 3,780 s) and drop the 24-hour season.
    let mut first: Vec<f64> = (0..34).map(|t| (t * 3_600) as f64).collect();
    first[33] += 3_590.0;
    assert_eq!(super::timeline::cadence(&hours, &first), Some(3_600));
}

/// P5-C2a-fix3 #7: a missing block was looked up one season at a time back to the first one, so
/// the valid labels `0..20` and `1000000000000..` took about 1.4e11 lookups for one forecast. The
/// blocks seen are indexed by their remainder, and each forecast is one lookup per rule.
#[test]
fn fix3_7_sparse_whole_number_labels_are_forecast_in_linear_time() {
    let far = 1_000_000_000_000_i64;
    let labels: Vec<String> = (0..20)
        .chain((0..20).map(|i| far + i))
        .map(|label| label.to_string())
        .collect();
    let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
    let mut random = crate::math::Random::new("test.fix3.7.sparse", &[]);
    let outcome: Vec<f64> = (0..40).map(|_| 100.0 + 10.0 * random.normal()).collect();
    let prediction: Vec<f64> = outcome.iter().map(|y| y + 0.5 * random.normal()).collect();
    let losses = super::forecast_losses(
        &labels
            .iter()
            .map(|label| (*label).to_owned())
            .collect::<Vec<_>>(),
        &outcome,
        &prediction,
    )
    .unwrap();
    assert!(losses.baseline_total().is_finite() && losses.baseline_total() > 0.0);
    let found = forecast(&labels, &outcome, &prediction);
    assert_eq!(found.verdict, Verdict::Pass, "{found:?}");
    // A season of seven is answered by the block a whole number of weeks back, or the last one.
    let mut history = super::baseline::History::new(&[7]);
    history.add(0, 1.0);
    history.add(3, 2.0);
    history.add(far, 4.0);
    let seasonal = super::baseline::Rule::Seasonal(7);
    assert_eq!(history.predict(seasonal, far + 1), Some(4.0));
    assert_eq!(history.predict(seasonal, 7), Some(1.0));
    assert_eq!(history.predict(seasonal, far + 7), Some(4.0));
    // A week before 9 is 2, and no block has its remainder: the last value answers.
    assert_eq!(history.predict(seasonal, 9), Some(4.0));
    // A week before 17 is 10, which is missing, and the week before that answers.
    assert_eq!(history.predict(seasonal, 17), Some(2.0));
}

/// `11e`, P2-H4: the label `!` was the code for null. It is a label like any other, which names no
/// time, and a null is a null.
#[test]
fn fb_a_literal_exclamation_mark_is_no_null() {
    let mut labels: Vec<String> = (0..40).map(|i| i.to_string()).collect();
    let outcome: Vec<f64> = (0..40).map(|i| 10.0 + ((i * 7919) % 101) as f64).collect();
    labels[39] = "!".to_owned();
    let marked: Vec<&str> = labels.iter().map(String::as_str).collect();
    let found = forecast(&marked, &outcome, &outcome);
    assert!(
        matches!(found.verdict, Verdict::Unresolved { .. }),
        "{found:?}"
    );
    assert!(!found.metrics.contains_key("rows_missing"));
    // A null label is dropped with its row and counted.
    let blocks: ArrayRef = Arc::new(arrow_array::StringArray::from(
        (0..40)
            .map(|i| (i != 39).then(|| i.to_string()))
            .collect::<Vec<_>>(),
    ));
    let result = table(vec![
        ("block", blocks),
        ("outcome", real(outcome.iter().copied())),
        ("prediction", real(outcome.iter().copied())),
    ]);
    let frame = super::evidence::Frame::of(&result);
    assert_eq!(frame.labels("block").unwrap()[39], None);
    assert!(frame.text("block").is_err(), "a null is no text");
    let id = localrsi_types::id::HypothesisId([9; 16]);
    let evidence = BTreeMap::from([("fb4.losses".to_owned(), result)]);
    let found = super::baseline::check(id, &forecast_claim(), &evidence).unwrap();
    assert_eq!(found.metrics["rows_missing"].get(), 1.0);
}

/// `11e`, P2-H4: a label is a part of the claim's SQL. Its order, and the distance it claims, must
/// be the ones of the event time of its rows.
#[test]
fn fb_forecast_labels_must_follow_the_event_time() {
    let day = 86_400.0;
    let found = |labels: &[&str], days: &[(f64, f64)]| {
        let evidence = BTreeMap::from([(
            super::plan::BLOCKS_KEY.to_owned(),
            table(vec![
                ("block", text(labels)),
                ("first", real(days.iter().map(|d| d.0 * day))),
                ("last", real(days.iter().map(|d| d.1 * day))),
            ]),
        )]);
        super::baseline::chronology(&evidence).unwrap()
    };
    let weeks = [(0.0, 6.5), (7.1, 13.0), (14.0, 20.9), (21.2, 27.0)];
    assert!(
        found(
            &["2024-01-01", "2024-01-08", "2024-01-15", "2024-01-22"],
            &weeks
        )
        .is_none()
    );
    assert!(found(&["1", "2", "3", "4"], &weeks).is_none());
    for labels in [
        // Two blocks changed places, so that the future is history.
        ["2024-01-01", "2024-01-15", "2024-01-08", "2024-01-22"],
        // Blocks that follow each other look far apart, so that no season is found.
        ["1", "2", "3", "900"],
        // No time at all.
        ["a", "b", "c", "d"],
    ] {
        let finding = found(&labels, &weeks).unwrap();
        assert!(
            matches!(finding.verdict, Verdict::Unresolved { .. }),
            "{labels:?}: {finding:?}"
        );
    }
    // Blocks that overlap in time have no order.
    let overlapping = [(0.0, 9.0), (7.1, 13.0), (14.0, 20.9), (21.2, 27.0)];
    assert!(found(&["1", "2", "3", "4"], &overlapping).is_some());
    // Without event times nothing says which block came first.
    assert!(
        super::baseline::chronology(&BTreeMap::new())
            .unwrap()
            .is_some()
    );
}

/// P2-H4. The strict reader refuses a null; only verifier totals read null as 0.
#[test]
fn fb_evidence_nulls_are_not_zero() {
    let column: ArrayRef = Arc::new(Float64Array::from(vec![Some(1.0), None]));
    let result = table(vec![("x", column)]);
    let frame = super::evidence::Frame::of(&result);
    assert!(frame.numbers("x").is_err());
    assert_eq!(frame.sums("x").unwrap(), [1.0, 0.0]);
    assert_eq!(frame.optional_numbers("x").unwrap(), [Some(1.0), None]);
}

/// P2-H3. ST-21 on the counts of the frozen independence query.
#[test]
fn fb_independence_counts() {
    let counts =
        |n: i64, entities: i64| table(vec![("n", whole([n])), ("entities", whole([entities]))]);
    assert!(super::check_independence(&counts(1_000, 1_000)).is_ok());
    assert!(super::check_independence(&counts(1_100, 1_000)).is_ok());
    assert!(matches!(
        super::check_independence(&counts(5_000, 1_000)),
        Err(localrsi_types::error::VerifyError::PseudoReplication { .. })
    ));
    assert!(super::check_independence(&counts(0, 0)).is_ok());
    // `11e`, P2-H3: 1,000 patients with one visit and 20 with ten have 1.18 visits each on
    // average. Inside the group of the 20 they have ten.
    let full = |n: i64, entities: i64, crowded: f64, claimed: i64, other: i64| {
        table(vec![
            ("n", whole([n])),
            ("entities", whole([entities])),
            ("crowded", real([crowded])),
            ("claimed", whole([claimed])),
            ("other", whole([other])),
        ])
    };
    use localrsi_types::error::VerifyError as E;
    assert!(super::check_independence(&full(1_200, 1_020, 1.18, 1_200, 0)).is_ok());
    assert!(matches!(
        super::check_independence(&full(1_200, 1_020, 10.0, 1_200, 0)),
        Err(E::PseudoReplication { rows_per_entity }) if rows_per_entity == 10.0
    ));
    // An `n` above the number of values, and successes that are not 0 or 1.
    for refused in [
        full(1_000, 1_000, 1.0, 1_001, 0),
        full(1_000, 1_000, 1.0, 1_000, 1),
    ] {
        assert!(matches!(
            super::check_independence(&refused),
            Err(E::ClaimRoles { .. })
        ));
    }
    assert!(super::check_independence(&table(vec![("n", whole([3]))])).is_err());
}

// ---------------------------------------------------------------- `11d`, P5-A

/// The claim's own query, `n` rows with this mean per group.
fn repeated(a: (i64, f64), b: (i64, f64)) -> localrsi_types::data::QueryResult {
    table(vec![
        ("grp", text(["a", "b"])),
        ("n", whole([a.0, b.0])),
        ("mean", real([a.1, b.1])),
        ("variance", real([1.0, 1.0])),
    ])
}

/// Forty quiet days with 50 rows per group, and `shifted` rows of each day a hundred times larger.
fn scale_world(shifted: impl Fn(i64) -> i64) -> (Claim, EvidenceSet) {
    let mut claim = forecast_claim();
    claim.test = StatTest::WelchT;
    claim.measurement.shape = SampleShape::GroupedMoments;
    claim.lineage.event_time = Some("sold_at".to_owned());
    let days = || (0..40i64).flat_map(|day| [(day, "=A"), (day, "=B")]);
    let each = |value: i64| whole(days().map(|_| value));
    let series = table(vec![
        ("x1", text(days().map(|(_, level)| level))),
        ("x2", text(days().map(|_| ""))),
        ("bucket", whole(days().map(|(day, _)| 20_000 + day))),
        ("n_rows", each(50)),
        ("n", each(50)),
        (
            "sum_y",
            real(days().map(|(_, level)| if level == "=A" { 55.0 } else { 50.0 })),
        ),
        (
            "sum_y2",
            real(days().map(|(_, level)| if level == "=A" { 110.5 } else { 100.0 })),
        ),
        ("n_keys", each(50)),
        ("x_null", each(0)),
    ]);
    // Logarithms around the median: the usual values scatter by 0.1, the shifted ones around 2.
    let count = |day: i64| shifted(day) as f64;
    let day = |f: &dyn Fn(i64) -> f64| real((0..40).map(f));
    let scale = table(vec![
        ("bucket", whole((0..40).map(|day| 20_000 + day))),
        ("n_usual", day(&|d| 100.0 - count(d))),
        ("s_usual", day(&|_| 0.0)),
        ("s2_usual", day(&|d| 0.01 * (100.0 - count(d)))),
        ("n_low", day(&|_| 0.0)),
        ("s_low", day(&|_| 0.0)),
        ("s2_low", day(&|_| 0.0)),
        ("n_high", day(&count)),
        ("s_high", day(&|d| 2.0 * count(d))),
        ("s2_high", day(&|d| 4.01 * count(d))),
    ]);
    let evidence = BTreeMap::from([
        ("fb1.series.day".to_owned(), series),
        ("fb1.scale.day".to_owned(), scale),
    ]);
    (claim, evidence)
}

fn outage(claim: &Claim, evidence: &EvidenceSet) -> super::Finding {
    super::etl::check(claim, evidence).unwrap()
}

/// `11d`, P5-A, E5: a detected unit break without the claim repeated over repaired rows left the
/// falsifier passing.
#[test]
fn d4_a_unit_break_without_its_repair_is_unresolved() {
    // Four days on which 95 of 100 values are in cents: nearly the whole of each day.
    let (claim, evidence) = scale_world(|day| if (10..14).contains(&day) { 95 } else { 0 });
    let raw = || repeated((2_000, 1.1), (2_000, 1.0));
    let with = |repairs: Vec<(&str, localrsi_types::data::QueryResult)>| {
        let mut evidence = evidence.clone();
        for (key, answer) in repairs {
            evidence.insert(format!("fb1.claim.{key}"), answer);
        }
        outage(&claim, &evidence)
    };
    let open = |finding: &super::Finding| matches!(finding.verdict, Verdict::Unresolved { .. });
    let missing = with(vec![]);
    assert!(open(&missing), "{missing:?}");
    assert_eq!(missing.metrics["unit_break_rows"].get(), 380.0);
    assert_eq!(missing.metrics["unit_break_days"].get(), 4.0);
    assert!(
        missing.metrics["unit_break_bulk"].get() >= 0.9,
        "{missing:?}"
    );
    // The repair of the side that was not detected answers nothing.
    let other = with(vec![("raw", raw()), ("scaled_low", raw())]);
    assert!(open(&other), "{other:?}");
    // Repeated without the shifted rows, the claim decides.
    let gone = with(vec![
        ("raw", raw()),
        ("scaled_high", repeated((1_620, 1.0), (2_000, 1.0))),
    ]);
    assert_eq!(
        gone.verdict,
        Verdict::Reject {
            check: CheckId::RowCountCliff
        }
    );
    let holds = with(vec![
        ("raw", raw()),
        ("scaled_high", repeated((1_620, 1.1), (2_000, 1.0))),
    ]);
    assert_eq!(holds.verdict, Verdict::Pass, "{holds:?}");
}

/// [`super::plan::REFERENCE_KEY`] for [`scale_world`]: `shifted` rows of each day are off the
/// usual scale, `off` of them also off their own reference, and the ratio to the reference
/// spreads by `spread` where the values themselves spread by 0.1.
fn reference_frame(
    shifted: impl Fn(i64) -> i64,
    off: impl Fn(i64) -> i64,
    spread: f64,
) -> localrsi_types::data::QueryResult {
    let count = |day: i64| shifted(day) as f64;
    let day = |f: &dyn Fn(i64) -> f64| real((0..40).map(f));
    table(vec![
        ("bucket", whole((0..40).map(|day| 20_000 + day))),
        ("n_usual", day(&|d| 100.0 - count(d))),
        ("s_usual", day(&|_| 0.0)),
        ("s2_usual", day(&|d| 0.01 * (100.0 - count(d)))),
        ("q_usual", day(&|_| 0.0)),
        ("q2_usual", day(&|d| spread * spread * (100.0 - count(d)))),
        ("n_low", day(&|_| 0.0)),
        ("r_low", day(&|_| 0.0)),
        ("n_high", day(&count)),
        ("r_high", day(&|d| off(d) as f64)),
    ])
}

/// P5-C2a-fix4 #6: displacement alone is no unit evidence. Thirty premium purchases that replace
/// thirty ordinary ones, ten on each of three days of 100, look like a part of those days in
/// another unit, and so does a quarter of four days. Without independent evidence the effect
/// that needs them is undecided, never refuted. A reference in the unit of the outcome, like
/// the list price of each order's product, decides: off it by the break, the values are in
/// another unit; on it, they are real purchases of something expensive.
#[test]
fn fix4_6_a_partial_unit_break_is_refuted_only_against_a_reference_in_its_unit() {
    let judge = |shifted: &dyn Fn(i64) -> i64, reference| {
        let (claim, mut evidence) = scale_world(shifted);
        let rows: i64 = (0..40).map(shifted).sum();
        for (key, answer) in [
            ("raw", repeated((2_000, 1.1), (2_000, 1.0))),
            ("scaled_high", repeated((2_000 - rows, 1.0), (2_000, 1.0))),
        ] {
            evidence.insert(format!("fb1.claim.{key}"), answer);
        }
        if let Some(reference) = reference {
            evidence.insert(super::plan::REFERENCE_KEY.to_owned(), reference);
        }
        outage(&claim, &evidence)
    };
    let open = |finding: &super::Finding| matches!(finding.verdict, Verdict::Unresolved { .. });
    let refuted = Verdict::Reject {
        check: CheckId::RowCountCliff,
    };
    // Astra's repro: ten of 100 on each of three days, and the days are no larger than others.
    let premium = |day: i64| if (20..23).contains(&day) { 10 } else { 0 };
    let replaced = judge(&premium, None);
    assert!(open(&replaced), "{replaced:?}");
    assert!(replaced.metrics["unit_break_displaced"].get() >= 0.5);
    assert!(replaced.metrics["unit_break_bulk"].get() < 0.9);
    assert_eq!(replaced.metrics["unit_break_rows"].get(), 30.0);
    // The same with a reference that they agree with: a premium product at its own price.
    let agrees = judge(&premium, Some(reference_frame(premium, |_| 0, 0.03)));
    assert!(open(&agrees), "{agrees:?}");
    assert_eq!(agrees.metrics["unit_break_referenced"].get(), 0.0);
    // A quarter of four days: undecided without a reference, refuted against one it is off.
    let quarter = |day: i64| if (10..14).contains(&day) { 25 } else { 0 };
    assert!(open(&judge(&quarter, None)));
    let off = judge(&quarter, Some(reference_frame(quarter, quarter, 0.03)));
    assert_eq!(off.verdict, refuted, "{off:?}");
    assert_eq!(off.metrics["unit_break_referenced"].get(), 1.0);
    // A reference whose ratio spreads like the values says nothing about what a value should be.
    let loose = judge(&quarter, Some(reference_frame(quarter, quarter, 0.1)));
    assert!(open(&loose), "{loose:?}");
    assert!(!loose.metrics.contains_key("unit_break_referenced"));
    // Nearly the whole of each day moved: that is a unit, with or without a reference.
    let bulk = |day: i64| if (10..14).contains(&day) { 95 } else { 0 };
    assert_eq!(judge(&bulk, None).verdict, refuted);
}

/// `11d`, P5-A, E5: ten real orders at a hundred times the usual price are no unit break. On ten
/// days they are nothing at all, and on one day no query can tell, so nobody is accused.
#[test]
fn d4_real_premium_orders_are_not_taken_for_a_unit_break() {
    let judge = |shifted: &dyn Fn(i64) -> i64| {
        let (claim, mut evidence) = scale_world(shifted);
        for (key, answer) in [
            ("raw", repeated((2_000, 1.1), (2_000, 1.0))),
            ("scaled_high", repeated((1_990, 1.0), (2_000, 1.0))),
        ] {
            evidence.insert(format!("fb1.claim.{key}"), answer);
        }
        outage(&claim, &evidence)
    };
    let spread = judge(&|day| i64::from(day % 4 == 0));
    assert_eq!(spread.verdict, Verdict::Pass, "{spread:?}");
    assert!(!spread.metrics.contains_key("unit_break_rows"));
    let together = judge(&|day| if day == 17 { 10 } else { 0 });
    assert!(
        matches!(together.verdict, Verdict::Unresolved { .. }),
        "{together:?}"
    );
    assert_eq!(together.metrics["unit_break_rows"].get(), 10.0);
}

/// `11d`, P5-A: some calls came after the visit they belong to. A repeat that is too weak to show
/// the effect at all says nothing. P5-C2a-fix4 #5: neither does an approximate one, in which a key
/// had more sets of known calls than the repeat tells apart, nor a claim that could not be
/// repeated. Only an exact repeat passes or refutes.
#[test]
fn d5_an_inconclusive_repeat_of_late_children_is_unresolved() {
    let mut claim = forecast_claim();
    claim.test = StatTest::WelchT;
    claim.measurement.shape = SampleShape::GroupedMoments;
    let judge = |inexact: Option<i64>, raw: Option<_>, known: Option<_>| {
        let mut children = vec![("n", whole([400])), ("late", whole([100]))];
        if let Some(inexact) = inexact {
            children.push(("inexact", whole([inexact])));
        }
        let mut evidence: EvidenceSet = BTreeMap::from([
            (
                "fb3.null.00:promo".to_owned(),
                table(vec![
                    ("n", whole([200])),
                    ("sum_y", real([20.0])),
                    ("sum_y2", real([220.0])),
                    ("n_null", real([0.0])),
                    ("sum_y_null", real([0.0])),
                ]),
            ),
            ("fb3.children.00:promo".to_owned(), table(children)),
        ]);
        if let (Some(raw), Some(known)) = (raw, known) {
            evidence.insert("fb3.claim.raw".to_owned(), raw);
            evidence.insert("fb3.claim.known.00:promo".to_owned(), known);
        }
        super::leakage::check(&claim, &evidence).unwrap().verdict
    };
    let strong = || Some(repeated((100, 1.0), (100, 0.0)));
    let nothing = || Some(repeated((100, 0.1), (100, 0.0)));
    let late = Verdict::Reject {
        check: CheckId::AvailabilityTime,
    };
    let open = |verdict: Verdict| matches!(verdict, Verdict::Unresolved { .. });
    // The claim has no effect to begin with, so its loss cannot be observed.
    assert!(open(judge(Some(0), nothing(), nothing())));
    // Exact: every row lost only the calls that came after it, and the effect is gone.
    assert_eq!(judge(Some(0), strong(), nothing()), late);
    // Exact, and the effect is the same without them, so it does not need them.
    assert_eq!(judge(Some(0), strong(), strong()), Verdict::Pass);
    // Approximate: a key had more sets of known calls than parts. Failing or holding, undecided.
    assert!(open(judge(Some(1), strong(), nothing())));
    assert!(open(judge(Some(1), strong(), strong())));
    // Nothing shows that the repeat is exact, or there is no repeat at all.
    assert!(open(judge(None, strong(), strong())));
    assert!(open(judge(Some(0), None, None)));
}
