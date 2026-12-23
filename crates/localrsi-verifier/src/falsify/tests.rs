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
    // An arm of 40 rows can never fill two strata of 30: a matter of size, said as such.
    let small = simpson::check(&claim, &evidence([20, 20], [330, 330])).unwrap();
    assert!(!small.applicable, "{small:?}");
    assert_eq!(small.metrics["smaller_arm_rows"].get(), 40.0);
    // Two strata that can be compared decide as before.
    let usable = simpson::check(&claim, &evidence([200, 150], [150, 200])).unwrap();
    assert_eq!(usable.verdict, Verdict::Pass, "{usable:?}");
    assert!(usable.applicable);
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
    let blocks = (0..outcome.len()).map(|i| format!("w{i:03}"));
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
            ("block", text((0..80).map(|i| format!("w{i:03}")))),
            ("model_loss", real(vec![0.0; 80])),
            ("baseline_loss", real(vec![1.0; 80])),
        ]),
    )]);
    let finding = super::baseline::check(id, &claim, &own).unwrap();
    assert!(matches!(finding.verdict, Verdict::Unresolved { .. }));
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
    assert!(super::check_independence(&table(vec![("n", whole([3]))])).is_err());
}
