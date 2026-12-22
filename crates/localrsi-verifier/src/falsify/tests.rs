//! Reference values of the batteries. The planted traps are in `tests/falsifiers.rs`.

use std::collections::BTreeMap;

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
