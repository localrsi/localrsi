//! The verifier's hot paths, through its public interface.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use localrsi_types::{
    data::TableRef,
    id::{ContentHash, HypothesisId},
    num::FiniteF64,
    redact::Redacted,
    verify::*,
};
use localrsi_verifier::StandardVerifier;

fn claim(test: StatTest) -> (Registration, Claim) {
    let claim = Claim {
        statement: Redacted::literal("a claim"),
        lineage: ClaimLineage {
            entity: TableRef {
                schema: None,
                name: "events".to_owned(),
            },
            entity_key: vec!["id".to_owned()],
            measure: "y".to_owned(),
            features: vec!["x".to_owned()],
            event_time: None,
            window: None,
        },
        measurement: Measurement {
            sql: Redacted::literal("SELECT 1"),
            transform: None,
            shape: SampleShape::Contingency,
        },
        test,
        direction: Direction::TwoSided,
        min_effect: MinEffect::Relative {
            value: FiniteF64::ZERO,
        },
    };
    let registration = Registration {
        hypothesis_id: HypothesisId([0; 16]),
        claim_hash: ContentHash::of_json("localrsi.claim.v1", &claim).unwrap(),
    };
    (registration, claim)
}

/// Numbers that look random and are the same every time.
fn values(n: u64, shift: f64) -> Vec<FiniteF64> {
    (0..n)
        .map(|i| {
            let mixed = i.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40;
            FiniteF64::new(mixed as f64 / 1e4 + shift).unwrap()
        })
        .collect()
}

fn tests(c: &mut Criterion) {
    let contingency = |counts: [u64; 4]| TestSample::Contingency {
        rows: 2,
        cols: 2,
        counts: counts.to_vec(),
    };
    let groups = |n| TestSample::Values {
        a: values(n, 0.0),
        b: values(n, 20.0),
    };
    let cases = [
        (
            "fisher_small",
            StatTest::FisherExact,
            contingency([12, 5, 3, 14]),
        ),
        (
            "fisher_100k",
            StatTest::FisherExact,
            contingency([20_100, 29_900, 19_800, 30_200]),
        ),
        ("mann_whitney_20k", StatTest::MannWhitneyU, groups(10_000)),
        ("welch_20k", StatTest::WelchT, groups(10_000)),
    ];
    for (name, test, sample) in cases {
        let (registration, claim) = claim(test);
        c.bench_function(name, |b| {
            b.iter(|| {
                StandardVerifier
                    .test(&registration, &claim, black_box(&sample))
                    .unwrap()
            });
        });
    }
}

fn grounding(c: &mut Criterion) {
    let values: Vec<GroundedValue> = (0..50)
        .map(|i| GroundedValue {
            label: format!("orders_{i}"),
            value: FiniteF64::new(1000.0 + 37.0 * f64::from(i)).unwrap(),
            unit: NumberUnit::Plain,
            finding: None,
            receipt: ContentHash::of_parts("bench", &[]),
            denominator: None,
        })
        .collect();
    let text = "Orders fell from 1,370 to 1,185, while refunds rose to 1.4k. ".repeat(20);
    c.bench_function("ground_1kb", |b| {
        b.iter(|| {
            StandardVerifier
                .ground(black_box(&text), None, &values, &[])
                .unwrap()
        });
    });
}

/// A knapsack with 30 items and two limits.
fn milp(c: &mut Criterion) {
    let decimal = |n: u64| n.to_string().parse().unwrap();
    let columns = (0..30u64)
        .map(|i| MilpColumn {
            name: format!("x{i}"),
            objective: decimal(10 + i * 7 % 23),
            lower: decimal(0),
            upper: Some(decimal(1)),
            integer: true,
        })
        .collect();
    let row = |factor: u64, bound| MilpRow {
        name: format!("limit{factor}"),
        terms: (0..30u32)
            .map(|i| (i, decimal(5 + u64::from(i) * factor % 19)))
            .collect(),
        relation: Relation::LessEqual,
        bound: decimal(bound),
    };
    let problem = MilpProblem {
        sense: Sense::Maximize,
        columns,
        rows: vec![row(11, 150), row(5, 160)],
        node_limit: 100_000,
        seed: 1,
        continuous_tolerance: "0.000000001".parse().unwrap(),
    };
    c.bench_function("milp_30x2", |b| {
        b.iter(|| StandardVerifier.solve_milp(black_box(&problem)).unwrap());
    });
}

criterion_group!(benches, tests, grounding, milp);
criterion_main!(benches);
