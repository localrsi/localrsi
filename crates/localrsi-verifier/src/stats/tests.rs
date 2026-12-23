use std::f64::consts::LN_10;

use proptest::prelude::*;

use localrsi_types::num::{PValue, UnitF64};

use super::{rank::auc, regression::least_squares, *};
use crate::math::{Random, close};

const ID: HypothesisId = HypothesisId([7; 16]);

fn finite_all(values: &[f64]) -> Vec<FiniteF64> {
    values.iter().map(|v| FiniteF64::new(*v).unwrap()).collect()
}

fn groups(a: &[f64], b: &[f64]) -> TestSample {
    TestSample::Values {
        a: finite_all(a),
        b: finite_all(b),
    }
}

fn counts(cells: [u64; 4]) -> TestSample {
    TestSample::Contingency {
        rows: 2,
        cols: 2,
        counts: cells.to_vec(),
    }
}

fn two_sided(test: StatTest, sample: &TestSample) -> TestResult {
    run_reference(ID, test, Direction::TwoSided, sample).unwrap()
}

fn p_of(test: StatTest, sample: &TestSample) -> f64 {
    two_sided(test, sample).p.p()
}

// ---------------------------------------------------------------- vectors of section 2

#[test]
fn st_vectors_fisher() {
    for (table, wanted) in [
        ([1, 9, 11, 3], 2.759_456_185_22e-3),
        ([40, 0, 0, 40], 1.860_340_365_6e-23),
        ([600, 400, 500, 500], 8.453_719_674_49e-6),
        ([3000, 2000, 2500, 2500], 1.027_376_373_3e-23),
        ([500, 0, 0, 500], 7.399_507_995_63e-300),
    ] {
        // The specification prints 12 digits.
        close(p_of(StatTest::FisherExact, &counts(table)), wanted, 1e-10);
    }
    // Below the range of f64 the logarithm stays exact: p = 2 / C(4000, 2000).
    let p = two_sided(StatTest::FisherExact, &counts([2000, 0, 0, 2000])).p;
    let ln_choose: f64 = (1..=2000)
        .map(|i| (f64::from(2000 + i) / f64::from(i)).ln())
        .sum();
    close(p.log10_p(), (2f64.ln() - ln_choose) / LN_10, 1e-12);
    assert!(p.p() > 0.0 && p.log10_p() < -1200.0);
    // An empty margin.
    let empty = two_sided(StatTest::FisherExact, &counts([3, 4, 0, 0]));
    assert_eq!((empty.p.p(), empty.effect), (1.0, None));
    // Both one-sided tails, from the definition: 12 successes in 24, 1 of them in 10.
    let greater = run(
        ID,
        StatTest::FisherExact,
        Direction::Greater,
        &counts([1, 9, 11, 3]),
    );
    let less = run(
        ID,
        StatTest::FisherExact,
        Direction::Less,
        &counts([1, 9, 11, 3]),
    );
    let choose = |n: u32, k: u32| (0..k).fold(1.0, |c, i| c * f64::from(n - i) / f64::from(i + 1));
    let at = |k| choose(10, k) * choose(14, 12 - k) / choose(24, 12);
    close(less.unwrap().p.p(), at(0) + at(1), 1e-12);
    close(greater.unwrap().p.p(), 1.0 - at(0), 1e-12);
}

#[test]
fn st_vectors_welch() {
    let a = [
        27.5, 21.0, 19.0, 23.6, 17.0, 17.9, 16.9, 20.1, 21.9, 22.6, 23.1, 19.6, 19.0, 21.7, 21.4,
    ];
    let b = [
        27.1, 22.0, 20.8, 23.4, 23.4, 23.5, 25.8, 22.0, 24.8, 20.2, 21.9, 22.1, 22.9, 30.0, 23.9,
    ];
    let result = two_sided(StatTest::WelchT, &groups(&a, &b));
    close(result.statistic.get(), -2.835_263_800_664, 1e-12);
    close(result.df.unwrap().get(), 27.713_625_968, 1e-10);
    close(result.p.p(), 8.452_732_437e-3, 1e-9);
    // The same from moments, and the direction halves it.
    let moment = |v: &[f64]| {
        let (mean, variance) = crate::math::mean_variance(v);
        Moments {
            n: v.len() as u64,
            mean: FiniteF64::new(mean).unwrap(),
            variance: FiniteF64::new(variance).unwrap(),
        }
    };
    let moments = TestSample::Moments {
        a: moment(&a),
        b: moment(&b),
    };
    close(p_of(StatTest::WelchT, &moments), result.p.p(), 1e-10);
    let less = run(ID, StatTest::WelchT, Direction::Less, &moments).unwrap();
    close(less.p.p(), result.p.p() / 2.0, 1e-10);
    // Constant groups.
    assert_eq!(p_of(StatTest::WelchT, &groups(&[2.0; 3], &[2.0; 4])), 1.0);
    let unequal = run(
        ID,
        StatTest::WelchT,
        Direction::TwoSided,
        &groups(&[2.0; 3], &[3.0; 4]),
    );
    assert!(matches!(unequal, Err(VerifyError::DegenerateVariance)));
    // t and df survive values near the limit of f64.
    let large = |v: &[f64]| v.iter().map(|x| x * 1e306).collect::<Vec<f64>>();
    let huge = two_sided(StatTest::WelchT, &groups(&large(&a), &large(&b)));
    close(huge.statistic.get(), result.statistic.get(), 1e-12);
}

#[test]
fn st_vectors_mann_whitney() {
    let u = |sample: &TestSample| {
        let result = two_sided(StatTest::MannWhitneyU, sample);
        (result.statistic.get(), result.p.p())
    };
    let (statistic, p) = u(&groups(
        &[19.0, 22.0, 16.0, 29.0, 24.0],
        &[20.0, 11.0, 17.0, 12.0],
    ));
    assert_eq!(statistic, 17.0);
    close(p, 1.0 / 9.0, 1e-12);
    let (statistic, p) = u(&groups(
        &[1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 4.0, 5.0],
        &[2.0, 3.0, 4.0, 4.0, 5.0, 5.0, 6.0, 6.0],
    ));
    assert_eq!(statistic, 13.5);
    close(p, 0.054_457_160_065, 1e-10);
    let block = |from: i32, n: i32| (from..from + n).map(f64::from).collect::<Vec<f64>>();
    let (statistic, p) = u(&groups(&block(1000, 200), &block(0, 200)));
    assert_eq!(statistic, 40_000.0);
    close(p, 4.830_856_39e-67, 1e-8);
    // Complete separation of large groups leaves the range of f64, not of the logarithm.
    let far = two_sided(
        StatTest::MannWhitneyU,
        &groups(&block(9000, 1500), &block(0, 1500)),
    );
    assert!(far.p.p() > 0.0 && far.p.log10_p() < -400.0);
    assert_eq!(u(&groups(&[1.0; 5], &[1.0; 9])).1, 1.0);
}

#[test]
fn st_vectors_chi_square() {
    let table = TestSample::Contingency {
        rows: 2,
        cols: 3,
        counts: vec![10, 20, 30, 6, 9, 17],
    };
    let result = two_sided(StatTest::ChiSquare, &table);
    close(result.statistic.get(), 0.271_574_651_504, 1e-11);
    close(result.p.p(), 0.873_028_283_38, 1e-10);
    assert_eq!(result.test, StatTest::ChiSquare);
    // Small expected counts: Fisher for 2x2, permutation for larger tables.
    let small = two_sided(StatTest::ChiSquare, &counts([1, 9, 11, 3]));
    let large = two_sided(StatTest::ChiSquare, &counts([10, 90, 110, 30]));
    assert_eq!(large.test, StatTest::ChiSquare);
    let sparse = counts([1, 5, 6, 1]);
    let replaced = two_sided(StatTest::ChiSquare, &sparse);
    assert_eq!(replaced.test, StatTest::FisherExact);
    assert!(
        replaced
            .warnings
            .contains(&TestWarning::SmallExpectedCounts)
    );
    close(replaced.p.p(), p_of(StatTest::FisherExact, &sparse), 1e-12);
    assert_eq!(small.test, StatTest::ChiSquare);
    let sparse = TestSample::Contingency {
        rows: 2,
        cols: 3,
        counts: vec![6, 1, 0, 0, 2, 7],
    };
    let replaced = two_sided(StatTest::ChiSquare, &sparse);
    assert!(matches!(replaced.test, StatTest::Permutation { .. }));
    assert!(
        replaced.p.p() < 0.01
            && replaced
                .warnings
                .contains(&TestWarning::SmallExpectedCounts)
    );
}

#[test]
fn st_vectors_wilson() {
    let interval = |x, n| {
        let (low, high) = wilson_interval(x, n).unwrap();
        (low.get(), high.get())
    };
    let (low, high) = interval(0, 10);
    assert_eq!(low, 0.0);
    close(high, 0.277_532_799_863, 1e-11);
    assert_eq!(interval(10, 10).1, 1.0);
    let (low, high) = interval(7, 10);
    close(low, 0.396_778_147_461, 1e-11);
    close(high, 0.892_208_732_594, 1e-11);
    let (low, high) = interval(1, 1_000_000);
    close(low, 1.765_245_77e-7, 1e-8);
    close(high, 5.664_911_80e-6, 1e-8);
    assert!(wilson_interval(2, 1).is_err() && wilson_interval(0, 0).is_err());
}

#[test]
fn st_vectors_regression() {
    let x: Vec<f64> = (1..=10).map(f64::from).collect();
    let y = [2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.1, 18.0, 20.2];
    let fit = least_squares(&y, std::slice::from_ref(&x)).unwrap();
    close(fit.slopes[0], 2.007_272_727_273, 1e-12);
    close(fit.classical[0], 0.018_242_323_568, 1e-10);
    close(fit.r_squared.sqrt(), 0.999_669_788_36, 1e-11);
    let t = fit.slopes[0] / fit.classical[0];
    close(
        crate::math::ln_t_two_sided(t, fit.df).exp(),
        5.199_666_23e-14,
        1e-8,
    );
    let design = |y: &[f64], columns: &[&[f64]]| TestSample::Design {
        y: finite_all(y),
        regressors: columns.iter().map(|c| finite_all(c)).collect(),
    };
    // Dependent columns are refused, not solved.
    let double: Vec<f64> = x.iter().map(|v| 2.0 * v + 1.0).collect();
    let run = |sample: &TestSample| run(ID, StatTest::OlsSlope, Direction::TwoSided, sample);
    assert!(run(&design(&y, &[&x, &double])).is_err());
    // Leverage 1 falls back to classical errors.
    let mut spike = [0.0; 10];
    spike[4] = 1.0;
    let result = run(&design(&y, &[&x, &spike])).unwrap();
    assert!(result.warnings.contains(&TestWarning::ClassicalErrors));
}

#[test]
fn st_vectors_correlation() {
    let pairs = |x: &[f64], y: &[f64]| TestSample::Pairs {
        x: finite_all(x),
        y: finite_all(y),
    };
    // The specification's vector is the t approximation; with 7 pairs the test itself is exact.
    let (x, y) = (
        [1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 7.0],
        [2.0, 1.0, 4.0, 3.0, 7.0, 7.0, 6.0],
    );
    let ranks = |v: &[f64]| {
        let (ranks, _) = rank::midranks(v);
        ranks.iter().map(|r| *r as f64).collect::<Vec<f64>>()
    };
    let approximate = p_of(StatTest::Pearson, &pairs(&ranks(&x), &ranks(&y)));
    close(approximate, 0.024_483_833_062, 1e-10);
    let exact = two_sided(StatTest::Spearman, &pairs(&x, &y));
    close(exact.statistic.get(), 0.818_181_818_182, 1e-11);
    assert!((0.02..0.05).contains(&exact.p.p()));
    // All 5! orders: only two reach |rho| = 1.
    let up = [1.0, 2.0, 3.0, 4.0, 5.0];
    close(
        p_of(StatTest::Spearman, &pairs(&up, &up)),
        2.0 / 120.0,
        1e-12,
    );
    let perfect = two_sided(StatTest::Pearson, &pairs(&up, &up));
    assert!(perfect.p.log10_p() < -300.0 && perfect.p.p() > 0.0);
    assert!(perfect.warnings.contains(&TestWarning::PerfectCorrelation));
}

#[test]
fn st_vectors_gini() {
    for (values, wanted) in [
        (vec![1.0; 4], 0.0),
        (vec![1e308; 4], 0.0),
        (vec![5e-324; 2], 0.0),
        (vec![0.0; 3], 0.0),
        (vec![0.0, 0.0, 0.0, 1.0], 0.75),
        (vec![1.0, 2.0, 3.0, 4.0], 0.25),
        (vec![1e308, 1e308, 1e307, 1.0], 0.464_285_714_286),
    ] {
        let found = gini(&finite_all(&values)).unwrap().get();
        assert!((found - wanted).abs() < 1e-11, "{values:?}: {found}");
    }
    assert!(gini(&finite_all(&[-1.0, 2.0])).is_err());
}

// ---------------------------------------------------------------- 1,600 reference cases

/// Values from `tests/reference/generate.py`, computed with 60 digits.
#[test]
fn st_vectors_reference() {
    let mut cases = 0;
    for line in include_str!("../../tests/reference/statistics.tsv").lines() {
        let mut fields = line.split('\t');
        let (name, data) = (fields.next().unwrap(), fields.next().unwrap());
        let wanted: Vec<f64> = fields.map(|v| v.parse().unwrap()).collect();
        let data: Vec<Vec<f64>> = data
            .split('|')
            .map(|part| {
                part.split_whitespace()
                    .map(|v| v.parse().unwrap())
                    .collect()
            })
            .collect();
        let whole = |v: &[f64]| v.iter().map(|v| *v as u64).collect::<Vec<u64>>();
        let pairs = || TestSample::Pairs {
            x: finite_all(&data[0]),
            y: finite_all(&data[1]),
        };
        let (test, sample) = match name {
            "fisher" => {
                let cells = whole(&data[0]);
                (
                    StatTest::FisherExact,
                    counts([cells[0], cells[1], cells[2], cells[3]]),
                )
            }
            "welch" => (StatTest::WelchT, groups(&data[0], &data[1])),
            "mann_whitney" => (StatTest::MannWhitneyU, groups(&data[0], &data[1])),
            "chi_square" => {
                let cells = whole(&data[0]);
                let sample = TestSample::Contingency {
                    rows: cells[0] as u32,
                    cols: cells[1] as u32,
                    counts: cells[2..].to_vec(),
                };
                (StatTest::ChiSquare, sample)
            }
            "two_proportions" => {
                let n = whole(&data[0]);
                let sample = TestSample::Counts {
                    a: (n[0], n[1]),
                    b: (n[2], n[3]),
                };
                (StatTest::TwoProportionZ, sample)
            }
            "pearson" => (StatTest::Pearson, pairs()),
            "spearman" => (StatTest::Spearman, pairs()),
            "ols" => {
                let sample = TestSample::Design {
                    y: finite_all(&data[0]),
                    regressors: vec![finite_all(&data[1]), finite_all(&data[2])],
                };
                (StatTest::OlsSlope, sample)
            }
            other => panic!("unknown case {other}"),
        };
        let result = two_sided(test, &sample);
        // NUM-09: relative error of p, read from its logarithm.
        let (found, log10) = (result.p.log10_p(), wanted.last().unwrap());
        let error = ((found - log10) * LN_10).abs();
        let allowed = if *log10 < -100.0 { 1e-6 } else { 1e-9 };
        assert!(
            error < allowed,
            "{line}\nfound {found}, relative error {error:e}"
        );
        let statistic = result.statistic.get();
        match name {
            "fisher" => {}
            "ols" => {
                let fit = least_squares(&data[0], &data[1..]).unwrap();
                close(fit.slopes[0], wanted[0], 1e-9);
                close(fit.hc3.unwrap()[0], wanted[1], 1e-9);
                close(fit.classical[0], wanted[2], 1e-9);
                close(fit.r_squared, wanted[3], 1e-9);
                close(statistic, wanted[0] / wanted[1], 1e-9);
            }
            _ => {
                assert!(
                    (statistic - wanted[0]).abs() <= 1e-9 * wanted[0].abs() + 1e-13,
                    "{line}"
                );
                if name == "welch" {
                    close(result.df.unwrap().get(), wanted[1], 1e-9);
                }
            }
        }
        cases += 1;
    }
    assert_eq!(cases, 1600);
}

// ---------------------------------------------------------------- properties

/// Section 1: `0`, `-0.0`, `5e-324`, `1e-15`, `1e308`, an outlier of `1e300`, and ordinary values.
fn boundary() -> impl Strategy<Value = f64> {
    prop_oneof![
        Just(0.0),
        Just(-0.0),
        Just(5e-324),
        Just(1e-15),
        Just(1e308),
        Just(-1e308),
        Just(1e300),
        Just(1.0),
        -100.0..100.0f64,
    ]
}

fn sound(result: Result<TestResult, VerifyError>) -> Result<(), TestCaseError> {
    if let Ok(result) = result {
        let p = result.p.p();
        prop_assert!(p > 0.0 && p <= 1.0, "p = {p}");
        prop_assert!(result.p.log10_p().is_finite());
        // Every other field is finite by its type; an interval must also be ordered.
        if let Some(effect) = result.effect {
            prop_assert!(effect.ci95_low.get() <= effect.ci95_high.get());
        }
    }
    Ok(())
}

fn direction() -> impl Strategy<Value = Direction> {
    prop_oneof![
        Just(Direction::TwoSided),
        Just(Direction::Greater),
        Just(Direction::Less)
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(400))]

    #[test]
    fn st_boundary_prop_values(
        a in prop::collection::vec(boundary(), 0..12),
        b in prop::collection::vec(boundary(), 0..12),
        direction in direction(),
    ) {
        let sample = groups(&a, &b);
        for test in [
            StatTest::WelchT,
            StatTest::MannWhitneyU,
            StatTest::Permutation { resamples: 99, seed: 1 },
        ] {
            sound(run(ID, test, direction, &sample))?;
        }
        let _ = gini(&finite_all(&a));
    }

    #[test]
    fn st_boundary_prop_pairs(
        rows in prop::collection::vec((boundary(), boundary(), boundary()), 0..14),
        direction in direction(),
    ) {
        let column = |pick: fn(&(f64, f64, f64)) -> f64| {
            finite_all(&rows.iter().map(pick).collect::<Vec<f64>>())
        };
        let (x, y, z) = (column(|r| r.0), column(|r| r.1), column(|r| r.2));
        let pairs = TestSample::Pairs { x: x.clone(), y: y.clone() };
        sound(run(ID, StatTest::Pearson, direction, &pairs))?;
        if rows.len() < 8 || rows.len() > 9 {
            sound(run(ID, StatTest::Spearman, direction, &pairs))?;
        }
        let design = TestSample::Design { y, regressors: vec![x, z] };
        sound(run(ID, StatTest::OlsSlope, direction, &design))?;
    }

    #[test]
    fn st_boundary_prop_counts(
        cells in prop::array::uniform4(prop_oneof![
            0u64..40,
            Just(0),
            Just(4_000_000_000),
            Just(u64::MAX / 8),
        ]),
        direction in direction(),
    ) {
        // Fisher walks a tail whose width grows with the root of the counts.
        let sample = counts(cells);
        sound(run(ID, StatTest::ChiSquare, direction, &sample))?;
        let pair = TestSample::Counts {
            a: (cells[0].saturating_add(cells[1]), cells[0]),
            b: (cells[2].saturating_add(cells[3]), cells[2]),
        };
        sound(run(ID, StatTest::TwoProportionZ, direction, &pair))?;
        if cells.iter().sum::<u64>() < 1_000_000 {
            sound(run(ID, StatTest::FisherExact, direction, &sample))?;
        }
    }

    /// NUM-05: neither the result nor the input hash depends on the order of the rows.
    #[test]
    fn st_row_order_is_irrelevant(
        rows in prop::collection::vec((-5.0..5.0f64, -5.0..5.0f64), 10..20),
        seed: u64,
    ) {
        let mut shuffled = rows.clone();
        Random::new("test.order", &[&seed.to_le_bytes()]).shuffle(&mut shuffled);
        let design = |rows: &[(f64, f64)]| TestSample::Design {
            y: finite_all(&rows.iter().map(|r| r.0).collect::<Vec<_>>()),
            regressors: vec![finite_all(&rows.iter().map(|r| r.1).collect::<Vec<_>>())],
        };
        let (a, b) = (design(&rows), design(&shuffled));
        prop_assert_eq!(two_sided(StatTest::OlsSlope, &a), two_sided(StatTest::OlsSlope, &b));
    }
}

/// 10,000 samples without an effect: at most 5.5% may be significant at 5%.
#[test]
fn st_null_uniform() {
    let bernoulli =
        |random: &mut Random, n: u64| (0..n).filter(|_| random.unit() < 0.4).count() as u64;
    let normals = |random: &mut Random, n: usize| {
        finite_all(&(0..n).map(|_| random.normal()).collect::<Vec<f64>>())
    };
    let resampled = |seed| StatTest::Permutation {
        resamples: 199,
        seed,
    };
    let skill = |seed| StatTest::PairedSkill {
        resamples: 199,
        seed,
    };
    type Draw<'a> = Box<dyn Fn(&mut Random, u64) -> (StatTest, TestSample) + Sync + 'a>;
    let values = |random: &mut Random| TestSample::Values {
        a: normals(random, 12),
        b: normals(random, 17),
    };
    let pairs = |random: &mut Random| TestSample::Pairs {
        x: normals(random, 14),
        y: normals(random, 14),
    };
    let cases: Vec<(&str, Draw<'_>)> = vec![
        ("welch", Box::new(|r, _| (StatTest::WelchT, values(r)))),
        ("mwu", Box::new(|r, _| (StatTest::MannWhitneyU, values(r)))),
        ("permutation", Box::new(|r, i| (resampled(i), values(r)))),
        ("pearson", Box::new(|r, _| (StatTest::Pearson, pairs(r)))),
        ("spearman", Box::new(|r, _| (StatTest::Spearman, pairs(r)))),
        (
            "ols",
            Box::new(|r, _| {
                let sample = TestSample::Design {
                    y: normals(r, 40),
                    regressors: vec![normals(r, 40), normals(r, 40)],
                };
                (StatTest::OlsSlope, sample)
            }),
        ),
        (
            "fisher",
            Box::new(|r, _| {
                let (a, b) = (bernoulli(r, 25), bernoulli(r, 30));
                (StatTest::FisherExact, counts([a, 25 - a, b, 30 - b]))
            }),
        ),
        (
            "chi_square",
            Box::new(|r, _| {
                let (a, b) = (bernoulli(r, 200), bernoulli(r, 300));
                (StatTest::ChiSquare, counts([a, 200 - a, b, 300 - b]))
            }),
        ),
        (
            "two_proportions",
            Box::new(|r, _| {
                let sample = TestSample::Counts {
                    a: (200, bernoulli(r, 200)),
                    b: (300, bernoulli(r, 300)),
                };
                (StatTest::TwoProportionZ, sample)
            }),
        ),
        (
            "skill",
            Box::new(|r, i| {
                // The prediction misses each outcome by as much as the mean of the history would
                // miss another draw of it, so the losses of the two are exchangeable. The baseline
                // is the best simple rule, which is that mean or better.
                let (mut outcome, mut prediction) = (Vec::<f64>::new(), Vec::new());
                for _ in 0..60 {
                    let mean = outcome.iter().sum::<f64>() / outcome.len().max(1) as f64;
                    let y = r.normal();
                    prediction.push(y - (r.normal() - mean));
                    outcome.push(y);
                }
                let sample = TestSample::PairedLosses {
                    block: (0..60).map(|k| k.to_string()).collect(),
                    outcome: finite_all(&outcome),
                    prediction: finite_all(&prediction),
                };
                (skill(i), sample)
            }),
        ),
    ];
    std::thread::scope(|scope| {
        for (name, draw) in &cases {
            scope.spawn(move || {
                let mut random = Random::new("test.null", &[name.as_bytes()]);
                let runs = 10_000;
                let hits = (0..runs)
                    .filter(|i| {
                        let (test, sample) = draw(&mut random, *i);
                        p_of(test, &sample) <= 0.05
                    })
                    .count();
                let rate = hits as f64 / runs as f64;
                println!("{name}: {rate}");
                assert!(rate <= 0.055, "{name}: {rate}");
            });
        }
    });
}

#[test]
fn st_auc_is_the_share_of_ordered_pairs() {
    let (score, positive) = ([1.0, 2.0, 2.0, 3.0], [false, false, true, true]);
    assert_eq!(auc(&score, &positive), 3.5 / 4.0);
}

#[test]
fn st_required_resamples_reach_the_first_rank() {
    let level = UnitF64::new(0.025).unwrap();
    let one_sided = Direction::Greater;
    let b = required_resamples(level, 64, Correction::BenjaminiHochberg, one_sided).unwrap();
    assert!(1.0 / (f64::from(b) + 1.0) <= 0.025 / 64.0);
}

/// P2-M4: the smallest p-value of a two-sided test is `2 / (B + 1)`, and Benjamini-Yekutieli
/// multiplies by the harmonic sum as well. The count follows both, and is the smallest that does.
#[test]
fn st_required_resamples_follow_the_correction_and_the_tails() {
    use Correction as C;
    let level = UnitF64::new(0.0125).unwrap();
    for d in [64u64, 500, 5_000] {
        let mut counts = Vec::new();
        for correction in [C::BenjaminiHochberg, C::Holm, C::BenjaminiYekutieli] {
            for (direction, tails) in [
                (Direction::Less, 1.0),
                (Direction::Greater, 1.0),
                (Direction::TwoSided, 2.0),
            ] {
                let b = required_resamples(level, d, correction, direction).unwrap();
                let passes = |b: u32| {
                    let smallest = PValue::new(tails / (f64::from(b) + 1.0)).unwrap();
                    let adjusted = crate::multiplicity::adjust(&[smallest], d, correction);
                    adjusted[0].p() <= level.get() * (1.0 + 1e-12)
                };
                assert!(passes(b), "{correction:?} {direction:?} {d}: {b}");
                assert!(b == 9_999 || !passes(b - 2), "{correction:?} {direction:?}");
                counts.push(b);
            }
        }
        // Astra's gap: the old count was that of the first entry for all of them.
        assert!(counts[2] > counts[0] && counts[6] > counts[0] && counts[8] > counts[6]);
    }
}

fn paired(outcome: &[f64], prediction: &[f64]) -> TestSample {
    TestSample::PairedLosses {
        block: (0..outcome.len()).map(|k| k.to_string()).collect(),
        outcome: finite_all(outcome),
        prediction: finite_all(prediction),
    }
}

/// `11e`: seven blocks left two scored ones, and equal gains in both gave a bootstrap without any
/// spread, so `p = 1 / 10001` where two signs have a probability of a quarter.
#[test]
fn st_equal_gains_in_two_blocks_prove_nothing() {
    let skill = StatTest::PairedSkill {
        resamples: 10_000,
        seed: 3,
    };
    let level = |n: usize| -> Vec<f64> { (0..n).map(|k| 10.0 + (k % 2) as f64).collect() };
    let seven = level(7);
    let refused = run(ID, skill, Direction::Greater, &paired(&seven, &seven));
    assert!(
        matches!(refused, Err(VerifyError::InsufficientData { found: 7, .. })),
        "{refused:?}"
    );
    // The same at the level of the losses: two blocks, then seven, then eight, all equal.
    for (blocks, wanted) in [(2u32, None), (7, None), (8, Some(1.0 / 256.0))] {
        let block: Vec<u32> = (0..blocks).collect();
        let (model, baseline) = (vec![1.0; blocks as usize], vec![2.0; blocks as usize]);
        let losses = Losses::new(&block, &model, &baseline).unwrap();
        let found = skill_test(&losses, Direction::Greater, 10_000, 0, ID);
        match wanted {
            None => assert!(
                matches!(found, Err(VerifyError::InsufficientData { needed: 8, .. })),
                "{blocks}: {found:?}"
            ),
            Some(p) => close(found.unwrap().ln_p.exp(), p, 1e-12),
        }
    }
    // Blocks in which nothing differs carry no sign, however many there are.
    let block: Vec<u32> = (0..100).collect();
    let mut model = vec![1.0; 100];
    model[..5].fill(0.5);
    let losses = Losses::new(&block, &model, &[1.0; 100]).unwrap();
    assert!(matches!(
        skill_test(&losses, Direction::Greater, 10_000, 0, ID),
        Err(VerifyError::InsufficientData { found: 5, .. })
    ));
}

/// The exact count and the draws agree, and both follow the definition.
#[test]
fn st_sign_flip_reference() {
    // Eight blocks; the baseline is worse in all but the smallest one. Of 256 patterns, those with
    // a sum of at least 36 - 2 are the observed one and the one without the minus.
    let block: Vec<u32> = (0..8).collect();
    let gains = [-1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let baseline: Vec<f64> = gains.iter().map(|g| 10.0 + g).collect();
    let losses = Losses::new(&block, &[10.0; 8], &baseline).unwrap();
    let p = |direction| {
        let found = skill_test(&losses, direction, 10_000, 0, ID).unwrap();
        found.ln_p.exp()
    };
    close(p(Direction::Greater), 2.0 / 256.0, 1e-12);
    close(p(Direction::TwoSided), 4.0 / 256.0, 1e-12);
    close(p(Direction::Less), 255.0 / 256.0, 1e-12);
    // 40 equal gains can only be drawn: no draw reaches the observed sum.
    let block: Vec<u32> = (0..40).collect();
    let losses = Losses::new(&block, &[1.0; 40], &[2.0; 40]).unwrap();
    let drawn = skill_test(&losses, Direction::Greater, 9_999, 0, ID).unwrap();
    close(drawn.ln_p.exp(), 1e-4, 1e-12);
}

/// `11e`, P2-M5: the residuals of these ten points all sit where the slope has no weight, so HC3
/// finds no error at all, and an ordinary `R²` hides it.
#[test]
fn st_a_slope_without_an_error_is_not_significant() {
    let points = [
        (-1.0, -1.0),
        (-1.0, -1.0),
        (-1.0, -1.0),
        (0.0, -0.125),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.125),
        (1.0, 1.0),
        (1.0, 1.0),
        (1.0, 1.0),
    ];
    let (x, y): (Vec<f64>, Vec<f64>) = points.into_iter().unzip();
    let design = |x: &[f64], y: &[f64]| TestSample::Design {
        y: finite_all(y),
        regressors: vec![finite_all(x)],
    };
    for direction in [Direction::TwoSided, Direction::Greater] {
        let found = run(ID, StatTest::OlsSlope, direction, &design(&x, &y));
        assert!(
            matches!(found, Err(VerifyError::DegenerateVariance)),
            "{found:?}"
        );
    }
    // Rounding must not turn "no error" into a tiny one.
    let shifted: Vec<f64> = x.iter().map(|v| v * 0.3 + 7.1).collect();
    let found = run(
        ID,
        StatTest::OlsSlope,
        Direction::TwoSided,
        &design(&shifted, &y),
    );
    assert!(
        matches!(found, Err(VerifyError::DegenerateVariance)),
        "{found:?}"
    );
    // The same points with residuals at the ends have an error and a p-value.
    let noisy: Vec<f64> = y
        .iter()
        .zip([0.1, -0.1, 0.05, 0.0, 0.02, -0.02, 0.0, -0.1, 0.1, 0.05])
        .map(|(y, e)| y + e)
        .collect();
    let found = run(
        ID,
        StatTest::OlsSlope,
        Direction::TwoSided,
        &design(&x, &noisy),
    );
    assert!(found.unwrap().p.p() < 1e-6);
}

/// P5-C2a-fix3 #8: the errors of a slope were scaled back to the units of the data before they
/// were checked. At `x * 2^530` and `y * 2^-540` both round to `0.0` while the slope stays a
/// subnormal number, the check of a zero robust error was skipped because the classical one was
/// also zero, and the noisy fit came out "perfect", `p = 1e-301`.
#[test]
fn fix3_8_an_extreme_scale_cannot_round_an_error_to_zero() {
    let design = |x: &[f64], y: &[f64]| TestSample::Design {
        y: finite_all(y),
        regressors: vec![finite_all(x)],
    };
    let scaled = |values: &[f64], power: i32| -> Vec<f64> {
        values.iter().map(|v| v * 2f64.powi(power)).collect()
    };
    let mut random = Random::new("test.fix3.8", &[]);
    let x: Vec<f64> = (0..200).map(f64::from).collect();
    let y: Vec<f64> = x.iter().map(|v| v + 3.0 * random.normal()).collect();
    let ols =
        |x: &[f64], y: &[f64]| run(ID, StatTest::OlsSlope, Direction::TwoSided, &design(x, y));
    let plain = ols(&x, &y).unwrap();
    // Far from the floor of a "perfect" fit, `1e-301`.
    assert!(
        plain.p.log10_p() > -260.0 && plain.p.p() < 1e-20,
        "{plain:?}"
    );
    // The errors underflow in the units of the data, and the slope is a subnormal number.
    let fit = least_squares(&scaled(&y, -540), &[scaled(&x, 530)]).unwrap();
    assert!(fit.slopes[0] > 0.0 && !fit.slopes[0].is_normal());
    assert_eq!((fit.classical[0], fit.hc3.as_ref().unwrap()[0]), (0.0, 0.0));
    let standard = &fit.standard;
    assert!(standard.classical[0] > 0.0 && standard.hc3.as_ref().unwrap()[0] > 0.0);
    // Such a slope cannot be stated, so it is not tested, and never "perfect".
    let tiny = ols(&scaled(&x, 530), &scaled(&y, -540));
    assert!(
        matches!(&tiny, Err(VerifyError::Arrow(e)) if e.to_string().contains("too small or too large")),
        "{tiny:?}"
    );
    // Large and small scales that can be stated give the same statistic and p-value.
    for (from, to) in [(500, -500), (-500, 500), (0, 900), (-900, 0)] {
        let found = ols(&scaled(&x, from), &scaled(&y, to)).unwrap();
        assert_eq!(found.p.log10_p(), plain.p.log10_p(), "{from} {to}");
        assert_eq!(found.statistic, plain.statistic, "{from} {to}");
        let slope = found.effect.unwrap().value.get();
        close(
            slope,
            plain.effect.unwrap().value.get() * 2f64.powi(to - from),
            1e-12,
        );
    }
    // P2-M5's points, whose robust error is 0, at the scale that made both errors 0: refused for
    // the robust error alone.
    let points = [
        (-1.0, -1.0),
        (-1.0, -1.0),
        (-1.0, -1.0),
        (0.0, -0.125),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.125),
        (1.0, 1.0),
        (1.0, 1.0),
        (1.0, 1.0),
    ];
    let (x, y): (Vec<f64>, Vec<f64>) = points.into_iter().unzip();
    let fit = least_squares(&scaled(&y, -540), &[scaled(&x, 530)]).unwrap();
    assert_eq!(
        fit.classical[0], 0.0,
        "both errors in the units of the data are 0"
    );
    for (from, to) in [(0, 0), (530, -540), (-540, 530)] {
        let found = ols(&scaled(&x, from), &scaled(&y, to));
        assert!(
            matches!(found, Err(VerifyError::DegenerateVariance)),
            "{from} {to}: {found:?}"
        );
    }
}

#[test]
fn st_repeated_entities_are_refused() {
    assert!(check_independence(120, 100).is_ok());
    assert!(matches!(
        check_independence(121, 100),
        Err(VerifyError::PseudoReplication { rows_per_entity }) if rows_per_entity > 1.2
    ));
    assert!(check_independence(0, 0).is_err());
}

/// P2-M5: a correlation or slope claim needs ten rows, and a perfect fit is never evidence.
#[test]
fn st_regression_claims_need_rows_and_no_perfect_fit() {
    let pairs = |x: &[f64], y: &[f64]| TestSample::Pairs {
        x: finite_all(x),
        y: finite_all(y),
    };
    let up: Vec<f64> = (0..9).map(f64::from).collect();
    for test in [StatTest::Pearson, StatTest::Spearman] {
        let few = run(ID, test, Direction::TwoSided, &pairs(&up, &up));
        assert!(
            matches!(
                few,
                Err(VerifyError::InsufficientData {
                    needed: 10,
                    found: 9,
                    ..
                })
            ),
            "{test:?}: {few:?}"
        );
    }
    let line: Vec<f64> = (0..40).map(f64::from).collect();
    let perfect = run(
        ID,
        StatTest::Pearson,
        Direction::TwoSided,
        &pairs(&line, &line),
    )
    .unwrap();
    assert!(perfect.warnings.contains(&TestWarning::PerfectCorrelation));
    assert_eq!(perfect.p.p(), 1.0);
    // The raw test still reports the tiny p-value of the reference vector.
    let raw = run_reference(
        ID,
        StatTest::Pearson,
        Direction::TwoSided,
        &pairs(&line, &line),
    );
    assert!(raw.unwrap().p.log10_p() < -300.0);
    let noisy: Vec<f64> = line.iter().map(|v| v + (v * 7.0).sin()).collect();
    let fine = run(
        ID,
        StatTest::Pearson,
        Direction::TwoSided,
        &pairs(&line, &noisy),
    )
    .unwrap();
    assert!(fine.p.p() < 1e-10 && !fine.warnings.contains(&TestWarning::PerfectCorrelation));
    let wobble: Vec<f64> = up.iter().map(|v| v + (v * 3.0).cos()).collect();
    let design = TestSample::Design {
        y: finite_all(&wobble),
        regressors: vec![finite_all(&up)],
    };
    assert!(matches!(
        run(ID, StatTest::OlsSlope, Direction::TwoSided, &design),
        Err(VerifyError::InsufficientData { needed: 10, .. })
    ));
}
