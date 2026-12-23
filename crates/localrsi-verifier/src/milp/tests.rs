use proptest::prelude::*;

use super::*;
use crate::math::Random;

fn decimal(text: &str) -> ExactDecimal {
    text.parse().unwrap()
}

fn whole(value: i128) -> ExactDecimal {
    ExactDecimal::new(value, 0)
}

fn column(objective: &str, lower: &str, upper: Option<&str>, integer: bool) -> MilpColumn {
    MilpColumn {
        name: "x".to_owned(),
        objective: decimal(objective),
        lower: decimal(lower),
        upper: upper.map(decimal),
        integer,
    }
}

fn row(terms: &[&str], relation: Relation, bound: &str) -> MilpRow {
    MilpRow {
        name: "r".to_owned(),
        terms: terms
            .iter()
            .enumerate()
            .map(|(j, a)| (j as u32, decimal(a)))
            .collect(),
        relation,
        bound: decimal(bound),
    }
}

fn problem(sense: Sense, columns: Vec<MilpColumn>, rows: Vec<MilpRow>) -> MilpProblem {
    MilpProblem {
        sense,
        columns,
        rows,
        node_limit: 1_000_000,
        seed: 7,
        continuous_tolerance: decimal("1e-6"),
    }
}

fn optimum(outcome: &MilpOutcome) -> (Vec<String>, String) {
    match outcome {
        MilpOutcome::Optimal {
            values, objective, ..
        } => (
            values.iter().map(ToString::to_string).collect(),
            objective.to_string(),
        ),
        other => panic!("{other:?}"),
    }
}

// ---------------------------------------------------------------- knapsacks

/// Items of a 0/1 knapsack: `max Σ value x` with `Σ weight x ≤ capacity`.
#[derive(Debug, Clone)]
struct Knapsack {
    items: Vec<(i128, i128)>,
    capacity: i128,
}

impl Knapsack {
    /// Weights from 1e6 to 1e9. Every third one is made so that rounding decides: the capacity
    /// is one unit below what some subset needs, or exactly what it needs.
    fn random(index: usize, random: &mut Random) -> Self {
        let mut draw =
            |low: f64, high: f64| (10f64.powf(low + (high - low) * random.unit())).round() as i128;
        let items: Vec<(i128, i128)> = (0..12)
            .map(|_| {
                let weight = draw(6.0, 9.0);
                // Values close to the weights leave many near-optimal subsets.
                (weight + draw(0.0, 5.0), weight)
            })
            .collect();
        let subset = 1 + random.below(4095);
        let needed: i128 = Self::chosen(&items, subset).map(|(_, w)| w).sum();
        let total: i128 = items.iter().map(|(_, w)| w).sum();
        let capacity = match index % 3 {
            0 => total / 2,
            1 => needed - 1,
            _ => needed,
        };
        Self { items, capacity }
    }

    fn chosen(items: &[(i128, i128)], subset: usize) -> impl Iterator<Item = (i128, i128)> {
        items
            .iter()
            .enumerate()
            .filter(move |(i, _)| subset >> i & 1 == 1)
            .map(|(_, item)| *item)
    }

    fn problem(&self) -> MilpProblem {
        let mut made = problem(Sense::Maximize, Vec::new(), Vec::new());
        for (value, _) in &self.items {
            let mut item = column("0", "0", Some("1"), true);
            item.objective = whole(*value);
            made.columns.push(item);
        }
        made.rows.push(MilpRow {
            name: "capacity".to_owned(),
            terms: (0..)
                .zip(self.items.iter().map(|(_, w)| whole(*w)))
                .collect(),
            relation: Relation::LessEqual,
            bound: whole(self.capacity),
        });
        made
    }

    /// All 4,096 subsets.
    fn brute_force(&self) -> i128 {
        (0..1usize << self.items.len())
            .filter_map(|subset| {
                let (mut value, mut weight) = (0, 0);
                for item in Self::chosen(&self.items, subset) {
                    value += item.0;
                    weight += item.1;
                }
                (weight <= self.capacity).then_some(value)
            })
            .max()
            .unwrap()
    }
}

#[derive(Debug, Default)]
struct Score {
    feasible: usize,
    optimal: usize,
    most_rounds: u32,
}

/// Checks every answer with integers, independently of the code under test.
fn score(cases: &[Knapsack], settings: Settings) -> Score {
    let judge = |cases: &[Knapsack]| {
        let mut score = Score::default();
        for case in cases {
            let outcome = solve_with(&case.problem(), settings).unwrap();
            let MilpOutcome::Optimal {
                values,
                objective,
                repair_rounds,
            } = outcome
            else {
                panic!("{case:?}: {outcome:?}");
            };
            let on: Vec<bool> = values.iter().map(|v| *v == whole(1)).collect();
            assert!(values.iter().zip(&on).all(|(v, on)| *on || *v == whole(0)));
            let used = |pick: fn(&(i128, i128)) -> i128| {
                let items = case.items.iter().zip(&on).filter(|(_, on)| **on);
                items.map(|(item, _)| pick(item)).sum::<i128>()
            };
            let (value, weight) = (used(|i| i.0), used(|i| i.1));
            assert_eq!(objective, whole(value));
            score.feasible += usize::from(weight <= case.capacity);
            score.optimal += usize::from(value == case.brute_force());
            score.most_rounds = score.most_rounds.max(repair_rounds);
        }
        score
    };
    std::thread::scope(|scope| {
        let parts: Vec<_> = cases
            .chunks(cases.len().div_ceil(4))
            .map(|part| scope.spawn(move || judge(part)))
            .collect();
        parts.into_iter().fold(Score::default(), |sum, part| {
            let part = part.join().unwrap();
            Score {
                feasible: sum.feasible + part.feasible,
                optimal: sum.optimal + part.optimal,
                most_rounds: sum.most_rounds.max(part.most_rounds),
            }
        })
    })
}

fn knapsacks(count: usize) -> Vec<Knapsack> {
    let mut random = Random::new("test.knapsack", &[]);
    (0..count)
        .map(|i| Knapsack::random(i, &mut random))
        .collect()
}

/// 150 of 150 feasible and optimal.
#[test]
fn opt_150_knapsacks() {
    let score = score(&knapsacks(150), STRICT);
    println!("{score:?}");
    assert_eq!((score.feasible, score.optimal), (150, 150));
}

/// 1,000 knapsacks with the shipped settings.
#[test]
fn opt_adversarial() {
    let score = score(&knapsacks(1000), STRICT);
    println!("{score:?}");
    assert_eq!((score.feasible, score.optimal), (1000, 1000));
}

/// The other rows of section 7's table. The exact check and the cuts make up for settings that
/// let infeasible points through.
#[test]
fn opt_repair_makes_loose_settings_exact() {
    let cases = knapsacks(150);
    let mut repaired = 0;
    for (tolerance, scale, slack) in [(1e-6, false, 0.0), (1e-9, false, 0.0), (1e-9, true, 0.5)] {
        let settings = Settings {
            tolerance,
            scale,
            slack,
        };
        let score = score(&cases, settings);
        println!("{settings:?}: {score:?}");
        assert_eq!((score.feasible, score.optimal), (150, 150), "{settings:?}");
        repaired = repaired.max(score.most_rounds);
    }
    assert!(
        repaired > 0,
        "no setting needed a repair, so repair was not tested"
    );
}

// ---------------------------------------------------------------- cuts

/// Every integer point that satisfies the row satisfies the cut, and the violated one does not.
fn check_cut(cut: &Cut, terms: &[(usize, i128)], bound: i128, violated: usize) {
    let bit = |point: usize, j: usize| (point >> j & 1) as i128;
    for point in 0..1usize << terms.len() {
        let activity: i128 = terms.iter().map(|(j, a)| a * bit(point, *j)).sum();
        let left: f64 = cut
            .terms
            .iter()
            .map(|(j, a)| a * bit(point, *j) as f64)
            .sum();
        if activity <= bound {
            assert!(
                left <= cut.bound,
                "cut removes the feasible point {point:b}"
            );
        }
        if point == violated {
            assert!(left > cut.bound, "cut keeps the violated point");
        }
    }
}

proptest! {
    #[test]
    fn opt_cover_cuts_are_valid(
        weights in prop::collection::vec(-40i128..40, 2..9),
        point: usize,
        excess in 1i128..15,
    ) {
        let terms: Vec<(usize, i128)> = weights
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, a)| *a != 0)
            .enumerate()
            .map(|(j, (_, a))| (j, a))
            .collect();
        prop_assume!(!terms.is_empty());
        let point = point % (1 << terms.len());
        let values: Vec<i128> = (0..terms.len()).map(|j| (point >> j & 1) as i128).collect();
        let activity: i128 = terms.iter().map(|(j, a)| a * values[*j]).sum();
        let bound = activity - excess;
        // Without a cover the row has no solution at all; the no-good cut is the fallback.
        if let Some(cut) = Cut::cover(&terms, bound, &values) {
            check_cut(&cut, &terms, bound, point);
        }
        let cut = Cut::no_good(0..terms.len(), &values);
        check_cut(&cut, &terms, bound, point);
    }

    /// Random small problems with general integers, equalities, and negative and decimal
    /// coefficients, against enumeration.
    #[test]
    fn opt_general_integers_match_enumeration(
        costs in prop::array::uniform3(-900i128..900),
        rows in prop::collection::vec(
            (prop::array::uniform3(-500i128..500), 0..3usize, -2000i128..2000),
            1..4,
        ),
        lower in prop::array::uniform3(-3i128..2),
        range in prop::array::uniform3(0i128..6),
        slack in prop_oneof![Just(0.0), Just(0.5)],
    ) {
        let relation = |k| [Relation::LessEqual, Relation::GreaterEqual, Relation::Equal][k];
        let mut made = problem(Sense::Minimize, Vec::new(), Vec::new());
        for j in 0..3 {
            made.columns.push(MilpColumn {
                name: format!("x{j}"),
                objective: ExactDecimal::new(costs[j], -2),
                lower: whole(lower[j]),
                upper: Some(whole(lower[j] + range[j])),
                integer: true,
            });
        }
        for (terms, kind, bound) in &rows {
            made.rows.push(MilpRow {
                name: "r".to_owned(),
                terms: (0..).zip(terms.iter().map(|a| ExactDecimal::new(*a, -1))).collect(),
                relation: relation(*kind),
                // Half units make bounds that no integer activity reaches.
                bound: ExactDecimal::new(*bound * 5, -2),
            });
        }
        let mut best: Option<i128> = None;
        for a in 0..=range[0] {
            for b in 0..=range[1] {
                for c in 0..=range[2] {
                    let x = [lower[0] + a, lower[1] + b, lower[2] + c];
                    let holds = rows.iter().all(|(terms, kind, bound)| {
                        let left: i128 = terms.iter().zip(x).map(|(a, x)| 10 * a * x).sum();
                        match kind {
                            0 => left <= bound * 5,
                            1 => left >= bound * 5,
                            _ => left == bound * 5,
                        }
                    });
                    if holds {
                        let cost: i128 = costs.iter().zip(x).map(|(c, x)| c * x).sum();
                        best = Some(best.map_or(cost, |b| b.min(cost)));
                    }
                }
            }
        }
        let settings = Settings { slack, ..STRICT };
        match (solve_with(&made, settings).unwrap(), best) {
            (MilpOutcome::Optimal { objective, .. }, Some(best)) => {
                prop_assert_eq!(objective, ExactDecimal::new(best, -2));
            }
            (MilpOutcome::Infeasible, None) => {}
            (outcome, best) => prop_assert!(false, "{:?}, enumeration {:?}", outcome, best),
        }
    }
}

// ---------------------------------------------------------------- rules

#[test]
fn opt_01_integer_form() {
    let columns = vec![column("1", "0", None, true); 2];
    let form = |r: &MilpRow| Row::new(r, &columns).unwrap();
    // 0.25 x + 1.5 y ≤ 3.1 is x + 6 y ≤ 12.4, so 12 (OPT-02).
    let made = form(&row(&["0.25", "1.5"], Relation::LessEqual, "3.1")).unwrap();
    assert_eq!(made.terms, [(0, 1), (1, 6)]);
    assert_eq!(made.bound, 12);
    let made = form(&row(&["0.25", "1.5"], Relation::GreaterEqual, "-3.1")).unwrap();
    assert_eq!(made.bound, -12);
    // 2x + 4y = 3 has no integer solution.
    assert!(form(&row(&["2", "4"], Relation::Equal, "3")).is_none());
    // Scaling is a power of two near the middle of the coefficients.
    let made = form(&row(&["1e6", "1000000001"], Relation::LessEqual, "1e9")).unwrap();
    let scale = made.scale(STRICT);
    assert_eq!(scale.log2().fract(), 0.0);
    assert!((2e-8..5e-8).contains(&scale));
}

#[test]
fn opt_06_continuous_values() {
    // max 3x + 2y, x integer: x + y ≤ 4.5, x ≤ 2.7 gives x = 2, y = 2.5.
    let made = problem(
        Sense::Maximize,
        vec![
            column("3", "0", Some("2.7"), true),
            column("2", "0", None, false),
        ],
        vec![row(&["1", "1"], Relation::LessEqual, "4.5")],
    );
    let (values, objective) = optimum(&solve(&made).unwrap());
    assert_eq!(
        (values, objective.as_str()),
        (vec!["2".into(), "2.5".into()], "11")
    );
    // A third is not a decimal: the row may miss its bound by the declared tolerance only.
    let mut thirds = problem(
        Sense::Maximize,
        vec![column("1", "0", None, false)],
        vec![row(&["3"], Relation::Equal, "1")],
    );
    let (values, _) = optimum(&solve(&thirds).unwrap());
    assert_eq!(values, ["0.333333333333"]);
    thirds.continuous_tolerance = ExactDecimal::ZERO;
    assert!(matches!(
        solve(&thirds).unwrap(),
        MilpOutcome::Unverified { .. }
    ));
}

#[test]
fn opt_08_status() {
    let binary = || column("1", "0", Some("1"), true);
    let made = |rows| problem(Sense::Maximize, vec![binary(), binary()], rows);
    // Infeasible only through the combination of two rows.
    let outcome = solve(&made(vec![
        row(&["1", "1"], Relation::LessEqual, "1"),
        row(&["1", "1"], Relation::GreaterEqual, "2"),
    ]));
    assert_eq!(outcome.unwrap(), MilpOutcome::Infeasible);
    let mut open = made(Vec::new());
    open.columns[0].upper = None;
    assert!(matches!(
        solve(&open).unwrap(),
        MilpOutcome::Unverified { .. }
    ));
    // An empty range and an empty row need no solver.
    let mut empty = made(Vec::new());
    empty.columns[0].lower = decimal("0.2");
    empty.columns[0].upper = Some(decimal("0.8"));
    assert_eq!(solve(&empty).unwrap(), MilpOutcome::Infeasible);
    let outcome = solve(&made(vec![row(&["0", "0"], Relation::Equal, "1")]));
    assert_eq!(outcome.unwrap(), MilpOutcome::Infeasible);
    // No columns at all.
    let nothing = problem(Sense::Minimize, Vec::new(), Vec::new());
    assert_eq!(
        optimum(&solve(&nothing).unwrap()),
        (Vec::new(), "0".to_owned())
    );
}

#[test]
fn opt_09_limits_and_malformed_input() {
    let binary = column("1", "0", Some("1"), true);
    let wide = problem(Sense::Maximize, vec![binary.clone(); 10_001], Vec::new());
    assert!(matches!(solve(&wide), Err(VerifyError::TooLarge { .. })));
    let mut bad = problem(
        Sense::Maximize,
        vec![binary],
        vec![row(&["1"], Relation::LessEqual, "1")],
    );
    bad.rows[0].terms[0].0 = 5;
    assert!(solve(&bad).is_err());
    bad.rows[0].terms = vec![(0, whole(1)), (0, whole(1))];
    assert!(solve(&bad).is_err());
    // More digits than f64 has: no claim of optimality.
    bad.columns.push(bad.columns[0].clone());
    bad.rows[0].terms = vec![(0, decimal("12345678901234567891")), (1, whole(2))];
    bad.rows[0].bound = decimal("12345678901234567892");
    assert!(matches!(
        solve(&bad).unwrap(),
        MilpOutcome::Unverified { .. }
    ));
}

/// OPT-04: the same problem and seed give the same answer.
#[test]
fn opt_replays() {
    let made = knapsacks(3).remove(2).problem();
    assert_eq!(solve(&made).unwrap(), solve(&made).unwrap());
}

/// P2-L7: the extreme edge of `i128` refuses instead of overflowing.
#[test]
fn extreme_bounds_do_not_overflow() {
    assert_eq!(ceil(whole(i128::MIN)), None);
    assert_eq!(ceil(whole(i128::MIN + 1)), Some(i128::MIN + 1));
    assert_eq!(ceil(decimal("-2.5")), Some(-2));
    assert_eq!(floor(decimal("-2.5")), Some(-3));
    let wide = MilpColumn {
        lower: whole(i128::MIN + 1),
        upper: Some(whole(i128::MAX)),
        ..column("1", "-1", None, true)
    };
    let problem = problem(Sense::Minimize, vec![wide], Vec::new());
    // A range wider than `i128` is not split into bits; the solve may refuse, but never panics.
    let _ = solve(&problem);
}
