//! Exact mixed-integer programs (`05` section 7).
//!
//! HiGHS proposes, integer arithmetic decides: every row is held as exact integers, a rounded
//! solution is checked against them, and violated rows become cuts.

use std::ops::Bound;

use highs::{Col, HighsModelStatus, HighsOptionValue, Model, RowProblem};
use localrsi_types::{
    error::VerifyError,
    num::ExactDecimal,
    verify::{MilpColumn, MilpOutcome, MilpProblem, MilpRow, Relation, Sense},
};

use crate::{
    exact::{Big, compare, nearest},
    math::invalid,
};

const MAX_SIZE: usize = 10_000;
const MAX_ROUNDS: u32 = 50;
/// Range of a general integer that is still expanded into binaries (section 7.1).
const MAX_RANGE: i128 = 64;
/// Decimals of a continuous value.
const DECIMALS: usize = 12;
/// Every integer up to this is an exact `f64`.
const EXACT_F64: i128 = 1 << 53;

/// How a problem is handed to HiGHS. The tests also run the looser rows of section 7's table.
#[derive(Debug, Clone, Copy)]
struct Settings {
    tolerance: f64,
    scale: bool,
    /// Added to the bound of an all-integer row, in its own units.
    slack: f64,
}

/// OPT-02 to OPT-04.
const STRICT: Settings = Settings {
    tolerance: 1e-9,
    scale: true,
    slack: 0.0,
};

/// A row in exact integers: OPT-01, and for all-integer rows OPT-02.
#[derive(Debug, Clone)]
struct Row {
    terms: Vec<(usize, i128)>,
    relation: Relation,
    bound: i128,
    /// Every variable is an integer, so the activity is one too.
    integral: bool,
}

struct Objective {
    /// Per column. Integers without common factor if `granular`.
    costs: Vec<f64>,
    /// Two different objective values differ by at least 1.
    granular: bool,
}

/// The problem as HiGHS sees it, apart from the cuts.
struct Form {
    rows: Vec<Row>,
    objective: Objective,
}

enum Attempt {
    Done(MilpOutcome),
    /// A violated row has general integers, for which section 7.1 has no cut.
    NeedsBinaries,
}

fn unverified(reason: impl Into<String>) -> Attempt {
    Attempt::Done(MilpOutcome::Unverified {
        reason: reason.into(),
    })
}

fn too_large(reason: &str) -> VerifyError {
    VerifyError::TooLarge {
        reason: reason.to_owned(),
    }
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// `value * 10^shift` as a fraction with a power of ten below.
fn shifted(value: ExactDecimal, shift: i32) -> Option<(i128, i128)> {
    let exponent = i32::from(value.exponent()) + shift;
    let power = 10i128.checked_pow(exponent.unsigned_abs())?;
    if exponent >= 0 {
        Some((value.mantissa().checked_mul(power)?, 1))
    } else {
        Some((value.mantissa(), power))
    }
}

/// Integers without a common factor that are proportional to `values`, with the shift and the
/// divisor that made them. `None` on overflow.
fn to_integers(values: &[ExactDecimal]) -> Option<(Vec<i128>, i32, i128)> {
    let shift = -values
        .iter()
        .filter(|v| v.mantissa() != 0)
        .map(|v| i32::from(v.exponent()))
        .min()
        .unwrap_or(0);
    let mut integers = values
        .iter()
        .map(|v| shifted(*v, if v.mantissa() == 0 { 0 } else { shift }).map(|(n, _)| n))
        .collect::<Option<Vec<i128>>>()?;
    let divisor = integers
        .iter()
        .fold(0, |g, v| gcd(g, v.unsigned_abs()))
        .max(1);
    let divisor = i128::try_from(divisor).ok()?;
    integers.iter_mut().for_each(|v| *v /= divisor);
    Some((integers, shift, divisor))
}

fn floor(value: ExactDecimal) -> Option<i128> {
    let (numerator, denominator) = shifted(value, 0)?;
    Some(numerator.div_euclid(denominator))
}

fn ceil(value: ExactDecimal) -> Option<i128> {
    let (numerator, denominator) = shifted(value, 0)?;
    // `i128::MIN` has no negation (P2-L7).
    numerator
        .checked_neg()?
        .checked_div_euclid(denominator)?
        .checked_neg()
}

impl Row {
    /// `Ok(None)` if no point can satisfy the row, `Err` if its integers do not fit.
    fn new(row: &MilpRow, columns: &[MilpColumn]) -> Result<Option<Self>, VerifyError> {
        let overflow = || too_large("a row has coefficients of too different size");
        let terms: Vec<(usize, ExactDecimal)> = row
            .terms
            .iter()
            .filter(|(_, a)| a.mantissa() != 0)
            .map(|(j, a)| (*j as usize, *a))
            .collect();
        let mut values: Vec<ExactDecimal> = terms.iter().map(|(_, a)| *a).collect();
        let integral = !terms.is_empty() && terms.iter().all(|(j, _)| columns[*j].integer);
        if !integral {
            values.push(row.bound);
        }
        let (mut integers, shift, divisor) = to_integers(&values).ok_or_else(overflow)?;
        let bound = if integral {
            let (numerator, denominator) = shifted(row.bound, shift).ok_or_else(overflow)?;
            let denominator = denominator.checked_mul(divisor).ok_or_else(overflow)?;
            let below = numerator.div_euclid(denominator);
            let exact = numerator.rem_euclid(denominator) == 0;
            match row.relation {
                Relation::LessEqual => below,
                Relation::GreaterEqual => below + i128::from(!exact),
                Relation::Equal if exact => below,
                // An integer cannot equal a fraction.
                Relation::Equal => return Ok(None),
            }
        } else {
            integers.pop().unwrap_or(0)
        };
        Ok(Some(Self {
            terms: terms.iter().map(|(j, _)| *j).zip(integers).collect(),
            relation: row.relation,
            bound,
            integral,
        }))
    }

    /// `Σ a x` for integer values, in `i128` if it fits and in big integers if not (OPT-05).
    fn activity(&self, values: &[i128]) -> Big {
        let quick = self.terms.iter().try_fold(0i128, |sum, (j, a)| {
            sum.checked_add(a.checked_mul(values[*j])?)
        });
        quick.map_or_else(
            || {
                self.terms.iter().fold(Big::default(), |sum, (j, a)| {
                    sum.plus(&Big::from(*a).times(&Big::from(values[*j])))
                })
            },
            Big::from,
        )
    }

    /// `(above, below)`: by which side an activity misses the bound.
    fn misses(&self, activity: &Big, bound: &Big) -> (bool, bool) {
        (
            activity > bound && self.relation != Relation::GreaterEqual,
            activity < bound && self.relation != Relation::LessEqual,
        )
    }

    /// OPT-03. Exact, because only the exponent changes.
    fn scale(&self, settings: Settings) -> f64 {
        let sizes = || {
            self.terms
                .iter()
                .map(|(_, a)| (a.unsigned_abs() as f64).log2())
        };
        let (low, high) = (
            sizes().fold(f64::INFINITY, f64::min),
            sizes().fold(f64::NEG_INFINITY, f64::max),
        );
        if settings.scale && low.is_finite() {
            2f64.powi(-(f64::midpoint(low, high).round() as i32))
        } else {
            1.0
        }
    }

    fn range(&self, bound: f64, scale: f64, slack: f64) -> (Bound<f64>, Bound<f64>) {
        let at = |shift: f64| Bound::Included((bound + shift) * scale);
        match self.relation {
            Relation::LessEqual => (Bound::Unbounded, at(slack)),
            Relation::GreaterEqual => (at(-slack), Bound::Unbounded),
            Relation::Equal => (at(-slack), at(slack)),
        }
    }
}

/// `Σ weight x ≤ bound` with small integers.
struct Cut {
    terms: Vec<(usize, f64)>,
    bound: f64,
}

/// Binary variables, some of them complemented so that every weight is positive.
struct Literal {
    column: usize,
    weight: u128,
    complemented: bool,
    on: bool,
}

impl Cut {
    /// `Σ literals ≤ bound`.
    fn at_most(literals: &[&Literal], bound: usize) -> Self {
        let complemented = literals.iter().filter(|l| l.complemented).count();
        Self {
            terms: literals
                .iter()
                .map(|l| (l.column, if l.complemented { -1.0 } else { 1.0 }))
                .collect(),
            bound: bound as f64 - complemented as f64,
        }
    }

    /// The extended cover cut of section 7.1 for `Σ a x ≤ b`, violated at `values`.
    fn cover(terms: &[(usize, i128)], bound: i128, values: &[i128]) -> Option<Self> {
        let mut limit = bound;
        let mut literals = Vec::with_capacity(terms.len());
        for (column, a) in terms {
            let complemented = *a < 0;
            if complemented {
                limit = limit.checked_sub(*a)?;
            }
            literals.push(Literal {
                column: *column,
                weight: a.unsigned_abs(),
                complemented,
                on: (values[*column] == 1) != complemented,
            });
        }
        literals.sort_by_key(|l| (l.weight, l.column));
        let limit = u128::try_from(limit).ok()?;
        let mut sum = literals
            .iter()
            .filter(|l| l.on)
            .try_fold(0u128, |sum, l| sum.checked_add(l.weight))?;
        let mut cover = Vec::new();
        for literal in literals.iter().filter(|l| l.on) {
            if sum - literal.weight > limit {
                sum -= literal.weight;
            } else {
                cover.push(literal);
            }
        }
        if sum <= limit {
            return None;
        }
        let heaviest = cover.iter().map(|l| l.weight).max()?;
        let size = cover.len();
        let extended: Vec<&Literal> = literals
            .iter()
            .filter(|l| l.weight >= heaviest || cover.iter().any(|c| c.column == l.column))
            .collect();
        Some(Self::at_most(&extended, size - 1))
    }

    /// Removes exactly the point that `values` gives `columns`.
    fn no_good(columns: impl Iterator<Item = usize>, values: &[i128]) -> Self {
        let literals: Vec<Literal> = columns
            .map(|column| Literal {
                column,
                weight: 1,
                complemented: values[column] == 0,
                on: true,
            })
            .collect();
        Self::at_most(
            &literals.iter().collect::<Vec<_>>(),
            literals.len().saturating_sub(1),
        )
    }
}

fn solver_error(status: impl std::fmt::Debug) -> VerifyError {
    VerifyError::Solver(format!("HiGHS status {status:?}").into())
}

struct Solver<'a> {
    problem: &'a MilpProblem,
    form: Form,
    settings: Settings,
    cuts: Vec<Cut>,
}

/// Status and column values.
type Solved = (HighsModelStatus, Vec<f64>);

impl<'a> Solver<'a> {
    /// `Ok(None)` if a bound or a row alone shows that there is no solution.
    fn new(problem: &'a MilpProblem, settings: Settings) -> Result<Option<Self>, VerifyError> {
        for column in &problem.columns {
            if let Some(upper) = column.upper {
                let empty = if column.integer {
                    ceil(column.lower)
                        .zip(floor(upper))
                        .is_some_and(|(l, u)| l > u)
                } else {
                    compare(column.lower, upper).is_gt()
                };
                if empty {
                    return Ok(None);
                }
            }
        }
        let mut rows = Vec::with_capacity(problem.rows.len());
        for row in &problem.rows {
            let Some(row) = Row::new(row, &problem.columns)? else {
                return Ok(None);
            };
            if row.terms.is_empty() {
                let (above, below) = row.misses(&Big::default(), &Big::from(row.bound));
                if above || below {
                    return Ok(None);
                }
            } else {
                rows.push(row);
            }
        }
        let costs: Vec<ExactDecimal> = problem.columns.iter().map(|c| c.objective).collect();
        let granular = problem
            .columns
            .iter()
            .all(|c| c.integer || c.objective.mantissa() == 0);
        let objective = match to_integers(&costs) {
            Some((integers, _, _)) if granular => Objective {
                costs: integers.iter().map(|c| *c as f64).collect(),
                granular,
            },
            _ => Objective {
                costs: costs.iter().map(|c| nearest(*c)).collect(),
                granular: false,
            },
        };
        Ok(Some(Self {
            problem,
            form: Form { rows, objective },
            settings,
            cuts: Vec::new(),
        }))
    }

    /// Numbers that `f64` cannot hold would let HiGHS prove the wrong optimum.
    fn representable(&self) -> bool {
        let fits = |v: i128| v.abs() <= EXACT_F64;
        self.form
            .rows
            .iter()
            .filter(|row| row.integral)
            .all(|row| fits(row.bound) && row.terms.iter().all(|(_, a)| fits(*a)))
            && (!self.form.objective.granular
                || self
                    .form
                    .objective
                    .costs
                    .iter()
                    .all(|c| c.abs() <= EXACT_F64 as f64))
    }

    fn options(&self, model: Model, seed: u32, presolve: bool) -> Result<Model, VerifyError> {
        fn set<V: HighsOptionValue>(
            model: &mut Model,
            name: &str,
            value: V,
        ) -> Result<(), VerifyError> {
            model
                .try_set_option(name, value)
                .map_err(|error| VerifyError::Solver(format!("{name}: {error}").into()))
        }
        let mut model = model;
        model.make_quiet();
        let tolerance = self.settings.tolerance;
        for name in [
            "mip_feasibility_tolerance",
            "primal_feasibility_tolerance",
            "dual_feasibility_tolerance",
        ] {
            set(&mut model, name, tolerance)?;
        }
        let gap = if self.form.objective.granular {
            0.5 * self.cost_scale()
        } else {
            1e-9
        };
        set(&mut model, "mip_rel_gap", 0.0)?;
        set(&mut model, "mip_abs_gap", gap)?;
        set(&mut model, "small_matrix_value", 1e-12)?;
        set(&mut model, "threads", 1)?;
        set(&mut model, "random_seed", (seed & 0x7fff_ffff) as i32)?;
        let nodes = i32::try_from(self.problem.node_limit).unwrap_or(i32::MAX);
        set(&mut model, "mip_max_nodes", nodes)?;
        if !presolve {
            set(&mut model, "presolve", "off")?;
        }
        Ok(model)
    }

    fn cost_scale(&self) -> f64 {
        let largest = self
            .form
            .objective
            .costs
            .iter()
            .fold(0.0, |m: f64, c| m.max(c.abs()));
        if self.settings.scale && largest > 0.0 && largest.is_finite() {
            2f64.powi(-(largest.log2().round() as i32) + 10)
        } else {
            1.0
        }
    }

    /// Solves with integers free, or with integers fixed to `fixed`.
    fn solve(
        &self,
        fixed: Option<&[i128]>,
        seed: u32,
        presolve: bool,
    ) -> Result<Solved, VerifyError> {
        let mut highs = RowProblem::new();
        let scale = self.cost_scale();
        let mut columns: Vec<Option<Col>> = Vec::with_capacity(self.problem.columns.len());
        for (j, column) in self.problem.columns.iter().enumerate() {
            let cost = self.form.objective.costs[j] * scale;
            let upper = column.upper.map_or(Bound::Unbounded, |u| {
                Bound::Included(if column.integer {
                    floor(u).map_or(f64::INFINITY, |u| u as f64)
                } else {
                    nearest(u)
                })
            });
            columns.push(if !column.integer {
                let range = (Bound::Included(nearest(column.lower)), upper);
                Some(highs.add_column(cost, range))
            } else if fixed.is_none() {
                let lower = ceil(column.lower).map_or(f64::NEG_INFINITY, |l| l as f64);
                Some(highs.add_integer_column(cost, (Bound::Included(lower), upper)))
            } else {
                None
            });
        }
        for row in &self.form.rows {
            if fixed.is_some() && row.integral {
                continue;
            }
            let row_scale = row.scale(self.settings);
            let terms: Vec<(Col, f64)> = row
                .terms
                .iter()
                .filter_map(|(j, a)| Some((columns[*j]?, *a as f64 * row_scale)))
                .collect();
            let bound = fixed.map_or(row.bound as f64, |values| {
                let known = row
                    .terms
                    .iter()
                    .filter(|(j, _)| self.problem.columns[*j].integer)
                    .fold(Big::default(), |sum, (j, a)| {
                        sum.plus(&Big::from(*a).times(&Big::from(values[*j])))
                    });
                to_f64(&Big::from(row.bound).minus(&known))
            });
            let slack = if row.integral {
                self.settings.slack
            } else {
                0.0
            };
            highs.add_row(row.range(bound, row_scale, slack), terms);
        }
        if fixed.is_none() {
            for cut in &self.cuts {
                let terms: Vec<(Col, f64)> = cut
                    .terms
                    .iter()
                    .filter_map(|(j, a)| Some((columns[*j]?, *a)))
                    .collect();
                highs.add_row(..=cut.bound, terms);
            }
        }
        let sense = match self.problem.sense {
            Sense::Minimize => highs::Sense::Minimise,
            Sense::Maximize => highs::Sense::Maximise,
        };
        let model = highs.try_optimise(sense).map_err(solver_error)?;
        let solved = self
            .options(model, seed, presolve)?
            .try_solve()
            .map_err(solver_error)?;
        let status = solved.status();
        let solution = solved.get_solution();
        let mut found = solution.columns().iter().copied();
        let values = columns
            .iter()
            .map(|column| column.and_then(|_| found.next()).unwrap_or(0.0))
            .collect();
        Ok((status, values))
    }

    fn is_binary(&self, column: usize) -> bool {
        let column = &self.problem.columns[column];
        column.integer
            && column.lower.mantissa() >= 0
            && column.upper.and_then(floor).is_some_and(|upper| upper <= 1)
    }

    /// Cuts for every all-integer row that `values` violates. `None` if one has no cut.
    fn repair(&self, values: &[i128]) -> Option<Vec<Cut>> {
        let mut cuts = Vec::new();
        for row in self.form.rows.iter().filter(|row| row.integral) {
            let (above, below) = row.misses(&row.activity(values), &Big::from(row.bound));
            if !above && !below {
                continue;
            }
            if !row.terms.iter().all(|(j, _)| self.is_binary(*j)) {
                return None;
            }
            let cover = if above {
                Cut::cover(&row.terms, row.bound, values)
            } else {
                let negated: Vec<(usize, i128)> = row.terms.iter().map(|(j, a)| (*j, -a)).collect();
                Cut::cover(&negated, -row.bound, values)
            };
            cuts.push(
                cover.unwrap_or_else(|| Cut::no_good(row.terms.iter().map(|(j, _)| *j), values)),
            );
        }
        Some(cuts)
    }

    /// OPT-06: with the integers fixed, exact decimals for the rest. `None` if a row misses its
    /// bound by more than the declared tolerance.
    fn finish(
        &self,
        integers: &[i128],
        seed: u32,
    ) -> Result<Option<Vec<ExactDecimal>>, VerifyError> {
        let columns = &self.problem.columns;
        let mut values: Vec<ExactDecimal> =
            integers.iter().map(|v| ExactDecimal::new(*v, 0)).collect();
        if columns.iter().all(|c| c.integer) {
            return Ok(Some(values));
        }
        let (status, found) = self.solve(Some(integers), seed, true)?;
        if status != HighsModelStatus::Optimal {
            return Ok(None);
        }
        for (j, column) in columns.iter().enumerate().filter(|(_, c)| !c.integer) {
            let text = format!("{:.*}", DECIMALS, found[j]);
            let mut value: ExactDecimal = text.parse()?;
            if compare(value, column.lower).is_lt() {
                value = column.lower;
            }
            if let Some(upper) = column.upper
                && compare(value, upper).is_gt()
            {
                value = upper;
            }
            values[j] = value;
        }
        let mixed = self.form.rows.iter().filter(|row| !row.integral);
        let tolerance = self.problem.continuous_tolerance;
        Ok(mixed
            .into_iter()
            .all(|row| within(row, &values, tolerance))
            .then_some(values))
    }

    fn run(mut self, rounds: &mut u32) -> Result<Attempt, VerifyError> {
        if !self.representable() {
            return Ok(unverified(
                "a coefficient has more than 53 significant bits after OPT-01",
            ));
        }
        let seed = self.problem.seed;
        loop {
            let (mut status, mut found) = self.solve(None, seed, true)?;
            if status == HighsModelStatus::UnboundedOrInfeasible {
                (status, found) = self.solve(None, seed, false)?;
            }
            match status {
                // Without columns there is nothing to choose.
                HighsModelStatus::Optimal | HighsModelStatus::ModelEmpty => {}
                HighsModelStatus::Infeasible => {
                    // OPT-08: a second solve must agree.
                    let (second, _) = self.solve(None, seed.wrapping_add(1), false)?;
                    return Ok(if second == HighsModelStatus::Infeasible {
                        Attempt::Done(MilpOutcome::Infeasible)
                    } else {
                        unverified("two solves disagree on whether there is a solution")
                    });
                }
                HighsModelStatus::Unbounded | HighsModelStatus::UnboundedOrInfeasible => {
                    return Ok(unverified("the objective is unbounded"));
                }
                HighsModelStatus::ReachedSolutionLimit => {
                    return Ok(unverified("the node limit was reached"));
                }
                other => return Ok(unverified(format!("the solver stopped with {other:?}"))),
            }
            let mut integers = Vec::with_capacity(found.len());
            for (column, value) in self.problem.columns.iter().zip(&found) {
                if !column.integer {
                    integers.push(0);
                    continue;
                }
                let value = value.round() as i128;
                let exact = ExactDecimal::new(value, 0);
                let low = compare(exact, column.lower).is_lt();
                let high = column.upper.is_some_and(|u| compare(exact, u).is_gt());
                if value.abs() > EXACT_F64 || low || high {
                    return Ok(unverified("an integer variable is out of range"));
                }
                integers.push(value);
            }
            let Some(mut cuts) = self.repair(&integers) else {
                return Ok(Attempt::NeedsBinaries);
            };
            if cuts.is_empty() {
                if let Some(values) = self.finish(&integers, seed)? {
                    let objective = objective(self.problem, &values)?;
                    return Ok(Attempt::Done(MilpOutcome::Optimal {
                        values,
                        objective,
                        repair_rounds: *rounds,
                    }));
                }
                let integer: Vec<usize> = (0..self.problem.columns.len())
                    .filter(|j| self.problem.columns[*j].integer)
                    .collect();
                if integer.is_empty() {
                    return Ok(unverified(
                        "a row misses its bound by more than the tolerance",
                    ));
                }
                if !integer.iter().all(|j| self.is_binary(*j)) {
                    return Ok(Attempt::NeedsBinaries);
                }
                cuts.push(Cut::no_good(integer.into_iter(), &integers));
            }
            if *rounds == MAX_ROUNDS {
                return Ok(unverified("50 repair rounds gave no exact solution"));
            }
            *rounds += 1;
            self.cuts.append(&mut cuts);
        }
    }
}

fn to_f64(value: &Big) -> f64 {
    // Beyond i128 a bound is infinite for HiGHS.
    value.to_i128().map_or(f64::INFINITY, |v| v as f64)
}

/// `a * 10^-low` as an integer, for `low` not above its exponent.
fn at(value: ExactDecimal, low: i32) -> Big {
    let shift = u32::try_from(i32::from(value.exponent()) - low).unwrap_or(0);
    Big::from(value.mantissa()).times(&Big::power_of_ten(shift))
}

fn within(row: &Row, values: &[ExactDecimal], tolerance: ExactDecimal) -> bool {
    let low = row
        .terms
        .iter()
        .map(|(j, _)| i32::from(values[*j].exponent()))
        .min()
        .unwrap_or(0)
        .min(0);
    let bound = at(ExactDecimal::new(row.bound, 0), low);
    let mut largest = bound.absolute();
    let mut activity = Big::default();
    for (j, a) in &row.terms {
        let term = Big::from(*a).times(&at(values[*j], low));
        largest = largest.max(term.absolute());
        activity = activity.plus(&term);
    }
    let (above, below) = row.misses(&activity, &bound);
    if !above && !below {
        return true;
    }
    let violation = activity.minus(&bound).absolute();
    let shift = i32::from(tolerance.exponent());
    let (left, right) = if shift < 0 {
        (Big::power_of_ten(shift.unsigned_abs()), Big::from(1))
    } else {
        (Big::from(1), Big::power_of_ten(shift.unsigned_abs()))
    };
    violation.times(&left)
        <= largest
            .times(&Big::from(tolerance.mantissa()))
            .times(&right)
}

/// Recomputed from the input, never read from the solver.
fn objective(problem: &MilpProblem, values: &[ExactDecimal]) -> Result<ExactDecimal, VerifyError> {
    let exponent =
        |a: ExactDecimal, b: ExactDecimal| i32::from(a.exponent()) + i32::from(b.exponent());
    let used = || {
        problem
            .columns
            .iter()
            .map(|c| c.objective)
            .zip(values.iter().copied())
            .filter(|(c, v)| c.mantissa() != 0 && v.mantissa() != 0)
    };
    let low = used().map(|(c, v)| exponent(c, v)).min().unwrap_or(0);
    let sum = used().fold(Big::default(), |sum, (c, v)| {
        let shift = u32::try_from(exponent(c, v) - low).unwrap_or(0);
        let product = Big::from(c.mantissa()).times(&Big::from(v.mantissa()));
        sum.plus(&product.times(&Big::power_of_ten(shift)))
    });
    sum.to_decimal(low)
        .ok_or_else(|| too_large("the objective needs more than 38 digits"))
}

/// The same problem with every small general integer written as `lower + Σ 2^i b_i`.
struct Expansion {
    problem: MilpProblem,
    /// Per original column: the constant, and the new columns with their weights.
    parts: Vec<(ExactDecimal, Vec<(usize, i128)>)>,
}

impl Expansion {
    /// `None` if a number does not fit.
    fn new(original: &MilpProblem) -> Option<Self> {
        let mut problem = MilpProblem {
            columns: Vec::new(),
            rows: Vec::new(),
            ..original.clone()
        };
        let zero = ExactDecimal::ZERO;
        let mut parts = Vec::with_capacity(original.columns.len());
        for column in &original.columns {
            let first = problem.columns.len();
            let limits = ceil(column.lower).zip(column.upper.and_then(floor));
            let small = limits.filter(|(l, u)| {
                column.integer && u.checked_sub(*l).is_some_and(|range| range <= MAX_RANGE)
            });
            let Some((lower, upper)) = small else {
                problem.columns.push(column.clone());
                parts.push((zero, vec![(first, 1)]));
                continue;
            };
            let range = upper - lower;
            let bits: Vec<(usize, i128)> = (0..i128::BITS - range.leading_zeros())
                .map(|i| (first + i as usize, 1i128 << i))
                .collect();
            for (index, weight) in &bits {
                problem.columns.push(MilpColumn {
                    name: format!("{}#{index}", column.name),
                    objective: times(column.objective, *weight)?,
                    lower: zero,
                    upper: Some(ExactDecimal::new(1, 0)),
                    integer: true,
                });
            }
            // Bits reach past a range that is not 2^k - 1.
            if !(range + 1).unsigned_abs().is_power_of_two() {
                problem.rows.push(MilpRow {
                    name: format!("{}#", column.name),
                    terms: bits
                        .iter()
                        .map(|(j, w)| (*j as u32, ExactDecimal::new(*w, 0)))
                        .collect(),
                    relation: Relation::LessEqual,
                    bound: ExactDecimal::new(range, 0),
                });
            }
            parts.push((ExactDecimal::new(lower, 0), bits));
        }
        for row in &original.rows {
            let mut terms = Vec::new();
            let mut bound = row.bound;
            for (j, a) in &row.terms {
                let (constant, bits) = &parts[*j as usize];
                bound = minus(bound, times(*a, constant.mantissa())?, constant.exponent())?;
                for (column, weight) in bits {
                    terms.push((*column as u32, times(*a, *weight)?));
                }
            }
            problem.rows.push(MilpRow {
                terms,
                bound,
                ..row.clone()
            });
        }
        Some(Self { problem, parts })
    }

    fn restore(&self, values: &[ExactDecimal]) -> Option<Vec<ExactDecimal>> {
        self.parts
            .iter()
            .map(|(constant, bits)| match bits.as_slice() {
                [(column, 1)] if constant.mantissa() == 0 => Some(values[*column]),
                _ => {
                    let sum = bits.iter().fold(at(*constant, 0), |sum, (j, w)| {
                        sum.plus(&at(values[*j], 0).times(&Big::from(*w)))
                    });
                    sum.to_decimal(0)
                }
            })
            .collect()
    }
}

fn times(a: ExactDecimal, factor: i128) -> Option<ExactDecimal> {
    Some(ExactDecimal::new(
        a.mantissa().checked_mul(factor)?,
        a.exponent(),
    ))
}

/// `a - b * 10^shift`.
fn minus(a: ExactDecimal, b: ExactDecimal, shift: i16) -> Option<ExactDecimal> {
    let b = ExactDecimal::new(b.mantissa(), b.exponent().checked_add(shift)?);
    let low = i32::from(a.exponent().min(b.exponent()));
    at(a, low).minus(&at(b, low)).to_decimal(low)
}

fn validate(problem: &MilpProblem) -> Result<(), VerifyError> {
    let (columns, rows) = (problem.columns.len(), problem.rows.len());
    if columns > MAX_SIZE || rows > MAX_SIZE {
        return Err(too_large("at most 10,000 variables and 10,000 rows"));
    }
    if problem.continuous_tolerance.mantissa() < 0 {
        return Err(invalid("the tolerance must not be negative"));
    }
    for row in &problem.rows {
        let sorted = row.terms.windows(2).all(|w| w[0].0 < w[1].0);
        let known = row.terms.iter().all(|(j, _)| (*j as usize) < columns);
        if !sorted || !known {
            return Err(invalid(format!(
                "row `{}` needs known columns in ascending order",
                row.name
            )));
        }
    }
    Ok(())
}

fn solve_with(problem: &MilpProblem, settings: Settings) -> Result<MilpOutcome, VerifyError> {
    const NO_CUT: &str = "a violated row has an integer with a range above 64";
    validate(problem)?;
    let mut rounds = 0;
    let Some(solver) = Solver::new(problem, settings)? else {
        return Ok(MilpOutcome::Infeasible);
    };
    if let Attempt::Done(outcome) = solver.run(&mut rounds)? {
        return Ok(outcome);
    }
    let expansion = Expansion::new(problem)
        .filter(|e| e.problem.columns.len() <= MAX_SIZE && e.problem.rows.len() <= MAX_SIZE)
        .ok_or_else(|| too_large("the problem is too large once integers become binaries"))?;
    let Some(solver) = Solver::new(&expansion.problem, settings)? else {
        return Ok(MilpOutcome::Infeasible);
    };
    match solver.run(&mut rounds)? {
        Attempt::NeedsBinaries => Ok(MilpOutcome::Unverified {
            reason: NO_CUT.to_owned(),
        }),
        Attempt::Done(MilpOutcome::Optimal { values, .. }) => {
            let values = expansion
                .restore(&values)
                .ok_or_else(|| too_large("a value needs more than 38 digits"))?;
            Ok(MilpOutcome::Optimal {
                objective: objective(problem, &values)?,
                values,
                repair_rounds: rounds,
            })
        }
        Attempt::Done(other) => Ok(other),
    }
}

pub(crate) fn solve(problem: &MilpProblem) -> Result<MilpOutcome, VerifyError> {
    solve_with(problem, STRICT)
}

#[cfg(test)]
mod tests;
