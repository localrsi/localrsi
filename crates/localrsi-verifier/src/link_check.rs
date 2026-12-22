//! Phase 3B only: one real HiGHS solve, so that the linker keeps the library (`02` ARC-28).

use highs::{HighsModelStatus, RowProblem, Sense};
use localrsi_types::error::Cause;

/// `max 2x + 8y` with `2x + 3y <= 5`, `x + 2y <= 3`, integers. The optimum is 10 at `(1, 1)`.
pub fn highs() -> Result<String, Cause> {
    let mut problem = RowProblem::new();
    let x = problem.add_integer_column(2.0, 0.0..);
    let y = problem.add_integer_column(8.0, 0.0..);
    problem.add_row(..=5.0, [(x, 2.0), (y, 3.0)]);
    problem.add_row(..=3.0, [(x, 1.0), (y, 2.0)]);
    let failed = |status| Cause::from(format!("HiGHS status {status:?}"));
    let mut model = problem.try_optimise(Sense::Maximise).map_err(failed)?;
    model.make_quiet();
    let solved = model.try_solve().map_err(failed)?;
    let columns: Vec<i64> = solved
        .get_solution()
        .columns()
        .iter()
        .map(|value| value.round() as i64)
        .collect();
    if solved.status() == HighsModelStatus::Optimal && columns == [1, 1] {
        Ok("HiGHS MILP optimum 10 at (1, 1)".to_owned())
    } else {
        Err(format!("HiGHS returned {columns:?}").into())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn highs_solves_a_small_milp() {
        super::highs().unwrap();
    }
}
