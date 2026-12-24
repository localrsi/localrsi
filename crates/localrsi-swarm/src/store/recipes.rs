//! The named statements of `recipes.sql` (`03`, section 7.4), with parameters made positional.

use std::sync::LazyLock;

const SOURCE: &str = include_str!("recipes.sql");

/// Every recipe. The test `names_match_the_file` keeps this list and the file equal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Recipe {
    AcquireLease,
    Fence,
    AdvancePhase,
    Reserve,
    OpenStep,
    ChargeAbandoned,
    RetryStep,
    QuarantineStep,
    SettleRun,
    FinishStep,
    FailStep,
    ReserveAttempt,
    SettleAttempt,
    LoseAttempts,
    ForgetAttempts,
    ApplyTurn,
    AppendEvent,
    AppendControl,
    CloseEpoch,
    RegisterHypothesis,
    RegisterImplicit,
    CountHypothesis,
    OfferElite,
    VacateCell,
    ListTest,
    LinkLineage,
    AddPopulation,
    ChargeVault,
    ReadCharge,
    EvictMemo,
    Calibration,
    PromoteAdapter,
    StaleBatches,
    ConsumeBatch,
}

/// One SQL statement. `params[0]` is bound to `?1` on SQLite and `$1` on Postgres.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Statement {
    pub sqlite: String,
    pub postgres: String,
    pub params: Vec<&'static str>,
}

static STATEMENTS: LazyLock<Vec<Vec<Statement>>> = LazyLock::new(|| {
    Recipe::ALL
        .iter()
        .map(|recipe| body(recipe.name()).map(statements).unwrap_or_default())
        .collect()
});

impl Recipe {
    pub const ALL: [Self; 34] = [
        Self::AcquireLease,
        Self::Fence,
        Self::AdvancePhase,
        Self::Reserve,
        Self::OpenStep,
        Self::ChargeAbandoned,
        Self::RetryStep,
        Self::QuarantineStep,
        Self::SettleRun,
        Self::FinishStep,
        Self::FailStep,
        Self::ReserveAttempt,
        Self::SettleAttempt,
        Self::LoseAttempts,
        Self::ForgetAttempts,
        Self::ApplyTurn,
        Self::AppendEvent,
        Self::AppendControl,
        Self::CloseEpoch,
        Self::RegisterHypothesis,
        Self::RegisterImplicit,
        Self::CountHypothesis,
        Self::OfferElite,
        Self::VacateCell,
        Self::ListTest,
        Self::LinkLineage,
        Self::AddPopulation,
        Self::ChargeVault,
        Self::ReadCharge,
        Self::EvictMemo,
        Self::Calibration,
        Self::PromoteAdapter,
        Self::StaleBatches,
        Self::ConsumeBatch,
    ];

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::AcquireLease => "acquire_lease",
            Self::Fence => "fence",
            Self::AdvancePhase => "advance_phase",
            Self::Reserve => "reserve",
            Self::OpenStep => "open_step",
            Self::ChargeAbandoned => "charge_abandoned",
            Self::RetryStep => "retry_step",
            Self::QuarantineStep => "quarantine_step",
            Self::SettleRun => "settle_run",
            Self::FinishStep => "finish_step",
            Self::FailStep => "fail_step",
            Self::ReserveAttempt => "reserve_attempt",
            Self::SettleAttempt => "settle_attempt",
            Self::LoseAttempts => "lose_attempts",
            Self::ForgetAttempts => "forget_attempts",
            Self::ApplyTurn => "apply_turn",
            Self::AppendEvent => "append_event",
            Self::AppendControl => "append_control",
            Self::CloseEpoch => "close_epoch",
            Self::RegisterHypothesis => "register_hypothesis",
            Self::RegisterImplicit => "register_implicit",
            Self::CountHypothesis => "count_hypothesis",
            Self::OfferElite => "offer_elite",
            Self::VacateCell => "vacate_cell",
            Self::ListTest => "list_test",
            Self::LinkLineage => "link_lineage",
            Self::AddPopulation => "add_population",
            Self::ChargeVault => "charge_vault",
            Self::ReadCharge => "read_charge",
            Self::EvictMemo => "evict_memo",
            Self::Calibration => "calibration",
            Self::PromoteAdapter => "promote_adapter",
            Self::StaleBatches => "stale_batches",
            Self::ConsumeBatch => "consume_batch",
        }
    }

    /// In execution order. Most recipes have one.
    #[must_use]
    pub fn statements(self) -> &'static [Statement] {
        STATEMENTS.get(self as usize).map_or(&[], Vec::as_slice)
    }
}

fn body(name: &str) -> Option<&'static str> {
    SOURCE.split("-- name: ").find_map(|section| {
        let (title, body) = section.split_once('\n')?;
        (title == name).then_some(body)
    })
}

/// The file has no string literal or cast with a colon, and no semicolon inside a statement.
fn statements(body: &'static str) -> Vec<Statement> {
    body.split(';')
        .map(number_params)
        .filter(|statement| !statement.sqlite.is_empty())
        .collect()
}

fn number_params(text: &'static str) -> Statement {
    let (mut sqlite, mut postgres) = (String::new(), String::new());
    let mut params: Vec<&'static str> = Vec::new();
    for line in text
        .lines()
        .filter(|line| !line.trim_start().starts_with("--"))
    {
        let mut pieces = line.split(':');
        let first = pieces.next().unwrap_or_default();
        sqlite.push_str(first);
        postgres.push_str(first);
        for piece in pieces {
            let end = piece
                .find(|c: char| !(c.is_ascii_lowercase() || c == '_'))
                .unwrap_or(piece.len());
            let (name, rest) = piece.split_at(end);
            let index = params.iter().position(|known| *known == name);
            let index = index.unwrap_or_else(|| {
                params.push(name);
                params.len() - 1
            });
            sqlite.push_str(&format!("?{}{rest}", index + 1));
            postgres.push_str(&format!("${}{rest}", index + 1));
        }
        sqlite.push('\n');
        postgres.push('\n');
    }
    Statement {
        sqlite: sqlite.trim().to_owned(),
        postgres: postgres.trim().to_owned(),
        params,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_match_the_file() {
        let listed: Vec<&str> = Recipe::ALL.iter().map(|recipe| recipe.name()).collect();
        let lines = SOURCE.lines();
        let in_file: Vec<&str> = lines
            .filter_map(|line| line.strip_prefix("-- name: "))
            .collect();
        assert_eq!(in_file, listed);
        for recipe in Recipe::ALL {
            assert!(!recipe.statements().is_empty(), "{}", recipe.name());
        }
    }

    #[test]
    fn a_repeated_parameter_keeps_its_number() {
        let [lease] = Recipe::AcquireLease.statements() else {
            panic!("one statement expected");
        };
        assert_eq!(lease.params, ["owner", "expires", "now", "run"]);
        assert!(
            lease
                .sqlite
                .contains("lease_expires_ms <= ?3 OR lease_owner = ?1")
        );
        assert!(lease.postgres.contains("run_id = $4"));
        assert_eq!(Recipe::AppendEvent.statements().len(), 2);
    }
}
