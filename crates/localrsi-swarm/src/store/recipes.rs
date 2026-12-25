//! The named statements of `recipes.sql` (`03`, section 7.4), with parameters made positional.

use std::sync::LazyLock;

const SOURCE: &str = include_str!("recipes.sql");

/// Every recipe. The test `names_match_the_file` keeps this list and the file equal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Recipe {
    AcquireLease,
    Fence,
    ReadEnds,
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
    CountCrash,
    ApplyTurn,
    AppendEvent,
    AppendControl,
    CloseEpoch,
    RegisterHypothesis,
    RegisterImplicit,
    CountHypothesis,
    PutReceipt,
    PutBlob,
    PutMessage,
    PutAgent,
    MoveAgent,
    OfferElite,
    VacateCell,
    ListTest,
    LinkLineage,
    AddPopulation,
    LinkPopulation,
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

/// Statements as a part of a text with several for SQLite. Its driver sends every text to the thread of
/// the connection and waits for the answer. That takes longer than most statements do, and all agents
/// wait for the end of the transaction (NFR-011). See [`Phrase`].
#[derive(Debug)]
pub(crate) struct Script {
    pub(crate) sql: String,
    /// One for each `?`, so the same name can be in here several times.
    pub(crate) params: Vec<&'static str>,
    pub(crate) statements: usize,
}

impl Script {
    /// `text` has parameters like `:run`, and each statement ends with a semicolon.
    pub(crate) fn new(text: &'static str) -> Self {
        let (mut sql, mut params) = (String::new(), Vec::new());
        // The driver counts the numbers of `?1` through all statements of a text, gaps included, and
        // then leaves out the last values. It has no trouble with a plain `?`.
        for (text, param) in pieces(text) {
            sql.push_str(text);
            if let Some(param) = param {
                sql.push('?');
                params.push(param);
            }
        }
        let statements = sql.matches(';').count();
        Self {
            sql,
            params,
            statements,
        }
    }

    /// The same one `times` times.
    fn repeated(&self, times: usize) -> Self {
        Self {
            sql: self.sql.repeat(times),
            params: self.params.repeat(times),
            statements: self.statements * times,
        }
    }
}

static SCRIPTS: LazyLock<Vec<Script>> = LazyLock::new(|| {
    let bodies = Recipe::ALL.iter().map(|recipe| body(recipe.name()));
    bodies
        .map(|body| Script::new(body.unwrap_or_default()))
        .collect()
});

/// One recipe for many rows, of which as many as possible go in one text (see [`Script`]). Single
/// statements are faster here than one with all rows in it: for `INSERT` with `SELECT` into a table
/// with triggers, SQLite makes a temporary table, and reading rows from JSON takes longer than
/// writing them.
#[derive(Debug)]
pub(crate) struct Copies {
    /// The recipe itself, so that it can be a part of a [`Phrase`].
    one: &'static Script,
    four: Script,
    sixteen: Script,
}

impl Copies {
    pub(crate) fn of(recipe: Recipe) -> Self {
        let one = recipe.script();
        Self {
            one,
            four: one.repeated(4),
            sixteen: one.repeated(16),
        }
    }

    /// The text that the next rows of `left` go into, and how many it takes.
    pub(crate) fn fitting(&self, left: usize) -> (usize, &Script) {
        match left {
            0..=1 => (1, self.one),
            2..=4 => (4, &self.four),
            _ => (16, &self.sixteen),
        }
    }
}

/// Recipes that come one after the other in most transactions, as one text (see [`Script`]). The driver
/// keeps every text prepared that it has seen, and one of these takes up to 200 KB. So they are few and
/// fixed: a text for everything that a transaction does would have hundreds of forms.
#[derive(Debug)]
pub(crate) struct Phrase {
    pub(crate) scripts: Vec<&'static Script>,
    pub(crate) sql: String,
}

/// The longer ones first.
pub(crate) static PHRASES: LazyLock<Vec<Phrase>> = LazyLock::new(|| {
    use Recipe::{
        AppendControl, AppendEvent, ApplyTurn, Fence, FinishStep, ForgetAttempts, MoveAgent,
        OpenStep, PutBlob, PutMessage, PutReceipt, Reserve, SettleRun,
    };
    let phrases: [&[Recipe]; 14] = [
        // The answer of a model that asks for a tool, and the step of that tool.
        &[
            Fence,
            AppendControl,
            PutBlob,
            SettleRun,
            FinishStep,
            ForgetAttempts,
            AppendEvent,
            PutMessage,
            OpenStep,
            MoveAgent,
        ],
        // The end of a tool with one receipt, and that of its turn.
        &[
            PutBlob,
            PutReceipt,
            SettleRun,
            FinishStep,
            ForgetAttempts,
            AppendEvent,
            PutMessage,
            ApplyTurn,
            MoveAgent,
        ],
        // The same answer, behind other events.
        &[
            PutBlob,
            SettleRun,
            FinishStep,
            ForgetAttempts,
            AppendEvent,
            PutMessage,
            OpenStep,
            MoveAgent,
        ],
        // The end of a call and the grant of the next one. A lane is idle meanwhile (NFR-011).
        &[
            Fence,
            AppendControl,
            AppendControl,
            Reserve,
            OpenStep,
            MoveAgent,
        ],
        // Any other answer.
        &[
            PutBlob,
            SettleRun,
            FinishStep,
            ForgetAttempts,
            AppendEvent,
            PutMessage,
        ],
        // The end of a tool that found new groups. They need an answer of their own.
        &[
            PutBlob,
            PutReceipt,
            SettleRun,
            FinishStep,
            ForgetAttempts,
            AppendEvent,
        ],
        // The end of a tool, after its receipts.
        &[SettleRun, FinishStep, ForgetAttempts, AppendEvent],
        &[PutMessage, ApplyTurn, MoveAgent],
        // A grant.
        &[Reserve, OpenStep, MoveAgent],
        &[OpenStep, MoveAgent],
        // Every transaction begins like this.
        &[Fence, AppendControl, AppendControl, AppendControl],
        &[Fence, AppendControl, AppendControl],
        &[Fence, AppendControl],
        &[AppendControl, AppendControl],
    ];
    let phrase = |recipes: &&[Recipe]| {
        let scripts: Vec<_> = recipes.iter().map(|recipe| recipe.script()).collect();
        let sql = scripts.iter().map(|script| script.sql.as_str()).collect();
        Phrase { scripts, sql }
    };
    phrases.iter().map(phrase).collect()
});

static STATEMENTS: LazyLock<Vec<Vec<Statement>>> = LazyLock::new(|| {
    Recipe::ALL
        .iter()
        .map(|recipe| body(recipe.name()).map(statements).unwrap_or_default())
        .collect()
});

impl Recipe {
    pub const ALL: [Self; 42] = [
        Self::AcquireLease,
        Self::Fence,
        Self::ReadEnds,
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
        Self::CountCrash,
        Self::ApplyTurn,
        Self::AppendEvent,
        Self::AppendControl,
        Self::CloseEpoch,
        Self::RegisterHypothesis,
        Self::RegisterImplicit,
        Self::CountHypothesis,
        Self::PutReceipt,
        Self::PutBlob,
        Self::PutMessage,
        Self::PutAgent,
        Self::MoveAgent,
        Self::OfferElite,
        Self::VacateCell,
        Self::ListTest,
        Self::LinkLineage,
        Self::AddPopulation,
        Self::LinkPopulation,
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
            Self::ReadEnds => "read_ends",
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
            Self::CountCrash => "count_crash",
            Self::ApplyTurn => "apply_turn",
            Self::AppendEvent => "append_event",
            Self::AppendControl => "append_control",
            Self::CloseEpoch => "close_epoch",
            Self::RegisterHypothesis => "register_hypothesis",
            Self::RegisterImplicit => "register_implicit",
            Self::CountHypothesis => "count_hypothesis",
            Self::PutReceipt => "put_receipt",
            Self::PutBlob => "put_blob",
            Self::PutMessage => "put_message",
            Self::PutAgent => "put_agent",
            Self::MoveAgent => "move_agent",
            Self::OfferElite => "offer_elite",
            Self::VacateCell => "vacate_cell",
            Self::ListTest => "list_test",
            Self::LinkLineage => "link_lineage",
            Self::AddPopulation => "add_population",
            Self::LinkPopulation => "link_population",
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

    pub(crate) fn script(self) -> &'static Script {
        static NONE: Script = Script {
            sql: String::new(),
            params: Vec::new(),
            statements: 0,
        };
        SCRIPTS.get(self as usize).unwrap_or(&NONE)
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

/// The text without its comments, cut at the parameters: each piece with the parameter after it.
fn pieces(text: &'static str) -> impl Iterator<Item = (&'static str, Option<&'static str>)> {
    let lines = text
        .split_inclusive('\n')
        .filter(|line| !line.trim_start().starts_with("--"));
    lines.flat_map(|line| {
        let mut rest = Some(line);
        std::iter::from_fn(move || {
            let text = rest.take()?;
            let Some((before, after)) = text.split_once(':') else {
                return Some((text, None));
            };
            let end = after
                .find(|c: char| !(c.is_ascii_lowercase() || c == '_'))
                .unwrap_or(after.len());
            let (name, after) = after.split_at(end);
            rest = Some(after);
            Some((before, Some(name)))
        })
    })
}

fn number_params(text: &'static str) -> Statement {
    let (mut sqlite, mut postgres) = (String::new(), String::new());
    let mut params: Vec<&'static str> = Vec::new();
    for (text, param) in pieces(text) {
        sqlite.push_str(text);
        postgres.push_str(text);
        if let Some(name) = param {
            let index = params.iter().position(|known| *known == name);
            let index = index.unwrap_or_else(|| {
                params.push(name);
                params.len() - 1
            });
            sqlite.push_str(&format!("?{}", index + 1));
            postgres.push_str(&format!("${}", index + 1));
        }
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

    /// The driver keeps 100 texts prepared per connection, so nothing that a commit sends may be made
    /// up on the way (`11f`, 10).
    #[test]
    fn phrases_are_few_and_the_longest_is_found_first() {
        assert!(PHRASES.len() <= 14);
        let same = |a: &&Script, b: &&Script| std::ptr::eq(*a, *b);
        for (at, phrase) in PHRASES.iter().enumerate() {
            let params: usize = phrase
                .scripts
                .iter()
                .map(|script| script.params.len())
                .sum();
            assert_eq!(phrase.sql.matches('?').count(), params);
            let statements: usize = phrase.scripts.iter().map(|script| script.statements).sum();
            assert_eq!(phrase.sql.matches(';').count(), statements);
            assert!(phrase.scripts.len() > 1);
            for shorter in &PHRASES[..at] {
                let mut both = shorter.scripts.iter().zip(&phrase.scripts);
                assert!(
                    shorter.scripts.len() > phrase.scripts.len() || !both.all(|(a, b)| same(a, b)),
                    "phrase {at} is never reached"
                );
            }
        }
    }

    #[test]
    fn a_script_has_a_value_for_each_place() {
        for recipe in Recipe::ALL {
            let script = recipe.script();
            assert_eq!(script.sql.matches('?').count(), script.params.len());
            assert_eq!(script.statements, recipe.statements().len());
            assert!(!script.sql.contains("--") && !script.sql.contains(':'));
        }
        let script = Recipe::AppendEvent.script().repeated(2);
        assert_eq!(script.params[..5], ["run", "now", "event", "body", "run"]);
        assert_eq!((script.params.len(), script.statements), (10, 4));
    }
}
