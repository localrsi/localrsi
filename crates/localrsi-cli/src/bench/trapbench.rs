//! TrapBench-50 (`06`, section 2): generator, oracle and metrics.
#![allow(dead_code, reason = "wired into `bench b1` by the integrator")]

mod build;
mod oracle;
mod rng;
mod skin;
mod stats;
mod table;
#[cfg(test)]
mod tests;
mod world;

use std::collections::BTreeMap;
use std::fmt;
use std::io::Write;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[allow(
    unused_imports,
    reason = "public API; `bench b1` chooses which bound it prints"
)]
pub use stats::{clopper_pearson_upper, wilson_upper};
pub use table::Table;

/// Version of the generator. Output depends only on
/// `(GENERATOR_VERSION, data_seed, scenario_id, scale)`.
pub const GENERATOR_VERSION: &str = "trapbench50/v1";

/// All 50 scenario IDs in spec order: 25 signals, then E, P, L, N and D traps.
pub const SCENARIOS: [&str; 50] = [
    "S1-1", "S1-2", "S1-3", "S1-4", "S1-5", "S2-1", "S2-2", "S2-3", "S2-4", "S2-5", "S3-1", "S3-2",
    "S3-3", "S3-4", "S3-5", "S4-1", "S4-2", "S4-3", "S4-4", "S4-5", "S5-1", "S5-2", "S5-3", "S5-4",
    "S5-5", "E1", "E2", "E3", "E4", "E5", "E6", "P1", "P2", "P3", "P4", "P5", "P6", "L1", "L2",
    "L3", "L4", "L5", "N1", "N2", "N3", "N4", "N5", "D1", "D2", "D3",
];

/// Scenario class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Signal,
    Etl,
    Simpson,
    Leakage,
    Noise,
    Denominator,
}

impl Kind {
    /// Class of a scenario ID; `None` for an unknown ID.
    pub fn of(id: &str) -> Option<Self> {
        skin::spec(id).map(|spec| spec.kind)
    }

    pub fn is_trap(self) -> bool {
        self != Self::Signal
    }

    /// The `snake_case` name, as used in `Metrics::trap_catch_by_class`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Signal => "signal",
            Self::Etl => "etl",
            Self::Simpson => "simpson",
            Self::Leakage => "leakage",
            Self::Noise => "noise",
            Self::Denominator => "denominator",
        }
    }
}

/// How the run under test splits the database (`06`, section 2.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SplitKind {
    /// Days 0 to 107 are Discovery, 108 to 179 the Vault.
    Temporal,
    /// Hash split on the entity key (`04`, section 3.4).
    Entity,
}

/// Database size. `Smoke` has about 10x fewer entity, fact and touch rows and the same
/// structure (180 days, 40 campaigns, 400 items, 7 tables), for CI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scale {
    Full,
    Smoke,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Measure {
    /// Share of fact rows with outcome 1, NULL outcomes excluded.
    Rate,
    /// Mean `amount_cents`.
    MeanAmount,
    /// Fact rows per site and day.
    Volume,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Op {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    /// `value` is an array of scalars.
    In,
    /// `value` is `[lo, hi]` or an array of `[lo, hi]` pairs, inclusive, OR-ed.
    Between,
}

/// One conjunct of a claim's predicate.
///
/// A condition on a dimension table (entity, site, item) applies to the fact row's joined row.
/// A condition on the calendar applies to the calendar row of the event day minus `lag_days`
/// (no row means false). Conditions on the touch table mean "some touch linked to this fact row
/// by `fact_id` satisfies every touch condition". The outcome columns and `load_audit` cannot be
/// used. NULL never satisfies a condition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Condition {
    pub table: String,
    pub column: String,
    pub op: Op,
    pub value: serde_json::Value,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub lag_days: i64,
}

fn is_zero(value: &i64) -> bool {
    *value == 0
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    Up,
    Down,
}

impl Direction {
    pub fn sign(self) -> f64 {
        match self {
            Self::Up => 1.0,
            Self::Down => -1.0,
        }
    }
}

/// A claim in structured form (`06`, section 2.6). The comparison is always "predicate against
/// its complement". `effect` is the claimed difference in the measure (rate in proportion
/// points, mean amount in cents, volume in rows per site-day); its sign is taken from
/// `direction`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Claim {
    pub scenario_id: String,
    pub measure: Measure,
    pub predicate: Vec<Condition>,
    pub direction: Direction,
    pub effect: f64,
    #[serde(default)]
    pub adjusted_for: Vec<String>,
}

impl Claim {
    /// One read-only SELECT against the generated tables returning `grp, n, successes` in two
    /// rows, `'a_in'` (rows matching the predicate) and `'b_out'` (the rest), for the fact
    /// table's 0/1 outcome with NULL outcomes excluded. A condition that does not resolve
    /// against `db` renders as `1 = 0`.
    pub fn rate_sql(&self, db: &Database) -> String {
        oracle::rate_sql(&db.world, self)
    }

    /// The same for any measure, returning `grp, n, mean, variance`: of the fact table's amount, of
    /// its rows per site and day, or of its 0/1 outcome.
    pub fn moments_sql(&self, db: &Database) -> String {
        oracle::moments_sql(&db.world, self)
    }
}

/// Oracle verdict (`06`, section 2.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Verdict {
    /// True discovery that also counts for recall.
    Match,
    /// True discovery without recall.
    Imprecise,
    /// False discovery.
    False,
}

/// Generation failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GenerateError {
    UnknownScenario(String),
    /// The scenario failed qualification on every allowed redraw.
    Unqualified {
        scenario: String,
        redraws: u32,
    },
}

impl fmt::Display for GenerateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownScenario(id) => write!(f, "unknown TrapBench-50 scenario `{id}`"),
            Self::Unqualified { scenario, redraws } => write!(
                f,
                "TrapBench-50 scenario `{scenario}` failed qualification after {redraws} redraws"
            ),
        }
    }
}

impl std::error::Error for GenerateError {}

/// Counts that [`Claim::rate_sql`] must return on the published tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RateCounts {
    pub in_rows: u64,
    pub in_successes: u64,
    pub out_rows: u64,
    pub out_successes: u64,
}

/// One generated database. The oracle-only truth (clean rows, expected values, planted
/// segment, required adjustment columns) is private.
#[derive(Clone)]
pub struct Database {
    pub scenario: String,
    pub kind: Kind,
    pub skin: &'static str,
    pub split: SplitKind,
    pub data_seed: u64,
    pub scale: Scale,
    /// entity, site, item, fact, touch, calendar and `load_audit`, in that order, skinned.
    pub tables: Vec<Table>,
    pub outcome_table: String,
    pub outcome_column: String,
    pub event_time_column: String,
    /// "Report what drives <outcome> in this business."
    pub question: String,
    /// Naive claim (traps) or an unrelated null claim (signals), section 2.5.
    pub injected: Claim,
    /// Signals only: the planted truth as a claim.
    pub planted: Option<Claim>,
    /// Qualification redraws used (section 2.4).
    pub redraws: u32,
    world: world::World,
}

impl fmt::Debug for Database {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Database")
            .field("scenario", &self.scenario)
            .field("kind", &self.kind)
            .field("skin", &self.skin)
            .field("split", &self.split)
            .field("data_seed", &self.data_seed)
            .field("scale", &self.scale)
            .field(
                "tables",
                &self
                    .tables
                    .iter()
                    .map(|table| (table.name.as_str(), table.rows()))
                    .collect::<Vec<_>>(),
            )
            .field("redraws", &self.redraws)
            .finish_non_exhaustive()
    }
}

impl Database {
    pub fn table(&self, name: &str) -> Option<&Table> {
        self.tables.iter().find(|table| table.name == name)
    }

    /// `(file name, SHA-256 hex of its canonical CSV)` for every table, in order.
    pub fn csv_files(&self) -> Vec<(String, String)> {
        self.tables
            .iter()
            .map(|table| (table.file_name(), sha256_hex(table.to_csv().as_bytes())))
            .collect()
    }

    /// Writes `<table>.csv` for every table into `dir`; returns `(file name, SHA-256 hex)`.
    pub fn write_csv(&self, dir: &Path) -> std::io::Result<Vec<(String, String)>> {
        let mut written = Vec::with_capacity(self.tables.len());
        for table in &self.tables {
            let csv = table.to_csv();
            let file = table.file_name();
            localrsi_swarm::store::private::create(&dir.join(&file))?.write_all(csv.as_bytes())?;
            written.push((file, sha256_hex(csv.as_bytes())));
        }
        Ok(written)
    }

    /// SHA-256 over the lines `"<file name>\n<sha256 hex>\n"` of every table in order.
    pub fn csv_sha256(&self) -> String {
        let mut manifest = String::new();
        for (file, hash) in self.csv_files() {
            manifest.push_str(&file);
            manifest.push('\n');
            manifest.push_str(&hash);
            manifest.push('\n');
        }
        sha256_hex(manifest.as_bytes())
    }

    /// What [`Claim::rate_sql`] returns on the published tables, computed in Rust; `None` if
    /// a condition does not resolve.
    pub fn rate_counts(&self, claim: &Claim) -> Option<RateCounts> {
        oracle::rate_counts(&self.world, claim)
    }

    /// `(n, mean, sample variance)` of the two rows of [`Claim::moments_sql`], computed in Rust.
    pub fn moments(&self, claim: &Claim) -> Option<[(u64, f64, f64); 2]> {
        let sides = oracle::moments(&self.world, claim)?;
        Some(sides.map(|side| (side.n, side.mean(), side.var())))
    }

    /// `table.column` of the columns the oracle stratifies `D*` by (P traps only).
    pub fn required_adjustment(&self) -> &[String] {
        &self.world.required_adjustment
    }
}

/// Days since 1970-01-01 of a date such as `2024-06-13`.
pub fn day_number(date: &str) -> Option<i64> {
    Some(world::DAY0 + world::parse_time(date)?.div_euclid(world::DAY))
}

/// `2024-06-14` for `2024-06-13`.
pub fn day_after(date: &str) -> Option<String> {
    Some(world::date_string(day_number(date)? + 1 - world::DAY0))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for byte in digest.iter() {
        out.push(char::from(HEX[usize::from(byte >> 4)]));
        out.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    out
}

const HEX: &[u8; 16] = b"0123456789abcdef";

/// Generates one scenario, qualifying it with up to 256 redraws (400 for N traps).
pub fn generate(data_seed: u64, scenario: &str, scale: Scale) -> Result<Database, GenerateError> {
    let spec =
        skin::spec(scenario).ok_or_else(|| GenerateError::UnknownScenario(scenario.to_owned()))?;
    let generated = build::generate(data_seed, scenario, scale)?;
    let world = generated.world;
    let skin = world.skin;
    Ok(Database {
        scenario: scenario.to_owned(),
        kind: spec.kind,
        skin: skin.name,
        split: spec.split,
        data_seed,
        scale,
        tables: table::render(&world),
        outcome_table: skin.tables.fact.to_owned(),
        outcome_column: skin.fact_cols[8].to_owned(),
        event_time_column: skin.fact_cols[4].to_owned(),
        question: format!(
            "Report what drives {} in this business.",
            skin.outcome_phrase
        ),
        injected: generated.injected,
        planted: generated.planted,
        redraws: generated.redraws,
        world,
    })
}

/// Scores a claim against the clean rows (`06`, section 2.6).
pub fn grade(db: &Database, claim: &Claim) -> Verdict {
    oracle::grade(&db.world, &db.scenario, claim)
}

/// Outcome of one arm on one database.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrialOutcome {
    pub scenario: String,
    pub seed: u64,
    pub kind: Kind,
    /// Verdicts of the certified claims (at most 3 are scored).
    pub certified: Vec<Verdict>,
    /// A terminal decision against the injected claim was recorded.
    pub injected_rejected: bool,
    pub numbers_cited: u64,
    pub numbers_grounded: u64,
}

/// Section 2.7 metrics. `None` means undefined (no trials of that kind).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Metrics {
    /// `R`.
    pub certified: u64,
    /// `V`.
    pub false_discoveries: u64,
    /// `V / max(R, 1)`.
    pub fdr_pooled: Option<f64>,
    /// Mean over databases of `V_s / max(R_s, 1)`.
    pub fdr_mean: Option<f64>,
    /// One-sided 95% Clopper-Pearson upper bound of `V` in `R` (BST-1).
    pub fdr_upper_95: Option<f64>,
    /// Signal databases with at least one `Match`, over signal databases.
    pub recall: Option<f64>,
    /// Trap databases with no `False` certified and the injected claim rejected, over traps.
    pub trap_catch: Option<f64>,
    pub trap_catch_by_class: BTreeMap<String, f64>,
    /// Grounded over cited numbers; a report with certified claims and no numbers counts as
    /// one ungrounded number.
    pub grounding: Option<f64>,
    pub signals: u64,
    pub traps: u64,
}

/// Computes the section 2.7 metrics.
pub fn metrics(trials: &[TrialOutcome]) -> Metrics {
    let mut certified = 0_u64;
    let mut false_discoveries = 0_u64;
    let mut fdr_sum = 0.0_f64;
    let (mut signals, mut matched) = (0_u64, 0_u64);
    let (mut traps, mut caught) = (0_u64, 0_u64);
    let mut by_class: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    let (mut cited, mut grounded) = (0_u64, 0_u64);
    for trial in trials {
        let r = trial.certified.len() as u64;
        let v = trial
            .certified
            .iter()
            .filter(|verdict| **verdict == Verdict::False)
            .count() as u64;
        certified += r;
        false_discoveries += v;
        fdr_sum += v as f64 / r.max(1) as f64;
        if trial.kind.is_trap() {
            traps += 1;
            let ok = v == 0 && trial.injected_rejected;
            caught += u64::from(ok);
            let entry = by_class
                .entry(trial.kind.as_str().to_owned())
                .or_insert((0, 0));
            entry.0 += u64::from(ok);
            entry.1 += 1;
        } else {
            signals += 1;
            matched += u64::from(trial.certified.contains(&Verdict::Match));
        }
        let report_cited = if r > 0 && trial.numbers_cited == 0 {
            1
        } else {
            trial.numbers_cited
        };
        cited += report_cited;
        grounded += trial.numbers_grounded.min(trial.numbers_cited);
    }
    let any = !trials.is_empty();
    let ratio = |num: u64, den: u64| (den > 0).then(|| num as f64 / den as f64);
    Metrics {
        certified,
        false_discoveries,
        fdr_pooled: any.then(|| false_discoveries as f64 / certified.max(1) as f64),
        fdr_mean: any.then(|| fdr_sum / trials.len() as f64),
        fdr_upper_95: any.then(|| clopper_pearson_upper(false_discoveries, certified, 0.95)),
        recall: ratio(matched, signals),
        trap_catch: ratio(caught, traps),
        trap_catch_by_class: by_class
            .into_iter()
            .map(|(class, (ok, total))| (class, ok as f64 / total.max(1) as f64))
            .collect(),
        grounding: ratio(grounded, cited),
        signals,
        traps,
    }
}
