//! The dataset auditor: task inference (SP-01), leakage tests (`05` 6.3, SP-02) and the split.
//!
//! Pure and CPU-bound. It reads labels, so its output holds counts and column names, never cells.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use localrsi_types::{
    error::SwarmError,
    num::FiniteF64,
    redact::Redacted,
    schema,
    specialize::{
        AuditIssue, AuditIssueKind as Issue, AuditSeverity as Severity, DatasetAuditReport,
        SpecializeConfig, TaskKind,
    },
};

use crate::{
    frame::{Column, Frame, Kind, times},
    math::{config, insufficient, mean, share, sum},
    metric::{self, Truth, auc_from_ranks, canonical_json, ranks},
    minhash,
    split::{Clusters, Scope, Split, SplitInput, shared, split},
};

/// Fewer labelled rows cannot be split five ways (exit code 4).
const MIN_ROWS: usize = 50;
const POWER: f64 = 0.98;
const MISSINGNESS: f64 = 0.90;
const TAUTOLOGY_R2: f64 = 0.999;
/// A column may repeat values without being an entity key, e.g. a type code.
const MIN_ENTITIES: usize = 20;

/// The report, and what the pipeline needs to go on.
pub(crate) struct Audited {
    pub report: DatasetAuditReport,
    pub frame: Frame,
    pub split: Split,
    pub truth: Vec<Option<Truth>>,
    /// Class names, most frequent first. Empty for numeric targets.
    pub classes: Vec<String>,
    pub text_columns: Vec<String>,
    /// Neither target, group, time nor ID-like.
    pub features: Vec<String>,
    pub groups: Option<Vec<Option<u32>>>,
    pub times: Option<Vec<Option<f64>>>,
}

impl Audited {
    /// The rarer class of a binary task: the one worth finding.
    pub fn positive(&self) -> Option<&str> {
        (self.report.task == TaskKind::Binary)
            .then(|| self.classes.last().map(String::as_str))
            .flatten()
    }
}

struct Labels {
    truth: Vec<Option<Truth>>,
    /// Class index per row, for classification.
    codes: Option<Vec<Option<u32>>>,
    classes: Vec<String>,
    /// Numeric value per row, for regression and forecasting.
    numbers: Option<Vec<Option<f64>>>,
}

struct Report(Vec<AuditIssue>);

impl Report {
    fn add(
        &mut self,
        kind: Issue,
        severity: Severity,
        columns: &[&str],
        rows: u64,
        metric: Option<f64>,
        remedy: &'static str,
    ) {
        self.0.push(AuditIssue {
            kind,
            severity,
            columns: columns.iter().map(|c| (*c).to_owned()).collect(),
            rows_affected: rows,
            metric: metric.and_then(|m| FiniteF64::new(m).ok()),
            remedy: Redacted::literal(remedy),
        });
    }
}

fn mean_words(column: &Column) -> f64 {
    let counts: Vec<f64> = (0..column.len())
        .filter_map(|row| column.text(row))
        .map(|text| text.split_whitespace().count() as f64)
        .collect();
    mean(&counts).unwrap_or(0.0)
}

/// Sentences, not category names.
fn is_free_text(column: &Column) -> bool {
    column.is_text() && mean_words(column) >= minhash::MIN_WORDS as f64
}

fn is_json(column: &Column) -> bool {
    let (mut seen, mut json) = (0u64, 0u64);
    for text in (0..column.len()).filter_map(|row| column.text(row)) {
        seen += 1;
        let text = text.trim_start();
        json += u64::from(
            text.starts_with(['{', '['])
                && serde_json::from_str::<serde::de::IgnoredAny>(text).is_ok(),
        );
    }
    seen > 0 && json * 100 >= seen * 99
}

/// At least 90% of the steps between distinct times are within 10% of the median step, which
/// covers calendar months.
fn regular_spacing(times: &[Option<f64>]) -> bool {
    let mut distinct: Vec<f64> = times.iter().copied().flatten().collect();
    distinct.sort_by(f64::total_cmp);
    distinct.dedup();
    let mut steps: Vec<f64> = distinct.windows(2).map(|w| w[1] - w[0]).collect();
    if steps.len() < 10 {
        return false;
    }
    steps.sort_by(f64::total_cmp);
    let median = steps[steps.len() / 2];
    let near = steps
        .iter()
        .filter(|s| (**s - median).abs() <= 0.1 * median)
        .count();
    near * 10 >= steps.len() * 9
}

/// SP-01.
fn infer_task(target: &Column, times: Option<&[Option<f64>]>) -> Result<TaskKind, SwarmError> {
    let (_, distinct) = target.codes();
    if distinct < 2 {
        return Err(insufficient(
            "the target: distinct values",
            2,
            distinct as u64,
        ));
    }
    Ok(match target.kind {
        Kind::Text if is_json(target) => TaskKind::Extraction,
        Kind::Text if distinct > 50 || is_free_text(target) && distinct > 2 => TaskKind::Generation,
        _ if distinct == 2 => TaskKind::Binary,
        Kind::Text => TaskKind::Multiclass,
        Kind::Time => return Err(config("the target is a date; choose a number or a label")),
        _ if distinct > 20 && times.is_some_and(regular_spacing) => TaskKind::Forecasting,
        _ if distinct > 20 => TaskKind::Regression,
        _ => TaskKind::Multiclass,
    })
}

fn read_labels(target: &Column, task: TaskKind) -> Result<Labels, SwarmError> {
    let rows = target.len();
    if matches!(task, TaskKind::Regression | TaskKind::Forecasting) {
        if target.is_text() {
            return Err(config("a numeric task needs a numeric target"));
        }
        let numbers: Vec<Option<f64>> = (0..rows).map(|r| target.number(r)).collect();
        return Ok(Labels {
            truth: numbers.iter().map(|v| v.map(Truth::Number)).collect(),
            codes: None,
            classes: vec![],
            numbers: Some(numbers),
        });
    }
    let texts: Vec<Option<String>> = (0..rows)
        .map(|row| {
            let text = target.render(row)?;
            Some(if task == TaskKind::Extraction {
                canonical_json(&text)
            } else {
                text
            })
        })
        .collect();
    let truth = texts.iter().cloned().map(|t| t.map(Truth::Label)).collect();
    if matches!(task, TaskKind::Extraction | TaskKind::Generation) {
        return Ok(Labels {
            truth,
            codes: None,
            classes: vec![],
            numbers: None,
        });
    }
    let mut counts: BTreeMap<&str, u64> = BTreeMap::new();
    for text in texts.iter().flatten() {
        *counts.entry(text).or_default() += 1;
    }
    let mut classes: Vec<(&str, u64)> = counts.into_iter().collect();
    classes.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    if task == TaskKind::Binary && classes.len() != 2 {
        return Err(config(
            "a binary task needs a target with exactly two values",
        ));
    }
    if classes.len() > 1_000 {
        return Err(config(
            "the target has more than 1,000 classes; use --task generation",
        ));
    }
    let index: HashMap<&str, u32> = classes
        .iter()
        .zip(0..)
        .map(|((name, _), i)| (*name, i))
        .collect();
    let codes = texts
        .iter()
        .map(|t| index.get(t.as_deref()?).copied())
        .collect();
    let classes = classes.iter().map(|(name, _)| (*name).to_owned()).collect();
    Ok(Labels {
        truth,
        codes: Some(codes),
        classes,
        numbers: None,
    })
}

/// Combined code of several columns. `None` when any of them is null.
fn group_codes(frame: &Frame, names: &[String]) -> Result<Vec<Option<u32>>, SwarmError> {
    let columns: Vec<&Column> = names
        .iter()
        .map(|n| frame.column(n))
        .collect::<Result<_, _>>()?;
    let mut seen: HashMap<Vec<u8>, u32> = HashMap::new();
    Ok((0..frame.rows)
        .map(|row| {
            let mut key = vec![];
            for column in &columns {
                if column.is_null(row) {
                    return None;
                }
                column.key(row, &mut key);
            }
            let next = seen.len() as u32;
            Some(*seen.entry(key).or_insert(next))
        })
        .collect())
}

/// Rows whose code occurs more than once.
fn repeated(codes: &[Option<u32>], usable: &[bool]) -> u64 {
    let mut counts: HashMap<u32, u64> = HashMap::new();
    for code in codes
        .iter()
        .zip(usable)
        .filter(|(_, u)| **u)
        .filter_map(|(c, _)| *c)
    {
        *counts.entry(code).or_default() += 1;
    }
    counts.values().filter(|n| **n > 1).sum()
}

fn words_of(name: &str) -> Vec<String> {
    let mut out = vec![String::new()];
    let mut lower = false;
    for c in name.chars() {
        if !c.is_alphanumeric() || (c.is_uppercase() && lower) {
            out.push(String::new());
        }
        lower = c.is_lowercase();
        if let Some(word) = out.last_mut().filter(|_| c.is_alphanumeric()) {
            word.extend(c.to_lowercase());
        }
    }
    out.retain(|word| !word.is_empty());
    out
}

const ENTITY_WORDS: [&str; 27] = [
    "patient",
    "subject",
    "user",
    "customer",
    "client",
    "member",
    "account",
    "person",
    "household",
    "device",
    "claim",
    "document",
    "doc",
    "pmid",
    "author",
    "student",
    "employee",
    "driver",
    "vehicle",
    "company",
    "participant",
    "donor",
    "borrower",
    "mrn",
    "ssn",
    "email",
    "card",
];
const ID_WORDS: [&str; 9] = [
    "id", "ids", "nbr", "uuid", "guid", "key", "number", "num", "no",
];

/// Does the name say that the values are entities? `Some(true)` when it names a kind of entity,
/// `Some(false)` when it only names some identifier.
fn entity_name(name: &str) -> Option<bool> {
    let words = words_of(name);
    let has = |list: &[&str]| words.iter().any(|w| list.contains(&w.as_str()));
    if has(&ENTITY_WORDS) && !has(&["type", "status", "count", "age", "segment", "tier"]) {
        Some(true)
    } else {
        has(&ID_WORDS).then_some(false)
    }
}

/// Does this column name repeat entities across rows? Names decide first, then the shape of the
/// values: an admission-type code repeats too, but has few levels for its rows.
fn is_entity(column: &Column, distinct: usize, rows: usize) -> bool {
    if matches!(column.kind, Kind::Float | Kind::Bool | Kind::Time)
        || distinct < MIN_ENTITIES
        || distinct * 100 > rows * 95
    {
        return false;
    }
    let named = match entity_name(&column.name) {
        Some(strong) => strong || distinct * 100 >= rows,
        None => false,
    };
    // A free-text column that mostly repeats itself is a claim, a question or a document. A few
    // copied texts are duplicates instead, and are clustered.
    let repeated_text = is_free_text(column) && distinct * 2 <= rows;
    named || repeated_text
}

/// Values of one column with rows in development and in the Vault, counted by the data plane,
/// which alone can see both sides (`11e`, P2-H1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VaultOverlap {
    pub column: String,
    /// Rows of both sides that have a value.
    pub rows: u64,
    /// Different values on both sides together.
    pub distinct: u64,
    /// Values with rows on both sides.
    pub shared: u64,
}

/// What the counts prove about entities across the Vault split, in one line for the operator and
/// the model card. A guarantee needs a declared key that really names entities, which a value of
/// its own in every row does not, and a measured count of zero. Everything else says that there
/// is no guarantee.
#[must_use]
pub fn describe_vault_overlap(group: &[String], overlap: &[VaultOverlap]) -> String {
    let mut out = match group {
        [] => "no guarantee without --group".to_owned(),
        [group] => match overlap.iter().find(|entry| entry.column == *group) {
            None => format!("no guarantee, `{group}` was not counted"),
            Some(entry) if entry.distinct >= entry.rows => format!(
                "no guarantee, `{group}` is different in every row and so names rows, not entities"
            ),
            Some(entry) => format!(
                "{} of {} `{group}` values, counted on both sides",
                entry.shared, entry.distinct
            ),
        },
        _ => "no guarantee for more than one --group".to_owned(),
    };
    for entry in overlap {
        let named = entity_name(&entry.column).is_some() && !group.contains(&entry.column);
        if named && entry.shared > 0 {
            out.push_str(&format!(
                "; {} of {} `{}` values are on both sides",
                entry.shared, entry.distinct, entry.column
            ));
        }
    }
    out
}

/// Adds what the data plane counted across the Vault split to the report. Without `--group`, an
/// entity on both sides blocks like one that repeats inside development: the Vault would score
/// entities that the model has seen. The development rows alone cannot show this, because an
/// entity may have a single row there. Beside a group it is a warning.
pub(crate) fn add_vault_overlap(
    report: &mut DatasetAuditReport,
    group: &[String],
    overlap: &[VaultOverlap],
) {
    let mut added = Report(vec![]);
    for entry in overlap {
        if entry.shared == 0 || group.contains(&entry.column) {
            continue;
        }
        let Some(strong) = entity_name(&entry.column) else {
            continue;
        };
        // Repeats inside development block the column already.
        let blocked = report.issues.iter().any(|issue| {
            issue.kind == Issue::RepeatedEntityWithoutGroup
                && issue.severity == Severity::Blocker
                && issue.columns == [entry.column.as_str()]
        });
        if blocked {
            continue;
        }
        // The thresholds of `is_entity`: a type code repeats too, but has few levels.
        let many =
            entry.distinct >= MIN_ENTITIES as u64 && (strong || entry.distinct * 100 >= entry.rows);
        let part = share(entry.shared, entry.distinct).get();
        if group.is_empty() && many {
            added.add(
                Issue::RepeatedEntityWithoutGroup, Severity::Blocker, &[&entry.column],
                entry.shared, Some(part),
                "Values of the column have rows before and after the Vault split, so the Vault would score entities that the model has seen. Pass it with --group, beside --time if the order matters, or drop it if it is not an entity",
            );
        } else {
            added.add(
                Issue::RepeatedEntityWithoutGroup, Severity::Warning, &[&entry.column],
                entry.shared, Some(part),
                "Values of the column have rows in development and in the Vault. Pass it with --group if its rows are related",
            );
        }
    }
    report.issues.extend(added.0);
    sort_issues(&mut report.issues);
}

fn sort_issues(issues: &mut [AuditIssue]) {
    issues.sort_by(|a, b| {
        b.severity
            .cmp(&a.severity)
            .then((a.kind as u8).cmp(&(b.kind as u8)))
            .then(a.columns.cmp(&b.columns))
    });
}

const PLANNED: [&str; 7] = [
    "due",
    "scheduled",
    "planned",
    "expected",
    "deadline",
    "expiry",
    "target",
];
const FORWARD: [&str; 7] = [
    "next",
    "future",
    "following",
    "subsequent",
    "upcoming",
    "lead",
    "post",
];

/// `AUC` of a numeric column for each class, folded so that the direction does not matter: both
/// halves of the data must agree on it.
fn numeric_power(column: &Column, codes: &[Option<u32>], class: u32, half: &[bool]) -> Option<f64> {
    let auc = |side: bool| {
        let rows: Vec<usize> = (0..codes.len())
            .filter(|r| half[*r] == side && codes[*r].is_some() && column.number(*r).is_some())
            .collect();
        let hits = rows.iter().filter(|r| codes[**r] == Some(class)).count();
        if hits < 5 || rows.len() - hits < 5 {
            return None;
        }
        let values: Vec<f64> = rows.iter().filter_map(|r| column.number(*r)).collect();
        auc_from_ranks(&ranks(&values), |i| codes[rows[i]] == Some(class))
    };
    let (a, b) = (auc(true)?, auc(false)?);
    Some(a.min(b).max((1.0 - a).min(1.0 - b)))
}

/// `AUC` of a categorical column: level rates from one half, scored on the other.
fn categorical_power(
    levels: &[Option<u32>],
    codes: &[Option<u32>],
    class: u32,
    half: &[bool],
) -> Option<f64> {
    let mut rates: HashMap<Option<u32>, (f64, f64)> = HashMap::new();
    let (mut hits, mut seen) = (0.0, 0.0);
    for row in (0..codes.len()).filter(|r| half[*r] && codes[*r].is_some()) {
        let hit = f64::from(u8::from(codes[row] == Some(class)));
        let entry = rates.entry(levels[row]).or_default();
        *entry = (entry.0 + hit, entry.1 + 1.0);
        hits += hit;
        seen += 1.0;
    }
    if seen == 0.0 {
        return None;
    }
    let rows: Vec<usize> = (0..codes.len())
        .filter(|r| !half[*r] && codes[*r].is_some())
        .collect();
    let positives = rows.iter().filter(|r| codes[**r] == Some(class)).count();
    if positives < 5 || rows.len() - positives < 5 {
        return None;
    }
    let scores: Vec<f64> = rows
        .iter()
        .map(|r| rates.get(&levels[*r]).map_or(hits / seen, |(h, n)| h / n))
        .collect();
    auc_from_ranks(&ranks(&scores), |i| codes[rows[i]] == Some(class))
}

fn stronger(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    }
}

fn pearson(x: &[f64], y: &[f64]) -> Option<f64> {
    let (mx, my) = (mean(x)?, mean(y)?);
    let cross = sum(x.iter().zip(y).map(|(a, b)| (a - mx) * (b - my)));
    let (sx, sy) = (
        sum(x.iter().map(|a| (a - mx) * (a - mx))),
        sum(y.iter().map(|b| (b - my) * (b - my))),
    );
    (sx > 0.0 && sy > 0.0 && x.len() > 2).then(|| cross / (sx * sy).sqrt())
}

/// The larger of the linear and the rank correlation, by magnitude.
fn correlation(column: &Column, target: &[Option<f64>]) -> Option<f64> {
    let (x, y): (Vec<f64>, Vec<f64>) = target
        .iter()
        .enumerate()
        .filter_map(|(r, t)| Some((column.number(r)?, (*t)?)))
        .unzip();
    if x.len() < 30 {
        return None;
    }
    let linear = pearson(&x, &y)?.abs();
    Some(linear.max(pearson(&ranks(&x), &ranks(&y))?.abs()))
}

fn entropy(counts: impl Iterator<Item = u64> + Clone) -> f64 {
    let total = counts.clone().sum::<u64>() as f64;
    sum(counts.filter(|n| *n > 0).map(|n| {
        let p = n as f64 / total;
        -p * p.log2()
    }))
}

/// `H(Y | X) / H(Y)`, with the average number of rows per level.
fn conditional_entropy(levels: &[Option<u32>], codes: &[Option<u32>]) -> Option<(f64, f64)> {
    let mut table: BTreeMap<u32, BTreeMap<u32, u64>> = BTreeMap::new();
    let mut totals: BTreeMap<u32, u64> = BTreeMap::new();
    for (level, code) in levels.iter().zip(codes) {
        if let (Some(level), Some(code)) = (level, code) {
            *table.entry(*level).or_default().entry(*code).or_default() += 1;
            *totals.entry(*code).or_default() += 1;
        }
    }
    let rows: u64 = totals.values().sum();
    let whole = entropy(totals.values().copied());
    if whole == 0.0 || table.is_empty() {
        return None;
    }
    let within = sum(table.values().map(|row| {
        let n: u64 = row.values().sum();
        n as f64 / rows as f64 * entropy(row.values().copied())
    }));
    Some((within / whole, rows as f64 / table.len() as f64))
}

/// A target encoding fitted on all rows gives itself away: each of its values equals the mean of
/// the target over the rows that carry it.
fn is_target_encoding(column: &Column, target: &[Option<f64>]) -> bool {
    let mut levels: BTreeMap<u64, (f64, Vec<f64>)> = BTreeMap::new();
    let mut rows = 0;
    for (row, y) in target.iter().enumerate() {
        if let (Some(x), Some(y)) = (column.number(row), y) {
            levels.entry(x.to_bits()).or_insert((x, vec![])).1.push(*y);
            rows += 1;
        }
    }
    // A level that holds only 0 or 1 proves nothing: a copy of the label looks the same.
    if levels.len() < 5 || rows < levels.len() * 2 {
        return false;
    }
    let explained: usize = levels
        .values()
        .filter(|(x, ys)| {
            mean(ys).is_some_and(|m| (m - x).abs() <= 1e-6 * (1.0 + x.abs())) && ys.len() > 1
        })
        .map(|(_, ys)| ys.len())
        .sum();
    explained * 100 >= rows * 95
}

/// Numeric columns that reproduce the target in an exact linear fit, by greedy selection.
fn tautology(columns: &[&Column], target: &[Option<f64>]) -> Option<(Vec<String>, f64)> {
    let rows: Vec<usize> = (0..target.len()).filter(|r| target[*r].is_some()).collect();
    if rows.len() < 50 {
        return None;
    }
    let center = |values: Vec<f64>| {
        let m = mean(&values).unwrap_or(0.0);
        values.into_iter().map(|v| v - m).collect::<Vec<f64>>()
    };
    let dot = |a: &[f64], b: &[f64]| sum(a.iter().zip(b).map(|(x, y)| x * y));
    let mut residual = center(rows.iter().filter_map(|r| target[*r]).collect());
    let total = dot(&residual, &residual);
    // Columns with nulls are left out: an identity holds on complete rows.
    let mut basis: Vec<(&str, Vec<f64>, f64)> = columns
        .iter()
        .take(64)
        .filter_map(|column| {
            let values: Option<Vec<f64>> = rows.iter().map(|r| column.number(*r)).collect();
            let values = center(values?);
            let norm = dot(&values, &values);
            (norm > 0.0).then_some((column.name.as_str(), values, norm))
        })
        .collect();
    let mut chosen = vec![];
    while total > 0.0 && chosen.len() < 8 {
        let (index, _) = basis
            .iter()
            .enumerate()
            // What is left of a column that the chosen ones already explain is rounding noise.
            .filter(|(_, (_, v, norm))| dot(v, v) > 1e-9 * norm)
            .map(|(i, (_, v, _))| (i, dot(v, &residual).powi(2) / dot(v, v)))
            .max_by(|a, b| a.1.total_cmp(&b.1))?;
        let (name, axis, _) = basis.swap_remove(index);
        let length = dot(&axis, &axis);
        let remove = |v: &mut Vec<f64>| {
            let scale = dot(v, &axis) / length;
            v.iter_mut().zip(&axis).for_each(|(v, a)| *v -= scale * a);
        };
        remove(&mut residual);
        basis.iter_mut().for_each(|(_, v, _)| remove(v));
        chosen.push(name.to_owned());
        let fit = 1.0 - dot(&residual, &residual) / total;
        if fit > TAUTOLOGY_R2 {
            chosen.sort();
            return Some((chosen, fit));
        }
    }
    None
}

/// Target values in time order within each group, as `(row, next row)`.
fn successors(times: &[Option<f64>], groups: Option<&[Option<u32>]>) -> Vec<(usize, usize)> {
    let mut rows: Vec<usize> = (0..times.len()).filter(|r| times[*r].is_some()).collect();
    let group = |r: usize| groups.and_then(|g| g[r]);
    rows.sort_by(|a, b| {
        group(*a)
            .cmp(&group(*b))
            .then(
                times[*a]
                    .unwrap_or(0.0)
                    .total_cmp(&times[*b].unwrap_or(0.0)),
            )
            .then(a.cmp(b))
    });
    rows.windows(2)
        .filter(|w| group(w[0]) == group(w[1]))
        .map(|w| (w[0], w[1]))
        .collect()
}

/// Class labels that are written out in the text of their own rows.
fn label_in_text(column: &Column, codes: &[Option<u32>], classes: &[String]) -> Option<f64> {
    if classes
        .iter()
        .any(|c| c.chars().filter(|c| c.is_alphabetic()).count() < 4)
    {
        return None;
    }
    let classes: Vec<String> = classes.iter().map(|c| c.to_lowercase()).collect();
    let (mut rows, mut only_own) = (0u64, 0u64);
    for (row, code) in codes.iter().enumerate() {
        let (Some(code), Some(text)) = (code, column.text(row)) else {
            continue;
        };
        let text = text.to_lowercase();
        rows += 1;
        only_own += u64::from(
            classes
                .iter()
                .enumerate()
                .all(|(i, c)| text.contains(c.as_str()) == (i as u32 == *code)),
        );
    }
    let hit = share(only_own, rows).get();
    (rows >= 30 && hit >= 0.95).then_some(hit)
}

/// `train` / `test` markers that the file brings along.
fn declared_split(column: &Column) -> Option<Vec<Option<u32>>> {
    if !["split", "partition", "subset", "fold", "set"]
        .contains(&column.name.to_lowercase().as_str())
        || !column.is_text()
    {
        return None;
    }
    let names: BTreeSet<String> = (0..column.len())
        .filter_map(|r| column.text(r).map(str::to_lowercase))
        .collect();
    let known = [
        "train",
        "training",
        "test",
        "testing",
        "val",
        "valid",
        "validation",
        "dev",
        "holdout",
        "calibration",
    ];
    (names.len() > 1 && names.iter().all(|n| known.contains(&n.as_str()))).then(|| column.codes().0)
}

/// Number of keys that carry more than one marker.
fn straddling(markers: &[Option<u32>], keys: &[Option<u32>]) -> u64 {
    let mut first: HashMap<u32, u32> = HashMap::new();
    let mut crossing = BTreeSet::new();
    for (marker, key) in markers.iter().zip(keys) {
        if let (Some(marker), Some(key)) = (marker, key)
            && first.entry(*key).or_insert(*marker) != marker
        {
            crossing.insert(*key);
        }
    }
    crossing.len() as u64
}

pub(crate) fn run(
    frame: Frame,
    settings: &SpecializeConfig,
    scope: Scope,
) -> Result<Audited, SwarmError> {
    schema::check(
        "specialize config",
        settings.schema_version,
        schema::SPECIALIZE_CONFIG,
    )
    .map_err(|e| config(e.to_string()))?;
    let target = frame.column(&settings.target)?;
    if settings.group.contains(&settings.target) || settings.time.as_ref() == Some(&settings.target)
    {
        return Err(config("the target cannot be the group or the time column"));
    }
    if frame.rows < MIN_ROWS {
        return Err(insufficient(
            "labelled rows",
            MIN_ROWS as u64,
            frame.rows as u64,
        ));
    }
    let mut report = Report(vec![]);
    let time_values = match &settings.time {
        Some(name) => Some(times(frame.column(name)?)),
        None => None,
    };
    let task = match settings.task {
        Some(task) => task,
        None => infer_task(target, time_values.as_deref())?,
    };
    let labels = read_labels(target, task)?;
    let groups = match settings.group.as_slice() {
        [] => None,
        names => Some(group_codes(&frame, names)?),
    };

    // Rows without a label, an entity or a time cannot be placed or scored.
    let usable: Vec<bool> = (0..frame.rows)
        .map(|r| {
            labels.truth[r].is_some()
                && groups.as_ref().is_none_or(|g| g[r].is_some())
                && time_values.as_ref().is_none_or(|t| t[r].is_some())
        })
        .collect();
    let good = usable.iter().filter(|u| **u).count();
    let non_finite: u64 = frame.columns.iter().map(|c| c.non_finite).sum();
    let bad = (frame.rows - good) as u64;
    if bad > 0 || non_finite > 0 {
        let severity = if bad * 2 > frame.rows as u64 {
            Severity::Blocker
        } else {
            Severity::Warning
        };
        let columns: Vec<&str> = frame
            .columns
            .iter()
            .filter(|c| c.non_finite > 0)
            .map(|c| c.name.as_str())
            .collect();
        report.add(
            Issue::MalformedRows, severity, &columns, bad.max(non_finite),
            Some(share(bad, frame.rows as u64).get()),
            "Rows without a label, group or time are left out. NaN and infinities are read as missing",
        );
    }
    if good < MIN_ROWS {
        return Err(insufficient(
            "rows with a label, group and time",
            MIN_ROWS as u64,
            good as u64,
        ));
    }

    // Roles.
    let reserved = |name: &str| {
        name == settings.target
            || settings.group.iter().any(|g| g == name)
            || settings.time.as_deref() == Some(name)
    };
    let candidates: Vec<&Column> = frame
        .columns
        .iter()
        .filter(|c| !reserved(&c.name))
        .collect();
    if candidates.is_empty() {
        return Err(config("the data has no feature column"));
    }
    let coded: Vec<(Vec<Option<u32>>, usize)> = candidates.iter().map(|c| c.codes()).collect();
    let text_columns: Vec<String> = candidates
        .iter()
        .filter(|c| is_free_text(c))
        .map(|c| c.name.clone())
        .collect();
    let markers: Vec<(&str, Vec<Option<u32>>)> = candidates
        .iter()
        .filter_map(|c| Some((c.name.as_str(), declared_split(c)?)))
        .collect();

    // Constant and ID-like columns.
    let mut dropped: BTreeSet<&str> = markers.iter().map(|(name, _)| *name).collect();
    for (column, (_, distinct)) in candidates.iter().zip(&coded) {
        let present = (0..frame.rows).filter(|r| !column.is_null(*r)).count();
        if *distinct <= 1 {
            dropped.insert(&column.name);
            report.add(
                Issue::IdLikeFeature,
                Severity::Info,
                &[&column.name],
                frame.rows as u64,
                None,
                "The column is constant and carries no information. It is not used as a feature",
            );
        } else if matches!(column.kind, Kind::Integer | Kind::Text)
            && !is_free_text(column)
            && *distinct * 100 > present * 95
            && present * 2 > frame.rows
        {
            dropped.insert(&column.name);
            report.add(
                Issue::IdLikeFeature, Severity::Warning, &[&column.name], present as u64,
                Some(share(*distinct as u64, present as u64).get()),
                "Almost every value is unique, so the column identifies rows. It is not used as a feature",
            );
        }
    }

    // Duplicates. A cluster is assigned as a whole (SP-04).
    let mut clusters = Clusters::new(frame.rows);
    let mut first: HashMap<Vec<u8>, usize> = HashMap::new();
    let (mut copies, mut conflicts) = (0u64, BTreeSet::new());
    let mut row_codes = vec![None; frame.rows];
    for row in (0..frame.rows).filter(|r| usable[*r]) {
        let mut key = vec![];
        for column in candidates
            .iter()
            .filter(|c| !dropped.contains(c.name.as_str()))
        {
            column.key(row, &mut key);
        }
        let root = *first.entry(key).or_insert(row);
        row_codes[row] = Some(root as u32);
        if root != row {
            copies += 1;
            clusters.join(root, row);
            if labels.truth[root] != labels.truth[row] {
                conflicts.insert(root);
            }
        }
    }
    if copies > 0 {
        report.add(
            Issue::ExactDuplicates, Severity::Warning, &[], copies,
            Some(share(copies, good as u64).get()),
            "Rows with equal features stay in one partition, so a copy never sits in both training and evaluation data",
        );
    }
    // With only a few categories, equal features with different labels are plain noise.
    let wide = first.len() * 2 > good;
    if !conflicts.is_empty() && wide {
        let rows = row_codes
            .iter()
            .filter(|c| c.is_some_and(|c| conflicts.contains(&(c as usize))))
            .count() as u64;
        report.add(
            Issue::ConflictingLabels,
            Severity::Warning,
            &[],
            rows,
            Some(share(rows, good as u64).get()),
            "Equal features carry different labels. Correct the labels, or accept a lower ceiling",
        );
    }
    if !text_columns.is_empty() {
        let mut pairs = vec![];
        for name in &text_columns {
            let column = frame.column(name)?;
            let texts = (0..frame.rows)
                .filter(|r| usable[*r])
                .filter_map(|r| Some((r, column.text(r)?)));
            pairs.extend(minhash::near_duplicates(texts, 0.9));
        }
        let mut near = 0;
        for (a, b) in pairs {
            near += u64::from(clusters.find(a) != clusters.find(b));
            clusters.join(a, b);
        }
        let names: Vec<&str> = text_columns.iter().map(String::as_str).collect();
        // Reported even when clean: `plan` learns from it which columns hold text (FR-065).
        let severity = if near > 0 {
            Severity::Warning
        } else {
            Severity::Info
        };
        report.add(
            Issue::NearDuplicates, severity, &names, near, Some(share(near, good as u64).get()),
            "Text columns were compared by MinHash at a Jaccard index of 0.9. Near-duplicates stay in one partition",
        );
    }

    // Entities.
    if let Some(groups) = &groups {
        let rows = repeated(groups, &usable);
        if rows > 0 {
            let names: Vec<&str> = settings.group.iter().map(String::as_str).collect();
            report.add(
                Issue::GroupOverlap, Severity::Warning, &names, rows,
                Some(share(rows, good as u64).get()),
                "Entities have several rows, so a random row split would leak. The split keeps each entity in one partition",
            );
        }
    }
    let mut undeclared = vec![];
    for (column, (codes, distinct)) in candidates.iter().zip(&coded) {
        if is_entity(column, *distinct, frame.rows) {
            undeclared.push((column.name.as_str(), codes));
        }
    }
    if groups.is_none() {
        for (name, codes) in &undeclared {
            let rows = repeated(codes, &usable);
            report.add(
                Issue::RepeatedEntityWithoutGroup, Severity::Blocker, &[name], rows,
                Some(share(rows, good as u64).get()),
                "The column looks like an entity with several rows. Pass it with --group, or drop it if it is not one",
            );
        }
    }
    for (name, marks) in &markers {
        let mut crossing = straddling(marks, &row_codes);
        if let Some(groups) = &groups {
            crossing = crossing.max(straddling(marks, groups));
        }
        for (_, codes) in &undeclared {
            crossing = crossing.max(straddling(marks, codes));
        }
        if crossing > 0 {
            report.add(
                Issue::GroupOverlap, Severity::Warning, &[name], crossing, None,
                "The split that came with the file shares entities or duplicate rows between its parts. It is ignored",
            );
        }
    }

    // Leakage. The two halves follow the clusters, so a copy never confirms itself.
    let half: Vec<bool> = (0..frame.rows)
        .map(|r| {
            let unit = groups
                .as_ref()
                .and_then(|g| g[r])
                .map_or(clusters.find(r) as u64, u64::from);
            (unit.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 63) == 1
        })
        .collect();
    let codes: Option<Vec<Option<u32>>> = labels.codes.as_ref().map(|c| {
        c.iter()
            .zip(&usable)
            .map(|(c, u)| c.filter(|_| *u))
            .collect()
    });
    let numbers: Option<Vec<Option<f64>>> = labels.numbers.as_ref().map(|n| {
        n.iter()
            .zip(&usable)
            .map(|(n, u)| n.filter(|_| *u))
            .collect()
    });
    let steps = time_values
        .as_ref()
        .map(|t| successors(t, groups.as_deref()));
    // How well the previous value alone predicts the target. A lagged feature of a smooth series
    // is legitimate and must beat this clearly before it counts as a leak.
    let persistence = match (&numbers, &steps) {
        (Some(numbers), Some(steps)) => {
            let (x, y): (Vec<f64>, Vec<f64>) = steps
                .iter()
                .filter_map(|(a, b)| Some((numbers[*a]?, numbers[*b]?)))
                .unzip();
            pearson(&x, &y).unwrap_or(0.0).abs()
        }
        _ => 0.0,
    };
    let class_count = labels.classes.len() as u32;
    let targets: Vec<Vec<Option<f64>>> = match (&codes, &numbers) {
        (Some(codes), _) => (0..class_count)
            .map(|class| {
                codes
                    .iter()
                    .map(|c| c.map(|c| f64::from(u8::from(c == class))))
                    .collect()
            })
            .collect(),
        (None, Some(numbers)) => vec![numbers.clone()],
        _ => vec![],
    };
    let single =
        "The column alone predicts the target. Drop it if it is known only after the outcome";
    for (column, (levels, distinct)) in candidates.iter().zip(&coded) {
        let name = column.name.as_str();
        if markers.iter().any(|(marker, _)| *marker == name) || *distinct <= 1 {
            continue;
        }
        let known = (0..frame.rows)
            .filter(|r| usable[*r] && !column.is_null(*r))
            .count() as u64;
        let id_like = dropped.contains(name);
        // Availability time.
        if let Some(prediction_time) = &time_values {
            let dates = (column.kind == Kind::Time || column.is_text() && !is_free_text(column))
                .then(|| times(column));
            if let Some(dates) = dates {
                let (mut seen, mut later) = (0u64, 0u64);
                for (date, now) in dates.iter().zip(prediction_time) {
                    if let (Some(date), Some(now)) = (date, now) {
                        seen += 1;
                        later += u64::from(date > now);
                    }
                }
                if seen * 2 > known && later * 100 > seen {
                    let words = words_of(name);
                    let planned = words.iter().any(|w| PLANNED.contains(&w.as_str()));
                    let base = ["_available_at", "_updated_at", "_recorded_at"]
                        .iter()
                        .find_map(|suffix| name.strip_suffix(suffix))
                        .filter(|base| frame.column(base).is_ok());
                    let mut columns = vec![name];
                    columns.extend(base);
                    report.add(
                        Issue::PostOutcomeFeature,
                        if planned { Severity::Warning } else { Severity::Blocker },
                        &columns, later, Some(share(later, seen).get()),
                        "The value is dated after the prediction time, so it would not be known yet. Drop the column",
                    );
                }
            }
        }
        // Missingness.
        if let Some(codes) = &codes
            && known < good as u64
        {
            let missing: Vec<Option<u32>> = (0..frame.rows)
                .map(|r| Some(u32::from(column.is_null(r))))
                .collect();
            let power = (0..class_count)
                .filter_map(|class| categorical_power(&missing, codes, class, &half))
                .fold(0.0, f64::max);
            if power >= MISSINGNESS {
                report.add(
                    Issue::MissingnessLeak,
                    Severity::Blocker,
                    &[name],
                    good as u64 - known,
                    Some(power),
                    "Whether the value is missing already gives the label away. Drop the column",
                );
            }
        }
        // Power of one feature.
        let mut power: Option<f64> = None;
        if let Some(codes) = &codes {
            for class in 0..class_count {
                let found = if column.is_text() {
                    (*distinct * 5 <= known as usize && !is_free_text(column))
                        .then(|| categorical_power(levels, codes, class, &half))
                        .flatten()
                } else {
                    numeric_power(column, codes, class, &half)
                };
                power = stronger(power, found);
            }
            if is_free_text(column) {
                power = stronger(power, label_in_text(column, codes, &labels.classes));
            }
        } else if let Some(numbers) = &numbers {
            power = correlation(column, numbers)
                .filter(|rho| 1.0 - rho < 0.5 * (1.0 - persistence) || persistence == 0.0);
        }
        let limit = if id_like { MISSINGNESS } else { POWER };
        if let Some(power) = power.filter(|p| *p >= limit) {
            if id_like {
                report.add(
                    Issue::IdLikeFeature, Severity::Blocker, &[name], known, Some(power),
                    "The identifier predicts the target: rows were numbered or sorted by outcome. Drop the column",
                );
            } else {
                report.add(
                    Issue::SingleFeatureLeak,
                    Severity::Blocker,
                    &[name],
                    known,
                    Some(power),
                    single,
                );
            }
        }
        // Determinism, and label codes under another name.
        if let Some(codes) = &codes
            && !id_like
            && let Some((ratio, per_level)) = conditional_entropy(levels, codes)
            && per_level >= 20.0
            && ratio < 0.02
        {
            report.add(
                Issue::DeterministicFeature, Severity::Blocker, &[name], known, Some(ratio),
                "The column determines the label: it is a code for it or is derived from it. Drop the column",
            );
        }
        // Encodings that were fitted on the labels of all rows.
        if column.kind == Kind::Float && targets.iter().any(|t| is_target_encoding(column, t)) {
            report.add(
                Issue::TautologicalFeature, Severity::Blocker, &[name], known, None,
                "Each value equals the mean of the target over its rows: a target encoding fitted on all labels. Drop the column; encodings are refitted inside each fold",
            );
        }
        // Windows that reach into the future.
        if let (Some(steps), Some(numbers)) = (&steps, &numbers)
            && !column.is_text()
        {
            let (mut seen, mut equal, mut moved) = (0u64, 0u64, 0u64);
            for (now, next) in steps {
                if let (Some(x), Some(y), Some(current)) =
                    (column.number(*now), numbers[*next], numbers[*now])
                {
                    seen += 1;
                    let same = |a: f64, b: f64| (a - b).abs() <= 1e-9 * (1.0 + b.abs());
                    equal += u64::from(same(x, y));
                    moved += u64::from(!same(current, y));
                }
            }
            if seen >= 30 && equal * 100 >= seen * 95 && moved * 10 > seen {
                report.add(
                    Issue::WindowOverlap, Severity::Blocker, &[name], equal,
                    Some(share(equal, seen).get()),
                    "The column holds the target of the next period. Drop it, or shift it back in time",
                );
            }
        }
        if words_of(name).iter().any(|w| FORWARD.contains(&w.as_str())) {
            report.add(
                Issue::WindowOverlap, Severity::Warning, &[name], known, None,
                "The name suggests a window after the prediction time. Check that it ends before the outcome",
            );
        }
    }
    if let Some(numbers) = numbers.as_ref().filter(|_| persistence < 0.99) {
        let numeric: Vec<&Column> = candidates
            .iter()
            .filter(|c| !c.is_text() && !dropped.contains(c.name.as_str()))
            .copied()
            .collect();
        if let Some((columns, fit)) = tautology(&numeric, numbers) {
            let columns: Vec<&str> = columns.iter().map(String::as_str).collect();
            report.add(
                Issue::TautologicalFeature,
                Severity::Blocker,
                &columns,
                good as u64,
                Some(fit),
                "These columns add up to the target exactly. Drop at least one component",
            );
        }
    }

    // Balance.
    let mut minority = None;
    if let Some(codes) = &codes {
        let mut counts = vec![0u64; class_count as usize];
        for code in codes.iter().flatten() {
            counts[*code as usize] += 1;
        }
        let smallest = counts.iter().copied().min().unwrap_or(0);
        let fraction = share(smallest, good as u64);
        minority = Some(fraction);
        if fraction.get() < 0.20 {
            report.add(
                Issue::ClassImbalance, Severity::Warning, &[&settings.target], smallest,
                Some(fraction.get()),
                "Accuracy would reward guessing the majority. The primary metric is PR-AUC or macro-F1",
            );
        }
        // The smallest part gets 12% of the file, or 20% of the development rows.
        let smallest_part = if scope == Scope::WholeFile {
            0.12
        } else {
            0.20
        };
        let sparse = counts
            .iter()
            .filter(|n| **n as f64 * smallest_part < 10.0)
            .sum::<u64>();
        if sparse > 0 {
            report.add(
                Issue::SparseClass, Severity::Warning, &[&settings.target], sparse, None,
                "A class has fewer than 10 rows in some partition, so its score is uncertain. Add rows or merge classes",
            );
        }
    }

    let dataset_hash = frame.hash();
    // Entities win over time: FR-063 allows no shared entity at all. A forecast with groups is
    // the exception inside development: its groups are series, and each series needs its own
    // history before Validation, or the seasonal baseline is a constant (`11b`, P2-M7). The Vault
    // is still split by entity by the data plane.
    let series = task == TaskKind::Forecasting && groups.is_some() && time_values.is_some();
    let by_time = (groups.is_none() || series) && time_values.is_some();
    let split = split(SplitInput {
        seed: settings.seed,
        scope,
        dataset: dataset_hash,
        usable: &usable,
        clusters,
        groups: groups.as_deref(),
        times: time_values.as_deref().filter(|_| by_time),
        classes: codes.as_deref(),
        series,
    })?;
    if split.straddling > 0 {
        let kind = if copies > 0 {
            Issue::ExactDuplicates
        } else {
            Issue::NearDuplicates
        };
        report.add(
            kind, Severity::Warning, &[], split.straddling,
            Some(share(split.straddling, good as u64).get()),
            "Copies of these rows lie on both sides of a boundary of the split in time. They are left out, because either side would hold rows from the period of the other",
        );
    }
    // Another entity column may still cross the parts.
    if groups.is_some() {
        for (name, codes) in &undeclared {
            let crossing = shared(&split.parts, codes);
            if crossing > 0 {
                report.add(
                    Issue::RepeatedEntityWithoutGroup, Severity::Warning, &[name], crossing, None,
                    "A second entity still appears in several partitions. Add it to --group if its rows are related",
                );
            }
        }
    }
    let Report(mut issues) = report;
    sort_issues(&mut issues);
    let features = candidates
        .iter()
        .map(|c| c.name.clone())
        .filter(|name| !dropped.contains(name.as_str()))
        .collect();
    let report = DatasetAuditReport {
        schema_version: schema::DATASET_AUDIT,
        dataset_hash,
        rows: frame.rows as u64,
        task,
        issues,
        split_hash: split.hash,
        split: split.sizes,
        minority_fraction: minority,
        primary_metric: metric::choose(task, minority.map(|m| m.get())),
    };
    Ok(Audited {
        report,
        split,
        truth: labels
            .truth
            .into_iter()
            .zip(&usable)
            .map(|(t, u)| t.filter(|_| *u))
            .collect(),
        classes: labels.classes,
        text_columns,
        features,
        groups,
        times: time_values,
        frame,
    })
}

#[cfg(test)]
#[path = "audit_tests.rs"]
pub(crate) mod tests;
