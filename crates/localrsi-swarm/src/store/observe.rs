//! What a viewer reads about once per second (P2-H7). Each query returns only the columns that are
//! shown, and at most as many rows as asked for, however long the run is.

use futures_util::TryStreamExt;
use localrsi_types::{
    error::StoreError,
    id::{HypothesisId, RunId},
    num::FiniteF64,
    store::{FalsifierMark, FindingRow},
    swarm::HypothesisStatus,
    verify::FalsifierKind,
};
use sqlx::sqlite::SqliteRow;

use super::{
    access::{db, get, int, key, unsigned, untag},
    sqlite::{Databases, backend},
};

/// `FindingRow::STATUSES`. The queries say `status <> 'implicit'` too, although it follows from these:
/// SQLite reads the index `hypotheses_by_status` only for a query that has the condition of it.
macro_rules! statuses {
    () => {
        "('certified', 'finalist', 'vault_rejected', 'survived', 'candidate', 'refuted')"
    };
}

/// `$from` is where the rows are looked for, with what it needs in `$with`. The best rows are found
/// without their JSON, which is parsed only for rows that are returned.
///
/// `checks` has one `falsifier=mark` per result of the first report, the one the run report shows
/// too, and one per later rejection: a Skeptic's check can only refute (CP-74).
macro_rules! findings {
    ($with:expr, $from:literal) => {
        concat!(
            "WITH ",
            $with,
            "best AS ( \
                 SELECT hypothesis_id AS id, p_log10, CASE status \
                     WHEN 'certified' THEN 0 WHEN 'finalist' THEN 1 WHEN 'vault_rejected' THEN 2 \
                     WHEN 'survived' THEN 3 WHEN 'candidate' THEN 4 ELSE 5 END AS place \
                 FROM ",
            $from,
            " WHERE run_id = ?1 AND status IN ",
            statuses!(),
            " AND status <> 'implicit' \
             ORDER BY place, p_log10 IS NULL, p_log10, hypothesis_id LIMIT ?2) \
             SELECT h.hypothesis_id, h.island, h.status, h.effect, \
                 h.claim_json -> '$.test' AS test, \
                 json_quote(substr(h.claim_json ->> '$.statement', 1, 480)) AS statement, \
                 h.candidate_json ->> '$.finding' AS finding, \
                 h.candidate_json -> '$.discovery.p' AS p, \
                 COALESCE(h.candidate_json ->> '$.discovery.n', 0) AS n, \
                 (SELECT group_concat((e.value ->> '$.falsifier') || '=' || CASE \
                      WHEN (e.value ->> '$.verdict') = 'pass' AND NOT (e.value ->> '$.applicable') \
                      THEN 'not_applicable' ELSE (e.value ->> '$.verdict') END) \
                  FROM verification_receipts AS r, json_each(r.body_json, '$.results') AS e \
                  WHERE r.subject = h.hypothesis_id AND r.kind = 'falsification' \
                    AND ((e.value ->> '$.verdict') = 'reject' OR r.receipt_hash = ( \
                        SELECT receipt_hash FROM verification_receipts \
                        WHERE subject = h.hypothesis_id AND kind = 'falsification' \
                        ORDER BY created_ms, receipt_hash LIMIT 1))) AS checks \
             FROM best JOIN hypotheses AS h ON h.hypothesis_id = best.id \
             ORDER BY best.place, best.p_log10 IS NULL, best.p_log10, best.id"
        )
    };
}

/// Every change of a finding has an event with its ID, except the freeze, which has one for all
/// finalists.
macro_rules! named {
    () => {
        "SELECT unhex(body_json ->> '$.hypothesis_id') FROM run_events \
         WHERE run_id = ?1 AND seq > ?3 AND event IN ('hypothesis_status_changed', 'certified')"
    };
}

/// From the index `hypotheses_by_status`.
const BEST: &str = findings!("", "hypotheses");
/// `CROSS JOIN` keeps the order: the few changed IDs first, and each row by its primary key. So the
/// cost is that of the changes and not that of the run (`11f`, P2-H7).
const CHANGED: &str = findings!(
    concat!("changed (changed_id) AS (", named!(), " GROUP BY 1), "),
    "changed CROSS JOIN hypotheses ON hypothesis_id = changed_id"
);
/// The same after a freeze. There are at most 64 finalists, and the index has them together.
const CHANGED_AND_FROZEN: &str = findings!(
    concat!(
        "changed (changed_id) AS (",
        named!(),
        " UNION SELECT hypothesis_id FROM hypotheses \
           WHERE run_id = ?1 AND status IN ('certified', 'finalist', 'vault_rejected') \
             AND status <> 'implicit'), "
    ),
    "changed CROSS JOIN hypotheses ON hypothesis_id = changed_id"
);
const FROZEN: &str = "SELECT EXISTS (SELECT 1 FROM run_events \
     WHERE run_id = ?1 AND seq > ?2 AND event = 'finalists_frozen')";

/// `RunStore::findings`. Rows are converted one by one, so their JSON is never held together.
pub(crate) async fn findings(
    store: &Databases,
    run: RunId,
    changed_after: Option<u64>,
    limit: u32,
) -> Result<Vec<FindingRow>, StoreError> {
    let query = match changed_after {
        None => sqlx::query(BEST)
            .bind(run.0.as_slice())
            .bind(i64::from(limit)),
        Some(seq) => {
            let seq = int(seq)?;
            // A freeze after this read has a later number, so the next call sees it.
            let frozen: bool = sqlx::query_scalar(FROZEN)
                .bind(run.0.as_slice())
                .bind(seq)
                .fetch_one(&store.readers)
                .await
                .map_err(db)?;
            sqlx::query(if frozen { CHANGED_AND_FROZEN } else { CHANGED })
                .bind(run.0.as_slice())
                .bind(i64::from(limit))
                .bind(seq)
        }
    };
    let mut rows = query.fetch(&store.readers);
    let mut found = Vec::new();
    while let Some(row) = rows.try_next().await.map_err(db)? {
        found.push(finding(&row)?);
    }
    Ok(found)
}

fn finding(row: &SqliteRow) -> Result<FindingRow, StoreError> {
    let p: Option<&str> = get(row, "p")?;
    let effect: Option<f64> = get(row, "effect")?;
    Ok(FindingRow {
        hypothesis_id: HypothesisId(key(row, "hypothesis_id")?),
        finding: get(row, "finding")?,
        island: get::<Option<i64>>(row, "island")?.unwrap_or(0) as u32,
        status: untag(get(row, "status")?)?,
        statement: serde_json::from_str(get(row, "statement")?)?,
        test: serde_json::from_str(get(row, "test")?)?,
        p: p.map(serde_json::from_str).transpose()?.flatten(),
        effect: effect.map(FiniteF64::new).transpose().map_err(backend)?,
        n: unsigned(row, "n")?,
        checks: checks(get(row, "checks")?)?,
    })
}

fn checks(text: Option<&str>) -> Result<[Option<FalsifierMark>; 5], StoreError> {
    let mut marks = [None; 5];
    for line in text
        .unwrap_or_default()
        .split(',')
        .filter(|l| !l.is_empty())
    {
        let (name, mark) = line
            .split_once('=')
            .ok_or_else(|| backend("a falsifier result without a verdict"))?;
        let kind: FalsifierKind = untag(name.to_owned())?;
        let mark: FalsifierMark = untag(mark.to_owned())?;
        for (slot, _) in marks
            .iter_mut()
            .zip(FalsifierKind::ALL)
            .filter(|(_, other)| *other == kind)
        {
            if *slot != Some(FalsifierMark::Reject) {
                *slot = Some(mark);
            }
        }
    }
    Ok(marks)
}

/// `RunStore::finding_counts`. Answered by the index alone.
pub(crate) async fn finding_counts(
    store: &Databases,
    run: RunId,
) -> Result<Vec<(HypothesisStatus, u64)>, StoreError> {
    let sql = concat!(
        "SELECT status, COUNT(*) AS findings FROM hypotheses WHERE run_id = ?1 AND status IN ",
        statuses!(),
        " AND status <> 'implicit' GROUP BY status"
    );
    let rows = sqlx::query(sql)
        .bind(run.0.as_slice())
        .fetch_all(&store.readers)
        .await
        .map_err(db)?;
    rows.iter()
        .map(|row| Ok((untag(get(row, "status")?)?, unsigned(row, "findings")?)))
        .collect()
}

/// `RunStore::closed_epoch`.
pub(crate) async fn closed_epoch(store: &Databases, run: RunId) -> Result<u32, StoreError> {
    let sql = "SELECT COALESCE(MAX(epoch), 0) FROM epochs WHERE run_id = ?1";
    let epoch: i64 = sqlx::query_scalar(sql)
        .bind(run.0.as_slice())
        .fetch_one(&store.readers)
        .await
        .map_err(db)?;
    u32::try_from(epoch).map_err(backend)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use localrsi_types::{
        num::PValue,
        store::RunStore,
        swarm::method_tag,
        verify::{CheckId, FalsificationReport, FalsifierResult, StatTest, Verdict},
    };
    use sqlx::AssertSqlSafe;
    use tempfile::TempDir;

    use super::*;

    const RUN: RunId = RunId([1; 16]);
    const STATUSES: [&str; 6] = [
        "certified",
        "finalist",
        "vault_rejected",
        "survived",
        "candidate",
        "refuted",
    ];

    async fn sql(db: &Databases, text: &str) {
        let query = sqlx::raw_sql(AssertSqlSafe(text));
        query.execute(&db.state).await.unwrap();
    }

    fn id(n: u64) -> HypothesisId {
        HypothesisId::derive(&[&n.to_le_bytes()])
    }

    fn p(n: u64) -> PValue {
        PValue::from_log10(-1.0 - (n % 997) as f64 / 7.0).unwrap()
    }

    /// `count` findings, one status after the other, and rows that are no findings.
    async fn seeded(count: u64) -> (TempDir, Databases) {
        let dir = tempfile::tempdir().unwrap();
        let db = Databases::open(dir.path(), RUN)
            .await
            .unwrap()
            .without_sync();
        sql(
            &db,
            "INSERT INTO runs (run_id, command, config_json, config_hash, code_version, phase, status, \
                               created_ms, updated_ms) \
             VALUES (x'01010101010101010101010101010101', 'discover', '{}', zeroblob(32), 't', 'scout', \
                     'running', 0, 0); \
             INSERT INTO agents (agent_id, run_id, role, island, phase) \
             VALUES (x'02020202020202020202020202020202', x'01010101010101010101010101010101', 'scout', 0, 'ready')",
        )
        .await;
        let mut tx = db.state.begin().await.unwrap();
        for n in 0..count + 20 {
            let (status, claim) = match n {
                n if n < count => (STATUSES[n as usize % 6], true),
                n if n % 2 == 0 => ("implicit", false),
                _ => ("unsupported", true),
            };
            let padding = "select 1 -- ".repeat(200);
            let body = serde_json::json!({
                "statement": format!("finding, number {n}: \"ä\""),
                "measurement": {"sql": padding},
                "test": {"method": "permutation", "resamples": 9999, "seed": 7},
            });
            let result = serde_json::json!({"discovery": {"p": p(n), "n": n + 10}});
            sqlx::query(
                "INSERT INTO hypotheses (hypothesis_id, run_id, ordinal, claim_hash, claim_json, claim_version, \
                                         status, island, author, p_log10, effect, candidate_json) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, x'02020202020202020202020202020202', ?9, 0.5, ?10)",
            )
            .bind(id(n).0.to_vec())
            .bind(RUN.0.to_vec())
            .bind(n as i64 + 1)
            .bind(claim.then(|| vec![3u8; 32]))
            .bind(claim.then(|| body.to_string()))
            .bind(claim.then_some(1i64))
            .bind(status)
            .bind((n % 8) as i64)
            .bind(p(n).log10_p())
            .bind(result.to_string())
            .execute(&mut *tx)
            .await
            .unwrap();
        }
        tx.commit().await.unwrap();
        (dir, db)
    }

    async fn event(db: &Databases, seq: u64, name: &str, body: &str) {
        let text = format!(
            "INSERT INTO run_events (run_id, seq, at_ms, event, body_json) \
             VALUES (x'01010101010101010101010101010101', {seq}, 0, '{name}', '{body}'); \
             UPDATE runs SET last_seq = {seq}"
        );
        sql(db, &text).await;
    }

    async fn changed(db: &Databases, seq: u64, n: u64) {
        let body = format!(r#"{{"event":"x","hypothesis_id":"{}"}}"#, id(n));
        event(db, seq, "hypothesis_status_changed", &body).await;
    }

    async fn report(db: &Databases, n: u64, at: i64, results: [(bool, Verdict); 5]) {
        let report = FalsificationReport {
            schema_version: 1,
            hypothesis_id: id(n),
            claim_hash: localrsi_types::id::ContentHash([3; 32]),
            results: FalsifierKind::ALL
                .into_iter()
                .zip(results)
                .map(|(falsifier, (applicable, verdict))| FalsifierResult {
                    falsifier,
                    applicable,
                    verdict,
                    metrics: BTreeMap::new(),
                    explanation: localrsi_types::redact::Redacted::literal("because, of = this"),
                    query_receipts: vec![],
                })
                .collect(),
            survived: true,
        };
        sqlx::query(
            "INSERT INTO verification_receipts (receipt_hash, run_id, kind, subject, schema_version, body_json, created_ms) \
             VALUES (randomblob(32), ?1, 'falsification', ?2, 1, ?3, ?4)",
        )
        .bind(RUN.0.to_vec())
        .bind(id(n).0.to_vec())
        .bind(serde_json::to_string(&report).unwrap())
        .bind(at)
        .execute(&db.state)
        .await
        .unwrap();
    }

    #[test]
    fn the_sql_names_the_statuses_of_the_contract() {
        let names: Vec<String> = FindingRow::STATUSES
            .iter()
            .map(|status| crate::store::access::tag(status).unwrap())
            .collect();
        assert_eq!(names, STATUSES);
        assert_eq!(statuses!(), format!("('{}')", names.join("', '")));
        for (place, name) in names.iter().enumerate().take(5) {
            assert!(BEST.contains(&format!("WHEN '{name}' THEN {place}")));
        }
    }

    #[tokio::test]
    async fn p2_h7_a_long_run_loads_only_the_best_rows_and_counts_all() {
        let (_dir, db) = seeded(5_000).await;
        let started = std::time::Instant::now();
        let rows = db.findings(RUN, None, 2_000).await.unwrap();
        println!("2,000 of 5,000 findings: {:?}", started.elapsed());
        assert_eq!(rows.len(), 2_000);
        let mut all: Vec<(usize, u64)> = (0..5_000).map(|n| (n as usize % 6, n)).collect();
        all.sort_by(|a, b| {
            let key = |n| p(n).log10_p();
            a.0.cmp(&b.0)
                .then(key(a.1).total_cmp(&key(b.1)))
                .then(id(a.1).cmp(&id(b.1)))
        });
        let expected: Vec<HypothesisId> = all.iter().take(2_000).map(|(_, n)| id(*n)).collect();
        assert_eq!(
            rows.iter().map(|r| r.hypothesis_id).collect::<Vec<_>>(),
            expected
        );
        let n = all[0].1;
        assert_eq!(
            rows[0],
            FindingRow {
                hypothesis_id: id(n),
                finding: None,
                island: (n % 8) as u32,
                status: HypothesisStatus::Certified,
                statement: serde_json::from_value(format!("finding, number {n}: \"ä\"").into())
                    .unwrap(),
                test: StatTest::Permutation {
                    resamples: 9_999,
                    seed: 7
                },
                p: Some(p(n)),
                effect: Some(FiniteF64::new(0.5).unwrap()),
                n: n + 10,
                checks: [None; 5],
            }
        );
        assert_eq!(method_tag(&rows[0].test), "permutation");

        let mut counts = db.finding_counts(RUN).await.unwrap();
        counts.sort_by_key(|(status, _)| *status as u8);
        let mut wanted: Vec<_> = FindingRow::STATUSES
            .into_iter()
            .enumerate()
            .map(|(place, status)| (status, 5_000 / 6 + u64::from(place < 5_000 % 6)))
            .collect();
        wanted.sort_by_key(|(status, _)| *status as u8);
        assert_eq!(counts, wanted);
        assert_eq!(counts.iter().map(|(_, n)| n).sum::<u64>(), 5_000);
    }

    #[tokio::test]
    async fn p2_h7_only_what_changed_since_a_sequence_number_is_read_again() {
        let (_dir, db) = seeded(60).await;
        let read = async |after| {
            let rows = db.findings(RUN, Some(after), 100).await.unwrap();
            let mut ids: Vec<_> = rows.iter().map(|row| row.hypothesis_id).collect();
            ids.sort();
            ids
        };
        let ids = |ns: &[u64]| {
            let mut ids: Vec<_> = ns.iter().map(|n| id(*n)).collect();
            ids.sort();
            ids
        };
        assert_eq!(read(0).await, []);
        changed(&db, 1, 4).await;
        changed(&db, 2, 5).await;
        // An unsupported claim is no finding.
        changed(&db, 3, 61).await;
        assert_eq!(read(0).await, ids(&[4, 5]));
        assert_eq!(read(1).await, ids(&[5]));
        assert_eq!(read(3).await, []);
        // The freeze changes all finalists with one event, and the gate names each certificate.
        event(&db, 4, "finalists_frozen", "{}").await;
        let gated: Vec<u64> = (0..60).filter(|n| n % 6 < 3).collect();
        assert_eq!(read(3).await, ids(&gated));
        let body = format!(r#"{{"hypothesis_id":"{}"}}"#, id(0));
        event(&db, 5, "certified", &body).await;
        assert_eq!(read(4).await, ids(&[0]));
        assert_eq!(read(5).await, []);
    }

    /// `11f`, P2-H7: what one call reads does not grow with the findings of the run.
    #[tokio::test]
    async fn p2_h7_a_change_is_found_by_its_key_and_not_by_a_scan() {
        let (_dir, db) = seeded(600).await;
        let plan = async |sql: &str| {
            let rows = sqlx::query(AssertSqlSafe(format!("EXPLAIN QUERY PLAN {sql}")))
                .bind(RUN.0.as_slice())
                .bind(100i64)
                .bind(0i64)
                .fetch_all(&db.readers)
                .await
                .unwrap();
            let lines = rows.iter().map(|row| get::<String>(row, "detail").unwrap());
            lines.collect::<Vec<_>>()
        };
        let of_findings = |lines: &[String]| {
            let named = lines.iter().filter(|line| {
                line.contains(" hypotheses ")
                    || line.contains(" h ")
                    || line.ends_with("hypotheses")
            });
            named.cloned().collect::<Vec<_>>()
        };
        let lines = plan(CHANGED).await;
        let found = of_findings(&lines);
        assert!(found.len() >= 2, "{lines:#?}");
        for line in &found {
            assert!(line.contains("(hypothesis_id=?)"), "{lines:#?}");
        }
        let events = lines.iter().find(|line| line.contains("run_events"));
        assert!(
            events.unwrap().contains("(run_id=? AND seq>?)"),
            "{lines:#?}"
        );
        // The finalists come from the index of the statuses, and only when there was a freeze.
        let lines = plan(CHANGED_AND_FROZEN).await;
        let by_status = |line: &&String| line.contains("hypotheses_by_status");
        let found = lines.iter().filter(by_status).collect::<Vec<_>>();
        assert_eq!(found.len(), 1, "{lines:#?}");
        assert!(found[0].contains("(run_id=? AND status=?)"), "{lines:#?}");
        let all = plan(BEST).await;
        assert_eq!(all.iter().filter(by_status).count(), 1, "{all:#?}");
        let others = of_findings(&lines);
        let keyed = others
            .iter()
            .filter(|line| line.contains("(hypothesis_id=?)"));
        assert_eq!(keyed.count() + 1, others.len(), "{lines:#?}");
    }

    #[tokio::test]
    async fn p2_m17_the_first_report_counts_and_later_ones_only_reject() {
        let (_dir, db) = seeded(12).await;
        let unresolved = || Verdict::Unresolved {
            reason: "no, rows = none".to_owned(),
        };
        let reject = || Verdict::Reject {
            check: CheckId::SignReversal,
        };
        let first = [
            (true, Verdict::Pass),
            (true, Verdict::Pass),
            (false, Verdict::Pass),
            (false, Verdict::Pass),
            (true, unresolved()),
        ];
        report(&db, 3, 10, first).await;
        let second = [
            (true, unresolved()),
            (true, reject()),
            (true, Verdict::Pass),
            (false, Verdict::Pass),
            (true, Verdict::Pass),
        ];
        report(&db, 3, 11, second).await;
        let rows = db.findings(RUN, None, 100).await.unwrap();
        let marks = |n| {
            let row = rows.iter().find(|row| row.hypothesis_id == id(n));
            row.unwrap().checks
        };
        assert_eq!(
            marks(3),
            [
                Some(FalsifierMark::Pass),
                Some(FalsifierMark::Reject),
                Some(FalsifierMark::NotApplicable),
                Some(FalsifierMark::NotApplicable),
                Some(FalsifierMark::Unresolved),
            ]
        );
        assert_eq!(marks(9), [None; 5]);
    }

    #[tokio::test]
    async fn the_last_closed_epoch_is_known() {
        let (_dir, db) = seeded(0).await;
        assert_eq!(db.closed_epoch(RUN).await.unwrap(), 0);
        for epoch in [1, 2] {
            let text = format!(
                "INSERT INTO epochs VALUES (x'01010101010101010101010101010101', {epoch}, {epoch}, 'turns', 1, 1, 1, \
                 0, zeroblob(32), zeroblob(32))"
            );
            sql(&db, &text).await;
            assert_eq!(db.closed_epoch(RUN).await.unwrap(), epoch);
        }
    }
}
