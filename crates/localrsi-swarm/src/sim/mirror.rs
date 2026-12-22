//! The batches of a simulated run, also written to real SQLite files. After each crash the files
//! are opened again and read by the production recovery.

use std::{collections::HashMap, sync::Arc};

use localrsi_types::{
    data::{QueryLimits, VaultIsolation},
    id::{ContentHash, HypothesisId, RunId},
    inference::EgressClass,
    num::UnitF64,
    sandbox::SandboxLimits,
    schema,
    store::{Lease, NewRun, ReceiptKind, RunStore, StoredReceipt},
    swarm::{
        AgentLimits, BudgetSpec, ControlPolicy, RunConfig, RunPhase, SplitPreference, SwarmConfig,
    },
    verify::Correction,
};
use tempfile::TempDir;
use tokio::runtime::Runtime;

use crate::{
    core::{
        event::{ControlEvent, Record, ToolResult},
        hash,
        state::{RunHeader, SwarmState},
    },
    runtime::{brief::tests as sample, kernel::Batch, recover},
    store::{
        access::Packed,
        control::{ControlStore, Side},
        sqlite::Databases,
    },
};

pub(super) struct Mirror {
    dir: TempDir,
    runtime: Runtime,
    open: Option<(Arc<Databases>, Lease)>,
    header: RunHeader,
    /// Which claim a simulated battery belongs to.
    claims: HashMap<ContentHash, HypothesisId>,
}

pub(crate) fn config() -> SwarmConfig {
    SwarmConfig {
        schema_version: schema::SWARM_CONFIG,
        seed: 1,
        trajectories: 16,
        islands: 2,
        migration_interval: 64,
        skeptics_per_candidate: 2,
        archive_max_cells: 10_000,
        split: SplitPreference::Auto,
        min_isolation: VaultIsolation::Physical,
        correction: Correction::BenjaminiHochberg,
        alpha: UnitF64::new(0.05).unwrap(),
        max_finalists: 64,
        agent: AgentLimits::default(),
        query: QueryLimits::default(),
        sandbox: SandboxLimits::default(),
        budget: BudgetSpec {
            max_wall_ms: None,
            min_free_disk_bytes: 0,
            ..BudgetSpec::default()
        },
        egress: EgressClass::None,
        model: "test-model".to_owned(),
        focus: None,
        control: ControlPolicy::default(),
    }
}

impl Mirror {
    pub(super) fn new(header: RunHeader) -> Self {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mut mirror = Self {
            dir: tempfile::tempdir().unwrap(),
            runtime,
            open: None,
            header,
            claims: HashMap::new(),
        };
        let run = NewRun {
            run_id: mirror.header.run_id,
            config: RunConfig::Discover {
                config: Box::new(config()),
            },
            config_hash: mirror.header.config_hash,
            code_version: "test".to_owned(),
        };
        mirror.runtime.block_on(async {
            let db = Databases::open(mirror.dir.path(), run.run_id)
                .await
                .unwrap()
                .without_sync();
            db.create_run(&run).await.unwrap();
            let lease = db.acquire_lease(run.run_id, "test", 1).await.unwrap();
            for (from, to) in [
                (RunPhase::Connect, RunPhase::Seal),
                (RunPhase::Seal, RunPhase::Profile),
            ] {
                db.advance_phase(&lease, from, to).await.unwrap();
            }
            db.close().await;
        });
        mirror.reopen();
        mirror
    }

    fn reopen(&mut self) -> RunId {
        let run = self.header.run_id;
        self.open = Some(self.runtime.block_on(async {
            let db = Arc::new(
                Databases::open(self.dir.path(), run)
                    .await
                    .unwrap()
                    .without_sync(),
            );
            // The lease of the process before has a ttl of 1 ms.
            tokio::time::sleep(std::time::Duration::from_millis(3)).await;
            let lease = db.acquire_lease(run, "test", 1).await.unwrap();
            (db, lease)
        }));
        run
    }

    pub(super) fn commit(&mut self, batch: &mut Batch) -> Result<(), String> {
        for entry in &mut batch.entries {
            entry.side = Some(Box::new(side(
                &entry.event.event,
                &entry.records,
                &mut self.claims,
            )));
        }
        let (db, lease) = self.open.as_ref().unwrap();
        let done = self
            .runtime
            .block_on(ControlStore::commit(&**db, lease, &self.header, batch));
        for entry in &mut batch.entries {
            entry.side = None;
        }
        done.map(drop).map_err(|error| format!("SQLite: {error}"))
    }

    /// `kill -9`: nothing is closed in an orderly way.
    pub(super) fn crash(&mut self) {
        self.open = None;
    }

    pub(super) fn recover(&mut self, expected: &SwarmState) -> Result<(), String> {
        let run = self.reopen();
        let (db, _) = self.open.as_ref().unwrap();
        let store: Arc<dyn ControlStore> = db.clone();
        let rebuilt = self
            .runtime
            .block_on(recover::rebuild(&store, run, self.header.config_hash));
        let rebuilt = rebuilt.map_err(|error| format!("recovery from SQLite: {error}"))?;
        let of = |state: &SwarmState| hash::state_hash(state, hash::search_hash(state));
        match rebuilt {
            None if expected.lsn == 0 => Ok(()),
            Some((header, state)) if header == self.header && of(&state) == of(expected) => Ok(()),
            _ => Err("the state from SQLite differs from the one of the simulated disk".to_owned()),
        }
    }

    /// Counts for the end of a run: open steps, `M`, reserved money and tokens.
    pub(super) fn totals(&self) -> [i64; 4] {
        let sql = "SELECT (SELECT COUNT(*) FROM steps WHERE state = 'started'), m_run, spend_reserved, tokens_reserved FROM runs";
        let (db, _) = self.open.as_ref().unwrap();
        let row: (i64, i64, i64, i64) = self
            .runtime
            .block_on(sqlx::query_as(sql).fetch_one(&db.readers))
            .unwrap();
        [row.0, row.1, row.2, row.3]
    }
}

/// What the executors would have sent along.
fn side(
    event: &ControlEvent,
    records: &[Record],
    claims: &mut HashMap<ContentHash, HypothesisId>,
) -> Side {
    let mut side = Side::default();
    for record in records {
        match record {
            Record::Message { hash, .. } => side.blobs.push(Packed::stand_in(*hash)),
            Record::EndStep(end) => side.blobs.extend(end.output.map(Packed::stand_in)),
            Record::Register { hypothesis, .. } => {
                claims.insert(
                    ContentHash::of_parts("sim.receipt", &[&hypothesis.0]),
                    *hypothesis,
                );
                side.claim = Some(sample::claim("a claim", "orders", None));
            }
            _ => {}
        }
    }
    let mut receipt = |receipt_hash, kind| {
        side.receipts.push(StoredReceipt {
            receipt_hash,
            kind,
            subject: claims.get(&receipt_hash).copied(),
            schema_version: schema::QUERY_RECEIPT,
            body_json: "{}".to_owned(),
        });
    };
    if let ControlEvent::ToolEnded { outcome, .. } = event {
        match &outcome.result {
            ToolResult::Queried { receipt: hash, .. } => receipt(*hash, ReceiptKind::Query),
            ToolResult::Tested(evidence) => receipt(evidence.receipt, ReceiptKind::Falsification),
            ToolResult::Checked { receipt: hash, .. } => receipt(*hash, ReceiptKind::Falsification),
            _ => {}
        }
    }
    side
}
