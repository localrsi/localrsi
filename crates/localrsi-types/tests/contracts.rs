//! Contract tests: object safety, `Send`, wire stability, scope enforcement.
use std::sync::Arc;

use arrow_array::RecordBatch;
use localrsi_types::{
    async_trait, cluster, control, data::*, error::*, hardware, id::*, inference::*, num::*,
    program::*, redact::*, sandbox::*, sidecar, specialize, store, swarm::*, time::*, verify::*,
};

fn assert_send_sync<T: Send + Sync + ?Sized>() {}

#[test]
fn every_trait_is_object_safe_and_shareable() {
    assert_send_sync::<dyn Clock>();
    assert_send_sync::<dyn DataSource>();
    assert_send_sync::<dyn Redactor>();
    assert_send_sync::<dyn SandboxExecutor>();
    assert_send_sync::<dyn Verifier>();
    assert_send_sync::<dyn Analytics>();
    assert_send_sync::<dyn Predictor>();
    assert_send_sync::<dyn VaultGate>();
    assert_send_sync::<dyn InferenceBackend>();
    assert_send_sync::<dyn hardware::HardwareProbe>();
    assert_send_sync::<dyn hardware::TierPlanner>();
    assert_send_sync::<dyn specialize::TrainerBackend>();
    assert_send_sync::<dyn cluster::RolloutPool>();
    assert_send_sync::<dyn sidecar::SidecarHost>();
    assert_send_sync::<dyn store::RunStore>();
    assert_send_sync::<dyn store::VaultLedger>();
    assert_send_sync::<dyn store::PredictionLedger>();
    assert_send_sync::<dyn store::MemoStore>();
    assert_send_sync::<dyn store::ProjectStore>();
    assert_send_sync::<dyn control::ControlPort>();
    assert_send_sync::<dyn control::SnapshotSource>();
    assert_send_sync::<dyn hardware::HostPort>();
    fn assert_send<T: Send + ?Sized>() {}
    assert_send::<dyn sidecar::SidecarSession>();
    assert_send::<dyn RedactionStream>();
}

struct Source(AccessScope, SchemaCatalog, OntologyGraph, VisibleSchema);

#[async_trait]
impl DataSource for Source {
    fn scope(&self) -> AccessScope {
        self.0
    }
    fn isolation(&self) -> VaultIsolation {
        VaultIsolation::Physical
    }
    fn catalog(&self) -> &SchemaCatalog {
        &self.1
    }
    fn ontology(&self) -> &OntologyGraph {
        &self.2
    }
    fn schema(&self) -> &VisibleSchema {
        &self.3
    }
    async fn query(&self, _: &SqlRequest) -> Result<QueryResult, DataError> {
        Err(DataError::Execute {
            kind: QueryFailure::EngineRejected,
        })
    }
    async fn fingerprint(&self, _: &SqlRequest) -> Result<QueryFingerprint, DataError> {
        Err(LocalRsiError::NotImplemented { feature: "test" }.into())
    }
}

fn source(scope: AccessScope) -> Arc<dyn DataSource> {
    let fp = ContentHash::of_parts("t", &[]);
    Arc::new(Source(
        scope,
        SchemaCatalog {
            schema_version: 1,
            source_name: "t".into(),
            dialect: SqlDialect::DataFusion,
            tables: vec![],
            dataset_fingerprint: fp,
        },
        OntologyGraph {
            schema_version: 1,
            catalog_fingerprint: fp,
            entities: vec![],
            relations: vec![],
            measures: vec![],
        },
        VisibleSchema {
            dialect: SqlDialect::DataFusion,
            tables: vec![],
        },
    ))
}

#[test]
fn a_production_source_never_becomes_an_agent_handle() {
    assert!(DiscoveryHandle::new(source(AccessScope::Production)).is_none());
    assert!(DiscoveryHandle::new(source(AccessScope::Discovery)).is_some());
}

#[test]
fn the_inner_holdout_is_out_of_reach_for_agents() {
    let (fit, held) = (
        AccessScope::Fit { fold: 0 },
        AccessScope::InnerHoldout { fold: 0 },
    );
    assert!(DiscoveryHandle::new(source(fit)).is_some());
    assert!(DiscoveryHandle::new(source(held)).is_none());
    assert!(InnerHoldoutHandle::new(source(held)).is_some());
    for scope in [AccessScope::Discovery, fit, AccessScope::Production] {
        assert!(InnerHoldoutHandle::new(source(scope)).is_none());
    }
}

#[test]
fn verdicts_and_partitions_are_flat_on_the_wire() {
    let result = FalsifierResult {
        falsifier: FalsifierKind::SimpsonParadox,
        applicable: true,
        verdict: Verdict::Reject {
            check: CheckId::SignReversal,
        },
        metrics: [("reversed_weight".to_owned(), finite(1.0))].into(),
        explanation: Redacted::literal("reversed in every stratum"),
        query_receipts: vec![],
    };
    let json = serde_json::to_string(&result).unwrap();
    assert!(json.contains(r#""verdict":"reject","check":"sign_reversal""#));
    assert_eq!(
        serde_json::from_str::<FalsifierResult>(&json).unwrap(),
        result
    );
    let side = Partition::InnerHoldout { fold: 3 };
    let json = serde_json::to_string(&side).unwrap();
    assert_eq!(json, r#"{"side":"inner_holdout","fold":3}"#);
    assert_eq!(serde_json::from_str::<Partition>(&json).unwrap(), side);
}

pub fn finite(v: f64) -> FiniteF64 {
    FiniteF64::new(v).unwrap()
}

fn program() -> CompiledProgram {
    let h = |s: &str| ContentHash::of_parts(s, &[]);
    let body = ProgramBody {
        inputs: vec![ProgramInput {
            table: TableRef {
                schema: None,
                name: "orders".into(),
            },
            columns: vec![
                InputColumn {
                    name: "customer_id".into(),
                    logical_type: LogicalType::Int,
                },
                InputColumn {
                    name: "amount".into(),
                    logical_type: LogicalType::Decimal {
                        precision: 12,
                        scale: 2,
                    },
                },
            ],
        }],
        nodes: vec![
            ProgramNode {
                id: "base".into(),
                op: NodeOp::Sql {
                    query: Redacted::literal(
                        "SELECT grp, n, successes FROM orders -- 'no': yes\nWHERE a > 1",
                    ),
                },
            },
            ProgramNode {
                id: "test".into(),
                op: NodeOp::Stat {
                    input: "base".into(),
                    shape: SampleShape::GroupedCounts,
                    test: StatTest::TwoProportionZ,
                    direction: Direction::Less,
                },
            },
            ProgramNode {
                id: "alert".into(),
                op: NodeOp::Rule {
                    input: "test".into(),
                    all: vec![
                        Comparison {
                            field: "effect".into(),
                            op: CompareOp::Lt,
                            value: finite(-0.02),
                        },
                        Comparison {
                            field: "p_value".into(),
                            op: CompareOp::Lt,
                            value: finite(1e-12),
                        },
                    ],
                    action: "no".into(),
                },
            },
        ],
        drift: vec![DriftGuard {
            node: "base".into(),
            column: "n".into(),
            edges: vec![finite(100.0)],
            reference: vec![UnitF64::new(0.25).unwrap(), UnitF64::new(0.75).unwrap()],
            max_psi: finite(0.2),
        }],
        prediction: Some(PredictionSpec {
            target: "churn_rate_7d".into(),
            node: "test".into(),
            field: "effect".into(),
            horizon_ms: 604_800_000,
            outcome_query: Redacted::literal(
                "SELECT avg(churned) AS actual FROM orders WHERE ts >= $as_of AND ts < $resolves_at",
            ),
            half_width: finite(0.013),
            coverage: UnitF64::new(0.8).unwrap(),
            min_coverage: UnitF64::new(0.7).unwrap(),
            window: 50,
        }),
    };
    let hypothesis_id = HypothesisId::derive(&[b"x"]);
    let body_hash = ContentHash::of_json("localrsi.program_body.v1", &body).unwrap();
    CompiledProgram {
        schema_version: 1,
        program_id: ProgramId::derive(&[&hypothesis_id.0, &body_hash.0]),
        finding: "F-0007".into(),
        hypothesis_id,
        source_receipt: h("r"),
        certificate: h("c"),
        body,
    }
}

#[test]
fn program_round_trips_through_yaml_and_json() {
    let p = program();
    let yaml = serde_saphyr::to_string(&p).unwrap();
    println!("{yaml}");
    let back: CompiledProgram = serde_saphyr::from_str(&yaml).unwrap();
    assert_eq!(back, p);
    assert_eq!(serde_saphyr::to_string(&back).unwrap(), yaml);
    let json = serde_json::to_string(&p).unwrap();
    assert_eq!(serde_json::from_str::<CompiledProgram>(&json).unwrap(), p);
    // A model node is not expressible.
    let hostile = yaml.replace("kind: sql", "kind: llm");
    assert_ne!(hostile, yaml);
    assert!(serde_saphyr::from_str::<CompiledProgram>(&hostile).is_err());
    assert!(
        serde_saphyr::from_str::<CompiledProgram>(
            &yaml.replace("half_width: 0.013", "half_width: .nan")
        )
        .is_err()
    );
}

#[test]
fn run_config_and_event_round_trip() {
    let cfg = RunConfig::Discover {
        config: Box::new(SwarmConfig {
            schema_version: 1,
            seed: 7,
            trajectories: 500,
            islands: 8,
            migration_interval: 64,
            skeptics_per_candidate: 2,
            archive_max_cells: 10_000,
            split: SplitPreference::Auto,
            min_isolation: VaultIsolation::Rewriter,
            correction: Correction::BenjaminiHochberg,
            alpha: UnitF64::new(0.05).unwrap(),
            max_finalists: 64,
            agent: AgentLimits::default(),
            query: QueryLimits::default(),
            sandbox: SandboxLimits::default(),
            budget: BudgetSpec::default(),
            egress: EgressClass::None,
            model: "qwen3-8b".into(),
            focus: None,
            control: ControlPolicy::default(),
        }),
    };
    assert_eq!(
        serde_json::from_str::<RunConfig>(&serde_json::to_string(&cfg).unwrap()).unwrap(),
        cfg
    );
    let event = SwarmEvent {
        schema_version: 1,
        run_id: RunId::derive(&[]),
        seq: 1,
        at: UnixMillis(0),
        kind: SwarmEventKind::PhaseEntered {
            phase: RunPhase::Seal,
        },
    };
    let json = serde_json::to_string(&event).unwrap();
    assert_eq!(serde_json::from_str::<SwarmEvent>(&json).unwrap(), event);
    println!(
        "{json}\nevent {} B, snapshot {} B, completion request {} B",
        size_of::<SwarmEvent>(),
        size_of::<AgentSnapshot>(),
        size_of::<CompletionRequest>()
    );
}

#[test]
fn split_rules_are_flat_and_ordered_isolation() {
    let t = TableSplit {
        table: TableRef {
            schema: None,
            name: "t".into(),
        },
        class: TableClass::Entity {
            column: "id".into(),
        },
    };
    let json = serde_json::to_string(&t).unwrap();
    assert_eq!(serde_json::from_str::<TableSplit>(&json).unwrap(), t);
    assert!(VaultIsolation::Physical < VaultIsolation::Rewriter);
    assert!(EgressClass::None < EgressClass::Transcripts);
}

#[test]
fn vault_values_do_not_print() {
    let s = TestSample::Values {
        a: vec![finite(123.456)],
        b: vec![],
    };
    assert!(!format!("{s:?}").contains("123"));
}

#[test]
fn token_traces_reject_bad_logprobs() {
    assert!(TokenTrace::new(vec![1], vec![f32::NAN]).is_err());
    assert!(TokenTrace::new(vec![1], vec![0.1]).is_err());
    assert!(TokenTrace::new(vec![1, 2], vec![-0.1]).is_err());
    assert!(serde_json::from_str::<TokenTrace>(r#"{"tokens":[1],"logprobs":[]}"#).is_err());
}

#[allow(dead_code)]
fn batches_cross_threads(b: RecordBatch) -> impl Send + Sync {
    b
}
