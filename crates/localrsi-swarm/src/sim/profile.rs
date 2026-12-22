//! What goes wrong in a simulated run, and how often (spec `08`, section 11.1).

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CrashPlan {
    None,
    /// `power_loss` of 100 crashes also lose the commits since the last barrier.
    Random {
        per_million_events: u32,
        power_loss: u32,
    },
}

/// Chances are in units of 1/10_000.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FaultProfile {
    pub(super) name: &'static str,
    /// Log-uniform between the two.
    pub(super) llm_latency_ms: (u32, u32),
    pub(super) llm_stall: u32,
    pub(super) llm_transient: u32,
    pub(super) llm_oom: u32,
    /// From and until, in milliseconds after the start.
    pub(super) llm_outage: Option<(i64, i64)>,
    pub(super) sql_failure: u32,
    pub(super) sql_latency_ms: (u32, u32),
    pub(super) sandbox_kill: u32,
    pub(super) crashes: CrashPlan,
    pub(super) observer_lag_ms: (u32, u32),
    /// Chance per leased turn that its worker is cut off, and later comes back with its result.
    pub(super) node_partition: u32,
    pub(super) clock_jump: u32,
    pub(super) duplicate_completion: u32,
    pub(super) late_completion: u32,
    /// Chance per host sample that a stretch of memory pressure begins.
    pub(super) memory_pressure: u32,
    /// Chance per host sample of an operator command or a stop of one agent.
    pub(super) operator: u32,
    /// 0 is a local server. Otherwise turns are leased to this many Macs.
    pub(super) workers: u8,
}

pub(super) const CALM: FaultProfile = FaultProfile {
    name: "calm",
    llm_latency_ms: (200, 8_000),
    llm_stall: 0,
    llm_transient: 0,
    llm_oom: 0,
    llm_outage: None,
    sql_failure: 0,
    sql_latency_ms: (2, 400),
    sandbox_kill: 0,
    crashes: CrashPlan::None,
    observer_lag_ms: (0, 100),
    node_partition: 0,
    clock_jump: 0,
    duplicate_completion: 0,
    late_completion: 0,
    memory_pressure: 0,
    operator: 0,
    workers: 0,
};

/// The faults that every night on a laptop brings.
pub(super) const DEFAULT: FaultProfile = FaultProfile {
    name: "default",
    llm_latency_ms: (200, 30_000),
    llm_stall: 100,
    llm_transient: 300,
    llm_oom: 5,
    sql_failure: 1_000,
    sql_latency_ms: (20, 6_000),
    sandbox_kill: 500,
    crashes: CrashPlan::Random {
        per_million_events: 50,
        power_loss: 25,
    },
    observer_lag_ms: (0, 5_000),
    ..CALM
};

pub(super) const HOSTILE: FaultProfile = FaultProfile {
    name: "hostile",
    llm_stall: 1_000,
    llm_transient: 2_000,
    llm_oom: 50,
    llm_outage: Some((300_000, 900_000)),
    crashes: CrashPlan::Random {
        per_million_events: 500,
        power_loss: 25,
    },
    clock_jump: 20,
    duplicate_completion: 200,
    late_completion: 200,
    memory_pressure: 100,
    operator: 1_000,
    ..DEFAULT
};

pub(super) const CLUSTER: FaultProfile = FaultProfile {
    name: "cluster",
    node_partition: 500,
    workers: 4,
    ..DEFAULT
};

/// Slow queries that many want and an operator who keeps stopping agents, so that queries are
/// joined, left and cancelled all the time (INV-08).
pub(super) const CONTENDED: FaultProfile = FaultProfile {
    name: "contended",
    llm_latency_ms: (200, 4_000),
    sql_latency_ms: (5_000, 60_000),
    operator: 10_000,
    ..CALM
};

pub(super) const ALL: [FaultProfile; 5] = [CALM, DEFAULT, HOSTILE, CLUSTER, CONTENDED];

/// Takes one kind of fault out of a profile, to find the shortest case that still fails.
pub(super) type Remove = fn(&mut FaultProfile);

pub(super) const FAULTS: [(&str, Remove); 13] = [
    ("crashes", |profile| profile.crashes = CrashPlan::None),
    ("llm_outage", |profile| profile.llm_outage = None),
    ("llm_stall", |profile| profile.llm_stall = 0),
    ("llm_transient", |profile| profile.llm_transient = 0),
    ("llm_oom", |profile| profile.llm_oom = 0),
    ("sql_failure", |profile| profile.sql_failure = 0),
    ("sandbox_kill", |profile| profile.sandbox_kill = 0),
    ("node_partition", |profile| profile.node_partition = 0),
    ("clock_jump", |profile| profile.clock_jump = 0),
    ("duplicate_completion", |profile| {
        profile.duplicate_completion = 0
    }),
    ("late_completion", |profile| profile.late_completion = 0),
    ("memory_pressure", |profile| profile.memory_pressure = 0),
    ("operator", |profile| profile.operator = 0),
];
