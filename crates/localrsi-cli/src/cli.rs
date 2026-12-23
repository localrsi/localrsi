//! Command line and exit codes (`01` §2).

use std::{path::PathBuf, process::ExitCode};

use clap::{Args, Parser, Subcommand, ValueEnum};

/// Every value the process exits with. `clap` itself uses 0 for help and 2 for usage errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Exit {
    /// Includes "nothing certified", "baseline kept" and "no promotion".
    Success = 0,
    Failure = 1,
    Usage = 2,
    /// SQL, vault, isolation, egress or license refusal.
    Policy = 3,
    AuditBlocked = 4,
    /// Memory, hardware or RDMA preflight refused.
    Preflight = 5,
    NoBackend = 6,
    /// `bench`: at least one gate failed.
    GateFailed = 7,
    /// `bench`: nothing failed, but a result is void or missing.
    BenchVoid = 8,
    /// `watch`: an alert fired.
    WatchAlert = 10,
}

impl From<Exit> for ExitCode {
    fn from(exit: Exit) -> Self {
        Self::from(exit as u8)
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "localrsi",
    version,
    about = "Local discovery and self-improvement"
)]
pub struct Cli {
    #[command(flatten)]
    pub global: GlobalArgs,
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Args)]
pub struct GlobalArgs {
    #[arg(long, global = true, default_value_t = 0)]
    pub seed: u64,
    #[arg(long, global = true)]
    pub json: bool,
    #[arg(long, global = true, default_value = "./.localrsi")]
    pub project: PathBuf,
    #[arg(long, global = true, value_enum, default_value_t = EgressArg::None)]
    pub allow_egress: EgressArg,
    #[arg(long, global = true)]
    pub config: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum EgressArg {
    None,
    Weights,
    Transcripts,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Detect hardware and backends, recommend a tier.
    Probe {
        /// Also measure decode throughput.
        #[arg(long)]
        bench: bool,
    },
    /// Unlabeled discovery behind the Sealed Vault.
    Discover(Box<DiscoverArgs>),
    /// Audited supervised specialization.
    Specialize(Box<SpecializeArgs>),
    /// Improve the local model from verified trajectories.
    Train(Box<TrainArgs>),
    /// Freeze a certified finding into a zero-token program.
    Compile(CompileArgs),
    /// Run compiled programs on a schedule and score their predictions.
    Watch(WatchArgs),
    /// Coordinate several machines.
    #[command(subcommand)]
    Cluster(ClusterCommand),
    /// Live view of a run.
    Tui { run_id: Option<String> },
    /// Local HTTP API.
    Serve {
        /// Every request needs the bearer token, on loopback too (FR-094).
        #[arg(long, default_value = "127.0.0.1:7878")]
        bind: std::net::SocketAddr,
    },
    /// Launch benchmarks and the release gate.
    #[command(subcommand)]
    Bench(BenchCommand),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SplitArg {
    Auto,
    Temporal,
    Entity,
}

/// Strongest first, like `VaultIsolation`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum IsolationArg {
    Physical,
    DatabaseRole,
    Rewriter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum FdrMethodArg {
    Bh,
    By,
}

#[derive(Debug, Args)]
pub struct DiscoverArgs {
    /// Connection string, directory or file.
    #[arg(required_unless_present_any = ["resume", "replay", "template"])]
    pub source: Option<String>,
    #[arg(long, value_name = "RUN_ID", conflicts_with = "source")]
    pub resume: Option<String>,
    #[arg(long, value_name = "RUN_ID", conflicts_with_all = ["source", "resume"])]
    pub replay: Option<String>,
    #[arg(long, default_value_t = 200, value_parser = clap::value_parser!(u32).range(1..=1000))]
    pub trajectories: u32,
    #[arg(long)]
    pub model: Option<String>,
    #[arg(long, value_enum, default_value_t = SplitArg::Auto)]
    pub split: SplitArg,
    #[arg(long)]
    pub snapshot: bool,
    #[arg(long, value_enum, default_value_t = IsolationArg::Rewriter)]
    pub min_isolation: IsolationArg,
    #[arg(long)]
    pub accept_split: bool,
    #[arg(long)]
    pub accept_writable_role: bool,
    /// Adds a private certificate authority. Verification cannot be turned off.
    #[arg(long, value_name = "FILE")]
    pub ca_cert: Option<PathBuf>,
    #[arg(long, value_name = "FILE")]
    pub ontology: Option<PathBuf>,
    #[arg(long)]
    pub focus: Option<String>,
    #[arg(long, default_value_t = 8.0)]
    pub max_hours: f64,
    #[arg(long, default_value_t = 0.05)]
    pub fdr: f64,
    #[arg(long, value_enum, default_value_t = FdrMethodArg::Bh, conflicts_with = "fwer")]
    pub fdr_method: FdrMethodArg,
    /// Holm correction instead of a false discovery rate.
    #[arg(long)]
    pub fwer: bool,
    #[arg(long, default_value_t = 64, value_parser = clap::value_parser!(u32).range(1..=1000))]
    pub max_finalists: u32,
    #[command(flatten)]
    pub backend: BackendArgs,
    /// Lets a Postgres host resolve to a private address (NET-02). Loopback is always allowed.
    #[arg(long)]
    pub allow_private_net: bool,
    /// Research template (`09`). `db-discovery` when omitted.
    #[arg(long, value_enum)]
    pub template: Option<TemplateArg>,
    /// Column to predict, for `--template classical-ml`.
    #[arg(long, value_name = "COLUMN")]
    pub target: Option<String>,
}

/// Where model text comes from. Shared by `discover`, `specialize` and `train`.
#[derive(Debug, Clone, Args)]
pub struct BackendArgs {
    /// `local` is a server of the user on loopback; the others are cloud APIs and need
    /// `--allow-egress transcripts`.
    #[arg(long, value_enum, default_value_t = ProviderArg::Local)]
    pub provider: ProviderArg,
    /// Address of a `local` or `custom` server. Default: the first one `probe` finds.
    #[arg(long, value_name = "URL")]
    pub endpoint: Option<String>,
    /// Environment variable that holds the key. Default by provider, e.g. `OPENROUTER_API_KEY`.
    #[arg(long, value_name = "VAR")]
    pub api_key_env: Option<String>,
    /// Hard cap on API spend for this run, in US dollars.
    #[arg(long, value_name = "USD", value_parser = dollars)]
    pub max_dollars: Option<f64>,
    /// Price of `--model` per million prompt tokens, in US dollars. A model that is not on this
    /// machine and not in the built-in price table is refused without it.
    #[arg(long, value_name = "USD", value_parser = rate, requires = "price_out")]
    pub price_in: Option<f64>,
    /// Price of `--model` per million completion tokens, in US dollars.
    #[arg(long, value_name = "USD", value_parser = rate, requires = "price_in")]
    pub price_out: Option<f64>,
    /// Frontier model for Skeptics and crossover; the swarm model stays the cheap Scout model. It
    /// must be in the built-in price table.
    #[arg(long, value_name = "MODEL")]
    pub hybrid_frontier: Option<String>,
}

impl BackendArgs {
    /// A server on this machine: `endpoint`, or the first one `probe` finds.
    pub fn local(endpoint: Option<String>) -> Self {
        Self {
            provider: ProviderArg::Local,
            endpoint,
            api_key_env: None,
            max_dollars: None,
            price_in: None,
            price_out: None,
            hybrid_frontier: None,
        }
    }
}

fn dollars(text: &str) -> Result<f64, String> {
    match text.parse::<f64>() {
        Ok(value) if value.is_finite() && value > 0.0 => Ok(value),
        _ => Err("a positive number of dollars".to_owned()),
    }
}

fn rate(text: &str) -> Result<f64, String> {
    match text.parse::<f64>() {
        Ok(value) if value.is_finite() && value >= 0.0 => Ok(value),
        _ => Err("dollars per million tokens, 0 or more".to_owned()),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ProviderArg {
    Local,
    Openrouter,
    Sarvam,
    Openai,
    Together,
    Fireworks,
    Custom,
}

/// `templates/*.yaml`. Only executable templates run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum TemplateArg {
    DbDiscovery,
    ClassicalMl,
    PretrainResearch,
    LoraResearch,
    RlEnv,
}

impl TemplateArg {
    pub const fn name(self) -> &'static str {
        match self {
            Self::DbDiscovery => "db-discovery",
            Self::ClassicalMl => "classical-ml",
            Self::PretrainResearch => "pretrain-research",
            Self::LoraResearch => "lora-research",
            Self::RlEnv => "rl-env",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum RouteArg {
    Auto,
    Gepa,
    Rft,
    Grpo,
    Tabular,
}

#[derive(Debug, Args)]
pub struct SpecializeArgs {
    pub data: PathBuf,
    #[arg(long)]
    pub target: String,
    /// Overrides the inferred task type (FR-061).
    #[arg(long)]
    pub task: Option<String>,
    #[arg(long)]
    pub group: Option<String>,
    #[arg(long)]
    pub time: Option<String>,
    #[arg(long, value_enum, default_value_t = RouteArg::Auto)]
    pub route: RouteArg,
    #[arg(long)]
    pub model: Option<String>,
    #[arg(long)]
    pub audit_only: bool,
    #[arg(long)]
    pub yes: bool,
    /// Accepts non-commercial weight terms (FR-067). Recorded in the receipt.
    #[arg(long)]
    pub accept_license: bool,
    #[command(flatten)]
    pub backend: BackendArgs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum TierArg {
    Auto,
    #[value(name = "0")]
    Zero,
    #[value(name = "1")]
    One,
    #[value(name = "2")]
    Two,
    #[value(name = "3")]
    Three,
}

#[derive(Debug, Args)]
pub struct TrainArgs {
    #[arg(long, num_args = 1.., required_unless_present_any = ["resume", "rollback"])]
    pub from_runs: Vec<String>,
    /// Continues training run TRAIN_ID with its stored runs, tier, model and backend.
    #[arg(long, value_name = "TRAIN_ID", conflicts_with = "from_runs")]
    pub resume: Option<String>,
    /// Reactivates the adapter that was active before the current one (FR-077).
    #[arg(long, conflicts_with_all = ["from_runs", "resume"])]
    pub rollback: bool,
    #[arg(long, value_enum, default_value_t = TierArg::Auto)]
    pub tier: TierArg,
    #[arg(long)]
    pub model: Option<String>,
    /// Lets Tiers 2 and 3 start from the base model instead of the project's certified adapter.
    #[arg(long)]
    pub from_base: bool,
    /// Tier 4. `--cluster` alone means `lan`.
    #[arg(long, value_enum, num_args = 0..=1, default_missing_value = "lan")]
    pub cluster: Option<ClusterArg>,
    #[command(flatten)]
    pub backend: BackendArgs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ClusterArg {
    /// Mode A: rollouts on paired nodes, one trainer.
    Lan,
    /// Mode B: data-parallel LoRA over Thunderbolt 5. Checks the mesh and writes its hostfile;
    /// the training itself is not in this version and is refused.
    Jaccl,
}

#[derive(Debug, Args)]
pub struct CompileArgs {
    #[arg(required_unless_present = "check")]
    pub run_id: Option<String>,
    #[arg(long, required_unless_present = "check")]
    pub finding: Option<String>,
    #[arg(short, long, requires = "run_id")]
    pub output: Option<PathBuf>,
    #[arg(long, value_name = "PROGRAM", conflicts_with = "run_id")]
    pub check: Option<PathBuf>,
}

#[derive(Debug, Args)]
pub struct WatchArgs {
    pub program: PathBuf,
    #[arg(long)]
    pub cron: Option<String>,
    #[arg(long, conflicts_with = "cron")]
    pub once: bool,
    /// Prints the calibration history and exits.
    #[arg(long, conflicts_with_all = ["cron", "once"])]
    pub ledger: bool,
}

#[derive(Debug, Subcommand)]
pub enum ClusterCommand {
    /// Start pairing and print a one-time join code.
    Init,
    Join {
        coordinator: String,
        #[arg(long)]
        code: String,
    },
    Status,
    #[command(subcommand)]
    Jaccl(JacclCommand),
}

/// Exit 5 when a check fails (FR-083).
#[derive(Debug, Subcommand)]
pub enum JacclCommand {
    /// Check cabling and RDMA, print the hostfile. `train --cluster jaccl` runs it too.
    Plan {
        /// Output of `mlx.distributed_config --over thunderbolt --backend jaccl --output <file>`.
        #[arg(long, value_name = "FILE")]
        hostfile: Option<PathBuf>,
    },
    /// Mode C: serve a model that fits no single node, for inference.
    Launch {
        #[arg(long)]
        model: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ProfileArg {
    Gate,
    /// Like `dev`, with a soak of 45 minutes, the first 15 of them as warm-up.
    Nightly,
    Dev,
    Smoke,
}

#[derive(Debug, Args)]
pub struct SuiteArgs {
    #[arg(long, value_enum, default_value_t = ProfileArg::Dev)]
    pub profile: ProfileArg,
    /// Continue an interrupted attempt from committed trials.
    #[arg(long)]
    pub resume: bool,
    /// Print token, time, disk and dollar ceilings, then exit.
    #[arg(long)]
    pub estimate: bool,
}

/// `bench b1` and `bench all`: the suite, plus the model of the swarm arms.
#[derive(Debug, Args)]
pub struct B1Args {
    #[command(flatten)]
    pub suite: SuiteArgs,
    /// Without `--endpoint` or a cloud preset, `b1` runs a scripted model (smoke and dev only).
    #[arg(long)]
    pub model: Option<String>,
    #[command(flatten)]
    pub backend: BackendArgs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum HalfArg {
    A,
    B,
}

/// `06` §7.
#[derive(Debug, Subcommand)]
pub enum BenchCommand {
    /// Fetch, verify and lock datasets, models and generator output.
    Lock,
    B1(B1Args),
    B2 {
        #[command(flatten)]
        suite: SuiteArgs,
        #[arg(long)]
        dataset: Option<String>,
        #[arg(long)]
        model: Option<String>,
    },
    B3 {
        #[command(flatten)]
        suite: SuiteArgs,
        #[arg(long, value_enum)]
        track: Option<HalfArg>,
    },
    B4(SuiteArgs),
    B5 {
        #[command(flatten)]
        suite: SuiteArgs,
        #[arg(long, value_enum)]
        part: Option<HalfArg>,
        #[arg(long, value_name = "FILE")]
        nodes: Option<PathBuf>,
    },
    /// Every suite this host class can run, in dependency order.
    All(B1Args),
    /// Model-free part of `b4`, used in CI.
    Systems {
        #[arg(long, value_enum, default_value_t = ProfileArg::Dev)]
        profile: ProfileArg,
    },
    /// Recompute a receipt's metrics from its raw trials.
    Verify {
        receipt: PathBuf,
    },
    /// Go or no-go over all receipts. Runs no benchmark.
    Gate {
        #[arg(long)]
        release: String,
    },
}
