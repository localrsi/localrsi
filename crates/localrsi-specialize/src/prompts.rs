//! `localrsi train --tier 0`: the search of [`crate::gepa`] on the training databases.
//!
//! `TrainMethod` has no variant for Tier 0, because nothing is trained, so this is an entry point
//! of its own.

use async_trait::async_trait;
use localrsi_types::{
    error::{SwarmError, TrainerError},
    id::{ContentHash, TrainingJobId},
    inference::{ChatMessage, ChatRole},
    num::FiniteF64,
    redact::Redacted,
    verify::TrajectoryDecision,
};
use tokio_util::sync::CancellationToken;

use crate::{
    TrainDeps,
    adapter::{blocking, write_atomic},
    env::{Game, Prompts, Seats, Task, default_policy},
    gepa::{
        DEFAULT_ROLLOUTS, Evaluate, PromptFile, PromptModule, Search, Trial, evolve, front_entries,
    },
    math::{Random, finite, insufficient, mean},
    mipro::optimize,
    receipt::corrupt,
    train::{Curriculum, Table, serve},
};

/// Held-out tasks that report the final score.
const REPORT_TASKS: usize = 40;
const SELECTION_TASKS: usize = 30;
const REFLECTION_TOKENS: u32 = 2_048;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PromptOptimizer {
    #[default]
    Gepa,
    /// `prompt_optimizer = "mipro"` under `[train]`.
    Mipro,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptRequest {
    pub base_model: String,
    pub seed: u64,
    pub max_rollouts: u32,
    pub optimizer: PromptOptimizer,
}

impl PromptRequest {
    #[must_use]
    pub fn new(base_model: String, seed: u64) -> Self {
        Self {
            base_model,
            seed,
            max_rollouts: DEFAULT_ROLLOUTS,
            optimizer: PromptOptimizer::Gepa,
        }
    }
}

struct Agents<'a> {
    table: Table<'a>,
    tasks: Vec<Task>,
    adapter_version: u64,
}

#[async_trait]
impl Evaluate for Agents<'_> {
    async fn trials(
        &self,
        prompts: &Prompts,
        tasks: &[usize],
        name: &str,
    ) -> Result<Vec<Trial>, SwarmError> {
        let games = tasks
            .iter()
            .filter_map(|i| self.tasks.get(*i))
            .map(|task| Game {
                task: task.clone(),
                copy: 0,
                // The Skeptic plays too: its instructions are one of the modules.
                seats: Seats {
                    investigator: self.adapter_version,
                    skeptic: Some(self.adapter_version),
                },
            })
            .collect();
        let (played, _) = self
            .table
            .play(prompts, name, 0, 0, FiniteF64::ZERO, games)
            .await?;
        Ok(played
            .into_iter()
            .map(|p| {
                let t = &p.investigator;
                let claimed = matches!(t.outcome.decision, TrajectoryDecision::Claimed { .. });
                Trial {
                    score: t.total(),
                    tokens: t.row.tokens.len() as u32,
                    survived: !claimed || t.reward.r_skeptic.get() == 1.0,
                    evidence: p.evidence,
                }
            })
            .collect())
    }

    async fn write(&self, request: &str, name: &str) -> Result<String, SwarmError> {
        let messages = vec![ChatMessage {
            role: ChatRole::User,
            content: Redacted::text(&*self.table.arena.redactor, request),
            tool_call_id: None,
        }];
        self.table
            .arena
            .write(self.adapter_version, messages, name, REFLECTION_TOKENS)
            .await
    }
}

/// Evolves the four prompt modules and writes `prompts/<hash>.json` in the project (FR-070).
/// Rewards come from Fit rows, inner holdouts and planted truth. The Vault stays closed.
pub async fn evolve_prompts(
    request: PromptRequest,
    deps: &TrainDeps,
    cancel: CancellationToken,
) -> Result<(ContentHash, PromptFile), SwarmError> {
    let mut curriculum =
        Curriculum::new(deps, request.seed, 1, 1, &std::collections::BTreeSet::new())?;
    let job = TrainingJobId::derive(&[
        b"tier 0",
        request.base_model.as_bytes(),
        &request.seed.to_le_bytes(),
    ]);
    // Feedback, selection and report tasks are disjoint, and the last are on other databases.
    let mut tasks: Vec<Task> = curriculum
        .training()
        .chain(&curriculum.validation)
        .cloned()
        .collect();
    Random::new("localrsi.prompt_tasks.v1", &[&request.seed.to_le_bytes()]).shuffle(&mut tasks);
    let selection = SELECTION_TASKS.min(tasks.len() / 2);
    if selection == 0 {
        return Err(insufficient(
            "prompt evolution: tasks",
            2,
            tasks.len() as u64,
        ));
    }
    let end = tasks.len();
    let mut reported = std::mem::take(&mut curriculum.held_out);
    Random::new("localrsi.prompt_report.v1", &[&request.seed.to_le_bytes()]).shuffle(&mut reported);
    reported.truncate(REPORT_TASKS);
    tasks.extend(reported);
    let (pareto, feedback): (Vec<usize>, Vec<usize>) =
        ((0..selection).collect(), (selection..end).collect());
    let report: Vec<usize> = (end..tasks.len()).collect();

    let active = deps.project.active_adapter(&request.base_model).await?;
    let adapter_version = serve(&*deps.rollouts, job, active.as_ref(), 1).await?;
    let table = Table::new(
        deps,
        job,
        &request.base_model,
        request.seed,
        curriculum,
        default_policy()?,
    )
    .await?;
    let agents = Agents {
        table,
        tasks,
        adapter_version,
    };
    let seed_prompts = deps.context.prompts.clone();
    let search = Search {
        seed_prompts: seed_prompts.clone(),
        modules: &[
            PromptModule::System,
            PromptModule::SqlGuidance,
            PromptModule::ClaimFormat,
            PromptModule::Skeptic,
        ],
        feedback: &feedback,
        pareto: &pareto,
        max_rollouts: request.max_rollouts,
        seed: request.seed,
    };
    let evolved = match request.optimizer {
        PromptOptimizer::Gepa => evolve(&agents, &search, &cancel).await?,
        PromptOptimizer::Mipro => optimize(&agents, &search, &cancel).await?,
    };
    let best = &evolved.candidates[evolved.best];
    let score = |trials: Vec<Trial>| {
        finite(mean(&trials.iter().map(|t| t.score).collect::<Vec<_>>()).unwrap_or(0.0))
    };
    let file = PromptFile {
        schema_version: 1,
        base_model: request.base_model.clone(),
        adapter: active.map(|a| a.adapter_hash),
        seed: request.seed,
        prompts: best.prompts.clone(),
        selection_score: finite(best.score())?,
        reported_score: score(agents.trials(&best.prompts, &report, "report best").await?)?,
        reported_seed_score: score(agents.trials(&seed_prompts, &report, "report seed").await?)?,
        reported_tasks: report.len() as u64,
        rollouts: u64::from(evolved.rollouts),
        frontier: front_entries(&evolved.candidates)?,
    };
    let bytes = serde_json::to_vec_pretty(&file).map_err(corrupt)?;
    let hash = ContentHash::of_parts("localrsi.prompt_file.v1", &[&bytes]);
    let path = deps
        .context
        .project_dir
        .join("prompts")
        .join(format!("{hash}.json"));
    blocking(move || write_atomic(&path, &bytes)).await?;
    Ok((hash, file))
}

/// Reads a prompt file and checks that its content still has the hash it is named after.
pub fn read_prompts(
    project_dir: &std::path::Path,
    hash: ContentHash,
) -> Result<PromptFile, SwarmError> {
    let bad = |reason: &str| {
        SwarmError::from(TrainerError::Checkpoint {
            reason: reason.to_owned(),
        })
    };
    let bytes = std::fs::read(project_dir.join("prompts").join(format!("{hash}.json")))
        .map_err(|e| bad(&format!("read the prompt file: {}", e.kind())))?;
    if ContentHash::of_parts("localrsi.prompt_file.v1", &[&bytes]) != hash {
        return Err(bad("the prompt file was changed"));
    }
    serde_json::from_slice(&bytes).map_err(corrupt)
}
