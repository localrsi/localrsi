//! The optional MIPROv2 mode of Tier 0 (`05` section 10.2): demonstrations and proposed
//! instructions, combined by a tree-structured Parzen estimator over discrete choices.

use std::collections::BTreeSet;

use localrsi_types::error::SwarmError;
use tokio_util::sync::CancellationToken;

use crate::{
    env::Prompts,
    gepa::{Candidate, Evaluate, Evolved, Search, choose, clean, measure},
    math::{Random, mean},
};

const INSTRUCTIONS: usize = 10;
const DEMONSTRATIONS: usize = 4;
const DEMONSTRATION_SCORE: f64 = 0.6;
const MINIBATCH: usize = 25;
const FULL_EVERY: usize = 10;
/// Share of trials that count as good.
const GOOD: f64 = 0.25;
const DRAWS: usize = 24;

/// One past trial: a choice per dimension, and its score.
type Past = (Vec<usize>, f64);

/// The next point. `sizes[d]` is the number of choices of dimension `d`.
///
/// `l(x)` are smoothed counts of the best quarter, `g(x)` of the rest. Candidates are drawn from
/// `l`, and the one with the largest `l(x) / g(x)` is taken.
fn suggest(past: &[Past], sizes: &[usize], random: &mut Random) -> Vec<usize> {
    if past.len() < 4 {
        return sizes.iter().map(|n| random.below(*n)).collect();
    }
    let mut order: Vec<&Past> = past.iter().collect();
    order.sort_by(|a, b| b.1.total_cmp(&a.1));
    let cut = ((past.len() as f64 * GOOD).ceil() as usize).max(1);
    let (good, rest) = order.split_at(cut);
    let density = |set: &[&Past], d: usize| -> Vec<f64> {
        let mut counts = vec![1.0; sizes[d]];
        for (point, _) in set {
            counts[point[d]] += 1.0;
        }
        let total: f64 = counts.iter().sum();
        counts.into_iter().map(|c| c / total).collect()
    };
    let l: Vec<Vec<f64>> = (0..sizes.len()).map(|d| density(good, d)).collect();
    let g: Vec<Vec<f64>> = (0..sizes.len()).map(|d| density(rest, d)).collect();
    let mut best = (f64::NEG_INFINITY, vec![0; sizes.len()]);
    for _ in 0..DRAWS {
        let point: Vec<usize> = l.iter().map(|p| random.weighted(p).unwrap_or(0)).collect();
        let gain = point
            .iter()
            .enumerate()
            .map(|(d, c)| (l[d][*c] / g[d][*c]).ln())
            .sum();
        if gain > best.0 {
            best = (gain, point);
        }
    }
    best.1
}

pub(crate) async fn optimize(
    judge: &dyn Evaluate,
    search: &Search<'_>,
    cancel: &CancellationToken,
) -> Result<Evolved, SwarmError> {
    let mut random = Random::new("localrsi.mipro.v1", &[&search.seed.to_le_bytes()]);
    let seed = search.seed_prompts.clone();
    let first = measure(judge, search, seed.clone(), BTreeSet::new(), 0).await?;
    let mut rollouts = search.pareto.len() as u32;
    let mut candidates: Vec<Candidate> = vec![first];

    // 1. Demonstrations: evidence of tasks that went well.
    let sample: Vec<usize> = search.feedback.iter().copied().take(MINIBATCH).collect();
    let trials = judge.trials(&seed, &sample, "mipro bootstrap").await?;
    rollouts += sample.len() as u32;
    let demonstrations: Vec<String> = trials
        .iter()
        .filter(|t| t.score >= DEMONSTRATION_SCORE)
        .take(DEMONSTRATIONS)
        .map(|t| format!("\nExample of good work: {}", t.evidence))
        .collect();

    // 2. Instructions. Choice 0 is the seed text.
    let mut texts: Vec<Vec<String>> = vec![];
    for module in search.modules {
        let old = module.of(&seed).to_owned();
        let mut options = vec![old.clone()];
        for i in 0..INSTRUCTIONS {
            let request = format!(
                "Rewrite one part of the instructions of a data analysis agent, variant {}. \
                 Current text of the part `{module:?}`:\n<<<\n{old}\n>>>\n\nHow a task went:\n{}\n\n\
                 Answer with the new text only, at most 1,000 words.",
                i + 1,
                trials
                    .get(i % trials.len().max(1))
                    .map_or("", |t| t.evidence.get().as_str())
            );
            let answer = judge
                .write(&request, &format!("mipro {module:?} {i}"))
                .await?;
            options.extend(clean(&answer, &old).filter(|text| !options.contains(text)));
        }
        texts.push(options);
    }

    // 3. Which instruction and how many demonstrations, per module.
    let sizes: Vec<usize> = texts
        .iter()
        .flat_map(|t| [t.len(), demonstrations.len() + 1])
        .collect();
    let build = |point: &[usize]| -> Prompts {
        let mut prompts = seed.clone();
        for ((module, options), choice) in search.modules.iter().zip(&texts).zip(point.chunks(2)) {
            module.set(
                &mut prompts,
                options[choice[0]].clone() + &demonstrations[..choice[1]].concat(),
            );
        }
        prompts
    };
    let small = MINIBATCH.min(search.pareto.len());
    let (mut past, mut full, mut trial) = (Vec::<Past>::new(), BTreeSet::new(), 0usize);
    while rollouts + small as u32 + search.pareto.len() as u32 <= search.max_rollouts {
        if cancel.is_cancelled() {
            return Err(SwarmError::Cancelled);
        }
        trial += 1;
        let point = suggest(&past, &sizes, &mut random);
        let mut tasks = search.pareto.to_vec();
        random.shuffle(&mut tasks);
        tasks.truncate(small);
        let scores = judge
            .trials(&build(&point), &tasks, &format!("mipro {trial}"))
            .await?;
        rollouts += small as u32;
        let score = mean(&scores.iter().map(|t| t.score).collect::<Vec<_>>()).unwrap_or(0.0);
        past.push((point, score));
        if trial.is_multiple_of(FULL_EVERY) {
            // Minibatches are noisy: the point with the best average is measured on every task.
            let average = |p: &Vec<usize>| {
                mean(
                    &past
                        .iter()
                        .filter(|x| x.0 == *p)
                        .map(|x| x.1)
                        .collect::<Vec<_>>(),
                )
            };
            let next = past
                .iter()
                .map(|x| &x.0)
                .filter(|p| !full.contains(*p))
                .max_by(|a, b| {
                    average(a)
                        .unwrap_or(0.0)
                        .total_cmp(&average(b).unwrap_or(0.0))
                })
                .cloned();
            let Some(next) = next else { break };
            candidates.push(
                measure(
                    judge,
                    search,
                    build(&next),
                    BTreeSet::new(),
                    2_000_000 + trial,
                )
                .await?,
            );
            rollouts += search.pareto.len() as u32;
            full.insert(next);
        }
    }
    Ok(Evolved {
        best: choose(&candidates),
        candidates,
        rollouts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gepa::tests::{Rules, search};

    #[test]
    fn tpe_beats_random_search_on_a_separable_space() {
        let sizes = [11, 5, 11, 5];
        let score = |p: &[usize]| {
            p.iter()
                .zip([7, 2, 3, 4])
                .map(|(c, best)| f64::from(u8::from(*c == best)))
                .sum::<f64>()
        };
        let run = |guided: bool, seed: u64| {
            let mut random = Random::new("test", &[&seed.to_le_bytes()]);
            let mut past: Vec<Past> = vec![];
            for _ in 0..60 {
                let p = if guided {
                    suggest(&past, &sizes, &mut random)
                } else {
                    suggest(&[], &sizes, &mut random)
                };
                past.push((p.clone(), score(&p)));
            }
            past.iter().map(|p| p.1).fold(0.0, f64::max)
        };
        let total = |guided| (0..30).map(|s| run(guided, s)).sum::<f64>();
        assert!(
            total(true) > total(false) + 10.0,
            "{} against {}",
            total(true),
            total(false)
        );
    }

    #[tokio::test]
    async fn finds_a_better_prompt_within_budget() {
        let (feedback, pareto): (Vec<usize>, Vec<usize>) =
            ((0..30).collect(), (100..120).collect());
        let out = optimize(
            &Rules::default(),
            &search(&feedback, &pareto, 600),
            &CancellationToken::new(),
        )
        .await
        .unwrap();
        assert!(out.rollouts <= 600);
        assert!(out.candidates[out.best].score() > out.candidates[0].score());
    }
}
