//! [`TrainerBackend`] over a Python worker.
//!
//! One worker process serves a whole job. Offline methods send their data with `Train`, one pass
//! per call. Online methods send `Train` once, to load model, adapter and optimizer, and then one
//! `TrainStep` per call.

use std::sync::Arc;

use async_trait::async_trait;
use futures_util::{StreamExt, stream};
use localrsi_types::{
    error::{SidecarError, TrainerError},
    id::TrainingJobId,
    num::FiniteF64,
    sidecar::{
        SidecarHost, SidecarItem, SidecarKind, SidecarReply, SidecarRequest, SidecarSession,
        SidecarSpec, SidecarStream,
    },
    specialize::{
        PreflightReport, TrainEvent, TrainMethod, TrainRequest, TrainStream, TrainerBackend,
        TrainingCheckpoint,
    },
};
use tokio::sync::{Mutex, mpsc};

use crate::{batch::training_data, preflight::shrink};

/// The first import of the ML libraries is slow (ARC-53).
const STARTUP_MS: u64 = 120_000;
const GRACE_MS: u64 = 10_000;
/// Longest gap between two replies: one accumulated step at the largest size.
const STEP_MS: u64 = 900_000;
/// TR-53.
const RESTARTS_MAX: u32 = 3;

struct Open {
    session: Box<dyn SidecarSession>,
    /// The online job that is loaded, with the step it has reached.
    job: Option<(TrainingJobId, u64)>,
}

#[derive(Clone)]
pub(crate) struct SidecarTrainer {
    host: Arc<dyn SidecarHost>,
    open: Arc<Mutex<Option<Open>>>,
}

/// `beta` for this step, for methods that are trained step by step.
fn online(method: &TrainMethod) -> Option<FiniteF64> {
    match method {
        TrainMethod::Grpo { grpo } | TrainMethod::SelfPlay { grpo, .. } => Some(grpo.kl_beta),
        TrainMethod::Rft | TrainMethod::Dpo { .. } | TrainMethod::Distill { .. } => None,
    }
}

/// Failures that a smaller micro-batch or a new process may cure.
fn restartable(error: &SidecarError) -> bool {
    match error {
        SidecarError::HeartbeatLost
        | SidecarError::Exited { .. }
        | SidecarError::MemoryCeiling { .. }
        | SidecarError::Deadline => true,
        SidecarError::Remote(report) => report.code == "trainer.out_of_memory",
        _ => false,
    }
}

fn protocol(reason: &str) -> SidecarError {
    SidecarError::Protocol {
        reason: reason.to_owned(),
    }
}

impl SidecarTrainer {
    pub fn new(host: Arc<dyn SidecarHost>) -> Self {
        Self {
            host,
            open: Arc::default(),
        }
    }

    fn spec(request: &TrainRequest) -> SidecarSpec {
        SidecarSpec {
            kind: if cfg!(target_os = "macos") {
                SidecarKind::RlvrMlx
            } else {
                SidecarKind::RlvrCuda
            },
            memory_limit_bytes: request.memory_limit_bytes,
            startup_timeout_ms: STARTUP_MS,
            shutdown_grace_ms: GRACE_MS,
            seed: request.seed,
        }
    }

    async fn session<'a>(
        &self,
        slot: &'a mut Option<Open>,
        request: &TrainRequest,
    ) -> Result<&'a mut Open, SidecarError> {
        match slot {
            Some(open) => Ok(open),
            None => {
                let session = self.host.open(Self::spec(request)).await?;
                Ok(slot.insert(Open { session, job: None }))
            }
        }
    }

    /// Starts one pass or one step and returns its replies.
    async fn start(
        &self,
        slot: &mut Option<Open>,
        request: &TrainRequest,
        resume: Option<&TrainingCheckpoint>,
    ) -> Result<SidecarStream, TrainerError> {
        let data = request
            .dataset_hash
            .and_then(training_data)
            .ok_or_else(|| TrainerError::Unsupported {
                capability: "training without a published dataset".to_owned(),
            })?;
        let step = resume.map_or(0, |c| c.step);
        let open = self.session(slot, request).await?;
        let train = |request: &TrainRequest| SidecarRequest::Train {
            train: Box::new(request.clone()),
            resume: resume.cloned().map(Box::new),
        };
        let Some(kl_beta) = online(&request.method) else {
            open.job = None;
            return Ok(open.session.call(train(request), data, STEP_MS).await?);
        };
        // A checkpoint other than the last one, after a stop or a change of role, is loaded anew.
        if open.job != Some((request.job_id, step)) {
            open.job = None;
            let mut replies = open.session.call(train(request), vec![], STEP_MS).await?;
            while let Some(item) = replies.next().await {
                match item? {
                    SidecarItem::Reply(SidecarReply::Done) => {
                        open.job = Some((request.job_id, step));
                    }
                    SidecarItem::Reply(SidecarReply::Failed { error }) => {
                        return Err(SidecarError::Remote(error).into());
                    }
                    _ => {}
                }
            }
            if open.job.is_none() {
                return Err(protocol("the worker did not finish loading").into());
            }
        }
        Ok(open
            .session
            .call(SidecarRequest::TrainStep { step, kl_beta }, data, STEP_MS)
            .await?)
    }

    /// Forwards events until the job ends. Restarts the worker with a smaller micro-batch after a
    /// crash, at most three times, from the last checkpoint.
    async fn run(
        self,
        mut request: TrainRequest,
        mut resume: Option<TrainingCheckpoint>,
        events: mpsc::Sender<Result<TrainEvent, TrainerError>>,
    ) {
        let mut slot = self.open.lock().await;
        let mut restarts = 0;
        loop {
            let error = match self.start(&mut slot, &request, resume.as_ref()).await {
                Ok(replies) => match forward(replies, &events, &mut resume).await {
                    Ok(()) => {
                        if let (Some(open), Some(last)) = (slot.as_mut(), &resume)
                            && online(&request.method).is_some()
                        {
                            open.job = Some((request.job_id, last.step));
                        }
                        return;
                    }
                    Err(error) => error,
                },
                Err(TrainerError::Sidecar(error)) => error,
                Err(error) => {
                    let _ = events.send(Err(error)).await;
                    return;
                }
            };
            // The process is in an unknown state. Dropping the session ends it.
            *slot = None;
            restarts += 1;
            let next = restartable(&error).then(|| shrink(&request)).flatten();
            let error = match next {
                Some(_) if restarts > RESTARTS_MAX => SidecarError::CrashLoop,
                Some(smaller) if !events.is_closed() => {
                    tracing::warn!(
                        restarts,
                        batch = smaller.hyper.batch_size,
                        "training worker restarted"
                    );
                    let reason = format!(
                        "the worker stopped; it restarts with a micro-batch of {}",
                        smaller.hyper.batch_size
                    );
                    if events
                        .send(Ok(TrainEvent::Throttled { reason }))
                        .await
                        .is_err()
                    {
                        return;
                    }
                    request = smaller;
                    continue;
                }
                _ => error,
            };
            let _ = events.send(Err(error.into())).await;
            return;
        }
    }
}

async fn forward(
    mut replies: SidecarStream,
    events: &mpsc::Sender<Result<TrainEvent, TrainerError>>,
    resume: &mut Option<TrainingCheckpoint>,
) -> Result<(), SidecarError> {
    let (mut finished, mut done) = (false, false);
    loop {
        let item = tokio::select! {
            item = replies.next() => item,
            // The caller dropped its stream: dropping ours cancels the job after its step.
            () = events.closed() => return Ok(()),
        };
        let Some(item) = item else { break };
        match item? {
            SidecarItem::Reply(SidecarReply::Train { event }) => {
                if finished {
                    return Err(protocol("an event followed the last one"));
                }
                if let TrainEvent::Checkpoint { checkpoint } | TrainEvent::Finished { checkpoint } =
                    event.as_ref()
                {
                    *resume = Some(checkpoint.as_ref().clone());
                }
                finished = matches!(*event, TrainEvent::Finished { .. });
                if events.send(Ok(*event)).await.is_err() {
                    return Ok(());
                }
            }
            SidecarItem::Reply(SidecarReply::Done) => done = true,
            SidecarItem::Reply(SidecarReply::Failed { error }) => {
                return Err(SidecarError::Remote(error));
            }
            SidecarItem::Reply(_) | SidecarItem::Batch(_) => {
                return Err(protocol("the worker answered another question"));
            }
        }
    }
    match (finished, done) {
        (true, true) => Ok(()),
        (false, _) => Err(protocol("the worker ended without a final checkpoint")),
        (true, false) => Err(protocol("the worker ended without `Done`")),
    }
}

#[async_trait]
impl TrainerBackend for SidecarTrainer {
    fn supports(&self, method: &TrainMethod) -> bool {
        match method {
            TrainMethod::Rft | TrainMethod::Dpo { .. } | TrainMethod::Distill { .. } => true,
            TrainMethod::Grpo { grpo } | TrainMethod::SelfPlay { grpo, .. } => grpo.group_size >= 4,
        }
    }

    async fn preflight(&self, request: &TrainRequest) -> Result<PreflightReport, TrainerError> {
        let mut slot = self.open.lock().await;
        let result = async {
            let open = self.session(&mut slot, request).await?;
            open.job = None;
            let call = SidecarRequest::Preflight {
                train: Box::new(request.clone()),
            };
            let mut replies = open.session.call(call, vec![], STEP_MS).await?;
            let mut found = None;
            while let Some(item) = replies.next().await {
                match item? {
                    SidecarItem::Reply(SidecarReply::Preflight { report }) => found = Some(report),
                    SidecarItem::Reply(SidecarReply::Failed { error }) => {
                        return Err(SidecarError::Remote(error));
                    }
                    _ => {}
                }
            }
            found.ok_or_else(|| protocol("the worker sent no preflight report"))
        }
        .await;
        result.map_err(|error| {
            *slot = None;
            match error {
                // The one step it tried did not fit: that is the answer, not a failure.
                SidecarError::MemoryCeiling { limit_bytes } => TrainerError::DoesNotFit {
                    needed_bytes: limit_bytes.saturating_add(1),
                    limit_bytes,
                },
                other => other.into(),
            }
        })
    }

    async fn train(
        &self,
        request: TrainRequest,
        resume: Option<TrainingCheckpoint>,
    ) -> Result<TrainStream, TrainerError> {
        if !self.supports(&request.method) {
            return Err(TrainerError::Unsupported {
                capability: "a group size below 4".to_owned(),
            });
        }
        let (sender, receiver) = mpsc::channel(16);
        tokio::spawn(self.clone().run(request, resume, sender));
        Ok(Box::pin(stream::unfold(receiver, |mut receiver| async {
            let event = receiver.recv().await?;
            Some((event, receiver))
        })))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        batch::publish,
        testing::{ScriptedHost, ScriptedTurn, checkpoint, train_request},
    };

    fn finished(step: u64) -> SidecarReply {
        SidecarReply::Train {
            event: Box::new(TrainEvent::Finished {
                checkpoint: Box::new(checkpoint(step)),
            }),
        }
    }

    async fn collect(
        trainer: &SidecarTrainer,
        request: TrainRequest,
        resume: Option<TrainingCheckpoint>,
    ) -> Vec<Result<TrainEvent, TrainerError>> {
        trainer
            .train(request, resume)
            .await
            .unwrap()
            .collect()
            .await
    }

    fn data() -> crate::batch::Published {
        publish(&[crate::batch::Row {
            id: [9; 16],
            group: 0,
            tokens: Default::default(),
            adapter_version: 0,
            chosen: None,
            scored: Some((0.0, 0.0)),
        }])
        .unwrap()
    }

    fn grpo() -> TrainMethod {
        crate::testing::grpo_method()
    }

    #[tokio::test]
    async fn online_jobs_load_once_and_then_step() {
        let host = Arc::new(ScriptedHost::new(vec![
            ScriptedTurn::Replies(vec![SidecarReply::Done]),
            ScriptedTurn::Replies(vec![finished(1), SidecarReply::Done]),
            ScriptedTurn::Replies(vec![finished(2), SidecarReply::Done]),
        ]));
        let trainer = SidecarTrainer::new(host.clone());
        let guard = data();
        let mut request = train_request(grpo());
        request.dataset_hash = Some(guard.hash);
        assert_eq!(collect(&trainer, request.clone(), None).await.len(), 1);
        assert_eq!(
            collect(&trainer, request, Some(checkpoint(1))).await.len(),
            1
        );
        assert_eq!(
            host.seen(),
            ["open", "train", "train_step 0", "train_step 1"]
        );
    }

    /// TR-53: half the micro-batch, twice the accumulation, from the last checkpoint.
    #[tokio::test]
    async fn tr53_a_crash_restarts_with_a_smaller_batch() {
        let checkpointed = SidecarReply::Train {
            event: Box::new(TrainEvent::Checkpoint {
                checkpoint: Box::new(checkpoint(5)),
            }),
        };
        let host = Arc::new(ScriptedHost::new(vec![
            ScriptedTurn::Crash(
                vec![checkpointed],
                SidecarError::Exited { status: Some(137) },
            ),
            ScriptedTurn::Replies(vec![finished(9), SidecarReply::Done]),
        ]));
        let trainer = SidecarTrainer::new(host.clone());
        let guard = data();
        let mut request = train_request(TrainMethod::Rft);
        request.dataset_hash = Some(guard.hash);
        request.hyper.batch_size = 4;
        let events = collect(&trainer, request, None).await;
        assert!(matches!(events[1], Ok(TrainEvent::Throttled { .. })));
        assert!(matches!(events[2], Ok(TrainEvent::Finished { .. })));
        let second = host.requests().pop().unwrap();
        let SidecarRequest::Train { train, resume } = second else {
            panic!("{second:?}")
        };
        assert_eq!(
            (train.hyper.batch_size, train.hyper.gradient_accumulation),
            (2, 2)
        );
        assert_eq!(resume.unwrap().step, 5);
        assert_eq!(host.seen(), ["open", "train", "open", "train"]);
    }

    #[tokio::test]
    async fn tr53_gives_up_after_three_restarts() {
        let crash = || ScriptedTurn::Crash(vec![], SidecarError::HeartbeatLost);
        let host = Arc::new(ScriptedHost::new((0..9).map(|_| crash()).collect()));
        let trainer = SidecarTrainer::new(host.clone());
        let guard = data();
        let mut request = train_request(TrainMethod::Rft);
        request.dataset_hash = Some(guard.hash);
        request.hyper.batch_size = 64;
        let events = collect(&trainer, request, None).await;
        assert!(matches!(
            events.last(),
            Some(Err(TrainerError::Sidecar(SidecarError::CrashLoop)))
        ));
        assert_eq!(host.requests().len(), 4);
    }

    #[tokio::test]
    async fn an_incomplete_answer_is_an_error() {
        for replies in [
            vec![],
            vec![SidecarReply::Done],
            vec![finished(1)],
            vec![finished(1), finished(2)],
        ] {
            let host = Arc::new(ScriptedHost::new(vec![ScriptedTurn::Replies(replies)]));
            let guard = data();
            let mut request = train_request(TrainMethod::Rft);
            request.dataset_hash = Some(guard.hash);
            let events = collect(&SidecarTrainer::new(host), request, None).await;
            assert!(matches!(events.last(), Some(Err(_))));
        }
        let host = Arc::new(ScriptedHost::new(vec![]));
        let events = collect(
            &SidecarTrainer::new(host),
            train_request(TrainMethod::Rft),
            None,
        )
        .await;
        assert!(matches!(
            events[..],
            [Err(TrainerError::Unsupported { .. })]
        ));
    }

    #[tokio::test]
    async fn fr069_out_of_memory_in_preflight_means_it_does_not_fit() {
        let host = Arc::new(ScriptedHost::new(vec![ScriptedTurn::Crash(
            vec![],
            SidecarError::MemoryCeiling { limit_bytes: 100 },
        )]));
        let error = SidecarTrainer::new(host)
            .preflight(&train_request(TrainMethod::Rft))
            .await
            .unwrap_err();
        assert_eq!(crate::preflight::exit_code(&error.into()), 5);
    }

    /// `workers/fixtures/wire.json` holds messages of real workers. Each must decode with the
    /// frozen types and encode to the same JSON, so no field is unknown, lost or renamed.
    #[test]
    fn arc51_the_python_workers_speak_the_contract() {
        fn check<T: serde::de::DeserializeOwned + serde::Serialize>(value: &serde_json::Value) {
            let read: T =
                serde_json::from_value(value.clone()).unwrap_or_else(|e| panic!("{e}: {value}"));
            assert_eq!(&serde_json::to_value(&read).unwrap(), value);
        }
        let text = include_str!("../../../workers/fixtures/wire.json");
        let wire: serde_json::Value = serde_json::from_str(text).unwrap();
        let list = |name: &str| wire[name].as_array().unwrap().clone();
        assert!(list("requests").len() >= 9 && list("replies").len() >= 16);
        list("requests").iter().for_each(check::<SidecarRequest>);
        list("replies").iter().for_each(check::<SidecarReply>);
        list("hellos")
            .iter()
            .for_each(check::<localrsi_types::sidecar::SidecarHello>);
        check::<localrsi_types::sidecar::SidecarHeartbeat>(&wire["heartbeat"]);
    }
}
