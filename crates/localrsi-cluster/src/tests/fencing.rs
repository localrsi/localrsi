//! CP-140 to CP-146 over the network, with a clock that only the test moves.

use futures_util::StreamExt as _;
use localrsi_types::{
    cluster::RolloutPool as _,
    inference::{CompletionChunk, CompletionStream},
};
use proto::{LeaseVerdict, SubmitVerdict, coordinator_message::Message as Down};
use tonic::Code;

use super::{common::*, rig::*};
use crate::proto;

async fn text(mut stream: CompletionStream) -> String {
    let mut text = String::new();
    while let Some(chunk) = stream.next().await {
        if let CompletionChunk::Text { delta } = chunk.unwrap() {
            text.push_str(delta.get());
        }
    }
    text
}

#[tokio::test(flavor = "multi_thread")]
async fn a_slow_worker_is_fenced_after_expiry_and_its_result_is_never_applied() {
    let rig = Rig::new(TestClock::frozen()).await;
    let slow = rig.connect("slow").await;
    let backend = rig.coordinator.turn_backend(descriptor(), 7);
    let waiting = tokio::spawn(async move { backend.complete(request(1, None)).await.unwrap() });

    let old = slow.claim(1).await.remove(0);
    assert_eq!(old.task.as_ref().unwrap().lease_ms, 6_000);
    assert_eq!(token_of(&old).run_epoch, 7);
    let stream = waiting.await.unwrap();

    // Renewals carry it past the first expiry.
    for _ in 0..3 {
        rig.clock.advance(4_000);
        assert_eq!(slow.renew(&old).await, LeaseVerdict::Held);
    }
    // Then it falls silent. Both the lease and the node time out.
    rig.clock.advance(6_000);
    assert_eq!(slow.renew(&old).await, LeaseVerdict::Fenced);

    let fast = rig.connect("fast").await;
    let new = fast.claim(1).await.remove(0);
    assert_eq!(step_of(&new), step_of(&old));
    assert!(token_of(&new) > token_of(&old), "the fencing token grows");

    // Before and after the good result, from the old holder and with a stolen token.
    assert_eq!(slow.submit(&old, "stale").await, SubmitVerdict::Fenced);
    assert_eq!(slow.submit(&new, "stolen").await, SubmitVerdict::Fenced);
    assert_eq!(fast.submit(&new, "good").await, SubmitVerdict::Accepted);
    assert_eq!(fast.submit(&new, "good").await, SubmitVerdict::Duplicate);
    assert_eq!(fast.submit(&new, "other").await, SubmitVerdict::Fenced);
    assert_eq!(slow.submit(&old, "stale").await, SubmitVerdict::Fenced);
    assert_eq!(text(stream).await, "good");

    let stats = rig.coordinator.lease_stats();
    assert_eq!((stats.accepted, stats.duplicate, stats.fenced), (1, 1, 4));
    assert_eq!(stats.wasted_tokens, 12);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_dropped_stream_revokes_the_lease_on_the_worker() {
    let rig = Rig::new(TestClock::frozen()).await;
    let mut worker = rig.connect("mac-a").await;
    let backend = rig.coordinator.turn_backend(descriptor(), 1);
    let waiting = tokio::spawn({
        let backend = backend.clone();
        async move { backend.complete(request(1, None)).await.unwrap() }
    });
    let turn = worker.claim(1).await.remove(0);
    drop(waiting.await.unwrap());

    let cancel = loop {
        if let Some(Down::Cancel(cancel)) = worker.down.message().await.unwrap().unwrap().message {
            break cancel;
        }
    };
    assert_eq!(
        (cancel.step_id, cancel.token),
        (step_of(&turn).0.to_vec(), turn.token)
    );
    assert_eq!(worker.renew(&turn).await, LeaseVerdict::Fenced);
    assert_eq!(worker.submit(&turn, "late").await, SubmitVerdict::Fenced);

    // The scheduler may retry the step. It gets a new token, and the old one stays dead.
    let waiting = tokio::spawn(async move { backend.complete(request(1, None)).await.unwrap() });
    let retry = worker.claim(1).await.remove(0);
    assert!(token_of(&retry) > token_of(&turn));
    assert_eq!(worker.submit(&turn, "late").await, SubmitVerdict::Fenced);
    assert_eq!(worker.submit(&retry, "new").await, SubmitVerdict::Accepted);
    assert_eq!(text(waiting.await.unwrap()).await, "new");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_returned_turn_and_a_closed_session_free_the_turn_at_once() {
    let rig = Rig::new(TestClock::frozen()).await;
    let (a, b) = (rig.connect("mac-a").await, rig.connect("mac-b").await);
    let backend = rig.coordinator.turn_backend(descriptor(), 1);
    let waiting = tokio::spawn(async move { backend.complete(request(1, None)).await.unwrap() });

    let first = a.claim(1).await.remove(0);
    let leases = vec![held(&first)];
    a.client.revoke_lease(leases, "draining").await.unwrap();
    // The clock stands still, so only the return can have freed it.
    let second = b.claim(1).await.remove(0);
    assert!(token_of(&second) > token_of(&first));
    drop(b);
    let third = a.claim(1).await.remove(0);
    assert!(token_of(&third) > token_of(&second));
    assert_eq!(a.submit(&first, "x").await, SubmitVerdict::Fenced);
    assert_eq!(a.submit(&third, "done").await, SubmitVerdict::Accepted);
    assert_eq!(text(waiting.await.unwrap()).await, "done");
    assert_eq!(rig.coordinator.lease_stats().returned, 2);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_second_session_of_a_node_replaces_the_first() {
    let rig = Rig::new(TestClock::frozen()).await;
    let mut old = rig.connect("mac-a").await;
    let backend = rig.coordinator.turn_backend(descriptor(), 1);
    let waiting = tokio::spawn(async move { backend.complete(request(1, None)).await.unwrap() });
    let stale = old.claim(1).await.remove(0);

    let new = Manual::open(old.client.clone()).await.unwrap();
    while let Ok(Some(_)) = old.down.message().await {}
    let turn = new.claim(1).await.remove(0);
    assert_eq!(new.submit(&stale, "x").await, SubmitVerdict::Fenced);
    assert_eq!(new.submit(&turn, "ok").await, SubmitVerdict::Accepted);
    assert_eq!(text(waiting.await.unwrap()).await, "ok");
}

#[tokio::test(flavor = "multi_thread")]
async fn malformed_results_are_refused_and_leave_the_lease_open() {
    let rig = Rig::new(TestClock::frozen()).await;
    let worker = rig.connect("mac-a").await;
    let generating = async { rig.coordinator.generate(vec![task(1, 0)]).await };
    let checking = async {
        let turn = worker.claim(1).await.remove(0);
        assert!(turn.token_logprobs);
        let check = async |change: &dyn Fn(&mut proto::SubmitTurnResultRequest)| {
            let mut bad = result(&turn, "x");
            change(&mut bad);
            let status = worker.client.submit_turn_result(bad).await.unwrap_err();
            assert_eq!(status.code(), Code::InvalidArgument);
        };
        let output = |request: &mut proto::SubmitTurnResultRequest,
                      change: &dyn Fn(&mut proto::TurnOutput)| {
            if let Some(proto::submit_turn_result_request::Result::Output(output)) =
                &mut request.result
            {
                change(output);
            }
        };
        check(&|bad| bad.step_id = vec![1; 3]).await;
        check(&|bad| bad.token = None).await;
        check(&|bad| bad.content_hash = vec![0; 32]).await;
        check(&|bad| bad.result = None).await;
        check(&|bad| output(bad, &|output| output.finish = 0)).await;
        check(&|bad| output(bad, &|output| output.adapter_version = 1)).await;
        check(&|bad| output(bad, &|output| output.trace = None)).await;
        check(&|bad| {
            output(bad, &|output| {
                output.trace.as_mut().unwrap().prompt_tokens_hash = vec![0; 32];
            });
        })
        .await;
        check(&|bad| {
            output(bad, &|output| {
                output.trace.as_mut().unwrap().logprobs[0] = f32::NAN
            });
        })
        .await;
        assert_eq!(worker.renew(&turn).await, LeaseVerdict::Held);
        assert_eq!(worker.submit(&turn, "x").await, SubmitVerdict::Accepted);
    };
    let (batches, ()) = tokio::join!(generating, checking);
    assert_eq!(batches.unwrap().len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_node_gets_no_turn_before_it_answered_the_calibration() {
    use crate::proto::worker_message::Message as Up;
    let set = crate::CalibrationSet::new(vec![vec![1, 2, 3]], vec![vec![-1.0, -2.0]]).unwrap();
    let rig = Rig::new(TestClock::frozen()).await;
    // `with_calibration` takes the coordinator by value.
    rig.coordinator.hub.calibration.set(set).ok().unwrap();
    let mut worker = rig.connect("mac-a").await;
    let Some(Down::Calibration(asked)) = worker.down.message().await.unwrap().unwrap().message
    else {
        unreachable!("calibration comes first");
    };
    assert_eq!(asked.sequences[0].tokens, [1, 2, 3]);
    eventually("unknown drift", || {
        rig.coordinator.nodes()[0].state == localrsi_types::cluster::NodeState::Ready
    })
    .await;
    assert_eq!(rig.coordinator.nodes()[0].logprob_drift, None);

    let sequences = vec![proto::TokenLogprobs {
        logprobs: vec![-1.1, -2.1],
    }];
    let reply = proto::WorkerMessage {
        message: Some(Up::Calibration(proto::CalibrationReply { sequences })),
    };
    worker.up.send(reply).await.unwrap();
    eventually("measured drift", || {
        let drift = rig.coordinator.nodes()[0].logprob_drift;
        drift.is_some_and(|drift| (drift.get() - 0.1).abs() < 1e-6)
    })
    .await;
    let core = rig.coordinator.hub.core();
    assert!(core.nodes.values().all(crate::hub::NodeEntry::recompute));
}
