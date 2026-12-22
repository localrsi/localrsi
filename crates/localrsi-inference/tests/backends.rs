//! FR-037 on every server that can switch adapters, and FR-039: the backends without a model.
#![allow(clippy::unwrap_used)]

mod common;

use std::{fs, sync::Arc, time::Duration};

use common::*;
use futures_util::StreamExt;
use localrsi_inference::{
    Script, ScriptEvent, ScriptedBackend, ScriptedFailure, adapter_hash, fake, replay,
};
use localrsi_types::{
    error::{Classify, ErrorClass, InferenceError},
    id::ContentHash,
    inference::*,
};
use safetensors::{Dtype, serialize, tensor::TensorView};
use serde_json::json;

/// Writes `adapters/<hash>/<name>` below `root`.
fn adapter(root: &std::path::Path, version: u64) -> LoraAdapterRef {
    let data = vec![version as u8; 4 * 16 * 8];
    let view = |shape: Vec<usize>| TensorView::new(Dtype::F32, shape, &data).unwrap();
    let tensors = [
        ("q.lora_A.weight", view(vec![8, 16])),
        ("q.lora_B.weight", view(vec![16, 8])),
    ];
    let bytes = serialize(tensors, None).unwrap();
    let hash = adapter_hash(&bytes);
    let path = format!("adapters/{hash}");
    fs::create_dir_all(root.join(&path)).unwrap();
    for name in ["adapters.safetensors", "adapter_model.safetensors"] {
        fs::write(root.join(&path).join(name), &bytes).unwrap();
    }
    LoraAdapterRef {
        schema_version: 1,
        adapter_hash: hash,
        version,
        base_model: "m".to_owned(),
        base_weights_hash: ContentHash([0; 32]),
        rank: 8,
        target_modules: vec!["q".to_owned()],
        size_bytes: bytes.len() as u64,
        path,
    }
}

fn with_adapter(n: u32, adapter: &LoraAdapterRef) -> CompletionRequest {
    let mut request = request(n);
    request.adapter = Some(adapter.clone());
    request
}

#[tokio::test]
async fn fr_037_new_requests_use_the_new_adapter_and_old_ones_finish() {
    let dir = tempfile::tempdir().unwrap();
    let (first, second) = (adapter(dir.path(), 1), adapter(dir.path(), 2));
    for kind in [Kind::Mlx, Kind::Llama, Kind::Vllm, Kind::Sglang] {
        let mut model = Model::new(kind);
        model.llama_adapters = json!([
            { "id": 0, "path": format!("adapters/{}/a.gguf", first.adapter_hash), "scale": 1.0 },
            { "id": 1, "path": format!("adapters/{}/a.gguf", second.adapter_hash), "scale": 0.0 },
        ]);
        let model = Arc::new(model);
        let url = serve_raw(model.clone()).await;
        let mut config = config();
        config.project_dir = dir.path().to_owned();
        let router = router(&model, &url, 4, config).await;

        let error = run(&router, with_adapter(1, &first)).await.unwrap_err();
        assert!(
            matches!(error, InferenceError::Adapter { .. }),
            "not loaded: {error}"
        );
        router.load_adapter(&first).await.unwrap();
        router.load_adapter(&first).await.unwrap();
        model.push(Reply::sse(vec![
            content("old "),
            Step::Wait(100),
            content("policy"),
            finish("stop"),
            done(),
        ]));
        let old = router.complete(with_adapter(2, &first)).await.unwrap();
        router.load_adapter(&second).await.unwrap();
        run(&router, with_adapter(3, &second)).await.unwrap();
        run(&router, request(4)).await.unwrap();

        // The unload waits for the stream that still uses the adapter.
        let (unloaded, old) = tokio::join!(router.unload_adapter(first.adapter_hash), async {
            tokio::time::sleep(Duration::from_millis(20)).await;
            assert_eq!(router.adapters().len(), 2);
            collect(old).await
        });
        unloaded.unwrap();
        assert_eq!(old.unwrap().text, "old policy", "{kind:?}");
        assert_eq!(router.adapters().len(), 1);
        assert!(run(&router, with_adapter(5, &first)).await.is_err());

        let bodies: Vec<_> = model
            .take_chats()
            .into_iter()
            .map(|chat| chat.body)
            .collect();
        let named = |body: &serde_json::Value| match kind {
            Kind::Mlx => body.get("adapters").cloned(),
            Kind::Llama => Some(body["lora"].clone()),
            _ => Some(body["model"].clone()),
        };
        let names: Vec<_> = bodies.iter().map(named).collect();
        assert_eq!(names.len(), 3);
        assert!(
            names[0] != names[1] && names[1] != names[2] && names[0] != names[2],
            "{names:?}"
        );
        if kind == Kind::Llama {
            // The base model turns both adapters off by name: the server applies them otherwise.
            assert_eq!(
                names[2],
                Some(json!([{"id":0,"scale":0.0},{"id":1,"scale":0.0}]))
            );
        }
        // The report says which policy wrote each turn.
        let tags: Vec<_> = router
            .recent_turns()
            .iter()
            .filter(|turn| turn.attempts > 0)
            .map(|turn| turn.adapter.map(|(_, version)| version))
            .collect();
        assert_eq!(tags, [Some(2), None, Some(1)], "in the order of their ends");
    }
}

#[tokio::test]
async fn fr_037_wrong_adapters_never_reach_the_server() {
    let dir = tempfile::tempdir().unwrap();
    let good = adapter(dir.path(), 1);
    let model = Arc::new(Model::new(Kind::Vllm));
    let url = serve_raw(model.clone()).await;
    let mut config = config();
    config.project_dir = dir.path().to_owned();
    let mut wanted = descriptor(Kind::Vllm, &url);
    wanted.weights_hash = Some(ContentHash([0; 32]));
    let router = localrsi_inference::Router::connect(wanted, options(4), config);
    let router = router.await.unwrap();
    model.seen.lock().unwrap().clear();
    let changes: [fn(&mut LoraAdapterRef); 6] = [
        |a| a.base_model = "other".to_owned(),
        |a| a.base_weights_hash.0[0] = 1,
        |a| a.version = 0,
        |a| a.adapter_hash.0[0] ^= 1,
        |a| a.path = "../adapters".to_owned(),
        |a| a.size_bytes -= 1,
    ];
    for change in changes {
        let mut bad = good.clone();
        change(&mut bad);
        let error = router.load_adapter(&bad).await.unwrap_err();
        assert!(matches!(error, InferenceError::Adapter { .. }), "{error}");
    }
    assert!(model.seen.lock().unwrap().is_empty());
    router.load_adapter(&good).await.unwrap();
    // The same file under another version is another policy for the trainer.
    let mut renamed = good.clone();
    renamed.version = 9;
    assert!(router.load_adapter(&renamed).await.is_err());
    assert!(run(&router, with_adapter(1, &renamed)).await.is_err());
}

#[tokio::test]
async fn fr_039_the_fake_depends_only_on_seed_and_step() {
    let text = async |seed, n| {
        let backend = fake(seed);
        let answer = run(&*backend, request(n)).await.unwrap();
        assert!(!answer.text.is_empty());
        format!("{answer:?}")
    };
    assert_eq!(text(1, 1).await, text(1, 1).await);
    assert_ne!(text(1, 1).await, text(1, 2).await);
    assert_ne!(text(1, 1).await, text(2, 1).await);
    let mut traced = request(1);
    traced.token_logprobs = true;
    assert!(!run(&*fake(1), traced).await.unwrap().tokens.is_empty());
}

#[tokio::test]
async fn fr_039_scripts_can_wait_fail_and_be_cancelled() {
    let backend = Arc::new(ScriptedBackend::with_slots(0, 2));
    backend.script(step(1), Script::text("mine"));
    backend.push(Script::text("first"));
    backend.push(Script::fail(ScriptedFailure::OutOfMemory));
    let usage = TokenUsage {
        prompt_tokens: 3,
        cached_prompt_tokens: 1,
        completion_tokens: 1,
    };
    let hanging = Script::text("a").then(ScriptEvent::Wait(Duration::from_secs(600)));
    backend.push(hanging.clone().finish(FinishReason::Length, usage));
    backend.push(hanging);

    assert_eq!(run(&*backend, request(2)).await.unwrap().text, "first");
    assert_eq!(run(&*backend, request(1)).await.unwrap().text, "mine");
    assert_eq!(backend.slots(), 2);
    let error = run(&*backend, request(3)).await.unwrap_err();
    assert_eq!(error.class(), ErrorClass::Transient);
    assert_eq!(backend.slots(), 1);

    let mut stream = backend.complete(request(4)).await.unwrap();
    assert!(stream.next().await.unwrap().is_ok());
    assert_eq!(backend.active(), 1);
    drop(stream);
    assert_eq!(backend.active(), 0);
    let mut late = request(5);
    late.deadline_ms = 30;
    let error = run(&*backend, late).await.unwrap_err();
    assert!(matches!(error, InferenceError::Deadline));
    let steps: Vec<_> = backend.seen().iter().map(|seen| seen.step_id).collect();
    assert_eq!(steps, [2, 1, 3, 4, 5].map(step));
}

#[tokio::test]
async fn fr_039_a_replay_serves_the_recorded_steps() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("transcripts.jsonl");
    let record = |n: u32, output: &str| {
        json!({ "record": "step", "step_id": step(n), "agent_id": "00", "turn": n,
            "visible_epoch": 1, "applied_epoch": 2, "output": output, "tool_deadline": false,
            "usage": { "prompt_tokens": 5120, "cached_prompt_tokens": 4608, "completion_tokens": n } })
        .to_string()
    };
    let header = json!({ "record": "header", "schema_version": 1, "run_id": "00", "seed": 7 });
    let lines = [
        header.to_string(),
        record(1, "erster Schritt é\n"),
        json!({ "record": "epoch", "epoch": 12, "turns": 32 }).to_string(),
        record(2, ""),
        json!({ "record": "stop", "agent_id": "00", "last_turn": 7, "reason": "rung_pruned" })
            .to_string(),
    ];
    fs::write(&path, lines.join("\n")).unwrap();
    let backend = replay(&path).unwrap();
    for (n, text) in [
        (2, ""),
        (1, "erster Schritt é\n"),
        (1, "erster Schritt é\n"),
    ] {
        let answer = run(&*backend, request(n)).await.unwrap();
        assert_eq!(
            (
                answer.text.as_str(),
                answer.end.unwrap().1.completion_tokens
            ),
            (text, n)
        );
    }
    // ARC-45: the first missing step is named, and a retry would not help.
    let error = run(&*backend, request(3)).await.unwrap_err();
    assert_eq!(error.class(), ErrorClass::Permanent);
    assert!(error.to_string().contains(&step(3).to_string()));

    for bad in [
        format!("{}\n{}", record(1, "a"), record(1, "b")),
        "{\"record\":\"step\"}".to_owned(),
        "junk".to_owned(),
        header
            .to_string()
            .replace("\"schema_version\":1", "\"schema_version\":2"),
    ] {
        fs::write(&path, bad).unwrap();
        assert!(replay(&path).is_err());
    }
    let error = replay(&dir.path().join("missing")).err().unwrap();
    assert!(!format!("{error:?}").contains(dir.path().to_str().unwrap()));
}
