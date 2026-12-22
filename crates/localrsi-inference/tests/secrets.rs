//! FR-030: what errors, logs and reports may say.
//!
//! One test in its own process. `tracing` caches for the whole process whether anybody listens,
//! so tests on other threads could turn the capture off.
#![allow(clippy::unwrap_used)]

mod common;

use std::{
    fmt::{Debug, Write as _},
    sync::{Arc, Mutex},
};

use common::*;
use localrsi_inference::{ApiKey, ConnectOptions, Router};
use localrsi_types::{error::InferenceError, inference::EgressClass};
use serde_json::json;
use tracing::{
    Event, Metadata, Subscriber,
    field::{Field, Visit},
    span,
};

/// No redaction pattern matches this one.
const KEY: &str = "zq81plainlookingkey77";

/// Everything the error can print, causes included.
fn all_text(error: &InferenceError) -> String {
    let mut text = format!("{error} {error:?}");
    let mut source = std::error::Error::source(error);
    while let Some(cause) = source {
        write!(text, " {cause} {cause:?}").unwrap();
        source = cause.source();
    }
    text
}

#[derive(Clone, Default)]
struct Log(Arc<Mutex<String>>);

impl Visit for Log {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        writeln!(self.0.lock().unwrap(), "{field}={value:?}").unwrap();
    }
}

impl Subscriber for Log {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, attributes: &span::Attributes<'_>) -> span::Id {
        attributes.record(&mut self.clone());
        span::Id::from_u64(1)
    }
    fn record(&self, _: &span::Id, values: &span::Record<'_>) {
        values.record(&mut self.clone());
    }
    fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}
    fn event(&self, event: &Event<'_>) {
        event.record(&mut self.clone());
    }
    fn enter(&self, _: &span::Id) {}
    fn exit(&self, _: &span::Id) {}
}

#[tokio::test]
async fn fr_030_no_key_and_no_secret_in_errors_or_logs() {
    let log = Log::default();
    // The test runtime has one thread, so this covers all of its tasks.
    let _guard = tracing::subscriber::set_default(log.clone());
    let model = Arc::new(Model::new(Kind::Llama));
    let url = serve_raw(model.clone()).await;
    let keyed = ConnectOptions {
        egress: EgressClass::None,
        api_key: Some(ApiKey::new(KEY.to_owned())),
        ..options(4)
    };
    let router = Router::connect(descriptor(Kind::Llama, &url), keyed, config());
    let router = router.await.unwrap();
    let echo = format!(
        "Authorization: Bearer {KEY} was refused; password=hunter2hunter2; \
        key {} is masked; postgres://u:hunter2hunter2@db/x",
        &KEY[..10]
    );
    let object = json!({ "error": { "message": echo } });
    let replies = [
        Reply::json(401, &object),
        Reply::json(400, &json!({ "error": echo })),
        Reply::json(500, &object),
        Reply {
            delay_ms: 0,
            status: 403,
            headers: vec![("content-type", "text/html".to_owned())],
            steps: vec![Step::Send(echo.clone().into_bytes())],
        },
        Reply::sse(vec![content("a"), frame(&object)]),
        Reply::sse(vec![Step::Send(
            format!("event: error\ndata: {object}\n\n").into_bytes(),
        )]),
        Reply::sse(vec![
            Step::Send(format!("data: {{ {echo}\n\n").into_bytes());
            5
        ]),
        Reply::json(
            400,
            &json!({ "error": { "message": format!("{KEY}{KEY}") } }),
        ),
    ];
    let count = replies.len();
    for (n, reply) in replies.into_iter().enumerate() {
        model.push(reply);
        let error = run(&router, request(n as u32)).await.unwrap_err();
        let text = all_text(&error);
        for secret in [KEY, &KEY[..8], "hunter2"] {
            assert!(!text.contains(secret), "{n}: {text}");
        }
    }
    assert_eq!(router.recent_turns().len(), count);
    let reports = format!("{:?}", router.recent_turns());
    let log = log.0.lock().unwrap().clone();
    assert!(
        log.contains("connected") && log.contains("turn ended"),
        "{log}"
    );
    for secret in [&KEY[..8], "hunter2", "How many orders"] {
        assert!(
            !log.contains(secret) && !reports.contains(secret),
            "{secret}"
        );
    }
    assert!(!format!("{:?}", ApiKey::new(KEY.to_owned())).contains("zq81"));
}
