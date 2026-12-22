//! Messages between the parent and a worker.
//!
//! A message is a `u32` length, little endian, a JSON header of that length, and as many bytes of
//! an Arrow IPC stream as the header says. Neither side reads more than it expects.

use bytes::Bytes;
use localrsi_types::{
    error::SandboxLimitKind,
    sandbox::{SandboxLimits, TransformColumn},
    time::UnixMillis,
};
use serde_json::{Value, json};

/// The largest source with its columns stays far below this.
pub(crate) const MAX_HEADER: u32 = 1 << 20;

/// Exit code of the allocator when the hard memory limit is reached (`monty-alloc`).
pub(crate) const OOM_EXIT_CODE: i32 = monty_types::OOM_EXIT_CODE;

/// Exception messages are cut here before they leave the worker, and again after redaction.
pub(crate) const MAX_MESSAGE: usize = 4 * 1024;

/// What a program can observe besides its input (SBX-11).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Surroundings {
    pub(crate) now: UnixMillis,
    pub(crate) seed: [u8; 32],
}

pub(crate) enum Task {
    /// Compiles the program.
    Check,
    /// Calls `transform` with the columns of the payload.
    Transform {
        inputs: Vec<TransformColumn>,
        outputs: Vec<TransformColumn>,
        rows: usize,
        surroundings: Surroundings,
        /// SBX-13: messages stay in the worker.
        quiet: bool,
    },
    /// Phase 3B: returns the value of the last expression as Python prints it.
    Evaluate,
    /// Phase 3B: ends the process as an allocator failure would.
    Abort,
}

pub(crate) struct Job {
    pub(crate) task: Task,
    pub(crate) source: String,
    pub(crate) limits: SandboxLimits,
    pub(crate) payload: Bytes,
}

impl Job {
    pub(crate) fn header(&self) -> Vec<u8> {
        let mut header = json!({
            "source": self.source,
            "limits": self.limits,
            "payload": self.payload.len(),
        });
        header["task"] = match &self.task {
            Task::Check => "check".into(),
            Task::Evaluate => "evaluate".into(),
            Task::Abort => "abort".into(),
            Task::Transform {
                inputs,
                outputs,
                rows,
                surroundings,
                quiet,
            } => json!({
                "inputs": inputs,
                "outputs": outputs,
                "rows": rows,
                "now": surroundings.now.0,
                "seed": surroundings.seed,
                "quiet": quiet,
            }),
        };
        header.to_string().into_bytes()
    }

    /// The job without its payload, and the length of the payload.
    pub(crate) fn decode(header: &[u8]) -> Option<(Self, u64)> {
        let mut header: Value = serde_json::from_slice(header).ok()?;
        let mut task = header.get_mut("task")?.take();
        let task = match task.as_str() {
            Some("check") => Task::Check,
            Some("evaluate") => Task::Evaluate,
            Some("abort") => Task::Abort,
            Some(_) => return None,
            None => {
                let mut take = |key: &str| task.get_mut(key).map(Value::take);
                Task::Transform {
                    inputs: serde_json::from_value(take("inputs")?).ok()?,
                    outputs: serde_json::from_value(take("outputs")?).ok()?,
                    rows: serde_json::from_value(take("rows")?).ok()?,
                    surroundings: Surroundings {
                        now: UnixMillis(take("now")?.as_i64()?),
                        seed: serde_json::from_value(take("seed")?).ok()?,
                    },
                    quiet: take("quiet")?.as_bool()?,
                }
            }
        };
        let payload = header.get("payload")?.as_u64()?;
        let job = Self {
            task,
            source: serde_json::from_value(header.get_mut("source")?.take()).ok()?,
            limits: serde_json::from_value(header.get_mut("limits")?.take()).ok()?,
            payload: Bytes::new(),
        };
        Some((job, payload))
    }
}

/// What a worker answers.
#[derive(Debug, PartialEq)]
pub(crate) enum Reply {
    /// The first message of a worker: its memory limit was tested and holds.
    Ready,
    /// The first message of a worker without a memory limit (SBX-03).
    Unlimited,
    Done,
    Value(String),
    /// Followed by an Arrow stream.
    Table(Bytes),
    Limit(SandboxLimitKind),
    Syntax(String),
    Raised {
        exception: String,
        message: String,
    },
    HostCall(String),
    /// The input does not fit its declaration.
    Input(String),
    /// The output does not fit its declaration.
    Output(String),
}

impl Reply {
    pub(crate) fn header(&self) -> Vec<u8> {
        match self {
            Self::Ready => json!({ "ready": true }),
            Self::Unlimited => json!({ "ready": false }),
            Self::Done => json!({ "done": true }),
            Self::Value(text) => json!({ "value": text }),
            Self::Table(bytes) => json!({ "table": bytes.len() }),
            Self::Limit(limit) => json!({ "limit": limit }),
            Self::Syntax(message) => json!({ "syntax": message }),
            Self::Raised { exception, message } => {
                json!({ "raised": exception, "message": message })
            }
            Self::HostCall(name) => json!({ "host_call": name }),
            Self::Input(reason) => json!({ "input": reason }),
            Self::Output(reason) => json!({ "output": reason }),
        }
        .to_string()
        .into_bytes()
    }

    /// The reply without its payload, and the length of the payload. `None` for anything a
    /// worker would not send.
    pub(crate) fn decode(header: &[u8]) -> Option<(Self, u64)> {
        let header: Value = serde_json::from_slice(header).ok()?;
        let header = header.as_object()?;
        let text = |key: &str| header.get(key).and_then(Value::as_str).map(str::to_owned);
        if let Some(length) = header.get("table") {
            return Some((Self::Table(Bytes::new()), length.as_u64()?));
        }
        let reply = if let Some(ready) = header.get("ready") {
            if ready.as_bool()? {
                Self::Ready
            } else {
                Self::Unlimited
            }
        } else if header.contains_key("done") {
            Self::Done
        } else if let Some(value) = text("value") {
            Self::Value(value)
        } else if let Some(limit) = header.get("limit") {
            Self::Limit(serde_json::from_value(limit.clone()).ok()?)
        } else if let Some(message) = text("syntax") {
            Self::Syntax(message)
        } else if let Some(exception) = text("raised") {
            Self::Raised {
                exception,
                message: text("message")?,
            }
        } else if let Some(name) = text("host_call") {
            Self::HostCall(name)
        } else if let Some(reason) = text("input") {
            Self::Input(reason)
        } else {
            Self::Output(text("output")?)
        };
        Some((reply, 0))
    }
}

/// `text` up to `max` bytes, at a character boundary.
pub(crate) fn cut(mut text: String, max: usize) -> String {
    text.truncate(text.floor_char_boundary(max));
    text
}

#[cfg(test)]
mod tests {
    use localrsi_types::data::LogicalType;
    use proptest::prelude::*;

    use super::*;

    #[test]
    fn jobs_survive_the_pipe() {
        let column = TransformColumn {
            name: "x \"1\"".to_owned(),
            logical_type: LogicalType::Decimal {
                precision: 10,
                scale: 2,
            },
            nullable: true,
        };
        let job = Job {
            task: Task::Transform {
                inputs: vec![column.clone()],
                outputs: vec![column.clone(), column.clone()],
                rows: 7,
                surroundings: Surroundings {
                    now: UnixMillis(-5),
                    seed: [9; 32],
                },
                quiet: true,
            },
            source: "x = 'é'\n".to_owned(),
            limits: SandboxLimits::default(),
            payload: Bytes::from_static(b"12345"),
        };
        let (found, payload) = Job::decode(&job.header()).unwrap();
        assert_eq!(
            (found.source, found.limits, payload),
            (job.source, job.limits, 5)
        );
        let Task::Transform {
            inputs,
            outputs,
            rows,
            surroundings,
            quiet,
        } = found.task
        else {
            panic!("another task");
        };
        assert_eq!((inputs.len(), outputs.len(), rows, quiet), (1, 2, 7, true));
        assert_eq!(inputs[0], column);
        assert_eq!((surroundings.now.0, surroundings.seed), (-5, [9; 32]));
    }

    #[test]
    fn replies_survive_the_pipe() {
        let text = || "a \"b\"\n".to_owned();
        for reply in [
            Reply::Ready,
            Reply::Unlimited,
            Reply::Done,
            Reply::Value(text()),
            Reply::Limit(SandboxLimitKind::Output),
            Reply::Syntax(text()),
            Reply::Raised {
                exception: text(),
                message: text(),
            },
            Reply::HostCall(text()),
            Reply::Input(text()),
            Reply::Output(text()),
        ] {
            assert_eq!(Reply::decode(&reply.header()), Some((reply, 0)));
        }
        let table = Reply::Table(Bytes::from_static(b"123"));
        assert_eq!(
            Reply::decode(&table.header()),
            Some((Reply::Table(Bytes::new()), 3))
        );
    }

    #[test]
    fn text_is_cut_between_characters() {
        assert_eq!(cut("aéb".to_owned(), 2), "a");
        assert_eq!(cut("aéb".to_owned(), 3), "aé");
        assert_eq!(cut("aéb".to_owned(), 9), "aéb");
    }

    proptest! {
        /// A worker that was taken over can send anything.
        #[test]
        fn any_header_is_decoded_or_refused(bytes in prop::collection::vec(any::<u8>(), 0..64)) {
            Reply::decode(&bytes);
            Job::decode(&bytes);
        }

        #[test]
        fn any_json_is_decoded_or_refused(
            key in "(ready|done|value|table|limit|syntax|raised|message|host_call|input|output)",
            value in "(true|null|-1|1e99|\"x\"|\\[\\]|\\{\\})",
        ) {
            Reply::decode(format!("{{\"{key}\":{value}}}").as_bytes());
        }
    }
}
