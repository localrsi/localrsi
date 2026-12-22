//! Turns stream events into [`CompletionChunk`]s. No I/O.

use std::collections::VecDeque;

use localrsi_types::{
    inference::{CompletionChunk, FinishReason, TokenTrace, TokenUsage},
    redact::Redacted,
};
use serde_json::Value;

use crate::{
    action,
    budget::NanoUsd,
    config::LoopPolicy,
    failure::{Failure, from_response, saturate},
    loop_guard::{DecodeLoop, LoopGuard},
    scrub::{Scrubber, TextOut},
    sse::Event,
    wire::{Choice, Frame, TokenLogprob, ToolDelta},
};

/// Frames that are not JSON before the stream is given up.
const BAD_FRAMES_MAX: u32 = 3;
const TOOL_CALLS_MAX: usize = 32;
const ARGUMENTS_MAX: usize = 256 * 1024;
/// Tool names and call IDs.
const NAME_MAX: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Progress {
    /// Nothing that a client would call a token.
    Quiet,
    Token,
    /// `[DONE]`.
    Done,
    /// The output repeats itself. Stop reading.
    Loop,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Channel {
    Text,
    Reasoning,
    Tool,
}

#[derive(Default)]
struct ToolCall {
    index: Option<u32>,
    id: String,
    name: String,
    arguments: String,
}

pub(crate) struct Assembler {
    text: TextOut,
    guard: LoopGuard,
    channel: Channel,
    calls: Vec<ToolCall>,
    want_logprobs: bool,
    traced: bool,
    finish: Option<FinishReason>,
    done: bool,
    pub decode_loop: Option<DecodeLoop>,
    usage: Option<TokenUsage>,
    /// Dollars, as the provider reported them.
    pub cost: Option<NanoUsd>,
    /// Frames with a token. Servers send one or a few tokens per frame.
    frames: u32,
    text_bytes: u64,
    bad_frames: u32,
    pub reasoning_bytes: u64,
    prompt_estimate: u32,
    context_tokens: u32,
}

/// What the last chunk and the report say.
pub(crate) struct Conclusion {
    pub reason: FinishReason,
    pub usage: TokenUsage,
    pub estimated: bool,
}

impl Assembler {
    pub fn new(
        scrubber: &Scrubber,
        policy: LoopPolicy,
        want_logprobs: bool,
        prompt_bytes: usize,
        context_tokens: u32,
    ) -> Self {
        Self {
            text: TextOut::new(scrubber.redactor.as_ref()),
            guard: LoopGuard::new(policy),
            channel: Channel::Text,
            calls: Vec::new(),
            want_logprobs,
            traced: false,
            finish: None,
            done: false,
            decode_loop: None,
            usage: None,
            cost: None,
            frames: 0,
            text_bytes: 0,
            bad_frames: 0,
            reasoning_bytes: 0,
            prompt_estimate: saturate(prompt_bytes.div_ceil(4) as u64),
            context_tokens,
        }
    }

    /// The model is done; at most the usage record is missing.
    pub fn finished(&self) -> bool {
        self.finish.is_some() || self.done
    }

    pub fn has_usage(&self) -> bool {
        self.usage.is_some()
    }

    pub fn event(
        &mut self,
        event: &Event,
        scrubber: &Scrubber,
        out: &mut VecDeque<CompletionChunk>,
    ) -> Result<Progress, Failure> {
        let data = event.data.trim();
        if data.is_empty() {
            return Ok(Progress::Quiet);
        }
        if data == "[DONE]" {
            self.done = true;
            return Ok(Progress::Done);
        }
        if event.name == "error" {
            return Err(self.stream_error(data, scrubber));
        }
        match serde_json::from_str::<Frame>(data) {
            Ok(Frame {
                error: Some(error), ..
            }) if !error.is_null() => {
                let body = serde_json::json!({ "error": error }).to_string();
                Err(self.stream_error(&body, scrubber))
            }
            Ok(frame) => self.frame(frame, out),
            Err(_) => {
                self.bad_frames += 1;
                tracing::warn!(
                    count = self.bad_frames,
                    "skipped a stream frame that is not valid"
                );
                if self.bad_frames > BAD_FRAMES_MAX {
                    return Err(Failure::Protocol("too many invalid frames".to_owned()));
                }
                Ok(Progress::Quiet)
            }
        }
    }

    /// Body of a response without `stream`.
    pub fn whole(
        &mut self,
        body: &[u8],
        scrubber: &Scrubber,
        out: &mut VecDeque<CompletionChunk>,
    ) -> Result<(), Failure> {
        let frame: Frame = serde_json::from_slice(body)
            .map_err(|_| Failure::Protocol("the response is not valid JSON".to_owned()))?;
        if frame.error.as_ref().is_some_and(|error| !error.is_null()) {
            return Err(self.stream_error(&String::from_utf8_lossy(body), scrubber));
        }
        if frame.choices.as_ref().is_none_or(Vec::is_empty) {
            return Err(Failure::Protocol("the response has no choice".to_owned()));
        }
        self.frame(frame, out)?;
        self.frames = saturate(self.text_bytes.div_ceil(4));
        self.done = true;
        Ok(())
    }

    fn stream_error(&self, body: &str, scrubber: &Scrubber) -> Failure {
        let code = serde_json::from_str::<Value>(body).ok().and_then(|json| {
            let error = json.get("error").unwrap_or(&json);
            error.get("code")?.as_u64()
        });
        let status = code
            .and_then(|code| u16::try_from(code).ok())
            .filter(|code| (400..600).contains(code))
            .unwrap_or(500);
        from_response(status, body, None, self.context_tokens, scrubber)
    }

    fn frame(
        &mut self,
        frame: Frame,
        out: &mut VecDeque<CompletionChunk>,
    ) -> Result<Progress, Failure> {
        let cached = frame.timings.and_then(|timings| timings.cache_n);
        if let Some(usage) = frame.usage {
            self.cost = usage.cost().or(self.cost);
            let prompt = usage.prompt_tokens.unwrap_or(0);
            // `prompt_tokens: 0` in early frames means "not known yet".
            if prompt > 0 {
                let cached = usage.cached_tokens().or(cached).unwrap_or(0);
                self.usage = Some(TokenUsage {
                    prompt_tokens: saturate(prompt),
                    cached_prompt_tokens: saturate(cached.min(prompt)),
                    completion_tokens: saturate(usage.completion_tokens.unwrap_or(0)),
                });
            }
        }
        let first = |choice: &Choice| choice.index.unwrap_or(0) == 0;
        let Some(mut choice) = frame.choices.unwrap_or_default().into_iter().find(first) else {
            return Ok(Progress::Quiet);
        };
        let mut token = false;
        let mut delta = choice.take_delta();
        if let Some(entries) = choice.logprobs.and_then(|logprobs| logprobs.content)
            && self.want_logprobs
            && !entries.is_empty()
        {
            token = true;
            self.traced = true;
            out.push_back(CompletionChunk::Tokens {
                trace: trace(&entries)?,
            });
        }
        if let Some(text) = delta.take_reasoning() {
            token = true;
            self.reasoning_bytes += text.len() as u64;
            self.watch(Channel::Reasoning, &text);
        }
        if let Some(text) = delta.content.filter(|text| !text.is_empty()) {
            token = true;
            self.watch(Channel::Text, &text);
            if let Some(delta) = self.text.push(&text).map_err(Failure::Protocol)? {
                out.push_back(CompletionChunk::Text { delta });
            }
        }
        for call in delta.tool_calls.unwrap_or_default() {
            token = true;
            self.tool(call)?;
        }
        if let Some(reason) = choice.finish_reason {
            self.finish = Some(match reason.as_str() {
                "length" | "max_tokens" => FinishReason::Length,
                "tool_calls" | "function_call" => FinishReason::ToolCall,
                _ => FinishReason::Stop,
            });
        }
        self.frames = self.frames.saturating_add(u32::from(token));
        Ok(match (self.decode_loop, token) {
            (Some(_), _) => Progress::Loop,
            (None, true) => Progress::Token,
            (None, false) => Progress::Quiet,
        })
    }

    fn watch(&mut self, channel: Channel, text: &str) {
        self.text_bytes += text.len() as u64;
        if self.channel != channel {
            self.channel = channel;
            self.guard.reset();
        }
        if self.decode_loop.is_none() {
            self.decode_loop = self.guard.push(text);
        }
    }

    fn tool(&mut self, delta: ToolDelta) -> Result<(), Failure> {
        let id = delta.id.unwrap_or_default();
        // A fragment continues the call with its index. Without an index it continues the last
        // one. A new ID starts a new call even under an old index: Ollama can send 0 for all.
        let known = match delta.index {
            Some(_) => self
                .calls
                .iter()
                .rposition(|call| call.index == delta.index),
            None => self.calls.len().checked_sub(1),
        }
        .filter(|at| {
            let call = &self.calls[*at];
            id.is_empty() || call.id.is_empty() || call.id == id
        });
        let at = match known {
            Some(at) => at,
            None if self.calls.len() == TOOL_CALLS_MAX => {
                return Err(Failure::Protocol("too many tool calls".to_owned()));
            }
            None => {
                self.calls.push(ToolCall {
                    index: delta.index,
                    ..ToolCall::default()
                });
                self.calls.len() - 1
            }
        };
        let function = delta.function.unwrap_or_default();
        let arguments = match function.arguments {
            Some(Value::String(text)) => text,
            None | Some(Value::Null) => String::new(),
            Some(value) => value.to_string(),
        };
        self.watch(Channel::Tool, &arguments);
        let call = &mut self.calls[at];
        if !id.is_empty() {
            call.id = id;
        }
        // The name comes once. Some servers repeat it in every fragment.
        if let Some(name) = function.name.filter(|name| !name.is_empty()) {
            call.name = name;
        }
        call.arguments.push_str(&arguments);
        if call.arguments.len() > ARGUMENTS_MAX || call.name.len().max(call.id.len()) > NAME_MAX {
            return Err(Failure::Protocol("a tool call is too long".to_owned()));
        }
        Ok(())
    }

    /// Flushes held text and complete tool calls.
    pub fn conclude(
        &mut self,
        scrubber: &Scrubber,
        out: &mut VecDeque<CompletionChunk>,
    ) -> Result<Conclusion, Failure> {
        if let Some(delta) = self.text.finish() {
            out.push_back(CompletionChunk::Text { delta });
        }
        let cut = self.decode_loop.is_some() || self.finish == Some(FinishReason::Length);
        let calls = std::mem::take(&mut self.calls);
        let last = calls.len().saturating_sub(1);
        let mut emitted = false;
        for (at, call) in calls.into_iter().enumerate() {
            // The limit cut this one off. Its arguments must not look complete.
            let whole = || serde_json::from_str::<serde::de::IgnoredAny>(&call.arguments).is_ok();
            if cut && at == last && !whole() {
                continue;
            }
            emitted = true;
            let text = |raw: &str| Redacted::text(scrubber.redactor.as_ref(), raw).into_inner();
            out.push_back(CompletionChunk::ToolCall {
                id: if call.id.is_empty() {
                    format!("call_{at}")
                } else {
                    text(&call.id)
                },
                name: text(&call.name),
                arguments_json: action::arguments(&call.arguments, scrubber.redactor.as_ref()),
            });
        }
        if self.want_logprobs && !self.traced && self.frames > 0 {
            return Err(Failure::Protocol("no token IDs in the response".to_owned()));
        }
        let reason = match self.finish {
            _ if cut => FinishReason::Length,
            // Some servers say `stop` after a tool call.
            _ if emitted => FinishReason::ToolCall,
            Some(FinishReason::ToolCall) | None => FinishReason::Stop,
            Some(reason) => reason,
        };
        Ok(Conclusion {
            reason,
            usage: self.usage.unwrap_or(TokenUsage {
                prompt_tokens: self.prompt_estimate,
                cached_prompt_tokens: 0,
                completion_tokens: self.frames,
            }),
            estimated: self.usage.is_none(),
        })
    }
}

fn trace(entries: &[TokenLogprob]) -> Result<TokenTrace, Failure> {
    let invalid = || Failure::Protocol("a token has no ID or no log-probability".to_owned());
    let mut tokens = Vec::with_capacity(entries.len());
    let mut logprobs = Vec::with_capacity(entries.len());
    for entry in entries {
        tokens.push(entry.token_id().ok_or_else(invalid)?);
        let value = entry.logprob.ok_or_else(invalid)?;
        // Rounding can lift the log of 1 slightly above 0.
        logprobs.push(if (0.0..1e-3).contains(&value) {
            0.0
        } else {
            value as f32
        });
    }
    TokenTrace::new(tokens, logprobs).map_err(|_| invalid())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use localrsi_redact::ByteRedactor;

    use super::*;

    fn run(
        frames: &[&str],
        want_logprobs: bool,
    ) -> Result<(Vec<CompletionChunk>, Conclusion), Failure> {
        let scrubber = Scrubber {
            redactor: Arc::new(ByteRedactor),
            key: None,
        };
        let mut assembler =
            Assembler::new(&scrubber, LoopPolicy::default(), want_logprobs, 40, 4096);
        let mut out = VecDeque::new();
        for data in frames {
            let event = Event {
                name: String::new(),
                data: (*data).to_owned(),
            };
            if assembler.event(&event, &scrubber, &mut out)? == Progress::Loop {
                break;
            }
        }
        let conclusion = assembler.conclude(&scrubber, &mut out)?;
        Ok((out.into(), conclusion))
    }

    fn calls(chunks: &[CompletionChunk]) -> Vec<(&str, &str, &str)> {
        chunks
            .iter()
            .filter_map(|chunk| match chunk {
                CompletionChunk::ToolCall {
                    id,
                    name,
                    arguments_json,
                } => Some((id.as_str(), name.as_str(), arguments_json.get().as_str())),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn fragments_of_parallel_tool_calls_are_joined_by_index() {
        let (chunks, end) = run(
            &[
                r#"{"choices":[{"delta":{"role":"assistant","content":null,"tool_calls":[{"index":0,"id":"a","type":"function","function":{"name":"sql","arguments":""}}]}}]}"#,
                r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"q\":"}}]}}]}"#,
                r#"{"choices":[{"delta":{"tool_calls":[{"index":1,"id":"b","function":{"name":"stop","arguments":"{}"}}]}}]}"#,
                r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"SELECT 1\"}"}}]}}]}"#,
                r#"{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#,
            ],
            false,
        )
        .unwrap();
        assert_eq!(
            calls(&chunks),
            [("a", "sql", r#"{"q":"SELECT 1"}"#), ("b", "stop", "{}")]
        );
        assert_eq!(end.reason, FinishReason::ToolCall);
    }

    #[test]
    fn tool_call_quirks_of_the_servers() {
        // Ollama: whole calls, all with index 0, finish reason `stop`.
        let (chunks, end) = run(
            &[
                r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"f","arguments":"{\"x\":1}"}}]}}]}"#,
                r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"b","function":{"name":"g","arguments":{"y":2}}}]},"finish_reason":"stop"}]}"#,
            ],
            false,
        )
        .unwrap();
        assert_eq!(
            calls(&chunks),
            [("a", "f", r#"{"x":1}"#), ("b", "g", r#"{"y":2}"#)]
        );
        assert_eq!(end.reason, FinishReason::ToolCall);
        // No index and no ID.
        let (chunks, _) = run(
            &[
                r#"{"choices":[{"delta":{"tool_calls":[{"function":{"name":"f","arguments":"{"}}]}}]}"#,
                r#"{"choices":[{"delta":{"tool_calls":[{"function":{"arguments":"}"}}]}}]}"#,
            ],
            false,
        )
        .unwrap();
        assert_eq!(calls(&chunks), [("call_0", "f", "{}")]);
    }

    #[test]
    fn a_tool_call_cut_by_the_token_limit_is_not_emitted() {
        let (chunks, end) = run(
            &[
                r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a","function":{"name":"f","arguments":"{\"q\":\"DELETE"}}]},"finish_reason":"length"}]}"#,
            ],
            false,
        )
        .unwrap();
        assert!(calls(&chunks).is_empty());
        assert_eq!(end.reason, FinishReason::Length);
    }

    #[test]
    fn limits_on_tool_calls_hold() {
        let call = |index: usize, arguments: &str| {
            format!(
                r#"{{"choices":[{{"delta":{{"tool_calls":[{{"index":{index},"id":"i{index}","function":{{"name":"f","arguments":"{arguments}"}}}}]}}}}]}}"#
            )
        };
        let many: Vec<String> = (0..=TOOL_CALLS_MAX).map(|n| call(n, "{}")).collect();
        let many: Vec<&str> = many.iter().map(String::as_str).collect();
        assert!(matches!(run(&many, false), Err(Failure::Protocol(_))));
        let digits: String = (0..60_000u64).map(|n| (n * n % 9973).to_string()).collect();
        let long = call(0, &digits[..ARGUMENTS_MAX / 2 + 1]);
        assert!(matches!(
            run(&[&long, &long], false),
            Err(Failure::Protocol(_))
        ));
    }

    #[test]
    fn usage_comes_from_every_known_field() {
        for (frame, cached) in [
            (
                r#"{"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":7,"prompt_tokens_details":{"cached_tokens":64}}}"#,
                64,
            ),
            (
                r#"{"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":7},"timings":{"cache_n":32}}"#,
                32,
            ),
            (
                r#"{"usage":{"prompt_tokens":100,"completion_tokens":7,"prompt_cache_hit_tokens":16}}"#,
                16,
            ),
            (
                r#"{"choices":null,"usage":{"prompt_tokens":100,"completion_tokens":7,"prompt_tokens_details":null}}"#,
                0,
            ),
            (
                r#"{"usage":{"prompt_tokens":100,"completion_tokens":7,"prompt_tokens_details":{"cached_tokens":900}}}"#,
                100,
            ),
        ] {
            let (_, end) = run(&[frame], false).unwrap();
            assert!(!end.estimated);
            assert_eq!(
                end.usage,
                TokenUsage {
                    prompt_tokens: 100,
                    cached_prompt_tokens: cached,
                    completion_tokens: 7
                },
                "{frame}"
            );
        }
        let (_, end) = run(&[r#"{"choices":[{"delta":{"content":"a"}}]}"#], false).unwrap();
        assert!(end.estimated);
        assert_eq!(
            (end.usage.prompt_tokens, end.usage.completion_tokens),
            (10, 1)
        );
    }

    #[test]
    fn token_traces_need_ids_and_finite_values() {
        let frame = |entry: &str| {
            format!(
                r#"{{"choices":[{{"delta":{{"content":"a"}},"logprobs":{{"content":[{entry}]}}}}]}}"#
            )
        };
        for (entry, token) in [
            (r#"{"id":5,"token":"a","logprob":-0.5}"#, 5),
            (r#"{"token":"token_id:77","logprob":-0.5}"#, 77),
            (r#"{"id":5,"logprob":1e-7}"#, 5),
        ] {
            let (chunks, _) = run(&[&frame(entry)], true).unwrap();
            let CompletionChunk::Tokens { trace } = &chunks[0] else {
                panic!("{chunks:?}");
            };
            assert_eq!(trace.tokens(), [token]);
        }
        for entry in [
            r#"{"token":"a","logprob":-0.5}"#,
            r#"{"id":5,"logprob":null}"#,
            r#"{"id":5,"logprob":0.5}"#,
        ] {
            assert!(run(&[&frame(entry)], true).is_err(), "{entry}");
        }
        let plain = r#"{"choices":[{"delta":{"content":"a"}}]}"#;
        assert!(run(&[plain], true).is_err(), "the caller asked for a trace");
        assert!(run(&[&frame("{}")], false).is_ok(), "nobody asked");
    }

    #[test]
    fn invalid_frames_are_skipped_up_to_a_limit() {
        let good = r#"{"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}"#;
        let bad = r#"{"choices":[{"delta":"#;
        assert!(run(&[bad, good, bad, "", bad], false).is_ok());
        assert!(matches!(run(&[bad; 4], false), Err(Failure::Protocol(_))));
    }

    #[test]
    fn errors_inside_the_stream_are_classified() {
        for (frame, status) in [
            (r#"{"error":{"code":503,"message":"busy"}}"#, 503),
            (r#"{"error":{"message":"boom","code":"server_error"}}"#, 500),
            (r#"{"error":"boom"}"#, 500),
        ] {
            assert!(
                matches!(run(&[frame], false), Err(Failure::Status { status: s, .. }) if s == status),
                "{frame}"
            );
        }
        assert!(matches!(
            run(&[r#"{"error":{"message":"out of memory"}}"#], false),
            Err(Failure::OutOfMemory { .. })
        ));
    }

    #[test]
    fn loops_are_found_in_every_channel() {
        for field in ["content", "reasoning_content", "reasoning"] {
            let frame = format!(
                r#"{{"choices":[{{"delta":{{"{field}":"I should check the schema again. "}}}}]}}"#
            );
            let frames = vec![frame.as_str(); 500];
            let (_, end) = run(&frames, false).unwrap();
            assert_eq!(end.reason, FinishReason::Length, "{field}");
            assert!(end.usage.completion_tokens < 40, "{field}");
        }
    }

    #[test]
    fn a_frame_may_name_its_reasoning_twice() {
        let frame =
            r#"{"choices":[{"delta":{"reasoning":"hm","reasoning_content":"hm","content":"a"}}]}"#;
        let (chunks, _) = run(&[frame], false).unwrap();
        assert_eq!(chunks.len(), 1);
    }
}
