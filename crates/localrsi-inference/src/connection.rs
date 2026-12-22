//! Requests to one server: paths, authorization, and answers that are read whole.

use std::{sync::Arc, time::Duration};

use bytes::Bytes;
use localrsi_types::error::InferenceError;
use serde_json::Value;
use tokio::time::timeout;

use crate::{
    endpoint::Endpoint,
    failure::{Failure, from_response},
    providers::{Auth, Provider},
    retry,
    scrub::Scrubber,
    transport::{Body, HttpRequest, HttpResponse, Method, Transport},
};

/// A model list or a server description.
const CONTROL_MAX: usize = 4 * 1024 * 1024;
const ERROR_MAX: usize = 64 * 1024;
/// An error body must not take longer than the error is worth.
const ERROR_TIME: Duration = Duration::from_secs(5);

pub(crate) struct Connection {
    transport: Transport,
    root: String,
    version: String,
    pub provider: Provider,
    pub loopback: bool,
    pub scrubber: Arc<Scrubber>,
    pub context_tokens: u32,
    pub control: Duration,
}

pub(crate) struct Reply {
    pub status: u16,
    pub body: Vec<u8>,
}

impl Reply {
    /// `Null` when the status is not 200 or the body is not JSON.
    pub fn json(&self) -> Value {
        if self.status == 200 {
            serde_json::from_slice(&self.body).unwrap_or_default()
        } else {
            Value::Null
        }
    }
}

impl Connection {
    pub fn new(
        endpoint: Endpoint,
        scrubber: Arc<Scrubber>,
        provider: Provider,
        context_tokens: u32,
        connect: Duration,
        control: Duration,
    ) -> Result<Self, InferenceError> {
        let printable = |key: &str| !key.is_empty() && key.bytes().all(|b| b.is_ascii_graphic());
        if scrubber
            .key
            .as_ref()
            .is_some_and(|key| !printable(key.expose()))
        {
            return Err(InferenceError::Unsupported {
                capability: "an API key that is empty or has characters outside visible ASCII"
                    .to_owned(),
            });
        }
        Ok(Self {
            root: endpoint.root.clone(),
            version: endpoint.version.clone(),
            provider,
            loopback: endpoint.is_loopback(),
            transport: Transport::new(endpoint, connect)
                .map_err(|error| Failure::from(error).into_error(&scrubber))?,
            scrubber,
            context_tokens,
            control,
        })
    }

    fn request(
        &self,
        method: Method,
        path: &str,
        mut headers: Vec<(&'static str, String)>,
        body: Bytes,
    ) -> HttpRequest {
        if let Some(key) = &self.scrubber.key {
            headers.push(match self.provider.auth {
                Auth::Bearer => ("Authorization", format!("Bearer {}", key.expose())),
                Auth::Header(name) => (name, key.expose().to_owned()),
            });
        }
        headers.extend(self.provider.headers.iter().cloned());
        if !body.is_empty() {
            headers.push(("Content-Type", "application/json".to_owned()));
        }
        HttpRequest {
            method,
            path: match path.strip_prefix("/v1/") {
                Some(rest) => format!("{}/{}/{rest}", self.root, self.version),
                None => format!("{}{path}", self.root),
            },
            headers,
            body,
        }
    }

    /// Starts a chat completion. Any status but 200 is a failure; redirects are not followed.
    pub async fn chat(
        &self,
        body: Bytes,
        mut headers: Vec<(&'static str, String)>,
    ) -> Result<HttpResponse, Failure> {
        headers.push(("Accept", "text/event-stream, application/json".to_owned()));
        let request = self.request(Method::Post, "/v1/chat/completions", headers, body);
        let mut response = self.transport.send(request).await?;
        if response.status == 200 {
            return Ok(response);
        }
        let retry_after = retry::retry_after(&response.headers);
        let mut body = Vec::new();
        // Whatever arrived in time is enough for a message.
        let _ = timeout(ERROR_TIME, read(&mut response.body, ERROR_MAX, &mut body)).await;
        Err(from_response(
            response.status,
            &String::from_utf8_lossy(&body),
            retry_after,
            self.context_tokens,
            &self.scrubber,
        ))
    }

    pub async fn get(&self, path: &str) -> Result<Reply, Failure> {
        self.exchange(Method::Get, path, Bytes::new()).await
    }

    pub async fn post(&self, path: &str, body: &Value) -> Result<Reply, Failure> {
        self.exchange(Method::Post, path, Bytes::from(body.to_string()))
            .await
    }

    /// Any status is an answer here.
    async fn exchange(&self, method: Method, path: &str, body: Bytes) -> Result<Reply, Failure> {
        let accept = vec![("Accept", "application/json".to_owned())];
        let request = self.request(method, path, accept, body);
        let exchange = async {
            let mut response = self.transport.send(request).await?;
            let mut body = Vec::new();
            if !read(&mut response.body, CONTROL_MAX, &mut body).await? {
                return Err(Failure::Protocol("the answer is too long".to_owned()));
            }
            Ok(Reply {
                status: response.status,
                body,
            })
        };
        timeout(self.control, exchange)
            .await
            .unwrap_or(Err(Failure::Stalled {
                waiting_for: "answer",
                limit: self.control,
            }))
    }

    /// Turns an unwanted answer into a failure.
    pub fn refusal(&self, reply: &Reply) -> Failure {
        from_response(
            reply.status,
            &String::from_utf8_lossy(&reply.body),
            None,
            self.context_tokens,
            &self.scrubber,
        )
    }
}

/// Appends at most `max` bytes. `false` when there was more.
async fn read(body: &mut Body, max: usize, out: &mut Vec<u8>) -> Result<bool, Failure> {
    while let Some(chunk) = body.chunk().await? {
        let room = max - out.len();
        out.extend_from_slice(&chunk[..chunk.len().min(room)]);
        if chunk.len() > room {
            return Ok(false);
        }
    }
    Ok(true)
}
