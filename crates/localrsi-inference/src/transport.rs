//! One request over loopback HTTP or verified TLS.

use std::{error::Error as _, time::Duration};

use bytes::Bytes;

use crate::{endpoint::Endpoint, http1};

#[derive(Debug)]
pub(crate) enum HttpError {
    /// No connection was made.
    Connect(String),
    /// The connection broke.
    Reset(String),
    Malformed(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Method {
    Get,
    Post,
}

impl Method {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Get => "GET",
            Self::Post => "POST",
        }
    }
}

pub(crate) struct HttpRequest {
    pub method: Method,
    pub path: String,
    /// Values are ASCII without control characters. `Connection::new` checks the key, and
    /// `ProviderConfig::check` what the operator chose.
    pub headers: Vec<(&'static str, String)>,
    pub body: Bytes,
}

/// Response headers, with names in lower case.
#[derive(Debug, Default)]
pub(crate) struct Headers(Vec<(String, String)>);

impl Headers {
    pub fn add(&mut self, name: &str, value: &str) {
        self.0
            .push((name.trim().to_ascii_lowercase(), value.to_owned()));
    }

    pub fn get(&self, name: &str) -> Option<&str> {
        self.0
            .iter()
            .find(|(known, _)| known == name)
            .map(|(_, value)| value.as_str())
    }
}

pub(crate) struct HttpResponse {
    pub status: u16,
    pub headers: Headers,
    pub body: Body,
}

/// Dropping it ends the request on the server: HTTP/1 closes the connection.
pub(crate) enum Body {
    Loopback(Box<http1::Body>),
    Tls(Box<reqwest::Response>),
}

impl Body {
    pub async fn chunk(&mut self) -> Result<Option<Bytes>, HttpError> {
        match self {
            Self::Loopback(body) => body.chunk().await,
            Self::Tls(response) => response.chunk().await.map_err(tls_error),
        }
    }
}

pub(crate) enum Transport {
    Loopback {
        endpoint: Endpoint,
        connect: Duration,
    },
    Tls {
        client: reqwest::Client,
        base: String,
    },
}

impl Transport {
    /// For `https`, the process must have installed its TLS provider (`03`, section 3.2):
    /// `reqwest` panics without one, and offers no way to ask first.
    pub fn new(endpoint: Endpoint, connect: Duration) -> Result<Self, HttpError> {
        if !endpoint.https {
            return Ok(Self::Loopback { endpoint, connect });
        }
        let client = reqwest::Client::builder()
            .https_only(true)
            // NET-10. A proxy would undo the pinned address.
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .resolve(&endpoint.host, endpoint.address)
            .connect_timeout(connect)
            .build()
            .map_err(tls_error)?;
        Ok(Self::Tls {
            client,
            base: format!("https://{}", endpoint.authority),
        })
    }

    pub async fn send(&self, request: HttpRequest) -> Result<HttpResponse, HttpError> {
        match self {
            Self::Loopback { endpoint, connect } => {
                let response =
                    http1::send(endpoint.address, &endpoint.authority, *connect, request).await?;
                Ok(HttpResponse {
                    status: response.status,
                    headers: response.headers,
                    body: Body::Loopback(Box::new(response.body)),
                })
            }
            Self::Tls { client, base } => {
                let method = match request.method {
                    Method::Get => reqwest::Method::GET,
                    Method::Post => reqwest::Method::POST,
                };
                let mut builder = client.request(method, format!("{base}{}", request.path));
                for (name, value) in request.headers {
                    let mut value =
                        reqwest::header::HeaderValue::from_maybe_shared(Bytes::from(value))
                            .map_err(|_| HttpError::Malformed("bad request header"))?;
                    value.set_sensitive(matches!(name, "Authorization" | "api-subscription-key"));
                    builder = builder.header(name, value);
                }
                let response = builder.body(request.body).send().await.map_err(tls_error)?;
                let mut headers = Headers::default();
                for (name, value) in response.headers() {
                    headers.add(name.as_str(), &String::from_utf8_lossy(value.as_bytes()));
                }
                Ok(HttpResponse {
                    status: response.status().as_u16(),
                    headers,
                    body: Body::Tls(Box::new(response)),
                })
            }
        }
    }
}

/// `reqwest` prints "error sending request" and hides the reason in its sources.
fn tls_error(error: reqwest::Error) -> HttpError {
    let connect = error.is_connect() || error.is_builder();
    let error = error.without_url();
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        text.push_str(": ");
        text.push_str(&cause.to_string());
        source = cause.source();
    }
    if connect {
        HttpError::Connect(text)
    } else {
        HttpError::Reset(text)
    }
}
