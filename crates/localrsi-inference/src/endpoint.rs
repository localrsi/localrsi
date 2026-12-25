//! Where a request may go: URL checks, egress consent and address pinning (FR-038, NFR-015).

use std::net::{IpAddr, SocketAddr};

use localrsi_redact::net::{AddressClass, classify, select};
use localrsi_types::{
    error::InferenceError,
    inference::{BackendKind, EgressClass, ModelDescriptor},
};
use reqwest::Url;

const RESOLVE_MAX: std::time::Duration = std::time::Duration::from_secs(10);

/// An endpoint that passed every check. The address is resolved once and never again (NET-02).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Endpoint {
    pub https: bool,
    /// Name for `Host` and for the certificate check.
    pub host: String,
    pub address: SocketAddr,
    /// `Host` header: the port is included unless it is the default.
    pub authority: String,
    /// Path before the version, without a final slash. Usually empty.
    pub root: String,
    /// Last path segment when it looks like `v2`, else `v1`.
    pub version: String,
}

fn refused(reason: &str) -> InferenceError {
    InferenceError::Unsupported {
        capability: format!("this endpoint: {reason}"),
    }
}

impl Endpoint {
    pub fn is_loopback(&self) -> bool {
        classify(self.address.ip()) == AddressClass::Loopback
    }

    /// Resolves with the system resolver.
    pub async fn open(
        endpoint: &str,
        kind: BackendKind,
        allowed: EgressClass,
    ) -> Result<Self, InferenceError> {
        Self::check(endpoint, kind, allowed, async |host: String, port: u16| {
            let lookup = tokio::net::lookup_host((host.as_str(), port));
            let found = tokio::time::timeout(RESOLVE_MAX, lookup).await??;
            Ok(found.map(|address| address.ip()).collect())
        })
        .await
    }

    /// Calls `resolve` exactly once, and only for a host name.
    pub async fn check(
        endpoint: &str,
        kind: BackendKind,
        allowed: EgressClass,
        resolve: impl AsyncFnOnce(String, u16) -> std::io::Result<Vec<IpAddr>>,
    ) -> Result<Self, InferenceError> {
        // Error texts never repeat the URL: it may hold a password.
        let url = Url::parse(endpoint).map_err(|_| refused("not a valid URL"))?;
        let https = match url.scheme() {
            "http" => false,
            "https" => true,
            _ => return Err(refused("the scheme must be http or https")),
        };
        if !url.username().is_empty() || url.password().is_some() {
            return Err(refused("credentials do not belong in the URL"));
        }
        if url.query().is_some() || url.fragment().is_some() {
            return Err(refused("a query or fragment is not allowed"));
        }
        let (Some(host), Some(port)) = (url.host_str(), url.port_or_known_default()) else {
            return Err(refused("the URL has no host"));
        };
        if kind == BackendKind::RemoteApi && allowed < EgressClass::Transcripts {
            // No address can excuse it, and the name lookup would already tell the network.
            return Err(InferenceError::EgressDenied {
                needed: EgressClass::Transcripts,
                allowed,
            });
        }
        let literal = host
            .trim_start_matches('[')
            .trim_end_matches(']')
            .parse::<IpAddr>();
        let mut candidates = match literal {
            Ok(address) => {
                // The URL parser turns `0x7f.1` and `2130706433` into dotted form (NET-05).
                if address.is_ipv4() && !endpoint.contains(host) {
                    return Err(refused("write the IPv4 address in dotted decimal form"));
                }
                vec![address]
            }
            Err(_) => resolve(host.to_owned(), port)
                .await
                .map_err(|_| InferenceError::Connect("the host name does not resolve".into()))?,
        };

        let local = !candidates.is_empty()
            && candidates
                .iter()
                .all(|address| classify(*address) == AddressClass::Loopback);
        if local {
            // `localhost` often gives `::1` first, and most model servers listen on IPv4 only.
            candidates.sort_by_key(IpAddr::is_ipv6);
        }
        // A remote API behind a local proxy is still a remote API.
        let needed = if local && kind != BackendKind::RemoteApi {
            EgressClass::None
        } else {
            EgressClass::Transcripts
        };
        if allowed < needed {
            return Err(InferenceError::EgressDenied { needed, allowed });
        }
        let address = select(&candidates)
            .ok_or_else(|| refused("its address is link-local, reserved or missing"))?;
        if !local && !https {
            return Err(refused("plain HTTP is allowed on loopback only"));
        }
        let path = url.path().trim_end_matches('/');
        let (root, version) = match path.rsplit_once('/') {
            Some((root, last)) if is_version(last) => (root, last),
            _ => (path, "v1"),
        };
        Ok(Self {
            https,
            host: host.to_owned(),
            address: SocketAddr::new(address, port),
            authority: match url.port() {
                Some(port) => format!("{host}:{port}"),
                None => host.to_owned(),
            },
            root: root.to_owned(),
            version: version.to_owned(),
        })
    }
}

fn is_version(segment: &str) -> bool {
    segment
        .strip_prefix('v')
        .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

/// Text sent to this model leaves the machine and may cost money, even through a local port.
pub(crate) fn is_remote_model(model: &ModelDescriptor) -> bool {
    model.backend == BackendKind::RemoteApi || is_ollama_cloud_model(&model.backend_model)
}

/// `ollama` runs some models on its own servers although the endpoint is loopback.
#[must_use]
pub fn is_ollama_cloud_model(model: &str) -> bool {
    model.ends_with("-cloud") || model.ends_with(":cloud")
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    async fn check(
        url: &str,
        kind: BackendKind,
        allowed: EgressClass,
        answer: &[&str],
    ) -> Result<Endpoint, InferenceError> {
        Endpoint::check(url, kind, allowed, async |_, _| {
            Ok(answer.iter().map(|text| text.parse().unwrap()).collect())
        })
        .await
    }

    #[tokio::test]
    async fn fr_038_the_resolved_address_decides() {
        use BackendKind::{LlamaCpp, RemoteApi};
        use EgressClass::{None, Transcripts, Weights};
        let denied = [
            ("http://localhost:8080", LlamaCpp, None, vec!["10.0.0.5"]),
            (
                "http://127.0.0.1.example.com",
                LlamaCpp,
                None,
                vec!["8.8.8.8"],
            ),
            (
                "https://api.example.com/v1",
                RemoteApi,
                None,
                vec!["8.8.8.8"],
            ),
            (
                "https://api.example.com/v1",
                RemoteApi,
                Weights,
                vec!["8.8.8.8"],
            ),
            ("http://192.168.1.4:8080", LlamaCpp, None, vec![]),
            ("http://127.0.0.1:8080", RemoteApi, None, vec![]),
            // One loopback answer does not excuse the other one.
            (
                "https://a.example",
                LlamaCpp,
                None,
                vec!["127.0.0.1", "8.8.8.8"],
            ),
            ("https://a.example", LlamaCpp, None, vec!["169.254.169.254"]),
        ];
        for (url, kind, allowed, answer) in denied {
            let error = check(url, kind, allowed, &answer).await.unwrap_err();
            assert!(
                matches!(error, InferenceError::EgressDenied { needed: Transcripts, allowed: a } if a == allowed),
                "{url}: {error}"
            );
        }
        for (url, answer) in [
            ("http://localhost:8080", vec!["::1", "127.0.0.1"]),
            ("http://127.0.0.1:8080/v1/", vec![]),
            ("http://[::1]:8080", vec![]),
        ] {
            let endpoint = check(url, LlamaCpp, None, &answer).await.unwrap();
            assert!(endpoint.is_loopback() && endpoint.root.is_empty(), "{url}");
        }
        let localhost = check("http://localhost:1", LlamaCpp, None, &["::1", "127.0.0.1"])
            .await
            .unwrap();
        assert!(localhost.address.is_ipv4());
        let remote = check(
            "https://api.example.com/openai/v1",
            RemoteApi,
            Transcripts,
            &["8.8.8.8"],
        )
        .await
        .unwrap();
        assert_eq!(remote.address, "8.8.8.8:443".parse().unwrap());
        assert_eq!(
            (remote.root.as_str(), remote.authority.as_str()),
            ("/openai", "api.example.com")
        );
        for (path, root, version) in [
            ("/v2/", "", "v2"),
            ("/api/v1", "/api", "v1"),
            ("/inference/v10", "/inference", "v10"),
            ("/vault", "/vault", "v1"),
            ("/v", "/v", "v1"),
        ] {
            let url = format!("http://127.0.0.1:1{path}");
            let endpoint = check(&url, LlamaCpp, None, &[]).await.unwrap();
            assert_eq!(
                (endpoint.root.as_str(), endpoint.version.as_str()),
                (root, version)
            );
        }
    }

    #[tokio::test]
    async fn nfr_015_consent_does_not_open_metadata_or_plaintext() {
        for (url, answer) in [
            ("https://a.example", vec!["8.8.8.8", "169.254.169.254"]),
            ("https://a.example", vec!["::ffff:169.254.169.254"]),
            ("https://169.254.169.254", vec![]),
            ("https://[64:ff9b::a9fe:a9fe]", vec![]),
            ("https://a.example", vec![]),
            ("http://a.example", vec!["8.8.8.8"]),
            ("http://10.0.0.5:8080", vec![]),
            ("http://0x7f.1:8080", vec![]),
            ("http://2130706433", vec![]),
            ("http://0177.0.0.1", vec![]),
            ("ftp://127.0.0.1", vec![]),
            ("http://127.0.0.1/?a=b", vec![]),
            ("nonsense", vec![]),
        ] {
            let result = check(
                url,
                BackendKind::RemoteApi,
                EgressClass::Transcripts,
                &answer,
            )
            .await;
            assert!(
                matches!(result, Err(InferenceError::Unsupported { .. })),
                "{url}: {result:?}"
            );
        }
    }

    #[tokio::test]
    async fn net_02_a_name_is_resolved_once() {
        let calls = Cell::new(0);
        let endpoint = Endpoint::check(
            "https://rebind.example",
            BackendKind::RemoteApi,
            EgressClass::Transcripts,
            async |_, _| {
                calls.set(calls.get() + 1);
                let answer = if calls.get() == 1 {
                    "8.8.8.8"
                } else {
                    "169.254.169.254"
                };
                Ok(vec![answer.parse().unwrap()])
            },
        )
        .await
        .unwrap();
        assert_eq!(calls.get(), 1);
        assert_eq!(endpoint.address.ip(), "8.8.8.8".parse::<IpAddr>().unwrap());
    }

    #[tokio::test]
    async fn fr_038_a_remote_api_without_consent_is_not_even_resolved() {
        let error = Endpoint::check(
            "https://openrouter.ai/api/v1",
            BackendKind::RemoteApi,
            EgressClass::Weights,
            async |_, _| panic!("resolved"),
        )
        .await
        .unwrap_err();
        assert!(matches!(error, InferenceError::EgressDenied { .. }));
    }

    #[tokio::test]
    async fn a_password_in_the_url_is_refused_and_not_repeated() {
        let error = check(
            "http://user:hunter2@127.0.0.1:8080",
            BackendKind::LlamaCpp,
            EgressClass::None,
            &[],
        )
        .await
        .unwrap_err();
        assert!(!format!("{error} {error:?}").contains("hunter2"));
    }

    #[test]
    fn ollama_cloud_models_are_known_by_their_tag() {
        assert!(
            is_ollama_cloud_model("gpt-oss:120b-cloud") && is_ollama_cloud_model("glm-5:cloud")
        );
        assert!(!is_ollama_cloud_model("qwen3:8b") && !is_ollama_cloud_model("cloudy:8b"));
    }
}
