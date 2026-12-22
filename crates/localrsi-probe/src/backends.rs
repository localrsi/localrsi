//! FR-004: installed and running inference backends.

use std::{
    net::{Ipv4Addr, SocketAddr},
    path::PathBuf,
    time::Duration,
};

use localrsi_types::{hardware::BackendInstall, inference::BackendKind};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
    task::spawn_blocking,
    time::timeout,
};

/// Per request, connection included.
const PORT_TIMEOUT: Duration = Duration::from_millis(200);
/// A model list is small. A server that sends more is cut off.
const MAX_RESPONSE: u64 = 256 * 1024;

const BINARIES: [(BackendKind, &str); 5] = [
    (BackendKind::MlxLm, "mlx_lm.server"),
    (BackendKind::LlamaCpp, "llama-server"),
    (BackendKind::MuseInference, "muse-inference"),
    (BackendKind::Vllm, "vllm"),
    (BackendKind::Ollama, "ollama"),
];

/// `mlx_lm.server` and `llama-server` share 8080. vLLM and `muse-inference` share 8000.
const PORTS: [u16; 2] = [8080, 8000];
const OLLAMA_PORT: u16 = 11434;

pub async fn detect() -> Vec<BackendInstall> {
    let ((first, second), ollama, installed) = tokio::join!(
        async { tokio::join!(openai_server(PORTS[0]), openai_server(PORTS[1])) },
        ollama_server(OLLAMA_PORT),
        spawn_blocking(|| {
            let path = std::env::var_os("PATH").unwrap_or_default();
            installed(&std::env::split_paths(&path).collect::<Vec<_>>())
        }),
    );
    let running: Vec<_> = [first, second, ollama].into_iter().flatten().collect();
    merge(&installed.unwrap_or_default(), &running)
}

/// One entry per kind, in the order of [`BINARIES`].
fn merge(installed: &[BackendKind], running: &[BackendInstall]) -> Vec<BackendInstall> {
    BINARIES
        .iter()
        .filter_map(|(kind, _)| {
            let server = running.iter().find(|server| server.kind == *kind).cloned();
            server.or_else(|| {
                installed.contains(kind).then_some(BackendInstall {
                    kind: *kind,
                    version: None,
                    endpoint: None,
                })
            })
        })
        .collect()
}

fn installed(directories: &[PathBuf]) -> Vec<BackendKind> {
    BINARIES
        .iter()
        .filter(|(_, name)| {
            directories
                .iter()
                .any(|directory| is_executable(&directory.join(name)))
        })
        .map(|(kind, _)| *kind)
        .collect()
}

fn is_executable(path: &std::path::Path) -> bool {
    let Ok(metadata) = path.metadata() else {
        return false;
    };
    #[cfg(unix)]
    let runnable = std::os::unix::fs::PermissionsExt::mode(&metadata.permissions()) & 0o111 != 0;
    #[cfg(not(unix))]
    let runnable = true;
    metadata.is_file() && runnable
}

async fn openai_server(port: u16) -> Option<BackendInstall> {
    let models = get(port, "/v1/models").await?;
    let kind = identify(&models)?;
    let version = match kind {
        BackendKind::Vllm => get(port, "/version").await.and_then(|body| version(&body)),
        _ => None,
    };
    Some(running(kind, version, port))
}

async fn ollama_server(port: u16) -> Option<BackendInstall> {
    let version = version(&get(port, "/api/version").await?)?;
    Some(running(BackendKind::Ollama, Some(version), port))
}

fn running(kind: BackendKind, version: Option<String>, port: u16) -> BackendInstall {
    BackendInstall {
        kind,
        version,
        endpoint: Some(format!("http://127.0.0.1:{port}")),
    }
}

/// Tells servers apart by their model list, since they share ports.
fn identify(body: &str) -> Option<BackendKind> {
    let list: serde_json::Value = serde_json::from_str(body).ok()?;
    let models = list.get("data")?.as_array()?;
    let first = models.first();
    let text = |key: &str| first.and_then(|model| model.get(key)?.as_str());
    match text("owned_by") {
        Some("llamacpp") => Some(BackendKind::LlamaCpp),
        Some("vllm") => Some(BackendKind::Vllm),
        _ if text("id").is_some_and(|id| {
            let id = id.to_ascii_lowercase();
            id.starts_with("glimmer") || id.starts_with("muse-glimmer")
        }) =>
        {
            Some(BackendKind::MuseInference)
        }
        // `mlx_lm.server` names no owner.
        None if list.get("object")?.as_str() == Some("list") => Some(BackendKind::MlxLm),
        _ => None,
    }
}

/// `version` of a JSON object, if it looks like one. It is printed, so nothing else passes.
fn version(body: &str) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(body).ok()?;
    let text = value.get("version")?.as_str()?;
    let plain = |b: u8| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'+' | b'_');
    ((1..=40).contains(&text.len()) && text.bytes().all(plain)).then(|| text.to_owned())
}

/// Body of a 200 answer from a loopback port. Redirects are not followed.
async fn get(port: u16, path: &str) -> Option<String> {
    let request = async {
        let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
        let mut stream = TcpStream::connect(address).await.ok()?;
        let head = format!(
            "GET {path} HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\nAccept: application/json\r\n\
             Connection: close\r\n\r\n"
        );
        stream.write_all(head.as_bytes()).await.ok()?;
        let mut response = vec![];
        stream
            .take(MAX_RESPONSE)
            .read_to_end(&mut response)
            .await
            .ok()?;
        String::from_utf8(response).ok()
    };
    let response = timeout(PORT_TIMEOUT, request).await.ok()??;
    let (head, body) = response.split_once("\r\n\r\n")?;
    let status = head.split_whitespace().nth(1)?;
    // An HTTP/1.0 request forbids a chunked answer, but not every server knows that.
    (status == "200").then(|| {
        let start = body.find('{').unwrap_or(0);
        let end = body.rfind('}').map_or(body.len(), |end| end + 1);
        body.get(start..end).unwrap_or_default().to_owned()
    })
}

#[cfg(test)]
mod tests {
    use tokio::net::TcpListener;

    use super::*;

    async fn serve(answers: Vec<&'static str>) -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            for body in answers {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut request = [0; 1024];
                let _ = stream.read(&mut request).await;
                let answer = format!("HTTP/1.1 200 OK\r\nServer: x\r\n\r\n{body}");
                stream.write_all(answer.as_bytes()).await.unwrap();
            }
        });
        port
    }

    #[test]
    fn fr_004_servers_are_told_apart() {
        for (body, kind) in [
            (
                r#"{"object":"list","data":[{"id":"m","owned_by":"llamacpp"}]}"#,
                Some(BackendKind::LlamaCpp),
            ),
            (
                r#"{"object":"list","data":[{"id":"m","owned_by":"vllm"}]}"#,
                Some(BackendKind::Vllm),
            ),
            (
                r#"{"object":"list","data":[{"id":"glimmer_1_5"}]}"#,
                Some(BackendKind::MuseInference),
            ),
            (
                r#"{"object":"list","data":[{"id":"mlx-community/x","created":1}]}"#,
                Some(BackendKind::MlxLm),
            ),
            (
                r#"{"object":"list","data":[{"id":"m","owned_by":"else"}]}"#,
                None,
            ),
            (r#"{"hello":"world"}"#, None),
            ("<html>", None),
        ] {
            assert_eq!(identify(body), kind, "{body}");
        }
    }

    #[tokio::test]
    async fn fr_004_a_running_server_has_an_endpoint_and_version() {
        let models = r#"{"object":"list","data":[{"id":"m","owned_by":"vllm"}]}"#;
        let port = serve(vec![models, r#"{"version":"0.9.1"}"#]).await;
        let found = openai_server(port).await.unwrap();
        assert_eq!(found.kind, BackendKind::Vllm);
        assert_eq!(found.version.as_deref(), Some("0.9.1"));
        assert_eq!(found.endpoint, Some(format!("http://127.0.0.1:{port}")));

        let port = serve(vec!["{\"version\":\"0.12.0\"}"]).await;
        let found = ollama_server(port).await.unwrap();
        assert_eq!(found.version.as_deref(), Some("0.12.0"));
        let port = serve(vec!["{\"version\":\"\\u001b[31m\"}"]).await;
        assert_eq!(ollama_server(port).await, None);
    }

    #[tokio::test]
    async fn fr_004_a_silent_port_times_out() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let silent = tokio::spawn(async move {
            let _open = listener.accept().await;
            std::future::pending::<()>().await;
        });
        assert_eq!(openai_server(port).await, None);
        silent.abort();
    }

    #[test]
    fn fr_004_binaries_and_servers_merge_into_one_entry() {
        let server = running(BackendKind::Ollama, Some("1".into()), OLLAMA_PORT);
        let merged = merge(
            &[BackendKind::Ollama, BackendKind::LlamaCpp],
            std::slice::from_ref(&server),
        );
        assert_eq!(merged.len(), 2);
        assert_eq!(merged[0].kind, BackendKind::LlamaCpp);
        assert_eq!(merged[0].endpoint, None);
        assert_eq!(merged[1], server);
        // This test binary is executable, its directory is not a file, and the name must match.
        let here = std::env::current_exe().unwrap();
        assert!(is_executable(&here) && !is_executable(here.parent().unwrap()));
        assert_eq!(installed(&[here.parent().unwrap().to_owned()]), []);
    }
}
