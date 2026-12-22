//! Phase 3B only: one `reqwest` call, so that the linker keeps the HTTP client (`02` ARC-28).

use localrsi_types::error::Cause;

/// Sends a request to `address` on loopback and returns the status. The process must have
/// installed its TLS provider.
pub async fn http(address: std::net::SocketAddr) -> Result<String, Cause> {
    let client = reqwest::Client::builder().no_proxy().build()?;
    let response = client
        .get(format!("http://{address}/health"))
        .send()
        .await?;
    let body: serde_json::Value = response.json().await?;
    if body == serde_json::json!({ "ok": true }) {
        Ok("reqwest and axum HTTP round trip".to_owned())
    } else {
        Err(format!("unexpected body {body}").into())
    }
}
