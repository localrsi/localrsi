//! `localrsi __scaffold-gate`, the measurements of `07` section 7.4. Phase 3B only.
//!
//! - `link <dir>` calls every heavy dependency once, so the linker keeps all of them and the size
//!   of the binary is honest.
//! - `soak <dir> <agents> <seconds> <seed> [linked]` runs the memory load. With `linked`, the
//!   calls of `link` come first, so their memory counts too.

use std::{
    ffi::OsString,
    net::Ipv4Addr,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::ExitCode,
};

use anyhow::{Context, anyhow, bail, ensure};
use localrsi_sandbox::WorkerSandbox;
use localrsi_swarm::soak::{self, Load};
use localrsi_types::{error::Cause, sandbox::SandboxLimits};
use tokio_util::sync::CancellationToken;

use crate::{install_crypto_provider, runtime};

pub fn main(arguments: impl Iterator<Item = OsString>) -> ExitCode {
    let arguments: Vec<String> = arguments
        .filter_map(|word| word.into_string().ok())
        .collect();
    match run(&arguments) {
        Ok(report) => {
            println!("{report}");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("scaffold gate: {error:#}");
            ExitCode::FAILURE
        }
    }
}

fn run(arguments: &[String]) -> anyhow::Result<String> {
    tracing_subscriber::fmt()
        .json()
        .with_env_filter(tracing_subscriber::EnvFilter::try_new("warn")?)
        .with_writer(std::io::stderr)
        .try_init()
        .map_err(|error| anyhow!(error))?;
    install_crypto_provider()?;
    let runtime = runtime()?;
    match arguments {
        [mode, dir] if mode == "link" => {
            let done = runtime.block_on(link(&PathBuf::from(dir)))?;
            Ok(serde_json::to_string_pretty(&done)?)
        }
        [mode, dir, agents, seconds, seed, rest @ ..] if mode == "soak" => {
            let dir = PathBuf::from(dir);
            let load = Load {
                agents: agents.parse()?,
                seconds: seconds.parse()?,
                seed: seed.parse()?,
            };
            match rest {
                [] => {}
                [linked] if linked == "linked" => {
                    runtime.block_on(link(&dir.join("link")))?;
                }
                _ => bail!("unknown argument"),
            }
            let report = runtime.block_on(soak::run(&dir.join("project"), load));
            Ok(serde_json::to_string(&report.map_err(cause)?)?)
        }
        _ => bail!("usage: link <dir> | soak <dir> <agents> <seconds> <seed> [linked]"),
    }
}

fn cause(cause: Cause) -> anyhow::Error {
    anyhow!(cause)
}

async fn link(dir: &Path) -> anyhow::Result<Vec<String>> {
    std::fs::create_dir_all(dir)?;
    let mut done = vec![
        localrsi_data_fabric::link_check::datafusion(dir)
            .await
            .map_err(cause)
            .context("datafusion")?,
        localrsi_data_fabric::link_check::clients()
            .await
            .map_err(cause)
            .context("clients")?,
        localrsi_swarm::link_check::sqlite(&dir.join("project"))
            .await
            .map_err(cause)
            .context("sqlite")?,
        localrsi_swarm::link_check::schedule()
            .map_err(cause)
            .context("schedule")?,
        localrsi_cluster::link_check::tonic()
            .await
            .map_err(cause)
            .context("tonic")?,
        localrsi_tui::link_check::frame().context("ratatui")?,
    ];
    let solved = tokio::task::spawn_blocking(localrsi_verifier::link_check::highs).await?;
    done.push(solved.map_err(cause).context("highs")?);
    done.push(monty().await.context("monty")?);
    done.push(http().await.context("http")?);
    Ok(done)
}

/// In a supervised worker, like all `monty` code.
async fn monty() -> anyhow::Result<String> {
    let sandbox = WorkerSandbox::new(std::env::current_exe()?, NonZeroUsize::MIN);
    let limits = SandboxLimits::default();
    let value = sandbox
        .evaluate("sum([i * i for i in range(10)])", &limits)
        .await?;
    ensure!(value == "285", "monty returned {value}");
    Ok("monty in a sandbox worker".to_owned())
}

/// The router that `serve` will use, and the client of the model backends.
async fn http() -> anyhow::Result<String> {
    let health = || async { axum::Json(serde_json::json!({ "ok": true })) };
    let router = axum::Router::new().route("/health", axum::routing::get(health));
    let listener = tokio::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await?;
    let address = listener.local_addr()?;
    let stop = CancellationToken::new();
    let stopped = stop.clone().cancelled_owned();
    let server = tokio::spawn(async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(stopped)
            .await
    });
    let result = localrsi_inference::link_check::http(address).await;
    stop.cancel();
    server.await??;
    result.map_err(cause)
}
