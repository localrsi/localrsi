//! Composition root. The only crate that names concrete implementations.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

#[allow(dead_code, reason = "the commands that read these fields are Wave 1")]
mod cli;
#[expect(
    dead_code,
    reason = "`dispatch` calls it once the arguments are mapped, in Wave 1"
)]
mod discover;
mod scaffold;

use std::{io, process::ExitCode};

use clap::Parser;
use localrsi_types::error::LocalRsiError;

use cli::{Cli, Command, Exit};

/// Makes the `monty` memory limit effective in the sandbox worker (SBX-03).
#[global_allocator]
static ALLOCATOR: monty_alloc::LimitedAllocator = monty_alloc::LimitedAllocator;

fn main() -> ExitCode {
    // Both start before `clap`, and the worker before the runtime and the TLS provider (SBX-12).
    let mut arguments = std::env::args_os().skip(1);
    match arguments.next().as_deref().and_then(|first| first.to_str()) {
        Some("__sandbox-worker") => return sandbox_worker(),
        Some("__scaffold-gate") => return scaffold::main(arguments),
        _ => {}
    }
    // `--version`, `--help` and usage errors end the process here (ARC-26).
    let cli = Cli::parse();
    let exit = match start(cli) {
        Ok(exit) => exit,
        Err(error) => {
            eprintln!("error: {error:#}");
            Exit::Failure
        }
    };
    exit.into()
}

fn sandbox_worker() -> ExitCode {
    // 128 MiB for the interpreter plus headroom for decoding Arrow input.
    if monty_alloc::set_hard_limit(Some(192 << 20)).is_err() {
        return ExitCode::FAILURE;
    }
    localrsi_sandbox::worker_main()
}

fn start(cli: Cli) -> anyhow::Result<Exit> {
    install_crypto_provider()?;
    runtime()?.block_on(dispatch(cli.command))
}

/// Scaffold: every command is parsed and refused.
async fn dispatch(command: Command) -> anyhow::Result<Exit> {
    let feature = match command {
        Command::Probe { .. } => "probe",
        Command::Discover(_) => "discover",
        Command::Specialize(_) => "specialize",
        Command::Train(_) => "train",
        Command::Compile(_) => "compile",
        Command::Watch(_) => "watch",
        Command::Cluster(_) => "cluster",
        Command::Tui { .. } => "tui",
        Command::Serve { .. } => "serve",
        Command::Bench(_) => "bench",
    };
    Err(LocalRsiError::NotImplemented { feature }.into())
}

/// ARC-10: few async threads, because CPU work runs on the blocking pool.
fn runtime() -> io::Result<tokio::runtime::Runtime> {
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(cores.min(4))
        .max_blocking_threads(16)
        .enable_all()
        .build()
}

/// One provider for `sqlx`, `reqwest`, `object_store` and `tonic`. Without this call, the first
/// TLS connection panics.
#[expect(
    deprecated,
    reason = "ring has no post-quantum key exchange; see 02-ARCHITECTURE.md, item R-12"
)]
fn install_crypto_provider() -> anyhow::Result<()> {
    let installed = rustls::crypto::ring::default_provider().install_default();
    installed.map_err(|_| anyhow::anyhow!("a TLS provider is already installed"))
}

#[cfg(test)]
mod tests {
    use clap::{CommandFactory, error::ErrorKind};

    use super::*;

    fn parse(line: &str) -> Result<Cli, clap::Error> {
        Cli::try_parse_from(std::iter::once("localrsi").chain(line.split_whitespace()))
    }

    #[test]
    fn the_command_line_is_consistent() {
        Cli::command().debug_assert();
    }

    #[test]
    fn it_has_the_ten_commands_of_the_requirements() {
        let command = Cli::command();
        let names: Vec<&str> = command
            .get_subcommands()
            .map(clap::Command::get_name)
            .collect();
        assert_eq!(
            names,
            [
                "probe",
                "discover",
                "specialize",
                "train",
                "compile",
                "watch",
                "cluster",
                "tui",
                "serve",
                "bench"
            ]
        );
    }

    #[test]
    fn valid_lines_parse() {
        for line in [
            "probe --bench",
            "discover data/ --trajectories 1000 --snapshot --seed 7 --json",
            "discover --resume 0123",
            "discover --replay 0123",
            "specialize train.csv --target churn --group customer --audit-only",
            "train --from-runs a b --tier 2 --from-base --cluster",
            "train --rollback",
            "compile 0123 --finding f1 -o out.yaml",
            "compile --check out.yaml",
            "watch out.yaml --cron 0",
            "watch out.yaml --ledger",
            "cluster init",
            "cluster join host:1 --code 9",
            "cluster status",
            "cluster jaccl plan",
            "cluster jaccl launch --model m",
            "tui",
            "serve --bind 127.0.0.1:1",
            "bench lock",
            "bench b2 --profile gate --dataset d",
            "bench b5 --part b",
            "bench systems",
            "bench gate --release v1",
        ] {
            assert!(parse(line).is_ok(), "{line}: {}", parse(line).unwrap_err());
        }
    }

    #[test]
    fn contradictions_are_usage_errors() {
        for (line, kind) in [
            ("discover", ErrorKind::MissingRequiredArgument),
            ("discover x --resume 1", ErrorKind::ArgumentConflict),
            ("discover x --trajectories 1001", ErrorKind::ValueValidation),
            (
                "discover x --fwer --fdr-method by",
                ErrorKind::ArgumentConflict,
            ),
            ("train", ErrorKind::MissingRequiredArgument),
            ("train --rollback --resume 1", ErrorKind::ArgumentConflict),
            ("compile 1", ErrorKind::MissingRequiredArgument),
            ("watch p --once --cron 0", ErrorKind::ArgumentConflict),
            ("serve --bind localhost", ErrorKind::ValueValidation),
            ("migrate", ErrorKind::InvalidSubcommand),
        ] {
            assert_eq!(parse(line).unwrap_err().kind(), kind, "{line}");
        }
    }

    #[test]
    fn exit_codes_are_the_documented_ones() {
        let codes = [
            Exit::Success,
            Exit::Failure,
            Exit::Usage,
            Exit::Policy,
            Exit::AuditBlocked,
            Exit::Preflight,
            Exit::NoBackend,
            Exit::GateFailed,
            Exit::BenchVoid,
            Exit::WatchAlert,
        ];
        assert_eq!(
            codes.map(|exit| exit as u8),
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 10]
        );
    }
}
