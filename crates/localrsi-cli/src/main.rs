//! Composition root. The only crate that names concrete implementations.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

mod app;
mod bench;
mod cli;
mod cluster;
mod crashes;
mod discover;
mod exit;
mod host;
mod model;
mod opening;
mod probe;
mod program;
mod scaffold;
mod serve;
mod specialize;
mod template;
mod train;
mod weights;

use std::{
    backtrace::{Backtrace, BacktraceStatus},
    io::{self, Write},
    panic::PanicHookInfo,
    process::ExitCode,
};

use clap::Parser;
use localrsi_types::redact::Redactor;
use tokio_util::sync::CancellationToken;

use app::App;
use cli::{Cli, Command, Exit};

/// Makes the `monty` memory limit effective in the sandbox worker (SBX-03).
#[global_allocator]
static ALLOCATOR: monty_alloc::LimitedAllocator = monty_alloc::LimitedAllocator;

fn main() -> ExitCode {
    install_panic_hook();
    // Both start before `clap`, and the worker before the runtime and the TLS provider (SBX-12).
    let mut arguments = std::env::args_os().skip(1);
    match arguments.next().as_deref().and_then(|first| first.to_str()) {
        Some("__sandbox-worker") => return sandbox_worker(),
        Some("__scaffold-gate") => return scaffold::main(arguments),
        Some("__swarm-soak") => return bench::soak::main(arguments),
        _ => {}
    }
    // `--version`, `--help` and usage errors end the process here (ARC-26).
    let cli = Cli::parse();
    let exit = match start(cli) {
        Ok(exit) => exit,
        Err(error) => {
            let text = format!("error: {error:#}");
            eprintln!("{}", localrsi_redact::ByteRedactor.redact_str(&text).0);
            exit::exit_of(&error)
        }
    };
    exit.into()
}

/// LOG-07: whatever panics, also inside a library, its message is redacted before it is printed.
/// The release profile aborts on panic, so nothing after this hook could do it. The observatory
/// adds a hook that restores the terminal first and then calls this one.
fn install_panic_hook() {
    // The tables of the redactor are built on first use. Inside the hook is too late for that.
    let _ = localrsi_redact::ByteRedactor.redact_str("password=x");
    std::panic::set_hook(Box::new(|info: &PanicHookInfo<'_>| {
        let thread = std::thread::current();
        let location = info.location().map(ToString::to_string);
        // Only with `RUST_BACKTRACE`, like the hook of the standard library.
        let backtrace = Backtrace::capture();
        let backtrace =
            (backtrace.status() == BacktraceStatus::Captured).then(|| backtrace.to_string());
        let text = panic_text(
            thread.name(),
            location.as_deref(),
            info.payload_as_str(),
            backtrace.as_deref(),
        );
        // Not `eprintln!`, which panics when stderr is closed.
        let _ = io::stderr().lock().write_all(text.as_bytes());
    }));
}

/// The location is a string from the compiler and stays as it is. All else goes through the
/// redactor in full before it is cut, because half a secret may not look like one.
fn panic_text(
    thread: Option<&str>,
    location: Option<&str>,
    message: Option<&str>,
    backtrace: Option<&str>,
) -> String {
    let clean = |text: &str, max: usize| {
        let mut text: String = localrsi_redact::ByteRedactor
            .redact_str(text)
            .0
            .chars()
            .map(|c| match c {
                '\n' | '\t' => c,
                c if c.is_control() => char::REPLACEMENT_CHARACTER,
                c => c,
            })
            .collect();
        if text.len() > max {
            text.truncate(text.floor_char_boundary(max));
            text.push_str(" [cut]");
        }
        text
    };
    let mut text = format!(
        "thread '{}' panicked at {}:\n{}\n",
        clean(thread.unwrap_or("<unnamed>"), 64),
        location.unwrap_or("an unknown place"),
        clean(message.unwrap_or("(the message is not text)"), 4 << 10),
    );
    if let Some(backtrace) = backtrace {
        text.push_str("stack backtrace:\n");
        text.push_str(&clean(backtrace, 64 << 10));
    }
    text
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
    logging();
    runtime()?.block_on(async move {
        let cancel = CancellationToken::new();
        shutdown_on_signal(cancel.clone())?;
        let app = App::new(cli.global, cancel);
        if let Some(file) = &app.config {
            // FR-092 (layered configuration) is not in this build. Refusing is better than
            // silently ignoring a file the operator meant to apply.
            return Err(exit::refuse(
                Exit::Usage,
                format!(
                    "{}: configuration files are not read by this build (FR-092); pass flags",
                    file.display()
                ),
            ));
        }
        // NFR-018: a project of an earlier version may be open to other users of this machine.
        localrsi_swarm::store::private::close(&app.project)?;
        dispatch(&app, cli.command).await
    })
}

/// Logs go to stderr as text. `RUST_LOG` overrides the level.
fn logging() {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_target(false)
        .try_init();
}

/// CP-164: the first `SIGINT` or `SIGTERM` drains the work in flight, which leaves every run
/// resumable. A second one ends the process at once; the state on disk survives that too.
fn shutdown_on_signal(cancel: CancellationToken) -> io::Result<()> {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut interrupt = signal(SignalKind::interrupt())?;
        let mut terminate = signal(SignalKind::terminate())?;
        tokio::spawn(async move {
            for round in 0..2 {
                tokio::select! {
                    _ = interrupt.recv() => {}
                    _ = terminate.recv() => {}
                }
                if round == 0 {
                    eprintln!(
                        "localrsi: stopping; the run stays resumable (signal again to quit now)"
                    );
                    cancel.cancel();
                } else {
                    std::process::exit(i32::from(Exit::Failure as u8));
                }
            }
        });
    }
    #[cfg(not(unix))]
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            cancel.cancel();
        }
    });
    Ok(())
}

async fn dispatch(app: &App, command: Command) -> anyhow::Result<Exit> {
    match command {
        Command::Probe { bench } => probe::run(app, bench).await,
        Command::Discover(args) => discover::run(app, *args).await,
        Command::Specialize(args) => specialize::run(app, *args).await,
        Command::Train(args) => train::run(app, *args).await,
        Command::Compile(args) => program::compile(app, args).await,
        Command::Watch(args) => program::watch(app, args).await,
        Command::Cluster(command) => cluster::run(app, command).await,
        Command::Tui { run_id } => discover::tui(app, run_id).await,
        Command::Serve { bind } => serve::run(app, bind).await,
        Command::Bench(command) => bench::run(app, command).await,
    }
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

    const PASSWORD: &str = "hunter2-correct-horse";

    fn hostile_message() -> String {
        format!(
            "cannot open postgres://app:{PASSWORD}@db.example/sales\u{1b}[2J, password={PASSWORD}"
        )
    }

    #[test]
    fn p2_l19_panic_text_is_redacted_and_keeps_the_location() {
        let message = hostile_message();
        let at = "crates/x/src/lib.rs:7:9";
        let text = panic_text(Some("worker"), Some(at), Some(&message), Some(&message));
        assert!(text.starts_with(&format!("thread 'worker' panicked at {at}:\ncannot open")));
        assert!(text.contains("stack backtrace:\n"));
        assert_eq!(text.matches("[REDACTED").count(), 4, "{text}");
        assert!(!text.contains(PASSWORD) && !text.contains('\u{1b}'));

        // A long message is cut after it has been redacted, so no part of a secret stays.
        for fill in 4_000..4_200 {
            let message = format!("{} password={PASSWORD}", "é".repeat(fill / 2));
            let text = panic_text(None, None, Some(&message), None);
            assert!(text.len() < 4_300 && !text.contains("hunter"), "{text}");
        }
        assert_eq!(
            panic_text(None, None, None, None),
            "thread '<unnamed>' panicked at an unknown place:\n(the message is not text)\n"
        );
    }

    /// The hook itself, in a child process, because it is global to a process.
    #[test]
    fn p2_l19_a_secret_in_a_panic_does_not_reach_stderr() {
        const CHILD: &str = "LOCALRSI_TEST_PANIC_HOOK";
        if std::env::var_os(CHILD).is_some() {
            install_panic_hook();
            panic!("{}", hostile_message());
        }
        let child = |backtrace: &str| {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "--nocapture"])
                .arg("tests::p2_l19_a_secret_in_a_panic_does_not_reach_stderr")
                .env(CHILD, "1")
                .env("RUST_BACKTRACE", backtrace)
                .output()
                .unwrap();
            assert!(!output.status.success());
            let all = [output.stdout, output.stderr.clone()].concat();
            assert!(!String::from_utf8_lossy(&all).contains(PASSWORD));
            String::from_utf8(output.stderr).unwrap()
        };
        let text = child("0");
        assert!(
            text.contains("panicked at crates/localrsi-cli/src/main.rs:"),
            "{text}"
        );
        assert!(
            text.contains("cannot open") && text.contains("[REDACTED"),
            "{text}"
        );
        assert!(!text.contains("stack backtrace"));
        assert!(child("1").contains("stack backtrace:\n"));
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
