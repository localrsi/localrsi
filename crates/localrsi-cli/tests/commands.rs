//! The real binary: exit codes and streams. `LOCALRSI_BIN` selects another build of it.

use std::process::{Command, Output};

fn localrsi(line: &str) -> Output {
    let binary = std::env::var_os("LOCALRSI_BIN");
    let mut command = Command::new(binary.unwrap_or_else(|| env!("CARGO_BIN_EXE_localrsi").into()));
    command.args(line.split_whitespace()).output().unwrap()
}

#[test]
fn version_and_help_succeed() {
    let version = localrsi("--version");
    assert_eq!(version.status.code(), Some(0));
    assert_eq!(
        String::from_utf8(version.stdout).unwrap(),
        format!("localrsi {}\n", env!("CARGO_PKG_VERSION"))
    );
    let help = localrsi("discover --help");
    assert_eq!(help.status.code(), Some(0));
    assert!(
        String::from_utf8(help.stdout)
            .unwrap()
            .contains("--snapshot")
    );
}

#[test]
fn an_unknown_flag_is_a_usage_error() {
    let output = localrsi("discover data --regex");
    assert_eq!(output.status.code(), Some(2));
    assert!(output.stdout.is_empty());
}

/// Bad input is refused with its exit code before any work (`01` section 2.2).
#[test]
fn commands_refuse_bad_input_with_their_exit_codes() {
    let dir = tempfile::tempdir().unwrap();
    let project = dir.path().join("p");
    let project = project.display();
    for (line, code) in [
        (format!("--project {project} --config absent.toml probe"), 2),
        (format!("--project {project} discover"), 2),
        (format!("--project {project} train --rollback"), 2),
        (
            format!("--project {project} compile --check {project}/absent.yaml"),
            1,
        ),
        (format!("--project {project} cluster jaccl plan"), 5),
        (format!("--project {project} bench b2"), 8),
        (format!("--project {project} bench b1 --profile gate"), 5),
    ] {
        let output = localrsi(&line);
        assert_eq!(
            output.status.code(),
            Some(code),
            "{line}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!output.stderr.is_empty(), "{line} says why");
    }
}

/// `07` section 7.4: DataFusion, HiGHS, `monty`, `tonic` and `sqlx` are linked and work.
#[test]
fn the_scaffold_gate_calls_every_heavy_dependency() {
    let dir = tempfile::tempdir().unwrap();
    let output = localrsi(&format!("__scaffold-gate link {}", dir.path().display()));
    let errors = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(0), "{errors}");
    let done: Vec<String> = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(done.len(), 9, "{done:?}");
}
