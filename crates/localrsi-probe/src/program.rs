//! Programs of the operating system, by absolute path. `PATH` belongs to whoever starts the
//! process, so nothing is looked up there (P2-L18).

use std::{
    io::Read,
    path::Path,
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

/// Where a program can be. Every path is writable by the administrator only.
pub type Paths = &'static [&'static str];

pub const DF: Paths = &["/bin/df", "/usr/bin/df", "/run/current-system/sw/bin/df"];
pub const NVIDIA_SMI: Paths = &[
    "/usr/bin/nvidia-smi",
    "/usr/lib/wsl/lib/nvidia-smi",
    "/usr/local/nvidia/bin/nvidia-smi",
    "/run/current-system/sw/bin/nvidia-smi",
];
pub const NOTIFYUTIL: Paths = &["/usr/bin/notifyutil"];
pub const PMSET: Paths = &["/usr/bin/pmset"];

pub fn installed(paths: Paths) -> Option<&'static str> {
    paths.iter().copied().find(|path| Path::new(path).is_file())
}

const POLL: Duration = Duration::from_millis(2);
/// For a killed child to end. One that waits in the kernel, for example for a file server that
/// has gone, ends later or never.
const GRACE: Duration = Duration::from_millis(50);
const MAX_OUTPUT: u64 = 64 << 10;

/// Runs one program again and again, with at most one process at a time.
pub struct Program {
    paths: Paths,
    args: &'static [&'static str],
    /// Killed, and still there.
    stuck: Option<Child>,
}

impl Program {
    pub const fn new(paths: Paths, args: &'static [&'static str]) -> Self {
        Self {
            paths,
            args,
            stuck: None,
        }
    }

    /// Standard output. `None` when the program is missing, says something that is not text, or
    /// has not ended at `deadline`; it is killed then. Blocks until `deadline` plus [`GRACE`] at
    /// the latest. The output has to fit into a pipe, a few KiB.
    pub fn output(&mut self, deadline: Instant) -> Option<String> {
        if let Some(child) = &mut self.stuck {
            if matches!(child.try_wait(), Ok(None)) {
                return None;
            }
            self.stuck = None;
        }
        let mut child = Command::new(installed(self.paths)?)
            .args(self.args)
            .env("LC_ALL", "C")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        if !ended(&mut child, deadline) {
            let _ = child.kill();
            if !ended(&mut child, Instant::now() + GRACE) {
                self.stuck = Some(child);
            }
            return None;
        }
        let mut bytes = Vec::new();
        let output = child.stdout.take()?;
        output.take(MAX_OUTPUT).read_to_end(&mut bytes).ok()?;
        String::from_utf8(bytes).ok()
    }
}

fn ended(child: &mut Child, deadline: Instant) -> bool {
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return true,
            Ok(None) if Instant::now() < deadline => std::thread::sleep(POLL),
            _ => return false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SH: Paths = &["/bin/sh"];

    #[test]
    fn p2_l18_programs_have_absolute_paths() {
        for paths in [DF, NVIDIA_SMI, NOTIFYUTIL, PMSET] {
            assert!(paths.iter().all(|path| path.starts_with('/')));
        }
        assert!(installed(DF).is_some());
        assert_eq!(installed(&["/nowhere/df", "/"]), None);
    }

    #[test]
    fn output_is_text_or_nothing() {
        let after = |args| Program::new(SH, args).output(Instant::now() + Duration::from_secs(20));
        assert_eq!(after(&["-c", "echo one; exit 3"]).unwrap(), "one\n");
        assert_eq!(after(&["-c", "printf '\\377'"]), None);
        let mut missing = Program::new(&["/nowhere/sh"], &[]);
        assert_eq!(missing.output(Instant::now()), None);
    }

    #[test]
    fn p2_m1_a_program_that_hangs_is_killed_at_the_deadline() {
        let mut program = Program::new(&["/bin/sleep"], &["600"]);
        for _ in 0..3 {
            let start = Instant::now();
            assert_eq!(program.output(start + Duration::from_millis(60)), None);
            let took = start.elapsed();
            assert!(took >= Duration::from_millis(60), "{took:?}");
            assert!(took < Duration::from_secs(10), "{took:?}");
        }
        if let Some(mut child) = program.stuck {
            // A busy machine did not end it within the grace period. It has been killed.
            assert!(!child.wait().unwrap().success());
        }
    }

    /// A process that cannot be killed is not joined by a second one.
    #[test]
    fn p2_m1_no_second_process_while_the_first_one_is_there() {
        let mut program = Program::new(SH, &["-c", "echo again"]);
        let mut sleep = Command::new("/bin/sleep");
        program.stuck = Some(sleep.arg("600").spawn().unwrap());
        let deadline = || Instant::now() + Duration::from_secs(20);
        assert_eq!(program.output(deadline()), None);
        let child = program.stuck.as_mut().unwrap();
        child.kill().unwrap();
        child.wait().unwrap();
        assert_eq!(program.output(deadline()).unwrap(), "again\n");
    }
}
