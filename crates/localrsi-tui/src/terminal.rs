//! Terminal ownership. Whatever ends the observatory, the shell gets its terminal back.

use std::{
    io::{self, Write},
    sync::{
        Once,
        atomic::{AtomicBool, Ordering},
    },
};

use ratatui::crossterm::{
    cursor::{Hide, Show},
    execute, queue,
    style::ResetColor,
    terminal::{
        EndSynchronizedUpdate, EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode,
        enable_raw_mode,
    },
};

/// Set while the terminal is in raw mode on the alternate screen.
static ACTIVE: AtomicBool = AtomicBool::new(false);
static HOOK: Once = Once::new();

pub trait Screen {
    fn enter(&mut self) -> io::Result<()>;
    /// Called once for each `enter`, also for one that failed halfway. Ignores errors, because
    /// each part of the restoration has to be tried.
    fn leave(&mut self);
}

/// Restores the terminal when dropped.
pub struct TerminalGuard<S: Screen>(S);

impl<S: Screen> TerminalGuard<S> {
    pub fn enter(screen: S) -> io::Result<Self> {
        // The guard exists before `enter`, so a failure inside it restores too.
        let mut guard = Self(screen);
        guard.0.enter()?;
        Ok(guard)
    }
}

impl<S: Screen> Drop for TerminalGuard<S> {
    fn drop(&mut self) {
        self.0.leave();
    }
}

/// The process's terminal.
pub struct Tty;

impl Screen for Tty {
    fn enter(&mut self) -> io::Result<()> {
        // The release profile aborts on panic, so no destructor runs. The hook does. It prints
        // nothing itself: the message is the business of the hook that was there before, which
        // redacts it (LOG-07).
        HOOK.call_once(|| {
            let previous = std::panic::take_hook();
            std::panic::set_hook(Box::new(move |info| {
                restore();
                previous(info);
            }));
        });
        ACTIVE.store(true, Ordering::SeqCst);
        enable_raw_mode()?;
        execute!(io::stdout(), EnterAlternateScreen, Hide)
    }

    fn leave(&mut self) {
        restore();
    }
}

/// Whether a panic elsewhere in the process has already given the terminal back.
#[must_use]
pub fn is_active() -> bool {
    ACTIVE.load(Ordering::SeqCst)
}

/// Does nothing unless [`Tty`] is entered. Safe to call from any thread and more than once.
pub fn restore() {
    if ACTIVE.swap(false, Ordering::SeqCst) {
        let _ = write_restore(&mut io::stdout());
        let _ = disable_raw_mode();
    }
}

/// Ends raw mode without writing, so it works while the terminal accepts no output.
pub fn release_input() {
    if is_active() {
        let _ = disable_raw_mode();
    }
}

fn write_restore(out: &mut impl Write) -> io::Result<()> {
    queue!(
        out,
        EndSynchronizedUpdate,
        ResetColor,
        LeaveAlternateScreen,
        Show
    )?;
    out.flush()
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU32;

    use super::*;

    struct Fake<'a> {
        left: &'a AtomicU32,
        fail: bool,
    }

    impl Screen for Fake<'_> {
        fn enter(&mut self) -> io::Result<()> {
            if self.fail {
                Err(io::Error::other("no terminal"))
            } else {
                Ok(())
            }
        }

        fn leave(&mut self) {
            self.left.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn leaves_once_on_return_error_and_panic() {
        let left = AtomicU32::new(0);
        let fake = |fail| Fake { left: &left, fail };
        drop(TerminalGuard::enter(fake(false)).unwrap());
        assert_eq!(left.load(Ordering::SeqCst), 1);

        assert!(TerminalGuard::enter(fake(true)).is_err());
        assert_eq!(left.load(Ordering::SeqCst), 2);

        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = TerminalGuard::enter(fake(false)).unwrap();
            panic!("inside a frame");
        }));
        assert!(caught.is_err());
        assert_eq!(left.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn restore_sequence_leaves_the_alternate_screen_and_shows_the_cursor() {
        let mut bytes = Vec::new();
        write_restore(&mut bytes).unwrap();
        let text = String::from_utf8(bytes).unwrap();
        let leave = text.find("\u{1b}[?1049l").unwrap();
        let show = text.find("\u{1b}[?25h").unwrap();
        assert!(leave < show);
        assert!(text.contains("\u{1b}[?2026l"));
    }

    /// The hook of [`Tty`] gives the terminal back first and then calls the one before it, which
    /// prints the message (P2-L19). In a child process, because a hook is global.
    #[test]
    fn p2_l19_the_hook_restores_the_terminal_and_then_calls_the_one_before() {
        const CHILD: &str = "LOCALRSI_TEST_TERMINAL_HOOK";
        if std::env::var_os(CHILD).is_some() {
            std::panic::set_hook(Box::new(|_| {
                let _ = io::stdout().write_all(b"<the hook of main>");
            }));
            // Fails without a terminal, after the hook is in place.
            let _ = Tty.enter();
            panic!("inside a frame");
        }
        let name = "terminal::tests::\
                    p2_l19_the_hook_restores_the_terminal_and_then_calls_the_one_before";
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--nocapture"])
            .env(CHILD, "1")
            .stdin(std::process::Stdio::null())
            .output()
            .unwrap();
        assert!(!child.status.success());
        let text = String::from_utf8_lossy(&child.stdout);
        let restored = text.find("\u{1b}[?1049l").unwrap();
        let printed = text.find("<the hook of main>").unwrap();
        assert!(restored < printed, "{text:?}");
        let all = [child.stdout.as_slice(), &child.stderr].concat();
        assert!(!String::from_utf8_lossy(&all).contains("inside a frame"));
    }

    #[test]
    fn restore_without_a_terminal_is_a_no_op() {
        assert!(!is_active());
        restore();
        assert!(!is_active());
    }
}
