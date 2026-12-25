//! Live observatory.
//!
//! Drawing and keys run on a thread of their own, so a stalled terminal holds no runtime
//! worker. Store reads and commands run as tasks (`feed`). `App` is plain state between them.
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

use std::{
    future::Future,
    io::{self, IsTerminal},
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

use localrsi_types::{
    control::{CommandAck, CommandEnvelope, CommandRefusal, ControlPort, SnapshotSource},
    hardware::{HardwareProfile, TierPlan},
    id::RunId,
    store::{ProjectStore, RunStore},
    swarm::SwarmEvent,
};
use ratatui::{
    Terminal,
    backend::CrosstermBackend,
    crossterm::{
        event::{self, Event},
        execute, queue,
        terminal::{BeginSynchronizedUpdate, EndSynchronizedUpdate},
    },
};
use tokio::{
    sync::{broadcast, mpsc, oneshot, watch},
    task::JoinSet,
};

mod app;
mod events;
mod feed;
mod fmt;
#[doc(hidden)]
pub mod link_check;
mod meter;
mod model;
mod reader;
mod terminal;
#[cfg(test)]
mod tests;
mod view;

use app::{App, Machine};
use feed::{Batch, Follower};
use meter::Meter;
use model::StoreView;
use terminal::{TerminalGuard, Tty};

pub use meter::resident_bytes;

/// 60 frames per second (NFR-010).
const FRAME: Duration = Duration::from_millis(16);
/// Batches applied per frame, so a long history cannot delay a key.
const BATCHES_PER_FRAME: usize = 4;
const COMMANDS: usize = 16;
/// Between the terminal's library and the terminal.
const WRITE_BUFFER: usize = 1 << 16;
/// Between two counts of the bytes that the screen holds.
const MEASURE: Duration = Duration::from_secs(1);
/// How long a dropped [`run`] waits for the drawing thread to give the terminal back.
const HANDOVER: Duration = Duration::from_millis(500);

/// Attached to the process that owns the run.
pub struct LiveView {
    pub events: broadcast::Receiver<SwarmEvent>,
    pub snapshots: Arc<dyn SnapshotSource>,
    pub control: Arc<dyn ControlPort>,
    pub shutdown: Shutdown,
}

/// Completes when the owner of the run wants the terminal back, for example because the run was
/// cancelled or has failed: `CancellationToken::cancelled_owned`. The view then ends as after a
/// signal. Without it nothing but a key or a signal would end it (`11f`).
pub type Shutdown = Pin<Box<dyn Future<Output = ()> + Send>>;

/// What the training view shows beyond the run store. Every part is optional, and the view
/// names the parts it did not get.
#[derive(Clone, Default)]
pub struct FleetContext {
    pub hardware: Option<HardwareProfile>,
    /// Also bounds the LLM lanes an operator can ask for.
    pub plan: Option<TierPlan>,
    /// Paired nodes.
    pub project: Option<Arc<dyn ProjectStore>>,
}

/// Draws until the user quits. Catches up from `runs.events` after a `Lagged` receive, so it
/// never slows the swarm. With `live = None` it follows a run of another process from the store,
/// read-only.
///
/// `SIGINT`, `SIGTERM`, `SIGHUP` and [`LiveView::shutdown`] end the view and restore the terminal,
/// nothing else. The owner of the run has its own handler, which drains it (CP-164). Without a
/// terminal, a live view returns at once, so a run in the background is not affected.
pub async fn run(run_id: RunId, runs: Arc<dyn RunStore>, live: Option<LiveView>) -> io::Result<()> {
    run_with(run_id, runs, live, FleetContext::default()).await
}

/// [`run`] with the hardware profile, tier plan and paired nodes for the training view.
pub async fn run_with(
    run_id: RunId,
    runs: Arc<dyn RunStore>,
    mut live: Option<LiveView>,
    fleet: FleetContext,
) -> io::Result<()> {
    let shutdown: Shutdown = match &mut live {
        Some(live) => std::mem::replace(&mut live.shutdown, Box::pin(std::future::pending())),
        None => Box::pin(std::future::pending()),
    };
    let has_terminal = io::stdout().is_terminal();
    let is_live = live.is_some();
    if !is_live {
        runs.run(run_id).await.map_err(io::Error::other)?;
    }
    if !has_terminal {
        return if is_live {
            Ok(())
        } else {
            Err(io::Error::other(
                "the observatory needs a terminal on stdout",
            ))
        };
    }

    // Aborted when this function returns or is dropped.
    let mut tasks = JoinSet::new();
    let machine = Machine {
        hardware: fleet.hardware,
        plan: fleet.plan,
    };
    let app = App::new(run_id, is_live, machine);
    let inlets = attach(
        &mut tasks,
        run_id,
        runs,
        live,
        fleet.project,
        Meter::install(),
    );

    let mut signals = Signals::listen()?;
    let (screen, finished) = ScreenThread::start(move |stop| draw_until_quit(app, inlets, stop))?;
    let leave = async {
        tokio::select! {
            () = signals.any() => {}
            () = shutdown => {}
        }
    };
    until_over(screen, finished, leave).await
}

/// Waits until the thread has ended by itself, or until `leave`. Then it has [`HANDOVER`] to give
/// the terminal back.
async fn until_over(
    screen: ScreenThread,
    mut finished: oneshot::Receiver<io::Result<()>>,
    leave: impl Future<Output = ()>,
) -> io::Result<()> {
    let result = tokio::select! {
        result = &mut finished => result,
        () = leave => {
            screen.stop.store(true, Ordering::SeqCst);
            match tokio::time::timeout(HANDOVER, finished).await {
                Ok(result) => result,
                Err(_) => {
                    // Nothing more to wait for: see `Drop`.
                    terminal::release_input();
                    screen.detach();
                    return Ok(());
                }
            }
        }
    };
    // A panic of the thread was printed by the hook. It is not a failure of the run.
    result.unwrap_or(Ok(()))
}

/// Everything the drawing thread reads or writes without waiting.
struct Inlets {
    snapshots: Option<Arc<dyn SnapshotSource>>,
    batches: mpsc::Receiver<Batch>,
    store: watch::Receiver<Arc<StoreView>>,
    commands: mpsc::Sender<CommandEnvelope>,
    acks: mpsc::Receiver<(u64, CommandAck)>,
    meter: Arc<Meter>,
}

fn attach(
    tasks: &mut JoinSet<()>,
    run_id: RunId,
    runs: Arc<dyn RunStore>,
    live: Option<LiveView>,
    project: Option<Arc<dyn ProjectStore>>,
    meter: Arc<Meter>,
) -> Inlets {
    let (batch_out, batches) = mpsc::channel(8);
    let (store_out, store) = watch::channel(Arc::default());
    let (commands, command_in) = mpsc::channel(COMMANDS);
    let (ack_out, acks) = mpsc::channel(COMMANDS);
    let read_only = live.is_none();
    let (events, snapshots) = match live {
        Some(live) => {
            tasks.spawn(feed::send_commands(live.control, command_in, ack_out));
            (Some(live.events), Some(live.snapshots))
        }
        None => (None, None),
    };
    let follower = Follower::new(run_id, Arc::clone(&runs), batch_out, Arc::clone(&meter));
    tasks.spawn(follower.run(events));
    tasks.spawn(reader::poll_store(
        run_id,
        runs,
        project,
        read_only,
        store_out,
        Arc::clone(&meter),
    ));
    Inlets {
        snapshots,
        batches,
        store,
        commands,
        acks,
        meter,
    }
}

impl Inlets {
    /// Moves everything that has arrived into `app`. Never waits.
    fn drain(&mut self, app: &mut App) {
        while let Ok((id, ack)) = self.acks.try_recv() {
            app.on_ack(id, ack);
        }
        if let Some(source) = &self.snapshots {
            app.on_snapshot(source.latest());
        }
        for _ in 0..BATCHES_PER_FRAME {
            let Ok(batch) = self.batches.try_recv() else {
                break;
            };
            app.on_events(&batch);
            self.meter.batch_applied(batch.heap_bytes());
        }
        if self.store.has_changed().unwrap_or(false) {
            let view = Arc::clone(&self.store.borrow_and_update());
            app.on_store(view);
        }
    }

    fn submit(&self, app: &mut App, envelope: CommandEnvelope) {
        let id = envelope.command_id;
        if self.commands.try_send(envelope).is_err() {
            app.on_ack(
                id,
                CommandAck::Refused {
                    reason: CommandRefusal::Busy,
                },
            );
        }
    }
}

/// The thread that owns the terminal. Dropping this stops it and waits for the restoration.
struct ScreenThread {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl ScreenThread {
    /// `draw` returns soon after its flag is set. The receiver gets what it returned.
    fn start(
        draw: impl FnOnce(&AtomicBool) -> io::Result<()> + Send + 'static,
    ) -> io::Result<(Self, oneshot::Receiver<io::Result<()>>)> {
        let (done, finished) = oneshot::channel();
        let stop = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&stop);
        let thread = std::thread::Builder::new()
            .name("localrsi-tui".to_owned())
            .spawn(move || {
                let _ = done.send(draw(&flag));
            })?;
        let screen = Self {
            stop,
            thread: Some(thread),
        };
        Ok((screen, finished))
    }

    /// Lets the thread end by itself.
    fn detach(mut self) {
        self.thread = None;
    }
}

impl Drop for ScreenThread {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let Some(thread) = self.thread.take() else {
            return;
        };
        let deadline = Instant::now() + HANDOVER;
        while !thread.is_finished() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        if thread.is_finished() {
            let _ = thread.join();
        } else {
            // Blocked in a write to a stalled terminal, with stdout locked. Writing here would
            // block too. The thread restores the screen itself if the terminal resumes.
            terminal::release_input();
        }
    }
}

fn draw_until_quit(mut app: App, mut inlets: Inlets, stop: &AtomicBool) -> io::Result<()> {
    let started = Instant::now();
    // Declared first, so it is dropped after the last write of `terminal`.
    let _guard = TerminalGuard::enter(Tty)?;
    let out = io::BufWriter::with_capacity(WRITE_BUFFER, io::stdout());
    let mut terminal = Terminal::new(CrosstermBackend::new(out))?;
    let mut next_frame = started;
    let mut next_measure = started;
    while !app.quit && !stop.load(Ordering::SeqCst) && terminal::is_active() {
        app.on_tick(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX));
        inlets.drain(&mut app);
        let now = Instant::now();
        if now >= next_measure {
            // The library keeps the last frame and the next one.
            let cells = terminal.current_buffer_mut().content.capacity();
            let frames = 2 * cells * size_of::<ratatui::buffer::Cell>();
            inlets
                .meter
                .set_screen(app.heap_bytes() + frames + WRITE_BUFFER);
            next_measure = now + MEASURE;
        }
        if app.dirty && now >= next_frame {
            app.dirty = false;
            queue!(terminal.backend_mut(), BeginSynchronizedUpdate)?;
            terminal.draw(|frame| view::draw(frame, &mut app))?;
            execute!(terminal.backend_mut(), EndSynchronizedUpdate)?;
            app.frames
                .record(u64::try_from(now.elapsed().as_micros()).unwrap_or(u64::MAX));
            next_frame = now + FRAME;
        }
        // Sleeps until a key or the next frame. New data waits for at most one frame.
        let mut wait = next_frame
            .saturating_duration_since(Instant::now())
            .max(Duration::from_millis(1));
        if !app.dirty {
            wait = FRAME;
        }
        while event::poll(wait)? {
            match event::read()? {
                Event::Key(key) => {
                    if let Some(envelope) = app.on_key(key) {
                        inlets.submit(&mut app, envelope);
                    }
                }
                Event::Resize(..) => app.dirty = true,
                _ => {}
            }
            wait = Duration::ZERO;
        }
    }
    Ok(())
}

#[cfg(unix)]
struct Signals([tokio::signal::unix::Signal; 3]);

#[cfg(unix)]
impl Signals {
    fn listen() -> io::Result<Self> {
        use tokio::signal::unix::{SignalKind, signal};
        Ok(Self([
            signal(SignalKind::interrupt())?,
            signal(SignalKind::terminate())?,
            signal(SignalKind::hangup())?,
        ]))
    }

    async fn any(&mut self) {
        let [interrupt, terminate, hangup] = &mut self.0;
        tokio::select! {
            _ = interrupt.recv() => {}
            _ = terminate.recv() => {}
            _ = hangup.recv() => {}
        }
    }
}

#[cfg(not(unix))]
struct Signals;

#[cfg(not(unix))]
impl Signals {
    fn listen() -> io::Result<Self> {
        Ok(Self)
    }

    async fn any(&mut self) {
        let _ = tokio::signal::ctrl_c().await;
    }
}
