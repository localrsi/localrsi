//! A program on a schedule (FR-088).

use std::time::Duration;

use croner::Cron;
use jiff::{Timestamp, ZonedDateTime, tz::TimeZone};
use localrsi_types::{
    error::{Classify, SwarmError},
    program::{CompiledProgram, ProgramHealth},
    store::ProjectStore,
    time::UnixMillis,
};
use tokio_util::sync::CancellationToken;

use super::{
    graph::{self, invalid},
    run::{Executed, Runner, run},
};

/// Timers stand still while the machine sleeps, so the clock on the wall is read this often.
const GLANCE: Duration = Duration::from_secs(20);

pub(crate) struct Watch {
    program: CompiledProgram,
    cron: Cron,
    zone: TimeZone,
}

impl Watch {
    /// Everything that can be wrong with the request is found here, before the first wait.
    pub(crate) fn new(
        program: CompiledProgram,
        cron: &str,
        time_zone: &str,
    ) -> Result<Self, SwarmError> {
        graph::check(&program)?;
        let cron = cron
            .parse()
            .map_err(|error| invalid(format!("the schedule `{cron}` cannot be read: {error}")))?;
        let zone = TimeZone::get(time_zone)
            .map_err(|_| invalid(format!("there is no time zone `{time_zone}`")))?;
        let watch = Self {
            program,
            cron,
            zone,
        };
        watch.next(UnixMillis(0))?;
        Ok(watch)
    }

    fn local(&self, at: UnixMillis) -> Result<ZonedDateTime, SwarmError> {
        let time =
            Timestamp::from_millisecond(at.0).map_err(|_| invalid("the clock is out of range"))?;
        Ok(time.to_zoned_datetime(self.zone.clone()))
    }

    /// First time of the schedule after `at`.
    fn next(&self, at: UnixMillis) -> Result<UnixMillis, SwarmError> {
        let next = self.cron.find_next_occurrence(&self.local(at)?, false);
        let next = next.map_err(|_| invalid("the schedule has no next time"))?;
        Ok(UnixMillis(next.timestamp().as_millisecond()))
    }

    /// Last time of the schedule up to and including `at`.
    fn latest(&self, at: UnixMillis) -> Result<UnixMillis, SwarmError> {
        let latest = self.cron.find_previous_occurrence(&self.local(at)?, true);
        let latest = latest.map_err(|_| invalid("the schedule has no earlier time"))?;
        Ok(UnixMillis(latest.timestamp().as_millisecond()))
    }
}

/// Runs until cancelled. One run at a time: a time that comes up during a run is skipped. After a
/// sleep, only the last of the missed times is made up for.
///
/// A run that fails is logged and the next one tries again, because a source that is down at six
/// may be up at seven. Only the project store has to work, since it says what has been done.
pub(crate) async fn watch(
    watch: Watch,
    runner: &Runner,
    project: &dyn ProjectStore,
    cancel: &CancellationToken,
) -> Result<(), SwarmError> {
    let id = watch.program.program_id;
    project.put_program(&watch.program).await?;
    let now = runner.clock.now();
    // A program that never ran has missed nothing.
    let mut due = watch.next(project.program(id).await?.last_run.unwrap_or(now))?;
    loop {
        if !wait_until(due, runner, cancel).await {
            return Ok(());
        }
        // The previous time exists: `due` is one.
        let at = watch.latest(runner.clock.now())?.max(due);
        if at > due {
            tracing::warn!(program = %id, "scheduled runs were missed; the last one runs now");
        }
        let executed = tokio::select! {
            biased;
            () = cancel.cancelled() => return Ok(()),
            executed = run(&watch.program, at, runner) => executed,
        };
        match executed {
            Ok(Executed::Ran(done)) => {
                let health = done.calibration.health;
                tracing::info!(program = %id, as_of = at.0, fired = ?done.fired, ?health, "program run");
                project.record_program_run(id, at, health).await?;
            }
            Ok(Executed::Drifted(reason)) => {
                tracing::warn!(program = %id, as_of = at.0, reason, "the program did not run");
                project
                    .record_program_run(id, at, ProgramHealth::SchemaDrift)
                    .await?;
            }
            // Not recorded, so a restart before the next time makes up for it.
            Err(error) => {
                tracing::warn!(program = %id, as_of = at.0, class = ?error.class(), %error, "program run failed")
            }
        }
        due = watch.next(at)?;
        let now = runner.clock.now();
        if due <= now {
            tracing::warn!(program = %id, "a scheduled run was skipped: the one before was still running");
            due = watch.next(now)?;
        }
    }
}

/// `false` when cancelled.
async fn wait_until(due: UnixMillis, runner: &Runner, cancel: &CancellationToken) -> bool {
    loop {
        let left = due.0 - runner.clock.now().0;
        if cancel.is_cancelled() {
            return false;
        }
        if left <= 0 {
            return true;
        }
        let left = Duration::from_millis(left.unsigned_abs()).min(GLANCE);
        tokio::select! {
            () = cancel.cancelled() => return false,
            () = tokio::time::sleep(left) => {}
        }
    }
}
