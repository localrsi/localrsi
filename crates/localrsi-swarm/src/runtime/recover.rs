//! Rebuilding the state from the log (spec `08`, section 8.1, steps 2 to 4).

use std::sync::Arc;

use localrsi_types::{
    error::{StoreError, SwarmError},
    id::RunId,
};

use super::kernel::replay;
use crate::{
    core::{
        event::{ControlEvent, EpochSummary},
        hash,
        state::{REDUCER_VERSION, RunHeader, SwarmState},
    },
    store::{
        access::conflict,
        control::{ControlStore, LOG_START},
    },
};

const PAGE: u32 = 512;

/// The state after the last durable event, or `None` if the run has no log yet.
///
/// Every mismatch is an error. It means a bug or a damaged file, and going on would make `M`
/// uncertain.
pub(crate) async fn rebuild(
    store: &Arc<dyn ControlStore>,
    run: RunId,
    config: localrsi_types::id::ContentHash,
) -> Result<Option<(RunHeader, SwarmState)>, SwarmError> {
    let (mut log, mut chain) = store.control_log(run, 0, LOG_START, PAGE).await?;
    let Some(first) = log.first() else {
        return Ok(None);
    };
    let ControlEvent::RunOpened { header } = &first.event else {
        return Err(conflict("a control log", "one without its first event").into());
    };
    let header = (**header).clone();
    if header.reducer_version != REDUCER_VERSION {
        let reason = format!(
            "this run was made by version {} of the scheduler and this build has version {REDUCER_VERSION}; \
             start a new run",
            header.reducer_version
        );
        return Err(SwarmError::Config { reason });
    }
    if header.config_hash != config || header.run_id != run {
        return Err(conflict("a run", "a resume with another configuration").into());
    }
    let epochs = Arc::new(store.epochs(run).await?);
    let mut state = Box::new(SwarmState::new(header.clone(), first.at.0));
    let mut lsn = 0;
    while !log.is_empty() {
        lsn += log.len() as u64;
        let known = Arc::clone(&epochs);
        // A page takes milliseconds of computation.
        let page = tokio::task::spawn_blocking(move || {
            let check = |summary: &EpochSummary| {
                let stored = known.get(summary.epoch as usize - 1);
                let same = stored
                    == Some(&(
                        summary.epoch,
                        summary.lsn,
                        summary.state_hash,
                        summary.search_hash,
                    ));
                if same {
                    Ok(())
                } else {
                    Err(differs(summary.epoch))
                }
            };
            replay(&mut state, &log, check).map(|()| state)
        });
        state = page.await.map_err(crate::store::sqlite::backend)??;
        (log, chain) = store.control_log(run, lsn, chain, PAGE).await?;
    }
    if state.epoch as usize - 1 != epochs.len() {
        return Err(differs(state.epoch));
    }
    hash::audit(&state).map_err(|what| conflict("a replayed state", what))?;
    let tally = store.tally(run).await?;
    let counters = &state.counters;
    let of_state = (
        counters.m_run,
        counters.m_run,
        state.hyps.rows.len() as u64,
        u64::from(counters.scouts + counters.skeptics),
    );
    if of_state != (tally.m_run, tally.rows, tally.claims, tally.agents) || state.lsn != tally.lsn {
        return Err(conflict("the replayed counts", "other counts in the tables").into());
    }
    Ok(Some((header, *state)))
}

fn differs(epoch: u32) -> SwarmError {
    StoreError::IllegalTransition {
        from: format!("epoch {epoch} in the log"),
        to: "another state in the replay".to_owned(),
    }
    .into()
}
