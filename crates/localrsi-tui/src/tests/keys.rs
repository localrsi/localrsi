use std::sync::Arc;

use localrsi_types::{
    control::{CommandAck, CommandActor, CommandEnvelope, CommandRefusal, ControlCommand as C},
    data::VaultIsolation,
    swarm::{RunPhase, RunStatus, SwarmEventKind},
};
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};

use super::{app_in, support, text};
use crate::{
    app::{App, FindingSort, Machine, Overlay, Tab, Tone},
    feed::Batch,
};

async fn scouting() -> App {
    app_in(RunPhase::Scout, VaultIsolation::Physical).await
}

fn press(app: &mut App, code: KeyCode) -> Option<CommandEnvelope> {
    app.on_key(KeyEvent::new(code, KeyModifiers::NONE))
}

fn key(app: &mut App, c: char) -> Option<C> {
    press(app, KeyCode::Char(c)).map(|envelope| {
        assert_eq!(envelope.actor, CommandActor::Tui);
        envelope.command
    })
}

/// Sends the key and confirms the command as the swarm would.
fn applied(app: &mut App, c: char) -> Option<C> {
    let envelope = press(app, KeyCode::Char(c))?;
    app.on_ack(envelope.command_id, CommandAck::Applied { lsn: 1 });
    Some(envelope.command)
}

fn change(app: &mut App, edit: impl FnOnce(&mut localrsi_types::control::SwarmSnapshot)) {
    let mut next = (*app.snapshot).clone();
    next.seq += 1;
    edit(&mut next);
    app.on_snapshot(Arc::new(next));
}

fn banner(app: &App) -> &str {
    app.banner.as_ref().map_or("", |b| b.text.as_str())
}

#[tokio::test]
async fn tabs_by_number_and_in_turn() {
    let mut app = scouting().await;
    for (c, tab) in ('1'..='5').zip(Tab::ALL) {
        assert_eq!(key(&mut app, c), None);
        assert_eq!(app.tab, tab);
    }
    press(&mut app, KeyCode::Tab);
    assert_eq!(app.tab, Tab::Overview);
    press(&mut app, KeyCode::BackTab);
    assert_eq!(app.tab, Tab::Events);
    key(&mut app, '9');
    assert_eq!(app.tab, Tab::Events);
}

#[tokio::test]
async fn pause_and_resume_follow_the_run() {
    let mut app = scouting().await;
    assert_eq!(applied(&mut app, 'p'), Some(C::Pause));
    assert_eq!(banner(&app), "pause: applied");
    // The snapshot is older than the answer: the next press still means resume.
    assert_eq!(applied(&mut app, 'p'), Some(C::Resume));
    assert_eq!(applied(&mut app, 'p'), Some(C::Pause));
    change(&mut app, |s| s.status = RunStatus::Paused);
    assert!(text(&mut app, 80, 24).contains("‖ paused"));
    assert_eq!(applied(&mut app, 'p'), Some(C::Resume));
    change(&mut app, |s| s.status = RunStatus::Running);
    // Someone else pauses the run.
    change(&mut app, |s| s.status = RunStatus::Paused);
    assert_eq!(key(&mut app, 'p'), Some(C::Resume));
}

#[tokio::test]
async fn a_refused_pause_can_be_repeated() {
    let mut app = scouting().await;
    let envelope = press(&mut app, KeyCode::Char('p')).unwrap();
    app.on_ack(
        envelope.command_id,
        CommandAck::Refused {
            reason: CommandRefusal::Busy,
        },
    );
    assert_eq!(app.banner.as_ref().unwrap().tone, Tone::Bad);
    assert_eq!(banner(&app), "pause: refused, busy");
    assert_eq!(key(&mut app, 'p'), Some(C::Pause));
}

#[tokio::test]
async fn lanes_step_from_the_last_request_and_stay_in_range() {
    let mut app = scouting().await;
    assert_eq!(app.totals.lanes, 16);
    let lanes = |n| Some(C::SetLlmConcurrency { lanes: n });
    assert_eq!(applied(&mut app, '+'), lanes(17));
    assert_eq!(applied(&mut app, '='), lanes(18));
    assert_eq!(applied(&mut app, '-'), lanes(17));
    // A breaker keeps the swarm at 16: count from what it has, not from what was asked.
    change(&mut app, |_| {});
    assert_eq!(applied(&mut app, '-'), lanes(15));
    change(&mut app, |s| {
        s.routes.truncate(1);
        s.routes[0].lanes = 32;
    });
    assert_eq!(key(&mut app, '+'), None, "TierPlan::slots is 32");
    assert!(banner(&app).contains("limit"));
    change(&mut app, |s| s.routes[0].lanes = 1);
    assert_eq!(key(&mut app, '-'), None);
    change(&mut app, |s| s.routes.clear());
    assert_eq!(key(&mut app, '+'), None);
}

#[tokio::test]
async fn islands_are_boosted_and_muted() {
    let mut app = scouting().await;
    key(&mut app, '2');
    key(&mut app, 'j');
    key(&mut app, 'j');
    key(&mut app, 'k');
    press(&mut app, KeyCode::Right);
    assert_eq!(app.selected_island(), Some(2));
    let boost = |factor_milli, epochs| {
        Some(C::BoostIsland {
            island: 2,
            factor_milli,
            epochs,
        })
    };
    assert_eq!(applied(&mut app, 'b'), boost(2_000, 8));
    assert_eq!(
        applied(&mut app, 'm'),
        Some(C::MuteIsland {
            island: 2,
            epochs: None
        })
    );
    change(&mut app, |s| s.islands[2].muted = true);
    assert!(text(&mut app, 80, 24).contains("muted"));
    assert_eq!(applied(&mut app, 'm'), boost(1_000, 1));
    // The selection stays on the island when rows move.
    change(&mut app, |s| {
        s.islands.remove(0);
    });
    assert_eq!(app.selected_island(), Some(2));
    (0..50).for_each(|_| {
        key(&mut app, 'j');
    });
    assert_eq!(app.selected_island(), Some(7));
    change(&mut app, |s| s.islands.clear());
    assert_eq!(key(&mut app, 'b'), None);
    assert_eq!(banner(&app), "the run has no islands yet");
}

#[tokio::test]
async fn an_early_freeze_needs_a_yes() {
    let mut app = scouting().await;
    for other in [
        KeyCode::Char('n'),
        KeyCode::Esc,
        KeyCode::Enter,
        KeyCode::Char('f'),
    ] {
        assert_eq!(press(&mut app, KeyCode::Char('f')), None);
        assert_eq!(app.overlay, Overlay::ConfirmFreeze);
        assert!(text(&mut app, 80, 24).contains("Freeze early?"));
        assert_eq!(press(&mut app, other), None);
        assert_eq!(app.overlay, Overlay::None);
        assert_eq!(banner(&app), "early freeze cancelled");
    }
    // `q` answers the question. It does not quit.
    key(&mut app, 'f');
    key(&mut app, 'q');
    assert!(!app.quit);
    key(&mut app, 'f');
    assert_eq!(key(&mut app, 'y'), Some(C::TriggerEarlyFreeze));
    // The run froze by itself while the question was open.
    key(&mut app, 'f');
    change(&mut app, |s| s.phase = RunPhase::Freeze);
    assert_eq!(key(&mut app, 'y'), None);
    assert!(banner(&app).contains("refused, frozen"));
}

#[tokio::test]
async fn after_the_freeze_only_timing_commands_remain() {
    let mut app = app_in(RunPhase::Gate, VaultIsolation::Physical).await;
    for c in ['b', 'm', '+', '-', 'f'] {
        assert_eq!(key(&mut app, c), None, "{c}");
        assert_eq!(app.overlay, Overlay::None);
        assert!(banner(&app).contains("frozen"), "{c}: {}", banner(&app));
    }
    assert_eq!(key(&mut app, 'p'), Some(C::Pause));
    assert_eq!(key(&mut app, 'w'), Some(C::DumpDiagnostics));
    assert_eq!(key(&mut app, 'd'), Some(C::DrainGracefully));
    change(&mut app, |s| s.status = RunStatus::Completed);
    assert_eq!(key(&mut app, 'd'), None);
    assert_eq!(banner(&app), "the run has ended");
}

#[test]
fn a_read_only_view_sends_nothing() {
    let mut app = App::new(support::run_id(), false, Machine::default());
    for c in "pdwf+-bm".chars() {
        assert_eq!(key(&mut app, c), None);
    }
    key(&mut app, 'p');
    assert!(banner(&app).contains("read-only"));
}

#[tokio::test]
async fn command_ids_differ_within_and_between_sessions() {
    let mut ids = std::collections::HashSet::new();
    for session in 0..3u64 {
        let mut app = scouting().await;
        change(&mut app, |s| s.seq += session);
        for _ in 0..10 {
            let envelope = press(&mut app, KeyCode::Char('w')).unwrap();
            assert!(ids.insert(envelope.command_id));
        }
    }
}

#[tokio::test]
async fn unanswered_commands_are_bounded() {
    let mut app = scouting().await;
    let sent = (0..100).filter(|_| key(&mut app, 'w').is_some()).count();
    assert_eq!(sent, 16);
    assert!(banner(&app).contains("still waiting"));
    app.on_ack(12_345, CommandAck::Applied { lsn: 1 });
    assert_eq!(app.waiting_commands(), 16);
}

#[tokio::test]
async fn help_quit_and_control_c() {
    let mut app = scouting().await;
    key(&mut app, '?');
    assert_eq!(app.overlay, Overlay::Help);
    assert!(text(&mut app, 80, 24).contains("freeze early, asks first"));
    assert_eq!(
        key(&mut app, 'd'),
        None,
        "a key that closes help does no more"
    );
    assert_eq!(app.overlay, Overlay::None);
    assert!(!app.quit);
    key(&mut app, 'q');
    assert!(app.quit);
    for overlay in [
        Overlay::None,
        Overlay::ConfirmFreeze,
        Overlay::Filter,
        Overlay::Help,
    ] {
        let mut app = scouting().await;
        app.overlay = overlay;
        let key = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        assert_eq!(app.on_key(key), None);
        assert!(app.quit);
    }
}

#[tokio::test]
async fn key_releases_are_ignored() {
    let mut app = scouting().await;
    let mut release = KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE);
    release.kind = KeyEventKind::Release;
    assert_eq!(app.on_key(release), None);
    assert_eq!(app.waiting_commands(), 0);
}

#[tokio::test]
async fn findings_sort_and_keep_the_selection() {
    let mut app = scouting().await;
    key(&mut app, '3');
    (0..3).for_each(|_| {
        key(&mut app, 'j');
    });
    let picked = app.selected_finding().unwrap().id;
    for sort in [
        FindingSort::PValue,
        FindingSort::Effect,
        FindingSort::Island,
        FindingSort::Status,
    ] {
        key(&mut app, 's');
        assert_eq!(app.sort, sort);
        assert_eq!(app.selected_finding().unwrap().id, picked);
    }
    key(&mut app, 'G');
    assert_eq!(app.finding, app.order.len() - 1);
    key(&mut app, 'g');
    assert_eq!(app.finding, 0);
}

#[tokio::test]
async fn the_event_filter_takes_text_not_commands() {
    let mut app = scouting().await;
    key(&mut app, '5');
    let all = app.log.matching();
    key(&mut app, '/');
    for c in "dropped p".chars() {
        assert_eq!(key(&mut app, c), None);
    }
    assert_eq!(app.log.needle(), "dropped p");
    (0..20).for_each(|_| {
        press(&mut app, KeyCode::Backspace);
    });
    "PHASE".chars().for_each(|c| {
        key(&mut app, c);
    });
    press(&mut app, KeyCode::Enter);
    assert_eq!(app.overlay, Overlay::None);
    assert!(app.log.matching() < all);
    key(&mut app, '/');
    press(&mut app, KeyCode::Esc);
    assert_eq!(app.log.matching(), all);

    key(&mut app, ' ');
    let held = text(&mut app, 120, 40);
    assert!(held.contains("‖ held, 0 below"), "{held}");
    let seq = app.snapshot.seq + 1_000;
    app.on_events(&Batch {
        events: vec![support::event(
            seq,
            SwarmEventKind::PhaseEntered {
                phase: RunPhase::Report,
            },
        )],
        ..Batch::default()
    });
    let after = text(&mut app, 120, 40);
    assert!(after.contains("‖ held, 1 below"), "{after}");
    assert!(!after.contains("phase report"));
    key(&mut app, 'G');
    let tail = text(&mut app, 120, 40);
    assert!(
        tail.contains("▶ following") && tail.contains("phase report"),
        "{tail}"
    );
}

#[tokio::test]
async fn banners_and_pulses_expire() {
    let mut app = scouting().await;
    app.on_tick(5_000);
    key(&mut app, 'w');
    app.dirty = false;
    app.on_tick(10_999);
    assert!(app.banner.is_some() && !app.dirty);
    app.on_tick(11_000);
    assert!(app.banner.is_none() && app.dirty);

    app.on_events(&Batch {
        events: vec![support::event(
            9_999_999,
            SwarmEventKind::Migrated {
                from: 4,
                to: 6,
                elites: vec![],
            },
        )],
        ..Batch::default()
    });
    assert!(app.pulses(4) && app.pulses(6) && !app.pulses(5));
    app.on_tick(13_000);
    assert!(!app.pulses(4));
    assert_eq!(app.migration.map(|m| (m.from, m.to)), Some((4, 6)));
}

#[tokio::test]
async fn scrolling_past_the_end_comes_back_at_once() {
    let mut app = scouting().await;
    key(&mut app, 'G');
    text(&mut app, 80, 24);
    let bottom = app.scroll[0];
    assert!(bottom > 0 && bottom < 200);
    key(&mut app, 'k');
    text(&mut app, 80, 24);
    assert_eq!(app.scroll[0], bottom - 1);
}
