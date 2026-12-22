use std::sync::Arc;

use localrsi_types::{
    data::VaultIsolation,
    num::PValue,
    swarm::{HypothesisStatus, RunPhase, RunStatus},
    verify::VaultVerdict,
};

use super::{app_in, read, screen, support, text};
use crate::app::{App, Machine, Overlay, Tab};

const SIZES: [(u16, u16); 5] = [(80, 24), (120, 40), (200, 60), (240, 70), (30, 10)];

#[tokio::test]
async fn every_view_draws_at_every_size() {
    let landmarks = ["Lanes", "Islands", "Findings", "Trainer", "Events"];
    for phase in [
        RunPhase::Scout,
        RunPhase::Freeze,
        RunPhase::Gate,
        RunPhase::Report,
    ] {
        let mut app = app_in(phase, VaultIsolation::Physical).await;
        for (width, height) in SIZES {
            for (tab, landmark) in Tab::ALL.into_iter().zip(landmarks) {
                app.tab = tab;
                let rows = screen(&mut app, width, height);
                assert_eq!(rows.len(), usize::from(height));
                let text = rows.join("\n");
                // On the smallest screen the funnel comes before the lanes.
                let landmark = if (width, tab) == (30, Tab::Overview) {
                    "Pruning funnel"
                } else {
                    landmark
                };
                assert!(
                    text.contains(landmark),
                    "{phase:?} {tab:?} {width}x{height}\n{text}"
                );
                assert!(text.contains(&format!("{phase:?}")), "{text}");
            }
        }
    }
}

/// Also sizes that no terminal has, and scroll positions far outside.
#[tokio::test]
async fn no_size_panics() {
    let full = app_in(RunPhase::Report, VaultIsolation::Rewriter).await;
    let empty = App::new(support::run_id(), false, Machine::default());
    for mut app in [full, empty] {
        for tab in Tab::ALL {
            app.tab = tab;
            for overlay in [
                Overlay::None,
                Overlay::Help,
                Overlay::ConfirmFreeze,
                Overlay::Filter,
            ] {
                app.overlay = overlay;
                for width in [
                    0, 1, 2, 3, 5, 9, 15, 16, 17, 23, 33, 34, 47, 61, 71, 72, 99, 149,
                ] {
                    for height in [0, 1, 2, 3, 4, 5, 7, 15, 18, 19, 27] {
                        app.scroll = [usize::MAX; 5];
                        app.reveal = true;
                        screen(&mut app, width, height);
                    }
                }
            }
        }
    }
}

#[tokio::test]
async fn certificates_show_exact_p_values_and_isolation() {
    for (isolation, badge) in [
        (VaultIsolation::Physical, "physical split"),
        (VaultIsolation::Rewriter, "fenced PG, rewriter only"),
    ] {
        let mut app = app_in(RunPhase::Report, isolation).await;
        app.tab = Tab::Findings;
        for (width, height) in SIZES {
            let text = text(&mut app, width, height);
            assert!(text.contains("3.75e-7"), "{width}x{height}\n{text}");
            assert!(text.contains(badge), "{width}x{height}\n{text}");
            assert!(
                !text.contains(" 0.0 ") && !text.contains("0.0000"),
                "{text}"
            );
            if height >= 24 {
                assert!(text.contains("BH-FDR look 2: α/2^2 = 0.0125"), "{text}");
                assert!(text.contains("CERTIFIED"), "{text}");
                assert!(text.contains("5 of 8 certified"), "{text}");
                assert!(text.contains("? Simpson unresolved"), "{text}");
            }
        }
    }
}

#[tokio::test]
async fn an_underflowed_p_value_is_not_zero() {
    let mut state = support::filled(RunPhase::Report, VaultIsolation::Physical);
    let p = PValue::from_log10(-1_234.5).unwrap();
    state.hypotheses[0] = support::candidate(0, HypothesisStatus::Certified, p);
    state.certificates[0] =
        support::certificate(0, VaultIsolation::Physical, p, VaultVerdict::Certified);
    let mut app = app_in(RunPhase::Report, VaultIsolation::Physical).await;
    app.on_store(read(state, false).await);
    app.tab = Tab::Findings;
    let text = text(&mut app, 120, 40);
    assert!(text.contains("3.16e-1235"), "{text}");
    assert!(text.contains("3.162278e-1235"), "{text}");
}

#[tokio::test]
async fn nothing_about_the_vault_shows_before_the_gate_closes() {
    for phase in [RunPhase::Scout, RunPhase::Challenge, RunPhase::Gate] {
        let mut app = app_in(phase, VaultIsolation::Physical).await;
        app.tab = Tab::Findings;
        let text = text(&mut app, 200, 60);
        assert!(!text.contains("p vault"), "{text}");
        assert!(!text.contains("CERTIFIED"), "{text}");
        assert!(
            text.contains("Requires at least [▣ physical split]"),
            "{text}"
        );
    }
}

#[tokio::test]
async fn overview_shows_the_control_plane() {
    let mut app = app_in(RunPhase::Scout, VaultIsolation::Physical).await;
    for (width, height) in [(120, 60), (200, 60)] {
        let text = text(&mut app, width, height);
        for part in [
            "LLM ",
            "SQL ",
            "Sandbox ",
            "87.0% of prompt",
            "Rung 2",
            "Finalists",
            "Soft 35 · Hard 45 · Emergency 48 MB",
            "M, this run",
            "4,500",
            "Discovery board",
            "ETL: row count cliff",
            "1,000",
        ] {
            assert!(text.contains(part), "{part}\n{text}");
        }
    }
}

#[tokio::test]
async fn the_join_rate_needs_a_complete_history() {
    let mut app = app_in(RunPhase::Scout, VaultIsolation::Physical).await;
    let mut snapshot = (*app.snapshot).clone();
    snapshot.pools.sql_coalesced = 30;
    app.on_snapshot(Arc::new(snapshot));
    app.sql_steps = 120;
    assert!(text(&mut app, 120, 40).contains("25.0% of 120"));
    app.missed_events = 1;
    let screen = text(&mut app, 120, 40);
    assert!(
        screen.contains("30 queries") && !screen.contains("25.0%"),
        "{screen}"
    );
}

#[tokio::test]
async fn a_selected_island_scrolls_into_view() {
    let mut app = app_in(RunPhase::Scout, VaultIsolation::Physical).await;
    app.tab = Tab::Islands;
    for at in (0..8).chain((0..8).rev()) {
        app.island = at;
        app.reveal = true;
        let screen = text(&mut app, 30, 10);
        assert!(screen.contains(&format!("▸   {at}")), "{screen}");
    }
}

#[tokio::test]
async fn long_text_ends_with_an_ellipsis() {
    let mut app = app_in(RunPhase::Scout, VaultIsolation::Physical).await;
    app.tab = Tab::Findings;
    let rows = screen(&mut app, 80, 24);
    let row = rows.iter().find(|r| r.contains("3.75e-7")).unwrap();
    assert!(row.trim_end().ends_with('…'), "{row}");
}

#[tokio::test]
async fn hostile_names_cannot_reach_the_terminal() {
    let mut app = app_in(RunPhase::Scout, VaultIsolation::Physical).await;
    let mut snapshot = (*app.snapshot).clone();
    snapshot.routes[0].model = "evil\u{1b}[2J\u{202e}model".to_owned();
    app.on_snapshot(Arc::new(snapshot));
    for tab in Tab::ALL {
        app.tab = tab;
        let text = text(&mut app, 200, 60);
        assert!(!text.contains('\u{1b}') && !text.contains('\u{202e}'));
    }
}

#[tokio::test]
async fn training_view_shows_tiers_lag_and_nodes() {
    let mut app = app_in(RunPhase::Scout, VaultIsolation::Physical).await;
    for step in 31..60 {
        let mut state = support::filled(RunPhase::Scout, VaultIsolation::Physical);
        state.checkpoint = Some(support::checkpoint(step));
        app.on_store(read(state, false).await);
    }
    app.tab = Tab::Training;
    let text = text(&mut app, 160, 48);
    for part in [
        "Tier 2 GRPO",
        "TB5 RDMA ready",
        "TB4 LAN only",
        "Reward",
        "▁",
        "lag > 2",
        "1 of 3 workers, dropped",
        "mbp-old",
        "lost",
        "v9, rank 16, 30.0 MB",
        "30 checkpoints seen",
    ] {
        assert!(text.contains(part), "{part}\n{text}");
    }
}

#[tokio::test]
async fn a_view_from_the_store_says_what_it_cannot_know() {
    let mut state = support::filled(RunPhase::Scout, VaultIsolation::Physical);
    state.record = Some(support::record(RunPhase::Scout, RunStatus::Paused, 9));
    let mut app = App::new(support::run_id(), false, Machine::default());
    app.on_store(read(state, true).await);
    let screen = text(&mut app, 120, 40);
    assert!(screen.contains("read-only"), "{screen}");
    assert!(screen.contains("‖ paused"), "{screen}");
    assert!(
        screen.contains("Known only to the process that owns the run."),
        "{screen}"
    );
    assert!(screen.contains("12,345"), "{screen}");
    app.tab = Tab::Training;
    let screen = text(&mut app, 120, 40);
    assert!(screen.contains("No hardware profile"), "{screen}");
}
