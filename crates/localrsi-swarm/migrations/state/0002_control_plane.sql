-- Spec 08. No released version has written `archive_cells`, so it is replaced, not converted.
DROP TABLE archive_cells;
CREATE TABLE archive_cells (
    run_id           BLOB    NOT NULL REFERENCES runs (run_id),
    island           INTEGER NOT NULL CHECK (island >= 0),
    entity           TEXT    NOT NULL,
    measure_family   TEXT    NOT NULL,
    method           TEXT    NOT NULL,
    effect_band      INTEGER NOT NULL CHECK (effect_band BETWEEN 0 AND 9),
    complexity_band  INTEGER NOT NULL CHECK (complexity_band BETWEEN 0 AND 3),
    schema_version   INTEGER NOT NULL CHECK (schema_version >= 2),
    elite            BLOB    NOT NULL REFERENCES hypotheses (hypothesis_id),
    score            REAL    NOT NULL,
    visits           INTEGER NOT NULL DEFAULT 1 CHECK (visits >= 1),
    PRIMARY KEY (run_id, island, entity, measure_family, method, effect_band, complexity_band)
) STRICT, WITHOUT ROWID;

ALTER TABLE agents ADD COLUMN archetype TEXT NOT NULL DEFAULT 'hypothesis_scout' CHECK (archetype IN
    ('hypothesis_scout', 'feature_engineer', 'anomaly_hunter', 'causal_prober', 'skeptic'));
ALTER TABLE agents ADD COLUMN rung INTEGER NOT NULL DEFAULT 0 CHECK (rung BETWEEN 0 AND 2);
ALTER TABLE agents ADD COLUMN stop_reason TEXT CHECK (stop_reason IN
    ('rung_pruned', 'novelty_stall', 'invalid_actions', 'security', 'invalidated', 'run_budget',
     'phase_ended', 'operator', 'shutdown'));

ALTER TABLE steps ADD COLUMN visible_epoch INTEGER CHECK (visible_epoch >= 0);
ALTER TABLE steps ADD COLUMN applied_epoch INTEGER CHECK (applied_epoch > visible_epoch);
ALTER TABLE steps ADD COLUMN tool_deadline INTEGER NOT NULL DEFAULT 0 CHECK (tool_deadline IN (0, 1));
-- PolicyTag of a model step.
ALTER TABLE steps ADD COLUMN base_weights_hash BLOB CHECK (length(base_weights_hash) = 32);
ALTER TABLE steps ADD COLUMN adapter_hash BLOB CHECK (length(adapter_hash) = 32);
ALTER TABLE steps ADD COLUMN adapter_version INTEGER NOT NULL DEFAULT 0 CHECK (adapter_version >= 0);
CREATE INDEX steps_by_epoch ON steps (run_id, applied_epoch, step_id) WHERE applied_epoch IS NOT NULL;

-- The input of the reducer. Replaying it rebuilds the state.
CREATE TABLE control_log (
    run_id     BLOB    NOT NULL REFERENCES runs (run_id),
    lsn        INTEGER NOT NULL CHECK (lsn >= 1),
    at_ms      INTEGER NOT NULL,
    epoch      INTEGER NOT NULL CHECK (epoch >= 1),
    kind       TEXT    NOT NULL,
    body_json  TEXT    NOT NULL CHECK (json_valid(body_json)),
    chain      BLOB    NOT NULL CHECK (length(chain) = 32),
    PRIMARY KEY (run_id, lsn)
) STRICT, WITHOUT ROWID;

CREATE TABLE epochs (
    run_id         BLOB    NOT NULL REFERENCES runs (run_id),
    epoch          INTEGER NOT NULL CHECK (epoch >= 1),
    closed_lsn     INTEGER NOT NULL CHECK (closed_lsn >= 1),
    closed_by      TEXT    NOT NULL CHECK (closed_by IN ('turns', 'time', 'idle', 'phase', 'operator', 'memory')),
    turns          INTEGER NOT NULL CHECK (turns >= 0),
    -- Inputs that come from the machine (CP-19a).
    active_target  INTEGER NOT NULL CHECK (active_target >= 0),
    routes_up      INTEGER NOT NULL CHECK (routes_up >= 0),
    islands_held   INTEGER NOT NULL CHECK (islands_held >= 0),
    state_hash     BLOB    NOT NULL CHECK (length(state_hash) = 32),
    search_hash    BLOB    NOT NULL CHECK (length(search_hash) = 32),
    PRIMARY KEY (run_id, epoch)
) STRICT, WITHOUT ROWID;

CREATE TABLE blackboard_cards (
    run_id           BLOB    NOT NULL REFERENCES runs (run_id),
    card_id          BLOB    NOT NULL CHECK (length(card_id) = 16),
    partition        TEXT    NOT NULL CHECK (partition IN ('discovery', 'fit')),
    kind             TEXT    NOT NULL CHECK (kind IN
                         ('etl_outage', 'confounder', 'leaky_column', 'dead_join', 'null_area', 'verified')),
    body_json        TEXT    NOT NULL CHECK (json_valid(body_json) AND length(body_json) <= 512),
    receipt_hash     BLOB    NOT NULL REFERENCES verification_receipts (receipt_hash),
    island           INTEGER NOT NULL CHECK (island >= 0),
    support          INTEGER NOT NULL CHECK (support >= 1),
    created_epoch    INTEGER NOT NULL CHECK (created_epoch >= 1),
    confirmed_epoch  INTEGER NOT NULL CHECK (confirmed_epoch >= created_epoch),
    evicted_epoch    INTEGER,
    PRIMARY KEY (run_id, card_id)
) STRICT, WITHOUT ROWID;

CREATE TRIGGER control_log_no_update BEFORE UPDATE ON control_log
BEGIN SELECT RAISE(ABORT, 'control_log is append-only'); END;
CREATE TRIGGER control_log_no_delete BEFORE DELETE ON control_log
BEGIN SELECT RAISE(ABORT, 'control_log is append-only'); END;
CREATE TRIGGER epochs_no_update BEFORE UPDATE ON epochs
BEGIN SELECT RAISE(ABORT, 'epochs is append-only'); END;
CREATE TRIGGER epochs_no_delete BEFORE DELETE ON epochs
BEGIN SELECT RAISE(ABORT, 'epochs is append-only'); END;

-- After the freeze nothing new may enter the search (CP-77). Status updates of existing
-- hypotheses stay possible. An upsert of an existing row also fires BEFORE INSERT, hence the
-- second condition.
CREATE TRIGGER hypotheses_closed BEFORE INSERT ON hypotheses
WHEN EXISTS (SELECT 1 FROM freezes WHERE run_id = NEW.run_id)
 AND NOT EXISTS (SELECT 1 FROM hypotheses WHERE hypothesis_id = NEW.hypothesis_id)
BEGIN SELECT RAISE(ABORT, 'the run is frozen: M is final'); END;
CREATE TRIGGER agents_closed BEFORE INSERT ON agents
WHEN EXISTS (SELECT 1 FROM freezes WHERE run_id = NEW.run_id)
 AND NOT EXISTS (SELECT 1 FROM agents WHERE agent_id = NEW.agent_id)
BEGIN SELECT RAISE(ABORT, 'the run is frozen: no new agent'); END;
CREATE TRIGGER steps_closed BEFORE INSERT ON steps
WHEN EXISTS (SELECT 1 FROM freezes WHERE run_id = NEW.run_id)
BEGIN SELECT RAISE(ABORT, 'the run is frozen: no new step'); END;
CREATE TRIGGER archive_closed BEFORE INSERT ON archive_cells
WHEN EXISTS (SELECT 1 FROM freezes WHERE run_id = NEW.run_id)
BEGIN SELECT RAISE(ABORT, 'the run is frozen: archive is final'); END;
CREATE TRIGGER cards_closed BEFORE INSERT ON blackboard_cards
WHEN EXISTS (SELECT 1 FROM freezes WHERE run_id = NEW.run_id)
BEGIN SELECT RAISE(ABORT, 'the run is frozen: blackboard is closed'); END;

-- A freeze of a discovery run needs a quiet run and the exact count (CP-84). A specializer
-- comparison has no hypotheses and is not checked here.
CREATE TRIGGER freezes_need_quiet BEFORE INSERT ON freezes
WHEN (SELECT command FROM runs WHERE run_id = NEW.run_id) = 'discover'
 AND (EXISTS (SELECT 1 FROM steps WHERE run_id = NEW.run_id AND state = 'started')
      OR NEW.m_run <> (SELECT COUNT(*) FROM hypotheses WHERE run_id = NEW.run_id)
      OR NEW.m_run <> (SELECT m_run FROM runs WHERE run_id = NEW.run_id))
BEGIN SELECT RAISE(ABORT, 'open steps or wrong M at the freeze'); END;
