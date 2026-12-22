-- `state/0002_control_plane.sql` and `vault_ledger/0002_manifest.sql` for Postgres.
SET LOCAL search_path = localrsi, public;

DROP TABLE archive_cells;
CREATE TABLE archive_cells (
    run_id           BYTEA    NOT NULL REFERENCES runs (run_id),
    island           BIGINT NOT NULL CHECK (island >= 0),
    entity           TEXT    NOT NULL,
    measure_family   TEXT    NOT NULL,
    method           TEXT    NOT NULL,
    effect_band      BIGINT NOT NULL CHECK (effect_band BETWEEN 0 AND 9),
    complexity_band  BIGINT NOT NULL CHECK (complexity_band BETWEEN 0 AND 3),
    schema_version   BIGINT NOT NULL CHECK (schema_version >= 2),
    elite            BYTEA    NOT NULL REFERENCES hypotheses (hypothesis_id),
    score            DOUBLE PRECISION    NOT NULL,
    visits           BIGINT NOT NULL DEFAULT 1 CHECK (visits >= 1),
    PRIMARY KEY (run_id, island, entity, measure_family, method, effect_band, complexity_band)
);

ALTER TABLE agents ADD COLUMN archetype TEXT NOT NULL DEFAULT 'hypothesis_scout' CHECK (archetype IN
    ('hypothesis_scout', 'feature_engineer', 'anomaly_hunter', 'causal_prober', 'skeptic'));
ALTER TABLE agents ADD COLUMN rung BIGINT NOT NULL DEFAULT 0 CHECK (rung BETWEEN 0 AND 2);
ALTER TABLE agents ADD COLUMN stop_reason TEXT CHECK (stop_reason IN
    ('rung_pruned', 'novelty_stall', 'invalid_actions', 'security', 'invalidated', 'run_budget',
     'phase_ended', 'operator', 'shutdown'));

ALTER TABLE steps ADD COLUMN visible_epoch BIGINT CHECK (visible_epoch >= 0);
ALTER TABLE steps ADD COLUMN applied_epoch BIGINT CHECK (applied_epoch > visible_epoch);
ALTER TABLE steps ADD COLUMN tool_deadline BIGINT NOT NULL DEFAULT 0 CHECK (tool_deadline IN (0, 1));
-- PolicyTag of a model step.
ALTER TABLE steps ADD COLUMN base_weights_hash BYTEA CHECK (octet_length(base_weights_hash) = 32);
ALTER TABLE steps ADD COLUMN adapter_hash BYTEA CHECK (octet_length(adapter_hash) = 32);
ALTER TABLE steps ADD COLUMN adapter_version BIGINT NOT NULL DEFAULT 0 CHECK (adapter_version >= 0);
CREATE INDEX steps_by_epoch ON steps (run_id, applied_epoch, step_id) WHERE applied_epoch IS NOT NULL;

-- The input of the reducer. Replaying it rebuilds the state.
CREATE TABLE control_log (
    run_id     BYTEA    NOT NULL REFERENCES runs (run_id),
    lsn        BIGINT NOT NULL CHECK (lsn >= 1),
    at_ms      BIGINT NOT NULL,
    epoch      BIGINT NOT NULL CHECK (epoch >= 1),
    kind       TEXT    NOT NULL,
    body_json  TEXT    NOT NULL CHECK (body_json IS NULL OR body_json::json IS NOT NULL),
    chain      BYTEA    NOT NULL CHECK (octet_length(chain) = 32),
    PRIMARY KEY (run_id, lsn)
);

CREATE TABLE epochs (
    run_id         BYTEA    NOT NULL REFERENCES runs (run_id),
    epoch          BIGINT NOT NULL CHECK (epoch >= 1),
    closed_lsn     BIGINT NOT NULL CHECK (closed_lsn >= 1),
    closed_by      TEXT    NOT NULL CHECK (closed_by IN ('turns', 'time', 'idle', 'phase', 'operator', 'memory')),
    turns          BIGINT NOT NULL CHECK (turns >= 0),
    -- Inputs that come from the machine (CP-19a).
    active_target  BIGINT NOT NULL CHECK (active_target >= 0),
    routes_up      BIGINT NOT NULL CHECK (routes_up >= 0),
    islands_held   BIGINT NOT NULL CHECK (islands_held >= 0),
    state_hash     BYTEA    NOT NULL CHECK (octet_length(state_hash) = 32),
    search_hash    BYTEA    NOT NULL CHECK (octet_length(search_hash) = 32),
    PRIMARY KEY (run_id, epoch)
);

CREATE TABLE blackboard_cards (
    run_id           BYTEA    NOT NULL REFERENCES runs (run_id),
    card_id          BYTEA    NOT NULL CHECK (octet_length(card_id) = 16),
    partition        TEXT    NOT NULL CHECK (partition IN ('discovery', 'fit')),
    kind             TEXT    NOT NULL CHECK (kind IN
                         ('etl_outage', 'confounder', 'leaky_column', 'dead_join', 'null_area', 'verified')),
    body_json        TEXT    NOT NULL CHECK ((body_json IS NULL OR body_json::json IS NOT NULL) AND length(body_json) <= 512),
    receipt_hash     BYTEA    NOT NULL REFERENCES verification_receipts (receipt_hash),
    island           BIGINT NOT NULL CHECK (island >= 0),
    support          BIGINT NOT NULL CHECK (support >= 1),
    created_epoch    BIGINT NOT NULL CHECK (created_epoch >= 1),
    confirmed_epoch  BIGINT NOT NULL CHECK (confirmed_epoch >= created_epoch),
    evicted_epoch    BIGINT,
    PRIMARY KEY (run_id, card_id)
);

-- Which tests a charge stands for. Written in the transaction of the charge, before it.
CREATE TABLE vault_tests (
    freeze_hash    BYTEA NOT NULL CHECK (octet_length(freeze_hash) = 32)
                   REFERENCES vault_charges (freeze_hash) DEFERRABLE INITIALLY DEFERRED,
    hypothesis_id  BYTEA NOT NULL CHECK (octet_length(hypothesis_id) = 16),
    PRIMARY KEY (freeze_hash, hypothesis_id)
);

CREATE TRIGGER control_log_no_update BEFORE UPDATE ON control_log
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER control_log_no_delete BEFORE DELETE ON control_log
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER epochs_no_update BEFORE UPDATE ON epochs
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER epochs_no_delete BEFORE DELETE ON epochs
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER vault_tests_no_update BEFORE UPDATE ON vault_tests
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER vault_tests_no_delete BEFORE DELETE ON vault_tests
FOR EACH ROW EXECUTE FUNCTION reject_mutation();

-- A trigger condition cannot hold a subquery here, so the conditions are in the functions. Each
-- pins its search path, because a function body is resolved when it runs.
CREATE FUNCTION reject_after_freeze() RETURNS trigger LANGUAGE plpgsql SET search_path = localrsi AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM freezes WHERE run_id = NEW.run_id) THEN
        RAISE EXCEPTION 'the run is frozen: % is closed', TG_TABLE_NAME;
    END IF;
    RETURN NEW;
END $$;
CREATE FUNCTION reject_new_hypothesis() RETURNS trigger LANGUAGE plpgsql SET search_path = localrsi AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM freezes WHERE run_id = NEW.run_id)
       AND NOT EXISTS (SELECT 1 FROM hypotheses WHERE hypothesis_id = NEW.hypothesis_id) THEN
        RAISE EXCEPTION 'the run is frozen: M is final';
    END IF;
    RETURN NEW;
END $$;
CREATE FUNCTION reject_new_agent() RETURNS trigger LANGUAGE plpgsql SET search_path = localrsi AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM freezes WHERE run_id = NEW.run_id)
       AND NOT EXISTS (SELECT 1 FROM agents WHERE agent_id = NEW.agent_id) THEN
        RAISE EXCEPTION 'the run is frozen: no new agent';
    END IF;
    RETURN NEW;
END $$;
CREATE FUNCTION require_quiet_run() RETURNS trigger LANGUAGE plpgsql SET search_path = localrsi AS $$
BEGIN
    IF (SELECT command FROM runs WHERE run_id = NEW.run_id) = 'discover'
       AND (EXISTS (SELECT 1 FROM steps WHERE run_id = NEW.run_id AND state = 'started')
            OR NEW.m_run <> (SELECT COUNT(*) FROM hypotheses WHERE run_id = NEW.run_id)
            OR NEW.m_run <> (SELECT m_run FROM runs WHERE run_id = NEW.run_id)) THEN
        RAISE EXCEPTION 'open steps or wrong M at the freeze';
    END IF;
    RETURN NEW;
END $$;
CREATE FUNCTION require_manifest() RETURNS trigger LANGUAGE plpgsql SET search_path = localrsi AS $$
BEGIN
    IF NEW.m_run <> (SELECT COUNT(*) FROM vault_tests WHERE freeze_hash = NEW.freeze_hash) THEN
        RAISE EXCEPTION 'm_run differs from the manifest';
    END IF;
    RETURN NEW;
END $$;
CREATE FUNCTION reject_charged_test() RETURNS trigger LANGUAGE plpgsql SET search_path = localrsi AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM vault_charges WHERE freeze_hash = NEW.freeze_hash) THEN
        RAISE EXCEPTION 'this freeze is already charged';
    END IF;
    RETURN NEW;
END $$;

CREATE TRIGGER hypotheses_closed BEFORE INSERT ON hypotheses
FOR EACH ROW EXECUTE FUNCTION reject_new_hypothesis();
CREATE TRIGGER agents_closed BEFORE INSERT ON agents
FOR EACH ROW EXECUTE FUNCTION reject_new_agent();
CREATE TRIGGER steps_closed BEFORE INSERT ON steps
FOR EACH ROW EXECUTE FUNCTION reject_after_freeze();
CREATE TRIGGER archive_closed BEFORE INSERT ON archive_cells
FOR EACH ROW EXECUTE FUNCTION reject_after_freeze();
CREATE TRIGGER cards_closed BEFORE INSERT ON blackboard_cards
FOR EACH ROW EXECUTE FUNCTION reject_after_freeze();
CREATE TRIGGER freezes_need_quiet BEFORE INSERT ON freezes
FOR EACH ROW EXECUTE FUNCTION require_quiet_run();
CREATE TRIGGER vault_charges_counted BEFORE INSERT ON vault_charges
FOR EACH ROW EXECUTE FUNCTION require_manifest();
CREATE TRIGGER vault_tests_closed BEFORE INSERT ON vault_tests
FOR EACH ROW EXECUTE FUNCTION reject_charged_test();
