-- `state/0005_attempt_ids.sql` for Postgres.
SET LOCAL search_path = localrsi, public;

CREATE TABLE step_attempts_by_id (
    attempt_id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    step_id             BYTEA  NOT NULL REFERENCES steps (step_id),
    run_id              BYTEA  NOT NULL REFERENCES runs (run_id),
    reserved_micro_usd  BIGINT NOT NULL CHECK (reserved_micro_usd >= 0),
    billed_micro_usd    BIGINT CHECK (billed_micro_usd >= 0),
    started_ms          BIGINT NOT NULL
);

INSERT INTO step_attempts_by_id (step_id, run_id, reserved_micro_usd, billed_micro_usd, started_ms)
SELECT step_id, run_id, reserved_micro_usd, billed_micro_usd, started_ms
FROM step_attempts ORDER BY started_ms, step_id, attempt;

DROP TABLE step_attempts;
ALTER TABLE step_attempts_by_id RENAME TO step_attempts;
CREATE INDEX step_attempts_step ON step_attempts (step_id);
