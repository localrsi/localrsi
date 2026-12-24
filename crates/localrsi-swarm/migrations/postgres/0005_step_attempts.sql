-- `state/0004_step_attempts.sql` for Postgres.
SET LOCAL search_path = localrsi, public;

CREATE TABLE step_attempts (
    step_id             BYTEA  NOT NULL REFERENCES steps (step_id),
    attempt             BIGINT NOT NULL CHECK (attempt >= 1),
    run_id              BYTEA  NOT NULL REFERENCES runs (run_id),
    reserved_micro_usd  BIGINT NOT NULL CHECK (reserved_micro_usd >= 0),
    billed_micro_usd    BIGINT CHECK (billed_micro_usd >= 0),
    started_ms          BIGINT NOT NULL,
    PRIMARY KEY (step_id, attempt)
);
