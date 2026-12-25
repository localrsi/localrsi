-- `state/0006_program_crashes.sql` for Postgres.
SET LOCAL search_path = localrsi, public;

CREATE TABLE program_crashes (
    run_id     BYTEA   NOT NULL REFERENCES runs (run_id),
    code_hash  BYTEA   NOT NULL CHECK (octet_length(code_hash) = 32),
    crashes    BIGINT  NOT NULL CHECK (crashes > 0),
    last_ms    BIGINT  NOT NULL,
    PRIMARY KEY (run_id, code_hash)
);
