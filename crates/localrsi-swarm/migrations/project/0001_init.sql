-- .localrsi/project.db: programs, prediction ledger, adapters, cluster membership.

CREATE TABLE programs (
    program_id       BLOB    NOT NULL PRIMARY KEY CHECK (length(program_id) = 16),
    finding          TEXT    NOT NULL,
    source_run_id    BLOB    NOT NULL CHECK (length(source_run_id) = 16),
    source_receipt   BLOB    NOT NULL CHECK (length(source_receipt) = 32),
    certificate      BLOB    NOT NULL CHECK (length(certificate) = 32),
    schema_version   INTEGER NOT NULL CHECK (schema_version >= 1),
    body_yaml        TEXT    NOT NULL,
    health           TEXT    NOT NULL CHECK (health IN ('warming', 'healthy', 'degraded', 'schema_drift')),
    last_run_ms      INTEGER,
    created_ms       INTEGER NOT NULL
) STRICT, WITHOUT ROWID;

-- Hash chain per program. Written before the outcome exists.
CREATE TABLE predictions (
    prediction_id   BLOB    NOT NULL PRIMARY KEY CHECK (length(prediction_id) = 16),
    program_id      BLOB    NOT NULL REFERENCES programs (program_id),
    seq             INTEGER NOT NULL CHECK (seq >= 1),
    schema_version  INTEGER NOT NULL CHECK (schema_version >= 1),
    as_of_ms        INTEGER NOT NULL,
    resolves_at_ms  INTEGER NOT NULL,
    point           REAL    NOT NULL,
    lower_bound     REAL    NOT NULL,
    upper_bound     REAL    NOT NULL,
    inputs_hash     BLOB    NOT NULL CHECK (length(inputs_hash) = 32),
    prev_hash       BLOB    NOT NULL CHECK (length(prev_hash) = 32),
    record_hash     BLOB    NOT NULL UNIQUE CHECK (length(record_hash) = 32),
    recorded_ms     INTEGER NOT NULL,
    UNIQUE (program_id, seq),
    UNIQUE (program_id, prev_hash),
    CHECK (resolves_at_ms > as_of_ms),
    CHECK (recorded_ms < resolves_at_ms),
    CHECK (lower_bound <= point AND point <= upper_bound)
) STRICT, WITHOUT ROWID;
CREATE INDEX predictions_due ON predictions (program_id, resolves_at_ms);

CREATE TABLE prediction_outcomes (
    prediction_id   BLOB    NOT NULL PRIMARY KEY REFERENCES predictions (prediction_id),
    actual          REAL    NOT NULL,
    covered         INTEGER NOT NULL CHECK (covered IN (0, 1)),
    absolute_error  REAL    NOT NULL CHECK (absolute_error >= 0),
    scored_ms       INTEGER NOT NULL
) STRICT, WITHOUT ROWID;

CREATE TABLE adapters (
    adapter_hash     BLOB    NOT NULL PRIMARY KEY CHECK (length(adapter_hash) = 32),
    base_model       TEXT    NOT NULL,
    job_id           BLOB    NOT NULL CHECK (length(job_id) = 16),
    version          INTEGER NOT NULL CHECK (version >= 1),
    state            TEXT    NOT NULL CHECK (state IN ('candidate', 'active', 'retired', 'rejected')),
    promotion_receipt BLOB   CHECK (length(promotion_receipt) = 32),
    body_json        TEXT    NOT NULL CHECK (json_valid(body_json)),
    created_ms       INTEGER NOT NULL,
    UNIQUE (job_id, version),
    CHECK (state <> 'active' OR promotion_receipt IS NOT NULL)
) STRICT, WITHOUT ROWID;
CREATE UNIQUE INDEX one_active_adapter ON adapters (base_model) WHERE state = 'active';

CREATE TABLE cluster_nodes (
    node_id           BLOB    NOT NULL PRIMARY KEY CHECK (length(node_id) = 16),
    name              TEXT    NOT NULL UNIQUE,
    role              TEXT    NOT NULL CHECK (role IN ('coordinator', 'rollout_worker')),
    address           TEXT    NOT NULL,
    certificate_hash  BLOB    NOT NULL UNIQUE CHECK (length(certificate_hash) = 32),
    revoked           INTEGER NOT NULL DEFAULT 0 CHECK (revoked IN (0, 1)),
    body_json         TEXT    NOT NULL CHECK (json_valid(body_json)),
    paired_ms         INTEGER NOT NULL
) STRICT, WITHOUT ROWID;

CREATE TRIGGER predictions_no_update BEFORE UPDATE ON predictions
BEGIN SELECT RAISE(ABORT, 'predictions is append-only'); END;
CREATE TRIGGER predictions_no_delete BEFORE DELETE ON predictions
BEGIN SELECT RAISE(ABORT, 'predictions is append-only'); END;
CREATE TRIGGER prediction_outcomes_no_update BEFORE UPDATE ON prediction_outcomes
BEGIN SELECT RAISE(ABORT, 'prediction_outcomes is append-only'); END;
CREATE TRIGGER prediction_outcomes_no_delete BEFORE DELETE ON prediction_outcomes
BEGIN SELECT RAISE(ABORT, 'prediction_outcomes is append-only'); END;
