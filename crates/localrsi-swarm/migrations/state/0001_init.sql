-- runs/<run_id>/state.db: one run per file.

CREATE TABLE runs (
    run_id               BLOB    NOT NULL PRIMARY KEY CHECK (length(run_id) = 16),
    command              TEXT    NOT NULL CHECK (command IN ('discover', 'specialize', 'train')),
    config_json          TEXT    NOT NULL CHECK (json_valid(config_json)),
    config_hash          BLOB    NOT NULL CHECK (length(config_hash) = 32),
    code_version         TEXT    NOT NULL,
    phase                TEXT    NOT NULL CHECK (phase IN
                             ('connect', 'seal', 'profile', 'scout', 'challenge', 'freeze', 'gate', 'report')),
    status               TEXT    NOT NULL CHECK (status IN
                             ('running', 'paused', 'completed', 'failed', 'cancelled')),
    dataset_fingerprint  BLOB    CHECK (length(dataset_fingerprint) = 32),
    split_hash           BLOB    CHECK (length(split_hash) = 32),
    m_run                INTEGER NOT NULL DEFAULT 0 CHECK (m_run >= 0),
    max_spend_microusd   INTEGER CHECK (max_spend_microusd >= 0),
    max_tokens           INTEGER CHECK (max_tokens >= 0),
    spend_settled        INTEGER NOT NULL DEFAULT 0 CHECK (spend_settled >= 0),
    spend_reserved       INTEGER NOT NULL DEFAULT 0 CHECK (spend_reserved >= 0),
    tokens_settled       INTEGER NOT NULL DEFAULT 0 CHECK (tokens_settled >= 0),
    tokens_reserved      INTEGER NOT NULL DEFAULT 0 CHECK (tokens_reserved >= 0),
    last_seq             INTEGER NOT NULL DEFAULT 0,
    lease_owner          TEXT,
    lease_epoch          INTEGER NOT NULL DEFAULT 0,
    lease_expires_ms     INTEGER NOT NULL DEFAULT 0,
    created_ms           INTEGER NOT NULL,
    updated_ms           INTEGER NOT NULL
) STRICT, WITHOUT ROWID;

-- Redacted, content-addressed bytes: messages, results, receipts too large for a column.
CREATE TABLE blobs (
    blob_hash  BLOB    NOT NULL PRIMARY KEY CHECK (length(blob_hash) = 32),
    codec      TEXT    NOT NULL CHECK (codec IN ('raw', 'zstd')),
    raw_bytes  INTEGER NOT NULL CHECK (raw_bytes >= 0),
    body       BLOB    NOT NULL
) STRICT;

CREATE TABLE agents (
    agent_id     BLOB    NOT NULL PRIMARY KEY CHECK (length(agent_id) = 16),
    run_id       BLOB    NOT NULL REFERENCES runs (run_id),
    role         TEXT    NOT NULL CHECK (role IN ('scout', 'skeptic')),
    island       INTEGER NOT NULL CHECK (island >= 0),
    phase        TEXT    NOT NULL CHECK (phase IN
                     ('ready', 'awaiting_model', 'awaiting_tool', 'awaiting_verifier', 'finished',
                      'budget_exhausted', 'quarantined', 'failed', 'cancelled')),
    next_step    INTEGER NOT NULL DEFAULT 0 CHECK (next_step >= 0),
    tool_calls   INTEGER NOT NULL DEFAULT 0 CHECK (tool_calls >= 0),
    tokens_used  INTEGER NOT NULL DEFAULT 0 CHECK (tokens_used >= 0),
    target       BLOB    CHECK (length(target) = 16)
) STRICT, WITHOUT ROWID;
CREATE INDEX agents_by_phase ON agents (run_id, phase);

-- AgentSnapshot.transcript, append-only.
CREATE TABLE agent_messages (
    agent_id   BLOB    NOT NULL REFERENCES agents (agent_id),
    position   INTEGER NOT NULL CHECK (position >= 0),
    blob_hash  BLOB    NOT NULL REFERENCES blobs (blob_hash),
    PRIMARY KEY (agent_id, position)
) STRICT, WITHOUT ROWID;

CREATE TABLE steps (
    step_id            BLOB    NOT NULL PRIMARY KEY CHECK (length(step_id) = 16),
    run_id             BLOB    NOT NULL REFERENCES runs (run_id),
    agent_id           BLOB    NOT NULL REFERENCES agents (agent_id),
    step_index         INTEGER NOT NULL CHECK (step_index >= 0),
    kind               TEXT    NOT NULL CHECK (kind IN ('model', 'sql', 'transform', 'verify')),
    input_hash         BLOB    NOT NULL CHECK (length(input_hash) = 32),
    state              TEXT    NOT NULL CHECK (state IN ('started', 'ok', 'error', 'quarantined')),
    attempt            INTEGER NOT NULL DEFAULT 1 CHECK (attempt >= 1),
    reserved_spend     INTEGER NOT NULL DEFAULT 0 CHECK (reserved_spend >= 0),
    reserved_tokens    INTEGER NOT NULL DEFAULT 0 CHECK (reserved_tokens >= 0),
    output_hash        BLOB    REFERENCES blobs (blob_hash),
    error_json         TEXT    CHECK (json_valid(error_json)),
    prompt_tokens      INTEGER NOT NULL DEFAULT 0,
    cached_tokens      INTEGER NOT NULL DEFAULT 0,
    completion_tokens  INTEGER NOT NULL DEFAULT 0,
    spend              INTEGER NOT NULL DEFAULT 0 CHECK (spend >= 0),
    started_ms         INTEGER NOT NULL,
    finished_ms        INTEGER,
    CHECK ((state = 'ok') = (output_hash IS NOT NULL)),
    CHECK ((state = 'error') = (error_json IS NOT NULL)),
    CHECK ((state = 'started') = (finished_ms IS NULL))
) STRICT, WITHOUT ROWID;
CREATE INDEX steps_by_agent ON steps (agent_id, step_index);
CREATE INDEX steps_open ON steps (run_id) WHERE state = 'started';

CREATE TABLE run_events (
    run_id     BLOB    NOT NULL REFERENCES runs (run_id),
    seq        INTEGER NOT NULL CHECK (seq >= 1),
    at_ms      INTEGER NOT NULL,
    event      TEXT    NOT NULL,
    body_json  TEXT    NOT NULL CHECK (json_valid(body_json)),
    PRIMARY KEY (run_id, seq)
) STRICT, WITHOUT ROWID;

CREATE TABLE hypotheses (
    hypothesis_id   BLOB    NOT NULL PRIMARY KEY CHECK (length(hypothesis_id) = 16),
    run_id          BLOB    NOT NULL REFERENCES runs (run_id),
    ordinal         INTEGER NOT NULL CHECK (ordinal >= 1),
    claim_hash      BLOB    CHECK (length(claim_hash) = 32),
    claim_json      TEXT    CHECK (json_valid(claim_json)),
    claim_version   INTEGER CHECK (claim_version >= 1),
    status          TEXT    NOT NULL CHECK (status IN
                        ('implicit', 'registered', 'unsupported', 'candidate', 'refuted', 'survived', 'finalist',
                         'certified', 'vault_rejected', 'abandoned')),
    island          INTEGER,
    author          BLOB    REFERENCES agents (agent_id),
    p_log10         REAL    CHECK (p_log10 <= 0),
    effect          REAL,
    candidate_json  TEXT    CHECK (json_valid(candidate_json)),
    UNIQUE (run_id, ordinal),
    -- An implicit comparison (spec 05, MT-04) counts toward M but has no claim of its own.
    CHECK ((status = 'implicit') = (claim_hash IS NULL)),
    CHECK ((claim_hash IS NULL) = (claim_json IS NULL)),
    CHECK ((claim_hash IS NULL) = (claim_version IS NULL))
) STRICT, WITHOUT ROWID;
CREATE INDEX hypotheses_by_status ON hypotheses (run_id, status, p_log10);

CREATE TABLE archive_cells (
    run_id          BLOB    NOT NULL REFERENCES runs (run_id),
    island          INTEGER NOT NULL CHECK (island >= 0),
    entity          TEXT    NOT NULL,
    measure_family  TEXT    NOT NULL,
    method          TEXT    NOT NULL,
    effect_band     INTEGER NOT NULL CHECK (effect_band BETWEEN 0 AND 9),
    schema_version  INTEGER NOT NULL CHECK (schema_version >= 1),
    elite           BLOB    NOT NULL REFERENCES hypotheses (hypothesis_id),
    score           REAL    NOT NULL,
    visits          INTEGER NOT NULL DEFAULT 1 CHECK (visits >= 1),
    PRIMARY KEY (run_id, island, entity, measure_family, method, effect_band)
) STRICT, WITHOUT ROWID;

CREATE TABLE verification_receipts (
    receipt_hash    BLOB    NOT NULL PRIMARY KEY CHECK (length(receipt_hash) = 32),
    run_id          BLOB    NOT NULL REFERENCES runs (run_id),
    kind            TEXT    NOT NULL CHECK (kind IN
                        ('query', 'transform', 'falsification', 'grounding', 'reward', 'certification',
                         'comparison', 'run', 'dataset_audit', 'adapter_promotion')),
    subject         BLOB    REFERENCES hypotheses (hypothesis_id),
    schema_version  INTEGER NOT NULL CHECK (schema_version >= 1),
    body_json       TEXT    NOT NULL CHECK (json_valid(body_json)),
    created_ms      INTEGER NOT NULL
) STRICT, WITHOUT ROWID;
CREATE INDEX receipts_by_subject ON verification_receipts (subject, kind);
CREATE UNIQUE INDEX one_certification_per_run ON verification_receipts (run_id) WHERE kind = 'certification';
CREATE UNIQUE INDEX one_comparison_per_run ON verification_receipts (run_id) WHERE kind = 'comparison';
CREATE UNIQUE INDEX one_run_receipt ON verification_receipts (run_id) WHERE kind = 'run';

-- At most one commitment per run.
CREATE TABLE freezes (
    run_id       BLOB    NOT NULL PRIMARY KEY REFERENCES runs (run_id),
    freeze_hash  BLOB    NOT NULL UNIQUE CHECK (length(freeze_hash) = 32),
    m_run        INTEGER NOT NULL CHECK (m_run >= 0),
    finalists    INTEGER NOT NULL CHECK (finalists BETWEEN 0 AND m_run),
    body_json    TEXT    NOT NULL CHECK (json_valid(body_json)),
    created_ms   INTEGER NOT NULL
) STRICT, WITHOUT ROWID;

CREATE TABLE vault_certificates (
    run_id            BLOB    NOT NULL REFERENCES runs (run_id),
    hypothesis_id     BLOB    NOT NULL REFERENCES hypotheses (hypothesis_id),
    freeze_hash       BLOB    NOT NULL REFERENCES freezes (freeze_hash),
    certificate_hash  BLOB    NOT NULL UNIQUE CHECK (length(certificate_hash) = 32),
    schema_version    INTEGER NOT NULL CHECK (schema_version >= 1),
    look              INTEGER NOT NULL CHECK (look >= 1),
    vault_rank        INTEGER NOT NULL CHECK (vault_rank >= 1),
    denominator       INTEGER NOT NULL CHECK (denominator >= vault_rank),
    -- The p-value that entered the correction. 0 (p = 1) for the three verdicts below.
    p_used_log10      REAL    NOT NULL CHECK (p_used_log10 <= 0),
    p_adjusted_log10  REAL    NOT NULL CHECK (p_adjusted_log10 <= 0),
    verdict           TEXT    NOT NULL CHECK (verdict IN
                          ('certified', 'falsified', 'not_significant', 'effect_mismatch', 'insufficient_data')),
    body_json         TEXT    NOT NULL CHECK (json_valid(body_json)),
    PRIMARY KEY (run_id, hypothesis_id),
    CHECK (p_adjusted_log10 >= p_used_log10),
    CHECK (verdict NOT IN ('falsified', 'effect_mismatch', 'insufficient_data') OR p_used_log10 = 0)
) STRICT, WITHOUT ROWID;

CREATE TABLE training_checkpoints (
    run_id         BLOB    NOT NULL REFERENCES runs (run_id),
    job_id         BLOB    NOT NULL CHECK (length(job_id) = 16),
    step           INTEGER NOT NULL CHECK (step >= 0),
    adapter_hash   BLOB    NOT NULL CHECK (length(adapter_hash) = 32),
    schema_version INTEGER NOT NULL CHECK (schema_version >= 1),
    body_json      TEXT    NOT NULL CHECK (json_valid(body_json)),
    created_ms     INTEGER NOT NULL,
    PRIMARY KEY (run_id, job_id, step)
) STRICT, WITHOUT ROWID;

CREATE TABLE rollout_batches (
    batch_id         BLOB    NOT NULL PRIMARY KEY CHECK (length(batch_id) = 16),
    run_id           BLOB    NOT NULL REFERENCES runs (run_id),
    node_id          BLOB    NOT NULL CHECK (length(node_id) = 16),
    adapter_version  INTEGER NOT NULL CHECK (adapter_version >= 0),
    rollouts         INTEGER NOT NULL CHECK (rollouts >= 1),
    state            TEXT    NOT NULL CHECK (state IN ('accepted', 'consumed', 'stale')),
    consumed_step    INTEGER,
    blob_hash        BLOB    NOT NULL REFERENCES blobs (blob_hash),
    received_ms      INTEGER NOT NULL,
    CHECK ((state = 'consumed') = (consumed_step IS NOT NULL))
) STRICT, WITHOUT ROWID;
CREATE INDEX rollout_batches_ready ON rollout_batches (run_id, adapter_version) WHERE state = 'accepted';

CREATE TRIGGER run_events_no_update BEFORE UPDATE ON run_events
BEGIN SELECT RAISE(ABORT, 'run_events is append-only'); END;
CREATE TRIGGER run_events_no_delete BEFORE DELETE ON run_events
BEGIN SELECT RAISE(ABORT, 'run_events is append-only'); END;
CREATE TRIGGER freezes_no_update BEFORE UPDATE ON freezes
BEGIN SELECT RAISE(ABORT, 'freezes is append-only'); END;
CREATE TRIGGER freezes_no_delete BEFORE DELETE ON freezes
BEGIN SELECT RAISE(ABORT, 'freezes is append-only'); END;
CREATE TRIGGER vault_certificates_no_update BEFORE UPDATE ON vault_certificates
BEGIN SELECT RAISE(ABORT, 'vault_certificates is append-only'); END;
CREATE TRIGGER vault_certificates_no_delete BEFORE DELETE ON vault_certificates
BEGIN SELECT RAISE(ABORT, 'vault_certificates is append-only'); END;
CREATE TRIGGER hypotheses_no_delete BEFORE DELETE ON hypotheses
BEGIN SELECT RAISE(ABORT, 'a registered hypothesis always counts toward M'); END;
