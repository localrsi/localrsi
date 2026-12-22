-- Optional shared backend (feature `postgres-store`). Same tables as the four SQLite files, in one schema.
-- Generated from the SQLite DDL by the type mapping in docs/sdlc/03-CRATE-CONTRACTS.md.

CREATE SCHEMA localrsi;
-- `sqlx` records the migration in the same transaction, in a table of the `public` schema.
SET LOCAL search_path = localrsi, public;

CREATE FUNCTION reject_mutation() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN RAISE EXCEPTION '% is append-only', TG_TABLE_NAME; END $$;

CREATE TABLE runs (
    run_id               BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(run_id) = 16),
    command              TEXT    NOT NULL CHECK (command IN ('discover', 'specialize', 'train')),
    config_json          TEXT    NOT NULL CHECK (config_json IS NULL OR config_json::json IS NOT NULL),
    config_hash          BYTEA    NOT NULL CHECK (octet_length(config_hash) = 32),
    code_version         TEXT    NOT NULL,
    phase                TEXT    NOT NULL CHECK (phase IN
                             ('connect', 'seal', 'profile', 'scout', 'challenge', 'freeze', 'gate', 'report')),
    status               TEXT    NOT NULL CHECK (status IN
                             ('running', 'paused', 'completed', 'failed', 'cancelled')),
    dataset_fingerprint  BYTEA    CHECK (octet_length(dataset_fingerprint) = 32),
    split_hash           BYTEA    CHECK (octet_length(split_hash) = 32),
    m_run                BIGINT NOT NULL DEFAULT 0 CHECK (m_run >= 0),
    max_spend_microusd   BIGINT CHECK (max_spend_microusd >= 0),
    max_tokens           BIGINT CHECK (max_tokens >= 0),
    spend_settled        BIGINT NOT NULL DEFAULT 0 CHECK (spend_settled >= 0),
    spend_reserved       BIGINT NOT NULL DEFAULT 0 CHECK (spend_reserved >= 0),
    tokens_settled       BIGINT NOT NULL DEFAULT 0 CHECK (tokens_settled >= 0),
    tokens_reserved      BIGINT NOT NULL DEFAULT 0 CHECK (tokens_reserved >= 0),
    last_seq             BIGINT NOT NULL DEFAULT 0,
    lease_owner          TEXT,
    lease_epoch          BIGINT NOT NULL DEFAULT 0,
    lease_expires_ms     BIGINT NOT NULL DEFAULT 0,
    created_ms           BIGINT NOT NULL,
    updated_ms           BIGINT NOT NULL
);

-- Redacted, content-addressed bytes: messages, results, receipts too large for a column.
CREATE TABLE blobs (
    blob_hash  BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(blob_hash) = 32),
    codec      TEXT    NOT NULL CHECK (codec IN ('raw', 'zstd')),
    raw_bytes  BIGINT NOT NULL CHECK (raw_bytes >= 0),
    body       BYTEA    NOT NULL
);

CREATE TABLE agents (
    agent_id     BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(agent_id) = 16),
    run_id       BYTEA    NOT NULL REFERENCES runs (run_id),
    role         TEXT    NOT NULL CHECK (role IN ('scout', 'skeptic')),
    island       BIGINT NOT NULL CHECK (island >= 0),
    phase        TEXT    NOT NULL CHECK (phase IN
                     ('ready', 'awaiting_model', 'awaiting_tool', 'awaiting_verifier', 'finished',
                      'budget_exhausted', 'quarantined', 'failed', 'cancelled')),
    next_step    BIGINT NOT NULL DEFAULT 0 CHECK (next_step >= 0),
    tool_calls   BIGINT NOT NULL DEFAULT 0 CHECK (tool_calls >= 0),
    tokens_used  BIGINT NOT NULL DEFAULT 0 CHECK (tokens_used >= 0),
    target       BYTEA    CHECK (octet_length(target) = 16)
);
CREATE INDEX agents_by_phase ON agents (run_id, phase);

-- AgentSnapshot.transcript, append-only.
CREATE TABLE agent_messages (
    agent_id   BYTEA    NOT NULL REFERENCES agents (agent_id),
    position   BIGINT NOT NULL CHECK (position >= 0),
    blob_hash  BYTEA    NOT NULL REFERENCES blobs (blob_hash),
    PRIMARY KEY (agent_id, position)
);

CREATE TABLE steps (
    step_id            BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(step_id) = 16),
    run_id             BYTEA    NOT NULL REFERENCES runs (run_id),
    agent_id           BYTEA    NOT NULL REFERENCES agents (agent_id),
    step_index         BIGINT NOT NULL CHECK (step_index >= 0),
    kind               TEXT    NOT NULL CHECK (kind IN ('model', 'sql', 'transform', 'verify')),
    input_hash         BYTEA    NOT NULL CHECK (octet_length(input_hash) = 32),
    state              TEXT    NOT NULL CHECK (state IN ('started', 'ok', 'error', 'quarantined')),
    attempt            BIGINT NOT NULL DEFAULT 1 CHECK (attempt >= 1),
    reserved_spend     BIGINT NOT NULL DEFAULT 0 CHECK (reserved_spend >= 0),
    reserved_tokens    BIGINT NOT NULL DEFAULT 0 CHECK (reserved_tokens >= 0),
    output_hash        BYTEA    REFERENCES blobs (blob_hash),
    error_json         TEXT    CHECK (error_json IS NULL OR error_json::json IS NOT NULL),
    prompt_tokens      BIGINT NOT NULL DEFAULT 0,
    cached_tokens      BIGINT NOT NULL DEFAULT 0,
    completion_tokens  BIGINT NOT NULL DEFAULT 0,
    spend              BIGINT NOT NULL DEFAULT 0 CHECK (spend >= 0),
    started_ms         BIGINT NOT NULL,
    finished_ms        BIGINT,
    CHECK ((state = 'ok') = (output_hash IS NOT NULL)),
    CHECK ((state = 'error') = (error_json IS NOT NULL)),
    CHECK ((state = 'started') = (finished_ms IS NULL))
);
CREATE INDEX steps_by_agent ON steps (agent_id, step_index);
CREATE INDEX steps_open ON steps (run_id) WHERE state = 'started';

CREATE TABLE run_events (
    run_id     BYTEA    NOT NULL REFERENCES runs (run_id),
    seq        BIGINT NOT NULL CHECK (seq >= 1),
    at_ms      BIGINT NOT NULL,
    event      TEXT    NOT NULL,
    body_json  TEXT    NOT NULL CHECK (body_json IS NULL OR body_json::json IS NOT NULL),
    PRIMARY KEY (run_id, seq)
);

CREATE TABLE hypotheses (
    hypothesis_id   BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(hypothesis_id) = 16),
    run_id          BYTEA    NOT NULL REFERENCES runs (run_id),
    ordinal         BIGINT NOT NULL CHECK (ordinal >= 1),
    claim_hash      BYTEA    CHECK (octet_length(claim_hash) = 32),
    claim_json      TEXT    CHECK (claim_json IS NULL OR claim_json::json IS NOT NULL),
    claim_version   BIGINT CHECK (claim_version >= 1),
    status          TEXT    NOT NULL CHECK (status IN
                        ('implicit', 'registered', 'unsupported', 'candidate', 'refuted', 'survived', 'finalist',
                         'certified', 'vault_rejected', 'abandoned')),
    island          BIGINT,
    author          BYTEA    REFERENCES agents (agent_id),
    p_log10         DOUBLE PRECISION    CHECK (p_log10 <= 0),
    effect          DOUBLE PRECISION,
    candidate_json  TEXT    CHECK (candidate_json IS NULL OR candidate_json::json IS NOT NULL),
    UNIQUE (run_id, ordinal),
    -- An implicit comparison (spec 05, MT-04) counts toward M but has no claim of its own.
    CHECK ((status = 'implicit') = (claim_hash IS NULL)),
    CHECK ((claim_hash IS NULL) = (claim_json IS NULL)),
    CHECK ((claim_hash IS NULL) = (claim_version IS NULL))
);
CREATE INDEX hypotheses_by_status ON hypotheses (run_id, status, p_log10);

CREATE TABLE archive_cells (
    run_id          BYTEA    NOT NULL REFERENCES runs (run_id),
    island          BIGINT NOT NULL CHECK (island >= 0),
    entity          TEXT    NOT NULL,
    measure_family  TEXT    NOT NULL,
    method          TEXT    NOT NULL,
    effect_band     BIGINT NOT NULL CHECK (effect_band BETWEEN 0 AND 9),
    schema_version  BIGINT NOT NULL CHECK (schema_version >= 1),
    elite           BYTEA    NOT NULL REFERENCES hypotheses (hypothesis_id),
    score           DOUBLE PRECISION    NOT NULL,
    visits          BIGINT NOT NULL DEFAULT 1 CHECK (visits >= 1),
    PRIMARY KEY (run_id, island, entity, measure_family, method, effect_band)
);

CREATE TABLE verification_receipts (
    receipt_hash    BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(receipt_hash) = 32),
    run_id          BYTEA    NOT NULL REFERENCES runs (run_id),
    kind            TEXT    NOT NULL CHECK (kind IN
                        ('query', 'transform', 'falsification', 'grounding', 'reward', 'certification',
                         'comparison', 'run', 'dataset_audit', 'adapter_promotion')),
    subject         BYTEA    REFERENCES hypotheses (hypothesis_id),
    schema_version  BIGINT NOT NULL CHECK (schema_version >= 1),
    body_json       TEXT    NOT NULL CHECK (body_json IS NULL OR body_json::json IS NOT NULL),
    created_ms      BIGINT NOT NULL
);
CREATE INDEX receipts_by_subject ON verification_receipts (subject, kind);
CREATE UNIQUE INDEX one_certification_per_run ON verification_receipts (run_id) WHERE kind = 'certification';
CREATE UNIQUE INDEX one_comparison_per_run ON verification_receipts (run_id) WHERE kind = 'comparison';
CREATE UNIQUE INDEX one_run_receipt ON verification_receipts (run_id) WHERE kind = 'run';

-- At most one commitment per run.
CREATE TABLE freezes (
    run_id       BYTEA    NOT NULL PRIMARY KEY REFERENCES runs (run_id),
    freeze_hash  BYTEA    NOT NULL UNIQUE CHECK (octet_length(freeze_hash) = 32),
    m_run        BIGINT NOT NULL CHECK (m_run >= 0),
    finalists    BIGINT NOT NULL CHECK (finalists BETWEEN 0 AND m_run),
    body_json    TEXT    NOT NULL CHECK (body_json IS NULL OR body_json::json IS NOT NULL),
    created_ms   BIGINT NOT NULL
);

CREATE TABLE vault_certificates (
    run_id            BYTEA    NOT NULL REFERENCES runs (run_id),
    hypothesis_id     BYTEA    NOT NULL REFERENCES hypotheses (hypothesis_id),
    freeze_hash       BYTEA    NOT NULL REFERENCES freezes (freeze_hash),
    certificate_hash  BYTEA    NOT NULL UNIQUE CHECK (octet_length(certificate_hash) = 32),
    schema_version    BIGINT NOT NULL CHECK (schema_version >= 1),
    look              BIGINT NOT NULL CHECK (look >= 1),
    vault_rank        BIGINT NOT NULL CHECK (vault_rank >= 1),
    denominator       BIGINT NOT NULL CHECK (denominator >= vault_rank),
    -- The p-value that entered the correction. 0 (p = 1) for the three verdicts below.
    p_used_log10      DOUBLE PRECISION    NOT NULL CHECK (p_used_log10 <= 0),
    p_adjusted_log10  DOUBLE PRECISION    NOT NULL CHECK (p_adjusted_log10 <= 0),
    verdict           TEXT    NOT NULL CHECK (verdict IN
                          ('certified', 'falsified', 'not_significant', 'effect_mismatch', 'insufficient_data')),
    body_json         TEXT    NOT NULL CHECK (body_json IS NULL OR body_json::json IS NOT NULL),
    PRIMARY KEY (run_id, hypothesis_id),
    CHECK (p_adjusted_log10 >= p_used_log10),
    CHECK (verdict NOT IN ('falsified', 'effect_mismatch', 'insufficient_data') OR p_used_log10 = 0)
);

CREATE TABLE training_checkpoints (
    run_id         BYTEA    NOT NULL REFERENCES runs (run_id),
    job_id         BYTEA    NOT NULL CHECK (octet_length(job_id) = 16),
    step           BIGINT NOT NULL CHECK (step >= 0),
    adapter_hash   BYTEA    NOT NULL CHECK (octet_length(adapter_hash) = 32),
    schema_version BIGINT NOT NULL CHECK (schema_version >= 1),
    body_json      TEXT    NOT NULL CHECK (body_json IS NULL OR body_json::json IS NOT NULL),
    created_ms     BIGINT NOT NULL,
    PRIMARY KEY (run_id, job_id, step)
);

CREATE TABLE rollout_batches (
    batch_id         BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(batch_id) = 16),
    run_id           BYTEA    NOT NULL REFERENCES runs (run_id),
    node_id          BYTEA    NOT NULL CHECK (octet_length(node_id) = 16),
    adapter_version  BIGINT NOT NULL CHECK (adapter_version >= 0),
    rollouts         BIGINT NOT NULL CHECK (rollouts >= 1),
    state            TEXT    NOT NULL CHECK (state IN ('accepted', 'consumed', 'stale')),
    consumed_step    BIGINT,
    blob_hash        BYTEA    NOT NULL REFERENCES blobs (blob_hash),
    received_ms      BIGINT NOT NULL,
    CHECK ((state = 'consumed') = (consumed_step IS NOT NULL))
);
CREATE INDEX rollout_batches_ready ON rollout_batches (run_id, adapter_version) WHERE state = 'accepted';

CREATE TABLE vault_charges (
    charge_id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    freeze_hash        BYTEA    NOT NULL UNIQUE CHECK (octet_length(freeze_hash) = 32),
    run_id             BYTEA    NOT NULL CHECK (octet_length(run_id) = 16),
    vault_fingerprint  BYTEA    NOT NULL CHECK (octet_length(vault_fingerprint) = 32),
    lineage            BYTEA    NOT NULL CHECK (octet_length(lineage) = 32),
    range_start_ms     BIGINT,
    range_end_ms       BIGINT,
    m_run              BIGINT NOT NULL CHECK (m_run >= 0),
    -- 0 means the vault stayed closed: m_run still counts, the charge is not a use.
    finalists          BIGINT NOT NULL CHECK (finalists BETWEEN 0 AND m_run),
    m_prior            BIGINT NOT NULL CHECK (m_prior >= 0),
    uses_prior         BIGINT NOT NULL CHECK (uses_prior >= 0),
    ledger_new         BIGINT NOT NULL CHECK (ledger_new IN (0, 1)),
    charged_ms         BIGINT NOT NULL,
    CHECK ((range_start_ms IS NULL) = (range_end_ms IS NULL)),
    CHECK (range_start_ms <= range_end_ms)
);
CREATE INDEX vault_charges_by_lineage ON vault_charges (lineage);

CREATE TABLE sql_memo (
    memo_key    BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(memo_key) = 32),
    size_bytes  BIGINT NOT NULL CHECK (size_bytes = octet_length(arrow_ipc)),
    -- Logical clock: max(last_used) + 1 at each access. No wall time.
    last_used   BIGINT NOT NULL,
    arrow_ipc   BYTEA    NOT NULL
);
CREATE INDEX sql_memo_lru ON sql_memo (last_used, size_bytes);

CREATE TABLE programs (
    program_id       BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(program_id) = 16),
    finding          TEXT    NOT NULL,
    source_run_id    BYTEA    NOT NULL CHECK (octet_length(source_run_id) = 16),
    source_receipt   BYTEA    NOT NULL CHECK (octet_length(source_receipt) = 32),
    certificate      BYTEA    NOT NULL CHECK (octet_length(certificate) = 32),
    schema_version   BIGINT NOT NULL CHECK (schema_version >= 1),
    body_yaml        TEXT    NOT NULL,
    health           TEXT    NOT NULL CHECK (health IN ('warming', 'healthy', 'degraded', 'schema_drift')),
    last_run_ms      BIGINT,
    created_ms       BIGINT NOT NULL
);

-- Hash chain per program. Written before the outcome exists.
CREATE TABLE predictions (
    prediction_id   BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(prediction_id) = 16),
    program_id      BYTEA    NOT NULL REFERENCES programs (program_id),
    seq             BIGINT NOT NULL CHECK (seq >= 1),
    schema_version  BIGINT NOT NULL CHECK (schema_version >= 1),
    as_of_ms        BIGINT NOT NULL,
    resolves_at_ms  BIGINT NOT NULL,
    point           DOUBLE PRECISION    NOT NULL,
    lower_bound     DOUBLE PRECISION    NOT NULL,
    upper_bound     DOUBLE PRECISION    NOT NULL,
    inputs_hash     BYTEA    NOT NULL CHECK (octet_length(inputs_hash) = 32),
    prev_hash       BYTEA    NOT NULL CHECK (octet_length(prev_hash) = 32),
    record_hash     BYTEA    NOT NULL UNIQUE CHECK (octet_length(record_hash) = 32),
    recorded_ms     BIGINT NOT NULL,
    UNIQUE (program_id, seq),
    UNIQUE (program_id, prev_hash),
    CHECK (resolves_at_ms > as_of_ms),
    CHECK (recorded_ms < resolves_at_ms),
    CHECK (lower_bound <= point AND point <= upper_bound)
);
CREATE INDEX predictions_due ON predictions (program_id, resolves_at_ms);

CREATE TABLE prediction_outcomes (
    prediction_id   BYTEA    NOT NULL PRIMARY KEY REFERENCES predictions (prediction_id),
    actual          DOUBLE PRECISION    NOT NULL,
    covered         BIGINT NOT NULL CHECK (covered IN (0, 1)),
    absolute_error  DOUBLE PRECISION    NOT NULL CHECK (absolute_error >= 0),
    scored_ms       BIGINT NOT NULL
);

CREATE TABLE adapters (
    adapter_hash     BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(adapter_hash) = 32),
    base_model       TEXT    NOT NULL,
    job_id           BYTEA    NOT NULL CHECK (octet_length(job_id) = 16),
    version          BIGINT NOT NULL CHECK (version >= 1),
    state            TEXT    NOT NULL CHECK (state IN ('candidate', 'active', 'retired', 'rejected')),
    promotion_receipt BYTEA   CHECK (octet_length(promotion_receipt) = 32),
    body_json        TEXT    NOT NULL CHECK (body_json IS NULL OR body_json::json IS NOT NULL),
    created_ms       BIGINT NOT NULL,
    UNIQUE (job_id, version),
    CHECK (state <> 'active' OR promotion_receipt IS NOT NULL)
);
CREATE UNIQUE INDEX one_active_adapter ON adapters (base_model) WHERE state = 'active';

CREATE TABLE cluster_nodes (
    node_id           BYTEA    NOT NULL PRIMARY KEY CHECK (octet_length(node_id) = 16),
    name              TEXT    NOT NULL UNIQUE,
    role              TEXT    NOT NULL CHECK (role IN ('coordinator', 'rollout_worker')),
    address           TEXT    NOT NULL,
    certificate_hash  BYTEA    NOT NULL UNIQUE CHECK (octet_length(certificate_hash) = 32),
    revoked           BIGINT NOT NULL DEFAULT 0 CHECK (revoked IN (0, 1)),
    body_json         TEXT    NOT NULL CHECK (body_json IS NULL OR body_json::json IS NOT NULL),
    paired_ms         BIGINT NOT NULL
);

CREATE TRIGGER run_events_no_update BEFORE UPDATE ON run_events
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER run_events_no_delete BEFORE DELETE ON run_events
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER freezes_no_update BEFORE UPDATE ON freezes
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER freezes_no_delete BEFORE DELETE ON freezes
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER vault_certificates_no_update BEFORE UPDATE ON vault_certificates
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER vault_certificates_no_delete BEFORE DELETE ON vault_certificates
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER hypotheses_no_delete BEFORE DELETE ON hypotheses
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER vault_charges_no_update BEFORE UPDATE ON vault_charges
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER vault_charges_no_delete BEFORE DELETE ON vault_charges
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER predictions_no_update BEFORE UPDATE ON predictions
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER predictions_no_delete BEFORE DELETE ON predictions
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER prediction_outcomes_no_update BEFORE UPDATE ON prediction_outcomes
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER prediction_outcomes_no_delete BEFORE DELETE ON prediction_outcomes
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
