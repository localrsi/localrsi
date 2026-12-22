-- .localrsi/vault-ledger.db: append-only, shared by every run in the project.

CREATE TABLE vault_charges (
    charge_id          INTEGER PRIMARY KEY,
    freeze_hash        BLOB    NOT NULL UNIQUE CHECK (length(freeze_hash) = 32),
    run_id             BLOB    NOT NULL CHECK (length(run_id) = 16),
    vault_fingerprint  BLOB    NOT NULL CHECK (length(vault_fingerprint) = 32),
    lineage            BLOB    NOT NULL CHECK (length(lineage) = 32),
    range_start_ms     INTEGER,
    range_end_ms       INTEGER,
    m_run              INTEGER NOT NULL CHECK (m_run >= 0),
    -- 0 means the vault stayed closed: m_run still counts, the charge is not a use.
    finalists          INTEGER NOT NULL CHECK (finalists BETWEEN 0 AND m_run),
    m_prior            INTEGER NOT NULL CHECK (m_prior >= 0),
    uses_prior         INTEGER NOT NULL CHECK (uses_prior >= 0),
    ledger_new         INTEGER NOT NULL CHECK (ledger_new IN (0, 1)),
    charged_ms         INTEGER NOT NULL,
    CHECK ((range_start_ms IS NULL) = (range_end_ms IS NULL)),
    CHECK (range_start_ms <= range_end_ms)
) STRICT;
CREATE INDEX vault_charges_by_lineage ON vault_charges (lineage);

CREATE TRIGGER vault_charges_no_update BEFORE UPDATE ON vault_charges
BEGIN SELECT RAISE(ABORT, 'vault_charges is append-only'); END;
CREATE TRIGGER vault_charges_no_delete BEFORE DELETE ON vault_charges
BEGIN SELECT RAISE(ABORT, 'vault_charges is append-only'); END;
