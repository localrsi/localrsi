-- Which tests a charge stands for. Written in the transaction of the charge, before it.
CREATE TABLE vault_tests (
    freeze_hash    BLOB NOT NULL CHECK (length(freeze_hash) = 32)
                   REFERENCES vault_charges (freeze_hash) DEFERRABLE INITIALLY DEFERRED,
    hypothesis_id  BLOB NOT NULL CHECK (length(hypothesis_id) = 16),
    PRIMARY KEY (freeze_hash, hypothesis_id)
) STRICT, WITHOUT ROWID;

CREATE TRIGGER vault_charges_counted BEFORE INSERT ON vault_charges
WHEN NEW.m_run <> (SELECT COUNT(*) FROM vault_tests WHERE freeze_hash = NEW.freeze_hash)
BEGIN SELECT RAISE(ABORT, 'm_run differs from the manifest'); END;
CREATE TRIGGER vault_tests_closed BEFORE INSERT ON vault_tests
WHEN EXISTS (SELECT 1 FROM vault_charges WHERE freeze_hash = NEW.freeze_hash)
BEGIN SELECT RAISE(ABORT, 'this freeze is already charged'); END;
CREATE TRIGGER vault_tests_no_update BEFORE UPDATE ON vault_tests
BEGIN SELECT RAISE(ABORT, 'vault_tests is append-only'); END;
CREATE TRIGGER vault_tests_no_delete BEFORE DELETE ON vault_tests
BEGIN SELECT RAISE(ABORT, 'vault_tests is append-only'); END;
