-- `vault_ledger/0004_populations.sql` for Postgres.
SET LOCAL search_path = localrsi, public;

CREATE TABLE populations (
    population_id  BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    lineage        BYTEA    NOT NULL CHECK (octet_length(lineage) = 32),
    sketch_hash    BYTEA    NOT NULL CHECK (octet_length(sketch_hash) = 32),
    sketch         BYTEA    NOT NULL,
    UNIQUE (lineage, sketch_hash)
);

CREATE TRIGGER populations_no_update BEFORE UPDATE ON populations
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER populations_no_delete BEFORE DELETE ON populations
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
