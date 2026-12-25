-- `vault_ledger/0003_former_lineages.sql` for Postgres.
SET LOCAL search_path = localrsi, public;

CREATE TABLE former_lineages (
    lineage  BYTEA NOT NULL CHECK (octet_length(lineage) = 32),
    former   BYTEA NOT NULL CHECK (octet_length(former) = 32),
    PRIMARY KEY (lineage, former)
);
CREATE INDEX vault_charges_by_vault ON vault_charges (vault_fingerprint);

CREATE TRIGGER former_lineages_no_update BEFORE UPDATE ON former_lineages
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER former_lineages_no_delete BEFORE DELETE ON former_lineages
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
