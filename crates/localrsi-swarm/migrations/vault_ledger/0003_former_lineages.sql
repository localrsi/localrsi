-- Up to version 0.1 a lineage was made of the source name and the schema. Renaming a directory
-- changed it, and M and the looks began again. The charges keep the lineage they were written
-- with. This table says which lineages of today they belong to.
CREATE TABLE former_lineages (
    lineage  BLOB NOT NULL CHECK (length(lineage) = 32),
    former   BLOB NOT NULL CHECK (length(former) = 32),
    PRIMARY KEY (lineage, former)
) STRICT, WITHOUT ROWID;
CREATE INDEX vault_charges_by_vault ON vault_charges (vault_fingerprint);

CREATE TRIGGER former_lineages_no_update BEFORE UPDATE ON former_lineages
BEGIN SELECT RAISE(ABORT, 'former_lineages is append-only'); END;
CREATE TRIGGER former_lineages_no_delete BEFORE DELETE ON former_lineages
BEGIN SELECT RAISE(ABORT, 'former_lineages is append-only'); END;
