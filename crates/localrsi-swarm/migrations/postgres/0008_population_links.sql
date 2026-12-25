-- `vault_ledger/0005_population_links.sql` for Postgres.
SET LOCAL search_path = localrsi, public;

CREATE TABLE population_links (
    lineage        BYTEA    NOT NULL CHECK (octet_length(lineage) = 32),
    other          BYTEA    NOT NULL CHECK (octet_length(other) = 32),
    verdict        TEXT     NOT NULL CHECK (verdict IN ('same_rows', 'not_excluded')),
    version        BIGINT   NOT NULL CHECK (version > 0),
    population_id  BIGINT   NOT NULL REFERENCES populations (population_id),
    linked_ms      BIGINT   NOT NULL,
    PRIMARY KEY (lineage, other)
);
CREATE INDEX former_lineages_by_former ON former_lineages (former);

INSERT INTO populations (lineage, sketch_hash, sketch)
SELECT DISTINCT c.lineage, c.lineage, CAST('\x00' AS BYTEA) FROM vault_charges AS c
WHERE NOT EXISTS (SELECT 1 FROM populations AS p WHERE p.lineage = c.lineage);

CREATE TRIGGER population_links_no_update BEFORE UPDATE ON population_links
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER population_links_no_delete BEFORE DELETE ON population_links
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
