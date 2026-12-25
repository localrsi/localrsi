-- `11f`, H-2: which lineages were joined because of their rows, by which sketch and by which version of
-- the comparison. `not_excluded` means that nobody could tell whether the rows are the same: the
-- charges are carried over, because a count must never start again without a reason.
CREATE TABLE population_links (
    lineage        BLOB    NOT NULL CHECK (length(lineage) = 32),
    other          BLOB    NOT NULL CHECK (length(other) = 32),
    verdict        TEXT    NOT NULL CHECK (verdict IN ('same_rows', 'not_excluded')),
    -- Of the comparison, not of the sketch.
    version        INTEGER NOT NULL CHECK (version > 0),
    -- The earlier sketch that was compared.
    population_id  INTEGER NOT NULL REFERENCES populations (population_id),
    linked_ms      INTEGER NOT NULL,
    PRIMARY KEY (lineage, other)
) STRICT, WITHOUT ROWID;
CREATE INDEX former_lineages_by_former ON former_lineages (former);

-- A lineage that was charged before there were sketches. Nothing is known about its rows, so nothing
-- excludes that they are the ones of a lineage to come. A real sketch of the lineage replaces this one.
INSERT INTO populations (lineage, sketch_hash, sketch)
SELECT DISTINCT c.lineage, c.lineage, x'00' FROM vault_charges AS c
WHERE NOT EXISTS (SELECT 1 FROM populations AS p WHERE p.lineage = c.lineage);

CREATE TRIGGER population_links_no_update BEFORE UPDATE ON population_links
BEGIN SELECT RAISE(ABORT, 'population_links is append-only'); END;
CREATE TRIGGER population_links_no_delete BEFORE DELETE ON population_links
BEGIN SELECT RAISE(ABORT, 'population_links is append-only'); END;
