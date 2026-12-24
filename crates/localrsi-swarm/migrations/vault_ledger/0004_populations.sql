-- `11f`, H-2: a lineage is made of column names, so a new column began a new one, with M and the looks
-- at zero. A sketch is a sample of the rows behind a lineage, as hashes. When a source is sealed, its
-- sketches are compared with these, and `former_lineages` gets a row in both directions for each
-- lineage with the same rows.
CREATE TABLE populations (
    population_id  INTEGER PRIMARY KEY,
    lineage        BLOB    NOT NULL CHECK (length(lineage) = 32),
    sketch_hash    BLOB    NOT NULL CHECK (length(sketch_hash) = 32),
    sketch         BLOB    NOT NULL,
    UNIQUE (lineage, sketch_hash)
) STRICT;

CREATE TRIGGER populations_no_update BEFORE UPDATE ON populations
BEGIN SELECT RAISE(ABORT, 'populations is append-only'); END;
CREATE TRIGGER populations_no_delete BEFORE DELETE ON populations
BEGIN SELECT RAISE(ABORT, 'populations is append-only'); END;
