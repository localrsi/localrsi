-- `11f`, H-4: the tries of a model turn that a provider may bill. A row is on disk before the
-- request leaves, so a crash cannot hide a try behind the single reservation of its step. The
-- batch that records the end of the turn deletes the rows, because it has the real cost.
CREATE TABLE step_attempts (
    step_id             BLOB    NOT NULL REFERENCES steps (step_id),
    attempt             INTEGER NOT NULL CHECK (attempt >= 1),
    run_id              BLOB    NOT NULL REFERENCES runs (run_id),
    -- The most that the try can cost.
    reserved_micro_usd  INTEGER NOT NULL CHECK (reserved_micro_usd >= 0),
    -- What it did cost. NULL while nobody knows, and then the reservation counts.
    billed_micro_usd    INTEGER CHECK (billed_micro_usd >= 0),
    started_ms          INTEGER NOT NULL,
    PRIMARY KEY (step_id, attempt)
) STRICT, WITHOUT ROWID;
