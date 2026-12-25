-- `11f`, H-4: a try is named by a number that its run never gives again. A cost can arrive after
-- the rows of its turn were deleted, and the number of the row in its step was then the number of
-- a try of the next turn, which got the cost of another request.
CREATE TABLE step_attempts_by_id (
    attempt_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    step_id             BLOB    NOT NULL REFERENCES steps (step_id),
    run_id              BLOB    NOT NULL REFERENCES runs (run_id),
    -- The most that the try can cost.
    reserved_micro_usd  INTEGER NOT NULL CHECK (reserved_micro_usd >= 0),
    -- What it did cost. NULL while nobody knows, and then the reservation counts.
    billed_micro_usd    INTEGER CHECK (billed_micro_usd >= 0),
    started_ms          INTEGER NOT NULL
) STRICT;

INSERT INTO step_attempts_by_id (step_id, run_id, reserved_micro_usd, billed_micro_usd, started_ms)
SELECT step_id, run_id, reserved_micro_usd, billed_micro_usd, started_ms
FROM step_attempts ORDER BY started_ms, step_id, attempt;

DROP TABLE step_attempts;
ALTER TABLE step_attempts_by_id RENAME TO step_attempts;
CREATE INDEX step_attempts_step ON step_attempts (step_id);
