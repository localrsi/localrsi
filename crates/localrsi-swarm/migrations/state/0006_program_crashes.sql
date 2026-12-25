-- `11f`, P2-L2: a program that has killed two workers is blocked (FR-032). The first crash was only in
-- the memory of the process, so a run that was resumed gave each program another one.
CREATE TABLE program_crashes (
    run_id     BLOB    NOT NULL REFERENCES runs (run_id),
    code_hash  BLOB    NOT NULL CHECK (length(code_hash) = 32),
    crashes    INTEGER NOT NULL CHECK (crashes > 0),
    last_ms    INTEGER NOT NULL,
    PRIMARY KEY (run_id, code_hash)
) STRICT, WITHOUT ROWID;
