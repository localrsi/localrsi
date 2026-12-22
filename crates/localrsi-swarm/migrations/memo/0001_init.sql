-- .localrsi/memo.db: disposable. Discovery results only; deleting the file is always safe.

CREATE TABLE sql_memo (
    memo_key    BLOB    NOT NULL PRIMARY KEY CHECK (length(memo_key) = 32),
    size_bytes  INTEGER NOT NULL CHECK (size_bytes = length(arrow_ipc)),
    -- Logical clock: max(last_used) + 1 at each access. No wall time.
    last_used   INTEGER NOT NULL,
    arrow_ipc   BLOB    NOT NULL
) STRICT;
CREATE INDEX sql_memo_lru ON sql_memo (last_used, size_bytes);
