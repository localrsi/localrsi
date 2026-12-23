-- CP-161: every answer to an operator command, written in the transaction of the command. The
-- reducer keeps the newest 64 as a cache. A repeat of an ID gets the stored answer, and the same
-- ID with another payload is refused.
CREATE TABLE control_commands (
    run_id          BLOB    NOT NULL REFERENCES runs (run_id),
    actor           TEXT    NOT NULL CHECK (actor IN ('tui', 'signal', 'governor')),
    -- The 64 bits of the unsigned ID.
    command_id      INTEGER NOT NULL,
    payload_digest  BLOB    NOT NULL CHECK (length(payload_digest) = 32),
    ack_json        TEXT    NOT NULL CHECK (json_valid(ack_json)),
    PRIMARY KEY (run_id, actor, command_id)
) STRICT, WITHOUT ROWID;

CREATE TRIGGER control_commands_no_update BEFORE UPDATE ON control_commands
BEGIN SELECT RAISE(ABORT, 'control_commands is append-only'); END;
CREATE TRIGGER control_commands_no_delete BEFORE DELETE ON control_commands
BEGIN SELECT RAISE(ABORT, 'control_commands is append-only'); END;
