-- `state/0003_control_commands.sql` for Postgres.
SET LOCAL search_path = localrsi, public;

CREATE TABLE control_commands (
    run_id          BYTEA    NOT NULL REFERENCES runs (run_id),
    actor           TEXT    NOT NULL CHECK (actor IN ('tui', 'signal', 'governor')),
    -- The 64 bits of the unsigned ID.
    command_id      BIGINT NOT NULL,
    payload_digest  BYTEA    NOT NULL CHECK (octet_length(payload_digest) = 32),
    ack_json        TEXT    NOT NULL CHECK (ack_json IS NULL OR ack_json::json IS NOT NULL),
    PRIMARY KEY (run_id, actor, command_id)
);

CREATE TRIGGER control_commands_no_update BEFORE UPDATE ON control_commands
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
CREATE TRIGGER control_commands_no_delete BEFORE DELETE ON control_commands
FOR EACH ROW EXECUTE FUNCTION reject_mutation();
