-- `state/0007_indexes_of_a_commit.sql` for Postgres.
SET LOCAL search_path = localrsi, public;

DROP INDEX agents_by_phase;
DROP INDEX hypotheses_by_status;
CREATE INDEX hypotheses_by_status ON hypotheses (run_id, status, p_log10) WHERE status <> 'implicit';
