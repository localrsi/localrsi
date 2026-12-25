-- `11f`, section 11 (SYS-7): every turn changes the phase of an agent a few times and registers the
-- groups of its queries, so these two indexes were a sixth of the pages of a commit.
-- No reader needs the first one: the agents of a run are at most a few thousand rows.
DROP INDEX agents_by_phase;
-- Nobody asks for the rows that only count for M (`implicit`), and nearly all rows are such ones.
DROP INDEX hypotheses_by_status;
CREATE INDEX hypotheses_by_status ON hypotheses (run_id, status, p_log10) WHERE status <> 'implicit';
