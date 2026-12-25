-- name: acquire_lease
UPDATE runs SET lease_owner = :owner, lease_epoch = lease_epoch + 1, lease_expires_ms = :expires, updated_ms = :now
WHERE run_id = :run AND (lease_expires_ms <= :now OR lease_owner = :owner)
RETURNING lease_epoch;

-- name: fence
-- First statement of every write transaction. No changed row means LeaseLost.
UPDATE runs SET updated_ms = :now WHERE run_id = :run AND lease_epoch = :epoch;

-- name: read_ends
-- What the next hypothesis, event and log entry of the run follow. The writer keeps them from one transaction
-- to the next. lsn and chain are NULL while the log is empty.
SELECT r.m_run, r.last_seq, c.lsn, c.chain
FROM runs AS r LEFT JOIN control_log AS c
    ON c.run_id = r.run_id AND c.lsn = (SELECT MAX(l.lsn) FROM control_log AS l WHERE l.run_id = r.run_id)
WHERE r.run_id = :run;

-- name: advance_phase
UPDATE runs SET phase = :to WHERE run_id = :run AND phase = :from RETURNING phase;

-- name: reserve
-- No changed row means BudgetExhausted.
UPDATE runs SET spend_reserved = spend_reserved + :spend, tokens_reserved = tokens_reserved + :tokens
WHERE run_id = :run
  AND (max_spend_microusd IS NULL OR spend_settled + spend_reserved + :spend <= max_spend_microusd)
  AND (max_tokens IS NULL OR tokens_settled + tokens_reserved + :tokens <= max_tokens);

-- name: open_step
-- the visible epoch and the policy tag. For a tool step the epoch and both hashes are
-- NULL and adapter_version is 0. `specialize` and `train` have no epochs and pass NULL.
INSERT INTO steps (step_id, run_id, agent_id, step_index, kind, input_hash, state, reserved_spend, reserved_tokens, started_ms,
                   visible_epoch, base_weights_hash, adapter_hash, adapter_version)
VALUES (:step, :run, :agent, :step_index, :kind, :input_hash, 'started', :spend, :tokens, :now,
        :visible_epoch, :base_weights_hash, :adapter_hash, :adapter_version);

-- name: charge_abandoned
-- A step found in 'started' was interrupted. Its reservation is assumed spent.
UPDATE runs SET spend_settled = spend_settled + s.reserved_spend, spend_reserved = spend_reserved - s.reserved_spend,
                tokens_settled = tokens_settled + s.reserved_tokens, tokens_reserved = tokens_reserved - s.reserved_tokens
FROM (SELECT run_id AS rid, reserved_spend, reserved_tokens FROM steps WHERE step_id = :step AND state = 'started') AS s
WHERE runs.run_id = s.rid
RETURNING spend_settled;

-- name: retry_step
UPDATE steps SET attempt = attempt + 1, reserved_spend = :spend, reserved_tokens = :tokens, started_ms = :now
WHERE step_id = :step AND state = 'started' AND attempt < :max_attempts
RETURNING attempt;

-- name: quarantine_step
UPDATE steps SET state = 'quarantined', finished_ms = :now, reserved_spend = 0, reserved_tokens = 0
WHERE step_id = :step AND state = 'started' AND attempt >= :max_attempts
RETURNING agent_id;

-- name: settle_run
-- No changed row means that the step does not run any more.
UPDATE runs SET spend_settled = spend_settled + :actual_spend, tokens_settled = tokens_settled + :actual_tokens,
                spend_reserved = spend_reserved - (SELECT reserved_spend FROM steps WHERE step_id = :step),
                tokens_reserved = tokens_reserved - (SELECT reserved_tokens FROM steps WHERE step_id = :step)
WHERE run_id = (SELECT run_id FROM steps WHERE step_id = :step AND state = 'started');

-- name: finish_step
-- cached_tokens and tool_deadline are written.
UPDATE steps SET state = 'ok', output_hash = :output_hash, prompt_tokens = :prompt_tokens, cached_tokens = :cached_tokens,
                 completion_tokens = :completion_tokens, spend = :actual_spend, tool_deadline = :tool_deadline,
                 finished_ms = :now
WHERE step_id = :step AND state = 'started';

-- name: fail_step
-- For StepOutcome::Err. Runs after settle_run, or after charge_abandoned when the usage is
-- unknown. :error is the JSON of ErrorReport.
UPDATE steps SET state = 'error', error_json = :error, prompt_tokens = :prompt_tokens, cached_tokens = :cached_tokens,
                 completion_tokens = :completion_tokens, spend = :actual_spend, tool_deadline = :tool_deadline,
                 finished_ms = :now
WHERE step_id = :step AND state = 'started';

-- name: reserve_attempt
-- Before a request leaves that may be billed. The ID is never given again, also when its row is
-- deleted. No row means that the step does not run any more.
INSERT INTO step_attempts (step_id, run_id, reserved_micro_usd, started_ms)
SELECT s.step_id, s.run_id, :spend, :now
FROM steps AS s WHERE s.step_id = :step AND s.run_id = :run AND s.state = 'started'
RETURNING attempt_id;

-- name: settle_attempt
-- What the try did cost. No row means that the end of its turn is on disk already.
UPDATE step_attempts SET billed_micro_usd = :actual_spend WHERE attempt_id = :attempt AND run_id = :run
RETURNING attempt_id;

-- name: lose_attempts
-- After charge_abandoned. :lost is what the tries of the step can have cost beyond its reservation,
-- and what the turns before did cost if the step ends here. Those have used :lost_tokens.
UPDATE runs SET spend_settled = spend_settled + :lost, tokens_settled = tokens_settled + :lost_tokens
WHERE run_id = :run;

-- name: forget_attempts
-- In the transaction that records the real cost of the turn.
DELETE FROM step_attempts WHERE step_id = :step;

-- name: count_crash
-- A worker process that a program has killed. The count is of the run, whatever process it is in.
INSERT INTO program_crashes (run_id, code_hash, crashes, last_ms) VALUES (:run, :code, 1, :now)
ON CONFLICT (run_id, code_hash) DO UPDATE SET crashes = program_crashes.crashes + 1, last_ms = excluded.last_ms
RETURNING crashes;

-- name: apply_turn
-- A turn may end long after its model step, so the epoch is written separately, once.
UPDATE steps SET applied_epoch = :epoch
WHERE step_id = :step AND kind = 'model' AND state <> 'started' AND applied_epoch IS NULL;

-- name: append_event
UPDATE runs SET last_seq = last_seq + 1 WHERE run_id = :run;
INSERT INTO run_events (run_id, seq, at_ms, event, body_json)
SELECT run_id, last_seq, :now, :event, :body FROM runs WHERE run_id = :run;

-- name: append_control
INSERT INTO control_log (run_id, lsn, at_ms, epoch, kind, body_json, chain)
VALUES (:run, :lsn, :at, :epoch, :kind, :body, :chain);

-- name: close_epoch
INSERT INTO epochs (run_id, epoch, closed_lsn, closed_by, turns, active_target, routes_up, islands_held, state_hash, search_hash)
VALUES (:run, :epoch, :lsn, :closed_by, :turns, :active_target, :routes_up, :islands_held, :state_hash, :search_hash);

-- name: register_hypothesis
INSERT INTO hypotheses (hypothesis_id, run_id, ordinal, claim_hash, claim_json, claim_version, status)
VALUES (:hypothesis, :run, (SELECT m_run + 1 FROM runs WHERE run_id = :run), :claim_hash, :claim, :claim_version, 'registered')
ON CONFLICT DO NOTHING;

-- name: register_implicit
-- Once per unseen group, after register_hypothesis, in the same transaction. Many of them run in one text and
-- are counted together, so the last ordinal comes from the table and not from m_run. The run comes from its own
-- table: SQLite compiles the statement again for every row if MAX() stands beside a parameter.
INSERT INTO hypotheses (hypothesis_id, run_id, ordinal, status)
VALUES (:hypothesis, :run,
        (SELECT COALESCE((SELECT MAX(h.ordinal) FROM hypotheses AS h WHERE h.run_id = r.run_id), 0) + 1
         FROM runs AS r WHERE r.run_id = :run),
        'implicit')
ON CONFLICT DO NOTHING;

-- name: count_hypothesis
-- After every insert above that added a row, or once for several with their number.
UPDATE runs SET m_run = m_run + :new WHERE run_id = :run;

-- name: put_receipt
-- The hash is that of the body, so a known one is the same receipt.
INSERT INTO verification_receipts (receipt_hash, run_id, kind, subject, schema_version, body_json, created_ms)
VALUES (:receipt, :run, :kind, :subject, :version, :body, :now)
ON CONFLICT (receipt_hash) DO NOTHING;

-- name: put_blob
INSERT INTO blobs (blob_hash, codec, raw_bytes, body) VALUES (:hash, :codec, :raw_bytes, :body)
ON CONFLICT (blob_hash) DO NOTHING;

-- name: put_message
INSERT INTO agent_messages (agent_id, position, blob_hash) VALUES (:agent, :position, :hash);

-- name: put_agent
INSERT INTO agents (agent_id, run_id, role, island, phase, next_step, tool_calls, tokens_used, target, archetype, rung, stop_reason)
VALUES (:agent, :run, :role, :island, :phase, :next_step, :tool_calls, :tokens, :target, :archetype, :rung, :stop)
ON CONFLICT (agent_id) DO UPDATE SET
    phase = excluded.phase, next_step = excluded.next_step, tool_calls = excluded.tool_calls,
    tokens_used = excluded.tokens_used, rung = excluded.rung, stop_reason = excluded.stop_reason;

-- name: move_agent
-- As put_agent, for an agent that has a step and so has a row. That is almost always, and this one takes a
-- fraction of the time and of the memory.
UPDATE agents SET phase = :phase, next_step = :next_step, tool_calls = :tool_calls, tokens_used = :tokens,
                  rung = :rung, stop_reason = :stop
WHERE agent_id = :agent;

-- name: offer_elite
-- complexity_band is part of the key.
INSERT INTO archive_cells (run_id, island, entity, measure_family, method, effect_band, complexity_band, schema_version, elite, score)
VALUES (:run, :island, :entity, :family, :method, :band, :complexity, 2, :elite, :score)
ON CONFLICT (run_id, island, entity, measure_family, method, effect_band, complexity_band) DO UPDATE SET
    visits = archive_cells.visits + 1,
    elite = CASE WHEN excluded.score > archive_cells.score
                   OR (excluded.score = archive_cells.score AND excluded.elite < archive_cells.elite)
                 THEN excluded.elite ELSE archive_cells.elite END,
    score = CASE WHEN excluded.score > archive_cells.score THEN excluded.score ELSE archive_cells.score END
RETURNING elite;

-- name: vacate_cell
-- No row means the elite was replaced already.
DELETE FROM archive_cells
WHERE run_id = :run AND island = :island AND entity = :entity AND measure_family = :family AND method = :method
  AND effect_band = :band AND complexity_band = :complexity AND elite = :elite
RETURNING score;

-- name: list_test
-- vault-ledger.db. Once per hypothesis, in the transaction of charge_vault and before it.
INSERT INTO vault_tests (freeze_hash, hypothesis_id) VALUES (:freeze, :hypothesis);

-- name: link_lineage
-- vault-ledger.db. Before charge_vault, once per lineage that earlier versions gave to this data.
INSERT INTO former_lineages (lineage, former) VALUES (:lineage, :former) ON CONFLICT (lineage, former) DO NOTHING;

-- name: add_population
-- vault-ledger.db. After the sketches of all other lineages were compared with it, in one transaction.
INSERT INTO populations (lineage, sketch_hash, sketch) VALUES (:lineage, :sketch_hash, :sketch)
ON CONFLICT (lineage, sketch_hash) DO NOTHING;

-- name: link_population
-- vault-ledger.db. Why link_lineage joined these two, in the same transaction. The first reason stays.
INSERT INTO population_links (lineage, other, verdict, version, population_id, linked_ms)
VALUES (:lineage, :other, :verdict, :version, :population, :now)
ON CONFLICT (lineage, other) DO NOTHING;

-- name: charge_vault
-- Its own transaction, taken with BEGIN IMMEDIATE. Durable before the first vault read.
-- An earlier charge counts if it was for this very vault, or for one of its kin: the same lineage, a
-- lineage that an earlier version gave to it, one with the same rows, or, step by step, any lineage
-- charged for the same vault. A time range excludes a charge of the same lineage only: with other columns
-- it may be the range of another column.
WITH RECURSIVE linked (lineage, other) AS (
    SELECT f.lineage, f.former FROM former_lineages AS f
    UNION
    SELECT a.lineage, b.lineage FROM vault_charges AS a
    JOIN vault_charges AS b ON b.vault_fingerprint = a.vault_fingerprint
), kin (lineage) AS (
    SELECT c.lineage FROM vault_charges AS c WHERE c.lineage = :lineage OR c.vault_fingerprint = :vault
    UNION
    SELECT f.former FROM former_lineages AS f WHERE f.lineage = :lineage
    UNION
    SELECT linked.other FROM kin JOIN linked ON linked.lineage = kin.lineage
), prior AS (
    SELECT COALESCE(SUM(c.m_run), 0) AS m, COUNT(*) FILTER (WHERE c.finalists > 0) AS uses FROM vault_charges AS c
    WHERE c.vault_fingerprint = :vault
       OR (c.lineage IN (SELECT kin.lineage FROM kin)
           AND NOT (c.lineage = :lineage AND c.range_start_ms IS NOT NULL AND :range_start IS NOT NULL
                    AND (c.range_end_ms < :range_start OR c.range_start_ms > :range_end)))
)
INSERT INTO vault_charges (freeze_hash, run_id, vault_fingerprint, lineage, range_start_ms, range_end_ms,
                           m_run, finalists, m_prior, uses_prior, ledger_new, charged_ms)
SELECT :freeze, :run, :vault, :lineage, :range_start, :range_end, :m_run, :finalists, prior.m, prior.uses,
       CASE WHEN EXISTS (SELECT 1 FROM vault_charges AS c JOIN kin ON kin.lineage = c.lineage) THEN 0 ELSE 1 END,
       :now
FROM prior WHERE TRUE
ON CONFLICT (freeze_hash) DO NOTHING;

-- name: read_charge
SELECT m_run, m_prior, uses_prior, ledger_new FROM vault_charges WHERE freeze_hash = :freeze;

-- name: evict_memo
DELETE FROM sql_memo WHERE memo_key IN (
    SELECT memo_key FROM (
        SELECT memo_key, SUM(size_bytes) OVER (ORDER BY last_used DESC, memo_key) AS running FROM sql_memo
    ) AS ranked WHERE running > :budget);

-- name: calibration
SELECT COUNT(*) AS scored, AVG(covered) AS coverage, AVG(absolute_error) AS mean_absolute_error
FROM (SELECT o.covered, o.absolute_error FROM prediction_outcomes AS o
      JOIN predictions AS p ON p.prediction_id = o.prediction_id
      WHERE p.program_id = :program ORDER BY p.seq DESC LIMIT :window) AS recent;

-- name: promote_adapter
UPDATE adapters SET state = 'retired'
WHERE state = 'active' AND base_model = (SELECT base_model FROM adapters WHERE adapter_hash = :adapter);
UPDATE adapters SET state = 'active', promotion_receipt = :receipt WHERE adapter_hash = :adapter RETURNING version;

-- name: stale_batches
UPDATE rollout_batches SET state = 'stale'
WHERE run_id = :run AND state = 'accepted' AND adapter_version < :oldest_accepted;

-- name: consume_batch
-- In the transaction that writes the checkpoint. No row means it was used or is stale.
UPDATE rollout_batches SET state = 'consumed', consumed_step = :optimizer_step
WHERE batch_id = :batch AND state = 'accepted' RETURNING rollouts;
