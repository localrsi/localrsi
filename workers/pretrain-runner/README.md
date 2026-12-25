# `pretrain-runner`

The sidecar behind the `pretrain-research` template (`docs/sdlc/09-RESEARCH-TEMPLATES-AND-KERNEL.md`, section B.3). It trains small byte-level language models from a declarative genome, measures bits per byte on hash-locked evaluation corpora and returns a deterministic, multiplicative reward. The Rust core decides what to train next and what to certify. This worker only measures.

It needs nothing beyond the Python standard library (3.11 or later). NumPy, MLX and PyTorch are optional extras and are imported lazily.

| Module | Purpose |
| :--- | :--- |
| `genome.py` | Schema and validation (PG-01 to PG-05), parameter counts, the MAP-Elites descriptor, and the exact, coarse and sketch novelty keys with the novelty gate |
| `eval_gate.py` | Deduplicated 60/40 document-hash split, version-2 partition locks, the three-pair contamination audit, BPB, hard gates, reward, the cluster sign-flip test and the freeze manifest |
| `engine.py` | Backend registry, within-document curriculum sampler, step-based LR schedules, the budgeted training loop with rung cutoffs and a wall ceiling |
| `numpy_backend.py` | Reference transformer with a hand-written backward pass (RMSNorm, RoPE, GQA/MQA, QK-norm, 5 activations, tying, AdamW, Muon) |
| `python_backend.py` | Pure-stdlib byte MLP-LM proxy, always available |
| `mlx_backend.py`, `torch_backend.py` | The same transformer on Apple Silicon and CUDA |
| `frames.py`, `server.py` | `02` section 7.2 frames and the Unix domain socket worker loop |
| `runner.py` | The five operations: `preflight`, `fingerprint`, `audit_corpus`, `train_rung`, `evaluate_sealed` |
| `corpus.py` | Root-confined, no-follow directory loader with budgets, and a bounded seeded synthetic corpus |

## Run

```sh
# from the repository root
PYTHONPATH=workers/pretrain-runner python3 -m unittest discover -s workers/pretrain-runner/tests -v
PYTHONPATH=workers/pretrain-runner python3 -m localrsi_pretrain_runner --demo
PYTHONPATH=workers/pretrain-runner python3 -m localrsi_pretrain_runner --config run.json --out receipt.json
PYTHONPATH=workers/pretrain-runner python3 -m localrsi_pretrain_runner --backends
```

`serve <socket>` is the worker mode the core uses. The core appends the socket path as the last argument and writes the one-time token to stdin (`02` section 7.1). Standalone mode never opens the Sealed Vault. `evaluate_sealed` runs only through the core's Vault Gate, which charges `vault-ledger.db` first. Exit codes follow `01` section 2.2: 0 done, 1 failure, 2 usage, 3 policy refusal, 5 resource preflight.

## Determinism

Initialization, batch sampling, the sign-flip test and the cluster bootstrap draw from SplitMix64 keyed by the request seed. The NumPy backend seeds PCG64 from that stream. The learning rate depends only on the step and the schedule horizon (`schedule_steps`), never on elapsed time. Rungs on a wall-clock budget are fair for ranking. The receipt pins the number of steps reached and the horizon, and reproduction and the Sealed look train for exactly that many steps over the same horizon. On one machine the NumPy and pure-Python backends reproduce losses, `loss_digest` and BPB bit for bit. Tests use a fake clock and never depend on wall time.

## Wire contract, version 2 (`docs/sdlc/11c`, `11d`, `11e`)

The Rust core (`crates/localrsi-cli/src/template/`) and this worker speak exactly the shapes below. `e2e_pretrain_research_template` runs both ends, and the unit tests on each side pin the same hash vectors (locks, freeze, canonical JSON, receipt and genome digests).

### Records

`raw_bytes_v2`, one record after another inside `Data` payloads:

```text
u8 partition tag (1 fit, 2 inner_holdout, 3 sealed_vault) | u32 id length (1..=4096) | id |
u16 domain length (<= 64) | domain | u16 group length (<= 256, 0 = no group) | group |
u64 document length | document bytes                                   (all little-endian, UTF-8)
```

The worker decodes one record header at a time and charges the whole encoded record, metadata included, against the request budget before it builds the document.

### Locks

```text
lock_v2(partition, docs) = sha256(hash_parts("localrsi.pretrain.lock.v2",
    [partition, (doc_id, domain, sha256(data)) for docs sorted by doc_id ..., u64le(n) || u64le(total_bytes)]))
```

`hash_parts` prefixes every part, the domain label included, with its u64 little-endian length. When any document of the partition has a source group, the label is `localrsi.pretrain.lock.v2.groups` and each document contributes `(doc_id, domain, group_part, sha256(data))`, with `group_part` `\x00` for no group and `\x01` followed by the UTF-8 name otherwise. A group therefore changes the lock and the freeze; a partition without groups keeps the hash it always had. A lock is exactly `{version: 2, partition, documents, bytes, hash}`, with `partition` one of `fit`, `inner_holdout`, `sealed_vault`. A lock with other keys, another version, a duplicate document ID, or presented for the wrong partition is refused, even when the bytes match. Identical contents are deduplicated before splitting, so two copies of one text cannot land on both sides. The clusters of the Sealed test are found on every document before any copy is dropped, since a dropped copy can be the only link between two sources. Each kept document of a cluster with a source group then carries the cluster key (`c:` and the smallest content digest of the cluster, in hex) as its group, so the lock and the wire bind the whole cluster. The split places a cluster whole, by the bucket of its smallest kept ID (P5-C2a-fix3 #12). A corpus without groups keeps its locks and its split.

### `audit_corpus` and `train_rung`

- Every operation refuses keys it does not read. The lock keys are `fit_lock` and `inner_lock` everywhere; `train_lock` and `eval_lock` are refused.
- `audit_corpus` audits Fit against the inner holdout. `passed` needs bytes on both sides, no overlap above the tolerance, both locks, which must match, and the certified policy: `ngram_bytes = 50` and `max_contaminated_fraction = 0`. Any other policy reports `certified: false` and `passed: false`.
- `train_rung` needs both `fit_lock` and `inner_lock`, and non-empty Fit and inner bytes. Problems with the inner lock appear unprefixed, and problems with the Fit lock prefixed `fit_`. Both are integrity failures (reward −0.2) and no step is trained. So is any audit policy other than PE-02's (`ngram_bytes = 50`, tolerance 0): only a certified audit can accept a trial, and the receipt records it as `audit_policy`.
- Budget keys are `rung`, `wall_seconds`, `max_steps`, `schedule_steps`, `step_seconds_max`, `memory_bytes_max` and `eval_every`. Unknown keys are refused.
  - With `max_steps`, the run is step-based, and `wall_seconds` becomes a hard ceiling checked before every step and again after it: a step that ends past the ceiling ends the run with status `wall_clock`, and never `ok`.
  - Without `max_steps`, the run is time-based, and `schedule_steps` is required.
- `eval_window` (default 32, at most 8192) sets the evaluation protocol `document_windows.v1`: non-overlapping windows inside each document. A non-finite log-probability, a positive log-probability beyond 1e-12 of noise, or a non-finite measurement is an integrity failure.
- An accepted trial's receipt carries `freeze_entry = {exact, steps, schedule_steps}`, which goes into the manifest unchanged. Rejected trials carry `null`.
- The core refuses a trial receipt whose numbers disagree (P5-C2a-fix3 #11). `assessment.measured_bpb` must equal `inner_eval.bpb`. An accepted trial must rank exactly that BPB, scored over every Inner byte (`inner_eval.scored_bytes` is the Inner lock's `bytes`), and must have completed exactly `max_steps` steps. Unless the verdict is `rejected_integrity`, `tokens_seen = steps * tokens_per_step`, and each completed step has exactly the tokens its backend trains on for the genome (P5-C2a-fix4 #11): `min(batch_size, 4) * min(seq_len, 8)` on the python backend (`tokens_in`), `batch_size * seq_len` on numpy, mlx and torch.

### Freeze manifest

`eval_gate.freeze_manifest` builds the manifest, and `validate_manifest` refuses anything else. Every value is an integer, a string or null, so canonical JSON (sorted keys, no whitespace) is identical in Rust and Python.

```json
{
  "schema": "localrsi.pretrain.freeze.v2",
  "seed": 0,
  "backend": "python",
  "baseline": {"exact": "<64 hex>", "steps": 400, "schedule_steps": 400},
  "finalists": [{"exact": "<64 hex>", "steps": 412, "schedule_steps": 500}],
  "locks": {"fit": {"version": 2, "...": "..."}, "inner_holdout": {"...": "..."}, "sealed_vault": {"...": "..."}},
  "eval": {"protocol": "document_windows.v1", "window": 32},
  "audit": {"ngram_bytes": 50, "max_contaminated_ppm": 0,
            "pairs": ["fit:inner_holdout", "fit:sealed_vault", "inner_holdout:sealed_vault"]},
  "test": {"method": "cluster_sign_flip.v1", "cluster": "content_or_source_group", "min_clusters": 8,
           "exact_max_clusters": 16, "max_clusters": 256, "replicates": 10000, "ci_replicates": 2000,
           "ci_level_pct": 95},
  "limits": {"memory_bytes_max": 2147483648, "wall_seconds_max": null, "step_milliseconds_max": 10000},
  "multiplicity": {"method": "bh", "alpha": "0.05"}
}
```

`freeze_hash = sha256(hash_parts("localrsi.pretrain.freeze.v2", [canonical_json(manifest)]))`. `backend` is the resolved backend (a trial receipt's `train.backend`), never `auto`. The audit block is fixed. A finalist may appear only once, and there are at most 64. `step_milliseconds_max` (1 to 10^10) is the step ceiling of the rung the finalists were ranked on, which the replay keeps. `multiplicity` binds the Vault correction: `method` is `bh`, `by` or `holm` and `alpha` is the level as a decimal string in (0, 1).

### `evaluate_sealed`

The request is exactly `{op, manifest, freeze_hash, finalists: [{genome}], baseline: {genome}}`, plus the bytes of **all three** partitions. Any other key is refused, because every setting comes from the manifest. The gate:

1. checks the manifest and its hash, and matches each genome to its frozen fingerprint;
2. checks that the frozen backend is the one that would run, and verifies the three locks;
3. audits Fit–Inner, Fit–Sealed and Inner–Sealed at n = 50 with zero tolerance. Any overlap is a `security` error;
4. retrains the baseline and each finalist for their pinned steps over their horizons under the frozen wall, step and memory ceilings, and runs every PE-01 to PE-08 gate of `assess` on each. A baseline that fails stops the gate (`baseline_failed`); a finalist that fails is not compared and carries `p = 1`;
5. scores each accepted run once on the Sealed bytes, streaming exact sums per document;
6. compares each finalist with the baseline using a paired sign-flip test over independent clusters.

How the test works:

- A cluster is a connected component of documents joined by identical content OR the same source group, so copies and shared sources fall into one cluster: twelve copies under twelve groups are one cluster. The receipt reports `source_clusters`, which the core recomputes from the Sealed documents. Above 256 clusters, the clusters are merged round-robin.
- With fewer than 8 clusters the result is `insufficient_clusters` with `p = 1`.
- Up to 16 clusters, every sign pattern is enumerated, which gives an exact p-value. Above that, `p = (1 + b) / (R + 1)` from Monte Carlo. One cluster can never give less than 1/2.
- The confidence interval is a cluster bootstrap, widened by `sqrt(G / (G - 1))`.

Each finalist row carries `comparison`, `p_value` (one-sided, unadjusted) and `certifiable`. The verifier applies the frozen correction (`multiplicity.method`, never silently BH) and considers only rows with `certifiable: true`. A failed finalist has `p = 1`. The core also recomputes each receipt's `receipt_hash`, the genome `exact` from the echoed genome, the cluster count, method, replicate grid, effect and scored bytes, and refuses a receipt that disagrees.

A `comparison` also carries `cluster_deltas`: the per-cluster paired differences `D_g` after merging, in the order the test used them, at most `max_clusters` finite floats. It also carries `positive_clusters` and `nonzero_clusters`. The core recomputes everything from `cluster_deltas` (P5-C2a-fix3 #10):

- their number is `clusters`, and the two counts are the counts of `D_g > 0` and `D_g != 0`;
- `delta_bpb` is `math.fsum(cluster_deltas)` divided by the Sealed bytes;
- `p_value` is recomputed bit for bit with exact arithmetic: up to 16 clusters over every sign pattern, and above that over the worker's own Monte Carlo stream `SplitMix64.derive(seed + i, "sealed-sign-flip")` for finalist `i`.

So 6 positive clusters of 12 can never claim `p = 1/4096`.

### Worker loop

- The token on stdin is 32 to 256 hex characters, read with a bound.
- Request IDs start at 1. `Cancel` stops only the request whose ID it names; a stale ID is ignored.
- Heartbeats carry `resident_bytes`, `accelerator_bytes`, `busy`, `request_id` and a two-number `progress`.
- One request is at most 200,000 documents and 1 GiB, and never more than a quarter of the Welcome memory limit.
- A frame must arrive in full within an absolute deadline.
- A request may carry `deadline_ms` (1 to 10^10). The worker removes it before the operation runs, cancels the job at that instant with `deadline_exceeded` (class `budget`), and gives every reply of the job, the wait for the send lock included, the same deadline plus 5 seconds.
- Above the memory limit, the worker cancels the job, replies `memory_limit` (class `budget`) and exits 1.

### Standalone mode

The config is at most 1 MiB. Its keys are `corpus`, `split_seed`, `fold`, `baseline_genome` and the request keys of the operation.

The directory loader:

- opens the root one component at a time from `/` and every directory relative to its parent's descriptor, without following links; a link is followed only when root owns both it and the directory holding it (`/var`, `/tmp` on macOS);
- never follows a symlink, stays on the file system of the root (a mount point below it is refused as `corpus_mount`, as in the CLI), refuses special files, and refuses files and directories that change while being read;
- counts every listed name, in every directory, against one entry budget of 400,000;
- skips top-level dot entries;
- checks the per-file (8 MiB), total (1 GiB) and count (200,000) budgets before reading.

A link or special file exits 3, and a corpus over budget exits 5. Receipts are written atomically: temporary file, `fsync`, rename.
