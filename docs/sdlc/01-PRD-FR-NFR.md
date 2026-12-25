# 01. Product Requirements, Functional Requirements and Non-Functional Requirements

| Field | Value |
| :--- | :--- |
| Product | `localrsi` v0.1.0 |
| Status | Reconciled in the Phase 3 review (`07-SPEC-REVIEW.md`) |
| Owns | Product scope, CLI surface, capability matrix, every `FR-*` and `NFR-*` ID, numeric acceptance thresholds |
| Defers to | `02` crate DAG, `03` trait signatures and wire schemas, `04` vault algorithms and threat model, `05` reward math and training hyperparameters, `06` benchmark protocols |
| External facts checked | 2026-12-22, sources in section 9 |

**Precedence.** `CLAUDE.md` invariants override this document. This document overrides specs `02` to `06` on scope and thresholds. Specs `02` to `06` override this document on mechanism.

**Requirement language.** MUST is mandatory. SHOULD is mandatory unless the owning workstream records a written exception in its PR.

| Priority | Meaning |
| :--- | :--- |
| P0 | Blocks the `v0.1.0` tag |
| P1 | Ships in v0.1 unless cut by a written decision in `07-SPEC-REVIEW.md` |
| P2 | Started only after all P0 and P1 work in the same crate is green |

**Glossary**

| Term | Definition |
| :--- | :--- |
| Discovery partition | The ~60% of data agents may query |
| Sealed Vault | The ~40% of data that only the Vault Gate may read |
| Inner holdout | A quarter of the Discovery partition, set aside during training to compute `r_vault`. Never part of the Sealed Vault |
| Look | One opening of a Sealed Vault. The k-th look has error budget `α/2^k` (`05`, section 5) |
| Scout | LLM agent that proposes and tests hypotheses on the Discovery partition |
| Skeptic | LLM agent that tries to refute a Scout finding, also on the Discovery partition |
| Vault Gate | Deterministic, zero-LLM code path that evaluates frozen finalists on the Sealed Vault |
| Trajectory | One Scout or Skeptic state machine from start to terminal state |
| Slot | One concurrently decoding sequence on an inference backend. 1,000 trajectories multiplex over far fewer slots |
| M | Number of distinct hypotheses tested against one Vault, over all runs. It sets the Discovery screen and, after the first look, the multiple-testing denominator |
| Receipt | Structured JSON record that ties an output to its inputs, code, seed and data by hash |
| R-MAC | Reference Mac: Apple M3 Pro, 18 GB unified memory |
| R-LINUX | Reference Linux host: x86_64, 8 or more physical cores, one 24 GB NVIDIA GPU |

---

## 1. Vision, Positioning and Persona

### 1.1 Problem

An LLM swarm pointed at a database will always return findings. Two separate failure modes make most of them wrong:

1. **Chance.** A thousand trajectories test thousands of hypotheses. At p < 0.05, about 5% of true nulls look significant.
2. **Bias.** An ingestion outage, a confounder or a leaked feature produces an effect that is statistically real and will replicate on held-out data.

A holdout with false-discovery control addresses the first and does nothing for the second. `localrsi` therefore needs both: a Sealed Vault with Benjamini-Hochberg control for chance, and deterministic falsifiers for bias. Neither is optional and neither substitutes for the other.

### 1.2 Vision

One Rust binary that a data scientist runs on hardware they own. It explores a relational database overnight, returns only findings that survive a sealed holdout and deterministic falsification, compiles those findings into programs that need no model to run, and uses the verified trajectories to improve the local model that produced them.

### 1.3 Champion persona (primary)

**Staff or Lead Applied Data Scientist**

| Attribute | Detail |
| :--- | :--- |
| Data | 30 to 300 relational tables in Postgres, or a Parquet/DuckDB extract. Mostly unlabeled. Foreign keys partly undocumented |
| Constraints | Data cannot leave the machine or VPC. Read-only database role. No GPU cluster budget |
| Hardware | 32 to 128 GB MacBook Pro or Mac Studio, or a workstation with one 24 to 48 GB GPU |
| Current workflow | Manual SQL and notebooks. One analyst tests about 10 hypotheses a week and rarely records the ones that failed |
| Will adopt if | The first run needs no labels and no schema file, and every number can be traced to a query |
| Will abandon if | One confidently wrong finding reaches their stakeholders, or the tool writes to a production database |

**Job to be done:** "Tell me what is true and actionable in this database that I have not looked for, and show me why I should believe it."

### 1.4 Secondary persona

**Local-model hardware builder (the r/LocalLLaMA audience).** Owns one or more Macs or RTX cards. Wants measurable model improvement on their own hardware, honest memory numbers, and reproducible benchmarks. This persona drives `probe`, `train`, `cluster` and `bench`.

### 1.5 Explicitly not the persona

- Business users who want a chat-with-your-data interface.
- Teams that need a hosted, multi-tenant service.
- ML platform teams training foundation models.

### 1.6 Competitive position

"Not documented" means the capability was not found in the public material reviewed. It is not proof of absence.

| Dimension | Model Specializer (Google Research) | OpenEvolve | WrenAI | PandasAI | AIDE | **`localrsi`** |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Core job | Adapt an LLM to a labeled task | Evolve code against a user-written evaluator | Governed text-to-SQL over a semantic layer | Ask questions of dataframes and SQL sources | Solve ML tasks by tree search over code | Find, verify, compile and learn from discoveries |
| Needs labels or an evaluator | Labels | Evaluator | A question per answer | A question per answer | Dataset, goal and metric | Neither for `discover`; labels for `specialize` |
| Search | Single optimization pass | MAP-Elites with islands | None | None | Solution tree | MAP-Elites with islands and a Skeptic pool |
| Holdout discipline | Group-disjoint 80/10/10 splits, metric claims audited against execution receipts | User's responsibility | Not applicable | Not applicable | Validation metric from generated code | 60/40 Sealed Vault enforced below the agent layer |
| Multiple-testing control | Not documented | Not documented | Not applicable | Not applicable | Not documented | Two-stage BH, with M counted across the whole swarm and prior runs on the same Vault |
| Model improvement | SFT, prompt optimization, traditional ML baselines | None | None | None | None | GEPA, RFT/DPO, GRPO, self-play |
| Runs locally | Experiments used Vertex AI and Gemini; local operation not documented | Yes, with any OpenAI-compatible model | Self-hostable | Yes | Yes, with a model provider | Local by default, no egress |
| Availability | Early-access research preview; no software license found | Apache-2.0 | Apache-2.0 core | MIT, except `ee/` | MIT | Apache-2.0 |

**What each does better, and our response**

| System | Real strength | Our response |
| :--- | :--- | :--- |
| Model Specializer | Published results: improvement in 76% of 50 runs over 5 tasks, with the untuned baseline kept otherwise. An Auditor vetoes ungrounded claims | Adopt the keep-baseline rule (FR-066) and receipt-grounded claims (FR-056). Differentiate on local execution, RL tiers and unlabeled discovery |
| OpenEvolve | Mature, general, widely used as a research baseline | Do not compete on general code evolution. Apply the same search to hypotheses, with a sealed judge |
| WrenAI | Curated semantic layer, 20+ connectors | Do not compete on connectors or natural-language Q&A. Infer a working ontology with no manual modeling |
| PandasAI | Lowest-friction single question | Out of scope (section 7) |
| AIDE | Strong on Kaggle-style supervised tasks with a known metric | `specialize` covers only the audited subset; `discover` covers the case with no metric |

**Positioning statement.** For applied data scientists who cannot send data out and cannot afford a wrong finding, `localrsi` is a local discovery engine that only reports what survives a holdout its agents could not read.

### 1.7 Product success criteria for v0.1.0

| # | Criterion | Evidence |
| :--- | :--- | :--- |
| 1 | All five launch benchmarks pass | `B1` to `B5` receipts under `benchmarks/v0.1/` |
| 2 | First `discover` run needs one command and no config file | FR-041 acceptance test |
| 3 | Zero Sealed Vault rows reach any prompt, log or tool result | NFR-012 |
| 4 | Clean install on fresh macOS arm64 and Linux x86_64 | NFR-036 |

---

## 2. CLI and User Journeys

### 2.1 Command map

| Command | Purpose | Needs a model | Needs Python workers |
| :--- | :--- | :--- | :--- |
| `probe` | Detect hardware and backends, recommend a tier | No | No |
| `discover` | Unlabeled discovery swarm behind the Sealed Vault | Yes | No |
| `specialize` | Audited supervised specialization on labeled data | Depends on route | Yes, except audit |
| `train` | Improve the local model from verified trajectories | Yes | Tier 1 and above |
| `compile` | Freeze certified findings into a zero-token program | No | No |
| `watch` | Run compiled programs on a schedule and score predictions | No | No |
| `cluster` | Coordinate several machines | Yes | Yes |
| `tui` | Live view of a run | No | No |
| `serve` | Local HTTP API | Only for completions | No |
| `bench` | Run `B1` to `B5` and evaluate the release gate | Depends on suite | Depends on suite |

These ten commands, their flags below and the exit codes in section 2.2 are the whole command line. `03`, section 5.12, has the same surface in `clap`. A command, flag or code missing from either one is a defect.

### 2.2 Conventions shared by every command

**Global flags**

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--seed <u64>` | `0` | Seeds splits, island assignment, sampling schedule and bootstrap |
| `--json` | off | Machine-readable output on stdout, human text on stderr |
| `--project <dir>` | `./.localrsi` | Runs, receipts, Vault ledger and memo cache |
| `--allow-egress <class>` | `none` | Section 2.11 |
| `--config <file>` | `localrsi.toml` if present | FR-092 |

**Exit codes**

| Code | Meaning |
| :--- | :--- |
| 0 | Completed. Zero certified findings, "baseline kept" and "no promotion" are valid, successful results |
| 1 | Runtime failure |
| 2 | Usage or configuration error |
| 3 | Policy refusal: SQL, Vault, isolation level, egress or license |
| 4 | Data audit blocked the run, or there is too little data |
| 5 | Resource preflight refused the run: memory, host class, RDMA |
| 6 | No usable inference backend |
| 7 | `bench`: at least one gate failed |
| 8 | `bench`: nothing failed, but a result is void or missing |
| 10 | `watch` alert fired |

Code 9 is unused.

**Run directory**

```text
.localrsi/
  project.db               # programs, prediction ledger, adapters, paired nodes
  vault-ledger.db          # hypotheses and looks charged against each Vault. No command deletes it
  memo.db                  # disposable query cache
  adapters/  cluster/      # LoRA files; certificates
  runs/<run_id>/
    state.db               # SQLite WAL, resumable
    lock                   # held while a process writes this run
    partitions/            # discovery/ and vault/, for files and --snapshot
    receipt.json           # hashes, seed, M, verdicts
    report.md              # certified and rejected findings
    transcripts.jsonl      # redacted model input and output, used by replay
    artifacts/             # exported models, model cards, checkpoints
```

`02`, section 6.1, owns this layout.

Sample outputs below illustrate format only. They are not measured results.

### 2.3 Journey: `probe`

**Goal.** Know in one command what this machine can run, before downloading a 17 GB model.

```bash
localrsi probe                 # detect and recommend
localrsi probe --bench         # also measure decode throughput on an installed model
localrsi probe --json
```

1. Read chip, memory, GPU, OS and link hardware.
2. Read the GPU memory ceiling the OS actually grants, not total RAM.
3. Find running or installed inference backends.
4. Apply the section 3 rules and print the highest supported tier, with the constraint that blocks the next one.

```text
Hardware    Apple M3 Pro, 18 GB unified, Thunderbolt 4 class
GPU ceiling 13.3 GiB (from Metal)
Inference   Qwen3-8B 4-bit: 5 slots at 8K context, 19 with 4-bit KV
Training    Tier 1 on Qwen3-8B, Tier 3 on Qwen3-4B
Blocked     24B models: 12.4 GiB of weights against a 10.3 GiB budget
Cluster     Async LAN supported. RDMA unavailable: needs Thunderbolt 5
```

**Done when** the user knows the recommended model, tier, and the reason for the limit.

### 2.4 Journey: `discover`

**Goal.** Start an unlabeled run on a live database in the evening and read certified findings in the morning.

```bash
localrsi discover postgres://analyst@db/sales --snapshot --trajectories 500 --seed 7   # recommended
localrsi discover postgres://analyst@db/sales --trajectories 500 --seed 7              # direct, fenced
localrsi discover ./warehouse/                      # directory of Parquet, CSV or JSONL
localrsi discover ./analytics.duckdb
localrsi discover --resume <run_id>
localrsi discover --replay <run_id>                 # no model calls
```

| Flag | Default | Meaning |
| :--- | :--- | :--- |
| `--trajectories <n>` | `200` | 1 to 1,000 |
| `--model <key>` | From `probe` | Swarm model |
| `--split temporal\|entity\|auto` | `auto` | Vault split policy |
| `--snapshot` | off for Postgres, always on for files | Materialize physically separate partitions. **Recommended for every live Postgres source** |
| `--min-isolation physical\|database-role\|rewriter` | `rewriter` | Exit 3 if the source cannot reach this level |
| `--accept-split` | off | Accept a Discovery share outside 55% to 65% (FR-020) |
| `--accept-writable-role` | off | Accept a role with write privileges (FR-026) |
| `--ca-cert <file>` | none | Private certificate authority. Verification cannot be turned off |
| `--ontology <file>` | inferred | Reviewed ontology |
| `--focus <text>` | none | Optional area of interest |
| `--max-hours <h>` | `8` | Wall-clock budget |
| `--fdr <q>` | `0.05` | Error budget of this Vault over all its uses |
| `--fdr-method bh\|by` | `bh` | `by` allows any dependence between findings |
| `--fwer` | off | Holm correction instead of a false discovery rate |
| `--max-finalists <n>` | `64` | Cap of the Discovery screen (`05`, section 5) |
| `--provider local\|openrouter\|sarvam\|openai\|together\|fireworks\|custom` | `local` | Model preset. Every preset but `local` needs `--allow-egress transcripts` and is refused before any name is resolved (FR-038) |
| `--endpoint <url>` | from `probe` | OpenAI-compatible server of the model |
| `--api-key-env <var>` | the preset's | Environment variable that holds the key. Keys are never flags or files |
| `--max-dollars <usd>` | none | Spend cap of priced routes; required when a route is priced (ARC-40). It holds for the whole run: `--resume` goes on with what is already spent (ARC-41a) |
| `--price-in <usd>`, `--price-out <usd>` | the built-in price table | Price of `--model` per million prompt and completion tokens. Only together. Required for a model that is not on this machine and not in the table: a cloud model that is not listed, `--provider custom`, a `:cloud` model of Ollama, or a `local` server whose `--endpoint` is not on loopback. An unknown price is refused with exit 2, with and without `--max-dollars`, before the source is opened. `0` is accepted only for a model on this machine: not for a cloud provider, a `:cloud` model of Ollama or an `--endpoint` that is not on loopback |
| `--hybrid-frontier <model>` | none | Route hard steps to this frontier model, within `--max-dollars`, at its own price. It must be in the built-in price table |
| `--allow-private-net` | off | Accept a Postgres host on a private network (FR-026) |
| `--template db-discovery\|classical-ml\|pretrain-research\|lora-research\|rl-env` | `db-discovery` | Research template (`09`). `lora-research` and `rl-env` are v0.2 contracts and are refused |
| `--target <column>` | none | Label column of `--template classical-ml` |

**Which run it is.** The source is opened before the run has a name, because the run ID is derived from the configuration, the seed and the data: the dataset fingerprint, the contents of the `--ontology` file, `--snapshot`, and for a server its address and database. No path, user, password or connection string is part of it. The same command on the same data finds the same run and prints its stored receipt. Another source, or new content under the same path, is a new run. `--resume` and `--replay` name the run and never derive the ID again. A stored receipt is printed only while the source is still the data it was made from; otherwise the command exits with 3. `specialize` follows the same rule.

**Trust boundary on live Postgres.** With `--snapshot`, and always for files, agents query a copy that does not contain the Vault: isolation `physical`. Without it, one database holds both sides, and the separation is the query rewriter with its optimization fence and sanitized errors: isolation `rewriter`. Both are supported. A level between them, `database_role`, is reserved for a later version, so in v0.1 `--min-isolation database-role` is met only by `physical`. When a live Postgres run starts without `--snapshot`, the CLI prints this difference and recommends the flag. The level is printed in every report and recorded in every certificate.

**Phases, in fixed order**

| # | Phase | LLM | Vault readable by | Output |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Connect and check role | No | n/a | Four-layer read-only confirmation |
| 2 | Split and seal | No | Split planner, for boundaries only | Split plan and Vault fingerprint |
| 3 | Ontology and profile | No | Nobody | Keys, entities, time columns, measures from Discovery data |
| 4 | Scout swarm | Yes | Nobody | Candidate findings; every test increments M |
| 5 | Skeptic pool and falsifiers | Yes | Nobody | Survivors |
| 6 | Screen and freeze finalists | No | Nobody | At most 64 finalists, chosen on Discovery and hash-committed |
| 7 | Vault Gate | **No** | Vault Gate only | BH-adjusted verdicts for this look at the Vault |
| 8 | Report | Optional prose | Nobody | `report.md`, `receipt.json` |

After phase 6 no agent runs again in that run, so Vault results cannot steer the search.

```text
Vault isolation     physical   (snapshot)
Hypotheses tested    4,218     (M charged to this Vault: 4,218, prior runs: 0)
Candidates              31
Rejected by falsifier    8     ETL outage 3, Simpson 2, leakage 3
Finalists frozen        23     Discovery screen: p <= 0.0152, at most 64
Certified                9     look 1: BH at 0.025, denominator 64
Rejected by Vault       14     with denominator 4,218: 7 certified (information only)
```

**Done when** each certified finding shows effect size, interval, raw and adjusted p-value, both partitions' sample sizes, the SQL, the falsifiers it passed, and the Vault isolation level. Rejected candidates and finalists appear with the reason.

**Failure paths**

| Situation | Behavior |
| :--- | :--- |
| No table can be safely split | Exit 4 and list the tables with the reason |
| Role is a superuser | Exit 3 |
| Backend dies mid-run | Pause, retry with backoff, remain resumable |
| Nothing certified | Exit 0 and report the smallest effect the Vault had 80% power to detect |

### 2.5 Journey: `specialize`

**Goal.** Turn a labeled CSV or Parquet file into the best audited local model for that task, or a clear statement that the baseline is better.

```bash
localrsi specialize tickets.parquet --target category
localrsi specialize visits.csv --target readmitted --group patient_id --time admit_ts
localrsi specialize tickets.parquet --target category --audit-only
localrsi specialize tickets.parquet --target category --route auto|gepa|rft|grpo|tabular
```

Other flags: `--task <type>` overrides the inferred task type, `--model <key>` chooses the base, `--yes` accepts the inferred setup, and `--accept-license` accepts non-commercial weight terms (FR-067).

| Step | What happens | Gate |
| :--- | :--- | :--- |
| 1. Intake | Infer task type, candidate group keys, time column | User confirms, or `--yes` |
| 2. Audit | Duplicates, group overlap, target leakage, post-outcome features, imbalance, sparse classes | Blocking issue exits 4 |
| 3. Split | 60% development, 40% Sealed Vault, group-disjoint or temporal. Development splits into Fit 60%, Calibration 20% and Validation 20% (`05`, SP-04) | Split hash recorded |
| 4. Metric | Selected from task type and imbalance. Accuracy is never the primary metric under imbalance | Recorded before any model runs |
| 5. Baseline | Majority or seasonal naive, plus the untuned model | Required for step 7 |
| 6. Route | Deterministic rules below | Reason printed |
| 7. Certify | One Vault evaluation, paired against the baseline | Baseline kept unless the interval excludes zero |

**Routing rules, evaluated top to bottom**

| Condition | Route |
| :--- | :--- |
| Features are numeric or categorical, target is a column | Tabular: LightGBM always; TabPFN v2 also if at most 10,000 training rows and 500 features |
| Text input, fewer than 200 labeled training examples | GEPA prompt optimization |
| Text input, free-form output with no deterministic verifier | GEPA |
| Text input, 200 or more examples, verifiable output, Tier 1 available | RFT with LoRA |
| RFT is certified, validation gain has plateaued, reward is deterministic, Tier 2 available | GRPO, starting from the RFT adapter |
| Otherwise | GEPA, with a message naming the missing capability |

The 200-example threshold is a v0.1 default stored in config. `B3` reports performance on both sides of it.

**Done when** the user has a model card, the exported artifact, and the verdict `improved` or `baseline kept`.

### 2.6 Journey: `train`

**Goal.** Use the swarm's own verified trajectories to make the local model better at this workload.

```bash
localrsi train --from-runs <run_id>... --tier auto
localrsi train --from-runs <run_id> --tier 2 --model qwen3-8b
localrsi train --from-runs <run_id> --cluster          # Tier 4, Mode A (same as --cluster lan)
localrsi train --from-runs <run_id> --cluster jaccl    # Tier 4, Mode B, refused in v0.1 (FR-083)
localrsi train --resume <train_id>
localrsi train --rollback                              # reactivate the previous adapter (FR-077)
```

`--tier` takes `auto`, `0`, `1`, `2` or `3`. `--from-base` lets Tier 2 start without a certified Tier 1 adapter. `train` takes the backend flags of `discover` (`--provider`, `--endpoint`, `--api-key-env`, `--max-dollars`, `--price-in`, `--price-out`, `--hybrid-frontier`); Tiers 1 to 3 need a local server with `/tokenize` and the model's weights on the machine.

| Tier | Method | Changes weights | Training signal | Entry condition |
| :--- | :--- | :--- | :--- | :--- |
| 0 | GEPA | No | Reflective prompt search on verifier feedback | Any machine that serves the model |
| 1 | RFT, then DPO | LoRA | Verified trajectories; pass/fail pairs for DPO | 200 or more verified trajectories |
| 2 | Online GRPO | LoRA | Composite deterministic reward | Certified Tier 1 adapter, or `--from-base` |
| 3 | Investigator vs Skeptic self-play | Two LoRAs on one base | Investigator rewarded for findings that survive; Skeptic for valid refutations | Certified Tier 2 adapter |
| 4 | Multi-Mac | As Tiers 1 to 3 | As Tiers 1 to 3 | Section 2.8 |
| 5 | Cloud burst | As Tiers 1 to 3 | As Tiers 1 to 3 | Explicit egress consent |

Tiers 0 to 3 are algorithms with rising memory cost. Tiers 4 and 5 are topologies that run Tiers 1 to 3 on more machines.

**Reward isolation.** The composite reward contains a term named `r_vault`. If the Sealed Vault computed it, each gradient step would leak Vault information into the policy and invalidate every later certification. During training `r_vault` MUST come from an inner holdout carved from the Discovery partition, or from synthetic databases with planted truth (FR-074). Training therefore sees three partitions, `Discovery / InnerHoldout / SealedVault`: agents work on Discovery minus the inner holdout (45% of all rows under an entity split), the reward process reads the inner holdout (15%), and the Sealed Vault (40%) stays closed. `discover` keeps the plain 60/40 split.

**Promotion.** An adapter becomes active only if it beats the current one on held-out tasks (FR-077). Otherwise the run ends with "no promotion", exit 0.

**Done when** the user sees the per-tier change against base with intervals, and the promoted adapter hash if there is one.

### 2.7 Journey: `compile` and `watch`

**Goal.** Keep the value of a discovery with no further model use.

```bash
localrsi compile <run_id> --finding F-0007 -o churn.localrsi.yaml
localrsi compile --check churn.localrsi.yaml
localrsi watch churn.localrsi.yaml --cron "0 6 * * *"
localrsi watch churn.localrsi.yaml --once
localrsi watch --ledger churn.localrsi.yaml        # calibration history
```

```yaml
schema_version: 1
finding: F-0007
source_receipt: <hash>
certificate: <hash>
body:
  inputs:
    - table: { schema: null, name: orders }
      columns: [ { name: churned, logical_type: { type: int } } ]
  nodes:
    - { id: groups, kind: sql, query: "SELECT ..." }
    - { id: test, kind: stat, input: groups, shape: grouped_counts, test: { method: two_proportion_z }, direction: less }
    - id: alert
      kind: rule
      input: test
      all:
        - { field: effect, op: lt, value: -0.02 }
        - { field: p_value, op: lt, value: 0.01 }
      action: escalate
```

This is shortened. `02`, section 9.1, has a complete example, and the normative schema is `CompiledProgram` in `03`. Rules are typed comparisons. There is no expression language.

`watch` executes the program, writes each prediction to an append-only ledger **before** the outcome is known, and scores it once the outcome arrives. If realized coverage leaves the tolerance band, the program is marked `degraded` and its alerts say so.

**Done when** the program runs with networking to all inference backends blocked.

### 2.8 Journey: `cluster`

**Goal.** Add a second Mac and get close to twice the rollout throughput.

```bash
localrsi cluster init                         # coordinator, prints a one-time join code
localrsi cluster join <host:port> --code <c>  # on each worker
localrsi cluster status
localrsi train --from-runs <id> --tier 2 --cluster         # Mode A
localrsi cluster jaccl plan                   # check cabling and RDMA, print the hostfile
localrsi cluster jaccl plan --hostfile <file> # the same, from a measured hostfile
localrsi train --from-runs <id> --tier 1 --cluster jaccl   # Mode B, refused in v0.1 (FR-083)
localrsi cluster jaccl launch --model <m>     # Mode C
```

| Mode | Use it for | Needs |
| :--- | :--- | :--- |
| 4A. Async LAN | Rollouts in parallel; the model fits on each machine | 2 or more machines, 1 GbE or better |
| 4B. JACCL over Thunderbolt 5 (planned; refused in v0.1) | Data-parallel LoRA training with `mlx.distributed`. Every machine holds the whole model; LoRA gradients cross the link | Thunderbolt 5 on every node (for example M4 Max or M3 Ultra), macOS 26.2 or later, RDMA enabled by the user, a direct cable between every pair |
| 4C. Sharded inference | A model that fits no single machine, as teacher or swarm model | As 4B, or exo |

A 192 GB Mac Studio is an M2 Ultra with Thunderbolt 4. It has no RDMA over Thunderbolt and always uses Mode 4A.

Rollout workers generate text. SQL tool calls are executed by the coordinator, so workers never hold database credentials or partition files.

`localrsi` never enables RDMA itself. Apple's WWDC26 session describes a Settings switch and the MLX documentation describes `rdma_ctl enable` from macOS Recovery. `jaccl plan` detects the state and prints both.

**Done when** `cluster status` shows each node's throughput, adapter version and lag.

### 2.9 Journey: `tui`, `serve` and `bench`

**`tui`** attaches to a running or finished run: `localrsi tui [run_id]`. Views are swarm, archive (MAP-Elites grid), hypotheses with M, Skeptic verdicts, and resources. Detaching never affects the run.

**`serve`** starts a local API on `127.0.0.1:7878`. `--bind <addr>` changes the address. Every route except `/healthz` needs the bearer token printed at start, on loopback too (FR-094):

| Route | Purpose |
| :--- | :--- |
| `POST /v1/chat/completions` | OpenAI-compatible, routed to the active model and promoted adapter |
| `GET /v1/models` | Available models and adapters |
| `GET /api/runs`, `GET /api/runs/{id}/receipt` | Read-only run data |
| `GET /healthz` | Liveness |

**`bench`** has these subcommands. `06`, section 7, defines what each one does.

| Subcommand | Purpose |
| :--- | :--- |
| `lock` | Fetch, verify and lock datasets and models |
| `b1`, `b2`, `b3`, `b4`, `b5` | Run one suite and write a receipt |
| `all` | Every suite this machine can run, in dependency order |
| `systems` | The model-free part of `b4`, used in CI |
| `verify <receipt>` | Recompute a receipt's metrics from its raw trials |
| `gate --release <tag>` | Go or no-go over all receipts. Runs no benchmark |

| Flag | Applies to | Meaning |
| :--- | :--- | :--- |
| `--profile gate\|nightly\|dev\|smoke` | `b1` to `b5`, `all`, `systems` | Default `dev`. `nightly` is `dev` with the 30-minute soak of NFR-003. Only `gate` receipts count for a release |
| `--resume` | `b1` to `b5`, `all` | Continue an interrupted attempt |
| `--estimate` | `b1` to `b5`, `all` | Print token, time, disk and dollar ceilings, then exit |
| `--dataset <key>`, `--model <key>` | `b2` | One dataset; one model |
| `--model <key>` and the backend flags of `discover` | `b1`, `all` | The swarm model. Without `--endpoint` or a cloud preset, `smoke` and `dev` use a scripted model; `gate` refuses with exit 5 |
| `--track a\|b` | `b3` | One track |
| `--part a\|b`, `--nodes <file>` | `b5` | One part; the machines to use |

Exit code 7 means a gate failed, and 8 means a result is void or missing.

### 2.10 First-run experience

| Step | Command | Outcome |
| :--- | :--- | :--- |
| 1 | `brew install localrsi` | One binary, no Python |
| 2 | `localrsi probe` | Recommended model with the exact backend command to serve it |
| 3 | `localrsi discover ./data --trajectories 20` | A short complete run including the Vault Gate |
| 4 | Read `report.md` | Findings, or a clear "nothing certified" with power analysis |

### 2.11 Egress classes

Default is `none`. Each class includes the ones above it.

| Class | May leave the machine | Needed for |
| :--- | :--- | :--- |
| `none` | Nothing beyond loopback, the user's data source, and paired cluster nodes | Everything in Tiers 0 to 4 |
| `weights` | Download requests only, for models, published adapters and worker packages | Fetching models, installing Python workers |
| `transcripts` | Redacted, PII-masked model input and output, and trained adapters, which can memorize training data | Remote API models, Tier 5 |

Raw data files, Vault rows, connection strings and unredacted transcripts have no class. They cannot be sent under any flag.

---

## 3. Hardware, Model and Tier Capability Matrix

### 3.1 How the numbers were derived

Values are planning estimates from published configs and file sizes, except where marked measured. `probe` replaces the memory ceiling with the machine's real value, and `train` runs a memory preflight before committing (FR-069).

| Symbol | Rule |
| :--- | :--- |
| `G` | GPU memory ceiling. On Macs, Metal's `recommendedMaxWorkingSetSize`; on NVIDIA, free VRAM |
| Inference budget | `0.85 × G − 1.0 GiB` |
| Training budget | `0.80 × G` |
| Per-slot KV | `(K_full × C + K_win × min(C, window)) × q + S_fixed`, for context `C` |
| `q` | 1.0 for fp16. 0.28125 for 4-bit KV (4 bits plus per-group scale and bias is 4.5 bits per element) |
| Slots | `floor((inference budget − weights) / per-slot KV)` |
| Tier 2 need | 1 GB per billion parameters for QLoRA GRPO (Unsloth guidance), × 1.5 on MLX as a safety factor |
| Tier 1 need | 0.82 × Tier 2 need. Qwen3-30B-A3B uses Unsloth's published 17.5 GB, × 1.5 on MLX |
| Tier 3 need | 1.15 × Tier 2 need: shared frozen base, second adapter, alternating updates |

**Ceiling `G` used below**

| Hardware | `G` (GiB) | Basis |
| :--- | :--- | :--- |
| Mac 18 GB | 13.3 | **Measured** on R-MAC, 0.74 of RAM |
| Mac 32 GB | 21.1 | 0.66 of RAM. Sources conflict between 0.66 and 0.75, so the lower is used |
| Mac 64 / 128 / 192 GB | 48 / 96 / 144 | 0.75 of RAM, secondary sources |
| RTX 24 / 32 / 48 GB | 22.6 / 30.1 / 45.1 | 0.94 of the card, planning assumption |

### 3.2 Model catalog

All seven are Apache-2.0. Weights are published 4-bit MLX builds.

| Model | Type | 4-bit weights (GiB) | KV per token, fp16 (KiB) | Fixed per slot (MiB) | KV per slot at 8K, fp16 / 4-bit (GiB) | Trained context |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Qwen3-4B | Dense | 2.1 | 144 | 0 | 1.13 / 0.32 | 40,960 |
| Qwen3-8B | Dense | 4.3 | 144 | 0 | 1.13 / 0.32 | 40,960 |
| Mistral Small 3.1 / 3.2 24B | Dense | 12.4 | 160 | 0 | 1.25 / 0.35 | 131,072 |
| Qwen3-30B-A3B | MoE | 16.0 | 96 | 0 | 0.75 / 0.21 | 40,960 |
| Qwen3.8-27B | Hybrid: 48 linear, 16 full attention layers | 15.0 | 64 | 144 (linear state) | 0.64 / 0.28 | 262,144 |
| Muse Glimmer 1.5 30B | Dense: 39 sliding, 13 full layers | 16.2 | 13 | up to 78 (2,048 window) | 0.18 / 0.05 | 1,048,576 |
| Gemma 4 31B | Dense: 50 sliding, 10 full layers | 17.2 | 80 | up to 800 (1,024 window) | 1.41 / 0.40 | 262,144 |

Three consequences drive the planner:

1. **Muse Glimmer 1.5 is the preferred swarm model where its weights fit.** Its fp16 KV per slot at 8K is about one seventh of Mistral Small's.
2. **Gemma 4 31B is the most expensive per slot.** It suits few, long trajectories, not a wide swarm.
3. **4-bit KV matters most where weights nearly fill memory.** On a 32 GB Mac it takes Muse Glimmer from 4 slots to 15. On 64 GB, fp16 already allows more than 100.

### 3.3 Backend limits on 4-bit KV

`mlx-lm` was checked at source on 2026-12-22.

| Backend | 4-bit KV status | Planner rule |
| :--- | :--- | :--- |
| `mlx-lm` server | Setting `--kv-bits` disables batching. Quantizing a rotating (sliding-window) cache raises `NotImplementedError` | Use fp16 KV. Never plan 4-bit KV for Muse Glimmer or Gemma here |
| `mlx-lm` server, seeded requests | A per-request `seed` also disables batching | Do not send `seed` in swarm mode (FR-036) |
| `llama.cpp` | Quantized cache types available | Preferred route to 4-bit KV on Macs, subject to the capability test in FR-036 |
| `muse-inference` | README shows `q4_1` KV storage for its ROCm path only | Treat 4-bit KV as unavailable on Mac until the test passes |
| vLLM | Not assumed | fp16 KV |

### 3.4 Slots at 8K context (fp16 KV / 4-bit KV)

Memory slots are an upper bound, not a throughput promise. The planner caps active slots at 128 and lowers that further from `probe --bench` measurements. A dash means the weights do not fit the inference budget.

| Hardware | Qwen3-4B | Qwen3-8B | Mistral 24B | Qwen3-30B-A3B | Qwen3.8-27B | Muse Glimmer 1.5 | Gemma 4 31B |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Mac 18 GB | 7 / 25 | 5 / 19 | – | – | – | – | – |
| Mac 32 GB | 13 / 46 | 11 / 40 | 3 / 13 | 1 / 4 | 3 / 7 | 4 / 15 | – |
| Mac 64 GB | 33 / 119 | 31 / 112 | 21 / 78 | 31 / 112 | 38 / 88 | 132 / 472 | 16 / 57 |
| Mac 128 GB | 69 / 248 | 67 / 241 | 54 / 194 | 86 / 306 | 102 / 233 | 362 / 1,288 | 45 / 160 |
| Mac 192 GB | 106 / 377 | 104 / 370 | 87 / 310 | 140 / 499 | 166 / 378 | 592 / 2,104 | 74 / 263 |
| RTX 24 GB | 14 / 50 | 12 / 43 | 4 / 16 | 2 / 10 | 5 / 11 | 11 / 39 | 0 / 2 |
| RTX 32 GB | 19 / 70 | 18 / 64 | 9 / 34 | 11 / 40 | 15 / 34 | 47 / 167 | 5 / 18 |
| RTX 48 GB | 31 / 111 | 29 / 104 | 20 / 71 | 28 / 101 | 34 / 79 | 119 / 423 | 14 / 51 |

Prefix caching of the shared schema prompt raises effective slots. The planner does not count on it.

### 3.5 Master matrix: hardware to tier

Each cell lists the largest supported models. Tier 0 works wherever section 3.4 shows at least one slot.

| Hardware | Default swarm model | Tier 1 (RFT/DPO) | Tier 2 (GRPO) | Tier 3 (self-play) | Tier 4 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Mac 18 GB | Qwen3-8B | Qwen3-8B | Qwen3-4B | Qwen3-4B | 4A |
| Mac 32 GB | Qwen3-8B; Mistral 24B for depth | Qwen3-8B | Qwen3-8B | Qwen3-8B | 4A |
| Mac 64 GB | Muse Glimmer 1.5 | All seven (Gemma 4 is tight) | Mistral 24B, Qwen3.8-27B (tight) | Qwen3-8B | 4A; 4B if Thunderbolt 5 |
| Mac 128 GB | Muse Glimmer 1.5 | All seven | All seven | All seven | 4A; 4B if Thunderbolt 5 |
| Mac 192 GB | Muse Glimmer 1.5 | All seven | All seven | All seven | 4A only |
| RTX 24 GB | Qwen3-8B; Muse Glimmer 1.5 for depth | Qwen3-8B, Qwen3-30B-A3B (tight) | Qwen3-8B | Qwen3-8B | 4A |
| RTX 32 GB | Muse Glimmer 1.5 | All seven (Muse Glimmer and Gemma 4 are tight) | Mistral 24B (tight) | Qwen3-8B | 4A |
| RTX 48 GB | Muse Glimmer 1.5 | All seven | All seven | All seven (Qwen3-30B-A3B and Gemma 4 are tight) | 4A |

- **192 GB Macs are M2 Ultra machines with Thunderbolt 4**, so RDMA is unavailable. Current M5 Ultra machines ship with 96, 256 or 512 GB and Thunderbolt 5; `probe` handles them with the same rules.
- **"Tight"** means the estimate is within 10% of the budget. The preflight decides.
- **RTX 48 GB** means one 48 GB card. Two 24 GB cards count as two 24 GB devices for training in v0.1.
- **Mixed clusters:** the trainer needs the tier's memory. Rollout workers only need the inference budget.

### 3.6 Multi-Mac clusters

| Cluster | Mode | Capability |
| :--- | :--- | :--- |
| 2 to 4 Macs, any Apple Silicon, 1 GbE or better | 4A | One trainer plus rollout workers. Tier set by the trainer, rollout model by the smallest worker |
| 2 to 4 Macs, all Thunderbolt 5, full mesh | 4B | Synchronous data-parallel LoRA training. Each node holds the whole model |
| Same as 4B, or any Macs with exo | 4C | Sharded inference for models that fit no single node |

**Adapter size.** A rank-16 LoRA over the q, k, v and o projections in fp16:

| Model | Adapter size | One transfer at 1 GbE | One transfer at 10 GbE |
| :--- | :--- | :--- | :--- |
| Qwen3-4B | 23.6 MB | 0.20 s | 0.02 s |
| Qwen3-8B | 30.7 MB | 0.26 s | 0.03 s |
| Mistral Small 24B | 39.3 MB | 0.34 s | 0.04 s |
| Muse Glimmer 1.5 | 58.8 MB | 0.50 s | 0.05 s |

To keep broadcast under 2% when sending Qwen3-8B adapters to three peers in sequence over 1 GbE, a round must last at least 39 s. The coordinator sizes rounds accordingly (FR-080).

### 3.7 Tier 5

Tier 5 rents GPUs in the user's own account for Tiers 1 to 3. It requires `--allow-egress transcripts`, a spend cap (`max_spend` in `localrsi.toml`), and a printed manifest of what will be sent. It never runs automatically. It is P2 (FR-078) and has no command or `--tier` value yet; adding one is a contract change (`03`, section 1).

---

## 4. Functional Requirements

Every requirement needs at least one automated test whose name contains its ID, for example `fr_022_union_cannot_read_vault`.

### 4.1 Probe and planner (`localrsi-probe`)

| ID | Requirement | Pri | Acceptance criteria |
| :--- | :--- | :--- | :--- |
| FR-001 | Detect chip, core counts, RAM, GPU model, VRAM, OS version and free disk | P0 | Correct on R-MAC and R-LINUX. Golden-fixture tests cover every section 3.5 row. A missing GPU yields a CPU-only plan, not an error. In a Linux container the RAM is the smallest cgroup memory limit (v1 or v2) from the own group to the root, if that is below the physical RAM |
| FR-002 | Read the GPU memory ceiling from the platform | P0 | On macOS, within 1% of Metal `recommendedMaxWorkingSetSize`, honoring a user-set `iogpu.wired_limit_mb`. On NVIDIA, uses free VRAM. Falls back to the section 3.1 fractions and labels the value `estimated` |
| FR-003 | Compute tier, model and slots with a pure function `plan(profile, catalog)` | P0 | No I/O or clock access. Reproduces every cell of sections 3.4 and 3.5 from fixtures. Names the binding constraint for the next tier |
| FR-004 | Detect `mlx-lm`, `llama.cpp`, `muse-inference`, vLLM and Ollama | P0 | Finds binaries on `PATH` and servers on default loopback ports. Each port check times out at 200 ms, checks run concurrently. No non-loopback traffic |
| FR-005 | Report JACCL eligibility | P1 | Reports Thunderbolt generation, macOS version and RDMA state separately. Thunderbolt 4 gives `ineligible` with the reason. Never changes system settings |
| FR-006 | Measure throughput with `--bench` | P1 | Records prefill and decode tokens/s at 1, 4 and 16 slots, in under 120 s. Later plans cap slots where aggregate throughput gains less than 5% |

### 4.2 Data fabric (`localrsi-data-fabric`)

| ID | Requirement | Pri | Acceptance criteria |
| :--- | :--- | :--- | :--- |
| FR-007 | Read local Parquet, CSV and JSONL through DataFusion | P0 | A directory of 300 files registers as 300 tables. Files open read-only. Malformed rows are counted and reported, never silently dropped |
| FR-008 | Read the same formats from S3-compatible storage | P1 | Works against a local S3 emulator. Credentials come from the standard provider chain and never reach logs or receipts |
| FR-009 | Query Postgres read-only | P0 | Works on Postgres 14 to 18. Results stream as Arrow batches. Pool size defaults to 4. Any write attempt fails at the server |
| FR-010 | Read DuckDB files | P1 | Uses the user's `duckdb` CLI in read-only mode to export a Parquet snapshot. If the CLI is absent, exit 2 with the install command. `libduckdb` is not linked, to protect NFR-035 |
| FR-011 | Profile each column: type, null rate, distinct count, quantiles, top values | P0 | Agent-visible profiles use Discovery data only. A sentinel value present only in the Vault never appears in a profile |
| FR-012 | Infer primary keys, foreign keys, entities, event times and measures | P0 | Foreign-key F1 at least 0.90 on Formula 1 and Olist with declared constraints removed. Each inference has a confidence and evidence. 300 tables complete in under 5 minutes on R-MAC, excluding source query time |
| FR-013 | Accept a reviewed ontology file | P0 | Inferred ontology is written as YAML. Supplied values override inference. An unknown table or column is exit 2 naming the line |
| FR-014 | Pack schema context within a token budget | P0 | With 300 tables, a Scout prompt uses at most 6,000 tokens of schema and contains every table needed for its assigned island. Output is deterministic for a given seed |
| FR-015 | Fingerprint the dataset | P0 | `blake3` over schema, row counts and content for files, or over schema, row counts and split boundaries for live databases. Live sources are re-fingerprinted at the end and drift is recorded |
| FR-016 | Exchange data with Python workers over Arrow IPC | P1 | Round trip preserves types, nulls and dictionary encoding. Workers receive only the partition their role allows |

### 4.3 SQL safety and Sealed Vault (`localrsi-sql-vault`)

| ID | Requirement | Pri | Acceptance criteria |
| :--- | :--- | :--- | :--- |
| FR-017 | Accept exactly one read-only statement, parsed by `sqlparser-rs` | P0 | Allows `SELECT`, `WITH ... SELECT`, `VALUES` and set operations. Rejects parse failures and multiple statements. No regular expression is applied to SQL |
| FR-018 | Reject dangerous constructs anywhere in the tree | P0 | Rejects DDL, DML, data-modifying CTEs, `SELECT INTO`, row locks, `COPY`, `SET`, `CALL`, `DO`, `EXECUTE`, `TABLESAMPLE` and system catalogs. Functions use an **allowlist**, so an unknown function is rejected |
| FR-019 | Withhold PII columns | P0 | Expands `SELECT *` to permitted columns. Rejects whole-row expressions on tables with withheld columns. Rejects withheld columns in any clause, including `WHERE`, `ORDER BY` and join conditions |
| FR-020 | Create a deterministic 60/40 split before any LLM call | P0 | Temporal: `event_ts < cutoff` is Discovery, minus an embargo when labels look forward (`04`, section 3.3); the upper bound is pinned at run start so new rows cannot enter. Entity: `hash(entity_id, seed) % 100 < 60` is Discovery. Training divides Discovery again into Fit and an inner holdout; the Sealed Vault does not change. Actual shares are recorded. A share outside 55% to 65% is exit 4 unless `--accept-split` is given |
| FR-021 | Classify every table for splitting and fail closed | P0 | Each table is `temporal`, `entity`, `inherits` (through a foreign key) or `static`. Under a temporal split, a table with mutable snapshot columns, such as a customer's current status, is not `static`, because it reveals the future. An unclassifiable table is hidden from agents until the user classifies it |
| FR-022 | Wrap every base table reference in the Discovery predicate | P0 | Holds for CTEs, subqueries, self-joins, windows, unions, aliases and quoted identifiers. On Postgres the wrapper MUST include an `OFFSET 0` optimization fence so user predicates cannot run on Vault rows first. Database error text MUST be replaced by an error class, because a cast error can quote a Vault value. The isolation level (`physical`, `database_role` or `rewriter`) is in every report and certificate, and the CLI recommends `--snapshot` for live Postgres |
| FR-023 | Give agents a handle that cannot reach the Vault | P0 | Agents hold a `DiscoveryHandle` that accepts SQL text and returns rows. No API converts it into a connection, pool or `SessionContext`. Compile-fail tests prove it. For files and `--snapshot`, partitions are separate directories and the Discovery context registers only its own |
| FR-024 | Bound each query | P0 | `LIMIT` is injected or lowered to `max_rows` (default 10,000). Timeout defaults to 30 s and cancels server-side. Result size is capped at 16 MiB |
| FR-025 | Memoize results | P0 | Key is `blake3(canonical AST, dataset fingerprint, partition, policy version)`. Whitespace, case and alias differences hit the cache. LRU by exact bytes, default 512 MiB. Vault results are never cached |
| FR-026 | Verify the session is read-only at connect time | P0 | Implemented in `localrsi-data-fabric`, which owns the connection. Refuses superusers. Sets the session read-only and confirms the server reports it. A role with write privileges requires `--accept-writable-role`, which is recorded in the receipt |

### 4.4 Redaction and sandbox (`localrsi-redact`, `localrsi-sandbox`)

| ID | Requirement | Pri | Owner | Acceptance criteria |
| :--- | :--- | :--- | :--- | :--- |
| FR-027 | Redact all secret classes in `security-and-vault.md` section 3 | P0 | redact | Every listed class has positive and negative fixtures. Output names the class and never includes part of the secret |
| FR-028 | Redact streams | P0 | redact | Any chunking of an input, including one byte at a time, gives output identical to a single pass |
| FR-029 | Redact nested JSON iteratively | P0 | redact | 100,000 levels of nesting do not overflow the stack. Output is valid JSON |
| FR-030 | Apply redaction at every boundary | P0 | redact | Transcripts, logs, receipts, TUI, HTTP responses and model requests accept only a `Redacted<T>` type. Passing a raw string does not compile |
| FR-031 | Run generated transforms with hard limits | P0 | sandbox | No filesystem, network, environment, clock or subprocess access. Defaults: 2 s CPU, 5 s wall time, 128 MiB, 16 MiB output. Exceeding a limit returns a typed error to the agent |
| FR-032 | Contain sandbox crashes | P0 | sandbox | All `monty` code, from agents and from compiled programs, runs in a supervised worker process: the `localrsi` binary re-executed with a hidden subcommand. It is never run in the host process. A dead worker is replaced, and code that kills two workers is blocked for the run, also if the run was resumed in between. A corpus of crashing and resource-exhausting programs never terminates the host. The `monty` version is pinned exactly |

### 4.5 Inference router (`localrsi-inference`)

| ID | Requirement | Pri | Acceptance criteria |
| :--- | :--- | :--- | :--- |
| FR-033 | Provide one interface over OpenAI-compatible backends | P0 | One conformance suite passes on `mlx-lm`, `llama.cpp`, `muse-inference`, vLLM and Ollama. Streaming and tool calls supported |
| FR-034 | Parse agent actions into typed values | P0 | Uses native constrained decoding when present. Otherwise parses with at most 2 repair attempts. Malformed output never panics and is recorded as `invalid_action` |
| FR-035 | Admit requests within the memory plan | P0 | Active slots never exceed the FR-003 result. Excess requests queue in seeded order. An out-of-memory response halves the slot count and retries |
| FR-036 | Test backend capabilities before relying on them | P0 | At startup, checks batching, 4-bit KV, prefix cache and adapter support with real requests. A failed 4-bit KV test falls back to fp16 and replans slots. No `seed` is sent to a backend where it disables batching |
| FR-037 | Switch LoRA adapters without restarting the run | P1 | New requests use the new adapter and in-flight requests finish on the old one. Each transcript records its adapter hash |
| FR-038 | Enforce egress classes | P0 | A non-loopback endpoint is refused with exit 3 unless the class permits it. The check is on the resolved address, so a hostname pointing elsewhere is caught |
| FR-039 | Provide deterministic test backends | P0 | A scripted fake backend and a replay backend that serves recorded transcripts. All CI tests use these |

### 4.6 Swarm engine (`localrsi-swarm`)

| ID | Requirement | Pri | Acceptance criteria |
| :--- | :--- | :--- | :--- |
| FR-040 | Schedule 1 to 1,000 trajectories durably | P0 | Each transition commits to SQLite before its effect is visible. `--resume` continues after `kill -9`. SQLite work runs on blocking threads |
| FR-041 | Run the section 2.4 phases in fixed order | P0 | A single command with only a data source completes all phases with the fake backend. Skeptics are pipelined: they may refute a candidate while Scouts still run, and `Challenge` finishes what is left (`08`, section 6.1). No Scout and no Skeptic touches the Vault. Phase order is enforced by types, so the Vault Gate cannot run before the freeze |
| FR-042 | Partition the search into islands | P0 | Default 8 islands over different tables, entities and measures. Migration is seeded. With 300 tables, every table is assigned to at least one island |
| FR-043 | Maintain a MAP-Elites archive | P0 | Cells are keyed by entity, measure family, method and effect-size band. A cell keeps its best candidate by Discovery score. The archive has a fixed maximum size |
| FR-044 | Register every hypothesis before testing it | P0 | M is the count of distinct canonical hypotheses, including those that failed or were abandoned after testing. Duplicates do not raise M. No API returns a p-value without a registration |
| FR-045 | Bound each trajectory | P0 | Defaults: 24 steps, 40 tool calls, 32K context. Exhaustion ends as `budget_exhausted` and still counts its hypotheses |
| FR-046 | Challenge candidates with independent Skeptics | P0 | Each candidate gets at least 2 Skeptics that see the claim and SQL but not the Scout's reasoning. A refutation counts only if a deterministic check confirms it |
| FR-047 | Freeze finalists, then gate them on the Vault | P0 | At most 64 finalists pass a screen that uses Discovery results only (`05`, MT-12). The screen, finalist list, tests and directions are hashed before the Vault opens. The gate path contains no inference client, enforced by crate dependencies. Each finalist is evaluated once. No agent runs after the gate |
| FR-048 | Charge repeated runs against the same Vault | P0 | `vault-ledger.db` accumulates M and the number of looks across runs on the same or an overlapping Vault. A second run with M₂ uses the denominator M₁ + M₂, and look k uses the level `α/2^k`. A run with no finalists adds its M, leaves the Vault closed and uses no look. Reports say when the ledger was new or missing. Vault results are never placed in later prompts |
| FR-049 | Write the report and receipt | P0 | Contents match the "Done when" text in section 2.4. If generated prose fails grounding, a template replaces it. The receipt validates against its schema |
| FR-050 | Operate unattended | P1 | Stops at time, token or trajectory budget and still completes phases 5 to 8. Keeps macOS awake with `caffeinate`. Pauses when free disk falls below 2 GB |

### 4.7 Verifier (`localrsi-verifier`)

| ID | Requirement | Pri | Acceptance criteria |
| :--- | :--- | :--- | :--- |
| FR-051 | Provide the statistical test library | P0 | Welch t, two-proportion z, chi-square, Fisher exact, Mann-Whitney U, Spearman, and permutation tests. Matches SciPy reference values to 1e-9 relative error, or 1e-6 for p below 1e-100. Fisher exact and the Mann-Whitney tail are our own log-space code; `statrs::stats_tests` is banned (`05`, ST-22). Small cells use exact tests: Fisher when an expected 2×2 count is below 5, exact Mann-Whitney without ties when the smaller group has at most 25 values. Every test returns effect size and interval |
| FR-052 | Control false discoveries in two stages, calibrated to M | P0 | Discovery screen, then Benjamini-Hochberg on Vault p-values (`05`, section 5). The first look at a Vault divides by `min(M, 64)`, later looks by the full cumulative M. Falsifier, sign and effect failures set p = 1 before the correction. The report also shows the count under denominator M. Matches a reference implementation on 1,000 random cases. `--fdr-method by` and `--fwer` select Benjamini-Yekutieli and Holm |
| FR-053 | Detect ETL and ingestion artifacts | P0 | Checks row-count cliffs, null spikes and duplicate-key surges in the finding's window. Catches every ETL trap in the `B1` development set |
| FR-054 | Detect Simpson's paradox | P0 | Tests up to 20 candidate strata, ranked by association with both variables. A sign reversal in the weighted majority of strata rejects the finding |
| FR-055 | Detect leakage and weak baselines | P0 | Rejects features timestamped after the target, and models that fail to beat the majority or seasonal-naive baseline out of sample |
| FR-056 | Ground every number in a report | P0 | Integers, decimals, percentages, scientific notation, scaled currency and ratios each reconcile to a receipt value at the printed precision. One ungrounded number blocks the text |
| FR-057 | Attribute metric changes to mix and rate | P1 | Components sum to the total change within 1e-9 relative error. Handles segments that appear or vanish |
| FR-058 | Solve small MILPs exactly | P1 | Rows are scaled by powers of two. Solutions are checked in exact integer arithmetic after rounding. An infeasible rounded solution is repaired with cuts or reported, never returned as valid. Uses the safe `highs` crate; if FFI of our own is ever needed, it stays in `ffi.rs` |
| FR-059 | Produce conformal intervals | P0 | Calibrated only on data unused for fitting. Refuses with fewer than 100 calibration points. The API requires a calibration set of a distinct type |
| FR-060 | Compute the composite reward | P0 | Uses only `r_sql`, `r_tool`, `r_grounding`, `r_skeptic` and `r_vault`. Same transcript, same reward, bit for bit. Each component is logged. A non-finite component is an error |

### 4.8 Specialize (`localrsi-specialize`)

| ID | Requirement | Pri | Acceptance criteria |
| :--- | :--- | :--- | :--- |
| FR-061 | Infer the task from the file and target | P0 | Classifies as binary, multiclass, regression, forecasting, extraction or generation. Correct on a 20-file fixture set. The user can override |
| FR-062 | Audit for leakage before any model runs | P0 | Detects exact and near-duplicate rows, group overlap, features timestamped after the outcome, ID-like features, and any single feature with AUC of 0.98 or more. Each planted defect is caught. `--audit-only` works without Python |
| FR-063 | Split without entity or time overlap | P0 | Zero groups shared across train, validation and Vault. A repeated entity with no `--group` triggers a prompt, or exit 4 with `--yes`. With `--group` and `--time` the Vault is later than development and shares no group with it (`04`, section 3.4). Stratifies when every class has at least 10 rows per split |
| FR-064 | Choose a metric suited to imbalance | P0 | If the minority class is under 20%, the primary metric is PR-AUC or macro-F1. The metric is fixed in the receipt before training |
| FR-065 | Route by the section 2.5 table | P0 | A pure function with a test for each row. The chosen rule is printed. `--route` overrides and is recorded |
| FR-066 | Keep the baseline unless the improvement is certain | P0 | Ships the new model only if the 95% paired bootstrap interval on the Vault excludes zero. Later looks at the same Vault use a wider interval (`05`, SP-12). Otherwise returns the baseline and says so. The Vault is evaluated once per run |
| FR-067 | Train tabular models | P0 | LightGBM always runs. TabPFN defaults to the v2 weights, whose attribution clause is met in the model card. Weights for 2.5 and later carry non-commercial terms and require `--accept-license`, which is recorded |
| FR-068 | Export the artifact and a model card | P0 | The card covers data hash, split, audit, metric, baseline, result with interval, limitations and base-model license. LoRA exports load in the backend that will serve them |

### 4.9 Training (`localrsi-specialize`, with `workers/`)

| ID | Requirement | Pri | Acceptance criteria |
| :--- | :--- | :--- | :--- |
| FR-069 | Preflight memory before training | P0 | Runs one full step at the largest batch and sequence length. Refuses with exit 5 if peak memory exceeds 80% of the ceiling, and suggests a fitting configuration |
| FR-070 | Tier 0: GEPA | P0 | Runs with no Python. Keeps a Pareto set of prompts scored on validation tasks. Stops on budget or plateau. Output is a versioned prompt file |
| FR-071 | Tier 1: RFT, then optional DPO | P0 | Trains only on trajectories that passed all verifiers. DPO pairs share a prompt. The DPO reference is the same base with the RFT adapter frozen (`05`, section 10.3). Its log-probabilities are computed once and cached, so no second model is loaded |
| FR-072 | Tier 2: online GRPO | P0 | Rewards come only from FR-060. Runs on MLX and CUDA workers. The MLX worker has its own GRPO and Dr. GRPO loss and never delegates it to `mlx-tune` (`05`, TR-32). Stops if KL, reward variance or the invalid-action rate passes limits set in spec `05` |
| FR-073 | Tier 3: Investigator vs Skeptic self-play | P0 | Two adapters share one frozen base with alternating updates. Skeptic reward needs a verifier-confirmed refutation, so blanket rejection earns nothing. Synthetic databases with known truth make up at least 20% of tasks |
| FR-074 | Keep the Sealed Vault out of training | P0 | `r_vault` in training uses `Partition::InnerHoldout` or synthetic data. The reward crate path cannot name the `SealedVault` type. A full training run records zero Vault reads |
| FR-075 | Protect the host during training | P0 | Splits work so that Metal command buffers stay under 2 s. Pauses on critical memory pressure or thermal state. A worker crash is caught, and training resumes from the last checkpoint with a smaller batch |
| FR-076 | Checkpoint and resume | P0 | Saves adapter, optimizer, RNG and data position at least every 10 minutes. Writes are atomic. Resume after `kill -9` loses at most one interval |
| FR-077 | Promote adapters only on evidence | P0 | Compares with the active adapter on held-out tasks from databases absent from training. Requires a 95% paired interval above zero. Rollback is one command |
| FR-078 | Tier 5: cloud burst | P2 | Requires egress consent and a spend cap. Prints the send manifest. Tears down instances on completion, failure or cap. SQL runs locally |

### 4.10 Cluster (`localrsi-cluster`)

| ID | Requirement | Pri | Acceptance criteria |
| :--- | :--- | :--- | :--- |
| FR-079 | Pair nodes securely | P0 | A single-use join code expires after 10 minutes. All later traffic uses mutual TLS with keys created at pairing. Unpaired peers are refused |
| FR-080 | Broadcast adapters | P0 | Transfers are `blake3`-verified and applied atomically. Rounds are sized to meet NFR-033 on the measured link |
| FR-081 | Bound staleness | P0 | Every rollout carries its adapter version. Rollouts older than the limit (default 2 versions) are dropped and counted |
| FR-082 | Tolerate node loss and return | P0 | A lost worker's tasks are reassigned within 30 s. A returning node syncs the current adapter first. Coordinator loss is recoverable from its checkpoint |
| FR-083 | Launch JACCL jobs | P1 | `cluster jaccl plan` validates Thunderbolt 5, macOS version, RDMA state and full mesh, and names each missing cable. `train --cluster jaccl` (Mode B, data-parallel LoRA) and `cluster jaccl launch` (Mode C, sharded inference) run the same checks and write `<project>/cluster/jaccl-hosts.json`. All refuse with exit 5 if any check fails. Mode C then calls `mlx.launch --backend jaccl`. Mode B is not in v0.1, because its trainer cannot add gradients across Macs: the command names the hostfile and refuses with exit 3. It never trains on one Mac instead. Known gap: no command measures the MLX version of each Mac, and an unknown version fails the check, so in v0.1 all three end with exit 5 |
| FR-084 | Keep data on the coordinator | P0 | Workers receive prompts and adapters only. A capture of worker traffic contains no connection string, partition file or Vault value |

### 4.11 Compile and watch (`localrsi-swarm`)

| ID | Requirement | Pri | Acceptance criteria |
| :--- | :--- | :--- | :--- |
| FR-085 | Compile a certified finding to `.localrsi.yaml` | P0 | Output is byte-identical for the same receipt. Running it on the original data reproduces the certified statistics to 1e-9. Uncertified findings are refused |
| FR-086 | Execute with zero tokens | P0 | The execution path does not link the inference client. Runs with networking disabled on file sources. SQL passes through FR-017 to FR-019 again at run time |
| FR-087 | Detect schema and data drift | P0 | A missing column or changed type stops the run and names it. Population drift beyond a configured threshold marks the result `degraded` |
| FR-088 | Watch on a schedule | P1 | Supports cron expressions with a time zone. A missed run executes once on wake. Overlapping runs are skipped and logged |
| FR-089 | Score its own predictions | P1 | Each prediction is written before its outcome exists, in a hash-chained ledger. Edits are detectable. Reports realized coverage over a rolling window |
| FR-090 | Notify through a local command | P2 | Runs a user-supplied command with JSON on stdin. The payload is redacted. No built-in network integrations |

### 4.12 Surfaces (`localrsi-cli`, `localrsi-tui`)

| ID | Requirement | Pri | Owner | Acceptance criteria |
| :--- | :--- | :--- | :--- | :--- |
| FR-091 | Follow the section 2.2 conventions | P0 | cli | Every command supports `--json` and `--seed`. Each exit code has a test. Errors state the cause and the next action |
| FR-092 | Load layered configuration | P0 | cli | Precedence is flag, environment, project file, user file, default. Unknown keys are errors. Credentials in a config file are refused in favor of environment variables |
| FR-093 | Show the live swarm | P0 | tui | Renders the section 2.9 views at 80×24 and larger. Detach and reattach do not affect the run. Works over SSH |
| FR-094 | Serve the section 2.9 API | P1 | cli | Binds loopback by default. Every bind, loopback included, requires a random bearer token and checks `Host` (`04`, LOG-06). Run endpoints are read-only |
| FR-095 | Run launch benchmarks | P0 | cli | One command per suite. Writes a receipt with hardware, versions, hashes and pass or fail per bar |
| FR-096 | Replay a run | P0 | cli | `--replay` uses recorded transcripts and produces identical findings, M and verdicts. A mismatch names the first diverging step |

---

## 5. Non-Functional Requirements

Thresholds are gated on R-MAC and R-LINUX. CI runs the model-free subset on every merge and fails on a regression of more than 10%.

### 5.1 Memory

| ID | Requirement | Pri | Target | Verification |
| :--- | :--- | :--- | :--- | :--- |
| NFR-001 | Process RSS with 1,000 live state machines | P0 | < 50 MB total | `B4`, fake backend, memo cache empty, no data source open. First measured at the Phase 3B gate |
| NFR-002 | Marginal memory per agent | P0 | < 50 KB. NFR-001 is the tighter limit at 1,000 agents because it includes the binary's baseline | RSS slope between 100 and 1,000 agents |
| NFR-003 | No unbounded growth | P0 | RSS slope below 1 MB per hour after warm-up | 8-hour soak before release, 30-minute soak nightly |
| NFR-004 | Respect the memory plan | P0 | Inference within 85% and training within 80% of the ceiling. No swap growth attributable to `localrsi` | Sampled every second during `B2` and `B3` |

### 5.2 Latency and throughput

| ID | Requirement | Pri | Target | Verification |
| :--- | :--- | :--- | :--- | :--- |
| NFR-005 | Cold start | P0 | p95 < 30 ms for `--version` and `discover --help` | 100 runs, excluding the first launch after install. First measured at the Phase 3B gate |
| NFR-006 | Parse, validate and rewrite one query | P0 | Typical analytical queries up to 512 B: p95 < 100 µs. Stress queries of 513 B to 2 KB: p95 < 400 µs | Criterion, two corpora reported separately. The round-trip check of the rendered SQL is timed as its own row (`06`, SYS-3) |
| NFR-007 | Redaction throughput | P0 | > 1.5 GB/s single-threaded on the ordinary/mixed corpus. The adversarial dense-keyword corpus is always published, with a floor of 0.3 GB/s and time linear in input size | Criterion, 1 GB transcript corpus plus the dense corpus. Linearity: doubling the input costs ≤ 2.2×, log-log slope ≤ 1.05 (`06`, section 5.3) |
| NFR-008 | Database query reduction from memoization | P0 | ≥ 10× | `B4`, 1,000-trajectory recorded workload |
| NFR-009 | `probe` without `--bench` | P1 | < 1.5 s | 20 runs |
| NFR-010 | TUI rendering | P1 | 60 fps at 1,000 agents, < 5% of one core | Frame-time histogram |
| NFR-011 | Scheduler overhead per step | P1 | p99 < 5 ms, excluding model and query time | `B4` trace |

### 5.3 Security and privacy

| ID | Requirement | Pri | Target | Verification |
| :--- | :--- | :--- | :--- | :--- |
| NFR-012 | Zero Vault leakage | P0 | 0 Vault sentinel values in any result, prompt, transcript, error, log or profile | 100,000 generated queries per release, plus a full run on data with sentinels planted in the Vault |
| NFR-013 | Four independent read-only layers | P0 | Each layer blocks a write when the other three are disabled: (1) AST allowlist, (2) rewriter that only emits `SELECT`, (3) read-only session or read-only file open, (4) role or OS permissions | One test per layer |
| NFR-014 | PII masking | P0 | 0 withheld values reach a prompt or output | Property tests over FR-019 |
| NFR-015 | No egress by default | P0 | 0 packets beyond loopback, the data source and paired nodes. No telemetry of any kind | Packet capture during a full run |
| NFR-016 | Secret redaction | P0 | 100% recall on the fixture corpus. Doubling adversarial input raises time by no more than 2.2× | Corpus and scaling tests |
| NFR-017 | Memory safety and supply chain | P0 | `forbid(unsafe_code)` in every crate without FFI. No known vulnerable or license-incompatible dependency | `cargo deny` and `cargo audit` in CI |
| NFR-018 | Local file protection | P0 | The project directory, `runs/`, each run and every other directory below it are `0700`, files `0600`, also after a project that was open to others is used again. A directory above the project, and a project that is or holds the working or home directory, keeps its mode | Permission test |

### 5.4 Statistical rigor

| ID | Requirement | Pri | Target | Verification |
| :--- | :--- | :--- | :--- | :--- |
| NFR-019 | False discovery rate on TrapBench-50 | P0 | < 5%, pooled over at least 5 seeds, reported with a 95% upper bound. One false finding in 20 is already 5.0%, so a single seed cannot settle this. `05`, section 5.4 shows that this and NFR-020 can both hold | `B1` |
| NFR-020 | Trap catch and usefulness | P0 | Pooled over the same seeds: ≥ 90% of traps caught (113 of 125 at 5 seeds), **and** ≥ 60% of genuine signals certified (75 of 125), so a system that certifies nothing fails | `B1` |
| NFR-021 | Numeric grounding | P0 | ≥ 99% of cited numbers before the block in FR-056, 100% after it | `B1` |
| NFR-022 | P-value precision | P0 | Values down to 1e-300 survive compute, storage, JSON and display. Smaller values print as `< 1e-300`, never `0` | Round-trip property tests |
| NFR-023 | Conformal calibration | P0 | Mean coverage of nominal 80% intervals between 78% and 84% on exchangeable data, 20 seeds, at least 500 calibration points | Simulation suite |
| NFR-024 | Finite numbers only | P0 | No `NaN` or infinity in any JSON output | Fuzzing with boundary values |

Conformal guarantees assume exchangeability, which time series often violate. For forecasts the ledger's realized coverage (FR-089) is the authority.

### 5.5 Reliability and durability

| ID | Requirement | Pri | Target | Verification |
| :--- | :--- | :--- | :--- | :--- |
| NFR-025 | Survive process death | P0 | 0 committed steps lost over 200 random `kill -9` points | Fault injection |
| NFR-026 | Exact hypothesis accounting | P0 | M after crash and resume equals M of an uninterrupted replay | Same harness |
| NFR-027 | Tolerate backend failure | P0 | A 10-minute outage causes no lost trajectory | Fault injection |
| NFR-028 | No panics in production paths | P0 | 0 uses of `unwrap`, `expect`, `panic!`, `todo!` or `unimplemented!` outside tests | Clippy denial |

### 5.6 Determinism and reproducibility

| ID | Requirement | Pri | Target | Verification |
| :--- | :--- | :--- | :--- | :--- |
| NFR-029 | Deterministic replay | P0 | Bit-identical findings, M and verdicts from the same seed, data and transcripts | Replay each `B1` run |
| NFR-030 | Complete receipts | P0 | Every run, benchmark and training step records seed, dataset hash, code version, model and adapter hash, backend version and hardware | Schema validation |
| NFR-031 | Hermetic tests | P0 | `cargo test --workspace` passes offline, in any order, 10 times in a row | CI job without network |

**Scope of the claim.** Batched GPU inference is not bit-reproducible, so two live runs with the same seed can differ. The guarantee covers everything except sampled model text, and replay covers that by recording it.

### 5.7 Scaling and model improvement

| ID | Requirement | Pri | Target | Verification |
| :--- | :--- | :--- | :--- | :--- |
| NFR-032 | Multi-Mac rollout throughput | P0 | ≥ 1.85× on 2 Macs, ≥ 3.4× on 4 identical Macs | `B5` |
| NFR-033 | Adapter broadcast overhead | P0 | < 2% of round time | `B5` |
| NFR-034 | Measurable self-improvement | P0 | Best tier beats base with a 95% paired interval above zero on databases absent from training. Every tier's result is published, including losses | `B3` |

### 5.8 Distribution, portability and maintainability

| ID | Requirement | Pri | Target | Verification |
| :--- | :--- | :--- | :--- | :--- |
| NFR-035 | One small binary | P0 | Target 35 MB stripped with default features, CI fails above 40 MB. `mistral.rs` is an opt-in feature outside this budget | Release build check. First measured at the Phase 3B gate |
| NFR-036 | Simple install | P0 | `brew install`, `cargo binstall` and `cargo install` each work on a fresh machine. The first two need nothing else. `cargo install` compiles HiGHS, so it needs CMake, a C++ compiler and libclang, and the README says so | Release job in clean VMs |
| NFR-037 | Platforms | P0 | macOS 15 or later on arm64; Linux x86_64 with glibc 2.34 or later. Tier 4B needs macOS 26.2 | CI matrix |
| NFR-038 | Core works without Python | P0 | `probe`, `discover`, Tier 0, `compile`, `watch`, `tui` and `serve` run with no Python. Workers are installed by `uv` on first use, after confirmation | Test image without Python |
| NFR-039 | License hygiene | P0 | No default model, weight or dependency has non-commercial terms | License manifest check |
| NFR-040 | Versioned formats and clean builds | P0 | Every persisted type has `schema_version`. v0.1.x reads all v0.1 files. `fmt`, `clippy -D warnings` and tests are green on every commit | CI |

---

## 6. Traceability

| Requirements | Crate | Phase | Benchmarks |
| :--- | :--- | :--- | :--- |
| FR-001 to FR-006 | `localrsi-probe` | 4A | `B2`, `B3` |
| FR-007 to FR-016, FR-026 | `localrsi-data-fabric` | 4A | `B1`, `B2` |
| FR-017 to FR-025 | `localrsi-sql-vault` | 4A | `B1`, `B4` |
| FR-027 to FR-030 | `localrsi-redact` | 4A | `B4` |
| FR-031, FR-032 | `localrsi-sandbox` | 4A | `B1` |
| FR-033 to FR-039 | `localrsi-inference` | 4A | `B2` |
| FR-040 to FR-050, FR-085 to FR-090 | `localrsi-swarm` | 4B | `B1`, `B2`, `B4` |
| FR-051 to FR-060 | `localrsi-verifier` | 4A | `B1`, `B3` |
| FR-061 to FR-078 | `localrsi-specialize`, `workers/` | 4B | `B3` |
| FR-079 to FR-084 | `localrsi-cluster` | 4B | `B5` |
| FR-091, FR-092, FR-094 to FR-096 | `localrsi-cli` | 4B | All |
| FR-093 | `localrsi-tui` | 4B | `B4` |

| Benchmark | Gating requirements |
| :--- | :--- |
| `B1` | NFR-012, NFR-019, NFR-020, NFR-021, NFR-029 |
| `B2` | FR-042, FR-043, NFR-004, NFR-012 |
| `B3` | FR-062 to FR-064, FR-066, FR-067, FR-070 to FR-074, FR-077, NFR-015, NFR-034 |
| `B4` | FR-031, FR-032, NFR-001 to NFR-003, NFR-005 to NFR-008, NFR-011, NFR-016 |
| `B5` | FR-080 to FR-083, NFR-032, NFR-033 |

NFRs not listed here are checked by tests or CI jobs, as the Verification column in section 5 says. `06`, section 9, maps each gate.

---

## 7. Out of Scope for v0.1

| Not in v0.1 | Reason | Use instead |
| :--- | :--- | :--- |
| Chat-with-your-data Q&A | Different product, well served | WrenAI, PandasAI |
| Any database write, including result tables | Breaks the trust model | Files from `compile` |
| MySQL, Snowflake, BigQuery, Redshift, SQL Server | Each needs its own dialect, vault rewrite and adversarial suite | Export to Parquet |
| Causal claims | Observational data and a holdout do not establish causation. Reports say "associated with" | A designed experiment |
| Hosted, multi-user or multi-tenant service | Needs authentication and isolation work | One user per machine |
| Web UI | The TUI and JSON output cover v0.1 | `tui`, `serve` |
| Windows, Intel Macs, AMD training | Test matrix cost | WSL2 is untested |
| Pretraining, full-parameter fine-tuning, models above 32B for training | Outside the hardware envelope | – |
| Image, audio or video data | Verifiers are tabular and textual | – |
| Neural reward models or LLM judges as reward | Violates deterministic reward | FR-060 |
| Refitting on the Vault after certification | The published metric would describe a different model | Report the certified model |
| Configurable Vault share | A fixed 60/40 keeps results comparable | – |
| Sharding one training model across Macs | v0.1 trains only models that fit on each node. Mode 4B is data-parallel LoRA; sharding is for inference (4C) | Mode 4A or 4B for training |
| General code evolution | OpenEvolve does this well | OpenEvolve |
| Plugin system, MCP server, notification integrations | Adds surface before the core is proven | FR-090 command hook |

---

## 8. Decisions Other Specs Must Match

The Phase 3 review accepted all twelve. `07-SPEC-REVIEW.md`, section 2 records how each was applied. A later spec change that needs something different is raised there.

| # | Decision | Rationale | Affects |
| :--- | :--- | :--- | :--- |
| D-1 | `r_vault` in training never reads the Sealed Vault | The reward has a term named `r_vault`. Computed on the real Vault, it would train on the holdout. It is computed on `Partition::InnerHoldout` | `03`, `04`, `05` |
| D-2 | M and the number of looks accumulate across runs on the same Vault | Otherwise a user can rerun until something passes | `03`, `04`, `05` |
| D-3 | Files are split into physically separate partitions. For live Postgres the CLI recommends `--snapshot`, which does the same. Direct access stays supported through the rewriter, with an `OFFSET 0` fence and sanitized errors | A plain subquery filter does not stop Postgres evaluating a predicate on hidden rows first | `04` |
| D-4 | SQL functions use an allowlist. The rules file now says the same | A deny list misses extension and user-defined functions | `04` |
| D-5 | Tables with mutable snapshot columns are not static under a temporal split | They carry future information into Discovery | `04` |
| D-6 | All `monty` code runs in supervised worker processes, never in the host process | Monty's documentation recommends worker subprocesses for untrusted code, and an abort in the interpreter would end the whole swarm | `02`, `03`, `04` |
| D-7 | `B1` gains a minimum of 60% genuine signals certified | FDR and trap catch alone reward certifying nothing | `06` |
| D-8 | `B1` is pooled over at least 5 seeds | At most 25 genuine findings per seed is too coarse for a 5% bar | `06` |
| D-9 | DuckDB is read through its CLI | Linking `libduckdb` threatens the binary budget | `02`, `03` |
| D-10 | TabPFN v2 is the default; later weights need license acceptance | Later weights are non-commercial | `05` |
| D-11 | 18 GB Macs are not offered 24B or larger models | Weights alone exceed the inference budget | `06` |
| D-12 | Tier 5 requires explicit consent and never sends raw data | Reconciles cloud burst with zero egress by default | `04`, `05` |

**Known risks**

| Risk | Early check | Fallback |
| :--- | :--- | :--- |
| DataFusion, SQLite and HiGHS together exceed 35 MB | Measure in the Phase 3B scaffold, before Wave 1 feature work (`07`, section 7) | Trim DataFusion features, then make HiGHS optional |
| Baseline RSS leaves too little for 1,000 agents | Same scaffold, with 1,000 fake agents | Initialize DataFusion lazily, only when a source opens |
| The `OFFSET 0` fence slows large Postgres queries | Test on a 100-million-row table in Phase 4A | `--snapshot`, which is already the recommendation |
| MLX GRPO needs more memory than estimated | FR-069 preflight on R-MAC | Lower the tier for that hardware class |
| `monty` is a young project and may change | Exact pin and conformance suite | Express transforms in DataFusion SQL |

---

## 9. Sources

Checked 2026-12-22. Vendor-reported results have not been reproduced by this project.

| Topic | Source |
| :--- | :--- |
| Model Specializer | [Google Research blog](https://research.google/blog/beyond-the-bottleneck-rapid-ai-prototyping-with-model-specializer/), [arXiv 2612.25603](https://arxiv.org/abs/2612.25603). The paper's later appendices were not reviewed |
| OpenEvolve | [Repository](https://github.com/algorithmicsuperintelligence/openevolve) |
| WrenAI | [Repository](https://github.com/Canner/WrenAI) |
| PandasAI | [Repository](https://github.com/Sinaptik-AI/pandas-ai) |
| AIDE | [Repository](https://github.com/WecoAI/aideml), [arXiv 2502.13138](https://arxiv.org/abs/2502.13138) |
| GEPA | [arXiv 2507.19457](https://arxiv.org/abs/2507.19457) |
| Model configs and licenses | Hugging Face: [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B), [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), [Mistral Small 3.2](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506), [Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it) |
| 4-bit KV and batching in `mlx-lm` | [`cache.py`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py), [`server.py`](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/server.py) |
| `muse-inference` | [Repository](https://github.com/meta-models/muse-inference) |
| JACCL | [MLX distributed docs](https://ml-explore.github.io/mlx/build/html/usage/distributed.html), [WWDC26 session 233](https://developer.apple.com/videos/play/wwdc2026/233/) |
| QLoRA and GRPO memory | [Unsloth requirements](https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements), [Unsloth RL guide](https://docs.unsloth.ai/basics/reasoning-grpo-and-rl) |
| TabPFN licensing and limits | [Prior Labs models](https://docs.priorlabs.ai/models), [TabPFN v2](https://priorlabs.ai/tabpfn-2) for the soft limits of 10,000 rows and 500 features, [PyPI](https://pypi.org/project/tabpfn) for weight licenses |
| Mac Studio memory and Thunderbolt | [Apple support, M5 generation](https://support.apple.com/128107), [Apple support, 2023](https://support.apple.com/111835), [iDownloadBlog](https://www.idownloadblog.com/2023/06/05/2023-mac-studio-tech-specs/) for Thunderbolt 4 on M2 Ultra |
| Monty | [Documentation](https://pydantic.dev/docs/monty/), [repository](https://github.com/pydantic/monty) |
| Mac GPU memory ceiling | Measured on R-MAC with Metal. Fractions for other sizes come from secondary sources |
