# Research template registry

Each `*.yaml` file here describes one research domain for the swarm kernel. The specification is
`docs/sdlc/09-RESEARCH-TEMPLATES-AND-KERNEL.md`, Part A; the rules quoted below (`TPL-*`) are from
its section A.6.

| Template | Status | Executor |
| :--- | :--- | :--- |
| `db-discovery` | executable | `sql_monty` (core and `__sandbox-worker`) |
| `classical-ml` | executable | `workers/ml-zoo` |
| `pretrain-research` | executable | `workers/pretrain-runner` |
| `lora-research` | contract, v0.2 | `workers/rlvr-mlx`, `workers/rlvr-cuda` |
| `rl-env` | contract, v0.2 | planned `workers/rl-env` |

## Validate

```sh
python3 templates/validate.py                          # all templates; exit 1 on any error
python3 templates/validate.py --self-test              # proves every rule fires on a broken copy
python3 templates/validate.py --emit pretrain-research # validate all, print one as canonical JSON
```

Standard library only. The validator reads a strict YAML subset: block maps and sequences, flow
lists `[a, b]` and maps `{a: 1}` (which may span lines), quoted strings, numbers such as `1e-5`,
`true`/`false`, `null` and `#` comments. Anchors, tags, multi-line scalars and several documents
in one file are errors, and so are an empty flow item (`[a, b,]`), a bad escape and a non-finite
number (`1e999`, `.inf`): each is reported as a validation error of its file, never a traceback.
It then checks `template.schema.json` (with JSON-typed `const` and `enum`, so `true` is not `1`)
and the semantic rules TPL-10 to TPL-21. It runs on Python 3.9 and later, including macOS's
`/usr/bin/python3`.

`localrsi discover --template` runs `validate.py --emit <name>` in isolated mode with a scrubbed
environment and reads the canonical JSON it prints. That JSON is the one parse of the template
the core uses, and its hash is the template hash in run IDs and receipts.

## Write a new template

1. Copy the closest existing file to `templates/<name>.yaml`. `name` must equal the file name
   (TPL-10), and `version` starts at `0.2.0` for a `contract` template (TPL-21).
2. **Genome.** Declare every field with a type (`int`, `float`, `bool`, `enum`, `enum_list`,
   `weights`, `ref`), its range or values and an explicit, legal default (TPL-16). Each type has
   its own required and allowed properties; `enum` and `enum_list` values are unique, and an
   `enum_list` states `min_items <= max_items <= len(values)`. Use `log: true` only for
   positive ranges. Never put the seed in the genome. Write cross-field rules as `constraints`
   with IDs, and implement them in the executor's validator with the same IDs.
3. **Archetypes.** At least one `proposer` and one `auditor`; shares sum to 1 (TPL-11). An
   auditor allotted per candidate has `share: 0` and `per_candidate`.
4. **Action lane.** Pick an executor. A sidecar lives under `workers/` and speaks the frames of
   `02` section 7.2 (TPL-13): a normalized relative path, no `.` or `..`, inside `workers/` and
   allowed for the executor. Rungs use one budget unit and strictly increase (TPL-12), and so do
   the effective cloud budgets (`<unit>_cloud`, else the local value).
5. **Descriptor.** Two to six axes, computable from the genome where possible. An `int_bucket`
   axis states `buckets`, an `enum` axis two or more unique `values`. Keep the novelty block at
   32 coarse bits, 64 sketch bits and at most 50 µs (TPL-14).
6. **Verifier.** Partition names are unique, shares add up to 100, and there is exactly one
   `sealed_vault`, of share 40, held only by `vault_gate` (TPL-15). A partition carved out of a
   declared one, such as the inner holdout inside Discovery, is listed under `derived` with its
   parent and a smaller share. The reward names a declared or derived non-Vault partition (or
   `synthetic`); every component has finite bounds `[lo, hi]` with `lo < hi`; the form is
   `multiplicative`, or `composite` with `process` and `outcome` weights that sum to 1 and cover
   each component once. Penalties are `integrity < failure < 0` (TPL-17). List at least one `integrity` gate (TPL-18)
   and keep `screen_cap` at most 64 (TPL-19).
7. **Receipts.** Include at least `seed`, `dataset_hash`, `split_hash`, `code_hash`,
   `genome_hash` and `isolation_level` (TPL-20), each once. An executable template's runner
   refuses to write a receipt that lacks a listed field.
8. Version strings compare as numbers (`0.10.0 > 0.2.0`). Run the validator, add the template to the table above and to `09` section A.6, and link its
   requirement IDs.
