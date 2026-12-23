# ml-zoo

Models for tables and time series, for `localrsi specialize`.

```sh
uv sync --extra tabpfn                                # add --extra timesfm for forecasting
uv run python -P -m localrsi_ml_zoo --socket <path>   # 32-byte token on stdin
uv run python -m unittest discover -s tests -t .
```

| Model | Name | Needs | License of the weights |
|---|---|---|---|
| LightGBM | `light_gbm` | `lightgbm` | No weights (code: MIT) |
| TabPFN v2 | `tab_pfn_v2` | extra `tabpfn` | Prior Labs License: Apache-2.0 with attribution |
| TimesFM 2.5 | `times_fm` | extra `timesfm` | Apache-2.0 |
| Ridge regression | `ridge` | Nothing | None |
| Class shares, median, seasonal forecast | `naive` | Nothing | None |

Later weights of TabPFN and TimesFM are non-commercial, so this worker does not offer them. A model
whose package is missing answers `zoo.missing_library`, and the core goes on without it. The core's
`TabularModel` names only the first two so far.

**Files.** A fitted model is one file, `tabular/<hash>.zoo` in the run directory: a JSON header and
raw arrays, never pickle. TabPFN and time-series models contain their training rows. The files are
readable by their owner only; do not publish them if the data is private.

**Processes.** LightGBM runs in a child process. It and PyTorch each load an OpenMP library, and on
macOS the two crash or hang in one process.

**Schema metadata.** `fit_tabular` has no field for these, so the core puts them into the Arrow
schema: `localrsi.positive_class`, `localrsi.time`, and `localrsi.groups` (a JSON list).

**Forecasts.** Training rows are made from several origins inside the training period, with features
from before the origin only. So the model learns from what a real forecast can know. A row whose
group is not in the history, or has no recent value, gets the mean over all groups. The schema
metadata of every forecast response counts these rows: `localrsi.fallback_rows`,
`localrsi.fallback_fraction` (exact share, `0.0` for no rows) and `localrsi.fallback_above_limit`
(`true` above 20%). The core refuses a comparison above the limit (`docs/sdlc/11b`, P2-M7).

**Weights.** TabPFN v2 files are fetched at a pinned commit, and checked against their SHA-256
before loading; a different file in TabPFN's cache answers `zoo.weights`. TimesFM is pinned too.
