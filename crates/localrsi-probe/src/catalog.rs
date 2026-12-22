//! The PRD §3.2 model catalog.

use localrsi_types::inference::{
    BackendCapabilities, BackendKind, MemoryFootprint, ModelDescriptor, SeedSupport, TokenPrice,
};

const KIB: u64 = 1 << 10;
const MIB: u64 = 1 << 20;

struct Row {
    id: &'static str,
    repository: &'static str,
    parameters_millions: u32,
    /// Published 4-bit weights, in thousandths of a GiB. PRD §3.2 prints one decimal. These are
    /// values inside that rounding that reproduce every slot count of PRD §3.4.
    weights: u64,
    /// fp16 KiB per token in full-attention layers.
    kv_full: u64,
    /// fp16 KiB per token in sliding-window layers, and their window.
    kv_window: (u64, u32),
    /// Linear-attention state per slot, in MiB.
    fixed: u64,
    context: u32,
}

const ROWS: [Row; 7] = [
    Row {
        id: "qwen3-4b",
        repository: "Qwen/Qwen3-4B",
        parameters_millions: 4_000,
        weights: 2_110,
        kv_full: 144,
        kv_window: (0, 0),
        fixed: 0,
        context: 40_960,
    },
    Row {
        id: "qwen3-8b",
        repository: "Qwen/Qwen3-8B",
        parameters_millions: 8_200,
        weights: 4_285,
        kv_full: 144,
        kv_window: (0, 0),
        fixed: 0,
        context: 40_960,
    },
    Row {
        id: "mistral-small-24b",
        repository: "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
        parameters_millions: 24_000,
        weights: 12_351,
        kv_full: 160,
        kv_window: (0, 0),
        fixed: 0,
        context: 131_072,
    },
    Row {
        id: QWEN3_30B_A3B,
        repository: "Qwen/Qwen3-30B-A3B",
        parameters_millions: 30_500,
        weights: 16_000,
        kv_full: 96,
        kv_window: (0, 0),
        fixed: 0,
        context: 40_960,
    },
    Row {
        id: "qwen3.8-27b",
        repository: "Qwen/Qwen3.8-27B",
        parameters_millions: 27_000,
        weights: 14_955,
        kv_full: 64,
        kv_window: (0, 0),
        fixed: 144,
        context: 262_144,
    },
    Row {
        id: MUSE_GLIMMER,
        repository: "meta-models/Muse-Glimmer-1.5-30B",
        parameters_millions: 30_000,
        weights: 16_180,
        kv_full: 13,
        kv_window: (39, 2_048),
        fixed: 0,
        context: 1_048_576,
    },
    Row {
        id: "gemma-4-31b",
        repository: "google/gemma-4-31B-it",
        parameters_millions: 31_000,
        weights: 17_170,
        kv_full: 80,
        kv_window: (800, 1_024),
        fixed: 0,
        context: 262_144,
    },
];

/// Its Tier 1 need is a published figure, not the per-parameter rule (PRD §3.1).
pub const QWEN3_30B_A3B: &str = "qwen3-30b-a3b";
/// `mlx-lm` cannot quantize its sliding-window cache, so 4-bit KV goes through `llama.cpp`
/// (PRD §3.3).
const MUSE_GLIMMER: &str = "muse-glimmer-1.5-30b";

/// The PRD §3.2 model catalog, compiled in.
///
/// `backend` is the planned route on this platform. `backend_model` is the upstream repository;
/// the router replaces it with the name an endpoint reports. Capabilities are planning values
/// from PRD §3.3, until the FR-036 startup test measures them. All others start as `false`.
#[must_use]
pub fn catalog() -> Vec<ModelDescriptor> {
    ROWS.iter().map(describe).collect()
}

fn describe(row: &Row) -> ModelDescriptor {
    let backend = if row.id == MUSE_GLIMMER {
        BackendKind::LlamaCpp
    } else if cfg!(target_os = "macos") {
        BackendKind::MlxLm
    } else {
        BackendKind::Vllm
    };
    ModelDescriptor {
        id: row.id.to_owned(),
        backend_model: row.repository.to_owned(),
        backend,
        endpoint: None,
        weights_hash: None,
        parameters_millions: row.parameters_millions,
        context_tokens: row.context,
        footprint: MemoryFootprint {
            weights_bytes: row.weights * (1 << 30) / 1000,
            kv_full_bytes_per_token: row.kv_full * KIB,
            kv_window_bytes_per_token: row.kv_window.0 * KIB,
            window_tokens: row.kv_window.1,
            fixed_bytes_per_slot: row.fixed * MIB,
        },
        capabilities: BackendCapabilities {
            batching: true,
            kv_4bit: backend == BackendKind::LlamaCpp,
            prefix_cache: false,
            lora_hot_swap: false,
            token_logprobs: false,
            constrained_json: false,
            seed: if backend == BackendKind::MlxLm {
                SeedSupport::DisablesBatching
            } else {
                SeedSupport::Unsupported
            },
        },
        price: TokenPrice::default(),
        license: "Apache-2.0".to_owned(),
        outputs_may_train: true,
    }
}
