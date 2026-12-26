#pragma once

// Exact Qwen4-35B-A3B model geometry and EXL3 mixed-bpw memory planning types.

#include "../core/types.hpp"

namespace hexlight {

inline constexpr u32 QWEN4_HIDDEN_SIZE = 2048u;
inline constexpr u32 QWEN4_HC_COUNT = 4u;
inline constexpr u32 QWEN4_HC_LOWRANK = 256u;
inline constexpr u32 QWEN4_NUM_LAYERS = 40u;
inline constexpr u32 QWEN4_GDN_LAYERS = 30u;
inline constexpr u32 QWEN4_QSA_LAYERS = 10u;

inline constexpr u32 QWEN4_QSA_HEADS = 16u;
inline constexpr u32 QWEN4_QSA_KV_HEADS = 2u;
inline constexpr u32 QWEN4_QSA_HEAD_DIM = 256u;
inline constexpr u32 QWEN4_QSA_Q_DIM = QWEN4_QSA_HEADS * QWEN4_QSA_HEAD_DIM;
inline constexpr u32 QWEN4_QSA_KV_DIM = QWEN4_QSA_KV_HEADS * QWEN4_QSA_HEAD_DIM;
inline constexpr u32 QWEN4_QSA_INDEX_HEADS = 4u;
inline constexpr u32 QWEN4_QSA_INDEX_KV_HEADS = 1u;
inline constexpr u32 QWEN4_QSA_INDEX_HEAD_DIM = 128u;
inline constexpr u32 QWEN4_QSA_INDEX_BUDGET = 2048u;

inline constexpr u32 QWEN4_GDN_K_HEADS = 16u;
inline constexpr u32 QWEN4_GDN_K_HEAD_DIM = 128u;
inline constexpr u32 QWEN4_GDN_V_HEADS = 32u;
inline constexpr u32 QWEN4_GDN_V_HEAD_DIM = 128u;
inline constexpr u32 QWEN4_GDN_K_DIM = QWEN4_GDN_K_HEADS * QWEN4_GDN_K_HEAD_DIM;
inline constexpr u32 QWEN4_GDN_V_DIM = QWEN4_GDN_V_HEADS * QWEN4_GDN_V_HEAD_DIM;
inline constexpr u32 QWEN4_GDN_QKVZ_DIM = 2u * QWEN4_GDN_K_DIM + 2u * QWEN4_GDN_V_DIM;
inline constexpr u32 QWEN4_GDN_CONV_KERNEL = 4u;

inline constexpr u32 QWEN4_NUM_EXPERTS = 256u;
inline constexpr u32 QWEN4_TOP_K_EXPERTS = 8u;
inline constexpr u32 QWEN4_MOE_INTER = 512u;
inline constexpr u32 QWEN4_SHARED_INTER = 512u;
inline constexpr u32 QWEN4_VOCAB_SIZE = 248320u;

inline constexpr u64 HEXAGON_V81_VTCM_BYTES = 8ULL * 1024ULL * 1024ULL;
inline constexpr u32 HEXAGON_V81_HVX_THREADS = 8u;

// Every major Qwen4-35B-A3B projection aligns natively to 128 K x 64 N EXL3 super-tiles.
static_assert(QWEN4_HIDDEN_SIZE % 128u == 0u, "Hidden size must align to 128.");
static_assert(QWEN4_QSA_Q_DIM % 128u == 0u, "QSA Q dim must align to 128.");
static_assert(QWEN4_QSA_KV_DIM % 128u == 0u, "QSA KV dim must align to 128.");
static_assert(QWEN4_GDN_K_DIM % 128u == 0u, "GDN K dim must align to 128.");
static_assert(QWEN4_GDN_V_DIM % 128u == 0u, "GDN V dim must align to 128.");
static_assert(QWEN4_MOE_INTER % 128u == 0u, "MoE intermediate must align to 128.");
static_assert(QWEN4_SHARED_INTER % 128u == 0u, "Shared expert must align to 128.");
static_assert(QWEN4_VOCAB_SIZE % 128u == 0u, "Vocab size must align to 128.");
static_assert(QWEN4_GDN_LAYERS + QWEN4_QSA_LAYERS == QWEN4_NUM_LAYERS, "Layer sum mismatch.");

struct Qwen4QuantProfile {
    u32 moe_routed_bits2;
    u32 shared_expert_bits2;
    u32 attention_spine_bits2;
    u32 lm_head_bits2;
};

struct Qwen4MemoryPlan {
    u64 dense_spine_bytes;
    u64 routed_moe_bytes;
    u64 lm_head_bytes;
    u64 total_weight_bytes;
    u64 active_weight_bytes_per_tok;
    u64 kv_state_bytes;
    u64 gdn_state_bytes;
    u64 peak_vtcm_scratch_bytes;
    f64 decode_toks_per_sec_150gbs;
};

Qwen4QuantProfile qwen4_profile_preset(u32 preset_index) noexcept;

Status qwen4_plan_memory(
    const Qwen4QuantProfile *profile,
    u32 context_tokens,
    Qwen4MemoryPlan *plan_out
) noexcept;

} // namespace hexlight
