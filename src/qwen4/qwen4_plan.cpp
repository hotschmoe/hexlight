// Static memory and Hexagon v81 VTCM budget planner for Qwen4-35B-A3B EXL3.

#include "qwen4_spec.hpp"
#include "../exl3/exl3_codec.hpp"

namespace hexlight {

static u64 qwen4_proj_bytes(u32 rows_n, u32 cols_k, u32 bits2) noexcept {
    HL_ASSERT(exl3_valid_bits2(bits2));
    HL_ASSERT(rows_n % EXL3_SUPERTILE_N == 0u);
    HL_ASSERT(cols_k % EXL3_SUPERTILE_K == 0u);
    const u64 payload = exl3_matrix_htp_bytes(rows_n, cols_k, bits2);
    const u64 scales = static_cast<u64>(rows_n + cols_k) * sizeof(u16);
    return payload + scales;
}

Qwen4QuantProfile qwen4_profile_preset(u32 preset_index) noexcept {
    HL_ASSERT(preset_index < 4u);
    const u32 moe_table[4] = {5u, 6u, 7u, 8u};
    const u32 spine_table[4] = {8u, 8u, 10u, 10u};
    const u32 head_table[4] = {12u, 12u, 12u, 12u};
    const u32 bits2_moe = moe_table[preset_index];
    const u32 bits2_spine = spine_table[preset_index];
    const u32 bits2_head = head_table[preset_index];
    HL_ASSERT(exl3_valid_bits2(bits2_moe));
    HL_ASSERT(exl3_valid_bits2(bits2_spine));
    return {bits2_moe, bits2_spine, bits2_spine, bits2_head};
}

static void qwen4_accumulate_layer_bytes(
    const Qwen4QuantProfile *profile,
    u64 *dense_bytes_out,
    u64 *moe_bytes_out,
    u64 *active_dense_out,
    u64 *active_moe_out
) noexcept {
    HL_ASSERT(profile != nullptr);
    HL_ASSERT(dense_bytes_out != nullptr);
    const u32 sb = profile->attention_spine_bits2;
    const u32 shb = profile->shared_expert_bits2;
    const u32 mb = profile->moe_routed_bits2;

    const u64 gdn_proj = qwen4_proj_bytes(QWEN4_GDN_QKVZ_DIM, QWEN4_HIDDEN_SIZE, sb) +
        qwen4_proj_bytes(QWEN4_HIDDEN_SIZE, QWEN4_GDN_V_DIM, sb);
    const u64 qsa_qkv = qwen4_proj_bytes(2u * QWEN4_QSA_Q_DIM, QWEN4_HIDDEN_SIZE, sb) +
        qwen4_proj_bytes(2u * QWEN4_QSA_KV_DIM, QWEN4_HIDDEN_SIZE, sb);
    const u64 qsa_proj = qsa_qkv +
        qwen4_proj_bytes(QWEN4_HIDDEN_SIZE, QWEN4_QSA_Q_DIM, sb) +
        qwen4_proj_bytes(QWEN4_QSA_INDEX_HEADS * QWEN4_QSA_INDEX_HEAD_DIM, QWEN4_HIDDEN_SIZE, sb);
    const u64 shared_mlp =
        2ULL * qwen4_proj_bytes(QWEN4_SHARED_INTER, QWEN4_HIDDEN_SIZE, shb) +
        qwen4_proj_bytes(QWEN4_HIDDEN_SIZE, QWEN4_SHARED_INTER, shb);
    const u64 one_expert =
        2ULL * qwen4_proj_bytes(QWEN4_MOE_INTER, QWEN4_HIDDEN_SIZE, mb) +
        qwen4_proj_bytes(QWEN4_HIDDEN_SIZE, QWEN4_MOE_INTER, mb);

    const u64 gdn_all = static_cast<u64>(QWEN4_GDN_LAYERS) * gdn_proj;
    const u64 qsa_all = static_cast<u64>(QWEN4_QSA_LAYERS) * qsa_proj;
    const u64 shared_all = static_cast<u64>(QWEN4_NUM_LAYERS) * shared_mlp;
    *dense_bytes_out = gdn_all + qsa_all + shared_all;
    *moe_bytes_out = static_cast<u64>(QWEN4_NUM_LAYERS) *
        static_cast<u64>(QWEN4_NUM_EXPERTS) * one_expert;
    *active_dense_out = *dense_bytes_out;
    *active_moe_out = static_cast<u64>(QWEN4_NUM_LAYERS) *
        static_cast<u64>(QWEN4_TOP_K_EXPERTS) * one_expert;
}

Status qwen4_plan_memory(
    const Qwen4QuantProfile *profile,
    u32 context_tokens,
    Qwen4MemoryPlan *plan_out
) noexcept {
    if (profile == nullptr || plan_out == nullptr || context_tokens == 0u) {
        return STATUS_INVALID_ARG;
    }
    if (!exl3_valid_bits2(profile->moe_routed_bits2) ||
        !exl3_valid_bits2(profile->shared_expert_bits2) ||
        !exl3_valid_bits2(profile->attention_spine_bits2) ||
        !exl3_valid_bits2(profile->lm_head_bits2)) {
        return STATUS_INVALID_BITS2;
    }

    u64 active_dense = 0u;
    u64 active_moe = 0u;
    qwen4_accumulate_layer_bytes(
        profile, &plan_out->dense_spine_bytes, &plan_out->routed_moe_bytes,
        &active_dense, &active_moe
    );

    plan_out->lm_head_bytes = qwen4_proj_bytes(
        QWEN4_VOCAB_SIZE, QWEN4_HIDDEN_SIZE, profile->lm_head_bits2
    );
    plan_out->total_weight_bytes = plan_out->dense_spine_bytes +
        plan_out->routed_moe_bytes + plan_out->lm_head_bytes;
    plan_out->active_weight_bytes_per_tok = active_dense + active_moe + plan_out->lm_head_bytes;

    const u64 active_kv_tok = (context_tokens < QWEN4_QSA_INDEX_BUDGET) ?
        context_tokens : QWEN4_QSA_INDEX_BUDGET;
    // FP16 KV across 10 QSA layers (2 KV heads x 256 dim x K & V).
    plan_out->kv_state_bytes = static_cast<u64>(QWEN4_QSA_LAYERS) * active_kv_tok *
        2ULL * static_cast<u64>(QWEN4_QSA_KV_DIM) * sizeof(u16);
    // GDN recurrent S matrix [V_heads=32, K_head=128, V_head=128] FP16 + conv history.
    const u64 s_state = static_cast<u64>(QWEN4_GDN_V_HEADS) *
        static_cast<u64>(QWEN4_GDN_K_HEAD_DIM) * static_cast<u64>(QWEN4_GDN_V_HEAD_DIM) *
        sizeof(u16);
    const u64 conv_state = static_cast<u64>(QWEN4_GDN_CONV_KERNEL - 1u) *
        static_cast<u64>(QWEN4_GDN_QKVZ_DIM) * sizeof(u16);
    plan_out->gdn_state_bytes = static_cast<u64>(QWEN4_GDN_LAYERS) * (s_state + conv_state);

    // Double-buffered supertiles across 8 HVX threads + rotated activations + HMX tile pad.
    const u64 double_buf_tiles = 2ULL * static_cast<u64>(HEXAGON_V81_HVX_THREADS) *
        exl3_supertile_bytes(profile->lm_head_bits2);
    const u64 act_scratch = (static_cast<u64>(QWEN4_GDN_QKVZ_DIM) + QWEN4_HIDDEN_SIZE) *
        sizeof(f32);
    const u64 hmx_prefill_pad = 1024ULL * 1024ULL;
    plan_out->peak_vtcm_scratch_bytes = double_buf_tiles + act_scratch + hmx_prefill_pad;
    HL_ASSERT(plan_out->peak_vtcm_scratch_bytes <= HEXAGON_V81_VTCM_BYTES);

    const f64 total_active = static_cast<f64>(
        plan_out->active_weight_bytes_per_tok + plan_out->kv_state_bytes + plan_out->gdn_state_bytes
    );
    plan_out->decode_toks_per_sec_150gbs = 150.0e9 / total_active;
    HL_ASSERT(plan_out->decode_toks_per_sec_150gbs > 0.0);
    return STATUS_OK;
}

} // namespace hexlight
