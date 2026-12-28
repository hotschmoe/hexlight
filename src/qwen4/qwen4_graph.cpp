// Pure-core Qwen4-35B-A3B synthetic weight builder and exact FP32 reference oracle.

#include "qwen4_graph.hpp"
#include "../exl3/exl3_codec.hpp"
#include "../htp/htp_math_pure.h"

#include <cstring>

namespace hexlight {

Status qwen4_make_mini_cfg(htp_model_cfg *cfg_out) noexcept {
    if (cfg_out == nullptr) {
        return STATUS_INVALID_ARG;
    }
    std::memset(cfg_out, 0, sizeof(*cfg_out));
    cfg_out->magic = HTP_INFER_MAGIC;
    cfg_out->version = HTP_INFER_VERSION;
    cfg_out->flags = HTP_INFER_FLAG_UDMA | HTP_INFER_FLAG_BYPASS |
        HTP_INFER_FLAG_PEAK_POWER | HTP_INFER_FLAG_CHAIN8;
    cfg_out->num_layers = 4u;
    cfg_out->hidden_size = 128u;
    cfg_out->vocab_size = 256u;
    cfg_out->max_seq_len = 64u;
    cfg_out->num_slabs = 1u;
    cfg_out->gdn_layers = 3u;
    cfg_out->gdn_k_heads = 2u;
    cfg_out->gdn_v_heads = 4u;
    cfg_out->gdn_head_dim = 64u;
    cfg_out->gdn_conv_kernel = 4u;
    cfg_out->qsa_layers = 1u;
    cfg_out->qsa_heads = 4u;
    cfg_out->qsa_kv_heads = 2u;
    cfg_out->qsa_head_dim = 64u;
    cfg_out->qsa_rope_theta_x100 = 1000000u;
    cfg_out->num_experts = 8u;
    cfg_out->top_k = 2u;
    cfg_out->moe_inter = 128u;
    cfg_out->shared_inter = 128u;
    cfg_out->rms_eps_bits = htp_f32_to_bits(1e-6f);
    htp_state_layout lay = {};
    htp_compute_state_layout(cfg_out, &lay);
    cfg_out->state_bytes_required = lay.total_bytes;
    HL_ASSERT(cfg_out->state_bytes_required > 0ULL);
    HL_ASSERT(cfg_out->hidden_size % 128u == 0u);
    return STATUS_OK;
}

Status qwen4_make_bench_cfg(htp_model_cfg *cfg_out) noexcept {
    if (cfg_out == nullptr) {
        return STATUS_INVALID_ARG;
    }
    std::memset(cfg_out, 0, sizeof(*cfg_out));
    cfg_out->magic = HTP_INFER_MAGIC;
    cfg_out->version = HTP_INFER_VERSION;
    cfg_out->flags = HTP_INFER_FLAG_UDMA | HTP_INFER_FLAG_BYPASS |
        HTP_INFER_FLAG_PEAK_POWER | HTP_INFER_FLAG_CHAIN8;
    cfg_out->num_layers = 4u;
    cfg_out->hidden_size = 2048u;
    cfg_out->vocab_size = 4096u;
    cfg_out->max_seq_len = 64u;
    cfg_out->num_slabs = 1u;
    cfg_out->gdn_layers = 3u;
    cfg_out->gdn_k_heads = 16u;
    cfg_out->gdn_v_heads = 32u;
    cfg_out->gdn_head_dim = 128u;
    cfg_out->gdn_conv_kernel = 4u;
    cfg_out->qsa_layers = 1u;
    cfg_out->qsa_heads = 16u;
    cfg_out->qsa_kv_heads = 2u;
    cfg_out->qsa_head_dim = 256u;
    cfg_out->qsa_rope_theta_x100 = 1000000u;
    cfg_out->num_experts = 16u;
    cfg_out->top_k = 8u;
    cfg_out->moe_inter = 512u;
    cfg_out->shared_inter = 512u;
    cfg_out->rms_eps_bits = htp_f32_to_bits(1e-6f);
    htp_state_layout lay = {};
    htp_compute_state_layout(cfg_out, &lay);
    cfg_out->state_bytes_required = lay.total_bytes;
    HL_ASSERT(cfg_out->state_bytes_required > 0ULL);
    HL_ASSERT(cfg_out->hidden_size == 2048u);
    HL_ASSERT(cfg_out->vocab_size > 0u);
    return STATUS_OK;
}

Status qwen4_make_real_mini_cfg(htp_model_cfg *cfg_out) noexcept {
    if (cfg_out == nullptr) {
        return STATUS_INVALID_ARG;
    }
    std::memset(cfg_out, 0, sizeof(*cfg_out));
    cfg_out->magic = HTP_INFER_MAGIC;
    cfg_out->version = HTP_INFER_VERSION;
    cfg_out->flags = HTP_INFER_FLAG_UDMA | HTP_INFER_FLAG_BYPASS |
        HTP_INFER_FLAG_PEAK_POWER | HTP_INFER_FLAG_CHAIN8 |
        HTP_MODEL_FLAG_REAL_QWEN4 | HTP_MODEL_FLAG_FP16_DENSE |
        HTP_MODEL_FLAG_GDN_SIGMOID | HTP_MODEL_FLAG_QSA_INTERL_G |
        HTP_MODEL_FLAG_HOST_EMBED | HTP_MODEL_FLAG_KV_INT8;
    cfg_out->num_layers = 4u;
    cfg_out->hidden_size = 256u;
    cfg_out->vocab_size = 256u;
    cfg_out->max_seq_len = 64u;
    cfg_out->num_slabs = 1u;
    cfg_out->gdn_layers = 3u;
    cfg_out->gdn_k_heads = 2u;
    cfg_out->gdn_v_heads = 4u;
    cfg_out->gdn_head_dim = 64u;
    cfg_out->gdn_conv_kernel = 4u;
    cfg_out->qsa_layers = 1u;
    cfg_out->qsa_heads = 4u;
    cfg_out->qsa_kv_heads = 2u;
    cfg_out->qsa_head_dim = 128u;
    cfg_out->qsa_rotary_dim = 64u;
    cfg_out->qsa_rope_theta_x100 = 1000000u;
    cfg_out->hc_mult = 4u;
    cfg_out->hc_lowrank = 64u;
    cfg_out->idx_heads = 4u;
    cfg_out->idx_head_dim = 128u;
    cfg_out->idx_budget = 8u;
    cfg_out->idx_compress = 4u;
    cfg_out->ple.enabled = 1u;
    cfg_out->ple.layer_idx = 1u;
    cfg_out->ple.conv_kernel = 4u;
    cfg_out->ple.conv_dilation = 3u;
    cfg_out->num_experts = 8u;
    cfg_out->top_k = 2u;
    cfg_out->moe_inter = 128u;
    cfg_out->shared_inter = 128u;
    cfg_out->rms_eps_bits = htp_f32_to_bits(1e-6f);
    htp_state_layout lay = {};
    htp_compute_state_layout(cfg_out, &lay);
    cfg_out->state_bytes_required = lay.total_bytes;
    HL_ASSERT(cfg_out->state_bytes_required > 0ULL && cfg_out->hidden_size == 256u);
    return STATUS_OK;
}

static u64 synth_exl3_size(u32 rows_n, u32 cols_k, u32 bits2) noexcept {
    HL_ASSERT(exl3_valid_bits2(bits2));
    HL_ASSERT(rows_n > 0u && cols_k > 0u);
    u64 wb = 0ULL, su = 0ULL, sv = 0ULL, tot = 0ULL;
    htp_exl3_tensor_suboffsets(rows_n, cols_k, bits2, 0u, &wb, &su, &sv, &tot);
    return tot;
}

void qwen4_estimate_synth_slab_bytes_ex(
    const htp_model_cfg *cfg,
    u32 spine_bits2,
    u32 expert_bits2,
    u64 *slab0_bytes_out,
    u64 *slab1_bytes_out
) noexcept {
    HL_ASSERT(cfg != nullptr && slab0_bytes_out != nullptr);
    HL_ASSERT(exl3_valid_bits2(spine_bits2) && exl3_valid_bits2(expert_bits2));
    const u32 h = cfg->hidden_size;
    const u32 k_dim = cfg->gdn_k_heads * cfg->gdn_head_dim;
    const u32 v_dim = cfg->gdn_v_heads * cfg->gdn_head_dim;
    const u32 q_dim = cfg->qsa_heads * cfg->qsa_head_dim;
    const u32 kv_dim = cfg->qsa_kv_heads * cfg->qsa_head_dim;
    const u64 gdn_w = synth_exl3_size(2u * k_dim + 2u * v_dim, h, spine_bits2) +
        synth_exl3_size(h, v_dim, spine_bits2);
    const u64 qsa_w = synth_exl3_size(2u * q_dim, h, spine_bits2) +
        synth_exl3_size(2u * kv_dim, h, spine_bits2) + synth_exl3_size(h, q_dim, spine_bits2);
    const u64 sh_w = 2ULL * synth_exl3_size(cfg->shared_inter, h, spine_bits2) +
        synth_exl3_size(h, cfg->shared_inter, spine_bits2);
    const u64 ex_w = 2ULL * synth_exl3_size(cfg->moe_inter, h, expert_bits2) +
        synth_exl3_size(h, cfg->moe_inter, expert_bits2);
    const u64 emb = static_cast<u64>(cfg->vocab_size) * h * 4ULL +
        synth_exl3_size(cfg->vocab_size, h, spine_bits2);
    const u64 misc = static_cast<u64>(cfg->num_layers) *
        (static_cast<u64>(cfg->num_experts) * h * 4ULL +
         static_cast<u64>(cfg->gdn_v_heads) * h * 8ULL + 256ULL * 1024ULL);
    const u64 s0 = cfg->gdn_layers * gdn_w + cfg->qsa_layers * qsa_w +
        cfg->num_layers * sh_w + emb + misc;
    const u64 s1 = static_cast<u64>(cfg->num_layers) *
        (static_cast<u64>(cfg->num_experts) * ex_w + 4096ULL);
    if (slab1_bytes_out != nullptr) {
        *slab0_bytes_out = s0;
        *slab1_bytes_out = s1;
        return;
    }
    *slab0_bytes_out = s0 + s1;
}

u64 qwen4_estimate_synth_slab_bytes(const htp_model_cfg *cfg, u32 bits2) noexcept {
    HL_ASSERT(cfg != nullptr && exl3_valid_bits2(bits2));
    HL_ASSERT(cfg->hidden_size > 0u);
    u64 total = 0ULL;
    qwen4_estimate_synth_slab_bytes_ex(cfg, bits2, bits2, &total, nullptr);
    return total;
}

static bool alloc_slab_region(
    u8 *slab_buf,
    u64 slab_cap,
    u64 *cursor,
    u64 bytes,
    u64 *off_out
) noexcept {
    HL_ASSERT(slab_buf != nullptr && cursor != nullptr && off_out != nullptr);
    const u64 off = htp_align_up_u64(*cursor, 256ULL);
    if (off + bytes > slab_cap) {
        return false;
    }
    HL_ASSERT(slab_cap > 0ULL);
    *off_out = off;
    *cursor = off + bytes;
    HL_ASSERT((*off_out & 255ULL) == 0ULL);
    return true;
}

static bool write_synth_f32(
    Prng *rng,
    u8 *slab_buf,
    u64 slab_cap,
    u64 *cursor,
    u32 count,
    f32 base_v,
    f32 amp_v,
    u64 *off_out
) noexcept {
    HL_ASSERT(rng != nullptr && slab_buf != nullptr && off_out != nullptr);
    const u64 bytes = static_cast<u64>(count) * sizeof(f32);
    if (!alloc_slab_region(slab_buf, slab_cap, cursor, bytes, off_out)) {
        return false;
    }
    auto *dst = reinterpret_cast<f32 *>(slab_buf + *off_out);
    for (u32 i = 0u; i < count; ++i) {
        const i32 s = static_cast<i32>(prng_u64(rng) & 0xFFu) - 128;
        dst[i] = base_v + (static_cast<f32>(s) / 128.0f) * amp_v;
    }
    HL_ASSERT(bytes > 0ULL);
    return true;
}

static bool write_synth_exl3(
    Prng *rng,
    u8 *slab_buf,
    u64 slab_cap,
    u64 *cursor,
    u32 slab_idx,
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    htp_exl3_desc *desc_out
) noexcept {
    HL_ASSERT(rng != nullptr && slab_buf != nullptr && desc_out != nullptr);
    u64 wb = 0ULL, su_r = 0ULL, sv_r = 0ULL, tot = 0ULL;
    htp_exl3_tensor_suboffsets(rows_n, cols_k, bits2, 0u, &wb, &su_r, &sv_r, &tot);
    u64 base_off = 0ULL;
    if (!alloc_slab_region(slab_buf, slab_cap, cursor, tot, &base_off)) {
        return false;
    }
    auto *w_u64 = reinterpret_cast<u64 *>(slab_buf + base_off);
    const u64 n64 = wb / 8ULL;
    for (u64 i = 0u; i < n64; ++i) { w_u64[i] = prng_u64(rng); }
    auto *suh = reinterpret_cast<f32 *>(slab_buf + base_off + su_r);
    for (u32 k = 0u; k < cols_k; ++k) {
        const u32 r = static_cast<u32>(prng_u64(rng) & 0xFFu);
        suh[k] = 0.35f + (static_cast<f32>(r) / 255.0f) * 0.30f;
    }
    const f32 sv_amp = 0.04f * htp_rsqrtf_pure(static_cast<f32>(cols_k) / 128.0f);
    auto *svh = reinterpret_cast<f32 *>(slab_buf + base_off + sv_r);
    for (u32 n = 0u; n < rows_n; ++n) {
        const u32 r = static_cast<u32>(prng_u64(rng) & 0xFFu);
        svh[n] = sv_amp * (0.5f + (static_cast<f32>(r) / 255.0f));
    }
    *desc_out = {slab_idx, rows_n, cols_k, bits2, 0u, 0u, base_off, base_off + su_r,
        base_off + sv_r};
    HL_ASSERT((base_off & 255ULL) == 0ULL);
    return true;
}

static bool build_layer_experts(
    Prng *rng,
    const htp_model_cfg *cfg,
    u32 expert_bits2,
    u32 exp_slab_idx,
    u8 *exp_buf,
    u64 exp_cap,
    u64 *exp_cur,
    htp_layer_desc *ld
) noexcept {
    HL_ASSERT(rng != nullptr && cfg != nullptr && ld != nullptr && exp_buf != nullptr);
    ld->expert_slab_idx = exp_slab_idx;
    ld->expert_bits2 = expert_bits2;
    ld->expert_scale_dtype = 0u;
    const u32 h = cfg->hidden_size;
    u64 wb = 0ULL, su = 0ULL, sv = 0ULL, up_t = 0ULL, dn_t = 0ULL;
    htp_exl3_tensor_suboffsets(cfg->moe_inter, h, expert_bits2, 0u, &wb, &su, &sv, &up_t);
    htp_exl3_tensor_suboffsets(h, cfg->moe_inter, expert_bits2, 0u, &wb, &su, &sv, &dn_t);
    ld->expert_gate_rel = 0ULL;
    ld->expert_up_rel = up_t;
    ld->expert_down_rel = 2ULL * up_t;
    ld->expert_stride_bytes = 2ULL * up_t + dn_t;
    const u64 all_exp = static_cast<u64>(cfg->num_experts) * ld->expert_stride_bytes;
    if (!alloc_slab_region(exp_buf, exp_cap, exp_cur, all_exp, &ld->expert_base_off)) {
        return false;
    }
    for (u32 e = 0u; e < cfg->num_experts; ++e) {
        u64 ec = ld->expert_base_off + static_cast<u64>(e) * ld->expert_stride_bytes;
        htp_exl3_desc d0 = {}, d1 = {}, d2 = {};
        if (!write_synth_exl3(rng, exp_buf, exp_cap, &ec, exp_slab_idx,
                cfg->moe_inter, h, expert_bits2, &d0) ||
            !write_synth_exl3(rng, exp_buf, exp_cap, &ec, exp_slab_idx,
                cfg->moe_inter, h, expert_bits2, &d1) ||
            !write_synth_exl3(rng, exp_buf, exp_cap, &ec, exp_slab_idx,
                h, cfg->moe_inter, expert_bits2, &d2)) {
            return false;
        }
    }
    HL_ASSERT(ld->expert_stride_bytes > 0ULL);
    return true;
}

static bool build_layer_common(
    Prng *rng,
    const htp_model_cfg *cfg,
    u32 spine_bits2,
    u32 expert_bits2,
    u8 *slab0,
    u64 cap0,
    u64 *cur0,
    u8 *slab1,
    u64 cap1,
    u64 *cur1,
    htp_layer_desc *ld
) noexcept {
    HL_ASSERT(rng != nullptr && cfg != nullptr && ld != nullptr);
    const u32 h = cfg->hidden_size;
    bool ok = write_synth_f32(rng, slab0, cap0, cur0, h, 1.0f, 0.05f, &ld->attn_norm_off);
    ok = ok && write_synth_f32(rng, slab0, cap0, cur0, h, 1.0f, 0.05f, &ld->ffn_norm_off);
    ok = ok && write_synth_f32(rng, slab0, cap0, cur0,
        cfg->num_experts * h, 0.0f, 0.1f, &ld->router_w_off);
    ok = ok && write_synth_exl3(rng, slab0, cap0, cur0, 0u,
        cfg->shared_inter, h, spine_bits2, &ld->shared_gate);
    ok = ok && write_synth_exl3(rng, slab0, cap0, cur0, 0u,
        cfg->shared_inter, h, spine_bits2, &ld->shared_up);
    ok = ok && write_synth_exl3(rng, slab0, cap0, cur0, 0u,
        h, cfg->shared_inter, spine_bits2, &ld->shared_down);
    if (!ok) { return false; }
    u8 *ebuf = (slab1 != nullptr) ? slab1 : slab0;
    const u64 ecap = (slab1 != nullptr) ? cap1 : cap0;
    u64 *ecur = (slab1 != nullptr) ? cur1 : cur0;
    const u32 esid = (slab1 != nullptr) ? 1u : 0u;
    HL_ASSERT(ebuf != nullptr);
    return build_layer_experts(rng, cfg, expert_bits2, esid, ebuf, ecap, ecur, ld);
}

static bool build_layer_attn(
    Prng *rng,
    const htp_model_cfg *cfg,
    u32 bits2,
    u8 *slab_buf,
    u64 slab_cap,
    u64 *cursor,
    htp_layer_desc *ld
) noexcept {
    HL_ASSERT(rng != nullptr && cfg != nullptr && ld != nullptr);
    const u32 h = cfg->hidden_size;
    if (ld->layer_type == HTP_LAYER_GDN) {
        const u32 kd = cfg->gdn_k_heads * cfg->gdn_head_dim;
        const u32 vd = cfg->gdn_v_heads * cfg->gdn_head_dim;
        const u32 cd = 2u * kd + vd;
        bool ok = write_synth_exl3(rng, slab_buf, slab_cap, cursor, 0u,
            2u * kd + 2u * vd, h, bits2, &ld->proj0);
        ok = ok && write_synth_exl3(rng, slab_buf, slab_cap, cursor, 0u,
            h, vd, bits2, &ld->out_proj);
        ok = ok && write_synth_f32(rng, slab_buf, slab_cap, cursor,
            2u * cfg->gdn_v_heads * h, 0.0f, 0.08f, &ld->gdn_ab_off);
        ok = ok && write_synth_f32(rng, slab_buf, slab_cap, cursor,
            cd * cfg->gdn_conv_kernel, 0.1f, 0.15f, &ld->gdn_conv_w_off);
        ok = ok && write_synth_f32(rng, slab_buf, slab_cap, cursor,
            cfg->gdn_v_heads, -0.5f, 0.4f, &ld->gdn_alog_off);
        ok = ok && write_synth_f32(rng, slab_buf, slab_cap, cursor,
            cfg->gdn_v_heads, 0.0f, 0.3f, &ld->gdn_dt_bias_off);
        ok = ok && write_synth_f32(rng, slab_buf, slab_cap, cursor,
            cfg->gdn_head_dim, 1.0f, 0.05f, &ld->gdn_out_norm_off);
        HL_ASSERT(cd > 0u);
        return ok;
    }
    const u32 qd = cfg->qsa_heads * cfg->qsa_head_dim;
    const u32 kvd = cfg->qsa_kv_heads * cfg->qsa_head_dim;
    bool ok = write_synth_exl3(rng, slab_buf, slab_cap, cursor, 0u,
        2u * qd, h, bits2, &ld->proj0);
    ok = ok && write_synth_exl3(rng, slab_buf, slab_cap, cursor, 0u,
        2u * kvd, h, bits2, &ld->proj1);
    ok = ok && write_synth_exl3(rng, slab_buf, slab_cap, cursor, 0u,
        h, qd, bits2, &ld->out_proj);
    ok = ok && write_synth_f32(rng, slab_buf, slab_cap, cursor,
        cfg->qsa_head_dim, 1.0f, 0.05f, &ld->qsa_qnorm_off);
    ok = ok && write_synth_f32(rng, slab_buf, slab_cap, cursor,
        cfg->qsa_head_dim, 1.0f, 0.05f, &ld->qsa_knorm_off);
    HL_ASSERT(qd > 0u);
    return ok;
}

Status qwen4_build_synthetic_weights_ex(
    htp_model_cfg *cfg,
    htp_layer_desc *layers_out,
    u32 spine_bits2,
    u32 expert_bits2,
    u64 seed,
    u8 *slab0_buf,
    u64 slab0_cap,
    u8 *slab1_buf,
    u64 slab1_cap,
    u64 *slab0_used_out,
    u64 *slab1_used_out
) noexcept {
    if (cfg == nullptr || layers_out == nullptr || slab0_buf == nullptr ||
        slab0_used_out == nullptr || !exl3_valid_bits2(spine_bits2) ||
        !exl3_valid_bits2(expert_bits2)) {
        return STATUS_INVALID_ARG;
    }
    if (slab1_buf != nullptr && (slab1_cap == 0ULL || slab1_used_out == nullptr)) {
        return STATUS_INVALID_ARG;
    }
    cfg->num_slabs = (slab1_buf != nullptr) ? 2u : 1u;
    cfg->embed_slab_idx = 0u;
    Prng rng = {};
    prng_init(&rng, seed);
    u64 cur0 = 0ULL, cur1 = 0ULL;
    const u64 emb_elems = static_cast<u64>(cfg->vocab_size) * cfg->hidden_size;
    if (!write_synth_f32(&rng, slab0_buf, slab0_cap, &cur0,
            static_cast<u32>(emb_elems), 0.0f, 0.25f, &cfg->embed_off) ||
        !write_synth_f32(&rng, slab0_buf, slab0_cap, &cur0,
            cfg->hidden_size, 1.0f, 0.05f, &cfg->final_norm_off) ||
        !write_synth_exl3(&rng, slab0_buf, slab0_cap, &cur0, 0u,
            cfg->vocab_size, cfg->hidden_size, spine_bits2, &cfg->lm_head)) {
        return STATUS_ARENA_EXHAUSTED;
    }
    u32 gdn_idx = 0u, qsa_idx = 0u;
    for (u32 li = 0u; li < cfg->num_layers; ++li) {
        htp_layer_desc *ld = &layers_out[li];
        std::memset(ld, 0, sizeof(*ld));
        const bool is_qsa = ((li % 4u) == 3u) && (qsa_idx < cfg->qsa_layers);
        ld->layer_type = is_qsa ? HTP_LAYER_QSA : HTP_LAYER_GDN;
        ld->layer_idx = li;
        ld->type_idx = is_qsa ? (qsa_idx++) : (gdn_idx++);
        if (!build_layer_attn(&rng, cfg, spine_bits2, slab0_buf, slab0_cap, &cur0, ld) ||
            !build_layer_common(&rng, cfg, spine_bits2, expert_bits2,
                slab0_buf, slab0_cap, &cur0, slab1_buf, slab1_cap, &cur1, ld)) {
            return STATUS_ARENA_EXHAUSTED;
        }
    }
    *slab0_used_out = htp_align_up_u64(cur0, 4096ULL);
    if (slab1_used_out != nullptr) {
        *slab1_used_out = (slab1_buf != nullptr) ? htp_align_up_u64(cur1, 4096ULL) : 0ULL;
    }
    HL_ASSERT(*slab0_used_out <= slab0_cap);
    return STATUS_OK;
}

Status qwen4_build_synthetic_weights(
    htp_model_cfg *cfg,
    htp_layer_desc *layers_out,
    u32 bits2,
    u64 seed,
    u8 *slab_buf,
    u64 slab_cap,
    u64 *slab_used_out
) noexcept {
    HL_ASSERT(cfg != nullptr || slab_used_out != nullptr);
    HL_ASSERT(exl3_valid_bits2(bits2) || cfg == nullptr);
    return qwen4_build_synthetic_weights_ex(
        cfg, layers_out, bits2, bits2, seed, slab_buf, slab_cap, nullptr, 0ULL,
        slab_used_out, nullptr
    );
}

static bool write_synth_f16(
    Prng *rng,
    u8 *slab_buf,
    u64 slab_cap,
    u64 *cursor,
    u32 count,
    f32 base_v,
    f32 amp_v,
    u64 *off_out
) noexcept {
    HL_ASSERT(rng != nullptr && slab_buf != nullptr && off_out != nullptr);
    const u64 bytes = static_cast<u64>(count) * sizeof(u16);
    if (!alloc_slab_region(slab_buf, slab_cap, cursor, bytes, off_out)) { return false; }
    auto *dst = reinterpret_cast<u16 *>(slab_buf + *off_out);
    for (u32 i = 0u; i < count; ++i) {
        const i32 s = static_cast<i32>(prng_u64(rng) & 0xFFu) - 128;
        dst[i] = htp_f32_to_f16_pure(base_v + (static_cast<f32>(s) / 128.0f) * amp_v);
    }
    HL_ASSERT(bytes > 0ULL);
    return true;
}

static bool write_synth_hc(
    Prng *rng,
    const htp_model_cfg *cfg,
    bool use_combine,
    u8 *slab,
    u64 cap,
    u64 *cur,
    htp_hc_desc *hc
) noexcept {
    HL_ASSERT(rng != nullptr && cfg != nullptr && hc != nullptr);
    const u32 hcm = cfg->hc_mult, h = cfg->hidden_size, lr = cfg->hc_lowrank, hc_dim = hcm * h;
    std::memset(hc, 0, sizeof(*hc));
    bool ok = write_synth_f32(rng, slab, cap, cur, hc_dim, 1.0f, 0.05f, &hc->norm_off);
    ok = ok && write_synth_f16(rng, slab, cap, cur, lr * hc_dim, 0.0f, 0.06f, &hc->down_off);
    ok = ok && write_synth_f16(rng, slab, cap, cur, hc_dim * lr, 0.0f, 0.06f, &hc->up_off);
    if (use_combine) {
        ok = ok && write_synth_f16(rng, slab, cap, cur, hcm * hc_dim, 0.0f, 0.05f, &hc->inject_off);
    }
    HL_ASSERT(hc_dim > 0u);
    return ok;
}

static bool write_real_mini_layer(
    Prng *rng,
    const htp_model_cfg *cfg,
    u8 *s0,
    u64 c0,
    u64 *u0,
    u8 *s1,
    u64 c1,
    u64 *u1,
    htp_layer_desc *ld
) noexcept {
    HL_ASSERT(rng != nullptr && cfg != nullptr && ld != nullptr);
    const u32 h = cfg->hidden_size;
    HL_ASSERT(h > 0u && (h % 64u) == 0u);
    bool ok = write_synth_hc(rng, cfg, true, s0, c0, u0, &ld->attn_hc) &&
        write_synth_hc(rng, cfg, true, s0, c0, u0, &ld->mlp_hc);
    if (ld->layer_type == HTP_LAYER_GDN) {
        const u32 kd = cfg->gdn_k_heads * cfg->gdn_head_dim;
        const u32 vd = cfg->gdn_v_heads * cfg->gdn_head_dim, cd = 2u * kd + vd;
        ok = ok && write_synth_exl3(rng, s0, c0, u0, 0u, cd, h, 10u, &ld->proj0) &&
            write_synth_exl3(rng, s0, c0, u0, 0u, vd, h, 10u, &ld->proj1) &&
            write_synth_exl3(rng, s0, c0, u0, 0u, h, vd, 10u, &ld->out_proj) &&
            write_synth_f16(rng, s0, c0, u0, 2u * cfg->gdn_v_heads * h,
                0.0f, 0.08f, &ld->gdn_ab_off) &&
            write_synth_f32(rng, s0, c0, u0, cd * cfg->gdn_conv_kernel,
                0.1f, 0.15f, &ld->gdn_conv_w_off) &&
            write_synth_f32(rng, s0, c0, u0, cfg->gdn_v_heads, -0.5f, 0.4f, &ld->gdn_alog_off) &&
            write_synth_f32(rng, s0, c0, u0, cfg->gdn_v_heads, 0.0f, 0.3f, &ld->gdn_dt_bias_off) &&
            write_synth_f32(
                rng, s0, c0, u0, cfg->gdn_head_dim, 1.0f, 0.05f, &ld->gdn_out_norm_off);
    } else {
        const u32 qd = cfg->qsa_heads * cfg->qsa_head_dim;
        const u32 kvd = cfg->qsa_kv_heads * cfg->qsa_head_dim, hd = cfg->qsa_head_dim;
        ok = ok && write_synth_exl3(rng, s0, c0, u0, 0u, 2u * qd, h, 10u, &ld->proj0) &&
            write_synth_exl3(rng, s0, c0, u0, 0u, kvd, h, 10u, &ld->proj1) &&
            write_synth_exl3(rng, s0, c0, u0, 0u, kvd, h, 10u, &ld->proj2) &&
            write_synth_exl3(rng, s0, c0, u0, 0u, h, qd, 10u, &ld->out_proj) &&
            write_synth_exl3(rng, s0, c0, u0, 0u,
                (cfg->idx_heads + 1u) * cfg->idx_head_dim, h, 12u, &ld->idx_proj) &&
            write_synth_f32(rng, s0, c0, u0, hd, 1.0f, 0.05f, &ld->qsa_qnorm_off) &&
            write_synth_f32(rng, s0, c0, u0, hd, 1.0f, 0.05f, &ld->qsa_knorm_off) &&
            write_synth_f32(rng, s0, c0, u0, cfg->idx_head_dim, 1.0f, 0.05f, &ld->idx_qnorm_off) &&
            write_synth_f32(rng, s0, c0, u0, cfg->idx_head_dim, 1.0f, 0.05f, &ld->idx_knorm_off) &&
            write_synth_f32(rng, s0, c0, u0, 2u * hd, 1.0f, 0.0f, &ld->qsa_k_cal_off);
        if (ok) {
            auto *kc = reinterpret_cast<f32 *>(s0 + ld->qsa_k_cal_off);
            for (u32 d = 0u; d < hd; ++d) {
                const f32 sc = 0.8f + 0.4f * (static_cast<f32>(d & 15u) / 15.0f);
                kc[d] = sc;
                kc[hd + d] = 1.0f / sc;
            }
        }
    }
    ok = ok &&
        write_synth_f16(rng, s0, c0, u0, cfg->num_experts * h, 0.0f, 0.1f, &ld->router_w_off) &&
        write_synth_f16(rng, s0, c0, u0, h, 0.0f, 0.1f, &ld->shared_gate_w_off) &&
        write_synth_exl3(rng, s0, c0, u0, 0u, cfg->shared_inter, h, 10u, &ld->shared_gate) &&
        write_synth_exl3(rng, s0, c0, u0, 0u, cfg->shared_inter, h, 10u, &ld->shared_up) &&
        write_synth_exl3(rng, s0, c0, u0, 0u, h, cfg->shared_inter, 10u, &ld->shared_down);
    u8 *eb = (s1 != nullptr) ? s1 : s0;
    const u64 ec = (s1 != nullptr) ? c1 : c0;
    u64 *eu = (s1 != nullptr) ? u1 : u0;
    return ok && build_layer_experts(rng, cfg, 8u, (s1 != nullptr) ? 1u : 0u, eb, ec, eu, ld);
}

Status qwen4_build_real_mini_weights(
    htp_model_cfg *cfg,
    htp_layer_desc *layers_out,
    u64 seed,
    u8 *slab0_buf,
    u64 slab0_cap,
    u8 *slab1_buf,
    u64 slab1_cap,
    u64 *slab0_used_out,
    u64 *slab1_used_out
) noexcept {
    if (cfg == nullptr || layers_out == nullptr || slab0_buf == nullptr ||
        slab0_used_out == nullptr) {
        return STATUS_INVALID_ARG;
    }
    cfg->num_slabs = (slab1_buf != nullptr) ? 2u : 1u;
    cfg->embed_slab_idx = 0u;
    cfg->final_hc_slab = 0u;
    cfg->ple.slab_idx = 0u;
    Prng rng = {};
    prng_init(&rng, seed);
    u64 cur0 = 0ULL, cur1 = 0ULL;
    const u32 h = cfg->hidden_size, hcm = cfg->hc_mult, hc_dim = hcm * h;
    bool ok = write_synth_f32(&rng, slab0_buf, slab0_cap, &cur0,
            cfg->vocab_size * h, 0.0f, 0.25f, &cfg->embed_off) &&
        write_synth_hc(&rng, cfg, false, slab0_buf, slab0_cap, &cur0, &cfg->final_hc) &&
        write_synth_exl3(&rng, slab0_buf, slab0_cap, &cur0, 0u,
            cfg->vocab_size, h, 12u, &cfg->lm_head) &&
        write_synth_f16(&rng, slab0_buf, slab0_cap, &cur0, hc_dim * h,
            0.0f, 0.06f, &cfg->ple.key_proj_off) &&
        write_synth_f16(&rng, slab0_buf, slab0_cap, &cur0, h * h,
            0.0f, 0.06f, &cfg->ple.value_proj_off) &&
        write_synth_f32(&rng, slab0_buf, slab0_cap, &cur0, hc_dim,
            1.0f, 0.05f, &cfg->ple.norm_key_off) &&
        write_synth_f32(&rng, slab0_buf, slab0_cap, &cur0, hc_dim,
            1.0f, 0.05f, &cfg->ple.norm_query_off) &&
        write_synth_f32(&rng, slab0_buf, slab0_cap, &cur0, hc_dim,
            1.0f, 0.05f, &cfg->ple.norm_conv_off) &&
        write_synth_f32(&rng, slab0_buf, slab0_cap, &cur0,
            hc_dim * cfg->ple.conv_kernel, 0.1f, 0.15f, &cfg->ple.conv_w_off);
    u32 gi = 0u, qi = 0u;
    for (u32 li = 0u; ok && li < cfg->num_layers; ++li) {
        htp_layer_desc *ld = &layers_out[li];
        std::memset(ld, 0, sizeof(*ld));
        const bool is_qsa = ((li % 4u) == 3u) && (qi < cfg->qsa_layers);
        ld->layer_type = is_qsa ? HTP_LAYER_QSA : HTP_LAYER_GDN;
        ld->layer_idx = li;
        ld->type_idx = is_qsa ? (qi++) : (gi++);
        ok = write_real_mini_layer(&rng, cfg, slab0_buf, slab0_cap, &cur0,
            slab1_buf, slab1_cap, &cur1, ld);
    }
    if (!ok) { return STATUS_ARENA_EXHAUSTED; }
    *slab0_used_out = htp_align_up_u64(cur0, 4096ULL);
    if (slab1_used_out != nullptr) {
        *slab1_used_out = (slab1_buf != nullptr) ? htp_align_up_u64(cur1, 4096ULL) : 0ULL;
    }
    HL_ASSERT(*slab0_used_out <= slab0_cap);
    return STATUS_OK;
}

static bool hlx_name_eq(const char *s, u32 slen, const char *lit) noexcept {
    HL_ASSERT(s != nullptr && lit != nullptr);
    const u32 llen = static_cast<u32>(std::strlen(lit));
    HL_ASSERT(llen > 0u);
    return slen == llen && std::memcmp(s, lit, llen) == 0;
}

static u32 hlx_parse_u32_prefix(const char *s, u32 len, u32 *consumed) noexcept {
    HL_ASSERT(s != nullptr && consumed != nullptr);
    u32 i = 0u, v = 0u;
    while (i < len && s[i] >= '0' && s[i] <= '9') {
        v = v * 10u + static_cast<u32>(s[i] - '0');
        ++i;
    }
    *consumed = i;
    HL_ASSERT(i <= len);
    return v;
}

static bool hlx_split_layer_name(
    const char *name,
    u32 len,
    u32 *layer_idx,
    const char **rest_out,
    u32 *rest_len_out
) noexcept {
    HL_ASSERT(name != nullptr && layer_idx != nullptr && rest_out != nullptr);
    u32 p = 0u;
    if (len > 13u && std::memcmp(name, "model.layers.", 13u) == 0) { p = 13u; }
    else if (len > 7u && std::memcmp(name, "layers.", 7u) == 0) { p = 7u; }
    else { return false; }
    u32 dlen = 0u;
    const u32 li = hlx_parse_u32_prefix(name + p, len - p, &dlen);
    if (dlen == 0u || p + dlen + 1u >= len || name[p + dlen] != '.') { return false; }
    *layer_idx = li;
    *rest_out = name + p + dlen + 1u;
    *rest_len_out = len - (p + dlen + 1u);
    HL_ASSERT(*rest_len_out > 0u);
    return true;
}

static Status hlx_copy_exl3_to_desc(
    const u8 *hlx_bytes,
    const HlxLayerEntry *e,
    u32 slab_idx,
    u8 *dst_slab,
    u64 dst_cap,
    u64 *dst_used,
    htp_exl3_desc *desc
) noexcept {
    HL_ASSERT(hlx_bytes != nullptr && e != nullptr && dst_slab != nullptr && desc != nullptr);
    if (e->expert_count != 1u || e->rows_n != desc->rows_n || e->cols_k != desc->cols_k) {
        return STATUS_SHAPE_MISMATCH;
    }
    u64 wb = 0ULL, su_r = 0ULL, sv_r = 0ULL, tot = 0ULL;
    htp_exl3_tensor_suboffsets(e->rows_n, e->cols_k, e->bits2, 0u, &wb, &su_r, &sv_r, &tot);
    u64 base_off = 0ULL;
    if (!alloc_slab_region(dst_slab, dst_cap, dst_used, tot, &base_off)) {
        return STATUS_ARENA_EXHAUSTED;
    }
    std::memcpy(dst_slab + base_off, hlx_bytes + e->htp_offset, e->htp_bytes);
    const Status s0 = hlx_load_scales_f32(hlx_bytes + e->suh_offset, e->cols_k, e->scale_dtype,
        reinterpret_cast<f32 *>(dst_slab + base_off + su_r));
    const Status s1 = hlx_load_scales_f32(hlx_bytes + e->svh_offset, e->rows_n, e->scale_dtype,
        reinterpret_cast<f32 *>(dst_slab + base_off + sv_r));
    if (s0 != STATUS_OK || s1 != STATUS_OK) { return STATUS_FORMAT_ERROR; }
    *desc = {slab_idx, e->rows_n, e->cols_k, e->bits2, 0u, 0u,
        base_off, base_off + su_r, base_off + sv_r};
    HL_ASSERT(wb == e->htp_bytes);
    HL_ASSERT(desc->bits2 == e->bits2 && desc->slab_idx == slab_idx);
    return STATUS_OK;
}

static Status hlx_overlay_expert_entry(
    const u8 *hlx_bytes,
    const HlxLayerEntry *e,
    u32 exp_idx,
    u32 kind,
    const htp_model_cfg *cfg,
    const htp_layer_desc *ld,
    u8 *exp_slab,
    u64 exp_cap,
    bool *copied_out
) noexcept {
    HL_ASSERT(hlx_bytes != nullptr && e != nullptr && cfg != nullptr && copied_out != nullptr);
    const u32 rows_n = (kind == 2u) ? cfg->hidden_size : cfg->moe_inter;
    const u32 cols_k = (kind == 2u) ? cfg->moe_inter : cfg->hidden_size;
    if (e->bits2 != ld->expert_bits2 || e->rows_n != rows_n || e->cols_k != cols_k) {
        return STATUS_OK;
    }
    const bool stacked = (exp_idx == 0xFFFFFFFFu && e->expert_count == cfg->num_experts);
    if (!stacked && (e->expert_count != 1u || exp_idx >= cfg->num_experts)) {
        return STATUS_OK;
    }
    const u64 rel = (kind == 0u) ? ld->expert_gate_rel
        : ((kind == 1u) ? ld->expert_up_rel : ld->expert_down_rel);
    u64 wb = 0ULL, su_r = 0ULL, sv_r = 0ULL, tot = 0ULL;
    htp_exl3_tensor_suboffsets(rows_n, cols_k, e->bits2, 0u, &wb, &su_r, &sv_r, &tot);
    const u64 sb = (e->scale_dtype == ST_DTYPE_F32) ? 4ULL : 2ULL;
    const u32 cnt = stacked ? cfg->num_experts : 1u;
    for (u32 i = 0u; i < cnt; ++i) {
        const u32 dst_e = stacked ? i : exp_idx;
        const u64 eo = ld->expert_base_off +
            static_cast<u64>(dst_e) * ld->expert_stride_bytes;
        const u64 off = eo + rel;
        if (off + tot > exp_cap) { return STATUS_ARENA_EXHAUSTED; }
        std::memcpy(exp_slab + off, hlx_bytes + e->htp_offset + static_cast<u64>(i) * wb, wb);
        (void) hlx_load_scales_f32(
            hlx_bytes + e->suh_offset + static_cast<u64>(i) * cols_k * sb, cols_k, e->scale_dtype,
            reinterpret_cast<f32 *>(exp_slab + off + su_r));
        (void) hlx_load_scales_f32(
            hlx_bytes + e->svh_offset + static_cast<u64>(i) * rows_n * sb, rows_n, e->scale_dtype,
            reinterpret_cast<f32 *>(exp_slab + off + sv_r));
    }
    *copied_out = true;
    HL_ASSERT(wb > 0ULL);
    return STATUS_OK;
}

static htp_exl3_desc *hlx_match_layer_single_target(
    htp_layer_desc *ld,
    const char *r,
    u32 rlen
) noexcept {
    HL_ASSERT(ld != nullptr && r != nullptr);
    if (hlx_name_eq(r, rlen, "linear_attn.in_proj_qkvz") ||
        hlx_name_eq(r, rlen, "self_attn.q_proj") || hlx_name_eq(r, rlen, "proj0")) {
        return &ld->proj0;
    }
    if (hlx_name_eq(r, rlen, "self_attn.kv_proj") || hlx_name_eq(r, rlen, "proj1")) {
        return (ld->layer_type == HTP_LAYER_QSA) ? &ld->proj1 : nullptr;
    }
    if (hlx_name_eq(r, rlen, "linear_attn.out_proj") ||
        hlx_name_eq(r, rlen, "self_attn.o_proj") || hlx_name_eq(r, rlen, "out_proj")) {
        return &ld->out_proj;
    }
    if (hlx_name_eq(r, rlen, "mlp.shared_expert.gate_proj") ||
        hlx_name_eq(r, rlen, "shared_gate")) {
        return &ld->shared_gate;
    }
    if (hlx_name_eq(r, rlen, "mlp.shared_expert.up_proj") || hlx_name_eq(r, rlen, "shared_up")) {
        return &ld->shared_up;
    }
    if (hlx_name_eq(r, rlen, "mlp.shared_expert.down_proj") ||
        hlx_name_eq(r, rlen, "shared_down")) {
        return &ld->shared_down;
    }
    HL_ASSERT(rlen > 0u);
    return nullptr;
}

static bool hlx_parse_expert_subpath(
    const char *r,
    u32 rlen,
    u32 *exp_idx_out,
    u32 *kind_out
) noexcept {
    HL_ASSERT(r != nullptr && exp_idx_out != nullptr && kind_out != nullptr);
    if (rlen <= 12u || std::memcmp(r, "mlp.experts.", 12u) != 0) { return false; }
    u32 pos = 12u, exp_idx = 0xFFFFFFFFu;
    if (r[pos] >= '0' && r[pos] <= '9') {
        u32 dlen = 0u;
        exp_idx = hlx_parse_u32_prefix(r + pos, rlen - pos, &dlen);
        if (dlen == 0u || pos + dlen + 1u >= rlen || r[pos + dlen] != '.') { return false; }
        pos += dlen + 1u;
    }
    const char *kstr = r + pos;
    const u32 klen = rlen - pos;
    if (hlx_name_eq(kstr, klen, "gate_proj")) { *kind_out = 0u; }
    else if (hlx_name_eq(kstr, klen, "up_proj")) { *kind_out = 1u; }
    else if (hlx_name_eq(kstr, klen, "down_proj")) { *kind_out = 2u; }
    else { return false; }
    *exp_idx_out = exp_idx;
    HL_ASSERT(*kind_out <= 2u);
    return true;
}

Status qwen4_overlay_hlx_weights(
    htp_model_cfg *cfg,
    htp_layer_desc *layers,
    const u8 *hlx_bytes,
    u64 hlx_size,
    u8 *slab0_buf,
    u64 slab0_cap,
    u64 *slab0_used,
    u8 *slab1_buf,
    u64 slab1_cap,
    u64 *slab1_used,
    u32 *matched_out
) noexcept {
    if (cfg == nullptr || layers == nullptr || hlx_bytes == nullptr ||
        slab0_buf == nullptr || slab0_used == nullptr || matched_out == nullptr) {
        return STATUS_INVALID_ARG;
    }
    HlxFileHeader hdr = {};
    const HlxLayerEntry *entries = nullptr;
    const Status vs = hlx_validate_buffer(hlx_bytes, hlx_size, true, &hdr, &entries);
    if (vs != STATUS_OK) { return vs; }
    u32 matched = 0u;
    for (u32 i = 0u; i < hdr.layer_count; ++i) {
        const HlxLayerEntry &e = entries[i];
        const char *name = reinterpret_cast<const char *>(
            hlx_bytes + hdr.name_table_offset + e.name_offset);
        if (hlx_name_eq(name, e.name_len, "lm_head")) {
            if (e.expert_count == 1u && e.rows_n == cfg->lm_head.rows_n &&
                e.cols_k == cfg->lm_head.cols_k) {
                const Status cs = hlx_copy_exl3_to_desc(
                    hlx_bytes, &e, 0u, slab0_buf, slab0_cap, slab0_used, &cfg->lm_head);
                if (cs != STATUS_OK) { return cs; }
                ++matched;
            }
            continue;
        }
        u32 li = 0u, rlen = 0u, exp_idx = 0u, kind = 0u;
        const char *rest = nullptr;
        if (!hlx_split_layer_name(name, e.name_len, &li, &rest, &rlen) ||
            li >= cfg->num_layers) {
            continue;
        }
        htp_exl3_desc *tgt = hlx_match_layer_single_target(&layers[li], rest, rlen);
        if (tgt != nullptr) {
            if (e.expert_count == 1u && e.rows_n == tgt->rows_n && e.cols_k == tgt->cols_k) {
                const Status cs = hlx_copy_exl3_to_desc(
                    hlx_bytes, &e, 0u, slab0_buf, slab0_cap, slab0_used, tgt);
                if (cs != STATUS_OK) { return cs; }
                ++matched;
            }
            continue;
        }
        if (hlx_parse_expert_subpath(rest, rlen, &exp_idx, &kind)) {
            const bool use1 = (layers[li].expert_slab_idx == 1u && slab1_buf != nullptr);
            u8 *ebuf = use1 ? slab1_buf : slab0_buf;
            const u64 ecap = use1 ? slab1_cap : slab0_cap;
            bool copied = false;
            const Status es = hlx_overlay_expert_entry(
                hlx_bytes, &e, exp_idx, kind, cfg, &layers[li], ebuf, ecap, &copied);
            if (es != STATUS_OK) { return es; }
            if (copied) { ++matched; }
        }
    }
    const u64 a0 = htp_align_up_u64(*slab0_used, 4096ULL);
    if (a0 <= slab0_cap) { *slab0_used = a0; }
    if (slab1_used != nullptr && slab1_buf != nullptr && *slab1_used <= slab1_cap) {
        const u64 a1 = htp_align_up_u64(*slab1_used, 4096ULL);
        if (a1 <= slab1_cap) { *slab1_used = a1; }
    }
    *matched_out = matched;
    HL_ASSERT(*slab0_used <= slab0_cap);
    HL_ASSERT(cfg->num_slabs >= 1u);
    return STATUS_OK;
}

static void ref_rmsnorm(const f32 *x, const f32 *w, u32 n, f32 eps, f32 *out) noexcept {
    HL_ASSERT(x != nullptr && w != nullptr && out != nullptr && n > 0u);
    f32 sq = 0.0f;
    for (u32 i = 0u; i < n; ++i) { sq += x[i] * x[i]; }
    const f32 inv = htp_rsqrtf_pure(sq / static_cast<f32>(n) + eps);
    for (u32 i = 0u; i < n; ++i) { out[i] = (x[i] * inv) * w[i]; }
    HL_ASSERT(inv >= 0.0f);
}

static void ref_f32_gemv(const f32 *w, const f32 *x, u32 rows, u32 cols, f32 *out) noexcept {
    HL_ASSERT(w != nullptr && x != nullptr && out != nullptr && rows > 0u);
    for (u32 r = 0u; r < rows; ++r) {
        f32 acc = 0.0f;
        const f32 *wr = w + static_cast<u64>(r) * cols;
        for (u32 k = 0u; k < cols; ++k) { acc += wr[k] * x[k]; }
        out[r] = acc;
    }
    HL_ASSERT(cols > 0u);
}

static void ref_dense_gemv(
    const htp_model_cfg *cfg,
    const u8 *w,
    const f32 *x,
    u32 rows,
    u32 cols,
    f32 *out
) noexcept {
    HL_ASSERT(cfg != nullptr && w != nullptr && x != nullptr && out != nullptr && rows > 0u);
    if ((cfg->flags & HTP_MODEL_FLAG_FP16_DENSE) == 0u) {
        ref_f32_gemv(reinterpret_cast<const f32 *>(w), x, rows, cols, out);
        return;
    }
    const auto *w16 = reinterpret_cast<const u16 *>(w);
    for (u32 r = 0u; r < rows; ++r) {
        f32 acc = 0.0f;
        const u16 *wr = w16 + static_cast<u64>(r) * cols;
        for (u32 k = 0u; k < cols; ++k) {
            const f32 xh = htp_f16_to_f32_pure(htp_f32_to_f16_pure(x[k]));
            acc += htp_f16_to_f32_pure(wr[k]) * xh;
        }
        out[r] = acc;
    }
    HL_ASSERT(cols > 0u);
}

static void ref_hc_mix(
    const htp_model_cfg *cfg,
    const u8 *base,
    const htp_hc_desc *hc,
    const f32 *x_streams,
    bool use_combine,
    Arena *scratch,
    f32 *mixed_out,
    f32 *post_out
) noexcept {
    HL_ASSERT(cfg != nullptr && base != nullptr && hc != nullptr && x_streams != nullptr);
    const u32 hcm = cfg->hc_mult, h = cfg->hidden_size, lr = cfg->hc_lowrank, hc_dim = hcm * h;
    const f32 eps = htp_f32_from_bits(cfg->rms_eps_bits), inv_hc = 1.0f / static_cast<f32>(hcm);
    const u64 mark = scratch->offset_bytes;
    auto *normed = static_cast<f32 *>(arena_alloc_aligned(scratch, hc_dim * 4ULL, 128u));
    auto *t = static_cast<f32 *>(arena_alloc_aligned(scratch, lr * 4ULL, 128u));
    auto *w = static_cast<f32 *>(arena_alloc_aligned(scratch, hc_dim * 4ULL, 128u));
    const auto *nw = reinterpret_cast<const f32 *>(base + hc->norm_off);
    for (u32 s = 0u; s < hcm; ++s) {
        ref_rmsnorm(x_streams + s * h, nw + s * h, h, eps, normed + s * h);
    }
    ref_dense_gemv(cfg, base + hc->down_off, normed, lr, hc_dim, t);
    for (u32 r = 0u; r < lr; ++r) { t[r] = htp_siluf_pure(t[r] * inv_hc); }
    ref_dense_gemv(cfg, base + hc->up_off, t, hc_dim, lr, w);
    for (u32 d = 0u; d < h; ++d) {
        f32 acc = 0.0f;
        for (u32 s = 0u; s < hcm; ++s) {
            acc += htp_sigmoidf_pure(w[s * h + d]) * normed[s * h + d];
        }
        mixed_out[d] = acc * inv_hc;
    }
    if (use_combine && hc->inject_off != 0ULL && post_out != nullptr) {
        ref_dense_gemv(cfg, base + hc->inject_off, normed, hcm, hc_dim, post_out);
        for (u32 s = 0u; s < hcm; ++s) {
            post_out[s] = 2.0f * htp_sigmoidf_pure(post_out[s] * inv_hc);
        }
    }
    scratch->offset_bytes = mark;
    HL_ASSERT(lr > 0u);
}

static void ref_ple_layer(
    const htp_model_cfg *cfg,
    const u8 *const *slabs,
    u32 num_slabs,
    u8 *state,
    const htp_state_layout *lay,
    u32 pos,
    Arena *scratch,
    f32 *x_streams
) noexcept {
    HL_ASSERT(cfg != nullptr && slabs != nullptr && x_streams != nullptr);
    const htp_ple_desc *ple = &cfg->ple;
    if (ple->enabled == 0u || ple->slab_idx >= num_slabs) { return; }
    const u8 *base = slabs[ple->slab_idx];
    const u32 hcm = cfg->hc_mult, h = cfg->hidden_size, hc_dim = hcm * h;
    const f32 eps = htp_f32_from_bits(cfg->rms_eps_bits);
    const f32 gscl = htp_rsqrtf_pure(static_cast<f32>(h));
    const u64 mark = scratch->offset_bytes;
    auto *key = static_cast<f32 *>(arena_alloc_aligned(scratch, hc_dim * 4ULL, 128u));
    auto *val = static_cast<f32 *>(arena_alloc_aligned(scratch, h * 4ULL, 128u));
    auto *nk = static_cast<f32 *>(arena_alloc_aligned(scratch, h * 4ULL, 128u));
    auto *nq = static_cast<f32 *>(arena_alloc_aligned(scratch, h * 4ULL, 128u));
    auto *nc = static_cast<f32 *>(arena_alloc_aligned(scratch, hc_dim * 4ULL, 128u));
    const auto *ple_emb = reinterpret_cast<const f32 *>(state + lay->ple_emb_off);
    ref_dense_gemv(cfg, base + ple->key_proj_off, ple_emb, hc_dim, h, key);
    ref_dense_gemv(cfg, base + ple->value_proj_off, ple_emb, h, h, val);
    for (u32 s = 0u; s < hcm; ++s) {
        const auto *kn = reinterpret_cast<const f32 *>(base + ple->norm_key_off) + s * h;
        const auto *qn = reinterpret_cast<const f32 *>(base + ple->norm_query_off) + s * h;
        ref_rmsnorm(key + s * h, kn, h, eps, nk);
        ref_rmsnorm(x_streams + s * h, qn, h, eps, nq);
        f32 dot = 0.0f;
        for (u32 d = 0u; d < h; ++d) { dot += nq[d] * nk[d]; }
        const f32 gs = dot * gscl, ax = htp_fabsf_pure(gs);
        const f32 sq = htp_sqrtf_pure((ax > 1e-6f) ? ax : 1e-6f);
        const f32 gv = htp_sigmoidf_pure((gs > 0.0f) ? sq : ((gs < 0.0f) ? -sq : 0.0f));
        for (u32 d = 0u; d < h; ++d) { key[s * h + d] = gv * val[d]; }
    }
    if (ple->conv_kernel == 4u) {
        for (u32 s = 0u; s < hcm; ++s) {
            ref_rmsnorm(key + s * h,
                reinterpret_cast<const f32 *>(base + ple->norm_conv_off) + s * h,
                h, eps, nc + s * h);
        }
        const u32 st_len = 3u * ple->conv_dilation, dil = ple->conv_dilation;
        auto *ring = reinterpret_cast<f32 *>(state + lay->ple_conv_off);
        const auto *cw = reinterpret_cast<const f32 *>(base + ple->conv_w_off);
        const i32 cp = static_cast<i32>(pos), d3 = static_cast<i32>(dil);
        const f32 *h0 = (cp >= 3 * d3) ? (ring + ((pos - 3u * dil) % st_len) * hc_dim) : nullptr;
        const f32 *h1 = (cp >= 2 * d3) ? (ring + ((pos - 2u * dil) % st_len) * hc_dim) : nullptr;
        const f32 *h2 = (cp >= d3) ? (ring + ((pos - dil) % st_len) * hc_dim) : nullptr;
        f32 *rdst = ring + (pos % st_len) * hc_dim;
        for (u32 c = 0u; c < hc_dim; ++c) {
            const f32 vx = nc[c], a = (h0 ? h0[c] : 0.0f) * cw[c * 4u] +
                (h1 ? h1[c] : 0.0f) * cw[c * 4u + 1u] + (h2 ? h2[c] : 0.0f) * cw[c * 4u + 2u] +
                vx * cw[c * 4u + 3u];
            rdst[c] = vx;
            key[c] += htp_siluf_pure(a);
        }
    }
    for (u32 c = 0u; c < hc_dim; ++c) { x_streams[c] += key[c]; }
    scratch->offset_bytes = mark;
    HL_ASSERT(hc_dim > 0u);
}

static void ref_unpack_scales(
    const u8 *raw,
    u32 count,
    u32 dtype,
    f32 *out
) noexcept {
    HL_ASSERT(raw != nullptr && out != nullptr && count > 0u);
    if (dtype == ST_DTYPE_F16) {
        const auto *h = reinterpret_cast<const u16 *>(raw);
        for (u32 i = 0u; i < count; ++i) { out[i] = htp_f16_to_f32_pure(h[i]); }
    } else if (dtype == ST_DTYPE_BF16) {
        const auto *b = reinterpret_cast<const u16 *>(raw);
        for (u32 i = 0u; i < count; ++i) {
            out[i] = htp_f32_from_bits(static_cast<u32>(b[i]) << 16u);
        }
    } else {
        std::memcpy(out, raw, static_cast<u64>(count) * sizeof(f32));
    }
    HL_ASSERT(dtype <= 16u);
}

static void ref_exl3_gemv(
    const htp_exl3_desc *d,
    const u8 *const *slabs,
    u32 num_slabs,
    const f32 *x_in,
    u32 *spoil_mask,
    Arena *scratch,
    f32 *y_out
) noexcept {
    HL_ASSERT(d != nullptr && slabs != nullptr && d->slab_idx < num_slabs);
    HL_ASSERT(x_in != nullptr && y_out != nullptr && scratch != nullptr);
    const u8 *slab_buf = slabs[d->slab_idx];
    HL_ASSERT(slab_buf != nullptr && exl3_valid_bits2(d->bits2));
    const u64 mark = scratch->offset_bytes;
    auto *x_rot = static_cast<f32 *>(
        arena_alloc_aligned(scratch, static_cast<u64>(d->cols_k) * sizeof(f32), 128u)
    );
    auto *y_pre = static_cast<f32 *>(
        arena_alloc_aligned(scratch, static_cast<u64>(d->rows_n) * sizeof(f32), 128u)
    );
    auto *suh = static_cast<f32 *>(
        arena_alloc_aligned(scratch, static_cast<u64>(d->cols_k) * sizeof(f32), 128u)
    );
    auto *svh = static_cast<f32 *>(
        arena_alloc_aligned(scratch, static_cast<u64>(d->rows_n) * sizeof(f32), 128u)
    );
    HL_ASSERT(x_rot != nullptr && y_pre != nullptr);
    std::memset(y_pre, 0, static_cast<u64>(d->rows_n) * sizeof(f32));
    ref_unpack_scales(slab_buf + d->suh_off, d->cols_k, d->scale_dtype, suh);
    ref_unpack_scales(slab_buf + d->svh_off, d->rows_n, d->scale_dtype, svh);
    exl3_apply_suh_fwht128(x_in, suh, d->cols_k, x_rot);
    Exl3BitWindow win[EXL3_TILE_ELEMS];
    exl3_build_bit_windows(d->bits2, win);
    const u32 sk_c = d->cols_k / EXL3_SUPERTILE_K;
    const u32 sn_c = d->rows_n / EXL3_SUPERTILE_N;
    const u32 sb = 512u * d->bits2;
    for (u32 sn = 0u; sn < sn_c; ++sn) {
        for (u32 sk = 0u; sk < sk_c; ++sk) {
            const u64 st_off = d->weights_off + (static_cast<u64>(sn) * sk_c + sk) * sb;
            u32 local_st[EXL3_MAX_WORDS_PER_LANE * EXL3_SUPERTILE_LANES];
            std::memcpy(local_st, slab_buf + st_off, sb);
            if (spoil_mask != nullptr && *spoil_mask != 0u && sk == 0u && sn == 0u) {
                local_st[0] ^= *spoil_mask;
                *spoil_mask = 0u;
            }
            for (u32 kt = 0u; kt < 8u; ++kt) {
                const u32 k0 = (sk * 8u + kt) * 16u;
                for (u32 nt = 0u; nt < 4u; ++nt) {
                    const u32 n0 = (sn * 4u + nt) * 16u;
                    f32 tile[EXL3_TILE_ELEMS];
                    exl3_decode_htp_tile_16x16_f32(local_st, kt * 4u + nt, d->bits2, win, tile);
                    for (u32 kk = 0u; kk < 16u; ++kk) {
                        const f32 xv = x_rot[k0 + kk];
                        for (u32 nn = 0u; nn < 16u; ++nn) {
                        y_pre[n0 + nn] += tile[kk * 16u + nn] * xv;
                    }
                    }
                }
            }
        }
    }
    exl3_apply_fwht128_svh(y_pre, svh, d->rows_n, y_out);
    scratch->offset_bytes = mark;
    HL_ASSERT(scratch->offset_bytes == mark);
}

static void ref_apply_rope(f32 *vec, u32 hd, u32 pos, f32 theta) noexcept {
    HL_ASSERT(vec != nullptr && (hd % 2u) == 0u && theta > 1.0f);
    const f32 lth = htp_logf_pure(theta);
    const u32 half = hd / 2u;
    for (u32 i = 0u; i < half; ++i) {
        const f32 ang = static_cast<f32>(pos) *
            htp_expf_pure(-static_cast<f32>(2u * i) / static_cast<f32>(hd) * lth);
        f32 s = 0.0f, c = 1.0f;
        htp_sincosf_pure(ang, &s, &c);
        const f32 x0 = vec[i], x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
    HL_ASSERT(half >= 1u);
}

static void ref_gdn_vh_step(
    u32 hd,
    f32 eps,
    f32 decay,
    f32 beta,
    bool use_sigmoid,
    const f32 *qp,
    const f32 *kp,
    const f32 *vp,
    const f32 *zp,
    const f32 *onm,
    f32 *sm,
    f32 *out_h
) noexcept {
    HL_ASSERT(hd > 0u && hd <= 128u);
    HL_ASSERT(qp != nullptr && kp != nullptr && vp != nullptr && sm != nullptr);
    f32 qn[128], kn[128], vhat[128], ot[128], q2 = 0.0f, k2 = 0.0f;
    for (u32 i = 0u; i < hd; ++i) { q2 += qp[i] * qp[i]; k2 += kp[i] * kp[i]; }
    const f32 iq = htp_rsqrtf_pure(q2 + eps) * htp_rsqrtf_pure(static_cast<f32>(hd));
    const f32 ik = htp_rsqrtf_pure(k2 + eps);
    for (u32 i = 0u; i < hd; ++i) {
        qn[i] = qp[i] * iq;
        kn[i] = kp[i] * ik;
        vhat[i] = 0.0f;
        ot[i] = 0.0f;
    }
    for (u32 i = 0u; i < hd; ++i) {
        for (u32 j = 0u; j < hd; ++j) {
            sm[i * hd + j] *= decay;
            vhat[j] += sm[i * hd + j] * kn[i];
        }
    }
    for (u32 j = 0u; j < hd; ++j) { vhat[j] = beta * (vp[j] - vhat[j]); }
    for (u32 i = 0u; i < hd; ++i) {
        for (u32 j = 0u; j < hd; ++j) {
            sm[i * hd + j] += kn[i] * vhat[j];
            ot[j] += sm[i * hd + j] * qn[i];
        }
    }
    ref_rmsnorm(ot, onm, hd, eps, ot);
    for (u32 j = 0u; j < hd; ++j) {
        out_h[j] = ot[j] * (use_sigmoid ? htp_sigmoidf_pure(zp[j]) : htp_siluf_pure(zp[j]));
    }
    HL_ASSERT(iq >= 0.0f && ik >= 0.0f);
}

static void ref_hc_apply(f32 *streams, const f32 *post, const f32 *y, u32 hcm, u32 h) noexcept {
    HL_ASSERT(streams != nullptr && post != nullptr && y != nullptr && h > 0u);
    for (u32 s = 0u; s < hcm; ++s) {
        for (u32 i = 0u; i < h; ++i) { streams[s * h + i] += post[s] * y[i]; }
    }
    HL_ASSERT(hcm >= 1u);
}

static void ref_gdn_layer(
    const htp_model_cfg *cfg,
    const htp_layer_desc *ld,
    const u8 *const *slabs,
    u32 num_slabs,
    u8 *state,
    const htp_state_layout *lay,
    Arena *scratch,
    u32 *spoil,
    f32 *x_buf
) noexcept {
    const u32 h = cfg->hidden_size, kd = cfg->gdn_k_heads * cfg->gdn_head_dim;
    const u32 vd = cfg->gdn_v_heads * cfg->gdn_head_dim, hd = cfg->gdn_head_dim;
    const u32 cd = 2u * kd + vd, kern = cfg->gdn_conv_kernel, taps = kern - 1u;
    const f32 eps = htp_f32_from_bits(cfg->rms_eps_bits);
    const u8 *slab = (ld->slab_idx < num_slabs) ? slabs[ld->slab_idx] : nullptr;
    HL_ASSERT(slab != nullptr && scratch != nullptr);
    const u64 mark = scratch->offset_bytes;
    auto *xn = static_cast<f32 *>(arena_alloc_aligned(scratch, h * 4ULL, 128u));
    auto *proj = static_cast<f32 *>(
        arena_alloc_aligned(scratch, (2ULL * kd + 2ULL * vd) * 4ULL, 128u));
    auto *ab = static_cast<f32 *>(
        arena_alloc_aligned(scratch, 2ULL * cfg->gdn_v_heads * 4ULL, 128u));
    auto *aout = static_cast<f32 *>(arena_alloc_aligned(scratch, vd * 4ULL, 128u));
    auto *res = static_cast<f32 *>(arena_alloc_aligned(scratch, h * 4ULL, 128u));
    f32 post[4] = {};
    if (cfg->hc_mult > 1u) {
        ref_hc_mix(cfg, slab, &ld->attn_hc, x_buf, true, scratch, xn, post);
    } else {
        ref_rmsnorm(x_buf, reinterpret_cast<const f32 *>(slab + ld->attn_norm_off), h, eps, xn);
    }
    ref_exl3_gemv(&ld->proj0, slabs, num_slabs, xn, spoil, scratch, proj);
    if (ld->proj1.rows_n > 0u) {
        ref_exl3_gemv(&ld->proj1, slabs, num_slabs, xn, spoil, scratch, proj + ld->proj0.rows_n);
    }
    ref_dense_gemv(cfg, slab + ld->gdn_ab_off, xn, 2u * cfg->gdn_v_heads, h, ab);
    const auto *cw = reinterpret_cast<const f32 *>(slab + ld->gdn_conv_w_off);
    auto *ch = reinterpret_cast<f32 *>(state + lay->gdn_conv_off) +
        static_cast<u64>(ld->type_idx) * taps * cd;
    for (u32 c = 0u; c < cd; ++c) {
        const f32 cx = proj[c];
        f32 acc = cx * cw[c * kern + kern - 1u];
        for (u32 t = 0u; t < taps; ++t) { acc += ch[t * cd + c] * cw[c * kern + t]; }
        for (u32 t = 0u; t + 1u < taps; ++t) { ch[t * cd + c] = ch[(t + 1u) * cd + c]; }
        ch[(taps - 1u) * cd + c] = cx;
        proj[c] = htp_siluf_pure(acc);
    }
    const auto *alog = reinterpret_cast<const f32 *>(slab + ld->gdn_alog_off);
    const auto *dtb = reinterpret_cast<const f32 *>(slab + ld->gdn_dt_bias_off);
    const auto *onm = reinterpret_cast<const f32 *>(slab + ld->gdn_out_norm_off);
    const bool use_sig = (cfg->flags & HTP_MODEL_FLAG_GDN_SIGMOID) != 0u;
    for (u32 vh = 0u; vh < cfg->gdn_v_heads; ++vh) {
        const u32 kh = vh / (cfg->gdn_v_heads / cfg->gdn_k_heads);
        const f32 decay = htp_expf_pure(
            -htp_expf_pure(alog[vh]) * htp_softplusf_pure(ab[vh] + dtb[vh]));
        const f32 beta = htp_sigmoidf_pure(ab[cfg->gdn_v_heads + vh]);
        auto *sm = reinterpret_cast<f32 *>(state + lay->gdn_s_off) +
            (static_cast<u64>(ld->type_idx) * cfg->gdn_v_heads + vh) * hd * hd;
        ref_gdn_vh_step(hd, eps, decay, beta, use_sig, proj + kh * hd, proj + kd + kh * hd,
            proj + 2u * kd + vh * hd, proj + 2u * kd + vd + vh * hd, onm, sm, aout + vh * hd);
    }
    ref_exl3_gemv(&ld->out_proj, slabs, num_slabs, aout, spoil, scratch, res);
    if (cfg->hc_mult > 1u) { ref_hc_apply(x_buf, post, res, cfg->hc_mult, h); }
    else { for (u32 i = 0u; i < h; ++i) { x_buf[i] += res[i]; } }
    scratch->offset_bytes = mark;
}

static void ref_quant_i8_blk64(const f32 *src, u16 *sc_out, i8 *dst) noexcept {
    HL_ASSERT(src != nullptr && sc_out != nullptr && dst != nullptr);
    f32 amax = 0.0f;
    for (u32 d = 0u; d < 64u; ++d) {
        const f32 av = htp_fabsf_pure(src[d]);
        if (av > amax) { amax = av; }
    }
    const f32 raw_sc = ((amax > 1e-12f) ? amax : 1e-12f) / 127.0f;
    const u16 hsc = htp_f32_to_f16_pure(raw_sc);
    *sc_out = hsc;
    const f32 sc = htp_f16_to_f32_pure(hsc);
    const f32 inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
    for (u32 d = 0u; d < 64u; ++d) {
        const f32 s = src[d] * inv;
        i32 q = static_cast<i32>(s + ((s >= 0.0f) ? 0.5f : -0.5f));
        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
        dst[d] = static_cast<i8>(q);
    }
    HL_ASSERT(*sc_out != 0u || amax == 0.0f);
}

static void ref_qsa_indexer(
    const htp_model_cfg *cfg,
    const htp_layer_desc *ld,
    const u8 *const *slabs,
    u32 num_slabs,
    u8 *state,
    const htp_state_layout *lay,
    const u8 *base,
    u32 pos,
    const f32 *xn,
    u32 rot_dim,
    f32 theta,
    f32 eps,
    Arena *scratch,
    u32 *sel_out,
    u32 *nsel_out,
    u32 *tail_out
) noexcept {
    HL_ASSERT(cfg != nullptr && ld != nullptr && slabs != nullptr);
    *nsel_out = 0u;
    *tail_out = 0u;
    if (ld->idx_proj.rows_n == 0u || cfg->idx_compress == 0u) { return; }
    const u32 nh = cfg->idx_heads, dk = cfg->idx_head_dim, cr = cfg->idx_compress;
    const u64 mark = scratch->offset_bytes;
    auto *qk = static_cast<f32 *>(arena_alloc_aligned(scratch, (nh + 1u) * dk * 4ULL, 128u));
    ref_exl3_gemv(&ld->idx_proj, slabs, num_slabs, xn, nullptr, scratch, qk);
    const auto *qn = reinterpret_cast<const f32 *>(base + ld->idx_qnorm_off);
    const auto *kn = reinterpret_cast<const f32 *>(base + ld->idx_knorm_off);
    for (u32 h = 0u; h < nh; ++h) {
        ref_rmsnorm(qk + h * dk, qn, dk, eps, qk + h * dk);
        ref_apply_rope(qk + h * dk, rot_dim, pos, theta);
    }
    auto *raw_l = reinterpret_cast<f32 *>(state + lay->idx_raw_k_off) +
        static_cast<u64>(ld->type_idx) * cr * dk;
    std::memcpy(raw_l + static_cast<u64>(pos % cr) * dk, qk + nh * dk, dk * 4ULL);
    const u32 max_nb = cfg->max_seq_len / cr;
    auto *pool_l = reinterpret_cast<u16 *>(state + lay->idx_pool_k_off) +
        static_cast<u64>(ld->type_idx) * max_nb * dk;
    if (((pos + 1u) % cr) == 0u) {
        const u32 b = (pos + 1u) / cr - 1u;
        f32 mk[256] = {};
        for (u32 d = 0u; d < dk; ++d) {
            f32 s = 0.0f;
            for (u32 r = 0u; r < cr; ++r) { s += raw_l[r * dk + d]; }
            mk[d] = s / static_cast<f32>(cr);
        }
        ref_rmsnorm(mk, kn, dk, eps, mk);
        ref_apply_rope(mk, rot_dim, b * cr, theta);
        for (u32 d = 0u; d < dk; ++d) { pool_l[b * dk + d] = htp_f32_to_f16_pure(mk[d]); }
    }
    if (pos >= cfg->idx_budget && cfg->idx_budget >= cr) {
        const u32 nb_q = (pos + 1u) / cr, topk = cfg->idx_budget / cr;
        f32 top_s[512];
        for (u32 k = 0u; k < topk; ++k) { top_s[k] = -1e30f; sel_out[k] = 0u; }
        for (u32 b = 0u; b < nb_q; ++b) {
            const u16 *pk = pool_l + static_cast<u64>(b) * dk;
            f32 sc = 0.0f;
            for (u32 h = 0u; h < nh; ++h) {
                f32 dot = 0.0f;
                for (u32 d = 0u; d < dk; ++d) {
                    dot += qk[h * dk + d] * htp_f16_to_f32_pure(pk[d]);
                }
                if (dot > 0.0f) { sc += dot; }
            }
            if (sc > top_s[topk - 1u]) {
                u32 p = topk - 1u;
                while (p > 0u && sc > top_s[p - 1u]) {
                    top_s[p] = top_s[p - 1u]; sel_out[p] = sel_out[p - 1u]; p -= 1u;
                }
                top_s[p] = sc; sel_out[p] = b;
            }
        }
        *nsel_out = topk;
        *tail_out = nb_q * cr;
    }
    scratch->offset_bytes = mark;
    HL_ASSERT(dk <= 256u);
}

static void ref_qsa_attn_tok(
    u32 kv_i8,
    const void *kc,
    const void *vc,
    const u16 *ks,
    const u16 *vs,
    u32 kvh,
    u32 kv_dim,
    u32 hd,
    const f32 *qh_p,
    f32 scale,
    u32 t,
    bool first,
    f32 *mmax,
    f32 *dsum,
    f32 *acc
) noexcept {
    HL_ASSERT(kc != nullptr && vc != nullptr && qh_p != nullptr && acc != nullptr);
    const u64 off = static_cast<u64>(t) * kv_dim + kvh * hd;
    const u32 nb = hd / 64u;
    f32 dot = 0.0f;
    if (kv_i8 == 0u) {
        const u16 *kt = reinterpret_cast<const u16 *>(kc) + off;
        for (u32 d = 0u; d < hd; ++d) { dot += qh_p[d] * htp_f16_to_f32_pure(kt[d]); }
    } else {
        const i8 *kt = reinterpret_cast<const i8 *>(kc) + off;
        const u16 *ksp = ks + static_cast<u64>(t) * (kv_dim / 64u) + kvh * nb;
        for (u32 b = 0u; b < nb; ++b) {
            const f32 s = htp_f16_to_f32_pure(ksp[b]);
            for (u32 d = 0u; d < 64u; ++d) {
                dot += qh_p[b * 64u + d] * static_cast<f32>(kt[b * 64u + d]) * s;
            }
        }
    }
    const f32 sc = dot * scale, nm = (sc > *mmax) ? sc : *mmax;
    const f32 al = first ? 0.0f : htp_expf_pure(*mmax - nm), p = htp_expf_pure(sc - nm);
    *dsum = (*dsum) * al + p;
    *mmax = nm;
    if (kv_i8 == 0u) {
        const u16 *vt = reinterpret_cast<const u16 *>(vc) + off;
        for (u32 d = 0u; d < hd; ++d) { acc[d] = acc[d] * al + p * htp_f16_to_f32_pure(vt[d]); }
    } else {
        const i8 *vt = reinterpret_cast<const i8 *>(vc) + off;
        const u16 *vsp = vs + static_cast<u64>(t) * (kv_dim / 64u) + kvh * nb;
        for (u32 b = 0u; b < nb; ++b) {
            const f32 s = htp_f16_to_f32_pure(vsp[b]);
            for (u32 d = 0u; d < 64u; ++d) {
                const u32 i = b * 64u + d;
                acc[i] = acc[i] * al + p * (static_cast<f32>(vt[i]) * s);
            }
        }
    }
    HL_ASSERT(nb >= 1u);
}

static void ref_qsa_write_kv_cache(
    const htp_model_cfg *cfg,
    const f32 *kn,
    const f32 *kcal,
    u32 pos,
    f32 rot_theta,
    f32 eps,
    u32 rot,
    u32 kv_i8,
    f32 *kv,
    void *kc,
    void *vc,
    u16 *ks,
    u16 *vs
) noexcept {
    HL_ASSERT(cfg != nullptr && kn != nullptr && kv != nullptr);
    HL_ASSERT(kc != nullptr && vc != nullptr && cfg->qsa_head_dim <= 256u);
    const u32 hd = cfg->qsa_head_dim, kvd = cfg->qsa_kv_heads * hd;
    for (u32 kvh = 0u; kvh < cfg->qsa_kv_heads; ++kvh) {
        ref_rmsnorm(kv + kvh * hd, kn, hd, eps, kv + kvh * hd);
        ref_apply_rope(kv + kvh * hd, rot, pos, rot_theta);
        if (kv_i8 == 0u) {
            u16 *k16 = reinterpret_cast<u16 *>(kc) + pos * kvd + kvh * hd;
            u16 *v16 = reinterpret_cast<u16 *>(vc) + pos * kvd + kvh * hd;
            for (u32 d = 0u; d < hd; ++d) {
                k16[d] = htp_f32_to_f16_pure(kv[kvh * hd + d]);
                v16[d] = htp_f32_to_f16_pure(kv[kvd + kvh * hd + d]);
            }
        } else {
            f32 ks_tmp[256];
            for (u32 d = 0u; d < hd; ++d) {
                ks_tmp[d] = kv[kvh * hd + d] * (kcal ? kcal[hd + d] : 1.0f);
            }
            const u32 nb = hd / 64u;
            for (u32 b = 0u; b < nb; ++b) {
                ref_quant_i8_blk64(ks_tmp + b * 64u,
                    ks + pos * (kvd / 64u) + kvh * nb + b,
                    reinterpret_cast<i8 *>(kc) + pos * kvd + kvh * hd + b * 64u);
                ref_quant_i8_blk64(kv + kvd + kvh * hd + b * 64u,
                    vs + pos * (kvd / 64u) + kvh * nb + b,
                    reinterpret_cast<i8 *>(vc) + pos * kvd + kvh * hd + b * 64u);
            }
        }
    }
}

static void ref_qsa_attend_heads(
    const htp_model_cfg *cfg,
    u32 pos,
    u32 kv_i8,
    const void *kc,
    const void *vc,
    const u16 *ks,
    const u16 *vs,
    const f32 *qg,
    const u32 *sel,
    u32 nsel,
    u32 tail,
    f32 *aout
) noexcept {
    HL_ASSERT(cfg != nullptr && kc != nullptr && vc != nullptr);
    HL_ASSERT(qg != nullptr && aout != nullptr && cfg->qsa_kv_heads > 0u);
    const u32 hd = cfg->qsa_head_dim, qd = cfg->qsa_heads * hd, kvd = cfg->qsa_kv_heads * hd;
    const bool il = (cfg->flags & HTP_MODEL_FLAG_QSA_INTERL_G) != 0u;
    const f32 scale = htp_rsqrtf_pure(static_cast<f32>(hd));
    for (u32 qh = 0u; qh < cfg->qsa_heads; ++qh) {
        const u32 kvh = qh / (cfg->qsa_heads / cfg->qsa_kv_heads);
        const f32 *qh_p = qg + (il ? (qh * 2u * hd) : (qh * hd));
        const f32 *gh_p = qg + (il ? ((2u * qh + 1u) * hd) : (qd + qh * hd));
        f32 mmax = -1e30f, dsum = 0.0f, acc[256] = {};
        bool first = true;
        if (nsel == 0u) {
            for (u32 t = 0u; t <= pos; ++t) {
                ref_qsa_attn_tok(kv_i8, kc, vc, ks, vs, kvh, kvd, hd, qh_p, scale, t,
                    first, &mmax, &dsum, acc);
                first = false;
            }
        } else {
            for (u32 bi = 0u; bi < nsel; ++bi) {
                const u32 t0 = sel[bi] * cfg->idx_compress;
                for (u32 dt = 0u; dt < cfg->idx_compress && t0 + dt < tail; ++dt) {
                    ref_qsa_attn_tok(kv_i8, kc, vc, ks, vs, kvh, kvd, hd, qh_p, scale,
                        t0 + dt, first, &mmax, &dsum, acc);
                    first = false;
                }
            }
            for (u32 t = tail; t <= pos; ++t) {
                ref_qsa_attn_tok(kv_i8, kc, vc, ks, vs, kvh, kvd, hd, qh_p, scale, t,
                    first, &mmax, &dsum, acc);
                first = false;
            }
        }
        const f32 invd = (dsum > 0.0f) ? (1.0f / dsum) : 0.0f;
        for (u32 d = 0u; d < hd; ++d) {
            aout[qh * hd + d] = (acc[d] * invd) * htp_sigmoidf_pure(gh_p[d]);
        }
    }
}

static void ref_qsa_layer(
    const htp_model_cfg *cfg,
    const htp_layer_desc *ld,
    const u8 *const *slabs,
    u32 num_slabs,
    u8 *state,
    const htp_state_layout *lay,
    u32 pos,
    Arena *scratch,
    u32 *spoil,
    f32 *x_buf
) noexcept {
    const u32 h = cfg->hidden_size, hd = cfg->qsa_head_dim;
    const u32 rot = (cfg->qsa_rotary_dim > 0u) ? cfg->qsa_rotary_dim : hd;
    const u32 qd = cfg->qsa_heads * hd, kvd = cfg->qsa_kv_heads * hd;
    const f32 eps = htp_f32_from_bits(cfg->rms_eps_bits);
    const f32 theta = static_cast<f32>(cfg->qsa_rope_theta_x100) / 100.0f;
    const u8 *slab = (ld->slab_idx < num_slabs) ? slabs[ld->slab_idx] : nullptr;
    HL_ASSERT(slab != nullptr && scratch != nullptr && pos < cfg->max_seq_len);
    HL_ASSERT(hd <= 256u && cfg->qsa_kv_heads > 0u);
    const u64 mark = scratch->offset_bytes;
    auto *xn = static_cast<f32 *>(arena_alloc_aligned(scratch, h * 4ULL, 128u));
    auto *qg = static_cast<f32 *>(arena_alloc_aligned(scratch, 2ULL * qd * 4ULL, 128u));
    auto *kv = static_cast<f32 *>(arena_alloc_aligned(scratch, 2ULL * kvd * 4ULL, 128u));
    auto *aout = static_cast<f32 *>(arena_alloc_aligned(scratch, qd * 4ULL, 128u));
    auto *res = static_cast<f32 *>(arena_alloc_aligned(scratch, h * 4ULL, 128u));
    f32 post[4] = {};
    if (cfg->hc_mult > 1u) {
        ref_hc_mix(cfg, slab, &ld->attn_hc, x_buf, true, scratch, xn, post);
    } else {
        ref_rmsnorm(x_buf, reinterpret_cast<const f32 *>(slab + ld->attn_norm_off), h, eps, xn);
    }
    ref_exl3_gemv(&ld->proj0, slabs, num_slabs, xn, spoil, scratch, qg);
    ref_exl3_gemv(&ld->proj1, slabs, num_slabs, xn, spoil, scratch, kv);
    if (ld->proj2.rows_n > 0u) {
        ref_exl3_gemv(&ld->proj2, slabs, num_slabs, xn, spoil, scratch, kv + kvd);
    }
    const auto *qn = reinterpret_cast<const f32 *>(slab + ld->qsa_qnorm_off);
    const auto *kn = reinterpret_cast<const f32 *>(slab + ld->qsa_knorm_off);
    const f32 *kcal = (ld->qsa_k_cal_off != 0ULL)
        ? reinterpret_cast<const f32 *>(slab + ld->qsa_k_cal_off) : nullptr;
    const bool il = (cfg->flags & HTP_MODEL_FLAG_QSA_INTERL_G) != 0u;
    for (u32 qh = 0u; qh < cfg->qsa_heads; ++qh) {
        f32 *qp = qg + (il ? (qh * 2u * hd) : (qh * hd));
        ref_rmsnorm(qp, qn, hd, eps, qp);
        ref_apply_rope(qp, rot, pos, theta);
        if (kcal != nullptr) { for (u32 d = 0u; d < hd; ++d) { qp[d] *= kcal[d]; } }
    }
    const u32 kv_i8 = ((cfg->flags & HTP_MODEL_FLAG_KV_INT8) != 0u) ? 1u : 0u;
    const u64 loff = static_cast<u64>(ld->type_idx) * cfg->max_seq_len * kvd;
    const u64 soff = static_cast<u64>(ld->type_idx) * cfg->max_seq_len * (kvd / 64u);
    void *kc = (kv_i8 != 0u) ? static_cast<void *>(state + lay->qsa_k_off + loff)
        : static_cast<void *>(reinterpret_cast<u16 *>(state + lay->qsa_k_off) + loff);
    void *vc = (kv_i8 != 0u) ? static_cast<void *>(state + lay->qsa_v_off + loff)
        : static_cast<void *>(reinterpret_cast<u16 *>(state + lay->qsa_v_off) + loff);
    u16 *ks = (kv_i8 != 0u) ? (reinterpret_cast<u16 *>(state + lay->qsa_ks_off) + soff) : nullptr;
    u16 *vs = (kv_i8 != 0u) ? (reinterpret_cast<u16 *>(state + lay->qsa_vs_off) + soff) : nullptr;
    ref_qsa_write_kv_cache(cfg, kn, kcal, pos, theta, eps, rot, kv_i8, kv, kc, vc, ks, vs);
    u32 sel[512] = {}, nsel = 0u, tail = 0u;
    ref_qsa_indexer(cfg, ld, slabs, num_slabs, state, lay, slab, pos, xn, rot, theta, eps,
        scratch, sel, &nsel, &tail);
    ref_qsa_attend_heads(cfg, pos, kv_i8, kc, vc, ks, vs, qg, sel, nsel, tail, aout);
    ref_exl3_gemv(&ld->out_proj, slabs, num_slabs, aout, spoil, scratch, res);
    if (cfg->hc_mult > 1u) { ref_hc_apply(x_buf, post, res, cfg->hc_mult, h); }
    else { for (u32 i = 0u; i < h; ++i) { x_buf[i] += res[i]; } }
    scratch->offset_bytes = mark;
}

static void ref_eval_expert(
    const htp_exl3_desc *eg,
    const htp_exl3_desc *eu,
    const htp_exl3_desc *ed,
    f32 scale_w,
    u32 hidden,
    u32 inter,
    const u8 *const *slabs,
    u32 num_slabs,
    const f32 *x_norm,
    u32 *spoil,
    Arena *scratch,
    f32 *acc_out
) noexcept {
    HL_ASSERT(eg != nullptr && eu != nullptr && ed != nullptr && acc_out != nullptr);
    const u64 mark = scratch->offset_bytes;
    auto *g = static_cast<f32 *>(arena_alloc_aligned(scratch, inter * 4ULL, 128u));
    auto *u = static_cast<f32 *>(arena_alloc_aligned(scratch, inter * 4ULL, 128u));
    auto *o = static_cast<f32 *>(arena_alloc_aligned(scratch, hidden * 4ULL, 128u));
    HL_ASSERT(g != nullptr && u != nullptr && o != nullptr);
    ref_exl3_gemv(eg, slabs, num_slabs, x_norm, spoil, scratch, g);
    ref_exl3_gemv(eu, slabs, num_slabs, x_norm, spoil, scratch, u);
    for (u32 j = 0u; j < inter; ++j) { g[j] = htp_siluf_pure(g[j]) * u[j]; }
    ref_exl3_gemv(ed, slabs, num_slabs, g, spoil, scratch, o);
    for (u32 i = 0u; i < hidden; ++i) { acc_out[i] += scale_w * o[i]; }
    scratch->offset_bytes = mark;
    HL_ASSERT(inter > 0u);
}

static void ref_moe_layer(
    const htp_model_cfg *cfg,
    const htp_layer_desc *ld,
    const u8 *const *slabs,
    u32 num_slabs,
    Arena *scratch,
    u32 *spoil,
    f32 *x_buf
) noexcept {
    const u32 h = cfg->hidden_size, ne = cfg->num_experts, tk = cfg->top_k;
    const f32 eps = htp_f32_from_bits(cfg->rms_eps_bits);
    const u8 *slab = (ld->slab_idx < num_slabs) ? slabs[ld->slab_idx] : nullptr;
    HL_ASSERT(slab != nullptr && scratch != nullptr);
    const u64 mark = scratch->offset_bytes;
    auto *xn = static_cast<f32 *>(arena_alloc_aligned(scratch, h * 4ULL, 128u));
    auto *macc = static_cast<f32 *>(arena_alloc_aligned(scratch, h * 4ULL, 128u));
    auto *rl = static_cast<f32 *>(arena_alloc_aligned(scratch, ne * 4ULL, 128u));
    std::memset(macc, 0, static_cast<u64>(h) * sizeof(f32));
    f32 post[4] = {};
    if (cfg->hc_mult > 1u) {
        ref_hc_mix(cfg, slab, &ld->mlp_hc, x_buf, true, scratch, xn, post);
    } else {
        ref_rmsnorm(x_buf, reinterpret_cast<const f32 *>(slab + ld->ffn_norm_off), h, eps, xn);
    }
    f32 sh_w = 1.0f;
    if (ld->shared_gate_w_off != 0ULL) {
        f32 sg = 0.0f;
        ref_dense_gemv(cfg, slab + ld->shared_gate_w_off, xn, 1u, h, &sg);
        sh_w = htp_sigmoidf_pure(sg);
    }
    ref_eval_expert(&ld->shared_gate, &ld->shared_up, &ld->shared_down,
        sh_w, h, cfg->shared_inter, slabs, num_slabs, xn, spoil, scratch, macc);
    ref_dense_gemv(cfg, slab + ld->router_w_off, xn, ne, h, rl);
    f32 maxl = rl[0], psum = 0.0f;
    for (u32 e = 1u; e < ne; ++e) { if (rl[e] > maxl) { maxl = rl[e]; } }
    for (u32 e = 0u; e < ne; ++e) { rl[e] = htp_expf_pure(rl[e] - maxl); psum += rl[e]; }
    for (u32 e = 0u; e < ne; ++e) { rl[e] /= (psum > 0.0f) ? psum : 1.0f; }
    u8 used[HTP_INFER_MAX_EXPERTS] = {};
    u32 idx[HTP_INFER_MAX_TOPK] = {};
    f32 wts[HTP_INFER_MAX_TOPK] = {};
    f32 ts = 0.0f;
    for (u32 k = 0u; k < tk; ++k) {
        u32 best = 0u;
        f32 bv = -1.0f;
        for (u32 e = 0u; e < ne; ++e) {
            if (used[e] == 0u && rl[e] > bv) { best = e; bv = rl[e]; }
        }
        used[best] = 1u; idx[k] = best; wts[k] = bv; ts += bv;
    }
    for (u32 k = 0u; k < tk; ++k) { wts[k] /= (ts > 0.0f) ? ts : static_cast<f32>(tk); }
    for (u32 k = 0u; k < tk; ++k) {
        const u64 eo = ld->expert_base_off + static_cast<u64>(idx[k]) * ld->expert_stride_bytes;
        u64 wb = 0ULL, su = 0ULL, sv = 0ULL, tot = 0ULL;
        htp_exl3_tensor_suboffsets(cfg->moe_inter, h, ld->expert_bits2, 0u, &wb, &su, &sv, &tot);
        const htp_exl3_desc eg = {ld->expert_slab_idx, cfg->moe_inter, h, ld->expert_bits2, 0u, 0u,
            eo + ld->expert_gate_rel, eo + ld->expert_gate_rel + su,
            eo + ld->expert_gate_rel + sv};
        const htp_exl3_desc eu = {ld->expert_slab_idx, cfg->moe_inter, h, ld->expert_bits2, 0u, 0u,
            eo + ld->expert_up_rel, eo + ld->expert_up_rel + su,
            eo + ld->expert_up_rel + sv};
        htp_exl3_tensor_suboffsets(h, cfg->moe_inter, ld->expert_bits2, 0u, &wb, &su, &sv, &tot);
        const htp_exl3_desc ed = {ld->expert_slab_idx, h, cfg->moe_inter, ld->expert_bits2, 0u, 0u,
            eo + ld->expert_down_rel, eo + ld->expert_down_rel + su,
            eo + ld->expert_down_rel + sv};
        ref_eval_expert(&eg, &eu, &ed, wts[k], h, cfg->moe_inter, slabs, num_slabs,
            xn, spoil, scratch, macc);
    }
    if (cfg->hc_mult > 1u) { ref_hc_apply(x_buf, post, macc, cfg->hc_mult, h); }
    else { for (u32 i = 0u; i < h; ++i) { x_buf[i] += macc[i]; } }
    scratch->offset_bytes = mark;
    HL_ASSERT(ne >= tk);
}

static u32 ref_sample_logits(
    const htp_infer_req *req,
    const f32 *logits,
    u32 vocab,
    f32 *top_val_out,
    u64 *cksum_out
) noexcept {
    HL_ASSERT(req != nullptr && logits != nullptr && vocab > 0u);
    u64 fnv = 0xCBF29CE484222325ULL;
    u32 best_tok = 0u;
    f32 best_val = -1e30f;
    u32 st[64] = {}, cnt = 0u;
    f32 sv[64] = {};
    const u32 kmax = (req->top_k_sample > 1u && req->top_k_sample <= 64u) ? req->top_k_sample : 1u;
    for (u32 i = 0u; i < vocab; ++i) {
        const f32 v = logits[i];
        fnv = (fnv ^ static_cast<u64>(htp_f32_to_bits(v))) * 0x100000001B3ULL;
        if (v > best_val) { best_val = v; best_tok = i; }
        if (kmax > 1u) {
            if (cnt < kmax) { st[cnt] = i; sv[cnt] = v; ++cnt; }
            else {
                u32 mi = 0u;
                for (u32 j = 1u; j < kmax; ++j) { if (sv[j] < sv[mi]) { mi = j; } }
                if (v > sv[mi]) { st[mi] = i; sv[mi] = v; }
            }
        }
    }
    *cksum_out = fnv;
    *top_val_out = best_val;
    const f32 temp = htp_f32_from_bits(req->temperature_bits);
    if (temp <= 1e-4f || kmax <= 1u) { return best_tok; }
    f32 pr[64] = {}, psum = 0.0f;
    for (u32 j = 0u; j < cnt; ++j) {
        pr[j] = htp_expf_pure((sv[j] - best_val) / temp);
        psum += pr[j];
    }
    u64 rng = req->rng_seed ^ (static_cast<u64>(req->pos) << 32u);
    const f32 r = static_cast<f32>(htp_xorshift64(&rng) & 0xFFFFFFULL) / 16777216.0f;
    f32 cdf = 0.0f;
    for (u32 j = 0u; j < cnt; ++j) {
        cdf += pr[j] / ((psum > 0.0f) ? psum : 1.0f);
        if (r <= cdf || j + 1u == cnt) { *top_val_out = sv[j]; return st[j]; }
    }
    HL_ASSERT(best_tok < vocab);
    return best_tok;
}

Status qwen4_ref_step_slabs(
    const htp_model_cfg *cfg,
    const htp_layer_desc *layers,
    const u8 *const *slabs,
    u32 num_slabs,
    u8 *state_buf,
    Arena *scratch,
    const htp_infer_req *req,
    f32 *logits_out,
    htp_infer_resp *resp_out
) noexcept {
    if (cfg == nullptr || layers == nullptr || slabs == nullptr || num_slabs == 0u ||
        state_buf == nullptr || scratch == nullptr || req == nullptr ||
        logits_out == nullptr || resp_out == nullptr ||
        cfg->embed_slab_idx >= num_slabs || slabs[cfg->embed_slab_idx] == nullptr) {
        return STATUS_INVALID_ARG;
    }
    if (req->token_id >= cfg->vocab_size || req->pos >= cfg->max_seq_len) {
        return STATUS_INVALID_ARG;
    }
    htp_state_layout lay = {};
    htp_compute_state_layout(cfg, &lay);
    const u64 mark = scratch->offset_bytes;
    const u32 h = cfg->hidden_size, hcm = (cfg->hc_mult > 1u) ? cfg->hc_mult : 1u;
    auto *x_buf = static_cast<f32 *>(arena_alloc_aligned(scratch, hcm * h * 4ULL, 128u));
    auto *x_norm = static_cast<f32 *>(arena_alloc_aligned(scratch, h * 4ULL, 128u));
    HL_ASSERT(x_buf != nullptr && x_norm != nullptr);
    const u8 *eslab = slabs[cfg->embed_slab_idx];
    if ((cfg->flags & HTP_MODEL_FLAG_HOST_EMBED) != 0u) {
        std::memcpy(x_buf, state_buf + lay.input_emb_off, static_cast<u64>(h) * sizeof(f32));
    } else {
        const auto *emb = reinterpret_cast<const f32 *>(eslab + cfg->embed_off);
        std::memcpy(x_buf, emb + static_cast<u64>(req->token_id) * h,
            static_cast<u64>(h) * sizeof(f32));
    }
    for (u32 s = 1u; s < hcm; ++s) { std::memcpy(x_buf + s * h, x_buf, h * sizeof(f32)); }
    u32 spoil = req->spoil_mask;
    for (u32 li = 0u; li < cfg->num_layers; ++li) {
        if (cfg->ple.enabled != 0u && li == cfg->ple.layer_idx) {
            ref_ple_layer(cfg, slabs, num_slabs, state_buf, &lay, req->pos, scratch, x_buf);
        }
        if (layers[li].layer_type == HTP_LAYER_GDN) {
            ref_gdn_layer(cfg, &layers[li], slabs, num_slabs, state_buf, &lay,
                scratch, &spoil, x_buf);
        } else {
            ref_qsa_layer(cfg, &layers[li], slabs, num_slabs, state_buf, &lay,
                req->pos, scratch, &spoil, x_buf);
        }
        ref_moe_layer(cfg, &layers[li], slabs, num_slabs, scratch, &spoil, x_buf);
    }
    const f32 eps = htp_f32_from_bits(cfg->rms_eps_bits);
    if (hcm > 1u) {
        ref_hc_mix(cfg, slabs[cfg->final_hc_slab], &cfg->final_hc, x_buf, false,
            scratch, x_norm, nullptr);
    } else {
        ref_rmsnorm(x_buf, reinterpret_cast<const f32 *>(eslab + cfg->final_norm_off),
            h, eps, x_norm);
    }
    ref_exl3_gemv(&cfg->lm_head, slabs, num_slabs, x_norm, &spoil, scratch, logits_out);
    f32 top_l = 0.0f;
    u64 cksum = 0ULL;
    const u32 tok = ref_sample_logits(req, logits_out, cfg->vocab_size, &top_l, &cksum);
    std::memset(resp_out, 0, sizeof(*resp_out));
    resp_out->magic = HTP_INFER_MAGIC;
    resp_out->op = req->op;
    resp_out->seq_id = req->seq_id;
    resp_out->next_token_id = tok;
    resp_out->top_logit_bits = htp_f32_to_bits(top_l);
    resp_out->logits_checksum = cksum;
    scratch->offset_bytes = mark;
    HL_ASSERT(tok < cfg->vocab_size);
    return STATUS_OK;
}

Status qwen4_ref_step(
    const htp_model_cfg *cfg,
    const htp_layer_desc *layers,
    const u8 *slab_buf,
    u8 *state_buf,
    Arena *scratch,
    const htp_infer_req *req,
    f32 *logits_out,
    htp_infer_resp *resp_out
) noexcept {
    HL_ASSERT(slab_buf != nullptr || cfg == nullptr);
    HL_ASSERT(req != nullptr || state_buf == nullptr);
    return qwen4_ref_step_slabs(
        cfg, layers, &slab_buf, 1u, state_buf, scratch, req, logits_out, resp_out
    );
}

} // namespace hexlight
