#ifndef HEXLIGHT_HTP_INFER_PROTO_H
#define HEXLIGHT_HTP_INFER_PROTO_H

/* Shared NPU-only persistent-ring inference ABI for Qwen4-35B-A3B and Host HAL. */

#include <stdint.h>

#define HTP_INFER_MAGIC 0x484C4931u
#define HTP_INFER_VERSION 2u
#define HTP_INFER_MAX_LAYERS 64u
#define HTP_INFER_MAX_SLABS 32u
#define HTP_INFER_MAX_EXPERTS 256u
#define HTP_INFER_MAX_TOPK 8u

#define HTP_LAYER_GDN 1u
#define HTP_LAYER_QSA 2u

#define HTP_INFER_OP_RESET 1u
#define HTP_INFER_OP_STEP 2u
#define HTP_INFER_OP_STOP 3u
#define HTP_INFER_OP_SYNC_STATE 4u
#define HTP_INFER_OP_PREFILL 5u
#define HTP_INFER_OP_MTP_DRAFT 6u
#define HTP_INFER_OP_VERIFY 7u
#define HTP_INFER_OP_ROLLBACK 8u

#define HTP_PREFILL_MAX_B 512u
#define HTP_PREFILL_VTCM_M 128u
#define HTP_PREFILL_MINI_B 32u
#define HTP_PREFILL_E_SUB 24u

#define HTP_INFER_FLAG_UDMA 1u
#define HTP_INFER_FLAG_BYPASS 2u
#define HTP_INFER_FLAG_INT8 4u
#define HTP_INFER_FLAG_PEAK_POWER 8u
#define HTP_INFER_FLAG_CHAIN8 16u
#define HTP_INFER_FLAG_DUMP_LOGITS 32u
#define HTP_INFER_FLAG_PROFILE 64u
#define HTP_INFER_FLAG_NO_SHARED_XC 128u
#define HTP_INFER_FLAG_SKIP_LM_HEAD 256u
#define HTP_INFER_FLAG_MTP_KV 512u

#define HTP_MODEL_FLAG_REAL_QWEN4 (1u << 16u)
#define HTP_MODEL_FLAG_FP16_DENSE (1u << 17u)
#define HTP_MODEL_FLAG_GDN_SIGMOID (1u << 18u)
#define HTP_MODEL_FLAG_QSA_INTERL_G (1u << 19u)
#define HTP_MODEL_FLAG_HOST_EMBED (1u << 20u)
#define HTP_MODEL_FLAG_KV_INT8 (1u << 21u)
#define HTP_MODEL_FLAG_HC_INT8 (1u << 22u)
#define HTP_MODEL_FLAG_MTP (1u << 23u)

#define HTP_MTP_MAGIC 0x4D545031u
#define HTP_MTP_MAX_DRAFT 6u
#define HTP_MTP_MAX_VERIFY 8u
#define HTP_MTP_FLAG_ROPE_PLUS1 1u
#define HTP_MTP_FLAG_NORM_GLOBAL 2u
#define HTP_MTP_FLAG_NO_PF_KV 4u

#define HTP_PROF_MAX 64u

/* Group A: Main-thread wall pcycles (partitions 100% of step) */
#define HTP_PROF_STEP_TOTAL 0u
#define HTP_PROF_HVX_LOCK 1u
#define HTP_PROF_EMBED_CPY 2u
#define HTP_PROF_ATTN_RMSNORM 3u
#define HTP_PROF_GDN_PROJ0 4u
#define HTP_PROF_GDN_AB_F32 5u
#define HTP_PROF_GDN_CONV 6u
#define HTP_PROF_GDN_HEADS 7u
#define HTP_PROF_GDN_OUT_PROJ 8u
#define HTP_PROF_QSA_PROJ0 9u
#define HTP_PROF_QSA_PROJ1 10u
#define HTP_PROF_QSA_ROPE_TBL 11u
#define HTP_PROF_QSA_PREP 12u
#define HTP_PROF_QSA_HEADS 13u
#define HTP_PROF_QSA_OUT_PROJ 14u
#define HTP_PROF_ATTN_RES_ADD 15u
#define HTP_PROF_FFN_RMSNORM 16u
#define HTP_PROF_SHARED_GATE 17u
#define HTP_PROF_SHARED_UP 18u
#define HTP_PROF_SHARED_SILU 19u
#define HTP_PROF_SHARED_DOWN 20u
#define HTP_PROF_ROUTER_F32 21u
#define HTP_PROF_ROUTER_TOPK 22u
#define HTP_PROF_MOE_DISPATCH 23u
#define HTP_PROF_FINAL_RMSNORM 24u
#define HTP_PROF_LM_HEAD_GEMV 25u
#define HTP_PROF_LM_HEAD_ARGMAX 26u

/* Group B: Worker 0 EXL3 GEMV sub-stages (dense/shared/lmh) */
#define HTP_PROF_GEMV_X_ROT 27u
#define HTP_PROF_GEMV_X_KVECS 28u
#define HTP_PROF_GEMV_BAR1 29u
#define HTP_PROF_GEMV_UDMA_COLD 30u
#define HTP_PROF_GEMV_UDMA_LAUNCH 31u
#define HTP_PROF_GEMV_UDMA_WAIT 32u
#define HTP_PROF_GEMV_EVAL_ST 33u
#define HTP_PROF_GEMV_REDUCE 34u
#define HTP_PROF_GEMV_BAR2 35u
#define HTP_PROF_GEMV_OUT_FWHT 36u

/* Group C: Worker 0 MoE expert sub-stages */
#define HTP_PROF_MOE_GATE_PROJ 37u
#define HTP_PROF_MOE_UP_PROJ 38u
#define HTP_PROF_MOE_SILU 39u
#define HTP_PROF_MOE_DOWN_PROJ 40u
#define HTP_PROF_MOE_AXPY 41u
#define HTP_PROF_MOE_BAR_REDUCE 42u
#define HTP_PROF_MOE_UDMA_WAIT 43u
#define HTP_PROF_MOE_EVAL_ST 44u
#define HTP_PROF_MOE_REDUCE 45u

/* Group D: Worker 0 GDN heads, F32 GEMV, & dispatch count */
#define HTP_PROF_GDN_UDMA_RD 46u
#define HTP_PROF_GDN_COMPUTE 47u
#define HTP_PROF_GDN_UDMA_WR 48u
#define HTP_PROF_GDN_POST 49u
#define HTP_PROF_F32_UDMA_WAIT 50u
#define HTP_PROF_F32_DOT_HVX 51u
#define HTP_PROF_DISPATCH_CALLS 52u

/* Group E: Hyper-connections, PLE, indexer, slab churn, shared gate */
#define HTP_PROF_HC_MIX 53u
#define HTP_PROF_HC_NORM 54u
#define HTP_PROF_HC_DOWN 55u
#define HTP_PROF_HC_UP 56u
#define HTP_PROF_HC_COMB_INJ 57u
#define HTP_PROF_HC_APPLY 58u
#define HTP_PROF_PLE_TOTAL 59u
#define HTP_PROF_QSA_INDEXER 60u
#define HTP_PROF_SLAB_MAP 61u
#define HTP_PROF_SHARED_GATE_W 62u

struct htp_prof_data {
    uint64_t cyc[HTP_PROF_MAX];
    uint32_t cnt[HTP_PROF_MAX];
    uint32_t aux[HTP_PROF_MAX];
};

struct htp_exl3_desc {
    uint32_t slab_idx;
    uint32_t rows_n;
    uint32_t cols_k;
    uint32_t bits2;
    uint32_t scale_dtype;
    uint32_t flags;
    uint64_t weights_off;
    uint64_t suh_off;
    uint64_t svh_off;
};

struct htp_slab_desc {
    int32_t fd;
    uint32_t flags;
    uint64_t size_bytes;
    uint64_t reserved;
};

struct htp_hc_desc {
    uint64_t norm_off;
    uint64_t down_off;
    uint64_t up_off;
    uint64_t inject_off;
};

struct htp_ple_desc {
    uint32_t enabled;
    uint32_t layer_idx;
    uint32_t conv_kernel;
    uint32_t conv_dilation;
    uint32_t slab_idx;
    uint32_t reserved0;
    uint64_t key_proj_off;
    uint64_t value_proj_off;
    uint64_t norm_key_off;
    uint64_t norm_query_off;
    uint64_t norm_conv_off;
    uint64_t conv_w_off;
};

struct htp_layer_desc {
    uint32_t layer_type;
    uint32_t layer_idx;
    uint32_t type_idx;
    uint32_t slab_idx;
    uint32_t expert_slab_idx;
    uint32_t expert_bits2;
    uint32_t expert_scale_dtype;
    uint32_t reserved0;
    uint64_t attn_norm_off;
    uint64_t ffn_norm_off;
    uint64_t gdn_ab_off;
    uint64_t gdn_conv_w_off;
    uint64_t gdn_alog_off;
    uint64_t gdn_dt_bias_off;
    uint64_t gdn_out_norm_off;
    uint64_t qsa_qnorm_off;
    uint64_t qsa_knorm_off;
    uint64_t router_w_off;
    struct htp_exl3_desc proj0;
    struct htp_exl3_desc proj1;
    struct htp_exl3_desc proj2;
    struct htp_exl3_desc out_proj;
    struct htp_exl3_desc shared_gate;
    struct htp_exl3_desc shared_up;
    struct htp_exl3_desc shared_down;
    uint64_t expert_base_off;
    uint64_t expert_stride_bytes;
    uint64_t expert_gate_rel;
    uint64_t expert_up_rel;
    uint64_t expert_down_rel;
    struct htp_hc_desc attn_hc;
    struct htp_hc_desc mlp_hc;
    struct htp_exl3_desc idx_proj;
    uint64_t shared_gate_w_off;
    uint64_t idx_qnorm_off;
    uint64_t idx_knorm_off;
    uint64_t qsa_k_cal_off;
    uint64_t reserved_pad;
};

struct htp_model_cfg {
    uint32_t magic;
    uint32_t version;
    uint32_t flags;
    uint32_t num_layers;
    uint32_t hidden_size;
    uint32_t vocab_size;
    uint32_t max_seq_len;
    uint32_t num_slabs;
    uint32_t gdn_layers;
    uint32_t gdn_k_heads;
    uint32_t gdn_v_heads;
    uint32_t gdn_head_dim;
    uint32_t gdn_conv_kernel;
    uint32_t qsa_layers;
    uint32_t qsa_heads;
    uint32_t qsa_kv_heads;
    uint32_t qsa_head_dim;
    uint32_t qsa_rope_theta_x100;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t moe_inter;
    uint32_t shared_inter;
    uint32_t rms_eps_bits;
    uint32_t embed_slab_idx;
    uint64_t embed_off;
    uint64_t final_norm_off;
    uint64_t state_bytes_required;
    struct htp_exl3_desc lm_head;
    uint32_t hc_mult;
    uint32_t hc_lowrank;
    uint32_t qsa_rotary_dim;
    uint32_t idx_heads;
    uint32_t idx_head_dim;
    uint32_t idx_budget;
    uint32_t idx_compress;
    uint32_t final_hc_slab;
    struct htp_hc_desc final_hc;
    struct htp_ple_desc ple;
    uint64_t reserved[10];
};

struct htp_infer_req {
    uint32_t magic;
    uint32_t op;
    uint32_t seq_id;
    uint32_t token_id;
    uint32_t pos;
    uint32_t temperature_bits;
    uint32_t top_k_sample;
    uint32_t flags;
    uint64_t rng_seed;
    uint32_t spoil_mask;
    uint32_t reserved[5];
};

struct htp_infer_resp {
    uint32_t magic;
    uint32_t op;
    uint32_t seq_id;
    int32_t status;
    uint32_t next_token_id;
    uint32_t top_logit_bits;
    uint32_t vtcm_kib;
    uint32_t clk_mhz;
    uint32_t workers_used;
    uint32_t slab_maps;
    uint64_t total_cycles;
    uint64_t attn_cycles;
    uint64_t moe_cycles;
    uint64_t lm_head_cycles;
    uint64_t qtimer_ticks;
    uint64_t logits_checksum;
    uint64_t reserved;
};

struct htp_infer_ring {
    /* Cache line 0 (0..63): DSP writes ONLY */
    volatile uint32_t magic;
    volatile uint32_t dsp_ready;
    volatile uint32_t resp_seq;
    uint32_t vtcm_kib;
    uint32_t clk_mhz;
    uint32_t active_workers;
    int32_t init_status;
    uint8_t pad0[36];
    /* Cache line 1 (64..127): Host writes ONLY (64B) */
    struct htp_infer_req req;
    /* Cache line 2 (128..191): Host writes ONLY (doorbell) */
    volatile uint32_t req_seq;
    uint8_t pad1[60];
    /* Cache lines 3..4 (192..287): DSP writes ONLY (96B) */
    struct htp_infer_resp resp;
    /* Cache lines 4..5 (288..383): DSP writes ONLY (verify payload + pad) */
    uint32_t verify_toks[HTP_MTP_MAX_VERIFY];
    uint32_t verify_logits[HTP_MTP_MAX_VERIFY];
    uint8_t pad2[32];
};

struct htp_pf_ddr_layout {
    uint32_t max_b;
    uint32_t e_sub;
    uint64_t in_emb_off;
    uint64_t ple_emb_off;
    uint64_t x_streams_off;
    uint64_t hc_normed_off;
    uint64_t hc_xquant_off;
    uint64_t hc_t_off;
    uint64_t hc_tq_off;
    uint64_t hc_post_off;
    uint64_t hc_xsc_off;
    uint64_t x_norm_off;
    uint64_t proj_buf_off;
    uint64_t kv_proj_off;
    uint64_t attn_out_off;
    uint64_t mlp_tmp_off;
    uint64_t shared_out_off;
    uint64_t shared_gate_off;
    uint64_t shared_up_off;
    uint64_t gdn_ab_off;
    uint64_t idx_qk_off;
    uint64_t idx_sel_blk_off;
    uint64_t router_logits_off;
    uint64_t topk_idx_off;
    uint64_t topk_w_off;
    uint64_t exp_tok_m_off;
    uint64_t exp_tok_w_off;
    uint64_t x_i8_off;
    uint64_t x_sc_off;
    uint64_t x_bias_off;
    uint64_t moe_part_off;
    uint64_t moe_w_gate_off;
    uint64_t moe_w_up_off;
    uint64_t moe_w_xi8_off;
    uint64_t moe_w_xsc_off;
    uint64_t moe_w_xbias_off;
    uint64_t ple_val_off;
    uint64_t rope_cos_off;
    uint64_t rope_sin_off;
    uint64_t total_bytes;
};

struct htp_state_layout {
    uint64_t gdn_s_off;
    uint64_t gdn_conv_off;
    uint64_t ple_conv_off;
    uint64_t qsa_k_off;
    uint64_t qsa_v_off;
    uint64_t qsa_ks_off;
    uint64_t qsa_vs_off;
    uint64_t idx_raw_k_off;
    uint64_t idx_pool_k_off;
    uint64_t input_emb_off;
    uint64_t ple_emb_off;
    uint64_t logits_off;
    uint32_t pf_max_b;
    uint32_t pf_pad;
    uint64_t pf_in_emb_off;
    uint64_t pf_ple_emb_off;
    uint64_t pf_ws_off;
    uint64_t pf_ws_bytes;
    uint64_t total_bytes;
};

struct htp_mtp_desc {
    uint32_t magic;
    uint32_t slab_idx;
    uint64_t pre_fc_norm_emb_off;
    uint64_t pre_fc_norm_hid_off;
    struct htp_exl3_desc fc_embedding;
    struct htp_exl3_desc fc_hidden;
    struct htp_hc_desc final_hc;
    struct htp_layer_desc layer;
};

struct htp_mtp_state_layout {
    uint64_t mtp_qsa_k_off;
    uint64_t mtp_qsa_v_off;
    uint64_t mtp_qsa_ks_off;
    uint64_t mtp_qsa_vs_off;
    uint64_t mtp_idx_raw_k_off;
    uint64_t mtp_idx_pool_k_off;
    uint64_t mtp_kv_end_off;
    uint64_t mtp_r_trunk_off;
    uint64_t mtp_r_draft_off;
    uint64_t mtp_verify_toks_off;
    uint64_t mtp_verify_logits_off;
    uint64_t mtp_gdn_s_alt_off;
    uint64_t mtp_gdn_replay_k_off;
    uint64_t mtp_gdn_replay_v_off;
    uint64_t mtp_gdn_replay_db_off;
    uint64_t mtp_gdn_conv_ring_off;
    uint64_t mtp_ple_conv_snap_off;
    uint64_t mtp_idx_raw_snap_off;
    uint64_t mtp_idx_raw_new_off;
    uint64_t mtp_own_idx_snap_off;
    uint64_t total_bytes;
};

#ifdef __cplusplus
static_assert(sizeof(struct htp_exl3_desc) == 48u, "htp_exl3_desc must be 48B.");
static_assert(sizeof(struct htp_slab_desc) == 24u, "htp_slab_desc must be 24B.");
static_assert(sizeof(struct htp_hc_desc) == 32u, "htp_hc_desc must be 32B.");
static_assert(sizeof(struct htp_ple_desc) == 72u, "htp_ple_desc must be 72B.");
static_assert(sizeof(struct htp_layer_desc) == 640u, "htp_layer_desc must be 640B.");
static_assert(sizeof(struct htp_model_cfg) == 384u, "htp_model_cfg must be 384B.");
static_assert(sizeof(struct htp_infer_req) == 64u, "htp_infer_req must be 64B.");
static_assert(sizeof(struct htp_infer_resp) == 96u, "htp_infer_resp must be 96B.");
static_assert(sizeof(struct htp_infer_ring) == 384u, "htp_infer_ring must be 384B.");
static_assert(__builtin_offsetof(struct htp_infer_ring, req) == 64u, "req CL1");
static_assert(__builtin_offsetof(struct htp_infer_ring, req_seq) == 128u, "req_seq CL2");
static_assert(__builtin_offsetof(struct htp_infer_ring, resp) == 192u, "resp CL3");
static_assert(sizeof(struct htp_prof_data) == 1024u, "htp_prof_data must be 1024B.");
static_assert(sizeof(struct htp_pf_ddr_layout) == 312u, "htp_pf_ddr_layout must be 312B.");
static_assert(sizeof(struct htp_state_layout) == 144u, "htp_state_layout must be 144B.");
static_assert(sizeof(struct htp_mtp_desc) == 792u, "htp_mtp_desc must be 792B.");
#else
_Static_assert(sizeof(struct htp_exl3_desc) == 48u, "htp_exl3_desc must be 48B.");
_Static_assert(sizeof(struct htp_slab_desc) == 24u, "htp_slab_desc must be 24B.");
_Static_assert(sizeof(struct htp_hc_desc) == 32u, "htp_hc_desc must be 32B.");
_Static_assert(sizeof(struct htp_ple_desc) == 72u, "htp_ple_desc must be 72B.");
_Static_assert(sizeof(struct htp_layer_desc) == 640u, "htp_layer_desc must be 640B.");
_Static_assert(sizeof(struct htp_model_cfg) == 384u, "htp_model_cfg must be 384B.");
_Static_assert(sizeof(struct htp_infer_req) == 64u, "htp_infer_req must be 64B.");
_Static_assert(sizeof(struct htp_infer_resp) == 96u, "htp_infer_resp must be 96B.");
_Static_assert(sizeof(struct htp_infer_ring) == 384u, "htp_infer_ring must be 384B.");
_Static_assert(__builtin_offsetof(struct htp_infer_ring, req) == 64u, "req CL1");
_Static_assert(__builtin_offsetof(struct htp_infer_ring, req_seq) == 128u, "req_seq CL2");
_Static_assert(__builtin_offsetof(struct htp_infer_ring, resp) == 192u, "resp CL3");
_Static_assert(sizeof(struct htp_prof_data) == 1024u, "htp_prof_data must be 1024B.");
_Static_assert(sizeof(struct htp_pf_ddr_layout) == 312u, "htp_pf_ddr_layout must be 312B.");
_Static_assert(sizeof(struct htp_state_layout) == 144u, "htp_state_layout must be 144B.");
_Static_assert(sizeof(struct htp_mtp_desc) == 792u, "htp_mtp_desc must be 792B.");
#endif

static inline uint64_t htp_align_up_u64(uint64_t v, uint64_t align) {
    const uint64_t mask = align - 1ULL;
    return (v + mask) & ~mask;
}

#define HTP_BITS2_Q4LH 33u

static inline uint64_t htp_exl3_supertile_bytes(uint32_t bits2) {
    return (bits2 == HTP_BITS2_Q4LH) ? 4224ULL : (512ULL * (uint64_t) bits2);
}

static inline uint32_t htp_exl3_supertile_vecs(uint32_t bits2) {
    return (bits2 == HTP_BITS2_Q4LH) ? 33u : (4u * bits2);
}

static inline int htp_is_chained_bits2(uint32_t bits2) {
    return bits2 <= 16u || bits2 == HTP_BITS2_Q4LH;
}

static inline void htp_exl3_tensor_suboffsets(
    uint32_t rows_n,
    uint32_t cols_k,
    uint32_t bits2,
    uint32_t scale_dtype,
    uint64_t *w_bytes_out,
    uint64_t *suh_rel_out,
    uint64_t *svh_rel_out,
    uint64_t *total_bytes_out
) {
    const uint64_t st_bytes = htp_exl3_supertile_bytes(bits2);
    const uint64_t w_b = (uint64_t) (cols_k / 128u) * (rows_n / 64u) * st_bytes;
    const uint64_t sb = (scale_dtype == 8u || scale_dtype == 9u) ? 2ULL : 4ULL;
    const uint64_t suh_rel = htp_align_up_u64(w_b, 256ULL);
    const uint64_t svh_rel = htp_align_up_u64(suh_rel + (uint64_t) cols_k * sb, 256ULL);
    const uint64_t tot = htp_align_up_u64(svh_rel + (uint64_t) rows_n * sb, 256ULL);
    *w_bytes_out = w_b;
    *suh_rel_out = suh_rel;
    *svh_rel_out = svh_rel;
    *total_bytes_out = tot;
}

static inline uint64_t htp_pf_bump(uint64_t *cur, uint64_t bytes) {
    const uint64_t off = *cur;
    *cur = htp_align_up_u64(off + bytes, 256ULL);
    return off;
}

static inline void htp_mtp_zero_layout(struct htp_mtp_state_layout *out) {
    uint8_t *p = (uint8_t *) out;
    for (uint32_t i = 0u; i < (uint32_t) sizeof(*out); ++i) { p[i] = 0u; }
}

static inline uint32_t htp_u32_max2(uint32_t a, uint32_t b) {
    return (a > b) ? a : b;
}

static inline void htp_compute_pf_ddr_layout(
    const struct htp_model_cfg *cfg,
    struct htp_pf_ddr_layout *out
) {
    uint32_t b = (cfg->hidden_size >= 2048u) ? HTP_PREFILL_MAX_B : HTP_PREFILL_MINI_B;
    if (cfg->max_seq_len > 0u && cfg->max_seq_len < b) { b = cfg->max_seq_len; }
    const uint32_t h = cfg->hidden_size;
    const uint32_t hcm = (cfg->hc_mult > 0u) ? cfg->hc_mult : 1u;
    const uint32_t hc_dim = hcm * h;
    const uint32_t gdn_k = cfg->gdn_k_heads * cfg->gdn_head_dim;
    const uint32_t gdn_v = cfg->gdn_v_heads * cfg->gdn_head_dim;
    const uint32_t qsa_q = cfg->qsa_heads * cfg->qsa_head_dim;
    const uint32_t qsa_kv = cfg->qsa_kv_heads * cfg->qsa_head_dim;
    const uint32_t exp_inter = htp_u32_max2(cfg->moe_inter, cfg->shared_inter);
    const uint32_t e_sub = (b < HTP_PREFILL_E_SUB) ? b : HTP_PREFILL_E_SUB;
    const uint32_t nw = 8u;
    const uint32_t max_proj = htp_u32_max2(hc_dim,
        htp_u32_max2(2u * gdn_k + 2u * gdn_v, 2u * qsa_q));
    const uint32_t max_kv = htp_u32_max2(2u * qsa_kv, 1u);
    const uint32_t max_attn = htp_u32_max2(gdn_v, qsa_q);
    const uint32_t idx_dim = (cfg->idx_heads + 1u) * cfg->idx_head_dim;
    uint64_t c = 0ULL;
    out->max_b = b;
    out->e_sub = e_sub;
    out->in_emb_off = htp_pf_bump(&c, (uint64_t) b * h * 4ULL);
    out->ple_emb_off = htp_pf_bump(&c, (uint64_t) b * h * 4ULL);
    out->x_streams_off = htp_pf_bump(&c, (uint64_t) b * hc_dim * 4ULL);
    out->hc_normed_off = htp_pf_bump(&c, (uint64_t) b * hc_dim * 4ULL);
    out->hc_xquant_off = htp_pf_bump(&c, (uint64_t) b * hc_dim * 2ULL);
    out->hc_t_off = htp_pf_bump(&c, (uint64_t) b * 264ULL * 4ULL);
    out->hc_tq_off = htp_pf_bump(&c, (uint64_t) b * 256ULL * 2ULL);
    out->hc_post_off = htp_pf_bump(&c, (uint64_t) b * 8ULL * 4ULL);
    out->hc_xsc_off = htp_pf_bump(&c, (uint64_t) b * 8ULL * 4ULL);
    out->x_norm_off = htp_pf_bump(&c, (uint64_t) b * h * 4ULL);
    out->proj_buf_off = htp_pf_bump(&c, (uint64_t) b * max_proj * 4ULL);
    out->kv_proj_off = htp_pf_bump(&c, (uint64_t) b * max_kv * 4ULL);
    out->attn_out_off = htp_pf_bump(&c, (uint64_t) b * max_attn * 4ULL);
    out->mlp_tmp_off = htp_pf_bump(&c, (uint64_t) b * h * 4ULL);
    out->shared_out_off = htp_pf_bump(&c, (uint64_t) b * h * 4ULL);
    out->shared_gate_off = htp_pf_bump(&c, (uint64_t) b * exp_inter * 4ULL);
    out->shared_up_off = htp_pf_bump(&c, (uint64_t) b * exp_inter * 4ULL);
    out->gdn_ab_off = htp_pf_bump(&c, (uint64_t) b * 128ULL * 4ULL);
    out->idx_qk_off = htp_pf_bump(&c, (uint64_t) b * idx_dim * 4ULL);
    out->idx_sel_blk_off = htp_pf_bump(&c, (uint64_t) b * 512ULL * 4ULL);
    out->router_logits_off = htp_pf_bump(&c, (uint64_t) b * HTP_INFER_MAX_EXPERTS * 4ULL);
    out->topk_idx_off = htp_pf_bump(&c, (uint64_t) b * HTP_INFER_MAX_TOPK * 4ULL);
    out->topk_w_off = htp_pf_bump(&c, (uint64_t) b * HTP_INFER_MAX_TOPK * 4ULL);
    out->exp_tok_m_off = htp_pf_bump(&c, (uint64_t) b * HTP_INFER_MAX_TOPK * 4ULL);
    out->exp_tok_w_off = htp_pf_bump(&c, (uint64_t) b * HTP_INFER_MAX_TOPK * 4ULL);
    out->x_i8_off = 0ULL;
    out->x_sc_off = 0ULL;
    out->x_bias_off = 0ULL;
    out->moe_part_off = htp_pf_bump(&c, (uint64_t) nw * b * h * 4ULL);
    out->moe_w_gate_off = 0ULL;
    out->moe_w_up_off = 0ULL;
    out->moe_w_xi8_off = 0ULL;
    out->moe_w_xsc_off = 0ULL;
    out->moe_w_xbias_off = 0ULL;
    out->ple_val_off = htp_pf_bump(&c, (uint64_t) b * h * 4ULL);
    out->rope_cos_off = htp_pf_bump(&c, (uint64_t) b * 128ULL * 4ULL);
    out->rope_sin_off = htp_pf_bump(&c, (uint64_t) b * 128ULL * 4ULL);
    out->total_bytes = htp_align_up_u64(c, 4096ULL);
}

static inline void htp_compute_mtp_state_layout(
    const struct htp_model_cfg *cfg,
    const struct htp_state_layout *base_lay,
    struct htp_mtp_state_layout *out
) {
    htp_mtp_zero_layout(out);
    if ((cfg->flags & HTP_MODEL_FLAG_MTP) == 0u || cfg->hidden_size == 0u) { return; }
    const uint64_t base = htp_align_up_u64(base_lay->pf_ws_off + base_lay->pf_ws_bytes, 4096ULL);
    const uint64_t kv_dim = (uint64_t) cfg->qsa_kv_heads * cfg->qsa_head_dim;
    const uint32_t kv_i8 = ((cfg->flags & HTP_MODEL_FLAG_KV_INT8) != 0u) ? 1u : 0u;
    const uint64_t kv_b = (uint64_t) cfg->max_seq_len * kv_dim * ((kv_i8 != 0u) ? 1ULL : 2ULL);
    const uint64_t ks_b = (uint64_t) cfg->max_seq_len * (kv_dim / 64ULL) * 2ULL;
    const uint64_t idx_cr = (cfg->idx_compress > 0u) ? (uint64_t) cfg->idx_compress : 0ULL;
    const uint64_t idx_nb = (idx_cr > 0ULL) ? ((uint64_t) cfg->max_seq_len / idx_cr) : 0ULL;
    const uint64_t dk = (uint64_t) cfg->idx_head_dim;
    const uint64_t hcm = (cfg->hc_mult > 0u) ? (uint64_t) cfg->hc_mult : 1ULL;
    const uint64_t hc_dim = hcm * cfg->hidden_size;
    const uint64_t k_dim = (uint64_t) cfg->gdn_k_heads * cfg->gdn_head_dim;
    const uint64_t v_dim = (uint64_t) cfg->gdn_v_heads * cfg->gdn_head_dim;
    const uint64_t conv_dim = 2ULL * k_dim + v_dim;
    const uint64_t taps = (cfg->gdn_conv_kernel > 1u) ? (cfg->gdn_conv_kernel - 1u) : 1u;
    const uint64_t ple_len = (cfg->ple.enabled != 0u && cfg->ple.conv_kernel > 1u)
        ? ((uint64_t) (cfg->ple.conv_kernel - 1u) * cfg->ple.conv_dilation) : 0ULL;
    const uint64_t r_steps = (uint64_t) (HTP_MTP_MAX_VERIFY - 1u);
    uint64_t c = base;
    out->mtp_qsa_k_off = htp_pf_bump(&c, kv_b);
    out->mtp_qsa_v_off = htp_pf_bump(&c, kv_b);
    out->mtp_qsa_ks_off = (kv_i8 != 0u) ? htp_pf_bump(&c, ks_b) : 0ULL;
    out->mtp_qsa_vs_off = (kv_i8 != 0u) ? htp_pf_bump(&c, ks_b) : 0ULL;
    out->mtp_idx_raw_k_off = (idx_cr > 0ULL && dk > 0ULL) ? htp_pf_bump(&c, idx_cr * dk * 4ULL) : 0ULL;
    out->mtp_idx_pool_k_off = (idx_nb > 0ULL && dk > 0ULL) ? htp_pf_bump(&c, idx_nb * dk * 2ULL) : 0ULL;
    out->mtp_kv_end_off = c;
    out->mtp_r_trunk_off = htp_pf_bump(&c, (uint64_t) HTP_MTP_MAX_VERIFY * hc_dim * 4ULL);
    out->mtp_r_draft_off = htp_pf_bump(&c, hc_dim * 4ULL);
    out->mtp_verify_toks_off = htp_pf_bump(&c, (uint64_t) HTP_MTP_MAX_VERIFY * 4ULL);
    out->mtp_verify_logits_off = htp_pf_bump(&c, (uint64_t) HTP_MTP_MAX_VERIFY * 4ULL);
    out->mtp_gdn_s_alt_off = htp_pf_bump(&c,
        (uint64_t) cfg->gdn_layers * cfg->gdn_v_heads * cfg->gdn_head_dim * cfg->gdn_head_dim * 4ULL);
    out->mtp_gdn_replay_k_off = htp_pf_bump(&c, (uint64_t) cfg->gdn_layers * r_steps * k_dim * 4ULL);
    out->mtp_gdn_replay_v_off = htp_pf_bump(&c, (uint64_t) cfg->gdn_layers * r_steps * v_dim * 4ULL);
    out->mtp_gdn_replay_db_off = htp_pf_bump(&c,
        (uint64_t) cfg->gdn_layers * r_steps * 2ULL * cfg->gdn_v_heads * 4ULL);
    out->mtp_gdn_conv_ring_off = htp_pf_bump(&c,
        (uint64_t) cfg->gdn_layers * (taps + r_steps) * conv_dim * 4ULL);
    out->mtp_ple_conv_snap_off = (ple_len > 0ULL)
        ? htp_pf_bump(&c, ple_len * hc_dim * 4ULL) : 0ULL;
    out->mtp_idx_raw_snap_off = (idx_cr > 0ULL && dk > 0ULL)
        ? htp_pf_bump(&c, (uint64_t) cfg->qsa_layers * idx_cr * dk * 4ULL) : 0ULL;
    out->mtp_idx_raw_new_off = (idx_cr > 0ULL && dk > 0ULL)
        ? htp_pf_bump(&c, (uint64_t) cfg->qsa_layers * HTP_MTP_MAX_VERIFY * dk * 4ULL) : 0ULL;
    out->mtp_own_idx_snap_off = (idx_cr > 0ULL && dk > 0ULL)
        ? htp_pf_bump(&c, idx_cr * dk * 4ULL) : 0ULL;
    out->total_bytes = htp_align_up_u64(c - base, 4096ULL);
}

static inline void htp_compute_state_layout(
    const struct htp_model_cfg *cfg,
    struct htp_state_layout *out
) {
    const uint64_t k_dim = (uint64_t) cfg->gdn_k_heads * cfg->gdn_head_dim;
    const uint64_t v_dim = (uint64_t) cfg->gdn_v_heads * cfg->gdn_head_dim;
    const uint64_t conv_dim = 2ULL * k_dim + v_dim;
    const uint64_t conv_taps = (cfg->gdn_conv_kernel > 1u) ? (cfg->gdn_conv_kernel - 1u) : 1u;
    const uint64_t s_layer_bytes = (uint64_t) cfg->gdn_v_heads * cfg->gdn_head_dim *
        cfg->gdn_head_dim * 4ULL;
    const uint64_t c_layer_bytes = conv_dim * conv_taps * 4ULL;
    const uint64_t hcm = (cfg->hc_mult > 0u) ? (uint64_t) cfg->hc_mult : 1ULL;
    const uint64_t ple_len = (cfg->ple.enabled != 0u && cfg->ple.conv_kernel > 1u)
        ? ((uint64_t) (cfg->ple.conv_kernel - 1u) * cfg->ple.conv_dilation) : 0ULL;
    const uint64_t ple_bytes = ple_len * hcm * cfg->hidden_size * 4ULL;
    const uint64_t qsa_kv_dim = (uint64_t) cfg->qsa_kv_heads * cfg->qsa_head_dim;
    const uint32_t kv_i8 = ((cfg->flags & HTP_MODEL_FLAG_KV_INT8) != 0u) ? 1u : 0u;
    const uint64_t kv_elem = (kv_i8 != 0u) ? 1ULL : 2ULL;
    const uint64_t kv_layer_bytes = (uint64_t) cfg->max_seq_len * qsa_kv_dim * kv_elem;
    const uint64_t ks_layer_bytes = (kv_i8 != 0u)
        ? ((uint64_t) cfg->max_seq_len * (qsa_kv_dim / 64ULL) * 2ULL) : 0ULL;
    const uint64_t idx_cr = (cfg->idx_compress > 0u) ? (uint64_t) cfg->idx_compress : 0ULL;
    const uint64_t idx_raw_b = (idx_cr > 0ULL && cfg->idx_head_dim > 0u)
        ? ((uint64_t) cfg->qsa_layers * idx_cr * cfg->idx_head_dim * 4ULL) : 0ULL;
    const uint64_t idx_nb = (idx_cr > 0ULL) ? ((uint64_t) cfg->max_seq_len / idx_cr) : 0ULL;
    const uint64_t idx_pool_b = (idx_nb > 0ULL && cfg->idx_head_dim > 0u)
        ? ((uint64_t) cfg->qsa_layers * idx_nb * cfg->idx_head_dim * 2ULL) : 0ULL;
    out->gdn_s_off = 0ULL;
    out->gdn_conv_off = htp_align_up_u64((uint64_t) cfg->gdn_layers * s_layer_bytes, 256ULL);
    out->ple_conv_off = htp_align_up_u64(
        out->gdn_conv_off + (uint64_t) cfg->gdn_layers * c_layer_bytes, 256ULL
    );
    out->qsa_k_off = htp_align_up_u64(out->ple_conv_off + ple_bytes, 256ULL);
    out->qsa_v_off = htp_align_up_u64(
        out->qsa_k_off + (uint64_t) cfg->qsa_layers * kv_layer_bytes, 256ULL
    );
    uint64_t cur = htp_align_up_u64(
        out->qsa_v_off + (uint64_t) cfg->qsa_layers * kv_layer_bytes, 256ULL
    );
    out->qsa_ks_off = (kv_i8 != 0u) ? cur : 0ULL;
    if (kv_i8 != 0u) {
        cur = htp_align_up_u64(cur + (uint64_t) cfg->qsa_layers * ks_layer_bytes, 256ULL);
    }
    out->qsa_vs_off = (kv_i8 != 0u) ? cur : 0ULL;
    if (kv_i8 != 0u) {
        cur = htp_align_up_u64(cur + (uint64_t) cfg->qsa_layers * ks_layer_bytes, 256ULL);
    }
    out->idx_raw_k_off = (idx_raw_b > 0ULL) ? cur : 0ULL;
    if (idx_raw_b > 0ULL) { cur = htp_align_up_u64(cur + idx_raw_b, 256ULL); }
    out->idx_pool_k_off = (idx_pool_b > 0ULL) ? cur : 0ULL;
    if (idx_pool_b > 0ULL) { cur = htp_align_up_u64(cur + idx_pool_b, 256ULL); }
    out->input_emb_off = cur;
    cur = htp_align_up_u64(cur + (uint64_t) cfg->hidden_size * 4ULL, 256ULL);
    out->ple_emb_off = cur;
    cur = htp_align_up_u64(cur + (uint64_t) cfg->hidden_size * 4ULL, 256ULL);
    out->logits_off = cur;
    uint64_t end_b = htp_align_up_u64(cur + (uint64_t) cfg->vocab_size * 4ULL, 4096ULL);
    out->pf_max_b = 0u;
    out->pf_pad = 0u;
    out->pf_in_emb_off = 0ULL;
    out->pf_ple_emb_off = 0ULL;
    out->pf_ws_off = 0ULL;
    out->pf_ws_bytes = 0ULL;
    if ((cfg->flags & HTP_MODEL_FLAG_REAL_QWEN4) != 0u && cfg->hidden_size > 0u) {
        struct htp_pf_ddr_layout pfl;
        htp_compute_pf_ddr_layout(cfg, &pfl);
        out->pf_max_b = pfl.max_b;
        out->pf_ws_off = end_b;
        out->pf_ws_bytes = pfl.total_bytes;
        out->pf_in_emb_off = end_b + pfl.in_emb_off;
        out->pf_ple_emb_off = end_b + pfl.ple_emb_off;
        end_b = htp_align_up_u64(end_b + pfl.total_bytes, 4096ULL);
        if ((cfg->flags & HTP_MODEL_FLAG_MTP) != 0u) {
            struct htp_mtp_state_layout ml;
            htp_compute_mtp_state_layout(cfg, out, &ml);
            end_b += ml.total_bytes;
        }
    }
    out->total_bytes = end_b;
}

#endif /* HEXLIGHT_HTP_INFER_PROTO_H */
