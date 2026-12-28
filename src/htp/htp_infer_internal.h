#ifndef HEXLIGHT_HTP_INFER_INTERNAL_H
#define HEXLIGHT_HTP_INFER_INTERNAL_H

/* Shared internal runtime state and job dispatch declarations for decode & batched prefill. */

#include <hexagon_types.h>

#include "hexlight_htp_iface.h"
#include "htp_cdsp_abi.h"
#include "htp_infer_proto.h"
#include "htp_math_pure.h"
#include "htp_v81_internal.h"

#define INF_SIG_WORK 1u
#define INF_SIG_EXIT 2u
#define INF_SIG_DONE 1u

#define INF_JOB_EXL3_GEMV 1u
#define INF_JOB_GDN_HEADS 2u
#define INF_JOB_QSA_HEADS 3u
#define INF_JOB_HVX_LOCK 4u
#define INF_JOB_HVX_UNLOCK 5u
#define INF_JOB_MOE_EXPERTS 6u
#define INF_JOB_RMSNORM 7u
#define INF_JOB_F32_GEMV 8u
#define INF_JOB_GDN_CONV 9u
#define INF_JOB_QSA_PREP 10u
#define INF_JOB_VEC_ADD 11u
#define INF_JOB_SILU_MUL 12u
#define INF_JOB_ARGMAX 13u
#define INF_JOB_SHARED_EXPERT 14u
#define INF_JOB_F16_GEMV 15u
#define INF_JOB_F32_TO_F16 16u
#define INF_JOB_HC_COMBINE 17u
#define INF_JOB_HC_APPLY 18u
#define INF_JOB_SCALE_VEC 19u
#define INF_JOB_PLE_CONV4 20u
#define INF_JOB_HC_NORM 21u
#define INF_JOB_HC_SILU_F16 22u
#define INF_JOB_LM_HEAD_GREEDY 23u
#define INF_JOB_HC_MIX 24u
#define INF_JOB_PLE_GATE 25u
#define INF_JOB_IDX_SCORE 26u

#define INF_JOB_PF_BASE 32u
#define INF_JOB_PF_INIT 32u
#define INF_JOB_PF_EXL3_GEMM 33u
#define INF_JOB_PF_HC_MIX_I8 34u
#define INF_JOB_PF_HC_MIX_F16 35u
#define INF_JOB_PF_HC_APPLY 36u
#define INF_JOB_PF_F16_GEMM 37u
#define INF_JOB_PF_PLE_GATE 38u
#define INF_JOB_PF_PLE_CONV4 39u
#define INF_JOB_PF_GDN_CONV 40u
#define INF_JOB_PF_GDN_HEADS 41u
#define INF_JOB_PF_QSA_PREP 42u
#define INF_JOB_PF_IDX_PREP 43u
#define INF_JOB_PF_QSA_HEADS 44u
#define INF_JOB_PF_SILU_MUL 45u
#define INF_JOB_PF_SHARED_GATE_SCALE 46u
#define INF_JOB_PF_ROUTER_TOPK 47u
#define INF_JOB_PF_MOE_EXPERTS 48u
#define INF_JOB_HMX_LOCK 49u
#define INF_JOB_HMX_UNLOCK 50u
#define INF_JOB_PF_HMX_Q4S 51u
#define INF_JOB_PF_HMX_F16 52u
#define INF_JOB_PF_HMX_HC_I8 53u
#define INF_JOB_PF_HMX_MOE 54u
#define INF_JOB_PF_HMX_GDN 55u
#define INF_JOB_PF_HMX_QSA 56u
#define INF_JOB_PF_CACHE_CLEAN 57u
#define INF_JOB_PF_LM_HEAD_GREEDY 58u
#define INF_JOB_MTP_PF_PRE_NORM 59u
#define INF_JOB_MTP_PF_ADD_EMB 60u
#define INF_JOB_MTP_GDN_REPLAY 61u
#define INF_JOB_MTP_GDN_VERIFY 62u
#define INF_JOB_PF_SHARED_EXPERT 63u

#define INF_SCRATCH_MAX_H 2048u
#define INF_SCRATCH_MAX_PROJ 12288u
#define INF_SCRATCH_MAX_KV 2048u
#define INF_SCRATCH_MAX_ATTN 4096u
#define INF_SCRATCH_MAX_EXP 512u
#define INF_SCRATCH_MAX_ROUT 256u
#define INF_SCRATCH_MAX_LOGITS 4096u
#define INF_SAMPLE_TOPK_MAX 64u
#define INF_VTCM_TARGET (8u * 1024u * 1024u)
#define INF_CHAIN_SLOT_VECS (8u * HTP_TILE_SLOT_VECS)
#define INF_CHAIN_WORKER_VECS (2u * INF_CHAIN_SLOT_VECS + 4u)

struct htp_moe_worker_scratch {
    float x_rot[INF_SCRATCH_MAX_H];
    float y_pre[INF_SCRATCH_MAX_H];
    float exp_gate[INF_SCRATCH_MAX_EXP];
    float exp_up[INF_SCRATCH_MAX_EXP];
    float exp_out[INF_SCRATCH_MAX_H];
    float moe_part[INF_SCRATCH_MAX_H];
    uint8_t bank_pad[512];
} __attribute__((aligned(128)));

struct htp_infer_vtcm_scratch {
    float x_cur[INF_SCRATCH_MAX_H];
    float x_norm[INF_SCRATCH_MAX_H];
    float proj_buf[INF_SCRATCH_MAX_PROJ];
    float kv_proj[INF_SCRATCH_MAX_KV];
    float attn_out[INF_SCRATCH_MAX_ATTN];
    float mlp_tmp[INF_SCRATCH_MAX_H];
    float gdn_ab[128];
    float router_logits[INF_SCRATCH_MAX_ROUT];
    float moe_acc[INF_SCRATCH_MAX_H];
    float exp_gate[INF_SCRATCH_MAX_EXP];
    float exp_up[INF_SCRATCH_MAX_EXP];
    float exp_out[INF_SCRATCH_MAX_H];
    float logits_chunk[INF_SCRATCH_MAX_LOGITS];
    uint32_t topk_idx[HTP_INFER_MAX_TOPK];
    float topk_w[HTP_INFER_MAX_TOPK];
    uint32_t samp_tok[INF_SAMPLE_TOPK_MAX];
    float samp_val[INF_SAMPLE_TOPK_MAX];
    float reduce_tmp[HTP_MAX_WORKERS];
    uint32_t arg_tok[HTP_MAX_WORKERS];
    float rope_cos[128];
    float rope_sin[128];
    float x_streams[4u * INF_SCRATCH_MAX_H];
    float hc_normed[4u * INF_SCRATCH_MAX_H];
    float hc_w[4u * INF_SCRATCH_MAX_H];
    float hc_t[264];
    float hc_post[24];
    float ple_val[INF_SCRATCH_MAX_H];
    float idx_qk[640];
    uint32_t idx_sel_blocks[512];
    float idx_sel_scores[512];
    uint16_t f16_x_tmp[4u * INF_SCRATCH_MAX_H];
    struct htp_moe_worker_scratch moe_w[HTP_MAX_WORKERS];
} __attribute__((aligned(128)));

_Static_assert(
    (sizeof(struct htp_moe_worker_scratch) % 4096u) == 512u,
    "moe_w worker scratch must stagger VTCM banks by 512B."
);
_Static_assert(
    sizeof(struct htp_infer_vtcm_scratch) <= 1024u * 1024u,
    "VTCM infer scratch must fit in 1 MiB block."
);
_Static_assert(
    (__builtin_offsetof(struct htp_infer_vtcm_scratch, moe_w) % 128u) == 0u,
    "moe_w must stay 128B aligned."
);

struct htp_inf_slab_state {
    int32_t fd;
    uint32_t flags;
    uint64_t size_bytes;
    uint8_t *mapped_va;
    uint32_t is_mapped;
};

struct htp_inf_worker {
    qurt_thread_t tid;
    qurt_anysignal_t wake_sig;
    uint32_t worker_id;
    uint32_t job_kind;
    uint32_t begin_idx;
    uint32_t end_idx;
    uint32_t active;
    uint32_t hvx_locked;
};

typedef struct htp_moe_worker_scratch htp_moe_worker_scratch_t;
typedef struct htp_infer_vtcm_scratch htp_infer_vtcm_scratch_t;
typedef struct htp_inf_worker htp_inf_worker_t;
typedef struct htp_hc_desc htp_hc_desc_t;
typedef struct htp_exl3_desc htp_exl3_desc_t;
typedef struct htp_layer_desc htp_layer_desc_t;
typedef struct htp_infer_req htp_infer_req_t;
typedef struct htp_infer_resp htp_infer_resp_t;

struct htp_inf_ctx {
    struct htp_model_cfg cfg;
    struct htp_layer_desc layers[HTP_INFER_MAX_LAYERS];
    struct htp_inf_slab_state slabs[HTP_INFER_MAX_SLABS];
    struct htp_state_layout layout;
    struct htp_mtp_state_layout mtp_lay;
    struct htp_pf_ddr_layout pf_lay;
    htp_vtcm_workspace_t *ws;
    struct htp_infer_vtcm_scratch *sc;
    htp_vec_u *chain_buf;
    struct htp_worker_xcache *xcache;
    htp_worker_stage_t *stage;
    htp_pf_worker_vtcm_t *pf_vtcm;
    uint8_t *pf_shared_vtcm;
    unsigned int vtcm_ctx_id;
    uint32_t vtcm_kib;
    uint32_t clk_mhz;
    uint32_t num_workers;
    uint32_t cur_nw;
    uint8_t *state_buf;
    uint8_t *pf_ws;
    uint32_t state_len;
    struct htp_infer_ring *ring;
    struct htp_infer_req cur_req;
    struct htp_exl3_desc cur_desc;
    const uint8_t *cur_tiles;
    const float *cur_x_in;
    const uint8_t *cur_suh;
    const uint8_t *cur_svh;
    float *cur_y_out;
    const uint8_t *cur_exp_base;
    const float *cur_vec_a;
    const float *cur_vec_b;
    float *cur_vec_out;
    uint32_t cur_op_cols;
    float cur_rms_eps;
    float cur_rms_inv;
    uint32_t cur_conv_dim;
    uint32_t cur_conv_kern;
    float *cur_conv_hist;
    const float *cur_conv_w;
    const float *cur_qsa_qn;
    const float *cur_qsa_kn;
    uint32_t cur_active_ew;
    uint32_t cur_fused_out;
    uint32_t cur_rows_chunk;
    uint32_t cur_sn_base;
    uint32_t cur_full_sn;
    uint32_t cur_spoil;
    uint32_t last_bits2;
    uint32_t cur_pos;
    const struct htp_layer_desc *cur_layer;
    const float *cur_embed_src;
    const float *cur_epi_norm_w;
    float *cur_epi_res_dst;
    float *cur_epi_norm_out;
    uint32_t x_norm_ready;
    uint32_t rope_cached_pos;
    uint32_t cur_qsa_half;
    uint32_t cur_qsa_rot_dim;
    float rope_inv_freq[128];
    uint32_t cur_kv_int8;
    const float *cur_qsa_kcal;
    const uint32_t *cur_idx_sel;
    uint32_t cur_idx_nsel;
    uint32_t cur_idx_tail;
    const uint16_t *cur_idx_pool;
    uint32_t cur_idx_b0;
    const float *cur_hc_normed;
    const float *cur_hc_w;
    float *cur_hc_streams;
    const float *cur_hc_post;
    float cur_scale_alpha;
    const float *cur_ple_h0;
    const float *cur_ple_h1;
    const float *cur_ple_h2;
    float *cur_ple_ring;
    const float *cur_hc_pending_y;
    const struct htp_hc_desc *cur_hc_desc;
    const uint8_t *cur_hc_base;
    uint32_t cur_hc_fused_inj;
    uint32_t slab_maps_cnt;
    int32_t active_delayed_slab;
    uint32_t pf_b;
    uint32_t pf_pos0;
    uint32_t pf_m0;
    uint32_t pf_m_cnt;
    uint32_t pf_in_stride;
    uint32_t pf_out_stride;
    uint32_t pf_blk_count;
    const float *pf_x_in;
    float *pf_y_out;
    const float *pf_hc_pending_y;
    uint32_t pf_qsa_n_groups;
    uint32_t pf_qsa_g_sz;
    uint32_t pf_moe_exp_off[HTP_INFER_MAX_EXPERTS];
    uint32_t pf_moe_exp_cnt[HTP_INFER_MAX_EXPERTS];
    uint32_t pf_moe_active[HTP_INFER_MAX_EXPERTS];
    uint32_t pf_moe_n_active;
    volatile uint32_t pf_moe_next_exp;
    uint32_t pf_moe_et_slot[HTP_MTP_MAX_VERIFY * HTP_INFER_MAX_TOPK];
    volatile uint32_t pf_moe_next_down;
    unsigned int *hmx_busy;
    uint32_t hmx_locked;
    uint32_t pf_moe_n_hot;
    uint32_t pf_moe_hot_done;
    uint32_t pf_hmx_n_items;
    uint32_t pf_hmx_stride_k;
    const uint8_t *pf_hmx_w_ptr;
    const float *pf_hmx_w_sc;
    volatile uint32_t pf_hmx_next_item;
    uint32_t gdn_s_use_alt;
    uint32_t mtp_verify_mode;
    uint32_t cur_qsa_use_mtp;
    uint32_t cur_rope_pos_off;
    uint32_t cur_mtp_flags;
    uint32_t cur_mtp_rb_steps;
    const float *cur_mtp_emb_src;
    const float *cur_mtp_r_src;
    const float *cur_mtp_norm_emb;
    const float *cur_mtp_norm_hid;
    uint32_t cur_mtp_b;
    uint32_t cur_mtp_pos0;
    struct htp_inf_worker workers[HTP_MAX_WORKERS];
    qurt_anysignal_t done_sig;
    volatile uint32_t pending;
    volatile uint32_t bar_count;
    volatile uint32_t bar_sense;
    volatile uint32_t step_spin;
    volatile uint32_t job_gen;
    uint64_t gemv_cycles;
    uint32_t active;
    uint32_t prof_en;
    struct htp_prof_data prof;
};

extern struct htp_inf_ctx g_inf;

static inline float *htp_inf_gdn_s_live_ptr(uint32_t type_idx) {
    const uint64_t off = (g_inf.gdn_s_use_alt != 0u)
        ? g_inf.mtp_lay.mtp_gdn_s_alt_off : g_inf.layout.gdn_s_off;
    const uint64_t s_elts = (uint64_t) g_inf.cfg.gdn_v_heads *
        g_inf.cfg.gdn_head_dim * g_inf.cfg.gdn_head_dim;
    return (float *) (g_inf.state_buf + off) + (uint64_t) type_idx * s_elts;
}

static inline float *htp_inf_gdn_s_alt_ptr(uint32_t type_idx) {
    const uint64_t off = (g_inf.gdn_s_use_alt != 0u)
        ? g_inf.layout.gdn_s_off : g_inf.mtp_lay.mtp_gdn_s_alt_off;
    const uint64_t s_elts = (uint64_t) g_inf.cfg.gdn_v_heads *
        g_inf.cfg.gdn_head_dim * g_inf.cfg.gdn_head_dim;
    return (float *) (g_inf.state_buf + off) + (uint64_t) type_idx * s_elts;
}

static inline uint64_t htp_inf_qsa_k_off(void) {
    return (g_inf.cur_qsa_use_mtp != 0u)
        ? g_inf.mtp_lay.mtp_qsa_k_off : g_inf.layout.qsa_k_off;
}

static inline uint64_t htp_inf_qsa_v_off(void) {
    return (g_inf.cur_qsa_use_mtp != 0u)
        ? g_inf.mtp_lay.mtp_qsa_v_off : g_inf.layout.qsa_v_off;
}

static inline uint64_t htp_inf_qsa_ks_off(void) {
    return (g_inf.cur_qsa_use_mtp != 0u)
        ? g_inf.mtp_lay.mtp_qsa_ks_off : g_inf.layout.qsa_ks_off;
}

static inline uint64_t htp_inf_qsa_vs_off(void) {
    return (g_inf.cur_qsa_use_mtp != 0u)
        ? g_inf.mtp_lay.mtp_qsa_vs_off : g_inf.layout.qsa_vs_off;
}

static inline uint64_t htp_inf_idx_raw_k_off(void) {
    return (g_inf.cur_qsa_use_mtp != 0u)
        ? g_inf.mtp_lay.mtp_idx_raw_k_off : g_inf.layout.idx_raw_k_off;
}

static inline uint64_t htp_inf_idx_pool_k_off(void) {
    return (g_inf.cur_qsa_use_mtp != 0u)
        ? g_inf.mtp_lay.mtp_idx_pool_k_off : g_inf.layout.idx_pool_k_off;
}

const uint8_t *htp_inf_slab_ptr(uint32_t slab_idx);
void htp_inf_dispatch(uint32_t job_kind, uint32_t count, uint32_t base_off);
void htp_inf_worker_barrier(uint32_t nw);
void htp_inf_cache_clean(const void *ptr, uint32_t bytes, qurt_mem_cache_op_t op);
int htp_inf_cache_clean_all(void);
uint32_t htp_inf_scale_bytes(uint32_t scale_dtype);
void htp_inf_prof_mark(uint32_t slot, uint64_t t0, uint32_t aux_inc);
void htp_inf_idx_norm_rope(
    float *v,
    const float *nw,
    uint32_t dk,
    uint32_t rot_dim,
    uint32_t pos,
    float eps
);
void htp_inf_run_rmsnorm(
    const float *x,
    const float *w,
    uint32_t n,
    float eps,
    float *out
);
void htp_inf_run_vec_add(float *dst, const float *src, uint32_t n);
void htp_inf_run_hc_apply(const float *y);
AEEResult htp_inf_run_hc_mix(
    uint32_t slab_idx,
    const htp_hc_desc_t *hc,
    uint32_t use_combine,
    float *out_mixed
);
AEEResult htp_inf_exl3_gemv_slice(
    const htp_exl3_desc_t *d,
    const float *x_in,
    uint32_t sn_chunk0,
    uint32_t chunk_rows,
    float *y_out
);
AEEResult htp_inf_run_qsa_layer(const htp_layer_desc_t *ld);
AEEResult htp_inf_run_moe_layer(const htp_layer_desc_t *ld);
AEEResult htp_inf_run_lm_head_greedy(
    uint32_t *tok_out,
    float *logit_out,
    uint64_t *cksum_out
);
void htp_pf_exec_worker_job(const htp_inf_worker_t *w, uint32_t u, uint32_t bp);
void htp_pf_hmx_exec_worker_job(const htp_inf_worker_t *w, uint32_t u, uint32_t bp);
uint32_t htp_pf_hmx_q4s_chunk_m(const htp_exl3_desc_t *d);
uint32_t htp_pf_bp_clean(const void *ptr, uint32_t bytes, qurt_mem_cache_op_t op);
AEEResult htp_pf_exl3_gemm(
    const htp_exl3_desc_t *d,
    const float *x_in,
    uint32_t in_stride,
    float *y_out,
    uint32_t out_stride
);
AEEResult htp_pf_run_hc_mix(
    uint32_t slab_idx,
    const htp_hc_desc_t *hc,
    uint32_t use_combine,
    float *out_mixed
);
AEEResult htp_pf_run_ple_layer(void);
AEEResult htp_pf_run_gdn_layer(const htp_layer_desc_t *ld, uint32_t is_last);
AEEResult htp_pf_run_qsa_layer(const htp_layer_desc_t *ld, uint32_t is_last);
AEEResult htp_pf_run_moe_layer(const htp_layer_desc_t *ld);
AEEResult htp_inf_exec_prefill(htp_infer_resp_t *resp);
void htp_mtp_exec_worker_job(const htp_inf_worker_t *w, uint32_t u, uint32_t bp);
void htp_mtp_snapshot_gdn_conv(
    uint32_t type_idx,
    const float *proj,
    uint32_t proj_s,
    uint32_t b,
    uint32_t conv_dim,
    uint32_t taps,
    const float *conv_hist
);
void htp_mtp_snapshot_qsa_idx(
    uint32_t type_idx,
    const float *qk,
    uint32_t idx_stride,
    uint32_t b
);
AEEResult htp_mtp_pf_populate_kv(uint32_t b, uint32_t pos0, uint32_t mtp_flags);
AEEResult htp_inf_exec_mtp_draft(htp_infer_resp_t *resp);
AEEResult htp_inf_exec_verify(htp_infer_resp_t *resp);
AEEResult htp_inf_exec_rollback(htp_infer_resp_t *resp);

#endif /* HEXLIGHT_HTP_INFER_INTERNAL_H */
