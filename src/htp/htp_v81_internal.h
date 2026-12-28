#ifndef HEXLIGHT_HTP_V81_INTERNAL_H
#define HEXLIGHT_HTP_V81_INTERNAL_H

/* Internal shared Hexagon v81 VTCM, UDMA, HVX, and HMX kernel declarations. */

#include <hexagon_types.h>

#include "htp_cdsp_abi.h"
#include "htp_infer_proto.h"
#include "htp_protocol.h"

#define HTP_MAX_K 16384u
#define HTP_MAX_N 16384u
#define HTP_MAX_PREFILL_K 4096u
#define HTP_WORKER_STACK_BYTES 16384u
#define HTP_VTCM_ALLOC_BYTES (1024u * 1024u)
#define HTP_TILE_SLOT_VECS 65u
#define HTP_XCACHE_MAX_SK 32u

#define HTP_EXL3_MUL1_CONST 0x83DCD12Du
#define HTP_EXL3_C_MUL1 0.00676727294921875f
#define HTP_EXL3_D_MUL1 -10.3828125f
#define HTP_EXL3_B_MUL1 -3.453125f
#define HTP_EXL3_C_MUL1_4X 0.027069091796875f
#define HTP_EXL3_I8_BIAS_RATIO \
    ((HTP_EXL3_B_MUL1 + 1.5f * HTP_EXL3_C_MUL1) / HTP_EXL3_C_MUL1_4X)
#define HTP_EXL3_INV_SQRT128 0.08838834764831845f
#define HTP_EXL3_FRAC_MASK 0xAAAAu

#define HTP_ASSERT(cond) \
    do { \
        if (!(cond)) { \
            __builtin_trap(); \
        } \
    } while (0)

struct htp_bit_window {
    uint8_t w_lo;
    uint8_t w_hi;
    uint8_t sh_l;
    uint8_t sh_r;
};

typedef union {
    HVX_Vector v;
    uint32_t w[32];
    int32_t i[32];
    float f[32];
    uint16_t h[64];
    int8_t b[128];
} __attribute__((aligned(128))) htp_vec_u;

struct htp_udma_desc0 {
    void *next;
    uint32_t cfg;
    void *src;
    void *dst;
} __attribute__((aligned(32)));

struct htp_worker_vtcm {
    htp_vec_u tile_buf[2][HTP_TILE_SLOT_VECS];
    htp_vec_u x_kvecs_f32[16];
    htp_vec_u x_kvecs_i8[4];
    htp_vec_u x_scale_vec;
    htp_vec_u x_bias_vec;
    htp_vec_u acc_vecs[16];
    htp_vec_u pair_buf[16];
    htp_vec_u tmp_buf[16];
    htp_vec_u hmx_tiles[8][16];
    float y_prefill_blk[HTP_PREFILL_M][64];
    struct htp_udma_desc0 desc[2];
    uint8_t pad_end[3520];
} __attribute__((aligned(128)));

struct htp_worker_xcache {
    htp_vec_u x_f32[HTP_XCACHE_MAX_SK][16];
    htp_vec_u x_bias[HTP_XCACHE_MAX_SK];
    htp_vec_u x_i8[HTP_XCACHE_MAX_SK][4];
    htp_vec_u x_scale[HTP_XCACHE_MAX_SK];
    uint8_t bank_pad[512];
} __attribute__((aligned(128)));

struct htp_worker_stage {
    htp_vec_u buf[2][512];
    htp_vec_u aux[12];
    htp_vec_u scratch[4];
    uint8_t bank_pad[2560];
} __attribute__((aligned(128)));

struct htp_pf_worker_vtcm {
    htp_vec_u w_u8[8][64];
    htp_vec_u acc_m[HTP_PREFILL_VTCM_M][16];
    uint8_t bank_pad[512];
} __attribute__((aligned(128)));

struct htp_pf_exl3_params {
    const uint8_t *packed_tiles;
    const uint8_t *svh_raw;
    const htp_vec_u *x_i8;
    const htp_vec_u *x_sc;
    const htp_vec_u *x_bias;
    float *y_out;
    float *moe_dst;
    const uint32_t *moe_m;
    const float *moe_w;
    uint32_t rows_n;
    uint32_t cols_k;
    uint32_t bits2;
    uint32_t scale_dtype;
    uint32_t batch_b;
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t blk_begin;
    uint32_t blk_end;
    uint32_t use_udma;
    uint32_t use_bypass;
};

struct htp_gdn_b_args {
    const float *proj_mat;
    const float *ab_mat;
    const float *onorm;
    const float *alog;
    const float *dtb;
    float *s_base;
    float *out_mat;
    uint32_t proj_stride;
    uint32_t ab_stride;
    uint32_t out_stride;
    uint32_t batch_b;
    uint32_t kh_tot;
    uint32_t vh_tot;
    uint32_t hd;
    float eps;
    uint32_t h_begin;
    uint32_t h_end;
    uint32_t use_udma;
    uint32_t use_bypass;
    uint32_t use_sigmoid_gate;
};

struct htp_qsa_gqa_b_args {
    const float *q_base;
    const float *g_base;
    const void *kc;
    const void *vc;
    const uint16_t *ks;
    const uint16_t *vs;
    const uint32_t *sel_blocks;
    float *out_base;
    uint32_t q_stride;
    uint32_t out_stride;
    uint32_t g_cnt;
    uint32_t kv_dim;
    uint32_t kvh;
    uint32_t hd;
    uint32_t cur_pos;
    uint32_t kv_int8;
    uint32_t num_sel;
    uint32_t compress;
    uint32_t tail_start;
    float scale;
};

struct htp_gemv_ex_params {
    const uint8_t *packed_tiles;
    uint32_t rows_n;
    uint32_t cols_k;
    uint32_t bits2;
    uint32_t spoil_mask;
    uint32_t use_udma;
    uint32_t use_bypass;
    uint32_t is_int8;
    uint32_t skip_dmpause;
    uint32_t sn_begin;
    uint32_t sn_end;
    uint32_t sn_base_offset;
    uint32_t full_sn_count;
    uint32_t xcache_ready;
    uint32_t pre_launched;
};

struct htp_gdn_range_args {
    const float *qh_base;
    const float *kh_base;
    const float *vh_base;
    const float *zh_base;
    const float *onorm;
    const float *alog;
    const float *dtb;
    const float *ab_buf;
    float *s_base;
    float *out_base;
    uint32_t kh_tot;
    uint32_t vh_tot;
    uint32_t hd;
    float eps;
    uint32_t h_begin;
    uint32_t h_end;
    uint32_t use_udma;
    uint32_t use_bypass;
    uint32_t use_sigmoid_gate;
};

struct htp_vtcm_workspace {
    struct htp_worker_vtcm workers[HTP_MAX_WORKERS];
    struct htp_bit_window windows_nk[256];
    float x_rot[HTP_MAX_K];
    float y_pre[HTP_MAX_N];
    uint16_t prefill_x_f16[HTP_PREFILL_M * HTP_MAX_PREFILL_K];
} __attribute__((aligned(128)));

_Static_assert(
    (sizeof(struct htp_worker_vtcm) % 4096u) == 512u,
    "worker VTCM bank stagger must be 512B mod 4096B."
);
_Static_assert(
    (sizeof(struct htp_worker_xcache) % 4096u) == 512u,
    "xcache worker stride must stagger VTCM banks by 512B."
);
_Static_assert(
    (sizeof(struct htp_worker_stage) % 4096u) == 512u,
    "worker stage must stagger VTCM banks by 512B."
);
_Static_assert(
    sizeof(struct htp_vtcm_workspace) <= HTP_VTCM_ALLOC_BYTES,
    "VTCM workspace must fit within 1 MiB page."
);
_Static_assert(
    (sizeof(struct htp_pf_worker_vtcm) % 4096u) == 512u,
    "prefill worker VTCM bank stagger must be 512B mod 4096B."
);
_Static_assert(
    5440u * 1024u + HTP_MAX_WORKERS * sizeof(struct htp_pf_worker_vtcm) <= 8192u * 1024u,
    "8 prefill worker VTCM structs must fit within remaining 8 MiB VTCM."
);

typedef void (*htp_hmx_burst_fn)(
    const uint16_t *a,
    const uint16_t *w,
    uint16_t *o,
    const uint16_t *sc_one,
    uint32_t nt
);

struct htp_gdn_wy_ws {
    float s_f32[128][128];
    uint16_t s_w[4][4][1024];
    uint16_t a_t[8][1024];
    uint16_t k_w[4][1024];
    uint16_t o_t[20][1024];
    float k_f32[32][128];
    float d_f32[32][128];
    float qs_f32[32][128];
    float l_mat[32][32];
    float p_mat[32][32];
    float big_g[32];
    float beta[32];
    float dec_end[32];
    float s_eff;
    float s_amax_next;
    float o_intra_eff;
    float ds_eff;
    uint32_t pad[412];
} __attribute__((aligned(2048)));

_Static_assert(
    sizeof(struct htp_gdn_wy_ws) == 218u * 1024u,
    "htp_gdn_wy_ws must be exactly 218 KiB and 2048B-aligned."
);

struct htp_qsa_hmx_ws {
    uint16_t q_a[8][1024];
    uint16_t k_w[8][1024];
    uint16_t v_w[8][1024];
    uint16_t pv_o[8][1024];
    uint16_t s_o[1024];
    uint16_t p_a[1024];
    float o_acc[32][256];
    float s_f32[32][32];
    float inv_q[32];
    float eff_q[32];
    float m_max[32];
    float d_sum[32];
    float alpha[32];
    float inv_p[32];
    float p_eff[32];
    float k_eff;
    float v_eff;
    uint32_t pad[286];
} __attribute__((aligned(2048)));

struct htp_gdn_l1 {
    float l_mat[32][32];
    float w_mat[32][32];
    float q_sq[32];
    float k_sq[32];
    float ab_a[32];
    float ab_b[32];
    float iq[32];
    float ik[32];
    float gs[32];
    float big_g[32];
    float beta[32];
    float dec_end[32];
    float o_sq[32];
    float inv_o[32];
    float s_eff;
    float s_amax_next;
    float o_intra_eff;
    float ds_eff;
    uint32_t pad[28];
} __attribute__((aligned(128)));

struct htp_qsa_l1 {
    float inv_q[32];
    float eff_q[32];
    float m_max[32];
    float d_sum[32];
    float alpha[32];
    float inv_p[32];
    float p_eff[32];
    float k_eff;
    float v_eff;
    uint32_t pad[30];
} __attribute__((aligned(128)));

_Static_assert(
    sizeof(struct htp_qsa_hmx_ws) == 106u * 1024u,
    "htp_qsa_hmx_ws must be exactly 106 KiB and 2048B-aligned."
);

typedef struct htp_bit_window htp_bit_window_t;
typedef struct htp_worker_vtcm htp_worker_vtcm_t;
typedef struct htp_worker_xcache htp_worker_xcache_t;
typedef struct htp_worker_stage htp_worker_stage_t;
typedef struct htp_pf_worker_vtcm htp_pf_worker_vtcm_t;
typedef struct htp_pf_exl3_params htp_pf_exl3_params_t;
typedef struct htp_gdn_b_args htp_gdn_b_args_t;
typedef struct htp_gdn_wy_ws htp_gdn_wy_ws_t;
typedef struct htp_qsa_hmx_ws htp_qsa_hmx_ws_t;
typedef struct htp_gdn_l1 htp_gdn_l1_t;
typedef struct htp_qsa_l1 htp_qsa_l1_t;
typedef struct htp_qsa_gqa_b_args htp_qsa_gqa_b_args_t;
typedef struct htp_gemv_ex_params htp_gemv_ex_params_t;
typedef struct htp_gdn_range_args htp_gdn_range_args_t;
typedef struct htp_vtcm_workspace htp_vtcm_workspace_t;
typedef struct htp_req_packet htp_req_packet_t;
typedef struct htp_resp_packet htp_resp_packet_t;

int htp_valid_bits2(uint32_t bits2);
float htp_f16_to_f32(uint16_t half_bits);
uint16_t htp_f32_to_f16_rtne(float val);
void htp_build_bit_windows_nk(uint32_t bits2, htp_bit_window_t windows_nk[256]);
void htp_fwht128_inplace(float *vec);
void htp_fwht128_hvx(float *vec);

void htp_prepare_x_rot_scales(
    htp_vtcm_workspace_t *ws,
    uint32_t cols_k,
    uint32_t scale_dtype,
    const float *x_in,
    const uint8_t *suh_raw
);

void htp_prepare_x_rot_scales_hvx_range(
    float *x_rot,
    uint32_t sk_begin,
    uint32_t sk_end,
    uint32_t scale_dtype,
    const float *x_in,
    const uint8_t *suh_raw
);

void htp_prepare_x_kvecs_i16_sk_pub(
    const float *x_sk,
    htp_vec_u tmp[16],
    htp_vec_u x16[8],
    htp_vec_u *v_sc,
    htp_vec_u *v_bi
);

void htp_prepare_x_kvecs_i8_sk_pub(
    const float *x_sk,
    htp_vec_u tmp[16],
    htp_vec_u xk_i8[4],
    htp_vec_u *v_scale,
    htp_vec_u *v_bias
);

void htp_prepare_x_q4lh_sk_hvx(
    const float *x_sk,
    htp_vec_u *x_i8_out,
    htp_vec_u *x_sc_out,
    htp_vec_u *x_bias8_out
);

void htp_eval_supertile_q4lh_hvx(
    htp_worker_vtcm_t *w,
    const htp_vec_u *tv,
    const htp_vec_u *v_xi8,
    const htp_vec_u *v_xsc,
    const htp_vec_u *v_xbias8
);

void htp_prepare_prefill_x_f16(
    htp_vtcm_workspace_t *ws,
    uint32_t cols_k,
    uint32_t scale_dtype,
    const float *x_in_32,
    const uint8_t *suh_raw
);

void htp_run_sn_range_f32_hvx(
    htp_vtcm_workspace_t *ws,
    uint32_t worker_id,
    const uint8_t *packed_tiles,
    uint32_t rows_n,
    uint32_t cols_k,
    uint32_t bits2,
    uint32_t spoil_mask,
    uint32_t use_udma,
    uint32_t sn_begin,
    uint32_t sn_end
);

void htp_run_sn_range_i8_hvx(
    htp_vtcm_workspace_t *ws,
    uint32_t worker_id,
    const uint8_t *packed_tiles,
    uint32_t rows_n,
    uint32_t cols_k,
    uint32_t bits2,
    uint32_t spoil_mask,
    uint32_t use_udma,
    uint32_t sn_begin,
    uint32_t sn_end
);

void htp_run_sn_range_gemv_chained(
    htp_vtcm_workspace_t *ws,
    htp_vec_u *chain_buf,
    uint32_t worker_id,
    const uint8_t *packed_tiles,
    uint32_t rows_n,
    uint32_t cols_k,
    uint32_t bits2,
    uint32_t spoil_mask,
    uint32_t use_udma,
    uint32_t use_bypass,
    uint32_t is_int8,
    uint32_t sn_begin,
    uint32_t sn_end,
    uint32_t sn_base_offset,
    uint32_t full_sn_count
);

void htp_set_vtcm_chain_descs(void *pool_8kib);

void htp_prelaunch_gemv_cold_batch(
    uint32_t worker_id,
    htp_vec_u *chain_buf,
    const uint8_t *packed_tiles,
    uint32_t full_sn_count,
    uint32_t sn,
    uint32_t cols_k,
    uint32_t bits2,
    uint32_t use_bypass
);

void htp_prelaunch_pf_blk_batch(
    uint32_t worker_id,
    htp_vec_u *chain_buf,
    const uint8_t *packed_tiles,
    uint32_t full_sn_count,
    uint32_t sn,
    uint32_t cols_k,
    uint32_t bits2,
    uint32_t use_bypass
);

void htp_run_sn_range_gemv_ex(
    htp_vtcm_workspace_t *ws,
    htp_vec_u *chain_buf,
    htp_worker_xcache_t *xc,
    const float *x_rot,
    float *y_pre,
    uint32_t worker_id,
    const htp_gemv_ex_params_t *p
);

void htp_run_sn_range_dequant_fp16_hvx(
    htp_vtcm_workspace_t *ws,
    uint32_t worker_id,
    const uint8_t *packed_tiles,
    uint32_t rows_n,
    uint32_t cols_k,
    uint32_t bits2,
    uint32_t spoil_mask,
    uint32_t use_udma,
    uint32_t sn_begin,
    uint32_t sn_end,
    uint16_t *hmx_tiles_out
);

void htp_run_sn_range_prefill_fp16_hvx(
    htp_vtcm_workspace_t *ws,
    uint32_t worker_id,
    const uint8_t *packed_tiles,
    uint32_t rows_n,
    uint32_t cols_k,
    uint32_t bits2,
    uint32_t spoil_mask,
    uint32_t use_udma,
    uint32_t sn_begin,
    uint32_t sn_end,
    float *y_pre_32_out
);

void htp_finish_output_scales(
    const float *y_pre,
    uint32_t rows_n,
    uint32_t scale_dtype,
    const uint8_t *svh_raw,
    float *y_out
);

void htp_finish_output_scales_hvx_range(
    const float *y_pre,
    uint32_t blk_begin,
    uint32_t blk_end,
    uint32_t scale_dtype,
    const uint8_t *svh_raw,
    float *y_out
);

void htp_finish_prefill_output_scales(
    float *y_pre_32,
    uint32_t rows_n,
    uint32_t scale_dtype,
    const uint8_t *svh_raw,
    float *y_out_32
);

htp_vtcm_workspace_t *htp_vtcm_acquire(
    unsigned int *ctx_id_out,
    uint32_t *vtcm_kib_out
);

void htp_vtcm_release(unsigned int ctx_id);

void htp_queue_force_stop(void);

float htp_op_rmsnorm_sq_hvx(
    const float *x,
    uint32_t v_begin,
    uint32_t v_end,
    htp_vec_u *scratch
);

void htp_op_rmsnorm_apply_hvx(
    const float *x,
    const float *w,
    uint32_t v_begin,
    uint32_t v_end,
    float inv_rms,
    float *out
);

void htp_op_rmsnorm_1w_hvx(
    const float *x,
    const float *w,
    uint32_t n,
    float eps,
    float *out,
    htp_vec_u *scratch
);

void htp_op_f32_gemv_rows_hvx(
    uint32_t wid,
    htp_worker_stage_t *st,
    const float *w_mat,
    const float *x,
    uint32_t cols,
    uint32_t r_begin,
    uint32_t r_end,
    uint32_t use_udma,
    uint32_t use_bypass,
    float *out
);

void htp_op_f32_to_f16_hvx(
    const float *src,
    uint16_t *dst,
    uint32_t v64_begin,
    uint32_t v64_end
);

void htp_op_f16_gemv_rows_hvx(
    uint32_t wid,
    htp_worker_stage_t *st,
    const uint16_t *w_mat,
    const uint16_t *x_f16,
    uint32_t cols,
    uint32_t r_begin,
    uint32_t r_end,
    uint32_t use_udma,
    uint32_t use_bypass,
    float *out
);

void htp_op_udma_copy_1d(
    uint32_t wid,
    void *dst,
    const void *src,
    uint32_t bytes,
    uint32_t src_bp,
    uint32_t dst_bp
);

void htp_op_gdn_conv_hvx(
    uint32_t wid,
    htp_worker_stage_t *st,
    float *proj_buf,
    float *ch,
    const float *cw,
    uint32_t conv_dim,
    uint32_t kern,
    uint32_t v_begin,
    uint32_t v_end,
    uint32_t use_udma,
    uint32_t use_bypass
);

void htp_op_gdn_vh_range_hvx(
    uint32_t wid,
    htp_worker_stage_t *st,
    const htp_gdn_range_args_t *a
);

void htp_op_qsa_prep_q_hvx(
    float *qh,
    const float *qn,
    const float *rcos,
    const float *rsin,
    uint32_t hd,
    float eps,
    htp_vec_u *scratch
);

void htp_op_qsa_prep_kv_hvx(
    float *kp,
    const float *vp,
    const float *kn,
    const float *rcos,
    const float *rsin,
    uint32_t hd,
    float eps,
    htp_vec_u *scratch,
    uint16_t *k_dst,
    uint16_t *v_dst
);

void htp_op_qsa_head_hvx(
    const float *qh,
    const float *gh,
    const uint16_t *kc,
    const uint16_t *vc,
    uint32_t kv_dim,
    uint32_t kvh,
    uint32_t hd,
    uint32_t cur_pos,
    float scale,
    htp_worker_stage_t *st,
    float *out_h
);

void htp_op_qsa_prep_q_rot_hvx(
    float *qh,
    const float *qn,
    const float *k_cal,
    const float *rcos,
    const float *rsin,
    uint32_t hd,
    uint32_t rot_dim,
    float eps,
    htp_vec_u *scratch
);

struct htp_qsa_kv_prep_args {
    float *kp;
    const float *vp;
    const float *kn;
    const float *k_cal;
    const float *rcos;
    const float *rsin;
    uint32_t hd;
    uint32_t rot_dim;
    float eps;
    uint32_t kv_int8;
    void *k_dst;
    void *v_dst;
    uint16_t *ks_dst;
    uint16_t *vs_dst;
};

void htp_op_qsa_prep_kv_ex_hvx(
    const struct htp_qsa_kv_prep_args *a,
    htp_vec_u *scratch
);

struct htp_qsa_head_ex_args {
    const float *qh;
    const float *gh;
    const void *kc;
    const void *vc;
    const uint16_t *ks;
    const uint16_t *vs;
    uint32_t kv_dim;
    uint32_t kvh;
    uint32_t hd;
    uint32_t cur_pos;
    uint32_t kv_int8;
    const uint32_t *sel_blocks;
    uint32_t num_sel;
    uint32_t compress;
    uint32_t tail_start;
    float scale;
    float *out_h;
};

void htp_op_qsa_head_ex_hvx(
    htp_worker_stage_t *st,
    const struct htp_qsa_head_ex_args *a
);

void htp_op_hc_combine_hvx(
    const float *normed,
    const float *w_up,
    uint32_t hc_mult,
    uint32_t hidden,
    uint32_t v_begin,
    uint32_t v_end,
    float *mixed_out
);

void htp_op_hc_apply_hvx(
    float *streams,
    const float *y,
    const float *post,
    uint32_t hc_mult,
    uint32_t hidden,
    uint32_t v_begin,
    uint32_t v_end
);

void htp_op_scale_silu_to_f16_hvx(
    const float *src,
    float scale,
    uint32_t n_f32,
    uint16_t *dst_f16
);

void htp_op_hc_apply_rmsnorm_f16_1w_hvx(
    float *x_stream,
    const float *pending_y,
    float post_s,
    const float *nw,
    uint32_t h,
    float eps,
    float *normed_out,
    uint16_t *f16_out,
    htp_vec_u *scratch
);

float htp_op_quant_f32_to_i8_hvx(
    const float *src,
    uint32_t n,
    int8_t *dst_i8
);

float htp_op_hc_apply_rmsnorm_i8_1w_hvx(
    float *x_stream,
    const float *pending_y,
    float post_s,
    const float *nw,
    uint32_t h,
    float eps,
    float *dst_f32,
    int8_t *dst_i8,
    htp_vec_u *scratch
);

float htp_op_hc_apply_rmsnorm_f16_i8_1w_hvx(
    float *x_stream,
    const float *pending_y,
    float post_s,
    const float *nw,
    uint32_t h,
    float eps,
    float *tmp_f32,
    uint16_t *dst_f16,
    int8_t *dst_i8,
    htp_vec_u *scratch
);

float htp_op_scale_silu_to_i8_hvx(
    const float *src,
    float alpha,
    uint32_t n,
    int8_t *dst_i8
);

void htp_op_i8_gemv_k256_rows_hvx(
    uint32_t wid,
    htp_worker_stage_t *st,
    const int8_t *w_mat,
    const float *w_sc,
    const int8_t *x_i8,
    float x_sc,
    uint32_t r_begin,
    uint32_t r_end,
    uint32_t use_udma,
    uint32_t use_bypass,
    float *out
);

void htp_op_i8_gemv_4stream_rows_hvx(
    uint32_t wid,
    htp_worker_stage_t *st,
    const int8_t *w_mat,
    const float *w_sc,
    const int8_t *x_i8,
    const float *x_sc4,
    uint32_t r_begin,
    uint32_t r_end,
    uint32_t use_udma,
    uint32_t use_bypass,
    float *out
);

void htp_op_i8_gemm_4stream_small_b_hvx(
    uint32_t wid,
    htp_worker_stage_t *st,
    const int8_t *w_mat,
    const float *w_sc,
    const int8_t *x_i8_mat,
    const float *x_sc_mat,
    uint32_t x_sc_stride,
    uint32_t batch_b,
    uint32_t r_begin,
    uint32_t r_end,
    float *out_mat,
    uint32_t out_stride,
    uint32_t use_udma,
    uint32_t use_bypass
);

void htp_op_i8_gemm_k256_small_b_hvx(
    uint32_t wid,
    htp_worker_stage_t *st,
    const int8_t *w_mat,
    const float *w_sc,
    const int8_t *t_i8_mat,
    const float *t_sc_mat,
    uint32_t t_sc_stride,
    uint32_t batch_b,
    uint32_t r_begin,
    uint32_t r_end,
    float *hc_w_out,
    uint32_t use_udma,
    uint32_t use_bypass
);

void htp_op_ple_gate_stream_hvx(
    const float *q,
    const float *k,
    const float *val,
    uint32_t h,
    float gscale,
    float *dst,
    htp_vec_u *scratch
);

void htp_op_scale_vec_hvx(
    float *dst,
    float alpha,
    uint32_t v_begin,
    uint32_t v_end
);

void htp_op_shared_gate_scale_b_hvx(
    uint32_t wid,
    htp_worker_stage_t *st,
    const uint16_t *w16,
    const float *x_norm,
    float *sh_out,
    uint32_t h,
    uint32_t mb,
    uint32_t me,
    uint32_t use_udma,
    uint32_t use_bypass
);

void htp_op_ple_conv4_hvx(
    const float *h0,
    const float *h1,
    const float *h2,
    const float *x,
    const float *cw,
    float *ring_dst,
    float *out_sum,
    uint32_t v_begin,
    uint32_t v_end
);

void htp_op_silu_mul_hvx(
    float *gate_inout,
    const float *up,
    uint32_t v_begin,
    uint32_t v_end
);

void htp_op_vec_add_hvx(
    float *dst,
    const float *src,
    uint32_t v_begin,
    uint32_t v_end
);

float htp_op_vec_add_sq_hvx(
    float *dst,
    const float *src,
    uint32_t v_begin,
    uint32_t v_end,
    htp_vec_u *scratch
);

float htp_op_moe_reduce_sq_hvx(
    float *x_cur,
    const float *shared_out,
    const float *const *parts,
    uint32_t num_parts,
    uint32_t v_begin,
    uint32_t v_end,
    htp_vec_u *scratch
);

void htp_op_axpy_hvx(
    float *dst,
    const float *src,
    float alpha,
    uint32_t v_begin,
    uint32_t v_end
);

void htp_op_zero_vecs_hvx(
    float *dst,
    uint32_t v_begin,
    uint32_t v_end
);

void htp_op_argmax_range_hvx(
    const float *vals,
    uint32_t v_begin,
    uint32_t v_end,
    uint32_t base_row,
    htp_vec_u scratch[2],
    float *val_out,
    uint32_t *idx_out
);

void htp_pf_prep_x_i8_kblk_hvx(
    const float *x_in,
    const uint8_t *suh_raw,
    uint32_t cols_k,
    uint32_t scale_dtype,
    uint32_t batch_b,
    uint32_t m,
    float *x_rot_vtcm,
    htp_vec_u tmp[16],
    htp_vec_u *x_i8_out,
    htp_vec_u *x_sc_out,
    htp_vec_u *x_bias_out
);

void htp_pf_prep_x_q4lh_hvx(
    const float *x_in,
    const uint8_t *suh_raw,
    uint32_t cols_k,
    uint32_t scale_dtype,
    uint32_t batch_b,
    uint32_t m,
    float *x_rot_vtcm,
    htp_vec_u *x_i8_out
);

void htp_run_pf_exl3_blocks_i8_hvx(
    htp_vtcm_workspace_t *ws,
    htp_vec_u *chain_buf,
    htp_pf_worker_vtcm_t *pf_v,
    htp_worker_stage_t *st,
    uint32_t worker_id,
    const htp_pf_exl3_params_t *p
);

void htp_op_hc_transpose_x_i8_hvx(
    const int8_t *x_i8,
    uint32_t h,
    uint32_t hcm,
    uint32_t batch_b,
    uint32_t blk_begin,
    uint32_t blk_end,
    htp_vec_u *tmp32,
    htp_vec_u *xt_out
);

void htp_op_i8_gemm_4stream_t32_hvx(
    uint32_t wid,
    htp_worker_stage_t *st,
    const int8_t *w_mat,
    const float *w_sc,
    const htp_vec_u *xt_mat,
    const float *x_sc_mat,
    uint32_t x_sc_stride,
    uint32_t batch_b,
    uint32_t r_begin,
    uint32_t r_end,
    float *out_mat,
    uint32_t out_stride,
    uint32_t use_udma,
    uint32_t use_bypass
);

float htp_op_scale_silu_to_i8_sum_hvx(
    const float *src,
    float alpha,
    uint32_t n,
    int8_t *dst_i8,
    int32_t *sum128_out
);

void htp_op_i8_hc_up_combine_t32_hvx(
    uint32_t wid,
    htp_worker_stage_t *st,
    htp_vec_u *w_t_vtcm,
    const int8_t *w_up,
    const float *w_sc,
    const int8_t *t_i8_mat,
    const int32_t *t_sum128,
    const float *t_sc_mat,
    uint32_t t_sc_stride,
    const uint16_t *normed_f16,
    uint32_t batch_b,
    uint32_t v_begin,
    uint32_t v_end,
    float *out_mat,
    uint32_t use_udma,
    uint32_t use_bypass
);

void htp_op_i8_hc_up_combine_small_b_hvx(
    uint32_t wid,
    htp_worker_stage_t *st,
    const int8_t *w_up,
    const float *w_sc,
    const int8_t *t_i8_mat,
    const float *t_sc_mat,
    uint32_t t_sc_stride,
    const float *hcn,
    uint32_t batch_b,
    uint32_t v_begin,
    uint32_t v_end,
    float *out_mat,
    uint32_t use_udma,
    uint32_t use_bypass
);

void htp_op_f16_gemm_rows_b_hvx(
    uint32_t wid,
    htp_worker_stage_t *st,
    const uint16_t *w_mat,
    const uint16_t *x_f16_mat,
    uint32_t cols,
    uint32_t batch_b,
    uint32_t r_begin,
    uint32_t r_end,
    float *out_mat,
    uint32_t out_stride,
    uint32_t use_udma,
    uint32_t use_bypass
);

void htp_op_gdn_conv4_b_hvx(
    uint32_t wid,
    htp_worker_stage_t *st,
    float *proj_mat,
    uint32_t proj_stride,
    float *ch,
    const float *cw,
    uint32_t conv_dim,
    uint32_t batch_b,
    uint32_t v_begin,
    uint32_t v_end,
    uint32_t use_udma,
    uint32_t use_bypass
);

void htp_op_gdn_vh_range_b_hvx(
    uint32_t wid,
    htp_worker_stage_t *st,
    const htp_gdn_b_args_t *a
);

void htp_op_gdn_vh_range_verify_hvx(
    uint32_t wid,
    htp_worker_stage_t *st,
    const htp_gdn_b_args_t *a,
    float *s_out_base,
    float *rep_k,
    float *rep_v,
    float *rep_db
);

void htp_op_gdn_replay_range_hvx(
    uint32_t wid,
    htp_worker_stage_t *st,
    float *s_live_base,
    const float *rep_k,
    const float *rep_v,
    const float *rep_db,
    uint32_t steps_a,
    uint32_t kh_tot,
    uint32_t vh_tot,
    uint32_t hd,
    uint32_t h_begin,
    uint32_t h_end,
    uint32_t use_udma,
    uint32_t use_bypass
);

void htp_op_gdn_out_norm_gate_row_hvx(
    htp_worker_stage_t *st,
    const float *o_row,
    const float *onorm,
    const float *zh_p,
    float eps,
    uint32_t hd,
    uint32_t use_sigmoid,
    float *out_h
);

void htp_op_gdn_tail_b_hvx(
    uint32_t wid,
    htp_worker_stage_t *st,
    const htp_gdn_b_args_t *a,
    uint32_t h,
    uint32_t m_start,
    float *s_vtcm
);

void htp_op_qsa_gqa_b_hvx(
    htp_worker_stage_t *st,
    const htp_qsa_gqa_b_args_t *a
);

struct htp_qsa_gqa_tile_args {
    const float *q_base;
    const float *g_base;
    const void *kc;
    const void *vc;
    const uint16_t *ks;
    const uint16_t *vs;
    float *out_base;
    uint32_t q_tok_stride;
    uint32_t q_head_stride;
    uint32_t out_tok_stride;
    uint32_t out_head_stride;
    uint32_t tm;
    uint32_t g_cnt;
    uint32_t kv_dim;
    uint32_t kvh;
    uint32_t hd;
    uint32_t pos0;
    uint32_t kv_int8;
    float scale;
};

typedef struct htp_qsa_gqa_tile_args htp_qsa_gqa_tile_args_t;

void htp_op_qsa_gqa_tile_hvx(
    htp_worker_stage_t *st,
    const htp_qsa_gqa_tile_args_t *a
);

void htp_op_idx_score_range_hvx(
    const float *q_f32,
    uint32_t nh,
    uint32_t dk,
    const uint16_t *pool_l,
    uint32_t b_begin,
    uint32_t b_end,
    float *scores_out
);

void htp_op_idx_heap_init_l1(
    uint32_t topk,
    float *heap_sc,
    uint32_t *heap_blk
);

void htp_op_idx_heap_update_l1(
    const float *scores,
    uint32_t b_base,
    uint32_t cnt,
    uint32_t topk,
    float *heap_sc,
    uint32_t *heap_blk
);

void htp_op_idx_heap_finish_l1(
    uint32_t topk,
    uint32_t *heap_blk,
    uint32_t *dst_blocks
);

void htp_hmx_mxfp16_burst(
    const uint16_t *a,
    const uint16_t *w,
    uint16_t *o,
    const uint16_t *sc_one,
    uint32_t nt
);

void htp_hmx_pack_a_f32_tile_hvx(
    const float *x_rows,
    uint32_t x_stride,
    uint32_t m_cnt,
    const float *inv_sc,
    uint32_t k0,
    uint16_t *a_tile_out
);

void htp_hmx_dequant_q4s_st_hvx(
    const htp_vec_u *st_raw,
    uint16_t *w_n0_4tiles,
    uint16_t *w_n1_4tiles
);

void htp_hmx_pack_f16_w_tile_hvx(
    const uint16_t *w_rows,
    uint32_t w_stride,
    uint32_t n_cnt,
    uint32_t k0,
    htp_vec_u scratch32[32],
    uint16_t *w_tile_out
);

void htp_hmx_pack_i8_w_tile_hvx(
    const int8_t *w_rows,
    uint32_t w_stride,
    uint32_t n_cnt,
    uint32_t k0,
    htp_vec_u scratch32[32],
    uint16_t *w_tile_out
);

void htp_hmx_pack_i8_w_4tiles_hvx(
    const int8_t *w_rows,
    uint32_t w_stride,
    uint32_t n_cnt,
    uint32_t k0,
    htp_vec_u scratch80[80],
    uint16_t *w_4tiles_out
);

void htp_hmx_uncrouton_o_acc_hvx(
    const uint16_t *o_tile,
    const float *x_post_sc,
    uint32_t m_cnt,
    uint32_t first_kchunk,
    float *y_pre_32x32
);

void htp_hmx_uncrouton_o_scaled_acc_hvx(
    const uint16_t *o_tile,
    const float *x_post_sc,
    const float *w_post_sc,
    uint32_t m_cnt,
    uint32_t first_kchunk,
    float *y_pre_32x32
);

void htp_hmx_pack_f32_w_tile_hvx(
    const float *w_rows,
    uint32_t w_stride,
    uint32_t n_cnt,
    uint32_t k0,
    float inv_sc,
    htp_vec_u scratch32[32],
    uint16_t *w_tile_out
);

void htp_hmx_pack_f32_mat_tile_hvx(
    const float *mat,
    uint32_t stride,
    uint32_t r_cnt,
    float inv_sc,
    uint16_t *tile_out
);

void htp_hmx_gdn_wy_init_s_amax_hvx(
    htp_gdn_wy_ws_t *ws
);

void htp_hmx_gdn_wy_prep_p1_hvx(
    htp_gdn_wy_ws_t *ws,
    htp_gdn_l1_t *l1,
    const htp_gdn_b_args_t *a,
    const float *qkvz_vtcm,
    uint32_t c0,
    uint32_t t_cnt,
    uint32_t h
);

void htp_hmx_gdn_wy_mid_hvx(
    htp_gdn_wy_ws_t *ws,
    htp_gdn_l1_t *l1,
    uint32_t t_cnt
);

void htp_hmx_gdn_wy_post_o_norm_gate_hvx(
    htp_gdn_wy_ws_t *ws,
    htp_gdn_l1_t *l1,
    const htp_gdn_b_args_t *a,
    const float *z_vtcm,
    uint32_t t_cnt
);

void htp_hmx_gdn_wy_finish_p2_hvx(
    htp_gdn_wy_ws_t *ws,
    htp_gdn_l1_t *l1
);

void htp_hmx_gdn_wy_chunk_core(
    htp_gdn_wy_ws_t *ws,
    const htp_gdn_b_args_t *a,
    const float *qkvz_vtcm,
    uint32_t c0,
    uint32_t t_cnt,
    uint32_t h,
    const uint16_t *sc_one,
    htp_hmx_burst_fn burst_fn
);

void htp_hmx_qsa_prep_q_hvx(
    htp_qsa_hmx_ws_t *ws,
    htp_qsa_l1_t *l1,
    const htp_qsa_gqa_tile_args_t *a,
    float *tmp_q_f32
);

void htp_hmx_qsa_pack_k_blk_hvx(
    htp_qsa_hmx_ws_t *ws,
    htp_qsa_l1_t *l1,
    const htp_qsa_gqa_tile_args_t *a,
    uint32_t t0,
    uint32_t blk_len,
    float *tmp_f32,
    htp_vec_u scr32[32]
);

void htp_hmx_qsa_pack_v_blk_hvx(
    htp_qsa_hmx_ws_t *ws,
    htp_qsa_l1_t *l1,
    const htp_qsa_gqa_tile_args_t *a,
    uint32_t t0,
    uint32_t blk_len
);

void htp_hmx_qsa_softmax_blk_hvx(
    htp_qsa_hmx_ws_t *ws,
    htp_qsa_l1_t *l1,
    const htp_qsa_gqa_tile_args_t *a,
    uint32_t t0,
    uint32_t blk_len
);

void htp_hmx_qsa_accum_pv_hvx(
    htp_qsa_hmx_ws_t *ws,
    const htp_qsa_l1_t *l1,
    uint32_t nq,
    uint32_t t0
);

void htp_hmx_qsa_finish_out_hvx(
    const htp_qsa_hmx_ws_t *ws,
    const htp_qsa_l1_t *l1,
    const htp_qsa_gqa_tile_args_t *a
);

void htp_hmx_qsa_tile_core(
    htp_qsa_hmx_ws_t *ws,
    const htp_qsa_gqa_tile_args_t *a,
    float *tmp_f32,
    htp_vec_u scr32[32],
    const uint16_t *sc_one,
    htp_hmx_burst_fn burst_fn
);

void htp_hmx_unpack_scale_f32_hvx(
    const uint8_t *sc_raw,
    uint32_t sc_dtype,
    uint32_t n_elems,
    float mul_const,
    float *dst_f32
);

float htp_hmx_rot_fwht128_f32s_amax_hvx(
    const float *x_in,
    const float *suh_f32,
    float *rot_out,
    uint32_t n_blk
);

void htp_hmx_finish_ypre_store_hvx(
    const float *y0,
    const float *y1,
    const float *y2,
    const float *y3,
    uint32_t mc,
    const float *svh_f32,
    float *y_out,
    uint32_t y_stride,
    uint32_t blk_col_off
);

void htp_hmx_finish_ypre_moe_dn_hvx(
    const float *y0,
    const float *y1,
    const float *y2,
    const float *y3,
    uint32_t mc,
    const float *svh_f32,
    const uint32_t *etm,
    const float *etw,
    float (*blk_acc)[128],
    uint64_t touched[8]
);

void htp_hmx_finish_ypre_up_tmp_hvx(
    const float *y0,
    const float *y1,
    const float *y2,
    const float *y3,
    uint32_t mc,
    const float *svh_f32,
    float *u_out_128
);

void htp_hmx_qsa_pack_kv_pair_hvx(
    const htp_qsa_gqa_tile_args_t *a,
    uint32_t t0,
    uint32_t blk_len,
    float *tmp_f32,
    htp_vec_u scr32[32],
    uint16_t k_w_out[8][1024],
    uint16_t v_w_out[8][1024],
    float *k_eff_out,
    float *v_eff_out
);

typedef struct htp_prof_data htp_prof_data_t;
extern htp_prof_data_t *g_htp_prof_w0;
extern uint32_t g_htp_prof_moe_ctx;

static inline void htp_prof_add(
    htp_prof_data_t *pf,
    uint32_t slot,
    uint64_t dt,
    uint32_t aux_inc
) {
    HTP_ASSERT(slot < HTP_PROF_MAX);
    HTP_ASSERT(sizeof(htp_prof_data_t) == 1024u);
    if (pf != NULL) {
        pf->cyc[slot] += dt;
        pf->cnt[slot] += 1u;
        pf->aux[slot] += aux_inc;
    }
}

#endif /* HEXLIGHT_HTP_V81_INTERNAL_H */
