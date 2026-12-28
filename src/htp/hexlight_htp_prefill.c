// Batched NPU-only prefill runtime (B <= 512, VTCM-resident M <= 128) for Qwen4-35B-A3B.

#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

#include "htp_infer_internal.h"

#define HTP_PF_HMX_MIN_B 16u

__attribute__((aligned(128))) static float g_pf_idx_chunk[HTP_MAX_WORKERS][256];
__attribute__((aligned(128))) static float g_pf_idx_hsc[HTP_MAX_WORKERS][512];
__attribute__((aligned(128))) static uint32_t g_pf_idx_hblk[HTP_MAX_WORKERS][512];
__attribute__((aligned(64))) static uint64_t g_pf_moe_touched[HTP_MAX_WORKERS][8];

static void htp_pf_worker_init(const htp_inf_worker_t *w) {
    HTP_ASSERT(w != NULL && w->worker_id < HTP_MAX_WORKERS && g_inf.pf_ws != NULL);
    HTP_ASSERT(g_inf.pf_b >= 1u && g_inf.cfg.hc_mult >= 1u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, b = g_inf.pf_b;
    const uint32_t h = g_inf.cfg.hidden_size, hcm = g_inf.cfg.hc_mult;
    const float *in_emb = (const float *) (g_inf.pf_ws + g_inf.pf_lay.in_emb_off);
    float *xs = (float *) (g_inf.pf_ws + g_inf.pf_lay.x_streams_off);
    float *rcos_all = (float *) (g_inf.pf_ws + g_inf.pf_lay.rope_cos_off);
    float *rsin_all = (float *) (g_inf.pf_ws + g_inf.pf_lay.rope_sin_off);
    for (uint32_t m = wid; m < b; m += nw) {
        const uint32_t pos = g_inf.pf_pos0 + m;
        float *rc = rcos_all + m * 128u, *rs = rsin_all + m * 128u;
        for (uint32_t i = 0u; i < g_inf.cur_qsa_half; ++i) {
            htp_sincosf_pure((float) pos * g_inf.rope_inv_freq[i], &rs[i], &rc[i]);
        }
        const float *em = in_emb + (uint64_t) m * h;
        float *xm = xs + (uint64_t) m * hcm * h;
        for (uint32_t s = 0u; s < hcm; ++s) { memcpy(xm + s * h, em, h * sizeof(float)); }
    }
}

static void htp_pf_worker_exl3_gemm(const htp_inf_worker_t *w, uint32_t u, uint32_t bp) {
    HTP_ASSERT(w != NULL && w->worker_id < HTP_MAX_WORKERS && g_inf.pf_vtcm != NULL);
    HTP_ASSERT(g_inf.cur_tiles != NULL && g_inf.pf_shared_vtcm != NULL);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw;
    const uint32_t m0 = g_inf.pf_m0, mc = g_inf.pf_m_cnt;
    const uint32_t cols_k = g_inf.cur_desc.cols_k, rows_n = g_inf.cur_desc.rows_n;
    const uint32_t sk_cnt = cols_k / 128u, kb_cnt = (sk_cnt + 7u) / 8u;
    const uint32_t ch = ((g_inf.cur_req.flags & HTP_INFER_FLAG_CHAIN8) != 0u) ? 1u : 0u;
    htp_vec_u *cb = (ch != 0u && g_inf.chain_buf != NULL)
        ? (g_inf.chain_buf + (uint64_t) wid * INF_CHAIN_WORKER_VECS) : NULL;
    htp_vec_u *xi8 = (htp_vec_u *) g_inf.pf_shared_vtcm;
    htp_vec_u *xsc = xi8 + (uint64_t) sk_cnt * mc * 4u;
    htp_vec_u *xbias = xsc + (uint64_t) kb_cnt * mc;
    HTP_ASSERT(((uint64_t) sk_cnt * mc * 4u + (uint64_t) kb_cnt * mc + mc) * 128u <=
        2176ULL * 1024ULL);
    uint32_t mb = 0u, me = 0u, blk_b = 0u, blk_e = 0u;
    htp_partition_sn_range(mc, nw, wid, &mb, &me);
    for (uint32_t m = mb; m < me; ++m) {
        const float *xp = g_inf.pf_x_in + (uint64_t) (m0 + m) * g_inf.pf_in_stride;
        if (g_inf.cur_desc.bits2 == HTP_BITS2_Q4LH) {
            htp_pf_prep_x_q4lh_hvx(xp, g_inf.cur_suh, cols_k, g_inf.cur_desc.scale_dtype,
                mc, m, (float *) g_inf.stage[wid].buf[0], xi8);
        } else {
            htp_pf_prep_x_i8_kblk_hvx(xp, g_inf.cur_suh, cols_k, g_inf.cur_desc.scale_dtype,
                mc, m, (float *) g_inf.stage[wid].buf[0], g_inf.ws->workers[wid].tmp_buf,
                xi8, xsc, xbias);
        }
    }
    htp_inf_worker_barrier(nw);
    htp_partition_sn_range(rows_n / 128u, nw, wid, &blk_b, &blk_e);
    if (w->hvx_locked != 0u && blk_b < blk_e) {
        const htp_pf_exl3_params_t p = {
            g_inf.cur_tiles, g_inf.cur_svh, xi8, xsc, xbias,
            g_inf.pf_y_out + (uint64_t) m0 * g_inf.pf_out_stride, NULL, NULL, NULL,
            rows_n, cols_k, g_inf.cur_desc.bits2, g_inf.cur_desc.scale_dtype,
            mc, mc, g_inf.pf_out_stride, blk_b, blk_e, u, bp
        };
        htp_run_pf_exl3_blocks_i8_hvx(g_inf.ws, cb, &g_inf.pf_vtcm[wid],
            &g_inf.stage[wid], wid, &p);
    }
}

_Static_assert(
    HTP_MAX_WORKERS * 49664u <= 512u * 1024u,
    "HC_MIX per-worker w_t_vtcm must fit in 512 KiB"
);
_Static_assert(
    5440u * 1024u + 512u * 1024u + HTP_PREFILL_VTCM_M * 4u * 2048u * 2u <= 8192u * 1024u,
    "HC_MIX VTCM hcn_f16 must fit within 8192 KiB"
);
_Static_assert(
    HTP_MAX_WORKERS * 98816u <= 2176u * 1024u,
    "MoE wgate/wup must fit in pf_shared_vtcm"
);
_Static_assert(
    15u * (8192u + 8192u * 4u + 8192u * 4u + 256u) <= 2176u * 1024u,
    "Small-b HC_MIX VTCM fits in pf_shared_vtcm"
);

static void htp_pf_hc_up_combine_fallback(
    uint32_t wid,
    uint32_t vb,
    uint32_t ve,
    uint32_t u,
    uint32_t bp
) {
    HTP_ASSERT(g_inf.cur_hc_desc != NULL && g_inf.cur_hc_base != NULL && wid < HTP_MAX_WORKERS);
    HTP_ASSERT(g_inf.pf_ws != NULL && g_inf.pf_shared_vtcm != NULL);
    const uint32_t nw = g_inf.cur_nw, m0 = g_inf.pf_m0, mc = g_inf.pf_m_cnt;
    const uint32_t hcm = g_inf.cfg.hc_mult, h = g_inf.cfg.hidden_size, lr = g_inf.cfg.hc_lowrank;
    const uint32_t hc_dim = hcm * h, pw0 = (wid == 0u && g_inf.prof_en != 0u) ? 1u : 0u;
    const htp_hc_desc_t *hc = g_inf.cur_hc_desc;
    const uint8_t *base = g_inf.cur_hc_base;
    float *hcn = (float *) (g_inf.pf_shared_vtcm + 128u * 1024u);
    float *hc_w = (float *) (g_inf.pf_shared_vtcm + 640u * 1024u);
    int8_t *tq = (int8_t *) (g_inf.pf_shared_vtcm + 1152u * 1024u);
    float *xsc = (float *) (g_inf.pf_ws + g_inf.pf_lay.hc_xsc_off) + (uint64_t) m0 * 8u;
    uint32_t rb = 0u, re = 0u;
    uint64_t tp = (pw0 != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_partition_sn_range(hc_dim, nw, wid, &rb, &re);
    htp_op_i8_gemm_k256_small_b_hvx(wid, &g_inf.stage[wid],
        (const int8_t *) (base + hc->up_off),
        (const float *) (base + hc->up_off + (uint64_t) hc_dim * lr),
        tq, xsc, 8u, mc, rb, re, hc_w, u, bp);
    htp_inf_worker_barrier(nw);
    if (pw0 != 0u) { htp_inf_prof_mark(HTP_PROF_HC_UP, tp, mc); }
    tp = (pw0 != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    if (vb < ve) {
        for (uint32_t m = 0u; m < mc; ++m) {
            htp_op_hc_combine_hvx(hcn + (uint64_t) m * hc_dim, hc_w + (uint64_t) m * hc_dim,
                hcm, h, vb, ve, g_inf.pf_y_out + (uint64_t) (m0 + m) * h);
        }
    }
    if (pw0 != 0u) { htp_inf_prof_mark(HTP_PROF_HC_COMB_INJ, tp, mc); }
}

static void htp_pf_worker_hc_mix_i8_small_b(const htp_inf_worker_t *w, uint32_t u, uint32_t bp) {
    HTP_ASSERT(w != NULL && g_inf.cur_hc_desc != NULL && g_inf.cur_hc_base != NULL);
    HTP_ASSERT(g_inf.pf_ws != NULL && g_inf.pf_shared_vtcm != NULL && g_inf.pf_m_cnt <= 15u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, m0 = g_inf.pf_m0, mc = g_inf.pf_m_cnt;
    const uint32_t hcm = g_inf.cfg.hc_mult, h = g_inf.cfg.hidden_size, lr = g_inf.cfg.hc_lowrank;
    const uint32_t hc_dim = hcm * h, fi = g_inf.cur_hc_fused_inj;
    const uint32_t pw0 = (wid == 0u && g_inf.prof_en != 0u) ? 1u : 0u;
    const float eps = g_inf.cur_rms_eps, inv_hc = 1.0f / (float) hcm;
    const htp_hc_desc_t *hc = g_inf.cur_hc_desc;
    const uint8_t *base = g_inf.cur_hc_base, *nw_raw = base + hc->norm_off;
    float *xs = (float *) (g_inf.pf_ws + g_inf.pf_lay.x_streams_off) + (uint64_t) m0 * hc_dim;
    float *hc_t = (float *) (g_inf.pf_ws + g_inf.pf_lay.hc_t_off) + (uint64_t) m0 * 264u;
    float *post = (float *) (g_inf.pf_ws + g_inf.pf_lay.hc_post_off) + (uint64_t) m0 * 8u;
    float *xsc = (float *) (g_inf.pf_ws + g_inf.pf_lay.hc_xsc_off) + (uint64_t) m0 * 8u;
    const float *py = (g_inf.pf_hc_pending_y != NULL)
        ? (g_inf.pf_hc_pending_y + (uint64_t) m0 * h) : NULL;
    int8_t *xi8 = (int8_t *) g_inf.pf_shared_vtcm;
    float *hcn = (float *) (g_inf.pf_shared_vtcm + 128u * 1024u);
    int8_t *tq = (int8_t *) (g_inf.pf_shared_vtcm + 1152u * 1024u);
    uint64_t tp = (pw0 != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    uint32_t b0 = 0u, e0 = 0u, rb = 0u, re = 0u, mb = 0u, me = 0u, vb = 0u, ve = 0u;
    htp_partition_sn_range(mc * hcm, nw, wid, &b0, &e0);
    for (uint32_t idx = b0; idx < e0; ++idx) {
        const uint32_t m = idx / hcm, s = idx % hcm;
        xsc[m * 8u + s] = htp_op_hc_apply_rmsnorm_i8_1w_hvx(xs + idx * h,
            (py != NULL) ? (py + (uint64_t) m * h) : NULL, post[m * 8u + s],
            (const float *) nw_raw + s * h, h, eps, hcn + idx * h, xi8 + idx * h,
            &g_inf.ws->workers[wid].tmp_buf[0]);
    }
    htp_inf_worker_barrier(nw);
    if (pw0 != 0u) { htp_inf_prof_mark(HTP_PROF_HC_NORM, tp, mc); }
    tp = (pw0 != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    const uint32_t d_rows = lr + ((fi != 0u) ? hcm : 0u);
    htp_partition_sn_range(d_rows, nw, wid, &rb, &re);
    htp_op_i8_gemm_4stream_small_b_hvx(wid, &g_inf.stage[wid],
        (const int8_t *) (base + hc->down_off),
        (const float *) (base + hc->down_off + (uint64_t) d_rows * hc_dim),
        xi8, xsc, 8u, mc, rb, re, hc_t, 264u, u, bp);
    htp_inf_worker_barrier(nw);
    if (pw0 != 0u) { htp_inf_prof_mark(HTP_PROF_HC_DOWN, tp, mc); }
    htp_partition_sn_range(mc, nw, wid, &mb, &me);
    for (uint32_t m = mb; m < me; ++m) {
        if (fi != 0u) {
            for (uint32_t s = 0u; s < hcm; ++s) {
                post[m * 8u + s] = 2.0f * htp_sigmoidf_pure(hc_t[m * 264u + lr + s] * inv_hc);
            }
        }
        xsc[m * 8u + 4u] = htp_op_scale_silu_to_i8_hvx(hc_t + m * 264u, inv_hc, lr, tq + m * 256u);
    }
    htp_inf_worker_barrier(nw);
    tp = (pw0 != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_partition_sn_range(h / 32u, nw, wid, &vb, &ve);
    if (hcm == 4u && h == 2048u && lr == 256u) {
        htp_op_i8_hc_up_combine_small_b_hvx(wid, &g_inf.stage[wid],
            (const int8_t *) (base + hc->up_off),
            (const float *) (base + hc->up_off + (uint64_t) hc_dim * lr),
            tq, xsc, 8u, hcn, mc, vb, ve, g_inf.pf_y_out + (uint64_t) m0 * h, u, bp);
        if (pw0 != 0u) { htp_inf_prof_mark(HTP_PROF_HC_UP, tp, mc); }
        return;
    }
    htp_pf_hc_up_combine_fallback(wid, vb, ve, u, bp);
}

static void htp_pf_worker_hc_mix_i8(const htp_inf_worker_t *w, uint32_t u, uint32_t bp) {
    HTP_ASSERT(w != NULL && g_inf.cur_hc_desc != NULL && g_inf.cur_hc_base != NULL);
    HTP_ASSERT(g_inf.pf_ws != NULL && g_inf.pf_shared_vtcm != NULL && g_inf.pf_m_cnt <= g_inf.pf_b);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw;
    const uint32_t m0 = g_inf.pf_m0, mc = g_inf.pf_m_cnt;
    const uint32_t hcm = g_inf.cfg.hc_mult, h = g_inf.cfg.hidden_size, lr = g_inf.cfg.hc_lowrank;
    const uint32_t hc_dim = hcm * h, fi = g_inf.cur_hc_fused_inj;
    const float eps = g_inf.cur_rms_eps, inv_hc = 1.0f / (float) hcm;
    const htp_hc_desc_t *hc = g_inf.cur_hc_desc;
    const uint8_t *base = g_inf.cur_hc_base;
    const float *nw_p = (const float *) (base + hc->norm_off);
    float *xs = (float *) (g_inf.pf_ws + g_inf.pf_lay.x_streams_off) + (uint64_t) m0 * hc_dim;
    float *hc_t = (float *) (g_inf.pf_ws + g_inf.pf_lay.hc_t_off) + (uint64_t) m0 * 264u;
    float *post = (float *) (g_inf.pf_ws + g_inf.pf_lay.hc_post_off) + (uint64_t) m0 * 8u;
    float *xsc = (float *) (g_inf.pf_ws + g_inf.pf_lay.hc_xsc_off) + (uint64_t) m0 * 8u;
    const float *py_base = (g_inf.pf_hc_pending_y != NULL)
        ? (g_inf.pf_hc_pending_y + (uint64_t) m0 * h) : NULL;
    int8_t *xi8 = (int8_t *) g_inf.pf_shared_vtcm;
    htp_vec_u *xt = (htp_vec_u *) (g_inf.pf_shared_vtcm + 1024u * 1024u);
    int8_t *tq = (int8_t *) (g_inf.pf_ws + g_inf.pf_lay.hc_tq_off);
    int32_t *t_sum = (int32_t *) (g_inf.pf_ws + g_inf.pf_lay.hc_tq_off +
        (uint64_t) g_inf.pf_b * 256u);
    uint8_t *pf_v_raw = (uint8_t *) g_inf.pf_vtcm;
    htp_vec_u *w_t_vtcm = (htp_vec_u *) (pf_v_raw + (uint64_t) wid * 49664u);
    uint16_t *hcn_f16 = (uint16_t *) (pf_v_raw + 512u * 1024u);
    uint32_t ib = 0u, ie = 0u, tb = 0u, te = 0u, rb = 0u, re = 0u, mb = 0u, me = 0u;
    htp_partition_sn_range(mc * hcm, nw, wid, &ib, &ie);
    for (uint32_t idx = ib; idx < ie; ++idx) {
        const uint32_t m = idx / hcm, s = idx % hcm;
        xsc[m * 8u + s] = htp_op_hc_apply_rmsnorm_f16_i8_1w_hvx(xs + idx * h,
            (py_base != NULL) ? (py_base + (uint64_t) m * h) : NULL, post[m * 8u + s],
            nw_p + s * h, h, eps, (float *) g_inf.stage[wid].buf[0], hcn_f16 + idx * h,
            xi8 + idx * h, &g_inf.ws->workers[wid].tmp_buf[0]);
    }
    htp_inf_worker_barrier(nw);
    const uint32_t t_blks = ((mc + 31u) / 32u) * hcm * (h / 128u);
    htp_partition_sn_range(t_blks, nw, wid, &tb, &te);
    if (tb < te) {
        htp_op_hc_transpose_x_i8_hvx(xi8, h, hcm, mc, tb, te, w_t_vtcm, xt);
    }
    htp_inf_worker_barrier(nw);
    htp_partition_sn_range(lr + ((fi != 0u) ? hcm : 0u), nw, wid, &rb, &re);
    if (rb < re) {
        const uint32_t d_rows = lr + ((fi != 0u) ? hcm : 0u);
        htp_op_i8_gemm_4stream_t32_hvx(wid, &g_inf.stage[wid],
            (const int8_t *) (base + hc->down_off),
            (const float *) (base + hc->down_off + (uint64_t) d_rows * hc_dim),
            xt, xsc, 8u, mc, rb, re, hc_t, 264u, u, bp);
    }
    htp_inf_worker_barrier(nw);
    htp_partition_sn_range(mc, nw, wid, &mb, &me);
    for (uint32_t m = mb; m < me; ++m) {
        if (fi != 0u) {
            for (uint32_t s = 0u; s < hcm; ++s) {
                post[m * 8u + s] = 2.0f * htp_sigmoidf_pure(hc_t[m * 264u + lr + s] * inv_hc);
            }
        }
        xsc[m * 8u + 4u] = htp_op_scale_silu_to_i8_sum_hvx(
            hc_t + m * 264u, inv_hc, lr, tq + m * 256u, &t_sum[m]);
    }
    htp_inf_worker_barrier(nw);
    uint32_t vb = 0u, ve = 0u;
    htp_partition_sn_range(h / 32u, nw, wid, &vb, &ve);
    if (vb < ve) {
        htp_op_i8_hc_up_combine_t32_hvx(wid, &g_inf.stage[wid], w_t_vtcm,
            (const int8_t *) (base + hc->up_off),
            (const float *) (base + hc->up_off + (uint64_t) hc_dim * lr),
            tq, t_sum, xsc, 8u, hcn_f16, mc, vb, ve, g_inf.pf_y_out + (uint64_t) m0 * h, u, bp);
    }
}

static void htp_pf_worker_hc_mix_f16(const htp_inf_worker_t *w, uint32_t u, uint32_t bp) {
    HTP_ASSERT(w != NULL && g_inf.cur_hc_desc != NULL && g_inf.cur_hc_base != NULL);
    HTP_ASSERT(g_inf.pf_ws != NULL && g_inf.pf_m_cnt >= 1u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw;
    const uint32_t m0 = g_inf.pf_m0, mc = g_inf.pf_m_cnt;
    const uint32_t hcm = g_inf.cfg.hc_mult, h = g_inf.cfg.hidden_size, lr = g_inf.cfg.hc_lowrank;
    const uint32_t hc_dim = hcm * h, fi = g_inf.cur_hc_fused_inj, use_c = g_inf.cur_fused_out;
    const float eps = g_inf.cur_rms_eps, inv_hc = 1.0f / (float) hcm;
    const htp_hc_desc_t *hc = g_inf.cur_hc_desc;
    const uint8_t *base = g_inf.cur_hc_base;
    const float *nw_p = (const float *) (base + hc->norm_off);
    float *xs = (float *) (g_inf.pf_ws + g_inf.pf_lay.x_streams_off) + (uint64_t) m0 * hc_dim;
    float *hcn = (float *) (g_inf.pf_ws + g_inf.pf_lay.hc_normed_off) + (uint64_t) m0 * hc_dim;
    uint16_t *xf16 = (uint16_t *) g_inf.pf_shared_vtcm;
    float *hc_t = (float *) (g_inf.pf_ws + g_inf.pf_lay.hc_t_off) + (uint64_t) m0 * 264u;
    uint16_t *tf16 = (uint16_t *) (g_inf.pf_shared_vtcm + 1024u * 1024u);
    float *post = (float *) (g_inf.pf_ws + g_inf.pf_lay.hc_post_off) + (uint64_t) m0 * 8u;
    float *hc_w = (float *) (g_inf.pf_ws + g_inf.pf_lay.proj_buf_off) + (uint64_t) m0 * hc_dim;
    const float *py = (g_inf.pf_hc_pending_y != NULL)
        ? (g_inf.pf_hc_pending_y + (uint64_t) m0 * h) : NULL;
    uint32_t ib = 0u, ie = 0u, rb = 0u, re = 0u, mb = 0u, me = 0u;
    htp_partition_sn_range(mc * hcm, nw, wid, &ib, &ie);
    for (uint32_t idx = ib; idx < ie; ++idx) {
        const uint32_t m = idx / hcm, s = idx % hcm;
        htp_op_hc_apply_rmsnorm_f16_1w_hvx(xs + idx * h,
            (py != NULL) ? (py + (uint64_t) m * h) : NULL, post[m * 8u + s],
            nw_p + s * h, h, eps, hcn + idx * h, xf16 + idx * h,
            &g_inf.ws->workers[wid].tmp_buf[0]);
    }
    htp_inf_worker_barrier(nw);
    htp_partition_sn_range(lr + ((fi != 0u) ? hcm : 0u), nw, wid, &rb, &re);
    if (rb < re) {
        htp_op_f16_gemm_rows_b_hvx(wid, &g_inf.stage[wid],
            (const uint16_t *) (base + hc->down_off), xf16, hc_dim, mc, rb, re, hc_t, 264u, u, bp);
    }
    if (use_c != 0u && fi == 0u && hc->inject_off != 0ULL) {
        uint32_t jb = 0u, je = 0u;
        htp_partition_sn_range(hcm, nw, wid, &jb, &je);
        if (jb < je) {
            htp_op_f16_gemm_rows_b_hvx(wid, &g_inf.stage[wid],
                (const uint16_t *) (base + hc->inject_off), xf16, hc_dim, mc,
                jb, je, post, 8u, u, bp);
        }
    }
    htp_inf_worker_barrier(nw);
    htp_partition_sn_range(mc, nw, wid, &mb, &me);
    for (uint32_t m = mb; m < me; ++m) {
        if (use_c != 0u && (fi != 0u || hc->inject_off != 0ULL)) {
            for (uint32_t s = 0u; s < hcm; ++s) {
                const float raw = (fi != 0u) ? hc_t[m * 264u + lr + s] : post[m * 8u + s];
                post[m * 8u + s] = 2.0f * htp_sigmoidf_pure(raw * inv_hc);
            }
        }
        htp_op_scale_silu_to_f16_hvx(hc_t + m * 264u, inv_hc, lr, tf16 + m * lr);
    }
    htp_inf_worker_barrier(nw);
    htp_partition_sn_range(hc_dim, nw, wid, &rb, &re);
    if (rb < re) {
        htp_op_f16_gemm_rows_b_hvx(wid, &g_inf.stage[wid],
            (const uint16_t *) (base + hc->up_off), tf16, lr, mc, rb, re, hc_w, hc_dim, u, bp);
    }
    htp_inf_worker_barrier(nw);
    for (uint32_t m = mb; m < me; ++m) {
        htp_op_hc_combine_hvx(hcn + (uint64_t) m * hc_dim, hc_w + (uint64_t) m * hc_dim,
            hcm, h, 0u, h / 32u, g_inf.pf_y_out + (uint64_t) (m0 + m) * h);
    }
}

static void htp_pf_worker_ple_gate(const htp_inf_worker_t *w) {
    HTP_ASSERT(w != NULL && w->worker_id < HTP_MAX_WORKERS && g_inf.cur_vec_a != NULL);
    HTP_ASSERT(g_inf.pf_ws != NULL && g_inf.pf_b >= 1u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, b = g_inf.pf_b;
    const uint32_t h = g_inf.cfg.hidden_size, hcm = g_inf.cfg.hc_mult, hc_dim = hcm * h;
    const uint8_t *base = (const uint8_t *) g_inf.cur_vec_a;
    const struct htp_ple_desc *ple = &g_inf.cfg.ple;
    const float eps = g_inf.cur_rms_eps, gscale = g_inf.cur_scale_alpha;
    float *xs = (float *) (g_inf.pf_ws + g_inf.pf_lay.x_streams_off);
    float *hcn = (float *) (g_inf.pf_ws + g_inf.pf_lay.hc_normed_off);
    float *proj = (float *) (g_inf.pf_ws + g_inf.pf_lay.proj_buf_off);
    const float *pval = (const float *) (g_inf.pf_ws + g_inf.pf_lay.ple_val_off);
    float *k_tmp = (float *) &g_inf.stage[wid].buf[0][0];
    float *q_tmp = (float *) &g_inf.stage[wid].buf[0][64];
    htp_vec_u *tmp = &g_inf.ws->workers[wid].tmp_buf[0];
    uint32_t ib = 0u, ie = 0u;
    htp_partition_sn_range(b * hcm, nw, wid, &ib, &ie);
    for (uint32_t idx = ib; idx < ie; ++idx) {
        const uint32_t m = idx / hcm, s = idx % hcm;
        float *pms = proj + (uint64_t) m * hc_dim + s * h;
        htp_op_rmsnorm_1w_hvx(pms, (const float *) (base + ple->norm_key_off) + s * h,
            h, eps, k_tmp, tmp);
        htp_op_rmsnorm_1w_hvx(xs + (uint64_t) m * hc_dim + s * h,
            (const float *) (base + ple->norm_query_off) + s * h, h, eps, q_tmp, tmp);
        htp_op_ple_gate_stream_hvx(q_tmp, k_tmp, pval + (uint64_t) m * h, h, gscale, pms, tmp);
        if (ple->conv_kernel == 4u) {
            htp_op_rmsnorm_1w_hvx(pms, (const float *) (base + ple->norm_conv_off) + s * h,
                h, eps, hcn + (uint64_t) m * hc_dim + s * h, tmp);
        }
    }
}

static void htp_pf_worker_ple_conv4(const htp_inf_worker_t *w) {
    HTP_ASSERT(w != NULL && w->worker_id < HTP_MAX_WORKERS && g_inf.cur_vec_a != NULL);
    HTP_ASSERT(g_inf.pf_ws != NULL && g_inf.cfg.ple.conv_kernel == 4u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, b = g_inf.pf_b;
    const uint32_t hc_dim = g_inf.cfg.hc_mult * g_inf.cfg.hidden_size;
    const struct htp_ple_desc *ple = &g_inf.cfg.ple;
    const uint32_t st_len = 3u * ple->conv_dilation;
    float *ring = (float *) (g_inf.state_buf + g_inf.layout.ple_conv_off);
    float *hcn = (float *) (g_inf.pf_ws + g_inf.pf_lay.hc_normed_off);
    float *proj = (float *) (g_inf.pf_ws + g_inf.pf_lay.proj_buf_off);
    float *xs = (float *) (g_inf.pf_ws + g_inf.pf_lay.x_streams_off);
    const float *cw = (const float *) g_inf.cur_vec_a;
    uint32_t vb = 0u, ve = 0u;
    htp_partition_sn_range(hc_dim / 32u, nw, wid, &vb, &ve);
    if (vb >= ve) { return; }
    for (uint32_t m = 0u; m < b; ++m) {
        const int32_t cp = (int32_t) (g_inf.pf_pos0 + m);
        const int32_t p0 = cp - (int32_t) (3u * ple->conv_dilation);
        const int32_t p1 = cp - (int32_t) (2u * ple->conv_dilation);
        const int32_t p2 = cp - (int32_t) ple->conv_dilation;
        const float *h0 = (p0 >= 0) ? (ring + ((uint32_t) p0 % st_len) * hc_dim) : NULL;
        const float *h1 = (p1 >= 0) ? (ring + ((uint32_t) p1 % st_len) * hc_dim) : NULL;
        const float *h2 = (p2 >= 0) ? (ring + ((uint32_t) p2 % st_len) * hc_dim) : NULL;
        float *rdst = ring + ((uint32_t) cp % st_len) * hc_dim;
        htp_op_ple_conv4_hvx(h0, h1, h2, hcn + (uint64_t) m * hc_dim, cw, rdst,
            proj + (uint64_t) m * hc_dim, vb, ve);
        htp_op_vec_add_hvx(xs + (uint64_t) m * hc_dim, proj + (uint64_t) m * hc_dim, vb, ve);
    }
}

static void htp_pf_worker_qsa_prep(const htp_inf_worker_t *w) {
    HTP_ASSERT(w != NULL && w->worker_id < HTP_MAX_WORKERS && g_inf.cur_layer != NULL);
    HTP_ASSERT(g_inf.pf_ws != NULL && g_inf.pf_b >= 1u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, b = g_inf.pf_b;
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const uint32_t qh = g_inf.cfg.qsa_heads, kvh = g_inf.cfg.qsa_kv_heads;
    const uint32_t hd = g_inf.cfg.qsa_head_dim, kv_dim = kvh * hd;
    const uint32_t il = ((g_inf.cfg.flags & HTP_MODEL_FLAG_QSA_INTERL_G) != 0u) ? 1u : 0u;
    const uint32_t kv_i8 = g_inf.cur_kv_int8, tot_h = qh + kvh;
    const float eps = g_inf.cur_rms_eps;
    const float *rcos = (const float *) (g_inf.pf_ws + g_inf.pf_lay.rope_cos_off);
    const float *rsin = (const float *) (g_inf.pf_ws + g_inf.pf_lay.rope_sin_off);
    float *proj = (float *) (g_inf.pf_ws + g_inf.pf_lay.proj_buf_off);
    float *kvp = (float *) (g_inf.pf_ws + g_inf.pf_lay.kv_proj_off);
    htp_vec_u *scr = &g_inf.ws->workers[wid].tmp_buf[0];
    const uint64_t l_off = (uint64_t) ld->type_idx * g_inf.cfg.max_seq_len * kv_dim;
    const uint64_t s_off = (uint64_t) ld->type_idx * g_inf.cfg.max_seq_len * (kv_dim / 64u);
    uint32_t ib = 0u, ie = 0u;
    htp_partition_sn_range(b * tot_h, nw, wid, &ib, &ie);
    for (uint32_t wi = ib; wi < ie; ++wi) {
        const uint32_t m = wi / tot_h, idx = wi % tot_h, cp = g_inf.pf_pos0 + m;
        if (idx < qh) {
            if (g_inf.cur_fused_out != 0u) { continue; }
            float *qptr = proj + (uint64_t) m * ld->proj0.rows_n +
                ((il != 0u) ? (idx * 2u * hd) : (idx * hd));
            htp_op_qsa_prep_q_rot_hvx(qptr, g_inf.cur_qsa_qn, g_inf.cur_qsa_kcal,
                rcos + m * 128u, rsin + m * 128u, hd, g_inf.cur_qsa_rot_dim, eps, scr);
            continue;
        }
        const uint32_t kh = idx - qh;
        const uint64_t te = l_off + (uint64_t) cp * kv_dim + kh * hd;
        const uint64_t se = s_off + (uint64_t) cp * (kv_dim / 64u) + kh * (hd / 64u);
        const uint64_t k_off = htp_inf_qsa_k_off(), v_off = htp_inf_qsa_v_off();
        const uint64_t ks_off = htp_inf_qsa_ks_off(), vs_off = htp_inf_qsa_vs_off();
        const struct htp_qsa_kv_prep_args pa = {
            kvp + (uint64_t) m * 2u * kv_dim + kh * hd,
            kvp + (uint64_t) m * 2u * kv_dim + kv_dim + kh * hd,
            g_inf.cur_qsa_kn, (g_inf.cur_qsa_kcal != NULL) ? (g_inf.cur_qsa_kcal + hd) : NULL,
            rcos + m * 128u, rsin + m * 128u, hd, g_inf.cur_qsa_rot_dim, eps, kv_i8,
            (kv_i8 != 0u) ? (void *) (g_inf.state_buf + k_off + te)
                : (void *) ((uint16_t *) (g_inf.state_buf + k_off) + te),
            (kv_i8 != 0u) ? (void *) (g_inf.state_buf + v_off + te)
                : (void *) ((uint16_t *) (g_inf.state_buf + v_off) + te),
            (kv_i8 != 0u) ? ((uint16_t *) (g_inf.state_buf + ks_off) + se) : NULL,
            (kv_i8 != 0u) ? ((uint16_t *) (g_inf.state_buf + vs_off) + se) : NULL
        };
        htp_op_qsa_prep_kv_ex_hvx(&pa, scr);
    }
}

static void htp_pf_idx_norm_rope_tok(
    float *v,
    const float *nw,
    uint32_t dk,
    uint32_t rot_dim,
    const float *rcos,
    const float *rsin,
    float eps
) {
    HTP_ASSERT(v != NULL && nw != NULL && rcos != NULL && rsin != NULL);
    HTP_ASSERT(dk > 0u && rot_dim <= dk);
    float sq = 0.0f;
    for (uint32_t d = 0u; d < dk; ++d) { sq += v[d] * v[d]; }
    const float inv = htp_rsqrtf_pure(sq / (float) dk + eps);
    for (uint32_t d = 0u; d < dk; ++d) { v[d] = (v[d] * inv) * nw[d]; }
    const uint32_t half = rot_dim / 2u;
    for (uint32_t i = 0u; i < half; ++i) {
        const float x0 = v[i], x1 = v[i + half], c = rcos[i], s = rsin[i];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
}

static void htp_pf_idx_select_topk(
    uint32_t wid,
    const float *qk_m,
    uint32_t nh,
    uint32_t dk,
    const uint16_t *pool_l,
    uint32_t nb_q,
    uint32_t topk,
    uint32_t *sel_out
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && qk_m != NULL && pool_l != NULL && sel_out != NULL);
    HTP_ASSERT(nh >= 1u && dk <= 256u && topk >= 1u && topk <= 512u);
    float *chunk = g_pf_idx_chunk[wid], *hsc = g_pf_idx_hsc[wid];
    uint32_t *hblk = g_pf_idx_hblk[wid];
    htp_op_idx_heap_init_l1(topk, hsc, hblk);
    for (uint32_t b0 = 0u; b0 < nb_q; b0 += 256u) {
        const uint32_t cnt = (nb_q - b0 < 256u) ? (nb_q - b0) : 256u;
        htp_op_idx_score_range_hvx(qk_m, nh, dk, pool_l, b0, b0 + cnt, chunk);
        htp_op_idx_heap_update_l1(chunk, b0, cnt, topk, hsc, hblk);
    }
    htp_op_idx_heap_finish_l1(topk, hblk, sel_out);
}

__attribute__((noinline))
static void htp_pf_idx_pool_blk_hvx(
    const float *qk_blk,
    uint32_t idx_stride,
    uint32_t nh_dk,
    uint32_t dk,
    uint32_t cr,
    uint32_t rot,
    const float *rcos_m,
    const float *rsin_m,
    float eps,
    float *mk_vtcm,
    htp_vec_u *scr,
    uint16_t *pool_dst
) {
    HTP_ASSERT(qk_blk != NULL && mk_vtcm != NULL && scr != NULL && pool_dst != NULL);
    HTP_ASSERT(dk >= 64u && dk <= 256u && (dk % 64u) == 0u && cr >= 1u);
    const uint32_t dk_v = dk / 32u;
    const HVX_UVector *r0 = (const HVX_UVector *) (qk_blk + nh_dk);
    HVX_Vector *mv = (HVX_Vector *) mk_vtcm;
    for (uint32_t v = 0u; v < dk_v; ++v) { mv[v] = r0[v]; }
    for (uint32_t r = 1u; r < cr; ++r) {
        const HVX_UVector *rr = (const HVX_UVector *) (qk_blk + (uint64_t) r * idx_stride + nh_dk);
        for (uint32_t v = 0u; v < dk_v; ++v) {
            mv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(mv[v], rr[v]));
        }
    }
    const float inv_cr = 1.0f / (float) cr;
    const uint32_t ibits = *(const uint32_t *) (const void *) &inv_cr;
    const HVX_Vector vinv = Q6_V_vsplat_R((int32_t) ibits);
    for (uint32_t v = 0u; v < dk_v; ++v) {
        mv[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(mv[v], vinv));
    }
    htp_op_qsa_prep_q_rot_hvx(mk_vtcm, g_inf.cur_qsa_kn, NULL, rcos_m, rsin_m, dk, rot, eps, scr);
    htp_op_f32_to_f16_hvx(mk_vtcm, pool_dst, 0u, dk / 64u);
}

static void htp_pf_idx_pool_k(
    uint32_t wid,
    uint32_t nw,
    uint32_t b,
    uint32_t nh,
    uint32_t dk,
    uint32_t cr,
    uint32_t rot,
    uint32_t idx_stride,
    float eps,
    const float *qk,
    const float *rcos,
    const float *rsin,
    float *raw_l,
    uint16_t *pool_l
) {
    HTP_ASSERT(qk != NULL && raw_l != NULL && pool_l != NULL && wid < HTP_MAX_WORKERS);
    HTP_ASSERT(cr >= 1u && dk > 0u && dk <= 256u);
    if ((g_inf.pf_pos0 % cr) == 0u && (dk % 64u) == 0u && (rot % 64u) == 0u && rot <= dk) {
        const uint32_t n_full = b / cr, blk0 = g_inf.pf_pos0 / cr;
        uint32_t bb = 0u, be = 0u;
        htp_partition_sn_range(n_full, nw, wid, &bb, &be);
        float *mk = (float *) &g_inf.stage[wid].buf[0][0];
        htp_vec_u *scr = &g_inf.ws->workers[wid].tmp_buf[0];
        for (uint32_t bi = bb; bi < be; ++bi) {
            const uint32_t m0 = bi * cr;
            htp_pf_idx_pool_blk_hvx(qk + (uint64_t) m0 * idx_stride, idx_stride, nh * dk,
                dk, cr, rot, rcos + m0 * 128u, rsin + m0 * 128u, eps, mk, scr,
                pool_l + (uint64_t) (blk0 + bi) * dk);
        }
        if (wid == 0u) {
            for (uint32_t m = n_full * cr; m < b; ++m) {
                const uint32_t cp = g_inf.pf_pos0 + m;
                memcpy(raw_l + (uint64_t) (cp % cr) * dk,
                    qk + (uint64_t) m * idx_stride + nh * dk, dk * 4u);
            }
        }
        return;
    }
    if (wid != 0u) { return; }
    for (uint32_t m = 0u; m < b; ++m) {
        const uint32_t cp = g_inf.pf_pos0 + m;
        memcpy(raw_l + (uint64_t) (cp % cr) * dk,
            qk + (uint64_t) m * idx_stride + nh * dk, dk * 4u);
        if (((cp + 1u) % cr) == 0u) {
            const uint32_t blk = (cp + 1u) / cr - 1u;
            float mean_k[256];
            const float inv_cr = 1.0f / (float) cr;
            for (uint32_t d = 0u; d < dk; ++d) {
                float s = 0.0f;
                for (uint32_t r = 0u; r < cr; ++r) { s += raw_l[r * dk + d]; }
                mean_k[d] = s * inv_cr;
            }
            htp_inf_idx_norm_rope(mean_k, g_inf.cur_qsa_kn, dk, rot, blk * cr, eps);
            for (uint32_t d = 0u; d < dk; ++d) {
                pool_l[blk * dk + d] = htp_f32_to_f16_pure(mean_k[d]);
            }
        }
    }
}

static void htp_pf_worker_idx_prep(const htp_inf_worker_t *w) {
    HTP_ASSERT(w != NULL && g_inf.cur_layer != NULL && g_inf.pf_ws != NULL);
    HTP_ASSERT(g_inf.cfg.idx_compress > 0u && g_inf.cfg.idx_head_dim <= 256u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, b = g_inf.pf_b;
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const uint32_t nh = g_inf.cfg.idx_heads, dk = g_inf.cfg.idx_head_dim;
    const uint32_t cr = g_inf.cfg.idx_compress, rot = g_inf.cur_qsa_rot_dim;
    const uint32_t idx_stride = ld->idx_proj.rows_n;
    const float eps = htp_f32_from_bits(g_inf.cfg.rms_eps_bits);
    float *qk = (float *) (g_inf.pf_ws + g_inf.pf_lay.idx_qk_off);
    const float *rcos = (const float *) (g_inf.pf_ws + g_inf.pf_lay.rope_cos_off);
    const float *rsin = (const float *) (g_inf.pf_ws + g_inf.pf_lay.rope_sin_off);
    uint32_t *sel_blk = (uint32_t *) (g_inf.pf_ws + g_inf.pf_lay.idx_sel_blk_off);
    const uint32_t max_nb = g_inf.cfg.max_seq_len / cr;
    float *raw_l = (float *) (g_inf.state_buf + htp_inf_idx_raw_k_off()) +
        (uint64_t) ld->type_idx * cr * dk;
    uint16_t *pool_l = (uint16_t *) (g_inf.state_buf + htp_inf_idx_pool_k_off()) +
        (uint64_t) ld->type_idx * max_nb * dk;
    const uint32_t use_hvx_q = ((dk % 64u) == 0u && (rot % 64u) == 0u && rot <= dk) ? 1u : 0u;
    uint32_t mb = 0u, me = 0u;
    htp_partition_sn_range(b, nw, wid, &mb, &me);
    for (uint32_t m = mb; m < me; ++m) {
        for (uint32_t h = 0u; h < nh; ++h) {
            float *qh = qk + (uint64_t) m * idx_stride + h * dk;
            if (use_hvx_q != 0u) {
                htp_op_qsa_prep_q_rot_hvx(qh, g_inf.cur_qsa_qn, NULL,
                    rcos + m * 128u, rsin + m * 128u, dk, rot, eps,
                    &g_inf.ws->workers[wid].tmp_buf[0]);
            } else {
                htp_pf_idx_norm_rope_tok(qh, g_inf.cur_qsa_qn, dk, rot,
                    rcos + m * 128u, rsin + m * 128u, eps);
            }
        }
    }
    htp_inf_worker_barrier(nw);
    htp_pf_idx_pool_k(wid, nw, b, nh, dk, cr, rot, idx_stride, eps, qk, rcos, rsin,
        raw_l, pool_l);
    htp_inf_worker_barrier(nw);
    if (g_inf.cur_fused_out != 0u || g_inf.cfg.idx_budget < cr) { return; }
    const uint32_t topk = g_inf.cfg.idx_budget / cr;
    for (uint32_t m = mb; m < me; ++m) {
        const uint32_t cp = g_inf.pf_pos0 + m;
        if (cp >= g_inf.cfg.idx_budget) {
            htp_pf_idx_select_topk(wid, qk + (uint64_t) m * idx_stride, nh, dk, pool_l,
                (cp + 1u) / cr, topk, sel_blk + (uint64_t) m * 512u);
        }
    }
}

_Static_assert(
    400u * 1024u + HTP_MTP_MAX_VERIFY * HTP_INFER_MAX_TOPK * 128u <= 2176u * 1024u,
    "Cooperative small-b MoE VTCM buffers must fit in pf_shared_vtcm"
);

static void htp_pf_worker_qsa_heads(const htp_inf_worker_t *w) {
    HTP_ASSERT(w != NULL && g_inf.cur_layer != NULL && g_inf.pf_ws != NULL);
    HTP_ASSERT(g_inf.pf_qsa_n_groups >= 1u && g_inf.pf_qsa_g_sz >= 1u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, b = g_inf.pf_b;
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const uint32_t qh = g_inf.cfg.qsa_heads, kvh = g_inf.cfg.qsa_kv_heads;
    const uint32_t hd = g_inf.cfg.qsa_head_dim, kv_dim = kvh * hd, ratio = qh / kvh;
    const uint32_t ng = g_inf.pf_qsa_n_groups, gsz = g_inf.pf_qsa_g_sz;
    const uint32_t il = ((g_inf.cfg.flags & HTP_MODEL_FLAG_QSA_INTERL_G) != 0u) ? 1u : 0u;
    const uint32_t kv_i8 = g_inf.cur_kv_int8, cr = g_inf.cfg.idx_compress;
    const uint32_t has_idx = (ld->idx_proj.rows_n > 0u && cr > 0u &&
        g_inf.cfg.idx_budget >= cr) ? 1u : 0u;
    const uint64_t l_off = (uint64_t) ld->type_idx * g_inf.cfg.max_seq_len * kv_dim;
    const uint64_t s_off = (uint64_t) ld->type_idx * g_inf.cfg.max_seq_len * (kv_dim / 64u);
    const uint64_t k_off = htp_inf_qsa_k_off(), v_off = htp_inf_qsa_v_off();
    const uint64_t ks_off = htp_inf_qsa_ks_off(), vs_off = htp_inf_qsa_vs_off();
    const float *proj = (const float *) (g_inf.pf_ws + g_inf.pf_lay.proj_buf_off);
    float *attn_out = (float *) (g_inf.pf_ws + g_inf.pf_lay.attn_out_off);
    const uint32_t *sel_blk = (const uint32_t *) (g_inf.pf_ws + g_inf.pf_lay.idx_sel_blk_off);
    const void *kc = (kv_i8 != 0u)
        ? (const void *) (g_inf.state_buf + k_off + l_off)
        : (const void *) ((const uint16_t *) (g_inf.state_buf + k_off) + l_off);
    const void *vc = (kv_i8 != 0u)
        ? (const void *) (g_inf.state_buf + v_off + l_off)
        : (const void *) ((const uint16_t *) (g_inf.state_buf + v_off) + l_off);
    const uint16_t *ks = (kv_i8 != 0u)
        ? ((const uint16_t *) (g_inf.state_buf + ks_off) + s_off) : NULL;
    const uint16_t *vs = (kv_i8 != 0u)
        ? ((const uint16_t *) (g_inf.state_buf + vs_off) + s_off) : NULL;
    const uint32_t tm_sz = (b >= 32u) ? 4u
        : ((b >= 16u) ? 2u
        : ((b >= 4u && ng * 2u >= nw) ? 2u
        : ((b >= 2u && ng >= nw) ? b : 1u)));
    const uint32_t n_tb = (b + tm_sz - 1u) / tm_sz;
    const uint32_t q_hs = (il != 0u) ? (2u * hd) : hd;
    const float scale = htp_rsqrtf_pure((float) hd);
    for (uint32_t wi = wid; wi < n_tb * ng; wi += nw) {
        const uint32_t tb = wi / ng, grp = wi % ng, h0 = grp * gsz, m0 = tb * tm_sz;
        const uint32_t cur_tm = (b - m0 < tm_sz) ? (b - m0) : tm_sz;
        const uint32_t cp_last = g_inf.pf_pos0 + m0 + cur_tm - 1u;
        if (has_idx == 0u || cp_last < g_inf.cfg.idx_budget) {
            const float *pm0 = proj + (uint64_t) m0 * ld->proj0.rows_n;
            const float *qb = (il != 0u) ? (pm0 + h0 * 2u * hd) : (pm0 + h0 * hd);
            const float *gb = (il != 0u) ? (qb + hd) : (pm0 + qh * hd + h0 * hd);
            const htp_qsa_gqa_tile_args_t ta = {
                qb, gb, kc, vc, ks, vs, attn_out + (uint64_t) m0 * qh * hd + h0 * hd,
                ld->proj0.rows_n, q_hs, qh * hd, hd, cur_tm, gsz, kv_dim, h0 / ratio, hd,
                g_inf.pf_pos0 + m0, kv_i8, scale
            };
            htp_op_qsa_gqa_tile_hvx(&g_inf.stage[wid], &ta);
            continue;
        }
        for (uint32_t dt = 0u; dt < cur_tm; ++dt) {
            const uint32_t m = m0 + dt, cp = g_inf.pf_pos0 + m;
            const float *pm = proj + (uint64_t) m * ld->proj0.rows_n;
            const float *qb = (il != 0u) ? (pm + h0 * 2u * hd) : (pm + h0 * hd);
            const float *gb = (il != 0u) ? (qb + hd) : (pm + qh * hd + h0 * hd);
            const uint32_t ui = (cp >= g_inf.cfg.idx_budget) ? 1u : 0u;
            const htp_qsa_gqa_b_args_t qa = {
                qb, gb, kc, vc, ks, vs, (ui != 0u) ? (sel_blk + (uint64_t) m * 512u) : NULL,
                attn_out + (uint64_t) m * qh * hd + h0 * hd, q_hs, hd, gsz, kv_dim, h0 / ratio,
                hd, cp, kv_i8, (ui != 0u) ? (g_inf.cfg.idx_budget / cr) : 0u, cr,
                (ui != 0u) ? (((cp + 1u) / cr) * cr) : 0u, scale
            };
            htp_op_qsa_gqa_b_hvx(&g_inf.stage[wid], &qa);
        }
    }
}

static void htp_pf_worker_shared_gate_scale(
    const htp_inf_worker_t *w,
    uint32_t u,
    uint32_t bp
) {
    HTP_ASSERT(w != NULL && g_inf.cur_vec_a != NULL && g_inf.pf_ws != NULL);
    HTP_ASSERT(g_inf.pf_b >= 1u && g_inf.cfg.hidden_size >= 64u &&
        (g_inf.cfg.hidden_size % 64u) == 0u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, b = g_inf.pf_b;
    const uint32_t h = g_inf.cfg.hidden_size;
    uint32_t mb = 0u, me = 0u;
    htp_partition_sn_range(b, nw, wid, &mb, &me);
    htp_op_shared_gate_scale_b_hvx(wid, &g_inf.stage[wid], (const uint16_t *) g_inf.cur_vec_a,
        (const float *) (g_inf.pf_ws + g_inf.pf_lay.x_norm_off),
        (float *) (g_inf.pf_ws + g_inf.pf_lay.shared_out_off), h, mb, me, u, bp);
}

static __attribute__((aligned(128))) htp_vec_u g_pf_topk_l1[HTP_MAX_WORKERS][8];

static const htp_vec_u g_pf_lane_idx = {.w = {
    0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u,
    16u, 17u, 18u, 19u, 20u, 21u, 22u, 23u, 24u, 25u, 26u, 27u, 28u, 29u, 30u, 31u
}};

__attribute__((noinline))
static void htp_pf_router_topk256_hvx(
    const float *rm,
    uint32_t top_k,
    uint32_t *im,
    float *wm,
    htp_vec_u *buf8
) {
    HTP_ASSERT(rm != NULL && im != NULL && wm != NULL && buf8 != NULL);
    HTP_ASSERT(top_k >= 1u && top_k <= HTP_INFER_MAX_TOPK && (((uintptr_t) buf8) & 127u) == 0u);
    const HVX_UVector *ru = (const HVX_UVector *) rm;
    for (uint32_t v = 0u; v < 8u; ++v) { buf8[v].v = ru[v]; }
    const HVX_Vector step32 = Q6_V_vsplat_R(32);
    float top_v[HTP_INFER_MAX_TOPK];
    for (uint32_t k = 0u; k < top_k; ++k) {
        HVX_Vector cur_i = g_pf_lane_idx.v, best_v = buf8[0].v, best_i = cur_i;
        for (uint32_t v = 1u; v < 8u; ++v) {
            cur_i = Q6_Vw_vadd_VwVw(cur_i, step32);
            const HVX_Vector x = buf8[v].v;
            const HVX_VectorPred gt = Q6_Q_vcmp_gt_VsfVsf(x, best_v);
            best_v = Q6_V_vmux_QVV(gt, x, best_v);
            best_i = Q6_V_vmux_QVV(gt, cur_i, best_i);
        }
        for (uint32_t rot = 64u; rot >= 4u; rot >>= 1u) {
            const HVX_Vector rv = Q6_V_vror_VR(best_v, (int32_t) rot);
            const HVX_Vector ri = Q6_V_vror_VR(best_i, (int32_t) rot);
            const HVX_VectorPred gt = Q6_Q_vcmp_gt_VsfVsf(rv, best_v);
            const HVX_VectorPred eq = Q6_Q_vcmp_eq_VsfVsf(rv, best_v);
            const HVX_VectorPred ilt = Q6_Q_vcmp_gt_VuwVuw(best_i, ri);
            const HVX_VectorPred win = Q6_Q_or_QQ(gt, Q6_Q_and_QQ(eq, ilt));
            best_v = Q6_V_vmux_QVV(win, rv, best_v);
            best_i = Q6_V_vmux_QVV(win, ri, best_i);
        }
        const uint32_t bi = (uint32_t) Q6_R_vextract_VR(best_i, 0);
        HTP_ASSERT(bi < 256u);
        top_v[k] = buf8[bi >> 5u].f[bi & 31u];
        im[k] = bi;
        buf8[bi >> 5u].w[bi & 31u] = 0xFF7FFFFEu;
        __asm__ volatile("" ::: "memory");
    }
    float sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        wm[k] = htp_expf_pure(top_v[k] - top_v[0]);
        sum += wm[k];
    }
    const float inv = (sum > 0.0f) ? (1.0f / sum) : (1.0f / (float) top_k);
    for (uint32_t k = 0u; k < top_k; ++k) { wm[k] *= inv; }
}

static int g_pf_clean_all_rc = 1;
static const void *g_pf_cc_ptr;
static uint32_t g_pf_cc_bytes;
static qurt_mem_cache_op_t g_pf_cc_op;

static void htp_pf_worker_cache_clean(const htp_inf_worker_t *w) {
    HTP_ASSERT(w != NULL && g_pf_cc_ptr != NULL && g_pf_cc_bytes > 0u);
    HTP_ASSERT(g_pf_cc_op <= QURT_MEM_CACHE_FLUSH_INVALIDATE);
    const uint32_t n_cl = (g_pf_cc_bytes + 63u) / 64u;
    uint32_t lb = 0u, le = 0u;
    htp_partition_sn_range(n_cl, g_inf.cur_nw, w->worker_id, &lb, &le);
    if (lb < le) {
        const uint32_t off = lb * 64u;
        uint32_t len = (le - lb) * 64u;
        if (off + len > g_pf_cc_bytes) { len = g_pf_cc_bytes - off; }
        htp_inf_cache_clean((const uint8_t *) g_pf_cc_ptr + off, len, g_pf_cc_op);
    }
}

static void htp_pf_worker_router_topk(const htp_inf_worker_t *w) {
    HTP_ASSERT(w != NULL && g_inf.pf_ws != NULL && g_inf.pf_b >= 1u);
    HTP_ASSERT(g_inf.cfg.top_k >= 1u && g_inf.cfg.top_k <= HTP_INFER_MAX_TOPK);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, b = g_inf.pf_b;
    const uint32_t num_exp = g_inf.cfg.num_experts, top_k = g_inf.cfg.top_k;
    const float *rl = (const float *) (g_inf.pf_ws + g_inf.pf_lay.router_logits_off);
    uint32_t *tidx = (uint32_t *) (g_inf.pf_ws + g_inf.pf_lay.topk_idx_off);
    float *tw = (float *) (g_inf.pf_ws + g_inf.pf_lay.topk_w_off);
    htp_vec_u *buf10 = &g_inf.stage[wid].buf[0][0];
    uint32_t mb = 0u, me = 0u;
    htp_partition_sn_range(b, nw, wid, &mb, &me);
    for (uint32_t m = mb; m < me; ++m) {
        const float *rm = rl + (uint64_t) m * HTP_INFER_MAX_EXPERTS;
        uint32_t *im = tidx + (uint64_t) m * HTP_INFER_MAX_TOPK;
        float *wm = tw + (uint64_t) m * HTP_INFER_MAX_TOPK;
        if (num_exp == 256u) {
            (void) buf10;
            htp_pf_router_topk256_hvx(rm, top_k, im, wm, g_pf_topk_l1[wid]);
            continue;
        }
        float top_v[HTP_INFER_MAX_TOPK];
        for (uint32_t k = 0u; k < top_k; ++k) { top_v[k] = -1e38f; im[k] = num_exp; }
        for (uint32_t e = 0u; e < num_exp; ++e) {
            const float v = rm[e];
            if (v <= top_v[top_k - 1u]) { continue; }
            uint32_t pos = top_k - 1u;
            while (pos > 0u && v > top_v[pos - 1u]) {
                top_v[pos] = top_v[pos - 1u]; im[pos] = im[pos - 1u]; pos -= 1u;
            }
            top_v[pos] = v; im[pos] = e;
        }
        float sum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            wm[k] = htp_expf_pure(top_v[k] - top_v[0]);
            sum += wm[k];
        }
        const float inv = (sum > 0.0f) ? (1.0f / sum) : (1.0f / (float) top_k);
        for (uint32_t k = 0u; k < top_k; ++k) { wm[k] *= inv; }
    }
}

static void htp_pf_moe_prep_proj(
    uint32_t wid,
    uint32_t cur_b,
    const uint32_t *etm,
    const float *x_mat,
    uint32_t cols_k,
    const uint8_t *suh,
    uint32_t bits2,
    uint32_t sc_dtype,
    htp_vec_u *xi8,
    htp_vec_u *xsc,
    htp_vec_u *xb
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && cur_b >= 1u && x_mat != NULL && suh != NULL);
    HTP_ASSERT(cols_k >= 128u && (cols_k % 128u) == 0u && xi8 != NULL);
    float *xr_vtcm = (float *) g_inf.stage[wid].buf[0];
    htp_vec_u *tmp = g_inf.ws->workers[wid].tmp_buf;
    for (uint32_t j = 0u; j < cur_b; ++j) {
        const uint32_t row = (etm != NULL) ? etm[j] : j;
        const float *xp = x_mat + (uint64_t) row * cols_k;
        if (bits2 == HTP_BITS2_Q4LH) {
            htp_pf_prep_x_q4lh_hvx(xp, suh, cols_k, sc_dtype, cur_b, j, xr_vtcm, xi8);
        } else {
            htp_pf_prep_x_i8_kblk_hvx(xp, suh, cols_k, sc_dtype, cur_b, j, xr_vtcm, tmp,
                xi8, xsc, xb);
        }
    }
}

static void htp_pf_moe_run_sub(
    uint32_t wid,
    htp_vec_u *cb,
    uint32_t exp_id,
    uint32_t off,
    uint32_t cur_b,
    uint64_t su_u,
    uint64_t sv_u,
    uint64_t su_d,
    uint64_t sv_d,
    uint32_t u,
    uint32_t bp
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && cur_b >= 1u && cur_b <= HTP_PREFILL_E_SUB);
    HTP_ASSERT(g_inf.cur_layer != NULL && g_inf.cur_exp_base != NULL && g_inf.pf_vtcm != NULL);
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const uint32_t h = g_inf.cfg.hidden_size, inter = g_inf.cfg.moe_inter;
    const uint32_t e_sub = g_inf.pf_lay.e_sub, sk_h = h / 128u;
    HTP_ASSERT(e_sub <= 24u && sk_h <= 16u && inter <= 512u && g_inf.pf_shared_vtcm != NULL);
    const uint8_t *base = g_inf.cur_exp_base;
    const uint64_t eo = ld->expert_base_off + (uint64_t) exp_id * ld->expert_stride_bytes;
    const uint64_t wg_off = eo + ld->expert_gate_rel;
    const uint64_t wu_off = eo + ld->expert_up_rel;
    const uint64_t wd_off = eo + ld->expert_down_rel;
    const float *x_norm = (const float *) (g_inf.pf_ws + g_inf.pf_lay.x_norm_off);
    const uint32_t *etm = (const uint32_t *) (g_inf.pf_ws + g_inf.pf_lay.exp_tok_m_off) + off;
    const float *etw = (const float *) (g_inf.pf_ws + g_inf.pf_lay.exp_tok_w_off) + off;
    uint8_t *mw_base = g_inf.pf_shared_vtcm + (uint64_t) wid * 98816u;
    float *wgate = (float *) mw_base, *wup = (float *) (mw_base + 49152u);
    htp_vec_u *xi8 = &g_inf.pf_vtcm[wid].acc_m[24][0];
    htp_vec_u *xsc = &g_inf.pf_vtcm[wid].acc_m[120][0];
    htp_vec_u *xb = &g_inf.pf_vtcm[wid].acc_m[123][0];
    float *moe_p = (float *) (g_inf.pf_ws + g_inf.pf_lay.moe_part_off) +
        (uint64_t) wid * g_inf.pf_b * h;
    const htp_pf_exl3_params_t pg = {
        base + wg_off, base + wg_off + sv_u, xi8, xsc, xb, wgate, NULL, NULL, NULL,
        inter, h, ld->expert_bits2, ld->expert_scale_dtype, cur_b, cur_b, inter, 0u,
        inter / 128u, u, bp
    };
    uint64_t tpr = (wid == 0u && g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_pf_moe_prep_proj(wid, cur_b, etm, x_norm, h, base + wg_off + su_u,
        ld->expert_bits2, ld->expert_scale_dtype, xi8, xsc, xb);
    if (wid == 0u) { htp_inf_prof_mark(HTP_PROF_GEMV_X_ROT, tpr, cur_b); }
    htp_run_pf_exl3_blocks_i8_hvx(g_inf.ws, cb, &g_inf.pf_vtcm[wid], &g_inf.stage[wid], wid, &pg);
    tpr = (wid == 0u && g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_pf_moe_prep_proj(wid, cur_b, etm, x_norm, h, base + wu_off + su_u,
        ld->expert_bits2, ld->expert_scale_dtype, xi8, xsc, xb);
    if (wid == 0u) { htp_inf_prof_mark(HTP_PROF_GEMV_X_ROT, tpr, cur_b); }
    const htp_pf_exl3_params_t pu = {
        base + wu_off, base + wu_off + sv_u, xi8, xsc, xb, wup, NULL, NULL, NULL,
        inter, h, ld->expert_bits2, ld->expert_scale_dtype, cur_b, cur_b, inter, 0u,
        inter / 128u, u, bp
    };
    htp_run_pf_exl3_blocks_i8_hvx(g_inf.ws, cb, &g_inf.pf_vtcm[wid], &g_inf.stage[wid], wid, &pu);
    htp_op_silu_mul_hvx(wgate, wup, 0u, (cur_b * inter) / 32u);
    tpr = (wid == 0u && g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_pf_moe_prep_proj(wid, cur_b, NULL, wgate, inter, base + wd_off + su_d,
        ld->expert_bits2, ld->expert_scale_dtype, xi8, xsc, xb);
    if (wid == 0u) { htp_inf_prof_mark(HTP_PROF_GEMV_X_ROT, tpr, cur_b); }
    const htp_pf_exl3_params_t pd = {
        base + wd_off, base + wd_off + sv_d, xi8, xsc, xb, NULL, moe_p, etm, etw,
        h, inter, ld->expert_bits2, ld->expert_scale_dtype, cur_b, cur_b, h, 0u,
        h / 128u, u, bp
    };
    htp_run_pf_exl3_blocks_i8_hvx(g_inf.ws, cb, &g_inf.pf_vtcm[wid], &g_inf.stage[wid], wid, &pd);
}

static void htp_pf_moe_mark_touched(
    uint32_t wid,
    const uint32_t *etm,
    uint32_t cur_b,
    float *moe_w,
    uint32_t h
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && etm != NULL && moe_w != NULL);
    HTP_ASSERT(cur_b >= 1u && (h % 32u) == 0u);
    for (uint32_t j = 0u; j < cur_b; ++j) {
        const uint32_t tok = etm[j];
        const uint32_t w_i = tok >> 6u;
        const uint64_t bit = 1ULL << (tok & 63u);
        if ((g_pf_moe_touched[wid][w_i] & bit) == 0ULL) {
            g_pf_moe_touched[wid][w_i] |= bit;
            htp_op_zero_vecs_hvx(moe_w + (uint64_t) tok * h, 0u, h / 32u);
        }
    }
}

static void htp_pf_moe_reduce_row_hvx(
    float *dst_m,
    const float *const *hits,
    uint32_t n_hit,
    uint32_t nv
) {
    HTP_ASSERT(dst_m != NULL && hits != NULL && n_hit >= 1u && n_hit <= HTP_MAX_WORKERS);
    HTP_ASSERT(nv >= 1u && sizeof(HVX_Vector) == 128u);
    HVX_UVector *du = (HVX_UVector *) dst_m;
    for (uint32_t v = 0u; v < nv; ++v) {
        HVX_Vector acc = du[v];
        for (uint32_t k = 0u; k < n_hit; ++k) {
            const HVX_UVector *hu = (const HVX_UVector *) hits[k];
            acc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(acc, hu[v]));
        }
        du[v] = acc;
    }
}

static void htp_pf_moe_small_b_gu(
    const htp_inf_worker_t *w,
    htp_vec_u *cb,
    uint64_t su_u,
    uint64_t sv_u,
    uint32_t u,
    uint32_t bp
) {
    HTP_ASSERT(w != NULL && g_inf.cur_layer != NULL && g_inf.pf_shared_vtcm != NULL);
    HTP_ASSERT(g_inf.pf_moe_n_active <= HTP_INFER_MAX_EXPERTS && g_inf.pf_vtcm != NULL);
    const uint32_t wid = w->worker_id, na = g_inf.pf_moe_n_active;
    const uint32_t h = g_inf.cfg.hidden_size, inter = g_inf.cfg.moe_inter;
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const uint8_t *base = g_inf.cur_exp_base;
    const float *x_norm = (const float *) (g_inf.pf_ws + g_inf.pf_lay.x_norm_off);
    const uint32_t *etm = (const uint32_t *) (g_inf.pf_ws + g_inf.pf_lay.exp_tok_m_off);
    htp_vec_u *xi8 = &g_inf.pf_vtcm[wid].acc_m[24][0];
    htp_vec_u *xsc = &g_inf.pf_vtcm[wid].acc_m[120][0];
    htp_vec_u *xb = &g_inf.pf_vtcm[wid].acc_m[123][0];
    float *wg_all = (float *) g_inf.pf_shared_vtcm;
    float *wu_all = (float *) (g_inf.pf_shared_vtcm + 128u * 1024u);
    for (;;) {
        const uint32_t t = __atomic_fetch_add(&g_inf.pf_moe_next_exp, 1u, __ATOMIC_ACQ_REL);
        if (t >= 2u * na) { break; }
        const uint32_t ai = t >> 1u, is_up = t & 1u, e = g_inf.pf_moe_active[ai];
        const uint32_t cnt = g_inf.pf_moe_exp_cnt[e], off = g_inf.pf_moe_exp_off[e];
        const uint64_t eo = ld->expert_base_off + (uint64_t) e * ld->expert_stride_bytes;
        const uint64_t w_rel = eo + ((is_up != 0u) ? ld->expert_up_rel : ld->expert_gate_rel);
        uint32_t ur = u;
        if (cb != NULL && u != 0u && htp_is_chained_bits2(ld->expert_bits2)) {
            htp_prelaunch_gemv_cold_batch(wid, cb, base + w_rel, inter / 64u, 0u, h,
                ld->expert_bits2, bp);
            ur = 2u;
        }
        htp_pf_moe_prep_proj(wid, cnt, etm + off, x_norm, h, base + w_rel + su_u,
            ld->expert_bits2, ld->expert_scale_dtype, xi8, xsc, xb);
        const htp_pf_exl3_params_t p = {
            base + w_rel, base + w_rel + sv_u, xi8, xsc, xb,
            ((is_up != 0u) ? wu_all : wg_all) + (uint64_t) off * inter,
            NULL, NULL, NULL, inter, h, ld->expert_bits2, ld->expert_scale_dtype,
            cnt, cnt, inter, 0u, inter / 128u, ur, bp
        };
        htp_run_pf_exl3_blocks_i8_hvx(g_inf.ws, cb, &g_inf.pf_vtcm[wid],
            &g_inf.stage[wid], wid, &p);
    }
}

static void htp_pf_moe_down_run_dt(
    uint32_t wid,
    htp_vec_u *cb,
    uint64_t sv_d,
    uint32_t dt,
    uint32_t n_chunks,
    uint32_t ur,
    uint32_t bp
) {
    HTP_ASSERT(g_inf.cur_layer != NULL && g_inf.pf_shared_vtcm != NULL);
    HTP_ASSERT(dt < n_chunks * g_inf.pf_moe_n_active && n_chunks > 0u);
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const uint32_t h = g_inf.cfg.hidden_size, inter = g_inf.cfg.moe_inter;
    const uint32_t blk_per = 16u / n_chunks;
    const uint32_t ai = dt / n_chunks, blk_b = (dt % n_chunks) * blk_per;
    const uint32_t e = g_inf.pf_moe_active[ai];
    const uint32_t cnt = g_inf.pf_moe_exp_cnt[e], off = g_inf.pf_moe_exp_off[e];
    const uint64_t wd = ld->expert_base_off +
        (uint64_t) e * ld->expert_stride_bytes + ld->expert_down_rel;
    const uint8_t *base = g_inf.cur_exp_base;
    const htp_vec_u *xi8_dn = (const htp_vec_u *) (g_inf.pf_shared_vtcm + 256u * 1024u);
    const htp_vec_u *xsc_dn = (const htp_vec_u *) (g_inf.pf_shared_vtcm + 384u * 1024u);
    const htp_vec_u *xb_dn = (const htp_vec_u *) (g_inf.pf_shared_vtcm + 400u * 1024u);
    const float *etw = (const float *) (g_inf.pf_ws + g_inf.pf_lay.exp_tok_w_off);
    float *moe_all = (float *) (g_inf.pf_ws + g_inf.pf_lay.moe_part_off);
    const htp_pf_exl3_params_t pd = {
        base + wd, base + wd + sv_d, xi8_dn + (uint64_t) off * 16u,
        xsc_dn + off, xb_dn + off, moe_all, moe_all,
        &g_inf.pf_moe_et_slot[off], etw + off,
        h, inter, ld->expert_bits2, ld->expert_scale_dtype, cnt, cnt, h,
        blk_b, blk_b + blk_per, ur, bp
    };
    htp_run_pf_exl3_blocks_i8_hvx(g_inf.ws, cb, &g_inf.pf_vtcm[wid],
        &g_inf.stage[wid], wid, &pd);
}

static void htp_pf_moe_small_b_down(
    const htp_inf_worker_t *w,
    htp_vec_u *cb,
    uint64_t su_d,
    uint64_t sv_d,
    uint32_t u,
    uint32_t bp
) {
    HTP_ASSERT(w != NULL && g_inf.cur_layer != NULL && g_inf.pf_shared_vtcm != NULL);
    HTP_ASSERT(g_inf.cfg.hidden_size == 2048u && g_inf.cfg.moe_inter == 512u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, na = g_inf.pf_moe_n_active;
    const uint32_t h = g_inf.cfg.hidden_size, inter = g_inf.cfg.moe_inter;
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const uint8_t *base = g_inf.cur_exp_base;
    float *wg_all = (float *) g_inf.pf_shared_vtcm;
    float *wu_all = (float *) (g_inf.pf_shared_vtcm + 128u * 1024u);
    htp_vec_u *xi8_dn = (htp_vec_u *) (g_inf.pf_shared_vtcm + 256u * 1024u);
    htp_vec_u *xsc_dn = (htp_vec_u *) (g_inf.pf_shared_vtcm + 384u * 1024u);
    htp_vec_u *xb_dn = (htp_vec_u *) (g_inf.pf_shared_vtcm + 400u * 1024u);
    for (uint32_t ai = wid; ai < na; ai += nw) {
        const uint32_t e = g_inf.pf_moe_active[ai];
        const uint32_t cnt = g_inf.pf_moe_exp_cnt[e], off = g_inf.pf_moe_exp_off[e];
        const uint64_t wd = ld->expert_base_off +
            (uint64_t) e * ld->expert_stride_bytes + ld->expert_down_rel;
        float *wg = wg_all + (uint64_t) off * inter;
        htp_op_silu_mul_hvx(wg, wu_all + (uint64_t) off * inter, 0u, (cnt * inter) / 32u);
        htp_pf_moe_prep_proj(wid, cnt, NULL, wg, inter, base + wd + su_d,
            ld->expert_bits2, ld->expert_scale_dtype, xi8_dn + (uint64_t) off * 16u,
            xsc_dn + off, xb_dn + off);
    }
    const uint32_t n_chunks = (na >= 8u) ? 2u : 4u, blk_per = 16u / n_chunks;
    const uint32_t total_dt = n_chunks * na;
    if (wid == 0u) {
        __atomic_store_n(&g_inf.pf_moe_next_down, (nw < total_dt) ? nw : total_dt,
            __ATOMIC_RELEASE);
    }
    uint32_t did_pre = 0u;
    if (wid < total_dt && cb != NULL && u != 0u && htp_is_chained_bits2(ld->expert_bits2)) {
        const uint32_t ai0 = wid / n_chunks, blk0 = (wid % n_chunks) * blk_per;
        const uint32_t e0 = g_inf.pf_moe_active[ai0];
        const uint64_t wd0 = ld->expert_base_off +
            (uint64_t) e0 * ld->expert_stride_bytes + ld->expert_down_rel;
        htp_prelaunch_pf_blk_batch(wid, cb, base + wd0, h / 64u, blk0 * 2u,
            inter, ld->expert_bits2, bp);
        did_pre = 1u;
    }
    htp_inf_worker_barrier(nw);
    if (wid < total_dt) {
        htp_pf_moe_down_run_dt(wid, cb, sv_d, wid, n_chunks, (did_pre != 0u) ? 2u : u, bp);
    }
    for (;;) {
        const uint32_t dt = __atomic_fetch_add(&g_inf.pf_moe_next_down, 1u, __ATOMIC_ACQ_REL);
        if (dt >= total_dt) { break; }
        htp_pf_moe_down_run_dt(wid, cb, sv_d, dt, n_chunks, u, bp);
    }
}

static void htp_pf_worker_moe_small_b(const htp_inf_worker_t *w, uint32_t u, uint32_t bp) {
    HTP_ASSERT(w != NULL && g_inf.cur_layer != NULL && g_inf.pf_moe_n_hot == 0u);
    HTP_ASSERT(g_inf.pf_b >= 1u && g_inf.pf_b <= HTP_MTP_MAX_VERIFY);
    HTP_ASSERT(g_inf.cfg.top_k <= HTP_MAX_WORKERS);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, b = g_inf.pf_b;
    const uint32_t h = g_inf.cfg.hidden_size, inter = g_inf.cfg.moe_inter;
    const uint32_t top_k = g_inf.cfg.top_k, nv = h / 32u;
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const uint32_t ch = ((g_inf.cur_req.flags & HTP_INFER_FLAG_CHAIN8) != 0u) ? 1u : 0u;
    htp_vec_u *cb = (ch != 0u && g_inf.chain_buf != NULL)
        ? (g_inf.chain_buf + (uint64_t) wid * INF_CHAIN_WORKER_VECS) : NULL;
    uint64_t wb = 0ULL, su_u = 0ULL, sv_u = 0ULL, su_d = 0ULL, sv_d = 0ULL, tot = 0ULL;
    htp_exl3_tensor_suboffsets(inter, h, ld->expert_bits2, ld->expert_scale_dtype,
        &wb, &su_u, &sv_u, &tot);
    htp_exl3_tensor_suboffsets(h, inter, ld->expert_bits2, ld->expert_scale_dtype,
        &wb, &su_d, &sv_d, &tot);
    htp_pf_moe_small_b_gu(w, cb, su_u, sv_u, u, bp);
    htp_inf_worker_barrier(nw);
    htp_pf_moe_small_b_down(w, cb, su_d, sv_d, u, bp);
    htp_inf_worker_barrier(nw);
    const uint64_t tr0 = (wid == 0u && g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    float *sh_out = (float *) (g_inf.pf_ws + g_inf.pf_lay.shared_out_off);
    const float *moe_all = (const float *) (g_inf.pf_ws + g_inf.pf_lay.moe_part_off);
    uint32_t ib = 0u, ie = 0u;
    htp_partition_sn_range(b * nv, nw, wid, &ib, &ie);
    for (uint32_t idx = ib; idx < ie; ++idx) {
        const uint32_t m = idx / nv, v = idx % nv;
        HVX_UVector *dv = (HVX_UVector *) (sh_out + (uint64_t) m * h + v * 32u);
        HVX_Vector acc = *dv;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const HVX_UVector *sv = (const HVX_UVector *) (
                moe_all + ((uint64_t) m * top_k + k) * h + v * 32u);
            acc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(acc, *sv));
        }
        *dv = acc;
    }
    if (wid == 0u) { htp_inf_prof_mark(HTP_PROF_MOE_BAR_REDUCE, tr0, b); }
}

static void htp_pf_worker_moe_experts(const htp_inf_worker_t *w, uint32_t u, uint32_t bp) {
    HTP_ASSERT(w != NULL && g_inf.cur_layer != NULL && g_inf.pf_vtcm != NULL);
    HTP_ASSERT(g_inf.pf_ws != NULL && g_inf.pf_b >= 1u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, b = g_inf.pf_b;
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const uint32_t h = g_inf.cfg.hidden_size, inter = g_inf.cfg.moe_inter;
    if (b <= HTP_MTP_MAX_VERIFY && g_inf.pf_moe_n_hot == 0u && g_inf.pf_shared_vtcm != NULL &&
        inter == 512u && h == 2048u && g_inf.cfg.top_k <= HTP_MAX_WORKERS) {
        htp_pf_worker_moe_small_b(w, u, bp);
        return;
    }
    const uint32_t e_sub = g_inf.pf_lay.e_sub;
    const uint32_t ch = ((g_inf.cur_req.flags & HTP_INFER_FLAG_CHAIN8) != 0u) ? 1u : 0u;
    htp_vec_u *cb = (ch != 0u && g_inf.chain_buf != NULL)
        ? (g_inf.chain_buf + (uint64_t) wid * INF_CHAIN_WORKER_VECS) : NULL;
    float *moe_all = (float *) (g_inf.pf_ws + g_inf.pf_lay.moe_part_off);
    float *moe_w = moe_all + (uint64_t) wid * b * h;
    memset(g_pf_moe_touched[wid], 0, sizeof(g_pf_moe_touched[wid]));
    const uint32_t *etm_all = (const uint32_t *) (g_inf.pf_ws + g_inf.pf_lay.exp_tok_m_off);
    uint64_t wb = 0ULL, su_u = 0ULL, sv_u = 0ULL, su_d = 0ULL, sv_d = 0ULL, tot = 0ULL;
    htp_exl3_tensor_suboffsets(inter, h, ld->expert_bits2, ld->expert_scale_dtype,
        &wb, &su_u, &sv_u, &tot);
    htp_exl3_tensor_suboffsets(h, inter, ld->expert_bits2, ld->expert_scale_dtype,
        &wb, &su_d, &sv_d, &tot);
    for (uint32_t ai = g_inf.pf_moe_n_hot + wid; ai < g_inf.pf_moe_n_active; ai += nw) {
        const uint32_t e = g_inf.pf_moe_active[ai];
        const uint32_t cnt = g_inf.pf_moe_exp_cnt[e], off = g_inf.pf_moe_exp_off[e];
        for (uint32_t sub = 0u; sub < cnt; sub += e_sub) {
            const uint32_t cur_b = (cnt - sub < e_sub) ? (cnt - sub) : e_sub;
            htp_pf_moe_mark_touched(wid, etm_all + off + sub, cur_b, moe_w, h);
            htp_pf_moe_run_sub(wid, cb, e, off + sub, cur_b, su_u, sv_u, su_d, sv_d, u, bp);
        }
    }
    htp_inf_worker_barrier(nw);
    const uint64_t tr0 = (wid == 0u && g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    float *sh_out = (float *) (g_inf.pf_ws + g_inf.pf_lay.shared_out_off);
    uint32_t mb = 0u, me = 0u;
    htp_partition_sn_range(b, nw, wid, &mb, &me);
    for (uint32_t m = mb; m < me; ++m) {
        const float *hits[HTP_MAX_WORKERS];
        uint32_t n_hit = 0u;
        const uint32_t m_wi = m >> 6u;
        const uint64_t m_bit = 1ULL << (m & 63u);
        for (uint32_t wi = 0u; wi < nw; ++wi) {
            if ((g_pf_moe_touched[wi][m_wi] & m_bit) != 0ULL) {
                hits[n_hit++] = moe_all + ((uint64_t) wi * b + m) * h;
            }
        }
        if (n_hit > 0u) {
            htp_pf_moe_reduce_row_hvx(sh_out + (uint64_t) m * h, hits, n_hit, h / 32u);
        }
    }
    if (wid == 0u) { htp_inf_prof_mark(HTP_PROF_MOE_BAR_REDUCE, tr0, b); }
}

static void htp_pf_shared_prep_tokens(
    uint32_t wid,
    const htp_exl3_desc_t *d,
    const float *x_mat,
    uint32_t cols_k,
    uint32_t mb,
    uint32_t me,
    uint32_t b,
    htp_vec_u *xi8,
    htp_vec_u *xsc,
    htp_vec_u *xb
) {
    HTP_ASSERT(d != NULL && x_mat != NULL && xi8 != NULL && wid < HTP_MAX_WORKERS);
    HTP_ASSERT(mb <= me && me <= b && cols_k >= 128u && (cols_k % 128u) == 0u);
    const uint8_t *suh = g_inf.cur_exp_base + d->suh_off;
    float *xr_vtcm = (float *) g_inf.stage[wid].buf[0];
    htp_vec_u *tmp = g_inf.ws->workers[wid].tmp_buf;
    for (uint32_t m = mb; m < me; ++m) {
        const float *xp = x_mat + (uint64_t) m * cols_k;
        if (d->bits2 == HTP_BITS2_Q4LH) {
            htp_pf_prep_x_q4lh_hvx(xp, suh, cols_k, d->scale_dtype, b, m, xr_vtcm, xi8);
        } else {
            htp_pf_prep_x_i8_kblk_hvx(xp, suh, cols_k, d->scale_dtype, b, m, xr_vtcm, tmp,
                xi8, xsc, xb);
        }
    }
}

static void htp_pf_shared_run_proj(
    uint32_t wid,
    htp_vec_u *cb,
    const htp_exl3_desc_t *d,
    const htp_vec_u *xi8,
    const htp_vec_u *xsc,
    const htp_vec_u *xb,
    float *y_out,
    uint32_t blk_b,
    uint32_t blk_e,
    uint32_t u_mode,
    uint32_t bp
) {
    HTP_ASSERT(d != NULL && xi8 != NULL && y_out != NULL && blk_b < blk_e);
    HTP_ASSERT(wid < HTP_MAX_WORKERS && g_inf.cur_exp_base != NULL);
    const uint8_t *base = g_inf.cur_exp_base;
    const htp_pf_exl3_params_t p = {
        base + d->weights_off, base + d->svh_off, xi8, xsc, xb, y_out, NULL, NULL, NULL,
        d->rows_n, d->cols_k, d->bits2, d->scale_dtype, g_inf.pf_b, g_inf.pf_b,
        d->rows_n, blk_b, blk_e, u_mode, bp
    };
    htp_run_pf_exl3_blocks_i8_hvx(g_inf.ws, cb, &g_inf.pf_vtcm[wid],
        &g_inf.stage[wid], wid, &p);
}

static void htp_pf_worker_shared_expert(const htp_inf_worker_t *w, uint32_t u, uint32_t bp) {
    HTP_ASSERT(w != NULL && g_inf.cur_layer != NULL && g_inf.pf_shared_vtcm != NULL);
    HTP_ASSERT(g_inf.pf_b >= 1u && g_inf.pf_b <= HTP_MTP_MAX_VERIFY);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, b = g_inf.pf_b;
    const uint32_t h = g_inf.cfg.hidden_size, inter = g_inf.cfg.shared_inter;
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const htp_exl3_desc_t *gd = &ld->shared_gate, *ud = &ld->shared_up, *dd = &ld->shared_down;
    const uint32_t ch = ((g_inf.cur_req.flags & HTP_INFER_FLAG_CHAIN8) != 0u) ? 1u : 0u;
    htp_vec_u *cb = (ch != 0u && g_inf.chain_buf != NULL)
        ? (g_inf.chain_buf + (uint64_t) wid * INF_CHAIN_WORKER_VECS) : NULL;
    const uint32_t can_pre = (cb != NULL && u != 0u && htp_is_chained_bits2(gd->bits2)) ? 1u : 0u;
    htp_vec_u *xi8_g = (htp_vec_u *) g_inf.pf_shared_vtcm;
    htp_vec_u *xsc_g = xi8_g + 448u, *xb_g = xsc_g + 16u;
    htp_vec_u *xi8_u = (htp_vec_u *) (g_inf.pf_shared_vtcm + 64u * 1024u);
    htp_vec_u *xsc_u = xi8_u + 448u, *xb_u = xsc_u + 16u;
    float *sg = (float *) (g_inf.pf_shared_vtcm + 192u * 1024u);
    float *su = (float *) (g_inf.pf_shared_vtcm + 224u * 1024u);
    const float *xn = (const float *) (g_inf.pf_ws + g_inf.pf_lay.x_norm_off);
    uint32_t b8_b = 0u, b8_e = 0u, pb = 0u, pe = 0u, mb = 0u, me = 0u, db_b = 0u, db_e = 0u;
    htp_partition_sn_range(8u, nw, wid, &b8_b, &b8_e);
    if (can_pre != 0u && b8_b < b8_e) {
        const htp_exl3_desc_t *fd = (b8_b < 4u) ? gd : ud;
        const uint32_t f_blk = (b8_b < 4u) ? b8_b : (b8_b - 4u);
        htp_prelaunch_gemv_cold_batch(wid, cb, g_inf.cur_exp_base + fd->weights_off,
            inter / 64u, f_blk * 2u, h, fd->bits2, bp);
    }
    htp_partition_sn_range(2u * b, nw, wid, &pb, &pe);
    if (pb < pe && pb < b) {
        htp_pf_shared_prep_tokens(wid, gd, xn, h, pb, (pe < b) ? pe : b, b, xi8_g, xsc_g, xb_g);
    }
    if (pb < pe && pe > b) {
        const uint32_t ub = (pb > b) ? (pb - b) : 0u;
        htp_pf_shared_prep_tokens(wid, ud, xn, h, ub, pe - b, b, xi8_u, xsc_u, xb_u);
    }
    htp_inf_worker_barrier(nw);
    if (b8_b < 4u && b8_b < b8_e) {
        htp_pf_shared_run_proj(wid, cb, gd, xi8_g, xsc_g, xb_g, sg, b8_b,
            (b8_e < 4u) ? b8_e : 4u, (can_pre != 0u) ? 2u : u, bp);
    }
    if (b8_b < b8_e && b8_e > 4u) {
        const uint32_t ub = (b8_b > 4u) ? (b8_b - 4u) : 0u;
        const uint32_t uu = (b8_b >= 4u && can_pre != 0u) ? 2u : u;
        htp_pf_shared_run_proj(wid, cb, ud, xi8_u, xsc_u, xb_u, su, ub, b8_e - 4u, uu, bp);
    }
    htp_inf_worker_barrier(nw);
    htp_partition_sn_range(h / 128u, nw, wid, &db_b, &db_e);
    if (can_pre != 0u && db_b < db_e) {
        htp_prelaunch_pf_blk_batch(wid, cb, g_inf.cur_exp_base + dd->weights_off,
            h / 64u, db_b * 2u, inter, dd->bits2, bp);
    }
    htp_partition_sn_range(b, nw, wid, &mb, &me);
    if (mb < me) {
        htp_op_silu_mul_hvx(sg + (uint64_t) mb * inter, su + (uint64_t) mb * inter,
            0u, ((me - mb) * inter) / 32u);
        htp_pf_shared_prep_tokens(wid, dd, sg, inter, mb, me, b, xi8_g, xsc_g, xb_g);
    }
    htp_inf_worker_barrier(nw);
    if (db_b < db_e) {
        htp_pf_shared_run_proj(wid, cb, dd, xi8_g, xsc_g, xb_g,
            (float *) (g_inf.pf_ws + g_inf.pf_lay.shared_out_off), db_b, db_e,
            (can_pre != 0u) ? 2u : u, bp);
    }
}

static void htp_pf_worker_ext(const htp_inf_worker_t *w, uint32_t u, uint32_t bp) {
    HTP_ASSERT(w != NULL && w->worker_id < HTP_MAX_WORKERS && g_inf.pf_ws != NULL);
    HTP_ASSERT(w->job_kind >= INF_JOB_PF_BASE);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, b = g_inf.pf_b;
    const uint32_t jk = w->job_kind;
    if (jk == INF_JOB_PF_GDN_HEADS) {
        const struct htp_layer_desc *ld = g_inf.cur_layer;
        const uint8_t *base = g_inf.slabs[ld->slab_idx].mapped_va;
        const uint32_t vh_tot = g_inf.cfg.gdn_v_heads, hd = g_inf.cfg.gdn_head_dim;
        uint32_t hb = 0u, he = 0u;
        htp_partition_sn_range(vh_tot, nw, wid, &hb, &he);
        const htp_gdn_b_args_t args = {
            (const float *) (g_inf.pf_ws + g_inf.pf_lay.proj_buf_off),
            (const float *) (g_inf.pf_ws + g_inf.pf_lay.gdn_ab_off),
            (const float *) (base + ld->gdn_out_norm_off),
            (const float *) (base + ld->gdn_alog_off),
            (const float *) (base + ld->gdn_dt_bias_off),
            htp_inf_gdn_s_live_ptr(ld->type_idx),
            (float *) (g_inf.pf_ws + g_inf.pf_lay.attn_out_off),
            g_inf.pf_in_stride, 2u * vh_tot, vh_tot * hd, b,
            g_inf.cfg.gdn_k_heads, vh_tot, hd,
            htp_f32_from_bits(g_inf.cfg.rms_eps_bits), hb, he, u, bp,
            ((g_inf.cfg.flags & HTP_MODEL_FLAG_GDN_SIGMOID) != 0u) ? 1u : 0u
        };
        htp_op_gdn_vh_range_b_hvx(wid, &g_inf.stage[wid], &args);
        return;
    }
    if (jk == INF_JOB_PF_QSA_PREP) { htp_pf_worker_qsa_prep(w); return; }
    if (jk == INF_JOB_PF_IDX_PREP) { htp_pf_worker_idx_prep(w); return; }
    if (jk == INF_JOB_PF_QSA_HEADS) { htp_pf_worker_qsa_heads(w); return; }
    if (jk == INF_JOB_PF_SILU_MUL) {
        uint32_t mb = 0u, me = 0u;
        htp_partition_sn_range(b, nw, wid, &mb, &me);
        const uint32_t inter = g_inf.cfg.shared_inter;
        float *sg = (float *) (g_inf.pf_ws + g_inf.pf_lay.shared_gate_off);
        const float *su = (const float *) (g_inf.pf_ws + g_inf.pf_lay.shared_up_off);
        if (mb < me) {
            htp_op_silu_mul_hvx(sg + (uint64_t) mb * inter, su + (uint64_t) mb * inter,
                0u, ((me - mb) * inter) / 32u);
        }
        return;
    }
    if (jk == INF_JOB_PF_SHARED_GATE_SCALE) { htp_pf_worker_shared_gate_scale(w, u, bp); return; }
    if (jk == INF_JOB_PF_ROUTER_TOPK) { htp_pf_worker_router_topk(w); return; }
    if (jk == INF_JOB_PF_MOE_EXPERTS) { htp_pf_worker_moe_experts(w, u, bp); return; }
    if (jk == INF_JOB_PF_SHARED_EXPERT) { htp_pf_worker_shared_expert(w, u, bp); return; }
    if (jk == INF_JOB_PF_CACHE_CLEAN) { htp_pf_worker_cache_clean(w); return; }
    if (jk >= INF_JOB_PF_LM_HEAD_GREEDY && jk <= INF_JOB_MTP_GDN_VERIFY) {
        htp_mtp_exec_worker_job(w, u, bp);
        return;
    }
    if (jk >= INF_JOB_PF_HMX_Q4S && jk <= INF_JOB_PF_HMX_QSA) {
        htp_pf_hmx_exec_worker_job(w, u, bp);
    }
}

void htp_pf_exec_worker_job(const htp_inf_worker_t *w, uint32_t u, uint32_t bp) {
    HTP_ASSERT(w != NULL && w->worker_id < HTP_MAX_WORKERS && g_inf.pf_ws != NULL);
    HTP_ASSERT(w->job_kind >= INF_JOB_PF_BASE);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, b = g_inf.pf_b, jk = w->job_kind;
    if (jk == INF_JOB_PF_INIT) { htp_pf_worker_init(w); return; }
    if (jk == INF_JOB_PF_EXL3_GEMM) { htp_pf_worker_exl3_gemm(w, u, bp); return; }
    if (jk == INF_JOB_PF_HC_MIX_I8) {
        if (g_inf.pf_m_cnt <= 15u) { htp_pf_worker_hc_mix_i8_small_b(w, u, bp); }
        else { htp_pf_worker_hc_mix_i8(w, u, bp); }
        return;
    }
    if (jk == INF_JOB_PF_HC_MIX_F16) { htp_pf_worker_hc_mix_f16(w, u, bp); return; }
    if (jk == INF_JOB_PF_HC_APPLY) {
        const uint32_t h = g_inf.cfg.hidden_size, hcm = g_inf.cfg.hc_mult;
        float *xs = (float *) (g_inf.pf_ws + g_inf.pf_lay.x_streams_off);
        const float *post = (const float *) (g_inf.pf_ws + g_inf.pf_lay.hc_post_off);
        uint32_t mb = 0u, me = 0u;
        htp_partition_sn_range(b, nw, wid, &mb, &me);
        for (uint32_t m = mb; m < me; ++m) {
            htp_op_hc_apply_hvx(xs + (uint64_t) m * hcm * h,
                g_inf.pf_hc_pending_y + (uint64_t) m * h, post + m * 8u, hcm, h, 0u, h / 32u);
        }
        return;
    }
    if (jk == INF_JOB_PF_F16_GEMM) {
        uint16_t *xf16 = (uint16_t *) g_inf.pf_shared_vtcm;
        const uint32_t m0 = g_inf.pf_m0, mc = g_inf.pf_m_cnt, cols = g_inf.cur_op_cols;
        HTP_ASSERT(g_inf.pf_shared_vtcm != NULL && (uint64_t) mc * cols * 2u <= 2176ULL * 1024ULL);
        uint32_t mb = 0u, me = 0u, rb = 0u, re = 0u;
        htp_partition_sn_range(mc, nw, wid, &mb, &me);
        for (uint32_t m = mb; m < me; ++m) {
            htp_op_f32_to_f16_hvx(g_inf.pf_x_in + (uint64_t) (m0 + m) * g_inf.pf_in_stride,
                xf16 + (uint64_t) m * cols, 0u, cols / 64u);
        }
        htp_inf_worker_barrier(nw);
        htp_partition_sn_range(g_inf.cur_rows_chunk, nw, wid, &rb, &re);
        if (rb < re) {
            htp_op_f16_gemm_rows_b_hvx(wid, &g_inf.stage[wid], (const uint16_t *) g_inf.cur_vec_a,
                xf16, cols, mc, rb, re,
                g_inf.pf_y_out + (uint64_t) m0 * g_inf.pf_out_stride, g_inf.pf_out_stride, u, bp);
        }
        return;
    }
    if (jk == INF_JOB_PF_PLE_GATE) { htp_pf_worker_ple_gate(w); return; }
    if (jk == INF_JOB_PF_PLE_CONV4) { htp_pf_worker_ple_conv4(w); return; }
    if (jk == INF_JOB_PF_GDN_CONV) {
        uint32_t vb = 0u, ve = 0u;
        htp_partition_sn_range(g_inf.cur_conv_dim / 32u, nw, wid, &vb, &ve);
        htp_op_gdn_conv4_b_hvx(wid, &g_inf.stage[wid],
            (float *) (g_inf.pf_ws + g_inf.pf_lay.proj_buf_off), g_inf.pf_out_stride,
            g_inf.cur_conv_hist, g_inf.cur_conv_w, g_inf.cur_conv_dim, b, vb, ve, u, bp);
        return;
    }
    htp_pf_worker_ext(w, u, bp);
}

static void htp_pf_run_f16_gemm(
    const float *w_ptr,
    const float *x_in,
    uint32_t cols,
    uint32_t in_stride,
    float *y_out,
    uint32_t out_stride,
    uint32_t rows
) {
    HTP_ASSERT(w_ptr != NULL && x_in != NULL && y_out != NULL && g_inf.pf_b >= 1u);
    HTP_ASSERT(cols >= 64u && (cols % 64u) == 0u && rows >= 1u);
    g_inf.cur_vec_a = w_ptr;
    g_inf.pf_x_in = x_in;
    g_inf.pf_y_out = y_out;
    g_inf.pf_in_stride = in_stride;
    g_inf.pf_out_stride = out_stride;
    g_inf.cur_op_cols = cols;
    g_inf.cur_rows_chunk = rows;
    const uint32_t use_hmx = (g_inf.hmx_locked != 0u && g_inf.num_workers >= 2u &&
        g_inf.pf_shared_vtcm != NULL && g_inf.pf_vtcm != NULL &&
        rows >= 32u && cols <= 4096u) ? 1u : 0u;
    const uint32_t max_m = (use_hmx != 0u && cols <= 2048u) ? 256u : HTP_PREFILL_VTCM_M;
    for (uint32_t m0 = 0u; m0 < g_inf.pf_b;) {
        const uint32_t rem = g_inf.pf_b - m0;
        const uint32_t hmx_now = (use_hmx != 0u && rem >= HTP_PF_HMX_MIN_B) ? 1u : 0u;
        const uint32_t cap = (hmx_now != 0u) ? max_m : HTP_PREFILL_VTCM_M;
        const uint32_t mc = (rem < cap) ? rem : cap;
        g_inf.pf_m0 = m0;
        g_inf.pf_m_cnt = mc;
        htp_inf_dispatch((hmx_now != 0u) ? INF_JOB_PF_HMX_F16 : INF_JOB_PF_F16_GEMM,
            g_inf.num_workers, 0u);
        m0 += mc;
    }
}

AEEResult htp_pf_exl3_gemm(
    const htp_exl3_desc_t *d,
    const float *x_in,
    uint32_t in_stride,
    float *y_out,
    uint32_t out_stride
) {
    HTP_ASSERT(d != NULL && x_in != NULL && y_out != NULL);
    HTP_ASSERT((d->rows_n % 128u) == 0u && (d->cols_k % 128u) == 0u);
    const uint8_t *base = htp_inf_slab_ptr(d->slab_idx);
    if (base == NULL) { return AEE_ENOSUCHMAP; }
    const uint64_t g0 = HAP_perf_get_pcycles();
    if (g_inf.last_bits2 != d->bits2) {
        if (d->bits2 != HTP_BITS2_Q4LH) {
            htp_build_bit_windows_nk(d->bits2, g_inf.ws->windows_nk);
        }
        g_inf.last_bits2 = d->bits2;
    }
    g_inf.cur_desc = *d;
    g_inf.cur_tiles = base + d->weights_off;
    g_inf.cur_suh = base + d->suh_off;
    g_inf.cur_svh = base + d->svh_off;
    g_inf.pf_x_in = x_in;
    g_inf.pf_y_out = y_out;
    g_inf.pf_in_stride = in_stride;
    g_inf.pf_out_stride = out_stride;
    const uint32_t hmx_cap = htp_pf_hmx_q4s_chunk_m(d);
    for (uint32_t m0 = 0u; m0 < g_inf.pf_b;) {
        const uint32_t rem = g_inf.pf_b - m0;
        const uint32_t hmx_now = (hmx_cap != 0u && rem >= HTP_PF_HMX_MIN_B) ? 1u : 0u;
        const uint32_t cap = (hmx_now != 0u) ? hmx_cap : HTP_PREFILL_VTCM_M;
        const uint32_t mc = (rem < cap) ? rem : cap;
        g_inf.pf_m0 = m0;
        g_inf.pf_m_cnt = mc;
        htp_inf_dispatch((hmx_now != 0u) ? INF_JOB_PF_HMX_Q4S : INF_JOB_PF_EXL3_GEMM,
            g_inf.num_workers, 0u);
        m0 += mc;
    }
    g_inf.gemv_cycles += HAP_perf_get_pcycles() - g0;
    return AEE_SUCCESS;
}

uint32_t htp_pf_bp_clean(const void *ptr, uint32_t bytes, qurt_mem_cache_op_t op) {
    HTP_ASSERT(ptr != NULL && bytes > 0u);
    HTP_ASSERT(op <= QURT_MEM_CACHE_FLUSH_INVALIDATE);
    if ((g_inf.cur_req.flags & (HTP_INFER_FLAG_UDMA | HTP_INFER_FLAG_BYPASS)) !=
        (HTP_INFER_FLAG_UDMA | HTP_INFER_FLAG_BYPASS)) {
        return 0u;
    }
    if (bytes >= 256u * 1024u && g_pf_clean_all_rc >= 0) {
        if (htp_inf_cache_clean_all() == 0) {
            g_pf_clean_all_rc = 0;
            return 1u;
        }
        g_pf_clean_all_rc = -1;
    }
    if (bytes >= 256u * 1024u && g_inf.num_workers >= 2u) {
        g_pf_cc_ptr = ptr;
        g_pf_cc_bytes = bytes;
        g_pf_cc_op = op;
        htp_inf_dispatch(INF_JOB_PF_CACHE_CLEAN, g_inf.num_workers, 0u);
        return 0u;
    }
    htp_inf_cache_clean(ptr, bytes, op);
    return 0u;
}

AEEResult htp_pf_run_hc_mix(
    uint32_t slab_idx,
    const htp_hc_desc_t *hc,
    uint32_t use_combine,
    float *out_mixed
) {
    HTP_ASSERT(hc != NULL && out_mixed != NULL && g_inf.cfg.hc_mult >= 2u);
    const uint64_t tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    const uint8_t *base = htp_inf_slab_ptr(slab_idx);
    if (base == NULL) { return AEE_ENOSUCHMAP; }
    const uint32_t hcm = g_inf.cfg.hc_mult, h = g_inf.cfg.hidden_size, lr = g_inf.cfg.hc_lowrank;
    const uint32_t hc_dim = hcm * h;
    const uint32_t hc_i8 = ((g_inf.cfg.flags & HTP_MODEL_FLAG_HC_INT8) != 0u &&
        h == 2048u && hcm == 4u && lr == 256u) ? 1u : 0u;
    const uint32_t hc_mul = (hc_i8 != 0u) ? 1u : 2u;
    const uint32_t fi = (use_combine != 0u &&
        hc->inject_off == hc->down_off + (uint64_t) lr * hc_dim * hc_mul) ? 1u : 0u;
    g_inf.cur_hc_desc = hc;
    g_inf.cur_hc_base = base;
    g_inf.cur_hc_fused_inj = fi;
    g_inf.cur_fused_out = use_combine;
    g_inf.cur_rms_eps = htp_f32_from_bits(g_inf.cfg.rms_eps_bits);
    g_inf.pf_y_out = out_mixed;
    const uint32_t job = (hc_i8 != 0u) ? INF_JOB_PF_HC_MIX_I8 : INF_JOB_PF_HC_MIX_F16;
    const uint32_t can_hmx = (g_inf.hmx_locked != 0u && g_inf.num_workers >= 2u &&
        g_inf.pf_shared_vtcm != NULL && g_inf.pf_vtcm != NULL &&
        hc_i8 != 0u && use_combine != 0u) ? 1u : 0u;
    if (can_hmx != 0u && g_inf.pf_b >= HTP_PF_HMX_MIN_B) {
        HTP_ASSERT(g_inf.pf_b <= HTP_PREFILL_MAX_B);
        if (g_inf.pf_hc_pending_y != NULL) {
            const uint32_t all_c = htp_pf_bp_clean(g_inf.pf_hc_pending_y, g_inf.pf_b * h * 4u,
                QURT_MEM_CACHE_FLUSH_INVALIDATE);
            if (all_c == 0u) {
                (void) htp_pf_bp_clean(out_mixed, g_inf.pf_b * h * 4u,
                    QURT_MEM_CACHE_FLUSH_INVALIDATE);
            }
        } else {
            (void) htp_pf_bp_clean(out_mixed, g_inf.pf_b * h * 4u,
                QURT_MEM_CACHE_FLUSH_INVALIDATE);
        }
        g_inf.pf_m0 = 0u;
        g_inf.pf_m_cnt = g_inf.pf_b;
        htp_inf_dispatch(INF_JOB_PF_HMX_HC_I8, g_inf.num_workers, 0u);
    } else {
        for (uint32_t m0 = 0u; m0 < g_inf.pf_b; m0 += HTP_PREFILL_VTCM_M) {
            const uint32_t rem = g_inf.pf_b - m0;
            const uint32_t mc = (rem < HTP_PREFILL_VTCM_M) ? rem : HTP_PREFILL_VTCM_M;
            g_inf.pf_m0 = m0;
            g_inf.pf_m_cnt = mc;
            htp_inf_dispatch(job, g_inf.num_workers, 0u);
        }
    }
    g_inf.pf_hc_pending_y = NULL;
    htp_inf_prof_mark(HTP_PROF_HC_MIX, tp, 1u);
    return AEE_SUCCESS;
}

AEEResult htp_pf_run_ple_layer(void) {
    const struct htp_ple_desc *ple = &g_inf.cfg.ple;
    const uint32_t h = g_inf.cfg.hidden_size, hcm = g_inf.cfg.hc_mult, hc_dim = hcm * h;
    const uint8_t *base = htp_inf_slab_ptr(ple->slab_idx);
    if (base == NULL) { return AEE_ENOSUCHMAP; }
    HTP_ASSERT(ple->enabled != 0u && ple->conv_kernel == 4u && g_inf.pf_ws != NULL);
    const float *ple_emb = (const float *) (g_inf.pf_ws + g_inf.pf_lay.ple_emb_off);
    htp_pf_run_f16_gemm((const float *) (base + ple->key_proj_off), ple_emb, h, h,
        (float *) (g_inf.pf_ws + g_inf.pf_lay.proj_buf_off), hc_dim, hc_dim);
    htp_pf_run_f16_gemm((const float *) (base + ple->value_proj_off), ple_emb, h, h,
        (float *) (g_inf.pf_ws + g_inf.pf_lay.ple_val_off), h, h);
    g_inf.cur_vec_a = (const float *) base;
    g_inf.cur_rms_eps = htp_f32_from_bits(g_inf.cfg.rms_eps_bits);
    g_inf.cur_scale_alpha = htp_rsqrtf_pure((float) h);
    htp_inf_dispatch(INF_JOB_PF_PLE_GATE, g_inf.num_workers, 0u);
    if (g_inf.mtp_verify_mode != 0u && g_inf.mtp_lay.mtp_ple_conv_snap_off != 0ULL) {
        const uint32_t st_len = 3u * ple->conv_dilation;
        memcpy(g_inf.state_buf + g_inf.mtp_lay.mtp_ple_conv_snap_off,
            g_inf.state_buf + g_inf.layout.ple_conv_off, (uint64_t) st_len * hc_dim * 4ULL);
    }
    g_inf.cur_vec_a = (const float *) (base + ple->conv_w_off);
    htp_inf_dispatch(INF_JOB_PF_PLE_CONV4, g_inf.num_workers, 0u);
    return AEE_SUCCESS;
}

AEEResult htp_pf_run_gdn_layer(const htp_layer_desc_t *ld, uint32_t is_last) {
    HTP_ASSERT(ld != NULL && g_inf.pf_ws != NULL);
    const uint32_t h = g_inf.cfg.hidden_size, vh = g_inf.cfg.gdn_v_heads;
    const uint32_t kh = g_inf.cfg.gdn_k_heads, hd = g_inf.cfg.gdn_head_dim;
    const uint32_t conv_dim = 2u * kh * hd + vh * hd, kern = g_inf.cfg.gdn_conv_kernel;
    const uint32_t taps = (kern > 1u) ? (kern - 1u) : 1u;
    const uint32_t proj_s = ld->proj0.rows_n + ld->proj1.rows_n;
    float *x_norm = (float *) (g_inf.pf_ws + g_inf.pf_lay.x_norm_off);
    float *proj = (float *) (g_inf.pf_ws + g_inf.pf_lay.proj_buf_off);
    AEEResult rc = htp_pf_run_hc_mix(ld->slab_idx, &ld->attn_hc, 1u, x_norm);
    if (rc != AEE_SUCCESS) { return rc; }
    uint64_t tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    rc = htp_pf_exl3_gemm(&ld->proj0, x_norm, h, proj, proj_s);
    htp_inf_prof_mark(HTP_PROF_GDN_PROJ0, tp, 1u);
    if (rc != AEE_SUCCESS) { return rc; }
    if (ld->proj1.rows_n > 0u) {
        rc = htp_pf_exl3_gemm(&ld->proj1, x_norm, h, proj + ld->proj0.rows_n, proj_s);
        if (rc != AEE_SUCCESS) { return rc; }
    }
    const uint8_t *base = htp_inf_slab_ptr(ld->slab_idx);
    if (base == NULL) { return AEE_ENOSUCHMAP; }
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_pf_run_f16_gemm((const float *) (base + ld->gdn_ab_off), x_norm, h, h,
        (float *) (g_inf.pf_ws + g_inf.pf_lay.gdn_ab_off), 2u * vh, 2u * vh);
    htp_inf_prof_mark(HTP_PROF_GDN_AB_F32, tp, 1u);
    g_inf.cur_conv_dim = conv_dim;
    g_inf.cur_conv_kern = kern;
    g_inf.cur_conv_w = (const float *) (base + ld->gdn_conv_w_off);
    g_inf.cur_conv_hist = (float *) (g_inf.state_buf + g_inf.layout.gdn_conv_off) +
        (uint64_t) ld->type_idx * taps * conv_dim;
    g_inf.pf_out_stride = proj_s;
    if (g_inf.mtp_verify_mode != 0u) {
        htp_mtp_snapshot_gdn_conv(ld->type_idx, proj, proj_s, g_inf.pf_b, conv_dim, taps,
            g_inf.cur_conv_hist);
    }
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    if (proj_s * 4u < 65536u) {
        (void) htp_pf_bp_clean(proj, g_inf.pf_b * proj_s * 4u, QURT_MEM_CACHE_FLUSH_INVALIDATE);
    }
    htp_inf_dispatch(INF_JOB_PF_GDN_CONV, g_inf.num_workers, 0u);
    htp_inf_prof_mark(HTP_PROF_GDN_CONV, tp, 1u);
    g_inf.cur_layer = ld;
    g_inf.pf_in_stride = proj_s;
    const uint32_t gdn_hmx = (g_inf.mtp_verify_mode == 0u && g_inf.hmx_locked != 0u &&
        g_inf.num_workers >= 2u && g_inf.pf_shared_vtcm != NULL && g_inf.pf_vtcm != NULL &&
        hd == 128u && g_inf.pf_b >= 8u) ? 1u : 0u;
    if (gdn_hmx != 0u && proj_s * 4u < 65536u) {
        (void) htp_pf_bp_clean(g_inf.pf_ws + g_inf.pf_lay.attn_out_off, g_inf.pf_b * vh * hd * 4u,
            QURT_MEM_CACHE_FLUSH_INVALIDATE);
    }
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_dispatch((g_inf.mtp_verify_mode != 0u) ? INF_JOB_MTP_GDN_VERIFY
        : ((gdn_hmx != 0u) ? INF_JOB_PF_HMX_GDN : INF_JOB_PF_GDN_HEADS), g_inf.num_workers, 0u);
    htp_inf_prof_mark(HTP_PROF_GDN_HEADS, tp, 1u);
    if (is_last != 0u) { return AEE_SUCCESS; }
    float *attn_out = (float *) (g_inf.pf_ws + g_inf.pf_lay.attn_out_off);
    float *mlp_tmp = (float *) (g_inf.pf_ws + g_inf.pf_lay.mlp_tmp_off);
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    rc = htp_pf_exl3_gemm(&ld->out_proj, attn_out, vh * hd, mlp_tmp, h);
    htp_inf_prof_mark(HTP_PROF_GDN_OUT_PROJ, tp, 1u);
    if (rc == AEE_SUCCESS) { g_inf.pf_hc_pending_y = mlp_tmp; }
    return rc;
}

static AEEResult htp_pf_qsa_heads_and_out(const htp_layer_desc_t *ld) {
    HTP_ASSERT(ld != NULL && g_inf.pf_ws != NULL);
    const uint32_t h = g_inf.cfg.hidden_size, hd = g_inf.cfg.qsa_head_dim;
    const uint32_t qh = g_inf.cfg.qsa_heads, kvh = g_inf.cfg.qsa_kv_heads;
    const uint32_t ratio = qh / kvh, cr = g_inf.cfg.idx_compress;
    uint32_t gsz = (ratio >= 4u) ? 4u : ratio;
    if (g_inf.pf_b >= 2u && g_inf.pf_b <= 3u && qh >= g_inf.num_workers &&
        ratio >= 2u && (ratio & 1u) == 0u) {
        gsz = 2u;
    }
    const uint32_t has_idx = (ld->idx_proj.rows_n > 0u && cr > 0u &&
        g_inf.cfg.idx_budget >= cr) ? 1u : 0u;
    const uint32_t qsa_hmx = (g_inf.hmx_locked != 0u && g_inf.num_workers >= 2u &&
        g_inf.pf_shared_vtcm != NULL && g_inf.pf_vtcm != NULL && hd == 256u &&
        (ratio == 4u || ratio == 8u) && g_inf.pf_b >= 8u &&
        (has_idx == 0u || g_inf.pf_pos0 + g_inf.pf_b - 1u < g_inf.cfg.idx_budget)) ? 1u : 0u;
    g_inf.pf_qsa_g_sz = gsz;
    g_inf.pf_qsa_n_groups = qh / gsz;
    uint64_t tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_dispatch((qsa_hmx != 0u) ? INF_JOB_PF_HMX_QSA : INF_JOB_PF_QSA_HEADS,
        g_inf.num_workers, 0u);
    htp_inf_prof_mark(HTP_PROF_QSA_HEADS, tp, 1u);
    float *attn_out = (float *) (g_inf.pf_ws + g_inf.pf_lay.attn_out_off);
    float *mlp_tmp = (float *) (g_inf.pf_ws + g_inf.pf_lay.mlp_tmp_off);
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    const AEEResult rc = htp_pf_exl3_gemm(&ld->out_proj, attn_out, qh * hd, mlp_tmp, h);
    htp_inf_prof_mark(HTP_PROF_QSA_OUT_PROJ, tp, 1u);
    if (rc == AEE_SUCCESS) { g_inf.pf_hc_pending_y = mlp_tmp; }
    HTP_ASSERT(gsz >= 1u);
    return rc;
}

AEEResult htp_pf_run_qsa_layer(const htp_layer_desc_t *ld, uint32_t is_last) {
    HTP_ASSERT(ld != NULL && g_inf.pf_ws != NULL);
    const uint32_t h = g_inf.cfg.hidden_size, hd = g_inf.cfg.qsa_head_dim;
    const uint32_t kv_dim = g_inf.cfg.qsa_kv_heads * hd;
    float *x_norm = (float *) (g_inf.pf_ws + g_inf.pf_lay.x_norm_off);
    float *proj = (float *) (g_inf.pf_ws + g_inf.pf_lay.proj_buf_off);
    float *kvp = (float *) (g_inf.pf_ws + g_inf.pf_lay.kv_proj_off);
    AEEResult rc = htp_pf_run_hc_mix(ld->slab_idx, &ld->attn_hc, 1u, x_norm);
    if (rc != AEE_SUCCESS) { return rc; }
    uint64_t tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    if (is_last == 0u) {
        rc = htp_pf_exl3_gemm(&ld->proj0, x_norm, h, proj, ld->proj0.rows_n);
        if (rc != AEE_SUCCESS) { return rc; }
    }
    htp_inf_prof_mark(HTP_PROF_QSA_PROJ0, tp, 1u);
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    rc = htp_pf_exl3_gemm(&ld->proj1, x_norm, h, kvp, 2u * kv_dim);
    if (rc == AEE_SUCCESS && ld->proj2.rows_n > 0u) {
        rc = htp_pf_exl3_gemm(&ld->proj2, x_norm, h, kvp + kv_dim, 2u * kv_dim);
    }
    htp_inf_prof_mark(HTP_PROF_QSA_PROJ1, tp, 1u);
    if (rc != AEE_SUCCESS) { return rc; }
    float *qk = (float *) (g_inf.pf_ws + g_inf.pf_lay.idx_qk_off);
    if (ld->idx_proj.rows_n > 0u && g_inf.cfg.idx_compress > 0u) {
        rc = htp_pf_exl3_gemm(&ld->idx_proj, x_norm, h, qk, ld->idx_proj.rows_n);
        if (rc != AEE_SUCCESS) { return rc; }
    }
    const uint8_t *base = htp_inf_slab_ptr(ld->slab_idx);
    if (base == NULL) { return AEE_ENOSUCHMAP; }
    g_inf.cur_qsa_qn = (const float *) (base + ld->qsa_qnorm_off);
    g_inf.cur_qsa_kn = (const float *) (base + ld->qsa_knorm_off);
    g_inf.cur_qsa_kcal = (ld->qsa_k_cal_off != 0ULL)
        ? (const float *) (base + ld->qsa_k_cal_off) : NULL;
    g_inf.cur_rms_eps = htp_f32_from_bits(g_inf.cfg.rms_eps_bits);
    g_inf.cur_layer = ld;
    g_inf.cur_fused_out = is_last;
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_dispatch(INF_JOB_PF_QSA_PREP, g_inf.num_workers, 0u);
    htp_inf_prof_mark(HTP_PROF_QSA_PREP, tp, 1u);
    if (ld->idx_proj.rows_n > 0u && g_inf.cfg.idx_compress > 0u) {
        if (g_inf.mtp_verify_mode != 0u && g_inf.mtp_lay.mtp_idx_raw_snap_off != 0ULL) {
            htp_mtp_snapshot_qsa_idx(ld->type_idx, qk, ld->idx_proj.rows_n, g_inf.pf_b);
        }
        g_inf.cur_qsa_qn = (const float *) (base + ld->idx_qnorm_off);
        g_inf.cur_qsa_kn = (const float *) (base + ld->idx_knorm_off);
        tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
        htp_inf_dispatch(INF_JOB_PF_IDX_PREP, g_inf.num_workers, 0u);
        htp_inf_prof_mark(HTP_PROF_QSA_INDEXER, tp, 1u);
    }
    return (is_last != 0u) ? AEE_SUCCESS : htp_pf_qsa_heads_and_out(ld);
}

static void htp_pf_moe_group_tokens(void) {
    const uint32_t b = g_inf.pf_b, top_k = g_inf.cfg.top_k, ne = g_inf.cfg.num_experts;
    HTP_ASSERT(b >= 1u && ne <= HTP_INFER_MAX_EXPERTS && top_k <= HTP_INFER_MAX_TOPK);
    const uint32_t *tidx = (const uint32_t *) (g_inf.pf_ws + g_inf.pf_lay.topk_idx_off);
    const float *tw = (const float *) (g_inf.pf_ws + g_inf.pf_lay.topk_w_off);
    uint32_t *etm = (uint32_t *) (g_inf.pf_ws + g_inf.pf_lay.exp_tok_m_off);
    float *etw = (float *) (g_inf.pf_ws + g_inf.pf_lay.exp_tok_w_off);
    memset(g_inf.pf_moe_exp_cnt, 0, ne * sizeof(uint32_t));
    for (uint32_t m = 0u; m < b; ++m) {
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t e = tidx[(uint64_t) m * HTP_INFER_MAX_TOPK + k];
            HTP_ASSERT(e < ne);
            g_inf.pf_moe_exp_cnt[e] += 1u;
        }
    }
    uint32_t off = 0u, na = 0u, cur_pos[HTP_INFER_MAX_EXPERTS];
    for (uint32_t e = 0u; e < ne; ++e) {
        g_inf.pf_moe_exp_off[e] = off;
        cur_pos[e] = off;
        if (g_inf.pf_moe_exp_cnt[e] > 0u) {
            g_inf.pf_moe_active[na++] = e;
            off += g_inf.pf_moe_exp_cnt[e];
        }
    }
    for (uint32_t i = 1u; i < na; ++i) {
        const uint32_t key = g_inf.pf_moe_active[i];
        const uint32_t kc = g_inf.pf_moe_exp_cnt[key];
        uint32_t j = i;
        while (j > 0u && g_inf.pf_moe_exp_cnt[g_inf.pf_moe_active[j - 1u]] < kc) {
            g_inf.pf_moe_active[j] = g_inf.pf_moe_active[j - 1u];
            j -= 1u;
        }
        g_inf.pf_moe_active[j] = key;
    }
    for (uint32_t m = 0u; m < b; ++m) {
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t e = tidx[(uint64_t) m * HTP_INFER_MAX_TOPK + k];
            const uint32_t p = cur_pos[e]++;
            etm[p] = m;
            etw[p] = tw[(uint64_t) m * HTP_INFER_MAX_TOPK + k];
            if (b <= HTP_MTP_MAX_VERIFY) { g_inf.pf_moe_et_slot[p] = m * top_k + k; }
        }
    }
    g_inf.pf_moe_n_active = na;
    __atomic_store_n(&g_inf.pf_moe_next_exp, 0u, __ATOMIC_RELEASE);
}

static void htp_pf_moe_dispatch_experts(const htp_layer_desc_t *ld) {
    HTP_ASSERT(ld != NULL && g_inf.pf_ws != NULL);
    HTP_ASSERT(g_inf.cur_exp_base != NULL);
    if (g_inf.last_bits2 != ld->expert_bits2) {
        if (ld->expert_bits2 != HTP_BITS2_Q4LH) {
            htp_build_bit_windows_nk(ld->expert_bits2, g_inf.ws->windows_nk);
        }
        g_inf.last_bits2 = ld->expert_bits2;
    }
    g_inf.cur_layer = ld;
    g_inf.pf_moe_hot_done = 0u;
    g_inf.pf_moe_n_hot = 0u;
    if (g_inf.hmx_locked != 0u && g_inf.num_workers >= 2u &&
        g_inf.pf_shared_vtcm != NULL && g_inf.pf_vtcm != NULL &&
        g_inf.pf_b >= HTP_PF_HMX_MIN_B && ld->expert_bits2 == HTP_BITS2_Q4LH &&
        g_inf.cfg.hidden_size == 2048u && g_inf.cfg.moe_inter == 512u) {
        uint32_t nh = 0u, est_mg = 0u, est_ch = 0u;
        while (nh < g_inf.pf_moe_n_active &&
            g_inf.pf_moe_exp_cnt[g_inf.pf_moe_active[nh]] >= 4u) {
            const uint32_t cnt = g_inf.pf_moe_exp_cnt[g_inf.pf_moe_active[nh]];
            const uint32_t ch = (cnt <= 128u) ? 1u : ((cnt <= 192u) ? 2u : ((cnt + 127u) / 128u));
            const uint32_t add_mg = (cnt + 31u) / 32u + ch;
            if (est_ch + ch > 384u || est_mg + add_mg > 384u) { break; }
            est_ch += ch;
            est_mg += add_mg;
            nh += 1u;
        }
        g_inf.pf_moe_n_hot = nh;
    }
    g_htp_prof_moe_ctx = 1u;
    const uint64_t eg0 = HAP_perf_get_pcycles();
    if (g_inf.pf_moe_n_hot > 0u) {
        const uint64_t th0 = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
        htp_inf_dispatch(INF_JOB_PF_HMX_MOE, g_inf.num_workers, 0u);
        htp_inf_prof_mark(HTP_PROF_MOE_GATE_PROJ, th0, g_inf.pf_moe_n_hot);
        g_inf.pf_moe_hot_done = 1u;
    }
    if (g_inf.pf_moe_n_hot < g_inf.pf_moe_n_active) {
        const uint64_t tc0 = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
        __atomic_store_n(&g_inf.pf_moe_next_exp, g_inf.pf_moe_n_hot, __ATOMIC_RELEASE);
        htp_inf_dispatch(INF_JOB_PF_MOE_EXPERTS, g_inf.num_workers, 0u);
        htp_inf_prof_mark(HTP_PROF_MOE_UP_PROJ, tc0, g_inf.pf_moe_n_active - g_inf.pf_moe_n_hot);
    }
    htp_inf_prof_mark(HTP_PROF_MOE_DISPATCH, eg0, 1u);
    g_htp_prof_moe_ctx = 0u;
    g_inf.gemv_cycles += HAP_perf_get_pcycles() - eg0;
}

static AEEResult htp_pf_run_shared_expert_std(
    const htp_layer_desc_t *ld,
    uint32_t h,
    uint32_t inter,
    const float *x_norm,
    float *sg,
    float *su,
    float *sout
) {
    HTP_ASSERT(ld != NULL && x_norm != NULL && sg != NULL && su != NULL && sout != NULL);
    HTP_ASSERT(h > 0u && inter > 0u);
    uint64_t tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    AEEResult rc = htp_pf_exl3_gemm(&ld->shared_gate, x_norm, h, sg, inter);
    htp_inf_prof_mark(HTP_PROF_SHARED_GATE, tp, 1u);
    if (rc != AEE_SUCCESS) { return rc; }
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    rc = htp_pf_exl3_gemm(&ld->shared_up, x_norm, h, su, inter);
    htp_inf_prof_mark(HTP_PROF_SHARED_UP, tp, 1u);
    if (rc != AEE_SUCCESS) { return rc; }
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_dispatch(INF_JOB_PF_SILU_MUL, g_inf.num_workers, 0u);
    htp_inf_prof_mark(HTP_PROF_SHARED_SILU, tp, 1u);
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    rc = htp_pf_exl3_gemm(&ld->shared_down, sg, inter, sout, h);
    htp_inf_prof_mark(HTP_PROF_SHARED_DOWN, tp, 1u);
    return rc;
}

static AEEResult htp_pf_run_shared_expert(
    const htp_layer_desc_t *ld,
    uint32_t h,
    uint32_t inter,
    const float *x_norm,
    float *sg,
    float *su,
    float *sout
) {
    HTP_ASSERT(ld != NULL && x_norm != NULL && sg != NULL && su != NULL && sout != NULL);
    HTP_ASSERT(h > 0u && inter > 0u);
    const uint32_t same_sh = (ld->shared_gate.slab_idx == ld->shared_up.slab_idx &&
        ld->shared_gate.slab_idx == ld->shared_down.slab_idx &&
        ld->shared_gate.bits2 == ld->shared_up.bits2 &&
        ld->shared_gate.bits2 == ld->shared_down.bits2) ? 1u : 0u;
    if (g_inf.pf_b <= HTP_MTP_MAX_VERIFY && g_inf.pf_shared_vtcm != NULL &&
        inter == 512u && h == 2048u && same_sh != 0u) {
        const uint8_t *sh_base = htp_inf_slab_ptr(ld->shared_gate.slab_idx);
        if (sh_base == NULL) { return AEE_ENOSUCHMAP; }
        if (g_inf.last_bits2 != ld->shared_gate.bits2) {
            if (ld->shared_gate.bits2 != HTP_BITS2_Q4LH) {
                htp_build_bit_windows_nk(ld->shared_gate.bits2, g_inf.ws->windows_nk);
            }
            g_inf.last_bits2 = ld->shared_gate.bits2;
        }
        g_inf.cur_layer = ld;
        g_inf.cur_exp_base = sh_base;
        const uint64_t tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
        htp_inf_dispatch(INF_JOB_PF_SHARED_EXPERT, g_inf.num_workers, 0u);
        htp_inf_prof_mark(HTP_PROF_SHARED_GATE, tp, 1u);
        return AEE_SUCCESS;
    }
    return htp_pf_run_shared_expert_std(ld, h, inter, x_norm, sg, su, sout);
}

AEEResult htp_pf_run_moe_layer(const htp_layer_desc_t *ld) {
    HTP_ASSERT(ld != NULL && g_inf.pf_ws != NULL);
    const uint32_t h = g_inf.cfg.hidden_size, inter = g_inf.cfg.shared_inter;
    float *x_norm = (float *) (g_inf.pf_ws + g_inf.pf_lay.x_norm_off);
    float *sg = (float *) (g_inf.pf_ws + g_inf.pf_lay.shared_gate_off);
    float *su = (float *) (g_inf.pf_ws + g_inf.pf_lay.shared_up_off);
    float *sout = (float *) (g_inf.pf_ws + g_inf.pf_lay.shared_out_off);
    AEEResult rc = htp_pf_run_hc_mix(ld->slab_idx, &ld->mlp_hc, 1u, x_norm);
    if (rc != AEE_SUCCESS) { return rc; }
    rc = htp_pf_run_shared_expert(ld, h, inter, x_norm, sg, su, sout);
    if (rc != AEE_SUCCESS) { return rc; }
    uint64_t tp = 0ULL;
    const uint8_t *base = htp_inf_slab_ptr(ld->slab_idx);
    if (base == NULL) { return AEE_ENOSUCHMAP; }
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_pf_run_f16_gemm((const float *) (base + ld->router_w_off), x_norm, h, h,
        (float *) (g_inf.pf_ws + g_inf.pf_lay.router_logits_off),
        HTP_INFER_MAX_EXPERTS, g_inf.cfg.num_experts);
    htp_inf_prof_mark(HTP_PROF_ROUTER_F32, tp, 1u);
    uint32_t all_c = 0u;
    if (ld->shared_gate_w_off != 0ULL) {
        tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
        if (h <= 2048u) {
            all_c = htp_pf_bp_clean(sout, g_inf.pf_b * h * 4u, QURT_MEM_CACHE_FLUSH_INVALIDATE);
            if (all_c == 0u) {
                (void) htp_pf_bp_clean(x_norm, g_inf.pf_b * h * 4u, QURT_MEM_CACHE_FLUSH);
            }
        }
        g_inf.cur_vec_a = (const float *) (base + ld->shared_gate_w_off);
        htp_inf_dispatch(INF_JOB_PF_SHARED_GATE_SCALE, g_inf.num_workers, 0u);
        htp_inf_prof_mark(HTP_PROF_SHARED_GATE_W, tp, 1u);
    }
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_dispatch(INF_JOB_PF_ROUTER_TOPK, g_inf.num_workers, 0u);
    htp_pf_moe_group_tokens();
    htp_inf_prof_mark(HTP_PROF_ROUTER_TOPK, tp, 1u);
    g_inf.cur_exp_base = htp_inf_slab_ptr(ld->expert_slab_idx);
    if (g_inf.cur_exp_base == NULL) { return AEE_ENOSUCHMAP; }
    if (g_inf.pf_b >= HTP_PF_HMX_MIN_B && all_c == 0u) {
        const uint64_t mp_b = (uint64_t) 8u * g_inf.pf_b * h * 4ULL;
        const uint64_t dn_b = (uint64_t) g_inf.pf_moe_n_active * 32768ULL;
        (void) htp_pf_bp_clean(g_inf.pf_ws + g_inf.pf_lay.moe_part_off,
            (uint32_t) ((dn_b > mp_b) ? dn_b : mp_b), QURT_MEM_CACHE_FLUSH_INVALIDATE);
    }
    if (ld->shared_gate_w_off == 0ULL && g_inf.pf_b < 16u) {
        (void) htp_pf_bp_clean(x_norm, g_inf.pf_b * h * 4u, QURT_MEM_CACHE_FLUSH);
    }
    htp_pf_moe_dispatch_experts(ld);
    g_inf.pf_hc_pending_y = sout;
    return AEE_SUCCESS;
}

static AEEResult htp_pf_exec_body(htp_infer_resp_t *resp) {
    HTP_ASSERT(resp != NULL && g_inf.pf_ws != NULL && g_inf.pf_b >= 1u);
    HTP_ASSERT(g_inf.pf_pos0 + g_inf.pf_b <= g_inf.cfg.max_seq_len);
    g_inf.pf_hc_pending_y = NULL;
    g_inf.cur_spoil = 0u;
    g_inf.gemv_cycles = 0ULL;
    const uint32_t do_mtp_kv = ((g_inf.cfg.flags & HTP_MODEL_FLAG_MTP) != 0u &&
        (g_inf.cur_req.flags & HTP_INFER_FLAG_MTP_KV) != 0u &&
        (g_inf.cur_req.reserved[1] & HTP_MTP_FLAG_NO_PF_KV) == 0u) ? 1u : 0u;
    uint64_t attn_c = 0ULL, moe_c = 0ULL;
    const uint64_t q0 = HAP_perf_get_qtimer_count(), c0 = HAP_perf_get_pcycles();
    htp_inf_dispatch(INF_JOB_PF_INIT, g_inf.num_workers, 0u);
    if (g_inf.pf_b >= HTP_PF_HMX_MIN_B) {
        (void) htp_pf_bp_clean(g_inf.pf_ws + g_inf.pf_lay.x_streams_off,
            g_inf.pf_b * g_inf.cfg.hc_mult * g_inf.cfg.hidden_size * 4u,
            QURT_MEM_CACHE_FLUSH_INVALIDATE);
    }
    for (uint32_t li = 0u; li < g_inf.cfg.num_layers; ++li) {
        if (g_inf.cfg.ple.enabled != 0u && li == g_inf.cfg.ple.layer_idx) {
            if (g_inf.pf_hc_pending_y != NULL) {
                htp_inf_dispatch(INF_JOB_PF_HC_APPLY, g_inf.num_workers, 0u);
                g_inf.pf_hc_pending_y = NULL;
            }
            const uint64_t tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
            const AEEResult prc = htp_pf_run_ple_layer();
            htp_inf_prof_mark(HTP_PROF_PLE_TOTAL, tp, 1u);
            if (prc != AEE_SUCCESS) { return prc; }
            if (g_inf.pf_b >= HTP_PF_HMX_MIN_B) {
                (void) htp_pf_bp_clean(g_inf.pf_ws + g_inf.pf_lay.x_streams_off,
                    g_inf.pf_b * g_inf.cfg.hc_mult * g_inf.cfg.hidden_size * 4u,
                    QURT_MEM_CACHE_FLUSH_INVALIDATE);
            }
        }
        const struct htp_layer_desc *ld = &g_inf.layers[li];
        const uint32_t is_last = (li + 1u == g_inf.cfg.num_layers && do_mtp_kv == 0u) ? 1u : 0u;
        const uint64_t t0 = HAP_perf_get_pcycles();
        AEEResult rc = (ld->layer_type == HTP_LAYER_GDN)
            ? htp_pf_run_gdn_layer(ld, is_last) : htp_pf_run_qsa_layer(ld, is_last);
        const uint64_t t1 = HAP_perf_get_pcycles();
        attn_c += t1 - t0;
        if (rc != AEE_SUCCESS) { return rc; }
        if (is_last == 0u) {
            rc = htp_pf_run_moe_layer(ld);
            moe_c += HAP_perf_get_pcycles() - t1;
            if (rc != AEE_SUCCESS) { return rc; }
        }
    }
    if (do_mtp_kv != 0u) {
        if (g_inf.pf_hc_pending_y != NULL) {
            htp_inf_dispatch(INF_JOB_PF_HC_APPLY, g_inf.num_workers, 0u);
            g_inf.pf_hc_pending_y = NULL;
        }
        const AEEResult mrc = htp_mtp_pf_populate_kv(
            g_inf.pf_b, g_inf.pf_pos0, g_inf.cur_req.reserved[1]);
        if (mrc != AEE_SUCCESS) { return mrc; }
    }
    resp->total_cycles = HAP_perf_get_pcycles() - c0;
    resp->qtimer_ticks = HAP_perf_get_qtimer_count() - q0;
    resp->attn_cycles = attn_c;
    resp->moe_cycles = moe_c;
    return AEE_SUCCESS;
}

AEEResult htp_inf_exec_prefill(htp_infer_resp_t *resp) {
    HTP_ASSERT(resp != NULL && g_inf.num_workers >= 1u && g_inf.active != 0u);
    if (g_inf.pf_vtcm == NULL || g_inf.pf_shared_vtcm == NULL ||
        (g_inf.cfg.flags & HTP_MODEL_FLAG_REAL_QWEN4) == 0u ||
        g_inf.layout.pf_ws_off == 0ULL) {
        return AEE_EBADPARM;
    }
    g_inf.rope_cached_pos = 0xFFFFFFFFu;
    const uint32_t b = g_inf.cur_req.reserved[0], pos0 = g_inf.cur_req.pos;
    if (b == 0u || b > g_inf.layout.pf_max_b || pos0 + b > g_inf.cfg.max_seq_len) {
        return AEE_EBADPARM;
    }
    htp_compute_pf_ddr_layout(&g_inf.cfg, &g_inf.pf_lay);
    g_inf.pf_ws = g_inf.state_buf + g_inf.layout.pf_ws_off;
    g_inf.pf_b = b;
    g_inf.pf_pos0 = pos0;
    const uint32_t pe = ((g_inf.cur_req.flags & HTP_INFER_FLAG_PROFILE) != 0u) ? 1u : 0u;
    g_inf.prof_en = pe;
    if (pe != 0u) {
        memset(&g_inf.prof, 0, sizeof(g_inf.prof));
        g_htp_prof_w0 = &g_inf.prof;
        g_htp_prof_moe_ctx = 0u;
    } else {
        g_htp_prof_w0 = NULL;
    }
    const uint64_t ts0 = HAP_perf_get_pcycles();
    const uint32_t emb_bytes = b * g_inf.cfg.hidden_size * 4u;
    htp_inf_cache_clean(g_inf.pf_ws + g_inf.pf_lay.in_emb_off, emb_bytes,
        QURT_MEM_CACHE_INVALIDATE);
    htp_inf_cache_clean(g_inf.pf_ws + g_inf.pf_lay.ple_emb_off, emb_bytes,
        QURT_MEM_CACHE_INVALIDATE);
    __atomic_store_n(&g_inf.job_gen, 0u, __ATOMIC_RELAXED);
    __atomic_store_n(&g_inf.step_spin, 1u, __ATOMIC_RELEASE);
    g_inf.cur_embed_src = NULL;
    htp_inf_dispatch(INF_JOB_HVX_LOCK, g_inf.num_workers, 0u);
    if (b >= 8u) { htp_inf_dispatch(INF_JOB_HMX_LOCK, 1u, 0u); }
    const AEEResult rc = htp_pf_exec_body(resp);
    if (b >= 8u) { htp_inf_dispatch(INF_JOB_HMX_UNLOCK, 1u, 0u); }
    htp_inf_dispatch(INF_JOB_HVX_UNLOCK, g_inf.num_workers, 0u);
    __atomic_store_n(&g_inf.step_spin, 0u, __ATOMIC_RELEASE);
    htp_inf_prof_mark(HTP_PROF_STEP_TOTAL, ts0, 1u);
    g_htp_prof_w0 = NULL;
    g_htp_prof_moe_ctx = 0u;
    if (pe != 0u) {
        void *pdst = g_inf.state_buf + g_inf.layout.logits_off;
        memcpy(pdst, &g_inf.prof, sizeof(g_inf.prof));
        htp_inf_cache_clean(pdst, (uint32_t) sizeof(g_inf.prof), QURT_MEM_CACHE_FLUSH_INVALIDATE);
        __asm__ volatile("syncht" ::: "memory");
    }
    return rc;
}
