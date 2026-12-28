// Native Qwen4 Multi-Token Prediction (MTP), batched verify, and exact lossless rollback on HTP0.

#include "htp_infer_internal.h"

static void htp_mtp_worker_pre_norm(const htp_inf_worker_t *w) {
    HTP_ASSERT(w != NULL && g_inf.cur_mtp_emb_src != NULL && g_inf.cur_mtp_r_src != NULL);
    HTP_ASSERT(g_inf.pf_ws != NULL && g_inf.cur_mtp_b >= 1u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, b = g_inf.cur_mtp_b;
    const uint32_t h = g_inf.cfg.hidden_size, hcm = g_inf.cfg.hc_mult, hc_dim = hcm * h;
    const float eps = htp_f32_from_bits(g_inf.cfg.rms_eps_bits);
    const uint32_t ng = ((g_inf.cur_mtp_flags & HTP_MTP_FLAG_NORM_GLOBAL) != 0u) ? 1u : 0u;
    float *xn = (float *) (g_inf.pf_ws + g_inf.pf_lay.x_norm_off);
    float *hcn = (float *) (g_inf.pf_ws + g_inf.pf_lay.hc_normed_off);
    htp_vec_u *tmp = &g_inf.ws->workers[wid].tmp_buf[0];
    uint32_t mb = 0u, me = 0u;
    htp_partition_sn_range(b, nw, wid, &mb, &me);
    for (uint32_t m = mb; m < me; ++m) {
        htp_op_rmsnorm_1w_hvx(g_inf.cur_mtp_emb_src + (uint64_t) m * h,
            g_inf.cur_mtp_norm_emb, h, eps, xn + (uint64_t) m * h, tmp);
        if (ng != 0u) {
            htp_op_rmsnorm_1w_hvx(g_inf.cur_mtp_r_src + (uint64_t) m * hc_dim,
                g_inf.cur_mtp_norm_hid, hc_dim, eps, hcn + (uint64_t) m * hc_dim, tmp);
        } else {
            for (uint32_t s = 0u; s < hcm; ++s) {
                htp_op_rmsnorm_1w_hvx(g_inf.cur_mtp_r_src + (uint64_t) m * hc_dim + s * h,
                    g_inf.cur_mtp_norm_hid + s * h, h, eps,
                    hcn + (uint64_t) m * hc_dim + s * h, tmp);
            }
        }
    }
}

static void htp_mtp_worker_add_emb(const htp_inf_worker_t *w) {
    HTP_ASSERT(w != NULL && g_inf.pf_ws != NULL && g_inf.cur_mtp_b >= 1u);
    HTP_ASSERT((g_inf.cfg.hidden_size % 32u) == 0u);
    const uint32_t h = g_inf.cfg.hidden_size, hcm = g_inf.cfg.hc_mult, hc_dim = hcm * h;
    float *xs = (float *) (g_inf.pf_ws + g_inf.pf_lay.x_streams_off);
    const float *ep = (const float *) (g_inf.pf_ws + g_inf.pf_lay.mlp_tmp_off);
    uint32_t ib = 0u, ie = 0u;
    htp_partition_sn_range(g_inf.cur_mtp_b * hcm, g_inf.cur_nw, w->worker_id, &ib, &ie);
    for (uint32_t idx = ib; idx < ie; ++idx) {
        const uint32_t m = idx / hcm, s = idx % hcm;
        htp_op_vec_add_hvx(xs + (uint64_t) m * hc_dim + s * h, ep + (uint64_t) m * h, 0u, h / 32u);
    }
}

static void htp_mtp_worker_gdn_verify(const htp_inf_worker_t *w, uint32_t u, uint32_t bp) {
    HTP_ASSERT(w != NULL && g_inf.cur_layer != NULL && g_inf.pf_ws != NULL);
    HTP_ASSERT(g_inf.pf_b >= 2u && g_inf.pf_b <= HTP_MTP_MAX_VERIFY);
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const uint8_t *base = g_inf.slabs[ld->slab_idx].mapped_va;
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, kh = g_inf.cfg.gdn_k_heads;
    const uint32_t vh = g_inf.cfg.gdn_v_heads, hd = g_inf.cfg.gdn_head_dim;
    const uint32_t rs = HTP_MTP_MAX_VERIFY - 1u;
    uint32_t hb = 0u, he = 0u;
    htp_partition_sn_range(vh, nw, wid, &hb, &he);
    const htp_gdn_b_args_t args = {
        (const float *) (g_inf.pf_ws + g_inf.pf_lay.proj_buf_off),
        (const float *) (g_inf.pf_ws + g_inf.pf_lay.gdn_ab_off),
        (const float *) (base + ld->gdn_out_norm_off), (const float *) (base + ld->gdn_alog_off),
        (const float *) (base + ld->gdn_dt_bias_off), htp_inf_gdn_s_live_ptr(ld->type_idx),
        (float *) (g_inf.pf_ws + g_inf.pf_lay.attn_out_off),
        g_inf.pf_in_stride, 2u * vh, vh * hd, g_inf.pf_b, kh, vh, hd,
        htp_f32_from_bits(g_inf.cfg.rms_eps_bits), hb, he, u, bp,
        ((g_inf.cfg.flags & HTP_MODEL_FLAG_GDN_SIGMOID) != 0u) ? 1u : 0u
    };
    float *rk = (float *) (g_inf.state_buf + g_inf.mtp_lay.mtp_gdn_replay_k_off) +
        (uint64_t) ld->type_idx * rs * kh * hd;
    float *rv = (float *) (g_inf.state_buf + g_inf.mtp_lay.mtp_gdn_replay_v_off) +
        (uint64_t) ld->type_idx * rs * vh * hd;
    float *rdb = (float *) (g_inf.state_buf + g_inf.mtp_lay.mtp_gdn_replay_db_off) +
        (uint64_t) ld->type_idx * rs * 2u * vh;
    htp_op_gdn_vh_range_verify_hvx(
        wid, &g_inf.stage[wid], &args, htp_inf_gdn_s_alt_ptr(ld->type_idx), rk, rv, rdb);
}

static void htp_mtp_worker_gdn_replay(const htp_inf_worker_t *w, uint32_t u, uint32_t bp) {
    HTP_ASSERT(w != NULL && g_inf.cur_mtp_rb_steps >= 1u);
    HTP_ASSERT(g_inf.cur_mtp_rb_steps < HTP_MTP_MAX_VERIFY && g_inf.cfg.gdn_layers > 0u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, kh = g_inf.cfg.gdn_k_heads;
    const uint32_t vh = g_inf.cfg.gdn_v_heads, hd = g_inf.cfg.gdn_head_dim;
    const uint32_t rs = HTP_MTP_MAX_VERIFY - 1u;
    uint32_t hb = 0u, he = 0u;
    htp_partition_sn_range(vh, nw, wid, &hb, &he);
    for (uint32_t gi = 0u; gi < g_inf.cfg.gdn_layers; ++gi) {
        const float *rk = (const float *) (g_inf.state_buf + g_inf.mtp_lay.mtp_gdn_replay_k_off) +
            (uint64_t) gi * rs * kh * hd;
        const float *rv = (const float *) (g_inf.state_buf + g_inf.mtp_lay.mtp_gdn_replay_v_off) +
            (uint64_t) gi * rs * vh * hd;
        const float *rdb = (const float *) (g_inf.state_buf + g_inf.mtp_lay.mtp_gdn_replay_db_off) +
            (uint64_t) gi * rs * 2u * vh;
        htp_op_gdn_replay_range_hvx(wid, &g_inf.stage[wid], htp_inf_gdn_s_live_ptr(gi),
            rk, rv, rdb, g_inf.cur_mtp_rb_steps, kh, vh, hd, hb, he, u, bp);
    }
}

_Static_assert(
    128u * 1024u + (uint32_t) HTP_MAX_WORKERS * 8192u * 4u + 2048u <= 2176u * 1024u,
    "Batched LM_HEAD VTCM buffers must fit within pf_shared_vtcm"
);

static void htp_mtp_lm_head_prep_x(
    uint32_t wid,
    uint32_t nw,
    uint32_t mc,
    htp_vec_u *xi8,
    htp_vec_u *xsc,
    htp_vec_u *xbias
) {
    const uint32_t cols_k = g_inf.cur_desc.cols_k;
    HTP_ASSERT(wid < HTP_MAX_WORKERS && mc >= 1u && mc <= HTP_MTP_MAX_VERIFY);
    HTP_ASSERT(cols_k == 2048u && xi8 != NULL);
    uint32_t mb = 0u, me = 0u;
    htp_partition_sn_range(mc, nw, wid, &mb, &me);
    for (uint32_t m = mb; m < me; ++m) {
        const float *xp = g_inf.pf_x_in + (uint64_t) m * g_inf.pf_in_stride;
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
}

static void htp_mtp_worker_lm_head_greedy(const htp_inf_worker_t *w, uint32_t u, uint32_t bp) {
    HTP_ASSERT(w != NULL && g_inf.pf_shared_vtcm != NULL && g_inf.pf_vtcm != NULL);
    HTP_ASSERT(g_inf.cur_tiles != NULL && g_inf.pf_b >= 1u && g_inf.pf_b <= HTP_MTP_MAX_VERIFY);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, mc = g_inf.pf_b;
    const uint32_t cols_k = g_inf.cur_desc.cols_k, sk_cnt = cols_k / 128u;
    const uint32_t kb_cnt = (sk_cnt + 7u) / 8u;
    const uint32_t ch = ((g_inf.cur_req.flags & HTP_INFER_FLAG_CHAIN8) != 0u) ? 1u : 0u;
    htp_vec_u *cb = (ch != 0u && g_inf.chain_buf != NULL)
        ? (g_inf.chain_buf + (uint64_t) wid * INF_CHAIN_WORKER_VECS) : NULL;
    htp_vec_u *xi8 = (htp_vec_u *) g_inf.pf_shared_vtcm;
    htp_vec_u *xsc = xi8 + (uint64_t) sk_cnt * mc * 4u, *xbias = xsc + (uint64_t) kb_cnt * mc;
    htp_mtp_lm_head_prep_x(wid, nw, mc, xi8, xsc, xbias);
    float *yc = (float *) (g_inf.pf_shared_vtcm + 128u * 1024u) + wid * 8192u;
    const uint64_t st_b = htp_exl3_supertile_bytes(g_inf.cur_desc.bits2);
    const uint64_t szb = htp_inf_scale_bytes(g_inf.cur_desc.scale_dtype);
    float best_v[HTP_MTP_MAX_VERIFY];
    uint32_t best_t[HTP_MTP_MAX_VERIFY];
    for (uint32_t m = 0u; m < mc; ++m) { best_v[m] = -1e38f; best_t[m] = 0xFFFFFFFFu; }
    uint32_t blk_b = 0u, blk_e = 0u;
    htp_partition_sn_range(g_inf.cur_desc.rows_n / 128u, nw, wid, &blk_b, &blk_e);
    for (uint32_t b0 = blk_b; b0 < blk_e && w->hvx_locked != 0u; b0 += 8u) {
        const uint32_t tb = (blk_e - b0 >= 8u) ? 8u : (blk_e - b0);
        const htp_pf_exl3_params_t p = {
            g_inf.cur_tiles + (uint64_t) (b0 * 2u) * sk_cnt * st_b,
            g_inf.cur_svh + (uint64_t) b0 * 128ULL * szb, xi8, xsc, xbias, yc, NULL, NULL, NULL,
            tb * 128u, cols_k, g_inf.cur_desc.bits2, g_inf.cur_desc.scale_dtype, mc, mc, tb * 128u,
            0u, tb, u, bp
        };
        htp_run_pf_exl3_blocks_i8_hvx(g_inf.ws, cb, &g_inf.pf_vtcm[wid],
            &g_inf.stage[wid], wid, &p);
        for (uint32_t m = 0u; m < mc; ++m) {
            float lv = -1e38f;
            uint32_t lt = 0u;
            htp_op_argmax_range_hvx(yc + (uint64_t) m * tb * 128u, 0u, (tb * 128u) / 32u,
                b0 * 128u, &g_inf.ws->workers[wid].tmp_buf[0], &lv, &lt);
            if (lv > best_v[m] || (lv == best_v[m] && lt < best_t[m])) {
                best_v[m] = lv; best_t[m] = lt;
            }
        }
    }
    float *rv = (float *) (g_inf.pf_shared_vtcm + 384u * 1024u) + wid * HTP_MTP_MAX_VERIFY;
    uint32_t *rt = (uint32_t *) (g_inf.pf_shared_vtcm + 385u * 1024u) + wid * HTP_MTP_MAX_VERIFY;
    for (uint32_t m = 0u; m < mc; ++m) { rv[m] = best_v[m]; rt[m] = best_t[m]; }
}

void htp_mtp_exec_worker_job(const htp_inf_worker_t *w, uint32_t u, uint32_t bp) {
    HTP_ASSERT(w != NULL && w->worker_id < HTP_MAX_WORKERS);
    HTP_ASSERT(w->job_kind >= INF_JOB_PF_LM_HEAD_GREEDY && w->job_kind <= INF_JOB_MTP_GDN_VERIFY);
    const uint32_t jk = w->job_kind;
    if (jk == INF_JOB_PF_LM_HEAD_GREEDY) { htp_mtp_worker_lm_head_greedy(w, u, bp); }
    else if (jk == INF_JOB_MTP_PF_PRE_NORM) { htp_mtp_worker_pre_norm(w); }
    else if (jk == INF_JOB_MTP_PF_ADD_EMB) { htp_mtp_worker_add_emb(w); }
    else if (jk == INF_JOB_MTP_GDN_REPLAY) { htp_mtp_worker_gdn_replay(w, u, bp); }
    else if (jk == INF_JOB_MTP_GDN_VERIFY) { htp_mtp_worker_gdn_verify(w, u, bp); }
}

void htp_mtp_snapshot_gdn_conv(
    uint32_t type_idx,
    const float *proj,
    uint32_t proj_s,
    uint32_t b,
    uint32_t conv_dim,
    uint32_t taps,
    const float *conv_hist
) {
    HTP_ASSERT(proj != NULL && conv_hist != NULL && b >= 2u && b <= HTP_MTP_MAX_VERIFY);
    HTP_ASSERT(type_idx < g_inf.cfg.gdn_layers && g_inf.mtp_lay.mtp_gdn_conv_ring_off != 0ULL);
    const uint32_t r_slots = taps + (HTP_MTP_MAX_VERIFY - 1u);
    float *ring = (float *) (g_inf.state_buf + g_inf.mtp_lay.mtp_gdn_conv_ring_off) +
        (uint64_t) type_idx * r_slots * conv_dim;
    htp_inf_cache_clean(conv_hist, taps * conv_dim * 4u, QURT_MEM_CACHE_INVALIDATE);
    memcpy(ring, conv_hist, (uint64_t) taps * conv_dim * 4ULL);
    for (uint32_t m = 0u; m + 1u < b; ++m) {
        memcpy(ring + (uint64_t) (taps + m) * conv_dim, proj + (uint64_t) m * proj_s,
            (uint64_t) conv_dim * 4ULL);
    }
}

void htp_mtp_snapshot_qsa_idx(
    uint32_t type_idx,
    const float *qk,
    uint32_t idx_stride,
    uint32_t b
) {
    HTP_ASSERT(qk != NULL && b >= 2u && b <= HTP_MTP_MAX_VERIFY);
    HTP_ASSERT(type_idx < g_inf.cfg.qsa_layers && g_inf.mtp_lay.mtp_idx_raw_snap_off != 0ULL);
    const uint32_t nh = g_inf.cfg.idx_heads, dk = g_inf.cfg.idx_head_dim;
    const uint32_t cr = g_inf.cfg.idx_compress;
    const float *raw_l = (const float *) (g_inf.state_buf + g_inf.layout.idx_raw_k_off) +
        (uint64_t) type_idx * cr * dk;
    float *snap_l = (float *) (g_inf.state_buf + g_inf.mtp_lay.mtp_idx_raw_snap_off) +
        (uint64_t) type_idx * cr * dk;
    memcpy(snap_l, raw_l, (uint64_t) cr * dk * 4ULL);
    float *new_l = (float *) (g_inf.state_buf + g_inf.mtp_lay.mtp_idx_raw_new_off) +
        (uint64_t) type_idx * HTP_MTP_MAX_VERIFY * dk;
    for (uint32_t m = 0u; m < b; ++m) {
        memcpy(new_l + (uint64_t) m * dk, qk + (uint64_t) m * idx_stride + nh * dk,
            (uint64_t) dk * 4ULL);
    }
}

static void htp_mtp_pf_compute_rope(uint32_t pos0, uint32_t b, uint32_t rope_off) {
    HTP_ASSERT(g_inf.pf_ws != NULL && b >= 1u);
    HTP_ASSERT(g_inf.cur_qsa_half <= 128u);
    float *rcos = (float *) (g_inf.pf_ws + g_inf.pf_lay.rope_cos_off);
    float *rsin = (float *) (g_inf.pf_ws + g_inf.pf_lay.rope_sin_off);
    for (uint32_t m = 0u; m < b; ++m) {
        const float rp = (float) (pos0 + m + rope_off);
        for (uint32_t i = 0u; i < g_inf.cur_qsa_half; ++i) {
            htp_sincosf_pure(rp * g_inf.rope_inv_freq[i], &rsin[m * 128u + i], &rcos[m * 128u + i]);
        }
    }
}

static AEEResult htp_mtp_pf_populate_kv_raw(
    const float *r_src,
    const float *emb_src,
    uint32_t b,
    uint32_t pos0,
    uint32_t mtp_flags
) {
    HTP_ASSERT(r_src != NULL && emb_src != NULL && g_inf.pf_ws != NULL);
    HTP_ASSERT(b >= 1u && b <= g_inf.pf_lay.max_b && pos0 + b <= g_inf.cfg.max_seq_len);
    const uint8_t *mbase = htp_inf_slab_ptr((uint32_t) g_inf.cfg.reserved[0]);
    if (mbase == NULL) { return AEE_ENOSUCHMAP; }
    struct htp_mtp_desc md;
    memcpy(&md, mbase + g_inf.cfg.reserved[1], sizeof(md));
    if (md.magic != HTP_MTP_MAGIC) { return AEE_EBADPARM; }
    const uint32_t h = g_inf.cfg.hidden_size, hcm = g_inf.cfg.hc_mult, hc_dim = hcm * h;
    float *xn = (float *) (g_inf.pf_ws + g_inf.pf_lay.x_norm_off);
    float *hcn = (float *) (g_inf.pf_ws + g_inf.pf_lay.hc_normed_off);
    float *xs = (float *) (g_inf.pf_ws + g_inf.pf_lay.x_streams_off);
    float *ep = (float *) (g_inf.pf_ws + g_inf.pf_lay.mlp_tmp_off);
    g_inf.pf_b = b;
    g_inf.pf_pos0 = pos0;
    g_inf.cur_mtp_b = b;
    g_inf.cur_mtp_emb_src = emb_src;
    g_inf.cur_mtp_r_src = r_src;
    g_inf.cur_mtp_norm_emb = (const float *) (mbase + md.pre_fc_norm_emb_off);
    g_inf.cur_mtp_norm_hid = (const float *) (mbase + md.pre_fc_norm_hid_off);
    g_inf.cur_mtp_flags = mtp_flags;
    htp_inf_dispatch(INF_JOB_MTP_PF_PRE_NORM, g_inf.num_workers, 0u);
    AEEResult rc = htp_pf_exl3_gemm(&md.fc_embedding, xn, h, ep, h);
    if (rc == AEE_SUCCESS && b * hcm <= g_inf.pf_lay.max_b && b * hcm <= HTP_PREFILL_MAX_B) {
        g_inf.pf_b = b * hcm;
        rc = htp_pf_exl3_gemm(&md.fc_hidden, hcn, h, xs, h);
        g_inf.pf_b = b;
    } else {
        for (uint32_t s = 0u; s < hcm && rc == AEE_SUCCESS; ++s) {
            rc = htp_pf_exl3_gemm(&md.fc_hidden, hcn + s * h, hc_dim, xs + s * h, hc_dim);
        }
    }
    if (rc != AEE_SUCCESS) { return rc; }
    htp_inf_dispatch(INF_JOB_MTP_PF_ADD_EMB, g_inf.num_workers, 0u);
    if (b >= 16u) {
        (void) htp_pf_bp_clean(xs, b * hc_dim * 4u, QURT_MEM_CACHE_FLUSH_INVALIDATE);
    }
    const uint32_t rope_off = ((mtp_flags & HTP_MTP_FLAG_ROPE_PLUS1) != 0u) ? 1u : 0u;
    htp_mtp_pf_compute_rope(pos0, b, rope_off);
    g_inf.cur_qsa_use_mtp = 1u;
    g_inf.cur_rope_pos_off = rope_off;
    g_inf.pf_hc_pending_y = NULL;
    rc = htp_pf_run_qsa_layer(&md.layer, 1u);
    g_inf.cur_qsa_use_mtp = 0u;
    g_inf.cur_rope_pos_off = 0u;
    g_inf.rope_cached_pos = 0xFFFFFFFFu;
    return rc;
}

AEEResult htp_mtp_pf_populate_kv(uint32_t b, uint32_t pos0, uint32_t mtp_flags) {
    HTP_ASSERT(g_inf.pf_ws != NULL && b >= 1u && b <= g_inf.pf_lay.max_b);
    HTP_ASSERT((g_inf.cfg.flags & HTP_MODEL_FLAG_MTP) != 0u);
    const uint32_t h = g_inf.cfg.hidden_size;
    float *in_emb = (float *) (g_inf.pf_ws + g_inf.pf_lay.in_emb_off);
    float *sh_emb = (float *) (g_inf.pf_ws + g_inf.pf_lay.ple_emb_off);
    float *next_e = (float *) (g_inf.state_buf + g_inf.layout.input_emb_off);
    htp_inf_cache_clean(next_e, h * 4u, QURT_MEM_CACHE_INVALIDATE);
    if (b > 1u) { memcpy(sh_emb, in_emb + h, (uint64_t) (b - 1u) * h * 4ULL); }
    memcpy(sh_emb + (uint64_t) (b - 1u) * h, next_e, (uint64_t) h * 4ULL);
    return htp_mtp_pf_populate_kv_raw(
        (const float *) (g_inf.pf_ws + g_inf.pf_lay.x_streams_off), sh_emb, b, pos0, mtp_flags);
}

static uint64_t htp_mtp_prof_begin(void) {
    HTP_ASSERT(sizeof(g_inf.prof) == 1024u);
    HTP_ASSERT(HTP_PROF_MAX == 64u);
    const uint32_t pe = ((g_inf.cur_req.flags & HTP_INFER_FLAG_PROFILE) != 0u) ? 1u : 0u;
    g_inf.prof_en = pe;
    if (pe != 0u) {
        memset(&g_inf.prof, 0, sizeof(g_inf.prof));
        g_htp_prof_w0 = &g_inf.prof;
        g_htp_prof_moe_ctx = 0u;
    } else {
        g_htp_prof_w0 = NULL;
    }
    return HAP_perf_get_pcycles();
}

static void htp_mtp_prof_end(uint64_t ts0) {
    HTP_ASSERT(g_inf.state_buf != NULL && g_inf.layout.logits_off > 0ULL);
    HTP_ASSERT(sizeof(g_inf.prof) == 1024u);
    htp_inf_prof_mark(HTP_PROF_STEP_TOTAL, ts0, 1u);
    g_htp_prof_w0 = NULL;
    g_htp_prof_moe_ctx = 0u;
    if (g_inf.prof_en != 0u) {
        void *pdst = g_inf.state_buf + g_inf.layout.logits_off;
        memcpy(pdst, &g_inf.prof, sizeof(g_inf.prof));
        htp_inf_cache_clean(pdst, (uint32_t) sizeof(g_inf.prof), QURT_MEM_CACHE_FLUSH_INVALIDATE);
        __asm__ volatile("syncht" ::: "memory");
    }
}

static AEEResult htp_mtp_draft_fc_mix(
    const struct htp_mtp_desc *md,
    const uint8_t *mbase,
    uint32_t draft_idx,
    uint32_t mtp_flags,
    float eps
) {
    HTP_ASSERT(md != NULL && mbase != NULL && g_inf.sc != NULL);
    HTP_ASSERT(g_inf.cfg.hc_mult <= 4u && g_inf.cfg.hidden_size == 2048u);
    const uint32_t h = g_inf.cfg.hidden_size, hcm = g_inf.cfg.hc_mult, hc_dim = hcm * h;
    htp_inf_run_rmsnorm(g_inf.sc->x_cur, (const float *) (mbase + md->pre_fc_norm_emb_off),
        h, eps, g_inf.sc->x_norm);
    AEEResult rc = htp_inf_exl3_gemv_slice(
        &md->fc_embedding, g_inf.sc->x_norm, 0u, h, g_inf.sc->mlp_tmp);
    if (rc != AEE_SUCCESS) { return rc; }
    const uint64_t r_off = (draft_idx == 0u)
        ? g_inf.mtp_lay.mtp_r_trunk_off : g_inf.mtp_lay.mtp_r_draft_off;
    memcpy(g_inf.sc->x_streams, g_inf.state_buf + r_off, (uint64_t) hc_dim * 4ULL);
    const float *nh = (const float *) (mbase + md->pre_fc_norm_hid_off);
    if ((mtp_flags & HTP_MTP_FLAG_NORM_GLOBAL) != 0u) {
        htp_inf_run_rmsnorm(g_inf.sc->x_streams, nh, hc_dim, eps, g_inf.sc->hc_normed);
    } else {
        g_inf.cur_vec_a = nh;
        g_inf.cur_vec_out = g_inf.sc->hc_normed;
        g_inf.cur_rms_eps = eps;
        htp_inf_dispatch(INF_JOB_HC_NORM, hcm, 0u);
    }
    if (g_inf.pf_vtcm != NULL && g_inf.pf_shared_vtcm != NULL &&
        g_inf.pf_ws != NULL && hcm <= g_inf.pf_lay.max_b) {
        float *pf_ep = (float *) (g_inf.pf_ws + g_inf.pf_lay.mlp_tmp_off);
        float *pf_hcn = (float *) (g_inf.pf_ws + g_inf.pf_lay.hc_normed_off);
        float *pf_xs = (float *) (g_inf.pf_ws + g_inf.pf_lay.x_streams_off);
        memcpy(pf_ep, g_inf.sc->mlp_tmp, (uint64_t) h * 4ULL);
        memcpy(pf_hcn, g_inf.sc->hc_normed, (uint64_t) hc_dim * 4ULL);
        g_inf.pf_b = hcm;
        rc = htp_pf_exl3_gemm(&md->fc_hidden, pf_hcn, h, pf_xs, h);
        if (rc != AEE_SUCCESS) { return rc; }
        memcpy(g_inf.sc->x_streams, pf_xs, (uint64_t) hc_dim * 4ULL);
        memcpy(g_inf.sc->mlp_tmp, pf_ep, (uint64_t) h * 4ULL);
        for (uint32_t s = 0u; s < hcm; ++s) {
            htp_inf_run_vec_add(g_inf.sc->x_streams + s * h, g_inf.sc->mlp_tmp, h);
        }
        return AEE_SUCCESS;
    }
    for (uint32_t s = 0u; s < hcm; ++s) {
        rc = htp_inf_exl3_gemv_slice(&md->fc_hidden, g_inf.sc->hc_normed + s * h,
            0u, h, g_inf.sc->x_streams + s * h);
        if (rc != AEE_SUCCESS) { return rc; }
        htp_inf_run_vec_add(g_inf.sc->x_streams + s * h, g_inf.sc->mlp_tmp, h);
    }
    return AEE_SUCCESS;
}

static AEEResult htp_mtp_draft_head_out(
    const struct htp_mtp_desc *md,
    htp_infer_resp_t *resp
) {
    HTP_ASSERT(md != NULL && resp != NULL && g_inf.sc != NULL);
    HTP_ASSERT(g_inf.cfg.hc_mult <= 4u && g_inf.cfg.hidden_size > 0u);
    const uint32_t hc_dim = g_inf.cfg.hc_mult * g_inf.cfg.hidden_size;
    memcpy(g_inf.state_buf + g_inf.mtp_lay.mtp_r_draft_off,
        g_inf.sc->x_streams, (uint64_t) hc_dim * 4ULL);
    const uint64_t l0 = HAP_perf_get_pcycles();
    uint32_t next_tok = 0u;
    float top_l = 0.0f;
    uint64_t cksum = 0ULL;
    AEEResult rc = htp_inf_run_hc_mix(md->slab_idx, &md->final_hc, 0u, g_inf.sc->x_norm);
    if (rc == AEE_SUCCESS) {
        rc = htp_inf_run_lm_head_greedy(&next_tok, &top_l, &cksum);
    }
    resp->lm_head_cycles = HAP_perf_get_pcycles() - l0;
    resp->next_token_id = next_tok;
    resp->top_logit_bits = htp_f32_to_bits(top_l);
    return rc;
}

AEEResult htp_inf_exec_mtp_draft(htp_infer_resp_t *resp) {
    HTP_ASSERT(resp != NULL && g_inf.active != 0u && g_inf.num_workers >= 1u);
    HTP_ASSERT((g_inf.cfg.flags & HTP_MODEL_FLAG_MTP) != 0u);
    if (g_inf.cur_req.pos >= g_inf.cfg.max_seq_len) { return AEE_EBADPARM; }
    const uint64_t ts0 = htp_mtp_prof_begin(), q0 = HAP_perf_get_qtimer_count();
    const uint32_t h = g_inf.cfg.hidden_size;
    const uint32_t draft_idx = g_inf.cur_req.reserved[0], mtp_flags = g_inf.cur_req.reserved[1];
    const float eps = htp_f32_from_bits(g_inf.cfg.rms_eps_bits);
    uint8_t *inp = g_inf.state_buf + g_inf.layout.input_emb_off;
    htp_inf_cache_clean(inp, h * 4u, QURT_MEM_CACHE_INVALIDATE);
    const uint8_t *mbase = htp_inf_slab_ptr((uint32_t) g_inf.cfg.reserved[0]);
    if (mbase == NULL) { return AEE_ENOSUCHMAP; }
    struct htp_mtp_desc md;
    memcpy(&md, mbase + g_inf.cfg.reserved[1], sizeof(md));
    if (md.magic != HTP_MTP_MAGIC) { return AEE_EBADPARM; }
    if (g_inf.layout.pf_ws_off != 0ULL) {
        htp_compute_pf_ddr_layout(&g_inf.cfg, &g_inf.pf_lay);
        g_inf.pf_ws = g_inf.state_buf + g_inf.layout.pf_ws_off;
    }
    g_inf.cur_embed_src = (const float *) inp;
    __atomic_store_n(&g_inf.job_gen, 0u, __ATOMIC_RELAXED);
    __atomic_store_n(&g_inf.step_spin, 1u, __ATOMIC_RELEASE);
    htp_inf_dispatch(INF_JOB_HVX_LOCK, g_inf.num_workers, 0u);
    g_inf.cur_embed_src = NULL;
    g_inf.gemv_cycles = 0ULL;
    AEEResult rc = htp_mtp_draft_fc_mix(&md, mbase, draft_idx, mtp_flags, eps);
    if (rc == AEE_SUCCESS) {
        g_inf.cur_pos = g_inf.cur_req.pos;
        g_inf.cur_qsa_use_mtp = 1u;
        g_inf.cur_rope_pos_off = ((mtp_flags & HTP_MTP_FLAG_ROPE_PLUS1) != 0u) ? 1u : 0u;
        g_inf.rope_cached_pos = 0xFFFFFFFFu;
        g_inf.cur_hc_pending_y = NULL;
        g_inf.x_norm_ready = 0u;
        const uint64_t t0 = HAP_perf_get_pcycles();
        rc = htp_inf_run_qsa_layer(&md.layer);
        resp->attn_cycles = HAP_perf_get_pcycles() - t0;
        if (rc == AEE_SUCCESS && draft_idx == 0u && g_inf.mtp_lay.mtp_own_idx_snap_off != 0ULL) {
            memcpy(g_inf.state_buf + g_inf.mtp_lay.mtp_own_idx_snap_off,
                g_inf.state_buf + g_inf.mtp_lay.mtp_idx_raw_k_off,
                (uint64_t) g_inf.cfg.idx_compress * g_inf.cfg.idx_head_dim * 4ULL);
        }
        const uint64_t t1 = HAP_perf_get_pcycles();
        if (rc == AEE_SUCCESS) { rc = htp_inf_run_moe_layer(&md.layer); }
        resp->moe_cycles = HAP_perf_get_pcycles() - t1;
        if (rc == AEE_SUCCESS && g_inf.cur_hc_pending_y != NULL) {
            htp_inf_run_hc_apply(g_inf.cur_hc_pending_y);
            g_inf.cur_hc_pending_y = NULL;
        }
        if (rc == AEE_SUCCESS) { rc = htp_mtp_draft_head_out(&md, resp); }
        g_inf.cur_qsa_use_mtp = 0u;
        g_inf.cur_rope_pos_off = 0u;
        g_inf.rope_cached_pos = 0xFFFFFFFFu;
    }
    htp_inf_dispatch(INF_JOB_HVX_UNLOCK, g_inf.num_workers, 0u);
    __atomic_store_n(&g_inf.step_spin, 0u, __ATOMIC_RELEASE);
    resp->total_cycles = HAP_perf_get_pcycles() - ts0;
    resp->qtimer_ticks = HAP_perf_get_qtimer_count() - q0;
    htp_mtp_prof_end(ts0);
    return rc;
}

static AEEResult htp_mtp_verify_lm_head(uint32_t b, htp_infer_resp_t *resp) {
    HTP_ASSERT(resp != NULL && b >= 2u && b <= HTP_MTP_MAX_VERIFY);
    HTP_ASSERT(g_inf.pf_shared_vtcm != NULL && g_inf.pf_vtcm != NULL);
    const uint8_t *lbase = htp_inf_slab_ptr(g_inf.cfg.lm_head.slab_idx);
    if (lbase == NULL) { return AEE_ENOSUCHMAP; }
    if (g_inf.last_bits2 != g_inf.cfg.lm_head.bits2) {
        if (g_inf.cfg.lm_head.bits2 != HTP_BITS2_Q4LH) {
            htp_build_bit_windows_nk(g_inf.cfg.lm_head.bits2, g_inf.ws->windows_nk);
        }
        g_inf.last_bits2 = g_inf.cfg.lm_head.bits2;
    }
    g_inf.cur_desc = g_inf.cfg.lm_head;
    g_inf.cur_tiles = lbase + g_inf.cfg.lm_head.weights_off;
    g_inf.cur_suh = lbase + g_inf.cfg.lm_head.suh_off;
    g_inf.cur_svh = lbase + g_inf.cfg.lm_head.svh_off;
    g_inf.pf_x_in = (const float *) (g_inf.pf_ws + g_inf.pf_lay.x_norm_off);
    g_inf.pf_in_stride = g_inf.cfg.hidden_size;
    g_inf.pf_b = b;
    const uint64_t tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_dispatch(INF_JOB_PF_LM_HEAD_GREEDY, g_inf.num_workers, 0u);
    uint32_t *v_toks = (uint32_t *) (g_inf.state_buf + g_inf.mtp_lay.mtp_verify_toks_off);
    float *v_logs = (float *) (g_inf.state_buf + g_inf.mtp_lay.mtp_verify_logits_off);
    for (uint32_t m = 0u; m < b; ++m) {
        float bv = -1e38f;
        uint32_t bt = 0u;
        for (uint32_t wi = 0u; wi < g_inf.cur_nw; ++wi) {
            const float *rv = (const float *) (g_inf.pf_shared_vtcm + 384u * 1024u) +
                wi * HTP_MTP_MAX_VERIFY;
            const uint32_t *rt = (const uint32_t *) (g_inf.pf_shared_vtcm + 385u * 1024u) +
                wi * HTP_MTP_MAX_VERIFY;
            if (wi == 0u || rv[m] > bv || (rv[m] == bv && rt[m] < bt)) {
                bv = rv[m]; bt = rt[m];
            }
        }
        v_toks[m] = bt;
        v_logs[m] = bv;
        g_inf.ring->verify_toks[m] = bt;
        g_inf.ring->verify_logits[m] = htp_f32_to_bits(bv);
    }
    htp_inf_cache_clean(v_toks, b * 4u, QURT_MEM_CACHE_FLUSH_INVALIDATE);
    htp_inf_cache_clean(v_logs, b * 4u, QURT_MEM_CACHE_FLUSH_INVALIDATE);
    __asm__ volatile("syncht" ::: "memory");
    htp_inf_prof_mark(HTP_PROF_LM_HEAD_GEMV, tp, b);
    resp->next_token_id = v_toks[0];
    resp->top_logit_bits = htp_f32_to_bits(v_logs[0]);
    return AEE_SUCCESS;
}

static AEEResult htp_mtp_verify_body(uint32_t b, htp_infer_resp_t *resp) {
    HTP_ASSERT(resp != NULL && g_inf.pf_ws != NULL && b >= 2u && b <= HTP_MTP_MAX_VERIFY);
    HTP_ASSERT(g_inf.pf_pos0 + b <= g_inf.cfg.max_seq_len);
    g_inf.pf_hc_pending_y = NULL;
    g_inf.cur_spoil = 0u;
    g_inf.gemv_cycles = 0ULL;
    g_inf.mtp_verify_mode = 1u;
    uint64_t attn_c = 0ULL, moe_c = 0ULL;
    htp_inf_dispatch(INF_JOB_PF_INIT, g_inf.num_workers, 0u);
    AEEResult rc = AEE_SUCCESS;
    for (uint32_t li = 0u; li < g_inf.cfg.num_layers && rc == AEE_SUCCESS; ++li) {
        if (g_inf.cfg.ple.enabled != 0u && li == g_inf.cfg.ple.layer_idx) {
            if (g_inf.pf_hc_pending_y != NULL) {
                htp_inf_dispatch(INF_JOB_PF_HC_APPLY, g_inf.num_workers, 0u);
                g_inf.pf_hc_pending_y = NULL;
            }
            const uint64_t tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
            rc = htp_pf_run_ple_layer();
            htp_inf_prof_mark(HTP_PROF_PLE_TOTAL, tp, 1u);
        }
        if (rc != AEE_SUCCESS) { break; }
        const struct htp_layer_desc *ld = &g_inf.layers[li];
        const uint64_t t0 = HAP_perf_get_pcycles();
        rc = (ld->layer_type == HTP_LAYER_GDN)
            ? htp_pf_run_gdn_layer(ld, 0u) : htp_pf_run_qsa_layer(ld, 0u);
        const uint64_t t1 = HAP_perf_get_pcycles();
        attn_c += t1 - t0;
        if (rc == AEE_SUCCESS) {
            rc = htp_pf_run_moe_layer(ld);
            moe_c += HAP_perf_get_pcycles() - t1;
        }
    }
    if (rc == AEE_SUCCESS) {
        if (g_inf.pf_hc_pending_y != NULL) {
            htp_inf_dispatch(INF_JOB_PF_HC_APPLY, g_inf.num_workers, 0u);
            g_inf.pf_hc_pending_y = NULL;
        }
        const uint32_t hc_dim = g_inf.cfg.hc_mult * g_inf.cfg.hidden_size;
        memcpy(g_inf.state_buf + g_inf.mtp_lay.mtp_r_trunk_off,
            g_inf.pf_ws + g_inf.pf_lay.x_streams_off, (uint64_t) b * hc_dim * 4ULL);
        const uint64_t l0 = HAP_perf_get_pcycles();
        rc = htp_pf_run_hc_mix(g_inf.cfg.final_hc_slab, &g_inf.cfg.final_hc, 0u,
            (float *) (g_inf.pf_ws + g_inf.pf_lay.x_norm_off));
        if (rc == AEE_SUCCESS) { rc = htp_mtp_verify_lm_head(b, resp); }
        resp->lm_head_cycles = HAP_perf_get_pcycles() - l0;
    }
    g_inf.mtp_verify_mode = 0u;
    resp->attn_cycles = attn_c;
    resp->moe_cycles = moe_c;
    return rc;
}

AEEResult htp_inf_exec_verify(htp_infer_resp_t *resp) {
    HTP_ASSERT(resp != NULL && g_inf.active != 0u && g_inf.num_workers >= 1u);
    HTP_ASSERT((g_inf.cfg.flags & HTP_MODEL_FLAG_MTP) != 0u);
    const uint32_t b = g_inf.cur_req.reserved[0], pos0 = g_inf.cur_req.pos;
    if (b < 2u || b > HTP_MTP_MAX_VERIFY || pos0 + b > g_inf.cfg.max_seq_len ||
        g_inf.pf_vtcm == NULL || g_inf.pf_shared_vtcm == NULL) {
        return AEE_EBADPARM;
    }
    htp_compute_pf_ddr_layout(&g_inf.cfg, &g_inf.pf_lay);
    g_inf.pf_ws = g_inf.state_buf + g_inf.layout.pf_ws_off;
    g_inf.pf_b = b;
    g_inf.pf_pos0 = pos0;
    g_inf.rope_cached_pos = 0xFFFFFFFFu;
    const uint64_t ts0 = htp_mtp_prof_begin(), q0 = HAP_perf_get_qtimer_count();
    const uint32_t emb_b = b * g_inf.cfg.hidden_size * 4u;
    htp_inf_cache_clean(g_inf.pf_ws + g_inf.pf_lay.in_emb_off, emb_b, QURT_MEM_CACHE_INVALIDATE);
    htp_inf_cache_clean(g_inf.pf_ws + g_inf.pf_lay.ple_emb_off, emb_b, QURT_MEM_CACHE_INVALIDATE);
    __atomic_store_n(&g_inf.job_gen, 0u, __ATOMIC_RELAXED);
    __atomic_store_n(&g_inf.step_spin, 1u, __ATOMIC_RELEASE);
    g_inf.cur_embed_src = NULL;
    htp_inf_dispatch(INF_JOB_HVX_LOCK, g_inf.num_workers, 0u);
    const AEEResult rc = htp_mtp_verify_body(b, resp);
    htp_inf_dispatch(INF_JOB_HVX_UNLOCK, g_inf.num_workers, 0u);
    __atomic_store_n(&g_inf.step_spin, 0u, __ATOMIC_RELEASE);
    resp->total_cycles = HAP_perf_get_pcycles() - ts0;
    resp->qtimer_ticks = HAP_perf_get_qtimer_count() - q0;
    htp_mtp_prof_end(ts0);
    return rc;
}

static void htp_mtp_rb_restore_trunk(uint32_t pos0, uint32_t a, uint32_t b) {
    HTP_ASSERT(a >= 1u && a <= b && b <= HTP_MTP_MAX_VERIFY);
    HTP_ASSERT(g_inf.state_buf != NULL && g_inf.cfg.gdn_layers > 0u);
    if (a == b) { g_inf.gdn_s_use_alt ^= 1u; return; }
    g_inf.cur_mtp_rb_steps = a;
    htp_inf_dispatch(INF_JOB_MTP_GDN_REPLAY, g_inf.num_workers, 0u);
    const uint32_t conv_dim = (2u * g_inf.cfg.gdn_k_heads + g_inf.cfg.gdn_v_heads) *
        g_inf.cfg.gdn_head_dim;
    const uint32_t taps = (g_inf.cfg.gdn_conv_kernel > 1u) ? (g_inf.cfg.gdn_conv_kernel - 1u) : 1u;
    const uint32_t r_slots = taps + (HTP_MTP_MAX_VERIFY - 1u);
    uint8_t *gc_base = g_inf.state_buf + g_inf.layout.gdn_conv_off;
    const float *gr_base = (const float *) (g_inf.state_buf + g_inf.mtp_lay.mtp_gdn_conv_ring_off);
    for (uint32_t gi = 0u; gi < g_inf.cfg.gdn_layers; ++gi) {
        memcpy(gc_base + (uint64_t) gi * taps * conv_dim * 4ULL,
            gr_base + ((uint64_t) gi * r_slots + a) * conv_dim,
            (uint64_t) taps * conv_dim * 4ULL);
    }
    (void) htp_pf_bp_clean(gc_base, g_inf.cfg.gdn_layers * taps * conv_dim * 4u,
        QURT_MEM_CACHE_FLUSH_INVALIDATE);
    if (g_inf.cfg.ple.enabled != 0u && g_inf.cfg.ple.conv_kernel == 4u &&
        g_inf.mtp_lay.mtp_ple_conv_snap_off != 0ULL) {
        const uint32_t st_len = 3u * g_inf.cfg.ple.conv_dilation;
        const uint32_t hc_dim = g_inf.cfg.hc_mult * g_inf.cfg.hidden_size;
        uint8_t *pl_d = g_inf.state_buf + g_inf.layout.ple_conv_off;
        const uint8_t *pl_s = g_inf.state_buf + g_inf.mtp_lay.mtp_ple_conv_snap_off;
        for (uint32_t m = a; m < b; ++m) {
            const uint64_t off = (uint64_t) ((pos0 + m) % st_len) * hc_dim * 4ULL;
            memcpy(pl_d + off, pl_s + off, (uint64_t) hc_dim * 4ULL);
        }
    }
    if (g_inf.mtp_lay.mtp_idx_raw_snap_off != 0ULL) {
        const uint32_t cr = g_inf.cfg.idx_compress, dk = g_inf.cfg.idx_head_dim;
        for (uint32_t qi = 0u; qi < g_inf.cfg.qsa_layers; ++qi) {
            float *raw_l = (float *) (g_inf.state_buf + g_inf.layout.idx_raw_k_off) +
                (uint64_t) qi * cr * dk;
            const float *snap_l = (const float *) (g_inf.state_buf +
                g_inf.mtp_lay.mtp_idx_raw_snap_off) + (uint64_t) qi * cr * dk;
            const float *new_l = (const float *) (g_inf.state_buf +
                g_inf.mtp_lay.mtp_idx_raw_new_off) + (uint64_t) qi * HTP_MTP_MAX_VERIFY * dk;
            memcpy(raw_l, snap_l, (uint64_t) cr * dk * 4ULL);
            for (uint32_t m = 0u; m < a; ++m) {
                memcpy(raw_l + (uint64_t) ((pos0 + m) % cr) * dk, new_l + (uint64_t) m * dk,
                    (uint64_t) dk * 4ULL);
            }
        }
    }
}

AEEResult htp_inf_exec_rollback(htp_infer_resp_t *resp) {
    HTP_ASSERT(resp != NULL && g_inf.active != 0u && g_inf.num_workers >= 1u);
    HTP_ASSERT((g_inf.cfg.flags & HTP_MODEL_FLAG_MTP) != 0u);
    const uint32_t pos0 = g_inf.cur_req.pos, a = g_inf.cur_req.reserved[0];
    const uint32_t b = g_inf.cur_req.reserved[1], mtp_flags = g_inf.cur_req.reserved[2];
    if (a == 0u || a > b || b < 2u || b > HTP_MTP_MAX_VERIFY ||
        pos0 + b > g_inf.cfg.max_seq_len) {
        return AEE_EBADPARM;
    }
    const uint64_t ts0 = htp_mtp_prof_begin(), q0 = HAP_perf_get_qtimer_count();
    __atomic_store_n(&g_inf.job_gen, 0u, __ATOMIC_RELAXED);
    __atomic_store_n(&g_inf.step_spin, 1u, __ATOMIC_RELEASE);
    g_inf.cur_embed_src = NULL;
    htp_inf_dispatch(INF_JOB_HVX_LOCK, g_inf.num_workers, 0u);
    htp_mtp_rb_restore_trunk(pos0, a, b);
    if (g_inf.mtp_lay.mtp_own_idx_snap_off != 0ULL) {
        memcpy(g_inf.state_buf + g_inf.mtp_lay.mtp_idx_raw_k_off,
            g_inf.state_buf + g_inf.mtp_lay.mtp_own_idx_snap_off,
            (uint64_t) g_inf.cfg.idx_compress * g_inf.cfg.idx_head_dim * 4ULL);
    }
    const uint32_t h = g_inf.cfg.hidden_size, hc_dim = g_inf.cfg.hc_mult * h;
    AEEResult rc = AEE_SUCCESS;
    if (a >= 2u && (mtp_flags & HTP_MTP_FLAG_NO_PF_KV) == 0u) {
        htp_compute_pf_ddr_layout(&g_inf.cfg, &g_inf.pf_lay);
        g_inf.pf_ws = g_inf.state_buf + g_inf.layout.pf_ws_off;
        rc = htp_mtp_pf_populate_kv_raw(
            (const float *) (g_inf.state_buf + g_inf.mtp_lay.mtp_r_trunk_off),
            (const float *) (g_inf.pf_ws + g_inf.pf_lay.in_emb_off + (uint64_t) h * 4ULL),
            a - 1u, pos0, mtp_flags);
    }
    if (rc == AEE_SUCCESS && a > 1u) {
        uint8_t *rt = g_inf.state_buf + g_inf.mtp_lay.mtp_r_trunk_off;
        memcpy(rt, rt + (uint64_t) (a - 1u) * hc_dim * 4ULL, (uint64_t) hc_dim * 4ULL);
    }
    htp_inf_dispatch(INF_JOB_HVX_UNLOCK, g_inf.num_workers, 0u);
    __atomic_store_n(&g_inf.step_spin, 0u, __ATOMIC_RELEASE);
    resp->total_cycles = HAP_perf_get_pcycles() - ts0;
    resp->qtimer_ticks = HAP_perf_get_qtimer_count() - q0;
    htp_mtp_prof_end(ts0);
    return rc;
}
