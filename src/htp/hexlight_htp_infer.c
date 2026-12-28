// Persistent NPU-only Qwen4-35B-A3B full-graph runtime on Hexagon v81 HTP0.

#include "htp_infer_internal.h"

static uint32_t g_inf_pwr_tag = 7u;
struct htp_inf_ctx g_inf;
__attribute__((aligned(16))) static uint8_t
    g_inf_stacks[HTP_MAX_WORKERS][HTP_WORKER_STACK_BYTES];
__attribute__((aligned(128))) static float g_inf_logits_l1[INF_SCRATCH_MAX_LOGITS];
__attribute__((aligned(128))) static float g_router_l1[INF_SCRATCH_MAX_ROUT];
__attribute__((aligned(128))) static float g_idx_qk_l1[640];
__attribute__((aligned(128))) static float g_idx_scores_l1[8192];
__attribute__((aligned(128))) static float g_idx_heap_sc_l1[512];
__attribute__((aligned(128))) static uint32_t g_idx_heap_blk_l1[512];

void htp_inf_cache_clean(const void *ptr, uint32_t bytes, qurt_mem_cache_op_t op) {
    HTP_ASSERT(ptr != NULL && bytes > 0u);
    HTP_ASSERT(sizeof(uintptr_t) == 4u);
    (void) qurt_mem_cache_clean((uint32_t) (uintptr_t) ptr, bytes, op, QURT_MEM_DCACHE);
}

int htp_inf_cache_clean_all(void) {
    HTP_ASSERT(sizeof(uintptr_t) == 4u);
    HTP_ASSERT(QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL == 4);
    return qurt_mem_cache_clean(0u, 0u, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
}

uint32_t htp_inf_scale_bytes(uint32_t scale_dtype) {
    HTP_ASSERT(scale_dtype == 0u || scale_dtype == 8u || scale_dtype == 9u || scale_dtype == 12u);
    HTP_ASSERT(sizeof(float) == 4u);
    return (scale_dtype == 8u || scale_dtype == 9u) ? 2u : 4u;
}

static void htp_inf_power_up_hmx(void) {
    HTP_ASSERT(sizeof(HAP_power_request_t) == 120u);
    HTP_ASSERT(HAP_power_set_HMX_v2 == HAP_power_set_HMX + 1);
    HAP_power_request_t r2;
    memset(&r2, 0, sizeof(r2));
    r2.type = HAP_power_set_HMX_v2;
    r2.hmx_v2.set_power = 1u;
    r2.hmx_v2.power_up = 1u;
    r2.hmx_v2.set_clock = 1u;
    r2.hmx_v2.target_corner = HAP_DCVS_EXP_VCORNER_MAX;
    r2.hmx_v2.max_corner = HAP_DCVS_EXP_VCORNER_MAX;
    int32_t rc = (int32_t) HAP_power_set(&g_inf_pwr_tag, &r2);
    if (rc != 0) {
        memset(&r2, 0, sizeof(r2));
        r2.type = HAP_power_set_HMX_v2;
        r2.hmx_v2.set_power = 1u;
        r2.hmx_v2.power_up = 1u;
        r2.hmx_v2.set_clock = 1u;
        r2.hmx_v2.pick_default = 1u;
        rc = (int32_t) HAP_power_set(&g_inf_pwr_tag, &r2);
    }
    if (rc != 0) {
        HAP_power_request_t r1;
        memset(&r1, 0, sizeof(r1));
        r1.type = HAP_power_set_HMX;
        r1.hmx.power_up = 1u;
        (void) HAP_power_set(&g_inf_pwr_tag, &r1);
    }
}

static uint32_t htp_inf_vote_peak_power(void) {
    HTP_ASSERT(sizeof(HAP_power_request_t) == 120u);
    HTP_ASSERT(sizeof(HAP_power_response_t) == 16u);
    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable = 1u;
    req.dcvs_v3.dcvs_enable = 0u;
    req.dcvs_v3.dcvs_option = (HAP_power_dcvs_v2_payload_option) 0;
    req.dcvs_v3.set_latency = 1u;
    req.dcvs_v3.latency = 100u;
    req.dcvs_v3.set_core_params = 1u;
    req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
    req.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_bus_params = 1u;
    req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_TURBO_PLUS;
    req.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_sleep_disable = 1u;
    req.dcvs_v3.sleep_disable = (unsigned char) HAP_DCVS_LPM_LEVEL1;
    if (sysmon_set_dcvs_v3_protected_bus_corners) {
        (void) sysmon_set_dcvs_v3_protected_bus_corners(&req, 1u);
    }
    if (sysmon_set_ddr_perf_mode) { (void) sysmon_set_ddr_perf_mode(&req, 1u); }
    if (HAP_power_set(&g_inf_pwr_tag, &req) != 0) {
        req.dcvs_v3.set_latency = 0u;
        req.dcvs_v3.set_sleep_disable = 0u;
        req.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_DISABLE;
        req.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_DISABLE;
        (void) HAP_power_set(&g_inf_pwr_tag, &req);
    }
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HVX;
    req.hvx.power_up = 1u;
    (void) HAP_power_set(&g_inf_pwr_tag, &req);
    htp_inf_power_up_hmx();
    HAP_power_response_t rsp;
    memset(&rsp, 0, sizeof(rsp));
    rsp.type = HAP_power_get_clk_Freq;
    return (HAP_power_get(&g_inf_pwr_tag, &rsp) == 0) ? (rsp.clkFreqHz / 1000000u) : 0u;
}

static uint8_t *htp_inf_acquire_vtcm(unsigned int *ctx_out, uint32_t *kib_out) {
    HTP_ASSERT(ctx_out != NULL && kib_out != NULL);
    HTP_ASSERT(INF_VTCM_TARGET == 8u * 1024u * 1024u);
    static const uint32_t sz[4] = {INF_VTCM_TARGET, 4194304u, 2097152u, 1048576u};
    static const unsigned char sp[4] = {1u, 0u, 0u, 0u};
    for (uint32_t i = 0u; i < 4u; ++i) {
        compute_res_attr_t attr;
        memset(&attr, 0, sizeof(attr));
        if (HAP_compute_res_attr_init(&attr) == 0 &&
            HAP_compute_res_attr_set_vtcm_param(&attr, sz[i], sp[i]) == 0) {
            const unsigned int c = HAP_compute_res_acquire(&attr, 50000u);
            void *p = (c != 0u) ? HAP_compute_res_attr_get_vtcm_ptr(&attr) : NULL;
            if (c != 0u && p != NULL && (((uintptr_t) p) & 127u) == 0u) {
                *ctx_out = c;
                *kib_out = sz[i] / 1024u;
                return (uint8_t *) p;
            }
            if (c != 0u) { (void) HAP_compute_res_release(c); }
        }
    }
    return NULL;
}

const uint8_t *htp_inf_slab_ptr(uint32_t slab_idx) {
    HTP_ASSERT(slab_idx < g_inf.cfg.num_slabs);
    struct htp_inf_slab_state *s = &g_inf.slabs[slab_idx];
    HTP_ASSERT(s->fd >= 0 && s->size_bytes > 0ULL);
    if (s->is_mapped != 0u && s->mapped_va != NULL) {
        return s->mapped_va;
    }
    const uint64_t tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    if ((s->flags & 1u) != 0u) {
        if (g_inf.active_delayed_slab >= 0 && (uint32_t) g_inf.active_delayed_slab != slab_idx) {
            struct htp_inf_slab_state *prev = &g_inf.slabs[g_inf.active_delayed_slab];
            if (prev->is_mapped != 0u && prev->mapped_va != NULL) {
                (void) HAP_munmap2(prev->mapped_va, (size_t) prev->size_bytes);
                prev->mapped_va = NULL;
                prev->is_mapped = 0u;
            }
            g_inf.active_delayed_slab = -1;
        }
        void *va = HAP_mmap2(
            NULL, (size_t) s->size_bytes, HAP_PROT_READ | HAP_MEM_CACHE_WRITEBACK, 0, s->fd, 0
        );
        if (va == NULL) { return NULL; }
        s->mapped_va = (uint8_t *) va;
        s->is_mapped = 1u;
        g_inf.active_delayed_slab = (int32_t) slab_idx;
        g_inf.slab_maps_cnt += 1u;
        htp_inf_prof_mark(HTP_PROF_SLAB_MAP, tp, 1u);
        return s->mapped_va;
    }
    void *va = NULL;
    uint64_t pa = 0ULL;
    if (HAP_mmap_get(s->fd, &va, &pa) != 0 || va == NULL) { return NULL; }
    s->mapped_va = (uint8_t *) va;
    s->is_mapped = 1u;
    g_inf.slab_maps_cnt += 1u;
    htp_inf_prof_mark(HTP_PROF_SLAB_MAP, tp, 1u);
    return s->mapped_va;
}

static void htp_inf_unmap_all_slabs(void) {
    HTP_ASSERT(g_inf.cfg.num_slabs <= HTP_INFER_MAX_SLABS);
    for (uint32_t i = 0u; i < g_inf.cfg.num_slabs; ++i) {
        struct htp_inf_slab_state *s = &g_inf.slabs[i];
        if (s->is_mapped != 0u) {
            if ((s->flags & 1u) != 0u && s->mapped_va != NULL) {
                (void) HAP_munmap2(s->mapped_va, (size_t) s->size_bytes);
            } else {
                (void) HAP_mmap_put(s->fd);
            }
            s->mapped_va = NULL;
            s->is_mapped = 0u;
        }
    }
    HTP_ASSERT(g_inf.active_delayed_slab >= -1);
}

static void htp_inf_worker_gdn_range(uint32_t wid, uint32_t h_begin, uint32_t h_end) {
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const uint32_t kh_tot = g_inf.cfg.gdn_k_heads, vh_tot = g_inf.cfg.gdn_v_heads;
    const uint32_t hd = g_inf.cfg.gdn_head_dim, k_dim = kh_tot * hd, v_dim = vh_tot * hd;
    const uint8_t *base = g_inf.slabs[ld->slab_idx].mapped_va;
    HTP_ASSERT(ld != NULL && base != NULL && wid < HTP_MAX_WORKERS && hd <= 128u);
    HTP_ASSERT(kh_tot > 0u && vh_tot >= kh_tot);
    const htp_gdn_range_args_t args = {
        g_inf.sc->proj_buf, g_inf.sc->proj_buf + k_dim,
        g_inf.sc->proj_buf + 2u * k_dim, g_inf.sc->proj_buf + 2u * k_dim + v_dim,
        (const float *) (base + ld->gdn_out_norm_off),
        (const float *) (base + ld->gdn_alog_off),
        (const float *) (base + ld->gdn_dt_bias_off),
        g_inf.sc->gdn_ab,
        htp_inf_gdn_s_live_ptr(ld->type_idx),
        g_inf.sc->attn_out, kh_tot, vh_tot, hd,
        htp_f32_from_bits(g_inf.cfg.rms_eps_bits), h_begin, h_end,
        ((g_inf.cur_req.flags & HTP_INFER_FLAG_UDMA) != 0u) ? 1u : 0u,
        ((g_inf.cur_req.flags & HTP_INFER_FLAG_BYPASS) != 0u) ? 1u : 0u,
        ((g_inf.cfg.flags & HTP_MODEL_FLAG_GDN_SIGMOID) != 0u) ? 1u : 0u
    };
    htp_op_gdn_vh_range_hvx(wid, &g_inf.stage[wid], &args);
}

static void htp_inf_worker_qsa_h(uint32_t wid, uint32_t h) {
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const uint32_t qh_tot = g_inf.cfg.qsa_heads, kvh_tot = g_inf.cfg.qsa_kv_heads;
    const uint32_t hd = g_inf.cfg.qsa_head_dim;
    HTP_ASSERT(h < qh_tot && kvh_tot > 0u && wid < HTP_MAX_WORKERS);
    HTP_ASSERT(hd <= 256u);
    const uint32_t q_dim = qh_tot * hd, kv_dim = kvh_tot * hd;
    const uint32_t kvh = h / (qh_tot / kvh_tot);
    const uint32_t il = ((g_inf.cfg.flags & HTP_MODEL_FLAG_QSA_INTERL_G) != 0u) ? 1u : 0u;
    const float *qh = (il != 0u)
        ? (g_inf.sc->proj_buf + h * 2u * hd) : (g_inf.sc->proj_buf + h * hd);
    const float *gh = (il != 0u)
        ? (g_inf.sc->proj_buf + (2u * h + 1u) * hd) : (g_inf.sc->proj_buf + q_dim + h * hd);
    const uint32_t kv_i8 = g_inf.cur_kv_int8;
    const uint64_t l_off = (uint64_t) ld->type_idx * g_inf.cfg.max_seq_len * kv_dim;
    const uint64_t s_off = (uint64_t) ld->type_idx * g_inf.cfg.max_seq_len * (kv_dim / 64u);
    const uint64_t k_off = htp_inf_qsa_k_off(), v_off = htp_inf_qsa_v_off();
    const uint64_t ks_off = htp_inf_qsa_ks_off(), vs_off = htp_inf_qsa_vs_off();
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
    const struct htp_qsa_head_ex_args qa = {
        qh, gh, kc, vc, ks, vs, kv_dim, kvh, hd, g_inf.cur_pos, kv_i8,
        g_inf.cur_idx_sel, g_inf.cur_idx_nsel, g_inf.cfg.idx_compress, g_inf.cur_idx_tail,
        htp_rsqrtf_pure((float) hd), g_inf.sc->attn_out + h * hd
    };
    htp_op_qsa_head_ex_hvx(&g_inf.stage[wid], &qa);
}

static void htp_inf_worker_qsa_prep(uint32_t wid, uint32_t idx) {
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const uint32_t qh = g_inf.cfg.qsa_heads, kvh = g_inf.cfg.qsa_kv_heads;
    const uint32_t hd = g_inf.cfg.qsa_head_dim, kv_dim = kvh * hd;
    const float eps = htp_f32_from_bits(g_inf.cfg.rms_eps_bits);
    htp_vec_u *scr = &g_inf.ws->workers[wid].tmp_buf[0];
    HTP_ASSERT(wid < HTP_MAX_WORKERS && idx < qh + kvh && hd <= 256u);
    HTP_ASSERT(g_inf.cur_layer != NULL && g_inf.cur_pos < g_inf.cfg.max_seq_len);
    const uint32_t il = ((g_inf.cfg.flags & HTP_MODEL_FLAG_QSA_INTERL_G) != 0u) ? 1u : 0u;
    const float *qc = (g_inf.cur_qsa_kcal != NULL) ? g_inf.cur_qsa_kcal : NULL;
    if (idx < qh) {
        float *qptr = (il != 0u)
            ? (g_inf.sc->proj_buf + idx * 2u * hd) : (g_inf.sc->proj_buf + idx * hd);
        htp_op_qsa_prep_q_rot_hvx(qptr, g_inf.cur_qsa_qn, qc,
            g_inf.sc->rope_cos, g_inf.sc->rope_sin, hd, g_inf.cur_qsa_rot_dim, eps, scr);
        return;
    }
    const uint32_t kh = idx - qh, kv_i8 = g_inf.cur_kv_int8;
    const uint64_t l_off = (uint64_t) ld->type_idx * g_inf.cfg.max_seq_len * kv_dim;
    const uint64_t s_off = (uint64_t) ld->type_idx * g_inf.cfg.max_seq_len * (kv_dim / 64u);
    const uint64_t te = l_off + (uint64_t) g_inf.cur_pos * kv_dim + kh * hd;
    const uint64_t k_off = htp_inf_qsa_k_off(), v_off = htp_inf_qsa_v_off();
    const uint64_t ks_off = htp_inf_qsa_ks_off(), vs_off = htp_inf_qsa_vs_off();
    void *kd = (kv_i8 != 0u) ? (void *) (g_inf.state_buf + k_off + te)
        : (void *) ((uint16_t *) (g_inf.state_buf + k_off) + te);
    void *vd = (kv_i8 != 0u) ? (void *) (g_inf.state_buf + v_off + te)
        : (void *) ((uint16_t *) (g_inf.state_buf + v_off) + te);
    uint16_t *ksd = (kv_i8 != 0u) ? ((uint16_t *) (g_inf.state_buf + ks_off) +
        s_off + (uint64_t) g_inf.cur_pos * (kv_dim / 64u) + kh * (hd / 64u)) : NULL;
    uint16_t *vsd = (kv_i8 != 0u) ? ((uint16_t *) (g_inf.state_buf + vs_off) +
        s_off + (uint64_t) g_inf.cur_pos * (kv_dim / 64u) + kh * (hd / 64u)) : NULL;
    const float *kc_inv = (g_inf.cur_qsa_kcal != NULL) ? (g_inf.cur_qsa_kcal + hd) : NULL;
    const struct htp_qsa_kv_prep_args pa = {
        g_inf.sc->kv_proj + kh * hd, g_inf.sc->kv_proj + kv_dim + kh * hd,
        g_inf.cur_qsa_kn, kc_inv, g_inf.sc->rope_cos, g_inf.sc->rope_sin,
        hd, g_inf.cur_qsa_rot_dim, eps, kv_i8, kd, vd, ksd, vsd
    };
    htp_op_qsa_prep_kv_ex_hvx(&pa, scr);
}

void htp_inf_worker_barrier(uint32_t nw) {
    HTP_ASSERT(nw >= 1u && nw <= HTP_MAX_WORKERS);
    HTP_ASSERT(g_inf.num_workers <= HTP_MAX_WORKERS);
    if (nw <= 1u) { return; }
    const uint32_t s = __atomic_load_n(&g_inf.bar_sense, __ATOMIC_RELAXED);
    if (__atomic_add_fetch(&g_inf.bar_count, 1u, __ATOMIC_ACQ_REL) == nw) {
        __atomic_store_n(&g_inf.bar_count, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&g_inf.bar_sense, s ^ 1u, __ATOMIC_RELEASE);
        return;
    }
    while (__atomic_load_n(&g_inf.bar_sense, __ATOMIC_ACQUIRE) == s) {
    }
}

static void htp_inf_worker_qsa_prep_range(const htp_inf_worker_t *w) {
    HTP_ASSERT(w != NULL && w->worker_id < HTP_MAX_WORKERS);
    HTP_ASSERT(g_inf.cur_nw >= 1u && g_inf.cur_layer != NULL);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw;
    const uint32_t rpos = g_inf.cur_pos + g_inf.cur_rope_pos_off;
    if ((g_inf.cur_rope_pos_off != 0u || g_inf.rope_cached_pos != g_inf.cur_pos) &&
        g_inf.cur_qsa_half > 0u) {
        uint32_t rb = 0u, re = 0u;
        htp_partition_sn_range(g_inf.cur_qsa_half, nw, wid, &rb, &re);
        for (uint32_t i = rb; i < re; ++i) {
            const float ang = (float) rpos * g_inf.rope_inv_freq[i];
            htp_sincosf_pure(ang, &g_inf.sc->rope_sin[i], &g_inf.sc->rope_cos[i]);
        }
        htp_inf_worker_barrier(nw);
    }
    uint32_t pb = 0u, pe = 0u;
    htp_partition_sn_range(g_inf.cur_op_cols, nw, wid, &pb, &pe);
    for (uint32_t idx = pb; idx < pe; ++idx) {
        htp_inf_worker_qsa_prep(wid, idx);
    }
}

void htp_inf_prof_mark(uint32_t slot, uint64_t t0, uint32_t aux_inc) {
    HTP_ASSERT(slot < HTP_PROF_MAX);
    HTP_ASSERT(sizeof(g_inf.prof) == 1024u);
    if (g_inf.prof_en != 0u) {
        g_inf.prof.cyc[slot] += HAP_perf_get_pcycles() - t0;
        g_inf.prof.cnt[slot] += 1u;
        g_inf.prof.aux[slot] += aux_inc;
    }
}

static void htp_inf_prep_xc_for(
    uint32_t wid,
    htp_worker_xcache_t *dst_xc,
    uint32_t sk_b,
    uint32_t sk_e,
    uint32_t scale_dtype,
    const float *x_in,
    const uint8_t *suh,
    float *x_rot_dst,
    uint32_t xc_mode,
    uint32_t do_xc,
    htp_prof_data_t *pf
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && sk_b < sk_e && xc_mode <= 2u);
    HTP_ASSERT(x_in != NULL && suh != NULL && x_rot_dst != NULL);
    const uint64_t tr0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    htp_prepare_x_rot_scales_hvx_range(x_rot_dst, sk_b, sk_e, scale_dtype, x_in, suh);
    htp_prof_add(pf, HTP_PROF_GEMV_X_ROT, HAP_perf_get_pcycles() - tr0, sk_e - sk_b);
    if (do_xc == 0u || dst_xc == NULL) { return; }
    const uint64_t tk0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    for (uint32_t sk = sk_b; sk < sk_e; ++sk) {
        if (xc_mode == 2u) {
            htp_prepare_x_q4lh_sk_hvx(x_rot_dst + sk * 128u, &dst_xc->x_i8[sk][0],
                &dst_xc->x_scale[sk], &dst_xc->x_bias[sk]);
        } else if (xc_mode != 0u) {
            htp_prepare_x_kvecs_i8_sk_pub(x_rot_dst + sk * 128u,
                g_inf.ws->workers[wid].tmp_buf, dst_xc->x_i8[sk],
                &dst_xc->x_scale[sk], &dst_xc->x_bias[sk]);
        } else {
            htp_prepare_x_kvecs_i16_sk_pub(x_rot_dst + sk * 128u,
                g_inf.ws->workers[wid].tmp_buf, dst_xc->x_f32[sk],
                &dst_xc->x_scale[sk], &dst_xc->x_bias[sk]);
        }
    }
    htp_prof_add(pf, HTP_PROF_GEMV_X_KVECS, HAP_perf_get_pcycles() - tk0, sk_e - sk_b);
}

static void htp_inf_finish_epi_norm(uint32_t wid, uint32_t nw, uint32_t vb, uint32_t ve) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && nw >= 1u && nw <= HTP_MAX_WORKERS);
    HTP_ASSERT(g_inf.cur_epi_norm_w != NULL && g_inf.cur_op_cols > 0u);
    htp_inf_worker_barrier(nw);
    float sq = 0.0f;
    for (uint32_t i = 0u; i < nw; ++i) { sq += g_inf.sc->reduce_tmp[i]; }
    const float inv = htp_rsqrtf_pure(sq / (float) g_inf.cur_op_cols + g_inf.cur_rms_eps);
    if (vb < ve) {
        htp_op_rmsnorm_apply_hvx(g_inf.cur_epi_res_dst, g_inf.cur_epi_norm_w,
            vb, ve, inv, g_inf.cur_epi_norm_out);
    }
}

static void htp_inf_worker_exl3(const htp_inf_worker_t *w) {
    HTP_ASSERT(w != NULL && w->worker_id < HTP_MAX_WORKERS);
    HTP_ASSERT(g_inf.cur_tiles != NULL && g_inf.cur_desc.cols_k > 0u);
    const uint32_t wid = w->worker_id;
    const uint32_t u = ((g_inf.cur_req.flags & HTP_INFER_FLAG_UDMA) != 0u) ? 1u : 0u;
    const uint32_t bp = ((g_inf.cur_req.flags & HTP_INFER_FLAG_BYPASS) != 0u) ? 1u : 0u;
    const uint32_t i8 = ((g_inf.cur_req.flags & HTP_INFER_FLAG_INT8) != 0u) ? 1u : 0u;
    const uint32_t ch = ((g_inf.cur_req.flags & HTP_INFER_FLAG_CHAIN8) != 0u) ? 1u : 0u;
    htp_vec_u *cb = (ch != 0u && g_inf.chain_buf != NULL)
        ? (g_inf.chain_buf + (uint64_t) wid * INF_CHAIN_WORKER_VECS) : NULL;
    struct htp_worker_xcache *xc = (g_inf.xcache != NULL) ? &g_inf.xcache[wid] : NULL;
    if (g_inf.cur_fused_out == 0u) {
        if (w->hvx_locked != 0u && w->begin_idx < w->end_idx) {
            const struct htp_gemv_ex_params gp = {
                g_inf.cur_tiles, g_inf.cur_desc.rows_n, g_inf.cur_desc.cols_k,
                g_inf.cur_desc.bits2, g_inf.cur_spoil, u, bp, i8, 1u,
                w->begin_idx, w->end_idx, g_inf.cur_sn_base, g_inf.cur_full_sn, 0u, 0u
            };
            htp_run_sn_range_gemv_ex(g_inf.ws, cb, xc, g_inf.ws->x_rot, g_inf.ws->y_pre, wid, &gp);
        }
        return;
    }
    const uint32_t nw = g_inf.cur_nw, sk_count = g_inf.cur_desc.cols_k / 128u;
    const uint32_t ns = ((g_inf.cur_req.flags & HTP_INFER_FLAG_NO_SHARED_XC) != 0u) ? 1u : 0u;
    const uint32_t shared_xc = (!ns && sk_count <= HTP_XCACHE_MAX_SK && g_inf.xcache) ? 1u : 0u;
    htp_prof_data_t *pf = (wid == 0u) ? g_htp_prof_w0 : NULL;
    uint32_t sk_b = 0u, sk_e = 0u, sn_b = 0u, sn_e = 0u, blk_b = 0u, blk_e = 0u, pre_l = 0u;
    htp_partition_sn_range(g_inf.cur_rows_chunk / 64u, nw, wid, &sn_b, &sn_e);
    if (w->hvx_locked != 0u && sn_b < sn_e && cb != NULL && u != 0u &&
        htp_is_chained_bits2(g_inf.cur_desc.bits2)) {
        htp_prelaunch_gemv_cold_batch(wid, cb, g_inf.cur_tiles, g_inf.cur_full_sn,
            g_inf.cur_sn_base + sn_b, g_inf.cur_desc.cols_k, g_inf.cur_desc.bits2, bp);
        pre_l = 1u;
    }
    htp_partition_sn_range(sk_count, nw, wid, &sk_b, &sk_e);
    if (w->hvx_locked != 0u && sk_b < sk_e) {
        const uint32_t xcm = (g_inf.cur_desc.bits2 == HTP_BITS2_Q4LH) ? 2u : i8;
        htp_inf_prep_xc_for(wid, &g_inf.xcache[0], sk_b, sk_e, g_inf.cur_desc.scale_dtype,
            g_inf.cur_x_in, g_inf.cur_suh, g_inf.ws->x_rot, xcm, shared_xc, pf);
    }
    const uint64_t tb1 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_worker_barrier(nw);
    htp_prof_add(pf, HTP_PROF_GEMV_BAR1, HAP_perf_get_pcycles() - tb1, 1u);
    if (w->hvx_locked != 0u && sn_b < sn_e) {
        const struct htp_gemv_ex_params gp = {
            g_inf.cur_tiles, g_inf.cur_desc.rows_n, g_inf.cur_desc.cols_k,
            g_inf.cur_desc.bits2, g_inf.cur_spoil, u, bp, i8, 1u,
            g_inf.cur_sn_base + sn_b, g_inf.cur_sn_base + sn_e,
            g_inf.cur_sn_base, g_inf.cur_full_sn, shared_xc, pre_l
        };
        htp_run_sn_range_gemv_ex(g_inf.ws, cb, (shared_xc != 0u) ? &g_inf.xcache[0] : xc,
            g_inf.ws->x_rot, g_inf.ws->y_pre, wid, &gp);
    }
    const uint64_t tb2 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_worker_barrier(nw);
    htp_prof_add(pf, HTP_PROF_GEMV_BAR2, HAP_perf_get_pcycles() - tb2, 1u);
    htp_partition_sn_range(g_inf.cur_rows_chunk / 128u, nw, wid, &blk_b, &blk_e);
    if (w->hvx_locked != 0u && blk_b < blk_e) {
        const uint64_t tf0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
        htp_finish_output_scales_hvx_range(g_inf.ws->y_pre, blk_b, blk_e,
            g_inf.cur_desc.scale_dtype, g_inf.cur_svh, g_inf.cur_y_out);
        htp_prof_add(pf, HTP_PROF_GEMV_OUT_FWHT, HAP_perf_get_pcycles() - tf0, blk_e - blk_b);
    }
    if (g_inf.cur_epi_norm_w != NULL) {
        g_inf.sc->reduce_tmp[wid] = (w->hvx_locked != 0u && blk_b < blk_e)
            ? htp_op_vec_add_sq_hvx(g_inf.cur_epi_res_dst, g_inf.cur_y_out,
                  blk_b * 4u, blk_e * 4u, &g_inf.ws->workers[wid].tmp_buf[0]) : 0.0f;
        htp_inf_finish_epi_norm(wid, nw, blk_b * 4u, blk_e * 4u);
    }
}

static void htp_inf_shared_stage_eval(
    uint32_t wid,
    uint32_t nw,
    htp_vec_u *cb,
    const htp_exl3_desc_t *d,
    const uint8_t *base,
    float *y_out,
    uint32_t sn_b,
    uint32_t sn_e,
    uint32_t pre_l,
    htp_prof_data_t *pf
) {
    HTP_ASSERT(d != NULL && base != NULL && y_out != NULL);
    HTP_ASSERT(wid < HTP_MAX_WORKERS && (d->rows_n % 128u) == 0u);
    const uint32_t u = ((g_inf.cur_req.flags & HTP_INFER_FLAG_UDMA) != 0u) ? 1u : 0u;
    const uint32_t bp = ((g_inf.cur_req.flags & HTP_INFER_FLAG_BYPASS) != 0u) ? 1u : 0u;
    const uint32_t i8 = ((g_inf.cur_req.flags & HTP_INFER_FLAG_INT8) != 0u) ? 1u : 0u;
    if (sn_b < sn_e) {
        const struct htp_gemv_ex_params gp = {
            base + d->weights_off, d->rows_n, d->cols_k, d->bits2, 0u, u, bp, i8, 1u,
            sn_b, sn_e, 0u, d->rows_n / 64u, 1u, pre_l
        };
        htp_run_sn_range_gemv_ex(g_inf.ws, cb, &g_inf.xcache[0], g_inf.ws->x_rot,
            g_inf.ws->y_pre, wid, &gp);
    }
    const uint64_t tb2 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_worker_barrier(nw);
    htp_prof_add(pf, HTP_PROF_GEMV_BAR2, HAP_perf_get_pcycles() - tb2, 1u);
    uint32_t blk_b = 0u, blk_e = 0u;
    htp_partition_sn_range(d->rows_n / 128u, nw, wid, &blk_b, &blk_e);
    if (blk_b < blk_e) {
        const uint64_t tf0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
        htp_finish_output_scales_hvx_range(g_inf.ws->y_pre, blk_b, blk_e,
            d->scale_dtype, base + d->svh_off, y_out);
        htp_prof_add(pf, HTP_PROF_GEMV_OUT_FWHT, HAP_perf_get_pcycles() - tf0, blk_e - blk_b);
    }
}

static void htp_inf_shared_prep_and_bar(
    uint32_t wid,
    uint32_t nw,
    htp_vec_u *cb,
    const htp_exl3_desc_t *d,
    const uint8_t *base,
    const float *x_in,
    uint32_t sn_b,
    uint32_t sn_e,
    uint32_t *pre_out,
    uint32_t silu_b,
    uint32_t silu_e,
    htp_prof_data_t *pf
) {
    HTP_ASSERT(d != NULL && base != NULL && x_in != NULL && pre_out != NULL);
    HTP_ASSERT(wid < HTP_MAX_WORKERS && (d->cols_k % 128u) == 0u);
    const uint32_t u = ((g_inf.cur_req.flags & HTP_INFER_FLAG_UDMA) != 0u) ? 1u : 0u;
    const uint32_t bp = ((g_inf.cur_req.flags & HTP_INFER_FLAG_BYPASS) != 0u) ? 1u : 0u;
    const uint32_t i8 = ((g_inf.cur_req.flags & HTP_INFER_FLAG_INT8) != 0u) ? 1u : 0u;
    uint32_t pre_l = 0u, sk_b = 0u, sk_e = 0u;
    if (sn_b < sn_e && cb != NULL && u != 0u && htp_is_chained_bits2(d->bits2)) {
        htp_prelaunch_gemv_cold_batch(wid, cb, base + d->weights_off, d->rows_n / 64u, sn_b,
            d->cols_k, d->bits2, bp);
        pre_l = 1u;
    }
    if (silu_b < silu_e) {
        htp_op_silu_mul_hvx(g_inf.sc->exp_gate, g_inf.sc->exp_up, silu_b * 4u, silu_e * 4u);
    }
    htp_partition_sn_range(d->cols_k / 128u, nw, wid, &sk_b, &sk_e);
    if (sk_b < sk_e) {
        const uint32_t xcm = (d->bits2 == HTP_BITS2_Q4LH) ? 2u : i8;
        htp_inf_prep_xc_for(wid, &g_inf.xcache[0], sk_b, sk_e, d->scale_dtype,
            x_in, base + d->suh_off, g_inf.ws->x_rot, xcm, 1u, pf);
    }
    const uint64_t tb1 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_worker_barrier(nw);
    htp_prof_add(pf, HTP_PROF_GEMV_BAR1, HAP_perf_get_pcycles() - tb1, 1u);
    *pre_out = pre_l;
}

static void htp_inf_worker_shared_expert(const htp_inf_worker_t *w) {
    HTP_ASSERT(w != NULL && w->worker_id < HTP_MAX_WORKERS && g_inf.cur_layer != NULL);
    HTP_ASSERT(g_inf.cur_exp_base != NULL && w->hvx_locked != 0u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw;
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const uint8_t *base = g_inf.cur_exp_base;
    const uint32_t ch = ((g_inf.cur_req.flags & HTP_INFER_FLAG_CHAIN8) != 0u) ? 1u : 0u;
    htp_vec_u *cb = (ch != 0u && g_inf.chain_buf != NULL)
        ? (g_inf.chain_buf + (uint64_t) wid * INF_CHAIN_WORKER_VECS) : NULL;
    htp_prof_data_t *pf = (wid == 0u) ? g_htp_prof_w0 : NULL;
    uint32_t sn_i_b = 0u, sn_i_e = 0u, sn_h_b = 0u, sn_h_e = 0u;
    uint32_t blk_i_b = 0u, blk_i_e = 0u, pre = 0u;
    htp_partition_sn_range(g_inf.cfg.shared_inter / 64u, nw, wid, &sn_i_b, &sn_i_e);
    htp_partition_sn_range(g_inf.cfg.shared_inter / 128u, nw, wid, &blk_i_b, &blk_i_e);
    htp_partition_sn_range(g_inf.cfg.hidden_size / 64u, nw, wid, &sn_h_b, &sn_h_e);
    htp_inf_shared_prep_and_bar(wid, nw, cb, &ld->shared_gate, base, g_inf.sc->x_norm,
        sn_i_b, sn_i_e, &pre, 0u, 0u, pf);
    htp_inf_shared_stage_eval(wid, nw, cb, &ld->shared_gate, base, g_inf.sc->exp_gate,
        sn_i_b, sn_i_e, pre, pf);
    htp_inf_shared_prep_and_bar(wid, nw, cb, &ld->shared_up, base, g_inf.sc->x_norm,
        sn_i_b, sn_i_e, &pre, 0u, 0u, pf);
    htp_inf_shared_stage_eval(wid, nw, cb, &ld->shared_up, base, g_inf.sc->exp_up,
        sn_i_b, sn_i_e, pre, pf);
    htp_inf_shared_prep_and_bar(wid, nw, cb, &ld->shared_down, base, g_inf.sc->exp_gate,
        sn_h_b, sn_h_e, &pre, blk_i_b, blk_i_e, pf);
    htp_inf_shared_stage_eval(wid, nw, cb, &ld->shared_down, base, g_inf.sc->exp_out,
        sn_h_b, sn_h_e, pre, pf);
}

static void htp_inf_worker_moe_proj(
    uint32_t wid,
    htp_vec_u *cb,
    htp_worker_xcache_t *xc,
    htp_moe_worker_scratch_t *mw,
    const htp_exl3_desc_t *d,
    const uint8_t *base,
    const float *x_in,
    float *y_out,
    uint32_t pre_launched
) {
    HTP_ASSERT(d != NULL && base != NULL && x_in != NULL && y_out != NULL);
    HTP_ASSERT(wid < HTP_MAX_WORKERS);
    const uint32_t u = ((g_inf.cur_req.flags & HTP_INFER_FLAG_UDMA) != 0u) ? 1u : 0u;
    const uint32_t bp = ((g_inf.cur_req.flags & HTP_INFER_FLAG_BYPASS) != 0u) ? 1u : 0u;
    const uint32_t i8 = ((g_inf.cur_req.flags & HTP_INFER_FLAG_INT8) != 0u) ? 1u : 0u;
    const uint32_t sk_cnt = d->cols_k / 128u;
    if (pre_launched == 0u && cb != NULL && u != 0u && htp_is_chained_bits2(d->bits2)) {
        htp_prelaunch_gemv_cold_batch(wid, cb, base + d->weights_off, d->rows_n / 64u, 0u,
            d->cols_k, d->bits2, bp);
        pre_launched = 1u;
    }
    const uint32_t do_xc = (xc != NULL && sk_cnt <= HTP_XCACHE_MAX_SK) ? 1u : 0u;
    const uint32_t xcm = (d->bits2 == HTP_BITS2_Q4LH) ? 2u : i8;
    htp_inf_prep_xc_for(wid, xc, 0u, sk_cnt, d->scale_dtype, x_in, base + d->suh_off,
        mw->x_rot, xcm, do_xc, NULL);
    const struct htp_gemv_ex_params gp = {
        base + d->weights_off, d->rows_n, d->cols_k, d->bits2, 0u, u, bp,
        i8, 1u, 0u, d->rows_n / 64u, 0u, d->rows_n / 64u, do_xc, pre_launched
    };
    htp_run_sn_range_gemv_ex(g_inf.ws, cb, xc, mw->x_rot, mw->y_pre, wid, &gp);
    if ((d->rows_n % 128u) == 0u) {
        htp_finish_output_scales_hvx_range(
            mw->y_pre, 0u, d->rows_n / 128u, d->scale_dtype, base + d->svh_off, y_out
        );
    } else {
        htp_finish_output_scales(mw->y_pre, d->rows_n, d->scale_dtype, base + d->svh_off, y_out);
    }
}

static void htp_inf_moe_run_expert(
    uint32_t wid,
    htp_vec_u *cb,
    htp_worker_xcache_t *xc,
    htp_moe_worker_scratch_t *mw,
    uint32_t k,
    uint64_t su_u,
    uint64_t sv_u,
    uint64_t su_d,
    uint64_t sv_d,
    htp_prof_data_t *pf
) {
    HTP_ASSERT(mw != NULL && g_inf.cur_layer != NULL && g_inf.cur_exp_base != NULL);
    HTP_ASSERT(wid < HTP_MAX_WORKERS && k < g_inf.cfg.top_k);
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const uint32_t hidden = g_inf.cfg.hidden_size, inter = g_inf.cfg.moe_inter;
    const uint32_t u = ((g_inf.cur_req.flags & HTP_INFER_FLAG_UDMA) != 0u) ? 1u : 0u;
    const uint32_t bp = ((g_inf.cur_req.flags & HTP_INFER_FLAG_BYPASS) != 0u) ? 1u : 0u;
    const uint8_t *base = g_inf.cur_exp_base;
    const uint64_t eo = ld->expert_base_off +
        (uint64_t) g_inf.sc->topk_idx[k] * ld->expert_stride_bytes;
    const struct htp_exl3_desc eg = {ld->expert_slab_idx, inter, hidden, ld->expert_bits2,
        ld->expert_scale_dtype, 0u, eo + ld->expert_gate_rel,
        eo + ld->expert_gate_rel + su_u, eo + ld->expert_gate_rel + sv_u};
    const struct htp_exl3_desc eu = {ld->expert_slab_idx, inter, hidden, ld->expert_bits2,
        ld->expert_scale_dtype, 0u, eo + ld->expert_up_rel,
        eo + ld->expert_up_rel + su_u, eo + ld->expert_up_rel + sv_u};
    const struct htp_exl3_desc ed = {ld->expert_slab_idx, hidden, inter, ld->expert_bits2,
        ld->expert_scale_dtype, 0u, eo + ld->expert_down_rel,
        eo + ld->expert_down_rel + su_d, eo + ld->expert_down_rel + sv_d};
    const uint64_t t0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_worker_moe_proj(wid, cb, xc, mw, &eg, base, g_inf.sc->x_norm, mw->exp_gate, 0u);
    htp_prof_add(pf, HTP_PROF_MOE_GATE_PROJ, HAP_perf_get_pcycles() - t0, 1u);
    const uint64_t t1 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_worker_moe_proj(wid, cb, xc, mw, &eu, base, g_inf.sc->x_norm, mw->exp_up, 0u);
    htp_prof_add(pf, HTP_PROF_MOE_UP_PROJ, HAP_perf_get_pcycles() - t1, 1u);
    uint32_t pre_ed = 0u;
    if (cb != NULL && u != 0u && htp_is_chained_bits2(ed.bits2)) {
        htp_prelaunch_gemv_cold_batch(wid, cb, base + ed.weights_off, ed.rows_n / 64u, 0u,
            ed.cols_k, ed.bits2, bp);
        pre_ed = 1u;
    }
    const uint64_t t2 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    htp_op_silu_mul_hvx(mw->exp_gate, mw->exp_up, 0u, inter / 32u);
    htp_prof_add(pf, HTP_PROF_MOE_SILU, HAP_perf_get_pcycles() - t2, 1u);
    const uint64_t t3 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_worker_moe_proj(wid, cb, xc, mw, &ed, base, mw->exp_gate, mw->exp_out, pre_ed);
    htp_prof_add(pf, HTP_PROF_MOE_DOWN_PROJ, HAP_perf_get_pcycles() - t3, 1u);
    const uint64_t t4 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    htp_op_axpy_hvx(mw->moe_part, mw->exp_out, g_inf.sc->topk_w[k], 0u, hidden / 32u);
    htp_prof_add(pf, HTP_PROF_MOE_AXPY, HAP_perf_get_pcycles() - t4, 1u);
}

static void htp_inf_worker_moe(const htp_inf_worker_t *w) {
    HTP_ASSERT(w != NULL && w->worker_id < HTP_MAX_WORKERS && g_inf.cur_exp_base != NULL);
    HTP_ASSERT(g_inf.cur_layer != NULL && w->hvx_locked != 0u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw;
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const uint32_t hidden = g_inf.cfg.hidden_size, inter = g_inf.cfg.moe_inter;
    const uint32_t ch = ((g_inf.cur_req.flags & HTP_INFER_FLAG_CHAIN8) != 0u) ? 1u : 0u;
    htp_vec_u *cb = (ch != 0u && g_inf.chain_buf != NULL)
        ? (g_inf.chain_buf + (uint64_t) wid * INF_CHAIN_WORKER_VECS) : NULL;
    struct htp_worker_xcache *xc = (g_inf.xcache != NULL) ? &g_inf.xcache[wid] : NULL;
    struct htp_moe_worker_scratch *mw = &g_inf.sc->moe_w[wid];
    htp_prof_data_t *pf = (wid == 0u) ? g_htp_prof_w0 : NULL;
    uint32_t ek_b = 0u, ek_e = 0u, vb = 0u, ve = 0u;
    htp_partition_sn_range(g_inf.cfg.top_k, nw, wid, &ek_b, &ek_e);
    if (ek_b < ek_e) {
        htp_op_zero_vecs_hvx(mw->moe_part, 0u, hidden / 32u);
        uint64_t wb = 0ULL, su_u = 0ULL, sv_u = 0ULL, su_d = 0ULL, sv_d = 0ULL, tot = 0ULL;
        htp_exl3_tensor_suboffsets(inter, hidden, ld->expert_bits2,
            ld->expert_scale_dtype, &wb, &su_u, &sv_u, &tot);
        htp_exl3_tensor_suboffsets(hidden, inter, ld->expert_bits2,
            ld->expert_scale_dtype, &wb, &su_d, &sv_d, &tot);
        for (uint32_t k = ek_b; k < ek_e; ++k) {
            htp_inf_moe_run_expert(wid, cb, xc, mw, k, su_u, sv_u, su_d, sv_d, pf);
        }
    }
    const uint64_t tb0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_worker_barrier(nw);
    const float *parts[HTP_MAX_WORKERS];
    for (uint32_t wi = 0u; wi < g_inf.cur_active_ew; ++wi) {
        parts[wi] = g_inf.sc->moe_w[wi].moe_part;
    }
    htp_partition_sn_range(hidden / 32u, nw, wid, &vb, &ve);
    float sq = 0.0f;
    if (vb < ve) {
        float *dst = (g_inf.cfg.hc_mult > 1u) ? g_inf.sc->moe_acc : g_inf.sc->x_cur;
        sq = htp_op_moe_reduce_sq_hvx(dst, g_inf.sc->exp_out,
            parts, g_inf.cur_active_ew, vb, ve, &g_inf.ws->workers[wid].tmp_buf[0]);
    }
    if (g_inf.cur_epi_norm_w != NULL) {
        g_inf.sc->reduce_tmp[wid] = sq;
        htp_inf_finish_epi_norm(wid, nw, vb, ve);
    }
    htp_prof_add(pf, HTP_PROF_MOE_BAR_REDUCE, HAP_perf_get_pcycles() - tb0, 1u);
}

static void htp_inf_worker_rmsnorm(const htp_inf_worker_t *w) {
    HTP_ASSERT(w != NULL && w->worker_id < HTP_MAX_WORKERS);
    HTP_ASSERT(g_inf.cur_op_cols >= 32u && (g_inf.cur_op_cols % 32u) == 0u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw;
    g_inf.sc->reduce_tmp[wid] = htp_op_rmsnorm_sq_hvx(
        g_inf.cur_vec_a, w->begin_idx, w->end_idx, &g_inf.ws->workers[wid].tmp_buf[0]
    );
    htp_inf_worker_barrier(nw);
    float sq = 0.0f;
    for (uint32_t i = 0u; i < nw; ++i) { sq += g_inf.sc->reduce_tmp[i]; }
    const float inv = htp_rsqrtf_pure(sq / (float) g_inf.cur_op_cols + g_inf.cur_rms_eps);
    htp_op_rmsnorm_apply_hvx(g_inf.cur_vec_a, g_inf.cur_vec_b,
        w->begin_idx, w->end_idx, inv, g_inf.cur_vec_out);
}

static void htp_inf_worker_lm_head_greedy(const htp_inf_worker_t *w) {
    HTP_ASSERT(w != NULL && w->worker_id < HTP_MAX_WORKERS && g_inf.xcache != NULL);
    HTP_ASSERT(g_inf.cur_tiles != NULL && (g_inf.cur_desc.rows_n % 128u) == 0u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw;
    const uint32_t u = ((g_inf.cur_req.flags & HTP_INFER_FLAG_UDMA) != 0u) ? 1u : 0u;
    const uint32_t bp = ((g_inf.cur_req.flags & HTP_INFER_FLAG_BYPASS) != 0u) ? 1u : 0u;
    const uint32_t i8 = ((g_inf.cur_req.flags & HTP_INFER_FLAG_INT8) != 0u) ? 1u : 0u;
    const uint32_t ch = ((g_inf.cur_req.flags & HTP_INFER_FLAG_CHAIN8) != 0u) ? 1u : 0u;
    htp_vec_u *cb = (ch != 0u && g_inf.chain_buf != NULL)
        ? (g_inf.chain_buf + (uint64_t) wid * INF_CHAIN_WORKER_VECS) : NULL;
    htp_prof_data_t *pf = (wid == 0u) ? g_htp_prof_w0 : NULL;
    uint32_t sk_b = 0u, sk_e = 0u, blk_b = 0u, blk_e = 0u, pre0 = 0u;
    htp_partition_sn_range(g_inf.cur_desc.rows_n / 128u, nw, wid, &blk_b, &blk_e);
    if (w->hvx_locked != 0u && blk_b < blk_e && cb != NULL && u != 0u &&
        htp_is_chained_bits2(g_inf.cur_desc.bits2)) {
        htp_prelaunch_gemv_cold_batch(wid, cb, g_inf.cur_tiles, g_inf.cur_desc.rows_n / 64u,
            blk_b * 2u, g_inf.cur_desc.cols_k, g_inf.cur_desc.bits2, bp);
        pre0 = 1u;
    }
    htp_partition_sn_range(g_inf.cur_desc.cols_k / 128u, nw, wid, &sk_b, &sk_e);
    if (w->hvx_locked != 0u && sk_b < sk_e) {
        const uint32_t xcm = (g_inf.cur_desc.bits2 == HTP_BITS2_Q4LH) ? 2u : i8;
        htp_inf_prep_xc_for(wid, &g_inf.xcache[0], sk_b, sk_e, g_inf.cur_desc.scale_dtype,
            g_inf.cur_x_in, g_inf.cur_suh, g_inf.ws->x_rot, xcm, 1u, pf);
    }
    const uint64_t tb1 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_worker_barrier(nw);
    htp_prof_add(pf, HTP_PROF_GEMV_BAR1, HAP_perf_get_pcycles() - tb1, 1u);
    const uint64_t szb = htp_inf_scale_bytes(g_inf.cur_desc.scale_dtype);
    const uint32_t full_sn = g_inf.cur_desc.rows_n / 64u;
    float best_v = -1e38f;
    uint32_t best_t = 0xFFFFFFFFu;
    for (uint32_t b = blk_b; b < blk_e; b += 4u) {
        const uint32_t tb = (blk_e - b >= 4u) ? 4u : (blk_e - b), sn0 = b * 2u;
        float *y_pre_w = g_inf.ws->y_pre + wid * 512u, *y_out_w = g_inf_logits_l1 + wid * 512u;
        const struct htp_gemv_ex_params gp = {
            g_inf.cur_tiles, tb * 128u, g_inf.cur_desc.cols_k, g_inf.cur_desc.bits2, 0u, u, bp,
            i8, 1u, sn0, sn0 + tb * 2u, sn0, full_sn, 1u, (b == blk_b) ? pre0 : 0u
        };
        htp_run_sn_range_gemv_ex(g_inf.ws, cb, &g_inf.xcache[0],
            g_inf.ws->x_rot, y_pre_w, wid, &gp);
        const uint64_t tf0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
        htp_finish_output_scales_hvx_range(y_pre_w, 0u, tb, g_inf.cur_desc.scale_dtype,
            g_inf.cur_svh + (uint64_t) sn0 * 64ULL * szb, y_out_w);
        htp_prof_add(pf, HTP_PROF_GEMV_OUT_FWHT, HAP_perf_get_pcycles() - tf0, tb);
        float lv = -1e38f;
        uint32_t lt = 0u;
        htp_op_argmax_range_hvx(y_out_w, 0u, (tb * 128u) / 32u, sn0 * 64u,
            &g_inf.ws->workers[wid].tmp_buf[0], &lv, &lt);
        if (lv > best_v || (lv == best_v && lt < best_t)) { best_v = lv; best_t = lt; }
    }
    g_inf.sc->reduce_tmp[wid] = best_v;
    g_inf.sc->arg_tok[wid] = best_t;
}

static void htp_inf_worker_hc_mix_i8(const htp_inf_worker_t *w, uint32_t u, uint32_t bp) {
    HTP_ASSERT(w != NULL && g_inf.cur_hc_desc != NULL && g_inf.cur_hc_base != NULL);
    HTP_ASSERT(g_inf.cur_nw >= 1u && g_inf.cur_vec_out != NULL);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw;
    const uint32_t hcm = g_inf.cfg.hc_mult, h = g_inf.cfg.hidden_size, lr = g_inf.cfg.hc_lowrank;
    const uint32_t hc_dim = hcm * h, fused_inj = g_inf.cur_hc_fused_inj;
    const float eps = g_inf.cur_rms_eps, inv_hc = 1.0f / (float) hcm;
    const htp_hc_desc_t *hc = g_inf.cur_hc_desc;
    const uint8_t *base = g_inf.cur_hc_base;
    const float *nw_p = (const float *) (base + hc->norm_off);
    int8_t *xi8 = (int8_t *) g_inf.sc->f16_x_tmp;
    htp_prof_data_t *pf = (wid == 0u) ? g_htp_prof_w0 : NULL;
    uint64_t tp = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    for (uint32_t s = wid; s < hcm; s += nw) {
        g_inf.sc->reduce_tmp[s] = htp_op_hc_apply_rmsnorm_i8_1w_hvx(
            g_inf.sc->x_streams + s * h, g_inf.cur_hc_pending_y, g_inf.sc->hc_post[s],
            nw_p + s * h, h, eps, g_inf.sc->hc_normed + s * h, xi8 + s * h,
            &g_inf.ws->workers[wid].tmp_buf[0]);
    }
    htp_inf_worker_barrier(nw);
    htp_prof_add(pf, HTP_PROF_HC_NORM, HAP_perf_get_pcycles() - tp, 1u);
    tp = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    const uint32_t d_rows = lr + ((fused_inj != 0u) ? hcm : 0u);
    uint32_t b = 0u, e = 0u;
    htp_partition_sn_range(d_rows, nw, wid, &b, &e);
    if (b < e) {
        const float *w_sc = (const float *) (base + hc->down_off + (uint64_t) d_rows * hc_dim);
        htp_op_i8_gemv_4stream_rows_hvx(wid, &g_inf.stage[wid],
            (const int8_t *) (base + hc->down_off), w_sc, xi8, g_inf.sc->reduce_tmp,
            b, e, u, bp, g_inf.sc->hc_t);
    }
    htp_inf_worker_barrier(nw);
    if (wid == 0u) {
        if (fused_inj != 0u) {
            for (uint32_t s = 0u; s < hcm; ++s) {
                g_inf.sc->hc_post[s] =
                    2.0f * htp_sigmoidf_pure(g_inf.sc->hc_t[lr + s] * inv_hc);
            }
        }
        g_inf.sc->reduce_tmp[4] = htp_op_scale_silu_to_i8_hvx(
            g_inf.sc->hc_t, inv_hc, lr, xi8);
    }
    htp_inf_worker_barrier(nw);
    htp_prof_add(pf, HTP_PROF_HC_DOWN, HAP_perf_get_pcycles() - tp, 1u);
    tp = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    htp_partition_sn_range(hc_dim, nw, wid, &b, &e);
    if (b < e) {
        const float *up_sc = (const float *) (base + hc->up_off + (uint64_t) hc_dim * lr);
        htp_op_i8_gemv_k256_rows_hvx(wid, &g_inf.stage[wid],
            (const int8_t *) (base + hc->up_off), up_sc, xi8, g_inf.sc->reduce_tmp[4],
            b, e, u, bp, g_inf.sc->hc_w);
    }
    htp_inf_worker_barrier(nw);
    htp_prof_add(pf, HTP_PROF_HC_UP, HAP_perf_get_pcycles() - tp, 1u);
    tp = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    htp_partition_sn_range(h / 32u, nw, wid, &b, &e);
    if (b < e) {
        htp_op_hc_combine_hvx(g_inf.sc->hc_normed, g_inf.sc->hc_w, hcm, h, b, e,
            g_inf.cur_vec_out);
    }
    htp_prof_add(pf, HTP_PROF_HC_COMB_INJ, HAP_perf_get_pcycles() - tp, 1u);
}

static void htp_inf_worker_hc_mix(
    const htp_inf_worker_t *w,
    uint32_t u,
    uint32_t bp
) {
    HTP_ASSERT(w != NULL && g_inf.cur_hc_desc != NULL && g_inf.cur_hc_base != NULL);
    HTP_ASSERT(g_inf.cur_nw >= 1u && g_inf.cur_vec_out != NULL);
    const uint32_t hcm = g_inf.cfg.hc_mult, h = g_inf.cfg.hidden_size, lr = g_inf.cfg.hc_lowrank;
    if ((g_inf.cfg.flags & HTP_MODEL_FLAG_HC_INT8) != 0u &&
        h == 2048u && hcm == 4u && lr == 256u) {
        htp_inf_worker_hc_mix_i8(w, u, bp);
        return;
    }
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw;
    const uint32_t hc_dim = hcm * h, fused_inj = g_inf.cur_hc_fused_inj;
    const float eps = g_inf.cur_rms_eps, inv_hc = 1.0f / (float) hcm;
    const htp_hc_desc_t *hc = g_inf.cur_hc_desc;
    const uint8_t *base = g_inf.cur_hc_base;
    const float *nw_p = (const float *) (base + hc->norm_off);
    htp_prof_data_t *pf = (wid == 0u) ? g_htp_prof_w0 : NULL;
    uint64_t tp = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    for (uint32_t s = wid; s < hcm; s += nw) {
        htp_op_hc_apply_rmsnorm_f16_1w_hvx(g_inf.sc->x_streams + s * h, g_inf.cur_hc_pending_y,
            g_inf.sc->hc_post[s], nw_p + s * h, h, eps, g_inf.sc->hc_normed + s * h,
            g_inf.sc->f16_x_tmp + s * h, &g_inf.ws->workers[wid].tmp_buf[0]);
    }
    htp_inf_worker_barrier(nw);
    htp_prof_add(pf, HTP_PROF_HC_NORM, HAP_perf_get_pcycles() - tp, 1u);
    tp = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    uint32_t b = 0u, e = 0u;
    htp_partition_sn_range(lr + ((fused_inj != 0u) ? hcm : 0u), nw, wid, &b, &e);
    if (b < e) {
        htp_op_f16_gemv_rows_hvx(wid, &g_inf.stage[wid],
            (const uint16_t *) (base + hc->down_off), g_inf.sc->f16_x_tmp,
            hc_dim, b, e, u, bp, g_inf.sc->hc_t);
    }
    htp_inf_worker_barrier(nw);
    if (wid == 0u) {
        if (fused_inj != 0u) {
            for (uint32_t s = 0u; s < hcm; ++s) {
                g_inf.sc->hc_post[s] =
                    2.0f * htp_sigmoidf_pure(g_inf.sc->hc_t[lr + s] * inv_hc);
            }
        }
        htp_op_scale_silu_to_f16_hvx(g_inf.sc->hc_t, inv_hc, lr, g_inf.sc->f16_x_tmp);
    }
    htp_inf_worker_barrier(nw);
    htp_prof_add(pf, HTP_PROF_HC_DOWN, HAP_perf_get_pcycles() - tp, 1u);
    tp = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    htp_partition_sn_range(hc_dim, nw, wid, &b, &e);
    if (b < e) {
        htp_op_f16_gemv_rows_hvx(wid, &g_inf.stage[wid],
            (const uint16_t *) (base + hc->up_off), g_inf.sc->f16_x_tmp,
            lr, b, e, u, bp, g_inf.sc->hc_w);
    }
    htp_inf_worker_barrier(nw);
    htp_prof_add(pf, HTP_PROF_HC_UP, HAP_perf_get_pcycles() - tp, 1u);
    tp = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    htp_partition_sn_range(h / 32u, nw, wid, &b, &e);
    if (b < e) {
        htp_op_hc_combine_hvx(g_inf.sc->hc_normed, g_inf.sc->hc_w, hcm, h, b, e,
            g_inf.cur_vec_out);
    }
    htp_prof_add(pf, HTP_PROF_HC_COMB_INJ, HAP_perf_get_pcycles() - tp, 1u);
}

static void htp_inf_worker_ple_gate(const htp_inf_worker_t *w) {
    HTP_ASSERT(w != NULL && w->worker_id < HTP_MAX_WORKERS && g_inf.cur_vec_a != NULL);
    const uint32_t wid = w->worker_id, h = g_inf.cfg.hidden_size;
    const uint8_t *base = (const uint8_t *) g_inf.cur_vec_a;
    const struct htp_ple_desc *ple = &g_inf.cfg.ple;
    const float eps = g_inf.cur_rms_eps, gscale = g_inf.cur_scale_alpha;
    htp_vec_u *tmp = &g_inf.ws->workers[wid].tmp_buf[0];
    for (uint32_t s = w->begin_idx; s < w->end_idx; ++s) {
        htp_op_rmsnorm_1w_hvx(g_inf.sc->proj_buf + s * h,
            (const float *) (base + ple->norm_key_off) + s * h,
            h, eps, g_inf.sc->hc_w + s * h, tmp);
        htp_op_rmsnorm_1w_hvx(g_inf.sc->x_streams + s * h,
            (const float *) (base + ple->norm_query_off) + s * h,
            h, eps, g_inf.sc->hc_normed + s * h, tmp);
        htp_op_ple_gate_stream_hvx(g_inf.sc->hc_normed + s * h, g_inf.sc->hc_w + s * h,
            g_inf.sc->ple_val, h, gscale, g_inf.sc->proj_buf + s * h, tmp);
        if (ple->conv_kernel == 4u) {
            htp_op_rmsnorm_1w_hvx(g_inf.sc->proj_buf + s * h,
                (const float *) (base + ple->norm_conv_off) + s * h,
                h, eps, g_inf.sc->hc_normed + s * h, tmp);
        }
    }
}

static void htp_inf_worker_hc_norm(const htp_inf_worker_t *w) {
    HTP_ASSERT(w != NULL && w->worker_id < HTP_MAX_WORKERS && g_inf.cur_vec_a != NULL);
    const uint32_t wid = w->worker_id, h = g_inf.cfg.hidden_size;
    const uint32_t fp16_d = ((g_inf.cfg.flags & HTP_MODEL_FLAG_FP16_DENSE) != 0u &&
        (h % 64u) == 0u) ? 1u : 0u;
    for (uint32_t s = w->begin_idx; s < w->end_idx; ++s) {
        float *dst = g_inf.sc->hc_normed + s * h;
        htp_op_rmsnorm_1w_hvx(g_inf.sc->x_streams + s * h, g_inf.cur_vec_a + s * h,
            h, g_inf.cur_rms_eps, dst, &g_inf.ws->workers[wid].tmp_buf[0]);
        if (fp16_d != 0u) {
            htp_op_f32_to_f16_hvx(dst, g_inf.sc->f16_x_tmp + s * h, 0u, h / 64u);
        }
    }
    HTP_ASSERT(h > 0u);
}

static void htp_inf_exec_worker_ext(const htp_inf_worker_t *w, uint32_t u, uint32_t bp) {
    HTP_ASSERT(w != NULL && w->worker_id < HTP_MAX_WORKERS && w->begin_idx < w->end_idx);
    HTP_ASSERT(g_inf.cur_vec_out != NULL || w->job_kind == INF_JOB_QSA_HEADS ||
        w->job_kind == INF_JOB_LM_HEAD_GREEDY || w->job_kind == INF_JOB_IDX_SCORE);
    const uint32_t wid = w->worker_id;
    if (w->job_kind == INF_JOB_F16_GEMV) {
        htp_op_f16_gemv_rows_hvx(wid, &g_inf.stage[wid], (const uint16_t *) g_inf.cur_vec_a,
            (const uint16_t *) g_inf.cur_vec_b, g_inf.cur_op_cols,
            w->begin_idx, w->end_idx, u, bp, g_inf.cur_vec_out);
        return;
    }
    if (w->job_kind == INF_JOB_HC_NORM) { htp_inf_worker_hc_norm(w); return; }
    if (w->job_kind == INF_JOB_HC_SILU_F16) {
        htp_op_scale_silu_to_f16_hvx(g_inf.sc->hc_t, g_inf.cur_scale_alpha,
            g_inf.cur_op_cols, (uint16_t *) g_inf.cur_vec_out);
        return;
    }
    if (w->job_kind == INF_JOB_LM_HEAD_GREEDY) { htp_inf_worker_lm_head_greedy(w); return; }
    if (w->job_kind == INF_JOB_HC_MIX) { htp_inf_worker_hc_mix(w, u, bp); return; }
    if (w->job_kind == INF_JOB_PLE_GATE) { htp_inf_worker_ple_gate(w); return; }
    if (w->job_kind == INF_JOB_F32_TO_F16) {
        htp_op_f32_to_f16_hvx(g_inf.cur_vec_a, (uint16_t *) g_inf.cur_vec_out,
            w->begin_idx, w->end_idx);
        return;
    }
    if (w->job_kind == INF_JOB_HC_COMBINE) {
        htp_op_hc_combine_hvx(g_inf.cur_hc_normed, g_inf.cur_hc_w, g_inf.cfg.hc_mult,
            g_inf.cfg.hidden_size, w->begin_idx, w->end_idx, g_inf.cur_vec_out);
        return;
    }
    if (w->job_kind == INF_JOB_HC_APPLY) {
        htp_op_hc_apply_hvx(g_inf.cur_hc_streams, g_inf.cur_vec_b, g_inf.cur_hc_post,
            g_inf.cfg.hc_mult, g_inf.cfg.hidden_size, w->begin_idx, w->end_idx);
        return;
    }
    if (w->job_kind == INF_JOB_SCALE_VEC) {
        htp_op_scale_vec_hvx(g_inf.cur_vec_out, g_inf.cur_scale_alpha, w->begin_idx, w->end_idx);
        return;
    }
    if (w->job_kind == INF_JOB_PLE_CONV4) {
        htp_op_ple_conv4_hvx(g_inf.cur_ple_h0, g_inf.cur_ple_h1, g_inf.cur_ple_h2,
            g_inf.cur_vec_a, g_inf.cur_vec_b, g_inf.cur_ple_ring, g_inf.cur_vec_out,
            w->begin_idx, w->end_idx);
        return;
    }
    if (w->job_kind == INF_JOB_IDX_SCORE) {
        htp_op_idx_score_range_hvx(g_idx_qk_l1, g_inf.cfg.idx_heads, g_inf.cfg.idx_head_dim,
            g_inf.cur_idx_pool, w->begin_idx, w->end_idx,
            g_idx_scores_l1 + (w->begin_idx - g_inf.cur_idx_b0));
        return;
    }
    for (uint32_t idx = w->begin_idx; idx < w->end_idx; ++idx) {
        htp_inf_worker_qsa_h(wid, idx);
    }
}

static void htp_inf_worker_hmx_lock(uint32_t wid, uint32_t do_lock) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && do_lock <= 1u);
    HTP_ASSERT(g_inf.vtcm_ctx_id != 0u || do_lock == 0u);
    if (wid != 0u) { return; }
    if (do_lock != 0u) {
        if (g_inf.hmx_locked == 0u && g_inf.vtcm_ctx_id != 0u && crm_hmx_lock4) {
            unsigned int *busy = NULL;
            if (crm_hmx_lock4(g_inf.vtcm_ctx_id, &busy, 50000u) == 0 && busy != NULL) {
                g_inf.hmx_busy = busy;
                g_inf.hmx_locked = 1u;
            }
        }
        return;
    }
    if (g_inf.hmx_locked != 0u && crm_hmx_unlock4) {
        (void) crm_hmx_unlock4(g_inf.vtcm_ctx_id, g_inf.hmx_busy);
        g_inf.hmx_busy = NULL;
        g_inf.hmx_locked = 0u;
    }
}

static void htp_inf_exec_worker_job(htp_inf_worker_t *w) {
    HTP_ASSERT(w != NULL && w->worker_id < HTP_MAX_WORKERS);
    HTP_ASSERT(w->begin_idx <= w->end_idx);
    const uint32_t wid = w->worker_id;
    const uint32_t u = ((g_inf.cur_req.flags & HTP_INFER_FLAG_UDMA) != 0u) ? 1u : 0u;
    const uint32_t bp = ((g_inf.cur_req.flags & HTP_INFER_FLAG_BYPASS) != 0u) ? 1u : 0u;
    if (w->job_kind == INF_JOB_HMX_LOCK) { htp_inf_worker_hmx_lock(wid, 1u); return; }
    if (w->job_kind == INF_JOB_HMX_UNLOCK) { htp_inf_worker_hmx_lock(wid, 0u); return; }
    if (w->job_kind == INF_JOB_HVX_LOCK) {
        if (w->hvx_locked == 0u && qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK) {
            w->hvx_locked = 1u;
            if (u != 0u) { (void) Q6_R_dmpause(); }
        }
        if (wid == 0u && g_inf.cur_embed_src != NULL) {
            const uint32_t bytes = g_inf.cfg.hidden_size * 4u;
            if (u != 0u) {
                htp_op_udma_copy_1d(0u, g_inf.sc->x_cur, g_inf.cur_embed_src, bytes, bp, 0u);
            } else {
                memcpy(g_inf.sc->x_cur, g_inf.cur_embed_src, bytes);
            }
        }
        return;
    }
    if (w->job_kind == INF_JOB_HVX_UNLOCK) {
        if (w->hvx_locked != 0u) { (void) qurt_hvx_unlock(); w->hvx_locked = 0u; }
        return;
    }
    if (w->job_kind >= INF_JOB_PF_BASE) { htp_pf_exec_worker_job(w, u, bp); return; }
    if (w->job_kind == INF_JOB_EXL3_GEMV) { htp_inf_worker_exl3(w); return; }
    if (w->job_kind == INF_JOB_SHARED_EXPERT) { htp_inf_worker_shared_expert(w); return; }
    if (w->job_kind == INF_JOB_MOE_EXPERTS) { htp_inf_worker_moe(w); return; }
    if (w->job_kind == INF_JOB_RMSNORM) { htp_inf_worker_rmsnorm(w); return; }
    if (w->job_kind == INF_JOB_QSA_PREP) { htp_inf_worker_qsa_prep_range(w); return; }
    if (w->job_kind == INF_JOB_GDN_HEADS) {
        htp_inf_worker_gdn_range(wid, w->begin_idx, w->end_idx);
        return;
    }
    if (w->begin_idx >= w->end_idx) { return; }
    if (w->job_kind == INF_JOB_F32_GEMV) {
        htp_op_f32_gemv_rows_hvx(wid, &g_inf.stage[wid], g_inf.cur_vec_a, g_inf.cur_vec_b,
            g_inf.cur_op_cols, w->begin_idx, w->end_idx, u, bp, g_inf.cur_vec_out);
    } else if (w->job_kind == INF_JOB_GDN_CONV) {
        htp_op_gdn_conv_hvx(wid, &g_inf.stage[wid], g_inf.sc->proj_buf, g_inf.cur_conv_hist,
            g_inf.cur_conv_w, g_inf.cur_conv_dim, g_inf.cur_conv_kern,
            w->begin_idx, w->end_idx, u, bp);
    } else if (w->job_kind == INF_JOB_VEC_ADD) {
        htp_op_vec_add_hvx(g_inf.cur_vec_out, g_inf.cur_vec_b, w->begin_idx, w->end_idx);
    } else if (w->job_kind == INF_JOB_SILU_MUL) {
        htp_op_silu_mul_hvx(g_inf.cur_vec_out, g_inf.cur_vec_b, w->begin_idx, w->end_idx);
    } else if (w->job_kind == INF_JOB_ARGMAX) {
        htp_op_argmax_range_hvx(g_inf.cur_vec_a, w->begin_idx, w->end_idx,
            g_inf.cur_op_cols, &g_inf.ws->workers[wid].tmp_buf[0],
            &g_inf.sc->reduce_tmp[wid], &g_inf.sc->arg_tok[wid]);
    } else {
        htp_inf_exec_worker_ext(w, u, bp);
    }
}

static void htp_inf_worker_spin_loop(htp_inf_worker_t *w) {
    HTP_ASSERT(w != NULL && w->worker_id < HTP_MAX_WORKERS);
    HTP_ASSERT(g_inf.step_spin != 0u);
    uint32_t seen_gen = 0u;
    for (;;) {
        const uint32_t g = __atomic_load_n(&g_inf.job_gen, __ATOMIC_ACQUIRE);
        if (g == seen_gen) { continue; }
        seen_gen = g;
        const uint32_t jk = w->job_kind;
        if (jk != 0u) { htp_inf_exec_worker_job(w); }
        __atomic_sub_fetch(&g_inf.pending, 1u, __ATOMIC_ACQ_REL);
        if (jk == INF_JOB_HVX_UNLOCK) { break; }
    }
}

static void htp_inf_worker_main(void *arg) {
    struct htp_inf_worker *w = (struct htp_inf_worker *) arg;
    HTP_ASSERT(w != NULL && w->worker_id < HTP_MAX_WORKERS);
    HTP_ASSERT(g_inf.num_workers <= HTP_MAX_WORKERS);
    for (;;) {
        const unsigned int sigs = qurt_anysignal_wait(&w->wake_sig, INF_SIG_WORK | INF_SIG_EXIT);
        (void) qurt_anysignal_clear(&w->wake_sig, sigs);
        if ((sigs & INF_SIG_EXIT) != 0u) {
            if (w->worker_id == 0u && g_inf.hmx_locked != 0u) {
                htp_inf_worker_hmx_lock(0u, 0u);
            }
            if (w->hvx_locked != 0u) { (void) qurt_hvx_unlock(); w->hvx_locked = 0u; }
            qurt_thread_exit(0);
        }
        if ((sigs & INF_SIG_WORK) != 0u) {
            const uint32_t jk = w->job_kind;
            htp_inf_exec_worker_job(w);
            if (__atomic_sub_fetch(&g_inf.pending, 1u, __ATOMIC_ACQ_REL) == 0u) {
                (void) qurt_anysignal_set(&g_inf.done_sig, INF_SIG_DONE);
            }
            if (jk == INF_JOB_HVX_LOCK &&
                __atomic_load_n(&g_inf.step_spin, __ATOMIC_ACQUIRE) != 0u) {
                htp_inf_worker_spin_loop(w);
            }
        }
    }
}

void htp_inf_dispatch(uint32_t job_kind, uint32_t count, uint32_t base_off) {
    HTP_ASSERT(count >= 1u && g_inf.num_workers >= 1u);
    const uint32_t nw = (count < g_inf.num_workers) ? count : g_inf.num_workers;
    HTP_ASSERT(nw >= 1u && nw <= HTP_MAX_WORKERS);
    g_inf.cur_nw = nw;
    if (g_inf.prof_en != 0u) { g_inf.prof.cnt[HTP_PROF_DISPATCH_CALLS] += 1u; }
    __atomic_store_n(&g_inf.bar_count, 0u, __ATOMIC_RELAXED);
    __atomic_store_n(&g_inf.bar_sense, 0u, __ATOMIC_RELAXED);
    if (__atomic_load_n(&g_inf.step_spin, __ATOMIC_ACQUIRE) != 0u &&
        job_kind != INF_JOB_HVX_LOCK) {
        for (uint32_t i = 0u; i < g_inf.num_workers; ++i) {
            if (i < nw) {
                uint32_t b = 0u, e = 0u;
                htp_partition_sn_range(count, nw, i, &b, &e);
                g_inf.workers[i].job_kind = job_kind;
                g_inf.workers[i].begin_idx = base_off + b;
                g_inf.workers[i].end_idx = base_off + e;
            } else {
                g_inf.workers[i].job_kind =
                    (job_kind == INF_JOB_HVX_UNLOCK) ? INF_JOB_HVX_UNLOCK : 0u;
                g_inf.workers[i].begin_idx = 0u;
                g_inf.workers[i].end_idx = 0u;
            }
        }
        __atomic_store_n(&g_inf.pending, g_inf.num_workers, __ATOMIC_RELEASE);
        __atomic_add_fetch(&g_inf.job_gen, 1u, __ATOMIC_RELEASE);
        while (__atomic_load_n(&g_inf.pending, __ATOMIC_ACQUIRE) != 0u) {
        }
        return;
    }
    __atomic_store_n(&g_inf.pending, nw, __ATOMIC_RELEASE);
    for (uint32_t i = 0u; i < nw; ++i) {
        uint32_t b = 0u, e = 0u;
        htp_partition_sn_range(count, nw, i, &b, &e);
        g_inf.workers[i].job_kind = job_kind;
        g_inf.workers[i].begin_idx = base_off + b;
        g_inf.workers[i].end_idx = base_off + e;
        (void) qurt_anysignal_set(&g_inf.workers[i].wake_sig, INF_SIG_WORK);
    }
    (void) qurt_anysignal_wait(&g_inf.done_sig, INF_SIG_DONE);
    (void) qurt_anysignal_clear(&g_inf.done_sig, INF_SIG_DONE);
}

void htp_inf_run_rmsnorm(
    const float *x,
    const float *w,
    uint32_t n,
    float eps,
    float *out
) {
    HTP_ASSERT(x != NULL && w != NULL && out != NULL);
    HTP_ASSERT(n >= 32u && (n % 32u) == 0u);
    g_inf.cur_vec_a = x;
    g_inf.cur_vec_b = w;
    g_inf.cur_vec_out = out;
    g_inf.cur_op_cols = n;
    g_inf.cur_rms_eps = eps;
    htp_inf_dispatch(INF_JOB_RMSNORM, n / 32u, 0u);
}

static void htp_inf_run_f32_gemv(
    const float *w_mat,
    const float *x,
    uint32_t rows,
    uint32_t cols,
    float *out
) {
    HTP_ASSERT(w_mat != NULL && x != NULL && out != NULL);
    HTP_ASSERT(rows > 0u && cols >= 32u && (cols % 32u) == 0u);
    g_inf.cur_vec_a = w_mat;
    g_inf.cur_vec_b = x;
    g_inf.cur_vec_out = out;
    g_inf.cur_op_cols = cols;
    htp_inf_dispatch(INF_JOB_F32_GEMV, rows, 0u);
}

static void htp_inf_run_dense_gemv(
    const uint8_t *w_ptr,
    const float *x,
    uint32_t rows,
    uint32_t cols,
    float *out
) {
    HTP_ASSERT(w_ptr != NULL && x != NULL && out != NULL);
    HTP_ASSERT(rows > 0u && cols >= 64u && (cols % 64u) == 0u);
    if ((g_inf.cfg.flags & HTP_MODEL_FLAG_FP16_DENSE) != 0u) {
        g_inf.cur_vec_a = x;
        g_inf.cur_vec_out = (float *) g_inf.sc->f16_x_tmp;
        htp_inf_dispatch(INF_JOB_F32_TO_F16, cols / 64u, 0u);
        g_inf.cur_vec_a = (const float *) w_ptr;
        g_inf.cur_vec_b = (const float *) g_inf.sc->f16_x_tmp;
        g_inf.cur_vec_out = out;
        g_inf.cur_op_cols = cols;
        htp_inf_dispatch(INF_JOB_F16_GEMV, rows, 0u);
        return;
    }
    htp_inf_run_f32_gemv((const float *) w_ptr, x, rows, cols, out);
}

static void htp_inf_run_f16_gemv_preconv(
    const uint8_t *w_ptr,
    const uint16_t *x_f16,
    uint32_t rows,
    uint32_t cols,
    float *out
) {
    HTP_ASSERT(w_ptr != NULL && x_f16 != NULL && out != NULL);
    HTP_ASSERT(rows > 0u && cols >= 64u && (cols % 64u) == 0u);
    g_inf.cur_vec_a = (const float *) w_ptr;
    g_inf.cur_vec_b = (const float *) x_f16;
    g_inf.cur_vec_out = out;
    g_inf.cur_op_cols = cols;
    htp_inf_dispatch(INF_JOB_F16_GEMV, rows, 0u);
}

void htp_inf_run_hc_apply(const float *y) {
    HTP_ASSERT(y != NULL && g_inf.cfg.hc_mult > 1u);
    HTP_ASSERT((g_inf.cfg.hidden_size % 32u) == 0u);
    const uint64_t tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    g_inf.cur_hc_streams = g_inf.sc->x_streams;
    g_inf.cur_vec_b = y;
    g_inf.cur_hc_post = g_inf.sc->hc_post;
    htp_inf_dispatch(INF_JOB_HC_APPLY, g_inf.cfg.hidden_size / 32u, 0u);
    htp_inf_prof_mark(HTP_PROF_HC_APPLY, tp, 1u);
}

void htp_inf_run_vec_add(float *dst, const float *src, uint32_t n);

static void htp_inf_run_hc_mix_slow(
    const uint8_t *base,
    const htp_hc_desc_t *hc,
    uint32_t use_combine,
    uint32_t fp16_fast,
    uint32_t fused_inj,
    float *out_mixed
) {
    HTP_ASSERT(base != NULL && hc != NULL && out_mixed != NULL);
    const uint32_t hcm = g_inf.cfg.hc_mult, h = g_inf.cfg.hidden_size, lr = g_inf.cfg.hc_lowrank;
    const uint32_t hc_dim = hcm * h;
    const float eps = htp_f32_from_bits(g_inf.cfg.rms_eps_bits), inv_hc = 1.0f / (float) hcm;
    HTP_ASSERT(lr > 0u && lr <= 256u && hcm <= 4u && (h % 32u) == 0u);
    if (g_inf.cur_hc_pending_y != NULL) {
        htp_inf_run_hc_apply(g_inf.cur_hc_pending_y);
        g_inf.cur_hc_pending_y = NULL;
    }
    uint64_t tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    g_inf.cur_vec_a = (const float *) (base + hc->norm_off);
    g_inf.cur_vec_out = g_inf.sc->hc_normed;
    g_inf.cur_rms_eps = eps;
    htp_inf_dispatch(INF_JOB_HC_NORM, hcm, 0u);
    htp_inf_prof_mark(HTP_PROF_HC_NORM, tp, 1u);
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    if (fp16_fast != 0u) {
        htp_inf_run_f16_gemv_preconv(base + hc->down_off, g_inf.sc->f16_x_tmp,
            lr + ((fused_inj != 0u) ? hcm : 0u), hc_dim, g_inf.sc->hc_t);
        if (fused_inj != 0u) {
            for (uint32_t s = 0u; s < hcm; ++s) {
                g_inf.sc->hc_post[s] =
                    2.0f * htp_sigmoidf_pure(g_inf.sc->hc_t[lr + s] * inv_hc);
            }
        }
        g_inf.cur_vec_out = (float *) g_inf.sc->f16_x_tmp;
        g_inf.cur_scale_alpha = inv_hc;
        g_inf.cur_op_cols = lr;
        htp_inf_dispatch(INF_JOB_HC_SILU_F16, 1u, 0u);
    } else {
        htp_inf_run_dense_gemv(
            base + hc->down_off, g_inf.sc->hc_normed, lr, hc_dim, g_inf.sc->hc_t);
        for (uint32_t r = 0u; r < lr; ++r) {
            g_inf.sc->hc_t[r] = htp_siluf_pure(g_inf.sc->hc_t[r] * inv_hc);
        }
    }
    htp_inf_prof_mark(HTP_PROF_HC_DOWN, tp, 1u);
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    if (fp16_fast != 0u) {
        htp_inf_run_f16_gemv_preconv(base + hc->up_off, g_inf.sc->f16_x_tmp,
            hc_dim, lr, g_inf.sc->hc_w);
    } else {
        htp_inf_run_dense_gemv(base + hc->up_off, g_inf.sc->hc_t, hc_dim, lr, g_inf.sc->hc_w);
    }
    htp_inf_prof_mark(HTP_PROF_HC_UP, tp, 1u);
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    g_inf.cur_hc_normed = g_inf.sc->hc_normed;
    g_inf.cur_hc_w = g_inf.sc->hc_w;
    g_inf.cur_vec_out = out_mixed;
    htp_inf_dispatch(INF_JOB_HC_COMBINE, h / 32u, 0u);
    if (use_combine != 0u && fused_inj == 0u && hc->inject_off != 0ULL) {
        htp_inf_run_dense_gemv(base + hc->inject_off, g_inf.sc->hc_normed, hcm, hc_dim,
            g_inf.sc->hc_post);
        for (uint32_t s = 0u; s < hcm; ++s) {
            g_inf.sc->hc_post[s] = 2.0f * htp_sigmoidf_pure(g_inf.sc->hc_post[s] * inv_hc);
        }
    }
    htp_inf_prof_mark(HTP_PROF_HC_COMB_INJ, tp, 1u);
}

AEEResult htp_inf_run_hc_mix(
    uint32_t slab_idx,
    const htp_hc_desc_t *hc,
    uint32_t use_combine,
    float *out_mixed
) {
    HTP_ASSERT(hc != NULL && out_mixed != NULL && g_inf.cfg.hc_mult >= 2u);
    const uint64_t tp_mix = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    const uint8_t *base = htp_inf_slab_ptr(slab_idx);
    if (base == NULL) { return AEE_ENOSUCHMAP; }
    const uint32_t hcm = g_inf.cfg.hc_mult, h = g_inf.cfg.hidden_size, lr = g_inf.cfg.hc_lowrank;
    const uint32_t hc_dim = hcm * h;
    const float eps = htp_f32_from_bits(g_inf.cfg.rms_eps_bits);
    HTP_ASSERT(lr > 0u && lr <= 256u && hcm <= 4u && (h % 32u) == 0u);
    const uint32_t hc_i8 = ((g_inf.cfg.flags & HTP_MODEL_FLAG_HC_INT8) != 0u &&
        h == 2048u && hcm == 4u && lr == 256u) ? 1u : 0u;
    const uint32_t fp16_d = ((g_inf.cfg.flags & HTP_MODEL_FLAG_FP16_DENSE) != 0u) ? 1u : 0u;
    const uint32_t fp16_fast = (hc_i8 == 0u && fp16_d != 0u &&
        (h % 64u) == 0u && (lr % 64u) == 0u) ? 1u : 0u;
    const uint32_t hc_mul = (hc_i8 != 0u) ? 1u : 2u;
    const uint32_t fused_inj = (use_combine != 0u && (hc_i8 != 0u || fp16_fast != 0u) &&
        hc->inject_off == hc->down_off + (uint64_t) lr * hc_dim * hc_mul) ? 1u : 0u;
    if ((hc_i8 != 0u || fp16_fast != 0u) && (use_combine == 0u || fused_inj != 0u)) {
        g_inf.cur_hc_desc = hc;
        g_inf.cur_hc_base = base;
        g_inf.cur_hc_fused_inj = fused_inj;
        g_inf.cur_rms_eps = eps;
        g_inf.cur_vec_out = out_mixed;
        htp_inf_dispatch(INF_JOB_HC_MIX, g_inf.num_workers, 0u);
        g_inf.cur_hc_pending_y = NULL;
    } else {
        htp_inf_run_hc_mix_slow(base, hc, use_combine, fp16_fast, fused_inj, out_mixed);
    }
    htp_inf_prof_mark(HTP_PROF_HC_MIX, tp_mix, 1u);
    return AEE_SUCCESS;
}

static AEEResult htp_inf_run_ple_layer(void) {
    const struct htp_ple_desc *ple = &g_inf.cfg.ple;
    const uint32_t hcm = g_inf.cfg.hc_mult, h = g_inf.cfg.hidden_size, hc_dim = hcm * h;
    const float eps = htp_f32_from_bits(g_inf.cfg.rms_eps_bits);
    const uint8_t *base = htp_inf_slab_ptr(ple->slab_idx);
    if (base == NULL) { return AEE_ENOSUCHMAP; }
    HTP_ASSERT(ple->enabled != 0u && hcm >= 1u && h <= INF_SCRATCH_MAX_H);
    HTP_ASSERT(hc_dim > 0u && (hc_dim % 32u) == 0u);
    const float *ple_emb = (const float *) (g_inf.state_buf + g_inf.layout.ple_emb_off);
    htp_inf_run_dense_gemv(base + ple->key_proj_off, ple_emb, hc_dim, h, g_inf.sc->proj_buf);
    htp_inf_run_dense_gemv(base + ple->value_proj_off, ple_emb, h, h, g_inf.sc->ple_val);
    const float gscale = htp_rsqrtf_pure((float) h);
    g_inf.cur_vec_a = (const float *) base;
    g_inf.cur_vec_out = g_inf.sc->proj_buf;
    g_inf.cur_rms_eps = eps;
    g_inf.cur_scale_alpha = gscale;
    htp_inf_dispatch(INF_JOB_PLE_GATE, hcm, 0u);
    if (ple->conv_kernel == 4u) {
        const uint32_t st_len = 3u * ple->conv_dilation;
        float *ring = (float *) (g_inf.state_buf + g_inf.layout.ple_conv_off);
        const int32_t cp = (int32_t) g_inf.cur_pos;
        const int32_t p0 = cp - (int32_t) (3u * ple->conv_dilation);
        const int32_t p1 = cp - (int32_t) (2u * ple->conv_dilation);
        const int32_t p2 = cp - (int32_t) ple->conv_dilation;
        g_inf.cur_ple_h0 = (p0 >= 0) ? (ring + ((uint32_t) p0 % st_len) * hc_dim) : NULL;
        g_inf.cur_ple_h1 = (p1 >= 0) ? (ring + ((uint32_t) p1 % st_len) * hc_dim) : NULL;
        g_inf.cur_ple_h2 = (p2 >= 0) ? (ring + ((uint32_t) p2 % st_len) * hc_dim) : NULL;
        g_inf.cur_ple_ring = ring + (g_inf.cur_pos % st_len) * hc_dim;
        g_inf.cur_vec_a = g_inf.sc->hc_normed;
        g_inf.cur_vec_b = (const float *) (base + ple->conv_w_off);
        g_inf.cur_vec_out = g_inf.sc->proj_buf;
        htp_inf_dispatch(INF_JOB_PLE_CONV4, hc_dim / 32u, 0u);
    }
    htp_inf_run_vec_add(g_inf.sc->x_streams, g_inf.sc->proj_buf, hc_dim);
    return AEE_SUCCESS;
}

void htp_inf_run_vec_add(float *dst, const float *src, uint32_t n) {
    HTP_ASSERT(dst != NULL && src != NULL);
    HTP_ASSERT(n >= 32u && (n % 32u) == 0u);
    g_inf.cur_vec_out = dst;
    g_inf.cur_vec_b = src;
    htp_inf_dispatch(INF_JOB_VEC_ADD, n / 32u, 0u);
}

static void htp_inf_run_silu_mul(float *gate, const float *up, uint32_t n) {
    HTP_ASSERT(gate != NULL && up != NULL);
    HTP_ASSERT(n >= 32u && (n % 32u) == 0u);
    g_inf.cur_vec_out = gate;
    g_inf.cur_vec_b = up;
    htp_inf_dispatch(INF_JOB_SILU_MUL, n / 32u, 0u);
}

AEEResult htp_inf_exl3_gemv_slice(
    const htp_exl3_desc_t *d,
    const float *x_in,
    uint32_t sn_chunk0,
    uint32_t chunk_rows,
    float *y_out
) {
    HTP_ASSERT(d != NULL && x_in != NULL && y_out != NULL);
    HTP_ASSERT(chunk_rows > 0u && (chunk_rows % 64u) == 0u && (d->cols_k % 128u) == 0u);
    const uint8_t *base = htp_inf_slab_ptr(d->slab_idx);
    if (base == NULL) { return AEE_ENOSUCHMAP; }
    const uint64_t g0 = HAP_perf_get_pcycles();
    if (g_inf.last_bits2 != d->bits2) {
        if (d->bits2 != HTP_BITS2_Q4LH) {
            htp_build_bit_windows_nk(d->bits2, g_inf.ws->windows_nk);
        }
        g_inf.last_bits2 = d->bits2;
    }
    const uint64_t szb = htp_inf_scale_bytes(d->scale_dtype);
    const uint32_t fused = ((chunk_rows % 128u) == 0u) ? 1u : 0u;
    g_inf.cur_desc = *d;
    g_inf.cur_desc.rows_n = chunk_rows;
    g_inf.cur_tiles = base + d->weights_off;
    g_inf.cur_x_in = x_in;
    g_inf.cur_suh = base + d->suh_off;
    g_inf.cur_svh = base + d->svh_off + (uint64_t) sn_chunk0 * 64ULL * szb;
    g_inf.cur_y_out = y_out;
    g_inf.cur_fused_out = fused;
    g_inf.cur_rows_chunk = chunk_rows;
    g_inf.cur_sn_base = sn_chunk0;
    g_inf.cur_full_sn = d->rows_n / 64u;
    if (fused != 0u) {
        htp_inf_dispatch(INF_JOB_EXL3_GEMV, g_inf.num_workers, 0u);
    } else {
        htp_prepare_x_rot_scales(g_inf.ws, d->cols_k, d->scale_dtype, x_in, g_inf.cur_suh);
        htp_inf_dispatch(INF_JOB_EXL3_GEMV, chunk_rows / 64u, sn_chunk0);
        htp_finish_output_scales(g_inf.ws->y_pre, chunk_rows, d->scale_dtype, g_inf.cur_svh, y_out);
    }
    g_inf.cur_spoil = 0u;
    g_inf.gemv_cycles += HAP_perf_get_pcycles() - g0;
    HTP_ASSERT(g_inf.cur_full_sn > 0u);
    return AEE_SUCCESS;
}

static AEEResult htp_inf_run_out_proj_and_norm(
    const htp_layer_desc_t *ld,
    const uint8_t *base,
    float eps,
    uint32_t prof_slot
) {
    HTP_ASSERT(ld != NULL && base != NULL && g_inf.cfg.hidden_size >= 32u);
    HTP_ASSERT(g_inf.sc != NULL && g_inf.num_workers >= 1u);
    const uint32_t hidden = g_inf.cfg.hidden_size;
    const uint32_t can_fuse = (g_inf.cfg.hc_mult <= 1u && (hidden % 128u) == 0u) ? 1u : 0u;
    if (can_fuse != 0u) {
        g_inf.cur_epi_norm_w = (const float *) (base + ld->ffn_norm_off);
        g_inf.cur_epi_res_dst = g_inf.sc->x_cur;
        g_inf.cur_epi_norm_out = g_inf.sc->x_norm;
        g_inf.cur_op_cols = hidden;
        g_inf.cur_rms_eps = eps;
    }
    uint64_t tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    const AEEResult rc = htp_inf_exl3_gemv_slice(&ld->out_proj, g_inf.sc->attn_out, 0u,
        ld->out_proj.rows_n, g_inf.sc->mlp_tmp);
    htp_inf_prof_mark(prof_slot, tp, 1u);
    g_inf.cur_epi_norm_w = NULL;
    if (rc != AEE_SUCCESS) { return rc; }
    if (can_fuse != 0u) { g_inf.x_norm_ready = 1u; return AEE_SUCCESS; }
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    if (g_inf.cfg.hc_mult > 1u) { g_inf.cur_hc_pending_y = g_inf.sc->mlp_tmp; return AEE_SUCCESS; }
    else { htp_inf_run_vec_add(g_inf.sc->x_cur, g_inf.sc->mlp_tmp, hidden); }
    htp_inf_prof_mark(HTP_PROF_ATTN_RES_ADD, tp, 1u);
    return AEE_SUCCESS;
}

static AEEResult htp_inf_run_gdn_layer(const htp_layer_desc_t *ld) {
    HTP_ASSERT(ld != NULL && g_inf.sc != NULL);
    const uint32_t k_dim = g_inf.cfg.gdn_k_heads * g_inf.cfg.gdn_head_dim;
    const uint32_t v_dim = g_inf.cfg.gdn_v_heads * g_inf.cfg.gdn_head_dim;
    const uint32_t conv_dim = 2u * k_dim + v_dim;
    const uint32_t kern = g_inf.cfg.gdn_conv_kernel;
    const uint32_t taps = (kern > 1u) ? (kern - 1u) : 1u;
    const float eps = htp_f32_from_bits(g_inf.cfg.rms_eps_bits);
    const uint8_t *base = htp_inf_slab_ptr(ld->slab_idx);
    if (base == NULL) { return AEE_ENOSUCHMAP; }
    HTP_ASSERT(kern >= 2u && (conv_dim % 32u) == 0u);
    AEEResult rc = AEE_SUCCESS;
    uint64_t tp = 0ULL;
    if (g_inf.cfg.hc_mult > 1u) {
        rc = htp_inf_run_hc_mix(ld->slab_idx, &ld->attn_hc, 1u, g_inf.sc->x_norm);
        if (rc != AEE_SUCCESS) { return rc; }
    } else if (g_inf.x_norm_ready == 0u) {
        tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
        htp_inf_run_rmsnorm(g_inf.sc->x_cur, (const float *) (base + ld->attn_norm_off),
            g_inf.cfg.hidden_size, eps, g_inf.sc->x_norm);
        htp_inf_prof_mark(HTP_PROF_ATTN_RMSNORM, tp, 1u);
    }
    g_inf.x_norm_ready = 0u;
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    rc = htp_inf_exl3_gemv_slice(&ld->proj0, g_inf.sc->x_norm, 0u,
        ld->proj0.rows_n, g_inf.sc->proj_buf);
    htp_inf_prof_mark(HTP_PROF_GDN_PROJ0, tp, 1u);
    if (rc != AEE_SUCCESS) { return rc; }
    if (ld->proj1.rows_n > 0u) {
        rc = htp_inf_exl3_gemv_slice(&ld->proj1, g_inf.sc->x_norm, 0u,
            ld->proj1.rows_n, g_inf.sc->proj_buf + ld->proj0.rows_n);
        if (rc != AEE_SUCCESS) { return rc; }
    }
    base = htp_inf_slab_ptr(ld->slab_idx);
    if (base == NULL) { return AEE_ENOSUCHMAP; }
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_run_dense_gemv(base + ld->gdn_ab_off, g_inf.sc->x_norm,
        2u * g_inf.cfg.gdn_v_heads, g_inf.cfg.hidden_size, g_inf.sc->gdn_ab);
    htp_inf_prof_mark(HTP_PROF_GDN_AB_F32, tp, 1u);
    g_inf.cur_conv_dim = conv_dim;
    g_inf.cur_conv_kern = kern;
    g_inf.cur_conv_w = (const float *) (base + ld->gdn_conv_w_off);
    g_inf.cur_conv_hist = (float *) (g_inf.state_buf + g_inf.layout.gdn_conv_off) +
        (uint64_t) ld->type_idx * taps * conv_dim;
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_dispatch(INF_JOB_GDN_CONV, conv_dim / 32u, 0u);
    htp_inf_prof_mark(HTP_PROF_GDN_CONV, tp, 1u);
    g_inf.cur_layer = ld;
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_dispatch(INF_JOB_GDN_HEADS, g_inf.cfg.gdn_v_heads, 0u);
    htp_inf_prof_mark(HTP_PROF_GDN_HEADS, tp, 1u);
    return htp_inf_run_out_proj_and_norm(ld, base, eps, HTP_PROF_GDN_OUT_PROJ);
}

void htp_inf_idx_norm_rope(
    float *v,
    const float *nw,
    uint32_t dk,
    uint32_t rot_dim,
    uint32_t pos,
    float eps
) {
    HTP_ASSERT(v != NULL && nw != NULL && dk > 0u && rot_dim <= dk);
    float sq = 0.0f;
    for (uint32_t d = 0u; d < dk; ++d) { sq += v[d] * v[d]; }
    const float inv = htp_rsqrtf_pure(sq / (float) dk + eps);
    for (uint32_t d = 0u; d < dk; ++d) { v[d] = (v[d] * inv) * nw[d]; }
    const uint32_t half = rot_dim / 2u;
    const uint32_t rpos = pos + g_inf.cur_rope_pos_off;
    for (uint32_t i = 0u; i < half; ++i) {
        float s = 0.0f, c = 1.0f;
        if (g_inf.cur_rope_pos_off == 0u && pos == g_inf.rope_cached_pos) {
            s = g_inf.sc->rope_sin[i]; c = g_inf.sc->rope_cos[i];
        } else { htp_sincosf_pure((float) rpos * g_inf.rope_inv_freq[i], &s, &c); }
        const float x0 = v[i], x1 = v[i + half];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
    HTP_ASSERT(inv >= 0.0f);
}

static void htp_inf_idx_select_topk(
    uint32_t nh,
    uint32_t dk,
    const uint16_t *pool_l,
    uint32_t nb_q,
    uint32_t topk
) {
    HTP_ASSERT(nh >= 1u && dk > 0u && dk <= 256u);
    HTP_ASSERT(pool_l != NULL && topk >= 1u && topk <= 512u);
    (void) nh;
    (void) dk;
    g_inf.cur_idx_pool = pool_l;
    htp_op_idx_heap_init_l1(topk, g_idx_heap_sc_l1, g_idx_heap_blk_l1);
    for (uint32_t b0 = 0u; b0 < nb_q; b0 += 8192u) {
        const uint32_t cnt = (nb_q - b0 < 8192u) ? (nb_q - b0) : 8192u;
        g_inf.cur_idx_b0 = b0;
        htp_inf_dispatch(INF_JOB_IDX_SCORE, cnt, b0);
        htp_op_idx_heap_update_l1(g_idx_scores_l1, b0, cnt, topk,
            g_idx_heap_sc_l1, g_idx_heap_blk_l1);
    }
    htp_op_idx_heap_finish_l1(topk, g_idx_heap_blk_l1, g_inf.sc->idx_sel_blocks);
}

static AEEResult htp_inf_run_qsa_indexer(const htp_layer_desc_t *ld, const uint8_t *base) {
    HTP_ASSERT(ld != NULL && base != NULL && g_inf.sc != NULL);
    g_inf.cur_idx_sel = NULL;
    g_inf.cur_idx_nsel = 0u;
    g_inf.cur_idx_tail = 0u;
    if (ld->idx_proj.rows_n == 0u || g_inf.cfg.idx_compress == 0u) { return AEE_SUCCESS; }
    const uint32_t nh = g_inf.cfg.idx_heads, dk = g_inf.cfg.idx_head_dim;
    const uint32_t cr = g_inf.cfg.idx_compress, rot = g_inf.cur_qsa_rot_dim;
    const float eps = htp_f32_from_bits(g_inf.cfg.rms_eps_bits);
    HTP_ASSERT(dk > 0u && dk <= 256u && cr > 0u);
    const AEEResult rc = htp_inf_exl3_gemv_slice(&ld->idx_proj, g_inf.sc->x_norm, 0u,
        ld->idx_proj.rows_n, g_idx_qk_l1);
    if (rc != AEE_SUCCESS) { return rc; }
    base = htp_inf_slab_ptr(ld->slab_idx);
    if (base == NULL) { return AEE_ENOSUCHMAP; }
    const float *qn = (const float *) (base + ld->idx_qnorm_off);
    const float *kn = (const float *) (base + ld->idx_knorm_off);
    for (uint32_t h = 0u; h < nh; ++h) {
        htp_inf_idx_norm_rope(g_idx_qk_l1 + h * dk, qn, dk, rot, g_inf.cur_pos, eps);
    }
    float *raw_l = (float *) (g_inf.state_buf + htp_inf_idx_raw_k_off()) +
        (uint64_t) ld->type_idx * cr * dk;
    memcpy(raw_l + (uint64_t) (g_inf.cur_pos % cr) * dk, g_idx_qk_l1 + nh * dk, dk * 4u);
    const uint32_t max_nb = g_inf.cfg.max_seq_len / cr;
    uint16_t *pool_l = (uint16_t *) (g_inf.state_buf + htp_inf_idx_pool_k_off()) +
        (uint64_t) ld->type_idx * max_nb * dk;
    if (((g_inf.cur_pos + 1u) % cr) == 0u) {
        const uint32_t b = (g_inf.cur_pos + 1u) / cr - 1u;
        float mean_k[256];
        const float inv_cr = 1.0f / (float) cr;
        for (uint32_t d = 0u; d < dk; ++d) {
            float s = 0.0f;
            for (uint32_t r = 0u; r < cr; ++r) { s += raw_l[r * dk + d]; }
            mean_k[d] = s * inv_cr;
        }
        htp_inf_idx_norm_rope(mean_k, kn, dk, rot, b * cr, eps);
        for (uint32_t d = 0u; d < dk; ++d) { pool_l[b * dk + d] = htp_f32_to_f16_pure(mean_k[d]); }
    }
    if (g_inf.cur_pos < g_inf.cfg.idx_budget || g_inf.cfg.idx_budget < cr) { return AEE_SUCCESS; }
    const uint32_t nb_q = (g_inf.cur_pos + 1u) / cr, topk = g_inf.cfg.idx_budget / cr;
    htp_inf_idx_select_topk(nh, dk, pool_l, nb_q, topk);
    g_inf.cur_idx_sel = g_inf.sc->idx_sel_blocks;
    g_inf.cur_idx_nsel = topk;
    g_inf.cur_idx_tail = nb_q * cr;
    return AEE_SUCCESS;
}

AEEResult htp_inf_run_qsa_layer(const htp_layer_desc_t *ld) {
    HTP_ASSERT(ld != NULL && g_inf.sc != NULL);
    const uint32_t hd = g_inf.cfg.qsa_head_dim;
    const uint32_t qh = g_inf.cfg.qsa_heads, kvh = g_inf.cfg.qsa_kv_heads;
    const float eps = htp_f32_from_bits(g_inf.cfg.rms_eps_bits);
    const uint8_t *base = htp_inf_slab_ptr(ld->slab_idx);
    if (base == NULL) { return AEE_ENOSUCHMAP; }
    HTP_ASSERT(g_inf.cur_pos < g_inf.cfg.max_seq_len && (hd % 64u) == 0u && hd <= 256u);
    AEEResult rc = AEE_SUCCESS;
    uint64_t tp = 0ULL;
    if (g_inf.cfg.hc_mult > 1u) {
        rc = htp_inf_run_hc_mix(ld->slab_idx, &ld->attn_hc, 1u, g_inf.sc->x_norm);
        if (rc != AEE_SUCCESS) { return rc; }
    } else if (g_inf.x_norm_ready == 0u) {
        tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
        htp_inf_run_rmsnorm(g_inf.sc->x_cur, (const float *) (base + ld->attn_norm_off),
            g_inf.cfg.hidden_size, eps, g_inf.sc->x_norm);
        htp_inf_prof_mark(HTP_PROF_ATTN_RMSNORM, tp, 1u);
    }
    g_inf.x_norm_ready = 0u;
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    rc = htp_inf_exl3_gemv_slice(&ld->proj0, g_inf.sc->x_norm, 0u,
        ld->proj0.rows_n, g_inf.sc->proj_buf);
    htp_inf_prof_mark(HTP_PROF_QSA_PROJ0, tp, 1u);
    if (rc != AEE_SUCCESS) { return rc; }
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    rc = htp_inf_exl3_gemv_slice(&ld->proj1, g_inf.sc->x_norm, 0u,
        ld->proj1.rows_n, g_inf.sc->kv_proj);
    htp_inf_prof_mark(HTP_PROF_QSA_PROJ1, tp, 1u);
    if (rc != AEE_SUCCESS) { return rc; }
    if (ld->proj2.rows_n > 0u) {
        rc = htp_inf_exl3_gemv_slice(&ld->proj2, g_inf.sc->x_norm, 0u,
            ld->proj2.rows_n, g_inf.sc->kv_proj + kvh * hd);
        if (rc != AEE_SUCCESS) { return rc; }
    }
    base = htp_inf_slab_ptr(ld->slab_idx);
    if (base == NULL) { return AEE_ENOSUCHMAP; }
    g_inf.cur_qsa_qn = (const float *) (base + ld->qsa_qnorm_off);
    g_inf.cur_qsa_kn = (const float *) (base + ld->qsa_knorm_off);
    g_inf.cur_qsa_kcal = (ld->qsa_k_cal_off != 0ULL)
        ? (const float *) (base + ld->qsa_k_cal_off) : NULL;
    g_inf.cur_layer = ld;
    g_inf.cur_op_cols = qh + kvh;
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_dispatch(INF_JOB_QSA_PREP, g_inf.num_workers, 0u);
    htp_inf_prof_mark(HTP_PROF_QSA_PREP, tp, 1u);
    g_inf.rope_cached_pos = (g_inf.cur_rope_pos_off == 0u) ? g_inf.cur_pos : 0xFFFFFFFFu;
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    rc = htp_inf_run_qsa_indexer(ld, base);
    htp_inf_prof_mark(HTP_PROF_QSA_INDEXER, tp, 1u);
    if (rc != AEE_SUCCESS) { return rc; }
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_dispatch(INF_JOB_QSA_HEADS, qh, 0u);
    htp_inf_prof_mark(HTP_PROF_QSA_HEADS, tp, 1u);
    return htp_inf_run_out_proj_and_norm(ld, base, eps, HTP_PROF_QSA_OUT_PROJ);
}

static AEEResult htp_inf_eval_shared_expert(
    const htp_layer_desc_t *ld,
    uint32_t hidden,
    uint32_t inter
) {
    HTP_ASSERT(ld != NULL && inter <= INF_SCRATCH_MAX_EXP && hidden <= INF_SCRATCH_MAX_H);
    const uint32_t same_meta = (ld->shared_gate.slab_idx == ld->shared_up.slab_idx &&
        ld->shared_gate.slab_idx == ld->shared_down.slab_idx &&
        ld->shared_gate.bits2 == ld->shared_up.bits2 &&
        ld->shared_gate.bits2 == ld->shared_down.bits2) ? 1u : 0u;
    if ((inter % 128u) == 0u && (hidden % 128u) == 0u &&
        inter / 128u <= HTP_XCACHE_MAX_SK && hidden / 128u <= HTP_XCACHE_MAX_SK &&
        g_inf.xcache != NULL && same_meta != 0u) {
        const uint8_t *base = htp_inf_slab_ptr(ld->shared_gate.slab_idx);
        if (base == NULL) { return AEE_ENOSUCHMAP; }
        const uint64_t g0 = HAP_perf_get_pcycles();
        if (g_inf.last_bits2 != ld->shared_gate.bits2) {
            if (ld->shared_gate.bits2 != HTP_BITS2_Q4LH) {
                htp_build_bit_windows_nk(ld->shared_gate.bits2, g_inf.ws->windows_nk);
            }
            g_inf.last_bits2 = ld->shared_gate.bits2;
        }
        g_inf.cur_layer = ld;
        g_inf.cur_exp_base = base;
        htp_inf_dispatch(INF_JOB_SHARED_EXPERT, g_inf.num_workers, 0u);
        htp_inf_prof_mark(HTP_PROF_SHARED_GATE, g0, 1u);
        g_inf.gemv_cycles += HAP_perf_get_pcycles() - g0;
        return AEE_SUCCESS;
    }
    uint64_t tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    AEEResult rc = htp_inf_exl3_gemv_slice(&ld->shared_gate, g_inf.sc->x_norm,
        0u, inter, g_inf.sc->exp_gate);
    htp_inf_prof_mark(HTP_PROF_SHARED_GATE, tp, 1u);
    if (rc != AEE_SUCCESS) { return rc; }
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    rc = htp_inf_exl3_gemv_slice(&ld->shared_up, g_inf.sc->x_norm,
        0u, inter, g_inf.sc->exp_up);
    htp_inf_prof_mark(HTP_PROF_SHARED_UP, tp, 1u);
    if (rc != AEE_SUCCESS) { return rc; }
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_run_silu_mul(g_inf.sc->exp_gate, g_inf.sc->exp_up, inter);
    htp_inf_prof_mark(HTP_PROF_SHARED_SILU, tp, 1u);
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    rc = htp_inf_exl3_gemv_slice(&ld->shared_down, g_inf.sc->exp_gate,
        0u, hidden, g_inf.sc->exp_out);
    htp_inf_prof_mark(HTP_PROF_SHARED_DOWN, tp, 1u);
    HTP_ASSERT(hidden >= 32u);
    return rc;
}

static void htp_inf_select_router_topk(uint32_t num_exp, uint32_t top_k) {
    HTP_ASSERT(num_exp >= top_k && num_exp <= INF_SCRATCH_MAX_ROUT);
    HTP_ASSERT(top_k >= 1u && top_k <= HTP_INFER_MAX_TOPK);
    float top_v[HTP_INFER_MAX_TOPK];
    uint32_t top_i[HTP_INFER_MAX_TOPK];
    for (uint32_t k = 0u; k < top_k; ++k) { top_v[k] = -1e38f; top_i[k] = num_exp; }
    for (uint32_t e = 0u; e < num_exp; ++e) {
        const float v = g_router_l1[e];
        if (v <= top_v[top_k - 1u]) { continue; }
        uint32_t pos = top_k - 1u;
        while (pos > 0u && v > top_v[pos - 1u]) {
            top_v[pos] = top_v[pos - 1u];
            top_i[pos] = top_i[pos - 1u];
            pos -= 1u;
        }
        top_v[pos] = v;
        top_i[pos] = e;
    }
    float top_sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        const float p = htp_expf_pure(top_v[k] - top_v[0]);
        g_inf.sc->topk_idx[k] = top_i[k];
        g_inf.sc->topk_w[k] = p;
        top_sum += p;
    }
    const float inv_t = (top_sum > 0.0f) ? (1.0f / top_sum) : (1.0f / (float) top_k);
    for (uint32_t k = 0u; k < top_k; ++k) { g_inf.sc->topk_w[k] *= inv_t; }
    HTP_ASSERT(top_sum > 0.0f && top_i[0] < num_exp);
}

static const float *htp_inf_pick_next_norm_w(const htp_layer_desc_t *ld) {
    HTP_ASSERT(ld >= &g_inf.layers[0] && ld < &g_inf.layers[HTP_INFER_MAX_LAYERS]);
    HTP_ASSERT(g_inf.cfg.num_layers > 0u);
    const uint32_t next_li = (uint32_t) (ld - &g_inf.layers[0]) + 1u;
    if (next_li < g_inf.cfg.num_layers) {
        const struct htp_layer_desc *nld = &g_inf.layers[next_li];
        const struct htp_inf_slab_state *ns = &g_inf.slabs[nld->slab_idx];
        return (ns->is_mapped != 0u && ns->mapped_va != NULL)
            ? (const float *) (ns->mapped_va + nld->attn_norm_off) : NULL;
    }
    const struct htp_inf_slab_state *es = &g_inf.slabs[g_inf.cfg.embed_slab_idx];
    return (es->is_mapped != 0u && es->mapped_va != NULL)
        ? (const float *) (es->mapped_va + g_inf.cfg.final_norm_off) : NULL;
}

AEEResult htp_inf_run_moe_layer(const htp_layer_desc_t *ld) {
    HTP_ASSERT(ld != NULL && g_inf.sc != NULL);
    const uint32_t hidden = g_inf.cfg.hidden_size, top_k = g_inf.cfg.top_k;
    const float eps = htp_f32_from_bits(g_inf.cfg.rms_eps_bits);
    const uint8_t *base = htp_inf_slab_ptr(ld->slab_idx);
    if (base == NULL) { return AEE_ENOSUCHMAP; }
    HTP_ASSERT(top_k >= 1u && top_k <= HTP_INFER_MAX_TOPK && hidden <= INF_SCRATCH_MAX_H);
    AEEResult rc = AEE_SUCCESS;
    uint64_t tp = 0ULL;
    if (g_inf.cfg.hc_mult > 1u) {
        rc = htp_inf_run_hc_mix(ld->slab_idx, &ld->mlp_hc, 1u, g_inf.sc->x_norm);
        if (rc != AEE_SUCCESS) { return rc; }
        memset(g_inf.sc->moe_acc, 0, hidden * 4u);
    } else if (g_inf.x_norm_ready == 0u) {
        tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
        htp_inf_run_rmsnorm(g_inf.sc->x_cur, (const float *) (base + ld->ffn_norm_off),
            hidden, eps, g_inf.sc->x_norm);
        htp_inf_prof_mark(HTP_PROF_FFN_RMSNORM, tp, 1u);
    }
    g_inf.x_norm_ready = 0u;
    rc = htp_inf_eval_shared_expert(ld, hidden, g_inf.cfg.shared_inter);
    if (rc != AEE_SUCCESS) { return rc; }
    base = htp_inf_slab_ptr(ld->slab_idx);
    if (base == NULL) { return AEE_ENOSUCHMAP; }
    if (ld->shared_gate_w_off != 0ULL) {
        tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
        float sg = 0.0f;
        htp_inf_run_dense_gemv(base + ld->shared_gate_w_off, g_inf.sc->x_norm, 1u, hidden, &sg);
        g_inf.cur_vec_out = g_inf.sc->exp_out;
        g_inf.cur_scale_alpha = htp_sigmoidf_pure(sg);
        htp_inf_dispatch(INF_JOB_SCALE_VEC, hidden / 32u, 0u);
        htp_inf_prof_mark(HTP_PROF_SHARED_GATE_W, tp, 1u);
    }
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_run_dense_gemv(base + ld->router_w_off, g_inf.sc->x_norm,
        g_inf.cfg.num_experts, hidden, g_router_l1);
    htp_inf_prof_mark(HTP_PROF_ROUTER_F32, tp, 1u);
    tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_select_router_topk(g_inf.cfg.num_experts, top_k);
    htp_inf_prof_mark(HTP_PROF_ROUTER_TOPK, tp, 1u);
    g_inf.cur_exp_base = htp_inf_slab_ptr(ld->expert_slab_idx);
    if (g_inf.cur_exp_base == NULL) { return AEE_ENOSUCHMAP; }
    if (g_inf.last_bits2 != ld->expert_bits2) {
        if (ld->expert_bits2 != HTP_BITS2_Q4LH) {
            htp_build_bit_windows_nk(ld->expert_bits2, g_inf.ws->windows_nk);
        }
        g_inf.last_bits2 = ld->expert_bits2;
    }
    g_inf.cur_layer = ld;
    g_inf.cur_active_ew = (top_k < g_inf.num_workers) ? top_k : g_inf.num_workers;
    const float *next_nw = (g_inf.cfg.hc_mult <= 1u && (hidden % 32u) == 0u)
        ? htp_inf_pick_next_norm_w(ld) : NULL;
    g_inf.cur_epi_norm_w = next_nw;
    g_inf.cur_epi_res_dst = g_inf.sc->x_cur;
    g_inf.cur_epi_norm_out = g_inf.sc->x_norm;
    g_inf.cur_op_cols = hidden;
    g_inf.cur_rms_eps = eps;
    g_htp_prof_moe_ctx = 1u;
    const uint64_t eg0 = HAP_perf_get_pcycles();
    htp_inf_dispatch(INF_JOB_MOE_EXPERTS, g_inf.num_workers, 0u);
    htp_inf_prof_mark(HTP_PROF_MOE_DISPATCH, eg0, 1u);
    g_inf.cur_epi_norm_w = NULL;
    g_inf.x_norm_ready = (next_nw != NULL) ? 1u : 0u;
    g_htp_prof_moe_ctx = 0u;
    g_inf.gemv_cycles += HAP_perf_get_pcycles() - eg0;
    if (g_inf.cfg.hc_mult > 1u) { g_inf.cur_hc_pending_y = g_inf.sc->moe_acc; }
    return AEE_SUCCESS;
}

static void htp_inf_push_sample_cand(uint32_t tok, float val, uint32_t kmax, uint32_t *cnt) {
    HTP_ASSERT(kmax >= 1u && kmax <= INF_SAMPLE_TOPK_MAX && cnt != NULL);
    HTP_ASSERT(*cnt <= kmax);
    if (*cnt < kmax) {
        g_inf.sc->samp_tok[*cnt] = tok;
        g_inf.sc->samp_val[*cnt] = val;
        *cnt += 1u;
        return;
    }
    uint32_t min_i = 0u;
    for (uint32_t i = 1u; i < kmax; ++i) {
        if (g_inf.sc->samp_val[i] < g_inf.sc->samp_val[min_i]) { min_i = i; }
    }
    if (val > g_inf.sc->samp_val[min_i]) {
        g_inf.sc->samp_tok[min_i] = tok;
        g_inf.sc->samp_val[min_i] = val;
    }
}

static uint32_t htp_inf_finish_sample(
    uint32_t cand_cnt,
    uint32_t best_tok,
    float best_val,
    float *top_val_out
) {
    const float temp = htp_f32_from_bits(g_inf.cur_req.temperature_bits);
    HTP_ASSERT(top_val_out != NULL && cand_cnt >= 1u);
    *top_val_out = best_val;
    if (temp <= 1e-4f || g_inf.cur_req.top_k_sample <= 1u) {
        return best_tok;
    }
    float probs[INF_SAMPLE_TOPK_MAX];
    float sum = 0.0f;
    for (uint32_t i = 0u; i < cand_cnt; ++i) {
        probs[i] = htp_expf_pure((g_inf.sc->samp_val[i] - best_val) / temp);
        sum += probs[i];
    }
    uint64_t rng = g_inf.cur_req.rng_seed ^ ((uint64_t) g_inf.cur_pos << 32u);
    const float r = (float) (htp_xorshift64(&rng) & 0xFFFFFFULL) / 16777216.0f;
    float cdf = 0.0f;
    for (uint32_t i = 0u; i < cand_cnt; ++i) {
        cdf += probs[i] / ((sum > 0.0f) ? sum : 1.0f);
        if (r <= cdf || i + 1u == cand_cnt) {
            *top_val_out = g_inf.sc->samp_val[i];
            return g_inf.sc->samp_tok[i];
        }
    }
    HTP_ASSERT(best_tok < g_inf.cfg.vocab_size);
    return best_tok;
}

static void htp_inf_argmax_chunk(
    uint32_t row0,
    uint32_t cn,
    float *best_val,
    uint32_t *best_tok
) {
    HTP_ASSERT((cn % 32u) == 0u && best_val != NULL && best_tok != NULL);
    HTP_ASSERT(cn >= 32u && cn <= INF_SCRATCH_MAX_LOGITS);
    g_inf.cur_vec_a = g_inf_logits_l1;
    g_inf.cur_op_cols = row0;
    htp_inf_dispatch(INF_JOB_ARGMAX, cn / 32u, 0u);
    for (uint32_t wi = 0u; wi < g_inf.cur_nw; ++wi) {
        const float v = g_inf.sc->reduce_tmp[wi];
        const uint32_t tok = g_inf.sc->arg_tok[wi];
        if (v > *best_val || (v == *best_val && tok < *best_tok)) {
            *best_val = v;
            *best_tok = tok;
        }
    }
}

AEEResult htp_inf_run_lm_head_greedy(
    uint32_t *tok_out,
    float *logit_out,
    uint64_t *cksum_out
) {
    HTP_ASSERT(tok_out != NULL && logit_out != NULL && cksum_out != NULL);
    HTP_ASSERT(g_inf.xcache != NULL && (g_inf.cfg.vocab_size % 128u) == 0u);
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
    g_inf.cur_x_in = g_inf.sc->x_norm;
    g_inf.cur_suh = lbase + g_inf.cfg.lm_head.suh_off;
    g_inf.cur_svh = lbase + g_inf.cfg.lm_head.svh_off;
    const uint64_t tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_dispatch(INF_JOB_LM_HEAD_GREEDY, g_inf.num_workers, 0u);
    float best_val = -1e38f;
    uint32_t best_tok = 0u;
    for (uint32_t wi = 0u; wi < g_inf.cur_nw; ++wi) {
        const float v = g_inf.sc->reduce_tmp[wi];
        const uint32_t tok = g_inf.sc->arg_tok[wi];
        if (wi == 0u || v > best_val || (v == best_val && tok < best_tok)) {
            best_val = v;
            best_tok = tok;
        }
    }
    htp_inf_prof_mark(HTP_PROF_LM_HEAD_GEMV, tp, 1u);
    *cksum_out = 0ULL;
    *tok_out = htp_inf_finish_sample(1u, best_tok, best_val, logit_out);
    HTP_ASSERT(*tok_out < g_inf.cfg.vocab_size);
    return AEE_SUCCESS;
}

static AEEResult htp_inf_run_lm_head_and_sample(
    uint32_t *tok_out,
    float *logit_out,
    uint64_t *cksum_out
) {
    HTP_ASSERT(tok_out != NULL && logit_out != NULL && cksum_out != NULL);
    if (g_inf.cfg.hc_mult > 1u) {
        const AEEResult mrc = htp_inf_run_hc_mix(
            g_inf.cfg.final_hc_slab, &g_inf.cfg.final_hc, 0u, g_inf.sc->x_norm);
        if (mrc != AEE_SUCCESS) { return mrc; }
    } else if (g_inf.x_norm_ready == 0u) {
        const uint8_t *base = htp_inf_slab_ptr(g_inf.cfg.embed_slab_idx);
        if (base == NULL) { return AEE_ENOSUCHMAP; }
        const uint64_t tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
        htp_inf_run_rmsnorm(g_inf.sc->x_cur, (const float *) (base + g_inf.cfg.final_norm_off),
            g_inf.cfg.hidden_size, htp_f32_from_bits(g_inf.cfg.rms_eps_bits), g_inf.sc->x_norm);
        htp_inf_prof_mark(HTP_PROF_FINAL_RMSNORM, tp, 1u);
    }
    g_inf.x_norm_ready = 0u;
    uint64_t fnv = 0xCBF29CE484222325ULL;
    uint32_t best_tok = 0u, cand_cnt = 0u;
    float best_val = -1e30f;
    uint32_t kmax = g_inf.cur_req.top_k_sample;
    kmax = (kmax == 0u || kmax > INF_SAMPLE_TOPK_MAX) ? 1u : kmax;
    const uint32_t dump = ((g_inf.cur_req.flags & HTP_INFER_FLAG_DUMP_LOGITS) != 0u) ? 1u : 0u;
    const uint32_t no_sxc = ((g_inf.cur_req.flags & HTP_INFER_FLAG_NO_SHARED_XC) != 0u) ? 1u : 0u;
    if (dump == 0u && kmax == 1u && (g_inf.cfg.vocab_size % 128u) == 0u &&
        (g_inf.cfg.lm_head.cols_k / 128u) <= HTP_XCACHE_MAX_SK &&
        g_inf.xcache != NULL && no_sxc == 0u) {
        return htp_inf_run_lm_head_greedy(tok_out, logit_out, cksum_out);
    }
    float *logits_dst = (float *) (g_inf.state_buf + g_inf.layout.logits_off);
    for (uint32_t row0 = 0u; row0 < g_inf.cfg.vocab_size; row0 += INF_SCRATCH_MAX_LOGITS) {
        const uint32_t rem = g_inf.cfg.vocab_size - row0;
        const uint32_t cn = (rem >= INF_SCRATCH_MAX_LOGITS) ? INF_SCRATCH_MAX_LOGITS : rem;
        uint64_t tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
        const AEEResult rc = htp_inf_exl3_gemv_slice(
            &g_inf.cfg.lm_head, g_inf.sc->x_norm, row0 / 64u, cn, g_inf_logits_l1
        );
        htp_inf_prof_mark(HTP_PROF_LM_HEAD_GEMV, tp, 1u);
        if (rc != AEE_SUCCESS) { return rc; }
        tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
        if (dump == 0u && kmax == 1u) {
            htp_inf_argmax_chunk(row0, cn, &best_val, &best_tok);
        } else {
            for (uint32_t i = 0u; i < cn; ++i) {
                const float v = g_inf_logits_l1[i];
                fnv = (fnv ^ (uint64_t) htp_f32_to_bits(v)) * 0x100000001B3ULL;
                if (v > best_val) { best_val = v; best_tok = row0 + i; }
                if (kmax > 1u) { htp_inf_push_sample_cand(row0 + i, v, kmax, &cand_cnt); }
            }
            if (dump != 0u) { memcpy(logits_dst + row0, g_inf_logits_l1, cn * sizeof(float)); }
        }
        htp_inf_prof_mark(HTP_PROF_LM_HEAD_ARGMAX, tp, 1u);
    }
    if (dump != 0u) {
        htp_inf_cache_clean(logits_dst, g_inf.cfg.vocab_size * 4u, QURT_MEM_CACHE_FLUSH_INVALIDATE);
        __asm__ volatile("syncht" ::: "memory");
    }
    *cksum_out = (dump == 0u && kmax == 1u) ? 0ULL : fnv;
    *tok_out = htp_inf_finish_sample(
        (cand_cnt > 0u) ? cand_cnt : 1u, best_tok, best_val, logit_out
    );
    HTP_ASSERT(*tok_out < g_inf.cfg.vocab_size);
    return AEE_SUCCESS;
}

static AEEResult htp_inf_exec_step_body(htp_infer_resp_t *resp) {
    HTP_ASSERT(resp != NULL && g_inf.cur_req.token_id < g_inf.cfg.vocab_size);
    HTP_ASSERT(g_inf.cur_req.pos < g_inf.cfg.max_seq_len);
    g_inf.x_norm_ready = 0u;
    g_inf.cur_hc_pending_y = NULL;
    g_inf.cur_pos = g_inf.cur_req.pos;
    g_inf.cur_spoil = g_inf.cur_req.spoil_mask;
    g_inf.gemv_cycles = 0ULL;
    uint64_t attn_c = 0ULL, moe_c = 0ULL;
    const uint64_t q0 = HAP_perf_get_qtimer_count();
    const uint64_t c0 = HAP_perf_get_pcycles();
    if (g_inf.cfg.hc_mult > 1u) {
        for (uint32_t s = 0u; s < g_inf.cfg.hc_mult; ++s) {
            memcpy(g_inf.sc->x_streams + s * g_inf.cfg.hidden_size, g_inf.sc->x_cur,
                g_inf.cfg.hidden_size * sizeof(float));
        }
    }
    for (uint32_t li = 0u; li < g_inf.cfg.num_layers; ++li) {
        if (g_inf.cfg.ple.enabled != 0u && li == g_inf.cfg.ple.layer_idx) {
            if (g_inf.cur_hc_pending_y != NULL) {
                htp_inf_run_hc_apply(g_inf.cur_hc_pending_y);
                g_inf.cur_hc_pending_y = NULL;
            }
            const uint64_t tp = (g_inf.prof_en != 0u) ? HAP_perf_get_pcycles() : 0ULL;
            const AEEResult prc = htp_inf_run_ple_layer();
            htp_inf_prof_mark(HTP_PROF_PLE_TOTAL, tp, 1u);
            if (prc != AEE_SUCCESS) { return prc; }
        }
        const struct htp_layer_desc *ld = &g_inf.layers[li];
        const uint64_t t0 = HAP_perf_get_pcycles();
        AEEResult rc = (ld->layer_type == HTP_LAYER_GDN)
            ? htp_inf_run_gdn_layer(ld) : htp_inf_run_qsa_layer(ld);
        const uint64_t t1 = HAP_perf_get_pcycles();
        attn_c += t1 - t0;
        if (rc != AEE_SUCCESS) { return rc; }
        rc = htp_inf_run_moe_layer(ld);
        moe_c += HAP_perf_get_pcycles() - t1;
        if (rc != AEE_SUCCESS) { return rc; }
    }
    if ((g_inf.cfg.flags & HTP_MODEL_FLAG_MTP) != 0u) {
        if (g_inf.cur_hc_pending_y != NULL) {
            htp_inf_run_hc_apply(g_inf.cur_hc_pending_y);
            g_inf.cur_hc_pending_y = NULL;
        }
        memcpy(g_inf.state_buf + g_inf.mtp_lay.mtp_r_trunk_off, g_inf.sc->x_streams,
            (uint64_t) g_inf.cfg.hc_mult * g_inf.cfg.hidden_size * sizeof(float));
    }
    const uint64_t l0 = HAP_perf_get_pcycles();
    uint32_t next_tok = 0u;
    float top_l = 0.0f;
    uint64_t cksum = 0ULL;
    const AEEResult rc = ((g_inf.cur_req.flags & HTP_INFER_FLAG_SKIP_LM_HEAD) != 0u)
        ? AEE_SUCCESS : htp_inf_run_lm_head_and_sample(&next_tok, &top_l, &cksum);
    resp->lm_head_cycles = HAP_perf_get_pcycles() - l0;
    resp->total_cycles = HAP_perf_get_pcycles() - c0;
    resp->qtimer_ticks = HAP_perf_get_qtimer_count() - q0;
    resp->attn_cycles = attn_c;
    resp->moe_cycles = moe_c;
    const uint32_t gk = (uint32_t) (g_inf.gemv_cycles >> 10u);
    const uint64_t oc = (resp->total_cycles > g_inf.gemv_cycles)
        ? (resp->total_cycles - g_inf.gemv_cycles) : 0ULL;
    resp->reserved = ((uint64_t) ((uint32_t) (oc >> 10u)) << 32u) | (uint64_t) gk;
    resp->next_token_id = next_tok;
    resp->top_logit_bits = htp_f32_to_bits(top_l);
    resp->logits_checksum = cksum;
    HTP_ASSERT(rc != AEE_SUCCESS || next_tok < g_inf.cfg.vocab_size);
    return rc;
}

static AEEResult htp_inf_exec_step(htp_infer_resp_t *resp) {
    HTP_ASSERT(resp != NULL && g_inf.num_workers >= 1u);
    HTP_ASSERT(g_inf.active != 0u);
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
    const uint64_t te0 = (pe != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    if ((g_inf.cfg.flags & HTP_MODEL_FLAG_HOST_EMBED) != 0u) {
        uint8_t *inp = g_inf.state_buf + g_inf.layout.input_emb_off;
        uint8_t *plp = g_inf.state_buf + g_inf.layout.ple_emb_off;
        htp_inf_cache_clean(inp, g_inf.cfg.hidden_size * 4u, QURT_MEM_CACHE_INVALIDATE);
        htp_inf_cache_clean(plp, g_inf.cfg.hidden_size * 4u, QURT_MEM_CACHE_INVALIDATE);
        g_inf.cur_embed_src = (const float *) inp;
    } else {
        const uint8_t *eb = htp_inf_slab_ptr(g_inf.cfg.embed_slab_idx);
        if (eb == NULL) { return AEE_ENOSUCHMAP; }
        const uint64_t eoff = g_inf.cfg.embed_off +
            (uint64_t) g_inf.cur_req.token_id * g_inf.cfg.hidden_size * sizeof(float);
        g_inf.cur_embed_src = (const float *) (eb + eoff);
    }
    htp_inf_prof_mark(HTP_PROF_EMBED_CPY, te0, 1u);
    __atomic_store_n(&g_inf.job_gen, 0u, __ATOMIC_RELAXED);
    __atomic_store_n(&g_inf.step_spin, 1u, __ATOMIC_RELEASE);
    const uint64_t tl0 = (pe != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_dispatch(INF_JOB_HVX_LOCK, g_inf.num_workers, 0u);
    htp_inf_prof_mark(HTP_PROF_HVX_LOCK, tl0, 1u);
    g_inf.cur_embed_src = NULL;
    const AEEResult rc = htp_inf_exec_step_body(resp);
    const uint64_t tu0 = (pe != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    htp_inf_dispatch(INF_JOB_HVX_UNLOCK, g_inf.num_workers, 0u);
    htp_inf_prof_mark(HTP_PROF_HVX_LOCK, tu0, 1u);
    __atomic_store_n(&g_inf.step_spin, 0u, __ATOMIC_RELEASE);
    htp_inf_prof_mark(HTP_PROF_STEP_TOTAL, ts0, 1u);
    g_htp_prof_w0 = NULL;
    g_htp_prof_moe_ctx = 0u;
    if (pe != 0u && (g_inf.cur_req.flags & HTP_INFER_FLAG_DUMP_LOGITS) == 0u) {
        void *pdst = g_inf.state_buf + g_inf.layout.logits_off;
        memcpy(pdst, &g_inf.prof, sizeof(g_inf.prof));
        htp_inf_cache_clean(pdst, (uint32_t) sizeof(g_inf.prof), QURT_MEM_CACHE_FLUSH_INVALIDATE);
        __asm__ volatile("syncht" ::: "memory");
    }
    return rc;
}

static void htp_inf_init_rope_inv_freq(void) {
    const uint32_t hd = g_inf.cfg.qsa_head_dim;
    const uint32_t rot = (g_inf.cfg.qsa_rotary_dim > 0u) ? g_inf.cfg.qsa_rotary_dim : hd;
    HTP_ASSERT(hd <= 256u && rot <= hd && g_inf.sc != NULL);
    HTP_ASSERT(g_inf.cfg.max_seq_len > 0u);
    g_inf.rope_cached_pos = 0xFFFFFFFFu;
    g_inf.cur_qsa_half = 0u;
    g_inf.cur_qsa_rot_dim = rot;
    g_inf.cur_kv_int8 = ((g_inf.cfg.flags & HTP_MODEL_FLAG_KV_INT8) != 0u) ? 1u : 0u;
    if (rot < 2u || g_inf.cfg.qsa_rope_theta_x100 <= 100u) { return; }
    const float theta = (float) g_inf.cfg.qsa_rope_theta_x100 / 100.0f;
    const float log_th = htp_logf_pure(theta);
    const uint32_t half = rot / 2u;
    for (uint32_t i = 0u; i < half; ++i) {
        g_inf.rope_inv_freq[i] = htp_expf_pure(-((float) (2u * i) / (float) rot) * log_th);
    }
    g_inf.cur_qsa_half = half;
}

_Static_assert(
    1024u * 1024u + (uint32_t) HTP_MAX_WORKERS * INF_CHAIN_WORKER_VECS * 128u <= 2112u * 1024u,
    "chain_buf must fit cleanly before stage at 2112 KiB"
);
_Static_assert(
    2112u * 1024u + HTP_MAX_WORKERS * sizeof(struct htp_worker_stage) <= 3264u * 1024u,
    "stage must fit cleanly before sc/pf_shared_vtcm at 3264 KiB"
);
_Static_assert(
    3264u * 1024u + sizeof(struct htp_infer_vtcm_scratch) <= 4288u * 1024u,
    "sc must fit cleanly before xcache at 4288 KiB"
);
_Static_assert(
    4288u * 1024u + HTP_MAX_WORKERS * sizeof(struct htp_worker_xcache) <= 5440u * 1024u,
    "xcache must fit cleanly before pf_vtcm at 5440 KiB"
);

static AEEResult htp_inf_init_workers_and_vtcm(uint32_t num_workers) {
    HTP_ASSERT(num_workers >= 1u && num_workers <= HTP_MAX_WORKERS);
    uint8_t *vtcm = htp_inf_acquire_vtcm(&g_inf.vtcm_ctx_id, &g_inf.vtcm_kib);
    if (vtcm == NULL || g_inf.vtcm_kib < 6144u) {
        if (g_inf.vtcm_ctx_id != 0u) { (void) HAP_compute_res_release(g_inf.vtcm_ctx_id); }
        return AEE_ENOMEMORY;
    }
    g_inf.ws = (htp_vtcm_workspace_t *) vtcm;
    g_inf.chain_buf = (htp_vec_u *) (vtcm + 1024u * 1024u);
    g_inf.stage = (htp_worker_stage_t *) (vtcm + 2112u * 1024u);
    g_inf.sc = (struct htp_infer_vtcm_scratch *) (vtcm + 3264u * 1024u);
    g_inf.xcache = (struct htp_worker_xcache *) (vtcm + 4288u * 1024u);
    g_inf.pf_shared_vtcm = (g_inf.vtcm_kib >= 8192u) ? (vtcm + 3264u * 1024u) : NULL;
    g_inf.pf_vtcm = (g_inf.vtcm_kib >= 8192u)
        ? (htp_pf_worker_vtcm_t *) (vtcm + 5440u * 1024u) : NULL;
    htp_set_vtcm_chain_descs(NULL);
    htp_inf_init_rope_inv_freq();
    if (g_inf.chain_buf != NULL) {
        for (uint32_t w = 0u; w < num_workers; ++w) {
            htp_vec_u *cb = g_inf.chain_buf + (uint64_t) w * INF_CHAIN_WORKER_VECS;
            for (uint32_t s = 0u; s < 2u; ++s) {
                for (uint32_t k = 0u; k < 8u; ++k) {
                    memset(cb + s * INF_CHAIN_SLOT_VECS + k * HTP_TILE_SLOT_VECS + 64u,
                        0, sizeof(htp_vec_u));
                }
            }
        }
    }
    g_inf.num_workers = num_workers;
    qurt_anysignal_init(&g_inf.done_sig);
    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    prio = (prio < 1) ? 64 : ((prio > 254) ? 254 : prio);
    for (uint32_t i = 0u; i < num_workers; ++i) {
        qurt_thread_attr_t attr;
        char nm[16];
        memcpy(nm, "hi_w0", 6u);
        nm[4] = (char) ('0' + i);
        g_inf.workers[i].worker_id = i;
        qurt_anysignal_init(&g_inf.workers[i].wake_sig);
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_name(&attr, nm);
        qurt_thread_attr_set_stack_addr(&attr, g_inf_stacks[i]);
        qurt_thread_attr_set_stack_size(&attr, HTP_WORKER_STACK_BYTES);
        qurt_thread_attr_set_detachstate(&attr, QURT_THREAD_ATTR_CREATE_JOINABLE);
        qurt_thread_attr_set_priority(&attr, (unsigned short) prio);
        if (qurt_thread_create(&g_inf.workers[i].tid, &attr, htp_inf_worker_main,
                &g_inf.workers[i]) != QURT_EOK) {
            for (uint32_t k = 0u; k < i; ++k) {
                int jst = 0;
                (void) qurt_anysignal_set(&g_inf.workers[k].wake_sig, INF_SIG_EXIT);
                (void) qurt_thread_join(g_inf.workers[k].tid, &jst);
                qurt_anysignal_destroy(&g_inf.workers[k].wake_sig);
            }
            qurt_anysignal_destroy(&g_inf.workers[i].wake_sig);
            qurt_anysignal_destroy(&g_inf.done_sig);
            (void) HAP_compute_res_release(g_inf.vtcm_ctx_id);
            return AEE_EQURTTHREADCREATE;
        }
        g_inf.workers[i].active = 1u;
    }
    HTP_ASSERT(g_inf.ws != NULL && g_inf.sc != NULL);
    return AEE_SUCCESS;
}

static void htp_inf_teardown(void) {
    HTP_ASSERT(g_inf.num_workers <= HTP_MAX_WORKERS);
    for (uint32_t i = 0u; i < g_inf.num_workers; ++i) {
        if (g_inf.workers[i].active != 0u) {
            int jst = 0;
            (void) qurt_anysignal_set(&g_inf.workers[i].wake_sig, INF_SIG_EXIT);
            (void) qurt_thread_join(g_inf.workers[i].tid, &jst);
            qurt_anysignal_destroy(&g_inf.workers[i].wake_sig);
            g_inf.workers[i].active = 0u;
        }
    }
    htp_inf_unmap_all_slabs();
    htp_set_vtcm_chain_descs(NULL);
    qurt_anysignal_destroy(&g_inf.done_sig);
    if (g_inf.vtcm_ctx_id != 0u) { (void) HAP_compute_res_release(g_inf.vtcm_ctx_id); }
    if (HAP_power_destroy_client) { (void) HAP_power_destroy_client(&g_inf_pwr_tag); }
    memset(&g_inf, 0, sizeof(g_inf));
    HTP_ASSERT(g_inf.active == 0u);
}

static AEEResult htp_inf_parse_cfg_blob(const uint8_t *cfg_blob, int cfg_blobLen) {
    HTP_ASSERT(cfg_blob != NULL && cfg_blobLen >= (int) sizeof(struct htp_model_cfg));
    memcpy(&g_inf.cfg, cfg_blob, sizeof(g_inf.cfg));
    if (g_inf.cfg.magic != HTP_INFER_MAGIC || g_inf.cfg.version != HTP_INFER_VERSION ||
        g_inf.cfg.num_layers == 0u || g_inf.cfg.num_layers > HTP_INFER_MAX_LAYERS ||
        g_inf.cfg.num_slabs == 0u || g_inf.cfg.num_slabs > HTP_INFER_MAX_SLABS ||
        g_inf.cfg.hidden_size > INF_SCRATCH_MAX_H) {
        return AEE_EBADPARM;
    }
    const uint64_t l_off = sizeof(struct htp_model_cfg);
    const uint64_t s_off = l_off + (uint64_t) g_inf.cfg.num_layers * sizeof(struct htp_layer_desc);
    const uint64_t tot = s_off + (uint64_t) g_inf.cfg.num_slabs * sizeof(struct htp_slab_desc);
    if ((uint64_t) cfg_blobLen < tot) { return AEE_EBADPARM; }
    memcpy(g_inf.layers, cfg_blob + l_off,
        (size_t) g_inf.cfg.num_layers * sizeof(struct htp_layer_desc));
    for (uint32_t i = 0u; i < g_inf.cfg.num_slabs; ++i) {
        struct htp_slab_desc sd;
        memcpy(&sd, cfg_blob + s_off + (uint64_t) i * sizeof(sd), sizeof(sd));
        g_inf.slabs[i].fd = sd.fd;
        g_inf.slabs[i].flags = sd.flags;
        g_inf.slabs[i].size_bytes = sd.size_bytes;
    }
    g_inf.active_delayed_slab = -1;
    htp_compute_state_layout(&g_inf.cfg, &g_inf.layout);
    htp_compute_mtp_state_layout(&g_inf.cfg, &g_inf.layout, &g_inf.mtp_lay);
    g_inf.gdn_s_use_alt = 0u;
    g_inf.cur_qsa_use_mtp = 0u;
    g_inf.mtp_verify_mode = 0u;
    g_inf.cur_rope_pos_off = 0u;
    HTP_ASSERT(g_inf.layout.total_bytes > 0ULL);
    return AEE_SUCCESS;
}

static void htp_inf_mtp_sync_state(uint32_t zero_mem) {
    HTP_ASSERT(g_inf.state_buf != NULL && g_inf.mtp_lay.total_bytes > 0ULL);
    HTP_ASSERT(zero_mem <= 1u);
    const uint64_t s_tot = (uint64_t) g_inf.cfg.gdn_layers * g_inf.cfg.gdn_v_heads *
        g_inf.cfg.gdn_head_dim * g_inf.cfg.gdn_head_dim * 4ULL;
    const uint64_t kv_len = g_inf.mtp_lay.mtp_kv_end_off - g_inf.mtp_lay.mtp_qsa_k_off;
    const uint64_t r_len = (uint64_t) (HTP_MTP_MAX_VERIFY + 1u) *
        g_inf.cfg.hc_mult * g_inf.cfg.hidden_size * 4ULL;
    if (zero_mem != 0u) {
        g_inf.gdn_s_use_alt = 0u;
        memset(g_inf.state_buf + g_inf.mtp_lay.mtp_qsa_k_off, 0, kv_len + r_len);
        memset(g_inf.state_buf + g_inf.mtp_lay.mtp_gdn_s_alt_off, 0, s_tot);
        htp_inf_cache_clean(g_inf.state_buf + g_inf.mtp_lay.mtp_gdn_s_alt_off,
            (uint32_t) s_tot, QURT_MEM_CACHE_FLUSH_INVALIDATE);
    } else if (g_inf.gdn_s_use_alt != 0u) {
        htp_inf_cache_clean(g_inf.state_buf + g_inf.mtp_lay.mtp_gdn_s_alt_off,
            (uint32_t) s_tot, QURT_MEM_CACHE_INVALIDATE);
        memcpy(g_inf.state_buf + g_inf.layout.gdn_s_off,
            g_inf.state_buf + g_inf.mtp_lay.mtp_gdn_s_alt_off, s_tot);
        g_inf.gdn_s_use_alt = 0u;
    }
    htp_inf_cache_clean(g_inf.state_buf + g_inf.mtp_lay.mtp_qsa_k_off,
        (uint32_t) kv_len, QURT_MEM_CACHE_FLUSH_INVALIDATE);
}

static void htp_inf_reset_state(uint32_t zero_mem) {
    HTP_ASSERT(g_inf.state_buf != NULL && g_inf.layout.total_bytes > 0ULL);
    HTP_ASSERT(zero_mem <= 1u);
    g_inf.rope_cached_pos = 0xFFFFFFFFu;
    if ((g_inf.cfg.flags & HTP_MODEL_FLAG_MTP) != 0u) { htp_inf_mtp_sync_state(zero_mem); }
    if (g_inf.layout.logits_off > 0ULL) {
        if (zero_mem != 0u) { memset(g_inf.state_buf, 0, g_inf.layout.logits_off); }
        htp_inf_cache_clean(g_inf.state_buf, (uint32_t) g_inf.layout.logits_off,
            QURT_MEM_CACHE_FLUSH_INVALIDATE);
    }
}

static void htp_inf_publish_ready(uint32_t num_workers) {
    HTP_ASSERT(g_inf.ring != NULL && num_workers >= 1u);
    HTP_ASSERT(num_workers <= HTP_MAX_WORKERS);
    memset(g_inf.ring, 0, sizeof(*g_inf.ring));
    g_inf.ring->magic = HTP_INFER_MAGIC;
    g_inf.ring->vtcm_kib = g_inf.vtcm_kib;
    g_inf.ring->clk_mhz = g_inf.clk_mhz;
    g_inf.ring->active_workers = num_workers;
    g_inf.ring->init_status = AEE_SUCCESS;
    htp_inf_cache_clean(g_inf.ring, sizeof(*g_inf.ring), QURT_MEM_CACHE_FLUSH_INVALIDATE);
    __asm__ volatile("syncht" ::: "memory");
    __atomic_store_n(&g_inf.ring->dsp_ready, 1u, __ATOMIC_RELEASE);
    htp_inf_cache_clean((void *) g_inf.ring, 64u, QURT_MEM_CACHE_FLUSH_INVALIDATE);
    __asm__ volatile("syncht" ::: "memory");
}

static uint32_t htp_inf_dispatch_req(uint64_t *steps, uint64_t *cyc_sum) {
    HTP_ASSERT(steps != NULL && cyc_sum != NULL && g_inf.ring != NULL);
    struct htp_infer_resp rsp;
    memset(&rsp, 0, sizeof(rsp));
    rsp.magic = HTP_INFER_MAGIC;
    rsp.op = g_inf.cur_req.op;
    rsp.seq_id = g_inf.cur_req.seq_id;
    rsp.vtcm_kib = g_inf.vtcm_kib;
    rsp.clk_mhz = g_inf.clk_mhz;
    rsp.workers_used = g_inf.num_workers;
    if (g_inf.cur_req.magic != HTP_INFER_MAGIC) {
        rsp.status = AEE_EBADPARM;
    } else if (g_inf.cur_req.op == HTP_INFER_OP_RESET) {
        htp_inf_reset_state(1u);
        rsp.status = AEE_SUCCESS;
    } else if (g_inf.cur_req.op == HTP_INFER_OP_SYNC_STATE) {
        htp_inf_reset_state(0u);
        rsp.status = AEE_SUCCESS;
    } else if (g_inf.cur_req.op == HTP_INFER_OP_STEP) {
        rsp.status = htp_inf_exec_step(&rsp);
        *steps += 1ULL;
        *cyc_sum += rsp.total_cycles;
    } else if (g_inf.cur_req.op == HTP_INFER_OP_PREFILL) {
        rsp.status = htp_inf_exec_prefill(&rsp);
        *steps += (uint64_t) g_inf.cur_req.reserved[0];
        *cyc_sum += rsp.total_cycles;
    } else if (g_inf.cur_req.op == HTP_INFER_OP_MTP_DRAFT) {
        rsp.status = htp_inf_exec_mtp_draft(&rsp);
        *steps += 1ULL;
        *cyc_sum += rsp.total_cycles;
    } else if (g_inf.cur_req.op == HTP_INFER_OP_VERIFY) {
        rsp.status = htp_inf_exec_verify(&rsp);
        *steps += (uint64_t) g_inf.cur_req.reserved[0];
        *cyc_sum += rsp.total_cycles;
    } else if (g_inf.cur_req.op == HTP_INFER_OP_ROLLBACK) {
        rsp.status = htp_inf_exec_rollback(&rsp);
        *cyc_sum += rsp.total_cycles;
    } else {
        rsp.status = AEE_SUCCESS;
    }
    rsp.slab_maps = g_inf.slab_maps_cnt;
    g_inf.ring->resp = rsp;
    htp_inf_cache_clean(&g_inf.ring->resp, 192u, QURT_MEM_CACHE_FLUSH_INVALIDATE);
    __asm__ volatile("syncht" ::: "memory");
    return (g_inf.cur_req.op == HTP_INFER_OP_STOP) ? 1u : 0u;
}

AEEResult hexlight_htp_infer_ring_run(
    remote_handle64 h,
    uint32_t num_workers,
    const uint8_t *cfg_blob,
    int cfg_blobLen,
    uint8_t *ring_ctrl,
    int ring_ctrlLen,
    uint8_t *state_buf,
    int state_bufLen,
    uint64_t *steps_done,
    uint64_t *total_dsp_cycles
) {
    (void) h;
    if (cfg_blob == NULL || ring_ctrl == NULL || state_buf == NULL ||
        steps_done == NULL || total_dsp_cycles == NULL ||
        ring_ctrlLen < (int) sizeof(struct htp_infer_ring) ||
        cfg_blobLen < (int) sizeof(struct htp_model_cfg) ||
        num_workers == 0u || num_workers > HTP_MAX_WORKERS) {
        return AEE_EBADPARM;
    }
    if (g_inf.active != 0u) { return AEE_EITEMBUSY; }
    memset(&g_inf, 0, sizeof(g_inf));
    if (htp_inf_parse_cfg_blob(cfg_blob, cfg_blobLen) != AEE_SUCCESS ||
        (uint64_t) state_bufLen < g_inf.layout.total_bytes) {
        memset(&g_inf, 0, sizeof(g_inf));
        return AEE_EBADPARM;
    }
    g_inf.state_buf = state_buf;
    g_inf.state_len = (uint32_t) state_bufLen;
    g_inf.ring = (struct htp_infer_ring *) ring_ctrl;
    HTP_ASSERT(g_inf.state_buf != NULL && g_inf.ring != NULL);
    g_inf.clk_mhz = htp_inf_vote_peak_power();
    AEEResult rc = htp_inf_init_workers_and_vtcm(num_workers);
    if (rc != AEE_SUCCESS) { htp_inf_teardown(); return rc; }
    htp_inf_reset_state(0u);
    g_inf.active = 1u;
    htp_inf_publish_ready(num_workers);
    uint64_t steps = 0ULL, cyc_sum = 0ULL;
    uint32_t last_seq = 0u;
    for (;;) {
        htp_inf_cache_clean((const void *) &g_inf.ring->req_seq, 64u, QURT_MEM_CACHE_INVALIDATE);
        const uint32_t rseq = __atomic_load_n(&g_inf.ring->req_seq, __ATOMIC_ACQUIRE);
        if (rseq == last_seq) { continue; }
        htp_inf_cache_clean((const void *) &g_inf.ring->req,
            sizeof(g_inf.ring->req), QURT_MEM_CACHE_INVALIDATE);
        g_inf.cur_req = g_inf.ring->req;
        const uint32_t stop = htp_inf_dispatch_req(&steps, &cyc_sum);
        last_seq = rseq;
        __atomic_store_n(&g_inf.ring->resp_seq, rseq, __ATOMIC_RELEASE);
        htp_inf_cache_clean((void *) g_inf.ring, 64u, QURT_MEM_CACHE_FLUSH_INVALIDATE);
        __asm__ volatile("syncht" ::: "memory");
        if (stop != 0u) { break; }
    }
    htp_inf_teardown();
    HTP_ASSERT(steps_done != NULL && total_dsp_cycles != NULL);
    *steps_done = steps;
    *total_dsp_cycles = cyc_sum;
    return AEE_SUCCESS;
}
