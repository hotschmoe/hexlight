// Hexagon v81 CDSP hardware quirks, memory-island, UDMA, and addressing-limit probe.

#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

#include "hexlight_htp_iface.h"
#include "htp_v81_internal.h"

#define PROBE_MAX_THREADS 12u
#define PROBE_MAX_CHAIN 8u
#define PROBE_STACK_BYTES 16384u
#define PROBE_VTCM_TARGET (8u * 1024u * 1024u)
#define PROBE_QCFG_HMX_SPATIAL 0x78
#define PROBE_QCFG_HMX_DEPTH 0x7C
#define PROBE_CAL_ITERS 1000000u

union probe_desc_u {
    hexagon_udma_descriptor_type0_t t0;
    hexagon_udma_descriptor_type1_t t1;
    uint8_t raw[64];
} __attribute__((aligned(64)));

struct probe_worker_slot {
    qurt_thread_t tid;
    qurt_anysignal_t start_sig;
    uint32_t worker_id;
    uint32_t op;
    const uint8_t *ddr_base;
    uint8_t *vtcm_base;
    uint32_t chunk_bytes;
    uint32_t total_bytes;
    uint32_t stride_bytes;
    uint32_t iters;
    uint32_t flags;
    uint32_t roi_height;
    int32_t rc;
    uint64_t bytes_done;
    uint64_t checksum;
    uint64_t aux_u64;
};

struct probe_bench_ctx {
    struct probe_worker_slot workers[PROBE_MAX_THREADS];
    qurt_anysignal_t done_sig;
    uint32_t active_workers;
    uint8_t *shared_lut;
};

static uint32_t g_power_ctx_tag = 1u;
static struct probe_bench_ctx g_pctx;
__attribute__((aligned(16))) static uint8_t g_probe_stacks[PROBE_MAX_THREADS][PROBE_STACK_BYTES];
__attribute__((aligned(64))) static union probe_desc_u
    g_probe_descs[PROBE_MAX_THREADS][PROBE_MAX_CHAIN];

static inline void probe_syncht(void) {
    HTP_ASSERT(PROBE_MAX_THREADS == 12u);
    HTP_ASSERT(PROBE_MAX_CHAIN == 8u);
    __asm__ volatile("syncht" ::: "memory");
}

static void probe_apply_sysmon_hints(HAP_power_request_t *req, struct htp_hw_probe_info *info) {
    HTP_ASSERT(req != NULL && info != NULL);
    HTP_ASSERT(req->type == HAP_power_set_DCVS_v3);
    info->rc_prot_bus = sysmon_set_dcvs_v3_protected_bus_corners
        ? sysmon_set_dcvs_v3_protected_bus_corners(req, 1u) : (int32_t) AEE_EUNSUPPORTED;
    info->rc_ddr_perf = sysmon_set_ddr_perf_mode
        ? sysmon_set_ddr_perf_mode(req, 1u) : (int32_t) AEE_EUNSUPPORTED;
}

static uint32_t probe_vote_peak_power(struct htp_hw_probe_info *info) {
    HTP_ASSERT(info != NULL && g_power_ctx_tag == 1u);
    HTP_ASSERT(sizeof(HAP_power_request_t) == 120u);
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
    probe_apply_sysmon_hints(&req, info);
    info->rc_dcvs = HAP_power_set(&g_power_ctx_tag, &req);
    if (info->rc_dcvs != 0) {
        req.dcvs_v3.set_latency = 0u;
        req.dcvs_v3.set_sleep_disable = 0u;
        req.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_DISABLE;
        req.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_DISABLE;
        probe_apply_sysmon_hints(&req, info);
        info->rc_dcvs = HAP_power_set(&g_power_ctx_tag, &req);
    }
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HVX;
    req.hvx.power_up = 1u;
    info->rc_hvx = HAP_power_set(&g_power_ctx_tag, &req);
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HMX;
    req.hmx.power_up = 1u;
    info->rc_hmx = HAP_power_set(&g_power_ctx_tag, &req);
    HTP_ASSERT(req.type == HAP_power_set_HMX);
    return (info->rc_dcvs == 0) ? 1u : 0u;
}

static uint32_t probe_max_vtcm_bytes(unsigned char single_page) {
    static const uint32_t cands[7] = {
        8388608u, 7864320u, 7340032u, 6291456u, 4194304u, 2097152u, 1048576u
    };
    HTP_ASSERT(single_page <= 1u);
    HTP_ASSERT(sizeof(compute_res_attr_t) == 160u);
    for (uint32_t i = 0u; i < 7u; ++i) {
        compute_res_attr_t attr;
        memset(&attr, 0, sizeof(attr));
        if (HAP_compute_res_attr_init(&attr) != 0 ||
            HAP_compute_res_attr_set_vtcm_param(&attr, cands[i], single_page) != 0) {
            continue;
        }
        const unsigned int ctx = HAP_compute_res_acquire(&attr, 2000u);
        if (ctx != 0u) {
            void *p = HAP_compute_res_attr_get_vtcm_ptr(&attr);
            (void) HAP_compute_res_release(ctx);
            if (p != NULL) {
                return cands[i];
            }
        }
    }
    return 0u;
}

static void probe_query_clocks_and_vtcm(struct htp_hw_probe_info *info) {
    HTP_ASSERT(info != NULL);
    HTP_ASSERT(sizeof(HAP_power_response_t) == 16u);
    HAP_power_response_t rsp;
    memset(&rsp, 0, sizeof(rsp));
    rsp.type = HAP_power_get_clk_Freq;
    if (HAP_power_get(&g_power_ctx_tag, &rsp) == 0) { info->clk_freq_hz = rsp.clkFreqHz; }
    rsp.type = HAP_power_get_hmx_core_clk_Freq;
    if (HAP_power_get(&g_power_ctx_tag, &rsp) == 0) { info->hmx_clk_hz = rsp.clkFreqHz; }
    rsp.type = HAP_power_get_max_mips;
    if (HAP_power_get(&g_power_ctx_tag, &rsp) == 0) { info->max_mips = rsp.max_mips; }
    rsp.type = HAP_power_get_dcvsEnabled;
    if (HAP_power_get(&g_power_ctx_tag, &rsp) == 0) { info->dcvs_enabled = rsp.dcvsEnabled; }
    rsp.type = HAP_power_get_max_bus_bw;
    if (HAP_power_get(&g_power_ctx_tag, &rsp) == 0) { info->max_bus_bw = rsp.max_bus_bw; }
    compute_res_vtcm_page_t tot, avail;
    memset(&tot, 0, sizeof(tot));
    memset(&avail, 0, sizeof(avail));
    unsigned int tsz = 0u, asz = 0u;
    if (HAP_compute_res_query_VTCM(0u, &tsz, &tot, &asz, &avail) == 0) {
        info->vtcm_total_bytes = tsz;
        info->vtcm_avail_bytes = asz;
        info->vtcm_page0_sz = tot.page_list[0].page_size;
        info->vtcm_page0_cnt = tot.page_list[0].num_pages;
    }
    info->vtcm_max_multi_bytes = probe_max_vtcm_bytes(0u);
    info->vtcm_max_single_bytes = probe_max_vtcm_bytes(1u);
    HTP_ASSERT(info->vtcm_max_single_bytes <= info->vtcm_max_multi_bytes);
}

static void probe_query_misc_hw(struct htp_hw_probe_info *info) {
    HTP_ASSERT(info != NULL);
    HTP_ASSERT(sizeof(struct HAP_mem_stats) == 40u);
    info->l2_cachelock_total = HAP_query_total_cachelock
        ? (uint32_t) HAP_query_total_cachelock() : 0u;
    info->l2_cachelock_avail = HAP_query_avail_cachelock
        ? (uint32_t) HAP_query_avail_cachelock() : 0u;
    if (crm_query_l2tcm) { (void) crm_query_l2tcm(&info->l2tcm_bytes); }
    if (crm_query_capability) { (void) crm_query_capability(1u, &info->crm_preempt_cap); }
    if (qurt_system_config_get) {
        (void) qurt_system_config_get(PROBE_QCFG_HMX_SPATIAL, &info->hmx_spatial);
        (void) qurt_system_config_get(PROBE_QCFG_HMX_DEPTH, &info->hmx_depth);
    }
    qurt_sysenv_max_hthreads_t mhwt = {0u};
    if (qurt_sysenv_get_max_hw_threads(&mhwt) == QURT_EOK) {
        info->hw_threads_max = mhwt.max_hthreads;
    }
    if (qurt_sysenv_get_hw_threads) { (void) qurt_sysenv_get_hw_threads(&info->hw_threads_active); }
    if (qurt_sysenv_get_arch_version) { (void) qurt_sysenv_get_arch_version(&info->arch_version); }
    info->hvx_units = ((uint32_t) qurt_hvx_get_units() >> 8u) & 0xFFu;
    info->hmx_trylock_rc = qurt_hmx_try_lock ? qurt_hmx_try_lock() : -99;
    if (info->hmx_trylock_rc == 0 && qurt_hmx_unlock) { (void) qurt_hmx_unlock(); }
    if (qurt_physmem_get_addr_width) {
        unsigned aw32 = 0u, sw32 = 0u, aw39 = 0u, sw39 = 0u;
        (void) qurt_physmem_get_addr_width(0u, &aw32, &sw32);
        (void) qurt_physmem_get_addr_width(1u, &aw39, &sw39);
        info->addr_width_32 = aw32;
        info->addr_width_39 = aw39;
        info->sid_width_39 = sw39;
    }
    struct HAP_mem_stats hs;
    memset(&hs, 0, sizeof(hs));
    if (HAP_mem_get_stats(&hs) == 0) {
        info->heap_free_bytes = hs.bytes_free;
        info->heap_used_bytes = hs.bytes_used;
    }
    HTP_ASSERT(info->hw_threads_max > 0u && info->hvx_units > 0u);
}

AEEResult hexlight_htp_hw_probe_info(
    remote_handle64 h,
    uint32_t power_mode,
    uint8_t *info_out,
    int info_outLen
) {
    (void) h;
    if (info_out == NULL || info_outLen < (int) sizeof(struct htp_hw_probe_info)) {
        return AEE_EBADPARM;
    }
    HTP_ASSERT(sizeof(struct htp_hw_probe_info) == 160u);
    HTP_ASSERT(power_mode <= 2u);
    struct htp_hw_probe_info info;
    memset(&info, 0, sizeof(info));
    if (power_mode == 1u) {
        (void) probe_vote_peak_power(&info);
    } else if (power_mode == 2u && HAP_power_destroy_client) {
        info.rc_dcvs = HAP_power_destroy_client(&g_power_ctx_tag);
    }
    probe_query_clocks_and_vtcm(&info);
    probe_query_misc_hw(&info);
    volatile uint32_t sink = 1u;
    const uint64_t q0 = HAP_perf_get_qtimer_count();
    const uint64_t c0 = HAP_perf_get_pcycles();
    for (uint32_t i = 0u; i < PROBE_CAL_ITERS; ++i) {
        sink = sink * 1664525u + 1013904223u;
    }
    info.cal_pcycles = HAP_perf_get_pcycles() - c0 + (sink & 0u);
    info.cal_qtimer_ticks = HAP_perf_get_qtimer_count() - q0;
    HTP_ASSERT(info.cal_pcycles > 0ULL && sizeof(info) == 160u);
    memcpy(info_out, &info, sizeof(info));
    return AEE_SUCCESS;
}

__attribute__((noinline))
static uint64_t probe_hvx_read_loop(
    const uint8_t *base,
    uint32_t bytes_span,
    uint32_t stride_bytes,
    uint32_t iters,
    uint32_t use_l2fetch
) {
    HTP_ASSERT(base != NULL && (bytes_span % 128u) == 0u);
    HTP_ASSERT(stride_bytes >= 128u && iters > 0u);
    const uint32_t step = (stride_bytes > 128u) ? stride_bytes : 128u;
    HVX_Vector v_acc = Q6_V_vzero();
    for (uint32_t it = 0u; it < iters; ++it) {
        if (use_l2fetch != 0u && step == 128u && bytes_span <= 65536u) {
            const uint64_t ctrl = ((uint64_t) bytes_span << 16u) | 1ULL;
            Q6_l2fetch_AP((void *) base, ctrl);
        }
        const uint8_t *p = base;
        const uint8_t *end = base + bytes_span;
        if (use_l2fetch != 0u && step == 128u) {
            while (p + 2048u <= end) {
                if (p + 4096u <= end) {
                    const uint64_t c = (2048ULL << 16u) | 1ULL;
                    Q6_l2fetch_AP((void *) (p + 2048u), c);
                }
                for (uint32_t s = 0u; s < 16u; ++s) {
                    v_acc = Q6_V_vxor_VV(v_acc, *((const HVX_Vector *) (p + s * 128u)));
                }
                p += 2048u;
            }
        }
        while (p < end) {
            v_acc = Q6_V_vxor_VV(v_acc, *((const HVX_Vector *) p));
            p += step;
        }
    }
    htp_vec_u u;
    u.v = v_acc;
    HTP_ASSERT(bytes_span > 0u && step > 0u);
    return ((uint64_t) u.w[0] << 32u) | u.w[1] | 1ULL;
}

__attribute__((noinline))
static uint64_t probe_hvx_write_loop(
    uint8_t *base,
    uint32_t bytes_span,
    uint32_t stride_bytes,
    uint32_t iters
) {
    HTP_ASSERT(base != NULL && (bytes_span % 128u) == 0u);
    HTP_ASSERT(stride_bytes >= 128u && iters > 0u);
    const uint32_t step = (stride_bytes > 128u) ? stride_bytes : 128u;
    const HVX_Vector v_pat = Q6_V_vsplat_R(0x5A5A3C3C);
    HVX_Vector *vp = (HVX_Vector *) base;
    for (uint32_t it = 0u; it < iters; ++it) {
        uint8_t *p = base;
        uint8_t *end = base + bytes_span;
        while (p < end) {
            *((HVX_Vector *) p) = v_pat;
            p += step;
        }
    }
    HTP_ASSERT(vp != NULL && bytes_span > 0u);
    return (uint64_t) (uintptr_t) vp;
}

__attribute__((noinline))
static uint64_t probe_hvx_copy_loop(
    uint8_t *dst,
    const uint8_t *src,
    uint32_t bytes_span,
    uint32_t iters
) {
    HTP_ASSERT(dst != NULL && src != NULL);
    HTP_ASSERT((bytes_span % 256u) == 0u && iters > 0u);
    HVX_Vector v_acc = Q6_V_vzero();
    for (uint32_t it = 0u; it < iters; ++it) {
        for (uint32_t off = 0u; off < bytes_span; off += 128u) {
            const HVX_Vector v = *((const HVX_Vector *) (src + off));
            *((HVX_Vector *) (dst + off)) = v;
            v_acc = Q6_V_vxor_VV(v_acc, v);
        }
    }
    htp_vec_u u;
    u.v = v_acc;
    HTP_ASSERT((bytes_span % 256u) == 0u);
    return ((uint64_t) u.w[0] << 32u) | u.w[3] | 1ULL;
}

static void probe_fill_desc0(
    union probe_desc_u *d,
    void *next,
    void *src,
    void *dst,
    uint32_t len_b,
    uint32_t bypass_s,
    uint32_t bp_d
) {
    HTP_ASSERT(d != NULL && src != NULL && dst != NULL);
    HTP_ASSERT(len_b > 0u && len_b < (1u << 24u));
    memset(d, 0, sizeof(*d));
    d->t0.next = next;
    d->t0.length = len_b;
    d->t0.srcbypass = bypass_s;
    d->t0.dstbypass = bp_d;
    d->t0.src = src;
    d->t0.dst = dst;
    Q6_dccleana_A(d);
}

static int32_t probe_run_udma_1d_worker(struct probe_worker_slot *w) {
    HTP_ASSERT(w != NULL && w->vtcm_base != NULL);
    HTP_ASSERT(w->worker_id < PROBE_MAX_THREADS && w->chunk_bytes > 0u);
    const uint32_t chain = ((w->flags & HTP_BENCH_FLAG_CHAIN8) != 0u) ? PROBE_MAX_CHAIN : 1u;
    const uint32_t bp = ((w->flags & HTP_BENCH_FLAG_BYPASS) != 0u) ? 1u : 0u;
    const uint32_t to_ddr = (w->op == HTP_BENCH_UDMA_VTCM_TO_DDR) ? 1u : 0u;
    const uint32_t vtcm_xfer = (w->op == HTP_BENCH_VTCM_UDMA_COPY) ? 1u : 0u;
    HTP_ASSERT(vtcm_xfer != 0u || w->ddr_base != NULL);
    const uint32_t step = w->chunk_bytes * chain;
    uint32_t pos = 0u;
    (void) Q6_R_dmpause();
    for (uint32_t it = 0u; it < w->iters; ++it) {
        if (pos + step > w->total_bytes) { pos = 0u; }
        for (uint32_t k = 0u; k < chain; ++k) {
            union probe_desc_u *d = &g_probe_descs[w->worker_id][k];
            const uint8_t *ddr_p = (vtcm_xfer != 0u)
                ? NULL : (w->ddr_base + pos + k * w->chunk_bytes);
            void *src = vtcm_xfer ? (void *) (w->vtcm_base + k * w->chunk_bytes)
                : (to_ddr ? (void *) (w->vtcm_base + k * w->chunk_bytes) : (void *) ddr_p);
            void *dst = vtcm_xfer ? (void *) (w->vtcm_base + w->roi_height + k * w->chunk_bytes)
                : (to_ddr ? (void *) ddr_p : (void *) (w->vtcm_base + k * w->chunk_bytes));
            void *nxt = (k + 1u < chain) ? (void *) &g_probe_descs[w->worker_id][k + 1u] : NULL;
            probe_fill_desc0(d, nxt, src, dst, w->chunk_bytes, to_ddr ? 0u : bp, to_ddr ? bp : 0u);
        }
        probe_syncht();
        Q6_dmstart_A(&g_probe_descs[w->worker_id][0]);
        const uint32_t st = Q6_R_dmwait();
        if (st != 0u) { return (int32_t) st; }
        pos += step;
    }
    w->bytes_done = (uint64_t) w->iters * step;
    HTP_ASSERT(w->bytes_done > 0ULL);
    return 0;
}

static int32_t probe_run_udma_2d_worker(struct probe_worker_slot *w) {
    HTP_ASSERT(w != NULL && w->ddr_base != NULL && w->vtcm_base != NULL);
    HTP_ASSERT(w->roi_height > 0u && w->stride_bytes >= w->chunk_bytes);
    const uint32_t bp = ((w->flags & HTP_BENCH_FLAG_BYPASS) != 0u) ? 1u : 0u;
    (void) Q6_R_dmpause();
    union probe_desc_u *d = &g_probe_descs[w->worker_id][0];
    for (uint32_t it = 0u; it < w->iters; ++it) {
        memset(d, 0, sizeof(*d));
        d->t1.desctype = 1u;
        d->t1.srcbypass = bp;
        d->t1.src = (void *) w->ddr_base;
        d->t1.dst = (void *) w->vtcm_base;
        d->t1.roiwidth = w->chunk_bytes & 0xFFFFu;
        d->t1.roiheight = w->roi_height & 0xFFFFu;
        d->t1.srcstride = w->stride_bytes & 0xFFFFu;
        d->t1.dststride = w->chunk_bytes & 0xFFFFu;
        Q6_dccleana_A(d);
        probe_syncht();
        Q6_dmstart_A(d);
        const uint32_t st = Q6_R_dmwait();
        if (st != 0u) { return (int32_t) st; }
    }
    w->bytes_done = (uint64_t) w->iters * w->chunk_bytes * w->roi_height;
    HTP_ASSERT(w->bytes_done > 0ULL);
    return 0;
}

static void probe_fill_mul1_lut(uint16_t *lut, uint32_t count) {
    HTP_ASSERT(lut != NULL && count > 0u);
    HTP_ASSERT((((uintptr_t) lut) & 127u) == 0u);
    for (uint32_t s = 0u; s < count; ++s) {
        const uint32_t p = s * HTP_EXL3_MUL1_CONST;
        const uint32_t bs =
            (p & 255u) + ((p >> 8u) & 255u) + ((p >> 16u) & 255u) + ((p >> 24u) & 255u);
        lut[s] = (uint16_t) (bs >> 2u);
    }
    HTP_ASSERT(lut[0] == 0u);
}

static inline uint64_t probe_hvx_cksum64(HVX_Vector v) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    const uint32_t hi = (uint32_t) Q6_R_vextract_VR(v, 0);
    const uint32_t lo = (uint32_t) Q6_R_vextract_VR(v, 4);
    return ((uint64_t) hi << 32u) | (uint64_t) lo;
}

static uint64_t probe_xor_vecs_cksum(const HVX_Vector *v, uint32_t n) {
    HTP_ASSERT(v != NULL && n > 0u);
    HTP_ASSERT((((uintptr_t) v) & 127u) == 0u);
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t i = 0u; i < n; ++i) { acc = Q6_V_vxor_VV(acc, v[i]); }
    return probe_hvx_cksum64(acc);
}

__attribute__((noinline))
static uint64_t probe_vgather_ww_loop(
    const HVX_Vector *c_in,
    HVX_Vector *v_tmp,
    HVX_Vector *out_v,
    uint32_t lut_base,
    uint32_t iters
) {
    HTP_ASSERT(c_in != NULL && v_tmp != NULL && out_v != NULL);
    HTP_ASSERT(lut_base != 0u && iters > 0u);
    for (uint32_t it = 0u; it < iters; ++it) {
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t b = g * 4u;
            const HVX_Vector s0 = Q6_Vw_vasl_VwR(c_in[b + 0u], 1);
            const HVX_Vector s1 = Q6_Vw_vasl_VwR(c_in[b + 1u], 1);
            const HVX_Vector s2 = Q6_Vw_vasl_VwR(c_in[b + 2u], 1);
            const HVX_Vector s3 = Q6_Vw_vasl_VwR(c_in[b + 3u], 1);
            Q6_vgather_ARMWw(&v_tmp[0], (int) lut_base, 131071, Q6_W_vcombine_VV(s1, s0));
            Q6_vgather_ARMWw(&v_tmp[1], (int) lut_base, 131071, Q6_W_vcombine_VV(s3, s2));
            out_v[g] = Q6_Vb_vpacke_VhVh(v_tmp[1], v_tmp[0]);
        }
    }
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    return probe_xor_vecs_cksum(out_v, 8u);
}

__attribute__((noinline))
static uint64_t probe_vmpyie_decode_loop(
    const HVX_Vector *c_in,
    HVX_Vector *out_v,
    uint32_t iters
) {
    HTP_ASSERT(c_in != NULL && out_v != NULL && iters > 0u);
    HTP_ASSERT(HTP_EXL3_MUL1_CONST != 0u);
    const HVX_Vector m = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    for (uint32_t it = 0u; it < iters; ++it) {
        for (uint32_t g = 0u; g < 8u; ++g) {
            const uint32_t b = g * 4u;
            const HVX_Vector b0 = Q6_Vuw_vrmpy_VubRub(
                Q6_Vw_vmpyie_VwVuh(m, c_in[b + 0u]), 0x01010101
            );
            const HVX_Vector b1 = Q6_Vuw_vrmpy_VubRub(
                Q6_Vw_vmpyie_VwVuh(m, c_in[b + 1u]), 0x01010101
            );
            const HVX_Vector b2 = Q6_Vuw_vrmpy_VubRub(
                Q6_Vw_vmpyie_VwVuh(m, c_in[b + 2u]), 0x01010101
            );
            const HVX_Vector b3 = Q6_Vuw_vrmpy_VubRub(
                Q6_Vw_vmpyie_VwVuh(m, c_in[b + 3u]), 0x01010101
            );
            const HVX_Vector p02 = Q6_Vh_vshuffe_VhVh(b2, b0);
            const HVX_Vector p13 = Q6_Vh_vshuffe_VhVh(b3, b1);
            out_v[g] = Q6_Vub_vasr_VuhVuhR_sat(p13, p02, 2);
        }
    }
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    return probe_xor_vecs_cksum(out_v, 8u);
}

__attribute__((noinline))
static uint64_t probe_vgather_mh_loop(
    const HVX_Vector *c_in,
    HVX_Vector *out_v,
    uint32_t lut_base,
    uint32_t iters
) {
    HTP_ASSERT(c_in != NULL && out_v != NULL);
    HTP_ASSERT(lut_base != 0u && iters > 0u);
    const HVX_Vector mask = Q6_V_vsplat_R(0x7FFF7FFF);
    for (uint32_t it = 0u; it < iters; ++it) {
        for (uint32_t g = 0u; g < 8u; ++g) {
            const HVX_Vector off0 = Q6_Vh_vasl_VhR(Q6_V_vand_VV(c_in[g * 2u + 0u], mask), 1);
            const HVX_Vector off1 = Q6_Vh_vasl_VhR(Q6_V_vand_VV(c_in[g * 2u + 1u], mask), 1);
            Q6_vgather_ARMVh(&out_v[g * 2u + 0u], (int) lut_base, 65535, off0);
            Q6_vgather_ARMVh(&out_v[g * 2u + 1u], (int) lut_base, 65535, off1);
        }
    }
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    return probe_xor_vecs_cksum(out_v, 16u);
}

static void probe_run_vgather_mul1_worker(struct probe_worker_slot *w) {
    HTP_ASSERT(w != NULL && w->vtcm_base != NULL && w->iters > 0u);
    HTP_ASSERT(w->flags <= 3u);
    uint32_t *cin32 = (uint32_t *) w->vtcm_base;
    for (uint32_t i = 0u; i < 32u * 32u; ++i) {
        cin32[i] = ((i * 2654435761u) + w->worker_id) & 0xFFFFu;
    }
    HVX_Vector *c_in = (HVX_Vector *) cin32;
    HVX_Vector *out_v = (HVX_Vector *) (w->vtcm_base + 4096u);
    HVX_Vector *v_tmp = (HVX_Vector *) (w->vtcm_base + 8192u);
    uint32_t lut_addr = (uint32_t) (uintptr_t) g_pctx.shared_lut;
    if (w->flags == 2u) {
        const uint32_t stag = (w->worker_id & 7u) * 512u;
        uint16_t *priv = (uint16_t *) (w->vtcm_base + 16384u + stag);
        probe_fill_mul1_lut(priv, 65536u);
        lut_addr = (uint32_t) (uintptr_t) priv;
    }
    if (w->flags == 0u) {
        w->checksum = probe_vmpyie_decode_loop(c_in, out_v, w->iters);
    } else if (w->flags == 3u) {
        w->checksum = probe_vgather_mh_loop(c_in, out_v, lut_addr, w->iters);
    } else {
        w->checksum = probe_vgather_ww_loop(c_in, v_tmp, out_v, lut_addr, w->iters);
        const htp_vec_u *u0 = (const htp_vec_u *) v_tmp;
        w->aux_u64 = ((uint64_t) u0[0].w[0] << 32u) | u0[0].w[1];
    }
    w->bytes_done = (uint64_t) w->iters * 8192ULL;
    HTP_ASSERT(w->bytes_done > 0ULL);
}

static inline HVX_Vector probe_decode_quad_u8(
    HVX_Vector st0,
    HVX_Vector st1,
    HVX_Vector st2,
    HVX_Vector st3,
    HVX_Vector m
) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(HTP_EXL3_MUL1_CONST != 0u);
    const HVX_Vector b0 = Q6_Vuw_vrmpy_VubRub(Q6_Vw_vmpyie_VwVuh(m, st0), 0x01010101);
    const HVX_Vector b1 = Q6_Vuw_vrmpy_VubRub(Q6_Vw_vmpyie_VwVuh(m, st1), 0x01010101);
    const HVX_Vector b2 = Q6_Vuw_vrmpy_VubRub(Q6_Vw_vmpyie_VwVuh(m, st2), 0x01010101);
    const HVX_Vector b3 = Q6_Vuw_vrmpy_VubRub(Q6_Vw_vmpyie_VwVuh(m, st3), 0x01010101);
    return Q6_Vub_vasr_VuhVuhR_sat(
        Q6_Vh_vshuffe_VhVh(b3, b1), Q6_Vh_vshuffe_VhVh(b2, b0), 2
    );
}

static inline HVX_Vector probe_exl3_m1_quad(
    HVX_Vector iacc,
    HVX_Vector st0,
    HVX_Vector st1,
    HVX_Vector st2,
    HVX_Vector st3,
    HVX_Vector vx,
    HVX_Vector m
) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(HTP_EXL3_MUL1_CONST != 0u);
    const HVX_Vector wp = probe_decode_quad_u8(st0, st1, st2, st3, m);
    return Q6_Vw_vadd_VwVw(iacc, Q6_Vw_vrmpy_VubVb(wp, vx));
}

static inline __attribute__((always_inline)) void probe_m2_accum(
    HVX_Vector *r0,
    HVX_Vector *r1,
    HVX_Vector st0,
    HVX_Vector st1,
    HVX_Vector st2,
    HVX_Vector st3,
    HVX_Vector x0,
    HVX_Vector x1,
    HVX_Vector mc
) {
    HTP_ASSERT(r0 != NULL && r1 != NULL);
    HTP_ASSERT(HTP_EXL3_MUL1_CONST != 0u);
    const HVX_Vector q = probe_decode_quad_u8(st0, st1, st2, st3, mc);
    *r0 = Q6_Vw_vadd_VwVw(*r0, Q6_Vw_vrmpy_VubVb(q, x0));
    *r1 = Q6_Vw_vadd_VwVw(*r1, Q6_Vw_vrmpy_VubVb(q, x1));
}

static inline __attribute__((always_inline)) void probe_m4_accum(
    HVX_Vector *r0,
    HVX_Vector *r1,
    HVX_Vector *r2,
    HVX_Vector *r3,
    HVX_Vector st0,
    HVX_Vector st1,
    HVX_Vector st2,
    HVX_Vector st3,
    const volatile HVX_Vector *vx,
    uint32_t lane,
    HVX_Vector mc
) {
    HTP_ASSERT(r0 != NULL && r1 != NULL && r2 != NULL && r3 != NULL);
    HTP_ASSERT(vx != NULL && lane < 4u);
    const HVX_Vector q = probe_decode_quad_u8(st0, st1, st2, st3, mc);
    *r0 = Q6_Vw_vadd_VwVw(*r0, Q6_Vw_vrmpy_VubVb(q, vx[lane]));
    *r1 = Q6_Vw_vadd_VwVw(*r1, Q6_Vw_vrmpy_VubVb(q, vx[lane + 4u]));
    *r2 = Q6_Vw_vadd_VwVw(*r2, Q6_Vw_vrmpy_VubVb(q, vx[lane + 8u]));
    *r3 = Q6_Vw_vadd_VwVw(*r3, Q6_Vw_vrmpy_VubVb(q, vx[lane + 12u]));
}

static inline __attribute__((always_inline)) void probe_accum_out4_half(
    HVX_Vector *out_v,
    uint32_t c0,
    uint32_t odd,
    HVX_Vector r0,
    HVX_Vector r1,
    HVX_Vector r2,
    HVX_Vector r3
) {
    HTP_ASSERT(out_v != NULL && c0 < 8u);
    HTP_ASSERT(odd <= 1u);
    const uint32_t o = 2u * c0 + odd;
    out_v[0u + o] = Q6_Vw_vadd_VwVw(out_v[0u + o], r0);
    out_v[16u + o] = Q6_Vw_vadd_VwVw(out_v[16u + o], r1);
    out_v[32u + o] = Q6_Vw_vadd_VwVw(out_v[32u + o], r2);
    out_v[48u + o] = Q6_Vw_vadd_VwVw(out_v[48u + o], r3);
}

static inline __attribute__((always_inline)) void probe_m4_even_c0(
    const htp_vec_u *wp,
    HVX_Vector w0,
    const volatile HVX_Vector *vx,
    HVX_Vector mc,
    HVX_Vector *out_v,
    uint32_t c0
) {
    HTP_ASSERT(wp != NULL && vx != NULL && out_v != NULL);
    HTP_ASSERT(c0 < 8u);
    const HVX_Vector w1 = wp[0].v, w2 = wp[1].v, w3 = wp[2].v;
    const HVX_Vector m01 = Q6_Vh_vshuffe_VhVh(w0, Q6_Vuw_vlsr_VuwR(w1, 16));
    const HVX_Vector m12 = Q6_Vh_vshuffe_VhVh(w1, Q6_Vuw_vlsr_VuwR(w2, 16));
    const HVX_Vector m23 = Q6_Vh_vshuffe_VhVh(w2, Q6_Vuw_vlsr_VuwR(w3, 16));
    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
    probe_m4_accum(&a0, &a1, &a2, &a3, Q6_Vuw_vlsr_VuwR(m01, 13), Q6_Vuw_vlsr_VuwR(m01, 10),
        Q6_Vuw_vlsr_VuwR(m01, 7), Q6_Vuw_vlsr_VuwR(m01, 4), vx, 0u, mc);
    probe_m4_accum(&a0, &a1, &a2, &a3, Q6_Vuw_vlsr_VuwR(w1, 5), Q6_Vuw_vlsr_VuwR(w1, 2),
        Q6_Vuw_vlsr_VuwR(m12, 15), Q6_Vuw_vlsr_VuwR(m12, 12), vx, 1u, mc);
    probe_m4_accum(&a0, &a1, &a2, &a3, Q6_Vuw_vlsr_VuwR(w2, 13), Q6_Vuw_vlsr_VuwR(w2, 10),
        Q6_Vuw_vlsr_VuwR(w2, 7), Q6_Vuw_vlsr_VuwR(w2, 4), vx, 2u, mc);
    probe_m4_accum(&a0, &a1, &a2, &a3, Q6_Vuw_vlsr_VuwR(m23, 5), Q6_Vuw_vlsr_VuwR(m23, 2),
        Q6_Vuw_vlsr_VuwR(w3, 15), Q6_Vuw_vlsr_VuwR(w3, 12), vx, 3u, mc);
    probe_accum_out4_half(out_v, c0, 0u, a0, a1, a2, a3);
}

static inline __attribute__((always_inline)) HVX_Vector probe_m4_odd_c0(
    const htp_vec_u *wp,
    HVX_Vector w0,
    const volatile HVX_Vector *vx,
    HVX_Vector mc,
    HVX_Vector *out_v,
    uint32_t c0
) {
    HTP_ASSERT(wp != NULL && vx != NULL && out_v != NULL);
    HTP_ASSERT(c0 < 8u);
    const HVX_Vector w1 = wp[0].v, w2 = wp[1].v, w3 = wp[2].v;
    const HVX_Vector m01 = Q6_Vh_vshuffe_VhVh(w0, Q6_Vuw_vlsr_VuwR(w1, 16));
    const HVX_Vector m12 = Q6_Vh_vshuffe_VhVh(w1, Q6_Vuw_vlsr_VuwR(w2, 16));
    const HVX_Vector m23 = Q6_Vh_vshuffe_VhVh(w2, Q6_Vuw_vlsr_VuwR(w3, 16));
    HVX_Vector b0 = Q6_V_vzero(), b1 = Q6_V_vzero(), b2 = Q6_V_vzero(), b3 = Q6_V_vzero();
    probe_m4_accum(&b0, &b1, &b2, &b3, Q6_Vuw_vlsr_VuwR(m01, 1), Q6_Vuw_vlsr_VuwR(w1, 14),
        Q6_Vuw_vlsr_VuwR(w1, 11), Q6_Vuw_vlsr_VuwR(w1, 8), vx, 0u, mc);
    probe_m4_accum(&b0, &b1, &b2, &b3, Q6_Vuw_vlsr_VuwR(m12, 9), Q6_Vuw_vlsr_VuwR(m12, 6),
        Q6_Vuw_vlsr_VuwR(m12, 3), Q6_Vuw_vlsr_VuwR(w2, 16), vx, 1u, mc);
    probe_m4_accum(&b0, &b1, &b2, &b3, Q6_Vuw_vlsr_VuwR(w2, 1), Q6_Vuw_vlsr_VuwR(m23, 14),
        Q6_Vuw_vlsr_VuwR(m23, 11), Q6_Vuw_vlsr_VuwR(m23, 8), vx, 2u, mc);
    probe_m4_accum(&b0, &b1, &b2, &b3, Q6_Vuw_vlsr_VuwR(w3, 9), Q6_Vuw_vlsr_VuwR(w3, 6),
        Q6_Vuw_vlsr_VuwR(w3, 3), w3, vx, 3u, mc);
    probe_accum_out4_half(out_v, c0, 1u, b0, b1, b2, b3);
    return w3;
}

__attribute__((noinline))
static uint64_t probe_exl3_b6_reuse_m4(
    const htp_vec_u *tv,
    const htp_vec_u *xv,
    HVX_Vector *out_v,
    uint32_t iters
) {
    HTP_ASSERT(tv != NULL && xv != NULL && out_v != NULL && iters > 0u);
    HTP_ASSERT(HTP_EXL3_MUL1_CONST != 0u);
    const HVX_Vector mc = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    const volatile HVX_Vector *vx = (const volatile HVX_Vector *) xv;
    for (uint32_t c0 = 0u; c0 < 64u; ++c0) { out_v[c0] = Q6_V_vzero(); }
    for (uint32_t it = 0u; it < iters; ++it) {
        HVX_Vector w0 = tv[23].v;
        #pragma nounroll
        for (uint32_t c0 = 0u; c0 < 8u; ++c0) {
            const htp_vec_u *wp = tv + 3u * c0;
            probe_m4_even_c0(wp, w0, vx, mc, out_v, c0);
            w0 = probe_m4_odd_c0(wp, w0, vx, mc, out_v, c0);
        }
    }
    return probe_xor_vecs_cksum(out_v, 64u);
}

__attribute__((noinline))
static uint64_t probe_exl3_b6_m1_once(
    const htp_vec_u *tv,
    const htp_vec_u *xm,
    HVX_Vector *out_v,
    uint32_t iters
) {
    HTP_ASSERT(tv != NULL && xm != NULL && out_v != NULL && iters > 0u);
    HTP_ASSERT(HTP_EXL3_MUL1_CONST != 0u);
    const HVX_Vector mc = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    const volatile HVX_Vector *vx = (const volatile HVX_Vector *) xm;
    for (uint32_t c0 = 0u; c0 < 16u; ++c0) { out_v[c0] = Q6_V_vzero(); }
    for (uint32_t it = 0u; it < iters; ++it) {
        HVX_Vector w0 = tv[23].v;
        #pragma nounroll
        for (uint32_t c0 = 0u; c0 < 8u; ++c0) {
            const htp_vec_u *wp = tv + 3u * c0;
            const HVX_Vector w1 = wp[0].v;
            const HVX_Vector m01 = Q6_Vh_vshuffe_VhVh(w0, Q6_Vuw_vlsr_VuwR(w1, 16));
            const HVX_Vector x0 = vx[0];
            HVX_Vector a = probe_exl3_m1_quad(Q6_V_vzero(), Q6_Vuw_vlsr_VuwR(m01, 13),
                Q6_Vuw_vlsr_VuwR(m01, 10), Q6_Vuw_vlsr_VuwR(m01, 7),
                Q6_Vuw_vlsr_VuwR(m01, 4), x0, mc);
            HVX_Vector b = probe_exl3_m1_quad(Q6_V_vzero(), Q6_Vuw_vlsr_VuwR(m01, 1),
                Q6_Vuw_vlsr_VuwR(w1, 14), Q6_Vuw_vlsr_VuwR(w1, 11),
                Q6_Vuw_vlsr_VuwR(w1, 8), x0, mc);
            const HVX_Vector w2 = wp[1].v;
            const HVX_Vector m12 = Q6_Vh_vshuffe_VhVh(w1, Q6_Vuw_vlsr_VuwR(w2, 16));
            const HVX_Vector x1 = vx[1];
            a = probe_exl3_m1_quad(a, Q6_Vuw_vlsr_VuwR(w1, 5), Q6_Vuw_vlsr_VuwR(w1, 2),
                Q6_Vuw_vlsr_VuwR(m12, 15), Q6_Vuw_vlsr_VuwR(m12, 12), x1, mc);
            b = probe_exl3_m1_quad(b, Q6_Vuw_vlsr_VuwR(m12, 9), Q6_Vuw_vlsr_VuwR(m12, 6),
                Q6_Vuw_vlsr_VuwR(m12, 3), Q6_Vuw_vlsr_VuwR(w2, 16), x1, mc);
            const HVX_Vector x2 = vx[2];
            a = probe_exl3_m1_quad(a, Q6_Vuw_vlsr_VuwR(w2, 13), Q6_Vuw_vlsr_VuwR(w2, 10),
                Q6_Vuw_vlsr_VuwR(w2, 7), Q6_Vuw_vlsr_VuwR(w2, 4), x2, mc);
            const HVX_Vector w3 = wp[2].v;
            const HVX_Vector m23 = Q6_Vh_vshuffe_VhVh(w2, Q6_Vuw_vlsr_VuwR(w3, 16));
            b = probe_exl3_m1_quad(b, Q6_Vuw_vlsr_VuwR(w2, 1), Q6_Vuw_vlsr_VuwR(m23, 14),
                Q6_Vuw_vlsr_VuwR(m23, 11), Q6_Vuw_vlsr_VuwR(m23, 8), x2, mc);
            const HVX_Vector x3 = vx[3];
            a = probe_exl3_m1_quad(a, Q6_Vuw_vlsr_VuwR(m23, 5), Q6_Vuw_vlsr_VuwR(m23, 2),
                Q6_Vuw_vlsr_VuwR(w3, 15), Q6_Vuw_vlsr_VuwR(w3, 12), x3, mc);
            b = probe_exl3_m1_quad(b, Q6_Vuw_vlsr_VuwR(w3, 9), Q6_Vuw_vlsr_VuwR(w3, 6),
                Q6_Vuw_vlsr_VuwR(w3, 3), w3, x3, mc);
            out_v[2u * c0] = Q6_Vw_vadd_VwVw(out_v[2u * c0], a);
            out_v[2u * c0 + 1u] = Q6_Vw_vadd_VwVw(out_v[2u * c0 + 1u], b);
            w0 = w3;
        }
    }
    return probe_xor_vecs_cksum(out_v, 16u);
}

__attribute__((noinline))
static uint64_t probe_exl3_b6_m_eval(
    const htp_vec_u *tv,
    const htp_vec_u *xv,
    HVX_Vector *out_v,
    uint32_t m_batch,
    uint32_t iters
) {
    HTP_ASSERT(tv != NULL && xv != NULL && out_v != NULL && iters > 0u);
    HTP_ASSERT(m_batch == 1u || m_batch == 2u || m_batch == 4u);
    uint64_t cksum = 0ULL;
    for (uint32_t mi = 0u; mi < m_batch; ++mi) {
        cksum ^= probe_exl3_b6_m1_once(tv, xv + mi * 4u, out_v + mi * 16u, iters);
    }
    return cksum;
}

__attribute__((noinline))
static uint64_t probe_exl3_b6_reuse_m2(
    const htp_vec_u *tv,
    const htp_vec_u *xv,
    HVX_Vector *out_v,
    uint32_t iters
) {
    HTP_ASSERT(tv != NULL && xv != NULL && out_v != NULL && iters > 0u);
    HTP_ASSERT(HTP_EXL3_MUL1_CONST != 0u);
    const HVX_Vector mc = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    const volatile HVX_Vector *vx = (const volatile HVX_Vector *) xv;
    for (uint32_t c0 = 0u; c0 < 32u; ++c0) { out_v[c0] = Q6_V_vzero(); }
    for (uint32_t it = 0u; it < iters; ++it) {
        HVX_Vector w0 = tv[23].v;
        #pragma nounroll
        for (uint32_t c0 = 0u; c0 < 8u; ++c0) {
            const htp_vec_u *wp = tv + 3u * c0;
            const HVX_Vector w1 = wp[0].v;
            const HVX_Vector m01 = Q6_Vh_vshuffe_VhVh(w0, Q6_Vuw_vlsr_VuwR(w1, 16));
            HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
            HVX_Vector b0 = Q6_V_vzero(), b1 = Q6_V_vzero();
            HVX_Vector xm0 = vx[0], xm1 = vx[4];
            probe_m2_accum(&a0, &a1, Q6_Vuw_vlsr_VuwR(m01, 13), Q6_Vuw_vlsr_VuwR(m01, 10),
                Q6_Vuw_vlsr_VuwR(m01, 7), Q6_Vuw_vlsr_VuwR(m01, 4), xm0, xm1, mc);
            probe_m2_accum(&b0, &b1, Q6_Vuw_vlsr_VuwR(m01, 1), Q6_Vuw_vlsr_VuwR(w1, 14),
                Q6_Vuw_vlsr_VuwR(w1, 11), Q6_Vuw_vlsr_VuwR(w1, 8), xm0, xm1, mc);
            const HVX_Vector w2 = wp[1].v;
            const HVX_Vector m12 = Q6_Vh_vshuffe_VhVh(w1, Q6_Vuw_vlsr_VuwR(w2, 16));
            xm0 = vx[1]; xm1 = vx[5];
            probe_m2_accum(&a0, &a1, Q6_Vuw_vlsr_VuwR(w1, 5), Q6_Vuw_vlsr_VuwR(w1, 2),
                Q6_Vuw_vlsr_VuwR(m12, 15), Q6_Vuw_vlsr_VuwR(m12, 12), xm0, xm1, mc);
            probe_m2_accum(&b0, &b1, Q6_Vuw_vlsr_VuwR(m12, 9), Q6_Vuw_vlsr_VuwR(m12, 6),
                Q6_Vuw_vlsr_VuwR(m12, 3), Q6_Vuw_vlsr_VuwR(w2, 16), xm0, xm1, mc);
            xm0 = vx[2]; xm1 = vx[6];
            probe_m2_accum(&a0, &a1, Q6_Vuw_vlsr_VuwR(w2, 13), Q6_Vuw_vlsr_VuwR(w2, 10),
                Q6_Vuw_vlsr_VuwR(w2, 7), Q6_Vuw_vlsr_VuwR(w2, 4), xm0, xm1, mc);
            const HVX_Vector w3 = wp[2].v;
            const HVX_Vector m23 = Q6_Vh_vshuffe_VhVh(w2, Q6_Vuw_vlsr_VuwR(w3, 16));
            probe_m2_accum(&b0, &b1, Q6_Vuw_vlsr_VuwR(w2, 1), Q6_Vuw_vlsr_VuwR(m23, 14),
                Q6_Vuw_vlsr_VuwR(m23, 11), Q6_Vuw_vlsr_VuwR(m23, 8), xm0, xm1, mc);
            xm0 = vx[3]; xm1 = vx[7];
            probe_m2_accum(&a0, &a1, Q6_Vuw_vlsr_VuwR(m23, 5), Q6_Vuw_vlsr_VuwR(m23, 2),
                Q6_Vuw_vlsr_VuwR(w3, 15), Q6_Vuw_vlsr_VuwR(w3, 12), xm0, xm1, mc);
            probe_m2_accum(&b0, &b1, Q6_Vuw_vlsr_VuwR(w3, 9), Q6_Vuw_vlsr_VuwR(w3, 6),
                Q6_Vuw_vlsr_VuwR(w3, 3), w3, xm0, xm1, mc);
            out_v[2u * c0] = Q6_Vw_vadd_VwVw(out_v[2u * c0], a0);
            out_v[2u * c0 + 1u] = Q6_Vw_vadd_VwVw(out_v[2u * c0 + 1u], b0);
            out_v[16u + 2u * c0] = Q6_Vw_vadd_VwVw(out_v[16u + 2u * c0], a1);
            out_v[17u + 2u * c0] = Q6_Vw_vadd_VwVw(out_v[17u + 2u * c0], b1);
            w0 = w3;
        }
    }
    return probe_xor_vecs_cksum(out_v, 32u);
}

static void probe_run_exl3_batch_worker(struct probe_worker_slot *w) {
    HTP_ASSERT(w != NULL && w->vtcm_base != NULL && w->iters > 0u);
    const uint32_t m_b = (w->roi_height == 2u || w->roi_height == 4u) ? w->roi_height : 1u;
    HTP_ASSERT(m_b <= 4u);
    uint32_t *p = (uint32_t *) w->vtcm_base;
    for (uint32_t i = 0u; i < 40u * 32u; ++i) { p[i] = (i * 1664525u + w->worker_id) | 1u; }
    const htp_vec_u *tv = (const htp_vec_u *) w->vtcm_base;
    const htp_vec_u *xv = (const htp_vec_u *) (w->vtcm_base + 4096u);
    HVX_Vector *out_v = (HVX_Vector *) (w->vtcm_base + 8192u);
    if (m_b == 1u || (w->flags & 1u) == 0u) {
        w->checksum = probe_exl3_b6_m_eval(tv, xv, out_v, m_b, w->iters);
    } else if (m_b == 2u) {
        w->checksum = probe_exl3_b6_reuse_m2(tv, xv, out_v, w->iters);
    } else {
        w->checksum = probe_exl3_b6_reuse_m4(tv, xv, out_v, w->iters);
    }
    w->bytes_done = (uint64_t) w->iters * 8192ULL * m_b;
    HTP_ASSERT(w->bytes_done > 0ULL);
}

static void probe_exec_worker_op(struct probe_worker_slot *w) {
    HTP_ASSERT(w != NULL && w->vtcm_base != NULL);
    HTP_ASSERT(w->iters > 0u);
    if (w->op >= HTP_BENCH_UDMA_DDR_TO_VTCM && w->op <= HTP_BENCH_UDMA_2D_READ) {
        w->rc = (w->op == HTP_BENCH_UDMA_2D_READ)
            ? probe_run_udma_2d_worker(w) : probe_run_udma_1d_worker(w);
        return;
    }
    if (w->op == HTP_BENCH_VTCM_UDMA_COPY) {
        w->rc = probe_run_udma_1d_worker(w);
        return;
    }
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) != QURT_EOK) {
        w->rc = AEE_EFAILED;
        return;
    }
    const uint32_t l2f = ((w->flags & HTP_BENCH_FLAG_L2FETCH) != 0u) ? 1u : 0u;
    if (w->op == HTP_BENCH_VGATHER_MUL1) {
        probe_run_vgather_mul1_worker(w);
    } else if (w->op == HTP_BENCH_EXL3_BATCH) {
        probe_run_exl3_batch_worker(w);
    } else if (w->op == HTP_BENCH_VTCM_READ) {
        w->checksum = probe_hvx_read_loop(
            w->vtcm_base, w->total_bytes, w->stride_bytes, w->iters, 0u
        );
        w->bytes_done = (uint64_t) w->iters * (w->total_bytes / w->stride_bytes) * 128ULL;
    } else if (w->op == HTP_BENCH_VTCM_COPY) {
        const uint32_t half = w->total_bytes / 2u;
        w->checksum = probe_hvx_copy_loop(w->vtcm_base + half, w->vtcm_base, half, w->iters);
        w->bytes_done = (uint64_t) w->iters * half;
    } else if (w->op == HTP_BENCH_HVX_DDR_READ) {
        w->checksum = probe_hvx_read_loop(
            w->ddr_base, w->total_bytes, w->stride_bytes, w->iters, l2f
        );
        w->bytes_done = (uint64_t) w->iters * (w->total_bytes / w->stride_bytes) * 128ULL;
    } else if (w->op == HTP_BENCH_HVX_DDR_WRITE) {
        w->checksum = probe_hvx_write_loop(
            (uint8_t *) (uintptr_t) w->ddr_base, w->total_bytes, w->stride_bytes, w->iters
        );
        w->bytes_done = (uint64_t) w->iters * (w->total_bytes / w->stride_bytes) * 128ULL;
    }
    (void) qurt_hvx_unlock();
}

static void probe_worker_entry(void *arg) {
    struct probe_worker_slot *w = (struct probe_worker_slot *) arg;
    HTP_ASSERT(w != NULL && w->worker_id < PROBE_MAX_THREADS);
    HTP_ASSERT(g_pctx.active_workers <= PROBE_MAX_THREADS);
    (void) qurt_anysignal_wait(&w->start_sig, 1u);
    probe_exec_worker_op(w);
    (void) qurt_anysignal_set(&g_pctx.done_sig, 1u << w->worker_id);
    qurt_thread_exit(0);
}

static void probe_prepare_workers(
    const struct htp_hw_bench_cfg *cfg,
    const uint8_t *ddr_base,
    uint8_t *vtcm_ptr,
    uint32_t vtcm_sz
) {
    HTP_ASSERT(cfg != NULL && vtcm_ptr != NULL);
    HTP_ASSERT(cfg->threads >= 1u && cfg->threads <= PROBE_MAX_THREADS);
    const uint32_t vslice = (vtcm_sz / cfg->threads) & ~4095u;
    const uint32_t aln = ((cfg->flags & HTP_BENCH_FLAG_ALIGN128) != 0u) ? 128u : 0u;
    for (uint32_t i = 0u; i < cfg->threads; ++i) {
        struct probe_worker_slot *w = &g_pctx.workers[i];
        memset(w, 0, sizeof(*w));
        w->worker_id = i;
        w->op = cfg->op;
        w->ddr_base = (ddr_base != NULL) ? (ddr_base + aln + i * (cfg->total_bytes / cfg->threads))
            : NULL;
        w->vtcm_base = vtcm_ptr + i * vslice;
        w->chunk_bytes = cfg->chunk_bytes;
        w->total_bytes = cfg->total_bytes / cfg->threads;
        w->stride_bytes = (cfg->stride_bytes >= 128u) ? cfg->stride_bytes : 128u;
        w->iters = cfg->iters;
        w->flags = cfg->flags;
        w->roi_height = (cfg->op == HTP_BENCH_VTCM_UDMA_COPY) ? (vslice / 2u) : cfg->roi_height;
        qurt_anysignal_init(&w->start_sig);
    }
    HTP_ASSERT(vslice >= 4096u && cfg->threads <= PROBE_MAX_THREADS);
}

static uint64_t probe_vtcm_req_bytes(const struct htp_hw_bench_cfg *cfg) {
    HTP_ASSERT(cfg != NULL);
    HTP_ASSERT(cfg->threads >= 1u);
    const uint32_t chain = ((cfg->flags & HTP_BENCH_FLAG_CHAIN8) != 0u) ? 8u : 1u;
    const uint32_t op = cfg->op;
    if (op == HTP_BENCH_VTCM_READ || op == HTP_BENCH_VTCM_COPY) {
        return cfg->total_bytes / cfg->threads;
    }
    if (op == HTP_BENCH_UDMA_DDR_TO_VTCM || op == HTP_BENCH_UDMA_VTCM_TO_DDR) {
        return (uint64_t) cfg->chunk_bytes * chain;
    }
    if (op == HTP_BENCH_UDMA_2D_READ) {
        return (uint64_t) cfg->chunk_bytes * cfg->roi_height;
    }
    if (op == HTP_BENCH_VGATHER_MUL1) {
        return 163840u;
    }
    if (op == HTP_BENCH_EXL3_BATCH) {
        return 32768u;
    }
    return (op == HTP_BENCH_VTCM_UDMA_COPY) ? ((uint64_t) cfg->chunk_bytes * 2u) : 0ULL;
}

static int32_t probe_launch_parallel_bench(
    const struct htp_hw_bench_cfg *cfg,
    const uint8_t *ddr_base,
    uint8_t *vtcm_ptr,
    uint32_t vtcm_sz,
    struct htp_hw_bench_res *res
) {
    HTP_ASSERT(cfg != NULL && vtcm_ptr != NULL && res != NULL);
    HTP_ASSERT(cfg->threads >= 1u && cfg->threads <= PROBE_MAX_THREADS);
    uint8_t *w_vtcm = vtcm_ptr;
    uint32_t w_vsz = vtcm_sz;
    uint8_t *s_lut = NULL;
    if (cfg->op == HTP_BENCH_VGATHER_MUL1 && (cfg->flags == 1u || cfg->flags == 3u)) {
        if (w_vsz < 262144u) { return AEE_EBADPARM; }
        s_lut = vtcm_ptr;
        probe_fill_mul1_lut((uint16_t *) s_lut, (cfg->flags == 3u) ? 32768u : 65536u);
        w_vtcm += 131072u;
        w_vsz -= 131072u;
    }
    const uint32_t vslice = (w_vsz / cfg->threads) & ~4095u;
    if (vslice < 4096u || probe_vtcm_req_bytes(cfg) > (uint64_t) vslice) {
        return AEE_EBADPARM;
    }
    memset(&g_pctx, 0, sizeof(g_pctx));
    g_pctx.active_workers = cfg->threads;
    g_pctx.shared_lut = s_lut;
    qurt_anysignal_init(&g_pctx.done_sig);
    probe_prepare_workers(cfg, ddr_base, w_vtcm, w_vsz);
    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    prio = (prio < 1) ? 64 : ((prio > 254) ? 254 : prio);
    for (uint32_t i = 0u; i < cfg->threads; ++i) {
        qurt_thread_attr_t attr;
        char nm[16];
        memcpy(nm, "hp_00", 6u);
        nm[3] = (char) ('0' + (i / 10u));
        nm[4] = (char) ('0' + (i % 10u));
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_name(&attr, nm);
        qurt_thread_attr_set_stack_addr(&attr, g_probe_stacks[i]);
        qurt_thread_attr_set_stack_size(&attr, PROBE_STACK_BYTES);
        qurt_thread_attr_set_detachstate(&attr, QURT_THREAD_ATTR_CREATE_JOINABLE);
        qurt_thread_attr_set_priority(&attr, (unsigned short) prio);
        if (qurt_thread_create(&g_pctx.workers[i].tid, &attr, probe_worker_entry,
                &g_pctx.workers[i]) != QURT_EOK) {
            for (uint32_t k = 0u; k < i; ++k) {
                (void) qurt_anysignal_set(&g_pctx.workers[k].start_sig, 1u);
                (void) qurt_thread_join(g_pctx.workers[k].tid, NULL);
                qurt_anysignal_destroy(&g_pctx.workers[k].start_sig);
            }
            qurt_anysignal_destroy(&g_pctx.done_sig);
            return AEE_EQURTTHREADCREATE;
        }
    }
    const uint64_t q0 = HAP_perf_get_qtimer_count();
    const uint64_t c0 = HAP_perf_get_pcycles();
    for (uint32_t i = 0u; i < cfg->threads; ++i) {
        (void) qurt_anysignal_set(&g_pctx.workers[i].start_sig, 1u);
    }
    (void) qurt_anysignal_wait(&g_pctx.done_sig, (1u << cfg->threads) - 1u);
    res->qtimer_ticks = HAP_perf_get_qtimer_count() - q0;
    res->pcycles = HAP_perf_get_pcycles() - c0;
    for (uint32_t i = 0u; i < cfg->threads; ++i) {
        (void) qurt_thread_join(g_pctx.workers[i].tid, NULL);
        qurt_anysignal_destroy(&g_pctx.workers[i].start_sig);
        if (g_pctx.workers[i].rc != 0 && res->rc_detail == 0) {
            res->rc_detail = g_pctx.workers[i].rc;
        }
        res->bytes_moved += g_pctx.workers[i].bytes_done;
        res->checksum ^= g_pctx.workers[i].checksum;
    }
    qurt_anysignal_destroy(&g_pctx.done_sig);
    res->aux_u64 = g_pctx.workers[0].aux_u64;
    HTP_ASSERT(res->qtimer_ticks >= 0ULL);
    return (res->rc_detail == 0) ? AEE_SUCCESS : AEE_EFAILED;
}

static uint8_t *probe_acquire_vtcm(unsigned int *ctx_out, uint32_t *sz_out) {
    HTP_ASSERT(ctx_out != NULL && sz_out != NULL);
    HTP_ASSERT(PROBE_VTCM_TARGET == 8388608u);
    static const uint32_t sizes[4] = {PROBE_VTCM_TARGET, 4194304u, 2097152u, 1048576u};
    for (uint32_t i = 0u; i < 4u; ++i) {
        compute_res_attr_t attr;
        memset(&attr, 0, sizeof(attr));
        if (HAP_compute_res_attr_init(&attr) == 0 &&
            HAP_compute_res_attr_set_vtcm_param(&attr, sizes[i], 0u) == 0) {
            const unsigned int c = HAP_compute_res_acquire(&attr, 5000u);
            void *p = (c != 0u) ? HAP_compute_res_attr_get_vtcm_ptr(&attr) : NULL;
            if (c != 0u && p != NULL) {
                *ctx_out = c;
                *sz_out = sizes[i];
                return (uint8_t *) p;
            }
            if (c != 0u) { (void) HAP_compute_res_release(c); }
        }
    }
    return NULL;
}

static AEEResult probe_exec_delayed_window(
    const struct htp_hw_bench_cfg *cfg,
    struct htp_hw_bench_res *res
) {
    HTP_ASSERT(cfg != NULL && res != NULL);
    HTP_ASSERT(cfg->fd_a >= 0 && cfg->map_len >= 4096u);
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    void *va = HAP_mmap2(
        NULL, (size_t) cfg->map_len, HAP_PROT_READ | HAP_MEM_CACHE_WRITEBACK, 0, cfg->fd_a, 0
    );
    const uint64_t t1 = HAP_perf_get_qtimer_count();
    res->mmap_qtimer = t1 - t0;
    if (va == NULL) {
        res->status = AEE_ENOMEMORY;
        return AEE_ENOMEMORY;
    }
    res->dsp_va = (uint64_t) (uintptr_t) va;
    if (qurt_lookup_physaddr_64) {
        res->dsp_pa = qurt_lookup_physaddr_64((uint32_t) (uintptr_t) va);
    }
    const volatile uint64_t *p = (const volatile uint64_t *) va;
    const uint64_t last_idx = (cfg->map_len / 8ULL) - 1ULL;
    const uint64_t t2 = HAP_perf_get_qtimer_count();
    uint64_t sum = p[0] ^ p[last_idx / 2ULL] ^ p[last_idx];
    const uint64_t t3 = HAP_perf_get_qtimer_count();
    res->qtimer_ticks = t3 - t2;
    res->bytes_moved = 24ULL;
    res->checksum = sum;
    const uint64_t t4 = HAP_perf_get_qtimer_count();
    const int urc = HAP_munmap2(va, (size_t) cfg->map_len);
    const uint64_t t5 = HAP_perf_get_qtimer_count();
    res->munmap_qtimer = t5 - t4;
    res->rc_detail = urc;
    res->status = (urc == 0) ? AEE_SUCCESS : AEE_EFAILED;
    HTP_ASSERT(res->dsp_va != 0ULL && res->bytes_moved == 24ULL);
    return res->status;
}

static AEEResult probe_exec_ext_map_2m(
    const struct htp_hw_bench_cfg *cfg,
    struct htp_hw_bench_res *res
) {
    HTP_ASSERT(cfg != NULL && res != NULL);
    HTP_ASSERT(cfg->fd_a >= 0 && cfg->map_len >= 4096u);
    HAP_mem_req_payload_t req;
    memset(&req, 0, sizeof(req));
    req.request_id = HAP_MEM_MAP;
    req.mmap.len = cfg->map_len;
    req.mmap.prot = HAP_PROT_READ | HAP_MEM_CACHE_WRITEBACK;
    req.mmap.flags = HAP_MEM_FLAGS_EXTENDED_MAP;
    req.mmap.fd = cfg->fd_a;
    const int rc = HAP_mem_request(&req);
    res->rc_detail = rc;
    res->dsp_va = req.mmap.dsp_va;
    res->dsp_pa = req.mmap.dsp_pa;
    if (rc == 0 && req.mmap.dsp_va != 0ULL) {
        HAP_mem_req_payload_t ureq;
        memset(&ureq, 0, sizeof(ureq));
        ureq.request_id = HAP_MEM_UNMAP;
        ureq.munmap.dsp_va = req.mmap.dsp_va;
        ureq.munmap.len = cfg->map_len;
        (void) HAP_mem_request(&ureq);
    }
    res->status = rc;
    HTP_ASSERT(sizeof(req) == 56u);
    return rc;
}

static AEEResult probe_exec_direct_buf(
    const struct htp_hw_bench_cfg *cfg,
    const uint8_t *direct_buf,
    uint32_t direct_len,
    struct htp_hw_bench_res *res
) {
    HTP_ASSERT(cfg != NULL && res != NULL);
    HTP_ASSERT(direct_buf != NULL && direct_len >= 128u);
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) != QURT_EOK) {
        res->status = AEE_EFAILED;
        return AEE_EFAILED;
    }
    const uint32_t span = direct_len & ~127u;
    const uint32_t iters = (cfg->iters > 0u) ? cfg->iters : 1u;
    const uint64_t q0 = HAP_perf_get_qtimer_count();
    const uint64_t c0 = HAP_perf_get_pcycles();
    res->checksum = probe_hvx_read_loop(direct_buf, span, 128u, iters, 0u);
    res->pcycles = HAP_perf_get_pcycles() - c0;
    res->qtimer_ticks = HAP_perf_get_qtimer_count() - q0;
    res->bytes_moved = (uint64_t) span * iters;
    res->aux_u64 = *((const volatile uint64_t *) direct_buf);
    (void) qurt_hvx_unlock();
    res->status = AEE_SUCCESS;
    HTP_ASSERT(res->bytes_moved > 0ULL);
    return AEE_SUCCESS;
}

static uint32_t probe_hmx_sym_mask(void) {
    uint32_t m = 0u;
    if (compute_resource_attr_set_hmx_param) { m |= 1u << 0u; }
    if (crm_hmx_lock4) { m |= 1u << 1u; }
    if (crm_hmx_unlock4) { m |= 1u << 2u; }
    if (crm_hmx_lock3) { m |= 1u << 3u; }
    if (crm_hmx_unlock3) { m |= 1u << 4u; }
    if (qurt_hmx_lock) { m |= 1u << 5u; }
    if (qurt_hmx_lock2) { m |= 1u << 6u; }
    if (qurt_hmx_try_lock) { m |= 1u << 7u; }
    if (compute_resource_hmx_lock) { m |= 1u << 8u; }
    if (compute_resource_hmx_lock2) { m |= 1u << 9u; }
    HTP_ASSERT(m <= 0x3FFu);
    HTP_ASSERT(sizeof(compute_res_hmx_mutex_t) == 12u);
    HTP_ASSERT(HAP_COMPUTE_RES_HMX_NON_SHARED == 0);
    HTP_ASSERT(HAP_COMPUTE_RES_HMX_SHARED == 1);
    return m;
}

static uint32_t probe_hmx_acquire_auto(
    unsigned int vctx,
    struct htp_hw_bench_res *res,
    unsigned int **busy_out,
    compute_res_hmx_mutex_t *mtx_out
) {
    HTP_ASSERT(vctx != 0u && res != NULL && busy_out != NULL && mtx_out != NULL);
    HTP_ASSERT(HAP_COMPUTE_RES_HMX_NON_SHARED == 0 && HAP_COMPUTE_RES_HMX_SHARED == 1);
    int32_t rc4 = -99, rc3 = -99, rc3s = -99, ql2 = -99, ql = -99;
    uint32_t lk = 0u;
    if (crm_hmx_lock4) {
        rc4 = (int32_t) crm_hmx_lock4(vctx, busy_out, 50000u);
        if (rc4 == 0) { lk = 1u; }
    }
    if (lk == 0u && crm_hmx_lock3) {
        rc3 = (int32_t) crm_hmx_lock3(vctx, HAP_COMPUTE_RES_HMX_NON_SHARED, mtx_out, 50000u);
        if (rc3 == 0) { lk = 2u; }
    }
    if (lk == 0u && crm_hmx_lock3) {
        rc3s = (int32_t) crm_hmx_lock3(vctx, HAP_COMPUTE_RES_HMX_SHARED, mtx_out, 50000u);
        if (rc3s == 0) { lk = 7u; }
    }
    if (lk == 0u && qurt_hmx_lock2) {
        ql2 = (int32_t) qurt_hmx_lock2(0u);
        if (ql2 == QURT_EOK) { lk = 3u; }
    }
    if (lk == 0u && qurt_hmx_lock) {
        ql = (int32_t) qurt_hmx_lock();
        if (ql == QURT_EOK) { lk = 4u; }
    }
    res->mmap_qtimer = (uint64_t) (uint32_t) rc4;
    res->munmap_qtimer = ((uint64_t) (uint32_t) rc3s << 32u) | (uint32_t) rc3;
    res->dsp_pa = ((uint64_t) (uint32_t) ql << 32u) | (uint32_t) ql2;
    HTP_ASSERT(lk <= 7u);
    HTP_ASSERT(sizeof(res->dsp_pa) == 8u);
    return lk;
}

static void probe_hmx_release_locks(
    unsigned int vctx,
    uint32_t lk,
    unsigned int *busy,
    compute_res_hmx_mutex_t *mtx
) {
    HTP_ASSERT(vctx != 0u && mtx != NULL && lk <= 7u);
    HTP_ASSERT(QURT_EOK == 0);
    HTP_ASSERT(HAP_COMPUTE_RES_HMX_SHARED == 1);
    if (lk == 1u && crm_hmx_unlock4) { (void) crm_hmx_unlock4(vctx, busy); }
    else if (lk == 2u && crm_hmx_unlock3) {
        (void) crm_hmx_unlock3(vctx, HAP_COMPUTE_RES_HMX_NON_SHARED, mtx);
    } else if (lk == 7u && crm_hmx_unlock3) {
        (void) crm_hmx_unlock3(vctx, HAP_COMPUTE_RES_HMX_SHARED, mtx);
    } else if (lk == 3u && qurt_hmx_unlock2) { (void) qurt_hmx_unlock2(0u); }
    else if (lk == 4u && qurt_hmx_unlock) { (void) qurt_hmx_unlock(); }
    else if (lk == 5u && compute_resource_hmx_unlock2) {
        (void) compute_resource_hmx_unlock2(vctx, HAP_COMPUTE_RES_HMX_NON_SHARED);
    } else if (lk == 6u && compute_resource_hmx_unlock) {
        (void) compute_resource_hmx_unlock(vctx);
    }
}

static void probe_hmx_power_up(int32_t *rc_hmx_out, uint32_t *hmhz_out) {
    HTP_ASSERT(rc_hmx_out != NULL && hmhz_out != NULL);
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
    int32_t rc = (int32_t) HAP_power_set(&g_power_ctx_tag, &r2);
    if (rc != 0) {
        memset(&r2, 0, sizeof(r2));
        r2.type = HAP_power_set_HMX_v2;
        r2.hmx_v2.set_power = 1u;
        r2.hmx_v2.power_up = 1u;
        r2.hmx_v2.set_clock = 1u;
        r2.hmx_v2.pick_default = 1u;
        rc = (int32_t) HAP_power_set(&g_power_ctx_tag, &r2);
    }
    if (rc != 0) {
        HAP_power_request_t r1;
        memset(&r1, 0, sizeof(r1));
        r1.type = HAP_power_set_HMX;
        r1.hmx.power_up = 1u;
        rc = (int32_t) HAP_power_set(&g_power_ctx_tag, &r1);
    }
    HAP_power_response_t rsp;
    memset(&rsp, 0, sizeof(rsp));
    rsp.type = HAP_power_get_hmx_core_clk_Freq;
    (void) HAP_power_get(&g_power_ctx_tag, &rsp);
    *rc_hmx_out = rc;
    *hmhz_out = rsp.clkFreqHz / 1000000u;
    HTP_ASSERT(*hmhz_out <= 10000u);
}

static void probe_hmx_fill_sc(uint16_t *sc, uint32_t pat) {
    HTP_ASSERT(sc != NULL && pat <= 3u);
    HTP_ASSERT((((uintptr_t) sc) & 127u) == 0u);
    HTP_ASSERT(sizeof(uint16_t) == 2u);
    memset(sc, 0, 256u);
    for (uint32_t i = 0u; i < 32u; ++i) {
        if (pat == 0u) { sc[2u * i] = 0x3C00u; }
        else if (pat == 1u) { sc[2u * i + 1u] = 0x3C00u; }
        else if (pat == 2u) { sc[i] = 0x3C00u; }
        else { sc[32u + i] = 0x3C00u; }
    }
}

static void probe_hmx_prep_map_inputs(uint16_t *a, uint16_t *w, uint32_t sub) {
    HTP_ASSERT(a != NULL && w != NULL && sub <= 8u);
    HTP_ASSERT((((uintptr_t) a) & 2047u) == 0u);
    HTP_ASSERT((((uintptr_t) w) & 2047u) == 0u);
    memset(a, 0, 2048u);
    memset(w, 0, 2048u);
    if (sub <= 4u) {
        for (uint32_t i = 0u; i < 1024u; ++i) { w[i] = 0x3C00u; }
        static const uint32_t a_idx[5] = {0u, 1u, 2u, 32u, 64u};
        a[a_idx[sub]] = 0x3C00u;
    } else {
        for (uint32_t i = 0u; i < 1024u; ++i) { a[i] = 0x3C00u; }
        static const uint32_t w_idx[4] = {0u, 1u, 2u, 64u};
        w[w_idx[sub - 5u]] = 0x3C00u;
    }
}

static void probe_hmx_summarize_map(const uint16_t *o, struct htp_hw_bench_res *res) {
    HTP_ASSERT(o != NULL && res != NULL);
    HTP_ASSERT((((uintptr_t) o) & 2047u) == 0u);
    HTP_ASSERT(sizeof(res->mmap_qtimer) == 8u);
    uint32_t k0 = 0xFFFFu, k1 = 0xFFFFu, k2 = 0xFFFFu, k3 = 0xFFFFu;
    uint32_t kl0 = 0xFFFFu, kl1 = 0xFFFFu, v0 = 0u, cnt = 0u;
    for (uint32_t k = 0u; k < 1024u; ++k) {
        if (o[k] != 0u && o[k] != 0xDEADu) {
            if (cnt == 0u) { k0 = k; v0 = o[k]; }
            else if (cnt == 1u) { k1 = k; }
            else if (cnt == 2u) { k2 = k; }
            else if (cnt == 3u) { k3 = k; }
            kl1 = kl0;
            kl0 = k;
            ++cnt;
        }
    }
    res->dsp_pa = (uint64_t) cnt;
    res->mmap_qtimer = (uint64_t) k0 | ((uint64_t) k1 << 16u) |
        ((uint64_t) k2 << 32u) | ((uint64_t) k3 << 48u);
    res->munmap_qtimer = (uint64_t) kl0 | ((uint64_t) kl1 << 16u) | ((uint64_t) v0 << 32u);
}

__attribute__((noinline))
static void probe_hmx_bench_peak(
    const uint16_t *a,
    const uint16_t *w,
    uint16_t *o,
    const uint16_t *sc,
    uint32_t nt,
    uint32_t iters,
    struct htp_hw_bench_res *res
) {
    HTP_ASSERT(a != NULL && w != NULL && o != NULL && sc != NULL);
    HTP_ASSERT(res != NULL && nt >= 1u && nt <= 64u && iters >= 1u);
    HTP_ASSERT((((uintptr_t) a) & 2047u) == 0u);
    const uint32_t lim = nt * 2048u - 1u;
    const uint64_t q0 = HAP_perf_get_qtimer_count(), c0 = HAP_perf_get_pcycles();
    for (uint32_t it = 0u; it < iters; ++it) {
        register uint32_t r0 __asm__("r0") = (uint32_t) (uintptr_t) a;
        register uint32_t r1 __asm__("r1") = (uint32_t) (uintptr_t) w;
        register uint32_t r2 __asm__("r2") = (uint32_t) (uintptr_t) o;
        register uint32_t r3 __asm__("r3") = lim;
        register uint32_t r4 __asm__("r4") = lim;
        register uint32_t r5 __asm__("r5") = 0u;
        register uint32_t r6 __asm__("r6") = (uint32_t) (uintptr_t) sc;
        __asm__ volatile(
            ".word 0xa6e0c013\n"
            ".word 0x9206c3fe\n"
            ".word 0x920043e2\n"
            ".word 0x9201e4ef\n"
            ".word 0xa6e2e504\n"
            :: "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(r4), "r"(r5), "r"(r6) : "memory"
        );
    }
    res->pcycles = HAP_perf_get_pcycles() - c0;
    res->qtimer_ticks = HAP_perf_get_qtimer_count() - q0;
    res->bytes_moved = (uint64_t) iters * nt * 65536ULL;
}

static void probe_hmx_check_out(
    const uint16_t *o,
    uint32_t n_tiles,
    uint16_t exp_hf,
    uint64_t *pa_out,
    uint64_t *ck_out
) {
    HTP_ASSERT(o != NULL && pa_out != NULL && ck_out != NULL);
    HTP_ASSERT(n_tiles >= 1u && n_tiles <= 64u);
    HTP_ASSERT(sizeof(uint16_t) == 2u);
    uint32_t nz = 0u, eq_exp = 0u;
    for (uint32_t i = 0u; i < 1024u; ++i) {
        if (o[i] != 0u && o[i] != 0xDEADu) { ++nz; }
        if (o[i] == exp_hf) { ++eq_exp; }
    }
    *pa_out = ((uint64_t) eq_exp << 32u) | nz;
    *ck_out = ((uint64_t) o[3] << 48u) | ((uint64_t) o[2] << 32u) |
        ((uint64_t) o[1] << 16u) | o[0];
}

struct probe_hmx_uarg {
    unsigned int vctx0;
    int32_t rc_same;
    int32_t rc_new;
    uint64_t busy2;
};

static void probe_hmx_unit_thread(void *arg) {
    struct probe_hmx_uarg *ua = (struct probe_hmx_uarg *) arg;
    HTP_ASSERT(ua != NULL && ua->vctx0 != 0u);
    HTP_ASSERT(crm_hmx_lock4 != NULL);
    unsigned int *b1 = NULL, *b2 = NULL;
    ua->rc_same = (int32_t) crm_hmx_lock4(ua->vctx0, &b1, 1000u);
    if (ua->rc_same == 0 && crm_hmx_unlock4) { (void) crm_hmx_unlock4(ua->vctx0, b1); }
    compute_res_attr_t a2;
    memset(&a2, 0, sizeof(a2));
    ua->rc_new = -98;
    if (HAP_compute_res_attr_init(&a2) == 0 &&
        HAP_compute_res_attr_set_vtcm_param(&a2, 1048576u, 1u) == 0) {
        const unsigned int c2 = HAP_compute_res_acquire(&a2, 5000u);
        if (c2 != 0u) {
            ua->rc_new = (int32_t) crm_hmx_lock4(c2, &b2, 1000u);
            ua->busy2 = (uint64_t) (uintptr_t) b2;
            if (ua->rc_new == 0 && crm_hmx_unlock4) { (void) crm_hmx_unlock4(c2, b2); }
            (void) HAP_compute_res_release(c2);
        }
    }
    HTP_ASSERT(ua->rc_same != 123456);
}

static AEEResult probe_hmx_count_units(unsigned int vctx, struct htp_hw_bench_res *res) {
    HTP_ASSERT(vctx != 0u && res != NULL);
    HTP_ASSERT(PROBE_STACK_BYTES >= 4096u);
    HTP_ASSERT(crm_hmx_lock4 != NULL);
    unsigned int *b0 = NULL;
    const int32_t rc0 = (int32_t) crm_hmx_lock4(vctx, &b0, 50000u);
    struct probe_hmx_uarg ua;
    memset(&ua, 0, sizeof(ua));
    ua.vctx0 = vctx;
    ua.rc_same = -97;
    ua.rc_new = -97;
    if (rc0 == 0) {
        qurt_thread_attr_t attr;
        qurt_thread_t tid = 0;
        int prio = qurt_thread_get_priority(qurt_thread_get_id());
        prio = (prio < 1) ? 64 : ((prio > 254) ? 254 : prio);
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_name(&attr, "hu_0");
        qurt_thread_attr_set_stack_addr(&attr, g_probe_stacks[0]);
        qurt_thread_attr_set_stack_size(&attr, PROBE_STACK_BYTES);
        qurt_thread_attr_set_detachstate(&attr, QURT_THREAD_ATTR_CREATE_JOINABLE);
        qurt_thread_attr_set_priority(&attr, (unsigned short) prio);
        if (qurt_thread_create(&tid, &attr, probe_hmx_unit_thread, &ua) == QURT_EOK) {
            (void) qurt_thread_join(tid, NULL);
        }
        if (crm_hmx_unlock4) { (void) crm_hmx_unlock4(vctx, b0); }
    }
    res->rc_detail = 1;
    res->mmap_qtimer = ((uint64_t) (uint32_t) ua.rc_same << 32u) | (uint32_t) rc0;
    res->munmap_qtimer = (uint64_t) (uint32_t) ua.rc_new;
    res->dsp_va = (uint64_t) (uintptr_t) b0;
    res->dsp_pa = ua.busy2;
    res->status = AEE_SUCCESS;
    HTP_ASSERT(res->rc_detail == 1);
    HTP_ASSERT(sizeof(res->dsp_pa) == 8u);
    return AEE_SUCCESS;
}

static void probe_hmx_run_tile_iters(
    uint8_t *vtcm,
    uint32_t lk,
    unsigned int *busy,
    compute_res_hmx_mutex_t *mtx,
    const struct htp_hw_bench_cfg *cfg,
    struct htp_hw_bench_res *res
) {
    HTP_ASSERT(vtcm != NULL && mtx != NULL && cfg != NULL && res != NULL);
    HTP_ASSERT(lk >= 1u && lk <= 7u && (((uintptr_t) vtcm) & 2047u) == 0u);
    HTP_ASSERT(cfg->flags >= 1u && cfg->flags <= 3u);
    const uint32_t nt = (cfg->roi_height >= 1u && cfg->roi_height <= 64u) ? cfg->roi_height : 1u;
    const uint32_t pat = cfg->stride_bytes & 3u, iters = (cfg->iters > 0u) ? cfg->iters : 1u;
    uint16_t *a = (uint16_t *) vtcm, *w = (uint16_t *) (vtcm + 131072u);
    uint16_t *o = (uint16_t *) (vtcm + 262144u), *sc = (uint16_t *) (vtcm + 270336u);
    probe_hmx_fill_sc(sc, pat);
    for (uint32_t i = 0u; i < 1024u; ++i) { o[i] = 0xDEADu; }
    if (cfg->flags == 2u) { probe_hmx_prep_map_inputs(a, w, cfg->chunk_bytes); }
    else {
        const uint16_t wv = (cfg->flags == 3u) ? 0x3800u : 0x4000u;
        for (uint32_t i = 0u; i < nt * 1024u; ++i) { a[i] = 0x3C00u; w[i] = wv; }
    }
    if (lk == 1u && busy != NULL) { *busy = 1u; probe_syncht(); }
    else if ((lk == 2u || lk == 7u) && mtx->lock != NULL) { mtx->lock(mtx->mutex); }
    probe_hmx_bench_peak(a, w, o, sc, nt, iters, res);
    if (lk == 1u && busy != NULL) { *busy = 0u; probe_syncht(); }
    else if ((lk == 2u || lk == 7u) && mtx->unlock != NULL) { mtx->unlock(mtx->mutex); }
    if (cfg->flags == 2u) { probe_hmx_summarize_map(o, res); }
    else {
        const uint16_t exp = (cfg->flags == 3u) ? (uint16_t) ((nt == 64u) ? 0x6400u : 0x6000u)
            : 0x5400u;
        probe_hmx_check_out(o, nt, exp, &res->dsp_pa, &res->checksum);
    }
}

static AEEResult probe_exec_hmx(
    const struct htp_hw_bench_cfg *cfg,
    struct htp_hw_bench_res *res
) {
    HTP_ASSERT(cfg != NULL && res != NULL && sizeof(compute_res_attr_t) == 160u);
    HTP_ASSERT(sizeof(struct htp_hw_bench_res) == 80u);
    int32_t rc_hmx = 0;
    uint32_t hmhz = 0u, vtcm_hmx_ok = 0u;
    probe_hmx_power_up(&rc_hmx, &hmhz);
    compute_res_attr_t attr;
    memset(&attr, 0, sizeof(attr));
    unsigned int vctx = 0u;
    if (HAP_compute_res_attr_init(&attr) == 0 &&
        HAP_compute_res_attr_set_vtcm_param(&attr, 1048576u, 1u) == 0) {
        vctx = HAP_compute_res_acquire(&attr, 50000u);
    }
    uint8_t *vtcm = (vctx != 0u) ? (uint8_t *) HAP_compute_res_attr_get_vtcm_ptr(&attr) : NULL;
    const uint32_t mask = probe_hmx_sym_mask() | (vtcm_hmx_ok << 12u);
    res->aux_u64 = ((uint64_t) hmhz << 32u) | ((uint64_t) ((uint16_t) rc_hmx) << 16u) | mask;
    if (vctx == 0u || vtcm == NULL) {
        if (vctx != 0u) { (void) HAP_compute_res_release(vctx); }
        res->status = AEE_ENOMEMORY;
        return AEE_ENOMEMORY;
    }
    if (cfg->flags == 4u) {
        const AEEResult urc = probe_hmx_count_units(vctx, res);
        (void) HAP_compute_res_release(vctx);
        return urc;
    }
    unsigned int *busy = NULL;
    compute_res_hmx_mutex_t mtx;
    memset(&mtx, 0, sizeof(mtx));
    const uint32_t lk = probe_hmx_acquire_auto(vctx, res, &busy, &mtx);
    res->rc_detail = (int32_t) lk;
    res->dsp_va = (uint64_t) (uintptr_t) busy;
    if (cfg->flags != 0u && lk != 0u) { probe_hmx_run_tile_iters(vtcm, lk, busy, &mtx, cfg, res); }
    if (lk != 0u) { probe_hmx_release_locks(vctx, lk, busy, &mtx); }
    (void) HAP_compute_res_release(vctx);
    res->status = (lk != 0u) ? AEE_SUCCESS : AEE_EUNSUPPORTED;
    HTP_ASSERT(res->rc_detail >= 0 && res->rc_detail <= 7);
    return res->status;
}

AEEResult hexlight_htp_hw_bench(
    remote_handle64 h,
    const uint8_t *cfg_in,
    int cfg_inLen,
    const uint8_t *direct_buf,
    int direct_bufLen,
    uint8_t *res_out,
    int res_outLen
) {
    (void) h;
    if (cfg_in == NULL || res_out == NULL ||
        cfg_inLen < (int) sizeof(struct htp_hw_bench_cfg) ||
        res_outLen < (int) sizeof(struct htp_hw_bench_res)) {
        return AEE_EBADPARM;
    }
    HTP_ASSERT(sizeof(struct htp_hw_bench_cfg) == 64u);
    HTP_ASSERT(sizeof(struct htp_hw_bench_res) == 80u);
    struct htp_hw_bench_cfg cfg;
    struct htp_hw_bench_res res;
    memcpy(&cfg, cfg_in, sizeof(cfg));
    memset(&res, 0, sizeof(res));
    if (cfg.op == HTP_BENCH_HMX_PROBE) {
        const AEEResult rc = probe_exec_hmx(&cfg, &res);
        memcpy(res_out, &res, sizeof(res));
        return rc;
    }
    if (cfg.op == HTP_BENCH_DELAYED_WINDOW) {
        const AEEResult rc = probe_exec_delayed_window(&cfg, &res);
        memcpy(res_out, &res, sizeof(res));
        return rc;
    }
    if (cfg.op == HTP_BENCH_EXT_MAP_2M) {
        const AEEResult rc = probe_exec_ext_map_2m(&cfg, &res);
        memcpy(res_out, &res, sizeof(res));
        return rc;
    }
    if (cfg.op == HTP_BENCH_DIRECT_BUF_READ) {
        const AEEResult rc = probe_exec_direct_buf(
            &cfg, direct_buf, (uint32_t) direct_bufLen, &res
        );
        memcpy(res_out, &res, sizeof(res));
        return rc;
    }
    void *ddr_va = NULL;
    uint64_t ddr_pa = 0ULL;
    const uint32_t need_ddr =
        (cfg.op >= HTP_BENCH_HVX_DDR_READ && cfg.op <= HTP_BENCH_UDMA_2D_READ);
    if (need_ddr != 0u) {
        if (cfg.fd_a < 0 || HAP_mmap_get(cfg.fd_a, &ddr_va, &ddr_pa) != 0 || ddr_va == NULL) {
            res.status = AEE_ENOSUCHMAP;
            memcpy(res_out, &res, sizeof(res));
            return AEE_ENOSUCHMAP;
        }
        res.dsp_va = (uint64_t) (uintptr_t) ddr_va;
        res.dsp_pa = ddr_pa;
        if ((cfg.flags & HTP_BENCH_FLAG_PRE_INVAL) != 0u && cfg.total_bytes > 0u) {
            (void) qurt_mem_cache_clean(
                (uint32_t) (uintptr_t) ddr_va, cfg.total_bytes,
                QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE
            );
        }
    }
    unsigned int vctx = 0u;
    uint32_t vsz = 0u;
    uint8_t *vtcm_ptr = probe_acquire_vtcm(&vctx, &vsz);
    AEEResult rc = AEE_ENOMEMORY;
    if (vtcm_ptr != NULL && cfg.threads >= 1u && cfg.threads <= PROBE_MAX_THREADS) {
        rc = probe_launch_parallel_bench(&cfg, (const uint8_t *) ddr_va, vtcm_ptr, vsz, &res);
    }
    if (vctx != 0u) { (void) HAP_compute_res_release(vctx); }
    if (ddr_va != NULL) { (void) HAP_mmap_put(cfg.fd_a); }
    res.status = rc;
    HTP_ASSERT(sizeof(cfg) == 64u && sizeof(res) == 80u);
    memcpy(res_out, &res, sizeof(res));
    return rc;
}
