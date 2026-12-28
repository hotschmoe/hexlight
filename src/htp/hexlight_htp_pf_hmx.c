// Hexagon v81 7-HVX-producer + 1-HMX-consumer VTCM prefill pipeline.

#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

#include "htp_infer_internal.h"

#define HTP_PF_HMX_PRODUCERS 7u
#define HTP_PF_HMX_MAX_K 4096u
#define HTP_PF_HMX_MAX_KT (HTP_PF_HMX_MAX_K / 32u)
#define HTP_PF_HMX_MAX_M 256u
#define HTP_PF_HMX_MAX_MG (HTP_PF_HMX_MAX_M / 32u)

struct htp_pf_hmx_moe_gu_aux {
    float wgate[HTP_PF_HMX_MAX_M][512];
    float suh[8][2048];
    float suh_d[8][512];
};

struct htp_pf_hmx_moe_dn_aux {
    float y_pre[HTP_PF_HMX_PRODUCERS][4][129][32];
};

union htp_pf_hmx_aux {
    struct htp_pf_hmx_moe_gu_aux moe_gu;
    struct htp_pf_hmx_moe_dn_aux moe_dn;
};

struct htp_pf_hmx_gemm_sh {
    uint16_t a_crouton[512][1024];
    uint16_t o_buf[HTP_PF_HMX_PRODUCERS][2][2][HTP_PF_HMX_MAX_MG][1024];
    union htp_pf_hmx_aux aux;
};

struct htp_pf_hmx_qsa_sh {
    uint16_t kv[64][2][8][1024];
    float k_eff[64];
    float v_eff[64];
};

struct htp_pf_hmx_shared {
    uint16_t sc_one[1024];
    union {
        struct htp_pf_hmx_gemm_sh gemm;
        struct htp_pf_hmx_qsa_sh qsa;
    } u;
} __attribute__((aligned(2048)));

_Static_assert(
    sizeof(struct htp_pf_hmx_shared) <= 2176u * 1024u,
    "HMX shared VTCM layout must fit in 2176 KiB pf_shared_vtcm"
);
_Static_assert(
    (__builtin_offsetof(struct htp_pf_hmx_shared, sc_one) & 2047u) == 0u,
    "HMX sc_one must be 2048B aligned"
);
_Static_assert(
    (__builtin_offsetof(struct htp_pf_hmx_shared, u.gemm.a_crouton) & 2047u) == 0u,
    "HMX a_crouton must be 2048B aligned"
);
_Static_assert(
    (__builtin_offsetof(struct htp_pf_hmx_shared, u.gemm.o_buf) & 2047u) == 0u,
    "HMX o_buf must be 2048B aligned"
);
_Static_assert(
    (__builtin_offsetof(struct htp_pf_hmx_shared, u.qsa.kv) & 2047u) == 0u,
    "HMX QSA kv cache must be 2048B aligned"
);
_Static_assert(
    sizeof(union htp_pf_hmx_aux) >= 256u * 2176u,
    "HMX aux must hold 256 rows of 2176B VTCM hcn_hi"
);
_Static_assert(
    (__builtin_offsetof(struct htp_pf_hmx_shared, u.gemm.aux) & 127u) == 0u,
    "HMX aux must be 128B aligned for VTCM hcn_hi"
);

struct htp_pf_hmx_q4m {
    uint16_t q4[HTP_PF_HMX_PRODUCERS][2][2][32][1024];
    float y_pre[HTP_PF_HMX_PRODUCERS][4][257][32];
};

struct htp_pf_hmx_hc_wb {
    uint16_t hc_w[HTP_PF_HMX_PRODUCERS][2][8][1024];
    union {
        float y_half[32][513][32];
        uint8_t norm_pad[8u * 16384u];
        float hc_t[4][8][513][32];
    } u;
};

struct htp_pf_hmx_moe_dn_wb {
    uint16_t q4[HTP_PF_HMX_PRODUCERS][2][2][16][1024];
    float blk_acc[HTP_PF_HMX_PRODUCERS][513][128];
};

union htp_pf_hmx_wbuf {
    struct htp_pf_hmx_q4m q4m;
    struct htp_pf_hmx_hc_wb hc;
    struct htp_pf_hmx_moe_dn_wb moe_dn;
    htp_gdn_wy_ws_t gdn[HTP_PF_HMX_PRODUCERS];
    htp_qsa_hmx_ws_t qsa[HTP_PF_HMX_PRODUCERS];
} __attribute__((aligned(2048)));

_Static_assert(
    sizeof(union htp_pf_hmx_wbuf) <= 2752u * 1024u,
    "HMX wbuf VTCM layout must fit in 2752 KiB pf_vtcm"
);

struct htp_pf_hmx_sync {
    volatile uint32_t slot_state[HTP_PF_HMX_PRODUCERS][2];
    uint32_t slot_nt[HTP_PF_HMX_PRODUCERS][2];
    uint32_t slot_kt0[HTP_PF_HMX_PRODUCERS][2];
    uint32_t slot_n_w[HTP_PF_HMX_PRODUCERS][2];
    uint32_t slot_a_tile0[HTP_PF_HMX_PRODUCERS][2];
    uint32_t slot_n_mg[HTP_PF_HMX_PRODUCERS][2];
    const uint16_t *qsa_k_ptr[HTP_PF_HMX_PRODUCERS];
    const uint16_t *qsa_v_ptr[HTP_PF_HMX_PRODUCERS];
    volatile uint32_t prod_done[HTP_PF_HMX_PRODUCERS];
} __attribute__((aligned(128)));

union htp_pf_hmx_udma {
    hexagon_udma_descriptor_type0_t t0;
    hexagon_udma_descriptor_type1_t t1;
    uint32_t w[8];
} __attribute__((aligned(64)));

typedef struct htp_pf_hmx_shared htp_pf_hmx_shared_t;
typedef union htp_pf_hmx_wbuf htp_pf_hmx_wbuf_t;

typedef struct {
    uint32_t exp_id;
    uint32_t off;
    uint32_t mc;
    uint32_t mg_off;
    uint32_t n_mg;
    uint32_t tok_off;
    uint16_t dn_mg_local;
    uint16_t pad_m;
} hmx_moe_chunk_t;

typedef struct {
    uint16_t sb_beg;
    uint16_t sb_end;
    uint16_t sb_mg;
    uint16_t pad;
} hmx_moe_sb_t;

typedef struct {
    uint8_t ci_rel;
    uint8_t l_mg;
    uint8_t p;
    uint8_t pad;
} hmx_moe_pair_t;

typedef struct {
    volatile uint32_t lock;
    uint32_t pad[15];
} hmx_blk_lock_t;

typedef struct {
    uint16_t ch_beg;
    uint16_t ch_end;
    uint16_t mg_beg;
    uint16_t mg_cnt;
} hmx_moe_mb_t;

static struct htp_pf_hmx_sync g_hmx_sync;
static __attribute__((aligned(64))) union htp_pf_hmx_udma g_hmx_desc[HTP_MAX_WORKERS][16];
static __attribute__((aligned(128))) htp_gdn_l1_t g_hmx_gdn_l1[HTP_PF_HMX_PRODUCERS];
static __attribute__((aligned(128))) htp_qsa_l1_t g_hmx_qsa_l1[HTP_PF_HMX_PRODUCERS];
static __attribute__((aligned(128))) float g_hmx_qsa_k_eff[64];
static __attribute__((aligned(128))) float g_hmx_qsa_v_eff[64];
static __attribute__((aligned(128))) float g_hmx_eff_sc[512u];
static __attribute__((aligned(128))) float g_hmx_moe_dn_sc[384u * 32u];
static __attribute__((aligned(64))) hmx_blk_lock_t g_hmx_blk_lock[16];
static hmx_moe_chunk_t g_hmx_moe_raw[384];
static hmx_moe_chunk_t g_hmx_moe_chunks[384];
static hmx_moe_sb_t g_hmx_moe_sbs[384];
static hmx_moe_mb_t g_hmx_moe_mbs[32];
static uint8_t g_hmx_moe_used[384];
static uint32_t g_hmx_moe_n_ch;
static uint32_t g_hmx_moe_n_sb;
static uint32_t g_hmx_moe_n_mb;

static inline HVX_Vector hmx_pf_splat_f32(float val) {
    uint32_t bits = 0u;
    HTP_ASSERT(sizeof(bits) == sizeof(val) && sizeof(HVX_Vector) == 128u);
    memcpy(&bits, &val, sizeof(bits));
    return Q6_V_vsplat_R((int32_t) bits);
}

static inline HVX_Vector hmx_pf_add_sf(HVX_Vector a, HVX_Vector b) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u && HTP_EXL3_INV_SQRT128 > 0.0f);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
}

static inline HVX_Vector hmx_pf_sub_sf(HVX_Vector a, HVX_Vector b) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u && HTP_EXL3_INV_SQRT128 > 0.0f);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b));
}

static inline HVX_Vector hmx_pf_mpy_sf(HVX_Vector a, HVX_Vector b) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u && HTP_EXL3_INV_SQRT128 > 0.0f);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
}

static inline void hmx_pf_udma_fill1d(
    union htp_pf_hmx_udma *d,
    void *next,
    void *dst,
    const void *src,
    uint32_t bytes,
    uint32_t src_bp,
    uint32_t dst_bp
) {
    HTP_ASSERT(d != NULL && dst != NULL && src != NULL);
    HTP_ASSERT(bytes > 0u && bytes < (1u << 24u) && src_bp <= 1u && dst_bp <= 1u);
    d->t0.next = next;
    d->w[1] = (bytes & 0xFFFFFFu) | (dst_bp << 28u) | (src_bp << 29u);
    d->t0.src = (void *) src;
    d->t0.dst = dst;
}

static inline void hmx_pf_udma_fill2d(
    union htp_pf_hmx_udma *d,
    void *next,
    void *dst,
    const void *src,
    uint32_t rw,
    uint32_t rh,
    uint32_t ss,
    uint32_t ds,
    uint32_t src_bp,
    uint32_t dst_bp
) {
    HTP_ASSERT(d != NULL && dst != NULL && src != NULL);
    HTP_ASSERT(rw > 0u && rh > 0u && rw < 65536u && ss < 65536u);
    memset(d, 0, sizeof(*d));
    d->t1.next = next;
    d->t1.desctype = 1u;
    d->t1.srcbypass = src_bp;
    d->t1.dstbypass = dst_bp;
    d->t1.src = (void *) src;
    d->t1.dst = dst;
    d->t1.roiwidth = rw;
    d->t1.roiheight = rh;
    d->t1.srcstride = ss;
    d->t1.dststride = ds;
}

static inline void hmx_pf_udma_kick_n(uint32_t wid, uint32_t cnt) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && cnt >= 1u && cnt <= 16u);
    HTP_ASSERT((((uintptr_t) &g_hmx_desc[wid][0]) & 63u) == 0u);
    for (uint32_t k = 0u; k < cnt; ++k) { Q6_dccleana_A(&g_hmx_desc[wid][k]); }
    __asm__ volatile("syncht" ::: "memory");
    Q6_dmstart_A(&g_hmx_desc[wid][0]);
    __asm__ volatile("" ::: "memory");
}

static inline void hmx_pf_udma_1d_start(
    uint32_t wid,
    void *dst,
    const void *src,
    uint32_t bytes,
    uint32_t src_bp
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && dst != NULL && src != NULL);
    HTP_ASSERT(bytes > 0u && bytes < (1u << 24u) && src_bp <= 1u);
    hmx_pf_udma_fill1d(&g_hmx_desc[wid][0], NULL, dst, src, bytes, src_bp, 0u);
    hmx_pf_udma_kick_n(wid, 1u);
}

static inline void hmx_pf_udma_2d_start(
    uint32_t wid,
    void *dst,
    const void *src,
    uint32_t rw,
    uint32_t rh,
    uint32_t ss,
    uint32_t ds,
    uint32_t src_bp
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && dst != NULL && src != NULL);
    HTP_ASSERT(rw > 0u && rh > 0u && rw < 65536u && ss < 65536u && src_bp <= 1u);
    hmx_pf_udma_fill2d(&g_hmx_desc[wid][0], NULL, dst, src, rw, rh, ss, ds, src_bp, 0u);
    hmx_pf_udma_kick_n(wid, 1u);
}

static inline void hmx_pf_udma_wait(void) {
    HTP_ASSERT(g_inf.hmx_locked != 0u && HTP_PF_HMX_PRODUCERS == 7u);
    __asm__ volatile("" ::: "memory");
    (void) Q6_R_dmwait();
    __asm__ volatile("" ::: "memory");
}

static inline float hmx_pf_amax_f32(const float *row, uint32_t cols) {
    HTP_ASSERT(row != NULL && cols >= 32u && (cols % 32u) == 0u);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    const HVX_UVector *rv = (const HVX_UVector *) row;
    const HVX_Vector m_abs = Q6_V_vsplat_R(0x7FFFFFFF);
    HVX_Vector vmax = Q6_V_vzero();
    for (uint32_t v = 0u; v < cols / 32u; ++v) {
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(rv[v], m_abs));
    }
    for (uint32_t sh = 64u; sh >= 4u; sh >>= 1u) {
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, (int32_t) sh));
    }
    const float amax = htp_f32_from_bits((uint32_t) Q6_R_vextract_VR(vmax, 0));
    return (amax > 1e-12f) ? amax : 1e-12f;
}

static inline float hmx_pf_amax_f16_pair(const uint16_t *r0, const uint16_t *r1, uint32_t cols) {
    HTP_ASSERT(r0 != NULL && cols >= 64u && (cols % 64u) == 0u);
    HTP_ASSERT((((uintptr_t) r0) & 127u) == 0u && (r1 == NULL || (((uintptr_t) r1) & 127u) == 0u));
    const HVX_Vector *u0 = (const HVX_Vector *) r0;
    const HVX_Vector *u1 = (const HVX_Vector *) ((r1 != NULL) ? r1 : r0);
    const HVX_Vector m16 = Q6_V_vsplat_R(0x7FFF7FFF);
    HVX_Vector vmax = Q6_V_vzero();
    for (uint32_t v = 0u; v < cols / 64u; ++v) {
        const HVX_Vector a0 = Q6_V_vand_VV(u0[v], m16);
        const HVX_Vector a1 = Q6_V_vand_VV(u1[v], m16);
        vmax = Q6_Vuh_vmax_VuhVuh(vmax, Q6_Vuh_vmax_VuhVuh(a0, a1));
    }
    for (uint32_t sh = 64u; sh >= 2u; sh >>= 1u) {
        vmax = Q6_Vuh_vmax_VuhVuh(vmax, Q6_V_vror_VR(vmax, (int32_t) sh));
    }
    const uint16_t hb = (uint16_t) ((uint32_t) Q6_R_vextract_VR(vmax, 0) & 0xFFFFu);
    const float amax = htp_f16_to_f32_pure(hb);
    return (amax > 1e-3f) ? amax : 1e-3f;
}

__attribute__((noinline))
static void hmx_pf_init_sc_and_sync(htp_pf_hmx_shared_t *sh, uint32_t wid) {
    HTP_ASSERT(sh != NULL && wid < HTP_MAX_WORKERS);
    HTP_ASSERT((((uintptr_t) sh) & 2047u) == 0u);
    if (wid != 0u) { return; }
    memset(&g_hmx_sync, 0, sizeof(g_hmx_sync));
    __atomic_store_n(&g_inf.pf_hmx_next_item, 0u, __ATOMIC_RELEASE);
    HVX_Vector *sv = (HVX_Vector *) sh->sc_one;
    sv[0] = Q6_V_vsplat_R(0x00003C00);
    const HVX_Vector z = Q6_V_vzero();
    for (uint32_t v = 1u; v < 16u; ++v) { sv[v] = z; }
}

__attribute__((noinline))
static void hmx_pf_pack_pair_f32_to(
    uint16_t (*a_dst)[1024],
    float *eff_dst,
    const float *x0,
    const float *x1,
    uint32_t kt_tot,
    uint32_t global_mg,
    uint32_t local_mg,
    uint32_t p,
    uint32_t mc,
    float eff_mul
) {
    HTP_ASSERT(a_dst != NULL && eff_dst != NULL && p < 16u && kt_tot <= HTP_PF_HMX_MAX_KT);
    HTP_ASSERT(eff_mul > 0.0f && mc <= 512u && global_mg < 32u);
    const uint32_t lr0 = local_mg * 32u + 2u * p, lr1 = lr0 + 1u;
    const uint32_t sr0 = global_mg * 32u + 2u * p, sr1 = sr0 + 1u;
    const HVX_Vector z = Q6_V_vzero();
    HVX_Vector se = z, so = z;
    if (lr0 < mc) {
        const float am = hmx_pf_amax_f32(x0, kt_tot * 32u);
        const float iv = 4.0f / am;
        eff_dst[sr0] = am * 0.25f * eff_mul;
        se = hmx_pf_splat_f32(iv);
    }
    if (lr1 < mc) {
        const float am = hmx_pf_amax_f32(x1, kt_tot * 32u);
        const float iv = 4.0f / am;
        eff_dst[sr1] = am * 0.25f * eff_mul;
        so = hmx_pf_splat_f32(iv);
    }
    const HVX_UVector *u0 = (const HVX_UVector *) x0, *u1 = (const HVX_UVector *) x1;
    for (uint32_t kt = 0u; kt < kt_tot; ++kt) {
        const HVX_Vector xe = (lr0 < mc) ? u0[kt] : z, xo = (lr1 < mc) ? u1[kt] : z;
        const HVX_Vector qe = Q6_Vqf32_vmpy_VsfVsf(xe, se);
        const HVX_Vector qo = Q6_Vqf32_vmpy_VsfVsf(xo, so);
        ((HVX_Vector *) &a_dst[global_mg * kt_tot + kt][0])[p] =
            Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(qo, qe));
    }
}

__attribute__((noinline))
static void hmx_pf_pack_pair_f32_amax(
    uint16_t (*a_dst)[1024],
    float *eff_dst,
    const float *x0,
    const float *x1,
    float am0,
    float am1,
    uint32_t kt_tot,
    uint32_t global_mg,
    uint32_t local_mg,
    uint32_t p,
    uint32_t mc,
    float eff_mul
) {
    HTP_ASSERT(a_dst != NULL && eff_dst != NULL && p < 16u && kt_tot <= HTP_PF_HMX_MAX_KT);
    HTP_ASSERT(eff_mul > 0.0f && mc <= 512u && global_mg < 32u);
    const uint32_t lr0 = local_mg * 32u + 2u * p, lr1 = lr0 + 1u;
    const uint32_t sr0 = global_mg * 32u + 2u * p, sr1 = sr0 + 1u;
    if (lr1 < mc) {
        HTP_ASSERT((((uintptr_t) x0) & 127u) == 0u && (((uintptr_t) x1) & 127u) == 0u);
        eff_dst[sr0] = am0 * 0.25f * eff_mul;
        eff_dst[sr1] = am1 * 0.25f * eff_mul;
        const HVX_Vector se = hmx_pf_splat_f32(4.0f / am0), so = hmx_pf_splat_f32(4.0f / am1);
        const HVX_Vector *u0 = (const HVX_Vector *) x0, *u1 = (const HVX_Vector *) x1;
        for (uint32_t kt = 0u; kt < kt_tot; ++kt) {
            ((HVX_Vector *) &a_dst[global_mg * kt_tot + kt][0])[p] = Q6_Vhf_equals_Wqf32(
                Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(u1[kt], so),
                    Q6_Vqf32_vmpy_VsfVsf(u0[kt], se)));
        }
        return;
    }
    const HVX_Vector z = Q6_V_vzero();
    if (lr0 < mc) {
        HTP_ASSERT((((uintptr_t) x0) & 127u) == 0u);
        eff_dst[sr0] = am0 * 0.25f * eff_mul;
        const HVX_Vector se = hmx_pf_splat_f32(4.0f / am0);
        const HVX_Vector *u0 = (const HVX_Vector *) x0;
        for (uint32_t kt = 0u; kt < kt_tot; ++kt) {
            ((HVX_Vector *) &a_dst[global_mg * kt_tot + kt][0])[p] = Q6_Vhf_equals_Wqf32(
                Q6_W_vcombine_VV(z, Q6_Vqf32_vmpy_VsfVsf(u0[kt], se)));
        }
        return;
    }
    for (uint32_t kt = 0u; kt < kt_tot; ++kt) {
        ((HVX_Vector *) &a_dst[global_mg * kt_tot + kt][0])[p] = z;
    }
}

static void hmx_pf_pack_pair_f32(
    htp_pf_hmx_shared_t *sh,
    const float *x0,
    const float *x1,
    uint32_t kt_tot,
    uint32_t global_mg,
    uint32_t local_mg,
    uint32_t p,
    uint32_t mc,
    float eff_mul
) {
    HTP_ASSERT(sh != NULL && eff_mul > 0.0f && (global_mg + 1u) * kt_tot <= 512u);
    hmx_pf_pack_pair_f32_to(sh->u.gemm.a_crouton, g_hmx_eff_sc, x0, x1, kt_tot,
        global_mg, local_mg, p, mc, eff_mul);
}

__attribute__((noinline))
static void hmx_pf_pack_a_f32_all(
    htp_pf_hmx_shared_t *sh,
    const htp_inf_worker_t *w,
    const float *x_base,
    uint32_t x_stride,
    uint32_t mc,
    uint32_t cols_k,
    const uint8_t *suh_raw,
    uint32_t sc_dtype,
    float eff_mul
) {
    HTP_ASSERT(sh != NULL && w != NULL && x_base != NULL && cols_k <= HTP_PF_HMX_MAX_K);
    HTP_ASSERT((cols_k % 32u) == 0u && mc >= 1u && mc <= HTP_PF_HMX_MAX_M);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw;
    const uint32_t n_mg = (mc + 31u) / 32u, kt_tot = cols_k / 32u;
    hmx_pf_init_sc_and_sync(sh, wid);
    float *rot0 = (float *) &g_inf.stage[wid].buf[0][0];
    float *rot1 = (float *) &g_inf.stage[wid].buf[0][128];
    float *suh_f32 = (float *) &g_inf.stage[wid].buf[1][0];
    if (suh_raw != NULL) {
        htp_hmx_unpack_scale_f32_hvx(suh_raw, sc_dtype, cols_k, HTP_EXL3_INV_SQRT128, suh_f32);
    }
    uint32_t pb = 0u, pe = 0u;
    htp_partition_sn_range(n_mg * 16u, nw, wid, &pb, &pe);
    for (uint32_t idx = pb; idx < pe; ++idx) {
        const uint32_t mg = idx / 16u, p = idx % 16u;
        const uint32_t r0 = mg * 32u + 2u * p, r1 = r0 + 1u;
        const float *p0 = (r0 < mc) ? (x_base + (uint64_t) r0 * x_stride) : NULL;
        const float *p1 = (r1 < mc) ? (x_base + (uint64_t) r1 * x_stride) : NULL;
        if (suh_raw != NULL) {
            const float am0 = (p0 != NULL)
                ? htp_hmx_rot_fwht128_f32s_amax_hvx(p0, suh_f32, rot0, cols_k / 128u) : 1.0f;
            const float am1 = (p1 != NULL)
                ? htp_hmx_rot_fwht128_f32s_amax_hvx(p1, suh_f32, rot1, cols_k / 128u) : 1.0f;
            hmx_pf_pack_pair_f32_amax(sh->u.gemm.a_crouton, g_hmx_eff_sc, rot0, rot1,
                am0, am1, kt_tot, mg, mg, p, mc, eff_mul);
        } else {
            hmx_pf_pack_pair_f32(sh, p0, p1, kt_tot, mg, mg, p, mc, eff_mul);
        }
    }
    htp_inf_worker_barrier(nw);
}

__attribute__((noinline))
static void hmx_pf_consumer_loop(
    htp_pf_hmx_shared_t *sh,
    const uint16_t *w_base,
    uint64_t slot_u16,
    uint64_t nti_u16,
    uint32_t n_prod,
    uint32_t kt_tot
) {
    HTP_ASSERT(sh != NULL && w_base != NULL && g_inf.hmx_busy != NULL);
    HTP_ASSERT(n_prod >= 1u && n_prod <= HTP_PF_HMX_PRODUCERS && kt_tot >= 1u);
    *g_inf.hmx_busy = 1u;
    __asm__ volatile("syncht" ::: "memory");
    for (;;) {
        uint32_t did = 0u, all_done = 1u;
        for (uint32_t p = 0u; p < n_prod; ++p) {
            for (uint32_t s = 0u; s < 2u; ++s) {
                if (__atomic_load_n(&g_hmx_sync.slot_state[p][s], __ATOMIC_ACQUIRE) != 1u) {
                    continue;
                }
                const uint32_t nt = g_hmx_sync.slot_nt[p][s];
                const uint32_t kt0 = g_hmx_sync.slot_kt0[p][s];
                const uint32_t nw_t = g_hmx_sync.slot_n_w[p][s];
                const uint32_t a_tile0 = g_hmx_sync.slot_a_tile0[p][s];
                const uint32_t cur_mg = g_hmx_sync.slot_n_mg[p][s];
                const uint16_t *ws = w_base + ((uint64_t) p * 2u + s) * slot_u16;
                uint16_t *o_slot = &sh->u.gemm.o_buf[p][s][0][0][0];
                for (uint32_t nti = 0u; nti < nw_t; ++nti) {
                    for (uint32_t mg = 0u; mg < cur_mg; ++mg) {
                        htp_hmx_mxfp16_burst(&sh->u.gemm.a_crouton[a_tile0 + mg * kt_tot + kt0][0],
                            ws + (uint64_t) nti * nti_u16,
                            o_slot + (uint64_t) (nti * HTP_PF_HMX_MAX_MG + mg) * 1024u,
                            sh->sc_one, nt);
                    }
                }
                __atomic_store_n(&g_hmx_sync.slot_state[p][s], 2u, __ATOMIC_RELEASE);
                did = 1u;
            }
            if (__atomic_load_n(&g_hmx_sync.prod_done[p], __ATOMIC_ACQUIRE) == 0u) {
                all_done = 0u;
            }
        }
        if (did == 0u && all_done != 0u) { break; }
    }
    *g_inf.hmx_busy = 0u;
    __asm__ volatile("syncht" ::: "memory");
}

static inline void hmx_pf_publish_slot(
    uint32_t p,
    uint32_t s,
    uint32_t nt,
    uint32_t kt0,
    uint32_t n_w,
    uint32_t a_tile0,
    uint32_t n_mg
) {
    HTP_ASSERT(p < HTP_PF_HMX_PRODUCERS && s < 2u && nt >= 1u && nt <= 32u);
    HTP_ASSERT(n_w >= 1u && n_w <= 2u && n_mg >= 1u && n_w * n_mg <= 2u * HTP_PF_HMX_MAX_MG);
    g_hmx_sync.slot_nt[p][s] = nt;
    g_hmx_sync.slot_kt0[p][s] = kt0;
    g_hmx_sync.slot_n_w[p][s] = n_w;
    g_hmx_sync.slot_a_tile0[p][s] = a_tile0;
    g_hmx_sync.slot_n_mg[p][s] = n_mg;
    __atomic_store_n(&g_hmx_sync.slot_state[p][s], 1u, __ATOMIC_RELEASE);
}

static inline void hmx_pf_wait_slot_o(uint32_t p, uint32_t s) {
    HTP_ASSERT(p < HTP_PF_HMX_PRODUCERS && s < 2u);
    HTP_ASSERT(g_inf.hmx_locked != 0u);
    while (__atomic_load_n(&g_hmx_sync.slot_state[p][s], __ATOMIC_ACQUIRE) != 2u) {
    }
}

static inline void hmx_pf_release_slot(uint32_t p, uint32_t s) {
    HTP_ASSERT(p < HTP_PF_HMX_PRODUCERS && s < 2u);
    HTP_ASSERT(g_inf.hmx_locked != 0u);
    __atomic_store_n(&g_hmx_sync.slot_state[p][s], 0u, __ATOMIC_RELEASE);
}

static inline void hmx_pf_axpy128(float *dst, const float *src, float alpha) {
    HTP_ASSERT(dst != NULL && src != NULL && sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(g_inf.cfg.hidden_size > 0u);
    HVX_UVector *du = (HVX_UVector *) dst;
    const HVX_UVector *su = (const HVX_UVector *) src;
    const HVX_Vector va = hmx_pf_splat_f32(alpha);
    for (uint32_t v = 0u; v < 4u; ++v) {
        du[v] = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(va, su[v]), du[v]));
    }
}

static void hmx_pf_finish_q4s_blk(
    htp_worker_stage_t *st,
    const htp_pf_hmx_wbuf_t *wb,
    uint32_t p,
    uint32_t blk,
    uint32_t mc,
    uint32_t sc_dtype,
    const uint8_t *svh_raw,
    float *y_out,
    uint32_t y_stride,
    float *moe_dst,
    const uint32_t *etm,
    const float *etw,
    uint32_t buf_slot
) {
    HTP_ASSERT(st != NULL && wb != NULL && svh_raw != NULL && p < HTP_PF_HMX_PRODUCERS);
    HTP_ASSERT(y_out != NULL || (moe_dst != NULL && etm != NULL && etw != NULL));
    const uint64_t sb = (sc_dtype == HTP_SCALE_F16 || sc_dtype == HTP_SCALE_BF16) ? 2ULL : 4ULL;
    htp_hmx_unpack_scale_f32_hvx(svh_raw + (uint64_t) blk * 128ULL * sb, sc_dtype, 128u,
        HTP_EXL3_INV_SQRT128, (float *) st->aux);
    const float *svh_f32 = (const float *) st->aux;
    if (moe_dst == NULL) {
        htp_hmx_finish_ypre_store_hvx(
            &wb->q4m.y_pre[p][0][0][0], &wb->q4m.y_pre[p][1][0][0],
            &wb->q4m.y_pre[p][2][0][0], &wb->q4m.y_pre[p][3][0][0],
            mc, svh_f32, y_out, y_stride, blk * 128u);
        return;
    }
    float *u_tmp = (float *) &st->buf[buf_slot][264];
    for (uint32_t m0 = 0u; m0 < mc; m0 += 16u) {
        const uint32_t cm = (mc - m0 < 16u) ? (mc - m0) : 16u;
        htp_hmx_finish_ypre_up_tmp_hvx(
            &wb->q4m.y_pre[p][0][m0][0], &wb->q4m.y_pre[p][1][m0][0],
            &wb->q4m.y_pre[p][2][m0][0], &wb->q4m.y_pre[p][3][m0][0],
            cm, svh_f32, u_tmp);
        for (uint32_t k = 0u; k < cm; ++k) {
            hmx_pf_axpy128(moe_dst + (uint64_t) etm[m0 + k] * y_stride + blk * 128u,
                u_tmp + k * 128u, etw[m0 + k]);
        }
    }
}

static void hmx_pf_drain_q4s_slot(
    htp_pf_hmx_shared_t *sh,
    htp_pf_hmx_wbuf_t *wb,
    uint32_t p,
    uint32_t s,
    uint32_t half,
    uint32_t kb,
    uint32_t mc,
    uint32_t n_mg,
    uint32_t sc_off
) {
    HTP_ASSERT(sh != NULL && wb != NULL && p < HTP_PF_HMX_PRODUCERS && s < 2u && half < 2u);
    HTP_ASSERT(n_mg >= 1u && n_mg <= HTP_PF_HMX_MAX_MG && sc_off + mc <= HTP_PF_HMX_MAX_M);
    hmx_pf_wait_slot_o(p, s);
    for (uint32_t nti = 0u; nti < 2u; ++nti) {
        for (uint32_t mg = 0u; mg < n_mg; ++mg) {
            const uint32_t mo = mg * 32u;
            const uint32_t cur_m = (mc - mo < 32u) ? (mc - mo) : 32u;
            htp_hmx_uncrouton_o_acc_hvx(&sh->u.gemm.o_buf[p][s][nti][mg][0],
                g_hmx_eff_sc + sc_off + mo, cur_m, (kb == 0u) ? 1u : 0u,
                &wb->q4m.y_pre[p][half * 2u + nti][mo][0]);
        }
    }
    hmx_pf_release_slot(p, s);
}

static void hmx_pf_q4s_prefetch(
    uint32_t wid,
    htp_worker_stage_t *st,
    const uint8_t *tiles,
    uint32_t sk_cnt,
    uint32_t blk,
    uint32_t n_kb,
    uint32_t it,
    uint32_t db,
    uint32_t bp
) {
    HTP_ASSERT(tiles != NULL && st != NULL && n_kb >= 1u && db < 2u);
    HTP_ASSERT(wid < HTP_MAX_WORKERS && sk_cnt >= 1u);
    const uint32_t half = it / n_kb, kb = it % n_kb;
    const uint32_t sk0 = kb * 8u, cur_sk = (sk_cnt - sk0 < 8u) ? (sk_cnt - sk0) : 8u;
    const uint8_t *src = tiles + ((uint64_t) (blk * 2u + half) * sk_cnt + sk0) * 4224ULL;
    hmx_pf_udma_1d_start(wid, st->buf[db], src, cur_sk * 4224u, bp);
}

static uint32_t hmx_pf_prod_q4s_blk(
    uint32_t wid,
    htp_pf_hmx_shared_t *sh,
    htp_pf_hmx_wbuf_t *wb,
    const uint8_t *tiles,
    uint32_t cols_k,
    uint32_t blk,
    uint32_t mc,
    uint32_t a_tile0,
    uint32_t n_mg,
    uint32_t sc_off,
    uint32_t u,
    uint32_t bp,
    uint32_t *db_io,
    uint32_t skip_init,
    uint32_t defer_final,
    uint32_t *fin_s_out,
    uint32_t *fin_h_out,
    uint32_t *fin_kb_out
) {
    HTP_ASSERT(wid >= 1u && sh != NULL && wb != NULL && tiles != NULL);
    HTP_ASSERT((cols_k % 128u) == 0u && cols_k <= HTP_PF_HMX_MAX_K && n_mg <= HTP_PF_HMX_MAX_MG);
    const uint32_t p = wid - 1u, sk_cnt = cols_k / 128u, n_kb = (sk_cnt + 7u) / 8u;
    const uint32_t n_it = 2u * n_kb;
    htp_worker_stage_t *st = &g_inf.stage[wid];
    uint32_t db = (db_io != NULL) ? *db_io : 0u;
    if (u != 0u && skip_init == 0u) {
        hmx_pf_q4s_prefetch(wid, st, tiles, sk_cnt, blk, n_kb, 0u, db, bp);
        hmx_pf_udma_wait();
    }
    uint32_t cur_s = 0u, has_prev = 0u, prev_h = 0u, prev_kb = 0u;
    for (uint32_t it = 0u; it < n_it; ++it) {
        const uint32_t half = it / n_kb, kb = it % n_kb, sk0 = kb * 8u;
        const uint32_t cur_sk = (sk_cnt - sk0 < 8u) ? (sk_cnt - sk0) : 8u;
        if (u != 0u && it + 1u < n_it) {
            hmx_pf_q4s_prefetch(wid, st, tiles, sk_cnt, blk, n_kb, it + 1u, db ^ 1u, bp);
        } else if (u == 0u) {
            const HVX_UVector *su = (const HVX_UVector *) (tiles +
                ((uint64_t) (blk * 2u + half) * sk_cnt + sk0) * 4224ULL);
            for (uint32_t v = 0u; v < cur_sk * 33u; ++v) { st->buf[db][v].v = su[v]; }
        }
        for (uint32_t k = 0u; k < cur_sk; ++k) {
            htp_hmx_dequant_q4s_st_hvx(&st->buf[db][k * 33u],
                &wb->q4m.q4[p][cur_s][0][k * 4u][0], &wb->q4m.q4[p][cur_s][1][k * 4u][0]);
        }
        hmx_pf_publish_slot(p, cur_s, cur_sk * 4u, sk0 * 4u, 2u, a_tile0, n_mg);
        if (has_prev != 0u) {
            hmx_pf_drain_q4s_slot(sh, wb, p, cur_s ^ 1u, prev_h, prev_kb, mc, n_mg, sc_off);
        }
        if (u != 0u && it + 1u < n_it) { hmx_pf_udma_wait(); db ^= 1u; }
        has_prev = 1u; prev_h = half; prev_kb = kb; cur_s ^= 1u;
    }
    if (db_io != NULL) { *db_io = db; }
    if (defer_final != 0u && has_prev != 0u) {
        *fin_s_out = cur_s ^ 1u; *fin_h_out = prev_h; *fin_kb_out = prev_kb;
        return 1u;
    }
    if (has_prev != 0u) {
        hmx_pf_drain_q4s_slot(sh, wb, p, cur_s ^ 1u, prev_h, prev_kb, mc, n_mg, sc_off);
    }
    return 0u;
}

__attribute__((noinline))
static void hmx_pf_exec_q4s_core(
    const htp_inf_worker_t *w,
    const uint8_t *tiles,
    const uint8_t *svh,
    uint32_t rows_n,
    uint32_t cols_k,
    uint32_t sc_dtype,
    uint32_t mc,
    float *y_out,
    uint32_t y_stride,
    float *moe_dst,
    const uint32_t *etm,
    const float *etw,
    uint32_t u,
    uint32_t bp
) {
    HTP_ASSERT(w != NULL && tiles != NULL && svh != NULL);
    HTP_ASSERT((rows_n % 128u) == 0u && g_inf.cur_nw >= 2u);
    htp_pf_hmx_shared_t *sh = (htp_pf_hmx_shared_t *) g_inf.pf_shared_vtcm;
    htp_pf_hmx_wbuf_t *wb = (htp_pf_hmx_wbuf_t *) g_inf.pf_vtcm;
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, n_blk = rows_n / 128u;
    const uint32_t n_mg = (mc + 31u) / 32u, kt_tot = cols_k / 32u, sk_cnt = cols_k / 128u;
    const uint32_t n_kb = (sk_cnt + 7u) / 8u;
    if (wid == 0u) {
        hmx_pf_consumer_loop(sh, &wb->q4m.q4[0][0][0][0][0],
            2ULL * 32ULL * 1024ULL, 32ULL * 1024ULL, nw - 1u, kt_tot);
        return;
    }
    const uint32_t p = wid - 1u;
    htp_worker_stage_t *st = &g_inf.stage[wid];
    uint32_t db = 0u, blk = __atomic_fetch_add(&g_inf.pf_hmx_next_item, 1u, __ATOMIC_ACQ_REL);
    if (u != 0u && blk < n_blk) {
        hmx_pf_q4s_prefetch(wid, st, tiles, sk_cnt, blk, n_kb, 0u, 0u, bp);
        hmx_pf_udma_wait();
    }
    while (blk < n_blk) {
        uint32_t fs = 0u, fh = 0u, fkb = 0u;
        const uint32_t def = hmx_pf_prod_q4s_blk(wid, sh, wb, tiles, cols_k, blk, mc,
            0u, n_mg, 0u, u, bp, &db, 1u, 1u, &fs, &fh, &fkb);
        const uint32_t nblk = __atomic_fetch_add(&g_inf.pf_hmx_next_item, 1u, __ATOMIC_ACQ_REL);
        if (u != 0u && nblk < n_blk) {
            hmx_pf_q4s_prefetch(wid, st, tiles, sk_cnt, nblk, n_kb, 0u, db ^ 1u, bp);
        }
        if (def != 0u) { hmx_pf_drain_q4s_slot(sh, wb, p, fs, fh, fkb, mc, n_mg, 0u); }
        hmx_pf_finish_q4s_blk(st, wb, p, blk, mc, sc_dtype, svh, y_out, y_stride,
            moe_dst, etm, etw, db);
        if (u != 0u && nblk < n_blk) { hmx_pf_udma_wait(); db ^= 1u; }
        blk = nblk;
    }
    __atomic_store_n(&g_hmx_sync.prod_done[p], 1u, __ATOMIC_RELEASE);
}

__attribute__((noinline))
static void hmx_pf_job_q4s(const htp_inf_worker_t *w, uint32_t u, uint32_t bp) {
    HTP_ASSERT(w != NULL && g_inf.pf_shared_vtcm != NULL && g_inf.pf_vtcm != NULL);
    HTP_ASSERT(g_inf.cur_tiles != NULL && g_inf.pf_x_in != NULL && g_inf.pf_y_out != NULL);
    htp_pf_hmx_shared_t *sh = (htp_pf_hmx_shared_t *) g_inf.pf_shared_vtcm;
    const uint32_t m0 = g_inf.pf_m0, mc = g_inf.pf_m_cnt;
    const uint32_t cols_k = g_inf.cur_desc.cols_k, rows_n = g_inf.cur_desc.rows_n;
    hmx_pf_pack_a_f32_all(sh, w, g_inf.pf_x_in + (uint64_t) m0 * g_inf.pf_in_stride,
        g_inf.pf_in_stride, mc, cols_k, g_inf.cur_suh, g_inf.cur_desc.scale_dtype, 0.125f);
    hmx_pf_exec_q4s_core(w, g_inf.cur_tiles, g_inf.cur_svh, rows_n, cols_k,
        g_inf.cur_desc.scale_dtype, mc, g_inf.pf_y_out + (uint64_t) m0 * g_inf.pf_out_stride,
        g_inf.pf_out_stride, NULL, NULL, NULL, u, bp);
}

static void hmx_pf_drain_2nt_slot(
    htp_pf_hmx_shared_t *sh,
    htp_pf_hmx_wbuf_t *wb,
    uint32_t p,
    uint32_t s,
    uint32_t nw_t,
    uint32_t first_k,
    uint32_t mc,
    uint32_t n_mg
) {
    HTP_ASSERT(sh != NULL && wb != NULL && p < HTP_PF_HMX_PRODUCERS && s < 2u && nw_t <= 2u);
    HTP_ASSERT(n_mg >= 1u && n_mg <= HTP_PF_HMX_MAX_MG);
    hmx_pf_wait_slot_o(p, s);
    for (uint32_t nti = 0u; nti < nw_t; ++nti) {
        for (uint32_t mg = 0u; mg < n_mg; ++mg) {
            const uint32_t mo = mg * 32u;
            const uint32_t cur_m = (mc - mo < 32u) ? (mc - mo) : 32u;
            htp_hmx_uncrouton_o_acc_hvx(&sh->u.gemm.o_buf[p][s][nti][mg][0], g_hmx_eff_sc + mo,
                cur_m, first_k, &wb->q4m.y_pre[p][nti][mo][0]);
        }
    }
    hmx_pf_release_slot(p, s);
}

static void hmx_pf_finish_f16_item(
    const htp_pf_hmx_wbuf_t *wb,
    uint32_t p,
    uint32_t r0,
    uint32_t nw_t,
    uint32_t rows,
    uint32_t mc,
    float *y_out,
    uint32_t y_stride
) {
    HTP_ASSERT(wb != NULL && y_out != NULL && p < HTP_PF_HMX_PRODUCERS && nw_t <= 2u);
    HTP_ASSERT(r0 < rows && mc <= HTP_PF_HMX_MAX_M);
    for (uint32_t nti = 0u; nti < nw_t; ++nti) {
        const uint32_t row_base = r0 + nti * 32u;
        const uint32_t r_cnt = (rows - row_base < 32u) ? (rows - row_base) : 32u;
        if (r_cnt == 32u) {
            for (uint32_t m = 0u; m < mc; ++m) {
                ((HVX_UVector *) (y_out + (uint64_t) m * y_stride + row_base))[0] =
                    ((const HVX_Vector *) &wb->q4m.y_pre[p][nti][m][0])[0];
            }
        } else {
            for (uint32_t m = 0u; m < mc; ++m) {
                memcpy(y_out + (uint64_t) m * y_stride + row_base,
                    &wb->q4m.y_pre[p][nti][m][0], r_cnt * sizeof(float));
            }
        }
    }
}

static void hmx_pf_f16_prefetch(
    uint32_t wid,
    htp_worker_stage_t *st,
    const uint16_t *w_rows,
    uint32_t rows,
    uint32_t cols,
    uint32_t r0,
    uint32_t nw_t,
    uint32_t kt_tot,
    uint32_t it,
    uint32_t db,
    uint32_t bp
) {
    HTP_ASSERT(st != NULL && w_rows != NULL && nw_t >= 1u && nw_t <= 2u && db < 2u);
    HTP_ASSERT(wid < HTP_MAX_WORKERS && rows >= 1u && cols >= 64u);
    const uint32_t kt0 = (it / nw_t) * 16u, nti = it % nw_t;
    const uint32_t cur_kt = (kt_tot - kt0 < 16u) ? (kt_tot - kt0) : 16u, cur_k = cur_kt * 32u;
    const uint32_t rb = r0 + nti * 32u, rc = (rows - rb < 32u) ? (rows - rb) : 32u;
    const uint16_t *src = w_rows + (uint64_t) rb * cols + kt0 * 32u;
    hmx_pf_udma_2d_start(wid, &st->buf[0][db * 256u], src, cur_k * 2u, rc, cols * 2u,
        cur_k * 2u, bp);
}

static void hmx_pf_prod_f16_item(
    uint32_t wid,
    htp_pf_hmx_shared_t *sh,
    htp_pf_hmx_wbuf_t *wb,
    const uint16_t *w_rows,
    uint32_t rows,
    uint32_t cols,
    uint32_t item,
    uint32_t mc,
    uint32_t u,
    uint32_t bp
) {
    HTP_ASSERT(wid >= 1u && sh != NULL && wb != NULL && w_rows != NULL);
    HTP_ASSERT((cols % 64u) == 0u && cols <= HTP_PF_HMX_MAX_K);
    const uint32_t p = wid - 1u, r0 = item * 64u, rem_r = rows - r0;
    const uint32_t nw_t = (rem_r > 32u) ? 2u : 1u, n_mg = (mc + 31u) / 32u;
    const uint32_t kt_tot = cols / 32u, n_it = ((kt_tot + 15u) / 16u) * nw_t;
    htp_worker_stage_t *st = &g_inf.stage[wid];
    if (u != 0u) {
        hmx_pf_f16_prefetch(wid, st, w_rows, rows, cols, r0, nw_t, kt_tot, 0u, 0u, bp);
        hmx_pf_udma_wait();
    }
    uint32_t cur_s = 0u, has_prev = 0u, prev_first = 0u, db = 0u;
    for (uint32_t it = 0u; it < n_it; ++it) {
        const uint32_t kt0 = (it / nw_t) * 16u, nti = it % nw_t;
        const uint32_t cur_kt = (kt_tot - kt0 < 16u) ? (kt_tot - kt0) : 16u;
        const uint32_t rb = r0 + nti * 32u, rc = (rows - rb < 32u) ? (rows - rb) : 32u;
        if (u != 0u && it + 1u < n_it) {
            hmx_pf_f16_prefetch(wid, st, w_rows, rows, cols, r0, nw_t, kt_tot, it + 1u,
                db ^ 1u, bp);
        }
        const uint16_t *wp = (u != 0u) ? (const uint16_t *) &st->buf[0][db * 256u]
            : (w_rows + (uint64_t) rb * cols + kt0 * 32u);
        const uint32_t ws = (u != 0u) ? (cur_kt * 32u) : cols;
        for (uint32_t kt = 0u; kt < cur_kt; ++kt) {
            htp_hmx_pack_f16_w_tile_hvx(wp, ws, rc, kt * 32u,
                st->buf[1], &wb->q4m.q4[p][cur_s][nti][kt][0]);
        }
        if (nti + 1u == nw_t) {
            hmx_pf_publish_slot(p, cur_s, cur_kt, kt0, nw_t, 0u, n_mg);
            if (has_prev != 0u) {
                hmx_pf_drain_2nt_slot(sh, wb, p, cur_s ^ 1u, nw_t, prev_first, mc, n_mg);
            }
            has_prev = 1u;
            prev_first = (kt0 == 0u) ? 1u : 0u;
            cur_s ^= 1u;
        }
        if (u != 0u && it + 1u < n_it) { hmx_pf_udma_wait(); db ^= 1u; }
    }
    if (has_prev != 0u) {
        hmx_pf_drain_2nt_slot(sh, wb, p, cur_s ^ 1u, nw_t, prev_first, mc, n_mg);
    }
}

__attribute__((noinline))
static void hmx_pf_job_f16(const htp_inf_worker_t *w, uint32_t u, uint32_t bp) {
    HTP_ASSERT(w != NULL && g_inf.pf_shared_vtcm != NULL && g_inf.pf_vtcm != NULL);
    HTP_ASSERT(g_inf.cur_vec_a != NULL && g_inf.pf_x_in != NULL && g_inf.pf_y_out != NULL);
    htp_pf_hmx_shared_t *sh = (htp_pf_hmx_shared_t *) g_inf.pf_shared_vtcm;
    htp_pf_hmx_wbuf_t *wb = (htp_pf_hmx_wbuf_t *) g_inf.pf_vtcm;
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw;
    const uint32_t m0 = g_inf.pf_m0, mc = g_inf.pf_m_cnt, cols = g_inf.cur_op_cols;
    const uint32_t rows = g_inf.cur_rows_chunk, n_items = (rows + 63u) / 64u;
    const uint32_t kt_tot = cols / 32u;
    hmx_pf_pack_a_f32_all(sh, w, g_inf.pf_x_in + (uint64_t) m0 * g_inf.pf_in_stride,
        g_inf.pf_in_stride, mc, cols, NULL, 0u, 1.0f);
    if (wid == 0u) {
        hmx_pf_consumer_loop(sh, &wb->q4m.q4[0][0][0][0][0],
            2ULL * 32ULL * 1024ULL, 32ULL * 1024ULL, nw - 1u, kt_tot);
        return;
    }
    const uint32_t p = wid - 1u;
    const uint16_t *w_rows = (const uint16_t *) g_inf.cur_vec_a;
    float *y_out = g_inf.pf_y_out + (uint64_t) m0 * g_inf.pf_out_stride;
    for (;;) {
        const uint32_t item = __atomic_fetch_add(&g_inf.pf_hmx_next_item, 1u, __ATOMIC_ACQ_REL);
        if (item >= n_items) { break; }
        hmx_pf_prod_f16_item(wid, sh, wb, w_rows, rows, cols, item, mc, u, bp);
        const uint32_t r0 = item * 64u, nw_t = (rows - r0 > 32u) ? 2u : 1u;
        hmx_pf_finish_f16_item(wb, p, r0, nw_t, rows, mc, y_out, g_inf.pf_out_stride);
    }
    __atomic_store_n(&g_hmx_sync.prod_done[p], 1u, __ATOMIC_RELEASE);
}

__attribute__((noinline))
static void hmx_pf_pack_a_f16_1k_pair(
    htp_pf_hmx_shared_t *sh,
    const uint16_t *row0,
    const uint16_t *row1,
    uint32_t mg,
    uint32_t p,
    uint32_t r0,
    uint32_t r1,
    uint32_t mc
) {
    HTP_ASSERT(sh != NULL && p < 16u && mg < 16u);
    HTP_ASSERT(mc >= 1u && mc <= 512u);
    uint16_t h0 = 0x3C00u, h1 = 0x3C00u;
    if (r0 < mc) {
        HTP_ASSERT(row0 != NULL);
        const float a0 = hmx_pf_amax_f16_pair(row0, NULL, 1024u);
        h0 = htp_f32_to_f16_pure(1.0f / a0);
        g_hmx_eff_sc[r0] = (1.0f / htp_f16_to_f32_pure(h0)) * 8.0f;
    }
    if (r1 < mc) {
        HTP_ASSERT(row1 != NULL);
        const float a1 = hmx_pf_amax_f16_pair(row1, NULL, 1024u);
        h1 = htp_f32_to_f16_pure(1.0f / a1);
        g_hmx_eff_sc[r1] = (1.0f / htp_f16_to_f32_pure(h1)) * 8.0f;
    }
    const HVX_Vector inv_v = Q6_V_vsplat_R((int32_t) (((uint32_t) h1 << 16u) | h0));
    const HVX_Vector z = Q6_V_vzero();
    const HVX_Vector *u0 = (r0 < mc) ? ((const HVX_Vector *) row0) : NULL;
    const HVX_Vector *u1 = (r1 < mc) ? ((const HVX_Vector *) row1) : NULL;
    for (uint32_t kv = 0u; kv < 16u; ++kv) {
        const HVX_VectorPair sh_p = Q6_W_vshuff_VVR(
            (u1 != NULL) ? u1[kv] : z, (u0 != NULL) ? u0[kv] : z, -2);
        ((HVX_Vector *) &sh->u.gemm.a_crouton[mg * 32u + 2u * kv + 0u][0])[p] =
            Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_lo_W(sh_p), inv_v));
        ((HVX_Vector *) &sh->u.gemm.a_crouton[mg * 32u + 2u * kv + 1u][0])[p] =
            Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_V_hi_W(sh_p), inv_v));
    }
}

static inline HVX_VectorPair hmx_pf_sigmoid_v_x2(HVX_Vector x0, HVX_Vector x1) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u && HTP_EXL3_INV_SQRT128 > 0.0f);
    HTP_ASSERT(sizeof(HVX_VectorPair) == 256u);
    const HVX_Vector m_abs = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector m_sgn = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector c32 = hmx_pf_splat_f32(32.0f);
    const HVX_Vector ax0 = Q6_Vsf_vmin_VsfVsf(Q6_V_vand_VV(x0, m_abs), c32);
    const HVX_Vector ax1 = Q6_Vsf_vmin_VsfVsf(Q6_V_vand_VV(x1, m_abs), c32);
    const HVX_Vector sc = hmx_pf_splat_f32(1.4426950408889634f);
    HVX_Vector s0 = hmx_pf_mpy_sf(Q6_V_vxor_VV(ax0, m_sgn), sc);
    HVX_Vector s1 = hmx_pf_mpy_sf(Q6_V_vxor_VV(ax1, m_sgn), sc);
    __asm__("" : "+v"(s0), "+v"(s1));
    const HVX_Vector h05 = hmx_pf_splat_f32(-0.5f);
    const HVX_Vector k0 = Q6_Vw_equals_Vsf(hmx_pf_add_sf(s0, h05));
    const HVX_Vector k1 = Q6_Vw_equals_Vsf(hmx_pf_add_sf(s1, h05));
    const HVX_Vector r0 = hmx_pf_sub_sf(s0, Q6_Vsf_equals_Vw(k0));
    const HVX_Vector r1 = hmx_pf_sub_sf(s1, Q6_Vsf_equals_Vw(k1));
    const HVX_Vector c3 = hmx_pf_splat_f32(0.05583828f), c2 = hmx_pf_splat_f32(0.24263948f);
    const HVX_Vector c1 = hmx_pf_splat_f32(0.69313673f), c0 = hmx_pf_splat_f32(0.99992456f);
    HVX_Vector p0 = hmx_pf_add_sf(c2, hmx_pf_mpy_sf(r0, c3));
    HVX_Vector p1 = hmx_pf_add_sf(c2, hmx_pf_mpy_sf(r1, c3));
    p0 = hmx_pf_add_sf(c1, hmx_pf_mpy_sf(r0, p0));
    p1 = hmx_pf_add_sf(c1, hmx_pf_mpy_sf(r1, p1));
    p0 = hmx_pf_add_sf(c0, hmx_pf_mpy_sf(r0, p0));
    p1 = hmx_pf_add_sf(c0, hmx_pf_mpy_sf(r1, p1));
    const HVX_Vector c127 = Q6_V_vsplat_R(127), one = hmx_pf_splat_f32(1.0f);
    const HVX_Vector zv = Q6_V_vzero();
    const HVX_Vector z0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(c32, ax0),
        hmx_pf_mpy_sf(p0, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(k0, c127), 23)), zv);
    const HVX_Vector z1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(c32, ax1),
        hmx_pf_mpy_sf(p1, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(k1, c127), 23)), zv);
    const HVX_Vector y0 = hmx_pf_add_sf(z0, one), y1 = hmx_pf_add_sf(z1, one);
    const HVX_Vector a2 = hmx_pf_splat_f32(0.3230f), a1 = hmx_pf_splat_f32(-1.4538f);
    const HVX_Vector a0 = hmx_pf_splat_f32(2.1208f), two = hmx_pf_splat_f32(2.0f);
    HVX_Vector i0 = hmx_pf_add_sf(hmx_pf_mpy_sf(y0, hmx_pf_add_sf(hmx_pf_mpy_sf(a2, y0), a1)), a0);
    HVX_Vector i1 = hmx_pf_add_sf(hmx_pf_mpy_sf(y1, hmx_pf_add_sf(hmx_pf_mpy_sf(a2, y1), a1)), a0);
    i0 = hmx_pf_mpy_sf(i0, hmx_pf_sub_sf(two, hmx_pf_mpy_sf(y0, i0)));
    i1 = hmx_pf_mpy_sf(i1, hmx_pf_sub_sf(two, hmx_pf_mpy_sf(y1, i1)));
    return Q6_W_vcombine_VV(
        Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(zv, x1), hmx_pf_mpy_sf(z1, i1), i1),
        Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(zv, x0), hmx_pf_mpy_sf(z0, i0), i0));
}

__attribute__((noinline))
static void hmx_hc_sum_silu_vtcm_row(
    const htp_pf_hmx_wbuf_t *wb,
    uint32_t m,
    float inv_hc,
    float *dst
) {
    HTP_ASSERT(wb != NULL && dst != NULL && m < 512u && inv_hc > 0.0f);
    const HVX_Vector vih = hmx_pf_splat_f32(inv_hc);
    HVX_Vector *out = (HVX_Vector *) dst;
    for (uint32_t rt = 0u; rt < 8u; rt += 2u) {
        const HVX_Vector s0a = hmx_pf_add_sf(
            ((const HVX_Vector *) &wb->hc.u.hc_t[0][rt][m][0])[0],
            ((const HVX_Vector *) &wb->hc.u.hc_t[1][rt][m][0])[0]);
        const HVX_Vector s0b = hmx_pf_add_sf(
            ((const HVX_Vector *) &wb->hc.u.hc_t[2][rt][m][0])[0],
            ((const HVX_Vector *) &wb->hc.u.hc_t[3][rt][m][0])[0]);
        const HVX_Vector s1a = hmx_pf_add_sf(
            ((const HVX_Vector *) &wb->hc.u.hc_t[0][rt + 1u][m][0])[0],
            ((const HVX_Vector *) &wb->hc.u.hc_t[1][rt + 1u][m][0])[0]);
        const HVX_Vector s1b = hmx_pf_add_sf(
            ((const HVX_Vector *) &wb->hc.u.hc_t[2][rt + 1u][m][0])[0],
            ((const HVX_Vector *) &wb->hc.u.hc_t[3][rt + 1u][m][0])[0]);
        const HVX_Vector x0 = hmx_pf_mpy_sf(hmx_pf_add_sf(s0a, s0b), vih);
        const HVX_Vector x1 = hmx_pf_mpy_sf(hmx_pf_add_sf(s1a, s1b), vih);
        const HVX_VectorPair sg = hmx_pf_sigmoid_v_x2(x0, x1);
        out[rt + 0u] = hmx_pf_mpy_sf(x0, Q6_V_lo_W(sg));
        out[rt + 1u] = hmx_pf_mpy_sf(x1, Q6_V_hi_W(sg));
    }
}

__attribute__((noinline))
static void hmx_pf_hc_pack_up_a(
    htp_pf_hmx_shared_t *sh,
    const htp_pf_hmx_wbuf_t *wb,
    const htp_inf_worker_t *w,
    uint32_t mc
) {
    HTP_ASSERT(sh != NULL && wb != NULL && w != NULL && mc >= 1u && mc <= 512u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw;
    const uint32_t hcm = g_inf.cfg.hc_mult, n_mg = (mc + 31u) / 32u;
    const float inv_hc = 1.0f / (float) hcm;
    hmx_pf_init_sc_and_sync(sh, wid);
    float *t0 = (float *) g_inf.stage[wid].buf[0], *t1 = (float *) g_inf.stage[wid].buf[1];
    uint32_t pb = 0u, pe = 0u;
    htp_partition_sn_range(n_mg * 16u, nw, wid, &pb, &pe);
    for (uint32_t idx = pb; idx < pe; ++idx) {
        const uint32_t mg = idx / 16u, p = idx % 16u, r0 = mg * 32u + 2u * p, r1 = r0 + 1u;
        if (r0 < mc) { hmx_hc_sum_silu_vtcm_row(wb, r0, inv_hc, t0); }
        if (r1 < mc) { hmx_hc_sum_silu_vtcm_row(wb, r1, inv_hc, t1); }
        hmx_pf_pack_pair_f32(sh, t0, t1, 8u, mg, mg, p, mc, 8.0f);
    }
    htp_inf_worker_barrier(nw);
}

static void hmx_pf_hc_drain_down_vtcm(
    htp_pf_hmx_shared_t *sh,
    htp_pf_hmx_wbuf_t *wb,
    uint32_t p,
    uint32_t slot,
    uint32_t rt,
    uint32_t kb,
    const float *dn_sc,
    uint32_t kh,
    uint32_t mc,
    uint32_t n_mg
) {
    HTP_ASSERT(sh != NULL && wb != NULL && dn_sc != NULL && p < HTP_PF_HMX_PRODUCERS);
    HTP_ASSERT(slot < 2u && rt < 8u && kb < 4u && kh < 8u && n_mg <= 16u);
    hmx_pf_wait_slot_o(p, slot);
    const uint16_t *o_slot = &sh->u.gemm.o_buf[p][slot][0][0][0];
    const float *wsp = dn_sc + rt * 32u;
    for (uint32_t mg = 0u; mg < n_mg; ++mg) {
        const uint32_t mo = mg * 32u, cm = (mc - mo < 32u) ? (mc - mo) : 32u;
        htp_hmx_uncrouton_o_scaled_acc_hvx(o_slot + (uint64_t) mg * 1024u,
            g_hmx_eff_sc + mo, wsp, cm, (kh == 0u) ? 1u : 0u, &wb->hc.u.hc_t[kb][rt][mo][0]);
    }
    hmx_pf_release_slot(p, slot);
}

__attribute__((noinline))
static void hmx_pf_hc_prod_down_kh(
    uint32_t wid,
    htp_pf_hmx_shared_t *sh,
    htp_pf_hmx_wbuf_t *wb,
    const int8_t *w_dn,
    const float *dn_sc,
    uint32_t kh,
    uint32_t mc,
    uint32_t u,
    uint32_t bp
) {
    HTP_ASSERT(wid >= 1u && sh != NULL && wb != NULL && w_dn != NULL && dn_sc != NULL);
    HTP_ASSERT(kh < 8u && mc >= 1u && mc <= 512u);
    const uint32_t p = wid - 1u, n_mg = (mc + 31u) / 32u;
    htp_worker_stage_t *st = &g_inf.stage[wid];
    uint32_t item = __atomic_fetch_add(&g_inf.pf_hmx_next_item, 1u, __ATOMIC_ACQ_REL);
    if (u != 0u && item < 32u) {
        const uint32_t rt = item >> 2u, kb = item & 3u;
        hmx_pf_udma_2d_start(wid, &st->buf[0][0],
            w_dn + (uint64_t) (rt * 32u) * 8192u + kh * 1024u + kb * 256u,
            256u, 32u, 8192u, 256u, bp);
        hmx_pf_udma_wait();
    }
    uint32_t cur_s = 0u, db = 0u, has_prev = 0u, prt = 0u, pkb = 0u;
    while (item < 32u) {
        const uint32_t rt = item >> 2u, kb = item & 3u;
        const uint32_t nitem = __atomic_fetch_add(&g_inf.pf_hmx_next_item, 1u, __ATOMIC_ACQ_REL);
        if (u != 0u && nitem < 32u) {
            const uint32_t nrt = nitem >> 2u, nkb = nitem & 3u;
            hmx_pf_udma_2d_start(wid, &st->buf[0][(db ^ 1u) * 64u],
                w_dn + (uint64_t) (nrt * 32u) * 8192u + kh * 1024u + nkb * 256u,
                256u, 32u, 8192u, 256u, bp);
        }
        const int8_t *wp = (u != 0u) ? (const int8_t *) &st->buf[0][db * 64u]
            : (w_dn + (uint64_t) (rt * 32u) * 8192u + kh * 1024u + kb * 256u);
        const uint32_t ws = (u != 0u) ? 256u : 8192u;
        htp_hmx_pack_i8_w_4tiles_hvx(wp, ws, 32u, 0u, &st->buf[0][128],
            &wb->hc.hc_w[p][cur_s][0][0]);
        htp_hmx_pack_i8_w_4tiles_hvx(wp, ws, 32u, 128u, &st->buf[0][128],
            &wb->hc.hc_w[p][cur_s][4][0]);
        hmx_pf_publish_slot(p, cur_s, 8u, kb * 8u, 1u, 0u, n_mg);
        if (has_prev != 0u) {
            hmx_pf_hc_drain_down_vtcm(sh, wb, p, cur_s ^ 1u, prt, pkb, dn_sc, kh, mc, n_mg);
        }
        if (u != 0u && nitem < 32u) { hmx_pf_udma_wait(); db ^= 1u; }
        has_prev = 1u; prt = rt; pkb = kb; cur_s ^= 1u; item = nitem;
    }
    if (has_prev != 0u) {
        hmx_pf_hc_drain_down_vtcm(sh, wb, p, cur_s ^ 1u, prt, pkb, dn_sc, kh, mc, n_mg);
    }
}

__attribute__((noinline))
static void hmx_pf_hc_load_hcn_kh(
    uint32_t wid,
    uint32_t nw,
    htp_pf_hmx_shared_t *sh,
    const uint16_t *hcn_f16,
    uint32_t kh,
    uint32_t mc,
    uint32_t u,
    uint32_t bp
) {
    HTP_ASSERT(wid < nw && nw >= 2u && sh != NULL && hcn_f16 != NULL);
    HTP_ASSERT(kh < 8u && mc >= 1u && mc <= 512u && bp <= 1u);
    uint32_t mb = 0u, me = 0u;
    htp_partition_sn_range(mc, nw, wid, &mb, &me);
    if (mb >= me) { return; }
    uint8_t *hcn_lo = (uint8_t *) &sh->u.gemm.a_crouton[128][0];
    uint8_t *hcn_hi = (uint8_t *) &sh->u.gemm.aux;
    if (u == 0u) {
        for (uint32_t m = mb; m < me; ++m) {
            uint8_t *dst = (m < 256u) ? (hcn_lo + (uint64_t) m * 2176u)
                : (hcn_hi + (uint64_t) (m - 256u) * 2176u);
            memcpy(dst, hcn_f16 + ((uint64_t) kh * mc + m) * 1024u, 2048u);
        }
        return;
    }
    uint32_t nd = 0u;
    if (mb < 256u) {
        const uint32_t end_lo = (me < 256u) ? me : 256u;
        hmx_pf_udma_fill2d(&g_hmx_desc[wid][nd++], NULL, hcn_lo + (uint64_t) mb * 2176u,
            hcn_f16 + ((uint64_t) kh * mc + mb) * 1024u,
            2048u, end_lo - mb, 2048u, 2176u, bp, 0u);
    }
    if (me > 256u) {
        const uint32_t beg_hi = (mb > 256u) ? mb : 256u;
        if (nd > 0u) { g_hmx_desc[wid][0].t0.next = &g_hmx_desc[wid][nd]; }
        hmx_pf_udma_fill2d(&g_hmx_desc[wid][nd++], NULL,
            hcn_hi + (uint64_t) (beg_hi - 256u) * 2176u,
            hcn_f16 + ((uint64_t) kh * mc + beg_hi) * 1024u,
            2048u, me - beg_hi, 2048u, 2176u, bp, 0u);
    }
    hmx_pf_udma_kick_n(wid, nd);
    hmx_pf_udma_wait();
}

__attribute__((always_inline))
static inline void hmx_pf_hc_drain_vc_core(
    const uint16_t *o_slot,
    const uint8_t *hcn_lo,
    const uint8_t *hcn_hi,
    const float *wsp,
    float (*y_vc)[32],
    uint32_t vc,
    uint32_t mc,
    uint32_t n_mg,
    uint32_t is_first
) {
    HTP_ASSERT(o_slot != NULL && hcn_lo != NULL && hcn_hi != NULL && wsp != NULL);
    HTP_ASSERT(y_vc != NULL && vc < 32u && mc >= 1u && n_mg <= 16u && is_first <= 1u);
    const HVX_Vector wsc = ((const HVX_UVector *) wsp)[0];
    const HVX_Vector one_hf = Q6_V_vsplat_R(0x3C003C00);
    const uint32_t vcol_b = (vc >> 1u) * 128u, vc_odd = vc & 1u;
    const HVX_VectorPred q_odd = Q6_Q_vcmp_gt_VwVw(
        Q6_V_vsplat_R((int32_t) vc_odd), Q6_V_vzero());
    for (uint32_t mg = 0u; mg < n_mg; ++mg) {
        const uint32_t mo = mg * 32u, cm = (mc - mo < 32u) ? (mc - mo) : 32u;
        const HVX_Vector *ov = (const HVX_Vector *) (o_slot + (uint64_t) mg * 1024u);
        const uint8_t *h_mg = ((mg < 8u) ? (hcn_lo + (uint64_t) mo * 2176u)
            : (hcn_hi + (uint64_t) (mo - 256u) * 2176u)) + vcol_b;
        const float *eff = g_hmx_eff_sc + mo;
        HVX_Vector *yv = (HVX_Vector *) &y_vc[mo][0];
        for (uint32_t p = 0u; p < (cm >> 1u); ++p) {
            const uint32_t r0 = 2u * p, r1 = r0 + 1u;
            const HVX_VectorPair pr = Q6_Wqf32_vmpy_VhfVhf(ov[p], one_hf);
            const HVX_Vector g0 = hmx_pf_mpy_sf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pr)),
                hmx_pf_mpy_sf(wsc, hmx_pf_splat_f32(eff[r0])));
            const HVX_Vector g1 = hmx_pf_mpy_sf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pr)),
                hmx_pf_mpy_sf(wsc, hmx_pf_splat_f32(eff[r1])));
            const HVX_VectorPair sg = hmx_pf_sigmoid_v_x2(g0, g1);
            const HVX_Vector h0 = ((const HVX_Vector *) (h_mg + (uint64_t) r0 * 2176u))[0];
            const HVX_Vector h1 = ((const HVX_Vector *) (h_mg + (uint64_t) r1 * 2176u))[0];
            const HVX_VectorPair h_sh = Q6_W_vshuff_VVR(h1, h0, -64);
            const HVX_Vector h01 = Q6_V_vmux_QVV(q_odd, Q6_V_hi_W(h_sh), Q6_V_lo_W(h_sh));
            const HVX_VectorPair hp = Q6_Wqf32_vmpy_VhfVhf(h01, one_hf);
            const HVX_VectorPair hs = Q6_W_vshuff_VVR(
                Q6_Vsf_equals_Vqf32(Q6_V_hi_W(hp)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(hp)), -4);
            const HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(sg), Q6_V_lo_W(hs));
            const HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(sg), Q6_V_hi_W(hs));
            if (is_first != 0u) {
                yv[r0] = Q6_Vsf_equals_Vqf32(q0);
                yv[r1] = Q6_Vsf_equals_Vqf32(q1);
            } else {
                yv[r0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(q0, yv[r0]));
                yv[r1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(q1, yv[r1]));
            }
        }
        if ((cm & 1u) != 0u) {
            const uint32_t p = cm >> 1u, r0 = cm - 1u;
            const HVX_VectorPair pr = Q6_Wqf32_vmpy_VhfVhf(ov[p], one_hf);
            const HVX_Vector g0 = hmx_pf_mpy_sf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pr)),
                hmx_pf_mpy_sf(wsc, hmx_pf_splat_f32(eff[r0])));
            const HVX_Vector sg0 = Q6_V_lo_W(hmx_pf_sigmoid_v_x2(g0, g0));
            const HVX_Vector h0 = ((const HVX_Vector *) (h_mg + (uint64_t) r0 * 2176u))[0];
            const HVX_VectorPair hp = Q6_Wqf32_vmpy_VhfVhf(h0, one_hf);
            const HVX_VectorPair hs = Q6_W_vshuff_VVR(
                Q6_Vsf_equals_Vqf32(Q6_V_hi_W(hp)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(hp)), -4);
            const HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(
                sg0, (vc_odd == 0u) ? Q6_V_lo_W(hs) : Q6_V_hi_W(hs));
            yv[r0] = (is_first != 0u) ? Q6_Vsf_equals_Vqf32(q0)
                : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(q0, yv[r0]));
        }
    }
}

__attribute__((noinline))
static void hmx_pf_hc_drain_vc_s0(
    const uint16_t *o_slot,
    const uint8_t *hcn_lo,
    const uint8_t *hcn_hi,
    const float *wsp,
    float (*y_vc)[32],
    uint32_t vc,
    uint32_t mc,
    uint32_t n_mg
) {
    HTP_ASSERT(o_slot != NULL && hcn_lo != NULL && hcn_hi != NULL);
    HTP_ASSERT(wsp != NULL && y_vc != NULL && vc < 32u);
    hmx_pf_hc_drain_vc_core(o_slot, hcn_lo, hcn_hi, wsp, y_vc, vc, mc, n_mg, 1u);
}

__attribute__((noinline))
static void hmx_pf_hc_drain_vc_acc(
    const uint16_t *o_slot,
    const uint8_t *hcn_lo,
    const uint8_t *hcn_hi,
    const float *wsp,
    float (*y_vc)[32],
    uint32_t vc,
    uint32_t mc,
    uint32_t n_mg
) {
    HTP_ASSERT(o_slot != NULL && hcn_lo != NULL && hcn_hi != NULL);
    HTP_ASSERT(wsp != NULL && y_vc != NULL && vc < 32u);
    hmx_pf_hc_drain_vc_core(o_slot, hcn_lo, hcn_hi, wsp, y_vc, vc, mc, n_mg, 0u);
}

static void hmx_pf_hc_fused_drain_vc(
    htp_pf_hmx_shared_t *sh,
    htp_pf_hmx_wbuf_t *wb,
    uint32_t p,
    uint32_t slot,
    uint32_t vc,
    const float *wsp,
    uint32_t mc,
    uint32_t n_mg,
    uint32_t is_first
) {
    HTP_ASSERT(sh != NULL && wb != NULL && wsp != NULL && p < HTP_PF_HMX_PRODUCERS);
    HTP_ASSERT(slot < 2u && vc < 32u && n_mg >= 1u && n_mg <= 16u && is_first <= 1u);
    hmx_pf_wait_slot_o(p, slot);
    const uint16_t *o_slot = &sh->u.gemm.o_buf[p][slot][0][0][0];
    const uint8_t *hcn_lo = (const uint8_t *) &sh->u.gemm.a_crouton[128][0];
    const uint8_t *hcn_hi = (const uint8_t *) &sh->u.gemm.aux;
    if (is_first != 0u) {
        hmx_pf_hc_drain_vc_s0(o_slot, hcn_lo, hcn_hi, wsp, wb->hc.u.y_half[vc], vc, mc, n_mg);
    } else {
        hmx_pf_hc_drain_vc_acc(o_slot, hcn_lo, hcn_hi, wsp, wb->hc.u.y_half[vc], vc, mc, n_mg);
    }
    hmx_pf_release_slot(p, slot);
}

__attribute__((noinline))
static void hmx_pf_hc_prod_up_hs(
    uint32_t wid,
    htp_pf_hmx_shared_t *sh,
    htp_pf_hmx_wbuf_t *wb,
    const int8_t *w_up,
    const float *w_sc,
    uint32_t half,
    uint32_t s,
    uint32_t mc,
    uint32_t n_mg,
    uint32_t u,
    uint32_t bp
) {
    HTP_ASSERT(wid >= 1u && sh != NULL && wb != NULL && w_up != NULL && w_sc != NULL);
    HTP_ASSERT(half < 2u && s < 4u && mc >= 1u && mc <= 512u && n_mg <= 16u);
    const uint32_t p = wid - 1u, vc_base = half * 32u, first = (s == 0u) ? 1u : 0u;
    const uint64_t s_row_off = (uint64_t) s * 2048u;
    htp_worker_stage_t *st = &g_inf.stage[wid];
    uint32_t vc = __atomic_fetch_add(&g_inf.pf_hmx_next_item, 1u, __ATOMIC_ACQ_REL);
    if (u != 0u && vc < 32u) {
        hmx_pf_udma_1d_start(wid, &st->buf[0][0],
            w_up + (s_row_off + (uint64_t) (vc_base + vc) * 32u) * 256u, 8192u, bp);
        hmx_pf_udma_wait();
    }
    uint32_t slot = 0u, w_db = 0u, has_prev = 0u, pvc = 0u;
    while (vc < 32u) {
        const uint32_t nvc = __atomic_fetch_add(&g_inf.pf_hmx_next_item, 1u, __ATOMIC_ACQ_REL);
        if (u != 0u && nvc < 32u) {
            hmx_pf_udma_1d_start(wid, &st->buf[0][(w_db ^ 1u) * 64u],
                w_up + (s_row_off + (uint64_t) (vc_base + nvc) * 32u) * 256u, 8192u, bp);
        }
        const int8_t *wp = (u != 0u) ? ((const int8_t *) &st->buf[0][w_db * 64u])
            : (w_up + (s_row_off + (uint64_t) (vc_base + vc) * 32u) * 256u);
        htp_hmx_pack_i8_w_4tiles_hvx(wp, 256u, 32u, 0u, &st->buf[0][128],
            &wb->hc.hc_w[p][slot][0][0]);
        htp_hmx_pack_i8_w_4tiles_hvx(wp, 256u, 32u, 128u, &st->buf[0][128],
            &wb->hc.hc_w[p][slot][4][0]);
        hmx_pf_publish_slot(p, slot, 8u, 0u, 1u, 0u, n_mg);
        if (has_prev != 0u) {
            hmx_pf_hc_fused_drain_vc(sh, wb, p, slot ^ 1u, pvc,
                w_sc + s_row_off + (uint64_t) (vc_base + pvc) * 32u, mc, n_mg, first);
        }
        if (u != 0u && nvc < 32u) { hmx_pf_udma_wait(); w_db ^= 1u; }
        has_prev = 1u; pvc = vc; slot ^= 1u; vc = nvc;
    }
    if (has_prev != 0u) {
        hmx_pf_hc_fused_drain_vc(sh, wb, p, slot ^ 1u, pvc,
            w_sc + s_row_off + (uint64_t) (vc_base + pvc) * 32u, mc, n_mg, first);
    }
}

__attribute__((noinline))
static void hmx_pf_hc_store_y_half(
    uint32_t wid,
    uint32_t nw,
    const htp_pf_hmx_wbuf_t *wb,
    uint32_t half,
    uint32_t mc,
    float *y_out,
    uint32_t u,
    uint32_t bp
) {
    HTP_ASSERT(wid < nw && nw >= 2u && wb != NULL && y_out != NULL);
    HTP_ASSERT(half < 2u && mc >= 1u && mc <= 512u && bp <= 1u);
    uint32_t mb = 0u, me = 0u;
    htp_partition_sn_range(mc, nw, wid, &mb, &me);
    if (mb >= me) { return; }
    const HVX_Vector c25 = hmx_pf_splat_f32(0.25f);
    if (u == 0u) {
        for (uint32_t m = mb; m < me; ++m) {
            HVX_UVector *dst = (HVX_UVector *) (
                y_out + (uint64_t) m * 2048u + (uint64_t) half * 1024u);
            for (uint32_t vc = 0u; vc < 32u; ++vc) {
                dst[vc] = hmx_pf_mpy_sf(
                    ((const HVX_Vector *) &wb->hc.u.y_half[vc][m][0])[0], c25);
            }
        }
        return;
    }
    htp_worker_stage_t *st = &g_inf.stage[wid];
    uint32_t db = 0u, has_prev = 0u;
    for (uint32_t m = mb; m < me; m += 16u) {
        const uint32_t cm = (me - m < 16u) ? (me - m) : 16u;
        HVX_Vector *dst = (HVX_Vector *) st->buf[db];
        for (uint32_t k = 0u; k < cm; ++k) {
            for (uint32_t vc = 0u; vc < 32u; ++vc) {
                dst[k * 32u + vc] = hmx_pf_mpy_sf(
                    ((const HVX_Vector *) &wb->hc.u.y_half[vc][m + k][0])[0], c25);
            }
        }
        if (has_prev != 0u) { hmx_pf_udma_wait(); }
        hmx_pf_udma_fill2d(&g_hmx_desc[wid][0], NULL,
            y_out + (uint64_t) m * 2048u + (uint64_t) half * 1024u,
            st->buf[db], 4096u, cm, 4096u, 8192u, 0u, bp);
        hmx_pf_udma_kick_n(wid, 1u);
        has_prev = 1u; db ^= 1u;
    }
    if (has_prev != 0u) { hmx_pf_udma_wait(); }
}

__attribute__((noinline))
static void hmx_pf_hc_run_up(
    const htp_inf_worker_t *w,
    htp_pf_hmx_shared_t *sh,
    htp_pf_hmx_wbuf_t *wb,
    const int8_t *w_up,
    const float *w_sc,
    const uint16_t *hcn_f16,
    uint32_t mc,
    float *y_out,
    uint32_t u,
    uint32_t bp
) {
    HTP_ASSERT(w != NULL && sh != NULL && wb != NULL && w_up != NULL && w_sc != NULL);
    HTP_ASSERT(hcn_f16 != NULL && y_out != NULL && g_inf.cur_nw >= 2u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, n_mg = (mc + 31u) / 32u;
    for (uint32_t half = 0u; half < 2u; ++half) {
        for (uint32_t s = 0u; s < 4u; ++s) {
            hmx_pf_hc_load_hcn_kh(wid, nw, sh, hcn_f16, s * 2u + half, mc, u, bp);
            if (wid == 0u) {
                memset(&g_hmx_sync, 0, sizeof(g_hmx_sync));
                __atomic_store_n(&g_inf.pf_hmx_next_item, 0u, __ATOMIC_RELEASE);
            }
            htp_inf_worker_barrier(nw);
            if (wid == 0u) {
                hmx_pf_consumer_loop(sh, &wb->hc.hc_w[0][0][0][0],
                    8ULL * 1024ULL, 8ULL * 1024ULL, nw - 1u, 8u);
            } else {
                hmx_pf_hc_prod_up_hs(wid, sh, wb, w_up, w_sc, half, s, mc, n_mg, u, bp);
                __atomic_store_n(&g_hmx_sync.prod_done[wid - 1u], 1u, __ATOMIC_RELEASE);
            }
            htp_inf_worker_barrier(nw);
        }
        hmx_pf_hc_store_y_half(wid, nw, wb, half, mc, y_out, u, bp);
        if (half == 0u) { htp_inf_worker_barrier(nw); }
    }
}

__attribute__((noinline))
static void hmx_pf_hc_norm_tok_4s(
    float *xs_m,
    const float *py_m,
    const float *post_m,
    const float *nw_v,
    float eps,
    uint16_t *f16_dst,
    htp_vec_u *scratch
) {
    HTP_ASSERT(xs_m != NULL && post_m != NULL && nw_v != NULL && f16_dst != NULL);
    HTP_ASSERT((((uintptr_t) xs_m | (uintptr_t) nw_v | (uintptr_t) f16_dst) & 127u) == 0u);
    HTP_ASSERT(py_m == NULL || (((uintptr_t) py_m) & 127u) == 0u);
    HTP_ASSERT(scratch != NULL && eps > 0.0f);
    const HVX_Vector z = Q6_V_vzero();
    for (uint32_t s = 0u; s < 4u; ++s) {
        HVX_Vector *xu = (HVX_Vector *) (xs_m + (uint64_t) s * 2048u);
        const HVX_Vector *nwu = (const HVX_Vector *) (nw_v + (uint64_t) s * 2048u);
        HVX_Vector a0 = z, a1 = z, a2 = z, a3 = z;
        if (py_m != NULL) {
            const HVX_Vector *pu = (const HVX_Vector *) py_m;
            const HVX_Vector vp = hmx_pf_splat_f32(post_m[s]);
            for (uint32_t v = 0u; v < 64u; v += 4u) {
                const HVX_Vector u0 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vp, pu[v + 0u]), xu[v + 0u]));
                const HVX_Vector u1 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vp, pu[v + 1u]), xu[v + 1u]));
                const HVX_Vector u2 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vp, pu[v + 2u]), xu[v + 2u]));
                const HVX_Vector u3 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vp, pu[v + 3u]), xu[v + 3u]));
                xu[v + 0u] = u0; xu[v + 1u] = u1; xu[v + 2u] = u2; xu[v + 3u] = u3;
                a0 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(u0, u0), a0));
                a1 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(u1, u1), a1));
                a2 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(u2, u2), a2));
                a3 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(u3, u3), a3));
            }
        } else {
            for (uint32_t v = 0u; v < 64u; v += 4u) {
                const HVX_Vector x0 = xu[v + 0u], x1 = xu[v + 1u];
                const HVX_Vector x2 = xu[v + 2u], x3 = xu[v + 3u];
                a0 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x0, x0), a0));
                a1 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x1, x1), a1));
                a2 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x2, x2), a2));
                a3 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x3, x3), a3));
            }
        }
        HVX_Vector acc = hmx_pf_add_sf(hmx_pf_add_sf(a0, a1), hmx_pf_add_sf(a2, a3));
        for (uint32_t sh = 64u; sh >= 4u; sh >>= 1u) {
            acc = hmx_pf_add_sf(acc, Q6_V_vror_VR(acc, (int32_t) sh));
        }
        const float sq = htp_f32_from_bits((uint32_t) Q6_R_vextract_VR(acc, 0));
        const HVX_Vector vi = hmx_pf_splat_f32(htp_rsqrtf_pure(sq / 2048.0f + eps));
        HVX_Vector *du = (HVX_Vector *) (f16_dst + (uint64_t) s * 2048u);
        for (uint32_t b = 0u; b < 32u; ++b) {
            const HVX_Vector f0 = hmx_pf_mpy_sf(hmx_pf_mpy_sf(xu[2u * b], vi), nwu[2u * b]);
            const HVX_Vector f1 = hmx_pf_mpy_sf(
                hmx_pf_mpy_sf(xu[2u * b + 1u], vi), nwu[2u * b + 1u]);
            const HVX_VectorPair eo = Q6_W_vdeal_VVR(f1, f0, -4);
            du[b] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                Q6_Vqf32_vadd_VsfVsf(Q6_V_hi_W(eo), z),
                Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(eo), z)));
        }
    }
    (void) scratch;
}

static inline uint32_t hmx_pf_hc_norm_push_f16_wb(
    uint32_t wid,
    uint32_t nd,
    const uint16_t *f16_src,
    uint16_t *hcn_f16,
    uint32_t mc,
    uint32_t m_tok,
    uint32_t bp
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && f16_src != NULL && hcn_f16 != NULL);
    HTP_ASSERT(nd + 8u <= 16u && m_tok < mc && bp <= 1u);
    for (uint32_t kh = 0u; kh < 8u; ++kh) {
        hmx_pf_udma_fill1d(&g_hmx_desc[wid][nd], NULL,
            hcn_f16 + ((uint64_t) kh * mc + m_tok) * 1024u,
            f16_src + (uint64_t) kh * 1024u, 2048u, 0u, bp);
        ++nd;
    }
    return nd;
}

__attribute__((noinline))
static void hmx_pf_hc_inj4_tok_hvx(
    const uint16_t *f16_8k,
    const uint16_t *w_inj_f16,
    const float *sc4,
    float inv_hc,
    float *post_m
) {
    HTP_ASSERT(f16_8k != NULL && w_inj_f16 != NULL && sc4 != NULL && post_m != NULL);
    HTP_ASSERT((((uintptr_t) f16_8k) & 127u) == 0u && (((uintptr_t) w_inj_f16) & 127u) == 0u);
    const HVX_Vector *xu = (const HVX_Vector *) f16_8k;
    const HVX_Vector *w0 = (const HVX_Vector *) (w_inj_f16 + 0u * 8192u);
    const HVX_Vector *w1 = w0 + 128u, *w2 = w0 + 256u, *w3 = w0 + 384u;
    HVX_Vector a0l = Q6_V_vzero(), a0h = Q6_V_vzero();
    HVX_Vector a1l = Q6_V_vzero(), a1h = Q6_V_vzero();
    HVX_Vector a2l = Q6_V_vzero(), a2h = Q6_V_vzero();
    HVX_Vector a3l = Q6_V_vzero(), a3h = Q6_V_vzero();
    for (uint32_t k = 0u; k < 128u; ++k) {
        const HVX_Vector x = xu[k];
        const HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(w0[k], x);
        a0l = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(p0), a0l));
        a0h = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(p0), a0h));
        const HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(w1[k], x);
        a1l = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(p1), a1l));
        a1h = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(p1), a1h));
        const HVX_VectorPair p2 = Q6_Wqf32_vmpy_VhfVhf(w2[k], x);
        a2l = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(p2), a2l));
        a2h = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(p2), a2h));
        const HVX_VectorPair p3 = Q6_Wqf32_vmpy_VhfVhf(w3[k], x);
        a3l = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(p3), a3l));
        a3h = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(p3), a3h));
    }
    HVX_Vector a0 = hmx_pf_add_sf(a0l, a0h), a1 = hmx_pf_add_sf(a1l, a1h);
    HVX_Vector a2 = hmx_pf_add_sf(a2l, a2h), a3 = hmx_pf_add_sf(a3l, a3h);
    for (uint32_t sh = 64u; sh >= 4u; sh >>= 1u) {
        a0 = hmx_pf_add_sf(a0, Q6_V_vror_VR(a0, (int32_t) sh));
        a1 = hmx_pf_add_sf(a1, Q6_V_vror_VR(a1, (int32_t) sh));
        a2 = hmx_pf_add_sf(a2, Q6_V_vror_VR(a2, (int32_t) sh));
        a3 = hmx_pf_add_sf(a3, Q6_V_vror_VR(a3, (int32_t) sh));
    }
    const float d0 = htp_f32_from_bits((uint32_t) Q6_R_vextract_VR(a0, 0));
    const float d1 = htp_f32_from_bits((uint32_t) Q6_R_vextract_VR(a1, 0));
    const float d2 = htp_f32_from_bits((uint32_t) Q6_R_vextract_VR(a2, 0));
    const float d3 = htp_f32_from_bits((uint32_t) Q6_R_vextract_VR(a3, 0));
    post_m[0] = 2.0f * htp_sigmoidf_pure(d0 * sc4[0] * inv_hc);
    post_m[1] = 2.0f * htp_sigmoidf_pure(d1 * sc4[1] * inv_hc);
    post_m[2] = 2.0f * htp_sigmoidf_pure(d2 * sc4[2] * inv_hc);
    post_m[3] = 2.0f * htp_sigmoidf_pure(d3 * sc4[3] * inv_hc);
}

__attribute__((noinline))
static void hmx_pf_hc_norm_direct(
    const htp_inf_worker_t *w,
    const float *nw_p,
    float *xs,
    const float *py,
    float *post,
    const uint16_t *w_inj_f16,
    const float *sc4,
    uint32_t fi,
    uint16_t *hcn_f16,
    uint32_t mc
) {
    HTP_ASSERT(w != NULL && nw_p != NULL && xs != NULL && post != NULL && hcn_f16 != NULL);
    HTP_ASSERT(mc >= 1u && mc <= 512u && g_inf.cur_nw >= 2u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw;
    const float inv_hc = 1.0f / (float) g_inf.cfg.hc_mult;
    uint32_t mb = 0u, me = 0u;
    htp_partition_sn_range(mc, nw, wid, &mb, &me);
    uint16_t *f16_tok = (uint16_t *) &g_inf.stage[wid].buf[1][0];
    for (uint32_t m = mb; m < me; ++m) {
        for (uint32_t s = 0u; s < 4u; ++s) {
            uint16_t *dst_s = f16_tok + s * 2048u;
            htp_op_hc_apply_rmsnorm_f16_1w_hvx(xs + ((uint64_t) m * 4u + s) * 2048u,
                (py != NULL) ? (py + (uint64_t) m * 2048u) : NULL, post[m * 8u + s],
                nw_p + s * 2048u, 2048u, g_inf.cur_rms_eps, (float *) g_inf.stage[wid].buf[0],
                dst_s, &g_inf.ws->workers[wid].tmp_buf[0]);
            memcpy(hcn_f16 + ((uint64_t) (2u * s) * mc + m) * 1024u, dst_s, 2048u);
            memcpy(hcn_f16 + ((uint64_t) (2u * s + 1u) * mc + m) * 1024u, dst_s + 1024u, 2048u);
        }
        if (fi != 0u) {
            hmx_pf_hc_inj4_tok_hvx(f16_tok, w_inj_f16, sc4, inv_hc, post + m * 8u);
        }
    }
}

static uint32_t hmx_pf_hc_norm_step_dma(
    uint32_t wid,
    float *xs,
    const float *py,
    uint16_t *hcn_f16,
    float *xs_nd,
    float *py_nd,
    uint16_t *f16_prev,
    uint32_t has_prev,
    uint32_t prev_m,
    uint32_t has_nxt,
    uint32_t nxt_m,
    uint32_t mc,
    uint32_t bp
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && xs != NULL && hcn_f16 != NULL);
    HTP_ASSERT(xs_nd != NULL && py_nd != NULL && f16_prev != NULL);
    uint32_t nd = 0u;
    if (has_prev != 0u) {
        if (py != NULL) {
            hmx_pf_udma_fill1d(&g_hmx_desc[wid][nd], NULL, xs + (uint64_t) prev_m * 8192u,
                xs_nd, 32768u, 0u, bp);
            g_hmx_desc[wid][nd++].w[1] |= (1u << 30u);
        }
        nd = hmx_pf_hc_norm_push_f16_wb(wid, nd, f16_prev, hcn_f16, mc, prev_m, bp);
    }
    if (has_nxt != 0u) {
        hmx_pf_udma_fill1d(&g_hmx_desc[wid][nd], NULL, xs_nd,
            xs + (uint64_t) nxt_m * 8192u, 32768u, bp, 0u);
        g_hmx_desc[wid][nd++].w[1] |= (1u << 30u);
        if (py != NULL) {
            hmx_pf_udma_fill1d(&g_hmx_desc[wid][nd++], NULL, py_nd,
                py + (uint64_t) nxt_m * 2048u, 8192u, bp, 0u);
        }
    }
    for (uint32_t k = 0u; k + 1u < nd; ++k) {
        g_hmx_desc[wid][k].t0.next = &g_hmx_desc[wid][k + 1u];
    }
    if (nd > 0u) { hmx_pf_udma_kick_n(wid, nd); }
    return nd;
}

__attribute__((noinline))
static void hmx_pf_hc_norm_worker(
    const htp_inf_worker_t *w,
    const htp_hc_desc_t *hc,
    const uint8_t *base,
    htp_pf_hmx_shared_t *sh,
    htp_pf_hmx_wbuf_t *wb,
    float *xs,
    const float *py,
    float *post,
    const float *sc4,
    uint32_t fi,
    uint16_t *hcn_f16,
    uint32_t mc,
    uint32_t u,
    uint32_t bp
) {
    HTP_ASSERT(w != NULL && hc != NULL && base != NULL && sh != NULL && wb != NULL);
    HTP_ASSERT(post != NULL && hcn_f16 != NULL && mc >= 1u && mc <= 512u && g_inf.cur_nw <= 8u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw;
    uint16_t *w_inj_f16 = &sh->u.gemm.a_crouton[0][0];
    if (fi != 0u) {
        uint32_t vb = 0u, ve = 0u;
        htp_partition_sn_range(256u, nw, wid, &vb, &ve);
        const HVX_UVector *wi_u = (const HVX_UVector *) (base + hc->inject_off);
        HVX_Vector *wd_v = (HVX_Vector *) w_inj_f16;
        for (uint32_t v = vb; v < ve; ++v) {
            const HVX_VectorPair w16 = Q6_Wh_vsxt_Vb(wi_u[v]);
            const HVX_VectorPair wl = Q6_W_vshuff_VVR(Q6_V_hi_W(w16), Q6_V_lo_W(w16), -2);
            wd_v[2u * v + 0u] = Q6_Vhf_equals_Vh(Q6_V_lo_W(wl));
            wd_v[2u * v + 1u] = Q6_Vhf_equals_Vh(Q6_V_hi_W(wl));
        }
        htp_inf_worker_barrier(nw);
    }
    const float *nw_p = (const float *) (base + hc->norm_off);
    if (u == 0u) {
        hmx_pf_hc_norm_direct(w, nw_p, xs, py, post, w_inj_f16, sc4, fi, hcn_f16, mc);
        return;
    }
    uint32_t mb = 0u, me = 0u;
    htp_partition_sn_range(mc, nw, wid, &mb, &me);
    if (mb >= me) { return; }
    htp_worker_stage_t *st = &g_inf.stage[wid];
    float *nw_v = (float *) &st->buf[1][0], inv_hc = 1.0f / (float) g_inf.cfg.hc_mult;
    float *xs_v[2] = {(float *) &st->buf[0][0], (float *) &st->buf[1][256]};
    float *py_v[2] = {(float *) &st->buf[0][256], (float *) &st->buf[0][320]};
    uint16_t *f16_v[2] = {
        (uint16_t *) &st->buf[0][384], (uint16_t *) (wb->hc.u.norm_pad + (uint64_t) wid * 16384u)
    };
    hmx_pf_udma_fill1d(&g_hmx_desc[wid][0], &g_hmx_desc[wid][1], nw_v, nw_p, 32768u, bp, 0u);
    hmx_pf_udma_fill1d(&g_hmx_desc[wid][1], (py != NULL) ? &g_hmx_desc[wid][2] : NULL,
        xs_v[0], xs + (uint64_t) mb * 8192u, 32768u, bp, 0u);
    if (py != NULL) {
        hmx_pf_udma_fill1d(&g_hmx_desc[wid][2], NULL, py_v[0], py + (uint64_t) mb * 2048u,
            8192u, bp, 0u);
    }
    hmx_pf_udma_kick_n(wid, (py != NULL) ? 3u : 2u);
    hmx_pf_udma_wait();
    uint32_t db = 0u, has_prev = 0u, prev_m = 0u;
    for (uint32_t m = mb; m < me; ++m) {
        const uint32_t nd = hmx_pf_hc_norm_step_dma(wid, xs, py, hcn_f16, xs_v[db ^ 1u],
            py_v[db ^ 1u], f16_v[db ^ 1u], has_prev, prev_m, (m + 1u < me) ? 1u : 0u,
            m + 1u, mc, bp);
        hmx_pf_hc_norm_tok_4s(xs_v[db], (py != NULL) ? py_v[db] : NULL, post + m * 8u, nw_v,
            g_inf.cur_rms_eps, f16_v[db], &g_inf.ws->workers[wid].tmp_buf[0]);
        if (fi != 0u) {
            hmx_pf_hc_inj4_tok_hvx(f16_v[db], w_inj_f16, sc4, inv_hc, post + m * 8u);
        }
        if (nd > 0u) { hmx_pf_udma_wait(); }
        has_prev = 1u; prev_m = m; db ^= 1u;
    }
    (void) hmx_pf_hc_norm_step_dma(wid, xs, py, hcn_f16, xs_v[db ^ 1u], py_v[db ^ 1u],
        f16_v[db ^ 1u], 1u, prev_m, 0u, 0u, mc, bp);
    hmx_pf_udma_wait();
}

static uint32_t hmx_pf_hc_kick_kh_blk(
    uint32_t wid,
    htp_worker_stage_t *st,
    const uint16_t *hcn_f16,
    uint32_t kh,
    uint32_t idx,
    uint32_t pe,
    uint32_t mc,
    uint32_t db,
    uint32_t bp
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && st != NULL && hcn_f16 != NULL && kh < 8u && db < 2u);
    HTP_ASSERT(idx < pe && bp <= 1u);
    const uint32_t n_pr = (pe - idx < 4u) ? (pe - idx) : 4u, r0 = idx * 2u;
    if (r0 >= mc) { return 0u; }
    const uint32_t rem_r = mc - r0, n_rows = (rem_r < n_pr * 2u) ? rem_r : (n_pr * 2u);
    hmx_pf_udma_1d_start(wid, &st->buf[0][db * 128u],
        hcn_f16 + ((uint64_t) kh * mc + r0) * 1024u, n_rows * 2048u, bp);
    return n_rows;
}

__attribute__((noinline))
static void hmx_pf_hc_pack_kh(
    htp_pf_hmx_shared_t *sh,
    const htp_inf_worker_t *w,
    const uint16_t *hcn_f16,
    uint32_t kh,
    uint32_t mc,
    uint32_t n_mg,
    uint32_t u,
    uint32_t bp
) {
    HTP_ASSERT(sh != NULL && w != NULL && hcn_f16 != NULL && kh < 8u);
    HTP_ASSERT(mc >= 1u && mc <= 512u && n_mg >= 1u && n_mg <= 16u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw;
    htp_worker_stage_t *st = &g_inf.stage[wid];
    hmx_pf_init_sc_and_sync(sh, wid);
    uint32_t pb = 0u, pe = 0u, db = 0u;
    htp_partition_sn_range(n_mg * 16u, nw, wid, &pb, &pe);
    if (u != 0u && pb < pe &&
        hmx_pf_hc_kick_kh_blk(wid, st, hcn_f16, kh, pb, pe, mc, 0u, bp) != 0u) {
        hmx_pf_udma_wait();
    }
    for (uint32_t b_idx = pb; b_idx < pe; b_idx += 4u) {
        const uint32_t n_pr = (pe - b_idx < 4u) ? (pe - b_idx) : 4u, nb_idx = b_idx + 4u;
        const uint32_t kicked = (u != 0u && nb_idx < pe)
            ? hmx_pf_hc_kick_kh_blk(wid, st, hcn_f16, kh, nb_idx, pe, mc, db ^ 1u, bp) : 0u;
        for (uint32_t sub = 0u; sub < n_pr; ++sub) {
            const uint32_t idx = b_idx + sub, mg = idx / 16u, p = idx % 16u;
            const uint32_t r0 = idx * 2u, r1 = r0 + 1u;
            const uint16_t *p0 = (r0 < mc) ? ((u != 0u)
                ? ((const uint16_t *) &st->buf[0][db * 128u] + (uint64_t) (sub * 2u) * 1024u)
                : (hcn_f16 + ((uint64_t) kh * mc + r0) * 1024u)) : NULL;
            const uint16_t *p1 = (r1 < mc && p0 != NULL) ? (p0 + 1024u) : NULL;
            hmx_pf_pack_a_f16_1k_pair(sh, p0, p1, mg, p, r0, r1, mc);
        }
        if (kicked != 0u) { hmx_pf_udma_wait(); db ^= 1u; }
    }
    htp_inf_worker_barrier(nw);
}

__attribute__((noinline))
static void hmx_pf_job_hc_i8(const htp_inf_worker_t *w, uint32_t u, uint32_t bp) {
    HTP_ASSERT(w != NULL && g_inf.cur_hc_desc != NULL && g_inf.cur_hc_base != NULL);
    HTP_ASSERT(g_inf.pf_shared_vtcm != NULL && g_inf.pf_vtcm != NULL && g_inf.cur_nw >= 2u);
    htp_pf_hmx_shared_t *sh = (htp_pf_hmx_shared_t *) g_inf.pf_shared_vtcm;
    htp_pf_hmx_wbuf_t *wb = (htp_pf_hmx_wbuf_t *) g_inf.pf_vtcm;
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, m0 = g_inf.pf_m0, mc = g_inf.pf_m_cnt;
    const uint32_t hcm = g_inf.cfg.hc_mult, h = g_inf.cfg.hidden_size, hc_dim = hcm * h;
    const uint32_t d_rows = g_inf.cfg.hc_lowrank + ((g_inf.cur_hc_fused_inj != 0u) ? hcm : 0u);
    const uint32_t n_mg = (mc + 31u) / 32u;
    const htp_hc_desc_t *hc = g_inf.cur_hc_desc;
    const uint8_t *base = g_inf.cur_hc_base;
    float *xs = (float *) (g_inf.pf_ws + g_inf.pf_lay.x_streams_off) + (uint64_t) m0 * hc_dim;
    float *post = (float *) (g_inf.pf_ws + g_inf.pf_lay.hc_post_off) + (uint64_t) m0 * 8u;
    const float *py = (g_inf.pf_hc_pending_y != NULL)
        ? (g_inf.pf_hc_pending_y + (uint64_t) m0 * h) : NULL;
    uint16_t *hcn_f16 = (uint16_t *) (g_inf.pf_ws + g_inf.pf_lay.hc_xquant_off);
    const int8_t *w_dn = (const int8_t *) (base + hc->down_off);
    const float *dn_sc = (const float *) (base + hc->down_off + (uint64_t) d_rows * hc_dim);
    const uint32_t pw0 = (wid == 0u && g_inf.prof_en != 0u) ? 1u : 0u;
    uint64_t tp = (pw0 != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    hmx_pf_hc_norm_worker(w, hc, base, sh, wb, xs, py, post,
        (g_inf.cur_hc_fused_inj != 0u) ? (dn_sc + 256u) : dn_sc,
        g_inf.cur_hc_fused_inj, hcn_f16, mc, u, bp);
    htp_inf_worker_barrier(nw);
    if (pw0 != 0u) { htp_inf_prof_mark(HTP_PROF_HC_NORM, tp, mc); }
    tp = (pw0 != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    for (uint32_t kh = 0u; kh < 8u; ++kh) {
        hmx_pf_hc_pack_kh(sh, w, hcn_f16, kh, mc, n_mg, u, bp);
        if (wid == 0u) {
            hmx_pf_consumer_loop(sh, &wb->hc.hc_w[0][0][0][0],
                8ULL * 1024ULL, 8ULL * 1024ULL, nw - 1u, 32u);
        } else {
            hmx_pf_hc_prod_down_kh(wid, sh, wb, w_dn, dn_sc, kh, mc, u, bp);
            __atomic_store_n(&g_hmx_sync.prod_done[wid - 1u], 1u, __ATOMIC_RELEASE);
        }
        htp_inf_worker_barrier(nw);
    }
    if (pw0 != 0u) { htp_inf_prof_mark(HTP_PROF_HC_DOWN, tp, mc); }
    tp = (pw0 != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    hmx_pf_hc_pack_up_a(sh, wb, w, mc);
    if (pw0 != 0u) { htp_inf_prof_mark(HTP_PROF_HC_COMB_INJ, tp, mc); }
    tp = (pw0 != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    hmx_pf_hc_run_up(w, sh, wb, (const int8_t *) (base + hc->up_off),
        (const float *) (base + hc->up_off + (uint64_t) hc_dim * g_inf.cfg.hc_lowrank),
        hcn_f16, mc, g_inf.pf_y_out + (uint64_t) m0 * h, u, bp);
    if (pw0 != 0u) { htp_inf_prof_mark(HTP_PROF_HC_UP, tp, mc); }
}

static void hmx_moe_pack_megabatches(void) {
    HTP_ASSERT(g_hmx_moe_n_sb >= 1u && g_hmx_moe_n_sb <= 384u);
    HTP_ASSERT(g_hmx_moe_n_ch >= g_hmx_moe_n_sb && g_hmx_moe_n_ch <= 384u);
    uint32_t mb_n = 0u, mb_ch_beg = 0u, cur_mg = 0u, mg_tot = 0u;
    for (uint32_t sbi = 0u; sbi < g_hmx_moe_n_sb; ++sbi) {
        const uint32_t sb_beg = g_hmx_moe_sbs[sbi].sb_beg;
        const uint32_t sb_end = g_hmx_moe_sbs[sbi].sb_end;
        const uint32_t sb_mg = g_hmx_moe_sbs[sbi].sb_mg;
        if (cur_mg > 0u && cur_mg + sb_mg > 32u) {
            HTP_ASSERT(mb_n < 32u);
            g_hmx_moe_mbs[mb_n].ch_beg = (uint16_t) mb_ch_beg;
            g_hmx_moe_mbs[mb_n].ch_end = (uint16_t) sb_beg;
            g_hmx_moe_mbs[mb_n].mg_beg = (uint16_t) mg_tot;
            g_hmx_moe_mbs[mb_n].mg_cnt = (uint16_t) cur_mg;
            mb_n += 1u;
            mg_tot += cur_mg;
            mb_ch_beg = sb_beg;
            cur_mg = 0u;
        }
        for (uint32_t ci = sb_beg; ci < sb_end; ++ci) {
            g_hmx_moe_chunks[ci].dn_mg_local = (uint16_t) (cur_mg + g_hmx_moe_chunks[ci].mg_off);
        }
        cur_mg += sb_mg;
    }
    if (cur_mg > 0u) {
        HTP_ASSERT(mb_n < 32u);
        g_hmx_moe_mbs[mb_n].ch_beg = (uint16_t) mb_ch_beg;
        g_hmx_moe_mbs[mb_n].ch_end = (uint16_t) g_hmx_moe_n_ch;
        g_hmx_moe_mbs[mb_n].mg_beg = (uint16_t) mg_tot;
        g_hmx_moe_mbs[mb_n].mg_cnt = (uint16_t) cur_mg;
        mb_n += 1u;
    }
    g_hmx_moe_n_mb = mb_n;
}

static void hmx_moe_pack_superbatches(void) {
    HTP_ASSERT(g_inf.pf_moe_n_hot > 0u && g_inf.pf_moe_n_hot <= HTP_INFER_MAX_EXPERTS);
    uint32_t raw_n = 0u;
    for (uint32_t ai = 0u; ai < g_inf.pf_moe_n_hot; ++ai) {
        const uint32_t e = g_inf.pf_moe_active[ai];
        const uint32_t cnt = g_inf.pf_moe_exp_cnt[e], off = g_inf.pf_moe_exp_off[e];
        for (uint32_t sub = 0u; sub < cnt;) {
            const uint32_t rem = cnt - sub;
            const uint32_t mc = (rem <= 128u) ? rem : ((rem <= 192u) ? 96u : 128u);
            HTP_ASSERT(raw_n < 384u);
            g_hmx_moe_raw[raw_n].exp_id = e;
            g_hmx_moe_raw[raw_n].off = off + sub;
            g_hmx_moe_raw[raw_n].mc = mc;
            g_hmx_moe_raw[raw_n].mg_off = 0u;
            g_hmx_moe_raw[raw_n].n_mg = (mc + 31u) / 32u;
            g_hmx_moe_raw[raw_n].tok_off = 0u;
            g_hmx_moe_raw[raw_n].dn_mg_local = 0u;
            g_hmx_moe_raw[raw_n].pad_m = 0u;
            g_hmx_moe_used[raw_n] = 0u;
            raw_n += 1u;
            sub += mc;
        }
    }
    uint32_t out_c = 0u, out_sb = 0u;
    for (uint32_t i = 0u; i < raw_n; ++i) {
        if (g_hmx_moe_used[i] != 0u) { continue; }
        g_hmx_moe_used[i] = 1u;
        const uint32_t sb_beg = out_c;
        uint32_t cur_mg = g_hmx_moe_raw[i].n_mg, cur_tok = g_hmx_moe_raw[i].mc;
        g_hmx_moe_chunks[out_c++] = g_hmx_moe_raw[i];
        for (uint32_t j = i + 1u; j < raw_n && cur_mg < HTP_PF_HMX_MAX_MG &&
            cur_tok < HTP_PF_HMX_MAX_M && (out_c - sb_beg) < 8u; ++j) {
            if (g_hmx_moe_used[j] != 0u) { continue; }
            const uint32_t j_mg = g_hmx_moe_raw[j].n_mg, j_mc = g_hmx_moe_raw[j].mc;
            if (cur_mg + j_mg <= HTP_PF_HMX_MAX_MG && cur_tok + j_mc <= HTP_PF_HMX_MAX_M) {
                g_hmx_moe_used[j] = 1u;
                g_hmx_moe_chunks[out_c] = g_hmx_moe_raw[j];
                g_hmx_moe_chunks[out_c].mg_off = cur_mg;
                g_hmx_moe_chunks[out_c].tok_off = cur_tok;
                cur_mg += j_mg;
                cur_tok += j_mc;
                out_c += 1u;
            }
        }
        g_hmx_moe_sbs[out_sb].sb_beg = (uint16_t) sb_beg;
        g_hmx_moe_sbs[out_sb].sb_end = (uint16_t) out_c;
        g_hmx_moe_sbs[out_sb].sb_mg = (uint16_t) cur_mg;
        out_sb += 1u;
    }
    g_hmx_moe_n_ch = out_c;
    g_hmx_moe_n_sb = out_sb;
    hmx_moe_pack_megabatches();
}

static uint32_t hmx_moe_build_pairs(
    uint32_t sb_beg,
    uint32_t sb_end,
    hmx_moe_pair_t pairs[128]
) {
    HTP_ASSERT(pairs != NULL && sb_beg < sb_end && sb_end <= 384u);
    uint32_t np = 0u;
    for (uint32_t ci = sb_beg; ci < sb_end; ++ci) {
        const hmx_moe_chunk_t *c = &g_hmx_moe_chunks[ci];
        for (uint32_t l_mg = 0u; l_mg < c->n_mg; ++l_mg) {
            const uint32_t rem = c->mc - l_mg * 32u;
            const uint32_t hp = (rem >= 32u) ? 16u : ((rem + 1u) >> 1u);
            for (uint32_t p = 0u; p < hp; ++p) {
                HTP_ASSERT(np < 128u);
                pairs[np].ci_rel = (uint8_t) (ci - sb_beg);
                pairs[np].l_mg = (uint8_t) l_mg;
                pairs[np].p = (uint8_t) p;
                pairs[np].pad = 0u;
                np += 1u;
            }
        }
    }
    HTP_ASSERT(np >= 1u && np <= 128u);
    return np;
}

static void hmx_moe_kick_xnorm_pair(
    uint32_t wid,
    htp_worker_stage_t *st,
    uint32_t db,
    const float *x_norm,
    const uint32_t *etm,
    uint32_t h,
    const hmx_moe_chunk_t *c,
    const hmx_moe_pair_t *pr,
    uint32_t bp
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && st != NULL && x_norm != NULL && etm != NULL);
    HTP_ASSERT(c != NULL && pr != NULL && db < 2u);
    const uint32_t lr0 = (uint32_t) pr->l_mg * 32u + (uint32_t) pr->p * 2u, lr1 = lr0 + 1u;
    const float *s0 = x_norm + (uint64_t) etm[c->off + lr0] * h;
    if (lr1 < c->mc) {
        const float *s1 = x_norm + (uint64_t) etm[c->off + lr1] * h;
        hmx_pf_udma_fill1d(&g_hmx_desc[wid][0], &g_hmx_desc[wid][1],
            &st->buf[0][db * 128u + 0u], s0, h * 4u, bp, 0u);
        hmx_pf_udma_fill1d(&g_hmx_desc[wid][1], NULL,
            &st->buf[0][db * 128u + 64u], s1, h * 4u, bp, 0u);
        hmx_pf_udma_kick_n(wid, 2u);
    } else {
        hmx_pf_udma_1d_start(wid, &st->buf[0][db * 128u + 0u], s0, h * 4u, bp);
    }
}

static void hmx_moe_stage_suh(
    htp_pf_hmx_shared_t *sh,
    const htp_layer_desc_t *ld,
    uint32_t wid,
    uint32_t sb_beg,
    uint32_t sb_n,
    uint64_t su_u,
    uint64_t su_d,
    uint32_t is_up
) {
    HTP_ASSERT(sh != NULL && ld != NULL && wid < HTP_MAX_WORKERS);
    HTP_ASSERT(sb_n >= 1u && sb_n <= 8u && g_inf.cur_exp_base != NULL);
    if (wid >= sb_n) { return; }
    const hmx_moe_chunk_t *cc = &g_hmx_moe_chunks[sb_beg + wid];
    const uint8_t *eb = g_inf.cur_exp_base + ld->expert_base_off +
        (uint64_t) cc->exp_id * ld->expert_stride_bytes;
    const uint8_t *si = eb + ((is_up != 0u) ? ld->expert_up_rel : ld->expert_gate_rel) + su_u;
    htp_hmx_unpack_scale_f32_hvx(si, ld->expert_scale_dtype, 2048u, HTP_EXL3_INV_SQRT128,
        sh->u.gemm.aux.moe_gu.suh[wid]);
    if (is_up == 0u) {
        const uint8_t *sd = eb + ld->expert_down_rel + su_d;
        htp_hmx_unpack_scale_f32_hvx(sd, ld->expert_scale_dtype, 512u, HTP_EXL3_INV_SQRT128,
            sh->u.gemm.aux.moe_gu.suh_d[wid]);
    }
}

__attribute__((noinline))
static void hmx_moe_pack_a_sb(
    htp_pf_hmx_shared_t *sh,
    const htp_inf_worker_t *w,
    uint32_t sb_beg,
    uint32_t sb_end,
    uint64_t su_u,
    uint64_t su_d,
    uint32_t is_up,
    uint32_t u,
    uint32_t bp
) {
    HTP_ASSERT(sh != NULL && w != NULL && sb_beg < sb_end && is_up <= 1u);
    HTP_ASSERT(g_inf.cur_layer != NULL && g_inf.cur_exp_base != NULL);
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, h = g_inf.cfg.hidden_size;
    hmx_pf_init_sc_and_sync(sh, wid);
    hmx_moe_stage_suh(sh, ld, wid, sb_beg, sb_end - sb_beg, su_u, su_d, is_up);
    htp_inf_worker_barrier(nw);
    hmx_moe_pair_t pairs[128];
    const uint32_t np = hmx_moe_build_pairs(sb_beg, sb_end, pairs);
    uint32_t pb = 0u, pe = 0u;
    htp_partition_sn_range(np, nw, wid, &pb, &pe);
    const float *x_norm = (const float *) (g_inf.pf_ws + g_inf.pf_lay.x_norm_off);
    const uint32_t *etm = (const uint32_t *) (g_inf.pf_ws + g_inf.pf_lay.exp_tok_m_off);
    htp_worker_stage_t *st = &g_inf.stage[wid];
    float *rot0 = (float *) &st->buf[1][0], *rot1 = (float *) &st->buf[1][64];
    if (u != 0u && pb < pe) {
        hmx_moe_kick_xnorm_pair(wid, st, 0u, x_norm, etm, h,
            &g_hmx_moe_chunks[sb_beg + pairs[pb].ci_rel], &pairs[pb], bp);
        hmx_pf_udma_wait();
    }
    uint32_t db = 0u;
    for (uint32_t idx = pb; idx < pe; ++idx) {
        const hmx_moe_pair_t pr = pairs[idx];
        const hmx_moe_chunk_t *c = &g_hmx_moe_chunks[sb_beg + pr.ci_rel];
        const uint32_t lr0 = (uint32_t) pr.l_mg * 32u + (uint32_t) pr.p * 2u, lr1 = lr0 + 1u;
        if (u != 0u && idx + 1u < pe) {
            const hmx_moe_pair_t npr = pairs[idx + 1u];
            hmx_moe_kick_xnorm_pair(wid, st, db ^ 1u, x_norm, etm, h,
                &g_hmx_moe_chunks[sb_beg + npr.ci_rel], &npr, bp);
        }
        const float *x0 = (u != 0u) ? (const float *) &st->buf[0][db * 128u + 0u]
            : (x_norm + (uint64_t) etm[c->off + lr0] * h);
        const float *x1 = (lr1 < c->mc) ? ((u != 0u)
            ? (const float *) &st->buf[0][db * 128u + 64u]
            : (x_norm + (uint64_t) etm[c->off + lr1] * h)) : NULL;
        const float *suh = sh->u.gemm.aux.moe_gu.suh[pr.ci_rel];
        const float am0 = htp_hmx_rot_fwht128_f32s_amax_hvx(x0, suh, rot0, h / 128u);
        const float am1 = (x1 != NULL)
            ? htp_hmx_rot_fwht128_f32s_amax_hvx(x1, suh, rot1, h / 128u) : 1.0f;
        hmx_pf_pack_pair_f32_amax(sh->u.gemm.a_crouton, g_hmx_eff_sc, rot0, rot1, am0, am1,
            h / 32u, c->mg_off + pr.l_mg, pr.l_mg, pr.p, c->mc, 0.125f);
        if (u != 0u && idx + 1u < pe) { hmx_pf_udma_wait(); db ^= 1u; }
    }
    htp_inf_worker_barrier(nw);
}

__attribute__((noinline))
static void hmx_moe_silu_mul_rows_x2(
    float *wgate_blk,
    const float *u_tmp_128,
    uint32_t inter,
    uint32_t mc
) {
    HTP_ASSERT(wgate_blk != NULL && u_tmp_128 != NULL && inter == 512u && mc >= 1u);
    HTP_ASSERT((((uintptr_t) wgate_blk) & 127u) == 0u && (((uintptr_t) u_tmp_128) & 127u) == 0u);
    for (uint32_t m = 0u; m < mc; ++m) {
        HVX_Vector *gu = (HVX_Vector *) (wgate_blk + (uint64_t) m * inter);
        const HVX_Vector *uv = (const HVX_Vector *) (u_tmp_128 + (uint64_t) m * 128u);
        for (uint32_t v = 0u; v < 4u; v += 2u) {
            const HVX_Vector x0 = gu[v + 0u], x1 = gu[v + 1u];
            const HVX_VectorPair sg = hmx_pf_sigmoid_v_x2(x0, x1);
            const HVX_Vector u0 = uv[v + 0u], u1 = uv[v + 1u];
            gu[v + 0u] = hmx_pf_mpy_sf(hmx_pf_mpy_sf(x0, Q6_V_lo_W(sg)), u0);
            gu[v + 1u] = hmx_pf_mpy_sf(hmx_pf_mpy_sf(x1, Q6_V_hi_W(sg)), u1);
        }
    }
}

__attribute__((noinline))
static void hmx_moe_finish_up_silu_blk(
    htp_worker_stage_t *st,
    const htp_pf_hmx_wbuf_t *wb,
    uint32_t p,
    uint32_t blk,
    uint32_t mc,
    uint32_t sc_dtype,
    const uint8_t *svh_raw,
    float *wgate_out,
    uint32_t inter,
    uint32_t buf_slot
) {
    HTP_ASSERT(st != NULL && wb != NULL && svh_raw != NULL && wgate_out != NULL);
    HTP_ASSERT(p < HTP_PF_HMX_PRODUCERS && inter == 512u && blk < 4u && buf_slot < 2u);
    const uint64_t sb = (sc_dtype == HTP_SCALE_F16 || sc_dtype == HTP_SCALE_BF16) ? 2ULL : 4ULL;
    htp_hmx_unpack_scale_f32_hvx(svh_raw + (uint64_t) blk * 128ULL * sb, sc_dtype, 128u,
        HTP_EXL3_INV_SQRT128, (float *) st->aux);
    float *u_tmp = (float *) &st->buf[buf_slot][264];
    for (uint32_t m0 = 0u; m0 < mc; m0 += 16u) {
        const uint32_t cm = (mc - m0 < 16u) ? (mc - m0) : 16u;
        htp_hmx_finish_ypre_up_tmp_hvx(
            &wb->q4m.y_pre[p][0][m0][0], &wb->q4m.y_pre[p][1][m0][0],
            &wb->q4m.y_pre[p][2][m0][0], &wb->q4m.y_pre[p][3][m0][0],
            cm, (const float *) st->aux, u_tmp);
        hmx_moe_silu_mul_rows_x2(wgate_out + (uint64_t) m0 * inter + blk * 128u, u_tmp,
            inter, cm);
    }
}

static void hmx_moe_prefetch_gu_item(
    uint32_t wid,
    htp_worker_stage_t *st,
    const htp_layer_desc_t *ld,
    uint32_t sb_beg,
    uint32_t item,
    uint32_t is_up,
    uint32_t sk_cnt,
    uint32_t n_kb,
    uint32_t db,
    uint32_t bp
) {
    HTP_ASSERT(wid >= 1u && st != NULL && ld != NULL && db < 2u);
    HTP_ASSERT(g_inf.cur_exp_base != NULL && sk_cnt >= 1u);
    const hmx_moe_chunk_t *c = &g_hmx_moe_chunks[sb_beg + (item >> 2u)];
    const uint64_t eo = ld->expert_base_off + (uint64_t) c->exp_id * ld->expert_stride_bytes;
    const uint8_t *wt = g_inf.cur_exp_base + eo +
        ((is_up != 0u) ? ld->expert_up_rel : ld->expert_gate_rel);
    hmx_pf_q4s_prefetch(wid, st, wt, sk_cnt, item & 3u, n_kb, 0u, db, bp);
}

__attribute__((noinline))
static void hmx_moe_run_gu_sb(
    const htp_inf_worker_t *w,
    uint32_t sb_beg,
    uint32_t sb_end,
    uint64_t sv_u,
    uint32_t is_up,
    uint32_t u,
    uint32_t bp
) {
    HTP_ASSERT(w != NULL && sb_beg < sb_end && g_inf.cur_nw >= 2u && is_up <= 1u);
    HTP_ASSERT(g_inf.cur_layer != NULL && g_inf.cur_exp_base != NULL);
    htp_pf_hmx_shared_t *sh = (htp_pf_hmx_shared_t *) g_inf.pf_shared_vtcm;
    htp_pf_hmx_wbuf_t *wb = (htp_pf_hmx_wbuf_t *) g_inf.pf_vtcm;
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw;
    const uint32_t h = g_inf.cfg.hidden_size, inter = g_inf.cfg.moe_inter;
    if (wid == 0u) {
        hmx_pf_consumer_loop(sh, &wb->q4m.q4[0][0][0][0][0],
            2ULL * 32ULL * 1024ULL, 32ULL * 1024ULL, nw - 1u, h / 32u);
        htp_inf_worker_barrier(nw);
        return;
    }
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const uint32_t n_items = (sb_end - sb_beg) * 4u, p = wid - 1u;
    const uint32_t sk_cnt = h / 128u, n_kb = (sk_cnt + 7u) / 8u;
    float *wgate = &sh->u.gemm.aux.moe_gu.wgate[0][0];
    htp_worker_stage_t *st = &g_inf.stage[wid];
    uint32_t db = 0u, item = __atomic_fetch_add(&g_inf.pf_hmx_next_item, 1u, __ATOMIC_ACQ_REL);
    if (u != 0u && item < n_items) {
        hmx_moe_prefetch_gu_item(wid, st, ld, sb_beg, item, is_up, sk_cnt, n_kb, 0u, bp);
        hmx_pf_udma_wait();
    }
    while (item < n_items) {
        const hmx_moe_chunk_t *c = &g_hmx_moe_chunks[sb_beg + (item >> 2u)];
        const uint32_t blk = item & 3u, m_g = c->mg_off;
        const uint64_t eo = ld->expert_base_off + (uint64_t) c->exp_id * ld->expert_stride_bytes;
        const uint8_t *wt = g_inf.cur_exp_base + eo +
            ((is_up != 0u) ? ld->expert_up_rel : ld->expert_gate_rel);
        uint32_t fs = 0u, fh = 0u, fkb = 0u;
        const uint32_t def = hmx_pf_prod_q4s_blk(wid, sh, wb, wt, h, blk, c->mc,
            m_g * (h / 32u), c->n_mg, m_g * 32u, u, bp, &db, 1u, 1u, &fs, &fh, &fkb);
        const uint32_t nitem = __atomic_fetch_add(&g_inf.pf_hmx_next_item, 1u, __ATOMIC_ACQ_REL);
        if (u != 0u && nitem < n_items) {
            hmx_moe_prefetch_gu_item(wid, st, ld, sb_beg, nitem, is_up, sk_cnt, n_kb, db ^ 1u, bp);
        }
        if (def != 0u) {
            hmx_pf_drain_q4s_slot(sh, wb, p, fs, fh, fkb, c->mc, c->n_mg, m_g * 32u);
        }
        if (is_up == 0u) {
            hmx_pf_finish_q4s_blk(st, wb, p, blk, c->mc, ld->expert_scale_dtype,
                wt + sv_u, wgate + (uint64_t) c->tok_off * inter, inter, NULL, NULL, NULL, db);
        } else {
            hmx_moe_finish_up_silu_blk(st, wb, p, blk, c->mc, ld->expert_scale_dtype,
                wt + sv_u, wgate + (uint64_t) c->tok_off * inter, inter, db);
        }
        if (u != 0u && nitem < n_items) { hmx_pf_udma_wait(); db ^= 1u; }
        item = nitem;
    }
    __atomic_store_n(&g_hmx_sync.prod_done[p], 1u, __ATOMIC_RELEASE);
    htp_inf_worker_barrier(nw);
}

__attribute__((noinline))
static void hmx_moe_pack_down_ddr_sb(
    const htp_pf_hmx_shared_t *sh,
    const htp_inf_worker_t *w,
    uint32_t sb_beg,
    uint32_t sb_end,
    uint32_t sb_mg,
    uint16_t (*dn_a_ddr)[1024],
    uint32_t dn_mg_global,
    uint32_t u,
    uint32_t bp
) {
    HTP_ASSERT(sh != NULL && w != NULL && sb_beg < sb_end && dn_a_ddr != NULL);
    HTP_ASSERT(dn_mg_global + sb_mg <= 384u && (uint64_t) (dn_mg_global + sb_mg) * 32768ULL <=
        (uint64_t) 8u * g_inf.pf_lay.max_b * g_inf.cfg.hidden_size * 4ULL);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, inter = g_inf.cfg.moe_inter;
    const float *wgate = &sh->u.gemm.aux.moe_gu.wgate[0][0];
    htp_worker_stage_t *st = &g_inf.stage[wid];
    float *rot0 = (float *) &st->buf[0][0], *rot1 = (float *) &st->buf[0][16];
    uint16_t (*a_vtcm[2])[1024] = {
        (uint16_t (*)[1024]) &st->buf[1][0], (uint16_t (*)[1024]) &st->buf[1][256]
    };
    uint32_t db = 0u, has_prev = 0u;
    for (uint32_t mgi = wid; mgi < sb_mg; mgi += nw) {
        uint32_t ci = sb_beg;
        while (ci + 1u < sb_end && mgi >= g_hmx_moe_chunks[ci].mg_off + g_hmx_moe_chunks[ci].n_mg) {
            ci += 1u;
        }
        const hmx_moe_chunk_t *c = &g_hmx_moe_chunks[ci];
        const uint32_t ci_rel = ci - sb_beg, l_mg = mgi - c->mg_off, kt_tot = inter / 32u;
        const float *suh = sh->u.gemm.aux.moe_gu.suh_d[ci_rel];
        float *sc_dst = g_hmx_moe_dn_sc + (dn_mg_global + mgi) * 32u;
        for (uint32_t p = 0u; p < 16u; ++p) {
            const uint32_t lr0 = l_mg * 32u + 2u * p, lr1 = lr0 + 1u;
            const float am0 = (lr0 < c->mc) ? htp_hmx_rot_fwht128_f32s_amax_hvx(
                wgate + (uint64_t) (c->tok_off + lr0) * inter, suh, rot0, inter / 128u) : 1.0f;
            const float am1 = (lr1 < c->mc) ? htp_hmx_rot_fwht128_f32s_amax_hvx(
                wgate + (uint64_t) (c->tok_off + lr1) * inter, suh, rot1, inter / 128u) : 1.0f;
            hmx_pf_pack_pair_f32_amax(a_vtcm[db], sc_dst, rot0, rot1, am0, am1, kt_tot,
                0u, l_mg, p, c->mc, 0.125f);
        }
        if (u != 0u) {
            if (has_prev != 0u) { hmx_pf_udma_wait(); }
            hmx_pf_udma_fill1d(&g_hmx_desc[wid][0], NULL,
                &dn_a_ddr[(dn_mg_global + mgi) * 16u][0], a_vtcm[db], 32768u, 0u, bp);
            hmx_pf_udma_kick_n(wid, 1u);
            has_prev = 1u; db ^= 1u;
        } else {
            memcpy(&dn_a_ddr[(dn_mg_global + mgi) * 16u][0], a_vtcm[db], 32768u);
        }
    }
    if (has_prev != 0u) { hmx_pf_udma_wait(); }
    htp_inf_worker_barrier(nw);
}

static void hmx_moe_down_fetch_blk(
    uint32_t wid,
    htp_worker_stage_t *st,
    uint32_t db,
    uint32_t blk,
    uint32_t ci,
    uint32_t u,
    uint32_t bp
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && st != NULL && db < 2u && ci < 384u);
    HTP_ASSERT(g_inf.cur_layer != NULL && g_inf.cur_exp_base != NULL);
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const hmx_moe_chunk_t *c = &g_hmx_moe_chunks[ci];
    const uint64_t eo = ld->expert_base_off + (uint64_t) c->exp_id * ld->expert_stride_bytes;
    const uint8_t *src = g_inf.cur_exp_base + eo + ld->expert_down_rel +
        ((uint64_t) blk * 8ULL) * 4224ULL;
    if (u != 0u) {
        hmx_pf_udma_1d_start(wid, &st->buf[db][0], src, 33792u, bp);
    } else {
        const HVX_UVector *su = (const HVX_UVector *) src;
        for (uint32_t v = 0u; v < 264u; ++v) { st->buf[db][v].v = su[v]; }
    }
}

static void hmx_moe_drain_dn_slot(
    htp_pf_hmx_shared_t *sh,
    uint32_t p,
    uint32_t s,
    uint32_t half,
    const float *dn_sc,
    uint32_t mc,
    uint32_t n_mg
) {
    HTP_ASSERT(sh != NULL && dn_sc != NULL && p < HTP_PF_HMX_PRODUCERS && s < 2u);
    HTP_ASSERT(half < 2u && n_mg >= 1u && n_mg <= 4u);
    hmx_pf_wait_slot_o(p, s);
    for (uint32_t nti = 0u; nti < 2u; ++nti) {
        for (uint32_t mg = 0u; mg < n_mg; ++mg) {
            const uint32_t mo = mg * 32u, cm = (mc - mo < 32u) ? (mc - mo) : 32u;
            htp_hmx_uncrouton_o_acc_hvx(&sh->u.gemm.o_buf[p][s][nti][mg][0], dn_sc + mo, cm,
                1u, &sh->u.gemm.aux.moe_dn.y_pre[p][half * 2u + nti][mo][0]);
        }
    }
    hmx_pf_release_slot(p, s);
}

__attribute__((noinline))
static void hmx_moe_finish_dn_vtcm(
    htp_worker_stage_t *st,
    const htp_pf_hmx_shared_t *sh,
    htp_pf_hmx_wbuf_t *wb,
    uint32_t p,
    uint32_t blk,
    uint32_t mc,
    uint32_t sc_dtype,
    const uint8_t *svh_raw,
    const uint32_t *etm,
    const float *etw,
    uint32_t buf_slot,
    uint64_t touched[8]
) {
    HTP_ASSERT(st != NULL && sh != NULL && wb != NULL && svh_raw != NULL);
    HTP_ASSERT(p < HTP_PF_HMX_PRODUCERS && etm != NULL && etw != NULL && buf_slot < 2u);
    const uint64_t sb = (sc_dtype == HTP_SCALE_F16 || sc_dtype == HTP_SCALE_BF16) ? 2ULL : 4ULL;
    htp_hmx_unpack_scale_f32_hvx(svh_raw + (uint64_t) blk * 128ULL * sb, sc_dtype, 128u,
        HTP_EXL3_INV_SQRT128, (float *) st->aux);
    htp_hmx_finish_ypre_moe_dn_hvx(
        &sh->u.gemm.aux.moe_dn.y_pre[p][0][0][0], &sh->u.gemm.aux.moe_dn.y_pre[p][1][0][0],
        &sh->u.gemm.aux.moe_dn.y_pre[p][2][0][0], &sh->u.gemm.aux.moe_dn.y_pre[p][3][0][0],
        mc, (const float *) st->aux, etm, etw, wb->moe_dn.blk_acc[p], touched);
}

__attribute__((noinline))
static void hmx_moe_flush_dn_vtcm(
    const htp_pf_hmx_wbuf_t *wb,
    uint32_t p,
    uint32_t blk,
    uint32_t h,
    float *mlp_tmp,
    const uint64_t touched[8],
    uint32_t grp_id,
    uint32_t grp_sz
) {
    HTP_ASSERT(wb != NULL && mlp_tmp != NULL && touched != NULL);
    HTP_ASSERT(p < HTP_PF_HMX_PRODUCERS && blk < 16u && sizeof(HVX_Vector) == 128u);
    HTP_ASSERT((((uintptr_t) mlp_tmp) & 127u) == 0u && (h & 31u) == 0u && grp_id < grp_sz);
    if (grp_sz > 1u) {
        while (__atomic_load_n(&g_hmx_blk_lock[blk].lock, __ATOMIC_ACQUIRE) != grp_id) {}
    }
    for (uint32_t wi = 0u; wi < 8u; ++wi) {
        uint64_t m = touched[wi];
        while (m != 0ULL) {
            const uint32_t b0 = (uint32_t) __builtin_ctzll(m);
            m &= (m - 1ULL);
            const uint32_t tok = (wi << 6u) + b0;
            if (m != 0ULL) {
                const uint32_t ntok = (wi << 6u) + (uint32_t) __builtin_ctzll(m);
                char *np = (char *) (mlp_tmp + (uint64_t) ntok * h + blk * 128u);
                Q6_dcfetch_A(np);
                Q6_dcfetch_A(np + 256u);
            }
            HVX_Vector *dv = (HVX_Vector *) (mlp_tmp + (uint64_t) tok * h + blk * 128u);
            const HVX_Vector *av = (const HVX_Vector *) wb->moe_dn.blk_acc[p][tok];
            for (uint32_t v = 0u; v < 4u; ++v) { dv[v] = hmx_pf_add_sf(dv[v], av[v]); }
        }
    }
    if (grp_sz > 1u) {
        __atomic_store_n(&g_hmx_blk_lock[blk].lock, grp_id + 1u, __ATOMIC_RELEASE);
    }
}

__attribute__((noinline))
static void hmx_moe_down_prod_accum(
    htp_pf_hmx_shared_t *sh,
    htp_pf_hmx_wbuf_t *wb,
    uint32_t wid,
    uint32_t blk,
    uint32_t ci_beg,
    uint32_t ci_end,
    uint32_t mb_mg_beg,
    uint64_t sv_d,
    uint32_t u,
    uint32_t bp,
    uint64_t touched[8]
) {
    HTP_ASSERT(sh != NULL && wb != NULL && wid >= 1u && ci_beg < ci_end && blk < 16u);
    HTP_ASSERT(g_inf.cur_layer != NULL && g_inf.cur_exp_base != NULL && touched != NULL);
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const uint32_t p = wid - 1u;
    const uint32_t *etm = (const uint32_t *) (g_inf.pf_ws + g_inf.pf_lay.exp_tok_m_off);
    const float *etw = (const float *) (g_inf.pf_ws + g_inf.pf_lay.exp_tok_w_off);
    htp_worker_stage_t *st = &g_inf.stage[wid];
    hmx_moe_down_fetch_blk(wid, st, 0u, blk, ci_beg, u, bp);
    if (u != 0u) { hmx_pf_udma_wait(); }
    uint32_t db = 0u, has_prev = 0u, prev_ci = 0u;
    for (uint32_t ci = ci_beg; ci < ci_end; ++ci) {
        const hmx_moe_chunk_t *c = &g_hmx_moe_chunks[ci];
        if (ci + 1u < ci_end) { hmx_moe_down_fetch_blk(wid, st, db ^ 1u, blk, ci + 1u, u, bp); }
        for (uint32_t k = 0u; k < 4u; ++k) {
            htp_hmx_dequant_q4s_st_hvx(&st->buf[db][k * 33u],
                &wb->moe_dn.q4[p][0][0][k * 4u][0], &wb->moe_dn.q4[p][0][1][k * 4u][0]);
        }
        hmx_pf_publish_slot(p, 0u, 16u, 0u, 2u, (uint32_t) c->dn_mg_local * 16u, c->n_mg);
        if (has_prev != 0u) {
            const hmx_moe_chunk_t *pc = &g_hmx_moe_chunks[prev_ci];
            const float *psc = g_hmx_moe_dn_sc + (uint32_t) (mb_mg_beg + pc->dn_mg_local) * 32u;
            hmx_moe_drain_dn_slot(sh, p, 1u, 1u, psc, pc->mc, pc->n_mg);
            const uint8_t *pwd = g_inf.cur_exp_base + ld->expert_base_off +
                (uint64_t) pc->exp_id * ld->expert_stride_bytes + ld->expert_down_rel;
            hmx_moe_finish_dn_vtcm(st, sh, wb, p, blk, pc->mc, ld->expert_scale_dtype,
                pwd + sv_d, etm + pc->off, etw + pc->off, 0u, touched);
        }
        for (uint32_t k = 0u; k < 4u; ++k) {
            htp_hmx_dequant_q4s_st_hvx(&st->buf[db][132u + k * 33u],
                &wb->moe_dn.q4[p][1][0][k * 4u][0], &wb->moe_dn.q4[p][1][1][k * 4u][0]);
        }
        hmx_pf_publish_slot(p, 1u, 16u, 0u, 2u, (uint32_t) c->dn_mg_local * 16u, c->n_mg);
        const float *dn_sc = g_hmx_moe_dn_sc + (uint32_t) (mb_mg_beg + c->dn_mg_local) * 32u;
        hmx_moe_drain_dn_slot(sh, p, 0u, 0u, dn_sc, c->mc, c->n_mg);
        if (ci + 1u < ci_end) {
            if (u != 0u) { hmx_pf_udma_wait(); }
            db ^= 1u;
        }
        has_prev = 1u;
        prev_ci = ci;
    }
    if (has_prev != 0u) {
        const hmx_moe_chunk_t *pc = &g_hmx_moe_chunks[prev_ci];
        const float *psc = g_hmx_moe_dn_sc + (uint32_t) (mb_mg_beg + pc->dn_mg_local) * 32u;
        hmx_moe_drain_dn_slot(sh, p, 1u, 1u, psc, pc->mc, pc->n_mg);
        const uint8_t *pwd = g_inf.cur_exp_base + ld->expert_base_off +
            (uint64_t) pc->exp_id * ld->expert_stride_bytes + ld->expert_down_rel;
        hmx_moe_finish_dn_vtcm(st, sh, wb, p, blk, pc->mc, ld->expert_scale_dtype,
            pwd + sv_d, etm + pc->off, etw + pc->off, 0u, touched);
    }
}

__attribute__((noinline))
static void hmx_pf_copy_vecs(float *dst, const float *src, uint32_t vb, uint32_t ve) {
    HTP_ASSERT(dst != NULL && src != NULL && vb <= ve);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    const HVX_UVector *su = (const HVX_UVector *) src;
    HVX_UVector *du = (HVX_UVector *) dst;
    for (uint32_t v = vb; v < ve; ++v) { du[v] = su[v]; }
}

static void hmx_moe_load_mb_a(
    htp_pf_hmx_shared_t *sh,
    uint32_t wid,
    uint32_t nw,
    const uint16_t (*dn_a_ddr)[1024],
    uint32_t mg_beg,
    uint32_t mg_cnt,
    uint32_t u,
    uint32_t bp
) {
    HTP_ASSERT(sh != NULL && dn_a_ddr != NULL && mg_cnt >= 1u && mg_cnt <= 32u);
    HTP_ASSERT(wid < nw && bp <= 1u);
    uint32_t mgb = 0u, mge = 0u;
    htp_partition_sn_range(mg_cnt, nw, wid, &mgb, &mge);
    if (mgb < mge) {
        if (u != 0u) {
            hmx_pf_udma_1d_start(wid, &sh->u.gemm.a_crouton[mgb * 16u][0],
                &dn_a_ddr[(mg_beg + mgb) * 16u][0], (mge - mgb) * 32768u, bp);
            hmx_pf_udma_wait();
        } else {
            hmx_pf_copy_vecs((float *) &sh->u.gemm.a_crouton[mgb * 16u][0],
                (const float *) &dn_a_ddr[(mg_beg + mgb) * 16u][0],
                0u, (mge - mgb) * 256u);
        }
    }
    htp_inf_worker_barrier(nw);
}

__attribute__((noinline))
static void hmx_moe_run_down_all(
    const htp_inf_worker_t *w,
    const uint16_t (*dn_a_ddr)[1024],
    uint64_t sv_d,
    uint32_t u,
    uint32_t bp
) {
    HTP_ASSERT(w != NULL && dn_a_ddr != NULL && g_inf.cur_nw >= 2u);
    HTP_ASSERT(g_hmx_moe_n_mb >= 1u && g_hmx_moe_n_mb <= 32u);
    htp_pf_hmx_shared_t *sh = (htp_pf_hmx_shared_t *) g_inf.pf_shared_vtcm;
    htp_pf_hmx_wbuf_t *wb = (htp_pf_hmx_wbuf_t *) g_inf.pf_vtcm;
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, p = (wid > 0u) ? (wid - 1u) : 0u;
    const uint32_t h = g_inf.cfg.hidden_size, n_blk = h / 128u, n_prod = nw - 1u;
    float *sh_out = (float *) (g_inf.pf_ws + g_inf.pf_lay.shared_out_off);
    for (uint32_t blk_base = 0u; blk_base < n_blk; blk_base += n_prod) {
        const uint32_t rem_b = n_blk - blk_base;
        const uint32_t blk = (rem_b >= n_prod) ? (blk_base + p) : (blk_base + (p % rem_b));
        const uint32_t grp_sz = (rem_b >= n_prod) ? 1u : ((n_prod - 1u - (p % rem_b)) / rem_b + 1u);
        const uint32_t grp_id = (rem_b >= n_prod) ? 0u : (p / rem_b);
        uint64_t touched[8] = {0ULL};
        if (wid == 0u && rem_b < n_prod) {
            for (uint32_t b = blk_base; b < n_blk; ++b) { g_hmx_blk_lock[b].lock = 0u; }
        }
        for (uint32_t mbi = 0u; mbi < g_hmx_moe_n_mb; ++mbi) {
            const hmx_moe_mb_t *mb = &g_hmx_moe_mbs[mbi];
            hmx_pf_init_sc_and_sync(sh, wid);
            hmx_moe_load_mb_a(sh, wid, nw, dn_a_ddr, mb->mg_beg, mb->mg_cnt, u, bp);
            if (wid == 0u) {
                hmx_pf_consumer_loop(sh, &wb->moe_dn.q4[0][0][0][0][0],
                    2ULL * 16ULL * 1024ULL, 16ULL * 1024ULL, n_prod, 16u);
            } else {
                uint32_t r0 = 0u, r1 = 0u;
                htp_partition_sn_range(mb->ch_end - mb->ch_beg, grp_sz, grp_id, &r0, &r1);
                if (r0 < r1) {
                    hmx_moe_down_prod_accum(sh, wb, wid, blk, mb->ch_beg + r0, mb->ch_beg + r1,
                        mb->mg_beg, sv_d, u, bp, touched);
                }
                __atomic_store_n(&g_hmx_sync.prod_done[p], 1u, __ATOMIC_RELEASE);
            }
            htp_inf_worker_barrier(nw);
        }
        if (wid >= 1u) { hmx_moe_flush_dn_vtcm(wb, p, blk, h, sh_out, touched, grp_id, grp_sz); }
        htp_inf_worker_barrier(nw);
    }
}

__attribute__((noinline))
static void hmx_pf_job_moe(const htp_inf_worker_t *w, uint32_t u, uint32_t bp) {
    HTP_ASSERT(w != NULL && g_inf.cur_layer != NULL && g_inf.pf_moe_n_hot > 0u);
    HTP_ASSERT(g_inf.pf_b >= 1u && g_inf.cfg.hidden_size == 2048u);
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw;
    const uint32_t h = g_inf.cfg.hidden_size, inter = g_inf.cfg.moe_inter;
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    uint16_t (*dn_a_ddr)[1024] = (uint16_t (*)[1024]) (g_inf.pf_ws + g_inf.pf_lay.moe_part_off);
    HTP_ASSERT((uint64_t) 8u * g_inf.pf_lay.max_b * h * 4ULL >= 1024ULL * 1024ULL);
    if (wid == 0u) { hmx_moe_pack_superbatches(); }
    htp_inf_worker_barrier(nw);
    uint64_t wb = 0ULL, su_u = 0ULL, sv_u = 0ULL, su_d = 0ULL, sv_d = 0ULL, tot = 0ULL;
    htp_exl3_tensor_suboffsets(inter, h, ld->expert_bits2, ld->expert_scale_dtype,
        &wb, &su_u, &sv_u, &tot);
    htp_exl3_tensor_suboffsets(h, inter, ld->expert_bits2, ld->expert_scale_dtype,
        &wb, &su_d, &sv_d, &tot);
    htp_pf_hmx_shared_t *sh = (htp_pf_hmx_shared_t *) g_inf.pf_shared_vtcm;
    const uint32_t pw0 = (wid == 0u && g_inf.prof_en != 0u) ? 1u : 0u;
    uint32_t dn_mg_global = 0u;
    for (uint32_t sbi = 0u; sbi < g_hmx_moe_n_sb; ++sbi) {
        const uint32_t sb_beg = g_hmx_moe_sbs[sbi].sb_beg, sb_end = g_hmx_moe_sbs[sbi].sb_end;
        const uint32_t sb_mg = g_hmx_moe_sbs[sbi].sb_mg, sb_n = sb_end - sb_beg;
        uint64_t tp = (pw0 != 0u) ? HAP_perf_get_pcycles() : 0ULL;
        hmx_moe_pack_a_sb(sh, w, sb_beg, sb_end, su_u, su_d, 0u, u, bp);
        if (pw0 != 0u) { htp_inf_prof_mark(HTP_PROF_MOE_SILU, tp, sb_n); }
        tp = (pw0 != 0u) ? HAP_perf_get_pcycles() : 0ULL;
        hmx_moe_run_gu_sb(w, sb_beg, sb_end, sv_u, 0u, u, bp);
        if (pw0 != 0u) { htp_inf_prof_mark(HTP_PROF_MOE_DOWN_PROJ, tp, sb_n); }
        tp = (pw0 != 0u) ? HAP_perf_get_pcycles() : 0ULL;
        hmx_moe_pack_a_sb(sh, w, sb_beg, sb_end, su_u, su_d, 1u, u, bp);
        if (pw0 != 0u) { htp_inf_prof_mark(HTP_PROF_MOE_SILU, tp, sb_n); }
        tp = (pw0 != 0u) ? HAP_perf_get_pcycles() : 0ULL;
        hmx_moe_run_gu_sb(w, sb_beg, sb_end, sv_u, 1u, u, bp);
        if (pw0 != 0u) { htp_inf_prof_mark(HTP_PROF_MOE_DOWN_PROJ, tp, sb_n); }
        tp = (pw0 != 0u) ? HAP_perf_get_pcycles() : 0ULL;
        hmx_moe_pack_down_ddr_sb(sh, w, sb_beg, sb_end, sb_mg, dn_a_ddr,
            dn_mg_global, u, bp);
        if (pw0 != 0u) { htp_inf_prof_mark(HTP_PROF_MOE_SILU, tp, sb_n); }
        dn_mg_global += sb_mg;
    }
    const uint64_t tdn = (pw0 != 0u) ? HAP_perf_get_pcycles() : 0ULL;
    hmx_moe_run_down_all(w, dn_a_ddr, sv_d, u, bp);
    if (pw0 != 0u) { htp_inf_prof_mark(HTP_PROF_MOE_AXPY, tdn, g_hmx_moe_n_ch); }
}

uint32_t htp_pf_hmx_q4s_chunk_m(const htp_exl3_desc_t *d) {
    HTP_ASSERT(d != NULL);
    HTP_ASSERT(HTP_PF_HMX_MAX_M == 256u);
    return (g_inf.hmx_locked != 0u && g_inf.num_workers >= 2u &&
        g_inf.pf_shared_vtcm != NULL && g_inf.pf_vtcm != NULL &&
        d->bits2 == HTP_BITS2_Q4LH && d->cols_k >= 128u &&
        d->cols_k <= HTP_PF_HMX_MAX_K && (d->rows_n % 128u) == 0u)
        ? ((d->cols_k <= 2048u) ? HTP_PF_HMX_MAX_M : HTP_PREFILL_VTCM_M) : 0u;
}

static void hmx_pf_gdn_consumer(
    const htp_pf_hmx_shared_t *sh,
    htp_pf_hmx_wbuf_t *wb,
    uint32_t n_prod
) {
    HTP_ASSERT(sh != NULL && wb != NULL && g_inf.hmx_busy != NULL && n_prod <= 7u);
    HTP_ASSERT((((uintptr_t) sh->sc_one) & 2047u) == 0u);
    *g_inf.hmx_busy = 1u;
    __asm__ volatile("syncht" ::: "memory");
    for (;;) {
        uint32_t did = 0u, all_done = 1u;
        for (uint32_t p = 0u; p < n_prod; ++p) {
            const uint32_t st = __atomic_load_n(&g_hmx_sync.slot_state[p][0], __ATOMIC_ACQUIRE);
            if (st == 1u) {
                htp_gdn_wy_ws_t *ws = &wb->gdn[p];
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    htp_hmx_mxfp16_burst(&ws->a_t[0][0], &ws->s_w[nt][0][0],
                        &ws->o_t[nt][0], sh->sc_one, 4u);
                    htp_hmx_mxfp16_burst(&ws->a_t[4u][0], &ws->s_w[nt][0][0],
                        &ws->o_t[4u + nt][0], sh->sc_one, 4u);
                }
                htp_hmx_mxfp16_burst(&ws->a_t[0][0], &ws->k_w[0][0],
                    &ws->o_t[8][0], sh->sc_one, 4u);
                htp_hmx_mxfp16_burst(&ws->a_t[4u][0], &ws->k_w[0][0],
                    &ws->o_t[9][0], sh->sc_one, 4u);
                __atomic_store_n(&g_hmx_sync.slot_state[p][0], 2u, __ATOMIC_RELEASE);
                did = 1u;
            } else if (st == 3u) {
                htp_gdn_wy_ws_t *ws = &wb->gdn[p];
                htp_hmx_mxfp16_burst(&ws->a_t[4][0], &ws->a_t[5][0],
                    &ws->a_t[6][0], sh->sc_one, 1u);
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    htp_hmx_mxfp16_burst(&ws->a_t[6][0], &ws->k_w[nt][0],
                        &ws->o_t[16u + nt][0], sh->sc_one, 1u);
                }
                for (uint32_t mg = 0u; mg < 4u; ++mg) {
                    htp_hmx_mxfp16_burst(&ws->a_t[mg][0], &ws->a_t[5][0],
                        &ws->s_w[0][mg][0], sh->sc_one, 1u);
                }
                for (uint32_t mg = 0u; mg < 4u; ++mg) {
                    for (uint32_t nt = 0u; nt < 4u; ++nt) {
                        htp_hmx_mxfp16_burst(&ws->s_w[0][mg][0], &ws->k_w[nt][0],
                            &ws->o_t[mg * 4u + nt][0], sh->sc_one, 1u);
                    }
                }
                __atomic_store_n(&g_hmx_sync.slot_state[p][0], 4u, __ATOMIC_RELEASE);
                did = 1u;
            }
            if (__atomic_load_n(&g_hmx_sync.prod_done[p], __ATOMIC_ACQUIRE) == 0u) {
                all_done = 0u;
            }
        }
        if (did == 0u && all_done != 0u) { break; }
    }
    *g_inf.hmx_busy = 0u;
    __asm__ volatile("syncht" ::: "memory");
}

static inline uint32_t hmx_pf_gdn_add_qkvz_rd(
    uint32_t wid,
    uint32_t nd,
    const htp_gdn_b_args_t *args,
    float *qkvz_dst,
    uint32_t c0,
    uint32_t cnt,
    uint32_t kh,
    uint32_t h
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && nd + 4u <= 8u && cnt >= 1u && cnt <= 32u);
    HTP_ASSERT(args != NULL && qkvz_dst != NULL);
    const uint32_t kd = args->kh_tot * 128u, ss = args->proj_stride * 4u, bp = args->use_bypass;
    const uint32_t offs[4] = {
        kh * 128u, kd + kh * 128u, 2u * kd + h * 128u,
        2u * kd + args->vh_tot * 128u + h * 128u
    };
    const float *base_m = args->proj_mat + (uint64_t) c0 * args->proj_stride;
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (nd > 0u) { g_hmx_desc[wid][nd - 1u].t0.next = &g_hmx_desc[wid][nd]; }
        hmx_pf_udma_fill2d(&g_hmx_desc[wid][nd++], NULL, qkvz_dst + i * 4096u,
            base_m + offs[i], 512u, cnt, ss, 512u, bp, 0u);
    }
    return nd;
}

static void hmx_pf_gdn_stage_qkvz_cpu(
    const htp_gdn_b_args_t *args,
    float *qkvz_dst,
    uint32_t c0,
    uint32_t cnt,
    uint32_t kh,
    uint32_t h
) {
    HTP_ASSERT(args != NULL && qkvz_dst != NULL && cnt >= 1u && cnt <= 32u);
    HTP_ASSERT(args->kh_tot >= 1u && h < args->vh_tot);
    const uint32_t kd = args->kh_tot * 128u;
    const uint32_t offs[4] = {
        kh * 128u, kd + kh * 128u, 2u * kd + h * 128u,
        2u * kd + args->vh_tot * 128u + h * 128u
    };
    for (uint32_t t = 0u; t < cnt; ++t) {
        const float *pm = args->proj_mat + (uint64_t) (c0 + t) * args->proj_stride;
        for (uint32_t i = 0u; i < 4u; ++i) {
            hmx_pf_copy_vecs(qkvz_dst + i * 4096u + t * 128u, pm + offs[i], 0u, 4u);
        }
    }
}

static void hmx_pf_gdn_store_out_cpu(
    const htp_gdn_wy_ws_t *ws,
    const htp_gdn_b_args_t *args,
    uint32_t c0,
    uint32_t cnt,
    uint32_t h
) {
    HTP_ASSERT(ws != NULL && args != NULL && cnt >= 1u && cnt <= 32u && h < args->vh_tot);
    HTP_ASSERT(c0 + cnt <= args->batch_b);
    for (uint32_t t = 0u; t < cnt; ++t) {
        hmx_pf_copy_vecs(args->out_mat + (uint64_t) (c0 + t) * args->out_stride + h * 128u,
            ws->qs_f32[t], 0u, 4u);
    }
}

static void hmx_pf_gdn_head_begin(
    uint32_t wid,
    htp_worker_stage_t *st,
    htp_gdn_wy_ws_t *ws,
    const htp_gdn_b_args_t *args,
    uint32_t can_2d,
    uint32_t kh,
    uint32_t h
) {
    HTP_ASSERT(wid >= 1u && st != NULL && ws != NULL && args != NULL);
    HTP_ASSERT(h < args->vh_tot && args->batch_b >= 1u);
    const uint32_t u = args->use_udma, bp = args->use_bypass, s_elts = 128u * 128u;
    const uint32_t c0_cnt = (args->batch_b < 32u) ? args->batch_b : 32u;
    if (u != 0u) {
        hmx_pf_udma_fill1d(&g_hmx_desc[wid][0], NULL, &ws->s_f32[0][0],
            args->s_base + (uint64_t) h * s_elts, s_elts * 4u, bp, 0u);
        const uint32_t nd0 = (can_2d != 0u)
            ? hmx_pf_gdn_add_qkvz_rd(wid, 1u, args, (float *) &st->buf[0][0], 0u, c0_cnt, kh, h)
            : 1u;
        hmx_pf_udma_kick_n(wid, nd0);
        hmx_pf_udma_wait();
        if (can_2d == 0u) {
            hmx_pf_gdn_stage_qkvz_cpu(args, (float *) &st->buf[0][0], 0u, c0_cnt, kh, h);
        }
    } else {
        hmx_pf_copy_vecs(&ws->s_f32[0][0], args->s_base + (uint64_t) h * s_elts, 0u, 512u);
        hmx_pf_gdn_stage_qkvz_cpu(args, (float *) &st->buf[0][0], 0u, c0_cnt, kh, h);
    }
    htp_hmx_gdn_wy_init_s_amax_hvx(ws);
}

static void hmx_pf_gdn_head_end(
    uint32_t wid,
    htp_gdn_wy_ws_t *ws,
    const htp_gdn_b_args_t *args,
    uint32_t can_2d,
    uint32_t prev_c0,
    uint32_t prev_cnt,
    uint32_t has_prev,
    uint32_t h
) {
    HTP_ASSERT(wid >= 1u && ws != NULL && args != NULL && h < args->vh_tot);
    HTP_ASSERT(args->out_stride >= 128u);
    const uint32_t u = args->use_udma, bp = args->use_bypass, s_elts = 128u * 128u;
    if (u != 0u) {
        uint32_t nd_f = 0u;
        if (can_2d != 0u && has_prev != 0u) {
            hmx_pf_udma_fill2d(&g_hmx_desc[wid][nd_f++], &g_hmx_desc[wid][1],
                args->out_mat + (uint64_t) prev_c0 * args->out_stride + h * 128u,
                &ws->qs_f32[0][0], 512u, prev_cnt, 512u, args->out_stride * 4u, 0u, bp);
        }
        hmx_pf_udma_fill1d(&g_hmx_desc[wid][nd_f++], NULL,
            args->s_base + (uint64_t) h * s_elts, &ws->s_f32[0][0], s_elts * 4u, 0u, bp);
        hmx_pf_udma_kick_n(wid, nd_f);
        hmx_pf_udma_wait();
    } else {
        hmx_pf_copy_vecs(args->s_base + (uint64_t) h * s_elts, &ws->s_f32[0][0], 0u, 512u);
    }
}

__attribute__((noinline))
static void hmx_pf_gdn_run_head(
    uint32_t wid,
    uint32_t p,
    htp_worker_stage_t *st,
    htp_gdn_wy_ws_t *ws,
    const htp_gdn_b_args_t *args,
    uint32_t h
) {
    HTP_ASSERT(wid >= 1u && st != NULL && ws != NULL && args != NULL);
    HTP_ASSERT(p < HTP_PF_HMX_PRODUCERS && h < args->vh_tot);
    const uint32_t u = args->use_udma, kh = h / (args->vh_tot / args->kh_tot);
    const uint32_t can_2d = (u != 0u && args->proj_stride * 4u < 65536u &&
        args->out_stride * 4u < 65536u) ? 1u : 0u;
    htp_gdn_l1_t *l1 = &g_hmx_gdn_l1[p];
    hmx_pf_gdn_head_begin(wid, st, ws, args, can_2d, kh, h);
    l1->s_amax_next = ws->s_amax_next;
    uint32_t cur_s = 0u, prev_c0 = 0u, prev_cnt = 0u, has_prev = 0u;
    for (uint32_t c0 = 0u; c0 < args->batch_b; c0 += 32u) {
        const uint32_t t_cnt = (args->batch_b - c0 < 32u) ? (args->batch_b - c0) : 32u;
        const uint32_t nxt_c0 = c0 + 32u;
        const uint32_t nxt_cnt = (nxt_c0 < args->batch_b)
            ? ((args->batch_b - nxt_c0 < 32u) ? (args->batch_b - nxt_c0) : 32u) : 0u;
        uint32_t nd = 0u;
        if (can_2d != 0u) {
            if (has_prev != 0u) {
                hmx_pf_udma_fill2d(&g_hmx_desc[wid][nd++], NULL,
                    args->out_mat + (uint64_t) prev_c0 * args->out_stride + h * 128u,
                    &ws->qs_f32[0][0], 512u, prev_cnt, 512u, args->out_stride * 4u,
                    0u, args->use_bypass);
            }
            if (nxt_cnt != 0u) {
                nd = hmx_pf_gdn_add_qkvz_rd(wid, nd, args, (float *) &st->buf[cur_s ^ 1u][0],
                    nxt_c0, nxt_cnt, kh, h);
            }
            if (nd > 0u) { hmx_pf_udma_kick_n(wid, nd); }
        }
        const float *qkvz_cur = (const float *) &st->buf[cur_s][0];
        htp_hmx_gdn_wy_prep_p1_hvx(ws, l1, args, qkvz_cur, c0, t_cnt, h);
        __atomic_store_n(&g_hmx_sync.slot_state[p][0], 1u, __ATOMIC_RELEASE);
        while (__atomic_load_n(&g_hmx_sync.slot_state[p][0], __ATOMIC_ACQUIRE) != 2u) {
        }
        if (can_2d != 0u && nd > 0u) { hmx_pf_udma_wait(); }
        else if (can_2d == 0u && nxt_cnt != 0u) {
            hmx_pf_gdn_stage_qkvz_cpu(args, (float *) &st->buf[cur_s ^ 1u][0],
                nxt_c0, nxt_cnt, kh, h);
        }
        htp_hmx_gdn_wy_mid_hvx(ws, l1, t_cnt);
        __atomic_store_n(&g_hmx_sync.slot_state[p][0], 3u, __ATOMIC_RELEASE);
        while (__atomic_load_n(&g_hmx_sync.slot_state[p][0], __ATOMIC_ACQUIRE) != 4u) {
        }
        htp_hmx_gdn_wy_post_o_norm_gate_hvx(ws, l1, args, qkvz_cur + 12288u, t_cnt);
        htp_hmx_gdn_wy_finish_p2_hvx(ws, l1);
        if (can_2d == 0u) { hmx_pf_gdn_store_out_cpu(ws, args, c0, t_cnt, h); }
        __atomic_store_n(&g_hmx_sync.slot_state[p][0], 0u, __ATOMIC_RELEASE);
        prev_c0 = c0; prev_cnt = t_cnt; has_prev = 1u; cur_s ^= 1u;
    }
    hmx_pf_gdn_head_end(wid, ws, args, can_2d, prev_c0, prev_cnt, has_prev, h);
}

__attribute__((noinline))
static void hmx_pf_job_gdn(const htp_inf_worker_t *w, uint32_t u, uint32_t bp) {
    HTP_ASSERT(w != NULL && g_inf.cur_layer != NULL && g_inf.pf_shared_vtcm != NULL);
    HTP_ASSERT(g_inf.pf_vtcm != NULL && g_inf.cur_nw >= 2u);
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const uint8_t *base = g_inf.slabs[ld->slab_idx].mapped_va;
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, vh_tot = g_inf.cfg.gdn_v_heads;
    htp_pf_hmx_shared_t *sh = (htp_pf_hmx_shared_t *) g_inf.pf_shared_vtcm;
    htp_pf_hmx_wbuf_t *wb = (htp_pf_hmx_wbuf_t *) g_inf.pf_vtcm;
    hmx_pf_init_sc_and_sync(sh, wid);
    htp_inf_worker_barrier(nw);
    if (wid == 0u) { hmx_pf_gdn_consumer(sh, wb, nw - 1u); return; }
    const uint32_t p = wid - 1u;
    const htp_gdn_b_args_t args = {
        (const float *) (g_inf.pf_ws + g_inf.pf_lay.proj_buf_off),
        (const float *) (g_inf.pf_ws + g_inf.pf_lay.gdn_ab_off),
        (const float *) (base + ld->gdn_out_norm_off), (const float *) (base + ld->gdn_alog_off),
        (const float *) (base + ld->gdn_dt_bias_off),
        htp_inf_gdn_s_live_ptr(ld->type_idx),
        (float *) (g_inf.pf_ws + g_inf.pf_lay.attn_out_off),
        g_inf.pf_in_stride, 2u * vh_tot, vh_tot * 128u, g_inf.pf_b, g_inf.cfg.gdn_k_heads,
        vh_tot, 128u, htp_f32_from_bits(g_inf.cfg.rms_eps_bits), 0u, vh_tot, u, bp,
        ((g_inf.cfg.flags & HTP_MODEL_FLAG_GDN_SIGMOID) != 0u) ? 1u : 0u
    };
    htp_worker_stage_t *st = &g_inf.stage[wid];
    htp_gdn_wy_ws_t *ws = &wb->gdn[p];
    for (;;) {
        const uint32_t h = __atomic_fetch_add(&g_inf.pf_hmx_next_item, 1u, __ATOMIC_ACQ_REL);
        if (h >= vh_tot) { break; }
        hmx_pf_gdn_run_head(wid, p, st, ws, &args, h);
    }
    __atomic_store_n(&g_hmx_sync.prod_done[p], 1u, __ATOMIC_RELEASE);
}

static void hmx_pf_qsa_consumer(
    const htp_pf_hmx_shared_t *sh,
    htp_pf_hmx_wbuf_t *wb,
    uint32_t n_prod
) {
    HTP_ASSERT(sh != NULL && wb != NULL && g_inf.hmx_busy != NULL && n_prod <= 7u);
    HTP_ASSERT((((uintptr_t) sh->sc_one) & 2047u) == 0u);
    *g_inf.hmx_busy = 1u;
    __asm__ volatile("syncht" ::: "memory");
    for (;;) {
        uint32_t did = 0u, all_done = 1u;
        for (uint32_t p = 0u; p < n_prod; ++p) {
            const uint32_t st = __atomic_load_n(&g_hmx_sync.slot_state[p][0], __ATOMIC_ACQUIRE);
            if (st == 1u) {
                htp_qsa_hmx_ws_t *ws = &wb->qsa[p];
                htp_hmx_mxfp16_burst(&ws->q_a[0][0], g_hmx_sync.qsa_k_ptr[p], &ws->s_o[0],
                    sh->sc_one, 8u);
                __atomic_store_n(&g_hmx_sync.slot_state[p][0], 2u, __ATOMIC_RELEASE);
                did = 1u;
            } else if (st == 3u) {
                htp_qsa_hmx_ws_t *ws = &wb->qsa[p];
                const uint16_t *vp = g_hmx_sync.qsa_v_ptr[p];
                for (uint32_t nt = 0u; nt < 8u; ++nt) {
                    htp_hmx_mxfp16_burst(&ws->p_a[0], vp + (uint64_t) nt * 1024u,
                        &ws->pv_o[nt][0], sh->sc_one, 1u);
                }
                __atomic_store_n(&g_hmx_sync.slot_state[p][0], 4u, __ATOMIC_RELEASE);
                did = 1u;
            }
            if (__atomic_load_n(&g_hmx_sync.prod_done[p], __ATOMIC_ACQUIRE) == 0u) {
                all_done = 0u;
            }
        }
        if (did == 0u && all_done != 0u) { break; }
    }
    *g_inf.hmx_busy = 0u;
    __asm__ volatile("syncht" ::: "memory");
}

__attribute__((noinline))
static void hmx_pf_qsa_run_tile(
    htp_pf_hmx_shared_t *sh,
    uint32_t p,
    htp_worker_stage_t *st,
    htp_qsa_hmx_ws_t *ws,
    const htp_qsa_gqa_tile_args_t *args,
    uint32_t cached_blks
) {
    HTP_ASSERT(sh != NULL && p < HTP_PF_HMX_PRODUCERS && st != NULL && ws != NULL && args != NULL);
    HTP_ASSERT(args->hd == 256u && args->tm >= 1u && args->tm * args->g_cnt <= 32u);
    float *tmp_f32 = (float *) &st->buf[0][0];
    htp_vec_u *scr32 = &st->buf[0][256];
    htp_qsa_l1_t *l1 = &g_hmx_qsa_l1[p];
    const uint32_t nq = args->tm * args->g_cnt, t_max = args->pos0 + args->tm - 1u;
    htp_hmx_qsa_prep_q_hvx(ws, l1, args, tmp_f32);
    if (cached_blks > 0u) {
        g_hmx_sync.qsa_k_ptr[p] = &sh->u.qsa.kv[args->kvh * cached_blks][0][0][0];
    } else {
        const uint32_t b0_len = (t_max + 1u < 32u) ? (t_max + 1u) : 32u;
        htp_hmx_qsa_pack_k_blk_hvx(ws, l1, args, 0u, b0_len, tmp_f32, scr32);
        g_hmx_sync.qsa_k_ptr[p] = &ws->k_w[0][0];
    }
    __atomic_store_n(&g_hmx_sync.slot_state[p][0], 1u, __ATOMIC_RELEASE);
    for (uint32_t t0 = 0u; t0 <= t_max; t0 += 32u) {
        const uint32_t bi = t0 >> 5u, kv_idx = args->kvh * cached_blks + bi;
        const uint32_t blk_len = (t_max + 1u - t0 < 32u) ? (t_max + 1u - t0) : 32u;
        if (bi >= cached_blks) {
            htp_hmx_qsa_pack_v_blk_hvx(ws, l1, args, t0, blk_len);
            g_hmx_sync.qsa_v_ptr[p] = &ws->v_w[0][0];
        }
        while (__atomic_load_n(&g_hmx_sync.slot_state[p][0], __ATOMIC_ACQUIRE) != 2u) {
        }
        if (bi < cached_blks) {
            l1->k_eff = g_hmx_qsa_k_eff[kv_idx];
            l1->v_eff = g_hmx_qsa_v_eff[kv_idx];
            g_hmx_sync.qsa_v_ptr[p] = &sh->u.qsa.kv[kv_idx][1][0][0];
        }
        htp_hmx_qsa_softmax_blk_hvx(ws, l1, args, t0, blk_len);
        __atomic_store_n(&g_hmx_sync.slot_state[p][0], 3u, __ATOMIC_RELEASE);
        const uint32_t nxt_t0 = t0 + 32u, nxt_bi = bi + 1u;
        if (nxt_t0 <= t_max && nxt_bi >= cached_blks) {
            const uint32_t nxt_len = (t_max + 1u - nxt_t0 < 32u) ? (t_max + 1u - nxt_t0) : 32u;
            htp_hmx_qsa_pack_k_blk_hvx(ws, l1, args, nxt_t0, nxt_len, tmp_f32, scr32);
        }
        while (__atomic_load_n(&g_hmx_sync.slot_state[p][0], __ATOMIC_ACQUIRE) != 4u) {
        }
        if (nxt_t0 <= t_max) {
            g_hmx_sync.qsa_k_ptr[p] = (nxt_bi < cached_blks)
                ? &sh->u.qsa.kv[args->kvh * cached_blks + nxt_bi][0][0][0] : &ws->k_w[0][0];
            __atomic_store_n(&g_hmx_sync.slot_state[p][0], 1u, __ATOMIC_RELEASE);
        }
        htp_hmx_qsa_accum_pv_hvx(ws, l1, nq, t0);
        if (nxt_t0 > t_max) {
            __atomic_store_n(&g_hmx_sync.slot_state[p][0], 0u, __ATOMIC_RELEASE);
        }
    }
    htp_hmx_qsa_finish_out_hvx(ws, l1, args);
}

static void hmx_pf_qsa_pack_vtcm(
    htp_pf_hmx_shared_t *sh,
    uint32_t wid,
    uint32_t nw,
    const void *kc,
    const void *vc,
    const uint16_t *ks,
    const uint16_t *vs,
    uint32_t kvh,
    uint32_t kv_dim,
    uint32_t kv_i8,
    uint32_t t_max_all,
    uint32_t cached_blks
) {
    HTP_ASSERT(sh != NULL && wid < nw && kc != NULL && vc != NULL);
    HTP_ASSERT(cached_blks > 0u && kvh * cached_blks <= 64u);
    uint32_t pb = 0u, pe = 0u;
    htp_partition_sn_range(kvh * cached_blks, nw, wid, &pb, &pe);
    float *tmp_f32 = (float *) &g_inf.stage[wid].buf[0][0];
    htp_vec_u *scr32 = &g_inf.stage[wid].buf[0][256];
    for (uint32_t item = pb; item < pe; ++item) {
        const uint32_t kv_h = item / cached_blks, bi = item % cached_blks, t0 = bi * 32u;
        const uint32_t blk_len = (t_max_all + 1u - t0 < 32u) ? (t_max_all + 1u - t0) : 32u;
        const htp_qsa_gqa_tile_args_t ka = {
            NULL, NULL, kc, vc, ks, vs, NULL, 0u, 0u, 0u, 0u, 0u, 0u, kv_dim, kv_h, 256u,
            0u, kv_i8, 0.0f
        };
        htp_hmx_qsa_pack_kv_pair_hvx(&ka, t0, blk_len, tmp_f32, scr32,
            sh->u.qsa.kv[item][0], sh->u.qsa.kv[item][1],
            &g_hmx_qsa_k_eff[item], &g_hmx_qsa_v_eff[item]);
    }
}

__attribute__((noinline))
static void hmx_pf_job_qsa(const htp_inf_worker_t *w) {
    HTP_ASSERT(w != NULL && g_inf.cur_layer != NULL && g_inf.pf_shared_vtcm != NULL);
    HTP_ASSERT(g_inf.pf_vtcm != NULL && g_inf.cur_nw >= 2u && g_inf.cfg.qsa_head_dim == 256u);
    const struct htp_layer_desc *ld = g_inf.cur_layer;
    const uint32_t wid = w->worker_id, nw = g_inf.cur_nw, b = g_inf.pf_b;
    const uint32_t qh = g_inf.cfg.qsa_heads, kvh = g_inf.cfg.qsa_kv_heads;
    const uint32_t hd = 256u, kv_dim = kvh * hd, ratio = qh / kvh, tm_sz = 32u / ratio;
    const uint32_t n_tb = (b + tm_sz - 1u) / tm_sz, kv_i8 = g_inf.cur_kv_int8;
    const uint32_t il = ((g_inf.cfg.flags & HTP_MODEL_FLAG_QSA_INTERL_G) != 0u) ? 1u : 0u;
    const uint64_t l_off = (uint64_t) ld->type_idx * g_inf.cfg.max_seq_len * kv_dim;
    const uint64_t s_off = (uint64_t) ld->type_idx * g_inf.cfg.max_seq_len * (kv_dim / 64u);
    const void *kc = (kv_i8 != 0u)
        ? (const void *) (g_inf.state_buf + g_inf.layout.qsa_k_off + l_off)
        : (const void *) ((const uint16_t *) (g_inf.state_buf + g_inf.layout.qsa_k_off) + l_off);
    const void *vc = (kv_i8 != 0u)
        ? (const void *) (g_inf.state_buf + g_inf.layout.qsa_v_off + l_off)
        : (const void *) ((const uint16_t *) (g_inf.state_buf + g_inf.layout.qsa_v_off) + l_off);
    const uint16_t *ks = (kv_i8 != 0u)
        ? ((const uint16_t *) (g_inf.state_buf + g_inf.layout.qsa_ks_off) + s_off) : NULL;
    const uint16_t *vs = (kv_i8 != 0u)
        ? ((const uint16_t *) (g_inf.state_buf + g_inf.layout.qsa_vs_off) + s_off) : NULL;
    htp_pf_hmx_shared_t *sh = (htp_pf_hmx_shared_t *) g_inf.pf_shared_vtcm;
    htp_pf_hmx_wbuf_t *wb = (htp_pf_hmx_wbuf_t *) g_inf.pf_vtcm;
    hmx_pf_init_sc_and_sync(sh, wid);
    const uint32_t t_max_all = g_inf.pf_pos0 + b - 1u;
    const uint32_t n_kv_blk = (t_max_all / 32u) + 1u, max_cached = 64u / kvh;
    const uint32_t cached_blks = (n_kv_blk < max_cached) ? n_kv_blk : max_cached;
    if (cached_blks > 0u) {
        hmx_pf_qsa_pack_vtcm(sh, wid, nw, kc, vc, ks, vs, kvh, kv_dim, kv_i8,
            t_max_all, cached_blks);
    }
    htp_inf_worker_barrier(nw);
    if (wid == 0u) { hmx_pf_qsa_consumer(sh, wb, nw - 1u); return; }
    const uint32_t p = wid - 1u;
    const float *proj = (const float *) (g_inf.pf_ws + g_inf.pf_lay.proj_buf_off);
    float *attn_out = (float *) (g_inf.pf_ws + g_inf.pf_lay.attn_out_off);
    const float scale = htp_rsqrtf_pure((float) hd);
    const uint32_t q_hs = (il != 0u) ? (2u * hd) : hd, tot_wi = n_tb * kvh;
    for (;;) {
        const uint32_t wi = __atomic_fetch_add(&g_inf.pf_hmx_next_item, 1u, __ATOMIC_ACQ_REL);
        if (wi >= tot_wi) { break; }
        const uint32_t tb = n_tb - 1u - (wi / kvh), kv_h = wi % kvh, h0 = kv_h * ratio;
        const uint32_t m0 = tb * tm_sz, cur_tm = (b - m0 < tm_sz) ? (b - m0) : tm_sz;
        const float *pm0 = proj + (uint64_t) m0 * ld->proj0.rows_n;
        const float *qb = (il != 0u) ? (pm0 + h0 * 2u * hd) : (pm0 + h0 * hd);
        const float *gb = (il != 0u) ? (qb + hd) : (pm0 + qh * hd + h0 * hd);
        const htp_qsa_gqa_tile_args_t ta = {
            qb, gb, kc, vc, ks, vs, attn_out + (uint64_t) m0 * qh * hd + h0 * hd,
            ld->proj0.rows_n, q_hs, qh * hd, hd, cur_tm, ratio, kv_dim, kv_h, hd,
            g_inf.pf_pos0 + m0, kv_i8, scale
        };
        hmx_pf_qsa_run_tile(sh, p, &g_inf.stage[wid], &wb->qsa[p], &ta, cached_blks);
    }
    __atomic_store_n(&g_hmx_sync.prod_done[p], 1u, __ATOMIC_RELEASE);
}

void htp_pf_hmx_exec_worker_job(const htp_inf_worker_t *w, uint32_t u, uint32_t bp) {
    HTP_ASSERT(w != NULL && w->worker_id < HTP_MAX_WORKERS);
    HTP_ASSERT(w->job_kind >= INF_JOB_PF_HMX_Q4S && w->job_kind <= INF_JOB_PF_HMX_QSA);
    HTP_ASSERT(g_inf.hmx_locked != 0u && g_inf.hmx_busy != NULL);
    HTP_ASSERT(g_inf.pf_shared_vtcm != NULL && g_inf.pf_vtcm != NULL);
    if (w->job_kind == INF_JOB_PF_HMX_Q4S) { hmx_pf_job_q4s(w, u, bp); }
    else if (w->job_kind == INF_JOB_PF_HMX_F16) { hmx_pf_job_f16(w, u, bp); }
    else if (w->job_kind == INF_JOB_PF_HMX_HC_I8) { hmx_pf_job_hc_i8(w, u, bp); }
    else if (w->job_kind == INF_JOB_PF_HMX_MOE) { hmx_pf_job_moe(w, u, bp); }
    else if (w->job_kind == INF_JOB_PF_HMX_GDN) { hmx_pf_job_gdn(w, u, bp); }
    else if (w->job_kind == INF_JOB_PF_HMX_QSA) { hmx_pf_job_qsa(w); }
}
