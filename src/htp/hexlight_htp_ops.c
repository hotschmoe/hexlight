// Hexagon v81 HVX + UDMA-bypass non-GEMV operators (RMSNorm, F32 GEMV, GDN, QSA, SiLU).

#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

#include "htp_v81_internal.h"
#include "htp_math_pure.h"

union htp_op_desc_u {
    hexagon_udma_descriptor_type0_t t0;
    hexagon_udma_descriptor_type1_t t1;
    uint32_t w[8];
    uint8_t raw[32];
} __attribute__((aligned(32)));

typedef union htp_op_desc_u htp_op_desc_t;

_Static_assert(sizeof(htp_op_desc_t) == 32u, "op UDMA descriptor must be 32B.");
static __attribute__((aligned(64))) htp_op_desc_t g_op_descs[HTP_MAX_WORKERS][4];
static __attribute__((aligned(64))) htp_op_desc_t g_hc_up_descs[HTP_MAX_WORKERS][2][4];
static __attribute__((aligned(64))) htp_op_desc_t g_conv_descs[HTP_MAX_WORKERS][16];
static __attribute__((aligned(128))) uint32_t g_gdn_qk_l1[HTP_MAX_WORKERS][2][128];
static __attribute__((aligned(128)))
uint32_t g_gdn_qk_b_l1[HTP_MAX_WORKERS][HTP_MTP_MAX_VERIFY][2][128];
static __attribute__((aligned(128))) float g_hc_xsc_l1[HTP_MAX_WORKERS][4][4][32];
static __attribute__((aligned(128))) float g_hc_out_l1[HTP_MAX_WORKERS][4][32];

static inline HVX_Vector htp_op_splat_f32(float val) {
    uint32_t bits = 0u;
    HTP_ASSERT(sizeof(bits) == sizeof(val));
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    memcpy(&bits, &val, sizeof(bits));
    return Q6_V_vsplat_R((int32_t) bits);
}

static inline HVX_Vector htp_op_add_sf(HVX_Vector a, HVX_Vector b) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(HTP_EXL3_INV_SQRT128 > 0.0f);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
}

static inline HVX_Vector htp_op_sub_sf(HVX_Vector a, HVX_Vector b) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(HTP_EXL3_INV_SQRT128 > 0.0f);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b));
}

static inline HVX_Vector htp_op_mpy_sf(HVX_Vector a, HVX_Vector b) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(HTP_EXL3_INV_SQRT128 > 0.0f);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
}

static inline HVX_Vector htp_op_f32pair_to_f16(HVX_Vector v_lo, HVX_Vector v_hi) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(sizeof(HVX_VectorPair) == 256u);
    const HVX_VectorPair eo = Q6_W_vdeal_VVR(v_hi, v_lo, -4);
    const HVX_Vector z = Q6_V_vzero();
    const HVX_Vector q0 = Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(eo), z);
    const HVX_Vector q1 = Q6_Vqf32_vadd_VsfVsf(Q6_V_hi_W(eo), z);
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
}

static inline HVX_VectorPair htp_op_f16_to_f32pair(HVX_Vector vh) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(sizeof(HVX_VectorPair) == 256u);
    const HVX_VectorPair wp = Q6_Wqf32_vmpy_VhfVhf(vh, Q6_V_vsplat_R(0x3C003C00));
    const HVX_Vector f0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(wp));
    const HVX_Vector f1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(wp));
    return Q6_W_vshuff_VVR(f1, f0, -4);
}

static inline float htp_op_hsum_vec_f32(HVX_Vector v, htp_vec_u *scratch) {
    HTP_ASSERT(scratch != NULL && (((uintptr_t) scratch) & 127u) == 0u);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    v = htp_op_add_sf(v, Q6_V_vror_VR(v, 64));
    v = htp_op_add_sf(v, Q6_V_vror_VR(v, 32));
    v = htp_op_add_sf(v, Q6_V_vror_VR(v, 16));
    v = htp_op_add_sf(v, Q6_V_vror_VR(v, 8));
    v = htp_op_add_sf(v, Q6_V_vror_VR(v, 4));
    (void) scratch;
    return htp_f32_from_bits((uint32_t) Q6_R_vextract_VR(v, 0));
}

static inline HVX_Vector htp_op_exp_neg_vec(HVX_Vector neg_ax) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(HTP_EXL3_INV_SQRT128 > 0.0f);
    const HVX_Vector scaled = htp_op_mpy_sf(neg_ax, htp_op_splat_f32(1.4426950408889634f));
    const HVX_Vector k_i = Q6_Vw_equals_Vsf(
        htp_op_add_sf(scaled, htp_op_splat_f32(-0.5f))
    );
    const HVX_Vector r = htp_op_sub_sf(
        neg_ax, htp_op_mpy_sf(Q6_Vsf_equals_Vw(k_i), htp_op_splat_f32(0.6931471805599453f))
    );
    HVX_Vector p = htp_op_add_sf(
        htp_op_splat_f32(0.041666668f), htp_op_mpy_sf(r, htp_op_splat_f32(0.008333334f))
    );
    p = htp_op_add_sf(htp_op_splat_f32(0.16666667f), htp_op_mpy_sf(r, p));
    p = htp_op_add_sf(htp_op_splat_f32(0.5f), htp_op_mpy_sf(r, p));
    p = htp_op_add_sf(htp_op_splat_f32(1.0f), htp_op_mpy_sf(r, p));
    p = htp_op_add_sf(htp_op_splat_f32(1.0f), htp_op_mpy_sf(r, p));
    const HVX_Vector pow2k = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(k_i, Q6_V_vsplat_R(127)), 23);
    return htp_op_mpy_sf(p, pow2k);
}

static inline HVX_Vector htp_op_sigmoid_vec(HVX_Vector x) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(HTP_EXL3_INV_SQRT128 > 0.0f);
    const HVX_Vector m_abs = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector m_sgn = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector c32 = htp_op_splat_f32(32.0f), zv = Q6_V_vzero();
    const HVX_Vector ax = Q6_Vsf_vmin_VsfVsf(Q6_V_vand_VV(x, m_abs), c32);
    const HVX_Vector zr = htp_op_exp_neg_vec(Q6_V_vxor_VV(ax, m_sgn));
    const HVX_Vector z = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(c32, ax), zr, zv);
    const HVX_Vector y = htp_op_add_sf(htp_op_splat_f32(1.0f), z);
    const HVX_Vector two = htp_op_splat_f32(2.0f);
    HVX_Vector r = htp_op_sub_sf(
        htp_op_splat_f32(1.4571068f), htp_op_mpy_sf(htp_op_splat_f32(0.4852814f), y)
    );
    r = htp_op_mpy_sf(r, htp_op_sub_sf(two, htp_op_mpy_sf(y, r)));
    r = htp_op_mpy_sf(r, htp_op_sub_sf(two, htp_op_mpy_sf(y, r)));
    r = htp_op_mpy_sf(r, htp_op_sub_sf(two, htp_op_mpy_sf(y, r)));
    const HVX_VectorPred is_neg = Q6_Q_vcmp_gt_VwVw(zv, x);
    return Q6_V_vmux_QVV(is_neg, htp_op_mpy_sf(z, r), r);
}

static inline HVX_Vector htp_op_silu_vec(HVX_Vector x) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(sizeof(float) == 4u);
    return htp_op_mpy_sf(x, htp_op_sigmoid_vec(x));
}

static inline HVX_VectorPair htp_op_exp_neg_vec_x2(HVX_Vector nx0, HVX_Vector nx1) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u && sizeof(HVX_VectorPair) == 256u);
    HTP_ASSERT(HTP_EXL3_INV_SQRT128 > 0.0f);
    const HVX_Vector il2 = htp_op_splat_f32(1.4426950408889634f);
    const HVX_Vector h05 = htp_op_splat_f32(-0.5f);
    HVX_Vector s0 = htp_op_mpy_sf(nx0, il2), s1 = htp_op_mpy_sf(nx1, il2);
    __asm__("" : "+v"(s0), "+v"(s1));
    const HVX_Vector k0 = Q6_Vw_equals_Vsf(htp_op_add_sf(s0, h05));
    const HVX_Vector k1 = Q6_Vw_equals_Vsf(htp_op_add_sf(s1, h05));
    const HVX_Vector r0 = htp_op_sub_sf(s0, Q6_Vsf_equals_Vw(k0));
    const HVX_Vector r1 = htp_op_sub_sf(s1, Q6_Vsf_equals_Vw(k1));
    const HVX_Vector c4 = htp_op_splat_f32(0.00966637f), c3 = htp_op_splat_f32(0.05592198f);
    HVX_Vector p0 = htp_op_add_sf(c3, htp_op_mpy_sf(r0, c4));
    HVX_Vector p1 = htp_op_add_sf(c3, htp_op_mpy_sf(r1, c4));
    const HVX_Vector c2 = htp_op_splat_f32(0.24022349f), c1 = htp_op_splat_f32(0.69312105f);
    const HVX_Vector c0 = htp_op_splat_f32(1.0f);
    p0 = htp_op_add_sf(c2, htp_op_mpy_sf(r0, p0));
    p1 = htp_op_add_sf(c2, htp_op_mpy_sf(r1, p1));
    p0 = htp_op_add_sf(c1, htp_op_mpy_sf(r0, p0));
    p1 = htp_op_add_sf(c1, htp_op_mpy_sf(r1, p1));
    p0 = htp_op_add_sf(c0, htp_op_mpy_sf(r0, p0));
    p1 = htp_op_add_sf(c0, htp_op_mpy_sf(r1, p1));
    const HVX_Vector c127 = Q6_V_vsplat_R(127);
    return Q6_W_vcombine_VV(
        htp_op_mpy_sf(p1, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(k1, c127), 23)),
        htp_op_mpy_sf(p0, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(k0, c127), 23)));
}

static inline HVX_VectorPair htp_op_silu_vec_x2(HVX_Vector x0, HVX_Vector x1) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u && sizeof(HVX_VectorPair) == 256u);
    HTP_ASSERT(HTP_EXL3_INV_SQRT128 > 0.0f);
    const HVX_Vector m_abs = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector m_sgn = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector c32 = htp_op_splat_f32(32.0f), zv = Q6_V_vzero();
    const HVX_Vector ax0 = Q6_Vsf_vmin_VsfVsf(Q6_V_vand_VV(x0, m_abs), c32);
    const HVX_Vector ax1 = Q6_Vsf_vmin_VsfVsf(Q6_V_vand_VV(x1, m_abs), c32);
    const HVX_VectorPair zp = htp_op_exp_neg_vec_x2(
        Q6_V_vxor_VV(ax0, m_sgn), Q6_V_vxor_VV(ax1, m_sgn));
    const HVX_Vector z0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(c32, ax0), Q6_V_lo_W(zp), zv);
    const HVX_Vector z1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(c32, ax1), Q6_V_hi_W(zp), zv);
    const HVX_Vector one = htp_op_splat_f32(1.0f), two = htp_op_splat_f32(2.0f);
    const HVX_Vector y0 = htp_op_add_sf(one, z0), y1 = htp_op_add_sf(one, z1);
    const HVX_Vector a2 = htp_op_splat_f32(0.3230f);
    const HVX_Vector a1 = htp_op_splat_f32(-1.4538f);
    const HVX_Vector a0 = htp_op_splat_f32(2.1208f);
    HVX_Vector r0 = htp_op_add_sf(a0, htp_op_mpy_sf(y0, htp_op_add_sf(a1, htp_op_mpy_sf(a2, y0))));
    HVX_Vector r1 = htp_op_add_sf(a0, htp_op_mpy_sf(y1, htp_op_add_sf(a1, htp_op_mpy_sf(a2, y1))));
    r0 = htp_op_mpy_sf(r0, htp_op_sub_sf(two, htp_op_mpy_sf(y0, r0)));
    r1 = htp_op_mpy_sf(r1, htp_op_sub_sf(two, htp_op_mpy_sf(y1, r1)));
    const HVX_Vector s0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(zv, x0), htp_op_mpy_sf(z0, r0), r0);
    const HVX_Vector s1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(zv, x1), htp_op_mpy_sf(z1, r1), r1);
    return Q6_W_vcombine_VV(htp_op_mpy_sf(x1, s1), htp_op_mpy_sf(x0, s0));
}

static inline void htp_op_udma_fill0(
    htp_op_desc_t *d,
    void *next,
    void *dst,
    const void *src,
    uint32_t bytes,
    uint32_t src_bp,
    uint32_t dst_bp,
    uint32_t order
) {
    HTP_ASSERT(d != NULL && dst != NULL && src != NULL);
    HTP_ASSERT(bytes > 0u && bytes < (1u << 24u) && src_bp <= 1u && dst_bp <= 1u);
    d->t0.next = next;
    d->w[1] = (bytes & 0xFFFFFFu) | (dst_bp << 28u) | (src_bp << 29u) | (order << 30u);
    d->t0.src = (void *) src;
    d->t0.dst = dst;
}

static inline void htp_op_udma_kick_n(htp_op_desc_t *d0, uint32_t cnt) {
    HTP_ASSERT(d0 != NULL && cnt >= 1u && cnt <= 4u);
    HTP_ASSERT((((uintptr_t) d0) & 31u) == 0u && (cnt == 1u || (((uintptr_t) d0) & 63u) == 0u));
    Q6_dccleana_A(&d0[0]);
    if (cnt > 2u) { Q6_dccleana_A(&d0[2]); }
    __asm__ volatile("syncht" ::: "memory");
    Q6_dmstart_A(d0);
}

static inline void htp_op_udma_wait(void) {
    HTP_ASSERT(sizeof(htp_op_desc_t) == 32u);
    HTP_ASSERT(HTP_MAX_WORKERS <= 16u);
    __asm__ volatile("" ::: "memory");
    (void) Q6_R_dmwait();
    __asm__ volatile("" ::: "memory");
}

void htp_op_udma_copy_1d(
    uint32_t wid,
    void *dst,
    const void *src,
    uint32_t bytes,
    uint32_t src_bp,
    uint32_t dst_bp
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && dst != NULL && src != NULL);
    HTP_ASSERT(bytes > 0u && src_bp <= 1u && dst_bp <= 1u);
    htp_op_desc_t *d = &g_op_descs[wid][0];
    htp_op_udma_fill0(d, NULL, dst, src, bytes, src_bp, dst_bp, 0u);
    htp_op_udma_kick_n(d, 1u);
    htp_op_udma_wait();
}

float htp_op_rmsnorm_sq_hvx(
    const float *x,
    uint32_t v_begin,
    uint32_t v_end,
    htp_vec_u *scratch
) {
    HTP_ASSERT(x != NULL && scratch != NULL && v_begin <= v_end);
    HTP_ASSERT((((uintptr_t) scratch) & 127u) == 0u);
    const HVX_UVector *xv = (const HVX_UVector *) x;
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t v = v_begin; v < v_end; ++v) {
        const HVX_Vector xi = xv[v];
        acc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(xi, xi), acc));
    }
    return htp_op_hsum_vec_f32(acc, scratch);
}

void htp_op_rmsnorm_apply_hvx(
    const float *x,
    const float *w,
    uint32_t v_begin,
    uint32_t v_end,
    float inv_rms,
    float *out
) {
    HTP_ASSERT(x != NULL && w != NULL && out != NULL);
    HTP_ASSERT(v_begin <= v_end);
    const HVX_UVector *xv = (const HVX_UVector *) x;
    const HVX_UVector *wv = (const HVX_UVector *) w;
    HVX_UVector *ov = (HVX_UVector *) out;
    const HVX_Vector vi = htp_op_splat_f32(inv_rms);
    for (uint32_t v = v_begin; v < v_end; ++v) {
        ov[v] = htp_op_mpy_sf(htp_op_mpy_sf(xv[v], vi), wv[v]);
    }
}

void htp_op_rmsnorm_1w_hvx(
    const float *x,
    const float *w,
    uint32_t n,
    float eps,
    float *out,
    htp_vec_u *scratch
) {
    HTP_ASSERT(x != NULL && w != NULL && out != NULL && scratch != NULL);
    HTP_ASSERT(n > 0u && (n % 32u) == 0u);
    const uint32_t nv = n / 32u;
    const float sq = htp_op_rmsnorm_sq_hvx(x, 0u, nv, scratch);
    const float inv = htp_rsqrtf_pure(sq / (float) n + eps);
    htp_op_rmsnorm_apply_hvx(x, w, 0u, nv, inv, out);
}

__attribute__((noinline))
static float htp_op_dot_vecs_hvx(
    const HVX_UVector *wv,
    const HVX_UVector *xv,
    uint32_t nv,
    htp_vec_u *scratch
) {
    HTP_ASSERT(wv != NULL && xv != NULL && nv > 0u && scratch != NULL);
    HTP_ASSERT((nv & 3u) == 0u || nv > 0u);
    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
    HVX_Vector a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
    uint32_t v = 0u;
    for (; v + 3u < nv; v += 4u) {
        a0 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(wv[v + 0u], xv[v + 0u]), a0)
        );
        a1 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(wv[v + 1u], xv[v + 1u]), a1)
        );
        a2 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(wv[v + 2u], xv[v + 2u]), a2)
        );
        a3 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(wv[v + 3u], xv[v + 3u]), a3)
        );
    }
    for (; v < nv; ++v) {
        a0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(wv[v], xv[v]), a0));
    }
    const HVX_Vector sum_sf = htp_op_add_sf(htp_op_add_sf(a0, a1), htp_op_add_sf(a2, a3));
    return htp_op_hsum_vec_f32(sum_sf, scratch);
}

__attribute__((noinline))
static void htp_op_dot4_vecs_hvx(
    const HVX_UVector *w0,
    const HVX_UVector *w1,
    const HVX_UVector *w2,
    const HVX_UVector *w3,
    const HVX_UVector *xv,
    uint32_t nv,
    htp_vec_u *scratch,
    float out4[4]
) {
    HTP_ASSERT(w0 != NULL && w1 != NULL && w2 != NULL && w3 != NULL);
    HTP_ASSERT(xv != NULL && nv > 0u && scratch != NULL && out4 != NULL);
    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
    HVX_Vector a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
    for (uint32_t v = 0u; v < nv; ++v) {
        const HVX_Vector x = xv[v];
        a0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w0[v], x), a0));
        a1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w1[v], x), a1));
        a2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w2[v], x), a2));
        a3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(w3[v], x), a3));
    }
    out4[0] = htp_op_hsum_vec_f32(a0, scratch);
    out4[1] = htp_op_hsum_vec_f32(a1, scratch);
    out4[2] = htp_op_hsum_vec_f32(a2, scratch);
    out4[3] = htp_op_hsum_vec_f32(a3, scratch);
}

static inline void htp_op_f32_eval_batch(
    const HVX_UVector *buf,
    const HVX_UVector *xv,
    uint32_t nv,
    uint32_t cnt,
    htp_vec_u *scratch,
    float *out
) {
    HTP_ASSERT(buf != NULL && xv != NULL && scratch != NULL && out != NULL);
    HTP_ASSERT(nv > 0u && cnt >= 1u && cnt <= 4u);
    if (cnt == 4u) {
        htp_op_dot4_vecs_hvx(buf, buf + nv, buf + 2u * nv, buf + 3u * nv, xv, nv, scratch, out);
        return;
    }
    for (uint32_t i = 0u; i < cnt; ++i) {
        out[i] = htp_op_dot_vecs_hvx(buf + i * nv, xv, nv, scratch);
    }
}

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
) {
    HTP_ASSERT(w_mat != NULL && x != NULL && out != NULL);
    HTP_ASSERT(wid < HTP_MAX_WORKERS && cols > 0u && (cols % 32u) == 0u);
    if (r_begin >= r_end) { return; }
    const uint32_t nv = cols / 32u, r_bytes = cols * 4u;
    const HVX_UVector *xv = (const HVX_UVector *) x;
    htp_prof_data_t *pf = (wid == 0u) ? g_htp_prof_w0 : NULL;
    if (st != NULL && use_udma != 0u && r_bytes <= 65536u) {
        uint32_t batch = 65536u / r_bytes, slot = 0u;
        batch = (batch > 4u) ? 4u : batch;
        const uint32_t b0 = (r_end - r_begin < batch) ? (r_end - r_begin) : batch;
        const uint64_t t0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
        htp_op_udma_copy_1d(wid, st->buf[0], w_mat + (uint64_t) r_begin * cols,
            b0 * r_bytes, use_bypass, 0u);
        htp_prof_add(pf, HTP_PROF_F32_UDMA_WAIT,
            HAP_perf_get_pcycles() - t0, (b0 * r_bytes) >> 10u);
        for (uint32_t r = r_begin; r < r_end; r += batch) {
            const uint32_t cur_b = (r_end - r < batch) ? (r_end - r) : batch;
            const uint32_t nr = r + cur_b;
            const uint32_t nb = (nr < r_end)
                ? (((r_end - nr) < batch) ? (r_end - nr) : batch) : 0u;
            if (nb != 0u) {
                htp_op_desc_t *d = &g_op_descs[wid][slot ^ 1u];
                htp_op_udma_fill0(d, NULL, st->buf[slot ^ 1u],
                    w_mat + (uint64_t) nr * cols, nb * r_bytes, use_bypass, 0u, 0u);
                htp_op_udma_kick_n(d, 1u);
            }
            const uint64_t td0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
            htp_op_f32_eval_batch((const HVX_UVector *) st->buf[slot], xv, nv,
                cur_b, &st->scratch[0], out + r);
            htp_prof_add(pf, HTP_PROF_F32_DOT_HVX, HAP_perf_get_pcycles() - td0, cur_b);
            if (nb != 0u) {
                const uint64_t tw0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
                htp_op_udma_wait();
                htp_prof_add(pf, HTP_PROF_F32_UDMA_WAIT,
                    HAP_perf_get_pcycles() - tw0, (nb * r_bytes) >> 10u);
                slot ^= 1u;
            }
        }
        return;
    }
    htp_vec_u tmp;
    htp_vec_u *sp = (st != NULL) ? &st->scratch[0] : &tmp;
    for (uint32_t r = r_begin; r < r_end; ++r) {
        out[r] = htp_op_dot_vecs_hvx((const HVX_UVector *) (w_mat + (uint64_t) r * cols),
            xv, nv, sp);
    }
}

__attribute__((noinline))
static void htp_op_gdn_conv4_core(
    const HVX_UVector *cwu,
    HVX_UVector *pv,
    HVX_UVector *h0p,
    HVX_UVector *h1p,
    HVX_UVector *h2p,
    HVX_UVector *h2_out,
    uint32_t v_begin,
    uint32_t v_cnt
) {
    HTP_ASSERT(cwu != NULL && pv != NULL && h0p != NULL && h1p != NULL);
    HTP_ASSERT(h2p != NULL && h2_out != NULL && v_cnt > 0u);
    for (uint32_t v = 0u; v < v_cnt; ++v) {
        const uint32_t pv_idx = v_begin + v;
        const HVX_VectorPair d01 = Q6_W_vdeal_VVR(cwu[4u * v + 1u], cwu[4u * v + 0u], -4);
        const HVX_VectorPair d23 = Q6_W_vdeal_VVR(cwu[4u * v + 3u], cwu[4u * v + 2u], -4);
        const HVX_VectorPair w02 = Q6_W_vdeal_VVR(Q6_V_lo_W(d23), Q6_V_lo_W(d01), -4);
        const HVX_VectorPair w13 = Q6_W_vdeal_VVR(Q6_V_hi_W(d23), Q6_V_hi_W(d01), -4);
        const HVX_Vector h0 = h0p[v], h1 = h1p[v], h2 = h2p[v], cx = pv[pv_idx];
        if (h2_out == h2p) {
            h0p[v] = h1;
            h1p[v] = h2;
        }
        h2_out[v] = cx;
        HVX_Vector a = htp_op_mpy_sf(cx, Q6_V_hi_W(w13));
        a = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(h0, Q6_V_lo_W(w02)), a)
        );
        a = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(h1, Q6_V_lo_W(w13)), a)
        );
        a = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(h2, Q6_V_hi_W(w02)), a)
        );
        pv[pv_idx] = htp_op_silu_vec(a);
    }
}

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
) {
    HTP_ASSERT(proj_buf != NULL && ch != NULL && cw != NULL && wid < HTP_MAX_WORKERS);
    HTP_ASSERT(conv_dim > 0u && (conv_dim % 32u) == 0u && kern >= 2u);
    if (v_begin >= v_end) { return; }
    const uint32_t v_cnt = v_end - v_begin;
    if (st != NULL && use_udma != 0u && kern == 4u && v_cnt <= 64u) {
        const uint32_t c_bytes = v_cnt * 128u;
        htp_op_desc_t *d = g_op_descs[wid];
        htp_op_udma_fill0(&d[0], &d[1], &st->buf[0][0], cw + v_begin * 128u,
            v_cnt * 512u, use_bypass, 0u, 0u);
        htp_op_udma_fill0(&d[1], &d[2], &st->buf[0][256], ch + v_begin * 32u,
            c_bytes, use_bypass, 0u, 0u);
        htp_op_udma_fill0(&d[2], &d[3], &st->buf[0][320], ch + conv_dim + v_begin * 32u,
            c_bytes, use_bypass, 0u, 0u);
        htp_op_udma_fill0(&d[3], NULL, &st->buf[0][384], ch + 2u * conv_dim + v_begin * 32u,
            c_bytes, use_bypass, 0u, 0u);
        htp_op_udma_kick_n(&d[0], 4u);
        htp_op_udma_wait();
        htp_op_gdn_conv4_core((const HVX_UVector *) &st->buf[0][0], (HVX_UVector *) proj_buf,
            (HVX_UVector *) &st->buf[0][256], (HVX_UVector *) &st->buf[0][320],
            (HVX_UVector *) &st->buf[0][384], (HVX_UVector *) &st->buf[0][448], v_begin, v_cnt);
        htp_op_udma_fill0(&d[0], &d[1], ch + v_begin * 32u, &st->buf[0][320],
            c_bytes, 0u, use_bypass, 0u);
        htp_op_udma_fill0(&d[1], &d[2], ch + conv_dim + v_begin * 32u, &st->buf[0][384],
            c_bytes, 0u, use_bypass, 0u);
        htp_op_udma_fill0(&d[2], NULL, ch + 2u * conv_dim + v_begin * 32u, &st->buf[0][448],
            c_bytes, 0u, use_bypass, 0u);
        htp_op_udma_kick_n(&d[0], 3u);
        htp_op_udma_wait();
        return;
    }
    if (kern == 4u) {
        htp_op_gdn_conv4_core((const HVX_UVector *) (cw + v_begin * 128u), (HVX_UVector *) proj_buf,
            (HVX_UVector *) (ch + v_begin * 32u), (HVX_UVector *) (ch + conv_dim + v_begin * 32u),
            (HVX_UVector *) (ch + 2u * conv_dim + v_begin * 32u),
            (HVX_UVector *) (ch + 2u * conv_dim + v_begin * 32u), v_begin, v_cnt);
        return;
    }
    const uint32_t taps = kern - 1u;
    for (uint32_t c = v_begin * 32u; c < v_end * 32u; ++c) {
        const float cur_x = proj_buf[c];
        float acc = cur_x * cw[c * kern + taps];
        for (uint32_t t = 0u; t < taps; ++t) { acc += ch[t * conv_dim + c] * cw[c * kern + t]; }
        for (uint32_t t = 0u; t + 1u < taps; ++t) {
            ch[t * conv_dim + c] = ch[(t + 1u) * conv_dim + c];
        }
        ch[(taps - 1u) * conv_dim + c] = cur_x;
        proj_buf[c] = htp_siluf_pure(acc);
    }
}

__attribute__((noinline))
static void htp_op_gdn_passes_4(
    htp_vec_u *s_buf,
    const uint32_t *kn_b,
    const uint32_t *qn_b,
    const HVX_UVector *vu,
    float decay,
    float beta,
    htp_vec_u *out_aux
) {
    HTP_ASSERT(s_buf != NULL && kn_b != NULL && qn_b != NULL);
    HTP_ASSERT(vu != NULL && out_aux != NULL && (((uintptr_t) s_buf) & 127u) == 0u);
    HVX_Vector *sv = (HVX_Vector *) s_buf;
    const HVX_Vector v_dec = htp_op_splat_f32(decay), v_beta = htp_op_splat_f32(beta);
    HVX_Vector vh0 = Q6_V_vzero(), vh1 = Q6_V_vzero(), vh2 = Q6_V_vzero(), vh3 = Q6_V_vzero();
    for (uint32_t i = 0u; i < 128u; ++i) {
        HVX_Vector *row = sv + i * 4u;
        const int32_t ki = (int32_t) kn_b[i];
        const HVX_Vector r0 = htp_op_mpy_sf(row[0], v_dec);
        const HVX_Vector r1 = htp_op_mpy_sf(row[1], v_dec);
        const HVX_Vector r2 = htp_op_mpy_sf(row[2], v_dec);
        const HVX_Vector r3 = htp_op_mpy_sf(row[3], v_dec);
        row[0] = r0; row[1] = r1; row[2] = r2; row[3] = r3;
        vh0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(r0, ki), vh0));
        vh1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(r1, ki), vh1));
        vh2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(r2, ki), vh2));
        vh3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(r3, ki), vh3));
    }
    const HVX_Vector d0 = htp_op_mpy_sf(v_beta, htp_op_sub_sf(vu[0], vh0));
    const HVX_Vector d1 = htp_op_mpy_sf(v_beta, htp_op_sub_sf(vu[1], vh1));
    const HVX_Vector d2 = htp_op_mpy_sf(v_beta, htp_op_sub_sf(vu[2], vh2));
    const HVX_Vector d3 = htp_op_mpy_sf(v_beta, htp_op_sub_sf(vu[3], vh3));
    HVX_Vector o0 = Q6_V_vzero(), o1 = Q6_V_vzero(), o2 = Q6_V_vzero(), o3 = Q6_V_vzero();
    for (uint32_t i = 0u; i < 128u; ++i) {
        HVX_Vector *row = sv + i * 4u;
        const int32_t ki = (int32_t) kn_b[i], qi = (int32_t) qn_b[i];
        const HVX_Vector r0 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(d0, ki), row[0])
        );
        const HVX_Vector r1 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(d1, ki), row[1])
        );
        const HVX_Vector r2 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(d2, ki), row[2])
        );
        const HVX_Vector r3 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(d3, ki), row[3])
        );
        row[0] = r0; row[1] = r1; row[2] = r2; row[3] = r3;
        o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(r0, qi), o0));
        o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(r1, qi), o1));
        o2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(r2, qi), o2));
        o3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(r3, qi), o3));
    }
    out_aux[0].v = o0;
    out_aux[1].v = o1;
    out_aux[2].v = o2;
    out_aux[3].v = o3;
}

__attribute__((noinline))
static void htp_op_gdn_passes_2(
    htp_vec_u *s_buf,
    const uint32_t *kn_b,
    const uint32_t *qn_b,
    const HVX_UVector *vu,
    float decay,
    float beta,
    htp_vec_u *out_aux
) {
    HTP_ASSERT(s_buf != NULL && kn_b != NULL && qn_b != NULL);
    HTP_ASSERT(vu != NULL && out_aux != NULL && (((uintptr_t) s_buf) & 127u) == 0u);
    HVX_Vector *sv = (HVX_Vector *) s_buf;
    const HVX_Vector v_dec = htp_op_splat_f32(decay), v_beta = htp_op_splat_f32(beta);
    HVX_Vector vh0 = Q6_V_vzero(), vh1 = Q6_V_vzero();
    for (uint32_t i = 0u; i < 64u; ++i) {
        HVX_Vector *row = sv + i * 2u;
        const int32_t ki = (int32_t) kn_b[i];
        const HVX_Vector r0 = htp_op_mpy_sf(row[0], v_dec);
        const HVX_Vector r1 = htp_op_mpy_sf(row[1], v_dec);
        row[0] = r0; row[1] = r1;
        vh0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(r0, ki), vh0));
        vh1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(r1, ki), vh1));
    }
    const HVX_Vector d0 = htp_op_mpy_sf(v_beta, htp_op_sub_sf(vu[0], vh0));
    const HVX_Vector d1 = htp_op_mpy_sf(v_beta, htp_op_sub_sf(vu[1], vh1));
    HVX_Vector o0 = Q6_V_vzero(), o1 = Q6_V_vzero();
    for (uint32_t i = 0u; i < 64u; ++i) {
        HVX_Vector *row = sv + i * 2u;
        const int32_t ki = (int32_t) kn_b[i], qi = (int32_t) qn_b[i];
        const HVX_Vector r0 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(d0, ki), row[0])
        );
        const HVX_Vector r1 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(d1, ki), row[1])
        );
        row[0] = r0; row[1] = r1;
        o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(r0, qi), o0));
        o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(r1, qi), o1));
    }
    out_aux[0].v = o0;
    out_aux[1].v = o1;
}

__attribute__((noinline))
static void htp_op_gdn_prep_qk_to(
    htp_worker_stage_t *st,
    const float *qh,
    const float *kh_p,
    uint32_t hd,
    float eps,
    uint32_t qk_dst[2][128]
) {
    HTP_ASSERT(st != NULL && qh != NULL && kh_p != NULL && qk_dst != NULL);
    HTP_ASSERT((hd == 64u || hd == 128u) && (((uintptr_t) qk_dst) & 127u) == 0u);
    const uint32_t nv = hd / 32u;
    const float iq = htp_rsqrtf_pure(htp_op_rmsnorm_sq_hvx(qh, 0u, nv, &st->scratch[0]) + eps) *
        htp_rsqrtf_pure((float) hd);
    const float ik = htp_rsqrtf_pure(htp_op_rmsnorm_sq_hvx(kh_p, 0u, nv, &st->scratch[0]) + eps);
    const HVX_UVector *qu = (const HVX_UVector *) qh;
    const HVX_UVector *ku = (const HVX_UVector *) kh_p;
    HVX_Vector *qv = (HVX_Vector *) qk_dst[0];
    HVX_Vector *kv = (HVX_Vector *) qk_dst[1];
    const HVX_Vector viq = htp_op_splat_f32(iq), vik = htp_op_splat_f32(ik);
    for (uint32_t v = 0u; v < nv; ++v) {
        qv[v] = htp_op_mpy_sf(qu[v], viq);
        kv[v] = htp_op_mpy_sf(ku[v], vik);
    }
}

__attribute__((noinline))
static void htp_op_gdn_prep_qk(
    uint32_t wid,
    htp_worker_stage_t *st,
    const float *qh,
    const float *kh_p,
    uint32_t nv,
    uint32_t hd,
    float eps
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && nv == hd / 32u);
    HTP_ASSERT(st != NULL && (hd == 64u || hd == 128u));
    htp_op_gdn_prep_qk_to(st, qh, kh_p, hd, eps, g_gdn_qk_l1[wid]);
}

__attribute__((noinline))
static void htp_op_gdn_out_norm_gate(
    htp_worker_stage_t *st,
    const float *onorm,
    const float *zh_p,
    float eps,
    uint32_t hd,
    uint32_t nv,
    uint32_t use_sigmoid,
    float *out_h
) {
    HTP_ASSERT(st != NULL && onorm != NULL && zh_p != NULL && out_h != NULL);
    HTP_ASSERT(nv > 0u && hd > 0u && use_sigmoid <= 1u);
    htp_op_gdn_out_norm_gate_row_hvx(st, (const float *) &st->aux[0],
        onorm, zh_p, eps, hd, use_sigmoid, out_h);
}

void htp_op_gdn_out_norm_gate_row_hvx(
    htp_worker_stage_t *st,
    const float *o_row,
    const float *onorm,
    const float *zh_p,
    float eps,
    uint32_t hd,
    uint32_t use_sigmoid,
    float *out_h
) {
    HTP_ASSERT(st != NULL && o_row != NULL && onorm != NULL && zh_p != NULL && out_h != NULL);
    HTP_ASSERT(hd > 0u && (hd % 32u) == 0u && use_sigmoid <= 1u);
    const uint32_t nv = hd / 32u;
    const float o2 = htp_op_rmsnorm_sq_hvx(o_row, 0u, nv, &st->scratch[0]);
    const float inv_o = htp_rsqrtf_pure(o2 / (float) hd + eps);
    htp_op_rmsnorm_apply_hvx(o_row, onorm, 0u, nv, inv_o, out_h);
    const HVX_UVector *zu = (const HVX_UVector *) zh_p;
    HVX_UVector *ou = (HVX_UVector *) out_h;
    for (uint32_t v = 0u; v < nv; ++v) {
        const HVX_Vector g = (use_sigmoid != 0u)
            ? htp_op_sigmoid_vec(zu[v]) : htp_op_silu_vec(zu[v]);
        ou[v] = htp_op_mpy_sf(ou[v], g);
    }
}

__attribute__((noinline))
static void htp_op_gdn_copy_vecs(
    float *__restrict__ dst,
    const float *__restrict__ src,
    uint32_t nvecs
) {
    HTP_ASSERT(dst != NULL && src != NULL);
    HTP_ASSERT(nvecs > 0u && nvecs <= 512u);
    HVX_UVector *du = (HVX_UVector *) dst;
    const HVX_UVector *su = (const HVX_UVector *) src;
    for (uint32_t i = 0u; i < nvecs; ++i) { du[i] = su[i]; }
}

static inline void htp_op_gdn_decay_beta(
    const htp_gdn_range_args_t *a,
    uint32_t h,
    float *dec_out,
    float *bet_out
) {
    HTP_ASSERT(a != NULL && dec_out != NULL && bet_out != NULL);
    HTP_ASSERT(h < a->vh_tot);
    *dec_out = htp_expf_pure(
        -htp_expf_pure(a->alog[h]) * htp_softplusf_pure(a->ab_buf[h] + a->dtb[h])
    );
    *bet_out = htp_sigmoidf_pure(a->ab_buf[a->vh_tot + h]);
}

static inline void htp_op_gdn_head_step(
    uint32_t wid,
    htp_worker_stage_t *st,
    const htp_gdn_range_args_t *a,
    uint32_t slot,
    uint32_t h,
    float dec,
    float bet,
    htp_prof_data_t *pf
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && st != NULL && a != NULL && slot < 2u && h < a->vh_tot);
    HTP_ASSERT(a->hd == 64u || a->hd == 128u);
    const HVX_UVector *vu = (const HVX_UVector *) (a->vh_base + (uint64_t) h * a->hd);
    const uint32_t *kn_l1 = g_gdn_qk_l1[wid][1];
    const uint32_t *qn_l1 = g_gdn_qk_l1[wid][0];
    const uint64_t tc0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    if (a->hd == 128u) {
        htp_op_gdn_passes_4(st->buf[slot], kn_l1, qn_l1, vu, dec, bet, &st->aux[0]);
    } else {
        htp_op_gdn_passes_2(st->buf[slot], kn_l1, qn_l1, vu, dec, bet, &st->aux[0]);
    }
    htp_prof_add(pf, HTP_PROF_GDN_COMPUTE, HAP_perf_get_pcycles() - tc0, 1u);
}

__attribute__((noinline))
static void htp_op_gdn_vh_range_direct(
    uint32_t wid,
    htp_worker_stage_t *st,
    const htp_gdn_range_args_t *a,
    htp_prof_data_t *pf
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && st != NULL && a != NULL && a->h_begin < a->h_end);
    HTP_ASSERT(a->kh_tot > 0u && (a->hd == 64u || a->hd == 128u));
    const uint32_t g_ratio = a->vh_tot / a->kh_tot, hd = a->hd, nv = hd / 32u, s_vecs = hd * nv;
    const uint32_t s_elts = hd * hd;
    uint32_t cached_kh = 0xFFFFFFFFu;
    for (uint32_t h = a->h_begin; h < a->h_end; ++h) {
        const uint32_t kh = h / g_ratio;
        float *s_ddr = a->s_base + (uint64_t) h * s_elts;
        float dec = 0.0f, bet = 0.0f;
        htp_op_gdn_copy_vecs((float *) st->buf[0], s_ddr, s_vecs);
        const uint64_t tq0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
        if (kh != cached_kh) {
            htp_op_gdn_prep_qk(wid, st, a->qh_base + kh * hd, a->kh_base + kh * hd,
                nv, hd, a->eps);
            cached_kh = kh;
        }
        htp_op_gdn_decay_beta(a, h, &dec, &bet);
        htp_prof_add(pf, HTP_PROF_GDN_POST, HAP_perf_get_pcycles() - tq0, 1u);
        htp_op_gdn_head_step(wid, st, a, 0u, h, dec, bet, pf);
        htp_op_gdn_copy_vecs(s_ddr, (const float *) st->buf[0], s_vecs);
        const uint64_t tp0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
        htp_op_gdn_out_norm_gate(st, a->onorm, a->zh_base + h * hd, a->eps, hd, nv,
            a->use_sigmoid_gate, a->out_base + h * hd);
        htp_prof_add(pf, HTP_PROF_GDN_POST, HAP_perf_get_pcycles() - tp0, 1u);
    }
}

static inline void htp_op_gdn_bg_udma(
    uint32_t wid,
    htp_worker_stage_t *st,
    const htp_gdn_range_args_t *a,
    uint32_t os,
    uint32_t h,
    uint32_t has_next,
    uint32_t has_prev,
    uint32_t s_elts,
    uint32_t s_bytes
) {
    HTP_ASSERT(st != NULL && a != NULL && os < 2u && wid < HTP_MAX_WORKERS);
    HTP_ASSERT(has_next <= 1u && has_prev <= 1u);
    HTP_ASSERT(s_elts > 0u && s_bytes > 0u);
    htp_op_desc_t *d = g_op_descs[wid];
    const uint32_t bp = a->use_bypass;
    if (has_next != 0u && has_prev != 0u) {
        htp_op_udma_fill0(&d[0], &d[1], a->s_base + (uint64_t) (h - 1u) * s_elts,
            st->buf[os], s_bytes, 0u, bp, 1u);
        htp_op_udma_fill0(&d[1], NULL, st->buf[os], a->s_base + (uint64_t) (h + 1u) * s_elts,
            s_bytes, bp, 0u, 1u);
        htp_op_udma_kick_n(&d[0], 2u);
    } else if (has_next != 0u) {
        htp_op_udma_fill0(&d[0], NULL, st->buf[os], a->s_base + (uint64_t) (h + 1u) * s_elts,
            s_bytes, bp, 0u, 0u);
        htp_op_udma_kick_n(&d[0], 1u);
    } else if (has_prev != 0u) {
        htp_op_udma_fill0(&d[0], NULL, a->s_base + (uint64_t) (h - 1u) * s_elts,
            st->buf[os], s_bytes, 0u, bp, 0u);
        htp_op_udma_kick_n(&d[0], 1u);
    }
}

void htp_op_gdn_vh_range_hvx(
    uint32_t wid,
    htp_worker_stage_t *st,
    const htp_gdn_range_args_t *a
) {
    HTP_ASSERT(st != NULL && a != NULL && wid < HTP_MAX_WORKERS);
    HTP_ASSERT(a->kh_tot > 0u && a->vh_tot >= a->kh_tot && (a->hd == 64u || a->hd == 128u));
    HTP_ASSERT(a->use_bypass <= 1u);
    if (a->h_begin >= a->h_end) { return; }
    htp_prof_data_t *pf = (wid == 0u) ? g_htp_prof_w0 : NULL;
    if (a->use_udma == 0u) {
        htp_op_gdn_vh_range_direct(wid, st, a, pf);
        return;
    }
    const uint32_t g_ratio = a->vh_tot / a->kh_tot, hd = a->hd, nv = hd / 32u;
    const uint32_t s_elts = hd * hd, s_bytes = s_elts * 4u, bp = a->use_bypass;
    htp_op_desc_t *d = g_op_descs[wid];
    uint32_t slot = 0u;
    float dec = 0.0f, bet = 0.0f;
    htp_op_udma_fill0(&d[0], NULL, st->buf[0], a->s_base + (uint64_t) a->h_begin * s_elts,
        s_bytes, bp, 0u, 0u);
    htp_op_udma_kick_n(&d[0], 1u);
    const uint64_t tq0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    uint32_t cached_kh = a->h_begin / g_ratio;
    htp_op_gdn_prep_qk(wid, st, a->qh_base + cached_kh * hd, a->kh_base + cached_kh * hd,
        nv, hd, a->eps);
    htp_op_gdn_decay_beta(a, a->h_begin, &dec, &bet);
    htp_prof_add(pf, HTP_PROF_GDN_POST, HAP_perf_get_pcycles() - tq0, 1u);
    const uint64_t tr0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    htp_op_udma_wait();
    htp_prof_add(pf, HTP_PROF_GDN_UDMA_RD, HAP_perf_get_pcycles() - tr0, s_bytes >> 10u);
    for (uint32_t h = a->h_begin; h < a->h_end; ++h) {
        const uint32_t os = slot ^ 1u, has_next = (h + 1u < a->h_end) ? 1u : 0u;
        const uint32_t has_prev = (h > a->h_begin) ? 1u : 0u;
        htp_op_gdn_bg_udma(wid, st, a, os, h, has_next, has_prev, s_elts, s_bytes);
        htp_op_gdn_head_step(wid, st, a, slot, h, dec, bet, pf);
        if (has_next == 0u) {
            if (has_prev != 0u) {
                const uint64_t twp = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
                htp_op_udma_wait();
                htp_prof_add(pf, HTP_PROF_GDN_UDMA_WR,
                    HAP_perf_get_pcycles() - twp, s_bytes >> 10u);
            }
            htp_op_udma_fill0(&d[0], NULL, a->s_base + (uint64_t) h * s_elts,
                st->buf[slot], s_bytes, 0u, bp, 0u);
            htp_op_udma_kick_n(&d[0], 1u);
        }
        const uint64_t tp0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
        htp_op_gdn_out_norm_gate(st, a->onorm, a->zh_base + h * hd, a->eps, hd, nv,
            a->use_sigmoid_gate, a->out_base + h * hd);
        if (has_next != 0u) {
            const uint32_t khn = (h + 1u) / g_ratio;
            if (khn != cached_kh) {
                htp_op_gdn_prep_qk(wid, st, a->qh_base + khn * hd, a->kh_base + khn * hd,
                    nv, hd, a->eps);
                cached_kh = khn;
            }
            htp_op_gdn_decay_beta(a, h + 1u, &dec, &bet);
        }
        htp_prof_add(pf, HTP_PROF_GDN_POST, HAP_perf_get_pcycles() - tp0, 1u);
        const uint64_t tw0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
        htp_op_udma_wait();
        htp_prof_add(pf, (has_next != 0u) ? HTP_PROF_GDN_UDMA_RD : HTP_PROF_GDN_UDMA_WR,
            HAP_perf_get_pcycles() - tw0, s_bytes >> 10u);
        if (has_next != 0u) { slot = os; }
    }
}

void htp_op_qsa_prep_q_hvx(
    float *qh,
    const float *qn,
    const float *rcos,
    const float *rsin,
    uint32_t hd,
    float eps,
    htp_vec_u *scratch
) {
    HTP_ASSERT(qh != NULL && qn != NULL && rcos != NULL && rsin != NULL);
    HTP_ASSERT(scratch != NULL && (hd % 64u) == 0u);
    htp_op_rmsnorm_1w_hvx(qh, qn, hd, eps, qh, scratch);
    const uint32_t half_v = (hd / 2u) / 32u;
    HVX_UVector *qv = (HVX_UVector *) qh;
    const HVX_UVector *cv = (const HVX_UVector *) rcos;
    const HVX_UVector *sv = (const HVX_UVector *) rsin;
    for (uint32_t v = 0u; v < half_v; ++v) {
        const HVX_Vector x0 = qv[v], x1 = qv[v + half_v], c = cv[v], s = sv[v];
        qv[v] = htp_op_sub_sf(htp_op_mpy_sf(x0, c), htp_op_mpy_sf(x1, s));
        qv[v + half_v] = htp_op_add_sf(htp_op_mpy_sf(x0, s), htp_op_mpy_sf(x1, c));
    }
}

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
) {
    HTP_ASSERT(kp != NULL && vp != NULL && kn != NULL && k_dst != NULL && v_dst != NULL);
    HTP_ASSERT(scratch != NULL && (hd % 64u) == 0u);
    htp_op_qsa_prep_q_hvx(kp, kn, rcos, rsin, hd, eps, scratch);
    const uint32_t half_v = (hd / 2u) / 32u;
    const HVX_UVector *kpu = (const HVX_UVector *) kp;
    const HVX_UVector *vpu = (const HVX_UVector *) vp;
    HVX_UVector *kdu = (HVX_UVector *) k_dst;
    HVX_UVector *vdu = (HVX_UVector *) v_dst;
    for (uint32_t p = 0u; p < half_v; ++p) {
        kdu[p] = htp_op_f32pair_to_f16(kpu[2u * p + 0u], kpu[2u * p + 1u]);
        vdu[p] = htp_op_f32pair_to_f16(vpu[2u * p + 0u], vpu[2u * p + 1u]);
    }
}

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
) {
    HTP_ASSERT(qh != NULL && gh != NULL && kc != NULL && vc != NULL);
    HTP_ASSERT(st != NULL && out_h != NULL && (hd % 64u) == 0u && hd <= 256u);
    const uint32_t nv = hd / 32u, half_v = nv / 2u;
    const HVX_UVector *qu = (const HVX_UVector *) qh;
    const HVX_Vector z = Q6_V_vzero();
    for (uint32_t v = 0u; v < nv; ++v) { st->buf[0][v].v = z; st->buf[0][8u + v].v = qu[v]; }
    float m_max = -1e30f, d_sum = 0.0f;
    for (uint32_t t = 0u; t <= cur_pos; ++t) {
        const uint64_t off = (uint64_t) t * kv_dim + kvh * hd;
        const HVX_UVector *ku = (const HVX_UVector *) (kc + off);
        const HVX_UVector *vu = (const HVX_UVector *) (vc + off);
        HVX_Vector dot = z;
        for (uint32_t p = 0u; p < half_v; ++p) {
            const HVX_VectorPair ek = htp_op_f16_to_f32pair(ku[p]);
            dot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(st->buf[0][8u + 2u * p].v, Q6_V_lo_W(ek)), dot
            ));
            dot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(st->buf[0][9u + 2u * p].v, Q6_V_hi_W(ek)), dot
            ));
        }
        const float sc = htp_op_hsum_vec_f32(dot, &st->scratch[0]) * scale;
        const float new_m = (sc > m_max) ? sc : m_max;
        const float alpha = (t == 0u) ? 0.0f : htp_expf_pure(m_max - new_m);
        const float pv = htp_expf_pure(sc - new_m);
        d_sum = d_sum * alpha + pv;
        m_max = new_m;
        const HVX_Vector va = htp_op_splat_f32(alpha), vp = htp_op_splat_f32(pv);
        for (uint32_t p = 0u; p < half_v; ++p) {
            const HVX_VectorPair ev = htp_op_f16_to_f32pair(vu[p]);
            const HVX_Vector a0 = st->buf[0][2u * p + 0u].v, a1 = st->buf[0][2u * p + 1u].v;
            st->buf[0][2u * p + 0u].v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(ev), vp), htp_op_mpy_sf(a0, va)
            ));
            st->buf[0][2u * p + 1u].v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(ev), vp), htp_op_mpy_sf(a1, va)
            ));
        }
    }
    const HVX_Vector vinv = htp_op_splat_f32((d_sum > 0.0f) ? (1.0f / d_sum) : 0.0f);
    const HVX_UVector *gu = (const HVX_UVector *) gh;
    HVX_UVector *ou = (HVX_UVector *) out_h;
    for (uint32_t v = 0u; v < nv; ++v) {
        ou[v] = htp_op_mpy_sf(htp_op_mpy_sf(st->buf[0][v].v, vinv), htp_op_sigmoid_vec(gu[v]));
    }
}

void htp_op_silu_mul_hvx(
    float *gate_inout,
    const float *up,
    uint32_t v_begin,
    uint32_t v_end
) {
    HTP_ASSERT(gate_inout != NULL && up != NULL);
    HTP_ASSERT(v_begin <= v_end);
    HVX_UVector *gv = (HVX_UVector *) gate_inout;
    const HVX_UVector *uv = (const HVX_UVector *) up;
    uint32_t v = v_begin;
    for (; v + 1u < v_end; v += 2u) {
        if (v + 5u < v_end) {
            Q6_dcfetch_A((void *) &gv[v + 4u]);
            Q6_dcfetch_A((void *) ((uintptr_t) &gv[v + 4u] + 128u));
            Q6_dcfetch_A((void *) &uv[v + 4u]);
            Q6_dcfetch_A((void *) ((uintptr_t) &uv[v + 4u] + 128u));
        }
        const HVX_VectorPair sv = htp_op_silu_vec_x2(gv[v], gv[v + 1u]);
        gv[v + 0u] = htp_op_mpy_sf(Q6_V_lo_W(sv), uv[v + 0u]);
        gv[v + 1u] = htp_op_mpy_sf(Q6_V_hi_W(sv), uv[v + 1u]);
    }
    if (v < v_end) {
        gv[v] = htp_op_mpy_sf(htp_op_silu_vec(gv[v]), uv[v]);
    }
}

void htp_op_vec_add_hvx(
    float *dst,
    const float *src,
    uint32_t v_begin,
    uint32_t v_end
) {
    HTP_ASSERT(dst != NULL && src != NULL);
    HTP_ASSERT(v_begin <= v_end);
    HVX_UVector *dv = (HVX_UVector *) dst;
    const HVX_UVector *sv = (const HVX_UVector *) src;
    for (uint32_t v = v_begin; v < v_end; ++v) {
        dv[v] = htp_op_add_sf(dv[v], sv[v]);
    }
}

float htp_op_vec_add_sq_hvx(
    float *dst,
    const float *src,
    uint32_t v_begin,
    uint32_t v_end,
    htp_vec_u *scratch
) {
    HTP_ASSERT(dst != NULL && src != NULL && scratch != NULL);
    HTP_ASSERT(v_begin <= v_end && (((uintptr_t) scratch) & 127u) == 0u);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HVX_UVector *dv = (HVX_UVector *) dst;
    const HVX_UVector *sv = (const HVX_UVector *) src;
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t v = v_begin; v < v_end; ++v) {
        const HVX_Vector d = htp_op_add_sf(dv[v], sv[v]);
        dv[v] = d;
        acc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(d, d), acc));
    }
    return htp_op_hsum_vec_f32(acc, scratch);
}

float htp_op_moe_reduce_sq_hvx(
    float *x_cur,
    const float *shared_out,
    const float *const *parts,
    uint32_t num_parts,
    uint32_t v_begin,
    uint32_t v_end,
    htp_vec_u *scratch
) {
    HTP_ASSERT(x_cur != NULL && shared_out != NULL && parts != NULL);
    HTP_ASSERT(scratch != NULL && num_parts >= 1u && num_parts <= HTP_MAX_WORKERS);
    HTP_ASSERT(v_begin <= v_end && (((uintptr_t) scratch) & 127u) == 0u);
    HVX_UVector *xv = (HVX_UVector *) x_cur;
    const HVX_UVector *sv = (const HVX_UVector *) shared_out;
    HVX_Vector sq = Q6_V_vzero();
    for (uint32_t v = v_begin; v < v_end; ++v) {
        HVX_Vector acc = htp_op_add_sf(xv[v], sv[v]);
        for (uint32_t p = 0u; p < num_parts; ++p) {
            const HVX_UVector *pv = (const HVX_UVector *) parts[p];
            acc = htp_op_add_sf(acc, pv[v]);
        }
        xv[v] = acc;
        sq = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(acc, acc), sq));
    }
    return htp_op_hsum_vec_f32(sq, scratch);
}

void htp_op_axpy_hvx(
    float *dst,
    const float *src,
    float alpha,
    uint32_t v_begin,
    uint32_t v_end
) {
    HTP_ASSERT(dst != NULL && src != NULL);
    HTP_ASSERT(v_begin <= v_end);
    HVX_UVector *dv = (HVX_UVector *) dst;
    const HVX_UVector *sv = (const HVX_UVector *) src;
    const HVX_Vector va = htp_op_splat_f32(alpha);
    for (uint32_t v = v_begin; v < v_end; ++v) {
        dv[v] = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(va, sv[v]), dv[v])
        );
    }
}

void htp_op_zero_vecs_hvx(float *dst, uint32_t v_begin, uint32_t v_end) {
    HTP_ASSERT(dst != NULL && v_begin <= v_end);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HVX_UVector *dv = (HVX_UVector *) dst;
    const HVX_Vector z = Q6_V_vzero();
    for (uint32_t v = v_begin; v < v_end; ++v) { dv[v] = z; }
}

static const htp_vec_u g_op_lane_idx = {.w = {
    0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u,
    16u, 17u, 18u, 19u, 20u, 21u, 22u, 23u, 24u, 25u, 26u, 27u, 28u, 29u, 30u, 31u
}};

void htp_op_argmax_range_hvx(
    const float *vals,
    uint32_t v_begin,
    uint32_t v_end,
    uint32_t base_row,
    htp_vec_u scratch[2],
    float *val_out,
    uint32_t *idx_out
) {
    HTP_ASSERT(vals != NULL && scratch != NULL && val_out != NULL && idx_out != NULL);
    HTP_ASSERT(v_begin < v_end && (((uintptr_t) scratch) & 127u) == 0u);
    const HVX_UVector *vv = (const HVX_UVector *) vals;
    const HVX_Vector step32 = Q6_V_vsplat_R(32);
    HVX_Vector cur_i = Q6_Vw_vadd_VwVw(
        Q6_V_vsplat_R((int32_t) (base_row + v_begin * 32u)), g_op_lane_idx.v
    );
    HVX_Vector best_v = vv[v_begin];
    HVX_Vector best_i = cur_i;
    for (uint32_t v = v_begin + 1u; v < v_end; ++v) {
        cur_i = Q6_Vw_vadd_VwVw(cur_i, step32);
        const HVX_Vector x = vv[v];
        const HVX_VectorPred gt = Q6_Q_vcmp_gt_VsfVsf(x, best_v);
        best_v = Q6_V_vmux_QVV(gt, x, best_v);
        best_i = Q6_V_vmux_QVV(gt, cur_i, best_i);
    }
    scratch[0].v = best_v;
    scratch[1].v = best_i;
    __asm__ volatile("" ::: "memory");
    float bv = scratch[0].f[0];
    uint32_t bi = scratch[1].w[0];
    for (uint32_t j = 1u; j < 32u; ++j) {
        const float fv = scratch[0].f[j];
        const uint32_t fi = scratch[1].w[j];
        if (fv > bv || (fv == bv && fi < bi)) {
            bv = fv;
            bi = fi;
        }
    }
    *val_out = bv;
    *idx_out = bi;
}

void htp_op_f32_to_f16_hvx(
    const float *src,
    uint16_t *dst,
    uint32_t v64_begin,
    uint32_t v64_end
) {
    HTP_ASSERT(src != NULL && dst != NULL && v64_begin <= v64_end);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    const HVX_UVector *su = (const HVX_UVector *) src;
    HVX_UVector *du = (HVX_UVector *) dst;
    for (uint32_t b = v64_begin; b < v64_end; ++b) {
        du[b] = htp_op_f32pair_to_f16(su[2u * b + 0u], su[2u * b + 1u]);
    }
}

__attribute__((noinline))
static float htp_op_dot1_f16_hvx(
    const HVX_UVector *wv,
    const HVX_UVector *xv,
    uint32_t nh,
    htp_vec_u *scratch
) {
    HTP_ASSERT(wv != NULL && xv != NULL && nh > 0u && scratch != NULL);
    HTP_ASSERT(sizeof(HVX_VectorPair) == 256u);
    HVX_Vector al = Q6_V_vzero(), ah = Q6_V_vzero();
    for (uint32_t v = 0u; v < nh; ++v) {
        const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(wv[v], xv[v]);
        al = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(p), al));
        ah = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(p), ah));
    }
    return htp_op_hsum_vec_f32(htp_op_add_sf(al, ah), scratch);
}

static inline void htp_op_hsum4_f32_hvx(
    HVX_Vector a0,
    HVX_Vector a1,
    HVX_Vector a2,
    HVX_Vector a3,
    float out4[4]
) {
    HTP_ASSERT(out4 != NULL && sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(HTP_EXL3_INV_SQRT128 > 0.0f);
    static const int32_t shifts[5] = {64, 32, 16, 8, 4};
    for (uint32_t s = 0u; s < 5u; ++s) {
        const int32_t sh = shifts[s];
        a0 = htp_op_add_sf(a0, Q6_V_vror_VR(a0, sh));
        a1 = htp_op_add_sf(a1, Q6_V_vror_VR(a1, sh));
        a2 = htp_op_add_sf(a2, Q6_V_vror_VR(a2, sh));
        a3 = htp_op_add_sf(a3, Q6_V_vror_VR(a3, sh));
    }
    out4[0] = htp_f32_from_bits((uint32_t) Q6_R_vextract_VR(a0, 0));
    out4[1] = htp_f32_from_bits((uint32_t) Q6_R_vextract_VR(a1, 0));
    out4[2] = htp_f32_from_bits((uint32_t) Q6_R_vextract_VR(a2, 0));
    out4[3] = htp_f32_from_bits((uint32_t) Q6_R_vextract_VR(a3, 0));
}

__attribute__((noinline))
static void htp_op_dot4_f16_hvx(
    const HVX_UVector *w0,
    const HVX_UVector *w1,
    const HVX_UVector *w2,
    const HVX_UVector *w3,
    const HVX_UVector *xv,
    uint32_t nh,
    htp_vec_u *scratch,
    float out4[4]
) {
    HTP_ASSERT(w0 != NULL && w1 != NULL && w2 != NULL && w3 != NULL);
    HTP_ASSERT(xv != NULL && nh > 0u && scratch != NULL && out4 != NULL);
    (void) scratch;
    HVX_Vector a0l = Q6_V_vzero(), a0h = Q6_V_vzero();
    HVX_Vector a1l = Q6_V_vzero(), a1h = Q6_V_vzero();
    HVX_Vector a2l = Q6_V_vzero(), a2h = Q6_V_vzero();
    HVX_Vector a3l = Q6_V_vzero(), a3h = Q6_V_vzero();
    for (uint32_t v = 0u; v < nh; ++v) {
        const HVX_Vector x = xv[v];
        const HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(w0[v], x);
        a0l = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(p0), a0l));
        a0h = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(p0), a0h));
        const HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(w1[v], x);
        a1l = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(p1), a1l));
        a1h = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(p1), a1h));
        const HVX_VectorPair p2 = Q6_Wqf32_vmpy_VhfVhf(w2[v], x);
        a2l = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(p2), a2l));
        a2h = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(p2), a2h));
        const HVX_VectorPair p3 = Q6_Wqf32_vmpy_VhfVhf(w3[v], x);
        a3l = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(p3), a3l));
        a3h = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(p3), a3h));
    }
    htp_op_hsum4_f32_hvx(htp_op_add_sf(a0l, a0h), htp_op_add_sf(a1l, a1h),
        htp_op_add_sf(a2l, a2h), htp_op_add_sf(a3l, a3h), out4);
}

__attribute__((noinline))
static void htp_op_f16_eval_k256_batch(
    const HVX_UVector *buf,
    const HVX_UVector *xv,
    uint32_t cnt,
    htp_vec_u *scratch,
    float *out
) {
    HTP_ASSERT(buf != NULL && xv != NULL && scratch != NULL && out != NULL);
    HTP_ASSERT(cnt > 0u && cnt <= 128u);
    __attribute__((aligned(128))) float tmp[128];
    const HVX_Vector x0 = xv[0], x1 = xv[1], x2 = xv[2], x3 = xv[3];
    uint32_t i = 0u;
    for (; i + 3u < cnt; i += 4u) {
        const HVX_UVector *w0 = buf + i * 4u, *w1 = w0 + 4u, *w2 = w0 + 8u, *w3 = w0 + 12u;
        const HVX_VectorPair p00 = Q6_Wqf32_vmpy_VhfVhf(w0[0], x0);
        const HVX_VectorPair p10 = Q6_Wqf32_vmpy_VhfVhf(w1[0], x0);
        const HVX_VectorPair p20 = Q6_Wqf32_vmpy_VhfVhf(w2[0], x0);
        const HVX_VectorPair p30 = Q6_Wqf32_vmpy_VhfVhf(w3[0], x0);
        HVX_Vector a0 = htp_op_add_sf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p00)),
            Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p00)));
        HVX_Vector a1 = htp_op_add_sf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p10)),
            Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p10)));
        HVX_Vector a2 = htp_op_add_sf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p20)),
            Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p20)));
        HVX_Vector a3 = htp_op_add_sf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p30)),
            Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p30)));
        for (uint32_t v = 1u; v < 4u; ++v) {
            const HVX_Vector xv_k = (v == 1u) ? x1 : ((v == 2u) ? x2 : x3);
            const HVX_VectorPair q0 = Q6_Wqf32_vmpy_VhfVhf(w0[v], xv_k);
            a0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(q0), a0));
            a0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(q0), a0));
            const HVX_VectorPair q1 = Q6_Wqf32_vmpy_VhfVhf(w1[v], xv_k);
            a1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(q1), a1));
            a1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(q1), a1));
            const HVX_VectorPair q2 = Q6_Wqf32_vmpy_VhfVhf(w2[v], xv_k);
            a2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(q2), a2));
            a2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(q2), a2));
            const HVX_VectorPair q3 = Q6_Wqf32_vmpy_VhfVhf(w3[v], xv_k);
            a3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(q3), a3));
            a3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(q3), a3));
        }
        htp_op_hsum4_f32_hvx(a0, a1, a2, a3, tmp + i);
    }
    for (; i < cnt; ++i) { tmp[i] = htp_op_dot1_f16_hvx(buf + i * 4u, xv, 4u, scratch); }
    HVX_UVector *ou = (HVX_UVector *) out;
    const HVX_UVector *tu = (const HVX_UVector *) tmp;
    const uint32_t nv = cnt / 32u;
    for (uint32_t v = 0u; v < nv; ++v) { ou[v] = tu[v]; }
    for (uint32_t j = nv * 32u; j < cnt; ++j) { out[j] = tmp[j]; }
}

static inline void htp_op_f16_eval_batch(
    const HVX_UVector *buf,
    const HVX_UVector *xv,
    uint32_t nh,
    uint32_t cnt,
    htp_vec_u *scratch,
    float *out
) {
    HTP_ASSERT(buf != NULL && xv != NULL && scratch != NULL && out != NULL);
    HTP_ASSERT(nh > 0u && cnt > 0u);
    if (nh == 4u && cnt <= 128u) {
        htp_op_f16_eval_k256_batch(buf, xv, cnt, scratch, out);
        return;
    }
    uint32_t i = 0u;
    for (; i + 3u < cnt; i += 4u) {
        htp_op_dot4_f16_hvx(buf + i * nh, buf + (i + 1u) * nh,
            buf + (i + 2u) * nh, buf + (i + 3u) * nh, xv, nh, scratch, out + i);
    }
    for (; i < cnt; ++i) {
        out[i] = htp_op_dot1_f16_hvx(buf + i * nh, xv, nh, scratch);
    }
}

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
) {
    HTP_ASSERT(w_mat != NULL && x_f16 != NULL && out != NULL);
    HTP_ASSERT(wid < HTP_MAX_WORKERS && cols > 0u && (cols % 64u) == 0u);
    if (r_begin >= r_end) { return; }
    const uint32_t nh = cols / 64u, r_bytes = cols * 2u;
    const HVX_UVector *xv = (const HVX_UVector *) x_f16;
    if (st != NULL && use_udma != 0u && r_bytes <= 65536u) {
        uint32_t batch = 65536u / r_bytes, slot = 0u;
        batch = (batch > 128u) ? 128u : batch;
        const uint32_t b0 = (r_end - r_begin < batch) ? (r_end - r_begin) : batch;
        htp_op_udma_copy_1d(wid, st->buf[0], w_mat + (uint64_t) r_begin * cols,
            b0 * r_bytes, use_bypass, 0u);
        for (uint32_t r = r_begin; r < r_end; r += batch) {
            const uint32_t cur_b = (r_end - r < batch) ? (r_end - r) : batch;
            const uint32_t nr = r + cur_b;
            const uint32_t nb = (nr < r_end)
                ? (((r_end - nr) < batch) ? (r_end - nr) : batch) : 0u;
            if (nb != 0u) {
                htp_op_desc_t *d = &g_op_descs[wid][slot ^ 1u];
                htp_op_udma_fill0(d, NULL, st->buf[slot ^ 1u],
                    w_mat + (uint64_t) nr * cols, nb * r_bytes, use_bypass, 0u, 0u);
                htp_op_udma_kick_n(d, 1u);
            }
            htp_op_f16_eval_batch((const HVX_UVector *) st->buf[slot], xv, nh,
                cur_b, &st->scratch[0], out + r);
            if (nb != 0u) {
                htp_op_udma_wait();
                slot ^= 1u;
            }
        }
        return;
    }
    htp_vec_u tmp;
    htp_vec_u *sp = (st != NULL) ? &st->scratch[0] : &tmp;
    for (uint32_t r = r_begin; r < r_end; ++r) {
        out[r] = htp_op_dot1_f16_hvx((const HVX_UVector *) (w_mat + (uint64_t) r * cols),
            xv, nh, sp);
    }
}

static inline void htp_op_hc_apply_rmsnorm_core(
    float *x_stream,
    const float *pending_y,
    float post_s,
    const float *nw,
    uint32_t h,
    float eps,
    float *normed_out,
    htp_vec_u *scratch
) {
    HTP_ASSERT(x_stream != NULL && nw != NULL && normed_out != NULL && scratch != NULL);
    HTP_ASSERT(h > 0u && (h % 64u) == 0u);
    const uint32_t nv = h / 32u;
    float sq = 0.0f;
    if (pending_y != NULL) {
        HVX_UVector *xu = (HVX_UVector *) x_stream;
        const HVX_UVector *yu = (const HVX_UVector *) pending_y;
        const HVX_Vector vp = htp_op_splat_f32(post_s);
        HVX_Vector acc = Q6_V_vzero();
        for (uint32_t v = 0u; v < nv; ++v) {
            const HVX_Vector up = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vp, yu[v]), xu[v])
            );
            xu[v] = up;
            acc = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(up, up), acc)
            );
        }
        sq = htp_op_hsum_vec_f32(acc, scratch);
    } else {
        sq = htp_op_rmsnorm_sq_hvx(x_stream, 0u, nv, scratch);
    }
    const float inv = htp_rsqrtf_pure(sq / (float) h + eps);
    htp_op_rmsnorm_apply_hvx(x_stream, nw, 0u, nv, inv, normed_out);
}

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
) {
    HTP_ASSERT(x_stream != NULL && nw != NULL && normed_out != NULL && scratch != NULL);
    HTP_ASSERT(h > 0u && (h % 64u) == 0u);
    htp_op_hc_apply_rmsnorm_core(x_stream, pending_y, post_s, nw, h, eps, normed_out, scratch);
    if (f16_out != NULL) { htp_op_f32_to_f16_hvx(normed_out, f16_out, 0u, h / 64u); }
}

__attribute__((always_inline))
static inline HVX_Vector htp_op_q32_f32(
    HVX_Vector x,
    HVX_Vector vinv,
    HVX_Vector half,
    HVX_Vector m_sgn,
    HVX_Vector lo,
    HVX_Vector hi
) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(sizeof(x) == 128u);
    const HVX_Vector r = Q6_V_vor_VV(half, Q6_V_vand_VV(x, m_sgn));
    const HVX_Vector q = Q6_Vw_equals_Vsf(htp_op_add_sf(htp_op_mpy_sf(x, vinv), r));
    return Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q, lo), hi);
}

__attribute__((noinline))
static float htp_op_quant_f32_to_i8_sum_core(
    const float *src,
    uint32_t n,
    int8_t *dst_i8,
    int32_t *sum128_out
) {
    HTP_ASSERT(src != NULL && dst_i8 != NULL && n >= 128u && (n % 128u) == 0u);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    const HVX_UVector *su = (const HVX_UVector *) src;
    HVX_UVector *du = (HVX_UVector *) dst_i8;
    const uint32_t nv = n / 32u;
    HVX_Vector vmax = Q6_V_vzero();
    for (uint32_t v = 0u; v < nv; ++v) {
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(su[v], Q6_V_vsplat_R(0x7FFFFFFF)));
    }
    for (uint32_t sh = 64u; sh >= 4u; sh >>= 1u) {
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, (int32_t) sh));
    }
    const float amax = htp_f32_from_bits((uint32_t) Q6_R_vextract_VR(vmax, 0));
    const float sc = ((amax > 1e-12f) ? amax : 1e-12f) / 127.0f;
    const HVX_Vector vinv = htp_op_splat_f32(1.0f / sc), half = htp_op_splat_f32(0.5f);
    const HVX_Vector m_sgn = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector lo = Q6_V_vsplat_R(-127), hi = Q6_V_vsplat_R(127);
    const HVX_Vector x80 = Q6_V_vsplat_R((int32_t) 0x80808080u);
    HVX_Vector u_acc = Q6_V_vzero();
    for (uint32_t v = 0u; v < nv; v += 4u) {
        const HVX_Vector h01 = Q6_Vh_vpacke_VwVw(
            htp_op_q32_f32(su[v + 1u], vinv, half, m_sgn, lo, hi),
            htp_op_q32_f32(su[v + 0u], vinv, half, m_sgn, lo, hi));
        const HVX_Vector h23 = Q6_Vh_vpacke_VwVw(
            htp_op_q32_f32(su[v + 3u], vinv, half, m_sgn, lo, hi),
            htp_op_q32_f32(su[v + 2u], vinv, half, m_sgn, lo, hi));
        const HVX_Vector b = Q6_Vb_vpacke_VhVh(h23, h01);
        du[v >> 2u] = b;
        u_acc = Q6_Vw_vrmpyacc_VwVubRb(u_acc, Q6_V_vxor_VV(b, x80), 0x01010101);
    }
    if (sum128_out != NULL) {
        for (uint32_t sh = 64u; sh >= 4u; sh >>= 1u) {
            u_acc = Q6_Vw_vadd_VwVw(u_acc, Q6_V_vror_VR(u_acc, (int32_t) sh));
        }
        const int32_t sum_i = (int32_t) Q6_R_vextract_VR(u_acc, 0) - (int32_t) (n * 128u);
        *sum128_out = sum_i * 128;
    }
    return sc;
}

float htp_op_quant_f32_to_i8_hvx(const float *src, uint32_t n, int8_t *dst_i8) {
    HTP_ASSERT(src != NULL && dst_i8 != NULL && n >= 128u && (n % 128u) == 0u);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    return htp_op_quant_f32_to_i8_sum_core(src, n, dst_i8, NULL);
}

__attribute__((noinline))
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
) {
    HTP_ASSERT(dst_f32 != NULL && dst_i8 != NULL && (h % 128u) == 0u);
    HTP_ASSERT(x_stream != NULL && nw != NULL && scratch != NULL);
    htp_op_hc_apply_rmsnorm_core(x_stream, pending_y, post_s, nw, h, eps, dst_f32, scratch);
    return htp_op_quant_f32_to_i8_hvx(dst_f32, h, dst_i8);
}

__attribute__((noinline))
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
) {
    HTP_ASSERT(tmp_f32 != NULL && dst_f16 != NULL && dst_i8 != NULL && (h % 128u) == 0u);
    HTP_ASSERT(x_stream != NULL && nw != NULL && scratch != NULL);
    htp_op_hc_apply_rmsnorm_core(x_stream, pending_y, post_s, nw, h, eps, tmp_f32, scratch);
    htp_op_f32_to_f16_hvx(tmp_f32, dst_f16, 0u, h / 64u);
    return htp_op_quant_f32_to_i8_hvx(tmp_f32, h, dst_i8);
}

__attribute__((noinline))
float htp_op_scale_silu_to_i8_hvx(
    const float *src,
    float alpha,
    uint32_t n,
    int8_t *dst_i8
) {
    HTP_ASSERT(src != NULL && dst_i8 != NULL && n >= 128u && n <= 256u);
    HTP_ASSERT((n % 128u) == 0u && sizeof(HVX_Vector) == 128u);
    return htp_op_scale_silu_to_i8_sum_hvx(src, alpha, n, dst_i8, NULL);
}

__attribute__((noinline))
float htp_op_scale_silu_to_i8_sum_hvx(
    const float *src,
    float alpha,
    uint32_t n,
    int8_t *dst_i8,
    int32_t *sum128_out
) {
    HTP_ASSERT(src != NULL && dst_i8 != NULL && n >= 128u && n <= 256u);
    HTP_ASSERT((n % 128u) == 0u && sizeof(HVX_Vector) == 128u);
    __attribute__((aligned(128))) float tmp[256];
    const HVX_UVector *su = (const HVX_UVector *) src;
    HVX_UVector *tu = (HVX_UVector *) tmp;
    const HVX_Vector va = htp_op_splat_f32(alpha);
    const uint32_t nv = n / 32u;
    for (uint32_t v = 0u; v < nv; ++v) { tu[v] = htp_op_silu_vec(htp_op_mpy_sf(su[v], va)); }
    return htp_op_quant_f32_to_i8_sum_core(tmp, n, dst_i8, sum128_out);
}

static inline HVX_Vector htp_op_hsum4_i32_v8(
    HVX_Vector a0,
    HVX_Vector a1,
    HVX_Vector a2,
    HVX_Vector a3
) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(sizeof(HVX_VectorPair) == 256u);
    const HVX_VectorPair p01 = Q6_W_vdeal_VVR(a1, a0, -4);
    const HVX_Vector s01 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p01), Q6_V_hi_W(p01));
    const HVX_VectorPair p23 = Q6_W_vdeal_VVR(a3, a2, -4);
    const HVX_Vector s23 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(p23), Q6_V_hi_W(p23));
    const HVX_VectorPair p0123 = Q6_W_vdeal_VVR(s23, s01, -4);
    return Q6_Vw_vadd_VwVw(Q6_V_lo_W(p0123), Q6_V_hi_W(p0123));
}

static inline void htp_op_hsum4_i32_scaled_hvx(
    HVX_Vector a0,
    HVX_Vector a1,
    HVX_Vector a2,
    HVX_Vector a3,
    const float *scales4,
    float mul,
    float *out4
) {
    HTP_ASSERT(scales4 != NULL && out4 != NULL);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HVX_Vector t = htp_op_hsum4_i32_v8(a0, a1, a2, a3);
    t = Q6_Vw_vadd_VwVw(t, Q6_V_vror_VR(t, 16));
    t = Q6_Vw_vadd_VwVw(t, Q6_V_vror_VR(t, 8));
    t = Q6_Vw_vadd_VwVw(t, Q6_V_vror_VR(t, 4));
    for (uint32_t j = 0u; j < 4u; ++j) {
        const int32_t acc = (int32_t) Q6_R_vextract_VR(t, (int32_t) (j * 32u));
        out4[j] = (float) acc * (scales4[j] * mul);
    }
}

static inline HVX_Vector htp_op_k256_8rows_al(
    const HVX_Vector *buf,
    HVX_Vector x0,
    HVX_Vector x1
) {
    HTP_ASSERT(buf != NULL && (((uintptr_t) buf) & 127u) == 0u);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    const HVX_Vector a0 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(buf[0], x0), buf[1], x1);
    const HVX_Vector a1 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(buf[2], x0), buf[3], x1);
    const HVX_Vector a2 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(buf[4], x0), buf[5], x1);
    const HVX_Vector a3 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(buf[6], x0), buf[7], x1);
    const HVX_Vector t0 = htp_op_hsum4_i32_v8(a0, a1, a2, a3);
    const HVX_Vector a4 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(buf[8], x0), buf[9], x1);
    const HVX_Vector a5 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(buf[10], x0), buf[11], x1);
    const HVX_Vector a6 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(buf[12], x0), buf[13], x1);
    const HVX_Vector a7 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(buf[14], x0), buf[15], x1);
    const HVX_Vector t1 = htp_op_hsum4_i32_v8(a4, a5, a6, a7);
    const HVX_VectorPair u = Q6_W_vdeal_VVR(t1, t0, -4);
    return Q6_Vw_vadd_VwVw(Q6_V_lo_W(u), Q6_V_hi_W(u));
}

__attribute__((noinline))
static void htp_op_k256_32rows_al(
    const HVX_Vector *buf,
    const HVX_Vector *xv,
    const float *w_sc,
    float x_sc,
    float *out
) {
    HTP_ASSERT(buf != NULL && xv != NULL && w_sc != NULL && out != NULL);
    HTP_ASSERT((((uintptr_t) buf) & 127u) == 0u && (((uintptr_t) xv) & 127u) == 0u);
    const HVX_Vector x0 = xv[0], x1 = xv[1], vx_sc = htp_op_splat_f32(x_sc);
    const HVX_Vector u0 = htp_op_k256_8rows_al(buf + 0u, x0, x1);
    const HVX_Vector u1 = htp_op_k256_8rows_al(buf + 16u, x0, x1);
    const HVX_Vector u2 = htp_op_k256_8rows_al(buf + 32u, x0, x1);
    const HVX_Vector u3 = htp_op_k256_8rows_al(buf + 48u, x0, x1);
    const HVX_VectorPair qp0 = Q6_W_vdeal_VVR(u1, u0, -4);
    const HVX_Vector q0 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(qp0), Q6_V_hi_W(qp0));
    const HVX_VectorPair qp1 = Q6_W_vdeal_VVR(u3, u2, -4);
    const HVX_Vector q1 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(qp1), Q6_V_hi_W(qp1));
    const HVX_VectorPair rp = Q6_W_vdeal_VVR(q1, q0, -4);
    const HVX_Vector res32 = Q6_Vw_vadd_VwVw(Q6_V_lo_W(rp), Q6_V_hi_W(rp));
    const HVX_Vector ws = ((const HVX_UVector *) w_sc)[0];
    ((HVX_UVector *) out)[0] = htp_op_mpy_sf(Q6_Vsf_equals_Vw(res32), htp_op_mpy_sf(ws, vx_sc));
}

__attribute__((noinline))
static void htp_op_i8_eval_k256_batch(
    const HVX_UVector *buf,
    const HVX_UVector *xv,
    uint32_t cnt,
    const float *w_sc,
    float x_sc,
    float *out
) {
    HTP_ASSERT(buf != NULL && xv != NULL && w_sc != NULL && out != NULL);
    HTP_ASSERT(cnt > 0u && cnt <= 128u);
    uint32_t i = 0u;
    if ((((uintptr_t) buf) & 127u) == 0u && (((uintptr_t) xv) & 127u) == 0u) {
        for (; i + 31u < cnt; i += 32u) {
            htp_op_k256_32rows_al((const HVX_Vector *) (buf + i * 2u),
                (const HVX_Vector *) xv, w_sc + i, x_sc, out + i);
        }
    }
    if (i >= cnt) { return; }
    __attribute__((aligned(128))) float tmp[128];
    const HVX_Vector x0 = xv[0], x1 = xv[1];
    const uint32_t tail = cnt - i;
    uint32_t t = 0u;
    for (; t + 3u < tail; t += 4u) {
        const HVX_UVector *w = buf + (i + t) * 2u;
        const HVX_Vector a0 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(w[0], x0), w[1], x1);
        const HVX_Vector a1 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(w[2], x0), w[3], x1);
        const HVX_Vector a2 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(w[4], x0), w[5], x1);
        const HVX_Vector a3 = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(w[6], x0), w[7], x1);
        htp_op_hsum4_i32_scaled_hvx(a0, a1, a2, a3, w_sc + i + t, x_sc, tmp + t);
    }
    for (; t < tail; ++t) {
        const HVX_UVector *w = buf + (i + t) * 2u;
        HVX_Vector a = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpy_VbVb(w[0], x0), w[1], x1);
        for (uint32_t sh = 64u; sh >= 4u; sh >>= 1u) {
            a = Q6_Vw_vadd_VwVw(a, Q6_V_vror_VR(a, (int32_t) sh));
        }
        tmp[t] = (float) ((int32_t) Q6_R_vextract_VR(a, 0)) * (w_sc[i + t] * x_sc);
    }
    HVX_UVector *ou = (HVX_UVector *) (out + i);
    const HVX_UVector *tu = (const HVX_UVector *) tmp;
    for (uint32_t v = 0u; v < tail / 32u; ++v) { ou[v] = tu[v]; }
    for (uint32_t j = (tail / 32u) * 32u; j < tail; ++j) { out[i + j] = tmp[j]; }
}

__attribute__((always_inline))
static inline HVX_Vector htp_op_i8_dot2048(const HVX_UVector *w, const HVX_UVector *x) {
    HTP_ASSERT(w != NULL && x != NULL);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HVX_Vector a = Q6_Vw_vrmpy_VbVb(w[0], x[0]);
    for (uint32_t k = 1u; k < 16u; ++k) {
        a = Q6_Vw_vrmpyacc_VwVbVb(a, w[k], x[k]);
    }
    return a;
}

__attribute__((always_inline))
static inline HVX_Vector htp_op_i8_dot2048_al(const HVX_Vector *w, const HVX_Vector *x) {
    HTP_ASSERT(w != NULL && x != NULL);
    HTP_ASSERT((((uintptr_t) w) & 127u) == 0u && (((uintptr_t) x) & 127u) == 0u);
    HVX_Vector a = Q6_Vw_vrmpy_VbVb(w[0], x[0]);
    for (uint32_t k = 1u; k < 16u; ++k) {
        a = Q6_Vw_vrmpyacc_VwVbVb(a, w[k], x[k]);
    }
    return a;
}

__attribute__((noinline))
static uint64_t htp_op_i8_dot2048_2tok_al(
    const HVX_Vector *w,
    const HVX_Vector *xa,
    const HVX_Vector *xb
) {
    HTP_ASSERT(w != NULL && xa != NULL && xb != NULL);
    HTP_ASSERT((((uintptr_t) w) & 127u) == 0u && (((uintptr_t) xa) & 127u) == 0u);
    HVX_Vector va = Q6_Vw_vrmpy_VbVb(w[0], xa[0]);
    HVX_Vector vb = Q6_Vw_vrmpy_VbVb(w[0], xb[0]);
    for (uint32_t k = 1u; k < 16u; ++k) {
        const HVX_Vector wk = w[k];
        va = Q6_Vw_vrmpyacc_VwVbVb(va, wk, xa[k]);
        vb = Q6_Vw_vrmpyacc_VwVbVb(vb, wk, xb[k]);
    }
    HVX_Vector t = htp_op_hsum4_i32_v8(va, vb, va, vb);
    t = Q6_Vw_vadd_VwVw(t, Q6_V_vror_VR(t, 16));
    t = Q6_Vw_vadd_VwVw(t, Q6_V_vror_VR(t, 8));
    t = Q6_Vw_vadd_VwVw(t, Q6_V_vror_VR(t, 4));
    const uint32_t ra = (uint32_t) Q6_R_vextract_VR(t, 0);
    const uint32_t rb = (uint32_t) Q6_R_vextract_VR(t, 32);
    return (uint64_t) ra | ((uint64_t) rb << 32u);
}

__attribute__((noinline))
static void htp_op_i8_eval_4stream_batch(
    const HVX_UVector *buf,
    const HVX_UVector *xv,
    uint32_t cnt,
    const float *w_sc,
    const float *x_sc4,
    float *out
) {
    HTP_ASSERT(buf != NULL && xv != NULL && w_sc != NULL && x_sc4 != NULL && out != NULL);
    HTP_ASSERT(cnt > 0u && cnt <= 8u);
    if ((((uintptr_t) buf) & 127u) == 0u && (((uintptr_t) xv) & 127u) == 0u) {
        const HVX_Vector *wa = (const HVX_Vector *) buf, *xa = (const HVX_Vector *) xv;
        for (uint32_t i = 0u; i < cnt; ++i) {
            const HVX_Vector *w = wa + i * 64u;
            const HVX_Vector a0 = htp_op_i8_dot2048_al(w + 0u, xa + 0u);
            const HVX_Vector a1 = htp_op_i8_dot2048_al(w + 16u, xa + 16u);
            const HVX_Vector a2 = htp_op_i8_dot2048_al(w + 32u, xa + 32u);
            const HVX_Vector a3 = htp_op_i8_dot2048_al(w + 48u, xa + 48u);
            float st4[4];
            htp_op_hsum4_i32_scaled_hvx(a0, a1, a2, a3, x_sc4, w_sc[i], st4);
            out[i] = (st4[0] + st4[1]) + (st4[2] + st4[3]);
        }
        return;
    }
    for (uint32_t i = 0u; i < cnt; ++i) {
        const HVX_UVector *w = buf + i * 64u;
        const HVX_Vector a0 = htp_op_i8_dot2048(w + 0u, xv + 0u);
        const HVX_Vector a1 = htp_op_i8_dot2048(w + 16u, xv + 16u);
        const HVX_Vector a2 = htp_op_i8_dot2048(w + 32u, xv + 32u);
        const HVX_Vector a3 = htp_op_i8_dot2048(w + 48u, xv + 48u);
        float st4[4];
        htp_op_hsum4_i32_scaled_hvx(a0, a1, a2, a3, x_sc4, w_sc[i], st4);
        out[i] = (st4[0] + st4[1]) + (st4[2] + st4[3]);
    }
}

__attribute__((noinline))
static void htp_op_i8_eval_4stream_2tok_al(
    const HVX_Vector *buf,
    const HVX_Vector *xa,
    const HVX_Vector *xb,
    uint32_t cnt,
    const float *w_sc,
    const float *x_sca,
    const float *x_scb,
    float *out_a,
    float *out_b
) {
    HTP_ASSERT(buf != NULL && xa != NULL && xb != NULL && w_sc != NULL);
    HTP_ASSERT(out_a != NULL && out_b != NULL && cnt > 0u && cnt <= 8u);
    for (uint32_t i = 0u; i < cnt; ++i) {
        const HVX_Vector *w = buf + i * 64u;
        float sa[4], sb[4];
        const float ws = w_sc[i];
        for (uint32_t s = 0u; s < 4u; ++s) {
            const uint64_t ab = htp_op_i8_dot2048_2tok_al(
                w + s * 16u, xa + s * 16u, xb + s * 16u);
            sa[s] = (float) ((int32_t) (uint32_t) ab) * (x_sca[s] * ws);
            sb[s] = (float) ((int32_t) (uint32_t) (ab >> 32u)) * (x_scb[s] * ws);
        }
        out_a[i] = (sa[0] + sa[1]) + (sa[2] + sa[3]);
        out_b[i] = (sb[0] + sb[1]) + (sb[2] + sb[3]);
    }
}

static void htp_op_i8_4stream_m_loop(
    const void *w_buf,
    const int8_t *x_i8_mat,
    const float *x_sc_mat,
    uint32_t x_sc_stride,
    uint32_t batch_b,
    uint32_t cur_b,
    const float *w_sc_r,
    uint32_t r,
    float *out_mat,
    uint32_t out_stride
) {
    HTP_ASSERT(w_buf != NULL && x_i8_mat != NULL && x_sc_mat != NULL && out_mat != NULL);
    HTP_ASSERT(batch_b >= 1u && batch_b <= 15u && cur_b >= 1u && cur_b <= 8u);
    uint32_t m = 0u;
    if ((((uintptr_t) w_buf) & 127u) == 0u && (((uintptr_t) x_i8_mat) & 127u) == 0u) {
        for (; m + 1u < batch_b; m += 2u) {
            htp_op_i8_eval_4stream_2tok_al((const HVX_Vector *) w_buf,
                (const HVX_Vector *) (x_i8_mat + (uint64_t) m * 8192u),
                (const HVX_Vector *) (x_i8_mat + (uint64_t) (m + 1u) * 8192u),
                cur_b, w_sc_r, x_sc_mat + (uint64_t) m * x_sc_stride,
                x_sc_mat + (uint64_t) (m + 1u) * x_sc_stride,
                out_mat + (uint64_t) m * out_stride + r,
                out_mat + (uint64_t) (m + 1u) * out_stride + r);
        }
    }
    for (; m < batch_b; ++m) {
        htp_op_i8_eval_4stream_batch((const HVX_UVector *) w_buf,
            (const HVX_UVector *) (x_i8_mat + (uint64_t) m * 8192u), cur_b, w_sc_r,
            x_sc_mat + (uint64_t) m * x_sc_stride, out_mat + (uint64_t) m * out_stride + r);
    }
}

__attribute__((noinline))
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
) {
    HTP_ASSERT(w_mat != NULL && w_sc != NULL && x_i8 != NULL && out != NULL);
    HTP_ASSERT(wid < HTP_MAX_WORKERS && r_begin <= r_end);
    if (r_begin >= r_end) { return; }
    const uint32_t batch = 128u, r_bytes = 256u;
    const HVX_UVector *xv = (const HVX_UVector *) x_i8;
    if (st != NULL && use_udma != 0u) {
        uint32_t slot = 0u;
        const uint32_t b0 = (r_end - r_begin < batch) ? (r_end - r_begin) : batch;
        htp_op_udma_copy_1d(wid, st->buf[0], w_mat + (uint64_t) r_begin * r_bytes,
            b0 * r_bytes, use_bypass, 0u);
        for (uint32_t r = r_begin; r < r_end; r += batch) {
            const uint32_t cur_b = (r_end - r < batch) ? (r_end - r) : batch;
            const uint32_t nr = r + cur_b;
            const uint32_t nb = (nr < r_end)
                ? (((r_end - nr) < batch) ? (r_end - nr) : batch) : 0u;
            if (nb != 0u) {
                htp_op_desc_t *d = &g_op_descs[wid][slot ^ 1u];
                htp_op_udma_fill0(d, NULL, st->buf[slot ^ 1u],
                    w_mat + (uint64_t) nr * r_bytes, nb * r_bytes, use_bypass, 0u, 0u);
                htp_op_udma_kick_n(d, 1u);
            }
            htp_op_i8_eval_k256_batch((const HVX_UVector *) st->buf[slot], xv, cur_b,
                w_sc + r, x_sc, out + r);
            if (nb != 0u) { htp_op_udma_wait(); slot ^= 1u; }
        }
        return;
    }
    for (uint32_t r = r_begin; r < r_end; r += batch) {
        const uint32_t cur_b = (r_end - r < batch) ? (r_end - r) : batch;
        htp_op_i8_eval_k256_batch((const HVX_UVector *) (w_mat + (uint64_t) r * r_bytes),
            xv, cur_b, w_sc + r, x_sc, out + r);
    }
}

__attribute__((noinline))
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
) {
    HTP_ASSERT(w_mat != NULL && w_sc != NULL && x_i8 != NULL && x_sc4 != NULL && out != NULL);
    HTP_ASSERT(wid < HTP_MAX_WORKERS && r_begin <= r_end);
    if (r_begin >= r_end) { return; }
    const uint32_t batch = 8u, r_bytes = 8192u;
    const HVX_UVector *xv = (const HVX_UVector *) x_i8;
    if (st != NULL && use_udma != 0u) {
        uint32_t slot = 0u;
        const uint32_t b0 = (r_end - r_begin < batch) ? (r_end - r_begin) : batch;
        htp_op_udma_copy_1d(wid, st->buf[0], w_mat + (uint64_t) r_begin * r_bytes,
            b0 * r_bytes, use_bypass, 0u);
        for (uint32_t r = r_begin; r < r_end; r += batch) {
            const uint32_t cur_b = (r_end - r < batch) ? (r_end - r) : batch;
            const uint32_t nr = r + cur_b;
            const uint32_t nb = (nr < r_end)
                ? (((r_end - nr) < batch) ? (r_end - nr) : batch) : 0u;
            if (nb != 0u) {
                htp_op_desc_t *d = &g_op_descs[wid][slot ^ 1u];
                htp_op_udma_fill0(d, NULL, st->buf[slot ^ 1u],
                    w_mat + (uint64_t) nr * r_bytes, nb * r_bytes, use_bypass, 0u, 0u);
                htp_op_udma_kick_n(d, 1u);
            }
            htp_op_i8_eval_4stream_batch((const HVX_UVector *) st->buf[slot], xv, cur_b,
                w_sc + r, x_sc4, out + r);
            if (nb != 0u) { htp_op_udma_wait(); slot ^= 1u; }
        }
        return;
    }
    for (uint32_t r = r_begin; r < r_end; r += batch) {
        const uint32_t cur_b = (r_end - r < batch) ? (r_end - r) : batch;
        htp_op_i8_eval_4stream_batch((const HVX_UVector *) (w_mat + (uint64_t) r * r_bytes),
            xv, cur_b, w_sc + r, x_sc4, out + r);
    }
}

__attribute__((noinline))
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
) {
    HTP_ASSERT(w_mat != NULL && w_sc != NULL && x_i8_mat != NULL && x_sc_mat != NULL);
    HTP_ASSERT(out_mat != NULL && wid < HTP_MAX_WORKERS && batch_b >= 1u && batch_b <= 15u);
    if (r_begin >= r_end) { return; }
    const uint32_t batch = 8u, r_bytes = 8192u;
    if (st != NULL && use_udma != 0u) {
        uint32_t slot = 0u;
        const uint32_t b0 = (r_end - r_begin < batch) ? (r_end - r_begin) : batch;
        htp_op_udma_copy_1d(wid, st->buf[0], w_mat + (uint64_t) r_begin * r_bytes,
            b0 * r_bytes, use_bypass, 0u);
        for (uint32_t r = r_begin; r < r_end; r += batch) {
            const uint32_t cur_b = (r_end - r < batch) ? (r_end - r) : batch;
            const uint32_t nr = r + cur_b;
            const uint32_t nb = (nr < r_end)
                ? (((r_end - nr) < batch) ? (r_end - nr) : batch) : 0u;
            if (nb != 0u) {
                htp_op_desc_t *d = &g_op_descs[wid][slot ^ 1u];
                htp_op_udma_fill0(d, NULL, st->buf[slot ^ 1u],
                    w_mat + (uint64_t) nr * r_bytes, nb * r_bytes, use_bypass, 0u, 0u);
                htp_op_udma_kick_n(d, 1u);
            }
            htp_op_i8_4stream_m_loop(st->buf[slot], x_i8_mat, x_sc_mat, x_sc_stride, batch_b,
                cur_b, w_sc + r, r, out_mat, out_stride);
            if (nb != 0u) { htp_op_udma_wait(); slot ^= 1u; }
        }
        return;
    }
    for (uint32_t r = r_begin; r < r_end; r += batch) {
        const uint32_t cur_b = (r_end - r < batch) ? (r_end - r) : batch;
        htp_op_i8_4stream_m_loop(w_mat + (uint64_t) r * r_bytes, x_i8_mat, x_sc_mat,
            x_sc_stride, batch_b, cur_b, w_sc + r, r, out_mat, out_stride);
    }
}

__attribute__((noinline))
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
) {
    HTP_ASSERT(w_mat != NULL && w_sc != NULL && t_i8_mat != NULL && t_sc_mat != NULL);
    HTP_ASSERT(hc_w_out != NULL && wid < HTP_MAX_WORKERS && batch_b >= 1u && batch_b <= 15u);
    if (r_begin >= r_end) { return; }
    const uint32_t batch = 128u, r_bytes = 256u;
    if (st != NULL && use_udma != 0u) {
        uint32_t slot = 0u;
        const uint32_t b0 = (r_end - r_begin < batch) ? (r_end - r_begin) : batch;
        htp_op_udma_copy_1d(wid, st->buf[0], w_mat + (uint64_t) r_begin * r_bytes,
            b0 * r_bytes, use_bypass, 0u);
        for (uint32_t r = r_begin; r < r_end; r += batch) {
            const uint32_t cur_b = (r_end - r < batch) ? (r_end - r) : batch;
            const uint32_t nr = r + cur_b;
            const uint32_t nb = (nr < r_end)
                ? (((r_end - nr) < batch) ? (r_end - nr) : batch) : 0u;
            if (nb != 0u) {
                htp_op_desc_t *d = &g_op_descs[wid][slot ^ 1u];
                htp_op_udma_fill0(d, NULL, st->buf[slot ^ 1u],
                    w_mat + (uint64_t) nr * r_bytes, nb * r_bytes, use_bypass, 0u, 0u);
                htp_op_udma_kick_n(d, 1u);
            }
            for (uint32_t m = 0u; m < batch_b; ++m) {
                htp_op_i8_eval_k256_batch((const HVX_UVector *) st->buf[slot],
                    (const HVX_UVector *) (t_i8_mat + (uint64_t) m * 256u), cur_b, w_sc + r,
                    t_sc_mat[(uint64_t) m * t_sc_stride + 4u], hc_w_out + (uint64_t) m * 8192u + r);
            }
            if (nb != 0u) { htp_op_udma_wait(); slot ^= 1u; }
        }
        return;
    }
    for (uint32_t r = r_begin; r < r_end; r += batch) {
        const uint32_t cur_b = (r_end - r < batch) ? (r_end - r) : batch;
        for (uint32_t m = 0u; m < batch_b; ++m) {
            htp_op_i8_eval_k256_batch((const HVX_UVector *) (w_mat + (uint64_t) r * r_bytes),
                (const HVX_UVector *) (t_i8_mat + (uint64_t) m * 256u), cur_b, w_sc + r,
                t_sc_mat[(uint64_t) m * t_sc_stride + 4u], hc_w_out + (uint64_t) m * 8192u + r);
        }
    }
}

void htp_op_ple_gate_stream_hvx(
    const float *q,
    const float *k,
    const float *val,
    uint32_t h,
    float gscale,
    float *dst,
    htp_vec_u *scratch
) {
    HTP_ASSERT(q != NULL && k != NULL && val != NULL && dst != NULL);
    HTP_ASSERT(scratch != NULL && h > 0u && (h % 32u) == 0u);
    const uint32_t nv = h / 32u;
    const float dot = htp_op_dot_vecs_hvx(
        (const HVX_UVector *) q, (const HVX_UVector *) k, nv, scratch
    );
    const float gs = dot * gscale, ax = htp_fabsf_pure(gs);
    const float sq = htp_sqrtf_pure((ax > 1e-6f) ? ax : 1e-6f);
    const float ss = (gs > 0.0f) ? sq : ((gs < 0.0f) ? -sq : 0.0f);
    const HVX_Vector vg = htp_op_splat_f32(htp_sigmoidf_pure(ss));
    const HVX_UVector *vu = (const HVX_UVector *) val;
    HVX_UVector *du = (HVX_UVector *) dst;
    for (uint32_t v = 0u; v < nv; ++v) { du[v] = htp_op_mpy_sf(vu[v], vg); }
}

void htp_op_scale_silu_to_f16_hvx(
    const float *src,
    float scale,
    uint32_t n_f32,
    uint16_t *dst_f16
) {
    HTP_ASSERT(src != NULL && dst_f16 != NULL && (n_f32 % 64u) == 0u);
    HTP_ASSERT(n_f32 >= 64u && sizeof(HVX_Vector) == 128u);
    const HVX_UVector *su = (const HVX_UVector *) src;
    HVX_UVector *du = (HVX_UVector *) dst_f16;
    const HVX_Vector vsc = htp_op_splat_f32(scale);
    const uint32_t n_pairs = n_f32 / 64u;
    for (uint32_t p = 0u; p < n_pairs; ++p) {
        const HVX_Vector s0 = htp_op_silu_vec(htp_op_mpy_sf(su[2u * p + 0u], vsc));
        const HVX_Vector s1 = htp_op_silu_vec(htp_op_mpy_sf(su[2u * p + 1u], vsc));
        du[p] = htp_op_f32pair_to_f16(s0, s1);
    }
}

void htp_op_hc_combine_hvx(
    const float *normed,
    const float *w_up,
    uint32_t hc_mult,
    uint32_t hidden,
    uint32_t v_begin,
    uint32_t v_end,
    float *mixed_out
) {
    HTP_ASSERT(normed != NULL && w_up != NULL && mixed_out != NULL);
    HTP_ASSERT(hc_mult >= 1u && hc_mult <= 4u && (hidden % 32u) == 0u && v_begin <= v_end);
    const uint32_t hv = hidden / 32u;
    const HVX_UVector *nu = (const HVX_UVector *) normed;
    const HVX_UVector *wu = (const HVX_UVector *) w_up;
    HVX_UVector *mu = (HVX_UVector *) mixed_out;
    const HVX_Vector inv = htp_op_splat_f32(1.0f / (float) hc_mult);
    for (uint32_t v = v_begin; v < v_end; ++v) {
        HVX_Vector acc = Q6_V_vzero();
        for (uint32_t s = 0u; s < hc_mult; ++s) {
            const uint32_t off = s * hv + v;
            const HVX_Vector sig = htp_op_sigmoid_vec(wu[off]);
            acc = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sig, nu[off]), acc)
            );
        }
        mu[v] = htp_op_mpy_sf(acc, inv);
    }
}

void htp_op_hc_apply_hvx(
    float *streams,
    const float *y,
    const float *post,
    uint32_t hc_mult,
    uint32_t hidden,
    uint32_t v_begin,
    uint32_t v_end
) {
    HTP_ASSERT(streams != NULL && y != NULL && post != NULL);
    HTP_ASSERT(hc_mult >= 1u && hc_mult <= 4u && (hidden % 32u) == 0u && v_begin <= v_end);
    const uint32_t hv = hidden / 32u;
    HVX_UVector *su = (HVX_UVector *) streams;
    const HVX_UVector *yu = (const HVX_UVector *) y;
    for (uint32_t v = v_begin; v < v_end; ++v) {
        const HVX_Vector yv = yu[v];
        for (uint32_t s = 0u; s < hc_mult; ++s) {
            const HVX_Vector vp = htp_op_splat_f32(post[s]);
            const HVX_Vector prev = su[s * hv + v];
            su[s * hv + v] = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vp, yv), prev)
            );
        }
    }
}

void htp_op_scale_vec_hvx(
    float *dst,
    float alpha,
    uint32_t v_begin,
    uint32_t v_end
) {
    HTP_ASSERT(dst != NULL && v_begin <= v_end);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HVX_UVector *du = (HVX_UVector *) dst;
    const HVX_Vector va = htp_op_splat_f32(alpha);
    for (uint32_t v = v_begin; v < v_end; ++v) {
        du[v] = htp_op_mpy_sf(du[v], va);
    }
}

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
) {
    HTP_ASSERT(x != NULL && cw != NULL && ring_dst != NULL && out_sum != NULL);
    HTP_ASSERT(v_begin <= v_end);
    const HVX_UVector *cwu = (const HVX_UVector *) cw;
    const HVX_UVector *xu = (const HVX_UVector *) x;
    HVX_UVector *ru = (HVX_UVector *) ring_dst;
    HVX_UVector *ou = (HVX_UVector *) out_sum;
    const HVX_Vector z = Q6_V_vzero();
    for (uint32_t v = v_begin; v < v_end; ++v) {
        const HVX_VectorPair d01 = Q6_W_vdeal_VVR(cwu[4u * v + 1u], cwu[4u * v + 0u], -4);
        const HVX_VectorPair d23 = Q6_W_vdeal_VVR(cwu[4u * v + 3u], cwu[4u * v + 2u], -4);
        const HVX_VectorPair w02 = Q6_W_vdeal_VVR(Q6_V_lo_W(d23), Q6_V_lo_W(d01), -4);
        const HVX_VectorPair w13 = Q6_W_vdeal_VVR(Q6_V_hi_W(d23), Q6_V_hi_W(d01), -4);
        const HVX_Vector v0 = (h0 != NULL) ? ((const HVX_UVector *) h0)[v] : z;
        const HVX_Vector v1 = (h1 != NULL) ? ((const HVX_UVector *) h1)[v] : z;
        const HVX_Vector v2 = (h2 != NULL) ? ((const HVX_UVector *) h2)[v] : z;
        const HVX_Vector vx = xu[v];
        ru[v] = vx;
        HVX_Vector a = htp_op_mpy_sf(vx, Q6_V_hi_W(w13));
        a = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v0, Q6_V_lo_W(w02)), a)
        );
        a = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v1, Q6_V_lo_W(w13)), a)
        );
        a = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v2, Q6_V_hi_W(w02)), a)
        );
        ou[v] = htp_op_add_sf(ou[v], htp_op_silu_vec(a));
    }
}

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
) {
    HTP_ASSERT(qh != NULL && qn != NULL && rcos != NULL && rsin != NULL);
    HTP_ASSERT(scratch != NULL && (hd % 64u) == 0u && rot_dim <= hd && (rot_dim % 64u) == 0u);
    htp_op_rmsnorm_1w_hvx(qh, qn, hd, eps, qh, scratch);
    const uint32_t half_v = (rot_dim / 2u) / 32u;
    HVX_UVector *qv = (HVX_UVector *) qh;
    const HVX_UVector *cv = (const HVX_UVector *) rcos;
    const HVX_UVector *sv = (const HVX_UVector *) rsin;
    for (uint32_t v = 0u; v < half_v; ++v) {
        const HVX_Vector x0 = qv[v], x1 = qv[v + half_v], c = cv[v], s = sv[v];
        qv[v] = htp_op_sub_sf(htp_op_mpy_sf(x0, c), htp_op_mpy_sf(x1, s));
        qv[v + half_v] = htp_op_add_sf(htp_op_mpy_sf(x0, s), htp_op_mpy_sf(x1, c));
    }
    if (k_cal != NULL) {
        const HVX_UVector *ku = (const HVX_UVector *) k_cal;
        for (uint32_t v = 0u; v < hd / 32u; ++v) {
            qv[v] = htp_op_mpy_sf(qv[v], ku[v]);
        }
    }
}

__attribute__((noinline))
static void htp_op_quant_blk64_i8(
    const HVX_UVector *src,
    uint16_t *sc_out,
    int8_t *dst64
) {
    HTP_ASSERT(src != NULL && sc_out != NULL && dst64 != NULL);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    const HVX_Vector m_abs = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector m_sgn = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector x0 = src[0], x1 = src[1];
    HVX_Vector a = Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(x0, m_abs), Q6_V_vand_VV(x1, m_abs));
    a = Q6_Vsf_vmax_VsfVsf(a, Q6_V_vror_VR(a, 64));
    a = Q6_Vsf_vmax_VsfVsf(a, Q6_V_vror_VR(a, 32));
    a = Q6_Vsf_vmax_VsfVsf(a, Q6_V_vror_VR(a, 16));
    a = Q6_Vsf_vmax_VsfVsf(a, Q6_V_vror_VR(a, 8));
    a = Q6_Vsf_vmax_VsfVsf(a, Q6_V_vror_VR(a, 4));
    const float amax = htp_f32_from_bits((uint32_t) Q6_R_vextract_VR(a, 0));
    const float raw_sc = (amax > 1e-12f ? amax : 1e-12f) / 127.0f;
    const uint16_t hsc = htp_f32_to_f16_pure(raw_sc);
    *sc_out = hsc;
    const float sc = htp_f16_to_f32_pure(hsc);
    const HVX_Vector v_inv = htp_op_splat_f32((sc > 1e-12f) ? (1.0f / sc) : 0.0f);
    const HVX_Vector half = htp_op_splat_f32(0.5f);
    const HVX_Vector lo = Q6_V_vsplat_R(-127), hi = Q6_V_vsplat_R(127);
    HVX_Vector q0 = Q6_Vw_equals_Vsf(
        htp_op_add_sf(htp_op_mpy_sf(x0, v_inv), Q6_V_vor_VV(half, Q6_V_vand_VV(x0, m_sgn)))
    );
    HVX_Vector q1 = Q6_Vw_equals_Vsf(
        htp_op_add_sf(htp_op_mpy_sf(x1, v_inv), Q6_V_vor_VV(half, Q6_V_vand_VV(x1, m_sgn)))
    );
    q0 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q0, lo), hi);
    q1 = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q1, lo), hi);
    const HVX_Vector h64 = Q6_Vh_vpacke_VwVw(q1, q0);
    const HVX_Vector b64 = Q6_Vb_vpacke_VhVh(Q6_V_vzero(), h64);
    for (uint32_t j = 0u; j < 16u; ++j) {
        const uint32_t w = (uint32_t) Q6_R_vextract_VR(b64, (int32_t) (j * 4u));
        memcpy(dst64 + j * 4u, &w, 4u);
    }
}

void htp_op_qsa_prep_kv_ex_hvx(
    const struct htp_qsa_kv_prep_args *a,
    htp_vec_u *scratch
) {
    HTP_ASSERT(a != NULL && a->kp != NULL && a->vp != NULL && a->kn != NULL && scratch != NULL);
    HTP_ASSERT((a->hd % 64u) == 0u && a->rot_dim <= a->hd);
    htp_op_qsa_prep_q_rot_hvx(a->kp, a->kn, NULL, a->rcos, a->rsin,
        a->hd, a->rot_dim, a->eps, scratch);
    const HVX_UVector *kpu = (const HVX_UVector *) a->kp;
    const HVX_UVector *vpu = (const HVX_UVector *) a->vp;
    if (a->kv_int8 == 0u) {
        const uint32_t half_v = (a->hd / 2u) / 32u;
        HVX_UVector *kdu = (HVX_UVector *) a->k_dst;
        HVX_UVector *vdu = (HVX_UVector *) a->v_dst;
        for (uint32_t p = 0u; p < half_v; ++p) {
            kdu[p] = htp_op_f32pair_to_f16(kpu[2u * p + 0u], kpu[2u * p + 1u]);
            vdu[p] = htp_op_f32pair_to_f16(vpu[2u * p + 0u], vpu[2u * p + 1u]);
        }
        return;
    }
    const HVX_UVector *ksrc = kpu;
    if (a->k_cal != NULL) {
        const HVX_UVector *cu = (const HVX_UVector *) a->k_cal;
        HVX_Vector *tmp_k = (HVX_Vector *) (scratch + 2u);
        for (uint32_t v = 0u; v < a->hd / 32u; ++v) {
            tmp_k[v] = htp_op_mpy_sf(kpu[v], cu[v]);
        }
        ksrc = (const HVX_UVector *) tmp_k;
    }
    const uint32_t nb = a->hd / 64u;
    int8_t *kd = (int8_t *) a->k_dst;
    int8_t *vd = (int8_t *) a->v_dst;
    for (uint32_t b = 0u; b < nb; ++b) {
        htp_op_quant_blk64_i8(ksrc + 2u * b, &a->ks_dst[b], kd + b * 64u);
        htp_op_quant_blk64_i8(vpu + 2u * b, &a->vs_dst[b], vd + b * 64u);
    }
}

static inline HVX_VectorPair htp_op_dequant_blk64_i8(const int8_t *src64, uint16_t sc_h) {
    HTP_ASSERT(src64 != NULL);
    HTP_ASSERT(sizeof(HVX_VectorPair) == 256u);
    const HVX_UVector *su = (const HVX_UVector *) src64;
    const HVX_VectorPair w16 = Q6_Wh_vsxt_Vb(su[0]);
    const HVX_Vector h_lin = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(w16), Q6_V_lo_W(w16), -2));
    const HVX_VectorPair w32 = Q6_Ww_vsxt_Vh(h_lin);
    const HVX_VectorPair x32 = Q6_W_vshuff_VVR(Q6_V_hi_W(w32), Q6_V_lo_W(w32), -4);
    const HVX_Vector vs = htp_op_splat_f32(htp_f16_to_f32_pure(sc_h));
    const HVX_Vector f0 = htp_op_mpy_sf(Q6_Vsf_equals_Vw(Q6_V_lo_W(x32)), vs);
    const HVX_Vector f1 = htp_op_mpy_sf(Q6_Vsf_equals_Vw(Q6_V_hi_W(x32)), vs);
    return Q6_W_vcombine_VV(f1, f0);
}

__attribute__((noinline))
static void htp_op_qsa_step_tok(
    htp_worker_stage_t *st,
    const struct htp_qsa_head_ex_args *a,
    uint32_t t,
    uint32_t first_tok,
    float *m_max,
    float *d_sum
) {
    HTP_ASSERT(st != NULL && a != NULL && m_max != NULL && d_sum != NULL);
    HTP_ASSERT((a->hd % 64u) == 0u && a->hd <= 256u);
    const uint32_t nb = (a->hd / 64u);
    const uint64_t off = (uint64_t) t * a->kv_dim + a->kvh * a->hd;
    HVX_Vector dot = Q6_V_vzero();
    if (a->kv_int8 == 0u) {
        const HVX_UVector *ku = (const HVX_UVector *) ((const uint16_t *) a->kc + off);
        #pragma nounroll
        for (uint32_t p = 0u; p < nb; ++p) {
            const HVX_VectorPair ek = htp_op_f16_to_f32pair(ku[p]);
            dot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(st->buf[0][8u + 2u * p].v, Q6_V_lo_W(ek)), dot));
            dot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(st->buf[0][9u + 2u * p].v, Q6_V_hi_W(ek)), dot));
        }
    } else {
        const int8_t *kp = (const int8_t *) a->kc + off;
        const uint16_t *ksp = a->ks + (uint64_t) t * (a->kv_dim / 64u) + a->kvh * nb;
        #pragma nounroll
        for (uint32_t p = 0u; p < nb; ++p) {
            const HVX_VectorPair ek = htp_op_dequant_blk64_i8(kp + p * 64u, ksp[p]);
            dot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(st->buf[0][8u + 2u * p].v, Q6_V_lo_W(ek)), dot));
            dot = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(st->buf[0][9u + 2u * p].v, Q6_V_hi_W(ek)), dot));
        }
    }
    const float sc = htp_op_hsum_vec_f32(dot, &st->scratch[0]) * a->scale;
    const float nm = (sc > *m_max) ? sc : *m_max;
    const float alpha = (first_tok != 0u) ? 0.0f : htp_expf_pure(*m_max - nm);
    const float pv = htp_expf_pure(sc - nm);
    *d_sum = (*d_sum) * alpha + pv;
    *m_max = nm;
    const HVX_Vector va = htp_op_splat_f32(alpha), vp = htp_op_splat_f32(pv);
    #pragma nounroll
    for (uint32_t p = 0u; p < nb; ++p) {
        const HVX_VectorPair ev = (a->kv_int8 == 0u)
            ? htp_op_f16_to_f32pair(((const HVX_UVector *) ((const uint16_t *) a->vc + off))[p])
            : htp_op_dequant_blk64_i8((const int8_t *) a->vc + off + p * 64u,
                a->vs[(uint64_t) t * (a->kv_dim / 64u) + a->kvh * nb + p]);
        const HVX_Vector a0 = st->buf[0][2u * p + 0u].v, a1 = st->buf[0][2u * p + 1u].v;
        st->buf[0][2u * p + 0u].v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(ev), vp), htp_op_mpy_sf(a0, va)));
        st->buf[0][2u * p + 1u].v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(ev), vp), htp_op_mpy_sf(a1, va)));
    }
}

__attribute__((noinline))
static void htp_op_qsa_init_buf(htp_vec_u *buf, const float *qh, uint32_t nv) {
    HTP_ASSERT(buf != NULL && qh != NULL && nv > 0u);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    const HVX_UVector *qu = (const HVX_UVector *) qh;
    const HVX_Vector z = Q6_V_vzero();
    for (uint32_t v = 0u; v < nv; ++v) { buf[v].v = z; buf[8u + v].v = qu[v]; }
}

__attribute__((noinline))
static void htp_op_qsa_finish_out(
    const htp_vec_u *buf,
    const float *gh,
    float *out_h,
    uint32_t nv,
    float d_sum
) {
    HTP_ASSERT(buf != NULL && gh != NULL && out_h != NULL && nv > 0u);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    const HVX_Vector vinv = htp_op_splat_f32((d_sum > 0.0f) ? (1.0f / d_sum) : 0.0f);
    const HVX_UVector *gu = (const HVX_UVector *) gh;
    HVX_UVector *ou = (HVX_UVector *) out_h;
    #pragma nounroll
    for (uint32_t v = 0u; v < nv; ++v) {
        ou[v] = htp_op_mpy_sf(htp_op_mpy_sf(buf[v].v, vinv), htp_op_sigmoid_vec(gu[v]));
    }
}

void htp_op_qsa_head_ex_hvx(
    htp_worker_stage_t *st,
    const struct htp_qsa_head_ex_args *a
) {
    HTP_ASSERT(st != NULL && a != NULL && a->qh != NULL && a->gh != NULL);
    HTP_ASSERT(a->kc != NULL && a->vc != NULL && a->out_h != NULL && (a->hd % 64u) == 0u);
    const uint32_t nv = a->hd / 32u;
    htp_op_qsa_init_buf(st->buf[0], a->qh, nv);
    float m_max = -1e30f, d_sum = 0.0f;
    uint32_t first = 1u;
    if (a->sel_blocks == NULL) {
        for (uint32_t t = 0u; t <= a->cur_pos; ++t) {
            htp_op_qsa_step_tok(st, a, t, first, &m_max, &d_sum);
            first = 0u;
        }
    } else {
        for (uint32_t bi = 0u; bi < a->num_sel; ++bi) {
            const uint32_t t0 = a->sel_blocks[bi] * a->compress;
            for (uint32_t dt = 0u; dt < a->compress && t0 + dt < a->tail_start; ++dt) {
                htp_op_qsa_step_tok(st, a, t0 + dt, first, &m_max, &d_sum);
                first = 0u;
            }
        }
        for (uint32_t t = a->tail_start; t <= a->cur_pos; ++t) {
            htp_op_qsa_step_tok(st, a, t, first, &m_max, &d_sum);
            first = 0u;
        }
    }
    htp_op_qsa_finish_out(st->buf[0], a->gh, a->out_h, nv, d_sum);
}

__attribute__((noinline))
static void htp_op_t32x32_from_tmp(htp_vec_u tmp[32], htp_vec_u dst[32]) {
    HTP_ASSERT(tmp != NULL && dst != NULL);
    HTP_ASSERT((((uintptr_t) tmp) & 127u) == 0u && (((uintptr_t) dst) & 127u) == 0u);
    for (uint32_t b = 0u; b < 32u; b += 16u) {
        for (uint32_t j = 0u; j < 8u; ++j) {
            const HVX_VectorPair p = Q6_W_vshuff_VVR(
                tmp[b + 2u * j + 1u].v, tmp[b + 2u * j].v, -8);
            dst[b + j].v = Q6_V_lo_W(p);
            dst[b + 8u + j].v = Q6_V_hi_W(p);
        }
    }
    for (uint32_t b = 0u; b < 32u; b += 8u) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            const HVX_VectorPair p = Q6_W_vshuff_VVR(
                dst[b + 2u * j + 1u].v, dst[b + 2u * j].v, -16);
            tmp[b + j].v = Q6_V_lo_W(p);
            tmp[b + 4u + j].v = Q6_V_hi_W(p);
        }
    }
    for (uint32_t b = 0u; b < 32u; b += 4u) {
        for (uint32_t j = 0u; j < 2u; ++j) {
            const HVX_VectorPair p = Q6_W_vshuff_VVR(
                tmp[b + 2u * j + 1u].v, tmp[b + 2u * j].v, -32);
            dst[b + j].v = Q6_V_lo_W(p);
            dst[b + 2u + j].v = Q6_V_hi_W(p);
        }
    }
    for (uint32_t b = 0u; b < 16u; ++b) {
        const HVX_VectorPair p = Q6_W_vshuff_VVR(dst[2u * b + 1u].v, dst[2u * b].v, -64);
        dst[2u * b].v = Q6_V_lo_W(p);
        dst[2u * b + 1u].v = Q6_V_hi_W(p);
    }
}

__attribute__((noinline))
static void htp_op_vrmpy_u8_rb_4tok(
    const htp_vec_u *wt_u8,
    const uint32_t *t0,
    const uint32_t *t1,
    const uint32_t *t2,
    const uint32_t *t3,
    uint32_t k4_cnt,
    htp_vec_u out4[4]
) {
    HTP_ASSERT(wt_u8 != NULL && t0 != NULL && t1 != NULL && t2 != NULL);
    HTP_ASSERT(t3 != NULL && out4 != NULL && k4_cnt > 0u);
    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
    HVX_Vector a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
    #pragma nounroll
    for (uint32_t k = 0u; k < k4_cnt; ++k) {
        const HVX_Vector w = wt_u8[k].v;
        a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, w, (int32_t) t0[k]);
        a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, w, (int32_t) t1[k]);
        a2 = Q6_Vw_vrmpyacc_VwVubRb(a2, w, (int32_t) t2[k]);
        a3 = Q6_Vw_vrmpyacc_VwVubRb(a3, w, (int32_t) t3[k]);
    }
    out4[0].v = a0; out4[1].v = a1; out4[2].v = a2; out4[3].v = a3;
}

__attribute__((noinline))
static void htp_op_hc_xt_load_blk(
    const int8_t *x_i8,
    uint32_t h,
    uint32_t hcm,
    uint32_t batch_b,
    uint32_t m0,
    uint32_t s,
    uint32_t kb,
    htp_vec_u *tmp32
) {
    HTP_ASSERT(x_i8 != NULL && tmp32 != NULL);
    HTP_ASSERT(h == 2048u && hcm == 4u && m0 < batch_b);
    const HVX_Vector x80 = Q6_V_vsplat_R((int32_t) 0x80808080u);
    const uint32_t rem = batch_b - m0;
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t r0 = 2u * i, r1 = r0 + 1u;
        const HVX_Vector a = (r0 < rem)
            ? Q6_V_vxor_VV(((const HVX_UVector *) (x_i8 +
                ((uint64_t) (m0 + r0) * hcm + s) * h + kb * 128u))[0], x80)
            : x80;
        const HVX_Vector b = (r1 < rem)
            ? Q6_V_vxor_VV(((const HVX_UVector *) (x_i8 +
                ((uint64_t) (m0 + r1) * hcm + s) * h + kb * 128u))[0], x80)
            : x80;
        const HVX_VectorPair p = Q6_W_vshuff_VVR(b, a, -4);
        tmp32[i].v = Q6_V_lo_W(p);
        tmp32[16u + i].v = Q6_V_hi_W(p);
    }
}

void htp_op_hc_transpose_x_i8_hvx(
    const int8_t *x_i8,
    uint32_t h,
    uint32_t hcm,
    uint32_t batch_b,
    uint32_t blk_begin,
    uint32_t blk_end,
    htp_vec_u *tmp32,
    htp_vec_u *xt_out
) {
    HTP_ASSERT(x_i8 != NULL && tmp32 != NULL && xt_out != NULL);
    HTP_ASSERT(h == 2048u && hcm == 4u && batch_b >= 1u && batch_b <= HTP_PREFILL_VTCM_M);
    const uint32_t nkb = h / 128u;
    for (uint32_t blk = blk_begin; blk < blk_end; ++blk) {
        const uint32_t kb = blk % nkb, s = (blk / nkb) % hcm, mb32 = blk / (nkb * hcm);
        htp_op_hc_xt_load_blk(x_i8, h, hcm, batch_b, mb32 * 32u, s, kb, tmp32);
        htp_op_t32x32_from_tmp(tmp32,
            xt_out + ((uint64_t) mb32 * hcm + s) * 512u + kb * 32u);
    }
}

__attribute__((noinline))
static int32_t htp_op_sum128_i8_16vecs(const HVX_UVector *wv) {
    HTP_ASSERT(wv != NULL && sizeof(HVX_Vector) == 128u);
    const HVX_Vector x80 = Q6_V_vsplat_R((int32_t) 0x80808080u);
    HVX_Vector a = Q6_V_vzero();
    for (uint32_t k = 0u; k < 16u; ++k) {
        a = Q6_Vw_vrmpyacc_VwVubRb(a, Q6_V_vxor_VV(wv[k], x80), 0x01010101);
    }
    for (uint32_t sh = 64u; sh >= 4u; sh >>= 1u) {
        a = Q6_Vw_vadd_VwVw(a, Q6_V_vror_VR(a, (int32_t) sh));
    }
    const int32_t sum_i = (int32_t) Q6_R_vextract_VR(a, 0) - 262144;
    return sum_i * 128;
}

__attribute__((noinline))
static void htp_op_t32_down_accum_s(
    const htp_vec_u scratch[4],
    htp_vec_u acc4[4],
    const float xsc_l1[32],
    const int32_t w_sum_s[4],
    uint32_t s,
    uint32_t rc
) {
    HTP_ASSERT(scratch != NULL && acc4 != NULL && xsc_l1 != NULL && w_sum_s != NULL);
    HTP_ASSERT(s < 4u && rc >= 1u && rc <= 4u);
    const HVX_Vector xsc = ((const HVX_UVector *) xsc_l1)[0];
    for (uint32_t j = 0u; j < rc; ++j) {
        const HVX_Vector ws = Q6_V_vsplat_R(w_sum_s[j]);
        const HVX_Vector d = Q6_Vw_vsub_VwVw(scratch[j].v, ws);
        const HVX_Vector p = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d), xsc);
        acc4[j].v = (s == 0u) ? Q6_Vsf_equals_Vqf32(p)
            : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p, acc4[j].v));
    }
}

__attribute__((noinline))
static void htp_op_t32_down_finish_mb32(
    const htp_vec_u acc4[4],
    const float *w_sc_r,
    uint32_t rc,
    float out_l1[4][32],
    uint32_t m0,
    uint32_t cur_32,
    float *out_r,
    uint32_t out_stride
) {
    HTP_ASSERT(acc4 != NULL && w_sc_r != NULL && out_l1 != NULL && out_r != NULL);
    HTP_ASSERT(rc >= 1u && rc <= 4u && cur_32 >= 1u && cur_32 <= 32u);
    for (uint32_t j = 0u; j < rc; ++j) {
        ((HVX_UVector *) out_l1[j])[0] = htp_op_mpy_sf(acc4[j].v, htp_op_splat_f32(w_sc_r[j]));
    }
    for (uint32_t t = 0u; t < cur_32; ++t) {
        float *dst = out_r + (uint64_t) (m0 + t) * out_stride;
        for (uint32_t j = 0u; j < rc; ++j) { dst[j] = out_l1[j][t]; }
    }
}

__attribute__((noinline))
static void htp_op_t32_down_eval_r4(
    uint32_t wid,
    htp_worker_stage_t *st,
    const int8_t *w_mat,
    const float *w_sc,
    const htp_vec_u *xt_mat,
    uint32_t batch_b,
    uint32_t nb32,
    uint32_t r,
    uint32_t rc,
    float *out_mat,
    uint32_t out_stride
) {
    HTP_ASSERT(st != NULL && w_mat != NULL && w_sc != NULL && xt_mat != NULL);
    HTP_ASSERT(wid < HTP_MAX_WORKERS && rc >= 1u && rc <= 4u && nb32 <= 4u);
    int32_t w_sum[4][4];
    const int8_t *w_r0 = w_mat + (uint64_t) r * 8192u;
    for (uint32_t j = 0u; j < rc; ++j) {
        const HVX_UVector *wr = (const HVX_UVector *) (w_r0 + (uint64_t) j * 8192u);
        for (uint32_t s = 0u; s < 4u; ++s) {
            w_sum[s][j] = htp_op_sum128_i8_16vecs(wr + s * 16u);
        }
    }
    const uint32_t r1 = (rc > 1u) ? 1u : 0u;
    const uint32_t r2 = (rc > 2u) ? 2u : 0u;
    const uint32_t r3 = (rc > 3u) ? 3u : 0u;
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t *w0 = (const uint32_t *) (w_r0 + 0u * 8192u + s * 2048u);
        const uint32_t *w1 = (const uint32_t *) (w_r0 + (uint64_t) r1 * 8192u + s * 2048u);
        const uint32_t *w2 = (const uint32_t *) (w_r0 + (uint64_t) r2 * 8192u + s * 2048u);
        const uint32_t *w3 = (const uint32_t *) (w_r0 + (uint64_t) r3 * 8192u + s * 2048u);
        for (uint32_t mb32 = 0u; mb32 < nb32; ++mb32) {
            htp_op_vrmpy_u8_rb_4tok(xt_mat + ((uint64_t) mb32 * 4u + s) * 512u,
                w0, w1, w2, w3, 512u, st->scratch);
            htp_op_t32_down_accum_s(st->scratch, &st->buf[0][mb32 * 4u],
                g_hc_xsc_l1[wid][mb32][s], w_sum[s], s, rc);
        }
    }
    for (uint32_t mb32 = 0u; mb32 < nb32; ++mb32) {
        const uint32_t m0 = mb32 * 32u;
        const uint32_t cur_32 = (batch_b - m0 < 32u) ? (batch_b - m0) : 32u;
        htp_op_t32_down_finish_mb32(&st->buf[0][mb32 * 4u], w_sc + r, rc,
            g_hc_out_l1[wid], m0, cur_32, out_mat + r, out_stride);
    }
}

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
) {
    HTP_ASSERT(w_mat != NULL && w_sc != NULL && xt_mat != NULL && x_sc_mat != NULL);
    HTP_ASSERT(st != NULL && out_mat != NULL && wid < HTP_MAX_WORKERS);
    HTP_ASSERT(batch_b >= 1u && batch_b <= HTP_PREFILL_VTCM_M && (((uintptr_t) w_mat) & 3u) == 0u);
    (void) use_udma;
    (void) use_bypass;
    if (r_begin >= r_end) { return; }
    const uint32_t nb32 = (batch_b + 31u) / 32u;
    for (uint32_t mb32 = 0u; mb32 < nb32; ++mb32) {
        const uint32_t m0 = mb32 * 32u;
        const uint32_t cur_32 = (batch_b - m0 < 32u) ? (batch_b - m0) : 32u;
        for (uint32_t s = 0u; s < 4u; ++s) {
            for (uint32_t t = 0u; t < cur_32; ++t) {
                g_hc_xsc_l1[wid][mb32][s][t] = x_sc_mat[(uint64_t) (m0 + t) * x_sc_stride + s];
            }
            for (uint32_t t = cur_32; t < 32u; ++t) { g_hc_xsc_l1[wid][mb32][s][t] = 0.0f; }
        }
    }
    for (uint32_t r = r_begin; r < r_end; r += 4u) {
        const uint32_t rc = (r_end - r < 4u) ? (r_end - r) : 4u;
        htp_op_t32_down_eval_r4(wid, st, w_mat, w_sc, xt_mat, batch_b, nb32,
            r, rc, out_mat, out_stride);
    }
}

static inline void htp_op_kick_hc_up_vc(
    uint32_t wid,
    htp_worker_stage_t *st,
    uint32_t slot,
    const int8_t *w_up,
    uint32_t vc,
    uint32_t use_bypass
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && st != NULL && w_up != NULL && vc < 64u);
    HTP_ASSERT(slot < 2u);
    htp_op_desc_t *d = g_hc_up_descs[wid][slot];
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint64_t woff = (uint64_t) (s * 2048u + vc * 32u) * 256u;
        htp_op_udma_fill0(&d[s], (s + 1u < 4u) ? (void *) &d[s + 1u] : NULL,
            &st->buf[slot][s * 64u], w_up + woff, 8192u, use_bypass, 0u, (s > 0u) ? 1u : 0u);
    }
    htp_op_udma_kick_n(d, 4u);
}

__attribute__((noinline))
static void htp_op_wup_load_bk(
    const htp_vec_u *w_src,
    uint32_t bk,
    htp_vec_u tmp32[32]
) {
    HTP_ASSERT(w_src != NULL && tmp32 != NULL && bk < 2u);
    HTP_ASSERT((((uintptr_t) tmp32) & 127u) == 0u);
    const HVX_Vector x80 = Q6_V_vsplat_R((int32_t) 0x80808080u);
    for (uint32_t i = 0u; i < 16u; ++i) {
        const HVX_Vector a = Q6_V_vxor_VV(w_src[4u * i + 0u + bk].v, x80);
        const HVX_Vector b = Q6_V_vxor_VV(w_src[4u * i + 2u + bk].v, x80);
        const HVX_VectorPair p = Q6_W_vshuff_VVR(b, a, -4);
        tmp32[i].v = Q6_V_lo_W(p);
        tmp32[16u + i].v = Q6_V_hi_W(p);
    }
}

__attribute__((noinline))
static void htp_op_transpose_wup_t32(
    const htp_vec_u *w_src,
    htp_vec_u tmp32[32],
    htp_vec_u dst[64]
) {
    HTP_ASSERT(w_src != NULL && tmp32 != NULL && dst != NULL);
    HTP_ASSERT((((uintptr_t) tmp32) & 127u) == 0u && (((uintptr_t) dst) & 127u) == 0u);
    for (uint32_t bk = 0u; bk < 2u; ++bk) {
        htp_op_wup_load_bk(w_src, bk, tmp32);
        htp_op_t32x32_from_tmp(tmp32, dst + bk * 32u);
    }
}

__attribute__((noinline))
static void htp_op_hc_up_m4_accum_s(
    htp_worker_stage_t *st,
    const float *w_sc_s,
    const int32_t *t_sum128,
    const float *t_sc_mat,
    uint32_t t_sc_stride,
    const uint16_t *normed_f16,
    uint32_t m,
    uint32_t vc,
    uint32_t s
) {
    HTP_ASSERT(st != NULL && w_sc_s != NULL && t_sum128 != NULL && t_sc_mat != NULL);
    HTP_ASSERT(normed_f16 != NULL && s < 4u && vc < 64u);
    const HVX_Vector ws = ((const HVX_UVector *) w_sc_s)[0];
    for (uint32_t j = 0u; j < 4u; ++j) {
        const HVX_Vector d = Q6_Vw_vsub_VwVw(
            st->scratch[j].v, Q6_V_vsplat_R(t_sum128[m + j]));
        const HVX_Vector sc = htp_op_mpy_sf(
            ws, htp_op_splat_f32(t_sc_mat[(uint64_t) (m + j) * t_sc_stride + 4u]));
        const HVX_Vector g = htp_op_sigmoid_vec(htp_op_mpy_sf(Q6_Vsf_equals_Vw(d), sc));
        const HVX_Vector vh = ((const htp_vec_u *) (
            normed_f16 + ((uint64_t) (m + j) * 4u + s) * 2048u))[vc >> 1u].v;
        const HVX_VectorPair np = htp_op_f16_to_f32pair(vh);
        const HVX_Vector nu = ((vc & 1u) != 0u) ? Q6_V_hi_W(np) : Q6_V_lo_W(np);
        if (s == 0u) { st->aux[j].v = htp_op_mpy_sf(g, nu); }
        else {
            st->aux[j].v = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(g, nu), st->aux[j].v));
        }
    }
}

__attribute__((noinline))
static void htp_op_hc_up_t32_m4(
    htp_worker_stage_t *st,
    const htp_vec_u *w_t_vtcm,
    const htp_vec_u wsc_v[4],
    const int8_t *t_i8_mat,
    const int32_t *t_sum128,
    const float *t_sc_mat,
    uint32_t t_sc_stride,
    const uint16_t *normed_f16,
    uint32_t m,
    uint32_t vc,
    float *out_mat
) {
    HTP_ASSERT(st != NULL && w_t_vtcm != NULL && wsc_v != NULL && t_i8_mat != NULL);
    HTP_ASSERT(t_sum128 != NULL && t_sc_mat != NULL && normed_f16 != NULL && out_mat != NULL);
    const uint32_t *t0 = (const uint32_t *) (t_i8_mat + (uint64_t) (m + 0u) * 256u);
    const uint32_t *t1 = (const uint32_t *) (t_i8_mat + (uint64_t) (m + 1u) * 256u);
    const uint32_t *t2 = (const uint32_t *) (t_i8_mat + (uint64_t) (m + 2u) * 256u);
    const uint32_t *t3 = (const uint32_t *) (t_i8_mat + (uint64_t) (m + 3u) * 256u);
    for (uint32_t s = 0u; s < 4u; ++s) {
        htp_op_vrmpy_u8_rb_4tok(w_t_vtcm + s * 64u, t0, t1, t2, t3, 64u, st->scratch);
        htp_op_hc_up_m4_accum_s(st, wsc_v[s].f, t_sum128, t_sc_mat,
            t_sc_stride, normed_f16, m, vc, s);
    }
    const HVX_Vector c25 = htp_op_splat_f32(0.25f);
    for (uint32_t j = 0u; j < 4u; ++j) {
        HVX_UVector *ou = (HVX_UVector *) (out_mat + (uint64_t) (m + j) * 2048u) + vc;
        ou[0] = htp_op_mpy_sf(st->aux[j].v, c25);
    }
}

__attribute__((noinline))
static void htp_op_hc_up_t32_m1(
    htp_worker_stage_t *st,
    const htp_vec_u *w_t_vtcm,
    const htp_vec_u wsc_v[4],
    const int8_t *t_i8_mat,
    const int32_t *t_sum128,
    const float *t_sc_mat,
    uint32_t t_sc_stride,
    const uint16_t *normed_f16,
    uint32_t m,
    uint32_t vc,
    float *out_mat
) {
    HTP_ASSERT(st != NULL && w_t_vtcm != NULL && wsc_v != NULL && t_i8_mat != NULL);
    HTP_ASSERT(t_sum128 != NULL && t_sc_mat != NULL && normed_f16 != NULL && out_mat != NULL);
    const uint32_t *tm = (const uint32_t *) (t_i8_mat + (uint64_t) m * 256u);
    const float t_sc = t_sc_mat[(uint64_t) m * t_sc_stride + 4u];
    const HVX_Vector vt = Q6_V_vsplat_R(t_sum128[m]), vts = htp_op_splat_f32(t_sc);
    for (uint32_t s = 0u; s < 4u; ++s) {
        const htp_vec_u *ws = w_t_vtcm + s * 64u;
        HVX_Vector a = Q6_V_vzero();
        for (uint32_t k = 0u; k < 64u; ++k) {
            a = Q6_Vw_vrmpyacc_VwVubRb(a, ws[k].v, (int32_t) tm[k]);
        }
        const HVX_Vector d = Q6_Vw_vsub_VwVw(a, vt);
        const HVX_Vector g = htp_op_sigmoid_vec(
            htp_op_mpy_sf(Q6_Vsf_equals_Vw(d), htp_op_mpy_sf(wsc_v[s].v, vts)));
        const HVX_Vector vh = ((const htp_vec_u *) (
            normed_f16 + ((uint64_t) m * 4u + s) * 2048u))[vc >> 1u].v;
        const HVX_VectorPair np = htp_op_f16_to_f32pair(vh);
        const HVX_Vector nu = ((vc & 1u) != 0u) ? Q6_V_hi_W(np) : Q6_V_lo_W(np);
        if (s == 0u) { st->aux[0].v = htp_op_mpy_sf(g, nu); }
        else {
            st->aux[0].v = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(g, nu), st->aux[0].v));
        }
    }
    ((HVX_UVector *) (out_mat + (uint64_t) m * 2048u))[vc] =
        htp_op_mpy_sf(st->aux[0].v, htp_op_splat_f32(0.25f));
}

__attribute__((noinline))
static void htp_op_hc_up_combine_t32_vc(
    htp_worker_stage_t *st,
    htp_vec_u *w_t_vtcm,
    const htp_vec_u *w_buf,
    const float *w_sc,
    const int8_t *t_i8_mat,
    const int32_t *t_sum128,
    const float *t_sc_mat,
    uint32_t t_sc_stride,
    const uint16_t *normed_f16,
    uint32_t batch_b,
    uint32_t vc,
    float *out_mat
) {
    HTP_ASSERT(st != NULL && w_t_vtcm != NULL && w_buf != NULL && w_sc != NULL);
    HTP_ASSERT(t_i8_mat != NULL && t_sum128 != NULL && out_mat != NULL && vc < 64u);
    htp_vec_u *wsc_v = w_t_vtcm + 288u;
    for (uint32_t s = 0u; s < 4u; ++s) {
        htp_op_transpose_wup_t32(w_buf + s * 64u, w_t_vtcm + 256u, w_t_vtcm + s * 64u);
        wsc_v[s].v = ((const HVX_UVector *) (w_sc + s * 2048u + vc * 32u))[0];
    }
    uint32_t m = 0u;
    for (; m + 3u < batch_b; m += 4u) {
        htp_op_hc_up_t32_m4(st, w_t_vtcm, wsc_v, t_i8_mat, t_sum128,
            t_sc_mat, t_sc_stride, normed_f16, m, vc, out_mat);
    }
    for (; m < batch_b; ++m) {
        htp_op_hc_up_t32_m1(st, w_t_vtcm, wsc_v, t_i8_mat, t_sum128,
            t_sc_mat, t_sc_stride, normed_f16, m, vc, out_mat);
    }
}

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
) {
    HTP_ASSERT(w_up != NULL && w_sc != NULL && t_i8_mat != NULL && t_sum128 != NULL);
    HTP_ASSERT(st != NULL && w_t_vtcm != NULL && out_mat != NULL && wid < HTP_MAX_WORKERS);
    if (v_begin >= v_end) { return; }
    if (use_udma != 0u) {
        uint32_t slot = 0u;
        htp_op_kick_hc_up_vc(wid, st, 0u, w_up, v_begin, use_bypass);
        htp_op_udma_wait();
        for (uint32_t vc = v_begin; vc < v_end; ++vc) {
            if (vc + 1u < v_end) {
                htp_op_kick_hc_up_vc(wid, st, slot ^ 1u, w_up, vc + 1u, use_bypass);
            }
            htp_op_hc_up_combine_t32_vc(st, w_t_vtcm, st->buf[slot], w_sc, t_i8_mat,
                t_sum128, t_sc_mat, t_sc_stride, normed_f16, batch_b, vc, out_mat);
            if (vc + 1u < v_end) { htp_op_udma_wait(); slot ^= 1u; }
        }
        return;
    }
    for (uint32_t vc = v_begin; vc < v_end; ++vc) {
        for (uint32_t s = 0u; s < 4u; ++s) {
            memcpy(&st->buf[0][s * 64u],
                w_up + (uint64_t) (s * 2048u + vc * 32u) * 256u, 8192u);
        }
        htp_op_hc_up_combine_t32_vc(st, w_t_vtcm, st->buf[0], w_sc, t_i8_mat,
            t_sum128, t_sc_mat, t_sc_stride, normed_f16, batch_b, vc, out_mat);
    }
}

typedef struct {
    const float *w_sc;
    const int8_t *t_i8_mat;
    const float *t_sc_mat;
    uint32_t t_sc_stride;
    const float *hcn;
    uint32_t batch_b;
    float *out_mat;
} htp_hc_sb_args_t;

__attribute__((noinline))
static void htp_op_hc_sb_combine_m(
    const htp_vec_u *scratch,
    const float *hcn_m,
    uint32_t vc,
    float *out_m
) {
    HTP_ASSERT(scratch != NULL && hcn_m != NULL && out_m != NULL && vc < 64u);
    HTP_ASSERT((((uintptr_t) scratch) & 127u) == 0u);
    const HVX_Vector c25 = htp_op_splat_f32(0.25f);
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t s = 0u; s < 4u; ++s) {
        const HVX_Vector nu = ((const HVX_UVector *) (hcn_m + s * 2048u + vc * 32u))[0];
        const HVX_Vector sig = htp_op_sigmoid_vec(scratch[s].v);
        acc = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sig, nu), acc));
    }
    ((HVX_UVector *) (out_m + vc * 32u))[0] = htp_op_mpy_sf(acc, c25);
}

__attribute__((noinline))
static void htp_op_hc_up_combine_sb_vc(
    const htp_vec_u *w_buf,
    htp_vec_u *scratch,
    const htp_hc_sb_args_t *a,
    uint32_t vc
) {
    HTP_ASSERT(w_buf != NULL && scratch != NULL && a != NULL && a->w_sc != NULL);
    HTP_ASSERT(a->t_i8_mat != NULL && a->hcn != NULL && a->out_mat != NULL && vc < 64u);
    for (uint32_t m = 0u; m < a->batch_b; ++m) {
        const HVX_Vector *xv = (const HVX_Vector *) (a->t_i8_mat + (uint64_t) m * 256u);
        const float tsc = a->t_sc_mat[(uint64_t) m * a->t_sc_stride + 4u];
        for (uint32_t s = 0u; s < 4u; ++s) {
            htp_op_k256_32rows_al(&w_buf[s * 64u].v, xv,
                a->w_sc + s * 2048u + vc * 32u, tsc, (float *) &scratch[s]);
        }
        htp_op_hc_sb_combine_m(scratch, a->hcn + (uint64_t) m * 8192u,
            vc, a->out_mat + (uint64_t) m * 2048u);
    }
}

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
) {
    HTP_ASSERT(w_up != NULL && w_sc != NULL && t_i8_mat != NULL && t_sc_mat != NULL);
    HTP_ASSERT(st != NULL && hcn != NULL && out_mat != NULL && wid < HTP_MAX_WORKERS);
    if (v_begin >= v_end || batch_b == 0u) { return; }
    const htp_hc_sb_args_t args = {
        w_sc, t_i8_mat, t_sc_mat, t_sc_stride, hcn, batch_b, out_mat
    };
    if (use_udma != 0u) {
        uint32_t slot = 0u;
        htp_op_kick_hc_up_vc(wid, st, 0u, w_up, v_begin, use_bypass);
        htp_op_udma_wait();
        for (uint32_t vc = v_begin; vc < v_end; ++vc) {
            if (vc + 1u < v_end) {
                htp_op_kick_hc_up_vc(wid, st, slot ^ 1u, w_up, vc + 1u, use_bypass);
            }
            htp_op_hc_up_combine_sb_vc(st->buf[slot], st->scratch, &args, vc);
            if (vc + 1u < v_end) { htp_op_udma_wait(); slot ^= 1u; }
        }
        return;
    }
    for (uint32_t vc = v_begin; vc < v_end; ++vc) {
        for (uint32_t s = 0u; s < 4u; ++s) {
            memcpy(&st->buf[0][s * 64u],
                w_up + (uint64_t) (s * 2048u + vc * 32u) * 256u, 8192u);
        }
        htp_op_hc_up_combine_sb_vc(st->buf[0], st->scratch, &args, vc);
    }
}

static inline HVX_Vector htp_op_f16_acc_qp(HVX_Vector a, HVX_VectorPair p) {
    HTP_ASSERT(sizeof(HVX_VectorPair) == 256u && sizeof(HVX_Vector) == 128u);
    return Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_V_lo_W(p)), Q6_V_hi_W(p));
}

__attribute__((noinline))
static void htp_op_f16_dot_2x4_hvx(
    const HVX_UVector *w0,
    const HVX_UVector *w1,
    const HVX_UVector *x0,
    const HVX_UVector *x1,
    const HVX_UVector *x2,
    const HVX_UVector *x3,
    uint32_t nh,
    float out0[4],
    float out1[4]
) {
    HTP_ASSERT(w0 != NULL && w1 != NULL && x0 != NULL && x1 != NULL);
    HTP_ASSERT(x2 != NULL && x3 != NULL && nh > 0u && out0 != NULL && out1 != NULL);
    const HVX_Vector fw0 = w0[0], fw1 = w1[0];
    const HVX_Vector fx0 = x0[0], fx1 = x1[0], fx2 = x2[0], fx3 = x3[0];
    const HVX_VectorPair z00 = Q6_Wqf32_vmpy_VhfVhf(fw0, fx0);
    const HVX_VectorPair z01 = Q6_Wqf32_vmpy_VhfVhf(fw0, fx1);
    const HVX_VectorPair z02 = Q6_Wqf32_vmpy_VhfVhf(fw0, fx2);
    const HVX_VectorPair z03 = Q6_Wqf32_vmpy_VhfVhf(fw0, fx3);
    const HVX_VectorPair z10 = Q6_Wqf32_vmpy_VhfVhf(fw1, fx0);
    const HVX_VectorPair z11 = Q6_Wqf32_vmpy_VhfVhf(fw1, fx1);
    const HVX_VectorPair z12 = Q6_Wqf32_vmpy_VhfVhf(fw1, fx2);
    const HVX_VectorPair z13 = Q6_Wqf32_vmpy_VhfVhf(fw1, fx3);
    HVX_Vector a00 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(z00), Q6_V_hi_W(z00));
    HVX_Vector a01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(z01), Q6_V_hi_W(z01));
    HVX_Vector a02 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(z02), Q6_V_hi_W(z02));
    HVX_Vector a03 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(z03), Q6_V_hi_W(z03));
    HVX_Vector a10 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(z10), Q6_V_hi_W(z10));
    HVX_Vector a11 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(z11), Q6_V_hi_W(z11));
    HVX_Vector a12 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(z12), Q6_V_hi_W(z12));
    HVX_Vector a13 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(z13), Q6_V_hi_W(z13));
    for (uint32_t v = 1u; v < nh; ++v) {
        const HVX_Vector vw0 = w0[v], vw1 = w1[v];
        const HVX_Vector vx0 = x0[v], vx1 = x1[v], vx2 = x2[v], vx3 = x3[v];
        a00 = htp_op_f16_acc_qp(a00, Q6_Wqf32_vmpy_VhfVhf(vw0, vx0));
        a01 = htp_op_f16_acc_qp(a01, Q6_Wqf32_vmpy_VhfVhf(vw0, vx1));
        a02 = htp_op_f16_acc_qp(a02, Q6_Wqf32_vmpy_VhfVhf(vw0, vx2));
        a03 = htp_op_f16_acc_qp(a03, Q6_Wqf32_vmpy_VhfVhf(vw0, vx3));
        a10 = htp_op_f16_acc_qp(a10, Q6_Wqf32_vmpy_VhfVhf(vw1, vx0));
        a11 = htp_op_f16_acc_qp(a11, Q6_Wqf32_vmpy_VhfVhf(vw1, vx1));
        a12 = htp_op_f16_acc_qp(a12, Q6_Wqf32_vmpy_VhfVhf(vw1, vx2));
        a13 = htp_op_f16_acc_qp(a13, Q6_Wqf32_vmpy_VhfVhf(vw1, vx3));
    }
    htp_op_hsum4_f32_hvx(Q6_Vsf_equals_Vqf32(a00), Q6_Vsf_equals_Vqf32(a01),
        Q6_Vsf_equals_Vqf32(a02), Q6_Vsf_equals_Vqf32(a03), out0);
    htp_op_hsum4_f32_hvx(Q6_Vsf_equals_Vqf32(a10), Q6_Vsf_equals_Vqf32(a11),
        Q6_Vsf_equals_Vqf32(a12), Q6_Vsf_equals_Vqf32(a13), out1);
}

__attribute__((noinline))
static void htp_op_f16_eval_b_batch(
    const HVX_UVector *buf,
    const uint16_t *x_f16_mat,
    uint32_t cols,
    uint32_t batch_b,
    uint32_t r_off,
    uint32_t cur_b,
    htp_vec_u *scratch,
    float *out_mat,
    uint32_t out_stride
) {
    HTP_ASSERT(buf != NULL && x_f16_mat != NULL && scratch != NULL && out_mat != NULL);
    HTP_ASSERT(cols >= 64u && (cols % 64u) == 0u && batch_b > 0u && cur_b > 0u);
    const uint32_t nh = cols / 64u;
    uint32_t m = 0u;
    for (; m + 3u < batch_b; m += 4u) {
        const HVX_UVector *x0 = (const HVX_UVector *) (x_f16_mat + (uint64_t) (m + 0u) * cols);
        const HVX_UVector *x1 = x0 + nh, *x2 = x0 + 2u * nh, *x3 = x0 + 3u * nh;
        uint32_t r = 0u;
        for (; r + 1u < cur_b; r += 2u) {
            float o0[4], o1[4];
            htp_op_f16_dot_2x4_hvx(buf + (uint64_t) r * nh, buf + (uint64_t) (r + 1u) * nh,
                x0, x1, x2, x3, nh, o0, o1);
            for (uint32_t j = 0u; j < 4u; ++j) {
                float *dst = out_mat + (uint64_t) (m + j) * out_stride + r_off + r;
                dst[0] = o0[j]; dst[1] = o1[j];
            }
        }
        for (; r < cur_b; ++r) {
            const HVX_UVector *wr = buf + (uint64_t) r * nh;
            out_mat[(uint64_t) (m + 0u) * out_stride + r_off + r] =
                htp_op_dot1_f16_hvx(wr, x0, nh, scratch);
            out_mat[(uint64_t) (m + 1u) * out_stride + r_off + r] =
                htp_op_dot1_f16_hvx(wr, x1, nh, scratch);
            out_mat[(uint64_t) (m + 2u) * out_stride + r_off + r] =
                htp_op_dot1_f16_hvx(wr, x2, nh, scratch);
            out_mat[(uint64_t) (m + 3u) * out_stride + r_off + r] =
                htp_op_dot1_f16_hvx(wr, x3, nh, scratch);
        }
    }
    for (; m < batch_b; ++m) {
        htp_op_f16_eval_batch(buf, (const HVX_UVector *) (x_f16_mat + (uint64_t) m * cols),
            nh, cur_b, scratch, out_mat + (uint64_t) m * out_stride + r_off);
    }
}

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
) {
    HTP_ASSERT(w_mat != NULL && x_f16_mat != NULL && out_mat != NULL);
    HTP_ASSERT(wid < HTP_MAX_WORKERS && cols >= 64u && (cols % 64u) == 0u);
    if (r_begin >= r_end || batch_b == 0u) { return; }
    const uint32_t r_bytes = cols * 2u;
    if (st != NULL && use_udma != 0u && r_bytes <= 65536u) {
        uint32_t batch = 65536u / r_bytes, slot = 0u;
        batch = (batch > 128u) ? 128u : batch;
        const uint32_t b0 = (r_end - r_begin < batch) ? (r_end - r_begin) : batch;
        htp_op_udma_copy_1d(wid, st->buf[0], w_mat + (uint64_t) r_begin * cols,
            b0 * r_bytes, use_bypass, 0u);
        for (uint32_t r = r_begin; r < r_end; r += batch) {
            const uint32_t cur_b = (r_end - r < batch) ? (r_end - r) : batch;
            const uint32_t nr = r + cur_b;
            const uint32_t nb = (nr < r_end)
                ? (((r_end - nr) < batch) ? (r_end - nr) : batch) : 0u;
            if (nb != 0u) {
                htp_op_desc_t *d = &g_op_descs[wid][slot ^ 1u];
                htp_op_udma_fill0(d, NULL, st->buf[slot ^ 1u],
                    w_mat + (uint64_t) nr * cols, nb * r_bytes, use_bypass, 0u, 0u);
                htp_op_udma_kick_n(d, 1u);
            }
            htp_op_f16_eval_b_batch((const HVX_UVector *) st->buf[slot], x_f16_mat,
                cols, batch_b, r, cur_b, &st->scratch[0], out_mat, out_stride);
            if (nb != 0u) { htp_op_udma_wait(); slot ^= 1u; }
        }
        return;
    }
    htp_vec_u tmp;
    htp_vec_u *sp = (st != NULL) ? &st->scratch[0] : &tmp;
    for (uint32_t r = r_begin; r < r_end; ++r) {
        htp_op_f16_eval_b_batch((const HVX_UVector *) (w_mat + (uint64_t) r * cols),
            x_f16_mat, cols, batch_b, r, 1u, sp, out_mat, out_stride);
    }
}

static inline void htp_op_udma_fill2d(
    htp_op_desc_t *d,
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
    HTP_ASSERT(rw > 0u && rh > 0u && rw < 65536u && ss < 65536u && ds < 65536u);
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

static inline void htp_op_udma_kick_chain(htp_op_desc_t *d0, uint32_t cnt) {
    HTP_ASSERT(d0 != NULL && cnt >= 1u && cnt <= 16u);
    HTP_ASSERT((((uintptr_t) d0) & 63u) == 0u);
    for (uint32_t i = 0u; i < cnt; i += 2u) { Q6_dccleana_A(&d0[i]); }
    __asm__ volatile("syncht" ::: "memory");
    Q6_dmstart_A(d0);
}

__attribute__((noinline))
static void htp_op_gdn_conv4_unpack_w(
    const HVX_UVector *cwu,
    HVX_Vector *w0p,
    HVX_Vector *w1p,
    HVX_Vector *w2p,
    HVX_Vector *w3p,
    uint32_t v_cnt
) {
    HTP_ASSERT(cwu != NULL && w0p != NULL && w1p != NULL && w2p != NULL && w3p != NULL);
    HTP_ASSERT(v_cnt >= 1u && v_cnt <= 32u);
    for (uint32_t v = 0u; v < v_cnt; ++v) {
        const HVX_VectorPair d01 = Q6_W_vdeal_VVR(cwu[4u * v + 1u], cwu[4u * v + 0u], -4);
        const HVX_VectorPair d23 = Q6_W_vdeal_VVR(cwu[4u * v + 3u], cwu[4u * v + 2u], -4);
        const HVX_VectorPair w02 = Q6_W_vdeal_VVR(Q6_V_lo_W(d23), Q6_V_lo_W(d01), -4);
        const HVX_VectorPair w13 = Q6_W_vdeal_VVR(Q6_V_hi_W(d23), Q6_V_hi_W(d01), -4);
        w0p[v] = Q6_V_lo_W(w02);
        w1p[v] = Q6_V_lo_W(w13);
        w2p[v] = Q6_V_hi_W(w02);
        w3p[v] = Q6_V_hi_W(w13);
    }
}

__attribute__((noinline))
static void htp_op_silu_inplace_aligned_x2(HVX_Vector *buf, uint32_t nv) {
    HTP_ASSERT(buf != NULL && nv >= 1u && (((uintptr_t) buf) & 127u) == 0u);
    uint32_t v = 0u;
    for (; v + 1u < nv; v += 2u) {
        const HVX_VectorPair sv = htp_op_silu_vec_x2(buf[v], buf[v + 1u]);
        buf[v + 0u] = Q6_V_lo_W(sv);
        buf[v + 1u] = Q6_V_hi_W(sv);
    }
    if (v < nv) {
        buf[v] = htp_op_silu_vec(buf[v]);
    }
}

__attribute__((noinline))
static void htp_op_silu_inplace_x2(HVX_UVector *buf, uint32_t nv) {
    HTP_ASSERT(buf != NULL && nv >= 1u && sizeof(HVX_Vector) == 128u);
    uint32_t v = 0u;
    for (; v + 1u < nv; v += 2u) {
        const HVX_VectorPair sv = htp_op_silu_vec_x2(buf[v], buf[v + 1u]);
        buf[v + 0u] = Q6_V_lo_W(sv);
        buf[v + 1u] = Q6_V_hi_W(sv);
    }
    if (v < nv) {
        buf[v] = htp_op_silu_vec(buf[v]);
    }
}

static void htp_op_gdn_conv4_v_unaligned(
    const HVX_Vector *w0p,
    const HVX_Vector *w1p,
    const HVX_Vector *w2p,
    const HVX_Vector *w3p,
    HVX_UVector *buf_m,
    uint32_t row_stride_v,
    HVX_Vector *h0p,
    HVX_Vector *h1p,
    HVX_Vector *h2p,
    uint32_t mb,
    uint32_t v_cnt
) {
    HTP_ASSERT(w0p != NULL && w1p != NULL && w2p != NULL && w3p != NULL);
    HTP_ASSERT(buf_m != NULL && h0p != NULL && h1p != NULL && h2p != NULL);
    for (uint32_t m = 0u; m < mb; ++m) {
        HVX_UVector *row = buf_m + (uint64_t) m * row_stride_v;
        for (uint32_t v = 0u; v < v_cnt; ++v) {
            const HVX_Vector cx = row[v], h0 = h0p[v], h1 = h1p[v], h2 = h2p[v];
            HVX_Vector a = htp_op_mpy_sf(cx, w3p[v]);
            a = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(h0, w0p[v]), a));
            a = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(h1, w1p[v]), a));
            a = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(h2, w2p[v]), a));
            row[v] = a;
            h0p[v] = h1;
            h1p[v] = h2;
            h2p[v] = cx;
        }
    }
}

__attribute__((noinline))
static void htp_op_gdn_conv4_v_loop(
    const HVX_Vector *w0p,
    const HVX_Vector *w1p,
    const HVX_Vector *w2p,
    const HVX_Vector *w3p,
    HVX_UVector *buf_m,
    uint32_t row_stride_v,
    HVX_Vector *h0p,
    HVX_Vector *h1p,
    HVX_Vector *h2p,
    uint32_t mb,
    uint32_t v_cnt
) {
    HTP_ASSERT(w0p != NULL && w1p != NULL && w2p != NULL && w3p != NULL);
    HTP_ASSERT(buf_m != NULL && h0p != NULL && h1p != NULL && h2p != NULL);
    HTP_ASSERT(mb >= 1u && v_cnt >= 1u && v_cnt <= 32u);
    if ((((uintptr_t) buf_m) & 127u) == 0u && (row_stride_v * 128u) != 0u) {
        HVX_Vector *bv = (HVX_Vector *) buf_m;
        for (uint32_t m = 0u; m < mb; ++m) {
            HVX_Vector *row = bv + (uint64_t) m * row_stride_v;
            for (uint32_t v = 0u; v < v_cnt; ++v) {
                const HVX_Vector cx = row[v], h0 = h0p[v], h1 = h1p[v], h2 = h2p[v];
                HVX_Vector a = htp_op_mpy_sf(cx, w3p[v]);
                a = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(h0, w0p[v]), a));
                a = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(h1, w1p[v]), a));
                a = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(h2, w2p[v]), a));
                row[v] = a;
                h0p[v] = h1;
                h1p[v] = h2;
                h2p[v] = cx;
            }
        }
    } else {
        htp_op_gdn_conv4_v_unaligned(w0p, w1p, w2p, w3p, buf_m, row_stride_v,
            h0p, h1p, h2p, mb, v_cnt);
    }
    if (row_stride_v == v_cnt) {
        if ((((uintptr_t) buf_m) & 127u) == 0u) {
            htp_op_silu_inplace_aligned_x2((HVX_Vector *) buf_m, mb * v_cnt);
        } else {
            htp_op_silu_inplace_x2(buf_m, mb * v_cnt);
        }
    } else {
        for (uint32_t m = 0u; m < mb; ++m) {
            htp_op_silu_inplace_x2(buf_m + (uint64_t) m * row_stride_v, v_cnt);
        }
    }
}

__attribute__((noinline))
static void htp_op_gdn_conv4_udma_vb(
    uint32_t wid,
    htp_worker_stage_t *st,
    float *proj_mat,
    uint32_t proj_stride,
    float *ch,
    const float *cw,
    uint32_t conv_dim,
    uint32_t batch_b,
    uint32_t vb,
    uint32_t v_cnt,
    uint32_t use_bypass
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && st != NULL && proj_mat != NULL && ch != NULL);
    HTP_ASSERT(cw != NULL && v_cnt >= 1u && v_cnt <= 32u && proj_stride * 4u < 65536u);
    const uint32_t c_bytes = v_cnt * 128u, ss = proj_stride * 4u;
    htp_op_desc_t *d = g_op_descs[wid], *cd = g_conv_descs[wid];
    htp_op_udma_fill0(&d[0], &d[1], &st->buf[0][256], cw + vb * 128u, v_cnt * 512u,
        use_bypass, 0u, 0u);
    htp_op_udma_fill0(&d[1], &d[2], &st->buf[0][132], ch + vb * 32u, c_bytes,
        use_bypass, 0u, 0u);
    htp_op_udma_fill0(&d[2], &d[3], &st->buf[0][165], ch + conv_dim + vb * 32u, c_bytes,
        use_bypass, 0u, 0u);
    htp_op_udma_fill0(&d[3], NULL, &st->buf[0][198], ch + 2u * conv_dim + vb * 32u,
        c_bytes, use_bypass, 0u, 0u);
    htp_op_udma_kick_n(&d[0], 4u);
    htp_op_udma_wait();
    htp_op_gdn_conv4_unpack_w((const HVX_UVector *) &st->buf[0][256], &st->buf[0][0].v,
        &st->buf[0][33].v, &st->buf[0][66].v, &st->buf[0][99].v, v_cnt);
    htp_vec_u *sbuf[3] = {&st->buf[0][256], &st->buf[1][0], &st->buf[1][256]};
    const uint32_t mb0 = (batch_b < 8u) ? batch_b : 8u;
    htp_op_udma_fill2d(&cd[0], NULL, sbuf[0], proj_mat + vb * 32u, c_bytes, mb0, ss, c_bytes,
        use_bypass, 0u);
    htp_op_udma_kick_chain(cd, 1u);
    htp_op_udma_wait();
    uint32_t cur_s = 0u, prev_s = 0u, has_prev = 0u, prev_m0 = 0u, prev_mb = 0u;
    for (uint32_t m0 = 0u; m0 < batch_b; m0 += 8u) {
        const uint32_t mb = (batch_b - m0 < 8u) ? (batch_b - m0) : 8u;
        const uint32_t nxt_m0 = m0 + 8u;
        const uint32_t nxt_mb = (nxt_m0 < batch_b)
            ? ((batch_b - nxt_m0 < 8u) ? (batch_b - nxt_m0) : 8u) : 0u;
        const uint32_t nxt_s = (cur_s + 1u == 3u) ? 0u : (cur_s + 1u);
        uint32_t nd = 0u;
        if (has_prev != 0u) {
            htp_op_udma_fill2d(&cd[nd++], NULL,
                proj_mat + (uint64_t) prev_m0 * proj_stride + vb * 32u,
                sbuf[prev_s], c_bytes, prev_mb, c_bytes, ss, 0u, use_bypass);
        }
        if (nxt_mb != 0u) {
            if (nd > 0u) { cd[nd - 1u].t1.next = &cd[nd]; }
            htp_op_udma_fill2d(&cd[nd++], NULL, sbuf[nxt_s],
                proj_mat + (uint64_t) nxt_m0 * proj_stride + vb * 32u,
                c_bytes, nxt_mb, ss, c_bytes, use_bypass, 0u);
        }
        if (nd > 0u) { htp_op_udma_kick_chain(cd, nd); }
        htp_op_gdn_conv4_v_loop(&st->buf[0][0].v, &st->buf[0][33].v, &st->buf[0][66].v,
            &st->buf[0][99].v, (HVX_UVector *) sbuf[cur_s], v_cnt,
            &st->buf[0][132].v, &st->buf[0][165].v, &st->buf[0][198].v, mb, v_cnt);
        if (nd > 0u) { htp_op_udma_wait(); }
        prev_s = cur_s; prev_m0 = m0; prev_mb = mb; has_prev = 1u; cur_s = nxt_s;
    }
    uint32_t nf = 0u;
    if (has_prev != 0u) {
        htp_op_udma_fill2d(&cd[nf++], &cd[1],
            proj_mat + (uint64_t) prev_m0 * proj_stride + vb * 32u,
            sbuf[prev_s], c_bytes, prev_mb, c_bytes, ss, 0u, use_bypass);
    }
    htp_op_udma_fill0(&cd[nf], &cd[nf + 1u], ch + vb * 32u, &st->buf[0][132], c_bytes,
        0u, use_bypass, 0u);
    htp_op_udma_fill0(&cd[nf + 1u], &cd[nf + 2u], ch + conv_dim + vb * 32u, &st->buf[0][165],
        c_bytes, 0u, use_bypass, 0u);
    htp_op_udma_fill0(&cd[nf + 2u], NULL, ch + 2u * conv_dim + vb * 32u, &st->buf[0][198],
        c_bytes, 0u, use_bypass, 0u);
    htp_op_udma_kick_chain(cd, nf + 3u);
    htp_op_udma_wait();
}

__attribute__((noinline))
static void htp_op_gdn_conv4_b_core(
    htp_worker_stage_t *st,
    const HVX_UVector *cwu,
    float *proj_mat,
    uint32_t proj_stride,
    HVX_UVector *h0p,
    HVX_UVector *h1p,
    HVX_UVector *h2p,
    uint32_t batch_b,
    uint32_t vb,
    uint32_t v_cnt
) {
    HTP_ASSERT(st != NULL && cwu != NULL && proj_mat != NULL);
    HTP_ASSERT(h0p != NULL && h1p != NULL && h2p != NULL);
    HTP_ASSERT(batch_b > 0u && v_cnt > 0u && v_cnt <= 32u && (proj_stride % 32u) == 0u);
    htp_op_gdn_conv4_unpack_w(cwu, &st->buf[0][0].v, &st->buf[0][33].v,
        &st->buf[0][66].v, &st->buf[0][99].v, v_cnt);
    for (uint32_t v = 0u; v < v_cnt; ++v) {
        st->buf[0][132u + v].v = h0p[v];
        st->buf[0][165u + v].v = h1p[v];
        st->buf[0][198u + v].v = h2p[v];
    }
    const uint32_t ps_v = proj_stride / 32u;
    for (uint32_t m0 = 0u; m0 < batch_b; m0 += 8u) {
        const uint32_t mb = (batch_b - m0 < 8u) ? (batch_b - m0) : 8u;
        htp_op_gdn_conv4_v_loop(&st->buf[0][0].v, &st->buf[0][33].v, &st->buf[0][66].v,
            &st->buf[0][99].v, (HVX_UVector *) (proj_mat + (uint64_t) m0 * proj_stride + vb * 32u),
            ps_v, &st->buf[0][132].v, &st->buf[0][165].v, &st->buf[0][198].v, mb, v_cnt);
    }
    for (uint32_t v = 0u; v < v_cnt; ++v) {
        h0p[v] = st->buf[0][132u + v].v;
        h1p[v] = st->buf[0][165u + v].v;
        h2p[v] = st->buf[0][198u + v].v;
    }
}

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
) {
    HTP_ASSERT(proj_mat != NULL && ch != NULL && cw != NULL && wid < HTP_MAX_WORKERS);
    HTP_ASSERT(st != NULL && conv_dim > 0u && (conv_dim % 32u) == 0u && batch_b > 0u);
    if (v_begin >= v_end) { return; }
    for (uint32_t vb = v_begin; vb < v_end; vb += 32u) {
        const uint32_t v_cnt = (v_end - vb < 32u) ? (v_end - vb) : 32u;
        if (use_udma != 0u && proj_stride * 4u < 65536u) {
            htp_op_gdn_conv4_udma_vb(wid, st, proj_mat, proj_stride, ch, cw,
                conv_dim, batch_b, vb, v_cnt, use_bypass);
        } else {
            htp_op_gdn_conv4_b_core(st, (const HVX_UVector *) (cw + vb * 128u), proj_mat,
                proj_stride, (HVX_UVector *) (ch + vb * 32u),
                (HVX_UVector *) (ch + conv_dim + vb * 32u),
                (HVX_UVector *) (ch + 2u * conv_dim + vb * 32u), batch_b, vb, v_cnt);
        }
    }
}

__attribute__((noinline))
static void htp_op_gdn_prep_kh_cache_b(
    uint32_t wid,
    htp_worker_stage_t *st,
    const htp_gdn_b_args_t *a,
    uint32_t *cached_kh,
    uint32_t h
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && st != NULL && a != NULL && cached_kh != NULL);
    HTP_ASSERT(a->batch_b <= HTP_MTP_MAX_VERIFY && h < a->vh_tot);
    const uint32_t kh = h / (a->vh_tot / a->kh_tot);
    if (kh == *cached_kh) { return; }
    const uint32_t hd = a->hd, k_dim = a->kh_tot * hd;
    for (uint32_t m = 0u; m < a->batch_b; ++m) {
        const float *pm = a->proj_mat + (uint64_t) m * a->proj_stride;
        htp_op_gdn_prep_qk_to(st, pm + kh * hd, pm + k_dim + kh * hd, hd, a->eps,
            g_gdn_qk_b_l1[wid][m]);
    }
    *cached_kh = kh;
}

__attribute__((noinline))
static void htp_op_gdn_run_head_slice_b(
    uint32_t wid,
    htp_worker_stage_t *st,
    const htp_gdn_b_args_t *a,
    htp_vec_u *s_buf,
    uint32_t h,
    uint32_t m_start,
    uint32_t use_b_l1
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && st != NULL && a != NULL && s_buf != NULL);
    HTP_ASSERT(h < a->vh_tot && (a->hd == 64u || a->hd == 128u));
    const uint32_t hd = a->hd, nv = hd / 32u;
    const uint32_t k_dim = a->kh_tot * hd, v_dim = a->vh_tot * hd;
    const uint32_t kh = h / (a->vh_tot / a->kh_tot);
    for (uint32_t m = m_start; m < a->batch_b; ++m) {
        const float *pm = a->proj_mat + (uint64_t) m * a->proj_stride;
        const float *abm = a->ab_mat + (uint64_t) m * a->ab_stride;
        float *om = a->out_mat + (uint64_t) m * a->out_stride;
        const uint32_t *kn_l1 = (use_b_l1 != 0u) ? g_gdn_qk_b_l1[wid][m][1] : g_gdn_qk_l1[wid][1];
        const uint32_t *qn_l1 = (use_b_l1 != 0u) ? g_gdn_qk_b_l1[wid][m][0] : g_gdn_qk_l1[wid][0];
        if (use_b_l1 == 0u) {
            htp_op_gdn_prep_qk(wid, st, pm + kh * hd, pm + k_dim + kh * hd, nv, hd, a->eps);
        }
        const float dec = htp_expf_pure(
            -htp_expf_pure(a->alog[h]) * htp_softplusf_pure(abm[h] + a->dtb[h]));
        const float bet = htp_sigmoidf_pure(abm[a->vh_tot + h]);
        const HVX_UVector *vu = (const HVX_UVector *) (pm + 2u * k_dim + h * hd);
        if (hd == 128u) {
            htp_op_gdn_passes_4(s_buf, kn_l1, qn_l1, vu, dec, bet, &st->aux[0]);
        } else {
            htp_op_gdn_passes_2(s_buf, kn_l1, qn_l1, vu, dec, bet, &st->aux[0]);
        }
        htp_op_gdn_out_norm_gate(st, a->onorm, pm + 2u * k_dim + v_dim + h * hd,
            a->eps, hd, nv, a->use_sigmoid_gate, om + h * hd);
    }
}

void htp_op_gdn_tail_b_hvx(
    uint32_t wid,
    htp_worker_stage_t *st,
    const htp_gdn_b_args_t *a,
    uint32_t h,
    uint32_t m_start,
    float *s_vtcm
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && st != NULL && a != NULL && s_vtcm != NULL);
    HTP_ASSERT(m_start <= a->batch_b && h < a->vh_tot);
    htp_op_gdn_run_head_slice_b(wid, st, a, (htp_vec_u *) s_vtcm, h, m_start, 0u);
}

__attribute__((noinline))
static void htp_op_gdn_run_head_b(
    uint32_t wid,
    htp_worker_stage_t *st,
    const htp_gdn_b_args_t *a,
    uint32_t slot,
    uint32_t h,
    uint32_t use_b_l1
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && st != NULL && a != NULL && slot < 2u);
    HTP_ASSERT(h < a->vh_tot && (a->hd == 64u || a->hd == 128u));
    htp_op_gdn_run_head_slice_b(wid, st, a, st->buf[slot], h, 0u, use_b_l1);
}

void htp_op_gdn_vh_range_b_hvx(
    uint32_t wid,
    htp_worker_stage_t *st,
    const htp_gdn_b_args_t *a
) {
    HTP_ASSERT(st != NULL && a != NULL && wid < HTP_MAX_WORKERS);
    HTP_ASSERT(a->kh_tot > 0u && a->vh_tot >= a->kh_tot && a->batch_b > 0u);
    if (a->h_begin >= a->h_end) { return; }
    const uint32_t hd = a->hd, nv = hd / 32u, s_vecs = hd * nv;
    const uint32_t s_elts = hd * hd, s_bytes = s_elts * 4u, bp = a->use_bypass;
    const uint32_t use_b_l1 = (a->batch_b <= HTP_MTP_MAX_VERIFY) ? 1u : 0u;
    uint32_t cached_kh = 0xFFFFFFFFu;
    if (a->use_udma == 0u) {
        for (uint32_t h = a->h_begin; h < a->h_end; ++h) {
            float *s_ddr = a->s_base + (uint64_t) h * s_elts;
            htp_op_gdn_copy_vecs((float *) st->buf[0], s_ddr, s_vecs);
            if (use_b_l1 != 0u) { htp_op_gdn_prep_kh_cache_b(wid, st, a, &cached_kh, h); }
            htp_op_gdn_run_head_b(wid, st, a, 0u, h, use_b_l1);
            htp_op_gdn_copy_vecs(s_ddr, (const float *) st->buf[0], s_vecs);
        }
        return;
    }
    htp_op_desc_t *d = g_op_descs[wid];
    uint32_t slot = 0u;
    htp_op_udma_fill0(&d[0], NULL, st->buf[0], a->s_base + (uint64_t) a->h_begin * s_elts,
        s_bytes, bp, 0u, 0u);
    htp_op_udma_kick_n(&d[0], 1u);
    if (use_b_l1 != 0u) { htp_op_gdn_prep_kh_cache_b(wid, st, a, &cached_kh, a->h_begin); }
    htp_op_udma_wait();
    for (uint32_t h = a->h_begin; h < a->h_end; ++h) {
        const uint32_t os = slot ^ 1u, has_next = (h + 1u < a->h_end) ? 1u : 0u;
        const uint32_t has_prev = (h > a->h_begin) ? 1u : 0u;
        if (has_next != 0u && has_prev != 0u) {
            htp_op_udma_fill0(&d[0], &d[1], a->s_base + (uint64_t) (h - 1u) * s_elts,
                st->buf[os], s_bytes, 0u, bp, 1u);
            htp_op_udma_fill0(&d[1], NULL, st->buf[os], a->s_base + (uint64_t) (h + 1u) * s_elts,
                s_bytes, bp, 0u, 1u);
            htp_op_udma_kick_n(&d[0], 2u);
        } else if (has_next != 0u) {
            htp_op_udma_fill0(&d[0], NULL, st->buf[os], a->s_base + (uint64_t) (h + 1u) * s_elts,
                s_bytes, bp, 0u, 0u);
            htp_op_udma_kick_n(&d[0], 1u);
        } else if (has_prev != 0u) {
            htp_op_udma_fill0(&d[0], NULL, a->s_base + (uint64_t) (h - 1u) * s_elts,
                st->buf[os], s_bytes, 0u, bp, 0u);
            htp_op_udma_kick_n(&d[0], 1u);
        }
        if (use_b_l1 != 0u) { htp_op_gdn_prep_kh_cache_b(wid, st, a, &cached_kh, h); }
        htp_op_gdn_run_head_b(wid, st, a, slot, h, use_b_l1);
        if (has_next == 0u) {
            if (has_prev != 0u) { htp_op_udma_wait(); }
            htp_op_udma_fill0(&d[0], NULL, a->s_base + (uint64_t) h * s_elts,
                st->buf[slot], s_bytes, 0u, bp, 0u);
            htp_op_udma_kick_n(&d[0], 1u);
        }
        htp_op_udma_wait();
        if (has_next != 0u) { slot = os; }
    }
}

__attribute__((noinline))
static void htp_op_qsa_gqa_qk_dots(
    htp_worker_stage_t *st,
    const htp_qsa_gqa_b_args_t *a,
    uint32_t t,
    float sc[4]
) {
    HTP_ASSERT(st != NULL && a != NULL && sc != NULL);
    HTP_ASSERT(a->g_cnt >= 1u && a->g_cnt <= 4u && (a->hd % 64u) == 0u);
    const uint32_t nb = a->hd / 64u;
    const uint64_t off = (uint64_t) t * a->kv_dim + a->kvh * a->hd;
    HVX_Vector d0 = Q6_V_vzero(), d1 = Q6_V_vzero(), d2 = Q6_V_vzero(), d3 = Q6_V_vzero();
    const htp_vec_u *q0 = &st->buf[0][32u], *q1 = &st->buf[0][40u];
    const htp_vec_u *q2 = &st->buf[0][48u], *q3 = &st->buf[0][56u];
    #pragma nounroll
    for (uint32_t p = 0u; p < nb; ++p) {
        const HVX_VectorPair ek = (a->kv_int8 == 0u)
            ? htp_op_f16_to_f32pair(((const HVX_UVector *) ((const uint16_t *) a->kc + off))[p])
            : htp_op_dequant_blk64_i8((const int8_t *) a->kc + off + p * 64u,
                a->ks[(uint64_t) t * (a->kv_dim / 64u) + a->kvh * nb + p]);
        const HVX_Vector kl = Q6_V_lo_W(ek), kh = Q6_V_hi_W(ek);
        d0 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(q0[2u * p].v, kl), d0));
        d0 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(q0[2u * p + 1u].v, kh), d0));
        if (a->g_cnt > 1u) {
            d1 = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(q1[2u * p].v, kl), d1));
            d1 = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(q1[2u * p + 1u].v, kh), d1));
        }
        if (a->g_cnt > 2u) {
            d2 = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(q2[2u * p].v, kl), d2));
            d2 = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(q2[2u * p + 1u].v, kh), d2));
        }
        if (a->g_cnt > 3u) {
            d3 = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(q3[2u * p].v, kl), d3));
            d3 = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(q3[2u * p + 1u].v, kh), d3));
        }
    }
    htp_op_hsum4_f32_hvx(d0, d1, d2, d3, sc);
    for (uint32_t g = 0u; g < a->g_cnt; ++g) { sc[g] *= a->scale; }
}

__attribute__((noinline))
static void htp_op_qsa_gqa_v_accum(
    htp_worker_stage_t *st,
    const htp_qsa_gqa_b_args_t *a,
    uint32_t t,
    const float alpha[4],
    const float pv[4]
) {
    HTP_ASSERT(st != NULL && a != NULL && alpha != NULL && pv != NULL);
    HTP_ASSERT(a->g_cnt >= 1u && a->g_cnt <= 4u && (a->hd % 64u) == 0u);
    const uint32_t nb = a->hd / 64u;
    const uint64_t off = (uint64_t) t * a->kv_dim + a->kvh * a->hd;
    #pragma nounroll
    for (uint32_t p = 0u; p < nb; ++p) {
        const HVX_VectorPair ev = (a->kv_int8 == 0u)
            ? htp_op_f16_to_f32pair(((const HVX_UVector *) ((const uint16_t *) a->vc + off))[p])
            : htp_op_dequant_blk64_i8((const int8_t *) a->vc + off + p * 64u,
                a->vs[(uint64_t) t * (a->kv_dim / 64u) + a->kvh * nb + p]);
        const HVX_Vector vl = Q6_V_lo_W(ev), vh = Q6_V_hi_W(ev);
        #pragma nounroll
        for (uint32_t g = 0u; g < a->g_cnt; ++g) {
            const HVX_Vector va = htp_op_splat_f32(alpha[g]), vp = htp_op_splat_f32(pv[g]);
            htp_vec_u *ag = &st->buf[0][g * 8u];
            ag[2u * p + 0u].v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(vl, vp), htp_op_mpy_sf(ag[2u * p + 0u].v, va)));
            ag[2u * p + 1u].v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(vh, vp), htp_op_mpy_sf(ag[2u * p + 1u].v, va)));
        }
    }
}

__attribute__((noinline))
static void htp_op_qsa_gqa_step_tok(
    htp_worker_stage_t *st,
    const htp_qsa_gqa_b_args_t *a,
    uint32_t t,
    uint32_t first_tok,
    float m_max[4],
    float d_sum[4]
) {
    HTP_ASSERT(st != NULL && a != NULL && m_max != NULL && d_sum != NULL);
    HTP_ASSERT(a->g_cnt >= 1u && a->g_cnt <= 4u && (a->hd % 64u) == 0u);
    float sc[4], alpha[4], pv[4];
    htp_op_qsa_gqa_qk_dots(st, a, t, sc);
    for (uint32_t g = 0u; g < a->g_cnt; ++g) {
        const float nm = (sc[g] > m_max[g]) ? sc[g] : m_max[g];
        alpha[g] = (first_tok != 0u) ? 0.0f : htp_expf_pure(m_max[g] - nm);
        pv[g] = htp_expf_pure(sc[g] - nm);
        d_sum[g] = d_sum[g] * alpha[g] + pv[g];
        m_max[g] = nm;
    }
    htp_op_qsa_gqa_v_accum(st, a, t, alpha, pv);
}

void htp_op_qsa_gqa_b_hvx(htp_worker_stage_t *st, const htp_qsa_gqa_b_args_t *a) {
    HTP_ASSERT(st != NULL && a != NULL && a->q_base != NULL && a->g_base != NULL);
    HTP_ASSERT(a->g_cnt >= 1u && a->g_cnt <= 4u && (a->hd % 64u) == 0u);
    const uint32_t nv = a->hd / 32u;
    const HVX_Vector z = Q6_V_vzero();
    for (uint32_t g = 0u; g < a->g_cnt; ++g) {
        const HVX_UVector *qu = (const HVX_UVector *) (a->q_base + (uint64_t) g * a->q_stride);
        for (uint32_t v = 0u; v < nv; ++v) {
            st->buf[0][g * 8u + v].v = z;
            st->buf[0][32u + g * 8u + v].v = qu[v];
        }
    }
    float m_max[4] = {-1e30f, -1e30f, -1e30f, -1e30f}, d_sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t first = 1u;
    if (a->sel_blocks == NULL) {
        for (uint32_t t = 0u; t <= a->cur_pos; ++t) {
            htp_op_qsa_gqa_step_tok(st, a, t, first, m_max, d_sum);
            first = 0u;
        }
    } else {
        for (uint32_t bi = 0u; bi < a->num_sel; ++bi) {
            const uint32_t t0 = a->sel_blocks[bi] * a->compress;
            for (uint32_t dt = 0u; dt < a->compress && t0 + dt < a->tail_start; ++dt) {
                htp_op_qsa_gqa_step_tok(st, a, t0 + dt, first, m_max, d_sum);
                first = 0u;
            }
        }
        for (uint32_t t = a->tail_start; t <= a->cur_pos; ++t) {
            htp_op_qsa_gqa_step_tok(st, a, t, first, m_max, d_sum);
            first = 0u;
        }
    }
    for (uint32_t g = 0u; g < a->g_cnt; ++g) {
        htp_op_qsa_finish_out(&st->buf[0][g * 8u], a->g_base + (uint64_t) g * a->q_stride,
            a->out_base + (uint64_t) g * a->out_stride, nv, d_sum[g]);
    }
}

__attribute__((noinline))
static void htp_op_qsa_tile_load_q(
    htp_worker_stage_t *st,
    const htp_qsa_gqa_tile_args_t *a,
    uint32_t nv,
    float m_max[16],
    float d_sum[16]
) {
    HTP_ASSERT(st != NULL && a != NULL && m_max != NULL && d_sum != NULL);
    HTP_ASSERT(a->tm >= 1u && a->tm <= 4u && a->g_cnt >= 1u && a->g_cnt <= 4u);
    const HVX_Vector z = Q6_V_vzero();
    for (uint32_t dt = 0u; dt < a->tm; ++dt) {
        for (uint32_t g = 0u; g < a->g_cnt; ++g) {
            const uint32_t qi = dt * a->g_cnt + g;
            const HVX_UVector *qu = (const HVX_UVector *) (
                a->q_base + (uint64_t) dt * a->q_tok_stride + (uint64_t) g * a->q_head_stride);
            for (uint32_t v = 0u; v < nv; ++v) {
                st->buf[0][qi * 8u + v].v = z;
                st->buf[0][128u + qi * 8u + v].v = qu[v];
            }
            m_max[qi] = -1e30f;
            d_sum[qi] = 0.0f;
        }
    }
}

__attribute__((noinline))
static void htp_op_qsa_dequant_kv_blk(
    htp_worker_stage_t *st,
    const htp_qsa_gqa_tile_args_t *a,
    uint32_t t0,
    uint32_t blk_len,
    uint32_t is_v
) {
    HTP_ASSERT(st != NULL && a != NULL && blk_len >= 1u && blk_len <= 16u);
    HTP_ASSERT((a->hd % 64u) == 0u && a->hd <= 256u);
    const uint32_t nb = a->hd / 64u;
    const void *src = (is_v != 0u) ? a->vc : a->kc;
    const uint16_t *sc_p = (is_v != 0u) ? a->vs : a->ks;
    htp_vec_u *dst = &st->buf[1][(is_v != 0u) ? 128u : 0u];
    for (uint32_t tb = 0u; tb < blk_len; ++tb) {
        const uint32_t t = t0 + tb;
        const uint64_t off = (uint64_t) t * a->kv_dim + a->kvh * a->hd;
        #pragma nounroll
        for (uint32_t p = 0u; p < nb; ++p) {
            const HVX_VectorPair ep = (a->kv_int8 == 0u)
                ? htp_op_f16_to_f32pair(
                    ((const HVX_UVector *) ((const uint16_t *) src + off))[p])
                : htp_op_dequant_blk64_i8((const int8_t *) src + off + p * 64u,
                    sc_p[(uint64_t) t * (a->kv_dim / 64u) + a->kvh * nb + p]);
            dst[tb * 8u + 2u * p + 0u].v = Q6_V_lo_W(ep);
            dst[tb * 8u + 2u * p + 1u].v = Q6_V_hi_W(ep);
        }
    }
}

__attribute__((noinline))
static void htp_op_qsa_tile_qk_blk(
    const htp_worker_stage_t *st,
    uint32_t nq,
    uint32_t nv,
    uint32_t blk_len,
    float scale,
    float sc[16][16]
) {
    HTP_ASSERT(st != NULL && sc != NULL && nq >= 1u && nq <= 16u);
    HTP_ASSERT(nv >= 2u && nv <= 8u && blk_len >= 1u && blk_len <= 16u);
    for (uint32_t qb = 0u; qb < nq; qb += 4u) {
        const uint32_t qc = (nq - qb >= 4u) ? 4u : (nq - qb);
        const htp_vec_u *q0 = &st->buf[0][128u + (qb + 0u) * 8u];
        const htp_vec_u *q1 = &st->buf[0][128u + (qb + ((qc > 1u) ? 1u : 0u)) * 8u];
        const htp_vec_u *q2 = &st->buf[0][128u + (qb + ((qc > 2u) ? 2u : 0u)) * 8u];
        const htp_vec_u *q3 = &st->buf[0][128u + (qb + ((qc > 3u) ? 3u : 0u)) * 8u];
        for (uint32_t tb = 0u; tb < blk_len; ++tb) {
            const htp_vec_u *kb = &st->buf[1][tb * 8u];
            HVX_Vector d0 = Q6_V_vzero(), d1 = Q6_V_vzero();
            HVX_Vector d2 = Q6_V_vzero(), d3 = Q6_V_vzero();
            #pragma nounroll
            for (uint32_t v = 0u; v < nv; ++v) {
                const HVX_Vector kv = kb[v].v;
                d0 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(q0[v].v, kv), d0));
                if (qc > 1u) {
                    d1 = Q6_Vsf_equals_Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(q1[v].v, kv), d1));
                }
                if (qc > 2u) {
                    d2 = Q6_Vsf_equals_Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(q2[v].v, kv), d2));
                }
                if (qc > 3u) {
                    d3 = Q6_Vsf_equals_Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(q3[v].v, kv), d3));
                }
            }
            float d4[4];
            htp_op_hsum4_f32_hvx(d0, d1, d2, d3, d4);
            for (uint32_t j = 0u; j < qc; ++j) { sc[qb + j][tb] = d4[j] * scale; }
        }
    }
}

__attribute__((noinline))
static void htp_op_qsa_tile_softmax_blk(
    const htp_qsa_gqa_tile_args_t *a,
    uint32_t t0,
    uint32_t blk_len,
    uint32_t nq,
    float sc[16][16],
    float m_max[16],
    float d_sum[16],
    float alpha[16]
) {
    HTP_ASSERT(a != NULL && sc != NULL && m_max != NULL && d_sum != NULL && alpha != NULL);
    HTP_ASSERT(nq >= 1u && nq <= 16u && blk_len >= 1u && blk_len <= 16u);
    for (uint32_t q = 0u; q < nq; ++q) {
        const uint32_t pos_q = a->pos0 + (q / a->g_cnt);
        if (t0 > pos_q) { alpha[q] = 1.0f; continue; }
        const uint32_t rem = pos_q + 1u - t0;
        const uint32_t vlen = (rem < blk_len) ? rem : blk_len;
        float bmax = -1e30f;
        for (uint32_t tb = 0u; tb < vlen; ++tb) {
            if (sc[q][tb] > bmax) { bmax = sc[q][tb]; }
        }
        const float nm = (bmax > m_max[q]) ? bmax : m_max[q];
        const float al = (t0 == 0u) ? 0.0f : htp_expf_pure(m_max[q] - nm);
        float psum = 0.0f;
        for (uint32_t tb = 0u; tb < vlen; ++tb) {
            const float pv = htp_expf_pure(sc[q][tb] - nm);
            sc[q][tb] = pv;
            psum += pv;
        }
        for (uint32_t tb = vlen; tb < blk_len; ++tb) { sc[q][tb] = 0.0f; }
        alpha[q] = al;
        d_sum[q] = d_sum[q] * al + psum;
        m_max[q] = nm;
    }
}

__attribute__((noinline))
static void htp_op_qsa_tile_pv_q(
    htp_worker_stage_t *st,
    uint32_t qi,
    uint32_t nv,
    uint32_t vlen,
    uint32_t t0,
    float alpha_q,
    const float p_row[16]
) {
    HTP_ASSERT(st != NULL && p_row != NULL && qi < 16u && nv <= 8u);
    HTP_ASSERT(vlen >= 1u && vlen <= 16u);
    htp_vec_u *oq = &st->buf[0][qi * 8u];
    const htp_vec_u *vb = &st->buf[1][128u];
    const HVX_Vector va = htp_op_splat_f32(alpha_q);
    for (uint32_t v = 0u; v < nv; ++v) {
        HVX_Vector ov = (t0 == 0u) ? Q6_V_vzero() : htp_op_mpy_sf(oq[v].v, va);
        #pragma nounroll
        for (uint32_t tb = 0u; tb < vlen; ++tb) {
            const HVX_Vector vp = htp_op_splat_f32(p_row[tb]);
            ov = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(vb[tb * 8u + v].v, vp), ov));
        }
        oq[v].v = ov;
    }
}

void htp_op_qsa_gqa_tile_hvx(htp_worker_stage_t *st, const htp_qsa_gqa_tile_args_t *a) {
    HTP_ASSERT(st != NULL && a != NULL && a->q_base != NULL && a->g_base != NULL);
    HTP_ASSERT(a->tm >= 1u && a->tm <= 4u && a->g_cnt >= 1u && a->g_cnt <= 4u);
    const uint32_t nq = a->tm * a->g_cnt, nv = a->hd / 32u, t_max = a->pos0 + a->tm - 1u;
    float sc[16][16], m_max[16], d_sum[16], alpha[16];
    htp_op_qsa_tile_load_q(st, a, nv, m_max, d_sum);
    for (uint32_t t0 = 0u; t0 <= t_max; t0 += 16u) {
        const uint32_t blk_len = (t_max + 1u - t0 < 16u) ? (t_max + 1u - t0) : 16u;
        htp_op_qsa_dequant_kv_blk(st, a, t0, blk_len, 0u);
        htp_op_qsa_tile_qk_blk(st, nq, nv, blk_len, a->scale, sc);
        htp_op_qsa_tile_softmax_blk(a, t0, blk_len, nq, sc, m_max, d_sum, alpha);
        htp_op_qsa_dequant_kv_blk(st, a, t0, blk_len, 1u);
        for (uint32_t qi = 0u; qi < nq; ++qi) {
            const uint32_t pos_q = a->pos0 + (qi / a->g_cnt);
            if (t0 <= pos_q) {
                const uint32_t rem = pos_q + 1u - t0;
                const uint32_t vlen = (rem < blk_len) ? rem : blk_len;
                htp_op_qsa_tile_pv_q(st, qi, nv, vlen, t0, alpha[qi], sc[qi]);
            }
        }
    }
    for (uint32_t dt = 0u; dt < a->tm; ++dt) {
        for (uint32_t g = 0u; g < a->g_cnt; ++g) {
            const uint32_t qi = dt * a->g_cnt + g;
            htp_op_qsa_finish_out(&st->buf[0][qi * 8u],
                a->g_base + (uint64_t) dt * a->q_tok_stride + (uint64_t) g * a->q_head_stride,
                a->out_base + (uint64_t) dt * a->out_tok_stride +
                    (uint64_t) g * a->out_head_stride,
                nv, d_sum[qi]);
        }
    }
}

__attribute__((noinline))
static void htp_op_idx_score_4h_hvx(
    const float *q_f32,
    uint32_t dk,
    const uint16_t *pool_l,
    uint32_t b_begin,
    uint32_t b_end,
    float *scores_out
) {
    HTP_ASSERT(q_f32 != NULL && pool_l != NULL && scores_out != NULL);
    HTP_ASSERT(b_begin <= b_end && (dk == 64u || dk == 128u || dk == 256u));
    const uint32_t nb = dk / 64u;
    const HVX_UVector *q0 = (const HVX_UVector *) (q_f32 + 0u * dk);
    const HVX_UVector *q1 = (const HVX_UVector *) (q_f32 + 1u * dk);
    const HVX_UVector *q2 = (const HVX_UVector *) (q_f32 + 2u * dk);
    const HVX_UVector *q3 = (const HVX_UVector *) (q_f32 + 3u * dk);
    for (uint32_t b = b_begin; b < b_end; ++b) {
        const HVX_UVector *pku = (const HVX_UVector *) (pool_l + (uint64_t) b * dk);
        HVX_Vector d0 = Q6_V_vzero(), d1 = Q6_V_vzero();
        HVX_Vector d2 = Q6_V_vzero(), d3 = Q6_V_vzero();
        #pragma nounroll
        for (uint32_t p = 0u; p < nb; ++p) {
            const HVX_VectorPair ek = htp_op_f16_to_f32pair(pku[p]);
            const HVX_Vector kl = Q6_V_lo_W(ek), kh = Q6_V_hi_W(ek);
            d0 = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(q0[2u * p], kl), d0));
            d0 = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(q0[2u * p + 1u], kh), d0));
            d1 = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(q1[2u * p], kl), d1));
            d1 = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(q1[2u * p + 1u], kh), d1));
            d2 = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(q2[2u * p], kl), d2));
            d2 = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(q2[2u * p + 1u], kh), d2));
            d3 = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(q3[2u * p], kl), d3));
            d3 = Q6_Vsf_equals_Vqf32(
                Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(q3[2u * p + 1u], kh), d3));
        }
        float dots[4];
        htp_op_hsum4_f32_hvx(d0, d1, d2, d3, dots);
        float sc = 0.0f;
        for (uint32_t h = 0u; h < 4u; ++h) {
            if (dots[h] > 0.0f) { sc += dots[h]; }
        }
        scores_out[b - b_begin] = sc;
    }
}

void htp_op_idx_score_range_hvx(
    const float *q_f32,
    uint32_t nh,
    uint32_t dk,
    const uint16_t *pool_l,
    uint32_t b_begin,
    uint32_t b_end,
    float *scores_out
) {
    HTP_ASSERT(q_f32 != NULL && pool_l != NULL && scores_out != NULL);
    HTP_ASSERT(nh >= 1u && dk > 0u && dk <= 256u && b_begin <= b_end);
    if (b_begin >= b_end) { return; }
    if (nh == 4u && (dk == 64u || dk == 128u || dk == 256u)) {
        htp_op_idx_score_4h_hvx(q_f32, dk, pool_l, b_begin, b_end, scores_out);
        return;
    }
    for (uint32_t b = b_begin; b < b_end; ++b) {
        const uint16_t *pk = pool_l + (uint64_t) b * dk;
        float sc = 0.0f;
        for (uint32_t h = 0u; h < nh; ++h) {
            const float *qh = q_f32 + h * dk;
            float dot = 0.0f;
            for (uint32_t d = 0u; d < dk; ++d) {
                dot += qh[d] * htp_f16_to_f32_pure(pk[d]);
            }
            if (dot > 0.0f) { sc += dot; }
        }
        scores_out[b - b_begin] = sc;
    }
}

static inline void htp_op_idx_sift_down(
    float *heap_sc,
    uint32_t *heap_blk,
    uint32_t topk,
    uint32_t idx
) {
    HTP_ASSERT(heap_sc != NULL && heap_blk != NULL && topk >= 1u);
    HTP_ASSERT(idx < topk);
    for (;;) {
        const uint32_t l = 2u * idx + 1u;
        if (l >= topk) { break; }
        const uint32_t r = l + 1u;
        uint32_t sm = l;
        if (r < topk && heap_sc[r] < heap_sc[l]) { sm = r; }
        if (heap_sc[idx] <= heap_sc[sm]) { break; }
        const float ts = heap_sc[idx];
        const uint32_t tb = heap_blk[idx];
        heap_sc[idx] = heap_sc[sm];
        heap_blk[idx] = heap_blk[sm];
        heap_sc[sm] = ts;
        heap_blk[sm] = tb;
        idx = sm;
    }
}

void htp_op_idx_heap_init_l1(uint32_t topk, float *heap_sc, uint32_t *heap_blk) {
    HTP_ASSERT(heap_sc != NULL && heap_blk != NULL && topk >= 1u && topk <= 512u);
    HTP_ASSERT(sizeof(uint32_t) == 4u);
    for (uint32_t k = 0u; k < topk; ++k) {
        heap_sc[k] = -1e30f;
        heap_blk[k] = 0u;
    }
}

void htp_op_idx_heap_update_l1(
    const float *scores,
    uint32_t b_base,
    uint32_t cnt,
    uint32_t topk,
    float *heap_sc,
    uint32_t *heap_blk
) {
    HTP_ASSERT(scores != NULL && heap_sc != NULL && heap_blk != NULL);
    HTP_ASSERT(topk >= 1u && topk <= 512u);
    for (uint32_t i = 0u; i < cnt; ++i) {
        const float sc = scores[i];
        if (sc > heap_sc[0]) {
            heap_sc[0] = sc;
            heap_blk[0] = b_base + i;
            htp_op_idx_sift_down(heap_sc, heap_blk, topk, 0u);
        }
    }
}

void htp_op_idx_heap_finish_l1(
    uint32_t topk,
    uint32_t *heap_blk,
    uint32_t *dst_blocks
) {
    HTP_ASSERT(heap_blk != NULL && dst_blocks != NULL && topk >= 1u && topk <= 512u);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    for (uint32_t gap = topk / 2u; gap > 0u; gap /= 2u) {
        for (uint32_t i = gap; i < topk; ++i) {
            const uint32_t key = heap_blk[i];
            uint32_t j = i;
            while (j >= gap && heap_blk[j - gap] > key) {
                heap_blk[j] = heap_blk[j - gap];
                j -= gap;
            }
            heap_blk[j] = key;
        }
    }
    if (topk == 512u) {
        const HVX_UVector *su = (const HVX_UVector *) heap_blk;
        HVX_UVector *du = (HVX_UVector *) dst_blocks;
        for (uint32_t v = 0u; v < 16u; ++v) { du[v] = su[v]; }
    } else {
        for (uint32_t k = 0u; k < topk; ++k) { dst_blocks[k] = heap_blk[k]; }
    }
}

__attribute__((noinline))
static void htp_op_sgs_unpack_w_hvx(
    const uint16_t *w16,
    HVX_Vector *wf,
    uint32_t nv
) {
    HTP_ASSERT(w16 != NULL && wf != NULL && nv >= 2u && (nv & 1u) == 0u && nv <= 512u);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    const HVX_UVector *wu = (const HVX_UVector *) w16;
    for (uint32_t p = 0u; p < nv / 2u; ++p) {
        const HVX_VectorPair wp = htp_op_f16_to_f32pair(wu[p]);
        wf[2u * p + 0u] = Q6_V_lo_W(wp);
        wf[2u * p + 1u] = Q6_V_hi_W(wp);
    }
}

__attribute__((noinline))
static void htp_op_sgs_tok_hvx(
    const HVX_Vector *wf,
    const float *x_ptr,
    float *y_ptr,
    uint32_t nv,
    htp_vec_u *scratch
) {
    HTP_ASSERT(wf != NULL && x_ptr != NULL && y_ptr != NULL && nv >= 2u && scratch != NULL);
    HTP_ASSERT((((uintptr_t) scratch) & 127u) == 0u);
    const HVX_UVector *xu = (const HVX_UVector *) x_ptr;
    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
    uint32_t v = 0u;
    for (; v + 3u < nv; v += 4u) {
        a0 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(wf[v + 0u], xu[v + 0u]), a0));
        a1 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(wf[v + 1u], xu[v + 1u]), a1));
        a2 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(wf[v + 2u], xu[v + 2u]), a2));
        a3 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(wf[v + 3u], xu[v + 3u]), a3));
    }
    for (; v < nv; ++v) {
        a0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(wf[v], xu[v]), a0));
    }
    const HVX_Vector sum = htp_op_add_sf(htp_op_add_sf(a0, a1), htp_op_add_sf(a2, a3));
    const HVX_Vector sv = htp_op_splat_f32(htp_sigmoidf_pure(htp_op_hsum_vec_f32(sum, scratch)));
    HVX_UVector *yu = (HVX_UVector *) y_ptr;
    for (uint32_t k = 0u; k < nv; ++k) { yu[k] = htp_op_mpy_sf(yu[k], sv); }
}

__attribute__((noinline))
static uint32_t htp_op_sgs_kick_step(
    htp_op_desc_t *d,
    htp_vec_u *const *sbuf,
    const float *x_norm,
    float *sh_out,
    uint32_t h,
    uint32_t prev_s,
    uint32_t prev_m0,
    uint32_t prev_cnt,
    uint32_t nxt_s,
    uint32_t nxt_m0,
    uint32_t nxt_cnt,
    uint32_t bp
) {
    HTP_ASSERT(d != NULL && sbuf != NULL && x_norm != NULL && sh_out != NULL);
    HTP_ASSERT(prev_s < 3u && nxt_s < 3u && h > 0u);
    uint32_t nd = 0u;
    if (prev_cnt != 0u) {
        htp_op_udma_fill0(&d[nd], (nxt_cnt != 0u) ? &d[1] : NULL,
            sh_out + (uint64_t) prev_m0 * h, sbuf[prev_s] + 128u, prev_cnt * h * 4u, 0u, bp, 0u);
        ++nd;
    }
    if (nxt_cnt != 0u) {
        const uint32_t nb = nxt_cnt * h * 4u;
        htp_op_udma_fill0(&d[nd], &d[nd + 1u], sbuf[nxt_s], x_norm + (uint64_t) nxt_m0 * h, nb,
            bp, 0u, 0u);
        htp_op_udma_fill0(&d[nd + 1u], NULL, sbuf[nxt_s] + 128u, sh_out + (uint64_t) nxt_m0 * h,
            nb, bp, 0u, 0u);
        nd += 2u;
    }
    if (nd > 0u) { htp_op_udma_kick_n(d, nd); }
    return nd;
}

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
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && st != NULL && w16 != NULL);
    HTP_ASSERT(x_norm != NULL && sh_out != NULL && h >= 64u && (h % 64u) == 0u);
    if (mb >= me) { return; }
    const uint32_t nv = h / 32u;
    htp_op_sgs_unpack_w_hvx(w16, &st->buf[0][0].v, nv);
    if (use_udma == 0u || h > 2048u) {
        for (uint32_t m = mb; m < me; ++m) {
            htp_op_sgs_tok_hvx(&st->buf[0][0].v, x_norm + (uint64_t) m * h,
                sh_out + (uint64_t) m * h, nv, &st->buf[1][0]);
        }
        return;
    }
    htp_vec_u *sbuf[3] = {&st->buf[0][256], &st->buf[1][0], &st->buf[1][256]};
    htp_op_desc_t *d = g_op_descs[wid];
    const uint32_t c0 = (me - mb < 2u) ? (me - mb) : 2u;
    htp_op_sgs_kick_step(d, sbuf, x_norm, sh_out, h, 0u, 0u, 0u, 0u, mb, c0, use_bypass);
    htp_op_udma_wait();
    uint32_t cur_s = 0u, prev_s = 0u, prev_m0 = 0u, prev_cnt = 0u;
    for (uint32_t m0 = mb; m0 < me; m0 += 2u) {
        const uint32_t cur_cnt = (me - m0 < 2u) ? (me - m0) : 2u;
        const uint32_t nxt_m0 = m0 + 2u;
        const uint32_t nxt_cnt = (nxt_m0 < me) ? ((me - nxt_m0 < 2u) ? (me - nxt_m0) : 2u) : 0u;
        const uint32_t nxt_s = (cur_s + 1u == 3u) ? 0u : (cur_s + 1u);
        const uint32_t nd = htp_op_sgs_kick_step(d, sbuf, x_norm, sh_out, h, prev_s, prev_m0,
            prev_cnt, nxt_s, nxt_m0, nxt_cnt, use_bypass);
        for (uint32_t k = 0u; k < cur_cnt; ++k) {
            htp_op_sgs_tok_hvx(&st->buf[0][0].v, (const float *) (sbuf[cur_s] + (uint64_t) k * nv),
                (float *) (sbuf[cur_s] + 128u + (uint64_t) k * nv), nv, &st->buf[0][64]);
        }
        if (nd > 0u) { htp_op_udma_wait(); }
        prev_s = cur_s; prev_m0 = m0; prev_cnt = cur_cnt; cur_s = nxt_s;
    }
    htp_op_sgs_kick_step(d, sbuf, x_norm, sh_out, h, prev_s, prev_m0, prev_cnt, 0u, 0u, 0u,
        use_bypass);
    htp_op_udma_wait();
}

static inline void htp_op_gdn_bg_udma_split(
    uint32_t wid,
    htp_worker_stage_t *st,
    float *s_rd_base,
    float *s_wr_base,
    uint32_t os,
    uint32_t h,
    uint32_t h_begin,
    uint32_t h_end,
    uint32_t s_elts,
    uint32_t s_bytes,
    uint32_t bp
) {
    HTP_ASSERT(st != NULL && s_rd_base != NULL && s_wr_base != NULL && wid < HTP_MAX_WORKERS);
    HTP_ASSERT(os < 2u && s_elts > 0u && s_bytes > 0u);
    htp_op_desc_t *d = g_op_descs[wid];
    const uint32_t has_next = (h + 1u < h_end) ? 1u : 0u;
    const uint32_t has_prev = (h > h_begin) ? 1u : 0u;
    if (has_next != 0u && has_prev != 0u) {
        htp_op_udma_fill0(&d[0], &d[1], s_wr_base + (uint64_t) (h - 1u) * s_elts,
            st->buf[os], s_bytes, 0u, bp, 1u);
        htp_op_udma_fill0(&d[1], NULL, st->buf[os], s_rd_base + (uint64_t) (h + 1u) * s_elts,
            s_bytes, bp, 0u, 1u);
        htp_op_udma_kick_n(&d[0], 2u);
    } else if (has_next != 0u) {
        htp_op_udma_fill0(&d[0], NULL, st->buf[os], s_rd_base + (uint64_t) (h + 1u) * s_elts,
            s_bytes, bp, 0u, 0u);
        htp_op_udma_kick_n(&d[0], 1u);
    } else if (has_prev != 0u) {
        htp_op_udma_fill0(&d[0], NULL, s_wr_base + (uint64_t) (h - 1u) * s_elts,
            st->buf[os], s_bytes, 0u, bp, 0u);
        htp_op_udma_kick_n(&d[0], 1u);
    }
}

__attribute__((noinline))
static void htp_op_gdn_run_head_verify(
    uint32_t wid,
    htp_worker_stage_t *st,
    const htp_gdn_b_args_t *a,
    htp_vec_u *s_buf,
    uint32_t h,
    float *rep_k,
    float *rep_v,
    float *rep_db
) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && st != NULL && a != NULL && s_buf != NULL);
    HTP_ASSERT(rep_k != NULL && rep_v != NULL && rep_db != NULL);
    const uint32_t hd = a->hd, nv = hd / 32u, g_ratio = a->vh_tot / a->kh_tot;
    const uint32_t k_dim = a->kh_tot * hd, v_dim = a->vh_tot * hd, kh = h / g_ratio;
    const uint32_t use_b_l1 = (a->batch_b <= HTP_MTP_MAX_VERIFY) ? 1u : 0u;
    for (uint32_t m = 0u; m < a->batch_b; ++m) {
        const float *pm = a->proj_mat + (uint64_t) m * a->proj_stride;
        const float *abm = a->ab_mat + (uint64_t) m * a->ab_stride;
        float *om = a->out_mat + (uint64_t) m * a->out_stride;
        const uint32_t *kn_l1 = (use_b_l1 != 0u) ? g_gdn_qk_b_l1[wid][m][1] : g_gdn_qk_l1[wid][1];
        const uint32_t *qn_l1 = (use_b_l1 != 0u) ? g_gdn_qk_b_l1[wid][m][0] : g_gdn_qk_l1[wid][0];
        if (use_b_l1 == 0u) {
            htp_op_gdn_prep_qk(wid, st, pm + kh * hd, pm + k_dim + kh * hd, nv, hd, a->eps);
        }
        const float dec = htp_expf_pure(
            -htp_expf_pure(a->alog[h]) * htp_softplusf_pure(abm[h] + a->dtb[h]));
        const float bet = htp_sigmoidf_pure(abm[a->vh_tot + h]);
        const float *vp = pm + 2u * k_dim + h * hd;
        if (m + 1u < a->batch_b) {
            rep_db[(uint64_t) m * 2u * a->vh_tot + h] = dec;
            rep_db[((uint64_t) m * 2u + 1u) * a->vh_tot + h] = bet;
            htp_op_gdn_copy_vecs(rep_v + (uint64_t) m * v_dim + h * hd, vp, nv);
            if ((h % g_ratio) == 0u) {
                htp_op_gdn_copy_vecs(
                    rep_k + (uint64_t) m * k_dim + kh * hd, (const float *) kn_l1, nv);
            }
        }
        if (hd == 128u) {
            htp_op_gdn_passes_4(s_buf, kn_l1, qn_l1, (const HVX_UVector *) vp, dec, bet,
                &st->aux[0]);
        } else {
            htp_op_gdn_passes_2(s_buf, kn_l1, qn_l1, (const HVX_UVector *) vp, dec, bet,
                &st->aux[0]);
        }
        htp_op_gdn_out_norm_gate(st, a->onorm, pm + 2u * k_dim + v_dim + h * hd,
            a->eps, hd, nv, a->use_sigmoid_gate, om + h * hd);
    }
}

void htp_op_gdn_vh_range_verify_hvx(
    uint32_t wid,
    htp_worker_stage_t *st,
    const htp_gdn_b_args_t *a,
    float *s_out_base,
    float *rep_k,
    float *rep_v,
    float *rep_db
) {
    HTP_ASSERT(st != NULL && a != NULL && wid < HTP_MAX_WORKERS && s_out_base != NULL);
    HTP_ASSERT(a->kh_tot > 0u && a->vh_tot >= a->kh_tot && a->batch_b > 0u);
    if (a->h_begin >= a->h_end) { return; }
    const uint32_t hd = a->hd, nv = hd / 32u, s_vecs = hd * nv;
    const uint32_t s_elts = hd * hd, s_bytes = s_elts * 4u, bp = a->use_bypass;
    const uint32_t use_b_l1 = (a->batch_b <= HTP_MTP_MAX_VERIFY) ? 1u : 0u;
    uint32_t cached_kh = 0xFFFFFFFFu;
    if (a->use_udma == 0u) {
        for (uint32_t h = a->h_begin; h < a->h_end; ++h) {
            htp_op_gdn_copy_vecs((float *) st->buf[0], a->s_base + (uint64_t) h * s_elts, s_vecs);
            if (use_b_l1 != 0u) { htp_op_gdn_prep_kh_cache_b(wid, st, a, &cached_kh, h); }
            htp_op_gdn_run_head_verify(wid, st, a, st->buf[0], h, rep_k, rep_v, rep_db);
            htp_op_gdn_copy_vecs(s_out_base + (uint64_t) h * s_elts,
                (const float *) st->buf[0], s_vecs);
        }
        return;
    }
    htp_op_desc_t *d = g_op_descs[wid];
    uint32_t slot = 0u;
    htp_op_udma_fill0(&d[0], NULL, st->buf[0], a->s_base + (uint64_t) a->h_begin * s_elts,
        s_bytes, bp, 0u, 0u);
    htp_op_udma_kick_n(&d[0], 1u);
    if (use_b_l1 != 0u) { htp_op_gdn_prep_kh_cache_b(wid, st, a, &cached_kh, a->h_begin); }
    htp_op_udma_wait();
    for (uint32_t h = a->h_begin; h < a->h_end; ++h) {
        const uint32_t os = slot ^ 1u, has_next = (h + 1u < a->h_end) ? 1u : 0u;
        const uint32_t has_prev = (h > a->h_begin) ? 1u : 0u;
        htp_op_gdn_bg_udma_split(wid, st, a->s_base, s_out_base, os, h,
            a->h_begin, a->h_end, s_elts, s_bytes, bp);
        if (use_b_l1 != 0u) { htp_op_gdn_prep_kh_cache_b(wid, st, a, &cached_kh, h); }
        htp_op_gdn_run_head_verify(wid, st, a, st->buf[slot], h, rep_k, rep_v, rep_db);
        if (has_next == 0u) {
            if (has_prev != 0u) { htp_op_udma_wait(); }
            htp_op_udma_fill0(&d[0], NULL, s_out_base + (uint64_t) h * s_elts,
                st->buf[slot], s_bytes, 0u, bp, 0u);
            htp_op_udma_kick_n(&d[0], 1u);
        }
        htp_op_udma_wait();
        if (has_next != 0u) { slot = os; }
    }
}

__attribute__((noinline))
static void htp_op_gdn_replay_passes_4(
    htp_vec_u *s_buf,
    const uint32_t *kn_b,
    const HVX_UVector *vu,
    float decay,
    float beta
) {
    HTP_ASSERT(s_buf != NULL && kn_b != NULL && vu != NULL);
    HTP_ASSERT((((uintptr_t) s_buf) & 127u) == 0u);
    HVX_Vector *sv = (HVX_Vector *) s_buf;
    const HVX_Vector v_dec = htp_op_splat_f32(decay), v_beta = htp_op_splat_f32(beta);
    HVX_Vector vh0 = Q6_V_vzero(), vh1 = Q6_V_vzero(), vh2 = Q6_V_vzero(), vh3 = Q6_V_vzero();
    for (uint32_t i = 0u; i < 128u; ++i) {
        HVX_Vector *row = sv + i * 4u;
        const int32_t ki = (int32_t) kn_b[i];
        const HVX_Vector r0 = htp_op_mpy_sf(row[0], v_dec);
        const HVX_Vector r1 = htp_op_mpy_sf(row[1], v_dec);
        const HVX_Vector r2 = htp_op_mpy_sf(row[2], v_dec);
        const HVX_Vector r3 = htp_op_mpy_sf(row[3], v_dec);
        row[0] = r0; row[1] = r1; row[2] = r2; row[3] = r3;
        vh0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(r0, ki), vh0));
        vh1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(r1, ki), vh1));
        vh2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(r2, ki), vh2));
        vh3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(r3, ki), vh3));
    }
    const HVX_Vector d0 = htp_op_mpy_sf(v_beta, htp_op_sub_sf(vu[0], vh0));
    const HVX_Vector d1 = htp_op_mpy_sf(v_beta, htp_op_sub_sf(vu[1], vh1));
    const HVX_Vector d2 = htp_op_mpy_sf(v_beta, htp_op_sub_sf(vu[2], vh2));
    const HVX_Vector d3 = htp_op_mpy_sf(v_beta, htp_op_sub_sf(vu[3], vh3));
    for (uint32_t i = 0u; i < 128u; ++i) {
        HVX_Vector *row = sv + i * 4u;
        const int32_t ki = (int32_t) kn_b[i];
        row[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(d0, ki), row[0]));
        row[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(d1, ki), row[1]));
        row[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(d2, ki), row[2]));
        row[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(d3, ki), row[3]));
    }
}

__attribute__((noinline))
static void htp_op_gdn_replay_passes_2(
    htp_vec_u *s_buf,
    const uint32_t *kn_b,
    const HVX_UVector *vu,
    float decay,
    float beta
) {
    HTP_ASSERT(s_buf != NULL && kn_b != NULL && vu != NULL);
    HTP_ASSERT((((uintptr_t) s_buf) & 127u) == 0u);
    HVX_Vector *sv = (HVX_Vector *) s_buf;
    const HVX_Vector v_dec = htp_op_splat_f32(decay), v_beta = htp_op_splat_f32(beta);
    HVX_Vector vh0 = Q6_V_vzero(), vh1 = Q6_V_vzero();
    for (uint32_t i = 0u; i < 64u; ++i) {
        HVX_Vector *row = sv + i * 2u;
        const int32_t ki = (int32_t) kn_b[i];
        const HVX_Vector r0 = htp_op_mpy_sf(row[0], v_dec);
        const HVX_Vector r1 = htp_op_mpy_sf(row[1], v_dec);
        row[0] = r0; row[1] = r1;
        vh0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(r0, ki), vh0));
        vh1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(r1, ki), vh1));
    }
    const HVX_Vector d0 = htp_op_mpy_sf(v_beta, htp_op_sub_sf(vu[0], vh0));
    const HVX_Vector d1 = htp_op_mpy_sf(v_beta, htp_op_sub_sf(vu[1], vh1));
    for (uint32_t i = 0u; i < 64u; ++i) {
        HVX_Vector *row = sv + i * 2u;
        const int32_t ki = (int32_t) kn_b[i];
        row[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(d0, ki), row[0]));
        row[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfRsf(d1, ki), row[1]));
    }
}

__attribute__((noinline))
static void htp_op_gdn_replay_head_steps(
    htp_vec_u *s_buf,
    const float *rep_k,
    const float *rep_v,
    const float *rep_db,
    uint32_t steps_a,
    uint32_t kh_tot,
    uint32_t vh_tot,
    uint32_t hd,
    uint32_t h
) {
    HTP_ASSERT(s_buf != NULL && rep_k != NULL && rep_v != NULL && rep_db != NULL);
    HTP_ASSERT(vh_tot >= kh_tot && (hd == 64u || hd == 128u));
    const uint32_t kh = h / (vh_tot / kh_tot), k_dim = kh_tot * hd, v_dim = vh_tot * hd;
    for (uint32_t m = 0u; m < steps_a; ++m) {
        const uint32_t *kn_b = (const uint32_t *) (rep_k + (uint64_t) m * k_dim + kh * hd);
        const HVX_UVector *vu = (const HVX_UVector *) (rep_v + (uint64_t) m * v_dim + h * hd);
        const float dec = rep_db[(uint64_t) m * 2u * vh_tot + h];
        const float bet = rep_db[((uint64_t) m * 2u + 1u) * vh_tot + h];
        if (hd == 128u) {
            htp_op_gdn_replay_passes_4(s_buf, kn_b, vu, dec, bet);
        } else {
            htp_op_gdn_replay_passes_2(s_buf, kn_b, vu, dec, bet);
        }
    }
}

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
) {
    HTP_ASSERT(st != NULL && s_live_base != NULL && wid < HTP_MAX_WORKERS);
    HTP_ASSERT(steps_a >= 1u && (hd == 64u || hd == 128u));
    if (h_begin >= h_end) { return; }
    const uint32_t nv = hd / 32u, s_vecs = hd * nv, s_elts = hd * hd, s_bytes = s_elts * 4u;
    if (use_udma == 0u) {
        for (uint32_t h = h_begin; h < h_end; ++h) {
            float *s_ddr = s_live_base + (uint64_t) h * s_elts;
            htp_op_gdn_copy_vecs((float *) st->buf[0], s_ddr, s_vecs);
            htp_op_gdn_replay_head_steps(st->buf[0], rep_k, rep_v, rep_db, steps_a,
                kh_tot, vh_tot, hd, h);
            htp_op_gdn_copy_vecs(s_ddr, (const float *) st->buf[0], s_vecs);
        }
        return;
    }
    htp_op_desc_t *d = g_op_descs[wid];
    uint32_t slot = 0u;
    htp_op_udma_fill0(&d[0], NULL, st->buf[0], s_live_base + (uint64_t) h_begin * s_elts,
        s_bytes, use_bypass, 0u, 0u);
    htp_op_udma_kick_n(&d[0], 1u);
    htp_op_udma_wait();
    for (uint32_t h = h_begin; h < h_end; ++h) {
        const uint32_t os = slot ^ 1u, has_next = (h + 1u < h_end) ? 1u : 0u;
        const uint32_t has_prev = (h > h_begin) ? 1u : 0u;
        htp_op_gdn_bg_udma_split(wid, st, s_live_base, s_live_base, os, h,
            h_begin, h_end, s_elts, s_bytes, use_bypass);
        htp_op_gdn_replay_head_steps(st->buf[slot], rep_k, rep_v, rep_db, steps_a,
            kh_tot, vh_tot, hd, h);
        if (has_next == 0u) {
            if (has_prev != 0u) { htp_op_udma_wait(); }
            htp_op_udma_fill0(&d[0], NULL, s_live_base + (uint64_t) h * s_elts,
                st->buf[slot], s_bytes, 0u, use_bypass, 0u);
            htp_op_udma_kick_n(&d[0], 1u);
        }
        htp_op_udma_wait();
        if (has_next != 0u) { slot = os; }
    }
}
