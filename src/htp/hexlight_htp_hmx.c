// Hexagon v81 HMX FP16 crouton pack/dequant/uncrouton kernels and Burst ISA wrapper.

#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

#include "htp_v81_internal.h"
#include "htp_math_pure.h"

#define HMX_Q4S_W_SCALE 8.0f

static inline HVX_Vector hmx_splat_f32(float val) {
    uint32_t bits = 0u;
    HTP_ASSERT(sizeof(bits) == sizeof(val) && sizeof(HVX_Vector) == 128u);
    memcpy(&bits, &val, sizeof(bits));
    return Q6_V_vsplat_R((int32_t) bits);
}

static inline HVX_Vector hmx_add_sf(HVX_Vector a, HVX_Vector b) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(HTP_EXL3_INV_SQRT128 > 0.0f);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
}

static inline HVX_Vector hmx_mpy_sf(HVX_Vector a, HVX_Vector b) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(HTP_EXL3_INV_SQRT128 > 0.0f);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
}

static inline HVX_Vector hmx_gdn_sub_sf(HVX_Vector a, HVX_Vector b) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u && HTP_EXL3_INV_SQRT128 > 0.0f);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b));
}

static inline HVX_Vector hmx_gdn_exp_neg_v(HVX_Vector x) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u && HTP_EXL3_INV_SQRT128 > 0.0f);
    const HVX_Vector z = Q6_V_vzero(), v40 = hmx_splat_f32(-40.0f);
    const HVX_Vector xc = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmin_VsfVsf(x, z), v40);
    const HVX_Vector scaled = hmx_mpy_sf(xc, hmx_splat_f32(1.4426950408889634f));
    const HVX_Vector k_i = Q6_Vw_equals_Vsf(hmx_add_sf(scaled, hmx_splat_f32(-0.5f)));
    const HVX_Vector r = hmx_gdn_sub_sf(xc,
        hmx_mpy_sf(Q6_Vsf_equals_Vw(k_i), hmx_splat_f32(0.6931471805599453f)));
    HVX_Vector p = hmx_add_sf(hmx_splat_f32(0.041666668f),
        hmx_mpy_sf(r, hmx_splat_f32(0.008333334f)));
    p = hmx_add_sf(hmx_splat_f32(0.16666667f), hmx_mpy_sf(r, p));
    p = hmx_add_sf(hmx_splat_f32(0.5f), hmx_mpy_sf(r, p));
    p = hmx_add_sf(hmx_splat_f32(1.0f), hmx_mpy_sf(r, p));
    p = hmx_add_sf(hmx_splat_f32(1.0f), hmx_mpy_sf(r, p));
    const HVX_Vector pow2k = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(k_i, Q6_V_vsplat_R(127)), 23);
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x, v40), hmx_mpy_sf(p, pow2k), z);
}

static inline HVX_Vector hmx_gdn_rsqrt_v(HVX_Vector x) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u && HTP_EXL3_INV_SQRT128 > 0.0f);
    const HVX_Vector z = Q6_V_vzero(), half_x = hmx_mpy_sf(hmx_splat_f32(0.5f), x);
    const HVX_Vector th = hmx_splat_f32(1.5f);
    HVX_Vector y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x5F3759DF), Q6_Vw_vasr_VwR(x, 1));
    for (uint32_t it = 0u; it < 3u; ++it) {
        y = hmx_mpy_sf(y, hmx_gdn_sub_sf(th, hmx_mpy_sf(half_x, hmx_mpy_sf(y, y))));
    }
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x, z), y, z);
}

static inline HVX_VectorPair hmx_gdn_exp_neg_v_x2(HVX_Vector x0, HVX_Vector x1) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u && sizeof(HVX_VectorPair) == 256u);
    HTP_ASSERT(HTP_EXL3_INV_SQRT128 > 0.0f);
    const HVX_Vector z = Q6_V_vzero(), v40 = hmx_splat_f32(-40.0f);
    const HVX_Vector xc0 = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmin_VsfVsf(x0, z), v40);
    const HVX_Vector xc1 = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmin_VsfVsf(x1, z), v40);
    const HVX_Vector il2 = hmx_splat_f32(1.4426950408889634f), h05 = hmx_splat_f32(-0.5f);
    HVX_Vector s0 = hmx_mpy_sf(xc0, il2), s1 = hmx_mpy_sf(xc1, il2);
    __asm__("" : "+v"(s0), "+v"(s1));
    const HVX_Vector k0 = Q6_Vw_equals_Vsf(hmx_add_sf(s0, h05));
    const HVX_Vector k1 = Q6_Vw_equals_Vsf(hmx_add_sf(s1, h05));
    const HVX_Vector r0 = hmx_gdn_sub_sf(s0, Q6_Vsf_equals_Vw(k0));
    const HVX_Vector r1 = hmx_gdn_sub_sf(s1, Q6_Vsf_equals_Vw(k1));
    const HVX_Vector c4 = hmx_splat_f32(0.00966637f), c3 = hmx_splat_f32(0.05592198f);
    HVX_Vector p0 = hmx_add_sf(c3, hmx_mpy_sf(r0, c4)), p1 = hmx_add_sf(c3, hmx_mpy_sf(r1, c4));
    const HVX_Vector c2 = hmx_splat_f32(0.24022349f), c1 = hmx_splat_f32(0.69312105f);
    const HVX_Vector c0 = hmx_splat_f32(1.0f);
    p0 = hmx_add_sf(c2, hmx_mpy_sf(r0, p0)); p1 = hmx_add_sf(c2, hmx_mpy_sf(r1, p1));
    p0 = hmx_add_sf(c1, hmx_mpy_sf(r0, p0)); p1 = hmx_add_sf(c1, hmx_mpy_sf(r1, p1));
    p0 = hmx_add_sf(c0, hmx_mpy_sf(r0, p0)); p1 = hmx_add_sf(c0, hmx_mpy_sf(r1, p1));
    const HVX_Vector c127 = Q6_V_vsplat_R(127);
    const HVX_Vector e0 = hmx_mpy_sf(p0, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(k0, c127), 23));
    const HVX_Vector e1 = hmx_mpy_sf(p1, Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(k1, c127), 23));
    return Q6_W_vcombine_VV(
        Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x1, v40), e1, z),
        Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x0, v40), e0, z));
}

static inline HVX_VectorPair hmx_gdn_sigmoid_v_x2(HVX_Vector x0, HVX_Vector x1) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u && sizeof(HVX_VectorPair) == 256u);
    HTP_ASSERT(HTP_EXL3_INV_SQRT128 > 0.0f);
    const HVX_Vector m_abs = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector m_sgn = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector c40 = hmx_splat_f32(40.0f);
    const HVX_Vector ax0 = Q6_Vsf_vmin_VsfVsf(Q6_V_vand_VV(x0, m_abs), c40);
    const HVX_Vector ax1 = Q6_Vsf_vmin_VsfVsf(Q6_V_vand_VV(x1, m_abs), c40);
    const HVX_VectorPair zp = hmx_gdn_exp_neg_v_x2(
        Q6_V_vxor_VV(ax0, m_sgn), Q6_V_vxor_VV(ax1, m_sgn));
    const HVX_Vector z0 = Q6_V_lo_W(zp), z1 = Q6_V_hi_W(zp);
    const HVX_Vector one = hmx_splat_f32(1.0f), two = hmx_splat_f32(2.0f);
    const HVX_Vector y0 = hmx_add_sf(one, z0), y1 = hmx_add_sf(one, z1);
    const HVX_Vector a2 = hmx_splat_f32(0.3230f), a1 = hmx_splat_f32(-1.4538f);
    const HVX_Vector a0 = hmx_splat_f32(2.1208f);
    HVX_Vector r0 = hmx_add_sf(hmx_mpy_sf(y0, hmx_add_sf(hmx_mpy_sf(a2, y0), a1)), a0);
    HVX_Vector r1 = hmx_add_sf(hmx_mpy_sf(y1, hmx_add_sf(hmx_mpy_sf(a2, y1), a1)), a0);
    r0 = hmx_mpy_sf(r0, hmx_gdn_sub_sf(two, hmx_mpy_sf(y0, r0)));
    r1 = hmx_mpy_sf(r1, hmx_gdn_sub_sf(two, hmx_mpy_sf(y1, r1)));
    const HVX_Vector zv = Q6_V_vzero();
    return Q6_W_vcombine_VV(
        Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(zv, x1), hmx_mpy_sf(z1, r1), r1),
        Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(zv, x0), hmx_mpy_sf(z0, r0), r0));
}

static inline HVX_Vector hmx_gdn_sigmoid_v(HVX_Vector x) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u && HTP_EXL3_INV_SQRT128 > 0.0f);
    const HVX_Vector m_abs = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector m_sgn = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector ax = Q6_Vsf_vmin_VsfVsf(Q6_V_vand_VV(x, m_abs), hmx_splat_f32(40.0f));
    const HVX_Vector z = hmx_gdn_exp_neg_v(Q6_V_vxor_VV(ax, m_sgn));
    const HVX_Vector y = hmx_add_sf(hmx_splat_f32(1.0f), z), two = hmx_splat_f32(2.0f);
    HVX_Vector r = hmx_add_sf(hmx_mpy_sf(y, hmx_add_sf(
        hmx_mpy_sf(hmx_splat_f32(0.3230f), y), hmx_splat_f32(-1.4538f))),
        hmx_splat_f32(2.1208f));
    r = hmx_mpy_sf(r, hmx_gdn_sub_sf(two, hmx_mpy_sf(y, r)));
    r = hmx_mpy_sf(r, hmx_gdn_sub_sf(two, hmx_mpy_sf(y, r)));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(Q6_V_vzero(), x), hmx_mpy_sf(z, r), r);
}

static inline HVX_Vector hmx_gdn_softplus_v(HVX_Vector x) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u && HTP_EXL3_INV_SQRT128 > 0.0f);
    const HVX_Vector z0 = Q6_V_vzero(), one = hmx_splat_f32(1.0f);
    const HVX_Vector ax = Q6_V_vand_VV(x, Q6_V_vsplat_R(0x7FFFFFFF));
    const HVX_Vector z = hmx_gdn_exp_neg_v(Q6_V_vxor_VV(ax, Q6_V_vsplat_R((int32_t) 0x80000000u)));
    HVX_Vector m = hmx_add_sf(one, z);
    const HVX_VectorPred hi = Q6_Q_vcmp_gt_VsfVsf(m, hmx_splat_f32(1.41421356237f));
    m = Q6_V_vmux_QVV(hi, hmx_mpy_sf(m, hmx_splat_f32(0.5f)), m);
    const HVX_Vector eln2 = Q6_V_vmux_QVV(hi, hmx_splat_f32(0.6931471805599453f), z0);
    const HVX_Vector den = hmx_add_sf(m, one), two = hmx_splat_f32(2.0f);
    HVX_Vector r = hmx_add_sf(hmx_splat_f32(0.9707f), hmx_mpy_sf(hmx_splat_f32(-0.2355f), den));
    for (uint32_t it = 0u; it < 3u; ++it) {
        r = hmx_mpy_sf(r, hmx_gdn_sub_sf(two, hmx_mpy_sf(den, r)));
    }
    const HVX_Vector u = hmx_mpy_sf(hmx_gdn_sub_sf(m, one), r), u2 = hmx_mpy_sf(u, u);
    HVX_Vector p = hmx_add_sf(hmx_splat_f32(0.28571430f),
        hmx_mpy_sf(hmx_splat_f32(0.22222222f), u2));
    p = hmx_add_sf(hmx_splat_f32(0.40000001f), hmx_mpy_sf(p, u2));
    p = hmx_add_sf(hmx_splat_f32(0.66666669f), hmx_mpy_sf(p, u2));
    p = hmx_add_sf(two, hmx_mpy_sf(p, u2));
    const HVX_Vector sp = hmx_add_sf(Q6_Vsf_vmax_VsfVsf(x, z0),
        hmx_add_sf(hmx_mpy_sf(u, p), eln2));
    return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VsfVsf(x, hmx_splat_f32(-20.0f)), sp, z);
}

__attribute__((noinline))
void htp_hmx_mxfp16_burst(
    const uint16_t *a,
    const uint16_t *w,
    uint16_t *o,
    const uint16_t *sc_one,
    uint32_t nt
) {
    HTP_ASSERT(a != NULL && w != NULL && o != NULL && sc_one != NULL);
    HTP_ASSERT(nt >= 1u && nt <= 32u);
    HTP_ASSERT((((uintptr_t) a) & 2047u) == 0u && (((uintptr_t) w) & 2047u) == 0u);
    HTP_ASSERT((((uintptr_t) o) & 2047u) == 0u && (((uintptr_t) sc_one) & 127u) == 0u);
    const uint32_t lim = nt * 2048u - 1u;
    register uint32_t r0 __asm__("r0") = (uint32_t) (uintptr_t) a;
    register uint32_t r1 __asm__("r1") = (uint32_t) (uintptr_t) w;
    register uint32_t r2 __asm__("r2") = (uint32_t) (uintptr_t) o;
    register uint32_t r3 __asm__("r3") = lim;
    register uint32_t r4 __asm__("r4") = lim;
    register uint32_t r5 __asm__("r5") = 0u;
    register uint32_t r6 __asm__("r6") = (uint32_t) (uintptr_t) sc_one;
    __asm__ volatile(
        ".word 0xa6e0c013\n"
        ".word 0x9206c3fe\n"
        ".word 0x920043e2\n"
        ".word 0x9201e4ef\n"
        ".word 0xa6e2e504\n"
        :: "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(r4), "r"(r5), "r"(r6) : "memory"
    );
}

__attribute__((noinline))
void htp_hmx_pack_a_f32_tile_hvx(
    const float *x_rows,
    uint32_t x_stride,
    uint32_t m_cnt,
    const float *inv_sc,
    uint32_t k0,
    uint16_t *a_tile_out
) {
    HTP_ASSERT(x_rows != NULL && inv_sc != NULL && a_tile_out != NULL);
    HTP_ASSERT(m_cnt >= 1u && m_cnt <= 32u && x_stride >= k0 + 32u);
    HTP_ASSERT((((uintptr_t) a_tile_out) & 127u) == 0u);
    HVX_Vector *dst = (HVX_Vector *) a_tile_out;
    const HVX_Vector z = Q6_V_vzero();
    for (uint32_t p = 0u; p < 16u; ++p) {
        const uint32_t r0 = 2u * p, r1 = r0 + 1u;
        const HVX_Vector xe = (r0 < m_cnt)
            ? ((const HVX_UVector *) (x_rows + (uint64_t) r0 * x_stride + k0))[0] : z;
        const HVX_Vector xo = (r1 < m_cnt)
            ? ((const HVX_UVector *) (x_rows + (uint64_t) r1 * x_stride + k0))[0] : z;
        const HVX_Vector se = (r0 < m_cnt) ? hmx_splat_f32(inv_sc[r0]) : z;
        const HVX_Vector so = (r1 < m_cnt) ? hmx_splat_f32(inv_sc[r1]) : z;
        const HVX_Vector qe = Q6_Vqf32_vmpy_VsfVsf(xe, se);
        const HVX_Vector qo = Q6_Vqf32_vmpy_VsfVsf(xo, so);
        dst[p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(qo, qe));
    }
}

static inline HVX_Vector hmx_bf16_to_hf_scaled(HVX_Vector bf32_bits, float w_scale) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u && w_scale > 0.0f);
    const HVX_Vector f32 = Q6_Vw_vasl_VwR(bf32_bits, 16);
    const HVX_Vector qp = Q6_Vqf32_vmpy_VsfVsf(f32, hmx_splat_f32(w_scale));
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(qp, qp));
}

__attribute__((noinline))
void htp_hmx_dequant_q4s_st_hvx(
    const htp_vec_u *st_raw,
    uint16_t *w_n0_4tiles,
    uint16_t *w_n1_4tiles
) {
    HTP_ASSERT(st_raw != NULL && w_n0_4tiles != NULL && w_n1_4tiles != NULL);
    HTP_ASSERT((((uintptr_t) st_raw) & 127u) == 0u);
    HTP_ASSERT((((uintptr_t) w_n0_4tiles) & 127u) == 0u);
    HTP_ASSERT((((uintptr_t) w_n1_4tiles) & 127u) == 0u);
    const HVX_VectorPair sup = Q6_Wuw_vunpack_Vuh(st_raw[32].v);
    const HVX_Vector sc_hf0 = hmx_bf16_to_hf_scaled(Q6_V_lo_W(sup), HMX_Q4S_W_SCALE);
    const HVX_Vector sc_hf1 = hmx_bf16_to_hf_scaled(Q6_V_hi_W(sup), HMX_Q4S_W_SCALE);
    const HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0F);
    const HVX_Vector v_08 = Q6_V_vsplat_R(0x08080808);
    HVX_Vector *d0 = (HVX_Vector *) w_n0_4tiles;
    HVX_Vector *d1 = (HVX_Vector *) w_n1_4tiles;
    HVX_Vector p = st_raw[0].v;
    HVX_VectorPair up0 = Q6_Wh_vunpack_Vb(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(p, v_0f), v_08));
    HVX_VectorPair up1 = Q6_Wh_vunpack_Vb(Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(p, 4), v_08));
    HVX_VectorPair dl0 = Q6_W_vdeal_VVR(Q6_V_hi_W(up0), Q6_V_lo_W(up0), -4);
    HVX_VectorPair dl1 = Q6_W_vdeal_VVR(Q6_V_hi_W(up1), Q6_V_lo_W(up1), -4);
    for (uint32_t kc = 0u; kc < 31u; ++kc) {
        p = st_raw[kc + 1u].v;
        up0 = Q6_Wh_vunpack_Vb(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(p, v_0f), v_08));
        up1 = Q6_Wh_vunpack_Vb(Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(p, 4), v_08));
        const HVX_VectorPair ndl0 = Q6_W_vdeal_VVR(Q6_V_hi_W(up0), Q6_V_lo_W(up0), -4);
        const HVX_VectorPair ndl1 = Q6_W_vdeal_VVR(Q6_V_hi_W(up1), Q6_V_lo_W(up1), -4);
        d0[2u * kc + 0u] = Q6_Vhf_equals_Vqf16(
            Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(dl0)), sc_hf0));
        d0[2u * kc + 1u] = Q6_Vhf_equals_Vqf16(
            Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(dl0)), sc_hf0));
        d1[2u * kc + 0u] = Q6_Vhf_equals_Vqf16(
            Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(dl1)), sc_hf1));
        d1[2u * kc + 1u] = Q6_Vhf_equals_Vqf16(
            Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(dl1)), sc_hf1));
        dl0 = ndl0;
        dl1 = ndl1;
    }
    d0[62u] = Q6_Vhf_equals_Vqf16(
        Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(dl0)), sc_hf0));
    d0[63u] = Q6_Vhf_equals_Vqf16(
        Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(dl0)), sc_hf0));
    d1[62u] = Q6_Vhf_equals_Vqf16(
        Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(dl1)), sc_hf1));
    d1[63u] = Q6_Vhf_equals_Vqf16(
        Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(dl1)), sc_hf1));
}

__attribute__((noinline))
static void hmx_t32x16_from_tmp16(htp_vec_u tmp[16], htp_vec_u dst[16], uint16_t *w_tile_out) {
    HTP_ASSERT(tmp != NULL && dst != NULL && w_tile_out != NULL);
    HTP_ASSERT((((uintptr_t) tmp) & 127u) == 0u && (((uintptr_t) w_tile_out) & 127u) == 0u);
    for (uint32_t j = 0u; j < 8u; ++j) {
        const HVX_VectorPair p = Q6_W_vshuff_VVR(tmp[2u * j + 1u].v, tmp[2u * j].v, -4);
        dst[j].v = Q6_V_lo_W(p);
        dst[8u + j].v = Q6_V_hi_W(p);
    }
    for (uint32_t h = 0u; h < 16u; h += 8u) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            const HVX_VectorPair p = Q6_W_vshuff_VVR(
                dst[h + 2u * j + 1u].v, dst[h + 2u * j].v, -8);
            tmp[h + j].v = Q6_V_lo_W(p);
            tmp[h + 4u + j].v = Q6_V_hi_W(p);
        }
    }
    for (uint32_t b = 0u; b < 16u; b += 4u) {
        for (uint32_t j = 0u; j < 2u; ++j) {
            const HVX_VectorPair p = Q6_W_vshuff_VVR(
                tmp[b + 2u * j + 1u].v, tmp[b + 2u * j].v, -16);
            dst[b + j].v = Q6_V_lo_W(p);
            dst[b + 2u + j].v = Q6_V_hi_W(p);
        }
    }
    for (uint32_t b = 0u; b < 16u; b += 2u) {
        const HVX_VectorPair p = Q6_W_vshuff_VVR(dst[b + 1u].v, dst[b].v, -32);
        tmp[b].v = Q6_V_lo_W(p);
        tmp[b + 1u].v = Q6_V_hi_W(p);
    }
    HVX_Vector *out = (HVX_Vector *) w_tile_out;
    for (uint32_t p_idx = 0u; p_idx < 8u; ++p_idx) {
        const HVX_VectorPair p = Q6_W_vshuff_VVR(tmp[8u + p_idx].v, tmp[p_idx].v, -64);
        out[2u * p_idx + 0u] = Q6_V_lo_W(p);
        out[2u * p_idx + 1u] = Q6_V_hi_W(p);
    }
}

__attribute__((noinline))
void htp_hmx_pack_f16_w_tile_hvx(
    const uint16_t *w_rows,
    uint32_t w_stride,
    uint32_t n_cnt,
    uint32_t k0,
    htp_vec_u scratch32[32],
    uint16_t *w_tile_out
) {
    HTP_ASSERT(w_rows != NULL && scratch32 != NULL && w_tile_out != NULL);
    HTP_ASSERT(n_cnt >= 1u && n_cnt <= 32u && w_stride >= k0 + 32u);
    HTP_ASSERT((((uintptr_t) w_tile_out) & 127u) == 0u && (((uintptr_t) scratch32) & 127u) == 0u);
    htp_vec_u *tmp = scratch32, *dst = scratch32 + 16u;
    const HVX_Vector z = Q6_V_vzero();
    for (uint32_t n = 0u; n < 16u; ++n) {
        const HVX_Vector r0 = (n < n_cnt)
            ? ((const HVX_UVector *) (w_rows + (uint64_t) n * w_stride + k0))[0] : z;
        const HVX_Vector r1 = (n + 16u < n_cnt)
            ? ((const HVX_UVector *) (w_rows + (uint64_t) (n + 16u) * w_stride + k0))[0] : z;
        tmp[n].v = Q6_V_lo_W(Q6_W_vshuff_VVR(r1, r0, -64));
    }
    hmx_t32x16_from_tmp16(tmp, dst, w_tile_out);
}

__attribute__((noinline))
void htp_hmx_pack_i8_w_tile_hvx(
    const int8_t *w_rows,
    uint32_t w_stride,
    uint32_t n_cnt,
    uint32_t k0,
    htp_vec_u scratch32[32],
    uint16_t *w_tile_out
) {
    HTP_ASSERT(w_rows != NULL && scratch32 != NULL && w_tile_out != NULL);
    HTP_ASSERT(n_cnt >= 1u && n_cnt <= 32u && w_stride >= k0 + 32u);
    HTP_ASSERT((((uintptr_t) w_tile_out) & 127u) == 0u && (((uintptr_t) scratch32) & 127u) == 0u);
    htp_vec_u *tmp = scratch32, *dst = scratch32 + 16u;
    const HVX_Vector z = Q6_V_vzero();
    const HVX_Vector inv8 = Q6_V_vsplat_R(0x30003000);
    for (uint32_t n = 0u; n < 16u; ++n) {
        HVX_Vector h0 = z, h1 = z;
        if (n < n_cnt) {
            const HVX_Vector b0 =
                ((const HVX_UVector *) (w_rows + (uint64_t) n * w_stride + k0))[0];
            const HVX_VectorPair w16 = Q6_Wh_vsxt_Vb(b0);
            const HVX_Vector l0 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(w16), Q6_V_lo_W(w16), -2));
            h0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(l0), inv8));
        }
        if (n + 16u < n_cnt) {
            const HVX_Vector b1 = ((const HVX_UVector *) (
                w_rows + (uint64_t) (n + 16u) * w_stride + k0))[0];
            const HVX_VectorPair w16 = Q6_Wh_vsxt_Vb(b1);
            const HVX_Vector l1 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(w16), Q6_V_lo_W(w16), -2));
            h1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(l1), inv8));
        }
        tmp[n].v = Q6_V_lo_W(Q6_W_vshuff_VVR(h1, h0, -64));
    }
    hmx_t32x16_from_tmp16(tmp, dst, w_tile_out);
}

__attribute__((always_inline))
static inline void hmx_i8_row_to_2hf(
    const int8_t *row,
    HVX_Vector inv8,
    HVX_Vector *h_lo,
    HVX_Vector *h_hi
) {
    HTP_ASSERT(row != NULL && h_lo != NULL && h_hi != NULL);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    const HVX_Vector b = ((const HVX_UVector *) row)[0];
    const HVX_VectorPair w16 = Q6_Wh_vsxt_Vb(b);
    const HVX_VectorPair s = Q6_W_vshuff_VVR(Q6_V_hi_W(w16), Q6_V_lo_W(w16), -2);
    *h_lo = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(s)), inv8));
    *h_hi = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(s)), inv8));
}

__attribute__((noinline))
void htp_hmx_pack_i8_w_4tiles_hvx(
    const int8_t *w_rows,
    uint32_t w_stride,
    uint32_t n_cnt,
    uint32_t k0,
    htp_vec_u scratch80[80],
    uint16_t *w_4tiles_out
) {
    HTP_ASSERT(w_rows != NULL && scratch80 != NULL && w_4tiles_out != NULL);
    HTP_ASSERT(n_cnt >= 1u && n_cnt <= 32u && w_stride >= k0 + 128u);
    HTP_ASSERT((((uintptr_t) w_4tiles_out) & 127u) == 0u);
    HTP_ASSERT((((uintptr_t) scratch80) & 127u) == 0u);
    htp_vec_u *t0 = scratch80, *t1 = scratch80 + 16u;
    htp_vec_u *t2 = scratch80 + 32u, *t3 = scratch80 + 48u, *dst = scratch80 + 64u;
    const HVX_Vector z = Q6_V_vzero(), inv8 = Q6_V_vsplat_R(0x30003000);
    for (uint32_t n = 0u; n < 16u; ++n) {
        HVX_Vector h0a = z, h0b = z, h1a = z, h1b = z;
        if (n < n_cnt) {
            hmx_i8_row_to_2hf(w_rows + (uint64_t) n * w_stride + k0, inv8, &h0a, &h0b);
        }
        if (n + 16u < n_cnt) {
            hmx_i8_row_to_2hf(w_rows + (uint64_t) (n + 16u) * w_stride + k0, inv8, &h1a, &h1b);
        }
        const HVX_VectorPair p01 = Q6_W_vshuff_VVR(h1a, h0a, -64);
        const HVX_VectorPair p23 = Q6_W_vshuff_VVR(h1b, h0b, -64);
        t0[n].v = Q6_V_lo_W(p01);
        t1[n].v = Q6_V_hi_W(p01);
        t2[n].v = Q6_V_lo_W(p23);
        t3[n].v = Q6_V_hi_W(p23);
    }
    hmx_t32x16_from_tmp16(t0, dst, w_4tiles_out + 0u * 1024u);
    hmx_t32x16_from_tmp16(t1, dst, w_4tiles_out + 1u * 1024u);
    hmx_t32x16_from_tmp16(t2, dst, w_4tiles_out + 2u * 1024u);
    hmx_t32x16_from_tmp16(t3, dst, w_4tiles_out + 3u * 1024u);
}

__attribute__((noinline))
__attribute__((noinline))
void htp_hmx_uncrouton_o_acc_hvx(
    const uint16_t *o_tile,
    const float *x_eff_sc,
    uint32_t m_cnt,
    uint32_t first_kchunk,
    float *y_pre_32x32
) {
    HTP_ASSERT(o_tile != NULL && x_eff_sc != NULL && y_pre_32x32 != NULL);
    HTP_ASSERT(m_cnt >= 1u && m_cnt <= 32u && first_kchunk <= 1u);
    HTP_ASSERT((((uintptr_t) o_tile) & 127u) == 0u && (((uintptr_t) y_pre_32x32) & 127u) == 0u);
    const HVX_Vector *ov = (const HVX_Vector *) o_tile;
    HVX_Vector *yv = (HVX_Vector *) y_pre_32x32;
    const HVX_Vector one_hf = Q6_V_vsplat_R(0x3C003C00);
    if (first_kchunk != 0u) {
        for (uint32_t p = 0u; p < (m_cnt >> 1u); ++p) {
            const uint32_t r0 = 2u * p, r1 = r0 + 1u;
            const HVX_VectorPair pr = Q6_Wqf32_vmpy_VhfVhf(ov[p], one_hf);
            yv[r0] = hmx_mpy_sf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pr)), hmx_splat_f32(x_eff_sc[r0]));
            yv[r1] = hmx_mpy_sf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pr)), hmx_splat_f32(x_eff_sc[r1]));
        }
        if ((m_cnt & 1u) != 0u) {
            const uint32_t r0 = m_cnt - 1u, p = m_cnt >> 1u;
            const HVX_VectorPair pr = Q6_Wqf32_vmpy_VhfVhf(ov[p], one_hf);
            yv[r0] = hmx_mpy_sf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pr)), hmx_splat_f32(x_eff_sc[r0]));
        }
        return;
    }
    for (uint32_t p = 0u; p < (m_cnt >> 1u); ++p) {
        const uint32_t r0 = 2u * p, r1 = r0 + 1u;
        const HVX_VectorPair pr = Q6_Wqf32_vmpy_VhfVhf(ov[p], one_hf);
        const HVX_Vector t0 = Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pr)), hmx_splat_f32(x_eff_sc[r0]));
        const HVX_Vector t1 = Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pr)), hmx_splat_f32(x_eff_sc[r1]));
        yv[r0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(t0, yv[r0]));
        yv[r1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(t1, yv[r1]));
    }
    if ((m_cnt & 1u) != 0u) {
        const uint32_t r0 = m_cnt - 1u, p = m_cnt >> 1u;
        const HVX_VectorPair pr = Q6_Wqf32_vmpy_VhfVhf(ov[p], one_hf);
        const HVX_Vector t0 = Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pr)), hmx_splat_f32(x_eff_sc[r0]));
        yv[r0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(t0, yv[r0]));
    }
}

__attribute__((noinline))
void htp_hmx_uncrouton_o_scaled_acc_hvx(
    const uint16_t *o_tile,
    const float *x_eff_sc,
    const float *w_post_sc,
    uint32_t m_cnt,
    uint32_t first_kchunk,
    float *y_pre_32x32
) {
    HTP_ASSERT(o_tile != NULL && x_eff_sc != NULL && w_post_sc != NULL && y_pre_32x32 != NULL);
    HTP_ASSERT(m_cnt >= 1u && m_cnt <= 32u && first_kchunk <= 1u);
    HTP_ASSERT((((uintptr_t) o_tile) & 127u) == 0u && (((uintptr_t) y_pre_32x32) & 127u) == 0u);
    const HVX_Vector *ov = (const HVX_Vector *) o_tile;
    HVX_Vector *yv = (HVX_Vector *) y_pre_32x32;
    const HVX_Vector wsc = ((const HVX_UVector *) w_post_sc)[0];
    const HVX_Vector one_hf = Q6_V_vsplat_R(0x3C003C00);
    if (first_kchunk != 0u) {
        for (uint32_t p = 0u; p < (m_cnt >> 1u); ++p) {
            const uint32_t r0 = 2u * p, r1 = r0 + 1u;
            const HVX_VectorPair pr = Q6_Wqf32_vmpy_VhfVhf(ov[p], one_hf);
            yv[r0] = hmx_mpy_sf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pr)),
                hmx_mpy_sf(wsc, hmx_splat_f32(x_eff_sc[r0])));
            yv[r1] = hmx_mpy_sf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pr)),
                hmx_mpy_sf(wsc, hmx_splat_f32(x_eff_sc[r1])));
        }
        if ((m_cnt & 1u) != 0u) {
            const uint32_t r0 = m_cnt - 1u, p = m_cnt >> 1u;
            const HVX_VectorPair pr = Q6_Wqf32_vmpy_VhfVhf(ov[p], one_hf);
            yv[r0] = hmx_mpy_sf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pr)),
                hmx_mpy_sf(wsc, hmx_splat_f32(x_eff_sc[r0])));
        }
        return;
    }
    for (uint32_t p = 0u; p < (m_cnt >> 1u); ++p) {
        const uint32_t r0 = 2u * p, r1 = r0 + 1u;
        const HVX_VectorPair pr = Q6_Wqf32_vmpy_VhfVhf(ov[p], one_hf);
        const HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pr)),
            hmx_mpy_sf(wsc, hmx_splat_f32(x_eff_sc[r0])));
        const HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pr)),
            hmx_mpy_sf(wsc, hmx_splat_f32(x_eff_sc[r1])));
        yv[r0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(q0, yv[r0]));
        yv[r1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(q1, yv[r1]));
    }
    if ((m_cnt & 1u) != 0u) {
        const uint32_t r0 = m_cnt - 1u, p = m_cnt >> 1u;
        const HVX_VectorPair pr = Q6_Wqf32_vmpy_VhfVhf(ov[p], one_hf);
        const HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pr)),
            hmx_mpy_sf(wsc, hmx_splat_f32(x_eff_sc[r0])));
        yv[r0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(q0, yv[r0]));
    }
}

__attribute__((noinline))
void htp_hmx_pack_f32_w_tile_hvx(
    const float *w_rows,
    uint32_t w_stride,
    uint32_t n_cnt,
    uint32_t k0,
    float inv_sc,
    htp_vec_u scratch32[32],
    uint16_t *w_tile_out
) {
    HTP_ASSERT(w_rows != NULL && scratch32 != NULL && w_tile_out != NULL);
    HTP_ASSERT(n_cnt >= 1u && n_cnt <= 32u && w_stride >= k0 + 32u);
    HTP_ASSERT((((uintptr_t) w_tile_out) & 127u) == 0u && (((uintptr_t) scratch32) & 127u) == 0u);
    htp_vec_u *tmp = scratch32, *dst = scratch32 + 16u;
    const HVX_Vector z = Q6_V_vzero(), vs = hmx_splat_f32(inv_sc);
    for (uint32_t n = 0u; n < 16u; ++n) {
        const HVX_Vector r0 = (n < n_cnt)
            ? ((const HVX_UVector *) (w_rows + (uint64_t) n * w_stride + k0))[0] : z;
        const HVX_Vector r1 = (n + 16u < n_cnt)
            ? ((const HVX_UVector *) (w_rows + (uint64_t) (n + 16u) * w_stride + k0))[0] : z;
        const HVX_VectorPair eo = Q6_W_vdeal_VVR(
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1, vs)),
            Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0, vs)), -4);
        tmp[n].v = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vadd_VsfVsf(Q6_V_hi_W(eo), z),
            Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(eo), z)));
    }
    hmx_t32x16_from_tmp16(tmp, dst, w_tile_out);
}

__attribute__((noinline))
void htp_hmx_pack_f32_mat_tile_hvx(
    const float *mat,
    uint32_t stride,
    uint32_t r_cnt,
    float inv_sc,
    uint16_t *tile_out
) {
    HTP_ASSERT(mat != NULL && tile_out != NULL && r_cnt >= 1u && r_cnt <= 32u);
    HTP_ASSERT(stride >= 32u && (((uintptr_t) tile_out) & 127u) == 0u);
    HVX_Vector *dst = (HVX_Vector *) tile_out;
    const HVX_Vector z = Q6_V_vzero(), vs = hmx_splat_f32(inv_sc);
    for (uint32_t p = 0u; p < 16u; ++p) {
        const uint32_t r0 = 2u * p, r1 = r0 + 1u;
        const HVX_Vector xe = (r0 < r_cnt)
            ? ((const HVX_UVector *) (mat + (uint64_t) r0 * stride))[0] : z;
        const HVX_Vector xo = (r1 < r_cnt)
            ? ((const HVX_UVector *) (mat + (uint64_t) r1 * stride))[0] : z;
        dst[p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(xo, vs), Q6_Vqf32_vmpy_VsfVsf(xe, vs)));
    }
}

static inline float hmx_gdn_amax_vecs(const float *buf, uint32_t nv) {
    HTP_ASSERT(buf != NULL && nv >= 1u && sizeof(HVX_Vector) == 128u);
    const HVX_Vector m_abs = Q6_V_vsplat_R(0x7FFFFFFF);
    HVX_Vector vmax = Q6_V_vzero();
    if (((((uintptr_t) buf) & 127u) == 0u) && ((nv & 3u) == 0u)) {
        const HVX_Vector *av = (const HVX_Vector *) buf;
        HVX_Vector v0 = vmax, v1 = vmax, v2 = vmax, v3 = vmax;
        for (uint32_t v = 0u; v < nv; v += 4u) {
            v0 = Q6_Vsf_vmax_VsfVsf(v0, Q6_V_vand_VV(av[v + 0u], m_abs));
            v1 = Q6_Vsf_vmax_VsfVsf(v1, Q6_V_vand_VV(av[v + 1u], m_abs));
            v2 = Q6_Vsf_vmax_VsfVsf(v2, Q6_V_vand_VV(av[v + 2u], m_abs));
            v3 = Q6_Vsf_vmax_VsfVsf(v3, Q6_V_vand_VV(av[v + 3u], m_abs));
        }
        vmax = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3));
    } else {
        const HVX_UVector *uv = (const HVX_UVector *) buf;
        for (uint32_t v = 0u; v < nv; ++v) {
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(uv[v], m_abs));
        }
    }
    for (uint32_t sh = 64u; sh >= 4u; sh >>= 1u) {
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, (int32_t) sh));
    }
    const float a = htp_f32_from_bits((uint32_t) Q6_R_vextract_VR(vmax, 0));
    return (a > 1e-12f) ? a : 1e-12f;
}

static const int32_t __attribute__((aligned(128))) g_hmx_gdn_lane_idx[32] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
};

static inline float hmx_gdn_hsum_vec(HVX_Vector acc) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(HTP_EXL3_INV_SQRT128 > 0.0f);
    for (uint32_t sh = 64u; sh >= 4u; sh >>= 1u) {
        acc = hmx_add_sf(acc, Q6_V_vror_VR(acc, (int32_t) sh));
    }
    return htp_f32_from_bits((uint32_t) Q6_R_vextract_VR(acc, 0));
}

static inline float hmx_gdn_hmax_vec(HVX_Vector vmax) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(HTP_EXL3_INV_SQRT128 > 0.0f);
    for (uint32_t sh = 64u; sh >= 4u; sh >>= 1u) {
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, (int32_t) sh));
    }
    const float a = htp_f32_from_bits((uint32_t) Q6_R_vextract_VR(vmax, 0));
    return (a > 1e-12f) ? a : 1e-12f;
}

static inline float hmx_gdn_sum_sq4(const float *p) {
    HTP_ASSERT(p != NULL && sizeof(HVX_Vector) == 128u);
    HTP_ASSERT((((uintptr_t) p) & 127u) == 0u);
    const HVX_Vector *sv = (const HVX_Vector *) p;
    const HVX_Vector s0 = sv[0], s1 = sv[1], s2 = sv[2], s3 = sv[3];
    const HVX_Vector a0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(s0, s0), Q6_Vqf32_vmpy_VsfVsf(s1, s1)));
    const HVX_Vector a1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
        Q6_Vqf32_vmpy_VsfVsf(s2, s2), Q6_Vqf32_vmpy_VsfVsf(s3, s3)));
    return hmx_gdn_hsum_vec(hmx_add_sf(a0, a1));
}

static inline void hmx_gdn_copy4(const float *src, float dst[128]) {
    HTP_ASSERT(src != NULL && dst != NULL && sizeof(HVX_Vector) == 128u);
    HTP_ASSERT((((uintptr_t) src) & 127u) == 0u && (((uintptr_t) dst) & 127u) == 0u);
    const HVX_Vector *sv = (const HVX_Vector *) src;
    HVX_Vector *du = (HVX_Vector *) dst;
    du[0] = sv[0]; du[1] = sv[1]; du[2] = sv[2]; du[3] = sv[3];
}

static inline void hmx_gdn_zero4(float dst[128]) {
    HTP_ASSERT(dst != NULL && sizeof(HVX_Vector) == 128u);
    const HVX_Vector z = Q6_V_vzero();
    HVX_Vector *du = (HVX_Vector *) dst;
    du[0] = z; du[1] = z; du[2] = z; du[3] = z;
}

static inline void hmx_gdn_prep_pack_qk_tiles(
    htp_gdn_wy_ws_t *ws,
    const float *q_in,
    const float *k_in,
    const float *iq,
    const float *ik,
    uint32_t t_cnt
) {
    HTP_ASSERT(ws != NULL && q_in != NULL && k_in != NULL && iq != NULL && ik != NULL);
    HTP_ASSERT(t_cnt >= 1u && t_cnt <= 32u && (((uintptr_t) q_in | (uintptr_t) k_in) & 127u) == 0u);
    const HVX_Vector zv = Q6_V_vzero(), v4 = hmx_splat_f32(4.0f);
    const uint32_t np_full = t_cnt >> 1u;
    for (uint32_t p = 0u; p < np_full; ++p) {
        const uint32_t r0 = 2u * p, r1 = r0 + 1u;
        const HVX_Vector viq0 = hmx_splat_f32(iq[r0] * 32.0f);
        const HVX_Vector viq1 = hmx_splat_f32(iq[r1] * 32.0f);
        const HVX_Vector vik0 = hmx_splat_f32(ik[r0]), vik1 = hmx_splat_f32(ik[r1]);
        const HVX_Vector *q0 = (const HVX_Vector *) (q_in + r0 * 128u);
        const HVX_Vector *q1 = (const HVX_Vector *) (q_in + r1 * 128u);
        const HVX_Vector *k0 = (const HVX_Vector *) (k_in + r0 * 128u);
        const HVX_Vector *k1 = (const HVX_Vector *) (k_in + r1 * 128u);
        HVX_Vector *kf0 = (HVX_Vector *) ws->k_f32[r0], *kf1 = (HVX_Vector *) ws->k_f32[r1];
        for (uint32_t kt = 0u; kt < 4u; ++kt) {
            ((HVX_Vector *) &ws->a_t[4u + kt][0])[p] = Q6_Vhf_equals_Wqf32(
                Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(q1[kt], viq1),
                    Q6_Vqf32_vmpy_VsfVsf(q0[kt], viq0)));
            const HVX_Vector kn0 = hmx_mpy_sf(k0[kt], vik0), kn1 = hmx_mpy_sf(k1[kt], vik1);
            kf0[kt] = kn0; kf1[kt] = kn1;
            ((HVX_Vector *) &ws->a_t[kt][0])[p] = Q6_Vhf_equals_Wqf32(
                Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(kn1, v4),
                    Q6_Vqf32_vmpy_VsfVsf(kn0, v4)));
        }
    }
    for (uint32_t p = np_full; p < 16u; ++p) {
        const uint32_t r0 = 2u * p, r1 = r0 + 1u;
        const HVX_Vector viq0 = hmx_splat_f32(iq[r0] * 32.0f);
        const HVX_Vector viq1 = hmx_splat_f32(iq[r1] * 32.0f);
        const HVX_Vector vik0 = hmx_splat_f32(ik[r0]), vik1 = hmx_splat_f32(ik[r1]);
        const HVX_Vector *q0 = (const HVX_Vector *) (q_in + r0 * 128u);
        const HVX_Vector *k0 = (const HVX_Vector *) (k_in + r0 * 128u);
        HVX_Vector *kf0 = (HVX_Vector *) ws->k_f32[r0], *kf1 = (HVX_Vector *) ws->k_f32[r1];
        for (uint32_t kt = 0u; kt < 4u; ++kt) {
            const HVX_Vector xq0 = (r0 < t_cnt) ? q0[kt] : zv;
            const HVX_Vector xk0 = (r0 < t_cnt) ? k0[kt] : zv;
            ((HVX_Vector *) &ws->a_t[4u + kt][0])[p] = Q6_Vhf_equals_Wqf32(
                Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(zv, viq1),
                    Q6_Vqf32_vmpy_VsfVsf(xq0, viq0)));
            const HVX_Vector kn0 = hmx_mpy_sf(xk0, vik0), kn1 = hmx_mpy_sf(zv, vik1);
            kf0[kt] = kn0; kf1[kt] = kn1;
            ((HVX_Vector *) &ws->a_t[kt][0])[p] = Q6_Vhf_equals_Wqf32(
                Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(kn1, v4),
                    Q6_Vqf32_vmpy_VsfVsf(kn0, v4)));
        }
    }
}

__attribute__((noinline))
static void hmx_gdn_pack_kt_and_sw(htp_gdn_wy_ws_t *ws, htp_gdn_l1_t *l1) {
    HTP_ASSERT(ws != NULL && l1 != NULL && sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(l1->s_amax_next > 0.0f);
    for (uint32_t kt = 0u; kt < 4u; ++kt) {
        htp_hmx_pack_f32_w_tile_hvx(&ws->k_f32[0][0], 128u, 32u, kt * 32u, 4.0f,
            (htp_vec_u *) &ws->s_w[0][0][0], &ws->k_w[kt][0]);
    }
    const float s_inv = 4.0f / l1->s_amax_next;
    l1->s_eff = l1->s_amax_next * 0.25f;
    const HVX_Vector vs = hmx_splat_f32(s_inv);
    for (uint32_t mg = 0u; mg < 4u; ++mg) {
        for (uint32_t p = 0u; p < 16u; ++p) {
            const HVX_Vector *s0 = (const HVX_Vector *) ws->s_f32[mg * 32u + 2u * p];
            const HVX_Vector *s1 = (const HVX_Vector *) ws->s_f32[mg * 32u + 2u * p + 1u];
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                ((HVX_Vector *) &ws->s_w[nt][mg][0])[p] = Q6_Vhf_equals_Wqf32(
                    Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(s1[nt], vs),
                        Q6_Vqf32_vmpy_VsfVsf(s0[nt], vs)));
            }
        }
    }
}

void htp_hmx_gdn_wy_init_s_amax_hvx(htp_gdn_wy_ws_t *ws) {
    HTP_ASSERT(ws != NULL && sizeof(htp_gdn_wy_ws_t) == 218u * 1024u);
    ws->s_amax_next = hmx_gdn_amax_vecs(&ws->s_f32[0][0], 512u);
    HTP_ASSERT(ws->s_amax_next > 0.0f);
}

__attribute__((noinline))
void htp_hmx_gdn_wy_prep_p1_hvx(
    htp_gdn_wy_ws_t *ws,
    htp_gdn_l1_t *l1,
    const htp_gdn_b_args_t *a,
    const float *qkvz_vtcm,
    uint32_t c0,
    uint32_t t_cnt,
    uint32_t h
) {
    HTP_ASSERT(ws != NULL && l1 != NULL && a != NULL && qkvz_vtcm != NULL && h < a->vh_tot);
    HTP_ASSERT(t_cnt >= 1u && t_cnt <= 32u && c0 + t_cnt <= a->batch_b && a->hd == 128u);
    const float ea = htp_expf_pure(a->alog[h]), dtb = a->dtb[h];
    const float inv_s128 = htp_rsqrtf_pure(128.0f);
    const float *q_in = qkvz_vtcm, *k_in = qkvz_vtcm + 4096u, *v_in = qkvz_vtcm + 8192u;
    for (uint32_t t = 0u; t < 32u; ++t) {
        if (t < t_cnt) {
            const float *abm = a->ab_mat + (uint64_t) (c0 + t) * a->ab_stride;
            l1->q_sq[t] = hmx_gdn_sum_sq4(q_in + t * 128u);
            l1->k_sq[t] = hmx_gdn_sum_sq4(k_in + t * 128u);
            hmx_gdn_copy4(v_in + t * 128u, ws->d_f32[t]);
            l1->ab_a[t] = abm[h] + dtb;
            l1->ab_b[t] = abm[a->vh_tot + h];
        } else {
            l1->q_sq[t] = 0.0f; l1->k_sq[t] = 0.0f; l1->ab_a[t] = 0.0f; l1->ab_b[t] = 0.0f;
            hmx_gdn_zero4(ws->d_f32[t]);
        }
    }
    const HVX_Vector veps = hmx_splat_f32(a->eps);
    *(HVX_Vector *) l1->iq = hmx_mpy_sf(
        hmx_gdn_rsqrt_v(hmx_add_sf(*(HVX_Vector *) l1->q_sq, veps)),
        hmx_splat_f32(inv_s128));
    *(HVX_Vector *) l1->ik = hmx_gdn_rsqrt_v(hmx_add_sf(*(HVX_Vector *) l1->k_sq, veps));
    *(HVX_Vector *) l1->gs = hmx_mpy_sf(hmx_splat_f32(-ea),
        hmx_gdn_softplus_v(*(HVX_Vector *) l1->ab_a));
    *(HVX_Vector *) l1->beta = hmx_gdn_sigmoid_v(*(HVX_Vector *) l1->ab_b);
    for (uint32_t t = t_cnt; t < 32u; ++t) {
        l1->iq[t] = 0.0f; l1->ik[t] = 0.0f; l1->gs[t] = 0.0f; l1->beta[t] = 0.0f;
    }
    float g_sum = 0.0f;
    for (uint32_t t = 0u; t < 32u; ++t) { g_sum += l1->gs[t]; l1->big_g[t] = g_sum; }
    hmx_gdn_prep_pack_qk_tiles(ws, q_in, k_in, l1->iq, l1->ik, t_cnt);
    hmx_gdn_pack_kt_and_sw(ws, l1);
}

__attribute__((noinline))
static float hmx_gdn_wy_uncrouton_ks_qs(htp_gdn_wy_ws_t *ws, htp_gdn_l1_t *l1) {
    HTP_ASSERT(ws != NULL && l1 != NULL && sizeof(HVX_Vector) == 128u);
    const HVX_Vector one_hf = Q6_V_vsplat_R(0x3C003C00);
    const HVX_Vector m_abs = Q6_V_vsplat_R(0x7FFFFFFF);
    float *eg = l1->dec_end;
    *(HVX_Vector *) eg = hmx_gdn_exp_neg_v(*(const HVX_Vector *) l1->big_g);
    HVX_Vector vmax = Q6_V_vzero();
    for (uint32_t p = 0u; p < 16u; ++p) {
        const uint32_t r0 = 2u * p, r1 = r0 + 1u;
        const HVX_Vector vk0 = hmx_splat_f32(0.25f * l1->s_eff * eg[r0]);
        const HVX_Vector vk1 = hmx_splat_f32(0.25f * l1->s_eff * eg[r1]);
        const HVX_Vector vq0 = hmx_splat_f32(0.03125f * l1->s_eff * eg[r0]);
        const HVX_Vector vq1 = hmx_splat_f32(0.03125f * l1->s_eff * eg[r1]);
        const HVX_Vector vb0 = hmx_splat_f32(l1->beta[r0]), vb1 = hmx_splat_f32(l1->beta[r1]);
        HVX_Vector *d0v = (HVX_Vector *) ws->d_f32[r0], *d1v = (HVX_Vector *) ws->d_f32[r1];
        HVX_Vector *q0v = (HVX_Vector *) ws->qs_f32[r0], *q1v = (HVX_Vector *) ws->qs_f32[r1];
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const HVX_VectorPair pk = Q6_Wqf32_vmpy_VhfVhf(
                ((const HVX_Vector *) &ws->o_t[nt][0])[p], one_hf);
            const HVX_VectorPair pq = Q6_Wqf32_vmpy_VhfVhf(
                ((const HVX_Vector *) &ws->o_t[4u + nt][0])[p], one_hf);
            const HVX_Vector dn0 = hmx_mpy_sf(vb0, hmx_gdn_sub_sf(d0v[nt],
                hmx_mpy_sf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pk)), vk0)));
            const HVX_Vector dn1 = hmx_mpy_sf(vb1, hmx_gdn_sub_sf(d1v[nt],
                hmx_mpy_sf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pk)), vk1)));
            d0v[nt] = dn0; d1v[nt] = dn1;
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(dn0, m_abs));
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(dn1, m_abs));
            q0v[nt] = hmx_mpy_sf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pq)), vq0);
            q1v[nt] = hmx_mpy_sf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pq)), vq1);
        }
    }
    return hmx_gdn_hmax_vec(vmax);
}

__attribute__((noinline))
static void hmx_gdn_wy_build_lp(htp_gdn_wy_ws_t *ws, htp_gdn_l1_t *l1, uint32_t t_cnt) {
    HTP_ASSERT(ws != NULL && l1 != NULL && t_cnt >= 1u && t_cnt <= 32u);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    const HVX_Vector one_hf = Q6_V_vsplat_R(0x3C003C00), zv = Q6_V_vzero();
    const HVX_Vector skk = hmx_splat_f32(0.0625f), sqk = hmx_splat_f32(0.0078125f);
    const HVX_Vector *o8 = (const HVX_Vector *) &ws->o_t[8][0];
    const HVX_Vector *o9 = (const HVX_Vector *) &ws->o_t[9][0];
    HVX_Vector *lv = (HVX_Vector *) l1->l_mat[0], *pv = (HVX_Vector *) ws->p_mat[0];
    for (uint32_t p = 0u; p < 16u; ++p) {
        const uint32_t r0 = 2u * p, r1 = r0 + 1u;
        const HVX_VectorPair pk = Q6_Wqf32_vmpy_VhfVhf(o8[p], one_hf);
        const HVX_VectorPair pq = Q6_Wqf32_vmpy_VhfVhf(o9[p], one_hf);
        lv[r0] = hmx_mpy_sf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pk)), skk);
        lv[r1] = hmx_mpy_sf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pk)), skk);
        pv[r0] = hmx_mpy_sf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pq)), sqk);
        pv[r1] = hmx_mpy_sf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pq)), sqk);
    }
    const HVX_Vector v_idx = *(const HVX_Vector *) g_hmx_gdn_lane_idx;
    const HVX_Vector v_bg = *(const HVX_Vector *) l1->big_g;
    for (uint32_t t = 0u; t < 32u; t += 2u) {
        const HVX_VectorPair gp = hmx_gdn_exp_neg_v_x2(
            hmx_gdn_sub_sf(hmx_splat_f32(l1->big_g[t + 0u]), v_bg),
            hmx_gdn_sub_sf(hmx_splat_f32(l1->big_g[t + 1u]), v_bg));
        const HVX_Vector g0 = Q6_V_lo_W(gp), g1 = Q6_V_hi_W(gp);
        const HVX_VectorPred m0 = Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R((int32_t) (t + 0u)), v_idx);
        const HVX_VectorPred m1 = Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R((int32_t) (t + 1u)), v_idx);
        lv[t + 0u] = Q6_V_vmux_QVV(m0,
            hmx_mpy_sf(lv[t + 0u], hmx_mpy_sf(g0, hmx_splat_f32(l1->beta[t + 0u]))), zv);
        lv[t + 1u] = Q6_V_vmux_QVV(m1,
            hmx_mpy_sf(lv[t + 1u], hmx_mpy_sf(g1, hmx_splat_f32(l1->beta[t + 1u]))), zv);
        pv[t + 0u] = (t + 0u < t_cnt) ? Q6_V_vmux_QVV(
            Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R((int32_t) (t + 1u)), v_idx),
            hmx_mpy_sf(pv[t + 0u], g0), zv) : zv;
        pv[t + 1u] = (t + 1u < t_cnt) ? Q6_V_vmux_QVV(
            Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R((int32_t) (t + 2u)), v_idx),
            hmx_mpy_sf(pv[t + 1u], g1), zv) : zv;
    }
}

__attribute__((noinline))
static void hmx_gdn_wy_invert_l(htp_gdn_l1_t *l1, uint32_t t_cnt) {
    HTP_ASSERT(l1 != NULL && t_cnt >= 1u && t_cnt <= 32u);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HVX_Vector *w_mat = (HVX_Vector *) &l1->w_mat[0][0];
    const HVX_Vector zv = Q6_V_vzero();
    for (uint32_t t = 0u; t < 32u; ++t) { w_mat[t] = zv; }
    for (uint32_t t = 0u; t < 32u; ++t) { l1->w_mat[t][t] = 1.0f; }
    for (uint32_t t = 1u; t < t_cnt; ++t) {
        HVX_Vector wt0 = w_mat[t], wt1 = zv, wt2 = zv, wt3 = zv;
        uint32_t j = 0u;
        for (; j + 3u < t; j += 4u) {
            wt0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(
                hmx_splat_f32(-l1->l_mat[t][j + 0u]), w_mat[j + 0u]), wt0));
            wt1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(
                hmx_splat_f32(-l1->l_mat[t][j + 1u]), w_mat[j + 1u]), wt1));
            wt2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(
                hmx_splat_f32(-l1->l_mat[t][j + 2u]), w_mat[j + 2u]), wt2));
            wt3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(
                hmx_splat_f32(-l1->l_mat[t][j + 3u]), w_mat[j + 3u]), wt3));
        }
        HVX_Vector wt = hmx_add_sf(hmx_add_sf(wt0, wt1), hmx_add_sf(wt2, wt3));
        for (; j < t; ++j) {
            wt = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(hmx_splat_f32(-l1->l_mat[t][j]), w_mat[j]), wt));
        }
        w_mat[t] = wt;
    }
}

__attribute__((noinline))
static float hmx_gdn_scale_k_dec(htp_gdn_wy_ws_t *ws, htp_gdn_l1_t *l1, uint32_t t_cnt) {
    HTP_ASSERT(ws != NULL && l1 != NULL && t_cnt >= 1u && t_cnt <= 32u);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    *(HVX_Vector *) l1->dec_end = hmx_gdn_exp_neg_v(
        hmx_gdn_sub_sf(hmx_splat_f32(l1->big_g[31]), *(const HVX_Vector *) l1->big_g));
    const HVX_Vector m_abs = Q6_V_vsplat_R(0x7FFFFFFF);
    HVX_Vector vmax = Q6_V_vzero();
    for (uint32_t j = 0u; j < t_cnt; ++j) {
        const HVX_Vector vd = hmx_splat_f32(l1->dec_end[j]);
        HVX_Vector *kj = (HVX_Vector *) ws->k_f32[j];
        for (uint32_t v = 0u; v < 4u; ++v) {
            const HVX_Vector kv = hmx_mpy_sf(kj[v], vd);
            kj[v] = kv;
            vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(kv, m_abs));
        }
    }
    return hmx_gdn_hmax_vec(vmax);
}

__attribute__((noinline))
static void hmx_gdn_pack_d_kw(htp_gdn_wy_ws_t *ws, float d_inv) {
    HTP_ASSERT(ws != NULL && d_inv > 0.0f && sizeof(HVX_Vector) == 128u);
    const HVX_Vector vd = hmx_splat_f32(d_inv);
    for (uint32_t p = 0u; p < 16u; ++p) {
        const HVX_Vector *d0 = (const HVX_Vector *) ws->d_f32[2u * p];
        const HVX_Vector *d1 = (const HVX_Vector *) ws->d_f32[2u * p + 1u];
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            ((HVX_Vector *) &ws->k_w[nt][0])[p] = Q6_Vhf_equals_Wqf32(
                Q6_W_vcombine_VV(Q6_Vqf32_vmpy_VsfVsf(d1[nt], vd),
                    Q6_Vqf32_vmpy_VsfVsf(d0[nt], vd)));
        }
    }
}

__attribute__((noinline))
static void hmx_gdn_wy_pack_p2(
    htp_gdn_wy_ws_t *ws,
    htp_gdn_l1_t *l1,
    uint32_t t_cnt,
    float d_amax
) {
    HTP_ASSERT(ws != NULL && l1 != NULL && t_cnt >= 1u && t_cnt <= 32u && d_amax > 0.0f);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    const float p_amax = hmx_gdn_amax_vecs(&ws->p_mat[0][0], 32u);
    const float w_amax = hmx_gdn_amax_vecs(&l1->w_mat[0][0], 32u);
    const float p_inv = 2.0f / p_amax, p_eff = p_amax * 0.5f;
    const float w_inv = 1.0f / w_amax, w_eff = w_amax;
    htp_hmx_pack_f32_mat_tile_hvx(&ws->p_mat[0][0], 32u, 32u, p_inv, &ws->a_t[4][0]);
    htp_hmx_pack_f32_mat_tile_hvx(&l1->w_mat[0][0], 32u, 32u, w_inv, &ws->a_t[5][0]);
    const float k_amax = hmx_gdn_scale_k_dec(ws, l1, t_cnt);
    const float k_inv = 2.0f / k_amax, k_eff = k_amax * 0.5f;
    for (uint32_t i = 0u; i < 4u; ++i) {
        htp_hmx_pack_f32_w_tile_hvx(&ws->k_f32[0][0], 128u, 32u, i * 32u, k_inv,
            (htp_vec_u *) &ws->s_w[0][0][0], &ws->a_t[i][0]);
    }
    const float d_inv = 2.0f / d_amax, d_eff = d_amax * 0.5f;
    hmx_gdn_pack_d_kw(ws, d_inv);
    l1->o_intra_eff = p_eff * w_eff * d_eff;
    l1->ds_eff = k_eff * w_eff * d_eff;
}

void htp_hmx_gdn_wy_mid_hvx(htp_gdn_wy_ws_t *ws, htp_gdn_l1_t *l1, uint32_t t_cnt) {
    HTP_ASSERT(ws != NULL && l1 != NULL && sizeof(htp_gdn_wy_ws_t) == 218u * 1024u);
    HTP_ASSERT(t_cnt >= 1u && t_cnt <= 32u);
    const float d_amax = hmx_gdn_wy_uncrouton_ks_qs(ws, l1);
    hmx_gdn_wy_build_lp(ws, l1, t_cnt);
    hmx_gdn_wy_invert_l(l1, t_cnt);
    hmx_gdn_wy_pack_p2(ws, l1, t_cnt, d_amax);
}

__attribute__((noinline))
static void hmx_gdn_gate_rows_x2(
    htp_gdn_wy_ws_t *ws,
    const htp_gdn_b_args_t *a,
    const float *z_vtcm,
    const float *inv_o,
    uint32_t t_cnt
) {
    HTP_ASSERT(ws != NULL && a != NULL && z_vtcm != NULL && inv_o != NULL);
    HTP_ASSERT(t_cnt >= 1u && t_cnt <= 32u && a->hd == 128u);
    HTP_ASSERT((((uintptr_t) z_vtcm) & 127u) == 0u);
    const HVX_UVector *nu = (const HVX_UVector *) a->onorm;
    const uint32_t use_sig = a->use_sigmoid_gate;
    for (uint32_t v = 0u; v < 4u; v += 2u) {
        const HVX_Vector na = nu[v + 0u], nb = nu[v + 1u];
        for (uint32_t t = 0u; t < t_cnt; ++t) {
            const HVX_Vector *zv = (const HVX_Vector *) (z_vtcm + t * 128u);
            HVX_Vector *qu = (HVX_Vector *) ws->qs_f32[t];
            const HVX_Vector vi = hmx_splat_f32(inv_o[t]);
            const HVX_Vector z0 = zv[v + 0u], z1 = zv[v + 1u];
            const HVX_VectorPair sg = hmx_gdn_sigmoid_v_x2(z0, z1);
            HVX_Vector g0 = Q6_V_lo_W(sg), g1 = Q6_V_hi_W(sg);
            if (use_sig == 0u) {
                g0 = hmx_mpy_sf(z0, g0);
                g1 = hmx_mpy_sf(z1, g1);
            }
            qu[v + 0u] = hmx_mpy_sf(hmx_mpy_sf(hmx_mpy_sf(qu[v + 0u], na), vi), g0);
            qu[v + 1u] = hmx_mpy_sf(hmx_mpy_sf(hmx_mpy_sf(qu[v + 1u], nb), vi), g1);
        }
    }
}

__attribute__((noinline))
void htp_hmx_gdn_wy_post_o_norm_gate_hvx(
    htp_gdn_wy_ws_t *ws,
    htp_gdn_l1_t *l1,
    const htp_gdn_b_args_t *a,
    const float *z_vtcm,
    uint32_t t_cnt
) {
    HTP_ASSERT(ws != NULL && l1 != NULL && a != NULL && z_vtcm != NULL);
    HTP_ASSERT(t_cnt >= 1u && t_cnt <= 32u && a->hd == 128u && sizeof(HVX_Vector) == 128u);
    const HVX_Vector one_hf = Q6_V_vsplat_R(0x3C003C00), veff = hmx_splat_f32(l1->o_intra_eff);
    float *o_sq = l1->o_sq, *inv_o = l1->inv_o;
    for (uint32_t p = 0u; p < 16u; ++p) {
        const uint32_t r0 = 2u * p, r1 = r0 + 1u;
        HVX_Vector s0 = Q6_V_vzero(), s1 = Q6_V_vzero();
        HVX_Vector *q0 = (HVX_Vector *) ws->qs_f32[r0], *q1 = (HVX_Vector *) ws->qs_f32[r1];
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const HVX_VectorPair op = Q6_Wqf32_vmpy_VhfVhf(
                ((const HVX_Vector *) &ws->o_t[16u + nt][0])[p], one_hf);
            const HVX_Vector v0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(op)), veff), q0[nt]));
            const HVX_Vector v1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(op)), veff), q1[nt]));
            q0[nt] = v0; q1[nt] = v1;
            s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v0, v0), s0));
            s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(v1, v1), s1));
        }
        o_sq[r0] = hmx_gdn_hsum_vec(s0);
        o_sq[r1] = hmx_gdn_hsum_vec(s1);
    }
    *(HVX_Vector *) inv_o = hmx_gdn_rsqrt_v(hmx_add_sf(
        hmx_mpy_sf(*(HVX_Vector *) o_sq, hmx_splat_f32(1.0f / 128.0f)),
        hmx_splat_f32(a->eps)));
    hmx_gdn_gate_rows_x2(ws, a, z_vtcm, inv_o, t_cnt);
}

__attribute__((noinline))
void htp_hmx_gdn_wy_finish_p2_hvx(htp_gdn_wy_ws_t *ws, htp_gdn_l1_t *l1) {
    HTP_ASSERT(ws != NULL && l1 != NULL && sizeof(HVX_Vector) == 128u);
    const HVX_Vector one_hf = Q6_V_vsplat_R(0x3C003C00), m_abs = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector vdec = hmx_splat_f32(htp_expf_pure(l1->big_g[31]));
    const HVX_Vector veff = hmx_splat_f32(l1->ds_eff);
    HVX_Vector vmax = Q6_V_vzero();
    for (uint32_t mg = 0u; mg < 4u; ++mg) {
        for (uint32_t p = 0u; p < 16u; ++p) {
            const uint32_t r0 = mg * 32u + 2u * p, r1 = r0 + 1u;
            HVX_Vector *s0 = (HVX_Vector *) ws->s_f32[r0], *s1 = (HVX_Vector *) ws->s_f32[r1];
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const HVX_VectorPair pr = Q6_Wqf32_vmpy_VhfVhf(
                    ((const HVX_Vector *) &ws->o_t[mg * 4u + nt][0])[p], one_hf);
                const HVX_Vector n0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pr)), veff),
                    Q6_Vqf32_vmpy_VsfVsf(s0[nt], vdec)));
                const HVX_Vector n1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pr)), veff),
                    Q6_Vqf32_vmpy_VsfVsf(s1[nt], vdec)));
                s0[nt] = n0; s1[nt] = n1;
                vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(n0, m_abs));
                vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(n1, m_abs));
            }
        }
    }
    l1->s_amax_next = hmx_gdn_hmax_vec(vmax);
}

void htp_hmx_gdn_wy_chunk_core(
    htp_gdn_wy_ws_t *ws,
    const htp_gdn_b_args_t *a,
    const float *qkvz_vtcm,
    uint32_t c0,
    uint32_t t_cnt,
    uint32_t h,
    const uint16_t *sc_one,
    htp_hmx_burst_fn burst_fn
) {
    HTP_ASSERT(ws != NULL && a != NULL && qkvz_vtcm != NULL && sc_one != NULL && burst_fn != NULL);
    HTP_ASSERT(t_cnt >= 1u && t_cnt <= 32u && c0 + t_cnt <= a->batch_b && h < a->vh_tot);
    static __attribute__((aligned(128))) htp_gdn_l1_t sim_gdn_l1;
    sim_gdn_l1.s_amax_next = ws->s_amax_next;
    htp_hmx_gdn_wy_prep_p1_hvx(ws, &sim_gdn_l1, a, qkvz_vtcm, c0, t_cnt, h);
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        burst_fn(&ws->a_t[0][0], &ws->s_w[nt][0][0], &ws->o_t[nt][0], sc_one, 4u);
        burst_fn(&ws->a_t[4u][0], &ws->s_w[nt][0][0], &ws->o_t[4u + nt][0], sc_one, 4u);
    }
    burst_fn(&ws->a_t[0][0], &ws->k_w[0][0], &ws->o_t[8][0], sc_one, 4u);
    burst_fn(&ws->a_t[4u][0], &ws->k_w[0][0], &ws->o_t[9][0], sc_one, 4u);
    htp_hmx_gdn_wy_mid_hvx(ws, &sim_gdn_l1, t_cnt);
    burst_fn(&ws->a_t[4][0], &ws->a_t[5][0], &ws->a_t[6][0], sc_one, 1u);
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
        burst_fn(&ws->a_t[6][0], &ws->k_w[nt][0], &ws->o_t[16u + nt][0], sc_one, 1u);
    }
    for (uint32_t mg = 0u; mg < 4u; ++mg) {
        burst_fn(&ws->a_t[mg][0], &ws->a_t[5][0], &ws->s_w[0][mg][0], sc_one, 1u);
    }
    for (uint32_t mg = 0u; mg < 4u; ++mg) {
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            burst_fn(&ws->s_w[0][mg][0], &ws->k_w[nt][0],
                &ws->o_t[mg * 4u + nt][0], sc_one, 1u);
        }
    }
    htp_hmx_gdn_wy_post_o_norm_gate_hvx(ws, &sim_gdn_l1, a, qkvz_vtcm + 12288u, t_cnt);
    htp_hmx_gdn_wy_finish_p2_hvx(ws, &sim_gdn_l1);
    ws->s_amax_next = sim_gdn_l1.s_amax_next;
}

static inline float hmx_qsa_kv_scan_amax(
    const uint16_t *sc_base,
    uint32_t t0,
    uint32_t blk_len,
    uint32_t sc_tok_stride,
    uint32_t kvh
) {
    HTP_ASSERT(sc_base != NULL && blk_len >= 1u && blk_len <= 32u);
    HTP_ASSERT(sc_tok_stride >= (kvh + 1u) * 4u);
    float max_sc = 0.0f;
    for (uint32_t tb = 0u; tb < blk_len; ++tb) {
        const uint16_t *sp = sc_base + (uint64_t) (t0 + tb) * sc_tok_stride + kvh * 4u;
        for (uint32_t b = 0u; b < 4u; ++b) {
            const float sv = htp_f16_to_f32_pure(sp[b]);
            const float av = (sv < 0.0f) ? -sv : sv;
            if (av > max_sc) { max_sc = av; }
        }
    }
    const float amax = 127.0f * max_sc;
    return (amax > 1e-12f) ? amax : 1e-12f;
}

static inline HVX_VectorPair hmx_qsa_dequant_blk64(const int8_t *src64, float scale) {
    HTP_ASSERT(src64 != NULL && sizeof(HVX_VectorPair) == 256u);
    const HVX_Vector su = ((const HVX_UVector *) src64)[0];
    const HVX_VectorPair w16 = Q6_Wh_vsxt_Vb(su);
    const HVX_Vector h_lin = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(w16), Q6_V_lo_W(w16), -2));
    const HVX_VectorPair w32 = Q6_Ww_vsxt_Vh(h_lin);
    const HVX_VectorPair x32 = Q6_W_vshuff_VVR(Q6_V_hi_W(w32), Q6_V_lo_W(w32), -4);
    const HVX_Vector vs = hmx_splat_f32(scale);
    const HVX_Vector f0 = hmx_mpy_sf(Q6_Vsf_equals_Vw(Q6_V_lo_W(x32)), vs);
    const HVX_Vector f1 = hmx_mpy_sf(Q6_Vsf_equals_Vw(Q6_V_hi_W(x32)), vs);
    return Q6_W_vcombine_VV(f1, f0);
}

__attribute__((noinline))
static void hmx_qsa_dequant_k_blk_tmp(
    const htp_qsa_gqa_tile_args_t *a,
    uint32_t t0,
    uint32_t blk_len,
    float k_inv,
    float *tmp_f32
) {
    HTP_ASSERT(a != NULL && tmp_f32 != NULL && blk_len >= 1u && blk_len <= 32u);
    HTP_ASSERT(a->hd == 256u && k_inv > 0.0f);
    const uint32_t sc_str = a->kv_dim / 64u;
    for (uint32_t tb = 0u; tb < blk_len; ++tb) {
        const uint32_t t = t0 + tb;
        const int8_t *kp = (const int8_t *) a->kc + (uint64_t) t * a->kv_dim + a->kvh * 256u;
        const uint16_t *sp = a->ks + (uint64_t) t * sc_str + a->kvh * 4u;
        HVX_Vector *dv = (HVX_Vector *) (tmp_f32 + tb * 256u);
        for (uint32_t b = 0u; b < 4u; ++b) {
            const float sc = htp_f16_to_f32_pure(sp[b]) * k_inv;
            const HVX_VectorPair fp = hmx_qsa_dequant_blk64(kp + b * 64u, sc);
            dv[2u * b + 0u] = Q6_V_lo_W(fp);
            dv[2u * b + 1u] = Q6_V_hi_W(fp);
        }
    }
}

__attribute__((noinline))
static void hmx_qsa_pack_q_rows_f32(
    htp_qsa_hmx_ws_t *ws,
    htp_qsa_l1_t *l1,
    const htp_qsa_gqa_tile_args_t *a,
    float *tmp_q_f32
) {
    HTP_ASSERT(ws != NULL && l1 != NULL && a != NULL && tmp_q_f32 != NULL && a->hd == 256u);
    const uint32_t nq = a->tm * a->g_cnt;
    HTP_ASSERT(nq >= 1u && nq <= 32u);
    const HVX_Vector z = Q6_V_vzero(), m_abs = Q6_V_vsplat_R(0x7FFFFFFF);
    for (uint32_t q = 0u; q < 32u; ++q) {
        l1->m_max[q] = -1e30f; l1->d_sum[q] = 0.0f;
        HVX_Vector *ov = (HVX_Vector *) ws->o_acc[q];
        for (uint32_t v = 0u; v < 8u; ++v) { ov[v] = z; }
    }
    for (uint32_t dt = 0u; dt < a->tm; ++dt) {
        for (uint32_t g = 0u; g < a->g_cnt; ++g) {
            const uint32_t qi = dt * a->g_cnt + g;
            const HVX_UVector *qu = (const HVX_UVector *) (
                a->q_base + (uint64_t) dt * a->q_tok_stride + (uint64_t) g * a->q_head_stride);
            HVX_Vector *qd = (HVX_Vector *) (tmp_q_f32 + qi * 256u), vmax = z;
            for (uint32_t v = 0u; v < 8u; ++v) {
                const HVX_Vector x = qu[v];
                qd[v] = x;
                vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(x, m_abs));
            }
            const float am = hmx_gdn_hmax_vec(vmax);
            l1->inv_q[qi] = 4.0f / am;
            l1->eff_q[qi] = (am * 0.25f) * a->scale;
        }
    }
    for (uint32_t q = nq; q < 32u; ++q) { l1->inv_q[q] = 0.0f; l1->eff_q[q] = 0.0f; }
}

__attribute__((noinline))
void htp_hmx_qsa_prep_q_hvx(
    htp_qsa_hmx_ws_t *ws,
    htp_qsa_l1_t *l1,
    const htp_qsa_gqa_tile_args_t *a,
    float *tmp_q_f32
) {
    HTP_ASSERT(ws != NULL && l1 != NULL && a != NULL && tmp_q_f32 != NULL);
    HTP_ASSERT(a->hd == 256u && a->tm * a->g_cnt <= 32u);
    hmx_qsa_pack_q_rows_f32(ws, l1, a, tmp_q_f32);
    const uint32_t nq = a->tm * a->g_cnt;
    for (uint32_t kt = 0u; kt < 8u; ++kt) {
        htp_hmx_pack_a_f32_tile_hvx(tmp_q_f32, 256u, nq, l1->inv_q, kt * 32u, &ws->q_a[kt][0]);
    }
}

static float hmx_qsa_pack_k_to(
    const htp_qsa_gqa_tile_args_t *a,
    uint32_t t0,
    uint32_t blk_len,
    float *tmp_f32,
    htp_vec_u scr32[32],
    uint16_t k_w_out[8][1024]
) {
    HTP_ASSERT(a != NULL && tmp_f32 != NULL && scr32 != NULL && k_w_out != NULL);
    HTP_ASSERT(blk_len >= 1u && blk_len <= 32u && a->hd == 256u);
    if (a->kv_int8 == 0u) {
        const uint16_t *src = (const uint16_t *) a->kc + (uint64_t) t0 * a->kv_dim + a->kvh * 256u;
        for (uint32_t kt = 0u; kt < 8u; ++kt) {
            htp_hmx_pack_f16_w_tile_hvx(src, a->kv_dim, blk_len, kt * 32u, scr32, &k_w_out[kt][0]);
        }
        return 1.0f;
    }
    const float k_amax = hmx_qsa_kv_scan_amax(a->ks, t0, blk_len, a->kv_dim / 64u, a->kvh);
    const float k_inv = 4.0f / k_amax;
    hmx_qsa_dequant_k_blk_tmp(a, t0, blk_len, k_inv, tmp_f32);
    for (uint32_t kt = 0u; kt < 8u; ++kt) {
        htp_hmx_pack_f32_w_tile_hvx(tmp_f32, 256u, blk_len, kt * 32u, 1.0f, scr32, &k_w_out[kt][0]);
    }
    return k_amax * 0.25f;
}

__attribute__((noinline))
void htp_hmx_qsa_pack_k_blk_hvx(
    htp_qsa_hmx_ws_t *ws,
    htp_qsa_l1_t *l1,
    const htp_qsa_gqa_tile_args_t *a,
    uint32_t t0,
    uint32_t blk_len,
    float *tmp_f32,
    htp_vec_u scr32[32]
) {
    HTP_ASSERT(ws != NULL && l1 != NULL && a != NULL && tmp_f32 != NULL && scr32 != NULL);
    HTP_ASSERT(blk_len >= 1u && blk_len <= 32u && a->hd == 256u);
    l1->k_eff = hmx_qsa_pack_k_to(a, t0, blk_len, tmp_f32, scr32, ws->k_w);
}

__attribute__((noinline))
static void hmx_qsa_pack_v_f16_blk_to(
    const htp_qsa_gqa_tile_args_t *a,
    uint32_t t0,
    uint32_t blk_len,
    uint16_t v_w_out[8][1024]
) {
    HTP_ASSERT(a != NULL && v_w_out != NULL && blk_len >= 1u && blk_len <= 32u);
    HTP_ASSERT(a->hd == 256u && sizeof(HVX_Vector) == 128u);
    const HVX_Vector z = Q6_V_vzero();
    for (uint32_t p = 0u; p < 16u; ++p) {
        const uint32_t r0 = 2u * p, r1 = r0 + 1u;
        const HVX_UVector *e_u = (r0 < blk_len) ? (const HVX_UVector *) (
            (const uint16_t *) a->vc + (uint64_t) (t0 + r0) * a->kv_dim + a->kvh * 256u) : NULL;
        const HVX_UVector *o_u = (r1 < blk_len) ? (const HVX_UVector *) (
            (const uint16_t *) a->vc + (uint64_t) (t0 + r1) * a->kv_dim + a->kvh * 256u) : NULL;
        for (uint32_t b = 0u; b < 4u; ++b) {
            const HVX_Vector ve = (e_u != NULL) ? e_u[b] : z;
            const HVX_Vector vo = (o_u != NULL) ? o_u[b] : z;
            const HVX_VectorPair sh = Q6_W_vshuff_VVR(vo, ve, -2);
            ((HVX_Vector *) &v_w_out[2u * b][0])[p] = Q6_V_lo_W(sh);
            ((HVX_Vector *) &v_w_out[2u * b + 1u][0])[p] = Q6_V_hi_W(sh);
        }
    }
}

__attribute__((noinline))
static void hmx_qsa_pack_v_i8_blk_to(
    const htp_qsa_gqa_tile_args_t *a,
    uint32_t t0,
    uint32_t blk_len,
    float v_inv,
    uint16_t v_w_out[8][1024]
) {
    HTP_ASSERT(a != NULL && v_w_out != NULL && blk_len >= 1u && blk_len <= 32u);
    HTP_ASSERT(a->hd == 256u && v_inv > 0.0f);
    const HVX_Vector z = Q6_V_vzero();
    const uint32_t sc_str = a->kv_dim / 64u;
    for (uint32_t p = 0u; p < 16u; ++p) {
        const uint32_t r0 = 2u * p, r1 = r0 + 1u;
        const int8_t *ve = (r0 < blk_len)
            ? ((const int8_t *) a->vc + (uint64_t) (t0 + r0) * a->kv_dim + a->kvh * 256u) : NULL;
        const int8_t *vo = (r1 < blk_len)
            ? ((const int8_t *) a->vc + (uint64_t) (t0 + r1) * a->kv_dim + a->kvh * 256u) : NULL;
        const uint16_t *se = (ve != NULL)
            ? (a->vs + (uint64_t) (t0 + r0) * sc_str + a->kvh * 4u) : NULL;
        const uint16_t *so = (vo != NULL)
            ? (a->vs + (uint64_t) (t0 + r1) * sc_str + a->kvh * 4u) : NULL;
        for (uint32_t b = 0u; b < 4u; ++b) {
            const HVX_VectorPair fe = (ve != NULL)
                ? hmx_qsa_dequant_blk64(ve + b * 64u, htp_f16_to_f32_pure(se[b]) * v_inv)
                : Q6_W_vcombine_VV(z, z);
            const HVX_VectorPair fo = (vo != NULL)
                ? hmx_qsa_dequant_blk64(vo + b * 64u, htp_f16_to_f32_pure(so[b]) * v_inv)
                : Q6_W_vcombine_VV(z, z);
            ((HVX_Vector *) &v_w_out[2u * b][0])[p] = Q6_Vhf_equals_Wqf32(
                Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(fo), z),
                    Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(fe), z)));
            ((HVX_Vector *) &v_w_out[2u * b + 1u][0])[p] = Q6_Vhf_equals_Wqf32(
                Q6_W_vcombine_VV(Q6_Vqf32_vadd_VsfVsf(Q6_V_hi_W(fo), z),
                    Q6_Vqf32_vadd_VsfVsf(Q6_V_hi_W(fe), z)));
        }
    }
}

static float hmx_qsa_pack_v_to(
    const htp_qsa_gqa_tile_args_t *a,
    uint32_t t0,
    uint32_t blk_len,
    uint16_t v_w_out[8][1024]
) {
    HTP_ASSERT(a != NULL && v_w_out != NULL && blk_len >= 1u && blk_len <= 32u);
    HTP_ASSERT(a->hd == 256u);
    if (a->kv_int8 == 0u) {
        hmx_qsa_pack_v_f16_blk_to(a, t0, blk_len, v_w_out);
        return 1.0f;
    }
    const float v_amax = hmx_qsa_kv_scan_amax(a->vs, t0, blk_len, a->kv_dim / 64u, a->kvh);
    const float v_inv = 4.0f / v_amax;
    hmx_qsa_pack_v_i8_blk_to(a, t0, blk_len, v_inv, v_w_out);
    return v_amax * 0.25f;
}

void htp_hmx_qsa_pack_v_blk_hvx(
    htp_qsa_hmx_ws_t *ws,
    htp_qsa_l1_t *l1,
    const htp_qsa_gqa_tile_args_t *a,
    uint32_t t0,
    uint32_t blk_len
) {
    HTP_ASSERT(ws != NULL && l1 != NULL && a != NULL && blk_len >= 1u && blk_len <= 32u);
    HTP_ASSERT(a->hd == 256u);
    l1->v_eff = hmx_qsa_pack_v_to(a, t0, blk_len, ws->v_w);
}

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
) {
    HTP_ASSERT(a != NULL && k_eff_out != NULL && v_eff_out != NULL);
    HTP_ASSERT(k_w_out != NULL && v_w_out != NULL && blk_len >= 1u && blk_len <= 32u);
    *k_eff_out = hmx_qsa_pack_k_to(a, t0, blk_len, tmp_f32, scr32, k_w_out);
    *v_eff_out = hmx_qsa_pack_v_to(a, t0, blk_len, v_w_out);
}

__attribute__((noinline))
static void hmx_qsa_sm_uncrouton_max(
    htp_qsa_hmx_ws_t *ws,
    htp_qsa_l1_t *l1,
    const htp_qsa_gqa_tile_args_t *a,
    uint32_t t0,
    uint32_t blk_len
) {
    HTP_ASSERT(ws != NULL && l1 != NULL && a != NULL && blk_len >= 1u && blk_len <= 32u);
    HTP_ASSERT(a->tm * a->g_cnt <= 32u && sizeof(HVX_Vector) == 128u);
    const HVX_Vector one_hf = Q6_V_vsplat_R(0x3C003C00), zv = Q6_V_vzero();
    const HVX_Vector *so = (const HVX_Vector *) ws->s_o;
    HVX_Vector *sv = (HVX_Vector *) ws->s_f32[0];
    for (uint32_t p = 0u; p < 16u; ++p) {
        const uint32_t r0 = 2u * p, r1 = r0 + 1u;
        const HVX_VectorPair pr = Q6_Wqf32_vmpy_VhfVhf(so[p], one_hf);
        sv[r0] = hmx_mpy_sf(Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pr)),
            hmx_splat_f32(l1->eff_q[r0] * l1->k_eff));
        sv[r1] = hmx_mpy_sf(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pr)),
            hmx_splat_f32(l1->eff_q[r1] * l1->k_eff));
    }
    const uint32_t nq = a->tm * a->g_cnt;
    const HVX_Vector v_idx = *(const HVX_Vector *) g_hmx_gdn_lane_idx;
    const HVX_Vector v_ninf = hmx_splat_f32(-1e30f);
    float *old_m = l1->inv_p;
    for (uint32_t q = 0u; q < 32u; ++q) { old_m[q] = l1->m_max[q]; }
    for (uint32_t q = nq; q < 32u; ++q) { sv[q] = zv; }
    for (uint32_t dt = 0u, q = 0u; dt < a->tm; ++dt) {
        const uint32_t pos_q = a->pos0 + dt;
        const uint32_t vlen = (t0 > pos_q) ? 0u
            : ((pos_q + 1u - t0 < blk_len) ? (pos_q + 1u - t0) : blk_len);
        const HVX_VectorPred mv = Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R((int32_t) vlen), v_idx);
        for (uint32_t g = 0u; g < a->g_cnt; ++g, ++q) {
            if (vlen == 0u) { sv[q] = zv; continue; }
            HVX_Vector vmax = Q6_V_vmux_QVV(mv, sv[q], v_ninf);
            for (uint32_t sh = 64u; sh >= 4u; sh >>= 1u) {
                vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vror_VR(vmax, (int32_t) sh));
            }
            const float bmax = htp_f32_from_bits((uint32_t) Q6_R_vextract_VR(vmax, 0));
            if (bmax > l1->m_max[q]) { l1->m_max[q] = bmax; }
        }
    }
    *(HVX_Vector *) l1->alpha = (t0 == 0u) ? zv : hmx_gdn_exp_neg_v(
        hmx_gdn_sub_sf(*(const HVX_Vector *) old_m, *(const HVX_Vector *) l1->m_max));
}

__attribute__((noinline))
static void hmx_qsa_sm_exp_g_pairs(
    HVX_Vector *sv_dt,
    const float *m_max_dt,
    float *d_sum_dt,
    const float *alpha_dt,
    float *p_eff_dt,
    uint32_t g_cnt,
    uint32_t vlen,
    float p_eff_c
) {
    HTP_ASSERT(sv_dt != NULL && m_max_dt != NULL && d_sum_dt != NULL);
    HTP_ASSERT(alpha_dt != NULL && p_eff_dt != NULL && g_cnt >= 1u);
    const HVX_Vector v_idx = *(const HVX_Vector *) g_hmx_gdn_lane_idx, zv = Q6_V_vzero();
    const HVX_VectorPred mv = Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R((int32_t) vlen), v_idx);
    uint32_t g = 0u;
    for (; g + 1u < g_cnt; g += 2u) {
        const HVX_VectorPair ep = hmx_gdn_exp_neg_v_x2(
            hmx_gdn_sub_sf(sv_dt[g + 0u], hmx_splat_f32(m_max_dt[g + 0u])),
            hmx_gdn_sub_sf(sv_dt[g + 1u], hmx_splat_f32(m_max_dt[g + 1u])));
        const HVX_Vector pr0 = Q6_V_vmux_QVV(mv, Q6_V_lo_W(ep), zv);
        const HVX_Vector pr1 = Q6_V_vmux_QVV(mv, Q6_V_hi_W(ep), zv);
        sv_dt[g + 0u] = pr0;
        sv_dt[g + 1u] = pr1;
        d_sum_dt[g + 0u] = d_sum_dt[g + 0u] * alpha_dt[g + 0u] + hmx_gdn_hsum_vec(pr0);
        d_sum_dt[g + 1u] = d_sum_dt[g + 1u] * alpha_dt[g + 1u] + hmx_gdn_hsum_vec(pr1);
        p_eff_dt[g + 0u] = p_eff_c;
        p_eff_dt[g + 1u] = p_eff_c;
    }
    if (g < g_cnt) {
        const HVX_Vector pr = Q6_V_vmux_QVV(mv,
            hmx_gdn_exp_neg_v(hmx_gdn_sub_sf(sv_dt[g], hmx_splat_f32(m_max_dt[g]))), zv);
        sv_dt[g] = pr;
        d_sum_dt[g] = d_sum_dt[g] * alpha_dt[g] + hmx_gdn_hsum_vec(pr);
        p_eff_dt[g] = p_eff_c;
    }
}

__attribute__((noinline))
static void hmx_qsa_sm_exp_sum(
    htp_qsa_hmx_ws_t *ws,
    htp_qsa_l1_t *l1,
    const htp_qsa_gqa_tile_args_t *a,
    uint32_t t0,
    uint32_t blk_len
) {
    HTP_ASSERT(ws != NULL && l1 != NULL && a != NULL && blk_len >= 1u && blk_len <= 32u);
    HTP_ASSERT(a->tm * a->g_cnt <= 32u && sizeof(HVX_Vector) == 128u);
    HVX_Vector *sv = (HVX_Vector *) ws->s_f32[0];
    const float p_eff_c = 0.0625f * l1->v_eff;
    for (uint32_t dt = 0u, q = 0u; dt < a->tm; ++dt, q += a->g_cnt) {
        const uint32_t pos_q = a->pos0 + dt;
        const uint32_t vlen = (t0 > pos_q) ? 0u
            : ((pos_q + 1u - t0 < blk_len) ? (pos_q + 1u - t0) : blk_len);
        if (vlen == 0u) {
            for (uint32_t g = 0u; g < a->g_cnt; ++g) { l1->p_eff[q + g] = 0.0f; }
            continue;
        }
        hmx_qsa_sm_exp_g_pairs(sv + q, l1->m_max + q, l1->d_sum + q, l1->alpha + q,
            l1->p_eff + q, a->g_cnt, vlen, p_eff_c);
    }
}

__attribute__((noinline))
static void hmx_qsa_sm_pack_pa(htp_qsa_hmx_ws_t *ws) {
    HTP_ASSERT(ws != NULL && sizeof(HVX_Vector) == 128u);
    HTP_ASSERT((((uintptr_t) ws->p_a) & 127u) == 0u);
    const HVX_Vector *sv = (const HVX_Vector *) ws->s_f32[0];
    HVX_Vector *pa = (HVX_Vector *) ws->p_a;
    const HVX_Vector v16 = hmx_splat_f32(16.0f);
    for (uint32_t p = 0u; p < 16u; ++p) {
        const uint32_t r0 = 2u * p, r1 = r0 + 1u;
        pa[p] = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(sv[r1], v16), Q6_Vqf32_vmpy_VsfVsf(sv[r0], v16)));
    }
}

__attribute__((noinline))
void htp_hmx_qsa_softmax_blk_hvx(
    htp_qsa_hmx_ws_t *ws,
    htp_qsa_l1_t *l1,
    const htp_qsa_gqa_tile_args_t *a,
    uint32_t t0,
    uint32_t blk_len
) {
    HTP_ASSERT(ws != NULL && l1 != NULL && a != NULL && blk_len >= 1u && blk_len <= 32u);
    HTP_ASSERT(a->tm * a->g_cnt <= 32u);
    hmx_qsa_sm_uncrouton_max(ws, l1, a, t0, blk_len);
    hmx_qsa_sm_exp_sum(ws, l1, a, t0, blk_len);
    hmx_qsa_sm_pack_pa(ws);
}

__attribute__((noinline))
void htp_hmx_qsa_accum_pv_hvx(
    htp_qsa_hmx_ws_t *ws,
    const htp_qsa_l1_t *l1,
    uint32_t nq,
    uint32_t t0
) {
    HTP_ASSERT(ws != NULL && l1 != NULL && nq >= 1u && nq <= 32u && sizeof(HVX_Vector) == 128u);
    const HVX_Vector one_hf = Q6_V_vsplat_R(0x3C003C00);
    const uint32_t np = (nq + 1u) >> 1u;
    for (uint32_t p = 0u; p < np; ++p) {
        const uint32_t r0 = 2u * p, r1 = r0 + 1u;
        const HVX_Vector va0 = hmx_splat_f32((t0 == 0u) ? 0.0f : l1->alpha[r0]);
        const HVX_Vector vp0 = hmx_splat_f32(l1->p_eff[r0]);
        const HVX_Vector va1 = hmx_splat_f32((r1 < nq && t0 != 0u) ? l1->alpha[r1] : 0.0f);
        const HVX_Vector vp1 = hmx_splat_f32((r1 < nq) ? l1->p_eff[r1] : 0.0f);
        HVX_Vector *o0 = (HVX_Vector *) ws->o_acc[r0], *o1 = (HVX_Vector *) ws->o_acc[r1];
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            const HVX_VectorPair pr = Q6_Wqf32_vmpy_VhfVhf(
                ((const HVX_Vector *) &ws->pv_o[nt][0])[p], one_hf);
            const HVX_Vector p0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(pr));
            o0[nt] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p0, vp0),
                (t0 == 0u) ? Q6_V_vzero() : hmx_mpy_sf(o0[nt], va0)));
            if (r1 < nq) {
                const HVX_Vector p1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(pr));
                o1[nt] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                    Q6_Vqf32_vmpy_VsfVsf(p1, vp1),
                    (t0 == 0u) ? Q6_V_vzero() : hmx_mpy_sf(o1[nt], va1)));
            }
        }
    }
}

__attribute__((noinline))
void htp_hmx_qsa_finish_out_hvx(
    const htp_qsa_hmx_ws_t *ws,
    const htp_qsa_l1_t *l1,
    const htp_qsa_gqa_tile_args_t *a
) {
    HTP_ASSERT(ws != NULL && l1 != NULL && a != NULL && a->out_base != NULL);
    HTP_ASSERT(a->g_base != NULL && a->hd == 256u && a->tm * a->g_cnt <= 32u);
    for (uint32_t dt = 0u; dt < a->tm; ++dt) {
        for (uint32_t g = 0u; g < a->g_cnt; ++g) {
            const uint32_t qi = dt * a->g_cnt + g;
            const float ds = l1->d_sum[qi];
            const HVX_Vector vinv = hmx_splat_f32((ds > 0.0f) ? (1.0f / ds) : 0.0f);
            const HVX_Vector *ov = (const HVX_Vector *) ws->o_acc[qi];
            const HVX_UVector *gu = (const HVX_UVector *) (
                a->g_base + (uint64_t) dt * a->q_tok_stride + (uint64_t) g * a->q_head_stride);
            HVX_UVector *du = (HVX_UVector *) (a->out_base +
                (uint64_t) dt * a->out_tok_stride + (uint64_t) g * a->out_head_stride);
            for (uint32_t v = 0u; v < 8u; v += 2u) {
                const HVX_VectorPair sg = hmx_gdn_sigmoid_v_x2(gu[v + 0u], gu[v + 1u]);
                du[v + 0u] = hmx_mpy_sf(hmx_mpy_sf(ov[v + 0u], vinv), Q6_V_lo_W(sg));
                du[v + 1u] = hmx_mpy_sf(hmx_mpy_sf(ov[v + 1u], vinv), Q6_V_hi_W(sg));
            }
        }
    }
}

void htp_hmx_qsa_tile_core(
    htp_qsa_hmx_ws_t *ws,
    const htp_qsa_gqa_tile_args_t *a,
    float *tmp_f32,
    htp_vec_u scr32[32],
    const uint16_t *sc_one,
    htp_hmx_burst_fn burst_fn
) {
    HTP_ASSERT(ws != NULL && a != NULL && tmp_f32 != NULL && scr32 != NULL);
    HTP_ASSERT(sc_one != NULL && burst_fn != NULL && a->hd == 256u);
    static __attribute__((aligned(128))) htp_qsa_l1_t sim_qsa_l1;
    const uint32_t nq = a->tm * a->g_cnt, t_max = a->pos0 + a->tm - 1u;
    htp_hmx_qsa_prep_q_hvx(ws, &sim_qsa_l1, a, tmp_f32);
    for (uint32_t t0 = 0u; t0 <= t_max; t0 += 32u) {
        const uint32_t blk_len = (t_max + 1u - t0 < 32u) ? (t_max + 1u - t0) : 32u;
        htp_hmx_qsa_pack_k_blk_hvx(ws, &sim_qsa_l1, a, t0, blk_len, tmp_f32, scr32);
        burst_fn(&ws->q_a[0][0], &ws->k_w[0][0], &ws->s_o[0], sc_one, 8u);
        htp_hmx_qsa_pack_v_blk_hvx(ws, &sim_qsa_l1, a, t0, blk_len);
        htp_hmx_qsa_softmax_blk_hvx(ws, &sim_qsa_l1, a, t0, blk_len);
        for (uint32_t nt = 0u; nt < 8u; ++nt) {
            burst_fn(&ws->p_a[0], &ws->v_w[nt][0], &ws->pv_o[nt][0], sc_one, 1u);
        }
        htp_hmx_qsa_accum_pv_hvx(ws, &sim_qsa_l1, nq, t0);
    }
    htp_hmx_qsa_finish_out_hvx(ws, &sim_qsa_l1, a);
}

#define HMX_FW_S 0x80000000u
static const htp_vec_u g_hmx_fwht_sign[5] = {
    {.w = {
        0u, HMX_FW_S, 0u, HMX_FW_S, 0u, HMX_FW_S, 0u, HMX_FW_S,
        0u, HMX_FW_S, 0u, HMX_FW_S, 0u, HMX_FW_S, 0u, HMX_FW_S,
        0u, HMX_FW_S, 0u, HMX_FW_S, 0u, HMX_FW_S, 0u, HMX_FW_S,
        0u, HMX_FW_S, 0u, HMX_FW_S, 0u, HMX_FW_S, 0u, HMX_FW_S,
    }},
    {.w = {
        0u, 0u, HMX_FW_S, HMX_FW_S, 0u, 0u, HMX_FW_S, HMX_FW_S,
        0u, 0u, HMX_FW_S, HMX_FW_S, 0u, 0u, HMX_FW_S, HMX_FW_S,
        0u, 0u, HMX_FW_S, HMX_FW_S, 0u, 0u, HMX_FW_S, HMX_FW_S,
        0u, 0u, HMX_FW_S, HMX_FW_S, 0u, 0u, HMX_FW_S, HMX_FW_S,
    }},
    {.w = {
        0u, 0u, 0u, 0u, HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S,
        0u, 0u, 0u, 0u, HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S,
        0u, 0u, 0u, 0u, HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S,
        0u, 0u, 0u, 0u, HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S,
    }},
    {.w = {
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S,
    }},
    {.w = {
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S,
        HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S, HMX_FW_S,
    }},
};
#undef HMX_FW_S

static inline void hmx_fwht128_4v_inreg(
    HVX_Vector *v0,
    HVX_Vector *v1,
    HVX_Vector *v2,
    HVX_Vector *v3
) {
    HTP_ASSERT(v0 != NULL && v1 != NULL && v2 != NULL && v3 != NULL);
    HTP_ASSERT((((uintptr_t) g_hmx_fwht_sign) & 127u) == 0u);
    const HVX_Vector a0 = hmx_add_sf(*v0, *v2), a2 = hmx_gdn_sub_sf(*v0, *v2);
    const HVX_Vector a1 = hmx_add_sf(*v1, *v3), a3 = hmx_gdn_sub_sf(*v1, *v3);
    HVX_Vector t0 = hmx_add_sf(a0, a1), t1 = hmx_gdn_sub_sf(a0, a1);
    HVX_Vector t2 = hmx_add_sf(a2, a3), t3 = hmx_gdn_sub_sf(a2, a3);
    for (uint32_t s = 0u; s < 5u; ++s) {
        const HVX_Vector ctrl = Q6_V_vsplat_R((int32_t) (0x04040404u << s));
        const HVX_Vector sgn = g_hmx_fwht_sign[s].v;
        t0 = hmx_add_sf(Q6_V_vdelta_VV(t0, ctrl), Q6_V_vxor_VV(t0, sgn));
        t1 = hmx_add_sf(Q6_V_vdelta_VV(t1, ctrl), Q6_V_vxor_VV(t1, sgn));
        t2 = hmx_add_sf(Q6_V_vdelta_VV(t2, ctrl), Q6_V_vxor_VV(t2, sgn));
        t3 = hmx_add_sf(Q6_V_vdelta_VV(t3, ctrl), Q6_V_vxor_VV(t3, sgn));
    }
    *v0 = t0; *v1 = t1; *v2 = t2; *v3 = t3;
}

void htp_hmx_unpack_scale_f32_hvx(
    const uint8_t *sc_raw,
    uint32_t sc_dtype,
    uint32_t n_elems,
    float mul_const,
    float *dst_f32
) {
    HTP_ASSERT(sc_raw != NULL && dst_f32 != NULL && n_elems > 0u);
    HTP_ASSERT((n_elems % 128u) == 0u && (((uintptr_t) dst_f32) & 127u) == 0u);
    HVX_Vector *dv = (HVX_Vector *) dst_f32;
    const HVX_Vector vm = hmx_splat_f32(mul_const);
    if (sc_dtype == HTP_SCALE_F16) {
        const HVX_UVector *su = (const HVX_UVector *) sc_raw;
        const HVX_Vector one_hf = Q6_V_vsplat_R(0x3C003C00);
        for (uint32_t p = 0u; p < n_elems / 64u; ++p) {
            const HVX_VectorPair wp = Q6_Wqf32_vmpy_VhfVhf(su[p], one_hf);
            const HVX_Vector f0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(wp));
            const HVX_Vector f1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(wp));
            const HVX_VectorPair sp = Q6_W_vshuff_VVR(f1, f0, -4);
            dv[2u * p + 0u] = hmx_mpy_sf(Q6_V_lo_W(sp), vm);
            dv[2u * p + 1u] = hmx_mpy_sf(Q6_V_hi_W(sp), vm);
        }
    } else if (sc_dtype == HTP_SCALE_BF16) {
        const HVX_UVector *su = (const HVX_UVector *) sc_raw;
        for (uint32_t p = 0u; p < n_elems / 64u; ++p) {
            const HVX_VectorPair u32 = Q6_Wuw_vunpack_Vuh(su[p]);
            const HVX_VectorPair sp = Q6_W_vshuff_VVR(
                Q6_Vw_vasl_VwR(Q6_V_hi_W(u32), 16),
                Q6_Vw_vasl_VwR(Q6_V_lo_W(u32), 16), -4);
            dv[2u * p + 0u] = hmx_mpy_sf(Q6_V_lo_W(sp), vm);
            dv[2u * p + 1u] = hmx_mpy_sf(Q6_V_hi_W(sp), vm);
        }
    } else {
        const HVX_UVector *su = (const HVX_UVector *) sc_raw;
        for (uint32_t v = 0u; v < n_elems / 32u; ++v) { dv[v] = hmx_mpy_sf(su[v], vm); }
    }
}

__attribute__((noinline))
static float hmx_rot_fwht128_aligned_amax(
    const HVX_Vector *xv,
    const HVX_Vector *sv,
    HVX_Vector *rv,
    uint32_t n_blk
) {
    HTP_ASSERT(xv != NULL && sv != NULL && rv != NULL && n_blk > 0u);
    HTP_ASSERT((((uintptr_t) xv) & 127u) == 0u && (((uintptr_t) sv) & 127u) == 0u);
    const HVX_Vector m_abs = Q6_V_vsplat_R(0x7FFFFFFF);
    HVX_Vector vmax = Q6_V_vzero();
    for (uint32_t b = 0u; b < n_blk; ++b) {
        const uint32_t i = b * 4u;
        HVX_Vector v0 = hmx_mpy_sf(xv[i + 0u], sv[i + 0u]);
        HVX_Vector v1 = hmx_mpy_sf(xv[i + 1u], sv[i + 1u]);
        HVX_Vector v2 = hmx_mpy_sf(xv[i + 2u], sv[i + 2u]);
        HVX_Vector v3 = hmx_mpy_sf(xv[i + 3u], sv[i + 3u]);
        hmx_fwht128_4v_inreg(&v0, &v1, &v2, &v3);
        rv[i + 0u] = v0; rv[i + 1u] = v1; rv[i + 2u] = v2; rv[i + 3u] = v3;
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(
            Q6_V_vand_VV(v0, m_abs), Q6_V_vand_VV(v1, m_abs)));
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(
            Q6_V_vand_VV(v2, m_abs), Q6_V_vand_VV(v3, m_abs)));
    }
    return hmx_gdn_hmax_vec(vmax);
}

float htp_hmx_rot_fwht128_f32s_amax_hvx(
    const float *x_in,
    const float *suh_f32,
    float *rot_out,
    uint32_t n_blk
) {
    HTP_ASSERT(x_in != NULL && suh_f32 != NULL && rot_out != NULL && n_blk > 0u);
    HTP_ASSERT((((uintptr_t) suh_f32) & 127u) == 0u && (((uintptr_t) rot_out) & 127u) == 0u);
    if ((((uintptr_t) x_in) & 127u) == 0u) {
        return hmx_rot_fwht128_aligned_amax((const HVX_Vector *) x_in,
            (const HVX_Vector *) suh_f32, (HVX_Vector *) rot_out, n_blk);
    }
    const HVX_UVector *xu = (const HVX_UVector *) x_in;
    const HVX_Vector *sv = (const HVX_Vector *) suh_f32;
    HVX_Vector *rv = (HVX_Vector *) rot_out;
    const HVX_Vector m_abs = Q6_V_vsplat_R(0x7FFFFFFF);
    HVX_Vector vmax = Q6_V_vzero();
    for (uint32_t b = 0u; b < n_blk; ++b) {
        const uint32_t i = b * 4u;
        HVX_Vector v0 = hmx_mpy_sf(xu[i + 0u], sv[i + 0u]);
        HVX_Vector v1 = hmx_mpy_sf(xu[i + 1u], sv[i + 1u]);
        HVX_Vector v2 = hmx_mpy_sf(xu[i + 2u], sv[i + 2u]);
        HVX_Vector v3 = hmx_mpy_sf(xu[i + 3u], sv[i + 3u]);
        hmx_fwht128_4v_inreg(&v0, &v1, &v2, &v3);
        rv[i + 0u] = v0; rv[i + 1u] = v1; rv[i + 2u] = v2; rv[i + 3u] = v3;
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(
            Q6_V_vand_VV(v0, m_abs), Q6_V_vand_VV(v1, m_abs)));
        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_Vsf_vmax_VsfVsf(
            Q6_V_vand_VV(v2, m_abs), Q6_V_vand_VV(v3, m_abs)));
    }
    return hmx_gdn_hmax_vec(vmax);
}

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
) {
    HTP_ASSERT(y0 != NULL && y1 != NULL && y2 != NULL && y3 != NULL);
    HTP_ASSERT(svh_f32 != NULL && y_out != NULL && mc > 0u);
    const HVX_Vector *y0v = (const HVX_Vector *) y0, *y1v = (const HVX_Vector *) y1;
    const HVX_Vector *y2v = (const HVX_Vector *) y2, *y3v = (const HVX_Vector *) y3;
    const HVX_Vector *sv = (const HVX_Vector *) svh_f32;
    const HVX_Vector sv0 = sv[0], sv1 = sv[1], sv2 = sv[2], sv3 = sv[3];
    for (uint32_t m = 0u; m < mc; ++m) {
        HVX_Vector v0 = y0v[m], v1 = y1v[m], v2 = y2v[m], v3 = y3v[m];
        hmx_fwht128_4v_inreg(&v0, &v1, &v2, &v3);
        HVX_UVector *du = (HVX_UVector *) (y_out + (uint64_t) m * y_stride + blk_col_off);
        du[0] = hmx_mpy_sf(v0, sv0);
        du[1] = hmx_mpy_sf(v1, sv1);
        du[2] = hmx_mpy_sf(v2, sv2);
        du[3] = hmx_mpy_sf(v3, sv3);
    }
}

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
) {
    HTP_ASSERT(y0 != NULL && y1 != NULL && y2 != NULL && y3 != NULL && svh_f32 != NULL);
    HTP_ASSERT(etm != NULL && etw != NULL && blk_acc != NULL && touched != NULL && mc > 0u);
    HTP_ASSERT(mc <= 128u && etm[0] < 512u && etm[mc - 1u] < 512u);
    const HVX_Vector *y0v = (const HVX_Vector *) y0, *y1v = (const HVX_Vector *) y1;
    const HVX_Vector *y2v = (const HVX_Vector *) y2, *y3v = (const HVX_Vector *) y3;
    const HVX_Vector *sv = (const HVX_Vector *) svh_f32;
    const HVX_Vector sv0 = sv[0], sv1 = sv[1], sv2 = sv[2], sv3 = sv[3];
    for (uint32_t m = 0u; m < mc; ++m) {
        HVX_Vector v0 = y0v[m], v1 = y1v[m], v2 = y2v[m], v3 = y3v[m];
        hmx_fwht128_4v_inreg(&v0, &v1, &v2, &v3);
        const HVX_Vector vw = hmx_splat_f32(etw[m]);
        const HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(hmx_mpy_sf(v0, sv0), vw);
        const HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(hmx_mpy_sf(v1, sv1), vw);
        const HVX_Vector q2 = Q6_Vqf32_vmpy_VsfVsf(hmx_mpy_sf(v2, sv2), vw);
        const HVX_Vector q3 = Q6_Vqf32_vmpy_VsfVsf(hmx_mpy_sf(v3, sv3), vw);
        const uint32_t tok = etm[m], wi = tok >> 6u;
        const uint64_t bit = 1ULL << (tok & 63u);
        HVX_Vector *av = (HVX_Vector *) blk_acc[tok];
        if ((touched[wi] & bit) == 0ULL) {
            touched[wi] |= bit;
            av[0] = Q6_Vsf_equals_Vqf32(q0); av[1] = Q6_Vsf_equals_Vqf32(q1);
            av[2] = Q6_Vsf_equals_Vqf32(q2); av[3] = Q6_Vsf_equals_Vqf32(q3);
        } else {
            av[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(q0, av[0]));
            av[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(q1, av[1]));
            av[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(q2, av[2]));
            av[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(q3, av[3]));
        }
    }
}

void htp_hmx_finish_ypre_up_tmp_hvx(
    const float *y0,
    const float *y1,
    const float *y2,
    const float *y3,
    uint32_t mc,
    const float *svh_f32,
    float *u_out_128
) {
    HTP_ASSERT(y0 != NULL && y1 != NULL && y2 != NULL && y3 != NULL);
    HTP_ASSERT(svh_f32 != NULL && u_out_128 != NULL && mc > 0u);
    const HVX_Vector *y0v = (const HVX_Vector *) y0, *y1v = (const HVX_Vector *) y1;
    const HVX_Vector *y2v = (const HVX_Vector *) y2, *y3v = (const HVX_Vector *) y3;
    const HVX_Vector *sv = (const HVX_Vector *) svh_f32;
    const HVX_Vector sv0 = sv[0], sv1 = sv[1], sv2 = sv[2], sv3 = sv[3];
    HVX_Vector *du = (HVX_Vector *) u_out_128;
    for (uint32_t m = 0u; m < mc; ++m) {
        HVX_Vector v0 = y0v[m], v1 = y1v[m], v2 = y2v[m], v3 = y3v[m];
        hmx_fwht128_4v_inreg(&v0, &v1, &v2, &v3);
        du[4u * m + 0u] = hmx_mpy_sf(v0, sv0);
        du[4u * m + 1u] = hmx_mpy_sf(v1, sv1);
        du[4u * m + 2u] = hmx_mpy_sf(v2, sv2);
        du[4u * m + 3u] = hmx_mpy_sf(v3, sv3);
    }
}
