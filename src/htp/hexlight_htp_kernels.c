// Hexagon v81 HVX INT8 (vrmpy), FP32, and HMX 32x32 FP16 super-tile kernels with UDMA.

#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

#include "htp_v81_internal.h"

union htp_hw_desc0_u {
    hexagon_udma_descriptor_type0_t t0;
    hexagon_udma_descriptor_type1_t t1;
    uint32_t w[8];
    uint8_t raw[32];
} __attribute__((aligned(32)));

_Static_assert(
    sizeof(union htp_hw_desc0_u) == 32u,
    "UDMA descriptor union must remain 32 bytes."
);

struct htp_udma_worker_descs {
    union htp_hw_desc0_u slot[2];
} __attribute__((aligned(64)));

static struct htp_udma_worker_descs g_udma_descs[HTP_MAX_WORKERS];
static __attribute__((aligned(64))) union htp_hw_desc0_u g_chain_descs[HTP_MAX_WORKERS][2][8];
static union htp_hw_desc0_u *g_vtcm_chain_descs = NULL;

struct htp_udma_chain_cache {
    htp_vec_u *chain_buf;
    uint32_t bits2;
    uint32_t use_bypass;
    uint32_t is_vtcm;
    uint32_t cfg_word;
    uint32_t cfg_t1;
};

typedef struct htp_udma_chain_cache htp_udma_chain_cache_t;
static htp_udma_chain_cache_t g_chain_cache[HTP_MAX_WORKERS];
static __attribute__((aligned(128))) uint32_t g_q4lh_x_l1[HTP_MAX_WORKERS][4][32];
htp_prof_data_t *g_htp_prof_w0 = NULL;
uint32_t g_htp_prof_moe_ctx = 0u;

static inline void htp_q4lh_stage_x_l1(uint32_t *xl, HVX_Vector xv) {
    HTP_ASSERT(xl != NULL && (((uintptr_t) xl) & 127u) == 0u);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    ((htp_vec_u *) xl)->v = xv;
    __asm__ volatile("" : "+m"(*(uint32_t (*)[32]) xl) : : "memory");
}

int htp_valid_bits2(uint32_t bits2) {
    HTP_ASSERT(bits2 <= 64u || bits2 > 0u);
    return bits2 == 4u || bits2 == 5u || bits2 == 6u || bits2 == 7u ||
           bits2 == 8u || bits2 == 10u || bits2 == 12u || bits2 == 14u ||
           bits2 == 16u || bits2 == HTP_BITS2_Q4LH;
}

static inline int htp_is_fast_bits2(uint32_t bits2) {
    HTP_ASSERT(htp_valid_bits2(bits2));
    HTP_ASSERT(htp_is_chained_bits2(bits2));
    return bits2 == 5u || bits2 == 6u || bits2 == 8u ||
           bits2 == 10u || bits2 == 12u || bits2 == HTP_BITS2_Q4LH;
}

static inline HVX_Vector htp_splat_f32(float val) {
    union {
        float f;
        int32_t i;
    } cvt;
    cvt.f = val;
    HTP_ASSERT(sizeof(cvt.f) == sizeof(cvt.i));
    return Q6_V_vsplat_R(cvt.i);
}

static inline HVX_Vector htp_sf_add(HVX_Vector a, HVX_Vector b) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(HTP_EXL3_C_MUL1 > 0.0f);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b));
}

static inline HVX_Vector htp_sf_sub(HVX_Vector a, HVX_Vector b) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(HTP_EXL3_C_MUL1 > 0.0f);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b));
}

static inline HVX_Vector htp_sf_mpy(HVX_Vector a, HVX_Vector b) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(HTP_EXL3_C_MUL1 > 0.0f);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b));
}

float htp_f16_to_f32(uint16_t half_bits) {
    const uint32_t sign = (uint32_t) (half_bits >> 15u) << 31u;
    uint32_t exp = ((uint32_t) half_bits >> 10u) & 0x1Fu;
    uint32_t mant = (uint32_t) half_bits & 0x3FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t f32_exp = 113u;
            for (uint32_t s = 0u; s < 10u && (mant & 0x400u) == 0u; ++s) {
                mant <<= 1u;
                f32_exp -= 1u;
            }
            bits = sign | (f32_exp << 23u) | ((mant & 0x3FFu) << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    HTP_ASSERT(exp <= 31u);
    return out;
}

uint16_t htp_f32_to_f16_rtne(float val) {
    uint32_t bits = 0u;
    memcpy(&bits, &val, sizeof(bits));
    const uint32_t sign = (bits >> 16u) & 0x8000u;
    const uint32_t exp_raw = (bits >> 23u) & 0xFFu;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp_raw == 0xFFu) {
        const uint32_t nan_bit = (mant != 0u) ? (0x0200u | (mant >> 13u)) : 0u;
        return (uint16_t) (sign | 0x7C00u | nan_bit);
    }
    const int32_t exp = (int32_t) exp_raw - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) {
            return (uint16_t) sign;
        }
        mant = (mant | 0x800000u) >> (uint32_t) (1 - exp);
        const uint32_t round_sub = 0x1000u + ((mant >> 13u) & 1u);
        return (uint16_t) (sign | ((mant + round_sub) >> 13u));
    }
    if (exp >= 31) {
        return (uint16_t) (sign | 0x7C00u);
    }
    const uint32_t round_bit = 0x0FFFu + ((mant >> 13u) & 1u);
    const uint32_t packed = ((uint32_t) exp << 10u) + ((mant + round_bit) >> 13u);
    HTP_ASSERT((sign & 0x7FFFu) == 0u);
    return (uint16_t) (sign | packed);
}

static inline float htp_scale_elem(
    const uint8_t *raw_scales,
    uint32_t idx,
    uint32_t scale_dtype
) {
    HTP_ASSERT(raw_scales != NULL);
    HTP_ASSERT(scale_dtype == HTP_SCALE_F32 || scale_dtype == 12u ||
               scale_dtype == HTP_SCALE_F16 || scale_dtype == HTP_SCALE_BF16);
    if (scale_dtype == HTP_SCALE_F16) {
        uint16_t h = 0u;
        memcpy(&h, raw_scales + (uint64_t) idx * 2u, sizeof(h));
        return htp_f16_to_f32(h);
    }
    if (scale_dtype == HTP_SCALE_BF16) {
        uint16_t b = 0u;
        memcpy(&b, raw_scales + (uint64_t) idx * 2u, sizeof(b));
        const uint32_t bits = (uint32_t) b << 16u;
        float out = 0.0f;
        memcpy(&out, &bits, sizeof(out));
        return out;
    }
    float out = 0.0f;
    memcpy(&out, raw_scales + (uint64_t) idx * 4u, sizeof(out));
    return out;
}

static void htp_compute_bit_ends(uint32_t bits2, uint32_t ends[256]) {
    HTP_ASSERT(htp_valid_bits2(bits2));
    HTP_ASSERT(ends != NULL);
    if ((bits2 & 1u) == 0u) {
        const uint32_t k = bits2 / 2u;
        for (uint32_t j = 0u; j < 256u; ++j) {
            ends[j] = (j + 1u) * k;
        }
        return;
    }
    const uint32_t ka = bits2 / 2u;
    uint32_t csum[16];
    uint32_t bpb = 0u;
    for (uint32_t j = 0u; j < 16u; ++j) {
        bpb += ka + ((HTP_EXL3_FRAC_MASK >> j) & 1u);
        csum[j] = bpb;
    }
    for (uint32_t j = 0u; j < 256u; ++j) {
        ends[j] = (j / 16u) * bpb + csum[j & 15u];
    }
}

void htp_build_bit_windows_nk(uint32_t bits2, htp_bit_window_t windows_nk[256]) {
    HTP_ASSERT(htp_valid_bits2(bits2));
    HTP_ASSERT(windows_nk != NULL);
    uint8_t perm[256];
    uint32_t ends[256];
    uint32_t idx = 0u;
    for (uint32_t t = 0u; t < 32u; ++t) {
        const uint32_t r0 = 2u * (t % 4u);
        const uint32_t c0 = t / 4u;
        const uint32_t rows[8] = {r0, r0 + 1u, r0 + 8u, r0 + 9u, r0, r0 + 1u, r0 + 8u, r0 + 9u};
        const uint32_t cols[8] = {c0, c0, c0, c0, c0 + 8u, c0 + 8u, c0 + 8u, c0 + 8u};
        for (uint32_t i = 0u; i < 8u; ++i) {
            perm[idx++] = (uint8_t) (16u * rows[i] + cols[i]);
        }
    }
    htp_compute_bit_ends(bits2, ends);
    const int32_t nbits = (int32_t) (128u * bits2);
    const uint32_t nwords = 4u * bits2;
    for (uint32_t j = 0u; j < 256u; ++j) {
        int32_t start = (int32_t) ends[j] - 16;
        if (start < 0) { start += nbits; }
        const uint32_t w0 = ((uint32_t) start) >> 5u;
        const uint32_t w1 = (w0 + 1u == nwords) ? 0u : (w0 + 1u);
        const uint32_t bo = ((uint32_t) start) & 31u;
        const uint32_t nk = (((uint32_t) perm[j]) & 15u) * 16u + (((uint32_t) perm[j]) >> 4u);
        HTP_ASSERT(w0 < nwords && w1 < nwords);
        windows_nk[nk].w_lo = (bo <= 16u) ? 64u : (uint8_t) w0;
        windows_nk[nk].w_hi = (bo <= 16u) ? (uint8_t) w0 : (uint8_t) w1;
        windows_nk[nk].sh_l = (bo <= 16u) ? 0u : (uint8_t) (bo - 16u);
        windows_nk[nk].sh_r = (bo <= 16u) ? (uint8_t) (16u - bo) : (uint8_t) (48u - bo);
    }
    HTP_ASSERT(idx == 256u);
    HTP_ASSERT(windows_nk[0].w_hi < nwords && windows_nk[255].w_hi < nwords);
}

#define FW_S 0x80000000u
static const htp_vec_u g_fwht_sign[5] = {
    {.w = {
        0u, FW_S, 0u, FW_S, 0u, FW_S, 0u, FW_S,
        0u, FW_S, 0u, FW_S, 0u, FW_S, 0u, FW_S,
        0u, FW_S, 0u, FW_S, 0u, FW_S, 0u, FW_S,
        0u, FW_S, 0u, FW_S, 0u, FW_S, 0u, FW_S,
    }},
    {.w = {
        0u, 0u, FW_S, FW_S, 0u, 0u, FW_S, FW_S,
        0u, 0u, FW_S, FW_S, 0u, 0u, FW_S, FW_S,
        0u, 0u, FW_S, FW_S, 0u, 0u, FW_S, FW_S,
        0u, 0u, FW_S, FW_S, 0u, 0u, FW_S, FW_S,
    }},
    {.w = {
        0u, 0u, 0u, 0u, FW_S, FW_S, FW_S, FW_S,
        0u, 0u, 0u, 0u, FW_S, FW_S, FW_S, FW_S,
        0u, 0u, 0u, 0u, FW_S, FW_S, FW_S, FW_S,
        0u, 0u, 0u, 0u, FW_S, FW_S, FW_S, FW_S,
    }},
    {.w = {
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        FW_S, FW_S, FW_S, FW_S, FW_S, FW_S, FW_S, FW_S,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        FW_S, FW_S, FW_S, FW_S, FW_S, FW_S, FW_S, FW_S,
    }},
    {.w = {
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u,
        FW_S, FW_S, FW_S, FW_S, FW_S, FW_S, FW_S, FW_S,
        FW_S, FW_S, FW_S, FW_S, FW_S, FW_S, FW_S, FW_S,
    }},
};
#undef FW_S

void htp_fwht128_inplace(float *vec) {
    HTP_ASSERT(vec != NULL);
    for (uint32_t len = 1u; len < 128u; len <<= 1u) {
        for (uint32_t i = 0u; i < 128u; i += 2u * len) {
            for (uint32_t j = 0u; j < len; ++j) {
                const float a = vec[i + j];
                const float b = vec[i + j + len];
                vec[i + j] = a + b;
                vec[i + j + len] = a - b;
            }
        }
    }
    for (uint32_t i = 0u; i < 128u; ++i) {
        vec[i] *= HTP_EXL3_INV_SQRT128;
    }
    HTP_ASSERT(HTP_EXL3_INV_SQRT128 > 0.0f);
}

static inline HVX_Vector htp_fwht_stage(HVX_Vector v, HVX_Vector ctrl, HVX_Vector sgn) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(HTP_EXL3_INV_SQRT128 > 0.0f);
    return htp_sf_add(Q6_V_vdelta_VV(v, ctrl), Q6_V_vxor_VV(v, sgn));
}

__attribute__((noinline))
void htp_fwht128_hvx(float *vec) {
    HTP_ASSERT(vec != NULL && (((uintptr_t) vec) & 127u) == 0u);
    HTP_ASSERT((((uintptr_t) g_fwht_sign) & 127u) == 0u);
    HVX_Vector *vv = (HVX_Vector *) vec;
    HVX_Vector v0 = vv[0], v1 = vv[1], v2 = vv[2], v3 = vv[3];
    const HVX_Vector a0 = htp_sf_add(v0, v2);
    const HVX_Vector a2 = htp_sf_sub(v0, v2);
    const HVX_Vector a1 = htp_sf_add(v1, v3);
    const HVX_Vector a3 = htp_sf_sub(v1, v3);
    v0 = htp_sf_add(a0, a1);
    v1 = htp_sf_sub(a0, a1);
    v2 = htp_sf_add(a2, a3);
    v3 = htp_sf_sub(a2, a3);
    for (uint32_t s = 0u; s < 5u; ++s) {
        const HVX_Vector ctrl = Q6_V_vsplat_R((int32_t) (0x04040404u << s));
        const HVX_Vector sgn = g_fwht_sign[s].v;
        v0 = htp_fwht_stage(v0, ctrl, sgn);
        v1 = htp_fwht_stage(v1, ctrl, sgn);
        v2 = htp_fwht_stage(v2, ctrl, sgn);
        v3 = htp_fwht_stage(v3, ctrl, sgn);
    }
    const HVX_Vector inv = htp_splat_f32(HTP_EXL3_INV_SQRT128);
    vv[0] = htp_sf_mpy(v0, inv);
    vv[1] = htp_sf_mpy(v1, inv);
    vv[2] = htp_sf_mpy(v2, inv);
    vv[3] = htp_sf_mpy(v3, inv);
}

void htp_prepare_x_rot_scales(
    htp_vtcm_workspace_t *ws,
    uint32_t cols_k,
    uint32_t scale_dtype,
    const float *x_in,
    const uint8_t *suh_raw
) {
    HTP_ASSERT(ws != NULL && x_in != NULL && suh_raw != NULL);
    HTP_ASSERT(cols_k > 0u && cols_k <= HTP_MAX_K && (cols_k % 128u) == 0u);
    for (uint32_t base = 0u; base < cols_k; base += 128u) {
        for (uint32_t k = 0u; k < 128u; ++k) {
            ws->x_rot[base + k] =
                x_in[base + k] * htp_scale_elem(suh_raw, base + k, scale_dtype);
        }
        htp_fwht128_inplace(ws->x_rot + base);
    }
}

static inline HVX_VectorPair htp_k_f16_to_f32pair(HVX_Vector vh) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(sizeof(HVX_VectorPair) == 256u);
    uint32_t one_h = 0x3C003C00u;
    __asm__("" : "+r"(one_h));
    const HVX_VectorPair wp = Q6_Wqf32_vmpy_VhfVhf(vh, Q6_V_vsplat_R((int32_t) one_h));
    const HVX_Vector f0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(wp));
    const HVX_Vector f1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(wp));
    return Q6_W_vshuff_VVR(f1, f0, -4);
}

void htp_prepare_x_rot_scales_hvx_range(
    float *x_rot,
    uint32_t sk_begin,
    uint32_t sk_end,
    uint32_t scale_dtype,
    const float *x_in,
    const uint8_t *suh_raw
) {
    HTP_ASSERT(x_rot != NULL && x_in != NULL && suh_raw != NULL);
    HTP_ASSERT((((uintptr_t) x_rot) & 127u) == 0u);
    const uint32_t fast_f32 = (scale_dtype == HTP_SCALE_F32 || scale_dtype == 12u) &&
        ((((uintptr_t) x_in) & 127u) == 0u) && ((((uintptr_t) suh_raw) & 127u) == 0u);
    for (uint32_t sk = sk_begin; sk < sk_end; ++sk) {
        const uint32_t base = sk * 128u;
        if (fast_f32 != 0u) {
            const HVX_Vector *xv = (const HVX_Vector *) (x_in + base);
            const HVX_Vector *sv = (const HVX_Vector *) (suh_raw + (uint64_t) base * 4u);
            HVX_Vector *ov = (HVX_Vector *) (x_rot + base);
            for (uint32_t i = 0u; i < 4u; ++i) {
                ov[i] = htp_sf_mpy(xv[i], sv[i]);
            }
        } else if (scale_dtype == HTP_SCALE_F16) {
            const HVX_UVector *xu = (const HVX_UVector *) (x_in + base);
            const HVX_UVector *su = (const HVX_UVector *) (suh_raw + (uint64_t) base * 2u);
            HVX_Vector *ov = (HVX_Vector *) (x_rot + base);
            const HVX_VectorPair p0 = htp_k_f16_to_f32pair(su[0]);
            const HVX_VectorPair p1 = htp_k_f16_to_f32pair(su[1]);
            ov[0] = htp_sf_mpy(xu[0], Q6_V_lo_W(p0));
            ov[1] = htp_sf_mpy(xu[1], Q6_V_hi_W(p0));
            ov[2] = htp_sf_mpy(xu[2], Q6_V_lo_W(p1));
            ov[3] = htp_sf_mpy(xu[3], Q6_V_hi_W(p1));
        } else {
            for (uint32_t k = 0u; k < 128u; ++k) {
                x_rot[base + k] =
                    x_in[base + k] * htp_scale_elem(suh_raw, base + k, scale_dtype);
            }
        }
        htp_fwht128_hvx(x_rot + base);
    }
}

void htp_prepare_prefill_x_f16(
    htp_vtcm_workspace_t *ws,
    uint32_t cols_k,
    uint32_t scale_dtype,
    const float *x_in_32,
    const uint8_t *suh_raw
) {
    HTP_ASSERT(ws != NULL && x_in_32 != NULL && suh_raw != NULL);
    HTP_ASSERT(cols_k > 0u && cols_k <= HTP_MAX_PREFILL_K && (cols_k % 128u) == 0u);
    for (uint32_t m = 0u; m < HTP_PREFILL_M; ++m) {
        const float *xm = x_in_32 + (uint64_t) m * cols_k;
        uint16_t *xf = ws->prefill_x_f16 + (uint64_t) m * cols_k;
        for (uint32_t base = 0u; base < cols_k; base += 128u) {
            float tmp[128];
            for (uint32_t k = 0u; k < 128u; ++k) {
                tmp[k] = xm[base + k] * htp_scale_elem(suh_raw, base + k, scale_dtype);
            }
            htp_fwht128_inplace(tmp);
            for (uint32_t k = 0u; k < 128u; ++k) {
                xf[base + k] = htp_f32_to_f16_rtne(tmp[k]);
            }
        }
    }
}

static const uint8_t g_k_i8_perm[16] = {
    0u, 1u, 8u, 9u, 2u, 3u, 10u, 11u,
    4u, 5u, 12u, 13u, 6u, 7u, 14u, 15u
};

static inline void htp_expand4_kv_hvx(HVX_Vector rv, htp_vec_u dst[4]) {
    HTP_ASSERT(dst != NULL && sizeof(HVX_Vector) == 128u);
    HTP_ASSERT((((uintptr_t) dst) & 127u) == 0u);
    const HVX_VectorPair d2 = Q6_W_vshuff_VVR(rv, rv, -4);
    const HVX_VectorPair d4a = Q6_W_vshuff_VVR(Q6_V_lo_W(d2), Q6_V_lo_W(d2), -8);
    const HVX_VectorPair d4b = Q6_W_vshuff_VVR(Q6_V_hi_W(d2), Q6_V_hi_W(d2), -8);
    dst[0].v = Q6_V_lo_W(d4a);
    dst[1].v = Q6_V_hi_W(d4a);
    dst[2].v = Q6_V_lo_W(d4b);
    dst[3].v = Q6_V_hi_W(d4b);
}

static inline HVX_Vector htp_rcp_pos_hvx(HVX_Vector y) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(HTP_EXL3_C_MUL1 > 0.0f);
    const HVX_Vector two = htp_splat_f32(2.0f);
    HVX_Vector r = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF00000), y);
    r = htp_sf_mpy(r, htp_sf_sub(two, htp_sf_mpy(y, r)));
    return htp_sf_mpy(r, htp_sf_sub(two, htp_sf_mpy(y, r)));
}

static inline HVX_Vector htp_prep_i16_blk(
    HVX_Vector u,
    htp_vec_u *s_out,
    htp_vec_u *a_out
) {
    HTP_ASSERT(s_out != NULL && a_out != NULL);
    HTP_ASSERT(HTP_EXL3_C_MUL1 > 0.0f);
    const HVX_Vector m_abs = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector m_sgn = Q6_V_vsplat_R((int32_t) 0x80000000u);
    HVX_Vector s = u, a = Q6_V_vand_VV(u, m_abs);
    for (uint32_t st = 0u; st < 4u; ++st) {
        const HVX_Vector ctrl = Q6_V_vsplat_R((int32_t) (0x04040404u << st));
        s = htp_sf_add(s, Q6_V_vdelta_VV(s, ctrl));
        a = Q6_Vsf_vmax_VsfVsf(a, Q6_V_vdelta_VV(a, ctrl));
    }
    a = Q6_Vsf_vmax_VsfVsf(a, htp_splat_f32(1e-12f));
    s_out->v = s;
    a_out->v = a;
    const HVX_Vector sc = htp_sf_mpy(htp_splat_f32(32766.0f), htp_rcp_pos_hvx(a));
    const HVX_Vector rnd = Q6_V_vor_VV(htp_splat_f32(0.5f), Q6_V_vand_VV(u, m_sgn));
    return Q6_Vw_equals_Vsf(htp_sf_add(htp_sf_mpy(u, sc), rnd));
}

__attribute__((noinline))
static void htp_prepare_x_kvecs_i16_sk(
    const float *xs,
    htp_vec_u tmp[8],
    htp_vec_u kv16[8],
    htp_vec_u *scale_out,
    htp_vec_u *bias_out
) {
    HTP_ASSERT(xs != NULL && tmp != NULL && kv16 != NULL);
    HTP_ASSERT(scale_out != NULL && bias_out != NULL);
    const HVX_UVector *xv = (const HVX_UVector *) xs;
    for (uint32_t i = 0u; i < 4u; ++i) {
        tmp[i].v = htp_prep_i16_blk(xv[i], &kv16[i], &tmp[4u + i]);
    }
    const HVX_Vector b_all = Q6_V_lo_W(Q6_W_vdeal_VVR(
        Q6_V_lo_W(Q6_W_vdeal_VVR(kv16[3].v, kv16[2].v, -16)),
        Q6_V_lo_W(Q6_W_vdeal_VVR(kv16[1].v, kv16[0].v, -16)), -16
    ));
    bias_out->v = htp_sf_mpy(b_all, htp_splat_f32(HTP_EXL3_B_MUL1));
    const HVX_Vector m_all = Q6_V_lo_W(Q6_W_vdeal_VVR(
        Q6_V_lo_W(Q6_W_vdeal_VVR(tmp[7].v, tmp[6].v, -16)),
        Q6_V_lo_W(Q6_W_vdeal_VVR(tmp[5].v, tmp[4].v, -16)), -16
    ));
    scale_out->v = htp_sf_mpy(m_all, htp_splat_f32(HTP_EXL3_C_MUL1 / 32766.0f));
    const HVX_Vector pk01 = Q6_Vh_vpacke_VwVw(tmp[1].v, tmp[0].v);
    const HVX_Vector pk23 = Q6_Vh_vpacke_VwVw(tmp[3].v, tmp[2].v);
    const HVX_VectorPair p = Q6_W_vshuff_VVR(pk23, pk01, -4);
    const HVX_VectorPair q = Q6_W_vshuff_VVR(Q6_V_hi_W(p), Q6_V_lo_W(p), -4);
    const HVX_VectorPair r = Q6_W_vshuff_VVR(Q6_V_hi_W(q), Q6_V_lo_W(q), -4);
    htp_expand4_kv_hvx(Q6_V_lo_W(r), &kv16[0]);
    htp_expand4_kv_hvx(Q6_V_hi_W(r), &kv16[4]);
}

void htp_prepare_x_kvecs_i16_sk_pub(
    const float *x_sk,
    htp_vec_u tmp[16],
    htp_vec_u x16[8],
    htp_vec_u *v_sc,
    htp_vec_u *v_bi
) {
    HTP_ASSERT(x_sk != NULL && tmp != NULL && x16 != NULL);
    HTP_ASSERT(v_sc != NULL && v_bi != NULL);
    htp_prepare_x_kvecs_i16_sk(x_sk, tmp, x16, v_sc, v_bi);
}

static inline HVX_Vector htp_prep_i8_blk(
    HVX_Vector u,
    htp_vec_u *s_out,
    htp_vec_u *a_out
) {
    HTP_ASSERT(s_out != NULL && a_out != NULL && HTP_EXL3_C_MUL1_4X > 0.0f);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    const HVX_Vector m_abs = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector m_sgn = Q6_V_vsplat_R((int32_t) 0x80000000u);
    HVX_Vector a = Q6_V_vand_VV(u, m_abs);
    for (uint32_t st = 0u; st < 4u; ++st) {
        const HVX_Vector ctrl = Q6_V_vsplat_R((int32_t) (0x04040404u << st));
        a = Q6_Vsf_vmax_VsfVsf(a, Q6_V_vdelta_VV(a, ctrl));
    }
    const HVX_Vector a_safe = Q6_Vsf_vmax_VsfVsf(a, htp_splat_f32(1e-12f));
    a_out->v = a;
    const HVX_Vector sc = htp_sf_mpy(htp_splat_f32(127.0f), htp_rcp_pos_hvx(a_safe));
    const HVX_Vector rnd = Q6_V_vor_VV(htp_splat_f32(0.5f), Q6_V_vand_VV(u, m_sgn));
    HVX_Vector q = Q6_Vw_equals_Vsf(htp_sf_add(htp_sf_mpy(u, sc), rnd));
    q = Q6_Vw_vmax_VwVw(q, Q6_V_vsplat_R(-127));
    q = Q6_Vw_vmin_VwVw(q, Q6_V_vsplat_R(127));
    HVX_Vector qs = q;
    for (uint32_t st = 0u; st < 4u; ++st) {
        const HVX_Vector ctrl = Q6_V_vsplat_R((int32_t) (0x04040404u << st));
        qs = Q6_Vw_vadd_VwVw(qs, Q6_V_vdelta_VV(qs, ctrl));
    }
    s_out->v = qs;
    return q;
}

__attribute__((noinline))
static void htp_prepare_x_kvecs_i8_sk(
    const float *xs,
    htp_vec_u tmp[8],
    htp_vec_u kv_i8[4],
    htp_vec_u *scale_out,
    htp_vec_u *bias_out
) {
    HTP_ASSERT(xs != NULL && tmp != NULL && kv_i8 != NULL);
    HTP_ASSERT(scale_out != NULL && bias_out != NULL && HTP_EXL3_C_MUL1_4X > 0.0f);
    const HVX_UVector *xv = (const HVX_UVector *) xs;
    for (uint32_t i = 0u; i < 4u; ++i) {
        tmp[i].v = htp_prep_i8_blk(xv[i], &kv_i8[i], &tmp[4u + i]);
    }
    const HVX_Vector m_all = Q6_V_lo_W(Q6_W_vdeal_VVR(
        Q6_V_lo_W(Q6_W_vdeal_VVR(tmp[7].v, tmp[6].v, -16)),
        Q6_V_lo_W(Q6_W_vdeal_VVR(tmp[5].v, tmp[4].v, -16)), -16
    ));
    const HVX_Vector sc_v = htp_sf_mpy(m_all, htp_splat_f32(HTP_EXL3_C_MUL1_4X / 127.0f));
    scale_out->v = sc_v;
    const HVX_Vector qs_all = Q6_V_lo_W(Q6_W_vdeal_VVR(
        Q6_V_lo_W(Q6_W_vdeal_VVR(kv_i8[3].v, kv_i8[2].v, -16)),
        Q6_V_lo_W(Q6_W_vdeal_VVR(kv_i8[1].v, kv_i8[0].v, -16)), -16
    ));
    bias_out->v = htp_sf_mpy(
        htp_sf_mpy(Q6_Vsf_equals_Vw(qs_all), sc_v),
        htp_splat_f32(HTP_EXL3_I8_BIAS_RATIO)
    );
    const HVX_Vector pk01 = Q6_Vh_vpacke_VwVw(tmp[1].v, tmp[0].v);
    const HVX_Vector pk23 = Q6_Vh_vpacke_VwVw(tmp[3].v, tmp[2].v);
    const HVX_Vector pk_b = Q6_Vb_vpacke_VhVh(pk23, pk01);
    const HVX_VectorPair d8 = Q6_W_vdeal_VVR(pk_b, pk_b, -8);
    const HVX_Vector s2 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(d8), Q6_V_lo_W(d8), -2));
    const HVX_VectorPair d4 = Q6_W_vdeal_VVR(s2, s2, -4);
    const HVX_VectorPair q4 = Q6_W_vdeal_VVR(Q6_V_hi_W(d4), Q6_V_lo_W(d4), -4);
    const HVX_Vector all_kg = Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_hi_W(q4), Q6_V_lo_W(q4), -32));
    htp_expand4_kv_hvx(all_kg, kv_i8);
}

void htp_prepare_x_kvecs_i8_sk_pub(
    const float *x_sk,
    htp_vec_u tmp[16],
    htp_vec_u xk_i8[4],
    htp_vec_u *v_scale,
    htp_vec_u *v_bias
) {
    HTP_ASSERT(x_sk != NULL && tmp != NULL && xk_i8 != NULL);
    HTP_ASSERT(v_scale != NULL && v_bias != NULL && (((uintptr_t) xk_i8) & 127u) == 0u);
    htp_prepare_x_kvecs_i8_sk(x_sk, tmp, xk_i8, v_scale, v_bias);
}

__attribute__((noinline))
void htp_prepare_x_q4lh_sk_hvx(
    const float *xs,
    htp_vec_u *x_i8_out,
    htp_vec_u *x_sc_out,
    htp_vec_u *x_bias8_out
) {
    HTP_ASSERT(xs != NULL && x_i8_out != NULL && x_sc_out != NULL && x_bias8_out != NULL);
    HTP_ASSERT((((uintptr_t) x_i8_out) & 127u) == 0u);
    HTP_ASSERT((((uintptr_t) x_sc_out) & 127u) == 0u);
    HTP_ASSERT((((uintptr_t) x_bias8_out) & 127u) == 0u);
    const HVX_UVector *xv = (const HVX_UVector *) xs;
    const HVX_Vector m_abs = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector m_sgn = Q6_V_vsplat_R((int32_t) 0x80000000u);
    HVX_Vector a = Q6_Vsf_vmax_VsfVsf(
        Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(xv[0], m_abs), Q6_V_vand_VV(xv[1], m_abs)),
        Q6_Vsf_vmax_VsfVsf(Q6_V_vand_VV(xv[2], m_abs), Q6_V_vand_VV(xv[3], m_abs))
    );
    for (uint32_t rot = 64u; rot >= 4u; rot >>= 1u) {
        a = Q6_Vsf_vmax_VsfVsf(a, Q6_V_vror_VR(a, (int32_t) rot));
    }
    const HVX_Vector a_safe = Q6_Vsf_vmax_VsfVsf(a, htp_splat_f32(1e-12f));
    x_sc_out->v = htp_sf_mpy(a_safe, htp_splat_f32(1.0f / 127.0f));
    const HVX_Vector inv = htp_sf_mpy(htp_splat_f32(127.0f), htp_rcp_pos_hvx(a_safe));
    const HVX_Vector half = htp_splat_f32(0.5f);
    const HVX_Vector lo = Q6_V_vsplat_R(-127), hi = Q6_V_vsplat_R(127);
    HVX_Vector qv[4];
    for (uint32_t i = 0u; i < 4u; ++i) {
        const HVX_Vector u = xv[i];
        const HVX_Vector rnd = Q6_V_vor_VV(half, Q6_V_vand_VV(u, m_sgn));
        const HVX_Vector q = Q6_Vw_equals_Vsf(htp_sf_add(htp_sf_mpy(u, inv), rnd));
        qv[i] = Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q, lo), hi);
    }
    const HVX_Vector pk01 = Q6_Vh_vpacke_VwVw(qv[1], qv[0]);
    const HVX_Vector pk23 = Q6_Vh_vpacke_VwVw(qv[3], qv[2]);
    const HVX_Vector xi8 = Q6_Vb_vpacke_VhVh(pk23, pk01);
    x_i8_out->v = xi8;
    HVX_Vector s = Q6_Vw_vrmpy_VbVb(xi8, Q6_V_vsplat_R(0x01010101));
    for (uint32_t rot = 64u; rot >= 4u; rot >>= 1u) {
        s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, (int32_t) rot));
    }
    x_bias8_out->v = Q6_Vw_vasl_VwR(s, 3);
}

__attribute__((noinline))
void htp_eval_supertile_q4lh_hvx(
    htp_worker_vtcm_t *w,
    const htp_vec_u *tv,
    const htp_vec_u *v_xi8,
    const htp_vec_u *v_xsc,
    const htp_vec_u *v_xbias8
) {
    HTP_ASSERT(w != NULL && tv != NULL && v_xi8 != NULL && v_xsc != NULL && v_xbias8 != NULL);
    HTP_ASSERT((((uintptr_t) tv) & 127u) == 0u && (((uintptr_t) v_xi8) & 127u) == 0u);
    HTP_ASSERT((((uintptr_t) v_xsc) & 127u) == 0u && (((uintptr_t) v_xbias8) & 127u) == 0u);
    const HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0F);
    const HVX_Vector xv_i8 = v_xi8->v;
    HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero();
    for (uint32_t kc = 0u; kc < 32u; ++kc) {
        const HVX_Vector p = tv[kc].v;
        const HVX_Vector lo = Q6_V_vand_VV(p, v_0f);
        const HVX_Vector hi = Q6_Vub_vlsr_VubR(p, 4);
        const int32_t xr = Q6_R_vextract_VR(xv_i8, (int32_t) (kc * 4u));
        acc0 = Q6_Vw_vrmpyacc_VwVubRb(acc0, lo, xr);
        acc1 = Q6_Vw_vrmpyacc_VwVubRb(acc1, hi, xr);
    }
    const HVX_Vector b8 = v_xbias8->v;
    acc0 = Q6_Vw_vsub_VwVw(acc0, b8);
    acc1 = Q6_Vw_vsub_VwVw(acc1, b8);
    const HVX_VectorPair sup = Q6_Wuw_vunpack_Vuh(tv[32].v);
    const HVX_Vector sc0 = Q6_Vw_vasl_VwR(Q6_V_lo_W(sup), 16);
    const HVX_Vector sc1 = Q6_Vw_vasl_VwR(Q6_V_hi_W(sup), 16);
    const HVX_Vector xv = v_xsc->v;
    const HVX_Vector m0 = htp_sf_mpy(Q6_Vsf_equals_Vw(acc0), htp_sf_mpy(sc0, xv));
    const HVX_Vector m1 = htp_sf_mpy(Q6_Vsf_equals_Vw(acc1), htp_sf_mpy(sc1, xv));
    w->acc_vecs[0].v = htp_sf_add(w->acc_vecs[0].v, m0);
    w->acc_vecs[1].v = htp_sf_add(w->acc_vecs[1].v, m1);
}

static inline void htp_copy_vecs_hvx(htp_vec_u *dst, const uint8_t *src, uint32_t nvecs) {
    HTP_ASSERT(dst != NULL && src != NULL);
    HTP_ASSERT((((uintptr_t) dst) & 127u) == 0u);
    const HVX_UVector *sv = (const HVX_UVector *) src;
    for (uint32_t i = 0u; i < nvecs; ++i) {
        dst[i].v = sv[i];
    }
}

static inline void htp_fetch_supertile_start(
    htp_worker_vtcm_t *w,
    uint32_t worker_id,
    uint32_t slot,
    const uint8_t *src,
    uint32_t bits2,
    uint32_t use_udma
) {
    HTP_ASSERT(w != NULL && worker_id < HTP_MAX_WORKERS && slot < 2u && src != NULL);
    HTP_ASSERT(htp_valid_bits2(bits2));
    if (use_udma != 0u) {
        union htp_hw_desc0_u *d = &g_udma_descs[worker_id].slot[slot];
        memset(d, 0, sizeof(*d));
        d->t0.next = NULL;
        d->t0.length = (uint32_t) htp_exl3_supertile_bytes(bits2);
        d->t0.srcbypass = (use_udma == 2u) ? 1u : 0u;
        d->t0.src = (void *) src;
        d->t0.dst = (void *) w->tile_buf[slot];
        Q6_dccleana_A(d);
        __asm__ volatile("syncht" ::: "memory");
        Q6_dmstart_A(d);
        return;
    }
    htp_copy_vecs_hvx(w->tile_buf[slot], src, htp_exl3_supertile_vecs(bits2));
}

static inline void htp_fetch_supertile_wait(uint32_t use_udma) {
    HTP_ASSERT(use_udma <= 1u);
    HTP_ASSERT(sizeof(struct htp_udma_desc0) == 32u);
    if (use_udma != 0u) {
        __asm__ volatile("" ::: "memory");
        (void) Q6_R_dmwait();
        __asm__ volatile("" ::: "memory");
    }
}

static inline HVX_Vector htp_decode_bsum_vec(
    const htp_vec_u *tv,
    htp_bit_window_t b,
    HVX_Vector v_mul1
) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(tv != NULL);
    const HVX_Vector lo = Q6_Vw_vasl_VwR(tv[b.w_lo].v, (int32_t) b.sh_l);
    const HVX_Vector hi = Q6_Vuw_vlsr_VuwR(tv[b.w_hi].v, (int32_t) b.sh_r);
    const HVX_Vector h = Q6_Vw_vmpyie_VwVuh(v_mul1, Q6_V_vor_VV(lo, hi));
    return Q6_Vuw_vrmpy_VubRub(h, 0x01010101);
}

static inline HVX_Vector htp_merge16(HVX_Vector wa, HVX_Vector wb) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(HTP_EXL3_MUL1_CONST != 0u);
    return Q6_Vh_vshuffe_VhVh(wa, Q6_Vuw_vlsr_VuwR(wb, 16));
}

static inline HVX_Vector htp_i16_pair(
    HVX_Vector iacc,
    HVX_Vector st0,
    HVX_Vector st1,
    HVX_Vector m,
    HVX_Vector vx16
) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(HTP_EXL3_MUL1_CONST != 0u);
    const HVX_Vector b0 = Q6_Vuw_vrmpy_VubRub(Q6_Vw_vmpyie_VwVuh(m, st0), 0x01010101);
    const HVX_Vector b1 = Q6_Vuw_vrmpy_VubRub(Q6_Vw_vmpyie_VwVuh(m, st1), 0x01010101);
    return Q6_Vw_vadd_VwVw(iacc, Q6_Vw_vdmpy_VhVh_sat(Q6_Vh_vshuffe_VhVh(b1, b0), vx16));
}

static inline void htp_i16_accum_pair(
    htp_worker_vtcm_t *w,
    uint32_t c0,
    HVX_Vector a,
    HVX_Vector b,
    const htp_vec_u *v_sc
) {
    HTP_ASSERT(w != NULL && c0 < 8u && v_sc != NULL);
    HTP_ASSERT((((uintptr_t) w->acc_vecs) & 127u) == 0u);
    __asm__ volatile("" ::: "memory");
    const HVX_Vector vs = v_sc->v;
    w->acc_vecs[c0].v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(a), vs), w->acc_vecs[c0].v
    ));
    w->acc_vecs[c0 + 8u].v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(b), vs), w->acc_vecs[c0 + 8u].v
    ));
}

__attribute__((noinline))
static void htp_eval_supertile_f32_b6_hvx(
    htp_worker_vtcm_t *w,
    const htp_vec_u *tv,
    const htp_vec_u x16[8],
    const htp_vec_u *v_sc
) {
    HTP_ASSERT(w != NULL && tv != NULL && x16 != NULL);
    HTP_ASSERT(v_sc != NULL && (((uintptr_t) tv) & 127u) == 0u);
    const HVX_Vector m = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    HVX_Vector w0 = tv[23].v;
    for (uint32_t c0 = 0u; c0 < 8u; ++c0) {
        const htp_vec_u *wp = tv + 3u * c0;
        const HVX_Vector w1 = wp[0].v;
        const HVX_Vector m01 = htp_merge16(w0, w1);
        HVX_Vector a = Q6_V_vzero(), b = Q6_V_vzero();
        a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(m01, 13), Q6_Vuw_vlsr_VuwR(m01, 10), m, x16[0].v);
        a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(m01, 7), Q6_Vuw_vlsr_VuwR(m01, 4), m, x16[4].v);
        b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(m01, 1), Q6_Vuw_vlsr_VuwR(w1, 14), m, x16[0].v);
        b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(w1, 11), Q6_Vuw_vlsr_VuwR(w1, 8), m, x16[4].v);
        a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(w1, 5), Q6_Vuw_vlsr_VuwR(w1, 2), m, x16[1].v);
        const HVX_Vector w2 = wp[1].v;
        const HVX_Vector m12 = htp_merge16(w1, w2);
        a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(m12, 15), Q6_Vuw_vlsr_VuwR(m12, 12), m, x16[5].v);
        b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(m12, 9), Q6_Vuw_vlsr_VuwR(m12, 6), m, x16[1].v);
        b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(m12, 3), Q6_Vuw_vlsr_VuwR(w2, 16), m, x16[5].v);
        a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(w2, 13), Q6_Vuw_vlsr_VuwR(w2, 10), m, x16[2].v);
        a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(w2, 7), Q6_Vuw_vlsr_VuwR(w2, 4), m, x16[6].v);
        const HVX_Vector w3 = wp[2].v;
        const HVX_Vector m23 = htp_merge16(w2, w3);
        b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(w2, 1), Q6_Vuw_vlsr_VuwR(m23, 14), m, x16[2].v);
        b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(m23, 11), Q6_Vuw_vlsr_VuwR(m23, 8), m, x16[6].v);
        a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(m23, 5), Q6_Vuw_vlsr_VuwR(m23, 2), m, x16[3].v);
        a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(w3, 15), Q6_Vuw_vlsr_VuwR(w3, 12), m, x16[7].v);
        b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(w3, 9), Q6_Vuw_vlsr_VuwR(w3, 6), m, x16[3].v);
        b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(w3, 3), w3, m, x16[7].v);
        w0 = w3;
        htp_i16_accum_pair(w, c0, a, b, v_sc);
    }
}

__attribute__((noinline))
static void htp_eval_supertile_f32_b8_hvx(
    htp_worker_vtcm_t *w,
    const htp_vec_u *tv,
    const htp_vec_u x16[8],
    const htp_vec_u *v_sc
) {
    HTP_ASSERT(w != NULL && tv != NULL && x16 != NULL);
    HTP_ASSERT(v_sc != NULL && (((uintptr_t) tv) & 127u) == 0u);
    const HVX_Vector m = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    HVX_Vector w0 = tv[31].v;
    for (uint32_t c0 = 0u; c0 < 8u; ++c0) {
        const htp_vec_u *wp = tv + 4u * c0;
        HVX_Vector a = Q6_V_vzero(), b = Q6_V_vzero();
        for (uint32_t q = 0u; q < 4u; ++q) {
            const HVX_Vector w1 = wp[q].v;
            const HVX_Vector m01 = htp_merge16(w0, w1);
            a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(m01, 12), Q6_Vuw_vlsr_VuwR(m01, 8), m, x16[q].v);
            a = htp_i16_pair(
                a, Q6_Vuw_vlsr_VuwR(m01, 4), Q6_Vuw_vlsr_VuwR(w1, 16), m, x16[q + 4u].v
            );
            b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(w1, 12), Q6_Vuw_vlsr_VuwR(w1, 8), m, x16[q].v);
            b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(w1, 4), w1, m, x16[q + 4u].v);
            w0 = w1;
        }
        htp_i16_accum_pair(w, c0, a, b, v_sc);
    }
}

__attribute__((noinline))
static void htp_eval_supertile_f32_b10_hvx(
    htp_worker_vtcm_t *w,
    const htp_vec_u *tv,
    const htp_vec_u x16[8],
    const htp_vec_u *v_sc
) {
    HTP_ASSERT(w != NULL && tv != NULL && x16 != NULL);
    HTP_ASSERT(v_sc != NULL && (((uintptr_t) tv) & 127u) == 0u);
    const HVX_Vector m = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    HVX_Vector w0 = tv[39].v;
    for (uint32_t c0 = 0u; c0 < 8u; ++c0) {
        const htp_vec_u *wp = tv + 5u * c0;
        const HVX_Vector w1 = wp[0].v;
        const HVX_Vector m01 = htp_merge16(w0, w1);
        HVX_Vector a = Q6_V_vzero(), b = Q6_V_vzero();
        a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(m01, 11), Q6_Vuw_vlsr_VuwR(m01, 6), m, x16[0].v);
        a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(m01, 1), Q6_Vuw_vlsr_VuwR(w1, 12), m, x16[4].v);
        const HVX_Vector w2 = wp[1].v;
        const HVX_Vector m12 = htp_merge16(w1, w2);
        b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(w1, 7), Q6_Vuw_vlsr_VuwR(w1, 2), m, x16[0].v);
        b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(m12, 13), Q6_Vuw_vlsr_VuwR(m12, 8), m, x16[4].v);
        a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(m12, 3), Q6_Vuw_vlsr_VuwR(w2, 14), m, x16[1].v);
        a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(w2, 9), Q6_Vuw_vlsr_VuwR(w2, 4), m, x16[5].v);
        const HVX_Vector w3 = wp[2].v;
        const HVX_Vector m23 = htp_merge16(w2, w3);
        b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(m23, 15), Q6_Vuw_vlsr_VuwR(m23, 10), m, x16[1].v);
        b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(m23, 5), Q6_Vuw_vlsr_VuwR(w3, 16), m, x16[5].v);
        const HVX_Vector w4 = wp[3].v;
        const HVX_Vector m34 = htp_merge16(w3, w4);
        a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(w3, 11), Q6_Vuw_vlsr_VuwR(w3, 6), m, x16[2].v);
        a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(w3, 1), Q6_Vuw_vlsr_VuwR(m34, 12), m, x16[6].v);
        b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(m34, 7), Q6_Vuw_vlsr_VuwR(m34, 2), m, x16[2].v);
        b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(w4, 13), Q6_Vuw_vlsr_VuwR(w4, 8), m, x16[6].v);
        const HVX_Vector w5 = wp[4].v;
        const HVX_Vector m45 = htp_merge16(w4, w5);
        a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(w4, 3), Q6_Vuw_vlsr_VuwR(m45, 14), m, x16[3].v);
        a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(m45, 9), Q6_Vuw_vlsr_VuwR(m45, 4), m, x16[7].v);
        b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(w5, 15), Q6_Vuw_vlsr_VuwR(w5, 10), m, x16[3].v);
        b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(w5, 5), w5, m, x16[7].v);
        w0 = w5;
        htp_i16_accum_pair(w, c0, a, b, v_sc);
    }
}

__attribute__((noinline))
static void htp_eval_supertile_f32_b12_hvx(
    htp_worker_vtcm_t *w,
    const htp_vec_u *tv,
    const htp_vec_u x16[8],
    const htp_vec_u *v_sc
) {
    HTP_ASSERT(w != NULL && tv != NULL && x16 != NULL);
    HTP_ASSERT(v_sc != NULL && (((uintptr_t) tv) & 127u) == 0u);
    const HVX_Vector m = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    HVX_Vector w0 = tv[47].v;
    for (uint32_t c0 = 0u; c0 < 8u; ++c0) {
        const htp_vec_u *wp = tv + 6u * c0;
        HVX_Vector a = Q6_V_vzero(), b = Q6_V_vzero();
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t q = 2u * h;
            const HVX_Vector w1 = wp[3u * h + 0u].v;
            const HVX_Vector m01 = htp_merge16(w0, w1);
            a = htp_i16_pair(
                a, Q6_Vuw_vlsr_VuwR(m01, 10), Q6_Vuw_vlsr_VuwR(m01, 4), m, x16[q].v
            );
            a = htp_i16_pair(
                a, Q6_Vuw_vlsr_VuwR(w1, 14), Q6_Vuw_vlsr_VuwR(w1, 8), m, x16[q + 4u].v
            );
            const HVX_Vector w2 = wp[3u * h + 1u].v;
            const HVX_Vector m12 = htp_merge16(w1, w2);
            b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(w1, 2), Q6_Vuw_vlsr_VuwR(m12, 12), m, x16[q].v);
            b = htp_i16_pair(
                b, Q6_Vuw_vlsr_VuwR(m12, 6), Q6_Vuw_vlsr_VuwR(w2, 16), m, x16[q + 4u].v
            );
            const HVX_Vector w3 = wp[3u * h + 2u].v;
            const HVX_Vector m23 = htp_merge16(w2, w3);
            a = htp_i16_pair(
                a, Q6_Vuw_vlsr_VuwR(w2, 10), Q6_Vuw_vlsr_VuwR(w2, 4), m, x16[q + 1u].v
            );
            a = htp_i16_pair(
                a, Q6_Vuw_vlsr_VuwR(m23, 14), Q6_Vuw_vlsr_VuwR(m23, 8), m, x16[q + 5u].v
            );
            b = htp_i16_pair(
                b, Q6_Vuw_vlsr_VuwR(m23, 2), Q6_Vuw_vlsr_VuwR(w3, 12), m, x16[q + 1u].v
            );
            b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(w3, 6), w3, m, x16[q + 5u].v);
            w0 = w3;
        }
        htp_i16_accum_pair(w, c0, a, b, v_sc);
    }
}

static inline HVX_Vector htp_b5_i16_even(
    HVX_Vector wp0,
    const htp_vec_u *wp,
    HVX_Vector m,
    const htp_vec_u x16[8],
    HVX_Vector *a_out,
    HVX_Vector *b_out
) {
    HTP_ASSERT(wp != NULL && x16 != NULL && a_out != NULL && b_out != NULL);
    HTP_ASSERT(HTP_EXL3_MUL1_CONST != 0u);
    const HVX_Vector w0 = wp[0].v;
    const HVX_Vector mp0 = htp_merge16(wp0, w0);
    HVX_Vector a = Q6_V_vzero(), b = Q6_V_vzero();
    a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(mp0, 14), Q6_Vuw_vlsr_VuwR(mp0, 11), m, x16[0].v);
    a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(mp0, 9), Q6_Vuw_vlsr_VuwR(mp0, 6), m, x16[4].v);
    b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(mp0, 4), Q6_Vuw_vlsr_VuwR(mp0, 1), m, x16[0].v);
    b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(w0, 15), Q6_Vuw_vlsr_VuwR(w0, 12), m, x16[4].v);
    a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(w0, 10), Q6_Vuw_vlsr_VuwR(w0, 7), m, x16[1].v);
    a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(w0, 5), Q6_Vuw_vlsr_VuwR(w0, 2), m, x16[5].v);
    const HVX_Vector w1 = wp[1].v;
    const HVX_Vector m01 = htp_merge16(w0, w1);
    b = htp_i16_pair(b, w0, Q6_Vuw_vlsr_VuwR(m01, 13), m, x16[1].v);
    b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(m01, 11), Q6_Vuw_vlsr_VuwR(m01, 8), m, x16[5].v);
    a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(m01, 6), Q6_Vuw_vlsr_VuwR(m01, 3), m, x16[2].v);
    a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(m01, 1), Q6_Vuw_vlsr_VuwR(w1, 14), m, x16[6].v);
    b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(w1, 12), Q6_Vuw_vlsr_VuwR(w1, 9), m, x16[2].v);
    b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(w1, 7), Q6_Vuw_vlsr_VuwR(w1, 4), m, x16[6].v);
    const HVX_Vector w2 = wp[2].v;
    const HVX_Vector m12 = htp_merge16(w1, w2);
    a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(w1, 2), Q6_Vuw_vlsr_VuwR(m12, 15), m, x16[3].v);
    a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(m12, 13), Q6_Vuw_vlsr_VuwR(m12, 10), m, x16[7].v);
    b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(m12, 8), Q6_Vuw_vlsr_VuwR(m12, 5), m, x16[3].v);
    b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(m12, 3), Q6_Vuw_vlsr_VuwR(w2, 16), m, x16[7].v);
    *a_out = a;
    *b_out = b;
    return w2;
}

static inline HVX_Vector htp_b5_i16_odd(
    HVX_Vector w2,
    const htp_vec_u *wp,
    HVX_Vector m,
    const htp_vec_u x16[8],
    HVX_Vector *a_out,
    HVX_Vector *b_out
) {
    HTP_ASSERT(wp != NULL && x16 != NULL && a_out != NULL && b_out != NULL);
    HTP_ASSERT(HTP_EXL3_MUL1_CONST != 0u);
    HVX_Vector a = Q6_V_vzero(), b = Q6_V_vzero();
    a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(w2, 14), Q6_Vuw_vlsr_VuwR(w2, 11), m, x16[0].v);
    a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(w2, 9), Q6_Vuw_vlsr_VuwR(w2, 6), m, x16[4].v);
    b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(w2, 4), Q6_Vuw_vlsr_VuwR(w2, 1), m, x16[0].v);
    const HVX_Vector w3 = wp[3].v;
    const HVX_Vector m23 = htp_merge16(w2, w3);
    b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(m23, 15), Q6_Vuw_vlsr_VuwR(m23, 12), m, x16[4].v);
    a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(m23, 10), Q6_Vuw_vlsr_VuwR(m23, 7), m, x16[1].v);
    a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(m23, 5), Q6_Vuw_vlsr_VuwR(m23, 2), m, x16[5].v);
    b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(w3, 16), Q6_Vuw_vlsr_VuwR(w3, 13), m, x16[1].v);
    b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(w3, 11), Q6_Vuw_vlsr_VuwR(w3, 8), m, x16[5].v);
    a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(w3, 6), Q6_Vuw_vlsr_VuwR(w3, 3), m, x16[2].v);
    const HVX_Vector w4 = wp[4].v;
    const HVX_Vector m34 = htp_merge16(w3, w4);
    a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(w3, 1), Q6_Vuw_vlsr_VuwR(m34, 14), m, x16[6].v);
    b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(m34, 12), Q6_Vuw_vlsr_VuwR(m34, 9), m, x16[2].v);
    b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(m34, 7), Q6_Vuw_vlsr_VuwR(m34, 4), m, x16[6].v);
    a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(m34, 2), Q6_Vuw_vlsr_VuwR(w4, 15), m, x16[3].v);
    a = htp_i16_pair(a, Q6_Vuw_vlsr_VuwR(w4, 13), Q6_Vuw_vlsr_VuwR(w4, 10), m, x16[7].v);
    b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(w4, 8), Q6_Vuw_vlsr_VuwR(w4, 5), m, x16[3].v);
    b = htp_i16_pair(b, Q6_Vuw_vlsr_VuwR(w4, 3), w4, m, x16[7].v);
    *a_out = a;
    *b_out = b;
    return w4;
}

__attribute__((noinline))
static void htp_eval_supertile_f32_b5_hvx(
    htp_worker_vtcm_t *w,
    const htp_vec_u *tv,
    const htp_vec_u x16[8],
    const htp_vec_u *v_sc
) {
    HTP_ASSERT(w != NULL && tv != NULL && x16 != NULL);
    HTP_ASSERT(v_sc != NULL && (((uintptr_t) tv) & 127u) == 0u);
    const HVX_Vector m = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    HVX_Vector wp0 = tv[19].v;
    for (uint32_t g = 0u; g < 4u; ++g) {
        const htp_vec_u *wp = tv + 5u * g;
        HVX_Vector a = Q6_V_vzero(), b = Q6_V_vzero();
        const HVX_Vector w2 = htp_b5_i16_even(wp0, wp, m, x16, &a, &b);
        htp_i16_accum_pair(w, 2u * g, a, b, v_sc);
        wp0 = htp_b5_i16_odd(w2, wp, m, x16, &a, &b);
        htp_i16_accum_pair(w, 2u * g + 1u, a, b, v_sc);
    }
}

__attribute__((noinline))
static void htp_eval_supertile_f32_hvx(
    htp_worker_vtcm_t *w,
    const htp_bit_window_t win[256],
    const htp_vec_u *tv,
    const htp_vec_u x16[8],
    const htp_vec_u *v_sc
) {
    HTP_ASSERT(w != NULL && win != NULL && v_sc != NULL);
    HTP_ASSERT(tv != NULL && x16 != NULL);
    const HVX_Vector v_mul1 = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    for (uint32_t nn = 0u; nn < 16u; ++nn) {
        HVX_Vector iacc = Q6_V_vzero();
        for (uint32_t p = 0u; p < 8u; ++p) {
            const HVX_Vector b0 = htp_decode_bsum_vec(tv, win[nn * 16u + 2u * p + 0u], v_mul1);
            const HVX_Vector b1 = htp_decode_bsum_vec(tv, win[nn * 16u + 2u * p + 1u], v_mul1);
            iacc = Q6_Vw_vadd_VwVw(
                iacc, Q6_Vw_vdmpy_VhVh_sat(Q6_Vh_vshuffe_VhVh(b1, b0), x16[p].v)
            );
        }
        __asm__ volatile("" ::: "memory");
        const HVX_Vector sc = v_sc->v;
        w->acc_vecs[nn].v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(iacc), sc), w->acc_vecs[nn].v
        ));
    }
}

static inline HVX_Vector htp_i8_quad_u8(
    HVX_Vector iacc,
    HVX_Vector st0,
    HVX_Vector st1,
    HVX_Vector st2,
    HVX_Vector st3,
    HVX_Vector vx_i8,
    HVX_Vector v_mul1
) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HTP_ASSERT(HTP_EXL3_MUL1_CONST != 0u);
    const HVX_Vector b0 = Q6_Vuw_vrmpy_VubRub(Q6_Vw_vmpyie_VwVuh(v_mul1, st0), 0x01010101);
    const HVX_Vector b1 = Q6_Vuw_vrmpy_VubRub(Q6_Vw_vmpyie_VwVuh(v_mul1, st1), 0x01010101);
    const HVX_Vector b2 = Q6_Vuw_vrmpy_VubRub(Q6_Vw_vmpyie_VwVuh(v_mul1, st2), 0x01010101);
    const HVX_Vector b3 = Q6_Vuw_vrmpy_VubRub(Q6_Vw_vmpyie_VwVuh(v_mul1, st3), 0x01010101);
    const HVX_Vector p02 = Q6_Vh_vshuffe_VhVh(b2, b0);
    const HVX_Vector p13 = Q6_Vh_vshuffe_VhVh(b3, b1);
    const HVX_Vector wp = Q6_Vub_vasr_VuhVuhR_sat(p13, p02, 2);
    return Q6_Vw_vadd_VwVw(iacc, Q6_Vw_vrmpy_VubVb(wp, vx_i8));
}

__attribute__((noinline))
static void htp_eval_supertile_i8_b6_hvx(
    htp_worker_vtcm_t *w,
    const htp_vec_u *tv,
    const htp_vec_u x_i8[4],
    const htp_vec_u *v_xscale
) {
    HTP_ASSERT(w != NULL && tv != NULL && x_i8 != NULL && v_xscale != NULL);
    HTP_ASSERT((((uintptr_t) tv) & 127u) == 0u);
    const HVX_Vector m = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    HVX_Vector w0 = tv[23].v;
    for (uint32_t c0 = 0u; c0 < 8u; ++c0) {
        const htp_vec_u *wp = tv + 3u * c0;
        const HVX_Vector w1 = wp[0].v;
        const HVX_Vector m01 = htp_merge16(w0, w1);
        HVX_Vector a = Q6_V_vzero(), b = Q6_V_vzero();
        a = htp_i8_quad_u8(a, Q6_Vuw_vlsr_VuwR(m01, 13), Q6_Vuw_vlsr_VuwR(m01, 10),
            Q6_Vuw_vlsr_VuwR(m01, 7), Q6_Vuw_vlsr_VuwR(m01, 4), x_i8[0].v, m);
        b = htp_i8_quad_u8(b, Q6_Vuw_vlsr_VuwR(m01, 1), Q6_Vuw_vlsr_VuwR(w1, 14),
            Q6_Vuw_vlsr_VuwR(w1, 11), Q6_Vuw_vlsr_VuwR(w1, 8), x_i8[0].v, m);
        const HVX_Vector w2 = wp[1].v;
        const HVX_Vector m12 = htp_merge16(w1, w2);
        a = htp_i8_quad_u8(a, Q6_Vuw_vlsr_VuwR(w1, 5), Q6_Vuw_vlsr_VuwR(w1, 2),
            Q6_Vuw_vlsr_VuwR(m12, 15), Q6_Vuw_vlsr_VuwR(m12, 12), x_i8[1].v, m);
        b = htp_i8_quad_u8(b, Q6_Vuw_vlsr_VuwR(m12, 9), Q6_Vuw_vlsr_VuwR(m12, 6),
            Q6_Vuw_vlsr_VuwR(m12, 3), Q6_Vuw_vlsr_VuwR(w2, 16), x_i8[1].v, m);
        a = htp_i8_quad_u8(a, Q6_Vuw_vlsr_VuwR(w2, 13), Q6_Vuw_vlsr_VuwR(w2, 10),
            Q6_Vuw_vlsr_VuwR(w2, 7), Q6_Vuw_vlsr_VuwR(w2, 4), x_i8[2].v, m);
        const HVX_Vector w3 = wp[2].v;
        const HVX_Vector m23 = htp_merge16(w2, w3);
        b = htp_i8_quad_u8(b, Q6_Vuw_vlsr_VuwR(w2, 1), Q6_Vuw_vlsr_VuwR(m23, 14),
            Q6_Vuw_vlsr_VuwR(m23, 11), Q6_Vuw_vlsr_VuwR(m23, 8), x_i8[2].v, m);
        a = htp_i8_quad_u8(a, Q6_Vuw_vlsr_VuwR(m23, 5), Q6_Vuw_vlsr_VuwR(m23, 2),
            Q6_Vuw_vlsr_VuwR(w3, 15), Q6_Vuw_vlsr_VuwR(w3, 12), x_i8[3].v, m);
        b = htp_i8_quad_u8(b, Q6_Vuw_vlsr_VuwR(w3, 9), Q6_Vuw_vlsr_VuwR(w3, 6),
            Q6_Vuw_vlsr_VuwR(w3, 3), w3, x_i8[3].v, m);
        w0 = w3;
        htp_i16_accum_pair(w, c0, a, b, v_xscale);
    }
}

__attribute__((noinline))
static void htp_eval_supertile_i8_b8_hvx(
    htp_worker_vtcm_t *w,
    const htp_vec_u *tv,
    const htp_vec_u x_i8[4],
    const htp_vec_u *v_xscale
) {
    HTP_ASSERT(w != NULL && tv != NULL && x_i8 != NULL && v_xscale != NULL);
    HTP_ASSERT((((uintptr_t) tv) & 127u) == 0u);
    const HVX_Vector m = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    HVX_Vector w0 = tv[31].v;
    for (uint32_t c0 = 0u; c0 < 8u; ++c0) {
        const htp_vec_u *wp = tv + 4u * c0;
        HVX_Vector a = Q6_V_vzero(), b = Q6_V_vzero();
        for (uint32_t q = 0u; q < 4u; ++q) {
            const HVX_Vector w1 = wp[q].v;
            const HVX_Vector m01 = htp_merge16(w0, w1);
            a = htp_i8_quad_u8(a, Q6_Vuw_vlsr_VuwR(m01, 12), Q6_Vuw_vlsr_VuwR(m01, 8),
                Q6_Vuw_vlsr_VuwR(m01, 4), Q6_Vuw_vlsr_VuwR(w1, 16), x_i8[q].v, m);
            b = htp_i8_quad_u8(b, Q6_Vuw_vlsr_VuwR(w1, 12), Q6_Vuw_vlsr_VuwR(w1, 8),
                Q6_Vuw_vlsr_VuwR(w1, 4), w1, x_i8[q].v, m);
            w0 = w1;
        }
        htp_i16_accum_pair(w, c0, a, b, v_xscale);
    }
}

__attribute__((noinline))
static void htp_eval_supertile_i8_b10_hvx(
    htp_worker_vtcm_t *w,
    const htp_vec_u *tv,
    const htp_vec_u x_i8[4],
    const htp_vec_u *v_xscale
) {
    HTP_ASSERT(w != NULL && tv != NULL && x_i8 != NULL && v_xscale != NULL);
    HTP_ASSERT((((uintptr_t) tv) & 127u) == 0u);
    const HVX_Vector m = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    HVX_Vector w0 = tv[39].v;
    for (uint32_t c0 = 0u; c0 < 8u; ++c0) {
        const htp_vec_u *wp = tv + 5u * c0;
        const HVX_Vector w1 = wp[0].v;
        const HVX_Vector m01 = htp_merge16(w0, w1);
        HVX_Vector a = Q6_V_vzero(), b = Q6_V_vzero();
        a = htp_i8_quad_u8(a, Q6_Vuw_vlsr_VuwR(m01, 11), Q6_Vuw_vlsr_VuwR(m01, 6),
            Q6_Vuw_vlsr_VuwR(m01, 1), Q6_Vuw_vlsr_VuwR(w1, 12), x_i8[0].v, m);
        const HVX_Vector w2 = wp[1].v;
        const HVX_Vector m12 = htp_merge16(w1, w2);
        b = htp_i8_quad_u8(b, Q6_Vuw_vlsr_VuwR(w1, 7), Q6_Vuw_vlsr_VuwR(w1, 2),
            Q6_Vuw_vlsr_VuwR(m12, 13), Q6_Vuw_vlsr_VuwR(m12, 8), x_i8[0].v, m);
        a = htp_i8_quad_u8(a, Q6_Vuw_vlsr_VuwR(m12, 3), Q6_Vuw_vlsr_VuwR(w2, 14),
            Q6_Vuw_vlsr_VuwR(w2, 9), Q6_Vuw_vlsr_VuwR(w2, 4), x_i8[1].v, m);
        const HVX_Vector w3 = wp[2].v;
        const HVX_Vector m23 = htp_merge16(w2, w3);
        b = htp_i8_quad_u8(b, Q6_Vuw_vlsr_VuwR(m23, 15), Q6_Vuw_vlsr_VuwR(m23, 10),
            Q6_Vuw_vlsr_VuwR(m23, 5), Q6_Vuw_vlsr_VuwR(w3, 16), x_i8[1].v, m);
        const HVX_Vector w4 = wp[3].v;
        const HVX_Vector m34 = htp_merge16(w3, w4);
        a = htp_i8_quad_u8(a, Q6_Vuw_vlsr_VuwR(w3, 11), Q6_Vuw_vlsr_VuwR(w3, 6),
            Q6_Vuw_vlsr_VuwR(w3, 1), Q6_Vuw_vlsr_VuwR(m34, 12), x_i8[2].v, m);
        b = htp_i8_quad_u8(b, Q6_Vuw_vlsr_VuwR(m34, 7), Q6_Vuw_vlsr_VuwR(m34, 2),
            Q6_Vuw_vlsr_VuwR(w4, 13), Q6_Vuw_vlsr_VuwR(w4, 8), x_i8[2].v, m);
        const HVX_Vector w5 = wp[4].v;
        const HVX_Vector m45 = htp_merge16(w4, w5);
        a = htp_i8_quad_u8(a, Q6_Vuw_vlsr_VuwR(w4, 3), Q6_Vuw_vlsr_VuwR(m45, 14),
            Q6_Vuw_vlsr_VuwR(m45, 9), Q6_Vuw_vlsr_VuwR(m45, 4), x_i8[3].v, m);
        b = htp_i8_quad_u8(b, Q6_Vuw_vlsr_VuwR(w5, 15), Q6_Vuw_vlsr_VuwR(w5, 10),
            Q6_Vuw_vlsr_VuwR(w5, 5), w5, x_i8[3].v, m);
        w0 = w5;
        htp_i16_accum_pair(w, c0, a, b, v_xscale);
    }
}

__attribute__((noinline))
static void htp_eval_supertile_i8_b12_hvx(
    htp_worker_vtcm_t *w,
    const htp_vec_u *tv,
    const htp_vec_u x_i8[4],
    const htp_vec_u *v_xscale
) {
    HTP_ASSERT(w != NULL && tv != NULL && x_i8 != NULL && v_xscale != NULL);
    HTP_ASSERT((((uintptr_t) tv) & 127u) == 0u);
    const HVX_Vector m = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    HVX_Vector w0 = tv[47].v;
    for (uint32_t c0 = 0u; c0 < 8u; ++c0) {
        const htp_vec_u *wp = tv + 6u * c0;
        HVX_Vector a = Q6_V_vzero(), b = Q6_V_vzero();
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t q = 2u * h;
            const HVX_Vector w1 = wp[3u * h + 0u].v;
            const HVX_Vector m01 = htp_merge16(w0, w1);
            a = htp_i8_quad_u8(a, Q6_Vuw_vlsr_VuwR(m01, 10), Q6_Vuw_vlsr_VuwR(m01, 4),
                Q6_Vuw_vlsr_VuwR(w1, 14), Q6_Vuw_vlsr_VuwR(w1, 8), x_i8[q].v, m);
            const HVX_Vector w2 = wp[3u * h + 1u].v;
            const HVX_Vector m12 = htp_merge16(w1, w2);
            b = htp_i8_quad_u8(b, Q6_Vuw_vlsr_VuwR(w1, 2), Q6_Vuw_vlsr_VuwR(m12, 12),
                Q6_Vuw_vlsr_VuwR(m12, 6), Q6_Vuw_vlsr_VuwR(w2, 16), x_i8[q].v, m);
            const HVX_Vector w3 = wp[3u * h + 2u].v;
            const HVX_Vector m23 = htp_merge16(w2, w3);
            a = htp_i8_quad_u8(a, Q6_Vuw_vlsr_VuwR(w2, 10), Q6_Vuw_vlsr_VuwR(w2, 4),
                Q6_Vuw_vlsr_VuwR(m23, 14), Q6_Vuw_vlsr_VuwR(m23, 8), x_i8[q + 1u].v, m);
            b = htp_i8_quad_u8(b, Q6_Vuw_vlsr_VuwR(m23, 2), Q6_Vuw_vlsr_VuwR(w3, 12),
                Q6_Vuw_vlsr_VuwR(w3, 6), w3, x_i8[q + 1u].v, m);
            w0 = w3;
        }
        htp_i16_accum_pair(w, c0, a, b, v_xscale);
    }
}

static inline HVX_Vector htp_b5_i8_even(
    HVX_Vector wp0,
    const htp_vec_u *wp,
    HVX_Vector m,
    const htp_vec_u x_i8[4],
    HVX_Vector *a_out,
    HVX_Vector *b_out
) {
    HTP_ASSERT(wp != NULL && x_i8 != NULL && a_out != NULL && b_out != NULL);
    HTP_ASSERT(HTP_EXL3_MUL1_CONST != 0u);
    const HVX_Vector w0 = wp[0].v;
    const HVX_Vector mp0 = htp_merge16(wp0, w0);
    HVX_Vector a = Q6_V_vzero(), b = Q6_V_vzero();
    a = htp_i8_quad_u8(a, Q6_Vuw_vlsr_VuwR(mp0, 14), Q6_Vuw_vlsr_VuwR(mp0, 11),
        Q6_Vuw_vlsr_VuwR(mp0, 9), Q6_Vuw_vlsr_VuwR(mp0, 6), x_i8[0].v, m);
    b = htp_i8_quad_u8(b, Q6_Vuw_vlsr_VuwR(mp0, 4), Q6_Vuw_vlsr_VuwR(mp0, 1),
        Q6_Vuw_vlsr_VuwR(w0, 15), Q6_Vuw_vlsr_VuwR(w0, 12), x_i8[0].v, m);
    a = htp_i8_quad_u8(a, Q6_Vuw_vlsr_VuwR(w0, 10), Q6_Vuw_vlsr_VuwR(w0, 7),
        Q6_Vuw_vlsr_VuwR(w0, 5), Q6_Vuw_vlsr_VuwR(w0, 2), x_i8[1].v, m);
    const HVX_Vector w1 = wp[1].v;
    const HVX_Vector m01 = htp_merge16(w0, w1);
    b = htp_i8_quad_u8(b, w0, Q6_Vuw_vlsr_VuwR(m01, 13),
        Q6_Vuw_vlsr_VuwR(m01, 11), Q6_Vuw_vlsr_VuwR(m01, 8), x_i8[1].v, m);
    a = htp_i8_quad_u8(a, Q6_Vuw_vlsr_VuwR(m01, 6), Q6_Vuw_vlsr_VuwR(m01, 3),
        Q6_Vuw_vlsr_VuwR(m01, 1), Q6_Vuw_vlsr_VuwR(w1, 14), x_i8[2].v, m);
    b = htp_i8_quad_u8(b, Q6_Vuw_vlsr_VuwR(w1, 12), Q6_Vuw_vlsr_VuwR(w1, 9),
        Q6_Vuw_vlsr_VuwR(w1, 7), Q6_Vuw_vlsr_VuwR(w1, 4), x_i8[2].v, m);
    const HVX_Vector w2 = wp[2].v;
    const HVX_Vector m12 = htp_merge16(w1, w2);
    a = htp_i8_quad_u8(a, Q6_Vuw_vlsr_VuwR(w1, 2), Q6_Vuw_vlsr_VuwR(m12, 15),
        Q6_Vuw_vlsr_VuwR(m12, 13), Q6_Vuw_vlsr_VuwR(m12, 10), x_i8[3].v, m);
    b = htp_i8_quad_u8(b, Q6_Vuw_vlsr_VuwR(m12, 8), Q6_Vuw_vlsr_VuwR(m12, 5),
        Q6_Vuw_vlsr_VuwR(m12, 3), Q6_Vuw_vlsr_VuwR(w2, 16), x_i8[3].v, m);
    *a_out = a;
    *b_out = b;
    return w2;
}

static inline HVX_Vector htp_b5_i8_odd(
    HVX_Vector w2,
    const htp_vec_u *wp,
    HVX_Vector m,
    const htp_vec_u x_i8[4],
    HVX_Vector *a_out,
    HVX_Vector *b_out
) {
    HTP_ASSERT(wp != NULL && x_i8 != NULL && a_out != NULL && b_out != NULL);
    HTP_ASSERT(HTP_EXL3_MUL1_CONST != 0u);
    HVX_Vector a = Q6_V_vzero(), b = Q6_V_vzero();
    a = htp_i8_quad_u8(a, Q6_Vuw_vlsr_VuwR(w2, 14), Q6_Vuw_vlsr_VuwR(w2, 11),
        Q6_Vuw_vlsr_VuwR(w2, 9), Q6_Vuw_vlsr_VuwR(w2, 6), x_i8[0].v, m);
    const HVX_Vector w3 = wp[3].v;
    const HVX_Vector m23 = htp_merge16(w2, w3);
    b = htp_i8_quad_u8(b, Q6_Vuw_vlsr_VuwR(w2, 4), Q6_Vuw_vlsr_VuwR(w2, 1),
        Q6_Vuw_vlsr_VuwR(m23, 15), Q6_Vuw_vlsr_VuwR(m23, 12), x_i8[0].v, m);
    a = htp_i8_quad_u8(a, Q6_Vuw_vlsr_VuwR(m23, 10), Q6_Vuw_vlsr_VuwR(m23, 7),
        Q6_Vuw_vlsr_VuwR(m23, 5), Q6_Vuw_vlsr_VuwR(m23, 2), x_i8[1].v, m);
    b = htp_i8_quad_u8(b, Q6_Vuw_vlsr_VuwR(w3, 16), Q6_Vuw_vlsr_VuwR(w3, 13),
        Q6_Vuw_vlsr_VuwR(w3, 11), Q6_Vuw_vlsr_VuwR(w3, 8), x_i8[1].v, m);
    const HVX_Vector w4 = wp[4].v;
    const HVX_Vector m34 = htp_merge16(w3, w4);
    a = htp_i8_quad_u8(a, Q6_Vuw_vlsr_VuwR(w3, 6), Q6_Vuw_vlsr_VuwR(w3, 3),
        Q6_Vuw_vlsr_VuwR(w3, 1), Q6_Vuw_vlsr_VuwR(m34, 14), x_i8[2].v, m);
    b = htp_i8_quad_u8(b, Q6_Vuw_vlsr_VuwR(m34, 12), Q6_Vuw_vlsr_VuwR(m34, 9),
        Q6_Vuw_vlsr_VuwR(m34, 7), Q6_Vuw_vlsr_VuwR(m34, 4), x_i8[2].v, m);
    a = htp_i8_quad_u8(a, Q6_Vuw_vlsr_VuwR(m34, 2), Q6_Vuw_vlsr_VuwR(w4, 15),
        Q6_Vuw_vlsr_VuwR(w4, 13), Q6_Vuw_vlsr_VuwR(w4, 10), x_i8[3].v, m);
    b = htp_i8_quad_u8(b, Q6_Vuw_vlsr_VuwR(w4, 8), Q6_Vuw_vlsr_VuwR(w4, 5),
        Q6_Vuw_vlsr_VuwR(w4, 3), w4, x_i8[3].v, m);
    *a_out = a;
    *b_out = b;
    return w4;
}

__attribute__((noinline))
static void htp_eval_supertile_i8_b5_hvx(
    htp_worker_vtcm_t *w,
    const htp_vec_u *tv,
    const htp_vec_u x_i8[4],
    const htp_vec_u *v_xscale
) {
    HTP_ASSERT(w != NULL && tv != NULL && x_i8 != NULL && v_xscale != NULL);
    HTP_ASSERT((((uintptr_t) tv) & 127u) == 0u);
    const HVX_Vector m = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    HVX_Vector wp0 = tv[19].v;
    for (uint32_t g = 0u; g < 4u; ++g) {
        const htp_vec_u *wp = tv + 5u * g;
        HVX_Vector a = Q6_V_vzero(), b = Q6_V_vzero();
        const HVX_Vector w2 = htp_b5_i8_even(wp0, wp, m, x_i8, &a, &b);
        htp_i16_accum_pair(w, 2u * g, a, b, v_xscale);
        wp0 = htp_b5_i8_odd(w2, wp, m, x_i8, &a, &b);
        htp_i16_accum_pair(w, 2u * g + 1u, a, b, v_xscale);
    }
}

__attribute__((noinline))
static void htp_eval_supertile_i8_hvx(
    htp_worker_vtcm_t *w,
    const htp_bit_window_t win[256],
    const htp_vec_u *tv,
    const htp_vec_u x_i8[4],
    const htp_vec_u *v_xscale
) {
    HTP_ASSERT(w != NULL && win != NULL && v_xscale != NULL);
    HTP_ASSERT(tv != NULL && x_i8 != NULL);
    const HVX_Vector v_mul1 = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    for (uint32_t nn = 0u; nn < 16u; ++nn) {
        HVX_Vector v_iacc = Q6_V_vzero();
        for (uint32_t kg = 0u; kg < 4u; ++kg) {
            const uint32_t w0 = nn * 16u + g_k_i8_perm[kg * 4u + 0u];
            const uint32_t w1 = nn * 16u + g_k_i8_perm[kg * 4u + 1u];
            const uint32_t w2 = nn * 16u + g_k_i8_perm[kg * 4u + 2u];
            const uint32_t w3 = nn * 16u + g_k_i8_perm[kg * 4u + 3u];
            const HVX_Vector b0 = htp_decode_bsum_vec(tv, win[w0], v_mul1);
            const HVX_Vector b1 = htp_decode_bsum_vec(tv, win[w1], v_mul1);
            const HVX_Vector b2 = htp_decode_bsum_vec(tv, win[w2], v_mul1);
            const HVX_Vector b3 = htp_decode_bsum_vec(tv, win[w3], v_mul1);
            const HVX_Vector p02 = Q6_Vh_vshuffe_VhVh(b2, b0);
            const HVX_Vector p13 = Q6_Vh_vshuffe_VhVh(b3, b1);
            const HVX_Vector wp = Q6_Vub_vasr_VuhVuhR_sat(p13, p02, 2);
            v_iacc = Q6_Vw_vadd_VwVw(v_iacc, Q6_Vw_vrmpy_VubVb(wp, x_i8[kg].v));
        }
        __asm__ volatile("" ::: "memory");
        const HVX_Vector vs = v_xscale->v;
        w->acc_vecs[nn].v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(v_iacc), vs), w->acc_vecs[nn].v
        ));
    }
}

static inline void htp_transpose_16x32_to_hmx_row_hvx(
    htp_worker_vtcm_t *w,
    uint32_t kp
) {
    HTP_ASSERT(w != NULL && kp < 8u);
    for (uint32_t i = 0u; i < 8u; ++i) {
        const HVX_VectorPair p = Q6_W_vshuff_VVR(w->pair_buf[2u * i + 1u].v,
            w->pair_buf[2u * i].v, -4);
        w->tmp_buf[i].v = Q6_V_lo_W(p);
        w->tmp_buf[8u + i].v = Q6_V_hi_W(p);
    }
    for (uint32_t b = 0u; b < 16u; b += 8u) {
        for (uint32_t j = 0u; j < 4u; ++j) {
            const HVX_VectorPair p = Q6_W_vshuff_VVR(w->tmp_buf[b + 2u * j + 1u].v,
                w->tmp_buf[b + 2u * j].v, -8);
            w->pair_buf[b + j].v = Q6_V_lo_W(p);
            w->pair_buf[b + 4u + j].v = Q6_V_hi_W(p);
        }
    }
    for (uint32_t b = 0u; b < 16u; b += 4u) {
        for (uint32_t m = 0u; m < 2u; ++m) {
            const HVX_VectorPair p = Q6_W_vshuff_VVR(w->pair_buf[b + 2u * m + 1u].v,
                w->pair_buf[b + 2u * m].v, -16);
            w->tmp_buf[b + m].v = Q6_V_lo_W(p);
            w->tmp_buf[b + 2u + m].v = Q6_V_hi_W(p);
        }
    }
    for (uint32_t kt = 0u; kt < 8u; ++kt) {
        const HVX_VectorPair p = Q6_W_vshuff_VVR(w->tmp_buf[2u * kt + 1u].v,
            w->tmp_buf[2u * kt].v, -32);
        const uint32_t k_row = (kt & 1u) * 8u + kp;
        w->hmx_tiles[(kt >> 1u) * 2u + 0u][k_row].v = Q6_V_lo_W(p);
        w->hmx_tiles[(kt >> 1u) * 2u + 1u][k_row].v = Q6_V_hi_W(p);
    }
}

__attribute__((noinline))
static void htp_dequant_supertile_hmx_fp16_hvx(
    htp_worker_vtcm_t *w,
    const htp_bit_window_t win[256],
    uint32_t slot
) {
    HTP_ASSERT(w != NULL && win != NULL);
    HTP_ASSERT(slot < 2u);
    const htp_vec_u *tv = w->tile_buf[slot];
    const HVX_Vector v_mul1 = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    const HVX_Vector v_1024 = Q6_V_vsplat_R(1024);
    const HVX_Vector v_c = htp_splat_f32(HTP_EXL3_C_MUL1);
    const HVX_Vector v_d = htp_splat_f32(HTP_EXL3_D_MUL1);
    for (uint32_t kp = 0u; kp < 8u; ++kp) {
        for (uint32_t nn = 0u; nn < 16u; ++nn) {
            const uint32_t idx = nn * 16u + 2u * kp;
            const HVX_Vector bs_e = htp_decode_bsum_vec(tv, win[idx + 0u], v_mul1);
            const HVX_Vector bs_o = htp_decode_bsum_vec(tv, win[idx + 1u], v_mul1);
            const HVX_Vector se = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(bs_e, v_1024));
            const HVX_Vector so = Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(bs_o, v_1024));
            const HVX_Vector qf_e = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(se, v_c), v_d);
            const HVX_Vector qf_o = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(so, v_c), v_d);
            w->pair_buf[nn].v = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(qf_o, qf_e));
        }
        htp_transpose_16x32_to_hmx_row_hvx(w, kp);
    }
}

__attribute__((noinline))
static void htp_prefill_accum_hmx_tiles_hvx(
    htp_worker_vtcm_t *w,
    const uint16_t *prefill_x_f16,
    uint32_t cols_k,
    uint32_t sk
) {
    HTP_ASSERT(w != NULL && prefill_x_f16 != NULL);
    HTP_ASSERT((sk + 1u) * 128u <= cols_k);
    for (uint32_t tk32 = 0u; tk32 < 4u; ++tk32) {
        const uint32_t k_off = sk * 128u + tk32 * 32u;
        for (uint32_t tn32 = 0u; tn32 < 2u; ++tn32) {
            const htp_vec_u *wt = w->hmx_tiles[tk32 * 2u + tn32];
            const uint32_t n_off = tn32 * 32u;
            for (uint32_t m = 0u; m < HTP_PREFILL_M; ++m) {
                const uint16_t *xm = prefill_x_f16 + (uint64_t) m * cols_k + k_off;
                HVX_Vector acc_qf = Q6_V_vzero();
                for (uint32_t kp = 0u; kp < 16u; ++kp) {
                    uint32_t xpair = 0u;
                    memcpy(&xpair, xm + 2u * kp, sizeof(xpair));
                    const HVX_Vector x_splat = Q6_V_vsplat_R((int32_t) xpair);
                    acc_qf = Q6_Vqf16_vadd_Vqf16Vqf16(
                        acc_qf, Q6_Vqf16_vmpy_VhfVhf(wt[kp].v, x_splat)
                    );
                }
                w->pair_buf[0].v = Q6_Vhf_equals_Vqf16(acc_qf);
                for (uint32_t n = 0u; n < 32u; ++n) {
                    w->y_prefill_blk[m][n_off + n] +=
                        htp_f16_to_f32(w->pair_buf[0].h[2u * n]) +
                        htp_f16_to_f32(w->pair_buf[0].h[2u * n + 1u]);
                }
            }
        }
    }
}

__attribute__((noinline))
static void htp_reduce_vtcm_cols_hvx(
    htp_worker_vtcm_t *w,
    float *y_pre,
    uint32_t sn_out,
    uint32_t add_bias
) {
    HTP_ASSERT(w != NULL && y_pre != NULL);
    HTP_ASSERT((sn_out + 1u) * 64u <= HTP_MAX_N);
    HVX_Vector s1[8], s2[4], s3[2];
    for (uint32_t i = 0u; i < 8u; ++i) {
        const HVX_Vector v0 = w->acc_vecs[2u * i].v;
        const HVX_Vector v1 = w->acc_vecs[2u * i + 1u].v;
        const HVX_Vector a0 = htp_sf_add(v0, Q6_V_vror_VR(v0, 64));
        const HVX_Vector a1 = htp_sf_add(v1, Q6_V_vror_VR(v1, 64));
        s1[i] = Q6_V_lo_W(Q6_W_vshuff_VVR(a1, a0, -4));
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        const HVX_Vector a0 = htp_sf_add(s1[2u * i], Q6_V_vror_VR(s1[2u * i], 64));
        const HVX_Vector a1 = htp_sf_add(s1[2u * i + 1u], Q6_V_vror_VR(s1[2u * i + 1u], 64));
        s2[i] = Q6_V_lo_W(Q6_W_vshuff_VVR(a1, a0, -8));
    }
    for (uint32_t i = 0u; i < 2u; ++i) {
        const HVX_Vector a0 = htp_sf_add(s2[2u * i], Q6_V_vror_VR(s2[2u * i], 64));
        const HVX_Vector a1 = htp_sf_add(s2[2u * i + 1u], Q6_V_vror_VR(s2[2u * i + 1u], 64));
        s3[i] = Q6_V_lo_W(Q6_W_vshuff_VVR(a1, a0, -16));
    }
    const HVX_VectorPair yp = Q6_W_vshuff_VVR(s3[1], s3[0], -32);
    HVX_Vector y0 = Q6_V_lo_W(yp), y1 = Q6_V_hi_W(yp);
    if (add_bias != 0u) {
        HVX_Vector vr = w->tmp_buf[15].v;
        vr = htp_sf_add(vr, Q6_V_vror_VR(vr, 64));
        vr = htp_sf_add(vr, Q6_V_vror_VR(vr, 32));
        vr = htp_sf_add(vr, Q6_V_vror_VR(vr, 16));
        y0 = htp_sf_add(y0, vr);
        y1 = htp_sf_add(y1, vr);
    }
    HVX_UVector *yd = (HVX_UVector *) (y_pre + sn_out * 64u);
    yd[0] = y0;
    yd[1] = y1;
}

__attribute__((noinline))
static void htp_zero_acc_vecs(htp_worker_vtcm_t *w) {
    HTP_ASSERT(w != NULL);
    HTP_ASSERT((((uintptr_t) w->acc_vecs) & 127u) == 0u);
    const HVX_Vector z = Q6_V_vzero();
    for (uint32_t nn = 0u; nn < 16u; ++nn) {
        w->acc_vecs[nn].v = z;
    }
    w->tile_buf[0][64].v = z;
    w->tile_buf[1][64].v = z;
    w->tmp_buf[14].v = z;
}

__attribute__((noinline))
static void htp_zero_tile_guards(htp_worker_vtcm_t *w) {
    HTP_ASSERT(w != NULL);
    HTP_ASSERT((((uintptr_t) w->tile_buf) & 127u) == 0u);
    const HVX_Vector z = Q6_V_vzero();
    w->tile_buf[0][64].v = z;
    w->tile_buf[1][64].v = z;
    w->tmp_buf[14].v = z;
}

__attribute__((noinline))
static void htp_zero_chain_guards(htp_vec_u *chain_buf) {
    HTP_ASSERT(chain_buf != NULL);
    HTP_ASSERT((((uintptr_t) chain_buf) & 127u) == 0u);
    const HVX_Vector z = Q6_V_vzero();
    for (uint32_t slot = 0u; slot < 2u; ++slot) {
        for (uint32_t k = 0u; k < 8u; ++k) {
            chain_buf[slot * 8u * HTP_TILE_SLOT_VECS + k * HTP_TILE_SLOT_VECS + 64u].v = z;
        }
    }
}

static inline void htp_store_q4lh_y_pre(
    const htp_worker_vtcm_t *w,
    float *y_pre,
    uint32_t sn_out
) {
    HTP_ASSERT(w != NULL && y_pre != NULL);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HVX_UVector *yd = (HVX_UVector *) (y_pre + sn_out * 64u);
    yd[0] = w->acc_vecs[0].v;
    yd[1] = w->acc_vecs[1].v;
}

static void htp_eval_st_dispatch(
    htp_worker_vtcm_t *w,
    const htp_bit_window_t win[256],
    const htp_vec_u *tv,
    const htp_vec_u *x16,
    const htp_vec_u *v_sc16,
    const htp_vec_u *xk_i8,
    const htp_vec_u *v_xscale_i8,
    const htp_vec_u *v_xbias,
    uint32_t bits2,
    uint32_t is_int8
) {
    HTP_ASSERT(w != NULL && tv != NULL && htp_valid_bits2(bits2));
    HTP_ASSERT(is_int8 <= 1u);
    if (bits2 == HTP_BITS2_Q4LH) {
        htp_eval_supertile_q4lh_hvx(w, tv, &xk_i8[0], v_xscale_i8, v_xbias);
        return;
    }
    if (is_int8 != 0u) {
        if (bits2 == 6u) {
            htp_eval_supertile_i8_b6_hvx(w, tv, xk_i8, v_xscale_i8);
        } else if (bits2 == 8u) {
            htp_eval_supertile_i8_b8_hvx(w, tv, xk_i8, v_xscale_i8);
        } else if (bits2 == 10u) {
            htp_eval_supertile_i8_b10_hvx(w, tv, xk_i8, v_xscale_i8);
        } else if (bits2 == 12u) {
            htp_eval_supertile_i8_b12_hvx(w, tv, xk_i8, v_xscale_i8);
        } else if (bits2 == 5u) {
            htp_eval_supertile_i8_b5_hvx(w, tv, xk_i8, v_xscale_i8);
        } else {
            htp_eval_supertile_i8_hvx(w, win, tv, xk_i8, v_xscale_i8);
        }
        return;
    }
    if (bits2 == 6u) {
        htp_eval_supertile_f32_b6_hvx(w, tv, x16, v_sc16);
    } else if (bits2 == 8u) {
        htp_eval_supertile_f32_b8_hvx(w, tv, x16, v_sc16);
    } else if (bits2 == 10u) {
        htp_eval_supertile_f32_b10_hvx(w, tv, x16, v_sc16);
    } else if (bits2 == 12u) {
        htp_eval_supertile_f32_b12_hvx(w, tv, x16, v_sc16);
    } else if (bits2 == 5u) {
        htp_eval_supertile_f32_b5_hvx(w, tv, x16, v_sc16);
    } else {
        htp_eval_supertile_f32_hvx(w, win, tv, x16, v_sc16);
    }
}

static void htp_run_sn_range_gemv_mode(
    htp_vtcm_workspace_t *ws,
    uint32_t worker_id,
    const uint8_t *packed_tiles,
    uint32_t rows_n,
    uint32_t cols_k,
    uint32_t bits2,
    uint32_t spoil_mask,
    uint32_t use_udma,
    uint32_t is_int8,
    uint32_t sn_begin,
    uint32_t sn_end
) {
    const struct htp_gemv_ex_params p = {
        packed_tiles, rows_n, cols_k, bits2, spoil_mask, use_udma, 0u,
        is_int8, 0u, sn_begin, sn_end, 0u, rows_n / 64u, 0u, 0u
    };
    HTP_ASSERT(ws != NULL && worker_id < HTP_MAX_WORKERS);
    HTP_ASSERT(packed_tiles != NULL && (rows_n % 64u) == 0u);
    htp_run_sn_range_gemv_ex(ws, NULL, NULL, ws->x_rot, ws->y_pre, worker_id, &p);
}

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
) {
    HTP_ASSERT(ws != NULL && packed_tiles != NULL);
    HTP_ASSERT(worker_id < HTP_MAX_WORKERS);
    htp_run_sn_range_gemv_mode(
        ws, worker_id, packed_tiles, rows_n, cols_k, bits2,
        spoil_mask, use_udma, 0u, sn_begin, sn_end
    );
}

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
) {
    HTP_ASSERT(ws != NULL && packed_tiles != NULL);
    HTP_ASSERT(worker_id < HTP_MAX_WORKERS);
    htp_run_sn_range_gemv_mode(
        ws, worker_id, packed_tiles, rows_n, cols_k, bits2,
        spoil_mask, use_udma, 1u, sn_begin, sn_end
    );
}

static inline union htp_hw_desc0_u *htp_chain_desc_ptr(uint32_t wid, uint32_t slot) {
    HTP_ASSERT(wid < HTP_MAX_WORKERS && slot < 2u);
    HTP_ASSERT(sizeof(union htp_hw_desc0_u) == 32u);
    if (g_vtcm_chain_descs != NULL) {
        return g_vtcm_chain_descs + (wid * 2u + slot) * 8u;
    }
    return g_chain_descs[wid][slot];
}

void htp_set_vtcm_chain_descs(void *pool_8kib) {
    HTP_ASSERT(pool_8kib == NULL || (((uintptr_t) pool_8kib) & 63u) == 0u);
    HTP_ASSERT(sizeof(g_chain_descs) == 4096u);
    g_vtcm_chain_descs = (union htp_hw_desc0_u *) pool_8kib;
    memset(g_chain_cache, 0, sizeof(g_chain_cache));
}

static uint32_t htp_init_udma_chain_templates(
    uint32_t worker_id,
    htp_vec_u *chain_buf,
    uint32_t bits2,
    uint32_t use_bypass
) {
    HTP_ASSERT(worker_id < HTP_MAX_WORKERS && chain_buf != NULL);
    HTP_ASSERT(htp_valid_bits2(bits2) && use_bypass <= 1u);
    htp_udma_chain_cache_t *cc = &g_chain_cache[worker_id];
    const uint32_t is_vtcm = (g_vtcm_chain_descs != NULL) ? 1u : 0u;
    if (cc->chain_buf == chain_buf && cc->bits2 == bits2 &&
        cc->use_bypass == use_bypass && cc->is_vtcm == is_vtcm && cc->cfg_word != 0u) {
        return cc->cfg_word;
    }
    const uint32_t st_bytes = (uint32_t) htp_exl3_supertile_bytes(bits2);
    const uint32_t slot_vecs = 8u * HTP_TILE_SLOT_VECS;
    for (uint32_t slot = 0u; slot < 2u; ++slot) {
        union htp_hw_desc0_u *ds = htp_chain_desc_ptr(worker_id, slot);
        htp_vec_u *slot_buf = chain_buf + slot * slot_vecs;
        for (uint32_t k = 0u; k < 8u; ++k) {
            memset(&ds[k], 0, sizeof(ds[k]));
            ds[k].t0.next = (k + 1u < 8u) ? (void *) &ds[k + 1u] : NULL;
            ds[k].t0.length = st_bytes;
            ds[k].t0.srcbypass = use_bypass;
            ds[k].t0.dst = (void *) (slot_buf + k * HTP_TILE_SLOT_VECS);
        }
    }
    union htp_hw_desc0_u tmp1;
    memset(&tmp1, 0, sizeof(tmp1));
    tmp1.t1.desctype = 1u;
    tmp1.t1.srcbypass = use_bypass;
    cc->chain_buf = chain_buf;
    cc->bits2 = bits2;
    cc->use_bypass = use_bypass;
    cc->is_vtcm = is_vtcm;
    cc->cfg_word = htp_chain_desc_ptr(worker_id, 0u)[0].w[1];
    cc->cfg_t1 = tmp1.w[1];
    return cc->cfg_word;
}

static void htp_launch_udma_sk_batch(
    uint32_t worker_id,
    uint32_t slot,
    const uint8_t *packed_tiles,
    uint32_t sk_count,
    uint32_t sn,
    uint32_t sk_base,
    uint32_t batch_len,
    uint32_t bits2,
    uint32_t cfg_word
) {
    HTP_ASSERT(worker_id < HTP_MAX_WORKERS && slot < 2u && packed_tiles != NULL);
    HTP_ASSERT(batch_len >= 1u && batch_len <= 8u && g_vtcm_chain_descs == NULL);
    const uint32_t st_bytes = (uint32_t) htp_exl3_supertile_bytes(bits2);
    const uint8_t *src_p = packed_tiles + ((uint64_t) sn * sk_count + sk_base) * st_bytes;
    htp_udma_chain_cache_t *cc = &g_chain_cache[worker_id];
    union htp_hw_desc0_u *ds = &g_chain_descs[worker_id][slot][0];
    htp_vec_u *slot_buf = cc->chain_buf + slot * (8u * HTP_TILE_SLOT_VECS);
    if (htp_is_fast_bits2(bits2)) {
        ds->t0.next = NULL;
        ds->w[1] = cfg_word;
        ds->t0.length = batch_len * st_bytes;
        ds->t0.src = (void *) src_p;
        ds->t0.dst = (void *) slot_buf;
    } else {
        ds->t1.next = NULL;
        ds->w[1] = cc->cfg_t1;
        ds->t1.src = (void *) src_p;
        ds->t1.dst = (void *) slot_buf;
        ds->w[4] = 0u;
        ds->t1.roiwidth = st_bytes;
        ds->t1.roiheight = batch_len;
        ds->t1.srcstride = st_bytes;
        ds->t1.dststride = HTP_TILE_SLOT_VECS * 128u;
        ds->w[7] = 0u;
    }
    Q6_dccleana_A(ds);
    __asm__ volatile("syncht" ::: "memory");
    Q6_dmstart_A(ds);
}

static inline void htp_prelaunch_cold_impl(
    uint32_t worker_id,
    htp_vec_u *chain_buf,
    const uint8_t *packed_tiles,
    uint32_t full_sn_count,
    uint32_t sn,
    uint32_t cols_k,
    uint32_t bits2,
    uint32_t use_bypass,
    uint32_t pair_blk
) {
    HTP_ASSERT(worker_id < HTP_MAX_WORKERS && chain_buf != NULL && packed_tiles != NULL);
    HTP_ASSERT(htp_valid_bits2(bits2) && cols_k > 0u && (cols_k % 128u) == 0u);
    HTP_ASSERT(full_sn_count > 0u && sn < full_sn_count && pair_blk <= 1u);
    htp_prof_data_t *pf = (worker_id == 0u) ? g_htp_prof_w0 : NULL;
    const uint32_t is_moe = g_htp_prof_moe_ctx;
    const uint64_t tl0 = (pf != NULL && is_moe == 0u) ? HAP_perf_get_pcycles() : 0ULL;
    if (!htp_is_fast_bits2(bits2)) { htp_zero_chain_guards(chain_buf); }
    const uint32_t cfg_word =
        htp_init_udma_chain_templates(worker_id, chain_buf, bits2, use_bypass);
    const uint32_t sk_count = cols_k / 128u;
    const uint32_t b0 = (pair_blk != 0u && sk_count <= 4u && sn + 1u < full_sn_count)
        ? (2u * sk_count) : ((sk_count >= 8u) ? 8u : sk_count);
    htp_launch_udma_sk_batch(
        worker_id, 0u, packed_tiles, sk_count, sn, 0u, b0, bits2, cfg_word
    );
    if (pf != NULL && is_moe == 0u) {
        htp_prof_add(pf, HTP_PROF_GEMV_UDMA_LAUNCH, HAP_perf_get_pcycles() - tl0, 1u);
    }
}

void htp_prelaunch_gemv_cold_batch(
    uint32_t worker_id,
    htp_vec_u *chain_buf,
    const uint8_t *packed_tiles,
    uint32_t full_sn_count,
    uint32_t sn,
    uint32_t cols_k,
    uint32_t bits2,
    uint32_t use_bypass
) {
    HTP_ASSERT(worker_id < HTP_MAX_WORKERS && chain_buf != NULL && packed_tiles != NULL);
    HTP_ASSERT(cols_k > 0u && (cols_k % 128u) == 0u);
    htp_prelaunch_cold_impl(worker_id, chain_buf, packed_tiles, full_sn_count, sn,
        cols_k, bits2, use_bypass, 0u);
}

void htp_prelaunch_pf_blk_batch(
    uint32_t worker_id,
    htp_vec_u *chain_buf,
    const uint8_t *packed_tiles,
    uint32_t full_sn_count,
    uint32_t sn,
    uint32_t cols_k,
    uint32_t bits2,
    uint32_t use_bypass
) {
    HTP_ASSERT(worker_id < HTP_MAX_WORKERS && chain_buf != NULL && packed_tiles != NULL);
    HTP_ASSERT(cols_k > 0u && (cols_k % 128u) == 0u);
    htp_prelaunch_cold_impl(worker_id, chain_buf, packed_tiles, full_sn_count, sn,
        cols_k, bits2, use_bypass, 1u);
}

__attribute__((noinline))
static void htp_store_xc_bias_sum(
    htp_worker_vtcm_t *w,
    const htp_worker_xcache_t *xc,
    uint32_t sk_count
) {
    HTP_ASSERT(w != NULL && xc != NULL && sk_count > 0u);
    HTP_ASSERT(sk_count <= HTP_MAX_K / 128u);
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t sk = 0u; sk < sk_count; ++sk) {
        acc = htp_sf_add(acc, xc->x_bias[sk].v);
    }
    w->tmp_buf[15].v = acc;
}

static void htp_prepare_eval_sk(
    htp_worker_vtcm_t *w,
    htp_worker_xcache_t *xc,
    const float *x_rot,
    uint32_t sk,
    uint32_t use_xc,
    uint32_t xc_ready,
    uint32_t is_first_sn,
    uint32_t bits2,
    uint32_t is_int8,
    const htp_bit_window_t win[256],
    const htp_vec_u *tv,
    htp_prof_data_t *pf,
    uint32_t is_moe
) {
    HTP_ASSERT(w != NULL && x_rot != NULL && tv != NULL);
    HTP_ASSERT(sk * 128u < HTP_MAX_K);
    const htp_vec_u *kf = w->x_kvecs_f32, *ki = w->x_kvecs_i8;
    const htp_vec_u *sc_f = &w->x_scale_vec, *sc_i8 = &w->x_scale_vec, *bi_i8 = &w->x_bias_vec;
    const uint64_t tp0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    if (bits2 == HTP_BITS2_Q4LH) {
        if (use_xc != 0u) {
            if (xc_ready == 0u && is_first_sn != 0u) {
                htp_prepare_x_q4lh_sk_hvx(x_rot + sk * 128u, &xc->x_i8[sk][0],
                    &xc->x_scale[sk], &xc->x_bias[sk]);
                htp_prof_add(pf, HTP_PROF_GEMV_X_KVECS, HAP_perf_get_pcycles() - tp0, 1u);
            }
            ki = xc->x_i8[sk];
            sc_i8 = &xc->x_scale[sk];
            bi_i8 = &xc->x_bias[sk];
        } else {
            htp_prepare_x_q4lh_sk_hvx(x_rot + sk * 128u, &w->x_kvecs_i8[0],
                &w->x_scale_vec, &w->x_bias_vec);
            htp_prof_add(pf, HTP_PROF_GEMV_X_KVECS, HAP_perf_get_pcycles() - tp0, 1u);
        }
    } else if (use_xc != 0u) {
        if (xc_ready == 0u && is_first_sn != 0u) {
            if (is_int8 != 0u) {
                htp_prepare_x_kvecs_i8_sk(
                    x_rot + sk * 128u, w->tmp_buf, xc->x_i8[sk],
                    &xc->x_scale[sk], &xc->x_bias[sk]
                );
            } else {
                htp_prepare_x_kvecs_i16_sk(
                    x_rot + sk * 128u, w->tmp_buf, xc->x_f32[sk], &xc->x_scale[sk], &xc->x_bias[sk]
                );
            }
            htp_prof_add(pf, HTP_PROF_GEMV_X_KVECS, HAP_perf_get_pcycles() - tp0, 1u);
        }
        kf = xc->x_f32[sk];
        ki = xc->x_i8[sk];
        sc_f = &xc->x_scale[sk];
        sc_i8 = &xc->x_scale[sk];
    } else if (is_int8 != 0u) {
        htp_prepare_x_kvecs_i8_sk(
            x_rot + sk * 128u, w->tmp_buf, w->x_kvecs_i8, &w->x_scale_vec, &w->x_bias_vec
        );
        htp_prof_add(pf, HTP_PROF_GEMV_X_KVECS, HAP_perf_get_pcycles() - tp0, 1u);
    } else {
        htp_prepare_x_kvecs_i16_sk(
            x_rot + sk * 128u, w->tmp_buf, w->x_kvecs_f32, &w->x_scale_vec, &w->x_bias_vec
        );
        htp_prof_add(pf, HTP_PROF_GEMV_X_KVECS, HAP_perf_get_pcycles() - tp0, 1u);
    }
    const uint64_t te0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    htp_eval_st_dispatch(w, win, tv, kf, sc_f, ki, sc_i8, bi_i8, bits2, is_int8);
    if (pf != NULL) {
        htp_prof_add(pf, (is_moe != 0u) ? HTP_PROF_MOE_EVAL_ST : HTP_PROF_GEMV_EVAL_ST,
            HAP_perf_get_pcycles() - te0, 1u);
    }
}

static void htp_run_sn_range_gemv_unchained(
    htp_vtcm_workspace_t *ws,
    htp_worker_xcache_t *xc,
    const float *x_rot,
    float *y_pre,
    uint32_t worker_id,
    const htp_gemv_ex_params_t *p
) {
    HTP_ASSERT(ws != NULL && x_rot != NULL && y_pre != NULL && p != NULL);
    HTP_ASSERT(worker_id < HTP_MAX_WORKERS && p->packed_tiles != NULL);
    htp_worker_vtcm_t *w = &ws->workers[worker_id];
    const uint32_t sk_count = p->cols_k / 128u;
    const uint32_t st_bytes = (uint32_t) htp_exl3_supertile_bytes(p->bits2);
    const uint32_t um = (p->use_udma != 0u && p->use_bypass != 0u) ? 2u : p->use_udma;
    const uint32_t use_xc = (xc != NULL && sk_count <= HTP_XCACHE_MAX_SK) ? 1u : 0u;
    const uint32_t add_bias = 1u;
    if (um != 0u && p->skip_dmpause == 0u) { (void) Q6_R_dmpause(); }
    if (use_xc != 0u && p->xcache_ready != 0u && p->bits2 != HTP_BITS2_Q4LH) {
        htp_store_xc_bias_sum(w, xc, sk_count);
    }
    for (uint32_t sn = p->sn_begin; sn < p->sn_end; ++sn) {
        htp_zero_acc_vecs(w);
        uint32_t slot = 0u;
        htp_fetch_supertile_start(w, worker_id, slot,
            p->packed_tiles + ((uint64_t) sn * sk_count) * st_bytes, p->bits2, um);
        htp_fetch_supertile_wait(um != 0u ? 1u : 0u);
        for (uint32_t sk = 0u; sk < sk_count; ++sk) {
            if (sk + 1u < sk_count) {
                const uint64_t ni = (uint64_t) sn * sk_count + (sk + 1u);
                htp_fetch_supertile_start(w, worker_id, slot ^ 1u,
                    p->packed_tiles + ni * st_bytes, p->bits2, um);
            }
            if (p->spoil_mask != 0u && sk == 0u && sn == p->sn_base_offset) {
                w->tile_buf[slot][0].w[0] ^= p->spoil_mask;
            }
            htp_prepare_eval_sk(w, xc, x_rot, sk, use_xc, p->xcache_ready,
                sn == p->sn_begin ? 1u : 0u, p->bits2, p->is_int8,
                ws->windows_nk, w->tile_buf[slot], NULL, 0u);
            if (use_xc == 0u && sn == p->sn_begin && p->bits2 != HTP_BITS2_Q4LH) {
                w->tmp_buf[14].v = htp_sf_add(w->tmp_buf[14].v, w->x_bias_vec.v);
            }
            if (sk + 1u < sk_count) {
                htp_fetch_supertile_wait(um != 0u ? 1u : 0u);
                slot ^= 1u;
            }
        }
        if (sn == p->sn_begin && p->xcache_ready == 0u && p->bits2 != HTP_BITS2_Q4LH) {
            if (use_xc != 0u) { htp_store_xc_bias_sum(w, xc, sk_count); }
            else { w->tmp_buf[15].v = w->tmp_buf[14].v; }
        }
        if (p->bits2 == HTP_BITS2_Q4LH) {
            htp_store_q4lh_y_pre(w, y_pre, sn - p->sn_base_offset);
        } else {
            htp_reduce_vtcm_cols_hvx(w, y_pre, sn - p->sn_base_offset, add_bias);
        }
    }
}

__attribute__((noinline))
static void htp_q4lh_gemv_batch_hvx(
    htp_vec_u *acc2,
    const htp_vec_u *tv_base,
    const htp_worker_xcache_t *xc,
    uint32_t sk0,
    uint32_t cur_n,
    uint32_t *x_l1
) {
    HTP_ASSERT(acc2 != NULL && tv_base != NULL && xc != NULL && x_l1 != NULL);
    HTP_ASSERT(cur_n >= 1u && cur_n <= 8u && (((uintptr_t) tv_base) & 127u) == 0u);
    const HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0F);
    HVX_Vector f0 = acc2[0].v, f1 = acc2[1].v;
    for (uint32_t k = 0u; k < cur_n; ++k) {
        const uint32_t sk = sk0 + k;
        const htp_vec_u *tv = tv_base + (uint64_t) k * 33u;
        htp_q4lh_stage_x_l1(x_l1, xc->x_i8[sk][0].v);
        HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
        for (uint32_t kc = 0u; kc < 32u; ++kc) {
            const HVX_Vector p = tv[kc].v;
            const int32_t xr = (int32_t) x_l1[kc];
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, Q6_V_vand_VV(p, v_0f), xr);
            a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, Q6_Vub_vlsr_VubR(p, 4), xr);
        }
        const HVX_Vector b8 = xc->x_bias[sk].v, xv = xc->x_scale[sk].v;
        const HVX_VectorPair sup = Q6_Wuw_vunpack_Vuh(tv[32].v);
        const HVX_Vector sc0 = Q6_Vw_vasl_VwR(Q6_V_lo_W(sup), 16);
        const HVX_Vector sc1 = Q6_Vw_vasl_VwR(Q6_V_hi_W(sup), 16);
        const HVX_Vector m0 = htp_sf_mpy(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(a0, b8)),
            htp_sf_mpy(sc0, xv));
        const HVX_Vector m1 = htp_sf_mpy(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(a1, b8)),
            htp_sf_mpy(sc1, xv));
        f0 = htp_sf_add(f0, m0);
        f1 = htp_sf_add(f1, m1);
    }
    acc2[0].v = f0;
    acc2[1].v = f1;
}

static void htp_run_gemv_chain_sk_batch(
    htp_vtcm_workspace_t *ws,
    htp_vec_u *chain_buf,
    htp_worker_xcache_t *xc,
    const float *x_rot,
    uint32_t worker_id,
    const htp_gemv_ex_params_t *p,
    uint32_t sn,
    uint32_t *slot,
    uint32_t cfg_word,
    htp_prof_data_t *pf,
    uint32_t is_moe
) {
    HTP_ASSERT(ws != NULL && chain_buf != NULL && p != NULL && slot != NULL);
    HTP_ASSERT(worker_id < HTP_MAX_WORKERS && sn >= p->sn_begin && sn < p->sn_end);
    htp_worker_vtcm_t *w = &ws->workers[worker_id];
    const uint32_t sk_count = p->cols_k / 128u, slot_vecs = 8u * HTP_TILE_SLOT_VECS;
    const uint32_t tile_stride = htp_is_fast_bits2(p->bits2)
        ? htp_exl3_supertile_vecs(p->bits2) : HTP_TILE_SLOT_VECS;
    const uint32_t use_xc = (xc != NULL && sk_count <= HTP_XCACHE_MAX_SK) ? 1u : 0u;
    const uint32_t b0 = (sk_count >= 8u) ? 8u : sk_count;
    for (uint32_t sk = 0u; sk < sk_count; sk += 8u) {
        const uint32_t cur_n = (sk_count - sk >= 8u) ? 8u : (sk_count - sk);
        const uint64_t tl0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
        if (sk + 8u < sk_count) {
            const uint32_t nn = (sk_count - (sk + 8u) >= 8u) ? 8u : (sk_count - (sk + 8u));
            htp_launch_udma_sk_batch(worker_id, *slot ^ 1u, p->packed_tiles,
                sk_count, sn, sk + 8u, nn, p->bits2, cfg_word);
        } else if (sn + 1u < p->sn_end) {
            htp_launch_udma_sk_batch(worker_id, *slot ^ 1u, p->packed_tiles,
                sk_count, sn + 1u, 0u, b0, p->bits2, cfg_word);
        }
        if (pf != NULL && is_moe == 0u && (sk + 8u < sk_count || sn + 1u < p->sn_end)) {
            htp_prof_add(pf, HTP_PROF_GEMV_UDMA_LAUNCH, HAP_perf_get_pcycles() - tl0, 1u);
        }
        if (p->bits2 == HTP_BITS2_Q4LH && use_xc != 0u && p->spoil_mask == 0u) {
            if (p->xcache_ready == 0u && sn == p->sn_begin) {
                const uint64_t tp0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
                for (uint32_t k = 0u; k < cur_n; ++k) {
                    htp_prepare_x_q4lh_sk_hvx(x_rot + (sk + k) * 128u, &xc->x_i8[sk + k][0],
                        &xc->x_scale[sk + k], &xc->x_bias[sk + k]);
                }
                if (pf != NULL) {
                    htp_prof_add(pf, HTP_PROF_GEMV_X_KVECS, HAP_perf_get_pcycles() - tp0, cur_n);
                }
            }
            const uint64_t te0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
            htp_q4lh_gemv_batch_hvx(&w->acc_vecs[0], chain_buf + (*slot) * slot_vecs,
                xc, sk, cur_n, g_q4lh_x_l1[worker_id][0]);
            if (pf != NULL) {
                htp_prof_add(pf, (is_moe != 0u) ? HTP_PROF_MOE_EVAL_ST : HTP_PROF_GEMV_EVAL_ST,
                    HAP_perf_get_pcycles() - te0, cur_n);
            }
        } else {
            for (uint32_t k = 0u; k < cur_n; ++k) {
                htp_vec_u *tv = chain_buf + (*slot) * slot_vecs + k * tile_stride;
                if (p->spoil_mask != 0u && sk == 0u && k == 0u && sn == p->sn_base_offset) {
                    tv[0].w[0] ^= p->spoil_mask;
                }
                htp_prepare_eval_sk(w, xc, x_rot, sk + k, use_xc, p->xcache_ready,
                    sn == p->sn_begin ? 1u : 0u, p->bits2, p->is_int8,
                    ws->windows_nk, tv, pf, is_moe);
                if (use_xc == 0u && sn == p->sn_begin && p->bits2 != HTP_BITS2_Q4LH) {
                    w->tmp_buf[14].v = htp_sf_add(w->tmp_buf[14].v, w->x_bias_vec.v);
                }
            }
        }
        if (sk + 8u < sk_count) {
            const uint64_t tw0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
            htp_fetch_supertile_wait(1u);
            if (pf != NULL) {
                htp_prof_add(pf, (is_moe != 0u) ? HTP_PROF_MOE_UDMA_WAIT : HTP_PROF_GEMV_UDMA_WAIT,
                    HAP_perf_get_pcycles() - tw0, 1u);
            }
            *slot ^= 1u;
        }
    }
}

void htp_run_sn_range_gemv_ex(
    htp_vtcm_workspace_t *ws,
    htp_vec_u *chain_buf,
    htp_worker_xcache_t *xc,
    const float *x_rot,
    float *y_pre,
    uint32_t worker_id,
    const htp_gemv_ex_params_t *p
) {
    HTP_ASSERT(ws != NULL && x_rot != NULL && y_pre != NULL && p != NULL);
    HTP_ASSERT(htp_valid_bits2(p->bits2) && (p->cols_k % 128u) == 0u);
    if (p->sn_begin >= p->sn_end) { return; }
    if (chain_buf == NULL || p->use_udma == 0u || !htp_is_chained_bits2(p->bits2)) {
        htp_run_sn_range_gemv_unchained(ws, xc, x_rot, y_pre, worker_id, p);
        return;
    }
    htp_worker_vtcm_t *w = &ws->workers[worker_id];
    htp_prof_data_t *pf = (worker_id == 0u) ? g_htp_prof_w0 : NULL;
    const uint32_t is_moe = g_htp_prof_moe_ctx, sk_count = p->cols_k / 128u;
    const uint32_t use_xc = (xc != NULL && sk_count <= HTP_XCACHE_MAX_SK) ? 1u : 0u;
    if (p->skip_dmpause == 0u) { (void) Q6_R_dmpause(); }
    if (p->pre_launched == 0u && !htp_is_fast_bits2(p->bits2)) {
        htp_zero_chain_guards(chain_buf);
    }
    const uint32_t cfg_word =
        htp_init_udma_chain_templates(worker_id, chain_buf, p->bits2, p->use_bypass);
    if (use_xc != 0u && p->xcache_ready != 0u && p->bits2 != HTP_BITS2_Q4LH) {
        htp_store_xc_bias_sum(w, xc, sk_count);
    }
    const uint32_t b0 = (sk_count >= 8u) ? 8u : sk_count;
    uint32_t slot = 0u;
    const uint64_t tc0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    if (p->pre_launched == 0u) {
        htp_launch_udma_sk_batch(worker_id, slot, p->packed_tiles, sk_count,
            p->sn_begin, 0u, b0, p->bits2, cfg_word);
    }
    htp_fetch_supertile_wait(1u);
    if (pf != NULL) {
        htp_prof_add(pf, (is_moe != 0u) ? HTP_PROF_MOE_UDMA_WAIT : HTP_PROF_GEMV_UDMA_COLD,
            HAP_perf_get_pcycles() - tc0, b0);
    }
    for (uint32_t sn = p->sn_begin; sn < p->sn_end; ++sn) {
        htp_zero_acc_vecs(w);
        htp_run_gemv_chain_sk_batch(
            ws, chain_buf, xc, x_rot, worker_id, p, sn, &slot, cfg_word, pf, is_moe
        );
        if (sn == p->sn_begin && p->xcache_ready == 0u && p->bits2 != HTP_BITS2_Q4LH) {
            if (use_xc != 0u) { htp_store_xc_bias_sum(w, xc, sk_count); }
            else { w->tmp_buf[15].v = w->tmp_buf[14].v; }
        }
        const uint64_t tr0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
        if (p->bits2 == HTP_BITS2_Q4LH) {
            htp_store_q4lh_y_pre(w, y_pre, sn - p->sn_base_offset);
        } else {
            htp_reduce_vtcm_cols_hvx(w, y_pre, sn - p->sn_base_offset, 1u);
        }
        if (pf != NULL) {
            htp_prof_add(pf, (is_moe != 0u) ? HTP_PROF_MOE_REDUCE : HTP_PROF_GEMV_REDUCE,
                HAP_perf_get_pcycles() - tr0, 1u);
        }
        if (sn + 1u < p->sn_end) {
            const uint64_t tw0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
            htp_fetch_supertile_wait(1u);
            if (pf != NULL) {
                htp_prof_add(pf, (is_moe != 0u) ? HTP_PROF_MOE_UDMA_WAIT : HTP_PROF_GEMV_UDMA_WAIT,
                    HAP_perf_get_pcycles() - tw0, 1u);
            }
            slot ^= 1u;
        }
    }
}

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
) {
    const struct htp_gemv_ex_params p = {
        packed_tiles, rows_n, cols_k, bits2, spoil_mask, use_udma, use_bypass,
        is_int8, 0u, sn_begin, sn_end, sn_base_offset, full_sn_count, 0u, 0u
    };
    HTP_ASSERT(ws != NULL && worker_id < HTP_MAX_WORKERS);
    HTP_ASSERT(packed_tiles != NULL && (rows_n % 64u) == 0u);
    htp_run_sn_range_gemv_ex(ws, chain_buf, NULL, ws->x_rot, ws->y_pre, worker_id, &p);
}

static void htp_store_hmx_tiles_out(
    const htp_worker_vtcm_t *w,
    uint32_t sk,
    uint32_t sn,
    uint32_t tn32_count,
    uint16_t *hmx_tiles_out
) {
    HTP_ASSERT(w != NULL && hmx_tiles_out != NULL);
    HTP_ASSERT(tn32_count >= 2u);
    for (uint32_t tk32 = 0u; tk32 < 4u; ++tk32) {
        for (uint32_t tn32 = 0u; tn32 < 2u; ++tn32) {
            const uint64_t tidx = (uint64_t) (sk * 4u + tk32) * tn32_count +
                (sn * 2u + tn32);
            HVX_Vector *dst = (HVX_Vector *) (hmx_tiles_out + tidx * HTP_HMX_TILE_ELEMS);
            const htp_vec_u *src = w->hmx_tiles[tk32 * 2u + tn32];
            for (uint32_t v = 0u; v < 16u; ++v) {
                dst[v] = src[v].v;
            }
        }
    }
}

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
) {
    HTP_ASSERT(ws != NULL && packed_tiles != NULL && hmx_tiles_out != NULL);
    HTP_ASSERT(worker_id < HTP_MAX_WORKERS && htp_valid_bits2(bits2));
    htp_worker_vtcm_t *w = &ws->workers[worker_id];
    const uint32_t sk_count = cols_k / 128u;
    const uint32_t tn32_count = rows_n / HTP_HMX_TILE_DIM;
    const uint32_t st_bytes = (uint32_t) htp_exl3_supertile_bytes(bits2);
    if (use_udma != 0u) {
        (void) Q6_R_dmpause();
    }
    htp_zero_tile_guards(w);
    for (uint32_t sn = sn_begin; sn < sn_end; ++sn) {
        uint32_t slot = 0u;
        const uint8_t *st0 = packed_tiles + ((uint64_t) sn * sk_count) * st_bytes;
        htp_fetch_supertile_start(w, worker_id, slot, st0, bits2, use_udma);
        htp_fetch_supertile_wait(use_udma);
        for (uint32_t sk = 0u; sk < sk_count; ++sk) {
            if (sk + 1u < sk_count) {
                const uint64_t nidx = (uint64_t) sn * sk_count + (sk + 1u);
                htp_fetch_supertile_start(
                    w, worker_id, slot ^ 1u, packed_tiles + nidx * st_bytes, bits2, use_udma
                );
            }
            if (spoil_mask != 0u && sk == 0u && sn == 0u) {
                w->tile_buf[slot][0].w[0] ^= spoil_mask;
            }
            htp_dequant_supertile_hmx_fp16_hvx(w, ws->windows_nk, slot);
            htp_store_hmx_tiles_out(w, sk, sn, tn32_count, hmx_tiles_out);
            if (sk + 1u < sk_count) {
                htp_fetch_supertile_wait(use_udma);
                slot ^= 1u;
            }
        }
    }
}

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
) {
    HTP_ASSERT(ws != NULL && packed_tiles != NULL && y_pre_32_out != NULL);
    HTP_ASSERT(worker_id < HTP_MAX_WORKERS && htp_valid_bits2(bits2));
    htp_worker_vtcm_t *w = &ws->workers[worker_id];
    const uint32_t sk_count = cols_k / 128u;
    const uint32_t st_bytes = (uint32_t) htp_exl3_supertile_bytes(bits2);
    if (use_udma != 0u) {
        (void) Q6_R_dmpause();
    }
    htp_zero_tile_guards(w);
    for (uint32_t sn = sn_begin; sn < sn_end; ++sn) {
        memset(w->y_prefill_blk, 0, sizeof(w->y_prefill_blk));
        uint32_t slot = 0u;
        const uint8_t *st0 = packed_tiles + ((uint64_t) sn * sk_count) * st_bytes;
        htp_fetch_supertile_start(w, worker_id, slot, st0, bits2, use_udma);
        htp_fetch_supertile_wait(use_udma);
        for (uint32_t sk = 0u; sk < sk_count; ++sk) {
            if (sk + 1u < sk_count) {
                const uint64_t nidx = (uint64_t) sn * sk_count + (sk + 1u);
                htp_fetch_supertile_start(
                    w, worker_id, slot ^ 1u, packed_tiles + nidx * st_bytes, bits2, use_udma
                );
            }
            if (spoil_mask != 0u && sk == 0u && sn == 0u) {
                w->tile_buf[slot][0].w[0] ^= spoil_mask;
            }
            htp_dequant_supertile_hmx_fp16_hvx(w, ws->windows_nk, slot);
            htp_prefill_accum_hmx_tiles_hvx(w, ws->prefill_x_f16, cols_k, sk);
            if (sk + 1u < sk_count) {
                htp_fetch_supertile_wait(use_udma);
                slot ^= 1u;
            }
        }
        for (uint32_t m = 0u; m < HTP_PREFILL_M; ++m) {
            memcpy(y_pre_32_out + (uint64_t) m * rows_n + sn * 64u,
                w->y_prefill_blk[m], 64u * sizeof(float));
        }
    }
}

void htp_finish_output_scales_hvx_range(
    const float *y_pre,
    uint32_t blk_begin,
    uint32_t blk_end,
    uint32_t scale_dtype,
    const uint8_t *svh_raw,
    float *y_out
) {
    HTP_ASSERT(y_pre != NULL && svh_raw != NULL && y_out != NULL);
    HTP_ASSERT(blk_end * 128u <= HTP_MAX_N);
    const uint32_t al = ((((uintptr_t) y_pre) & 127u) == 0u &&
        (((uintptr_t) y_out) & 127u) == 0u) ? 1u : 0u;
    const uint32_t f32s = (al != 0u && (scale_dtype == HTP_SCALE_F32 || scale_dtype == 12u) &&
        (((uintptr_t) svh_raw) & 127u) == 0u) ? 1u : 0u;
    for (uint32_t b = blk_begin; b < blk_end; ++b) {
        const uint32_t base = b * 128u;
        if (al != 0u) {
            const HVX_Vector *src = (const HVX_Vector *) (y_pre + base);
            HVX_Vector *dst = (HVX_Vector *) (y_out + base);
            for (uint32_t i = 0u; i < 4u; ++i) { dst[i] = src[i]; }
            htp_fwht128_hvx(y_out + base);
            if (f32s != 0u) {
                const HVX_Vector *sv = (const HVX_Vector *) (svh_raw + (uint64_t) base * 4u);
                for (uint32_t i = 0u; i < 4u; ++i) {
                    dst[i] = htp_sf_mpy(dst[i], sv[i]);
                }
            } else if (scale_dtype == HTP_SCALE_F16) {
                const HVX_UVector *su = (const HVX_UVector *) (svh_raw + (uint64_t) base * 2u);
                const HVX_VectorPair p0 = htp_k_f16_to_f32pair(su[0]);
                const HVX_VectorPair p1 = htp_k_f16_to_f32pair(su[1]);
                dst[0] = htp_sf_mpy(dst[0], Q6_V_lo_W(p0));
                dst[1] = htp_sf_mpy(dst[1], Q6_V_hi_W(p0));
                dst[2] = htp_sf_mpy(dst[2], Q6_V_lo_W(p1));
                dst[3] = htp_sf_mpy(dst[3], Q6_V_hi_W(p1));
            } else {
                for (uint32_t n = 0u; n < 128u; ++n) {
                    y_out[base + n] *= htp_scale_elem(svh_raw, base + n, scale_dtype);
                }
            }
        } else {
            float tmp[128];
            memcpy(tmp, y_pre + base, sizeof(tmp));
            htp_fwht128_inplace(tmp);
            for (uint32_t n = 0u; n < 128u; ++n) {
                y_out[base + n] = tmp[n] * htp_scale_elem(svh_raw, base + n, scale_dtype);
            }
        }
    }
}

void htp_finish_output_scales(
    const float *y_pre,
    uint32_t rows_n,
    uint32_t scale_dtype,
    const uint8_t *svh_raw,
    float *y_out
) {
    HTP_ASSERT(y_pre != NULL && svh_raw != NULL && y_out != NULL);
    HTP_ASSERT(rows_n > 0u && rows_n <= HTP_MAX_N);
    if ((rows_n % 128u) == 0u) {
        for (uint32_t base = 0u; base < rows_n; base += 128u) {
            float tmp[128];
            memcpy(tmp, y_pre + base, sizeof(tmp));
            htp_fwht128_inplace(tmp);
            for (uint32_t n = 0u; n < 128u; ++n) {
                y_out[base + n] = tmp[n] * htp_scale_elem(svh_raw, base + n, scale_dtype);
            }
        }
        return;
    }
    for (uint32_t n = 0u; n < rows_n; ++n) {
        y_out[n] = y_pre[n] * htp_scale_elem(svh_raw, n, scale_dtype);
    }
}

void htp_finish_prefill_output_scales(
    float *y_pre_32,
    uint32_t rows_n,
    uint32_t scale_dtype,
    const uint8_t *svh_raw,
    float *y_out_32
) {
    HTP_ASSERT(y_pre_32 != NULL && svh_raw != NULL && y_out_32 != NULL);
    HTP_ASSERT(rows_n > 0u && rows_n <= HTP_MAX_N);
    for (uint32_t m = 0u; m < HTP_PREFILL_M; ++m) {
        float *row = y_pre_32 + (uint64_t) m * rows_n;
        float *dst = y_out_32 + (uint64_t) m * rows_n;
        htp_finish_output_scales(row, rows_n, scale_dtype, svh_raw, dst);
    }
}

static inline HVX_Vector htp_u8_quad(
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
    const HVX_Vector p02 = Q6_Vh_vshuffe_VhVh(b2, b0);
    const HVX_Vector p13 = Q6_Vh_vshuffe_VhVh(b3, b1);
    return Q6_Vub_vasr_VuhVuhR_sat(p13, p02, 2);
}

__attribute__((noinline))
static void htp_decode_supertile_u8_b6_hvx(htp_vec_u w_u8[64], const htp_vec_u *tv) {
    HTP_ASSERT(w_u8 != NULL && tv != NULL);
    HTP_ASSERT((((uintptr_t) w_u8) & 127u) == 0u && (((uintptr_t) tv) & 127u) == 0u);
    const HVX_Vector m = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    HVX_Vector w0 = tv[23].v;
    #pragma nounroll
    for (uint32_t c0 = 0u; c0 < 8u; ++c0) {
        const htp_vec_u *wp = tv + 3u * c0;
        const HVX_Vector w1 = wp[0].v;
        const HVX_Vector m01 = htp_merge16(w0, w1);
        w_u8[c0 * 4u + 0u].v = htp_u8_quad(Q6_Vuw_vlsr_VuwR(m01, 13), Q6_Vuw_vlsr_VuwR(m01, 10),
            Q6_Vuw_vlsr_VuwR(m01, 7), Q6_Vuw_vlsr_VuwR(m01, 4), m);
        w_u8[(c0 + 8u) * 4u + 0u].v = htp_u8_quad(Q6_Vuw_vlsr_VuwR(m01, 1),
            Q6_Vuw_vlsr_VuwR(w1, 14), Q6_Vuw_vlsr_VuwR(w1, 11), Q6_Vuw_vlsr_VuwR(w1, 8), m);
        const HVX_Vector w2 = wp[1].v;
        const HVX_Vector m12 = htp_merge16(w1, w2);
        w_u8[c0 * 4u + 1u].v = htp_u8_quad(Q6_Vuw_vlsr_VuwR(w1, 5), Q6_Vuw_vlsr_VuwR(w1, 2),
            Q6_Vuw_vlsr_VuwR(m12, 15), Q6_Vuw_vlsr_VuwR(m12, 12), m);
        w_u8[(c0 + 8u) * 4u + 1u].v = htp_u8_quad(Q6_Vuw_vlsr_VuwR(m12, 9),
            Q6_Vuw_vlsr_VuwR(m12, 6), Q6_Vuw_vlsr_VuwR(m12, 3), Q6_Vuw_vlsr_VuwR(w2, 16), m);
        w_u8[c0 * 4u + 2u].v = htp_u8_quad(Q6_Vuw_vlsr_VuwR(w2, 13), Q6_Vuw_vlsr_VuwR(w2, 10),
            Q6_Vuw_vlsr_VuwR(w2, 7), Q6_Vuw_vlsr_VuwR(w2, 4), m);
        const HVX_Vector w3 = wp[2].v;
        const HVX_Vector m23 = htp_merge16(w2, w3);
        w_u8[(c0 + 8u) * 4u + 2u].v = htp_u8_quad(Q6_Vuw_vlsr_VuwR(w2, 1),
            Q6_Vuw_vlsr_VuwR(m23, 14), Q6_Vuw_vlsr_VuwR(m23, 11), Q6_Vuw_vlsr_VuwR(m23, 8), m);
        w_u8[c0 * 4u + 3u].v = htp_u8_quad(Q6_Vuw_vlsr_VuwR(m23, 5), Q6_Vuw_vlsr_VuwR(m23, 2),
            Q6_Vuw_vlsr_VuwR(w3, 15), Q6_Vuw_vlsr_VuwR(w3, 12), m);
        w_u8[(c0 + 8u) * 4u + 3u].v = htp_u8_quad(Q6_Vuw_vlsr_VuwR(w3, 9),
            Q6_Vuw_vlsr_VuwR(w3, 6), Q6_Vuw_vlsr_VuwR(w3, 3), w3, m);
        w0 = w3;
    }
}

__attribute__((noinline))
static void htp_decode_supertile_u8_b8_hvx(htp_vec_u w_u8[64], const htp_vec_u *tv) {
    HTP_ASSERT(w_u8 != NULL && tv != NULL);
    HTP_ASSERT((((uintptr_t) w_u8) & 127u) == 0u && (((uintptr_t) tv) & 127u) == 0u);
    const HVX_Vector m = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    HVX_Vector w0 = tv[31].v;
    #pragma nounroll
    for (uint32_t c0 = 0u; c0 < 8u; ++c0) {
        const htp_vec_u *wp = tv + 4u * c0;
        #pragma nounroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const HVX_Vector w1 = wp[q].v;
            const HVX_Vector m01 = htp_merge16(w0, w1);
            w_u8[c0 * 4u + q].v = htp_u8_quad(Q6_Vuw_vlsr_VuwR(m01, 12),
                Q6_Vuw_vlsr_VuwR(m01, 8), Q6_Vuw_vlsr_VuwR(m01, 4), Q6_Vuw_vlsr_VuwR(w1, 16), m);
            w_u8[(c0 + 8u) * 4u + q].v = htp_u8_quad(Q6_Vuw_vlsr_VuwR(w1, 12),
                Q6_Vuw_vlsr_VuwR(w1, 8), Q6_Vuw_vlsr_VuwR(w1, 4), w1, m);
            w0 = w1;
        }
    }
}

__attribute__((noinline))
static void htp_decode_supertile_u8_b10_hvx(htp_vec_u w_u8[64], const htp_vec_u *tv) {
    HTP_ASSERT(w_u8 != NULL && tv != NULL);
    HTP_ASSERT((((uintptr_t) w_u8) & 127u) == 0u && (((uintptr_t) tv) & 127u) == 0u);
    const HVX_Vector m = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    HVX_Vector w0 = tv[39].v;
    #pragma nounroll
    for (uint32_t c0 = 0u; c0 < 8u; ++c0) {
        const htp_vec_u *wp = tv + 5u * c0;
        const HVX_Vector w1 = wp[0].v;
        const HVX_Vector m01 = htp_merge16(w0, w1);
        w_u8[c0 * 4u + 0u].v = htp_u8_quad(Q6_Vuw_vlsr_VuwR(m01, 11), Q6_Vuw_vlsr_VuwR(m01, 6),
            Q6_Vuw_vlsr_VuwR(m01, 1), Q6_Vuw_vlsr_VuwR(w1, 12), m);
        const HVX_Vector w2 = wp[1].v;
        const HVX_Vector m12 = htp_merge16(w1, w2);
        w_u8[(c0 + 8u) * 4u + 0u].v = htp_u8_quad(Q6_Vuw_vlsr_VuwR(w1, 7),
            Q6_Vuw_vlsr_VuwR(w1, 2), Q6_Vuw_vlsr_VuwR(m12, 13), Q6_Vuw_vlsr_VuwR(m12, 8), m);
        w_u8[c0 * 4u + 1u].v = htp_u8_quad(Q6_Vuw_vlsr_VuwR(m12, 3), Q6_Vuw_vlsr_VuwR(w2, 14),
            Q6_Vuw_vlsr_VuwR(w2, 9), Q6_Vuw_vlsr_VuwR(w2, 4), m);
        const HVX_Vector w3 = wp[2].v;
        const HVX_Vector m23 = htp_merge16(w2, w3);
        w_u8[(c0 + 8u) * 4u + 1u].v = htp_u8_quad(Q6_Vuw_vlsr_VuwR(m23, 15),
            Q6_Vuw_vlsr_VuwR(m23, 10), Q6_Vuw_vlsr_VuwR(m23, 5), Q6_Vuw_vlsr_VuwR(w3, 16), m);
        const HVX_Vector w4 = wp[3].v;
        const HVX_Vector m34 = htp_merge16(w3, w4);
        w_u8[c0 * 4u + 2u].v = htp_u8_quad(Q6_Vuw_vlsr_VuwR(w3, 11), Q6_Vuw_vlsr_VuwR(w3, 6),
            Q6_Vuw_vlsr_VuwR(w3, 1), Q6_Vuw_vlsr_VuwR(m34, 12), m);
        w_u8[(c0 + 8u) * 4u + 2u].v = htp_u8_quad(Q6_Vuw_vlsr_VuwR(m34, 7),
            Q6_Vuw_vlsr_VuwR(m34, 2), Q6_Vuw_vlsr_VuwR(w4, 13), Q6_Vuw_vlsr_VuwR(w4, 8), m);
        const HVX_Vector w5 = wp[4].v;
        const HVX_Vector m45 = htp_merge16(w4, w5);
        w_u8[c0 * 4u + 3u].v = htp_u8_quad(Q6_Vuw_vlsr_VuwR(w4, 3), Q6_Vuw_vlsr_VuwR(m45, 14),
            Q6_Vuw_vlsr_VuwR(m45, 9), Q6_Vuw_vlsr_VuwR(m45, 4), m);
        w_u8[(c0 + 8u) * 4u + 3u].v = htp_u8_quad(Q6_Vuw_vlsr_VuwR(w5, 15),
            Q6_Vuw_vlsr_VuwR(w5, 10), Q6_Vuw_vlsr_VuwR(w5, 5), w5, m);
        w0 = w5;
    }
}

__attribute__((noinline))
static void htp_decode_supertile_u8_b12_hvx(htp_vec_u w_u8[64], const htp_vec_u *tv) {
    HTP_ASSERT(w_u8 != NULL && tv != NULL);
    HTP_ASSERT((((uintptr_t) w_u8) & 127u) == 0u && (((uintptr_t) tv) & 127u) == 0u);
    const HVX_Vector m = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    HVX_Vector w0 = tv[47].v;
    #pragma nounroll
    for (uint32_t c0 = 0u; c0 < 8u; ++c0) {
        const htp_vec_u *wp = tv + 6u * c0;
        #pragma nounroll
        for (uint32_t h = 0u; h < 2u; ++h) {
            const uint32_t q = 2u * h;
            const HVX_Vector w1 = wp[3u * h + 0u].v;
            const HVX_Vector m01 = htp_merge16(w0, w1);
            w_u8[c0 * 4u + q].v = htp_u8_quad(Q6_Vuw_vlsr_VuwR(m01, 10),
                Q6_Vuw_vlsr_VuwR(m01, 4), Q6_Vuw_vlsr_VuwR(w1, 14), Q6_Vuw_vlsr_VuwR(w1, 8), m);
            const HVX_Vector w2 = wp[3u * h + 1u].v;
            const HVX_Vector m12 = htp_merge16(w1, w2);
            w_u8[(c0 + 8u) * 4u + q].v = htp_u8_quad(Q6_Vuw_vlsr_VuwR(w1, 2),
                Q6_Vuw_vlsr_VuwR(m12, 12), Q6_Vuw_vlsr_VuwR(m12, 6), Q6_Vuw_vlsr_VuwR(w2, 16), m);
            const HVX_Vector w3 = wp[3u * h + 2u].v;
            const HVX_Vector m23 = htp_merge16(w2, w3);
            w_u8[c0 * 4u + q + 1u].v = htp_u8_quad(Q6_Vuw_vlsr_VuwR(w2, 10),
                Q6_Vuw_vlsr_VuwR(w2, 4), Q6_Vuw_vlsr_VuwR(m23, 14), Q6_Vuw_vlsr_VuwR(m23, 8), m);
            w_u8[(c0 + 8u) * 4u + q + 1u].v = htp_u8_quad(Q6_Vuw_vlsr_VuwR(m23, 2),
                Q6_Vuw_vlsr_VuwR(w3, 12), Q6_Vuw_vlsr_VuwR(w3, 6), w3, m);
            w0 = w3;
        }
    }
}

__attribute__((noinline))
static void htp_decode_supertile_u8_gen_hvx(
    htp_vec_u w_u8[64],
    const htp_bit_window_t win[256],
    const htp_vec_u *tv
) {
    HTP_ASSERT(w_u8 != NULL && win != NULL && tv != NULL);
    HTP_ASSERT((((uintptr_t) w_u8) & 127u) == 0u);
    const HVX_Vector v_mul1 = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    #pragma nounroll
    for (uint32_t nn = 0u; nn < 16u; ++nn) {
        #pragma nounroll
        for (uint32_t kg = 0u; kg < 4u; ++kg) {
            const uint32_t w0 = nn * 16u + g_k_i8_perm[kg * 4u + 0u];
            const uint32_t w1 = nn * 16u + g_k_i8_perm[kg * 4u + 1u];
            const uint32_t w2 = nn * 16u + g_k_i8_perm[kg * 4u + 2u];
            const uint32_t w3 = nn * 16u + g_k_i8_perm[kg * 4u + 3u];
            const HVX_Vector b0 = htp_decode_bsum_vec(tv, win[w0], v_mul1);
            const HVX_Vector b1 = htp_decode_bsum_vec(tv, win[w1], v_mul1);
            const HVX_Vector b2 = htp_decode_bsum_vec(tv, win[w2], v_mul1);
            const HVX_Vector b3 = htp_decode_bsum_vec(tv, win[w3], v_mul1);
            const HVX_Vector p02 = Q6_Vh_vshuffe_VhVh(b2, b0);
            const HVX_Vector p13 = Q6_Vh_vshuffe_VhVh(b3, b1);
            w_u8[nn * 4u + kg].v = Q6_Vub_vasr_VuhVuhR_sat(p13, p02, 2);
        }
    }
}

static inline void htp_decode_supertile_u8_dispatch(
    htp_vec_u w_u8[64],
    const htp_bit_window_t win[256],
    const htp_vec_u *tv,
    uint32_t bits2
) {
    HTP_ASSERT(w_u8 != NULL && tv != NULL && htp_valid_bits2(bits2));
    HTP_ASSERT(win != NULL);
    if (bits2 == 8u) { htp_decode_supertile_u8_b8_hvx(w_u8, tv); }
    else if (bits2 == 6u) { htp_decode_supertile_u8_b6_hvx(w_u8, tv); }
    else if (bits2 == 10u) { htp_decode_supertile_u8_b10_hvx(w_u8, tv); }
    else if (bits2 == 12u) { htp_decode_supertile_u8_b12_hvx(w_u8, tv); }
    else { htp_decode_supertile_u8_gen_hvx(w_u8, win, tv); }
}

static inline void htp_kblk_acc_tok4(
    htp_vec_u *a0,
    htp_vec_u *a1,
    htp_vec_u *a2,
    htp_vec_u *a3,
    uint32_t nn,
    HVX_Vector i0,
    HVX_Vector i1,
    HVX_Vector i2,
    HVX_Vector i3,
    HVX_Vector sc0,
    HVX_Vector sc1,
    HVX_Vector sc2,
    HVX_Vector sc3,
    uint32_t first_blk
) {
    HTP_ASSERT(a0 != NULL && a1 != NULL && a2 != NULL && a3 != NULL);
    HTP_ASSERT(nn < 16u && first_blk <= 1u);
    const HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(i0), sc0);
    const HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(i1), sc1);
    const HVX_Vector p2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(i2), sc2);
    const HVX_Vector p3 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(i3), sc3);
    if (first_blk != 0u) {
        a0[nn].v = Q6_Vsf_equals_Vqf32(p0);
        a1[nn].v = Q6_Vsf_equals_Vqf32(p1);
        a2[nn].v = Q6_Vsf_equals_Vqf32(p2);
        a3[nn].v = Q6_Vsf_equals_Vqf32(p3);
        return;
    }
    a0[nn].v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p0, a0[nn].v));
    a1[nn].v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p1, a1[nn].v));
    a2[nn].v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p2, a2[nn].v));
    a3[nn].v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p3, a3[nn].v));
}

static inline void htp_kblk_acc_tok2(
    htp_vec_u *a0,
    htp_vec_u *a1,
    uint32_t nn,
    HVX_Vector i0,
    HVX_Vector i1,
    HVX_Vector sc0,
    HVX_Vector sc1,
    uint32_t first_blk
) {
    HTP_ASSERT(a0 != NULL && a1 != NULL);
    HTP_ASSERT(nn < 16u && first_blk <= 1u);
    const HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(i0), sc0);
    const HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(i1), sc1);
    if (first_blk != 0u) {
        a0[nn].v = Q6_Vsf_equals_Vqf32(p0);
        a1[nn].v = Q6_Vsf_equals_Vqf32(p1);
        return;
    }
    a0[nn].v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p0, a0[nn].v));
    a1[nn].v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p1, a1[nn].v));
}

__attribute__((noinline))
static void htp_gemm_u8_kblk_4x4_hvx(
    const htp_vec_u w_u8_k[8][64],
    const htp_vec_u *x_i8_k,
    const htp_vec_u *x_sc_kb,
    htp_vec_u *acc_m,
    uint32_t cur_n,
    uint32_t batch_b,
    uint32_t x_stride,
    uint32_t first_blk,
    uint32_t worker_id
) {
    HTP_ASSERT(w_u8_k != NULL && x_i8_k != NULL && x_sc_kb != NULL && acc_m != NULL);
    HTP_ASSERT(cur_n >= 1u && cur_n <= 8u && batch_b >= 4u && batch_b <= HTP_PREFILL_VTCM_M);
    const uint32_t n4 = batch_b >> 2u;
    uint32_t m4 = worker_id % n4;
    for (uint32_t mi = 0u; mi < n4; ++mi) {
        const uint32_t m = m4 << 2u;
        if (++m4 == n4) { m4 = 0u; }
        htp_vec_u *a0 = acc_m + (uint64_t) (m + 0u) * 16u;
        htp_vec_u *a1 = a0 + 16u, *a2 = a0 + 32u, *a3 = a0 + 48u;
        #pragma nounroll
        for (uint32_t nn = 0u; nn < 16u; nn += 4u) {
            HVX_Vector i00 = Q6_V_vzero(), i01 = Q6_V_vzero();
            HVX_Vector i02 = Q6_V_vzero(), i03 = Q6_V_vzero();
            HVX_Vector i10 = Q6_V_vzero(), i11 = Q6_V_vzero();
            HVX_Vector i12 = Q6_V_vzero(), i13 = Q6_V_vzero();
            HVX_Vector i20 = Q6_V_vzero(), i21 = Q6_V_vzero();
            HVX_Vector i22 = Q6_V_vzero(), i23 = Q6_V_vzero();
            HVX_Vector i30 = Q6_V_vzero(), i31 = Q6_V_vzero();
            HVX_Vector i32 = Q6_V_vzero(), i33 = Q6_V_vzero();
            #pragma nounroll
            for (uint32_t k = 0u; k < cur_n; ++k) {
                const htp_vec_u *wp = w_u8_k[k] + nn * 4u;
                const htp_vec_u *xp0 = x_i8_k + ((uint64_t) k * x_stride + m) * 4u;
                const htp_vec_u *xp2 = xp0 + 8u;
                for (uint32_t kg = 0u; kg < 4u; ++kg) {
                    const HVX_Vector w0 = wp[kg + 0u].v, w1 = wp[kg + 4u].v;
                    const HVX_Vector w2 = wp[kg + 8u].v, w3 = wp[kg + 12u].v;
                    const HVX_Vector x0 = xp0[kg + 0u].v, x1 = xp0[kg + 4u].v;
                    i00 = Q6_Vw_vrmpyacc_VwVubVb(i00, w0, x0);
                    i10 = Q6_Vw_vrmpyacc_VwVubVb(i10, w1, x0);
                    i20 = Q6_Vw_vrmpyacc_VwVubVb(i20, w2, x0);
                    i30 = Q6_Vw_vrmpyacc_VwVubVb(i30, w3, x0);
                    i01 = Q6_Vw_vrmpyacc_VwVubVb(i01, w0, x1);
                    i11 = Q6_Vw_vrmpyacc_VwVubVb(i11, w1, x1);
                    i21 = Q6_Vw_vrmpyacc_VwVubVb(i21, w2, x1);
                    i31 = Q6_Vw_vrmpyacc_VwVubVb(i31, w3, x1);
                    const HVX_Vector x2 = xp2[kg + 0u].v, x3 = xp2[kg + 4u].v;
                    i02 = Q6_Vw_vrmpyacc_VwVubVb(i02, w0, x2);
                    i12 = Q6_Vw_vrmpyacc_VwVubVb(i12, w1, x2);
                    i22 = Q6_Vw_vrmpyacc_VwVubVb(i22, w2, x2);
                    i32 = Q6_Vw_vrmpyacc_VwVubVb(i32, w3, x2);
                    i03 = Q6_Vw_vrmpyacc_VwVubVb(i03, w0, x3);
                    i13 = Q6_Vw_vrmpyacc_VwVubVb(i13, w1, x3);
                    i23 = Q6_Vw_vrmpyacc_VwVubVb(i23, w2, x3);
                    i33 = Q6_Vw_vrmpyacc_VwVubVb(i33, w3, x3);
                }
            }
            const HVX_Vector s0 = x_sc_kb[m + 0u].v, s1 = x_sc_kb[m + 1u].v;
            const HVX_Vector s2 = x_sc_kb[m + 2u].v, s3 = x_sc_kb[m + 3u].v;
            htp_kblk_acc_tok4(a0, a1, a2, a3, nn + 0u, i00, i01, i02, i03, s0, s1, s2, s3,
                first_blk);
            htp_kblk_acc_tok4(a0, a1, a2, a3, nn + 1u, i10, i11, i12, i13, s0, s1, s2, s3,
                first_blk);
            htp_kblk_acc_tok4(a0, a1, a2, a3, nn + 2u, i20, i21, i22, i23, s0, s1, s2, s3,
                first_blk);
            htp_kblk_acc_tok4(a0, a1, a2, a3, nn + 3u, i30, i31, i32, i33, s0, s1, s2, s3,
                first_blk);
        }
    }
}

__attribute__((noinline))
static void htp_gemm_u8_kblk_2x4_tail_hvx(
    const htp_vec_u w_u8_k[8][64],
    const htp_vec_u *x_i8_k,
    const htp_vec_u *x_sc_kb,
    htp_vec_u *acc_m,
    uint32_t cur_n,
    uint32_t m_off,
    uint32_t x_stride,
    uint32_t first_blk
) {
    HTP_ASSERT(w_u8_k != NULL && x_i8_k != NULL && x_sc_kb != NULL && acc_m != NULL);
    HTP_ASSERT(cur_n >= 1u && cur_n <= 8u && m_off + 2u <= HTP_PREFILL_VTCM_M);
    htp_vec_u *a0 = acc_m + (uint64_t) m_off * 16u, *a1 = a0 + 16u;
    const HVX_Vector s0 = x_sc_kb[m_off + 0u].v, s1 = x_sc_kb[m_off + 1u].v;
    #pragma nounroll
    for (uint32_t nn = 0u; nn < 16u; nn += 4u) {
        HVX_Vector i00 = Q6_V_vzero(), i01 = Q6_V_vzero();
        HVX_Vector i10 = Q6_V_vzero(), i11 = Q6_V_vzero();
        HVX_Vector i20 = Q6_V_vzero(), i21 = Q6_V_vzero();
        HVX_Vector i30 = Q6_V_vzero(), i31 = Q6_V_vzero();
        #pragma nounroll
        for (uint32_t k = 0u; k < cur_n; ++k) {
            const htp_vec_u *wp = w_u8_k[k] + nn * 4u;
            const htp_vec_u *xp = x_i8_k + ((uint64_t) k * x_stride + m_off) * 4u;
            for (uint32_t kg = 0u; kg < 4u; ++kg) {
                const HVX_Vector w0 = wp[kg + 0u].v, w1 = wp[kg + 4u].v;
                const HVX_Vector w2 = wp[kg + 8u].v, w3 = wp[kg + 12u].v;
                const HVX_Vector x0 = xp[kg + 0u].v, x1 = xp[kg + 4u].v;
                i00 = Q6_Vw_vrmpyacc_VwVubVb(i00, w0, x0);
                i10 = Q6_Vw_vrmpyacc_VwVubVb(i10, w1, x0);
                i20 = Q6_Vw_vrmpyacc_VwVubVb(i20, w2, x0);
                i30 = Q6_Vw_vrmpyacc_VwVubVb(i30, w3, x0);
                i01 = Q6_Vw_vrmpyacc_VwVubVb(i01, w0, x1);
                i11 = Q6_Vw_vrmpyacc_VwVubVb(i11, w1, x1);
                i21 = Q6_Vw_vrmpyacc_VwVubVb(i21, w2, x1);
                i31 = Q6_Vw_vrmpyacc_VwVubVb(i31, w3, x1);
            }
        }
        htp_kblk_acc_tok2(a0, a1, nn + 0u, i00, i01, s0, s1, first_blk);
        htp_kblk_acc_tok2(a0, a1, nn + 1u, i10, i11, s0, s1, first_blk);
        htp_kblk_acc_tok2(a0, a1, nn + 2u, i20, i21, s0, s1, first_blk);
        htp_kblk_acc_tok2(a0, a1, nn + 3u, i30, i31, s0, s1, first_blk);
    }
}

__attribute__((noinline))
static void htp_gemm_u8_kblk_1x4_tail_hvx(
    const htp_vec_u w_u8_k[8][64],
    const htp_vec_u *x_i8_k,
    const htp_vec_u *x_sc_kb,
    htp_vec_u *acc_m,
    uint32_t cur_n,
    uint32_t m_off,
    uint32_t x_stride,
    uint32_t first_blk
) {
    HTP_ASSERT(w_u8_k != NULL && x_i8_k != NULL && x_sc_kb != NULL && acc_m != NULL);
    HTP_ASSERT(cur_n >= 1u && cur_n <= 8u && m_off < HTP_PREFILL_VTCM_M);
    htp_vec_u *a0 = acc_m + (uint64_t) m_off * 16u;
    const HVX_Vector s0 = x_sc_kb[m_off].v;
    #pragma nounroll
    for (uint32_t nn = 0u; nn < 16u; nn += 4u) {
        HVX_Vector i0 = Q6_V_vzero(), i1 = Q6_V_vzero();
        HVX_Vector i2 = Q6_V_vzero(), i3 = Q6_V_vzero();
        #pragma nounroll
        for (uint32_t k = 0u; k < cur_n; ++k) {
            const htp_vec_u *wp = w_u8_k[k] + nn * 4u;
            const htp_vec_u *xp = x_i8_k + ((uint64_t) k * x_stride + m_off) * 4u;
            for (uint32_t kg = 0u; kg < 4u; ++kg) {
                const HVX_Vector x0 = xp[kg].v;
                i0 = Q6_Vw_vrmpyacc_VwVubVb(i0, wp[kg + 0u].v, x0);
                i1 = Q6_Vw_vrmpyacc_VwVubVb(i1, wp[kg + 4u].v, x0);
                i2 = Q6_Vw_vrmpyacc_VwVubVb(i2, wp[kg + 8u].v, x0);
                i3 = Q6_Vw_vrmpyacc_VwVubVb(i3, wp[kg + 12u].v, x0);
            }
        }
        const HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(i0), s0);
        const HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(i1), s0);
        const HVX_Vector p2 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(i2), s0);
        const HVX_Vector p3 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(i3), s0);
        a0[nn + 0u].v = (first_blk != 0u) ? Q6_Vsf_equals_Vqf32(p0)
            : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p0, a0[nn + 0u].v));
        a0[nn + 1u].v = (first_blk != 0u) ? Q6_Vsf_equals_Vqf32(p1)
            : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p1, a0[nn + 1u].v));
        a0[nn + 2u].v = (first_blk != 0u) ? Q6_Vsf_equals_Vqf32(p2)
            : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p2, a0[nn + 2u].v));
        a0[nn + 3u].v = (first_blk != 0u) ? Q6_Vsf_equals_Vqf32(p3)
            : Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p3, a0[nn + 3u].v));
    }
}

static void htp_gemm_u8_kblk_dispatch(
    const htp_vec_u w_u8_k[8][64],
    const htp_vec_u *x_i8_k,
    const htp_vec_u *x_sc_kb,
    htp_vec_u *acc_m,
    uint32_t cur_n,
    uint32_t batch_b,
    uint32_t x_stride,
    uint32_t first_blk,
    uint32_t worker_id
) {
    HTP_ASSERT(w_u8_k != NULL && x_i8_k != NULL && x_sc_kb != NULL && acc_m != NULL);
    HTP_ASSERT(batch_b >= 1u && batch_b <= HTP_PREFILL_VTCM_M && worker_id < HTP_MAX_WORKERS);
    if (batch_b >= 4u) {
        htp_gemm_u8_kblk_4x4_hvx(w_u8_k, x_i8_k, x_sc_kb, acc_m,
            cur_n, batch_b, x_stride, first_blk, worker_id);
    }
    const uint32_t base4 = batch_b & ~3u;
    if ((batch_b & 2u) != 0u) {
        htp_gemm_u8_kblk_2x4_tail_hvx(w_u8_k, x_i8_k, x_sc_kb, acc_m,
            cur_n, base4, x_stride, first_blk);
    }
    if ((batch_b & 1u) != 0u) {
        htp_gemm_u8_kblk_1x4_tail_hvx(w_u8_k, x_i8_k, x_sc_kb, acc_m,
            cur_n, batch_b - 1u, x_stride, first_blk);
    }
}

__attribute__((noinline))
static void htp_reduce_vtcm_cols_b_hvx(
    const htp_vec_u *acc_m,
    const htp_vec_u *x_bias,
    float *y_pre_pair,
    uint32_t half,
    uint32_t batch_b
) {
    HTP_ASSERT(acc_m != NULL && x_bias != NULL && y_pre_pair != NULL);
    HTP_ASSERT(half < 2u && batch_b >= 1u && batch_b <= HTP_PREFILL_VTCM_M);
    for (uint32_t m = 0u; m < batch_b; ++m) {
        const htp_vec_u *ap = acc_m + (uint64_t) m * 16u;
        HVX_Vector s1[8], s2[4], s3[2];
        for (uint32_t i = 0u; i < 8u; ++i) {
            const HVX_Vector v0 = ap[2u * i].v, v1 = ap[2u * i + 1u].v;
            const HVX_Vector a0 = htp_sf_add(v0, Q6_V_vror_VR(v0, 64));
            const HVX_Vector a1 = htp_sf_add(v1, Q6_V_vror_VR(v1, 64));
            s1[i] = Q6_V_lo_W(Q6_W_vshuff_VVR(a1, a0, -4));
        }
        for (uint32_t i = 0u; i < 4u; ++i) {
            const HVX_Vector a0 = htp_sf_add(s1[2u * i], Q6_V_vror_VR(s1[2u * i], 64));
            const HVX_Vector a1 = htp_sf_add(s1[2u * i + 1u], Q6_V_vror_VR(s1[2u * i + 1u], 64));
            s2[i] = Q6_V_lo_W(Q6_W_vshuff_VVR(a1, a0, -8));
        }
        for (uint32_t i = 0u; i < 2u; ++i) {
            const HVX_Vector a0 = htp_sf_add(s2[2u * i], Q6_V_vror_VR(s2[2u * i], 64));
            const HVX_Vector a1 = htp_sf_add(s2[2u * i + 1u], Q6_V_vror_VR(s2[2u * i + 1u], 64));
            s3[i] = Q6_V_lo_W(Q6_W_vshuff_VVR(a1, a0, -16));
        }
        const HVX_VectorPair yp = Q6_W_vshuff_VVR(s3[1], s3[0], -32);
        const HVX_Vector vr = x_bias[m].v;
        HVX_UVector *yd = (HVX_UVector *) (y_pre_pair + (uint64_t) m * 128u + half * 64u);
        yd[0] = htp_sf_add(Q6_V_lo_W(yp), vr);
        yd[1] = htp_sf_add(Q6_V_hi_W(yp), vr);
    }
}

static inline HVX_Vector htp_prep_amax16(HVX_Vector u) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u && HTP_EXL3_C_MUL1_4X > 0.0f);
    HVX_Vector a = Q6_V_vand_VV(u, Q6_V_vsplat_R(0x7FFFFFFF));
    for (uint32_t st = 0u; st < 4u; ++st) {
        const HVX_Vector ctrl = Q6_V_vsplat_R((int32_t) (0x04040404u << st));
        a = Q6_Vsf_vmax_VsfVsf(a, Q6_V_vdelta_VV(a, ctrl));
    }
    return a;
}

static inline HVX_Vector htp_prep_sum16_i32(HVX_Vector q) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u && HTP_EXL3_C_MUL1_4X > 0.0f);
    for (uint32_t st = 0u; st < 4u; ++st) {
        const HVX_Vector ctrl = Q6_V_vsplat_R((int32_t) (0x04040404u << st));
        q = Q6_Vw_vadd_VwVw(q, Q6_V_vdelta_VV(q, ctrl));
    }
    return q;
}

static inline HVX_Vector htp_q8_f32_i32(
    HVX_Vector u,
    HVX_Vector inv,
    HVX_Vector half,
    HVX_Vector m_sgn,
    HVX_Vector lo,
    HVX_Vector hi
) {
    HTP_ASSERT(sizeof(HVX_Vector) == 128u && HTP_EXL3_MUL1_CONST != 0u);
    const HVX_Vector rnd = Q6_V_vor_VV(half, Q6_V_vand_VV(u, m_sgn));
    const HVX_Vector q = Q6_Vw_equals_Vsf(htp_sf_add(htp_sf_mpy(u, inv), rnd));
    return Q6_Vw_vmin_VwVw(Q6_Vw_vmax_VwVw(q, lo), hi);
}

__attribute__((noinline))
static HVX_Vector htp_pf_prep_kblk_chunk_hvx(
    const float *x_rot_sk0,
    uint32_t cur_n,
    uint32_t x_stride,
    htp_vec_u *x_i8_sk0,
    htp_vec_u *sc_out
) {
    HTP_ASSERT(x_rot_sk0 != NULL && x_i8_sk0 != NULL && sc_out != NULL);
    HTP_ASSERT(cur_n >= 1u && cur_n <= 8u && x_stride >= 1u);
    const HVX_UVector *xr0 = (const HVX_UVector *) x_rot_sk0;
    HVX_Vector am0 = htp_prep_amax16(xr0[0]), am1 = htp_prep_amax16(xr0[1]);
    HVX_Vector am2 = htp_prep_amax16(xr0[2]), am3 = htp_prep_amax16(xr0[3]);
    for (uint32_t k = 1u; k < cur_n; ++k) {
        const HVX_UVector *xrk = xr0 + k * 4u;
        am0 = Q6_Vsf_vmax_VsfVsf(am0, htp_prep_amax16(xrk[0]));
        am1 = Q6_Vsf_vmax_VsfVsf(am1, htp_prep_amax16(xrk[1]));
        am2 = Q6_Vsf_vmax_VsfVsf(am2, htp_prep_amax16(xrk[2]));
        am3 = Q6_Vsf_vmax_VsfVsf(am3, htp_prep_amax16(xrk[3]));
    }
    const HVX_Vector m_all = Q6_V_lo_W(Q6_W_vdeal_VVR(
        Q6_V_lo_W(Q6_W_vdeal_VVR(am3, am2, -16)),
        Q6_V_lo_W(Q6_W_vdeal_VVR(am1, am0, -16)), -16));
    const HVX_Vector sc_v = htp_sf_mpy(m_all, htp_splat_f32(HTP_EXL3_C_MUL1_4X / 127.0f));
    sc_out->v = sc_v;
    const HVX_Vector eps = htp_splat_f32(1e-12f), c127 = htp_splat_f32(127.0f);
    const HVX_Vector inv0 = htp_sf_mpy(c127, htp_rcp_pos_hvx(Q6_Vsf_vmax_VsfVsf(am0, eps)));
    const HVX_Vector inv1 = htp_sf_mpy(c127, htp_rcp_pos_hvx(Q6_Vsf_vmax_VsfVsf(am1, eps)));
    const HVX_Vector inv2 = htp_sf_mpy(c127, htp_rcp_pos_hvx(Q6_Vsf_vmax_VsfVsf(am2, eps)));
    const HVX_Vector inv3 = htp_sf_mpy(c127, htp_rcp_pos_hvx(Q6_Vsf_vmax_VsfVsf(am3, eps)));
    const HVX_Vector half = htp_splat_f32(0.5f), m_sgn = Q6_V_vsplat_R((int32_t) 0x80000000u);
    const HVX_Vector lo = Q6_V_vsplat_R(-127), hi = Q6_V_vsplat_R(127);
    HVX_Vector qs0 = Q6_V_vzero(), qs1 = Q6_V_vzero();
    HVX_Vector qs2 = Q6_V_vzero(), qs3 = Q6_V_vzero();
    for (uint32_t k = 0u; k < cur_n; ++k) {
        const HVX_UVector *xrk = xr0 + k * 4u;
        const HVX_Vector q0 = htp_q8_f32_i32(xrk[0], inv0, half, m_sgn, lo, hi);
        const HVX_Vector q1 = htp_q8_f32_i32(xrk[1], inv1, half, m_sgn, lo, hi);
        const HVX_Vector q2 = htp_q8_f32_i32(xrk[2], inv2, half, m_sgn, lo, hi);
        const HVX_Vector q3 = htp_q8_f32_i32(xrk[3], inv3, half, m_sgn, lo, hi);
        qs0 = Q6_Vw_vadd_VwVw(qs0, q0); qs1 = Q6_Vw_vadd_VwVw(qs1, q1);
        qs2 = Q6_Vw_vadd_VwVw(qs2, q2); qs3 = Q6_Vw_vadd_VwVw(qs3, q3);
        const HVX_Vector pk_b = Q6_Vb_vpacke_VhVh(
            Q6_Vh_vpacke_VwVw(q3, q2), Q6_Vh_vpacke_VwVw(q1, q0));
        const HVX_VectorPair d8 = Q6_W_vdeal_VVR(pk_b, pk_b, -8);
        const HVX_Vector s2 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(d8), Q6_V_lo_W(d8), -2));
        const HVX_VectorPair d4 = Q6_W_vdeal_VVR(s2, s2, -4);
        const HVX_VectorPair q4 = Q6_W_vdeal_VVR(Q6_V_hi_W(d4), Q6_V_lo_W(d4), -4);
        const HVX_Vector kg = Q6_V_lo_W(Q6_W_vdeal_VVR(Q6_V_hi_W(q4), Q6_V_lo_W(q4), -32));
        htp_expand4_kv_hvx(kg, x_i8_sk0 + (uint64_t) k * x_stride * 4u);
    }
    const HVX_Vector qs_all = Q6_V_lo_W(Q6_W_vdeal_VVR(
        Q6_V_lo_W(Q6_W_vdeal_VVR(htp_prep_sum16_i32(qs3), htp_prep_sum16_i32(qs2), -16)),
        Q6_V_lo_W(Q6_W_vdeal_VVR(htp_prep_sum16_i32(qs1), htp_prep_sum16_i32(qs0), -16)), -16));
    return htp_sf_mpy(htp_sf_mpy(Q6_Vsf_equals_Vw(qs_all), sc_v),
        htp_splat_f32(HTP_EXL3_I8_BIAS_RATIO));
}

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
) {
    HTP_ASSERT(x_in != NULL && suh_raw != NULL && x_rot_vtcm != NULL && tmp != NULL);
    HTP_ASSERT(x_i8_out != NULL && x_sc_out != NULL && x_bias_out != NULL);
    HTP_ASSERT(m < batch_b && cols_k >= 128u && (cols_k % 128u) == 0u);
    const uint32_t sk_count = cols_k / 128u;
    htp_prepare_x_rot_scales_hvx_range(x_rot_vtcm, 0u, sk_count, scale_dtype, x_in, suh_raw);
    tmp[15].v = Q6_V_vzero();
    for (uint32_t sk0 = 0u, kb = 0u; sk0 < sk_count; sk0 += 8u, ++kb) {
        const uint32_t cur_n = (sk_count - sk0 >= 8u) ? 8u : (sk_count - sk0);
        tmp[14].v = htp_pf_prep_kblk_chunk_hvx(x_rot_vtcm + sk0 * 128u, cur_n, batch_b,
            x_i8_out + ((uint64_t) sk0 * batch_b + m) * 4u,
            x_sc_out + (uint64_t) kb * batch_b + m);
        tmp[15].v = htp_sf_add(tmp[15].v, tmp[14].v);
    }
    HVX_Vector bias_acc = tmp[15].v;
    bias_acc = htp_sf_add(bias_acc, Q6_V_vror_VR(bias_acc, 64));
    bias_acc = htp_sf_add(bias_acc, Q6_V_vror_VR(bias_acc, 32));
    bias_acc = htp_sf_add(bias_acc, Q6_V_vror_VR(bias_acc, 16));
    x_bias_out[m].v = bias_acc;
}

__attribute__((noinline))
static void htp_pf_axpy128_hvx(float *dst, const float *src, float alpha) {
    HTP_ASSERT(dst != NULL && src != NULL);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HVX_UVector *du = (HVX_UVector *) dst;
    const HVX_UVector *su = (const HVX_UVector *) src;
    const HVX_Vector va = htp_splat_f32(alpha);
    for (uint32_t v = 0u; v < 4u; ++v) {
        du[v] = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(va, su[v]), du[v]));
    }
}

__attribute__((noinline))
static void htp_pf_scale_store128_hvx(float *dst, const float *src, float alpha) {
    HTP_ASSERT(dst != NULL && src != NULL);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    HVX_UVector *du = (HVX_UVector *) dst;
    const HVX_UVector *su = (const HVX_UVector *) src;
    const HVX_Vector va = htp_splat_f32(alpha);
    for (uint32_t v = 0u; v < 4u; ++v) {
        du[v] = htp_sf_mpy(va, su[v]);
    }
}

__attribute__((noinline))
static void htp_pf_finish_blk128(
    htp_worker_stage_t *st,
    const htp_pf_exl3_params_t *p,
    uint32_t blk
) {
    HTP_ASSERT(st != NULL && p != NULL && blk < (p->rows_n / 128u));
    HTP_ASSERT(p->batch_b >= 1u && p->svh_raw != NULL);
    const uint64_t szb = (p->scale_dtype == HTP_SCALE_F16 ||
        p->scale_dtype == HTP_SCALE_BF16) ? 2ULL : 4ULL;
    const uint8_t *svh_b = p->svh_raw + (uint64_t) blk * 128ULL * szb;
    const float *yp_base = (const float *) st->buf[0];
    if (p->moe_dst == NULL) {
        for (uint32_t m = 0u; m < p->batch_b; ++m) {
            htp_finish_output_scales_hvx_range(yp_base + (uint64_t) m * 128u, 0u, 1u,
                p->scale_dtype, svh_b, p->y_out + (uint64_t) m * p->y_stride + blk * 128u);
        }
        return;
    }
    float *tmp_y = (float *) st->buf[1];
    for (uint32_t m = 0u; m < p->batch_b; ++m) {
        htp_finish_output_scales_hvx_range(yp_base + (uint64_t) m * 128u, 0u, 1u,
            p->scale_dtype, svh_b, tmp_y);
        float *dst = p->moe_dst + (uint64_t) p->moe_m[m] * p->y_stride + blk * 128u;
        if (p->y_out == p->moe_dst) {
            htp_pf_scale_store128_hvx(dst, tmp_y, p->moe_w[m]);
        } else {
            htp_pf_axpy128_hvx(dst, tmp_y, p->moe_w[m]);
        }
    }
}

void htp_pf_prep_x_q4lh_hvx(
    const float *x_in,
    const uint8_t *suh_raw,
    uint32_t cols_k,
    uint32_t scale_dtype,
    uint32_t batch_b,
    uint32_t m,
    float *x_rot_vtcm,
    htp_vec_u *x_i8_out
) {
    HTP_ASSERT(x_in != NULL && suh_raw != NULL && x_rot_vtcm != NULL && x_i8_out != NULL);
    HTP_ASSERT(m < batch_b && cols_k >= 128u && (cols_k % 128u) == 0u);
    const uint32_t sk_count = cols_k / 128u;
    htp_prepare_x_rot_scales_hvx_range(x_rot_vtcm, 0u, sk_count, scale_dtype, x_in, suh_raw);
    for (uint32_t sk = 0u; sk < sk_count; ++sk) {
        htp_vec_u *dst = x_i8_out + ((uint64_t) sk * batch_b + m) * 4u;
        htp_prepare_x_q4lh_sk_hvx(x_rot_vtcm + sk * 128u, &dst[0], &dst[1], &dst[2]);
    }
    HTP_ASSERT(sk_count >= 1u);
}

static inline void htp_pf_q4lh_acc_tok1(
    htp_vec_u *acc_slot,
    HVX_Vector a0,
    HVX_Vector a1,
    HVX_Vector sc0,
    HVX_Vector sc1,
    HVX_Vector xsc,
    uint32_t first_sk
) {
    HTP_ASSERT(acc_slot != NULL && first_sk <= 1u);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    const HVX_Vector m0 = htp_sf_mpy(Q6_Vsf_equals_Vw(a0), htp_sf_mpy(sc0, xsc));
    const HVX_Vector m1 = htp_sf_mpy(Q6_Vsf_equals_Vw(a1), htp_sf_mpy(sc1, xsc));
    acc_slot[0].v = (first_sk != 0u) ? m0 : htp_sf_add(acc_slot[0].v, m0);
    acc_slot[1].v = (first_sk != 0u) ? m1 : htp_sf_add(acc_slot[1].v, m1);
}

__attribute__((noinline))
static void htp_pf_q4lh_unpack_st_hvx(const htp_vec_u *tv, htp_vec_u *w_u8) {
    HTP_ASSERT(tv != NULL && w_u8 != NULL);
    HTP_ASSERT((((uintptr_t) tv) & 127u) == 0u && (((uintptr_t) w_u8) & 127u) == 0u);
    const HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0F);
    for (uint32_t kc = 0u; kc < 32u; ++kc) {
        const HVX_Vector p = tv[kc].v;
        w_u8[2u * kc].v = Q6_V_vand_VV(p, v_0f);
        w_u8[2u * kc + 1u].v = Q6_Vub_vlsr_VubR(p, 4);
    }
}

__attribute__((noinline))
static void htp_pf_q4lh_st_m4_hvx(
    const htp_vec_u *w_u8,
    const htp_vec_u *tv32,
    const htp_vec_u *x_i8_k,
    htp_vec_u *acc_m,
    uint32_t batch_b,
    uint32_t first_sk
) {
    HTP_ASSERT(w_u8 != NULL && tv32 != NULL && x_i8_k != NULL && acc_m != NULL);
    HTP_ASSERT((((uintptr_t) w_u8) & 127u) == 0u && (((uintptr_t) x_i8_k) & 127u) == 0u);
    HTP_ASSERT(batch_b >= 4u && first_sk <= 1u);
    const HVX_VectorPair sup = Q6_Wuw_vunpack_Vuh(tv32->v);
    const HVX_Vector sc0 = Q6_Vw_vasl_VwR(Q6_V_lo_W(sup), 16);
    const HVX_Vector sc1 = Q6_Vw_vasl_VwR(Q6_V_hi_W(sup), 16);
    for (uint32_t m0 = 0u; m0 + 4u <= batch_b; m0 += 4u) {
        const HVX_Vector vx0 = x_i8_k[(m0 + 0u) * 4u].v;
        const HVX_Vector vx1 = x_i8_k[(m0 + 1u) * 4u].v;
        const HVX_Vector vx2 = x_i8_k[(m0 + 2u) * 4u].v;
        const HVX_Vector vx3 = x_i8_k[(m0 + 3u) * 4u].v;
        HVX_Vector a00 = Q6_V_vzero(), a10 = Q6_V_vzero();
        HVX_Vector a01 = Q6_V_vzero(), a11 = Q6_V_vzero();
        HVX_Vector a02 = Q6_V_vzero(), a12 = Q6_V_vzero();
        HVX_Vector a03 = Q6_V_vzero(), a13 = Q6_V_vzero();
        for (uint32_t kc = 0u; kc < 32u; ++kc) {
            const int32_t bo = (int32_t) (kc * 4u);
            const HVX_Vector w0 = w_u8[2u * kc].v, w1 = w_u8[2u * kc + 1u].v;
            const int32_t x0 = Q6_R_vextract_VR(vx0, bo), x1 = Q6_R_vextract_VR(vx1, bo);
            const int32_t x2 = Q6_R_vextract_VR(vx2, bo), x3 = Q6_R_vextract_VR(vx3, bo);
            a00 = Q6_Vw_vrmpyacc_VwVubRb(a00, w0, x0);
            a10 = Q6_Vw_vrmpyacc_VwVubRb(a10, w1, x0);
            a01 = Q6_Vw_vrmpyacc_VwVubRb(a01, w0, x1);
            a11 = Q6_Vw_vrmpyacc_VwVubRb(a11, w1, x1);
            a02 = Q6_Vw_vrmpyacc_VwVubRb(a02, w0, x2);
            a12 = Q6_Vw_vrmpyacc_VwVubRb(a12, w1, x2);
            a03 = Q6_Vw_vrmpyacc_VwVubRb(a03, w0, x3);
            a13 = Q6_Vw_vrmpyacc_VwVubRb(a13, w1, x3);
        }
        const HVX_Vector b0 = x_i8_k[(m0 + 0u) * 4u + 2u].v;
        const HVX_Vector b1 = x_i8_k[(m0 + 1u) * 4u + 2u].v;
        const HVX_Vector b2 = x_i8_k[(m0 + 2u) * 4u + 2u].v;
        const HVX_Vector b3 = x_i8_k[(m0 + 3u) * 4u + 2u].v;
        htp_pf_q4lh_acc_tok1(acc_m + (uint64_t)(m0 + 0u) * 16u, Q6_Vw_vsub_VwVw(a00, b0),
            Q6_Vw_vsub_VwVw(a10, b0), sc0, sc1, x_i8_k[(m0 + 0u) * 4u + 1u].v, first_sk);
        htp_pf_q4lh_acc_tok1(acc_m + (uint64_t)(m0 + 1u) * 16u, Q6_Vw_vsub_VwVw(a01, b1),
            Q6_Vw_vsub_VwVw(a11, b1), sc0, sc1, x_i8_k[(m0 + 1u) * 4u + 1u].v, first_sk);
        htp_pf_q4lh_acc_tok1(acc_m + (uint64_t)(m0 + 2u) * 16u, Q6_Vw_vsub_VwVw(a02, b2),
            Q6_Vw_vsub_VwVw(a12, b2), sc0, sc1, x_i8_k[(m0 + 2u) * 4u + 1u].v, first_sk);
        htp_pf_q4lh_acc_tok1(acc_m + (uint64_t)(m0 + 3u) * 16u, Q6_Vw_vsub_VwVw(a03, b3),
            Q6_Vw_vsub_VwVw(a13, b3), sc0, sc1, x_i8_k[(m0 + 3u) * 4u + 1u].v, first_sk);
    }
}

__attribute__((noinline))
static void htp_pf_q4lh_st_m2_hvx(
    const htp_vec_u *w_u8,
    const htp_vec_u *tv32,
    const htp_vec_u *x_i8_k,
    htp_vec_u *acc_m,
    uint32_t m_off,
    uint32_t first_sk
) {
    HTP_ASSERT(w_u8 != NULL && tv32 != NULL && x_i8_k != NULL && acc_m != NULL);
    HTP_ASSERT((((uintptr_t) x_i8_k) & 127u) == 0u);
    HTP_ASSERT(m_off + 2u <= HTP_PREFILL_VTCM_M && first_sk <= 1u);
    const HVX_Vector vx0 = x_i8_k[(m_off + 0u) * 4u].v;
    const HVX_Vector vx1 = x_i8_k[(m_off + 1u) * 4u].v;
    HVX_Vector a00 = Q6_V_vzero(), a10 = Q6_V_vzero();
    HVX_Vector a01 = Q6_V_vzero(), a11 = Q6_V_vzero();
    for (uint32_t kc = 0u; kc < 32u; ++kc) {
        const int32_t bo = (int32_t) (kc * 4u);
        const HVX_Vector w0 = w_u8[2u * kc].v, w1 = w_u8[2u * kc + 1u].v;
        const int32_t x0 = Q6_R_vextract_VR(vx0, bo), x1 = Q6_R_vextract_VR(vx1, bo);
        a00 = Q6_Vw_vrmpyacc_VwVubRb(a00, w0, x0);
        a10 = Q6_Vw_vrmpyacc_VwVubRb(a10, w1, x0);
        a01 = Q6_Vw_vrmpyacc_VwVubRb(a01, w0, x1);
        a11 = Q6_Vw_vrmpyacc_VwVubRb(a11, w1, x1);
    }
    const HVX_VectorPair sup = Q6_Wuw_vunpack_Vuh(tv32->v);
    const HVX_Vector sc0 = Q6_Vw_vasl_VwR(Q6_V_lo_W(sup), 16);
    const HVX_Vector sc1 = Q6_Vw_vasl_VwR(Q6_V_hi_W(sup), 16);
    const HVX_Vector b0 = x_i8_k[(m_off + 0u) * 4u + 2u].v;
    const HVX_Vector b1 = x_i8_k[(m_off + 1u) * 4u + 2u].v;
    htp_pf_q4lh_acc_tok1(acc_m + (uint64_t) m_off * 16u, Q6_Vw_vsub_VwVw(a00, b0),
        Q6_Vw_vsub_VwVw(a10, b0), sc0, sc1, x_i8_k[m_off * 4u + 1u].v, first_sk);
    htp_pf_q4lh_acc_tok1(acc_m + (uint64_t) (m_off + 1u) * 16u, Q6_Vw_vsub_VwVw(a01, b1),
        Q6_Vw_vsub_VwVw(a11, b1), sc0, sc1, x_i8_k[(m_off + 1u) * 4u + 1u].v, first_sk);
}

__attribute__((noinline))
static void htp_pf_q4lh_st_m1_hvx(
    const htp_vec_u *tv,
    const htp_vec_u *x_i8_k,
    htp_vec_u *acc_m,
    uint32_t m_off,
    uint32_t first_sk
) {
    HTP_ASSERT(tv != NULL && x_i8_k != NULL && acc_m != NULL);
    HTP_ASSERT((((uintptr_t) x_i8_k) & 127u) == 0u);
    HTP_ASSERT(m_off < HTP_PREFILL_VTCM_M && first_sk <= 1u);
    const HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0F);
    const HVX_Vector vx0 = x_i8_k[m_off * 4u].v;
    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
    for (uint32_t kc = 0u; kc < 32u; ++kc) {
        const HVX_Vector p = tv[kc].v;
        const int32_t x0 = Q6_R_vextract_VR(vx0, (int32_t) (kc * 4u));
        a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, Q6_V_vand_VV(p, v_0f), x0);
        a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, Q6_Vub_vlsr_VubR(p, 4), x0);
    }
    const HVX_Vector b0 = x_i8_k[m_off * 4u + 2u].v;
    a0 = Q6_Vw_vsub_VwVw(a0, b0);
    a1 = Q6_Vw_vsub_VwVw(a1, b0);
    const HVX_VectorPair sup = Q6_Wuw_vunpack_Vuh(tv[32].v);
    const HVX_Vector sc0 = Q6_Vw_vasl_VwR(Q6_V_lo_W(sup), 16);
    const HVX_Vector sc1 = Q6_Vw_vasl_VwR(Q6_V_hi_W(sup), 16);
    htp_pf_q4lh_acc_tok1(acc_m + (uint64_t) m_off * 16u, a0, a1, sc0, sc1,
        x_i8_k[m_off * 4u + 1u].v, first_sk);
}

__attribute__((noinline))
static void htp_pf_q4lh_st_m2_direct_hvx(
    const htp_vec_u *tv,
    const htp_vec_u *x_i8_k,
    htp_vec_u *acc_m,
    uint32_t m_off,
    uint32_t first_sk
) {
    HTP_ASSERT(tv != NULL && x_i8_k != NULL && acc_m != NULL);
    HTP_ASSERT((((uintptr_t) tv) & 127u) == 0u && (((uintptr_t) x_i8_k) & 127u) == 0u);
    HTP_ASSERT(m_off + 2u <= HTP_PREFILL_VTCM_M && first_sk <= 1u);
    const HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0F);
    const HVX_Vector vx0 = x_i8_k[(m_off + 0u) * 4u].v;
    const HVX_Vector vx1 = x_i8_k[(m_off + 1u) * 4u].v;
    HVX_Vector a00 = Q6_V_vzero(), a10 = Q6_V_vzero();
    HVX_Vector a01 = Q6_V_vzero(), a11 = Q6_V_vzero();
    for (uint32_t kc = 0u; kc < 32u; ++kc) {
        const int32_t bo = (int32_t) (kc * 4u);
        const HVX_Vector p = tv[kc].v;
        const HVX_Vector w0 = Q6_V_vand_VV(p, v_0f), w1 = Q6_Vub_vlsr_VubR(p, 4);
        const int32_t x0 = Q6_R_vextract_VR(vx0, bo), x1 = Q6_R_vextract_VR(vx1, bo);
        a00 = Q6_Vw_vrmpyacc_VwVubRb(a00, w0, x0);
        a10 = Q6_Vw_vrmpyacc_VwVubRb(a10, w1, x0);
        a01 = Q6_Vw_vrmpyacc_VwVubRb(a01, w0, x1);
        a11 = Q6_Vw_vrmpyacc_VwVubRb(a11, w1, x1);
    }
    const HVX_VectorPair sup = Q6_Wuw_vunpack_Vuh(tv[32].v);
    const HVX_Vector sc0 = Q6_Vw_vasl_VwR(Q6_V_lo_W(sup), 16);
    const HVX_Vector sc1 = Q6_Vw_vasl_VwR(Q6_V_hi_W(sup), 16);
    const HVX_Vector b0 = x_i8_k[(m_off + 0u) * 4u + 2u].v;
    const HVX_Vector b1 = x_i8_k[(m_off + 1u) * 4u + 2u].v;
    htp_pf_q4lh_acc_tok1(acc_m + (uint64_t) (m_off + 0u) * 16u, Q6_Vw_vsub_VwVw(a00, b0),
        Q6_Vw_vsub_VwVw(a10, b0), sc0, sc1, x_i8_k[(m_off + 0u) * 4u + 1u].v, first_sk);
    htp_pf_q4lh_acc_tok1(acc_m + (uint64_t) (m_off + 1u) * 16u, Q6_Vw_vsub_VwVw(a01, b1),
        Q6_Vw_vsub_VwVw(a11, b1), sc0, sc1, x_i8_k[(m_off + 1u) * 4u + 1u].v, first_sk);
}

__attribute__((noinline))
static void htp_pf_q4lh_st_m3_direct_hvx(
    const htp_vec_u *tv,
    const htp_vec_u *x_i8_k,
    htp_vec_u *acc_m,
    uint32_t m_off,
    uint32_t first_sk
) {
    HTP_ASSERT(tv != NULL && x_i8_k != NULL && acc_m != NULL);
    HTP_ASSERT((((uintptr_t) tv) & 127u) == 0u && (((uintptr_t) x_i8_k) & 127u) == 0u);
    HTP_ASSERT(m_off + 3u <= HTP_PREFILL_VTCM_M && first_sk <= 1u);
    const HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0F);
    const HVX_Vector vx0 = x_i8_k[(m_off + 0u) * 4u].v;
    const HVX_Vector vx1 = x_i8_k[(m_off + 1u) * 4u].v;
    const HVX_Vector vx2 = x_i8_k[(m_off + 2u) * 4u].v;
    HVX_Vector a00 = Q6_V_vzero(), a10 = Q6_V_vzero();
    HVX_Vector a01 = Q6_V_vzero(), a11 = Q6_V_vzero();
    HVX_Vector a02 = Q6_V_vzero(), a12 = Q6_V_vzero();
    for (uint32_t kc = 0u; kc < 32u; ++kc) {
        const int32_t bo = (int32_t) (kc * 4u);
        const HVX_Vector p = tv[kc].v;
        const HVX_Vector w0 = Q6_V_vand_VV(p, v_0f), w1 = Q6_Vub_vlsr_VubR(p, 4);
        const int32_t x0 = Q6_R_vextract_VR(vx0, bo), x1 = Q6_R_vextract_VR(vx1, bo);
        const int32_t x2 = Q6_R_vextract_VR(vx2, bo);
        a00 = Q6_Vw_vrmpyacc_VwVubRb(a00, w0, x0);
        a10 = Q6_Vw_vrmpyacc_VwVubRb(a10, w1, x0);
        a01 = Q6_Vw_vrmpyacc_VwVubRb(a01, w0, x1);
        a11 = Q6_Vw_vrmpyacc_VwVubRb(a11, w1, x1);
        a02 = Q6_Vw_vrmpyacc_VwVubRb(a02, w0, x2);
        a12 = Q6_Vw_vrmpyacc_VwVubRb(a12, w1, x2);
    }
    const HVX_VectorPair sup = Q6_Wuw_vunpack_Vuh(tv[32].v);
    const HVX_Vector sc0 = Q6_Vw_vasl_VwR(Q6_V_lo_W(sup), 16);
    const HVX_Vector sc1 = Q6_Vw_vasl_VwR(Q6_V_hi_W(sup), 16);
    const HVX_Vector b0 = x_i8_k[(m_off + 0u) * 4u + 2u].v;
    const HVX_Vector b1 = x_i8_k[(m_off + 1u) * 4u + 2u].v;
    const HVX_Vector b2 = x_i8_k[(m_off + 2u) * 4u + 2u].v;
    htp_pf_q4lh_acc_tok1(acc_m + (uint64_t) (m_off + 0u) * 16u, Q6_Vw_vsub_VwVw(a00, b0),
        Q6_Vw_vsub_VwVw(a10, b0), sc0, sc1, x_i8_k[(m_off + 0u) * 4u + 1u].v, first_sk);
    htp_pf_q4lh_acc_tok1(acc_m + (uint64_t) (m_off + 1u) * 16u, Q6_Vw_vsub_VwVw(a01, b1),
        Q6_Vw_vsub_VwVw(a11, b1), sc0, sc1, x_i8_k[(m_off + 1u) * 4u + 1u].v, first_sk);
    htp_pf_q4lh_acc_tok1(acc_m + (uint64_t) (m_off + 2u) * 16u, Q6_Vw_vsub_VwVw(a02, b2),
        Q6_Vw_vsub_VwVw(a12, b2), sc0, sc1, x_i8_k[(m_off + 2u) * 4u + 1u].v, first_sk);
}

__attribute__((noinline))
static void htp_pf_q4lh_st_m4_direct_hvx(
    const htp_vec_u *tv,
    const htp_vec_u *x_i8_k,
    htp_vec_u *acc_m,
    uint32_t m_off,
    uint32_t first_sk
) {
    HTP_ASSERT(tv != NULL && x_i8_k != NULL && acc_m != NULL);
    HTP_ASSERT((((uintptr_t) tv) & 127u) == 0u && (((uintptr_t) x_i8_k) & 127u) == 0u);
    HTP_ASSERT(m_off + 4u <= HTP_PREFILL_VTCM_M && first_sk <= 1u);
    const HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0F);
    const HVX_Vector vx0 = x_i8_k[(m_off + 0u) * 4u].v;
    const HVX_Vector vx1 = x_i8_k[(m_off + 1u) * 4u].v;
    const HVX_Vector vx2 = x_i8_k[(m_off + 2u) * 4u].v;
    const HVX_Vector vx3 = x_i8_k[(m_off + 3u) * 4u].v;
    HVX_Vector a00 = Q6_V_vzero(), a10 = Q6_V_vzero();
    HVX_Vector a01 = Q6_V_vzero(), a11 = Q6_V_vzero();
    HVX_Vector a02 = Q6_V_vzero(), a12 = Q6_V_vzero();
    HVX_Vector a03 = Q6_V_vzero(), a13 = Q6_V_vzero();
    for (uint32_t kc = 0u; kc < 32u; ++kc) {
        const int32_t bo = (int32_t) (kc * 4u);
        const HVX_Vector p = tv[kc].v;
        const HVX_Vector w0 = Q6_V_vand_VV(p, v_0f), w1 = Q6_Vub_vlsr_VubR(p, 4);
        const int32_t x0 = Q6_R_vextract_VR(vx0, bo), x1 = Q6_R_vextract_VR(vx1, bo);
        const int32_t x2 = Q6_R_vextract_VR(vx2, bo), x3 = Q6_R_vextract_VR(vx3, bo);
        a00 = Q6_Vw_vrmpyacc_VwVubRb(a00, w0, x0);
        a10 = Q6_Vw_vrmpyacc_VwVubRb(a10, w1, x0);
        a01 = Q6_Vw_vrmpyacc_VwVubRb(a01, w0, x1);
        a11 = Q6_Vw_vrmpyacc_VwVubRb(a11, w1, x1);
        a02 = Q6_Vw_vrmpyacc_VwVubRb(a02, w0, x2);
        a12 = Q6_Vw_vrmpyacc_VwVubRb(a12, w1, x2);
        a03 = Q6_Vw_vrmpyacc_VwVubRb(a03, w0, x3);
        a13 = Q6_Vw_vrmpyacc_VwVubRb(a13, w1, x3);
    }
    const HVX_VectorPair sup = Q6_Wuw_vunpack_Vuh(tv[32].v);
    const HVX_Vector sc0 = Q6_Vw_vasl_VwR(Q6_V_lo_W(sup), 16);
    const HVX_Vector sc1 = Q6_Vw_vasl_VwR(Q6_V_hi_W(sup), 16);
    const HVX_Vector b0 = x_i8_k[(m_off + 0u) * 4u + 2u].v;
    const HVX_Vector b1 = x_i8_k[(m_off + 1u) * 4u + 2u].v;
    const HVX_Vector b2 = x_i8_k[(m_off + 2u) * 4u + 2u].v;
    const HVX_Vector b3 = x_i8_k[(m_off + 3u) * 4u + 2u].v;
    htp_pf_q4lh_acc_tok1(acc_m + (uint64_t) (m_off + 0u) * 16u, Q6_Vw_vsub_VwVw(a00, b0),
        Q6_Vw_vsub_VwVw(a10, b0), sc0, sc1, x_i8_k[(m_off + 0u) * 4u + 1u].v, first_sk);
    htp_pf_q4lh_acc_tok1(acc_m + (uint64_t) (m_off + 1u) * 16u, Q6_Vw_vsub_VwVw(a01, b1),
        Q6_Vw_vsub_VwVw(a11, b1), sc0, sc1, x_i8_k[(m_off + 1u) * 4u + 1u].v, first_sk);
    htp_pf_q4lh_acc_tok1(acc_m + (uint64_t) (m_off + 2u) * 16u, Q6_Vw_vsub_VwVw(a02, b2),
        Q6_Vw_vsub_VwVw(a12, b2), sc0, sc1, x_i8_k[(m_off + 2u) * 4u + 1u].v, first_sk);
    htp_pf_q4lh_acc_tok1(acc_m + (uint64_t) (m_off + 3u) * 16u, Q6_Vw_vsub_VwVw(a03, b3),
        Q6_Vw_vsub_VwVw(a13, b3), sc0, sc1, x_i8_k[(m_off + 3u) * 4u + 1u].v, first_sk);
}

static inline void htp_pf_q4lh_acc_reg(
    HVX_Vector *f0,
    HVX_Vector *f1,
    HVX_Vector a0,
    HVX_Vector a1,
    HVX_Vector b,
    HVX_Vector sc0,
    HVX_Vector sc1,
    HVX_Vector xsc,
    uint32_t init0
) {
    HTP_ASSERT(f0 != NULL && f1 != NULL && init0 <= 1u);
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    const HVX_Vector d0 = htp_sf_mpy(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(a0, b)),
        htp_sf_mpy(sc0, xsc));
    const HVX_Vector d1 = htp_sf_mpy(Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(a1, b)),
        htp_sf_mpy(sc1, xsc));
    *f0 = (init0 != 0u) ? d0 : htp_sf_add(*f0, d0);
    *f1 = (init0 != 0u) ? d1 : htp_sf_add(*f1, d1);
}

__attribute__((noinline))
static void htp_pf_q4lh_batch_m1_hvx(
    const htp_vec_u *tv_base,
    const htp_vec_u *x_i8_k,
    htp_vec_u *acc_m,
    uint32_t cur_n,
    uint32_t x_k_step,
    uint32_t wid_first
) {
    HTP_ASSERT(tv_base != NULL && x_i8_k != NULL && acc_m != NULL);
    HTP_ASSERT(cur_n >= 1u && cur_n <= 8u && (wid_first >> 1u) < HTP_MAX_WORKERS);
    const uint32_t wid = wid_first >> 1u, first_sk = wid_first & 1u;
    const HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0F);
    uint32_t *xl = g_q4lh_x_l1[wid][0];
    HVX_Vector f0 = (first_sk != 0u) ? Q6_V_vzero() : acc_m[0].v;
    HVX_Vector f1 = (first_sk != 0u) ? Q6_V_vzero() : acc_m[1].v;
    for (uint32_t k = 0u; k < cur_n; ++k) {
        const htp_vec_u *tv = tv_base + (uint64_t) k * 33u;
        const htp_vec_u *xk = x_i8_k + (uint64_t) k * x_k_step;
        htp_q4lh_stage_x_l1(xl, xk[0].v);
        HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
        for (uint32_t kc = 0u; kc < 32u; ++kc) {
            const HVX_Vector p = tv[kc].v;
            const int32_t x0 = (int32_t) xl[kc];
            a0 = Q6_Vw_vrmpyacc_VwVubRb(a0, Q6_V_vand_VV(p, v_0f), x0);
            a1 = Q6_Vw_vrmpyacc_VwVubRb(a1, Q6_Vub_vlsr_VubR(p, 4), x0);
        }
        const HVX_VectorPair sup = Q6_Wuw_vunpack_Vuh(tv[32].v);
        const HVX_Vector sc0 = Q6_Vw_vasl_VwR(Q6_V_lo_W(sup), 16);
        const HVX_Vector sc1 = Q6_Vw_vasl_VwR(Q6_V_hi_W(sup), 16);
        htp_pf_q4lh_acc_reg(&f0, &f1, a0, a1, xk[2].v, sc0, sc1, xk[1].v,
            (first_sk != 0u && k == 0u) ? 1u : 0u);
    }
    acc_m[0].v = f0;
    acc_m[1].v = f1;
}

__attribute__((noinline))
static void htp_pf_q4lh_batch_m2_hvx(
    const htp_vec_u *tv_base,
    const htp_vec_u *x_i8_k,
    htp_vec_u *acc_m,
    uint32_t cur_n,
    uint32_t x_k_step,
    uint32_t wid_first
) {
    HTP_ASSERT(tv_base != NULL && x_i8_k != NULL && acc_m != NULL);
    HTP_ASSERT(cur_n >= 1u && cur_n <= 8u && (wid_first >> 1u) < HTP_MAX_WORKERS);
    const uint32_t wid = wid_first >> 1u, first_sk = wid_first & 1u;
    const HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0F);
    uint32_t (*xl)[32] = g_q4lh_x_l1[wid];
    HVX_Vector f00 = (first_sk != 0u) ? Q6_V_vzero() : acc_m[0].v;
    HVX_Vector f10 = (first_sk != 0u) ? Q6_V_vzero() : acc_m[1].v;
    HVX_Vector f01 = (first_sk != 0u) ? Q6_V_vzero() : acc_m[16].v;
    HVX_Vector f11 = (first_sk != 0u) ? Q6_V_vzero() : acc_m[17].v;
    for (uint32_t k = 0u; k < cur_n; ++k) {
        const htp_vec_u *tv = tv_base + (uint64_t) k * 33u;
        const htp_vec_u *xk = x_i8_k + (uint64_t) k * x_k_step;
        htp_q4lh_stage_x_l1(xl[0], xk[0].v);
        htp_q4lh_stage_x_l1(xl[1], xk[4].v);
        HVX_Vector a00 = Q6_V_vzero(), a10 = Q6_V_vzero();
        HVX_Vector a01 = Q6_V_vzero(), a11 = Q6_V_vzero();
        for (uint32_t kc = 0u; kc < 32u; ++kc) {
            const HVX_Vector p = tv[kc].v;
            const HVX_Vector w0 = Q6_V_vand_VV(p, v_0f), w1 = Q6_Vub_vlsr_VubR(p, 4);
            const int32_t x0 = (int32_t) xl[0][kc], x1 = (int32_t) xl[1][kc];
            a00 = Q6_Vw_vrmpyacc_VwVubRb(a00, w0, x0);
            a10 = Q6_Vw_vrmpyacc_VwVubRb(a10, w1, x0);
            a01 = Q6_Vw_vrmpyacc_VwVubRb(a01, w0, x1);
            a11 = Q6_Vw_vrmpyacc_VwVubRb(a11, w1, x1);
        }
        const HVX_VectorPair sup = Q6_Wuw_vunpack_Vuh(tv[32].v);
        const HVX_Vector sc0 = Q6_Vw_vasl_VwR(Q6_V_lo_W(sup), 16);
        const HVX_Vector sc1 = Q6_Vw_vasl_VwR(Q6_V_hi_W(sup), 16);
        const uint32_t init0 = (first_sk != 0u && k == 0u) ? 1u : 0u;
        htp_pf_q4lh_acc_reg(&f00, &f10, a00, a10, xk[2].v, sc0, sc1, xk[1].v, init0);
        htp_pf_q4lh_acc_reg(&f01, &f11, a01, a11, xk[6].v, sc0, sc1, xk[5].v, init0);
    }
    acc_m[0].v = f00;
    acc_m[1].v = f10;
    acc_m[16].v = f01;
    acc_m[17].v = f11;
}

__attribute__((noinline))
static void htp_pf_q4lh_batch_m3_hvx(
    const htp_vec_u *tv_base,
    const htp_vec_u *x_i8_k,
    htp_vec_u *acc_m,
    uint32_t cur_n,
    uint32_t x_k_step,
    uint32_t wid_first
) {
    HTP_ASSERT(tv_base != NULL && x_i8_k != NULL && acc_m != NULL);
    HTP_ASSERT(cur_n >= 1u && cur_n <= 8u && (wid_first >> 1u) < HTP_MAX_WORKERS);
    const uint32_t wid = wid_first >> 1u, first_sk = wid_first & 1u;
    const HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0F);
    uint32_t (*xl)[32] = g_q4lh_x_l1[wid];
    HVX_Vector f00 = (first_sk != 0u) ? Q6_V_vzero() : acc_m[0].v;
    HVX_Vector f10 = (first_sk != 0u) ? Q6_V_vzero() : acc_m[1].v;
    HVX_Vector f01 = (first_sk != 0u) ? Q6_V_vzero() : acc_m[16].v;
    HVX_Vector f11 = (first_sk != 0u) ? Q6_V_vzero() : acc_m[17].v;
    HVX_Vector f02 = (first_sk != 0u) ? Q6_V_vzero() : acc_m[32].v;
    HVX_Vector f12 = (first_sk != 0u) ? Q6_V_vzero() : acc_m[33].v;
    for (uint32_t k = 0u; k < cur_n; ++k) {
        const htp_vec_u *tv = tv_base + (uint64_t) k * 33u;
        const htp_vec_u *xk = x_i8_k + (uint64_t) k * x_k_step;
        htp_q4lh_stage_x_l1(xl[0], xk[0].v);
        htp_q4lh_stage_x_l1(xl[1], xk[4].v);
        htp_q4lh_stage_x_l1(xl[2], xk[8].v);
        HVX_Vector a00 = Q6_V_vzero(), a10 = Q6_V_vzero();
        HVX_Vector a01 = Q6_V_vzero(), a11 = Q6_V_vzero();
        HVX_Vector a02 = Q6_V_vzero(), a12 = Q6_V_vzero();
        for (uint32_t kc = 0u; kc < 32u; ++kc) {
            const HVX_Vector p = tv[kc].v;
            const HVX_Vector w0 = Q6_V_vand_VV(p, v_0f), w1 = Q6_Vub_vlsr_VubR(p, 4);
            const int32_t x0 = (int32_t) xl[0][kc], x1 = (int32_t) xl[1][kc];
            const int32_t x2 = (int32_t) xl[2][kc];
            a00 = Q6_Vw_vrmpyacc_VwVubRb(a00, w0, x0);
            a10 = Q6_Vw_vrmpyacc_VwVubRb(a10, w1, x0);
            a01 = Q6_Vw_vrmpyacc_VwVubRb(a01, w0, x1);
            a11 = Q6_Vw_vrmpyacc_VwVubRb(a11, w1, x1);
            a02 = Q6_Vw_vrmpyacc_VwVubRb(a02, w0, x2);
            a12 = Q6_Vw_vrmpyacc_VwVubRb(a12, w1, x2);
        }
        const HVX_VectorPair sup = Q6_Wuw_vunpack_Vuh(tv[32].v);
        const HVX_Vector sc0 = Q6_Vw_vasl_VwR(Q6_V_lo_W(sup), 16);
        const HVX_Vector sc1 = Q6_Vw_vasl_VwR(Q6_V_hi_W(sup), 16);
        const uint32_t init0 = (first_sk != 0u && k == 0u) ? 1u : 0u;
        htp_pf_q4lh_acc_reg(&f00, &f10, a00, a10, xk[2].v, sc0, sc1, xk[1].v, init0);
        htp_pf_q4lh_acc_reg(&f01, &f11, a01, a11, xk[6].v, sc0, sc1, xk[5].v, init0);
        htp_pf_q4lh_acc_reg(&f02, &f12, a02, a12, xk[10].v, sc0, sc1, xk[9].v, init0);
    }
    acc_m[0].v = f00; acc_m[1].v = f10;
    acc_m[16].v = f01; acc_m[17].v = f11;
    acc_m[32].v = f02; acc_m[33].v = f12;
}

__attribute__((noinline))
static void htp_pf_q4lh_batch_m4_hvx(
    const htp_vec_u *tv_base,
    const htp_vec_u *x_i8_k,
    htp_vec_u *acc_m,
    uint32_t cur_n,
    uint32_t x_k_step,
    uint32_t wid_first
) {
    HTP_ASSERT(tv_base != NULL && x_i8_k != NULL && acc_m != NULL);
    HTP_ASSERT(cur_n >= 1u && cur_n <= 8u && (wid_first >> 1u) < HTP_MAX_WORKERS);
    const uint32_t wid = wid_first >> 1u, first_sk = wid_first & 1u;
    const HVX_Vector v_0f = Q6_V_vsplat_R(0x0F0F0F0F);
    uint32_t (*xl)[32] = g_q4lh_x_l1[wid];
    HVX_Vector f00 = (first_sk != 0u) ? Q6_V_vzero() : acc_m[0].v;
    HVX_Vector f10 = (first_sk != 0u) ? Q6_V_vzero() : acc_m[1].v;
    HVX_Vector f01 = (first_sk != 0u) ? Q6_V_vzero() : acc_m[16].v;
    HVX_Vector f11 = (first_sk != 0u) ? Q6_V_vzero() : acc_m[17].v;
    HVX_Vector f02 = (first_sk != 0u) ? Q6_V_vzero() : acc_m[32].v;
    HVX_Vector f12 = (first_sk != 0u) ? Q6_V_vzero() : acc_m[33].v;
    HVX_Vector f03 = (first_sk != 0u) ? Q6_V_vzero() : acc_m[48].v;
    HVX_Vector f13 = (first_sk != 0u) ? Q6_V_vzero() : acc_m[49].v;
    for (uint32_t k = 0u; k < cur_n; ++k) {
        const htp_vec_u *tv = tv_base + (uint64_t) k * 33u;
        const htp_vec_u *xk = x_i8_k + (uint64_t) k * x_k_step;
        htp_q4lh_stage_x_l1(xl[0], xk[0].v);
        htp_q4lh_stage_x_l1(xl[1], xk[4].v);
        htp_q4lh_stage_x_l1(xl[2], xk[8].v);
        htp_q4lh_stage_x_l1(xl[3], xk[12].v);
        HVX_Vector a00 = Q6_V_vzero(), a10 = Q6_V_vzero();
        HVX_Vector a01 = Q6_V_vzero(), a11 = Q6_V_vzero();
        HVX_Vector a02 = Q6_V_vzero(), a12 = Q6_V_vzero();
        HVX_Vector a03 = Q6_V_vzero(), a13 = Q6_V_vzero();
        for (uint32_t kc = 0u; kc < 32u; ++kc) {
            const HVX_Vector p = tv[kc].v;
            const HVX_Vector w0 = Q6_V_vand_VV(p, v_0f), w1 = Q6_Vub_vlsr_VubR(p, 4);
            const int32_t x0 = (int32_t) xl[0][kc], x1 = (int32_t) xl[1][kc];
            const int32_t x2 = (int32_t) xl[2][kc], x3 = (int32_t) xl[3][kc];
            a00 = Q6_Vw_vrmpyacc_VwVubRb(a00, w0, x0);
            a10 = Q6_Vw_vrmpyacc_VwVubRb(a10, w1, x0);
            a01 = Q6_Vw_vrmpyacc_VwVubRb(a01, w0, x1);
            a11 = Q6_Vw_vrmpyacc_VwVubRb(a11, w1, x1);
            a02 = Q6_Vw_vrmpyacc_VwVubRb(a02, w0, x2);
            a12 = Q6_Vw_vrmpyacc_VwVubRb(a12, w1, x2);
            a03 = Q6_Vw_vrmpyacc_VwVubRb(a03, w0, x3);
            a13 = Q6_Vw_vrmpyacc_VwVubRb(a13, w1, x3);
        }
        const HVX_VectorPair sup = Q6_Wuw_vunpack_Vuh(tv[32].v);
        const HVX_Vector sc0 = Q6_Vw_vasl_VwR(Q6_V_lo_W(sup), 16);
        const HVX_Vector sc1 = Q6_Vw_vasl_VwR(Q6_V_hi_W(sup), 16);
        const uint32_t init0 = (first_sk != 0u && k == 0u) ? 1u : 0u;
        htp_pf_q4lh_acc_reg(&f00, &f10, a00, a10, xk[2].v, sc0, sc1, xk[1].v, init0);
        htp_pf_q4lh_acc_reg(&f01, &f11, a01, a11, xk[6].v, sc0, sc1, xk[5].v, init0);
        htp_pf_q4lh_acc_reg(&f02, &f12, a02, a12, xk[10].v, sc0, sc1, xk[9].v, init0);
        htp_pf_q4lh_acc_reg(&f03, &f13, a03, a13, xk[14].v, sc0, sc1, xk[13].v, init0);
    }
    acc_m[0].v = f00; acc_m[1].v = f10;
    acc_m[16].v = f01; acc_m[17].v = f11;
    acc_m[32].v = f02; acc_m[33].v = f12;
    acc_m[48].v = f03; acc_m[49].v = f13;
}

static inline void htp_pf_q4lh_batch_dispatch(
    const htp_vec_u *tv_base,
    const htp_vec_u *x_i8_k,
    htp_vec_u *acc_m,
    uint32_t cur_n,
    uint32_t x_k_step,
    uint32_t batch_b,
    uint32_t wid,
    uint32_t first_sk
) {
    HTP_ASSERT(tv_base != NULL && x_i8_k != NULL && acc_m != NULL);
    HTP_ASSERT(batch_b >= 1u && batch_b <= 4u && wid < HTP_MAX_WORKERS && first_sk <= 1u);
    const uint32_t wf = (wid << 1u) | first_sk;
    if (batch_b == 1u) {
        htp_pf_q4lh_batch_m1_hvx(tv_base, x_i8_k, acc_m, cur_n, x_k_step, wf);
    } else if (batch_b == 2u) {
        htp_pf_q4lh_batch_m2_hvx(tv_base, x_i8_k, acc_m, cur_n, x_k_step, wf);
    } else if (batch_b == 3u) {
        htp_pf_q4lh_batch_m3_hvx(tv_base, x_i8_k, acc_m, cur_n, x_k_step, wf);
    } else {
        htp_pf_q4lh_batch_m4_hvx(tv_base, x_i8_k, acc_m, cur_n, x_k_step, wf);
    }
}

static void htp_pf_q4lh_st_dispatch(
    const htp_vec_u *tv,
    htp_vec_u *w_u8,
    const htp_vec_u *x_i8_k,
    htp_vec_u *acc_m,
    uint32_t batch_b,
    uint32_t first_sk
) {
    HTP_ASSERT(tv != NULL && w_u8 != NULL && x_i8_k != NULL && acc_m != NULL);
    HTP_ASSERT(batch_b >= 1u && batch_b <= HTP_PREFILL_VTCM_M && first_sk <= 1u);
    if (batch_b == 1u) { htp_pf_q4lh_st_m1_hvx(tv, x_i8_k, acc_m, 0u, first_sk); return; }
    if (batch_b == 2u) { htp_pf_q4lh_st_m2_direct_hvx(tv, x_i8_k, acc_m, 0u, first_sk); return; }
    if (batch_b == 3u) { htp_pf_q4lh_st_m3_direct_hvx(tv, x_i8_k, acc_m, 0u, first_sk); return; }
    if (batch_b == 4u) { htp_pf_q4lh_st_m4_direct_hvx(tv, x_i8_k, acc_m, 0u, first_sk); return; }
    htp_pf_q4lh_unpack_st_hvx(tv, w_u8);
    htp_pf_q4lh_st_m4_hvx(w_u8, &tv[32], x_i8_k, acc_m, batch_b, first_sk);
    const uint32_t base4 = batch_b & ~3u;
    if ((batch_b & 2u) != 0u) {
        htp_pf_q4lh_st_m2_hvx(w_u8, &tv[32], x_i8_k, acc_m, base4, first_sk);
    }
    if ((batch_b & 1u) != 0u) {
        htp_pf_q4lh_st_m1_hvx(tv, x_i8_k, acc_m, batch_b - 1u, first_sk);
    }
}

__attribute__((noinline))
static void htp_pf_q4lh_store_half_hvx(
    const htp_vec_u *acc_m,
    float *y_pre_pair,
    uint32_t half,
    uint32_t batch_b
) {
    HTP_ASSERT(acc_m != NULL && y_pre_pair != NULL);
    HTP_ASSERT(half < 2u && batch_b >= 1u && batch_b <= HTP_PREFILL_VTCM_M);
    for (uint32_t m = 0u; m < batch_b; ++m) {
        const htp_vec_u *ap = acc_m + (uint64_t) m * 16u;
        HVX_UVector *yd = (HVX_UVector *) (y_pre_pair + (uint64_t) m * 128u + half * 64u);
        yd[0] = ap[0].v;
        yd[1] = ap[1].v;
    }
}

__attribute__((noinline))
static void htp_pf_eval_sn_direct(
    htp_worker_vtcm_t *w,
    htp_pf_worker_vtcm_t *pf_v,
    const htp_bit_window_t win[256],
    const htp_pf_exl3_params_t *p,
    uint32_t worker_id,
    uint32_t sn
) {
    HTP_ASSERT(w != NULL && pf_v != NULL && p != NULL);
    HTP_ASSERT(worker_id < HTP_MAX_WORKERS && p->cols_k >= 128u);
    const uint32_t sk_count = p->cols_k / 128u;
    const uint32_t st_bytes = (uint32_t) htp_exl3_supertile_bytes(p->bits2);
    const uint32_t um = (p->use_udma != 0u && p->use_bypass != 0u) ? 2u : p->use_udma;
    uint32_t slot = 0u;
    htp_fetch_supertile_start(w, worker_id, slot,
        p->packed_tiles + ((uint64_t) sn * sk_count) * st_bytes, p->bits2, um);
    htp_fetch_supertile_wait((um != 0u) ? 1u : 0u);
    for (uint32_t sk0 = 0u, kb = 0u; sk0 < sk_count; sk0 += 8u, ++kb) {
        const uint32_t cur_n = (sk_count - sk0 >= 8u) ? 8u : (sk_count - sk0);
        for (uint32_t k = 0u; k < cur_n; ++k) {
            const uint32_t sk = sk0 + k;
            if (sk + 1u < sk_count) {
                htp_fetch_supertile_start(w, worker_id, slot ^ 1u,
                    p->packed_tiles + ((uint64_t) sn * sk_count + sk + 1u) * st_bytes,
                    p->bits2, um);
            }
            if (p->bits2 == HTP_BITS2_Q4LH) {
                htp_pf_q4lh_st_dispatch(w->tile_buf[slot], &pf_v->w_u8[0][0],
                    p->x_i8 + ((uint64_t) sk * p->x_stride) * 4u,
                    &pf_v->acc_m[0][0], p->batch_b, (sk == 0u) ? 1u : 0u);
            } else {
                htp_decode_supertile_u8_dispatch(pf_v->w_u8[k], win, w->tile_buf[slot], p->bits2);
            }
            if (sk + 1u < sk_count) {
                htp_fetch_supertile_wait((um != 0u) ? 1u : 0u);
                slot ^= 1u;
            }
        }
        if (p->bits2 != HTP_BITS2_Q4LH) {
            htp_gemm_u8_kblk_dispatch(pf_v->w_u8,
                p->x_i8 + ((uint64_t) sk0 * p->x_stride) * 4u,
                p->x_sc + (uint64_t) kb * p->x_stride, &pf_v->acc_m[0][0],
                cur_n, p->batch_b, p->x_stride, (sk0 == 0u) ? 1u : 0u, worker_id);
        }
    }
}

__attribute__((noinline))
static void htp_pf_eval_sn_chained(
    htp_vec_u *chain_buf,
    htp_pf_worker_vtcm_t *pf_v,
    const htp_bit_window_t win[256],
    const htp_pf_exl3_params_t *p,
    uint32_t worker_id,
    uint32_t sn,
    uint32_t sn_end,
    uint32_t *slot,
    uint32_t cfg_word,
    htp_prof_data_t *pf,
    uint32_t is_moe
) {
    HTP_ASSERT(chain_buf != NULL && pf_v != NULL && p != NULL && slot != NULL);
    HTP_ASSERT(worker_id < HTP_MAX_WORKERS && sn < sn_end);
    const uint32_t sk_count = p->cols_k / 128u, slot_vecs = 8u * HTP_TILE_SLOT_VECS;
    const uint32_t tile_stride = htp_is_fast_bits2(p->bits2)
        ? htp_exl3_supertile_vecs(p->bits2) : HTP_TILE_SLOT_VECS;
    const uint32_t b0 = (sk_count >= 8u) ? 8u : sk_count;
    for (uint32_t sk = 0u, kb = 0u; sk < sk_count; sk += 8u, ++kb) {
        const uint32_t cur_n = (sk_count - sk >= 8u) ? 8u : (sk_count - sk);
        if (sk + 8u < sk_count) {
            const uint32_t nn = (sk_count - (sk + 8u) >= 8u) ? 8u : (sk_count - (sk + 8u));
            htp_launch_udma_sk_batch(worker_id, *slot ^ 1u, p->packed_tiles,
                sk_count, sn, sk + 8u, nn, p->bits2, cfg_word);
        } else if (sn + 1u < sn_end) {
            htp_launch_udma_sk_batch(worker_id, *slot ^ 1u, p->packed_tiles,
                sk_count, sn + 1u, 0u, b0, p->bits2, cfg_word);
        }
        const uint64_t te0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
        if (p->bits2 == HTP_BITS2_Q4LH && p->batch_b <= 4u) {
            htp_pf_q4lh_batch_dispatch(chain_buf + (*slot) * slot_vecs,
                p->x_i8 + ((uint64_t) sk * p->x_stride) * 4u,
                &pf_v->acc_m[0][0], cur_n, p->x_stride * 4u, p->batch_b,
                worker_id, (sk == 0u) ? 1u : 0u);
        } else if (p->bits2 == HTP_BITS2_Q4LH) {
            for (uint32_t k = 0u; k < cur_n; ++k) {
                const htp_vec_u *tv = chain_buf + (*slot) * slot_vecs + k * tile_stride;
                htp_pf_q4lh_st_dispatch(tv, &pf_v->w_u8[0][0],
                    p->x_i8 + ((uint64_t) (sk + k) * p->x_stride) * 4u,
                    &pf_v->acc_m[0][0], p->batch_b, ((sk + k) == 0u) ? 1u : 0u);
            }
        } else {
            for (uint32_t k = 0u; k < cur_n; ++k) {
                const htp_vec_u *tv = chain_buf + (*slot) * slot_vecs + k * tile_stride;
                htp_decode_supertile_u8_dispatch(pf_v->w_u8[k], win, tv, p->bits2);
            }
            htp_gemm_u8_kblk_dispatch(pf_v->w_u8,
                p->x_i8 + ((uint64_t) sk * p->x_stride) * 4u,
                p->x_sc + (uint64_t) kb * p->x_stride, &pf_v->acc_m[0][0],
                cur_n, p->batch_b, p->x_stride, (sk == 0u) ? 1u : 0u, worker_id);
        }
        if (pf != NULL) {
            htp_prof_add(pf, (is_moe != 0u) ? HTP_PROF_MOE_EVAL_ST : HTP_PROF_GEMV_EVAL_ST,
                HAP_perf_get_pcycles() - te0, cur_n);
        }
        if (sk + 8u < sk_count) {
            const uint64_t tw0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
            htp_fetch_supertile_wait(1u);
            if (pf != NULL) {
                htp_prof_add(pf, (is_moe != 0u) ? HTP_PROF_MOE_UDMA_WAIT : HTP_PROF_GEMV_UDMA_WAIT,
                    HAP_perf_get_pcycles() - tw0, 1u);
            }
            *slot ^= 1u;
        }
    }
}

static inline void htp_pf_wait_st_prof(htp_prof_data_t *pf, uint32_t is_moe) {
    HTP_ASSERT(is_moe <= 1u && sizeof(htp_prof_data_t) == 1024u);
    const uint64_t tw0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    htp_fetch_supertile_wait(1u);
    if (pf != NULL && is_moe != 0u) {
        htp_prof_add(pf, HTP_PROF_MOE_UDMA_WAIT, HAP_perf_get_pcycles() - tw0, 1u);
    }
}

__attribute__((noinline))
static void htp_pf_eval_half_sk(
    htp_vtcm_workspace_t *ws,
    const htp_vec_u *tv_h,
    htp_pf_worker_vtcm_t *pf_v,
    uint32_t worker_id,
    const htp_pf_exl3_params_t *p
) {
    HTP_ASSERT(ws != NULL && tv_h != NULL && pf_v != NULL && p != NULL);
    HTP_ASSERT(worker_id < HTP_MAX_WORKERS && p->cols_k >= 128u && (p->cols_k / 128u) <= 4u);
    const uint32_t sk_count = p->cols_k / 128u;
    const uint32_t tile_stride = htp_is_fast_bits2(p->bits2)
        ? htp_exl3_supertile_vecs(p->bits2) : HTP_TILE_SLOT_VECS;
    htp_prof_data_t *pf = (worker_id == 0u) ? g_htp_prof_w0 : NULL;
    const uint64_t te0 = (pf != NULL) ? HAP_perf_get_pcycles() : 0ULL;
    if (p->bits2 == HTP_BITS2_Q4LH && p->batch_b <= 4u) {
        htp_pf_q4lh_batch_dispatch(tv_h, p->x_i8, &pf_v->acc_m[0][0], sk_count,
            p->x_stride * 4u, p->batch_b, worker_id, 1u);
    } else if (p->bits2 == HTP_BITS2_Q4LH) {
        for (uint32_t k = 0u; k < sk_count; ++k) {
            htp_pf_q4lh_st_dispatch(tv_h + k * tile_stride, &pf_v->w_u8[0][0],
                p->x_i8 + ((uint64_t) k * p->x_stride) * 4u,
                &pf_v->acc_m[0][0], p->batch_b, (k == 0u) ? 1u : 0u);
        }
    } else {
        for (uint32_t k = 0u; k < sk_count; ++k) {
            htp_decode_supertile_u8_dispatch(pf_v->w_u8[k], ws->windows_nk,
                tv_h + k * tile_stride, p->bits2);
        }
        htp_gemm_u8_kblk_dispatch(pf_v->w_u8, p->x_i8, p->x_sc, &pf_v->acc_m[0][0],
            sk_count, p->batch_b, p->x_stride, 1u, worker_id);
    }
    if (pf != NULL) {
        htp_prof_add(pf, (g_htp_prof_moe_ctx != 0u) ? HTP_PROF_MOE_EVAL_ST : HTP_PROF_GEMV_EVAL_ST,
            HAP_perf_get_pcycles() - te0, sk_count);
    }
}

__attribute__((noinline))
static void htp_pf_eval_blk_paired_chained(
    htp_vtcm_workspace_t *ws,
    htp_vec_u *chain_buf,
    htp_pf_worker_vtcm_t *pf_v,
    htp_worker_stage_t *st,
    uint32_t worker_id,
    const htp_pf_exl3_params_t *p
) {
    HTP_ASSERT(ws != NULL && chain_buf != NULL && pf_v != NULL && st != NULL && p != NULL);
    HTP_ASSERT(worker_id < HTP_MAX_WORKERS && p->blk_begin < p->blk_end);
    const uint32_t sk_count = p->cols_k / 128u, slot_vecs = 8u * HTP_TILE_SLOT_VECS;
    const uint32_t tile_stride = htp_is_fast_bits2(p->bits2)
        ? htp_exl3_supertile_vecs(p->bits2) : HTP_TILE_SLOT_VECS;
    const uint32_t cfg_word = g_chain_cache[worker_id].cfg_word;
    const uint32_t is_moe = g_htp_prof_moe_ctx;
    htp_prof_data_t *pf = (worker_id == 0u) ? g_htp_prof_w0 : NULL;
    uint32_t slot = 0u;
    for (uint32_t blk = p->blk_begin; blk < p->blk_end; ++blk) {
        if (blk + 1u < p->blk_end) {
            htp_launch_udma_sk_batch(worker_id, slot ^ 1u, p->packed_tiles, sk_count,
                (blk + 1u) * 2u, 0u, 2u * sk_count, p->bits2, cfg_word);
        }
        for (uint32_t half = 0u; half < 2u; ++half) {
            const htp_vec_u *tv_h = chain_buf + slot * slot_vecs + (half * sk_count) * tile_stride;
            htp_pf_eval_half_sk(ws, tv_h, pf_v, worker_id, p);
            if (p->bits2 == HTP_BITS2_Q4LH) {
                htp_pf_q4lh_store_half_hvx(&pf_v->acc_m[0][0], (float *) st->buf[0],
                    half, p->batch_b);
            } else {
                htp_reduce_vtcm_cols_b_hvx(&pf_v->acc_m[0][0], p->x_bias,
                    (float *) st->buf[0], half, p->batch_b);
            }
        }
        const uint64_t tf0 = (pf != NULL && is_moe != 0u) ? HAP_perf_get_pcycles() : 0ULL;
        htp_pf_finish_blk128(st, p, blk);
        if (pf != NULL && is_moe != 0u) {
            htp_prof_add(pf, HTP_PROF_GEMV_OUT_FWHT, HAP_perf_get_pcycles() - tf0, p->batch_b);
        }
        if (blk + 1u < p->blk_end) {
            htp_pf_wait_st_prof(pf, is_moe);
            slot ^= 1u;
        }
    }
}

void htp_run_pf_exl3_blocks_i8_hvx(
    htp_vtcm_workspace_t *ws,
    htp_vec_u *chain_buf,
    htp_pf_worker_vtcm_t *pf_v,
    htp_worker_stage_t *st,
    uint32_t worker_id,
    const htp_pf_exl3_params_t *p
) {
    HTP_ASSERT(ws != NULL && pf_v != NULL && st != NULL && p != NULL);
    HTP_ASSERT(worker_id < HTP_MAX_WORKERS && htp_valid_bits2(p->bits2) && p->use_udma <= 2u);
    if (p->blk_begin >= p->blk_end) { return; }
    const uint32_t sn_begin = p->blk_begin * 2u, sn_end = p->blk_end * 2u;
    const uint32_t chained = (chain_buf != NULL && p->use_udma != 0u &&
        htp_is_chained_bits2(p->bits2)) ? 1u : 0u;
    const uint32_t pre_l = (chained != 0u && p->use_udma == 2u) ? 1u : 0u;
    uint32_t slot = 0u, cfg_word = 0u;
    htp_prof_data_t *pf = (worker_id == 0u) ? g_htp_prof_w0 : NULL;
    const uint32_t is_moe = g_htp_prof_moe_ctx, sk_count = p->cols_k / 128u;
    if (chained != 0u) {
        if (pre_l == 0u && !htp_is_fast_bits2(p->bits2)) { htp_zero_chain_guards(chain_buf); }
        cfg_word = htp_init_udma_chain_templates(worker_id, chain_buf, p->bits2, p->use_bypass);
        if (pre_l == 0u) {
            const uint32_t b0 = (sk_count <= 4u && sn_begin + 1u < sn_end)
                ? (2u * sk_count) : ((sk_count >= 8u) ? 8u : sk_count);
            htp_launch_udma_sk_batch(worker_id, 0u, p->packed_tiles, sk_count,
                sn_begin, 0u, b0, p->bits2, cfg_word);
        }
        htp_pf_wait_st_prof(pf, is_moe);
        if (sk_count <= 4u) {
            htp_pf_eval_blk_paired_chained(ws, chain_buf, pf_v, st, worker_id, p);
            return;
        }
    } else {
        htp_zero_tile_guards(&ws->workers[worker_id]);
    }
    for (uint32_t blk = p->blk_begin; blk < p->blk_end; ++blk) {
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t sn = blk * 2u + half;
            if (chained != 0u) {
                htp_pf_eval_sn_chained(chain_buf, pf_v, ws->windows_nk, p, worker_id,
                    sn, sn_end, &slot, cfg_word, pf, is_moe);
            } else {
                htp_pf_eval_sn_direct(&ws->workers[worker_id], pf_v, ws->windows_nk,
                    p, worker_id, sn);
            }
            if (p->bits2 == HTP_BITS2_Q4LH) {
                htp_pf_q4lh_store_half_hvx(&pf_v->acc_m[0][0], (float *) st->buf[0],
                    half, p->batch_b);
            } else {
                htp_reduce_vtcm_cols_b_hvx(&pf_v->acc_m[0][0], p->x_bias,
                    (float *) st->buf[0], half, p->batch_b);
            }
            if (chained != 0u && sn + 1u < sn_end) {
                htp_pf_wait_st_prof(pf, is_moe);
                slot ^= 1u;
            }
        }
        const uint64_t tf0 = (pf != NULL && is_moe != 0u) ? HAP_perf_get_pcycles() : 0ULL;
        htp_pf_finish_blk128(st, p, blk);
        if (pf != NULL && is_moe != 0u) {
            htp_prof_add(pf, HTP_PROF_GEMV_OUT_FWHT, HAP_perf_get_pcycles() - tf0, p->batch_b);
        }
    }
}
