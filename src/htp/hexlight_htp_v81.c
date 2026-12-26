// Hexagon v81 HVX micro-kernel implementation for hexlight EXL3 (mul1) + H_128.

#include <AEEStdErr.h>
#include <HAP_compute_res.h>
#include <HAP_perf.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <qurt.h>
#include <qurt_hvx.h>
#include <stdint.h>
#include <string.h>

#include "hexlight_htp.h"

#define HTP_MAX_K 4096u
#define HTP_MAX_N 4096u
#define HTP_MAX_SLOTS 16u
#define HTP_EXL3_MUL1_CONST 0x83DCD12Du
#define HTP_EXL3_C_MUL1 0.00676727294921875f
#define HTP_EXL3_D_MUL1 -10.3828125f
#define HTP_EXL3_INV_SQRT128 0.08838834764831845f
#define HTP_EXL3_FRAC_MASK 0xAAAAu

#define HTP_ASSERT(cond) \
    do { \
        if (!(cond)) { \
            __builtin_trap(); \
        } \
    } while (0)

struct htp_slot {
    uint32_t in_use;
};

struct htp_bit_window {
    uint8_t word0;
    uint8_t word1;
    uint8_t bit_offset;
    uint8_t dst_idx;
};

typedef union {
    HVX_Vector v;
    uint32_t w[32];
    float f[32];
} __attribute__((aligned(128))) htp_vec_u;

static struct htp_slot g_slots[HTP_MAX_SLOTS];
static struct htp_bit_window g_windows[256];
static float g_x_rot[HTP_MAX_K];
static float g_y_pre[HTP_MAX_N];
static htp_vec_u g_tile_vecs[64];
static htp_vec_u g_x_kvecs[16];

static int htp_valid_bits2(uint32_t bits2) {
    return bits2 == 4u || bits2 == 5u || bits2 == 6u || bits2 == 7u ||
           bits2 == 8u || bits2 == 10u || bits2 == 12u || bits2 == 14u ||
           bits2 == 16u;
}

static HVX_Vector htp_splat_f32(float val) {
    union {
        float f;
        uint32_t u;
    } cvt;
    cvt.f = val;
    HTP_ASSERT(sizeof(cvt.f) == sizeof(cvt.u));
    HTP_ASSERT(sizeof(HVX_Vector) == 128u);
    return Q6_V_vsplat_R((int32_t) cvt.u);
}

static void htp_build_bit_windows(uint32_t bits2) {
    HTP_ASSERT(htp_valid_bits2(bits2));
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
    if ((bits2 & 1u) == 0u) {
        const uint32_t k = bits2 / 2u;
        for (uint32_t j = 0u; j < 256u; ++j) {
            ends[j] = (j + 1u) * k;
        }
    } else {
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
    const int32_t nbits = (int32_t) (128u * bits2);
    const uint32_t nwords = 4u * bits2;
    for (uint32_t j = 0u; j < 256u; ++j) {
        int32_t start = (int32_t) ends[j] - 16;
        if (start < 0) {
            start += nbits;
        }
        g_windows[j].word0 = (uint8_t) (((uint32_t) start) >> 5u);
        g_windows[j].word1 = (g_windows[j].word0 + 1u == nwords)
            ? 0u : (uint8_t) (g_windows[j].word0 + 1u);
        g_windows[j].bit_offset = (uint8_t) (((uint32_t) start) & 31u);
        g_windows[j].dst_idx = perm[j];
    }
    HTP_ASSERT(idx == 256u);
}

static void htp_fwht128_inplace(float *vec) {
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

static void htp_prepare_x_kvecs(uint32_t sk) {
    HTP_ASSERT(sk * 128u < HTP_MAX_K);
    HTP_ASSERT((sk + 1u) * 128u <= HTP_MAX_K);
    const float *xs = g_x_rot + sk * 128u;
    for (uint32_t kk = 0u; kk < 16u; ++kk) {
        for (uint32_t kt = 0u; kt < 8u; ++kt) {
            const float v = xs[kt * 16u + kk];
            g_x_kvecs[kk].f[kt * 4u + 0u] = v;
            g_x_kvecs[kk].f[kt * 4u + 1u] = v;
            g_x_kvecs[kk].f[kt * 4u + 2u] = v;
            g_x_kvecs[kk].f[kt * 4u + 3u] = v;
        }
    }
}

static void htp_eval_supertile_hvx(
    const uint8_t *st_ptr,
    uint32_t bits2,
    uint32_t apply_spoil,
    HVX_Vector acc[16]
) {
    HTP_ASSERT(st_ptr != NULL);
    HTP_ASSERT(htp_valid_bits2(bits2));
    const uint32_t st_bytes = 512u * bits2;
    memcpy(g_tile_vecs, st_ptr, st_bytes);
    if (apply_spoil != 0u) {
        g_tile_vecs[0].w[0] ^= apply_spoil;
    }
    const HVX_Vector v_mul1 = Q6_V_vsplat_R((int32_t) HTP_EXL3_MUL1_CONST);
    const HVX_Vector v_1024 = Q6_V_vsplat_R(1024);
    const HVX_Vector v_c = htp_splat_f32(HTP_EXL3_C_MUL1);
    const HVX_Vector v_d = htp_splat_f32(HTP_EXL3_D_MUL1);
    for (uint32_t j = 0u; j < 256u; ++j) {
        const struct htp_bit_window b = g_windows[j];
        const HVX_Vector w0 = g_tile_vecs[b.word0].v;
        const HVX_Vector w1 = g_tile_vecs[b.word1].v;
        HVX_Vector st = w0;
        if (b.bit_offset < 16u) {
            st = Q6_Vuw_vlsr_VuwR(w0, (int32_t) (16u - b.bit_offset));
        } else if (b.bit_offset > 16u) {
            const HVX_Vector lo = Q6_Vw_vasl_VwR(w0, (int32_t) (b.bit_offset - 16u));
            const HVX_Vector hi = Q6_Vuw_vlsr_VuwR(w1, (int32_t) (48u - b.bit_offset));
            st = Q6_V_vor_VV(lo, hi);
        }
        const HVX_Vector h = Q6_Vw_vmpyie_VwVuh(v_mul1, st);
        const HVX_Vector bsum = Q6_Vuw_vrmpy_VubRub(h, 0x01010101);
        const HVX_Vector vf = Q6_Vsf_vadd_VsfVsf(
            Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vadd_VwVw(bsum, v_1024)), v_c),
            v_d
        );
        const uint32_t kk = ((uint32_t) b.dst_idx) >> 4u;
        const uint32_t nn = ((uint32_t) b.dst_idx) & 15u;
        acc[nn] = Q6_Vsf_vadd_VsfVsf(acc[nn], Q6_Vsf_vmpy_VsfVsf(vf, g_x_kvecs[kk].v));
    }
}

static void htp_reduce_supertile_cols(uint32_t sn, const HVX_Vector acc[16]) {
    HTP_ASSERT((sn + 1u) * 64u <= HTP_MAX_N);
    HTP_ASSERT(acc != NULL);
    htp_vec_u u;
    for (uint32_t nn = 0u; nn < 16u; ++nn) {
        u.v = acc[nn];
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            float sum = 0.0f;
            for (uint32_t kt = 0u; kt < 8u; ++kt) {
                sum += u.f[kt * 4u + nt];
            }
            g_y_pre[sn * 64u + nt * 16u + nn] = sum;
        }
    }
}

AEEResult hexlight_htp_open(const char *uri, remote_handle64 *h) {
    (void) uri;
    if (h == NULL) {
        return AEE_EBADPARM;
    }
    for (uint32_t i = 0u; i < HTP_MAX_SLOTS; ++i) {
        if (g_slots[i].in_use == 0u) {
            g_slots[i].in_use = 1u;
            *h = (remote_handle64) (uintptr_t) (&g_slots[i]);
            HTP_ASSERT(*h != 0);
            return AEE_SUCCESS;
        }
    }
    return AEE_ENOMEMORY;
}

AEEResult hexlight_htp_close(remote_handle64 h) {
    struct htp_slot *slot = (struct htp_slot *) (uintptr_t) h;
    if (slot == NULL || slot < g_slots || slot >= g_slots + HTP_MAX_SLOTS) {
        return AEE_EBADPARM;
    }
    HTP_ASSERT(slot >= g_slots);
    slot->in_use = 0u;
    return AEE_SUCCESS;
}

AEEResult hexlight_htp_query_hw(
    remote_handle64 h,
    uint32_t *n_threads,
    uint32_t *n_hvx,
    uint32_t *n_hmx,
    uint64_t *vtcm_bytes
) {
    (void) h;
    if (n_threads == NULL || n_hvx == NULL || n_hmx == NULL || vtcm_bytes == NULL) {
        return AEE_EBADPARM;
    }
    qurt_sysenv_max_hthreads_t hw_threads;
    qurt_sysenv_get_max_hw_threads(&hw_threads);
    const uint32_t hw_nhvx = ((uint32_t) qurt_hvx_get_units() >> 8u) & 0xFFu;
    unsigned int vtcm_size = 8u * 1024u * 1024u;
    unsigned int vtcm_avail = 0u;
    compute_res_vtcm_page_t total_layout;
    compute_res_vtcm_page_t avail_layout;
    (void) HAP_compute_res_query_VTCM(0, &vtcm_size, &total_layout, &vtcm_avail, &avail_layout);
    *n_threads = (uint32_t) hw_threads.max_hthreads;
    *n_hvx = hw_nhvx;
    *n_hmx = 1u;
    *vtcm_bytes = (uint64_t) vtcm_size;
    HTP_ASSERT(*n_hvx > 0u);
    HTP_ASSERT(*vtcm_bytes > 0u);
    return AEE_SUCCESS;
}

static AEEResult htp_validate_spike_args(
    uint32_t rows_n,
    uint32_t cols_k,
    uint32_t bits2,
    int packed_tilesLen,
    int x_inLen,
    int suhLen,
    int svhLen,
    int y_outLen
) {
    if (!htp_valid_bits2(bits2)) {
        return AEE_EBADPARM;
    }
    if (rows_n == 0u || rows_n > HTP_MAX_N || (rows_n % 64u) != 0u) {
        return AEE_EBADPARM;
    }
    if (cols_k == 0u || cols_k > HTP_MAX_K || (cols_k % 128u) != 0u) {
        return AEE_EBADPARM;
    }
    const uint32_t need_bytes = (cols_k / 128u) * (rows_n / 64u) * (512u * bits2);
    if ((uint32_t) packed_tilesLen != need_bytes || (uint32_t) x_inLen != cols_k ||
        (uint32_t) suhLen != cols_k || (uint32_t) svhLen != rows_n ||
        (uint32_t) y_outLen != rows_n) {
        return AEE_EBADPARM;
    }
    HTP_ASSERT(need_bytes > 0u);
    return AEE_SUCCESS;
}

static void htp_finish_output(
    uint32_t rows_n,
    const float *svh,
    float *y_out
) {
    HTP_ASSERT(rows_n > 0u && rows_n <= HTP_MAX_N);
    HTP_ASSERT(svh != NULL);
    HTP_ASSERT(y_out != NULL);
    if ((rows_n % 128u) == 0u) {
        for (uint32_t base = 0u; base < rows_n; base += 128u) {
            htp_fwht128_inplace(g_y_pre + base);
        }
    }
    for (uint32_t n = 0u; n < rows_n; ++n) {
        y_out[n] = g_y_pre[n] * svh[n];
    }
}

AEEResult hexlight_htp_exl3_gemv_spike(
    remote_handle64 h,
    uint32_t rows_n,
    uint32_t cols_k,
    uint32_t bits2,
    uint32_t spoil_mask,
    const uint8_t *packed_tiles,
    int packed_tilesLen,
    const float *x_in,
    int x_inLen,
    const float *suh,
    int suhLen,
    const float *svh,
    int svhLen,
    float *y_out,
    int y_outLen,
    uint64_t *dsp_cycles
) {
    (void) h;
    if (packed_tiles == NULL || x_in == NULL || suh == NULL ||
        svh == NULL || y_out == NULL || dsp_cycles == NULL) {
        return AEE_EBADPARM;
    }
    const AEEResult valid = htp_validate_spike_args(
        rows_n, cols_k, bits2, packed_tilesLen, x_inLen, suhLen, svhLen, y_outLen
    );
    if (valid != AEE_SUCCESS) {
        return valid;
    }
    if (qurt_hvx_lock(QURT_HVX_MODE_128B) != QURT_EOK) {
        return AEE_EFAILED;
    }
    const uint64_t c0 = HAP_perf_get_pcycles();
    for (uint32_t base = 0u; base < cols_k; base += 128u) {
        for (uint32_t k = 0u; k < 128u; ++k) {
            g_x_rot[base + k] = x_in[base + k] * suh[base + k];
        }
        htp_fwht128_inplace(g_x_rot + base);
    }
    htp_build_bit_windows(bits2);
    const uint32_t sk_count = cols_k / 128u;
    const uint32_t sn_count = rows_n / 64u;
    const uint32_t st_bytes = 512u * bits2;
    for (uint32_t sn = 0u; sn < sn_count; ++sn) {
        HVX_Vector acc[16];
        for (uint32_t nn = 0u; nn < 16u; ++nn) {
            acc[nn] = Q6_V_vzero();
        }
        for (uint32_t sk = 0u; sk < sk_count; ++sk) {
            htp_prepare_x_kvecs(sk);
            const uint32_t idx = sk * sn_count + sn;
            const uint32_t spoil = (sk == 0u && sn == 0u) ? spoil_mask : 0u;
            htp_eval_supertile_hvx(packed_tiles + idx * st_bytes, bits2, spoil, acc);
        }
        htp_reduce_supertile_cols(sn, acc);
    }
    htp_finish_output(rows_n, svh, y_out);
    *dsp_cycles = HAP_perf_get_pcycles() - c0;
    (void) qurt_hvx_unlock();
    return AEE_SUCCESS;
}
