// Standalone Hexagon v81 ISA simulator verification for HVX INT8, FP32, HMX FP16, and UDMA.

#include <hexagon_sim_timer.h>
#include <hexagon_standalone.h>
#include <hvx_hexagon_protos.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "htp_v81_internal.h"
#include "htp_math_pure.h"

#define SIM_N 128u
#define SIM_K 256u
#define SIM_M 32u

static struct htp_vtcm_workspace g_sim_ws;
__attribute__((aligned(128))) static uint32_t g_htp_tiles[8192];
__attribute__((aligned(128))) static float g_suh[SIM_K];
__attribute__((aligned(128))) static float g_svh[SIM_N];
__attribute__((aligned(128))) static float g_x_mat[SIM_M * SIM_K];
__attribute__((aligned(128))) static float g_y_act[SIM_M * SIM_N];
__attribute__((aligned(128))) static float g_y_ref[SIM_M * SIM_N];
__attribute__((aligned(128))) static uint16_t g_hmx_act[SIM_K * SIM_N];
__attribute__((aligned(128))) static uint16_t g_hmx_ref[SIM_K * SIM_N];

static uint64_t sim_rng_u64(uint64_t *state) {
    HTP_ASSERT(state != NULL);
    uint64_t x = *state;
    x ^= x >> 12u;
    x ^= x << 25u;
    x ^= x >> 27u;
    *state = x;
    HTP_ASSERT(x != 0ULL);
    return x * 0x2545F4914F6CDD1DULL;
}

static float sim_rng_f32(uint64_t *state) {
    HTP_ASSERT(state != NULL);
    const uint32_t u = (uint32_t) (sim_rng_u64(state) >> 41u);
    const float out = ((float) u * (1.0f / 4194304.0f)) - 1.0f;
    HTP_ASSERT(out >= -1.0f && out <= 1.0f);
    return out;
}

static void sim_fill_case(uint32_t bits2) {
    HTP_ASSERT(htp_valid_bits2(bits2));
    uint64_t rng = 0x51A10000ULL + bits2;
    const uint32_t tot_words = (SIM_K / 128u) * (SIM_N / 64u) * 4u * bits2 * 32u;
    for (uint32_t i = 0u; i < tot_words; ++i) {
        g_htp_tiles[i] = (uint32_t) (sim_rng_u64(&rng) >> 32u);
    }
    for (uint32_t k = 0u; k < SIM_K; ++k) {
        g_suh[k] = 0.5f + 0.4f * sim_rng_f32(&rng);
    }
    for (uint32_t n = 0u; n < SIM_N; ++n) {
        g_svh[n] = 0.04f + 0.02f * sim_rng_f32(&rng);
    }
    for (uint32_t i = 0u; i < SIM_M * SIM_K; ++i) {
        g_x_mat[i] = sim_rng_f32(&rng);
    }
    HTP_ASSERT(tot_words > 0u);
}

static double sim_nmse(const float *ref, const float *act, uint32_t count) {
    HTP_ASSERT(ref != NULL && act != NULL && count > 0u);
    float err_sq = 0.0f;
    float ref_sq = 0.0f;
    for (uint32_t i = 0u; i < count; ++i) {
        const float d = act[i] - ref[i];
        err_sq += d * d;
        ref_sq += ref[i] * ref[i];
    }
    HTP_ASSERT(ref_sq >= 0.0f);
    return (ref_sq > 1e-18f) ? (double) (err_sq / ref_sq) : (double) err_sq;
}

static float sim_extract_elem_f32(
    const uint32_t *st,
    uint32_t lane,
    htp_bit_window_t b
) {
    HTP_ASSERT(st != NULL && lane < 32u);
    const uint32_t lo = (b.w_lo < 64u) ? (st[(uint32_t) b.w_lo * 32u + lane] << b.sh_l) : 0u;
    const uint32_t hi = st[(uint32_t) b.w_hi * 32u + lane] >> b.sh_r;
    const uint32_t state = (lo | hi) & 0xFFFFu;
    const uint32_t h = state * HTP_EXL3_MUL1_CONST;
    const uint32_t bsum = (h & 255u) + ((h >> 8u) & 255u) +
        ((h >> 16u) & 255u) + ((h >> 24u) & 255u);
    HTP_ASSERT(bsum <= 1020u);
    return (float) (1024u + bsum) * HTP_EXL3_C_MUL1 + HTP_EXL3_D_MUL1;
}

static void sim_fwht128_f32(float vec[128]) {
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
    HTP_ASSERT(vec[0] == vec[0]);
}

static void sim_ref_gemm(uint32_t bits2, uint32_t batch_m) {
    HTP_ASSERT(htp_valid_bits2(bits2) && batch_m > 0u && batch_m <= SIM_M);
    struct htp_bit_window wnk[256];
    htp_build_bit_windows_nk(bits2, wnk);
    static float x_rot[SIM_M * SIM_K];
    static float y_pre[SIM_M * SIM_N];
    memset(y_pre, 0, sizeof(y_pre));
    for (uint32_t m = 0u; m < batch_m; ++m) {
        for (uint32_t base = 0u; base < SIM_K; base += 128u) {
            for (uint32_t k = 0u; k < 128u; ++k) {
                x_rot[m * SIM_K + base + k] = g_x_mat[m * SIM_K + base + k] * g_suh[base + k];
            }
            sim_fwht128_f32(x_rot + m * SIM_K + base);
        }
    }
    const uint32_t st_words = 4u * bits2 * 32u;
    const uint32_t sk_cnt = SIM_K / 128u;
    const uint32_t sn_cnt = SIM_N / 64u;
    for (uint32_t sn = 0u; sn < sn_cnt; ++sn) {
        for (uint32_t sk = 0u; sk < sk_cnt; ++sk) {
            const uint32_t *st = g_htp_tiles + (sn * sk_cnt + sk) * st_words;
            for (uint32_t lane = 0u; lane < 32u; ++lane) {
                const uint32_t k0 = sk * 128u + (lane >> 2u) * 16u;
                const uint32_t n0 = sn * 64u + (lane & 3u) * 16u;
                for (uint32_t nn = 0u; nn < 16u; ++nn) {
                    for (uint32_t kk = 0u; kk < 16u; ++kk) {
                        const float wf = sim_extract_elem_f32(st, lane, wnk[nn * 16u + kk]);
                        const float wd = htp_f16_to_f32(htp_f32_to_f16_rtne(wf));
                        for (uint32_t m = 0u; m < batch_m; ++m) {
                            y_pre[m * SIM_N + n0 + nn] += wd * x_rot[m * SIM_K + k0 + kk];
                        }
                    }
                }
            }
        }
    }
    for (uint32_t m = 0u; m < batch_m; ++m) {
        sim_fwht128_f32(y_pre + m * SIM_N);
        for (uint32_t n = 0u; n < SIM_N; ++n) {
            g_y_ref[m * SIM_N + n] = y_pre[m * SIM_N + n] * g_svh[n];
        }
    }
}

static void sim_ref_dequant_hmx(uint32_t bits2) {
    HTP_ASSERT(htp_valid_bits2(bits2));
    struct htp_bit_window wnk[256];
    htp_build_bit_windows_nk(bits2, wnk);
    const uint32_t st_words = 4u * bits2 * 32u;
    const uint32_t sk_cnt = SIM_K / 128u;
    const uint32_t sn_cnt = SIM_N / 64u;
    const uint32_t tn32_cnt = SIM_N / 32u;
    for (uint32_t sk = 0u; sk < sk_cnt; ++sk) {
        for (uint32_t sn = 0u; sn < sn_cnt; ++sn) {
            const uint32_t *st = g_htp_tiles + (sn * sk_cnt + sk) * st_words;
            for (uint32_t kt = 0u; kt < 8u; ++kt) {
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    const uint32_t lane = kt * 4u + nt;
                    const uint64_t tidx =
                        (uint64_t) (sk * 4u + (kt >> 1u)) * tn32_cnt + (sn * 2u + (nt >> 1u));
                    uint16_t *dst = g_hmx_ref + tidx * 1024u;
                    const uint32_t k_base = (kt & 1u) * 8u;
                    const uint32_t n_base = (nt & 1u) * 16u;
                    for (uint32_t nn = 0u; nn < 16u; ++nn) {
                        for (uint32_t kp = 0u; kp < 8u; ++kp) {
                            const uint32_t widx = nn * 16u + 2u * kp;
                            const float ve = sim_extract_elem_f32(st, lane, wnk[widx]);
                            const float vo = sim_extract_elem_f32(st, lane, wnk[widx + 1u]);
                            const uint32_t off = (k_base + kp) * 64u + (n_base + nn) * 2u;
                            dst[off + 0u] = htp_f32_to_f16_rtne(ve);
                            dst[off + 1u] = htp_f32_to_f16_rtne(vo);
                        }
                    }
                }
            }
        }
    }
    HTP_ASSERT(tn32_cnt == 4u);
}

static int sim_check_gemv(uint32_t bits2, uint32_t use_udma) {
    HTP_ASSERT(htp_valid_bits2(bits2) && use_udma <= 1u);
    sim_fill_case(bits2);
    sim_ref_gemm(bits2, 1u);
    htp_build_bit_windows_nk(bits2, g_sim_ws.windows_nk);
    htp_prepare_x_rot_scales(
        &g_sim_ws, SIM_K, HTP_SCALE_F32, g_x_mat, (const uint8_t *) g_suh
    );

    const uint64_t c0 = hexagon_sim_read_pcycles();
    htp_run_sn_range_f32_hvx(
        &g_sim_ws, 0u, (const uint8_t *) g_htp_tiles, SIM_N, SIM_K, bits2, 0u, use_udma, 0u, 2u
    );
    const uint64_t cyc_f32 = hexagon_sim_read_pcycles() - c0;
    htp_finish_output_scales(
        g_sim_ws.y_pre, SIM_N, HTP_SCALE_F32, (const uint8_t *) g_svh, g_y_act
    );
    const double nmse_f32 = sim_nmse(g_y_ref, g_y_act, SIM_N);

    const uint64_t c1 = hexagon_sim_read_pcycles();
    htp_run_sn_range_i8_hvx(
        &g_sim_ws, 0u, (const uint8_t *) g_htp_tiles, SIM_N, SIM_K, bits2, 0u, use_udma, 0u, 2u
    );
    const uint64_t cyc_i8 = hexagon_sim_read_pcycles() - c1;
    htp_finish_output_scales(
        g_sim_ws.y_pre, SIM_N, HTP_SCALE_F32, (const uint8_t *) g_svh, g_y_act
    );
    const double nmse_i8 = sim_nmse(g_y_ref, g_y_act, SIM_N);

    htp_run_sn_range_i8_hvx(
        &g_sim_ws, 0u, (const uint8_t *) g_htp_tiles, SIM_N, SIM_K, bits2, 0xFFFFFFFFu,
        use_udma, 0u, 2u
    );
    htp_finish_output_scales(
        g_sim_ws.y_pre, SIM_N, HTP_SCALE_F32, (const uint8_t *) g_svh, g_y_act
    );
    const double nmse_spoil = sim_nmse(g_y_ref, g_y_act, SIM_N);

    const int ok = (nmse_f32 <= 1e-5) && (nmse_i8 <= 5e-4) && (nmse_spoil > 5e-4);
    printf("V81_SIM_FP32 bits2=%u udma=%u nmse=%.6e pcycles=%llu status=%s\n",
        (unsigned) bits2, (unsigned) use_udma, nmse_f32, (unsigned long long) cyc_f32,
        (nmse_f32 <= 1e-5) ? "PASS" : "FAIL");
    printf("V81_SIM_INT8_VRMPY bits2=%u udma=%u nmse=%.6e spoil=%.6e pcycles=%llu status=%s\n",
        (unsigned) bits2, (unsigned) use_udma, nmse_i8, nmse_spoil, (unsigned long long) cyc_i8,
        ((nmse_i8 <= 5e-4) && (nmse_spoil > 5e-4)) ? "PASS" : "FAIL");
    HTP_ASSERT(cyc_f32 > 0ULL && cyc_i8 > 0ULL);
    return ok;
}

static void sim_ref_prefill_spot(float *out_rows) {
    HTP_ASSERT(out_rows != NULL);
    const uint32_t rows[4] = {0u, 10u, 21u, 31u};
    const uint32_t tn32_cnt = SIM_N / 32u;
    const uint32_t tk32_cnt = SIM_K / 32u;
    for (uint32_t r = 0u; r < 4u; ++r) {
        const uint32_t m = rows[r];
        float x_rot[SIM_K];
        for (uint32_t base = 0u; base < SIM_K; base += 128u) {
            for (uint32_t k = 0u; k < 128u; ++k) {
                x_rot[base + k] = g_x_mat[m * SIM_K + base + k] * g_suh[base + k];
            }
            sim_fwht128_f32(x_rot + base);
        }
        float y_pre[SIM_N];
        memset(y_pre, 0, sizeof(y_pre));
        for (uint32_t tk = 0u; tk < tk32_cnt; ++tk) {
            for (uint32_t tn = 0u; tn < tn32_cnt; ++tn) {
                const uint16_t *tile = g_hmx_ref + (tk * tn32_cnt + tn) * 1024u;
                for (uint32_t kl = 0u; kl < 32u; ++kl) {
                    const float xv = x_rot[tk * 32u + kl];
                    const uint32_t row_off = (kl >> 1u) * 64u + (kl & 1u);
                    for (uint32_t nl = 0u; nl < 32u; ++nl) {
                        y_pre[tn * 32u + nl] +=
                            htp_f16_to_f32(tile[row_off + nl * 2u]) * xv;
                    }
                }
            }
        }
        sim_fwht128_f32(y_pre);
        for (uint32_t n = 0u; n < SIM_N; ++n) {
            out_rows[r * SIM_N + n] = y_pre[n] * g_svh[n];
        }
    }
    HTP_ASSERT(rows[3] == SIM_M - 1u);
}

static int sim_check_hmx(uint32_t bits2, uint32_t use_udma) {
    HTP_ASSERT(htp_valid_bits2(bits2) && use_udma <= 1u);
    sim_fill_case(bits2);
    sim_ref_dequant_hmx(bits2);
    static float ref_spot[4u * SIM_N];
    static float act_spot[4u * SIM_N];
    const uint32_t rows[4] = {0u, 10u, 21u, 31u};
    sim_ref_prefill_spot(ref_spot);
    htp_build_bit_windows_nk(bits2, g_sim_ws.windows_nk);
    const uint64_t c0 = hexagon_sim_read_pcycles();
    htp_run_sn_range_dequant_fp16_hvx(
        &g_sim_ws, 0u, (const uint8_t *) g_htp_tiles, SIM_N, SIM_K, bits2, 0u, use_udma,
        0u, 2u, g_hmx_act
    );
    const uint64_t cyc_dq = hexagon_sim_read_pcycles() - c0;
    uint32_t max_ulp = 0u;
    float sq_err = 0.0f;
    float sq_ref = 0.0f;
    for (uint32_t i = 0u; i < SIM_K * SIM_N; ++i) {
        const uint32_t d = (g_hmx_act[i] > g_hmx_ref[i])
            ? (g_hmx_act[i] - g_hmx_ref[i]) : (g_hmx_ref[i] - g_hmx_act[i]);
        if (d > max_ulp) {
            max_ulp = d;
        }
        const float va = htp_f16_to_f32(g_hmx_act[i]);
        const float vr = htp_f16_to_f32(g_hmx_ref[i]);
        const float diff = va - vr;
        sq_err += diff * diff;
        sq_ref += vr * vr;
    }
    const double dq_nmse = (sq_ref > 1e-18f) ? (double) (sq_err / sq_ref) : (double) sq_err;

    htp_prepare_prefill_x_f16(&g_sim_ws, SIM_K, HTP_SCALE_F32, g_x_mat, (const uint8_t *) g_suh);
    const uint64_t c1 = hexagon_sim_read_pcycles();
    htp_run_sn_range_prefill_fp16_hvx(
        &g_sim_ws, 0u, (const uint8_t *) g_htp_tiles, SIM_N, SIM_K, bits2, 0u, use_udma,
        0u, 2u, g_y_act
    );
    const uint64_t cyc_pf = hexagon_sim_read_pcycles() - c1;
    htp_finish_prefill_output_scales(
        g_y_act, SIM_N, HTP_SCALE_F32, (const uint8_t *) g_svh, g_y_act
    );
    for (uint32_t r = 0u; r < 4u; ++r) {
        memcpy(act_spot + r * SIM_N, g_y_act + rows[r] * SIM_N, SIM_N * sizeof(float));
    }
    const double pf_nmse = sim_nmse(ref_spot, act_spot, 4u * SIM_N);
    const int dq_ok = (max_ulp <= 1u) && (dq_nmse <= 1e-6);
    const int pf_ok = (pf_nmse <= 5e-4);
    printf("V81_SIM_HMX_DEQUANT bits2=%u elems=%u max_ulp=%u nmse=%.6e pcycles=%llu status=%s\n",
        (unsigned) bits2, (unsigned) (SIM_K * SIM_N), (unsigned) max_ulp, dq_nmse,
        (unsigned long long) cyc_dq, dq_ok ? "PASS" : "FAIL");
    printf("V81_SIM_HMX_PREFILL m=%u bits2=%u nmse=%.6e pcycles=%llu status=%s\n",
        (unsigned) SIM_M, (unsigned) bits2, pf_nmse, (unsigned long long) cyc_pf,
        pf_ok ? "PASS" : "FAIL");
    HTP_ASSERT(cyc_dq > 0ULL && cyc_pf > 0ULL);
    return dq_ok && pf_ok;
}

static int sim_check_udma(uint32_t bits2) {
    HTP_ASSERT(htp_valid_bits2(bits2));
    sim_fill_case(bits2);
    sim_ref_gemm(bits2, 1u);
    htp_build_bit_windows_nk(bits2, g_sim_ws.windows_nk);
    htp_prepare_x_rot_scales(
        &g_sim_ws, SIM_K, HTP_SCALE_F32, g_x_mat, (const uint8_t *) g_suh
    );
    const uint64_t c0 = hexagon_sim_read_pcycles();
    htp_run_sn_range_f32_hvx(
        &g_sim_ws, 0u, (const uint8_t *) g_htp_tiles, SIM_N, SIM_K, bits2, 0u, 1u, 0u, 2u
    );
    const uint64_t cyc_f32 = hexagon_sim_read_pcycles() - c0;
    htp_finish_output_scales(
        g_sim_ws.y_pre, SIM_N, HTP_SCALE_F32, (const uint8_t *) g_svh, g_y_act
    );
    const double nmse_f32 = sim_nmse(g_y_ref, g_y_act, SIM_N);
    const uint64_t c1 = hexagon_sim_read_pcycles();
    htp_run_sn_range_i8_hvx(
        &g_sim_ws, 0u, (const uint8_t *) g_htp_tiles, SIM_N, SIM_K, bits2, 0u, 1u, 0u, 2u
    );
    const uint64_t cyc_i8 = hexagon_sim_read_pcycles() - c1;
    htp_finish_output_scales(
        g_sim_ws.y_pre, SIM_N, HTP_SCALE_F32, (const uint8_t *) g_svh, g_y_act
    );
    const double nmse_i8 = sim_nmse(g_y_ref, g_y_act, SIM_N);
    const int ok = (nmse_f32 <= 1e-5) && (nmse_i8 <= 5e-4);
    printf("V81_SIM_UDMA bits2=%u nmse_f32=%.6e nmse_i8=%.6e pcycles_f32=%llu pcycles_i8=%llu "
        "status=%s\n", (unsigned) bits2, nmse_f32, nmse_i8, (unsigned long long) cyc_f32,
        (unsigned long long) cyc_i8, ok ? "PASS" : "FAIL");
    HTP_ASSERT(cyc_f32 > 0ULL && cyc_i8 > 0ULL);
    return ok;
}

static int sim_check_pf_exl3_i8(uint32_t batch_b, uint32_t bits2, uint32_t use_udma) {
    HTP_ASSERT(htp_valid_bits2(bits2) && use_udma <= 1u && batch_b >= 1u && batch_b <= 16u);
    static htp_pf_worker_vtcm_t sim_pf_vtcm;
    static htp_worker_stage_t sim_stage;
    static htp_vec_u sim_xi8[(SIM_K / 128u) * 16u * 4u];
    static htp_vec_u sim_xsc[16u];
    static htp_vec_u sim_xbias[16u];
    sim_fill_case(bits2);
    sim_ref_gemm(bits2, batch_b);
    htp_build_bit_windows_nk(bits2, g_sim_ws.windows_nk);
    for (uint32_t m = 0u; m < batch_b; ++m) {
        htp_pf_prep_x_i8_kblk_hvx(g_x_mat + m * SIM_K, (const uint8_t *) g_suh, SIM_K,
            HTP_SCALE_F32, batch_b, m, (float *) sim_stage.buf[0],
            g_sim_ws.workers[0].tmp_buf, sim_xi8, sim_xsc, sim_xbias);
    }
    const htp_pf_exl3_params_t p = {
        (const uint8_t *) g_htp_tiles, (const uint8_t *) g_svh, sim_xi8, sim_xsc, sim_xbias,
        g_y_act, NULL, NULL, NULL, SIM_N, SIM_K, bits2, HTP_SCALE_F32,
        batch_b, batch_b, SIM_N, 0u, SIM_N / 128u, use_udma, 0u
    };
    const uint64_t c0 = hexagon_sim_read_pcycles();
    htp_run_pf_exl3_blocks_i8_hvx(&g_sim_ws, NULL, &sim_pf_vtcm, &sim_stage, 0u, &p);
    const uint64_t cyc = hexagon_sim_read_pcycles() - c0;
    const double nmse = sim_nmse(g_y_ref, g_y_act, batch_b * SIM_N);
    htp_prepare_x_rot_scales(&g_sim_ws, SIM_K, HTP_SCALE_F32, g_x_mat, (const uint8_t *) g_suh);
    static float y_m1[SIM_N];
    htp_run_sn_range_i8_hvx(&g_sim_ws, 0u, (const uint8_t *) g_htp_tiles,
        SIM_N, SIM_K, bits2, 0u, use_udma, 0u, SIM_N / 64u);
    htp_finish_output_scales(g_sim_ws.y_pre, SIM_N, HTP_SCALE_F32, (const uint8_t *) g_svh, y_m1);
    const double nmse_m1 = sim_nmse(y_m1, g_y_act, SIM_N);
    const int ok = (nmse <= 5e-4) && (nmse_m1 <= 5e-4);
    printf("V81_SIM_PF_EXL3_I8 b=%u bits2=%u udma=%u nmse=%.6e m1_diff=%.6e pcycles=%llu "
        "status=%s\n", (unsigned) batch_b, (unsigned) bits2, (unsigned) use_udma,
        nmse, nmse_m1, (unsigned long long) cyc, ok ? "PASS" : "FAIL");
    return ok;
}

static inline uint16_t sim_f32_to_bf16_rtne(float v) {
    HTP_ASSERT(sizeof(v) == 4u && sizeof(uint32_t) == 4u);
    HTP_ASSERT(v == v);
    uint32_t u = 0u;
    memcpy(&u, &v, 4u);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

static inline float sim_bf16_to_f32(uint16_t h) {
    HTP_ASSERT(sizeof(h) == 2u && sizeof(float) == 4u);
    HTP_ASSERT(sizeof(uint32_t) == 4u);
    const uint32_t u = (uint32_t) h << 16u;
    float f = 0.0f;
    memcpy(&f, &u, 4u);
    return f;
}

static int sim_check_q4s_and_hmx_prims(void) {
    htp_vec_u vp, vx, vs, vo, vo2;
    const int8_t xv[4] = {-50, 120, -127, 45};
    const int32_t xr = (int32_t) (((uint32_t) (uint8_t) xv[3] << 24u) |
        ((uint32_t) (uint8_t) xv[2] << 16u) | ((uint32_t) (uint8_t) xv[1] << 8u) |
        (uint32_t) (uint8_t) xv[0]);
    for (uint32_t r = 0u; r < 32u; ++r) {
        for (uint32_t t = 0u; t < 4u; ++t) {
            const uint8_t q0 = (uint8_t) ((r + t) & 15u);
            const uint8_t q1 = (uint8_t) ((31u - r + t) & 15u);
            vp.b[r * 4u + t] = (int8_t) (uint8_t) ((q1 << 4u) | q0);
            vx.b[r * 4u + t] = xv[t];
        }
        vs.f[r] = 0.25f * (float) (r + 1u);
    }
    const HVX_Vector lo = Q6_V_vand_VV(vp.v, Q6_V_vsplat_R(0x0F0F0F0F));
    const HVX_Vector hi = Q6_Vub_vlsr_VubR(vp.v, 4);
    vo.v = Q6_Vw_vrmpyacc_VwVubRb(Q6_V_vzero(), lo, xr);
    vo2.v = Q6_Vw_vrmpyacc_VwVubRb(Q6_V_vzero(), hi, xr);
    int ok = 1;
    for (uint32_t r = 0u; r < 32u; ++r) {
        int32_t e0 = 0, e1 = 0;
        for (uint32_t t = 0u; t < 4u; ++t) {
            e0 += (int32_t) ((r + t) & 15u) * (int32_t) xv[t];
            e1 += (int32_t) ((31u - r + t) & 15u) * (int32_t) xv[t];
        }
        if (vo.w[r] != e0 || vo2.w[r] != e1) { ok = 0; }
    }
    const HVX_Vector w_sub = Q6_Vb_vsub_VbVb(lo, Q6_V_vsplat_R(0x08080808));
    const HVX_VectorPair up = Q6_Wh_vunpack_Vb(w_sub);
    const HVX_VectorPair dl = Q6_W_vdeal_VVR(Q6_V_hi_W(up), Q6_V_lo_W(up), -4);
    const HVX_Vector sc_qp = Q6_Vqf32_vmpy_VsfVsf(vs.v, Q6_V_vsplat_R(0x3F800000));
    const HVX_Vector sc_hf = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(sc_qp, sc_qp));
    vo.v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_lo_W(dl)), sc_hf));
    vo2.v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_equals_Vh(Q6_V_hi_W(dl)), sc_hf));
    for (uint32_t r = 0u; r < 32u; ++r) {
        for (uint32_t t = 0u; t < 4u; ++t) {
            const float ref = vs.f[r] * (float) ((int32_t) ((r + t) & 15u) - 8);
            const uint16_t hh = (t < 2u) ? vo.h[r * 2u + t] : vo2.h[r * 2u + (t - 2u)];
            const float got = htp_f16_to_f32(hh);
            if (got != ref) {
                printf("HMX_W_DIFF r=%u t=%u got=%f ref=%f\n", (unsigned) r, (unsigned) t,
                    (double) got, (double) ref);
                ok = 0;
            }
        }
    }
    for (uint32_t c = 0u; c < 32u; ++c) {
        vo.h[2u * c] = htp_f32_to_f16_rtne((float) (c + 1u));
        vo.h[2u * c + 1u] = htp_f32_to_f16_rtne((float) (100u + c));
        vs.h[2u * c] = 0x4000u;
        vs.h[2u * c + 1u] = 0x3800u;
    }
    const HVX_VectorPair op = Q6_Wqf32_vmpy_VhfVhf(vo.v, vs.v);
    vo.v = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(op));
    vo2.v = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(op));
    for (uint32_t c = 0u; c < 32u; ++c) {
        if (vo.f[c] != 2.0f * (float) (c + 1u) ||
            vo2.f[c] != 0.5f * (float) (100u + c)) {
            printf("HMX_PRIM_DIFF c=%u lo=%f hi=%f\n", (unsigned) c,
                (double) vo.f[c], (double) vo2.f[c]);
            ok = 0;
        }
    }
    HTP_ASSERT(sizeof(vp) == 128u && sizeof(vo) == 128u);
    printf("V81_SIM_Q4S_HMX_PRIMS status=%s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static void sim_fill_q4lh_case(uint32_t batch_m) {
    HTP_ASSERT(batch_m >= 1u && batch_m <= SIM_M);
    HTP_ASSERT((SIM_N % 64u) == 0u && (SIM_K % 128u) == 0u);
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (uint32_t k = 0u; k < SIM_K; ++k) { g_suh[k] = 0.75f + 0.5f * sim_rng_f32(&rng); }
    for (uint32_t n = 0u; n < SIM_N; ++n) { g_svh[n] = 0.75f + 0.5f * sim_rng_f32(&rng); }
    for (uint32_t m = 0u; m < batch_m; ++m) {
        for (uint32_t k = 0u; k < SIM_K; ++k) { g_x_mat[m * SIM_K + k] = sim_rng_f32(&rng); }
    }
    static float w_q[SIM_N * SIM_K];
    uint8_t *out_st = (uint8_t *) g_htp_tiles;
    const uint32_t sk_cnt = SIM_K / 128u, sn_cnt = SIM_N / 64u;
    for (uint32_t sn = 0u; sn < sn_cnt; ++sn) {
        for (uint32_t sk = 0u; sk < sk_cnt; ++sk) {
            uint8_t *st = out_st + (sn * sk_cnt + sk) * 4224u;
            uint8_t qidx[64][128];
            uint16_t *sc = (uint16_t *) (st + 4096u);
            for (uint32_t r = 0u; r < 64u; ++r) {
                const uint16_t sb = sim_f32_to_bf16_rtne(0.01f * (1.0f + 0.5f * sim_rng_f32(&rng)));
                sc[r] = sb;
                const float sd = sim_bf16_to_f32(sb);
                for (uint32_t c = 0u; c < 128u; ++c) {
                    const uint8_t ix = (uint8_t) (sim_rng_u64(&rng) & 15u);
                    qidx[r][c] = ix;
                    w_q[(sn * 64u + r) * SIM_K + (sk * 128u + c)] = sd * ((float) ix - 8.0f);
                }
            }
            for (uint32_t kc = 0u; kc < 32u; ++kc) {
                for (uint32_t r = 0u; r < 32u; ++r) {
                    for (uint32_t t = 0u; t < 4u; ++t) {
                        const uint8_t lo = qidx[r][kc * 4u + t];
                        const uint8_t hi = qidx[r + 32u][kc * 4u + t];
                        st[kc * 128u + r * 4u + t] = (uint8_t) ((hi << 4u) | lo);
                    }
                }
            }
        }
    }
    for (uint32_t m = 0u; m < batch_m; ++m) {
        float x_rot[SIM_K], yp[SIM_N];
        for (uint32_t sk = 0u; sk < sk_cnt; ++sk) {
            for (uint32_t k = 0u; k < 128u; ++k) {
                x_rot[sk * 128u + k] = g_x_mat[m * SIM_K + sk * 128u + k] * g_suh[sk * 128u + k];
            }
            sim_fwht128_f32(x_rot + sk * 128u);
        }
        for (uint32_t n = 0u; n < SIM_N; ++n) {
            float s = 0.0f;
            for (uint32_t k = 0u; k < SIM_K; ++k) { s += w_q[n * SIM_K + k] * x_rot[k]; }
            yp[n] = s;
        }
        sim_fwht128_f32(yp);
        for (uint32_t n = 0u; n < SIM_N; ++n) { g_y_ref[m * SIM_N + n] = yp[n] * g_svh[n]; }
    }
    HTP_ASSERT(sk_cnt * sn_cnt == 4u);
}

static int sim_check_q4lh_gemv(uint32_t use_udma) {
    HTP_ASSERT(use_udma <= 1u && htp_valid_bits2(HTP_BITS2_Q4LH));
    HTP_ASSERT(htp_exl3_supertile_bytes(HTP_BITS2_Q4LH) == 4224ULL);
    static htp_vec_u sim_cb[2u * 8u * HTP_TILE_SLOT_VECS];
    sim_fill_q4lh_case(1u);
    htp_prepare_x_rot_scales(&g_sim_ws, SIM_K, HTP_SCALE_F32, g_x_mat, (const uint8_t *) g_suh);
    const uint64_t c0 = hexagon_sim_read_pcycles();
    if (use_udma != 0u) {
        htp_run_sn_range_gemv_chained(&g_sim_ws, sim_cb, 0u, (const uint8_t *) g_htp_tiles,
            SIM_N, SIM_K, HTP_BITS2_Q4LH, 0u, 1u, 0u, 1u, 0u, SIM_N / 64u, 0u, SIM_N / 64u);
    } else {
        htp_run_sn_range_i8_hvx(&g_sim_ws, 0u, (const uint8_t *) g_htp_tiles,
            SIM_N, SIM_K, HTP_BITS2_Q4LH, 0u, 0u, 0u, SIM_N / 64u);
    }
    const uint64_t cyc = hexagon_sim_read_pcycles() - c0;
    htp_finish_output_scales(
        g_sim_ws.y_pre, SIM_N, HTP_SCALE_F32, (const uint8_t *) g_svh, g_y_act
    );
    const double nmse = sim_nmse(g_y_ref, g_y_act, SIM_N);
    const int ok = (nmse <= 1e-3);
    HTP_ASSERT(htp_exl3_supertile_vecs(HTP_BITS2_Q4LH) == 33u);
    printf("V81_SIM_Q4LH_GEMV udma=%u nmse=%.6e pcycles=%llu status=%s\n",
        (unsigned) use_udma, nmse, (unsigned long long) cyc, ok ? "PASS" : "FAIL");
    return ok;
}

static int sim_check_pf_q4lh(uint32_t batch_b, uint32_t use_udma) {
    HTP_ASSERT(use_udma <= 1u && batch_b >= 1u && batch_b <= 16u);
    HTP_ASSERT(htp_valid_bits2(HTP_BITS2_Q4LH));
    static htp_pf_worker_vtcm_t sim_pf_vtcm;
    static htp_worker_stage_t sim_stage;
    static htp_vec_u sim_xi8[(SIM_K / 128u) * 16u * 4u];
    static htp_vec_u sim_xsc[16u], sim_xbias[16u];
    static htp_vec_u sim_cb[2u * 8u * HTP_TILE_SLOT_VECS];
    sim_fill_q4lh_case(batch_b);
    for (uint32_t m = 0u; m < batch_b; ++m) {
        htp_pf_prep_x_q4lh_hvx(g_x_mat + m * SIM_K, (const uint8_t *) g_suh, SIM_K,
            HTP_SCALE_F32, batch_b, m, (float *) sim_stage.buf[0], sim_xi8);
    }
    const htp_pf_exl3_params_t p = {
        (const uint8_t *) g_htp_tiles, (const uint8_t *) g_svh, sim_xi8, sim_xsc, sim_xbias,
        g_y_act, NULL, NULL, NULL, SIM_N, SIM_K, HTP_BITS2_Q4LH, HTP_SCALE_F32,
        batch_b, batch_b, SIM_N, 0u, SIM_N / 128u, use_udma, 0u
    };
    const uint64_t c0 = hexagon_sim_read_pcycles();
    htp_run_pf_exl3_blocks_i8_hvx(&g_sim_ws, (use_udma != 0u) ? sim_cb : NULL,
        &sim_pf_vtcm, &sim_stage, 0u, &p);
    const uint64_t cyc = hexagon_sim_read_pcycles() - c0;
    const double nmse = sim_nmse(g_y_ref, g_y_act, batch_b * SIM_N);
    htp_prepare_x_rot_scales(&g_sim_ws, SIM_K, HTP_SCALE_F32, g_x_mat, (const uint8_t *) g_suh);
    static float y_m1[SIM_N];
    htp_run_sn_range_i8_hvx(&g_sim_ws, 0u, (const uint8_t *) g_htp_tiles,
        SIM_N, SIM_K, HTP_BITS2_Q4LH, 0u, use_udma, 0u, SIM_N / 64u);
    htp_finish_output_scales(g_sim_ws.y_pre, SIM_N, HTP_SCALE_F32, (const uint8_t *) g_svh, y_m1);
    const double nmse_m1 = sim_nmse(y_m1, g_y_act, SIM_N);
    const int ok = (nmse <= 1e-3) && (nmse_m1 <= 5e-4);
    HTP_ASSERT(htp_is_chained_bits2(HTP_BITS2_Q4LH));
    printf("V81_SIM_PF_Q4LH b=%u udma=%u nmse=%.6e m1_diff=%.6e pcycles=%llu status=%s\n",
        (unsigned) batch_b, (unsigned) use_udma, nmse, nmse_m1,
        (unsigned long long) cyc, ok ? "PASS" : "FAIL");
    return ok;
}

static int sim_check_i8w_4tiles(void) {
    static __attribute__((aligned(128))) int8_t i8_128[27u * 128u];
    static __attribute__((aligned(2048))) uint16_t w4_fast[4u * 1024u], w4_ref[4u * 1024u];
    static __attribute__((aligned(128))) htp_vec_u sim_scr32[32], sim_scr80[80];
    for (uint32_t n = 0u; n < 27u; ++n) {
        for (uint32_t k = 0u; k < 128u; ++k) {
            i8_128[n * 128u + k] = (int8_t) (((int32_t) ((n * 17u + k * 5u) % 251u)) - 125);
        }
    }
    for (uint32_t t = 0u; t < 4u; ++t) {
        htp_hmx_pack_i8_w_tile_hvx(i8_128, 128u, 27u, t * 32u, sim_scr32, w4_ref + t * 1024u);
    }
    htp_hmx_pack_i8_w_4tiles_hvx(i8_128, 128u, 27u, 0u, sim_scr80, w4_fast);
    HTP_ASSERT(sizeof(w4_fast) == sizeof(w4_ref) && sizeof(sim_scr80) == 80u * 128u);
    return memcmp(w4_fast, w4_ref, sizeof(w4_ref)) == 0;
}

static int sim_check_hmx_pack_aw_tiles(void) {
    static __attribute__((aligned(2048))) uint16_t a_tiles[1024u];
    static __attribute__((aligned(2048))) uint16_t w_tiles[2u * 1024u];
    static __attribute__((aligned(128))) float x_src[29u * 64u];
    static __attribute__((aligned(128))) uint16_t f16_w[27u * 64u];
    static __attribute__((aligned(128))) int8_t i8_w[27u * 64u];
    static float inv_sc[29];
    sim_fill_q4lh_case(29u);
    for (uint32_t m = 0u; m < 29u; ++m) {
        float amax = 1e-12f;
        for (uint32_t k = 0u; k < 64u; ++k) {
            const float v = g_x_mat[m * SIM_K + k];
            x_src[m * 64u + k] = v;
            if ((v < 0.0f ? -v : v) > amax) { amax = (v < 0.0f ? -v : v); }
        }
        inv_sc[m] = 4.0f / amax;
    }
    htp_hmx_pack_a_f32_tile_hvx(x_src, 64u, 29u, inv_sc, 0u, a_tiles);
    int ok_a = 1;
    for (uint32_t r = 0u; r < 32u; ++r) {
        for (uint32_t k = 0u; k < 32u; ++k) {
            const float ref = (r < 29u) ? (x_src[r * 64u + k] * inv_sc[r]) : 0.0f;
            const float got = htp_f16_to_f32(a_tiles[(r >> 1u) * 64u + k * 2u + (r & 1u)]);
            const float df = got - ref;
            if (df * df > 1e-4f * (ref * ref + 1e-6f)) { ok_a = 0; }
        }
    }
    for (uint32_t n = 0u; n < 27u; ++n) {
        for (uint32_t k = 0u; k < 64u; ++k) {
            const int32_t iv = ((int32_t) ((n * 13u + k * 7u) % 251u)) - 125;
            i8_w[n * 64u + k] = (int8_t) iv;
            f16_w[n * 64u + k] = htp_f32_to_f16_rtne(0.125f * (float) iv);
        }
    }
    static __attribute__((aligned(128))) htp_vec_u sim_scr32[32];
    htp_hmx_pack_f16_w_tile_hvx(f16_w, 64u, 27u, 32u, sim_scr32, w_tiles);
    htp_hmx_pack_i8_w_tile_hvx(i8_w, 64u, 27u, 32u, sim_scr32, w_tiles + 1024u);
    int ok_f16w = 1, ok_i8w = 1;
    for (uint32_t n = 0u; n < 32u; ++n) {
        for (uint32_t k = 0u; k < 32u; ++k) {
            const float ref = (n < 27u) ? htp_f16_to_f32(f16_w[n * 64u + 32u + k]) : 0.0f;
            const uint32_t wi = (k >> 1u) * 64u + n * 2u + (k & 1u);
            if (htp_f16_to_f32(w_tiles[wi]) != ref) { ok_f16w = 0; }
            if (htp_f16_to_f32(w_tiles[1024u + wi]) != ref) { ok_i8w = 0; }
        }
    }
    HTP_ASSERT(sizeof(a_tiles) == 2048u && sizeof(w_tiles) == 4096u);
    const int ok_i8w4 = sim_check_i8w_4tiles();
    printf("V81_SIM_HMX_PACK_AW a=%d f16w=%d i8w=%d i8w4=%d status=%s\n",
        ok_a, ok_f16w, ok_i8w, ok_i8w4, (ok_a && ok_f16w && ok_i8w && ok_i8w4) ? "PASS" : "FAIL");
    return ok_a && ok_f16w && ok_i8w && ok_i8w4;
}

static void sim_sw_hmx_mxfp16(const uint16_t *at, const uint16_t *wt, uint16_t *ot) {
    HTP_ASSERT(at != NULL && wt != NULL && ot != NULL);
    HTP_ASSERT(sizeof(uint16_t) == 2u);
    float af[32][32], wf[32][32];
    for (uint32_t r = 0u; r < 32u; ++r) {
        for (uint32_t k = 0u; k < 32u; ++k) {
            af[r][k] = htp_f16_to_f32(at[(r >> 1u) * 64u + k * 2u + (r & 1u)]);
        }
    }
    for (uint32_t k = 0u; k < 32u; ++k) {
        for (uint32_t c = 0u; c < 32u; ++c) {
            wf[c][k] = htp_f16_to_f32(wt[(k >> 1u) * 64u + c * 2u + (k & 1u)]);
        }
    }
    for (uint32_t r = 0u; r < 32u; ++r) {
        for (uint32_t c = 0u; c < 32u; ++c) {
            const uint32_t oi = (r >> 1u) * 64u + c * 2u + (r & 1u);
            float acc = htp_f16_to_f32(ot[oi]);
            for (uint32_t k = 0u; k < 32u; ++k) { acc += af[r][k] * wf[c][k]; }
            ot[oi] = htp_f32_to_f16_rtne(acc);
        }
    }
}

static int sim_check_hmx_q4s_e2e(void) {
    static __attribute__((aligned(2048))) uint16_t a_tiles[2u * 1024u];
    static __attribute__((aligned(2048))) uint16_t w_tiles[8u * 1024u];
    static __attribute__((aligned(2048))) uint16_t o_tiles[1024u];
    static __attribute__((aligned(128))) float y_pre[32u * 32u];
    static __attribute__((aligned(128))) float x_rot[29u * 128u];
    static float inv_sc[29], eff_sc[29];
    sim_fill_q4lh_case(29u);
    for (uint32_t m = 0u; m < 29u; ++m) {
        htp_prepare_x_rot_scales_hvx_range(x_rot + m * 128u, 0u, 1u, HTP_SCALE_F32,
            g_x_mat + m * SIM_K, (const uint8_t *) g_suh);
        float amax = 1e-12f;
        for (uint32_t k = 0u; k < 128u; ++k) {
            const float v = x_rot[m * 128u + k];
            if ((v < 0.0f ? -v : v) > amax) { amax = (v < 0.0f ? -v : v); }
        }
        inv_sc[m] = 4.0f / amax;
        eff_sc[m] = amax * 0.25f * 0.125f;
    }
    const htp_vec_u *st0 = (const htp_vec_u *) g_htp_tiles;
    htp_hmx_dequant_q4s_st_hvx(st0, w_tiles, w_tiles + 4096u);
    for (uint32_t kc = 0u; kc < 2u; ++kc) {
        htp_hmx_pack_a_f32_tile_hvx(x_rot, 128u, 29u, inv_sc, kc * 64u, a_tiles);
        htp_hmx_pack_a_f32_tile_hvx(x_rot, 128u, 29u, inv_sc, kc * 64u + 32u, a_tiles + 1024u);
        memset(o_tiles, 0, sizeof(o_tiles));
        sim_sw_hmx_mxfp16(a_tiles, w_tiles + kc * 2048u, o_tiles);
        sim_sw_hmx_mxfp16(a_tiles + 1024u, w_tiles + (kc * 2u + 1u) * 1024u, o_tiles);
        htp_hmx_uncrouton_o_acc_hvx(o_tiles, eff_sc, 29u, (kc == 0u) ? 1u : 0u, y_pre);
    }
    const uint16_t *sc_bf = (const uint16_t *) &st0[32];
    const uint8_t *raw_q = (const uint8_t *) g_htp_tiles;
    double se = 0.0, sr = 0.0;
    for (uint32_t m = 0u; m < 29u; ++m) {
        for (uint32_t n = 0u; n < 32u; ++n) {
            float ref = 0.0f;
            const float ws = sim_bf16_to_f32(sc_bf[n]);
            for (uint32_t c = 0u; c < 128u; ++c) {
                const uint8_t b = raw_q[(c >> 2u) * 128u + n * 4u + (c & 3u)];
                ref += ws * ((float) (b & 15u) - 8.0f) * x_rot[m * 128u + c];
            }
            const double d = (double) y_pre[m * 32u + n] - (double) ref;
            se += d * d;
            sr += (double) ref * (double) ref;
        }
    }
    const double nmse_e2e = se / (sr + 1e-18);
    const int ok = (nmse_e2e < 5e-4);
    HTP_ASSERT(sizeof(x_rot) == 29u * 128u * 4u);
    printf("V81_SIM_HMX_Q4S_E2E nmse=%.6e status=%s\n", nmse_e2e, ok ? "PASS" : "FAIL");
    return ok;
}

static void sim_hmx_burst_sw(
    const uint16_t *a,
    const uint16_t *w,
    uint16_t *o,
    const uint16_t *sc_one,
    uint32_t nt
) {
    HTP_ASSERT(a != NULL && w != NULL && o != NULL && sc_one != NULL && nt >= 1u && nt <= 32u);
    HTP_ASSERT(sc_one[0] == 0x3C00u);
    memset(o, 0, 2048u);
    for (uint32_t k = 0u; k < nt; ++k) {
        sim_sw_hmx_mxfp16(a + (uint64_t) k * 1024u, w + (uint64_t) k * 1024u, o);
    }
}

static int sim_check_gdn_wy_chunk(void) {
    enum { B = 67u, KH = 1u, VH = 2u, HD = 128u, PS = 6u * HD, AB_S = 2u * VH };
    static htp_gdn_wy_ws_t sim_wy_ws;
    static htp_worker_stage_t sim_st;
    static __attribute__((aligned(128))) float proj[B * PS], ab[B * AB_S], onorm[HD];
    static __attribute__((aligned(128))) float alog[VH], dtb[VH];
    static __attribute__((aligned(128))) float s_ref[VH * HD * HD], s_act[VH * HD * HD];
    static __attribute__((aligned(128))) float out_ref[B * VH * HD], out_act[B * VH * HD];
    static __attribute__((aligned(2048))) uint16_t sc_one[1024];
    sc_one[0] = 0x3C00u;
    uint64_t rng = 0x6D4001u;
    for (uint32_t i = 0u; i < B * PS; ++i) { proj[i] = sim_rng_f32(&rng); }
    for (uint32_t i = 0u; i < B * AB_S; ++i) { ab[i] = 0.5f * sim_rng_f32(&rng); }
    for (uint32_t d = 0u; d < HD; ++d) { onorm[d] = 0.8f + 0.3f * sim_rng_f32(&rng); }
    for (uint32_t h = 0u; h < VH; ++h) {
        alog[h] = (h == 0u) ? -1.5f : -3.0f;
        dtb[h] = (h == 0u) ? -1.2f : -0.5f;
    }
    for (uint32_t i = 0u; i < VH * HD * HD; ++i) {
        const float sv = 0.05f * sim_rng_f32(&rng);
        s_ref[i] = sv;
        s_act[i] = sv;
    }
    const htp_gdn_b_args_t aref = {
        proj, ab, onorm, alog, dtb, s_ref, out_ref, PS, AB_S, VH * HD, B,
        KH, VH, HD, 1e-6f, 0u, VH, 0u, 0u, 1u
    };
    htp_op_gdn_vh_range_b_hvx(0u, &sim_st, &aref);
    const htp_gdn_b_args_t aact = {
        proj, ab, onorm, alog, dtb, s_act, out_act, PS, AB_S, VH * HD, B,
        KH, VH, HD, 1e-6f, 0u, VH, 0u, 0u, 1u
    };
    const uint64_t cyc0 = hexagon_sim_read_pcycles();
    for (uint32_t h = 0u; h < VH; ++h) {
        const uint32_t kh = h / (VH / KH);
        memcpy(&sim_wy_ws.s_f32[0][0], s_act + (uint64_t) h * HD * HD, HD * HD * 4u);
        htp_hmx_gdn_wy_init_s_amax_hvx(&sim_wy_ws);
        for (uint32_t c0 = 0u; c0 < B; c0 += 32u) {
            const uint32_t t_cnt = (B - c0 < 32u) ? (B - c0) : 32u;
            float *qkvz = (float *) &sim_st.buf[0][0];
            for (uint32_t t = 0u; t < t_cnt; ++t) {
                const float *pm = proj + (uint64_t) (c0 + t) * PS;
                memcpy(qkvz + 0u + t * HD, pm + kh * HD, HD * 4u);
                memcpy(qkvz + 4096u + t * HD, pm + KH * HD + kh * HD, HD * 4u);
                memcpy(qkvz + 8192u + t * HD, pm + 2u * KH * HD + h * HD, HD * 4u);
                memcpy(qkvz + 12288u + t * HD, pm + (2u * KH + VH + h) * HD, HD * 4u);
            }
            htp_hmx_gdn_wy_chunk_core(&sim_wy_ws, &aact, qkvz, c0, t_cnt, h,
                sc_one, sim_hmx_burst_sw);
            for (uint32_t t = 0u; t < t_cnt; ++t) {
                memcpy(out_act + (uint64_t) (c0 + t) * (VH * HD) + h * HD,
                    &sim_wy_ws.qs_f32[t][0], HD * 4u);
            }
        }
        memcpy(s_act + (uint64_t) h * HD * HD, &sim_wy_ws.s_f32[0][0], HD * HD * 4u);
    }
    const uint64_t cyc = hexagon_sim_read_pcycles() - cyc0;
    const double nmse_out = sim_nmse(out_ref, out_act, B * VH * HD);
    const double nmse_s = sim_nmse(s_ref, s_act, VH * HD * HD);
    const int ok = (nmse_out < 1e-3) && (nmse_s < 1e-3);
    HTP_ASSERT(cyc > 0ULL && sizeof(sim_wy_ws) == 218u * 1024u);
    printf("V81_SIM_GDN_WY_CHUNK nmse_out=%.6e nmse_s=%.6e pcycles=%llu status=%s\n",
        nmse_out, nmse_s, (unsigned long long) cyc, ok ? "PASS" : "FAIL");
    return ok;
}

static void sim_qsa_init_data(
    float *q,
    float *g,
    float *k_f32,
    float *v_f32,
    uint32_t tm,
    uint32_t g_cnt,
    uint32_t kv_len,
    uint32_t kvh,
    uint32_t hd
) {
    HTP_ASSERT(q != NULL && g != NULL && k_f32 != NULL && v_f32 != NULL);
    HTP_ASSERT(tm * g_cnt <= 32u && hd == 256u);
    uint64_t rng = 0x51A001u;
    for (uint32_t i = 0u; i < tm * g_cnt * hd; ++i) {
        q[i] = 0.6f * sim_rng_f32(&rng);
        g[i] = 0.8f * sim_rng_f32(&rng);
    }
    for (uint32_t i = 0u; i < kv_len * kvh * hd; ++i) {
        k_f32[i] = 0.6f * sim_rng_f32(&rng);
        v_f32[i] = 0.6f * sim_rng_f32(&rng);
    }
}

static void sim_qsa_ref_and_quant(
    const float *q,
    const float *g,
    const float *k_f32,
    const float *v_f32,
    uint16_t *kc_f16,
    uint16_t *vc_f16,
    int8_t *kc_i8,
    int8_t *vc_i8,
    uint16_t *ks,
    uint16_t *vs,
    float *out_ref,
    uint32_t tm,
    uint32_t g_cnt,
    uint32_t kv_len,
    uint32_t kvh,
    uint32_t kvh_idx,
    uint32_t hd,
    uint32_t pos0,
    float scale
) {
    HTP_ASSERT(q != NULL && k_f32 != NULL && kc_f16 != NULL && kc_i8 != NULL && out_ref != NULL);
    HTP_ASSERT(kvh_idx < kvh && hd == 256u);
    for (uint32_t i = 0u; i < kv_len * kvh * hd; ++i) {
        kc_f16[i] = htp_f32_to_f16_rtne(k_f32[i]);
        vc_f16[i] = htp_f32_to_f16_rtne(v_f32[i]);
    }
    for (uint32_t b = 0u; b < (kv_len * kvh * hd) / 64u; ++b) {
        float km = 1e-6f, vm = 1e-6f;
        for (uint32_t j = 0u; j < 64u; ++j) {
            const float ak = k_f32[b * 64u + j] < 0.0f ? -k_f32[b * 64u + j] : k_f32[b * 64u + j];
            const float av = v_f32[b * 64u + j] < 0.0f ? -v_f32[b * 64u + j] : v_f32[b * 64u + j];
            if (ak > km) { km = ak; }
            if (av > vm) { vm = av; }
        }
        const float ksc = km / 127.0f, vsc = vm / 127.0f;
        ks[b] = htp_f32_to_f16_rtne(ksc); vs[b] = htp_f32_to_f16_rtne(vsc);
        for (uint32_t j = 0u; j < 64u; ++j) {
            const float qk = k_f32[b * 64u + j] / ksc, qv = v_f32[b * 64u + j] / vsc;
            kc_i8[b * 64u + j] = (int8_t) (qk + (qk >= 0.0f ? 0.5f : -0.5f));
            vc_i8[b * 64u + j] = (int8_t) (qv + (qv >= 0.0f ? 0.5f : -0.5f));
        }
    }
    for (uint32_t dt = 0u; dt < tm; ++dt) {
        const uint32_t pq = pos0 + dt;
        for (uint32_t h = 0u; h < g_cnt; ++h) {
            const float *qp = q + (dt * g_cnt + h) * hd, *gp = g + (dt * g_cnt + h) * hd;
            float sc[72], mx = -1e30f, ds = 0.0f;
            for (uint32_t t = 0u; t <= pq; ++t) {
                float dot = 0.0f;
                const float *kp = k_f32 + t * kvh * hd + kvh_idx * hd;
                for (uint32_t d = 0u; d < hd; ++d) { dot += qp[d] * kp[d]; }
                sc[t] = dot * scale;
                if (sc[t] > mx) { mx = sc[t]; }
            }
            float acc[256] = {0.0f};
            for (uint32_t t = 0u; t <= pq; ++t) {
                const float w = htp_expf_pure(sc[t] - mx);
                const float *vp = v_f32 + t * kvh * hd + kvh_idx * hd;
                ds += w;
                for (uint32_t d = 0u; d < hd; ++d) { acc[d] += w * vp[d]; }
            }
            float *op = out_ref + (dt * g_cnt + h) * hd;
            for (uint32_t d = 0u; d < hd; ++d) {
                op[d] = (acc[d] / ds) * htp_sigmoidf_pure(gp[d]);
            }
        }
    }
}

static int sim_check_qsa_hmx_fa(void) {
    enum { TM = 4u, G = 8u, HD = 256u, KVH = 2u, KVH_IDX = 1u, POS0 = 68u, KV_LEN = 72u };
    static htp_qsa_hmx_ws_t sim_qsa_ws;
    static htp_worker_stage_t sim_qsa_st;
    static __attribute__((aligned(128))) float q[TM * G * HD], g[TM * G * HD];
    static __attribute__((aligned(128))) float k_f32[KV_LEN * KVH * HD], v_f32[KV_LEN * KVH * HD];
    static __attribute__((aligned(128))) float out_ref[TM * G * HD], out_act[TM * G * HD];
    static __attribute__((aligned(128))) uint16_t kc16[KV_LEN * KVH * HD], vc16[KV_LEN * KVH * HD];
    static __attribute__((aligned(128))) int8_t kc8[KV_LEN * KVH * HD], vc8[KV_LEN * KVH * HD];
    static __attribute__((aligned(128))) uint16_t ks[KV_LEN * KVH * 4u], vs[KV_LEN * KVH * 4u];
    static __attribute__((aligned(2048))) uint16_t sc_one[1024];
    sc_one[0] = 0x3C00u;
    sim_qsa_init_data(q, g, k_f32, v_f32, TM, G, KV_LEN, KVH, HD);
    const float sc = htp_rsqrtf_pure((float) HD);
    sim_qsa_ref_and_quant(q, g, k_f32, v_f32, kc16, vc16, kc8, vc8, ks, vs, out_ref,
        TM, G, KV_LEN, KVH, KVH_IDX, HD, POS0, sc);
    double nmse_f16 = 1.0, nmse_i8 = 1.0;
    const uint64_t cyc0 = hexagon_sim_read_pcycles();
    for (uint32_t kvi = 0u; kvi < 2u; ++kvi) {
        const htp_qsa_gqa_tile_args_t qa = {
            q, g, (kvi == 0u) ? (const void *) kc16 : (const void *) kc8,
            (kvi == 0u) ? (const void *) vc16 : (const void *) vc8, ks, vs, out_act,
            G * HD, HD, G * HD, HD, TM, G, KVH * HD, KVH_IDX, HD, POS0, kvi, sc
        };
        htp_hmx_qsa_tile_core(&sim_qsa_ws, &qa, (float *) &sim_qsa_st.buf[0][0],
            &sim_qsa_st.buf[0][256], sc_one, sim_hmx_burst_sw);
        const double err = sim_nmse(out_ref, out_act, TM * G * HD);
        if (kvi == 0u) { nmse_f16 = err; } else { nmse_i8 = err; }
    }
    const uint64_t cyc = hexagon_sim_read_pcycles() - cyc0;
    const int ok = (nmse_f16 < 1e-3) && (nmse_i8 < 1e-3);
    HTP_ASSERT(cyc > 0ULL && sizeof(sim_qsa_ws) == 106u * 1024u);
    printf("V81_SIM_QSA_HMX_FA nmse_f16=%.6e nmse_i8=%.6e pcycles=%llu status=%s\n",
        nmse_f16, nmse_i8, (unsigned long long) cyc, ok ? "PASS" : "FAIL");
    return ok;
}

#ifndef SIM_SUITE
#define SIM_SUITE 0
#endif

static int sim_run_legacy_suite(void) {
    HTP_ASSERT(SIM_N == 128u && SIM_K == 256u);
    int ok = 1;
    if (!sim_check_gemv(5u, 0u)) { ok = 0; }
    if (!sim_check_gemv(6u, 0u)) { ok = 0; }
    if (!sim_check_gemv(10u, 0u)) { ok = 0; }
    if (!sim_check_gemv(12u, 0u)) { ok = 0; }
    if (!sim_check_hmx(6u, 0u)) { ok = 0; }
    if (!sim_check_udma(6u)) { ok = 0; }
    if (!sim_check_udma(10u)) { ok = 0; }
    if (!sim_check_udma(12u)) { ok = 0; }
    if (!sim_check_pf_exl3_i8(1u, 6u, 0u)) { ok = 0; }
    if (!sim_check_pf_exl3_i8(2u, 6u, 0u)) { ok = 0; }
    if (!sim_check_pf_exl3_i8(3u, 6u, 1u)) { ok = 0; }
    if (!sim_check_pf_exl3_i8(7u, 8u, 1u)) { ok = 0; }
    if (!sim_check_pf_exl3_i8(16u, 5u, 0u)) { ok = 0; }
    if (!sim_check_pf_exl3_i8(16u, 6u, 0u)) { ok = 0; }
    if (!sim_check_pf_exl3_i8(16u, 8u, 1u)) { ok = 0; }
    if (!sim_check_pf_exl3_i8(16u, 10u, 1u)) { ok = 0; }
    if (!sim_check_pf_exl3_i8(16u, 12u, 0u)) { ok = 0; }
    if (!sim_check_q4lh_gemv(0u)) { ok = 0; }
    if (!sim_check_q4lh_gemv(1u)) { ok = 0; }
    if (!sim_check_pf_q4lh(1u, 0u)) { ok = 0; }
    if (!sim_check_pf_q4lh(3u, 1u)) { ok = 0; }
    if (!sim_check_pf_q4lh(7u, 1u)) { ok = 0; }
    if (!sim_check_pf_q4lh(16u, 0u)) { ok = 0; }
    if (!sim_check_pf_q4lh(16u, 1u)) { ok = 0; }
    HTP_ASSERT(SIM_N == 128u);
    return ok;
}

int main(void) {
    SIM_ACQUIRE_HVX;
    SIM_SET_HVX_DOUBLE_MODE;
    HTP_ASSERT((((uintptr_t) &g_sim_ws) & 127u) == 0u);
    HTP_ASSERT(sizeof(struct htp_vtcm_workspace) <= HTP_VTCM_ALLOC_BYTES);
    const uint32_t suite = (uint32_t) SIM_SUITE;
    int ok = 1;
    if (suite == 0u || suite == 1u) {
        if (!sim_check_q4s_and_hmx_prims()) { ok = 0; }
        if (!sim_check_hmx_pack_aw_tiles()) { ok = 0; }
        if (!sim_check_hmx_q4s_e2e()) { ok = 0; }
    }
    if (suite == 0u || suite == 2u) {
        if (!sim_check_gdn_wy_chunk()) { ok = 0; }
    }
    if (suite == 0u || suite == 3u) {
        if (!sim_check_qsa_hmx_fa()) { ok = 0; }
    }
    if (suite == 0u) {
        if (!sim_run_legacy_suite()) { ok = 0; }
    }
    printf("V81_SIM_SUMMARY suite=%u status=%s\n", (unsigned) suite, ok ? "PASS" : "FAIL");
    SIM_CLEAR_HVX_DOUBLE_MODE;
    SIM_RELEASE_HVX;
    return ok ? 0 : 1;
}
