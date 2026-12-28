// Simulated Hexagon v81 HVX super-tile execution with VTCM accounting and fault injection.

#include "npu_sim.hpp"
#include "../exl3/exl3_codec.hpp"

#include <cstring>

namespace hexlight {

static u64 npu_sim_vtcm_need_bytes(
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    const NpuSimConfig *cfg
) noexcept {
    HL_ASSERT(cfg != nullptr);
    HL_ASSERT(exl3_valid_bits2(bits2));
    const u64 st_bytes = exl3_supertile_bytes(bits2);
    const u64 tile_double_buf = 2ULL * static_cast<u64>(cfg->hvx_threads) * st_bytes;
    const u64 act_bytes = (static_cast<u64>(cols_k) + static_cast<u64>(rows_n)) * sizeof(f32);
    return tile_double_buf + act_bytes;
}

static void npu_sim_eval_tile_vrmpy(
    const u32 *supertile_local,
    u32 lane,
    u32 bits2,
    const Exl3BitWindow windows[EXL3_TILE_ELEMS],
    const f32 *x_rot,
    u32 k0,
    f32 *y_pre,
    u32 n0
) noexcept {
    HL_ASSERT(supertile_local != nullptr && windows != nullptr);
    HL_ASSERT(lane < EXL3_SUPERTILE_LANES);
    i8 q_tile[EXL3_TILE_ELEMS];
    i8 xq[EXL3_TILE_DIM];
    f32 x_scale = 0.0f;
    exl3_decode_htp_tile_16x16_i8(supertile_local, lane, bits2, windows, q_tile);
    exl3_quantize_x16_i8(x_rot + k0, xq, &x_scale);
    const f32 res_scale = x_scale * EXL3_C_MUL1_4X_F32;
    for (u32 nn = 0u; nn < EXL3_TILE_DIM; ++nn) {
        i32 acc_i32 = 0;
        for (u32 kg = 0u; kg < 4u; ++kg) {
            for (u32 c = 0u; c < 4u; ++c) {
                const u32 kk = kg * 4u + c;
                acc_i32 += static_cast<i32>(q_tile[kk * EXL3_TILE_DIM + nn]) *
                    static_cast<i32>(xq[kk]);
            }
        }
        y_pre[n0 + nn] += static_cast<f32>(acc_i32) * res_scale;
    }
}

static void npu_sim_eval_tile(
    const u32 *supertile_local,
    u32 lane,
    u32 bits2,
    const Exl3BitWindow windows[EXL3_TILE_ELEMS],
    SimMode mode,
    const f32 *x_rot,
    u32 k0,
    f32 *y_pre,
    u32 n0
) noexcept {
    HL_ASSERT(supertile_local != nullptr);
    HL_ASSERT(lane < EXL3_SUPERTILE_LANES);
    if (mode == SIM_MODE_HVX_INT8_VRMPY) {
        npu_sim_eval_tile_vrmpy(supertile_local, lane, bits2, windows, x_rot, k0, y_pre, n0);
        return;
    }
    if (mode == SIM_MODE_HVX_INT8) {
        i8 q_tile[EXL3_TILE_ELEMS];
        exl3_decode_htp_tile_16x16_i8(supertile_local, lane, bits2, windows, q_tile);
        for (u32 kk = 0u; kk < EXL3_TILE_DIM; ++kk) {
            const f32 xv = x_rot[k0 + kk] * EXL3_C_MUL1_4X_F32;
            for (u32 nn = 0u; nn < EXL3_TILE_DIM; ++nn) {
                const f32 qf = static_cast<f32>(q_tile[kk * EXL3_TILE_DIM + nn]);
                y_pre[n0 + nn] += qf * xv;
            }
        }
        return;
    }
    f32 f_tile[EXL3_TILE_ELEMS];
    exl3_decode_htp_tile_16x16_f32(supertile_local, lane, bits2, windows, f_tile);
    for (u32 kk = 0u; kk < EXL3_TILE_DIM; ++kk) {
        const f32 xv = x_rot[k0 + kk];
        for (u32 nn = 0u; nn < EXL3_TILE_DIM; ++nn) {
            y_pre[n0 + nn] += f_tile[kk * EXL3_TILE_DIM + nn] * xv;
        }
    }
}

static void npu_sim_run_supertile(
    const u32 *htp_st,
    u32 sk,
    u32 sn,
    u32 bits2,
    const Exl3BitWindow windows[EXL3_TILE_ELEMS],
    const NpuSimConfig *cfg,
    const f32 *x_rot,
    f32 *y_pre
) noexcept {
    HL_ASSERT(htp_st != nullptr);
    HL_ASSERT(cfg != nullptr);
    u32 local_st[EXL3_MAX_WORDS_PER_LANE * EXL3_SUPERTILE_LANES];
    const u64 copy_bytes = exl3_supertile_bytes(bits2);
    std::memcpy(local_st, htp_st, copy_bytes);

    if (cfg->fault == FAULT_SPOIL_WEIGHT_BIT && sk == 0u && sn == 0u) {
        local_st[0] ^= (cfg->spoil_mask != 0u) ? cfg->spoil_mask : 1u;
    }

    for (u32 kt = 0u; kt < EXL3_SUPERTILE_KT; ++kt) {
        const u32 k0 = (sk * EXL3_SUPERTILE_KT + kt) * EXL3_TILE_DIM;
        for (u32 nt = 0u; nt < EXL3_SUPERTILE_NT; ++nt) {
            const u32 n0 = (sn * EXL3_SUPERTILE_NT + nt) * EXL3_TILE_DIM;
            const u32 lane = kt * EXL3_SUPERTILE_NT + nt;
            npu_sim_eval_tile(
                local_st, lane, bits2, windows, cfg->sim_mode, x_rot, k0, y_pre, n0
            );
        }
    }
}

Status npu_sim_exl3_gemv(
    const NpuSimConfig *cfg,
    const u32 *htp_words,
    const f32 *suh,
    const f32 *svh,
    const f32 *x_in,
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    Arena *scratch,
    f32 *y_out,
    NpuSimStats *stats
) noexcept {
    if (cfg == nullptr || cfg->hvx_threads == 0u || cfg->hvx_vec_bytes != 128u ||
        scratch == nullptr || stats == nullptr) {
        return STATUS_INVALID_ARG;
    }
    if (!exl3_valid_bits2(bits2)) {
        return STATUS_INVALID_BITS2;
    }
    if (htp_words == nullptr || suh == nullptr || svh == nullptr ||
        x_in == nullptr || y_out == nullptr ||
        rows_n == 0u || (rows_n % EXL3_SUPERTILE_N) != 0u ||
        cols_k == 0u || (cols_k % EXL3_SUPERTILE_K) != 0u) {
        return STATUS_INVALID_ARG;
    }
    if (!is_aligned_ptr(htp_words, ARENA_DEFAULT_ALIGN_BYTES)) {
        return STATUS_ALIGNMENT_ERROR;
    }
    const u64 vtcm_need = npu_sim_vtcm_need_bytes(rows_n, cols_k, bits2, cfg);
    if (vtcm_need > cfg->vtcm_capacity_bytes) {
        return STATUS_VTCM_EXHAUSTED;
    }
    if (vtcm_need > stats->vtcm_peak_bytes) {
        stats->vtcm_peak_bytes = vtcm_need;
    }

    const u64 mark = arena_checkpoint(scratch);
    f32 *x_rot = static_cast<f32 *>(arena_alloc_aligned(
        scratch, static_cast<u64>(cols_k) * sizeof(f32), ARENA_DEFAULT_ALIGN_BYTES
    ));
    f32 *y_pre = static_cast<f32 *>(arena_alloc_aligned(
        scratch, static_cast<u64>(rows_n) * sizeof(f32), ARENA_DEFAULT_ALIGN_BYTES
    ));
    exl3_apply_suh_fwht128(x_in, suh, cols_k, x_rot);

    Exl3BitWindow windows[EXL3_TILE_ELEMS];
    exl3_build_bit_windows(bits2, windows);
    const u32 sk_count = cols_k / EXL3_SUPERTILE_K;
    const u32 sn_count = rows_n / EXL3_SUPERTILE_N;
    const u64 st_words = static_cast<u64>(exl3_supertile_words_per_lane(bits2)) *
        EXL3_SUPERTILE_LANES;

    for (u32 sn = 0u; sn < sn_count; ++sn) {
        for (u32 sk = 0u; sk < sk_count; ++sk) {
            const u64 st_idx = static_cast<u64>(sn) * static_cast<u64>(sk_count) + sk;
            npu_sim_run_supertile(
                htp_words + st_idx * st_words, sk, sn, bits2, windows, cfg, x_rot, y_pre
            );
        }
    }
    exl3_apply_fwht128_svh(y_pre, svh, rows_n, y_out);
    arena_rewind(scratch, mark);

    const u64 weight_bytes = exl3_matrix_htp_bytes(rows_n, cols_k, bits2);
    const u64 supertiles = static_cast<u64>(sk_count) * static_cast<u64>(sn_count);
    const u64 pkt_per_st = (cfg->sim_mode == SIM_MODE_HVX_INT8_VRMPY)
        ? (bits2 * 10ULL + 32ULL) : (bits2 * 18ULL + 64ULL);
    stats->dma_read_bytes += weight_bytes + static_cast<u64>(cols_k) * sizeof(f32);
    stats->dma_write_bytes += static_cast<u64>(rows_n) * sizeof(f32);
    stats->hvx_packets_est += supertiles * pkt_per_st;
    stats->cycles_est += ((supertiles * pkt_per_st) / cfg->hvx_threads) + 128ULL;
    stats->ops_executed += 1u;
    HL_ASSERT(stats->ops_executed > 0u);
    return STATUS_OK;
}

Status npu_sim_exl3_dequant_fp16(
    const NpuSimConfig *cfg,
    const u32 *htp_words,
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    u16 *hmx_tiles_out,
    NpuSimStats *stats
) noexcept {
    if (cfg == nullptr || cfg->hvx_threads == 0u || cfg->hvx_vec_bytes != 128u ||
        stats == nullptr || htp_words == nullptr || hmx_tiles_out == nullptr ||
        rows_n == 0u || (rows_n % EXL3_SUPERTILE_N) != 0u ||
        cols_k == 0u || (cols_k % EXL3_SUPERTILE_K) != 0u) {
        return STATUS_INVALID_ARG;
    }
    if (!exl3_valid_bits2(bits2)) {
        return STATUS_INVALID_BITS2;
    }
    if (!is_aligned_ptr(htp_words, ARENA_DEFAULT_ALIGN_BYTES) ||
        !is_aligned_ptr(hmx_tiles_out, ARENA_DEFAULT_ALIGN_BYTES)) {
        return STATUS_ALIGNMENT_ERROR;
    }
    const u64 st_bytes = exl3_supertile_bytes(bits2);
    const u64 vtcm_need = static_cast<u64>(cfg->hvx_threads) *
        (2ULL * st_bytes + static_cast<u64>(EXL3_HMX_SUPERTILE_TILES) * EXL3_HMX_TILE_BYTES +
         4096ULL);
    if (vtcm_need > cfg->vtcm_capacity_bytes) {
        return STATUS_VTCM_EXHAUSTED;
    }
    if (vtcm_need > stats->vtcm_peak_bytes) {
        stats->vtcm_peak_bytes = vtcm_need;
    }
    Exl3BitWindow windows_nk[EXL3_TILE_ELEMS];
    exl3_build_bit_windows_nk(bits2, windows_nk);
    const u32 sk_count = cols_k / EXL3_SUPERTILE_K;
    const u32 sn_count = rows_n / EXL3_SUPERTILE_N;
    const u32 tn32_count = rows_n / EXL3_HMX_TILE_DIM;
    const u64 st_words = st_bytes / sizeof(u32);
    u32 local_st[EXL3_MAX_WORDS_PER_LANE * EXL3_SUPERTILE_LANES];
    u16 st_hmx[EXL3_HMX_SUPERTILE_TILES * EXL3_HMX_TILE_ELEMS];
    for (u32 sk = 0u; sk < sk_count; ++sk) {
        for (u32 sn = 0u; sn < sn_count; ++sn) {
            const u64 st_idx = static_cast<u64>(sn) * sk_count + sk;
            std::memcpy(local_st, htp_words + st_idx * st_words, st_bytes);
            if (cfg->fault == FAULT_SPOIL_WEIGHT_BIT && sk == 0u && sn == 0u) {
                local_st[0] ^= (cfg->spoil_mask != 0u) ? cfg->spoil_mask : 1u;
            }
            exl3_dequant_supertile_hmx_fp16(local_st, bits2, windows_nk, st_hmx);
            for (u32 tk32 = 0u; tk32 < 4u; ++tk32) {
                for (u32 tn32 = 0u; tn32 < 2u; ++tn32) {
                    const u64 tile_idx = (static_cast<u64>(sk) * 4u + tk32) * tn32_count +
                        (sn * 2u + tn32);
                    std::memcpy(
                        hmx_tiles_out + tile_idx * EXL3_HMX_TILE_ELEMS,
                        st_hmx + (tk32 * 2u + tn32) * EXL3_HMX_TILE_ELEMS,
                        EXL3_HMX_TILE_BYTES
                    );
                }
            }
        }
    }
    const u64 out_bytes = static_cast<u64>(rows_n) * cols_k * sizeof(u16);
    const u64 supertiles = static_cast<u64>(sk_count) * sn_count;
    const u64 pkts = supertiles * (bits2 * 16ULL + 128ULL);
    stats->dma_read_bytes += exl3_matrix_htp_bytes(rows_n, cols_k, bits2);
    stats->dma_write_bytes += out_bytes;
    stats->hvx_packets_est += pkts;
    stats->cycles_est += (pkts / cfg->hvx_threads) + 128ULL;
    stats->ops_executed += 1u;
    HL_ASSERT(stats->ops_executed > 0u);
    return STATUS_OK;
}

static void npu_sim_prefill_accum_hmx_blk(
    const u16 wt[EXL3_HMX_TILE_ELEMS],
    const u16 *x_f16,
    u32 cols_k,
    u32 k_off,
    u32 rows_n,
    u32 n_off,
    f32 *y_pre_32
) noexcept {
    HL_ASSERT(wt != nullptr && x_f16 != nullptr && y_pre_32 != nullptr);
    HL_ASSERT(cols_k >= k_off + EXL3_HMX_TILE_DIM && rows_n >= n_off + EXL3_HMX_TILE_DIM);
    for (u32 m = 0u; m < EXL3_HMX_TILE_DIM; ++m) {
        const u16 *xm = x_f16 + static_cast<u64>(m) * cols_k + k_off;
        f32 *ym = y_pre_32 + static_cast<u64>(m) * rows_n + n_off;
        for (u32 n = 0u; n < EXL3_HMX_TILE_DIM; ++n) {
            f32 sum = 0.0f;
            for (u32 kp = 0u; kp < 16u; ++kp) {
                const f32 w0 = exl3_f16_to_f32(wt[kp * 64u + n * 2u + 0u]);
                const f32 w1 = exl3_f16_to_f32(wt[kp * 64u + n * 2u + 1u]);
                const f32 x0 = exl3_f16_to_f32(xm[2u * kp + 0u]);
                const f32 x1 = exl3_f16_to_f32(xm[2u * kp + 1u]);
                sum += w0 * x0 + w1 * x1;
            }
            ym[n] += sum;
        }
    }
}

static void npu_sim_prefill_chunk(
    const NpuSimConfig *cfg,
    const u32 *htp_words,
    const f32 *suh,
    const f32 *svh,
    const f32 *x_chunk,
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    const Exl3BitWindow windows_nk[EXL3_TILE_ELEMS],
    f32 *x_rot_tmp,
    u16 *x_f16,
    f32 *y_pre_32,
    f32 *y_chunk
) noexcept {
    HL_ASSERT(cfg != nullptr && htp_words != nullptr && x_chunk != nullptr);
    HL_ASSERT(x_rot_tmp != nullptr && x_f16 != nullptr && y_pre_32 != nullptr);
    for (u32 m = 0u; m < EXL3_HMX_TILE_DIM; ++m) {
        exl3_apply_suh_fwht128(x_chunk + static_cast<u64>(m) * cols_k, suh, cols_k, x_rot_tmp);
        u16 *xf_row = x_f16 + static_cast<u64>(m) * cols_k;
        for (u32 k = 0u; k < cols_k; ++k) {
            xf_row[k] = exl3_f32_to_f16_rtne(x_rot_tmp[k]);
        }
    }
    std::memset(y_pre_32, 0, static_cast<u64>(EXL3_HMX_TILE_DIM) * rows_n * sizeof(f32));
    const u32 sk_count = cols_k / EXL3_SUPERTILE_K;
    const u32 sn_count = rows_n / EXL3_SUPERTILE_N;
    const u64 st_bytes = exl3_supertile_bytes(bits2);
    const u64 st_words = st_bytes / sizeof(u32);
    u32 local_st[EXL3_MAX_WORDS_PER_LANE * EXL3_SUPERTILE_LANES];
    u16 st_hmx[EXL3_HMX_SUPERTILE_TILES * EXL3_HMX_TILE_ELEMS];
    for (u32 sk = 0u; sk < sk_count; ++sk) {
        for (u32 sn = 0u; sn < sn_count; ++sn) {
            const u64 st_idx = static_cast<u64>(sn) * sk_count + sk;
            std::memcpy(local_st, htp_words + st_idx * st_words, st_bytes);
            if (cfg->fault == FAULT_SPOIL_WEIGHT_BIT && sk == 0u && sn == 0u) {
                local_st[0] ^= (cfg->spoil_mask != 0u) ? cfg->spoil_mask : 1u;
            }
            exl3_dequant_supertile_hmx_fp16(local_st, bits2, windows_nk, st_hmx);
            for (u32 tk32 = 0u; tk32 < 4u; ++tk32) {
                for (u32 tn32 = 0u; tn32 < 2u; ++tn32) {
                    npu_sim_prefill_accum_hmx_blk(
                        st_hmx + (tk32 * 2u + tn32) * EXL3_HMX_TILE_ELEMS, x_f16, cols_k,
                        sk * EXL3_SUPERTILE_K + tk32 * EXL3_HMX_TILE_DIM, rows_n,
                        sn * EXL3_SUPERTILE_N + tn32 * EXL3_HMX_TILE_DIM, y_pre_32
                    );
                }
            }
        }
    }
    for (u32 m = 0u; m < EXL3_HMX_TILE_DIM; ++m) {
        exl3_apply_fwht128_svh(
            y_pre_32 + static_cast<u64>(m) * rows_n, svh, rows_n,
            y_chunk + static_cast<u64>(m) * rows_n
        );
    }
}

Status npu_sim_exl3_prefill_fp16(
    const NpuSimConfig *cfg,
    const u32 *htp_words,
    const f32 *suh,
    const f32 *svh,
    const f32 *x_in,
    u32 batch_m,
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    Arena *scratch,
    f32 *y_out,
    NpuSimStats *stats
) noexcept {
    if (cfg == nullptr || cfg->hvx_threads == 0u || cfg->hvx_vec_bytes != 128u ||
        scratch == nullptr || stats == nullptr || !exl3_valid_bits2(bits2) ||
        htp_words == nullptr || suh == nullptr || svh == nullptr ||
        x_in == nullptr || y_out == nullptr ||
        batch_m == 0u || (batch_m % EXL3_HMX_TILE_DIM) != 0u ||
        rows_n == 0u || (rows_n % EXL3_SUPERTILE_N) != 0u ||
        cols_k == 0u || (cols_k % EXL3_SUPERTILE_K) != 0u) {
        return (!exl3_valid_bits2(bits2)) ? STATUS_INVALID_BITS2 : STATUS_INVALID_ARG;
    }
    if (!is_aligned_ptr(htp_words, ARENA_DEFAULT_ALIGN_BYTES)) {
        return STATUS_ALIGNMENT_ERROR;
    }
    const u64 st_bytes = exl3_supertile_bytes(bits2);
    const u64 vtcm_need = static_cast<u64>(cfg->hvx_threads) *
        (2ULL * st_bytes + static_cast<u64>(EXL3_HMX_SUPERTILE_TILES) * EXL3_HMX_TILE_BYTES +
         32ULL * 64ULL * sizeof(f32)) +
        32ULL * static_cast<u64>(cols_k) * sizeof(u16);
    if (vtcm_need > cfg->vtcm_capacity_bytes) {
        return STATUS_VTCM_EXHAUSTED;
    }
    if (vtcm_need > stats->vtcm_peak_bytes) {
        stats->vtcm_peak_bytes = vtcm_need;
    }
    const u64 mark = arena_checkpoint(scratch);
    f32 *x_rot_tmp = static_cast<f32 *>(arena_alloc_aligned(
        scratch, static_cast<u64>(cols_k) * sizeof(f32), ARENA_DEFAULT_ALIGN_BYTES
    ));
    u16 *x_f16 = static_cast<u16 *>(arena_alloc_aligned(
        scratch, 32ULL * static_cast<u64>(cols_k) * sizeof(u16), ARENA_DEFAULT_ALIGN_BYTES
    ));
    f32 *y_pre_32 = static_cast<f32 *>(arena_alloc_aligned(
        scratch, 32ULL * static_cast<u64>(rows_n) * sizeof(f32), ARENA_DEFAULT_ALIGN_BYTES
    ));
    Exl3BitWindow windows_nk[EXL3_TILE_ELEMS];
    exl3_build_bit_windows_nk(bits2, windows_nk);
    for (u32 m0 = 0u; m0 < batch_m; m0 += EXL3_HMX_TILE_DIM) {
        npu_sim_prefill_chunk(
            cfg, htp_words, suh, svh, x_in + static_cast<u64>(m0) * cols_k,
            rows_n, cols_k, bits2, windows_nk, x_rot_tmp, x_f16, y_pre_32,
            y_out + static_cast<u64>(m0) * rows_n
        );
    }
    arena_rewind(scratch, mark);
    const u64 supertiles = static_cast<u64>(cols_k / EXL3_SUPERTILE_K) *
        (rows_n / EXL3_SUPERTILE_N) * (batch_m / EXL3_HMX_TILE_DIM);
    stats->dma_read_bytes += (exl3_matrix_htp_bytes(rows_n, cols_k, bits2) *
        (batch_m / EXL3_HMX_TILE_DIM)) + static_cast<u64>(batch_m) * cols_k * sizeof(f32);
    stats->dma_write_bytes += static_cast<u64>(batch_m) * rows_n * sizeof(f32);
    stats->hvx_packets_est += supertiles * (bits2 * 16ULL + 192ULL);
    stats->cycles_est += (supertiles * (bits2 * 16ULL + 192ULL)) / cfg->hvx_threads + 128ULL;
    stats->ops_executed += 1u;
    HL_ASSERT(stats->ops_executed > 0u);
    return STATUS_OK;
}

} // namespace hexlight
