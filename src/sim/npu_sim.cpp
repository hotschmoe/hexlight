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

    for (u32 sk = 0u; sk < sk_count; ++sk) {
        for (u32 sn = 0u; sn < sn_count; ++sn) {
            const u64 st_idx = static_cast<u64>(sk) * static_cast<u64>(sn_count) + sn;
            npu_sim_run_supertile(
                htp_words + st_idx * st_words, sk, sn, bits2, windows, cfg, x_rot, y_pre
            );
        }
    }
    exl3_apply_fwht128_svh(y_pre, svh, rows_n, y_out);
    arena_rewind(scratch, mark);

    const u64 weight_bytes = exl3_matrix_htp_bytes(rows_n, cols_k, bits2);
    const u64 supertiles = static_cast<u64>(sk_count) * static_cast<u64>(sn_count);
    stats->dma_read_bytes += weight_bytes + static_cast<u64>(cols_k) * sizeof(f32);
    stats->dma_write_bytes += static_cast<u64>(rows_n) * sizeof(f32);
    stats->hvx_packets_est += supertiles * (bits2 * 18ULL + 64ULL);
    stats->cycles_est += (stats->hvx_packets_est / cfg->hvx_threads) + 128ULL;
    stats->ops_executed += 1u;
    HL_ASSERT(stats->ops_executed > 0u);
    return STATUS_OK;
}

} // namespace hexlight
