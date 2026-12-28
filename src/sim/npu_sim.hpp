#pragma once

// Deterministic Hexagon v81 NPU simulator with VTCM tracking and fault injection.

#include "../core/arena.hpp"
#include "../core/types.hpp"

namespace hexlight {

enum SimMode : u32 {
    SIM_MODE_HVX_FP32 = 0,
    SIM_MODE_HVX_INT8 = 1,
    SIM_MODE_HVX_INT8_VRMPY = 2,
    SIM_MODE_HMX_FP16 = 3,
};

enum SimFault : u32 {
    FAULT_NONE = 0,
    FAULT_SPOIL_WEIGHT_BIT = 1,
    FAULT_VTCM_OVERFLOW = 2,
    FAULT_UNALIGNED_TILE = 3,
    FAULT_BAD_BITS2 = 4,
};

struct NpuSimConfig {
    u64 vtcm_capacity_bytes;
    u32 hvx_threads;
    u32 hvx_vec_bytes;
    SimMode sim_mode;
    SimFault fault;
    u32 spoil_mask;
};

struct NpuSimStats {
    u64 dma_read_bytes;
    u64 dma_write_bytes;
    u64 vtcm_peak_bytes;
    u64 hvx_packets_est;
    u64 cycles_est;
    u32 ops_executed;
    u32 pad0;
};

static_assert(sizeof(NpuSimStats) == 48, "NpuSimStats must remain 8-byte aligned.");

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
) noexcept;

Status npu_sim_exl3_dequant_fp16(
    const NpuSimConfig *cfg,
    const u32 *htp_words,
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    u16 *hmx_tiles_out,
    NpuSimStats *stats
) noexcept;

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
) noexcept;

} // namespace hexlight
