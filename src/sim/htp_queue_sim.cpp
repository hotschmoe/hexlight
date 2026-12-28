// Pure-core deterministic simulator for Hexagon dspqueue and zero-copy buffer tables.

#include "htp_queue_sim.hpp"
#include "../exl3/exl3_codec.hpp"
#include "../safetensors/exl3_shard.hpp"

#include <cstring>

namespace hexlight {

static SimMappedBuffer *sim_buf_find_mut(SimBufferTable *tbl, u32 fd) noexcept {
    HL_ASSERT(tbl != nullptr);
    HL_ASSERT(tbl->active_count <= HTP_MAX_BUFFERS);
    for (u32 i = 0u; i < HTP_MAX_BUFFERS; ++i) {
        if (tbl->slots[i].in_use != 0u && tbl->slots[i].fd == fd) {
            return &tbl->slots[i];
        }
    }
    return nullptr;
}

void sim_buf_table_init(SimBufferTable *tbl) noexcept {
    HL_ASSERT(tbl != nullptr);
    std::memset(tbl, 0, sizeof(*tbl));
    tbl->next_std_va = 0x40000000ULL;
    tbl->next_ext_va = 0x0000000200000000ULL;
    HL_ASSERT(tbl->next_ext_va > 0xFFFFFFFFULL);
}

Status sim_buf_map(
    SimBufferTable *tbl,
    u32 fd,
    u8 *host_ptr,
    u64 size_bytes,
    bool extended_map,
    u64 *dsp_va_out
) noexcept {
    if (tbl == nullptr || host_ptr == nullptr || size_bytes == 0u) {
        return STATUS_INVALID_ARG;
    }
    if (sim_buf_find_mut(tbl, fd) != nullptr) {
        return STATUS_INVALID_ARG;
    }
    if (size_bytes > (~u64{0}) - 4095ULL) {
        return STATUS_INVALID_ARG;
    }
    const u64 va_span = align_up_u64(size_bytes, 4096ULL);
    u32 free_idx = HTP_MAX_BUFFERS;
    for (u32 i = 0u; i < HTP_MAX_BUFFERS; ++i) {
        if (tbl->slots[i].in_use == 0u) {
            free_idx = i;
            break;
        }
    }
    if (free_idx >= HTP_MAX_BUFFERS) {
        return STATUS_ARENA_EXHAUSTED;
    }
    u64 va = 0u;
    if (extended_map) {
        if (va_span > (~u64{0}) - tbl->next_ext_va) {
            return STATUS_ARENA_EXHAUSTED;
        }
        va = tbl->next_ext_va;
        tbl->next_ext_va += va_span;
    } else {
        if (va_span > 0xFFFFFFFFULL - tbl->next_std_va) {
            return STATUS_ARENA_EXHAUSTED;
        }
        va = tbl->next_std_va;
        tbl->next_std_va += va_span;
    }
    SimMappedBuffer &s = tbl->slots[free_idx];
    s = {host_ptr, size_bytes, va, fd, 0u, extended_map ? SIM_BUF_FLAG_EXTENDED : 0u, 1u};
    tbl->active_count += 1u;
    if (dsp_va_out != nullptr) {
        *dsp_va_out = va;
    }
    HL_ASSERT(!extended_map || va > 0xFFFFFFFFULL);
    return STATUS_OK;
}

Status sim_buf_unmap(SimBufferTable *tbl, u32 fd) noexcept {
    if (tbl == nullptr) {
        return STATUS_INVALID_ARG;
    }
    SimMappedBuffer *s = sim_buf_find_mut(tbl, fd);
    if (s == nullptr || s->ref_count > 0u) {
        return STATUS_INVALID_ARG;
    }
    HL_ASSERT(tbl->active_count > 0u);
    std::memset(s, 0, sizeof(*s));
    tbl->active_count -= 1u;
    return STATUS_OK;
}

const SimMappedBuffer *sim_buf_find(const SimBufferTable *tbl, u32 fd) noexcept {
    HL_ASSERT(tbl != nullptr);
    HL_ASSERT(tbl->active_count <= HTP_MAX_BUFFERS);
    for (u32 i = 0u; i < HTP_MAX_BUFFERS; ++i) {
        if (tbl->slots[i].in_use != 0u && tbl->slots[i].fd == fd) {
            return &tbl->slots[i];
        }
    }
    return nullptr;
}

Status sim_queue_init(
    SimDspQueue *q,
    SimBufferTable *tbl,
    const NpuSimConfig *cfg,
    u32 num_workers
) noexcept {
    if (q == nullptr || tbl == nullptr || cfg == nullptr) {
        return STATUS_INVALID_ARG;
    }
    if (num_workers == 0u || num_workers > HTP_MAX_WORKERS ||
        cfg->hvx_vec_bytes != 128u || cfg->hvx_threads == 0u) {
        return STATUS_INVALID_ARG;
    }
    std::memset(q, 0, sizeof(*q));
    q->bufs = tbl;
    q->sim_cfg = *cfg;
    q->num_workers = num_workers;
    q->running = 1u;
    HL_ASSERT(q->running == 1u);
    HL_ASSERT(q->num_workers <= HTP_MAX_WORKERS);
    return STATUS_OK;
}

Status sim_queue_submit(
    SimDspQueue *q,
    const htp_req_packet *req,
    const SimQueueBufRef *bufs,
    u32 num_bufs
) noexcept {
    if (q == nullptr || req == nullptr || q->bufs == nullptr || q->running == 0u) {
        return STATUS_INVALID_ARG;
    }
    if (req->magic != HTP_QUEUE_MAGIC) {
        return STATUS_FORMAT_ERROR;
    }
    if (num_bufs > 3u || (num_bufs > 0u && bufs == nullptr)) {
        return STATUS_INVALID_ARG;
    }
    if (q->req_count >= HTP_QUEUE_RING_CAP) {
        return STATUS_QUEUE_FULL;
    }
    for (u32 i = 0u; i < num_bufs; ++i) {
        const SimMappedBuffer *m = sim_buf_find(q->bufs, bufs[i].fd);
        if (m == nullptr || bufs[i].size_bytes == 0u ||
            bufs[i].offset_bytes > m->size_bytes ||
            bufs[i].size_bytes > m->size_bytes - bufs[i].offset_bytes) {
            return STATUS_INVALID_ARG;
        }
    }
    SimQueueSlot &slot = q->req_ring[q->req_tail];
    std::memset(&slot, 0, sizeof(slot));
    slot.req = *req;
    slot.num_bufs = num_bufs;
    for (u32 i = 0u; i < num_bufs; ++i) {
        slot.bufs[i] = bufs[i];
        SimMappedBuffer *m = sim_buf_find_mut(q->bufs, bufs[i].fd);
        HL_ASSERT(m != nullptr);
        m->ref_count += 1u;
    }
    q->req_tail = (q->req_tail + 1u) % HTP_QUEUE_RING_CAP;
    q->req_count += 1u;
    return STATUS_OK;
}

static Status sim_resolve_scale_dtype(u32 raw_dtype, u32 *st_dtype_out) noexcept {
    HL_ASSERT(st_dtype_out != nullptr);
    if (raw_dtype == HTP_SCALE_F32 || raw_dtype == ST_DTYPE_F32) {
        *st_dtype_out = ST_DTYPE_F32;
        return STATUS_OK;
    }
    if (raw_dtype == ST_DTYPE_F16 || raw_dtype == ST_DTYPE_BF16) {
        *st_dtype_out = raw_dtype;
        return STATUS_OK;
    }
    HL_ASSERT(raw_dtype != ST_DTYPE_F32);
    return STATUS_FORMAT_ERROR;
}

static void sim_worker_eval_supertile(
    const u32 *htp_st,
    u32 sk,
    u32 sn,
    u32 bits2,
    const Exl3BitWindow windows[EXL3_TILE_ELEMS],
    SimMode mode,
    u32 spoil_mask,
    const f32 *x_rot,
    f32 *y_pre
) noexcept {
    HL_ASSERT(htp_st != nullptr && windows != nullptr);
    HL_ASSERT(x_rot != nullptr && y_pre != nullptr);
    u32 local_st[EXL3_MAX_WORDS_PER_LANE * EXL3_SUPERTILE_LANES];
    std::memcpy(local_st, htp_st, exl3_supertile_bytes(bits2));
    if (spoil_mask != 0u && sk == 0u && sn == 0u) {
        local_st[0] ^= spoil_mask;
    }
    for (u32 kt = 0u; kt < EXL3_SUPERTILE_KT; ++kt) {
        const u32 k0 = (sk * EXL3_SUPERTILE_KT + kt) * EXL3_TILE_DIM;
        for (u32 nt = 0u; nt < EXL3_SUPERTILE_NT; ++nt) {
            const u32 n0 = (sn * EXL3_SUPERTILE_NT + nt) * EXL3_TILE_DIM;
            const u32 lane = kt * EXL3_SUPERTILE_NT + nt;
            if (mode == SIM_MODE_HVX_INT8) {
                i8 q_tile[EXL3_TILE_ELEMS];
                exl3_decode_htp_tile_16x16_i8(local_st, lane, bits2, windows, q_tile);
                for (u32 kk = 0u; kk < EXL3_TILE_DIM; ++kk) {
                    const f32 xv = x_rot[k0 + kk] * EXL3_C_MUL1_4X_F32;
                    for (u32 nn = 0u; nn < EXL3_TILE_DIM; ++nn) {
                        y_pre[n0 + nn] += static_cast<f32>(q_tile[kk * 16u + nn]) * xv;
                    }
                }
            } else {
                f32 f_tile[EXL3_TILE_ELEMS];
                exl3_decode_htp_tile_16x16_f32(local_st, lane, bits2, windows, f_tile);
                for (u32 kk = 0u; kk < EXL3_TILE_DIM; ++kk) {
                    const f32 xv = x_rot[k0 + kk];
                    for (u32 nn = 0u; nn < EXL3_TILE_DIM; ++nn) {
                        y_pre[n0 + nn] += f_tile[kk * 16u + nn] * xv;
                    }
                }
            }
        }
    }
}

static Status sim_validate_gemv_slot(
    const SimDspQueue *q,
    const SimQueueSlot *slot,
    const u8 **w_out,
    const u8 **suh_out,
    const u8 **svh_out,
    const f32 **x_out,
    f32 **y_out,
    u32 *st_dtype_out,
    u32 *workers_out
) noexcept {
    HL_ASSERT(q != nullptr && slot != nullptr);
    HL_ASSERT(w_out != nullptr && y_out != nullptr);
    const htp_req_packet &r = slot->req;
    if (slot->num_bufs != 3u) {
        return STATUS_INVALID_ARG;
    }
    if (!exl3_valid_bits2(r.bits2)) {
        return STATUS_INVALID_BITS2;
    }
    if (r.rows_n == 0u || (r.rows_n % EXL3_SUPERTILE_N) != 0u ||
        r.cols_k == 0u || (r.cols_k % EXL3_SUPERTILE_K) != 0u ||
        r.worker_count > HTP_MAX_WORKERS) {
        return STATUS_INVALID_ARG;
    }
    if (sim_resolve_scale_dtype(r.scale_dtype, st_dtype_out) != STATUS_OK) {
        return STATUS_FORMAT_ERROR;
    }
    const SimMappedBuffer *m0 = sim_buf_find(q->bufs, slot->bufs[0].fd);
    const SimMappedBuffer *m1 = sim_buf_find(q->bufs, slot->bufs[1].fd);
    const SimMappedBuffer *m2 = sim_buf_find(q->bufs, slot->bufs[2].fd);
    if (m0 == nullptr || m1 == nullptr || m2 == nullptr) {
        return STATUS_INVALID_ARG;
    }
    const u64 w_bytes = exl3_matrix_htp_bytes(r.rows_n, r.cols_k, r.bits2);
    const u64 d_bytes = (*st_dtype_out == ST_DTYPE_F32) ? 4ULL : 2ULL;
    const u64 su_bytes = static_cast<u64>(r.cols_k) * d_bytes;
    const u64 sv_bytes = static_cast<u64>(r.rows_n) * d_bytes;
    if (r.weights_offset_bytes > slot->bufs[0].size_bytes ||
        w_bytes > slot->bufs[0].size_bytes - r.weights_offset_bytes ||
        r.suh_offset_bytes > slot->bufs[0].size_bytes ||
        su_bytes > slot->bufs[0].size_bytes - r.suh_offset_bytes ||
        r.svh_offset_bytes > slot->bufs[0].size_bytes ||
        sv_bytes > slot->bufs[0].size_bytes - r.svh_offset_bytes ||
        slot->bufs[1].size_bytes < static_cast<u64>(r.cols_k) * 4ULL ||
        slot->bufs[2].size_bytes < static_cast<u64>(r.rows_n) * 4ULL) {
        return STATUS_INVALID_ARG;
    }
    const u8 *b0 = m0->host_ptr + slot->bufs[0].offset_bytes;
    const u8 *b1 = m1->host_ptr + slot->bufs[1].offset_bytes;
    u8 *b2 = m2->host_ptr + slot->bufs[2].offset_bytes;
    if (!is_aligned_ptr(b0 + r.weights_offset_bytes, ARENA_DEFAULT_ALIGN_BYTES) ||
        !is_aligned_ptr(b1, 4u) || !is_aligned_ptr(b2, 4u)) {
        return STATUS_ALIGNMENT_ERROR;
    }
    *w_out = b0 + r.weights_offset_bytes;
    *suh_out = b0 + r.suh_offset_bytes;
    *svh_out = b0 + r.svh_offset_bytes;
    *x_out = reinterpret_cast<const f32 *>(b1);
    *y_out = reinterpret_cast<f32 *>(b2);
    *workers_out = (r.worker_count > 0u && r.worker_count <= q->num_workers) ?
        r.worker_count : q->num_workers;
    return STATUS_OK;
}

static void sim_dispatch_workers(
    const SimDspQueue *q,
    const htp_req_packet &r,
    const u32 *htp_words,
    const f32 *x_rot,
    u32 workers,
    f32 *y_pre
) noexcept {
    HL_ASSERT(q != nullptr && htp_words != nullptr);
    HL_ASSERT(x_rot != nullptr && y_pre != nullptr);
    Exl3BitWindow windows[EXL3_TILE_ELEMS];
    exl3_build_bit_windows(r.bits2, windows);
    const u32 sk_count = r.cols_k / EXL3_SUPERTILE_K;
    const u32 sn_count = r.rows_n / EXL3_SUPERTILE_N;
    const u64 st_words = static_cast<u64>(exl3_supertile_words_per_lane(r.bits2)) *
        EXL3_SUPERTILE_LANES;
    const SimMode mode = ((r.flags & HTP_REQ_FLAG_INT8_MODE) != 0u) ?
        SIM_MODE_HVX_INT8_VRMPY : q->sim_cfg.sim_mode;
    const u32 spoil = (r.spoil_mask != 0u) ? r.spoil_mask :
        ((q->sim_cfg.fault == FAULT_SPOIL_WEIGHT_BIT) ?
         ((q->sim_cfg.spoil_mask != 0u) ? q->sim_cfg.spoil_mask : 1u) : 0u);

    for (u32 w = 0u; w < workers; ++w) {
        u32 sn_begin = 0u;
        u32 sn_end = 0u;
        htp_partition_sn_range(sn_count, workers, w, &sn_begin, &sn_end);
        for (u32 sn = sn_begin; sn < sn_end; ++sn) {
            for (u32 sk = 0u; sk < sk_count; ++sk) {
                const u64 st_idx = static_cast<u64>(sn) * sk_count + sk;
                sim_worker_eval_supertile(
                    htp_words + st_idx * st_words, sk, sn, r.bits2,
                    windows, mode, spoil, x_rot, y_pre
                );
            }
        }
    }
}

static Status sim_exec_gemv_slot(
    const SimDspQueue *q,
    const SimQueueSlot *slot,
    Arena *scratch,
    NpuSimStats *stats,
    htp_resp_packet *resp
) noexcept {
    HL_ASSERT(q != nullptr && slot != nullptr && scratch != nullptr);
    HL_ASSERT(stats != nullptr && resp != nullptr);
    const u8 *w_raw = nullptr;
    const u8 *suh_raw = nullptr;
    const u8 *svh_raw = nullptr;
    const f32 *x_in = nullptr;
    f32 *y_out = nullptr;
    u32 st_dtype = 0u;
    u32 workers = 1u;
    const Status vs = sim_validate_gemv_slot(
        q, slot, &w_raw, &suh_raw, &svh_raw, &x_in, &y_out, &st_dtype, &workers
    );
    if (vs != STATUS_OK) {
        return vs;
    }
    const htp_req_packet &r = slot->req;
    const u64 vtcm_need = 2ULL * workers * exl3_supertile_bytes(r.bits2) +
        (static_cast<u64>(r.cols_k) + r.rows_n) * sizeof(f32);
    if (vtcm_need > q->sim_cfg.vtcm_capacity_bytes) {
        return STATUS_VTCM_EXHAUSTED;
    }
    if (vtcm_need > stats->vtcm_peak_bytes) {
        stats->vtcm_peak_bytes = vtcm_need;
    }

    const u64 mark = arena_checkpoint(scratch);
    f32 *suh = static_cast<f32 *>(arena_alloc_aligned(scratch, r.cols_k * 4u, 128u));
    f32 *svh = static_cast<f32 *>(arena_alloc_aligned(scratch, r.rows_n * 4u, 128u));
    f32 *x_rot = static_cast<f32 *>(arena_alloc_aligned(scratch, r.cols_k * 4u, 128u));
    f32 *y_pre = static_cast<f32 *>(arena_alloc_aligned(scratch, r.rows_n * 4u, 128u));
    (void) hlx_load_scales_f32(suh_raw, r.cols_k, st_dtype, suh);
    (void) hlx_load_scales_f32(svh_raw, r.rows_n, st_dtype, svh);
    exl3_apply_suh_fwht128(x_in, suh, r.cols_k, x_rot);

    sim_dispatch_workers(q, r, reinterpret_cast<const u32 *>(w_raw), x_rot, workers, y_pre);
    exl3_apply_fwht128_svh(y_pre, svh, r.rows_n, y_out);
    arena_rewind(scratch, mark);

    const u64 supertiles = static_cast<u64>(r.cols_k / EXL3_SUPERTILE_K) *
        (r.rows_n / EXL3_SUPERTILE_N);
    const u64 per_st = ((r.flags & HTP_REQ_FLAG_INT8_MODE) != 0u)
        ? (r.bits2 * 10ULL + 32ULL) : (r.bits2 * 18ULL + 64ULL);
    const u64 pkts = supertiles * per_st;
    resp->dsp_cycles = (pkts / workers) + 128ULL;
    resp->workers_used = workers;
    resp->vtcm_used_kib = static_cast<u32>((vtcm_need + 1023ULL) / 1024ULL);
    stats->dma_read_bytes += exl3_matrix_htp_bytes(r.rows_n, r.cols_k, r.bits2) +
        static_cast<u64>(r.cols_k) * sizeof(f32);
    stats->dma_write_bytes += static_cast<u64>(r.rows_n) * sizeof(f32);
    stats->hvx_packets_est += pkts;
    stats->cycles_est += resp->dsp_cycles;
    stats->ops_executed += 1u;
    return STATUS_OK;
}

static Status sim_exec_dequant_slot(
    const SimDspQueue *q,
    const SimQueueSlot *slot,
    NpuSimStats *stats,
    htp_resp_packet *resp
) noexcept {
    HL_ASSERT(q != nullptr && slot != nullptr && stats != nullptr && resp != nullptr);
    const htp_req_packet &r = slot->req;
    if (slot->num_bufs != 2u || r.rows_n == 0u || (r.rows_n % EXL3_SUPERTILE_N) != 0u ||
        r.cols_k == 0u || (r.cols_k % EXL3_SUPERTILE_K) != 0u || r.worker_count > HTP_MAX_WORKERS) {
        return STATUS_INVALID_ARG;
    }
    if (!exl3_valid_bits2(r.bits2)) {
        return STATUS_INVALID_BITS2;
    }
    const SimMappedBuffer *m0 = sim_buf_find(q->bufs, slot->bufs[0].fd);
    const SimMappedBuffer *m1 = sim_buf_find(q->bufs, slot->bufs[1].fd);
    const u64 w_bytes = exl3_matrix_htp_bytes(r.rows_n, r.cols_k, r.bits2);
    const u64 out_bytes = static_cast<u64>(r.rows_n) * r.cols_k * sizeof(u16);
    if (m0 == nullptr || m1 == nullptr || r.weights_offset_bytes > slot->bufs[0].size_bytes ||
        w_bytes > slot->bufs[0].size_bytes - r.weights_offset_bytes ||
        slot->bufs[1].size_bytes < out_bytes) {
        return STATUS_INVALID_ARG;
    }
    const u8 *w_ptr = m0->host_ptr + slot->bufs[0].offset_bytes + r.weights_offset_bytes;
    u8 *out_ptr = m1->host_ptr + slot->bufs[1].offset_bytes;
    if (!is_aligned_ptr(w_ptr, ARENA_DEFAULT_ALIGN_BYTES) ||
        !is_aligned_ptr(out_ptr, ARENA_DEFAULT_ALIGN_BYTES)) {
        return STATUS_ALIGNMENT_ERROR;
    }
    const u32 workers = (r.worker_count > 0u && r.worker_count <= q->num_workers)
        ? r.worker_count : q->num_workers;
    const u64 vtcm_need = static_cast<u64>(workers) * (2ULL * exl3_supertile_bytes(r.bits2) +
        static_cast<u64>(EXL3_HMX_SUPERTILE_TILES) * EXL3_HMX_TILE_BYTES + 4096ULL);
    if (vtcm_need > q->sim_cfg.vtcm_capacity_bytes) {
        return STATUS_VTCM_EXHAUSTED;
    }
    NpuSimConfig local_cfg = q->sim_cfg;
    local_cfg.hvx_threads = workers;
    if (r.spoil_mask != 0u) {
        local_cfg.fault = FAULT_SPOIL_WEIGHT_BIT;
        local_cfg.spoil_mask = r.spoil_mask;
    }
    const Status ds = npu_sim_exl3_dequant_fp16(
        &local_cfg, reinterpret_cast<const u32 *>(w_ptr), r.rows_n, r.cols_k, r.bits2,
        reinterpret_cast<u16 *>(out_ptr), stats
    );
    if (ds == STATUS_OK) {
        const u64 supertiles = static_cast<u64>(r.cols_k / EXL3_SUPERTILE_K) *
            (r.rows_n / EXL3_SUPERTILE_N);
        resp->workers_used = workers;
        resp->vtcm_used_kib = static_cast<u32>((vtcm_need + 1023ULL) / 1024ULL);
        resp->dsp_cycles = (supertiles * (r.bits2 * 16ULL + 128ULL)) / workers + 128ULL;
    }
    return ds;
}

static Status sim_validate_prefill_slot(
    const SimDspQueue *q,
    const SimQueueSlot *slot,
    const u8 **w_out,
    const u8 **suh_out,
    const u8 **svh_out,
    const f32 **x_out,
    f32 **y_out,
    u32 *st_dtype_out,
    u32 *workers_out
) noexcept {
    HL_ASSERT(q != nullptr && slot != nullptr && w_out != nullptr && y_out != nullptr);
    const htp_req_packet &r = slot->req;
    if (slot->num_bufs != 3u || r.batch_m == 0u || (r.batch_m % EXL3_HMX_TILE_DIM) != 0u ||
        r.rows_n == 0u || (r.rows_n % EXL3_SUPERTILE_N) != 0u ||
        r.cols_k == 0u || (r.cols_k % EXL3_SUPERTILE_K) != 0u ||
        r.worker_count > HTP_MAX_WORKERS) {
        return STATUS_INVALID_ARG;
    }
    if (!exl3_valid_bits2(r.bits2)) {
        return STATUS_INVALID_BITS2;
    }
    if (sim_resolve_scale_dtype(r.scale_dtype, st_dtype_out) != STATUS_OK) {
        return STATUS_FORMAT_ERROR;
    }
    const SimMappedBuffer *m0 = sim_buf_find(q->bufs, slot->bufs[0].fd);
    const SimMappedBuffer *m1 = sim_buf_find(q->bufs, slot->bufs[1].fd);
    const SimMappedBuffer *m2 = sim_buf_find(q->bufs, slot->bufs[2].fd);
    const u64 w_bytes = exl3_matrix_htp_bytes(r.rows_n, r.cols_k, r.bits2);
    const u64 d_bytes = (*st_dtype_out == ST_DTYPE_F32) ? 4ULL : 2ULL;
    const u64 su_bytes = static_cast<u64>(r.cols_k) * d_bytes;
    const u64 sv_bytes = static_cast<u64>(r.rows_n) * d_bytes;
    if (m0 == nullptr || m1 == nullptr || m2 == nullptr ||
        r.weights_offset_bytes > slot->bufs[0].size_bytes ||
        w_bytes > slot->bufs[0].size_bytes - r.weights_offset_bytes ||
        r.suh_offset_bytes > slot->bufs[0].size_bytes ||
        su_bytes > slot->bufs[0].size_bytes - r.suh_offset_bytes ||
        r.svh_offset_bytes > slot->bufs[0].size_bytes ||
        sv_bytes > slot->bufs[0].size_bytes - r.svh_offset_bytes ||
        slot->bufs[1].size_bytes < static_cast<u64>(r.batch_m) * r.cols_k * sizeof(f32) ||
        slot->bufs[2].size_bytes < static_cast<u64>(r.batch_m) * r.rows_n * sizeof(f32)) {
        return STATUS_INVALID_ARG;
    }
    const u8 *b0 = m0->host_ptr + slot->bufs[0].offset_bytes;
    const u8 *b1 = m1->host_ptr + slot->bufs[1].offset_bytes;
    u8 *b2 = m2->host_ptr + slot->bufs[2].offset_bytes;
    if (!is_aligned_ptr(b0 + r.weights_offset_bytes, ARENA_DEFAULT_ALIGN_BYTES) ||
        !is_aligned_ptr(b1, 4u) || !is_aligned_ptr(b2, 4u)) {
        return STATUS_ALIGNMENT_ERROR;
    }
    *w_out = b0 + r.weights_offset_bytes;
    *suh_out = b0 + r.suh_offset_bytes;
    *svh_out = b0 + r.svh_offset_bytes;
    *x_out = reinterpret_cast<const f32 *>(b1);
    *y_out = reinterpret_cast<f32 *>(b2);
    *workers_out = (r.worker_count > 0u && r.worker_count <= q->num_workers)
        ? r.worker_count : q->num_workers;
    return STATUS_OK;
}

static Status sim_exec_prefill_slot(
    const SimDspQueue *q,
    const SimQueueSlot *slot,
    Arena *scratch,
    NpuSimStats *stats,
    htp_resp_packet *resp
) noexcept {
    HL_ASSERT(q != nullptr && slot != nullptr && scratch != nullptr);
    HL_ASSERT(stats != nullptr && resp != nullptr);
    const u8 *w_raw = nullptr;
    const u8 *suh_raw = nullptr;
    const u8 *svh_raw = nullptr;
    const f32 *x_in = nullptr;
    f32 *y_out = nullptr;
    u32 st_dtype = 0u;
    u32 workers = 1u;
    const Status vs = sim_validate_prefill_slot(
        q, slot, &w_raw, &suh_raw, &svh_raw, &x_in, &y_out, &st_dtype, &workers
    );
    if (vs != STATUS_OK) {
        return vs;
    }
    const htp_req_packet &r = slot->req;
    const u64 mark = arena_checkpoint(scratch);
    f32 *suh = static_cast<f32 *>(arena_alloc_aligned(scratch, r.cols_k * 4u, 128u));
    f32 *svh = static_cast<f32 *>(arena_alloc_aligned(scratch, r.rows_n * 4u, 128u));
    (void) hlx_load_scales_f32(suh_raw, r.cols_k, st_dtype, suh);
    (void) hlx_load_scales_f32(svh_raw, r.rows_n, st_dtype, svh);
    NpuSimConfig local_cfg = q->sim_cfg;
    local_cfg.hvx_threads = workers;
    if (r.spoil_mask != 0u) {
        local_cfg.fault = FAULT_SPOIL_WEIGHT_BIT;
        local_cfg.spoil_mask = r.spoil_mask;
    }
    const Status ps = npu_sim_exl3_prefill_fp16(
        &local_cfg, reinterpret_cast<const u32 *>(w_raw), suh, svh, x_in,
        r.batch_m, r.rows_n, r.cols_k, r.bits2, scratch, y_out, stats
    );
    arena_rewind(scratch, mark);
    if (ps == STATUS_OK) {
        const u64 vtcm_need = static_cast<u64>(workers) * (2ULL * exl3_supertile_bytes(r.bits2) +
            static_cast<u64>(EXL3_HMX_SUPERTILE_TILES) * EXL3_HMX_TILE_BYTES + 8192ULL) +
            32ULL * r.cols_k * sizeof(u16);
        const u64 supertiles = static_cast<u64>(r.cols_k / EXL3_SUPERTILE_K) *
            (r.rows_n / EXL3_SUPERTILE_N) * (r.batch_m / EXL3_HMX_TILE_DIM);
        resp->workers_used = workers;
        resp->vtcm_used_kib = static_cast<u32>((vtcm_need + 1023ULL) / 1024ULL);
        resp->dsp_cycles = (supertiles * (r.bits2 * 16ULL + 192ULL)) / workers + 128ULL;
    }
    return ps;
}

static void sim_release_slot_bufs(SimDspQueue *q, const SimQueueSlot *slot) noexcept {
    HL_ASSERT(q != nullptr && slot != nullptr);
    HL_ASSERT(slot->num_bufs <= 3u);
    for (u32 i = 0u; i < slot->num_bufs; ++i) {
        SimMappedBuffer *m = sim_buf_find_mut(q->bufs, slot->bufs[i].fd);
        if (m != nullptr && m->ref_count > 0u) {
            m->ref_count -= 1u;
        }
    }
}

Status sim_queue_pump(
    SimDspQueue *q,
    Arena *scratch,
    NpuSimStats *stats
) noexcept {
    if (q == nullptr || scratch == nullptr || stats == nullptr) {
        return STATUS_INVALID_ARG;
    }
    while (q->req_count > 0u) {
        if (q->resp_count >= HTP_QUEUE_RING_CAP) {
            return STATUS_QUEUE_FULL;
        }
        const SimQueueSlot &slot = q->req_ring[q->req_head];
        htp_resp_packet resp;
        std::memset(&resp, 0, sizeof(resp));
        resp.magic = HTP_QUEUE_MAGIC;
        resp.op = slot.req.op;
        resp.seq_id = slot.req.seq_id;
        resp.extended_va_probe = q->bufs->next_ext_va;
        if (slot.req.op == HTP_OP_PING) {
            resp.workers_used = q->num_workers;
            resp.dsp_cycles = 64ULL;
        } else if (slot.req.op == HTP_OP_SHUTDOWN) {
            resp.workers_used = q->num_workers;
            resp.dsp_cycles = 32ULL;
            q->running = 0u;
        } else if (slot.req.op == HTP_OP_EXL3_GEMV) {
            const Status gs = sim_exec_gemv_slot(q, &slot, scratch, stats, &resp);
            resp.status = static_cast<i32>(gs);
        } else if (slot.req.op == HTP_OP_EXL3_DEQUANT_FP16) {
            const Status ds = sim_exec_dequant_slot(q, &slot, stats, &resp);
            resp.status = static_cast<i32>(ds);
        } else if (slot.req.op == HTP_OP_EXL3_PREFILL_FP16) {
            const Status ps = sim_exec_prefill_slot(q, &slot, scratch, stats, &resp);
            resp.status = static_cast<i32>(ps);
        } else {
            resp.status = static_cast<i32>(STATUS_INVALID_ARG);
        }
        sim_release_slot_bufs(q, &slot);
        q->req_head = (q->req_head + 1u) % HTP_QUEUE_RING_CAP;
        q->req_count -= 1u;
        q->resp_ring[q->resp_tail] = resp;
        q->resp_tail = (q->resp_tail + 1u) % HTP_QUEUE_RING_CAP;
        q->resp_count += 1u;
        q->packets_processed += 1ULL;
        q->total_dsp_cycles += resp.dsp_cycles;
    }
    HL_ASSERT(q->req_count == 0u);
    return STATUS_OK;
}

Status sim_queue_poll_resp(
    SimDspQueue *q,
    htp_resp_packet *resp_out
) noexcept {
    if (q == nullptr || resp_out == nullptr) {
        return STATUS_INVALID_ARG;
    }
    if (q->resp_count == 0u) {
        return STATUS_QUEUE_EMPTY;
    }
    *resp_out = q->resp_ring[q->resp_head];
    q->resp_head = (q->resp_head + 1u) % HTP_QUEUE_RING_CAP;
    q->resp_count -= 1u;
    HL_ASSERT(q->resp_count < HTP_QUEUE_RING_CAP);
    return STATUS_OK;
}

} // namespace hexlight
