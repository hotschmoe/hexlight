#pragma once

// Pure-core deterministic simulator for Hexagon dspqueue and zero-copy buffer tables.

#include "../core/arena.hpp"
#include "../core/types.hpp"
#include "../htp/htp_protocol.h"
#include "npu_sim.hpp"

namespace hexlight {

inline constexpr u32 SIM_BUF_FLAG_EXTENDED = 1u;

struct SimMappedBuffer {
    u8 *host_ptr;
    u64 size_bytes;
    u64 dsp_va;
    u32 fd;
    u32 ref_count;
    u32 flags;
    u32 in_use;
};

struct SimBufferTable {
    SimMappedBuffer slots[HTP_MAX_BUFFERS];
    u64 next_std_va;
    u64 next_ext_va;
    u32 active_count;
    u32 pad0;
};

struct SimQueueBufRef {
    u32 fd;
    u32 flags;
    u64 offset_bytes;
    u64 size_bytes;
};

struct SimQueueSlot {
    htp_req_packet req;
    SimQueueBufRef bufs[3];
    u32 num_bufs;
    u32 pad0;
};

struct SimDspQueue {
    SimBufferTable *bufs;
    u64 packets_processed;
    u64 total_dsp_cycles;
    SimQueueSlot req_ring[HTP_QUEUE_RING_CAP];
    htp_resp_packet resp_ring[HTP_QUEUE_RING_CAP];
    NpuSimConfig sim_cfg;
    u32 req_head;
    u32 req_tail;
    u32 req_count;
    u32 resp_head;
    u32 resp_tail;
    u32 resp_count;
    u32 num_workers;
    u32 running;
};

void sim_buf_table_init(SimBufferTable *tbl) noexcept;

Status sim_buf_map(
    SimBufferTable *tbl,
    u32 fd,
    u8 *host_ptr,
    u64 size_bytes,
    bool extended_map,
    u64 *dsp_va_out
) noexcept;

Status sim_buf_unmap(SimBufferTable *tbl, u32 fd) noexcept;

const SimMappedBuffer *sim_buf_find(const SimBufferTable *tbl, u32 fd) noexcept;

Status sim_queue_init(
    SimDspQueue *q,
    SimBufferTable *tbl,
    const NpuSimConfig *cfg,
    u32 num_workers
) noexcept;

Status sim_queue_submit(
    SimDspQueue *q,
    const htp_req_packet *req,
    const SimQueueBufRef *bufs,
    u32 num_bufs
) noexcept;

Status sim_queue_pump(
    SimDspQueue *q,
    Arena *scratch,
    NpuSimStats *stats
) noexcept;

Status sim_queue_poll_resp(
    SimDspQueue *q,
    htp_resp_packet *resp_out
) noexcept;

} // namespace hexlight
