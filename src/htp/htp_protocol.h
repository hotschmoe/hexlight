#ifndef HEXLIGHT_HTP_PROTOCOL_H
#define HEXLIGHT_HTP_PROTOCOL_H

/* Shared fixed-width dspqueue wire protocol for Host ARM64, DSP v81, and DST sim. */

#include <stdint.h>

#define HTP_QUEUE_MAGIC 0x484C5131u
#define HTP_RING_MAGIC 0x484C5231u
#define HTP_MAX_WORKERS 8u
#define HTP_MAX_BUFFERS 32u
#define HTP_QUEUE_RING_CAP 16u

#define HTP_REQ_FLAG_INT8_MODE 1u
#define HTP_REQ_FLAG_EXTENDED_MAP 2u
#define HTP_REQ_FLAG_USE_UDMA 4u
#define HTP_REQ_FLAG_UDMA_BYPASS 8u

#define HTP_HMX_TILE_DIM 32u
#define HTP_HMX_TILE_ELEMS 1024u
#define HTP_HMX_TILE_BYTES 2048u
#define HTP_PREFILL_M 32u
#define HTP_VTCM_BUDGET_BYTES (8u * 1024u * 1024u)

enum htp_queue_op {
    HTP_OP_PING = 1u,
    HTP_OP_EXL3_GEMV = 2u,
    HTP_OP_SHUTDOWN = 3u,
    HTP_OP_EXL3_DEQUANT_FP16 = 4u,
    HTP_OP_EXL3_PREFILL_FP16 = 5u,
};

enum htp_scale_dtype {
    HTP_SCALE_F32 = 0u,
    HTP_SCALE_F16 = 8u,
    HTP_SCALE_BF16 = 9u,
};

struct htp_req_packet {
    uint32_t magic;
    uint32_t op;
    uint32_t seq_id;
    uint32_t flags;
    uint32_t rows_n;
    uint32_t cols_k;
    uint32_t bits2;
    uint32_t spoil_mask;
    uint32_t worker_count;
    uint32_t scale_dtype;
    uint32_t batch_m;
    uint32_t reserved0;
    uint64_t weights_offset_bytes;
    uint64_t suh_offset_bytes;
    uint64_t svh_offset_bytes;
};

struct htp_resp_packet {
    uint32_t magic;
    uint32_t op;
    uint32_t seq_id;
    int32_t status;
    uint32_t workers_used;
    uint32_t vtcm_used_kib;
    uint64_t dsp_cycles;
    uint64_t queue_wait_cycles;
    uint64_t extended_va_probe;
};

struct htp_shm_ring {
    volatile uint32_t magic;
    volatile uint32_t dsp_ready;
    volatile uint32_t req_seq;
    volatile uint32_t resp_seq;
    uint32_t vtcm_kib;
    uint32_t active_workers;
    uint64_t extended_va_probe;
    uint8_t pad_req[32];
    struct htp_req_packet req;
    uint8_t pad_resp[56];
    struct htp_resp_packet resp;
    uint8_t pad_end[80];
};

enum htp_hw_bench_op {
    HTP_BENCH_VTCM_READ = 1u,
    HTP_BENCH_VTCM_COPY = 2u,
    HTP_BENCH_VTCM_UDMA_COPY = 3u,
    HTP_BENCH_HVX_DDR_READ = 4u,
    HTP_BENCH_HVX_DDR_WRITE = 5u,
    HTP_BENCH_UDMA_DDR_TO_VTCM = 6u,
    HTP_BENCH_UDMA_VTCM_TO_DDR = 7u,
    HTP_BENCH_UDMA_2D_READ = 8u,
    HTP_BENCH_DELAYED_WINDOW = 9u,
    HTP_BENCH_EXT_MAP_2M = 10u,
    HTP_BENCH_DIRECT_BUF_READ = 11u,
    HTP_BENCH_VGATHER_MUL1 = 12u,
    HTP_BENCH_EXL3_BATCH = 13u,
    HTP_BENCH_HMX_PROBE = 14u,
};

#define HTP_BENCH_FLAG_BYPASS 1u
#define HTP_BENCH_FLAG_L2FETCH 2u
#define HTP_BENCH_FLAG_PRE_INVAL 4u
#define HTP_BENCH_FLAG_CHAIN8 8u
#define HTP_BENCH_FLAG_ALIGN128 16u

struct htp_hw_probe_info {
    int32_t rc_dcvs;
    int32_t rc_hvx;
    int32_t rc_hmx;
    int32_t rc_prot_bus;
    int32_t rc_ddr_perf;
    int32_t hmx_trylock_rc;
    uint32_t clk_freq_hz;
    uint32_t hmx_clk_hz;
    uint32_t max_mips;
    uint32_t dcvs_enabled;
    uint64_t max_bus_bw;
    uint32_t vtcm_total_bytes;
    uint32_t vtcm_avail_bytes;
    uint32_t vtcm_max_multi_bytes;
    uint32_t vtcm_max_single_bytes;
    uint32_t vtcm_page0_sz;
    uint32_t vtcm_page0_cnt;
    uint32_t l2_cachelock_total;
    uint32_t l2_cachelock_avail;
    uint32_t l2tcm_bytes;
    uint32_t crm_preempt_cap;
    uint32_t hmx_spatial;
    uint32_t hmx_depth;
    uint32_t hw_threads_max;
    uint32_t hw_threads_active;
    uint32_t arch_version;
    uint32_t addr_width_32;
    uint32_t addr_width_39;
    uint32_t sid_width_39;
    uint32_t hvx_units;
    uint32_t reserved0;
    uint64_t heap_free_bytes;
    uint64_t heap_used_bytes;
    uint64_t cal_pcycles;
    uint64_t cal_qtimer_ticks;
};

struct htp_hw_bench_cfg {
    uint32_t op;
    uint32_t threads;
    uint32_t chunk_bytes;
    uint32_t total_bytes;
    uint32_t stride_bytes;
    uint32_t iters;
    uint32_t flags;
    uint32_t roi_height;
    int32_t fd_a;
    int32_t fd_b;
    uint64_t map_len;
    uint32_t pad[4];
};

struct htp_hw_bench_res {
    int32_t status;
    int32_t rc_detail;
    uint64_t pcycles;
    uint64_t qtimer_ticks;
    uint64_t bytes_moved;
    uint64_t mmap_qtimer;
    uint64_t munmap_qtimer;
    uint64_t dsp_va;
    uint64_t dsp_pa;
    uint64_t checksum;
    uint64_t aux_u64;
};

#ifdef __cplusplus
static_assert(sizeof(struct htp_req_packet) == 72u, "htp_req_packet must be 72 bytes.");
static_assert(sizeof(struct htp_resp_packet) == 48u, "htp_resp_packet must be 48 bytes.");
static_assert(sizeof(struct htp_shm_ring) == 320u, "htp_shm_ring must be 320 bytes.");
static_assert(sizeof(struct htp_hw_probe_info) == 160u, "htp_hw_probe_info must be 160B.");
static_assert(sizeof(struct htp_hw_bench_cfg) == 64u, "htp_hw_bench_cfg must be 64B.");
static_assert(sizeof(struct htp_hw_bench_res) == 80u, "htp_hw_bench_res must be 80B.");
#else
_Static_assert(sizeof(struct htp_req_packet) == 72u, "htp_req_packet must be 72 bytes.");
_Static_assert(sizeof(struct htp_resp_packet) == 48u, "htp_resp_packet must be 48 bytes.");
_Static_assert(sizeof(struct htp_shm_ring) == 320u, "htp_shm_ring must be 320 bytes.");
_Static_assert(sizeof(struct htp_hw_probe_info) == 160u, "htp_hw_probe_info must be 160B.");
_Static_assert(sizeof(struct htp_hw_bench_cfg) == 64u, "htp_hw_bench_cfg must be 64B.");
_Static_assert(sizeof(struct htp_hw_bench_res) == 80u, "htp_hw_bench_res must be 80B.");
#endif

static inline void htp_partition_sn_range(
    uint32_t sn_count,
    uint32_t num_workers,
    uint32_t worker_id,
    uint32_t *sn_begin_out,
    uint32_t *sn_end_out
) {
    if (sn_begin_out == 0 || sn_end_out == 0) {
        return;
    }
    if (num_workers == 0u || worker_id >= num_workers) {
        *sn_begin_out = 0u;
        *sn_end_out = 0u;
        return;
    }
    const uint32_t base = sn_count / num_workers;
    const uint32_t rem = sn_count % num_workers;
    const uint32_t extra = (worker_id < rem) ? worker_id : rem;
    const uint32_t begin = worker_id * base + extra;
    const uint32_t count = base + ((worker_id < rem) ? 1u : 0u);
    *sn_begin_out = begin;
    *sn_end_out = begin + count;
}

#endif /* HEXLIGHT_HTP_PROTOCOL_H */
