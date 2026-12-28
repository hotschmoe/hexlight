// Persistent CDSP dspqueue coordinator and 8-thread QuRT HVX/HMX worker pool.

#include <hexagon_types.h>

#include "hexlight_htp_iface.h"
#include "htp_cdsp_abi.h"
#include "htp_v81_internal.h"

#define HTP_SIG_WORK 1u
#define HTP_SIG_EXIT 2u
#define HTP_SIG_DONE 1u
#define HTP_CB_DRAIN_MAX 16u

typedef struct dspqueue_buffer htp_dq_buf_t;

struct htp_worker_ctx {
    qurt_thread_t tid;
    qurt_anysignal_t wake_sig;
    uint32_t worker_id;
    uint32_t sn_begin;
    uint32_t sn_end;
    uint32_t active;
};

struct htp_queue_ctx {
    dspqueue_t queue;
    qurt_anysignal_t done_sig;
    htp_vtcm_workspace_t *ws;
    unsigned int vtcm_ctx_id;
    uint32_t vtcm_kib;
    struct htp_worker_ctx workers[HTP_MAX_WORKERS];
    const uint8_t *cur_tiles;
    uint16_t *cur_hmx_out;
    float *cur_prefill_y_out;
    uint32_t cur_op;
    uint32_t cur_flags;
    uint32_t cur_rows_n;
    uint32_t cur_cols_k;
    uint32_t cur_bits2;
    uint32_t cur_spoil;
    uint32_t num_workers;
    volatile uint32_t pending;
    volatile uint32_t dq_err;
    volatile uint32_t cb_count;
    uint32_t last_rr;
    uint32_t last_wr;
    uint32_t active;
    uint64_t packets_processed;
    uint64_t total_dsp_cycles;
    uint64_t extended_va_probe;
    struct htp_req_packet cb_req;
    struct dspqueue_buffer cb_bufs[3];
    struct htp_resp_packet cb_resp;
    struct dspqueue_buffer cb_out_buf;
};

typedef struct htp_worker_ctx htp_worker_ctx_t;

__attribute__((aligned(16))) static uint8_t
    g_worker_stacks[HTP_MAX_WORKERS][HTP_WORKER_STACK_BYTES];
static struct htp_queue_ctx g_qctx;

static uint32_t htp_scale_elem_bytes(uint32_t scale_dtype) {
    HTP_ASSERT(scale_dtype == HTP_SCALE_F32 || scale_dtype == 12u ||
               scale_dtype == HTP_SCALE_F16 || scale_dtype == HTP_SCALE_BF16);
    if (scale_dtype == HTP_SCALE_F16 || scale_dtype == HTP_SCALE_BF16) {
        return 2u;
    }
    return 4u;
}

static void htp_worker_run_op(const htp_worker_ctx_t *w) {
    HTP_ASSERT(w != NULL && g_qctx.ws != NULL);
    HTP_ASSERT(w->sn_begin < w->sn_end);
    const uint32_t use_udma =
        (g_qctx.vtcm_kib > 0u && (g_qctx.cur_flags & HTP_REQ_FLAG_USE_UDMA) != 0u) ? 1u : 0u;
    if (g_qctx.cur_op == HTP_OP_EXL3_DEQUANT_FP16) {
        htp_run_sn_range_dequant_fp16_hvx(
            g_qctx.ws, w->worker_id, g_qctx.cur_tiles, g_qctx.cur_rows_n, g_qctx.cur_cols_k,
            g_qctx.cur_bits2, g_qctx.cur_spoil, use_udma, w->sn_begin, w->sn_end,
            g_qctx.cur_hmx_out
        );
    } else if (g_qctx.cur_op == HTP_OP_EXL3_PREFILL_FP16) {
        htp_run_sn_range_prefill_fp16_hvx(
            g_qctx.ws, w->worker_id, g_qctx.cur_tiles, g_qctx.cur_rows_n, g_qctx.cur_cols_k,
            g_qctx.cur_bits2, g_qctx.cur_spoil, use_udma, w->sn_begin, w->sn_end,
            g_qctx.cur_prefill_y_out
        );
    } else if ((g_qctx.cur_flags & HTP_REQ_FLAG_INT8_MODE) != 0u) {
        htp_run_sn_range_i8_hvx(
            g_qctx.ws, w->worker_id, g_qctx.cur_tiles, g_qctx.cur_rows_n, g_qctx.cur_cols_k,
            g_qctx.cur_bits2, g_qctx.cur_spoil, use_udma, w->sn_begin, w->sn_end
        );
    } else {
        htp_run_sn_range_f32_hvx(
            g_qctx.ws, w->worker_id, g_qctx.cur_tiles, g_qctx.cur_rows_n, g_qctx.cur_cols_k,
            g_qctx.cur_bits2, g_qctx.cur_spoil, use_udma, w->sn_begin, w->sn_end
        );
    }
}

static void htp_worker_main(void *arg) {
    struct htp_worker_ctx *w = (struct htp_worker_ctx *) arg;
    HTP_ASSERT(w != NULL && w->worker_id < HTP_MAX_WORKERS);
    for (;;) {
        const unsigned int sigs = qurt_anysignal_wait(&w->wake_sig, HTP_SIG_WORK | HTP_SIG_EXIT);
        (void) qurt_anysignal_clear(&w->wake_sig, sigs);
        if ((sigs & HTP_SIG_EXIT) != 0u) {
            qurt_thread_exit(0);
        }
        if ((sigs & HTP_SIG_WORK) != 0u) {
            if (w->sn_begin < w->sn_end && qurt_hvx_lock(QURT_HVX_MODE_128B) == QURT_EOK) {
                htp_worker_run_op(w);
                (void) qurt_hvx_unlock();
            }
            const uint32_t rem = __atomic_sub_fetch(&g_qctx.pending, 1u, __ATOMIC_ACQ_REL);
            if (rem == 0u) {
                (void) qurt_anysignal_set(&g_qctx.done_sig, HTP_SIG_DONE);
            }
        }
    }
}

static void htp_dispatch_workers(uint32_t sn_count, uint32_t active_w) {
    HTP_ASSERT(active_w >= 1u && active_w <= g_qctx.num_workers);
    HTP_ASSERT(sn_count >= 1u);
    __atomic_store_n(&g_qctx.pending, active_w, __ATOMIC_RELEASE);
    for (uint32_t i = 0u; i < active_w; ++i) {
        htp_partition_sn_range(
            sn_count, active_w, i, &g_qctx.workers[i].sn_begin, &g_qctx.workers[i].sn_end
        );
        (void) qurt_anysignal_set(&g_qctx.workers[i].wake_sig, HTP_SIG_WORK);
    }
    (void) qurt_anysignal_wait(&g_qctx.done_sig, HTP_SIG_DONE);
    (void) qurt_anysignal_clear(&g_qctx.done_sig, HTP_SIG_DONE);
}

static AEEResult htp_validate_queue_gemv(
    const htp_req_packet_t *req,
    uint32_t num_bufs,
    const htp_dq_buf_t *bufs
) {
    HTP_ASSERT(req != NULL && bufs != NULL);
    if (num_bufs != 3u) {
        return AEE_EBADPARM;
    }
    if (bufs[0].ptr == NULL || bufs[1].ptr == NULL || bufs[2].ptr == NULL) {
        return AEE_ENOSUCHMAP;
    }
    if (!htp_valid_bits2(req->bits2) || req->rows_n == 0u || req->rows_n > HTP_MAX_N ||
        (req->rows_n % 64u) != 0u || req->cols_k == 0u || req->cols_k > HTP_MAX_K ||
        (req->cols_k % 128u) != 0u || req->worker_count > HTP_MAX_WORKERS) {
        return AEE_EBADPARM;
    }
    if (req->scale_dtype != HTP_SCALE_F32 && req->scale_dtype != 12u &&
        req->scale_dtype != HTP_SCALE_F16 && req->scale_dtype != HTP_SCALE_BF16) {
        return AEE_EBADPARM;
    }
    const uint64_t w_bytes = (uint64_t) (req->cols_k / 128u) * (req->rows_n / 64u) *
        htp_exl3_supertile_bytes(req->bits2);
    const uint64_t sb = htp_scale_elem_bytes(req->scale_dtype);
    const uint64_t su_bytes = (uint64_t) req->cols_k * sb;
    const uint64_t sv_bytes = (uint64_t) req->rows_n * sb;
    if (req->weights_offset_bytes > bufs[0].size ||
        w_bytes > bufs[0].size - req->weights_offset_bytes ||
        req->suh_offset_bytes > bufs[0].size ||
        su_bytes > bufs[0].size - req->suh_offset_bytes ||
        req->svh_offset_bytes > bufs[0].size ||
        sv_bytes > bufs[0].size - req->svh_offset_bytes ||
        bufs[1].size < (uint64_t) req->cols_k * 4ULL ||
        bufs[2].size < (uint64_t) req->rows_n * 4ULL) {
        return AEE_EBADPARM;
    }
    const uintptr_t w_addr = (uintptr_t) bufs[0].ptr + (uintptr_t) req->weights_offset_bytes;
    if ((w_addr & 127u) != 0u) {
        return AEE_EBADPARM;
    }
    HTP_ASSERT(w_bytes > 0u);
    return AEE_SUCCESS;
}

static AEEResult htp_exec_queue_gemv(
    const htp_req_packet_t *req,
    uint32_t num_bufs,
    const htp_dq_buf_t *bufs,
    uint32_t *workers_used_out
) {
    HTP_ASSERT(req != NULL && bufs != NULL && workers_used_out != NULL);
    const AEEResult valid = htp_validate_queue_gemv(req, num_bufs, bufs);
    if (valid != AEE_SUCCESS) {
        *workers_used_out = 0u;
        return valid;
    }
    const uint8_t *b0 = (const uint8_t *) bufs[0].ptr;
    const float *x_in = (const float *) bufs[1].ptr;
    float *y_out = (float *) bufs[2].ptr;
    const uint32_t active_w = (req->worker_count > 0u && req->worker_count <= g_qctx.num_workers)
        ? req->worker_count : g_qctx.num_workers;
    htp_prepare_x_rot_scales(
        g_qctx.ws, req->cols_k, req->scale_dtype, x_in, b0 + req->suh_offset_bytes
    );
    if (req->bits2 != HTP_BITS2_Q4LH) {
        htp_build_bit_windows_nk(req->bits2, g_qctx.ws->windows_nk);
    }

    g_qctx.cur_op = HTP_OP_EXL3_GEMV;
    g_qctx.cur_flags = req->flags;
    g_qctx.cur_tiles = b0 + (uintptr_t) req->weights_offset_bytes;
    g_qctx.cur_rows_n = req->rows_n;
    g_qctx.cur_cols_k = req->cols_k;
    g_qctx.cur_bits2 = req->bits2;
    g_qctx.cur_spoil = req->spoil_mask;
    htp_dispatch_workers(req->rows_n / 64u, active_w);
    htp_finish_output_scales(
        g_qctx.ws->y_pre, req->rows_n, req->scale_dtype, b0 + req->svh_offset_bytes, y_out
    );
    *workers_used_out = active_w;
    HTP_ASSERT(active_w >= 1u && active_w <= HTP_MAX_WORKERS);
    return AEE_SUCCESS;
}

static AEEResult htp_validate_queue_dequant(
    const htp_req_packet_t *req,
    uint32_t num_bufs,
    const htp_dq_buf_t *bufs
) {
    HTP_ASSERT(req != NULL && bufs != NULL);
    if (num_bufs != 2u) {
        return AEE_EBADPARM;
    }
    if (bufs[0].ptr == NULL || bufs[1].ptr == NULL) {
        return AEE_ENOSUCHMAP;
    }
    if (!htp_valid_bits2(req->bits2) || req->rows_n == 0u || req->rows_n > HTP_MAX_N ||
        (req->rows_n % 64u) != 0u || req->cols_k == 0u || req->cols_k > HTP_MAX_K ||
        (req->cols_k % 128u) != 0u || req->worker_count > HTP_MAX_WORKERS) {
        return AEE_EBADPARM;
    }
    const uint64_t w_bytes = (uint64_t) (req->cols_k / 128u) * (req->rows_n / 64u) *
        htp_exl3_supertile_bytes(req->bits2);
    const uint64_t out_bytes = (uint64_t) req->rows_n * req->cols_k * 2ULL;
    if (req->weights_offset_bytes > bufs[0].size ||
        w_bytes > bufs[0].size - req->weights_offset_bytes ||
        bufs[1].size < out_bytes) {
        return AEE_EBADPARM;
    }
    const uintptr_t w_addr = (uintptr_t) bufs[0].ptr + (uintptr_t) req->weights_offset_bytes;
    if ((w_addr & 127u) != 0u || (((uintptr_t) bufs[1].ptr) & 127u) != 0u) {
        return AEE_EBADPARM;
    }
    HTP_ASSERT(out_bytes >= 16384u);
    return AEE_SUCCESS;
}

static AEEResult htp_exec_queue_dequant_fp16(
    const htp_req_packet_t *req,
    uint32_t num_bufs,
    const htp_dq_buf_t *bufs,
    uint32_t *workers_used_out
) {
    HTP_ASSERT(req != NULL && bufs != NULL && workers_used_out != NULL);
    const AEEResult valid = htp_validate_queue_dequant(req, num_bufs, bufs);
    if (valid != AEE_SUCCESS) {
        *workers_used_out = 0u;
        return valid;
    }
    const uint32_t active_w = (req->worker_count > 0u && req->worker_count <= g_qctx.num_workers)
        ? req->worker_count : g_qctx.num_workers;
    if (req->bits2 != HTP_BITS2_Q4LH) {
        htp_build_bit_windows_nk(req->bits2, g_qctx.ws->windows_nk);
    }
    g_qctx.cur_op = HTP_OP_EXL3_DEQUANT_FP16;
    g_qctx.cur_flags = req->flags;
    g_qctx.cur_tiles = (const uint8_t *) bufs[0].ptr + (uintptr_t) req->weights_offset_bytes;
    g_qctx.cur_hmx_out = (uint16_t *) bufs[1].ptr;
    g_qctx.cur_rows_n = req->rows_n;
    g_qctx.cur_cols_k = req->cols_k;
    g_qctx.cur_bits2 = req->bits2;
    g_qctx.cur_spoil = req->spoil_mask;
    htp_dispatch_workers(req->rows_n / 64u, active_w);
    *workers_used_out = active_w;
    HTP_ASSERT(active_w >= 1u && active_w <= HTP_MAX_WORKERS);
    return AEE_SUCCESS;
}

static AEEResult htp_validate_queue_prefill(
    const htp_req_packet_t *req,
    uint32_t num_bufs,
    const htp_dq_buf_t *bufs
) {
    HTP_ASSERT(req != NULL && bufs != NULL);
    if (num_bufs != 3u) {
        return AEE_EBADPARM;
    }
    if (bufs[0].ptr == NULL || bufs[1].ptr == NULL || bufs[2].ptr == NULL) {
        return AEE_ENOSUCHMAP;
    }
    if (!htp_valid_bits2(req->bits2) || req->batch_m == 0u ||
        (req->batch_m % HTP_PREFILL_M) != 0u || req->rows_n == 0u || req->rows_n > HTP_MAX_N ||
        (req->rows_n % 64u) != 0u || req->cols_k == 0u || req->cols_k > HTP_MAX_PREFILL_K ||
        (req->cols_k % 128u) != 0u || req->worker_count > HTP_MAX_WORKERS) {
        return AEE_EBADPARM;
    }
    if (req->scale_dtype != HTP_SCALE_F32 && req->scale_dtype != 12u &&
        req->scale_dtype != HTP_SCALE_F16 && req->scale_dtype != HTP_SCALE_BF16) {
        return AEE_EBADPARM;
    }
    const uint64_t w_bytes = (uint64_t) (req->cols_k / 128u) * (req->rows_n / 64u) *
        htp_exl3_supertile_bytes(req->bits2);
    const uint64_t sb = htp_scale_elem_bytes(req->scale_dtype);
    if (req->weights_offset_bytes > bufs[0].size ||
        w_bytes > bufs[0].size - req->weights_offset_bytes ||
        req->suh_offset_bytes > bufs[0].size ||
        (uint64_t) req->cols_k * sb > bufs[0].size - req->suh_offset_bytes ||
        req->svh_offset_bytes > bufs[0].size ||
        (uint64_t) req->rows_n * sb > bufs[0].size - req->svh_offset_bytes ||
        bufs[1].size < (uint64_t) req->batch_m * req->cols_k * 4ULL ||
        bufs[2].size < (uint64_t) req->batch_m * req->rows_n * 4ULL) {
        return AEE_EBADPARM;
    }
    const uintptr_t w_addr = (uintptr_t) bufs[0].ptr + (uintptr_t) req->weights_offset_bytes;
    if ((w_addr & 127u) != 0u) {
        return AEE_EBADPARM;
    }
    HTP_ASSERT(w_bytes > 0u);
    return AEE_SUCCESS;
}

static AEEResult htp_exec_queue_prefill_fp16(
    const htp_req_packet_t *req,
    uint32_t num_bufs,
    const htp_dq_buf_t *bufs,
    uint32_t *workers_used_out
) {
    HTP_ASSERT(req != NULL && bufs != NULL && workers_used_out != NULL);
    const AEEResult valid = htp_validate_queue_prefill(req, num_bufs, bufs);
    if (valid != AEE_SUCCESS) {
        *workers_used_out = 0u;
        return valid;
    }
    const uint8_t *b0 = (const uint8_t *) bufs[0].ptr;
    const float *x_in = (const float *) bufs[1].ptr;
    float *y_out = (float *) bufs[2].ptr;
    const uint32_t active_w = (req->worker_count > 0u && req->worker_count <= g_qctx.num_workers)
        ? req->worker_count : g_qctx.num_workers;
    if (req->bits2 != HTP_BITS2_Q4LH) {
        htp_build_bit_windows_nk(req->bits2, g_qctx.ws->windows_nk);
    }
    g_qctx.cur_op = HTP_OP_EXL3_PREFILL_FP16;
    g_qctx.cur_flags = req->flags;
    g_qctx.cur_tiles = b0 + (uintptr_t) req->weights_offset_bytes;
    g_qctx.cur_rows_n = req->rows_n;
    g_qctx.cur_cols_k = req->cols_k;
    g_qctx.cur_bits2 = req->bits2;
    g_qctx.cur_spoil = req->spoil_mask;
    for (uint32_t m0 = 0u; m0 < req->batch_m; m0 += HTP_PREFILL_M) {
        htp_prepare_prefill_x_f16(
            g_qctx.ws, req->cols_k, req->scale_dtype, x_in + (uint64_t) m0 * req->cols_k,
            b0 + req->suh_offset_bytes
        );
        g_qctx.cur_prefill_y_out = y_out + (uint64_t) m0 * req->rows_n;
        htp_dispatch_workers(req->rows_n / 64u, active_w);
        htp_finish_prefill_output_scales(
            g_qctx.cur_prefill_y_out, req->rows_n, req->scale_dtype,
            b0 + req->svh_offset_bytes, g_qctx.cur_prefill_y_out
        );
    }
    *workers_used_out = active_w;
    HTP_ASSERT(active_w >= 1u && active_w <= HTP_MAX_WORKERS);
    return AEE_SUCCESS;
}

static int htp_is_wouldblock(AEEResult r) {
    HTP_ASSERT(AEE_EWOULDBLOCK == 516);
    HTP_ASSERT(sizeof(AEEResult) == 4u);
    return (r == (AEEResult) AEE_EWOULDBLOCK) ||
        ((uint32_t) r == (uint32_t) (AEE_EOFFSET + AEE_EWOULDBLOCK));
}

static uint32_t htp_dispatch_packet_op(
    const htp_req_packet_t *req,
    uint32_t num_bufs,
    const htp_dq_buf_t *bufs,
    htp_resp_packet_t *resp,
    htp_dq_buf_t *out_buf,
    uint32_t *should_exit
) {
    HTP_ASSERT(req != NULL && resp != NULL && out_buf != NULL && should_exit != NULL);
    HTP_ASSERT(bufs != NULL || num_bufs == 0u);
    uint32_t out_cnt = 0u;
    if (req->magic != HTP_QUEUE_MAGIC) {
        resp->status = AEE_EBADPARM;
    } else if (req->op == HTP_OP_PING) {
        resp->workers_used = g_qctx.num_workers;
        resp->status = AEE_SUCCESS;
    } else if (req->op == HTP_OP_SHUTDOWN) {
        resp->workers_used = g_qctx.num_workers;
        resp->status = AEE_SUCCESS;
        *should_exit = 1u;
    } else if (req->op == HTP_OP_EXL3_GEMV) {
        resp->status = htp_exec_queue_gemv(req, num_bufs, bufs, &resp->workers_used);
        if (resp->status == AEE_SUCCESS && num_bufs == 3u) {
            *out_buf = bufs[2];
            out_buf->size = req->rows_n * (uint32_t) sizeof(float);
            out_cnt = 1u;
        }
    } else if (req->op == HTP_OP_EXL3_DEQUANT_FP16) {
        resp->status = htp_exec_queue_dequant_fp16(req, num_bufs, bufs, &resp->workers_used);
        if (resp->status == AEE_SUCCESS && num_bufs == 2u) {
            *out_buf = bufs[1];
            out_buf->size = req->rows_n * req->cols_k * (uint32_t) sizeof(uint16_t);
            out_cnt = 1u;
        }
    } else if (req->op == HTP_OP_EXL3_PREFILL_FP16) {
        resp->status = htp_exec_queue_prefill_fp16(req, num_bufs, bufs, &resp->workers_used);
        if (resp->status == AEE_SUCCESS && num_bufs == 3u) {
            *out_buf = bufs[2];
            out_buf->size = req->batch_m * req->rows_n * (uint32_t) sizeof(float);
            out_cnt = 1u;
        }
    } else {
        resp->status = AEE_EBADPARM;
    }
    return out_cnt;
}

static void htp_coord_handle_packet(
    dspqueue_t queue,
    const htp_req_packet_t *req,
    uint32_t num_bufs,
    const htp_dq_buf_t *bufs,
    uint32_t *should_exit
) {
    HTP_ASSERT(queue != NULL && req != NULL && should_exit != NULL);
    HTP_ASSERT(g_qctx.ws != NULL);
    const uint64_t c0 = HAP_perf_get_pcycles();
    htp_resp_packet_t *resp = &g_qctx.cb_resp;
    memset(resp, 0, sizeof(*resp));
    resp->magic = HTP_QUEUE_MAGIC;
    resp->op = req->op;
    resp->seq_id = req->seq_id;
    resp->vtcm_used_kib = g_qctx.vtcm_kib;
    resp->queue_wait_cycles = 0ULL;
    resp->extended_va_probe = g_qctx.extended_va_probe;

    htp_dq_buf_t *out_buf = &g_qctx.cb_out_buf;
    memset(out_buf, 0, sizeof(*out_buf));
    const uint32_t out_buf_cnt =
        htp_dispatch_packet_op(req, num_bufs, bufs, resp, out_buf, should_exit);
    if (out_buf_cnt > 0u) {
        out_buf->flags = DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER |
            DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT;
    }
    resp->dsp_cycles = HAP_perf_get_pcycles() - c0;
    g_qctx.packets_processed += 1ULL;
    g_qctx.total_dsp_cycles += resp->dsp_cycles;
    AEEResult wr = dspqueue_write_noblock(
        queue, 0u, out_buf_cnt, (out_buf_cnt > 0u) ? out_buf : NULL,
        (uint32_t) sizeof(*resp), (const uint8_t *) resp
    );
    for (uint32_t spin = 0u; spin < 10000u && htp_is_wouldblock(wr); ++spin) {
        wr = dspqueue_write_noblock(
            queue, 0u, out_buf_cnt, (out_buf_cnt > 0u) ? out_buf : NULL,
            (uint32_t) sizeof(*resp), (const uint8_t *) resp
        );
    }
    if (wr != AEE_SUCCESS) {
        g_qctx.last_wr = (uint32_t) wr;
    }
}

static void htp_dq_packet_cb(dspqueue_t queue, AEEResult error, void *ctx) {
    (void) ctx;
    HTP_ASSERT(queue != NULL);
    HTP_ASSERT(HTP_CB_DRAIN_MAX == 16u);
    (void) __atomic_add_fetch(&g_qctx.cb_count, 1u, __ATOMIC_RELAXED);
    if (error != AEE_SUCCESS) {
        g_qctx.last_rr = (uint32_t) error;
    }
    if (__atomic_load_n(&g_qctx.dq_err, __ATOMIC_ACQUIRE) != 0u) {
        return;
    }
    for (uint32_t iter = 0u; iter < HTP_CB_DRAIN_MAX; ++iter) {
        uint32_t flags = 0u;
        uint32_t num_bufs = 0u;
        uint32_t msg_len = 0u;
        const AEEResult rr = dspqueue_read_noblock(
            queue, &flags, 3u, &num_bufs, g_qctx.cb_bufs,
            (uint32_t) sizeof(g_qctx.cb_req), &msg_len, (uint8_t *) &g_qctx.cb_req
        );
        if (htp_is_wouldblock(rr)) {
            break;
        }
        if (rr != AEE_SUCCESS) {
            g_qctx.last_rr = (uint32_t) rr;
            break;
        }
        (void) flags;
        if (msg_len != (uint32_t) sizeof(g_qctx.cb_req)) {
            continue;
        }
        uint32_t should_exit = 0u;
        htp_coord_handle_packet(
            queue, &g_qctx.cb_req, num_bufs, g_qctx.cb_bufs, &should_exit
        );
        if (should_exit != 0u) {
            __atomic_store_n(&g_qctx.dq_err, 1u, __ATOMIC_RELEASE);
            break;
        }
    }
}

static void htp_dq_error_cb(dspqueue_t queue, AEEResult error, void *ctx) {
    (void) error;
    (void) ctx;
    HTP_ASSERT(queue != NULL);
    HTP_ASSERT(HTP_CB_DRAIN_MAX == 16u);
    __atomic_store_n(&g_qctx.dq_err, 1u, __ATOMIC_RELEASE);
}

static uint64_t htp_probe_extended_va(void) {
    HAP_mem_req_payload_t req;
    memset(&req, 0, sizeof(req));
    req.request_id = HAP_RESERVE_VA;
    req.reserve.len = 64ULL * 1024ULL;
    req.reserve.prot = HAP_PROT_READ | HAP_PROT_WRITE;
    req.reserve.flags = HAP_MEM_FLAGS_EXTENDED_MAP;
    if (HAP_mem_request(&req) != AEE_SUCCESS) {
        return 0ULL;
    }
    const uint64_t probed = req.reserve.dsp_va;
    HAP_mem_req_payload_t unreq;
    memset(&unreq, 0, sizeof(unreq));
    unreq.request_id = HAP_UNRESERVE_VA;
    unreq.unreserve.dsp_va = probed;
    unreq.unreserve.len = 64ULL * 1024ULL;
    (void) HAP_mem_request(&unreq);
    HTP_ASSERT(sizeof(req.reserve.dsp_va) == 8u);
    return probed;
}

static AEEResult htp_spawn_thread(
    qurt_thread_t *tid_out,
    const char *name,
    void *stack_addr,
    int prio,
    void (*entry)(void *),
    void *arg
) {
    HTP_ASSERT(tid_out != NULL && name != NULL);
    HTP_ASSERT(stack_addr != NULL && entry != NULL);
    qurt_thread_attr_t attr;
    qurt_thread_attr_init(&attr);
    qurt_thread_attr_set_name(&attr, name);
    qurt_thread_attr_set_stack_addr(&attr, stack_addr);
    qurt_thread_attr_set_stack_size(&attr, HTP_WORKER_STACK_BYTES);
    qurt_thread_attr_set_detachstate(&attr, QURT_THREAD_ATTR_CREATE_JOINABLE);
    qurt_thread_attr_set_priority(&attr, (unsigned short) prio);
    return (qurt_thread_create(tid_out, &attr, entry, arg) == QURT_EOK)
        ? AEE_SUCCESS : AEE_EFAILED;
}

static void htp_cleanup_workers(uint32_t count) {
    HTP_ASSERT(count <= HTP_MAX_WORKERS);
    for (uint32_t i = 0u; i < count; ++i) {
        if (g_qctx.workers[i].active != 0u) {
            int jst = 0;
            (void) qurt_anysignal_set(&g_qctx.workers[i].wake_sig, HTP_SIG_EXIT);
            (void) qurt_thread_join(g_qctx.workers[i].tid, &jst);
            qurt_anysignal_destroy(&g_qctx.workers[i].wake_sig);
            g_qctx.workers[i].active = 0u;
        }
    }
    HTP_ASSERT(count == 0u || g_qctx.workers[0].active == 0u);
}

AEEResult hexlight_htp_queue_start(
    remote_handle64 h,
    uint64_t queue_id,
    uint32_t num_workers,
    uint32_t *active_workers,
    uint64_t *extended_va_probe
) {
    (void) h;
    if (active_workers == NULL || extended_va_probe == NULL ||
        num_workers == 0u || num_workers > HTP_MAX_WORKERS) {
        return AEE_EBADPARM;
    }
    if (g_qctx.active != 0u) {
        return AEE_EITEMBUSY;
    }
    memset(&g_qctx, 0, sizeof(g_qctx));
    g_qctx.ws = htp_vtcm_acquire(&g_qctx.vtcm_ctx_id, &g_qctx.vtcm_kib);
    g_qctx.num_workers = num_workers;
    g_qctx.extended_va_probe = htp_probe_extended_va();
    qurt_anysignal_init(&g_qctx.done_sig);
    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    prio = (prio < 1) ? 64 : ((prio > 254) ? 254 : prio);
    for (uint32_t i = 0u; i < num_workers; ++i) {
        char wname[16];
        memcpy(wname, "hl_w0", 6u);
        wname[4] = (char) ('0' + i);
        g_qctx.workers[i].worker_id = i;
        qurt_anysignal_init(&g_qctx.workers[i].wake_sig);
        if (htp_spawn_thread(
                &g_qctx.workers[i].tid, wname, g_worker_stacks[i], prio,
                htp_worker_main, &g_qctx.workers[i]
            ) != AEE_SUCCESS) {
            qurt_anysignal_destroy(&g_qctx.workers[i].wake_sig);
            htp_cleanup_workers(i);
            qurt_anysignal_destroy(&g_qctx.done_sig);
            htp_vtcm_release(g_qctx.vtcm_ctx_id);
            memset(&g_qctx, 0, sizeof(g_qctx));
            return AEE_EQURTTHREADCREATE;
        }
        g_qctx.workers[i].active = 1u;
    }
    const AEEResult ir = dspqueue_import(
        queue_id, htp_dq_packet_cb, htp_dq_error_cb, NULL, &g_qctx.queue
    );
    if (ir != AEE_SUCCESS) {
        htp_cleanup_workers(num_workers);
        qurt_anysignal_destroy(&g_qctx.done_sig);
        htp_vtcm_release(g_qctx.vtcm_ctx_id);
        memset(&g_qctx, 0, sizeof(g_qctx));
        return ir;
    }
    g_qctx.active = 1u;
    *active_workers = num_workers;
    *extended_va_probe = g_qctx.extended_va_probe;
    HTP_ASSERT(g_qctx.active == 1u);
    HTP_ASSERT(g_qctx.ws != NULL);
    return AEE_SUCCESS;
}

AEEResult hexlight_htp_queue_stop(
    remote_handle64 h,
    uint64_t *packets_processed,
    uint64_t *total_dsp_cycles
) {
    (void) h;
    if (packets_processed == NULL || total_dsp_cycles == NULL) {
        return AEE_EBADPARM;
    }
    if (g_qctx.active == 0u) {
        *packets_processed = 0ULL;
        *total_dsp_cycles = 0ULL;
        return AEE_SUCCESS;
    }
    __atomic_store_n(&g_qctx.dq_err, 1u, __ATOMIC_RELEASE);
    if (g_qctx.queue != NULL) {
        (void) dspqueue_close(g_qctx.queue);
        g_qctx.queue = NULL;
    }
    htp_cleanup_workers(g_qctx.num_workers);
    qurt_anysignal_destroy(&g_qctx.done_sig);
    htp_vtcm_release(g_qctx.vtcm_ctx_id);
    *packets_processed = g_qctx.packets_processed;
    if (g_qctx.last_wr != 0u || g_qctx.packets_processed == 0ULL) {
        const uint32_t cbc = __atomic_load_n(&g_qctx.cb_count, __ATOMIC_RELAXED);
        *total_dsp_cycles = ((uint64_t) (cbc & 0xFFFFu) << 48u) |
            ((uint64_t) (g_qctx.last_wr & 0xFFFFu) << 32u) | (uint64_t) g_qctx.last_rr;
    } else {
        *total_dsp_cycles = g_qctx.total_dsp_cycles;
    }
    memset(&g_qctx, 0, sizeof(g_qctx));
    HTP_ASSERT(g_qctx.active == 0u);
    HTP_ASSERT(g_qctx.queue == NULL);
    return AEE_SUCCESS;
}

void htp_queue_force_stop(void) {
    HTP_ASSERT(HTP_MAX_WORKERS == 8u);
    if (g_qctx.active == 0u) {
        return;
    }
    uint64_t pkts = 0ULL;
    uint64_t cyc = 0ULL;
    (void) hexlight_htp_queue_stop(0, &pkts, &cyc);
    HTP_ASSERT(g_qctx.active == 0u);
}

AEEResult hexlight_htp_map_fd_extended(
    remote_handle64 h,
    int32_t fd,
    uint64_t len_bytes,
    uint64_t *dsp_va
) {
    (void) h;
    if (dsp_va == NULL || fd < 0 || len_bytes == 0ULL) {
        return AEE_EBADPARM;
    }
    HAP_mem_req_payload_t req;
    memset(&req, 0, sizeof(req));
    req.request_id = HAP_MEM_MAP;
    req.mmap.addr = 0ULL;
    req.mmap.len = len_bytes;
    req.mmap.prot = HAP_PROT_READ | HAP_PROT_WRITE | HAP_MEM_CACHE_WRITEBACK;
    req.mmap.flags = HAP_MEM_FLAGS_EXTENDED_MAP;
    req.mmap.fd = (int) fd;
    const int rc = HAP_mem_request(&req);
    *dsp_va = (rc == AEE_SUCCESS) ? req.mmap.dsp_va : 0ULL;
    HTP_ASSERT(sizeof(req.mmap.dsp_va) == 8u);
    return rc;
}

AEEResult hexlight_htp_unmap_fd_extended(
    remote_handle64 h,
    uint64_t dsp_va,
    uint64_t len_bytes
) {
    (void) h;
    if (dsp_va == 0ULL || len_bytes == 0ULL) {
        return AEE_EBADPARM;
    }
    HAP_mem_req_payload_t req;
    memset(&req, 0, sizeof(req));
    req.request_id = HAP_MEM_UNMAP;
    req.munmap.dsp_va = dsp_va;
    req.munmap.len = len_bytes;
    HTP_ASSERT(req.munmap.len > 0ULL);
    return HAP_mem_request(&req);
}

static void htp_ring_cache_clean(const void *ptr, uint32_t bytes, qurt_mem_cache_op_t op) {
    HTP_ASSERT(ptr != NULL && bytes > 0u);
    HTP_ASSERT(sizeof(uintptr_t) == 4u);
    (void) qurt_mem_cache_clean((uint32_t) (uintptr_t) ptr, bytes, op, QURT_MEM_DCACHE);
}

static void htp_ring_invalidate_inputs(
    const htp_req_packet_t *req,
    const uint8_t *w_buf,
    uint32_t w_len,
    const uint8_t *x_buf,
    uint32_t x_len
) {
    HTP_ASSERT(req != NULL && w_buf != NULL && x_buf != NULL);
    HTP_ASSERT(w_len > 0u && x_len > 0u);
    if (req->op != HTP_OP_EXL3_GEMV && req->op != HTP_OP_EXL3_DEQUANT_FP16 &&
        req->op != HTP_OP_EXL3_PREFILL_FP16) {
        return;
    }
    uint64_t w_span = w_len;
    if (htp_valid_bits2(req->bits2) && (req->rows_n % 64u) == 0u &&
        (req->cols_k % 128u) == 0u) {
        const uint64_t end_off = req->weights_offset_bytes +
            (uint64_t) (req->cols_k / 128u) * (req->rows_n / 64u) *
            htp_exl3_supertile_bytes(req->bits2);
        const uint64_t suh_end = req->suh_offset_bytes + (uint64_t) req->cols_k * 4ULL;
        const uint64_t svh_end = req->svh_offset_bytes + (uint64_t) req->rows_n * 4ULL;
        w_span = (suh_end > end_off) ? suh_end : end_off;
        if (svh_end > w_span) {
            w_span = svh_end;
        }
        if (w_span > w_len) {
            w_span = w_len;
        }
    }
    htp_ring_cache_clean(w_buf, (uint32_t) w_span, QURT_MEM_CACHE_INVALIDATE);
    if (req->op == HTP_OP_EXL3_GEMV || req->op == HTP_OP_EXL3_PREFILL_FP16) {
        const uint64_t m = (req->op == HTP_OP_EXL3_PREFILL_FP16 && req->batch_m > 0u)
            ? req->batch_m : 1ULL;
        uint64_t x_span = m * req->cols_k * 4ULL;
        if (x_span == 0ULL || x_span > x_len) {
            x_span = x_len;
        }
        htp_ring_cache_clean(x_buf, (uint32_t) x_span, QURT_MEM_CACHE_INVALIDATE);
    }
}

static void htp_ring_exec_one(
    struct htp_shm_ring *ring,
    uint32_t cur_seq,
    const uint8_t *w_buf,
    uint32_t w_len,
    const uint8_t *x_buf,
    uint32_t x_len,
    uint8_t *y_buf,
    uint32_t y_len,
    uint32_t *should_exit
) {
    HTP_ASSERT(ring != NULL && w_buf != NULL && x_buf != NULL && y_buf != NULL);
    HTP_ASSERT(should_exit != NULL);
    const htp_req_packet_t req = ring->req;
    htp_dq_buf_t bufs[3];
    memset(bufs, 0, sizeof(bufs));
    bufs[0].ptr = (void *) w_buf;
    bufs[0].size = w_len;
    uint32_t num_bufs = 3u;
    if (req.op == HTP_OP_EXL3_DEQUANT_FP16) {
        bufs[1].ptr = (void *) y_buf;
        bufs[1].size = y_len;
        num_bufs = 2u;
    } else {
        bufs[1].ptr = (void *) x_buf;
        bufs[1].size = x_len;
        bufs[2].ptr = (void *) y_buf;
        bufs[2].size = y_len;
    }
    htp_ring_invalidate_inputs(&req, w_buf, w_len, x_buf, x_len);
    const uint64_t c0 = HAP_perf_get_pcycles();
    htp_resp_packet_t resp;
    memset(&resp, 0, sizeof(resp));
    resp.magic = HTP_QUEUE_MAGIC;
    resp.op = req.op;
    resp.seq_id = req.seq_id;
    resp.vtcm_used_kib = g_qctx.vtcm_kib;
    resp.extended_va_probe = g_qctx.extended_va_probe;
    htp_dq_buf_t out_buf;
    memset(&out_buf, 0, sizeof(out_buf));
    const uint32_t out_cnt =
        htp_dispatch_packet_op(&req, num_bufs, bufs, &resp, &out_buf, should_exit);
    if (out_cnt > 0u && out_buf.ptr != NULL && out_buf.size > 0u) {
        htp_ring_cache_clean(out_buf.ptr, out_buf.size, QURT_MEM_CACHE_FLUSH_INVALIDATE);
    }
    resp.dsp_cycles = HAP_perf_get_pcycles() - c0;
    g_qctx.packets_processed += 1ULL;
    g_qctx.total_dsp_cycles += resp.dsp_cycles;
    ring->resp = resp;
    htp_ring_cache_clean(
        &ring->resp, (uint32_t) sizeof(ring->resp), QURT_MEM_CACHE_FLUSH_INVALIDATE
    );
    __atomic_store_n(&ring->resp_seq, cur_seq, __ATOMIC_RELEASE);
    htp_ring_cache_clean(ring, 64u, QURT_MEM_CACHE_FLUSH_INVALIDATE);
}

static AEEResult htp_ring_init_workers(uint32_t num_workers) {
    HTP_ASSERT(num_workers >= 1u && num_workers <= HTP_MAX_WORKERS);
    HTP_ASSERT(g_qctx.active == 0u);
    memset(&g_qctx, 0, sizeof(g_qctx));
    g_qctx.ws = htp_vtcm_acquire(&g_qctx.vtcm_ctx_id, &g_qctx.vtcm_kib);
    g_qctx.num_workers = num_workers;
    g_qctx.extended_va_probe = htp_probe_extended_va();
    qurt_anysignal_init(&g_qctx.done_sig);
    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    prio = (prio < 1) ? 64 : ((prio > 254) ? 254 : prio);
    for (uint32_t i = 0u; i < num_workers; ++i) {
        char wname[16];
        memcpy(wname, "hl_w0", 6u);
        wname[4] = (char) ('0' + i);
        g_qctx.workers[i].worker_id = i;
        qurt_anysignal_init(&g_qctx.workers[i].wake_sig);
        if (htp_spawn_thread(
                &g_qctx.workers[i].tid, wname, g_worker_stacks[i], prio,
                htp_worker_main, &g_qctx.workers[i]
            ) != AEE_SUCCESS) {
            qurt_anysignal_destroy(&g_qctx.workers[i].wake_sig);
            htp_cleanup_workers(i);
            qurt_anysignal_destroy(&g_qctx.done_sig);
            htp_vtcm_release(g_qctx.vtcm_ctx_id);
            memset(&g_qctx, 0, sizeof(g_qctx));
            return AEE_EQURTTHREADCREATE;
        }
        g_qctx.workers[i].active = 1u;
    }
    g_qctx.active = 1u;
    return AEE_SUCCESS;
}

AEEResult hexlight_htp_ring_run(
    remote_handle64 h,
    uint32_t num_workers,
    uint8_t *ring_ctrl,
    int ring_ctrlLen,
    const uint8_t *w_buf,
    int w_bufLen,
    const uint8_t *x_buf,
    int x_bufLen,
    uint8_t *y_buf,
    int y_bufLen,
    uint64_t *packets_processed,
    uint64_t *total_dsp_cycles
) {
    (void) h;
    if (ring_ctrl == NULL || w_buf == NULL || x_buf == NULL || y_buf == NULL ||
        packets_processed == NULL || total_dsp_cycles == NULL ||
        ring_ctrlLen < (int) sizeof(struct htp_shm_ring) ||
        w_bufLen <= 0 || x_bufLen <= 0 || y_bufLen <= 0 ||
        num_workers == 0u || num_workers > HTP_MAX_WORKERS) {
        return AEE_EBADPARM;
    }
    if (g_qctx.active != 0u) {
        return AEE_EITEMBUSY;
    }
    const AEEResult init_rc = htp_ring_init_workers(num_workers);
    if (init_rc != AEE_SUCCESS) {
        return init_rc;
    }
    struct htp_shm_ring *ring = (struct htp_shm_ring *) ring_ctrl;
    memset(ring, 0, sizeof(*ring));
    ring->magic = HTP_RING_MAGIC;
    ring->vtcm_kib = g_qctx.vtcm_kib;
    ring->active_workers = num_workers;
    ring->extended_va_probe = g_qctx.extended_va_probe;
    __atomic_store_n(&ring->dsp_ready, 1u, __ATOMIC_RELEASE);
    htp_ring_cache_clean(ring, (uint32_t) sizeof(*ring), QURT_MEM_CACHE_FLUSH_INVALIDATE);
    uint32_t last_seq = 0u;
    uint32_t should_exit = 0u;
    for (uint32_t idle = 0u; idle < 20000000u && should_exit == 0u; ++idle) {
        htp_ring_cache_clean(ring, (uint32_t) sizeof(*ring), QURT_MEM_CACHE_INVALIDATE);
        const uint32_t cur_seq = __atomic_load_n(&ring->req_seq, __ATOMIC_ACQUIRE);
        if (cur_seq != last_seq) {
            last_seq = cur_seq;
            idle = 0u;
            htp_ring_exec_one(
                ring, cur_seq, w_buf, (uint32_t) w_bufLen, x_buf, (uint32_t) x_bufLen,
                y_buf, (uint32_t) y_bufLen, &should_exit
            );
        }
    }
    *packets_processed = g_qctx.packets_processed;
    *total_dsp_cycles = g_qctx.total_dsp_cycles;
    htp_cleanup_workers(g_qctx.num_workers);
    qurt_anysignal_destroy(&g_qctx.done_sig);
    htp_vtcm_release(g_qctx.vtcm_ctx_id);
    memset(&g_qctx, 0, sizeof(g_qctx));
    HTP_ASSERT(g_qctx.active == 0u);
    HTP_ASSERT(should_exit <= 1u);
    return AEE_SUCCESS;
}
