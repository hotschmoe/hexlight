// Hexagon v81 CDSP lifecycle, VTCM resource manager, and legacy FastRPC spike.

#include <hexagon_types.h>

#include "hexlight_htp_iface.h"
#include "htp_cdsp_abi.h"
#include "htp_v81_internal.h"

#define HTP_MAX_SLOTS 16u

struct htp_slot {
    uint32_t in_use;
};

static struct htp_slot g_slots[HTP_MAX_SLOTS];
static htp_vtcm_workspace_t g_fallback_ws;

htp_vtcm_workspace_t *htp_vtcm_acquire(
    unsigned int *ctx_id_out,
    uint32_t *vtcm_kib_out
) {
    HTP_ASSERT(ctx_id_out != NULL && vtcm_kib_out != NULL);
    compute_res_attr_t attr;
    memset(&attr, 0, sizeof(attr));
    if (HAP_compute_res_attr_init(&attr) == 0 &&
        HAP_compute_res_attr_set_vtcm_param(&attr, HTP_VTCM_ALLOC_BYTES, 0u) == 0) {
        const unsigned int ctx = HAP_compute_res_acquire(&attr, 100000u);
        void *vtcm_ptr = (ctx != 0u) ? HAP_compute_res_attr_get_vtcm_ptr(&attr) : NULL;
        if (ctx != 0u && vtcm_ptr != NULL && (((uintptr_t) vtcm_ptr) & 127u) == 0u) {
            *ctx_id_out = ctx;
            *vtcm_kib_out = HTP_VTCM_ALLOC_BYTES / 1024u;
            HTP_ASSERT(*vtcm_kib_out > 0u);
            return (htp_vtcm_workspace_t *) vtcm_ptr;
        }
        if (ctx != 0u) {
            (void) HAP_compute_res_release(ctx);
        }
    }
    *ctx_id_out = 0u;
    *vtcm_kib_out = 0u;
    HTP_ASSERT((((uintptr_t) &g_fallback_ws) & 127u) == 0u);
    return &g_fallback_ws;
}

void htp_vtcm_release(unsigned int ctx_id) {
    HTP_ASSERT(sizeof(htp_vtcm_workspace_t) <= HTP_VTCM_ALLOC_BYTES);
    HTP_ASSERT((((uintptr_t) &g_fallback_ws) & 127u) == 0u);
    if (ctx_id != 0u) {
        (void) HAP_compute_res_release(ctx_id);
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
    uint32_t any_open = 0u;
    for (uint32_t i = 0u; i < HTP_MAX_SLOTS; ++i) {
        any_open |= g_slots[i].in_use;
    }
    if (any_open == 0u) {
        htp_queue_force_stop();
    }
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
    unsigned int vtcm_size = HTP_VTCM_BUDGET_BYTES;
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
    const uint32_t need_bytes = (cols_k / 128u) * (rows_n / 64u) *
        (uint32_t) htp_exl3_supertile_bytes(bits2);
    if ((uint32_t) packed_tilesLen != need_bytes || (uint32_t) x_inLen != cols_k ||
        (uint32_t) suhLen != cols_k || (uint32_t) svhLen != rows_n ||
        (uint32_t) y_outLen != rows_n) {
        return AEE_EBADPARM;
    }
    HTP_ASSERT(need_bytes > 0u);
    return AEE_SUCCESS;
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
    unsigned int vtcm_ctx = 0u;
    uint32_t vtcm_kib = 0u;
    struct htp_vtcm_workspace *ws = htp_vtcm_acquire(&vtcm_ctx, &vtcm_kib);
    const uint32_t use_udma = 0u;
    const uint64_t c0 = HAP_perf_get_pcycles();
    htp_prepare_x_rot_scales(ws, cols_k, HTP_SCALE_F32, x_in, (const uint8_t *) suh);
    if (bits2 != HTP_BITS2_Q4LH) { htp_build_bit_windows_nk(bits2, ws->windows_nk); }
    htp_run_sn_range_f32_hvx(
        ws, 0u, packed_tiles, rows_n, cols_k, bits2, spoil_mask, use_udma, 0u, rows_n / 64u
    );
    htp_finish_output_scales(ws->y_pre, rows_n, HTP_SCALE_F32, (const uint8_t *) svh, y_out);
    *dsp_cycles = HAP_perf_get_pcycles() - c0;
    htp_vtcm_release(vtcm_ctx);
    (void) qurt_hvx_unlock();
    return AEE_SUCCESS;
}
