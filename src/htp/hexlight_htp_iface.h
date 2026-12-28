#ifndef HEXLIGHT_HTP_IFACE_H
#define HEXLIGHT_HTP_IFACE_H

/* Clean-room host/DSP RPC contract (methods 0..8, zero qaic codegen). */

#if defined(__hexagon__)
#include "htp_cdsp_abi.h"
#else
#include "../hal/htp_fastrpc_abi.h"
#endif

#ifdef __cplusplus
extern "C" {
#endif

int hexlight_htp_open(const char *uri, remote_handle64 *h);
int hexlight_htp_close(remote_handle64 h);

AEEResult hexlight_htp_query_hw(
    remote_handle64 h,
    uint32_t *n_threads,
    uint32_t *n_hvx,
    uint32_t *n_hmx,
    uint64_t *vtcm_bytes
);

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
);

AEEResult hexlight_htp_queue_start(
    remote_handle64 h,
    uint64_t queue_id,
    uint32_t num_workers,
    uint32_t *active_workers,
    uint64_t *extended_va_probe
);

AEEResult hexlight_htp_queue_stop(
    remote_handle64 h,
    uint64_t *packets_processed,
    uint64_t *total_dsp_cycles
);

AEEResult hexlight_htp_map_fd_extended(
    remote_handle64 h,
    int32_t fd,
    uint64_t len_bytes,
    uint64_t *dsp_va
);

AEEResult hexlight_htp_unmap_fd_extended(
    remote_handle64 h,
    uint64_t dsp_va,
    uint64_t len_bytes
);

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
);

AEEResult hexlight_htp_hw_probe_info(
    remote_handle64 h,
    uint32_t power_mode,
    uint8_t *info_out,
    int info_outLen
);

AEEResult hexlight_htp_hw_bench(
    remote_handle64 h,
    const uint8_t *cfg_in,
    int cfg_inLen,
    const uint8_t *direct_buf,
    int direct_bufLen,
    uint8_t *res_out,
    int res_outLen
);

AEEResult hexlight_htp_infer_ring_run(
    remote_handle64 h,
    uint32_t num_workers,
    const uint8_t *cfg_blob,
    int cfg_blobLen,
    uint8_t *ring_ctrl,
    int ring_ctrlLen,
    uint8_t *state_buf,
    int state_bufLen,
    uint64_t *steps_done,
    uint64_t *total_dsp_cycles
);

#ifdef __cplusplus
}
#endif

#endif /* HEXLIGHT_HTP_IFACE_H */
