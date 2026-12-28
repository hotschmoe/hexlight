// Clean-room host FastRPC stubs (zero qaic codegen, shared across Windows & Linux HALs).

#include "htp_fastrpc_abi.h"
#include "../core/types.hpp"
#include "../htp/hexlight_htp_iface.h"

#include <cstring>

extern "C" {

int hexlight_htp_open(const char *uri, remote_handle64 *h) {
    HL_ASSERT(uri != nullptr && h != nullptr);
    HL_ASSERT(std::strlen(uri) > 0u);
    return remote_handle64_open(uri, h);
}

int hexlight_htp_close(remote_handle64 h) {
    HL_ASSERT(h != 0);
    HL_ASSERT(sizeof(remote_handle64) == 8u);
    return remote_handle64_close(h);
}

AEEResult hexlight_htp_query_hw(
    remote_handle64 h,
    uint32_t *n_threads,
    uint32_t *n_hvx,
    uint32_t *n_hmx,
    uint64_t *vtcm_bytes
) {
    HL_ASSERT(h != 0);
    HL_ASSERT(n_threads != nullptr && n_hvx != nullptr && n_hmx != nullptr);
    HL_ASSERT(vtcm_bytes != nullptr);
    uint64_t prim_out[3] = {};
    remote_arg pra[1] = {};
    pra[0].buf.pv = prim_out;
    pra[0].buf.nLen = sizeof(prim_out);
    const uint32_t sc = REMOTE_SCALARS_MAKEX(0u, 2u, 0u, 1u, 0u, 0u);
    const int rc = remote_handle64_invoke(h, sc, pra);
    const auto *out = reinterpret_cast<const uint8_t *>(prim_out);
    std::memcpy(n_threads, out + 0, 4u);
    std::memcpy(n_hvx, out + 4, 4u);
    std::memcpy(n_hmx, out + 8, 4u);
    std::memcpy(vtcm_bytes, out + 16, 8u);
    return rc;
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
    HL_ASSERT(h != 0 && dsp_cycles != nullptr);
    HL_ASSERT(packed_tiles != nullptr && x_in != nullptr && suh != nullptr &&
              svh != nullptr && y_out != nullptr);
    const uint32_t prim_in[9] = {
        rows_n, cols_k, bits2, spoil_mask,
        static_cast<uint32_t>(packed_tilesLen), static_cast<uint32_t>(x_inLen),
        static_cast<uint32_t>(suhLen), static_cast<uint32_t>(svhLen),
        static_cast<uint32_t>(y_outLen)
    };
    uint64_t prim_out[1] = {};
    remote_arg pra[7] = {};
    pra[0].buf.pv = const_cast<uint32_t *>(prim_in);
    pra[0].buf.nLen = sizeof(prim_in);
    pra[1].buf.pv = const_cast<uint8_t *>(packed_tiles);
    pra[1].buf.nLen = static_cast<size_t>(packed_tilesLen);
    pra[2].buf.pv = const_cast<float *>(x_in);
    pra[2].buf.nLen = static_cast<size_t>(x_inLen) * 4u;
    pra[3].buf.pv = const_cast<float *>(suh);
    pra[3].buf.nLen = static_cast<size_t>(suhLen) * 4u;
    pra[4].buf.pv = const_cast<float *>(svh);
    pra[4].buf.nLen = static_cast<size_t>(svhLen) * 4u;
    pra[5].buf.pv = prim_out;
    pra[5].buf.nLen = sizeof(prim_out);
    pra[6].buf.pv = y_out;
    pra[6].buf.nLen = static_cast<size_t>(y_outLen) * 4u;
    const uint32_t sc = REMOTE_SCALARS_MAKEX(0u, 3u, 5u, 2u, 0u, 0u);
    const int rc = remote_handle64_invoke(h, sc, pra);
    *dsp_cycles = prim_out[0];
    return rc;
}

AEEResult hexlight_htp_queue_start(
    remote_handle64 h,
    uint64_t queue_id,
    uint32_t num_workers,
    uint32_t *active_workers,
    uint64_t *extended_va_probe
) {
    HL_ASSERT(h != 0);
    HL_ASSERT(active_workers != nullptr && extended_va_probe != nullptr);
    uint8_t prim_in[12] = {};
    std::memcpy(prim_in + 0, &queue_id, 8u);
    std::memcpy(prim_in + 8, &num_workers, 4u);
    uint64_t prim_out[2] = {};
    remote_arg pra[2] = {};
    pra[0].buf.pv = prim_in;
    pra[0].buf.nLen = sizeof(prim_in);
    pra[1].buf.pv = prim_out;
    pra[1].buf.nLen = sizeof(prim_out);
    const uint32_t sc = REMOTE_SCALARS_MAKEX(0u, 4u, 1u, 1u, 0u, 0u);
    const int rc = remote_handle64_invoke(h, sc, pra);
    const auto *out = reinterpret_cast<const uint8_t *>(prim_out);
    std::memcpy(active_workers, out + 0, 4u);
    std::memcpy(extended_va_probe, out + 8, 8u);
    return rc;
}

AEEResult hexlight_htp_queue_stop(
    remote_handle64 h,
    uint64_t *packets_processed,
    uint64_t *total_dsp_cycles
) {
    HL_ASSERT(h != 0);
    HL_ASSERT(packets_processed != nullptr && total_dsp_cycles != nullptr);
    uint64_t prim_out[2] = {};
    remote_arg pra[1] = {};
    pra[0].buf.pv = prim_out;
    pra[0].buf.nLen = sizeof(prim_out);
    const uint32_t sc = REMOTE_SCALARS_MAKEX(0u, 5u, 0u, 1u, 0u, 0u);
    const int rc = remote_handle64_invoke(h, sc, pra);
    *packets_processed = prim_out[0];
    *total_dsp_cycles = prim_out[1];
    return rc;
}

AEEResult hexlight_htp_map_fd_extended(
    remote_handle64 h,
    int32_t fd,
    uint64_t len_bytes,
    uint64_t *dsp_va
) {
    HL_ASSERT(h != 0 && dsp_va != nullptr);
    HL_ASSERT(fd >= 0 && len_bytes > 0u);
    uint8_t prim_in[16] = {};
    std::memcpy(prim_in + 0, &fd, 4u);
    std::memcpy(prim_in + 8, &len_bytes, 8u);
    uint64_t prim_out[1] = {};
    remote_arg pra[2] = {};
    pra[0].buf.pv = prim_in;
    pra[0].buf.nLen = sizeof(prim_in);
    pra[1].buf.pv = prim_out;
    pra[1].buf.nLen = sizeof(prim_out);
    const uint32_t sc = REMOTE_SCALARS_MAKEX(0u, 6u, 1u, 1u, 0u, 0u);
    const int rc = remote_handle64_invoke(h, sc, pra);
    *dsp_va = prim_out[0];
    return rc;
}

AEEResult hexlight_htp_unmap_fd_extended(
    remote_handle64 h,
    uint64_t dsp_va,
    uint64_t len_bytes
) {
    HL_ASSERT(h != 0);
    HL_ASSERT(dsp_va != 0u && len_bytes > 0u);
    uint64_t prim_in[2] = {dsp_va, len_bytes};
    remote_arg pra[1] = {};
    pra[0].buf.pv = prim_in;
    pra[0].buf.nLen = sizeof(prim_in);
    const uint32_t sc = REMOTE_SCALARS_MAKEX(0u, 7u, 1u, 0u, 0u, 0u);
    return remote_handle64_invoke(h, sc, pra);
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
    HL_ASSERT(h != 0 && ring_ctrl != nullptr && w_buf != nullptr && x_buf != nullptr);
    HL_ASSERT(y_buf != nullptr && packets_processed != nullptr && total_dsp_cycles != nullptr);
    const uint32_t prim_in[5] = {
        num_workers, static_cast<uint32_t>(ring_ctrlLen), static_cast<uint32_t>(w_bufLen),
        static_cast<uint32_t>(x_bufLen), static_cast<uint32_t>(y_bufLen)
    };
    uint64_t prim_out[2] = {};
    remote_arg pra[6] = {};
    pra[0].buf.pv = const_cast<uint32_t *>(prim_in);
    pra[0].buf.nLen = sizeof(prim_in);
    pra[1].buf.pv = const_cast<uint8_t *>(w_buf);
    pra[1].buf.nLen = static_cast<size_t>(w_bufLen);
    pra[2].buf.pv = const_cast<uint8_t *>(x_buf);
    pra[2].buf.nLen = static_cast<size_t>(x_bufLen);
    pra[3].buf.pv = prim_out;
    pra[3].buf.nLen = sizeof(prim_out);
    pra[4].buf.pv = ring_ctrl;
    pra[4].buf.nLen = static_cast<size_t>(ring_ctrlLen);
    pra[5].buf.pv = y_buf;
    pra[5].buf.nLen = static_cast<size_t>(y_bufLen);
    const uint32_t sc = REMOTE_SCALARS_MAKEX(0u, 8u, 3u, 3u, 0u, 0u);
    const int rc = remote_handle64_invoke(h, sc, pra);
    *packets_processed = prim_out[0];
    *total_dsp_cycles = prim_out[1];
    return rc;
}

AEEResult hexlight_htp_hw_probe_info(
    remote_handle64 h,
    uint32_t power_mode,
    uint8_t *info_out,
    int info_outLen
) {
    HL_ASSERT(h != 0 && info_out != nullptr && info_outLen > 0);
    HL_ASSERT(power_mode <= 2u);
    uint32_t pm = power_mode;
    remote_arg pra[2] = {};
    pra[0].buf.pv = &pm;
    pra[0].buf.nLen = sizeof(pm);
    pra[1].buf.pv = info_out;
    pra[1].buf.nLen = static_cast<size_t>(info_outLen);
    const uint32_t sc = REMOTE_SCALARS_MAKEX(0u, 9u, 1u, 1u, 0u, 0u);
    return remote_handle64_invoke(h, sc, pra);
}

AEEResult hexlight_htp_hw_bench(
    remote_handle64 h,
    const uint8_t *cfg_in,
    int cfg_inLen,
    const uint8_t *direct_buf,
    int direct_bufLen,
    uint8_t *res_out,
    int res_outLen
) {
    HL_ASSERT(h != 0 && cfg_in != nullptr && res_out != nullptr);
    HL_ASSERT(cfg_inLen > 0 && res_outLen > 0);
    uint8_t dummy[4] = {};
    const uint8_t *db = (direct_buf != nullptr && direct_bufLen > 0) ? direct_buf : dummy;
    const size_t db_len = (direct_buf != nullptr && direct_bufLen > 0)
        ? static_cast<size_t>(direct_bufLen) : sizeof(dummy);
    remote_arg pra[3] = {};
    pra[0].buf.pv = const_cast<uint8_t *>(cfg_in);
    pra[0].buf.nLen = static_cast<size_t>(cfg_inLen);
    pra[1].buf.pv = const_cast<uint8_t *>(db);
    pra[1].buf.nLen = db_len;
    pra[2].buf.pv = res_out;
    pra[2].buf.nLen = static_cast<size_t>(res_outLen);
    const uint32_t sc = REMOTE_SCALARS_MAKEX(0u, 10u, 2u, 1u, 0u, 0u);
    return remote_handle64_invoke(h, sc, pra);
}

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
) {
    HL_ASSERT(h != 0 && cfg_blob != nullptr && ring_ctrl != nullptr && state_buf != nullptr);
    HL_ASSERT(steps_done != nullptr && total_dsp_cycles != nullptr);
    const uint32_t prim_in[4] = {
        num_workers, static_cast<uint32_t>(cfg_blobLen),
        static_cast<uint32_t>(ring_ctrlLen), static_cast<uint32_t>(state_bufLen)
    };
    uint64_t prim_out[2] = {};
    remote_arg pra[5] = {};
    pra[0].buf.pv = const_cast<uint32_t *>(prim_in);
    pra[0].buf.nLen = sizeof(prim_in);
    pra[1].buf.pv = const_cast<uint8_t *>(cfg_blob);
    pra[1].buf.nLen = static_cast<size_t>(cfg_blobLen);
    pra[2].buf.pv = prim_out;
    pra[2].buf.nLen = sizeof(prim_out);
    pra[3].buf.pv = ring_ctrl;
    pra[3].buf.nLen = static_cast<size_t>(ring_ctrlLen);
    pra[4].buf.pv = state_buf;
    pra[4].buf.nLen = static_cast<size_t>(state_bufLen);
    const uint32_t sc = REMOTE_SCALARS_MAKEX(0u, 11u, 2u, 3u, 0u, 0u);
    const int rc = remote_handle64_invoke(h, sc, pra);
    *steps_done = prim_out[0];
    *total_dsp_cycles = prim_out[1];
    return rc;
}

} // extern "C"
