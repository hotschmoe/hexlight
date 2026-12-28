// Clean-room FastRPC skeleton dispatcher (methods 0..8, zero qaic codegen).

#include "hexlight_htp_iface.h"
#include "htp_v81_internal.h"

__attribute__((visibility("default")))
uint32_t hexlight_htp_skel_handle_invoke_qaic_version = 10051u;

__attribute__((visibility("default")))
char hexlight_htp_skel_handle_invoke_uri[76] =
    "file:///libhexlight-htp-v81.so?hexlight_htp_skel_handle_invoke&_modver=1.0";

static AEEResult skel_open_m0(uint32_t sc, remote_arg *pra) {
    HTP_ASSERT(pra != NULL);
    HTP_ASSERT(sizeof(remote_handle64) == 8u);
    if (REMOTE_SCALARS_INBUFS(sc) != 2u || REMOTE_SCALARS_OUTBUFS(sc) != 0u ||
        REMOTE_SCALARS_INHANDLES(sc) != 0u || REMOTE_SCALARS_OUTHANDLES(sc) != 1u) {
        return AEE_EBADPARM;
    }
    if (pra[0].buf.nLen < 4u || pra[0].buf.pv == NULL || pra[1].buf.pv == NULL) {
        return AEE_EBADPARM;
    }
    uint32_t uri_len = 0u;
    memcpy(&uri_len, pra[0].buf.pv, 4u);
    const char *uri = (const char *) pra[1].buf.pv;
    if (uri_len == 0u || pra[1].buf.nLen < uri_len || uri[uri_len - 1u] != '\0') {
        return AEE_EBADPARM;
    }
    remote_handle64 out_h = 0ULL;
    const AEEResult rc = hexlight_htp_open(uri, &out_h);
    memcpy(&pra[2].h64, &out_h, 8u);
    return rc;
}

static AEEResult skel_close_m1(uint32_t sc, remote_arg *pra) {
    HTP_ASSERT(pra != NULL);
    HTP_ASSERT(sizeof(remote_handle64) == 8u);
    if (REMOTE_SCALARS_INBUFS(sc) != 0u || REMOTE_SCALARS_OUTBUFS(sc) != 0u ||
        REMOTE_SCALARS_INHANDLES(sc) != 1u || REMOTE_SCALARS_OUTHANDLES(sc) != 0u) {
        return AEE_EBADPARM;
    }
    remote_handle64 h = 0ULL;
    memcpy(&h, &pra[0].h64, 8u);
    return hexlight_htp_close(h);
}

static AEEResult skel_query_hw_m2(remote_handle64 h, uint32_t sc, remote_arg *pra) {
    HTP_ASSERT(pra != NULL);
    HTP_ASSERT(REMOTE_SCALARS_METHOD(sc) == 2u);
    if (REMOTE_SCALARS_INBUFS(sc) != 0u || REMOTE_SCALARS_OUTBUFS(sc) != 1u ||
        REMOTE_SCALARS_INHANDLES(sc) != 0u || REMOTE_SCALARS_OUTHANDLES(sc) != 0u ||
        pra[0].buf.pv == NULL || pra[0].buf.nLen < 24u) {
        return AEE_EBADPARM;
    }
    uint32_t nt = 0u, nhvx = 0u, nhmx = 0u;
    uint64_t vtcm = 0ULL;
    const AEEResult rc = hexlight_htp_query_hw(h, &nt, &nhvx, &nhmx, &vtcm);
    uint8_t *out = (uint8_t *) pra[0].buf.pv;
    memcpy(out + 0, &nt, 4u);
    memcpy(out + 4, &nhvx, 4u);
    memcpy(out + 8, &nhmx, 4u);
    memcpy(out + 16, &vtcm, 8u);
    return rc;
}

static AEEResult skel_gemv_spike_m3(remote_handle64 h, uint32_t sc, remote_arg *pra) {
    HTP_ASSERT(pra != NULL);
    HTP_ASSERT(REMOTE_SCALARS_METHOD(sc) == 3u);
    if (REMOTE_SCALARS_INBUFS(sc) != 5u || REMOTE_SCALARS_OUTBUFS(sc) != 2u ||
        REMOTE_SCALARS_INHANDLES(sc) != 0u || REMOTE_SCALARS_OUTHANDLES(sc) != 0u ||
        pra[0].buf.pv == NULL || pra[0].buf.nLen < 36u ||
        pra[5].buf.pv == NULL || pra[5].buf.nLen < 8u) {
        return AEE_EBADPARM;
    }
    uint32_t p[9];
    memcpy(p, pra[0].buf.pv, sizeof(p));
    if (pra[1].buf.nLen < p[4] || (pra[2].buf.nLen / 4u) < p[5] ||
        (pra[3].buf.nLen / 4u) < p[6] || (pra[4].buf.nLen / 4u) < p[7] ||
        (pra[6].buf.nLen / 4u) < p[8]) {
        return AEE_EBADPARM;
    }
    uint64_t cyc = 0ULL;
    const AEEResult rc = hexlight_htp_exl3_gemv_spike(
        h, p[0], p[1], p[2], p[3], (const uint8_t *) pra[1].buf.pv, (int) p[4],
        (const float *) pra[2].buf.pv, (int) p[5], (const float *) pra[3].buf.pv, (int) p[6],
        (const float *) pra[4].buf.pv, (int) p[7], (float *) pra[6].buf.pv, (int) p[8], &cyc
    );
    memcpy(pra[5].buf.pv, &cyc, 8u);
    return rc;
}

static AEEResult skel_queue_start_m4(remote_handle64 h, uint32_t sc, remote_arg *pra) {
    HTP_ASSERT(pra != NULL);
    HTP_ASSERT(REMOTE_SCALARS_METHOD(sc) == 4u);
    if (REMOTE_SCALARS_INBUFS(sc) != 1u || REMOTE_SCALARS_OUTBUFS(sc) != 1u ||
        REMOTE_SCALARS_INHANDLES(sc) != 0u || REMOTE_SCALARS_OUTHANDLES(sc) != 0u ||
        pra[0].buf.pv == NULL || pra[0].buf.nLen < 12u ||
        pra[1].buf.pv == NULL || pra[1].buf.nLen < 16u) {
        return AEE_EBADPARM;
    }
    const uint8_t *in = (const uint8_t *) pra[0].buf.pv;
    uint64_t qid = 0ULL;
    uint32_t nw = 0u, aw = 0u;
    uint64_t va = 0ULL;
    memcpy(&qid, in + 0, 8u);
    memcpy(&nw, in + 8, 4u);
    const AEEResult rc = hexlight_htp_queue_start(h, qid, nw, &aw, &va);
    uint8_t *out = (uint8_t *) pra[1].buf.pv;
    memcpy(out + 0, &aw, 4u);
    memcpy(out + 8, &va, 8u);
    return rc;
}

static AEEResult skel_queue_stop_m5(remote_handle64 h, uint32_t sc, remote_arg *pra) {
    HTP_ASSERT(pra != NULL);
    HTP_ASSERT(REMOTE_SCALARS_METHOD(sc) == 5u);
    if (REMOTE_SCALARS_INBUFS(sc) != 0u || REMOTE_SCALARS_OUTBUFS(sc) != 1u ||
        REMOTE_SCALARS_INHANDLES(sc) != 0u || REMOTE_SCALARS_OUTHANDLES(sc) != 0u ||
        pra[0].buf.pv == NULL || pra[0].buf.nLen < 16u) {
        return AEE_EBADPARM;
    }
    uint64_t pkts = 0ULL, cyc = 0ULL;
    const AEEResult rc = hexlight_htp_queue_stop(h, &pkts, &cyc);
    uint8_t *out = (uint8_t *) pra[0].buf.pv;
    memcpy(out + 0, &pkts, 8u);
    memcpy(out + 8, &cyc, 8u);
    return rc;
}

static AEEResult skel_map_fd_m6(remote_handle64 h, uint32_t sc, remote_arg *pra) {
    HTP_ASSERT(pra != NULL);
    HTP_ASSERT(REMOTE_SCALARS_METHOD(sc) == 6u);
    if (REMOTE_SCALARS_INBUFS(sc) != 1u || REMOTE_SCALARS_OUTBUFS(sc) != 1u ||
        REMOTE_SCALARS_INHANDLES(sc) != 0u || REMOTE_SCALARS_OUTHANDLES(sc) != 0u ||
        pra[0].buf.pv == NULL || pra[0].buf.nLen < 16u ||
        pra[1].buf.pv == NULL || pra[1].buf.nLen < 8u) {
        return AEE_EBADPARM;
    }
    const uint8_t *in = (const uint8_t *) pra[0].buf.pv;
    int32_t fd = -1;
    uint64_t len = 0ULL, va = 0ULL;
    memcpy(&fd, in + 0, 4u);
    memcpy(&len, in + 8, 8u);
    const AEEResult rc = hexlight_htp_map_fd_extended(h, fd, len, &va);
    memcpy(pra[1].buf.pv, &va, 8u);
    return rc;
}

static AEEResult skel_unmap_fd_m7(remote_handle64 h, uint32_t sc, remote_arg *pra) {
    HTP_ASSERT(pra != NULL);
    HTP_ASSERT(REMOTE_SCALARS_METHOD(sc) == 7u);
    if (REMOTE_SCALARS_INBUFS(sc) != 1u || REMOTE_SCALARS_OUTBUFS(sc) != 0u ||
        REMOTE_SCALARS_INHANDLES(sc) != 0u || REMOTE_SCALARS_OUTHANDLES(sc) != 0u ||
        pra[0].buf.pv == NULL || pra[0].buf.nLen < 16u) {
        return AEE_EBADPARM;
    }
    const uint8_t *in = (const uint8_t *) pra[0].buf.pv;
    uint64_t va = 0ULL, len = 0ULL;
    memcpy(&va, in + 0, 8u);
    memcpy(&len, in + 8, 8u);
    return hexlight_htp_unmap_fd_extended(h, va, len);
}

static AEEResult skel_ring_run_m8(remote_handle64 h, uint32_t sc, remote_arg *pra) {
    HTP_ASSERT(pra != NULL);
    HTP_ASSERT(REMOTE_SCALARS_METHOD(sc) == 8u);
    if (REMOTE_SCALARS_INBUFS(sc) != 3u || REMOTE_SCALARS_OUTBUFS(sc) != 3u ||
        REMOTE_SCALARS_INHANDLES(sc) != 0u || REMOTE_SCALARS_OUTHANDLES(sc) != 0u ||
        pra[0].buf.pv == NULL || pra[0].buf.nLen < 20u ||
        pra[3].buf.pv == NULL || pra[3].buf.nLen < 16u) {
        return AEE_EBADPARM;
    }
    uint32_t p[5];
    memcpy(p, pra[0].buf.pv, sizeof(p));
    if (pra[4].buf.nLen < p[1] || pra[1].buf.nLen < p[2] ||
        pra[2].buf.nLen < p[3] || pra[5].buf.nLen < p[4]) {
        return AEE_EBADPARM;
    }
    uint64_t pkts = 0ULL, cyc = 0ULL;
    const AEEResult rc = hexlight_htp_ring_run(
        h, p[0], (uint8_t *) pra[4].buf.pv, (int) p[1],
        (const uint8_t *) pra[1].buf.pv, (int) p[2],
        (const uint8_t *) pra[2].buf.pv, (int) p[3],
        (uint8_t *) pra[5].buf.pv, (int) p[4], &pkts, &cyc
    );
    uint8_t *out = (uint8_t *) pra[3].buf.pv;
    memcpy(out + 0, &pkts, 8u);
    memcpy(out + 8, &cyc, 8u);
    return rc;
}

static AEEResult skel_hw_probe_info_m9(remote_handle64 h, uint32_t sc, remote_arg *pra) {
    HTP_ASSERT(pra != NULL);
    HTP_ASSERT(REMOTE_SCALARS_METHOD(sc) == 9u);
    if (REMOTE_SCALARS_INBUFS(sc) != 1u || REMOTE_SCALARS_OUTBUFS(sc) != 1u ||
        REMOTE_SCALARS_INHANDLES(sc) != 0u || REMOTE_SCALARS_OUTHANDLES(sc) != 0u ||
        pra[0].buf.pv == NULL || pra[0].buf.nLen < 4u ||
        pra[1].buf.pv == NULL || pra[1].buf.nLen == 0u) {
        return AEE_EBADPARM;
    }
    uint32_t power_mode = 0u;
    memcpy(&power_mode, pra[0].buf.pv, 4u);
    return hexlight_htp_hw_probe_info(
        h, power_mode, (uint8_t *) pra[1].buf.pv, (int) pra[1].buf.nLen
    );
}

static AEEResult skel_hw_bench_m10(remote_handle64 h, uint32_t sc, remote_arg *pra) {
    HTP_ASSERT(pra != NULL);
    HTP_ASSERT(REMOTE_SCALARS_METHOD(sc) == 10u);
    if (REMOTE_SCALARS_INBUFS(sc) != 2u || REMOTE_SCALARS_OUTBUFS(sc) != 1u ||
        REMOTE_SCALARS_INHANDLES(sc) != 0u || REMOTE_SCALARS_OUTHANDLES(sc) != 0u ||
        pra[0].buf.pv == NULL || pra[0].buf.nLen == 0u ||
        pra[1].buf.pv == NULL || pra[2].buf.pv == NULL || pra[2].buf.nLen == 0u) {
        return AEE_EBADPARM;
    }
    return hexlight_htp_hw_bench(
        h, (const uint8_t *) pra[0].buf.pv, (int) pra[0].buf.nLen,
        (const uint8_t *) pra[1].buf.pv, (int) pra[1].buf.nLen,
        (uint8_t *) pra[2].buf.pv, (int) pra[2].buf.nLen
    );
}

static AEEResult skel_infer_ring_run_m11(remote_handle64 h, uint32_t sc, remote_arg *pra) {
    HTP_ASSERT(pra != NULL);
    HTP_ASSERT(REMOTE_SCALARS_METHOD(sc) == 11u);
    if (REMOTE_SCALARS_INBUFS(sc) != 2u || REMOTE_SCALARS_OUTBUFS(sc) != 3u ||
        REMOTE_SCALARS_INHANDLES(sc) != 0u || REMOTE_SCALARS_OUTHANDLES(sc) != 0u ||
        pra[0].buf.pv == NULL || pra[0].buf.nLen < 16u ||
        pra[1].buf.pv == NULL || pra[2].buf.pv == NULL || pra[2].buf.nLen < 16u ||
        pra[3].buf.pv == NULL || pra[4].buf.pv == NULL) {
        return AEE_EBADPARM;
    }
    uint32_t p[4];
    memcpy(p, pra[0].buf.pv, sizeof(p));
    if (pra[1].buf.nLen < p[1] || pra[3].buf.nLen < p[2] || pra[4].buf.nLen < p[3]) {
        return AEE_EBADPARM;
    }
    uint64_t steps = 0ULL, cyc = 0ULL;
    const AEEResult rc = hexlight_htp_infer_ring_run(
        h, p[0], (const uint8_t *) pra[1].buf.pv, (int) p[1],
        (uint8_t *) pra[3].buf.pv, (int) p[2],
        (uint8_t *) pra[4].buf.pv, (int) p[3], &steps, &cyc
    );
    uint8_t *out = (uint8_t *) pra[2].buf.pv;
    memcpy(out + 0, &steps, 8u);
    memcpy(out + 8, &cyc, 8u);
    return rc;
}

__attribute__((visibility("default")))
int hexlight_htp_skel_handle_invoke(remote_handle64 h, uint32_t sc, remote_arg *pra) {
    HTP_ASSERT(pra != NULL);
    HTP_ASSERT(hexlight_htp_skel_handle_invoke_qaic_version == 10051u);
    const uint32_t mid = REMOTE_SCALARS_METHOD(sc);
    if (mid == 0u) { return skel_open_m0(sc, pra); }
    if (mid == 1u) { return skel_close_m1(sc, pra); }
    if (mid == 2u) { return skel_query_hw_m2(h, sc, pra); }
    if (mid == 3u) { return skel_gemv_spike_m3(h, sc, pra); }
    if (mid == 4u) { return skel_queue_start_m4(h, sc, pra); }
    if (mid == 5u) { return skel_queue_stop_m5(h, sc, pra); }
    if (mid == 6u) { return skel_map_fd_m6(h, sc, pra); }
    if (mid == 7u) { return skel_unmap_fd_m7(h, sc, pra); }
    if (mid == 8u) { return skel_ring_run_m8(h, sc, pra); }
    if (mid == 9u) { return skel_hw_probe_info_m9(h, sc, pra); }
    if (mid == 10u) { return skel_hw_bench_m10(h, sc, pra); }
    if (mid == 11u) { return skel_infer_ring_run_m11(h, sc, pra); }
    return AEE_EUNSUPPORTED;
}
