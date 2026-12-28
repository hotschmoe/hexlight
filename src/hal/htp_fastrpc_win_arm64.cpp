// Thin zero-dependency native Windows ARM64 FastRPC/dspqueue HAL for live HTP0.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef STATIC_LIB
#define STATIC_LIB
#endif

#include <windows.h>

#include "htp_fastrpc_abi.h"
#include "../htp/hexlight_htp_iface.h"
#include "htp_protocol.h"
#include "../core/arena.hpp"
#include "../core/prng.hpp"
#include "../core/types.hpp"
#include "../exl3/exl3_codec.hpp"
#include "../safetensors/exl3_shard.hpp"

#include <cstdio>
#include <cstring>

using namespace hexlight;

typedef int (*pfn_remote_open_t)(const char *, remote_handle64 *);
typedef int (*pfn_remote_invoke_t)(remote_handle64, uint32_t, remote_arg *);
typedef int (*pfn_remote_close_t)(remote_handle64);
typedef int (*pfn_remote_sess_ctrl_t)(uint32_t, void *, uint32_t);
typedef AEEResult (*pfn_dq_create_t)(
    int, uint32_t, uint32_t, uint32_t, dspqueue_callback_t, dspqueue_callback_t, void *,
    dspqueue_t *
);
typedef AEEResult (*pfn_dq_close_t)(dspqueue_t);
typedef AEEResult (*pfn_dq_export_t)(dspqueue_t, uint64_t *);
typedef AEEResult (*pfn_dq_write_nb_t)(
    dspqueue_t, uint32_t, uint32_t, struct dspqueue_buffer *, uint32_t, const uint8_t *
);
typedef AEEResult (*pfn_dq_read_nb_t)(
    dspqueue_t, uint32_t *, uint32_t, uint32_t *, struct dspqueue_buffer *,
    uint32_t, uint32_t *, uint8_t *
);
typedef void (*pfn_rpcmem_void_t)(void);
typedef void *(*pfn_rpcmem_alloc2_t)(int, uint32_t, uint64_t);
typedef void (*pfn_rpcmem_free_t)(void *);
typedef int (*pfn_rpcmem_to_fd_t)(void *);
typedef int (*pfn_fastrpc_mmap_t)(int, int, void *, int, uint64_t, int);
typedef int (*pfn_fastrpc_munmap_t)(int, int, void *, uint64_t);

struct HalQueueBufs {
    void *w_ptr;
    void *x_ptr;
    void *y_ptr;
    int w_fd;
    int x_fd;
    int y_fd;
    u64 w_cap;
    u64 x_cap;
    u64 y_cap;
};

static pfn_remote_open_t g_fn_open = nullptr;
static pfn_remote_invoke_t g_fn_invoke = nullptr;
static pfn_remote_close_t g_fn_close = nullptr;
static pfn_remote_sess_ctrl_t g_fn_sess_ctrl = nullptr;
static pfn_dq_create_t g_fn_dq_create = nullptr;
static pfn_dq_close_t g_fn_dq_close = nullptr;
static pfn_dq_export_t g_fn_dq_export = nullptr;
static pfn_dq_write_nb_t g_fn_dq_write_nb = nullptr;
static pfn_dq_read_nb_t g_fn_dq_read_nb = nullptr;
static pfn_rpcmem_void_t g_fn_rpcmem_init = nullptr;
static pfn_rpcmem_void_t g_fn_rpcmem_deinit = nullptr;
static pfn_rpcmem_alloc2_t g_fn_rpcmem_alloc2 = nullptr;
static pfn_rpcmem_free_t g_fn_rpcmem_free = nullptr;
static pfn_rpcmem_to_fd_t g_fn_rpcmem_to_fd = nullptr;
static pfn_fastrpc_mmap_t g_fn_fastrpc_mmap = nullptr;
static pfn_fastrpc_munmap_t g_fn_fastrpc_munmap = nullptr;
static HMODULE g_cdsp_dll = nullptr;
static constexpr u32 HAL_DQ_TIMEOUT_MS = 3000u;

alignas(128) static u8 g_hal_arena_buf[8ULL * 1024ULL * 1024ULL];
alignas(8) static u8 g_svc_cfg_buf[4096];

extern "C" {

int remote_handle64_open(const char *name, remote_handle64 *ph) {
    HL_ASSERT(g_fn_open != nullptr && name != nullptr && ph != nullptr);
    return g_fn_open(name, ph);
}

int remote_handle64_invoke(remote_handle64 h, uint32_t scalars, remote_arg *pra) {
    HL_ASSERT(g_fn_invoke != nullptr && h != 0);
    return g_fn_invoke(h, scalars, pra);
}

int remote_handle64_close(remote_handle64 h) {
    HL_ASSERT(g_fn_close != nullptr && h != 0);
    return g_fn_close(h);
}

int remote_session_control(uint32_t req, void *data, uint32_t datalen) {
    HL_ASSERT(g_fn_sess_ctrl != nullptr);
    HL_ASSERT(data != nullptr || datalen == 0u);
    return g_fn_sess_ctrl(req, data, datalen);
}

} // extern "C"

static bool resolve_cdsp_dll_path(wchar_t *out_path, u32 cap_chars) noexcept {
    HL_ASSERT(out_path != nullptr && cap_chars >= 260u);
    const SC_HANDLE scm = OpenSCManagerW(nullptr, nullptr, STANDARD_RIGHTS_READ);
    if (scm == nullptr) {
        return false;
    }
    const SC_HANDLE svc = OpenServiceW(scm, L"qcnspmcdm", SERVICE_QUERY_CONFIG);
    if (svc == nullptr) {
        CloseServiceHandle(scm);
        return false;
    }
    DWORD needed = 0u;
    auto *cfg = reinterpret_cast<LPQUERY_SERVICE_CONFIGW>(g_svc_cfg_buf);
    const BOOL ok = QueryServiceConfigW(svc, cfg, sizeof(g_svc_cfg_buf), &needed);
    CloseServiceHandle(svc);
    CloseServiceHandle(scm);
    if (!ok || cfg->lpBinaryPathName == nullptr) {
        return false;
    }
    const wchar_t *raw = cfg->lpBinaryPathName;
    if (wcsncmp(raw, L"\\SystemRoot", 11u) != 0) {
        return false;
    }
    wchar_t win_dir[MAX_PATH] = {};
    const DWORD wlen = GetEnvironmentVariableW(L"windir", win_dir, MAX_PATH);
    const wchar_t *tail = raw + 11u;
    const wchar_t *slash = wcsrchr(tail, L'\\');
    if (wlen == 0u || wlen >= MAX_PATH || slash == nullptr) {
        return false;
    }
    const int tail_len = static_cast<int>(slash - tail);
    return _snwprintf_s(
        out_path, cap_chars, _TRUNCATE, L"%ls%.*ls\\libcdsprpc.dll", win_dir, tail_len, tail
    ) > 0;
}

static bool load_fastrpc_driver() noexcept {
    HL_ASSERT(g_cdsp_dll == nullptr && sizeof(g_svc_cfg_buf) >= 1024u);
    wchar_t dll_path[512] = {};
    if (!resolve_cdsp_dll_path(dll_path, 512u)) {
        std::printf("HAL_ERR resolve_cdsp_dll_path failed\n");
        return false;
    }
    g_cdsp_dll = LoadLibraryW(dll_path);
    if (g_cdsp_dll == nullptr) {
        std::printf("HAL_ERR LoadLibraryW failed err=%lu\n", GetLastError());
        return false;
    }
    g_fn_open = reinterpret_cast<pfn_remote_open_t>(
        GetProcAddress(g_cdsp_dll, "remote_handle64_open")
    );
    g_fn_invoke = reinterpret_cast<pfn_remote_invoke_t>(
        GetProcAddress(g_cdsp_dll, "remote_handle64_invoke")
    );
    g_fn_close = reinterpret_cast<pfn_remote_close_t>(
        GetProcAddress(g_cdsp_dll, "remote_handle64_close")
    );
    g_fn_sess_ctrl = reinterpret_cast<pfn_remote_sess_ctrl_t>(
        GetProcAddress(g_cdsp_dll, "remote_session_control")
    );
    g_fn_dq_create = reinterpret_cast<pfn_dq_create_t>(
        GetProcAddress(g_cdsp_dll, "dspqueue_create")
    );
    g_fn_dq_close = reinterpret_cast<pfn_dq_close_t>(
        GetProcAddress(g_cdsp_dll, "dspqueue_close")
    );
    g_fn_dq_export = reinterpret_cast<pfn_dq_export_t>(
        GetProcAddress(g_cdsp_dll, "dspqueue_export")
    );
    g_fn_dq_write_nb = reinterpret_cast<pfn_dq_write_nb_t>(
        GetProcAddress(g_cdsp_dll, "dspqueue_write_noblock")
    );
    g_fn_dq_read_nb = reinterpret_cast<pfn_dq_read_nb_t>(
        GetProcAddress(g_cdsp_dll, "dspqueue_read_noblock")
    );
    g_fn_rpcmem_init = reinterpret_cast<pfn_rpcmem_void_t>(
        GetProcAddress(g_cdsp_dll, "rpcmem_init")
    );
    g_fn_rpcmem_deinit = reinterpret_cast<pfn_rpcmem_void_t>(
        GetProcAddress(g_cdsp_dll, "rpcmem_deinit")
    );
    g_fn_rpcmem_alloc2 = reinterpret_cast<pfn_rpcmem_alloc2_t>(
        GetProcAddress(g_cdsp_dll, "rpcmem_alloc2")
    );
    g_fn_rpcmem_free = reinterpret_cast<pfn_rpcmem_free_t>(
        GetProcAddress(g_cdsp_dll, "rpcmem_free")
    );
    g_fn_rpcmem_to_fd = reinterpret_cast<pfn_rpcmem_to_fd_t>(
        GetProcAddress(g_cdsp_dll, "rpcmem_to_fd")
    );
    g_fn_fastrpc_mmap = reinterpret_cast<pfn_fastrpc_mmap_t>(
        GetProcAddress(g_cdsp_dll, "fastrpc_mmap")
    );
    g_fn_fastrpc_munmap = reinterpret_cast<pfn_fastrpc_munmap_t>(
        GetProcAddress(g_cdsp_dll, "fastrpc_munmap")
    );
    return g_fn_open != nullptr && g_fn_invoke != nullptr && g_fn_close != nullptr &&
        g_fn_sess_ctrl != nullptr && g_fn_dq_create != nullptr && g_fn_dq_close != nullptr &&
        g_fn_dq_export != nullptr && g_fn_dq_write_nb != nullptr && g_fn_dq_read_nb != nullptr &&
        g_fn_rpcmem_init != nullptr && g_fn_rpcmem_deinit != nullptr &&
        g_fn_rpcmem_alloc2 != nullptr && g_fn_rpcmem_free != nullptr &&
        g_fn_rpcmem_to_fd != nullptr && g_fn_fastrpc_mmap != nullptr &&
        g_fn_fastrpc_munmap != nullptr;
}

static bool open_htp_session(remote_handle64 *handle_out, int *domain_id_out) noexcept {
    HL_ASSERT(handle_out != nullptr && domain_id_out != nullptr);
    HL_ASSERT(g_fn_sess_ctrl != nullptr);
    int domain_id = CDSP_DOMAIN_ID;
    char dom_name[] = "cdsp";
    struct remote_rpc_effective_domain_id eff = {};
    eff.domain_name = dom_name;
    eff.domain_name_len = 4u;
    if (remote_session_control(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, &eff, sizeof(eff)) == 0) {
        domain_id = static_cast<int>(eff.effective_domain_id);
    }
    struct remote_rpc_control_unsigned_module uns = {domain_id, 1};
    const int uerr = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &uns, sizeof(uns));
    if (uerr != 0) {
        std::printf("HAL_ERR unsigned module control failed err=0x%08x\n", uerr);
        return false;
    }
    char mod_uri[] = "file:///libhexlight-htp-v81.so?hexlight_htp_skel_handle_invoke&_modver=1.0";
    char sess_uri[256] = {};
    struct remote_rpc_get_uri req = {};
    req.domain_name = dom_name;
    req.domain_name_len = 4u;
    req.session_id = 0u;
    req.module_uri = mod_uri;
    req.module_uri_len = static_cast<uint32_t>(std::strlen(mod_uri));
    req.uri = sess_uri;
    req.uri_len = sizeof(sess_uri);
    if (remote_session_control(FASTRPC_GET_URI, &req, sizeof(req)) != 0) {
        std::snprintf(sess_uri, sizeof(sess_uri), "%s&_dom=cdsp&_session=0", mod_uri);
    }
    const int oerr = hexlight_htp_open(sess_uri, handle_out);
    if (oerr != 0) {
        std::printf("HAL_ERR hexlight_htp_open failed err=0x%08x\n", oerr);
        return false;
    }
    *domain_id_out = domain_id;
    return true;
}

static f64 hal_compute_nmse(const f64 *ref, const f32 *act, u32 count) noexcept {
    HL_ASSERT(ref != nullptr && act != nullptr);
    HL_ASSERT(count > 0u);
    f64 err_sq = 0.0;
    f64 ref_sq = 0.0;
    for (u32 i = 0u; i < count; ++i) {
        const f64 d = static_cast<f64>(act[i]) - ref[i];
        err_sq += d * d;
        ref_sq += ref[i] * ref[i];
    }
    return (ref_sq > 1e-18) ? (err_sq / ref_sq) : err_sq;
}

static void hal_fill_random_case(
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    u16 *raw_w,
    f32 *suh,
    f32 *svh,
    f32 *x_in
) noexcept {
    HL_ASSERT(raw_w != nullptr && suh != nullptr && svh != nullptr && x_in != nullptr);
    HL_ASSERT(exl3_valid_bits2(bits2));
    const u64 raw_words = exl3_matrix_raw_words(rows_n, cols_k, bits2);
    Prng rng;
    prng_init(&rng, 0x7700ULL + bits2);
    for (u64 i = 0u; i < raw_words; ++i) {
        raw_w[i] = static_cast<u16>(prng_u64(&rng) & 0xFFFFu);
    }
    for (u32 k = 0u; k < cols_k; ++k) {
        suh[k] = 0.5f + 0.5f * prng_f32_signed(&rng);
        x_in[k] = prng_f32_signed(&rng);
    }
    for (u32 n = 0u; n < rows_n; ++n) {
        svh[n] = 0.04f + 0.02f * prng_f32_signed(&rng);
    }
}

static bool run_legacy_spike_check(remote_handle64 handle, Arena *arena) noexcept {
    HL_ASSERT(handle != 0 && arena != nullptr);
    HL_ASSERT(arena->base != nullptr);
    const u32 rows_n = 512u;
    const u32 cols_k = 2048u;
    const u32 bits2 = 6u;
    const u64 mark = arena_checkpoint(arena);
    const u64 raw_words = exl3_matrix_raw_words(rows_n, cols_k, bits2);
    const u64 htp_bytes = exl3_matrix_htp_bytes(rows_n, cols_k, bits2);
    u16 *raw_w = static_cast<u16 *>(arena_alloc_aligned(arena, raw_words * 2u, 128u));
    u32 *htp_w = static_cast<u32 *>(arena_alloc_aligned(arena, htp_bytes, 128u));
    f32 *suh = static_cast<f32 *>(arena_alloc_aligned(arena, cols_k * 4u, 128u));
    f32 *svh = static_cast<f32 *>(arena_alloc_aligned(arena, rows_n * 4u, 128u));
    f32 *x_in = static_cast<f32 *>(arena_alloc_aligned(arena, cols_k * 4u, 128u));
    f32 *y_htp = static_cast<f32 *>(arena_alloc_aligned(arena, rows_n * 4u, 128u));
    f64 *y_ref = static_cast<f64 *>(arena_alloc_aligned(arena, rows_n * 8u, 128u));
    hal_fill_random_case(rows_n, cols_k, bits2, raw_w, suh, svh, x_in);
    (void) exl3_repack_raw_to_htp(raw_w, rows_n, cols_k, bits2, htp_w);
    (void) exl3_reference_gemv_f64(raw_w, suh, svh, x_in, rows_n, cols_k, bits2, arena, y_ref);
    u64 cycles = 0u;
    const int rc = hexlight_htp_exl3_gemv_spike(
        handle, rows_n, cols_k, bits2, 0u, reinterpret_cast<const uint8_t *>(htp_w),
        static_cast<int>(htp_bytes), x_in, static_cast<int>(cols_k),
        suh, static_cast<int>(cols_k), svh, static_cast<int>(rows_n),
        y_htp, static_cast<int>(rows_n), &cycles
    );
    const f64 nmse = hal_compute_nmse(y_ref, y_htp, rows_n);
    const bool pass = (rc == AEE_SUCCESS) && (nmse <= 1e-5);
    std::printf(
        "HTP_LEGACY_SPIKE shape=2048x512 bits2=6 rc=0x%08x nmse=%.6e cycles=%llu status=%s\n",
        static_cast<unsigned>(rc), nmse, static_cast<unsigned long long>(cycles),
        pass ? "PASS" : "FAIL"
    );
    arena_rewind(arena, mark);
    return pass;
}

static bool hal_alloc_queue_bufs(int domain_id, HalQueueBufs *b) noexcept {
    HL_ASSERT(b != nullptr && g_fn_rpcmem_alloc2 != nullptr);
    HL_ASSERT(g_fn_rpcmem_to_fd != nullptr && g_fn_fastrpc_mmap != nullptr);
    std::memset(b, 0, sizeof(*b));
    b->w_cap = 8ULL * 1024ULL * 1024ULL;
    b->x_cap = 512ULL * 1024ULL;
    b->y_cap = 4ULL * 1024ULL * 1024ULL;
    b->w_ptr = g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_CACHED, b->w_cap);
    b->x_ptr = g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_CACHED, b->x_cap);
    b->y_ptr = g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_CACHED, b->y_cap);
    if (b->w_ptr == nullptr || b->x_ptr == nullptr || b->y_ptr == nullptr) {
        std::printf(
            "HAL_ERR rpcmem_alloc2 failed w=%p x=%p y=%p\n",
            b->w_ptr, b->x_ptr, b->y_ptr
        );
        return false;
    }
    b->w_fd = g_fn_rpcmem_to_fd(b->w_ptr);
    b->x_fd = g_fn_rpcmem_to_fd(b->x_ptr);
    b->y_fd = g_fn_rpcmem_to_fd(b->y_ptr);
    if (b->w_fd < 0 || b->x_fd < 0 || b->y_fd < 0) {
        std::printf(
            "HAL_ERR rpcmem_to_fd failed fds=%d,%d,%d\n",
            b->w_fd, b->x_fd, b->y_fd
        );
        return false;
    }
    const int mw = g_fn_fastrpc_mmap(domain_id, b->w_fd, b->w_ptr, 0, b->w_cap, FASTRPC_MAP_FD);
    const int mx = g_fn_fastrpc_mmap(domain_id, b->x_fd, b->x_ptr, 0, b->x_cap, FASTRPC_MAP_FD);
    const int my = g_fn_fastrpc_mmap(domain_id, b->y_fd, b->y_ptr, 0, b->y_cap, FASTRPC_MAP_FD);
    if (mw != 0 || mx != 0 || my != 0) {
        std::printf(
            "HAL_ERR fastrpc_mmap domain=%d mw=0x%x mx=0x%x my=0x%x\n",
            domain_id, static_cast<unsigned>(mw),
            static_cast<unsigned>(mx), static_cast<unsigned>(my)
        );
        return false;
    }
    return true;
}

static void hal_free_queue_bufs(int domain_id, HalQueueBufs *b) noexcept {
    HL_ASSERT(b != nullptr && g_fn_rpcmem_free != nullptr);
    HL_ASSERT(g_fn_fastrpc_munmap != nullptr);
    if (b->w_ptr != nullptr) {
        (void) g_fn_fastrpc_munmap(domain_id, b->w_fd, b->w_ptr, b->w_cap);
        g_fn_rpcmem_free(b->w_ptr);
    }
    if (b->x_ptr != nullptr) {
        (void) g_fn_fastrpc_munmap(domain_id, b->x_fd, b->x_ptr, b->x_cap);
        g_fn_rpcmem_free(b->x_ptr);
    }
    if (b->y_ptr != nullptr) {
        (void) g_fn_fastrpc_munmap(domain_id, b->y_fd, b->y_ptr, b->y_cap);
        g_fn_rpcmem_free(b->y_ptr);
    }
    std::memset(b, 0, sizeof(*b));
}

static AEEResult hal_dq_write_bounded(
    dspqueue_t q,
    u32 nbufs,
    struct dspqueue_buffer *bufs,
    const void *msg,
    u32 msg_len
) noexcept {
    HL_ASSERT(q != nullptr && g_fn_dq_write_nb != nullptr);
    HL_ASSERT(msg != nullptr && msg_len > 0u);
    struct dspqueue_buffer dummy = {};
    AEEResult rc = g_fn_dq_write_nb(
        q, 0u, nbufs, bufs, msg_len, static_cast<const uint8_t *>(msg)
    );
    if (nbufs == 0u && rc == AEE_EBADPARM) {
        bufs = &dummy;
        rc = g_fn_dq_write_nb(
            q, 0u, 0u, bufs, msg_len, static_cast<const uint8_t *>(msg)
        );
        std::printf("HAL_DQ_WR_DUMMY rc=0x%x\n", static_cast<unsigned>(rc));
    }
    const ULONGLONG t0 = GetTickCount64();
    while (rc == AEE_EWOULDBLOCK && (GetTickCount64() - t0) < HAL_DQ_TIMEOUT_MS) {
        SwitchToThread();
        rc = g_fn_dq_write_nb(
            q, 0u, nbufs, bufs, msg_len, static_cast<const uint8_t *>(msg)
        );
    }
    return rc;
}

static AEEResult hal_dq_read_bounded(dspqueue_t q, htp_resp_packet *resp_out) noexcept {
    HL_ASSERT(q != nullptr && resp_out != nullptr);
    HL_ASSERT(g_fn_dq_read_nb != nullptr);
    const ULONGLONG t0 = GetTickCount64();
    for (;;) {
        uint32_t fl = 0u;
        uint32_t nb = 0u;
        uint32_t rl = 0u;
        struct dspqueue_buffer rb[1] = {};
        const AEEResult rc = g_fn_dq_read_nb(
            q, &fl, 1u, &nb, rb, sizeof(*resp_out), &rl,
            reinterpret_cast<uint8_t *>(resp_out)
        );
        if (rc != AEE_EWOULDBLOCK) {
            return (rc == AEE_SUCCESS && rl != sizeof(*resp_out)) ? AEE_EBADITEM : rc;
        }
        if ((GetTickCount64() - t0) >= HAL_DQ_TIMEOUT_MS) {
            break;
        }
        SwitchToThread();
    }
    return AEE_EEXPIRED;
}

static bool hal_send_ctrl_pkt(
    dspqueue_t q,
    u32 op,
    u32 seq_id,
    htp_resp_packet *resp_out
) noexcept {
    HL_ASSERT(q != nullptr && resp_out != nullptr);
    htp_req_packet req = {};
    req.magic = HTP_QUEUE_MAGIC;
    req.op = op;
    req.seq_id = seq_id;
    const AEEResult wr = hal_dq_write_bounded(q, 0u, nullptr, &req, sizeof(req));
    if (wr != AEE_SUCCESS) {
        std::printf("HAL_ERR ctrl op=%u wr=0x%x\n", op, static_cast<unsigned>(wr));
        return false;
    }
    const AEEResult rr = hal_dq_read_bounded(q, resp_out);
    if (rr != AEE_SUCCESS || resp_out->status != 0) {
        std::printf(
            "HAL_ERR ctrl op=%u wr=0x%x rr=0x%x st=0x%x\n",
            op, static_cast<unsigned>(wr), static_cast<unsigned>(rr),
            static_cast<unsigned>(resp_out->status)
        );
        return false;
    }
    return true;
}

static inline void hal_set_dq_buf(
    struct dspqueue_buffer *d,
    int fd,
    u64 off,
    u64 size,
    u32 flags,
    void *base_ptr
) noexcept {
    HL_ASSERT(d != nullptr && base_ptr != nullptr);
    HL_ASSERT(fd >= 0 && size > 0u);
    d->fd = static_cast<uint32_t>(fd);
    d->offset = static_cast<uint32_t>(off);
    d->size = static_cast<uint32_t>(size);
    d->flags = flags;
    d->ptr = static_cast<uint8_t *>(base_ptr) + off;
}

static bool hal_submit_gemv_pkt(
    dspqueue_t q,
    const HalQueueBufs *b,
    u32 seq_id,
    u32 flags,
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    u32 scale_dtype,
    u32 spoil_mask,
    u64 b0_off,
    u64 b0_size,
    u64 x_off,
    u64 y_off,
    u64 w_off,
    u64 suh_off,
    u64 svh_off
) noexcept {
    HL_ASSERT(q != nullptr && b != nullptr);
    HL_ASSERT(exl3_valid_bits2(bits2));
    struct dspqueue_buffer dbufs[3] = {};
    const u32 fl_in = DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER |
        DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT;
    hal_set_dq_buf(&dbufs[0], b->w_fd, b0_off, b0_size, fl_in, b->w_ptr);
    hal_set_dq_buf(&dbufs[1], b->x_fd, x_off, cols_k * 4u, fl_in, b->x_ptr);
    hal_set_dq_buf(&dbufs[2], b->y_fd, y_off, rows_n * 4u, 0u, b->y_ptr);

    htp_req_packet req = {};
    req.magic = HTP_QUEUE_MAGIC;
    req.op = HTP_OP_EXL3_GEMV;
    req.seq_id = seq_id;
    req.flags = flags;
    req.rows_n = rows_n;
    req.cols_k = cols_k;
    req.bits2 = bits2;
    req.spoil_mask = spoil_mask;
    req.worker_count = HTP_MAX_WORKERS;
    req.scale_dtype = scale_dtype;
    req.batch_m = 1u;
    req.weights_offset_bytes = w_off;
    req.suh_offset_bytes = suh_off;
    req.svh_offset_bytes = svh_off;
    return hal_dq_write_bounded(q, 3u, dbufs, &req, sizeof(req)) == AEE_SUCCESS;
}

static u64 hal_stage_gemv_case(
    Arena *arena,
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    u32 scale_dtype,
    u8 *b0_dst,
    f32 *x_dst,
    f64 *y_ref_out,
    u64 *suh_off_out,
    u64 *svh_off_out
) noexcept {
    HL_ASSERT(arena != nullptr && b0_dst != nullptr && x_dst != nullptr && y_ref_out != nullptr);
    HL_ASSERT(suh_off_out != nullptr && svh_off_out != nullptr);
    const u64 mark = arena_checkpoint(arena);
    const u64 raw_words = exl3_matrix_raw_words(rows_n, cols_k, bits2);
    const u64 htp_bytes = exl3_matrix_htp_bytes(rows_n, cols_k, bits2);
    u16 *raw_w = static_cast<u16 *>(arena_alloc_aligned(arena, raw_words * 2u, 128u));
    f32 *suh_f32 = static_cast<f32 *>(arena_alloc_aligned(arena, cols_k * 4u, 128u));
    f32 *svh_f32 = static_cast<f32 *>(arena_alloc_aligned(arena, rows_n * 4u, 128u));
    hal_fill_random_case(rows_n, cols_k, bits2, raw_w, suh_f32, svh_f32, x_dst);
    (void) exl3_repack_raw_to_htp(raw_w, rows_n, cols_k, bits2, reinterpret_cast<u32 *>(b0_dst));
    const u64 sd_bytes = (scale_dtype == HTP_SCALE_F16) ? 2ULL : 4ULL;
    const u64 suh_off = htp_bytes;
    const u64 svh_off = suh_off + static_cast<u64>(cols_k) * sd_bytes;
    const u64 tot = align_up_u64(svh_off + static_cast<u64>(rows_n) * sd_bytes, 128ULL);
    if (scale_dtype == HTP_SCALE_F16) {
        u16 *suh_h = reinterpret_cast<u16 *>(b0_dst + suh_off);
        u16 *svh_h = reinterpret_cast<u16 *>(b0_dst + svh_off);
        for (u32 k = 0u; k < cols_k; ++k) {
            suh_h[k] = exl3_f32_to_f16_rtne(suh_f32[k]);
            suh_f32[k] = exl3_f16_to_f32(suh_h[k]);
        }
        for (u32 n = 0u; n < rows_n; ++n) {
            svh_h[n] = exl3_f32_to_f16_rtne(svh_f32[n]);
            svh_f32[n] = exl3_f16_to_f32(svh_h[n]);
        }
    } else {
        std::memcpy(b0_dst + suh_off, suh_f32, cols_k * 4u);
        std::memcpy(b0_dst + svh_off, svh_f32, rows_n * 4u);
    }
    (void) exl3_reference_gemv_f64(
        raw_w, suh_f32, svh_f32, x_dst, rows_n, cols_k, bits2, arena, y_ref_out
    );
    *suh_off_out = suh_off;
    *svh_off_out = svh_off;
    HL_ASSERT(tot >= svh_off);
    arena_rewind(arena, mark);
    return tot;
}

static bool hal_run_queue_gemv_case(
    dspqueue_t q,
    const HalQueueBufs *b,
    Arena *arena,
    u32 seq_id,
    u32 bits2,
    u32 scale_dtype,
    u32 flags,
    u32 spoil_mask,
    bool *ok_out
) noexcept {
    HL_ASSERT(q != nullptr && b != nullptr && arena != nullptr && ok_out != nullptr);
    HL_ASSERT(exl3_valid_bits2(bits2));
    const u32 rows_n = 512u;
    const u32 cols_k = 2048u;
    const u64 mark = arena_checkpoint(arena);
    f64 *y_ref = static_cast<f64 *>(arena_alloc_aligned(arena, rows_n * 8u, 128u));
    u64 suh_off = 0u;
    u64 svh_off = 0u;
    const u64 b0_bytes = hal_stage_gemv_case(
        arena, rows_n, cols_k, bits2, scale_dtype, static_cast<u8 *>(b->w_ptr),
        static_cast<f32 *>(b->x_ptr), y_ref, &suh_off, &svh_off
    );
    LARGE_INTEGER t0 = {};
    LARGE_INTEGER t1 = {};
    LARGE_INTEGER freq = {};
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t0);
    const bool sub = hal_submit_gemv_pkt(
        q, b, seq_id, flags, rows_n, cols_k, bits2, scale_dtype, spoil_mask,
        0ULL, b0_bytes, 0ULL, 0ULL, 0ULL, suh_off, svh_off
    );
    htp_resp_packet resp = {};
    const AEEResult rr = sub ? hal_dq_read_bounded(q, &resp) : AEE_EFAILED;
    QueryPerformanceCounter(&t1);
    const u64 wall_us = static_cast<u64>(
        ((t1.QuadPart - t0.QuadPart) * 1000000LL) / freq.QuadPart
    );
    const f64 nmse = hal_compute_nmse(y_ref, static_cast<const f32 *>(b->y_ptr), rows_n);
    const bool is_i8 = (flags & HTP_REQ_FLAG_INT8_MODE) != 0u;
    const f64 lim = is_i8 ? 5e-4 : 1e-5;
    const bool expect_bad = (spoil_mask != 0u);
    const bool pass = (rr == AEE_SUCCESS) && (resp.status == 0) &&
        (expect_bad ? (nmse > lim) : (nmse <= lim));
    std::printf(
        "%s shape=2048x512 bits2=%u mode=%s scale=%s w=%u vtcm=%uKiB rr=0x%x st=0x%x "
        "nmse=%.6e cycles=%llu wall=%lluus status=%s\n",
        expect_bad ? "HTP_QUEUE_NEG" : "HTP_QUEUE_GEMV",
        bits2, is_i8 ? "INT8_VRMPY" : "FP32",
        (scale_dtype == HTP_SCALE_F16) ? "F16" : "F32",
        resp.workers_used, resp.vtcm_used_kib, static_cast<unsigned>(rr),
        static_cast<unsigned>(resp.status), nmse,
        static_cast<unsigned long long>(resp.dsp_cycles),
        static_cast<unsigned long long>(wall_us),
        pass ? (expect_bad ? "CAUGHT" : "PASS") : "FAIL"
    );
    *ok_out = pass;
    arena_rewind(arena, mark);
    return pass;
}

static void hal_build_ref_hmx_tiles(
    const u32 *htp_ptr,
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    u16 *hmx_ref
) noexcept {
    HL_ASSERT(htp_ptr != nullptr && hmx_ref != nullptr && exl3_valid_bits2(bits2));
    HL_ASSERT((rows_n % EXL3_SUPERTILE_N) == 0u && (cols_k % EXL3_SUPERTILE_K) == 0u);
    Exl3BitWindow wnk[EXL3_TILE_ELEMS];
    exl3_build_bit_windows_nk(bits2, wnk);
    const u32 sk_cnt = cols_k / EXL3_SUPERTILE_K;
    const u32 sn_cnt = rows_n / EXL3_SUPERTILE_N;
    const u32 tn32_cnt = rows_n / EXL3_HMX_TILE_DIM;
    const u64 st_words = exl3_supertile_bytes(bits2) / 4u;
    u16 st_hmx[EXL3_HMX_SUPERTILE_TILES * EXL3_HMX_TILE_ELEMS];
    for (u32 sk = 0u; sk < sk_cnt; ++sk) {
        for (u32 sn = 0u; sn < sn_cnt; ++sn) {
            exl3_dequant_supertile_hmx_fp16(
                htp_ptr + (static_cast<u64>(sn) * sk_cnt + sk) * st_words, bits2, wnk, st_hmx
            );
            for (u32 tk32 = 0u; tk32 < 4u; ++tk32) {
                for (u32 tn32 = 0u; tn32 < 2u; ++tn32) {
                    const u64 tidx = static_cast<u64>(sk * 4u + tk32) * tn32_cnt +
                        (sn * 2u + tn32);
                    std::memcpy(hmx_ref + tidx * EXL3_HMX_TILE_ELEMS,
                        st_hmx + (tk32 * 2u + tn32) * EXL3_HMX_TILE_ELEMS, EXL3_HMX_TILE_BYTES);
                }
            }
        }
    }
}

static bool hal_run_queue_dequant_fp16_case(
    dspqueue_t q,
    const HalQueueBufs *b,
    Arena *arena,
    u32 seq_id,
    u32 udma_flag
) noexcept {
    HL_ASSERT(q != nullptr && b != nullptr && arena != nullptr);
    HL_ASSERT(b->y_cap >= 2ULL * 512ULL * 2048ULL);
    const u32 rows_n = 512u;
    const u32 cols_k = 2048u;
    const u32 bits2 = 6u;
    const u64 mark = arena_checkpoint(arena);
    const u64 htp_bytes = exl3_matrix_htp_bytes(rows_n, cols_k, bits2);
    f64 *y_dummy = static_cast<f64 *>(arena_alloc_aligned(arena, rows_n * 8u, 128u));
    u16 *hmx_ref = static_cast<u16 *>(arena_alloc_aligned(arena, rows_n * cols_k * 2u, 128u));
    u64 suh_off = 0u;
    u64 svh_off = 0u;
    (void) hal_stage_gemv_case(
        arena, rows_n, cols_k, bits2, HTP_SCALE_F32, static_cast<u8 *>(b->w_ptr),
        static_cast<f32 *>(b->x_ptr), y_dummy, &suh_off, &svh_off
    );
    hal_build_ref_hmx_tiles(static_cast<const u32 *>(b->w_ptr), rows_n, cols_k, bits2, hmx_ref);
    struct dspqueue_buffer dbufs[2] = {};
    const u32 fl_in = DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER |
        DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT;
    hal_set_dq_buf(&dbufs[0], b->w_fd, 0ULL, htp_bytes, fl_in, b->w_ptr);
    hal_set_dq_buf(&dbufs[1], b->y_fd, 0ULL, rows_n * cols_k * 2ULL, 0u, b->y_ptr);
    htp_req_packet req = {HTP_QUEUE_MAGIC, HTP_OP_EXL3_DEQUANT_FP16, seq_id,
        udma_flag, rows_n, cols_k, bits2, 0u, HTP_MAX_WORKERS, 0u, 1u, 0u,
        0u, 0u, 0u};
    htp_resp_packet resp = {};
    const AEEResult wr = hal_dq_write_bounded(q, 2u, dbufs, &req, sizeof(req));
    const AEEResult rr = (wr == AEE_SUCCESS) ? hal_dq_read_bounded(q, &resp) : wr;
    const bool io_ok = (rr == AEE_SUCCESS) && (resp.status == 0);
    const u16 *hmx_act = static_cast<const u16 *>(b->y_ptr);
    u32 max_ulp = 0u;
    f64 err_sq = 0.0;
    f64 ref_sq = 0.0;
    for (u32 i = 0u; i < rows_n * cols_k; ++i) {
        const u32 d = (hmx_act[i] > hmx_ref[i])
            ? (hmx_act[i] - hmx_ref[i]) : (hmx_ref[i] - hmx_act[i]);
        if (d > max_ulp) {
            max_ulp = d;
        }
        const f64 df = static_cast<f64>(exl3_f16_to_f32(hmx_act[i])) - exl3_f16_to_f32(hmx_ref[i]);
        err_sq += df * df;
        ref_sq += static_cast<f64>(exl3_f16_to_f32(hmx_ref[i])) * exl3_f16_to_f32(hmx_ref[i]);
    }
    const f64 nmse = (ref_sq > 1e-18) ? (err_sq / ref_sq) : err_sq;
    const bool pass = io_ok && (max_ulp <= 1u) && (nmse <= 1e-6);
    std::printf(
        "HTP_QUEUE_DEQUANT_FP16 shape=2048x512 bits2=6 max_ulp=%u nmse=%.6e "
        "rr=0x%x st=0x%x cycles=%llu vtcm=%uKiB status=%s\n",
        max_ulp, nmse, static_cast<unsigned>(rr), static_cast<unsigned>(resp.status),
        static_cast<unsigned long long>(resp.dsp_cycles),
        resp.vtcm_used_kib, pass ? "PASS" : "FAIL"
    );
    arena_rewind(arena, mark);
    return pass;
}

static u64 hal_stage_prefill_case(
    Arena *arena,
    u32 batch_m,
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    u8 *b0,
    f32 *x_dst,
    f64 *y_ref,
    u64 *suh_off_out,
    u64 *svh_off_out
) noexcept {
    HL_ASSERT(arena != nullptr && b0 != nullptr && x_dst != nullptr && y_ref != nullptr);
    HL_ASSERT(suh_off_out != nullptr && svh_off_out != nullptr);
    const u64 mark = arena_checkpoint(arena);
    const u64 raw_words = exl3_matrix_raw_words(rows_n, cols_k, bits2);
    const u64 htp_bytes = exl3_matrix_htp_bytes(rows_n, cols_k, bits2);
    u16 *raw_w = static_cast<u16 *>(arena_alloc_aligned(arena, raw_words * 2u, 128u));
    f32 *suh = static_cast<f32 *>(arena_alloc_aligned(arena, cols_k * 4u, 128u));
    f32 *svh = static_cast<f32 *>(arena_alloc_aligned(arena, rows_n * 4u, 128u));
    Prng rng;
    prng_init(&rng, 0x7700ULL + bits2);
    hal_fill_random_case(rows_n, cols_k, bits2, raw_w, suh, svh, x_dst);
    for (u32 i = cols_k; i < batch_m * cols_k; ++i) {
        x_dst[i] = prng_f32_signed(&rng);
    }
    (void) exl3_repack_raw_to_htp(raw_w, rows_n, cols_k, bits2, reinterpret_cast<u32 *>(b0));
    *suh_off_out = htp_bytes;
    *svh_off_out = htp_bytes + cols_k * 4u;
    const u64 b0_bytes = align_up_u64(*svh_off_out + rows_n * 4u, 128ULL);
    std::memcpy(b0 + *suh_off_out, suh, cols_k * 4u);
    std::memcpy(b0 + *svh_off_out, svh, rows_n * 4u);
    (void) exl3_reference_gemm_f64(
        raw_w, suh, svh, x_dst, batch_m, rows_n, cols_k, bits2, arena, y_ref
    );
    arena_rewind(arena, mark);
    return b0_bytes;
}

static bool hal_run_queue_prefill_fp16_case(
    dspqueue_t q,
    const HalQueueBufs *b,
    Arena *arena,
    u32 seq_id,
    u32 udma_flag
) noexcept {
    HL_ASSERT(q != nullptr && b != nullptr && arena != nullptr);
    HL_ASSERT(b->x_cap >= 32ULL * 2048ULL * 4ULL && b->y_cap >= 32ULL * 512ULL * 4ULL);
    const u32 batch_m = 32u;
    const u32 rows_n = 512u;
    const u32 cols_k = 2048u;
    const u32 bits2 = 6u;
    const u64 mark = arena_checkpoint(arena);
    f64 *y_ref = static_cast<f64 *>(arena_alloc_aligned(arena, batch_m * rows_n * 8u, 128u));
    u64 suh_off = 0u;
    u64 svh_off = 0u;
    const u64 b0_bytes = hal_stage_prefill_case(
        arena, batch_m, rows_n, cols_k, bits2, static_cast<u8 *>(b->w_ptr),
        static_cast<f32 *>(b->x_ptr), y_ref, &suh_off, &svh_off
    );
    struct dspqueue_buffer dbufs[3] = {};
    const u32 fl_in = DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER |
        DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT;
    hal_set_dq_buf(&dbufs[0], b->w_fd, 0ULL, b0_bytes, fl_in, b->w_ptr);
    hal_set_dq_buf(&dbufs[1], b->x_fd, 0ULL, batch_m * cols_k * 4ULL, fl_in, b->x_ptr);
    hal_set_dq_buf(&dbufs[2], b->y_fd, 0ULL, batch_m * rows_n * 4ULL, 0u, b->y_ptr);
    htp_req_packet req = {HTP_QUEUE_MAGIC, HTP_OP_EXL3_PREFILL_FP16, seq_id,
        udma_flag, rows_n, cols_k, bits2, 0u, HTP_MAX_WORKERS, HTP_SCALE_F32,
        batch_m, 0u, 0u, suh_off, svh_off};
    htp_resp_packet resp = {};
    const AEEResult wr = hal_dq_write_bounded(q, 3u, dbufs, &req, sizeof(req));
    const AEEResult rr = (wr == AEE_SUCCESS) ? hal_dq_read_bounded(q, &resp) : wr;
    const bool io_ok = (rr == AEE_SUCCESS) && (resp.status == 0);
    const f64 nmse = hal_compute_nmse(y_ref, static_cast<const f32 *>(b->y_ptr), batch_m * rows_n);
    const bool pass = io_ok && (nmse <= 5e-4);
    std::printf(
        "HTP_QUEUE_PREFILL_FP16 m=32 shape=2048x512 bits2=6 rr=0x%x st=0x%x nmse=%.6e "
        "cycles=%llu vtcm=%uKiB status=%s\n",
        static_cast<unsigned>(rr), static_cast<unsigned>(resp.status), nmse,
        static_cast<unsigned long long>(resp.dsp_cycles),
        resp.vtcm_used_kib, pass ? "PASS" : "FAIL"
    );
    arena_rewind(arena, mark);
    return pass;
}

static bool hal_run_pipelined_batch(
    dspqueue_t q,
    const HalQueueBufs *b,
    Arena *arena,
    u32 udma_flag
) noexcept {
    HL_ASSERT(q != nullptr && b != nullptr && arena != nullptr);
    HL_ASSERT(b->w_cap >= 4ULL * 1024ULL * 1024ULL);
    const u32 rows_n = 512u;
    const u32 cols_k = 2048u;
    const u32 batch_bits[4] = {5u, 6u, 7u, 8u};
    const u64 mark = arena_checkpoint(arena);
    f64 *y_refs[4] = {};
    u64 w_off = 0u;
    bool sub_ok = true;
    for (u32 i = 0u; i < 4u; ++i) {
        y_refs[i] = static_cast<f64 *>(arena_alloc_aligned(arena, rows_n * 8u, 128u));
        u64 suh_off = 0u;
        u64 svh_off = 0u;
        const u64 x_off = static_cast<u64>(i) * cols_k * 4ULL;
        const u64 y_off = static_cast<u64>(i) * rows_n * 4ULL;
        const u64 b0_len = hal_stage_gemv_case(
            arena, rows_n, cols_k, batch_bits[i], HTP_SCALE_F32,
            static_cast<u8 *>(b->w_ptr) + w_off,
            reinterpret_cast<f32 *>(static_cast<u8 *>(b->x_ptr) + x_off),
            y_refs[i], &suh_off, &svh_off
        );
        sub_ok = sub_ok && hal_submit_gemv_pkt(
            q, b, 100u + i, udma_flag, rows_n, cols_k, batch_bits[i], HTP_SCALE_F32,
            0u, w_off, b0_len, x_off, y_off, 0ULL, suh_off, svh_off
        );
        w_off += b0_len;
    }
    bool all_ok = sub_ok;
    for (u32 i = 0u; i < 4u; ++i) {
        htp_resp_packet resp = {};
        const AEEResult rr = hal_dq_read_bounded(q, &resp);
        const f32 *y_act = reinterpret_cast<const f32 *>(
            static_cast<const u8 *>(b->y_ptr) + static_cast<u64>(i) * rows_n * 4ULL
        );
        const f64 nmse = hal_compute_nmse(y_refs[i], y_act, rows_n);
        all_ok = all_ok && (rr == AEE_SUCCESS) && (resp.status == 0) &&
            (resp.seq_id == 100u + i) && (nmse <= 1e-5);
    }
    std::printf("HTP_QUEUE_BATCH count=4 status=%s\n", all_ok ? "PASS" : "FAIL");
    arena_rewind(arena, mark);
    return all_ok;
}

static void hal_probe_extended_map(remote_handle64 handle, int domain_id) noexcept {
    HL_ASSERT(handle != 0 && g_fn_rpcmem_alloc2 != nullptr);
    HL_ASSERT(g_fn_fastrpc_mmap != nullptr && g_fn_fastrpc_munmap != nullptr);
    void *ptr = g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_CACHED, 65536ULL);
    if (ptr == nullptr) {
        return;
    }
    const int fd = g_fn_rpcmem_to_fd(ptr);
    uint64_t ext_va = 0ULL;
    const int mrc = g_fn_fastrpc_mmap(
        domain_id, fd, ptr, 0, 65536ULL, FASTRPC_MAP_FD_DELAYED_EXTENDED
    );
    int hrc = AEE_EUNSUPPORTED;
    if (mrc == 0) {
        hrc = hexlight_htp_map_fd_extended(handle, fd, 65536ULL, &ext_va);
        if (hrc == 0 && ext_va != 0ULL) {
            (void) hexlight_htp_unmap_fd_extended(handle, ext_va, 65536ULL);
        }
        (void) g_fn_fastrpc_munmap(domain_id, fd, ptr, 65536ULL);
    }
    g_fn_rpcmem_free(ptr);
    std::printf(
        "HTP_EXT_MAP_PROBE mmap_rc=%d htp_rc=0x%x va=0x%016llx\n",
        mrc, static_cast<unsigned>(hrc), static_cast<unsigned long long>(ext_va)
    );
}

static bool hal_open_queue_and_bufs(
    remote_handle64 handle,
    int domain_id,
    dspqueue_t *q_out,
    HalQueueBufs *bufs_out,
    uint64_t *ext_probe_out
) noexcept {
    HL_ASSERT(handle != 0 && q_out != nullptr && bufs_out != nullptr);
    HL_ASSERT(ext_probe_out != nullptr && g_fn_dq_create != nullptr);
    HL_ASSERT(g_fn_dq_export != nullptr && g_fn_dq_close != nullptr);
    *q_out = nullptr;
    *ext_probe_out = 0ULL;
    std::memset(bufs_out, 0, sizeof(*bufs_out));
    uint64_t qid = 0u;
    const AEEResult rc_c = g_fn_dq_create(
        domain_id, 0u, 65536u, 65536u, nullptr, nullptr, nullptr, q_out
    );
    if (rc_c != 0) {
        std::printf(
            "HAL_ERR dspqueue_create domain=%d rc=0x%x\n",
            domain_id, static_cast<unsigned>(rc_c)
        );
        return false;
    }
    const AEEResult rc_e = g_fn_dq_export(*q_out, &qid);
    if (rc_e != 0) {
        std::printf("HAL_ERR dspqueue_export rc=0x%x\n", static_cast<unsigned>(rc_e));
        (void) g_fn_dq_close(*q_out);
        *q_out = nullptr;
        return false;
    }
    uint32_t aw = 0u;
    const int rc_s = hexlight_htp_queue_start(handle, qid, HTP_MAX_WORKERS, &aw, ext_probe_out);
    if (rc_s != 0) {
        std::printf(
            "HAL_ERR queue_start rc=0x%x qid=0x%llx\n",
            static_cast<unsigned>(rc_s), static_cast<unsigned long long>(qid)
        );
        (void) g_fn_dq_close(*q_out);
        *q_out = nullptr;
        return false;
    }
    std::printf(
        "HAL_QUEUE_OPEN domain=%d aw=%u qid=0x%llx\n",
        domain_id, aw, static_cast<unsigned long long>(qid)
    );
    if (!hal_alloc_queue_bufs(domain_id, bufs_out)) {
        std::printf("HAL_ERR hal_alloc_queue_bufs failed\n");
        hal_free_queue_bufs(domain_id, bufs_out);
        uint64_t pk = 0u;
        uint64_t cyc = 0u;
        (void) hexlight_htp_queue_stop(handle, &pk, &cyc);
        (void) g_fn_dq_close(*q_out);
        *q_out = nullptr;
        return false;
    }
    return true;
}

static void hal_close_queue_and_bufs(
    remote_handle64 handle,
    int domain_id,
    dspqueue_t q,
    HalQueueBufs *bufs,
    u64 *pkts_out,
    u64 *cycles_out
) noexcept {
    HL_ASSERT(handle != 0 && q != nullptr && bufs != nullptr);
    HL_ASSERT(pkts_out != nullptr && cycles_out != nullptr);
    htp_resp_packet shut = {};
    (void) hal_send_ctrl_pkt(q, HTP_OP_SHUTDOWN, 99u, &shut);
    uint64_t pkts = 0u;
    uint64_t cycles = 0u;
    (void) hexlight_htp_queue_stop(handle, &pkts, &cycles);
    (void) g_fn_dq_close(q);
    hal_free_queue_bufs(domain_id, bufs);
    *pkts_out = pkts;
    *cycles_out = cycles;
}

static bool run_persistent_queue_suite(
    remote_handle64 handle,
    int domain_id,
    Arena *arena,
    u32 udma_flag
) noexcept {
    HL_ASSERT(handle != 0 && arena != nullptr);
    HL_ASSERT(g_fn_dq_read_nb != nullptr && g_fn_dq_write_nb != nullptr);
    dspqueue_t q = nullptr;
    HalQueueBufs bufs;
    uint64_t ext_va_probe = 0u;
    if (!hal_open_queue_and_bufs(handle, domain_id, &q, &bufs, &ext_va_probe)) {
        std::printf("HAL_ERR hal_open_queue_and_bufs failed\n");
        return false;
    }
    htp_resp_packet ping_resp = {};
    bool ok = hal_send_ctrl_pkt(q, HTP_OP_PING, 1u, &ping_resp);
    std::printf(
        "HTP_QUEUE_PING workers=%u vtcm=%uKiB udma=%u ext_va_probe=0x%016llx status=%s\n",
        ping_resp.workers_used, ping_resp.vtcm_used_kib,
        (udma_flag != 0u) ? 1u : 0u, static_cast<unsigned long long>(ext_va_probe),
        ok ? "PASS" : "FAIL"
    );
    if (!ok) {
        uint64_t pk = 0u, cyc = 0u;
        (void) hexlight_htp_queue_stop(handle, &pk, &cyc);
        (void) g_fn_dq_close(q);
        hal_free_queue_bufs(domain_id, &bufs);
        std::printf("HAL_ERR ping_diag pkts=%llu diag=0x%016llx\n",
            static_cast<unsigned long long>(pk), static_cast<unsigned long long>(cyc));
        return false;
    }
    const u32 bitrates[7] = {4u, 5u, 6u, 7u, 8u, 10u, 12u};
    for (u32 i = 0u; i < 7u; ++i) {
        bool case_ok = false;
        (void) hal_run_queue_gemv_case(
            q, &bufs, arena, 10u + i, bitrates[i], HTP_SCALE_F32,
            udma_flag, 0u, &case_ok
        );
        ok = ok && case_ok;
    }
    hal_probe_extended_map(handle, domain_id);
    bool f16_ok = false, i8_ok = true, spoil_ok = false;
    (void) hal_run_queue_gemv_case(
        q, &bufs, arena, 20u, 6u, HTP_SCALE_F16, udma_flag, 0u, &f16_ok
    );
    const u32 i8_bits[4] = {5u, 6u, 10u, 12u};
    for (u32 i = 0u; i < 4u; ++i) {
        bool ci = false;
        (void) hal_run_queue_gemv_case(
            q, &bufs, arena, 21u + i, i8_bits[i], HTP_SCALE_F32,
            HTP_REQ_FLAG_INT8_MODE | udma_flag, 0u, &ci
        );
        i8_ok = i8_ok && ci;
    }
    const bool dequant_ok = hal_run_queue_dequant_fp16_case(q, &bufs, arena, 25u, udma_flag);
    const bool prefill_ok = hal_run_queue_prefill_fp16_case(q, &bufs, arena, 26u, udma_flag);
    const bool batch_ok = hal_run_pipelined_batch(q, &bufs, arena, udma_flag);
    (void) hal_run_queue_gemv_case(
        q, &bufs, arena, 27u, 6u, HTP_SCALE_F32, udma_flag, 1u, &spoil_ok
    );
    ok = ok && f16_ok && i8_ok && dequant_ok && prefill_ok && batch_ok && spoil_ok;

    u64 total_pkts = 0u;
    u64 total_cycles = 0u;
    hal_close_queue_and_bufs(handle, domain_id, q, &bufs, &total_pkts, &total_cycles);
    HL_ASSERT(total_pkts >= 1u || !ok);
    std::printf(
        "HTP_QUEUE_STOP packets=%llu total_cycles=%llu status=%s\n",
        static_cast<unsigned long long>(total_pkts),
        static_cast<unsigned long long>(total_cycles), ok ? "PASS" : "FAIL"
    );
    return ok;
}

static bool run_hlx_file_check(
    remote_handle64 handle,
    int domain_id,
    const char *hlx_path,
    Arena *arena
) noexcept {
    HL_ASSERT(handle != 0 && hlx_path != nullptr && arena != nullptr);
    HL_ASSERT(sizeof(HlxFileHeader) == 128u);
    std::FILE *fp = std::fopen(hlx_path, "rb");
    if (fp == nullptr) {
        return false;
    }
    const u64 mark = arena_checkpoint(arena);
    u8 *hlx_buf = static_cast<u8 *>(arena_alloc_aligned(arena, 6ULL * 1024ULL * 1024ULL, 128u));
    const u64 nread = static_cast<u64>(std::fread(hlx_buf, 1u, 6ULL * 1024ULL * 1024ULL, fp));
    std::fclose(fp);
    HlxFileHeader hdr = {};
    const HlxLayerEntry *entries = nullptr;
    if (hlx_validate_buffer(hlx_buf, nread, true, &hdr, &entries) != STATUS_OK ||
        hdr.layer_count == 0u) {
        arena_rewind(arena, mark);
        return false;
    }
    const HlxLayerEntry &e0 = entries[0];
    dspqueue_t q = nullptr;
    HalQueueBufs bufs;
    uint64_t ext_va = 0u;
    if (!hal_open_queue_and_bufs(handle, domain_id, &q, &bufs, &ext_va)) {
        arena_rewind(arena, mark);
        return false;
    }
    const u64 dbytes = (e0.scale_dtype == ST_DTYPE_F32) ? 4ULL : 2ULL;
    const u64 exp_htp = e0.htp_bytes / e0.expert_count;
    const u64 suh_off = exp_htp;
    const u64 svh_off = suh_off + e0.cols_k * dbytes;
    const u64 b0_tot = svh_off + e0.rows_n * dbytes;
    u8 *w_dst = static_cast<u8 *>(bufs.w_ptr);
    std::memcpy(w_dst, hlx_buf + e0.htp_offset, exp_htp);
    std::memcpy(w_dst + suh_off, hlx_buf + e0.suh_offset, e0.cols_k * dbytes);
    std::memcpy(w_dst + svh_off, hlx_buf + e0.svh_offset, e0.rows_n * dbytes);
    Prng rng;
    prng_init(&rng, 0x1111ULL);
    f32 *x_in = static_cast<f32 *>(bufs.x_ptr);
    for (u32 k = 0u; k < e0.cols_k; ++k) {
        x_in[k] = prng_f32_signed(&rng);
    }
    const u32 sd_wire = (e0.scale_dtype == ST_DTYPE_F32) ? HTP_SCALE_F32 : e0.scale_dtype;
    bool ok = hal_submit_gemv_pkt(
        q, &bufs, 1u, HTP_REQ_FLAG_USE_UDMA, e0.rows_n, e0.cols_k, e0.bits2, sd_wire, 0u,
        0ULL, b0_tot, 0ULL, 0ULL, 0ULL, suh_off, svh_off
    );
    htp_resp_packet resp = {};
    ok = ok && hal_dq_read_bounded(q, &resp) == 0 && resp.status == 0;
    u64 pk = 0u;
    u64 cyc = 0u;
    hal_close_queue_and_bufs(handle, domain_id, q, &bufs, &pk, &cyc);
    HL_ASSERT(pk >= 1u || !ok);
    std::printf(
        "HTP_HLX_RUN layer=0 shape=%ux%u bits2=%u workers=%u cycles=%llu status=%s\n",
        e0.cols_k, e0.rows_n, e0.bits2, resp.workers_used,
        static_cast<unsigned long long>(resp.dsp_cycles), ok ? "PASS" : "FAIL"
    );
    arena_rewind(arena, mark);
    return ok;
}

struct HalRingThreadCtx {
    remote_handle64 handle;
    uint8_t *ring_ptr;
    uint8_t *w_ptr;
    uint8_t *x_ptr;
    uint8_t *y_ptr;
    u32 ring_bytes;
    u32 w_bytes;
    u32 x_bytes;
    u32 y_bytes;
    volatile int rpc_rc;
    volatile int rpc_done;
    uint64_t packets_processed;
    uint64_t total_dsp_cycles;
};

static DWORD WINAPI hal_ring_rpc_thread(LPVOID param) noexcept {
    auto *ctx = static_cast<HalRingThreadCtx *>(param);
    HL_ASSERT(ctx != nullptr && ctx->handle != 0);
    HL_ASSERT(ctx->ring_ptr != nullptr && ctx->w_ptr != nullptr);
    uint64_t pkts = 0u;
    uint64_t cyc = 0u;
    const AEEResult rc = hexlight_htp_ring_run(
        ctx->handle, HTP_MAX_WORKERS, ctx->ring_ptr, static_cast<int>(ctx->ring_bytes),
        ctx->w_ptr, static_cast<int>(ctx->w_bytes), ctx->x_ptr, static_cast<int>(ctx->x_bytes),
        ctx->y_ptr, static_cast<int>(ctx->y_bytes), &pkts, &cyc
    );
    ctx->packets_processed = pkts;
    ctx->total_dsp_cycles = cyc;
    ctx->rpc_rc = rc;
    MemoryBarrier();
    ctx->rpc_done = 1;
    return 0u;
}

static bool hal_ring_wait_ready(const HalRingThreadCtx *ctx, const htp_shm_ring *ring) noexcept {
    HL_ASSERT(ctx != nullptr && ring != nullptr);
    HL_ASSERT(HAL_DQ_TIMEOUT_MS >= 1000u);
    const ULONGLONG t0 = GetTickCount64();
    while ((GetTickCount64() - t0) < HAL_DQ_TIMEOUT_MS) {
        MemoryBarrier();
        if (ring->magic == HTP_RING_MAGIC && ring->dsp_ready != 0u) {
            return true;
        }
        if (ctx->rpc_done != 0) {
            return false;
        }
        SwitchToThread();
    }
    return false;
}

static bool hal_ring_call(
    const HalRingThreadCtx *ctx,
    htp_shm_ring *ring,
    u32 *seq_io,
    const htp_req_packet *req,
    htp_resp_packet *resp_out
) noexcept {
    HL_ASSERT(ctx != nullptr && ring != nullptr && seq_io != nullptr);
    HL_ASSERT(req != nullptr && resp_out != nullptr);
    const u32 next_seq = *seq_io + 1u;
    *seq_io = next_seq;
    ring->req = *req;
    MemoryBarrier();
    ring->req_seq = next_seq;
    MemoryBarrier();
    const ULONGLONG t0 = GetTickCount64();
    while ((GetTickCount64() - t0) < HAL_DQ_TIMEOUT_MS) {
        MemoryBarrier();
        if (ring->resp_seq == next_seq) {
            *resp_out = ring->resp;
            return true;
        }
        if (ctx->rpc_done != 0) {
            return false;
        }
        SwitchToThread();
    }
    return false;
}

static bool hal_ring_run_gemv_cases(
    const HalRingThreadCtx *ctx,
    htp_shm_ring *ring,
    Arena *arena,
    u32 *seq_io
) noexcept {
    HL_ASSERT(ctx != nullptr && ring != nullptr && arena != nullptr && seq_io != nullptr);
    HL_ASSERT(ctx->w_bytes >= 4ULL * 1024ULL * 1024ULL);
    const u32 bitrates[11] = {4u, 5u, 6u, 7u, 8u, 10u, 12u, 5u, 6u, 10u, 12u};
    bool ok = true;
    for (u32 i = 0u; i < 11u; ++i) {
        const u32 bits2 = bitrates[i];
        const u32 mode_fl = (i < 7u) ? 0u : HTP_REQ_FLAG_INT8_MODE;
        const u32 rows_n = 512u, cols_k = 2048u;
        const u64 mark = arena_checkpoint(arena);
        f64 *y_ref = static_cast<f64 *>(arena_alloc_aligned(arena, rows_n * 8u, 128u));
        u64 suh_off = 0u, svh_off = 0u;
        (void) hal_stage_gemv_case(
            arena, rows_n, cols_k, bits2, HTP_SCALE_F32, ctx->w_ptr,
            reinterpret_cast<f32 *>(ctx->x_ptr), y_ref, &suh_off, &svh_off
        );
        htp_req_packet req = {
            HTP_QUEUE_MAGIC, HTP_OP_EXL3_GEMV, 10u + i, mode_fl | HTP_REQ_FLAG_USE_UDMA,
            rows_n, cols_k, bits2, 0u, HTP_MAX_WORKERS, HTP_SCALE_F32, 1u, 0u,
            0ULL, suh_off, svh_off
        };
        LARGE_INTEGER t0 = {}, t1 = {}, freq = {};
        QueryPerformanceFrequency(&freq);
        QueryPerformanceCounter(&t0);
        htp_resp_packet resp = {};
        const bool rpc_ok = hal_ring_call(ctx, ring, seq_io, &req, &resp);
        QueryPerformanceCounter(&t1);
        const u64 wall_us = static_cast<u64>(
            ((t1.QuadPart - t0.QuadPart) * 1000000LL) / freq.QuadPart
        );
        const f64 nmse = hal_compute_nmse(
            y_ref, reinterpret_cast<const f32 *>(ctx->y_ptr), rows_n
        );
        const f64 lim = (mode_fl != 0u) ? 5e-4 : 1e-5;
        const bool pass = rpc_ok && (resp.status == 0) && (nmse <= lim);
        std::printf(
            "HTP_RING_GEMV shape=2048x512 bits2=%u mode=%s nmse=%.6e cycles=%llu "
            "wall=%lluus status=%s\n",
            bits2, (mode_fl != 0u) ? "INT8_VRMPY" : "FP32", nmse,
            static_cast<unsigned long long>(resp.dsp_cycles),
            static_cast<unsigned long long>(wall_us), pass ? "PASS" : "FAIL"
        );
        ok = ok && pass;
        arena_rewind(arena, mark);
    }
    return ok;
}

static bool hal_ring_run_dequant_prefill(
    const HalRingThreadCtx *ctx,
    htp_shm_ring *ring,
    Arena *arena,
    u32 *seq_io
) noexcept {
    HL_ASSERT(ctx != nullptr && ring != nullptr && arena != nullptr && seq_io != nullptr);
    HL_ASSERT(ctx->y_bytes >= 32ULL * 512ULL * 4ULL);
    const u32 rows_n = 512u, cols_k = 2048u, bits2 = 6u, batch_m = 32u;
    const u64 mark = arena_checkpoint(arena);
    f64 *y_ref = static_cast<f64 *>(arena_alloc_aligned(arena, batch_m * rows_n * 8u, 128u));
    u16 *hmx_ref = static_cast<u16 *>(arena_alloc_aligned(arena, rows_n * cols_k * 2u, 128u));
    u64 suh_off = 0u, svh_off = 0u;
    (void) hal_stage_gemv_case(
        arena, rows_n, cols_k, bits2, HTP_SCALE_F32, ctx->w_ptr,
        reinterpret_cast<f32 *>(ctx->x_ptr), y_ref, &suh_off, &svh_off
    );
    hal_build_ref_hmx_tiles(
        reinterpret_cast<const u32 *>(ctx->w_ptr), rows_n, cols_k, bits2, hmx_ref
    );
    htp_req_packet dq_req = {
        HTP_QUEUE_MAGIC, HTP_OP_EXL3_DEQUANT_FP16, 23u, HTP_REQ_FLAG_USE_UDMA,
        rows_n, cols_k, bits2, 0u, HTP_MAX_WORKERS, 0u, 1u, 0u, 0ULL, 0ULL, 0ULL
    };
    htp_resp_packet dq_resp = {};
    bool dq_ok = hal_ring_call(ctx, ring, seq_io, &dq_req, &dq_resp) && dq_resp.status == 0;
    const u16 *hmx_act = reinterpret_cast<const u16 *>(ctx->y_ptr);
    u32 max_ulp = 0u;
    for (u32 i = 0u; i < rows_n * cols_k; ++i) {
        const u32 d = (hmx_act[i] > hmx_ref[i])
            ? (hmx_act[i] - hmx_ref[i]) : (hmx_ref[i] - hmx_act[i]);
        if (d > max_ulp) { max_ulp = d; }
    }
    dq_ok = dq_ok && (max_ulp <= 1u);
    std::printf(
        "HTP_RING_DEQUANT_FP16 max_ulp=%u cycles=%llu status=%s\n",
        max_ulp, static_cast<unsigned long long>(dq_resp.dsp_cycles), dq_ok ? "PASS" : "FAIL"
    );
    (void) hal_stage_prefill_case(
        arena, batch_m, rows_n, cols_k, bits2, ctx->w_ptr,
        reinterpret_cast<f32 *>(ctx->x_ptr), y_ref, &suh_off, &svh_off
    );
    htp_req_packet pf_req = {
        HTP_QUEUE_MAGIC, HTP_OP_EXL3_PREFILL_FP16, 24u, HTP_REQ_FLAG_USE_UDMA,
        rows_n, cols_k, bits2, 0u, HTP_MAX_WORKERS, HTP_SCALE_F32, batch_m, 0u,
        0ULL, suh_off, svh_off
    };
    htp_resp_packet pf_resp = {};
    bool pf_ok = hal_ring_call(ctx, ring, seq_io, &pf_req, &pf_resp) && pf_resp.status == 0;
    const f64 nmse = hal_compute_nmse(
        y_ref, reinterpret_cast<const f32 *>(ctx->y_ptr), batch_m * rows_n
    );
    pf_ok = pf_ok && (nmse <= 5e-4);
    std::printf(
        "HTP_RING_PREFILL_FP16 m=32 nmse=%.6e cycles=%llu status=%s\n",
        nmse, static_cast<unsigned long long>(pf_resp.dsp_cycles), pf_ok ? "PASS" : "FAIL"
    );
    arena_rewind(arena, mark);
    return dq_ok && pf_ok;
}

static bool run_shm_ring_suite(remote_handle64 handle, Arena *arena) noexcept {
    HL_ASSERT(handle != 0 && arena != nullptr);
    HL_ASSERT(g_fn_rpcmem_alloc2 != nullptr && g_fn_rpcmem_free != nullptr);
    HalRingThreadCtx ctx = {};
    ctx.handle = handle;
    ctx.ring_bytes = 4096u;
    ctx.w_bytes = 8u * 1024u * 1024u;
    ctx.x_bytes = 512u * 1024u;
    ctx.y_bytes = 4u * 1024u * 1024u;
    ctx.ring_ptr = static_cast<uint8_t *>(
        g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, ctx.ring_bytes)
    );
    ctx.w_ptr = static_cast<uint8_t *>(
        g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, ctx.w_bytes)
    );
    ctx.x_ptr = static_cast<uint8_t *>(
        g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, ctx.x_bytes)
    );
    ctx.y_ptr = static_cast<uint8_t *>(
        g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, ctx.y_bytes)
    );
    if (!ctx.ring_ptr || !ctx.w_ptr || !ctx.x_ptr || !ctx.y_ptr) {
        if (ctx.ring_ptr) { g_fn_rpcmem_free(ctx.ring_ptr); }
        if (ctx.w_ptr) { g_fn_rpcmem_free(ctx.w_ptr); }
        if (ctx.x_ptr) { g_fn_rpcmem_free(ctx.x_ptr); }
        if (ctx.y_ptr) { g_fn_rpcmem_free(ctx.y_ptr); }
        return false;
    }
    auto *ring = reinterpret_cast<htp_shm_ring *>(ctx.ring_ptr);
    std::memset(ring, 0, sizeof(*ring));
    HANDLE th = CreateThread(nullptr, 0u, hal_ring_rpc_thread, &ctx, 0u, nullptr);
    bool ok = (th != nullptr) && hal_ring_wait_ready(&ctx, ring);
    u32 seq = 0u;
    htp_resp_packet ping_resp = {};
    htp_req_packet ping_req = {
        HTP_QUEUE_MAGIC, HTP_OP_PING, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0ULL, 0ULL, 0ULL
    };
    ok = ok && hal_ring_call(&ctx, ring, &seq, &ping_req, &ping_resp) && ping_resp.status == 0;
    std::printf(
        "HTP_RING_PING workers=%u vtcm=%uKiB ext_va_probe=0x%016llx status=%s\n",
        ring->active_workers, ring->vtcm_kib,
        static_cast<unsigned long long>(ring->extended_va_probe), ok ? "PASS" : "FAIL"
    );
    if (ok) {
        ok = ok && hal_ring_run_gemv_cases(&ctx, ring, arena, &seq);
        ok = ok && hal_ring_run_dequant_prefill(&ctx, ring, arena, &seq);
        htp_req_packet shut_req = {
            HTP_QUEUE_MAGIC, HTP_OP_SHUTDOWN, 99u, 0u, 0u, 0u, 0u, 0u,
            0u, 0u, 0u, 0u, 0ULL, 0ULL, 0ULL
        };
        htp_resp_packet shut_resp = {};
        ok = ok && hal_ring_call(&ctx, ring, &seq, &shut_req, &shut_resp) && shut_resp.status == 0;
    }
    if (th != nullptr) {
        WaitForSingleObject(th, 5000u);
        CloseHandle(th);
    }
    ok = ok && (ctx.rpc_done != 0) && (ctx.rpc_rc == 0);
    std::printf(
        "HTP_RING_STOP packets=%llu total_cycles=%llu rpc_rc=0x%x status=%s\n",
        static_cast<unsigned long long>(ctx.packets_processed),
        static_cast<unsigned long long>(ctx.total_dsp_cycles),
        static_cast<unsigned>(ctx.rpc_rc), ok ? "PASS" : "FAIL"
    );
    g_fn_rpcmem_free(ctx.ring_ptr);
    g_fn_rpcmem_free(ctx.w_ptr);
    g_fn_rpcmem_free(ctx.x_ptr);
    g_fn_rpcmem_free(ctx.y_ptr);
    return ok;
}

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    Arena arena;
    arena_init(&arena, g_hal_arena_buf, sizeof(g_hal_arena_buf));
    if (!load_fastrpc_driver()) {
        return 1;
    }
    remote_handle64 handle = 0;
    int domain_id = CDSP_DOMAIN_ID;
    if (!open_htp_session(&handle, &domain_id)) {
        return 1;
    }
    g_fn_rpcmem_init();
    uint32_t n_threads = 0u;
    uint32_t n_hvx = 0u;
    uint32_t n_hmx = 0u;
    uint64_t vtcm_bytes = 0u;
    bool ok = hexlight_htp_query_hw(handle, &n_threads, &n_hvx, &n_hmx, &vtcm_bytes) == 0;
    std::printf(
        "HTP_HW threads=%u hvx=%u hmx=%u vtcm=%lluB domain=%d\n",
        n_threads, n_hvx, n_hmx, static_cast<unsigned long long>(vtcm_bytes), domain_id
    );
    if (argc == 3 && std::strcmp(argv[1], "--hlx") == 0) {
        ok = ok && run_hlx_file_check(handle, domain_id, argv[2], &arena);
    } else if (argc >= 2 && std::strcmp(argv[1], "--ring") == 0) {
        ok = ok && run_legacy_spike_check(handle, &arena);
        ok = ok && run_shm_ring_suite(handle, &arena);
    } else {
        const bool no_udma = (argc >= 2 && std::strcmp(argv[1], "--no-udma") == 0);
        const u32 udma_flag = no_udma ? 0u : HTP_REQ_FLAG_USE_UDMA;
        const bool leg_ok = run_legacy_spike_check(handle, &arena);
        const bool q_ok = run_persistent_queue_suite(handle, domain_id, &arena, udma_flag);
        ok = ok && leg_ok && q_ok;
    }
    const int close_rc = hexlight_htp_close(handle);
    if (close_rc != 0) {
        std::printf("HAL_ERR close rc=0x%x\n", static_cast<unsigned>(close_rc));
    }
    g_fn_rpcmem_deinit();
    return (ok && close_rc == 0) ? 0 : 1;
}
