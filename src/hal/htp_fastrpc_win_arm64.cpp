// Thin zero-dependency native Windows ARM64 FastRPC HAL and live HTP0 EXL3 spike.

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
#include <sal.h>
#include <remote.h>
#include <AEEStdErr.h>

#include "hexlight_htp.h"
#include "../core/arena.hpp"
#include "../core/prng.hpp"
#include "../core/types.hpp"
#include "../exl3/exl3_codec.hpp"

#include <cstdio>
#include <cstring>

using namespace hexlight;

typedef int (*pfn_remote_open_t)(const char *, remote_handle64 *);
typedef int (*pfn_remote_invoke_t)(remote_handle64, uint32_t, remote_arg *);
typedef int (*pfn_remote_close_t)(remote_handle64);
typedef int (*pfn_remote_sess_ctrl_t)(uint32_t, void *, uint32_t);

static pfn_remote_open_t g_fn_open = nullptr;
static pfn_remote_invoke_t g_fn_invoke = nullptr;
static pfn_remote_close_t g_fn_close = nullptr;
static pfn_remote_sess_ctrl_t g_fn_sess_ctrl = nullptr;
static HMODULE g_cdsp_dll = nullptr;

alignas(128) static u8 g_hal_arena_buf[8ULL * 1024ULL * 1024ULL];
alignas(8) static u8 g_svc_cfg_buf[4096];

extern "C" {

int remote_handle64_open(const char *name, remote_handle64 *ph) {
    HL_ASSERT(g_fn_open != nullptr);
    HL_ASSERT(name != nullptr);
    HL_ASSERT(ph != nullptr);
    return g_fn_open(name, ph);
}

int remote_handle64_invoke(remote_handle64 h, uint32_t scalars, remote_arg *pra) {
    HL_ASSERT(g_fn_invoke != nullptr);
    HL_ASSERT(h != 0);
    return g_fn_invoke(h, scalars, pra);
}

int remote_handle64_close(remote_handle64 h) {
    HL_ASSERT(g_fn_close != nullptr);
    HL_ASSERT(h != 0);
    return g_fn_close(h);
}

int remote_session_control(uint32_t req, void *data, uint32_t datalen) {
    HL_ASSERT(g_fn_sess_ctrl != nullptr);
    HL_ASSERT(data != nullptr || datalen == 0u);
    return g_fn_sess_ctrl(req, data, datalen);
}

} // extern "C"

static bool resolve_cdsp_dll_path(wchar_t *out_path, u32 cap_chars) noexcept {
    HL_ASSERT(out_path != nullptr);
    HL_ASSERT(cap_chars >= 260u);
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
    const wchar_t prefix[] = L"\\SystemRoot";
    if (wcsncmp(raw, prefix, 11u) != 0) {
        return false;
    }
    wchar_t win_dir[MAX_PATH] = {};
    const DWORD wlen = GetEnvironmentVariableW(L"windir", win_dir, MAX_PATH);
    if (wlen == 0u || wlen >= MAX_PATH) {
        return false;
    }
    const wchar_t *tail = raw + 11u;
    const wchar_t *slash = wcsrchr(tail, L'\\');
    if (slash == nullptr) {
        return false;
    }
    const int tail_len = static_cast<int>(slash - tail);
    const int written = _snwprintf_s(
        out_path, cap_chars, _TRUNCATE, L"%ls%.*ls\\libcdsprpc.dll", win_dir, tail_len, tail
    );
    return written > 0;
}

static bool load_fastrpc_driver() noexcept {
    HL_ASSERT(g_cdsp_dll == nullptr);
    HL_ASSERT(sizeof(g_svc_cfg_buf) >= 1024u);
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
    return g_fn_open != nullptr && g_fn_invoke != nullptr &&
        g_fn_close != nullptr && g_fn_sess_ctrl != nullptr;
}

static bool open_htp_session(remote_handle64 *handle_out) noexcept {
    HL_ASSERT(handle_out != nullptr);
    HL_ASSERT(g_fn_sess_ctrl != nullptr);
    int domain_id = 3;
    char dom_name[] = "cdsp";
    struct remote_rpc_effective_domain_id eff = {};
    eff.domain_name = dom_name;
    eff.domain_name_len = 4u;
    if (remote_session_control(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, &eff, sizeof(eff)) == 0) {
        domain_id = eff.effective_domain_id;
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
        std::printf("HAL_ERR hexlight_htp_open failed uri=%s err=0x%08x\n", sess_uri, oerr);
        return false;
    }
    return true;
}

static f64 hal_compute_nmse(const f64 *ref, const f32 *act, u32 count) noexcept {
    HL_ASSERT(ref != nullptr);
    HL_ASSERT(act != nullptr);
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

static bool run_live_htp_case(
    remote_handle64 handle,
    Arena *arena,
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    u32 spoil_mask,
    f64 *nmse_out,
    u64 *cycles_out
) noexcept {
    HL_ASSERT(arena != nullptr);
    HL_ASSERT(nmse_out != nullptr);
    HL_ASSERT(cycles_out != nullptr);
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
    if (exl3_repack_raw_to_htp(raw_w, rows_n, cols_k, bits2, htp_w) != STATUS_OK ||
        exl3_reference_gemv_f64(raw_w, suh, svh, x_in, rows_n, cols_k, bits2, arena, y_ref) !=
            STATUS_OK) {
        arena_rewind(arena, mark);
        return false;
    }

    const int rc = hexlight_htp_exl3_gemv_spike(
        handle, rows_n, cols_k, bits2, spoil_mask,
        reinterpret_cast<const uint8 *>(htp_w), static_cast<int>(htp_bytes),
        x_in, static_cast<int>(cols_k), suh, static_cast<int>(cols_k),
        svh, static_cast<int>(rows_n), y_htp, static_cast<int>(rows_n), cycles_out
    );
    *nmse_out = hal_compute_nmse(y_ref, y_htp, rows_n);
    arena_rewind(arena, mark);
    return rc == AEE_SUCCESS;
}

int main() {
    Arena arena;
    arena_init(&arena, g_hal_arena_buf, sizeof(g_hal_arena_buf));
    if (!load_fastrpc_driver()) {
        return 1;
    }
    remote_handle64 handle = 0;
    if (!open_htp_session(&handle)) {
        return 1;
    }

    uint32 n_threads = 0u;
    uint32 n_hvx = 0u;
    uint32 n_hmx = 0u;
    uint64 vtcm_bytes = 0u;
    const int hw_rc = hexlight_htp_query_hw(handle, &n_threads, &n_hvx, &n_hmx, &vtcm_bytes);
    if (hw_rc != AEE_SUCCESS) {
        (void) hexlight_htp_close(handle);
        return 1;
    }
    std::printf(
        "HTP_HW threads=%u hvx=%u hmx=%u vtcm=%lluB\n",
        n_threads, n_hvx, n_hmx, static_cast<unsigned long long>(vtcm_bytes)
    );

    const u32 bitrates[5] = {4u, 5u, 6u, 7u, 8u};
    bool ok = true;
    for (u32 i = 0u; i < 5u; ++i) {
        f64 nmse = 0.0;
        u64 cycles = 0u;
        const bool ran = run_live_htp_case(
            handle, &arena, 512u, 2048u, bitrates[i], 0u, &nmse, &cycles
        );
        const bool pass = ran && (nmse <= 1e-5);
        std::printf(
            "HTP_SPIKE shape=2048x512 bits2=%u bpw=%.1f nmse=%.6e cycles=%llu status=%s\n",
            bitrates[i], static_cast<f64>(bitrates[i]) * 0.5, nmse,
            static_cast<unsigned long long>(cycles), pass ? "PASS" : "FAIL"
        );
        ok = ok && pass;
    }

    f64 spoil_nmse = 0.0;
    u64 spoil_cycles = 0u;
    const bool ran_spoil = run_live_htp_case(
        handle, &arena, 512u, 2048u, 6u, 1u, &spoil_nmse, &spoil_cycles
    );
    const bool spoil_ok = ran_spoil && (spoil_nmse > 1e-5);
    std::printf(
        "HTP_NEG_CTRL shape=2048x512 bits2=6 spoil_mask=1 nmse=%.6e status=%s\n",
        spoil_nmse, spoil_ok ? "CAUGHT" : "MISSED"
    );
    (void) hexlight_htp_close(handle);
    return (ok && spoil_ok) ? 0 : 1;
}
