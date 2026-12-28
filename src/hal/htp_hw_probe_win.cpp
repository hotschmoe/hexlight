// Zero-dependency native Windows ARM64 FastRPC probe for X2E94100 / HTP0 quirks.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>

#include "htp_fastrpc_abi.h"
#include "../htp/hexlight_htp_iface.h"
#include "../htp/htp_protocol.h"
#include "../core/types.hpp"

#include <cstdio>
#include <cstring>

using namespace hexlight;

typedef int (*pfn_remote_open_t)(const char *, remote_handle64 *);
typedef int (*pfn_remote_invoke_t)(remote_handle64, uint32_t, remote_arg *);
typedef int (*pfn_remote_close_t)(remote_handle64);
typedef int (*pfn_remote_sess_ctrl_t)(uint32_t, void *, uint32_t);
typedef int (*pfn_remote_hdl_ctrl_t)(uint32_t, void *, uint32_t);
typedef void (*pfn_remote_reg_attr2_t)(void *, size_t, int, int);
typedef void (*pfn_rpcmem_void_t)(void);
typedef void *(*pfn_rpcmem_alloc2_t)(int, uint32_t, uint64_t);
typedef void (*pfn_rpcmem_free_t)(void *);
typedef int (*pfn_rpcmem_to_fd_t)(void *);
typedef int (*pfn_fastrpc_mmap_t)(int, int, void *, int, uint64_t, int);
typedef int (*pfn_fastrpc_munmap_t)(int, int, void *, uint64_t);

static pfn_remote_open_t g_fn_open = nullptr;
static pfn_remote_invoke_t g_fn_invoke = nullptr;
static pfn_remote_close_t g_fn_close = nullptr;
static pfn_remote_sess_ctrl_t g_fn_sess_ctrl = nullptr;
static pfn_remote_hdl_ctrl_t g_fn_hdl_ctrl = nullptr;
static pfn_remote_reg_attr2_t g_fn_reg_attr2 = nullptr;
static pfn_rpcmem_void_t g_fn_rpcmem_init = nullptr;
static pfn_rpcmem_void_t g_fn_rpcmem_deinit = nullptr;
static pfn_rpcmem_alloc2_t g_fn_rpcmem_alloc2 = nullptr;
static pfn_rpcmem_free_t g_fn_rpcmem_free = nullptr;
static pfn_rpcmem_to_fd_t g_fn_rpcmem_to_fd = nullptr;
static pfn_fastrpc_mmap_t g_fn_fastrpc_mmap = nullptr;
static pfn_fastrpc_munmap_t g_fn_fastrpc_munmap = nullptr;
static HMODULE g_cdsp_dll = nullptr;
static double g_qpc_freq_hz = 1.0;
alignas(8) static u8 g_svc_cfg_buf[4096];

extern "C" {

int remote_handle64_open(const char *name, remote_handle64 *ph) {
    HL_ASSERT(g_fn_open != nullptr && name != nullptr);
    HL_ASSERT(ph != nullptr && std::strlen(name) > 0u);
    return g_fn_open(name, ph);
}

int remote_handle64_invoke(remote_handle64 h, uint32_t scalars, remote_arg *pra) {
    HL_ASSERT(g_fn_invoke != nullptr && h != 0);
    HL_ASSERT(pra != nullptr || scalars == 0u);
    return g_fn_invoke(h, scalars, pra);
}

int remote_handle64_close(remote_handle64 h) {
    HL_ASSERT(g_fn_close != nullptr && h != 0);
    HL_ASSERT(sizeof(remote_handle64) == 8u);
    return g_fn_close(h);
}

int remote_session_control(uint32_t req, void *data, uint32_t datalen) {
    HL_ASSERT(g_fn_sess_ctrl != nullptr);
    HL_ASSERT(data != nullptr || datalen == 0u);
    return g_fn_sess_ctrl(req, data, datalen);
}

} // extern "C"

static double qtimer_to_gbps(uint64_t bytes, uint64_t qtimer_ticks) noexcept {
    HL_ASSERT(bytes < (1ULL << 50));
    HL_ASSERT(qtimer_ticks <= (1ULL << 50));
    if (bytes == 0ULL || qtimer_ticks == 0ULL) {
        return 0.0;
    }
    const double secs = static_cast<double>(qtimer_ticks) / 19200000.0;
    return static_cast<double>(bytes) / (secs * 1e9);
}

static bool resolve_cdsp_dll_path(wchar_t *out_path, u32 cap_chars) noexcept {
    HL_ASSERT(out_path != nullptr && cap_chars >= 260u);
    HL_ASSERT(sizeof(g_svc_cfg_buf) >= 1024u);
    const SC_HANDLE scm = OpenSCManagerW(nullptr, nullptr, STANDARD_RIGHTS_READ);
    if (scm == nullptr) { return false; }
    const SC_HANDLE svc = OpenServiceW(scm, L"qcnspmcdm", SERVICE_QUERY_CONFIG);
    if (svc == nullptr) { CloseServiceHandle(scm); return false; }
    DWORD needed = 0u;
    auto *cfg = reinterpret_cast<LPQUERY_SERVICE_CONFIGW>(g_svc_cfg_buf);
    const BOOL ok = QueryServiceConfigW(svc, cfg, sizeof(g_svc_cfg_buf), &needed);
    CloseServiceHandle(svc);
    CloseServiceHandle(scm);
    if (!ok || cfg->lpBinaryPathName == nullptr) { return false; }
    const wchar_t *raw = cfg->lpBinaryPathName;
    if (wcsncmp(raw, L"\\SystemRoot", 11u) != 0) { return false; }
    wchar_t win_dir[MAX_PATH] = {};
    const DWORD wlen = GetEnvironmentVariableW(L"windir", win_dir, MAX_PATH);
    const wchar_t *tail = raw + 11u;
    const wchar_t *slash = wcsrchr(tail, L'\\');
    if (wlen == 0u || wlen >= MAX_PATH || slash == nullptr) { return false; }
    const int tail_len = static_cast<int>(slash - tail);
    return _snwprintf_s(
        out_path, cap_chars, _TRUNCATE, L"%ls%.*ls\\libcdsprpc.dll", win_dir, tail_len, tail
    ) > 0;
}

static bool load_fastrpc_driver() noexcept {
    HL_ASSERT(g_cdsp_dll == nullptr && sizeof(g_svc_cfg_buf) >= 1024u);
    LARGE_INTEGER fq = {};
    (void) QueryPerformanceFrequency(&fq);
    HL_ASSERT(fq.QuadPart > 0);
    g_qpc_freq_hz = (fq.QuadPart > 0) ? static_cast<double>(fq.QuadPart) : 1.0;
    wchar_t dll_path[512] = {};
    if (!resolve_cdsp_dll_path(dll_path, 512u)) { return false; }
    g_cdsp_dll = LoadLibraryW(dll_path);
    if (g_cdsp_dll == nullptr) { return false; }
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
    g_fn_hdl_ctrl = reinterpret_cast<pfn_remote_hdl_ctrl_t>(
        GetProcAddress(g_cdsp_dll, "remote_handle_control")
    );
    g_fn_reg_attr2 = reinterpret_cast<pfn_remote_reg_attr2_t>(
        GetProcAddress(g_cdsp_dll, "remote_register_buf_attr2")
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
        g_fn_sess_ctrl != nullptr && g_fn_rpcmem_init != nullptr && g_fn_rpcmem_deinit != nullptr &&
        g_fn_rpcmem_alloc2 != nullptr && g_fn_rpcmem_free != nullptr &&
        g_fn_rpcmem_to_fd != nullptr && g_fn_fastrpc_mmap != nullptr &&
        g_fn_fastrpc_munmap != nullptr;
}

static bool open_htp_session(remote_handle64 *handle_out, int *domain_out) noexcept {
    HL_ASSERT(handle_out != nullptr && domain_out != nullptr);
    HL_ASSERT(g_fn_sess_ctrl != nullptr && g_fn_open != nullptr);
    int domain_id = CDSP_DOMAIN_ID;
    char dom_name[] = "cdsp";
    struct remote_rpc_effective_domain_id eff = {dom_name, 4u, 0u, 0u};
    if (remote_session_control(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, &eff, sizeof(eff)) == 0) {
        domain_id = static_cast<int>(eff.effective_domain_id);
    }
    struct remote_rpc_control_unsigned_module uns = {domain_id, 1};
    if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &uns, sizeof(uns)) != 0) {
        return false;
    }
    char mod_uri[] = "file:///libhexlight-htp-v81.so?hexlight_htp_skel_handle_invoke&_modver=1.0";
    char sess_uri[256] = {};
    struct remote_rpc_get_uri req = {
        dom_name, 4u, 0u, mod_uri, static_cast<uint32_t>(std::strlen(mod_uri)),
        sess_uri, sizeof(sess_uri)
    };
    if (remote_session_control(FASTRPC_GET_URI, &req, sizeof(req)) != 0) {
        std::snprintf(sess_uri, sizeof(sess_uri), "%s&_dom=cdsp&_session=0", mod_uri);
    }
    if (hexlight_htp_open(sess_uri, handle_out) != 0) {
        return false;
    }
    HL_ASSERT(*handle_out != 0);
    *domain_out = domain_id;
    return true;
}

static void print_probe_info(const char *tag, const htp_hw_probe_info *i) noexcept {
    HL_ASSERT(tag != nullptr && i != nullptr);
    HL_ASSERT(i->hw_threads_max > 0u && i->vtcm_total_bytes >= i->vtcm_avail_bytes);
    const double q_us = static_cast<double>(i->cal_qtimer_ticks) / 19.2;
    const double eff_mhz = (i->cal_qtimer_ticks > 0ULL)
        ? (static_cast<double>(i->cal_pcycles) / (q_us)) : 0.0;
    std::printf(
        "PROBE_POWER tag=%s rc_dcvs=%d rc_hvx=%d rc_hmx=%d rc_prot=%d rc_ddr=%d "
        "clk=%uMHz hmx_clk=%uMHz mips=%u bus_gb=%llu dcvs=%u cal_us=%.1f eff_mhz=%.1f\n",
        tag, i->rc_dcvs, i->rc_hvx, i->rc_hmx, i->rc_prot_bus, i->rc_ddr_perf,
        i->clk_freq_hz / 1000000u, i->hmx_clk_hz / 1000000u, i->max_mips,
        static_cast<unsigned long long>(i->max_bus_bw / 1000000000ULL), i->dcvs_enabled,
        q_us, eff_mhz
    );
    std::printf(
        "PROBE_HW tag=%s vtcm_tot=%uK avail=%uK max_multi=%uK max_single=%uK pg0=%ux%uK "
        "l2lock=%u/%uK l2tcm=%uK crm=0x%x hmx=%ux%u(lock=%d) th=%u/%u hvx=%u arch=0x%x "
        "aw32=%u aw39=%u sid=%u heap=%llu/%lluM\n",
        tag, i->vtcm_total_bytes / 1024u, i->vtcm_avail_bytes / 1024u,
        i->vtcm_max_multi_bytes / 1024u, i->vtcm_max_single_bytes / 1024u,
        i->vtcm_page0_cnt, i->vtcm_page0_sz / 1024u, i->l2_cachelock_avail,
        i->l2_cachelock_total, i->l2tcm_bytes / 1024u, i->crm_preempt_cap,
        i->hmx_spatial, i->hmx_depth, i->hmx_trylock_rc, i->hw_threads_active,
        i->hw_threads_max, i->hvx_units, i->arch_version, i->addr_width_32,
        i->addr_width_39, i->sid_width_39,
        static_cast<unsigned long long>(i->heap_free_bytes / (1024ULL * 1024ULL)),
        static_cast<unsigned long long>(i->heap_used_bytes / (1024ULL * 1024ULL))
    );
}

static void probe_suite_caps_and_power(remote_handle64 handle, int domain_id) noexcept {
    HL_ASSERT(handle != 0 && domain_id >= 0);
    HL_ASSERT(sizeof(struct htp_hw_probe_info) == 160u);
    HL_ASSERT(DSPRPC_GET_DSP_INFO == 2u);
    if (g_fn_hdl_ctrl != nullptr) {
        for (uint32_t attr = 0u; attr <= 16u; ++attr) {
            struct remote_dsp_capability cap = {static_cast<uint32_t>(domain_id), attr, 0u};
            const int rc = g_fn_hdl_ctrl(DSPRPC_GET_DSP_INFO, &cap, sizeof(cap));
            std::printf("PROBE_DSP_INFO attr=%u rc=%d cap=0x%x\n", attr, rc, cap.capability);
        }
    }
    htp_hw_probe_info def_info = {};
    htp_hw_probe_info pk_info = {};
    if (hexlight_htp_hw_probe_info(handle, 0u, reinterpret_cast<uint8_t *>(&def_info),
            sizeof(def_info)) == 0) {
        print_probe_info("DEFAULT", &def_info);
    }
    if (hexlight_htp_hw_probe_info(handle, 1u, reinterpret_cast<uint8_t *>(&pk_info),
            sizeof(pk_info)) == 0) {
        print_probe_info("PEAK", &pk_info);
    }
}

struct CpuBenchTask {
    const uint64_t *rd_base;
    volatile uint64_t *wr_base;
    u64 span_bytes;
    u32 iters;
    u32 is_write;
    u64 sum;
};

__attribute__((noinline))
static uint64_t cpu_read_span(const uint64_t *p, u64 words, u32 iters) noexcept {
    HL_ASSERT(p != nullptr && (words % 4ULL) == 0ULL);
    HL_ASSERT(iters > 0u);
    uint64_t s0 = 0ULL, s1 = 0ULL, s2 = 0ULL, s3 = 0ULL;
    for (u32 it = 0u; it < iters; ++it) {
        for (u64 i = 0u; i < words; i += 4ULL) {
            s0 += p[i + 0u];
            s1 += p[i + 1u];
            s2 += p[i + 2u];
            s3 += p[i + 3u];
        }
    }
    return s0 ^ s1 ^ s2 ^ s3;
}

__attribute__((noinline))
static uint64_t cpu_write_span(volatile uint64_t *p, u64 words, u32 iters) noexcept {
    HL_ASSERT(p != nullptr && (words % 4ULL) == 0ULL);
    HL_ASSERT(iters > 0u);
    for (u32 it = 0u; it < iters; ++it) {
        for (u64 i = 0u; i < words; i += 4ULL) {
            p[i + 0u] = 0x1111222233334444ULL + i;
            p[i + 1u] = 0x5555666677778888ULL + i;
            p[i + 2u] = 0x9999AAAABBBBCCCCULL + i;
            p[i + 3u] = 0xDDDDEEEEFFFF0000ULL + i;
        }
    }
    return static_cast<uint64_t>(words);
}

static DWORD WINAPI cpu_worker_fn(LPVOID arg) noexcept {
    auto *t = static_cast<CpuBenchTask *>(arg);
    HL_ASSERT(t != nullptr && (t->span_bytes % 32ULL) == 0ULL);
    HL_ASSERT(t->iters > 0u);
    const u64 words = t->span_bytes / 8ULL;
    t->sum = (t->is_write != 0u)
        ? cpu_write_span(t->wr_base, words, t->iters)
        : cpu_read_span(t->rd_base, words, t->iters);
    return 0u;
}

static void run_cpu_bw_case(
    const char *kind,
    void *buf,
    u64 ws_bytes,
    u32 threads,
    u32 iters,
    u32 is_write
) noexcept {
    HL_ASSERT(kind != nullptr && buf != nullptr && threads >= 1u && threads <= 18u);
    HL_ASSERT(ws_bytes >= 32ULL && iters > 0u);
    CpuBenchTask tasks[18] = {};
    HANDLE h[18] = {};
    const u64 slice = (ws_bytes / threads) & ~31ULL;
    LARGE_INTEGER t0 = {}, t1 = {};
    (void) QueryPerformanceCounter(&t0);
    for (u32 i = 0u; i < threads; ++i) {
        tasks[i].rd_base = reinterpret_cast<const uint64_t *>(static_cast<u8 *>(buf) + i * slice);
        tasks[i].wr_base = reinterpret_cast<uint64_t *>(static_cast<u8 *>(buf) + i * slice);
        tasks[i].span_bytes = slice;
        tasks[i].iters = iters;
        tasks[i].is_write = is_write;
        if (threads > 1u) {
            h[i] = CreateThread(nullptr, 0u, cpu_worker_fn, &tasks[i], 0u, nullptr);
        }
    }
    if (threads == 1u) {
        (void) cpu_worker_fn(&tasks[0]);
    } else {
        WaitForMultipleObjects(threads, h, TRUE, INFINITE);
        for (u32 i = 0u; i < threads; ++i) { CloseHandle(h[i]); }
    }
    (void) QueryPerformanceCounter(&t1);
    HL_ASSERT(t1.QuadPart >= t0.QuadPart);
    const double secs = static_cast<double>(t1.QuadPart - t0.QuadPart) / g_qpc_freq_hz;
    const u64 total = slice * threads * iters;
    const double gbps = (secs > 0.0) ? (static_cast<double>(total) / (secs * 1e9)) : 0.0;
    std::printf(
        "PROBE_CPU kind=%s ws_kib=%llu th=%u gb_s=%.2f ms=%.2f\n",
        kind, static_cast<unsigned long long>(ws_bytes / 1024ULL), threads, gbps, secs * 1000.0
    );
}

static void probe_suite_cpu_islands() noexcept {
    HL_ASSERT(g_fn_rpcmem_alloc2 != nullptr && g_fn_rpcmem_free != nullptr);
    HL_ASSERT(g_qpc_freq_hz > 0.0);
    const u64 max_ws = 256ULL * 1024ULL * 1024ULL;
    void *va = VirtualAlloc(nullptr, max_ws, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    HL_ASSERT(va != nullptr);
    std::memset(va, 0x3A, max_ws);
    static const u64 ws_list[8] = {
        64ULL * 1024ULL, 256ULL * 1024ULL, 1024ULL * 1024ULL, 4ULL * 1024ULL * 1024ULL,
        16ULL * 1024ULL * 1024ULL, 32ULL * 1024ULL * 1024ULL,
        64ULL * 1024ULL * 1024ULL, 256ULL * 1024ULL * 1024ULL
    };
    for (u32 idx = 0u; idx < 8u; ++idx) {
        const u64 ws = ws_list[idx];
        const u32 iters = (ws <= 4ULL * 1024ULL * 1024ULL)
            ? static_cast<u32>((1024ULL * 1024ULL * 1024ULL) / ws)
            : static_cast<u32>((512ULL * 1024ULL * 1024ULL) / ws);
        run_cpu_bw_case("VA_RD", va, ws, 1u, (iters > 2u) ? (iters / 2u) : 1u, 0u);
        run_cpu_bw_case("VA_RD", va, ws, 18u, iters, 0u);
        run_cpu_bw_case("VA_WR", va, ws, 18u, iters, 1u);
    }
    (void) VirtualFree(va, 0u, MEM_RELEASE);
    const u64 rsz = 64ULL * 1024ULL * 1024ULL;
    HL_ASSERT(max_ws == 256ULL * 1024ULL * 1024ULL);
    void *rc = g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_CACHED, rsz);
    void *ru = g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, rsz);
    if (rc != nullptr) {
        std::memset(rc, 0x55, rsz);
        run_cpu_bw_case("RPC_CACHED_RD", rc, rsz, 18u, 8u, 0u);
        run_cpu_bw_case("RPC_CACHED_WR", rc, rsz, 18u, 8u, 1u);
        g_fn_rpcmem_free(rc);
    }
    if (ru != nullptr) {
        run_cpu_bw_case("RPC_UNCACHED_WR", ru, rsz, 18u, 2u, 1u);
        run_cpu_bw_case("RPC_UNCACHED_RD", ru, rsz, 18u, 2u, 0u);
        g_fn_rpcmem_free(ru);
    }
}

static htp_hw_bench_cfg make_cfg(
    u32 op,
    u32 th,
    u32 chk,
    u32 tot,
    u32 stride,
    u32 iters,
    u32 flags,
    u32 roih,
    int fd_a,
    u64 map_len
) noexcept {
    HL_ASSERT(op >= HTP_BENCH_VTCM_READ && op <= HTP_BENCH_HMX_PROBE);
    HL_ASSERT(th >= 1u && th <= 12u);
    htp_hw_bench_cfg c = {};
    c.op = op;
    c.threads = th;
    c.chunk_bytes = chk;
    c.total_bytes = tot;
    c.stride_bytes = stride;
    c.iters = iters;
    c.flags = flags;
    c.roi_height = roih;
    c.fd_a = fd_a;
    c.fd_b = -1;
    c.map_len = map_len;
    return c;
}

static bool run_dsp_bench(
    remote_handle64 handle,
    const htp_hw_bench_cfg *cfg,
    const uint8_t *direct_buf,
    u32 direct_len,
    htp_hw_bench_res *res_out
) noexcept {
    HL_ASSERT(handle != 0 && cfg != nullptr && res_out != nullptr);
    HL_ASSERT(sizeof(*cfg) == 64u && sizeof(*res_out) == 80u);
    std::memset(res_out, 0, sizeof(*res_out));
    const int rc = hexlight_htp_hw_bench(
        handle, reinterpret_cast<const uint8_t *>(cfg), sizeof(*cfg),
        direct_buf, static_cast<int>(direct_len),
        reinterpret_cast<uint8_t *>(res_out), sizeof(*res_out)
    );
    return (rc == 0) && (res_out->status == 0);
}

static void probe_suite_vtcm_island(remote_handle64 handle) noexcept {
    HL_ASSERT(handle != 0);
    HL_ASSERT(sizeof(htp_hw_bench_cfg) == 64u);
    HL_ASSERT(sizeof(htp_hw_bench_res) == 80u);
    static const u32 ths[4] = {1u, 2u, 4u, 8u};
    for (u32 i = 0u; i < 4u; ++i) {
        htp_hw_bench_cfg cfg = make_cfg(
            HTP_BENCH_VTCM_READ, ths[i], 0u, 2u * 1024u * 1024u, 128u, 512u, 0u, 0u, -1, 0ULL
        );
        htp_hw_bench_res res = {};
        const bool ok = run_dsp_bench(handle, &cfg, nullptr, 0u, &res);
        std::printf(
            "PROBE_VTCM op=READ th=%u ok=%d gb_s=%.2f cyc=%llu qt=%llu\n",
            ths[i], ok ? 1 : 0, qtimer_to_gbps(res.bytes_moved, res.qtimer_ticks),
            static_cast<unsigned long long>(res.pcycles),
            static_cast<unsigned long long>(res.qtimer_ticks)
        );
        cfg = make_cfg(
            HTP_BENCH_VTCM_COPY, ths[i], 0u, 2u * 1024u * 1024u, 128u, 256u, 0u, 0u, -1, 0ULL
        );
        const bool cok = run_dsp_bench(handle, &cfg, nullptr, 0u, &res);
        std::printf(
            "PROBE_VTCM op=COPY th=%u ok=%d gb_s=%.2f cyc=%llu qt=%llu\n",
            ths[i], cok ? 1 : 0, qtimer_to_gbps(res.bytes_moved, res.qtimer_ticks),
            static_cast<unsigned long long>(res.pcycles),
            static_cast<unsigned long long>(res.qtimer_ticks)
        );
    }
    static const u32 strides[4] = {128u, 256u, 512u, 4096u};
    for (u32 i = 0u; i < 4u; ++i) {
        htp_hw_bench_cfg cfg = make_cfg(
            HTP_BENCH_VTCM_READ, 8u, 0u, 2u * 1024u * 1024u,
            strides[i], 512u * (strides[i] / 128u), 0u, 0u, -1, 0ULL
        );
        htp_hw_bench_res res = {};
        const bool ok = run_dsp_bench(handle, &cfg, nullptr, 0u, &res);
        std::printf(
            "PROBE_VTCM op=STRIDE_%u th=8 ok=%d gb_s=%.2f qt=%llu\n",
            strides[i], ok ? 1 : 0, qtimer_to_gbps(res.bytes_moved, res.qtimer_ticks),
            static_cast<unsigned long long>(res.qtimer_ticks)
        );
    }
    htp_hw_bench_cfg ucfg = make_cfg(
        HTP_BENCH_VTCM_UDMA_COPY, 4u, 65536u, 2u * 1024u * 1024u, 128u, 512u, 0u, 0u, -1, 0ULL
    );
    htp_hw_bench_res ures = {};
    const bool uok = run_dsp_bench(handle, &ucfg, nullptr, 0u, &ures);
    std::printf(
        "PROBE_VTCM op=UDMA_COPY th=4 ok=%d gb_s=%.2f qt=%llu\n",
        uok ? 1 : 0, qtimer_to_gbps(ures.bytes_moved, ures.qtimer_ticks),
        static_cast<unsigned long long>(ures.qtimer_ticks)
    );
}

static void probe_ws_sweep(
    remote_handle64 handle,
    const char *tag,
    int fd,
    u64 max_bytes,
    void *cpu_ptr
) noexcept {
    HL_ASSERT(handle != 0 && tag != nullptr && fd >= 0);
    HL_ASSERT(max_bytes >= 64u * 1024u);
    HL_ASSERT(HTP_BENCH_FLAG_BYPASS == 1u);
    static const u32 ws_list[11] = {
        64u * 1024u, 256u * 1024u, 1024u * 1024u, 2u * 1024u * 1024u,
        4u * 1024u * 1024u, 8u * 1024u * 1024u, 16u * 1024u * 1024u,
        32u * 1024u * 1024u, 64u * 1024u * 1024u, 128u * 1024u * 1024u,
        256u * 1024u * 1024u
    };
    for (u32 i = 0u; i < 11u; ++i) {
        const u32 ws = ws_list[i];
        if (ws > max_bytes) { continue; }
        const u32 iters = (ws <= 8u * 1024u * 1024u)
            ? ((512u * 1024u * 1024u) / ws) : ((256u * 1024u * 1024u) / ws);
        htp_hw_bench_cfg hcfg = make_cfg(
            HTP_BENCH_HVX_DDR_READ, 8u, 0u, ws, 128u, iters, 0u, 0u, fd, 0ULL
        );
        htp_hw_bench_res hres = {};
        const bool ok_hot = run_dsp_bench(handle, &hcfg, nullptr, 0u, &hres);
        hcfg.flags = HTP_BENCH_FLAG_PRE_INVAL;
        htp_hw_bench_res hres_inv = {};
        const bool ok_inv = run_dsp_bench(handle, &hcfg, nullptr, 0u, &hres_inv);
        const u32 chk = (ws / 8u >= 65536u) ? 65536u : (ws / 8u);
        htp_hw_bench_cfg ucfg = make_cfg(
            HTP_BENCH_UDMA_DDR_TO_VTCM, 8u, chk, ws, 128u,
            (256u * 1024u * 1024u) / (8u * chk), HTP_BENCH_FLAG_BYPASS, 0u, fd, 0ULL
        );
        htp_hw_bench_res ures = {};
        const bool ok_udma = (ws >= 64u * 1024u)
            ? run_dsp_bench(handle, &ucfg, nullptr, 0u, &ures) : false;
        std::printf(
            "PROBE_ISLAND mem=%s ws_kib=%u hvx_hot=%.2f(%d) hvx_inval=%.2f(%d) "
            "udma_bp=%.2f(%d)\n",
            tag, ws / 1024u,
            qtimer_to_gbps(hres.bytes_moved, hres.qtimer_ticks), ok_hot ? 1 : 0,
            qtimer_to_gbps(hres_inv.bytes_moved, hres_inv.qtimer_ticks), ok_inv ? 1 : 0,
            qtimer_to_gbps(ures.bytes_moved, ures.qtimer_ticks), ok_udma ? 1 : 0
        );
    }
    if (cpu_ptr != nullptr) {
        static const u32 slc_ws[3] = {
            4u * 1024u * 1024u, 16u * 1024u * 1024u, 32u * 1024u * 1024u
        };
        for (u32 i = 0u; i < 3u; ++i) {
            const u32 ws = slc_ws[i];
            const u32 iters = (512u * 1024u * 1024u) / ws;
            run_cpu_bw_case("SLC_WARM_CPU", cpu_ptr, ws, 18u, 4u, 0u);
            htp_hw_bench_cfg c = make_cfg(
                HTP_BENCH_HVX_DDR_READ, 8u, 0u, ws, 128u, iters, 0u, 0u, fd, 0ULL
            );
            htp_hw_bench_res r = {};
            const bool ok = run_dsp_bench(handle, &c, nullptr, 0u, &r);
            std::printf(
                "PROBE_CPU_NPU_SLC ws_kib=%u npu_after_cpu=%.2f ok=%d\n",
                ws / 1024u, qtimer_to_gbps(r.bytes_moved, r.qtimer_ticks), ok ? 1 : 0
            );
        }
    }
}

static void probe_suite_transfer_cliffs(remote_handle64 handle, int fd_cached) noexcept {
    HL_ASSERT(handle != 0 && fd_cached >= 0);
    HL_ASSERT(HTP_BENCH_FLAG_L2FETCH == 2u);
    HL_ASSERT(HTP_BENCH_FLAG_PRE_INVAL == 4u);
    static const u32 th_list[7] = {1u, 2u, 4u, 6u, 8u, 10u, 12u};
    for (u32 i = 0u; i < 7u; ++i) {
        const u32 t = th_list[i];
        const u32 span = (64u * 1024u * 1024u / t) & ~127u;
        htp_hw_bench_cfg c0 = make_cfg(
            HTP_BENCH_HVX_DDR_READ, t, 0u, span * t, 128u, 4u,
            HTP_BENCH_FLAG_PRE_INVAL, 0u, fd_cached, 0ULL
        );
        htp_hw_bench_res r0 = {}, r1 = {};
        const bool ok0 = run_dsp_bench(handle, &c0, nullptr, 0u, &r0);
        c0.flags = HTP_BENCH_FLAG_PRE_INVAL | HTP_BENCH_FLAG_L2FETCH;
        const bool ok1 = run_dsp_bench(handle, &c0, nullptr, 0u, &r1);
        std::printf(
            "PROBE_HVX_THREADS th=%u ok0=%d no_l2f=%.2f ok1=%d with_l2f=%.2f\n",
            t, ok0 ? 1 : 0, qtimer_to_gbps(r0.bytes_moved, r0.qtimer_ticks),
            ok1 ? 1 : 0, qtimer_to_gbps(r1.bytes_moved, r1.qtimer_ticks)
        );
    }
    static const u32 chunks[13] = {
        512u, 1024u, 2048u, 2560u, 3072u, 4096u, 8192u,
        16384u, 32768u, 65536u, 131072u, 262144u, 524288u
    };
    static const u32 th_u[2] = {1u, 8u};
    for (u32 ti = 0u; ti < 2u; ++ti) {
        const u32 th = th_u[ti];
        for (u32 ci = 0u; ci < 13u; ++ci) {
            const u32 chk = chunks[ci];
            const u64 target = (chk <= 4096u)
                ? (32ULL * 1024ULL * 1024ULL) : (256ULL * 1024ULL * 1024ULL);
            const u32 iters = static_cast<u32>(target / (static_cast<u64>(th) * chk));
            htp_hw_bench_cfg c_coh = make_cfg(
                HTP_BENCH_UDMA_DDR_TO_VTCM, th, chk, 256u * 1024u * 1024u,
                128u, iters, 0u, 0u, fd_cached, 0ULL
            );
            htp_hw_bench_cfg c_bp = c_coh;
            c_bp.flags = HTP_BENCH_FLAG_BYPASS;
            htp_hw_bench_res r_coh = {}, r_bp = {};
            const bool okc = run_dsp_bench(handle, &c_coh, nullptr, 0u, &r_coh);
            const bool okb = run_dsp_bench(handle, &c_bp, nullptr, 0u, &r_bp);
            std::printf(
                "PROBE_UDMA_CLIFF th=%u chunk=%u coh=%.2f(%d) bp=%.2f(%d)\n",
                th, chk, qtimer_to_gbps(r_coh.bytes_moved, r_coh.qtimer_ticks), okc ? 1 : 0,
                qtimer_to_gbps(r_bp.bytes_moved, r_bp.qtimer_ticks), okb ? 1 : 0
            );
        }
    }
}

static void probe_suite_quirks_misc(remote_handle64 handle, int fd_cached) noexcept {
    HL_ASSERT(handle != 0 && fd_cached >= 0);
    HL_ASSERT(HTP_BENCH_FLAG_CHAIN8 == 8u);
    HL_ASSERT(HTP_BENCH_FLAG_ALIGN128 == 16u);
    static const u32 aln_fl[3] = {
        HTP_BENCH_FLAG_BYPASS, HTP_BENCH_FLAG_BYPASS | HTP_BENCH_FLAG_ALIGN128,
        HTP_BENCH_FLAG_ALIGN128
    };
    for (u32 i = 0u; i < 3u; ++i) {
        htp_hw_bench_cfg c = make_cfg(
            HTP_BENCH_UDMA_DDR_TO_VTCM, 8u, 65536u, 128u * 1024u * 1024u,
            128u, 512u, aln_fl[i], 0u, fd_cached, 0ULL
        );
        htp_hw_bench_res r = {};
        const bool ok = run_dsp_bench(handle, &c, nullptr, 0u, &r);
        std::printf(
            "PROBE_ALIGN flags=0x%x ok=%d gb_s=%.2f\n",
            aln_fl[i], ok ? 1 : 0, qtimer_to_gbps(r.bytes_moved, r.qtimer_ticks)
        );
    }
    static const u32 exl_chk[3] = {2560u, 3072u, 4096u};
    for (u32 i = 0u; i < 3u; ++i) {
        const u32 chk = exl_chk[i];
        htp_hw_bench_cfg c1 = make_cfg(
            HTP_BENCH_UDMA_DDR_TO_VTCM, 8u, chk, 256u * 1024u * 1024u,
            128u, 2048u, HTP_BENCH_FLAG_BYPASS, 0u, fd_cached, 0ULL
        );
        htp_hw_bench_cfg c8 = c1;
        c8.iters = 256u;
        c8.flags = HTP_BENCH_FLAG_BYPASS | HTP_BENCH_FLAG_CHAIN8;
        htp_hw_bench_res r1 = {}, r8 = {};
        (void) run_dsp_bench(handle, &c1, nullptr, 0u, &r1);
        (void) run_dsp_bench(handle, &c8, nullptr, 0u, &r8);
        std::printf(
            "PROBE_CHAIN8 chunk=%u ch1=%.2f ch8=%.2f\n",
            chk, qtimer_to_gbps(r1.bytes_moved, r1.qtimer_ticks),
            qtimer_to_gbps(r8.bytes_moved, r8.qtimer_ticks)
        );
        htp_hw_bench_cfg c2d = make_cfg(
            HTP_BENCH_UDMA_2D_READ, 8u, chk, 256u * 1024u * 1024u,
            chk * 2u, 512u, HTP_BENCH_FLAG_BYPASS, 16u, fd_cached, 0ULL
        );
        htp_hw_bench_res r2d = {};
        const bool ok2 = run_dsp_bench(handle, &c2d, nullptr, 0u, &r2d);
        std::printf(
            "PROBE_UDMA_2D w=%u h=16 stride=%u ok=%d gb_s=%.2f\n",
            chk, chk * 2u, ok2 ? 1 : 0, qtimer_to_gbps(r2d.bytes_moved, r2d.qtimer_ticks)
        );
    }
    htp_hw_bench_cfg cw_h = make_cfg(
        HTP_BENCH_HVX_DDR_WRITE, 8u, 0u, 64u * 1024u * 1024u, 128u, 8u, 0u, 0u, fd_cached, 0ULL
    );
    htp_hw_bench_cfg cw_u0 = make_cfg(
        HTP_BENCH_UDMA_VTCM_TO_DDR, 8u, 65536u, 128u * 1024u * 1024u,
        128u, 512u, 0u, 0u, fd_cached, 0ULL
    );
    htp_hw_bench_cfg cw_u1 = cw_u0;
    cw_u1.flags = HTP_BENCH_FLAG_BYPASS;
    htp_hw_bench_res rh = {}, ru0 = {}, ru1 = {};
    (void) run_dsp_bench(handle, &cw_h, nullptr, 0u, &rh);
    (void) run_dsp_bench(handle, &cw_u0, nullptr, 0u, &ru0);
    (void) run_dsp_bench(handle, &cw_u1, nullptr, 0u, &ru1);
    std::printf(
        "PROBE_DDR_WRITE hvx=%.2f udma_coh=%.2f udma_bp=%.2f\n",
        qtimer_to_gbps(rh.bytes_moved, rh.qtimer_ticks),
        qtimer_to_gbps(ru0.bytes_moved, ru0.qtimer_ticks),
        qtimer_to_gbps(ru1.bytes_moved, ru1.qtimer_ticks)
    );
}

static void probe_32bit_va_ceiling_and_heaps(int domain_id) noexcept {
    HL_ASSERT(g_fn_rpcmem_alloc2 != nullptr && g_fn_fastrpc_mmap != nullptr);
    HL_ASSERT(g_fn_rpcmem_free != nullptr && g_fn_fastrpc_munmap != nullptr);
    HL_ASSERT(g_fn_rpcmem_to_fd != nullptr);
    static const int heaps[4] = {
        RPCMEM_HEAP_ID_SYSTEM, RPCMEM_HEAP_ID_CONTIG, RPCMEM_HEAP_ID_TCM, RPCMEM_HEAP_ID_SECURE
    };
    for (u32 i = 0u; i < 4u; ++i) {
        void *p = g_fn_rpcmem_alloc2(heaps[i], RPCMEM_FLAG_CACHED, 65536ULL);
        const int fd = (p != nullptr) ? g_fn_rpcmem_to_fd(p) : -1;
        const int mrc = (fd >= 0)
            ? g_fn_fastrpc_mmap(domain_id, fd, p, 0, 65536ULL, FASTRPC_MAP_FD) : -1;
        std::printf(
            "PROBE_HEAP id=%d ptr=%d fd=%d mmap_rc=0x%x\n",
            heaps[i], (p != nullptr) ? 1 : 0, fd, mrc
        );
        if (mrc == 0) { (void) g_fn_fastrpc_munmap(domain_id, fd, p, 65536ULL); }
        if (p != nullptr) { g_fn_rpcmem_free(p); }
    }
    void *ptrs[8] = {};
    int fds[8] = {};
    const u64 sz = 512ULL * 1024ULL * 1024ULL;
    u32 mapped = 0u;
    int last_rc = 0;
    for (u32 i = 0u; i < 8u; ++i) {
        ptrs[i] = g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_CACHED, sz);
        fds[i] = (ptrs[i] != nullptr) ? g_fn_rpcmem_to_fd(ptrs[i]) : -1;
        last_rc = (fds[i] >= 0)
            ? g_fn_fastrpc_mmap(domain_id, fds[i], ptrs[i], 0, sz, FASTRPC_MAP_FD) : -1;
        if (last_rc != 0) { break; }
        ++mapped;
    }
    std::printf("PROBE_32BIT_VA_CEILING mapped_512m=%u total_mib=%llu stop_rc=0x%x\n",
        mapped, static_cast<unsigned long long>(mapped * 512ULL),
        static_cast<unsigned>(last_rc));
    for (u32 i = 0u; i < 8u; ++i) {
        if (i < mapped) { (void) g_fn_fastrpc_munmap(domain_id, fds[i], ptrs[i], sz); }
        if (ptrs[i] != nullptr) { g_fn_rpcmem_free(ptrs[i]); }
    }
}

static void probe_delayed_6gb(remote_handle64 handle, int domain_id) noexcept {
    HL_ASSERT(handle != 0 && g_fn_rpcmem_alloc2 != nullptr);
    HL_ASSERT(g_fn_fastrpc_mmap != nullptr && g_fn_fastrpc_munmap != nullptr);
    const u64 sz = 512ULL * 1024ULL * 1024ULL;
    void *ptrs[12] = {};
    int fds[12] = {};
    u64 expect_sum[12] = {};
    u32 count = 0u;
    int map_rc = 0;
    for (u32 i = 0u; i < 12u; ++i) {
        ptrs[i] = g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_CACHED, sz);
        if (ptrs[i] == nullptr) { break; }
        auto *u64p = reinterpret_cast<volatile uint64_t *>(ptrs[i]);
        const u64 last_idx = (sz / 8ULL) - 1ULL;
        const u64 v0 = 0xCAFE000000000000ULL | i;
        const u64 v1 = 0xBEEF000000000000ULL | (i * 17ULL);
        const u64 v2 = 0xDEAD000000000000ULL | (i * 31ULL);
        u64p[0] = v0;
        u64p[last_idx / 2ULL] = v1;
        u64p[last_idx] = v2;
        expect_sum[i] = v0 ^ v1 ^ v2;
        fds[i] = g_fn_rpcmem_to_fd(ptrs[i]);
        map_rc = g_fn_fastrpc_mmap(domain_id, fds[i], ptrs[i], 0, sz, FASTRPC_MAP_FD_DELAYED);
        if (map_rc != 0) { break; }
        ++count;
    }
    std::printf("PROBE_DELAYED_ALLOC count=%u total_mib=%llu last_rc=0x%x\n",
        count, static_cast<unsigned long long>(count * 512ULL),
        static_cast<unsigned>(map_rc));
    double min_map = 1e9, max_map = 0.0;
    u32 match_ok = 0u;
    for (u32 i = 0u; i < count; ++i) {
        htp_hw_bench_cfg c = make_cfg(
            HTP_BENCH_DELAYED_WINDOW, 1u, 0u, 0u, 0u, 1u, 0u, 0u, fds[i], sz
        );
        htp_hw_bench_res r = {};
        if (run_dsp_bench(handle, &c, nullptr, 0u, &r) && r.checksum == expect_sum[i]) {
            ++match_ok;
            const double m_us = static_cast<double>(r.mmap_qtimer) / 19.2;
            const double u_us = static_cast<double>(r.munmap_qtimer) / 19.2;
            if (m_us < min_map) { min_map = m_us; }
            if (m_us > max_map) { max_map = m_us; }
            if (i == 0u || i + 1u == count) {
                std::printf(
                    "PROBE_DELAYED_SHARD idx=%u va=0x%08llx pa=0x%010llx "
                    "mmap=%.1fus munmap=%.1fus\n",
                    i, static_cast<unsigned long long>(r.dsp_va),
                    static_cast<unsigned long long>(r.dsp_pa), m_us, u_us
                );
            }
        }
    }
    std::printf("PROBE_DELAYED_SUMMARY verified=%u/%u mmap_us=%.1f..%.1f\n",
        match_ok, count, (match_ok > 0u) ? min_map : 0.0, max_map);
    HL_ASSERT(match_ok <= count && count <= 12u);
    for (u32 i = 0u; i < 12u; ++i) {
        if (i < count) { (void) g_fn_fastrpc_munmap(domain_id, fds[i], ptrs[i], sz); }
        if (ptrs[i] != nullptr) { g_fn_rpcmem_free(ptrs[i]); }
    }
}

static void probe_ext_map_2m(remote_handle64 handle, int domain_id) noexcept {
    HL_ASSERT(handle != 0 && g_fn_rpcmem_alloc2 != nullptr);
    HL_ASSERT(g_fn_fastrpc_mmap != nullptr && g_fn_rpcmem_free != nullptr);
    HL_ASSERT(FASTRPC_MAP_FD_DELAYED_EXTENDED == 18 && FASTRPC_MAP_FD_EXTENDED == 17);
    const u64 sz2m = 2ULL * 1024ULL * 1024ULL;
    void *p2m = g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_CACHED, sz2m);
    if (p2m != nullptr) {
        const int fd2 = g_fn_rpcmem_to_fd(p2m);
        const int rc18 = g_fn_fastrpc_mmap(
            domain_id, fd2, p2m, 0, sz2m, FASTRPC_MAP_FD_DELAYED_EXTENDED
        );
        htp_hw_bench_cfg ec = make_cfg(HTP_BENCH_EXT_MAP_2M, 1u, 0u, 0u, 0u, 1u, 0u, 0u, fd2, sz2m);
        htp_hw_bench_res er = {};
        if (rc18 == 0) {
            (void) run_dsp_bench(handle, &ec, nullptr, 0u, &er);
            (void) g_fn_fastrpc_munmap(domain_id, fd2, p2m, sz2m);
        }
        const int rc17 = g_fn_fastrpc_mmap(
            domain_id, fd2, p2m, 0, sz2m, FASTRPC_MAP_FD_EXTENDED
        );
        if (rc17 == 0) { (void) g_fn_fastrpc_munmap(domain_id, fd2, p2m, sz2m); }
        std::printf("PROBE_EXT_2M rc18=0x%x rc17=0x%x dsp_rc=0x%x va=0x%llx\n",
            static_cast<unsigned>(rc18), static_cast<unsigned>(rc17),
            static_cast<unsigned>(er.rc_detail), static_cast<unsigned long long>(er.dsp_va));
        g_fn_rpcmem_free(p2m);
    }
}

static void probe_direct_import_buf(remote_handle64 handle) noexcept {
    HL_ASSERT(handle != 0);
    HL_ASSERT(FASTRPC_ATTR_IMPORT_BUFFER == 256);
    const u64 bsz = 64ULL * 1024ULL * 1024ULL;
    void *va = VirtualAlloc(nullptr, bsz, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    HL_ASSERT(va != nullptr);
    auto *p = reinterpret_cast<volatile uint64_t *>(va);
    p[0] = 0x123456789ABCDEF0ULL;
    if (g_fn_reg_attr2 != nullptr) {
        g_fn_reg_attr2(va, bsz, 0, FASTRPC_ATTR_IMPORT_BUFFER | FASTRPC_ATTR_READ_ONLY);
    }
    htp_hw_bench_cfg cfg = make_cfg(
        HTP_BENCH_DIRECT_BUF_READ, 1u, 0u, 0u, 0u, 2u, 0u, 0u, -1, 0ULL
    );
    htp_hw_bench_res res = {};
    const bool ok = run_dsp_bench(
        handle, &cfg, static_cast<const uint8_t *>(va), static_cast<u32>(bsz), &res
    );
    std::printf(
        "PROBE_DIRECT_IMPORT has_fn=%d ok=%d head=0x%016llx gb_s=%.2f\n",
        (g_fn_reg_attr2 != nullptr) ? 1 : 0, ok ? 1 : 0,
        static_cast<unsigned long long>(res.aux_u64),
        qtimer_to_gbps(res.bytes_moved, res.qtimer_ticks)
    );
    if (g_fn_reg_attr2 != nullptr) {
        g_fn_reg_attr2(va, bsz, -1, 0);
    }
    HL_ASSERT(bsz == 64ULL * 1024ULL * 1024ULL);
    (void) VirtualFree(va, 0u, MEM_RELEASE);
}

static void probe_spike_vgather_mul1(remote_handle64 handle) noexcept {
    HL_ASSERT(handle != 0 && HTP_BENCH_VGATHER_MUL1 == 12u);
    static const char *names[4] = {
        "VMPYIE_BASE", "VGATHER_SHARED", "VGATHER_PRIV", "VGATHER_MH16"
    };
    static const u32 ths[3] = {1u, 4u, 8u};
    for (u32 ti = 0u; ti < 3u; ++ti) {
        const u32 t = ths[ti];
        for (u32 fl = 0u; fl < 4u; ++fl) {
            htp_hw_bench_cfg cfg = make_cfg(
                HTP_BENCH_VGATHER_MUL1, t, 0u, 0u, 128u, 2000u, fl, 1u, -1, 0ULL
            );
            htp_hw_bench_res res = {};
            const bool ok = run_dsp_bench(handle, &cfg, nullptr, 0u, &res);
            const double us = static_cast<double>(res.qtimer_ticks) / 19.2;
            const double cyc_st = static_cast<double>(res.pcycles) / 2000.0;
            std::printf(
                "SPIKE_VGATHER mode=%s th=%u ok=%d pcyc=%llu us=%.1f "
                "st_cyc=%.1f cksum=0x%llx aux=0x%llx\n",
                names[fl], t, ok ? 1 : 0, static_cast<unsigned long long>(res.pcycles),
                us, cyc_st, static_cast<unsigned long long>(res.checksum),
                static_cast<unsigned long long>(res.aux_u64)
            );
        }
    }
    HL_ASSERT(ths[2] == 8u);
}

static void probe_spike_exl3_concurrency(remote_handle64 handle) noexcept {
    HL_ASSERT(handle != 0 && HTP_BENCH_EXL3_BATCH == 13u);
    struct Case { const char *tag; u32 th; u32 m; u32 fl; };
    static const Case cases[8] = {
        {"C1_W8_M1", 8u, 1u, 0u},
        {"C2_BAT_W8_M2", 8u, 2u, 0u},
        {"C2_REUSE_W8_M2", 8u, 2u, 1u},
        {"C4_BAT_W8_M4", 8u, 4u, 0u},
        {"C4_REUSE_W8_M4", 8u, 4u, 1u},
        {"C2_SPLIT_W4_M1", 4u, 1u, 0u},
        {"C4_SPLIT_W2_M1", 2u, 1u, 0u},
        {"C12_SMT_M4", 12u, 4u, 1u}
    };
    for (u32 i = 0u; i < 8u; ++i) {
        const Case &c = cases[i];
        htp_hw_bench_cfg cfg = make_cfg(
            HTP_BENCH_EXL3_BATCH, c.th, 0u, 0u, 128u, 1000u, c.fl, c.m, -1, 0ULL
        );
        htp_hw_bench_res res = {};
        const bool ok = run_dsp_bench(handle, &cfg, nullptr, 0u, &res);
        const double us = static_cast<double>(res.qtimer_ticks) / 19.2;
        const double cyc_st = static_cast<double>(res.pcycles) / (1000.0 * c.th);
        std::printf(
            "SPIKE_BATCH tag=%s th=%u m=%u ok=%d pcyc=%llu us=%.1f cyc_st=%.1f macs_gbs=%.1f\n",
            c.tag, c.th, c.m, ok ? 1 : 0, static_cast<unsigned long long>(res.pcycles),
            us, cyc_st, qtimer_to_gbps(res.bytes_moved, res.qtimer_ticks)
        );
    }
    HL_ASSERT(cases[0].th == 8u);
}

static void probe_16gb_mode(
    remote_handle64 handle,
    int domain_id,
    const char *label,
    int map_flag,
    void *const *ptrs,
    const int *fds,
    u32 count,
    u64 slab_sz,
    bool test_ext_va
) noexcept {
    HL_ASSERT(label != nullptr && ptrs != nullptr && fds != nullptr);
    HL_ASSERT(count > 0u && count <= 16u && slab_sz > 0ULL);
    u32 mapped = 0u;
    int last_rc = 0;
    for (u32 i = 0u; i < count; ++i) {
        last_rc = g_fn_fastrpc_mmap(domain_id, fds[i], ptrs[i], 0, slab_sz, map_flag);
        if (last_rc != 0) { break; }
        ++mapped;
    }
    std::printf("PROBE_16GB mode=%s mapped=%u mib=%llu stop_rc=0x%x\n",
        label, mapped, static_cast<unsigned long long>(mapped * (slab_sz >> 20u)),
        static_cast<unsigned>(last_rc));
    if (test_ext_va && mapped > 0u) {
        for (u32 si = 0u; si < 2u; ++si) {
            const u32 idx = (si == 0u) ? 0u : (mapped - 1u);
            htp_hw_bench_cfg ec = make_cfg(
                HTP_BENCH_EXT_MAP_2M, 1u, 0u, 0u, 0u, 1u, 0u, 0u, fds[idx], slab_sz
            );
            htp_hw_bench_res er = {};
            const bool ok = run_dsp_bench(handle, &ec, nullptr, 0u, &er);
            std::printf("PROBE_16GB_EXTVA idx=%u ok=%d rc=0x%x va=0x%llx pa=0x%llx\n",
                idx, ok ? 1 : 0, static_cast<unsigned>(er.rc_detail),
                static_cast<unsigned long long>(er.dsp_va),
                static_cast<unsigned long long>(er.dsp_pa));
        }
    }
    HL_ASSERT(mapped <= count);
    for (u32 i = 0u; i < mapped; ++i) {
        (void) g_fn_fastrpc_munmap(domain_id, fds[i], ptrs[i], slab_sz);
    }
}

static void probe_spike_16gb_addressing(remote_handle64 handle, int domain_id) noexcept {
    HL_ASSERT(handle != 0 && g_fn_rpcmem_alloc2 != nullptr);
    HL_ASSERT(g_fn_fastrpc_mmap != nullptr && g_fn_fastrpc_munmap != nullptr);
    const u64 slab_sz = 1024ULL * 1024ULL * 1024ULL;
    void *ptrs[16] = {};
    int fds[16] = {};
    u32 alloc_cnt = 0u;
    for (u32 i = 0u; i < 16u; ++i) {
        ptrs[i] = g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_CACHED, slab_sz);
        if (ptrs[i] == nullptr) { break; }
        fds[i] = g_fn_rpcmem_to_fd(ptrs[i]);
        if (fds[i] < 0) { g_fn_rpcmem_free(ptrs[i]); ptrs[i] = nullptr; break; }
        ++alloc_cnt;
    }
    std::printf("PROBE_16GB_ALLOC slabs=%u gib=%u\n", alloc_cnt, alloc_cnt);
    if (alloc_cnt > 0u) {
        probe_16gb_mode(handle, domain_id, "DELAYED_1G",
            FASTRPC_MAP_FD_DELAYED, ptrs, fds, alloc_cnt, slab_sz, false);
        probe_16gb_mode(handle, domain_id, "DELAYED_EXT_1G",
            FASTRPC_MAP_FD_DELAYED_EXTENDED, ptrs, fds, alloc_cnt, slab_sz, true);
        probe_16gb_mode(handle, domain_id, "EXTENDED_1G",
            FASTRPC_MAP_FD_EXTENDED, ptrs, fds, alloc_cnt, slab_sz, true);
        LARGE_INTEGER t0 = {}, t1 = {};
        (void) QueryPerformanceCounter(&t0);
        u32 swap_ok = 0u;
        for (u32 it = 0u; it < 10u; ++it) {
            const int mrc = g_fn_fastrpc_mmap(
                domain_id, fds[0], ptrs[0], 0, slab_sz, FASTRPC_MAP_FD_DELAYED
            );
            if (mrc == 0) {
                ++swap_ok;
                (void) g_fn_fastrpc_munmap(domain_id, fds[0], ptrs[0], slab_sz);
            }
        }
        (void) QueryPerformanceCounter(&t1);
        const double ms = (static_cast<double>(t1.QuadPart - t0.QuadPart) * 1000.0) /
            (10.0 * g_qpc_freq_hz);
        std::printf("PROBE_16GB_SWAP ok=%u/10 ms_per_1g_swap=%.3f\n", swap_ok, ms);
    }
    HL_ASSERT(alloc_cnt <= 16u);
    for (u32 i = 0u; i < alloc_cnt; ++i) { g_fn_rpcmem_free(ptrs[i]); }
}

static void probe_hmx_map_and_peak(remote_handle64 handle, i32 win_pat) noexcept {
    HL_ASSERT(handle != 0 && win_pat >= 0 && win_pat <= 3);
    HL_ASSERT(HTP_BENCH_HMX_PROBE == 14u);
    HL_ASSERT(sizeof(htp_hw_bench_cfg) == 64u);
    for (u32 sub = 0u; sub <= 8u; ++sub) {
        htp_hw_bench_cfg cm = make_cfg(
            HTP_BENCH_HMX_PROBE, 1u, sub, 0u, static_cast<u32>(win_pat), 1u, 2u, 1u, -1, 0ULL
        );
        htp_hw_bench_res rm = {};
        const bool okm = run_dsp_bench(handle, &cm, nullptr, 0u, &rm);
        const u32 cnt = static_cast<u32>(rm.dsp_pa);
        const u32 k0 = static_cast<u32>(rm.mmap_qtimer & 0xFFFFu);
        const u32 k1 = static_cast<u32>((rm.mmap_qtimer >> 16u) & 0xFFFFu);
        const u32 k2 = static_cast<u32>((rm.mmap_qtimer >> 32u) & 0xFFFFu);
        const u32 k3 = static_cast<u32>((rm.mmap_qtimer >> 48u) & 0xFFFFu);
        const u32 kl0 = static_cast<u32>(rm.munmap_qtimer & 0xFFFFu);
        const u32 v0 = static_cast<u32>((rm.munmap_qtimer >> 32u) & 0xFFFFu);
        std::printf(
            "PROBE_HMX_MAP sub=%u ok=%d cnt=%u k0=%u k1=%u k2=%u k3=%u kl=%u v0=0x%04x\n",
            sub, okm ? 1 : 0, cnt, k0, k1, k2, k3, kl0, v0
        );
    }
    static const u32 nts[3] = {16u, 32u, 64u};
    static const u32 its[3] = {4000u, 2000u, 1000u};
    for (u32 ci = 0u; ci < 3u; ++ci) {
        htp_hw_bench_cfg cb = make_cfg(
            HTP_BENCH_HMX_PROBE, 1u, 0u, 0u, static_cast<u32>(win_pat),
            its[ci], 3u, nts[ci], -1, 0ULL
        );
        htp_hw_bench_res rb = {};
        if (run_dsp_bench(handle, &cb, nullptr, 0u, &rb) && rb.qtimer_ticks > 0ULL) {
            const f64 secs = static_cast<f64>(rb.qtimer_ticks) / 19200000.0;
            const f64 tflops = static_cast<f64>(rb.bytes_moved) / (secs * 1e12);
            const f64 cyc_t = static_cast<f64>(rb.pcycles) /
                (static_cast<f64>(its[ci]) * nts[ci]);
            const u32 eq = static_cast<u32>(rb.dsp_pa >> 32u);
            std::printf(
                "PROBE_HMX_PEAK nt=%u iters=%u pcyc=%llu qt=%llu "
                "cyc_tile=%.2f tflops=%.3f o0123=0x%016llx eq=%u\n",
                nts[ci], its[ci], static_cast<unsigned long long>(rb.pcycles),
                static_cast<unsigned long long>(rb.qtimer_ticks), cyc_t, tflops,
                static_cast<unsigned long long>(rb.checksum), eq
            );
        }
    }
}

static void probe_hmx_unit(remote_handle64 handle) noexcept {
    HL_ASSERT(handle != 0 && HTP_BENCH_HMX_PROBE == 14u);
    htp_hw_probe_info pk = {};
    if (hexlight_htp_hw_probe_info(handle, 1u, reinterpret_cast<uint8_t *>(&pk), sizeof(pk)) == 0) {
        print_probe_info("PEAK", &pk);
    }
    htp_hw_bench_cfg c0 = make_cfg(HTP_BENCH_HMX_PROBE, 1u, 0u, 0u, 0u, 1u, 0u, 0u, -1, 0ULL);
    htp_hw_bench_res r0 = {};
    (void) run_dsp_bench(handle, &c0, nullptr, 0u, &r0);
    const u32 sym = static_cast<u32>(r0.aux_u64 & 0xFFFu);
    const u32 vh = static_cast<u32>((r0.aux_u64 >> 12u) & 0xFu);
    const i16 rch = static_cast<i16>((r0.aux_u64 >> 16u) & 0xFFFFu);
    const u32 hmhz = static_cast<u32>(r0.aux_u64 >> 32u);
    const i32 rc4 = static_cast<i32>(static_cast<u32>(r0.mmap_qtimer));
    const i32 rc3 = static_cast<i32>(static_cast<u32>(r0.munmap_qtimer));
    const i32 ql2 = static_cast<i32>(static_cast<u32>(r0.dsp_pa));
    const i32 ql = static_cast<i32>(static_cast<u32>(r0.dsp_pa >> 32u));
    const i32 rc3s = static_cast<i32>(static_cast<u32>(r0.munmap_qtimer >> 32u));
    const i32 rc2 = static_cast<i32>(static_cast<u32>(r0.checksum));
    const i32 rc1 = static_cast<i32>(static_cast<u32>(r0.checksum >> 32u));
    std::printf(
        "PROBE_HMX_LOCK st=0x%x lk=%d sym=0x%x coop_ac=%u rc_hmx=%d clk=%uMHz "
        "rc4=%d rc3=%d/%d ql2=%d ql=%d c2=%d c1=%d busy=0x%llx\n",
        static_cast<unsigned>(r0.status), r0.rc_detail, sym, vh, rch, hmhz, rc4, rc3,
        rc3s, ql2, ql, rc2, rc1, static_cast<unsigned long long>(r0.dsp_va)
    );
    i32 win_pat = -1;
    for (u32 pat = 0u; pat <= 3u; ++pat) {
        htp_hw_bench_cfg c1 = make_cfg(HTP_BENCH_HMX_PROBE, 1u, 0u, 0u, pat, 1u, 1u, 1u, -1, 0ULL);
        htp_hw_bench_res r1 = {};
        const bool ok1 = run_dsp_bench(handle, &c1, nullptr, 0u, &r1);
        const u32 nz = static_cast<u32>(r1.dsp_pa & 0xFFFFFFFFULL);
        const u32 eq64 = static_cast<u32>(r1.dsp_pa >> 32u);
        std::printf(
            "PROBE_HMX_SC pat=%u ok=%d o0123=0x%016llx nz=%u eq64=%u\n",
            pat, ok1 ? 1 : 0, static_cast<unsigned long long>(r1.checksum), nz, eq64
        );
        if (ok1 && eq64 == 1024u && win_pat < 0) { win_pat = static_cast<i32>(pat); }
    }
    if (win_pat >= 0) { probe_hmx_map_and_peak(handle, win_pat); }
    htp_hw_bench_cfg cu = make_cfg(HTP_BENCH_HMX_PROBE, 1u, 0u, 0u, 0u, 1u, 4u, 1u, -1, 0ULL);
    htp_hw_bench_res ru = {};
    (void) run_dsp_bench(handle, &cu, nullptr, 0u, &ru);
    const i32 u_rc0 = static_cast<i32>(static_cast<u32>(ru.mmap_qtimer));
    const i32 u_same = static_cast<i32>(static_cast<u32>(ru.mmap_qtimer >> 32u));
    const i32 u_new = static_cast<i32>(static_cast<u32>(ru.munmap_qtimer));
    std::printf(
        "PROBE_HMX_UNITS rc0=%d rc_same=%d rc_new=%d b0=0x%llx b2=0x%llx\n",
        u_rc0, u_same, u_new, static_cast<unsigned long long>(ru.dsp_va),
        static_cast<unsigned long long>(ru.dsp_pa)
    );
    HL_ASSERT(sizeof(r0) == 80u);
    HL_ASSERT(HTP_BENCH_HMX_PROBE == 14u);
}

static void probe_run_default_suite(remote_handle64 handle, int domain_id) noexcept {
    HL_ASSERT(handle != 0 && g_fn_rpcmem_alloc2 != nullptr);
    HL_ASSERT(g_fn_fastrpc_mmap != nullptr && g_fn_fastrpc_munmap != nullptr);
    probe_suite_caps_and_power(handle, domain_id);
    probe_suite_cpu_islands();
    probe_suite_vtcm_island(handle);
    const u64 ddr_c_sz = 256ULL * 1024ULL * 1024ULL;
    const u64 ddr_u_sz = 64ULL * 1024ULL * 1024ULL;
    void *dc = g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_CACHED, ddr_c_sz);
    void *du = g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, ddr_u_sz);
    const int fdc = (dc != nullptr) ? g_fn_rpcmem_to_fd(dc) : -1;
    const int fdu = (du != nullptr) ? g_fn_rpcmem_to_fd(du) : -1;
    if (fdc >= 0 && g_fn_fastrpc_mmap(domain_id, fdc, dc, 0, ddr_c_sz, FASTRPC_MAP_FD) == 0) {
        std::memset(dc, 0x5A, ddr_c_sz);
        probe_ws_sweep(handle, "DDR_CACHED", fdc, ddr_c_sz, dc);
        probe_suite_transfer_cliffs(handle, fdc);
        probe_suite_quirks_misc(handle, fdc);
        (void) g_fn_fastrpc_munmap(domain_id, fdc, dc, ddr_c_sz);
    }
    if (fdu >= 0 && g_fn_fastrpc_mmap(domain_id, fdu, du, 0, ddr_u_sz, FASTRPC_MAP_FD) == 0) {
        probe_ws_sweep(handle, "DDR_UNCACHED", fdu, ddr_u_sz, nullptr);
        (void) g_fn_fastrpc_munmap(domain_id, fdu, du, ddr_u_sz);
    }
    if (dc != nullptr) { g_fn_rpcmem_free(dc); }
    if (du != nullptr) { g_fn_rpcmem_free(du); }
    HL_ASSERT(fdc >= -1 && fdu >= -1);
    probe_32bit_va_ceiling_and_heaps(domain_id);
    probe_delayed_6gb(handle, domain_id);
    probe_ext_map_2m(handle, domain_id);
    probe_direct_import_buf(handle);
    htp_hw_probe_info end_info = {};
    (void) hexlight_htp_hw_probe_info(
        handle, 2u, reinterpret_cast<uint8_t *>(&end_info), sizeof(end_info)
    );
    HL_ASSERT(sizeof(end_info) == 160u);
}

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    HL_ASSERT(sizeof(htp_hw_probe_info) == 160u);
    HL_ASSERT(sizeof(htp_hw_bench_cfg) == 64u && sizeof(htp_hw_bench_res) == 80u);
    bool spike_exp = false, hmx_probe = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--spike-exp") == 0) { spike_exp = true; }
        if (std::strcmp(argv[i], "--hmx") == 0) { hmx_probe = true; }
    }
    if (!load_fastrpc_driver()) { std::printf("PROBE_ERR load_fastrpc_driver\n"); return 1; }
    remote_handle64 handle = 0;
    int domain_id = CDSP_DOMAIN_ID;
    if (!open_htp_session(&handle, &domain_id)) {
        std::printf("PROBE_ERR open_htp_session\n");
        return 1;
    }
    HL_ASSERT(handle != 0 && g_fn_rpcmem_init != nullptr);
    g_fn_rpcmem_init();
    if (hmx_probe) {
        probe_hmx_unit(handle);
    } else if (spike_exp) {
        htp_hw_probe_info pk = {};
        const int irc = hexlight_htp_hw_probe_info(
            handle, 1u, reinterpret_cast<uint8_t *>(&pk), sizeof(pk)
        );
        if (irc == 0) { print_probe_info("PEAK", &pk); }
        HL_ASSERT(sizeof(pk) == 160u);
        probe_spike_vgather_mul1(handle);
        probe_spike_exl3_concurrency(handle);
        probe_spike_16gb_addressing(handle, domain_id);
    } else {
        probe_run_default_suite(handle, domain_id);
    }
    const int close_rc = hexlight_htp_close(handle);
    HL_ASSERT(g_fn_rpcmem_deinit != nullptr);
    g_fn_rpcmem_deinit();
    return (close_rc == 0) ? 0 : 1;
}
