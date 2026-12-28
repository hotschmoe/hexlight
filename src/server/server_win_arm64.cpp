// Zero-dependency native Windows ARM64 NPU-only HTTP/OpenAI inference server (HTP0).

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#include "../core/arena.hpp"
#include "../core/prng.hpp"
#include "../core/types.hpp"
#include "../exl3/exl3_codec.hpp"
#include "../hal/htp_fastrpc_abi.h"
#include "../htp/hexlight_htp_iface.h"
#include "../htp/htp_infer_proto.h"
#include "../htp/htp_math_pure.h"
#include "../qwen4/qwen4_bpe.hpp"
#include "../qwen4/qwen4_chat.hpp"
#include "../qwen4/qwen4_graph.hpp"
#include "../qwen4/qwen4_loader.hpp"
#include "../qwen4/qwen4_ngram.hpp"
#include "http_proto.hpp"
#include "tokenizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace hexlight;

typedef int (*pfn_remote_open_t)(const char *, remote_handle64 *);
typedef int (*pfn_remote_invoke_t)(remote_handle64, uint32_t, remote_arg *);
typedef int (*pfn_remote_close_t)(remote_handle64);
typedef int (*pfn_remote_sess_ctrl_t)(uint32_t, void *, uint32_t);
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
static pfn_rpcmem_void_t g_fn_rpcmem_init = nullptr;
static pfn_rpcmem_void_t g_fn_rpcmem_deinit = nullptr;
static pfn_rpcmem_alloc2_t g_fn_rpcmem_alloc2 = nullptr;
static pfn_rpcmem_free_t g_fn_rpcmem_free = nullptr;
static pfn_rpcmem_to_fd_t g_fn_rpcmem_to_fd = nullptr;
static pfn_fastrpc_mmap_t g_fn_fastrpc_mmap = nullptr;
static pfn_fastrpc_munmap_t g_fn_fastrpc_munmap = nullptr;
static HMODULE g_cdsp_dll = nullptr;

inline constexpr u32 SRV_PREFIX_SLOTS = 4u;
inline constexpr u32 SRV_MAX_PROMPT_TOKS = 32768u;
inline constexpr u32 SRV_HTTP_RX_CAP = 524288u;
inline constexpr u32 SRV_HTTP_TX_CAP = 262144u;
inline constexpr u32 SRV_BPE_ARENA_BYTES = 48u * 1024u * 1024u;

struct SrvPrefixSlot {
    bool valid;
    u32 n_toks;
    u64 last_used;
    u32 *toks;
    void *state_snap;
    void *mtp_kv_snap;
    Qwen4NgramState ng_state;
};

struct NpuServerCtx {
    remote_handle64 handle;
    int domain_id;
    htp_model_cfg cfg;
    u64 slab_caps[HTP_INFER_MAX_SLABS];
    u64 slab_used[HTP_INFER_MAX_SLABS];
    void *slab_ptrs[HTP_INFER_MAX_SLABS];
    int slab_fds[HTP_INFER_MAX_SLABS];
    u32 slab_flags[HTP_INFER_MAX_SLABS];
    u32 num_slabs;
    void *state_ptr;
    u64 state_cap;
    void *ring_ptr;
    u32 req_seq;
    u32 next_seq_id;
    HANDLE dsp_thread;
    volatile int dsp_rc;
    u64 steps_done;
    u64 total_cycles;
    u32 cfg_len;
    u32 workers;
    bool use_bench;
    bool split_delayed;
    u64 requests_served;
    u64 tokens_generated;
    u64 total_npu_cycles;
    f64 total_gen_ms;
    f64 last_step_ms;
    u32 last_gemv_k;
    u32 last_other_k;
    u32 last_slab_maps;
    char model_id[64];
    HlTokenizer tok;
    SOCKET listen_sock;
    volatile LONG stop_http;
    Qwen4HostFiles host_files;
    Qwen4NgramState ng_state;
    f64 host_ngram_ms;
    Qwen4Bpe qwen4_bpe;
    Arena bpe_arena;
    u8 *bpe_arena_mem;
    char *http_rx_buf;
    u32 http_rx_cap;
    char *http_tx_buf;
    u32 http_tx_cap;
    u32 *prompt_toks_buf;
    SrvPrefixSlot pfx_slots[SRV_PREFIX_SLOTS];
    u32 pfx_n_slots;
    u64 pfx_state_bytes;
    u64 pfx_mtp_kv_off;
    u64 pfx_mtp_kv_bytes;
    u64 pfx_tick;
    u64 prefix_cache_hits;
    u64 prefix_cache_saved_tokens;
    u64 call_id_seq;
    u32 mtp_k;
    u32 mtp_flags;
};

struct SrvCliOpts {
    bool self_test;
    bool bench;
    bool profile_ops;
    bool use_int8;
    bool delayed_slabs;
    bool mixed_profile;
    bool bench_profile;
    bool mini_profile;
    bool kv_fp16;
    bool smoke_verify_cpu;
    bool smoke_profile;
    bool help;
    const char *host;
    const char *model_path;
    const char *vocab_path;
    const char *model_dir;
    const char *smoke_tokens;
    const char *verify_tokenizer_dir;
    u32 max_seq;
    u32 smoke_gen;
    u32 prefill_bench_list[8];
    u32 prefill_bench_cnt;
    u32 quant_mode;
    u32 mtp_k;
    u32 mtp_flags;
    u16 port;
};

alignas(128) static u8 g_srv_arena_buf[8ULL * 1024ULL * 1024ULL];
alignas(8) static u8 g_svc_cfg_buf[4096];
static u8 g_vocab_buf[2ULL * 1024ULL * 1024ULL];
static htp_layer_desc g_srv_layers[HTP_INFER_MAX_LAYERS];
static u8 g_srv_cfg_blob[65536];
static NpuServerCtx g_srv;
static char g_http_rx[65536];
static char g_http_tx[65536];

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

static bool srv_resolve_cdsp_dll(wchar_t *out_path, u32 cap_chars) noexcept {
    HL_ASSERT(out_path != nullptr && cap_chars >= 260u);
    const SC_HANDLE scm = OpenSCManagerW(nullptr, nullptr, STANDARD_RIGHTS_READ);
    if (scm == nullptr) { return false; }
    const SC_HANDLE svc = OpenServiceW(scm, L"qcnspmcdm", SERVICE_QUERY_CONFIG);
    if (svc == nullptr) { CloseServiceHandle(scm); return false; }
    DWORD needed = 0u;
    auto *cfg = reinterpret_cast<LPQUERY_SERVICE_CONFIGW>(g_svc_cfg_buf);
    const BOOL ok = QueryServiceConfigW(svc, cfg, sizeof(g_svc_cfg_buf), &needed);
    CloseServiceHandle(svc);
    CloseServiceHandle(scm);
    if (!ok || cfg->lpBinaryPathName == nullptr ||
        wcsncmp(cfg->lpBinaryPathName, L"\\SystemRoot", 11u) != 0) {
        return false;
    }
    wchar_t win_dir[MAX_PATH] = {};
    const DWORD wlen = GetEnvironmentVariableW(L"windir", win_dir, MAX_PATH);
    const wchar_t *tail = cfg->lpBinaryPathName + 11u;
    const wchar_t *slash = wcsrchr(tail, L'\\');
    if (wlen == 0u || wlen >= MAX_PATH || slash == nullptr) { return false; }
    const int tail_len = static_cast<int>(slash - tail);
    HL_ASSERT(tail_len > 0);
    return _snwprintf_s(
        out_path, cap_chars, _TRUNCATE, L"%ls%.*ls\\libcdsprpc.dll", win_dir, tail_len, tail
    ) > 0;
}

static bool srv_load_fastrpc() noexcept {
    HL_ASSERT(g_cdsp_dll == nullptr && sizeof(g_svc_cfg_buf) >= 1024u);
    wchar_t dll_path[512] = {};
    if (!srv_resolve_cdsp_dll(dll_path, 512u)) { return false; }
    g_cdsp_dll = LoadLibraryW(dll_path);
    if (g_cdsp_dll == nullptr) { return false; }
    g_fn_open = reinterpret_cast<pfn_remote_open_t>(
        GetProcAddress(g_cdsp_dll, "remote_handle64_open"));
    g_fn_invoke = reinterpret_cast<pfn_remote_invoke_t>(
        GetProcAddress(g_cdsp_dll, "remote_handle64_invoke"));
    g_fn_close = reinterpret_cast<pfn_remote_close_t>(
        GetProcAddress(g_cdsp_dll, "remote_handle64_close"));
    g_fn_sess_ctrl = reinterpret_cast<pfn_remote_sess_ctrl_t>(
        GetProcAddress(g_cdsp_dll, "remote_session_control"));
    g_fn_rpcmem_init = reinterpret_cast<pfn_rpcmem_void_t>(
        GetProcAddress(g_cdsp_dll, "rpcmem_init"));
    g_fn_rpcmem_deinit = reinterpret_cast<pfn_rpcmem_void_t>(
        GetProcAddress(g_cdsp_dll, "rpcmem_deinit"));
    g_fn_rpcmem_alloc2 = reinterpret_cast<pfn_rpcmem_alloc2_t>(
        GetProcAddress(g_cdsp_dll, "rpcmem_alloc2"));
    g_fn_rpcmem_free = reinterpret_cast<pfn_rpcmem_free_t>(
        GetProcAddress(g_cdsp_dll, "rpcmem_free"));
    g_fn_rpcmem_to_fd = reinterpret_cast<pfn_rpcmem_to_fd_t>(
        GetProcAddress(g_cdsp_dll, "rpcmem_to_fd"));
    g_fn_fastrpc_mmap = reinterpret_cast<pfn_fastrpc_mmap_t>(
        GetProcAddress(g_cdsp_dll, "fastrpc_mmap"));
    g_fn_fastrpc_munmap = reinterpret_cast<pfn_fastrpc_munmap_t>(
        GetProcAddress(g_cdsp_dll, "fastrpc_munmap"));
    HL_ASSERT(g_cdsp_dll != nullptr);
    return g_fn_open && g_fn_invoke && g_fn_close && g_fn_sess_ctrl &&
        g_fn_rpcmem_init && g_fn_rpcmem_deinit && g_fn_rpcmem_alloc2 &&
        g_fn_rpcmem_free && g_fn_rpcmem_to_fd && g_fn_fastrpc_mmap && g_fn_fastrpc_munmap;
}

static bool srv_open_htp_session(remote_handle64 *h_out, int *dom_out) noexcept {
    HL_ASSERT(h_out != nullptr && dom_out != nullptr);
    int dom = CDSP_DOMAIN_ID;
    char dname[] = "cdsp";
    struct remote_rpc_effective_domain_id eff = {};
    eff.domain_name = dname;
    eff.domain_name_len = 4u;
    if (remote_session_control(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, &eff, sizeof(eff)) == 0) {
        dom = static_cast<int>(eff.effective_domain_id);
    }
    struct remote_rpc_control_unsigned_module uns = {dom, 1};
    if (remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &uns, sizeof(uns)) != 0) {
        return false;
    }
    char mod[] = "file:///libhexlight-htp-v81.so?hexlight_htp_skel_handle_invoke&_modver=1.0";
    char uri[256] = {};
    struct remote_rpc_get_uri req = {};
    req.domain_name = dname;
    req.domain_name_len = 4u;
    req.session_id = 0u;
    req.module_uri = mod;
    req.module_uri_len = static_cast<uint32_t>(std::strlen(mod));
    req.uri = uri;
    req.uri_len = sizeof(uri);
    if (remote_session_control(FASTRPC_GET_URI, &req, sizeof(req)) != 0) {
        std::snprintf(uri, sizeof(uri), "%s&_dom=cdsp&_session=0", mod);
    }
    const int oerr = hexlight_htp_open(uri, h_out);
    *dom_out = dom;
    HL_ASSERT(oerr != 0 || *h_out != 0);
    return oerr == 0;
}

static DWORD WINAPI srv_dsp_thread_proc(LPVOID arg) noexcept {
    auto *ctx = reinterpret_cast<NpuServerCtx *>(arg);
    HL_ASSERT(ctx != nullptr && ctx->handle != 0);
    ctx->dsp_rc = hexlight_htp_infer_ring_run(
        ctx->handle, ctx->workers, g_srv_cfg_blob, static_cast<int>(ctx->cfg_len),
        reinterpret_cast<uint8_t *>(ctx->ring_ptr), sizeof(htp_infer_ring),
        static_cast<uint8_t *>(ctx->state_ptr), static_cast<int>(ctx->state_cap),
        &ctx->steps_done, &ctx->total_cycles
    );
    HL_ASSERT(ctx->state_cap > 0ULL);
    return 0;
}

static bool srv_wait_dsp_ready(NpuServerCtx *ctx, u32 timeout_ms) noexcept {
    HL_ASSERT(ctx != nullptr && ctx->ring_ptr != nullptr);
    auto *ring = reinterpret_cast<htp_infer_ring *>(ctx->ring_ptr);
    const ULONGLONG t0 = GetTickCount64();
    while (__atomic_load_n(&ring->dsp_ready, __ATOMIC_ACQUIRE) == 0u) {
        if (WaitForSingleObject(ctx->dsp_thread, 0u) == WAIT_OBJECT_0) {
            std::printf("SRV_WAIT_ERR exit dsp_rc=0x%x init_st=0x%x\n",
                static_cast<unsigned>(ctx->dsp_rc), static_cast<unsigned>(ring->init_status));
            return false;
        }
        if ((GetTickCount64() - t0) > timeout_ms) { return false; }
        Sleep(1);
    }
    HL_ASSERT(ring->magic == HTP_INFER_MAGIC);
    if (ring->init_status != 0) {
        std::printf("SRV_WAIT_ERR init_st=0x%x\n", static_cast<unsigned>(ring->init_status));
    }
    return ring->init_status == 0;
}

static inline void srv_full_barrier() noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    __asm__ volatile("dsb sy" ::: "memory");
#else
    MemoryBarrier();
#endif
}

static bool srv_ring_call(
    NpuServerCtx *ctx,
    const htp_infer_req *rq,
    htp_infer_resp *rsp_out
) noexcept {
    HL_ASSERT(ctx != nullptr && rq != nullptr && rsp_out != nullptr);
    auto *ring = reinterpret_cast<htp_infer_ring *>(ctx->ring_ptr);
    const u32 seq = ++ctx->req_seq;
    ring->req = *rq;
    srv_full_barrier();
    __atomic_store_n(&ring->req_seq, seq, __ATOMIC_RELEASE);
    srv_full_barrier();
    const ULONGLONG t0 = GetTickCount64();
    const ULONGLONG tmo = (rq->op == HTP_INFER_OP_PREFILL) ? 60000ULL : 15000ULL;
    u32 spins = 0u;
    while (__atomic_load_n(&ring->resp_seq, __ATOMIC_ACQUIRE) != seq) {
        if ((spins & 1023u) == 1023u) {
            if (WaitForSingleObject(ctx->dsp_thread, 0u) == WAIT_OBJECT_0) {
                std::printf("SRV_RING_ERR op=%u seq=%u dsp_rc=0x%x resp_st=0x%x\n",
                    rq->op, seq, static_cast<unsigned>(ctx->dsp_rc),
                    static_cast<unsigned>(ring->resp.status));
                return false;
            }
            if ((GetTickCount64() - t0) > tmo) {
                std::printf("SRV_RING_ERR op=%u seq=%u dsp_rc=0x%x resp_st=0x%x (timeout)\n",
                    rq->op, seq, static_cast<unsigned>(ctx->dsp_rc),
                    static_cast<unsigned>(ring->resp.status));
                return false;
            }
            SwitchToThread();
        }
        ++spins;
    }
    srv_full_barrier();
    *rsp_out = ring->resp;
    if (rsp_out->magic != HTP_INFER_MAGIC || rsp_out->op != rq->op ||
        rsp_out->seq_id != rq->seq_id) {
        std::printf("SRV_RING_MISMATCH req_op=%u resp_op=%u req_seq_id=%u resp_seq_id=%u "
            "ring_seq=%u\n", rq->op, rsp_out->op, rq->seq_id, rsp_out->seq_id, seq);
        return false;
    }
    if (rsp_out->status != 0) {
        std::printf("SRV_RING_ERR op=%u seq=%u dsp_rc=0x%x resp_st=0x%x\n",
            rq->op, seq, static_cast<unsigned>(ctx->dsp_rc),
            static_cast<unsigned>(rsp_out->status));
    }
    return rsp_out->status == 0;
}

static bool srv_query_file_bytes(const char *path, u64 *sz_out) noexcept {
    HL_ASSERT(path != nullptr && sz_out != nullptr);
    const HANDLE fh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) { return false; }
    LARGE_INTEGER sz = {};
    const BOOL ok = GetFileSizeEx(fh, &sz);
    CloseHandle(fh);
    HL_ASSERT(!ok || sz.QuadPart >= 0);
    *sz_out = ok ? static_cast<u64>(sz.QuadPart) : 0ULL;
    return ok && (sz.QuadPart > 0);
}

static bool srv_overlay_hlx_file(NpuServerCtx *ctx, const char *hlx_path) noexcept {
    HL_ASSERT(ctx != nullptr && hlx_path != nullptr);
    const HANDLE fh = CreateFileA(hlx_path, GENERIC_READ, FILE_SHARE_READ, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) { return false; }
    LARGE_INTEGER sz = {};
    if (!GetFileSizeEx(fh, &sz) || sz.QuadPart <= 0) { CloseHandle(fh); return false; }
    const HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0u, 0u, nullptr);
    const void *view = (mh != nullptr) ? MapViewOfFile(mh, FILE_MAP_READ, 0u, 0u, 0u) : nullptr;
    u32 matched = 0u;
    const bool ok = (view != nullptr) && qwen4_overlay_hlx_weights(&ctx->cfg, g_srv_layers,
        static_cast<const u8 *>(view), static_cast<u64>(sz.QuadPart),
        static_cast<u8 *>(ctx->slab_ptrs[0]), ctx->slab_caps[0], &ctx->slab_used[0],
        (ctx->num_slabs > 1u) ? static_cast<u8 *>(ctx->slab_ptrs[1]) : nullptr,
        (ctx->num_slabs > 1u) ? ctx->slab_caps[1] : 0ULL,
        (ctx->num_slabs > 1u) ? &ctx->slab_used[1] : nullptr, &matched) == STATUS_OK;
    if (view != nullptr) { UnmapViewOfFile(view); }
    if (mh != nullptr) { CloseHandle(mh); }
    CloseHandle(fh);
    if (ok) { std::printf("SERVER_HLX_LOAD path=%s matched=%u\n", hlx_path, matched); }
    HL_ASSERT(!ok || matched <= 65536u);
    return ok;
}

static bool srv_load_vocab_file(const char *path, HlTokenizer *tok) noexcept {
    HL_ASSERT(path != nullptr && tok != nullptr);
    const HANDLE fh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) { return false; }
    DWORD rd = 0u;
    const BOOL ok = ReadFile(fh, g_vocab_buf, sizeof(g_vocab_buf), &rd, nullptr);
    CloseHandle(fh);
    if (!ok || rd == 0u) { return false; }
    const Status st = hl_tok_load_lines(tok, g_vocab_buf, static_cast<u64>(rd));
    std::printf("SERVER_VOCAB_LOAD path=%s vocab=%u status=%s\n",
        path, tok->vocab_size, (st == STATUS_OK) ? "PASS" : "FAIL");
    HL_ASSERT(rd <= sizeof(g_vocab_buf));
    return st == STATUS_OK;
}

static void srv_free_real_buffers(NpuServerCtx *ctx) noexcept {
    HL_ASSERT(ctx != nullptr);
    HL_ASSERT(SRV_PREFIX_SLOTS == 4u);
    for (u32 i = 0u; i < SRV_PREFIX_SLOTS; ++i) {
        if (ctx->pfx_slots[i].toks != nullptr) {
            VirtualFree(ctx->pfx_slots[i].toks, 0u, MEM_RELEASE);
            ctx->pfx_slots[i].toks = nullptr;
        }
        if (ctx->pfx_slots[i].state_snap != nullptr) {
            VirtualFree(ctx->pfx_slots[i].state_snap, 0u, MEM_RELEASE);
            ctx->pfx_slots[i].state_snap = nullptr;
        }
        if (ctx->pfx_slots[i].mtp_kv_snap != nullptr) {
            VirtualFree(ctx->pfx_slots[i].mtp_kv_snap, 0u, MEM_RELEASE);
            ctx->pfx_slots[i].mtp_kv_snap = nullptr;
        }
        ctx->pfx_slots[i].valid = false;
        ctx->pfx_slots[i].n_toks = 0u;
    }
    if (ctx->prompt_toks_buf != nullptr) {
        VirtualFree(ctx->prompt_toks_buf, 0u, MEM_RELEASE);
        ctx->prompt_toks_buf = nullptr;
    }
    if (ctx->http_rx_buf != nullptr) {
        VirtualFree(ctx->http_rx_buf, 0u, MEM_RELEASE);
        ctx->http_rx_buf = nullptr;
        ctx->http_rx_cap = 0u;
    }
    if (ctx->http_tx_buf != nullptr) {
        VirtualFree(ctx->http_tx_buf, 0u, MEM_RELEASE);
        ctx->http_tx_buf = nullptr;
        ctx->http_tx_cap = 0u;
    }
    if (ctx->bpe_arena_mem != nullptr) {
        VirtualFree(ctx->bpe_arena_mem, 0u, MEM_RELEASE);
        ctx->bpe_arena_mem = nullptr;
    }
    std::memset(&ctx->qwen4_bpe, 0, sizeof(ctx->qwen4_bpe));
    ctx->pfx_state_bytes = 0ULL;
}

static void srv_stop_npu(NpuServerCtx *ctx) noexcept {
    HL_ASSERT(ctx != nullptr);
    if (ctx->dsp_thread != nullptr) {
        htp_infer_req sq = {HTP_INFER_MAGIC, HTP_INFER_OP_STOP, ctx->next_seq_id++,
            0u, 0u, 0u, 1u, ctx->cfg.flags, 0ULL, 0u, {}};
        htp_infer_resp rsp = {};
        (void) srv_ring_call(ctx, &sq, &rsp);
        (void) WaitForSingleObject(ctx->dsp_thread, 5000u);
        CloseHandle(ctx->dsp_thread);
        ctx->dsp_thread = nullptr;
    }
    for (u32 i = 0u; i < HTP_INFER_MAX_SLABS; ++i) {
        if (ctx->slab_ptrs[i] != nullptr) {
            if (ctx->slab_fds[i] >= 0) {
                (void) g_fn_fastrpc_munmap(ctx->domain_id, ctx->slab_fds[i],
                    ctx->slab_ptrs[i], ctx->slab_caps[i]);
            }
            g_fn_rpcmem_free(ctx->slab_ptrs[i]);
            ctx->slab_ptrs[i] = nullptr;
            ctx->slab_fds[i] = -1;
            ctx->slab_caps[i] = 0ULL;
            ctx->slab_used[i] = 0ULL;
            ctx->slab_flags[i] = 0u;
        }
    }
    qwen4_host_files_close(&ctx->host_files);
    if (ctx->state_ptr != nullptr) { g_fn_rpcmem_free(ctx->state_ptr); ctx->state_ptr = nullptr; }
    if (ctx->ring_ptr != nullptr) { g_fn_rpcmem_free(ctx->ring_ptr); ctx->ring_ptr = nullptr; }
    srv_free_real_buffers(ctx);
    ctx->num_slabs = 0u;
    HL_ASSERT(ctx->slab_ptrs[0] == nullptr);
}

static bool srv_map_and_launch_npu(NpuServerCtx *ctx, bool split_delayed) noexcept {
    HL_ASSERT(ctx != nullptr && ctx->num_slabs >= 1u && ctx->num_slabs <= HTP_INFER_MAX_SLABS);
    (void) split_delayed;
    htp_slab_desc sds[HTP_INFER_MAX_SLABS] = {};
    for (u32 i = 0u; i < ctx->num_slabs; ++i) {
        const bool is_del = (ctx->slab_flags[i] != 0u);
        const int map_flag = is_del ? FASTRPC_MAP_FD_DELAYED : FASTRPC_MAP_FD;
        const int fd = g_fn_rpcmem_to_fd(ctx->slab_ptrs[i]);
        if (fd < 0 || g_fn_fastrpc_mmap(ctx->domain_id, fd,
                ctx->slab_ptrs[i], 0, ctx->slab_caps[i], map_flag) != 0) {
            return false;
        }
        ctx->slab_fds[i] = fd;
        sds[i] = {fd, is_del ? 1u : 0u, ctx->slab_caps[i], 0ULL};
    }
    const u32 lbytes = ctx->cfg.num_layers * static_cast<u32>(sizeof(htp_layer_desc));
    const u32 sbytes = ctx->num_slabs * static_cast<u32>(sizeof(htp_slab_desc));
    ctx->cfg_len = static_cast<u32>(sizeof(htp_model_cfg)) + lbytes + sbytes;
    HL_ASSERT(ctx->cfg_len <= sizeof(g_srv_cfg_blob));
    std::memcpy(g_srv_cfg_blob, &ctx->cfg, sizeof(ctx->cfg));
    std::memcpy(g_srv_cfg_blob + sizeof(ctx->cfg), g_srv_layers, lbytes);
    std::memcpy(g_srv_cfg_blob + sizeof(ctx->cfg) + lbytes, sds, sbytes);
    ctx->workers = 8u;
    ctx->dsp_thread = CreateThread(nullptr, 0u, srv_dsp_thread_proc, ctx, 0u, nullptr);
    return ctx->dsp_thread != nullptr && srv_wait_dsp_ready(ctx, 10000u);
}

static bool srv_start_npu_ex(
    NpuServerCtx *ctx,
    bool bench_mode,
    u32 spine_bits2,
    u32 expert_bits2,
    bool split_delayed,
    const char *hlx_path,
    u64 seed
) noexcept {
    HL_ASSERT(ctx != nullptr && ctx->handle != 0);
    const Status st = bench_mode ? qwen4_make_bench_cfg(&ctx->cfg) : qwen4_make_mini_cfg(&ctx->cfg);
    if (st != STATUS_OK) { return false; }
    ctx->use_bench = bench_mode;
    ctx->split_delayed = split_delayed;
    ctx->num_slabs = split_delayed ? 2u : 1u;
    std::snprintf(ctx->model_id, sizeof(ctx->model_id), "%s",
        bench_mode ? "hexlight-qwen4-35b-geometry-npu" : "hexlight-qwen4-mini-npu");
    u64 s0_est = 0ULL, s1_est = 0ULL, hlx_extra = 0ULL;
    qwen4_estimate_synth_slab_bytes_ex(&ctx->cfg, spine_bits2, expert_bits2,
        &s0_est, split_delayed ? &s1_est : nullptr);
    if (hlx_path != nullptr && srv_query_file_bytes(hlx_path, &hlx_extra)) {
        hlx_extra += 65536ULL;
    }
    ctx->slab_caps[0] = htp_align_up_u64(s0_est + hlx_extra + 65536ULL, 65536ULL);
    ctx->slab_ptrs[0] = g_fn_rpcmem_alloc2(
        RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_CACHED, ctx->slab_caps[0]);
    if (split_delayed) {
        ctx->slab_caps[1] = htp_align_up_u64(s1_est + 65536ULL, 65536ULL);
        ctx->slab_ptrs[1] = g_fn_rpcmem_alloc2(
            RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_CACHED, ctx->slab_caps[1]);
    }
    ctx->state_cap = ctx->cfg.state_bytes_required;
    ctx->state_ptr = g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_CACHED, ctx->state_cap);
    ctx->ring_ptr = g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, 4096ULL);
    if (!ctx->slab_ptrs[0] || (split_delayed && !ctx->slab_ptrs[1]) ||
        !ctx->state_ptr || !ctx->ring_ptr) {
        srv_stop_npu(ctx);
        return false;
    }
    std::memset(ctx->state_ptr, 0, ctx->state_cap);
    std::memset(ctx->ring_ptr, 0, 4096ULL);
    if (qwen4_build_synthetic_weights_ex(&ctx->cfg, g_srv_layers, spine_bits2, expert_bits2,
            seed, static_cast<u8 *>(ctx->slab_ptrs[0]), ctx->slab_caps[0],
            split_delayed ? static_cast<u8 *>(ctx->slab_ptrs[1]) : nullptr,
            split_delayed ? ctx->slab_caps[1] : 0ULL,
            &ctx->slab_used[0], split_delayed ? &ctx->slab_used[1] : nullptr) != STATUS_OK) {
        srv_stop_npu(ctx);
        return false;
    }
    if (hlx_path != nullptr && !srv_overlay_hlx_file(ctx, hlx_path)) {
        srv_stop_npu(ctx);
        return false;
    }
    ctx->slab_flags[0] = split_delayed ? 1u : 0u;
    ctx->slab_flags[1] = split_delayed ? 1u : 0u;
    if (!srv_map_and_launch_npu(ctx, split_delayed)) { srv_stop_npu(ctx); return false; }
    HL_ASSERT(ctx->num_slabs >= 1u);
    return true;
}

static bool srv_sock_send_all(SOCKET s, const char *buf, u32 len) noexcept {
    HL_ASSERT(s != INVALID_SOCKET && buf != nullptr);
    u32 sent = 0u;
    while (sent < len) {
        const int n = send(s, buf + sent, static_cast<int>(len - sent), 0);
        if (n <= 0) { return false; }
        sent += static_cast<u32>(n);
    }
    HL_ASSERT(sent == len);
    return true;
}

static void srv_record_metrics(
    NpuServerCtx *ctx,
    const htp_infer_resp *rsp,
    f64 ms,
    u32 gen
) noexcept {
    HL_ASSERT(ctx != nullptr && rsp != nullptr);
    HL_ASSERT(ms >= 0.0);
    ctx->requests_served += 1ULL;
    ctx->tokens_generated += gen;
    ctx->total_npu_cycles += rsp->total_cycles;
    ctx->total_gen_ms += ms;
    ctx->last_step_ms = (gen > 0u) ? (ms / static_cast<f64>(gen)) : ms;
    ctx->last_gemv_k = static_cast<u32>(rsp->reserved & 0xFFFFFFFFULL);
    ctx->last_other_k = static_cast<u32>(rsp->reserved >> 32u);
    ctx->last_slab_maps = rsp->slab_maps;
    HL_ASSERT(ctx->requests_served > 0ULL);
}

static void *srv_alloc_slab_cb(void *user, u64 bytes) noexcept {
    (void) user;
    HL_ASSERT(g_fn_rpcmem_alloc2 != nullptr);
    HL_ASSERT(bytes > 0ULL);
    return g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_CACHED, bytes);
}

static bool srv_step_token(
    NpuServerCtx *ctx,
    u32 tok,
    u32 pos,
    u32 temp_bits,
    u32 top_k,
    u32 extra_flags,
    u64 seed,
    htp_infer_resp *rsp
) noexcept {
    HL_ASSERT(ctx != nullptr && rsp != nullptr && ctx->state_ptr != nullptr);
    HL_ASSERT(pos < ctx->cfg.max_seq_len && ctx->cfg.hidden_size > 0u);
    if (ctx->host_files.embed_bf16 != nullptr) {
        LARGE_INTEGER nqf = {}, nt0 = {}, nt1 = {};
        QueryPerformanceFrequency(&nqf);
        QueryPerformanceCounter(&nt0);
        htp_state_layout lay = {};
        htp_compute_state_layout(&ctx->cfg, &lay);
        u8 *base = static_cast<u8 *>(ctx->state_ptr);
        auto *in_p = reinterpret_cast<f32 *>(base + lay.input_emb_off);
        auto *pl_p = reinterpret_cast<f32 *>(base + lay.ple_emb_off);
        if (!qwen4_host_lookup_embed_and_ple(&ctx->host_files, &ctx->ng_state, tok, in_p, pl_p)) {
            return false;
        }
        srv_full_barrier();
        QueryPerformanceCounter(&nt1);
        ctx->host_ngram_ms += static_cast<f64>(nt1.QuadPart - nt0.QuadPart) * 1000.0 /
            static_cast<f64>(nqf.QuadPart);
    }
    htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_STEP, ctx->next_seq_id++, tok, pos,
        temp_bits, top_k, ctx->cfg.flags | extra_flags, seed, 0u, {}};
    const bool ok = srv_ring_call(ctx, &rq, rsp);
    HL_ASSERT(ctx->state_cap >= sizeof(u32));
    return ok;
}

static bool srv_prefill_chunk(
    NpuServerCtx *ctx,
    const u32 *toks,
    u32 n_toks,
    u32 start_pos,
    u32 extra_flags,
    const u32 *next_tok_ptr,
    htp_infer_resp *rsp
) noexcept {
    HL_ASSERT(ctx != nullptr && toks != nullptr && rsp != nullptr && ctx->state_ptr != nullptr);
    htp_state_layout lay = {};
    htp_compute_state_layout(&ctx->cfg, &lay);
    HL_ASSERT(lay.pf_max_b > 0u && n_toks >= 1u && n_toks <= lay.pf_max_b);
    HL_ASSERT(start_pos + n_toks <= ctx->cfg.max_seq_len);
    const bool send_mtp_kv = (ctx->mtp_k > 0u) && (next_tok_ptr != nullptr) &&
        ((ctx->mtp_flags & HTP_MTP_FLAG_NO_PF_KV) == 0u);
    if (ctx->host_files.embed_bf16 != nullptr) {
        LARGE_INTEGER nqf = {}, nt0 = {}, nt1 = {};
        QueryPerformanceFrequency(&nqf);
        QueryPerformanceCounter(&nt0);
        u8 *base = static_cast<u8 *>(ctx->state_ptr);
        auto *in_p = reinterpret_cast<f32 *>(base + lay.pf_in_emb_off);
        auto *pl_p = reinterpret_cast<f32 *>(base + lay.pf_ple_emb_off);
        const u32 h = ctx->cfg.hidden_size;
        for (u32 m = 0u; m < n_toks; ++m) {
            if (!qwen4_host_lookup_embed_and_ple(&ctx->host_files, &ctx->ng_state,
                    toks[m], in_p + static_cast<u64>(m) * h,
                    pl_p + static_cast<u64>(m) * h)) {
                return false;
            }
        }
        if (send_mtp_kv) {
            if (*next_tok_ptr >= ctx->host_files.embed_vocab) { return false; }
            qwen4_bf16_row_to_f32(ctx->host_files.embed_bf16 +
                static_cast<u64>(*next_tok_ptr) * ctx->host_files.embed_dim,
                ctx->host_files.embed_dim, reinterpret_cast<f32 *>(base + lay.input_emb_off));
        }
        srv_full_barrier();
        QueryPerformanceCounter(&nt1);
        ctx->host_ngram_ms += static_cast<f64>(nt1.QuadPart - nt0.QuadPart) * 1000.0 /
            static_cast<f64>(nqf.QuadPart);
    }
    const u32 mflags = send_mtp_kv ? HTP_INFER_FLAG_MTP_KV : 0u;
    htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_PREFILL, ctx->next_seq_id++,
        0u, start_pos, 0u, 1u, ctx->cfg.flags | extra_flags | mflags, 0ULL, 0u,
        {n_toks, send_mtp_kv ? ctx->mtp_flags : 0u, 0u, 0u, 0u}};
    return srv_ring_call(ctx, &rq, rsp);
}

static bool srv_prefill_range(
    NpuServerCtx *ctx,
    const u32 *toks,
    u32 start_idx,
    u32 end_idx,
    u32 extra_flags,
    u64 *cyc_out,
    htp_infer_resp *rsp
) noexcept {
    HL_ASSERT(ctx != nullptr && toks != nullptr && rsp != nullptr);
    htp_state_layout lay = {};
    htp_compute_state_layout(&ctx->cfg, &lay);
    const bool can_pf = ((ctx->cfg.flags & HTP_MODEL_FLAG_REAL_QWEN4) != 0u) &&
        (lay.pf_max_b >= 2u);
    const bool use_mtp_pf = (ctx->mtp_k > 0u) && ((ctx->mtp_flags & HTP_MTP_FLAG_NO_PF_KV) == 0u);
    const u32 min_pf = use_mtp_pf ? 1u : 2u;
    for (u32 p = start_idx; p < end_idx;) {
        const u32 rem = end_idx - p;
        if (can_pf && rem >= min_pf) {
            const u32 ch = (rem < lay.pf_max_b) ? rem : lay.pf_max_b;
            const u32 *nt = use_mtp_pf ? &toks[p + ch] : nullptr;
            if (!srv_prefill_chunk(ctx, toks + p, ch, p, extra_flags, nt, rsp)) {
                return false;
            }
            p += ch;
        } else {
            if (!srv_step_token(ctx, toks[p], p, 0u, 1u,
                    HTP_INFER_FLAG_SKIP_LM_HEAD | extra_flags, 42ULL, rsp)) {
                return false;
            }
            p += 1u;
        }
        if (cyc_out != nullptr) { *cyc_out += rsp->total_cycles; }
    }
    HL_ASSERT(start_idx <= end_idx);
    return true;
}

static bool srv_mtp_draft_step(
    NpuServerCtx *ctx,
    u32 tok_in,
    u32 mtp_pos,
    u32 draft_idx,
    u32 extra_flags,
    htp_infer_resp *rsp
) noexcept {
    HL_ASSERT(ctx != nullptr && rsp != nullptr && ctx->state_ptr != nullptr);
    HL_ASSERT(mtp_pos < ctx->cfg.max_seq_len && ctx->host_files.embed_bf16 != nullptr);
    if (tok_in >= ctx->host_files.embed_vocab) { return false; }
    htp_state_layout lay = {};
    htp_compute_state_layout(&ctx->cfg, &lay);
    f32 *inp_dst = reinterpret_cast<f32 *>(static_cast<u8 *>(ctx->state_ptr) + lay.input_emb_off);
    qwen4_bf16_row_to_f32(
        ctx->host_files.embed_bf16 + static_cast<u64>(tok_in) * ctx->host_files.embed_dim,
        ctx->host_files.embed_dim, inp_dst);
    srv_full_barrier();
    htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_MTP_DRAFT, ctx->next_seq_id++,
        tok_in, mtp_pos, 0u, 1u, ctx->cfg.flags | extra_flags, 42ULL, 0u,
        {draft_idx, ctx->mtp_flags, 0u, 0u, 0u}};
    return srv_ring_call(ctx, &rq, rsp);
}

static bool srv_mtp_verify_batch(
    NpuServerCtx *ctx,
    const u32 *v_toks,
    u32 b,
    u32 pos0,
    u32 extra_flags,
    Qwen4NgramState *ng_snap_out,
    u32 *out_verify_toks,
    htp_infer_resp *rsp
) noexcept {
    HL_ASSERT(ctx != nullptr && v_toks != nullptr && ng_snap_out != nullptr);
    HL_ASSERT(out_verify_toks != nullptr && rsp != nullptr && b >= 2u && b <= HTP_MTP_MAX_VERIFY);
    *ng_snap_out = ctx->ng_state;
    htp_state_layout lay = {};
    htp_compute_state_layout(&ctx->cfg, &lay);
    u8 *base = static_cast<u8 *>(ctx->state_ptr);
    auto *in_p = reinterpret_cast<f32 *>(base + lay.pf_in_emb_off);
    auto *pl_p = reinterpret_cast<f32 *>(base + lay.pf_ple_emb_off);
    const u32 h = ctx->cfg.hidden_size;
    for (u32 m = 0u; m < b; ++m) {
        if (!qwen4_host_lookup_embed_and_ple(&ctx->host_files, &ctx->ng_state, v_toks[m],
                in_p + static_cast<u64>(m) * h, pl_p + static_cast<u64>(m) * h)) {
            return false;
        }
    }
    srv_full_barrier();
    htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_VERIFY, ctx->next_seq_id++,
        0u, pos0, 0u, 1u, ctx->cfg.flags | extra_flags, 42ULL, 0u,
        {b, ctx->mtp_flags, 0u, 0u, 0u}};
    if (!srv_ring_call(ctx, &rq, rsp)) { return false; }
    const auto *ring = reinterpret_cast<const htp_infer_ring *>(ctx->ring_ptr);
    for (u32 m = 0u; m < b; ++m) { out_verify_toks[m] = ring->verify_toks[m]; }
    return true;
}

static bool srv_mtp_rollback(
    NpuServerCtx *ctx,
    u32 pos0,
    u32 a,
    u32 b,
    const u32 *v_toks,
    const Qwen4NgramState *ng_snap,
    u32 extra_flags,
    htp_infer_resp *rsp
) noexcept {
    HL_ASSERT(ctx != nullptr && v_toks != nullptr && ng_snap != nullptr && rsp != nullptr);
    HL_ASSERT(a >= 1u && a <= b && b >= 2u && b <= HTP_MTP_MAX_VERIFY);
    htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_ROLLBACK, ctx->next_seq_id++,
        0u, pos0, 0u, 1u, ctx->cfg.flags | extra_flags, 42ULL, 0u,
        {a, b, ctx->mtp_flags, 0u, 0u}};
    if (!srv_ring_call(ctx, &rq, rsp)) { return false; }
    if (a < b) {
        ctx->ng_state = *ng_snap;
        u64 rows[QWEN4_NGRAM_MAX_HEADS] = {};
        for (u32 m = 0u; m < a; ++m) {
            qwen4_ngram_hash_step(&ctx->host_files.ngram_meta, &ctx->ng_state, v_toks[m], rows);
        }
    }
    return true;
}

static u8 *srv_read_file_valloc(const char *path, u64 *sz_out) noexcept {
    HL_ASSERT(path != nullptr && sz_out != nullptr);
    HANDLE hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) { return nullptr; }
    LARGE_INTEGER fsz = {};
    if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart <= 0LL || fsz.QuadPart > 67108864LL) {
        CloseHandle(hf);
        return nullptr;
    }
    const u64 sz = static_cast<u64>(fsz.QuadPart);
    auto *buf = static_cast<u8 *>(
        VirtualAlloc(nullptr, sz, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!buf) { CloseHandle(hf); return nullptr; }
    u64 off = 0ULL;
    while (off < sz) {
        const DWORD chunk = (sz - off > 4194304ULL) ? 4194304u : static_cast<DWORD>(sz - off);
        DWORD got = 0u;
        if (!ReadFile(hf, buf + off, chunk, &got, nullptr) || got == 0u) {
            VirtualFree(buf, 0u, MEM_RELEASE);
            CloseHandle(hf);
            return nullptr;
        }
        off += got;
    }
    CloseHandle(hf);
    *sz_out = sz;
    HL_ASSERT(off == sz);
    return buf;
}

static bool srv_load_qwen4_bpe(
    const char *dir,
    Arena *ar,
    u8 **ar_mem,
    Qwen4Bpe *bpe
) noexcept {
    HL_ASSERT(dir != nullptr && ar != nullptr && ar_mem != nullptr && bpe != nullptr);
    *ar_mem = static_cast<u8 *>(VirtualAlloc(
        nullptr, SRV_BPE_ARENA_BYTES, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (*ar_mem == nullptr) { return false; }
    arena_init(ar, *ar_mem, SRV_BPE_ARENA_BYTES);
    char tpath[512] = {};
    std::snprintf(tpath, sizeof(tpath), "%s\\tokenizer.json", dir);
    u64 jsz = 0ULL;
    u8 *jbuf = srv_read_file_valloc(tpath, &jsz);
    if (jbuf == nullptr) { return false; }
    const Status st = qwen4_bpe_load_json(jbuf, jsz, ar, bpe);
    VirtualFree(jbuf, 0u, MEM_RELEASE);
    HL_ASSERT(jsz > 0ULL);
    return st == STATUS_OK && bpe->loaded;
}

static void srv_init_prefix_cache(NpuServerCtx *ctx) noexcept {
    HL_ASSERT(ctx != nullptr);
    ctx->http_rx_buf = static_cast<char *>(
        VirtualAlloc(nullptr, SRV_HTTP_RX_CAP, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    ctx->http_rx_cap = (ctx->http_rx_buf != nullptr) ? SRV_HTTP_RX_CAP : 0u;
    ctx->http_tx_buf = static_cast<char *>(
        VirtualAlloc(nullptr, SRV_HTTP_TX_CAP, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    ctx->http_tx_cap = (ctx->http_tx_buf != nullptr) ? SRV_HTTP_TX_CAP : 0u;
    ctx->prompt_toks_buf = static_cast<u32 *>(VirtualAlloc(
        nullptr, SRV_MAX_PROMPT_TOKS * sizeof(u32), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    htp_state_layout lay = {};
    htp_mtp_state_layout ml = {};
    htp_compute_state_layout(&ctx->cfg, &lay);
    htp_compute_mtp_state_layout(&ctx->cfg, &lay, &ml);
    if (ctx->state_cap == 0ULL || ctx->cfg.max_seq_len > 32768u ||
        lay.logits_off == 0ULL || lay.logits_off > ctx->state_cap) {
        return;
    }
    const u32 n_slots = SRV_PREFIX_SLOTS;
    ctx->pfx_state_bytes = lay.logits_off;
    ctx->pfx_mtp_kv_off = ml.mtp_qsa_k_off;
    ctx->pfx_mtp_kv_bytes = (ml.mtp_kv_end_off > ml.mtp_qsa_k_off)
        ? (ml.mtp_kv_end_off - ml.mtp_qsa_k_off) : 0ULL;
    ctx->pfx_n_slots = 0u;
    for (u32 i = 0u; i < n_slots; ++i) {
        ctx->pfx_slots[i].toks = static_cast<u32 *>(VirtualAlloc(
            nullptr, SRV_MAX_PROMPT_TOKS * sizeof(u32), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
        ctx->pfx_slots[i].state_snap = VirtualAlloc(
            nullptr, ctx->pfx_state_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        ctx->pfx_slots[i].mtp_kv_snap = (ctx->pfx_mtp_kv_bytes > 0ULL) ? VirtualAlloc(
            nullptr, ctx->pfx_mtp_kv_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) : nullptr;
        ctx->pfx_slots[i].valid = false;
        ctx->pfx_slots[i].n_toks = 0u;
        const bool ok_mtp_s = (ctx->pfx_mtp_kv_bytes == 0ULL) ||
            (ctx->pfx_slots[i].mtp_kv_snap != nullptr);
        if (ctx->pfx_slots[i].toks != nullptr && ctx->pfx_slots[i].state_snap != nullptr &&
            ok_mtp_s) {
            ctx->pfx_n_slots = i + 1u;
        }
    }
    std::printf("QWEN4_KV_CONFIG max_seq=%u state_mib=%.2f pfx_slots=%u pfx_mib=%.2f "
        "hc_i8=%u mtp_k=%u\n",
        ctx->cfg.max_seq_len, static_cast<f64>(ctx->state_cap) / (1024.0 * 1024.0),
        ctx->pfx_n_slots,
        static_cast<f64>((ctx->pfx_state_bytes + ctx->pfx_mtp_kv_bytes) * ctx->pfx_n_slots) /
            (1024.0 * 1024.0),
        ((ctx->cfg.flags & HTP_MODEL_FLAG_HC_INT8) != 0u) ? 1u : 0u, ctx->mtp_k);
    HL_ASSERT(ctx->pfx_state_bytes <= ctx->state_cap && ctx->pfx_n_slots > 0u);
}

static bool srv_start_real_model_dir(
    NpuServerCtx *ctx,
    const char *model_dir,
    u32 max_seq,
    bool kv_int8,
    bool use_int8,
    u32 quant_mode,
    u32 mtp_k,
    u32 mtp_flags
) noexcept {
    HL_ASSERT(ctx != nullptr && ctx->handle != 0 && model_dir != nullptr);
    HL_ASSERT(g_fn_rpcmem_alloc2 != nullptr && max_seq >= 16u && quant_mode <= 2u);
    for (u32 i = 0u; i < HTP_INFER_MAX_SLABS; ++i) { ctx->slab_fds[i] = -1; }
    ctx->mtp_k = mtp_k;
    ctx->mtp_flags = mtp_flags;
    LARGE_INTEGER lqf = {}, lt0 = {}, lt1 = {};
    QueryPerformanceFrequency(&lqf);
    QueryPerformanceCounter(&lt0);
    const bool loaded = qwen4_load_real_model_dir(model_dir, max_seq, kv_int8, use_int8,
        quant_mode, mtp_k > 0u, srv_alloc_slab_cb, nullptr, &ctx->cfg, g_srv_layers,
        ctx->slab_ptrs, ctx->slab_caps, ctx->slab_used, ctx->slab_flags, &ctx->num_slabs,
        &ctx->host_files);
    QueryPerformanceCounter(&lt1);
    const f64 load_ms = static_cast<f64>(lt1.QuadPart - lt0.QuadPart) * 1000.0 /
        static_cast<f64>(lqf.QuadPart);
    std::printf("QWEN4_LOAD_MS=%.1f quant_mode=%u\n", load_ms, quant_mode);
    if (!loaded) {
        srv_stop_npu(ctx);
        return false;
    }
    if (!srv_load_qwen4_bpe(model_dir, &ctx->bpe_arena, &ctx->bpe_arena_mem, &ctx->qwen4_bpe)) {
        srv_stop_npu(ctx);
        return false;
    }
    ctx->tok.eos_token_id = ctx->qwen4_bpe.eos_id;
    ctx->tok.im_end_id = ctx->qwen4_bpe.im_end_id;
    if (use_int8) { ctx->cfg.flags |= HTP_INFER_FLAG_INT8; }
    ctx->use_bench = true;
    ctx->split_delayed = true;
    std::snprintf(ctx->model_id, sizeof(ctx->model_id), "qwen4-35b-a3b-exl3-v3-24gb");
    ctx->state_cap = ctx->cfg.state_bytes_required;
    ctx->state_ptr = g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_CACHED, ctx->state_cap);
    ctx->ring_ptr = g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, 4096ULL);
    if (!ctx->state_ptr || !ctx->ring_ptr) { srv_stop_npu(ctx); return false; }
    std::memset(ctx->state_ptr, 0, ctx->state_cap);
    std::memset(ctx->ring_ptr, 0, 4096ULL);
    srv_init_prefix_cache(ctx);
    qwen4_ngram_reset(&ctx->ng_state, ctx->host_files.ngram_meta.eos_token_id);
    if (!srv_map_and_launch_npu(ctx, false)) { srv_stop_npu(ctx); return false; }
    HL_ASSERT(ctx->num_slabs >= 2u && ctx->cfg.num_layers == 40u);
    return true;
}

static bool srv_prefix_prepare(
    NpuServerCtx *ctx,
    const u32 *toks,
    u32 n_toks,
    u32 *hit_len_out
) noexcept {
    HL_ASSERT(ctx != nullptr && toks != nullptr && hit_len_out != nullptr);
    *hit_len_out = 0u;
    i32 best_idx = -1;
    u32 best_len = 0u;
    if (ctx->pfx_state_bytes > 0ULL && ctx->pfx_n_slots > 0u) {
        for (u32 i = 0u; i < ctx->pfx_n_slots; ++i) {
            const SrvPrefixSlot &s = ctx->pfx_slots[i];
            if (s.valid && s.toks != nullptr && s.state_snap != nullptr &&
                s.n_toks > best_len && s.n_toks < n_toks &&
                std::memcmp(s.toks, toks, static_cast<size_t>(s.n_toks) * sizeof(u32)) == 0) {
                best_len = s.n_toks;
                best_idx = static_cast<i32>(i);
            }
        }
    }
    htp_infer_req rst = {HTP_INFER_MAGIC, HTP_INFER_OP_RESET, ctx->next_seq_id++,
        0u, 0u, 0u, 1u, ctx->cfg.flags, 0ULL, 0u, {}};
    htp_infer_resp rsp = {};
    if (!srv_ring_call(ctx, &rst, &rsp)) { return false; }
    if (best_idx >= 0) {
        SrvPrefixSlot &s = ctx->pfx_slots[best_idx];
        std::memcpy(ctx->state_ptr, s.state_snap, ctx->pfx_state_bytes);
        if (ctx->pfx_mtp_kv_bytes > 0ULL && s.mtp_kv_snap != nullptr) {
            std::memcpy(static_cast<u8 *>(ctx->state_ptr) + ctx->pfx_mtp_kv_off,
                s.mtp_kv_snap, ctx->pfx_mtp_kv_bytes);
        }
        srv_full_barrier();
        htp_infer_req sync = {HTP_INFER_MAGIC, HTP_INFER_OP_SYNC_STATE, ctx->next_seq_id++,
            0u, 0u, 0u, 1u, ctx->cfg.flags, 0ULL, 0u, {}};
        if (!srv_ring_call(ctx, &sync, &rsp)) { return false; }
        ctx->ng_state = s.ng_state;
        s.last_used = ++ctx->pfx_tick;
        ctx->prefix_cache_hits += 1ULL;
        ctx->prefix_cache_saved_tokens += s.n_toks;
        *hit_len_out = s.n_toks;
    } else {
        qwen4_ngram_reset(&ctx->ng_state, ctx->host_files.ngram_meta.eos_token_id);
    }
    HL_ASSERT(*hit_len_out < n_toks || n_toks == 0u);
    return true;
}

static void srv_prefix_save_slot(NpuServerCtx *ctx, const u32 *toks, u32 n_toks) noexcept {
    HL_ASSERT(ctx != nullptr && toks != nullptr);
    if (ctx->pfx_state_bytes == 0ULL || ctx->pfx_n_slots == 0u ||
        n_toks < 8u || n_toks > SRV_MAX_PROMPT_TOKS) {
        return;
    }
    u32 target = 0u;
    bool have_target = false;
    for (u32 i = 0u; i < ctx->pfx_n_slots; ++i) {
        SrvPrefixSlot &s = ctx->pfx_slots[i];
        if (s.toks == nullptr || s.state_snap == nullptr) { continue; }
        if (s.valid && s.n_toks == n_toks &&
            std::memcmp(s.toks, toks, static_cast<size_t>(n_toks) * sizeof(u32)) == 0) {
            s.last_used = ++ctx->pfx_tick;
            return;
        }
        if (!s.valid) { target = i; have_target = true; break; }
        if (!have_target || s.last_used < ctx->pfx_slots[target].last_used) {
            target = i;
            have_target = true;
        }
    }
    if (!have_target) { return; }
    SrvPrefixSlot &slot = ctx->pfx_slots[target];
    if (slot.toks == nullptr || slot.state_snap == nullptr) { return; }
    htp_infer_req sync = {HTP_INFER_MAGIC, HTP_INFER_OP_SYNC_STATE, ctx->next_seq_id++,
        0u, 0u, 0u, 1u, ctx->cfg.flags, 0ULL, 0u, {}};
    htp_infer_resp rsp = {};
    if (!srv_ring_call(ctx, &sync, &rsp)) { return; }
    srv_full_barrier();
    std::memcpy(slot.state_snap, ctx->state_ptr, ctx->pfx_state_bytes);
    if (ctx->pfx_mtp_kv_bytes > 0ULL && slot.mtp_kv_snap != nullptr) {
        std::memcpy(slot.mtp_kv_snap,
            static_cast<const u8 *>(ctx->state_ptr) + ctx->pfx_mtp_kv_off, ctx->pfx_mtp_kv_bytes);
    }
    std::memcpy(slot.toks, toks, static_cast<size_t>(n_toks) * sizeof(u32));
    slot.n_toks = n_toks;
    slot.ng_state = ctx->ng_state;
    slot.last_used = ++ctx->pfx_tick;
    slot.valid = true;
    HL_ASSERT(slot.valid && slot.n_toks == n_toks);
}

struct SrvChatGenScratch {
    char reason_buf[65536];
    char content_buf[65536];
    char xml_buf[32768];
    char u8_carry[8];
    u32 reason_len;
    u32 content_len;
    u32 xml_len;
    u32 u8_carry_len;
    u32 mode;
    HlToolCallOut calls_out[16];
    Qwen4ToolCall calls_data[16];
    u32 n_calls;
    u32 gen;
    u32 pos;
    u32 cur_tok;
    u32 pfx_hit;
    u64 cyc_sum;
    bool sent_role;
    bool stopped_eos;
    bool stopped_stop;
    bool used_mtp;
};

static u32 srv_utf8_split_complete(const char *buf, u32 len) noexcept {
    HL_ASSERT(buf != nullptr || len == 0u);
    if (len == 0u) { return 0u; }
    const u8 last = static_cast<u8>(buf[len - 1u]);
    if (last < 0x80u) { return len; }
    u32 lead_idx = len - 1u;
    u32 steps = 0u;
    while (lead_idx > 0u && steps < 3u &&
           (static_cast<u8>(buf[lead_idx]) & 0xC0u) == 0x80u) {
        --lead_idx;
        ++steps;
    }
    const u8 lead = static_cast<u8>(buf[lead_idx]);
    u32 need = 1u;
    if ((lead & 0xE0u) == 0xC0u) { need = 2u; }
    else if ((lead & 0xF0u) == 0xE0u) { need = 3u; }
    else if ((lead & 0xF8u) == 0xF0u) { need = 4u; }
    HL_ASSERT(need <= 4u);
    return (len - lead_idx < need) ? lead_idx : len;
}

static bool srv_chat_check_stop_str(
    const char *buf,
    u32 *len,
    const Qwen4ChatReq *req
) noexcept {
    HL_ASSERT(buf != nullptr && len != nullptr && req != nullptr);
    for (u32 i = 0u; i < req->stop_count; ++i) {
        const u32 sl = static_cast<u32>(std::strlen(req->stop_strs[i]));
        if (sl > 0u && *len >= sl && std::memcmp(buf + *len - sl, req->stop_strs[i], sl) == 0) {
            *len -= sl;
            return true;
        }
    }
    HL_ASSERT(*len < 65536u);
    return false;
}

static bool srv_chat_flush_text(
    SOCKET cs,
    NpuServerCtx *ctx,
    const Qwen4ChatReq *req,
    SrvChatGenScratch *gs,
    const char *piece,
    u32 plen,
    bool force_flush
) noexcept {
    HL_ASSERT(ctx != nullptr && req != nullptr && gs != nullptr);
    char tmp[320] = {};
    u32 tot = 0u;
    if (gs->u8_carry_len > 0u) {
        std::memcpy(tmp, gs->u8_carry, gs->u8_carry_len);
        tot += gs->u8_carry_len;
        gs->u8_carry_len = 0u;
    }
    if (piece != nullptr && plen > 0u) {
        const u32 cp = (tot + plen <= sizeof(tmp)) ? plen : (sizeof(tmp) - tot);
        std::memcpy(tmp + tot, piece, cp);
        tot += cp;
    }
    if (tot == 0u) { return true; }
    const u32 emit_n = force_flush ? tot : srv_utf8_split_complete(tmp, tot);
    const u32 rem = tot - emit_n;
    if (rem > 0u && rem <= sizeof(gs->u8_carry)) {
        std::memcpy(gs->u8_carry, tmp + emit_n, rem);
        gs->u8_carry_len = rem;
    }
    if (emit_n == 0u) { return true; }
    if (gs->mode == 0u) {
        const u32 c = (gs->reason_len + emit_n < sizeof(gs->reason_buf))
            ? emit_n : (sizeof(gs->reason_buf) - 1u - gs->reason_len);
        std::memcpy(gs->reason_buf + gs->reason_len, tmp, c);
        gs->reason_len += c;
        if (srv_chat_check_stop_str(gs->reason_buf, &gs->reason_len, req)) {
            gs->stopped_stop = true;
            return true;
        }
    } else {
        const u32 c = (gs->content_len + emit_n < sizeof(gs->content_buf))
            ? emit_n : (sizeof(gs->content_buf) - 1u - gs->content_len);
        std::memcpy(gs->content_buf + gs->content_len, tmp, c);
        gs->content_len += c;
        if (srv_chat_check_stop_str(gs->content_buf, &gs->content_len, req)) {
            gs->stopped_stop = true;
            return true;
        }
    }
    if (!req->stream) { return true; }
    char *tx = (ctx->http_tx_buf != nullptr) ? ctx->http_tx_buf : g_http_tx;
    const u32 tx_cap = (ctx->http_tx_buf != nullptr)
        ? ctx->http_tx_cap : static_cast<u32>(sizeof(g_http_tx));
    const char *fld = (gs->mode == 0u) ? "reasoning_content" : "content";
    const u32 cl = hl_http_format_sse_chat_delta(
        ctx->model_id, fld, tmp, emit_n, !gs->sent_role, tx, tx_cap);
    gs->sent_role = true;
    HL_ASSERT(cl > 0u);
    return srv_sock_send_all(cs, tx, cl);
}

static bool srv_chat_handle_tool_close(
    SOCKET cs,
    NpuServerCtx *ctx,
    const Qwen4ChatReq *req,
    SrvChatGenScratch *gs
) noexcept {
    HL_ASSERT(ctx != nullptr && req != nullptr && gs != nullptr);
    if (gs->n_calls < 16u) {
        Qwen4ToolCall &tc = gs->calls_data[gs->n_calls];
        if (qwen4_parse_tool_call_xml(gs->xml_buf, gs->xml_len, &tc)) {
            std::snprintf(tc.id, sizeof(tc.id), "call_hl_%04llu",
                static_cast<unsigned long long>(++ctx->call_id_seq));
            const u32 idx = gs->n_calls++;
            gs->calls_out[idx] = {tc.id, tc.name, tc.args_json, tc.args_len, 0u};
            if (req->stream) {
                char *tx = (ctx->http_tx_buf != nullptr) ? ctx->http_tx_buf : g_http_tx;
                const u32 tx_cap = (ctx->http_tx_buf != nullptr)
                    ? ctx->http_tx_cap : static_cast<u32>(sizeof(g_http_tx));
                const u32 cl = hl_http_format_sse_tool_call(
                    ctx->model_id, idx, &gs->calls_out[idx], !gs->sent_role, tx, tx_cap);
                gs->sent_role = true;
                if (!srv_sock_send_all(cs, tx, cl)) { return false; }
            }
        }
    }
    gs->xml_len = 0u;
    gs->mode = 1u;
    HL_ASSERT(gs->n_calls <= 16u);
    return true;
}

static bool srv_chat_step_token(
    SOCKET cs,
    NpuServerCtx *ctx,
    const Qwen4ChatReq *req,
    SrvChatGenScratch *gs,
    u32 tok
) noexcept {
    HL_ASSERT(ctx != nullptr && req != nullptr && gs != nullptr);
    const Qwen4Bpe &bpe = ctx->qwen4_bpe;
    if (!req->ignore_eos && (tok == bpe.im_end_id || tok == bpe.eos_id)) {
        (void) srv_chat_flush_text(cs, ctx, req, gs, nullptr, 0u, true);
        gs->stopped_eos = true;
        return true;
    }
    if (tok == bpe.think_close_id) {
        const bool ok = srv_chat_flush_text(cs, ctx, req, gs, nullptr, 0u, true);
        gs->mode = 1u;
        return ok;
    }
    if (tok == bpe.think_open_id) {
        const bool ok = srv_chat_flush_text(cs, ctx, req, gs, nullptr, 0u, true);
        gs->mode = 0u;
        return ok;
    }
    if (tok == bpe.tool_open_id) {
        const bool ok = srv_chat_flush_text(cs, ctx, req, gs, nullptr, 0u, true);
        gs->mode = 2u;
        gs->xml_len = 0u;
        return ok;
    }
    if (tok == bpe.tool_close_id && gs->mode == 2u) {
        return srv_chat_handle_tool_close(cs, ctx, req, gs);
    }
    char pc[260] = {};
    const u32 pl = qwen4_bpe_decode_piece(&bpe, tok, pc, sizeof(pc) - 1u);
    if (gs->mode == 2u) {
        const u32 c = (gs->xml_len + pl < sizeof(gs->xml_buf))
            ? pl : (sizeof(gs->xml_buf) - 1u - gs->xml_len);
        std::memcpy(gs->xml_buf + gs->xml_len, pc, c);
        gs->xml_len += c;
        return true;
    }
    HL_ASSERT(pl < sizeof(pc));
    return srv_chat_flush_text(cs, ctx, req, gs, pc, pl, false);
}

static bool srv_chat_gen_mtp(
    SOCKET cs,
    NpuServerCtx *ctx,
    const Qwen4ChatReq *req,
    SrvChatGenScratch *gs,
    htp_infer_resp *rsp_out
) noexcept {
    HL_ASSERT(ctx != nullptr && req != nullptr && gs != nullptr && rsp_out != nullptr);
    const Qwen4Bpe &bpe = ctx->qwen4_bpe;
    u32 drafts[HTP_MTP_MAX_VERIFY] = {}, verify_toks[HTP_MTP_MAX_VERIFY] = {};
    while (gs->gen < req->max_tokens) {
        gs->cyc_sum += rsp_out->total_cycles;
        gs->gen += 1u;
        if (!srv_chat_step_token(cs, ctx, req, gs, gs->cur_tok)) { return false; }
        if (gs->stopped_eos || gs->stopped_stop || gs->gen >= req->max_tokens ||
            gs->pos >= ctx->cfg.max_seq_len) {
            break;
        }
        const u32 rem_gen = req->max_tokens - gs->gen;
        const u32 rem_seq = ctx->cfg.max_seq_len - gs->pos;
        const u32 rem = (rem_gen < rem_seq) ? rem_gen : rem_seq;
        u32 k_lim = (rem > 1u) ? (rem - 1u) : 0u;
        if (k_lim > ctx->mtp_k) { k_lim = ctx->mtp_k; }
        if (k_lim == 0u) {
            if (!srv_step_token(ctx, gs->cur_tok, gs->pos++, 0u, 1u, 0u, req->seed, rsp_out)) {
                return false;
            }
            gs->cur_tok = rsp_out->next_token_id;
            continue;
        }
        drafts[0] = gs->cur_tok;
        u32 k_used = 0u, d_in = gs->cur_tok;
        const u32 pos0 = gs->pos;
        for (u32 d = 0u; d < k_lim; ++d) {
            if (!srv_mtp_draft_step(ctx, d_in, pos0 - 1u + d, d, 0u, rsp_out)) { return false; }
            d_in = rsp_out->next_token_id;
            drafts[1u + d] = d_in;
            k_used += 1u;
            if (!req->ignore_eos && (d_in == bpe.im_end_id || d_in == bpe.eos_id)) { break; }
        }
        Qwen4NgramState ng_snap = {};
        if (!srv_mtp_verify_batch(ctx, drafts, 1u + k_used, pos0, 0u, &ng_snap,
                verify_toks, rsp_out)) {
            return false;
        }
        u32 n_acc = 0u;
        while (n_acc < k_used && verify_toks[n_acc] == drafts[1u + n_acc]) { n_acc += 1u; }
        const u32 a = n_acc + 1u;
        if (!srv_mtp_rollback(ctx, pos0, a, 1u + k_used, drafts, &ng_snap, 0u, rsp_out)) {
            return false;
        }
        gs->pos = pos0 + a;
        bool stop_now = false;
        for (u32 j = 1u; j <= n_acc; ++j) {
            gs->gen += 1u;
            if (!srv_chat_step_token(cs, ctx, req, gs, drafts[j])) { return false; }
            if (gs->stopped_eos || gs->stopped_stop || gs->gen >= req->max_tokens) {
                stop_now = true; break;
            }
        }
        if (stop_now || gs->pos >= ctx->cfg.max_seq_len) { break; }
        gs->cur_tok = verify_toks[n_acc];
    }
    return true;
}

static bool srv_chat_run_prefill_and_gen(
    SOCKET cs,
    NpuServerCtx *ctx,
    const Qwen4ChatReq *req,
    SrvChatGenScratch *gs,
    htp_infer_resp *rsp_out
) noexcept {
    HL_ASSERT(ctx != nullptr && req != nullptr && gs != nullptr && rsp_out != nullptr);
    u32 hit_len = 0u;
    const u32 n_in = req->n_prompt_toks;
    if (!srv_prefix_prepare(ctx, ctx->prompt_toks_buf, n_in, &hit_len)) { return false; }
    const u32 tb = htp_f32_to_bits(req->temperature);
    const u32 last_in = (n_in <= ctx->cfg.max_seq_len) ? (n_in - 1u) : (ctx->cfg.max_seq_len - 1u);
    if (req->system_prefix_toks >= 8u && req->system_prefix_toks <= last_in &&
        req->system_prefix_toks > hit_len) {
        if (!srv_prefill_range(ctx, ctx->prompt_toks_buf, hit_len,
                req->system_prefix_toks, 0u, nullptr, rsp_out)) {
            return false;
        }
        srv_prefix_save_slot(ctx, ctx->prompt_toks_buf, req->system_prefix_toks);
        if (!srv_prefill_range(ctx, ctx->prompt_toks_buf, req->system_prefix_toks,
                last_in, 0u, nullptr, rsp_out)) {
            return false;
        }
    } else if (!srv_prefill_range(ctx, ctx->prompt_toks_buf, hit_len,
                   last_in, 0u, nullptr, rsp_out)) {
        return false;
    }
    if (!srv_step_token(ctx, ctx->prompt_toks_buf[last_in], last_in, tb,
            req->top_k, 0u, req->seed, rsp_out)) {
        return false;
    }
    gs->pos = last_in + 1u;
    gs->cur_tok = rsp_out->next_token_id;
    if (n_in > req->system_prefix_toks + 16u && n_in > hit_len) {
        srv_prefix_save_slot(ctx, ctx->prompt_toks_buf, n_in);
    }
    char *tx = (ctx->http_tx_buf != nullptr) ? ctx->http_tx_buf : g_http_tx;
    const u32 tx_cap = (ctx->http_tx_buf != nullptr)
        ? ctx->http_tx_cap : static_cast<u32>(sizeof(g_http_tx));
    if (req->stream && !srv_sock_send_all(cs, tx, hl_http_format_sse_header(tx, tx_cap))) {
        return false;
    }
    gs->pfx_hit = hit_len;
    gs->used_mtp = (ctx->mtp_k > 0u) && (req->temperature <= 1e-4f || req->top_k <= 1u);
    if (gs->used_mtp) {
        if (!srv_chat_gen_mtp(cs, ctx, req, gs, rsp_out)) { return false; }
    } else {
        for (u32 g = 0u; g < req->max_tokens; ++g) {
            gs->cyc_sum += rsp_out->total_cycles;
            gs->gen += 1u;
            if (!srv_chat_step_token(cs, ctx, req, gs, gs->cur_tok)) { return false; }
            if (gs->stopped_eos || gs->stopped_stop || g + 1u >= req->max_tokens ||
                gs->pos >= ctx->cfg.max_seq_len) {
                break;
            }
            if (!srv_step_token(ctx, gs->cur_tok, gs->pos++, tb,
                    req->top_k, 0u, req->seed, rsp_out)) {
                return false;
            }
            gs->cur_tok = rsp_out->next_token_id;
        }
    }
    HL_ASSERT(gs->gen <= req->max_tokens);
    return srv_chat_flush_text(cs, ctx, req, gs, nullptr, 0u, true);
}

static bool srv_send_qwen4_chat_response(
    SOCKET cs,
    NpuServerCtx *ctx,
    const char *body,
    u32 body_len
) noexcept {
    HL_ASSERT(cs != INVALID_SOCKET && ctx != nullptr && ctx->qwen4_bpe.loaded);
    if (ctx->prompt_toks_buf == nullptr) { return false; }
    const u64 mk = arena_checkpoint(&ctx->bpe_arena);
    Qwen4ChatReq creq = {};
    const Status pst = qwen4_chat_parse_and_tokenize(
        &ctx->qwen4_bpe, body, body_len, &ctx->bpe_arena, &creq,
        ctx->prompt_toks_buf, SRV_MAX_PROMPT_TOKS);
    if (pst != STATUS_OK || creq.n_prompt_toks == 0u ||
        creq.n_prompt_toks >= ctx->cfg.max_seq_len) {
        arena_rewind(&ctx->bpe_arena, mk);
        return false;
    }
    auto *gs = static_cast<SrvChatGenScratch *>(
        arena_alloc_aligned(&ctx->bpe_arena, sizeof(SrvChatGenScratch), 16u));
    if (!gs) { arena_rewind(&ctx->bpe_arena, mk); return false; }
    std::memset(gs, 0, sizeof(*gs));
    gs->mode = creq.prefilled_think ? 0u : 1u;
    LARGE_INTEGER qf = {}, qt0 = {}, qt1 = {};
    QueryPerformanceFrequency(&qf);
    QueryPerformanceCounter(&qt0);
    htp_infer_resp rsp = {};
    const bool ok = srv_chat_run_prefill_and_gen(cs, ctx, &creq, gs, &rsp);
    QueryPerformanceCounter(&qt1);
    const f64 ms = static_cast<f64>(qt1.QuadPart - qt0.QuadPart) * 1000.0 /
        static_cast<f64>(qf.QuadPart);
    if (ok) {
        srv_record_metrics(ctx, &rsp, ms, gs->gen);
        std::printf("QWEN4_CHAT_REQ prompt=%u pfx_hit=%u gen=%u mtp=%u temp=%.2f top_k=%u "
            "ms=%.1f tok_s=%.2f\n", creq.n_prompt_toks, gs->pfx_hit, gs->gen,
            gs->used_mtp ? ctx->mtp_k : 0u, static_cast<f64>(creq.temperature), creq.top_k, ms,
            (ms > 0.0) ? (static_cast<f64>(gs->gen) * 1000.0 / ms) : 0.0);
        std::fflush(stdout);
    }
    char *tx = (ctx->http_tx_buf != nullptr) ? ctx->http_tx_buf : g_http_tx;
    const u32 tx_cap = (ctx->http_tx_buf != nullptr)
        ? ctx->http_tx_cap : static_cast<u32>(sizeof(g_http_tx));
    const char *fin = (gs->n_calls > 0u) ? "tool_calls"
        : ((gs->stopped_eos || gs->stopped_stop) ? "stop" : "length");
    bool sent = ok;
    if (ok && creq.stream) {
        const u32 fl = hl_http_format_sse_chat_finish(
            ctx->model_id, fin, creq.include_usage, creq.n_prompt_toks, gs->gen, tx, tx_cap);
        sent = srv_sock_send_all(cs, tx, fl) &&
            srv_sock_send_all(cs, tx, hl_http_format_sse_done(tx, tx_cap));
    } else if (ok) {
        const u32 fl = hl_http_format_chat_full(ctx->model_id, gs->reason_buf, gs->reason_len,
            gs->content_buf, gs->content_len, gs->calls_out, gs->n_calls, fin,
            creq.n_prompt_toks, gs->gen, ms, rsp.clk_mhz, rsp.workers_used, tx, tx_cap);
        sent = srv_sock_send_all(cs, tx, fl);
    }
    arena_rewind(&ctx->bpe_arena, mk);
    HL_ASSERT(creq.n_prompt_toks < ctx->cfg.max_seq_len);
    return sent;
}

static bool srv_infer_prefill_prompt(
    NpuServerCtx *ctx,
    const HlInferJsonParams *jp,
    const u32 *tids,
    u32 n_in,
    u32 tb,
    u32 *pos_out,
    u32 *cur_tok_out,
    htp_infer_resp *rsp
) noexcept {
    HL_ASSERT(ctx != nullptr && jp != nullptr && tids != nullptr && pos_out != nullptr);
    const u32 max_in = (ctx->cfg.max_seq_len > 1u) ? (ctx->cfg.max_seq_len - 1u) : 1u;
    const u32 used_in = (n_in <= max_in) ? n_in : max_in;
    if (ctx->qwen4_bpe.loaded) {
        const u32 last_in = used_in - 1u;
        if (!srv_prefill_range(ctx, tids, 0u, last_in, 0u, nullptr, rsp) ||
            !srv_step_token(ctx, tids[last_in], last_in, tb, jp->top_k, 0u, jp->seed, rsp)) {
            return false;
        }
        *pos_out = last_in + 1u;
        *cur_tok_out = rsp->next_token_id;
        return true;
    }
    u32 pos = 0u, cur_tok = tids[0];
    for (u32 p = 0u; p < used_in; ++p) {
        if (!srv_step_token(ctx, tids[p], pos++, tb, jp->top_k,
                HTP_INFER_FLAG_SKIP_LM_HEAD, jp->seed, rsp)) { return false; }
        cur_tok = rsp->next_token_id;
    }
    *pos_out = pos;
    *cur_tok_out = cur_tok;
    return true;
}

static bool srv_send_infer_response(
    SOCKET cs,
    NpuServerCtx *ctx,
    const HlInferJsonParams *jp,
    bool is_chat
) noexcept {
    HL_ASSERT(cs != INVALID_SOCKET && ctx != nullptr && jp != nullptr);
    htp_infer_req rst = {HTP_INFER_MAGIC, HTP_INFER_OP_RESET, ctx->next_seq_id++,
        0u, 0u, 0u, 1u, ctx->cfg.flags, 0ULL, 0u, {}};
    htp_infer_resp rsp = {};
    if (!srv_ring_call(ctx, &rst, &rsp)) { return false; }
    qwen4_ngram_reset(&ctx->ng_state, ctx->host_files.ngram_meta.eos_token_id);
    u32 tids[512] = {};
    u32 n_in = ctx->qwen4_bpe.loaded
        ? qwen4_bpe_encode_segment(&ctx->qwen4_bpe, jp->prompt, jp->prompt_len, true, tids, 512u)
        : hl_tok_encode(&ctx->tok, jp->prompt, jp->prompt_len, tids, 512u);
    if (n_in == 0u) { tids[0] = 1u; n_in = 1u; }
    u32 pos = 0u, cur_tok = tids[0];
    const u32 tb = htp_f32_to_bits(jp->temperature);
    LARGE_INTEGER qf = {}, qt0 = {}, qt1 = {};
    QueryPerformanceFrequency(&qf);
    QueryPerformanceCounter(&qt0);
    if (!srv_infer_prefill_prompt(ctx, jp, tids, n_in, tb, &pos, &cur_tok, &rsp)) {
        return false;
    }
    char *tx = (ctx->http_tx_buf != nullptr) ? ctx->http_tx_buf : g_http_tx;
    const u32 tx_cap = (ctx->http_tx_buf != nullptr) ? ctx->http_tx_cap : 65536u;
    if (jp->stream && !srv_sock_send_all(cs, tx, hl_http_format_sse_header(tx, tx_cap))) {
        return false;
    }
    char out_txt[4096] = {};
    u32 out_len = 0u, gen = 0u;
    u64 cyc_sum = 0ULL;
    bool stopped_eos = false;
    for (u32 g = 0u; g < jp->max_tokens && pos < ctx->cfg.max_seq_len; ++g) {
        if (!ctx->qwen4_bpe.loaded || g > 0u) {
            if (!srv_step_token(ctx, cur_tok, pos++, tb, jp->top_k, 0u, jp->seed, &rsp)) {
                return false;
            }
            cur_tok = rsp.next_token_id;
        }
        cyc_sum += rsp.total_cycles;
        ++gen;
        stopped_eos = (!jp->ignore_eos) &&
            (cur_tok == ctx->tok.eos_token_id || cur_tok == ctx->tok.im_end_id);
        char pc[260] = {};
        const u32 pl = stopped_eos ? 0u : (ctx->qwen4_bpe.loaded
            ? qwen4_bpe_decode_piece(&ctx->qwen4_bpe, cur_tok, pc, sizeof(pc) - 1u)
            : hl_tok_decode_token(&ctx->tok, cur_tok, pc, 64u));
        if (jp->stream) {
            const u32 fk = stopped_eos ? 2u : ((g + 1u == jp->max_tokens) ? 1u : 0u);
            if (!srv_sock_send_all(cs, tx, hl_http_format_sse_chunk_ex(
                    ctx->model_id, pc, pl, is_chat, fk, tx, tx_cap))) { return false; }
        } else if (out_len + pl < sizeof(out_txt)) {
            std::memcpy(out_txt + out_len, pc, pl);
            out_len += pl;
        }
        if (stopped_eos) { break; }
    }
    QueryPerformanceCounter(&qt1);
    const f64 ms = static_cast<f64>(qt1.QuadPart - qt0.QuadPart) * 1000.0 / qf.QuadPart;
    srv_record_metrics(ctx, &rsp, ms, gen);
    if (jp->stream) { return srv_sock_send_all(cs, tx, hl_http_format_sse_done(tx, tx_cap)); }
    const HlServerMetrics met = {ctx->model_id, cyc_sum, rsp.attn_cycles, rsp.moe_cycles,
        rsp.lm_head_cycles, ms, rsp.clk_mhz, rsp.vtcm_kib, rsp.workers_used, rsp.slab_maps,
        stopped_eos};
    return srv_sock_send_all(cs, tx, hl_http_format_completion(
        jp, &met, out_txt, out_len, n_in, gen, is_chat, tx, tx_cap));
}

static void srv_handle_get_routes(SOCKET cs, NpuServerCtx *ctx, HlHttpRoute route) noexcept {
    HL_ASSERT(cs != INVALID_SOCKET && ctx != nullptr);
    const auto *ring = reinterpret_cast<const htp_infer_ring *>(ctx->ring_ptr);
    char *tx = (ctx->http_tx_buf != nullptr) ? ctx->http_tx_buf : g_http_tx;
    const u32 tx_cap = (ctx->http_tx_buf != nullptr)
        ? ctx->http_tx_cap : static_cast<u32>(sizeof(g_http_tx));
    if (route == HL_ROUTE_HEALTH) {
        const u32 l = hl_http_format_health(ring->clk_mhz, ring->vtcm_kib, ring->active_workers,
            ring->dsp_ready != 0u, tx, tx_cap);
        (void) srv_sock_send_all(cs, tx, l);
    } else if (route == HL_ROUTE_MODELS) {
        const u32 l = hl_http_format_models(ctx->model_id, ring->clk_mhz, ring->vtcm_kib,
            tx, tx_cap);
        (void) srv_sock_send_all(cs, tx, l);
    } else if (route == HL_ROUTE_METRICS) {
        const f64 avg_tps = (ctx->total_gen_ms > 0.0)
            ? (static_cast<f64>(ctx->tokens_generated) * 1000.0 / ctx->total_gen_ms) : 0.0;
        const HlRuntimeStats st = {ctx->model_id, ctx->requests_served, ctx->tokens_generated,
            ctx->total_npu_cycles, ctx->last_step_ms, avg_tps, ctx->prefix_cache_hits,
            ctx->prefix_cache_saved_tokens, ring->clk_mhz, ring->vtcm_kib,
            ring->active_workers, ctx->last_slab_maps, ctx->num_slabs,
            ctx->last_gemv_k, ctx->last_other_k, ring->dsp_ready != 0u};
        const u32 l = hl_http_format_metrics(&st, tx, tx_cap);
        (void) srv_sock_send_all(cs, tx, l);
    } else {
        const u32 el = hl_http_format_error(404u, "Not Found", "unknown route", tx, tx_cap);
        (void) srv_sock_send_all(cs, tx, el);
    }
    HL_ASSERT(ring->magic == HTP_INFER_MAGIC);
}

static void srv_handle_client(SOCKET cs, NpuServerCtx *ctx) noexcept {
    HL_ASSERT(cs != INVALID_SOCKET && ctx != nullptr);
    char *rx = (ctx->http_rx_buf != nullptr) ? ctx->http_rx_buf : g_http_rx;
    const u32 rx_cap = (ctx->http_rx_buf != nullptr)
        ? ctx->http_rx_cap : static_cast<u32>(sizeof(g_http_rx));
    char *tx = (ctx->http_tx_buf != nullptr) ? ctx->http_tx_buf : g_http_tx;
    const u32 tx_cap = (ctx->http_tx_buf != nullptr)
        ? ctx->http_tx_cap : static_cast<u32>(sizeof(g_http_tx));
    u32 rx_len = 0u;
    HlHttpRequest req = {};
    Status ps = STATUS_TRUNCATED;
    while (rx_len + 1u < rx_cap) {
        const int cap = static_cast<int>(rx_cap - 1u - rx_len);
        const int n = recv(cs, rx + rx_len, cap, 0);
        if (n <= 0) { break; }
        rx_len += static_cast<u32>(n);
        rx[rx_len] = '\0';
        ps = hl_http_parse_request(rx, rx_len, &req);
        if (ps == STATUS_OK || ps == STATUS_INVALID_ARG) { break; }
    }
    if (ps != STATUS_OK) {
        (void) srv_sock_send_all(cs, tx,
            hl_http_format_error(400u, "Bad Request", "malformed http", tx, tx_cap));
        closesocket(cs);
        return;
    }
    if (req.method == HL_HTTP_OPTIONS) {
        (void) srv_sock_send_all(cs, tx, hl_http_format_cors_preflight(tx, tx_cap));
    } else if (req.method == HL_HTTP_GET) {
        srv_handle_get_routes(cs, ctx, req.route);
    } else if (req.route == HL_ROUTE_CHAT_COMPLETIONS && req.method == HL_HTTP_POST &&
               ctx->qwen4_bpe.loaded) {
        if (!srv_send_qwen4_chat_response(cs, ctx, req.body, req.body_len)) {
            (void) srv_sock_send_all(cs, tx,
                hl_http_format_error(400u, "Bad Request", "chat failed", tx, tx_cap));
        }
    } else if ((req.route == HL_ROUTE_COMPLETIONS || req.route == HL_ROUTE_CHAT_COMPLETIONS) &&
               req.method == HL_HTTP_POST) {
        HlInferJsonParams jp = {};
        if (hl_json_parse_infer_req(req.body, req.body_len, &jp) != STATUS_OK ||
            !srv_send_infer_response(cs, ctx, &jp, req.route == HL_ROUTE_CHAT_COMPLETIONS)) {
            (void) srv_sock_send_all(cs, tx,
                hl_http_format_error(400u, "Bad Request", "infer failed", tx, tx_cap));
        }
    } else {
        (void) srv_sock_send_all(cs, tx,
            hl_http_format_error(404u, "Not Found", "unknown route", tx, tx_cap));
    }
    HL_ASSERT(rx_len <= rx_cap);
    closesocket(cs);
}

static DWORD WINAPI srv_http_loop_thread(LPVOID arg) noexcept {
    auto *ctx = reinterpret_cast<NpuServerCtx *>(arg);
    HL_ASSERT(ctx != nullptr && ctx->listen_sock != INVALID_SOCKET);
    while (InterlockedCompareExchange(&ctx->stop_http, 0L, 0L) == 0L) {
        SOCKET cs = accept(ctx->listen_sock, nullptr, nullptr);
        if (cs == INVALID_SOCKET) { break; }
        srv_handle_client(cs, ctx);
    }
    HL_ASSERT(ctx->listen_sock != INVALID_SOCKET || ctx->stop_http != 0L);
    return 0;
}

static BOOL WINAPI srv_ctrl_handler(DWORD ctrl_type) noexcept {
    HL_ASSERT(sizeof(LONG) == 4u);
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT ||
        ctrl_type == CTRL_CLOSE_EVENT) {
        InterlockedExchange(&g_srv.stop_http, 1L);
        const SOCKET ls = g_srv.listen_sock;
        if (ls != INVALID_SOCKET) {
            g_srv.listen_sock = INVALID_SOCKET;
            closesocket(ls);
        }
        return TRUE;
    }
    return FALSE;
}

static bool srv_loopback_http_req(
    u16 port,
    const char *req_str,
    char *out_buf,
    u32 out_cap,
    u32 *out_len
) noexcept {
    HL_ASSERT(req_str != nullptr && out_buf != nullptr && out_len != nullptr);
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) { return false; }
    sockaddr_in sa = {};
    sa.sin_family = AF_INET;
    sa.sin_port = htons(port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(s, reinterpret_cast<const sockaddr *>(&sa), sizeof(sa)) != 0 ||
        !srv_sock_send_all(s, req_str, static_cast<u32>(std::strlen(req_str)))) {
        closesocket(s);
        return false;
    }
    u32 pos = 0u;
    while (pos + 1u < out_cap) {
        const int n = recv(s, out_buf + pos, static_cast<int>(out_cap - 1u - pos), 0);
        if (n <= 0) { break; }
        pos += static_cast<u32>(n);
    }
    out_buf[pos] = '\0';
    *out_len = pos;
    closesocket(s);
    HL_ASSERT(pos < out_cap);
    return pos > 0u;
}

static f64 srv_compute_nmse(const f32 *pred, const f32 *ref, u32 n) noexcept {
    HL_ASSERT(pred != nullptr && ref != nullptr && n > 0u);
    f64 err = 0.0, ref_sq = 0.0;
    for (u32 i = 0u; i < n; ++i) {
        const f64 d = static_cast<f64>(pred[i]) - static_cast<f64>(ref[i]);
        err += d * d;
        ref_sq += static_cast<f64>(ref[i]) * static_cast<f64>(ref[i]);
    }
    HL_ASSERT(err >= 0.0);
    return (ref_sq > 1e-18) ? (err / ref_sq) : err;
}

static bool srv_run_npu_int8_check(
    NpuServerCtx *ctx,
    Arena *arena,
    u8 *ref_state,
    f32 *ref_logits,
    const u8 *slabs[2],
    const f32 *npu_logits,
    bool delayed_mode
) noexcept {
    HL_ASSERT(ctx != nullptr && arena != nullptr && ref_state != nullptr);
    HL_ASSERT(ref_logits != nullptr && npu_logits != nullptr && ctx->cfg.vocab_size > 0u);
    std::memset(ref_state, 0, ctx->state_cap);
    htp_infer_req rst = {HTP_INFER_MAGIC, HTP_INFER_OP_RESET, 1u, 0u, 0u, 0u, 1u,
        ctx->cfg.flags, 0ULL, 0u, {}};
    htp_infer_req rq_i8 = {HTP_INFER_MAGIC, HTP_INFER_OP_STEP, 2u, 5u, 0u, 0u, 1u,
        ctx->cfg.flags | HTP_INFER_FLAG_INT8 | HTP_INFER_FLAG_DUMP_LOGITS, 42ULL, 0u, {}};
    htp_infer_resp npu_r = {}, ref_i8 = {};
    if (!srv_ring_call(ctx, &rst, &npu_r) || !srv_ring_call(ctx, &rq_i8, &npu_r) ||
        qwen4_ref_step_slabs(&ctx->cfg, g_srv_layers, slabs, ctx->num_slabs,
            ref_state, arena, &rq_i8, ref_logits, &ref_i8) != STATUS_OK) {
        return false;
    }
    const f64 nmse_i8 = srv_compute_nmse(npu_logits, ref_logits, ctx->cfg.vocab_size);
    std::printf("%s tok=%u ref=%u nmse=%.6e cyc=%llu slab_maps=%u\n",
        delayed_mode ? "SERVER_NPU_DELAYED_INT8_CHECK" : "SERVER_NPU_INT8_CHECK",
        npu_r.next_token_id, ref_i8.next_token_id, nmse_i8,
        static_cast<unsigned long long>(npu_r.total_cycles), npu_r.slab_maps);
    return (npu_r.next_token_id == ref_i8.next_token_id) && (nmse_i8 < 2e-3) &&
        (!delayed_mode || npu_r.slab_maps >= 8u);
}

static bool srv_run_npu_oracle_check(NpuServerCtx *ctx, bool delayed_mode) noexcept {
    HL_ASSERT(ctx != nullptr && ctx->slab_ptrs[0] != nullptr);
    Arena arena = {};
    arena_init(&arena, g_srv_arena_buf, sizeof(g_srv_arena_buf));
    auto *ref_state = static_cast<u8 *>(arena_alloc_aligned(&arena, ctx->state_cap, 128u));
    auto *ref_logits = static_cast<f32 *>(
        arena_alloc_aligned(&arena, ctx->cfg.vocab_size * 4ULL, 128u));
    std::memset(ref_state, 0, ctx->state_cap);
    htp_infer_req rst = {HTP_INFER_MAGIC, HTP_INFER_OP_RESET, 1u, 0u, 0u, 0u, 1u,
        ctx->cfg.flags, 0ULL, 0u, {}};
    htp_infer_resp npu_r = {};
    if (!srv_ring_call(ctx, &rst, &npu_r)) { return false; }
    htp_state_layout lay = {};
    htp_compute_state_layout(&ctx->cfg, &lay);
    const auto *npu_logits = reinterpret_cast<const f32 *>(
        static_cast<const u8 *>(ctx->state_ptr) + lay.logits_off);
    const u8 *slabs[2] = {
        static_cast<const u8 *>(ctx->slab_ptrs[0]),
        static_cast<const u8 *>(ctx->slab_ptrs[1])};
    bool all_ok = true;
    for (u32 p = 0u; p < 4u; ++p) {
        htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_STEP, 1u, (p * 17u + 5u) % 256u, p,
            0u, 1u, ctx->cfg.flags | HTP_INFER_FLAG_DUMP_LOGITS, 42ULL, 0u, {}};
        htp_infer_resp ref_r = {};
        if (qwen4_ref_step_slabs(&ctx->cfg, g_srv_layers, slabs, ctx->num_slabs,
                ref_state, &arena, &rq, ref_logits, &ref_r) != STATUS_OK ||
            !srv_ring_call(ctx, &rq, &npu_r)) {
            return false;
        }
        const f64 nmse = srv_compute_nmse(npu_logits, ref_logits, ctx->cfg.vocab_size);
        std::printf(
            "%s pos=%u tok=%u ref=%u nmse=%.6e clk=%u vtcm=%u cyc=%llu slab_maps=%u\n",
            delayed_mode ? "SERVER_NPU_DELAYED_STEP" : "SERVER_NPU_STEP",
            p, npu_r.next_token_id, ref_r.next_token_id, nmse, npu_r.clk_mhz,
            npu_r.vtcm_kib, static_cast<unsigned long long>(npu_r.total_cycles), npu_r.slab_maps);
        all_ok = all_ok && (npu_r.next_token_id == ref_r.next_token_id) && (nmse < 1e-4);
    }
    HL_ASSERT(lay.total_bytes > 0ULL);
    if (delayed_mode && npu_r.slab_maps < 8u) { return false; }
    return all_ok && srv_run_npu_int8_check(
        ctx, &arena, ref_state, ref_logits, slabs, npu_logits, delayed_mode);
}

static bool srv_loopback_post_json(
    u16 port,
    const char *path,
    const char *json_body,
    char *rsp,
    u32 rsp_cap,
    u32 *rlen
) noexcept {
    HL_ASSERT(path != nullptr && json_body != nullptr && rsp != nullptr && rlen != nullptr);
    char req_buf[1024] = {};
    std::snprintf(req_buf, sizeof(req_buf),
        "POST %s HTTP/1.1\r\nContent-Length: %u\r\n\r\n%s",
        path, static_cast<unsigned>(std::strlen(json_body)), json_body);
    return srv_loopback_http_req(port, req_buf, rsp, rsp_cap, rlen);
}

static bool srv_run_http_loopback_check(NpuServerCtx *ctx) noexcept {
    HL_ASSERT(ctx != nullptr);
    ctx->listen_sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    sockaddr_in sa = {};
    sa.sin_family = AF_INET;
    sa.sin_port = 0u;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (ctx->listen_sock == INVALID_SOCKET ||
        bind(ctx->listen_sock, reinterpret_cast<const sockaddr *>(&sa), sizeof(sa)) != 0 ||
        listen(ctx->listen_sock, 4) != 0) {
        return false;
    }
    int slen = static_cast<int>(sizeof(sa));
    (void) getsockname(ctx->listen_sock, reinterpret_cast<sockaddr *>(&sa), &slen);
    const u16 port = ntohs(sa.sin_port);
    ctx->stop_http = 0L;
    HANDLE h_srv = CreateThread(nullptr, 0u, srv_http_loop_thread, ctx, 0u, nullptr);
    char rsp[16384] = {};
    u32 rlen = 0u;
    bool ok = srv_loopback_http_req(
        port, "GET /health HTTP/1.1\r\n\r\n", rsp, sizeof(rsp), &rlen
    ) && std::strstr(rsp, "200 OK") && std::strstr(rsp, "\"cpu_compute\":false");
    ok = ok && srv_loopback_http_req(port, "OPTIONS /v1/chat/completions HTTP/1.1\r\n\r\n",
        rsp, sizeof(rsp), &rlen) && std::strstr(rsp, "204 No Content");
    ok = ok && srv_loopback_http_req(port, "GET /v1/models HTTP/1.1\r\n\r\n",
        rsp, sizeof(rsp), &rlen) && std::strstr(rsp, ctx->model_id);
    ok = ok && srv_loopback_post_json(port, "/v1/completions",
        "{\"prompt\":\"Hello NPU\",\"max_tokens\":3,\"ignore_eos\":true}",
        rsp, sizeof(rsp), &rlen) && std::strstr(rsp, "\"npu_clock_mhz\":");
    ok = ok && srv_loopback_post_json(port, "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"max_tokens\":3,"
        "\"stream\":true,\"ignore_eos\":true}",
        rsp, sizeof(rsp), &rlen) &&
        std::strstr(rsp, "text/event-stream") && std::strstr(rsp, "data: [DONE]");
    ok = ok && srv_loopback_http_req(port, "GET /metrics HTTP/1.1\r\n\r\n",
        rsp, sizeof(rsp), &rlen) && std::strstr(rsp, "200 OK") &&
        std::strstr(rsp, "\"requests_served\":2") && std::strstr(rsp, "\"cpu_compute\":false");
    InterlockedExchange(&ctx->stop_http, 1L);
    closesocket(ctx->listen_sock);
    ctx->listen_sock = INVALID_SOCKET;
    if (h_srv != nullptr) { (void) WaitForSingleObject(h_srv, 5000u); CloseHandle(h_srv); }
    HL_ASSERT(port > 0u);
    return ok;
}

static bool srv_start_real_mini_npu(NpuServerCtx *ctx, u64 seed) noexcept {
    HL_ASSERT(ctx != nullptr && ctx->handle != 0);
    HL_ASSERT(g_fn_rpcmem_alloc2 != nullptr);
    if (qwen4_make_real_mini_cfg(&ctx->cfg) != STATUS_OK) { return false; }
    ctx->use_bench = false;
    ctx->split_delayed = true;
    ctx->num_slabs = 2u;
    std::snprintf(ctx->model_id, sizeof(ctx->model_id), "hexlight-qwen4-real-mini-npu");
    ctx->slab_caps[0] = 16ULL * 1024ULL * 1024ULL;
    ctx->slab_caps[1] = 8ULL * 1024ULL * 1024ULL;
    ctx->slab_ptrs[0] = g_fn_rpcmem_alloc2(
        RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_CACHED, ctx->slab_caps[0]);
    ctx->slab_ptrs[1] = g_fn_rpcmem_alloc2(
        RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_CACHED, ctx->slab_caps[1]);
    ctx->state_cap = ctx->cfg.state_bytes_required;
    ctx->state_ptr = g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_CACHED, ctx->state_cap);
    ctx->ring_ptr = g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, 4096ULL);
    if (!ctx->slab_ptrs[0] || !ctx->slab_ptrs[1] || !ctx->state_ptr || !ctx->ring_ptr) {
        srv_stop_npu(ctx);
        return false;
    }
    std::memset(ctx->state_ptr, 0, ctx->state_cap);
    std::memset(ctx->ring_ptr, 0, 4096ULL);
    if (qwen4_build_real_mini_weights(&ctx->cfg, g_srv_layers, seed,
            static_cast<u8 *>(ctx->slab_ptrs[0]), ctx->slab_caps[0],
            static_cast<u8 *>(ctx->slab_ptrs[1]), ctx->slab_caps[1],
            &ctx->slab_used[0], &ctx->slab_used[1]) != STATUS_OK) {
        srv_stop_npu(ctx);
        return false;
    }
    ctx->slab_flags[0] = 1u;
    ctx->slab_flags[1] = 1u;
    if (!srv_map_and_launch_npu(ctx, true)) { srv_stop_npu(ctx); return false; }
    HL_ASSERT(ctx->num_slabs == 2u);
    return true;
}

static void srv_fill_real_mini_emb_dst(
    u32 h,
    f32 *npu_in,
    f32 *npu_pl,
    f32 *ref_in,
    f32 *ref_pl,
    u32 tok,
    u32 pos
) noexcept {
    HL_ASSERT(h == 256u && npu_in != nullptr && npu_pl != nullptr);
    u64 st = 0x9E3779B97F4A7C15ULL ^ (static_cast<u64>(tok) << 32u) ^ static_cast<u64>(pos);
    for (u32 i = 0u; i < h; ++i) {
        st ^= st >> 12u; st ^= st << 25u; st ^= st >> 27u;
        const u64 r0 = st * 0x2545F4914F6CDD1DULL;
        const i32 s0 = static_cast<i32>((r0 >> 16u) & 0xFFFFu) - 32768;
        const f32 v0 = static_cast<f32>(s0) * 3e-5f;
        st ^= st >> 12u; st ^= st << 25u; st ^= st >> 27u;
        const u64 r1 = st * 0x2545F4914F6CDD1DULL;
        const i32 s1 = static_cast<i32>((r1 >> 16u) & 0xFFFFu) - 32768;
        const f32 v1 = static_cast<f32>(s1) * 3e-5f;
        npu_in[i] = v0;
        npu_pl[i] = v1;
        if (ref_in != nullptr && ref_pl != nullptr) { ref_in[i] = v0; ref_pl[i] = v1; }
    }
    HL_ASSERT(npu_in != npu_pl);
}

static void srv_fill_real_mini_host_emb(
    NpuServerCtx *ctx,
    const htp_state_layout *lay,
    u8 *ref_state,
    u32 tok,
    u32 pos
) noexcept {
    HL_ASSERT(ctx != nullptr && lay != nullptr && ctx->state_ptr != nullptr);
    HL_ASSERT(ctx->cfg.hidden_size == 256u);
    u8 *npu_base = static_cast<u8 *>(ctx->state_ptr);
    auto *npu_in = reinterpret_cast<f32 *>(npu_base + lay->input_emb_off);
    auto *npu_pl = reinterpret_cast<f32 *>(npu_base + lay->ple_emb_off);
    auto *ref_in = (ref_state != nullptr)
        ? reinterpret_cast<f32 *>(ref_state + lay->input_emb_off) : nullptr;
    auto *ref_pl = (ref_state != nullptr)
        ? reinterpret_cast<f32 *>(ref_state + lay->ple_emb_off) : nullptr;
    srv_fill_real_mini_emb_dst(
        ctx->cfg.hidden_size, npu_in, npu_pl, ref_in, ref_pl, tok, pos);
    MemoryBarrier();
}

static bool srv_run_real_qwen4_range(
    NpuServerCtx *ctx,
    const htp_state_layout *lay,
    Arena *arena,
    u8 *ref_state,
    f32 *ref_logits,
    const u8 *slabs[2],
    u32 start_pos,
    u32 end_pos,
    u32 *io_toks,
    f32 *io_logits,
    bool verify_cmp
) noexcept {
    HL_ASSERT(ctx != nullptr && lay != nullptr && arena != nullptr);
    HL_ASSERT(start_pos < end_pos && ctx->cfg.vocab_size > 0u);
    const u32 v = ctx->cfg.vocab_size;
    const auto *npu_logits = reinterpret_cast<const f32 *>(
        static_cast<const u8 *>(ctx->state_ptr) + lay->logits_off);
    bool ok = true;
    for (u32 p = start_pos; p < end_pos; ++p) {
        const u32 tok = (p * 17u + 5u) % 256u;
        const u32 slot = p - start_pos;
        srv_fill_real_mini_host_emb(ctx, lay, ref_state, tok, p);
        htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_STEP, ctx->next_seq_id++, tok, p,
            0u, 1u, ctx->cfg.flags | HTP_INFER_FLAG_DUMP_LOGITS, 42ULL, 0u, {}};
        htp_infer_resp npu_r = {}, ref_r = {};
        if (ref_state != nullptr && ref_logits != nullptr) {
            const u64 saved_used = arena->offset_bytes;
            if (qwen4_ref_step_slabs(&ctx->cfg, g_srv_layers, slabs, ctx->num_slabs,
                    ref_state, arena, &rq, ref_logits, &ref_r) != STATUS_OK) {
                return false;
            }
            arena->offset_bytes = saved_used;
        }
        if (!srv_ring_call(ctx, &rq, &npu_r)) { return false; }
        if (ref_state != nullptr && ref_logits != nullptr) {
            const f64 nmse = srv_compute_nmse(npu_logits, ref_logits, v);
            std::printf("SERVER_REAL_QWEN4_STEP pos=%u tok=%u ref=%u nmse=%.6e clk=%u "
                "vtcm=%u cyc=%llu slab_maps=%u\n",
                p, npu_r.next_token_id, ref_r.next_token_id, nmse, npu_r.clk_mhz,
                npu_r.vtcm_kib, static_cast<unsigned long long>(npu_r.total_cycles),
                npu_r.slab_maps);
            ok = ok && (npu_r.next_token_id == ref_r.next_token_id) && (nmse < 5e-4);
        }
        if (io_toks != nullptr && io_logits != nullptr && !verify_cmp) {
            io_toks[slot] = npu_r.next_token_id;
            std::memcpy(io_logits + static_cast<u64>(slot) * v, npu_logits, v * sizeof(f32));
        } else if (io_toks != nullptr && io_logits != nullptr && verify_cmp) {
            const f32 *ref_p = io_logits + static_cast<u64>(slot) * v;
            ok = ok && (npu_r.next_token_id == io_toks[slot]) &&
                (std::memcmp(npu_logits, ref_p, v * sizeof(f32)) == 0);
        }
    }
    return ok;
}

static bool srv_run_real_qwen4_int8_check(
    NpuServerCtx *ctx,
    const htp_state_layout *lay,
    Arena *arena,
    u8 *ref_state,
    f32 *ref_logits,
    const u8 *slabs[2]
) noexcept {
    HL_ASSERT(ctx != nullptr && lay != nullptr && arena != nullptr);
    HL_ASSERT(ref_state != nullptr && ref_logits != nullptr && ctx->cfg.vocab_size > 0u);
    std::memset(ref_state, 0, ctx->state_cap);
    htp_infer_req rst = {HTP_INFER_MAGIC, HTP_INFER_OP_RESET, ctx->next_seq_id++, 0u, 0u, 0u, 1u,
        ctx->cfg.flags, 0ULL, 0u, {}};
    htp_infer_resp npu_r = {}, ref_r = {};
    if (!srv_ring_call(ctx, &rst, &npu_r)) { return false; }
    srv_fill_real_mini_host_emb(ctx, lay, ref_state, 5u, 0u);
    htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_STEP, ctx->next_seq_id++, 5u, 0u, 0u, 1u,
        ctx->cfg.flags | HTP_INFER_FLAG_INT8 | HTP_INFER_FLAG_DUMP_LOGITS, 42ULL, 0u, {}};
    const u64 saved_used = arena->offset_bytes;
    if (!srv_ring_call(ctx, &rq, &npu_r) ||
        qwen4_ref_step_slabs(&ctx->cfg, g_srv_layers, slabs, ctx->num_slabs,
            ref_state, arena, &rq, ref_logits, &ref_r) != STATUS_OK) {
        return false;
    }
    arena->offset_bytes = saved_used;
    const auto *npu_logits = reinterpret_cast<const f32 *>(
        static_cast<const u8 *>(ctx->state_ptr) + lay->logits_off);
    const f64 nmse = srv_compute_nmse(npu_logits, ref_logits, ctx->cfg.vocab_size);
    std::printf("SERVER_REAL_QWEN4_INT8_CHECK tok=%u ref=%u nmse=%.6e cyc=%llu slab_maps=%u\n",
        npu_r.next_token_id, ref_r.next_token_id, nmse,
        static_cast<unsigned long long>(npu_r.total_cycles), npu_r.slab_maps);
    return (npu_r.next_token_id == ref_r.next_token_id) && (nmse < 2e-3);
}

static bool srv_run_real_qwen4_prefill_check(
    NpuServerCtx *ctx,
    const htp_state_layout *lay,
    Arena *arena,
    u8 *ref_state,
    f32 *ref_logits,
    const u8 *slabs[2]
) noexcept {
    HL_ASSERT(ctx != nullptr && lay != nullptr && arena != nullptr && lay->pf_ws_off > 0ULL);
    HL_ASSERT(ref_state != nullptr && ref_logits != nullptr && ctx->cfg.vocab_size > 0u);
    const u32 pf_n = 9u, h = ctx->cfg.hidden_size, v = ctx->cfg.vocab_size;
    auto *m1_logits = static_cast<f32 *>(arena_alloc_aligned(arena, v * 4ULL, 128u));
    auto *pf_logits = static_cast<f32 *>(arena_alloc_aligned(arena, v * 4ULL, 128u));
    if (!m1_logits || !pf_logits) { return false; }
    std::memset(ref_state, 0, ctx->state_cap);
    htp_infer_req rst = {HTP_INFER_MAGIC, HTP_INFER_OP_RESET, ctx->next_seq_id++,
        0u, 0u, 0u, 1u, ctx->cfg.flags, 0ULL, 0u, {}};
    htp_infer_resp rsp = {};
    if (!srv_ring_call(ctx, &rst, &rsp)) { return false; }
    const auto *npu_logits = reinterpret_cast<const f32 *>(
        static_cast<const u8 *>(ctx->state_ptr) + lay->logits_off);
    u32 m1_tok = 0u, ref_tok = 0u;
    for (u32 p = 0u; p <= pf_n; ++p) {
        const u32 tok = (p * 17u + 5u) % 256u;
        srv_fill_real_mini_host_emb(ctx, lay, ref_state, tok, p);
        htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_STEP, ctx->next_seq_id++, tok, p,
            0u, 1u, ctx->cfg.flags | HTP_INFER_FLAG_INT8 | HTP_INFER_FLAG_DUMP_LOGITS,
            42ULL, 0u, {}};
        const u64 saved = arena->offset_bytes;
        if (qwen4_ref_step_slabs(&ctx->cfg, g_srv_layers, slabs, ctx->num_slabs,
                ref_state, arena, &rq, ref_logits, &rsp) != STATUS_OK) {
            return false;
        }
        arena->offset_bytes = saved;
        ref_tok = rsp.next_token_id;
        if (!srv_ring_call(ctx, &rq, &rsp)) { return false; }
        m1_tok = rsp.next_token_id;
    }
    std::memcpy(m1_logits, npu_logits, v * 4ULL);
    if (!srv_ring_call(ctx, &rst, &rsp)) { return false; }
    u8 *npu_base = static_cast<u8 *>(ctx->state_ptr);
    auto *pf_in = reinterpret_cast<f32 *>(npu_base + lay->pf_in_emb_off);
    auto *pf_pl = reinterpret_cast<f32 *>(npu_base + lay->pf_ple_emb_off);
    for (u32 m = 0u; m < pf_n; ++m) {
        const u32 tok = (m * 17u + 5u) % 256u;
        srv_fill_real_mini_emb_dst(h, pf_in + m * h, pf_pl + m * h, nullptr, nullptr, tok, m);
    }
    MemoryBarrier();
    htp_infer_req pfrq = {HTP_INFER_MAGIC, HTP_INFER_OP_PREFILL, ctx->next_seq_id++,
        0u, 0u, 0u, 1u, ctx->cfg.flags | HTP_INFER_FLAG_INT8, 42ULL, 0u, {pf_n, 0u, 0u, 0u, 0u}};
    if (!srv_ring_call(ctx, &pfrq, &rsp)) { return false; }
    srv_fill_real_mini_host_emb(ctx, lay, nullptr, (pf_n * 17u + 5u) % 256u, pf_n);
    htp_infer_req last_rq = {HTP_INFER_MAGIC, HTP_INFER_OP_STEP, ctx->next_seq_id++,
        (pf_n * 17u + 5u) % 256u, pf_n, 0u, 1u,
        ctx->cfg.flags | HTP_INFER_FLAG_INT8 | HTP_INFER_FLAG_DUMP_LOGITS, 42ULL, 0u, {}};
    if (!srv_ring_call(ctx, &last_rq, &rsp)) { return false; }
    std::memcpy(pf_logits, npu_logits, v * 4ULL);
    const f64 nmse_m1 = srv_compute_nmse(pf_logits, m1_logits, v);
    const f64 nmse_ref = srv_compute_nmse(pf_logits, ref_logits, v);
    const bool ok = (rsp.next_token_id == m1_tok) && (rsp.next_token_id == ref_tok) &&
        (nmse_m1 < 1e-4) && (nmse_ref < 2e-3);
    std::printf("SERVER_REAL_QWEN4_PREFILL_VERIFY b=%u pf_tok=%u m1_tok=%u ref_tok=%u "
        "nmse_m1=%.6e nmse_ref=%.6e cyc=%llu status=%s\n",
        pf_n, rsp.next_token_id, m1_tok, ref_tok, nmse_m1, nmse_ref,
        static_cast<unsigned long long>(pfrq.reserved[0] ? rsp.total_cycles : 0ULL),
        ok ? "PASS" : "FAIL");
    return ok;
}

static bool srv_run_real_qwen4_oracle_check(NpuServerCtx *ctx) noexcept {
    HL_ASSERT(ctx != nullptr && ctx->slab_ptrs[0] != nullptr && ctx->slab_ptrs[1] != nullptr);
    Arena arena = {};
    arena_init(&arena, g_srv_arena_buf, sizeof(g_srv_arena_buf));
    htp_state_layout lay = {};
    htp_compute_state_layout(&ctx->cfg, &lay);
    HL_ASSERT(lay.total_bytes > 0ULL && lay.logits_off > 0ULL);
    const u32 v = ctx->cfg.vocab_size;
    auto *ref_state = static_cast<u8 *>(arena_alloc_aligned(&arena, ctx->state_cap, 128u));
    auto *snap_state = static_cast<u8 *>(arena_alloc_aligned(&arena, lay.logits_off, 128u));
    auto *ref_logits = static_cast<f32 *>(arena_alloc_aligned(&arena, v * 4ULL, 128u));
    auto *save_logits = static_cast<f32 *>(arena_alloc_aligned(&arena, 5ULL * v * 4ULL, 128u));
    if (!ref_state || !snap_state || !ref_logits || !save_logits) { return false; }
    std::memset(ref_state, 0, ctx->state_cap);
    const u8 *slabs[2] = {
        static_cast<const u8 *>(ctx->slab_ptrs[0]),
        static_cast<const u8 *>(ctx->slab_ptrs[1])};
    htp_infer_req rst = {HTP_INFER_MAGIC, HTP_INFER_OP_RESET, ctx->next_seq_id++, 0u, 0u, 0u, 1u,
        ctx->cfg.flags, 0ULL, 0u, {}};
    htp_infer_req sync = {HTP_INFER_MAGIC, HTP_INFER_OP_SYNC_STATE, ctx->next_seq_id++,
        0u, 0u, 0u, 1u, ctx->cfg.flags, 0ULL, 0u, {}};
    htp_infer_resp rsp = {};
    if (!srv_ring_call(ctx, &rst, &rsp)) { return false; }
    bool ok = srv_run_real_qwen4_range(
        ctx, &lay, &arena, ref_state, ref_logits, slabs, 0u, 5u, nullptr, nullptr, false);
    if (!ok || !srv_ring_call(ctx, &sync, &rsp)) { return false; }
    MemoryBarrier();
    std::memcpy(snap_state, ctx->state_ptr, lay.logits_off);
    u32 save_toks[5] = {};
    ok = srv_run_real_qwen4_range(
        ctx, &lay, &arena, ref_state, ref_logits, slabs, 5u, 10u, save_toks, save_logits, false);
    if (!ok || !srv_ring_call(ctx, &rst, &rsp)) { return false; }
    std::memcpy(ctx->state_ptr, snap_state, lay.logits_off);
    MemoryBarrier();
    bool pfx_ok = srv_ring_call(ctx, &sync, &rsp) && srv_run_real_qwen4_range(
        ctx, &lay, &arena, nullptr, nullptr, slabs, 5u, 10u, save_toks, save_logits, true);
    std::printf("SERVER_REAL_QWEN4_PREFIX_CACHE status=%s\n", pfx_ok ? "PASS" : "FAIL");
    return ok && pfx_ok &&
        srv_run_real_qwen4_int8_check(ctx, &lay, &arena, ref_state, ref_logits, slabs) &&
        srv_run_real_qwen4_prefill_check(ctx, &lay, &arena, ref_state, ref_logits, slabs);
}

static bool srv_run_self_test(NpuServerCtx *ctx) noexcept {
    HL_ASSERT(ctx != nullptr && ctx->handle != 0);
    if (!srv_start_npu_ex(ctx, false, 6u, 6u, false, nullptr, 0xA3B4001ULL)) { return false; }
    const bool npu_ok = srv_run_npu_oracle_check(ctx, false);
    std::printf("SERVER_NPU_VERIFY status=%s\n", npu_ok ? "PASS" : "FAIL");
    const bool http_ok = npu_ok && srv_run_http_loopback_check(ctx);
    std::printf("SERVER_HTTP_TEST status=%s\n", http_ok ? "PASS" : "FAIL");
    srv_stop_npu(ctx);
    bool delayed_ok = false;
    if (http_ok && srv_start_npu_ex(ctx, false, 8u, 5u, true, nullptr, 0xB4C5002ULL)) {
        delayed_ok = srv_run_npu_oracle_check(ctx, true);
        srv_stop_npu(ctx);
    }
    std::printf("SERVER_NPU_DELAYED_VERIFY status=%s\n", delayed_ok ? "PASS" : "FAIL");
    bool real_qwen4_ok = false;
    if (delayed_ok && srv_start_real_mini_npu(ctx, 0xC5D6003ULL)) {
        real_qwen4_ok = srv_run_real_qwen4_oracle_check(ctx);
        srv_stop_npu(ctx);
    }
    std::printf("SERVER_REAL_QWEN4_VERIFY status=%s\n", real_qwen4_ok ? "PASS" : "FAIL");
    const bool all_ok = npu_ok && http_ok && delayed_ok && real_qwen4_ok;
    std::printf("SERVER_SELF_TEST status=%s\n", all_ok ? "PASS" : "FAIL");
    HL_ASSERT(ctx->slab_ptrs[0] == nullptr);
    HL_ASSERT(ctx->num_slabs == 0u);
    return all_ok;
}

static bool srv_bench_mode(NpuServerCtx *ctx, u32 extra_flags, const char *tag) noexcept {
    HL_ASSERT(ctx != nullptr && tag != nullptr);
    const u32 flags = ctx->cfg.flags | extra_flags;
    htp_infer_req rst = {HTP_INFER_MAGIC, HTP_INFER_OP_RESET, 1u, 0u, 0u, 0u, 1u,
        flags, 0ULL, 0u, {}};
    htp_infer_resp rsp = {};
    if (!srv_ring_call(ctx, &rst, &rsp)) { return false; }
    for (u32 w = 0u; w < 2u; ++w) {
        htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_STEP, 1u, w + 1u, w, 0u, 1u,
            flags, 42ULL, 0u, {}};
        if (!srv_ring_call(ctx, &rq, &rsp)) { return false; }
    }
    LARGE_INTEGER qf = {}, qt0 = {}, qt1 = {};
    QueryPerformanceFrequency(&qf);
    QueryPerformanceCounter(&qt0);
    u64 cyc = 0ULL, attn = 0ULL, moe = 0ULL, lmh = 0ULL, gk = 0ULL, ok = 0ULL;
    for (u32 s = 0u; s < 8u; ++s) {
        htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_STEP, 1u, (s * 7u + 3u) % 4096u,
            s + 2u, 0u, 1u, flags, 42ULL, 0u, {}};
        if (!srv_ring_call(ctx, &rq, &rsp)) { return false; }
        cyc += rsp.total_cycles; attn += rsp.attn_cycles;
        moe += rsp.moe_cycles; lmh += rsp.lm_head_cycles;
        gk += rsp.reserved & 0xFFFFFFFFULL;
        ok += rsp.reserved >> 32u;
    }
    QueryPerformanceCounter(&qt1);
    const f64 ms_step = static_cast<f64>(qt1.QuadPart - qt0.QuadPart) * 1000.0 /
        (8.0 * static_cast<f64>(qf.QuadPart));
    const f64 ms_40l_est = (ms_step - (ms_step * (static_cast<f64>(lmh) / cyc))) * 10.0 +
        (ms_step * (static_cast<f64>(lmh) / cyc)) * (248320.0 / 4096.0);
    const f64 tps_40l = (ms_40l_est > 0.0) ? (1000.0 / ms_40l_est) : 0.0;
    std::printf(
        "%s slab_mib=%.1f clk=%uMHz vtcm=%uKiB step_ms=%.2f "
        "cyc=%llu(attn=%llu,moe=%llu,lmh=%llu,gemv_k=%llu,other_k=%llu) est_qwen4_40l_tok_s=%.2f\n",
        tag, static_cast<f64>(ctx->slab_used[0] + ctx->slab_used[1]) / (1024.0 * 1024.0),
        rsp.clk_mhz, rsp.vtcm_kib, ms_step, static_cast<unsigned long long>(cyc / 8ULL),
        static_cast<unsigned long long>(attn / 8ULL), static_cast<unsigned long long>(moe / 8ULL),
        static_cast<unsigned long long>(lmh / 8ULL), static_cast<unsigned long long>(gk / 8ULL),
        static_cast<unsigned long long>(ok / 8ULL), tps_40l);
    HL_ASSERT(cyc > 0ULL);
    return true;
}

static bool srv_run_bench(NpuServerCtx *ctx) noexcept {
    HL_ASSERT(ctx != nullptr && ctx->handle != 0);
    if (!srv_start_npu_ex(ctx, true, 6u, 6u, false, nullptr, 0x551199ULL)) { return false; }
    const bool f32_ok = srv_bench_mode(ctx, 0u, "SERVER_BENCH_4L");
    const bool i8_ok = f32_ok && srv_bench_mode(ctx, HTP_INFER_FLAG_INT8, "SERVER_BENCH_4L_INT8");
    srv_stop_npu(ctx);
    bool mix_ok = false;
    if (i8_ok && srv_start_npu_ex(ctx, true, 8u, 5u, false, nullptr, 0x6622AAULL)) {
        mix_ok = srv_bench_mode(ctx, 0u, "SERVER_BENCH_4L_MIXED") &&
            srv_bench_mode(ctx, HTP_INFER_FLAG_INT8, "SERVER_BENCH_4L_MIXED_INT8");
        srv_stop_npu(ctx);
    }
    if (mix_ok && srv_start_npu_ex(ctx, true, 10u, 8u, false, nullptr, 0x7733BBULL)) {
        mix_ok = srv_bench_mode(ctx, 0u, "SERVER_BENCH_4L_V3_24GB") &&
            srv_bench_mode(ctx, HTP_INFER_FLAG_INT8, "SERVER_BENCH_4L_V3_24GB_INT8");
        srv_stop_npu(ctx);
    }
    HL_ASSERT(ctx->slab_ptrs[0] == nullptr);
    return mix_ok;
}

static const char *srv_prof_name(u32 idx) noexcept {
    static const char *const k_names[HTP_PROF_MAX] = {
        "STEP_TOTAL", "HVX_LOCK", "EMBED_CPY", "ATTN_RMSNORM", "GDN_PROJ0",
        "GDN_AB_F32", "GDN_CONV", "GDN_HEADS", "GDN_OUT_PROJ", "QSA_PROJ0",
        "QSA_PROJ1", "QSA_ROPE_TBL", "QSA_PREP", "QSA_HEADS", "QSA_OUT_PROJ",
        "ATTN_RES_ADD", "FFN_RMSNORM", "SHARED_GATE", "SHARED_UP", "SHARED_SILU",
        "SHARED_DOWN", "ROUTER_F32", "ROUTER_TOPK", "MOE_DISPATCH", "FINAL_RMSNORM",
        "LM_HEAD_GEMV", "LM_HEAD_ARGMAX", "GEMV_X_ROT", "GEMV_X_KVECS", "GEMV_BAR1",
        "GEMV_UDMA_COLD", "GEMV_UDMA_LAUNCH", "GEMV_UDMA_WAIT", "GEMV_EVAL_ST",
        "GEMV_REDUCE", "GEMV_BAR2", "GEMV_OUT_FWHT", "MOE_GATE_PROJ", "MOE_UP_PROJ",
        "MOE_SILU", "MOE_DOWN_PROJ", "MOE_AXPY", "MOE_BAR_REDUCE", "MOE_UDMA_WAIT",
        "MOE_EVAL_ST", "MOE_REDUCE", "GDN_UDMA_RD", "GDN_COMPUTE", "GDN_UDMA_WR",
        "GDN_POST", "F32_UDMA_WAIT", "F32_DOT_HVX", "DISPATCH_CALLS",
        "HC_MIX", "HC_NORM", "HC_DOWN", "HC_UP", "HC_COMB_INJ",
        "HC_APPLY", "PLE_TOTAL", "QSA_INDEXER", "SLAB_MAP", "SHARED_GATE_W"
    };
    HL_ASSERT(idx < HTP_PROF_MAX);
    HL_ASSERT(sizeof(htp_prof_data) == 1024u);
    return (k_names[idx] != nullptr) ? k_names[idx] : "UNUSED";
}

static void srv_print_prof_table(
    const char *tag,
    const htp_prof_data *sum,
    u32 n_steps,
    u32 clk_mhz,
    f64 step_ms
) noexcept {
    HL_ASSERT(tag != nullptr && sum != nullptr && n_steps > 0u && clk_mhz > 0u);
    const f64 n = static_cast<f64>(n_steps);
    const f64 tot_cyc = static_cast<f64>(sum->cyc[HTP_PROF_STEP_TOTAL]) / n;
    std::printf("\n=== %s step_ms=%.3f clk=%uMHz total_cyc=%.0f (%.1fus) ===\n",
        tag, step_ms, clk_mhz, tot_cyc, tot_cyc / static_cast<f64>(clk_mhz));
    for (u32 i = 0u; i < HTP_PROF_MAX; ++i) {
        if (sum->cyc[i] == 0ULL && sum->cnt[i] == 0u) { continue; }
        const f64 acyc = static_cast<f64>(sum->cyc[i]) / n;
        const f64 aus = acyc / static_cast<f64>(clk_mhz);
        const f64 pct = (tot_cyc > 0.0) ? (100.0 * acyc / tot_cyc) : 0.0;
        const f64 acnt = static_cast<f64>(sum->cnt[i]) / n;
        const f64 aaux = static_cast<f64>(sum->aux[i]) / n;
        const f64 cpa = (aaux > 0.0) ? (acyc / aaux) : 0.0;
        std::printf("  %-18s cyc=%9.0f us=%7.1f pct=%5.2f%% cnt=%7.1f aux=%8.1f cyc/u=%7.1f\n",
            srv_prof_name(i), acyc, aus, pct, acnt, aaux, cpa);
    }
    HL_ASSERT(tot_cyc >= 0.0);
}

static bool srv_profile_mode(NpuServerCtx *ctx, u32 extra_flags, const char *tag) noexcept {
    HL_ASSERT(ctx != nullptr && tag != nullptr);
    const u32 flags = ctx->cfg.flags | extra_flags | HTP_INFER_FLAG_PROFILE;
    htp_infer_req rst = {HTP_INFER_MAGIC, HTP_INFER_OP_RESET, 1u, 0u, 0u, 0u, 1u,
        flags, 0ULL, 0u, {}};
    htp_infer_resp rsp = {};
    if (!srv_ring_call(ctx, &rst, &rsp)) { return false; }
    for (u32 w = 0u; w < 2u; ++w) {
        htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_STEP, 1u, w + 1u, w, 0u, 1u,
            flags, 42ULL, 0u, {}};
        if (!srv_ring_call(ctx, &rq, &rsp)) { return false; }
    }
    htp_state_layout lay = {};
    htp_compute_state_layout(&ctx->cfg, &lay);
    const auto *prof_src = reinterpret_cast<const htp_prof_data *>(
        static_cast<const u8 *>(ctx->state_ptr) + lay.logits_off);
    htp_prof_data sum = {};
    LARGE_INTEGER qf = {}, qt0 = {}, qt1 = {};
    QueryPerformanceFrequency(&qf);
    QueryPerformanceCounter(&qt0);
    for (u32 s = 0u; s < 8u; ++s) {
        htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_STEP, 1u, (s * 7u + 3u) % 4096u,
            s + 2u, 0u, 1u, flags, 42ULL, 0u, {}};
        if (!srv_ring_call(ctx, &rq, &rsp)) { return false; }
        for (u32 i = 0u; i < HTP_PROF_MAX; ++i) {
            sum.cyc[i] += prof_src->cyc[i];
            sum.cnt[i] += prof_src->cnt[i];
            sum.aux[i] += prof_src->aux[i];
        }
    }
    QueryPerformanceCounter(&qt1);
    const f64 ms_step = static_cast<f64>(qt1.QuadPart - qt0.QuadPart) * 1000.0 /
        (8.0 * static_cast<f64>(qf.QuadPart));
    srv_print_prof_table(tag, &sum, 8u, rsp.clk_mhz, ms_step);
    HL_ASSERT(sum.cyc[HTP_PROF_STEP_TOTAL] > 0ULL);
    return true;
}

static bool srv_run_profile_ops(NpuServerCtx *ctx) noexcept {
    HL_ASSERT(ctx != nullptr && ctx->handle != 0);
    if (!srv_start_npu_ex(ctx, true, 6u, 6u, false, nullptr, 0x551199ULL)) { return false; }
    bool ok = srv_profile_mode(ctx, 0u, "PROF_4L_FP32");
    ok = ok && srv_profile_mode(ctx, HTP_INFER_FLAG_INT8, "PROF_4L_INT8");
    ok = ok && srv_profile_mode(ctx, HTP_INFER_FLAG_NO_SHARED_XC, "PROF_4L_FP32_NOSHXC");
    ok = ok && srv_profile_mode(
        ctx, HTP_INFER_FLAG_INT8 | HTP_INFER_FLAG_NO_SHARED_XC, "PROF_4L_INT8_NOSHXC");
    srv_stop_npu(ctx);
    if (ok && srv_start_npu_ex(ctx, true, 8u, 5u, false, nullptr, 0x6622AAULL)) {
        ok = ok && srv_profile_mode(ctx, 0u, "PROF_4L_MIXED_FP32");
        ok = ok && srv_profile_mode(ctx, HTP_INFER_FLAG_INT8, "PROF_4L_MIXED_INT8");
        srv_stop_npu(ctx);
    }
    HL_ASSERT(ctx->slab_ptrs[0] == nullptr);
    return ok;
}

static u32 srv_parse_token_csv(const char *csv, u32 *out_toks, u32 max_toks) noexcept {
    HL_ASSERT(csv != nullptr && out_toks != nullptr && max_toks > 0u);
    u32 n = 0u;
    const char *p = csv;
    while (*p != '\0' && n < max_toks) {
        while (*p == ',' || *p == ' ' || *p == '\t') { ++p; }
        if (*p == '\0') { break; }
        char *endp = nullptr;
        const unsigned long v = std::strtoul(p, &endp, 10);
        if (endp == p) { return 0u; }
        out_toks[n++] = static_cast<u32>(v);
        p = endp;
    }
    HL_ASSERT(n <= max_toks);
    return n;
}

static bool srv_run_smoke_cpu_check(
    NpuServerCtx *ctx,
    const u32 *in_toks,
    u32 n_in
) noexcept {
    HL_ASSERT(ctx != nullptr && in_toks != nullptr && n_in > 0u);
    HL_ASSERT(ctx->state_ptr != nullptr && ctx->cfg.vocab_size > 0u);
    htp_state_layout lay = {};
    htp_compute_state_layout(&ctx->cfg, &lay);
    const u32 v = ctx->cfg.vocab_size;
    const u64 arena_cap = 128ULL * 1024ULL * 1024ULL;
    auto *ref_state = static_cast<u8 *>(
        VirtualAlloc(nullptr, ctx->state_cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    auto *arena_mem = static_cast<u8 *>(
        VirtualAlloc(nullptr, arena_cap, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    auto *ref_logits = static_cast<f32 *>(VirtualAlloc(
        nullptr, static_cast<u64>(v) * 4ULL, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!ref_state || !arena_mem || !ref_logits) {
        if (ref_state) { VirtualFree(ref_state, 0u, MEM_RELEASE); }
        if (arena_mem) { VirtualFree(arena_mem, 0u, MEM_RELEASE); }
        if (ref_logits) { VirtualFree(ref_logits, 0u, MEM_RELEASE); }
        return false;
    }
    Arena arena = {};
    arena_init(&arena, arena_mem, arena_cap);
    const u8 *slabs[HTP_INFER_MAX_SLABS] = {};
    for (u32 i = 0u; i < ctx->num_slabs; ++i) {
        slabs[i] = static_cast<const u8 *>(ctx->slab_ptrs[i]);
    }
    Qwen4NgramState ref_ng = {};
    qwen4_ngram_reset(&ref_ng, ctx->host_files.ngram_meta.eos_token_id);
    qwen4_ngram_reset(&ctx->ng_state, ctx->host_files.ngram_meta.eos_token_id);
    const auto *npu_logits = reinterpret_cast<const f32 *>(
        static_cast<const u8 *>(ctx->state_ptr) + lay.logits_off);
    bool ok = true;
    for (u32 p = 0u; p < n_in; ++p) {
        auto *ref_in = reinterpret_cast<f32 *>(ref_state + lay.input_emb_off);
        auto *ref_pl = reinterpret_cast<f32 *>(ref_state + lay.ple_emb_off);
        if (!qwen4_host_lookup_embed_and_ple(
                &ctx->host_files, &ref_ng, in_toks[p], ref_in, ref_pl)) {
            ok = false;
            break;
        }
        htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_STEP, p + 1u, in_toks[p], p, 0u, 1u,
            ctx->cfg.flags | HTP_INFER_FLAG_DUMP_LOGITS, 42ULL, 0u, {}};
        htp_infer_resp npu_r = {}, ref_r = {};
        const u64 saved = arena.offset_bytes;
        if (qwen4_ref_step_slabs(&ctx->cfg, g_srv_layers, slabs, ctx->num_slabs,
                ref_state, &arena, &rq, ref_logits, &ref_r) != STATUS_OK ||
            !srv_step_token(ctx, in_toks[p], p, 0u, 1u, HTP_INFER_FLAG_DUMP_LOGITS, 42ULL,
                &npu_r)) {
            ok = false;
            break;
        }
        arena.offset_bytes = saved;
        const f64 nmse = srv_compute_nmse(npu_logits, ref_logits, v);
        std::printf("QWEN4_CPU_CHECK pos=%u npu=%u ref=%u nmse=%.6e cyc=%llu\n", p,
            npu_r.next_token_id, ref_r.next_token_id, nmse,
            static_cast<unsigned long long>(npu_r.total_cycles));
        ok = ok && (npu_r.next_token_id == ref_r.next_token_id) && (nmse < 5e-3);
    }
    VirtualFree(ref_state, 0u, MEM_RELEASE);
    VirtualFree(arena_mem, 0u, MEM_RELEASE);
    VirtualFree(ref_logits, 0u, MEM_RELEASE);
    HL_ASSERT(arena.offset_bytes == 0ULL);
    return ok;
}

static void srv_accum_prof_chunk(const htp_prof_data *src, htp_prof_data *dst) noexcept {
    HL_ASSERT(src != nullptr && dst != nullptr);
    srv_full_barrier();
    for (u32 i = 0u; i < HTP_PROF_MAX; ++i) {
        dst->cyc[i] += src->cyc[i];
        dst->cnt[i] += src->cnt[i];
        dst->aux[i] += src->aux[i];
    }
    HL_ASSERT(HTP_PROF_MAX == 64u);
}

static inline f64 srv_qpc_ms(LARGE_INTEGER qf, LARGE_INTEGER t0, LARGE_INTEGER t1) noexcept {
    HL_ASSERT(qf.QuadPart > 0 && t1.QuadPart >= t0.QuadPart);
    return static_cast<f64>(t1.QuadPart - t0.QuadPart) * 1000.0 / static_cast<f64>(qf.QuadPart);
}

struct SrvMtpGenStats {
    u32 cycles;
    u32 accepted;
    u32 d1_hits;
    u32 draft_calls;
    u32 verify_calls;
    u32 rb_calls;
    f64 draft_ms;
    f64 verify_ms;
    f64 rollback_ms;
};

static bool srv_smoke_mtp_cycle(
    NpuServerCtx *ctx,
    const SrvCliOpts *opt,
    u32 k_lim,
    u32 eos_id,
    u32 *cur_tok,
    u32 *pos,
    u32 *out_toks,
    u32 *gen,
    u32 lim,
    const htp_prof_data *prof_src,
    htp_prof_data *prof_draft,
    htp_prof_data *prof_verify,
    SrvMtpGenStats *st,
    htp_infer_resp *rsp,
    bool *stop_out
) noexcept {
    HL_ASSERT(ctx != nullptr && opt != nullptr && st != nullptr && rsp != nullptr);
    HL_ASSERT(*pos >= 1u && k_lim >= 1u && k_lim <= HTP_MTP_MAX_DRAFT);
    const u32 ef = opt->smoke_profile ? HTP_INFER_FLAG_PROFILE : 0u;
    u32 drafts[HTP_MTP_MAX_VERIFY] = {}, verify_toks[HTP_MTP_MAX_VERIFY] = {};
    drafts[0] = *cur_tok;
    u32 k_used = 0u, d_in = *cur_tok;
    const u32 pos0 = *pos;
    LARGE_INTEGER qf = {}, ta = {}, tb = {};
    QueryPerformanceFrequency(&qf);
    QueryPerformanceCounter(&ta);
    for (u32 d = 0u; d < k_lim; ++d) {
        if (!srv_mtp_draft_step(ctx, d_in, pos0 - 1u + d, d, ef, rsp)) { return false; }
        if (opt->smoke_profile) { srv_accum_prof_chunk(prof_src, prof_draft); }
        st->draft_calls += 1u;
        d_in = rsp->next_token_id;
        drafts[1u + d] = d_in;
        k_used += 1u;
        if (d_in == eos_id) { break; }
    }
    QueryPerformanceCounter(&tb);
    st->draft_ms += srv_qpc_ms(qf, ta, tb);
    Qwen4NgramState ng_snap = {};
    if (!srv_mtp_verify_batch(ctx, drafts, 1u + k_used, pos0, ef, &ng_snap, verify_toks, rsp)) {
        return false;
    }
    if (opt->smoke_profile) { srv_accum_prof_chunk(prof_src, prof_verify); }
    st->verify_calls += 1u;
    QueryPerformanceCounter(&ta);
    st->verify_ms += srv_qpc_ms(qf, tb, ta);
    u32 n_acc = 0u;
    while (n_acc < k_used && verify_toks[n_acc] == drafts[1u + n_acc]) { n_acc += 1u; }
    const u32 a = n_acc + 1u;
    if (!srv_mtp_rollback(ctx, pos0, a, 1u + k_used, drafts, &ng_snap, 0u, rsp)) {
        return false;
    }
    QueryPerformanceCounter(&tb);
    st->rollback_ms += srv_qpc_ms(qf, ta, tb);
    st->rb_calls += 1u;
    st->cycles += 1u;
    st->accepted += n_acc;
    if (n_acc >= 1u) { st->d1_hits += 1u; }
    *pos = pos0 + a;
    for (u32 j = 1u; j <= n_acc; ++j) {
        out_toks[(*gen)++] = drafts[j];
        if (drafts[j] == eos_id || *gen >= lim) { *stop_out = true; return true; }
    }
    *cur_tok = verify_toks[n_acc];
    *stop_out = (*pos >= ctx->cfg.max_seq_len);
    return true;
}

static void srv_smoke_print_summary(
    NpuServerCtx *ctx,
    const SrvCliOpts *opt,
    const u32 out_toks[256],
    u32 gen,
    f64 g_ms,
    f64 prefill_ms,
    u32 clk_mhz,
    u32 prof_cnt,
    const htp_prof_data *prof_sum,
    const htp_prof_data *prof_draft,
    const htp_prof_data *prof_verify,
    const SrvMtpGenStats *mtp_st
) noexcept {
    HL_ASSERT(ctx != nullptr && opt != nullptr && out_toks != nullptr);
    HL_ASSERT(gen <= 256u && prof_sum != nullptr && mtp_st != nullptr);
    const f64 tok_s = (g_ms > 0.0) ? (static_cast<f64>(gen) * 1000.0 / g_ms) : 0.0;
    std::printf("QWEN4_SMOKE_IDS=");
    for (u32 i = 0u; i < gen; ++i) { std::printf("%s%u", (i > 0u) ? "," : "", out_toks[i]); }
    std::printf("\nQWEN4_SMOKE_SUMMARY gen=%u ms=%.2f tok_s=%.2f prefill_ms=%.2f clk=%u "
        "ng_disk=%llu ng_hit=%llu\nQWEN4_HOST_NGRAM_MS gen_ng_ms=%.3f per_step_ms=%.3f\n",
        gen, g_ms, tok_s, prefill_ms, clk_mhz,
        static_cast<unsigned long long>(ctx->host_files.ngram_disk_reads),
        static_cast<unsigned long long>(ctx->host_files.ngram_cache_hits),
        ctx->host_ngram_ms, (prof_cnt > 0u) ? (ctx->host_ngram_ms / prof_cnt) : 0.0);
    if (ctx->mtp_k > 0u && mtp_st->cycles > 0u) {
        const f64 cyc_d = static_cast<f64>(mtp_st->cycles);
        std::printf(
            "QWEN4_MTP_SUMMARY k=%u flags=%u cycles=%u committed=%u accepted=%u "
            "avg_accept=%.3f d1_acc=%.1f%% draft_ms=%.2f verify_ms=%.2f rollback_ms=%.2f "
            "tok_s=%.2f\n",
            ctx->mtp_k, ctx->mtp_flags, mtp_st->cycles, gen, mtp_st->accepted,
            static_cast<f64>(gen) / cyc_d, 100.0 * static_cast<f64>(mtp_st->d1_hits) / cyc_d,
            mtp_st->draft_ms, mtp_st->verify_ms, mtp_st->rollback_ms, tok_s);
    }
    if (opt->smoke_profile && prof_cnt > 0u) {
        srv_print_prof_table("QWEN4_40L_PROFILE", prof_sum, prof_cnt, clk_mhz, g_ms / prof_cnt);
    }
    if (opt->smoke_profile && mtp_st->draft_calls > 0u) {
        srv_print_prof_table("QWEN4_MTP_DRAFT_PROFILE", prof_draft, mtp_st->draft_calls,
            clk_mhz, mtp_st->draft_ms / mtp_st->draft_calls);
    }
    if (opt->smoke_profile && mtp_st->verify_calls > 0u) {
        srv_print_prof_table("QWEN4_MTP_VERIFY_PROFILE", prof_verify, mtp_st->verify_calls,
            clk_mhz, mtp_st->verify_ms / mtp_st->verify_calls);
    }
}

static bool srv_smoke_run_gen(
    NpuServerCtx *ctx,
    const SrvCliOpts *opt,
    u32 cur_tok,
    u32 pos,
    f64 prefill_ms,
    htp_infer_resp *rsp
) noexcept {
    HL_ASSERT(ctx != nullptr && opt != nullptr && rsp != nullptr);
    u32 out_toks[256] = {}, gen = 0u, prof_cnt = 0u;
    const u32 lim = (opt->smoke_gen < 256u) ? opt->smoke_gen : 256u;
    const u32 ef = opt->smoke_profile ? HTP_INFER_FLAG_PROFILE : 0u;
    const u32 eos_id = ctx->host_files.ngram_meta.eos_token_id;
    htp_state_layout lay = {};
    htp_compute_state_layout(&ctx->cfg, &lay);
    const auto *prof_src = reinterpret_cast<const htp_prof_data *>(
        static_cast<const u8 *>(ctx->state_ptr) + lay.logits_off);
    htp_prof_data prof_sum = {}, prof_draft = {}, prof_verify = {};
    SrvMtpGenStats mtp_st = {};
    ctx->host_ngram_ms = 0.0;
    LARGE_INTEGER qf = {}, t1 = {}, t2 = {};
    QueryPerformanceFrequency(&qf);
    QueryPerformanceCounter(&t1);
    bool ok = true;
    if (ctx->mtp_k > 0u) {
        bool stop_now = false;
        while (gen < lim && ok && !stop_now) {
            out_toks[gen++] = cur_tok;
            if (cur_tok == eos_id || gen >= lim || pos >= ctx->cfg.max_seq_len) { break; }
            const u32 rem_g = lim - gen, rem_s = ctx->cfg.max_seq_len - pos;
            const u32 rem = (rem_g < rem_s) ? rem_g : rem_s;
            u32 k_lim = (rem > 1u) ? (rem - 1u) : 0u;
            if (k_lim > ctx->mtp_k) { k_lim = ctx->mtp_k; }
            if (k_lim == 0u) {
                ok = srv_step_token(ctx, cur_tok, pos++, 0u, 1u, ef, 42ULL, rsp);
                cur_tok = rsp->next_token_id;
            } else {
                ok = srv_smoke_mtp_cycle(ctx, opt, k_lim, eos_id, &cur_tok, &pos, out_toks,
                    &gen, lim, prof_src, &prof_draft, &prof_verify, &mtp_st, rsp, &stop_now);
            }
        }
    } else {
        for (u32 g = 0u; g < lim && pos < ctx->cfg.max_seq_len && ok; ++g) {
            out_toks[gen++] = cur_tok;
            if (cur_tok == eos_id) { break; }
            ok = srv_step_token(ctx, cur_tok, pos++, 0u, 1u, ef, 42ULL, rsp);
            if (ok && opt->smoke_profile) {
                srv_accum_prof_chunk(prof_src, &prof_sum);
                prof_cnt += 1u;
            }
            cur_tok = rsp->next_token_id;
        }
    }
    QueryPerformanceCounter(&t2);
    srv_smoke_print_summary(ctx, opt, out_toks, gen, srv_qpc_ms(qf, t1, t2), prefill_ms,
        rsp->clk_mhz, prof_cnt, &prof_sum, &prof_draft, &prof_verify, &mtp_st);
    HL_ASSERT(gen <= 256u);
    return ok && (gen > 0u);
}

static bool srv_smoke_prompt_real(
    NpuServerCtx *ctx,
    const SrvCliOpts *opt,
    const u32 *in_toks,
    u32 n_in
) noexcept {
    HL_ASSERT(ctx != nullptr && opt != nullptr && in_toks != nullptr && n_in > 0u);
    htp_infer_req rst = {HTP_INFER_MAGIC, HTP_INFER_OP_RESET, ctx->next_seq_id++,
        0u, 0u, 0u, 1u, ctx->cfg.flags, 0ULL, 0u, {}};
    htp_infer_resp rsp = {};
    if (!srv_ring_call(ctx, &rst, &rsp)) { return false; }
    bool ok = true;
    if (opt->smoke_verify_cpu) {
        ok = srv_run_smoke_cpu_check(ctx, in_toks, n_in);
        std::printf("QWEN4_CPU_VERIFY status=%s\n", ok ? "PASS" : "FAIL");
        if (!ok || !srv_ring_call(ctx, &rst, &rsp)) { return false; }
    }
    qwen4_ngram_reset(&ctx->ng_state, ctx->host_files.ngram_meta.eos_token_id);
    ctx->host_ngram_ms = 0.0;
    LARGE_INTEGER qf = {}, t0 = {}, t1 = {};
    QueryPerformanceFrequency(&qf);
    QueryPerformanceCounter(&t0);
    u64 p_cyc = 0ULL;
    const u32 last_in = (n_in <= ctx->cfg.max_seq_len) ? (n_in - 1u) : (ctx->cfg.max_seq_len - 1u);
    ok = ok && srv_prefill_range(ctx, in_toks, 0u, last_in, 0u, &p_cyc, &rsp);
    ok = ok && srv_step_token(ctx, in_toks[last_in], last_in, 0u, 1u, 0u, 42ULL, &rsp);
    const u32 cur_tok = rsp.next_token_id, pos = last_in + 1u;
    p_cyc += rsp.total_cycles;
    QueryPerformanceCounter(&t1);
    const f64 p_ms = srv_qpc_ms(qf, t0, t1);
    std::printf("QWEN4_PREFILL n=%u ms=%.2f tok_s=%.2f cyc=%llu clk=%u ng_disk=%llu "
        "ng_hit=%llu prefill_ng_ms=%.3f\n", n_in, p_ms,
        static_cast<f64>(n_in) * 1000.0 / p_ms, static_cast<unsigned long long>(p_cyc),
        rsp.clk_mhz, static_cast<unsigned long long>(ctx->host_files.ngram_disk_reads),
        static_cast<unsigned long long>(ctx->host_files.ngram_cache_hits), ctx->host_ngram_ms);
    HL_ASSERT(n_in <= 512u);
    return ok && srv_smoke_run_gen(ctx, opt, cur_tok, pos, p_ms, &rsp);
}

static bool srv_bench_one_n(
    NpuServerCtx *ctx,
    const SrvCliOpts *opt,
    u32 n_tok,
    bool do_warm
) noexcept {
    HL_ASSERT(ctx != nullptr && opt != nullptr && n_tok >= 1u);
    static const u32 k_pat[21] = {
        248045u, 846u, 198u, 3710u, 369u, 279u, 6511u, 314u, 9338u, 30u, 21134u,
        303u, 799u, 2716u, 11316u, 13u, 248046u, 198u, 248045u, 74455u, 198u
    };
    auto *toks = static_cast<u32 *>(VirtualAlloc(nullptr, static_cast<u64>(n_tok) * sizeof(u32),
        MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!toks) { return false; }
    for (u32 i = 0u; i < n_tok; ++i) { toks[i] = k_pat[i % 21u]; }
    htp_state_layout lay = {};
    htp_compute_state_layout(&ctx->cfg, &lay);
    const auto *prof_src = reinterpret_cast<const htp_prof_data *>(
        static_cast<const u8 *>(ctx->state_ptr) + lay.logits_off);
    htp_infer_req rst = {HTP_INFER_MAGIC, HTP_INFER_OP_RESET, ctx->next_seq_id++,
        0u, 0u, 0u, 1u, ctx->cfg.flags, 0ULL, 0u, {}};
    htp_infer_resp rsp = {};
    bool ok = srv_ring_call(ctx, &rst, &rsp);
    if (ok && do_warm) {
        const u32 warm = (n_tok > 16u) ? 16u : ((n_tok > 1u) ? (n_tok - 1u) : 1u);
        ok = ((warm < n_tok) ? srv_prefill_range(ctx, toks, 0u, warm, 0u, nullptr, &rsp)
            : srv_step_token(ctx, toks[0], 0u, 0u, 1u, HTP_INFER_FLAG_SKIP_LM_HEAD, 42ULL, &rsp)) &&
            srv_ring_call(ctx, &rst, &rsp);
    }
    qwen4_ngram_reset(&ctx->ng_state, ctx->host_files.ngram_meta.eos_token_id);
    ctx->host_ngram_ms = 0.0;
    htp_prof_data prof_sum = {};
    u32 prof_calls = 0u;
    u64 cyc_sum = 0ULL;
    LARGE_INTEGER qf = {}, t0 = {}, t1 = {};
    QueryPerformanceFrequency(&qf);
    QueryPerformanceCounter(&t0);
    const u32 last_in = n_tok - 1u;
    if (ok && opt->smoke_profile) {
        for (u32 p = 0u; p < last_in && ok;) {
            const u32 ch = (last_in - p < lay.pf_max_b) ? (last_in - p) : lay.pf_max_b;
            ok = (ch >= 2u) ? srv_prefill_chunk(ctx, toks + p, ch, p,
                HTP_INFER_FLAG_PROFILE, &toks[p + ch], &rsp)
                : srv_step_token(ctx, toks[p], p, 0u, 1u,
                      HTP_INFER_FLAG_SKIP_LM_HEAD | HTP_INFER_FLAG_PROFILE, 42ULL, &rsp);
            if (ok) {
                srv_accum_prof_chunk(prof_src, &prof_sum);
                prof_calls += 1u;
                cyc_sum += rsp.total_cycles;
            }
            p += (ch >= 2u) ? ch : 1u;
        }
    } else if (ok) {
        ok = srv_prefill_range(ctx, toks, 0u, last_in, 0u, &cyc_sum, &rsp);
    }
    const u32 lfl = opt->smoke_profile ? HTP_INFER_FLAG_PROFILE : 0u;
    ok = ok && srv_step_token(ctx, toks[last_in], last_in, 0u, 1u, lfl, 42ULL, &rsp);
    cyc_sum += rsp.total_cycles;
    QueryPerformanceCounter(&t1);
    const f64 ms = srv_qpc_ms(qf, t0, t1);
    std::printf("QWEN4_PREFILL_BENCH n=%u ms=%.2f tok_s=%.2f cyc=%llu clk=%u ng_ms=%.3f\n",
        n_tok, ms, (ms > 0.0) ? (static_cast<f64>(n_tok) * 1000.0 / ms) : 0.0,
        static_cast<unsigned long long>(cyc_sum), rsp.clk_mhz, ctx->host_ngram_ms);
    if (ok && opt->smoke_profile && prof_calls > 0u) {
        srv_print_prof_table("QWEN4_PREFILL_PROFILE", &prof_sum, prof_calls,
            rsp.clk_mhz, ms / prof_calls);
    }
    VirtualFree(toks, 0u, MEM_RELEASE);
    HL_ASSERT(n_tok <= ctx->cfg.max_seq_len);
    return ok;
}

static bool srv_run_real_batch(NpuServerCtx *ctx, const SrvCliOpts *opt) noexcept {
    HL_ASSERT(ctx != nullptr && opt != nullptr && opt->model_dir != nullptr);
    u32 in_toks[512] = {}, n_in = 0u, req_seq = 64u;
    if (opt->smoke_tokens != nullptr) {
        n_in = srv_parse_token_csv(opt->smoke_tokens, in_toks, 512u);
        if (n_in == 0u || opt->smoke_gen == 0u) { return false; }
        req_seq = n_in + opt->smoke_gen + 8u;
    }
    for (u32 bi = 0u; bi < opt->prefill_bench_cnt; ++bi) {
        const u32 bn = opt->prefill_bench_list[bi] + 64u;
        if (bn > req_seq) { req_seq = bn; }
    }
    const u32 use_seq = (opt->max_seq > req_seq) ? opt->max_seq : req_seq;
    if (!srv_start_real_model_dir(ctx, opt->model_dir, use_seq, !opt->kv_fp16,
            opt->use_int8, opt->quant_mode, opt->mtp_k, opt->mtp_flags)) {
        return false;
    }
    std::printf("QWEN4_LOAD layers=%u slabs=%u state_mib=%.2f max_seq=%u kv_int8=%u "
        "exl3_int8=%u q4=%u mtp_k=%u eos=%u ng_rows=%llu\n", ctx->cfg.num_layers, ctx->num_slabs,
        static_cast<f64>(ctx->state_cap) / (1024.0 * 1024.0), ctx->cfg.max_seq_len,
        opt->kv_fp16 ? 0u : 1u, opt->use_int8 ? 1u : 0u, opt->quant_mode, opt->mtp_k,
        ctx->host_files.ngram_meta.eos_token_id,
        static_cast<unsigned long long>(ctx->host_files.ngram_meta.total_rows));
    bool ok = true;
    if (n_in > 0u) { ok = ok && srv_smoke_prompt_real(ctx, opt, in_toks, n_in); }
    for (u32 bi = 0u; bi < opt->prefill_bench_cnt && ok; ++bi) {
        ok = srv_bench_one_n(ctx, opt, opt->prefill_bench_list[bi], bi == 0u);
    }
    srv_stop_npu(ctx);
    HL_ASSERT(ctx->num_slabs == 0u);
    return ok;
}

static bool srv_serve_forever(NpuServerCtx *ctx, const SrvCliOpts *opt) noexcept {
    HL_ASSERT(ctx != nullptr && opt != nullptr && opt->host != nullptr);
    const u32 sb = opt->mixed_profile ? 8u : 6u;
    const u32 eb = opt->mixed_profile ? 5u : 6u;
    const bool use_b = (!opt->mini_profile) &&
        (opt->bench_profile || opt->mixed_profile || (opt->model_path != nullptr));
    const bool started = (opt->model_dir != nullptr)
        ? srv_start_real_model_dir(ctx, opt->model_dir, opt->max_seq,
              !opt->kv_fp16, opt->use_int8, opt->quant_mode, opt->mtp_k, opt->mtp_flags)
        : srv_start_npu_ex(ctx, use_b, sb, eb, opt->delayed_slabs, opt->model_path, 0x551199ULL);
    if (!started) { return false; }
    if (opt->use_int8) { ctx->cfg.flags |= HTP_INFER_FLAG_INT8; }
    const auto *ring = reinterpret_cast<const htp_infer_ring *>(ctx->ring_ptr);
    ctx->listen_sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    sockaddr_in sa = {};
    sa.sin_family = AF_INET;
    sa.sin_port = htons(opt->port);
    inet_pton(AF_INET, opt->host, &sa.sin_addr);
    if (ctx->listen_sock == INVALID_SOCKET ||
        bind(ctx->listen_sock, reinterpret_cast<const sockaddr *>(&sa), sizeof(sa)) != 0 ||
        listen(ctx->listen_sock, 16) != 0) {
        srv_stop_npu(ctx);
        return false;
    }
    (void) SetConsoleCtrlHandler(srv_ctrl_handler, TRUE);
    std::printf(
        "SERVER_LISTEN url=http://%s:%u model=%s clk=%uMHz vtcm=%uKiB workers=%u slabs=%u\n",
        opt->host, opt->port, ctx->model_id, ring->clk_mhz, ring->vtcm_kib,
        ring->active_workers, ctx->num_slabs);
    (void) srv_http_loop_thread(ctx);
    srv_stop_npu(ctx);
    std::printf("SERVER_SHUTDOWN status=OK\n");
    HL_ASSERT(opt->port > 0u);
    HL_ASSERT(ctx->num_slabs == 0u);
    return true;
}

static bool srv_verify_tokenizer_case(
    const Qwen4Bpe *bpe,
    u32 idx,
    const char *s,
    bool allow_sp
) noexcept {
    HL_ASSERT(bpe != nullptr && s != nullptr);
    u32 ids[256] = {};
    const u32 slen = static_cast<u32>(std::strlen(s));
    const u32 n = qwen4_bpe_encode_segment(bpe, s, slen, allow_sp, ids, 256u);
    std::printf("BPE_IDS_%u=", idx);
    char dec[1024] = {};
    u32 dlen = 0u;
    for (u32 i = 0u; i < n; ++i) {
        std::printf("%s%u", (i > 0u) ? "," : "", ids[i]);
        dlen += qwen4_bpe_decode_piece(bpe, ids[i], dec + dlen, sizeof(dec) - 1u - dlen);
    }
    std::printf("\n");
    dec[dlen] = '\0';
    HL_ASSERT(dlen < sizeof(dec));
    return n > 0u && dlen == slen && std::memcmp(dec, s, slen) == 0;
}

static bool srv_run_verify_tokenizer(const char *dir) noexcept {
    HL_ASSERT(dir != nullptr);
    Arena ar = {};
    u8 *ar_mem = nullptr;
    auto *bpe = static_cast<Qwen4Bpe *>(VirtualAlloc(
        nullptr, sizeof(Qwen4Bpe), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
    if (!bpe) { return false; }
    bool ok = srv_load_qwen4_bpe(dir, &ar, &ar_mem, bpe);
    if (ok) {
        static const char *const k_strs[5] = {
            "<|im_start|>user\nWhat is the capital of France? "
            "Answer in one short sentence.<|im_end|>\n<|im_start|>assistant\n<think>",
            "def fib(n):\n    if n <= 1:\n        return n\n    return fib(n-1) + fib(n-2)\n",
            "{\"name\": \"read_file\", \"arguments\": "
            "{\"path\": \"src/main.cpp\", \"offset\": 128}}",
            "I'm sure you'll see it's 2026-12-26 and she'd've won 100%!",
            "Caf\xc3\xa9 r\xc3\xa9sum\xc3\xa9 \xe2\x80\x94 "
            "\xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e\xe3\x83\x86\xe3\x82\xb9\xe3\x83\x88 "
            "\xf0\x9f\x9a\x80 <think>not special</think>"
        };
        for (u32 i = 0u; i < 5u; ++i) {
            ok = ok && srv_verify_tokenizer_case(bpe, i, k_strs[i], i == 0u);
        }
    }
    if (ar_mem != nullptr) { VirtualFree(ar_mem, 0u, MEM_RELEASE); }
    VirtualFree(bpe, 0u, MEM_RELEASE);
    std::printf("VERIFY_TOKENIZER status=%s\n", ok ? "PASS" : "FAIL");
    HL_ASSERT(ar.capacity_bytes == SRV_BPE_ARENA_BYTES || !ok);
    return ok;
}

static bool srv_parse_cli_real(int argc, char **argv, int *idx, SrvCliOpts *o) noexcept {
    HL_ASSERT(argv != nullptr && idx != nullptr && o != nullptr);
    const int i = *idx;
    if (std::strcmp(argv[i], "--model-dir") == 0 && i + 1 < argc) {
        o->model_dir = argv[++(*idx)];
        return true;
    }
    if (std::strcmp(argv[i], "--verify-tokenizer") == 0 && i + 1 < argc) {
        o->verify_tokenizer_dir = argv[++(*idx)];
        return true;
    }
    if (std::strcmp(argv[i], "--smoke-tokens") == 0 && i + 1 < argc) {
        o->smoke_tokens = argv[++(*idx)];
        return true;
    }
    if (std::strcmp(argv[i], "--smoke-gen") == 0 && i + 1 < argc) {
        o->smoke_gen = static_cast<u32>(std::atoi(argv[++(*idx)]));
        return true;
    }
    if (std::strcmp(argv[i], "--prefill-bench") == 0 && i + 1 < argc) {
        o->prefill_bench_cnt = srv_parse_token_csv(argv[++(*idx)], o->prefill_bench_list, 8u);
        return true;
    }
    if (std::strcmp(argv[i], "--max-seq") == 0 && i + 1 < argc) {
        o->max_seq = static_cast<u32>(std::atoi(argv[++(*idx)]));
        return true;
    }
    if (std::strcmp(argv[i], "--kv-fp16") == 0) { o->kv_fp16 = true; return true; }
    if (std::strcmp(argv[i], "--smoke-verify-cpu") == 0) {
        o->smoke_verify_cpu = true;
        return true;
    }
    if (std::strcmp(argv[i], "--smoke-profile") == 0) {
        o->smoke_profile = true;
        return true;
    }
    if (std::strcmp(argv[i], "--q4") == 0) { o->quant_mode = 1u; return true; }
    if (std::strcmp(argv[i], "--q4-keep-lmhead") == 0) { o->quant_mode = 2u; return true; }
    if (std::strcmp(argv[i], "--mtp") == 0 && i + 1 < argc) {
        const long k = std::strtol(argv[++(*idx)], nullptr, 10);
        o->mtp_k = (k <= 0L) ? 0u
            : ((k > static_cast<long>(HTP_MTP_MAX_DRAFT))
                  ? HTP_MTP_MAX_DRAFT : static_cast<u32>(k));
        return true;
    }
    if (std::strcmp(argv[i], "--mtp-flags") == 0 && i + 1 < argc) {
        o->mtp_flags = static_cast<u32>(std::strtoul(argv[++(*idx)], nullptr, 10));
        return true;
    }
    HL_ASSERT(i >= 1);
    return false;
}

static void srv_parse_cli(int argc, char **argv, SrvCliOpts *o) noexcept {
    HL_ASSERT(argv != nullptr && o != nullptr);
    o->host = "127.0.0.1";
    o->port = 8080u;
    o->max_seq = 16384u;
    o->smoke_gen = 24u;
    for (int i = 1; i < argc; ++i) {
        if (srv_parse_cli_real(argc, argv, &i, o)) { continue; }
        if (std::strcmp(argv[i], "--self-test") == 0) { o->self_test = true; }
        else if (std::strcmp(argv[i], "--bench") == 0) { o->bench = true; }
        else if (std::strcmp(argv[i], "--profile-ops") == 0) { o->profile_ops = true; }
        else if (std::strcmp(argv[i], "--int8") == 0) { o->use_int8 = true; }
        else if (std::strcmp(argv[i], "--delayed-slabs") == 0) { o->delayed_slabs = true; }
        else if (std::strcmp(argv[i], "--help") == 0) { o->help = true; }
        else if (std::strcmp(argv[i], "--host") == 0 && i + 1 < argc) { o->host = argv[++i]; }
        else if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            o->model_path = argv[++i];
        } else if (std::strcmp(argv[i], "--vocab") == 0 && i + 1 < argc) {
            o->vocab_path = argv[++i];
        } else if (std::strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            o->port = static_cast<u16>(std::strtoul(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--profile") == 0 && i + 1 < argc) {
            const char *p = argv[++i];
            o->mini_profile = (std::strcmp(p, "mini") == 0);
            o->bench_profile = (std::strcmp(p, "bench") == 0);
            o->mixed_profile = (std::strcmp(p, "mixed") == 0);
        }
    }
    HL_ASSERT(o->port <= 65535u && argc >= 0);
    HL_ASSERT(o->host != nullptr);
}

int main(int argc, char **argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    SrvCliOpts opt = {};
    srv_parse_cli(argc, argv, &opt);
    HL_ASSERT(opt.host != nullptr);
    HL_ASSERT(sizeof(g_srv_layers) > 0u);
    if (opt.help) {
        std::printf("Usage: hexlight_server [--self-test|--bench|--profile-ops|--model f.hlx|"
            "--vocab f|--delayed-slabs|--profile mini|bench|mixed|--int8|--host ip|--port n]\n");
        return 0;
    }
    if (opt.verify_tokenizer_dir != nullptr) {
        return srv_run_verify_tokenizer(opt.verify_tokenizer_dir) ? 0 : 1;
    }
    WSADATA wsa = {};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0 || !srv_load_fastrpc()) {
        std::printf("SERVER_ERR init_failed\n");
        return 1;
    }
    g_fn_rpcmem_init();
    std::memset(&g_srv, 0, sizeof(g_srv));
    for (u32 i = 0u; i < HTP_INFER_MAX_SLABS; ++i) { g_srv.slab_fds[i] = -1; }
    g_srv.listen_sock = INVALID_SOCKET;
    hl_tok_init_byte(&g_srv.tok, 256u);
    if (opt.vocab_path != nullptr && !srv_load_vocab_file(opt.vocab_path, &g_srv.tok)) {
        std::printf("SERVER_ERR vocab_load\n");
        return 1;
    }
    if (!srv_open_htp_session(&g_srv.handle, &g_srv.domain_id)) {
        std::printf("SERVER_ERR open_htp_session\n");
        g_fn_rpcmem_deinit();
        WSACleanup();
        return 1;
    }
    const bool ok = opt.self_test ? srv_run_self_test(&g_srv)
        : (opt.bench ? srv_run_bench(&g_srv)
        : (opt.profile_ops ? srv_run_profile_ops(&g_srv)
        : ((opt.prefill_bench_cnt > 0u || opt.smoke_tokens != nullptr)
               ? srv_run_real_batch(&g_srv, &opt) : srv_serve_forever(&g_srv, &opt))));
    (void) hexlight_htp_close(g_srv.handle);
    g_fn_rpcmem_deinit();
    WSACleanup();
    HL_ASSERT(sizeof(htp_infer_ring) == 384u);
    return ok ? 0 : 1;
}
