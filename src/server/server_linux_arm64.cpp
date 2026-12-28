// Clean-room bare-metal Linux ARM64 NPU-only HTTP/OpenAI inference server (HTP0).

#include "../core/arena.hpp"
#include "../core/prng.hpp"
#include "../core/types.hpp"
#include "../exl3/exl3_codec.hpp"
#include "../hal/htp_fastrpc_abi.h"
#include "../htp/hexlight_htp_iface.h"
#include "../htp/htp_infer_proto.h"
#include "../htp/htp_math_pure.h"
#include "../qwen4/qwen4_graph.hpp"
#include "http_proto.hpp"
#include "tokenizer.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef __linux__
#include <arpa/inet.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#endif

using namespace hexlight;

#ifdef __linux__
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

struct DmaBufSlot {
    void *ptr;
    u64 size;
    int fd;
    u32 active;
};

struct NpuLinuxCtx {
    remote_handle64 handle;
    int domain_id;
    htp_model_cfg cfg;
    u64 slab_caps[HTP_INFER_MAX_SLABS];
    u64 slab_used[HTP_INFER_MAX_SLABS];
    void *slab_ptrs[HTP_INFER_MAX_SLABS];
    int slab_fds[HTP_INFER_MAX_SLABS];
    u64 slab_vas[HTP_INFER_MAX_SLABS];
    u32 num_slabs;
    void *state_ptr;
    u64 state_cap;
    void *ring_ptr;
    u32 req_seq;
    u32 next_seq_id;
    pthread_t dsp_thread;
    bool dsp_started;
    volatile int dsp_rc;
    volatile int dsp_done;
    u64 steps_done;
    u64 total_cycles;
    u32 cfg_len;
    u32 workers;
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
    int listen_fd;
    volatile sig_atomic_t stop_http;
};

struct LnxCliOpts {
    bool self_test;
    bool bench;
    bool use_int8;
    bool delayed_slabs;
    bool mixed_profile;
    bool bench_profile;
    bool mini_profile;
    bool help;
    const char *host;
    const char *model_path;
    const char *vocab_path;
    const char *shell_path;
    u16 port;
};

static bool g_use_ioctl = false;
static int g_fastrpc_fd = -1;
static void *g_cdsp_so = nullptr;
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
static DmaBufSlot g_dma_slots[64] = {};

alignas(128) static u8 g_lnx_arena_buf[8ULL * 1024ULL * 1024ULL];
static u8 g_lnx_vocab_buf[2ULL * 1024ULL * 1024ULL];
static htp_layer_desc g_lnx_layers[HTP_INFER_MAX_LAYERS];
static u8 g_lnx_cfg_blob[65536];
static NpuLinuxCtx g_lsrv;
static char g_lhttp_rx[65536];
static char g_lhttp_tx[65536];

static int lnx_lookup_fd(const void *ptr, u64 len) noexcept {
    HL_ASSERT(ptr != nullptr || len == 0ULL);
    const auto addr = reinterpret_cast<uintptr_t>(ptr);
    for (u32 i = 0u; i < 64u; ++i) {
        if (g_dma_slots[i].active == 0u) { continue; }
        const auto base = reinterpret_cast<uintptr_t>(g_dma_slots[i].ptr);
        if (addr >= base && (addr - base + len) <= g_dma_slots[i].size) {
            return g_dma_slots[i].fd;
        }
    }
    HL_ASSERT(sizeof(g_dma_slots) > 0u);
    return -1;
}

extern "C" {

int remote_handle64_open(const char *name, remote_handle64 *ph) {
    HL_ASSERT(name != nullptr && ph != nullptr);
    HL_ASSERT(g_use_ioctl || g_fn_open != nullptr);
    if (!g_use_ioctl) { return g_fn_open(name, ph); }
    const uint32_t slen = static_cast<uint32_t>(std::strlen(name) + 1u);
    remote_arg pra[3] = {};
    pra[0].buf.pv = const_cast<uint32_t *>(&slen);
    pra[0].buf.nLen = sizeof(slen);
    pra[1].buf.pv = const_cast<char *>(name);
    pra[1].buf.nLen = slen;
    pra[2].h64 = 0ULL;
    const uint32_t sc = REMOTE_SCALARS_MAKEX(0u, 0u, 2u, 0u, 0u, 1u);
    const int rc = remote_handle64_invoke(0ULL, sc, pra);
    *ph = pra[2].h64;
    return rc;
}

int remote_handle64_invoke(remote_handle64 h, uint32_t scalars, remote_arg *pra) {
    HL_ASSERT(pra != nullptr || scalars == 0u);
    HL_ASSERT(g_use_ioctl || g_fn_invoke != nullptr);
    if (!g_use_ioctl) { return g_fn_invoke(h, scalars, pra); }
    const uint32_t nbufs = ((scalars >> 16u) & 0xFFu) + ((scalars >> 8u) & 0xFFu);
    const uint32_t total = nbufs + ((scalars >> 4u) & 0xFu) + (scalars & 0xFu);
    if (total > 16u) { return AEE_EBADPARM; }
    hl_linux_fastrpc_invoke_args kargs[16] = {};
    for (uint32_t i = 0u; i < nbufs; ++i) {
        kargs[i].ptr = reinterpret_cast<uintptr_t>(pra[i].buf.pv);
        kargs[i].length = static_cast<uint64_t>(pra[i].buf.nLen);
        kargs[i].fd = lnx_lookup_fd(pra[i].buf.pv, kargs[i].length);
    }
    for (uint32_t i = nbufs; i < total; ++i) {
        kargs[i].ptr = reinterpret_cast<uintptr_t>(&pra[i].h64);
        kargs[i].length = sizeof(uint64_t);
        kargs[i].fd = -1;
    }
    hl_linux_fastrpc_invoke inv = {static_cast<uint32_t>(h), scalars,
        reinterpret_cast<uintptr_t>(kargs)};
    return ioctl(g_fastrpc_fd, HL_FASTRPC_IOCTL_INVOKE, &inv);
}

int remote_handle64_close(remote_handle64 h) {
    HL_ASSERT(h != 0);
    HL_ASSERT(g_use_ioctl || g_fn_close != nullptr);
    if (!g_use_ioctl) { return g_fn_close(h); }
    remote_arg pra[1] = {};
    pra[0].h64 = h;
    return remote_handle64_invoke(0ULL, REMOTE_SCALARS_MAKEX(0u, 1u, 0u, 0u, 1u, 0u), pra);
}

int remote_session_control(uint32_t req, void *data, uint32_t datalen) {
    HL_ASSERT(data != nullptr || datalen == 0u);
    HL_ASSERT(g_use_ioctl || g_fn_sess_ctrl != nullptr);
    return g_use_ioctl ? 0 : g_fn_sess_ctrl(req, data, datalen);
}

} // extern "C"

static bool lnx_load_cdsprpc() noexcept {
    HL_ASSERT(!g_use_ioctl && g_cdsp_so == nullptr);
    g_cdsp_so = dlopen("libcdsprpc.so", RTLD_NOW);
    if (g_cdsp_so == nullptr) { return false; }
    g_fn_open = reinterpret_cast<pfn_remote_open_t>(dlsym(g_cdsp_so, "remote_handle64_open"));
    g_fn_invoke = reinterpret_cast<pfn_remote_invoke_t>(dlsym(g_cdsp_so, "remote_handle64_invoke"));
    g_fn_close = reinterpret_cast<pfn_remote_close_t>(dlsym(g_cdsp_so, "remote_handle64_close"));
    g_fn_sess_ctrl = reinterpret_cast<pfn_remote_sess_ctrl_t>(
        dlsym(g_cdsp_so, "remote_session_control"));
    g_fn_rpcmem_init = reinterpret_cast<pfn_rpcmem_void_t>(dlsym(g_cdsp_so, "rpcmem_init"));
    g_fn_rpcmem_deinit = reinterpret_cast<pfn_rpcmem_void_t>(dlsym(g_cdsp_so, "rpcmem_deinit"));
    g_fn_rpcmem_alloc2 = reinterpret_cast<pfn_rpcmem_alloc2_t>(dlsym(g_cdsp_so, "rpcmem_alloc2"));
    g_fn_rpcmem_free = reinterpret_cast<pfn_rpcmem_free_t>(dlsym(g_cdsp_so, "rpcmem_free"));
    g_fn_rpcmem_to_fd = reinterpret_cast<pfn_rpcmem_to_fd_t>(dlsym(g_cdsp_so, "rpcmem_to_fd"));
    g_fn_fastrpc_mmap = reinterpret_cast<pfn_fastrpc_mmap_t>(dlsym(g_cdsp_so, "fastrpc_mmap"));
    g_fn_fastrpc_munmap = reinterpret_cast<pfn_fastrpc_munmap_t>(
        dlsym(g_cdsp_so, "fastrpc_munmap"));
    HL_ASSERT(sizeof(void *) == 8u);
    return g_fn_open && g_fn_invoke && g_fn_close && g_fn_sess_ctrl &&
        g_fn_rpcmem_alloc2 && g_fn_rpcmem_free && g_fn_rpcmem_to_fd;
}

static bool lnx_open_ioctl_unsigned(const char *shell_arg) noexcept {
    HL_ASSERT(g_use_ioctl && g_fastrpc_fd < 0);
    g_fastrpc_fd = open("/dev/fastrpc-cdsp", O_RDWR | O_CLOEXEC);
    if (g_fastrpc_fd < 0) { return false; }
    const char *cands[3] = {
        shell_arg,
        "/usr/lib/dsp/cdsp/fastrpc_shell_unsigned_3",
        "/vendor/dsp/cdsp/fastrpc_shell_unsigned_3"
    };
    int sfd = -1;
    struct stat st = {};
    for (u32 i = 0u; i < 3u && sfd < 0; ++i) {
        if (cands[i] != nullptr && stat(cands[i], &st) == 0 && st.st_size > 0) {
            sfd = open(cands[i], O_RDONLY | O_CLOEXEC);
        }
    }
    if (sfd < 0) { return false; }
    void *elf = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, sfd, 0);
    hl_linux_fastrpc_init_create init = {static_cast<uint32_t>(st.st_size), sfd,
        HL_FASTRPC_MODE_UNSIGNED_MODULE, 0u, reinterpret_cast<uintptr_t>(elf)};
    const int rc = ioctl(g_fastrpc_fd, HL_FASTRPC_IOCTL_INIT_CREATE, &init);
    if (elf != MAP_FAILED) { munmap(elf, static_cast<size_t>(st.st_size)); }
    close(sfd);
    HL_ASSERT(sizeof(init) == 24u);
    return rc == 0;
}

static void *lnx_alloc_shared(u64 size, int *fd_out) noexcept {
    HL_ASSERT(size > 0ULL && fd_out != nullptr);
    if (!g_use_ioctl) {
        void *p = g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_CACHED, size);
        *fd_out = (p != nullptr) ? g_fn_rpcmem_to_fd(p) : -1;
        return p;
    }
    hl_linux_fastrpc_alloc_dma_buf req = {0, 0u, size};
    if (ioctl(g_fastrpc_fd, HL_FASTRPC_IOCTL_ALLOC_DMA_BUFF, &req) != 0 || req.fd < 0) {
        return nullptr;
    }
    void *p = mmap(nullptr, static_cast<size_t>(size), PROT_READ | PROT_WRITE,
        MAP_SHARED, req.fd, 0);
    if (p == MAP_FAILED) { close(req.fd); return nullptr; }
    for (u32 i = 0u; i < 64u; ++i) {
        if (g_dma_slots[i].active == 0u) {
            g_dma_slots[i] = {p, size, req.fd, 1u};
            *fd_out = req.fd;
            return p;
        }
    }
    munmap(p, static_cast<size_t>(size));
    close(req.fd);
    HL_ASSERT(false);
    return nullptr;
}

static void lnx_free_shared(void *ptr) noexcept {
    HL_ASSERT(ptr != nullptr || !g_use_ioctl);
    if (ptr == nullptr) { return; }
    if (!g_use_ioctl) { g_fn_rpcmem_free(ptr); return; }
    for (u32 i = 0u; i < 64u; ++i) {
        if (g_dma_slots[i].active != 0u && g_dma_slots[i].ptr == ptr) {
            munmap(ptr, static_cast<size_t>(g_dma_slots[i].size));
            close(g_dma_slots[i].fd);
            g_dma_slots[i].active = 0u;
            return;
        }
    }
    HL_ASSERT(sizeof(g_dma_slots) > 0u);
}

static bool lnx_map_fd_slab(
    int dom,
    int fd,
    void *va,
    u64 sz,
    int flags,
    u64 *va_out
) noexcept {
    HL_ASSERT(fd >= 0 && va != nullptr && sz > 0ULL && va_out != nullptr);
    if (!g_use_ioctl) {
        *va_out = reinterpret_cast<uintptr_t>(va);
        return (g_fn_fastrpc_mmap == nullptr) ||
            (g_fn_fastrpc_mmap(dom, fd, va, 0, sz, flags) == 0);
    }
    hl_linux_fastrpc_mem_map mp = {};
    mp.fd = fd;
    mp.flags = static_cast<uint32_t>(flags);
    mp.vaddrin = reinterpret_cast<uintptr_t>(va);
    mp.length = sz;
    if (ioctl(g_fastrpc_fd, HL_FASTRPC_IOCTL_MEM_MAP, &mp) != 0) { return false; }
    *va_out = mp.vaddrout;
    HL_ASSERT(sz > 0ULL);
    return true;
}

static void lnx_unmap_fd_slab(int dom, int fd, void *va, u64 mapped_va, u64 sz) noexcept {
    HL_ASSERT(va != nullptr && sz > 0ULL);
    if (fd < 0) { return; }
    if (!g_use_ioctl) {
        if (g_fn_fastrpc_munmap != nullptr) { (void) g_fn_fastrpc_munmap(dom, fd, va, sz); }
        return;
    }
    hl_linux_fastrpc_mem_unmap um = {};
    um.fd = fd;
    um.vaddr = mapped_va;
    um.length = sz;
    (void) ioctl(g_fastrpc_fd, HL_FASTRPC_IOCTL_MEM_UNMAP, &um);
    HL_ASSERT(sizeof(um) == 48u);
}

static f64 lnx_now_ms() noexcept {
    struct timespec ts = {};
    (void) clock_gettime(CLOCK_MONOTONIC, &ts);
    HL_ASSERT(ts.tv_nsec >= 0);
    HL_ASSERT(sizeof(ts) >= 16u);
    return static_cast<f64>(ts.tv_sec) * 1000.0 + static_cast<f64>(ts.tv_nsec) / 1e6;
}

static void *lnx_dsp_thread_proc(void *arg) noexcept {
    auto *ctx = reinterpret_cast<NpuLinuxCtx *>(arg);
    HL_ASSERT(ctx != nullptr && ctx->handle != 0);
    ctx->dsp_rc = hexlight_htp_infer_ring_run(
        ctx->handle, ctx->workers, g_lnx_cfg_blob, static_cast<int>(ctx->cfg_len),
        reinterpret_cast<uint8_t *>(ctx->ring_ptr), sizeof(htp_infer_ring),
        static_cast<uint8_t *>(ctx->state_ptr), static_cast<int>(ctx->state_cap),
        &ctx->steps_done, &ctx->total_cycles);
    __atomic_store_n(&ctx->dsp_done, 1, __ATOMIC_RELEASE);
    HL_ASSERT(ctx->state_cap > 0ULL);
    return nullptr;
}

static bool lnx_wait_dsp_ready(NpuLinuxCtx *ctx, f64 timeout_ms) noexcept {
    HL_ASSERT(ctx != nullptr && ctx->ring_ptr != nullptr);
    auto *ring = reinterpret_cast<htp_infer_ring *>(ctx->ring_ptr);
    const f64 t0 = lnx_now_ms();
    while (__atomic_load_n(&ring->dsp_ready, __ATOMIC_ACQUIRE) == 0u) {
        if (__atomic_load_n(&ctx->dsp_done, __ATOMIC_ACQUIRE) != 0) { return false; }
        if ((lnx_now_ms() - t0) > timeout_ms) { return false; }
        struct timespec sl = {0, 500000};
        (void) nanosleep(&sl, nullptr);
    }
    HL_ASSERT(ring->magic == HTP_INFER_MAGIC);
    return ring->init_status == 0;
}

static bool lnx_ring_call(
    NpuLinuxCtx *ctx,
    const htp_infer_req *rq,
    htp_infer_resp *rsp_out
) noexcept {
    HL_ASSERT(ctx != nullptr && rq != nullptr && rsp_out != nullptr);
    auto *ring = reinterpret_cast<htp_infer_ring *>(ctx->ring_ptr);
    const u32 seq = ++ctx->req_seq;
    ring->req = *rq;
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __atomic_store_n(&ring->req_seq, seq, __ATOMIC_RELEASE);
    const f64 t0 = lnx_now_ms();
    u32 spins = 0u;
    while (__atomic_load_n(&ring->resp_seq, __ATOMIC_ACQUIRE) != seq) {
        if ((spins & 1023u) == 1023u) {
            if (__atomic_load_n(&ctx->dsp_done, __ATOMIC_ACQUIRE) != 0) { return false; }
            if ((lnx_now_ms() - t0) > 15000.0) { return false; }
            sched_yield();
        }
        ++spins;
    }
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    *rsp_out = ring->resp;
    HL_ASSERT(rsp_out->magic == HTP_INFER_MAGIC);
    return rsp_out->status == 0;
}

static bool lnx_overlay_hlx_file(NpuLinuxCtx *ctx, const char *hlx_path) noexcept {
    HL_ASSERT(ctx != nullptr && hlx_path != nullptr);
    const int fd = open(hlx_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) { return false; }
    struct stat st = {};
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return false; }
    void *view = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    u32 matched = 0u;
    const bool ok = (view != MAP_FAILED) && qwen4_overlay_hlx_weights(&ctx->cfg, g_lnx_layers,
        static_cast<const u8 *>(view), static_cast<u64>(st.st_size),
        static_cast<u8 *>(ctx->slab_ptrs[0]), ctx->slab_caps[0], &ctx->slab_used[0],
        (ctx->num_slabs > 1u) ? static_cast<u8 *>(ctx->slab_ptrs[1]) : nullptr,
        (ctx->num_slabs > 1u) ? ctx->slab_caps[1] : 0ULL,
        (ctx->num_slabs > 1u) ? &ctx->slab_used[1] : nullptr, &matched) == STATUS_OK;
    if (view != MAP_FAILED) { munmap(view, static_cast<size_t>(st.st_size)); }
    close(fd);
    if (ok) { std::printf("SERVER_HLX_LOAD path=%s matched=%u\n", hlx_path, matched); }
    HL_ASSERT(!ok || matched <= 65536u);
    return ok;
}

static bool lnx_load_vocab_file(const char *path, HlTokenizer *tok) noexcept {
    HL_ASSERT(path != nullptr && tok != nullptr);
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) { return false; }
    const ssize_t rd = read(fd, g_lnx_vocab_buf, sizeof(g_lnx_vocab_buf));
    close(fd);
    if (rd <= 0) { return false; }
    HL_ASSERT(static_cast<u64>(rd) <= sizeof(g_lnx_vocab_buf));
    return hl_tok_load_lines(tok, g_lnx_vocab_buf, static_cast<u64>(rd)) == STATUS_OK;
}

static void lnx_stop_npu(NpuLinuxCtx *ctx) noexcept {
    HL_ASSERT(ctx != nullptr);
    if (ctx->dsp_started) {
        htp_infer_req sq = {HTP_INFER_MAGIC, HTP_INFER_OP_STOP, ctx->next_seq_id++,
            0u, 0u, 0u, 1u, ctx->cfg.flags, 0ULL, 0u, {}};
        htp_infer_resp rsp = {};
        (void) lnx_ring_call(ctx, &sq, &rsp);
        (void) pthread_join(ctx->dsp_thread, nullptr);
        ctx->dsp_started = false;
    }
    for (u32 i = 0u; i < HTP_INFER_MAX_SLABS; ++i) {
        if (ctx->slab_ptrs[i] != nullptr) {
            lnx_unmap_fd_slab(ctx->domain_id, ctx->slab_fds[i],
                ctx->slab_ptrs[i], ctx->slab_vas[i], ctx->slab_caps[i]);
            lnx_free_shared(ctx->slab_ptrs[i]);
            ctx->slab_ptrs[i] = nullptr;
            ctx->slab_fds[i] = -1;
        }
    }
    lnx_free_shared(ctx->state_ptr);
    ctx->state_ptr = nullptr;
    lnx_free_shared(ctx->ring_ptr);
    ctx->ring_ptr = nullptr;
    ctx->num_slabs = 0u;
    HL_ASSERT(!ctx->dsp_started);
}

static bool lnx_start_npu(
    NpuLinuxCtx *ctx,
    bool bench_mode,
    u32 spine_bits2,
    u32 expert_bits2,
    bool split_delayed,
    const char *hlx_path,
    u64 seed
) noexcept {
    HL_ASSERT(ctx != nullptr && ctx->handle != 0);
    if ((bench_mode ? qwen4_make_bench_cfg(&ctx->cfg)
                    : qwen4_make_mini_cfg(&ctx->cfg)) != STATUS_OK) { return false; }
    ctx->num_slabs = split_delayed ? 2u : 1u;
    std::snprintf(ctx->model_id, sizeof(ctx->model_id), "%s",
        bench_mode ? "hexlight-qwen4-35b-geometry-npu" : "hexlight-qwen4-mini-npu");
    u64 s0 = 0ULL, s1 = 0ULL, extra = 0ULL;
    qwen4_estimate_synth_slab_bytes_ex(&ctx->cfg, spine_bits2, expert_bits2,
        &s0, split_delayed ? &s1 : nullptr);
    struct stat st = {};
    if (hlx_path != nullptr && stat(hlx_path, &st) == 0 && st.st_size > 0) {
        extra = static_cast<u64>(st.st_size) + 65536ULL;
    }
    ctx->slab_caps[0] = htp_align_up_u64(s0 + extra + 65536ULL, 65536ULL);
    ctx->slab_ptrs[0] = lnx_alloc_shared(ctx->slab_caps[0], &ctx->slab_fds[0]);
    if (split_delayed) {
        ctx->slab_caps[1] = htp_align_up_u64(s1 + 65536ULL, 65536ULL);
        ctx->slab_ptrs[1] = lnx_alloc_shared(ctx->slab_caps[1], &ctx->slab_fds[1]);
    }
    ctx->state_cap = ctx->cfg.state_bytes_required;
    int sfd = -1, rfd = -1;
    ctx->state_ptr = lnx_alloc_shared(ctx->state_cap, &sfd);
    ctx->ring_ptr = lnx_alloc_shared(4096ULL, &rfd);
    if (!ctx->slab_ptrs[0] || (split_delayed && !ctx->slab_ptrs[1]) ||
        !ctx->state_ptr || !ctx->ring_ptr) { lnx_stop_npu(ctx); return false; }
    std::memset(ctx->state_ptr, 0, ctx->state_cap);
    std::memset(ctx->ring_ptr, 0, 4096ULL);
    if (qwen4_build_synthetic_weights_ex(&ctx->cfg, g_lnx_layers, spine_bits2, expert_bits2,
            seed, static_cast<u8 *>(ctx->slab_ptrs[0]), ctx->slab_caps[0],
            split_delayed ? static_cast<u8 *>(ctx->slab_ptrs[1]) : nullptr,
            split_delayed ? ctx->slab_caps[1] : 0ULL,
            &ctx->slab_used[0], split_delayed ? &ctx->slab_used[1] : nullptr) != STATUS_OK ||
        (hlx_path != nullptr && !lnx_overlay_hlx_file(ctx, hlx_path))) {
        lnx_stop_npu(ctx); return false;
    }
    htp_slab_desc sds[HTP_INFER_MAX_SLABS] = {};
    const int mf = split_delayed ? FASTRPC_MAP_FD_DELAYED : FASTRPC_MAP_FD;
    for (u32 i = 0u; i < ctx->num_slabs; ++i) {
        if (!lnx_map_fd_slab(ctx->domain_id, ctx->slab_fds[i], ctx->slab_ptrs[i],
                ctx->slab_caps[i], mf, &ctx->slab_vas[i])) { lnx_stop_npu(ctx); return false; }
        sds[i] = {ctx->slab_fds[i], split_delayed ? 1u : 0u, ctx->slab_caps[i], 0ULL};
    }
    const u32 lb = ctx->cfg.num_layers * static_cast<u32>(sizeof(htp_layer_desc));
    const u32 sb = ctx->num_slabs * static_cast<u32>(sizeof(htp_slab_desc));
    ctx->cfg_len = static_cast<u32>(sizeof(htp_model_cfg)) + lb + sb;
    std::memcpy(g_lnx_cfg_blob, &ctx->cfg, sizeof(ctx->cfg));
    std::memcpy(g_lnx_cfg_blob + sizeof(ctx->cfg), g_lnx_layers, lb);
    std::memcpy(g_lnx_cfg_blob + sizeof(ctx->cfg) + lb, sds, sb);
    ctx->workers = 8u;
    ctx->dsp_done = 0;
    ctx->dsp_started = (pthread_create(&ctx->dsp_thread, nullptr, lnx_dsp_thread_proc, ctx) == 0);
    if (!ctx->dsp_started || !lnx_wait_dsp_ready(ctx, 10000.0)) { lnx_stop_npu(ctx); return false; }
    HL_ASSERT(ctx->num_slabs >= 1u);
    return true;
}

static bool lnx_sock_send_all(int fd, const char *buf, u32 len) noexcept {
    HL_ASSERT(fd >= 0 && buf != nullptr);
    u32 sent = 0u;
    while (sent < len) {
        const ssize_t n = send(fd, buf + sent, len - sent, 0);
        if (n <= 0) { return false; }
        sent += static_cast<u32>(n);
    }
    HL_ASSERT(sent == len);
    return true;
}

static bool lnx_send_infer_response(
    int cs,
    NpuLinuxCtx *ctx,
    const HlInferJsonParams *jp,
    bool is_chat
) noexcept {
    HL_ASSERT(cs >= 0 && ctx != nullptr && jp != nullptr);
    htp_infer_req rst = {HTP_INFER_MAGIC, HTP_INFER_OP_RESET, ctx->next_seq_id++,
        0u, 0u, 0u, 1u, ctx->cfg.flags, 0ULL, 0u, {}};
    htp_infer_resp rsp = {};
    if (!lnx_ring_call(ctx, &rst, &rsp)) { return false; }
    u32 tids[512] = {}, n_in = hl_tok_encode(&ctx->tok, jp->prompt, jp->prompt_len, tids, 512u);
    if (n_in == 0u) { tids[0] = 1u; n_in = 1u; }
    u32 pos = 0u, cur_tok = tids[0];
    const f64 t0 = lnx_now_ms();
    for (u32 p = 0u; p < n_in && pos + 1u < ctx->cfg.max_seq_len; ++p) {
        htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_STEP, ctx->next_seq_id,
            tids[p], pos++, htp_f32_to_bits(jp->temperature), jp->top_k, ctx->cfg.flags,
            jp->seed, 0u, {}};
        if (!lnx_ring_call(ctx, &rq, &rsp)) { return false; }
        cur_tok = rsp.next_token_id;
    }
    if (jp->stream) {
        const u32 hlen = hl_http_format_sse_header(g_lhttp_tx, sizeof(g_lhttp_tx));
        if (!lnx_sock_send_all(cs, g_lhttp_tx, hlen)) { return false; }
    }
    char out_txt[4096] = {};
    u32 out_len = 0u, gen = 0u;
    u64 cyc_sum = 0ULL;
    bool stopped_eos = false;
    for (u32 g = 0u; g < jp->max_tokens && pos < ctx->cfg.max_seq_len; ++g) {
        htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_STEP, ctx->next_seq_id,
            cur_tok, pos++, htp_f32_to_bits(jp->temperature), jp->top_k, ctx->cfg.flags,
            jp->seed, 0u, {}};
        if (!lnx_ring_call(ctx, &rq, &rsp)) { return false; }
        cur_tok = rsp.next_token_id; cyc_sum += rsp.total_cycles; ++gen;
        stopped_eos = (!jp->ignore_eos) &&
            (cur_tok == ctx->tok.eos_token_id || cur_tok == ctx->tok.im_end_id);
        char pc[64] = {};
        const u32 pl = stopped_eos ? 0u : hl_tok_decode_token(&ctx->tok, cur_tok, pc, sizeof(pc));
        if (jp->stream) {
            const u32 fk = stopped_eos ? 2u : ((g + 1u == jp->max_tokens) ? 1u : 0u);
            const u32 cl = hl_http_format_sse_chunk_ex(
                ctx->model_id, pc, pl, is_chat, fk, g_lhttp_tx, sizeof(g_lhttp_tx));
            if (!lnx_sock_send_all(cs, g_lhttp_tx, cl)) { return false; }
        } else if (out_len + pl < sizeof(out_txt)) {
            std::memcpy(out_txt + out_len, pc, pl); out_len += pl;
        }
        if (stopped_eos) { break; }
    }
    const f64 ms = lnx_now_ms() - t0;
    ctx->requests_served += 1ULL; ctx->tokens_generated += gen;
    ctx->total_npu_cycles += cyc_sum; ctx->total_gen_ms += ms;
    ctx->last_step_ms = (gen > 0u) ? (ms / static_cast<f64>(gen)) : ms;
    ctx->last_gemv_k = static_cast<u32>(rsp.reserved & 0xFFFFFFFFULL);
    ctx->last_other_k = static_cast<u32>(rsp.reserved >> 32u);
    ctx->last_slab_maps = rsp.slab_maps;
    if (jp->stream) {
        return lnx_sock_send_all(cs, g_lhttp_tx,
            hl_http_format_sse_done(g_lhttp_tx, sizeof(g_lhttp_tx)));
    }
    const HlServerMetrics met = {ctx->model_id, cyc_sum, rsp.attn_cycles, rsp.moe_cycles,
        rsp.lm_head_cycles, ms, rsp.clk_mhz, rsp.vtcm_kib, rsp.workers_used,
        rsp.slab_maps, stopped_eos};
    return lnx_sock_send_all(cs, g_lhttp_tx, hl_http_format_completion(
        jp, &met, out_txt, out_len, n_in, gen, is_chat, g_lhttp_tx, sizeof(g_lhttp_tx)));
}

static void lnx_handle_get(int cs, NpuLinuxCtx *ctx, HlHttpRoute r) noexcept {
    HL_ASSERT(cs >= 0 && ctx != nullptr);
    const auto *ring = reinterpret_cast<const htp_infer_ring *>(ctx->ring_ptr);
    if (r == HL_ROUTE_HEALTH) {
        (void) lnx_sock_send_all(cs, g_lhttp_tx, hl_http_format_health(ring->clk_mhz,
            ring->vtcm_kib, ring->active_workers, ring->dsp_ready != 0u,
            g_lhttp_tx, sizeof(g_lhttp_tx)));
    } else if (r == HL_ROUTE_MODELS) {
        (void) lnx_sock_send_all(cs, g_lhttp_tx, hl_http_format_models(ctx->model_id,
            ring->clk_mhz, ring->vtcm_kib, g_lhttp_tx, sizeof(g_lhttp_tx)));
    } else if (r == HL_ROUTE_METRICS) {
        const f64 avg = (ctx->total_gen_ms > 0.0)
            ? (static_cast<f64>(ctx->tokens_generated) * 1000.0 / ctx->total_gen_ms) : 0.0;
        const HlRuntimeStats st = {ctx->model_id, ctx->requests_served, ctx->tokens_generated,
            ctx->total_npu_cycles, ctx->last_step_ms, avg, ring->clk_mhz, ring->vtcm_kib,
            ring->active_workers, ctx->last_slab_maps, ctx->num_slabs,
            ctx->last_gemv_k, ctx->last_other_k, ring->dsp_ready != 0u};
        (void) lnx_sock_send_all(cs, g_lhttp_tx,
            hl_http_format_metrics(&st, g_lhttp_tx, sizeof(g_lhttp_tx)));
    } else {
        (void) lnx_sock_send_all(cs, g_lhttp_tx, hl_http_format_error(404u, "Not Found",
            "unknown route", g_lhttp_tx, sizeof(g_lhttp_tx)));
    }
    HL_ASSERT(ring->magic == HTP_INFER_MAGIC);
}

static void lnx_handle_client(int cs, NpuLinuxCtx *ctx) noexcept {
    HL_ASSERT(cs >= 0 && ctx != nullptr);
    u32 rx = 0u;
    HlHttpRequest req = {};
    Status ps = STATUS_TRUNCATED;
    while (rx + 1u < sizeof(g_lhttp_rx)) {
        const ssize_t n = recv(cs, g_lhttp_rx + rx, sizeof(g_lhttp_rx) - 1u - rx, 0);
        if (n <= 0) { break; }
        rx += static_cast<u32>(n);
        g_lhttp_rx[rx] = '\0';
        ps = hl_http_parse_request(g_lhttp_rx, rx, &req);
        if (ps == STATUS_OK || ps == STATUS_INVALID_ARG) { break; }
    }
    if (ps != STATUS_OK) {
        (void) lnx_sock_send_all(cs, g_lhttp_tx, hl_http_format_error(400u, "Bad Request",
            "malformed http", g_lhttp_tx, sizeof(g_lhttp_tx)));
        close(cs); return;
    }
    if (req.method == HL_HTTP_OPTIONS) {
        (void) lnx_sock_send_all(cs, g_lhttp_tx,
            hl_http_format_cors_preflight(g_lhttp_tx, sizeof(g_lhttp_tx)));
    } else if (req.method == HL_HTTP_GET) {
        lnx_handle_get(cs, ctx, req.route);
    } else if ((req.route == HL_ROUTE_COMPLETIONS || req.route == HL_ROUTE_CHAT_COMPLETIONS) &&
               req.method == HL_HTTP_POST) {
        HlInferJsonParams jp = {};
        if (hl_json_parse_infer_req(req.body, req.body_len, &jp) != STATUS_OK ||
            !lnx_send_infer_response(cs, ctx, &jp, req.route == HL_ROUTE_CHAT_COMPLETIONS)) {
            (void) lnx_sock_send_all(cs, g_lhttp_tx, hl_http_format_error(400u, "Bad Request",
                "infer failed", g_lhttp_tx, sizeof(g_lhttp_tx)));
        }
    } else {
        (void) lnx_sock_send_all(cs, g_lhttp_tx, hl_http_format_error(404u, "Not Found",
            "unknown route", g_lhttp_tx, sizeof(g_lhttp_tx)));
    }
    HL_ASSERT(rx <= sizeof(g_lhttp_rx));
    close(cs);
}

static void lnx_sig_handler(int sig) noexcept {
    (void) sig;
    g_lsrv.stop_http = 1;
    const int fd = g_lsrv.listen_fd;
    if (fd >= 0) {
        g_lsrv.listen_fd = -1;
        shutdown(fd, SHUT_RDWR);
        close(fd);
    }
}

static f64 lnx_compute_nmse(const f32 *pred, const f32 *ref, u32 n) noexcept {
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

static bool lnx_run_oracle(NpuLinuxCtx *ctx, bool delayed) noexcept {
    HL_ASSERT(ctx != nullptr && ctx->slab_ptrs[0] != nullptr);
    Arena arena = {};
    arena_init(&arena, g_lnx_arena_buf, sizeof(g_lnx_arena_buf));
    auto *ref_st = static_cast<u8 *>(arena_alloc_aligned(&arena, ctx->state_cap, 128u));
    auto *ref_lg = static_cast<f32 *>(
        arena_alloc_aligned(&arena, ctx->cfg.vocab_size * 4ULL, 128u));
    std::memset(ref_st, 0, ctx->state_cap);
    htp_infer_req rst = {HTP_INFER_MAGIC, HTP_INFER_OP_RESET, 1u, 0u, 0u, 0u, 1u,
        ctx->cfg.flags, 0ULL, 0u, {}};
    htp_infer_resp npu_r = {};
    if (!lnx_ring_call(ctx, &rst, &npu_r)) { return false; }
    htp_state_layout lay = {};
    htp_compute_state_layout(&ctx->cfg, &lay);
    const auto *npu_lg = reinterpret_cast<const f32 *>(
        static_cast<const u8 *>(ctx->state_ptr) + lay.logits_off);
    const u8 *slabs[2] = {
        static_cast<const u8 *>(ctx->slab_ptrs[0]),
        static_cast<const u8 *>(ctx->slab_ptrs[1])};
    bool ok = true;
    for (u32 p = 0u; p < 4u; ++p) {
        htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_STEP, 1u, (p * 17u + 5u) % 256u, p,
            0u, 1u, ctx->cfg.flags | HTP_INFER_FLAG_DUMP_LOGITS, 42ULL, 0u, {}};
        htp_infer_resp ref_r = {};
        if (qwen4_ref_step_slabs(&ctx->cfg, g_lnx_layers, slabs, ctx->num_slabs,
                ref_st, &arena, &rq, ref_lg, &ref_r) != STATUS_OK ||
            !lnx_ring_call(ctx, &rq, &npu_r)) { return false; }
        const f64 nmse = lnx_compute_nmse(npu_lg, ref_lg, ctx->cfg.vocab_size);
        std::printf("%s pos=%u tok=%u ref=%u nmse=%.6e cyc=%llu maps=%u\n",
            delayed ? "LINUX_DELAYED_STEP" : "LINUX_NPU_STEP", p,
            npu_r.next_token_id, ref_r.next_token_id, nmse,
            static_cast<unsigned long long>(npu_r.total_cycles), npu_r.slab_maps);
        ok = ok && (npu_r.next_token_id == ref_r.next_token_id) && (nmse < 1e-4);
    }
    HL_ASSERT(lay.total_bytes > 0ULL);
    return delayed ? (ok && npu_r.slab_maps >= 8u) : ok;
}

static bool lnx_bench_mode(NpuLinuxCtx *ctx, u32 extra_flags, const char *tag) noexcept {
    HL_ASSERT(ctx != nullptr && tag != nullptr);
    const u32 flags = ctx->cfg.flags | extra_flags;
    htp_infer_req rst = {HTP_INFER_MAGIC, HTP_INFER_OP_RESET, 1u, 0u, 0u, 0u, 1u,
        flags, 0ULL, 0u, {}};
    htp_infer_resp rsp = {};
    if (!lnx_ring_call(ctx, &rst, &rsp)) { return false; }
    for (u32 w = 0u; w < 2u; ++w) {
        htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_STEP, 1u, w + 1u, w, 0u, 1u,
            flags, 42ULL, 0u, {}};
        if (!lnx_ring_call(ctx, &rq, &rsp)) { return false; }
    }
    const f64 t0 = lnx_now_ms();
    u64 cyc = 0ULL, attn = 0ULL, moe = 0ULL, lmh = 0ULL;
    for (u32 s = 0u; s < 8u; ++s) {
        htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_STEP, 1u, (s * 7u + 3u) % 4096u,
            s + 2u, 0u, 1u, flags, 42ULL, 0u, {}};
        if (!lnx_ring_call(ctx, &rq, &rsp)) { return false; }
        cyc += rsp.total_cycles; attn += rsp.attn_cycles;
        moe += rsp.moe_cycles; lmh += rsp.lm_head_cycles;
    }
    const f64 ms = (lnx_now_ms() - t0) / 8.0;
    const f64 m40 = (ms - ms * (static_cast<f64>(lmh) / cyc)) * 10.0 +
        (ms * (static_cast<f64>(lmh) / cyc)) * (248320.0 / 4096.0);
    std::printf("%s step_ms=%.2f cyc=%llu attn=%llu moe=%llu lmh=%llu est_40l=%.2f\n",
        tag, ms, static_cast<unsigned long long>(cyc / 8ULL),
        static_cast<unsigned long long>(attn / 8ULL), static_cast<unsigned long long>(moe / 8ULL),
        static_cast<unsigned long long>(lmh / 8ULL), (m40 > 0.0) ? (1000.0 / m40) : 0.0);
    HL_ASSERT(cyc > 0ULL);
    return true;
}

static bool lnx_serve_forever(NpuLinuxCtx *ctx, const LnxCliOpts *opt) noexcept {
    HL_ASSERT(ctx != nullptr && opt != nullptr);
    const u32 sb = opt->mixed_profile ? 8u : 6u, eb = opt->mixed_profile ? 5u : 6u;
    const bool use_b = (!opt->mini_profile) &&
        (opt->bench_profile || opt->mixed_profile || (opt->model_path != nullptr));
    if (!lnx_start_npu(ctx, use_b, sb, eb, opt->delayed_slabs, opt->model_path, 0x551199ULL)) {
        return false;
    }
    if (opt->use_int8) { ctx->cfg.flags |= HTP_INFER_FLAG_INT8; }
    ctx->listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    int yes = 1;
    (void) setsockopt(ctx->listen_fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in sa = {};
    sa.sin_family = AF_INET;
    sa.sin_port = htons(opt->port);
    (void) inet_pton(AF_INET, opt->host, &sa.sin_addr);
    if (ctx->listen_fd < 0 ||
        bind(ctx->listen_fd, reinterpret_cast<const sockaddr *>(&sa), sizeof(sa)) != 0 ||
        listen(ctx->listen_fd, 16) != 0) {
        lnx_stop_npu(ctx); return false;
    }
    (void) signal(SIGINT, lnx_sig_handler);
    (void) signal(SIGTERM, lnx_sig_handler);
    std::printf("SERVER_LISTEN url=http://%s:%u model=%s slabs=%u\n",
        opt->host, opt->port, ctx->model_id, ctx->num_slabs);
    while (ctx->stop_http == 0) {
        const int cs = accept(ctx->listen_fd, nullptr, nullptr);
        if (cs < 0) { break; }
        lnx_handle_client(cs, ctx);
    }
    lnx_stop_npu(ctx);
    std::printf("SERVER_SHUTDOWN status=OK\n");
    HL_ASSERT(opt->port > 0u);
    return true;
}

static bool lnx_run_mode(NpuLinuxCtx *ctx, const LnxCliOpts *opt) noexcept {
    HL_ASSERT(ctx != nullptr && opt != nullptr);
    if (opt->self_test) {
        if (!lnx_start_npu(ctx, false, 6u, 6u, false, nullptr, 0xA3B4001ULL)) { return false; }
        const bool o1 = lnx_run_oracle(ctx, false);
        lnx_stop_npu(ctx);
        bool o2 = false;
        if (o1 && lnx_start_npu(ctx, false, 8u, 5u, true, nullptr, 0xB4C5002ULL)) {
            o2 = lnx_run_oracle(ctx, true);
            lnx_stop_npu(ctx);
        }
        return o1 && o2;
    }
    if (opt->bench) {
        if (!lnx_start_npu(ctx, true, 6u, 6u, false, nullptr, 0x551199ULL)) { return false; }
        const bool b1 = lnx_bench_mode(ctx, 0u, "LINUX_BENCH_4L") &&
            lnx_bench_mode(ctx, HTP_INFER_FLAG_INT8, "LINUX_BENCH_4L_INT8");
        lnx_stop_npu(ctx);
        bool b2 = false;
        if (b1 && lnx_start_npu(ctx, true, 8u, 5u, false, nullptr, 0x6622AAULL)) {
            b2 = lnx_bench_mode(ctx, 0u, "LINUX_BENCH_4L_MIXED") &&
                lnx_bench_mode(ctx, HTP_INFER_FLAG_INT8, "LINUX_BENCH_4L_MIXED_INT8");
            lnx_stop_npu(ctx);
        }
        return b1 && b2;
    }
    HL_ASSERT(opt->host != nullptr);
    return lnx_serve_forever(ctx, opt);
}
#endif

static void lnx_parse_cli(int argc, char **argv, LnxCliOpts *o) noexcept {
    HL_ASSERT(argv != nullptr && o != nullptr);
    o->host = "127.0.0.1";
    o->port = 8080u;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--self-test") == 0) { o->self_test = true; }
        else if (std::strcmp(argv[i], "--bench") == 0) { o->bench = true; }
        else if (std::strcmp(argv[i], "--int8") == 0) { o->use_int8 = true; }
        else if (std::strcmp(argv[i], "--delayed-slabs") == 0) { o->delayed_slabs = true; }
        else if (std::strcmp(argv[i], "--help") == 0) { o->help = true; }
        else if (std::strcmp(argv[i], "--host") == 0 && i + 1 < argc) { o->host = argv[++i]; }
        else if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            o->model_path = argv[++i];
        } else if (std::strcmp(argv[i], "--vocab") == 0 && i + 1 < argc) {
            o->vocab_path = argv[++i];
        } else if (std::strcmp(argv[i], "--shell") == 0 && i + 1 < argc) {
            o->shell_path = argv[++i];
        } else if (std::strcmp(argv[i], "--transport") == 0 && i + 1 < argc) {
#ifdef __linux__
            g_use_ioctl = (std::strcmp(argv[++i], "ioctl") == 0);
#else
            ++i;
#endif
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
#ifdef __linux__
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    LnxCliOpts opt = {};
    lnx_parse_cli(argc, argv, &opt);
    HL_ASSERT(opt.host != nullptr);
    HL_ASSERT(sizeof(g_lnx_layers) > 0u);
    if (opt.help) {
        std::printf("Usage: hexlight_server_linux [--self-test|--bench|--model f.hlx|--vocab f|"
            "--delayed-slabs|--profile mini|bench|mixed|--transport cdsp|ioctl|--shell f]\n");
        return 0;
    }
    if (g_use_ioctl ? !lnx_open_ioctl_unsigned(opt.shell_path) : !lnx_load_cdsprpc()) {
        std::printf("LINUX_SERVER_ERR fastrpc_init\n");
        return 1;
    }
    if (!g_use_ioctl && g_fn_rpcmem_init != nullptr) { g_fn_rpcmem_init(); }
    std::memset(&g_lsrv, 0, sizeof(g_lsrv));
    for (u32 i = 0u; i < HTP_INFER_MAX_SLABS; ++i) { g_lsrv.slab_fds[i] = -1; }
    g_lsrv.listen_fd = -1;
    g_lsrv.domain_id = CDSP_DOMAIN_ID;
    hl_tok_init_byte(&g_lsrv.tok, 256u);
    if (opt.vocab_path != nullptr && !lnx_load_vocab_file(opt.vocab_path, &g_lsrv.tok)) {
        return 1;
    }
    struct remote_rpc_control_unsigned_module uns = {CDSP_DOMAIN_ID, 1};
    (void) remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &uns, sizeof(uns));
    const char *uri =
        "file:///libhexlight-htp-v81.so?hexlight_htp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
    bool ok = (hexlight_htp_open(uri, &g_lsrv.handle) == 0);
    if (ok) { ok = lnx_run_mode(&g_lsrv, &opt); (void) hexlight_htp_close(g_lsrv.handle); }
    if (!g_use_ioctl && g_fn_rpcmem_deinit != nullptr) { g_fn_rpcmem_deinit(); }
    if (g_fastrpc_fd >= 0) { close(g_fastrpc_fd); }
    HL_ASSERT(sizeof(htp_infer_ring) == 384u);
    return ok ? 0 : 1;
#else
    LnxCliOpts opt = {};
    lnx_parse_cli(argc, argv, &opt);
    std::printf("LINUX_SERVER_ERR requires Linux host runtime\n");
    return opt.help ? 0 : 1;
#endif
}
