// Clean-room bare-metal Linux ARM64 FastRPC Unsigned PD HAL (zero Qualcomm SDK).

#include "htp_fastrpc_abi.h"
#include "../core/arena.hpp"
#include "../core/prng.hpp"
#include "../core/types.hpp"
#include "../exl3/exl3_codec.hpp"
#include "../htp/hexlight_htp_iface.h"
#include "../htp/htp_protocol.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef __linux__
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

using namespace hexlight;

alignas(128) static u8 g_linux_arena_buf[8ULL * 1024ULL * 1024ULL];

#ifdef __linux__
typedef int (*pfn_remote_open_t)(const char *, remote_handle64 *);
typedef int (*pfn_remote_invoke_t)(remote_handle64, uint32_t, remote_arg *);
typedef int (*pfn_remote_close_t)(remote_handle64);
typedef int (*pfn_remote_sess_ctrl_t)(uint32_t, void *, uint32_t);
typedef void *(*pfn_rpcmem_alloc2_t)(int, uint32_t, uint64_t);
typedef void (*pfn_rpcmem_free_t)(void *);
typedef int (*pfn_rpcmem_to_fd_t)(void *);
typedef void (*pfn_rpcmem_void_t)(void);

struct DmaBufSlot {
    void *ptr;
    u64 size;
    int fd;
    u32 active;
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
static DmaBufSlot g_dma_slots[16] = {};

static int lookup_dma_fd(const void *ptr, u64 len) noexcept {
    HL_ASSERT(sizeof(g_dma_slots) / sizeof(g_dma_slots[0]) == 16u);
    HL_ASSERT(ptr != nullptr || len == 0u);
    const auto addr = reinterpret_cast<uintptr_t>(ptr);
    for (u32 i = 0u; i < 16u; ++i) {
        if (g_dma_slots[i].active == 0u) {
            continue;
        }
        const auto base = reinterpret_cast<uintptr_t>(g_dma_slots[i].ptr);
        if (addr >= base && (addr - base + len) <= g_dma_slots[i].size) {
            return g_dma_slots[i].fd;
        }
    }
    return -1;
}

extern "C" {

int remote_handle64_open(const char *name, remote_handle64 *ph) {
    HL_ASSERT(name != nullptr && ph != nullptr);
    HL_ASSERT(g_use_ioctl || g_fn_open != nullptr);
    if (!g_use_ioctl) {
        return g_fn_open(name, ph);
    }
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
    if (!g_use_ioctl) {
        return g_fn_invoke(h, scalars, pra);
    }
    const uint32_t nbufs = ((scalars >> 16u) & 0xFFu) + ((scalars >> 8u) & 0xFFu);
    const uint32_t total = nbufs + ((scalars >> 4u) & 0xFu) + (scalars & 0xFu);
    if (total > 16u) {
        return AEE_EBADPARM;
    }
    hl_linux_fastrpc_invoke_args kargs[16] = {};
    for (uint32_t i = 0u; i < nbufs; ++i) {
        kargs[i].ptr = reinterpret_cast<uintptr_t>(pra[i].buf.pv);
        kargs[i].length = static_cast<uint64_t>(pra[i].buf.nLen);
        kargs[i].fd = lookup_dma_fd(pra[i].buf.pv, kargs[i].length);
    }
    for (uint32_t i = nbufs; i < total; ++i) {
        kargs[i].ptr = reinterpret_cast<uintptr_t>(&pra[i].h64);
        kargs[i].length = sizeof(uint64_t);
        kargs[i].fd = -1;
    }
    hl_linux_fastrpc_invoke inv = {};
    inv.handle = static_cast<uint32_t>(h);
    inv.sc = scalars;
    inv.args = reinterpret_cast<uintptr_t>(kargs);
    return ioctl(g_fastrpc_fd, HL_FASTRPC_IOCTL_INVOKE, &inv);
}

int remote_handle64_close(remote_handle64 h) {
    HL_ASSERT(h != 0);
    HL_ASSERT(g_use_ioctl || g_fn_close != nullptr);
    if (!g_use_ioctl) {
        return g_fn_close(h);
    }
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

static bool linux_load_cdsprpc() noexcept {
    HL_ASSERT(!g_use_ioctl && g_cdsp_so == nullptr);
    g_cdsp_so = dlopen("libcdsprpc.so", RTLD_NOW);
    if (g_cdsp_so == nullptr) {
        std::printf("LINUX_ERR dlopen libcdsprpc.so: %s\n", dlerror());
        return false;
    }
    g_fn_open = reinterpret_cast<pfn_remote_open_t>(dlsym(g_cdsp_so, "remote_handle64_open"));
    g_fn_invoke = reinterpret_cast<pfn_remote_invoke_t>(dlsym(g_cdsp_so, "remote_handle64_invoke"));
    g_fn_close = reinterpret_cast<pfn_remote_close_t>(dlsym(g_cdsp_so, "remote_handle64_close"));
    g_fn_sess_ctrl = reinterpret_cast<pfn_remote_sess_ctrl_t>(
        dlsym(g_cdsp_so, "remote_session_control")
    );
    g_fn_rpcmem_init = reinterpret_cast<pfn_rpcmem_void_t>(dlsym(g_cdsp_so, "rpcmem_init"));
    g_fn_rpcmem_deinit = reinterpret_cast<pfn_rpcmem_void_t>(dlsym(g_cdsp_so, "rpcmem_deinit"));
    g_fn_rpcmem_alloc2 = reinterpret_cast<pfn_rpcmem_alloc2_t>(dlsym(g_cdsp_so, "rpcmem_alloc2"));
    g_fn_rpcmem_free = reinterpret_cast<pfn_rpcmem_free_t>(dlsym(g_cdsp_so, "rpcmem_free"));
    g_fn_rpcmem_to_fd = reinterpret_cast<pfn_rpcmem_to_fd_t>(dlsym(g_cdsp_so, "rpcmem_to_fd"));
    HL_ASSERT(sizeof(void *) == 8u);
    return g_fn_open != nullptr && g_fn_invoke != nullptr && g_fn_close != nullptr &&
        g_fn_sess_ctrl != nullptr && g_fn_rpcmem_alloc2 != nullptr && g_fn_rpcmem_free != nullptr;
}

static bool linux_open_ioctl_unsigned(const char *shell_arg) noexcept {
    HL_ASSERT(g_use_ioctl && g_fastrpc_fd < 0);
    g_fastrpc_fd = open("/dev/fastrpc-cdsp", O_RDWR | O_CLOEXEC);
    if (g_fastrpc_fd < 0) {
        std::printf("LINUX_ERR open /dev/fastrpc-cdsp failed\n");
        return false;
    }
    const char *cands[4] = {
        shell_arg,
        "/usr/lib/dsp/cdsp/fastrpc_shell_unsigned_3",
        "/usr/lib/dsp/fastrpc_shell_unsigned_3",
        "/vendor/dsp/cdsp/fastrpc_shell_unsigned_3"
    };
    int sfd = -1;
    struct stat st = {};
    for (u32 i = 0u; i < 4u && sfd < 0; ++i) {
        if (cands[i] != nullptr && stat(cands[i], &st) == 0 && st.st_size > 0) {
            sfd = open(cands[i], O_RDONLY | O_CLOEXEC);
        }
    }
    if (sfd < 0) {
        std::printf("LINUX_ERR fastrpc_shell_unsigned_3 not found\n");
        return false;
    }
    void *elf = mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, sfd, 0);
    hl_linux_fastrpc_init_create init = {};
    init.filelen = static_cast<uint32_t>(st.st_size);
    init.filefd = sfd;
    init.attrs = HL_FASTRPC_MODE_UNSIGNED_MODULE;
    init.file = reinterpret_cast<uintptr_t>(elf);
    const int rc = ioctl(g_fastrpc_fd, HL_FASTRPC_IOCTL_INIT_CREATE, &init);
    if (elf != MAP_FAILED) {
        munmap(elf, static_cast<size_t>(st.st_size));
    }
    close(sfd);
    HL_ASSERT(sizeof(init) == 24u);
    if (rc != 0) {
        std::printf("LINUX_ERR INIT_CREATE unsigned pd rc=%d\n", rc);
        return false;
    }
    return true;
}

static void *linux_alloc_shared(u64 size) noexcept {
    HL_ASSERT(size > 0u);
    HL_ASSERT(g_use_ioctl || g_fn_rpcmem_alloc2 != nullptr);
    if (!g_use_ioctl) {
        return g_fn_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_FLAG_UNCACHED, size);
    }
    hl_linux_fastrpc_alloc_dma_buf req = {};
    req.size = size;
    if (ioctl(g_fastrpc_fd, HL_FASTRPC_IOCTL_ALLOC_DMA_BUFF, &req) != 0 || req.fd < 0) {
        return nullptr;
    }
    void *p = mmap(
        nullptr, static_cast<size_t>(size), PROT_READ | PROT_WRITE, MAP_SHARED, req.fd, 0
    );
    if (p == MAP_FAILED) {
        close(req.fd);
        return nullptr;
    }
    for (u32 i = 0u; i < 16u; ++i) {
        if (g_dma_slots[i].active == 0u) {
            g_dma_slots[i] = {p, size, req.fd, 1u};
            return p;
        }
    }
    munmap(p, static_cast<size_t>(size));
    close(req.fd);
    return nullptr;
}

static void linux_free_shared(void *ptr) noexcept {
    HL_ASSERT(ptr != nullptr || !g_use_ioctl);
    HL_ASSERT(g_use_ioctl || g_fn_rpcmem_free != nullptr);
    if (ptr == nullptr) {
        return;
    }
    if (!g_use_ioctl) {
        g_fn_rpcmem_free(ptr);
        return;
    }
    for (u32 i = 0u; i < 16u; ++i) {
        if (g_dma_slots[i].active != 0u && g_dma_slots[i].ptr == ptr) {
            munmap(ptr, static_cast<size_t>(g_dma_slots[i].size));
            close(g_dma_slots[i].fd);
            g_dma_slots[i].active = 0u;
            return;
        }
    }
}

struct LinuxRingCtx {
    remote_handle64 handle;
    uint8_t *ring_ptr;
    uint8_t *w_ptr;
    uint8_t *x_ptr;
    uint8_t *y_ptr;
    volatile int rpc_rc;
    volatile int rpc_done;
    uint64_t packets_processed;
    uint64_t total_dsp_cycles;
};

static void *linux_ring_worker(void *arg) noexcept {
    auto *ctx = static_cast<LinuxRingCtx *>(arg);
    HL_ASSERT(ctx != nullptr && ctx->handle != 0);
    HL_ASSERT(ctx->ring_ptr != nullptr && ctx->w_ptr != nullptr);
    uint64_t pkts = 0u, cyc = 0u;
    ctx->rpc_rc = hexlight_htp_ring_run(
        ctx->handle, HTP_MAX_WORKERS, ctx->ring_ptr, 4096,
        ctx->w_ptr, 8 * 1024 * 1024, ctx->x_ptr, 512 * 1024,
        ctx->y_ptr, 4 * 1024 * 1024, &pkts, &cyc
    );
    ctx->packets_processed = pkts;
    ctx->total_dsp_cycles = cyc;
    __atomic_store_n(&ctx->rpc_done, 1, __ATOMIC_RELEASE);
    return nullptr;
}

static bool linux_run_ring_smoke(remote_handle64 handle, Arena *arena) noexcept {
    HL_ASSERT(handle != 0 && arena != nullptr);
    LinuxRingCtx ctx = {
        handle, static_cast<uint8_t *>(linux_alloc_shared(4096u)),
        static_cast<uint8_t *>(linux_alloc_shared(8ULL * 1024ULL * 1024ULL)),
        static_cast<uint8_t *>(linux_alloc_shared(512ULL * 1024ULL)),
        static_cast<uint8_t *>(linux_alloc_shared(4ULL * 1024ULL * 1024ULL)),
        0, 0, 0u, 0u
    };
    HL_ASSERT(sizeof(htp_shm_ring) == 320u);
    if (!ctx.ring_ptr || !ctx.w_ptr || !ctx.x_ptr || !ctx.y_ptr) {
        linux_free_shared(ctx.ring_ptr);
        linux_free_shared(ctx.w_ptr);
        linux_free_shared(ctx.x_ptr);
        linux_free_shared(ctx.y_ptr);
        return false;
    }
    auto *ring = reinterpret_cast<htp_shm_ring *>(ctx.ring_ptr);
    std::memset(ring, 0, sizeof(*ring));
    pthread_t th = 0;
    bool ok = (pthread_create(&th, nullptr, linux_ring_worker, &ctx) == 0);
    for (u32 spin = 0u; ok && spin < 5000000u; ++spin) {
        if (__atomic_load_n(&ring->dsp_ready, __ATOMIC_ACQUIRE) != 0u) {
            break;
        }
        if (__atomic_load_n(&ctx.rpc_done, __ATOMIC_ACQUIRE) != 0) {
            ok = false;
            break;
        }
        sched_yield();
    }
    ok = ok && (ring->magic == HTP_RING_MAGIC) && (ring->dsp_ready != 0u);
    if (ok) {
        ring->req = {
            HTP_QUEUE_MAGIC, HTP_OP_PING, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0ULL, 0ULL, 0ULL
        };
        __atomic_store_n(&ring->req_seq, 1u, __ATOMIC_RELEASE);
        while (__atomic_load_n(&ring->resp_seq, __ATOMIC_ACQUIRE) != 1u &&
               __atomic_load_n(&ctx.rpc_done, __ATOMIC_ACQUIRE) == 0) {
            sched_yield();
        }
        ok = (ring->resp_seq == 1u) && (ring->resp.status == 0);
        ring->req = {
            HTP_QUEUE_MAGIC, HTP_OP_SHUTDOWN, 2u, 0u, 0u, 0u, 0u, 0u,
            0u, 0u, 0u, 0u, 0ULL, 0ULL, 0ULL
        };
        __atomic_store_n(&ring->req_seq, 2u, __ATOMIC_RELEASE);
    }
    if (th != 0) {
        pthread_join(th, nullptr);
    }
    std::printf(
        "LINUX_RING packets=%llu cycles=%llu status=%s\n",
        static_cast<unsigned long long>(ctx.packets_processed),
        static_cast<unsigned long long>(ctx.total_dsp_cycles),
        (ok && ctx.rpc_rc == 0) ? "PASS" : "FAIL"
    );
    linux_free_shared(ctx.ring_ptr);
    linux_free_shared(ctx.w_ptr);
    linux_free_shared(ctx.x_ptr);
    linux_free_shared(ctx.y_ptr);
    return ok && (ctx.rpc_rc == 0);
}
#endif

static bool linux_offline_self_test(Arena *arena) noexcept {
    HL_ASSERT(arena != nullptr && arena->base != nullptr);
    HL_ASSERT(sizeof(htp_shm_ring) == 320u);
    const u32 n = 64u, k = 128u, b = 6u;
    const u64 mark = arena_checkpoint(arena);
    const u64 raw_b = (n / 16u) * (k / 16u) * 8u * b * 2u;
    u16 *raw = static_cast<u16 *>(arena_alloc_aligned(arena, raw_b, 128u));
    u32 *htp = static_cast<u32 *>(arena_alloc_aligned(arena, exl3_matrix_htp_bytes(n, k, b), 128u));
    f32 *suh = static_cast<f32 *>(arena_alloc_aligned(arena, k * 4u, 128u));
    f32 *svh = static_cast<f32 *>(arena_alloc_aligned(arena, n * 4u, 128u));
    f32 *x = static_cast<f32 *>(arena_alloc_aligned(arena, k * 4u, 128u));
    f64 *y_ref = static_cast<f64 *>(arena_alloc_aligned(arena, n * 8u, 128u));
    Prng rng;
    prng_init(&rng, 0xC0DEULL);
    for (u64 i = 0u; i < exl3_matrix_raw_words(n, k, b); ++i) {
        raw[i] = static_cast<u16>(prng_u64(&rng) & 0xFFFFu);
    }
    for (u32 i = 0u; i < k; ++i) { suh[i] = 0.5f; x[i] = prng_f32_signed(&rng); }
    for (u32 i = 0u; i < n; ++i) { svh[i] = 0.05f; }
    const bool ok = (exl3_repack_raw_to_htp(raw, n, k, b, htp) == STATUS_OK) &&
        (exl3_reference_gemv_f64(raw, suh, svh, x, n, k, b, arena, y_ref) == STATUS_OK);
    std::printf("LINUX_ARM64_SELFTEST abi=320B status=%s\n", ok ? "PASS" : "FAIL");
    arena_rewind(arena, mark);
    return ok;
}

int main(int argc, char **argv) {
    Arena arena;
    arena_init(&arena, g_linux_arena_buf, sizeof(g_linux_arena_buf));
    if (argc >= 2 && std::strcmp(argv[1], "--self-test") == 0) {
        return linux_offline_self_test(&arena) ? 0 : 1;
    }
#ifdef __linux__
    const char *shell_path = nullptr;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--transport") == 0 && std::strcmp(argv[i + 1], "ioctl") == 0) {
            g_use_ioctl = true;
        } else if (std::strcmp(argv[i], "--shell") == 0) {
            shell_path = argv[i + 1];
        }
    }
    if (g_use_ioctl ? !linux_open_ioctl_unsigned(shell_path) : !linux_load_cdsprpc()) {
        return 1;
    }
    if (!g_use_ioctl && g_fn_rpcmem_init != nullptr) {
        g_fn_rpcmem_init();
    }
    struct remote_rpc_control_unsigned_module uns = {CDSP_DOMAIN_ID, 1};
    (void) remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &uns, sizeof(uns));
    const char *uri =
        "file:///libhexlight-htp-v81.so?hexlight_htp_skel_handle_invoke&_modver=1.0&_dom=cdsp";
    remote_handle64 handle = 0ULL;
    bool ok = (hexlight_htp_open(uri, &handle) == 0);
    if (ok) {
        uint32_t nt = 0u, nhvx = 0u, nhmx = 0u;
        uint64_t vtcm = 0ULL;
        ok = ok && (hexlight_htp_query_hw(handle, &nt, &nhvx, &nhmx, &vtcm) == 0);
        std::printf(
            "LINUX_HTP_HW transport=%s threads=%u hvx=%u hmx=%u vtcm=%lluB\n",
            g_use_ioctl ? "ioctl" : "cdsp", nt, nhvx, nhmx,
            static_cast<unsigned long long>(vtcm)
        );
        ok = ok && linux_run_ring_smoke(handle, &arena);
        (void) hexlight_htp_close(handle);
    }
    if (!g_use_ioctl && g_fn_rpcmem_deinit != nullptr) {
        g_fn_rpcmem_deinit();
    }
    if (g_fastrpc_fd >= 0) {
        close(g_fastrpc_fd);
    }
    return ok ? 0 : 1;
#else
    (void) argc;
    (void) argv;
    std::printf("LINUX_ARM64_ERR requires Linux host runtime (use --self-test offline)\n");
    return 1;
#endif
}
