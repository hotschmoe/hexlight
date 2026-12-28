// Streaming mmap-capable EXL3 safetensors inspector and .hlx repacker CLI.

#include "../core/arena.hpp"
#include "../core/prng.hpp"
#include "../core/types.hpp"
#include "../exl3/exl3_codec.hpp"
#include "../qwen4/qwen4_spec.hpp"
#include "../safetensors/exl3_shard.hpp"
#include "../safetensors/safetensors.hpp"
#include "../sim/npu_sim.hpp"

#include <cstdio>
#include <cstring>

#if defined(HL_USE_WIN32_MMAP)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(HL_USE_POSIX_MMAP)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace hexlight {

alignas(128) static u8 g_repack_arena_buf[16ULL * 1024ULL * 1024ULL];
alignas(128) static u8 g_write_buf[1024ULL * 1024ULL];
alignas(128) static const u8 g_empty_sentinel = 0u;

#if defined(HL_USE_WIN32_MMAP)

struct MappedFile {
    const u8 *data;
    u64 size_bytes;
    HANDLE file_handle;
    HANDLE map_handle;
};

struct StreamFile {
    HANDLE file_handle;
};

static bool platform_map_readonly(const char *path, MappedFile *out) noexcept {
    HL_ASSERT(path != nullptr);
    HL_ASSERT(out != nullptr);
    std::memset(out, 0, sizeof(*out));
    out->file_handle = INVALID_HANDLE_VALUE;
    const HANDLE fh = CreateFileA(
        path, GENERIC_READ, FILE_SHARE_READ, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr
    );
    if (fh == INVALID_HANDLE_VALUE) {
        return false;
    }
    LARGE_INTEGER sz = {};
    if (!GetFileSizeEx(fh, &sz) || sz.QuadPart < 0) {
        CloseHandle(fh);
        return false;
    }
    if (sz.QuadPart == 0) {
        out->file_handle = fh;
        out->data = &g_empty_sentinel;
        out->size_bytes = 0u;
        return true;
    }
    const HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0u, 0u, nullptr);
    if (mh == nullptr) {
        CloseHandle(fh);
        return false;
    }
    const void *view = MapViewOfFile(mh, FILE_MAP_READ, 0u, 0u, 0u);
    if (view == nullptr) {
        CloseHandle(mh);
        CloseHandle(fh);
        return false;
    }
    out->file_handle = fh;
    out->map_handle = mh;
    out->data = static_cast<const u8 *>(view);
    out->size_bytes = static_cast<u64>(sz.QuadPart);
    return true;
}

static void platform_unmap_readonly(MappedFile *mf) noexcept {
    HL_ASSERT(mf != nullptr);
    if (mf->map_handle != nullptr) {
        if (mf->data != nullptr && mf->data != &g_empty_sentinel) {
            UnmapViewOfFile(mf->data);
        }
        CloseHandle(mf->map_handle);
    }
    if (mf->file_handle != INVALID_HANDLE_VALUE && mf->file_handle != nullptr) {
        CloseHandle(mf->file_handle);
    }
    HL_ASSERT(mf->size_bytes == 0u || mf->data != nullptr);
    std::memset(mf, 0, sizeof(*mf));
}

static bool platform_open_write(const char *path, StreamFile *out) noexcept {
    HL_ASSERT(path != nullptr);
    HL_ASSERT(out != nullptr);
    out->file_handle = CreateFileA(
        path, GENERIC_WRITE, 0u, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr
    );
    return out->file_handle != INVALID_HANDLE_VALUE;
}

static bool platform_write_bytes(StreamFile *sf, const u8 *data, u64 bytes) noexcept {
    HL_ASSERT(sf != nullptr);
    HL_ASSERT(data != nullptr || bytes == 0u);
    u64 off = 0u;
    while (off < bytes) {
        const u64 rem = bytes - off;
        const DWORD chunk = static_cast<DWORD>(rem > 0x4000000ULL ? 0x4000000ULL : rem);
        DWORD written = 0u;
        if (!WriteFile(sf->file_handle, data + off, chunk, &written, nullptr) ||
            written != chunk) {
            return false;
        }
        off += written;
    }
    return true;
}

static bool platform_rewrite_zero(StreamFile *sf, const u8 *data, u64 bytes) noexcept {
    HL_ASSERT(sf != nullptr);
    HL_ASSERT(data != nullptr && bytes > 0u);
    LARGE_INTEGER pos = {};
    if (!SetFilePointerEx(sf->file_handle, pos, nullptr, FILE_BEGIN)) {
        return false;
    }
    return platform_write_bytes(sf, data, bytes);
}

static void platform_close_write(StreamFile *sf) noexcept {
    HL_ASSERT(sf != nullptr);
    HL_ASSERT(sf->file_handle != INVALID_HANDLE_VALUE);
    if (sf->file_handle != INVALID_HANDLE_VALUE) {
        CloseHandle(sf->file_handle);
        sf->file_handle = INVALID_HANDLE_VALUE;
    }
}

#elif defined(HL_USE_POSIX_MMAP)

struct MappedFile {
    const u8 *data;
    u64 size_bytes;
    int fd;
    u32 pad0;
};

struct StreamFile {
    int fd;
    u32 pad0;
};

static bool platform_map_readonly(const char *path, MappedFile *out) noexcept {
    HL_ASSERT(path != nullptr);
    HL_ASSERT(out != nullptr);
    std::memset(out, 0, sizeof(*out));
    out->fd = -1;
    const int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return false;
    }
    struct stat st = {};
    if (fstat(fd, &st) != 0 || st.st_size < 0) {
        close(fd);
        return false;
    }
    if (st.st_size == 0) {
        out->fd = fd;
        out->data = &g_empty_sentinel;
        out->size_bytes = 0u;
        return true;
    }
    void *ptr = mmap(nullptr, static_cast<u64>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
        close(fd);
        return false;
    }
    out->fd = fd;
    out->data = static_cast<const u8 *>(ptr);
    out->size_bytes = static_cast<u64>(st.st_size);
    return true;
}

static void platform_unmap_readonly(MappedFile *mf) noexcept {
    HL_ASSERT(mf != nullptr);
    if (mf->data != nullptr && mf->data != &g_empty_sentinel && mf->size_bytes > 0u) {
        munmap(const_cast<u8 *>(mf->data), mf->size_bytes);
    }
    if (mf->fd >= 0) {
        close(mf->fd);
    }
    HL_ASSERT(mf->size_bytes == 0u || mf->data != nullptr);
    std::memset(mf, 0, sizeof(*mf));
}

static bool platform_open_write(const char *path, StreamFile *out) noexcept {
    HL_ASSERT(path != nullptr);
    HL_ASSERT(out != nullptr);
    out->fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    return out->fd >= 0;
}

static bool platform_write_bytes(StreamFile *sf, const u8 *data, u64 bytes) noexcept {
    HL_ASSERT(sf != nullptr);
    HL_ASSERT(data != nullptr || bytes == 0u);
    u64 off = 0u;
    while (off < bytes) {
        const i64 n = write(sf->fd, data + off, bytes - off);
        if (n <= 0) {
            return false;
        }
        off += static_cast<u64>(n);
    }
    return true;
}

static bool platform_rewrite_zero(StreamFile *sf, const u8 *data, u64 bytes) noexcept {
    HL_ASSERT(sf != nullptr);
    HL_ASSERT(data != nullptr && bytes > 0u);
    if (lseek(sf->fd, 0, SEEK_SET) != 0) {
        return false;
    }
    return platform_write_bytes(sf, data, bytes);
}

static void platform_close_write(StreamFile *sf) noexcept {
    HL_ASSERT(sf != nullptr);
    HL_ASSERT(sf->fd >= 0);
    if (sf->fd >= 0) {
        close(sf->fd);
        sf->fd = -1;
    }
}

#else

inline constexpr u64 STDIO_MAP_CAP_BYTES = 16ULL * 1024ULL * 1024ULL;
alignas(128) static u8 g_stdio_file_buf[2][STDIO_MAP_CAP_BYTES];
static bool g_stdio_slot_in_use[2] = {false, false};

struct MappedFile {
    const u8 *data;
    u64 size_bytes;
    u32 slot_idx;
    u32 pad0;
};

struct StreamFile {
    std::FILE *fp;
};

static bool platform_map_readonly(const char *path, MappedFile *out) noexcept {
    HL_ASSERT(path != nullptr);
    HL_ASSERT(out != nullptr);
    std::memset(out, 0, sizeof(*out));
    u32 slot = 2u;
    for (u32 i = 0u; i < 2u; ++i) {
        if (!g_stdio_slot_in_use[i]) {
            slot = i;
            break;
        }
    }
    if (slot >= 2u) {
        return false;
    }
    std::FILE *fp = std::fopen(path, "rb");
    if (fp == nullptr) {
        return false;
    }
    const u64 n = static_cast<u64>(
        std::fread(g_stdio_file_buf[slot], 1u, STDIO_MAP_CAP_BYTES, fp)
    );
    const int extra = std::fgetc(fp);
    std::fclose(fp);
    if (extra != EOF) {
        return false;
    }
    g_stdio_slot_in_use[slot] = true;
    out->data = (n == 0u) ? &g_empty_sentinel : g_stdio_file_buf[slot];
    out->size_bytes = n;
    out->slot_idx = slot;
    return true;
}

static void platform_unmap_readonly(MappedFile *mf) noexcept {
    HL_ASSERT(mf != nullptr);
    HL_ASSERT(mf->size_bytes <= STDIO_MAP_CAP_BYTES);
    if (mf->data != nullptr && mf->slot_idx < 2u) {
        g_stdio_slot_in_use[mf->slot_idx] = false;
    }
    std::memset(mf, 0, sizeof(*mf));
}

static bool platform_open_write(const char *path, StreamFile *out) noexcept {
    HL_ASSERT(path != nullptr);
    HL_ASSERT(out != nullptr);
    out->fp = std::fopen(path, "wb");
    return out->fp != nullptr;
}

static bool platform_write_bytes(StreamFile *sf, const u8 *data, u64 bytes) noexcept {
    HL_ASSERT(sf != nullptr);
    HL_ASSERT(data != nullptr || bytes == 0u);
    if (bytes == 0u) {
        return true;
    }
    return std::fwrite(data, 1u, bytes, sf->fp) == bytes;
}

static bool platform_rewrite_zero(StreamFile *sf, const u8 *data, u64 bytes) noexcept {
    HL_ASSERT(sf != nullptr);
    HL_ASSERT(data != nullptr && bytes > 0u);
    if (std::fseek(sf->fp, 0L, SEEK_SET) != 0) {
        return false;
    }
    return platform_write_bytes(sf, data, bytes);
}

static void platform_close_write(StreamFile *sf) noexcept {
    HL_ASSERT(sf != nullptr);
    HL_ASSERT(sf->fp != nullptr);
    if (sf->fp != nullptr) {
        std::fclose(sf->fp);
        sf->fp = nullptr;
    }
}

#endif

struct HlxStreamWriter {
    StreamFile file;
    u8 *buf;
    u64 buf_cap;
    u64 buf_pos;
    u64 bytes_written;
    u64 data_offset;
    u64 payload_digest;
};

static bool writer_flush(HlxStreamWriter *w) noexcept {
    HL_ASSERT(w != nullptr);
    HL_ASSERT(w->buf_pos <= w->buf_cap);
    if (w->buf_pos == 0u) {
        return true;
    }
    const bool ok = platform_write_bytes(&w->file, w->buf, w->buf_pos);
    w->buf_pos = 0u;
    return ok;
}

static bool writer_append(HlxStreamWriter *w, const u8 *data, u64 bytes) noexcept {
    HL_ASSERT(w != nullptr);
    HL_ASSERT(data != nullptr || bytes == 0u);
    HL_ASSERT(w->bytes_written >= w->data_offset || w->bytes_written + bytes <= w->data_offset);
    if (w->bytes_written >= w->data_offset && bytes > 0u) {
        w->payload_digest = fnv1a_update_bytes(w->payload_digest, data, bytes);
    }
    u64 off = 0u;
    while (off < bytes) {
        const u64 space = w->buf_cap - w->buf_pos;
        const u64 take = (bytes - off < space) ? (bytes - off) : space;
        std::memcpy(w->buf + w->buf_pos, data + off, take);
        w->buf_pos += take;
        w->bytes_written += take;
        off += take;
        if (w->buf_pos == w->buf_cap && !writer_flush(w)) {
            return false;
        }
    }
    return true;
}

static bool writer_append_zeros(HlxStreamWriter *w, u64 count) noexcept {
    HL_ASSERT(w != nullptr);
    HL_ASSERT(w->bytes_written >= w->data_offset || w->bytes_written + count <= w->data_offset);
    static const u8 zeros[128] = {};
    u64 rem = count;
    while (rem > 0u) {
        const u64 chunk = (rem < sizeof(zeros)) ? rem : sizeof(zeros);
        if (!writer_append(w, zeros, chunk)) {
            return false;
        }
        rem -= chunk;
    }
    return true;
}

static bool stream_one_layer_data(
    const MappedFile *in_file,
    const StHeader *st,
    const Exl3LayerRef &ref,
    const HlxLayerEntry &ent,
    HlxStreamWriter *w
) noexcept {
    HL_ASSERT(in_file != nullptr && st != nullptr);
    HL_ASSERT(w != nullptr);
    const StTensorDesc &tr = st->tensors[ref.trellis_idx];
    const u8 *raw_base = in_file->data + st->payload_offset + tr.data_begin;
    const u64 exp_raw_bytes = ref.htp_bytes / static_cast<u64>(ref.expert_count);
    const u32 sk_count = ref.cols_k / EXL3_SUPERTILE_K;
    const u32 sn_count = ref.rows_n / EXL3_SUPERTILE_N;
    const u64 st_bytes = exl3_supertile_bytes(ref.bits2);
    u32 tmp_st[EXL3_MAX_WORDS_PER_LANE * EXL3_SUPERTILE_LANES];
    for (u32 e = 0u; e < ref.expert_count; ++e) {
        const u8 *exp_raw = raw_base + static_cast<u64>(e) * exp_raw_bytes;
        for (u32 sn = 0u; sn < sn_count; ++sn) {
            for (u32 sk = 0u; sk < sk_count; ++sk) {
                if (exl3_repack_supertile_bytes(
                        exp_raw, ref.rows_n, ref.cols_k, sk, sn, ref.bits2, tmp_st
                    ) != STATUS_OK ||
                    !writer_append(w, reinterpret_cast<const u8 *>(tmp_st), st_bytes)) {
                    return false;
                }
            }
        }
    }
    const StTensorDesc &suh = st->tensors[ref.suh_idx];
    const StTensorDesc &svh = st->tensors[ref.svh_idx];
    return writer_append_zeros(w, ent.suh_offset - w->bytes_written) &&
        writer_append(w, in_file->data + st->payload_offset + suh.data_begin, ref.suh_bytes) &&
        writer_append_zeros(w, ent.svh_offset - w->bytes_written) &&
        writer_append(w, in_file->data + st->payload_offset + svh.data_begin, ref.svh_bytes);
}

static bool stream_pack_hlx(
    const MappedFile *in_file,
    const StHeader *st,
    const Exl3ShardIndex *shard,
    Arena *arena,
    const char *out_path,
    HlxFileHeader *hdr_out
) noexcept {
    HL_ASSERT(in_file != nullptr && st != nullptr && shard != nullptr);
    HL_ASSERT(arena != nullptr && out_path != nullptr && hdr_out != nullptr);
    const u64 mark = arena_checkpoint(arena);
    HlxLayerEntry *entries = nullptr;
    if (shard->layer_count > 0u) {
        const u64 ebytes = static_cast<u64>(shard->layer_count) * sizeof(HlxLayerEntry);
        if (!arena_can_alloc_aligned(arena, ebytes, 16u)) {
            return false;
        }
        entries = static_cast<HlxLayerEntry *>(arena_alloc_aligned(arena, ebytes, 16u));
    }
    if (hlx_plan_layout(st, shard, hdr_out, entries) != STATUS_OK) {
        arena_rewind(arena, mark);
        return false;
    }
    HlxStreamWriter w = {};
    w.buf = g_write_buf;
    w.buf_cap = sizeof(g_write_buf);
    w.data_offset = hdr_out->data_offset;
    w.payload_digest = fnv1a_init();
    if (!platform_open_write(out_path, &w.file)) {
        arena_rewind(arena, mark);
        return false;
    }
    bool ok = writer_append(&w, reinterpret_cast<const u8 *>(hdr_out), sizeof(*hdr_out));
    if (ok && shard->layer_count > 0u) {
        ok = writer_append(&w, reinterpret_cast<const u8 *>(entries), hdr_out->entry_table_bytes);
    }
    for (u32 i = 0u; ok && i < shard->layer_count; ++i) {
        const Exl3LayerRef &ref = shard->layers[i];
        const u8 zero = 0u;
        ok = writer_append(&w, st->header_json + ref.name_offset, ref.name_len) &&
            writer_append(&w, &zero, 1u);
    }
    ok = ok && writer_append_zeros(&w, hdr_out->data_offset - w.bytes_written);
    for (u32 i = 0u; ok && i < shard->layer_count; ++i) {
        ok = stream_one_layer_data(in_file, st, shard->layers[i], entries[i], &w);
    }
    ok = ok && writer_append_zeros(&w, hdr_out->total_file_bytes - w.bytes_written) &&
        writer_flush(&w);
    if (ok) {
        hdr_out->payload_digest_fnv1a = w.payload_digest;
        ok = platform_rewrite_zero(
            &w.file, reinterpret_cast<const u8 *>(hdr_out), sizeof(*hdr_out)
        );
    }
    platform_close_write(&w.file);
    arena_rewind(arena, mark);
    return ok;
}

static f64 repack_compute_nmse(const f64 *ref, const f32 *act, u32 count) noexcept {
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

static bool spot_check_layer0(
    const MappedFile *in_file,
    const StHeader *st,
    const Exl3ShardIndex *shard,
    const MappedFile *hlx_file,
    Arena *arena
) noexcept {
    HL_ASSERT(in_file != nullptr && st != nullptr && shard != nullptr);
    HL_ASSERT(hlx_file != nullptr && arena != nullptr);
    if (shard->layer_count == 0u) {
        std::printf("REPACK_SPOT_CHECK layers=0 status=SKIP\n");
        return true;
    }
    HlxFileHeader hdr;
    const HlxLayerEntry *entries = nullptr;
    if (hlx_validate_buffer(hlx_file->data, hlx_file->size_bytes, true, &hdr, &entries) !=
        STATUS_OK) {
        return false;
    }
    const Exl3LayerRef &ref = shard->layers[0];
    const HlxLayerEntry &ent = entries[0];
    const StTensorDesc &tr = st->tensors[ref.trellis_idx];
    const u8 *raw_ptr = in_file->data + st->payload_offset + tr.data_begin;
    const u64 mark = arena_checkpoint(arena);
    const u64 exp_raw_bytes = ref.htp_bytes / static_cast<u64>(ref.expert_count);
    const u16 *raw_u16 = nullptr;
    if (is_aligned_ptr(raw_ptr, 2u)) {
        raw_u16 = reinterpret_cast<const u16 *>(raw_ptr);
    } else if (arena_can_alloc_aligned(arena, exp_raw_bytes, 128u)) {
        u8 *copy = static_cast<u8 *>(arena_alloc_aligned(arena, exp_raw_bytes, 128u));
        std::memcpy(copy, raw_ptr, exp_raw_bytes);
        raw_u16 = reinterpret_cast<const u16 *>(copy);
    } else {
        arena_rewind(arena, mark);
        return false;
    }
    const u64 need = static_cast<u64>(ref.cols_k) * 8u + static_cast<u64>(ref.rows_n) * 16u;
    if (!arena_can_alloc_aligned(arena, need + 512u, 128u)) {
        arena_rewind(arena, mark);
        return false;
    }
    f32 *suh = static_cast<f32 *>(arena_alloc_aligned(arena, ref.cols_k * 4u, 128u));
    f32 *svh = static_cast<f32 *>(arena_alloc_aligned(arena, ref.rows_n * 4u, 128u));
    f32 *x_in = static_cast<f32 *>(arena_alloc_aligned(arena, ref.cols_k * 4u, 128u));
    f32 *y_sim = static_cast<f32 *>(arena_alloc_aligned(arena, ref.rows_n * 4u, 128u));
    f64 *y_ref = static_cast<f64 *>(arena_alloc_aligned(arena, ref.rows_n * 8u, 128u));
    (void) hlx_load_scales_f32(hlx_file->data + ent.suh_offset, ref.cols_k, ref.scale_dtype, suh);
    (void) hlx_load_scales_f32(hlx_file->data + ent.svh_offset, ref.rows_n, ref.scale_dtype, svh);
    Prng rng;
    prng_init(&rng, 0x5107ULL);
    for (u32 k = 0u; k < ref.cols_k; ++k) {
        x_in[k] = prng_f32_signed(&rng);
    }
    const u32 *htp_ptr = reinterpret_cast<const u32 *>(hlx_file->data + ent.htp_offset);
    NpuSimStats stats = {};
    const NpuSimConfig cfg = {
        HEXAGON_V81_VTCM_BYTES, 8u, 128u, SIM_MODE_HVX_FP32, FAULT_NONE, 0u
    };
    const bool ok = exl3_reference_gemv_f64(
            raw_u16, suh, svh, x_in, ref.rows_n, ref.cols_k, ref.bits2, arena, y_ref
        ) == STATUS_OK &&
        npu_sim_exl3_gemv(
            &cfg, htp_ptr, suh, svh, x_in, ref.rows_n, ref.cols_k, ref.bits2,
            arena, y_sim, &stats
        ) == STATUS_OK;
    const f64 nmse = ok ? repack_compute_nmse(y_ref, y_sim, ref.rows_n) : 1.0;
    const bool pass = ok && (nmse <= 1e-5);
    std::printf(
        "REPACK_SPOT_CHECK layer=0 shape=%ux%u bits2=%u nmse=%.6e status=%s\n",
        ref.cols_k, ref.rows_n, ref.bits2, nmse, pass ? "PASS" : "FAIL"
    );
    arena_rewind(arena, mark);
    return pass;
}

static int cmd_inspect(const char *in_path, Arena *arena) noexcept {
    HL_ASSERT(in_path != nullptr);
    HL_ASSERT(arena != nullptr);
    MappedFile mf = {};
    if (!platform_map_readonly(in_path, &mf)) {
        std::printf("REPACK_ERR stage=open path=%s\n", in_path);
        return 1;
    }
    StHeader st = {};
    const Status ps = st_parse_buffer(mf.data, mf.size_bytes, arena, &st);
    if (ps != STATUS_OK) {
        platform_unmap_readonly(&mf);
        std::printf("REPACK_ERR stage=parse_st status=%u\n", ps);
        return 1;
    }
    Exl3ShardIndex idx = {};
    const Status ds = exl3_shard_discover(&st, arena, &idx);
    platform_unmap_readonly(&mf);
    if (ds != STATUS_OK) {
        std::printf("REPACK_ERR stage=discover_exl3 status=%u\n", ds);
        return 1;
    }
    std::printf(
        "REPACK_INSPECT tensors=%u exl3_layers=%u non_exl3=%u "
        "raw_bytes=%llu htp_bytes=%llu scale_bytes=%llu\n",
        st.tensor_count, idx.layer_count, idx.non_exl3_tensor_count,
        static_cast<unsigned long long>(idx.total_raw_trellis_bytes),
        static_cast<unsigned long long>(idx.total_htp_bytes),
        static_cast<unsigned long long>(idx.total_scale_bytes)
    );
    std::printf(
        "REPACK_BITRATES bits2_4=%u bits2_5=%u bits2_6=%u bits2_7=%u bits2_8=%u "
        "bits2_10=%u bits2_12=%u bits2_14=%u bits2_16=%u\n",
        idx.count_by_bits2[4], idx.count_by_bits2[5], idx.count_by_bits2[6],
        idx.count_by_bits2[7], idx.count_by_bits2[8], idx.count_by_bits2[10],
        idx.count_by_bits2[12], idx.count_by_bits2[14], idx.count_by_bits2[16]
    );
    return 0;
}

static int cmd_verify(const char *hlx_path) noexcept {
    HL_ASSERT(hlx_path != nullptr);
    HL_ASSERT(sizeof(HlxFileHeader) == 128u);
    MappedFile mf = {};
    if (!platform_map_readonly(hlx_path, &mf)) {
        std::printf("REPACK_ERR stage=open path=%s\n", hlx_path);
        return 1;
    }
    HlxFileHeader hdr = {};
    const Status vs = hlx_validate_buffer(mf.data, mf.size_bytes, true, &hdr, nullptr);
    platform_unmap_readonly(&mf);
    if (vs != STATUS_OK) {
        std::printf("REPACK_ERR stage=verify_hlx status=%u\n", vs);
        return 1;
    }
    std::printf(
        "REPACK_VERIFY layers=%u total_bytes=%llu digest=0x%016llx status=PASS\n",
        hdr.layer_count,
        static_cast<unsigned long long>(hdr.total_file_bytes),
        static_cast<unsigned long long>(hdr.payload_digest_fnv1a)
    );
    return 0;
}

static int pack_post_checks(
    const MappedFile *in_mf,
    const StHeader *st,
    const Exl3ShardIndex *idx,
    const char *out_path,
    bool verify_out,
    bool spot_check,
    Arena *arena
) noexcept {
    HL_ASSERT(in_mf != nullptr && st != nullptr && idx != nullptr);
    HL_ASSERT(out_path != nullptr && arena != nullptr);
    MappedFile out_mf = {};
    if (!platform_map_readonly(out_path, &out_mf)) {
        std::printf("REPACK_ERR stage=reopen_out path=%s\n", out_path);
        return 1;
    }
    int rc = 0;
    if (verify_out) {
        HlxFileHeader vhdr = {};
        const Status vs = hlx_validate_buffer(out_mf.data, out_mf.size_bytes, true, &vhdr, nullptr);
        if (vs != STATUS_OK) {
            std::printf("REPACK_ERR stage=verify_out status=%u\n", vs);
            rc = 1;
        } else {
            std::printf(
                "REPACK_VERIFY layers=%u total_bytes=%llu digest=0x%016llx status=PASS\n",
                vhdr.layer_count,
                static_cast<unsigned long long>(vhdr.total_file_bytes),
                static_cast<unsigned long long>(vhdr.payload_digest_fnv1a)
            );
        }
    }
    if (rc == 0 && spot_check && !spot_check_layer0(in_mf, st, idx, &out_mf, arena)) {
        std::printf("REPACK_ERR stage=spot_check status=%u\n", STATUS_ORACLE_MISMATCH);
        rc = 1;
    }
    platform_unmap_readonly(&out_mf);
    return rc;
}

static int cmd_pack(
    const char *in_path,
    const char *out_path,
    bool verify_out,
    bool spot_check,
    Arena *arena
) noexcept {
    HL_ASSERT(in_path != nullptr && out_path != nullptr);
    HL_ASSERT(arena != nullptr);
    MappedFile in_mf = {};
    if (!platform_map_readonly(in_path, &in_mf)) {
        std::printf("REPACK_ERR stage=open path=%s\n", in_path);
        return 1;
    }
    StHeader st = {};
    const Status ps = st_parse_buffer(in_mf.data, in_mf.size_bytes, arena, &st);
    if (ps != STATUS_OK) {
        platform_unmap_readonly(&in_mf);
        std::printf("REPACK_ERR stage=parse_st status=%u\n", ps);
        return 1;
    }
    Exl3ShardIndex idx = {};
    const Status ds = exl3_shard_discover(&st, arena, &idx);
    if (ds != STATUS_OK) {
        platform_unmap_readonly(&in_mf);
        std::printf("REPACK_ERR stage=discover_exl3 status=%u\n", ds);
        return 1;
    }
    HlxFileHeader hdr = {};
    if (!stream_pack_hlx(&in_mf, &st, &idx, arena, out_path, &hdr)) {
        platform_unmap_readonly(&in_mf);
        std::printf("REPACK_ERR stage=stream_pack status=%u\n", STATUS_IO_ERROR);
        return 1;
    }
    std::printf(
        "REPACK_PACK layers=%u total_bytes=%llu digest=0x%016llx status=PASS\n",
        hdr.layer_count,
        static_cast<unsigned long long>(hdr.total_file_bytes),
        static_cast<unsigned long long>(hdr.payload_digest_fnv1a)
    );
    int rc = 0;
    if (verify_out || spot_check) {
        rc = pack_post_checks(&in_mf, &st, &idx, out_path, verify_out, spot_check, arena);
    }
    platform_unmap_readonly(&in_mf);
    return rc;
}

static void print_usage() noexcept {
    HL_ASSERT(sizeof(HlxFileHeader) == 128u);
    HL_ASSERT(sizeof(HlxLayerEntry) == 64u);
    std::printf(
        "Usage:\n"
        "  hexlight_repack --inspect <in.safetensors>\n"
        "  hexlight_repack --pack <in.safetensors> <out.hlx> [--verify] [--spot-check]\n"
        "  hexlight_repack --verify <in.hlx>\n"
    );
}

} // namespace hexlight

int main(int argc, char **argv) {
    using namespace hexlight;
    Arena arena;
    arena_init(&arena, g_repack_arena_buf, sizeof(g_repack_arena_buf));
    if (argc == 3 && std::strcmp(argv[1], "--inspect") == 0) {
        return cmd_inspect(argv[2], &arena);
    }
    if (argc == 3 && std::strcmp(argv[1], "--verify") == 0) {
        return cmd_verify(argv[2]);
    }
    if (argc >= 4 && std::strcmp(argv[1], "--pack") == 0) {
        bool verify_out = false;
        bool spot_check = false;
        for (int i = 4; i < argc; ++i) {
            if (std::strcmp(argv[i], "--verify") == 0) {
                verify_out = true;
            } else if (std::strcmp(argv[i], "--spot-check") == 0) {
                spot_check = true;
            } else {
                print_usage();
                return 2;
            }
        }
        return cmd_pack(argv[2], argv[3], verify_out, spot_check, &arena);
    }
    print_usage();
    return 2;
}
