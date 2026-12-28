// Host Windows ARM64 multi-shard safetensors loader, SN-major repacker, and NVMe NGram reader.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include "qwen4_loader.hpp"

#include "../core/arena.hpp"
#include "../exl3/exl3_codec.hpp"
#include "../htp/htp_math_pure.h"
#include "../safetensors/safetensors.hpp"

#include <cstdio>
#include <cstring>

namespace hexlight {

inline constexpr u32 QWEN4_MAX_FILE_SHARDS = 8u;
inline constexpr u32 QWEN4_REPACK_THREADS = 16u;
inline constexpr u64 QWEN4_TEMP_ARENA_BYTES = 64ULL * 1024ULL * 1024ULL;
inline constexpr u64 QWEN4_SLAB_ALIGN = 256ULL;
inline constexpr u64 QWEN4_VA_CEILING_BYTES = 3550ULL * 1024ULL * 1024ULL;

struct Qwen4MappedShard {
    HANDLE file_handle;
    HANDLE map_handle;
    const u8 *data;
    u64 size_bytes;
    StHeader hdr;
};

struct Qwen4ShardSet {
    Qwen4MappedShard items[QWEN4_MAX_FILE_SHARDS];
    u32 count;
    u32 embed_shard_idx;
};

struct Qwen4RepackCtx {
    const Qwen4ShardSet *shards;
    const htp_model_cfg *cfg;
    const htp_layer_desc *layers;
    const htp_mtp_desc *mtp_desc;
    void *const *slab_ptrs;
    volatile LONG next_item;
    volatile LONG failed;
};

static bool ldr_win32_pread(HANDLE fh, u64 file_off, void *dst, u32 bytes) noexcept {
    HL_ASSERT(fh != INVALID_HANDLE_VALUE && dst != nullptr);
    HL_ASSERT(bytes > 0u);
    u8 *out = static_cast<u8 *>(dst);
    u32 done = 0u;
    while (done < bytes) {
        const u64 cur_off = file_off + done;
        OVERLAPPED ov = {};
        ov.Offset = static_cast<DWORD>(cur_off & 0xFFFFFFFFULL);
        ov.OffsetHigh = static_cast<DWORD>(cur_off >> 32u);
        DWORD got = 0u;
        if (!ReadFile(fh, out + done, bytes - done, &got, &ov) || got == 0u) {
            return false;
        }
        done += static_cast<u32>(got);
    }
    return done == bytes;
}

static void ldr_close_shard(Qwen4MappedShard *ms) noexcept {
    HL_ASSERT(ms != nullptr);
    if (ms->data != nullptr) {
        (void) UnmapViewOfFile(ms->data);
        ms->data = nullptr;
    }
    if (ms->map_handle != nullptr) {
        CloseHandle(ms->map_handle);
        ms->map_handle = nullptr;
    }
    if (ms->file_handle != INVALID_HANDLE_VALUE && ms->file_handle != nullptr) {
        CloseHandle(ms->file_handle);
        ms->file_handle = INVALID_HANDLE_VALUE;
    }
    ms->size_bytes = 0ULL;
    HL_ASSERT(ms->data == nullptr);
}

static bool ldr_open_shard_ro(const char *path, Arena *arena, Qwen4MappedShard *out) noexcept {
    HL_ASSERT(path != nullptr && arena != nullptr && out != nullptr);
    std::memset(out, 0, sizeof(*out));
    out->file_handle = CreateFileA(
        path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr
    );
    if (out->file_handle == INVALID_HANDLE_VALUE) { return false; }
    LARGE_INTEGER sz = {};
    if (!GetFileSizeEx(out->file_handle, &sz) || sz.QuadPart <= 8) {
        ldr_close_shard(out);
        return false;
    }
    out->map_handle = CreateFileMappingA(out->file_handle, nullptr, PAGE_READONLY, 0u, 0u, nullptr);
    if (out->map_handle == nullptr) { ldr_close_shard(out); return false; }
    const void *view = MapViewOfFile(out->map_handle, FILE_MAP_READ, 0u, 0u, 0u);
    if (view == nullptr) { ldr_close_shard(out); return false; }
    out->data = static_cast<const u8 *>(view);
    out->size_bytes = static_cast<u64>(sz.QuadPart);
    if (st_parse_buffer(out->data, out->size_bytes, arena, &out->hdr) != STATUS_OK) {
        ldr_close_shard(out);
        return false;
    }
    HL_ASSERT(out->hdr.tensor_count > 0u);
    return true;
}

static bool ldr_open_all_shards(
    const char *dir,
    Arena *arena,
    Qwen4ShardSet *ss
) noexcept {
    HL_ASSERT(dir != nullptr && arena != nullptr && ss != nullptr);
    std::memset(ss, 0, sizeof(*ss));
    char path[512] = {};
    u32 total_shards = 0u;
    for (u32 n = 1u; n <= QWEN4_MAX_FILE_SHARDS; ++n) {
        const int plen = std::snprintf(
            path, sizeof(path), "%s\\model-00001-of-%05u.safetensors", dir, n
        );
        if (plen <= 0 || static_cast<u32>(plen) >= sizeof(path)) { return false; }
        if (GetFileAttributesA(path) != INVALID_FILE_ATTRIBUTES) { total_shards = n; break; }
    }
    if (total_shards == 0u) {
        const int plen = std::snprintf(path, sizeof(path), "%s\\model.safetensors", dir);
        if (plen <= 0 || static_cast<u32>(plen) >= sizeof(path)) { return false; }
        if (!ldr_open_shard_ro(path, arena, &ss->items[0])) { return false; }
        ss->count = 1u;
        return true;
    }
    for (u32 i = 0u; i < total_shards; ++i) {
        const int plen = std::snprintf(
            path, sizeof(path), "%s\\model-%05u-of-%05u.safetensors", dir, i + 1u, total_shards
        );
        if (plen <= 0 || static_cast<u32>(plen) >= sizeof(path) ||
            !ldr_open_shard_ro(path, arena, &ss->items[i])) {
            for (u32 j = 0u; j < i; ++j) { ldr_close_shard(&ss->items[j]); }
            return false;
        }
    }
    ss->count = total_shards;
    HL_ASSERT(ss->count >= 1u && ss->count <= QWEN4_MAX_FILE_SHARDS);
    return true;
}

static bool ldr_find_raw(
    const Qwen4ShardSet *ss,
    const char *name,
    const StTensorDesc **desc_out,
    const u8 **raw_out,
    u32 *shard_idx_out
) noexcept {
    HL_ASSERT(ss != nullptr && name != nullptr && desc_out != nullptr);
    HL_ASSERT(ss->count > 0u && ss->count <= QWEN4_MAX_FILE_SHARDS);
    const u32 nlen = static_cast<u32>(std::strlen(name));
    for (u32 s = 0u; s < ss->count; ++s) {
        u32 idx = 0u;
        if (st_find_tensor(&ss->items[s].hdr, reinterpret_cast<const u8 *>(name), nlen, &idx)) {
            const StTensorDesc *d = &ss->items[s].hdr.tensors[idx];
            *desc_out = d;
            if (raw_out != nullptr) {
                *raw_out = ss->items[s].data + ss->items[s].hdr.payload_offset + d->data_begin;
            }
            if (shard_idx_out != nullptr) { *shard_idx_out = s; }
            return true;
        }
    }
    return false;
}

static bool ldr_init_ngram_meta(
    HANDLE fh,
    const StHeader *hdr,
    Qwen4NgramMeta *meta
) noexcept {
    HL_ASSERT(fh != INVALID_HANDLE_VALUE && hdr != nullptr && meta != nullptr);
    static const char *const PFX =
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
    char name[256] = {};
    struct MetaRead { const char *sfx; void *dst; u32 bytes; u8 dt; };
    const MetaRead reads[4] = {
        {".head_offsets", meta->head_offsets, 16u * 8u, ST_DTYPE_I64},
        {".head_vocab_sizes", meta->head_vocab_sizes, 16u * 8u, ST_DTYPE_I64},
        {".layer_multipliers", meta->layer_multipliers, 3u * 8u, ST_DTYPE_I64},
        {".head_bias", meta->head_bias_f16, 16u * 128u * 2u, ST_DTYPE_F16},
    };
    for (u32 i = 0u; i < 4u; ++i) {
        std::snprintf(name, sizeof(name), "%s%s", PFX, reads[i].sfx);
        u32 tidx = 0u;
        if (!st_find_tensor(hdr, reinterpret_cast<const u8 *>(name),
                static_cast<u32>(std::strlen(name)), &tidx)) {
            return false;
        }
        const StTensorDesc &d = hdr->tensors[tidx];
        if (d.dtype != reads[i].dt || (d.data_end - d.data_begin) != reads[i].bytes ||
            !ldr_win32_pread(
                fh, hdr->payload_offset + d.data_begin, reads[i].dst, reads[i].bytes)) {
            return false;
        }
    }
    meta->shard_rows = 0u;
    for (u32 s = 0u; s < QWEN4_NGRAM_MAX_SHARDS; ++s) {
        std::snprintf(name, sizeof(name), "%s.shard_%u.trellis", PFX, s);
        u32 tidx = 0u;
        if (!st_find_tensor(hdr, reinterpret_cast<const u8 *>(name),
                static_cast<u32>(std::strlen(name)), &tidx)) {
            return false;
        }
        const StTensorDesc &d = hdr->tensors[tidx];
        if (d.rank != 2u || d.shape[1] != QWEN4_NGRAM_WORDS_K4) { return false; }
        if (s == 0u) { meta->shard_rows = d.shape[0]; }
        else if (d.shape[0] != meta->shard_rows) { return false; }
        meta->shard_file_off[s] = hdr->payload_offset + d.data_begin;
    }
    meta->total_rows = static_cast<u64>(QWEN4_NGRAM_MAX_SHARDS) * meta->shard_rows;
    HL_ASSERT(meta->shard_rows > 0u && meta->total_rows > 0ULL);
    return true;
}

static bool ldr_open_ngram(
    const char *dir,
    Arena *arena,
    Qwen4HostFiles *hf
) noexcept {
    HL_ASSERT(dir != nullptr && arena != nullptr && hf != nullptr);
    char path[512] = {};
    const int plen = std::snprintf(path, sizeof(path), "%s\\ngram_embedding.safetensors", dir);
    if (plen <= 0 || static_cast<u32>(plen) >= sizeof(path)) { return false; }
    HANDLE fh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
        FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (fh == INVALID_HANDLE_VALUE) { return false; }
    LARGE_INTEGER fsz = {};
    u64 hlen = 0ULL;
    if (!GetFileSizeEx(fh, &fsz) || !ldr_win32_pread(fh, 0ULL, &hlen, 8u) ||
        hlen < 2ULL || hlen > 4ULL * 1024ULL * 1024ULL ||
        hlen + 8ULL > static_cast<u64>(fsz.QuadPart)) {
        CloseHandle(fh);
        return false;
    }
    const u64 mark = arena_checkpoint(arena);
    u8 *json = static_cast<u8 *>(arena_alloc_aligned(arena, hlen + 16ULL, 16u));
    StHeader hdr = {};
    if (json == nullptr || !ldr_win32_pread(fh, 8ULL, json, static_cast<u32>(hlen)) ||
        st_parse_header_json(json, hlen, static_cast<u64>(fsz.QuadPart) - 8ULL - hlen,
            arena, &hdr) != STATUS_OK ||
        !ldr_init_ngram_meta(fh, &hdr, &hf->ngram_meta)) {
        arena_rewind(arena, mark);
        CloseHandle(fh);
        return false;
    }
    arena_rewind(arena, mark);
    hf->ngram_meta.ngram_size = 3u;
    hf->ngram_meta.heads_per_ngram = 8u;
    hf->ngram_meta.num_heads = 16u;
    hf->ngram_meta.head_dim = 128u;
    hf->ngram_meta.ple_embed_dim = 2048u;
    hf->ngram_meta.eos_token_id = 248044u;
    hf->ngram_meta.k_bits = 4u;
    hf->ngram_meta.words_per_row = QWEN4_NGRAM_WORDS_K4;
    hf->ngram_meta.shard_count = QWEN4_NGRAM_MAX_SHARDS;
    void *cb = VirtualAlloc(
        nullptr, static_cast<u64>(QWEN4_NGRAM_CACHE_SLOTS) * sizeof(Qwen4NgramCacheSlot),
        MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE
    );
    CloseHandle(fh);
    if (cb == nullptr) { return false; }
    HANDLE ov_fh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
        FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED, nullptr);
    if (ov_fh == INVALID_HANDLE_VALUE) { VirtualFree(cb, 0u, MEM_RELEASE); return false; }
    for (u32 i = 0u; i < QWEN4_NGRAM_MAX_HEADS; ++i) {
        HANDLE ev = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        if (ev == nullptr) {
            for (u32 j = 0u; j < i; ++j) { CloseHandle(static_cast<HANDLE>(hf->ngram_events[j])); }
            std::memset(hf->ngram_events, 0, sizeof(hf->ngram_events));
            CloseHandle(ov_fh);
            VirtualFree(cb, 0u, MEM_RELEASE);
            return false;
        }
        hf->ngram_events[i] = ev;
    }
    hf->ngram_file_handle = ov_fh;
    hf->ngram_cache = static_cast<Qwen4NgramCacheSlot *>(cb);
    hf->ngram_cache_mask = QWEN4_NGRAM_CACHE_SLOTS - 1u;
    HL_ASSERT(hf->ngram_cache_mask == 4095u);
    return true;
}

static u64 ldr_alloc_cursor(u64 *cursor, u64 bytes) noexcept {
    HL_ASSERT(cursor != nullptr && bytes > 0ULL);
    const u64 off = htp_align_up_u64(*cursor, QWEN4_SLAB_ALIGN);
    *cursor = htp_align_up_u64(off + bytes, QWEN4_SLAB_ALIGN);
    HL_ASSERT(*cursor >= off + bytes);
    return off;
}

static bool ldr_copy_f16_tensor(
    const Qwen4ShardSet *ss,
    const char *name,
    u32 expected_elems,
    u8 *dst_u8
) noexcept {
    HL_ASSERT(ss != nullptr && name != nullptr && dst_u8 != nullptr);
    HL_ASSERT(expected_elems > 0u);
    const StTensorDesc *d = nullptr;
    const u8 *raw = nullptr;
    if (!ldr_find_raw(ss, name, &d, &raw, nullptr)) { return false; }
    const u64 bytes = d->data_end - d->data_begin;
    if (bytes != static_cast<u64>(expected_elems) * 2ULL) { return false; }
    if (d->dtype == ST_DTYPE_F16) {
        std::memcpy(dst_u8, raw, bytes);
        return true;
    }
    if (d->dtype == ST_DTYPE_BF16) {
        const auto *src = reinterpret_cast<const u16 *>(raw);
        auto *dst = reinterpret_cast<u16 *>(dst_u8);
        for (u32 i = 0u; i < expected_elems; ++i) {
            const f32 v = htp_f32_from_bits(static_cast<u32>(src[i]) << 16u);
            dst[i] = htp_f32_to_f16_pure(v);
        }
        return true;
    }
    return false;
}

static f32 ldr_read_elem_f32(const u8 *raw, u8 dt, u64 idx) noexcept {
    HL_ASSERT(raw != nullptr && (dt == ST_DTYPE_F16 || dt == ST_DTYPE_BF16 || dt == ST_DTYPE_F32));
    HL_ASSERT(idx < (1ULL << 32u));
    if (dt == ST_DTYPE_F16) {
        return htp_f16_to_f32_pure(reinterpret_cast<const u16 *>(raw)[idx]);
    }
    if (dt == ST_DTYPE_BF16) {
        return htp_f32_from_bits(static_cast<u32>(reinterpret_cast<const u16 *>(raw)[idx]) << 16u);
    }
    return reinterpret_cast<const f32 *>(raw)[idx];
}

static void ldr_quant_row_i8(
    const u8 *raw,
    u8 dt,
    u32 row_idx,
    u32 cols,
    i8 *w_dst,
    f32 *sc_dst
) noexcept {
    HL_ASSERT(raw != nullptr && w_dst != nullptr && sc_dst != nullptr && cols > 0u);
    HL_ASSERT(dt == ST_DTYPE_F16 || dt == ST_DTYPE_BF16 || dt == ST_DTYPE_F32);
    const u64 base = static_cast<u64>(row_idx) * cols;
    f32 amax = 0.0f;
    for (u32 c = 0u; c < cols; ++c) {
        const f32 v = ldr_read_elem_f32(raw, dt, base + c);
        const f32 av = (v < 0.0f) ? -v : v;
        if (av > amax) { amax = av; }
    }
    const f32 sc = ((amax > 1e-12f) ? amax : 1e-12f) / 127.0f;
    const f32 inv = 1.0f / sc;
    *sc_dst = sc;
    for (u32 c = 0u; c < cols; ++c) {
        const f32 qf = ldr_read_elem_f32(raw, dt, base + c) * inv;
        i32 qi = static_cast<i32>((qf >= 0.0f) ? (qf + 0.5f) : (qf - 0.5f));
        if (qi > 127) { qi = 127; }
        if (qi < -127) { qi = -127; }
        w_dst[static_cast<u64>(row_idx) * cols + c] = static_cast<i8>(qi);
    }
}

static bool ldr_copy_q8_rows(
    const Qwen4ShardSet *ss,
    const char *name,
    u32 rows,
    u32 cols,
    i8 *w_dst,
    f32 *sc_dst
) noexcept {
    HL_ASSERT(ss != nullptr && name != nullptr && w_dst != nullptr && sc_dst != nullptr);
    HL_ASSERT(rows > 0u && cols > 0u);
    const StTensorDesc *d = nullptr;
    const u8 *raw = nullptr;
    if (!ldr_find_raw(ss, name, &d, &raw, nullptr)) { return false; }
    const u64 esz = (d->dtype == ST_DTYPE_F32) ? 4ULL : 2ULL;
    if ((d->dtype != ST_DTYPE_F16 && d->dtype != ST_DTYPE_BF16 && d->dtype != ST_DTYPE_F32) ||
        (d->data_end - d->data_begin) != static_cast<u64>(rows) * cols * esz) {
        return false;
    }
    for (u32 r = 0u; r < rows; ++r) {
        ldr_quant_row_i8(raw, d->dtype, r, cols, w_dst, &sc_dst[r]);
    }
    return true;
}

static bool ldr_copy_norm_tensor(
    const Qwen4ShardSet *ss,
    const char *name,
    u32 expected_elems,
    bool add_one,
    f32 *dst_f32
) noexcept {
    HL_ASSERT(ss != nullptr && name != nullptr && dst_f32 != nullptr);
    HL_ASSERT(expected_elems > 0u);
    const StTensorDesc *d = nullptr;
    const u8 *raw = nullptr;
    if (!ldr_find_raw(ss, name, &d, &raw, nullptr)) { return false; }
    const u64 bytes = d->data_end - d->data_begin;
    if (d->dtype == ST_DTYPE_F16 && bytes == static_cast<u64>(expected_elems) * 2ULL) {
        qwen4_f16_row_to_f32(reinterpret_cast<const u16 *>(raw), expected_elems, dst_f32);
    } else if (d->dtype == ST_DTYPE_BF16 && bytes == static_cast<u64>(expected_elems) * 2ULL) {
        qwen4_bf16_row_to_f32(reinterpret_cast<const u16 *>(raw), expected_elems, dst_f32);
    } else if (d->dtype == ST_DTYPE_F32 && bytes == static_cast<u64>(expected_elems) * 4ULL) {
        std::memcpy(dst_f32, raw, bytes);
    } else {
        return false;
    }
    if (add_one) {
        for (u32 i = 0u; i < expected_elems; ++i) { dst_f32[i] += 1.0f; }
    }
    return true;
}

static bool ldr_repack_exl3_tensor(
    const Qwen4ShardSet *ss,
    const char *prefix,
    const htp_exl3_desc *desc,
    u8 *slab_base
) noexcept {
    HL_ASSERT(ss != nullptr && prefix != nullptr && desc != nullptr && slab_base != nullptr);
    HL_ASSERT(exl3_valid_or_q4lh_bits2(desc->bits2));
    char name[256] = {};
    const StTensorDesc *td = nullptr, *ud = nullptr, *vd = nullptr;
    const u8 *tr = nullptr, *ur = nullptr, *vr = nullptr;
    std::snprintf(name, sizeof(name), "%s.trellis", prefix);
    if (!ldr_find_raw(ss, name, &td, &tr, nullptr)) { return false; }
    std::snprintf(name, sizeof(name), "%s.suh", prefix);
    if (!ldr_find_raw(ss, name, &ud, &ur, nullptr)) { return false; }
    std::snprintf(name, sizeof(name), "%s.svh", prefix);
    if (!ldr_find_raw(ss, name, &vd, &vr, nullptr)) { return false; }
    const u32 raw_bits2 = ((td->shape[2] % 8u) == 0u) ? (td->shape[2] / 8u) : 0u;
    if (td->rank != 3u || td->shape[0] * 16u != desc->cols_k ||
        td->shape[1] * 16u != desc->rows_n || !exl3_valid_bits2(raw_bits2) ||
        (desc->bits2 != HTP_BITS2_Q4LH && desc->bits2 != raw_bits2) ||
        ud->dtype != ST_DTYPE_F16 || vd->dtype != ST_DTYPE_F16 ||
        (ud->data_end - ud->data_begin) != static_cast<u64>(desc->cols_k) * 2ULL ||
        (vd->data_end - vd->data_begin) != static_cast<u64>(desc->rows_n) * 2ULL) {
        return false;
    }
    const Status rs = (desc->bits2 == HTP_BITS2_Q4LH)
        ? exl3_transquant_raw_to_q4lh(reinterpret_cast<const u16 *>(tr), desc->rows_n,
              desc->cols_k, raw_bits2, slab_base + desc->weights_off)
        : exl3_repack_raw_to_htp(reinterpret_cast<const u16 *>(tr), desc->rows_n, desc->cols_k,
              desc->bits2, reinterpret_cast<u32 *>(slab_base + desc->weights_off));
    if (rs != STATUS_OK) { return false; }
    std::memcpy(slab_base + desc->suh_off, ur, static_cast<u64>(desc->cols_k) * 2ULL);
    std::memcpy(slab_base + desc->svh_off, vr, static_cast<u64>(desc->rows_n) * 2ULL);
    return true;
}

static bool ldr_plan_exl3(
    const Qwen4ShardSet *ss,
    const char *prefix,
    u32 slab_idx,
    bool force_q4lh,
    u64 *cursor,
    htp_exl3_desc *d_out
) noexcept {
    HL_ASSERT(ss != nullptr && prefix != nullptr && cursor != nullptr && d_out != nullptr);
    char name[256] = {};
    std::snprintf(name, sizeof(name), "%s.trellis", prefix);
    const StTensorDesc *td = nullptr;
    if (!ldr_find_raw(ss, name, &td, nullptr, nullptr) || td->rank != 3u) { return false; }
    const u32 cols_k = td->shape[0] * 16u, rows_n = td->shape[1] * 16u;
    const u32 bits2 = ((td->shape[2] % 8u) == 0u) ? (td->shape[2] / 8u) : 0u;
    if (!exl3_valid_bits2(bits2) || (rows_n % 64u) != 0u || (cols_k % 128u) != 0u) {
        return false;
    }
    const u32 out_bits2 = force_q4lh ? HTP_BITS2_Q4LH : bits2;
    u64 wb = 0ULL, su_r = 0ULL, sv_r = 0ULL, tot = 0ULL;
    htp_exl3_tensor_suboffsets(rows_n, cols_k, out_bits2, ST_DTYPE_F16, &wb, &su_r, &sv_r, &tot);
    const u64 base_off = ldr_alloc_cursor(cursor, tot);
    *d_out = {slab_idx, rows_n, cols_k, out_bits2, ST_DTYPE_F16, 0u,
        base_off, base_off + su_r, base_off + sv_r};
    HL_ASSERT(wb > 0ULL && tot >= wb);
    return true;
}

static void ldr_plan_hc(
    u64 *cursor,
    bool use_combine,
    bool hc_int8,
    htp_hc_desc *hc_out
) noexcept {
    HL_ASSERT(cursor != nullptr && hc_out != nullptr);
    hc_out->norm_off = ldr_alloc_cursor(cursor, 8192ULL * sizeof(f32));
    if (hc_int8) {
        const u64 d_rows = 256ULL + (use_combine ? 4ULL : 0ULL);
        hc_out->down_off = ldr_alloc_cursor(cursor, d_rows * 8192ULL + d_rows * sizeof(f32));
        hc_out->inject_off = use_combine ? (hc_out->down_off + 256ULL * 8192ULL) : 0ULL;
        hc_out->up_off = ldr_alloc_cursor(cursor, 8192ULL * 256ULL + 8192ULL * sizeof(f32));
    } else {
        const u64 down_bytes = 256ULL * 8192ULL * 2ULL;
        const u64 comb_bytes = down_bytes + (use_combine ? (4ULL * 8192ULL * 2ULL) : 0ULL);
        hc_out->down_off = ldr_alloc_cursor(cursor, comb_bytes);
        hc_out->inject_off = use_combine ? (hc_out->down_off + down_bytes) : 0ULL;
        hc_out->up_off = ldr_alloc_cursor(cursor, 8192ULL * 256ULL * 2ULL);
    }
    HL_ASSERT(hc_out->up_off > hc_out->down_off);
}

static bool ldr_copy_hc(
    const Qwen4ShardSet *ss,
    const char *prefix,
    bool use_combine,
    bool hc_int8,
    const htp_hc_desc *hc,
    u8 *slab_base
) noexcept {
    HL_ASSERT(ss != nullptr && prefix != nullptr && hc != nullptr && slab_base != nullptr);
    HL_ASSERT(hc->down_off != 0ULL && hc->up_off != 0ULL);
    char name[256] = {};
    std::snprintf(name, sizeof(name), "%s.hc_norm.weight", prefix);
    bool ok = ldr_copy_norm_tensor(
        ss, name, 8192u, true, reinterpret_cast<f32 *>(slab_base + hc->norm_off)
    );
    if (hc_int8) {
        const u64 d_rows = use_combine ? 260ULL : 256ULL;
        auto *w_dn = reinterpret_cast<i8 *>(slab_base + hc->down_off);
        auto *sc_dn = reinterpret_cast<f32 *>(slab_base + hc->down_off + d_rows * 8192ULL);
        std::snprintf(name, sizeof(name), "%s.input_mix_weight_down.weight", prefix);
        ok = ok && ldr_copy_q8_rows(ss, name, 256u, 8192u, w_dn, sc_dn);
        if (use_combine) {
            std::snprintf(name, sizeof(name), "%s.block_inject_weight.weight", prefix);
            ok = ok && ldr_copy_q8_rows(ss, name, 4u, 8192u,
                reinterpret_cast<i8 *>(slab_base + hc->inject_off), sc_dn + 256u);
        }
        std::snprintf(name, sizeof(name), "%s.input_mix_weight_up.weight", prefix);
        ok = ok && ldr_copy_q8_rows(ss, name, 8192u, 256u,
            reinterpret_cast<i8 *>(slab_base + hc->up_off),
            reinterpret_cast<f32 *>(slab_base + hc->up_off + 8192ULL * 256ULL));
        return ok;
    }
    std::snprintf(name, sizeof(name), "%s.input_mix_weight_down.weight", prefix);
    ok = ok && ldr_copy_f16_tensor(ss, name, 256u * 8192u, slab_base + hc->down_off);
    std::snprintf(name, sizeof(name), "%s.input_mix_weight_up.weight", prefix);
    ok = ok && ldr_copy_f16_tensor(ss, name, 8192u * 256u, slab_base + hc->up_off);
    if (use_combine) {
        std::snprintf(name, sizeof(name), "%s.block_inject_weight.weight", prefix);
        ok = ok && ldr_copy_f16_tensor(ss, name, 4u * 8192u, slab_base + hc->inject_off);
    }
    return ok;
}

static bool ldr_plan_qsa_by_prefix(
    const Qwen4ShardSet *ss,
    const char *pfx,
    u32 sp_slab,
    bool use_q4lh,
    u64 *sp_cur,
    htp_layer_desc *ld
) noexcept {
    HL_ASSERT(ss != nullptr && pfx != nullptr && sp_cur != nullptr && ld != nullptr);
    char sub[256] = {};
    std::snprintf(sub, sizeof(sub), "%s.self_attn.q_proj", pfx);
    bool ok = ldr_plan_exl3(ss, sub, sp_slab, use_q4lh, sp_cur, &ld->proj0);
    std::snprintf(sub, sizeof(sub), "%s.self_attn.k_proj", pfx);
    ok = ok && ldr_plan_exl3(ss, sub, sp_slab, use_q4lh, sp_cur, &ld->proj1);
    std::snprintf(sub, sizeof(sub), "%s.self_attn.v_proj", pfx);
    ok = ok && ldr_plan_exl3(ss, sub, sp_slab, use_q4lh, sp_cur, &ld->proj2);
    std::snprintf(sub, sizeof(sub), "%s.self_attn.o_proj", pfx);
    ok = ok && ldr_plan_exl3(ss, sub, sp_slab, use_q4lh, sp_cur, &ld->out_proj);
    std::snprintf(sub, sizeof(sub), "%s.self_attn.indexer.index_qk_proj", pfx);
    ok = ok && ldr_plan_exl3(ss, sub, sp_slab, use_q4lh, sp_cur, &ld->idx_proj);
    ld->qsa_qnorm_off = ldr_alloc_cursor(sp_cur, 256ULL * sizeof(f32));
    ld->qsa_knorm_off = ldr_alloc_cursor(sp_cur, 256ULL * sizeof(f32));
    ld->idx_qnorm_off = ldr_alloc_cursor(sp_cur, 128ULL * sizeof(f32));
    ld->idx_knorm_off = ldr_alloc_cursor(sp_cur, 128ULL * sizeof(f32));
    HL_ASSERT(ld->idx_knorm_off > ld->qsa_qnorm_off);
    return ok;
}

static bool ldr_plan_moe_by_prefix(
    const Qwen4ShardSet *ss,
    const char *pfx,
    u32 sp_slab,
    u32 exp_slab,
    bool use_q4lh,
    u64 *sp_cur,
    u64 *ex_cur,
    htp_layer_desc *ld
) noexcept {
    HL_ASSERT(ss != nullptr && pfx != nullptr && sp_cur != nullptr && ex_cur != nullptr);
    HL_ASSERT(ld != nullptr);
    char sub[256] = {};
    ld->router_w_off = ldr_alloc_cursor(sp_cur, 256ULL * 2048ULL * 2ULL);
    ld->shared_gate_w_off = ldr_alloc_cursor(sp_cur, 2048ULL * 2ULL);
    std::snprintf(sub, sizeof(sub), "%s.mlp.shared_expert.gate_proj", pfx);
    bool ok = ldr_plan_exl3(ss, sub, sp_slab, use_q4lh, sp_cur, &ld->shared_gate);
    std::snprintf(sub, sizeof(sub), "%s.mlp.shared_expert.up_proj", pfx);
    ok = ok && ldr_plan_exl3(ss, sub, sp_slab, use_q4lh, sp_cur, &ld->shared_up);
    std::snprintf(sub, sizeof(sub), "%s.mlp.shared_expert.down_proj", pfx);
    ok = ok && ldr_plan_exl3(ss, sub, sp_slab, use_q4lh, sp_cur, &ld->shared_down);
    u64 wb = 0ULL, su_u = 0ULL, sv_u = 0ULL, tu = 0ULL, su_d = 0ULL, sv_d = 0ULL, td = 0ULL;
    const u32 eb = use_q4lh ? HTP_BITS2_Q4LH : 8u;
    ld->expert_slab_idx = exp_slab;
    ld->expert_bits2 = eb;
    ld->expert_scale_dtype = ST_DTYPE_F16;
    htp_exl3_tensor_suboffsets(512u, 2048u, eb, ST_DTYPE_F16, &wb, &su_u, &sv_u, &tu);
    htp_exl3_tensor_suboffsets(2048u, 512u, eb, ST_DTYPE_F16, &wb, &su_d, &sv_d, &td);
    ld->expert_gate_rel = 0ULL;
    ld->expert_up_rel = tu;
    ld->expert_down_rel = 2ULL * tu;
    ld->expert_stride_bytes = 2ULL * tu + td;
    ld->expert_base_off = ldr_alloc_cursor(ex_cur, 256ULL * ld->expert_stride_bytes);
    return ok;
}

static bool ldr_plan_layer(
    const Qwen4ShardSet *ss,
    const htp_model_cfg *cfg,
    bool use_q4lh,
    u32 li,
    u32 *gi,
    u32 *qi,
    u64 cursors[HTP_INFER_MAX_SLABS],
    htp_layer_desc *ld
) noexcept {
    HL_ASSERT(ss != nullptr && cfg != nullptr && ld != nullptr);
    HL_ASSERT(li < cfg->num_layers && gi != nullptr && qi != nullptr);
    std::memset(ld, 0, sizeof(*ld));
    const bool is_qsa = ((li % 4u) == 3u);
    const u32 sp_slab = (li < 20u) ? 0u : 1u, exp_slab = 2u + (li / 2u);
    u64 *sp_cur = &cursors[sp_slab], *ex_cur = &cursors[exp_slab];
    ld->layer_type = is_qsa ? HTP_LAYER_QSA : HTP_LAYER_GDN;
    ld->layer_idx = li;
    ld->type_idx = is_qsa ? ((*qi)++) : ((*gi)++);
    ld->slab_idx = sp_slab;
    const bool hc_i8 = (cfg->flags & HTP_MODEL_FLAG_HC_INT8) != 0u;
    ldr_plan_hc(sp_cur, true, hc_i8, &ld->attn_hc);
    ldr_plan_hc(sp_cur, true, hc_i8, &ld->mlp_hc);
    char pfx[192] = {}, sub[256] = {};
    std::snprintf(pfx, sizeof(pfx), "model.language_model.layers.%u", li);
    bool ok = true;
    if (!is_qsa) {
        std::snprintf(sub, sizeof(sub), "%s.linear_attn.in_proj_qkv", pfx);
        ok = ok && ldr_plan_exl3(ss, sub, sp_slab, use_q4lh, sp_cur, &ld->proj0);
        std::snprintf(sub, sizeof(sub), "%s.linear_attn.in_proj_z", pfx);
        ok = ok && ldr_plan_exl3(ss, sub, sp_slab, use_q4lh, sp_cur, &ld->proj1);
        std::snprintf(sub, sizeof(sub), "%s.linear_attn.out_proj", pfx);
        ok = ok && ldr_plan_exl3(ss, sub, sp_slab, use_q4lh, sp_cur, &ld->out_proj);
        ld->gdn_ab_off = ldr_alloc_cursor(sp_cur, 2ULL * 32ULL * 2048ULL * 2ULL);
        ld->gdn_conv_w_off = ldr_alloc_cursor(sp_cur, 8192ULL * 4ULL * sizeof(f32));
        ld->gdn_alog_off = ldr_alloc_cursor(sp_cur, 32ULL * sizeof(f32));
        ld->gdn_dt_bias_off = ldr_alloc_cursor(sp_cur, 32ULL * sizeof(f32));
        ld->gdn_out_norm_off = ldr_alloc_cursor(sp_cur, 128ULL * sizeof(f32));
    } else {
        ok = ok && ldr_plan_qsa_by_prefix(ss, pfx, sp_slab, use_q4lh, sp_cur, ld);
    }
    return ok && ldr_plan_moe_by_prefix(ss, pfx, sp_slab, exp_slab, use_q4lh, sp_cur, ex_cur, ld);
}

static bool ldr_plan_mtp_slab(
    const Qwen4ShardSet *ss,
    const htp_model_cfg *cfg,
    bool use_q4lh,
    u64 *c22,
    htp_mtp_desc *md
) noexcept {
    HL_ASSERT(ss != nullptr && cfg != nullptr && c22 != nullptr && md != nullptr);
    HL_ASSERT(cfg->num_slabs == 23u && cfg->reserved[0] == 22ULL);
    std::memset(md, 0, sizeof(*md));
    const u64 desc_off = ldr_alloc_cursor(c22, sizeof(*md));
    HL_ASSERT(desc_off == 0ULL);
    md->magic = HTP_MTP_MAGIC;
    md->slab_idx = 22u;
    md->pre_fc_norm_emb_off = ldr_alloc_cursor(c22, 2048ULL * sizeof(f32));
    md->pre_fc_norm_hid_off = ldr_alloc_cursor(c22, 8192ULL * sizeof(f32));
    bool ok = ldr_plan_exl3(ss, "mtp.fc_embedding", 22u, use_q4lh, c22, &md->fc_embedding);
    ok = ok && ldr_plan_exl3(ss, "mtp.fc_hidden", 22u, use_q4lh, c22, &md->fc_hidden);
    const bool hc_i8 = (cfg->flags & HTP_MODEL_FLAG_HC_INT8) != 0u;
    ldr_plan_hc(c22, false, hc_i8, &md->final_hc);
    htp_layer_desc *ld = &md->layer;
    ld->layer_type = HTP_LAYER_QSA;
    ld->layer_idx = 0u;
    ld->type_idx = 0u;
    ld->slab_idx = 22u;
    ldr_plan_hc(c22, true, hc_i8, &ld->attn_hc);
    ldr_plan_hc(c22, true, hc_i8, &ld->mlp_hc);
    ok = ok && ldr_plan_qsa_by_prefix(ss, "mtp.layers.0", 22u, use_q4lh, c22, ld);
    return ok && ldr_plan_moe_by_prefix(ss, "mtp.layers.0", 22u, 22u, use_q4lh, c22, c22, ld);
}

static bool ldr_copy_qsa_by_prefix(
    const Qwen4ShardSet *ss,
    const char *pfx,
    bool hc_int8,
    const htp_layer_desc *ld,
    u8 *sp_base
) noexcept {
    HL_ASSERT(ss != nullptr && pfx != nullptr && ld != nullptr && sp_base != nullptr);
    HL_ASSERT(ld->layer_type == HTP_LAYER_QSA);
    char sub[256] = {};
    std::snprintf(sub, sizeof(sub), "%s.attn_hyper_connection", pfx);
    bool ok = ldr_copy_hc(ss, sub, true, hc_int8, &ld->attn_hc, sp_base);
    std::snprintf(sub, sizeof(sub), "%s.self_attn.q_proj", pfx);
    ok = ok && ldr_repack_exl3_tensor(ss, sub, &ld->proj0, sp_base);
    std::snprintf(sub, sizeof(sub), "%s.self_attn.k_proj", pfx);
    ok = ok && ldr_repack_exl3_tensor(ss, sub, &ld->proj1, sp_base);
    std::snprintf(sub, sizeof(sub), "%s.self_attn.v_proj", pfx);
    ok = ok && ldr_repack_exl3_tensor(ss, sub, &ld->proj2, sp_base);
    std::snprintf(sub, sizeof(sub), "%s.self_attn.o_proj", pfx);
    ok = ok && ldr_repack_exl3_tensor(ss, sub, &ld->out_proj, sp_base);
    std::snprintf(sub, sizeof(sub), "%s.self_attn.indexer.index_qk_proj", pfx);
    ok = ok && ldr_repack_exl3_tensor(ss, sub, &ld->idx_proj, sp_base);
    std::snprintf(sub, sizeof(sub), "%s.self_attn.q_norm.weight", pfx);
    ok = ok && ldr_copy_norm_tensor(ss, sub, 256u, true,
        reinterpret_cast<f32 *>(sp_base + ld->qsa_qnorm_off));
    std::snprintf(sub, sizeof(sub), "%s.self_attn.k_norm.weight", pfx);
    ok = ok && ldr_copy_norm_tensor(ss, sub, 256u, true,
        reinterpret_cast<f32 *>(sp_base + ld->qsa_knorm_off));
    std::snprintf(sub, sizeof(sub), "%s.self_attn.indexer.q_layernorm.weight", pfx);
    ok = ok && ldr_copy_norm_tensor(ss, sub, 128u, true,
        reinterpret_cast<f32 *>(sp_base + ld->idx_qnorm_off));
    std::snprintf(sub, sizeof(sub), "%s.self_attn.indexer.k_layernorm.weight", pfx);
    ok = ok && ldr_copy_norm_tensor(ss, sub, 128u, true,
        reinterpret_cast<f32 *>(sp_base + ld->idx_knorm_off));
    return ok;
}

static bool ldr_copy_layer_attn(
    const Qwen4ShardSet *ss,
    const htp_layer_desc *ld,
    bool hc_int8,
    u8 *sp_base
) noexcept {
    HL_ASSERT(ss != nullptr && ld != nullptr && sp_base != nullptr);
    HL_ASSERT(ld->layer_type == HTP_LAYER_GDN || ld->layer_type == HTP_LAYER_QSA);
    char pfx[192] = {}, sub[256] = {};
    std::snprintf(pfx, sizeof(pfx), "model.language_model.layers.%u", ld->layer_idx);
    if (ld->layer_type == HTP_LAYER_QSA) {
        return ldr_copy_qsa_by_prefix(ss, pfx, hc_int8, ld, sp_base);
    }
    std::snprintf(sub, sizeof(sub), "%s.attn_hyper_connection", pfx);
    bool ok = ldr_copy_hc(ss, sub, true, hc_int8, &ld->attn_hc, sp_base);
    std::snprintf(sub, sizeof(sub), "%s.linear_attn.in_proj_qkv", pfx);
    ok = ok && ldr_repack_exl3_tensor(ss, sub, &ld->proj0, sp_base);
    std::snprintf(sub, sizeof(sub), "%s.linear_attn.in_proj_z", pfx);
    ok = ok && ldr_repack_exl3_tensor(ss, sub, &ld->proj1, sp_base);
    std::snprintf(sub, sizeof(sub), "%s.linear_attn.out_proj", pfx);
    ok = ok && ldr_repack_exl3_tensor(ss, sub, &ld->out_proj, sp_base);
    std::snprintf(sub, sizeof(sub), "%s.linear_attn.in_proj_a.weight", pfx);
    ok = ok && ldr_copy_f16_tensor(ss, sub, 32u * 2048u, sp_base + ld->gdn_ab_off);
    std::snprintf(sub, sizeof(sub), "%s.linear_attn.in_proj_b.weight", pfx);
    ok = ok && ldr_copy_f16_tensor(
        ss, sub, 32u * 2048u, sp_base + ld->gdn_ab_off + 32ULL * 2048ULL * 2ULL
    );
    std::snprintf(sub, sizeof(sub), "%s.linear_attn.conv1d.weight", pfx);
    ok = ok && ldr_copy_norm_tensor(ss, sub, 8192u * 4u, false,
        reinterpret_cast<f32 *>(sp_base + ld->gdn_conv_w_off));
    std::snprintf(sub, sizeof(sub), "%s.linear_attn.A_log", pfx);
    ok = ok && ldr_copy_norm_tensor(ss, sub, 32u, false,
        reinterpret_cast<f32 *>(sp_base + ld->gdn_alog_off));
    std::snprintf(sub, sizeof(sub), "%s.linear_attn.dt_bias", pfx);
    ok = ok && ldr_copy_norm_tensor(ss, sub, 32u, false,
        reinterpret_cast<f32 *>(sp_base + ld->gdn_dt_bias_off));
    std::snprintf(sub, sizeof(sub), "%s.linear_attn.norm.weight", pfx);
    ok = ok && ldr_copy_norm_tensor(ss, sub, 128u, false,
        reinterpret_cast<f32 *>(sp_base + ld->gdn_out_norm_off));
    return ok;
}

static bool ldr_copy_moe_by_prefix(
    const Qwen4ShardSet *ss,
    const char *pfx,
    bool hc_int8,
    const htp_layer_desc *ld,
    u8 *sp_base,
    u8 *ex_base
) noexcept {
    HL_ASSERT(ss != nullptr && pfx != nullptr && ld != nullptr);
    HL_ASSERT(sp_base != nullptr && ex_base != nullptr);
    const u32 eb = ld->expert_bits2;
    char sub[256] = {};
    std::snprintf(sub, sizeof(sub), "%s.mlp_hyper_connection", pfx);
    bool ok = ldr_copy_hc(ss, sub, true, hc_int8, &ld->mlp_hc, sp_base);
    std::snprintf(sub, sizeof(sub), "%s.mlp.gate.weight", pfx);
    ok = ok && ldr_copy_f16_tensor(ss, sub, 256u * 2048u, sp_base + ld->router_w_off);
    std::snprintf(sub, sizeof(sub), "%s.mlp.shared_expert_gate.weight", pfx);
    ok = ok && ldr_copy_f16_tensor(ss, sub, 2048u, sp_base + ld->shared_gate_w_off);
    std::snprintf(sub, sizeof(sub), "%s.mlp.shared_expert.gate_proj", pfx);
    ok = ok && ldr_repack_exl3_tensor(ss, sub, &ld->shared_gate, sp_base);
    std::snprintf(sub, sizeof(sub), "%s.mlp.shared_expert.up_proj", pfx);
    ok = ok && ldr_repack_exl3_tensor(ss, sub, &ld->shared_up, sp_base);
    std::snprintf(sub, sizeof(sub), "%s.mlp.shared_expert.down_proj", pfx);
    ok = ok && ldr_repack_exl3_tensor(ss, sub, &ld->shared_down, sp_base);
    u64 wb = 0ULL, su_u = 0ULL, sv_u = 0ULL, tu = 0ULL, su_d = 0ULL, sv_d = 0ULL, td = 0ULL;
    htp_exl3_tensor_suboffsets(512u, 2048u, eb, ST_DTYPE_F16, &wb, &su_u, &sv_u, &tu);
    htp_exl3_tensor_suboffsets(2048u, 512u, eb, ST_DTYPE_F16, &wb, &su_d, &sv_d, &td);
    for (u32 e = 0u; ok && e < 256u; ++e) {
        const u64 eo = ld->expert_base_off + static_cast<u64>(e) * ld->expert_stride_bytes;
        const htp_exl3_desc eg = {ld->expert_slab_idx, 512u, 2048u, eb, ST_DTYPE_F16, 0u,
            eo + ld->expert_gate_rel, eo + ld->expert_gate_rel + su_u,
            eo + ld->expert_gate_rel + sv_u};
        const htp_exl3_desc eu = {ld->expert_slab_idx, 512u, 2048u, eb, ST_DTYPE_F16, 0u,
            eo + ld->expert_up_rel, eo + ld->expert_up_rel + su_u, eo + ld->expert_up_rel + sv_u};
        const htp_exl3_desc ed = {ld->expert_slab_idx, 2048u, 512u, eb, ST_DTYPE_F16, 0u,
            eo + ld->expert_down_rel, eo + ld->expert_down_rel + su_d,
            eo + ld->expert_down_rel + sv_d};
        std::snprintf(sub, sizeof(sub), "%s.mlp.experts.%u.gate_proj", pfx, e);
        ok = ok && ldr_repack_exl3_tensor(ss, sub, &eg, ex_base);
        std::snprintf(sub, sizeof(sub), "%s.mlp.experts.%u.up_proj", pfx, e);
        ok = ok && ldr_repack_exl3_tensor(ss, sub, &eu, ex_base);
        std::snprintf(sub, sizeof(sub), "%s.mlp.experts.%u.down_proj", pfx, e);
        ok = ok && ldr_repack_exl3_tensor(ss, sub, &ed, ex_base);
    }
    return ok;
}

static bool ldr_copy_layer_moe(
    const Qwen4ShardSet *ss,
    const htp_layer_desc *ld,
    bool hc_int8,
    u8 *sp_base,
    u8 *ex_base
) noexcept {
    HL_ASSERT(ss != nullptr && ld != nullptr && sp_base != nullptr && ex_base != nullptr);
    HL_ASSERT(ld->expert_stride_bytes > 0ULL &&
        (ld->expert_bits2 == 8u || ld->expert_bits2 == HTP_BITS2_Q4LH));
    char pfx[192] = {};
    std::snprintf(pfx, sizeof(pfx), "model.language_model.layers.%u", ld->layer_idx);
    return ldr_copy_moe_by_prefix(ss, pfx, hc_int8, ld, sp_base, ex_base);
}

static bool ldr_copy_mtp_slab(
    const Qwen4ShardSet *ss,
    const htp_model_cfg *cfg,
    const htp_mtp_desc *md,
    u8 *s22
) noexcept {
    HL_ASSERT(ss != nullptr && cfg != nullptr && md != nullptr && s22 != nullptr);
    HL_ASSERT(md->magic == HTP_MTP_MAGIC && md->slab_idx == 22u);
    std::memcpy(s22, md, sizeof(*md));
    const bool hc_i8 = (cfg->flags & HTP_MODEL_FLAG_HC_INT8) != 0u;
    bool ok = ldr_copy_norm_tensor(ss, "mtp.pre_fc_norm_embedding.weight", 2048u, true,
        reinterpret_cast<f32 *>(s22 + md->pre_fc_norm_emb_off));
    ok = ok && ldr_copy_norm_tensor(ss, "mtp.pre_fc_norm_hidden.weight", 8192u, true,
        reinterpret_cast<f32 *>(s22 + md->pre_fc_norm_hid_off));
    ok = ok && ldr_repack_exl3_tensor(ss, "mtp.fc_embedding", &md->fc_embedding, s22);
    ok = ok && ldr_repack_exl3_tensor(ss, "mtp.fc_hidden", &md->fc_hidden, s22);
    ok = ok && ldr_copy_hc(ss, "mtp.hyper_connection_mixer", false, hc_i8, &md->final_hc, s22);
    ok = ok && ldr_copy_qsa_by_prefix(ss, "mtp.layers.0", hc_i8, &md->layer, s22);
    return ok && ldr_copy_moe_by_prefix(ss, "mtp.layers.0", hc_i8, &md->layer, s22, s22);
}

static bool ldr_copy_ple_and_head(
    const Qwen4ShardSet *ss,
    const htp_model_cfg *cfg,
    u8 *s0,
    u8 *s1
) noexcept {
    HL_ASSERT(ss != nullptr && cfg != nullptr && s0 != nullptr && s1 != nullptr);
    HL_ASSERT(cfg->ple.enabled != 0u && cfg->lm_head.rows_n == 248320u);
    static const char *const PPX = "model.language_model.layers.1.ple";
    char name[256] = {};
    std::snprintf(name, sizeof(name), "%s.key_proj.weight", PPX);
    bool ok = ldr_copy_f16_tensor(ss, name, 8192u * 2048u, s0 + cfg->ple.key_proj_off);
    std::snprintf(name, sizeof(name), "%s.value_proj.weight", PPX);
    ok = ok && ldr_copy_f16_tensor(ss, name, 2048u * 2048u, s0 + cfg->ple.value_proj_off);
    std::snprintf(name, sizeof(name), "%s.norm_key.weight", PPX);
    ok = ok && ldr_copy_norm_tensor(ss, name, 8192u, true,
        reinterpret_cast<f32 *>(s0 + cfg->ple.norm_key_off));
    std::snprintf(name, sizeof(name), "%s.norm_query.weight", PPX);
    ok = ok && ldr_copy_norm_tensor(ss, name, 8192u, true,
        reinterpret_cast<f32 *>(s0 + cfg->ple.norm_query_off));
    std::snprintf(name, sizeof(name), "%s.norm_conv.weight", PPX);
    ok = ok && ldr_copy_norm_tensor(ss, name, 8192u, true,
        reinterpret_cast<f32 *>(s0 + cfg->ple.norm_conv_off));
    std::snprintf(name, sizeof(name), "%s.conv1d.weight", PPX);
    ok = ok && ldr_copy_norm_tensor(ss, name, 8192u * 4u, false,
        reinterpret_cast<f32 *>(s0 + cfg->ple.conv_w_off));
    ok = ok && ldr_copy_hc(ss, "model.language_model.hyper_connection_mixer",
        false, (cfg->flags & HTP_MODEL_FLAG_HC_INT8) != 0u, &cfg->final_hc, s1);
    ok = ok && ldr_repack_exl3_tensor(ss, "lm_head", &cfg->lm_head, s1);
    return ok;
}

static DWORD WINAPI ldr_repack_worker_proc(LPVOID arg) noexcept {
    auto *ctx = reinterpret_cast<Qwen4RepackCtx *>(arg);
    HL_ASSERT(ctx != nullptr && ctx->shards != nullptr && ctx->cfg != nullptr);
    HL_ASSERT(ctx->layers != nullptr && ctx->slab_ptrs != nullptr);
    const bool hc_i8 = (ctx->cfg->flags & HTP_MODEL_FLAG_HC_INT8) != 0u;
    const bool has_mtp = (ctx->cfg->flags & HTP_MODEL_FLAG_MTP) != 0u;
    const LONG max_item = static_cast<LONG>(ctx->cfg->num_layers) + (has_mtp ? 1L : 0L);
    for (;;) {
        const LONG item = InterlockedIncrement(&ctx->next_item) - 1L;
        if (item > max_item) { break; }
        bool ok = true;
        if (item == 0L) {
            ok = ldr_copy_ple_and_head(ctx->shards, ctx->cfg,
                static_cast<u8 *>(ctx->slab_ptrs[0]), static_cast<u8 *>(ctx->slab_ptrs[1]));
        } else if (has_mtp && item == max_item) {
            ok = ldr_copy_mtp_slab(ctx->shards, ctx->cfg, ctx->mtp_desc,
                static_cast<u8 *>(ctx->slab_ptrs[22]));
        } else {
            const u32 li = static_cast<u32>(item - 1L);
            const htp_layer_desc *ld = &ctx->layers[li];
            u8 *sp = static_cast<u8 *>(ctx->slab_ptrs[ld->slab_idx]);
            u8 *ex = static_cast<u8 *>(ctx->slab_ptrs[ld->expert_slab_idx]);
            ok = ldr_copy_layer_attn(ctx->shards, ld, hc_i8, sp) &&
                ldr_copy_layer_moe(ctx->shards, ld, hc_i8, sp, ex);
        }
        if (!ok) { InterlockedExchange(&ctx->failed, 1L); break; }
    }
    return 0;
}

static bool ldr_run_parallel_repack(
    const Qwen4ShardSet *ss,
    const htp_model_cfg *cfg,
    const htp_layer_desc *layers,
    const htp_mtp_desc *mtp_desc,
    void *const *slab_ptrs
) noexcept {
    HL_ASSERT(ss != nullptr && cfg != nullptr && layers != nullptr && slab_ptrs != nullptr);
    HL_ASSERT(cfg->num_layers == 40u);
    Qwen4RepackCtx ctx = {ss, cfg, layers, mtp_desc, slab_ptrs, 0L, 0L};
    HANDLE th[QWEN4_REPACK_THREADS] = {};
    for (u32 i = 0u; i < QWEN4_REPACK_THREADS; ++i) {
        th[i] = CreateThread(nullptr, 0u, ldr_repack_worker_proc, &ctx, 0u, nullptr);
        if (th[i] == nullptr) { InterlockedExchange(&ctx.failed, 1L); }
    }
    for (u32 i = 0u; i < QWEN4_REPACK_THREADS; ++i) {
        if (th[i] != nullptr) {
            WaitForSingleObject(th[i], INFINITE);
            CloseHandle(th[i]);
        }
    }
    return ctx.failed == 0L;
}

static void ldr_init_qwen4_cfg(
    htp_model_cfg *cfg,
    u32 max_seq_len,
    bool kv_int8,
    bool hc_int8,
    bool enable_mtp
) noexcept {
    HL_ASSERT(cfg != nullptr && max_seq_len >= 64u);
    std::memset(cfg, 0, sizeof(*cfg));
    cfg->magic = HTP_INFER_MAGIC;
    cfg->version = HTP_INFER_VERSION;
    cfg->flags = HTP_INFER_FLAG_UDMA | HTP_INFER_FLAG_BYPASS |
        HTP_INFER_FLAG_PEAK_POWER | HTP_INFER_FLAG_CHAIN8 |
        HTP_MODEL_FLAG_REAL_QWEN4 | HTP_MODEL_FLAG_FP16_DENSE |
        HTP_MODEL_FLAG_GDN_SIGMOID | HTP_MODEL_FLAG_QSA_INTERL_G |
        HTP_MODEL_FLAG_HOST_EMBED | (kv_int8 ? HTP_MODEL_FLAG_KV_INT8 : 0u) |
        (hc_int8 ? HTP_MODEL_FLAG_HC_INT8 : 0u) | (enable_mtp ? HTP_MODEL_FLAG_MTP : 0u);
    cfg->num_layers = 40u;
    cfg->hidden_size = 2048u;
    cfg->vocab_size = 248320u;
    cfg->max_seq_len = max_seq_len;
    cfg->num_slabs = enable_mtp ? 23u : 22u;
    cfg->gdn_layers = 30u;
    cfg->gdn_k_heads = 16u;
    cfg->gdn_v_heads = 32u;
    cfg->gdn_head_dim = 128u;
    cfg->gdn_conv_kernel = 4u;
    cfg->qsa_layers = 10u;
    cfg->qsa_heads = 16u;
    cfg->qsa_kv_heads = 2u;
    cfg->qsa_head_dim = 256u;
    cfg->qsa_rotary_dim = 64u;
    cfg->qsa_rope_theta_x100 = 1000000000u;
    cfg->hc_mult = 4u;
    cfg->hc_lowrank = 256u;
    cfg->idx_heads = 4u;
    cfg->idx_head_dim = 128u;
    cfg->idx_budget = 2048u;
    cfg->idx_compress = 4u;
    cfg->ple.enabled = 1u;
    cfg->ple.layer_idx = 1u;
    cfg->ple.conv_kernel = 4u;
    cfg->ple.conv_dilation = 3u;
    cfg->ple.slab_idx = 0u;
    cfg->num_experts = 256u;
    cfg->top_k = 8u;
    cfg->moe_inter = 512u;
    cfg->shared_inter = 512u;
    cfg->rms_eps_bits = htp_f32_to_bits(1e-6f);
    cfg->embed_slab_idx = 0u;
    cfg->final_hc_slab = 1u;
    if (enable_mtp) { cfg->reserved[0] = 22ULL; cfg->reserved[1] = 0ULL; }
    htp_state_layout lay = {};
    htp_compute_state_layout(cfg, &lay);
    cfg->state_bytes_required = lay.total_bytes;
    HL_ASSERT(cfg->state_bytes_required > 0ULL);
}

void qwen4_host_files_close(Qwen4HostFiles *hf) noexcept {
    HL_ASSERT(hf != nullptr);
    if (hf->embed_map_view != nullptr) { UnmapViewOfFile(hf->embed_map_view); }
    if (hf->embed_map_handle != nullptr) { CloseHandle(static_cast<HANDLE>(hf->embed_map_handle)); }
    if (hf->embed_file_handle != nullptr && hf->embed_file_handle != INVALID_HANDLE_VALUE) {
        CloseHandle(static_cast<HANDLE>(hf->embed_file_handle));
    }
    if (hf->ngram_file_handle != nullptr && hf->ngram_file_handle != INVALID_HANDLE_VALUE) {
        CloseHandle(static_cast<HANDLE>(hf->ngram_file_handle));
    }
    for (u32 i = 0u; i < QWEN4_NGRAM_MAX_HEADS; ++i) {
        if (hf->ngram_events[i] != nullptr) {
            CloseHandle(static_cast<HANDLE>(hf->ngram_events[i]));
        }
    }
    if (hf->ngram_cache != nullptr) { VirtualFree(hf->ngram_cache, 0u, MEM_RELEASE); }
    std::memset(hf, 0, sizeof(*hf));
    HL_ASSERT(hf->embed_bf16 == nullptr);
}

static bool ldr_read_ngram_misses(
    const Qwen4HostFiles *hf,
    const u64 *rows,
    const u32 *miss_h,
    u32 n_miss,
    u16 miss_buf[QWEN4_NGRAM_MAX_HEADS][QWEN4_NGRAM_WORDS_K4]
) noexcept {
    HL_ASSERT(hf != nullptr && rows != nullptr && miss_h != nullptr);
    HL_ASSERT(n_miss > 0u && n_miss <= QWEN4_NGRAM_MAX_HEADS);
    auto fh = static_cast<HANDLE>(hf->ngram_file_handle);
    OVERLAPPED ovs[QWEN4_NGRAM_MAX_HEADS] = {};
    HANDLE wait_evs[QWEN4_NGRAM_MAX_HEADS] = {};
    bool pending[QWEN4_NGRAM_MAX_HEADS] = {};
    DWORD sync_got[QWEN4_NGRAM_MAX_HEADS] = {};
    u32 nwait = 0u;
    bool ok = true;
    for (u32 m = 0u; m < n_miss; ++m) {
        const u32 h = miss_h[m];
        const u32 sh = static_cast<u32>(rows[h] / hf->ngram_meta.shard_rows);
        const u64 local = rows[h] - static_cast<u64>(sh) * hf->ngram_meta.shard_rows;
        const u64 off = hf->ngram_meta.shard_file_off[sh] + local * 66ULL;
        auto ev = static_cast<HANDLE>(hf->ngram_events[m]);
        ResetEvent(ev);
        ovs[m].Offset = static_cast<DWORD>(off & 0xFFFFFFFFULL);
        ovs[m].OffsetHigh = static_cast<DWORD>(off >> 32u);
        ovs[m].hEvent = ev;
        if (!ReadFile(fh, miss_buf[m], 66u, &sync_got[m], &ovs[m])) {
            if (GetLastError() == ERROR_IO_PENDING) {
                pending[m] = true;
                wait_evs[nwait++] = ev;
            } else {
                ok = false;
                break;
            }
        } else if (sync_got[m] != 66u) {
            ok = false;
            break;
        }
    }
    if (!ok && nwait > 0u) { (void) CancelIo(fh); }
    if (nwait > 0u && WaitForMultipleObjects(nwait, wait_evs, TRUE, INFINITE) == WAIT_FAILED) {
        ok = false;
    }
    for (u32 m = 0u; ok && m < n_miss; ++m) {
        if (pending[m]) {
            DWORD got = 0u;
            if (!GetOverlappedResult(fh, &ovs[m], &got, FALSE) || got != 66u) { ok = false; }
        }
    }
    return ok;
}

bool qwen4_host_lookup_embed_and_ple(
    Qwen4HostFiles *hf,
    Qwen4NgramState *ng_st,
    u32 tok_id,
    f32 *input_emb_out,
    f32 *ple_emb_out
) noexcept {
    HL_ASSERT(hf != nullptr && ng_st != nullptr && input_emb_out != nullptr);
    HL_ASSERT(ple_emb_out != nullptr && hf->embed_bf16 != nullptr);
    if (tok_id >= hf->embed_vocab || hf->ngram_cache == nullptr) { return false; }
    qwen4_bf16_row_to_f32(
        hf->embed_bf16 + static_cast<u64>(tok_id) * hf->embed_dim, hf->embed_dim, input_emb_out
    );
    u64 rows[QWEN4_NGRAM_MAX_HEADS] = {};
    qwen4_ngram_hash_step(&hf->ngram_meta, ng_st, tok_id, rows);
    u32 miss_h[QWEN4_NGRAM_MAX_HEADS] = {};
    u32 n_miss = 0u;
    for (u32 h = 0u; h < QWEN4_NGRAM_MAX_HEADS; ++h) {
        const u32 si = static_cast<u32>(rows[h]) & hf->ngram_cache_mask;
        const Qwen4NgramCacheSlot *slot = &hf->ngram_cache[si];
        if (slot->valid != 0u && slot->row_id == rows[h]) { hf->ngram_cache_hits += 1ULL; }
        else { miss_h[n_miss++] = h; }
    }
    u16 miss_buf[QWEN4_NGRAM_MAX_HEADS][QWEN4_NGRAM_WORDS_K4] = {};
    if (n_miss > 0u) {
        if (!ldr_read_ngram_misses(hf, rows, miss_h, n_miss, miss_buf)) { return false; }
        for (u32 m = 0u; m < n_miss; ++m) {
            const u32 h = miss_h[m];
            const u32 si = static_cast<u32>(rows[h]) & hf->ngram_cache_mask;
            hf->ngram_cache[si].row_id = rows[h];
            hf->ngram_cache[si].valid = 1u;
            std::memcpy(hf->ngram_cache[si].packed, miss_buf[m], 66u);
            hf->ngram_disk_reads += 1ULL;
        }
    }
    for (u32 h = 0u; h < QWEN4_NGRAM_MAX_HEADS; ++h) {
        const u32 si = static_cast<u32>(rows[h]) & hf->ngram_cache_mask;
        qwen4_ngram_decode_row_k4(hf->ngram_cache[si].packed,
            hf->ngram_meta.head_bias_f16 + h * 128u, ple_emb_out + h * 128u);
    }
    return true;
}

static void ldr_cleanup_fail(
    Qwen4ShardSet *ss,
    u32 es,
    bool keep_es,
    void *arena_mem,
    Qwen4HostFiles *hf
) noexcept {
    HL_ASSERT(ss != nullptr && hf != nullptr);
    for (u32 s = 0u; s < ss->count; ++s) {
        if (!keep_es || s != es) { ldr_close_shard(&ss->items[s]); }
    }
    if (arena_mem != nullptr) { VirtualFree(arena_mem, 0u, MEM_RELEASE); }
    HL_ASSERT(hf->ngram_cache == nullptr || keep_es);
}

static bool ldr_plan_all_slabs(
    const Qwen4ShardSet *ss,
    htp_model_cfg *cfg,
    u32 quant_mode,
    htp_layer_desc *layers,
    htp_mtp_desc *mtp_out,
    u64 cursors[HTP_INFER_MAX_SLABS]
) noexcept {
    HL_ASSERT(ss != nullptr && cfg != nullptr && layers != nullptr && quant_mode <= 2u);
    u64 *c0 = &cursors[0], *c1 = &cursors[1];
    cfg->ple.key_proj_off = ldr_alloc_cursor(c0, 8192ULL * 2048ULL * 2ULL);
    cfg->ple.value_proj_off = ldr_alloc_cursor(c0, 2048ULL * 2048ULL * 2ULL);
    cfg->ple.norm_key_off = ldr_alloc_cursor(c0, 8192ULL * sizeof(f32));
    cfg->ple.norm_query_off = ldr_alloc_cursor(c0, 8192ULL * sizeof(f32));
    cfg->ple.norm_conv_off = ldr_alloc_cursor(c0, 8192ULL * sizeof(f32));
    cfg->ple.conv_w_off = ldr_alloc_cursor(c0, 8192ULL * 4ULL * sizeof(f32));
    u32 gi = 0u, qi = 0u;
    for (u32 li = 0u; li < cfg->num_layers; ++li) {
        if (!ldr_plan_layer(ss, cfg, quant_mode != 0u, li, &gi, &qi, cursors, &layers[li])) {
            return false;
        }
    }
    ldr_plan_hc(c1, false, (cfg->flags & HTP_MODEL_FLAG_HC_INT8) != 0u, &cfg->final_hc);
    if (!ldr_plan_exl3(ss, "lm_head", 1u, quant_mode == 1u, c1, &cfg->lm_head)) { return false; }
    if ((cfg->flags & HTP_MODEL_FLAG_MTP) != 0u &&
        (mtp_out == nullptr || !ldr_plan_mtp_slab(ss, cfg, quant_mode != 0u, &cursors[22],
            mtp_out))) {
        return false;
    }
    u64 max_del = 0ULL;
    for (u32 i = 2u; i < cfg->num_slabs; ++i) {
        if (cursors[i] > max_del) { max_del = cursors[i]; }
    }
    const u64 sim_va = htp_align_up_u64(cursors[0] + 4096ULL, 65536ULL) +
        htp_align_up_u64(cursors[1] + 4096ULL, 65536ULL) +
        htp_align_up_u64(max_del + 4096ULL, 65536ULL) + cfg->state_bytes_required;
    HL_ASSERT(gi == cfg->gdn_layers && qi == cfg->qsa_layers);
    return sim_va < QWEN4_VA_CEILING_BYTES;
}

inline constexpr u64 QWEN4_SLAB_CACHE_MAGIC = 0x484C534356310001ULL;

struct Qwen4SlabCacheHdr {
    u64 magic;
    u32 quant_mode;
    u32 hc_int8;
    u32 num_slabs;
    u32 pad0;
    u64 cfg_hash;
    u64 slab_used[HTP_INFER_MAX_SLABS];
};

struct Qwen4CacheReadCtx {
    const char *path;
    const u64 *slab_off;
    const u64 *slab_used;
    void *const *slab_ptrs;
    u32 num_slabs;
    volatile LONG next_slab;
    volatile LONG failed;
};

static inline void ldr_fnv1a_bytes(u64 *h, const void *ptr, u64 n) noexcept {
    HL_ASSERT(h != nullptr && ptr != nullptr && n > 0ULL);
    const u8 *b = static_cast<const u8 *>(ptr);
    u64 v = *h;
    for (u64 i = 0ULL; i < n; ++i) {
        v ^= b[i];
        v *= 1099511628211ULL;
    }
    *h = v;
}

static void ldr_cache_path(
    char *path,
    u32 cap,
    const char *dir,
    u32 qm,
    bool hc_i8,
    bool enable_mtp
) noexcept {
    HL_ASSERT(path != nullptr && cap >= 64u && dir != nullptr);
    HL_ASSERT(qm <= 2u);
    if (enable_mtp) {
        std::snprintf(path, cap, "%s\\.hexlight_cache_q%u_hc%u_mtp1.bin",
            dir, qm, hc_i8 ? 1u : 0u);
    } else {
        std::snprintf(path, cap, "%s\\.hexlight_cache_q%u_hc%u.bin",
            dir, qm, hc_i8 ? 1u : 0u);
    }
}

static u64 ldr_compute_cache_hash(
    const htp_model_cfg *cfg,
    const htp_layer_desc *layers,
    const htp_mtp_desc *mtp_desc,
    const Qwen4ShardSet *ss,
    const u64 slab_used[HTP_INFER_MAX_SLABS]
) noexcept {
    HL_ASSERT(cfg != nullptr && layers != nullptr && ss != nullptr && slab_used != nullptr);
    HL_ASSERT(cfg->num_layers > 0u && cfg->num_slabs <= HTP_INFER_MAX_SLABS);
    htp_model_cfg hc = *cfg;
    hc.max_seq_len = 0u;
    hc.state_bytes_required = 0ULL;
    hc.flags &= ~HTP_MODEL_FLAG_KV_INT8;
    u64 h = 14695981039346656037ULL;
    ldr_fnv1a_bytes(&h, &hc, sizeof(hc));
    ldr_fnv1a_bytes(&h, layers, static_cast<u64>(cfg->num_layers) * sizeof(htp_layer_desc));
    if ((cfg->flags & HTP_MODEL_FLAG_MTP) != 0u && mtp_desc != nullptr) {
        ldr_fnv1a_bytes(&h, mtp_desc, sizeof(*mtp_desc));
    }
    ldr_fnv1a_bytes(&h, slab_used, static_cast<u64>(cfg->num_slabs) * sizeof(u64));
    for (u32 i = 0u; i < ss->count; ++i) {
        ldr_fnv1a_bytes(&h, &ss->items[i].size_bytes, sizeof(u64));
    }
    return h;
}

static bool ldr_cache_seq_rw(
    HANDLE fh,
    void *ptr,
    u64 bytes,
    bool do_write
) noexcept {
    HL_ASSERT(fh != INVALID_HANDLE_VALUE && ptr != nullptr && bytes > 0ULL);
    u8 *p = static_cast<u8 *>(ptr);
    u64 done = 0ULL;
    while (done < bytes) {
        const u64 rem = bytes - done;
        const DWORD chunk = (rem > (64ULL << 20u)) ? (64u << 20u) : static_cast<DWORD>(rem);
        DWORD io = 0u;
        const BOOL ok = do_write
            ? WriteFile(fh, p + done, chunk, &io, nullptr)
            : ReadFile(fh, p + done, chunk, &io, nullptr);
        if (!ok || io == 0u) { return false; }
        done += io;
    }
    HL_ASSERT(done == bytes);
    return true;
}

static DWORD WINAPI ldr_cache_read_worker(LPVOID arg) noexcept {
    auto *ctx = reinterpret_cast<Qwen4CacheReadCtx *>(arg);
    HL_ASSERT(ctx != nullptr && ctx->path != nullptr && ctx->num_slabs > 0u);
    HANDLE fh = CreateFileA(ctx->path, GENERIC_READ, FILE_SHARE_READ, nullptr,
        OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        InterlockedExchange(&ctx->failed, 1L);
        return 0;
    }
    for (;;) {
        const LONG si = InterlockedIncrement(&ctx->next_slab) - 1L;
        if (si < 0L || static_cast<u32>(si) >= ctx->num_slabs) { break; }
        const u32 idx = static_cast<u32>(si);
        LARGE_INTEGER off = {};
        off.QuadPart = static_cast<LONGLONG>(ctx->slab_off[idx]);
        if (!SetFilePointerEx(fh, off, nullptr, FILE_BEGIN) ||
            !ldr_cache_seq_rw(fh, ctx->slab_ptrs[idx], ctx->slab_used[idx], false)) {
            InterlockedExchange(&ctx->failed, 1L);
            break;
        }
    }
    CloseHandle(fh);
    return 0;
}

static void ldr_cache_build_offsets(
    const u64 slab_used[HTP_INFER_MAX_SLABS],
    u32 num_slabs,
    u64 slab_off[HTP_INFER_MAX_SLABS],
    u64 *total_bytes_out
) noexcept {
    HL_ASSERT(slab_used != nullptr && slab_off != nullptr && total_bytes_out != nullptr);
    HL_ASSERT(num_slabs > 0u && num_slabs <= HTP_INFER_MAX_SLABS);
    u64 cur = 4096ULL;
    for (u32 i = 0u; i < num_slabs; ++i) {
        slab_off[i] = cur;
        cur += htp_align_up_u64(slab_used[i], 4096ULL);
    }
    *total_bytes_out = cur;
}

static bool ldr_cache_try_load(
    const char *dir,
    u32 qm,
    bool hc_i8,
    const htp_model_cfg *cfg,
    const htp_layer_desc *layers,
    const htp_mtp_desc *mtp_desc,
    const Qwen4ShardSet *ss,
    const u64 slab_used[HTP_INFER_MAX_SLABS],
    void *const slab_ptrs[HTP_INFER_MAX_SLABS]
) noexcept {
    HL_ASSERT(dir != nullptr && cfg != nullptr && layers != nullptr && ss != nullptr);
    char path[512] = {};
    ldr_cache_path(path, sizeof(path), dir, qm, hc_i8, (cfg->flags & HTP_MODEL_FLAG_MTP) != 0u);
    HANDLE fh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) { return false; }
    LARGE_INTEGER fsz = {};
    Qwen4SlabCacheHdr hdr = {};
    DWORD got = 0u;
    const BOOL ok_hdr = GetFileSizeEx(fh, &fsz) &&
        ReadFile(fh, &hdr, sizeof(hdr), &got, nullptr) && got == sizeof(hdr);
    CloseHandle(fh);
    if (!ok_hdr || hdr.magic != QWEN4_SLAB_CACHE_MAGIC || hdr.quant_mode != qm ||
        hdr.hc_int8 != (hc_i8 ? 1u : 0u) || hdr.num_slabs != cfg->num_slabs ||
        hdr.cfg_hash != ldr_compute_cache_hash(cfg, layers, mtp_desc, ss, slab_used) ||
        std::memcmp(hdr.slab_used, slab_used, static_cast<u64>(cfg->num_slabs) * 8ULL) != 0) {
        return false;
    }
    u64 slab_off[HTP_INFER_MAX_SLABS] = {}, tot = 0ULL;
    ldr_cache_build_offsets(slab_used, cfg->num_slabs, slab_off, &tot);
    if (static_cast<u64>(fsz.QuadPart) != tot) { return false; }
    Qwen4CacheReadCtx ctx = {path, slab_off, slab_used, slab_ptrs, cfg->num_slabs, 0L, 0L};
    const u32 nth = (cfg->num_slabs < 8u) ? cfg->num_slabs : 8u;
    HANDLE hs[8] = {};
    for (u32 t = 0u; t < nth; ++t) {
        hs[t] = CreateThread(nullptr, 0u, ldr_cache_read_worker, &ctx, 0u, nullptr);
    }
    for (u32 t = 0u; t < nth; ++t) {
        if (hs[t] != nullptr) { WaitForSingleObject(hs[t], INFINITE); CloseHandle(hs[t]); }
    }
    HL_ASSERT(nth >= 1u && nth <= 8u);
    return ctx.failed == 0L;
}

static bool ldr_cache_save(
    const char *dir,
    u32 qm,
    bool hc_i8,
    const htp_model_cfg *cfg,
    const htp_layer_desc *layers,
    const htp_mtp_desc *mtp_desc,
    const Qwen4ShardSet *ss,
    const u64 slab_used[HTP_INFER_MAX_SLABS],
    void *const slab_ptrs[HTP_INFER_MAX_SLABS]
) noexcept {
    HL_ASSERT(dir != nullptr && cfg != nullptr && layers != nullptr && ss != nullptr);
    char path[512] = {}, tmp[520] = {};
    ldr_cache_path(path, sizeof(path), dir, qm, hc_i8, (cfg->flags & HTP_MODEL_FLAG_MTP) != 0u);
    std::snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    HANDLE fh = CreateFileA(tmp, GENERIC_WRITE, 0u, nullptr,
        CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) { return false; }
    Qwen4SlabCacheHdr hdr = {QWEN4_SLAB_CACHE_MAGIC, qm, hc_i8 ? 1u : 0u, cfg->num_slabs, 0u,
        ldr_compute_cache_hash(cfg, layers, mtp_desc, ss, slab_used), {}};
    std::memcpy(hdr.slab_used, slab_used, static_cast<u64>(cfg->num_slabs) * sizeof(u64));
    u8 zpad[4096] = {};
    std::memcpy(zpad, &hdr, sizeof(hdr));
    bool ok = ldr_cache_seq_rw(fh, zpad, 4096ULL, true);
    std::memset(zpad, 0, sizeof(zpad));
    for (u32 i = 0u; i < cfg->num_slabs && ok; ++i) {
        const u64 aligned = htp_align_up_u64(slab_used[i], 4096ULL), pad = aligned - slab_used[i];
        ok = ldr_cache_seq_rw(fh, slab_ptrs[i], slab_used[i], true) &&
            (pad == 0ULL || ldr_cache_seq_rw(fh, zpad, pad, true));
    }
    CloseHandle(fh);
    HL_ASSERT(cfg->num_slabs > 0u);
    if (!ok || !MoveFileExA(tmp, path, MOVEFILE_REPLACE_EXISTING)) {
        DeleteFileA(tmp);
        return false;
    }
    return true;
}

static bool ldr_alloc_and_load_slabs(
    const char *model_dir,
    u32 quant_mode,
    bool hc_int8,
    bool enable_mtp,
    Qwen4AllocSlabFn alloc_fn,
    void *alloc_user,
    htp_model_cfg *cfg_out,
    htp_layer_desc *layers_out,
    htp_mtp_desc *mtp_desc,
    Qwen4ShardSet *ss,
    const u64 cursors[HTP_INFER_MAX_SLABS],
    void *slab_ptrs[HTP_INFER_MAX_SLABS],
    u64 slab_caps[HTP_INFER_MAX_SLABS],
    u64 slab_used[HTP_INFER_MAX_SLABS],
    u32 slab_flags[HTP_INFER_MAX_SLABS],
    u32 *num_slabs_out
) noexcept {
    HL_ASSERT(model_dir != nullptr && alloc_fn != nullptr && cfg_out != nullptr);
    HL_ASSERT(ss != nullptr && num_slabs_out != nullptr);
    HL_ASSERT(cfg_out->num_slabs <= HTP_INFER_MAX_SLABS);
    *num_slabs_out = cfg_out->num_slabs;
    for (u32 i = 0u; i < cfg_out->num_slabs; ++i) {
        slab_used[i] = cursors[i];
        slab_caps[i] = htp_align_up_u64(cursors[i] + 4096ULL, 65536ULL);
        slab_flags[i] = (i < 2u) ? 0u : 1u;
    }
    if (enable_mtp && cfg_out->num_slabs > 2u) {
        const u32 mtp_si = static_cast<u32>(cfg_out->reserved[0]);
        if (mtp_si >= 2u && mtp_si < cfg_out->num_slabs) {
            u64 max_del = 0ULL;
            for (u32 i = 2u; i < cfg_out->num_slabs; ++i) {
                if (i != mtp_si && slab_caps[i] > max_del) { max_del = slab_caps[i]; }
            }
            if (slab_caps[0] + slab_caps[1] + max_del +
                    cfg_out->state_bytes_required + slab_caps[mtp_si] < QWEN4_VA_CEILING_BYTES) {
                slab_flags[mtp_si] = 0u;
            }
        }
    }
    for (u32 i = 0u; i < cfg_out->num_slabs; ++i) {
        slab_ptrs[i] = alloc_fn(alloc_user, slab_caps[i]);
        if (slab_ptrs[i] == nullptr) { return false; }
    }
    if (quant_mode != 0u && ldr_cache_try_load(model_dir, quant_mode, hc_int8,
            cfg_out, layers_out, mtp_desc, ss, slab_used, slab_ptrs)) {
        std::printf("QWEN4_SLAB_CACHE=HIT quant=%u hc_i8=%u mtp=%u\n",
            quant_mode, hc_int8 ? 1u : 0u, enable_mtp ? 1u : 0u);
        return true;
    }
    const bool ok = ldr_run_parallel_repack(ss, cfg_out, layers_out, mtp_desc, slab_ptrs);
    if (ok && quant_mode != 0u) {
        const bool saved = ldr_cache_save(model_dir, quant_mode, hc_int8,
            cfg_out, layers_out, mtp_desc, ss, slab_used, slab_ptrs);
        std::printf("QWEN4_SLAB_CACHE=%s quant=%u hc_i8=%u mtp=%u\n",
            saved ? "MISS_SAVED" : "MISS_SAVE_FAIL", quant_mode, hc_int8 ? 1u : 0u,
            enable_mtp ? 1u : 0u);
    }
    return ok;
}

bool qwen4_load_real_model_dir(
    const char *model_dir,
    u32 max_seq_len,
    bool kv_int8,
    bool hc_int8,
    u32 quant_mode,
    bool enable_mtp,
    Qwen4AllocSlabFn alloc_fn,
    void *alloc_user,
    htp_model_cfg *cfg_out,
    htp_layer_desc *layers_out,
    void *slab_ptrs[HTP_INFER_MAX_SLABS],
    u64 slab_caps[HTP_INFER_MAX_SLABS],
    u64 slab_used[HTP_INFER_MAX_SLABS],
    u32 slab_flags[HTP_INFER_MAX_SLABS],
    u32 *num_slabs_out,
    Qwen4HostFiles *host_out
) noexcept {
    HL_ASSERT(model_dir != nullptr && alloc_fn != nullptr && cfg_out != nullptr);
    HL_ASSERT(layers_out != nullptr && num_slabs_out != nullptr && host_out != nullptr);
    HL_ASSERT(quant_mode <= 2u);
    std::memset(host_out, 0, sizeof(*host_out));
    void *arena_mem = VirtualAlloc(nullptr, QWEN4_TEMP_ARENA_BYTES, MEM_COMMIT | MEM_RESERVE,
        PAGE_READWRITE);
    if (arena_mem == nullptr) { return false; }
    Arena arena = {};
    arena_init(&arena, static_cast<u8 *>(arena_mem), QWEN4_TEMP_ARENA_BYTES);
    Qwen4ShardSet ss = {};
    if (!ldr_open_all_shards(model_dir, &arena, &ss) ||
        !ldr_open_ngram(model_dir, &arena, host_out)) {
        ldr_cleanup_fail(&ss, 0u, false, arena_mem, host_out);
        qwen4_host_files_close(host_out);
        return false;
    }
    const StTensorDesc *ed = nullptr;
    const u8 *er = nullptr;
    if (!ldr_find_raw(&ss, "model.language_model.embed_tokens.weight", &ed, &er,
            &ss.embed_shard_idx) || ed->dtype != ST_DTYPE_BF16 || ed->rank != 2u ||
        ed->shape[0] != 248320u || ed->shape[1] != 2048u) {
        ldr_cleanup_fail(&ss, 0u, false, arena_mem, host_out);
        qwen4_host_files_close(host_out);
        return false;
    }
    ldr_init_qwen4_cfg(cfg_out, max_seq_len, kv_int8, hc_int8, enable_mtp);
    htp_mtp_desc mtp_desc = {};
    u64 cursors[HTP_INFER_MAX_SLABS] = {};
    if (!ldr_plan_all_slabs(&ss, cfg_out, quant_mode, layers_out, &mtp_desc, cursors)) {
        ldr_cleanup_fail(&ss, 0u, false, arena_mem, host_out);
        qwen4_host_files_close(host_out);
        return false;
    }
    const bool ok = ldr_alloc_and_load_slabs(model_dir, quant_mode, hc_int8, enable_mtp,
        alloc_fn, alloc_user, cfg_out, layers_out, &mtp_desc, &ss, cursors,
        slab_ptrs, slab_caps, slab_used, slab_flags, num_slabs_out);
    host_out->embed_map_view = const_cast<u8 *>(ss.items[ss.embed_shard_idx].data);
    host_out->embed_map_handle = ss.items[ss.embed_shard_idx].map_handle;
    host_out->embed_file_handle = ss.items[ss.embed_shard_idx].file_handle;
    host_out->embed_bf16 = reinterpret_cast<const u16 *>(er);
    host_out->embed_vocab = 248320u;
    host_out->embed_dim = 2048u;
    ldr_cleanup_fail(&ss, ss.embed_shard_idx, ok, arena_mem, host_out);
    if (!ok) { qwen4_host_files_close(host_out); }
    return ok;
}

} // namespace hexlight
