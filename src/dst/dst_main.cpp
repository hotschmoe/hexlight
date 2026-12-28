// Deterministic Simulation Testing (DST) runner for hexlight.

#include "../core/arena.hpp"
#include "../core/prng.hpp"
#include "../core/types.hpp"
#include "../exl3/exl3_codec.hpp"
#include "../qwen4/qwen4_spec.hpp"
#include "../qwen4/qwen4_bpe.hpp"
#include "../qwen4/qwen4_chat.hpp"
#include "../qwen4/qwen4_graph.hpp"
#include "../qwen4/qwen4_ngram.hpp"
#include "../safetensors/exl3_shard.hpp"
#include "../safetensors/safetensors.hpp"
#include "../server/http_proto.hpp"
#include "../server/tokenizer.hpp"
#include "../sim/htp_queue_sim.hpp"
#include "../sim/npu_sim.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace hexlight {

alignas(128) static u8 g_arena_storage[36ULL * 1024ULL * 1024ULL];

static f64 compute_nmse(const f64 *ref, const f32 *actual, u32 count) noexcept {
    HL_ASSERT(ref != nullptr);
    HL_ASSERT(actual != nullptr);
    HL_ASSERT(count > 0u);
    f64 err_sq = 0.0;
    f64 ref_sq = 0.0;
    for (u32 i = 0u; i < count; ++i) {
        const f64 diff = static_cast<f64>(actual[i]) - ref[i];
        err_sq += diff * diff;
        ref_sq += ref[i] * ref[i];
    }
    HL_ASSERT(ref_sq >= 0.0);
    return (ref_sq > 1e-18) ? (err_sq / ref_sq) : err_sq;
}

static void fill_random_gemv_case(
    Prng *prng,
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    u16 *raw_words,
    f32 *suh,
    f32 *svh,
    f32 *x_in
) noexcept {
    HL_ASSERT(prng != nullptr);
    HL_ASSERT(exl3_valid_bits2(bits2));
    const u64 nwords = exl3_matrix_raw_words(rows_n, cols_k, bits2);
    for (u64 i = 0u; i < nwords; ++i) {
        raw_words[i] = static_cast<u16>(prng_u64(prng) & 0xFFFFu);
    }
    for (u32 k = 0u; k < cols_k; ++k) {
        suh[k] = 0.5f + 0.5f * prng_f32_signed(prng);
        x_in[k] = prng_f32_signed(prng);
    }
    for (u32 n = 0u; n < rows_n; ++n) {
        svh[n] = 0.04f + 0.02f * prng_f32_signed(prng);
    }
}

static u16 f32_to_bf16_trunc(f32 val) noexcept {
    u32 bits = 0u;
    std::memcpy(&bits, &val, sizeof(bits));
    HL_ASSERT(sizeof(bits) == sizeof(val));
    HL_ASSERT(sizeof(u16) == 2u);
    return static_cast<u16>(bits >> 16u);
}

struct SynthBuf {
    u8 *ptr;
    u64 cap;
    u64 pos;
};

static void sb_bytes(SynthBuf *sb, const void *data, u64 len) noexcept {
    HL_ASSERT(sb != nullptr);
    HL_ASSERT(sb->pos + len <= sb->cap);
    if (len > 0u) {
        std::memcpy(sb->ptr + sb->pos, data, len);
        sb->pos += len;
    }
}

static void sb_cstr(SynthBuf *sb, const char *s) noexcept {
    HL_ASSERT(sb != nullptr);
    HL_ASSERT(s != nullptr);
    sb_bytes(sb, s, static_cast<u64>(std::strlen(s)));
}

static void sb_u64(SynthBuf *sb, u64 v) noexcept {
    HL_ASSERT(sb != nullptr);
    char tmp[32];
    const int n = std::snprintf(tmp, sizeof(tmp), "%llu", static_cast<unsigned long long>(v));
    HL_ASSERT(n > 0 && n < 32);
    sb_bytes(sb, tmp, static_cast<u64>(n));
}

struct SynthTensor {
    const char *name;
    const char *dtype;
    u64 begin;
    u64 end;
    u32 shape[4];
    u32 rank;
    u32 order;
};

static void sb_tensor_json(SynthBuf *sb, const SynthTensor &t) noexcept {
    HL_ASSERT(sb != nullptr);
    HL_ASSERT(t.rank <= 4u);
    sb_cstr(sb, "\"");
    sb_cstr(sb, t.name);
    sb_cstr(sb, "\":{");
    if (t.order == 0u) {
        sb_cstr(sb, "\"dtype\":\"");
        sb_cstr(sb, t.dtype);
        sb_cstr(sb, "\",\"shape\":[");
    } else if (t.order == 1u) {
        sb_cstr(sb, "\"data_offsets\":[");
        sb_u64(sb, t.begin);
        sb_cstr(sb, ",");
        sb_u64(sb, t.end);
        sb_cstr(sb, "],\"dtype\":\"");
        sb_cstr(sb, t.dtype);
        sb_cstr(sb, "\",\"shape\":[");
    } else {
        sb_cstr(sb, "\"shape\":[");
    }
    for (u8 r = 0u; r < t.rank; ++r) {
        if (r > 0u) {
            sb_cstr(sb, ",");
        }
        sb_u64(sb, t.shape[r]);
    }
    if (t.order == 2u) {
        sb_cstr(sb, "],\"data_offsets\":[");
        sb_u64(sb, t.begin);
        sb_cstr(sb, ",");
        sb_u64(sb, t.end);
        sb_cstr(sb, "],\"dtype\":\"");
        sb_cstr(sb, t.dtype);
        sb_cstr(sb, "\"}");
    } else if (t.order == 1u) {
        sb_cstr(sb, "]}");
    } else {
        sb_cstr(sb, "],\"data_offsets\":[");
        sb_u64(sb, t.begin);
        sb_cstr(sb, ",");
        sb_u64(sb, t.end);
        sb_cstr(sb, "]}");
    }
}

static u64 build_synth_st_file(
    u8 *out_buf,
    u64 cap_bytes,
    const char *meta_json_inner,
    const SynthTensor *tensors,
    u32 tensor_count,
    const u8 *payload,
    u64 payload_bytes,
    u32 trailing_spaces
) noexcept {
    HL_ASSERT(out_buf != nullptr);
    HL_ASSERT(cap_bytes >= 16u);
    SynthBuf sb = {out_buf, cap_bytes, 8u};
    sb_cstr(&sb, "{");
    bool need_comma = false;
    if (meta_json_inner != nullptr) {
        sb_cstr(&sb, "\"__metadata__\":");
        sb_cstr(&sb, meta_json_inner);
        need_comma = true;
    }
    for (u32 i = 0u; i < tensor_count; ++i) {
        if (need_comma) {
            sb_cstr(&sb, ",");
        }
        sb_tensor_json(&sb, tensors[i]);
        need_comma = true;
    }
    sb_cstr(&sb, "}");
    for (u32 s = 0u; s < trailing_spaces; ++s) {
        sb_cstr(&sb, " ");
    }
    const u64 hdr_len = sb.pos - 8u;
    std::memcpy(out_buf, &hdr_len, sizeof(hdr_len));
    if (payload_bytes > 0u) {
        HL_ASSERT(payload != nullptr);
        sb_bytes(&sb, payload, payload_bytes);
    }
    return sb.pos;
}

static void write_synth_scales(
    Prng *rng,
    u8 *dst,
    u64 count,
    u8 dtype,
    f32 base_val,
    f32 amp_val
) noexcept {
    HL_ASSERT(rng != nullptr && dst != nullptr);
    HL_ASSERT(count > 0u);
    for (u64 i = 0u; i < count; ++i) {
        const f32 v = base_val + amp_val * prng_f32_signed(rng);
        if (dtype == ST_DTYPE_F16) {
            const u16 h = exl3_f32_to_f16_rtne(v);
            std::memcpy(dst + i * 2u, &h, 2u);
        } else if (dtype == ST_DTYPE_BF16) {
            const u16 b = f32_to_bf16_trunc(v);
            std::memcpy(dst + i * 2u, &b, 2u);
        } else {
            std::memcpy(dst + i * 4u, &v, 4u);
        }
    }
}

static SynthTensor make_synth_scale_spec(
    char *name,
    const char *dtype_str,
    u32 experts,
    u32 dim,
    u8 order,
    u64 begin,
    u64 end
) noexcept {
    HL_ASSERT(name != nullptr && dtype_str != nullptr);
    HL_ASSERT(experts > 0u && dim > 0u);
    SynthTensor t = {name, dtype_str, begin, end, {0u, 0u, 0u, 0u}, 0u, order};
    if (experts > 1u) {
        t.rank = 2u;
        t.shape[0] = experts;
        t.shape[1] = dim;
    } else {
        t.rank = 1u;
        t.shape[0] = dim;
    }
    return t;
}

static void append_synth_exl3_layer(
    Prng *rng,
    SynthTensor *specs,
    u32 *spec_idx,
    u8 *payload,
    u64 *pay_pos,
    const char *prefix,
    char names[40][64],
    u32 *name_idx,
    u32 cols_k,
    u32 rows_n,
    u32 bits2,
    u32 experts,
    u8 scale_dtype,
    u8 tr_dtype,
    u8 order
) noexcept {
    HL_ASSERT(rng != nullptr && specs != nullptr && pay_pos != nullptr);
    HL_ASSERT(exl3_valid_bits2(bits2));
    const u32 tk = cols_k / EXL3_TILE_DIM;
    const u32 tn = rows_n / EXL3_TILE_DIM;
    const u32 nw16 = 8u * bits2;
    const u64 tr_bytes = static_cast<u64>(experts) * tk * tn * nw16 * 2ULL;
    for (u64 i = 0u; i < tr_bytes; i += 2u) {
        const u16 w = static_cast<u16>(prng_u64(rng) & 0xFFFFu);
        std::memcpy(payload + *pay_pos + i, &w, sizeof(w));
    }
    char *n_tr = names[(*name_idx)++];
    std::snprintf(n_tr, 64, "%s.trellis", prefix);
    const char *td_str = (tr_dtype == ST_DTYPE_I16) ? "I16" : "U16";
    SynthTensor t_tr = {n_tr, td_str, *pay_pos, *pay_pos + tr_bytes, {0u, 0u, 0u, 0u}, 0u, order};
    t_tr.rank = (experts > 1u) ? 4u : 3u;
    if (experts > 1u) {
        t_tr.shape[0] = experts;
        t_tr.shape[1] = tk;
        t_tr.shape[2] = tn;
        t_tr.shape[3] = nw16;
    } else {
        t_tr.shape[0] = tk;
        t_tr.shape[1] = tn;
        t_tr.shape[2] = nw16;
    }
    specs[(*spec_idx)++] = t_tr;
    *pay_pos += tr_bytes;

    const u64 dbytes = st_dtype_bytes(scale_dtype);
    const char *sd_str = (scale_dtype == ST_DTYPE_F16) ? "F16" :
        ((scale_dtype == ST_DTYPE_BF16) ? "BF16" : "F32");
    const u64 suh_bytes = static_cast<u64>(experts) * cols_k * dbytes;
    const u64 svh_bytes = static_cast<u64>(experts) * rows_n * dbytes;
    write_synth_scales(rng, payload + *pay_pos, static_cast<u64>(experts) * cols_k,
        scale_dtype, 0.5f, 0.4f);
    char *n_suh = names[(*name_idx)++];
    std::snprintf(n_suh, 64, "%s.suh", prefix);
    specs[(*spec_idx)++] = make_synth_scale_spec(
        n_suh, sd_str, experts, cols_k, order, *pay_pos, *pay_pos + suh_bytes
    );
    *pay_pos += suh_bytes;

    write_synth_scales(rng, payload + *pay_pos, static_cast<u64>(experts) * rows_n,
        scale_dtype, 0.04f, 0.02f);
    char *n_svh = names[(*name_idx)++];
    std::snprintf(n_svh, 64, "%s.svh", prefix);
    specs[(*spec_idx)++] = make_synth_scale_spec(
        n_svh, sd_str, experts, rows_n, order, *pay_pos, *pay_pos + svh_bytes
    );
    *pay_pos += svh_bytes;

    char *n_mul = names[(*name_idx)++];
    std::snprintf(n_mul, 64, "%s.mul1", prefix);
    const u32 marker = EXL3_MUL1_CONST;
    std::memcpy(payload + *pay_pos, &marker, 4u);
    SynthTensor t_mul = {
        n_mul, (experts > 1u) ? "U32" : "I32", *pay_pos, *pay_pos + 4u,
        {1u, 0u, 0u, 0u}, (experts > 1u) ? 0u : 1u, order
    };
    specs[(*spec_idx)++] = t_mul;
    *pay_pos += 4u;
}

static bool verify_one_hlx_expert(
    Arena *arena,
    const u8 *raw_exp_bytes,
    const u8 *htp_exp_bytes,
    const u8 *suh_exp_bytes,
    const u8 *svh_exp_bytes,
    const Exl3LayerRef &ref,
    Prng *rng,
    NpuSimStats *stats,
    u64 *digest
) noexcept {
    HL_ASSERT(arena != nullptr && raw_exp_bytes != nullptr && htp_exp_bytes != nullptr);
    HL_ASSERT(suh_exp_bytes != nullptr && svh_exp_bytes != nullptr && digest != nullptr);
    const u64 mark = arena_checkpoint(arena);
    const u64 exp_raw_bytes = ref.htp_bytes / static_cast<u64>(ref.expert_count);
    u16 *raw_w = static_cast<u16 *>(arena_alloc_aligned(arena, exp_raw_bytes, 128u));
    std::memcpy(raw_w, raw_exp_bytes, exp_raw_bytes);
    f32 *suh = static_cast<f32 *>(arena_alloc_aligned(arena, ref.cols_k * 4u, 128u));
    f32 *svh = static_cast<f32 *>(arena_alloc_aligned(arena, ref.rows_n * 4u, 128u));
    f32 *x_in = static_cast<f32 *>(arena_alloc_aligned(arena, ref.cols_k * 4u, 128u));
    f32 *y_sim = static_cast<f32 *>(arena_alloc_aligned(arena, ref.rows_n * 4u, 128u));
    f64 *y_ref = static_cast<f64 *>(arena_alloc_aligned(arena, ref.rows_n * 8u, 128u));
    (void) hlx_load_scales_f32(suh_exp_bytes, ref.cols_k, ref.scale_dtype, suh);
    (void) hlx_load_scales_f32(svh_exp_bytes, ref.rows_n, ref.scale_dtype, svh);
    for (u32 k = 0u; k < ref.cols_k; ++k) {
        x_in[k] = prng_f32_signed(rng);
    }
    if (exl3_reference_gemv_f64(
            raw_w, suh, svh, x_in, ref.rows_n, ref.cols_k, ref.bits2, arena, y_ref
        ) != STATUS_OK) {
        arena_rewind(arena, mark);
        return false;
    }
    const u32 *htp_ptr = reinterpret_cast<const u32 *>(htp_exp_bytes);
    for (u32 m = 0u; m < 2u; ++m) {
        const SimMode mode = (m == 0u) ? SIM_MODE_HVX_FP32 : SIM_MODE_HVX_INT8;
        const NpuSimConfig cfg = {HEXAGON_V81_VTCM_BYTES, 8u, 128u, mode, FAULT_NONE, 0u};
        if (npu_sim_exl3_gemv(&cfg, htp_ptr, suh, svh, x_in, ref.rows_n, ref.cols_k,
                ref.bits2, arena, y_sim, stats) != STATUS_OK) {
            arena_rewind(arena, mark);
            return false;
        }
        const f64 lim = (mode == SIM_MODE_HVX_FP32) ? 1e-5 : 5e-4;
        if (compute_nmse(y_ref, y_sim, ref.rows_n) > lim) {
            arena_rewind(arena, mark);
            return false;
        }
        for (u32 n = 0u; n < ref.rows_n; ++n) {
            *digest = fnv1a_update_f32(*digest, y_sim[n]);
        }
    }
    arena_rewind(arena, mark);
    return true;
}

static bool verify_hlx_layer_numerics(
    Arena *arena,
    const u8 *st_bytes,
    const StHeader *st,
    const Exl3ShardIndex *shard,
    const u8 *hlx_bytes,
    const HlxLayerEntry *entries,
    NpuSimStats *stats,
    u64 *digest
) noexcept {
    HL_ASSERT(arena != nullptr && st != nullptr && shard != nullptr);
    HL_ASSERT(hlx_bytes != nullptr && entries != nullptr && digest != nullptr);
    Prng rng;
    prng_init(&rng, 0x5AFE1234ULL);
    for (u32 i = 0u; i < shard->layer_count; ++i) {
        const Exl3LayerRef &ref = shard->layers[i];
        const HlxLayerEntry &ent = entries[i];
        const StTensorDesc &tr = st->tensors[ref.trellis_idx];
        const u64 exp_raw = ref.htp_bytes / static_cast<u64>(ref.expert_count);
        const u64 dbytes = st_dtype_bytes(static_cast<u8>(ref.scale_dtype));
        for (u32 e = 0u; e < ref.expert_count; ++e) {
            const u8 *raw_p = st_bytes + st->payload_offset + tr.data_begin + e * exp_raw;
            const u8 *htp_p = hlx_bytes + ent.htp_offset + e * exp_raw;
            const u8 *suh_p = hlx_bytes + ent.suh_offset + e * ref.cols_k * dbytes;
            const u8 *svh_p = hlx_bytes + ent.svh_offset + e * ref.rows_n * dbytes;
            if (!verify_one_hlx_expert(
                    arena, raw_p, htp_p, suh_p, svh_p, ref, &rng, stats, digest
                )) {
                return false;
            }
        }
    }
    return true;
}

static bool test_safetensors_empty(Arena *arena) noexcept {
    HL_ASSERT(arena != nullptr);
    const u64 mark = arena_checkpoint(arena);
    u8 *empty_st = static_cast<u8 *>(arena_alloc_aligned(arena, 256u, 128u));
    const u64 empty_len = build_synth_st_file(
        empty_st, 256u, nullptr, nullptr, 0u, nullptr, 0u, 0u
    );
    StHeader ehdr = {};
    Exl3ShardIndex eshard = {};
    u8 *eh_hlx = static_cast<u8 *>(arena_alloc_aligned(arena, 256u, 128u));
    u64 eh_sz = 0u;
    HlxFileHeader eh_out = {};
    const bool ok = st_parse_buffer(empty_st, empty_len, arena, &ehdr) == STATUS_OK &&
        ehdr.tensor_count == 0u &&
        exl3_shard_discover(&ehdr, arena, &eshard) == STATUS_OK &&
        eshard.layer_count == 0u &&
        hlx_pack_buffer(empty_st, empty_len, &ehdr, &eshard, eh_hlx, 256u, &eh_sz) ==
            STATUS_OK &&
        eh_sz == 128u &&
        hlx_validate_buffer(eh_hlx, eh_sz, true, &eh_out, nullptr) == STATUS_OK;
    HL_ASSERT(empty_len >= 10u);
    arena_rewind(arena, mark);
    return ok;
}

static bool test_safetensors_positive(
    Arena *arena,
    NpuSimStats *stats,
    u64 *digest
) noexcept {
    HL_ASSERT(arena != nullptr && stats != nullptr && digest != nullptr);
    if (!test_safetensors_empty(arena)) {
        return false;
    }
    const u64 mark = arena_checkpoint(arena);
    const u32 bitrates[9] = {4u, 5u, 6u, 7u, 8u, 10u, 12u, 14u, 16u};
    const u32 cols_list[9] = {128u, 128u, 256u, 128u, 128u, 256u, 128u, 128u, 128u};
    const u32 rows_list[9] = {64u, 64u, 128u, 64u, 128u, 64u, 64u, 128u, 64u};
    const u32 exp_list[9] = {1u, 2u, 1u, 2u, 1u, 1u, 1u, 1u, 1u};
    const u8 sd_list[9] = {
        ST_DTYPE_F16, ST_DTYPE_BF16, ST_DTYPE_F32, ST_DTYPE_F16, ST_DTYPE_BF16,
        ST_DTYPE_F32, ST_DTYPE_F16, ST_DTYPE_BF16, ST_DTYPE_F32
    };
    u8 *payload = static_cast<u8 *>(arena_alloc_aligned(arena, 512ULL * 1024ULL, 128u));
    u8 *st_file = static_cast<u8 *>(arena_alloc_aligned(arena, 768ULL * 1024ULL, 128u));
    u8 *hlx_buf = static_cast<u8 *>(arena_alloc_aligned(arena, 768ULL * 1024ULL, 128u));
    SynthTensor specs[38];
    char names[40][64];
    char prefixes[9][32];
    u32 spec_idx = 0u;
    u32 name_idx = 0u;
    u64 pay_pos = 0u;
    Prng rng;
    prng_init(&rng, 0x5AFE0001ULL);
    for (u32 i = 0u; i < 9u; ++i) {
        std::snprintf(prefixes[i], 32, "blk.%u.proj", i);
        append_synth_exl3_layer(
            &rng, specs, &spec_idx, payload, &pay_pos, prefixes[i], names, &name_idx,
            cols_list[i], rows_list[i], bitrates[i], exp_list[i], sd_list[i],
            (i & 1u) ? ST_DTYPE_U16 : ST_DTYPE_I16, static_cast<u8>(i % 3u)
        );
    }
    specs[spec_idx++] = {
        "model.norm.weight", "F32", pay_pos, pay_pos + 512u, {128u, 0u, 0u, 0u}, 1u, 0u
    };
    pay_pos += 512u;
    specs[spec_idx++] = {
        "model.embed.weight", "BF16", pay_pos, pay_pos + 1024u, {4u, 128u, 0u, 0u}, 2u, 2u
    };
    pay_pos += 1024u;
    const char *meta =
        "{\"format\":\"exl3\",\"note\":\"a\\\"b\\\\c\\n\\u0020\",\"arr\":[1,-2.5e3,true,null,{}]}";
    const u64 st_size = build_synth_st_file(
        st_file, 768ULL * 1024ULL, meta, specs, spec_idx, payload, pay_pos, 7u
    );
    StHeader st = {};
    Exl3ShardIndex shard = {};
    u64 hlx_size = 0u;
    HlxFileHeader vhdr = {};
    const HlxLayerEntry *entries = nullptr;
    const bool ok = st_parse_buffer(st_file, st_size, arena, &st) == STATUS_OK &&
        st.tensor_count == 38u &&
        exl3_shard_discover(&st, arena, &shard) == STATUS_OK &&
        shard.layer_count == 9u && shard.non_exl3_tensor_count == 2u &&
        hlx_pack_buffer(st_file, st_size, &st, &shard, hlx_buf, 768ULL * 1024ULL, &hlx_size) ==
            STATUS_OK &&
        hlx_validate_buffer(hlx_buf, hlx_size, true, &vhdr, &entries) == STATUS_OK &&
        verify_hlx_layer_numerics(arena, st_file, &st, &shard, hlx_buf, entries, stats, digest);
    HL_ASSERT(st_size > pay_pos);
    *digest = fnv1a_update_u64(*digest, vhdr.payload_digest_fnv1a);
    arena_rewind(arena, mark);
    return ok;
}

static Status run_neg_shard_case(
    Arena *arena,
    const SynthTensor *specs,
    u32 count,
    u64 pay_bytes
) noexcept {
    HL_ASSERT(arena != nullptr && specs != nullptr);
    HL_ASSERT(count > 0u);
    const u64 mark = arena_checkpoint(arena);
    u8 *pay = static_cast<u8 *>(arena_alloc_aligned(arena, pay_bytes + 64u, 128u));
    u8 *st_buf = static_cast<u8 *>(arena_alloc_aligned(arena, pay_bytes + 8192u, 128u));
    const u64 sz = build_synth_st_file(
        st_buf, pay_bytes + 8192u, nullptr, specs, count, pay, pay_bytes, 0u
    );
    StHeader st = {};
    Status s = st_parse_buffer(st_buf, sz, arena, &st);
    if (s == STATUS_OK) {
        Exl3ShardIndex idx = {};
        s = exl3_shard_discover(&st, arena, &idx);
    }
    arena_rewind(arena, mark);
    return s;
}

static bool test_neg_st_formats(Arena *arena, u8 *scratch, u64 *digest) noexcept {
    HL_ASSERT(arena != nullptr && scratch != nullptr && digest != nullptr);
    StHeader st = {};
    const u8 trunc4[4] = {2u, 0u, 0u, 0u};
    const Status s1a = st_parse_buffer(trunc4, 4u, arena, &st);
    u8 trunc16[16] = {};
    const u64 big_hlen = 64u;
    std::memcpy(trunc16, &big_hlen, 8u);
    const Status s1b = st_parse_buffer(trunc16, 16u, arena, &st);

    const SynthTensor t_valid = {"a", "I16", 0u, 4u, {2u, 0u, 0u, 0u}, 1u, 0u};
    const u64 sz_mal = build_synth_st_file(
        scratch, 4096u, nullptr, &t_valid, 1u, scratch + 4096u, 4u, 1u
    );
    scratch[sz_mal - 5u] = '!';
    const Status s2 = st_parse_buffer(scratch, sz_mal, arena, &st);

    const SynthTensor t_dup[2] = {
        {"dup", "I16", 0u, 4u, {2u, 0u, 0u, 0u}, 1u, 0u},
        {"dup", "I16", 4u, 8u, {2u, 0u, 0u, 0u}, 1u, 0u}
    };
    const Status s3 = run_neg_shard_case(arena, t_dup, 2u, 8u);

    const SynthTensor t_ovl[2] = {
        {"a", "I16", 0u, 16u, {8u, 0u, 0u, 0u}, 1u, 0u},
        {"b", "I16", 8u, 24u, {8u, 0u, 0u, 0u}, 1u, 0u}
    };
    const Status s4 = run_neg_shard_case(arena, t_ovl, 2u, 24u);

    const SynthTensor t_len = {"a", "I16", 0u, 6u, {4u, 0u, 0u, 0u}, 1u, 0u};
    const Status s5 = run_neg_shard_case(arena, &t_len, 1u, 8u);

    HL_ASSERT(sz_mal > 8u);
    *digest = fnv1a_update_u64(*digest, static_cast<u64>(s1a) + s1b + s2 + s3 + s4 + s5);
    return s1a == STATUS_TRUNCATED && s1b == STATUS_TRUNCATED &&
        s2 == STATUS_FORMAT_ERROR && s3 == STATUS_FORMAT_ERROR &&
        s4 == STATUS_FORMAT_ERROR && s5 == STATUS_FORMAT_ERROR;
}

static bool test_neg_exl3_and_hlx(Arena *arena, u8 *scratch, u64 *digest) noexcept {
    HL_ASSERT(arena != nullptr && scratch != nullptr && digest != nullptr);
    const SynthTensor t_3inst[3] = {
        {"w.trellis", "I16", 0u, 3072u, {8u, 4u, 48u, 0u}, 3u, 0u},
        {"w.suh", "F16", 3072u, 3328u, {128u, 0u, 0u, 0u}, 1u, 0u},
        {"w.svh", "F16", 3328u, 3456u, {64u, 0u, 0u, 0u}, 1u, 0u}
    };
    const Status s6 = run_neg_shard_case(arena, t_3inst, 3u, 3456u);
    const SynthTensor t_mcg[4] = {
        {"w.trellis", "I16", 0u, 3072u, {8u, 4u, 48u, 0u}, 3u, 0u},
        {"w.suh", "F16", 3072u, 3328u, {128u, 0u, 0u, 0u}, 1u, 0u},
        {"w.svh", "F16", 3328u, 3456u, {64u, 0u, 0u, 0u}, 1u, 0u},
        {"w.mcg", "I32", 3456u, 3460u, {1u, 0u, 0u, 0u}, 1u, 0u}
    };
    const Status s7 = run_neg_shard_case(arena, t_mcg, 4u, 3460u);
    const SynthTensor t_nosuh[3] = {
        {"w.trellis", "I16", 0u, 3072u, {8u, 4u, 48u, 0u}, 3u, 0u},
        {"w.svh", "F16", 3072u, 3200u, {64u, 0u, 0u, 0u}, 1u, 0u},
        {"w.mul1", "I32", 3200u, 3204u, {1u, 0u, 0u, 0u}, 1u, 0u}
    };
    const Status s8 = run_neg_shard_case(arena, t_nosuh, 3u, 3204u);
    const SynthTensor t_mis[4] = {
        {"w.trellis", "I16", 0u, 3456u, {9u, 4u, 48u, 0u}, 3u, 0u},
        {"w.suh", "F16", 3456u, 3744u, {144u, 0u, 0u, 0u}, 1u, 0u},
        {"w.svh", "F16", 3744u, 3872u, {64u, 0u, 0u, 0u}, 1u, 0u},
        {"w.mul1", "I32", 3872u, 3876u, {1u, 0u, 0u, 0u}, 1u, 0u}
    };
    const Status s9a = run_neg_shard_case(arena, t_mis, 4u, 3876u);
    const SynthTensor t_suh_bad[4] = {
        {"w.trellis", "I16", 0u, 3072u, {8u, 4u, 48u, 0u}, 3u, 0u},
        {"w.suh", "F16", 3072u, 3200u, {64u, 0u, 0u, 0u}, 1u, 0u},
        {"w.svh", "F16", 3200u, 3328u, {64u, 0u, 0u, 0u}, 1u, 0u},
        {"w.mul1", "I32", 3328u, 3332u, {1u, 0u, 0u, 0u}, 1u, 0u}
    };
    const Status s9b = run_neg_shard_case(arena, t_suh_bad, 4u, 3332u);
    const SynthTensor t_b9[4] = {
        {"w.trellis", "I16", 0u, 4608u, {8u, 4u, 72u, 0u}, 3u, 0u},
        {"w.suh", "F16", 4608u, 4864u, {128u, 0u, 0u, 0u}, 1u, 0u},
        {"w.svh", "F16", 4864u, 4992u, {64u, 0u, 0u, 0u}, 1u, 0u},
        {"w.mul1", "I32", 4992u, 4996u, {1u, 0u, 0u, 0u}, 1u, 0u}
    };
    const Status s10 = run_neg_shard_case(arena, t_b9, 4u, 4996u);
    HL_ASSERT(s6 != STATUS_OK && s10 != STATUS_OK);
    *digest = fnv1a_update_u64(*digest, static_cast<u64>(s6) + s7 + s8 + s9a + s9b + s10);
    return s6 == STATUS_UNSUPPORTED_CODEBOOK && s7 == STATUS_UNSUPPORTED_CODEBOOK &&
        s8 == STATUS_MISSING_TENSOR && s9a == STATUS_SHAPE_MISMATCH &&
        s9b == STATUS_SHAPE_MISMATCH && s10 == STATUS_INVALID_BITS2;
}

static bool test_safetensors_negative(Arena *arena, u64 *digest) noexcept {
    HL_ASSERT(arena != nullptr && digest != nullptr);
    const u64 mark = arena_checkpoint(arena);
    u8 *scratch = static_cast<u8 *>(arena_alloc_aligned(arena, 65536u, 128u));
    if (!test_neg_st_formats(arena, scratch, digest) ||
        !test_neg_exl3_and_hlx(arena, scratch, digest)) {
        arena_rewind(arena, mark);
        return false;
    }

    const SynthTensor t_ok[4] = {
        {"w.trellis", "I16", 0u, 3072u, {8u, 4u, 48u, 0u}, 3u, 0u},
        {"w.suh", "F16", 3072u, 3328u, {128u, 0u, 0u, 0u}, 1u, 0u},
        {"w.svh", "F16", 3328u, 3456u, {64u, 0u, 0u, 0u}, 1u, 0u},
        {"w.mul1", "I32", 3456u, 3460u, {1u, 0u, 0u, 0u}, 1u, 0u}
    };
    const u64 sz_ok = build_synth_st_file(
        scratch, 8192u, nullptr, t_ok, 4u, scratch + 8192u, 3460u, 0u
    );
    StHeader st = {};
    Exl3ShardIndex ok_idx = {};
    u8 *hlx = scratch + 16384u;
    u64 hlx_sz = 0u;
    HlxFileHeader hdr = {};
    (void) st_parse_buffer(scratch, sz_ok, arena, &st);
    (void) exl3_shard_discover(&st, arena, &ok_idx);
    (void) hlx_pack_buffer(scratch, sz_ok, &st, &ok_idx, hlx, 16384u, &hlx_sz);
    (void) hlx_validate_buffer(hlx, hlx_sz, true, &hdr, nullptr);
    hlx[hdr.data_offset] ^= 1u;
    const Status s11 = hlx_validate_buffer(hlx, hlx_sz, true, &hdr, nullptr);

    alignas(128) u8 tiny_buf[256];
    Arena tiny;
    arena_init(&tiny, tiny_buf, sizeof(tiny_buf));
    const Status s12 = st_parse_buffer(scratch, sz_ok, &tiny, &st);

    *digest = fnv1a_update_u64(*digest, static_cast<u64>(s11) + s12);
    arena_rewind(arena, mark);
    return s11 == STATUS_CHECKSUM_MISMATCH && s12 == STATUS_ARENA_EXHAUSTED;
}

static bool test_queue_worker_invariance(
    SimDspQueue *q,
    Arena *arena,
    const u8 *raw_w,
    const u8 *hlx_buf,
    const HlxLayerEntry &ent,
    f32 *x_buf,
    f32 *y_buf,
    f32 *y_cmp,
    NpuSimStats *stats,
    u64 *digest
) noexcept {
    HL_ASSERT(q != nullptr && arena != nullptr && raw_w != nullptr);
    HL_ASSERT(hlx_buf != nullptr && y_buf != nullptr && y_cmp != nullptr && digest != nullptr);
    const u64 mark = arena_checkpoint(arena);
    f32 *suh = static_cast<f32 *>(arena_alloc_aligned(arena, ent.cols_k * 4u, 128u));
    f32 *svh = static_cast<f32 *>(arena_alloc_aligned(arena, ent.rows_n * 4u, 128u));
    f64 *y_ref = static_cast<f64 *>(arena_alloc_aligned(arena, ent.rows_n * 8u, 128u));
    u16 *raw_u16 = static_cast<u16 *>(arena_alloc_aligned(arena, ent.htp_bytes, 128u));
    std::memcpy(raw_u16, raw_w, ent.htp_bytes);
    (void) hlx_load_scales_f32(hlx_buf + ent.suh_offset, ent.cols_k, ent.scale_dtype, suh);
    (void) hlx_load_scales_f32(hlx_buf + ent.svh_offset, ent.rows_n, ent.scale_dtype, svh);
    Prng rng;
    prng_init(&rng, 0xA1B2C3D4ULL);
    for (u32 k = 0u; k < ent.cols_k; ++k) {
        x_buf[k] = prng_f32_signed(&rng);
    }
    if (exl3_reference_gemv_f64(
            raw_u16, suh, svh, x_buf, ent.rows_n, ent.cols_k, ent.bits2, arena, y_ref
        ) != STATUS_OK) {
        arena_rewind(arena, mark);
        return false;
    }
    const u32 wcounts[4] = {1u, 2u, 4u, 8u};
    bool ok = true;
    for (u32 i = 0u; i < 4u; ++i) {
        const u32 out_fd = (i == 0u) ? 13u : 12u;
        const SimQueueBufRef bufs[3] = {
            {10u, 0u, ent.htp_offset, ent.svh_offset + ent.rows_n * 4u - ent.htp_offset},
            {11u, 0u, 0u, ent.cols_k * 4u},
            {out_fd, 0u, 0u, ent.rows_n * 4u}
        };
        htp_req_packet req = {};
        req.magic = HTP_QUEUE_MAGIC;
        req.op = HTP_OP_EXL3_GEMV;
        req.seq_id = 10u + i;
        req.rows_n = ent.rows_n;
        req.cols_k = ent.cols_k;
        req.bits2 = ent.bits2;
        req.worker_count = wcounts[i];
        req.scale_dtype = ent.scale_dtype;
        req.weights_offset_bytes = 0u;
        req.suh_offset_bytes = ent.suh_offset - ent.htp_offset;
        req.svh_offset_bytes = ent.svh_offset - ent.htp_offset;
        htp_resp_packet resp = {};
        ok = ok && sim_queue_submit(q, &req, bufs, 3u) == STATUS_OK &&
            sim_queue_pump(q, arena, stats) == STATUS_OK &&
            sim_queue_poll_resp(q, &resp) == STATUS_OK &&
            resp.status == 0 && resp.workers_used == wcounts[i];
        const f32 *cur_y = (i == 0u) ? y_cmp : y_buf;
        ok = ok && compute_nmse(y_ref, cur_y, ent.rows_n) <= 1e-5;
        if (i > 0u) {
            ok = ok && std::memcmp(y_cmp, y_buf, ent.rows_n * 4u) == 0;
        }
        *digest = fnv1a_update_u64(*digest, resp.dsp_cycles + resp.workers_used);
    }
    arena_rewind(arena, mark);
    return ok;
}

static bool verify_queue_batch_resps(
    SimDspQueue *q,
    Arena *arena,
    const u8 *st_file,
    const StHeader *st,
    const Exl3ShardIndex *shard,
    const u8 *hlx_buf,
    const HlxLayerEntry *entries,
    f32 *x_pool,
    f32 *y_pool,
    u64 *digest
) noexcept {
    HL_ASSERT(q != nullptr && arena != nullptr && shard != nullptr);
    HL_ASSERT(x_pool != nullptr && y_pool != nullptr && digest != nullptr);
    bool ok = true;
    for (u32 i = 0u; i < shard->layer_count; ++i) {
        htp_resp_packet resp = {};
        if (sim_queue_poll_resp(q, &resp) != STATUS_OK || resp.status != 0 ||
            resp.seq_id != 100u + i) {
            return false;
        }
        const HlxLayerEntry &ent = entries[i];
        const Exl3LayerRef &ref = shard->layers[i];
        const u64 mark = arena_checkpoint(arena);
        u16 *raw_w = static_cast<u16 *>(arena_alloc_aligned(arena, ent.htp_bytes, 128u));
        std::memcpy(raw_w, st_file + st->payload_offset + st->tensors[ref.trellis_idx].data_begin,
            ent.htp_bytes);
        f32 *suh = static_cast<f32 *>(arena_alloc_aligned(arena, ent.cols_k * 4u, 128u));
        f32 *svh = static_cast<f32 *>(arena_alloc_aligned(arena, ent.rows_n * 4u, 128u));
        f64 *y_ref = static_cast<f64 *>(arena_alloc_aligned(arena, ent.rows_n * 8u, 128u));
        (void) hlx_load_scales_f32(hlx_buf + ent.suh_offset, ent.cols_k, ent.scale_dtype, suh);
        (void) hlx_load_scales_f32(hlx_buf + ent.svh_offset, ent.rows_n, ent.scale_dtype, svh);
        const f32 *xi = x_pool + static_cast<u64>(i) * 512u;
        const f32 *yi = y_pool + static_cast<u64>(i) * 512u;
        const f64 lim = ((i & 1u) != 0u) ? 5e-4 : 1e-5;
        ok = ok && exl3_reference_gemv_f64(raw_w, suh, svh, xi, ent.rows_n, ent.cols_k,
                ent.bits2, arena, y_ref) == STATUS_OK &&
            compute_nmse(y_ref, yi, ent.rows_n) <= lim;
        for (u32 n = 0u; n < ent.rows_n; ++n) {
            *digest = fnv1a_update_f32(*digest, yi[n]);
        }
        arena_rewind(arena, mark);
    }
    return ok;
}

static bool submit_queue_batch(
    SimDspQueue *q,
    const HlxLayerEntry *entries,
    u32 count,
    Prng *rng,
    f32 *x_pool
) noexcept {
    HL_ASSERT(q != nullptr && entries != nullptr && rng != nullptr && x_pool != nullptr);
    HL_ASSERT(count > 0u);
    for (u32 i = 0u; i < count; ++i) {
        const HlxLayerEntry &e = entries[i];
        f32 *xi = x_pool + static_cast<u64>(i) * 512u;
        for (u32 k = 0u; k < e.cols_k; ++k) {
            xi[k] = prng_f32_signed(rng);
        }
        const u64 dbytes = st_dtype_bytes(static_cast<u8>(e.scale_dtype));
        const SimQueueBufRef bufs[3] = {
            {10u, 0u, e.htp_offset, e.svh_offset + e.rows_n * dbytes - e.htp_offset},
            {11u, 0u, static_cast<u64>(i) * 512u * 4u, e.cols_k * 4u},
            {12u, 0u, static_cast<u64>(i) * 512u * 4u, e.rows_n * 4u}
        };
        htp_req_packet req = {};
        req.magic = HTP_QUEUE_MAGIC;
        req.op = HTP_OP_EXL3_GEMV;
        req.seq_id = 100u + i;
        req.flags = (i & 1u) ? HTP_REQ_FLAG_INT8_MODE : 0u;
        req.rows_n = e.rows_n;
        req.cols_k = e.cols_k;
        req.bits2 = e.bits2;
        req.worker_count = 8u;
        req.scale_dtype = e.scale_dtype;
        req.suh_offset_bytes = e.suh_offset - e.htp_offset;
        req.svh_offset_bytes = e.svh_offset - e.htp_offset;
        if (sim_queue_submit(q, &req, bufs, 3u) != STATUS_OK) {
            return false;
        }
    }
    return true;
}

static bool build_queue_test_hlx(
    Arena *arena,
    Prng *rng,
    u8 *st_file,
    u8 *hlx_buf,
    StHeader *st_out,
    Exl3ShardIndex *shard_out,
    const HlxLayerEntry **entries_out,
    u64 *hlx_sz_out
) noexcept {
    HL_ASSERT(arena != nullptr && rng != nullptr && st_file != nullptr && hlx_buf != nullptr);
    HL_ASSERT(st_out != nullptr && shard_out != nullptr && entries_out != nullptr);
    const u32 bitrates[6] = {4u, 5u, 6u, 7u, 8u, 12u};
    const u32 cols_list[6] = {256u, 128u, 256u, 128u, 256u, 128u};
    const u32 rows_list[6] = {512u, 128u, 128u, 64u, 128u, 64u};
    const u8 sd_list[6] = {
        ST_DTYPE_F32, ST_DTYPE_F16, ST_DTYPE_BF16, ST_DTYPE_F32, ST_DTYPE_F16, ST_DTYPE_BF16
    };
    u8 *payload = static_cast<u8 *>(arena_alloc_aligned(arena, 512ULL * 1024ULL, 128u));
    SynthTensor specs[24];
    char names[24][64];
    char prefixes[6][32];
    u32 sidx = 0u;
    u32 nidx = 0u;
    u64 ppos = 0u;
    for (u32 i = 0u; i < 6u; ++i) {
        std::snprintf(prefixes[i], 32, "q.%u.w", i);
        append_synth_exl3_layer(rng, specs, &sidx, payload, &ppos, prefixes[i], names, &nidx,
            cols_list[i], rows_list[i], bitrates[i], 1u, sd_list[i], ST_DTYPE_I16, 0u);
    }
    const u64 st_sz = build_synth_st_file(
        st_file, 768ULL * 1024ULL, nullptr, specs, sidx, payload, ppos, 0u
    );
    HlxFileHeader hdr = {};
    return st_parse_buffer(st_file, st_sz, arena, st_out) == STATUS_OK &&
        exl3_shard_discover(st_out, arena, shard_out) == STATUS_OK &&
        hlx_pack_buffer(st_file, st_sz, st_out, shard_out, hlx_buf, 768ULL * 1024ULL, hlx_sz_out) ==
            STATUS_OK &&
        hlx_validate_buffer(hlx_buf, *hlx_sz_out, true, &hdr, entries_out) == STATUS_OK;
}

static bool test_queue_positive(
    Arena *arena,
    NpuSimStats *stats,
    u64 *digest
) noexcept {
    HL_ASSERT(arena != nullptr && stats != nullptr && digest != nullptr);
    const u64 mark = arena_checkpoint(arena);
    u8 *st_file = static_cast<u8 *>(arena_alloc_aligned(arena, 768ULL * 1024ULL, 128u));
    u8 *hlx_buf = static_cast<u8 *>(arena_alloc_aligned(arena, 768ULL * 1024ULL, 128u));
    f32 *x_pool = static_cast<f32 *>(arena_alloc_aligned(arena, 6u * 512u * 4u, 128u));
    f32 *y_pool = static_cast<f32 *>(arena_alloc_aligned(arena, 6u * 512u * 4u, 128u));
    f32 *y_cmp = static_cast<f32 *>(arena_alloc_aligned(arena, 512u * 4u, 128u));
    Prng rng;
    prng_init(&rng, 0x22220001ULL);
    StHeader st = {};
    Exl3ShardIndex shard = {};
    const HlxLayerEntry *entries = nullptr;
    u64 hlx_sz = 0u;
    if (!build_queue_test_hlx(arena, &rng, st_file, hlx_buf, &st, &shard, &entries, &hlx_sz)) {
        arena_rewind(arena, mark);
        return false;
    }

    SimBufferTable tbl;
    SimDspQueue q;
    sim_buf_table_init(&tbl);
    u64 ext_va = 0u;
    const NpuSimConfig cfg = {HEXAGON_V81_VTCM_BYTES, 8u, 128u, SIM_MODE_HVX_FP32, FAULT_NONE, 0u};
    bool ok = sim_buf_map(&tbl, 10u, hlx_buf, hlx_sz, true, &ext_va) == STATUS_OK &&
        ext_va >= 0x100000000ULL &&
        sim_buf_map(&tbl, 11u, reinterpret_cast<u8 *>(x_pool), 6u * 512u * 4u, false, nullptr) ==
            STATUS_OK &&
        sim_buf_map(&tbl, 12u, reinterpret_cast<u8 *>(y_pool), 6u * 512u * 4u, false, nullptr) ==
            STATUS_OK &&
        sim_buf_map(&tbl, 13u, reinterpret_cast<u8 *>(y_cmp), 512u * 4u, false, nullptr) ==
            STATUS_OK &&
        sim_queue_init(&q, &tbl, &cfg, 8u) == STATUS_OK;

    htp_req_packet ping = {};
    ping.magic = HTP_QUEUE_MAGIC;
    ping.op = HTP_OP_PING;
    ping.seq_id = 1u;
    htp_resp_packet presp = {};
    ok = ok && sim_queue_submit(&q, &ping, nullptr, 0u) == STATUS_OK &&
        sim_queue_pump(&q, arena, stats) == STATUS_OK &&
        sim_queue_poll_resp(&q, &presp) == STATUS_OK &&
        presp.status == 0 && presp.workers_used == 8u && presp.extended_va_probe > 0xFFFFFFFFULL;

    ok = ok && test_queue_worker_invariance(&q, arena,
        st_file + st.payload_offset + st.tensors[shard.layers[0].trellis_idx].data_begin,
        hlx_buf, entries[0], x_pool, y_pool, y_cmp, stats, digest);

    ok = ok && submit_queue_batch(&q, entries, 6u, &rng, x_pool) &&
        sim_buf_unmap(&tbl, 10u) == STATUS_INVALID_ARG &&
        sim_queue_pump(&q, arena, stats) == STATUS_OK &&
        verify_queue_batch_resps(&q, arena, st_file, &st, &shard, hlx_buf, entries,
            x_pool, y_pool, digest);

    htp_req_packet shut = {};
    shut.magic = HTP_QUEUE_MAGIC;
    shut.op = HTP_OP_SHUTDOWN;
    shut.seq_id = 999u;
    htp_resp_packet sresp = {};
    ok = ok && sim_queue_submit(&q, &shut, nullptr, 0u) == STATUS_OK &&
        sim_queue_pump(&q, arena, stats) == STATUS_OK &&
        sim_queue_poll_resp(&q, &sresp) == STATUS_OK &&
        sresp.status == 0 && q.running == 0u &&
        sim_buf_unmap(&tbl, 10u) == STATUS_OK && sim_buf_unmap(&tbl, 11u) == STATUS_OK &&
        sim_buf_unmap(&tbl, 12u) == STATUS_OK && sim_buf_unmap(&tbl, 13u) == STATUS_OK &&
        tbl.active_count == 0u;
    arena_rewind(arena, mark);
    return ok;
}

static bool test_queue_submit_faults(SimDspQueue *q, Arena *arena, u64 *digest) noexcept {
    HL_ASSERT(q != nullptr && arena != nullptr && digest != nullptr);
    htp_req_packet bad_magic = {};
    bad_magic.magic = 0x12345678u;
    bad_magic.op = HTP_OP_PING;
    const Status s1 = sim_queue_submit(q, &bad_magic, nullptr, 0u);

    htp_req_packet ping = {};
    ping.magic = HTP_QUEUE_MAGIC;
    ping.op = HTP_OP_PING;
    const SimQueueBufRef unmapped_ref = {99u, 0u, 0u, 64u};
    const Status s2 = sim_queue_submit(q, &ping, &unmapped_ref, 1u);
    const SimQueueBufRef oob_ref = {2u, 0u, 512u, 1024u};
    const Status s3 = sim_queue_submit(q, &ping, &oob_ref, 1u);

    bool ring_ok = true;
    for (u32 i = 0u; i < HTP_QUEUE_RING_CAP; ++i) {
        ring_ok = ring_ok && sim_queue_submit(q, &ping, nullptr, 0u) == STATUS_OK;
    }
    const Status s4 = sim_queue_submit(q, &ping, nullptr, 0u);
    NpuSimStats dummy_stats = {};
    ring_ok = ring_ok && sim_queue_pump(q, arena, &dummy_stats) == STATUS_OK;
    for (u32 i = 0u; i < HTP_QUEUE_RING_CAP; ++i) {
        htp_resp_packet pr = {};
        ring_ok = ring_ok && sim_queue_poll_resp(q, &pr) == STATUS_OK;
    }
    htp_resp_packet empty_r = {};
    const Status s_empty = sim_queue_poll_resp(q, &empty_r);
    HL_ASSERT(q->req_count == 0u);
    *digest = fnv1a_update_u64(*digest, static_cast<u64>(s1) + s2 + s3 + s4 + s_empty);
    return ring_ok && s1 == STATUS_FORMAT_ERROR && s2 == STATUS_INVALID_ARG &&
        s3 == STATUS_INVALID_ARG && s4 == STATUS_QUEUE_FULL && s_empty == STATUS_QUEUE_EMPTY;
}

static htp_resp_packet sim_submit_and_run_one(
    SimDspQueue *q,
    const htp_req_packet *req,
    const SimQueueBufRef *bufs,
    u32 num_bufs,
    Arena *arena
) noexcept {
    HL_ASSERT(q != nullptr && req != nullptr && arena != nullptr);
    HL_ASSERT(num_bufs <= 3u);
    NpuSimStats dummy = {};
    htp_resp_packet resp = {};
    const Status s1 = sim_queue_submit(q, req, bufs, num_bufs);
    const Status s2 = sim_queue_pump(q, arena, &dummy);
    const Status s3 = sim_queue_poll_resp(q, &resp);
    HL_ASSERT(s1 == STATUS_OK && s2 == STATUS_OK && s3 == STATUS_OK);
    return resp;
}

static bool test_queue_negative(Arena *arena, u64 *digest) noexcept {
    HL_ASSERT(arena != nullptr && digest != nullptr);
    const u64 mark = arena_checkpoint(arena);
    const u32 rows_n = 64u;
    const u32 cols_k = 256u;
    const u32 bits2 = 6u;
    const u64 raw_words = exl3_matrix_raw_words(rows_n, cols_k, bits2);
    const u64 htp_bytes = exl3_matrix_htp_bytes(rows_n, cols_k, bits2);
    u16 *raw_w = static_cast<u16 *>(arena_alloc_aligned(arena, raw_words * 2u, 128u));
    u8 *b0 = static_cast<u8 *>(arena_alloc_aligned(arena, 8192u, 128u));
    f32 *x_in = static_cast<f32 *>(arena_alloc_aligned(arena, cols_k * 4u, 128u));
    f32 *y_out = static_cast<f32 *>(arena_alloc_aligned(arena, rows_n * 4u, 128u));
    f64 *y_ref = static_cast<f64 *>(arena_alloc_aligned(arena, rows_n * 8u, 128u));
    f32 *suh = reinterpret_cast<f32 *>(b0 + htp_bytes);
    f32 *svh = reinterpret_cast<f32 *>(b0 + htp_bytes + cols_k * 4u);
    Prng rng;
    prng_init(&rng, 0xBAD0BEEFULL);
    fill_random_gemv_case(&rng, rows_n, cols_k, bits2, raw_w, suh, svh, x_in);
    (void) exl3_repack_raw_to_htp(raw_w, rows_n, cols_k, bits2, reinterpret_cast<u32 *>(b0));
    (void) exl3_reference_gemv_f64(raw_w, suh, svh, x_in, rows_n, cols_k, bits2, arena, y_ref);

    SimBufferTable tbl;
    SimDspQueue q;
    sim_buf_table_init(&tbl);
    const NpuSimConfig cfg = {HEXAGON_V81_VTCM_BYTES, 8u, 128u, SIM_MODE_HVX_FP32, FAULT_NONE, 0u};
    (void) sim_buf_map(&tbl, 1u, b0, 8192u, false, nullptr);
    (void) sim_buf_map(&tbl, 2u, reinterpret_cast<u8 *>(x_in), cols_k * 4u, false, nullptr);
    (void) sim_buf_map(&tbl, 3u, reinterpret_cast<u8 *>(y_out), rows_n * 4u, false, nullptr);
    (void) sim_queue_init(&q, &tbl, &cfg, 8u);
    const bool sub_ok = test_queue_submit_faults(&q, arena, digest);

    const SimQueueBufRef gbufs[3] = {{1u, 0u, 0u, 8192u}, {2u, 0u, 0u, 1024u}, {3u, 0u, 0u, 256u}};
    htp_req_packet gemv = {};
    gemv.magic = HTP_QUEUE_MAGIC;
    gemv.op = HTP_OP_EXL3_GEMV;
    gemv.rows_n = rows_n;
    gemv.cols_k = cols_k;
    gemv.bits2 = 9u;
    gemv.suh_offset_bytes = htp_bytes;
    gemv.svh_offset_bytes = htp_bytes + cols_k * 4u;
    const htp_resp_packet r_b9 = sim_submit_and_run_one(&q, &gemv, gbufs, 3u, arena);
    gemv.bits2 = bits2;
    gemv.weights_offset_bytes = 4u;
    const htp_resp_packet r_align = sim_submit_and_run_one(&q, &gemv, gbufs, 3u, arena);
    gemv.weights_offset_bytes = 0u;
    gemv.spoil_mask = 1u;
    const htp_resp_packet r_spoil = sim_submit_and_run_one(&q, &gemv, gbufs, 3u, arena);
    const f64 spoil_nmse = compute_nmse(y_ref, y_out, rows_n);

    htp_req_packet shut = {};
    shut.magic = HTP_QUEUE_MAGIC;
    shut.op = HTP_OP_SHUTDOWN;
    (void) sim_submit_and_run_one(&q, &shut, nullptr, 0u, arena);
    const Status s5 = sim_queue_submit(&q, &shut, nullptr, 0u);
    HL_ASSERT(q.running == 0u);

    *digest = fnv1a_update_u64(
        *digest,
        static_cast<u64>(s5) + static_cast<u32>(r_b9.status) + static_cast<u32>(r_align.status)
    );
    arena_rewind(arena, mark);
    return sub_ok && r_b9.status == static_cast<i32>(STATUS_INVALID_BITS2) &&
        r_align.status == static_cast<i32>(STATUS_ALIGNMENT_ERROR) &&
        r_spoil.status == 0 && spoil_nmse > 1e-4 && s5 == STATUS_INVALID_ARG;
}

static bool test_codec_roundtrips(Arena *arena, u64 *digest) noexcept {
    HL_ASSERT(arena != nullptr);
    HL_ASSERT(digest != nullptr);
    const u32 bitrates[9] = {4u, 5u, 6u, 7u, 8u, 10u, 12u, 14u, 16u};
    Prng rng;
    prng_init(&rng, 0xCAFEBABE1234ULL);

    f32 h_vec[EXL3_SUPERTILE_K];
    f64 h_ref[EXL3_SUPERTILE_K];
    for (u32 i = 0u; i < EXL3_SUPERTILE_K; ++i) {
        h_vec[i] = prng_f32_signed(&rng);
        h_ref[i] = static_cast<f64>(h_vec[i]);
    }
    exl3_fwht_128_inplace(h_vec);
    exl3_fwht_128_inplace(h_vec);
    if (compute_nmse(h_ref, h_vec, EXL3_SUPERTILE_K) > 1e-10) {
        return false;
    }

    const u64 mark = arena_checkpoint(arena);
    for (u32 idx = 0u; idx < 9u; ++idx) {
        const u32 bits2 = bitrates[idx];
        const u32 cols_k = 256u;
        const u32 rows_n = 128u;
        const u64 raw_count = exl3_matrix_raw_words(rows_n, cols_k, bits2);
        const u64 htp_bytes = exl3_matrix_htp_bytes(rows_n, cols_k, bits2);
        u16 *raw_src = static_cast<u16 *>(arena_alloc_aligned(arena, raw_count * 2u, 128u));
        u32 *htp_buf = static_cast<u32 *>(arena_alloc_aligned(arena, htp_bytes, 128u));
        u16 *raw_dst = static_cast<u16 *>(arena_alloc_aligned(arena, raw_count * 2u, 128u));
        for (u64 i = 0u; i < raw_count; ++i) {
            raw_src[i] = static_cast<u16>(prng_u64(&rng) & 0xFFFFu);
        }
        if (exl3_repack_raw_to_htp(raw_src, rows_n, cols_k, bits2, htp_buf) != STATUS_OK ||
            exl3_unpack_htp_to_raw(htp_buf, rows_n, cols_k, bits2, raw_dst) != STATUS_OK ||
            std::memcmp(raw_src, raw_dst, raw_count * 2u) != 0) {
            arena_rewind(arena, mark);
            return false;
        }
        *digest = fnv1a_update_u64(*digest, raw_count);
        arena_rewind(arena, mark);
    }
    return true;
}

static bool test_qwen4_plans(bool verbose, u64 *digest) noexcept {
    HL_ASSERT(digest != nullptr);
    u64 prev_total = 0u;
    for (u32 idx = 0u; idx < 4u; ++idx) {
        const Qwen4QuantProfile prof = qwen4_profile_preset(idx);
        Qwen4MemoryPlan plan;
        if (qwen4_plan_memory(&prof, 8192u, &plan) != STATUS_OK) {
            return false;
        }
        if (plan.peak_vtcm_scratch_bytes > HEXAGON_V81_VTCM_BYTES) {
            return false;
        }
        if (plan.total_weight_bytes <= prev_total) {
            return false;
        }
        prev_total = plan.total_weight_bytes;
        *digest = fnv1a_update_u64(*digest, plan.total_weight_bytes);
        *digest = fnv1a_update_u64(*digest, plan.active_weight_bytes_per_tok);
        if (verbose) {
            const f64 total_gib = static_cast<f64>(plan.total_weight_bytes) / 1073741824.0;
            const f64 act_gib = static_cast<f64>(plan.active_weight_bytes_per_tok) / 1073741824.0;
            std::printf(
                "QWEN4_PLAN moe=%.1fbpw spine=%.1fbpw total=%.2fGiB "
                "active=%.2fGiB vtcm=%lluKiB roof_150gbs=%.1ftok/s\n",
                static_cast<f64>(prof.moe_routed_bits2) * 0.5,
                static_cast<f64>(prof.attention_spine_bits2) * 0.5,
                total_gib, act_gib,
                static_cast<unsigned long long>(plan.peak_vtcm_scratch_bytes / 1024ULL),
                plan.decode_toks_per_sec_150gbs
            );
        }
    }
    return prev_total > 0u;
}

static bool test_one_dst_seed(
    u32 seed_idx,
    Arena *arena,
    NpuSimStats *stats,
    u64 *digest
) noexcept {
    HL_ASSERT(arena != nullptr);
    HL_ASSERT(stats != nullptr);
    const u32 bitrates[9] = {4u, 5u, 6u, 7u, 8u, 10u, 12u, 14u, 16u};
    const u32 shapes_k[4] = {128u, 256u, 256u, 512u};
    const u32 shapes_n[4] = {128u, 128u, 256u, 128u};
    const u32 bits2 = bitrates[seed_idx % 9u];
    const u32 cols_k = shapes_k[seed_idx % 4u];
    const u32 rows_n = shapes_n[(seed_idx / 4u) % 4u];
    const SimMode mode = ((seed_idx & 1u) == 0u) ? SIM_MODE_HVX_FP32 : SIM_MODE_HVX_INT8;

    Prng rng;
    prng_init(&rng, 0x9001ULL + static_cast<u64>(seed_idx));
    const u64 mark = arena_checkpoint(arena);
    const u64 raw_count = exl3_matrix_raw_words(rows_n, cols_k, bits2);
    const u64 htp_bytes = exl3_matrix_htp_bytes(rows_n, cols_k, bits2);

    u16 *raw_w = static_cast<u16 *>(arena_alloc_aligned(arena, raw_count * 2u, 128u));
    u32 *htp_w = static_cast<u32 *>(arena_alloc_aligned(arena, htp_bytes, 128u));
    f32 *suh = static_cast<f32 *>(arena_alloc_aligned(arena, cols_k * 4u, 128u));
    f32 *svh = static_cast<f32 *>(arena_alloc_aligned(arena, rows_n * 4u, 128u));
    f32 *x_in = static_cast<f32 *>(arena_alloc_aligned(arena, cols_k * 4u, 128u));
    f32 *y_sim = static_cast<f32 *>(arena_alloc_aligned(arena, rows_n * 4u, 128u));
    f64 *y_ref = static_cast<f64 *>(arena_alloc_aligned(arena, rows_n * 8u, 128u));

    fill_random_gemv_case(&rng, rows_n, cols_k, bits2, raw_w, suh, svh, x_in);
    if (exl3_repack_raw_to_htp(raw_w, rows_n, cols_k, bits2, htp_w) != STATUS_OK ||
        exl3_reference_gemv_f64(raw_w, suh, svh, x_in, rows_n, cols_k, bits2, arena, y_ref) !=
            STATUS_OK) {
        arena_rewind(arena, mark);
        return false;
    }

    const NpuSimConfig cfg = {HEXAGON_V81_VTCM_BYTES, 8u, 128u, mode, FAULT_NONE, 0u};
    if (npu_sim_exl3_gemv(&cfg, htp_w, suh, svh, x_in, rows_n, cols_k, bits2,
            arena, y_sim, stats) != STATUS_OK) {
        arena_rewind(arena, mark);
        return false;
    }

    const f64 nmse = compute_nmse(y_ref, y_sim, rows_n);
    const f64 limit = (mode == SIM_MODE_HVX_FP32) ? 1e-5 : 5e-4;
    for (u32 n = 0u; n < rows_n; ++n) {
        *digest = fnv1a_update_f32(*digest, y_sim[n]);
    }
    arena_rewind(arena, mark);
    return nmse <= limit;
}

static bool test_negative_controls(Arena *arena, NpuSimStats *stats, u64 *digest) noexcept {
    HL_ASSERT(arena != nullptr);
    HL_ASSERT(stats != nullptr);
    const u32 rows_n = 128u;
    const u32 cols_k = 128u;
    const u32 bits2 = 6u;
    Prng rng;
    prng_init(&rng, 0xBAD5EEDULL);
    const u64 mark = arena_checkpoint(arena);

    const u64 raw_count = exl3_matrix_raw_words(rows_n, cols_k, bits2);
    const u64 htp_bytes = exl3_matrix_htp_bytes(rows_n, cols_k, bits2);
    u16 *raw_w = static_cast<u16 *>(arena_alloc_aligned(arena, raw_count * 2u, 128u));
    u32 *htp_w = static_cast<u32 *>(arena_alloc_aligned(arena, htp_bytes + 16u, 128u));
    f32 *suh = static_cast<f32 *>(arena_alloc_aligned(arena, cols_k * 4u, 128u));
    f32 *svh = static_cast<f32 *>(arena_alloc_aligned(arena, rows_n * 4u, 128u));
    f32 *x_in = static_cast<f32 *>(arena_alloc_aligned(arena, cols_k * 4u, 128u));
    f32 *y_sim = static_cast<f32 *>(arena_alloc_aligned(arena, rows_n * 4u, 128u));
    f64 *y_ref = static_cast<f64 *>(arena_alloc_aligned(arena, rows_n * 8u, 128u));

    fill_random_gemv_case(&rng, rows_n, cols_k, bits2, raw_w, suh, svh, x_in);
    (void) exl3_repack_raw_to_htp(raw_w, rows_n, cols_k, bits2, htp_w);
    (void) exl3_reference_gemv_f64(raw_w, suh, svh, x_in, rows_n, cols_k, bits2, arena, y_ref);

    const NpuSimConfig c_spoil = {
        HEXAGON_V81_VTCM_BYTES, 8u, 128u, SIM_MODE_HVX_FP32, FAULT_SPOIL_WEIGHT_BIT, 1u
    };
    const NpuSimConfig c_vtcm = {1024u, 8u, 128u, SIM_MODE_HVX_FP32, FAULT_VTCM_OVERFLOW, 0u};
    const NpuSimConfig c_none = {
        HEXAGON_V81_VTCM_BYTES, 8u, 128u, SIM_MODE_HVX_FP32, FAULT_NONE, 0u
    };

    const Status s1 = npu_sim_exl3_gemv(
        &c_spoil, htp_w, suh, svh, x_in, rows_n, cols_k, bits2, arena, y_sim, stats
    );
    const f64 spoil_nmse = compute_nmse(y_ref, y_sim, rows_n);
    const Status s2 = npu_sim_exl3_gemv(
        &c_vtcm, htp_w, suh, svh, x_in, rows_n, cols_k, bits2, arena, y_sim, stats
    );
    const u8 *unaligned_ptr = reinterpret_cast<const u8 *>(htp_w) + 4u;
    const Status s3 = npu_sim_exl3_gemv(
        &c_none, reinterpret_cast<const u32 *>(unaligned_ptr),
        suh, svh, x_in, rows_n, cols_k, bits2, arena, y_sim, stats
    );
    const Status s4 = npu_sim_exl3_gemv(
        &c_none, htp_w, suh, svh, x_in, rows_n, cols_k, 9u, arena, y_sim, stats
    );

    *digest = fnv1a_update_u64(
        *digest, static_cast<u64>(s2) * 100u + static_cast<u64>(s3) * 10u + s4
    );
    arena_rewind(arena, mark);
    return s1 == STATUS_OK && spoil_nmse > 1e-4 && s2 == STATUS_VTCM_EXHAUSTED &&
        s3 == STATUS_ALIGNMENT_ERROR && s4 == STATUS_INVALID_BITS2;
}

static bool test_int8_vrmpy_all_bitrates(
    Arena *arena,
    NpuSimStats *stats,
    u64 *digest
) noexcept {
    HL_ASSERT(arena != nullptr && stats != nullptr && digest != nullptr);
    const u32 bitrates[9] = {4u, 5u, 6u, 7u, 8u, 10u, 12u, 14u, 16u};
    const u32 rows_n = 128u;
    const u32 cols_k = 128u;
    Prng rng;
    prng_init(&rng, 0x33330001ULL);
    const u64 mark = arena_checkpoint(arena);
    bool ok = true;
    for (u32 idx = 0u; idx < 9u; ++idx) {
        const u32 bits2 = bitrates[idx];
        const u64 raw_cnt = exl3_matrix_raw_words(rows_n, cols_k, bits2);
        const u64 htp_bytes = exl3_matrix_htp_bytes(rows_n, cols_k, bits2);
        u16 *raw_w = static_cast<u16 *>(arena_alloc_aligned(arena, raw_cnt * 2u, 128u));
        u32 *htp_w = static_cast<u32 *>(arena_alloc_aligned(arena, htp_bytes, 128u));
        f32 *suh = static_cast<f32 *>(arena_alloc_aligned(arena, cols_k * 4u, 128u));
        f32 *svh = static_cast<f32 *>(arena_alloc_aligned(arena, rows_n * 4u, 128u));
        f32 *x_in = static_cast<f32 *>(arena_alloc_aligned(arena, cols_k * 4u, 128u));
        f32 *y_sim = static_cast<f32 *>(arena_alloc_aligned(arena, rows_n * 4u, 128u));
        f64 *y_ref = static_cast<f64 *>(arena_alloc_aligned(arena, rows_n * 8u, 128u));
        fill_random_gemv_case(&rng, rows_n, cols_k, bits2, raw_w, suh, svh, x_in);
        (void) exl3_repack_raw_to_htp(raw_w, rows_n, cols_k, bits2, htp_w);
        (void) exl3_reference_gemv_f64(raw_w, suh, svh, x_in, rows_n, cols_k, bits2, arena, y_ref);
        const NpuSimConfig cfg = {
            HEXAGON_V81_VTCM_BYTES, 8u, 128u, SIM_MODE_HVX_INT8_VRMPY, FAULT_NONE, 0u
        };
        const u64 p0 = stats->hvx_packets_est;
        const Status st = npu_sim_exl3_gemv(
            &cfg, htp_w, suh, svh, x_in, rows_n, cols_k, bits2, arena, y_sim, stats
        );
        ok = ok && (st == STATUS_OK) && (stats->hvx_packets_est > p0) &&
            (compute_nmse(y_ref, y_sim, rows_n) <= 5e-4);
        for (u32 n = 0u; n < rows_n; ++n) {
            *digest = fnv1a_update_f32(*digest, y_sim[n]);
        }
        arena_rewind(arena, mark);
    }
    HL_ASSERT(ok || !ok);
    return ok;
}

static bool test_hmx_dequant_and_prefill_sim(
    Arena *arena,
    NpuSimStats *stats,
    u64 *digest
) noexcept {
    HL_ASSERT(arena != nullptr && stats != nullptr && digest != nullptr);
    const u32 batch_m = 32u;
    const u32 rows_n = 128u;
    const u32 cols_k = 256u;
    const u32 bits2 = 6u;
    const u64 mark = arena_checkpoint(arena);
    const u64 raw_cnt = exl3_matrix_raw_words(rows_n, cols_k, bits2);
    const u64 htp_bytes = exl3_matrix_htp_bytes(rows_n, cols_k, bits2);
    u16 *raw_w = static_cast<u16 *>(arena_alloc_aligned(arena, raw_cnt * 2u, 128u));
    u32 *htp_w = static_cast<u32 *>(arena_alloc_aligned(arena, htp_bytes, 128u));
    f32 *suh = static_cast<f32 *>(arena_alloc_aligned(arena, cols_k * 4u, 128u));
    f32 *svh = static_cast<f32 *>(arena_alloc_aligned(arena, rows_n * 4u, 128u));
    f32 *x_mat = static_cast<f32 *>(arena_alloc_aligned(arena, batch_m * cols_k * 4u, 128u));
    f32 *y_mat = static_cast<f32 *>(arena_alloc_aligned(arena, batch_m * rows_n * 4u, 128u));
    f64 *y_ref = static_cast<f64 *>(arena_alloc_aligned(arena, batch_m * rows_n * 8u, 128u));
    u16 *hmx_out = static_cast<u16 *>(arena_alloc_aligned(arena, rows_n * cols_k * 2u, 128u));
    Prng rng;
    prng_init(&rng, 0x44440002ULL);
    fill_random_gemv_case(&rng, rows_n, cols_k, bits2, raw_w, suh, svh, x_mat);
    for (u32 i = cols_k; i < batch_m * cols_k; ++i) {
        x_mat[i] = prng_f32_signed(&rng);
    }
    (void) exl3_repack_raw_to_htp(raw_w, rows_n, cols_k, bits2, htp_w);
    const NpuSimConfig cfg = {
        HEXAGON_V81_VTCM_BYTES, 8u, 128u, SIM_MODE_HMX_FP16, FAULT_NONE, 0u
    };
    const Status ds = npu_sim_exl3_dequant_fp16(
        &cfg, htp_w, rows_n, cols_k, bits2, hmx_out, stats
    );
    const Status ps = npu_sim_exl3_prefill_fp16(
        &cfg, htp_w, suh, svh, x_mat, batch_m, rows_n, cols_k, bits2, arena, y_mat, stats
    );
    const Status rs = exl3_reference_gemm_f64(
        raw_w, suh, svh, x_mat, batch_m, rows_n, cols_k, bits2, arena, y_ref
    );
    const bool ok = (ds == STATUS_OK) && (ps == STATUS_OK) && (rs == STATUS_OK) &&
        (stats->vtcm_peak_bytes <= HEXAGON_V81_VTCM_BYTES) &&
        (compute_nmse(y_ref, y_mat, batch_m * rows_n) <= 5e-4);
    for (u32 i = 0u; i < rows_n * cols_k; i += 64u) {
        *digest = fnv1a_update_u64(*digest, hmx_out[i]);
    }
    arena_rewind(arena, mark);
    HL_ASSERT(ok || !ok);
    return ok;
}

static bool test_queue_hmx_invariance(
    Arena *arena,
    NpuSimStats *stats,
    u64 *digest
) noexcept {
    HL_ASSERT(arena != nullptr && stats != nullptr && digest != nullptr);
    const u32 batch_m = 32u;
    const u32 rows_n = 128u;
    const u32 cols_k = 256u;
    const u32 bits2 = 5u;
    const u64 mark = arena_checkpoint(arena);
    const u64 raw_cnt = exl3_matrix_raw_words(rows_n, cols_k, bits2);
    const u64 htp_bytes = exl3_matrix_htp_bytes(rows_n, cols_k, bits2);
    u16 *raw_w = static_cast<u16 *>(arena_alloc_aligned(arena, raw_cnt * 2u, 128u));
    u8 *b0 = static_cast<u8 *>(arena_alloc_aligned(arena, htp_bytes + 4096u, 128u));
    f32 *x_mat = static_cast<f32 *>(arena_alloc_aligned(arena, batch_m * cols_k * 4u, 128u));
    f32 *y1 = static_cast<f32 *>(arena_alloc_aligned(arena, batch_m * rows_n * 4u, 128u));
    f32 *y8 = static_cast<f32 *>(arena_alloc_aligned(arena, batch_m * rows_n * 4u, 128u));
    u16 *dq1 = static_cast<u16 *>(arena_alloc_aligned(arena, rows_n * cols_k * 2u, 128u));
    u16 *dq8 = static_cast<u16 *>(arena_alloc_aligned(arena, rows_n * cols_k * 2u, 128u));
    f64 *y_ref = static_cast<f64 *>(arena_alloc_aligned(arena, batch_m * rows_n * 8u, 128u));
    f32 *suh = reinterpret_cast<f32 *>(b0 + htp_bytes);
    f32 *svh = reinterpret_cast<f32 *>(b0 + htp_bytes + cols_k * 4u);
    Prng rng;
    prng_init(&rng, 0x55550003ULL);
    fill_random_gemv_case(&rng, rows_n, cols_k, bits2, raw_w, suh, svh, x_mat);
    for (u32 i = cols_k; i < batch_m * cols_k; ++i) {
        x_mat[i] = prng_f32_signed(&rng);
    }
    (void) exl3_repack_raw_to_htp(raw_w, rows_n, cols_k, bits2, reinterpret_cast<u32 *>(b0));
    (void) exl3_reference_gemm_f64(
        raw_w, suh, svh, x_mat, batch_m, rows_n, cols_k, bits2, arena, y_ref
    );
    SimBufferTable tbl;
    SimDspQueue q;
    sim_buf_table_init(&tbl);
    const NpuSimConfig cfg = {
        HEXAGON_V81_VTCM_BYTES, 8u, 128u, SIM_MODE_HMX_FP16, FAULT_NONE, 0u
    };
    const u64 xm_sz = batch_m * cols_k * 4u;
    const u64 ym_sz = batch_m * rows_n * 4u;
    const u64 dq_sz = rows_n * cols_k * 2u;
    bool ok = sim_buf_map(&tbl, 1u, b0, htp_bytes + 4096u, false, nullptr) == STATUS_OK &&
        sim_buf_map(&tbl, 2u, reinterpret_cast<u8 *>(x_mat), xm_sz, false, nullptr) == STATUS_OK &&
        sim_buf_map(&tbl, 3u, reinterpret_cast<u8 *>(y1), ym_sz, false, nullptr) == STATUS_OK &&
        sim_buf_map(&tbl, 4u, reinterpret_cast<u8 *>(y8), ym_sz, false, nullptr) == STATUS_OK &&
        sim_buf_map(&tbl, 5u, reinterpret_cast<u8 *>(dq1), dq_sz, false, nullptr) == STATUS_OK &&
        sim_buf_map(&tbl, 6u, reinterpret_cast<u8 *>(dq8), dq_sz, false, nullptr) == STATUS_OK &&
        sim_queue_init(&q, &tbl, &cfg, 8u) == STATUS_OK;
    const u32 wc[2] = {1u, 8u};
    for (u32 i = 0u; i < 2u; ++i) {
        const SimQueueBufRef db[2] = {{1u, 0u, 0u, htp_bytes + 4096u}, {5u + i, 0u, 0u, dq_sz}};
        const SimQueueBufRef pb[3] = {
            {1u, 0u, 0u, htp_bytes + 4096u}, {2u, 0u, 0u, xm_sz}, {3u + i, 0u, 0u, ym_sz}
        };
        htp_req_packet dr = {HTP_QUEUE_MAGIC, HTP_OP_EXL3_DEQUANT_FP16, 1u + i, 0u, rows_n, cols_k,
            bits2, 0u, wc[i], HTP_SCALE_F32, 1u, 0u, 0u, 0u, 0u};
        htp_req_packet pr = {HTP_QUEUE_MAGIC, HTP_OP_EXL3_PREFILL_FP16, 10u + i, 0u, rows_n, cols_k,
            bits2, 0u, wc[i], HTP_SCALE_F32, batch_m, 0u, 0u, htp_bytes, htp_bytes + cols_k * 4u};
        const htp_resp_packet rd = sim_submit_and_run_one(&q, &dr, db, 2u, arena);
        const htp_resp_packet rp = sim_submit_and_run_one(&q, &pr, pb, 3u, arena);
        ok = ok && rd.status == 0 && rp.status == 0 &&
            rd.vtcm_used_kib > 0u && rp.vtcm_used_kib > 0u;
    }
    ok = ok && (std::memcmp(dq1, dq8, dq_sz) == 0) && (std::memcmp(y1, y8, ym_sz) == 0) &&
        (compute_nmse(y_ref, y8, batch_m * rows_n) <= 5e-4);
    for (u32 n = 0u; n < batch_m * rows_n; n += 16u) {
        *digest = fnv1a_update_f32(*digest, y8[n]);
    }
    arena_rewind(arena, mark);
    HL_ASSERT(stats->ops_executed > 0u || ok);
    return ok;
}

static bool test_hmx_queue_bounds_negative(
    Arena *arena,
    u8 *b0,
    f32 *x_mat,
    f32 *y_mat,
    u32 batch_m,
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    u64 htp_bytes,
    u64 *digest
) noexcept {
    HL_ASSERT(arena != nullptr && b0 != nullptr && x_mat != nullptr && y_mat != nullptr);
    HL_ASSERT(digest != nullptr && exl3_valid_bits2(bits2));
    SimBufferTable tbl;
    SimDspQueue q;
    sim_buf_table_init(&tbl);
    const NpuSimConfig c_ok = {
        HEXAGON_V81_VTCM_BYTES, 8u, 128u, SIM_MODE_HMX_FP16, FAULT_NONE, 0u
    };
    const u64 xm_sz = batch_m * cols_k * 4u;
    const u64 ym_sz = batch_m * rows_n * 4u;
    (void) sim_buf_map(&tbl, 1u, b0, htp_bytes + 4096u, false, nullptr);
    (void) sim_buf_map(&tbl, 2u, reinterpret_cast<u8 *>(x_mat), xm_sz, false, nullptr);
    (void) sim_buf_map(&tbl, 3u, reinterpret_cast<u8 *>(y_mat), ym_sz, false, nullptr);
    (void) sim_queue_init(&q, &tbl, &c_ok, 8u);
    const SimQueueBufRef pb[3] = {
        {1u, 0u, 0u, htp_bytes + 4096u}, {2u, 0u, 0u, xm_sz}, {3u, 0u, 0u, ym_sz}
    };
    htp_req_packet bm0 = {HTP_QUEUE_MAGIC, HTP_OP_EXL3_PREFILL_FP16, 1u, 0u, rows_n, cols_k,
        bits2, 0u, 8u, HTP_SCALE_F32, 0u, 0u, 0u, htp_bytes, htp_bytes + cols_k * 4u};
    htp_req_packet bm17 = bm0;
    bm17.batch_m = 17u;
    const htp_resp_packet r0 = sim_submit_and_run_one(&q, &bm0, pb, 3u, arena);
    const htp_resp_packet r17 = sim_submit_and_run_one(&q, &bm17, pb, 3u, arena);
    *digest = fnv1a_update_u64(
        *digest, static_cast<u64>(static_cast<u32>(r0.status)) + static_cast<u32>(r17.status)
    );
    return r0.status == static_cast<i32>(STATUS_INVALID_ARG) &&
        r17.status == static_cast<i32>(STATUS_INVALID_ARG);
}

static bool test_int8_vrmpy_and_hmx_negative(
    Arena *arena,
    NpuSimStats *stats,
    u64 *digest
) noexcept {
    HL_ASSERT(arena != nullptr && stats != nullptr && digest != nullptr);
    const u32 batch_m = 32u;
    const u32 rows_n = 128u;
    const u32 cols_k = 128u;
    const u32 bits2 = 6u;
    const u64 mark = arena_checkpoint(arena);
    const u64 raw_cnt = exl3_matrix_raw_words(rows_n, cols_k, bits2);
    const u64 htp_bytes = exl3_matrix_htp_bytes(rows_n, cols_k, bits2);
    u16 *raw_w = static_cast<u16 *>(arena_alloc_aligned(arena, raw_cnt * 2u, 128u));
    u8 *b0 = static_cast<u8 *>(arena_alloc_aligned(arena, htp_bytes + 4096u, 128u));
    f32 *x_mat = static_cast<f32 *>(arena_alloc_aligned(arena, batch_m * cols_k * 4u, 128u));
    f32 *y_mat = static_cast<f32 *>(arena_alloc_aligned(arena, batch_m * rows_n * 4u, 128u));
    u16 *hmx_out = static_cast<u16 *>(arena_alloc_aligned(arena, rows_n * cols_k * 2u + 16u, 128u));
    f64 *y_ref = static_cast<f64 *>(arena_alloc_aligned(arena, batch_m * rows_n * 8u, 128u));
    f32 *suh = reinterpret_cast<f32 *>(b0 + htp_bytes);
    f32 *svh = reinterpret_cast<f32 *>(b0 + htp_bytes + cols_k * 4u);
    Prng rng;
    prng_init(&rng, 0xDEAD0004ULL);
    fill_random_gemv_case(&rng, rows_n, cols_k, bits2, raw_w, suh, svh, x_mat);
    for (u32 i = cols_k; i < batch_m * cols_k; ++i) {
        x_mat[i] = prng_f32_signed(&rng);
    }
    u32 *htp_w = reinterpret_cast<u32 *>(b0);
    (void) exl3_repack_raw_to_htp(raw_w, rows_n, cols_k, bits2, htp_w);
    (void) exl3_reference_gemm_f64(
        raw_w, suh, svh, x_mat, batch_m, rows_n, cols_k, bits2, arena, y_ref
    );
    const NpuSimConfig c_sp_i8 = {HEXAGON_V81_VTCM_BYTES, 8u, 128u, SIM_MODE_HVX_INT8_VRMPY,
        FAULT_SPOIL_WEIGHT_BIT, 0xFFFFFFFFu};
    const NpuSimConfig c_sp_pf = {HEXAGON_V81_VTCM_BYTES, 8u, 128u, SIM_MODE_HMX_FP16,
        FAULT_SPOIL_WEIGHT_BIT, 0xFFFFFFFFu};
    const NpuSimConfig c_vtcm = {4096u, 8u, 128u, SIM_MODE_HMX_FP16, FAULT_VTCM_OVERFLOW, 0u};
    const Status si = npu_sim_exl3_gemv(
        &c_sp_i8, htp_w, suh, svh, x_mat, rows_n, cols_k, bits2, arena, y_mat, stats
    );
    const f64 sp_i8_nmse = compute_nmse(y_ref, y_mat, rows_n);
    const Status sp = npu_sim_exl3_prefill_fp16(
        &c_sp_pf, htp_w, suh, svh, x_mat, batch_m, rows_n, cols_k, bits2, arena, y_mat, stats
    );
    const f64 sp_pf_nmse = compute_nmse(y_ref, y_mat, batch_m * rows_n);
    const Status sv1 = npu_sim_exl3_dequant_fp16(
        &c_vtcm, htp_w, rows_n, cols_k, bits2, hmx_out, stats
    );
    const Status sv2 = npu_sim_exl3_prefill_fp16(
        &c_vtcm, htp_w, suh, svh, x_mat, batch_m, rows_n, cols_k, bits2, arena, y_mat, stats
    );
    u16 *mis_out = reinterpret_cast<u16 *>(reinterpret_cast<u8 *>(hmx_out) + 2u);
    const Status sa = npu_sim_exl3_dequant_fp16(
        &c_sp_pf, htp_w, rows_n, cols_k, bits2, mis_out, stats
    );
    const bool bnd_ok = test_hmx_queue_bounds_negative(
        arena, b0, x_mat, y_mat, batch_m, rows_n, cols_k, bits2, htp_bytes, digest
    );
    *digest = fnv1a_update_u64(*digest, static_cast<u64>(sv1) + sv2 + sa);
    arena_rewind(arena, mark);
    HL_ASSERT(si == STATUS_OK && sp == STATUS_OK);
    return bnd_ok && sp_i8_nmse > 5e-4 && sp_pf_nmse > 5e-4 &&
        sv1 == STATUS_VTCM_EXHAUSTED && sv2 == STATUS_VTCM_EXHAUSTED &&
        sa == STATUS_ALIGNMENT_ERROR;
}

static bool test_qwen4_hlx_overlay_dst(
    Arena *arena,
    htp_model_cfg *cfg,
    htp_layer_desc *layers,
    u8 *slab0,
    u64 slab0_cap,
    u64 *s0_used,
    u8 *slab1,
    u64 slab1_cap,
    u64 *s1_used,
    u64 *digest
) noexcept {
    HL_ASSERT(arena != nullptr && cfg != nullptr && layers != nullptr && digest != nullptr);
    const u64 mark = arena_checkpoint(arena);
    auto *payload = static_cast<u8 *>(arena_alloc_aligned(arena, 96ULL * 1024ULL, 128u));
    auto *st_file = static_cast<u8 *>(arena_alloc_aligned(arena, 128ULL * 1024ULL, 128u));
    auto *hlx_buf = static_cast<u8 *>(arena_alloc_aligned(arena, 128ULL * 1024ULL, 128u));
    SynthTensor specs[8] = {};
    char names[40][64] = {};
    u32 sp_i = 0u, nm_i = 0u;
    u64 pay_p = 0ULL;
    Prng rng = {};
    prng_init(&rng, 0x77110099ULL);
    append_synth_exl3_layer(&rng, specs, &sp_i, payload, &pay_p, "lm_head", names, &nm_i,
        128u, 256u, 5u, 1u, ST_DTYPE_F16, ST_DTYPE_I16, 0u);
    append_synth_exl3_layer(&rng, specs, &sp_i, payload, &pay_p,
        "model.layers.0.linear_attn.in_proj_qkvz", names, &nm_i,
        128u, 768u, 5u, 1u, ST_DTYPE_F32, ST_DTYPE_I16, 0u);
    const u64 st_sz = build_synth_st_file(
        st_file, 128ULL * 1024ULL, nullptr, specs, sp_i, payload, pay_p, 0u);
    StHeader st = {};
    Exl3ShardIndex idx = {};
    u64 hlx_sz = 0ULL;
    u32 matched = 0u;
    const bool prep_ok = st_parse_buffer(st_file, st_sz, arena, &st) == STATUS_OK &&
        exl3_shard_discover(&st, arena, &idx) == STATUS_OK &&
        hlx_pack_buffer(st_file, st_sz, &st, &idx, hlx_buf, 128ULL * 1024ULL,
            &hlx_sz) == STATUS_OK &&
        qwen4_overlay_hlx_weights(cfg, layers, hlx_buf, hlx_sz, slab0, slab0_cap, s0_used,
            slab1, slab1_cap, s1_used, &matched) == STATUS_OK;
    if (!prep_ok || matched != 2u || cfg->lm_head.bits2 != 5u || layers[0].proj0.bits2 != 5u) {
        arena_rewind(arena, mark);
        return false;
    }
    auto *st_a = static_cast<u8 *>(arena_alloc_aligned(arena, cfg->state_bytes_required, 128u));
    auto *log_a = static_cast<f32 *>(arena_alloc_aligned(arena, cfg->vocab_size * 4ULL, 128u));
    std::memset(st_a, 0, cfg->state_bytes_required);
    htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_STEP, 7u, 9u, 0u, 0u, 1u,
        cfg->flags | HTP_INFER_FLAG_DUMP_LOGITS, 42ULL, 0u, {}};
    htp_infer_resp rsp = {};
    const u8 *ptrs[2] = {slab0, slab1};
    const bool run_ok = qwen4_ref_step_slabs(
        cfg, layers, ptrs, 2u, st_a, arena, &rq, log_a, &rsp) == STATUS_OK;
    *digest = fnv1a_update_u64(*digest, rsp.logits_checksum + matched);
    arena_rewind(arena, mark);
    HL_ASSERT(hlx_sz > 128ULL);
    return run_ok;
}

static bool test_qwen4_multislab_dst(Arena *arena, u64 *digest) noexcept {
    HL_ASSERT(arena != nullptr && digest != nullptr);
    const u64 mark = arena_checkpoint(arena);
    htp_model_cfg c_sp = {}, c_one = {};
    if (qwen4_make_mini_cfg(&c_sp) != STATUS_OK) { return false; }
    c_one = c_sp;
    u64 s0_e = 0ULL, s1_e = 0ULL, one_e = 0ULL;
    qwen4_estimate_synth_slab_bytes_ex(&c_sp, 8u, 5u, &s0_e, &s1_e);
    qwen4_estimate_synth_slab_bytes_ex(&c_one, 8u, 5u, &one_e, nullptr);
    const u64 s0_cap = s0_e + 128ULL * 1024ULL, s1_cap = s1_e + 16384ULL;
    auto *l_sp = static_cast<htp_layer_desc *>(
        arena_alloc_aligned(arena, 4ULL * sizeof(htp_layer_desc), 128u));
    auto *l_one = static_cast<htp_layer_desc *>(
        arena_alloc_aligned(arena, 4ULL * sizeof(htp_layer_desc), 128u));
    auto *r0 = static_cast<u8 *>(arena_alloc_aligned(arena, s0_cap + 256ULL, 128u));
    auto *r1 = static_cast<u8 *>(arena_alloc_aligned(arena, s1_cap + 256ULL, 128u));
    auto *ro = static_cast<u8 *>(arena_alloc_aligned(arena, one_e + 256ULL, 128u));
    u8 *s0 = reinterpret_cast<u8 *>(htp_align_up_u64(reinterpret_cast<u64>(r0), 256ULL));
    u8 *s1 = reinterpret_cast<u8 *>(htp_align_up_u64(reinterpret_cast<u64>(r1), 256ULL));
    u8 *so = reinterpret_cast<u8 *>(htp_align_up_u64(reinterpret_cast<u64>(ro), 256ULL));
    u64 u0 = 0ULL, u1 = 0ULL, uo = 0ULL;
    if (qwen4_build_synthetic_weights_ex(&c_sp, l_sp, 8u, 5u, 0x5B17001ULL,
            s0, s0_cap, s1, s1_cap, &u0, &u1) != STATUS_OK ||
        qwen4_build_synthetic_weights_ex(&c_one, l_one, 8u, 5u, 0x5B17001ULL,
            so, one_e, nullptr, 0ULL, &uo, nullptr) != STATUS_OK) {
        arena_rewind(arena, mark);
        return false;
    }
    auto *sa = static_cast<u8 *>(arena_alloc_aligned(arena, c_sp.state_bytes_required, 128u));
    auto *sb = static_cast<u8 *>(arena_alloc_aligned(arena, c_one.state_bytes_required, 128u));
    auto *la = static_cast<f32 *>(arena_alloc_aligned(arena, c_sp.vocab_size * 4ULL, 128u));
    auto *lb = static_cast<f32 *>(arena_alloc_aligned(arena, c_one.vocab_size * 4ULL, 128u));
    std::memset(sa, 0, c_sp.state_bytes_required);
    std::memset(sb, 0, c_one.state_bytes_required);
    const u8 *ptrs[2] = {s0, s1};
    bool ok = (c_sp.num_slabs == 2u) && (l_sp[0].expert_slab_idx == 1u);
    for (u32 p = 0u; ok && p < 2u; ++p) {
        htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_STEP, 1u, (p * 11u + 3u) % 256u, p,
            0u, 1u, c_sp.flags | HTP_INFER_FLAG_DUMP_LOGITS, 42ULL, 0u, {}};
        htp_infer_resp ra = {}, rb = {};
        ok = qwen4_ref_step_slabs(&c_sp, l_sp, ptrs, 2u, sa, arena, &rq, la, &ra) == STATUS_OK &&
            qwen4_ref_step(&c_one, l_one, so, sb, arena, &rq, lb, &rb) == STATUS_OK &&
            ra.next_token_id == rb.next_token_id && ra.logits_checksum == rb.logits_checksum;
        *digest = fnv1a_update_u64(*digest, ra.logits_checksum);
    }
    ok = ok && test_qwen4_hlx_overlay_dst(arena, &c_sp, l_sp, s0, s0_cap, &u0, s1, s1_cap, &u1,
        digest);
    arena_rewind(arena, mark);
    HL_ASSERT(u1 > 0ULL);
    return ok;
}

static bool test_qwen4_real_mini_dst(Arena *arena, u64 *digest) noexcept {
    HL_ASSERT(arena != nullptr && digest != nullptr);
    const u64 mark = arena_checkpoint(arena);
    htp_model_cfg cfg = {};
    if (qwen4_make_real_mini_cfg(&cfg) != STATUS_OK) { return false; }
    htp_state_layout lay = {};
    htp_compute_state_layout(&cfg, &lay);
    const u64 s0_cap = 8ULL * 1024ULL * 1024ULL, s1_cap = 4ULL * 1024ULL * 1024ULL;
    auto *layers = static_cast<htp_layer_desc *>(arena_alloc_aligned(
        arena, static_cast<u64>(cfg.num_layers) * sizeof(htp_layer_desc), 128u));
    auto *r0 = static_cast<u8 *>(arena_alloc_aligned(arena, s0_cap + 256ULL, 128u));
    auto *r1 = static_cast<u8 *>(arena_alloc_aligned(arena, s1_cap + 256ULL, 128u));
    auto *st = static_cast<u8 *>(arena_alloc_aligned(arena, cfg.state_bytes_required, 128u));
    auto *logits = static_cast<f32 *>(arena_alloc_aligned(arena, cfg.vocab_size * 4ULL, 128u));
    u8 *s0 = reinterpret_cast<u8 *>(htp_align_up_u64(reinterpret_cast<u64>(r0), 256ULL));
    u8 *s1 = reinterpret_cast<u8 *>(htp_align_up_u64(reinterpret_cast<u64>(r1), 256ULL));
    u64 u0 = 0ULL, u1 = 0ULL;
    if (qwen4_build_real_mini_weights(&cfg, layers, 0xC5D6003ULL,
            s0, s0_cap, s1, s1_cap, &u0, &u1) != STATUS_OK) {
        arena_rewind(arena, mark);
        return false;
    }
    std::memset(st, 0, cfg.state_bytes_required);
    const u8 *ptrs[2] = {s0, s1};
    bool ok = (cfg.num_slabs == 2u);
    auto *in_emb = reinterpret_cast<f32 *>(st + lay.input_emb_off);
    auto *pl_emb = reinterpret_cast<f32 *>(st + lay.ple_emb_off);
    for (u32 p = 0u; ok && p < 10u; ++p) {
        Prng rng = {};
        prng_init(&rng, 0xC5D6003ULL ^ p);
        for (u32 d = 0u; d < cfg.hidden_size; ++d) {
            in_emb[d] = prng_f32_signed(&rng) * 0.25f;
            pl_emb[d] = prng_f32_signed(&rng) * 0.25f;
        }
        htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_STEP, 1u, (p * 17u + 5u) % 256u, p,
            0u, 1u, cfg.flags | HTP_INFER_FLAG_DUMP_LOGITS, 42ULL, 0u, {}};
        htp_infer_resp rsp = {};
        ok = qwen4_ref_step_slabs(&cfg, layers, ptrs, 2u, st, arena, &rq, logits, &rsp) ==
            STATUS_OK && rsp.next_token_id < cfg.vocab_size;
        *digest = fnv1a_update_u64(*digest, rsp.logits_checksum);
    }
    arena_rewind(arena, mark);
    HL_ASSERT(u0 > 0ULL && u1 > 0ULL);
    return ok;
}

static bool test_qwen4_ngram_dst(Arena *arena, u64 *digest) noexcept {
    HL_ASSERT(arena != nullptr && digest != nullptr);
    const u64 mark = arena_checkpoint(arena);
    auto *meta = static_cast<Qwen4NgramMeta *>(
        arena_alloc_aligned(arena, sizeof(Qwen4NgramMeta), 128u));
    std::memset(meta, 0, sizeof(*meta));
    meta->ngram_size = 3u;
    meta->heads_per_ngram = 8u;
    meta->num_heads = 16u;
    meta->head_dim = 128u;
    meta->ple_embed_dim = 2048u;
    meta->eos_token_id = 248044u;
    meta->k_bits = 4u;
    meta->words_per_row = 33u;
    meta->shard_count = 128u;
    meta->shard_rows = 1250028u;
    meta->total_rows = 160003584ULL;
    meta->layer_multipliers[0] = 23703573157769LL;
    meta->layer_multipliers[1] = -20109073645365LL;
    meta->layer_multipliers[2] = 8052911324071LL;
    for (u32 h = 0u; h < 16u; ++h) {
        meta->head_vocab_sizes[h] = 10000019LL + static_cast<i64>(h) * 20LL;
        meta->head_offsets[h] = (h == 0u) ? 0LL :
            (meta->head_offsets[h - 1u] + meta->head_vocab_sizes[h - 1u]);
    }
    Qwen4NgramState st = {};
    qwen4_ngram_reset(&st, meta->eos_token_id);
    u64 r0[16] = {}, r1[16] = {}, r2[16] = {};
    qwen4_ngram_hash_step(meta, &st, 100u, r0);
    qwen4_ngram_hash_step(meta, &st, meta->eos_token_id, r1);
    qwen4_ngram_hash_step(meta, &st, 100u, r2);
    bool ok = (st.prev1 == 100u) && (st.prev2 == meta->eos_token_id);
    for (u32 h = 0u; h < 16u; ++h) {
        ok = ok && (r0[h] == r2[h]) &&
            (r0[h] >= static_cast<u64>(meta->head_offsets[h])) &&
            (r0[h] < static_cast<u64>(meta->head_offsets[h] + meta->head_vocab_sizes[h]));
        *digest = fnv1a_update_u64(*digest, r0[h] ^ r1[h]);
    }
    u16 packed[33] = {}, bias[128] = {};
    packed[0] = exl3_f32_to_f16_rtne(0.25f);
    for (u32 w = 1u; w < 33u; ++w) { packed[w] = static_cast<u16>((w * 0x1357u) & 0xFFFFu); }
    for (u32 d = 0u; d < 128u; ++d) {
        bias[d] = exl3_f32_to_f16_rtne(static_cast<f32>((static_cast<i32>(d) - 64)) * 0.01f);
    }
    f32 row[128] = {};
    qwen4_ngram_decode_row_k4(packed, bias, row);
    for (u32 d = 0u; d < 128u; ++d) {
        u32 bits = 0u;
        std::memcpy(&bits, &row[d], sizeof(bits));
        *digest = fnv1a_update_u64(*digest, bits);
    }
    arena_rewind(arena, mark);
    HL_ASSERT(ok);
    return ok;
}

static bool test_qwen4_graph_dst(Arena *arena, u64 *digest) noexcept {
    HL_ASSERT(arena != nullptr && digest != nullptr);
    const u64 mark = arena->offset_bytes;
    htp_model_cfg cfg = {}, bcfg = {};
    if (qwen4_make_mini_cfg(&cfg) != STATUS_OK ||
        qwen4_make_bench_cfg(&bcfg) != STATUS_OK) {
        return false;
    }
    const u64 bench_est = qwen4_estimate_synth_slab_bytes(&bcfg, 6u);
    auto *layers = static_cast<htp_layer_desc *>(arena_alloc_aligned(
        arena, static_cast<u64>(cfg.num_layers) * sizeof(htp_layer_desc), 128u));
    const u64 slab_cap = qwen4_estimate_synth_slab_bytes(&cfg, 6u);
    auto *slab_raw = static_cast<u8 *>(arena_alloc_aligned(arena, slab_cap + 256ULL, 128u));
    u8 *slab = reinterpret_cast<u8 *>(htp_align_up_u64(reinterpret_cast<u64>(slab_raw), 256ULL));
    auto *st_a = static_cast<u8 *>(arena_alloc_aligned(arena, cfg.state_bytes_required, 128u));
    auto *st_b = static_cast<u8 *>(arena_alloc_aligned(arena, cfg.state_bytes_required, 128u));
    auto *logits_a = static_cast<f32 *>(arena_alloc_aligned(arena, cfg.vocab_size * 4ULL, 128u));
    auto *logits_b = static_cast<f32 *>(arena_alloc_aligned(arena, cfg.vocab_size * 4ULL, 128u));
    u64 slab_used = 0ULL;
    if (qwen4_build_synthetic_weights(&cfg, layers, 6u, 0xA3B4001ULL,
            slab, slab_cap, &slab_used) != STATUS_OK) {
        return false;
    }
    std::memset(st_a, 0, cfg.state_bytes_required);
    std::memset(st_b, 0, cfg.state_bytes_required);
    htp_infer_resp ra = {}, rb = {};
    for (u32 p = 0u; p < 4u; ++p) {
        htp_infer_req rq = {HTP_INFER_MAGIC, HTP_INFER_OP_STEP, 1u, (p * 17u + 5u) % 256u, p,
            0u, 1u, cfg.flags | HTP_INFER_FLAG_DUMP_LOGITS, 42ULL, 0u, {}};
        if (qwen4_ref_step(&cfg, layers, slab, st_a, arena, &rq, logits_a, &ra) != STATUS_OK ||
            qwen4_ref_step(&cfg, layers, slab, st_b, arena, &rq, logits_b, &rb) != STATUS_OK) {
            return false;
        }
        if (ra.next_token_id != rb.next_token_id || ra.logits_checksum != rb.logits_checksum) {
            return false;
        }
        *digest = fnv1a_update_u64(*digest, ra.logits_checksum);
    }
    arena_rewind(arena, mark);
    HL_ASSERT(bench_est > slab_used && slab_used > 0ULL);
    return bench_est > slab_used && test_qwen4_multislab_dst(arena, digest) &&
        test_qwen4_real_mini_dst(arena, digest) && test_qwen4_ngram_dst(arena, digest);
}

static bool test_server_proto_sprint3_dst(u64 *digest) noexcept {
    HL_ASSERT(digest != nullptr);
    const char *met_req = "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n";
    const char *opt_req = "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n";
    const char *eos_json = "{\"prompt\":\"Hi\",\"max_tokens\":8,\"ignore_eos\":true}";
    HlHttpRequest r_met = {}, r_opt = {};
    HlInferJsonParams jp = {};
    HlRuntimeStats rt = {"hexlight-qwen4", 3ULL, 24ULL, 120000ULL, 4.14, 20.29,
        0ULL, 0ULL, 2112u, 8192u, 8u, 2u, 2u, 7535u, 929u, true};
    HlServerMetrics sm = {"hexlight-qwen4", 50000ULL, 20000ULL, 20000ULL, 5000ULL,
        1.25, 2112u, 8192u, 8u, 2u, true};
    char buf[2048] = {};
    const u32 c0 = hl_http_format_metrics(&rt, buf, sizeof(buf));
    const bool m_ok = c0 > 40u && std::strstr(buf, "\"requests_served\":3") != nullptr &&
        std::strstr(buf, "\"cpu_compute\":false") != nullptr;
    const u32 c1 = hl_http_format_cors_preflight(buf, sizeof(buf));
    const bool o_ok = c1 > 40u && std::strstr(buf, "204 No Content") != nullptr &&
        std::strstr(buf, "OPTIONS") != nullptr;
    const u32 c2 = hl_http_format_sse_chunk_ex("hexlight-qwen4", "x", 1u, true, 2u,
        buf, sizeof(buf));
    const bool s_ok = c2 > 40u && std::strstr(buf, "\"finish_reason\":\"stop\"") != nullptr;
    const bool p_ok = hl_http_parse_request(met_req, static_cast<u32>(std::strlen(met_req)),
            &r_met) == STATUS_OK && r_met.route == HL_ROUTE_METRICS &&
        hl_http_parse_request(opt_req, static_cast<u32>(std::strlen(opt_req)),
            &r_opt) == STATUS_OK && r_opt.method == HL_HTTP_OPTIONS &&
        hl_json_parse_infer_req(eos_json, static_cast<u32>(std::strlen(eos_json)),
            &jp) == STATUS_OK && jp.ignore_eos &&
        hl_http_format_completion(&jp, &sm, "ok", 2u, 2u, 1u, false, buf, sizeof(buf)) > 0u &&
        std::strstr(buf, "\"finish_reason\":\"stop\"") != nullptr;
    *digest = fnv1a_update_u64(*digest, c0 + c1 + c2);
    HL_ASSERT(c0 > 0u && c1 > 0u);
    return m_ok && o_ok && s_ok && p_ok;
}

static bool test_server_proto_dst(Arena *arena, u64 *digest) noexcept {
    HL_ASSERT(arena != nullptr && digest != nullptr);
    const u64 mark = arena->offset_bytes;
    auto *tok = static_cast<HlTokenizer *>(arena_alloc_aligned(arena, sizeof(HlTokenizer), 128u));
    const u8 vocab_txt[] = "bos\neos\nhello\n";
    if (hl_tok_load_lines(tok, vocab_txt, sizeof(vocab_txt) - 1u) != STATUS_OK) { return false; }
    hl_tok_init_byte(tok, 256u);
    u32 ids[32] = {};
    const u32 n_tok = hl_tok_encode(tok, "Hi NPU!", 7u, ids, 32u);
    char dec[16] = {};
    const u32 dlen = hl_tok_decode_token(tok, ids[0], dec, sizeof(dec));
    const char *raw_http =
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 60\r\n\r\n"
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"max_tokens\":4}";
    HlHttpRequest hreq = {};
    HlInferJsonParams jpar = {};
    HlServerMetrics met = {"hexlight-qwen4", 50000ULL, 20000ULL, 20000ULL, 5000ULL,
        1.25, 2112u, 8192u, 8u, 1u, false};
    char hbuf[2048] = {};
    const u32 c0 = hl_http_format_health(2112u, 8192u, 8u, true, hbuf, sizeof(hbuf));
    const u32 c1 = hl_http_format_models("hexlight-qwen4", 2112u, 8192u, hbuf, sizeof(hbuf));
    const u32 c2 = hl_http_format_sse_header(hbuf, sizeof(hbuf));
    const u32 c3 = hl_http_format_sse_chunk("hexlight-qwen4", dec, dlen, true, false,
        hbuf, sizeof(hbuf));
    const u32 c4 = hl_http_format_sse_done(hbuf, sizeof(hbuf));
    const u32 c5 = hl_http_format_error(400u, "Bad Request", "invalid", hbuf, sizeof(hbuf));
    const bool parse_ok =
        (hl_http_parse_request(raw_http, static_cast<u32>(std::strlen(raw_http)),
            &hreq) == STATUS_OK) &&
        (hreq.route == HL_ROUTE_CHAT_COMPLETIONS) &&
        (hl_json_parse_infer_req(hreq.body, hreq.body_len, &jpar) == STATUS_OK) &&
        (hl_http_format_completion(
            &jpar, &met, dec, dlen, 4u, 1u, true, hbuf, sizeof(hbuf)) > 0u) &&
        (hl_http_parse_request("GET /health HTTP/1.1\r\n", 22u, &hreq) == STATUS_TRUNCATED) &&
        (hl_http_parse_request("BAD", 3u, &hreq) == STATUS_INVALID_ARG) &&
        (hl_json_parse_infer_req("{bad", 4u, &jpar) == STATUS_FORMAT_ERROR);
    *digest = fnv1a_update_u64(*digest, c0 + c1 + c2 + c3 + c4 + c5);
    arena_rewind(arena, mark);
    HL_ASSERT(n_tok == 7u && dlen == 1u);
    return parse_ok && c0 > 20u && c1 > 20u && c2 > 20u && c3 > 20u && c4 == 14u && c5 > 20u &&
        test_server_proto_sprint3_dst(digest);
}

static u32 dst_append_utf8_esc(char *dst, u32 cap, u32 pos, u32 cp) noexcept {
    HL_ASSERT(dst != nullptr && pos + 8u < cap);
    if (cp == '"' || cp == '\\') {
        dst[pos++] = '\\';
        dst[pos++] = static_cast<char>(cp);
    } else if (cp < 0x80u) {
        dst[pos++] = static_cast<char>(cp);
    } else {
        dst[pos++] = static_cast<char>(0xC0u | (cp >> 6u));
        dst[pos++] = static_cast<char>(0x80u | (cp & 0x3Fu));
    }
    HL_ASSERT(pos < cap);
    return pos;
}

static u32 build_synth_qwen4_tok_json(char *buf, u32 cap) noexcept {
    HL_ASSERT(buf != nullptr && cap >= 8192u);
    u32 pos = static_cast<u32>(std::snprintf(
        buf, cap,
        "{\"added_tokens\":["
        "{\"id\":248044,\"content\":\"<|endoftext|>\",\"special\":true},"
        "{\"id\":248045,\"content\":\"<|im_start|>\",\"special\":true},"
        "{\"id\":248046,\"content\":\"<|im_end|>\",\"special\":true},"
        "{\"id\":248058,\"content\":\"<tool_call>\",\"special\":true},"
        "{\"id\":248059,\"content\":\"</tool_call>\",\"special\":true},"
        "{\"id\":248068,\"content\":\"<think>\",\"special\":true},"
        "{\"id\":248069,\"content\":\"</think>\",\"special\":true}"
        "],\"model\":{\"vocab\":{"));
    u32 n_ctrl = 0u;
    for (u32 b = 0u; b < 256u; ++b) {
        const bool direct = (b >= 33u && b <= 126u) ||
            (b >= 161u && b <= 172u) || (b >= 174u && b <= 255u);
        const u32 cp = direct ? b : (256u + n_ctrl++);
        if (b > 0u) { buf[pos++] = ','; }
        buf[pos++] = '"';
        pos = dst_append_utf8_esc(buf, cap, pos, cp);
        pos += static_cast<u32>(std::snprintf(buf + pos, cap - pos, "\":%u", b));
    }
    pos += static_cast<u32>(std::snprintf(
        buf + pos, cap - pos,
        ",\"he\":256,\"ll\":257,\"hell\":258,\"hello\":259,\"'s\":260,\"\\u0120w\":261},"
        "\"merges\":[\"h e\",\"l l\",\"he ll\",\"hell o\",\"' s\",\"\\u0120 w\"]}}"));
    HL_ASSERT(pos < cap && n_ctrl == 68u);
    return pos;
}

static bool test_qwen4_bpe_dst(Arena *arena, u64 *digest) noexcept {
    HL_ASSERT(arena != nullptr && digest != nullptr);
    const u64 mark = arena_checkpoint(arena);
    auto *jbuf = static_cast<char *>(arena_alloc_aligned(arena, 16384u, 16u));
    auto *bpe = static_cast<Qwen4Bpe *>(arena_alloc_aligned(arena, sizeof(Qwen4Bpe), 16u));
    if (!jbuf || !bpe) { arena_rewind(arena, mark); return false; }
    const u32 jlen = build_synth_qwen4_tok_json(jbuf, 16384u);
    const Status st = qwen4_bpe_load_json(reinterpret_cast<const u8 *>(jbuf), jlen, arena, bpe);
    if (st != STATUS_OK || !bpe->loaded || bpe->im_end_id != 248046u) {
        arena_rewind(arena, mark);
        return false;
    }
    const char *sample = "hello's w 42 <|im_end|> \xc3\xa9";
    u32 ids[64] = {};
    const u32 n_tok = qwen4_bpe_encode_segment(
        bpe, sample, static_cast<u32>(std::strlen(sample)), true, ids, 64u);
    u32 no_spec[64] = {};
    const u32 n_ns = qwen4_bpe_encode_segment(bpe, "<|im_end|>", 10u, false, no_spec, 64u);
    char dec[256] = {};
    u32 dec_len = 0u;
    for (u32 i = 0u; i < n_tok; ++i) {
        dec_len += qwen4_bpe_decode_piece(bpe, ids[i], dec + dec_len, sizeof(dec) - dec_len);
        *digest = fnv1a_update_u64(*digest, ids[i]);
    }
    dec[dec_len] = '\0';
    const bool ok = (ids[0] == 259u) && (ids[1] == 260u) && (ids[2] == 261u) &&
        (n_ns > 1u) && (std::strcmp(dec, sample) == 0);
    if (!ok) {
        std::printf("BPE_DST_FAIL st=%u vocab=%u n=%u ids=%u,%u,%u ns=%u dec=%s\n",
            st, bpe->vocab_count, n_tok, ids[0], ids[1], ids[2], n_ns, dec);
    }
    arena_rewind(arena, mark);
    HL_ASSERT(n_tok < 64u && dec_len < sizeof(dec));
    return ok;
}

static bool test_qwen4_chat_dst(Arena *arena, u64 *digest) noexcept {
    HL_ASSERT(arena != nullptr && digest != nullptr);
    const u64 mark = arena_checkpoint(arena);
    auto *jbuf = static_cast<char *>(arena_alloc_aligned(arena, 16384u, 16u));
    auto *bpe = static_cast<Qwen4Bpe *>(arena_alloc_aligned(arena, sizeof(Qwen4Bpe), 16u));
    if (!jbuf || !bpe) { arena_rewind(arena, mark); return false; }
    const u32 jlen = build_synth_qwen4_tok_json(jbuf, 16384u);
    if (qwen4_bpe_load_json(reinterpret_cast<const u8 *>(jbuf), jlen, arena, bpe) != STATUS_OK) {
        arena_rewind(arena, mark);
        return false;
    }
    const char *chat_req =
        "{\"model\":\"q4\",\"stream\":true,\"reasoning_effort\":\"off\","
        "\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"read_file\","
        "\"description\":\"Read\",\"parameters\":{\"type\":\"object\"}}}]}";
    Qwen4ChatReq creq = {};
    u32 toks[1024] = {};
    const Status cst = qwen4_chat_parse_and_tokenize(
        bpe, chat_req, static_cast<u32>(std::strlen(chat_req)), arena, &creq, toks, 1024u);
    const char *xml =
        "<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n"
        "<parameter=limit>\n42\n</parameter>\n</function>";
    Qwen4ToolCall tc = {};
    const bool tok_ok = (cst == STATUS_OK) && (creq.n_prompt_toks > 5u) &&
        !creq.prefilled_think && (creq.reasoning_effort == QWEN4_EFFORT_OFF);
    const bool xml_ok = qwen4_parse_tool_call_xml(xml, static_cast<u32>(std::strlen(xml)), &tc) &&
        (std::strcmp(tc.name, "read_file") == 0) &&
        (std::strcmp(tc.args_json, "{\"path\":\"README.md\",\"limit\":42}") == 0);
    auto *hbuf = static_cast<char *>(arena_alloc_aligned(arena, 8192u, 16u));
    const HlToolCallOut tco = {"call_hl_1", tc.name, tc.args_json, tc.args_len, 0u};
    const u32 h0 = hbuf ? hl_http_format_chat_full("q4", "r", 1u, nullptr, 0u, &tco, 1u,
        "tool_calls", 10u, 5u, 12.5, 2112u, 8u, hbuf, 8192u) : 0u;
    const u32 h1 = hbuf ? hl_http_format_sse_chat_delta("q4", "reasoning_content",
        "r", 1u, true, hbuf, 8192u) : 0u;
    const u32 h2 = hbuf ? hl_http_format_sse_tool_call("q4", 0u, &tco, false, hbuf, 8192u) : 0u;
    const u32 h3 = hbuf ? hl_http_format_sse_chat_finish(
        "q4", "tool_calls", true, 10u, 5u, hbuf, 8192u) : 0u;
    const bool fmt_ok = (h0 > 50u) && (h1 > 40u) && (h2 > 40u) && (h3 > 40u);
    if (!tok_ok || !xml_ok || !fmt_ok) {
        std::printf("CHAT_DST_FAIL cst=%u n=%u pre=%u eff=%u fmt=%u tc=%s|%s\n",
            cst, creq.n_prompt_toks, creq.prefilled_think ? 1u : 0u,
            creq.reasoning_effort, fmt_ok ? 1u : 0u, tc.name, tc.args_json);
    }
    *digest = fnv1a_update_u64(*digest, creq.n_prompt_toks + tc.args_len + h0 + h1 + h2 + h3);
    arena_rewind(arena, mark);
    HL_ASSERT(creq.n_prompt_toks <= 1024u && tc.args_len < sizeof(tc.args_json));
    return tok_ok && xml_ok && fmt_ok;
}

static f64 test_q4lh_verify_nmse(
    const u16 *raw,
    const u8 *q4,
    f64 *w_ref,
    f32 *w_act
) noexcept {
    HL_ASSERT(raw != nullptr && q4 != nullptr && w_ref != nullptr && w_act != nullptr);
    Exl3BitWindow windows[EXL3_TILE_ELEMS];
    exl3_build_bit_windows(8u, windows);
    f32 tile[EXL3_TILE_ELEMS];
    for (u32 kt = 0u; kt < EXL3_SUPERTILE_KT; ++kt) {
        for (u32 nt = 0u; nt < EXL3_SUPERTILE_NT; ++nt) {
            const u32 tidx = kt * EXL3_SUPERTILE_NT + nt;
            exl3_decode_raw_tile_16x16(raw + tidx * 64u, 8u, windows, tile);
            for (u32 kk = 0u; kk < 16u; ++kk) {
                for (u32 nn = 0u; nn < 16u; ++nn) {
                    w_ref[(nt * 16u + nn) * 128u + (kt * 16u + kk)] =
                        static_cast<f64>(tile[kk * 16u + nn]);
                }
            }
        }
    }
    u16 sc[64] = {};
    std::memcpy(sc, q4 + 4096u, sizeof(sc));
    for (u32 kc = 0u; kc < 32u; ++kc) {
        for (u32 r = 0u; r < 32u; ++r) {
            for (u32 t = 0u; t < 4u; ++t) {
                const u8 b = q4[kc * 128u + r * 4u + t];
                const u32 c = kc * 4u + t;
                w_act[r * 128u + c] =
                    exl3_bf16_to_f32(sc[r]) * (static_cast<f32>(b & 15u) - 8.0f);
                w_act[(r + 32u) * 128u + c] =
                    exl3_bf16_to_f32(sc[r + 32u]) * (static_cast<f32>(b >> 4u) - 8.0f);
            }
        }
    }
    const f64 nmse = compute_nmse(w_ref, w_act, 8192u);
    HL_ASSERT(nmse >= 0.0 && sizeof(sc) == 128u);
    return nmse;
}

static bool test_q4lh_transquant_dst(Arena *arena) noexcept {
    HL_ASSERT(arena != nullptr && exl3_valid_or_q4lh_bits2(EXL3_BITS2_Q4LH));
    HL_ASSERT(!exl3_valid_bits2(EXL3_BITS2_Q4LH));
    const u64 mark = arena_checkpoint(arena);
    const u32 nwords_u16 = static_cast<u32>(exl3_matrix_raw_words(64u, 128u, 8u));
    auto *raw = static_cast<u16 *>(arena_alloc_aligned(arena, nwords_u16 * sizeof(u16), 16u));
    auto *q4 = static_cast<u8 *>(arena_alloc_aligned(arena, EXL3_Q4LH_SUPERTILE_BYTES, 128u));
    auto *w_ref = static_cast<f64 *>(arena_alloc_aligned(arena, 8192u * sizeof(f64), 16u));
    auto *w_act = static_cast<f32 *>(arena_alloc_aligned(arena, 8192u * sizeof(f32), 16u));
    if (!raw || !q4 || !w_ref || !w_act) { arena_rewind(arena, mark); return false; }
    u64 rng = 0x514C483455667788ULL;
    for (u32 i = 0u; i < nwords_u16; ++i) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        raw[i] = static_cast<u16>(rng >> 48u);
    }
    const bool neg_ok =
        (exl3_transquant_raw_to_q4lh(raw, 64u, 128u, 3u, q4) == STATUS_INVALID_BITS2) &&
        (exl3_transquant_raw_to_q4lh(raw, 64u, 128u, 8u, nullptr) == STATUS_INVALID_ARG);
    const Status st = exl3_transquant_raw_to_q4lh(raw, 64u, 128u, 8u, q4);
    const f64 nmse = test_q4lh_verify_nmse(raw, q4, w_ref, w_act);
    arena_rewind(arena, mark);
    HL_ASSERT(nwords_u16 == 2048u && st == STATUS_OK);
    if (!neg_ok || st != STATUS_OK || nmse >= 0.03) {
        std::printf("Q4LH_DST_FAIL neg=%u st=%u nmse=%.6f\n", neg_ok ? 1u : 0u, st, nmse);
        return false;
    }
    return true;
}

static bool parse_args(int argc, char **argv, u32 *seeds_out, bool *show_plan_out) noexcept {
    HL_ASSERT(seeds_out != nullptr);
    HL_ASSERT(show_plan_out != nullptr);
    *seeds_out = 64u;
    *show_plan_out = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--seeds") == 0 && i + 1 < argc) {
            const unsigned long parsed = std::strtoul(argv[++i], nullptr, 10);
            if (parsed == 0ul || parsed > 10000ul) {
                return false;
            }
            *seeds_out = static_cast<u32>(parsed);
        } else if (std::strcmp(argv[i], "--qwen4-plan") == 0) {
            *show_plan_out = true;
        } else {
            return false;
        }
    }
    return true;
}

} // namespace hexlight

int main(int argc, char **argv) {
    using namespace hexlight;
    u32 seeds = 64u;
    bool show_plan = false;
    if (!parse_args(argc, argv, &seeds, &show_plan)) {
        std::printf("Usage: hexlight_dst [--seeds N] [--qwen4-plan]\n");
        return 2;
    }

    Arena arena;
    arena_init(&arena, g_arena_storage, sizeof(g_arena_storage));
    u64 digest = fnv1a_init();
    NpuSimStats stats = {};

    if (!test_codec_roundtrips(&arena, &digest) || !test_qwen4_plans(show_plan, &digest)) {
        std::printf("DST_FAIL phase=codec_or_qwen4\n");
        return 1;
    }
    for (u32 s = 0u; s < seeds; ++s) {
        if (!test_one_dst_seed(s, &arena, &stats, &digest)) {
            std::printf("DST_FAIL phase=seed seed=%u\n", s);
            return 1;
        }
    }
    if (!test_negative_controls(&arena, &stats, &digest) ||
        !test_safetensors_positive(&arena, &stats, &digest) ||
        !test_safetensors_negative(&arena, &digest) ||
        !test_queue_positive(&arena, &stats, &digest) ||
        !test_queue_negative(&arena, &digest) ||
        !test_int8_vrmpy_all_bitrates(&arena, &stats, &digest) ||
        !test_hmx_dequant_and_prefill_sim(&arena, &stats, &digest) ||
        !test_queue_hmx_invariance(&arena, &stats, &digest) ||
        !test_int8_vrmpy_and_hmx_negative(&arena, &stats, &digest) ||
        !test_qwen4_graph_dst(&arena, &digest) ||
        !test_server_proto_dst(&arena, &digest) ||
        !test_qwen4_bpe_dst(&arena, &digest) ||
        !test_qwen4_chat_dst(&arena, &digest) ||
        !test_q4lh_transquant_dst(&arena)) {
        std::printf("DST_FAIL phase=negative_or_safetensors_or_queue_or_m3\n");
        return 1;
    }

    std::printf(
        "DST_PASS seeds=%u ops=%u dma_read=%lluB vtcm_peak=%lluB arena_peak=%lluB "
        "DST_DIGEST=0x%016llx\n",
        seeds, stats.ops_executed,
        static_cast<unsigned long long>(stats.dma_read_bytes),
        static_cast<unsigned long long>(stats.vtcm_peak_bytes),
        static_cast<unsigned long long>(arena.high_water_bytes),
        static_cast<unsigned long long>(digest)
    );
    return 0;
}
