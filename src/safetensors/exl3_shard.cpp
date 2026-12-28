// EXL3 (mul1) safetensors shard validator and 128-byte-aligned .hlx super-tile container.

#include "exl3_shard.hpp"

#include <cstring>

namespace hexlight {

static bool exl3_has_suffix(
    const u8 *name,
    u32 name_len,
    const char *suffix,
    u32 *prefix_len_out
) noexcept {
    HL_ASSERT(name != nullptr || name_len == 0u);
    HL_ASSERT(suffix != nullptr);
    HL_ASSERT(prefix_len_out != nullptr);
    const u32 slen = static_cast<u32>(std::strlen(suffix));
    if (name_len <= slen) {
        return false;
    }
    const u32 plen = name_len - slen;
    if (std::memcmp(name + plen, suffix, slen) != 0) {
        return false;
    }
    *prefix_len_out = plen;
    return true;
}

static bool exl3_is_scale_dtype(u8 dtype) noexcept {
    HL_ASSERT(dtype <= ST_DTYPE_F64);
    return dtype == ST_DTYPE_F16 || dtype == ST_DTYPE_BF16 || dtype == ST_DTYPE_F32;
}

static Status exl3_validate_scale_tensor(
    const StTensorDesc *desc,
    u32 expected_experts,
    bool is_expert_stack,
    u32 expected_dim,
    u8 expected_dtype
) noexcept {
    HL_ASSERT(desc != nullptr);
    HL_ASSERT(expected_dim > 0u);
    if (!exl3_is_scale_dtype(desc->dtype) || desc->dtype != expected_dtype) {
        return STATUS_FORMAT_ERROR;
    }
    if (!is_expert_stack) {
        if (desc->rank != 1u || desc->shape[0] != expected_dim) {
            return STATUS_SHAPE_MISMATCH;
        }
        return STATUS_OK;
    }
    if (desc->rank != 2u || desc->shape[0] != expected_experts ||
        desc->shape[1] != expected_dim) {
        return STATUS_SHAPE_MISMATCH;
    }
    return STATUS_OK;
}

static Status exl3_validate_mul1_marker(const StTensorDesc *mul1) noexcept {
    HL_ASSERT(mul1 != nullptr);
    if (mul1->dtype != ST_DTYPE_I32 && mul1->dtype != ST_DTYPE_U32) {
        return STATUS_FORMAT_ERROR;
    }
    if (mul1->rank == 0u) {
        return STATUS_OK;
    }
    if (mul1->rank == 1u && mul1->shape[0] == 1u) {
        return STATUS_OK;
    }
    HL_ASSERT(mul1->rank > 0u);
    return STATUS_SHAPE_MISMATCH;
}

static Status exl3_validate_trellis_shape(
    const StTensorDesc *tr,
    Exl3LayerRef *ref
) noexcept {
    HL_ASSERT(tr != nullptr);
    HL_ASSERT(ref != nullptr);
    if (tr->dtype != ST_DTYPE_I16 && tr->dtype != ST_DTYPE_U16) {
        return STATUS_FORMAT_ERROR;
    }
    if (tr->rank != 3u && tr->rank != 4u) {
        return STATUS_SHAPE_MISMATCH;
    }
    const bool is_stack = (tr->rank == 4u);
    const u32 experts = is_stack ? tr->shape[0] : 1u;
    const u32 tk = is_stack ? tr->shape[1] : tr->shape[0];
    const u32 tn = is_stack ? tr->shape[2] : tr->shape[1];
    const u32 nw16 = is_stack ? tr->shape[3] : tr->shape[2];
    if (experts == 0u || tk == 0u || tn == 0u) {
        return STATUS_SHAPE_MISMATCH;
    }
    if (nw16 == 0u || (nw16 % 8u) != 0u || !exl3_valid_bits2(nw16 / 8u)) {
        return STATUS_INVALID_BITS2;
    }
    if ((tk % EXL3_SUPERTILE_KT) != 0u || (tn % EXL3_SUPERTILE_NT) != 0u) {
        return STATUS_SHAPE_MISMATCH;
    }
    if (tk > (0xFFFFFFFFu / EXL3_TILE_DIM) || tn > (0xFFFFFFFFu / EXL3_TILE_DIM)) {
        return STATUS_SHAPE_MISMATCH;
    }
    ref->expert_count = experts;
    ref->cols_k = tk * EXL3_TILE_DIM;
    ref->rows_n = tn * EXL3_TILE_DIM;
    ref->bits2 = nw16 / 8u;
    ref->flags = is_stack ? 1u : 0u;
    return STATUS_OK;
}

static Status exl3_build_layer_ref(
    const StHeader *st,
    u32 trellis_idx,
    u32 prefix_len,
    Exl3LayerRef *ref
) noexcept {
    HL_ASSERT(st != nullptr);
    HL_ASSERT(trellis_idx < st->tensor_count);
    HL_ASSERT(ref != nullptr);
    const StTensorDesc &tr = st->tensors[trellis_idx];
    const u8 *prefix = st->header_json + tr.name_offset;
    u32 tmp_idx = 0u;
    if (st_find_tensor_with_suffix(st, prefix, prefix_len, ".mcg", &tmp_idx)) {
        return STATUS_UNSUPPORTED_CODEBOOK;
    }
    u32 mul1_idx = 0u;
    if (!st_find_tensor_with_suffix(st, prefix, prefix_len, ".mul1", &mul1_idx)) {
        return STATUS_UNSUPPORTED_CODEBOOK;
    }
    const Status ms = exl3_validate_mul1_marker(&st->tensors[mul1_idx]);
    if (ms != STATUS_OK) {
        return ms;
    }
    u32 suh_idx = 0u;
    u32 svh_idx = 0u;
    if (!st_find_tensor_with_suffix(st, prefix, prefix_len, ".suh", &suh_idx) ||
        !st_find_tensor_with_suffix(st, prefix, prefix_len, ".svh", &svh_idx)) {
        return STATUS_MISSING_TENSOR;
    }
    std::memset(ref, 0, sizeof(*ref));
    ref->name_offset = tr.name_offset;
    ref->name_len = prefix_len;
    ref->trellis_idx = trellis_idx;
    ref->suh_idx = suh_idx;
    ref->svh_idx = svh_idx;
    ref->mul1_idx = mul1_idx;
    const Status ts = exl3_validate_trellis_shape(&tr, ref);
    if (ts != STATUS_OK) {
        return ts;
    }
    const StTensorDesc &suh = st->tensors[suh_idx];
    const StTensorDesc &svh = st->tensors[svh_idx];
    const bool is_stack = (ref->flags & 1u) != 0u;
    const Status su_s = exl3_validate_scale_tensor(
        &suh, ref->expert_count, is_stack, ref->cols_k, suh.dtype
    );
    if (su_s != STATUS_OK) {
        return su_s;
    }
    const Status sv_s = exl3_validate_scale_tensor(
        &svh, ref->expert_count, is_stack, ref->rows_n, suh.dtype
    );
    if (sv_s != STATUS_OK) {
        return sv_s;
    }
    ref->scale_dtype = suh.dtype;
    ref->htp_bytes = static_cast<u64>(ref->expert_count) *
        exl3_matrix_htp_bytes(ref->rows_n, ref->cols_k, ref->bits2);
    ref->suh_bytes = suh.data_end - suh.data_begin;
    ref->svh_bytes = svh.data_end - svh.data_begin;
    if (ref->htp_bytes != (tr.data_end - tr.data_begin)) {
        return STATUS_SHAPE_MISMATCH;
    }
    return STATUS_OK;
}

static Status exl3_count_shard_tensors(
    const StHeader *st,
    u32 *layer_count_out,
    u32 *non_exl3_out
) noexcept {
    HL_ASSERT(st != nullptr);
    HL_ASSERT(layer_count_out != nullptr);
    HL_ASSERT(non_exl3_out != nullptr);
    u32 layers = 0u;
    u32 non_exl3 = 0u;
    for (u32 i = 0u; i < st->tensor_count; ++i) {
        const StTensorDesc &d = st->tensors[i];
        const u8 *name = st->header_json + d.name_offset;
        u32 plen = 0u;
        u32 tmp_idx = 0u;
        if (exl3_has_suffix(name, d.name_len, ".mcg", &plen)) {
            return STATUS_UNSUPPORTED_CODEBOOK;
        }
        if (exl3_has_suffix(name, d.name_len, ".trellis", &plen)) {
            layers += 1u;
            continue;
        }
        if (exl3_has_suffix(name, d.name_len, ".suh", &plen) ||
            exl3_has_suffix(name, d.name_len, ".svh", &plen) ||
            exl3_has_suffix(name, d.name_len, ".mul1", &plen)) {
            if (!st_find_tensor_with_suffix(st, name, plen, ".trellis", &tmp_idx)) {
                return STATUS_MISSING_TENSOR;
            }
            continue;
        }
        non_exl3 += 1u;
    }
    *layer_count_out = layers;
    *non_exl3_out = non_exl3;
    return STATUS_OK;
}

Status exl3_shard_discover(
    const StHeader *st,
    Arena *arena,
    Exl3ShardIndex *out
) noexcept {
    if (st == nullptr || arena == nullptr || out == nullptr) {
        return STATUS_INVALID_ARG;
    }
    std::memset(out, 0, sizeof(*out));
    u32 layers = 0u;
    u32 non_exl3 = 0u;
    const Status cs = exl3_count_shard_tensors(st, &layers, &non_exl3);
    if (cs != STATUS_OK) {
        return cs;
    }
    out->layer_count = layers;
    out->non_exl3_tensor_count = non_exl3;
    if (layers == 0u) {
        return STATUS_OK;
    }
    const u64 mark = arena_checkpoint(arena);
    const u64 arr_bytes = static_cast<u64>(layers) * sizeof(Exl3LayerRef);
    if (!arena_can_alloc_aligned(arena, arr_bytes, 16u)) {
        return STATUS_ARENA_EXHAUSTED;
    }
    out->layers = static_cast<Exl3LayerRef *>(arena_alloc_aligned(arena, arr_bytes, 16u));

    u32 out_idx = 0u;
    for (u32 i = 0u; i < st->tensor_count; ++i) {
        const StTensorDesc &d = st->tensors[i];
        const u8 *name = st->header_json + d.name_offset;
        u32 plen = 0u;
        if (!exl3_has_suffix(name, d.name_len, ".trellis", &plen)) {
            continue;
        }
        Exl3LayerRef &ref = out->layers[out_idx++];
        const Status bs = exl3_build_layer_ref(st, i, plen, &ref);
        if (bs != STATUS_OK) {
            arena_rewind(arena, mark);
            std::memset(out, 0, sizeof(*out));
            return bs;
        }
        out->count_by_bits2[ref.bits2] += 1u;
        out->total_raw_trellis_bytes += ref.htp_bytes;
        out->total_htp_bytes += ref.htp_bytes;
        out->total_scale_bytes += ref.suh_bytes + ref.svh_bytes;
    }
    HL_ASSERT(out_idx == layers);
    HL_ASSERT(layers * 4u + non_exl3 == st->tensor_count);
    return STATUS_OK;
}

static bool hlx_checked_add_align(u64 cur, u64 add_bytes, u64 *next_out) noexcept {
    HL_ASSERT(next_out != nullptr);
    HL_ASSERT(is_power_of_two_u64(HLX_ALIGN_BYTES));
    const u64 pad_max = HLX_ALIGN_BYTES - 1ULL;
    if (add_bytes > (~u64{0}) - cur - pad_max) {
        return false;
    }
    *next_out = align_up_u64(cur + add_bytes, HLX_ALIGN_BYTES);
    return true;
}

Status hlx_plan_layout(
    const StHeader *st,
    const Exl3ShardIndex *shard,
    HlxFileHeader *hdr_out,
    HlxLayerEntry *entries_out
) noexcept {
    if (st == nullptr || shard == nullptr || hdr_out == nullptr) {
        return STATUS_INVALID_ARG;
    }
    if (shard->layer_count > 0u && entries_out == nullptr) {
        return STATUS_INVALID_ARG;
    }
    std::memset(hdr_out, 0, sizeof(*hdr_out));
    std::memcpy(hdr_out->magic, HLX_MAGIC, sizeof(HLX_MAGIC));
    hdr_out->version = HLX_VERSION;
    hdr_out->layer_count = shard->layer_count;
    hdr_out->entry_table_offset = sizeof(HlxFileHeader);
    hdr_out->entry_table_bytes = static_cast<u64>(shard->layer_count) * sizeof(HlxLayerEntry);
    hdr_out->name_table_offset = hdr_out->entry_table_offset + hdr_out->entry_table_bytes;

    u64 name_cur = 0u;
    for (u32 i = 0u; i < shard->layer_count; ++i) {
        const Exl3LayerRef &src = shard->layers[i];
        HlxLayerEntry &dst = entries_out[i];
        std::memset(&dst, 0, sizeof(dst));
        if (name_cur > 0xFFFFFFFFULL - (static_cast<u64>(src.name_len) + 1ULL)) {
            return STATUS_FORMAT_ERROR;
        }
        dst.name_offset = static_cast<u32>(name_cur);
        dst.name_len = src.name_len;
        dst.rows_n = src.rows_n;
        dst.cols_k = src.cols_k;
        dst.bits2 = src.bits2;
        dst.expert_count = src.expert_count;
        dst.scale_dtype = src.scale_dtype;
        dst.flags = src.flags;
        dst.htp_bytes = src.htp_bytes;
        name_cur += static_cast<u64>(src.name_len) + 1ULL;
    }
    hdr_out->name_table_bytes = name_cur;

    u64 cur = 0u;
    if (!hlx_checked_add_align(hdr_out->name_table_offset, hdr_out->name_table_bytes, &cur)) {
        return STATUS_FORMAT_ERROR;
    }
    hdr_out->data_offset = cur;
    for (u32 i = 0u; i < shard->layer_count; ++i) {
        const Exl3LayerRef &src = shard->layers[i];
        entries_out[i].htp_offset = cur;
        if (!hlx_checked_add_align(cur, src.htp_bytes, &cur)) {
            return STATUS_FORMAT_ERROR;
        }
        entries_out[i].suh_offset = cur;
        if (!hlx_checked_add_align(cur, src.suh_bytes, &cur)) {
            return STATUS_FORMAT_ERROR;
        }
        entries_out[i].svh_offset = cur;
        if (!hlx_checked_add_align(cur, src.svh_bytes, &cur)) {
            return STATUS_FORMAT_ERROR;
        }
    }
    hdr_out->total_file_bytes = cur;
    HL_ASSERT((hdr_out->data_offset % HLX_ALIGN_BYTES) == 0u);
    HL_ASSERT(hdr_out->total_file_bytes >= hdr_out->data_offset);
    return STATUS_OK;
}

static Status hlx_pack_layer_payload(
    const u8 *st_file_bytes,
    const StHeader *st,
    const Exl3LayerRef &ref,
    const HlxLayerEntry &ent,
    u8 *hlx_out
) noexcept {
    HL_ASSERT(st_file_bytes != nullptr);
    HL_ASSERT(st != nullptr);
    HL_ASSERT(hlx_out != nullptr);
    const StTensorDesc &tr = st->tensors[ref.trellis_idx];
    const u8 *raw_base = st_file_bytes + st->payload_offset + tr.data_begin;
    const u64 expert_raw_bytes = ref.htp_bytes / static_cast<u64>(ref.expert_count);
    const u32 sk_count = ref.cols_k / EXL3_SUPERTILE_K;
    const u32 sn_count = ref.rows_n / EXL3_SUPERTILE_N;
    const u64 st_bytes = exl3_supertile_bytes(ref.bits2);
    u32 tmp_st[EXL3_MAX_WORDS_PER_LANE * EXL3_SUPERTILE_LANES];
    for (u32 e = 0u; e < ref.expert_count; ++e) {
        const u8 *exp_raw = raw_base + static_cast<u64>(e) * expert_raw_bytes;
        u8 *exp_dst = hlx_out + ent.htp_offset + static_cast<u64>(e) * expert_raw_bytes;
        for (u32 sn = 0u; sn < sn_count; ++sn) {
            for (u32 sk = 0u; sk < sk_count; ++sk) {
                const Status rs = exl3_repack_supertile_bytes(
                    exp_raw, ref.rows_n, ref.cols_k, sk, sn, ref.bits2, tmp_st
                );
                if (rs != STATUS_OK) {
                    return rs;
                }
                const u64 st_idx = static_cast<u64>(sn) * static_cast<u64>(sk_count) + sk;
                std::memcpy(exp_dst + st_idx * st_bytes, tmp_st, st_bytes);
            }
        }
    }
    const StTensorDesc &suh = st->tensors[ref.suh_idx];
    const StTensorDesc &svh = st->tensors[ref.svh_idx];
    std::memcpy(
        hlx_out + ent.suh_offset,
        st_file_bytes + st->payload_offset + suh.data_begin,
        ref.suh_bytes
    );
    std::memcpy(
        hlx_out + ent.svh_offset,
        st_file_bytes + st->payload_offset + svh.data_begin,
        ref.svh_bytes
    );
    return STATUS_OK;
}

Status hlx_pack_buffer(
    const u8 *st_file_bytes,
    u64 st_file_size,
    const StHeader *st,
    const Exl3ShardIndex *shard,
    u8 *hlx_out,
    u64 hlx_cap_bytes,
    u64 *hlx_size_out
) noexcept {
    if (st_file_bytes == nullptr || st == nullptr || shard == nullptr ||
        hlx_out == nullptr || hlx_size_out == nullptr) {
        return STATUS_INVALID_ARG;
    }
    if (st->payload_offset + st->payload_bytes > st_file_size) {
        return STATUS_TRUNCATED;
    }
    const u64 meta_bytes = sizeof(HlxFileHeader) +
        static_cast<u64>(shard->layer_count) * sizeof(HlxLayerEntry);
    if (hlx_cap_bytes < meta_bytes) {
        return STATUS_ARENA_EXHAUSTED;
    }
    if (!is_aligned_ptr(hlx_out, 8u)) {
        return STATUS_ALIGNMENT_ERROR;
    }
    std::memset(hlx_out, 0, meta_bytes);
    HlxFileHeader hdr;
    HlxLayerEntry *entries = (shard->layer_count > 0u) ?
        reinterpret_cast<HlxLayerEntry *>(hlx_out + sizeof(HlxFileHeader)) : nullptr;
    const Status ps = hlx_plan_layout(st, shard, &hdr, entries);
    if (ps != STATUS_OK) {
        return ps;
    }
    if (hlx_cap_bytes < hdr.total_file_bytes) {
        return STATUS_ARENA_EXHAUSTED;
    }
    if (hdr.total_file_bytes > meta_bytes) {
        std::memset(hlx_out + meta_bytes, 0, hdr.total_file_bytes - meta_bytes);
    }
    for (u32 i = 0u; i < shard->layer_count; ++i) {
        const Exl3LayerRef &ref = shard->layers[i];
        std::memcpy(
            hlx_out + hdr.name_table_offset + entries[i].name_offset,
            st->header_json + ref.name_offset,
            ref.name_len
        );
        const Status ls = hlx_pack_layer_payload(st_file_bytes, st, ref, entries[i], hlx_out);
        if (ls != STATUS_OK) {
            return ls;
        }
    }
    hdr.payload_digest_fnv1a = fnv1a_update_bytes(
        fnv1a_init(), hlx_out + hdr.data_offset, hdr.total_file_bytes - hdr.data_offset
    );
    std::memcpy(hlx_out, &hdr, sizeof(hdr));
    *hlx_size_out = hdr.total_file_bytes;
    return STATUS_OK;
}

static Status hlx_validate_entry(
    const u8 *hlx_bytes,
    const HlxFileHeader *hdr,
    const HlxLayerEntry *e,
    u64 *cur_data_cursor
) noexcept {
    HL_ASSERT(hlx_bytes != nullptr);
    HL_ASSERT(hdr != nullptr);
    HL_ASSERT(e != nullptr);
    HL_ASSERT(cur_data_cursor != nullptr);
    if (e->name_len == 0u ||
        static_cast<u64>(e->name_offset) + e->name_len + 1ULL > hdr->name_table_bytes ||
        hlx_bytes[hdr->name_table_offset + e->name_offset + e->name_len] != 0u) {
        return STATUS_FORMAT_ERROR;
    }
    if (!exl3_valid_bits2(e->bits2)) {
        return STATUS_INVALID_BITS2;
    }
    if (e->rows_n == 0u || (e->rows_n % EXL3_SUPERTILE_N) != 0u ||
        e->cols_k == 0u || (e->cols_k % EXL3_SUPERTILE_K) != 0u || e->expert_count == 0u) {
        return STATUS_SHAPE_MISMATCH;
    }
    if (e->scale_dtype > ST_DTYPE_F64 || !exl3_is_scale_dtype(static_cast<u8>(e->scale_dtype))) {
        return STATUS_FORMAT_ERROR;
    }
    const u64 expect_htp = static_cast<u64>(e->expert_count) *
        exl3_matrix_htp_bytes(e->rows_n, e->cols_k, e->bits2);
    if (e->htp_bytes != expect_htp) {
        return STATUS_SHAPE_MISMATCH;
    }
    if ((e->htp_offset % HLX_ALIGN_BYTES) != 0u ||
        (e->suh_offset % HLX_ALIGN_BYTES) != 0u ||
        (e->svh_offset % HLX_ALIGN_BYTES) != 0u) {
        return STATUS_ALIGNMENT_ERROR;
    }
    const u64 dbytes = st_dtype_bytes(static_cast<u8>(e->scale_dtype));
    const u64 suh_bytes = static_cast<u64>(e->expert_count) * e->cols_k * dbytes;
    const u64 svh_bytes = static_cast<u64>(e->expert_count) * e->rows_n * dbytes;
    if (e->htp_offset < *cur_data_cursor || e->suh_offset < e->htp_offset + e->htp_bytes ||
        e->svh_offset < e->suh_offset + suh_bytes ||
        svh_bytes > hdr->total_file_bytes - e->svh_offset) {
        return STATUS_FORMAT_ERROR;
    }
    *cur_data_cursor = e->svh_offset + svh_bytes;
    return STATUS_OK;
}

Status hlx_validate_buffer(
    const u8 *hlx_bytes,
    u64 hlx_size_bytes,
    bool verify_digest,
    HlxFileHeader *hdr_out,
    const HlxLayerEntry **entries_out
) noexcept {
    if (hlx_bytes == nullptr || hdr_out == nullptr) {
        return STATUS_INVALID_ARG;
    }
    if (!is_aligned_ptr(hlx_bytes, 8u)) {
        return STATUS_ALIGNMENT_ERROR;
    }
    if (hlx_size_bytes < sizeof(HlxFileHeader)) {
        return STATUS_TRUNCATED;
    }
    HlxFileHeader hdr;
    std::memcpy(&hdr, hlx_bytes, sizeof(hdr));
    if (std::memcmp(hdr.magic, HLX_MAGIC, sizeof(HLX_MAGIC)) != 0 ||
        hdr.version != HLX_VERSION || hdr.flags != 0u || hdr.pad0 != 0u) {
        return STATUS_FORMAT_ERROR;
    }
    const u64 expect_et_bytes = static_cast<u64>(hdr.layer_count) * sizeof(HlxLayerEntry);
    if (hdr.entry_table_offset != sizeof(HlxFileHeader) ||
        hdr.entry_table_bytes != expect_et_bytes ||
        hdr.name_table_offset != hdr.entry_table_offset + hdr.entry_table_bytes ||
        hdr.name_table_bytes > hdr.data_offset ||
        hdr.name_table_offset > hdr.data_offset - hdr.name_table_bytes ||
        (hdr.data_offset % HLX_ALIGN_BYTES) != 0u || hdr.data_offset > hdr.total_file_bytes) {
        return STATUS_FORMAT_ERROR;
    }
    if (hdr.total_file_bytes > hlx_size_bytes) {
        return STATUS_TRUNCATED;
    }
    if (hdr.total_file_bytes != hlx_size_bytes) {
        return STATUS_FORMAT_ERROR;
    }
    const HlxLayerEntry *entries = (hdr.layer_count > 0u) ?
        reinterpret_cast<const HlxLayerEntry *>(hlx_bytes + hdr.entry_table_offset) : nullptr;
    u64 data_cursor = hdr.data_offset;
    for (u32 i = 0u; i < hdr.layer_count; ++i) {
        const Status es = hlx_validate_entry(hlx_bytes, &hdr, &entries[i], &data_cursor);
        if (es != STATUS_OK) {
            return es;
        }
    }
    if (verify_digest) {
        const u64 actual = fnv1a_update_bytes(
            fnv1a_init(), hlx_bytes + hdr.data_offset, hdr.total_file_bytes - hdr.data_offset
        );
        if (actual != hdr.payload_digest_fnv1a) {
            return STATUS_CHECKSUM_MISMATCH;
        }
    }
    *hdr_out = hdr;
    if (entries_out != nullptr) {
        *entries_out = entries;
    }
    HL_ASSERT(data_cursor <= hdr.total_file_bytes);
    HL_ASSERT((hdr.data_offset % HLX_ALIGN_BYTES) == 0u);
    return STATUS_OK;
}

Status hlx_load_scales_f32(
    const u8 *raw_scales,
    u32 count,
    u32 scale_dtype,
    f32 *out_f32
) noexcept {
    if (raw_scales == nullptr || out_f32 == nullptr || count == 0u) {
        return STATUS_INVALID_ARG;
    }
    if (scale_dtype == ST_DTYPE_F16) {
        for (u32 i = 0u; i < count; ++i) {
            u16 bits = 0u;
            std::memcpy(&bits, raw_scales + static_cast<u64>(i) * 2u, sizeof(bits));
            out_f32[i] = exl3_f16_to_f32(bits);
        }
        return STATUS_OK;
    }
    if (scale_dtype == ST_DTYPE_BF16) {
        for (u32 i = 0u; i < count; ++i) {
            u16 bits = 0u;
            std::memcpy(&bits, raw_scales + static_cast<u64>(i) * 2u, sizeof(bits));
            out_f32[i] = exl3_bf16_to_f32(bits);
        }
        return STATUS_OK;
    }
    if (scale_dtype == ST_DTYPE_F32) {
        for (u32 i = 0u; i < count; ++i) {
            f32 val = 0.0f;
            std::memcpy(&val, raw_scales + static_cast<u64>(i) * 4u, sizeof(val));
            out_f32[i] = val;
        }
        return STATUS_OK;
    }
    HL_ASSERT(scale_dtype != ST_DTYPE_F16);
    return STATUS_FORMAT_ERROR;
}

} // namespace hexlight
