// Zero-dependency safetensors binary and JSON header parser.

#include "safetensors.hpp"

#include <cstring>

namespace hexlight {

struct StCursor {
    const u8 *buf;
    u64 len;
    u64 pos;
};

static bool st_is_ws(u8 ch) noexcept {
    return ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r';
}

static void st_skip_ws(StCursor *c) noexcept {
    HL_ASSERT(c != nullptr);
    HL_ASSERT(c->pos <= c->len);
    while (c->pos < c->len && st_is_ws(c->buf[c->pos])) {
        c->pos += 1u;
    }
}

static bool st_is_hex(u8 ch) noexcept {
    return (ch >= '0' && ch <= '9') ||
        (ch >= 'a' && ch <= 'f') ||
        (ch >= 'A' && ch <= 'F');
}

static bool st_str_eq_lit(const u8 *s, u32 len, const char *lit) noexcept {
    HL_ASSERT(lit != nullptr);
    const u64 lit_len = static_cast<u64>(std::strlen(lit));
    HL_ASSERT(lit_len < 64u);
    if (static_cast<u64>(len) != lit_len) {
        return false;
    }
    return len == 0u || std::memcmp(s, lit, len) == 0;
}

u64 st_dtype_bytes(u8 dtype) noexcept {
    HL_ASSERT(dtype <= ST_DTYPE_F64);
    const u64 table[16] = {
        0u, 1u, 1u, 1u, 1u, 1u, 2u, 2u, 2u, 2u, 4u, 4u, 4u, 8u, 8u, 8u
    };
    const u64 out = table[dtype];
    HL_ASSERT(dtype == ST_DTYPE_UNKNOWN || out > 0u);
    return out;
}

bool st_parse_dtype(const u8 *str, u32 len, u8 *dtype_out) noexcept {
    HL_ASSERT(str != nullptr);
    HL_ASSERT(dtype_out != nullptr);
    static const char *const names[15] = {
        "BOOL", "U8", "I8", "F8_E5M2", "F8_E4M3", "I16", "U16",
        "F16", "BF16", "I32", "U32", "F32", "I64", "U64", "F64"
    };
    for (u32 i = 0u; i < 15u; ++i) {
        if (st_str_eq_lit(str, len, names[i])) {
            *dtype_out = static_cast<u8>(i + 1u);
            return true;
        }
    }
    *dtype_out = ST_DTYPE_UNKNOWN;
    return false;
}

u32 st_fnv1a_32_update(u32 h, const u8 *bytes, u32 len) noexcept {
    HL_ASSERT(bytes != nullptr || len == 0u);
    const u32 init = h;
    for (u32 i = 0u; i < len; ++i) {
        h ^= static_cast<u32>(bytes[i]);
        h *= 16777619u;
    }
    HL_ASSERT(len > 0u || h == init);
    return h;
}

u32 st_fnv1a_32(const u8 *bytes, u32 len) noexcept {
    HL_ASSERT(bytes != nullptr || len == 0u);
    const u32 out = st_fnv1a_32_update(2166136261u, bytes, len);
    HL_ASSERT(len > 0u || out == 2166136261u);
    return out;
}

static Status st_lex_string(StCursor *c, u32 *off_out, u32 *len_out) noexcept {
    HL_ASSERT(c != nullptr);
    HL_ASSERT(c->len <= ST_MAX_HEADER_BYTES);
    st_skip_ws(c);
    if (c->pos >= c->len || c->buf[c->pos] != '"') {
        return STATUS_FORMAT_ERROR;
    }
    c->pos += 1u;
    const u64 start = c->pos;
    while (c->pos < c->len) {
        const u8 ch = c->buf[c->pos];
        if (ch == '"') {
            *off_out = static_cast<u32>(start);
            *len_out = static_cast<u32>(c->pos - start);
            c->pos += 1u;
            return STATUS_OK;
        }
        if (ch < 0x20u) {
            return STATUS_FORMAT_ERROR;
        }
        if (ch == '\\') {
            c->pos += 1u;
            if (c->pos >= c->len) {
                return STATUS_FORMAT_ERROR;
            }
            const u8 esc = c->buf[c->pos];
            if (esc == 'u') {
                if (c->pos + 4u >= c->len) {
                    return STATUS_FORMAT_ERROR;
                }
                for (u32 k = 1u; k <= 4u; ++k) {
                    if (!st_is_hex(c->buf[c->pos + k])) {
                        return STATUS_FORMAT_ERROR;
                    }
                }
                c->pos += 5u;
                continue;
            }
            if (esc != '"' && esc != '\\' && esc != '/' && esc != 'b' &&
                esc != 'f' && esc != 'n' && esc != 'r' && esc != 't') {
                return STATUS_FORMAT_ERROR;
            }
        }
        c->pos += 1u;
    }
    return STATUS_FORMAT_ERROR;
}

static Status st_parse_u64(StCursor *c, u64 *val_out) noexcept {
    HL_ASSERT(c != nullptr);
    HL_ASSERT(val_out != nullptr);
    st_skip_ws(c);
    if (c->pos >= c->len) {
        return STATUS_FORMAT_ERROR;
    }
    const u8 first = c->buf[c->pos];
    if (first < '0' || first > '9') {
        return STATUS_FORMAT_ERROR;
    }
    u64 val = 0u;
    if (first == '0') {
        c->pos += 1u;
        if (c->pos < c->len && c->buf[c->pos] >= '0' && c->buf[c->pos] <= '9') {
            return STATUS_FORMAT_ERROR;
        }
    } else {
        while (c->pos < c->len && c->buf[c->pos] >= '0' && c->buf[c->pos] <= '9') {
            const u64 d = static_cast<u64>(c->buf[c->pos] - '0');
            if (val > ((~u64{0}) - d) / 10ULL) {
                return STATUS_FORMAT_ERROR;
            }
            val = val * 10ULL + d;
            c->pos += 1u;
        }
    }
    if (c->pos < c->len &&
        (c->buf[c->pos] == '.' || c->buf[c->pos] == 'e' || c->buf[c->pos] == 'E')) {
        return STATUS_FORMAT_ERROR;
    }
    *val_out = val;
    return STATUS_OK;
}

static Status st_skip_json_number(StCursor *c) noexcept {
    HL_ASSERT(c != nullptr);
    HL_ASSERT(c->pos < c->len);
    if (c->buf[c->pos] == '-') {
        c->pos += 1u;
    }
    if (c->pos >= c->len || c->buf[c->pos] < '0' || c->buf[c->pos] > '9') {
        return STATUS_FORMAT_ERROR;
    }
    if (c->buf[c->pos] == '0') {
        c->pos += 1u;
        if (c->pos < c->len && c->buf[c->pos] >= '0' && c->buf[c->pos] <= '9') {
            return STATUS_FORMAT_ERROR;
        }
    } else {
        while (c->pos < c->len && c->buf[c->pos] >= '0' && c->buf[c->pos] <= '9') {
            c->pos += 1u;
        }
    }
    if (c->pos < c->len && c->buf[c->pos] == '.') {
        c->pos += 1u;
        if (c->pos >= c->len || c->buf[c->pos] < '0' || c->buf[c->pos] > '9') {
            return STATUS_FORMAT_ERROR;
        }
        while (c->pos < c->len && c->buf[c->pos] >= '0' && c->buf[c->pos] <= '9') {
            c->pos += 1u;
        }
    }
    if (c->pos < c->len && (c->buf[c->pos] == 'e' || c->buf[c->pos] == 'E')) {
        c->pos += 1u;
        if (c->pos < c->len && (c->buf[c->pos] == '+' || c->buf[c->pos] == '-')) {
            c->pos += 1u;
        }
        if (c->pos >= c->len || c->buf[c->pos] < '0' || c->buf[c->pos] > '9') {
            return STATUS_FORMAT_ERROR;
        }
        while (c->pos < c->len && c->buf[c->pos] >= '0' && c->buf[c->pos] <= '9') {
            c->pos += 1u;
        }
    }
    return STATUS_OK;
}

static Status st_skip_json_scalar(StCursor *c) noexcept {
    HL_ASSERT(c != nullptr);
    HL_ASSERT(c->pos < c->len);
    const u8 ch = c->buf[c->pos];
    if (ch == '"') {
        u32 off = 0u;
        u32 len = 0u;
        return st_lex_string(c, &off, &len);
    }
    if (ch == 't') {
        if (c->pos + 4u <= c->len && std::memcmp(c->buf + c->pos, "true", 4u) == 0) {
            c->pos += 4u;
            return STATUS_OK;
        }
        return STATUS_FORMAT_ERROR;
    }
    if (ch == 'f') {
        if (c->pos + 5u <= c->len && std::memcmp(c->buf + c->pos, "false", 5u) == 0) {
            c->pos += 5u;
            return STATUS_OK;
        }
        return STATUS_FORMAT_ERROR;
    }
    if (ch == 'n') {
        if (c->pos + 4u <= c->len && std::memcmp(c->buf + c->pos, "null", 4u) == 0) {
            c->pos += 4u;
            return STATUS_OK;
        }
        return STATUS_FORMAT_ERROR;
    }
    return st_skip_json_number(c);
}

static Status st_expect_obj_key_colon(StCursor *c) noexcept {
    HL_ASSERT(c != nullptr);
    u32 off = 0u;
    u32 len = 0u;
    const Status ks = st_lex_string(c, &off, &len);
    if (ks != STATUS_OK) {
        return ks;
    }
    st_skip_ws(c);
    if (c->pos >= c->len || c->buf[c->pos] != ':') {
        return STATUS_FORMAT_ERROR;
    }
    c->pos += 1u;
    HL_ASSERT(c->pos <= c->len);
    return STATUS_OK;
}

static Status st_skip_json_value(StCursor *c) noexcept {
    HL_ASSERT(c != nullptr);
    HL_ASSERT(c->pos <= c->len);
    u8 stack[ST_MAX_JSON_SKIP_DEPTH] = {};
    u32 depth = 0u;
    for (;;) {
        st_skip_ws(c);
        if (c->pos >= c->len) {
            return STATUS_FORMAT_ERROR;
        }
        const u8 ch = c->buf[c->pos];
        if (ch == '{' || ch == '[') {
            if (depth >= ST_MAX_JSON_SKIP_DEPTH) {
                return STATUS_FORMAT_ERROR;
            }
            const u8 kind = (ch == '{') ? 2u : 1u;
            const u8 close_ch = (ch == '{') ? '}' : ']';
            stack[depth++] = kind;
            c->pos += 1u;
            st_skip_ws(c);
            if (c->pos < c->len && c->buf[c->pos] == close_ch) {
                c->pos += 1u;
                depth -= 1u;
            } else if (kind == 2u) {
                const Status ks = st_expect_obj_key_colon(c);
                if (ks != STATUS_OK) {
                    return ks;
                }
                continue;
            } else {
                continue;
            }
        } else {
            const Status ss = st_skip_json_scalar(c);
            if (ss != STATUS_OK) {
                return ss;
            }
        }
        while (depth > 0u) {
            st_skip_ws(c);
            if (c->pos >= c->len) {
                return STATUS_FORMAT_ERROR;
            }
            const u8 top = stack[depth - 1u];
            const u8 cur = c->buf[c->pos];
            if ((top == 1u && cur == ']') || (top == 2u && cur == '}')) {
                c->pos += 1u;
                depth -= 1u;
                continue;
            }
            if (cur != ',') {
                return STATUS_FORMAT_ERROR;
            }
            c->pos += 1u;
            if (top == 2u) {
                const Status ks = st_expect_obj_key_colon(c);
                if (ks != STATUS_OK) {
                    return ks;
                }
            }
            break;
        }
        if (depth == 0u) {
            return STATUS_OK;
        }
    }
}

static Status st_count_tensors(
    const u8 *header_json,
    u64 header_len,
    u32 *count_out
) noexcept {
    HL_ASSERT(header_json != nullptr);
    HL_ASSERT(count_out != nullptr);
    StCursor c = {header_json, header_len, 0u};
    st_skip_ws(&c);
    if (c.pos >= c.len || c.buf[c.pos] != '{') {
        return STATUS_FORMAT_ERROR;
    }
    c.pos += 1u;
    st_skip_ws(&c);
    u32 count = 0u;
    bool seen_meta = false;
    if (c.pos < c.len && c.buf[c.pos] == '}') {
        c.pos += 1u;
    } else {
        for (;;) {
            u32 koff = 0u;
            u32 klen = 0u;
            if (st_lex_string(&c, &koff, &klen) != STATUS_OK) {
                return STATUS_FORMAT_ERROR;
            }
            st_skip_ws(&c);
            if (c.pos >= c.len || c.buf[c.pos] != ':') {
                return STATUS_FORMAT_ERROR;
            }
            c.pos += 1u;
            if (st_str_eq_lit(c.buf + koff, klen, "__metadata__")) {
                if (seen_meta) {
                    return STATUS_FORMAT_ERROR;
                }
                seen_meta = true;
            } else {
                count += 1u;
            }
            const Status vs = st_skip_json_value(&c);
            if (vs != STATUS_OK) {
                return vs;
            }
            st_skip_ws(&c);
            if (c.pos >= c.len) {
                return STATUS_FORMAT_ERROR;
            }
            if (c.buf[c.pos] == '}') {
                c.pos += 1u;
                break;
            }
            if (c.buf[c.pos] != ',') {
                return STATUS_FORMAT_ERROR;
            }
            c.pos += 1u;
        }
    }
    st_skip_ws(&c);
    if (c.pos != c.len) {
        return STATUS_FORMAT_ERROR;
    }
    *count_out = count;
    return STATUS_OK;
}

static Status st_parse_shape_array(StCursor *c, StTensorDesc *desc) noexcept {
    HL_ASSERT(c != nullptr);
    HL_ASSERT(desc != nullptr);
    st_skip_ws(c);
    if (c->pos >= c->len || c->buf[c->pos] != '[') {
        return STATUS_FORMAT_ERROR;
    }
    c->pos += 1u;
    st_skip_ws(c);
    if (c->pos < c->len && c->buf[c->pos] == ']') {
        c->pos += 1u;
        desc->rank = 0u;
        return STATUS_OK;
    }
    u8 rank = 0u;
    for (;;) {
        u64 dim = 0u;
        if (st_parse_u64(c, &dim) != STATUS_OK) {
            return STATUS_FORMAT_ERROR;
        }
        if (rank >= ST_MAX_RANK || dim > 0xFFFFFFFFULL) {
            return STATUS_SHAPE_MISMATCH;
        }
        desc->shape[rank++] = static_cast<u32>(dim);
        st_skip_ws(c);
        if (c->pos >= c->len) {
            return STATUS_FORMAT_ERROR;
        }
        if (c->buf[c->pos] == ']') {
            c->pos += 1u;
            desc->rank = rank;
            return STATUS_OK;
        }
        if (c->buf[c->pos] != ',') {
            return STATUS_FORMAT_ERROR;
        }
        c->pos += 1u;
    }
}

static Status st_parse_offsets_array(StCursor *c, StTensorDesc *desc) noexcept {
    HL_ASSERT(c != nullptr);
    HL_ASSERT(desc != nullptr);
    st_skip_ws(c);
    if (c->pos >= c->len || c->buf[c->pos] != '[') {
        return STATUS_FORMAT_ERROR;
    }
    c->pos += 1u;
    u64 begin = 0u;
    u64 end = 0u;
    if (st_parse_u64(c, &begin) != STATUS_OK) {
        return STATUS_FORMAT_ERROR;
    }
    st_skip_ws(c);
    if (c->pos >= c->len || c->buf[c->pos] != ',') {
        return STATUS_FORMAT_ERROR;
    }
    c->pos += 1u;
    if (st_parse_u64(c, &end) != STATUS_OK) {
        return STATUS_FORMAT_ERROR;
    }
    st_skip_ws(c);
    if (c->pos >= c->len || c->buf[c->pos] != ']') {
        return STATUS_FORMAT_ERROR;
    }
    c->pos += 1u;
    desc->data_begin = begin;
    desc->data_end = end;
    return STATUS_OK;
}

static Status st_validate_tensor_desc(
    const StTensorDesc *desc,
    u64 payload_bytes
) noexcept {
    HL_ASSERT(desc != nullptr);
    HL_ASSERT(desc->rank <= ST_MAX_RANK);
    if (desc->data_begin > desc->data_end) {
        return STATUS_FORMAT_ERROR;
    }
    u64 elems = 1u;
    for (u8 r = 0u; r < desc->rank; ++r) {
        const u64 d = static_cast<u64>(desc->shape[r]);
        if (d != 0u && elems > (~u64{0}) / d) {
            return STATUS_FORMAT_ERROR;
        }
        elems *= d;
    }
    const u64 elem_bytes = st_dtype_bytes(desc->dtype);
    if (elem_bytes == 0u || elems > (~u64{0}) / elem_bytes) {
        return STATUS_FORMAT_ERROR;
    }
    const u64 expected_bytes = elems * elem_bytes;
    if ((desc->data_end - desc->data_begin) != expected_bytes) {
        return STATUS_FORMAT_ERROR;
    }
    if (desc->data_end > payload_bytes) {
        return STATUS_TRUNCATED;
    }
    return STATUS_OK;
}

static Status st_parse_tensor_field(
    StCursor *c,
    u32 foff,
    u32 flen,
    u32 *seen,
    StTensorDesc *desc
) noexcept {
    HL_ASSERT(c != nullptr);
    HL_ASSERT(seen != nullptr);
    HL_ASSERT(desc != nullptr);
    if (st_str_eq_lit(c->buf + foff, flen, "dtype")) {
        u32 doff = 0u;
        u32 dlen = 0u;
        if ((*seen & 1u) != 0u || st_lex_string(c, &doff, &dlen) != STATUS_OK ||
            !st_parse_dtype(c->buf + doff, dlen, &desc->dtype)) {
            return STATUS_FORMAT_ERROR;
        }
        *seen |= 1u;
        return STATUS_OK;
    }
    if (st_str_eq_lit(c->buf + foff, flen, "shape")) {
        if ((*seen & 2u) != 0u) {
            return STATUS_FORMAT_ERROR;
        }
        *seen |= 2u;
        return st_parse_shape_array(c, desc);
    }
    if (st_str_eq_lit(c->buf + foff, flen, "data_offsets")) {
        if ((*seen & 4u) != 0u) {
            return STATUS_FORMAT_ERROR;
        }
        *seen |= 4u;
        return st_parse_offsets_array(c, desc);
    }
    return STATUS_FORMAT_ERROR;
}

static Status st_parse_tensor_object(
    StCursor *c,
    u64 payload_bytes,
    StTensorDesc *desc
) noexcept {
    HL_ASSERT(c != nullptr);
    HL_ASSERT(desc != nullptr);
    st_skip_ws(c);
    if (c->pos >= c->len || c->buf[c->pos] != '{') {
        return STATUS_FORMAT_ERROR;
    }
    c->pos += 1u;
    u32 seen = 0u;
    bool closed = false;
    for (u32 field = 0u; field < 3u; ++field) {
        u32 foff = 0u;
        u32 flen = 0u;
        if (st_lex_string(c, &foff, &flen) != STATUS_OK) {
            return STATUS_FORMAT_ERROR;
        }
        st_skip_ws(c);
        if (c->pos >= c->len || c->buf[c->pos] != ':') {
            return STATUS_FORMAT_ERROR;
        }
        c->pos += 1u;
        const Status fs = st_parse_tensor_field(c, foff, flen, &seen, desc);
        if (fs != STATUS_OK) {
            return fs;
        }
        st_skip_ws(c);
        if (c->pos >= c->len) {
            return STATUS_FORMAT_ERROR;
        }
        if (c->buf[c->pos] == '}') {
            c->pos += 1u;
            closed = true;
            break;
        }
        if (c->buf[c->pos] != ',') {
            return STATUS_FORMAT_ERROR;
        }
        c->pos += 1u;
    }
    if (!closed || seen != 7u) {
        return STATUS_FORMAT_ERROR;
    }
    return st_validate_tensor_desc(desc, payload_bytes);
}

static Status st_insert_hash_entry(StHeader *hdr, u32 idx) noexcept {
    HL_ASSERT(hdr != nullptr);
    HL_ASSERT(idx < hdr->tensor_count);
    const StTensorDesc &d = hdr->tensors[idx];
    const u32 mask = hdr->hash_cap - 1u;
    u32 slot = d.name_hash & mask;
    for (u32 probe = 0u; probe < hdr->hash_cap; ++probe) {
        const u32 cur = hdr->hash_slots[slot];
        if (cur == 0u) {
            hdr->hash_slots[slot] = idx + 1u;
            return STATUS_OK;
        }
        const StTensorDesc &prev = hdr->tensors[cur - 1u];
        if (prev.name_hash == d.name_hash && prev.name_len == d.name_len &&
            (d.name_len == 0u || std::memcmp(
                hdr->header_json + prev.name_offset,
                hdr->header_json + d.name_offset,
                d.name_len) == 0)) {
            return STATUS_FORMAT_ERROR;
        }
        slot = (slot + 1u) & mask;
    }
    return STATUS_ARENA_EXHAUSTED;
}

static bool st_tensor_less(const StTensorDesc *t, u32 a, u32 b) noexcept {
    HL_ASSERT(t != nullptr);
    HL_ASSERT(a != b || t[a].data_begin == t[b].data_begin);
    return t[a].data_begin < t[b].data_begin ||
        (t[a].data_begin == t[b].data_begin && t[a].data_end < t[b].data_end);
}

static void st_sift_down(
    const StTensorDesc *t,
    u32 *order,
    u32 root,
    u32 count
) noexcept {
    HL_ASSERT(t != nullptr);
    HL_ASSERT(order != nullptr);
    u32 r = root;
    while (2u * r + 1u < count) {
        u32 child = 2u * r + 1u;
        if (child + 1u < count && st_tensor_less(t, order[child], order[child + 1u])) {
            child += 1u;
        }
        if (!st_tensor_less(t, order[r], order[child])) {
            return;
        }
        const u32 tmp = order[r];
        order[r] = order[child];
        order[child] = tmp;
        r = child;
    }
}

static Status st_check_no_overlaps(const StHeader *hdr, Arena *arena) noexcept {
    HL_ASSERT(hdr != nullptr);
    HL_ASSERT(arena != nullptr);
    if (hdr->tensor_count < 2u) {
        return STATUS_OK;
    }
    const u32 n = hdr->tensor_count;
    const u64 tmp_mark = arena_checkpoint(arena);
    const u64 bytes = static_cast<u64>(n) * sizeof(u32);
    if (!arena_can_alloc_aligned(arena, bytes, 16u)) {
        return STATUS_ARENA_EXHAUSTED;
    }
    u32 *order = static_cast<u32 *>(arena_alloc_aligned(arena, bytes, 16u));
    for (u32 i = 0u; i < n; ++i) {
        order[i] = i;
    }
    for (u32 start = n / 2u; start > 0u; --start) {
        st_sift_down(hdr->tensors, order, start - 1u, n);
    }
    for (u32 end = n - 1u; end > 0u; --end) {
        const u32 tmp = order[0];
        order[0] = order[end];
        order[end] = tmp;
        st_sift_down(hdr->tensors, order, 0u, end);
    }
    Status res = STATUS_OK;
    for (u32 i = 1u; i < n; ++i) {
        if (hdr->tensors[order[i - 1u]].data_end > hdr->tensors[order[i]].data_begin) {
            res = STATUS_FORMAT_ERROR;
            break;
        }
    }
    arena_rewind(arena, tmp_mark);
    return res;
}

static Status st_populate_descriptors(StHeader *hdr) noexcept {
    HL_ASSERT(hdr != nullptr);
    HL_ASSERT(hdr->header_json != nullptr);
    StCursor c = {hdr->header_json, hdr->header_len, 0u};
    st_skip_ws(&c);
    c.pos += 1u;
    st_skip_ws(&c);
    if (c.pos < c.len && c.buf[c.pos] == '}') {
        return STATUS_OK;
    }
    u32 idx = 0u;
    for (;;) {
        u32 koff = 0u;
        u32 klen = 0u;
        if (st_lex_string(&c, &koff, &klen) != STATUS_OK) {
            return STATUS_FORMAT_ERROR;
        }
        st_skip_ws(&c);
        c.pos += 1u;
        if (st_str_eq_lit(c.buf + koff, klen, "__metadata__")) {
            const Status sk = st_skip_json_value(&c);
            if (sk != STATUS_OK) {
                return sk;
            }
        } else {
            HL_ASSERT(idx < hdr->tensor_count);
            StTensorDesc *desc = &hdr->tensors[idx];
            std::memset(desc, 0, sizeof(*desc));
            desc->name_offset = koff;
            desc->name_len = klen;
            desc->name_hash = st_fnv1a_32(c.buf + koff, klen);
            const Status ts = st_parse_tensor_object(&c, hdr->payload_bytes, desc);
            if (ts != STATUS_OK) {
                return ts;
            }
            const Status hs = st_insert_hash_entry(hdr, idx);
            if (hs != STATUS_OK) {
                return hs;
            }
            idx += 1u;
        }
        st_skip_ws(&c);
        if (c.buf[c.pos] == '}') {
            break;
        }
        c.pos += 1u;
    }
    HL_ASSERT(idx == hdr->tensor_count);
    return STATUS_OK;
}

Status st_parse_header_json(
    const u8 *header_json,
    u64 header_len,
    u64 payload_bytes,
    Arena *arena,
    StHeader *out
) noexcept {
    if (header_json == nullptr || arena == nullptr || out == nullptr) {
        return STATUS_INVALID_ARG;
    }
    if (header_len < 2u || header_len > ST_MAX_HEADER_BYTES) {
        return STATUS_FORMAT_ERROR;
    }
    std::memset(out, 0, sizeof(*out));
    out->header_json = header_json;
    out->header_len = header_len;
    out->payload_offset = 8u + header_len;
    out->payload_bytes = payload_bytes;

    u32 count = 0u;
    const Status cs = st_count_tensors(header_json, header_len, &count);
    if (cs != STATUS_OK) {
        return cs;
    }
    if (count > 0x3FFFFFFFu) {
        return STATUS_ARENA_EXHAUSTED;
    }
    u32 cap = 16u;
    while (cap < count * 2u) {
        cap <<= 1u;
    }
    out->tensor_count = count;
    out->hash_cap = cap;

    const u64 mark = arena_checkpoint(arena);
    if (count > 0u) {
        const u64 t_bytes = static_cast<u64>(count) * sizeof(StTensorDesc);
        if (!arena_can_alloc_aligned(arena, t_bytes, 16u)) {
            return STATUS_ARENA_EXHAUSTED;
        }
        out->tensors = static_cast<StTensorDesc *>(arena_alloc_aligned(arena, t_bytes, 16u));
    }
    const u64 h_bytes = static_cast<u64>(cap) * sizeof(u32);
    if (!arena_can_alloc_aligned(arena, h_bytes, 16u)) {
        arena_rewind(arena, mark);
        return STATUS_ARENA_EXHAUSTED;
    }
    out->hash_slots = static_cast<u32 *>(arena_alloc_aligned(arena, h_bytes, 16u));

    const Status ps = st_populate_descriptors(out);
    if (ps != STATUS_OK) {
        arena_rewind(arena, mark);
        return ps;
    }
    const Status os = st_check_no_overlaps(out, arena);
    if (os != STATUS_OK) {
        arena_rewind(arena, mark);
        return os;
    }
    HL_ASSERT(is_power_of_two_u64(out->hash_cap));
    return STATUS_OK;
}

Status st_parse_buffer(
    const u8 *file_bytes,
    u64 file_size_bytes,
    Arena *arena,
    StHeader *out
) noexcept {
    if (file_bytes == nullptr || arena == nullptr || out == nullptr) {
        return STATUS_INVALID_ARG;
    }
    if (file_size_bytes < 8u) {
        return STATUS_TRUNCATED;
    }
    u64 header_len = 0u;
    std::memcpy(&header_len, file_bytes, sizeof(header_len));
    if (header_len < 2u || header_len > ST_MAX_HEADER_BYTES) {
        return STATUS_FORMAT_ERROR;
    }
    if (header_len > file_size_bytes - 8u) {
        return STATUS_TRUNCATED;
    }
    const u64 payload_bytes = file_size_bytes - 8u - header_len;
    HL_ASSERT(8u + header_len + payload_bytes == file_size_bytes);
    return st_parse_header_json(file_bytes + 8u, header_len, payload_bytes, arena, out);
}

bool st_find_tensor(
    const StHeader *hdr,
    const u8 *name,
    u32 name_len,
    u32 *idx_out
) noexcept {
    HL_ASSERT(hdr != nullptr);
    HL_ASSERT(idx_out != nullptr);
    if (hdr->tensor_count == 0u || hdr->hash_slots == nullptr ||
        name == nullptr || hdr->hash_cap == 0u) {
        return false;
    }
    const u32 h = st_fnv1a_32(name, name_len);
    const u32 mask = hdr->hash_cap - 1u;
    u32 slot = h & mask;
    for (u32 probe = 0u; probe < hdr->hash_cap; ++probe) {
        const u32 cur = hdr->hash_slots[slot];
        if (cur == 0u) {
            return false;
        }
        const StTensorDesc &d = hdr->tensors[cur - 1u];
        if (d.name_hash == h && d.name_len == name_len &&
            (name_len == 0u ||
             std::memcmp(hdr->header_json + d.name_offset, name, name_len) == 0)) {
            *idx_out = cur - 1u;
            return true;
        }
        slot = (slot + 1u) & mask;
    }
    return false;
}

bool st_find_tensor_with_suffix(
    const StHeader *hdr,
    const u8 *prefix,
    u32 prefix_len,
    const char *suffix,
    u32 *idx_out
) noexcept {
    HL_ASSERT(hdr != nullptr);
    HL_ASSERT(suffix != nullptr);
    HL_ASSERT(idx_out != nullptr);
    if (hdr->tensor_count == 0u || hdr->hash_slots == nullptr ||
        prefix == nullptr || hdr->hash_cap == 0u) {
        return false;
    }
    const u32 slen = static_cast<u32>(std::strlen(suffix));
    const u32 total_len = prefix_len + slen;
    u32 h = st_fnv1a_32(prefix, prefix_len);
    h = st_fnv1a_32_update(h, reinterpret_cast<const u8 *>(suffix), slen);
    const u32 mask = hdr->hash_cap - 1u;
    u32 slot = h & mask;
    for (u32 probe = 0u; probe < hdr->hash_cap; ++probe) {
        const u32 cur = hdr->hash_slots[slot];
        if (cur == 0u) {
            return false;
        }
        const StTensorDesc &d = hdr->tensors[cur - 1u];
        if (d.name_hash == h && d.name_len == total_len) {
            const u8 *p = hdr->header_json + d.name_offset;
            if ((prefix_len == 0u || std::memcmp(p, prefix, prefix_len) == 0) &&
                (slen == 0u || std::memcmp(p + prefix_len, suffix, slen) == 0)) {
                *idx_out = cur - 1u;
                return true;
            }
        }
        slot = (slot + 1u) & mask;
    }
    return false;
}

} // namespace hexlight
