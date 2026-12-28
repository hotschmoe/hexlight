// Pure-core Arena-backed Qwen4 ByteLevel BPE tokenizer loader, encoder, and decoder.

#include "qwen4_bpe.hpp"

#include <cstring>

namespace hexlight {

static u32 bpe_fnv1a(const u8 *p, u32 n) noexcept {
    HL_ASSERT(p != nullptr || n == 0u);
    u32 h = 2166136261u;
    for (u32 i = 0u; i < n; ++i) { h = (h ^ p[i]) * 16777619u; }
    HL_ASSERT(sizeof(h) == 4u);
    return h;
}

static u32 bpe_hash_pair(u32 a, u32 b) noexcept {
    u64 k = (static_cast<u64>(a) << 32u) | static_cast<u64>(b);
    k ^= k >> 33u;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33u;
    HL_ASSERT(sizeof(k) == 8u);
    return static_cast<u32>(k);
}

static u32 bpe_utf8_dec(const u8 *s, u32 len, u32 pos, u32 *cp_out) noexcept {
    HL_ASSERT(s != nullptr && pos < len && cp_out != nullptr);
    const u8 c0 = s[pos];
    if (c0 < 0x80u) { *cp_out = c0; return 1u; }
    if ((c0 & 0xE0u) == 0xC0u && pos + 1u < len) {
        *cp_out = ((static_cast<u32>(c0 & 0x1Fu)) << 6u) | (s[pos + 1u] & 0x3Fu);
        return 2u;
    }
    if ((c0 & 0xF0u) == 0xE0u && pos + 2u < len) {
        *cp_out = ((static_cast<u32>(c0 & 0x0Fu)) << 12u) |
            ((static_cast<u32>(s[pos + 1u] & 0x3Fu)) << 6u) | (s[pos + 2u] & 0x3Fu);
        return 3u;
    }
    if ((c0 & 0xF8u) == 0xF0u && pos + 3u < len) {
        *cp_out = ((static_cast<u32>(c0 & 0x07u)) << 18u) |
            ((static_cast<u32>(s[pos + 1u] & 0x3Fu)) << 12u) |
            ((static_cast<u32>(s[pos + 2u] & 0x3Fu)) << 6u) | (s[pos + 3u] & 0x3Fu);
        return 4u;
    }
    *cp_out = c0;
    return 1u;
}

static u32 bpe_utf8_enc(u32 cp, u8 *dst, u32 cap) noexcept {
    HL_ASSERT(dst != nullptr && cap >= 4u);
    if (cp < 0x80u) { dst[0] = static_cast<u8>(cp); return 1u; }
    if (cp < 0x800u) {
        dst[0] = static_cast<u8>(0xC0u | (cp >> 6u));
        dst[1] = static_cast<u8>(0x80u | (cp & 0x3Fu));
        return 2u;
    }
    if (cp < 0x10000u) {
        dst[0] = static_cast<u8>(0xE0u | (cp >> 12u));
        dst[1] = static_cast<u8>(0x80u | ((cp >> 6u) & 0x3Fu));
        dst[2] = static_cast<u8>(0x80u | (cp & 0x3Fu));
        return 3u;
    }
    HL_ASSERT(cp <= 0x10FFFFu);
    dst[0] = static_cast<u8>(0xF0u | (cp >> 18u));
    dst[1] = static_cast<u8>(0x80u | ((cp >> 12u) & 0x3Fu));
    dst[2] = static_cast<u8>(0x80u | ((cp >> 6u) & 0x3Fu));
    dst[3] = static_cast<u8>(0x80u | (cp & 0x3Fu));
    return 4u;
}

static void bpe_skip_ws(const u8 *j, u64 len, u64 *pos) noexcept {
    HL_ASSERT(j != nullptr && pos != nullptr);
    u64 p = *pos;
    while (p < len && (j[p] == ' ' || j[p] == '\t' || j[p] == '\n' || j[p] == '\r')) { ++p; }
    *pos = p;
    HL_ASSERT(p <= len);
}

static bool bpe_hex4(const u8 *s, u32 *v_out) noexcept {
    HL_ASSERT(s != nullptr && v_out != nullptr);
    u32 v = 0u;
    for (u32 i = 0u; i < 4u; ++i) {
        const u8 c = s[i];
        v <<= 4u;
        if (c >= '0' && c <= '9') { v |= static_cast<u32>(c - '0'); }
        else if (c >= 'a' && c <= 'f') { v |= static_cast<u32>(c - 'a' + 10u); }
        else if (c >= 'A' && c <= 'F') { v |= static_cast<u32>(c - 'A' + 10u); }
        else { return false; }
    }
    HL_ASSERT(v <= 0xFFFFu);
    *v_out = v;
    return true;
}

static bool bpe_read_json_str(
    const u8 *j,
    u64 len,
    u64 *pos,
    u8 *out,
    u32 cap,
    u32 *out_len
) noexcept {
    HL_ASSERT(j != nullptr && pos != nullptr && out != nullptr && out_len != nullptr);
    u64 p = *pos;
    if (p >= len || j[p] != '"') { return false; }
    ++p;
    u32 o = 0u;
    while (p < len && j[p] != '"') {
        if (j[p] == '\\') {
            if (++p >= len) { return false; }
            const u8 esc = j[p++];
            if (esc == 'u') {
                u32 u1 = 0u;
                if (p + 4ULL > len || !bpe_hex4(j + p, &u1)) { return false; }
                p += 4ULL;
                if (u1 >= 0xD800u && u1 <= 0xDBFFu && p + 6ULL <= len &&
                    j[p] == '\\' && j[p + 1ULL] == 'u') {
                    u32 u2 = 0u;
                    if (bpe_hex4(j + p + 2ULL, &u2) && u2 >= 0xDC00u && u2 <= 0xDFFFu) {
                        u1 = 0x10000u + (((u1 - 0xD800u) << 10u) | (u2 - 0xDC00u));
                        p += 6ULL;
                    }
                }
                if (o + 4u >= cap) { return false; }
                o += bpe_utf8_enc(u1, out + o, cap - o);
            } else {
                if (o + 1u >= cap) { return false; }
                u8 ch = esc;
                if (esc == 'n') { ch = '\n'; }
                else if (esc == 'r') { ch = '\r'; }
                else if (esc == 't') { ch = '\t'; }
                else if (esc == 'b') { ch = '\b'; }
                else if (esc == 'f') { ch = '\f'; }
                out[o++] = ch;
            }
        } else {
            if (o + 1u >= cap) { return false; }
            out[o++] = j[p++];
        }
    }
    if (p >= len || j[p] != '"') { return false; }
    *pos = p + 1ULL;
    *out_len = o;
    HL_ASSERT(o < cap);
    return true;
}

static bool bpe_read_json_u64(const u8 *j, u64 len, u64 *pos, u64 *v_out) noexcept {
    HL_ASSERT(j != nullptr && pos != nullptr && v_out != nullptr);
    u64 p = *pos, v = 0ULL;
    u32 d = 0u;
    while (p < len && j[p] >= '0' && j[p] <= '9') {
        v = v * 10ULL + static_cast<u64>(j[p++] - '0');
        ++d;
    }
    *pos = p;
    *v_out = v;
    HL_ASSERT(*pos <= len);
    return d > 0u;
}

static bool bpe_skip_json_val(const u8 *j, u64 len, u64 *pos) noexcept {
    HL_ASSERT(j != nullptr && pos != nullptr);
    bpe_skip_ws(j, len, pos);
    u64 p = *pos;
    if (p >= len) { return false; }
    if (j[p] == '"') {
        ++p;
        while (p < len && j[p] != '"') {
            p += (j[p] == '\\' && p + 1ULL < len) ? 2ULL : 1ULL;
        }
        if (p >= len) { return false; }
        *pos = p + 1ULL;
        return true;
    }
    if (j[p] != '{' && j[p] != '[') {
        while (p < len && j[p] != ',' && j[p] != '}' && j[p] != ']' &&
               j[p] != ' ' && j[p] != '\t' && j[p] != '\n' && j[p] != '\r') { ++p; }
        const bool moved = (p > *pos);
        *pos = p;
        return moved;
    }
    u32 depth = 0u;
    while (p < len) {
        if (j[p] == '"') {
            ++p;
            while (p < len && j[p] != '"') {
                p += (j[p] == '\\' && p + 1ULL < len) ? 2ULL : 1ULL;
            }
            if (p >= len) { return false; }
            ++p;
            continue;
        }
        if (j[p] == '{' || j[p] == '[') { ++depth; }
        else if (j[p] == '}' || j[p] == ']') {
            if (depth == 0u || --depth == 0u) { *pos = p + 1ULL; return true; }
        }
        ++p;
    }
    HL_ASSERT(depth == 0u);
    return false;
}

static void bpe_build_cp_to_byte(u16 cp_to_byte[512]) noexcept {
    HL_ASSERT(cp_to_byte != nullptr);
    for (u32 i = 0u; i < 512u; ++i) { cp_to_byte[i] = 0xFFFFu; }
    u32 n = 0u;
    for (u32 b = 0u; b < 256u; ++b) {
        const bool keep = (b >= 33u && b <= 126u) || (b >= 161u && b <= 172u) || (b >= 174u);
        if (keep) { cp_to_byte[b] = static_cast<u16>(b); }
        else { cp_to_byte[256u + n++] = static_cast<u16>(b); }
    }
    HL_ASSERT(n == 68u);
}

static bool bpe_vocab_insert(
    Qwen4Bpe *bpe,
    const u8 *key,
    u32 klen,
    u32 id,
    const u16 cp_to_byte[512]
) noexcept {
    HL_ASSERT(bpe != nullptr && key != nullptr && cp_to_byte != nullptr);
    if (id >= bpe->vocab_count || klen == 0u || klen > 512u) { return false; }
    if (bpe->key_pool_used + klen > QWEN4_BPE_KEY_POOL_BYTES) { return false; }
    const u32 koff = bpe->key_pool_used;
    std::memcpy(bpe->key_pool + koff, key, klen);
    bpe->key_pool_used += klen;
    bpe->piece_off[id] = koff;
    bpe->piece_len[id] = static_cast<u16>(klen);
    const u32 doff = bpe->dec_pool_used;
    u32 dlen = 0u;
    for (u32 p = 0u; p < klen;) {
        u32 cp = 0u;
        p += bpe_utf8_dec(key, klen, p, &cp);
        if (cp >= 512u || cp_to_byte[cp] == 0xFFFFu ||
            doff + dlen >= QWEN4_BPE_DEC_POOL_BYTES) {
            return false;
        }
        bpe->dec_pool[doff + dlen++] = static_cast<u8>(cp_to_byte[cp]);
    }
    bpe->dec_off[id] = doff;
    bpe->dec_len[id] = static_cast<u16>(dlen);
    bpe->dec_pool_used += dlen;
    if (dlen == 1u) { bpe->byte_to_id[bpe->dec_pool[doff]] = id; }
    const u32 h = bpe_fnv1a(key, klen);
    const u32 mask = QWEN4_BPE_VOCAB_HT_CAP - 1u;
    u32 idx = h & mask;
    while (bpe->vocab_ht[idx].id != QWEN4_BPE_EMPTY) { idx = (idx + 1u) & mask; }
    bpe->vocab_ht[idx] = {h, id};
    return true;
}

static u32 bpe_vocab_find(const Qwen4Bpe *bpe, const u8 *key, u32 klen) noexcept {
    HL_ASSERT(bpe != nullptr && key != nullptr && bpe->vocab_ht != nullptr);
    const u32 h = bpe_fnv1a(key, klen);
    const u32 mask = QWEN4_BPE_VOCAB_HT_CAP - 1u;
    u32 idx = h & mask;
    while (bpe->vocab_ht[idx].id != QWEN4_BPE_EMPTY) {
        const u32 id = bpe->vocab_ht[idx].id;
        if (bpe->vocab_ht[idx].hash == h && bpe->piece_len[id] == klen &&
            std::memcmp(bpe->key_pool + bpe->piece_off[id], key, klen) == 0) {
            return id;
        }
        idx = (idx + 1u) & mask;
    }
    HL_ASSERT(klen <= 1024u);
    return QWEN4_BPE_EMPTY;
}

static void bpe_merge_insert(Qwen4Bpe *bpe, u32 a, u32 b, u32 rank, u32 merged) noexcept {
    HL_ASSERT(bpe != nullptr && bpe->merge_ht != nullptr);
    HL_ASSERT(a != QWEN4_BPE_EMPTY && b != QWEN4_BPE_EMPTY && merged != QWEN4_BPE_EMPTY);
    const u32 mask = QWEN4_BPE_MERGE_HT_CAP - 1u;
    u32 idx = bpe_hash_pair(a, b) & mask;
    while (bpe->merge_ht[idx].rank != QWEN4_BPE_EMPTY) {
        if (bpe->merge_ht[idx].a == a && bpe->merge_ht[idx].b == b) { return; }
        idx = (idx + 1u) & mask;
    }
    bpe->merge_ht[idx] = {a, b, rank, merged};
}

static bool bpe_parse_added_item(const u8 *j, u64 len, u64 *pos, Qwen4Bpe *out) noexcept {
    HL_ASSERT(j != nullptr && pos != nullptr && out != nullptr);
    bpe_skip_ws(j, len, pos);
    if (*pos >= len || j[*pos] != '{') { return false; }
    *pos += 1ULL;
    u64 id = 0ULL;
    bool has_id = false, has_txt = false, spec = false;
    u8 kbuf[64] = {}, txt[64] = {};
    u32 klen = 0u, tlen = 0u;
    for (;;) {
        bpe_skip_ws(j, len, pos);
        if (*pos < len && j[*pos] == '}') { *pos += 1ULL; break; }
        if (!bpe_read_json_str(j, len, pos, kbuf, sizeof(kbuf), &klen)) { return false; }
        bpe_skip_ws(j, len, pos);
        if (*pos >= len || j[*pos] != ':') { return false; }
        *pos += 1ULL;
        bpe_skip_ws(j, len, pos);
        if (klen == 2u && std::memcmp(kbuf, "id", 2u) == 0) {
            if (!bpe_read_json_u64(j, len, pos, &id)) { return false; }
            has_id = true;
        } else if (klen == 7u && std::memcmp(kbuf, "content", 7u) == 0) {
            if (!bpe_read_json_str(j, len, pos, txt, sizeof(txt), &tlen)) { return false; }
            has_txt = true;
        } else if (klen == 7u && std::memcmp(kbuf, "special", 7u) == 0) {
            spec = (*pos + 4ULL <= len && std::memcmp(j + *pos, "true", 4u) == 0);
            if (!bpe_skip_json_val(j, len, pos)) { return false; }
        } else if (!bpe_skip_json_val(j, len, pos)) { return false; }
        bpe_skip_ws(j, len, pos);
        if (*pos < len && j[*pos] == ',') { *pos += 1ULL; }
    }
    if (has_id && has_txt && tlen > 0u && tlen < 32u && out->added_count < QWEN4_BPE_MAX_ADDED) {
        Qwen4BpeAddedTok &at = out->added[out->added_count++];
        at.id = static_cast<u32>(id);
        at.len = static_cast<u16>(tlen);
        at.special = spec ? 1u : 0u;
        std::memcpy(at.text, txt, tlen);
        at.text[tlen] = '\0';
        if (id >= out->max_token_id) { out->max_token_id = static_cast<u32>(id) + 1u; }
    }
    return true;
}

static bool bpe_parse_added_arr(const u8 *j, u64 len, u64 *pos, Qwen4Bpe *out) noexcept {
    HL_ASSERT(j != nullptr && pos != nullptr && out != nullptr);
    bpe_skip_ws(j, len, pos);
    if (*pos >= len || j[*pos] != '[') { return false; }
    *pos += 1ULL;
    for (;;) {
        bpe_skip_ws(j, len, pos);
        if (*pos >= len) { return false; }
        if (j[*pos] == ']') { *pos += 1ULL; return true; }
        if (!bpe_parse_added_item(j, len, pos, out)) { return false; }
        bpe_skip_ws(j, len, pos);
        if (*pos < len && j[*pos] == ',') { *pos += 1ULL; }
    }
}

static bool bpe_parse_vocab_obj(
    const u8 *j,
    u64 len,
    u64 *pos,
    const u16 cp_to_byte[512],
    Qwen4Bpe *out
) noexcept {
    HL_ASSERT(j != nullptr && pos != nullptr && out != nullptr);
    bpe_skip_ws(j, len, pos);
    if (*pos >= len || j[*pos] != '{') { return false; }
    *pos += 1ULL;
    u8 kbuf[512] = {};
    u32 klen = 0u;
    for (;;) {
        bpe_skip_ws(j, len, pos);
        if (*pos >= len) { return false; }
        if (j[*pos] == '}') { *pos += 1ULL; return true; }
        if (!bpe_read_json_str(j, len, pos, kbuf, sizeof(kbuf), &klen)) { return false; }
        bpe_skip_ws(j, len, pos);
        if (*pos >= len || j[*pos] != ':') { return false; }
        *pos += 1ULL;
        bpe_skip_ws(j, len, pos);
        u64 id = 0ULL;
        if (!bpe_read_json_u64(j, len, pos, &id) ||
            !bpe_vocab_insert(out, kbuf, klen, static_cast<u32>(id), cp_to_byte)) {
            return false;
        }
        if (static_cast<u32>(id) + 1u > out->max_token_id) {
            out->max_token_id = static_cast<u32>(id) + 1u;
        }
        bpe_skip_ws(j, len, pos);
        if (*pos < len && j[*pos] == ',') { *pos += 1ULL; }
    }
}

static bool bpe_parse_merges_arr(const u8 *j, u64 len, u64 *pos, Qwen4Bpe *out) noexcept {
    HL_ASSERT(j != nullptr && pos != nullptr && out != nullptr);
    bpe_skip_ws(j, len, pos);
    if (*pos >= len || j[*pos] != '[') { return false; }
    *pos += 1ULL;
    u8 mbuf[1024] = {};
    u32 mlen = 0u, rank = 0u;
    for (;;) {
        bpe_skip_ws(j, len, pos);
        if (*pos >= len) { return false; }
        if (j[*pos] == ']') { *pos += 1ULL; out->merge_count = rank; return true; }
        if (j[*pos] == '"') {
            if (!bpe_read_json_str(j, len, pos, mbuf, sizeof(mbuf), &mlen)) { return false; }
            u32 sp = 0u;
            while (sp < mlen && mbuf[sp] != ' ') { ++sp; }
            if (sp == 0u || sp + 1u >= mlen) { return false; }
            const u32 ida = bpe_vocab_find(out, mbuf, sp);
            const u32 idb = bpe_vocab_find(out, mbuf + sp + 1u, mlen - sp - 1u);
            std::memmove(mbuf + sp, mbuf + sp + 1u, mlen - sp - 1u);
            const u32 idm = bpe_vocab_find(out, mbuf, mlen - 1u);
            if (ida == QWEN4_BPE_EMPTY || idb == QWEN4_BPE_EMPTY || idm == QWEN4_BPE_EMPTY) {
                return false;
            }
            bpe_merge_insert(out, ida, idb, rank++, idm);
        } else if (!bpe_skip_json_val(j, len, pos)) {
            return false;
        }
        bpe_skip_ws(j, len, pos);
        if (*pos < len && j[*pos] == ',') { *pos += 1ULL; }
    }
}

static bool bpe_parse_model_obj(
    const u8 *j,
    u64 len,
    u64 *pos,
    const u16 cp_to_byte[512],
    Qwen4Bpe *out
) noexcept {
    HL_ASSERT(j != nullptr && pos != nullptr && out != nullptr);
    bpe_skip_ws(j, len, pos);
    if (*pos >= len || j[*pos] != '{') { return false; }
    *pos += 1ULL;
    u8 kbuf[64] = {};
    u32 klen = 0u;
    bool got_v = false, got_m = false;
    for (;;) {
        bpe_skip_ws(j, len, pos);
        if (*pos >= len) { return false; }
        if (j[*pos] == '}') { *pos += 1ULL; return got_v && got_m; }
        if (!bpe_read_json_str(j, len, pos, kbuf, sizeof(kbuf), &klen)) { return false; }
        bpe_skip_ws(j, len, pos);
        if (*pos >= len || j[*pos] != ':') { return false; }
        *pos += 1ULL;
        bpe_skip_ws(j, len, pos);
        if (klen == 5u && std::memcmp(kbuf, "vocab", 5u) == 0) {
            if (!bpe_parse_vocab_obj(j, len, pos, cp_to_byte, out)) { return false; }
            got_v = true;
        } else if (klen == 6u && std::memcmp(kbuf, "merges", 6u) == 0) {
            if (!bpe_parse_merges_arr(j, len, pos, out)) { return false; }
            got_m = true;
        } else if (!bpe_skip_json_val(j, len, pos)) { return false; }
        bpe_skip_ws(j, len, pos);
        if (*pos < len && j[*pos] == ',') { *pos += 1ULL; }
    }
}

static bool bpe_alloc_tables(Arena *arena, Qwen4Bpe *out) noexcept {
    HL_ASSERT(arena != nullptr && out != nullptr);
    HL_ASSERT(QWEN4_BPE_VOCAB_HT_CAP >= QWEN4_BPE_MAX_VOCAB);
    out->vocab_count = QWEN4_BPE_MAX_VOCAB;
    out->piece_off = static_cast<u32 *>(
        arena_alloc_aligned(arena, QWEN4_BPE_MAX_VOCAB * sizeof(u32), 64u));
    out->piece_len = static_cast<u16 *>(
        arena_alloc_aligned(arena, QWEN4_BPE_MAX_VOCAB * sizeof(u16), 64u));
    out->dec_off = static_cast<u32 *>(
        arena_alloc_aligned(arena, QWEN4_BPE_MAX_VOCAB * sizeof(u32), 64u));
    out->dec_len = static_cast<u16 *>(
        arena_alloc_aligned(arena, QWEN4_BPE_MAX_VOCAB * sizeof(u16), 64u));
    out->key_pool = static_cast<u8 *>(
        arena_alloc_aligned(arena, QWEN4_BPE_KEY_POOL_BYTES, 64u));
    out->dec_pool = static_cast<u8 *>(
        arena_alloc_aligned(arena, QWEN4_BPE_DEC_POOL_BYTES, 64u));
    out->vocab_ht = static_cast<Qwen4BpeVocabSlot *>(
        arena_alloc_aligned(arena, QWEN4_BPE_VOCAB_HT_CAP * sizeof(Qwen4BpeVocabSlot), 64u));
    out->merge_ht = static_cast<Qwen4BpeMergeSlot *>(
        arena_alloc_aligned(arena, QWEN4_BPE_MERGE_HT_CAP * sizeof(Qwen4BpeMergeSlot), 64u));
    if (!out->piece_off || !out->piece_len || !out->dec_off || !out->dec_len ||
        !out->key_pool || !out->dec_pool || !out->vocab_ht || !out->merge_ht) {
        return false;
    }
    std::memset(out->vocab_ht, 0xFF, QWEN4_BPE_VOCAB_HT_CAP * sizeof(Qwen4BpeVocabSlot));
    std::memset(out->merge_ht, 0xFF, QWEN4_BPE_MERGE_HT_CAP * sizeof(Qwen4BpeMergeSlot));
    for (u32 i = 0u; i < 256u; ++i) { out->byte_to_id[i] = QWEN4_BPE_EMPTY; }
    return true;
}

static void bpe_bind_control_ids(Qwen4Bpe *out) noexcept {
    HL_ASSERT(out != nullptr);
    for (u32 i = 0u; i < out->added_count; ++i) {
        const Qwen4BpeAddedTok &a = out->added[i];
        if (std::strcmp(a.text, "<|endoftext|>") == 0) { out->eos_id = a.id; }
        else if (std::strcmp(a.text, "<|im_start|>") == 0) { out->im_start_id = a.id; }
        else if (std::strcmp(a.text, "<|im_end|>") == 0) { out->im_end_id = a.id; }
        else if (std::strcmp(a.text, "<think>") == 0) { out->think_open_id = a.id; }
        else if (std::strcmp(a.text, "</think>") == 0) { out->think_close_id = a.id; }
        else if (std::strcmp(a.text, "<tool_call>") == 0) { out->tool_open_id = a.id; }
        else if (std::strcmp(a.text, "</tool_call>") == 0) { out->tool_close_id = a.id; }
    }
    HL_ASSERT(out->max_token_id <= QWEN4_BPE_MAX_VOCAB);
}

Status qwen4_bpe_load_json(
    const u8 *json,
    u64 json_len,
    Arena *arena,
    Qwen4Bpe *out
) noexcept {
    if (json == nullptr || arena == nullptr || out == nullptr || json_len < 16ULL) {
        return STATUS_INVALID_ARG;
    }
    std::memset(out, 0, sizeof(*out));
    if (!bpe_alloc_tables(arena, out)) { return STATUS_ARENA_EXHAUSTED; }
    u16 cp_to_byte[512] = {};
    bpe_build_cp_to_byte(cp_to_byte);
    u64 pos = 0ULL;
    bpe_skip_ws(json, json_len, &pos);
    if (pos >= json_len || json[pos++] != '{') { return STATUS_FORMAT_ERROR; }
    u8 kbuf[64] = {};
    u32 klen = 0u;
    bool got_m = false;
    for (;;) {
        bpe_skip_ws(json, json_len, &pos);
        if (pos >= json_len) { return STATUS_FORMAT_ERROR; }
        if (json[pos] == '}') { break; }
        if (!bpe_read_json_str(json, json_len, &pos, kbuf, sizeof(kbuf), &klen)) {
            return STATUS_FORMAT_ERROR;
        }
        bpe_skip_ws(json, json_len, &pos);
        if (pos >= json_len || json[pos++] != ':') { return STATUS_FORMAT_ERROR; }
        if (klen == 12u && std::memcmp(kbuf, "added_tokens", 12u) == 0) {
            if (!bpe_parse_added_arr(json, json_len, &pos, out)) { return STATUS_FORMAT_ERROR; }
        } else if (klen == 5u && std::memcmp(kbuf, "model", 5u) == 0) {
            if (!bpe_parse_model_obj(json, json_len, &pos, cp_to_byte, out)) {
                return STATUS_FORMAT_ERROR;
            }
            got_m = true;
        } else if (!bpe_skip_json_val(json, json_len, &pos)) {
            return STATUS_FORMAT_ERROR;
        }
        bpe_skip_ws(json, json_len, &pos);
        if (pos < json_len && json[pos] == ',') { ++pos; }
    }
    if (!got_m) { return STATUS_FORMAT_ERROR; }
    for (u32 b = 0u; b < 256u; ++b) {
        if (out->byte_to_id[b] == QWEN4_BPE_EMPTY) { return STATUS_FORMAT_ERROR; }
    }
    bpe_bind_control_ids(out);
    HL_ASSERT(out->key_pool_used <= QWEN4_BPE_KEY_POOL_BYTES);
    HL_ASSERT(out->dec_pool_used <= QWEN4_BPE_DEC_POOL_BYTES);
    out->loaded = true;
    return STATUS_OK;
}

static bool bpe_is_ws(u32 cp) noexcept {
    HL_ASSERT(cp <= 0x10FFFFu);
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
        cp == 0xA0u || (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x3000u;
}

static bool bpe_is_digit(u32 cp) noexcept {
    HL_ASSERT(cp <= 0x10FFFFu);
    return (cp >= '0' && cp <= '9') || (cp >= 0x0660u && cp <= 0x0669u) ||
        (cp >= 0xFF10u && cp <= 0xFF19u);
}

static bool bpe_is_letter(u32 cp) noexcept {
    HL_ASSERT(cp <= 0x10FFFFu);
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) { return true; }
    if (cp < 0x80u || cp == 0x3000u) { return false; }
    if (cp >= 0x3001u && cp <= 0x303Fu) { return false; }
    if (cp >= 0xFF01u && cp <= 0xFF0Fu) { return false; }
    return (cp >= 0xC0u && cp <= 0x2B8u && cp != 0xD7u && cp != 0xF7u) ||
        (cp >= 0x300u && cp <= 0x1FFFu) || (cp >= 0x2C00u && cp <= 0xFFEFu);
}

static u32 bpe_match_contraction(const u8 *s, u32 len, u32 p) noexcept {
    HL_ASSERT(s != nullptr && p < len);
    if (s[p] != '\'' || p + 1u >= len) { return 0u; }
    const u8 c1 = static_cast<u8>((s[p + 1u] >= 'A' && s[p + 1u] <= 'Z')
        ? (s[p + 1u] + 32u) : s[p + 1u]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { return 2u; }
    if (p + 2u < len) {
        const u8 c2 = static_cast<u8>((s[p + 2u] >= 'A' && s[p + 2u] <= 'Z')
            ? (s[p + 2u] + 32u) : s[p + 2u]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return 3u;
        }
    }
    HL_ASSERT(s[p] == '\'');
    return 0u;
}

static u32 bpe_next_piece(const u8 *s, u32 len, u32 start) noexcept {
    HL_ASSERT(s != nullptr && start < len);
    const u32 clen = bpe_match_contraction(s, len, start);
    if (clen > 0u) { return clen; }
    u32 cp0 = 0u, n0 = bpe_utf8_dec(s, len, start, &cp0);
    HL_ASSERT(n0 >= 1u && start + n0 <= len);
    if (bpe_is_letter(cp0)) {
        u32 q = start + n0;
        while (q < len) {
            u32 cp = 0u, n = bpe_utf8_dec(s, len, q, &cp);
            if (!bpe_is_letter(cp)) { break; }
            q += n;
        }
        return q - start;
    }
    if (cp0 != '\r' && cp0 != '\n' && !bpe_is_digit(cp0) && start + n0 < len) {
        u32 cp1 = 0u, n1 = bpe_utf8_dec(s, len, start + n0, &cp1);
        if (bpe_is_letter(cp1)) {
            u32 q = start + n0 + n1;
            while (q < len) {
                u32 cp = 0u, n = bpe_utf8_dec(s, len, q, &cp);
                if (!bpe_is_letter(cp)) { break; }
                q += n;
            }
            return q - start;
        }
    }
    if (bpe_is_digit(cp0)) { return n0; }
    if (!bpe_is_ws(cp0)) {
        u32 q = start + n0;
        while (q < len) {
            u32 cp = 0u, n = bpe_utf8_dec(s, len, q, &cp);
            if (bpe_is_ws(cp) || bpe_is_letter(cp) || bpe_is_digit(cp)) { break; }
            q += n;
        }
        while (q < len && (s[q] == '\r' || s[q] == '\n')) { ++q; }
        return q - start;
    }
    if (cp0 == ' ' && start + 1u < len) {
        u32 cp1 = 0u, n1 = bpe_utf8_dec(s, len, start + 1u, &cp1);
        if (!bpe_is_ws(cp1) && !bpe_is_letter(cp1) && !bpe_is_digit(cp1)) {
            u32 q = start + 1u + n1;
            while (q < len) {
                u32 cp = 0u, n = bpe_utf8_dec(s, len, q, &cp);
                if (bpe_is_ws(cp) || bpe_is_letter(cp) || bpe_is_digit(cp)) { break; }
                q += n;
            }
            while (q < len && (s[q] == '\r' || s[q] == '\n')) { ++q; }
            return q - start;
        }
    }
    u32 q = start, last_nl = start, last_ws = start;
    while (q < len) {
        u32 cp = 0u, n = bpe_utf8_dec(s, len, q, &cp);
        if (!bpe_is_ws(cp)) { break; }
        last_ws = q;
        q += n;
        if (cp == '\r' || cp == '\n') { last_nl = q; }
    }
    if (last_nl > start) { return last_nl - start; }
    if (q < len && last_ws > start) { return last_ws - start; }
    return q - start;
}

static bool bpe_find_merge(
    const Qwen4Bpe *bpe,
    u32 a,
    u32 b,
    u32 *rank_out,
    u32 *merged_out
) noexcept {
    HL_ASSERT(bpe != nullptr && rank_out != nullptr && merged_out != nullptr);
    const u32 mask = QWEN4_BPE_MERGE_HT_CAP - 1u;
    u32 idx = bpe_hash_pair(a, b) & mask;
    while (bpe->merge_ht[idx].rank != QWEN4_BPE_EMPTY) {
        const Qwen4BpeMergeSlot &s = bpe->merge_ht[idx];
        if (s.a == a && s.b == b) { *rank_out = s.rank; *merged_out = s.merged; return true; }
        idx = (idx + 1u) & mask;
    }
    HL_ASSERT(idx < QWEN4_BPE_MERGE_HT_CAP);
    return false;
}

static u32 bpe_encode_piece_bytes(
    const Qwen4Bpe *bpe,
    const u8 *p,
    u32 plen,
    u32 *ids_out,
    u32 max_ids
) noexcept {
    HL_ASSERT(bpe != nullptr && p != nullptr && plen > 0u && ids_out != nullptr);
    HL_ASSERT(plen <= 256u);
    u32 syms[256] = {};
    for (u32 i = 0u; i < plen; ++i) { syms[i] = bpe->byte_to_id[p[i]]; }
    u32 n = plen;
    while (n > 1u) {
        u32 best_rank = QWEN4_BPE_EMPTY, best_pos = 0u, best_merged = 0u;
        for (u32 i = 0u; i + 1u < n; ++i) {
            u32 r = 0u, m = 0u;
            if (bpe_find_merge(bpe, syms[i], syms[i + 1u], &r, &m) && r < best_rank) {
                best_rank = r;
                best_pos = i;
                best_merged = m;
            }
        }
        if (best_rank == QWEN4_BPE_EMPTY) { break; }
        syms[best_pos] = best_merged;
        for (u32 j = best_pos + 1u; j + 1u < n; ++j) { syms[j] = syms[j + 1u]; }
        --n;
    }
    const u32 wr = (n < max_ids) ? n : max_ids;
    for (u32 i = 0u; i < wr; ++i) { ids_out[i] = syms[i]; }
    HL_ASSERT(wr <= n);
    return wr;
}

static u32 bpe_encode_plain(
    const Qwen4Bpe *bpe,
    const u8 *s,
    u32 len,
    u32 *ids_out,
    u32 max_ids
) noexcept {
    HL_ASSERT(bpe != nullptr && (s != nullptr || len == 0u) && ids_out != nullptr);
    u32 out = 0u, pos = 0u;
    while (pos < len && out < max_ids) {
        const u32 plen = bpe_next_piece(s, len, pos);
        HL_ASSERT(plen > 0u && pos + plen <= len);
        for (u32 sub = 0u; sub < plen && out < max_ids; sub += 256u) {
            const u32 c = (plen - sub > 256u) ? 256u : (plen - sub);
            out += bpe_encode_piece_bytes(bpe, s + pos + sub, c, ids_out + out, max_ids - out);
        }
        pos += plen;
    }
    HL_ASSERT(out <= max_ids);
    return out;
}

u32 qwen4_bpe_encode_segment(
    const Qwen4Bpe *bpe,
    const char *text,
    u32 len,
    bool allow_special,
    u32 *ids_out,
    u32 max_ids
) noexcept {
    HL_ASSERT(bpe != nullptr && bpe->loaded && ids_out != nullptr);
    if (text == nullptr || len == 0u || max_ids == 0u) { return 0u; }
    const auto *s = reinterpret_cast<const u8 *>(text);
    if (!allow_special || bpe->added_count == 0u) {
        const u32 n_plain = bpe_encode_plain(bpe, s, len, ids_out, max_ids);
        HL_ASSERT(n_plain <= max_ids);
        return n_plain;
    }
    u32 out = 0u, pos = 0u;
    while (pos < len && out < max_ids) {
        u32 hit_pos = len, hit_idx = QWEN4_BPE_EMPTY;
        for (u32 p = pos; p < len && hit_idx == QWEN4_BPE_EMPTY; ++p) {
            for (u32 a = 0u; a < bpe->added_count; ++a) {
                const Qwen4BpeAddedTok &at = bpe->added[a];
                if (at.len > 0u && p + at.len <= len &&
                    std::memcmp(s + p, at.text, at.len) == 0) {
                    if (hit_idx == QWEN4_BPE_EMPTY || at.len > bpe->added[hit_idx].len) {
                        hit_pos = p;
                        hit_idx = a;
                    }
                }
            }
        }
        if (hit_pos > pos) {
            out += bpe_encode_plain(bpe, s + pos, hit_pos - pos, ids_out + out, max_ids - out);
        }
        if (hit_idx != QWEN4_BPE_EMPTY && out < max_ids) {
            ids_out[out++] = bpe->added[hit_idx].id;
            pos = hit_pos + bpe->added[hit_idx].len;
        } else {
            pos = hit_pos;
        }
    }
    HL_ASSERT(out <= max_ids);
    return out;
}

u32 qwen4_bpe_decode_piece(
    const Qwen4Bpe *bpe,
    u32 tok_id,
    char *out,
    u32 out_cap
) noexcept {
    HL_ASSERT(bpe != nullptr && bpe->loaded && out != nullptr);
    if (out_cap == 0u) { return 0u; }
    for (u32 a = 0u; a < bpe->added_count; ++a) {
        if (bpe->added[a].id == tok_id) {
            const u32 cp = (bpe->added[a].len < out_cap) ? bpe->added[a].len : out_cap;
            std::memcpy(out, bpe->added[a].text, cp);
            HL_ASSERT(cp <= out_cap);
            return cp;
        }
    }
    if (tok_id < bpe->vocab_count && bpe->dec_len[tok_id] > 0u) {
        const u32 n = bpe->dec_len[tok_id];
        const u32 cp = (n < out_cap) ? n : out_cap;
        std::memcpy(out, bpe->dec_pool + bpe->dec_off[tok_id], cp);
        HL_ASSERT(cp <= out_cap);
        return cp;
    }
    return 0u;
}

} // namespace hexlight
