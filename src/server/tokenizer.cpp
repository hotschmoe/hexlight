// Zero-allocation byte-level + optional vocab tokenizer implementation.

#include "tokenizer.hpp"

#include <cstring>

namespace hexlight {

void hl_tok_init_byte(HlTokenizer *tok, u32 vocab_size) noexcept {
    HL_ASSERT(tok != nullptr && vocab_size >= 256u);
    std::memset(tok, 0, sizeof(*tok));
    tok->vocab_size = (vocab_size > HL_TOK_MAX_CUSTOM) ? HL_TOK_MAX_CUSTOM : vocab_size;
    tok->bos_token_id = (vocab_size >= 256u) ? 1u : 0u;
    tok->eos_token_id = (vocab_size >= 256u) ? 2u : 0u;
    tok->im_start_id = (vocab_size >= 256u) ? 3u : 0u;
    tok->im_end_id = (vocab_size >= 256u) ? 4u : 0u;
    for (u32 i = 0u; i < 256u; ++i) {
        tok->pieces[i][0] = static_cast<char>(static_cast<u8>(i));
        tok->piece_lens[i] = 1u;
    }
    HL_ASSERT(tok->vocab_size >= 256u);
}

Status hl_tok_load_lines(
    HlTokenizer *tok,
    const u8 *buf,
    u64 bytes_len
) noexcept {
    if (tok == nullptr || buf == nullptr || bytes_len == 0ULL) {
        return STATUS_INVALID_ARG;
    }
    hl_tok_init_byte(tok, HL_TOK_MAX_CUSTOM);
    HL_ASSERT(tok->vocab_size >= 256u);
    u32 id = 0u;
    u64 pos = 0ULL;
    while (pos < bytes_len && id < HL_TOK_MAX_CUSTOM) {
        u64 end = pos;
        while (end < bytes_len && buf[end] != '\n' && buf[end] != '\r') {
            ++end;
        }
        const u64 plen = end - pos;
        if (plen > 0ULL) {
            const u32 clen = (plen < HL_TOK_MAX_PIECE_BYTES)
                ? static_cast<u32>(plen) : (HL_TOK_MAX_PIECE_BYTES - 1u);
            std::memcpy(tok->pieces[id], buf + pos, clen);
            tok->pieces[id][clen] = '\0';
            tok->piece_lens[id] = static_cast<u8>(clen);
        }
        ++id;
        pos = end;
        while (pos < bytes_len && (buf[pos] == '\n' || buf[pos] == '\r')) {
            ++pos;
        }
    }
    if (id > 256u) {
        tok->vocab_size = id;
    }
    HL_ASSERT(tok->vocab_size >= 256u);
    return STATUS_OK;
}

u32 hl_tok_encode(
    const HlTokenizer *tok,
    const char *text,
    u32 text_len,
    u32 *ids_out,
    u32 max_ids
) noexcept {
    HL_ASSERT(tok != nullptr && ids_out != nullptr);
    HL_ASSERT(tok->vocab_size >= 256u);
    if (text == nullptr || text_len == 0u || max_ids == 0u) {
        return 0u;
    }
    HL_ASSERT(max_ids > 0u);
    const u32 n = (text_len < max_ids) ? text_len : max_ids;
    for (u32 i = 0u; i < n; ++i) {
        ids_out[i] = static_cast<u8>(text[i]) % tok->vocab_size;
    }
    HL_ASSERT(n <= max_ids);
    return n;
}

u32 hl_tok_decode_token(
    const HlTokenizer *tok,
    u32 token_id,
    char *out_buf,
    u32 out_cap
) noexcept {
    HL_ASSERT(tok != nullptr && out_buf != nullptr && out_cap > 0u);
    HL_ASSERT(tok->vocab_size > 0u);
    const u32 tid = token_id % tok->vocab_size;
    if (tid < HL_TOK_MAX_CUSTOM && tok->piece_lens[tid] > 0u) {
        const u32 len = tok->piece_lens[tid];
        HL_ASSERT(len < HL_TOK_MAX_PIECE_BYTES);
        if (len == 1u) {
            const u8 b = static_cast<u8>(tok->pieces[tid][0]);
            const u8 vis = (b >= 32u && b <= 126u) ? b : static_cast<u8>('a' + (b % 26u));
            out_buf[0] = static_cast<char>(vis);
            if (out_cap > 1u) { out_buf[1] = '\0'; }
            return 1u;
        }
        const u32 cp = (len < out_cap) ? len : (out_cap - 1u);
        std::memcpy(out_buf, tok->pieces[tid], cp);
        out_buf[cp] = '\0';
        HL_ASSERT(cp < out_cap);
        return cp;
    }
    const u8 vis = static_cast<u8>('a' + (token_id % 26u));
    out_buf[0] = static_cast<char>(vis);
    if (out_cap > 1u) { out_buf[1] = '\0'; }
    HL_ASSERT(out_cap >= 1u);
    return 1u;
}

} // namespace hexlight
