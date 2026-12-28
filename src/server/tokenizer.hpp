#pragma once

// Zero-allocation byte-level + optional custom vocabulary tokenizer for NPU-only server.

#include "../core/types.hpp"

namespace hexlight {

inline constexpr u32 HL_TOK_MAX_CUSTOM = 4096u;
inline constexpr u32 HL_TOK_MAX_PIECE_BYTES = 32u;

struct HlTokenizer {
    u32 vocab_size;
    u32 bos_token_id;
    u32 eos_token_id;
    u32 im_start_id;
    u32 im_end_id;
    char pieces[HL_TOK_MAX_CUSTOM][HL_TOK_MAX_PIECE_BYTES];
    u8 piece_lens[HL_TOK_MAX_CUSTOM];
};

void hl_tok_init_byte(HlTokenizer *tok, u32 vocab_size) noexcept;

Status hl_tok_load_lines(
    HlTokenizer *tok,
    const u8 *buf,
    u64 bytes_len
) noexcept;

u32 hl_tok_encode(
    const HlTokenizer *tok,
    const char *text,
    u32 text_len,
    u32 *ids_out,
    u32 max_ids
) noexcept;

u32 hl_tok_decode_token(
    const HlTokenizer *tok,
    u32 token_id,
    char *out_buf,
    u32 out_cap
) noexcept;

} // namespace hexlight
