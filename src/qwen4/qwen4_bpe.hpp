#pragma once

// Pure-core Arena-backed Qwen4 ByteLevel BPE tokenizer (zeros-heap, zero-STL).

#include "../core/arena.hpp"
#include "../core/types.hpp"

namespace hexlight {

inline constexpr u32 QWEN4_BPE_MAX_VOCAB = 248320u;
inline constexpr u32 QWEN4_BPE_MAX_ADDED = 64u;
inline constexpr u32 QWEN4_BPE_VOCAB_HT_CAP = 524288u;
inline constexpr u32 QWEN4_BPE_MERGE_HT_CAP = 524288u;
inline constexpr u32 QWEN4_BPE_EMPTY = 0xFFFFFFFFu;
inline constexpr u32 QWEN4_BPE_KEY_POOL_BYTES = 8u * 1024u * 1024u;
inline constexpr u32 QWEN4_BPE_DEC_POOL_BYTES = 4u * 1024u * 1024u;

struct Qwen4BpeVocabSlot {
    u32 hash;
    u32 id;
};

struct Qwen4BpeMergeSlot {
    u32 a;
    u32 b;
    u32 rank;
    u32 merged;
};

struct Qwen4BpeAddedTok {
    u32 id;
    u16 len;
    u8 special;
    u8 pad0;
    char text[32];
};

struct Qwen4Bpe {
    bool loaded;
    u32 vocab_count;
    u32 max_token_id;
    u32 added_count;
    u32 merge_count;
    u32 key_pool_used;
    u32 dec_pool_used;
    u32 eos_id;
    u32 im_start_id;
    u32 im_end_id;
    u32 think_open_id;
    u32 think_close_id;
    u32 tool_open_id;
    u32 tool_close_id;
    u32 *piece_off;
    u16 *piece_len;
    u32 *dec_off;
    u16 *dec_len;
    u8 *key_pool;
    u8 *dec_pool;
    Qwen4BpeVocabSlot *vocab_ht;
    Qwen4BpeMergeSlot *merge_ht;
    u32 byte_to_id[256];
    Qwen4BpeAddedTok added[QWEN4_BPE_MAX_ADDED];
};

Status qwen4_bpe_load_json(
    const u8 *json,
    u64 json_len,
    Arena *arena,
    Qwen4Bpe *out
) noexcept;

u32 qwen4_bpe_encode_segment(
    const Qwen4Bpe *bpe,
    const char *text,
    u32 len,
    bool allow_special,
    u32 *ids_out,
    u32 max_ids
) noexcept;

u32 qwen4_bpe_decode_piece(
    const Qwen4Bpe *bpe,
    u32 tok_id,
    char *out,
    u32 out_cap
) noexcept;

} // namespace hexlight
