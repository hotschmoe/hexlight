#pragma once

// Pure-core Qwen4 NGramEmbedding hasher, K=4 mul1 ring decoder, and row converters.

#include "../core/types.hpp"

namespace hexlight {

inline constexpr u32 QWEN4_NGRAM_MAX_HEADS = 16u;
inline constexpr u32 QWEN4_NGRAM_HEAD_DIM = 128u;
inline constexpr u32 QWEN4_NGRAM_WORDS_K4 = 33u;
inline constexpr u32 QWEN4_NGRAM_MAX_SHARDS = 128u;

struct Qwen4NgramMeta {
    u32 ngram_size;
    u32 heads_per_ngram;
    u32 num_heads;
    u32 head_dim;
    u32 ple_embed_dim;
    u32 eos_token_id;
    u32 k_bits;
    u32 words_per_row;
    u32 shard_count;
    u32 shard_rows;
    u64 total_rows;
    i64 head_offsets[QWEN4_NGRAM_MAX_HEADS];
    i64 head_vocab_sizes[QWEN4_NGRAM_MAX_HEADS];
    i64 layer_multipliers[3];
    u16 head_bias_f16[QWEN4_NGRAM_MAX_HEADS * QWEN4_NGRAM_HEAD_DIM];
    u64 shard_file_off[QWEN4_NGRAM_MAX_SHARDS];
};

struct Qwen4NgramState {
    u32 prev1;
    u32 prev2;
};

void qwen4_ngram_reset(Qwen4NgramState *st, u32 eos_token_id) noexcept;

void qwen4_ngram_hash_step(
    const Qwen4NgramMeta *meta,
    Qwen4NgramState *st,
    u32 tok_id,
    u64 row_ids_out[QWEN4_NGRAM_MAX_HEADS]
) noexcept;

void qwen4_ngram_decode_row_k4(
    const u16 packed[QWEN4_NGRAM_WORDS_K4],
    const u16 head_bias[QWEN4_NGRAM_HEAD_DIM],
    f32 out128[QWEN4_NGRAM_HEAD_DIM]
) noexcept;

void qwen4_bf16_row_to_f32(const u16 *src_bf16, u32 count, f32 *dst_f32) noexcept;
void qwen4_f16_row_to_f32(const u16 *src_f16, u32 count, f32 *dst_f32) noexcept;

} // namespace hexlight
