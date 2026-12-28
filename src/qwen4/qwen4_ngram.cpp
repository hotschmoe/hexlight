// Pure-core Qwen4 NGramEmbedding hasher, K=4 mul1 ring decoder, and row converters.

#include "qwen4_ngram.hpp"

#include "../exl3/exl3_codec.hpp"
#include "../htp/htp_math_pure.h"

namespace hexlight {

void qwen4_ngram_reset(Qwen4NgramState *st, u32 eos_token_id) noexcept {
    HL_ASSERT(st != nullptr);
    st->prev1 = eos_token_id;
    st->prev2 = eos_token_id;
    HL_ASSERT(st->prev1 == eos_token_id && st->prev2 == eos_token_id);
}

void qwen4_ngram_hash_step(
    const Qwen4NgramMeta *meta,
    Qwen4NgramState *st,
    u32 tok_id,
    u64 row_ids_out[QWEN4_NGRAM_MAX_HEADS]
) noexcept {
    HL_ASSERT(meta != nullptr && st != nullptr && row_ids_out != nullptr);
    HL_ASSERT(meta->num_heads == 16u && meta->heads_per_ngram == 8u);
    const u64 u0 = static_cast<u64>(tok_id) * static_cast<u64>(meta->layer_multipliers[0]);
    const u64 u1 = static_cast<u64>(st->prev1) * static_cast<u64>(meta->layer_multipliers[1]);
    const u64 u2 = static_cast<u64>(st->prev2) * static_cast<u64>(meta->layer_multipliers[2]);
    const i64 m2 = static_cast<i64>(u0 ^ u1);
    const i64 m3 = static_cast<i64>(u0 ^ u1 ^ u2);
    for (u32 h = 0u; h < QWEN4_NGRAM_MAX_HEADS; ++h) {
        const i64 sz = meta->head_vocab_sizes[h];
        HL_ASSERT(sz > 0);
        const i64 mixed = (h < meta->heads_per_ngram) ? m2 : m3;
        i64 rem = mixed % sz;
        if (rem < 0) { rem += sz; }
        const i64 rid = rem + meta->head_offsets[h];
        HL_ASSERT(rid >= 0 && static_cast<u64>(rid) < meta->total_rows);
        row_ids_out[h] = static_cast<u64>(rid);
    }
    if (tok_id == meta->eos_token_id) {
        st->prev1 = meta->eos_token_id;
        st->prev2 = meta->eos_token_id;
    } else {
        st->prev2 = st->prev1;
        st->prev1 = tok_id;
    }
}

void qwen4_ngram_decode_row_k4(
    const u16 packed[QWEN4_NGRAM_WORDS_K4],
    const u16 head_bias[QWEN4_NGRAM_HEAD_DIM],
    f32 out128[QWEN4_NGRAM_HEAD_DIM]
) noexcept {
    HL_ASSERT(packed != nullptr && head_bias != nullptr && out128 != nullptr);
    HL_ASSERT(QWEN4_NGRAM_WORDS_K4 == 33u && QWEN4_NGRAM_HEAD_DIM == 128u);
    const f32 scale = htp_f16_to_f32_pure(packed[0]);
    u8 sym[QWEN4_NGRAM_HEAD_DIM];
    for (u32 i = 0u; i < QWEN4_NGRAM_HEAD_DIM; ++i) {
        sym[i] = static_cast<u8>((packed[1u + (i >> 2u)] >> ((i & 3u) * 4u)) & 0xFu);
    }
    for (u32 i = 0u; i < QWEN4_NGRAM_HEAD_DIM; ++i) {
        const u32 i1 = (i + 127u) & 127u;
        const u32 i2 = (i + 126u) & 127u;
        const u32 i3 = (i + 125u) & 127u;
        const u16 st16 = static_cast<u16>(
            static_cast<u32>(sym[i]) |
            (static_cast<u32>(sym[i1]) << 4u) |
            (static_cast<u32>(sym[i2]) << 8u) |
            (static_cast<u32>(sym[i3]) << 12u)
        );
        out128[i] = exl3_mul1_decode_f32(st16) * scale + htp_f16_to_f32_pure(head_bias[i]);
    }
}

void qwen4_bf16_row_to_f32(const u16 *src_bf16, u32 count, f32 *dst_f32) noexcept {
    HL_ASSERT(src_bf16 != nullptr && dst_f32 != nullptr);
    HL_ASSERT(count > 0u);
    for (u32 i = 0u; i < count; ++i) {
        dst_f32[i] = htp_f32_from_bits(static_cast<u32>(src_bf16[i]) << 16u);
    }
}

void qwen4_f16_row_to_f32(const u16 *src_f16, u32 count, f32 *dst_f32) noexcept {
    HL_ASSERT(src_f16 != nullptr && dst_f32 != nullptr);
    HL_ASSERT(count > 0u);
    for (u32 i = 0u; i < count; ++i) {
        dst_f32[i] = htp_f16_to_f32_pure(src_f16[i]);
    }
}

} // namespace hexlight
