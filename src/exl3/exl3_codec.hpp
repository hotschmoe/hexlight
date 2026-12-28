#pragma once

// EXL3 (mul1 codebook) variable-bpw codec, Hadamard transform, and HVX super-tile layout.

#include "../core/arena.hpp"
#include "../core/types.hpp"

namespace hexlight {

inline constexpr u32 EXL3_MUL1_CONST = 0x83DCD12Du;
inline constexpr f32 EXL3_C_MUL1_F32 = 0.00676727294921875f;
inline constexpr f32 EXL3_D_MUL1_F32 = -10.3828125f;
inline constexpr f32 EXL3_C_MUL1_4X_F32 = 0.027069091796875f;
inline constexpr i32 EXL3_I8_BIAS_SUB = 509;
inline constexpr f32 EXL3_INV_SQRT_128_F32 = 0.08838834764831845f;
inline constexpr f64 EXL3_INV_SQRT_128_F64 = 0.08838834764831845;
inline constexpr u16 EXL3_FRAC_MASK = 0xAAAAu;

inline constexpr u32 EXL3_TILE_DIM = 16u;
inline constexpr u32 EXL3_TILE_ELEMS = 256u;
inline constexpr u32 EXL3_SUPERTILE_K = 128u;
inline constexpr u32 EXL3_SUPERTILE_N = 64u;
inline constexpr u32 EXL3_SUPERTILE_KT = 8u;
inline constexpr u32 EXL3_SUPERTILE_NT = 4u;
inline constexpr u32 EXL3_SUPERTILE_LANES = 32u;
inline constexpr u32 EXL3_MAX_WORDS_PER_LANE = 64u;
inline constexpr u32 EXL3_HMX_TILE_DIM = 32u;
inline constexpr u32 EXL3_HMX_TILE_ELEMS = 1024u;
inline constexpr u32 EXL3_HMX_TILE_BYTES = 2048u;
inline constexpr u32 EXL3_HMX_SUPERTILE_TILES = 8u;

struct Exl3BitWindow {
    u8 word0;
    u8 word1;
    u8 bit_offset;
    u8 dst_idx;
};

static_assert(sizeof(Exl3BitWindow) == 4, "Exl3BitWindow must stay 4 bytes.");

inline constexpr bool exl3_valid_bits2(u32 bits2) noexcept {
    return bits2 == 4u || bits2 == 5u || bits2 == 6u || bits2 == 7u ||
           bits2 == 8u || bits2 == 10u || bits2 == 12u || bits2 == 14u ||
           bits2 == 16u;
}

inline u32 exl3_supertile_words_per_lane(u32 bits2) noexcept {
    HL_ASSERT(exl3_valid_bits2(bits2));
    const u32 words = 4u * bits2;
    HL_ASSERT(words <= EXL3_MAX_WORDS_PER_LANE);
    return words;
}

inline u64 exl3_supertile_bytes(u32 bits2) noexcept {
    HL_ASSERT(exl3_valid_bits2(bits2));
    const u64 bytes = 512ULL * static_cast<u64>(bits2);
    HL_ASSERT((bytes & 127ULL) == 0ULL);
    return bytes;
}

inline u64 exl3_matrix_htp_bytes(u32 rows_n, u32 cols_k, u32 bits2) noexcept {
    HL_ASSERT(exl3_valid_bits2(bits2));
    HL_ASSERT(rows_n > 0u && (rows_n % EXL3_SUPERTILE_N) == 0u);
    HL_ASSERT(cols_k > 0u && (cols_k % EXL3_SUPERTILE_K) == 0u);
    const u64 tiles_k = static_cast<u64>(cols_k / EXL3_SUPERTILE_K);
    const u64 tiles_n = static_cast<u64>(rows_n / EXL3_SUPERTILE_N);
    return tiles_k * tiles_n * exl3_supertile_bytes(bits2);
}

inline u64 exl3_matrix_raw_words(u32 rows_n, u32 cols_k, u32 bits2) noexcept {
    HL_ASSERT(exl3_valid_bits2(bits2));
    HL_ASSERT(rows_n > 0u && (rows_n % EXL3_TILE_DIM) == 0u);
    HL_ASSERT(cols_k > 0u && (cols_k % EXL3_TILE_DIM) == 0u);
    const u64 tk = static_cast<u64>(cols_k / EXL3_TILE_DIM);
    const u64 tn = static_cast<u64>(rows_n / EXL3_TILE_DIM);
    return tk * tn * (8ULL * static_cast<u64>(bits2));
}

f32 exl3_f16_to_f32(u16 half_bits) noexcept;
f32 exl3_bf16_to_f32(u16 bf16_bits) noexcept;
u16 exl3_f32_to_f16_rtne(f32 val) noexcept;
u32 exl3_mul1_bsum(u16 state) noexcept;
f32 exl3_mul1_decode_f32(u16 state) noexcept;
i8 exl3_mul1_decode_i8(u16 state) noexcept;
void exl3_tensor_core_perm(u8 perm_out[EXL3_TILE_ELEMS]) noexcept;
void exl3_build_bit_windows(u32 bits2, Exl3BitWindow windows_out[EXL3_TILE_ELEMS]) noexcept;
void exl3_build_bit_windows_nk(u32 bits2, Exl3BitWindow windows_nk_out[EXL3_TILE_ELEMS]) noexcept;
void exl3_quantize_x16_i8(
    const f32 x_block[EXL3_TILE_DIM],
    i8 x_q_out[EXL3_TILE_DIM],
    f32 *scale_out
) noexcept;
void exl3_fwht_128_inplace(f32 vec[EXL3_SUPERTILE_K]) noexcept;
void exl3_fwht_128_f64_inplace(f64 vec[EXL3_SUPERTILE_K]) noexcept;

void exl3_apply_suh_fwht128(
    const f32 *x_in,
    const f32 *suh,
    u32 cols_k,
    f32 *x_rot_out
) noexcept;

void exl3_apply_fwht128_svh(
    const f32 *y_pre,
    const f32 *svh,
    u32 rows_n,
    f32 *y_out
) noexcept;

void exl3_decode_raw_tile_16x16(
    const u16 *tile_words,
    u32 bits2,
    const Exl3BitWindow windows[EXL3_TILE_ELEMS],
    f32 tile_out[EXL3_TILE_ELEMS]
) noexcept;

void exl3_decode_htp_tile_16x16_f32(
    const u32 *supertile_words,
    u32 lane,
    u32 bits2,
    const Exl3BitWindow windows[EXL3_TILE_ELEMS],
    f32 tile_out[EXL3_TILE_ELEMS]
) noexcept;

void exl3_decode_htp_tile_16x16_i8(
    const u32 *supertile_words,
    u32 lane,
    u32 bits2,
    const Exl3BitWindow windows[EXL3_TILE_ELEMS],
    i8 tile_out[EXL3_TILE_ELEMS]
) noexcept;

void exl3_dequant_supertile_hmx_fp16(
    const u32 *supertile_words,
    u32 bits2,
    const Exl3BitWindow windows_nk[EXL3_TILE_ELEMS],
    u16 hmx_tiles_out[EXL3_HMX_SUPERTILE_TILES * EXL3_HMX_TILE_ELEMS]
) noexcept;

Status exl3_repack_supertile_bytes(
    const u8 *raw_bytes,
    u32 rows_n,
    u32 cols_k,
    u32 sk,
    u32 sn,
    u32 bits2,
    u32 *supertile_out
) noexcept;

Status exl3_repack_raw_to_htp(
    const u16 *raw_words,
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    u32 *htp_words_out
) noexcept;

Status exl3_unpack_htp_to_raw(
    const u32 *htp_words,
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    u16 *raw_words_out
) noexcept;

Status exl3_reference_gemv_f64(
    const u16 *raw_words,
    const f32 *suh,
    const f32 *svh,
    const f32 *x_in,
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    Arena *scratch,
    f64 *y_out
) noexcept;

Status exl3_reference_gemm_f64(
    const u16 *raw_words,
    const f32 *suh,
    const f32 *svh,
    const f32 *x_in,
    u32 batch_m,
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    Arena *scratch,
    f64 *y_out
) noexcept;

inline constexpr u32 EXL3_BITS2_Q4LH = 33u;
inline constexpr u64 EXL3_Q4LH_SUPERTILE_BYTES = 4224ULL;

inline constexpr bool exl3_valid_or_q4lh_bits2(u32 bits2) noexcept {
    return exl3_valid_bits2(bits2) || bits2 == EXL3_BITS2_Q4LH;
}

u16 exl3_f32_to_bf16_rtne(f32 val) noexcept;

Status exl3_transquant_raw_to_q4lh(
    const u16 *raw_words,
    u32 rows_n,
    u32 cols_k,
    u32 raw_bits2,
    u8 *q4lh_out
) noexcept;

} // namespace hexlight
