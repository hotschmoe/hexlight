// EXL3 (mul1) codec, Hadamard transform, HTP super-tile repack, and FP64 oracle.

#include "exl3_codec.hpp"

#include <cstring>

namespace hexlight {

f32 exl3_f16_to_f32(u16 half_bits) noexcept {
    const u32 sign = static_cast<u32>(half_bits >> 15u) << 31u;
    u32 exp = (static_cast<u32>(half_bits) >> 10u) & 0x1Fu;
    u32 mant = static_cast<u32>(half_bits) & 0x3FFu;
    u32 bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            // Bounded to <= 10 shifts because mant is a non-zero 10-bit field.
            for (u32 step = 0u; step < 10u && (mant & 0x400u) == 0u; ++step) {
                mant <<= 1u;
                exp -= 1u;
            }
            bits = sign | ((exp + 112u) << 23u) | ((mant & 0x3FFu) << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    f32 out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    HL_ASSERT(sizeof(bits) == sizeof(out));
    HL_ASSERT(exp <= 31u);
    return out;
}

u16 exl3_f32_to_f16_rtne(f32 val) noexcept {
    u32 bits = 0u;
    std::memcpy(&bits, &val, sizeof(bits));
    HL_ASSERT(sizeof(bits) == sizeof(val));
    const u32 sign = (bits >> 16u) & 0x8000u;
    const u32 exp_raw = (bits >> 23u) & 0xFFu;
    u32 mant = bits & 0x7FFFFFu;
    if (exp_raw == 0xFFu) {
        const u32 nan_bit = (mant != 0u) ? (0x0200u | (mant >> 13u)) : 0u;
        return static_cast<u16>(sign | 0x7C00u | nan_bit);
    }
    const i32 exp = static_cast<i32>(exp_raw) - 127 + 15;
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<u16>(sign);
        }
        mant = (mant | 0x800000u) >> static_cast<u32>(1 - exp);
        const u32 round_sub = 0x1000u + ((mant >> 13u) & 1u);
        return static_cast<u16>(sign | ((mant + round_sub) >> 13u));
    }
    if (exp >= 31) {
        return static_cast<u16>(sign | 0x7C00u);
    }
    const u32 round_bit = 0x0FFFu + ((mant >> 13u) & 1u);
    const u32 packed = (static_cast<u32>(exp) << 10u) + ((mant + round_bit) >> 13u);
    HL_ASSERT((sign & 0x7FFFu) == 0u);
    return static_cast<u16>(sign | packed);
}

u32 exl3_mul1_bsum(u16 state) noexcept {
    const u32 h = static_cast<u32>(state) * EXL3_MUL1_CONST;
    const u32 bsum = (h & 255u) + ((h >> 8u) & 255u) +
        ((h >> 16u) & 255u) + ((h >> 24u) & 255u);
    HL_ASSERT(bsum <= 1020u);
    HL_ASSERT(h == 0u || bsum > 0u);
    return bsum;
}

f32 exl3_mul1_decode_f32(u16 state) noexcept {
    const u32 bsum = exl3_mul1_bsum(state);
    const f32 vf = static_cast<f32>(1024u + bsum) * EXL3_C_MUL1_F32 + EXL3_D_MUL1_F32;
    const f32 out = exl3_f16_to_f32(exl3_f32_to_f16_rtne(vf));
    HL_ASSERT(bsum <= 1020u);
    HL_ASSERT(out >= -4.0f && out <= 4.0f);
    return out;
}

i8 exl3_mul1_decode_i8(u16 state) noexcept {
    const i32 bsum = static_cast<i32>(exl3_mul1_bsum(state));
    i32 q = (bsum - EXL3_I8_BIAS_SUB) >> 2;
    if (q < -128) {
        q = -128;
    }
    if (q > 127) {
        q = 127;
    }
    HL_ASSERT(q >= -128);
    HL_ASSERT(q <= 127);
    return static_cast<i8>(q);
}

void exl3_tensor_core_perm(u8 perm_out[EXL3_TILE_ELEMS]) noexcept {
    HL_ASSERT(perm_out != nullptr);
    u32 idx = 0u;
    for (u32 t = 0u; t < 32u; ++t) {
        const u32 r0 = 2u * (t % 4u);
        const u32 c0 = t / 4u;
        const u32 rows[8] = {r0, r0 + 1u, r0 + 8u, r0 + 9u, r0, r0 + 1u, r0 + 8u, r0 + 9u};
        const u32 cols[8] = {c0, c0, c0, c0, c0 + 8u, c0 + 8u, c0 + 8u, c0 + 8u};
        for (u32 i = 0u; i < 8u; ++i) {
            const u32 pos = 16u * rows[i] + cols[i];
            HL_ASSERT(pos < EXL3_TILE_ELEMS);
            perm_out[idx++] = static_cast<u8>(pos);
        }
    }
    HL_ASSERT(idx == EXL3_TILE_ELEMS);
}

static void exl3_compute_bit_ends(u32 bits2, u32 ends_out[EXL3_TILE_ELEMS]) noexcept {
    HL_ASSERT(exl3_valid_bits2(bits2));
    HL_ASSERT(ends_out != nullptr);
    if ((bits2 & 1u) == 0u) {
        const u32 k = bits2 / 2u;
        for (u32 j = 0u; j < EXL3_TILE_ELEMS; ++j) {
            ends_out[j] = (j + 1u) * k;
        }
        return;
    }
    const u32 ka = bits2 / 2u;
    u32 csum[16];
    u32 bpb = 0u;
    for (u32 j = 0u; j < 16u; ++j) {
        bpb += ka + ((EXL3_FRAC_MASK >> j) & 1u);
        csum[j] = bpb;
    }
    for (u32 j = 0u; j < EXL3_TILE_ELEMS; ++j) {
        ends_out[j] = (j / 16u) * bpb + csum[j & 15u];
    }
}

void exl3_build_bit_windows(u32 bits2, Exl3BitWindow windows_out[EXL3_TILE_ELEMS]) noexcept {
    HL_ASSERT(exl3_valid_bits2(bits2));
    HL_ASSERT(windows_out != nullptr);
    u8 perm[EXL3_TILE_ELEMS];
    u32 ends[EXL3_TILE_ELEMS];
    exl3_tensor_core_perm(perm);
    exl3_compute_bit_ends(bits2, ends);
    const i32 nbits = static_cast<i32>(128u * bits2);
    const u32 nwords = 4u * bits2;
    for (u32 j = 0u; j < EXL3_TILE_ELEMS; ++j) {
        i32 start = static_cast<i32>(ends[j]) - 16;
        if (start < 0) {
            start += nbits;
        }
        const u32 ustart = static_cast<u32>(start);
        const u32 w0 = ustart >> 5u;
        const u32 bo = ustart & 31u;
        const u32 w1 = (w0 + 1u == nwords) ? 0u : (w0 + 1u);
        HL_ASSERT(w0 < nwords);
        HL_ASSERT(w1 < nwords);
        windows_out[j] = {
            static_cast<u8>(w0),
            static_cast<u8>(w1),
            static_cast<u8>(bo),
            perm[j]
        };
    }
}

void exl3_fwht_128_inplace(f32 vec[EXL3_SUPERTILE_K]) noexcept {
    HL_ASSERT(vec != nullptr);
    for (u32 len = 1u; len < EXL3_SUPERTILE_K; len <<= 1u) {
        for (u32 i = 0u; i < EXL3_SUPERTILE_K; i += 2u * len) {
            for (u32 j = 0u; j < len; ++j) {
                const f32 a = vec[i + j];
                const f32 b = vec[i + j + len];
                vec[i + j] = a + b;
                vec[i + j + len] = a - b;
            }
        }
    }
    for (u32 i = 0u; i < EXL3_SUPERTILE_K; ++i) {
        vec[i] *= EXL3_INV_SQRT_128_F32;
    }
    HL_ASSERT(EXL3_INV_SQRT_128_F32 > 0.0f);
}

void exl3_fwht_128_f64_inplace(f64 vec[EXL3_SUPERTILE_K]) noexcept {
    HL_ASSERT(vec != nullptr);
    for (u32 len = 1u; len < EXL3_SUPERTILE_K; len <<= 1u) {
        for (u32 i = 0u; i < EXL3_SUPERTILE_K; i += 2u * len) {
            for (u32 j = 0u; j < len; ++j) {
                const f64 a = vec[i + j];
                const f64 b = vec[i + j + len];
                vec[i + j] = a + b;
                vec[i + j + len] = a - b;
            }
        }
    }
    for (u32 i = 0u; i < EXL3_SUPERTILE_K; ++i) {
        vec[i] *= EXL3_INV_SQRT_128_F64;
    }
    HL_ASSERT(EXL3_INV_SQRT_128_F64 > 0.0);
}

void exl3_apply_suh_fwht128(
    const f32 *x_in,
    const f32 *suh,
    u32 cols_k,
    f32 *x_rot_out
) noexcept {
    HL_ASSERT(x_in != nullptr);
    HL_ASSERT(suh != nullptr);
    HL_ASSERT(x_rot_out != nullptr);
    HL_ASSERT(cols_k > 0u && (cols_k % EXL3_SUPERTILE_K) == 0u);
    for (u32 base = 0u; base < cols_k; base += EXL3_SUPERTILE_K) {
        f32 tmp[EXL3_SUPERTILE_K];
        for (u32 k = 0u; k < EXL3_SUPERTILE_K; ++k) {
            tmp[k] = x_in[base + k] * suh[base + k];
        }
        exl3_fwht_128_inplace(tmp);
        std::memcpy(x_rot_out + base, tmp, sizeof(tmp));
    }
}

void exl3_apply_fwht128_svh(
    const f32 *y_pre,
    const f32 *svh,
    u32 rows_n,
    f32 *y_out
) noexcept {
    HL_ASSERT(y_pre != nullptr);
    HL_ASSERT(svh != nullptr);
    HL_ASSERT(y_out != nullptr);
    HL_ASSERT(rows_n > 0u && (rows_n % EXL3_SUPERTILE_N) == 0u);
    if ((rows_n % EXL3_SUPERTILE_K) == 0u) {
        for (u32 base = 0u; base < rows_n; base += EXL3_SUPERTILE_K) {
            f32 tmp[EXL3_SUPERTILE_K];
            std::memcpy(tmp, y_pre + base, sizeof(tmp));
            exl3_fwht_128_inplace(tmp);
            for (u32 n = 0u; n < EXL3_SUPERTILE_K; ++n) {
                y_out[base + n] = tmp[n] * svh[base + n];
            }
        }
        return;
    }
    for (u32 n = 0u; n < rows_n; ++n) {
        y_out[n] = y_pre[n] * svh[n];
    }
}

static inline u16 exl3_extract_state(
    u32 w0_val,
    u32 w1_val,
    u32 bit_offset
) noexcept {
    HL_ASSERT(bit_offset < 32u);
    u32 st = 0u;
    if (bit_offset <= 16u) {
        st = (w0_val >> (16u - bit_offset)) & 0xFFFFu;
    } else {
        st = ((w0_val << (bit_offset - 16u)) | (w1_val >> (48u - bit_offset))) & 0xFFFFu;
    }
    HL_ASSERT(st <= 0xFFFFu);
    return static_cast<u16>(st);
}

void exl3_decode_raw_tile_16x16(
    const u16 *tile_words,
    u32 bits2,
    const Exl3BitWindow windows[EXL3_TILE_ELEMS],
    f32 tile_out[EXL3_TILE_ELEMS]
) noexcept {
    HL_ASSERT(tile_words != nullptr);
    HL_ASSERT(exl3_valid_bits2(bits2));
    HL_ASSERT(windows != nullptr);
    HL_ASSERT(tile_out != nullptr);
    const u32 nwords = exl3_supertile_words_per_lane(bits2);
    u32 words[EXL3_MAX_WORDS_PER_LANE];
    for (u32 w = 0u; w < nwords; ++w) {
        words[w] = static_cast<u32>(tile_words[2u * w]) |
            (static_cast<u32>(tile_words[2u * w + 1u]) << 16u);
    }
    for (u32 j = 0u; j < EXL3_TILE_ELEMS; ++j) {
        const Exl3BitWindow &b = windows[j];
        const u16 st = exl3_extract_state(words[b.word0], words[b.word1], b.bit_offset);
        tile_out[b.dst_idx] = exl3_mul1_decode_f32(st);
    }
}

void exl3_decode_htp_tile_16x16_f32(
    const u32 *supertile_words,
    u32 lane,
    u32 bits2,
    const Exl3BitWindow windows[EXL3_TILE_ELEMS],
    f32 tile_out[EXL3_TILE_ELEMS]
) noexcept {
    HL_ASSERT(supertile_words != nullptr);
    HL_ASSERT(lane < EXL3_SUPERTILE_LANES);
    HL_ASSERT(exl3_valid_bits2(bits2));
    HL_ASSERT(windows != nullptr);
    HL_ASSERT(tile_out != nullptr);
    for (u32 j = 0u; j < EXL3_TILE_ELEMS; ++j) {
        const Exl3BitWindow &b = windows[j];
        const u32 w0_val = supertile_words[static_cast<u32>(b.word0) * EXL3_SUPERTILE_LANES + lane];
        const u32 w1_val = supertile_words[static_cast<u32>(b.word1) * EXL3_SUPERTILE_LANES + lane];
        const u16 st = exl3_extract_state(w0_val, w1_val, b.bit_offset);
        tile_out[b.dst_idx] = exl3_mul1_decode_f32(st);
    }
}

void exl3_decode_htp_tile_16x16_i8(
    const u32 *supertile_words,
    u32 lane,
    u32 bits2,
    const Exl3BitWindow windows[EXL3_TILE_ELEMS],
    i8 tile_out[EXL3_TILE_ELEMS]
) noexcept {
    HL_ASSERT(supertile_words != nullptr);
    HL_ASSERT(lane < EXL3_SUPERTILE_LANES);
    HL_ASSERT(exl3_valid_bits2(bits2));
    HL_ASSERT(windows != nullptr);
    HL_ASSERT(tile_out != nullptr);
    for (u32 j = 0u; j < EXL3_TILE_ELEMS; ++j) {
        const Exl3BitWindow &b = windows[j];
        const u32 w0_val = supertile_words[static_cast<u32>(b.word0) * EXL3_SUPERTILE_LANES + lane];
        const u32 w1_val = supertile_words[static_cast<u32>(b.word1) * EXL3_SUPERTILE_LANES + lane];
        const u16 st = exl3_extract_state(w0_val, w1_val, b.bit_offset);
        tile_out[b.dst_idx] = exl3_mul1_decode_i8(st);
    }
}

static void exl3_repack_one_supertile(
    const u16 *raw_words,
    u32 raw_tn,
    u32 sk,
    u32 sn,
    u32 bits2,
    u32 *supertile_out
) noexcept {
    HL_ASSERT(raw_words != nullptr);
    HL_ASSERT(supertile_out != nullptr);
    const u32 nw16 = 8u * bits2;
    const u32 nwords = 4u * bits2;
    for (u32 kt = 0u; kt < EXL3_SUPERTILE_KT; ++kt) {
        const u32 raw_k = sk * EXL3_SUPERTILE_KT + kt;
        for (u32 nt = 0u; nt < EXL3_SUPERTILE_NT; ++nt) {
            const u32 raw_n = sn * EXL3_SUPERTILE_NT + nt;
            const u64 tile_idx = static_cast<u64>(raw_k) * static_cast<u64>(raw_tn) + raw_n;
            const u16 *src_tile = raw_words + tile_idx * static_cast<u64>(nw16);
            const u32 lane = kt * EXL3_SUPERTILE_NT + nt;
            for (u32 w = 0u; w < nwords; ++w) {
                const u32 word32 = static_cast<u32>(src_tile[2u * w]) |
                    (static_cast<u32>(src_tile[2u * w + 1u]) << 16u);
                supertile_out[w * EXL3_SUPERTILE_LANES + lane] = word32;
            }
        }
    }
}

Status exl3_repack_raw_to_htp(
    const u16 *raw_words,
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    u32 *htp_words_out
) noexcept {
    if (!exl3_valid_bits2(bits2)) {
        return STATUS_INVALID_BITS2;
    }
    if (raw_words == nullptr || htp_words_out == nullptr) {
        return STATUS_INVALID_ARG;
    }
    if (rows_n == 0u || (rows_n % EXL3_SUPERTILE_N) != 0u ||
        cols_k == 0u || (cols_k % EXL3_SUPERTILE_K) != 0u) {
        return STATUS_INVALID_ARG;
    }
    const u32 sk_count = cols_k / EXL3_SUPERTILE_K;
    const u32 sn_count = rows_n / EXL3_SUPERTILE_N;
    const u32 raw_tn = rows_n / EXL3_TILE_DIM;
    const u64 st_words = static_cast<u64>(exl3_supertile_words_per_lane(bits2)) *
        EXL3_SUPERTILE_LANES;
    for (u32 sk = 0u; sk < sk_count; ++sk) {
        for (u32 sn = 0u; sn < sn_count; ++sn) {
            const u64 st_idx = static_cast<u64>(sk) * static_cast<u64>(sn_count) + sn;
            exl3_repack_one_supertile(
                raw_words, raw_tn, sk, sn, bits2, htp_words_out + st_idx * st_words
            );
        }
    }
    HL_ASSERT(st_words > 0u);
    return STATUS_OK;
}

static void exl3_unpack_one_supertile(
    const u32 *supertile_words,
    u32 raw_tn,
    u32 sk,
    u32 sn,
    u32 bits2,
    u16 *raw_out
) noexcept {
    HL_ASSERT(supertile_words != nullptr);
    HL_ASSERT(raw_out != nullptr);
    const u32 nw16 = 8u * bits2;
    const u32 nwords = 4u * bits2;
    for (u32 kt = 0u; kt < EXL3_SUPERTILE_KT; ++kt) {
        const u32 raw_k = sk * EXL3_SUPERTILE_KT + kt;
        for (u32 nt = 0u; nt < EXL3_SUPERTILE_NT; ++nt) {
            const u32 raw_n = sn * EXL3_SUPERTILE_NT + nt;
            const u64 tile_idx = static_cast<u64>(raw_k) * static_cast<u64>(raw_tn) + raw_n;
            u16 *dst_tile = raw_out + tile_idx * static_cast<u64>(nw16);
            const u32 lane = kt * EXL3_SUPERTILE_NT + nt;
            for (u32 w = 0u; w < nwords; ++w) {
                const u32 word32 = supertile_words[w * EXL3_SUPERTILE_LANES + lane];
                dst_tile[2u * w] = static_cast<u16>(word32 & 0xFFFFu);
                dst_tile[2u * w + 1u] = static_cast<u16>(word32 >> 16u);
            }
        }
    }
}

Status exl3_unpack_htp_to_raw(
    const u32 *htp_words,
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    u16 *raw_words_out
) noexcept {
    if (!exl3_valid_bits2(bits2)) {
        return STATUS_INVALID_BITS2;
    }
    if (htp_words == nullptr || raw_words_out == nullptr) {
        return STATUS_INVALID_ARG;
    }
    if (rows_n == 0u || (rows_n % EXL3_SUPERTILE_N) != 0u ||
        cols_k == 0u || (cols_k % EXL3_SUPERTILE_K) != 0u) {
        return STATUS_INVALID_ARG;
    }
    const u32 sk_count = cols_k / EXL3_SUPERTILE_K;
    const u32 sn_count = rows_n / EXL3_SUPERTILE_N;
    const u32 raw_tn = rows_n / EXL3_TILE_DIM;
    const u64 st_words = static_cast<u64>(exl3_supertile_words_per_lane(bits2)) *
        EXL3_SUPERTILE_LANES;
    for (u32 sk = 0u; sk < sk_count; ++sk) {
        for (u32 sn = 0u; sn < sn_count; ++sn) {
            const u64 st_idx = static_cast<u64>(sk) * static_cast<u64>(sn_count) + sn;
            exl3_unpack_one_supertile(
                htp_words + st_idx * st_words, raw_tn, sk, sn, bits2, raw_words_out
            );
        }
    }
    HL_ASSERT(st_words > 0u);
    return STATUS_OK;
}

static void exl3_accum_raw_tiles_f64(
    const u16 *raw_words,
    const Exl3BitWindow windows[EXL3_TILE_ELEMS],
    const f64 *x_rot,
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    f64 *y_pre_out
) noexcept {
    HL_ASSERT(raw_words != nullptr);
    HL_ASSERT(y_pre_out != nullptr);
    const u32 tk = cols_k / EXL3_TILE_DIM;
    const u32 tn = rows_n / EXL3_TILE_DIM;
    const u32 nw16 = 8u * bits2;
    for (u32 rk = 0u; rk < tk; ++rk) {
        for (u32 cn = 0u; cn < tn; ++cn) {
            f32 tile[EXL3_TILE_ELEMS];
            const u64 idx = (static_cast<u64>(rk) * static_cast<u64>(tn) + cn) * nw16;
            exl3_decode_raw_tile_16x16(raw_words + idx, bits2, windows, tile);
            for (u32 kk = 0u; kk < EXL3_TILE_DIM; ++kk) {
                const f64 xv = x_rot[rk * EXL3_TILE_DIM + kk];
                for (u32 nn = 0u; nn < EXL3_TILE_DIM; ++nn) {
                    const f64 w = static_cast<f64>(tile[kk * EXL3_TILE_DIM + nn]);
                    y_pre_out[cn * EXL3_TILE_DIM + nn] += w * xv;
                }
            }
        }
    }
}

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
) noexcept {
    if (!exl3_valid_bits2(bits2)) {
        return STATUS_INVALID_BITS2;
    }
    if (raw_words == nullptr || suh == nullptr || svh == nullptr ||
        x_in == nullptr || scratch == nullptr || y_out == nullptr) {
        return STATUS_INVALID_ARG;
    }
    if (rows_n == 0u || (rows_n % EXL3_SUPERTILE_N) != 0u ||
        cols_k == 0u || (cols_k % EXL3_SUPERTILE_K) != 0u) {
        return STATUS_INVALID_ARG;
    }
    const u64 mark = arena_checkpoint(scratch);
    f64 *x_rot = static_cast<f64 *>(arena_alloc_aligned(
        scratch, static_cast<u64>(cols_k) * sizeof(f64), ARENA_DEFAULT_ALIGN_BYTES
    ));
    f64 *y_pre = static_cast<f64 *>(arena_alloc_aligned(
        scratch, static_cast<u64>(rows_n) * sizeof(f64), ARENA_DEFAULT_ALIGN_BYTES
    ));
    for (u32 base = 0u; base < cols_k; base += EXL3_SUPERTILE_K) {
        f64 tmp[EXL3_SUPERTILE_K];
        for (u32 k = 0u; k < EXL3_SUPERTILE_K; ++k) {
            tmp[k] = static_cast<f64>(x_in[base + k]) * static_cast<f64>(suh[base + k]);
        }
        exl3_fwht_128_f64_inplace(tmp);
        std::memcpy(x_rot + base, tmp, sizeof(tmp));
    }
    Exl3BitWindow windows[EXL3_TILE_ELEMS];
    exl3_build_bit_windows(bits2, windows);
    exl3_accum_raw_tiles_f64(raw_words, windows, x_rot, rows_n, cols_k, bits2, y_pre);
    if ((rows_n % EXL3_SUPERTILE_K) == 0u) {
        for (u32 base = 0u; base < rows_n; base += EXL3_SUPERTILE_K) {
            f64 tmp[EXL3_SUPERTILE_K];
            std::memcpy(tmp, y_pre + base, sizeof(tmp));
            exl3_fwht_128_f64_inplace(tmp);
            for (u32 n = 0u; n < EXL3_SUPERTILE_K; ++n) {
                y_out[base + n] = tmp[n] * static_cast<f64>(svh[base + n]);
            }
        }
    } else {
        for (u32 n = 0u; n < rows_n; ++n) {
            y_out[n] = y_pre[n] * static_cast<f64>(svh[n]);
        }
    }
    arena_rewind(scratch, mark);
    return STATUS_OK;
}

} // namespace hexlight
