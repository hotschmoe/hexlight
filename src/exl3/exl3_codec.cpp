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
            u32 f32_exp = 113u;
            // Bounded to <= 10 shifts because mant is a non-zero 10-bit field.
            for (u32 step = 0u; step < 10u && (mant & 0x400u) == 0u; ++step) {
                mant <<= 1u;
                f32_exp -= 1u;
            }
            bits = sign | (f32_exp << 23u) | ((mant & 0x3FFu) << 13u);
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

f32 exl3_bf16_to_f32(u16 bf16_bits) noexcept {
    const u32 bits = static_cast<u32>(bf16_bits) << 16u;
    f32 out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    HL_ASSERT(sizeof(bits) == sizeof(out));
    HL_ASSERT((bits & 0xFFFFu) == 0u);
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

void exl3_build_bit_windows_nk(u32 bits2, Exl3BitWindow windows_nk_out[EXL3_TILE_ELEMS]) noexcept {
    HL_ASSERT(exl3_valid_bits2(bits2));
    HL_ASSERT(windows_nk_out != nullptr);
    Exl3BitWindow raw[EXL3_TILE_ELEMS];
    exl3_build_bit_windows(bits2, raw);
    u8 seen[EXL3_TILE_ELEMS];
    std::memset(seen, 0, sizeof(seen));
    for (u32 j = 0u; j < EXL3_TILE_ELEMS; ++j) {
        const u32 kk = static_cast<u32>(raw[j].dst_idx) >> 4u;
        const u32 nn = static_cast<u32>(raw[j].dst_idx) & 15u;
        const u32 nk = nn * EXL3_TILE_DIM + kk;
        HL_ASSERT(nk < EXL3_TILE_ELEMS && seen[nk] == 0u);
        seen[nk] = 1u;
        windows_nk_out[nk] = raw[j];
    }
}

void exl3_quantize_x16_i8(
    const f32 x_block[EXL3_TILE_DIM],
    i8 x_q_out[EXL3_TILE_DIM],
    f32 *scale_out
) noexcept {
    HL_ASSERT(x_block != nullptr && x_q_out != nullptr && scale_out != nullptr);
    f32 max_abs = 0.0f;
    for (u32 i = 0u; i < EXL3_TILE_DIM; ++i) {
        const f32 a = (x_block[i] < 0.0f) ? -x_block[i] : x_block[i];
        if (a > max_abs) {
            max_abs = a;
        }
    }
    if (max_abs <= 1e-30f) {
        std::memset(x_q_out, 0, EXL3_TILE_DIM);
        *scale_out = 0.0f;
        return;
    }
    const f32 scale = max_abs / 127.0f;
    const f32 inv = 127.0f / max_abs;
    for (u32 i = 0u; i < EXL3_TILE_DIM; ++i) {
        const f32 scaled = x_block[i] * inv;
        i32 q = static_cast<i32>((scaled >= 0.0f) ? (scaled + 0.5f) : (scaled - 0.5f));
        if (q < -127) {
            q = -127;
        }
        if (q > 127) {
            q = 127;
        }
        x_q_out[i] = static_cast<i8>(q);
    }
    *scale_out = scale;
    HL_ASSERT(*scale_out > 0.0f);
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

static void exl3_dequant_subtile_hmx_fp16(
    const u32 *supertile_words,
    u32 lane,
    u32 k_base,
    u32 n_base,
    const Exl3BitWindow windows_nk[EXL3_TILE_ELEMS],
    u16 *hmx_tile_out
) noexcept {
    HL_ASSERT(supertile_words != nullptr && windows_nk != nullptr && hmx_tile_out != nullptr);
    HL_ASSERT(lane < EXL3_SUPERTILE_LANES);
    for (u32 nn = 0u; nn < EXL3_TILE_DIM; ++nn) {
        for (u32 kp = 0u; kp < 8u; ++kp) {
            const Exl3BitWindow &be = windows_nk[nn * EXL3_TILE_DIM + 2u * kp];
            const Exl3BitWindow &bo = windows_nk[nn * EXL3_TILE_DIM + 2u * kp + 1u];
            const u32 we0 = supertile_words[static_cast<u32>(be.word0) * 32u + lane];
            const u32 we1 = supertile_words[static_cast<u32>(be.word1) * 32u + lane];
            const u32 wo0 = supertile_words[static_cast<u32>(bo.word0) * 32u + lane];
            const u32 wo1 = supertile_words[static_cast<u32>(bo.word1) * 32u + lane];
            const u32 bse = exl3_mul1_bsum(exl3_extract_state(we0, we1, be.bit_offset));
            const u32 bso = exl3_mul1_bsum(exl3_extract_state(wo0, wo1, bo.bit_offset));
            const f32 ve = static_cast<f32>(1024u + bse) * EXL3_C_MUL1_F32 + EXL3_D_MUL1_F32;
            const f32 vo = static_cast<f32>(1024u + bso) * EXL3_C_MUL1_F32 + EXL3_D_MUL1_F32;
            const u32 dst_off = (k_base + kp) * 64u + (n_base + nn) * 2u;
            hmx_tile_out[dst_off + 0u] = exl3_f32_to_f16_rtne(ve);
            hmx_tile_out[dst_off + 1u] = exl3_f32_to_f16_rtne(vo);
        }
    }
}

void exl3_dequant_supertile_hmx_fp16(
    const u32 *supertile_words,
    u32 bits2,
    const Exl3BitWindow windows_nk[EXL3_TILE_ELEMS],
    u16 hmx_tiles_out[EXL3_HMX_SUPERTILE_TILES * EXL3_HMX_TILE_ELEMS]
) noexcept {
    HL_ASSERT(supertile_words != nullptr && windows_nk != nullptr && hmx_tiles_out != nullptr);
    HL_ASSERT(exl3_valid_bits2(bits2));
    for (u32 kt = 0u; kt < EXL3_SUPERTILE_KT; ++kt) {
        for (u32 nt = 0u; nt < EXL3_SUPERTILE_NT; ++nt) {
            const u32 lane = kt * EXL3_SUPERTILE_NT + nt;
            const u32 tile_id = (kt >> 1u) * 2u + (nt >> 1u);
            const u32 k_base = (kt & 1u) * 8u;
            const u32 n_base = (nt & 1u) * 16u;
            exl3_dequant_subtile_hmx_fp16(
                supertile_words, lane, k_base, n_base, windows_nk,
                hmx_tiles_out + tile_id * EXL3_HMX_TILE_ELEMS
            );
        }
    }
}

Status exl3_repack_supertile_bytes(
    const u8 *raw_bytes,
    u32 rows_n,
    u32 cols_k,
    u32 sk,
    u32 sn,
    u32 bits2,
    u32 *supertile_out
) noexcept {
    if (!exl3_valid_bits2(bits2)) {
        return STATUS_INVALID_BITS2;
    }
    if (raw_bytes == nullptr || supertile_out == nullptr) {
        return STATUS_INVALID_ARG;
    }
    if (rows_n == 0u || (rows_n % EXL3_SUPERTILE_N) != 0u ||
        cols_k == 0u || (cols_k % EXL3_SUPERTILE_K) != 0u) {
        return STATUS_INVALID_ARG;
    }
    const u32 sk_count = cols_k / EXL3_SUPERTILE_K;
    const u32 sn_count = rows_n / EXL3_SUPERTILE_N;
    if (sk >= sk_count || sn >= sn_count) {
        return STATUS_INVALID_ARG;
    }
    const u32 raw_tn = rows_n / EXL3_TILE_DIM;
    const u32 tile_bytes = 16u * bits2;
    const u32 nwords = 4u * bits2;
    for (u32 kt = 0u; kt < EXL3_SUPERTILE_KT; ++kt) {
        const u32 raw_k = sk * EXL3_SUPERTILE_KT + kt;
        for (u32 nt = 0u; nt < EXL3_SUPERTILE_NT; ++nt) {
            const u32 raw_n = sn * EXL3_SUPERTILE_NT + nt;
            const u64 tile_idx = static_cast<u64>(raw_k) * static_cast<u64>(raw_tn) + raw_n;
            const u8 *src_tile = raw_bytes + tile_idx * static_cast<u64>(tile_bytes);
            const u32 lane = kt * EXL3_SUPERTILE_NT + nt;
            for (u32 w = 0u; w < nwords; ++w) {
                u32 word32 = 0u;
                std::memcpy(&word32, src_tile + static_cast<u64>(w) * 4u, sizeof(word32));
                supertile_out[w * EXL3_SUPERTILE_LANES + lane] = word32;
            }
        }
    }
    HL_ASSERT(nwords > 0u);
    HL_ASSERT(raw_tn > 0u);
    return STATUS_OK;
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
    const u64 st_words = static_cast<u64>(exl3_supertile_words_per_lane(bits2)) *
        EXL3_SUPERTILE_LANES;
    const u8 *raw_bytes = reinterpret_cast<const u8 *>(raw_words);
    for (u32 sn = 0u; sn < sn_count; ++sn) {
        for (u32 sk = 0u; sk < sk_count; ++sk) {
            const u64 st_idx = static_cast<u64>(sn) * static_cast<u64>(sk_count) + sk;
            const Status rs = exl3_repack_supertile_bytes(
                raw_bytes, rows_n, cols_k, sk, sn, bits2, htp_words_out + st_idx * st_words
            );
            HL_ASSERT(rs == STATUS_OK);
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
    for (u32 sn = 0u; sn < sn_count; ++sn) {
        for (u32 sk = 0u; sk < sk_count; ++sk) {
            const u64 st_idx = static_cast<u64>(sn) * static_cast<u64>(sk_count) + sk;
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

static void exl3_accum_raw_tiles_gemm_f64(
    const u16 *raw_words,
    const Exl3BitWindow windows[EXL3_TILE_ELEMS],
    const f64 *x_rot,
    u32 batch_m,
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    f64 *y_pre_out
) noexcept {
    HL_ASSERT(raw_words != nullptr && x_rot != nullptr && y_pre_out != nullptr);
    HL_ASSERT(batch_m > 0u);
    const u32 tk = cols_k / EXL3_TILE_DIM;
    const u32 tn = rows_n / EXL3_TILE_DIM;
    const u32 nw16 = 8u * bits2;
    for (u32 rk = 0u; rk < tk; ++rk) {
        for (u32 cn = 0u; cn < tn; ++cn) {
            f32 tile[EXL3_TILE_ELEMS];
            const u64 idx = (static_cast<u64>(rk) * static_cast<u64>(tn) + cn) * nw16;
            exl3_decode_raw_tile_16x16(raw_words + idx, bits2, windows, tile);
            for (u32 m = 0u; m < batch_m; ++m) {
                const f64 *xr = x_rot + static_cast<u64>(m) * cols_k + rk * EXL3_TILE_DIM;
                f64 *yp = y_pre_out + static_cast<u64>(m) * rows_n + cn * EXL3_TILE_DIM;
                for (u32 kk = 0u; kk < EXL3_TILE_DIM; ++kk) {
                    const f64 xv = xr[kk];
                    for (u32 nn = 0u; nn < EXL3_TILE_DIM; ++nn) {
                        yp[nn] += static_cast<f64>(tile[kk * EXL3_TILE_DIM + nn]) * xv;
                    }
                }
            }
        }
    }
}

static void exl3_finish_gemm_f64_row(
    const f64 *y_pre_row,
    const f32 *svh,
    u32 rows_n,
    f64 *y_out_row
) noexcept {
    HL_ASSERT(y_pre_row != nullptr && svh != nullptr && y_out_row != nullptr);
    HL_ASSERT(rows_n > 0u && (rows_n % EXL3_SUPERTILE_N) == 0u);
    if ((rows_n % EXL3_SUPERTILE_K) == 0u) {
        for (u32 base = 0u; base < rows_n; base += EXL3_SUPERTILE_K) {
            f64 tmp[EXL3_SUPERTILE_K];
            std::memcpy(tmp, y_pre_row + base, sizeof(tmp));
            exl3_fwht_128_f64_inplace(tmp);
            for (u32 n = 0u; n < EXL3_SUPERTILE_K; ++n) {
                y_out_row[base + n] = tmp[n] * static_cast<f64>(svh[base + n]);
            }
        }
        return;
    }
    for (u32 n = 0u; n < rows_n; ++n) {
        y_out_row[n] = y_pre_row[n] * static_cast<f64>(svh[n]);
    }
}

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
) noexcept {
    if (!exl3_valid_bits2(bits2)) {
        return STATUS_INVALID_BITS2;
    }
    if (raw_words == nullptr || suh == nullptr || svh == nullptr ||
        x_in == nullptr || scratch == nullptr || y_out == nullptr ||
        batch_m == 0u || rows_n == 0u || (rows_n % EXL3_SUPERTILE_N) != 0u ||
        cols_k == 0u || (cols_k % EXL3_SUPERTILE_K) != 0u) {
        return STATUS_INVALID_ARG;
    }
    const u64 mark = arena_checkpoint(scratch);
    const u64 x_bytes = static_cast<u64>(batch_m) * static_cast<u64>(cols_k) * sizeof(f64);
    const u64 y_bytes = static_cast<u64>(batch_m) * static_cast<u64>(rows_n) * sizeof(f64);
    if (!arena_can_alloc_aligned(scratch, x_bytes, ARENA_DEFAULT_ALIGN_BYTES)) {
        return STATUS_ARENA_EXHAUSTED;
    }
    f64 *x_rot = static_cast<f64 *>(arena_alloc_aligned(
        scratch, x_bytes, ARENA_DEFAULT_ALIGN_BYTES
    ));
    if (!arena_can_alloc_aligned(scratch, y_bytes, ARENA_DEFAULT_ALIGN_BYTES)) {
        arena_rewind(scratch, mark);
        return STATUS_ARENA_EXHAUSTED;
    }
    f64 *y_pre = static_cast<f64 *>(arena_alloc_aligned(
        scratch, y_bytes, ARENA_DEFAULT_ALIGN_BYTES
    ));
    for (u32 m = 0u; m < batch_m; ++m) {
        const f32 *xm = x_in + static_cast<u64>(m) * cols_k;
        f64 *xr = x_rot + static_cast<u64>(m) * cols_k;
        for (u32 base = 0u; base < cols_k; base += EXL3_SUPERTILE_K) {
            f64 tmp[EXL3_SUPERTILE_K];
            for (u32 k = 0u; k < EXL3_SUPERTILE_K; ++k) {
                tmp[k] = static_cast<f64>(xm[base + k]) * static_cast<f64>(suh[base + k]);
            }
            exl3_fwht_128_f64_inplace(tmp);
            std::memcpy(xr + base, tmp, sizeof(tmp));
        }
    }
    Exl3BitWindow windows[EXL3_TILE_ELEMS];
    exl3_build_bit_windows(bits2, windows);
    exl3_accum_raw_tiles_gemm_f64(raw_words, windows, x_rot, batch_m, rows_n, cols_k, bits2, y_pre);
    for (u32 m = 0u; m < batch_m; ++m) {
        exl3_finish_gemm_f64_row(
            y_pre + static_cast<u64>(m) * rows_n, svh, rows_n, y_out + static_cast<u64>(m) * rows_n
        );
    }
    arena_rewind(scratch, mark);
    return STATUS_OK;
}

u16 exl3_f32_to_bf16_rtne(f32 val) noexcept {
    u32 u = 0u;
    std::memcpy(&u, &val, sizeof(u));
    HL_ASSERT(sizeof(u) == sizeof(val) && sizeof(u16) == 2u);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        const u32 qnan = ((u & 0x007FFFFFu) != 0u) ? 0x0040u : 0u;
        HL_ASSERT(((u >> 23u) & 0xFFu) == 0xFFu);
        return static_cast<u16>((u >> 16u) | qnan);
    }
    const u32 rounded = u + 0x7FFFu + ((u >> 16u) & 1u);
    HL_ASSERT((rounded >> 16u) <= 0xFFFFu);
    return static_cast<u16>(rounded >> 16u);
}

static f32 exl3_sqrtf_pure(f32 x) noexcept {
    HL_ASSERT(x >= 0.0f);
    if (x <= 0.0f) { return 0.0f; }
    u32 u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    u = (u >> 1u) + 0x1FC00000u;
    f32 y = 0.0f;
    std::memcpy(&y, &u, sizeof(y));
    for (u32 it = 0u; it < 4u; ++it) { y = 0.5f * (y + x / y); }
    HL_ASSERT(y > 0.0f && sizeof(y) == 4u);
    return y;
}

static void exl3_build_mul1_bsum_lut(f32 lut[1024]) noexcept {
    HL_ASSERT(lut != nullptr && EXL3_C_MUL1_F32 > 0.0f);
    for (u32 b = 0u; b <= 1020u; ++b) {
        const f32 vf = static_cast<f32>(1024u + b) * EXL3_C_MUL1_F32 + EXL3_D_MUL1_F32;
        lut[b] = exl3_f16_to_f32(exl3_f32_to_f16_rtne(vf));
    }
    for (u32 b = 1021u; b < 1024u; ++b) { lut[b] = 0.0f; }
    HL_ASSERT(lut[510] > -0.2f && lut[510] < 0.2f);
}

static i32 exl3_q4s_quant_i4(f32 v) noexcept {
    HL_ASSERT(v == v);
    const f32 r = (v >= 0.0f) ? (v + 0.5f) : (v - 0.5f);
    i32 q = 0;
    if (r <= -8.0f) { q = -8; }
    else if (r >= 7.0f) { q = 7; }
    else { q = static_cast<i32>(r); }
    HL_ASSERT(q >= -8 && q <= 7 && sizeof(i32) == 4u);
    return q;
}

static void exl3_q4lh_quant_row128(
    const f32 w[EXL3_SUPERTILE_K],
    u8 idx_out[EXL3_SUPERTILE_K],
    u16 *sc_bf16_out
) noexcept {
    HL_ASSERT(w != nullptr && idx_out != nullptr && sc_bf16_out != nullptr);
    f32 sum_sq = 0.0f;
    for (u32 c = 0u; c < EXL3_SUPERTILE_K; ++c) { sum_sq += w[c] * w[c]; }
    const f32 rms = exl3_sqrtf_pure(sum_sq * (1.0f / 128.0f));
    if (rms < 1e-12f) {
        *sc_bf16_out = 0u;
        for (u32 c = 0u; c < EXL3_SUPERTILE_K; ++c) { idx_out[c] = 8u; }
        return;
    }
    const f32 s0 = rms * 0.3352f, inv0 = 1.0f / s0;
    f32 dot_wq = 0.0f, dot_qq = 0.0f;
    for (u32 c = 0u; c < EXL3_SUPERTILE_K; ++c) {
        const i32 q = exl3_q4s_quant_i4(w[c] * inv0);
        const f32 fq = static_cast<f32>(q);
        dot_wq += w[c] * fq;
        dot_qq += fq * fq;
    }
    const f32 s1 = (dot_qq > 0.0f && dot_wq > 0.0f) ? (dot_wq / dot_qq) : s0;
    const f32 inv1 = 1.0f / s1;
    f32 dot_wq2 = 0.0f, dot_qq2 = 0.0f;
    for (u32 c = 0u; c < EXL3_SUPERTILE_K; ++c) {
        const i32 q = exl3_q4s_quant_i4(w[c] * inv1);
        idx_out[c] = static_cast<u8>(q + 8);
        const f32 fq = static_cast<f32>(q);
        dot_wq2 += w[c] * fq;
        dot_qq2 += fq * fq;
    }
    const f32 s2 = (dot_qq2 > 0.0f && dot_wq2 > 0.0f) ? (dot_wq2 / dot_qq2) : s1;
    *sc_bf16_out = exl3_f32_to_bf16_rtne(s2);
    HL_ASSERT(s1 > 0.0f && s2 > 0.0f);
}

static void exl3_transquant_supertile_q4lh(
    const u8 *raw_bytes,
    const Exl3BitWindow windows[EXL3_TILE_ELEMS],
    const f32 bsum_lut[1024],
    u32 raw_tn,
    u32 raw_bits2,
    u32 sn,
    u32 sk,
    f32 w_mat[EXL3_SUPERTILE_N][EXL3_SUPERTILE_K],
    u8 *st_out
) noexcept {
    HL_ASSERT(raw_bytes != nullptr && windows != nullptr && bsum_lut != nullptr);
    HL_ASSERT(w_mat != nullptr && st_out != nullptr && exl3_valid_bits2(raw_bits2));
    const u32 tile_bytes = 16u * raw_bits2, nwords = 4u * raw_bits2;
    for (u32 kt = 0u; kt < EXL3_SUPERTILE_KT; ++kt) {
        const u32 raw_k = sk * EXL3_SUPERTILE_KT + kt;
        for (u32 nt = 0u; nt < EXL3_SUPERTILE_NT; ++nt) {
            const u32 raw_n = sn * EXL3_SUPERTILE_NT + nt;
            const u64 tidx = static_cast<u64>(raw_k) * static_cast<u64>(raw_tn) + raw_n;
            const u8 *src_tile = raw_bytes + tidx * static_cast<u64>(tile_bytes);
            u32 words[EXL3_MAX_WORDS_PER_LANE];
            for (u32 w = 0u; w < nwords; ++w) {
                std::memcpy(&words[w], src_tile + static_cast<u64>(w) * 4u, sizeof(u32));
            }
            for (u32 j = 0u; j < EXL3_TILE_ELEMS; ++j) {
                const Exl3BitWindow &b = windows[j];
                const u16 st = exl3_extract_state(words[b.word0], words[b.word1], b.bit_offset);
                w_mat[nt * 16u + (b.dst_idx & 15u)][kt * 16u + (b.dst_idx >> 4u)] =
                    bsum_lut[exl3_mul1_bsum(st)];
            }
        }
    }
    u8 qidx[EXL3_SUPERTILE_N][EXL3_SUPERTILE_K];
    u16 sc[EXL3_SUPERTILE_N] = {};
    for (u32 r = 0u; r < EXL3_SUPERTILE_N; ++r) {
        exl3_q4lh_quant_row128(w_mat[r], qidx[r], &sc[r]);
    }
    for (u32 kc = 0u; kc < 32u; ++kc) {
        for (u32 r = 0u; r < 32u; ++r) {
            for (u32 t = 0u; t < 4u; ++t) {
                st_out[kc * 128u + r * 4u + t] = static_cast<u8>(
                    (qidx[r + 32u][kc * 4u + t] << 4u) | qidx[r][kc * 4u + t]);
            }
        }
    }
    std::memcpy(st_out + 4096u, sc, EXL3_SUPERTILE_N * sizeof(u16));
    HL_ASSERT(tile_bytes > 0u && nwords <= EXL3_MAX_WORDS_PER_LANE);
}

Status exl3_transquant_raw_to_q4lh(
    const u16 *raw_words,
    u32 rows_n,
    u32 cols_k,
    u32 raw_bits2,
    u8 *q4lh_out
) noexcept {
    if (!exl3_valid_bits2(raw_bits2)) { return STATUS_INVALID_BITS2; }
    if (raw_words == nullptr || q4lh_out == nullptr ||
        rows_n == 0u || (rows_n % EXL3_SUPERTILE_N) != 0u ||
        cols_k == 0u || (cols_k % EXL3_SUPERTILE_K) != 0u) {
        return STATUS_INVALID_ARG;
    }
    Exl3BitWindow windows[EXL3_TILE_ELEMS];
    exl3_build_bit_windows(raw_bits2, windows);
    f32 bsum_lut[1024];
    exl3_build_mul1_bsum_lut(bsum_lut);
    f32 w_mat[EXL3_SUPERTILE_N][EXL3_SUPERTILE_K];
    const u32 raw_tn = rows_n / EXL3_TILE_DIM;
    const u32 sk_count = cols_k / EXL3_SUPERTILE_K;
    const u32 sn_count = rows_n / EXL3_SUPERTILE_N;
    const u8 *raw_bytes = reinterpret_cast<const u8 *>(raw_words);
    for (u32 sn = 0u; sn < sn_count; ++sn) {
        for (u32 sk = 0u; sk < sk_count; ++sk) {
            const u64 st_idx = static_cast<u64>(sn) * static_cast<u64>(sk_count) + sk;
            exl3_transquant_supertile_q4lh(raw_bytes, windows, bsum_lut, raw_tn, raw_bits2,
                sn, sk, w_mat, q4lh_out + st_idx * EXL3_Q4LH_SUPERTILE_BYTES);
        }
    }
    HL_ASSERT(sn_count > 0u && sk_count > 0u && raw_tn > 0u);
    return STATUS_OK;
}

} // namespace hexlight
