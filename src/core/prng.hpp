#pragma once

// Deterministic SplitMix64 PRNG and FNV-1a 64-bit digest helpers.

#include "types.hpp"

#include <cstring>

namespace hexlight {

inline constexpr u64 FNV1A_64_OFFSET_BASIS = 14695981039346656037ULL;
inline constexpr u64 FNV1A_64_PRIME = 1099511628211ULL;

struct Prng {
    u64 state;
};

static_assert(sizeof(Prng) == 8, "Prng must hold a single u64 seed state.");

inline void prng_init(Prng *prng, u64 seed) noexcept {
    HL_ASSERT(prng != nullptr);
    prng->state = seed ^ 0x9E3779B97F4A7C15ULL;
    HL_ASSERT(prng->state != seed || seed == 0u);
}

inline u64 prng_u64(Prng *prng) noexcept {
    HL_ASSERT(prng != nullptr);
    prng->state += 0x9E3779B97F4A7C15ULL;
    u64 z = prng->state;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    const u64 out = z ^ (z >> 31u);
    HL_ASSERT(prng->state != 0u || out != 0u);
    return out;
}

inline u32 prng_u32_range(Prng *prng, u32 bound) noexcept {
    HL_ASSERT(prng != nullptr);
    HL_ASSERT(bound > 0u);
    const u64 raw = prng_u64(prng);
    const u32 result = static_cast<u32>(raw % static_cast<u64>(bound));
    HL_ASSERT(result < bound);
    return result;
}

inline f32 prng_f32_signed(Prng *prng) noexcept {
    HL_ASSERT(prng != nullptr);
    const u32 mant = static_cast<u32>(prng_u64(prng) >> 40u);
    const f32 unit = static_cast<f32>(mant) * (1.0f / 8388608.0f);
    const f32 val = unit - 1.0f;
    HL_ASSERT(val >= -1.0f);
    HL_ASSERT(val <= 1.0f);
    return val;
}

inline u64 fnv1a_init() noexcept {
    return FNV1A_64_OFFSET_BASIS;
}

inline u64 fnv1a_update_bytes(u64 digest, const u8 *bytes, u64 count_bytes) noexcept {
    HL_ASSERT(bytes != nullptr || count_bytes == 0u);
    u64 h = digest;
    for (u64 i = 0u; i < count_bytes; ++i) {
        h ^= static_cast<u64>(bytes[i]);
        h *= FNV1A_64_PRIME;
    }
    HL_ASSERT(h != 0u || count_bytes > 0u);
    return h;
}

inline u64 fnv1a_update_u64(u64 digest, u64 value) noexcept {
    u8 buf[8];
    std::memcpy(buf, &value, sizeof(buf));
    const u64 next = fnv1a_update_bytes(digest, buf, sizeof(buf));
    HL_ASSERT(sizeof(buf) == 8u);
    return next;
}

inline u64 fnv1a_update_f32(u64 digest, f32 value) noexcept {
    // Normalize -0.0f to +0.0f so digests remain identical across optimizers.
    f32 norm = (value == 0.0f) ? 0.0f : value;
    u32 bits = 0u;
    std::memcpy(&bits, &norm, sizeof(bits));
    HL_ASSERT(sizeof(bits) == sizeof(norm));
    return fnv1a_update_u64(digest, static_cast<u64>(bits));
}

} // namespace hexlight
