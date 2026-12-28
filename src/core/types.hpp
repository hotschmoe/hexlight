#pragma once

// Core fixed-width types, assertion macro, and status codes for hexlight.

#include <cstdint>

namespace hexlight {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i8 = std::int8_t;
using i16 = std::int16_t;
using i32 = std::int32_t;
using i64 = std::int64_t;
using f32 = float;
using f64 = double;

static_assert(sizeof(u8) == 1, "u8 must be 1 byte.");
static_assert(sizeof(u16) == 2, "u16 must be 2 bytes.");
static_assert(sizeof(u32) == 4, "u32 must be 4 bytes.");
static_assert(sizeof(u64) == 8, "u64 must be 8 bytes.");
static_assert(sizeof(i8) == 1, "i8 must be 1 byte.");
static_assert(sizeof(i16) == 2, "i16 must be 2 bytes.");
static_assert(sizeof(i32) == 4, "i32 must be 4 bytes.");
static_assert(sizeof(i64) == 8, "i64 must be 8 bytes.");
static_assert(sizeof(f32) == 4, "f32 must be 4 bytes.");
static_assert(sizeof(f64) == 8, "f64 must be 8 bytes.");

enum Status : u32 {
    STATUS_OK = 0,
    STATUS_INVALID_ARG = 1,
    STATUS_INVALID_BITS2 = 2,
    STATUS_ALIGNMENT_ERROR = 3,
    STATUS_VTCM_EXHAUSTED = 4,
    STATUS_ARENA_EXHAUSTED = 5,
    STATUS_ORACLE_MISMATCH = 6,
    STATUS_IO_ERROR = 7,
    STATUS_FORMAT_ERROR = 8,
    STATUS_TRUNCATED = 9,
    STATUS_UNSUPPORTED_CODEBOOK = 10,
    STATUS_SHAPE_MISMATCH = 11,
    STATUS_MISSING_TENSOR = 12,
    STATUS_CHECKSUM_MISMATCH = 13,
    STATUS_QUEUE_FULL = 14,
    STATUS_QUEUE_EMPTY = 15,
};

[[noreturn]] inline void hl_trap() noexcept {
    // Pure CPU trap keeps assertion checks active in release without adding syscalls.
    __builtin_trap();
}

#define HL_ASSERT(cond) \
    do { \
        if (!(cond)) { \
            ::hexlight::hl_trap(); \
        } \
    } while (0)

inline constexpr bool is_power_of_two_u64(u64 value) noexcept {
    return value != 0u && (value & (value - 1u)) == 0u;
}

inline u64 align_up_u64(u64 value, u64 align_bytes) noexcept {
    HL_ASSERT(is_power_of_two_u64(align_bytes));
    HL_ASSERT(value <= (~u64{0}) - (align_bytes - 1u));
    const u64 mask = align_bytes - 1u;
    const u64 aligned = (value + mask) & ~mask;
    HL_ASSERT(aligned >= value);
    HL_ASSERT((aligned & mask) == 0u);
    return aligned;
}

inline bool is_aligned_ptr(const void *ptr, u64 align_bytes) noexcept {
    HL_ASSERT(is_power_of_two_u64(align_bytes));
    if (ptr == nullptr) {
        return false;
    }
    const u64 addr = reinterpret_cast<std::uintptr_t>(ptr);
    const bool aligned = (addr & (align_bytes - 1u)) == 0u;
    return aligned;
}

} // namespace hexlight
