#pragma once

// Static bump arena with rewind-zeroing and zero post-init heap allocation.

#include "types.hpp"

#include <cstring>

namespace hexlight {

inline constexpr u64 ARENA_DEFAULT_ALIGN_BYTES = 128u;

struct Arena {
    u8 *base;
    u64 capacity_bytes;
    u64 offset_bytes;
    u64 high_water_bytes;
};

static_assert(sizeof(Arena) == 32, "Arena layout must remain compact.");

inline void arena_init(Arena *arena, u8 *storage, u64 capacity_bytes) noexcept {
    HL_ASSERT(arena != nullptr);
    HL_ASSERT(storage != nullptr);
    HL_ASSERT(capacity_bytes > 0u);
    HL_ASSERT(is_aligned_ptr(storage, ARENA_DEFAULT_ALIGN_BYTES));

    std::memset(storage, 0, capacity_bytes);
    arena->base = storage;
    arena->capacity_bytes = capacity_bytes;
    arena->offset_bytes = 0u;
    arena->high_water_bytes = 0u;
}

inline u64 arena_checkpoint(const Arena *arena) noexcept {
    HL_ASSERT(arena != nullptr);
    HL_ASSERT(arena->base != nullptr);
    HL_ASSERT(arena->offset_bytes <= arena->capacity_bytes);
    return arena->offset_bytes;
}

inline void arena_rewind(Arena *arena, u64 mark_bytes) noexcept {
    HL_ASSERT(arena != nullptr);
    HL_ASSERT(arena->base != nullptr);
    HL_ASSERT(mark_bytes <= arena->offset_bytes);
    HL_ASSERT(arena->offset_bytes <= arena->capacity_bytes);

    const u64 clear_bytes = arena->offset_bytes - mark_bytes;
    if (clear_bytes > 0u) {
        std::memset(arena->base + mark_bytes, 0, clear_bytes);
    }
    arena->offset_bytes = mark_bytes;
    HL_ASSERT(arena->offset_bytes == mark_bytes);
}

inline bool arena_can_alloc_aligned(
    const Arena *arena,
    u64 size_bytes,
    u64 align_bytes
) noexcept {
    HL_ASSERT(arena != nullptr);
    HL_ASSERT(is_power_of_two_u64(align_bytes));
    if (arena->base == nullptr || size_bytes == 0u ||
        align_bytes > ARENA_DEFAULT_ALIGN_BYTES ||
        arena->offset_bytes > arena->capacity_bytes) {
        return false;
    }
    const u64 mask = align_bytes - 1u;
    if (arena->offset_bytes > (~u64{0}) - mask) {
        return false;
    }
    const u64 start = (arena->offset_bytes + mask) & ~mask;
    return start <= arena->capacity_bytes && size_bytes <= arena->capacity_bytes - start;
}

inline void *arena_alloc_aligned(
    Arena *arena,
    u64 size_bytes,
    u64 align_bytes
) noexcept {
    HL_ASSERT(arena != nullptr);
    HL_ASSERT(arena->base != nullptr);
    HL_ASSERT(size_bytes > 0u);
    HL_ASSERT(is_power_of_two_u64(align_bytes));
    HL_ASSERT(align_bytes <= ARENA_DEFAULT_ALIGN_BYTES);

    const u64 start = align_up_u64(arena->offset_bytes, align_bytes);
    HL_ASSERT(start <= arena->capacity_bytes);
    HL_ASSERT(size_bytes <= arena->capacity_bytes - start);

    u8 *ptr = arena->base + start;
    std::memset(ptr, 0, size_bytes);
    arena->offset_bytes = start + size_bytes;
    if (arena->offset_bytes > arena->high_water_bytes) {
        arena->high_water_bytes = arena->offset_bytes;
    }

    HL_ASSERT(is_aligned_ptr(ptr, align_bytes));
    HL_ASSERT(arena->offset_bytes <= arena->capacity_bytes);
    return ptr;
}

} // namespace hexlight
