#pragma once

// Zero-dependency safetensors binary and JSON header parser.

#include "../core/arena.hpp"
#include "../core/types.hpp"

#include <cstdint>
#include <cstring>

namespace hexlight {

inline constexpr u64 ST_MAX_HEADER_BYTES = 64ULL * 1024ULL * 1024ULL;
inline constexpr u32 ST_MAX_RANK = 6u;
inline constexpr u32 ST_MAX_JSON_SKIP_DEPTH = 16u;

enum StDtype : u8 {
    ST_DTYPE_UNKNOWN = 0u,
    ST_DTYPE_BOOL = 1u,
    ST_DTYPE_U8 = 2u,
    ST_DTYPE_I8 = 3u,
    ST_DTYPE_F8_E5M2 = 4u,
    ST_DTYPE_F8_E4M3 = 5u,
    ST_DTYPE_I16 = 6u,
    ST_DTYPE_U16 = 7u,
    ST_DTYPE_F16 = 8u,
    ST_DTYPE_BF16 = 9u,
    ST_DTYPE_I32 = 10u,
    ST_DTYPE_U32 = 11u,
    ST_DTYPE_F32 = 12u,
    ST_DTYPE_I64 = 13u,
    ST_DTYPE_U64 = 14u,
    ST_DTYPE_F64 = 15u,
};

struct StTensorDesc {
    u64 data_begin;
    u64 data_end;
    u32 shape[ST_MAX_RANK];
    u32 name_offset;
    u32 name_len;
    u32 name_hash;
    u8 dtype;
    u8 rank;
    u16 flags;
};

static_assert(sizeof(StTensorDesc) == 56, "StTensorDesc must remain 56 bytes.");

struct StHeader {
    const u8 *header_json;
    u64 header_len;
    u64 payload_offset;
    u64 payload_bytes;
    StTensorDesc *tensors;
    u32 *hash_slots;
    u32 tensor_count;
    u32 hash_cap;
};

u64 st_dtype_bytes(u8 dtype) noexcept;
bool st_parse_dtype(const u8 *str, u32 len, u8 *dtype_out) noexcept;
u32 st_fnv1a_32_update(u32 h, const u8 *bytes, u32 len) noexcept;
u32 st_fnv1a_32(const u8 *bytes, u32 len) noexcept;

Status st_parse_header_json(
    const u8 *header_json,
    u64 header_len,
    u64 payload_bytes,
    Arena *arena,
    StHeader *out
) noexcept;

Status st_parse_buffer(
    const u8 *file_bytes,
    u64 file_size_bytes,
    Arena *arena,
    StHeader *out
) noexcept;

bool st_find_tensor(
    const StHeader *hdr,
    const u8 *name,
    u32 name_len,
    u32 *idx_out
) noexcept;

bool st_find_tensor_with_suffix(
    const StHeader *hdr,
    const u8 *prefix,
    u32 prefix_len,
    const char *suffix,
    u32 *idx_out
) noexcept;

} // namespace hexlight
