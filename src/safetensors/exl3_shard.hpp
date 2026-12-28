#pragma once

// EXL3 (mul1) safetensors shard validator and 128-byte-aligned .hlx super-tile container.

#include "safetensors.hpp"
#include "../core/prng.hpp"
#include "../exl3/exl3_codec.hpp"

#include <cstdint>
#include <cstring>

namespace hexlight {

inline constexpr u8 HLX_MAGIC[8] = {'H', 'L', 'X', '1', 'E', 'X', 'L', '3'};
inline constexpr u32 HLX_VERSION = 1u;
inline constexpr u64 HLX_ALIGN_BYTES = 128ULL;

struct Exl3LayerRef {
    u32 name_offset;
    u32 name_len;
    u32 trellis_idx;
    u32 suh_idx;
    u32 svh_idx;
    u32 mul1_idx;
    u32 rows_n;
    u32 cols_k;
    u32 bits2;
    u32 expert_count;
    u32 scale_dtype;
    u32 flags;
    u64 htp_bytes;
    u64 suh_bytes;
    u64 svh_bytes;
};

struct Exl3ShardIndex {
    Exl3LayerRef *layers;
    u32 layer_count;
    u32 non_exl3_tensor_count;
    u32 count_by_bits2[17];
    u32 pad0;
    u64 total_raw_trellis_bytes;
    u64 total_htp_bytes;
    u64 total_scale_bytes;
};

struct HlxFileHeader {
    u8 magic[8];
    u32 version;
    u32 flags;
    u32 layer_count;
    u32 pad0;
    u64 name_table_offset;
    u64 name_table_bytes;
    u64 entry_table_offset;
    u64 entry_table_bytes;
    u64 data_offset;
    u64 total_file_bytes;
    u64 payload_digest_fnv1a;
    u8 reserved[48];
};

static_assert(sizeof(HlxFileHeader) == 128, "HlxFileHeader must be 128 bytes.");

struct HlxLayerEntry {
    u32 name_offset;
    u32 name_len;
    u32 rows_n;
    u32 cols_k;
    u32 bits2;
    u32 expert_count;
    u32 scale_dtype;
    u32 flags;
    u64 htp_offset;
    u64 htp_bytes;
    u64 suh_offset;
    u64 svh_offset;
};

static_assert(sizeof(HlxLayerEntry) == 64, "HlxLayerEntry must be 64 bytes.");

Status exl3_shard_discover(
    const StHeader *st,
    Arena *arena,
    Exl3ShardIndex *out
) noexcept;

Status hlx_plan_layout(
    const StHeader *st,
    const Exl3ShardIndex *shard,
    HlxFileHeader *hdr_out,
    HlxLayerEntry *entries_out
) noexcept;

Status hlx_pack_buffer(
    const u8 *st_file_bytes,
    u64 st_file_size,
    const StHeader *st,
    const Exl3ShardIndex *shard,
    u8 *hlx_out,
    u64 hlx_cap_bytes,
    u64 *hlx_size_out
) noexcept;

Status hlx_validate_buffer(
    const u8 *hlx_bytes,
    u64 hlx_size_bytes,
    bool verify_digest,
    HlxFileHeader *hdr_out,
    const HlxLayerEntry **entries_out
) noexcept;

Status hlx_load_scales_f32(
    const u8 *raw_scales,
    u32 count,
    u32 scale_dtype,
    f32 *out_f32
) noexcept;

} // namespace hexlight
