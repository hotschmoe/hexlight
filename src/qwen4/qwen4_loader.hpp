#pragma once

// Host Windows ARM64 multi-shard safetensors loader, SN-major repacker, and NVMe NGram reader.

#include "../core/types.hpp"
#include "../htp/htp_infer_proto.h"
#include "qwen4_ngram.hpp"

namespace hexlight {

inline constexpr u32 QWEN4_NGRAM_CACHE_SLOTS = 4096u;

struct Qwen4NgramCacheSlot {
    u64 row_id;
    u16 packed[QWEN4_NGRAM_WORDS_K4];
    u16 valid;
};

struct Qwen4HostFiles {
    void *embed_map_view;
    void *embed_map_handle;
    void *embed_file_handle;
    const u16 *embed_bf16;
    u32 embed_vocab;
    u32 embed_dim;
    void *ngram_file_handle;
    void *ngram_events[QWEN4_NGRAM_MAX_HEADS];
    Qwen4NgramMeta ngram_meta;
    Qwen4NgramCacheSlot *ngram_cache;
    u32 ngram_cache_mask;
    u32 pad0;
    u64 ngram_disk_reads;
    u64 ngram_cache_hits;
};

using Qwen4AllocSlabFn = void *(*)(void *user, u64 bytes) noexcept;

void qwen4_host_files_close(Qwen4HostFiles *hf) noexcept;

bool qwen4_host_lookup_embed_and_ple(
    Qwen4HostFiles *hf,
    Qwen4NgramState *ng_st,
    u32 tok_id,
    f32 *input_emb_out,
    f32 *ple_emb_out
) noexcept;

bool qwen4_load_real_model_dir(
    const char *model_dir,
    u32 max_seq_len,
    bool kv_int8,
    bool hc_int8,
    u32 quant_mode,
    bool enable_mtp,
    Qwen4AllocSlabFn alloc_fn,
    void *alloc_user,
    htp_model_cfg *cfg_out,
    htp_layer_desc *layers_out,
    void *slab_ptrs[HTP_INFER_MAX_SLABS],
    u64 slab_caps[HTP_INFER_MAX_SLABS],
    u64 slab_used[HTP_INFER_MAX_SLABS],
    u32 slab_flags[HTP_INFER_MAX_SLABS],
    u32 *num_slabs_out,
    Qwen4HostFiles *host_out
) noexcept;

} // namespace hexlight
