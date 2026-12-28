#pragma once

// Pure-core Qwen4-35B-A3B full-graph synthetic builder and golden FP32 reference oracle.

#include "../core/arena.hpp"
#include "../core/prng.hpp"
#include "../core/types.hpp"
#include "../htp/htp_infer_proto.h"
#include "../safetensors/exl3_shard.hpp"

namespace hexlight {

Status qwen4_make_mini_cfg(htp_model_cfg *cfg_out) noexcept;
Status qwen4_make_bench_cfg(htp_model_cfg *cfg_out) noexcept;
Status qwen4_make_real_mini_cfg(htp_model_cfg *cfg_out) noexcept;

void qwen4_estimate_synth_slab_bytes_ex(
    const htp_model_cfg *cfg,
    u32 spine_bits2,
    u32 expert_bits2,
    u64 *slab0_bytes_out,
    u64 *slab1_bytes_out
) noexcept;

u64 qwen4_estimate_synth_slab_bytes(const htp_model_cfg *cfg, u32 bits2) noexcept;

Status qwen4_build_real_mini_weights(
    htp_model_cfg *cfg,
    htp_layer_desc *layers_out,
    u64 seed,
    u8 *slab0_buf,
    u64 slab0_cap,
    u8 *slab1_buf,
    u64 slab1_cap,
    u64 *slab0_used_out,
    u64 *slab1_used_out
) noexcept;

Status qwen4_build_synthetic_weights_ex(
    htp_model_cfg *cfg,
    htp_layer_desc *layers_out,
    u32 spine_bits2,
    u32 expert_bits2,
    u64 seed,
    u8 *slab0_buf,
    u64 slab0_cap,
    u8 *slab1_buf,
    u64 slab1_cap,
    u64 *slab0_used_out,
    u64 *slab1_used_out
) noexcept;

Status qwen4_build_synthetic_weights(
    htp_model_cfg *cfg,
    htp_layer_desc *layers_out,
    u32 bits2,
    u64 seed,
    u8 *slab_buf,
    u64 slab_cap,
    u64 *slab_used_out
) noexcept;

Status qwen4_overlay_hlx_weights(
    htp_model_cfg *cfg,
    htp_layer_desc *layers,
    const u8 *hlx_bytes,
    u64 hlx_size,
    u8 *slab0_buf,
    u64 slab0_cap,
    u64 *slab0_used,
    u8 *slab1_buf,
    u64 slab1_cap,
    u64 *slab1_used,
    u32 *matched_out
) noexcept;

Status qwen4_ref_step_slabs(
    const htp_model_cfg *cfg,
    const htp_layer_desc *layers,
    const u8 *const *slabs,
    u32 num_slabs,
    u8 *state_buf,
    Arena *scratch,
    const htp_infer_req *req,
    f32 *logits_out,
    htp_infer_resp *resp_out
) noexcept;

Status qwen4_ref_step(
    const htp_model_cfg *cfg,
    const htp_layer_desc *layers,
    const u8 *slab_buf,
    u8 *state_buf,
    Arena *scratch,
    const htp_infer_req *req,
    f32 *logits_out,
    htp_infer_resp *resp_out
) noexcept;

} // namespace hexlight
