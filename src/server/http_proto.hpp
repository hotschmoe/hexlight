#pragma once

// Zero-allocation HTTP/1.1 + OpenAI-compatible JSON/SSE codec for NPU-only inference server.

#include "../core/types.hpp"

namespace hexlight {

inline constexpr u32 HL_HTTP_MAX_PROMPT = 8192u;
inline constexpr u32 HL_HTTP_MAX_MODEL = 64u;

enum HlHttpMethod : u32 {
    HL_HTTP_UNKNOWN = 0u,
    HL_HTTP_GET = 1u,
    HL_HTTP_POST = 2u,
    HL_HTTP_OPTIONS = 3u,
};

enum HlHttpRoute : u32 {
    HL_ROUTE_UNKNOWN = 0u,
    HL_ROUTE_HEALTH = 1u,
    HL_ROUTE_MODELS = 2u,
    HL_ROUTE_COMPLETIONS = 3u,
    HL_ROUTE_CHAT_COMPLETIONS = 4u,
    HL_ROUTE_METRICS = 5u,
};

struct HlHttpRequest {
    const char *body;
    HlHttpMethod method;
    HlHttpRoute route;
    u32 header_end;
    u32 content_length;
    u32 body_len;
    bool keep_alive;
};

struct HlInferJsonParams {
    u64 seed;
    u32 prompt_len;
    u32 max_tokens;
    f32 temperature;
    u32 top_k;
    bool stream;
    bool ignore_eos;
    char prompt[HL_HTTP_MAX_PROMPT];
    char model[HL_HTTP_MAX_MODEL];
};

struct HlServerMetrics {
    const char *model_id;
    u64 total_cycles;
    u64 attn_cycles;
    u64 moe_cycles;
    u64 lm_head_cycles;
    f64 wall_ms;
    u32 clk_mhz;
    u32 vtcm_kib;
    u32 workers_used;
    u32 slab_maps;
    bool stopped_eos;
};

struct HlRuntimeStats {
    const char *model_id;
    u64 requests_served;
    u64 tokens_generated;
    u64 total_cycles;
    f64 last_step_ms;
    f64 avg_tok_s;
    u64 prefix_cache_hits;
    u64 prefix_cache_saved_tokens;
    u32 clk_mhz;
    u32 vtcm_kib;
    u32 workers;
    u32 slab_maps;
    u32 num_slabs;
    u32 last_gemv_k;
    u32 last_other_k;
    bool ready;
};

struct HlToolCallOut {
    const char *id;
    const char *name;
    const char *args_json;
    u32 args_len;
    u32 reserved;
};

Status hl_http_parse_request(
    const char *raw,
    u32 raw_len,
    HlHttpRequest *req_out
) noexcept;

Status hl_json_parse_infer_req(
    const char *body,
    u32 body_len,
    HlInferJsonParams *out
) noexcept;

u32 hl_http_format_health(
    u32 clk_mhz,
    u32 vtcm_kib,
    u32 workers,
    bool ready,
    char *out_buf,
    u32 out_cap
) noexcept;

u32 hl_http_format_metrics(
    const HlRuntimeStats *st,
    char *out_buf,
    u32 out_cap
) noexcept;

u32 hl_http_format_cors_preflight(char *out_buf, u32 out_cap) noexcept;

u32 hl_http_format_models(
    const char *model_id,
    u32 clk_mhz,
    u32 vtcm_kib,
    char *out_buf,
    u32 out_cap
) noexcept;

u32 hl_http_format_completion(
    const HlInferJsonParams *params,
    const HlServerMetrics *met,
    const char *text,
    u32 text_len,
    u32 prompt_toks,
    u32 gen_toks,
    bool is_chat,
    char *out_buf,
    u32 out_cap
) noexcept;

u32 hl_http_format_sse_header(char *out_buf, u32 out_cap) noexcept;

u32 hl_http_format_sse_chunk_ex(
    const char *model_id,
    const char *piece,
    u32 piece_len,
    bool is_chat,
    u32 finish_kind,
    char *out_buf,
    u32 out_cap
) noexcept;

u32 hl_http_format_sse_chunk(
    const char *model_id,
    const char *piece,
    u32 piece_len,
    bool is_chat,
    bool is_finish,
    char *out_buf,
    u32 out_cap
) noexcept;

u32 hl_http_format_sse_done(char *out_buf, u32 out_cap) noexcept;

u32 hl_http_format_error(
    u32 http_code,
    const char *reason,
    const char *msg,
    char *out_buf,
    u32 out_cap
) noexcept;

u32 hl_http_format_chat_full(
    const char *model_id,
    const char *reasoning,
    u32 reasoning_len,
    const char *content,
    u32 content_len,
    const HlToolCallOut *calls,
    u32 n_calls,
    const char *finish_reason,
    u32 prompt_toks,
    u32 comp_toks,
    f64 ms,
    u32 clk_mhz,
    u32 workers,
    char *out_buf,
    u32 out_cap
) noexcept;

u32 hl_http_format_sse_chat_delta(
    const char *model_id,
    const char *field_name,
    const char *piece,
    u32 piece_len,
    bool include_role,
    char *out_buf,
    u32 out_cap
) noexcept;

u32 hl_http_format_sse_tool_call(
    const char *model_id,
    u32 call_idx,
    const HlToolCallOut *tc,
    bool include_role,
    char *out_buf,
    u32 out_cap
) noexcept;

u32 hl_http_format_sse_chat_finish(
    const char *model_id,
    const char *finish_reason,
    bool include_usage,
    u32 prompt_toks,
    u32 comp_toks,
    char *out_buf,
    u32 out_cap
) noexcept;

} // namespace hexlight
