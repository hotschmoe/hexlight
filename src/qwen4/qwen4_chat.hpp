#pragma once

// Pure-core Qwen4 OpenAI chat/tool-call JSON parser, segment renderer, and XML tool parser.

#include "../core/arena.hpp"
#include "../core/types.hpp"
#include "qwen4_bpe.hpp"

namespace hexlight {

inline constexpr u32 QWEN4_CHAT_MAX_STOPS = 4u;
inline constexpr u32 QWEN4_CHAT_MAX_STOP_LEN = 32u;

inline constexpr u32 QWEN4_EFFORT_UNSET = 0u;
inline constexpr u32 QWEN4_EFFORT_OFF = 1u;
inline constexpr u32 QWEN4_EFFORT_LOW = 2u;
inline constexpr u32 QWEN4_EFFORT_HIGH = 3u;
inline constexpr u32 QWEN4_EFFORT_XHIGH = 4u;

struct Qwen4ChatReq {
    u64 seed;
    u32 max_tokens;
    f32 temperature;
    u32 top_k;
    i32 enable_thinking;
    u32 reasoning_effort;
    u32 stop_count;
    u32 n_prompt_toks;
    u32 system_prefix_toks;
    char model[64];
    bool stream;
    bool include_usage;
    bool ignore_eos;
    bool preserve_thinking;
    bool prefilled_think;
    char stop_strs[QWEN4_CHAT_MAX_STOPS][QWEN4_CHAT_MAX_STOP_LEN];
};

struct Qwen4ToolCall {
    char id[24];
    char name[64];
    char args_json[8192];
    u32 args_len;
};

Status qwen4_chat_parse_and_tokenize(
    const Qwen4Bpe *bpe,
    const char *body,
    u32 body_len,
    Arena *scratch,
    Qwen4ChatReq *req_out,
    u32 *toks_out,
    u32 max_toks
) noexcept;

bool qwen4_parse_tool_call_xml(
    const char *xml,
    u32 xml_len,
    Qwen4ToolCall *out
) noexcept;

} // namespace hexlight
