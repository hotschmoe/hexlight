// Pure-core Qwen4 OpenAI chat/tool-call JSON parser and <tool_call> XML parser.

#include "qwen4_chat.hpp"

#include <cstdlib>
#include <cstring>

namespace hexlight {

inline constexpr u32 CHAT_MAX_MSGS = 256u;
inline constexpr u32 CHAT_MAX_TOOLS = 64u;
inline constexpr u32 CHAT_MAX_CALLS = 16u;

struct ChatSpan {
    u32 off;
    u32 len;
};

struct ChatToolCallIn {
    ChatSpan id;
    ChatSpan name;
    ChatSpan args;
};

struct ChatMsgIn {
    u32 role; // 0=system, 1=user, 2=assistant, 3=tool
    ChatSpan content;
    ChatSpan reasoning;
    ChatSpan tool_call_id;
    u32 n_calls;
    ChatToolCallIn calls[CHAT_MAX_CALLS];
};

struct ChatParsedBody {
    u32 n_tools;
    ChatSpan tools[CHAT_MAX_TOOLS];
    u32 n_msgs;
    ChatMsgIn msgs[CHAT_MAX_MSGS];
};

struct ChatTokSink {
    const Qwen4Bpe *bpe;
    u32 *toks;
    u32 max_toks;
    u32 n_toks;
    bool overflow;
};

static void chat_skip_ws(const char *s, u32 len, u32 *p) noexcept {
    HL_ASSERT(s != nullptr && p != nullptr);
    u32 q = *p;
    while (q < len && (s[q] == ' ' || s[q] == '\t' || s[q] == '\n' || s[q] == '\r')) { ++q; }
    *p = q;
    HL_ASSERT(q <= len);
}

static bool chat_hex4(const char *s, u32 *v_out) noexcept {
    HL_ASSERT(s != nullptr && v_out != nullptr);
    u32 v = 0u;
    for (u32 i = 0u; i < 4u; ++i) {
        const char c = s[i];
        v <<= 4u;
        if (c >= '0' && c <= '9') { v |= static_cast<u32>(c - '0'); }
        else if (c >= 'a' && c <= 'f') { v |= static_cast<u32>(c - 'a') + 10u; }
        else if (c >= 'A' && c <= 'F') { v |= static_cast<u32>(c - 'A') + 10u; }
        else { return false; }
    }
    HL_ASSERT(v <= 0xFFFFu);
    *v_out = v;
    return true;
}

static u32 chat_utf8_enc(u32 cp, char *dst, u32 cap) noexcept {
    HL_ASSERT(dst != nullptr && cap >= 4u);
    if (cp < 0x80u) { dst[0] = static_cast<char>(cp); return 1u; }
    if (cp < 0x800u) {
        dst[0] = static_cast<char>(0xC0u | (cp >> 6u));
        dst[1] = static_cast<char>(0x80u | (cp & 0x3Fu));
        return 2u;
    }
    if (cp < 0x10000u) {
        dst[0] = static_cast<char>(0xE0u | (cp >> 12u));
        dst[1] = static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu));
        dst[2] = static_cast<char>(0x80u | (cp & 0x3Fu));
        return 3u;
    }
    HL_ASSERT(cp <= 0x10FFFFu);
    dst[0] = static_cast<char>(0xF0u | (cp >> 18u));
    dst[1] = static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu));
    dst[2] = static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu));
    dst[3] = static_cast<char>(0x80u | (cp & 0x3Fu));
    return 4u;
}

static bool chat_read_str(
    const char *s,
    u32 len,
    u32 *p,
    char *out,
    u32 cap,
    u32 *olen_out
) noexcept {
    HL_ASSERT(s != nullptr && p != nullptr && out != nullptr && olen_out != nullptr);
    u32 q = *p;
    if (q >= len || s[q] != '"') { return false; }
    ++q;
    u32 o = 0u;
    while (q < len && s[q] != '"') {
        if (s[q] == '\\') {
            if (++q >= len) { return false; }
            const char e = s[q++];
            if (e == 'u') {
                u32 u1 = 0u;
                if (q + 4u > len || !chat_hex4(s + q, &u1)) { return false; }
                q += 4u;
                if (u1 >= 0xD800u && u1 <= 0xDBFFu && q + 6u <= len &&
                    s[q] == '\\' && s[q + 1u] == 'u') {
                    u32 u2 = 0u;
                    if (chat_hex4(s + q + 2u, &u2) && u2 >= 0xDC00u && u2 <= 0xDFFFu) {
                        u1 = 0x10000u + (((u1 - 0xD800u) << 10u) | (u2 - 0xDC00u));
                        q += 6u;
                    }
                }
                if (o + 4u >= cap) { return false; }
                o += chat_utf8_enc(u1, out + o, cap - o);
            } else {
                if (o + 1u >= cap) { return false; }
                char c = e;
                if (e == 'n') { c = '\n'; }
                else if (e == 'r') { c = '\r'; }
                else if (e == 't') { c = '\t'; }
                else if (e == 'b') { c = '\b'; }
                else if (e == 'f') { c = '\f'; }
                out[o++] = c;
            }
        } else {
            if (o + 1u >= cap) { return false; }
            out[o++] = s[q++];
        }
    }
    if (q >= len || s[q] != '"') { return false; }
    out[o] = '\0';
    *p = q + 1u;
    *olen_out = o;
    HL_ASSERT(o < cap);
    return true;
}

static bool chat_skip_val(const char *s, u32 len, u32 *p) noexcept {
    HL_ASSERT(s != nullptr && p != nullptr);
    chat_skip_ws(s, len, p);
    u32 q = *p;
    if (q >= len) { return false; }
    if (s[q] == '"') {
        ++q;
        while (q < len && s[q] != '"') { q += (s[q] == '\\' && q + 1u < len) ? 2u : 1u; }
        if (q >= len) { return false; }
        *p = q + 1u;
        return true;
    }
    if (s[q] != '{' && s[q] != '[') {
        while (q < len && s[q] != ',' && s[q] != '}' && s[q] != ']' &&
               s[q] != ' ' && s[q] != '\t' && s[q] != '\n' && s[q] != '\r') { ++q; }
        const bool moved = (q > *p);
        *p = q;
        return moved;
    }
    u32 d = 0u;
    while (q < len) {
        if (s[q] == '"') {
            ++q;
            while (q < len && s[q] != '"') { q += (s[q] == '\\' && q + 1u < len) ? 2u : 1u; }
            if (q >= len) { return false; }
            ++q;
            continue;
        }
        if (s[q] == '{' || s[q] == '[') { ++d; }
        else if (s[q] == '}' || s[q] == ']') {
            if (d == 0u || --d == 0u) { *p = q + 1u; return true; }
        }
        ++q;
    }
    HL_ASSERT(d == 0u);
    return false;
}

static bool chat_read_u64(const char *s, u32 len, u32 *p, u64 *v_out) noexcept {
    HL_ASSERT(s != nullptr && p != nullptr && v_out != nullptr);
    u32 q = *p, d = 0u;
    u64 v = 0ULL;
    while (q < len && s[q] >= '0' && s[q] <= '9') {
        v = v * 10ULL + static_cast<u64>(s[q++] - '0');
        ++d;
    }
    *p = q;
    *v_out = v;
    HL_ASSERT(*p <= len);
    return d > 0u;
}

static bool chat_read_f32(const char *s, u32 len, u32 *p, f32 *v_out) noexcept {
    HL_ASSERT(s != nullptr && p != nullptr && v_out != nullptr);
    char buf[48] = {};
    u32 q = *p, i = 0u;
    while (q < len && i + 1u < sizeof(buf) &&
           ((s[q] >= '0' && s[q] <= '9') || s[q] == '.' || s[q] == '-' ||
            s[q] == '+' || s[q] == 'e' || s[q] == 'E')) {
        buf[i++] = s[q++];
    }
    if (i == 0u) { return false; }
    *p = q;
    *v_out = static_cast<f32>(std::strtod(buf, nullptr));
    HL_ASSERT(i < sizeof(buf));
    return true;
}

static bool chat_read_bool(const char *s, u32 len, u32 *p, bool *b_out) noexcept {
    HL_ASSERT(s != nullptr && p != nullptr && b_out != nullptr);
    if (*p + 4u <= len && std::memcmp(s + *p, "true", 4u) == 0) {
        *p += 4u;
        *b_out = true;
        return true;
    }
    if (*p + 5u <= len && std::memcmp(s + *p, "false", 5u) == 0) {
        *p += 5u;
        *b_out = false;
        return true;
    }
    return false;
}

static u32 chat_parse_effort_str(const char *s, u32 n) noexcept {
    HL_ASSERT(s != nullptr || n == 0u);
    if ((n == 3u && std::memcmp(s, "off", 3u) == 0) ||
        (n == 4u && std::memcmp(s, "none", 4u) == 0)) { return QWEN4_EFFORT_OFF; }
    if ((n == 3u && std::memcmp(s, "low", 3u) == 0) ||
        (n == 7u && std::memcmp(s, "minimal", 7u) == 0)) { return QWEN4_EFFORT_LOW; }
    if ((n == 4u && std::memcmp(s, "high", 4u) == 0) ||
        (n == 6u && std::memcmp(s, "medium", 6u) == 0)) { return QWEN4_EFFORT_HIGH; }
    if (n == 5u && std::memcmp(s, "xhigh", 5u) == 0) { return QWEN4_EFFORT_XHIGH; }
    HL_ASSERT(n <= 4096u);
    return QWEN4_EFFORT_UNSET;
}

static bool chat_parse_content(
    const char *s,
    u32 len,
    u32 *p,
    Arena *ar,
    ChatSpan *span_out
) noexcept {
    HL_ASSERT(s != nullptr && p != nullptr && ar != nullptr && span_out != nullptr);
    chat_skip_ws(s, len, p);
    const u32 q0 = *p;
    if (q0 >= len) { return false; }
    if (s[q0] == '"') {
        const u32 cap = len - q0 + 8u;
        auto *dst = static_cast<char *>(arena_alloc_aligned(ar, cap, 8u));
        u32 olen = 0u;
        if (!dst || !chat_read_str(s, len, p, dst, cap, &olen)) { return false; }
        span_out->off = static_cast<u32>(reinterpret_cast<const u8 *>(dst) - ar->base);
        span_out->len = olen;
        return true;
    }
    if (s[q0] == 'n' && q0 + 4u <= len && std::memcmp(s + q0, "null", 4u) == 0) {
        *p = q0 + 4u;
        *span_out = {0u, 0u};
        return true;
    }
    if (s[q0] != '[') { return chat_skip_val(s, len, p); }
    *p = q0 + 1u;
    const u32 cap = len - q0 + 8u;
    auto *acc = static_cast<char *>(arena_alloc_aligned(ar, cap, 8u));
    if (!acc) { return false; }
    u32 acc_len = 0u;
    char kbuf[64] = {};
    u32 klen = 0u;
    for (;;) {
        chat_skip_ws(s, len, p);
        if (*p >= len) { return false; }
        if (s[*p] == ']') { *p += 1u; break; }
        if (s[*p] == '"') {
            u32 pl = 0u;
            if (!chat_read_str(s, len, p, acc + acc_len, cap - acc_len, &pl)) { return false; }
            acc_len += pl;
        } else if (s[*p] == '{') {
            *p += 1u;
            for (;;) {
                chat_skip_ws(s, len, p);
                if (*p >= len) { return false; }
                if (s[*p] == '}') { *p += 1u; break; }
                if (!chat_read_str(s, len, p, kbuf, sizeof(kbuf), &klen)) { return false; }
                chat_skip_ws(s, len, p);
                if (*p >= len || s[*p] != ':') { return false; }
                *p += 1u;
                chat_skip_ws(s, len, p);
                if (klen == 4u && std::memcmp(kbuf, "text", 4u) == 0 && s[*p] == '"') {
                    u32 pl = 0u;
                    if (!chat_read_str(s, len, p, acc + acc_len, cap - acc_len, &pl)) {
                        return false;
                    }
                    acc_len += pl;
                } else if (!chat_skip_val(s, len, p)) { return false; }
                chat_skip_ws(s, len, p);
                if (*p < len && s[*p] == ',') { *p += 1u; }
            }
        } else if (!chat_skip_val(s, len, p)) { return false; }
        chat_skip_ws(s, len, p);
        if (*p < len && s[*p] == ',') { *p += 1u; }
    }
    span_out->off = static_cast<u32>(reinterpret_cast<const u8 *>(acc) - ar->base);
    span_out->len = acc_len;
    return true;
}

static bool chat_parse_tc_item(
    const char *s,
    u32 len,
    u32 *p,
    Arena *ar,
    ChatToolCallIn *tc
) noexcept {
    HL_ASSERT(s != nullptr && p != nullptr && ar != nullptr && tc != nullptr);
    chat_skip_ws(s, len, p);
    if (*p >= len || s[*p] != '{') { return false; }
    *p += 1u;
    char kbuf[64] = {};
    u32 klen = 0u;
    for (;;) {
        chat_skip_ws(s, len, p);
        if (*p >= len) { return false; }
        if (s[*p] == '}') { *p += 1u; return true; }
        if (!chat_read_str(s, len, p, kbuf, sizeof(kbuf), &klen)) { return false; }
        chat_skip_ws(s, len, p);
        if (*p >= len || s[*p] != ':') { return false; }
        *p += 1u;
        chat_skip_ws(s, len, p);
        if (klen == 2u && std::memcmp(kbuf, "id", 2u) == 0 && s[*p] == '"') {
            if (!chat_parse_content(s, len, p, ar, &tc->id)) { return false; }
        } else if (klen == 4u && std::memcmp(kbuf, "name", 4u) == 0 && s[*p] == '"') {
            if (!chat_parse_content(s, len, p, ar, &tc->name)) { return false; }
        } else if (klen == 9u && std::memcmp(kbuf, "arguments", 9u) == 0) {
            if (s[*p] == '"') {
                if (!chat_parse_content(s, len, p, ar, &tc->args)) { return false; }
            } else {
                const u32 st = *p;
                if (!chat_skip_val(s, len, p)) { return false; }
                const u32 n = *p - st;
                auto *dst = static_cast<char *>(arena_alloc_aligned(ar, n + 1u, 8u));
                if (!dst) { return false; }
                std::memcpy(dst, s + st, n);
                tc->args = {static_cast<u32>(reinterpret_cast<const u8 *>(dst) - ar->base), n};
            }
        } else if (klen == 8u && std::memcmp(kbuf, "function", 8u) == 0 && s[*p] == '{') {
            if (!chat_parse_tc_item(s, len, p, ar, tc)) { return false; }
        } else if (!chat_skip_val(s, len, p)) { return false; }
        chat_skip_ws(s, len, p);
        if (*p < len && s[*p] == ',') { *p += 1u; }
    }
}

static bool chat_parse_msg(
    const char *s,
    u32 len,
    u32 *p,
    Arena *ar,
    ChatMsgIn *m
) noexcept {
    HL_ASSERT(s != nullptr && p != nullptr && ar != nullptr && m != nullptr);
    std::memset(m, 0, sizeof(*m));
    chat_skip_ws(s, len, p);
    if (*p >= len || s[*p] != '{') { return false; }
    *p += 1u;
    char kbuf[64] = {}, role_s[32] = {};
    u32 klen = 0u, rlen = 0u;
    bool has_role = false;
    for (;;) {
        chat_skip_ws(s, len, p);
        if (*p >= len) { return false; }
        if (s[*p] == '}') { *p += 1u; return has_role; }
        if (!chat_read_str(s, len, p, kbuf, sizeof(kbuf), &klen)) { return false; }
        chat_skip_ws(s, len, p);
        if (*p >= len || s[*p] != ':') { return false; }
        *p += 1u;
        chat_skip_ws(s, len, p);
        if (klen == 4u && std::memcmp(kbuf, "role", 4u) == 0) {
            if (!chat_read_str(s, len, p, role_s, sizeof(role_s), &rlen)) { return false; }
            has_role = true;
            if (rlen == 6u && std::memcmp(role_s, "system", 6u) == 0) { m->role = 0u; }
            else if (rlen == 9u && std::memcmp(role_s, "developer", 9u) == 0) { m->role = 0u; }
            else if (rlen == 4u && std::memcmp(role_s, "user", 4u) == 0) { m->role = 1u; }
            else if (rlen == 9u && std::memcmp(role_s, "assistant", 9u) == 0) { m->role = 2u; }
            else if (rlen == 4u && std::memcmp(role_s, "tool", 4u) == 0) { m->role = 3u; }
            else { return false; }
        } else if (klen == 7u && std::memcmp(kbuf, "content", 7u) == 0) {
            if (!chat_parse_content(s, len, p, ar, &m->content)) { return false; }
        } else if ((klen == 17u && std::memcmp(kbuf, "reasoning_content", 17u) == 0) ||
                   (klen == 9u && std::memcmp(kbuf, "reasoning", 9u) == 0)) {
            if (!chat_parse_content(s, len, p, ar, &m->reasoning)) { return false; }
        } else if (klen == 12u && std::memcmp(kbuf, "tool_call_id", 12u) == 0) {
            if (!chat_parse_content(s, len, p, ar, &m->tool_call_id)) { return false; }
        } else if (klen == 10u && std::memcmp(kbuf, "tool_calls", 10u) == 0 && s[*p] == '[') {
            *p += 1u;
            for (;;) {
                chat_skip_ws(s, len, p);
                if (*p >= len) { return false; }
                if (s[*p] == ']') { *p += 1u; break; }
                if (m->n_calls < CHAT_MAX_CALLS) {
                    if (!chat_parse_tc_item(s, len, p, ar, &m->calls[m->n_calls++])) {
                        return false;
                    }
                } else if (!chat_skip_val(s, len, p)) { return false; }
                chat_skip_ws(s, len, p);
                if (*p < len && s[*p] == ',') { *p += 1u; }
            }
        } else if (!chat_skip_val(s, len, p)) { return false; }
        chat_skip_ws(s, len, p);
        if (*p < len && s[*p] == ',') { *p += 1u; }
    }
}

static bool chat_parse_msgs_arr(
    const char *s,
    u32 len,
    u32 *p,
    Arena *ar,
    ChatParsedBody *pb
) noexcept {
    HL_ASSERT(s != nullptr && p != nullptr && ar != nullptr && pb != nullptr);
    chat_skip_ws(s, len, p);
    if (*p >= len || s[*p] != '[') { return false; }
    *p += 1u;
    for (;;) {
        chat_skip_ws(s, len, p);
        if (*p >= len) { return false; }
        if (s[*p] == ']') { *p += 1u; return true; }
        if (pb->n_msgs >= CHAT_MAX_MSGS) { return false; }
        if (!chat_parse_msg(s, len, p, ar, &pb->msgs[pb->n_msgs++])) { return false; }
        chat_skip_ws(s, len, p);
        if (*p < len && s[*p] == ',') { *p += 1u; }
    }
}

static bool chat_parse_tools_arr(
    const char *s,
    u32 len,
    u32 *p,
    Arena *ar,
    ChatParsedBody *pb
) noexcept {
    HL_ASSERT(s != nullptr && p != nullptr && ar != nullptr && pb != nullptr);
    chat_skip_ws(s, len, p);
    if (*p >= len || s[*p] != '[') { return false; }
    *p += 1u;
    for (;;) {
        chat_skip_ws(s, len, p);
        if (*p >= len) { return false; }
        if (s[*p] == ']') { *p += 1u; return true; }
        const u32 st = *p;
        if (!chat_skip_val(s, len, p)) { return false; }
        if (pb->n_tools < CHAT_MAX_TOOLS) {
            const u32 raw_n = *p - st;
            auto *dst = static_cast<char *>(arena_alloc_aligned(ar, raw_n + 4u, 8u));
            if (!dst) { return false; }
            u32 o = 0u;
            bool in_str = false;
            for (u32 i = 0u; i < raw_n; ++i) {
                const char c = s[st + i];
                if (in_str) {
                    dst[o++] = c;
                    if (c == '\\' && i + 1u < raw_n) { dst[o++] = s[st + ++i]; }
                    else if (c == '"') { in_str = false; }
                } else if (c == '"') {
                    dst[o++] = c;
                    in_str = true;
                } else if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
                    dst[o++] = c;
                }
            }
            pb->tools[pb->n_tools++] = {
                static_cast<u32>(reinterpret_cast<const u8 *>(dst) - ar->base), o
            };
        }
        chat_skip_ws(s, len, p);
        if (*p < len && s[*p] == ',') { *p += 1u; }
    }
}

static bool chat_parse_subobj(
    const char *s,
    u32 len,
    u32 *p,
    bool is_template_kw,
    Qwen4ChatReq *req
) noexcept {
    HL_ASSERT(s != nullptr && p != nullptr && req != nullptr);
    chat_skip_ws(s, len, p);
    if (*p >= len || s[*p] != '{') { return false; }
    *p += 1u;
    char kbuf[64] = {}, vbuf[32] = {};
    u32 klen = 0u, vlen = 0u;
    for (;;) {
        chat_skip_ws(s, len, p);
        if (*p >= len) { return false; }
        if (s[*p] == '}') { *p += 1u; return true; }
        if (!chat_read_str(s, len, p, kbuf, sizeof(kbuf), &klen)) { return false; }
        chat_skip_ws(s, len, p);
        if (*p >= len || s[*p] != ':') { return false; }
        *p += 1u;
        chat_skip_ws(s, len, p);
        bool bval = false;
        if (!is_template_kw && klen == 13u && std::memcmp(kbuf, "include_usage", 13u) == 0 &&
            chat_read_bool(s, len, p, &bval)) {
            req->include_usage = bval;
        } else if (is_template_kw && klen == 15u &&
                   std::memcmp(kbuf, "enable_thinking", 15u) == 0 &&
                   chat_read_bool(s, len, p, &bval)) {
            req->enable_thinking = bval ? 1 : 0;
        } else if (is_template_kw && klen == 17u &&
                   std::memcmp(kbuf, "preserve_thinking", 17u) == 0 &&
                   chat_read_bool(s, len, p, &bval)) {
            req->preserve_thinking = bval;
        } else if (is_template_kw && klen == 16u &&
                   std::memcmp(kbuf, "reasoning_effort", 16u) == 0 && s[*p] == '"') {
            if (!chat_read_str(s, len, p, vbuf, sizeof(vbuf), &vlen)) { return false; }
            req->reasoning_effort = chat_parse_effort_str(vbuf, vlen);
        } else if (!chat_skip_val(s, len, p)) { return false; }
        chat_skip_ws(s, len, p);
        if (*p < len && s[*p] == ',') { *p += 1u; }
    }
}

static bool chat_parse_stops(const char *s, u32 len, u32 *p, Qwen4ChatReq *req) noexcept {
    HL_ASSERT(s != nullptr && p != nullptr && req != nullptr);
    chat_skip_ws(s, len, p);
    u32 slen = 0u;
    if (*p < len && s[*p] == '"') {
        if (req->stop_count < QWEN4_CHAT_MAX_STOPS) {
            if (!chat_read_str(s, len, p, req->stop_strs[req->stop_count],
                    QWEN4_CHAT_MAX_STOP_LEN, &slen)) {
                return false;
            }
            if (slen > 0u) { req->stop_count += 1u; }
            return true;
        }
        return chat_skip_val(s, len, p);
    }
    if (*p >= len || s[*p] != '[') { return chat_skip_val(s, len, p); }
    *p += 1u;
    for (;;) {
        chat_skip_ws(s, len, p);
        if (*p >= len) { return false; }
        if (s[*p] == ']') { *p += 1u; return true; }
        if (s[*p] == '"' && req->stop_count < QWEN4_CHAT_MAX_STOPS) {
            if (!chat_read_str(s, len, p, req->stop_strs[req->stop_count],
                    QWEN4_CHAT_MAX_STOP_LEN, &slen)) {
                return false;
            }
            if (slen > 0u) { req->stop_count += 1u; }
        } else if (!chat_skip_val(s, len, p)) { return false; }
        chat_skip_ws(s, len, p);
        if (*p < len && s[*p] == ',') { *p += 1u; }
    }
}

static bool chat_parse_root_field(
    const char *s,
    u32 len,
    u32 *p,
    const char *k,
    u32 kl,
    Arena *ar,
    Qwen4ChatReq *req,
    ChatParsedBody *pb
) noexcept {
    HL_ASSERT(s != nullptr && k != nullptr && req != nullptr && pb != nullptr);
    u64 uv = 0ULL;
    u32 sl = 0u;
    char tmp[32] = {};
    if (kl == 5u && std::memcmp(k, "model", 5u) == 0 && s[*p] == '"') {
        return chat_read_str(s, len, p, req->model, sizeof(req->model), &sl);
    }
    if ((kl == 10u && std::memcmp(k, "max_tokens", 10u) == 0) ||
        (kl == 21u && std::memcmp(k, "max_completion_tokens", 21u) == 0)) {
        if (!chat_read_u64(s, len, p, &uv)) { return chat_skip_val(s, len, p); }
        req->max_tokens = (uv > 8192ULL) ? 8192u : static_cast<u32>(uv);
        return true;
    }
    if (kl == 5u && std::memcmp(k, "top_k", 5u) == 0) {
        if (!chat_read_u64(s, len, p, &uv)) { return chat_skip_val(s, len, p); }
        req->top_k = (uv == 0ULL) ? 1u : static_cast<u32>(uv);
        return true;
    }
    if (kl == 4u && std::memcmp(k, "seed", 4u) == 0) {
        if (!chat_read_u64(s, len, p, &uv)) { return chat_skip_val(s, len, p); }
        req->seed = uv;
        return true;
    }
    if (kl == 11u && std::memcmp(k, "temperature", 11u) == 0) {
        return chat_read_f32(s, len, p, &req->temperature) || chat_skip_val(s, len, p);
    }
    if (kl == 6u && std::memcmp(k, "stream", 6u) == 0) {
        return chat_read_bool(s, len, p, &req->stream) || chat_skip_val(s, len, p);
    }
    if (kl == 10u && std::memcmp(k, "ignore_eos", 10u) == 0) {
        return chat_read_bool(s, len, p, &req->ignore_eos) || chat_skip_val(s, len, p);
    }
    if (kl == 16u && std::memcmp(k, "reasoning_effort", 16u) == 0 && s[*p] == '"') {
        if (!chat_read_str(s, len, p, tmp, sizeof(tmp), &sl)) { return false; }
        req->reasoning_effort = chat_parse_effort_str(tmp, sl);
        return true;
    }
    if (kl == 4u && std::memcmp(k, "stop", 4u) == 0) {
        return chat_parse_stops(s, len, p, req);
    }
    if (kl == 14u && std::memcmp(k, "stream_options", 14u) == 0 && s[*p] == '{') {
        return chat_parse_subobj(s, len, p, false, req);
    }
    if (kl == 20u && std::memcmp(k, "chat_template_kwargs", 20u) == 0 && s[*p] == '{') {
        return chat_parse_subobj(s, len, p, true, req);
    }
    if (kl == 8u && std::memcmp(k, "messages", 8u) == 0) {
        return chat_parse_msgs_arr(s, len, p, ar, pb);
    }
    if (kl == 5u && std::memcmp(k, "tools", 5u) == 0 && s[*p] == '[') {
        return chat_parse_tools_arr(s, len, p, ar, pb);
    }
    return chat_skip_val(s, len, p);
}

static bool chat_parse_root(
    const char *s,
    u32 len,
    Arena *ar,
    Qwen4ChatReq *req,
    ChatParsedBody *pb
) noexcept {
    HL_ASSERT(s != nullptr && ar != nullptr && req != nullptr && pb != nullptr);
    u32 p = 0u;
    chat_skip_ws(s, len, &p);
    if (p >= len || s[p++] != '{') { return false; }
    char kbuf[64] = {};
    u32 klen = 0u;
    for (;;) {
        chat_skip_ws(s, len, &p);
        if (p >= len) { return false; }
        if (s[p] == '}') { return pb->n_msgs > 0u; }
        if (!chat_read_str(s, len, &p, kbuf, sizeof(kbuf), &klen)) { return false; }
        chat_skip_ws(s, len, &p);
        if (p >= len || s[p++] != ':') { return false; }
        chat_skip_ws(s, len, &p);
        if (!chat_parse_root_field(s, len, &p, kbuf, klen, ar, req, pb)) { return false; }
        chat_skip_ws(s, len, &p);
        if (p < len && s[p] == ',') { ++p; }
    }
}

static void chat_emit(ChatTokSink *sk, const char *txt, u32 n, bool special) noexcept {
    HL_ASSERT(sk != nullptr && sk->bpe != nullptr);
    if (n == 0u || sk->overflow) { return; }
    const u32 rem = sk->max_toks - sk->n_toks;
    const u32 got = qwen4_bpe_encode_segment(sk->bpe, txt, n, special, sk->toks + sk->n_toks, rem);
    sk->n_toks += got;
    if (got == rem && rem > 0u) { sk->overflow = true; }
    HL_ASSERT(sk->n_toks <= sk->max_toks);
}

static void chat_emit_cstr(ChatTokSink *sk, const char *s, bool special) noexcept {
    HL_ASSERT(sk != nullptr && s != nullptr);
    chat_emit(sk, s, static_cast<u32>(std::strlen(s)), special);
}

static void chat_emit_trimmed(ChatTokSink *sk, const char *s, u32 n) noexcept {
    HL_ASSERT(sk != nullptr && (s != nullptr || n == 0u));
    u32 a = 0u, b = n;
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) { ++a; }
    while (b > a && (s[b - 1u] == ' ' || s[b - 1u] == '\t' ||
                     s[b - 1u] == '\n' || s[b - 1u] == '\r')) { --b; }
    if (b > a) { chat_emit(sk, s + a, b - a, false); }
}

static void chat_emit_tools_block(
    ChatTokSink *sk,
    const Arena *ar,
    const ChatSpan *tools,
    u32 n_tools
) noexcept {
    HL_ASSERT(sk != nullptr && ar != nullptr && tools != nullptr && n_tools > 0u);
    chat_emit_cstr(sk,
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n", true);
    for (u32 i = 0u; i < n_tools; ++i) {
        const auto *tp = reinterpret_cast<const char *>(ar->base + tools[i].off);
        chat_emit(sk, tp, tools[i].len, false);
        chat_emit_cstr(sk, "\n", true);
    }
    chat_emit_cstr(sk,
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
        "<tool_call>\n", true);
    chat_emit_cstr(sk,
        "<function={function-name}>\n"
        "<parameter={parameter-name}>\n"
        "{parameter-value}\n"
        "</parameter>\n"
        "</function>\n", false);
    chat_emit_cstr(sk, "</tool_call>", true);
}

static void chat_emit_tc_args(ChatTokSink *sk, const char *arg, u32 len, Arena *tmp) noexcept {
    HL_ASSERT(sk != nullptr && tmp != nullptr);
    if (arg == nullptr || len == 0u) { return; }
    u32 p = 0u;
    chat_skip_ws(arg, len, &p);
    if (p >= len || arg[p] != '{') { return; }
    ++p;
    char kbuf[128] = {};
    u32 klen = 0u;
    const u64 mk = arena_checkpoint(tmp);
    for (;;) {
        chat_skip_ws(arg, len, &p);
        if (p >= len || arg[p] == '}') { break; }
        if (!chat_read_str(arg, len, &p, kbuf, sizeof(kbuf), &klen)) { break; }
        chat_skip_ws(arg, len, &p);
        if (p >= len || arg[p++] != ':') { break; }
        chat_skip_ws(arg, len, &p);
        chat_emit_cstr(sk, "<parameter=", false);
        chat_emit(sk, kbuf, klen, false);
        chat_emit_cstr(sk, ">\n", false);
        if (p < len && arg[p] == '"') {
            ChatSpan vs = {};
            if (chat_parse_content(arg, len, &p, tmp, &vs) && vs.len > 0u) {
                chat_emit(sk, reinterpret_cast<const char *>(tmp->base + vs.off), vs.len, false);
            }
        } else {
            const u32 st = p;
            if (chat_skip_val(arg, len, &p) && p > st) { chat_emit(sk, arg + st, p - st, false); }
        }
        chat_emit_cstr(sk, "\n</parameter>\n", false);
        chat_skip_ws(arg, len, &p);
        if (p < len && arg[p] == ',') { ++p; }
    }
    arena_rewind(tmp, mk);
}

static void chat_emit_assistant(
    ChatTokSink *sk,
    const Arena *ar,
    const ChatMsgIn *m,
    bool preserve,
    Arena *tmp
) noexcept {
    HL_ASSERT(sk != nullptr && ar != nullptr && m != nullptr && tmp != nullptr);
    chat_emit_cstr(sk, "<|im_start|>assistant\n<think>", true);
    if (preserve && m->reasoning.len > 0u) {
        chat_emit_trimmed(sk, reinterpret_cast<const char *>(ar->base + m->reasoning.off),
            m->reasoning.len);
    }
    chat_emit_cstr(sk, "</think>", true);
    if (m->content.len > 0u) {
        chat_emit_trimmed(sk, reinterpret_cast<const char *>(ar->base + m->content.off),
            m->content.len);
    }
    for (u32 c = 0u; c < m->n_calls; ++c) {
        const ChatToolCallIn &tc = m->calls[c];
        chat_emit_cstr(sk, "<tool_call>\n", true);
        chat_emit_cstr(sk, "<function=", false);
        if (tc.name.len > 0u) {
            chat_emit(sk, reinterpret_cast<const char *>(ar->base + tc.name.off),
                tc.name.len, false);
        }
        chat_emit_cstr(sk, ">\n", false);
        if (tc.args.len > 0u) {
            chat_emit_tc_args(sk, reinterpret_cast<const char *>(ar->base + tc.args.off),
                tc.args.len, tmp);
        }
        chat_emit_cstr(sk, "</function>\n", false);
        chat_emit_cstr(sk, "</tool_call>", true);
    }
    chat_emit_cstr(sk, "<|im_end|>\n", true);
}

static void chat_reorder_tools(ChatParsedBody *pb, const Arena *ar) noexcept {
    HL_ASSERT(pb != nullptr && ar != nullptr);
    u32 i = 0u;
    const ChatMsgIn *last_asst = nullptr;
    while (i < pb->n_msgs) {
        if (pb->msgs[i].role == 2u) { last_asst = &pb->msgs[i++]; continue; }
        if (pb->msgs[i].role != 3u) { ++i; continue; }
        u32 run_end = i;
        while (run_end < pb->n_msgs && pb->msgs[run_end].role == 3u) { ++run_end; }
        if (last_asst != nullptr && last_asst->n_calls > 1u && run_end - i > 1u) {
            for (u32 dst = i; dst < run_end; ++dst) {
                const u32 ci = dst - i;
                if (ci >= last_asst->n_calls || last_asst->calls[ci].id.len == 0u) { continue; }
                const auto *cid = reinterpret_cast<const char *>(
                    ar->base + last_asst->calls[ci].id.off);
                const u32 clen = last_asst->calls[ci].id.len;
                for (u32 k = dst; k < run_end; ++k) {
                    if (pb->msgs[k].tool_call_id.len == clen &&
                        std::memcmp(ar->base + pb->msgs[k].tool_call_id.off, cid, clen) == 0) {
                        const ChatMsgIn t = pb->msgs[dst];
                        pb->msgs[dst] = pb->msgs[k];
                        pb->msgs[k] = t;
                        break;
                    }
                }
            }
        }
        i = run_end;
    }
}

static u32 chat_resolve_effort(i32 enable_thk, u32 eff) noexcept {
    HL_ASSERT(eff <= QWEN4_EFFORT_XHIGH);
    if (enable_thk < 0) { return (eff == QWEN4_EFFORT_UNSET) ? QWEN4_EFFORT_HIGH : eff; }
    if (enable_thk == 0) { return QWEN4_EFFORT_OFF; }
    if (eff == QWEN4_EFFORT_OFF) { return 99u; }
    return (eff == QWEN4_EFFORT_UNSET) ? QWEN4_EFFORT_HIGH : eff;
}

static void chat_render_all(
    ChatTokSink *sk,
    Arena *ar,
    const ChatParsedBody *pb,
    Qwen4ChatReq *req
) noexcept {
    HL_ASSERT(sk != nullptr && ar != nullptr && pb != nullptr && req != nullptr);
    static const char *const k_eff_txt[5] = {
        "", "Reasoning effort is set to off.", "Reasoning effort is set to low.",
        "Reasoning effort is set to high.", "Reasoning effort is set to xhigh."
    };
    const char *eff_s = k_eff_txt[req->reasoning_effort];
    chat_emit_cstr(sk, "<|im_start|>system\n", true);
    chat_emit_cstr(sk, eff_s, false);
    if (pb->n_tools > 0u) {
        chat_emit_cstr(sk, "\n\n", true);
        chat_emit_tools_block(sk, ar, pb->tools, pb->n_tools);
    }
    chat_emit_cstr(sk, "<|im_end|>\n", true);
    req->system_prefix_toks = sk->n_toks;
    u32 last_user = 0u;
    bool has_user = false;
    for (u32 i = 0u; i < pb->n_msgs; ++i) {
        if (pb->msgs[i].role == 1u) { last_user = i; has_user = true; }
    }
    for (u32 i = 0u; i < pb->n_msgs; ++i) {
        const ChatMsgIn &m = pb->msgs[i];
        if (m.role == 0u) {
            chat_emit_cstr(sk, "<|im_start|>system\n", true);
            if (m.content.len > 0u) {
                chat_emit(sk, reinterpret_cast<const char *>(ar->base + m.content.off),
                    m.content.len, false);
            }
            chat_emit_cstr(sk, "<|im_end|>\n", true);
            if (i == 0u || req->system_prefix_toks == sk->n_toks) { /* unreachable */ }
            req->system_prefix_toks = sk->n_toks;
        } else if (m.role == 1u) {
            chat_emit_cstr(sk, "<|im_start|>user\n", true);
            if (m.content.len > 0u) {
                chat_emit(sk, reinterpret_cast<const char *>(ar->base + m.content.off),
                    m.content.len, false);
            }
            chat_emit_cstr(sk, "<|im_end|>\n", true);
        } else if (m.role == 2u) {
            const bool keep_r = req->preserve_thinking || !has_user || (i >= last_user);
            chat_emit_assistant(sk, ar, &m, keep_r, ar);
        } else {
            chat_emit_cstr(sk, "<|im_start|>tool\n", true);
            if (m.content.len > 0u) {
                chat_emit(sk, reinterpret_cast<const char *>(ar->base + m.content.off),
                    m.content.len, false);
            }
            chat_emit_cstr(sk, "\n<|im_end|>\n", true);
        }
    }
    chat_emit_cstr(sk, "<|im_start|>assistant\n<think>", true);
    if (req->reasoning_effort == QWEN4_EFFORT_OFF) {
        chat_emit_cstr(sk, "</think>", true);
        req->prefilled_think = false;
    } else {
        req->prefilled_think = true;
    }
}

Status qwen4_chat_parse_and_tokenize(
    const Qwen4Bpe *bpe,
    const char *body,
    u32 body_len,
    Arena *scratch,
    Qwen4ChatReq *req_out,
    u32 *toks_out,
    u32 max_toks
) noexcept {
    if (bpe == nullptr || !bpe->loaded || body == nullptr || scratch == nullptr ||
        req_out == nullptr || toks_out == nullptr || max_toks == 0u || body_len < 2u) {
        return STATUS_INVALID_ARG;
    }
    std::memset(req_out, 0, sizeof(*req_out));
    std::memcpy(req_out->model, "qwen4-35b-a3b-exl3-v3-24gb", 27u);
    req_out->max_tokens = 1024u;
    req_out->top_k = 1u;
    req_out->seed = 42ULL;
    req_out->preserve_thinking = true;
    req_out->enable_thinking = -1;
    const u64 mark = arena_checkpoint(scratch);
    auto *pb = static_cast<ChatParsedBody *>(
        arena_alloc_aligned(scratch, sizeof(ChatParsedBody), 16u));
    if (!pb) { arena_rewind(scratch, mark); return STATUS_ARENA_EXHAUSTED; }
    std::memset(pb, 0, sizeof(*pb));
    const bool parsed = chat_parse_root(body, body_len, scratch, req_out, pb);
    const u32 eff = chat_resolve_effort(req_out->enable_thinking, req_out->reasoning_effort);
    if (!parsed || eff > QWEN4_EFFORT_XHIGH) {
        arena_rewind(scratch, mark);
        return STATUS_FORMAT_ERROR;
    }
    req_out->reasoning_effort = eff;
    chat_reorder_tools(pb, scratch);
    ChatTokSink sk = {bpe, toks_out, max_toks, 0u, false};
    chat_render_all(&sk, scratch, pb, req_out);
    req_out->n_prompt_toks = sk.n_toks;
    HL_ASSERT(req_out->n_prompt_toks <= max_toks);
    arena_rewind(scratch, mark);
    HL_ASSERT(req_out->reasoning_effort <= QWEN4_EFFORT_XHIGH);
    return (!sk.overflow && sk.n_toks > 0u) ? STATUS_OK : STATUS_ARENA_EXHAUSTED;
}

static bool chat_is_valid_json_val(const char *s, u32 n) noexcept {
    HL_ASSERT(s != nullptr || n == 0u);
    if (n == 0u) { return false; }
    if ((n == 4u && (std::memcmp(s, "true", 4u) == 0 || std::memcmp(s, "null", 4u) == 0)) ||
        (n == 5u && std::memcmp(s, "false", 5u) == 0)) { return true; }
    if (s[0] == '{' || s[0] == '[' || s[0] == '"') {
        u32 p = 0u;
        return chat_skip_val(s, n, &p) && p == n;
    }
    u32 i = (s[0] == '-') ? 1u : 0u;
    if (i >= n || s[i] < '0' || s[i] > '9') { return false; }
    while (i < n && s[i] >= '0' && s[i] <= '9') { ++i; }
    if (i < n && s[i] == '.') {
        ++i;
        if (i >= n || s[i] < '0' || s[i] > '9') { return false; }
        while (i < n && s[i] >= '0' && s[i] <= '9') { ++i; }
    }
    if (i < n && (s[i] == 'e' || s[i] == 'E')) {
        ++i;
        if (i < n && (s[i] == '+' || s[i] == '-')) { ++i; }
        if (i >= n || s[i] < '0' || s[i] > '9') { return false; }
        while (i < n && s[i] >= '0' && s[i] <= '9') { ++i; }
    }
    HL_ASSERT(i <= n);
    return i == n;
}

static void chat_append_json_esc(
    char *dst,
    u32 cap,
    u32 *len,
    const char *s,
    u32 n
) noexcept {
    HL_ASSERT(dst != nullptr && len != nullptr && (s != nullptr || n == 0u));
    auto putc = [&](char ch) { if (*len + 1u < cap) { dst[(*len)++] = ch; } };
    for (u32 i = 0u; i < n; ++i) {
        const u8 b = static_cast<u8>(s[i]);
        if (b == '"' || b == '\\') { putc('\\'); putc(static_cast<char>(b)); }
        else if (b == '\n') { putc('\\'); putc('n'); }
        else if (b == '\r') { putc('\\'); putc('r'); }
        else if (b == '\t') { putc('\\'); putc('t'); }
        else if (b < 0x20u) {
            static const char k_hex[] = "0123456789abcdef";
            putc('\\'); putc('u'); putc('0'); putc('0');
            putc(k_hex[b >> 4u]); putc(k_hex[b & 15u]);
        } else { putc(static_cast<char>(b)); }
    }
    HL_ASSERT(*len < cap);
}

static i32 chat_find_sub(const char *hay, u32 hlen, u32 pos, const char *ned) noexcept {
    HL_ASSERT(hay != nullptr && ned != nullptr);
    const u32 nlen = static_cast<u32>(std::strlen(ned));
    for (u32 i = pos; i + nlen <= hlen; ++i) {
        if (std::memcmp(hay + i, ned, nlen) == 0) { return static_cast<i32>(i); }
    }
    HL_ASSERT(nlen > 0u);
    return -1;
}

bool qwen4_parse_tool_call_xml(
    const char *xml,
    u32 xml_len,
    Qwen4ToolCall *out
) noexcept {
    if (xml == nullptr || xml_len < 12u || out == nullptr) { return false; }
    std::memset(out, 0, sizeof(*out));
    const i32 fn_s = chat_find_sub(xml, xml_len, 0u, "<function=");
    if (fn_s < 0) { return false; }
    const u32 ns = static_cast<u32>(fn_s) + 10u;
    const i32 ng = chat_find_sub(xml, xml_len, ns, ">");
    if (ng < 0 || static_cast<u32>(ng) == ns ||
        static_cast<u32>(ng) - ns >= sizeof(out->name)) {
        return false;
    }
    std::memcpy(out->name, xml + ns, static_cast<u32>(ng) - ns);
    u32 p = static_cast<u32>(ng) + 1u;
    if (p < xml_len && xml[p] == '\r') { ++p; }
    if (p < xml_len && xml[p] == '\n') { ++p; }
    const u32 cap = sizeof(out->args_json);
    out->args_json[0] = '{';
    u32 o = 1u;
    u32 n_params = 0u;
    for (;;) {
        const i32 ps = chat_find_sub(xml, xml_len, p, "<parameter=");
        if (ps < 0) { break; }
        const u32 ks = static_cast<u32>(ps) + 11u;
        const i32 kg = chat_find_sub(xml, xml_len, ks, ">");
        if (kg < 0) { return false; }
        u32 vs = static_cast<u32>(kg) + 1u;
        if (vs < xml_len && xml[vs] == '\r') { ++vs; }
        if (vs < xml_len && xml[vs] == '\n') { ++vs; }
        const i32 pe = chat_find_sub(xml, xml_len, vs, "</parameter>");
        if (pe < 0) { return false; }
        u32 ve = static_cast<u32>(pe);
        if (ve > vs && xml[ve - 1u] == '\n') { --ve; }
        if (ve > vs && xml[ve - 1u] == '\r') { --ve; }
        if (n_params++ > 0u && o + 1u < cap) { out->args_json[o++] = ','; }
        if (o + 1u < cap) { out->args_json[o++] = '"'; }
        chat_append_json_esc(out->args_json, cap, &o, xml + ks, static_cast<u32>(kg) - ks);
        if (o + 2u < cap) { out->args_json[o++] = '"'; out->args_json[o++] = ':'; }
        const u32 vlen = ve - vs;
        if (chat_is_valid_json_val(xml + vs, vlen) && o + vlen < cap) {
            std::memcpy(out->args_json + o, xml + vs, vlen);
            o += vlen;
        } else {
            if (o + 1u < cap) { out->args_json[o++] = '"'; }
            chat_append_json_esc(out->args_json, cap, &o, xml + vs, vlen);
            if (o + 1u < cap) { out->args_json[o++] = '"'; }
        }
        p = static_cast<u32>(pe) + 12u;
    }
    if (o + 2u >= cap) { return false; }
    out->args_json[o++] = '}';
    out->args_json[o] = '\0';
    out->args_len = o;
    HL_ASSERT(out->name[0] != '\0');
    HL_ASSERT(o < cap);
    return true;
}

} // namespace hexlight
