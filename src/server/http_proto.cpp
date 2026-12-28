// Zero-allocation HTTP/1.1 + OpenAI-compatible JSON & SSE codec.

#include "http_proto.hpp"

#include <cstring>

namespace hexlight {

struct HlStrWriter {
    char *buf;
    u32 cap;
    u32 len;
};

static void wr_str(HlStrWriter *w, const char *s, u32 n) noexcept {
    HL_ASSERT(w != nullptr && w->buf != nullptr);
    if (s == nullptr || n == 0u || w->len + 1u >= w->cap) { return; }
    const u32 avail = (w->cap - 1u) - w->len;
    const u32 cp = (n < avail) ? n : avail;
    std::memcpy(w->buf + w->len, s, cp);
    w->len += cp;
    w->buf[w->len] = '\0';
    HL_ASSERT(w->len < w->cap);
}

static void wr_cstr(HlStrWriter *w, const char *s) noexcept {
    HL_ASSERT(w != nullptr && s != nullptr);
    wr_str(w, s, static_cast<u32>(std::strlen(s)));
    HL_ASSERT(w->len < w->cap);
}

static void wr_u64(HlStrWriter *w, u64 v) noexcept {
    HL_ASSERT(w != nullptr);
    char tmp[32];
    u32 i = 0u;
    if (v == 0ULL) { tmp[i++] = '0'; }
    while (v > 0ULL && i < 32u) {
        tmp[i++] = static_cast<char>('0' + (v % 10ULL));
        v /= 10ULL;
    }
    while (i > 0u) {
        const char ch = tmp[--i];
        wr_str(w, &ch, 1u);
    }
    HL_ASSERT(w->len < w->cap);
}

static void wr_f64_2(HlStrWriter *w, f64 v) noexcept {
    HL_ASSERT(w != nullptr);
    if (v < 0.0) { wr_str(w, "-", 1u); v = -v; }
    const u64 scaled = static_cast<u64>(v * 100.0 + 0.5);
    wr_u64(w, scaled / 100ULL);
    wr_str(w, ".", 1u);
    const u64 frac = scaled % 100ULL;
    const char d0 = static_cast<char>('0' + (frac / 10ULL));
    const char d1 = static_cast<char>('0' + (frac % 10ULL));
    wr_str(w, &d0, 1u);
    wr_str(w, &d1, 1u);
    HL_ASSERT(w->len < w->cap);
}

static void wr_json_esc(HlStrWriter *w, const char *s, u32 n) noexcept {
    HL_ASSERT(w != nullptr);
    if (s == nullptr) { return; }
    static const char k_hex[] = "0123456789abcdef";
    for (u32 i = 0u; i < n; ++i) {
        const u8 b = static_cast<u8>(s[i]);
        if (b == '"') { wr_str(w, "\\\"", 2u); }
        else if (b == '\\') { wr_str(w, "\\\\", 2u); }
        else if (b == '\n') { wr_str(w, "\\n", 2u); }
        else if (b == '\r') { wr_str(w, "\\r", 2u); }
        else if (b == '\t') { wr_str(w, "\\t", 2u); }
        else if (b < 0x20u) {
            const char uesc[6] = {'\\', 'u', '0', '0', k_hex[b >> 4u], k_hex[b & 15u]};
            wr_str(w, uesc, 6u);
        } else if (b != 0x7Fu) {
            const char c = static_cast<char>(b);
            wr_str(w, &c, 1u);
        }
    }
    HL_ASSERT(w->len < w->cap);
}

static void wr_http_json_hdr(HlStrWriter *w, u32 code, const char *reason, u32 clen) noexcept {
    HL_ASSERT(w != nullptr && reason != nullptr);
    wr_cstr(w, "HTTP/1.1 ");
    wr_u64(w, code);
    wr_cstr(w, " ");
    wr_cstr(w, reason);
    wr_cstr(w, "\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\n"
        "Content-Length: ");
    wr_u64(w, clen);
    wr_cstr(w, "\r\nConnection: close\r\n\r\n");
    HL_ASSERT(w->len < w->cap);
}

static i32 find_sub(const char *hay, u32 hlen, const char *ned) noexcept {
    HL_ASSERT(ned != nullptr);
    if (hay == nullptr || hlen == 0u) { return -1; }
    const u32 nlen = static_cast<u32>(std::strlen(ned));
    if (nlen == 0u || nlen > hlen) { return -1; }
    for (u32 i = 0u; i + nlen <= hlen; ++i) {
        if (std::memcmp(hay + i, ned, nlen) == 0) { return static_cast<i32>(i); }
    }
    HL_ASSERT(nlen <= hlen);
    return -1;
}

static u32 parse_u64_prefix(const char *s, u32 len, u64 *out) noexcept {
    HL_ASSERT(s != nullptr && out != nullptr);
    u32 i = 0u;
    while (i < len && (s[i] == ' ' || s[i] == ':')) { ++i; }
    u64 v = 0ULL;
    u32 digits = 0u;
    while (i < len && s[i] >= '0' && s[i] <= '9') {
        v = v * 10ULL + static_cast<u64>(s[i] - '0');
        ++digits;
        ++i;
    }
    *out = v;
    HL_ASSERT(digits <= len);
    return digits;
}

static HlHttpRoute match_route(const char *path, u32 plen) noexcept {
    HL_ASSERT(path != nullptr);
    if (plen == 7u && std::memcmp(path, "/health", 7u) == 0) { return HL_ROUTE_HEALTH; }
    if (plen == 10u && std::memcmp(path, "/v1/models", 10u) == 0) { return HL_ROUTE_MODELS; }
    if (plen == 15u && std::memcmp(path, "/v1/completions", 15u) == 0) {
        return HL_ROUTE_COMPLETIONS;
    }
    if (plen == 20u && std::memcmp(path, "/v1/chat/completions", 20u) == 0) {
        return HL_ROUTE_CHAT_COMPLETIONS;
    }
    if (plen == 8u && std::memcmp(path, "/metrics", 8u) == 0) { return HL_ROUTE_METRICS; }
    HL_ASSERT(plen <= 4096u);
    return HL_ROUTE_UNKNOWN;
}

Status hl_http_parse_request(const char *raw, u32 raw_len, HlHttpRequest *req_out) noexcept {
    if (raw == nullptr || req_out == nullptr || raw_len < 12u) { return STATUS_INVALID_ARG; }
    std::memset(req_out, 0, sizeof(*req_out));
    const i32 hend = find_sub(raw, raw_len, "\r\n\r\n");
    if (hend < 0) { return STATUS_TRUNCATED; }
    req_out->header_end = static_cast<u32>(hend) + 4u;
    u32 sp0 = 0u;
    while (sp0 < req_out->header_end && raw[sp0] != ' ') { ++sp0; }
    if (sp0 == 3u && std::memcmp(raw, "GET", 3u) == 0) { req_out->method = HL_HTTP_GET; }
    else if (sp0 == 4u && std::memcmp(raw, "POST", 4u) == 0) { req_out->method = HL_HTTP_POST; }
    else if (sp0 == 7u && std::memcmp(raw, "OPTIONS", 7u) == 0) {
        req_out->method = HL_HTTP_OPTIONS;
    }
    u32 p0 = sp0 + 1u;
    u32 p1 = p0;
    while (p1 < req_out->header_end && raw[p1] != ' ' && raw[p1] != '?') { ++p1; }
    req_out->route = match_route(raw + p0, p1 - p0);
    const i32 cl_idx = find_sub(raw, req_out->header_end, "Content-Length:");
    const i32 cl_lo = (cl_idx >= 0)
        ? cl_idx : find_sub(raw, req_out->header_end, "content-length:");
    HL_ASSERT(req_out->header_end >= 4u);
    if (cl_lo >= 0) {
        const u32 cl_u = static_cast<u32>(cl_lo) + 15u;
        u64 clv = 0ULL;
        if (cl_u <= req_out->header_end &&
            parse_u64_prefix(raw + cl_u, req_out->header_end - cl_u, &clv) > 0u) {
            req_out->content_length = static_cast<u32>(clv);
        }
    }
    if (raw_len < req_out->header_end + req_out->content_length) { return STATUS_TRUNCATED; }
    req_out->body = raw + req_out->header_end;
    req_out->body_len = req_out->content_length;
    HL_ASSERT(req_out->header_end <= raw_len);
    HL_ASSERT(req_out->method <= HL_HTTP_OPTIONS);
    return STATUS_OK;
}

static bool json_find_key(const char *b, u32 blen, const char *key, u32 *val_pos) noexcept {
    HL_ASSERT(b != nullptr && key != nullptr && val_pos != nullptr);
    char pat[48];
    const u32 kl = static_cast<u32>(std::strlen(key));
    if (kl + 3u >= sizeof(pat)) { return false; }
    pat[0] = '"';
    std::memcpy(pat + 1u, key, kl);
    pat[1u + kl] = '"';
    pat[2u + kl] = '\0';
    const i32 idx = find_sub(b, blen, pat);
    if (idx < 0) { return false; }
    u32 p = static_cast<u32>(idx) + kl + 2u;
    while (p < blen && (b[p] == ' ' || b[p] == '\t' || b[p] == '\n' || b[p] == '\r')) { ++p; }
    if (p >= blen || b[p] != ':') { return false; }
    ++p;
    while (p < blen && (b[p] == ' ' || b[p] == '\t' || b[p] == '\n' || b[p] == '\r')) { ++p; }
    *val_pos = p;
    HL_ASSERT(p <= blen);
    return true;
}

static u32 json_read_string(const char *b, u32 blen, u32 pos, char *out, u32 cap) noexcept {
    HL_ASSERT(b != nullptr && out != nullptr && cap > 0u);
    if (pos >= blen || b[pos] != '"') { return 0u; }
    ++pos;
    u32 o = 0u;
    while (pos < blen && b[pos] != '"' && o + 1u < cap) {
        if (b[pos] == '\\' && pos + 1u < blen) {
            ++pos;
            if (b[pos] == 'n') { out[o++] = '\n'; }
            else if (b[pos] == 't') { out[o++] = '\t'; }
            else { out[o++] = b[pos]; }
        } else {
            out[o++] = b[pos];
        }
        ++pos;
    }
    out[o] = '\0';
    HL_ASSERT(o < cap);
    return o;
}

static void json_parse_messages(
    const char *b,
    u32 blen,
    u32 arr_pos,
    HlInferJsonParams *out
) noexcept {
    HL_ASSERT(b != nullptr && out != nullptr);
    HlStrWriter w = {out->prompt, HL_HTTP_MAX_PROMPT, 0u};
    u32 pos = arr_pos;
    while (pos < blen && b[pos] != ']') {
        const i32 rel_c = find_sub(b + pos, blen - pos, "\"content\"");
        if (rel_c < 0) { break; }
        const i32 rel_r = find_sub(b + pos, blen - pos, "\"role\"");
        char role[24] = "user";
        if (rel_r >= 0 && rel_r < rel_c) {
            u32 rp = pos + static_cast<u32>(rel_r) + 6u;
            while (rp < blen && b[rp] != '"') { ++rp; }
            (void) json_read_string(b, blen, rp, role, sizeof(role));
        }
        u32 cp = pos + static_cast<u32>(rel_c) + 9u;
        while (cp < blen && b[cp] != '"') { ++cp; }
        char msg[2048] = {};
        const u32 mlen = json_read_string(b, blen, cp, msg, sizeof(msg));
        wr_cstr(&w, "<|im_start|>");
        wr_cstr(&w, role);
        wr_cstr(&w, "\n");
        wr_str(&w, msg, mlen);
        wr_cstr(&w, "<|im_end|>\n");
        pos = cp + 1u;
        while (pos < blen && b[pos] != '"') {
            pos += (b[pos] == '\\' && pos + 1u < blen) ? 2u : 1u;
        }
        if (pos < blen) { ++pos; }
    }
    wr_cstr(&w, "<|im_start|>assistant\n");
    out->prompt_len = w.len;
    HL_ASSERT(out->prompt_len < HL_HTTP_MAX_PROMPT);
}

Status hl_json_parse_infer_req(const char *body, u32 body_len, HlInferJsonParams *out) noexcept {
    if (body == nullptr || out == nullptr || body_len < 2u || body[0] != '{') {
        return STATUS_FORMAT_ERROR;
    }
    std::memset(out, 0, sizeof(*out));
    std::memcpy(out->model, "hexlight-qwen4-npu", 19u);
    out->max_tokens = 16u;
    out->temperature = 0.0f;
    out->top_k = 1u;
    out->seed = 42ULL;
    u32 vp = 0u;
    if (json_find_key(body, body_len, "model", &vp)) {
        (void) json_read_string(body, body_len, vp, out->model, HL_HTTP_MAX_MODEL);
    }
    if (json_find_key(body, body_len, "prompt", &vp)) {
        out->prompt_len = json_read_string(body, body_len, vp, out->prompt, HL_HTTP_MAX_PROMPT);
    } else if (json_find_key(body, body_len, "messages", &vp) && body[vp] == '[') {
        json_parse_messages(body, body_len, vp, out);
    } else {
        return STATUS_FORMAT_ERROR;
    }
    u64 uval = 0ULL;
    if (json_find_key(body, body_len, "max_tokens", &vp) &&
        parse_u64_prefix(body + vp, body_len - vp, &uval) > 0u) {
        out->max_tokens = (uval > 512ULL) ? 512u : static_cast<u32>(uval);
    }
    if (json_find_key(body, body_len, "top_k", &vp) &&
        parse_u64_prefix(body + vp, body_len - vp, &uval) > 0u) {
        out->top_k = static_cast<u32>(uval);
    }
    if (json_find_key(body, body_len, "seed", &vp) &&
        parse_u64_prefix(body + vp, body_len - vp, &uval) > 0u) {
        out->seed = uval;
    }
    if (json_find_key(body, body_len, "temperature", &vp)) {
        f32 mult = 1.0f, tv = 0.0f;
        bool dot = false;
        while (vp < body_len && ((body[vp] >= '0' && body[vp] <= '9') || body[vp] == '.')) {
            if (body[vp] == '.') { dot = true; }
            else if (!dot) { tv = tv * 10.0f + static_cast<f32>(body[vp] - '0'); }
            else { mult *= 0.1f; tv += static_cast<f32>(body[vp] - '0') * mult; }
            ++vp;
        }
        out->temperature = tv;
    }
    if (json_find_key(body, body_len, "stream", &vp) && vp + 4u <= body_len &&
        std::memcmp(body + vp, "true", 4u) == 0) {
        out->stream = true;
    }
    if (json_find_key(body, body_len, "ignore_eos", &vp) && vp + 4u <= body_len &&
        std::memcmp(body + vp, "true", 4u) == 0) {
        out->ignore_eos = true;
    }
    HL_ASSERT(out->max_tokens <= 512u);
    HL_ASSERT(out->prompt_len < HL_HTTP_MAX_PROMPT);
    return (out->prompt_len > 0u) ? STATUS_OK : STATUS_FORMAT_ERROR;
}

u32 hl_http_format_health(
    u32 clk_mhz,
    u32 vtcm_kib,
    u32 workers,
    bool ready,
    char *out_buf,
    u32 out_cap
) noexcept {
    HL_ASSERT(out_buf != nullptr && out_cap >= 256u);
    char body[512] = {};
    HlStrWriter bw = {body, sizeof(body), 0u};
    wr_cstr(&bw, "{\"status\":\"");
    HL_ASSERT(workers > 0u);
    wr_cstr(&bw, ready ? "ok" : "starting");
    wr_cstr(&bw, "\",\"backend\":\"hexagon-v81-npu-only\",\"cpu_compute\":false,\"clock_mhz\":");
    wr_u64(&bw, clk_mhz);
    wr_cstr(&bw, ",\"vtcm_kib\":");
    wr_u64(&bw, vtcm_kib);
    wr_cstr(&bw, ",\"workers\":");
    wr_u64(&bw, workers);
    wr_cstr(&bw, "}");
    HlStrWriter hw = {out_buf, out_cap, 0u};
    wr_http_json_hdr(&hw, ready ? 200u : 503u, ready ? "OK" : "Service Unavailable", bw.len);
    wr_str(&hw, body, bw.len);
    HL_ASSERT(hw.len < out_cap);
    return hw.len;
}

u32 hl_http_format_metrics(
    const HlRuntimeStats *st,
    char *out_buf,
    u32 out_cap
) noexcept {
    HL_ASSERT(st != nullptr && out_buf != nullptr && out_cap >= 512u);
    HL_ASSERT(st->workers <= 16u && st->num_slabs <= 64u);
    const char *mid = (st->model_id != nullptr) ? st->model_id : "hexlight-qwen4-npu";
    char body[1024] = {};
    HlStrWriter bw = {body, sizeof(body), 0u};
    wr_cstr(&bw, "{\"status\":\"");
    wr_cstr(&bw, st->ready ? "ok" : "starting");
    wr_cstr(&bw, "\",\"backend\":\"hexagon-v81-npu-only\",\"cpu_compute\":false,\"model\":\"");
    wr_json_esc(&bw, mid, static_cast<u32>(std::strlen(mid)));
    wr_cstr(&bw, "\",\"requests_served\":"); wr_u64(&bw, st->requests_served);
    wr_cstr(&bw, ",\"tokens_generated\":"); wr_u64(&bw, st->tokens_generated);
    wr_cstr(&bw, ",\"total_cycles\":"); wr_u64(&bw, st->total_cycles);
    wr_cstr(&bw, ",\"last_step_ms\":"); wr_f64_2(&bw, st->last_step_ms);
    wr_cstr(&bw, ",\"avg_tok_s\":"); wr_f64_2(&bw, st->avg_tok_s);
    wr_cstr(&bw, ",\"clock_mhz\":"); wr_u64(&bw, st->clk_mhz);
    wr_cstr(&bw, ",\"vtcm_kib\":"); wr_u64(&bw, st->vtcm_kib);
    wr_cstr(&bw, ",\"workers\":"); wr_u64(&bw, st->workers);
    wr_cstr(&bw, ",\"slab_maps\":"); wr_u64(&bw, st->slab_maps);
    wr_cstr(&bw, ",\"num_slabs\":"); wr_u64(&bw, st->num_slabs);
    wr_cstr(&bw, ",\"last_gemv_k\":"); wr_u64(&bw, st->last_gemv_k);
    wr_cstr(&bw, ",\"last_other_k\":"); wr_u64(&bw, st->last_other_k);
    wr_cstr(&bw, ",\"prefix_cache_hits\":"); wr_u64(&bw, st->prefix_cache_hits);
    wr_cstr(&bw, ",\"prefix_cache_saved_tokens\":"); wr_u64(&bw, st->prefix_cache_saved_tokens);
    wr_cstr(&bw, "}");
    HlStrWriter hw = {out_buf, out_cap, 0u};
    wr_http_json_hdr(&hw, 200u, "OK", bw.len);
    wr_str(&hw, body, bw.len);
    HL_ASSERT(hw.len < out_cap);
    return hw.len;
}

u32 hl_http_format_cors_preflight(char *out_buf, u32 out_cap) noexcept {
    HL_ASSERT(out_buf != nullptr && out_cap >= 256u);
    HL_ASSERT(sizeof(char) == 1u);
    HlStrWriter hw = {out_buf, out_cap, 0u};
    wr_cstr(&hw,
        "HTTP/1.1 204 No Content\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        "Content-Length: 0\r\n"
        "Connection: close\r\n\r\n");
    HL_ASSERT(hw.len > 0u && hw.len < out_cap);
    return hw.len;
}

u32 hl_http_format_models(
    const char *model_id,
    u32 clk_mhz,
    u32 vtcm_kib,
    char *out_buf,
    u32 out_cap
) noexcept {
    HL_ASSERT(model_id != nullptr && out_buf != nullptr && out_cap >= 256u);
    char body[768] = {};
    HlStrWriter bw = {body, sizeof(body), 0u};
    wr_cstr(&bw, "{\"object\":\"list\",\"data\":[{\"id\":\"");
    HL_ASSERT(vtcm_kib >= 0u);
    wr_json_esc(&bw, model_id, static_cast<u32>(std::strlen(model_id)));
    wr_cstr(&bw, "\",\"object\":\"model\",\"owned_by\":\"hexlight-npu\","
        "\"backend\":\"hexagon-v81-npu-only\",\"cpu_compute\":false,\"clock_mhz\":");
    wr_u64(&bw, clk_mhz);
    wr_cstr(&bw, ",\"vtcm_kib\":");
    wr_u64(&bw, vtcm_kib);
    wr_cstr(&bw, "}]}");
    HlStrWriter hw = {out_buf, out_cap, 0u};
    wr_http_json_hdr(&hw, 200u, "OK", bw.len);
    wr_str(&hw, body, bw.len);
    HL_ASSERT(hw.len < out_cap);
    return hw.len;
}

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
) noexcept {
    HL_ASSERT(params != nullptr && met != nullptr && out_buf != nullptr && out_cap >= 512u);
    HL_ASSERT(text != nullptr || text_len == 0u);
    char body[8192] = {};
    HlStrWriter bw = {body, sizeof(body), 0u};
    wr_cstr(&bw, "{\"id\":\"cmpl-htp0\",\"object\":\"");
    wr_cstr(&bw, is_chat ? "chat.completion" : "text_completion");
    wr_cstr(&bw, "\",\"model\":\"");
    wr_json_esc(&bw, params->model, static_cast<u32>(std::strlen(params->model)));
    wr_cstr(&bw, "\",\"backend\":\"hexagon-v81-npu-only\",\"cpu_compute\":false,\"choices\":[{");
    if (is_chat) {
        wr_cstr(&bw, "\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"");
        wr_json_esc(&bw, text, text_len);
        wr_cstr(&bw, "\"},\"finish_reason\":\"");
        wr_cstr(&bw, met->stopped_eos ? "stop" : "length");
        wr_cstr(&bw, "\"}],");
    } else {
        wr_cstr(&bw, "\"index\":0,\"text\":\"");
        wr_json_esc(&bw, text, text_len);
        wr_cstr(&bw, "\",\"finish_reason\":\"");
        wr_cstr(&bw, met->stopped_eos ? "stop" : "length");
        wr_cstr(&bw, "\"}],");
    }
    wr_cstr(&bw, "\"usage\":{\"prompt_tokens\":"); wr_u64(&bw, prompt_toks);
    wr_cstr(&bw, ",\"completion_tokens\":"); wr_u64(&bw, gen_toks);
    wr_cstr(&bw, ",\"total_tokens\":"); wr_u64(&bw, prompt_toks + gen_toks);
    wr_cstr(&bw, "},\"timings\":{\"npu_clock_mhz\":"); wr_u64(&bw, met->clk_mhz);
    wr_cstr(&bw, ",\"vtcm_kib\":"); wr_u64(&bw, met->vtcm_kib);
    wr_cstr(&bw, ",\"workers\":"); wr_u64(&bw, met->workers_used);
    wr_cstr(&bw, ",\"npu_total_cycles\":"); wr_u64(&bw, met->total_cycles);
    wr_cstr(&bw, ",\"wall_ms\":"); wr_f64_2(&bw, met->wall_ms);
    wr_cstr(&bw, "}}");
    HlStrWriter hw = {out_buf, out_cap, 0u};
    wr_http_json_hdr(&hw, 200u, "OK", bw.len);
    wr_str(&hw, body, bw.len);
    HL_ASSERT(hw.len < out_cap);
    return hw.len;
}

u32 hl_http_format_sse_header(char *out_buf, u32 out_cap) noexcept {
    HL_ASSERT(out_buf != nullptr && out_cap >= 128u);
    HL_ASSERT(out_cap <= 1024u * 1024u);
    HlStrWriter hw = {out_buf, out_cap, 0u};
    wr_cstr(&hw, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n");
    HL_ASSERT(hw.len > 0u && hw.len < out_cap);
    return hw.len;
}

u32 hl_http_format_sse_chunk_ex(
    const char *model_id,
    const char *piece,
    u32 piece_len,
    bool is_chat,
    u32 finish_kind,
    char *out_buf,
    u32 out_cap
) noexcept {
    HL_ASSERT(model_id != nullptr && out_buf != nullptr && out_cap >= 256u);
    HL_ASSERT(piece != nullptr || piece_len == 0u);
    HlStrWriter w = {out_buf, out_cap, 0u};
    wr_cstr(&w, "data: {\"id\":\"cmpl-htp0\",\"object\":\"");
    wr_cstr(&w, is_chat ? "chat.completion.chunk" : "text_completion");
    wr_cstr(&w, "\",\"backend\":\"hexagon-v81-npu-only\",\"model\":\"");
    wr_json_esc(&w, model_id, static_cast<u32>(std::strlen(model_id)));
    if (is_chat) {
        wr_cstr(&w, "\",\"choices\":[{\"index\":0,\"delta\":");
        if (piece_len > 0u) {
            wr_cstr(&w, "{\"content\":\"");
            wr_json_esc(&w, piece, piece_len);
            wr_cstr(&w, "\"}");
        } else { wr_cstr(&w, "{}"); }
    } else {
        wr_cstr(&w, "\",\"choices\":[{\"index\":0,\"text\":\"");
        wr_json_esc(&w, piece, piece_len);
        wr_cstr(&w, "\"");
    }
    wr_cstr(&w, ",\"finish_reason\":");
    wr_cstr(&w, (finish_kind == 2u) ? "\"stop\"" : ((finish_kind == 1u) ? "\"length\"" : "null"));
    wr_cstr(&w, "}]}\n\n");
    HL_ASSERT(w.len < out_cap);
    return w.len;
}

u32 hl_http_format_sse_chunk(
    const char *model_id,
    const char *piece,
    u32 piece_len,
    bool is_chat,
    bool is_finish,
    char *out_buf,
    u32 out_cap
) noexcept {
    HL_ASSERT(out_buf != nullptr && model_id != nullptr);
    HL_ASSERT(out_cap >= 256u);
    return hl_http_format_sse_chunk_ex(
        model_id, piece, piece_len, is_chat, is_finish ? 1u : 0u, out_buf, out_cap
    );
}

u32 hl_http_format_sse_done(char *out_buf, u32 out_cap) noexcept {
    HL_ASSERT(out_buf != nullptr && out_cap >= 32u);
    HL_ASSERT(sizeof(char) == 1u);
    HlStrWriter w = {out_buf, out_cap, 0u};
    wr_cstr(&w, "data: [DONE]\n\n");
    HL_ASSERT(w.len == 14u);
    return w.len;
}

u32 hl_http_format_error(
    u32 http_code,
    const char *reason,
    const char *msg,
    char *out_buf,
    u32 out_cap
) noexcept {
    HL_ASSERT(reason != nullptr && msg != nullptr && out_buf != nullptr && out_cap >= 256u);
    HL_ASSERT(http_code >= 400u && http_code < 600u);
    char body[512] = {};
    HlStrWriter bw = {body, sizeof(body), 0u};
    wr_cstr(&bw, "{\"error\":{\"message\":\"");
    wr_json_esc(&bw, msg, static_cast<u32>(std::strlen(msg)));
    wr_cstr(&bw, "\",\"code\":");
    wr_u64(&bw, http_code);
    wr_cstr(&bw, "}}");
    HlStrWriter hw = {out_buf, out_cap, 0u};
    wr_http_json_hdr(&hw, http_code, reason, bw.len);
    wr_str(&hw, body, bw.len);
    HL_ASSERT(hw.len < out_cap);
    return hw.len;
}

static void wr_tool_call_json(
    HlStrWriter *w,
    const HlToolCallOut *tc,
    bool with_idx,
    u32 idx
) noexcept {
    HL_ASSERT(w != nullptr && tc != nullptr);
    const char *id = (tc->id != nullptr) ? tc->id : "call_hl_0";
    const char *nm = (tc->name != nullptr) ? tc->name : "";
    wr_cstr(w, "{");
    if (with_idx) { wr_cstr(w, "\"index\":"); wr_u64(w, idx); wr_cstr(w, ","); }
    wr_cstr(w, "\"id\":\""); wr_json_esc(w, id, static_cast<u32>(std::strlen(id)));
    wr_cstr(w, "\",\"type\":\"function\",\"function\":{\"name\":\"");
    wr_json_esc(w, nm, static_cast<u32>(std::strlen(nm)));
    wr_cstr(w, "\",\"arguments\":\"");
    if (tc->args_json != nullptr && tc->args_len > 0u) {
        wr_json_esc(w, tc->args_json, tc->args_len);
    } else {
        wr_cstr(w, "{}");
    }
    wr_cstr(w, "\"}}");
    HL_ASSERT(w->len < w->cap);
}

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
) noexcept {
    HL_ASSERT(out_buf != nullptr && out_cap >= 1024u);
    const char *mid = (model_id != nullptr) ? model_id : "qwen4-35b-a3b-exl3-v3-24gb";
    const char *fin = (finish_reason != nullptr) ? finish_reason : "stop";
    constexpr u32 kHdrRes = 256u;
    HlStrWriter bw = {out_buf + kHdrRes, out_cap - kHdrRes, 0u};
    wr_cstr(&bw, "{\"id\":\"chatcmpl-hl\",\"object\":\"chat.completion\",\"model\":\"");
    wr_json_esc(&bw, mid, static_cast<u32>(std::strlen(mid)));
    wr_cstr(&bw, "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    if (content_len == 0u && n_calls > 0u) {
        wr_cstr(&bw, "null");
    } else {
        wr_cstr(&bw, "\"");
        if (content != nullptr && content_len > 0u) { wr_json_esc(&bw, content, content_len); }
        wr_cstr(&bw, "\"");
    }
    if (reasoning != nullptr && reasoning_len > 0u) {
        wr_cstr(&bw, ",\"reasoning_content\":\"");
        wr_json_esc(&bw, reasoning, reasoning_len);
        wr_cstr(&bw, "\"");
    }
    if (calls != nullptr && n_calls > 0u) {
        wr_cstr(&bw, ",\"tool_calls\":[");
        for (u32 i = 0u; i < n_calls; ++i) {
            if (i > 0u) { wr_cstr(&bw, ","); }
            wr_tool_call_json(&bw, &calls[i], false, i);
        }
        wr_cstr(&bw, "]");
    }
    wr_cstr(&bw, "},\"finish_reason\":\"");
    wr_json_esc(&bw, fin, static_cast<u32>(std::strlen(fin)));
    wr_cstr(&bw, "\"}],\"usage\":{\"prompt_tokens\":"); wr_u64(&bw, prompt_toks);
    wr_cstr(&bw, ",\"completion_tokens\":"); wr_u64(&bw, comp_toks);
    wr_cstr(&bw, ",\"total_tokens\":"); wr_u64(&bw, prompt_toks + comp_toks);
    wr_cstr(&bw, "},\"hexlight\":{\"ms\":"); wr_f64_2(&bw, ms);
    wr_cstr(&bw, ",\"clk_mhz\":"); wr_u64(&bw, clk_mhz);
    wr_cstr(&bw, ",\"workers\":"); wr_u64(&bw, workers);
    wr_cstr(&bw, "}}");
    char hdr[256] = {};
    HlStrWriter hw = {hdr, sizeof(hdr), 0u};
    wr_http_json_hdr(&hw, 200u, "OK", bw.len);
    HL_ASSERT(hw.len <= kHdrRes && hw.len + bw.len < out_cap);
    std::memmove(out_buf + hw.len, out_buf + kHdrRes, bw.len);
    std::memcpy(out_buf, hdr, hw.len);
    out_buf[hw.len + bw.len] = '\0';
    return hw.len + bw.len;
}

u32 hl_http_format_sse_chat_delta(
    const char *model_id,
    const char *field_name,
    const char *piece,
    u32 piece_len,
    bool include_role,
    char *out_buf,
    u32 out_cap
) noexcept {
    HL_ASSERT(out_buf != nullptr && out_cap >= 256u);
    const char *mid = (model_id != nullptr) ? model_id : "qwen4-35b-a3b-exl3-v3-24gb";
    const char *fld = (field_name != nullptr) ? field_name : "content";
    HlStrWriter w = {out_buf, out_cap, 0u};
    wr_cstr(&w, "data: {\"id\":\"chatcmpl-hl\",\"object\":\"chat.completion.chunk\",\"model\":\"");
    wr_json_esc(&w, mid, static_cast<u32>(std::strlen(mid)));
    wr_cstr(&w, "\",\"choices\":[{\"index\":0,\"delta\":{");
    bool need_comma = false;
    if (include_role) { wr_cstr(&w, "\"role\":\"assistant\""); need_comma = true; }
    if (piece != nullptr && piece_len > 0u) {
        if (need_comma) { wr_cstr(&w, ","); }
        wr_cstr(&w, "\"");
        wr_json_esc(&w, fld, static_cast<u32>(std::strlen(fld)));
        wr_cstr(&w, "\":\"");
        wr_json_esc(&w, piece, piece_len);
        wr_cstr(&w, "\"");
    }
    wr_cstr(&w, "},\"finish_reason\":null}]}\n\n");
    HL_ASSERT(w.len < out_cap);
    return w.len;
}

u32 hl_http_format_sse_tool_call(
    const char *model_id,
    u32 call_idx,
    const HlToolCallOut *tc,
    bool include_role,
    char *out_buf,
    u32 out_cap
) noexcept {
    HL_ASSERT(tc != nullptr && out_buf != nullptr && out_cap >= 512u);
    const char *mid = (model_id != nullptr) ? model_id : "qwen4-35b-a3b-exl3-v3-24gb";
    HlStrWriter w = {out_buf, out_cap, 0u};
    wr_cstr(&w, "data: {\"id\":\"chatcmpl-hl\",\"object\":\"chat.completion.chunk\",\"model\":\"");
    wr_json_esc(&w, mid, static_cast<u32>(std::strlen(mid)));
    wr_cstr(&w, "\",\"choices\":[{\"index\":0,\"delta\":{");
    if (include_role) { wr_cstr(&w, "\"role\":\"assistant\","); }
    wr_cstr(&w, "\"tool_calls\":[");
    wr_tool_call_json(&w, tc, true, call_idx);
    wr_cstr(&w, "]},\"finish_reason\":null}]}\n\n");
    HL_ASSERT(w.len < out_cap);
    return w.len;
}

u32 hl_http_format_sse_chat_finish(
    const char *model_id,
    const char *finish_reason,
    bool include_usage,
    u32 prompt_toks,
    u32 comp_toks,
    char *out_buf,
    u32 out_cap
) noexcept {
    HL_ASSERT(out_buf != nullptr && out_cap >= 256u);
    const char *mid = (model_id != nullptr) ? model_id : "qwen4-35b-a3b-exl3-v3-24gb";
    const char *fin = (finish_reason != nullptr) ? finish_reason : "stop";
    HlStrWriter w = {out_buf, out_cap, 0u};
    wr_cstr(&w, "data: {\"id\":\"chatcmpl-hl\",\"object\":\"chat.completion.chunk\",\"model\":\"");
    wr_json_esc(&w, mid, static_cast<u32>(std::strlen(mid)));
    wr_cstr(&w, "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"");
    wr_json_esc(&w, fin, static_cast<u32>(std::strlen(fin)));
    wr_cstr(&w, "\"}]");
    if (include_usage) {
        wr_cstr(&w, ",\"usage\":{\"prompt_tokens\":"); wr_u64(&w, prompt_toks);
        wr_cstr(&w, ",\"completion_tokens\":"); wr_u64(&w, comp_toks);
        wr_cstr(&w, ",\"total_tokens\":"); wr_u64(&w, prompt_toks + comp_toks);
        wr_cstr(&w, "}");
    }
    wr_cstr(&w, "}\n\n");
    HL_ASSERT(w.len < out_cap);
    return w.len;
}

} // namespace hexlight
