// Deterministic Simulation Testing (DST) runner for hexlight.

#include "../core/arena.hpp"
#include "../core/prng.hpp"
#include "../core/types.hpp"
#include "../exl3/exl3_codec.hpp"
#include "../qwen4/qwen4_spec.hpp"
#include "../sim/npu_sim.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace hexlight {

alignas(128) static u8 g_arena_storage[16ULL * 1024ULL * 1024ULL];

static f64 compute_nmse(const f64 *ref, const f32 *actual, u32 count) noexcept {
    HL_ASSERT(ref != nullptr);
    HL_ASSERT(actual != nullptr);
    HL_ASSERT(count > 0u);
    f64 err_sq = 0.0;
    f64 ref_sq = 0.0;
    for (u32 i = 0u; i < count; ++i) {
        const f64 diff = static_cast<f64>(actual[i]) - ref[i];
        err_sq += diff * diff;
        ref_sq += ref[i] * ref[i];
    }
    HL_ASSERT(ref_sq >= 0.0);
    return (ref_sq > 1e-18) ? (err_sq / ref_sq) : err_sq;
}

static void fill_random_gemv_case(
    Prng *prng,
    u32 rows_n,
    u32 cols_k,
    u32 bits2,
    u16 *raw_words,
    f32 *suh,
    f32 *svh,
    f32 *x_in
) noexcept {
    HL_ASSERT(prng != nullptr);
    HL_ASSERT(exl3_valid_bits2(bits2));
    const u64 nwords = exl3_matrix_raw_words(rows_n, cols_k, bits2);
    for (u64 i = 0u; i < nwords; ++i) {
        raw_words[i] = static_cast<u16>(prng_u64(prng) & 0xFFFFu);
    }
    for (u32 k = 0u; k < cols_k; ++k) {
        suh[k] = 0.5f + 0.5f * prng_f32_signed(prng);
        x_in[k] = prng_f32_signed(prng);
    }
    for (u32 n = 0u; n < rows_n; ++n) {
        svh[n] = 0.04f + 0.02f * prng_f32_signed(prng);
    }
}

static bool test_codec_roundtrips(Arena *arena, u64 *digest) noexcept {
    HL_ASSERT(arena != nullptr);
    HL_ASSERT(digest != nullptr);
    const u32 bitrates[9] = {4u, 5u, 6u, 7u, 8u, 10u, 12u, 14u, 16u};
    Prng rng;
    prng_init(&rng, 0xCAFEBABE1234ULL);

    f32 h_vec[EXL3_SUPERTILE_K];
    f64 h_ref[EXL3_SUPERTILE_K];
    for (u32 i = 0u; i < EXL3_SUPERTILE_K; ++i) {
        h_vec[i] = prng_f32_signed(&rng);
        h_ref[i] = static_cast<f64>(h_vec[i]);
    }
    exl3_fwht_128_inplace(h_vec);
    exl3_fwht_128_inplace(h_vec);
    if (compute_nmse(h_ref, h_vec, EXL3_SUPERTILE_K) > 1e-10) {
        return false;
    }

    const u64 mark = arena_checkpoint(arena);
    for (u32 idx = 0u; idx < 9u; ++idx) {
        const u32 bits2 = bitrates[idx];
        const u32 cols_k = 256u;
        const u32 rows_n = 128u;
        const u64 raw_count = exl3_matrix_raw_words(rows_n, cols_k, bits2);
        const u64 htp_bytes = exl3_matrix_htp_bytes(rows_n, cols_k, bits2);
        u16 *raw_src = static_cast<u16 *>(arena_alloc_aligned(arena, raw_count * 2u, 128u));
        u32 *htp_buf = static_cast<u32 *>(arena_alloc_aligned(arena, htp_bytes, 128u));
        u16 *raw_dst = static_cast<u16 *>(arena_alloc_aligned(arena, raw_count * 2u, 128u));
        for (u64 i = 0u; i < raw_count; ++i) {
            raw_src[i] = static_cast<u16>(prng_u64(&rng) & 0xFFFFu);
        }
        if (exl3_repack_raw_to_htp(raw_src, rows_n, cols_k, bits2, htp_buf) != STATUS_OK ||
            exl3_unpack_htp_to_raw(htp_buf, rows_n, cols_k, bits2, raw_dst) != STATUS_OK ||
            std::memcmp(raw_src, raw_dst, raw_count * 2u) != 0) {
            arena_rewind(arena, mark);
            return false;
        }
        *digest = fnv1a_update_u64(*digest, raw_count);
        arena_rewind(arena, mark);
    }
    return true;
}

static bool test_qwen4_plans(bool verbose, u64 *digest) noexcept {
    HL_ASSERT(digest != nullptr);
    u64 prev_total = 0u;
    for (u32 idx = 0u; idx < 4u; ++idx) {
        const Qwen4QuantProfile prof = qwen4_profile_preset(idx);
        Qwen4MemoryPlan plan;
        if (qwen4_plan_memory(&prof, 8192u, &plan) != STATUS_OK) {
            return false;
        }
        if (plan.peak_vtcm_scratch_bytes > HEXAGON_V81_VTCM_BYTES) {
            return false;
        }
        if (plan.total_weight_bytes <= prev_total) {
            return false;
        }
        prev_total = plan.total_weight_bytes;
        *digest = fnv1a_update_u64(*digest, plan.total_weight_bytes);
        *digest = fnv1a_update_u64(*digest, plan.active_weight_bytes_per_tok);
        if (verbose) {
            const f64 total_gib = static_cast<f64>(plan.total_weight_bytes) / 1073741824.0;
            const f64 act_gib = static_cast<f64>(plan.active_weight_bytes_per_tok) / 1073741824.0;
            std::printf(
                "QWEN4_PLAN moe=%.1fbpw spine=%.1fbpw total=%.2fGiB "
                "active=%.2fGiB vtcm=%lluKiB roof_150gbs=%.1ftok/s\n",
                static_cast<f64>(prof.moe_routed_bits2) * 0.5,
                static_cast<f64>(prof.attention_spine_bits2) * 0.5,
                total_gib, act_gib,
                static_cast<unsigned long long>(plan.peak_vtcm_scratch_bytes / 1024ULL),
                plan.decode_toks_per_sec_150gbs
            );
        }
    }
    return prev_total > 0u;
}

static bool test_one_dst_seed(
    u32 seed_idx,
    Arena *arena,
    NpuSimStats *stats,
    u64 *digest
) noexcept {
    HL_ASSERT(arena != nullptr);
    HL_ASSERT(stats != nullptr);
    const u32 bitrates[9] = {4u, 5u, 6u, 7u, 8u, 10u, 12u, 14u, 16u};
    const u32 shapes_k[4] = {128u, 256u, 256u, 512u};
    const u32 shapes_n[4] = {128u, 128u, 256u, 128u};
    const u32 bits2 = bitrates[seed_idx % 9u];
    const u32 cols_k = shapes_k[seed_idx % 4u];
    const u32 rows_n = shapes_n[(seed_idx / 4u) % 4u];
    const SimMode mode = ((seed_idx & 1u) == 0u) ? SIM_MODE_HVX_FP32 : SIM_MODE_HVX_INT8;

    Prng rng;
    prng_init(&rng, 0x9001ULL + static_cast<u64>(seed_idx));
    const u64 mark = arena_checkpoint(arena);
    const u64 raw_count = exl3_matrix_raw_words(rows_n, cols_k, bits2);
    const u64 htp_bytes = exl3_matrix_htp_bytes(rows_n, cols_k, bits2);

    u16 *raw_w = static_cast<u16 *>(arena_alloc_aligned(arena, raw_count * 2u, 128u));
    u32 *htp_w = static_cast<u32 *>(arena_alloc_aligned(arena, htp_bytes, 128u));
    f32 *suh = static_cast<f32 *>(arena_alloc_aligned(arena, cols_k * 4u, 128u));
    f32 *svh = static_cast<f32 *>(arena_alloc_aligned(arena, rows_n * 4u, 128u));
    f32 *x_in = static_cast<f32 *>(arena_alloc_aligned(arena, cols_k * 4u, 128u));
    f32 *y_sim = static_cast<f32 *>(arena_alloc_aligned(arena, rows_n * 4u, 128u));
    f64 *y_ref = static_cast<f64 *>(arena_alloc_aligned(arena, rows_n * 8u, 128u));

    fill_random_gemv_case(&rng, rows_n, cols_k, bits2, raw_w, suh, svh, x_in);
    if (exl3_repack_raw_to_htp(raw_w, rows_n, cols_k, bits2, htp_w) != STATUS_OK ||
        exl3_reference_gemv_f64(raw_w, suh, svh, x_in, rows_n, cols_k, bits2, arena, y_ref) !=
            STATUS_OK) {
        arena_rewind(arena, mark);
        return false;
    }

    const NpuSimConfig cfg = {HEXAGON_V81_VTCM_BYTES, 8u, 128u, mode, FAULT_NONE, 0u};
    if (npu_sim_exl3_gemv(&cfg, htp_w, suh, svh, x_in, rows_n, cols_k, bits2,
            arena, y_sim, stats) != STATUS_OK) {
        arena_rewind(arena, mark);
        return false;
    }

    const f64 nmse = compute_nmse(y_ref, y_sim, rows_n);
    const f64 limit = (mode == SIM_MODE_HVX_FP32) ? 1e-5 : 5e-4;
    for (u32 n = 0u; n < rows_n; ++n) {
        *digest = fnv1a_update_f32(*digest, y_sim[n]);
    }
    arena_rewind(arena, mark);
    return nmse <= limit;
}

static bool test_negative_controls(Arena *arena, NpuSimStats *stats, u64 *digest) noexcept {
    HL_ASSERT(arena != nullptr);
    HL_ASSERT(stats != nullptr);
    const u32 rows_n = 128u;
    const u32 cols_k = 128u;
    const u32 bits2 = 6u;
    Prng rng;
    prng_init(&rng, 0xBAD5EEDULL);
    const u64 mark = arena_checkpoint(arena);

    const u64 raw_count = exl3_matrix_raw_words(rows_n, cols_k, bits2);
    const u64 htp_bytes = exl3_matrix_htp_bytes(rows_n, cols_k, bits2);
    u16 *raw_w = static_cast<u16 *>(arena_alloc_aligned(arena, raw_count * 2u, 128u));
    u32 *htp_w = static_cast<u32 *>(arena_alloc_aligned(arena, htp_bytes + 16u, 128u));
    f32 *suh = static_cast<f32 *>(arena_alloc_aligned(arena, cols_k * 4u, 128u));
    f32 *svh = static_cast<f32 *>(arena_alloc_aligned(arena, rows_n * 4u, 128u));
    f32 *x_in = static_cast<f32 *>(arena_alloc_aligned(arena, cols_k * 4u, 128u));
    f32 *y_sim = static_cast<f32 *>(arena_alloc_aligned(arena, rows_n * 4u, 128u));
    f64 *y_ref = static_cast<f64 *>(arena_alloc_aligned(arena, rows_n * 8u, 128u));

    fill_random_gemv_case(&rng, rows_n, cols_k, bits2, raw_w, suh, svh, x_in);
    (void) exl3_repack_raw_to_htp(raw_w, rows_n, cols_k, bits2, htp_w);
    (void) exl3_reference_gemv_f64(raw_w, suh, svh, x_in, rows_n, cols_k, bits2, arena, y_ref);

    const NpuSimConfig c_spoil = {
        HEXAGON_V81_VTCM_BYTES, 8u, 128u, SIM_MODE_HVX_FP32, FAULT_SPOIL_WEIGHT_BIT, 1u
    };
    const NpuSimConfig c_vtcm = {1024u, 8u, 128u, SIM_MODE_HVX_FP32, FAULT_VTCM_OVERFLOW, 0u};
    const NpuSimConfig c_none = {
        HEXAGON_V81_VTCM_BYTES, 8u, 128u, SIM_MODE_HVX_FP32, FAULT_NONE, 0u
    };

    const Status s1 = npu_sim_exl3_gemv(
        &c_spoil, htp_w, suh, svh, x_in, rows_n, cols_k, bits2, arena, y_sim, stats
    );
    const f64 spoil_nmse = compute_nmse(y_ref, y_sim, rows_n);
    const Status s2 = npu_sim_exl3_gemv(
        &c_vtcm, htp_w, suh, svh, x_in, rows_n, cols_k, bits2, arena, y_sim, stats
    );
    const u8 *unaligned_ptr = reinterpret_cast<const u8 *>(htp_w) + 4u;
    const Status s3 = npu_sim_exl3_gemv(
        &c_none, reinterpret_cast<const u32 *>(unaligned_ptr),
        suh, svh, x_in, rows_n, cols_k, bits2, arena, y_sim, stats
    );
    const Status s4 = npu_sim_exl3_gemv(
        &c_none, htp_w, suh, svh, x_in, rows_n, cols_k, 9u, arena, y_sim, stats
    );

    *digest = fnv1a_update_u64(
        *digest, static_cast<u64>(s2) * 100u + static_cast<u64>(s3) * 10u + s4
    );
    arena_rewind(arena, mark);
    return s1 == STATUS_OK && spoil_nmse > 1e-4 && s2 == STATUS_VTCM_EXHAUSTED &&
        s3 == STATUS_ALIGNMENT_ERROR && s4 == STATUS_INVALID_BITS2;
}

static bool parse_args(int argc, char **argv, u32 *seeds_out, bool *show_plan_out) noexcept {
    HL_ASSERT(seeds_out != nullptr);
    HL_ASSERT(show_plan_out != nullptr);
    *seeds_out = 64u;
    *show_plan_out = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--seeds") == 0 && i + 1 < argc) {
            const unsigned long parsed = std::strtoul(argv[++i], nullptr, 10);
            if (parsed == 0ul || parsed > 10000ul) {
                return false;
            }
            *seeds_out = static_cast<u32>(parsed);
        } else if (std::strcmp(argv[i], "--qwen4-plan") == 0) {
            *show_plan_out = true;
        } else {
            return false;
        }
    }
    return true;
}

} // namespace hexlight

int main(int argc, char **argv) {
    using namespace hexlight;
    u32 seeds = 64u;
    bool show_plan = false;
    if (!parse_args(argc, argv, &seeds, &show_plan)) {
        std::printf("Usage: hexlight_dst [--seeds N] [--qwen4-plan]\n");
        return 2;
    }

    Arena arena;
    arena_init(&arena, g_arena_storage, sizeof(g_arena_storage));
    u64 digest = fnv1a_init();
    NpuSimStats stats = {};

    if (!test_codec_roundtrips(&arena, &digest) || !test_qwen4_plans(show_plan, &digest)) {
        std::printf("DST_FAIL phase=codec_or_qwen4\n");
        return 1;
    }
    for (u32 s = 0u; s < seeds; ++s) {
        if (!test_one_dst_seed(s, &arena, &stats, &digest)) {
            std::printf("DST_FAIL phase=seed seed=%u\n", s);
            return 1;
        }
    }
    if (!test_negative_controls(&arena, &stats, &digest)) {
        std::printf("DST_FAIL phase=negative_controls\n");
        return 1;
    }

    std::printf(
        "DST_PASS seeds=%u ops=%u dma_read=%lluB vtcm_peak=%lluB arena_peak=%lluB "
        "DST_DIGEST=0x%016llx\n",
        seeds, stats.ops_executed,
        static_cast<unsigned long long>(stats.dma_read_bytes),
        static_cast<unsigned long long>(stats.vtcm_peak_bytes),
        static_cast<unsigned long long>(arena.high_water_bytes),
        static_cast<unsigned long long>(digest)
    );
    return 0;
}
