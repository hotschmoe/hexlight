# Session Handoff & Engineering Reference (`hexlight`)

Start a fresh session in this repository (`hexlight`) using this file as the baseline contract,
command reference, and milestone roadmap.

## 1. Verified Baseline State (Sprint 6 — Battery Power)

- **Pure-core C++23 (`src/core/`, `src/exl3/`, `src/qwen4/`, `src/sim/`, `src/safetensors/`, `src/server/`, `src/dst/`, `src/tools/`)**:
  - Strict TigerStyle enforced (`TIGERSTYLE_PASS files=38 functions=719 assertions=1442 avg_per_fn=2.01`):
    `<= 70` lines/fn, `<= 100` cols, static bump `Arena` (`arena_peak=5,736,576 B`), zero external
    dependencies, zero post-init heap allocation/exceptions/STL/`size_t`.
  - FTLC `0.4.24 --facts` confirms `allocates=null`, `may_throw=null`, `syscall=null` across all
    emitted pure-core functions (`0` violations).
  - Bit-exact `DST_PASS seeds=256 ops=302 dma_read=7552512B vtcm_peak=262144B arena_peak=5736576B DST_DIGEST=0x2286c5a6b69c3113`
    verified identically across:
    - `ftlc 0.4.24 (x64-windows)` local PE (`--facts`)
    - `clang++ 22.1.8` native ARM64 (`-O2 -ffp-contract=off`)
- **Zero-Dependency `safetensors` Parser, Multi-Slab `Qwen4` Graph & Streaming `.hlx` Overlay (`src/safetensors/`, `src/qwen4/`, `src/tools/hexlight_repack.cpp`)**:
  - Streaming Win32 `MapViewOfFile` / POSIX `mmap` EXL3 (`mul1`) inspector and `128`-byte-aligned
    `.hlx` repacker with FNV-1a payload integrity digest (`REPACK_SPOT_CHECK nmse=7.822766e-13 status=PASS`),
    plus `qwen4_estimate_synth_slab_bytes_ex`, `qwen4_build_synthetic_weights_ex`, `qwen4_ref_step_slabs`,
    and `qwen4_overlay_hlx_weights` supporting split multi-slab & mixed-bitrate (`8.0`/`2.5 bpw`) layouts.
- **Zero-SDK Hexagon v81 NPU Runtime (`src/htp/`, `src/hal/`)**:
  - Zero Qualcomm SDK headers and zero `qaic` across all targets via `zig clang 22.1.8` + `zig ld.lld`
    (`HTP_SO_BYTES=156612`, **`ZIG_ASM_HVX_SPILLS=0`**, **`ZIG_OPS_HVX_SPILLS=0`**, **`HTP_SO_HVX_SPILLS=0`**,
    `SIGNED_CAT_VERIFIED=1`), clean-room ABI headers, repo-wide canonical `Vsf` accumulators (`VQF32_ADD_SUB_MATCHES=0`),
    in-step atomic `job_gen` spin dispatch, UDMA `dstate=0` template reuse + `g_chain_cache`, `32 B` descriptors +
    Type 1 2D UDMA, `htp_merge16` + dual-issue `vdmpy_VhVh_sat`, unsigned `u8` `vasr_sat` + `vrmpy_VubVb`,
    L1D `.bss` GDN staging + `Q6_R_vextract_VR`, precomputed RoPE + parallel `QSA_PREP`, fused `out_proj+res+norm` /
    `shared_expert` / `moe_reduce+norm` (`DISPATCH_CALLS` `61 -> 37`), and per-op `--profile-ops` telemetry.
  - **Linux ARM64 parity ELF** (`pkg/bin/hexlight_server_linux_arm64`, `ELF64` `EM_AARCH64=183`, `570,152 B`,
    plus `pkg/bin/hexlight_htp_spike_linux_arm64`, `221,760 B`) compiled cleanly via `-BuildLinux`.
  - **Live `HTP0` `Qwen4` 4-layer geometry benchmarks (`X2E94100`, `2112 MHz`, `8192 KiB` VTCM, battery power)**:
    - `SERVER_BENCH_4L` (FP32): **`3.06 ms/step`** (**`est_qwen4_40l_tok_s=28.17`**; vs Sprint 1 `240.62 ms`)
    - `SERVER_BENCH_4L_INT8` (`vrmpy`): **`2.86 ms/step`** (**`est_qwen4_40l_tok_s=30.13`**; faster than FP32)
    - `SERVER_BENCH_4L_MIXED` (`167.8 MiB`): **`2.99 ms/step`** FP32 (**`est_qwen4_40l_tok_s=28.50`**) / **`2.92 ms/step`** INT8 (**`est_qwen4_40l_tok_s=29.17`**)
    - `--profile-ops` (`PROF_4L_INT8`): **`6,018,086` cyc** (`2.853 ms`, `-7.4%` vs Phase 1 `6,499,318`), non-GEMV `other_k=375` (`6.2%`).
  - **Live 40-Layer `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB` + Sprint 8b-Fix (`AC Power`, `2112 MHz`, `8192 KiB` VTCM, `TOOLCHAIN=zig`, `ZIG_*_HVX_SPILLS=0`, `SIGNED_CAT_VERIFIED=1`)**:
    - `TIGERSTYLE_PASS files=47 functions=1031 assertions=2070 avg_per_fn=2.01`; Clang & FTLC `DST_PASS DST_DIGEST=0x7a0799c0b8036ecc`; `V81_SIM_SUMMARY status=PASS`.
    - `--self-test`: `SERVER_REAL_QWEN4_PREFILL_VERIFY b=9 pf_tok=193 m1_tok=193 ref_tok=193 nmse_m1=9.996755e-06 nmse_ref=8.035099e-05 status=PASS`, `SERVER_SELF_TEST status=PASS`.
    - 40L `--int8` France smoke: exact 27-token match, **`22.83 tok/s` decode**, `65.43 tok/s` (`n=21`, `320.94 ms`).
    - `--prefill-bench`: **`77.38 tok/s`** (`pp32`), **`103.14 tok/s`** (`pp128`), **`102.62 tok/s`** (`pp256`), **`97.84 tok/s`** (`pp512`), **`87.80 tok/s`** (`pp1024`) after eliminating `HC_MIX` scalar-VTCM contention (`1851.3 -> 173.2 ms`, `10.7x`).
    - Live `pi` CLI (`--max-seq 32768`): France test (`23.65 s`) + file-read tool test on `scripts/check_tigerstyle.py` (`124.77 s`, `prefix_cache_hits=2`, `prefix_cache_saved_tokens=2704`); `bench_tool_suite.py`: **`30/33 PASS`** (`320.5 s`, `4.50 eff_tok_s`).
    - `c=1/2/4` NPU concurrency spike: `c=2` time-slices cleanly (`wall_s 2.20 -> 4.49`, zero aggregate gain); `c=4` rejects 2/4 sessions (`dsp_rc=0x80000402`).
  - **Phase C2.5 & D (`PP512` `517+ tok/s`, MTP Decode, Host-DSP Ring Coherency, & 32K `pi` OpenAI Server)**:
    - Strict TigerStyle (`TIGERSTYLE_PASS files=50 functions=1397 assertions=2817 avg_per_fn=2.02`), Clang & FTLC `DST_PASS DST_DIGEST=0x7a0799c0b8036ecc`, `HTP_SO_HVX_SPILLS=0`, and live `SERVER_SELF_TEST status=PASS`.
    - L1D$-staged Q4LH batched kernels, paired-`blk` UDMA chaining, zero-spill `HC_DOWN`, fused small-`b` `HC_UP+COMBINE`, `GDN_HEADS` `kh` L1D$ cache reuse, `QSA_HEADS` `gsz=4` tiling, and permanent MTP slab 22 mapping lifted live 40-layer `HTP0` performance to **`PP512 = 517.21 tok/s`**, **`FIB_64 mtp=0 = 42.75 tok/s`**, **`mtp=2 = 48.54 tok/s`**, **`mtp=3 = 47.64..49.17 tok/s`**, and **`B19_32 mtp=2 = 54.83 tok/s`** (`52.33 tok/s` at `mtp=4`).
    - Fixed ARM64 Windows EL0 `dc cvac` trap (`0xC000001D`) using `dsb sy` (`srv_full_barrier()`), `RPCMEM_FLAG_UNCACHED` cache-line-isolated `htp_infer_ring` (`384 B`), and DSP cache invalidation (`20/20` `FIB_64 --mtp 3 --smoke-gen 64` stress runs passed with `0` ring mismatches).
    - Verified [serve-qwen4.ps1](../scripts/serve-qwen4.ps1) (`--q4 --int8 --mtp 2 --max-seq 32768 --port 8080`) end-to-end with live `pi` CLI single-turn and multi-turn coding-agent sessions (`read`/`edit`/`bash`, `prefix_cache_saved_tokens=5193`).

## 2. Daily Commands & Environment Discipline

```powershell
# 1. Mechanical TigerStyle audit + Clang / FTLC DST & hexlight_repack build & run
powershell -ExecutionPolicy Bypass -File scripts/build-dst.ps1

# 2. Alternative zero-MSVC native ARM64 build with zig c++
zig c++ -std=c++23 -O3 -ffp-contract=off -Wall -Wextra -Werror -Wconversion `
  -fno-exceptions -fno-rtti `
  src/exl3/exl3_codec.cpp src/qwen4/qwen4_plan.cpp src/sim/npu_sim.cpp src/sim/htp_queue_sim.cpp `
  src/safetensors/safetensors.cpp src/safetensors/exl3_shard.cpp src/dst/dst_main.cpp `
  -o build/hexlight_dst_zig.exe
.\build\hexlight_dst_zig.exe --seeds 256 --qwen4-plan

# 3. Inspect, pack, and verify EXL3 safetensors -> 128B-aligned .hlx super-tiles
.\build\hexlight_repack_clang.exe --inspect <shard.safetensors>
.\build\hexlight_repack_clang.exe --pack <shard.safetensors> <out.hlx> --verify --spot-check
.\build\hexlight_repack_clang.exe --verify <out.hlx>

# 3. Fetch latest CI cross-built ftlc.exe (x64-windows) into gitignored tools/bin/
New-Item -ItemType Directory -Force -Path tools\bin | Out-Null
$runId = gh run list --repo hotschmoe/hexlight --workflow ci --status success --limit 1 --json databaseId --jq '.[0].databaseId'
gh run download $runId --repo hotschmoe/hexlight -n ftlc-x64-windows -D tools\bin

# 4. Build & sign Hexagon v81 DSP .so + native ARM64 FastRPC spike (zero SDK / zero qaic default)
#    Pass -CertPath <pfx> (or $env:HEXLIGHT_SIGN_CERT) or -CertSubject <subject> (or $env:HEXLIGHT_SIGN_SUBJECT).
powershell -ExecutionPolicy Bypass -File scripts/build-htp.ps1 -Toolchain zig -CertSubject <subject> -BuildLinux -SkipSim
#    Hybrid or pure Qualcomm toolchain (+ hexagon-sim):
powershell -ExecutionPolicy Bypass -File scripts/build-htp.ps1 -Toolchain hybrid -CertSubject <subject> -SkipSim
powershell -ExecutionPolicy Bypass -File scripts/build-htp.ps1 -Toolchain qualcomm -CertSubject <subject>

# 5. Live HTP0 execution modes & NPU-only OpenAI HTTP inference server
$env:ADSP_LIBRARY_PATH = "$PWD\pkg\lib;"
.\pkg\bin\hexlight_htp_spike.exe
.\pkg\bin\hexlight_htp_spike.exe --no-udma
.\pkg\bin\hexlight_htp_spike.exe --ring
.\pkg\bin\hexlight_hw_probe.exe
.\pkg\bin\hexlight_server.exe --self-test
.\pkg\bin\hexlight_server.exe --bench
.\pkg\bin\hexlight_server.exe --profile-ops
.\pkg\bin\hexlight_server.exe --host 127.0.0.1 --port 8080 --profile bench
.\pkg\bin\hexlight_server.exe --model model.hlx --vocab vocab.txt --delayed-slabs --profile mixed --int8
```

### Server CLI Flags & HTTP Endpoints (`hexlight_server`)
- **CLI**: `--self-test`, `--bench`, `--profile-ops`, `--model-dir <dir>`, `--model <f.hlx>`, `--vocab <f>`, `--delayed-slabs`, `--profile mini|bench|mixed`, `--int8`, `--kv-fp16`, `--max-seq <n>`, `--smoke-tokens <csv>`, `--smoke-gen <n>`, `--prefill-bench <n>`, `--smoke-profile`, `--host <ip>`, `--port <n>`, `--help`.
- **HTTP/1.1 + CORS**: `GET /health`, `GET /metrics` (`HlRuntimeStats` live NPU counters), `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions` (`"stream":true` SSE, `"ignore_eos":true|false`), `OPTIONS` preflight (`204 No Content`), graceful `Ctrl+C` shutdown.
- **Linux ARM64 Parity**: `pkg/bin/hexlight_server_linux_arm64` (`src/server/server_linux_arm64.cpp`), supporting matching CLI, `/dev/fastrpc-cdsp` `HAP_mmap2`/`FASTRPC_MAP_FD_DELAYED`, and UNIX signals (`SIGINT`/`SIGTERM`).

**Live `HTP0` Execution Rule**:
- Always point `ADSP_LIBRARY_PATH` at `...\hexlight\pkg\lib;` before invoking
  `pkg\bin\hexlight_htp_spike.exe`.
- Always acquire the shared machine NPU lock around any live `HTP0` run to avoid concurrent CDSP
  session collisions.
- Never commit build artifacts (`build/`, `pkg/`, `tools/`), `.pfx`/`.cat` signing certs, or
  machine-specific credential paths.

## 3. Reference List

- **Internal Docs**:
  - [TIGER_STYLE.md](TIGER_STYLE.md) — Verbatim TigerBeetle coding & DST rules.
  - [TIGER_STYLE_HEXLIGHT.md](TIGER_STYLE_HEXLIGHT.md) — Automated rules & FTLC `--facts` contract.
  - [ARCHITECTURE.md](ARCHITECTURE.md) — `Qwen4-35B-A3B` geometry, VTCM sketch, FTLC/`zig c++`/FastRPC boundary.
  - [EXL3_FORMAT.md](EXL3_FORMAT.md) — `mul1` constants, `0xAAAA` half-bit windows, `128x64` super-tiles.
  - [DST.md](DST.md) — Seeded PRNG, oracle pairing, and injectable hardware faults.
  - [SPIKE_LOG.md](SPIKE_LOG.md) — Baseline measurements, CI receipts, and compiler benchmarks.
  - [TOOLCHAIN_STUDY.md](TOOLCHAIN_STUDY.md) — Four-option open-toolchain & FastRPC/ring control study.
  - [HARDWARE_QUIRKS.md](HARDWARE_QUIRKS.md) — Empirical `X2E94100` / Hexagon v81 memory-island, UDMA, & VA-limit characterization.
- **External Specs & Toolchains**:
  - TigerBeetle TigerStyle: `https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md`
  - FTLC Compiler (`0.4.24`): `https://github.com/rysana-os/ftlc` (`docs/command-line.md`, `docs/build.md`, `docs/targets/`)
  - EXL3 Reference & `Qwen4-35B-A3B`: `turboderp-org/exllamav3` (`mul1` codebook, `H_128`, `Qwen4-35B-A3B-exl3`)
  - Zig Compiler (`0.17.0` `zig c++`): bundled Clang/LLVM/LLD/libc++ for native ARM64 Windows & cross builds
  - Qualcomm Hexagon SDK `6.6.0.0` + `HEXAGON_Tools 19.0.07` (`qaic`, `hexagon-clang` v81 HVX/HMX, `HAP_compute_res`, FastRPC)

## 4. Next Engineering Milestones

1. **Zero-Dependency `safetensors` Header Parser & Streaming Repacker [DONE]**:
   - Implemented pure-core `st_parse_buffer` / `exl3_shard_discover` / `.hlx` format and
     streaming mmap CLI (`hexlight_repack`), verified across FTLC `--facts`, Clang, `zig c++`,
     synthetic multi-bitrate shards, and 12 negative controls. Run against full local
     `Qwen4-35B-A3B-exl3` HuggingFace shards once staged.
2. **Persistent CDSP Worker Queue & Zero-Copy Buffer Management [DONE — LIVE `HTP0` VERIFIED]**:
   - Implemented `htp_protocol.h`, `src/sim/htp_queue_sim.cpp`, 8-thread QuRT HVX pool + `dspqueue_import`
     (draining `dspqueue_read_noblock`/`dspqueue_write_noblock` inside `htp_dq_packet_cb`) +
     `HAP_MEM_FLAGS_EXTENDED_MAP` hooks in `src/htp/hexlight_htp_queue.c`, and Windows ARM64 HAL in
     `src/hal/htp_fastrpc_win_arm64.cpp`. Verified live on `HTP0` (`packets=17 status=PASS`).
3. **Production HVX INT8 & HMX FP16 Super-Tile Kernels [DONE — LIVE `HTP0` VERIFIED]**:
   - Implemented `HTP_SO_HVX_SPILLS=0` HVX FP32 (`qf32`), INT8 (`Q6_Vw_vrmpyacc_VwVbVb`), HMX `32x32`
     FP16 dequantization (`max_ulp=0`, `Q6_Vhf_vcvt_VsfVsf(vf_e, vf_o)`), `m=32` FP16 prefill,
     1024 KiB VTCM ping-pong staging, and L2-cache-line User DMA (`Q6_dccleana_A` + `syncht` + `dmstart`/`dmwait`),
     verified on both `hexagon-sim -mv81na_2 --timing` and live `HTP0` (`udma=1` and `--no-udma`).
4. **Open-Toolchain & Hardware-Control Study [DONE — LIVE `HTP0` VERIFIED]**:
   - Eliminated Qualcomm SDK headers and `qaic`, proved Option A (`zig 22.1.8` + `zig ld.lld`)
     live on `HTP0` across `dspqueue` (`udma=1`, `--no-udma`) and zero-`dspqueue` `--ring`,
     empirically confirmed Option B's Windows `.cat` gate (`0x80000406`), built/verified Option C
     Linux ARM64 Unsigned PD HAL (`cdsp` + direct `/dev/fastrpc-cdsp` `ioctl`), and benchmarked
     Option D (`hybrid`) + `qualcomm`. See [TOOLCHAIN_STUDY.md](TOOLCHAIN_STUDY.md).
5. **Hardware Quirks & Memory-Island Characterization (`hexlight_hw_probe.exe`) [DONE — LIVE `HTP0` VERIFIED]**:
   - Verified on `X2E94100` (`HTP0`, battery power): `2112 MHz` `PEAK` unlock (`DCVS_v3 latency > 1`),
     `8 MiB` single-page VTCM (`1.068 TB/s` @ 8th read, `7.6x` 4096B bank-conflict drop),
     `1 MiB` CDSP L2 cliff (`484 -> 55 GB/s`), `34 GB/s` coherent vs `151.8..154.8 GB/s` bypass/chained/2D UDMA,
     `256 B` bypass alignment (`-16.6%` at 128 B), and `3584 MiB` (`7 x 512 MiB`) 32-bit VA ceiling
     with `13 us` `HAP_mmap2` sliding windows (`2 MiB` HSV39 `EXTENDED_MAP` supported). See [HARDWARE_QUIRKS.md](HARDWARE_QUIRKS.md).
6. **`Qwen4-35B-A3B` NPU-Only Operator Graph, Full HVX Optimization, Profiling & HTTP Server [DONE — LIVE `HTP0` VERIFIED]**:
   - Implemented 100% NPU-only full-graph persistent `--ring` runtime ([hexlight_htp_infer.c](../src/htp/hexlight_htp_infer.c)),
     vectorized all post-ops & INT8 `htp_prepare_x_kvecs_i8_sk` in pure HVX, added atomic `job_gen` spin dispatch,
     UDMA `dstate=0` reset + `g_chain_cache`, `32 B` / Type 1 2D UDMA descriptors, repo-wide canonical `Vsf` accumulators,
     Sprint 5 `htp_merge16` + dual-issue `vdmpy_VhVh_sat`, unsigned `u8` `vasr_sat` + `vrmpy_VubVb` + quantized-`x` bias cancellation
     across `i8_b6`/`i8_b8`/`i8_b5`/generic, folded `htp_reduce_vtcm_cols_hvx` (`90` pkts), HVX greedy argmax,
     Sprint 6 `--profile-ops` instrumentation, UDMA-bypass `gdn_conv`/`f32_gemv`/`gdn_vh`/`embed`, L1D GDN staging + `Q6_R_vextract_VR`,
     precomputed RoPE + parallel `QSA_PREP`, fused `out_proj+res+norm` / `shared_expert` / `moe_reduce+norm`,
     multi-slab `.hlx` overlay (`FASTRPC_MAP_FD_DELAYED`), `/metrics` + CORS + `ignore_eos` HTTP/SSE endpoints, and Linux ARM64 server parity.
   - Verified live on `HTP0` (**battery power**, `2112 MHz`, `8192 KiB` VTCM): `3.06 ms/step` FP32 (`est_qwen4_40l_tok_s=28.17`),
     **`2.86 ms/step` INT8 (`est_qwen4_40l_tok_s=30.13`, `SERVER_NPU_INT8_CHECK nmse=1.05e-04`, `DELAYED_INT8 nmse=7.63e-05`)**,
     and `2.99/2.92 ms/step` Mixed (`28.50/29.17 tok/s`), plus `SELFTEST_EXIT=0`, `BENCH_EXIT=0`, and `PROFILE_EXIT=0`.
7. **Full `Qwen4-35B-A3B` `.hlx` Runtime, Prefix Caching, & Pure-Zig HVX Batched Prefill [DONE — LIVE `HTP0` VERIFIED]**:
   - Verified 40-layer `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB` end-to-end on `HTP0` (`22` slabs, NVMe `NGramEmbedding`, `--int8` EXL3 + INT8 KV + `hc_i8=1`), `k_blk=8` `4x4` dual-`vrmpy` prefill, transposed-32 `HC_MIX` without scalar VTCM traffic (`103.14 tok/s` `pp128`, `22.83 tok/s` decode), live `pi` tool-calling + prefix cache (`2,704` saved tokens), and `30/33` coding-agent suite. See [SPIKE_LOG.md](SPIKE_LOG.md).
8. **Sprint 9 — HMX `mxmem` EXL3 Prefill & FlashAttention `QSA_HEADS` `Q`-Tiling [NEXT]**:
   - Unlock hardware HMX matrix engines (`mxmem` / `hybrid` or encoded HMX packets) to break past the `517 tok/s` (`PP512`) HVX `vrmpy` ceiling.
   - Extend FlashAttention-style `Q`-tiling / chunked KV scanning at `4K..32K` prompt lengths to minimize `QSA_HEADS` quadratic scaling.
