# `hexlight`

Zero-dependency, **100% NPU-only** (`cpu_compute=false`) Hexagon v81 inference engine in C/C++23
targeting **`Qwen4-35B-A3B`** with variable-bpw **EXL3 (`mul1` + `H_128`)** quantization, built
under strict [TigerStyle](docs/TIGER_STYLE.md) (`50` files, `1,397` functions, `2,817` assertions),
zero Qualcomm SDK headers and zero `qaic` (`zig clang 22.1.8` + `zig ld.lld` default), verified with
**FTLC `--facts`** effect analysis and bit-exact **Deterministic Simulation Testing (DST)**.

## Highlights & Verified Performance

Tested live on Qualcomm Snapdragon X2 Elite Extreme (`X2E94100`, Hexagon v81 `HTP0`, `2112 MHz`,
`8192 KiB` VTCM, `48 GiB` LPDDR5X, Windows 11 ARM64 on AC power) serving 40-layer
`Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB` (`22` slabs, NVMe-parked `NGramEmbedding`, `--q4 --int8`,
`cpu_compute: false`):

- **Prefill (`PP512`)**: **`517.21 tok/s`** via L1D$-staged Q4LH/INT8 batched kernels, paired-`blk`
  chained User DMA (`>150 GB/s`), and `QSA_HEADS` `gsz=4` tiling.
- **Decode**: **`42.75 tok/s`** baseline (`--mtp 0`), **`48.54 tok/s`** (`--mtp 2`), **`47.64–49.17
  tok/s`** (`--mtp 3`), and **`54.83 tok/s`** (`mtp=2`, `B19_32`), with **20/20** stress runs exact
  over cache-line-isolated `htp_infer_ring` IPC.
- **32K OpenAI HTTP/SSE Server**: Supports `GET /health`, `GET /metrics`, `GET /v1/models`,
  `POST /v1/completions`, `POST /v1/chat/completions` (`"stream":true` SSE, tool calls, prefix cache,
  `--max-seq 32768`, `--mtp 2`), verified end-to-end with coding-agent CLIs (`pi`, `omp`).
- **Zero-Vendor Toolchain & Zero Register Spills**: Compiled end-to-end with `zig clang 22.1.8` +
  `zig ld.lld` (with optional `-Toolchain hybrid` or `-Toolchain qualcomm`), `HTP_SO_HVX_SPILLS=0`,
  and Linux ARM64 Unsigned PD parity binaries (`-BuildLinux`).
- **TigerStyle + FTLC `--facts` + Bit-Exact DST**: `TIGERSTYLE_PASS files=50 functions=1397
  assertions=2817 avg_per_fn=2.02`, zero heap/exceptions/STL in pure core, and bit-identical
  `DST_DIGEST=0x7a0799c0b8036ecc` (`256` seeds across Native ARM64 Clang and FTLC `0.4.24`).

## Project Pillars

- **Hexagon v81 native (`128 K x 64 N` HVX super-tiles)**: Word-interleaved across 32 `uint32`
  lanes so a single 128-byte vector load feeds all 32 `16x16` sub-tiles simultaneously with zero
  gathers across `Qwen4-35B-A3B` linear projections and MoE experts.
- **EXL3 (`mul1`) variable half-bit quantization**: Single parameterized codec supporting `2.0` to
  `8.0` bpw (`bits2 in {4,5,6,7,8,10,12,14,16}`), paired with `H_128` Hadamard rotation (`suh`,
  `svh`).
- **TigerStyle + Zero Dependencies**: Static bump-arena memory only (`malloc`/`new`/`std::vector`/
  `std::string` banned), `<= 70` lines per function, `<= 100` columns, `>= 2` assertions per
  function, enforced by [check_tigerstyle.py](scripts/check_tigerstyle.py) and FTLC `--facts`.
- **Deterministic Simulation Testing (DST)**: Single-seed SplitMix64 generator driving paired
  raw-HF FP64 oracle vs HTP super-tile/queue simulator (`SIM_MODE_HVX_FP32` and
  `SIM_MODE_HVX_INT8`) plus mandatory fault-injection negative controls.

## Repository Layout

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Hardware & `Qwen4-35B-A3B` geometry, VTCM budget, and FTLC/Zig/FastRPC plane split.
- [docs/EXL3_FORMAT.md](docs/EXL3_FORMAT.md) — Exact `mul1` codebook and `128x64` HVX super-tile binary layout.
- [docs/DST.md](docs/DST.md) — Simulation testing and injected fault suite.
- [docs/TOOLCHAIN_STUDY.md](docs/TOOLCHAIN_STUDY.md) — Zero-SDK / zero-`qaic` open toolchain study (`zig` vs `hybrid` vs `qualcomm`, `dspqueue` vs `--ring`, Linux Unsigned PD).
- [docs/HARDWARE_QUIRKS.md](docs/HARDWARE_QUIRKS.md) — Empirical `X2E94100` / Hexagon v81 VTCM, L2, UDMA, and 32-bit VA characterization.
- [docs/SPIKE_LOG.md](docs/SPIKE_LOG.md) — Chronological engineering log of FTLC CI, DST, hardware probes, and live `HTP0` receipts.
- [docs/HANDOFF.md](docs/HANDOFF.md) — Session onboarding, CLI/server flags, and next milestones.
- [docs/TIGER_STYLE.md](docs/TIGER_STYLE.md) & [docs/TIGER_STYLE_HEXLIGHT.md](docs/TIGER_STYLE_HEXLIGHT.md) — Upstream TigerStyle spec and automated enforcement rules.
- `src/core/` — Fixed types, trap assertions, static `Arena`, deterministic `Prng` / FNV-1a.
- `src/exl3/` — Parameterizable EXL3 (`mul1` + `H_128`) encoder/decoder, repack/unpack, FP64 oracle.
- `src/qwen4/` — `Qwen4-35B-A3B` graph, `.hlx` slab loader, NVMe `NGramEmbedding`, BPE tokenizer, and chat formatter.
- `src/safetensors/` — Zero-dependency `safetensors` parser and EXL3 shard inspector/repacker.
- `src/sim/` & `src/dst/` — Static-arena Hexagon v81 HVX/queue simulator and DST runner (`--seeds N --qwen4-plan`).
- `src/htp/` — Hexagon v81 DSP clean-room ABI headers, QuRT worker pool, ring IPC, HVX/Q4LH/HMX/MTP prefill & decode kernels.
- `src/hal/` — Clean-room Windows ARM64 and Linux ARM64 FastRPC HAL drivers & `hexlight_hw_probe`.
- `src/server/` — Zero-dependency HTTP/1.1 + SSE OpenAI inference server (`hexlight_server`).
- `src/tools/` — Zero-dependency ELF `swiv_stamp` and `.hlx` repacker (`hexlight_repack`).
- `scripts/` — `check_tigerstyle.py`, `build-dst.ps1`, `build-htp.ps1`, `serve-qwen4.ps1`, `bench_tool_suite.py`.

## Build & Quickstart

```powershell
# 1. TigerStyle check + DST + hexlight_repack + swiv_stamp (ARM64 Clang + local FTLC if present)
powershell -ExecutionPolicy Bypass -File scripts/build-dst.ps1

# 2. Build & catalog-sign Hexagon v81 DSP .so + native ARM64 FastRPC binaries (zero SDK / zero qaic)
#    Pass -CertPath <pfx> (or $env:HEXLIGHT_SIGN_CERT) or -CertSubject <subject> (or $env:HEXLIGHT_SIGN_SUBJECT).
powershell -ExecutionPolicy Bypass -File scripts/build-htp.ps1 -Toolchain zig -CertSubject <subject> -SkipSim

# 3. Verify live NPU self-test (from repo root)
$env:ADSP_LIBRARY_PATH = "$PWD\pkg\lib;"
.\pkg\bin\hexlight_server.exe --self-test

# 4. Serve Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB over OpenAI-compatible HTTP/SSE on port 8080
powershell -ExecutionPolicy Bypass -File scripts/serve-qwen4.ps1 -Port 8080 -Mtp 2 -MaxSeq 32768
```

Detailed receipts, Linux ARM64 cross-builds (`-BuildLinux`), and milestone history are logged in
[docs/SPIKE_LOG.md](docs/SPIKE_LOG.md) and [docs/HANDOFF.md](docs/HANDOFF.md).
