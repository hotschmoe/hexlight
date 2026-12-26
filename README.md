# `hexlight`

Zero-dependency Hexagon v81 NPU inference engine in C/C++23 targeting `Qwen4-35B-A3B` with
variable-bpw **EXL3 (`mul1` + `H_128`)** quantization, built under strict
[TigerStyle](docs/TIGER_STYLE.md), compiled
with **FTLC** (`rysana-os/ftlc`) and Qualcomm Hexagon Tools, and verified with **Deterministic
Simulation Testing (DST)**.

## Project Pillars

- **Hexagon v81 native (`128 K x 64 N` HVX super-tiles)**: Word-interleaved across 32 `uint32`
  lanes so a single 128-byte vector load feeds all 32 `16x16` sub-tiles simultaneously with zero
  gathers or padding across `Qwen4-35B-A3B` linear projections.
- **EXL3 (`mul1`) variable half-bit quantization**: Single parameterized codec supporting `2.0` to
  `8.0` bpw (`bits2 in {4,5,6,7,8,10,12,14,16}`), paired with `H_128` Hadamard rotation (`suh`,
  `svh`).
- **TigerStyle + Zero Dependencies**: Static bump-arena memory only (`malloc`/`new`/`std::vector`/
  `std::string` banned), `<= 70` lines per function, `<= 100` columns, `>= 2` always-active
  assertions per function, enforced by
  [check_tigerstyle.py](scripts/check_tigerstyle.py)
  and FTLC `--facts` effect checks.
- **Deterministic Simulation Testing (DST)**: Single-seed SplitMix64 generator driving paired
  raw-HF FP64 oracle vs HTP super-tile simulator (`SIM_MODE_HVX_FP32` and `SIM_MODE_HVX_INT8`) plus
  mandatory fault-injection negative controls.

## Repository Layout

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Hardware & `Qwen4-35B-A3B` geometry, VTCM budget, and FTLC/Zig/FastRPC plane split.
- [docs/EXL3_FORMAT.md](docs/EXL3_FORMAT.md) — Exact `mul1` codebook and `128x64` HVX super-tile binary layout.
- [docs/DST.md](docs/DST.md) — Simulation testing and injected fault suite.
- [docs/TIGER_STYLE.md](docs/TIGER_STYLE.md) — Verbatim upstream TigerBeetle specification.
- [docs/SPIKE_LOG.md](docs/SPIKE_LOG.md) — Verified FTLC CI, compile benchmark, DST, and live `HTP0` receipts.
- [docs/HANDOFF.md](docs/HANDOFF.md) — Session onboarding, toolchain quickstart, references, and next milestones.
- `src/core/` — Fixed types, trap assertions, static `Arena`, deterministic `Prng` / FNV-1a.
- `src/exl3/` — Parameterizable EXL3 (`mul1` + `H_128`) encoder/decoder, repack/unpack, FP64 oracle.
- `src/qwen4/` — Compile-time aligned `Qwen4-35B-A3B` geometry & mixed-bpw VTCM planner.
- `src/sim/` — Simulated Hexagon v81 HVX engine with VTCM & fault injection.
- `src/dst/` — Static-arena DST runner (`--seeds N --qwen4-plan`).
- `src/htp/` — Hexagon v81 DSP FastRPC IDL & HVX micro-kernel (`hexagon-clang`).
- `src/hal/` — Thin native Windows ARM64 FastRPC driver & live `HTP0` EXL3 spike.
- `src/tools/` — Zero-dependency ELF32/ELF64 SWIV stamper (`swiv_stamp.cpp`).

## Build & Verification

```powershell
# 1. TigerStyle check + DST + swiv_stamp (Clang 22 + local FTLC if present)
powershell -ExecutionPolicy Bypass -File scripts/build-dst.ps1

# 2. Alternative native ARM64 build with zig c++ (bit-identical DST digest)
zig c++ -std=c++23 -O3 -ffp-contract=off -Wall -Wextra -Werror -Wconversion `
  -fno-exceptions -fno-rtti `
  src/exl3/exl3_codec.cpp src/qwen4/qwen4_plan.cpp src/sim/npu_sim.cpp src/dst/dst_main.cpp `
  -o build/hexlight_dst_zig.exe

# 3. Hexagon v81 DSP kernel (.so) + SWIV + catalog signing + native ARM64 FastRPC spike
powershell -ExecutionPolicy Bypass -File scripts/build-htp.ps1 -CertPath <pfx>
```

Detailed verified test receipts are logged in [docs/SPIKE_LOG.md](docs/SPIKE_LOG.md); see
[docs/HANDOFF.md](docs/HANDOFF.md) for Session 2 onboarding and next milestones.

## Verified Spike Summary

- **TigerStyle + FTLC `--facts`**: `files=13`, `functions=96`, `assertions=224` (`2.33/fn`); FTLC
  `0.4.24` confirms zero allocations, throws, or syscalls across pure-core engine functions.
- **Bit-exact DST (`256` seeds across FTLC & Clang)**: `arena_peak=276,480 B`,
  `DST_DIGEST=0xdc6878cdec10f047` identical across `ftlc-x64-linux`, `ftlc-x64-windows` (`-O0` and
  `-O3`), and ARM64 Clang `22.1.8` (`-ffp-contract=off`); FTLC `-fsanitize=undefined` (`32` seeds)
  passed; `4/4` fault injections caught.
- **Live Hexagon v81 NPU (`HTP0`, `2048x512`)**: `2.0` to `4.0 bpw` EXL3 `mul1` + `H_128` all
  passed (`NMSE 3.76e-8 .. 4.63e-8` vs FP64 oracle); 1-bit `spoil_mask=1` corruption caught at
  `NMSE 1.33e-5`.
