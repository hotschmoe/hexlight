# Session Handoff & Engineering Reference (`hexlight`)

Start a fresh session in this repository (`hexlight`) using this file as the baseline contract,
command reference, and milestone roadmap.

## 1. Verified Baseline State

- **Pure-core C++23 (`src/core/`, `src/exl3/`, `src/qwen4/`, `src/sim/`, `src/dst/`, `src/tools/`)**:
  - Strict TigerStyle enforced (`TIGERSTYLE_PASS files=13 functions=96 assertions=224 avg_per_fn=2.33`):
    `<= 70` lines/fn, `<= 100` cols, static bump `Arena` (`arena_peak=276,480 B`), zero external
    dependencies, zero post-init heap allocation/exceptions/STL/`size_t`.
  - FTLC `0.4.24 --facts` confirms `allocates=null`, `may_throw=null`, `syscall=null` across all
    emitted pure-core functions.
  - Bit-exact `DST_PASS seeds=256 DST_DIGEST=0xdc6878cdec10f047` verified identically across:
    - `ftlc 0.4.24 (x64-linux)` CI `-O3` + UBSan (`-O0 -fsanitize=undefined`)
    - `ftlc 0.4.24 (x64-windows)` local PE (`-O0` & `-O3`, `~38.7 ms` compile, `61 KiB` binary)
    - `zig c++ 0.17.0` native ARM64 (`-O3 -ffp-contract=off`, `351.3 ms` warm compile, `88.6 ms` run)
    - `clang++ 22.1.8` native ARM64 (`-O2/-O3 -ffp-contract=off`, `541.6 ms` compile, `96.5 ms` run)
- **Live Hexagon v81 NPU (`HTP0` on Snapdragon X2 Elite Extreme)**:
  - `libhexlight-htp-v81.so` compiled with `qaic` + `hexagon-clang 19.0.07`, SWIV-stamped with
    zero-dep `swiv_stamp.exe`, catalog-signed (`inf2cat` + `signtool`).
  - `HTP_HW threads=12 hvx=8 hmx=1 vtcm=8388608B`.
  - `2048x512` EXL3 `mul1` + `H_128` at `bits2 in {4,5,6,7,8}` (`2.0..4.0 bpw`):
    `NMSE 3.76e-8 .. 4.63e-8` vs FP64 oracle; `spoil_mask=1` single-bit negative control caught
    (`NMSE=1.326809e-05` > `1e-5` gate).

## 2. Daily Commands & Environment Discipline

```powershell
# 1. Mechanical TigerStyle audit + Clang / FTLC DST build & run (256 seeds + Qwen4 plan)
powershell -ExecutionPolicy Bypass -File scripts/build-dst.ps1

# 2. Alternative zero-MSVC native ARM64 build with zig c++ (once warm: ~351 ms)
zig c++ -std=c++23 -O3 -ffp-contract=off -Wall -Wextra -Werror -Wconversion `
  -fno-exceptions -fno-rtti `
  src/exl3/exl3_codec.cpp src/qwen4/qwen4_plan.cpp src/sim/npu_sim.cpp src/dst/dst_main.cpp `
  -o build/hexlight_dst_zig.exe
.\build\hexlight_dst_zig.exe --seeds 256 --qwen4-plan

# 3. Fetch latest CI cross-built ftlc.exe (x64-windows) into gitignored tools/bin/
New-Item -ItemType Directory -Force -Path tools\bin | Out-Null
$runId = gh run list --repo hotschmoe/hexlight --workflow ci --status success --limit 1 --json databaseId --jq '.[0].databaseId'
gh run download $runId --repo hotschmoe/hexlight -n ftlc-x64-windows -D tools\bin

# 4. Build & sign Hexagon v81 DSP .so + native ARM64 FastRPC spike
#    Set $env:HEXLIGHT_SIGN_CERT to your local test-signing .pfx path first.
powershell -ExecutionPolicy Bypass -File scripts/build-htp.ps1 -CertPath $env:HEXLIGHT_SIGN_CERT
```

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
- **External Specs & Toolchains**:
  - TigerBeetle TigerStyle: `https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md`
  - FTLC Compiler (`0.4.24`): `https://github.com/rysana-os/ftlc` (`docs/command-line.md`, `docs/build.md`, `docs/targets/`)
  - EXL3 Reference & `Qwen4-35B-A3B`: `turboderp-org/exllamav3` (`mul1` codebook, `H_128`, `Qwen4-35B-A3B-exl3`)
  - Zig Compiler (`0.17.0` `zig c++`): bundled Clang/LLVM/LLD/libc++ for native ARM64 Windows & cross builds
  - Qualcomm Hexagon SDK `6.6.0.0` + `HEXAGON_Tools 19.0.07` (`qaic`, `hexagon-clang` v81 HVX/HMX, `HAP_compute_res`, FastRPC)

## 4. Next Engineering Milestones

1. **Zero-Dependency `safetensors` Header Parser & Streaming Repacker**:
   - Mmap real `Qwen4-35B-A3B-exl3` shards, validate exact `trellis` / `suh` / `svh` shapes and
     `bits2`, and pack into `128x64` HTP super-tiles offline or during static model load.
2. **Persistent CDSP Worker Queue & Zero-Copy Buffer Management**:
   - Replace per-call FastRPC sequence copies with `dspqueue` packet submission,
     `HAP_MEM_FLAGS_EXTENDED_MAP` shared mappings, and an 8-thread QuRT HVX work queue.
3. **Production HVX INT8 & HMX FP16 Super-Tile Kernels**:
   - Implement DMA double-buffered `(bsum - 509) >> 2` INT8 HVX decode (`Q6_Vw_vrmpyacc_VwVbVb`)
     and HMX `32x32` FP16 prefill dequantization inside the `8 MiB` VTCM scratchpad budget,
     verifying packet counts and zero stack spills via `hexagon-llvm-objdump`.
4. **`Qwen4-35B-A3B` Operator Graph & Runtime**:
   - Implement Gated DeltaNet (`30` layers), Qwen Sparse Attention (`10` layers + block-sparse
     indexer), 4-branch gated residuals, top-8 MoE router Dispatch, PLE embedding lookup, and MTP
     drafting — each gated by DST seeds, FP64/BF16 reference comparison, and fault controls.
