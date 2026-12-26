# `hexlight` Architecture (`Qwen4-35B-A3B` on Hexagon v81 NPU)

`hexlight` is a zero-dependency C/C++23 inference engine designed specifically for Qualcomm
Hexagon v81 NPU hardware (Snapdragon X2 Elite Extreme, `X2E94100`), targeting `Qwen4-35B-A3B`
with EXL3 (`mul1` + `H_128`) variable-bitrate weights, built under TigerStyle and verified with
FTLC and Deterministic Simulation Testing (DST).

## 1. Back-of-the-Envelope Hardware & Model Sketch

### Hexagon v81 NPU Resources (`HTP0` on Snapdragon X2 Elite Extreme)
- **Compute**: `8` HVX hardware threads (`128`-byte SIMD vectors = `32 x f32` or `128 x i8`),
  `1` HMX matrix accelerator (for prefill FP16 tiles).
- **Tightly Coupled Memory (`VTCM`)**: `8 MiB` shared fast SRAM on CDSP (`8,388,608` bytes).
- **Decode Regime (`M = 1`)**: Memory-bandwidth bound across LPDDR5X for active weights and state.
  Each routed MoE token reads only `8 / 256` routed experts plus dense attention/GDN/shared MLP
  projections per layer.

### `Qwen4-35B-A3B` Dimensions & Tile Alignment
- **Backbone**: `40` layers (`30` Gated DeltaNet linear attention layers + `10` Qwen Sparse Attention
  full-attention layers, repeating `3 x GDN + 1 x QSA`), `hidden_size = 2048`, `hc_count = 4`
  (4-branch gated residual, `hc_lowrank = 256`), `vocab_size = 248,320`, `rms_norm_eps = 1e-6`.
- **QSA (every 4th layer)**: `16` Q heads, `2` KV heads, `head_dim = 256` (`q_dim = 4096`,
  `kv_dim = 512`, `qkvg_dim = 10,240`), block-sparse indexer (`4` heads x `128` dim, budget `2048`).
- **GDN (remaining 30 layers)**: `16` K heads x `128` (`2048`), `32` V heads x `128` (`4096`),
  `qkvz_dim = 12,288`, conv kernel `4`, `ab_dim = 64`.
- **MoE**: `256` routed experts + `1` shared expert, `top_k = 8` active experts/token,
  `moe_intermediate = 512`, `shared_intermediate = 512`.

**Exact Geometry Alignment**: `hidden (2048)`, `qsa_q (4096)`, `qsa_kv (512)`, `gdn_v (4096)`,
`moe_inter (512)`, `shared_inter (512)`, `hc_lowrank (256)`, and `vocab (248,320 = 1940 x 128 =
3880 x 64)` are all exact multiples of `K = 128` and `N = 64` (except tiny `gdn_ab = 64`, which
fits `N = 64`). Every linear projection packs cleanly into `128 K x 64 N` EXL3 super-tiles with
**zero padding waste**.

### Static Memory & VTCM Budget
Computed deterministically by `qwen4_plan_memory` in `src/qwen4/qwen4_plan.cpp` for mixed-bpw
profiles (`2.5` / `3.0` / `3.5` / `4.0` bpw MoE experts paired with higher-bitrate spine and head):
- Every layer streams double-buffered `128 x 64` super-tiles through VTCM (`<= 64` active tiles +
  activation rotation/output buffers per HVX thread), staying far below the `8 MiB` VTCM ceiling
  while reserving scratch space for HMX dequant tiles during prefill.

## 2. Three-Plane Separation & Compiler Boundary

To honor **FTLC** (`rysana-os/ftlc`), **zero external dependencies**, and live **Windows ARM64
FastRPC** (`libcdsprpc.dll`), `hexlight` cleanly separates three planes:

1. **Plane 1 — Pure Core, Codec, Planner, and DST (`src/core`, `src/exl3`, `src/qwen4`, `src/sim`, `src/dst`, `src/tools`)**:
   - Strictly freestanding C++23 + TigerStyle, compiled with **FTLC `0.4.24`** (`ftlc -std=c++23 -O3
     -Wall -Wextra -Werror --facts=build/facts.json` and `-fsanitize=undefined`) as well as native
     ARM64 LLVM Clang `22.1.8`.
   - FTLC currently ships `x64-linux`, `a64-linux`, `a64-macos`, `wasm*-wasi`, and experimental
     `x64-windows` (POSIX PE, no `<windows.h>` / `dlopen`). GitHub Actions CI runs `ftlc-x64-linux`
     with `--facts` + UBSan on every push and cross-builds `ftlc-x64-windows.exe` per FTLC's docs.

2. **Plane 2 — Hexagon v81 DSP Kernel (`src/htp/`)**:
   - Strict TigerStyle C compiled directly with Qualcomm `qaic.exe` + `hexagon-clang.exe`
     (`19.0.07`, `-mcpu=v81 -mv81 -mhvx=v81 -mhmx -O2 -Wall -Werror -fPIC -shared`), stamped with
     our zero-dependency `swiv_stamp` tool, and catalog-signed via `inf2cat` + `signtool`.

3. **Plane 3 — Thin Native Windows ARM64 FastRPC HAL (`src/hal/`)**:
   - Minimal zero-dependency native ARM64 host spike (`hexlight_htp_spike.exe`) using Windows SCM
     (`qcnspmcdm`) to load ARM64 `libcdsprpc.dll` and invoke `libhexlight-htp-v81.so` on live `HTP0`.

### Dual Host Compiler Strategy: FTLC + `zig c++` (Until Native `a64-windows` FTLC)

Pure-core sources compile cleanly with **both** **FTLC `0.4.24`** (`ftlc`) and native ARM64
**`zig c++ 0.17.0`** / **LLVM `clang++ 22.1.8`**, giving complementary strengths:

- **Why FTLC leads the inner edit-compile-DST loop & static safety gates**:
  FTLC embeds a binary stdlib image (`libimage.bin`), a precompiled runtime memo, and a compact
  closed-world compiler/PE-ELF emitter. Even running as `x64-windows` under Windows 11 ARM64 Prism
  emulation with `FTLC_NOCACHE=1`, `ftlc.exe` builds the DST suite in **`38.7 ms`** (`-O3` median)
  into a **`61,440 B`** executable — **~9.1x faster** to compile than warm `zig c++` (`351.3 ms`)
  and **~14.0x faster** than `clang++` (`541.6 ms`) — while emitting `--facts` JSON proofs that pure
  core functions perform zero allocations, throws, or syscalls.
- **Why `zig c++` / `clang++` complements FTLC on Windows ARM64 today**:
  FTLC `0.4.24` currently ships `x64-linux`, `a64-linux`, `a64-macos`, `wasm*-wasi`, and
  experimental `x64-windows` (no `a64-windows` backend yet, and no Windows DLL `dlopen`).
  Native ARM64 `zig c++` (`88.6 ms` DST run) and `clang++` (`96.5 ms`) outperform emulated x64
  (`145.4 ms`) at CPU runtime by **~1.6x**, require minimal setup (`zig c++` bundles Clang +
  `libc++` + `lld` for Windows/Linux/macOS without MSVC/VS), and provide native ARM64 linking for
  the Plane 3 FastRPC HAL (`libcdsprpc.dll`).
- **Determinism across all three toolchains**: Passing `-ffp-contract=off` to `zig c++` and
  `clang++` yields bit-exact IEEE-754 identity (`DST_DIGEST=0xdc6878cdec10f047`) with `ftlc` at
  both `-O0` and `-O3`. Once `rysana-os/ftlc` adds an `a64-windows` target, host core/DST builds
  can consolidate onto native ARM64 FTLC while keeping Plane 2 on `hexagon-clang`.
