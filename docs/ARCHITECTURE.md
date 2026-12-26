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
