# `hexlight` Bring-Up & Spike Verification Log

All results below were recorded directly from reproducible tool runs inside `hexlight`.

## 1. TigerStyle Audit (`scripts/check_tigerstyle.py`)

Command:
```powershell
python scripts/check_tigerstyle.py
```
Result:
```text
TIGERSTYLE_PASS files=13 functions=96 assertions=224 avg_per_fn=2.33
```

## 2. Cross-Platform FTLC 0.4.24 & ARM64 Clang DST Receipts

Compilers verified:
- **FTLC `0.4.24` (`x64-linux` CI run `51979936515`)**: `-std=c++23 -O3 -Wall -Wextra -Werror --facts=build/facts.json`
- **FTLC `0.4.24` (`x64-linux` UBSan CI)**: `-std=c++23 -O0 -fsanitize=undefined`
- **FTLC `0.4.24` (`x64-windows` cross-built in CI, executed locally via Windows Prism)**: `-std=c++23 -O3 -Wall -Wextra -Werror --facts=build/facts.json`
- **LLVM Clang `22.1.8` (`aarch64-pc-windows-msvc`)**: `-std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror -Wconversion -fno-exceptions -fno-rtti`

### `--facts` Effect & Allocation Audit (`ftlc 0.4.24`)

Both Linux CI and local Windows FTLC runs pass `python scripts/check_tigerstyle.py --facts build/facts.json`:
every pure-core function emitted under `src/exl3/`, `src/qwen4/`, and `src/sim/` (`exl3_repack_raw_to_htp`,
`exl3_reference_gemv_f64`, `npu_sim_exl3_gemv`, `exl3_build_bit_windows`, `exl3_fwht_128_inplace`,
`exl3_decode_htp_tile_16x16_i8`, `exl3_mul1_decode_f32`) reports `allocates=null`, `may_throw=null`,
and `syscall=null`.

### `Qwen4-35B-A3B` EXL3 Static Memory & VTCM Plans (`context=8192`)

| Preset (`MoE` / `Spine` / `LM Head`) | Total Weights | Active / Token | Peak VTCM | `150 GB/s` Roof |
|---|---:|---:|---:|---:|
| `2.5 bpw` / `4.0 bpw` / `6.0 bpw` | `10.54 GiB` | `1.31 GiB` | `1176 KiB` | `100.9 tok/s` |
| `3.0 bpw` / `4.0 bpw` / `6.0 bpw` | `12.41 GiB` | `1.37 GiB` | `1176 KiB` | `96.8 tok/s` |
| `3.5 bpw` / `5.0 bpw` / `6.0 bpw` | `14.45 GiB` | `1.60 GiB` | `1176 KiB` | `83.8 tok/s` |
| `4.0 bpw` / `5.0 bpw` / `6.0 bpw` | `16.33 GiB` | `1.66 GiB` | `1176 KiB` | `81.0 tok/s` |

Every preset fits cleanly under the `8 MiB` (`8192 KiB`) Hexagon v81 VTCM budget.

### Bit-Exact Cross-Compiler DST Receipt (`256` Seeds & Fault Injection)

All four targets (`ftlc-x64-linux -O3`, `ftlc-x64-windows -O3`, `ftlc-x64-windows -O0`, and
`clang++ arm64 -O2 -ffp-contract=off`) produced the exact same digest:

```text
DST_PASS seeds=256 ops=257 dma_read=7000576B vtcm_peak=134144B arena_peak=276480B DST_DIGEST=0xdc6878cdec10f047
```

FTLC `-O0 -fsanitize=undefined` (`32` seeds) also passed cleanly:

```text
DST_PASS seeds=32 ops=33 dma_read=819712B vtcm_peak=133120B arena_peak=141312B DST_DIGEST=0x9e62aed5e0cf137b
```

Coverage:
- `H_128` self-inverse verification (`NMSE <= 1e-10`).
- Lossless raw `[K/16, N/16, 8*bits2]` <-> HTP `128x64` super-tile repack across all 9 `bits2`
  bitrates (`2.0..8.0 bpw`).
- `256` randomized seeds covering both `SIM_MODE_HVX_FP32` (`NMSE <= 1e-5`) and
  `SIM_MODE_HVX_INT8` (`NMSE <= 5e-4`) against the raw-tile FP64 oracle.
- All 4 injected fault controls verified fail-closed (`FAULT_SPOIL_WEIGHT_BIT`,
  `FAULT_VTCM_OVERFLOW`, `FAULT_UNALIGNED_TILE`, `FAULT_BAD_BITS2`).

## 3. Live Hexagon v81 NPU (`HTP0`) EXL3 `mul1` + `H_128` Silicon Spike

Build & signing command:
```powershell
powershell -ExecutionPolicy Bypass -File scripts/build-htp.ps1 -CertPath <pfx>
```
Verified build outputs:
- `pkg/lib/libhexlight-htp-v81.so` SHA-256 prefix `1F42640C0862ACE2` (`hexagon-clang 19.0.07`,
  `-mcpu=v81 -mv81 -mhvx=v81 -mhmx -Wall -Werror`, SWIV stamped via zero-dep `swiv_stamp.exe`,
  `HTP_SO_HVX_SPILLS=28`, catalog signed & verified via `signtool verify /pa`).
- `pkg/bin/hexlight_htp_spike.exe` SHA-256 prefix `3DE75953C18AA8C9` (native Windows ARM64
  FastRPC HAL loading `libcdsprpc.dll` dynamically via Windows SCM).

Live `HTP0` execution output (under exclusive NPU lock, `ADSP_LIBRARY_PATH=.../pkg/lib;`):
```text
HTP_HW threads=12 hvx=8 hmx=1 vtcm=8388608B
HTP_SPIKE shape=2048x512 bits2=4 bpw=2.0 nmse=4.315609e-08 cycles=2618080 status=PASS
HTP_SPIKE shape=2048x512 bits2=5 bpw=2.5 nmse=4.440100e-08 cycles=2710181 status=PASS
HTP_SPIKE shape=2048x512 bits2=6 bpw=3.0 nmse=4.625740e-08 cycles=2853419 status=PASS
HTP_SPIKE shape=2048x512 bits2=7 bpw=3.5 nmse=3.757630e-08 cycles=2917979 status=PASS
HTP_SPIKE shape=2048x512 bits2=8 bpw=4.0 nmse=4.063881e-08 cycles=3029324 status=PASS
HTP_NEG_CTRL shape=2048x512 bits2=6 spoil_mask=1 nmse=1.326809e-05 status=CAUGHT
SPIKE_EXIT=0
```

Notes:
- Tested at `2048 x 512` (exact `Qwen4-35B-A3B` MoE expert `gate`/`up` projection geometry)
  across `2.0, 2.5, 3.0, 3.5, 4.0 bpw` on live `HTP0` with `NMSE <= 4.63e-8` vs exact FP64 oracle.
- Single-bit weight corruption (`spoil_mask=1` out of `~3.1M` bits) raises `NMSE` by `~287x`
  (`4.63e-8 -> 1.33e-5`), cleanly caught by the exact `1e-5` oracle gate.

## 4. Compiler Speed & Runtime Benchmark: FTLC vs `zig c++` vs `clang++`

Measured on the 4 core C++23 DST translation units (`exl3_codec.cpp`, `qwen4_plan.cpp`,
`npu_sim.cpp`, `dst_main.cpp`) over 5 runs on Snapdragon X2 Elite Extreme Windows 11 ARM64.
All three `-O3` binaries passed cleanly with identical `DST_DIGEST=0xdc6878cdec10f047`:

```powershell
zig c++ -std=c++23 -O3 -ffp-contract=off -Wall -Wextra -Werror -Wconversion `
  -fno-exceptions -fno-rtti `
  src/exl3/exl3_codec.cpp src/qwen4/qwen4_plan.cpp src/sim/npu_sim.cpp src/dst/dst_main.cpp `
  -o build/hexlight_dst_zig.exe
```

| Toolchain & Opt | Host Binary Arch | Cold Build | Warm Median Compile | `-O3` Exe Size | `--seeds 256` Run |
|---|---|---:|---:|---:|---:|
| **`ftlc 0.4.24 -O3`** (`FTLC_NOCACHE=1`) | x64 (Prism) | — | **`38.7 ms`** (`41.7–57.5 ms` unique outputs) | **`61,440 B`** | `145.4 ms` |
| **`ftlc 0.4.24 -O0`** (`FTLC_NOCACHE=1`) | x64 (Prism) | — | **`27.5 ms`** | — | — |
| **`zig c++ 0.17.0 -O3`** (warm CRT cache) | ARM64 native | `17,337.8 ms` (`-O2`) | **`351.3 ms`** | `209,408 B` | **`88.6 ms`** |
| **`zig c++ 0.17.0 -O0`** (warm CRT runs 2–5) | ARM64 native | `17,792 ms` | **`259.0 ms`** | — | — |
| **`clang++ 22.1.8 -O3`** (MSVC link) | ARM64 native | — | `541.6 ms` | `173,056 B` | `96.5 ms` |
| **`clang++ 22.1.8 -O0`** (MSVC link) | ARM64 native | — | `232.5 ms` | — | — |

Observations:
- Even under Windows ARM64 x64 Prism emulation with cache off, `ftlc.exe` compiles ~9.1x faster
  than warm native ARM64 `zig c++` (`38.7 ms` vs `351.3 ms`) and ~14.0x faster than native
  `clang++` (`541.6 ms`), while producing a 3.4x smaller executable (`61 KiB` vs `209 KiB`).
- Native ARM64 `zig c++` (`88.6 ms`) and `clang++` (`96.5 ms`) execute CPU workloads ~1.6x faster
  than Prism-emulated x64 (`145.4 ms`) and link natively against Windows ARM64 `libcdsprpc.dll`.
