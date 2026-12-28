# `hexlight` Bring-Up & Spike Verification Log

All results below were recorded directly from reproducible tool runs inside `hexlight`.

## 1. TigerStyle Audit (`scripts/check_tigerstyle.py`)

Command:
```powershell
python scripts/check_tigerstyle.py
```
Result:
```text
TIGERSTYLE_PASS files=21 functions=250 assertions=506 avg_per_fn=2.02
```

## 2. Cross-Platform FTLC 0.4.24 & ARM64 Clang DST Receipts

Compilers verified:
- **FTLC `0.4.24` (`x64-linux` CI run `51979936515`)**: `-std=c++23 -O3 -Wall -Wextra -Werror --facts=build/facts.json`
- **FTLC `0.4.24` (`x64-linux` UBSan CI)**: `-std=c++23 -O0 -fsanitize=undefined`
- **FTLC `0.4.24` (`x64-windows` cross-built in CI, executed locally via Windows Prism)**: `-std=c++23 -O3 -Wall -Wextra -Werror --facts=build/facts.json`
- **LLVM Clang `22.1.8` (`aarch64-pc-windows-msvc`)**: `-std=c++23 -O2 -ffp-contract=off -Wall -Wextra -Werror -Wconversion -fno-exceptions -fno-rtti`

### `--facts` Effect & Allocation Audit (`ftlc 0.4.24`)

Both Linux CI and local Windows FTLC runs pass `python scripts/check_tigerstyle.py --facts build/facts.json`:
every pure-core function emitted under `src/exl3/`, `src/qwen4/`, `src/sim/`, and `src/safetensors/`
(`exl3_repack_raw_to_htp`, `exl3_repack_supertile_bytes`, `exl3_reference_gemv_f64`,
`npu_sim_exl3_gemv`, `sim_buf_map`, `sim_queue_submit`, `sim_queue_pump`, `sim_exec_gemv_slot`,
`sim_validate_gemv_slot`, `exl3_build_bit_windows`, `exl3_fwht_128_inplace`,
`exl3_decode_htp_tile_16x16_i8`, `exl3_mul1_decode_f32`, `st_parse_header_json`,
`st_skip_json_value`, `exl3_shard_discover`, `hlx_pack_buffer`, `hlx_validate_buffer`,
`hlx_load_scales_f32`) reports `allocates=null`, `may_throw=null`, and `syscall=null`
(`17` emitted `src/safetensors/` functions and `5` emitted `src/sim/htp_queue_sim.cpp` functions,
`0` violations).

### `Qwen4-35B-A3B` EXL3 Static Memory & VTCM Plans (`context=8192`)

| Preset (`MoE` / `Spine` / `LM Head`) | Total Weights | Active / Token | Peak VTCM | `150 GB/s` Roof |
|---|---:|---:|---:|---:|
| `2.5 bpw` / `4.0 bpw` / `6.0 bpw` | `10.54 GiB` | `1.31 GiB` | `1176 KiB` | `100.9 tok/s` |
| `3.0 bpw` / `4.0 bpw` / `6.0 bpw` | `12.41 GiB` | `1.37 GiB` | `1176 KiB` | `96.8 tok/s` |
| `3.5 bpw` / `5.0 bpw` / `6.0 bpw` | `14.45 GiB` | `1.60 GiB` | `1176 KiB` | `83.8 tok/s` |
| `4.0 bpw` / `5.0 bpw` / `6.0 bpw` | `16.33 GiB` | `1.66 GiB` | `1176 KiB` | `81.0 tok/s` |

Every preset fits cleanly under the `8 MiB` (`8192 KiB`) Hexagon v81 VTCM budget.

### Bit-Exact Cross-Compiler DST Receipt (`256` Seeds & Fault Injection)

All four local targets (`clang++ arm64 -O2 -ffp-contract=off`, `zig c++ arm64 -O3 -ffp-contract=off`,
`ftlc-x64-windows -O3`, and `ftlc-x64-windows -O0`) produced the exact same digest:

```text
DST_PASS seeds=256 ops=289 dma_read=7377408B vtcm_peak=134144B arena_peak=2171904B DST_DIGEST=0xe43ba8bbebbb2e8a
```

Earlier baseline receipts (`DST_DIGEST=0xdc6878cdec10f047` at baseline,
`DST_DIGEST=0xc1789e8b23e07715` after Milestone 1, plus FTLC `-O0 -fsanitize=undefined` `32` seeds
`DST_DIGEST=0x9e62aed5e0cf137b`) also passed prior to adding Milestone 2 queue tests.

Coverage:
- `H_128` self-inverse verification (`NMSE <= 1e-10`).
- Lossless raw `[K/16, N/16, 8*bits2]` <-> HTP `128x64` super-tile repack across all 9 `bits2`
  bitrates (`2.0..8.0 bpw`).
- `256` randomized seeds covering both `SIM_MODE_HVX_FP32` (`NMSE <= 1e-5`) and
  `SIM_MODE_HVX_INT8` (`NMSE <= 5e-4`) against the raw-tile FP64 oracle.
- Synthetic `safetensors` + `.hlx` positive suite: empty `{}` shard, plus 9-layer multi-bitrate
  shard (`bits2 in {4,5,6,7,8,10,12,14,16}`, `rank=3` and `rank=4` `E=2` experts, `F16`/`BF16`/`F32`
  scales, escaped `"__metadata__"`, trailing alignment spaces, interleaved non-EXL3 tensors) verified
  end-to-end against `exl3_reference_gemv_f64` (`FP32` & `INT8` HVX sim).
- Persistent queue + zero-copy buffer simulator suite (`src/sim/htp_queue_sim.cpp`): `extended_map`
  (`dsp_va >= 0x100000000`), `HTP_OP_PING` / `HTP_OP_EXL3_GEMV` / `HTP_OP_SHUTDOWN`, bit-exact
  output invariance across `worker_count in {1,2,4,8}`, 6-packet pipelined batch across
  `F16`/`BF16`/`F32` scales and `FP32`/`INT8` modes, and in-flight unmap rejection.
- All 4 NPU simulator fault controls + 12 `safetensors`/EXL3/`.hlx` negative controls + 7 queue
  negative controls (`STATUS_FORMAT_ERROR`, `STATUS_INVALID_ARG`, `STATUS_QUEUE_FULL`,
  `STATUS_QUEUE_EMPTY`, `STATUS_INVALID_BITS2`, `STATUS_ALIGNMENT_ERROR`, `spoil_mask=1`) verified
  fail-closed.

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

## 5. Milestone 1: `safetensors` Parser, `.hlx` Container & Streaming `hexlight_repack`

Verified on a `748,740 B` synthetic `Qwen4-35B-A3B`-geometry EXL3 `.safetensors` shard (`2048x512`
`bits2=5` & `bits2=6` layers + `E=2` `128x64` `bits2=7` `BF16` layer + dense `F32` norm):

```text
REPACK_INSPECT tensors=13 exl3_layers=3 non_exl3=1 raw_bytes=728064 htp_bytes=728064 scale_bytes=11008
REPACK_BITRATES bits2_4=0 bits2_5=1 bits2_6=1 bits2_7=1 bits2_8=0 bits2_10=0 bits2_12=0 bits2_14=0 bits2_16=0
REPACK_PACK layers=3 total_bytes=739584 digest=0x208378d18c8488e1 status=PASS
REPACK_VERIFY layers=3 total_bytes=739584 digest=0x208378d18c8488e1 status=PASS
REPACK_SPOT_CHECK layer=0 shape=2048x512 bits2=5 nmse=7.822766e-13 status=PASS
```

Cross-tool & fault checks:
- Win32 `MapViewOfFile` (`hexlight_repack_clang.exe`) and portable FTLC (`hexlight_repack_ftlc.exe`)
  produced bit-for-bit identical `739,584 B` `.hlx` outputs (`digest=0x208378d18c8488e1`).
- Flipping 1 bit in the `.hlx` payload triggered `REPACK_ERR stage=verify_hlx status=13`
  (`STATUS_CHECKSUM_MISMATCH`, exit `1`) on both tools.

## 6. Milestone 2: Persistent `dspqueue`, 8-Thread QuRT HVX Pool & Zero-Copy HAL Build

- `scripts/build-htp.ps1` compiled `src/htp/hexlight_htp_v81.c`, `src/htp/hexlight_htp_queue.c`,
  and QAIC-generated `hexlight_htp_skel.c` (`hexagon-clang 19.0.07 -mcpu=v81 -mv81 -mhvx=v81 -mhmx
  -Wall -Werror`), SWIV-stamped `pkg/lib/libhexlight-htp-v81.so` (`HTP_SO_HVX_SPILLS=22`), and linked
  `pkg/bin/hexlight_htp_spike.exe` (`HTP_BUILD_OK so=C4487C41037B18B8 spike=52F607A35CC5E0CA`).
- Static ELF symbol inspection (`hexagon-llvm-objdump -T`) confirmed exports
  `hexlight_htp_queue_start`, `hexlight_htp_queue_stop`, `hexlight_htp_map_fd_extended`, and
  `hexlight_htp_unmap_fd_extended` alongside `dspqueue_*`, `HAP_mem_request`, and `qurt_*` imports.
- Live `HTP0` execution of the new `.so` requires catalog signing with `-CertPath $env:HEXLIGHT_SIGN_CERT`
  or `-CertSubject $env:HEXLIGHT_SIGN_SUBJECT`.

## 7. Milestone 3 — Production HVX INT8, HMX FP16 Super-Tile Kernels, VTCM + UDMA, & Live `HTP0` Verification

### TigerStyle, FTLC `--facts`, & 4-Compiler Cross-Verification

Commands:
```powershell
powershell -ExecutionPolicy Bypass -File scripts/build-dst.ps1
python scripts/check_tigerstyle.py --facts build/facts.json
```
Results:
- TigerStyle + FTLC `--facts` audit:
  ```text
  TIGERSTYLE_PASS files=23 functions=313 assertions=639 avg_per_fn=2.04
  ```
  (`0` violations across `allocates=null`, `may_throw=null`, `syscall=null`).
- Identical bit-exact DST digest across all 4 compiler configurations (`clang++ 22.1.8 -O2 -ffp-contract=off`,
  `zig c++ 0.17.0 -O3 -ffp-contract=off`, `ftlc 0.4.24 -O3 --facts`, `ftlc 0.4.24 -O0 FTLC_NOCACHE=1`):
  ```text
  DST_PASS seeds=256 ops=302 dma_read=7552512B vtcm_peak=262144B arena_peak=2171904B DST_DIGEST=0xc9b409b0df57adc9
  ```

### Hexagon v81 Build, `hexagon-llvm-objdump`, Catalog Signing, & `hexagon-sim -mv81na_2`

Build command:
```powershell
powershell -ExecutionPolicy Bypass -File scripts/build-htp.ps1 -CertSubject <subject>
```
Receipts (`pkg/lib/libhexlight-htp-v81.so` SHA-256 prefix `6BCE30A87121B588`,
`pkg/bin/hexlight_htp_spike.exe` SHA-256 prefix `EFB857758B04D5ED`, `SIGNED_CAT_VERIFIED=1`):
- Hard gate **`HTP_SO_HVX_SPILLS=0`** (`0` stack spills across all HVX vector registers in the `.so`).
- Per-kernel `hexagon-llvm-objdump` counts:

| Kernel / Function | `pkts` | `vrmpy` | `hf_cvt` | `vshuff` | `dm` | `spills` |
|---|---:|---:|---:|---:|---:|---:|
| `htp_eval_supertile_f32_hvx` | `33` | `1` | `0` | `0` | `0` | `0` |
| `htp_eval_supertile_i8_hvx` | `70` | `5` | `0` | `3` | `0` | `0` |
| `htp_dequant_supertile_hmx_fp16_hvx` | `131` | `2` | `1` | `18` | `0` | `0` |
| `htp_prefill_accum_hmx_tiles_hvx` | `79` | `0` | `1` | `0` | `0` | `0` |
| `htp_run_sn_range_gemv_mode` | `219` | `0` | `0` | `0` | `4` | `0` |
| `htp_run_sn_range_dequant_fp16_hvx` | `100` | `0` | `0` | `0` | `4` | `0` |
| `htp_run_sn_range_prefill_fp16_hvx` | `93` | `0` | `0` | `0` | `4` | `0` |
| `htp_zero_acc_vecs` | `6` | `0` | `0` | `0` | `0` | `0` |

- Cycle-accurate Hexagon v81 simulator (`hexagon-sim.exe -mv81na_2 --timing -r`):
  ```text
  V81_SIM_FP32 bits2=5 udma=0 nmse=6.328032e-08 pcycles=59828 status=PASS
  V81_SIM_INT8_VRMPY bits2=5 udma=0 nmse=9.843362e-05 spoil=7.673053e-04 pcycles=37888 status=PASS
  V81_SIM_FP32 bits2=6 udma=0 nmse=4.929674e-08 pcycles=58462 status=PASS
  V81_SIM_INT8_VRMPY bits2=6 udma=0 nmse=8.960850e-05 spoil=1.169336e-03 pcycles=38045 status=PASS
  V81_SIM_HMX_DEQUANT bits2=6 elems=32768 max_ulp=0 nmse=0.000000e+00 pcycles=38412 status=PASS
  V81_SIM_HMX_PREFILL m=32 bits2=6 nmse=4.446462e-07 pcycles=1519563 status=PASS
  V81_SIM_UDMA bits2=6 nmse_f32=4.929674e-08 nmse_i8=8.960850e-05 pcycles_f32=59715 pcycles_i8=38931 status=PASS
  V81_SIM_SUMMARY status=PASS
  Total: Insns=16337070 Pcycles=16542249
  ```

### Live `HTP0` Silicon Verification (Default UDMA & `--no-udma`, Collected on Battery Power)

Note: Both live `HTP0` runs below were recorded while the host laptop was operating **on battery power**
(cycle/wall timings reflect battery power-state DVFS rather than AC power).

Default User DMA (`dmstart`/`dmwait` + `dccleana` + `syncht`, `hexlight_htp_spike.exe`, `SPIKE_UDMA_EXIT=0`):
```text
HTP_HW threads=12 hvx=8 hmx=1 vtcm=8388608B domain=3
HTP_LEGACY_SPIKE shape=2048x512 bits2=6 rc=0x00000000 nmse=4.624798e-08 cycles=9916319 status=PASS
HAL_QUEUE_OPEN domain=3 aw=8 qid=0x328800000000
HTP_QUEUE_PING workers=8 vtcm=1024KiB udma=1 ext_va_probe=0x0000000100000000 status=PASS
HTP_QUEUE_GEMV shape=2048x512 bits2=4 mode=FP32 scale=F32 w=8 vtcm=1024KiB rr=0x0 st=0x0 nmse=4.314743e-08 cycles=2735263 wall=1887us status=PASS
HTP_QUEUE_GEMV shape=2048x512 bits2=5 mode=FP32 scale=F32 w=8 vtcm=1024KiB rr=0x0 st=0x0 nmse=4.440184e-08 cycles=2673565 wall=1793us status=PASS
HTP_QUEUE_GEMV shape=2048x512 bits2=6 mode=FP32 scale=F32 w=8 vtcm=1024KiB rr=0x0 st=0x0 nmse=4.624798e-08 cycles=2680004 wall=1818us status=PASS
HTP_QUEUE_GEMV shape=2048x512 bits2=7 mode=FP32 scale=F32 w=8 vtcm=1024KiB rr=0x0 st=0x0 nmse=3.757940e-08 cycles=2690440 wall=1829us status=PASS
HTP_QUEUE_GEMV shape=2048x512 bits2=8 mode=FP32 scale=F32 w=8 vtcm=1024KiB rr=0x0 st=0x0 nmse=4.062936e-08 cycles=2666587 wall=1813us status=PASS
HTP_EXT_MAP_PROBE mmap_rc=14 htp_rc=0x14 va=0x0000000000000000
HTP_QUEUE_GEMV shape=2048x512 bits2=6 mode=FP32 scale=F16 w=8 vtcm=1024KiB rr=0x0 st=0x0 nmse=4.625241e-08 cycles=2686595 wall=1803us status=PASS
HTP_QUEUE_GEMV shape=2048x512 bits2=5 mode=INT8_VRMPY scale=F32 w=8 vtcm=1024KiB rr=0x0 st=0x0 nmse=7.441049e-05 cycles=2796477 wall=1869us status=PASS
HTP_QUEUE_GEMV shape=2048x512 bits2=6 mode=INT8_VRMPY scale=F32 w=8 vtcm=1024KiB rr=0x0 st=0x0 nmse=7.746499e-05 cycles=2794074 wall=1871us status=PASS
HTP_QUEUE_DEQUANT_FP16 shape=2048x512 bits2=6 max_ulp=0 nmse=0.000000e+00 rr=0x0 st=0x0 cycles=1023975 vtcm=1024KiB status=PASS
HTP_QUEUE_PREFILL_FP16 m=32 shape=2048x512 bits2=6 rr=0x0 st=0x0 nmse=4.793995e-07 cycles=64267140 vtcm=1024KiB status=PASS
HTP_QUEUE_BATCH count=4 status=PASS
HTP_QUEUE_NEG shape=2048x512 bits2=6 mode=FP32 scale=F32 w=8 vtcm=1024KiB rr=0x0 st=0x0 nmse=1.326820e-05 cycles=2652134 wall=1796us status=CAUGHT
HTP_QUEUE_STOP packets=17 total_cycles=100445925 status=PASS
```

HVX-copy baseline (`hexlight_htp_spike.exe --no-udma`, `SPIKE_NO_UDMA_EXIT=0`):
```text
HTP_QUEUE_PING workers=8 vtcm=1024KiB udma=0 ext_va_probe=0x0000000100000000 status=PASS
HTP_QUEUE_GEMV shape=2048x512 bits2=5 mode=INT8_VRMPY scale=F32 w=8 vtcm=1024KiB rr=0x0 st=0x0 nmse=7.441049e-05 cycles=2747529 wall=1828us status=PASS
HTP_QUEUE_GEMV shape=2048x512 bits2=6 mode=INT8_VRMPY scale=F32 w=8 vtcm=1024KiB rr=0x0 st=0x0 nmse=7.746499e-05 cycles=2839239 wall=1902us status=PASS
HTP_QUEUE_DEQUANT_FP16 shape=2048x512 bits2=6 max_ulp=0 nmse=0.000000e+00 rr=0x0 st=0x0 cycles=998753 vtcm=1024KiB status=PASS
HTP_QUEUE_PREFILL_FP16 m=32 shape=2048x512 bits2=6 rr=0x0 st=0x0 nmse=4.793995e-07 cycles=64841690 vtcm=1024KiB status=PASS
HTP_QUEUE_BATCH count=4 status=PASS
HTP_QUEUE_NEG shape=2048x512 bits2=6 mode=FP32 scale=F32 w=8 vtcm=1024KiB rr=0x0 st=0x0 nmse=1.326820e-05 cycles=2642289 wall=1808us status=CAUGHT
HTP_QUEUE_STOP packets=17 total_cycles=100764227 status=PASS
```

## 8. Open Toolchain & Transport Study (Options A, B, C, D + Qualcomm Baseline)

Full analysis & engineering lessons live in [TOOLCHAIN_STUDY.md](TOOLCHAIN_STUDY.md). Key empirical
receipts below were all collected under strict TigerStyle (`TIGERSTYLE_PASS files=26 functions=357
assertions=724 avg_per_fn=2.03`, `DST_DIGEST=0xc9b409b0df57adc9`), with zero Qualcomm SDK headers
and zero `qaic` codegen across all builds; all live `HTP0` runs below occurred **on battery power**.

### Option A — 100% Zero-Qualcomm-SDK Zig LLVM `22.1.8` (`-Toolchain zig -BuildLinux -SkipSim`)

Build receipts:
- `HTP_SO_BYTES=53700 TOOLCHAIN=zig`, `ZIG_ASM_HVX_SPILLS=0`, `HTP_SO_HVX_SPILLS=0`, `SIGNED_CAT_VERIFIED=1`.
- `HTP_BUILD_OK toolchain=zig so=D29A93698C322374 spike=5FC3D1FB6F32AC7F`.
- Option C Linux ARM64 cross-build: `LINUX_ELF64_VERIFIED type=2 machine=183`, `LINUX_ARM64_BUILD_OK bytes=217352 sha=5641A7B68A0E4AD2`.

Live `HTP0` results:
- **Default `dspqueue` UDMA (`ZIG_UDMA_EXIT=0`, `17` packets)**:
  `HTP_LEGACY_SPIKE cycles=8437608`, `GEMV bits2=4..8` `2414529..2572959` cycles (`1669..1870us`),
  `F16 scale` `2496383` cycles (`1721us`), `INT8_VRMPY bits2=5,6` `2659215` / `2566898` cycles,
  `DEQUANT_FP16 max_ulp=0 nmse=0.000000e+00 cycles=879854`, `PREFILL_FP16 m=32 nmse=4.794223e-07 cycles=66049203`,
  `HTP_QUEUE_BATCH count=4 status=PASS`, `HTP_QUEUE_NEG status=CAUGHT`, `total_cycles=99514886`.
- **`--no-udma` (`ZIG_NO_UDMA_EXIT=0`, `17` packets)**:
  `total_cycles=100006164`, `DEQUANT_FP16 max_ulp=0 cycles=975445`, `PREFILL_FP16 nmse=4.794223e-07 cycles=65636812`.
- **Zero-`dspqueue` Shared-Memory Ring `--ring` (`ZIG_RING_EXIT=0`, `11` packets)**:
  `HTP_RING_PING workers=8 vtcm=1024KiB status=PASS`, `GEMV` `2415011..2553961` cycles (`1527..1612us`),
  `HTP_RING_DEQUANT_FP16 max_ulp=0 cycles=920244`, `HTP_RING_PREFILL_FP16 m=32 nmse=4.794223e-07 cycles=920244`,
  `HTP_RING_STOP packets=11 total_cycles=84254402 rpc_rc=0x0 status=PASS`.

### Option B — Windows ARM64 Unsigned `.so` Without `.cat` Empirical Proof

Command (`build/opt_b_nocat` containing only valid `SWIV`-stamped `libhexlight-htp-v81.so`, no `.cat`/`.inf`):
```text
HAL_ERR hexlight_htp_open failed err=0x80000406
OPT_B_EXIT=1
```

### Option D — Hybrid (`-Toolchain hybrid`)

- Build: `HTP_SO_BYTES=33232 TOOLCHAIN=hybrid`, `HTP_SO_HVX_SPILLS=0`, `SIGNED_CAT_VERIFIED=1`.
- Live `HTP0`:
  - `HYBRID_UDMA_EXIT=0` (`17` packets, `total_cycles=100280031`, `DEQUANT` `1027608`, `PREFILL` `64039705`).
  - `HYBRID_RING_EXIT=0` (`11` packets, `total_cycles=85180056`, `GEMV` `1661..1824us`, `PREFILL` `65107181`).

### Qualcomm Baseline (`-Toolchain qualcomm` on Clean-Room Zero-`qaic` ABI + `hexagon-sim`)

- Build: `HTP_SO_BYTES=32832 TOOLCHAIN=qualcomm`, `HTP_SO_HVX_SPILLS=0`, `SIGNED_CAT_VERIFIED=1`.
- `hexagon-sim -mv81na_2 --timing`: `V81_SIM_SUMMARY status=PASS` (`Insns=16329145 Pcycles=16509255`,
  `V81_SIM_HMX_DEQUANT max_ulp=0 pcycles=34614`, `V81_SIM_UDMA status=PASS`).
- Live `HTP0`:
  - `QCOM_UDMA_EXIT=0` (`17` packets, `total_cycles=99893465`, `DEQUANT` `1003634`, `PREFILL` `64205802`).
  - `QCOM_RING_EXIT=0` (`11` packets, `total_cycles=84886518`, `GEMV` `1638..1861us`, `PREFILL` `64747613`).

## 9. Snapdragon X2 Elite (`X2E94100`) & Hexagon v81 Hardware Quirks Spike (`hexlight_hw_probe`)

> Testbed: **Zenbook A16 `UX3607OA`**, **`X2E94100`** (`18` Oryon cores, **`48 GiB` LPDDR5X-9523 = `228.5 GB/s`** theoretical), **`Hexagon v81` `HTP0`**, running **on battery power (`BatteryStatus=1`)**. Zero-SDK `zig 22.1.8` build (`HTP_SO_BYTES=67432`, `ZIG_ASM_HVX_SPILLS=0`, `HTP_SO_HVX_SPILLS=0`, `SIGNED_CAT_VERIFIED=1`, `LINUX_ARM64_BUILD_OK bytes=219880 sha=6C37BD4A7043AD5F`).

- **Live `hexlight_hw_probe.exe`** (`HW_PROBE_EXIT=0`):
  - **Clocks & Power**: `DEFAULT` booted at `1593.6 MHz`; fixing `HAP_power_set_DCVS_v3` `latency=100` (`> 1` required — `latency=1` rejected with `0x8000040E`) + protected bus corners unlocked **`PEAK = 2112.0 MHz`** (`rc_dcvs=0`, `rc_prot=0`, `rc_ddr=0`) even on battery.
  - **Capabilities & VTCM**: `8 x 128B HVX` (`0x8`), `8 MiB` single-page VTCM (`1 x 8192K`, `pg0=1x8192K`), `EXTENDED_MAP=1`, `DSPQUEUE=1`, `l2lock=-1` (unsupported); `compute_res_vtcm_page_t` fixed from `64 B` to `72 B` (Hexagon short-enum ELF ABI).
  - **Memory Islands (`GB/s`)**: CPU `18th` peaks at **`743.41 GB/s`** (`1 MiB`), DDR `143.8..212.4 GB/s`; `RPC_CACHED` `207.4/150.4` vs `RPC_UNCACHED_WR = 12.97 GB/s`. VTCM scales linearly `1->8th` to **`1068.01 GB/s`** (`4096 B` stride collapses `7.6x` to `139.84 GB/s`). CDSP L2 is **`1 MiB`** (HVX drops `483.78 -> 55.34 GB/s` at `2 MiB`).
  - **UDMA & Transfer Cliffs (`GB/s`)**: `8th` coherent UDMA caps at **`34.00 GB/s`**; `srcbypass=1` hits **`151.83 GB/s`** (`128 KiB`), **`154.75 GB/s`** (`2D w=4096 h=16`), and **`134.8..153.1 GB/s`** with `chain=8` on `2560..4096 B` tiles (`3..4x` over unchained); `128 B` bypass misalignment drops `-16.6%` (`141.92 -> 118.34`).
  - **Addressing & Zero-Copy**: `FASTRPC_MAP_FD` and `FASTRPC_MAP_FD_DELAYED` hit **`3584 MiB` (`7 x 512 MiB`)** session ceiling (`0x200`); `HAP_mmap2`/`HAP_munmap2` reused `va=0xda400000` in **`12.7..14.5 us`** (`7/7` checksum verified); `2 MiB` HSV39 `EXTENDED_MAP` succeeded (`va=0x100000000`, `rc=0`); `VirtualAlloc` `IMPORT_BUFFER | READ_ONLY` returned `head=0x0` (`gb_s=0.00`).
- **Post-fix Spike Regressions** (`--ring` `&ring->resp` flush-order fix):
  - `SPIKE_UDMA_EXIT=0`: `17/17` packets (`total_cycles=99290701`, `PREFILL_FP16=65954078`).
  - `SPIKE_RING_EXIT=0`: `11/11` packets (`total_cycles=84562213`, **`HTP_RING_PREFILL_FP16 cycles=65838742 status=PASS`**).
- Full tables & Milestone 4 rules: [HARDWARE_QUIRKS.md](HARDWARE_QUIRKS.md).

## 10. NPU-Only `Qwen4` Operator Graph & OpenAI HTTP Inference Server (`hexlight_server`)

> Testbed: **`X2E94100`**, **`48 GiB` LPDDR5X-9523**, **`Hexagon v81` `HTP0`**, **on battery power (`BatteryStatus=1`)**. Zero-SDK `zig 22.1.8` build (`HTP_SO_BYTES=113052`, `ZIG_ASM_HVX_SPILLS=0`, `HTP_SO_HVX_SPILLS=0`, `SIGNED_CAT_VERIFIED=1`, `LINUX_ARM64_BUILD_OK bytes=221760 sha=ACA75311769C9B00`).

- **DST & FTLC `--facts` (`scripts/build-dst.ps1`)**:
  - `TIGERSTYLE_PASS files=36 functions=545 assertions=1091 avg_per_fn=2.00`.
  - Bit-exact `DST_PASS seeds=256 ops=302 vtcm_peak=262144B arena_peak=2731904B DST_DIGEST=0x969364a0dff547eb` across both Native ARM64 Clang and **FTLC `0.4.24` `--facts`** (including `qwen4_graph`, `http_proto`, `tokenizer`, and negative controls).
- **Live `HTP0` Self-Test (`hexlight_server.exe --self-test`, `SERVER_SELFTEST_EXIT=0`)**:
  - **NPU vs Pure-Core Golden Oracle (`4` layers = `3` GDN + `1` QSA, `2112 MHz`, `8192 KiB` VTCM, `srcbypass=1` `chain=8` UDMA, `pos=0..3`)**:
    - `pos=0`: `tok=204 ref=204 nmse=5.869926e-08 cyc=13417388`
    - `pos=1`: `tok=49 ref=49 nmse=5.599785e-08 cyc=12825639`
    - `pos=2`: `tok=182 ref=182 nmse=4.777912e-08 cyc=12705352`
    - `pos=3`: `tok=38 ref=38 nmse=5.197332e-08 cyc=12618908`
    - `SERVER_NPU_VERIFY status=PASS` (`4/4` exact token match, `~5e-8` NMSE).
  - **Winsock2 HTTP/JSON/SSE Loopback (`127.0.0.1`, zero CPU tensor math)**:
    - Verified `GET /health`, `GET /v1/models`, `POST /v1/completions`, and `POST /v1/chat/completions` (`"stream":true` SSE `data: [DONE]`): `SERVER_HTTP_TEST status=PASS`, `SERVER_SELF_TEST status=PASS`.
- **Live `HTP0` Full-Geometry Benchmark (`hexlight_server.exe --bench`, `SERVER_BENCH_EXIT=0`)**:
  - `4` layers (`3` GDN + `1` QSA, `hidden=2048`, `gdn_qkvz=12288`, `qsa_q=4096`, `top_k=8`, `3.0 bpw` EXL3, `slab_mib=162.0`):
    - **`clk=2112MHz vtcm=8192KiB step_ms=240.62`** (`cyc=508149431`: `attn=211866328`, `moe=284813628`, `lmh=11466298`, extrapolated 40-layer scalar-postproc baseline `est_qwen4_40l_tok_s=0.37`).
    - Next optimization target identified empirically: vectorize GDN/QSA recurrence, RMSNorm, `SiLU`, FWHT-128, and `router_w`/`gdn_ab` in HVX and switch EXL3 `lm_head`/experts to `HTP_INFER_FLAG_INT8` `vrmpy`.
- **Regression Suite**: `SPIKE_UDMA_EXIT=0`, `SPIKE_RING_EXIT=0`, `HW_PROBE_EXIT=0`.

## 11. Sprints 2–4.5: HVX Full-Graph Vectorization, INT8 `vrmpy`, Multi-Slab Delayed Mapping, & V81 Quirk Fixes

> Testbed & Power Note: All live `HTP0` results below were measured on **Zenbook A16 (`UX3607OA`)**, **`X2E94100`**, **`48 GiB` LPDDR5X-9523**, **`Hexagon v81` `HTP0` (`2112 MHz`, `8192 KiB` VTCM)**, **on battery power (`BatteryStatus=1`)**. Zero Qualcomm SDK headers and zero `qaic`.

### Milestone Progression on Live `HTP0` (`hexlight_server.exe --bench`, 4-Layer `Qwen4-35B-A3B` Geometry, Battery Power)

| Stage | Key Changes | `SERVER_BENCH_4L` (`FP32`) | `SERVER_BENCH_4L_INT8` | `SERVER_BENCH_4L_MIXED` (`167.8 MiB`) |
|---|---|---:|---:|---:|
| **Sprint 1** (Baseline) | Scalar GDN/QSA/RMSNorm/FWHT postproc | `240.62 ms` (`0.37 tok/s`) | — | — |
| **Sprint 3** (`HTP_SO=132248 B`) | Pure-HVX GDN/QSA/RMSNorm/SiLU/FWHT/Router, multi-slab `FASTRPC_MAP_FD_DELAYED`, `.hlx` overlay, Linux ELF server | `4.09 ms` (`20.52 tok/s`) | `10.38 ms` (`8.19 tok/s`) | `4.16 ms` (`20.06 tok/s`) |
| **Sprint 4** (Pre-canonical `Vsf` fix) | Atomic spin dispatch (`job_gen`), UDMA `dstate=0` reset (`w[1] = cfg_word`), cross-`sn` UDMA overlap, hoisted `v_bias_sum` | **`3.40 ms` (`24.43 tok/s`)** | `7.45 ms` (`11.41 tok/s`, `INT8` verify failed prior to `Vsf` fix) | **`3.54 ms` (`23.21 tok/s`)** |
| **Sprint 4.5** (`HTP_SO=134992 B`) | Canonical `Vsf` accumulators (fixes silicon `Vqf32` `0x400000e9` `+2^106` erratum), pure-HVX `htp_prepare_x_kvecs_i8_sk`, parallel `shared_xc` for INT8, per-worker `g_chain_cache` | `3.53 ms` (`23.49 tok/s`) | `3.99 ms` (`20.84 tok/s`, `INT8` PASS) | `3.57 ms` (`23.02 tok/s`) |
| **Sprint 5** (`HTP_SO=139248 B`) | `htp_merge16` + single-slot `vdmpy_VhVh_sat`, unsigned `u8` `vasr_sat` + `vrmpy_VubVb` + `qs` bias cancellation (`i8_b6`/`i8_b8`/`i8_b5`), ultra-folded `htp_reduce_vtcm_cols_hvx` (`90` pkts), HVX `lm_head` argmax (`2` loop pkts) | **`3.26 ms` (`26.54 tok/s`)** | **`3.05 ms` (`28.26 tok/s`, beats FP32!)** | **`3.23 ms` (`26.42 tok/s`)** / **`3.13 ms` INT8 (`27.22 tok/s`)** |
| **Sprint 6** (`HTP_SO=156612 B`, Current) | Per-op `--profile-ops`, UDMA-bypass `gdn_conv`/`f32_gemv`/double-buffered `gdn_vh`/`embed`, precomputed RoPE + parallel `QSA_PREP`, fused `out_proj+res+norm` / `shared_expert` / `moe_reduce+norm`, cold-batch-0 prelaunch, `32 B`/Type 1 2D UDMA, L1D GDN staging, `Q6_R_vextract_VR`, repo-wide `Vqf32` erratum fix | **`3.06 ms` (`28.17 tok/s`)** | **`2.86 ms` (`30.13 tok/s`)** | **`2.99 ms` (`28.50 tok/s`)** / **`2.92 ms` INT8 (`29.17 tok/s`)** |

### Sprint 5 Full Verification Receipts (`zig 22.1.8` Open Toolchain)

- **TigerStyle + FTLC `0.4.24 --facts` (`scripts/build-dst.ps1`, `DST_EXIT=0`)**:
  - `TIGERSTYLE_PASS files=38 functions=685 assertions=1374 avg_per_fn=2.01` (`0` FTLC `--facts` violations).
  - Bit-exact `DST_PASS seeds=256 ops=302 dma_read=7552512B vtcm_peak=262144B arena_peak=5736576B DST_DIGEST=0x2286c5a6b69c3113` across both native ARM64 Clang and FTLC `0.4.24`.
- **Hexagon v81 + Windows + Linux ARM64 Build (`build-htp.ps1 -Toolchain zig -BuildLinux -SkipSim`, `HTP_BUILD_EXIT=0`)**:
  - `HTP_SO_BYTES=139248`, **`ZIG_ASM_HVX_SPILLS=0`**, **`ZIG_OPS_HVX_SPILLS=0`**, **`HTP_SO_HVX_SPILLS=0`**, **`SIGNED_CAT_VERIFIED=1`**.
  - Compiled kernel loop/total packets (`hexlight_htp_kernels.s` & `hexlight_htp_ops.s`, all `0` spills):
    `i8_b6` `66` (`81` tot), `i8_b8` `65` (`75` tot), `i8_b5` `130` (`145` tot), `f32_b6` `70` (`85` tot),
    `f32_b8` `68` (`79` tot), `f32_b5` `136` (`151` tot), `htp_reduce_vtcm_cols_hvx` `90` tot (was `202`),
    `htp_op_argmax_range_hvx` `2` loop pkts.
  - `LINUX_ELF64_VERIFIED type=2 machine=183`: `LINUX_ARM64_BUILD_OK bytes=221760`, `LINUX_SERVER_BUILD_OK bytes=570096` (`pkg/bin/hexlight_server_linux_arm64`).
- **Live `HTP0` `hexlight_server.exe --self-test` (`SELFTEST_EXIT=0`, Battery Power)**:
  - FP32 `mini` oracle (`pos=0..3`): `tok=204/49/182/38` exact match, `nmse=5.48e-8..1.11e-7`, `cyc=393,730..566,487` (`clk=2112 MHz`, `vtcm=8192 KiB`, `slab_maps=1`).
  - INT8 `vrmpy` oracle (`6.0/6.0` bpw): **`SERVER_NPU_INT8_CHECK tok=204 ref=204 nmse=1.054609e-04 cyc=395685 slab_maps=1` (`PASS`)**.
  - Delayed dual-slab FP32 (`8.0/2.5` bpw, `FASTRPC_MAP_FD_DELAYED`): `4/4` exact token match (`tok=40/184/13/233`, `nmse=4.01e-8..6.29e-8`, `cyc=2,276,225..2,348,246`, `slab_maps=9..33`), `SERVER_NPU_DELAYED_VERIFY status=PASS`.
  - Delayed dual-slab **INT8 oracle** (`i8_b8` + `i8_b5` on live `HTP0`): **`SERVER_NPU_DELAYED_INT8_CHECK tok=40 ref=40 nmse=7.626970e-05 cyc=2298442 slab_maps=41` (`PASS`)**.
  - HTTP/JSON/SSE loopback (`GET /health`, `OPTIONS`, `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions` streaming SSE, `GET /metrics`): `SERVER_HTTP_TEST status=PASS`, `SERVER_SELF_TEST status=PASS`.
- **Live `HTP0` `hexlight_server.exe --bench` (`BENCH_EXIT=0`, Battery Power)**:
  - `SERVER_BENCH_4L slab_mib=162.0 clk=2112MHz vtcm=8192KiB step_ms=3.26 cyc=6824472(attn=3521678,moe=3090454,lmh=212188,gemv_k=5977,other_k=685) est_qwen4_40l_tok_s=26.54`
  - `SERVER_BENCH_4L_INT8 slab_mib=162.0 clk=2112MHz vtcm=8192KiB step_ms=3.05 cyc=6387450(attn=3290817,moe=2893902,lmh=202575,gemv_k=5549,other_k=687) est_qwen4_40l_tok_s=28.26`
  - `SERVER_BENCH_4L_MIXED slab_mib=167.8 clk=2112MHz vtcm=8192KiB step_ms=3.23 cyc=6770597(attn=3440298,moe=3100641,lmh=229510,gemv_k=5794,other_k=816) est_qwen4_40l_tok_s=26.42`
  - `SERVER_BENCH_4L_MIXED_INT8 slab_mib=167.8 clk=2112MHz vtcm=8192KiB step_ms=3.13 cyc=6557828(attn=3374344,moe=2958071,lmh=225278,gemv_k=5593,other_k=809) est_qwen4_40l_tok_s=27.22`
- **Live `HTP0` Regression Suite (Battery Power)**:
  - `hexlight_htp_spike.exe` (`SPIKE_EXIT=0`): `17` packets `PASS`, `bits2=6 FP32 cycles=1339902 wall=1050us nmse=4.745356e-08`, `INT8_VRMPY bits2=5 cycles=1341407 wall=973us nmse=8.326462e-05`, `INT8_VRMPY bits2=6 cycles=1341566 wall=1010us nmse=7.722176e-05`, `DEQUANT max_ulp=0`, `PREFILL_FP16 nmse=4.794223e-07`.
  - `hexlight_htp_spike.exe --ring` (`RING_EXIT=0`): `11` packets `PASS`, `HTP_RING_GEMV bits2=6 FP32 cycles=1339100 wall=849us`, `INT8_VRMPY bits2=5 cycles=1343686 wall=851us nmse=8.326462e-05`, `INT8_VRMPY bits2=6 cycles=1339112 wall=849us nmse=7.722176e-05`.
  - `hexlight_hw_probe.exe` (`PROBE_EXIT=0`): Full hardware sweep PASS (`2112.0 MHz`, `8192K` single-page VTCM, `7/7` `HAP_mmap2` delayed shards `12.9..15.8 us`, `total_mib=3584`).

## 12. Sprint 6 — Per-Op Profiling (`--profile-ops`), Operator Fusion, & Phase 2 Optimization

> Testbed & Power Note: All live `HTP0` results below were measured on **Zenbook A16 (`UX3607OA`)**, **`X2E94100`**, **`48 GiB` LPDDR5X-9523**, **`Hexagon v81` `HTP0` (`2112 MHz`, `8192 KiB` VTCM)**, **on battery power (`BatteryStatus=1`)**. Zero Qualcomm SDK headers and zero `qaic`.

### Build, TigerStyle, & FTLC `--facts` Receipts (`zig 22.1.8` Open Toolchain)

- **TigerStyle + FTLC `0.4.24 --facts` (`scripts/build-dst.ps1`, `DST_EXIT=0`)**:
  - `TIGERSTYLE_PASS files=38 functions=719 assertions=1442 avg_per_fn=2.01` (`0` FTLC `--facts` violations).
  - Bit-exact `DST_PASS seeds=256 ops=302 dma_read=7552512B vtcm_peak=262144B arena_peak=5736576B DST_DIGEST=0x2286c5a6b69c3113` across both Native ARM64 Clang and FTLC `0.4.24`.
- **Hexagon v81 + Windows + Linux ARM64 Build (`build-htp.ps1 -Toolchain zig -BuildLinux -SkipSim`, `HTP_BUILD_EXIT=0`)**:
  - `HTP_SO_BYTES=156612`, **`ZIG_ASM_HVX_SPILLS=0`**, **`ZIG_OPS_HVX_SPILLS=0`**, **`HTP_SO_HVX_SPILLS=0`**, **`ASM_HVX_FOLDED_SPILLS=0`**, **`SIGNED_CAT_VERIFIED=1`**.
  - Static check `Q6_Vqf32_v(add|sub)_Vqf32Vqf32` in `src/htp/*.c`: **`VQF32_ADD_SUB_MATCHES=0`**.
  - `LINUX_ELF64_VERIFIED type=2 machine=183`: `LINUX_ARM64_BUILD_OK bytes=221760`, `LINUX_SERVER_BUILD_OK bytes=570152`.

### Live `HTP0` Self-Test & Regression Receipts (`BatteryStatus=1`)

- **`hexlight_server.exe --self-test` (`SELFTEST_EXIT=0`)**:
  - FP32 `mini` oracle (`pos=0..3`): `tok=204/49/182/38` exact match, `nmse=5.352615e-08..7.320578e-08`, `cyc=334,626..547,375` (`clk=2112 MHz`, `vtcm=8192 KiB`, `slab_maps=1`).
  - INT8 `vrmpy` oracle (`6.0/6.0` bpw): **`SERVER_NPU_INT8_CHECK tok=204 ref=204 nmse=1.054622e-04 cyc=331158 slab_maps=1` (`PASS`)**.
  - Delayed dual-slab FP32 (`8.0/2.5` bpw, `FASTRPC_MAP_FD_DELAYED`): `4/4` exact match (`tok=40/184/13/233`, `nmse=4.066085e-08..6.221956e-08`, `cyc=2,209,264..2,340,874`, `slab_maps=9..33`), `SERVER_NPU_DELAYED_VERIFY status=PASS`.
  - Delayed dual-slab **INT8 oracle**: **`SERVER_NPU_DELAYED_INT8_CHECK tok=40 ref=40 nmse=7.626948e-05 cyc=2160643 slab_maps=41` (`PASS`)**.
  - HTTP/JSON/SSE loopback: `SERVER_HTTP_TEST status=PASS`, `SERVER_SELF_TEST status=PASS`.
- **`hexlight_htp_spike.exe`, `--ring`, & `hexlight_hw_probe.exe`**:
  - `SPIKE_EXIT=0` (`17` packets `total_cycles=106861304 status=PASS`, `bits2=6 FP32 nmse=4.745356e-08`, `INT8_VRMPY bits2=5/6 nmse=8.326462e-05/7.722176e-05`, `DEQUANT_FP16 max_ulp=0`, `PREFILL_FP16 nmse=4.794223e-07`).
  - `RING_EXIT=0` (`11` packets `total_cycles=96179267 rpc_rc=0x0 status=PASS`).
  - `PROBE_EXIT=0` (`PEAK 2112.0 MHz`, `pg0=1x8192K`, `verified=7/7 mmap_us=12.7..15.9`).

### Live `HTP0` `--bench` Phase 1 vs Phase 2 (`BatteryStatus=1`, `2112 MHz`, `8192 KiB` VTCM)

| Mode (`4L`, 162.0 / 167.8 MiB) | Phase 1 (`--bench`) | Phase 2 (`--bench`) | Speedup / Cycles |
|---|---:|---:|---|
| `SERVER_BENCH_4L` (`FP32`) | `3.26 ms` (`26.54 tok/s`) | **`3.06 ms` (`28.17 tok/s`)** | `cyc=6445016 (attn=3274434, moe=2966646, lmh=203773, gemv_k=5928, other_k=364)` |
| `SERVER_BENCH_4L_INT8` (`vrmpy`) | `3.05 ms` (`28.26 tok/s`) | **`2.86 ms` (`30.13 tok/s`)** | `cyc=6021522 (attn=3052042, moe=2778441, lmh=190884, gemv_k=5504, other_k=375)` |
| `SERVER_BENCH_4L_MIXED` (`FP32`) | `3.23 ms` (`26.42 tok/s`) | **`2.99 ms` (`28.50 tok/s`)** | `cyc=6301396 (attn=3147861, moe=2937862, lmh=215532, gemv_k=5686, other_k=466)` |
| `SERVER_BENCH_4L_MIXED_INT8` | `3.13 ms` (`27.22 tok/s`) | **`2.92 ms` (`29.17 tok/s`)** | `cyc=6154097 (attn=3083723, moe=2859078, lmh=211152, gemv_k=5546, other_k=461)` |

### Live `HTP0` `--profile-ops` Phase 1 vs Phase 2 (`PROFILE_EXIT=0`, Battery Power)

- **Profile Totals**:
  - `PROF_4L_INT8`: `6,499,318 -> 6,018,086` cycles (`2849.5 us`, `step_ms=2.853`, **`-7.4%`**).
  - `PROF_4L_FP32`: `6,958,247 -> 6,474,380` cycles (`3065.5 us`, `step_ms=3.069`, **`-7.0%`**).
  - `PROF_4L_FP32_NOSHXC`: `6,605,637` cyc (`3.132 ms`), `PROF_4L_INT8_NOSHXC`: `6,098,811` cyc (`2.891 ms`), `PROF_4L_MIXED_FP32`: `6,408,068` cyc (`3.037 ms`), `PROF_4L_MIXED_INT8`: `6,231,142` cyc (`2.953 ms`).
- **Key `PROF_4L_INT8` Bucket Changes (Phase 1 -> Phase 2)**:
  - `GDN_HEADS`: `353K -> 189,584` cyc (`1.86x`; `GDN_POST`: `186,034 -> 30,219` `6.16x`, `GDN_UDMA_WR`: `42,262 -> 7,011` `6.03x`, `GDN_COMPUTE`: `77,890 -> 93,382` with canonical `Vsf` L1D-staged accumulators after fixing `616,588` VTCM-scalar stall).
  - `GEMV_UDMA_COLD`: `136,983 -> 18,139` cyc (`7.55x`), `MOE_UDMA_WAIT`: `58,682 -> 7,668` cyc (`7.65x`), `GDN_CONV`: `70,706 -> 48,386` cyc (`1.46x`), `ROUTER_TOPK`: `62,266 -> 15,979` cyc (`3.90x`), `EMBED_CPY`: `33,688 -> 76` cyc, `QSA_ROPE_TBL + QSA_PREP`: `29,412+ -> 7,569` cyc, `DISPATCH_CALLS`: `61 -> 37` (`-39.3%`).
  - **Remaining Bottleneck**: `GEMV_EVAL_ST` (`2,578,881` cyc, `42.85%`) + `MOE_EVAL_ST` (`1,733,373` cyc, `28.80%`) = **`71.65%`** pure EXL3 super-tile compute, plus `GEMV_UDMA_LAUNCH` (`215,170` cyc, `3.58%`); non-GEMV overhead is now `6.2%` (`other_k=375` in `--bench`).

## 13. Sprint 8b / 8b-Fix — Real 40L `Qwen4-35B-A3B` Prefill Optimization, Live `pi`, Tool Suite, & `c=1/2/4` Concurrency (AC Power)

> Testbed: Live `HTP0` on **Snapdragon X2 Elite Extreme (`X2E94100`)**, `48 GiB` LPDDR5X, **`Hexagon v81` (`2112 MHz`, `8192 KiB` VTCM)**, **AC power**, pure-Zig toolchain (`TOOLCHAIN=zig`, zero Qualcomm compiler). Model: `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB` (`40` layers, `22` slabs, NVMe-parked `NGramEmbedding` `160,003,584` rows, `--int8` EXL3 + INT8 KV + `hc_i8=1`, `cpu_compute: false`).

### Build, TigerStyle, DST, Zero-Spill, Signing, & Hexagon v81 Simulator Receipts

- **`scripts/build-dst.ps1`**:
  - `TIGERSTYLE_PASS files=47 functions=1031 assertions=2070 avg_per_fn=2.01`
  - Bit-exact `DST_PASS seeds=256 ops=302 dma_read=7552512B vtcm_peak=262144B arena_peak=28273019B DST_DIGEST=0x7a0799c0b8036ecc` across Native ARM64 Clang and FTLC.
- **`scripts/build-htp.ps1 -CertSubject <subject>`**:
  - `HTP_SO_BYTES=324628 TOOLCHAIN=zig`
  - `ZIG_ASM_HVX_SPILLS=0`, `ZIG_OPS_HVX_SPILLS=0`, `ZIG_PF_HVX_SPILLS=0`, `HTP_SO_HVX_SPILLS=0`, `SIGNED_CAT_VERIFIED=1`
  - `V81_SIM_SUMMARY status=PASS` (`V81_SIM_PF_EXL3_I8` `b=1/2/3/7/16` across `bits2=5,6,8,10,12` and `udma=0/1`: `nmse <= 9.66e-5`, `m1_diff <= 2.83e-5`; `b=16 bits2=6` in `26,756` pcycles vs `b=1` `11,568` pcycles).

### Hardware Quirk Discovered & Fixed (`Sprint 8b` -> `Sprint 8b-Fix`)

1. **Architectures Applied**:
   - Re-packed `8192 KiB` VTCM (`pf_shared_vtcm` `2176 KiB` aliasing `sc` + `xcache` during `OP_PREFILL`, `rope_inv_freq` moved to `g_inf`, `HTP_PREFILL_MAX_B = 256u`, `HTP_PREFILL_VTCM_M = 128u`).
   - Implemented `k_blk = 8` (`1024`-col chunks) `4x4` dual-`vrmpy` EXL3 prefill (`htp_gemm_u8_kblk_4x4_hvx` with worker-staggered `m4`), transposed-32 `HC_MIX`, `qf32` `2x4` FP16 GEMM (`htp_op_f16_dot_2x4_hvx`), loop-interchanged `GDN_CONV`, and `HTP_PREFILL_E_SUB = 24u` with VTCM `wgate`/`wup`.
2. **Scalar-VTCM Contention Stalls (`HC_MIX`: `1851.3 ms` -> `173.2 ms`, `10.7x` speedup)**:
   - Initial Sprint 8b `pp128` regressed to `43.44 tok/s` (`2946.48 ms`) because `HC_MIX` burned **`1851.29 ms` (`63.92%`, `49.49M` cyc/call)**: `htp_op_vrmpy_u8_rb_4tok` issued `memw` scalar loads against VTCM across all 8 threads alongside scalar `st->aux` reads and DDR-strided `hcn` reads (`32 KiB` stride).
   - Moving scalar-read buffers (`w_mat`, `tq`, `t_sum`, `g_hc_xsc_l1`, `g_hc_out_l1`) to L1D-cached DDR/BSS while keeping vector operands (`xt`, `w_t_vtcm`, `hcn_f16`, `acc4`) in VTCM dropped `HC_MIX` **`10.7x` (`49.49M -> 4.63M` cyc/call, `1851.29 ms -> 173.25 ms`)**.

### Live `HTP0` Verification, Decode Smoke, & Prefill Scaling

- **`--self-test`**:
  - `SERVER_REAL_QWEN4_PREFILL_VERIFY b=9 pf_tok=193 m1_tok=193 ref_tok=193 nmse_m1=9.996755e-06 nmse_ref=8.035099e-05 cyc=2807651 status=PASS`
  - `SERVER_SELF_TEST status=PASS`
- **40L `--int8` France Smoke (`--smoke-tokens ... --smoke-gen 32`)**:
  - `QWEN4_KV_CONFIG max_seq=16384 state_mib=307.26 pfx_slots=4 pfx_mib=952.52 hc_i8=1`
  - `QWEN4_PREFILL n=21 ms=320.94 tok_s=65.43 cyc=674362594 clk=2112 ng_disk=336 ng_hit=0 prefill_ng_ms=1.576`
  - `QWEN4_SMOKE_IDS=248068,760,1156,16561,264,4145,57879,3296,321,6587,264,799,1284,17834,4087,13,248069,760,6511,314,9338,369,11751,13,248046,198,248044`
  - `QWEN4_SMOKE_SUMMARY gen=27 ms=1182.84 tok_s=22.83 prefill_ms=320.94 clk=2112 ng_disk=709 ng_hit=43`

| Prompt Len (`--int8`) | Sprint 8b (`tok/s`) | Sprint 8b-Fix (`tok/s`) | Elapsed (`ms`) | Pcycles (`@ 2112 MHz`) |
|---|---:|---:|---:|---:|
| `pp32` | `38.20` | **`77.38 tok/s`** | `413.54` | `871,844,714` |
| `pp128` | `43.44` | **`103.14 tok/s`** | `1241.09` | `2,617,427,482` |
| `pp256` | `43.57` | **`102.62 tok/s`** | `2494.72` | `5,262,562,831` |
| `pp512` | `42.80` | **`97.84 tok/s`** | `5233.25` | `11,040,448,148` |
| `pp1024` | `41.03` | **`87.80 tok/s`** | `11663.37` | `24,609,891,666` |

- **`pp128` vs `pp256` `--smoke-profile` Breakdown (`Sprint 8b-Fix`)**:
  - `pp128` (`total_cyc=2,517,364,307`, `1191.9 ms`): `MOE_DISPATCH` `446.3 ms` (`37.44%`, `MOE_EVAL_ST` `284.5 ms`), `GEMV_EVAL_ST` `263.0 ms` (`22.07%`), `HC_MIX` `173.2 ms` (`14.54%`), `GDN_PROJ0` `102.6 ms` (`8.61%`), `GDN_HEADS` `99.7 ms` (`8.37%`), `QSA_HEADS` `41.8 ms` (`3.51%`), `GEMV_UDMA_WAIT` `20.3 us`, `MOE_UDMA_WAIT` `111.3 us`.
  - `pp256` (`total_cyc=5,154,956,721`, `2440.8 ms`): `MOE_DISPATCH` `824.2 ms` (`33.77%`, `MOE_EVAL_ST` `500.3 ms`), `GEMV_EVAL_ST` `530.3 ms` (`21.73%`), `HC_MIX` `362.0 ms` (`14.83%`), `GDN_HEADS` `220.4 ms` (`9.03%`), `QSA_HEADS` `158.6 ms` (`6.50%`, quadratic KV attention scaling).

### Live `pi` CLI, 33-Case Tool Suite, & `c=1/2/4` NPU Concurrency Spike

- **HTTP Daemon (`--int8 --max-seq 32768`, `/health`)**: `{"status":"ok","backend":"hexagon-v81-npu-only","cpu_compute":false,"clock_mhz":2112,"vtcm_kib":8192,"workers":8}`.
- **Live `pi` CLI (`--provider hexlight-npu --model qwen4-35b-a3b-exl3-v3-24gb --no-session`)**:
  - Test 1 (`What is the capital of France? Reply in one sentence.`): answered `"The capital of France is Paris."` in `23.65 s`.
  - Test 2 (`Read scripts/check_tigerstyle.py and tell me the exact values of MAX_COLS and MAX_FN_LINES.`): invoked read tool on `scripts/check_tigerstyle.py` and returned `MAX_COLS = 100` (line 10) and `MAX_FN_LINES = 70` (line 11) in `124.77 s` (`cmd /c "... < NUL"`).
  - `/metrics` after `pi`: `requests_served=3`, `tokens_generated=225`, `prefix_cache_hits=2`, **`prefix_cache_saved_tokens=2704`**.
- **33-Case Coding-Agent Tool Suite (`python scripts/bench_tool_suite.py --port 8080`)**:
  - **`BENCH_SUMMARY passed=30/33 tokens=1441 wall_ms=320467.7 eff_tok_s=4.50 avg_ttft_ms=9623.2 prefix_hits=0`** (`cpu_compute=False`).
  - Failed 3 model-behavior cases only (`CASE 09 single_delete_file` ran `find` first; `CASE 12 typed_bool_flags` passed `'True'`/`'False'` strings; `CASE 21 mt_test_to_edit` grepped `math.py` first); all streaming SSE (`CASE 32-33`, UTF-8), parallel tool calls (`CASE 25-27`), multiline/escaping/Windows-path (`CASE 15-18`), and abstains (`CASE 28-31`) passed.
- **`c=1 / c=2 / c=4` NPU Concurrency Spike (`hexlight_server.exe --bench --int8`, `HTP0`)**:
  - `c=1`: `wall_s=2.20`, `SERVER_BENCH_4L_V3_24GB_INT8 step_ms=2.98 est_qwen4_40l_tok_s=28.52` (`4L_INT8 est=30.49`).
  - `c=2`: `wall_s=4.49` (`2.04x`), both processes passed (`4L_V3_24GB_INT8 step_ms=2.98 est=28.32 / 28.54`), confirming QuRT/CDSP time-multiplexing of the single `8192 KiB` VTCM with `~1.0x` aggregate throughput (no overlap gain).
  - `c=4`: `wall_s=4.59`, `2/4` processes (`proc 0, 3`) passed while `proc 1, 2` failed with `SRV_WAIT_ERR exit dsp_rc=0x80000402 init_st=0x0` (`AEE_ENOMEMORY` — hardware/driver ceiling of 2 concurrent full-VTCM FastRPC sessions).


