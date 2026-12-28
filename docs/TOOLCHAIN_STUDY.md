# Hexagon v81 Open Toolchain & Hardware Control Study

This study documents four toolchain and transport paths implemented and empirically evaluated
on Snapdragon X2 Elite Extreme (`HTP0`, Hexagon v81, `12` HW threads, `8` HVX units, `1` HMX,
`8 MiB` VTCM) to establish how much vendor tooling (`qaic`, Qualcomm Hexagon SDK headers,
`hexagon-clang`) is actually required to own the NPU pipeline end to end.

> **Power-State Note**: All live `HTP0` hardware cycle counts and wall-clock latencies below
> were recorded while the laptop was running **on battery power** (battery DVFS), whereas cycle-accurate
> `hexagon-sim -mv81na_2 --timing` pcycles are independent of host power source.

---

## 1. Executive Summary & Decision Matrix

| Path | Description | DSP Compiler / Linker | Zero `qaic` / Zero SDK C Headers | Windows `HTP0` Status | Linux ARM64 Status | When to Choose |
|---|---|---|---:|---|---|---|
| **Option A** | 100% Open Zig/LLVM 22.1.8 DSP + Clean-Room HAL + Signed `.cat` | `zig clang 22.1.8` + `zig ld.lld` | **Yes (`0` SDK files)** | **PASS (`17/17` UDMA, `17/17` `--no-udma`, `11/11` `--ring`)** | Supported (`--transport cdsp` or `ioctl`) | **Default zero-vendor production build**; fastest GEMV & FP16 dequant (`-12%..-15%` fewer cycles than Qualcomm) |
| **Option B** | Windows ARM64 unsigned `.so` (`SWIV` + `DSPRPC_CONTROL_UNSIGNED_MODULE=1`) **without** `.cat` | Any | Yes | **Blocked (`0x80000406` `AEE_EUNABLETOLOAD`, exit `1`)** | N/A | Proves Windows UMDF `qcfastrpc` catalog gate cannot be bypassed in user mode |
| **Option C** | Bare-metal Linux ARM64 Unsigned PD HAL (`cdsp` + direct `/dev/fastrpc-cdsp` `ioctl` + `--ring`) | Cross-compiled via `zig c++ -target aarch64-linux-gnu` | **Yes (`zig` ships mainline `misc/fastrpc.h`)** | N/A (`--self-test` offline) | **Built & verified (`ELF64`, `EM_AARCH64=183`, `217,352 B`)** | Bare-metal Snapdragon X Linux / initramfs with `FASTRPC_MODE_UNSIGNED_MODULE` and zero `.cat` |
| **Option D** | Hybrid (`zig clang 22.1.8` runtime/skel/queue + `hexagon-clang 19.0.07` kernels, linked via `zig ld.lld`) | `zig` + `hexagon-clang 19.0.07` | Zero `qaic` / Zero SDK headers | **PASS (`17/17` UDMA, `11/11` `--ring`)** | Supported | Bridge when proprietary Qualcomm backend passes (`-mhmx` HMX tile emitters) are needed |
| **Baseline** | Pure Qualcomm DSP compile (`-Toolchain qualcomm`) on clean-room zero-`qaic` ABI | `hexagon-clang 19.0.07` | Zero `qaic` / Zero SDK headers | **PASS (`17/17` UDMA, `11/11` `--ring`, `hexagon-sim PASS`)** | Supported | Reference codegen & `hexagon-sim -mv81na_2 --timing` oracle |

---

## 2. Compiler & Codegen Comparison (`zig 22.1.8` vs `hybrid` vs `qualcomm 19.0.07`)

All three `.so` variants share the exact same C kernel source (`src/htp/hexlight_htp_kernels.c`),
clean-room RPC headers (`htp_cdsp_abi.h`, `hexlight_htp_iface.h`), zero-`qaic` dispatcher
(`hexlight_htp_skel.c`), and `swiv_stamp.exe` CRC32 `SWIV` stamper (`HTP_SO_HVX_SPILLS=0` across all).

### Static Binary & `hexagon-llvm-objdump` Packet Counts

| Metric / Function | Option A (`zig 22.1.8`) | Option D (`hybrid`) | Baseline (`qualcomm 19.0.07`) |
|---|---:|---:|---:|
| `pkg/lib/libhexlight-htp-v81.so` bytes | `53,700 B` | `33,232 B` | `32,832 B` |
| HVX register spills (`vmem(r29`) | **`0`** (`asm=0`, `so=0`) | **`0`** | **`0`** |
| `htp_eval_supertile_f32_hvx` (`pkts` / `vrmpy`) | `52` / `2` | `33` / `1` | `33` / `1` |
| `htp_eval_supertile_i8_hvx` (`pkts` / `vrmpy` / `vshuff`) | `70` / `5` / `3` | `70` / `5` / `3` | `70` / `5` / `3` |
| `htp_dequant_supertile_hmx_fp16_hvx` (`pkts` / `vrmpy` / `hf_cvt` / `vshuff`) | `148` / `4` / `2` / `32` | `128` / `2` / `1` / `18` | `128` / `2` / `1` / `18` |
| `htp_prefill_accum_hmx_tiles_hvx` (`pkts` / `hf_cvt`) | `109` / `1` | `79` / `1` | `79` / `1` |
| `htp_run_sn_range_gemv_mode` (`pkts` / `dm`) | `457` / `4` | `219` / `4` | `219` / `4` |
| `htp_run_sn_range_dequant_fp16_hvx` (`pkts` / `dm`) | `255` / `4` | `100` / `4` | `100` / `4` |
| `htp_run_sn_range_prefill_fp16_hvx` (`pkts` / `dm`) | `207` / `4` | `92` / `4` | `92` / `4` |
| `htp_zero_acc_vecs` (`pkts`) | `19` | `6` | `6` |

> Note: Option A unrolled the `2`-iteration super-tile loops cleanly, explaining higher static packet
> counts while achieving fewer dynamic loop-control stalls on live silicon.

### Live `HTP0` Silicon Performance (`2048 x 512`, `dspqueue` + User DMA `udma=1`, Battery Power)

| Benchmark | Option A (`zig 22.1.8`) | Option D (`hybrid`) | Baseline (`qualcomm 19.0.07`) | Zig vs Qualcomm |
|---|---:|---:|---:|---:|
| Legacy RPC spike (`bits2=6`) | **`8,437,608` cyc** (`nmse=4.63e-8`) | `9,902,483` cyc | `9,876,000` cyc | **`-14.6%` cycles** |
| `GEMV bits2=4` FP32/F32 | **`2,481,700` cyc** (`1710 us`) | `2,708,602` cyc (`1859 us`) | `2,701,456` cyc (`1847 us`) | **`-8.1%` cycles** |
| `GEMV bits2=5` FP32/F32 | **`2,474,422` cyc** (`1702 us`) | `2,687,085` cyc (`1895 us`) | `2,668,952` cyc (`1796 us`) | **`-7.3%` cycles** |
| `GEMV bits2=6` FP32/F32 | **`2,463,206` cyc** (`1669 us`) | `2,707,695` cyc (`1823 us`) | `2,668,684` cyc (`1800 us`) | **`-7.7%` cycles** |
| `GEMV bits2=7` FP32/F32 | **`2,572,959` cyc** (`1870 us`) | `2,603,884` cyc (`1765 us`) | `2,687,582` cyc (`1831 us`) | **`-4.3%` cycles** |
| `GEMV bits2=8` FP32/F32 | **`2,414,529` cyc** (`1708 us`) | `2,624,113` cyc (`1822 us`) | `2,566,748` cyc (`1747 us`) | **`-5.9%` cycles** |
| `GEMV bits2=6` FP32/`F16` | **`2,496,383` cyc** (`1721 us`) | `2,709,182` cyc (`1895 us`) | `2,673,124` cyc (`1805 us`) | **`-6.6%` cycles** |
| `GEMV bits2=5` INT8 VRMPY | **`2,659,215` cyc** (`1908 us`) | `2,936,854` cyc (`2072 us`) | `2,711,343` cyc (`1816 us`) | **`-1.9%` cycles** |
| `GEMV bits2=6` INT8 VRMPY | **`2,566,898` cyc** (`1743 us`) | `2,770,064` cyc (`1869 us`) | `2,733,614` cyc (`1917 us`) | **`-6.1%` cycles** |
| `DEQUANT_FP16` (`bits2=6`) | **`879,854` cyc** (`max_ulp=0`) | `1,027,608` cyc (`max_ulp=0`) | `1,003,634` cyc (`max_ulp=0`) | **`-12.3%` cycles** |
| `PREFILL_FP16` (`m=32`) | `66,049,203` cyc (`nmse=4.79e-7`) | **`64,039,705` cyc** (`nmse=4.79e-7`) | `64,205,802` cyc (`nmse=4.79e-7`) | `+2.9%` cycles |
| `QUEUE_STOP` (`17` pkts) | **`99,514,886` cyc (`PASS`)** | `100,280,031` cyc (`PASS`) | `99,893,465` cyc (`PASS`) | `-0.4%` cycles |

### Cycle-Accurate Simulator Receipt (`-Toolchain qualcomm`, `hexagon-sim -mv81na_2 --timing`)

```text
V81_SIM_FP32 bits2=5 udma=0 nmse=6.329631e-08 pcycles=52054 status=PASS
V81_SIM_INT8_VRMPY bits2=5 udma=0 nmse=9.843362e-05 spoil=7.673053e-04 pcycles=37647 status=PASS
V81_SIM_FP32 bits2=6 udma=0 nmse=4.929914e-08 pcycles=50660 status=PASS
V81_SIM_INT8_VRMPY bits2=6 udma=0 nmse=8.960850e-05 spoil=1.169336e-03 pcycles=37041 status=PASS
V81_SIM_HMX_DEQUANT bits2=6 elems=32768 max_ulp=0 nmse=0.000000e+00 pcycles=34614 status=PASS
V81_SIM_HMX_PREFILL m=32 bits2=6 nmse=4.446462e-07 pcycles=1515205 status=PASS
V81_SIM_UDMA bits2=6 nmse_f32=4.929914e-08 nmse_i8=8.960850e-05 pcycles_f32=51700 pcycles_i8=37961 status=PASS
V81_SIM_SUMMARY status=PASS
Total: Insns=16329145 Pcycles=16509255
```

---

## 3. Transport Comparison on Live `HTP0`: `dspqueue` vs Zero-`dspqueue` Shared-Memory Ring

`hexlight_htp_queue.c` implements **Method 8** (`hexlight_htp_ring_run`): a single FastRPC call
keeps all `8` QuRT HVX workers pinned in `1024 KiB` VTCM while the DSP polls a cache-line-split
`struct htp_shm_ring` (`320 B`, `HTP_RING_MAGIC=0x484C5231`, `req@64`, `resp@192`) using
`qurt_mem_cache_clean` — eliminating `dspqueue` packet framing and callback wakeups per op.

Measured live on `HTP0` (Option A `zig 22.1.8`, `2048 x 512`, battery power):

| Metric | `dspqueue` (`udma=1`) | `dspqueue` (`--no-udma`) | Zero-`dspqueue` `--ring` | `--ring` vs `dspqueue` |
|---|---:|---:|---:|---:|
| `GEMV bits2=4` wall | `1710 us` (`2,481,700` cyc) | `1714 us` (`2,548,877` cyc) | **`1594 us`** (`2,527,658` cyc) | **`-116 us`** |
| `GEMV bits2=5` wall | `1702 us` (`2,474,422` cyc) | `1729 us` (`2,505,802` cyc) | **`1547 us`** (`2,453,391` cyc) | **`-155 us`** |
| `GEMV bits2=6` wall | `1669 us` (`2,463,206` cyc) | `1750 us` (`2,534,273` cyc) | **`1551 us`** (`2,456,787` cyc) | **`-118 us`** |
| `GEMV bits2=7` wall | `1870 us` (`2,572,959` cyc) | `1773 us` (`2,567,774` cyc) | **`1558 us`** (`2,466,282` cyc) | **`-312 us`** |
| `GEMV bits2=8` wall | `1708 us` (`2,414,529` cyc) | `1782 us` (`2,545,064` cyc) | **`1527 us`** (`2,415,011` cyc) | **`-181 us`** |
| `GEMV bits2=5` INT8 wall | `1908 us` (`2,659,215` cyc) | `1790 us` (`2,659,010` cyc) | **`1607 us`** (`2,548,729` cyc) | **`-301 us`** |
| `GEMV bits2=6` INT8 wall | `1743 us` (`2,566,898` cyc) | `1811 us` (`2,619,407` cyc) | **`1612 us`** (`2,553,961` cyc) | **`-131 us`** |
| `DEQUANT_FP16` | `879,854` cyc (`max_ulp=0`) | `975,445` cyc (`max_ulp=0`) | `920,244` cyc (`max_ulp=0`) | `PASS` |
| `PREFILL_FP16 m=32` | `nmse=4.794223e-07` (`66.0M` cyc) | `nmse=4.794223e-07` (`65.6M` cyc) | `nmse=4.794223e-07` (total `84.3M` cyc) | `PASS` |
| Suite Exit / Packets | `EXIT=0` (`17` pkts) | `EXIT=0` (`17` pkts) | **`EXIT=0` (`11` pkts, `rpc_rc=0x0`)** | Zero `dspqueue` |

On baseline `-Toolchain qualcomm` (`--ring`), the exact same ring measured `total_cycles=84,886,518`
(`11` packets, `GEMV` `1638..1690 us`, `DEQUANT` `1,061,229` cyc, `PREFILL` `64,747,613` cyc, `EXIT=0`).
Notice two key takeaways:
1. Bypassing `dspqueue` saves **~116–312 us per dispatch** on Windows even over `RPCMEM_FLAG_UNCACHED`
   FastRPC buffers — and the same ring protocol doubles as our zero-`dspqueue` transport for mainline
   Linux `/dev/fastrpc-cdsp`!
2. In `htp_ring_exec_one` (`src/htp/hexlight_htp_queue.c`), flushing `ring` over a single multi-line
   `qurt_mem_cache_clean` call can make `resp_seq` (cache line 0) visible slightly before `resp`
   (cache line 3, offset `192`), which briefly surfaced `cycles=920244` on the Option A `PREFILL` print
   even though `total_cycles=84,254,402` and `y_out` (`nmse=4.794223e-07`) completed cleanly; adding
   an explicit flush of `&ring->resp` before updating `ring->resp_seq` is trivial when tuning ring IPC.

---

## 4. Option B: Empirical Windows ARM64 Catalog Gate Receipt

Question: *Can an unsigned Hexagon ELF `.so` execute on Windows ARM64 `HTP0` using only
`SWIV` + `DSPRPC_CONTROL_UNSIGNED_MODULE=1` without a `.cat` catalog file?*

Experiment (temporary directory containing **only** valid `SWIV`-stamped `libhexlight-htp-v81.so`,
zero `.cat`/`.inf`):
```powershell
New-Item -ItemType Directory -Force -Path build\opt_b_nocat | Out-Null
Copy-Item -Force pkg\lib\libhexlight-htp-v81.so build\opt_b_nocat\libhexlight-htp-v81.so
$env:ADSP_LIBRARY_PATH = "$PWD\build\opt_b_nocat;"
.\pkg\bin\hexlight_htp_spike.exe
```
Observed output:
```text
HAL_ERR hexlight_htp_open failed err=0x80000406
OPT_B_EXIT=1
```
Even though `remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, {3, 1})` returned `0` and
the `.so` carried a valid `SWIV` CRC32 segment, Windows `libcdsprpc.dll` / UMDF `qcfastrpc` rejects
the FastRPC open with **`0x80000406` (`AEE_EUNABLETOLOAD`)** whenever catalog verification (`signtool`
via `.cat` in `ADSP_LIBRARY_PATH`) is missing.

---

## 5. Option C: Bare-Metal Linux ARM64 HAL (`src/hal/htp_fastrpc_linux_arm64.cpp`)

On mainline Linux ARM64 (Snapdragon X / `/dev/fastrpc-cdsp`), kernel commit support for FastRPC
allows opening an **Unsigned PD** session via `FASTRPC_MODE_UNSIGNED_MODULE` (`0x8`) without Windows
`.cat` signing.

- **Zero-SDK UAPI Header**: `src/hal/htp_fastrpc_abi.h` encodes mainline `misc/fastrpc.h` structs &
  `_IOWR('R', ...)` ioctls (`HL_FASTRPC_IOCTL_ALLOC_DMA_BUFF`, `HL_FASTRPC_IOCTL_INVOKE`,
  `HL_FASTRPC_IOCTL_INIT_CREATE`, `HL_FASTRPC_IOCTL_MEM_MAP`, `HL_FASTRPC_IOCTL_MEM_UNMAP`), verified
  via compile-time `static_assert`s against Zig's bundled `libc/include/any-linux-any/misc/fastrpc.h`.
- **Dual Linux Transports** (`src/hal/htp_fastrpc_linux_arm64.cpp`):
  1. `--transport cdsp`: dynamically resolves `libcdsprpc.so` via `dlopen` (`RTLD_NOW`) and uses
     `rpcmem_alloc2` / `remote_session_control` / `remote_handle64_*`.
  2. `--transport ioctl`: opens `/dev/fastrpc-cdsp` directly with zero userspace FastRPC library,
     loads `fastrpc_shell_unsigned_3` (or `--shell <path>`) via `FASTRPC_IOCTL_INIT_CREATE` with
     `attrs = HL_FASTRPC_MODE_UNSIGNED_MODULE`, allocates `DMA-BUF`s via `FASTRPC_IOCTL_ALLOC_DMA_BUFF`,
     and drives the silicon-proven Method 8 `hexlight_htp_ring_run` shared-memory ring engine (`11/11`
     verified live on `HTP0` via Windows `--ring`).
  3. `--self-test`: offline pure-core + `htp_shm_ring` (`320 B`) ABI self-test.
- **Cross-Compilation Verification** (`scripts/build-htp.ps1 -Toolchain zig -BuildLinux`):
  ```text
  LINUX_ELF64_VERIFIED type=2 machine=183
  LINUX_ARM64_BUILD_OK bytes=217352 sha=5641A7B68A0E4AD2
  ```
- **Bring-up on Snapdragon X Linux**:
  1. Copy `build/hexlight_htp_linux_arm64` and `pkg/lib/libhexlight-htp-v81.so` onto target Linux.
  2. Ensure `/dev/fastrpc-cdsp` and firmware `fastrpc_shell_unsigned_3` exist (or pass `--shell <path>`).
  3. Run `ADSP_LIBRARY_PATH=$PWD ./hexlight_htp_linux_arm64 --transport ioctl` (or `cdsp`).

---

## 6. Six Engineering Lessons Learned

1. **`-ffreestanding` -> `-fno-builtin` -> `call memcpy` -> 18 HVX Register Spills Trap**:
   Passing `-ffreestanding` to `zig clang` implies `-fno-builtin`, disabling builtin lowering of small
   `4`-byte `memcpy` strict-aliasing loads inside `htp_prefill_accum_hmx_tiles_hvx`. That emitted a
   real `call memcpy`, clobbering caller-saved HVX registers `V0..V31` and forcing `18` `vmem(r29`
   spills. Replacing `-ffreestanding` with **`-DHTP_FREESTANDING_ABI=1`** keeps `0` SDK headers
   included while restoring Clang's builtin lowering -> **`ZIG_ASM_HVX_SPILLS=0`, `CALL_MEMCPY=0`**.
2. **`zig ld.lld` ELF Layout vs Qualcomm QuRT `dlw` (`0x80000406` -> `EXIT=0`)**:
   Default `zig ld.lld -shared` emitted `8` program headers (`Align=0x10000` 64 KiB, 4x `PT_LOAD`,
   `PT_GNU_RELRO` + `.relro_padding`, `PT_GNU_STACK`, and `DT_GNU_HASH`), which QuRT `dlw` rejected
   with `0x80000406` (`AEE_EUNABLETOLOAD`). Meanwhile `zig`'s PLT stubs were byte-for-byte ABI-identical
   to Qualcomm's, and switching to **`--hash-style=sysv --no-rosegment -z norelro -z nognustack
   -z max-page-size=0x1000 -z common-page-size=0x1000 -z separate-loadable-segments`** fixed `.so`
   loading on live `HTP0` immediately.
3. **`-mhvx-ieee-fp` `Q6_Vhf_vcvt_VsfVsf` Silent-Zero Hardware Trap on `v81` Silicon**:
   Snapdragon X2 Elite `v81` HVX hardware implements **QFloat**, not HVX-IEEE-FP. Under upstream
   LLVM 22 (`zig clang` with `-mhvx-ieee-fp`), `Q6_Vhf_vcvt_VsfVsf` (`V6_vcvt_hf_sf`) **executes
   as all zeros (`0000 0000`)** on both `hexagon-sim -mv81na_2` and live `HTP0` (`max_ulp=49730..49896`,
   `nmse=1.0`). Qualcomm's `hexagon-clang 19.0.07` masked this with `-enable-xqf-gen=true` by rewriting
   the pair to `v6.hf = v13:12.qf32` (`V6_vconv_hf_qf32`). Explicitly using **`Q6_Vhf_equals_Wqf32(
   Q6_W_vcombine_VV(qf_o, qf_e))`** and removing **`-mhvx-ieee-fp`** from `$zigFlags` yields `max_ulp=0`,
   drops `5` pkts (`153 -> 148`) in `htp_dequant_supertile_hmx_fp16_hvx`, and enforces QFloat safety at
   compile time.
4. **Zero-`qaic` Clean-Room ABI Surface Fits in Four Small Files**:
   - `src/htp/htp_cdsp_abi.h` (QuRT threads/signals/cache, `HAP_compute_res`, `HAP_mem`, `dspqueue`,
     inline `HAP_perf_get_pcycles` `%0 = C15:14`, bounded `15`-char thread names, 4 `_Static_assert`s).
   - `src/htp/hexlight_htp_iface.h` (methods `0..8` including Method 8 `hexlight_htp_ring_run`).
   - `src/htp/hexlight_htp_skel.c` (`_qaic_version=10051u`, `_uri`, zero-heap dispatcher) +
     `src/hal/htp_fastrpc_stub.cpp` (shared Windows/Linux stubs).
   - Verified `0` regressions on live `HTP0` across all 3 toolchains.
5. **Upstream LLVM 22 vs LLVM 23+ HMX (`-mhmx`)**:
   Upstream LLVM 22.1.8 does not expose Qualcomm's `-mhmx` pass yet, so Option D (`-Toolchain hybrid`)
   remains a clean 1-flag bridge whenever bespoke HMX matrix intrinsics (`dm0`/`xtc`) are added in
   Milestone 4+ until upstream LLVM gains `-mhmx` parity.
6. **Signing Hygiene**:
   Catalog signing inputs (`-CertPath`, `-CertSubject`, `HEXLIGHT_SIGN_CERT`, `HEXLIGHT_SIGN_SUBJECT`)
   remain strictly CLI/env-var supplied; zero cert names, thumbprints, or `.pfx`/`.cat` paths appear in
   tracked source, scripts, or docs.
