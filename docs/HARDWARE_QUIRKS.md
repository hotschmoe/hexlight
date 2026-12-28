# Snapdragon X2 Elite (`X2E94100`) & Hexagon v81 (`HTP0`) Hardware Quirks

> **Testbed & Power Note**: All empirical measurements in this document were collected on a **Zenbook A16 (`UX3607OA`)** powered by **Qualcomm Snapdragon X2 Elite Extreme (`X2E94100`)** with **18 Oryon CPU cores** (`4454 MHz` max), **48 GiB LPDDR5X-9523** (`51,127,103,488 B` usable, `228.5 GB/s` theoretical peak), and **Hexagon v81 NPU (`HTP0`, CDSP domain 3, `REV_0056`)**, running **on battery power (`BatteryStatus=1`)**.
> AC-connected numbers may run at equal or higher SoC/memory-controller ceilings; relative island cliffs, cache sizes, ABI layouts, alignment penalties, and addressing limits are architectural.

Probed via clean-room zero-SDK, zero-`qaic` binary [hexlight_hw_probe.exe](../pkg/bin/hexlight_hw_probe.exe) built with `zig clang 22.1.8` + `zig ld.lld` ([htp_hw_probe_win.cpp](../src/hal/htp_hw_probe_win.cpp), [hexlight_htp_probe.c](../src/htp/hexlight_htp_probe.c)).

---

## 1. Capability Flags, Power/Clock Behavior, & Clean-Room ABI Quirks

### 1.1 `DSPRPC_GET_DSP_INFO` (`remote_handle_control` attr `0..16`)

| Attr ID | Capability Name | Return `rc` | Value | Implication |
|---:|---|---:|---:|---|
| 0 | `DOMAIN_SUPPORT` | `0` | `0x1` | CDSP domain 3 active |
| 1 | `UNSIGNED_PD_SUPPORT` | `0` | `0x1` | Kernel/DSP supports unsigned PD (Windows `.cat` signature gate still enforced by UMDF/HAL) |
| 2 | `HVX_SUPPORT_64B` | `0` | `0x0` | No 64B HVX mode — **128B only** |
| 3 | `HVX_SUPPORT_128B` | `0` | `0x8` | **8 x 128B HVX coprocessor contexts** |
| 4 | `VTCM_PAGE` | `0` | `0x800000` | **8 MiB** maximum VTCM page size |
| 5 | `VTCM_COUNT` | `0` | `0x1` | **1 x 8 MiB** page = **8 MiB total VTCM** |
| 6 | `ARCH_VER` | `0` | `0x8081` | **Hexagon v81** (`0x81` with CDSP flag) |
| 7 | `HMX_SUPPORT_DEPTH` | `0` | `0x0` | Reported `0` (also `qurt_system_config_get(0x7C)=0`, `hmx_clk=0MHz`, weak `qurt_hmx_try_lock` unresolved `-99` in user PD) |
| 8 | `HMX_SUPPORT_SPATIAL` | `0` | `0x0` | Reported `0` (`qurt_system_config_get(0x78)=0`) |
| 9 | `ASYNC_FASTRPC_SUPPORT` | `0` | `0x1` | Async FastRPC supported |
| 10 | `STATUS_NOTIFICATION_SUPPORT` | `0` | `0x3` | PD status notifications supported |
| 11 | `MCID_MULTICAST` | `14` | `0x0` | `AEE_EBADPARM` / unsupported |
| 12 | `EXTENDED_MAP_SUPPORT` | `0` | `0x1` | HSV39 1 MiB-granularity extended mapping supported |
| 13 | `HANDLE_PRIORITY_SUPPORT` | `14` | `0x0` | Unsupported |
| 14 | `DSP_IMAGE_CONFIG` | `14` | `0x0` | Unsupported |
| 15 | `DSPQUEUE_SUPPORT` | `0` | `0x1` | `dspqueue` shared-memory async queues supported |
| 16 | `READONLY_IMPORT_BUFFER_SUPPORT` | `0` | `0x1` | Advertised by driver (see Section 4 for empirical transfer behavior) |

### 1.2 Power States (`DEFAULT` vs `PEAK`) on Live `HTP0`

| Mode | `HAP_power_set` `rc` | Q6 Core Clock | Measured Cal Clock | `cal_us` (1M loop) | VTCM 8th READ | UDMA DDR->VTCM (64-128M) |
|---|---:|---:|---:|---:|---:|---:|
| `DEFAULT` (before voting) | `0` (`dcvs=1`) | `1593 MHz` | `1593.6 MHz` | `2621.4 us` | `808.15 GB/s` | `~114.5 GB/s` |
| `PEAK` (`DCVS_v3` off + corners + `sysmon`) | `0` (`dcvs=0`) | **`2112 MHz`** | **`2112.0 MHz`** | `1977.5 us` | **`1068.01 GB/s`** | **`~143.7..153.1 GB/s`** |

- **`DCVS_v3` `latency > 1` trap**: Passing `latency = 1` in `HAP_power_set_DCVS_v3` fails with `0x8000040E` (`AEE_EBADPARM`) and leaves Q6 core clock stuck at `1593 MHz` even when `sysmon_set_dcvs_v3_protected_bus_corners(..., 1)` and `sysmon_set_ddr_perf_mode(..., 1)` succeed. Passing `latency = 100` (`> 1`) and `dcvs_option = 0` with `dcvs_enable = 0` unlocks **`2112.0 MHz`** (`+32.5%` frequency boost on battery) with `rc_dcvs=0`, `rc_prot=0`, `rc_ddr=0`.
- **Single-page `8 MiB` VTCM**: `HAP_compute_res_query_VTCM` and live multi/single-page acquisition probes both confirmed the full **`8192 KiB` (`1 x 8192K`)** is acquirable in a single contiguous page (`max_multi=8192K`, `max_single=8192K`).
- **L2 cache locking & L2TCM**: `HAP_query_total_cachelock()` / `HAP_query_avail_cachelock()` returned `-1` (`4294967295K`, unsupported); `crm_query_l2tcm()` returned `0K` (`crm_query_capability(1) = 0x4000001a`). Do not rely on CDSP L2 cache pinning; use **8 MiB VTCM** explicitly.
- **User-PD unresolved / 0-returning queries**: `qurt_hmx_try_lock` returned `-99` (weak symbol NULL), `HAP_power_get_hmx_core_clk_Freq` returned `0 Hz`, and `qurt_physmem_get_addr_width` / `HAP_mem_get_stats` returned `0` (`aw32=0 aw39=0 sid=0 heap=0/0M`). (`HAP_power_set_HMX(power_up=1)` itself succeeded with `rc_hmx=0`.)

### 1.3 Verified Low-Level ABI & Concurrency Traps (Zero-SDK Clean Room)

1. **Hexagon short-enum ELF ABI**: Both `hexagon-clang 19.0.07` and `zig clang 22.1.8` use `-fshort-enums` semantics on Hexagon ELF (`sizeof(enum) == 1` when enumerators fit in `0..255`). Structs like `HAP_power_request_t` (`120 B`, `type` = 1 B `@+0`, union `@+8`), `HAP_power_response_t` (`16 B`), and `HAP_power_dcvs_v3_payload` (`80 B`, `sleep_disable@+77`) corrupt silently if declared with `int`/`4 B` enums ([htp_cdsp_abi.h](../src/htp/htp_cdsp_abi.h)).
2. **`compute_res_vtcm_page_t` is `72 B`, NOT `64 B`**: It has `unsigned int block_size` + `unsigned int page_list_len` + `page_list[8]` (`64 B`) = **`72 B`**. Smaller buffers smash adjacent stack state on `HAP_compute_res_query_VTCM`.
3. **Cache-invalidation end-of-map PD fault**: Calling `qurt_mem_cache_clean(..., size + slop, QURT_MEM_CACHE_INVALIDATE, ...)` when `size` equals the full `remote_mmap` allocation (`256 MiB`) faults on the unmapped guard page beyond `size` and kills the CDSP User PD (`0x200` on all subsequent RPCs). Always pass exact mapped `<= len`.
4. **Shared-memory `--ring` response flush ordering**: On non-coherent shared buffers between Oryon CPU and Hexagon Q6, `&ring->resp` (`htp_ring_cache_clean`) **must** be flushed *before* `__atomic_store_n(&ring->resp_seq, cur_seq, __ATOMIC_RELEASE)` and cache-line 0 flush; flushing `resp` *after* publishing `resp_seq` lets the ARM64 polling loop observe the new `resp_seq` before dirty `resp` lines reach DRAM (symptom caught on `HTP_RING_PREFILL_FP16`: stale `892059` vs true `~65.8M` cycles).
5. **Hexagon UDMA `dstate=1` hardware descriptor completion writeback**: In `hexagon_udma_descriptor_type0_t` (word 1 bit 31), UDMA hardware sets `dstate = 1` (`HEXAGON_UDMA_DESC_DSTATE_COMPLETE`) in memory when a transfer finishes. Reusing static `g_chain_descs` templates across chains without restoring word 1 (`ds[k].w[1] = cfg_word` with `dstate=0`) fails/stalls subsequent transfers (`BENCH_EXIT=1` caught immediately when `sk_count=16..32, sn_count=192` reused descriptors `24-48x` per GEMV). Cache the chain `(chain_buf, bits2, use_bypass, cfg_word)` tuple per worker in `g_chain_cache` to skip redundant `memset` initialization, while unconditionally rewriting `ds[k].w[1] = cfg_word` in `htp_launch_udma_sk_batch` before `Q6_dmstart_A`.
6. **Hexagon v81 `Vqf32` zero-accumulator silicon erratum & sim-vs-silicon divergence (verified on `hexagon-sim v81 (0x0000cc81)` + live `X2E94100`)**:
   - `Q6_Vqf32_vmpy_VsfVsf(0.0f, s)` outputs `0x00000080` (`mant=0, exp=0x80`). Feeding that into `Q6_Vqf32_vadd_Vqf32Vqf32(0x00000080, 0x00000000)` produces **`0x400000e9`** (underflowed exponent `0x00 - 23 = 0xe9 = 233`); reversing operands yields `0x40000069`, and initializing accumulators to `0x00000001` or `0x00000080` yields `0x400000ea` / `0x40000069`.
   - **`hexagon-sim` vs silicon divergence**: `hexagon-sim v81` special-cases `0x400000e9` back to `0.0f` on `Q6_Vsf_equals_Vqf32`, whereas live **`X2E94100` silicon** converts `0x400000e9` literally to **`+2^106 = 8.11296384e+31` (`0x74800000`)**, which propagated into `SERVER_NPU_INT8_CHECK` (`L1 proj0` / `L3 proj1` hit exact `0x70adc750 = 2^106 / sqrt(128) * 0.06` when an INT8 `vrmpy` dot-product lane summed to `0`).
   - **Verified fix**: Keep `w->acc_vecs[0..15]` in canonical IEEE-754 **`Vsf`** (`0x00000000`) and accumulate via `Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(...), w->acc_vecs[...].v))` across all FP32 and INT8 kernels ([hexlight_htp_kernels.c](../src/htp/hexlight_htp_kernels.c)), plus `htp_sf_add` in `htp_reduce_vtcm_cols_hvx`. Verified bit-exact `0x00000000` across `0+0`, `2x 0`, `-5*0`, `5+0-5=0`, and live `HTP0` `SERVER_NPU_INT8_CHECK` (`nmse=1.10e-4`).
   - **Sprint 6 full audit**: The same `Vqf32` `0x400000e9` (`+2^106 = 0x74800000`) erratum re-triggered in Sprint 6 when unrolling `htp_op_dot_vecs_hvx` to 4 `Q6_V_vzero()` accumulators over `router_w` (which includes exact `0.0f` elements, corrupting `router_logits[0, 5, 6]`), and was eliminated repo-wide by removing every remaining `Q6_Vqf32_v(add|sub)_Vqf32Vqf32` accumulation across `src/htp/hexlight_htp_ops.c` (`0` remaining matches).
   - Note: `Q6_Vqf32_vadd_Vqf32Vsf(0x00000000, 0x00000000)` returns clean `0x00000000` (`htp_store_xc_bias_sum` and `tmp_buf[14]` remain immune).
7. **In-step atomic spin dispatch & pure-HVX INT8 prep (`hexlight_htp_infer.c`, `hexlight_htp_kernels.c`)**:
   - Replacing per-op `qurt_anysignal_set`/`wait` wakeups and per-op `qurt_hvx_lock`/`unlock` inside an inference step with step-scoped `qurt_hvx_lock` + atomic `job_gen`/`pending` spin-wait (`htp_inf_worker_spin_loop`), hoisting `v_bias_sum` out of the `sk` loop (`htp_store_xc_bias_sum`), overlapping UDMA chains across `sn` boundaries, vectorizing `htp_prepare_x_kvecs_i8_sk` in pure HVX (`htp_prep_i8_blk` + `vpacke`/`vdeal`/`vshuff`), and enabling parallel `shared_xc` across `i8` cut 4-layer full-geometry `Qwen4` step latency **68x** vs Sprint 1 (`240.62 ms -> 3.53 ms` FP32; `10.38 ms -> 3.99 ms` INT8 on battery).
8. **Hexagon v81 HVX instruction-slot pairing & Sprint 5 micro-kernel idioms (`hexlight_htp_kernels.c`, `hexlight_htp_ops.c`)**:
   - **Single-slot vs dual-slot multipliers**: `Q6_Vw_vmpyie_VwVuh` and `Q6_Vw_vdmpyacc_VwVhVh_sat` occupy `CVI_VX_DV` (1/packet), whereas `Q6_Vw_vdmpy_VhVh_sat`, `Q6_Vuw_vrmpy_VubRub`, and `Q6_Vw_vrmpy_VubVb` occupy `CVI_VX` (2/packet), and `Q6_Vw_vadd_VwVw` executes on `CVI_VA` (`SLOT0123`). Replacing `vdmpyacc` with `vadd(iacc, vdmpy(x, y))` cuts `vdmpy` issue slots in half (`16 -> 8` packets) and is bit-exact (`0` diffs across all `65,536` `mul1` inputs since `|sum_16| <= 534.7M < INT32_MAX`). Note that `vrmpyacc` (`CVI_VX_DV`) still blocks `vrmpy` dual-issue on one port, whereas unaccumulated `vrmpy_VubVb + vadd_VwVw` dual-issues cleanly.
   - **Word-boundary `htp_merge16` extraction**: Precomputing `Q6_Vh_vshuffe_VhVh(wa, Q6_Vuw_vlsr_VuwR(wb, 16))` (`2` `SLOT0123` ops once per 32-bit boundary) replaces every `(wa<<s)|(wb>>(32-s))` pair with a single `vlsr(m, 16-s)` (`CVI_VS`, `SLOT01`), eliminating half of the shift/OR instructions and scalar register reloads (`~30-40%` loop packet reduction across `b5`, `b6`, and `b8` with `0` spills via lazy word loads on `b5`).
   - **Unsigned `uint8` `vrmpy` + quantized-`x` bias cancellation**: Using unsigned `Q6_Vub_vasr_VuhVuhR_sat(p13, p02, 2)` (with `p02 = vshuffe(b2, b0)` and `p13 = vshuffe(b3, b1)` producing exact `[0,1,2,3,...]` lane order) + `Q6_Vw_vrmpy_VubVb` eliminates `32` `vsub(509)` and `32` scalar `vasr` shifts per 16 rows. Crucially, computing `x_bias` from the **clamped quantized `q` sum** (`HTP_EXL3_I8_BIAS_RATIO = (B_MUL1 + 1.5 * C_MUL1) / C_MUL1_4X`, avoiding FP32 `x` error `127 * eps_x`) improves INT8 accuracy (`nmse = 7.63e-5..1.05e-4`) while making `INT8` (`3.05 ms` / `28.26 tok/s`) **faster than FP32** (`3.26 ms` / `26.54 tok/s`).
   - **Folded `htp_reduce_vtcm_cols_hvx` & HVX LM-head argmax**: Interleaving `htp_sf_add(v, vror(v, 64))` inside each `vshuff(-4/-8/-16/-32)` stage and hoisting bias reduction outside the `16`-row loop halves `htp_reduce_vtcm_cols_hvx` from `202 -> 90` packets (`0` spills), while vectorizing greedy LM-head argmax (`htp_op_argmax_range_hvx`, `2` loop pkts/32 logits) cuts `lm_head` cycles by `1.41x..1.65x`.
9. **Sprint 6 v81 UDMA Descriptor Placement, Uncached VTCM Scalar Stall, & `vextract` Quirks (`hexlight_htp_kernels.c`, `hexlight_htp_ops.c`)**:
   - **UDMA descriptors cannot live in VTCM**: Issuing `Q6_dmstart_A` on descriptors located in VTCM faults the worker (`dsp_rc=0x8000040d`). Keep descriptor rings in L2/DDR `.bss`, pack `union htp_hw_desc0_u` and `union htp_op_desc_u` to `32 B` inside `64 B`-aligned arrays to halve `Q6_dccleana_A` flushes, and issue a single Type 1 2D UDMA descriptor (`desctype=1`, `1` `dccleana`) whenever `batch_len > 1` and `src_stride = full_sn_count * st_bytes <= 65535 B`.
   - **Uncached VTCM scalar `memw` stall (`~116 cyc/load`)**: Indexing `kn_b`/`qn_b` via scalar `memw` from uncached VTCM inside hot HVX GDN loops degraded `GDN_COMPUTE` `7.9x` (`77,890 -> 616,588` cycles). Staging normalized `q`/`k` into `128 B`-aligned L1D `.bss` (`g_gdn_qk_l1`, written via HVX in `htp_op_gdn_prep_qk`) and replacing the VTCM store-to-scalar-load in `htp_op_hsum_vec_f32` with `Q6_R_vextract_VR(v, 0)` collapsed `GDN_POST` `6.16x` (`186,034 -> 30,219` cycles) and total `GDN_HEADS` `1.86x` (`353K -> 189,584` cycles).

---

## 2. Memory-Island Hierarchy (CPU vs VTCM vs NPU L2 vs SLC vs DDR)

All rates below are measured **on battery power** (`PEAK` NPU = `2112.0 MHz`, CPU = `18` Oryon cores):

### 2.1 CPU Island vs CDSP `DDR_CACHED` & `DDR_UNCACHED` Working-Set Sweep

| Working Set | CPU 1th RD | CPU 18th RD | CPU 18th WR | NPU 8th HVX Hot (`CACHED`) | NPU 8th HVX Inval (`CACHED`) | NPU 8th UDMA Bypass (`CACHED`) | NPU 8th HVX Hot / UDMA BP (`UNCACHED`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `64 KiB` | `143.89` | `439.90` | `129.58` | `428.82` | `465.45` | `123.87` | `428.96` / `101.33` |
| `256 KiB` | `122.91` | `649.14` | `423.50` | `461.18` | `459.21` | `150.93` | `460.28` / `149.33` |
| `1 MiB` | `121.27` | **`743.41`** | `468.65` | **`481.52`** | **`483.78`** | `152.56` | `455.74` / `151.32` |
| `2 MiB` | — | — | — | **`55.39`** (cliff!) | **`55.34`** | `148.61` | `55.23` / `154.42` |
| `4 MiB` | `116.59` | `706.33` | **`559.53`** | `54.94` | `55.12` | `152.29` | `54.57` / `148.96` |
| `8 MiB` | — | — | — | `47.72` | `47.74` | `149.69` | `46.67` / `152.03` |
| `16 MiB` | `80.69` | `563.35` | `442.56` | `40.66` | `39.57` | **`153.06`** | `37.85` / `146.25` |
| `32 MiB` | `80.57` | `447.54` | `407.09` | `36.12` | `35.22` | `150.18` | `35.20` / `150.27` |
| `64 MiB` | `76.03` | `212.36` | `151.39` | `35.29` | `35.22` | `143.23` | `35.24` / `144.84` |
| `128 MiB` | — | — | — | `36.12` | `35.33` | `144.20` | — |
| `256 MiB` | `72.27` | `143.77` | `77.33` | `36.14` | `35.34` | `143.67` | — |

- **CDSP L2 Cache Size = `1 MiB`**: NPU HVX bandwidth collapses **8.7x** from **`483.78 GB/s` (`1 MiB`) -> `55.34 GB/s` (`2 MiB`)**. Notice that even at `1 MiB` on `DDR_UNCACHED`, HVX reads `447-455 GB/s` inside Q6 L2 (unless explicitly invalidated or bypassed).
- **SoC / SLC Tiers**:
  - **CPU L1/L2 Island (`<= 4 MiB`)**: `18th` read peaks at **`743.41 GB/s`** (`1 MiB`), write peaks at **`559.53 GB/s`** (`4 MiB`), `1th` read `116.6..143.9 GB/s`.
  - **CPU Shared L2/L3/SLC (`16..32 MiB`)**: `18th` read `447.5..563.4 GB/s`, `1th` drops `116.6 -> 80.7 GB/s`.
  - **NPU SLC Tier (`2..8 MiB` vs `64..256 MiB`)**: On `PEAK` (`2112 MHz`), `udma_bp` stays at **`148.6..153.1 GB/s` (`256 KiB .. 32 MiB`)** and drops slightly to **`143.2..144.2 GB/s` (`64..256 MiB`)**. (On `DEFAULT` `1593.6 MHz`, the `8 MiB -> 16 MiB` cliff was larger: `142.47 -> 114.54 GB/s`.)
  - **CPU <-> NPU SLC Sharing (`PROBE_CPU_NPU_SLC`)**: After warming on `18` Oryon cores, NPU `8th` HVX measured `52.34 GB/s` (`4 MiB`), `39.95 GB/s` (`16 MiB`), `39.75 GB/s` (`32 MiB`) vs `36.12 GB/s` cold at `32 MiB` — only a minor `~10%` warm effect, NOT an L2-speed cross-agent island.
- **CPU `rpcmem` Cached vs Uncached (`64 MiB`, `18th`)**:
  - `RPC_CACHED_RD = 207.39 GB/s`, `RPC_CACHED_WR = 150.35 GB/s` (matches `VirtualAlloc`).
  - `RPC_UNCACHED_RD = 103.15 GB/s`, **`RPC_UNCACHED_WR = 12.97 GB/s`** (**11.6x slower CPU writes!**), while NPU UDMA gets zero benefit (`~144 GB/s` on both). Always use `RPCMEM_FLAG_CACHED`.

### 2.2 VTCM Island (`8 MiB` On-Die Scratchpad at `2112.0 MHz`)

| Operation | 1 Thread | 2 Threads | 4 Threads | 8 Threads | Notes |
|---|---:|---:|---:|---:|---|
| HVX `READ` (128B seq) | `134.99 GB/s` | `269.85 GB/s` | `538.71 GB/s` | **`1068.01 GB/s`** | Linear `8x` scaling (`1.068 TB/s`!) |
| HVX `COPY` (128B seq) | `134.93 GB/s` | `268.87 GB/s` | `535.64 GB/s` | `486.59 GB/s` | Saturates past 4 threads on R+W port |
| `UDMA_COPY` (VTCM->VTCM) | — | — | `167.16 GB/s` | — | Dedicated DMA vs `535.6 GB/s` HVX copy |

**VTCM Bank-Conflict Cliff (`8` threads HVX `READ`)**:

| Stride | Measured BW | Degradation vs 128B |
|---:|---:|---:|
| `128 B` | **`1058.63 GB/s`** | `1.00x` |
| `256 B` | `542.65 GB/s` | `1.95x` slower |
| `512 B` | `295.62 GB/s` | `3.58x` slower |
| `4096 B` | **`139.84 GB/s`** | **`7.57x` slower (severe bank conflict!)** |

**Rule**: Keep HVX VTCM accesses sequential / `128 B`-interleaved; NEVER walk VTCM columns at `512 B` or `4096 B` strides!

---

## 3. UDMA & HVX Transfer-Size, Bypass, Alignment, Chain, & Thread Cliffs

### 3.1 UDMA 1D `DDR -> VTCM` Chunk Sweep (`Coherent` vs `srcbypass=1`)

| Chunk Bytes | `th=1` Coherent (`GB/s`) | `th=1` Bypass (`GB/s`) | `th=8` Coherent (`GB/s`) | `th=8` Bypass (`GB/s`) | Bypass / Coh (`8th`) |
|---:|---:|---:|---:|---:|---:|
| `512 B` | `0.69` | `0.72` | `6.59` | `7.22` | `1.10x` |
| `1 KiB` | `1.63` | `1.63` | `13.05` | `13.36` | `1.02x` |
| `2 KiB` | `3.02` | `2.95` | `18.47` | **`26.62`** | `1.44x` |
| `2560 B` | `3.38` | `3.41` | `19.26` | `35.79` | `1.86x` |
| `3072 B` | `4.27` | `4.35` | `24.43` | `41.77` | `1.71x` |
| `4 KiB` | `5.58` | `5.53` | `26.53` | `51.84` | `1.95x` |
| `8 KiB` | `10.56` | `10.30` | `33.01` | **`90.62`** | **`2.75x`** |
| `16 KiB` | `15.00` | `18.86` | `33.19` | **`140.08`** | **`4.22x`** |
| `32 KiB` | `20.31` | `35.18` | `33.70` | `145.43` | `4.32x` |
| `64 KiB` | `23.28` | `51.55` | `33.95` | `150.02` | `4.42x` |
| `128 KiB` | `25.45` | `69.02` | **`34.00`** (cap) | **`151.83`** (peak) | **`4.47x`** |
| `256 KiB` | `29.83` | `91.11` | `33.68` | `148.02` | `4.39x` |
| `512 KiB` | `29.85` | **`103.03`** | `31.81` | `148.00` | `4.65x` |

1. **Coherent L2-snoop ceiling (`~34 GB/s`)**: `srcbypass=0` (`L2`-coherent) hard-caps at `34.00 GB/s` across `8` threads.
2. **Bypass (`srcbypass=1`) explodes at `>= 16 KiB`**: `16..512 KiB` hits **`140..151.8 GB/s`** (`~4.4x` faster than coherent). Single-thread DMA needs **`512 KiB` chunks** (`103.0 GB/s`) to saturate; **`8` threads hit `140 GB/s` already at `16 KiB`**.

### 3.2 Small-Tile Mitigation: Descriptor Chaining (`chain=8`) & 2D UDMA (`Type 1`)

Individual `EXL3` super-tile weights are only `2560 B` (`2.5 bpw`), `3072 B` (`3.0 bpw`), or `4096 B` (`4.0 bpw`). Issuing one `dmstart`+`dmwait` per tile wastes `70%` of DRAM bandwidth (`35..53 GB/s`), whereas chaining `8` descriptors (`d0.next`) or using `2D` (`desctype=1`) restores full bus speed:

| Tile Width | `1D` Unchained (`ch1`) | `1D` Chained (`ch8`) | `2D` ROI (`h=16, stride=2*w`) |
|---:|---:|---:|---:|
| `2560 B` | `34.76 GB/s` | **`134.82 GB/s`** (`3.88x`) | **`129.13 GB/s`** |
| `3072 B` | `42.41 GB/s` | **`148.67 GB/s`** (`3.51x`) | **`149.36 GB/s`** |
| `4096 B` | `53.42 GB/s` | **`153.08 GB/s`** (`2.87x`) | **`154.75 GB/s`** (peak overall!) |

### 3.3 Alignment & Write Symmetry Cliffs (`8` threads)

- **Alignment (`64 KiB` chunks, `PROBE_ALIGN`)**:
  - `srcbypass=1`, page/`>= 256 B` aligned (`flags=0x1`): **`141.92 GB/s`**
  - `srcbypass=1`, **128 B offset (`flags=0x11`)**: **`118.34 GB/s`** (**`-16.6%` penalty!** Bypass engines favor **256 B alignment**.)
  - Coherent, 128 B offset (`flags=0x10`): `30.15 GB/s`
- **DDR Writes (`64..128 MiB`, `PROBE_DDR_WRITE`)**:
  - `HVX DDR write = 65.53 GB/s` (`~1.8x` faster than HVX DDR read)
  - `UDMA coherent write = 111.60 GB/s` (`3.3x` faster than coherent UDMA read!)
  - `UDMA bypass write = 140.52 GB/s` (`dstbypass=1`)

### 3.4 HVX DDR Thread Scaling & `Q6_l2fetch_AP` (`64 MiB` invalidated)

| HVX Threads | `no_l2f` (`GB/s`) | `with_l2f` (`GB/s`) | Observation |
|---:|---:|---:|---|
| `1` | `10.67` | `10.27` | Single-thread DRAM miss latency bound |
| `2` | `21.94` | `20.33` | `2x` scaling |
| `4` | `34.62` | `34.55` | Still below single UDMA bypass |
| `6` | `37.50` | `38.80` | — |
| `8` | `39.44` | `48.84` | `l2fetch` `+24%` |
| `10` | `49.36` | `49.72` | Time-sliced / SMT across 8 HVX contexts still adds misses-in-flight |
| **`12`** | **`58.76`** | **`73.83`** | Peak HVX direct DDR read (`l2fetch` `+25.6%`, still `< 0.5x` UDMA bypass!) |

Even at 12 threads + `l2fetch` (`73.83 GB/s`), direct HVX DDR streaming achieves **less than half** of chained/2D/bypass UDMA (`151.8..154.75 GB/s`). Notice also that all `12` Q6 HW threads can hold `qurt_hvx_lock` without failing (`QURT_EOK`), overlapping stall cycles when streaming from DDR, whereas pure VTCM compute saturates linearly at **8 threads** (`1.068 TB/s`).

---

## 4. Addressing Ceilings, Heaps, & Zero-Copy Paths

| Probe | Outcome | Measured Numbers / Limits |
|---|---|---|
| `rpcmem` Heaps (`SYSTEM=25, CONTIG=22, TCM=26, SECURE=9`) | All 4 `ptr=1`, `mmap_rc=0x0` | `fd=76..77` mapped at `64 KiB` |
| **32-bit `FASTRPC_MAP_FD` VA Ceiling** | Stops at chunk 8 with `0x200` | **`7 x 512 MiB = 3584 MiB (3.5 GiB)` hard limit** |
| **`FASTRPC_MAP_FD_DELAYED` Session Limit** | Stops at chunk 8 (`0x200`) on WoS | **`7 x 512 MiB = 3584 MiB (3.5 GiB)`** per session (`0x200`) |
| **`HAP_mmap2` / `HAP_munmap2` Sliding Window** | **`7/7` verified** checksums | Reuses **exact same 32-bit VA (`0xda400000`)** across distinct backing buffers (`pa=0x0e2a400000` vs `0x0eea400000`); **`mmap = 12.7..14.5 us`**, `munmap = 21.7..25.9 us` per `512 MiB` window! |
| **HSV39 `EXTENDED_MAP` (`2 MiB`)** | **Supported (`rc=0`)!** | `rc18=0x0 rc17=0x0 dsp_rc=0x0 va=0x100000000` (fails `64 KiB` with `rc=14` due to **1 MiB page granularity**!) |
| **`VirtualAlloc` + `FASTRPC_ATTR_IMPORT_BUFFER \| READ_ONLY`** | RPC `rc=0` but zeroed / `0 GB/s` | `has_fn=1 ok=1 head=0x0000000000000000 gb_s=0.00` — did not deliver host buffer contents; use `rpcmem` `fd` mapping! |

---

## 5. Milestone 4 (`Qwen4-35B-A3B`) Concrete Hardware Design Rules

1. **Power & Clocks**: Initialize `HAP_power_set_DCVS_v3` with `dcvs_enable = 0`, `dcvs_option = 0`, **`latency = 100` (`> 1` required — `latency=1` rejects with `0x8000040E`!)**, `TURBO_PLUS..MAX` corners, `sysmon_set_dcvs_v3_protected_bus_corners(..., 1)`, and `sysmon_set_ddr_perf_mode(..., 1)` to guarantee **`2112 MHz`** core and peak bus even on battery.
2. **VTCM Workspace (`8 MiB` single page)**: Request up to `8 MiB` (`1 x 8 MiB` single contiguous page verified) instead of only `1 MiB`. With **`1.068 TB/s`** (`8` threads) and zero L2-eviction cliffs, keep hot activations, FP32 partial accumulators, scales, and ping-pong DMA staging permanently inside VTCM.
3. **Never Stride VTCM at `256/512/4096 B`**: Lay out VTCM tiles for **128 B contiguous vector loads** (`1058 GB/s`); `4096 B` strides suffer a **7.6x bank-conflict penalty (`139.8 GB/s`)**.
4. **Always Stream Weights via Bypass UDMA (`srcbypass=1`), 256 B Aligned, Chained or 2D**:
   - Coherent UDMA (`34 GB/s`) and direct HVX DDR (`40..74 GB/s`) leave **`2..4.5x`** bandwidth on the table.
   - Use **`256 B`-aligned** `src` offsets in `rpcmem` (`128 B` misalignment costs **`-16.6%`**, `141.9 -> 118.3 GB/s`).
   - Chain **`>= 8` descriptors** (`d0.next`) or issue **2D ROI (`Type 1`)** transfers for `2560/3072/4096 B` EXL3 super-tiles so effective DRAM bandwidth hits **`134.8..154.8 GB/s`** instead of `35..53 GB/s`.
5. **Use `RPCMEM_FLAG_CACHED`, Never Uncached**: Host writes to uncached `rpcmem` collapse `11.6x` (`150.4 -> 13.0 GB/s`), while cached `rpcmem` gives UDMA bypass its full `143..155 GB/s`. Flush host-written control/ring structs cleanly (`ring->resp` before `resp_seq` release).
6. **Worker Partitioning**: Partition VTCM compute strictly across **`8` workers** (matching the 8 HVX contexts for `1.068 TB/s` VTCM peak and avoiding `8th COPY` saturation). Never trigger `qurt_mem_cache_clean(..., INVALIDATE)` beyond exact mapped bounds (`+256 B` overruns into an unmapped page and resets the PD).
7. **>4 GiB Model Memory Strategy (`10.5..16.3 GiB` `Qwen4-35B-A3B`)**: Because a single FastRPC PD hits a **`3584 MiB` (`7 x 512 MiB`) ceiling** on both `FASTRPC_MAP_FD` and `FASTRPC_MAP_FD_DELAYED` per session on WoS:
   - Keep active layer slabs / hot spine inside `< 3.5 GiB` mapped pools, OR shard across `<= 3.5 GiB` per PD / swap/re-register slabs, and use **`HAP_mmap2`/`HAP_munmap2`** (`13 us` per `512 MiB` sliding window, reusing VA `0xda400000`) when sliding `32-bit`-addressable weight windows over registered `fd`s (or >= `2 MiB`-aligned HSV39 `EXTENDED_MAP` where DMA descriptors handle 64-bit addresses). Do NOT rely on `VirtualAlloc` + `FASTRPC_ATTR_IMPORT_BUFFER | READ_ONLY` without separate verification (`head=0x0` observed).
