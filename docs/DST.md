# Deterministic Simulation Testing (`DST`) Architecture

Following TigerStyle, `hexlight` treats simulation and fault injection as core deliverables, not
afterthoughts. Hardware bugs, numerical edge cases, VTCM budget overflows, and alignment violations
must be reproducible from a single 64-bit integer seed without requiring live NPU hardware.

## 1. Design Principles

1. **Single-seed determinism**:
   - All test generation uses a self-contained SplitMix64 PRNG (`src/core/prng.hpp`).
   - Output digests (`FNV-1a` over normalized outputs, oracle residuals, and simulation stats)
     depend only on `--seeds` and match bit-for-bit (`0xdc6878cdec10f047` at `256` seeds) across
     `ftlc` (`x64-linux` / `x64-windows` `-O0` & `-O3`) and LLVM `clang++` (`arm64` with
     `-ffp-contract=off`).
2. **Paired independent implementations (Oracle vs Super-Tile HVX Model)**:
   - The FP64 reference oracle (`exl3_reference_gemv_f64`) decodes directly from raw HuggingFace
     `[K / 16, N / 16, 8 * bits2]` `uint16` trellis buffers.
   - The simulator (`npu_sim_exl3_gemv`) operates strictly on repacked `128 x 64` HTP super-tiles,
     performing lossless `raw -> htp` repack, alignment validation, VTCM capacity accounting,
     and simulated HVX word-lane vector evaluation (`SIM_MODE_HVX_FP32` and `SIM_MODE_HVX_INT8`).
3. **Zero dynamic memory**:
   - All tensors, raw tiles, packed super-tiles, and activations allocate out of a single 16 MiB
     static BSS `Arena` that rewinds and re-zeros between every seed iteration.
4. **Mandatory negative controls (fault injection)**:
   Every DST run must verify both positive execution AND fail-closed rejection across four faults:
   - `FAULT_SPOIL_WEIGHT_BIT`: XOR bit flip in packed super-tile must be caught by the FP64 oracle
     (`nmse > nmse_limit`).
   - `FAULT_VTCM_OVERFLOW`: Shrinking simulated VTCM capacity below working-set demand must return
     `STATUS_VTCM_EXHAUSTED`.
   - `FAULT_UNALIGNED_TILE`: Passing an unaligned packed tile pointer must return
     `STATUS_ALIGNMENT_ERROR`.
   - `FAULT_BAD_BITS2`: Passing an unsupported `bits2` bitrate (e.g. `3`, `9`, `15`) must return
     `STATUS_INVALID_BITS2`.

## 2. Running DST

- Local (ARM64 Clang 22.1.8 or FTLC):
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts/build-dst.ps1
  ```
- Linux FTLC (`0.4.24`):
  ```sh
  ftlc -std=c++23 -O3 -Wall -Wextra -Werror --facts=build/facts.json src/exl3/exl3_codec.cpp src/qwen4/qwen4_plan.cpp src/sim/npu_sim.cpp src/dst/dst_main.cpp -o build/hexlight_dst
  ./build/hexlight_dst --seeds 256 --qwen4-plan
  ```
- UB sanitizer check (FTLC `-fsanitize=undefined`):
  Runs `32` seeds at `-O0` to catch signed overflow, out-of-bounds shifts, or null dereferences.
