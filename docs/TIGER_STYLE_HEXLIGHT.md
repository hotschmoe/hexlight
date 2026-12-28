# TigerStyle Enforcement in `hexlight`

The verbatim official TigerBeetle specification lives in [TIGER_STYLE.md](TIGER_STYLE.md).
Every C/C++ file in `hexlight` treats that document as normative engineering law and enforces it
both statically (via [check_tigerstyle.py](../scripts/check_tigerstyle.py))
and via the compiler (FTLC `--facts` + `-Wall -Wextra -Werror` + `-fsanitize=undefined`).

## Concrete Rules for C++23 (FTLC / Clang) and Hexagon C

1. **Zero external dependencies**:
   - Pure-core code (`src/core/`, `src/exl3/`, `src/qwen4/`, `src/sim/`, `src/safetensors/`)
     depends only on freestanding C++ headers (`<cstdint>`, `<cstring>`). No `<vector>`,
     `<string>`, `<cmath>`, exceptions, RTTI, or CMake.
   - Host CLI/tools (`src/dst/`, `src/tools/`) may use `<cstdio>` and `<cstdlib>` only for CLI args
     and stdout/file I/O.
   - The Hexagon v81 DSP kernel (`src/htp/`) uses only standard Qualcomm Hexagon SDK headers and C.
   - The Windows ARM64 FastRPC HAL (`src/hal/`) uses only `<windows.h>`, Qualcomm SDK `remote.h` /
     `AEEStdDef.h` types, and C/C++ standard runtime.

2. **Static allocation only**:
   - All engine buffers live in fixed-size static arenas (`Arena`) allocated once at process startup.
   - `malloc`, `calloc`, `realloc`, `free`, `new`, `delete`, `std::vector`, and `std::string` are
     banned across `src/core/`, `src/exl3/`, `src/qwen4/`, `src/sim/`, `src/safetensors/`,
     `src/dst/`, and `src/htp/`.
   - FTLC `--facts` verification fails the build if any pure-core function reports `allocates != null`,
     `may_throw != null`, or `syscall != null`.

3. **Explicit integer widths**:
   - Use `u8`, `u16`, `u32`, `u64`, `i8`, `i16`, `i32`, `i64`, `f32`, `f64` in C++ and fixed-width
     `<stdint.h>` types (`uint8_t`, `uint16_t`, `uint32_t`, `uint64_t`, `int32_t`) in Hexagon C.
   - `size_t` and `ssize_t` are banned in pure-core sources.

4. **Control flow and bounds**:
   - No recursion anywhere.
   - Every loop has an explicit, verifiable upper bound.
   - Hard maximum of **70 physical lines per function** and **100 columns per line**.

5. **Assertions as a first-class invariant gate**:
   - Target a minimum average of **2 assertions per function** via `HL_ASSERT(...)`.
   - Never compile assertions out in release builds; core `HL_ASSERT` traps on violation.
   - Split compound assertions into separate `HL_ASSERT(a);` and `HL_ASSERT(b);` statements.
   - Assert both positive space (valid preconditions/postconditions) and negative space
     (out-of-bounds, misalignment, invalid bitrates, corrupted payloads).
   - Pair independent implementations (e.g., raw HF tile FP64 oracle vs HTP super-tile simulator and
     live Hexagon v81 HVX execution).

6. **Naming & comments**:
   - `snake_case` for functions, variables, and file names; big-endian units/qualifiers last
     (`capacity_bytes`, `vtcm_peak_bytes`, `latency_us`, `nmse_limit`).
   - Full-sentence comments with a capital initial letter and a trailing period, explaining *why*.
