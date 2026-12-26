# EXL3 (`mul1`) Format Specification & Hexagon v81 Super-Tile Layout

`hexlight` standardizes exclusively on **EXL3 (`mul1` codebook)** with 128-wide Hadamard
rotations (`H_128`). Keeping a single parameterizable quantization format eliminates format
proliferation while supporting fractional half-bit rates across `Qwen4-35B-A3B` layers.

## 1. Supported Bitrates (`bits2`)

`bits2` denotes `2 * bits_per_weight`:

| `bits2` | Average `bpw` | HF `16x16` words (`u16`) | `hexlight` `128x64` super-tile bytes |
|---:|---:|---:|---:|
| `4` | `2.0` | `32` | `2048` (`16` HVX vectors) |
| `5` | `2.5` | `40` | `2560` (`20` HVX vectors) |
| `6` | `3.0` | `48` | `3072` (`24` HVX vectors) |
| `7` | `3.5` | `56` | `3584` (`28` HVX vectors) |
| `8` | `4.0` | `64` | `4096` (`32` HVX vectors) |
| `10` | `5.0` | `80` | `5120` (`40` HVX vectors) |
| `12` | `6.0` | `96` | `6144` (`48` HVX vectors) |
| `14` | `7.0` | `112` | `7168` (`56` HVX vectors) |
| `16` | `8.0` | `128` | `8192` (`64` HVX vectors) |

Every `bits2` uses **zero padding bytes** in the super-tile payload:
`supertile_bytes = 512 * bits2`.

## 2. Exact `mul1` Codebook & Trellis Decode

For each `16x16` sub-tile indexed sequentially at position `j in 0..255`:

- **Even `bits2` (`K = bits2 / 2`)**: each step consumes `K` bits, `end[j] = (j + 1) * K`.
- **Odd `bits2` (`Ka = bits2 / 2`, fractional mask `0xAAAAu`)**: columns alternate `Ka` and
  `Ka + 1` bits per weight (`d = Ka + ((0xAAAAu >> (j & 15)) & 1)`), averaging `(2 * Ka + 1) / 2`
  bpw over every 16 weights.
- **16-bit trellis state window**: `start = (end[j] - 16) mod (128 * bits2)` produces a 16-bit
  unsigned state `st in 0..65535` across the wrap-around `4 * bits2` `u32` word buffer.
- **Output permutation**: `tensor_core_perm[j]` maps index `j` into row-major `[16, 16]` tile
  coordinates (`t = j / 8` selects an `8`-element `2x1` quadrant pair, `(r0, c0)`).

Given `st`:

```text
h    = (uint32_t)st * 0x83DCD12Du
bsum = (h & 255) + ((h >> 8) & 255) + ((h >> 16) & 255) + ((h >> 24) & 255)
```

Two exact evaluation paths derive from `bsum`:

1. **Exact FP32/FP16 decode** (`SIM_MODE_HVX_FP32` and live Hexagon v81 HVX spike):
   ```text
   vf = (1024 + bsum) * 0.00676727294921875f - 10.3828125f
   w  = f16_to_f32(f32_to_f16_rtne(vf))
   ```
2. **INT8 fast decode** (`SIM_MODE_HVX_INT8` / `vrmpy` path):
   ```text
   q_i8 = clamp((int32_t(bsum) - 509) >> 2, -128, 127)
   w_i8 = (float)q_i8 * 0.027069091796875f
   ```

## 3. Hadamard Layer Equation (`H_128`)

With per-channel scales `suh[K]` and `svh[N]`, each linear projection represents:

```text
W[k, n] = suh[k] * (H_128 * T * H_128)[k, n] * svh[n]
```

And forward GEMV evaluates:

```text
x_rot = H_128(suh * x)
y_pre = T^T * x_rot
y     = svh * H_128(y_pre)
```

where `H_128` is the normalized 7-stage Fast Walsh-Hadamard Transform (`1 / sqrt(128)` =
`0.08838834764831845f`, self-inverse: `H_128(H_128(v)) == v`).

## 4. `hexlight` `128 K x 64 N` HVX Super-Tile Layout

HuggingFace EXL3 checkpoints store `trellis` as `[K / 16, N / 16, 8 * bits2]` `uint16` words.
`hexlight` losslessly regroups `8 x 4 = 32` adjacent `16 x 16` tiles into a `128 K x 64 N`
super-tile matching the 32 `uint32` lanes of a 128-byte Hexagon HVX vector:

```text
Layout: [K / 128][N / 64][w in 0 .. 4*bits2 - 1][lane in 0 .. 31] (uint32_t)
  lane = kt * 4 + nt    (kt in 0..7 covers K0..K0+127; nt in 0..3 covers N0..N0+63)
```

Why this layout fits Hexagon v81 natively:
- One DMA transfer fetches one contiguous `512 * bits2` byte super-tile aligned to `128` bytes.
- Loading vector `w` gives word `w` for **all 32 `16x16` tiles simultaneously** with zero gather
  instructions or bank conflicts.
- `exl3_repack_raw_to_htp` and `exl3_unpack_htp_to_raw` are exact inverses, verified losslessly
  across all 9 bitrates in DST.
