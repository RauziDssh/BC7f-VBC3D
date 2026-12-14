# BC7f-VBC3D

### Real-Time Analytical Volume Block Compression

An experimental GPU-based volume compression framework inspired by Richard Geldreich's **BC7f** analytical encoding, extending its principles to **3D voxel blocks**, **low-rank spatial control grids**, and **GPU-resident adaptive sparse compression**.

![BC7f-VBC3D Overview](docs/images/showcase_method_overview.png)

> **TL;DR (256³ RGBA8 = 64.0 MiB, NVIDIA GeForce RTX 5070 Ti)**
> - **128:1 Fixed-Rate (`M11 CG 8³/2³`)**: **0.50 MiB**, **0.096 ms** optimized GPU encode (**696.9 GB/s**, **4.03×** faster than E0's 0.387 ms), **54.8–55.0 dB** PSNR (outperforming 4:1 BC7's 54.0 dB at 1/32 the footprint).
> - **16:1 Fixed-Rate (`M8 CG 4³/2³`)**: **4.00 MiB**, **0.055 ms** optimized GPU encode (**22.7×** faster than E0's 1.250 ms; **0.726 ms / 739 GB/s** at `512³`), **59.3–59.9 dB** PSNR (**+1.8 dB** over ASTC 3D 4×4×4 and **+5.0 dB** over ZFP CUDA RGBA 2 bpp).
> - **146:1 Effective Adaptive (`M12 Adaptive 8³`)**: **0.44 MiB** (including 256 KiB metadata), **0.229 ms** optimized GPU encode (**1.91×** faster via shared P1 evaluation + `FitCache`), **0 CPU readback** via GPU Blelloch Prefix Sum, continuously tunable from **45 dB (170:1)** to **63.6 dB (8.0:1)**.

---

## Key Features

- **100% GPU-Resident Real-Time Pipeline**: Dynamic volume generation, analytical encoding, variable-length packing, decoding, raymarching, and quality evaluation all execute in VRAM with **zero CPU readback**.
- **Up to 128:1 Fixed-Rate Compression**: 3D Control Grid codecs (`M8`–`M11`) compress 4³ and 8³ RGBA8 blocks down to **16–72 bytes/block** (0.25–2.0 bpp).
- **Up to 145:1+ Effective Adaptive Compression**: `M12 Adaptive & Sparse 8³` dynamically chooses among 7 per-block representations (0 B Empty → 4 B Constant → 16/35/72 B Control Grids → 256 B Subdivided VBC3D → 2048 B Raw) with GPU Blelloch Prefix Sum compaction.
- **Analytical Encoding with Zero-Gram Projected PCA & Separable Least Squares**: Single-pass Kronecker-separable projection ($H = W^T X$, $Y^* = G^{-1}H$), zero-Gram-multiply projected weighted PCA ($C = Y_c^{*T} H_c$), exact orthogonal analytical reconstruction error ($E(Y_q) = E_{\min} + \langle \Delta Y, G\Delta Y\rangle_w$), and 1-thread-per-block / wave-specialized GPU kernels achieving up to **697–739 GB/s** encode throughput.
- **Random-Access Direct Rendering & SW-to-HW Decoding**: Toggle seamlessly between **Direct Decode** (zero expansion buffer, raymarching straight from compressed blocks) and **SW Decode → Hardware `Texture3D`** (leveraging GPU TMU trilinear filtering).
- **Direct3D 12 / HLSL Shader Model 6.6 Implementation**: Interactive Dear ImGui lab with live side-by-side / split / difference heatmap / slice views, GPU timestamp profiler, VRAM accounting, and Rate-Distortion charts.
- **Reproducible Comparative Benchmarks**: Head-to-head evaluation against **Analytical BC7 (HW & SW)**, **ZFP CUDA**, **NanoVDB (CUDA)**, and **ASTC 3D (AVX2)** on identical 256³ volumes and raymarching parameters.

---

## Compression Modes Overview (M0–M12)

All modes compress `RGBA8_UNORM` 3D volumes (`64.0 MiB` at `256³`) on the GPU:

| Mode | Name | Block | Representation | Bytes / Block | Logical Ratio | Size @ 256³ | Decode Path |
| :--- | :--- | :---: | :--- | ---: | ---: | ---: | :--- |
| **M0** | Baseline Raw | 1³ | Uncompressed `RGBA8` | 4 B | 1.00:1 | 64.00 MiB | HW `Texture3D` |
| **M1** | Analytical BC7 HW | 4×4×1 | BC7 Mode 6 (2D slices) | 16 B | 4.00:1 | 16.00 MiB | HW `BC7_UNORM` `Texture3D` |
| **M2** | Analytical BC7 SW | 4×4×1 | BC7 Mode 6 (2D slices) | 16 B | 4.00:1 | 16.00 MiB | Compute SW → HW `Texture3D` |
| **M3** | VBC3D SW | 4³ | 2×RGBA8 endpoints + 64×3-bit indices | 32 B | 8.00:1 | 8.00 MiB | Compute SW → HW `Texture3D` |
| **M4** | VBC3D Direct | 4³ | Same 32 B layout as M3 | 32 B | 8.00:1 | 8.00 MiB | Direct (8-corner trilinear) |
| **M5** | VBC3D Direct Opt | 4³ | Same 32 B layout (bit-exact with M4) | 32 B | 8.00:1 | 8.00 MiB | Direct (Scalar Interp + Cache + Wave) |
| **M6** | VBC3D 2-bit | 4³ | 2×RGBA8 endpoints + 64×2-bit indices | 24 B | 10.67:1 | 6.00 MiB | SW / Direct toggle |
| **M7** | VBC3D 1-bit | 4³ | 2×RGBA8 endpoints + 64×1-bit indices | 16 B | 16.00:1 | 4.00 MiB | SW / Direct toggle |
| **M8** | Control Grid 4³/2³ | 4³ | 2×RGBA8 endpoints + 2³ 8-bit grid | 16 B | 16.00:1 | 4.00 MiB | SW / Direct toggle |
| **M9** | Control Grid 8³/4³ | 8³ | 2×RGBA8 endpoints + 4³ 8-bit grid | 72 B | 28.44:1 | 2.25 MiB | SW / Direct toggle |
| **M10** | Control Grid 8³/3³ | 8³ | 2×RGBA8 endpoints + 3³ 8-bit grid | 35 B (or 36 B) | **58.51:1** | **1.09 MiB** | SW / Direct toggle |
| **M11** | Control Grid 8³/2³ | 8³ | 2×RGBA8 endpoints + 2³ 8-bit grid | 16 B | **128.00:1** | **0.50 MiB** | SW / Direct toggle |
| **M12** | Adaptive & Sparse 8³ | 8³ | 7 modes + 8 B Block Offset Table | 0–2048 B (+8 B) | **Variable** | **0.40–8.0 MiB** | SW / Direct toggle |

---

## Technical Architecture

### 1. Analytical 3D Block & Control Grid Encoding (`M8`–`M11`)

Smooth volumetric fields (smoke, fire, clouds, density plumes) exhibit strong spatial coherence across all three dimensions. Instead of storing a per-voxel index for every voxel in a $B^3$ block ($B \in \{4, 8\}$), Control Grid modes project each 4D `RGBA` voxel onto the block's analytical PCA principal axis $(\mathbf{e}_0, \mathbf{e}_1)$ and represent the resulting scalar field $t(x, y, z) \in [0, 1]$ with a coarse trilinearly interpolated $G^3$ control grid ($G \in \{2, 3, 4\}$) quantized to 8 bits per node:

$$\hat{\mathbf{c}}(u, v, w) = \text{lerp}\!\left(\mathbf{e}_0, \mathbf{e}_1,\; \text{Trilinear}(G_{ijk},\; u, v, w)\right)$$

Because the trilinear basis over $[0, B-1]^3$ is Kronecker-separable ($M = M_z \otimes M_y \otimes M_x$), the exact 3D least-squares optimal control grid $g^*$ is computed analytically in **three 1D matrix-vector passes** using precomputed small pseudo-inverse matrices $P = (M^T M)^{-1} M^T$:

$$g^* = (P_z \otimes P_y \otimes P_x)\, t$$

Each 64-thread workgroup cooperatively performs:
1. **PCA Axis & Endpoint Estimation** (`RGBA` covariance power iteration + min/max projection).
2. **Separable 1D Least-Squares Projection** ($P_x \to P_y \to P_z$) in groupshared memory.
3. **Post-Quantization Residual Refinement**: One $O(B)$ separable projection of the quantization residual back onto the 8-bit control nodes (reducing encode time 2.7×–4.2× compared to brute-force $O(B^3)$ coordinate search while preserving PSNR).

### 2. Tight 35-Byte Packing (`M10`) & Variable-Length GPU Compaction (`M12`)

- **M10 Tight 35B Mode**: Stores `Endpoint0` (4 B) + `Endpoint1` (4 B) + `27 × uint8` control nodes (27 B) = **35 bytes/block** in a `ByteAddressBuffer` using lock-free byte-masked atomic writes and unaligned 32-bit reads (with a UI toggle to compare against 36 B 4-byte aligned packing).
- **M12 Adaptive & Sparse 8³ Pipeline** (zero CPU readback):
  1. `AdaptiveClassifyCS`: Evaluates per-block reconstruction RMSE across candidate modes (**Empty 0 B**, **Constant 4 B**, **CG 2³ 16 B**, **CG 3³ 35/36 B**, **CG 4³ 72 B**, **Subdivided 8×VBC3D 4³ 256 B**, **Raw RGBA8 2048 B**) and picks the smallest mode meeting the target RMSE threshold.
  2. `AdaptiveScanGroupsCS` → `AdaptiveScanGroupSumsCS` → `AdaptiveAddGroupOffsetsCS`: Multi-level **GPU Blelloch Prefix Sum** computing byte offsets for every 8³ block.
  3. `AdaptivePackCS`: Writes variable-length compressed payloads and an 8-byte-per-block **Block Offset Table** (`uint32 ByteOffset`, `uint32 ModeAndFlags`) enabling $O(1)$ random-access decoding.

### 3. Direct Decode vs. SW Decode + Hardware `Texture3D`

Both decoding strategies are implemented and benchmarked side by side:
- **SW Decode → HW `Texture3D`**: Expands compressed blocks into a transient `RGBA8` `Texture3D` in `0.10–0.41 ms`, then leverages hardware TMU trilinear filtering (`0.15 ms` raymarch @ `1280×720`, 512 max steps).
- **Direct Decode**: Eliminates the `64 MiB` decoded volume buffer entirely by decoding compressed blocks on the fly inside the raymarcher. For 8³ Control Grid / Adaptive blocks (`M11` / `M12`), a unified branchless 0-or-1-boundary sampling path handles **95.4%** of raymarch steps without interior/face warp divergence, achieving **1.70 ms** direct raymarching (faster than 4³ `M4` at `1.73 ms`).

---

## Benchmark Results

**Test Environment**: NVIDIA GeForce RTX 5070 Ti (Blackwell SM 12.0, Driver `32.0.16.2101`), Windows 11, D3D12 + HLSL SM 6.6 + CUDA 13.1, Volume `256³ RGBA8` (`64.0 MiB`), Render `1280×720` (512 max steps, emission-absorption raymarching), Warmup 20 / Measure 60 frames, **0 D3D12 Debug Layer errors**.

### 1. M0–M12 Performance & Quality (`256³ Animated Smoke`)

| Mode | Decode | Effective Ratio | Total Compressed | Encode (ms) | Decode (ms) | Render (ms) | GPU Frame (ms) | Volume PSNR | Density PSNR | Render Img PSNR |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **M0 Baseline** | HW Tex3D | 1.00:1 | 64.00 MiB | — | — | 0.153 | **0.695** | Inf | Inf | Inf |
| **M1 BC7 HW** | HW Direct | 4.00:1 | 16.00 MiB | 0.482 | N/A (HW) | 0.205 | **1.241** | 54.01 dB | 59.04 dB | 82.39 dB |
| **M2 BC7 SW** | SW → Tex3D | 4.00:1 | 16.00 MiB | 0.482 | 0.413 | 0.183 | **1.626** | 54.01 dB | 59.04 dB | 82.39 dB |
| **M3 VBC3D SW** | SW → Tex3D | 8.00:1 | 8.00 MiB | 0.466 | 0.349 | 0.177 | **1.533** | 59.10 dB | 58.67 dB | 86.83 dB |
| **M4 VBC3D Direct** | Direct | 8.00:1 | 8.00 MiB | 0.464 | N/A | 1.734 | **2.762** | 59.65 dB | 59.06 dB | 86.82 dB |
| **M5 VBC3D DirectOpt** | Direct | 8.00:1 | 8.00 MiB | 0.465 | N/A | 2.613 | **3.649** | 59.65 dB | 59.06 dB | 86.82 dB |
| **M6 VBC3D 2-bit** | SW / Direct | 10.67:1 | 6.00 MiB | 0.416 / 0.411 | 0.411 / N/A | 0.175 / 1.767 | **1.543 / 2.720** | 57.21 / 57.53 dB | 55.35 / 55.66 dB | 84.30 / 84.67 dB |
| **M7 VBC3D 1-bit** | SW / Direct | 16.00:1 | 4.00 MiB | 0.335 / 0.333 | 0.407 / N/A | 0.175 / 1.814 | **1.458 / 2.716** | 54.57 / 54.57 dB | 51.89 / 51.89 dB | 80.70 / 80.70 dB |
| **M8 CG 4³/2³** | SW / Direct | 16.00:1 | 4.00 MiB | 1.244 / 1.243 | 0.114 / N/A | 0.215 / 2.961 | **2.158 / 4.773** | **59.11 / 59.88 dB** | **58.68 / 59.31 dB** | **83.82 / 87.26 dB** |
| **M9 CG 8³/4³** | SW / Direct | 28.44:1 | 2.25 MiB | 0.440 / 0.439 | 0.208 / N/A | 0.154 / 3.194 | **1.347 / 4.174** | 55.54 / 55.93 dB | 54.95 / 55.21 dB | 78.58 / 79.49 dB |
| **M10 CG 8³/3³ (35B)** | SW / Direct | 58.51:1 | 1.09 MiB | 0.496 / 0.489 | 0.210 / N/A | 0.154 / 3.615 | **1.403 / 4.681** | 55.44 / 55.84 dB | 54.72 / 55.01 dB | 78.26 / 79.32 dB |
| **M11 CG 8³/2³** | SW / Direct | **128.00:1** | **0.50 MiB** | **0.385 / 0.384** | **0.113** / N/A | 0.153 / **1.711** | **1.192 / 2.636** | 54.63 / 55.01 dB | 53.04 / 53.31 dB | 76.40 / 76.88 dB |
| **M12 Adaptive 8³** (`0.008`) | SW / Direct | **145.66:1** | **0.44 MiB**\* | 0.427 / 0.425 | **0.105** / N/A | 0.153 / **1.698** | **1.229 / 2.666** | 51.45 / 51.55 dB | 48.08 / 48.12 dB | 72.27 / 72.50 dB |
| **M12 Adaptive 8³** (`0.0022`) | SW / Direct | 11.33:1 | 5.65 MiB\* | 0.647 / 0.629 | 0.111 / N/A | 0.155 / 1.813 | **1.457 / 2.999** | **60.49 / 61.45 dB** | 59.18 / 59.92 dB | 82.48 / 84.17 dB |
| **M12 Adaptive 8³** (`0.0015`) | SW / Direct | 8.04:1 | 7.96 MiB\* | 0.689 / 0.689 | 0.124 / N/A | 0.157 / 2.024 | **1.521 / 3.266** | **62.71 / 63.63 dB** | **62.19 / 62.94 dB** | **84.89 / 87.69 dB** |

\*M12 Total Compressed includes the `256 KiB` Block Offset Table (`32³ × 8 B`). Logical payload ratio for M12 (`0.008`) is `338.0:1` (`194 KiB`).

### 2. Comparison Against ZFP CUDA, NanoVDB, and ASTC 3D

Evaluated on the exact same `256³ Animated Smoke` (33.18% active voxels) and `256³ Moving Spheres` (4.74% active voxels) volumes using `external_bench/ExternalBenchmark`:

| Method | Channels | Effective Ratio | Size | Encode (ms) | Decode (ms) | Render (ms) | Volume PSNR | Density PSNR | Render Img PSNR |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **ZFP CUDA 8 bpp** | RGBA (4ch) | 4.00:1 | 16.00 MiB | 1.164 (GPU) | 1.353 (GPU) | 0.278 | **64.85 dB** | 63.78 dB | 95.11 dB |
| **ZFP CUDA 4 bpp** | RGBA (4ch) | 8.00:1 | 8.00 MiB | 0.806 (GPU) | 1.108 (GPU) | 0.263 | 61.65 dB | 60.74 dB | 90.06 dB |
| **ZFP CUDA 2 bpp** | RGBA (4ch) | 16.00:1 | 4.00 MiB | 0.390 (GPU) | 0.817 (GPU) | 0.292 | 54.85 dB | 54.97 dB | 79.67 dB |
| **ZFP CUDA 1 bpp** | RGBA (4ch) | 32.00:1 | 2.00 MiB | 0.388 (GPU) | 0.853 (GPU) | 0.262 | 23.41 dB | 39.24 dB | 44.53 dB |
| **ZFP CUDA 1 bpp** | Density (1ch) | 8.00:1 (32:1 vs FP32) | 2.00 MiB | **0.141** (GPU) | **0.106** (GPU) | 0.263 | 60.74 dB | 60.74 dB | 90.61 dB |
| **NanoVDB Rgba8** (Smoke 33%) | RGBA (4ch) | 2.44:1 | 26.24 MiB | 7.011 (GPU) | 0.275 / Direct | 0.273 / 1.769 | 9.87\* | **Inf** | **100.14 dB** |
| **NanoVDB Rgba8** (Spheres 4.7%) | RGBA (4ch) | 12.28:1 | 5.21 MiB | 1.733 (GPU) | 0.298 / Direct | 0.289 / 1.762 | 33.89\* | **Inf** | **98.99 dB** |
| **NanoVDB Fp4** (Smoke / Spheres) | Density (1ch) | 3.38:1 / 12.43:1 | 4.74 / 1.29 MiB | 6.75 / 1.75 | 0.14 / 0.11 | 1.52 / 1.56 (Dir) | 62.5 / 52.9 dB | 62.5 / 52.9 dB | 89.7 / 83.0 dB |
| **NanoVDB Fp8** (Smoke / Spheres) | Density (1ch) | 2.05:1 / 8.66:1 | 7.81 / 1.85 MiB | 6.80 / 1.76 | 0.12 / 0.12 | 1.32 / 1.41 (Dir) | 87.2 / 77.5 dB | 87.2 / 77.5 dB | **Inf / Inf** |
| **ASTC 3D 4×4×4** | RGBA (4ch) | 16.00:1 | 4.00 MiB | 193.70 (CPU 8T) | 6.573 (CPU) | 0.262 | 58.06 dB | 56.22 dB | 69.97 dB |
| **ASTC 3D 5×5×5** | RGBA (4ch) | 29.83:1 | 2.15 MiB | 246.62 (CPU 8T) | 5.719 (CPU) | 0.318 | 56.99 dB | 55.26 dB | 69.54 dB |
| **ASTC 3D 6×6×6** | RGBA (4ch) | 52.75:1 | 1.21 MiB | 319.83 (CPU 8T) | 5.094 (CPU) | 0.262 | 55.97 dB | 54.18 dB | 68.60 dB |

\*`NanoVDB Rgba8` only stores voxels where `alpha > 0`, making visible smoke lossless (`NonEmpty PSNR = Inf`, `Render Image PSNR = 100.14 dB`), while zeroing RGB in invisible (`alpha == 0`) space. Desktop NVIDIA GPUs and D3D12 do not support hardware ASTC decoding.

### 3. Extreme-Scale `2048³` Streaming Benchmark (`32.0 GiB` Raw on a `16 GiB` GPU)

At **`2048 × 2048 × 2048`** (`8.59 billion voxels`, **`32.0 GiB`** uncompressed `RGBA8`), neither uncompressed `M0` nor any SW-expanded `Texture3D` fits in `16 GiB` VRAM. Using tile-streaming GPU encoding (`512 × 256³` tiles, `64 MiB` working texture) + **Direct Decode** raymarching (`1280×720`), `M6`–`M12` all compress and render the full `32.0 GiB` volume directly in VRAM on RTX 5070 Ti:

| Mode (Direct Decode) | Effective Ratio | Compressed VRAM | Full `2048³` GPU Encode | Encode Throughput | Direct Render (512 steps) | Direct Render (2048 Nyquist) | Exact `8.59B`-Voxel PSNR | Density PSNR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **M6 VBC3D 2-bit** | 10.67:1 | 3,072.0 MiB | 190.6 ms | 180.3 GB/s | 5.54 ms (181 FPS) | 21.10 ms (47.4 FPS) | **69.26 dB** | **68.19 dB** |
| **M7 VBC3D 1-bit** | 16.00:1 | 2,048.0 MiB | **144.5 ms** | **237.8 GB/s** | 4.63 ms (216 FPS) | **16.36 ms (61.1 FPS)** | 68.21 dB | 66.44 dB |
| **M8 CG 4³/2³** | 16.00:1 | 2,048.0 MiB | 554.0 ms | 62.0 GB/s | 6.02 ms (166 FPS) | 30.74 ms (32.5 FPS) | 67.48 dB | 65.67 dB |
| **M9 CG 8³/4³** | 28.44:1 | 1,152.0 MiB | 198.0 ms | 173.6 GB/s | 8.08 ms (124 FPS) | 41.93 ms (23.8 FPS) | 65.25 dB | 64.43 dB |
| **M10 CG 8³/3³ (35B)** | 58.51:1 | 560.0 MiB | 230.8 ms | 148.9 GB/s | 9.07 ms (110 FPS) | 49.24 ms (20.3 FPS) | 64.98 dB | 63.93 dB |
| **M11 CG 8³/2³** | **128.00:1** | **256.0 MiB** | 176.3 ms | 194.8 GB/s | **4.19 ms (239 FPS)** | 20.29 ms (49.3 FPS) | 64.56 dB | 63.29 dB |
| **M12 Adaptive 8³** (`0.008`) | **170.67:1** | **192.0 MiB**\* | **163.2 ms** | **210.6 GB/s** | **3.36 ms (298 FPS)** | **16.57 ms (60.4 FPS)** | 59.59 dB | 57.08 dB |

\*`M12` uses `64.0 MiB` payload + `128.0 MiB` Block Offset Table (`192.0 MiB` total, **99.4% VRAM reduction** vs `32.0 GiB`). Run with `.\build\RealtimeVolumeCompression.exe --benchmark-2048 --no-debug-layer`.

### 4. GPU Encoder Optimization (`E0`–`E10` / `P1`–`P11`)

Preserving 100% bitstream/decoder compatibility and keeping the original encoder unmodified as **`E0`**, we implemented and A/B-benchmarked 11 optimization techniques (`P1`–`P11`, documented in [BC7f-VBC3D_Encoder_Optimization.md](BC7f-VBC3D_Encoder_Optimization.md)) across `128³` / `256³` / `512³` on RTX 5070 Ti (`120` warmup / `600` measure frames, Debug Layer OFF for timing, verified **0 D3D12 Debug Layer errors** and **8/8 exact P1 analytical-vs-full-voxel SSE passes**):

| Mode | E0 Baseline (`256³`) | **Optimized `E6`/`E7` (`256³`)** | Speedup (`256³`) | Throughput (`256³`) | **`512³` (512 MiB) E0 → Opt** | `512³` Throughput | RGBA PSNR (vs E0) | Render Img PSNR (vs E0) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **M8 CG 4³/2³** (16:1) | 1.250 ms | **0.055 ms** *(1TPB)* | **22.7×** | 1,212 GB/s *(L2)* | 10.560 → **0.726 ms** (**14.5×**) | **739.4 GB/s** | 59.34 dB (+0.00) | 84.99 dB (+0.81) |
| **M11 CG 8³/2³** (128:1) | 0.387 ms | **0.096 ms** *(1TPB)* / **0.181 ms** *(32T)* | **4.03×** / 2.14× | **696.9** / 370.5 GB/s | 3.209 → **1.507 ms** *(32T)* | 356.2 GB/s | **54.78 dB (+0.08)** | **77.59 dB (+0.90)** |
| **M10 CG 8³/3³** (35B, 58.5:1) | 0.496 ms | **0.197 ms** *(32T + WordPack)* | **2.52×** | 340.9 GB/s | 4.144 → **1.648 ms** (**2.51×**) | 325.8 GB/s | 55.58 dB (-0.01) | 78.93 dB (+0.22) |
| **M9 CG 8³/4³** (28.4:1) | 0.443 ms | **0.221 ms** *(64T Wave)* | **2.00×** | 303.1 GB/s | 3.546 → **1.908 ms** (**1.86×**) | 281.4 GB/s | 55.70 dB (+0.00) | 79.26 dB (+0.15) |
| **M12 Adaptive 8³** (146.4:1) | 0.437 ms | **0.229 ms** *(E7 32T + FitCache)* | **1.91×** | 292.6 GB/s | 3.487 → **1.689 ms** (**2.06×**) | 317.8 GB/s | **51.92 dB (+0.04)** | **73.10 dB (+0.41)** |

**Ablation Summary (`E0`–`E10`, adoption criterion: `≤ 0.2 dB` PSNR loss):**
- **Adopted (`E1`–`E3`, `E5`, `E6`, `E7`)**:
  - **P1/P2/P3 (Zero-Gram Projected PCA + Fitting Fusion + Orthogonal P1 Error)**: Using $W\mathbf{1}=\mathbf{1}$ and $G Y^* = H$, computes exact weighted covariance $C = (Y^*-\mathbf{1}\mu^T)^T(H-h^{\text{sum}}\mu^T)$ with **zero Gram multiplies** in a single voxel scan (`gs_t[512]` eliminated), matching or improving PSNR (`+0.08 dB` on M11 Smoke, `+0.58 dB` on Checkerboard).
  - **P6 (1-Thread-Per-Block for `G=2` & 32T 1-Wave for `M10`)**: Eliminating 31 barriers, groupshared memory, and idle warp lanes during Lane-0 PCA boosted `M8` by **22.7×** (`0.055 ms`) and `M11` by **4.03×** (`0.096 ms`, 78% of RTX 5070 Ti's 896 GB/s theoretical DRAM bandwidth). Packing `M10` Tight 35B into 7 direct stores + 2 boundary atomics (down from 58 byte atomics) removed tight-packing overhead.
  - **P8 (`E7` M12 Shared Evaluation + `FitCache`)**: 32T 1-wave zero-spill classification finishes ~95% of blocks (Empty/Constant/CG 2³) with **0 barriers**, caching fitted payloads (`2.25 MiB` @ `256³`) so `AdaptivePackOptCS` copies directly from L2 without re-reading `SourceVolume` or re-running PCA/LS.
- **Optional / Not Adopted by Default (with measured trade-offs)**:
  - **P4 (`E4_Density` / `E4_MinMax`)**: `E4_Density` boosts Density PSNR (`+0.56` to `+1.28 dB`) and Render Image PSNR (`+1.5 dB` on M9/M10), but drops RGBA PSNR by `0.32–0.36 dB` → *optional mode*.
  - **P7 (`E6_FP16`, `-enable-16bit-types`)**: Preserves PSNR (`±0.01 dB`), but FP16↔FP32 conversion overhead around FP32 accumulation made it slightly slower (`+0.006` to `+0.020 ms`) → *not adopted as default*.
  - **P9 (`E8_Temporal`)**: Achieves `91.8%`–`96.4%` block reuse, but because `E6` is already memory-bandwidth-bound, loading `PrevOutputBlocks` adds slight overhead (`+0.006 ms`) while dropping PSNR (`-1.3` to `-3.5 dB`) → *not adopted for E6*.
  - **P10 (`E9` CUDA Tensor Core WMMA, `external_bench/TensorCoreBench.cu`)**: Pure `FP16→FP32` WMMA GEMM runs in `0.193 ms` (M11) / `0.257 ms` (M9) (`MaxAbsErr = 2.0e-4`), **but** `RGBA8 → FP16` layout formatting takes `1.591 ms` + `136–160 MiB` extra VRAM (`1.79–1.84 ms` total before D3D12-CUDA interop sync) → *not adopted* (`E6` HLSL is **8×–18× faster** end-to-end).
  - **P11 (`E10_FusedGen`, Generate + Encode Fusion)**: Eliminates the `64 MiB` intermediate `SourceVolume` write+read completely with identical PSNR, speeding up combined `Gen + Enc` by **1.14×–1.17×** over separate `E6` on M9/M10 (`0.663 ms` vs `0.773 ms` on M10; **1.30×–2.89×** vs `E0`) → *optional procedural pipeline mode*.

### 5. Visual Benchmark Charts

#### Fixed Compression Ratio (4 / 8 / 16 / 32 / 64 / 128:1)
| SW Decode Only (`Encode + Copy + Decode` vs `PSNR`) | All Methods incl. HW & Direct (`Encode + Copy + Decode + Render` vs `PSNR`) |
| :---: | :---: |
| ![Fixed Ratio SW](docs/images/01_fixed_ratio_sw_codec_vs_psnr.png) | ![Fixed Ratio E2E](docs/images/02_fixed_ratio_all_e2e_vs_psnr.png) |

#### Fixed Quality (≥ 45 / 50 / 55 / 60 dB)
| SW Decode Only (`Encode + Copy + Decode` vs `Effective Ratio`) | All Methods incl. HW & Direct (`Encode + Copy + Decode + Render` vs `Effective Ratio`) |
| :---: | :---: |
| ![Fixed Quality SW](docs/images/03_fixed_quality_sw_codec_vs_ratio.png) | ![Fixed Quality E2E](docs/images/04_fixed_quality_all_e2e_vs_ratio.png) |

#### Unified Rate-Distortion & Pareto Overview
![Overview Pareto](docs/images/05_overview_all_methods_pareto.png)

---

## Key Empirical Findings

1. **Control Grid Excels at High Compression (16:1–128:1)**:
   - At **16:1**, `M8 CG 4³/2³` reaches **59.88 dB** (`87.26 dB` rendered image PSNR), surpassing both ASTC 3D 4×4×4 (`58.06 dB`) and ZFP CUDA RGBA 2 bpp (`54.85 dB`).
   - At **32:1+**, ZFP CUDA RGBA collapses (`23.41 dB`), whereas `M9`–`M11` retain **55.0–55.9 dB** all the way to **128:1 (0.50 MiB)**.
2. **Adaptive M12 Beats ZFP CUDA Even at 8:1 (`≥ 60 dB`)**:
   - At `rmse = 0.0015` (**8.04:1**, `7.96 MiB`), `M12 Adaptive` achieves **62.71 dB SW / 63.63 dB Direct** with a total SW codec time of **0.81 ms** — both higher quality (+1–2 dB) and **2.35× faster** than ZFP CUDA RGBA 4 bpp (`61.65 dB`, `1.91 ms`).
3. **SW Decode + HW `Texture3D` vs. Direct Decode**:
   - At `256³`, expanding `M11`/`M12` into a `Texture3D` takes only **0.10–0.11 ms** and hardware trilinear raymarching takes **0.15 ms**, giving **1.19–1.23 ms total GPU frame time** — faster than `M1 BC7 HW` (`1.24 ms`).
   - Direct Decode eliminates the `64 MiB` expansion buffer (`RenderInputBytes = 0.44–0.50 MiB`) and runs in **1.70–1.71 ms** for 8³ blocks (`M11`/`M12`), outperforming 4³ `M4` (`1.73 ms`).
4. **SIMT Warp Divergence in 4³ Direct Decode (`M4` vs `M5`)**:
   - In a 4³ block, the probability of a trilinear sample staying inside a single block is $(3/4)^3 = 42.2\%$. Across a 32-lane GPU warp, nearly every warp has at least one boundary-crossing lane, causing `if (fast) ... else ...` to serialize both paths on RTX 5070 Ti (`M5: 2.61 ms` vs branchless `M4: 1.73 ms`), whereas 8³ blocks stay within 0–1 boundaries for **95.4%** of samples.
5. **Dynamic Compression vs. Sparse Trees (NanoVDB)**:
   - On moderately dense smoke (33% active), per-frame GPU NanoVDB tree construction takes **6.8–7.0 ms** (`16×` slower than `M12`'s `0.43 ms`). NanoVDB shines on ultra-sparse (`< 5%` active) or static/semi-static volumes requiring near-lossless scalar precision (`Fp8`: 77–87 dB, `Fp16`: 125+ dB).

---

## Build & Run

### Prerequisites

- **OS**: Windows 10/11 (x64)
- **GPU**: Direct3D 12 compatible GPU with Shader Model 6.6 support
- **Toolchain**: Visual Studio 2022 (MSVC 19.38+ / C++20), CMake 3.24+, Ninja, Windows 11 SDK (`dxc.exe` SM 6.6)
- **Optional (External Comparison Benchmark)**: CUDA Toolkit 12+ / 13.1 (`nvcc`), Python 3.10+ (`matplotlib`, `numpy`, `pillow`) for regenerating charts

### 1. Clone with Submodules

```powershell
git clone --recursive <repository-url>
cd volume-compression-analytical-bc7
```

### 2. Build Main Direct3D 12 Application & Tests

Open a **x64 Native Tools Command Prompt for VS 2022** (or initialize `vcvars64.bat`):

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Run the automated test suite (`MemoryAccountingTests`, `DecoderValidation`, `CompressionTests`):

```powershell
ctest --test-dir build --output-on-failure
```

### 3. Run Interactive Lab & Headless Benchmarks

```powershell
# Interactive D3D12 + Dear ImGui Lab
.\build\RealtimeVolumeCompression.exe

# Headless full M0-M12 benchmark (both SW & Direct for M6-M12, outputs CSV to benchmark_results/)
.\build\RealtimeVolumeCompression.exe --headless-benchmark --both-sw-direct --res 256 --warmup 20 --measure 60

# Sweep M12 Adaptive at a specific target RMSE threshold (e.g. 0.0022 -> ~61 dB)
.\build\RealtimeVolumeCompression.exe --headless-benchmark --only-m12 --both-sw-direct --res 256 --adaptive-rmse 0.0022

# Run full GPU encoder optimization benchmark (P1 verification + E0-E8/E10 progression, thread sweep, multi-pattern, 128^3-512^3)
.\build\RealtimeVolumeCompression.exe --benchmark-opt --no-debug-layer --warmup 120 --measure 600

# Run extreme-scale 2048^3 (32 GiB) streaming GPU benchmark
.\build\RealtimeVolumeCompression.exe --benchmark-2048 --no-debug-layer

# Capture real D3D12 showcase renders (Animated Smoke, Vortex, Metaballs)
.\build\RealtimeVolumeCompression.exe --capture-showcase showcase_raw --res 256
```

### 4. Build & Run External Comparison Benchmark (ZFP CUDA / NanoVDB / ASTC 3D / CUDA Tensor Core E9)

```powershell
# Fetch external libraries (if not already present)
git clone --depth 1 https://github.com/LLNL/zfp.git external/zfp
git clone --depth 1 https://github.com/ARM-software/astc-encoder.git external/astc-encoder
git clone --depth 1 --filter=blob:none --sparse https://github.com/AcademySoftwareFoundation/openvdb.git external/openvdb
git -C external/openvdb sparse-checkout set nanovdb

# Build & run ExternalBenchmark and TensorCoreBench (requires CUDA Toolkit)
cmake -S external_bench -B build_extbench/app -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build_extbench/app

# Run on Animated Smoke (pattern 0) and Moving Spheres (pattern 1)
.\build_extbench\app\ExternalBenchmark.exe --res 256 --pattern 0 --output benchmark_results
.\build_extbench\app\ExternalBenchmark.exe --res 256 --pattern 1 --output benchmark_results

# Run E9 (P10) CUDA Tensor Core WMMA projection experiment
.\build_extbench\app\TensorCoreBench.exe
```

---

## Repository Structure

```text
.
├── CMakeLists.txt                     # Main D3D12 / HLSL SM 6.6 build & CTest targets
├── src/                               # C++20 D3D12 engine, codecs, profiler, UI, benchmark runner
│   ├── BC7Encoder.{h,cpp}             # M1/M2 Analytical BC7 Mode 6 encoder
│   ├── BC7Decoder.{h,cpp}             # M2 GPU BC7 compute decoder
│   ├── VBC3DEncoder.{h,cpp}           # M3-M5 4^3 / 3-bit VBC3D encoder
│   ├── VBC3DDecoder.{h,cpp}           # M3 VBC3D SW decoder
│   ├── VBC3DLowBitCodec.{h,cpp}       # M6 (2-bit) & M7 (1-bit) codecs
│   ├── ControlGridCodec.{h,cpp}       # M8-M11 3D Control Grid codecs
│   ├── AdaptiveVBC3DCodec.{h,cpp}     # M12 Adaptive & Sparse 8^3 GPU pipeline
│   ├── CompressionManager.{h,cpp}     # Unified M0-M12 dispatcher
│   ├── VolumeRenderer.{h,cpp}         # Raymarch, slice, and sampling microbenchmark
│   ├── QualityEvaluator.{h,cpp}       # PSNR / Density PSNR / Non-Empty PSNR / Image PSNR
│   ├── MemoryTracker.{h,cpp}          # Logical vs Effective ratio & DXGI VRAM tracker
│   ├── GPUProfiler.{h,cpp}            # Multi-frame ring-buffered GPU timestamp queries
│   ├── BenchmarkRunner.{h,cpp}        # Automated M0-M12 CSV benchmark suite
│   └── UI.{h,cpp}                     # Dear ImGui controls, R-D plots, live telemetry
├── shaders/                           # HLSL SM 6.6 compute shaders
│   ├── BC7AnalyticalEncode.hlsl       # Analytical BC7 Mode 6 encoder
│   ├── VBC3DEncode.hlsl               # 4^3 PCA + 3-bit VBC3D encoder
│   ├── VBC3DExtCommon.hlsli           # Bit layouts, 35B BAB helpers, 1D LS pseudo-inverses
│   ├── VBC3DOptCommon.hlsli           # Precomputed Gram/G^-1, P1 error, zero-Gram PCA, refit
│   ├── ControlGridEncode.hlsl         # E0 baseline Control Grid encoder (preserved untouched)
│   ├── ControlGridEncodeOpt.hlsl      # E1-E6, E8 Temporal, E10 Fused Gen+Encode kernels
│   ├── AdaptiveVBC3D.hlsl             # E0 M12 classify, Blelloch Prefix Sum, pack, decode
│   ├── AdaptiveVBC3DOpt.hlsl          # E7 M12 32T 1-wave shared evaluation & FitCache packer
│   ├── VolumeSampling.hlsli           # Unified sampling permutations (SAMPLE_MODE 0..10)
│   └── VolumeRaymarch.hlsl            # Emission-absorption raymarcher
├── tests/                             # Automated CTest GPU & unit validation suite
├── external_bench/                    # Standalone CUDA/AVX2 benchmarks (ZFP, NanoVDB, ASTC 3D, TensorCoreBench)
├── BC7f-VBC3D_Encoder_Optimization.md # GPU encoder optimization plan & specification (P1-P11)
├── scripts/                           # Python chart & showcase poster generators
├── docs/images/                       # Showcase & benchmark PNG figures
└── external/                          # Submodules (Dear ImGui, BC7AnalyticalEncoder)
```

---

## References & Attribution

- **BC7f Analytical Encoding**: Inspired by Richard Geldreich's analytical BC7 Mode 6 encoding (*BC7f*) and the reference HLSL implementation in [shaderjp/BC7AnalyticalEncoder](https://github.com/shaderjp/BC7AnalyticalEncoder) (MIT / Apache-2.0).
- **UI**: [Dear ImGui](https://github.com/ocornut/imgui) (MIT).
- **External Benchmark Baselines**:
  - [LLNL/zfp](https://github.com/LLNL/zfp) (BSD-3-Clause) — Fixed-rate 3D floating-point compression with CUDA backend.
  - [AcademySoftwareFoundation/openvdb (NanoVDB)](https://github.com/AcademySoftwareFoundation/openvdb) (Apache-2.0) — GPU sparse VDB trees and quantized `Fp4`/`Fp8`/`Fp16` grids.
  - [ARM-software/astc-encoder](https://github.com/ARM-software/astc-encoder) (Apache-2.0) — Official 3D ASTC reference encoder/decoder (`astcenc`).
