# Realtime Volume Compression Lab v2.0 (Direct3D 12)

GPU上で毎フレーム生成される動的3Dボリューム（`DXGI_FORMAT_R8G8B8A8_UNORM`）をリアルタイムに圧縮・復号・レンダリングし、性能・データ容量・GPU割り当て容量・画質（Rate-Distortion曲線）を比較検証するDirect3D 12デモアプリケーションです。

## 圧縮・復号モード一覧（M0〜M12）

| Mode | 方式 | Block / CG | Index | Block Bytes | 論理圧縮比 | 256³ Payload | Decode切替 |
|---|---|---|---|---:|---:|---:|---|
| `M0` | Baseline (RGBA8) | 1³ | -- | 4 / vox | 1:1 | 64 MiB | -- |
| `M1` | Analytical BC7 HW | 4×4×1 | BC7 | 16 | 4:1 | 16 MiB | HW Sampler |
| `M2` | Analytical BC7 SW | 4×4×1 | BC7 | 16 | 4:1 | 16 MiB | SW CS |
| `M3` | VBC3D 4³ 3bit SW | 4³ | 3bit | 32 | 8:1 | 8 MiB | SW CS |
| `M4` | VBC3D Direct Original | 4³ | 3bit | 32 | 8:1 | 8 MiB | Direct (Original) |
| `M5` | VBC3D Direct Optimized | 4³ | 3bit | 32 | 8:1 | 8 MiB | Direct (Optimized) |
| `M6` | VBC3D 4³ / 2bit | 4³ | 2bit | 24 | 10.67:1 | 6 MiB | SW / Direct |
| `M7` | VBC3D 4³ / 1bit | 4³ | 1bit | 16 | 16:1 | 4 MiB | SW / Direct |
| `M8` | Control Grid 4³ / 2³ | 4³ / 2³ | 8bit CG | 16 | 16:1 | 4 MiB | SW / Direct |
| `M9` | Control Grid 8³ / 4³ | 8³ / 4³ | 8bit CG | 72 | 28.44:1 | 2.25 MiB | SW / Direct |
| `M10` | Control Grid 8³ / 3³ | 8³ / 3³ | 8bit CG | 35 (or 36) | 58.51:1 | 1.09375 MiB | SW / Direct |
| `M11` | Control Grid 8³ / 2³ | 8³ / 2³ | 8bit CG | 16 | 128:1 | 0.5 MiB | SW / Direct |
| `M12` | Adaptive Sparse VBC3D | 8³ | Variable | 0〜2048 | Adaptive | Dynamic + 256 KiB Meta | SW / Direct |

### ビット配置仕様（`shaders/VBC3DCommon.hlsli`, `shaders/VBC3DExtCommon.hlsli`）

- **M3/M4/M5 (32B)**: `Endpoint0 (RGBA8, 4B)` + `Endpoint1 (RGBA8, 4B)` + `Indices[6]` (64 × 3bit LSB-first, 24B)。
- **M6 (24B)**: `Endpoint0 (4B)` + `Endpoint1 (4B)` + `Indices[4]` (64 × 2bit, 16B)。
- **M7 (16B)**: `Endpoint0 (4B)` + `Endpoint1 (4B)` + `Indices[2]` (64 × 1bit, 8B)。2-meansクラスタ平均端点最適化。
- **M8/M11 (16B)**: `Endpoint0 (4B)` + `Endpoint1 (4B)` + `ControlIndices (2³ × 8bit UNORM, 8B)`。
- **M9 (72B)**: `Endpoint0 (4B)` + `Endpoint1 (4B)` + `ControlIndices (4³ × 8bit UNORM, 64B)`。
- **M10 (35B Tight / 36B Aligned)**: `Endpoint0 (4B)` + `Endpoint1 (4B)` + `ControlIndices (3³ × 8bit UNORM, 27B)` (+ 1B padding in Aligned mode)。
- **M12 Adaptive (8³)**: GPU 完結パイプライン（`Classify → Blelloch Prefix Sum → Variable Pack`、CPU ボリュームリードバックなし）。`Metadata[blockIdx] = uint2(byteOffset, mode)`（8B/block）＋可変長ペイロード（`0:Empty 0B`, `1:Constant 4B`, `2:CG2³ 16B`, `3:CG3³ 36B(論理35B)`, `4:CG4³ 72B`, `5:SubVBC4³ 256B`, `6:Raw 2048B`）。

### 主な追加機能（v2.0）

- **M5 Direct Decode 高速化**: Scalar Index Interpolation、Fast Path / Slow Path 分岐、Raymarching ステップ間 Block/Endpoint レジスタキャッシュ、オプション Wave Intrinsics 共有、Fast/Slow/Cache ヒット率カウンタ（ベンチマーク時は自動無効化）。
- **Control Grid 分離可能 1D 最小二乗フィッティング**: 事前計算済み擬似逆行列 $P_z \otimes P_y \otimes P_x$ によるランタイム逆行列不要の厳密最小二乗法、Direct Sampling / Least Squares / LS + 量子化後誤差補正の 3 方式切替。
- **拡張品質・比較評価 UI**: 全体 PSNR に加え Density PSNR・Non-empty Region PSNR・Render Image PSNR・Empty Block Ratio・Block Mode Distribution・Rate-Distortion 曲線および処理時間比較グラフ・CSV 出力。

## ビルド・テスト・実行方法

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure

# GUI起動
.\build\RealtimeVolumeCompression.exe

# ヘッドレス M0-M12 スモークテスト
.\build\RealtimeVolumeCompression.exe --headless-smoke --res 256 --frames 5

# ヘッドレス M0-M12 自動ベンチマーク（CSV出力）
.\build\RealtimeVolumeCompression.exe --headless-benchmark --res 256 --warmup 30 --measure 120 --both-sw-direct
```

## ライセンス・帰属表示

- **Analytical BC7 Encoder (`shaders/BC7AnalyticalEncode.hlsl`)**: [BC7AnalyticalEncoder](https://github.com/shaderjp/BC7AnalyticalEncoder) (MIT) / [Basis Universal `bc7f`](https://github.com/BinomialLLC/basis_universal) (Apache-2.0)
- **BC7 Lookup Tables (`shaders/BC7Tables.hlsli`, `src/BC7Decoder.cpp`)**: [DirectXTex](https://github.com/microsoft/DirectXTex) (MIT)
- **UI**: [Dear ImGui](https://github.com/ocornut/imgui) (MIT)
