# リアルタイムボリューム圧縮・レンダリングデモ 仕様書

## 1. 概要

GPU上で毎フレーム更新されるボクセルデータ（Volume Texture）をリアルタイムに圧縮・デコードし、ボリュームレンダリングに利用する技術検証デモを開発する。

Richard Geldreich氏の解析的BC7エンコード手法（bc7f）を利用する方式と、独自の3Dブロック圧縮方式を検証する。非圧縮状態をBaselineとし、同一入力・同一カメラで性能、データサイズ、画質を比較する。

### 1.1 参考資料

- [BC7 Encoding Search Problem Solved with AI](https://richg42.blogspot.com/2026/12/bc7-encoding-search-problem-solved-with.html)
- [BC7AnalyticalEncoder](https://github.com/shaderjp/BC7AnalyticalEncoder)
- [Basis Universal](https://github.com/BinomialLLC/basis_universal)
- [ASTC Encoder](https://github.com/ARM-software/astc-encoder)

既存エンコーダーの具体的な数式、対応モード、ライセンスは実装開始時に公開ソースと照合する。本仕様の独自3D方式は未検証の設計案である。

## 2. 開発環境

| 項目 | 仕様 |
|---|---|
| OS | Windows 11 |
| GPU | NVIDIA GeForce RTX 5090 |
| Graphics API | Direct3D 12 |
| 言語 | C++20 / HLSL SM 6.6以上 |
| コンパイラ | Visual Studio 2022 / DXC |
| ビルド | CMake |
| UI | Dear ImGui |
| ゲームエンジン | 不使用 |
| 性能目標 | 256³、60 FPS（実測で評価） |
| GPU計測 | D3D12 Timestamp Query |

ボクセルの生成、圧縮、復号、描画はGPU内で完結する。CPUへの転送は統計量、タイムスタンプ、検証用の限定的なデータに限る。

## 3. システム構成

```mermaid
flowchart TD
    A[Dynamic Volume Generator CS] --> B[Source Volume RGBA8]
    B --> C[Baseline Raymarching]
    B --> D[Analytical Encoder CS]
    D --> E[Compressed Block Buffer]
    E --> F[Explicit Decoder CS]
    E --> G[BC7 Texture / Hardware Sampling]
    E --> H[Direct Compressed Sampling]
    F --> I[Decoded Volume RGBA8]
    I --> J[Compressed Raymarching]
    G --> J
    H --> J
    C --> K[Comparison / Error Evaluation]
    J --> K
    K --> L[UI / Performance Monitor]
```

毎フレーム、単一のSource Volumeを両パスに供給する。生成時刻、乱数シード、カメラ、積分パラメータは共通とする。初期実装では全ブロックを毎フレーム圧縮し、差分更新は行わない。

## 4. ボリュームデータ生成

### 4.1 データ形式

`DXGI_FORMAT_R8G8B8A8_UNORM` のTexture3Dを使用する。RGBは線形カラー、Aは密度（0〜1）。ミップマップなし。

| 解像度 | ボクセル数 | 非圧縮 RGBA8 | BC7 | VBC3D |
|---|---:|---:|---:|---:|
| 64³ | 262,144 | 1 MiB | 0.25 MiB | 0.125 MiB |
| 128³ | 2,097,152 | 8 MiB | 2 MiB | 1 MiB |
| 256³（初期値） | 16,777,216 | 64 MiB | 16 MiB | 8 MiB |
| 512³ | 134,217,728 | 512 MiB | 128 MiB | 64 MiB |
| 1024³（任意） | 1,073,741,824 | 4 GiB | 1 GiB | 512 MiB |

表は論理サイズであり、GPUアライメントや作業領域を含まない。1024³はVRAM予算確認後に有効化する。

### 4.2 動的生成

```hlsl
RWTexture3D<float4> SourceVolume;

[numthreads(8, 8, 4)]
void GenerateVolumeCS(uint3 id : SV_DispatchThreadID)
{
    if (any(id >= VolumeResolution)) return;
    float3 uvw = (float3(id) + 0.5) / VolumeResolution;
    SourceVolume[id] = saturate(EvaluateVolume(uvw, Time));
}
```

| パターン | 内容 |
|---|---|
| Animated Smoke（初期値） | 時間変化する3D FBMノイズ |
| Moving Spheres | 移動・変形する球体 |
| Metaballs | 融合・分離する密度場 |
| Vortex | 回転する渦 |
| Gradient X/Y/Z | 圧縮方向依存性の評価 |
| Checkerboard | 高周波、不連続境界 |
| Random Noise | 圧縮に不利なデータ |
| Constant / Empty | 定数・空ブロックの検証 |

UIで解像度、パターン、密度、ノイズスケール、オクターブ数、速度、シードを変更できること。再生、一時停止、1フレーム送りに対応する。一時停止時にも同一データを繰り返し圧縮できること。

## 5. 圧縮・デコードモード

| ID | モード | 圧縮 | 復号 | 優先度 |
|---|---|---|---|---|
| M0 | Baseline | なし | なし | 必須 |
| M1 | Analytical BC7 HW | 4×4×1 BC7 | GPUサンプラー | 必須（対応環境） |
| M2 | Analytical BC7 SW | M1と同一 | Compute Shaderで全展開 | 必須 |
| M3 | Analytical VBC3D | 4×4×4 独自形式 | Compute Shaderで全展開 | 実験拡張 |
| M4 | VBC3D Direct | M3と同一 | 描画時に必要な値のみ復号 | 実験拡張 |

### 5.1 M0: 非圧縮

Source Volumeを直接サンプリングして描画する。圧縮比1:1、圧縮・復号時間0 ms。ほかのモードの比較基準とする。

### 5.2 M1: BC7ハードウェア復号

- 4×4×1ボクセルを128 bitに圧縮する（8 bit/voxel、RGBA8比4:1）。
- 公開されている解析的BC7エンコーダーのHLSL実装を調査・移植する。
- Zスライスごとに圧縮し、圧縮ブロックをGPUバッファに出力する。
- `GetCopyableFootprints` に従って配置し、`CopyTextureRegion` でBC7テクスチャへ転送する。必要ならパディング配置用CSを設け、時間と容量を別計測する。
- BC7 Texture3Dの利用可否を `CheckFeatureSupport` と実際のリソース作成で確認する。非対応の場合はTexture2DArrayとZ方向手動線形補間を使用する。両方不可の場合はM1を無効化し理由を表示する。
- BC7テクスチャへの通常のUAV直接書き込みは行わない。
- ハードウェア復号時間単独は測定できないため、Decode TimeはN/Aとし、Sampling Benchmarkで代替評価する。

### 5.3 M2: BC7ソフトウェア復号

M1と同一の圧縮ブロックをCompute Shaderで復号し、RGBA8 Texture3Dに展開して描画する。エンコーダーが生成し得る全モードをサポートする。参照デコーダーとの比較でビット解釈、補間、アンカーインデックス等を検証する。

### 5.4 M3: 独自3Dブロック圧縮（VBC3D）

4×4×4の64ボクセルを32 byteに圧縮する。RGBA8比8:1、4 bit/voxel。

| フィールド | ビット数 |
|---|---:|
| Endpoint0 RGBA8 | 32 |
| Endpoint1 RGBA8 | 32 |
| Index 3 bit × 64 | 192 |
| 合計 | 256 |

```hlsl
struct VBC3DBlock
{
    uint Endpoint0;
    uint Endpoint1;
    uint Indices[6];
};
```

エンコード手順：

1. 64ボクセルの平均、分散、共分散を計算する。
2. 主成分方向を推定し、投影範囲からEndpoint候補を求める。定数ブロックの退化ケースを処理する。
3. RGBA8へ量子化し、各ボクセルをEndpoint間に投影して3 bitのインデックスを決定する。
4. 予測誤差または実復元誤差に基づいて候補を選択する。
5. 固定長の32 byteブロックとして出力する。

復号式：`v = lerp(ep0, ep1, index / 7.0)`。

評価関数はRGBA重み付き二乗誤差とし、Alpha WeightをUIで変更できるようにする。重みを投影にも反映する場合は同じ重み付き内積を利用する。

本方式は単一Endpointペアによる独自の初期コーデックであり、bc7fの厳密な3D移植ではない。BC7とはビットレートも異なるため、単純な画質比較に加えて同一ビットレートの比較を将来行う。

### 5.5 M4: 圧縮状態のまま直接サンプリング

Raymarching中にブロックアドレスを計算し、EndpointとIndexを復号する。全体を展開したTexture3Dを保持しない。トリリニア補間は隣接8ボクセルを復号して実行し、ブロック境界とボリューム境界を正しく処理する。復号時間は描画に含まれるためN/Aとする。

## 6. レンダリング仕様

Emission-Absorption方式のVolume Raymarchingを採用する。

- Ray-AABB交差による積分区間の取得。
- Front-to-Back積算、Early Ray Termination。
- トリリニア補間、境界Clamp、カメラOrbit/Pan/Zoom。
- 全モードで同じ積分コードを使用し、`SampleVolume()`のみ切り替える。
- 積分区間の終端と最大ステップ数を超えてサンプリングしない。

```hlsl
float3 color = 0;
float T = 1.0;
for (uint i = 0; i < MaxSteps && rayT < RayExit; ++i)
{
    float ds = min(StepLength, RayExit - rayT);
    float4 v = SampleVolume(rayOrigin + rayDirection * (rayT + 0.5 * ds));
    float opacity = 1.0 - exp(-v.a * DensityScale * ds);
    color += T * opacity * v.rgb;
    T *= 1.0 - opacity;
    if (T < 0.001) break;
    rayT += ds;
}
color += T * BackgroundColor;
```

| 設定 | 初期値 |
|---|---|
| 描画解像度（各比較画像） | 1280×720 |
| Max Steps | 512（高解像度では調整可能） |
| Step Length | 1 / VolumeResolution（単位ボックス） |
| Density Scale | 4.0 |
| Early Termination | 0.001 |
| VSync | OFF |

## 7. UI仕様

### 7.1 メイン画面

```text
+-----------------------------------------------------------------------+
| Realtime Volume Compression Lab             FPS / GPU Frame Time    |
+-----------------------------------+-----------------------------------+
| Baseline / RGBA8                  | Compressed / BC7 SW               |
|                                   |                                   |
|        Volume Rendering           |        Volume Rendering           |
|                                   |                                   |
+-----------------------------------+-----------------------------------+
| Original Size: 64 MiB             | Compressed Size: 16 MiB           |
| Original: 67,108,864 bytes         | Compressed: 16,777,216 bytes      |
| Compression Ratio: 4:1            | Reduction: 75%                    |
| Encode: -- ms  Decode: -- ms      | Copy: -- ms  Render: -- ms        |
| GPU Allocation: -- MiB            | Peak Allocation: -- MiB           |
+-----------------------------------------------------------------------+
| Resolution | Pattern | Mode | Play/Pause | View | Quality | Benchmark |
+-----------------------------------------------------------------------+
| Timing History / Data Size Breakdown / Quality Metrics               |
+-----------------------------------------------------------------------+
```

数値例は256³ BC7の理論サイズ。時間・GPU割り当て容量は実測値のみ表示する。

### 7.2 表示モード

Baseline Only、Compressed Only、Side by Side（初期値）、Split View、Difference、Difference Heatmap、Volume Slice。

断面表示ではXY/YZ/ZX、スライス位置、RGBA各チャンネル、密度、誤差を選択可能とする。左右のカメラ操作は同期する。

## 8. データサイズ・メモリ表示仕様（必須）

圧縮率だけでなく、**実際に扱うバイト数とGPUリソースの割り当て量を常時表示する**。論理容量とアプリケーション全体のメモリ使用量を混同しないこと。

### 8.1 常時表示するデータサイズ

| 項目 | 単位 | 定義 |
|---|---|---|
| Original Data Size | bytes / MiB | 元ボクセルの論理サイズ |
| Compressed Data Size | bytes / MiB | 圧縮ペイロード（必須メタデータを含む） |
| Decoded Data Size | bytes / MiB | 明示的に復号・保持するデータの論理サイズ。直接復号は0 / Not materialized |
| Saved Data Size | bytes / MiB | Original - Compressed |
| Compression Ratio | x:1 | Original / Compressed |
| Memory Reduction | % | (1 - Compressed / Original) × 100 |
| Bitrate | bit/voxel | Compressed × 8 / voxel count |
| Compressed Transfer Size | bytes / MiB | コピー用Footprintの実際の領域サイズ（パディング込み） |
| Data Transfer Rate | MiB/s | 1秒当たりの圧縮ペイロード生成量・コピー量（実測時間ベース） |

単位は1 MiB = 1,048,576 bytes、1 GiB = 1024 MiB。小容量ではbytesまたはKiBも表示する。

### 8.2 算出式

```text
OriginalBytes = W * H * D * 4
BC7Bytes      = ceil(W/4) * ceil(H/4) * D * 16
VBC3DBytes    = ceil(W/4) * ceil(H/4) * ceil(D/4) * 32
SavedBytes    = OriginalBytes - CompressedBytes
Ratio         = OriginalBytes / CompressedBytes
ReductionPct  = 100 * (1 - CompressedBytes / OriginalBytes)
BitsPerVoxel  = 8 * CompressedBytes / (W * H * D)
```

全計算は64 bit整数または十分な精度の浮動小数点数を使用する。M0は比較用にCompressedBytes = OriginalBytes、Ratio = 1、実際の追加圧縮バッファは0とする。端数ブロックは境界クランプ等で埋め、復号時に範囲外書き込みを行わない。

### 8.3 256³の場合の期待値

| 項目 | Baseline | BC7 | VBC3D |
|---|---:|---:|---:|
| 元データ | 64 MiB | 64 MiB | 64 MiB |
| 比較対象のデータサイズ | 64 MiB | 16 MiB | 8 MiB |
| 削減量 | 0 MiB | 48 MiB | 56 MiB |
| 圧縮比 | 1:1 | 4:1 | 8:1 |
| 削減率 | 0% | 75% | 87.5% |
| ビットレート | 32 | 8 | 4 |

固定レート圧縮なので、同一解像度であればノイズや煙の複雑度を変更しても圧縮サイズは変化しない。画質と圧縮時間は変化し得る。

### 8.4 GPUリソースの割り当て内訳

リソース管理クラスで以下を追跡し、表および積み上げ棒グラフを表示する。

- Source Volume
- Compressed Block Buffer
- BC7 Texture / Texture2DArray
- Decoded Volume
- Copy / Staging / Scratch Buffer
- Render Targets / Error Evaluation / Profiler / その他
- アプリケーションの現在の割り当て合計とピーク値
- GPUローカルメモリの使用量・予算（DXGI QueryVideoMemoryInfo、取得可能な場合）

`GetResourceAllocationInfo` 等によるリソース必要容量と、実際に確保したHeap/Committed Resourceの容量を区別する。Placed Resourceは共有Heapを二重計上しない。DXGIのCurrentUsageはプロセスのセグメント使用量として別表示し、厳密なリソース別常駐量とはみなさない。

### 8.5 メモリ比較の注意点

- M2/M3ではSource、圧縮データ、復号先を同時保持するため、圧縮ペイロードが小さくても総メモリが増える可能性がある。
- 比較画面では両モードのリソースが同時に存在する。単独ベンチマーク時には未使用リソースを解放し、各モードの実際の割り当て量も比較する。
- 圧縮ペイロードのサイズとレンダリング時の参照データサイズ（BC7/VBC3D Directは圧縮状態、明示的復号はRGBA8）を別表示する。
- 生成元を保持する本デモでは、圧縮による常駐VRAM削減が必ず実現するわけではない。

## 9. GPU性能計測

| 項目 | 単位 | 定義 |
|---|---|---|
| FPS | FPS | アプリケーションの実フレームレート |
| GPU Frame Time | ms | GPUフレーム処理時間 |
| Volume Generation | ms | 生成CS |
| Encode Time | ms | 圧縮CS |
| Packing / Copy Time | ms | 配置変換・転送 |
| Decode Time | ms | 明示的デコードCS |
| Baseline Render | ms | 非圧縮描画 |
| Compressed Render | ms | 圧縮側描画 |
| Codec Total | ms | Encode + Packing + Copy + 明示的Decode |
| Encode Throughput | Mvox/s | voxel count / Encode Time |
| Decode Throughput | Mvox/s | voxel count / Decode Time |
| Quality Evaluation | ms | 誤差評価CS |

CPU側のDispatch発行時間ではなくGPU Timestamp Queryを使用する。単一Direct Queueで開始・終了を記録し、同期バリアを含むかどうかを計測ラベルに明記する。

```cpp
cmd->EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, begin);
cmd->Dispatch(gx, gy, gz);
cmd->EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, end);
// 必要な依存関係のバリアは別途実行・計測する。
```

`time_ms = (end - begin) * 1000.0 / timestamp_frequency`。

ResolveQueryDataと3フレーム以上のリングバッファを使用し、Fenceで完了済みの計測値のみ読み出す。計測値には対応するフレーム番号を保持する。計測目的で毎フレームGPUを待機させない。

直近300フレームの履歴と現在値、平均、最小、最大、P95を表示する。設定変更時に統計をリセットする。

### 9.1 ハードウェア／直接復号の時間

M1/M4はサンプリング・復号が描画と一体化しているため、独立したDecode TimeをN/A（Integrated）とする。0 msと表示しない。

同じ座標列、サンプル数、フィルタ条件でSampling Benchmarkを実行し、非圧縮、BC7、独自直接復号の時間を比較する。結果はメモリアクセス・キャッシュ・補間・復号を含む総時間とし、復号単体の時間とは区別する。結果が最適化で消去されないようチェックサム等を出力する。

## 10. 品質評価

GPU上のReduction CSでSourceと復号結果を比較し、MAE、MSE、RMSE、PSNR、Max Error、Alpha RMSEを算出する。M1/M4はボクセル中心の復号値を評価する。MSE=0ならPSNRはInfinity。PSNR = 10 log10(1/MSE)（値域0〜1）。

レンダリング画像についても線形カラーで絶対誤差・RMSE・PSNRを計算し、ヒートマップを表示する。誤差増幅倍率は1〜50倍で変更可能とする。

時間方向の圧縮誤差（任意拡張）：

```text
TemporalError = abs((Decoded[t] - Decoded[t-1]) - (Source[t] - Source[t-1]))
```

前フレームの保持に必要なメモリも追跡する。品質評価は無効化可能とし、性能計測への影響を分離する。

## 11. 自動ベンチマーク

- 解像度64³、128³、256³、512³、全実装済みモード、各パターンを選択して実行。
- ウォームアップ120フレーム、測定600フレーム（変更可能）。
- 乱数シード、カメラ、描画解像度、固定Delta Time = 1/60秒を統一。
- 各モードを単独実行し、不要な比較・誤差評価パスを停止する。画質測定は別実行可能とする。
- Side by Side時のFPSを各モードの単独性能として扱わない。
- 圧縮・コピー・復号・描画の積み上げ時間、データ容量、割り当て容量、画質を比較表・グラフに出力する。

### 11.1 CSV出力

フレーム単位と集計サマリーを別ファイルに出力する。N/Aは空欄など明示的な欠損値として扱う。

```csv
Frame,Width,Height,Depth,Pattern,Mode,Generation_ms,Encode_ms,Packing_ms,Copy_ms,Decode_ms,Render_ms,CodecTotal_ms,GPUFrame_ms,OriginalBytes,CompressedBytes,DecodedBytes,SavedBytes,CopyFootprintBytes,RenderInputBytes,AllocatedBytes,PeakAllocatedBytes,CompressionRatio,ReductionPct,BitsPerVoxel,PSNR,RMSE,DensityRMSE
```

実行環境（GPU、ドライバ、アプリのバージョン、エンコーダー設定）も保存する。

## 12. GPUリソース管理

| リソース | 型 |
|---|---|
| SourceVolume | Texture3D RGBA8 UAV/SRV |
| BC7BlockBuffer | RWByteAddressBuffer |
| BC7Volume | BC7_UNORM Texture3D または Texture2DArray |
| VBC3DBuffer | RWStructuredBuffer / SRV |
| DecodedVolume | Texture3D RGBA8 UAV/SRV |
| BaselineImage / CompressedImage | Texture2D RGBA16F |
| DifferenceImage | Texture2D RGBA16F |
| ErrorBuffer | StructuredBuffer |
| TimestampBuffer | Readback Buffer |

適切なUAV BarrierとResource Transitionを挿入し、生成→圧縮→コピーまたは復号→描画→品質評価の依存関係を保証する。解像度・モード変更時にはFence完了後に旧リソースを解放する。VRAM不足の場合はエラーを表示し、直前の有効な設定を維持する。Debug Layerでエラーが発生しないこと。

## 13. プロジェクト構成

```text
RealtimeVolumeCompression/
  CMakeLists.txt
  README.md
  external/                 # ImGui, encoder/decoder dependencies
  src/
    main.cpp
    Application.cpp
    DX12Context.cpp
    ResourceManager.cpp
    VolumeGenerator.cpp
    CompressionManager.cpp
    BC7Encoder.cpp
    BC7Decoder.cpp
    VBC3DEncoder.cpp
    VBC3DDecoder.cpp
    VolumeRenderer.cpp
    QualityEvaluator.cpp
    GPUProfiler.cpp
    MemoryTracker.cpp
    BenchmarkRunner.cpp
    UI.cpp
  shaders/
    VolumeGenerate.hlsl
    BC7AnalyticalEncode.hlsl
    BC7Decode.hlsl
    VBC3DEncode.hlsl
    VBC3DDecode.hlsl
    VBC3DCommon.hlsli
    VolumeSampling.hlsli
    VolumeRaymarch.hlsl
    VolumeSlice.hlsl
    ErrorEvaluation.hlsl
    ErrorReduction.hlsl
    SamplingBenchmark.hlsl
  tests/
    CompressionTests.cpp
    DecoderValidation.cpp
    MemoryAccountingTests.cpp
  benchmark_results/
```

圧縮方式はレンダラーから分離し、追加コーデックの実装が容易な構造とする。

## 14. 実装フェーズ

1. D3D12基盤、動的ボリューム生成、非圧縮描画、UI、GPU Profiler、Memory Tracker。
2. 解析的BC7エンコーダー移植、スライス圧縮、ハードウェア復号。
3. BC7 Compute Shader復号、参照デコーダーとの比較検証。
4. 左右比較、断面表示、データサイズ内訳、品質評価、CSVベンチマーク。
5. 独自VBC3Dエンコーダー・デコーダー、直接復号描画。
6. Wave Intrinsics、Groupshared Memory、Dirty Brick、転送削減等の最適化。

Phase 4までをMVP、Phase 5以降を研究拡張とする。

## 15. MVP受け入れ条件

- [ ] 256³の動的ボリュームを毎フレームGPU上で更新する。
- [ ] 同一フレームの入力を解析的BC7でGPU圧縮し、復号・描画できる。
- [ ] 非圧縮と圧縮結果を同一条件で左右比較できる。
- [ ] 元データサイズ、圧縮データサイズ、復号データサイズ、削減量を常時表示する。
- [ ] 圧縮比、削減率、bit/voxelを表示する。
- [ ] GPUリソース別の容量、割り当て合計、ピーク容量を表示する。
- [ ] 256³ RGBA8/BC7の論理サイズが64/16 MiBとなることを確認する。
- [ ] 圧縮時間、転送時間、明示的復号時間、描画時間を独立計測する。
- [ ] ハードウェア復号の時間を誤って0 msと表示しない。
- [ ] 解像度、テストパターン、表示モードを実行中に変更できる。
- [ ] 誤差ヒートマップ、断面表示、PSNR/RMSEを確認できる。
- [ ] ベンチマーク結果をCSV出力できる。
- [ ] 参照デコーダーとの比較テストに合格する。
- [ ] 非対応フォーマットやメモリ不足を安全に処理する。
- [ ] D3D12 Debug Layerでエラーが発生しない。

256³で60 FPSを目標とするが、目標未達の場合も正確な計測・比較ができれば技術検証デモとして有効とする。

## 16. 将来的な拡張

Dirty Brick更新、Sparse Volume、時間方向圧縮、可変ビットレート、3D Partition、FP16/BC6H、SDF向け誤差関数、Async Compute、圧縮ブロックの直接サンプリング最適化。

## 17. 実験の結論として評価する事項

1. 毎フレームの圧縮・復号がリアルタイム処理の予算内に収まるか。
2. 圧縮ペイロードだけでなく、作業領域を含めたGPUメモリ使用量が削減されるか。
3. 描画時の圧縮データ参照によるメモリ帯域削減が、エンコードや復号の追加コストを上回るか。
4. 圧縮による空間的誤差・時間的ちらつきが許容範囲か。
5. 3次元ブロック圧縮がスライス単位の圧縮に対して有効な条件は何か。

性能値は実機測定前には確定しない。固定圧縮率はフォーマットから算出した理論値であり、画質や総VRAM削減を保証しない。
