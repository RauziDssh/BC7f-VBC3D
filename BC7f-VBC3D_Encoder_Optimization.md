# BC7f-VBC3D：解析的エンコード高速化 実装指示書

## 1. 目的・前提

既存の [BC7f-VBC3D](https://github.com/RauziDssh/BC7f-VBC3D) に対し、圧縮フォーマットとデコーダーの互換性を維持しながら、GPU エンコード時間を短縮する。優先対象は M11（8³ / 2³ Control Grid）、次いで M9、M10、M8、M12。Windows / D3D12 / HLSL / RTX 5070 Ti を基準とする。

既存の cooperative PCA、Kronecker-separable 1D least squares、Residual Refinement、Adaptive Prefix Sum を前提とするが、実装着手時に実際の HLSL を確認し、既に実装済みの施策は重複実装しないこと。各変更は独立したスイッチで比較可能とし、既存エンコーダーを E0 として維持する。

### 基準性能と目標（256³ Animated Smoke）

| Mode | 圧縮比 | 現行 Encode | 次期目標 | 現行 RGBA PSNR (SW) |
|---|---:|---:|---:|---:|
| M8 CG 4³/2³ | 16:1 | 1.244 ms | ≤0.40 ms | 59.11 dB |
| M9 CG 8³/4³ | 28.44:1 | 0.440 ms | ≤0.25 ms | 55.54 dB |
| M10 CG 8³/3³ | 58.51:1 | 0.496 ms | ≤0.25 ms | 55.44 dB |
| M11 CG 8³/2³ | 128:1 | 0.385 ms | 0.15–0.20 ms | 54.63 dB |
| M12 Adaptive | 145.66:1（実測例） | 0.427 ms | ≤0.25 ms | 51.45 dB |

目標値は予測値ではない。入力や評価条件によって達成可能性は変わる。M12 は可変レートなので、品質と実効サイズも揃えて評価する。

## 2. 優先順位

| 順位 | ID | 施策 | 優先度 | 主な目的 |
|---:|---|---|---|---|
| 0 | P0 | プロファイリング・基準固定 | 必須 | ボトルネック特定 |
| 1 | P1 | 解析的復元誤差評価 | S | 候補ごとの全ボクセル再展開を排除 |
| 2 | P2 | Projected Weighted PCA | S | 空間縮約後に主成分を求める |
| 3 | P3 | PCA・Control Grid Fitting 統合 | S | 中間データと再走査の削減 |
| 4 | P4 | Density-guided Endpoint | A | 固有ベクトル推定の省略 |
| 5 | P5 | Refinement の選択的実行・早期終了 | A | 不要な候補評価を削減 |
| 6 | P6 | Wave Reduction・スレッド配置最適化 | A | 同期・レジスタ・占有率改善 |
| 7 | P7 | FP16 / Packed Math | A | 演算・中間データ削減 |
| 8 | P8 | Adaptive 候補評価の共通化 | A | M12 の重複処理を削減 |
| 9 | P9 | Temporal Reuse | A | 動的データの時間相関利用 |
| 10 | P10 | Tensor Core Fitting | B | 固定行列のバッチ演算 |
| 11 | P11 | Generate + Encode 融合 | B | 非圧縮中間バッファの削減 |

P1 を先行する理由は、現行の連続値復号モデルを変えずに誤差評価を高速化でき、P2 以降の候補比較にも再利用できるためである。実際のプロファイルで対象処理が小さい場合は順位を見直す。

## 3. P0：プロファイリングと基準計測

- PIX / Nsight Graphics を使用し、DRAM/L2 帯域、SM throughput、Occupancy、Registers per Thread、Shared Memory、Barrier、Warp Stall を取得する。
- 入力ロード、統計量/PCA、射影、Fitting、量子化、Refinement、Packing、Adaptive Scan のコストを切り分ける。細分化した計測用カーネルは同期や中間書き出しを増やすため、最終性能は融合済みカーネルでも計測する。
- GPU Timestamp を使用し、計測用の同期・デバッグカウンタを通常のベンチマークから分離する。
- 固定 seed、固定 timestep、同一入力、同一 GPU クロック条件（可能な範囲）で、120 frame warmup、600 frame 測定を複数回実行する。

## 4. P1：Analytical Reconstruction Error（優先度 S）

### 4.1 数学モデル

N 個の RGBA ボクセルを X ∈ R^(N×4)、K 個の制御点への補間行列を W ∈ R^(N×K)、復号済み RGBA 制御点を Y ∈ R^(K×4) とする。復号モデルは X_hat = WY。

事前計算：

```text
G = W^T W
P = W^+ = pseudoinverse(W)
```

入力ブロックごとに計算：

```text
S = ||X||_F²
H = W^T X
E(Y) = S - 2 trace(Y^T H) + trace(Y^T G Y)
```

これにより N 個のボクセルを候補ごとに復号せず、K 個の制御点空間で SSE を評価する。固定 Endpoint の場合、連続最小二乗解 c* に対する制御点量子化誤差 δc の追加 SSE は次式で評価できる。

```text
DeltaE = ||Endpoint1 - Endpoint0||² * δc^T G δc
```

ただし、この簡略式は固定 Endpoint・制約なしの最小二乗解を基準とする。Clamp 済みの解や Endpoint も変更する候補では一般式 E(Y) を使う。RGBA チャンネル重みを使用する場合は同一の重みを各項に反映する。

### 4.2 実装

- W、G、P をグリッド構成ごとに CPU 側で事前生成する。実行時逆行列計算は禁止。
- H は既存の分離可能な XYZ 射影を利用する。G の積も必要に応じて Kronecker 構造を利用する。
- Endpoint と Control Index を量子化した後、Y を構築して誤差を評価する。
- 低誤差時の桁落ちを避けるため FP32 以上で積算し、可能なら直交分解による残差形式を使用する。負の SSE が丸め誤差で生じる場合は診断し、微小値のみ 0 に丸める。
- RGBA8 への最終再量子化、整数復号、空間補間精度がある場合、解析式は連続値モデルの誤差であり、実デコード誤差と完全には一致しない。必要なら閾値近傍の候補のみ実復号で検証する。

### 4.3 完成条件

現行の全展開 SSE と解析 SSE を比較し、連続値モデルで数値許容誤差内に一致すること。候補順位の不一致率、品質差、処理時間を記録する。

## 5. P2：Projected Weighted PCA（優先度 S）

### 5.1 基本方針

512 ボクセルの全 RGBA 分布に PCA を適用する代わりに、Control Grid が表現できる空間へ先に射影する。

```text
Y = P X
G = W^T W
μ = mean(X)                    // 元のボクセル空間の平均
Yc = Y - 1_K μ^T
C = Yc^T G Yc
u = principal_eigenvector(C)
```

W が定数を再現する場合、μ は Y の単純平均ではなく、W の重み付き平均からも求められる。C は再構築された低周波成分の共分散に相当する。

| Mode | 入力点 | 制御点 | PCA 対象点の削減 |
|---|---:|---:|---:|
| M8 | 64 | 8 | 8倍 |
| M9 | 512 | 64 | 8倍 |
| M10 | 512 | 27 | 約19倍 |
| M11 | 512 | 8 | 64倍 |

点数削減はエンコード全体の高速化倍率ではない。RGBA 4ch の空間射影が追加されるため、コスト増もあり得る。

### 5.2 実装要件

- 現行 PCA、非重み付き制御点 PCA、Weighted PCA の3方式を比較する。
- 平均・共分散の安定性、均一ブロック、主固有値が近い場合、符号の一貫性を考慮する。
- 主成分方向から Endpoint と Control Index を構成し、現行フォーマットに量子化する。Endpoint 選択や Clamp によって連続モデルの最適性が失われる可能性があるため P1 で評価する。
- 単純な低ランク近似の結果が現行より劣るブロックでは現行候補へフォールバックできるようにする。ただしフォールバック率と追加コストも計測する。

## 6. P3：PCA・Control Grid Fitting の統合（優先度 S）

線形演算の結合則を利用する。

```text
従来: t = X u; c = P t
統合: c = (P X) u
```

中心化や Endpoint によるスケール・オフセットは別途反映する。途中の Clamp や量子化がある場合は順序交換が一般に成立しないため、適用位置を確認する。

- P2 の Y = PX を再利用し、512 要素の Scalar Index Field の生成・保存を省略する。
- H = W^T X を共有し、Y = G^(-1) H の固定行列演算または既存の separable projection で求める。逆行列は事前計算し、数値安定性を検証する。
- 入力ロードと統計量取得を融合し、不要な Groupshared 書き出しや Group Barrier を削減する。
- P2 単独、P3 単独、P2+P3 を比較し、RGBA 射影の追加コストを含めて採否を判断する。

## 7. P4：Density-guided Endpoint（優先度 A）

密度 D を独立変数として RGB を線形回帰し、4×4 共分散の固有ベクトル計算を省略する。

```text
a_c = Cov(X_c, D) / Var(D)
b_c = mean(X_c) - a_c * mean(D)
X_hat_c = a_c * D + b_c
```

- Density の min/max から Endpoint 候補を構築し、既存の Control Grid Fitting を適用する。
- Var(D) が小さい場合は Constant または PCA にフォールバックする。
- 相関が低い場合や RGB が密度と独立に変化する場合は P1 の誤差で判定する。
- Min-Max、PCA、Density-guided、Projected PCA を同じ圧縮比で比較する。
- Density PSNR と非空領域 RGBA PSNR を必ず評価する。

## 8. P5：選択的 Refinement・早期終了（優先度 A）

- Constant、Empty、低誤差ブロックは Refinement を省略する。
- P1 の誤差が指定閾値を超えるブロックにのみ Residual Refinement を適用する。
- 候補の誤差下界が現行最良候補より大きい場合に限り、厳密な枝刈りを行う。ヒューリスティックな枝刈りは別設定とする。
- 分岐による SIMT 効率低下を考慮し、ブロック単位の早期終了と、Compaction による後段 Refinement の両方式を比較する。
- 省略率、追加 Dispatch、Compaction コスト、品質低下を記録する。

## 9. P6：GPU 実装最適化（優先度 A）

- WaveActiveSum / WaveActiveMin / WaveActiveMax による統計量 Reduction。
- Wave 間の Reduction にのみ Groupshared を使用し、不要な Barrier を削減する。
- 32 / 64 / 128 / 256 threads per group を比較し、1 lane が担当する voxel 数を調整する。
- X 方向の連続ロード、レジスタ保持、共有メモリバンク競合回避を検証する。
- Wave size を固定する場合は対応を確認する。Wave をまたぐ集約を誤って省略しないこと。
- DXIL、レジスタ数、Occupancy、Spill、Warp Stall、実測時間で判断する。

## 10. P7：FP16 / Packed Math（優先度 A）

- DXC の native 16-bit types を使用できる環境で、入力・射影係数・一部中間値を FP16 化する。
- 平均、共分散、入力エネルギー、誤差評価、Reduction は原則 FP32 で積算する。
- FP16 の積算や桁落ちにより候補順位・Endpoint が変化しないか検証する。
- Packed Math は実際に生成された命令とレジスタ使用量で確認する。型の変更だけで高速化を仮定しない。

## 11. P8：Adaptive 候補評価の共通化（優先度 A）

M12 で Empty / Constant / CG2³ / CG3³ / CG4³ / Subdivided / Raw のうち実装済み候補を評価する。

- 入力ロード、平均、エネルギー、射影の中間結果を可能な限り共有する。
- 各 W に対する H、G を用いて P1 の誤差を比較する。
- 2³、3³、4³ 格子は必ずしも入れ子でない。別格子への射影を近似として使う場合は精度と速度を独立に評価する。
- 目標品質を満たす最小実効サイズを選択し、Mode/Offset Table、Padding、Prefix Sum、Packing の時間とサイズも含める。
- 固定長方式との比較では可変レートの平均だけでなく最悪フレームサイズ、P95、品質分布を記録する。

## 12. P9：Temporal Reuse（優先度 A）

- 前フレームの Endpoint、主成分、Mode、Control Grid を初期候補として利用する。
- 現フレーム入力に対する解析誤差を評価し、閾値内の場合のみ再利用する。
- 閾値超過時は現行エンコーダーに戻す。Scene Reset、解像度変更、急変時の状態を初期化する。
- 毎フレーム再圧縮の基準モードを残し、再利用率、時間方向誤差、ちらつき、前フレーム状態の容量を測定する。

## 13. P10：Tensor Core Fitting（優先度 B）

- 固定射影行列の積を複数ブロックでバッチ化し、CUDA Tensor Core（または対応する GPU 行列演算 API）で評価する。
- HLSL の既存方式と比較し、データ整形、CUDA-D3D12 Interop、同期、追加メモリを含める。
- 小規模行列では準備コストが勝る可能性がある。純粋な行列積だけで採否を判断しない。
- 精度は FP16 入力 + FP32 accumulate を基本候補とする。

## 14. P11：Generate + Encode 融合（優先度 B）

- プロシージャル生成の直後に同一ブロック内で圧縮し、非圧縮 Source Volume の全体書き込み・再読み込みを削減する。
- 元の生成精度（RGBA8 量子化を含む）を維持し、比較時は同じ入力を使用する。
- 外部から既存 Texture3D を受け取る場合は適用できないため、通常の Encoder 単体モードを維持する。
- Generate+Encode 合計、ピーク VRAM、帯域、品質を評価する。Encoder 単体の高速化と区別する。

## 15. 推奨実装順序・比較モード

| Encoder ID | 構成 |
|---|---|
| E0 | Current Analytical（既存） |
| E1 | E0 + Analytical Error |
| E2 | Projected Weighted PCA |
| E3 | E2 + Fitting Fusion + Analytical Error |
| E4 | Density-guided / Min-Max（個別切替） |
| E5 | E3 + Selective Refinement |
| E6 | E5 + Wave / Thread / FP16（個別切替） |
| E7 | E6 + Adaptive Shared Evaluation |
| E8 | E6/E7 + Temporal Reuse |
| E9 | Tensor Core Projection（実験） |
| E10 | Generate + Encode Fusion（実験） |

まず M11 で P0–P3 を検証し、M9/M10 へ展開する。次に P4–P8 を実施し、最後に時間相関・Tensor Core・生成融合を評価する。各施策の単独効果と累積効果を分離する。

## 16. 計測・採用基準

### 性能

- Encode Time、Decode Time、Render Time、GPU Frame Time、End-to-End Time。
- 平均、中央値、P95、最小・最大、反復間のばらつき。
- Payload、Metadata、実効圧縮比、Allocated/Peak GPU Memory。
- 128³ / 256³ / 512³ / 1024³（VRAM 許容時）で測定。

### 品質

- RGBA PSNR、Density PSNR、Non-empty PSNR、Render Image PSNR、Temporal Error。
- Animated Smoke、Moving Spheres、Gradient、Checkerboard、Random Noise、RGB と密度が独立したデータ、実 VDB データ。
- 同一圧縮比・同一入力・同一復号方式で E0 と比較する。
- 数学的に等価な最適化は連続値誤差と実デコード結果を検証する。近似方式は暫定的に各主要 PSNR の低下 0.2 dB 以下を採用目安とし、用途に応じて変更可能とする。品質閾値を超える場合も結果は記録し、任意モードとして扱う。
- CSV に Encoder ID、各スイッチ、フォーマット、入力、時間、サイズ、品質、GPU/driver 情報を出力する。

### 帯域モデル（参考）

RTX 5070 Ti の公称帯域 896 GB/s を前提とすると、64 MiB を一度読む理想時間は約 0.075 ms。M11 の現行 0.385 ms は入力サイズ換算で約 174 GB/s、目標 0.20 ms は約 336 GB/s に相当する。これは DRAM 実測帯域でも厳密な下限でもない。キャッシュ、複数回ロード、出力、演算、同期を考慮し、プロファイルを根拠に最適化する。

## 17. 注意事項

- 本施策は既存の圧縮フォーマットを変更しない。BC7 互換性を新たに主張しない。
- BC7f に着想を得た解析的誤差評価と、一般的な線形代数・GPU 最適化を区別する。
- 現行の HLSL 全体を精査していないため、一部施策が既に実装済みの可能性がある。
- 期待効果・目標値は未実測であり、実装後のベンチマークで検証すること。
