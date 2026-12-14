#!/usr/bin/env python3
"""
Generate high-impact comparison chart highlighting BC7f-VBC3D M11 (E6 Optimized):
  67.1 MB -> 0.524 MB (99.22% reduction, 128:1), 697 GB/s (0.096 ms), Normalized RMSE 0.18%
All data points are real GPU/CPU measurements on the exact same 256^3 RGBA8 Animated Smoke
volume (67,108,864 bytes) on NVIDIA GeForce RTX 5070 Ti.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import numpy as np

# Configure Japanese font on Windows
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_PATH = os.path.join("docs", "images", "comparison_m11_697gbs.png")
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

# ---------------------------------------------------------------------------
# Verified real measurements on 256^3 RGBA8 Animated Smoke (67.108864 MB)
# ---------------------------------------------------------------------------
ORIG_MB = 67.108864

# (label, throughput_GBs, ratio, size_MB, rmse_pct, psnr_dB, enc_ms)
bc7f_cg = [
    ("M8 (16:1)",   1212.1,  16.00, 4.194, 0.108, 59.34, 0.055),
    ("M9 (28.4:1)",  303.1,  28.44, 2.359, 0.164, 55.70, 0.221),
    ("M10 (58.5:1)", 340.9,  58.51, 1.147, 0.166, 55.58, 0.197),
    ("M11 (128:1)",  696.9, 128.00, 0.524, 0.179, 54.93, 0.096),
]
bc7f_m12 = ("M12 Adaptive\n(146:1)", 292.6, 146.43, 0.458, 0.254, 51.92, 0.229)

bc7_hw = ("Analytical BC7\n(4:1, GPU)", 139.2, 4.00, 16.777, 0.199, 54.01, 0.482)

zfp_rgba = [
    ("ZFP 8bpp (4:1)",   57.6,  4.00, 16.777, 0.057, 64.85, 1.164),
    ("ZFP 4bpp (8:1)",   83.3,  8.00,  8.389, 0.083, 61.65, 0.806),
    ("ZFP 2bpp (16:1)", 172.2, 16.00,  4.194, 0.181, 54.85, 0.390),
    ("ZFP 1bpp (32:1)", 172.8, 32.00,  2.097, 6.751, 23.41, 0.388),
]

astc_3d = [
    ("ASTC 3D 4³ (16:1)",  0.346, 16.00, 4.194, 0.125, 58.06, 193.7),
    ("ASTC 3D 5³ (29.8:1)", 0.272, 29.83, 2.250, 0.141, 56.99, 246.6),
    ("ASTC 3D 6³ (52.8:1)", 0.210, 52.75, 1.272, 0.159, 55.97, 319.8),
]

nanovdb = ("NanoVDB Rgba8\n(2.44:1, GPU)", 9.57, 2.44, 27.511, 0.0, 100.1, 7.011)

# ---------------------------------------------------------------------------
# Styling palette (crisp dark slate theme)
# ---------------------------------------------------------------------------
BG      = "#0B1020"
PANEL   = "#121A2F"
GRID    = "#223052"
TEXT    = "#F1F5F9"
MUTED   = "#94A3B8"
CYAN    = "#00E5FF"
GOLD    = "#FACC15"
ORANGE  = "#FB923C"
PINK    = "#F43F5E"
PURPLE  = "#A78BFA"
GREEN   = "#34D399"
SLATE   = "#64748B"

fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)

# Top banner space + 2-column grid (generous spacing from KPI cards & between columns)
gs = GridSpec(2, 2, figure=fig,
              left=0.055, right=0.975, top=0.735, bottom=0.082,
              width_ratios=[1.18, 1.0], height_ratios=[1.05, 1.0],
              wspace=0.31, hspace=0.36)

ax_hero = fig.add_subplot(gs[:, 0])
ax_size = fig.add_subplot(gs[0, 1])
ax_rmse = fig.add_subplot(gs[1, 1])

for ax in (ax_hero, ax_size, ax_rmse):
    ax.set_facecolor(PANEL)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color("#334155")
        ax.spines[sp].set_linewidth(1.1)
    ax.tick_params(colors=TEXT, labelsize=10.5)

# ---------------------------------------------------------------------------
# Header & KPI Cards
# ---------------------------------------------------------------------------
fig.text(0.032, 0.945,
         "BC7f-VBC3D：BC7f を応用したリアルタイム 3D ボリューム圧縮 — 他手法との同一条件比較",
         fontsize=22, fontweight="bold", color=TEXT)
fig.text(0.032, 0.905,
         "同一データ条件：256³ RGBA8 煙ボリューム（67.1 MB / Active 33.2%）｜GPU：NVIDIA GeForce RTX 5070 Ti（D3D12 HLSL SM 6.6 / CUDA 13.1 / CPU AVX2 8T）",
         fontsize=11.5, color=MUTED)

kpis = [
    ("圧縮サイズ（M11 128:1）", "67.1 → 0.524 MB", "99.22% 削減（1/128）", CYAN),
    ("エンコードスループット",    "697 GB/s",        "0.096 ms / frame（GPU）", GOLD),
    ("正規化 RMSE（全RGBA）",    "わずか 0.18%",    "PSNR 54.9 dB（描画 77.7 dB）", GREEN),
    ("同 RMSE 帯の ZFP CUDA 比", "8× 高圧縮・4× 高速", "ZFP 2bpp: 4.19 MB / 172 GB/s", ORANGE),
]

card_w = 0.222
card_h = 0.086
card_y = 0.805
for i, (k_title, k_val, k_sub, k_col) in enumerate(kpis):
    x0 = 0.032 + i * (card_w + 0.016)
    rect = patches.FancyBboxPatch(
        (x0, card_y), card_w, card_h,
        boxstyle="round,pad=0.004,rounding_size=0.010",
        facecolor="#16223D", edgecolor=k_col, linewidth=1.6,
        transform=fig.transFigure, zorder=2
    )
    fig.patches.append(rect)
    fig.text(x0 + 0.012, card_y + 0.064, k_title, fontsize=9.8, color=MUTED, fontweight="bold")
    fig.text(x0 + 0.012, card_y + 0.030, k_val,   fontsize=16.5, color=k_col, fontweight="bold")
    fig.text(x0 + 0.012, card_y + 0.008, k_sub,   fontsize=9.3, color=TEXT)

# ===========================================================================
# PANEL 1 (Left): Hero 2D Scatter — Encode Throughput (GB/s) vs Ratio (:1)
# ===========================================================================
ax_hero.set_xscale("log")
ax_hero.set_yscale("log")
ax_hero.set_xlim(0.10, 3200)
ax_hero.set_ylim(1.7, 310)
ax_hero.grid(True, which="major", color=GRID, linewidth=0.9, alpha=0.85)
ax_hero.grid(True, which="minor", color=GRID, linewidth=0.45, alpha=0.45)

# Highlight "Real-time Ultra-Compression Frontier" quadrant
quad = patches.FancyBboxPatch(
    (220, 40), 2600, 240,
    boxstyle="round,pad=0.02,rounding_size=0.08",
    facecolor="#00E5FF", alpha=0.075, edgecolor="#00E5FF",
    linestyle="--", linewidth=1.3, zorder=1
)
ax_hero.add_patch(quad)
ax_hero.text(255, 240, "高速 × 超高圧縮領域",
             fontsize=10.5, color=CYAN, fontweight="bold", alpha=0.95)

# Plot ASTC 3D (CPU 8T)
ax_hero.plot([p[1] for p in astc_3d], [p[2] for p in astc_3d],
             color=PURPLE, linestyle="--", linewidth=1.8, alpha=0.85, zorder=3)
ax_hero.scatter([p[1] for p in astc_3d], [p[2] for p in astc_3d],
                s=110, marker="s", color=PURPLE, edgecolor="#0B1020", linewidth=1.2,
                label="ASTC 3D（CPU AVX2 8T）", zorder=4)
ax_hero.annotate("ASTC 3D 6³\n1.27 MB / 0.21 GB/s\nRMSE 0.16%",
                 xy=(0.210, 52.75), xytext=(0.45, 78),
                 color="#DDD6FE", fontsize=9.2,
                 arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.1))
ax_hero.annotate("ASTC 3D 4³\n4.19 MB / 0.35 GB/s",
                 xy=(0.346, 16.0), xytext=(0.65, 9.2),
                 color="#DDD6FE", fontsize=8.8,
                 arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.0))

# Plot NanoVDB CUDA
ax_hero.scatter([nanovdb[1]], [nanovdb[2]], s=130, marker="D",
                color=SLATE, edgecolor="#E2E8F0", linewidth=1.2,
                label="NanoVDB Rgba8（CUDA GPU）", zorder=4)
ax_hero.annotate("NanoVDB Rgba8\n27.5 MB (2.44:1) / 9.6 GB/s",
                 xy=(9.57, 2.44), xytext=(22, 2.1),
                 color="#CBD5E1", fontsize=8.8,
                 arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=1.0))

# Plot ZFP CUDA RGBA (solid for good quality, X for collapsed 1bpp)
zfp_ok = zfp_rgba[:3]
zfp_bad = zfp_rgba[3]
ax_hero.plot([p[1] for p in zfp_ok], [p[2] for p in zfp_ok],
             color=ORANGE, linestyle="-", linewidth=2.2, alpha=0.9, zorder=3)
ax_hero.plot([zfp_ok[-1][1], zfp_bad[1]], [zfp_ok[-1][2], zfp_bad[2]],
             color=PINK, linestyle=":", linewidth=2.0, alpha=0.85, zorder=3)
ax_hero.scatter([p[1] for p in zfp_ok], [p[2] for p in zfp_ok],
                s=120, marker="^", color=ORANGE, edgecolor="#0B1020", linewidth=1.2,
                label="ZFP CUDA RGBA（GPU, 8/4/2 bpp）", zorder=4)
ax_hero.scatter([zfp_bad[1]], [zfp_bad[2]],
                s=150, marker="X", color=PINK, edgecolor="#FFF1F2", linewidth=1.1,
                label="ZFP CUDA 1 bpp（RMSE 6.75% 崩壊）", zorder=5)

ax_hero.annotate("ZFP 2bpp (16:1)\n4.19 MB / 172 GB/s\nRMSE 0.18%",
                 xy=(172.2, 16.0), xytext=(18, 22),
                 color="#FED7AA", fontsize=9.2,
                 arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.1))
ax_hero.annotate("ZFP 1bpp (32:1)\n2.10 MB / 173 GB/s\nRMSE 6.75%（品質崩壊）",
                 xy=(172.8, 32.0), xytext=(11, 46),
                 color="#FDA4AF", fontsize=9.2, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=PINK, lw=1.2))
ax_hero.annotate("ZFP 8bpp (4:1)\n16.8 MB / 58 GB/s",
                 xy=(57.6, 4.0), xytext=(22, 5.2),
                 color="#FED7AA", fontsize=8.6,
                 arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.9))

# Plot Analytical BC7 HW
ax_hero.scatter([bc7_hw[1]], [bc7_hw[2]], s=130, marker="P",
                color="#38BDF8", edgecolor="#0B1020", linewidth=1.2,
                label="Analytical BC7 HW（4:1, GPU）", zorder=4)
ax_hero.annotate("BC7 HW (4:1)\n16.8 MB / 139 GB/s\nRMSE 0.20%",
                 xy=(139.2, 4.0), xytext=(240, 3.0),
                 color="#BAE6FD", fontsize=9.0,
                 arrowprops=dict(arrowstyle="->", color="#38BDF8", lw=1.0))

# Plot BC7f-VBC3D Optimized (M8, M9, M10, M11 + M12)
ax_hero.plot([p[1] for p in bc7f_cg], [p[2] for p in bc7f_cg],
             color=CYAN, linewidth=2.4, alpha=0.85, zorder=4)
ax_hero.scatter([p[1] for p in bc7f_cg[:3]], [p[2] for p in bc7f_cg[:3]],
                s=130, marker="o", color=CYAN, edgecolor="#0B1020", linewidth=1.3,
                label="BC7f-VBC3D Control Grid（E6 最適化）", zorder=5)

# M12 Adaptive
ax_hero.scatter([bc7f_m12[1]], [bc7f_m12[2]], s=155, marker="D",
                color=GREEN, edgecolor="#0B1020", linewidth=1.3,
                label="BC7f-VBC3D M12 Adaptive（E7 最適化）", zorder=5)

# HERO STAR: M11 (128:1, 697 GB/s, 0.524 MB, RMSE 0.18%)
m11 = bc7f_cg[3]
ax_hero.scatter([m11[1]], [m11[2]], s=720, marker="*",
                color=GOLD, edgecolor="#FFFFFF", linewidth=1.6, zorder=7,
                label="★ 提案手法 M11（0.524 MB / 697 GB/s / RMSE 0.18%）")
# Subtle halo ring
ax_hero.scatter([m11[1]], [m11[2]], s=1300, marker="o",
                facecolors="none", edgecolors=GOLD, linewidth=1.4, alpha=0.45, zorder=6)

# Callout box for M11 (placed cleanly to the left with zero overlap)
ax_hero.annotate(
    "★ BC7f-VBC3D M11 (128:1)\n"
    "67.1 MB → 0.524 MB (99.22% 削減)\n"
    "697 GB/s (0.096 ms)｜RMSE 0.18%",
    xy=(m11[1], m11[2]), xytext=(1.8, 128),
    color="#FEF9C3", fontsize=10.2, fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.45", facecolor="#1E293B", edgecolor=GOLD, lw=1.8),
    arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=2.0, connectionstyle="arc3,rad=-0.10"),
    zorder=8
)

# Annotations for M8, M10, M12
ax_hero.annotate("M8 (16:1, 1TPB)\n4.19 MB / 1,212 GB/s*\nRMSE 0.11%",
                 xy=(1212.1, 16.0), xytext=(480, 6.2),
                 color="#A5F3FC", fontsize=8.8,
                 arrowprops=dict(arrowstyle="->", color=CYAN, lw=1.1))
ax_hero.annotate("M10 (58.5:1)\n1.15 MB / 341 GB/s\nRMSE 0.17%",
                 xy=(340.9, 58.51), xytext=(620, 44),
                 color="#A5F3FC", fontsize=8.8,
                 arrowprops=dict(arrowstyle="->", color=CYAN, lw=1.0))
ax_hero.annotate("M12 Adaptive (146:1)\n0.458 MB / 293 GB/s",
                 xy=(292.6, 146.43), xytext=(22, 222),
                 color="#A7F3D0", fontsize=8.8,
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.0))

ax_hero.set_title("① 速度 × 圧縮比 マップ（右上ほど高速かつ高圧縮）",
                  fontsize=13.0, fontweight="bold", color=TEXT, pad=12)
ax_hero.set_xlabel("エンコードスループット（GB/s, 対数軸：非圧縮入力サイズ 67.1 MB ÷ エンコード時間）",
                   fontsize=10.5, color=TEXT, labelpad=8)
ax_hero.set_ylabel("実効圧縮比（倍, 対数軸）", fontsize=10.8, color=TEXT, labelpad=6)

leg = ax_hero.legend(loc="lower left", fontsize=8.4, frameon=True, markerscale=0.58,
                     facecolor="#0E1529", edgecolor="#334155", labelcolor=TEXT)

# ===========================================================================
# PANEL 2 (Top Right): Compressed Size Comparison (67.1 MB -> 0.524 MB)
# ===========================================================================
size_items = [
    ("非圧縮 RGBA8",               67.11, "#475569", "67.11 MB（基準 1:1）"),
    ("NanoVDB Rgba8 (GPU)",        27.51, SLATE,     "27.51 MB（59.0% 削減）"),
    ("BC7 HW / ZFP 8bpp (4:1)",    16.78, "#38BDF8", "16.78 MB（75.0% 削減）"),
    ("ZFP 2bpp / ASTC 4³ (16:1)",   4.19, ORANGE,    "4.19 MB（93.8% 削減｜RMSE 0.18%）"),
    ("ZFP 1bpp (32:1)",             2.10, PINK,      "2.10 MB（96.9% 削減｜※RMSE 6.75% 崩壊）"),
    ("ASTC 3D 6³ (CPU 8T)",         1.27, PURPLE,    "1.27 MB（98.1% 削減｜0.21 GB/s）"),
    ("★ BC7f-VBC3D M11 (128:1)",   0.524, GOLD,      "0.524 MB（99.22% 削減｜697 GB/s・RMSE 0.18%）"),
]

y_pos = np.arange(len(size_items))
vals  = [it[1] for it in size_items]
cols  = [it[2] for it in size_items]

ax_size.set_xscale("log")
ax_size.set_xlim(0.25, 3800)
ax_size.grid(True, axis="x", which="major", color=GRID, linewidth=0.8, alpha=0.8)
bars = ax_size.barh(y_pos, vals, height=0.62, color=cols, edgecolor="#0B1020", linewidth=1.0, zorder=3)
# Glow border on M11 bar
bars[-1].set_edgecolor("#FFFFFF")
bars[-1].set_linewidth(1.8)

for idx, (lbl, v, col, txt) in enumerate(size_items):
    is_hero = (idx == len(size_items) - 1)
    ax_size.text(v * 1.18, idx, txt, va="center", ha="left",
                 fontsize=9.6 if is_hero else 8.9,
                 fontweight="bold" if is_hero else "normal",
                 color=GOLD if is_hero else ( "#FDA4AF" if col == PINK else TEXT))

ax_size.set_yticks(y_pos)
ax_size.set_yticklabels([it[0] for it in size_items], fontsize=9.8)
for tick_idx, tick_lbl in enumerate(ax_size.get_yticklabels()):
    if tick_idx == len(size_items) - 1:
        tick_lbl.set_color(GOLD)
        tick_lbl.set_fontweight("bold")
ax_size.invert_yaxis()
ax_size.set_xlabel("圧縮後データサイズ（MB, 対数軸：小さいほど高圧縮）", fontsize=10.2, color=TEXT, labelpad=6)
ax_size.set_title("② データサイズ比較（67.1 MB → 0.524 MB / 99.22% 削減）",
                  fontsize=13.0, fontweight="bold", color=TEXT, pad=10)

# ===========================================================================
# PANEL 3 (Bottom Right): Compression Ratio vs Normalized RMSE (%)
# ===========================================================================
ax_rmse.set_xscale("log")
ax_rmse.set_yscale("log")
ax_rmse.set_xlim(3.2, 200)
ax_rmse.set_ylim(0.04, 14.0)
ax_rmse.grid(True, which="major", color=GRID, linewidth=0.85, alpha=0.85)
ax_rmse.grid(True, which="minor", color=GRID, linewidth=0.4, alpha=0.4)

# Reference horizontal guide at 0.20% RMSE
ax_rmse.axhline(0.20, color=GREEN, linestyle=":", linewidth=1.3, alpha=0.65, zorder=2)
ax_rmse.text(3.5, 0.225, "高精度ライン（RMSE ≤ 0.20% / PSNR ≥ 54 dB）",
             fontsize=8.8, color=GREEN, alpha=0.9)

# ZFP RGBA curve (showing collapse at 32:1)
ax_rmse.plot([p[2] for p in zfp_rgba], [p[4] for p in zfp_rgba],
             color=ORANGE, linewidth=2.3, marker="^", markersize=8.5,
             markeredgecolor="#0B1020", label="ZFP CUDA RGBA", zorder=4)
ax_rmse.scatter([32.0], [6.751], s=140, marker="X", color=PINK, edgecolor="#FFF1F2", zorder=5)
ax_rmse.annotate("ZFP 1bpp (32:1)\nRMSE 6.75% へ急悪化",
                 xy=(32.0, 6.751), xytext=(45, 5.2),
                 color="#FDA4AF", fontsize=9.2, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=PINK, lw=1.2))

# ASTC 3D curve
ax_rmse.plot([p[2] for p in astc_3d], [p[4] for p in astc_3d],
             color=PURPLE, linestyle="--", linewidth=1.9, marker="s", markersize=7.5,
             markeredgecolor="#0B1020", label="ASTC 3D（CPU 8T）", zorder=4)

# Analytical BC7 HW
ax_rmse.scatter([4.0], [0.199], s=110, marker="P", color="#38BDF8",
                edgecolor="#0B1020", label="Analytical BC7 HW", zorder=4)

# BC7f-VBC3D curve (stays flat at 0.11% - 0.18% up to 128:1!)
ax_rmse.plot([p[2] for p in bc7f_cg], [p[4] for p in bc7f_cg],
             color=CYAN, linewidth=2.6, marker="o", markersize=8.5,
             markeredgecolor="#0B1020", label="BC7f-VBC3D（M8〜M11）", zorder=5)

# Highlight M11 star
ax_rmse.scatter([128.0], [0.179], s=480, marker="*", color=GOLD,
                edgecolor="#FFFFFF", linewidth=1.4, zorder=7)
ax_rmse.annotate("★ M11 (128:1)\nRMSE 0.18%\n(54.9 dB)",
                 xy=(128.0, 0.179), xytext=(55, 0.48),
                 color="#FEF9C3", fontsize=9.8, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.32", facecolor="#1E293B", edgecolor=GOLD, lw=1.5),
                 arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=1.7),
                 zorder=8)

ax_rmse.set_xticks([4, 8, 16, 32, 64, 128])
ax_rmse.set_xticklabels(["4:1", "8:1", "16:1", "32:1", "64:1", "128:1"])
ax_rmse.set_yticks([0.05, 0.1, 0.2, 0.5, 1.0, 5.0, 10.0])
ax_rmse.set_yticklabels(["0.05%", "0.1%", "0.2%", "0.5%", "1%", "5%", "10%"])

ax_rmse.set_xlabel("実効圧縮比（倍, 対数軸：右ほど高圧縮）", fontsize=10.2, color=TEXT, labelpad=6)
ax_rmse.set_ylabel("正規化 RMSE（%, 対数軸：低いほど高品質）", fontsize=10.2, color=TEXT, labelpad=6)
ax_rmse.set_title("③ 圧縮比 vs 正規化 RMSE（128:1 でも誤差 0.18% を維持）",
                  fontsize=13.0, fontweight="bold", color=TEXT, pad=10)
ax_rmse.legend(loc="upper left", fontsize=8.8, frameon=True,
               facecolor="#0E1529", edgecolor="#334155", labelcolor=TEXT)

# Footer note
fig.text(0.032, 0.018,
         "注：M8 1TPB の 256³ 実測 1,212 GB/s は L2 キャッシュ常駐効果を含む（512³ / 512 MiB DRAM 帯域律速時は 739 GB/s）。M11 1TPB は 256³ で 697 GB/s（0.096 ms）。"
         " NanoVDB Rgba8 は非空ボクセル可逆のため RMSE 曲線外。出典：BC7f-VBC3D ベンチマーク実測 CSV（120 warmup / 600 measure）。",
         fontsize=8.8, color=MUTED)

fig.savefig(OUT_PATH, dpi=150, facecolor=BG)
plt.close(fig)
print(f"Saved: {OUT_PATH}")
