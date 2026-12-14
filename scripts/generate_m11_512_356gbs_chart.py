#!/usr/bin/env python3
"""
Generate high-impact 512^3 comparison chart highlighting BC7f-VBC3D M11 (E6):
  537 MB -> 4.19 MB (99.22% reduction, 128:1), 1.51 ms, 356 GB/s, PSNR 59.8 dB (RMSE 0.10%)
All data points are real GPU/CPU measurements on the exact same 512^3 RGBA8 Animated Smoke
volume (536,870,912 bytes = 512 MiB) on NVIDIA GeForce RTX 5070 Ti.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import numpy as np

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_PATH = os.path.join("docs", "images", "comparison_512_m11_356gbs.png")
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

# ---------------------------------------------------------------------------
# Verified real measurements on 512^3 RGBA8 Animated Smoke (536.870912 MB)
# ---------------------------------------------------------------------------
ORIG_MB = 536.870912

# (label, throughput_GBs, ratio, size_MB, rmse_pct, psnr_dB, enc_ms)
bc7f_cg = [
    ("M8 (16:1)",   739.4,  16.00, 33.554, 0.0725, 62.79, 0.726),
    ("M9 (28.4:1)", 281.4,  28.44, 18.874, 0.0986, 60.12, 1.908),
    ("M10 (58.5:1)", 325.8, 58.51,  9.175, 0.0994, 60.05, 1.648),
    ("M11 (128:1)", 356.2, 128.00,  4.194, 0.1027, 59.77, 1.507),
]
bc7f_m12 = ("M12 Adaptive\n(162.7:1)", 317.8, 162.70, 3.300, 0.2208, 53.12, 1.689)

zfp_rgba = [
    ("ZFP 8bpp (4:1)",   67.08,  4.00, 134.218, 0.0472, 66.52, 8.003),
    ("ZFP 4bpp (8:1)",   95.43,  8.00,  67.109, 0.0708, 63.00, 5.626),
    ("ZFP 2bpp (16:1)", 192.14, 16.00,  33.554, 0.1294, 57.76, 2.794),
    ("ZFP 1bpp (32:1)", 199.83, 32.00,  16.777, 6.7601, 23.40, 2.687),
]

astc_3d = [
    ("ASTC 3D 4³ (16:1)",  0.324, 16.00, 33.554, 0.0946, 60.48, 1656.1),
    ("ASTC 3D 5³ (30.7:1)", 0.266, 30.71, 17.484, 0.1053, 59.55, 2019.3),
    ("ASTC 3D 6³ (52.8:1)", 0.214, 52.75, 10.177, 0.1150, 58.79, 2505.5),
]

nanovdb = ("NanoVDB Rgba8\n(2.64:1, GPU)", 10.21, 2.64, 203.118, 0.0, 105.9, 52.585)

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
         "BC7f-VBC3D（512³ 大規模ボリューム）：537 MB → 4.19 MB を 1.51 ms でリアルタイム圧縮",
         fontsize=21.5, fontweight="bold", color=TEXT)
fig.text(0.032, 0.905,
         "同一データ条件：512³ RGBA8 煙ボリューム（536.9 MB / 1.34億ボクセル / Active 33.2%）｜GPU：NVIDIA GeForce RTX 5070 Ti 実測",
         fontsize=11.5, color=MUTED)

kpis = [
    ("圧縮サイズ（M11 128:1）", "537 → 4.19 MB", "99.22% 削減（1/128）", CYAN),
    ("エンコード時間 / 速度",    "1.51 ms｜356 GB/s", "512 MiB DRAM 律速帯域で実測", GOLD),
    ("再構成品質（全RGBA）",     "59.8 dB（RMSE 0.10%）", "描画画像 PSNR 87.1 dB", GREEN),
    ("ZFP 2bpp / ASTC 6³ 比",  "8×小・1.85×速 / 1,663×速", "しかも両手法より高 PSNR（+1〜2 dB）", ORANGE),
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
    fig.text(x0 + 0.012, card_y + 0.062, k_title, fontsize=9.8, color=MUTED, fontweight="bold")
    fig.text(x0 + 0.012, card_y + 0.029, k_val,   fontsize=15.0, color=k_col, fontweight="bold")
    fig.text(x0 + 0.012, card_y + 0.007, k_sub,   fontsize=9.1, color=TEXT)

# ===========================================================================
# PANEL 1 (Left): Hero 2D Scatter — Encode Throughput (GB/s) vs Ratio (:1)
# ===========================================================================
ax_hero.set_xscale("log")
ax_hero.set_yscale("log")
ax_hero.set_xlim(0.10, 2200)
ax_hero.set_ylim(1.8, 340)
ax_hero.grid(True, which="major", color=GRID, linewidth=0.9, alpha=0.85)
ax_hero.grid(True, which="minor", color=GRID, linewidth=0.45, alpha=0.45)

# Highlight "Real-time Ultra-Compression Frontier" quadrant
quad = patches.FancyBboxPatch(
    (220, 42), 1650, 265,
    boxstyle="round,pad=0.02,rounding_size=0.08",
    facecolor="#00E5FF", alpha=0.075, edgecolor="#00E5FF",
    linestyle="--", linewidth=1.3, zorder=1
)
ax_hero.add_patch(quad)
ax_hero.text(250, 260, "高速 × 超高圧縮領域",
             fontsize=10.5, color=CYAN, fontweight="bold", alpha=0.95)

# Plot ASTC 3D (CPU 8T)
ax_hero.plot([p[1] for p in astc_3d], [p[2] for p in astc_3d],
             color=PURPLE, linestyle="--", linewidth=1.8, alpha=0.85, zorder=3)
ax_hero.scatter([p[1] for p in astc_3d], [p[2] for p in astc_3d],
                s=110, marker="s", color=PURPLE, edgecolor="#0B1020", linewidth=1.2,
                label="ASTC 3D（CPU AVX2 8T）", zorder=4)
ax_hero.annotate("ASTC 3D 6³\n10.2 MB / 2,505 ms\n0.21 GB/s｜58.8 dB",
                 xy=(0.214, 52.75), xytext=(0.50, 82),
                 color="#DDD6FE", fontsize=9.0,
                 arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.1))
ax_hero.annotate("ASTC 3D 4³\n33.6 MB / 1,656 ms",
                 xy=(0.324, 16.0), xytext=(0.65, 9.0),
                 color="#DDD6FE", fontsize=8.8,
                 arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.0))

# Plot NanoVDB CUDA
ax_hero.scatter([nanovdb[1]], [nanovdb[2]], s=130, marker="D",
                color=SLATE, edgecolor="#E2E8F0", linewidth=1.2,
                label="NanoVDB Rgba8（CUDA GPU）", zorder=4)
ax_hero.annotate("NanoVDB Rgba8\n203 MB (2.64:1) / 52.6 ms (10.2 GB/s)",
                 xy=(10.21, 2.64), xytext=(22, 2.2),
                 color="#CBD5E1", fontsize=8.8,
                 arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=1.0))

# Plot ZFP CUDA RGBA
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
                label="ZFP CUDA 1 bpp（RMSE 6.76% 崩壊）", zorder=5)

ax_hero.annotate("ZFP 2bpp (16:1)\n33.6 MB / 2.79 ms\n192 GB/s｜57.8 dB",
                 xy=(192.14, 16.0), xytext=(14, 21),
                 color="#FED7AA", fontsize=9.0,
                 arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.1))
ax_hero.annotate("ZFP 1bpp (32:1)\n16.8 MB / 2.69 ms\nRMSE 6.76%（品質崩壊）",
                 xy=(199.83, 32.0), xytext=(10, 48),
                 color="#FDA4AF", fontsize=9.0, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=PINK, lw=1.2))
ax_hero.annotate("ZFP 8bpp (4:1)\n134 MB / 8.00 ms",
                 xy=(67.08, 4.0), xytext=(120, 4.3),
                 color="#FED7AA", fontsize=8.6,
                 arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.9))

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

# HERO STAR: M11 (128:1, 356 GB/s, 1.51 ms, 4.19 MB)
m11 = bc7f_cg[3]
ax_hero.scatter([m11[1]], [m11[2]], s=720, marker="*",
                color=GOLD, edgecolor="#FFFFFF", linewidth=1.6, zorder=7,
                label="★ 提案手法 M11（4.19 MB / 1.51 ms / 356 GB/s）")
ax_hero.scatter([m11[1]], [m11[2]], s=1300, marker="o",
                facecolors="none", edgecolors=GOLD, linewidth=1.4, alpha=0.45, zorder=6)

# Callout box for M11
ax_hero.annotate(
    "★ BC7f-VBC3D M11 (128:1)\n"
    "537 MB → 4.19 MB (99.22% 削減)\n"
    "1.51 ms｜356 GB/s｜59.8 dB",
    xy=(m11[1], m11[2]), xytext=(1.5, 132),
    color="#FEF9C3", fontsize=10.2, fontweight="bold",
    bbox=dict(boxstyle="round,pad=0.45", facecolor="#1E293B", edgecolor=GOLD, lw=1.8),
    arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=2.0, connectionstyle="arc3,rad=-0.10"),
    zorder=8
)

# Annotations for M8, M10, M12
ax_hero.annotate("M8 (16:1, 1TPB)\n33.6 MB / 0.73 ms\n739 GB/s｜62.8 dB",
                 xy=(739.4, 16.0), xytext=(390, 6.2),
                 color="#A5F3FC", fontsize=8.8,
                 arrowprops=dict(arrowstyle="->", color=CYAN, lw=1.1))
ax_hero.annotate("M10 (58.5:1)\n9.18 MB / 1.65 ms\n326 GB/s",
                 xy=(325.8, 58.51), xytext=(580, 48),
                 color="#A5F3FC", fontsize=8.8,
                 arrowprops=dict(arrowstyle="->", color=CYAN, lw=1.0))
ax_hero.annotate("M12 Adaptive (163:1)\n3.30 MB / 1.69 ms / 318 GB/s",
                 xy=(317.8, 162.70), xytext=(15, 240),
                 color="#A7F3D0", fontsize=8.8,
                 arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.0))

ax_hero.set_title("① 512³ 速度 × 圧縮比 マップ（右上ほど高速かつ高圧縮）",
                  fontsize=13.0, fontweight="bold", color=TEXT, pad=12)
ax_hero.set_xlabel("エンコードスループット（GB/s, 対数軸：非圧縮 536.9 MB ÷ エンコード時間）",
                   fontsize=10.5, color=TEXT, labelpad=8)
ax_hero.set_ylabel("実効圧縮比（倍, 対数軸）", fontsize=10.8, color=TEXT, labelpad=6)

leg = ax_hero.legend(loc="lower left", fontsize=8.4, frameon=True, markerscale=0.58,
                     facecolor="#0E1529", edgecolor="#334155", labelcolor=TEXT)

# ===========================================================================
# PANEL 2 (Top Right): Compressed Size & Encode Time (537 MB -> 4.19 MB)
# ===========================================================================
size_items = [
    ("非圧縮 RGBA8 (512³)",         536.87, "#475569", "536.9 MB（基準 1:1）"),
    ("NanoVDB Rgba8 (GPU)",         203.12, SLATE,     "203.1 MB（62.2% 削減｜52.6 ms）"),
    ("ZFP CUDA 8bpp (4:1)",         134.22, "#38BDF8", "134.2 MB（75.0% 削減｜8.00 ms）"),
    ("ZFP 2bpp / ASTC 4³ (16:1)",    33.55, ORANGE,    "33.55 MB（93.8% 削減｜2.79 / 1,656 ms）"),
    ("ZFP 1bpp (32:1)",              16.78, PINK,      "16.78 MB（96.9% 削減｜※RMSE 6.76% 崩壊）"),
    ("ASTC 3D 6³ (CPU 8T)",          10.18, PURPLE,    "10.18 MB（98.1% 削減｜2,505 ms）"),
    ("★ BC7f-VBC3D M11 (128:1)",      4.19, GOLD,      "4.19 MB（99.22% 削減｜1.51 ms・356 GB/s）"),
]

y_pos = np.arange(len(size_items))
vals  = [it[1] for it in size_items]
cols  = [it[2] for it in size_items]

ax_size.set_xscale("log")
ax_size.set_xlim(2.0, 32000)
ax_size.grid(True, axis="x", which="major", color=GRID, linewidth=0.8, alpha=0.8)
bars = ax_size.barh(y_pos, vals, height=0.62, color=cols, edgecolor="#0B1020", linewidth=1.0, zorder=3)
bars[-1].set_edgecolor("#FFFFFF")
bars[-1].set_linewidth(1.8)

for idx, (lbl, v, col, txt) in enumerate(size_items):
    is_hero = (idx == len(size_items) - 1)
    ax_size.text(v * 1.18, idx, txt, va="center", ha="left",
                 fontsize=9.5 if is_hero else 8.8,
                 fontweight="bold" if is_hero else "normal",
                 color=GOLD if is_hero else ("#FDA4AF" if col == PINK else TEXT))

ax_size.set_yticks(y_pos)
ax_size.set_yticklabels([it[0] for it in size_items], fontsize=9.6)
for tick_idx, tick_lbl in enumerate(ax_size.get_yticklabels()):
    if tick_idx == len(size_items) - 1:
        tick_lbl.set_color(GOLD)
        tick_lbl.set_fontweight("bold")
ax_size.invert_yaxis()
ax_size.set_xlabel("圧縮後データサイズ（MB, 対数軸：小さいほど高圧縮）", fontsize=10.2, color=TEXT, labelpad=6)
ax_size.set_title("② 512³ データサイズ比較（537 MB → 4.19 MB / 99.22% 削減）",
                  fontsize=12.8, fontweight="bold", color=TEXT, pad=10)

# ===========================================================================
# PANEL 3 (Bottom Right): Compression Ratio vs Normalized RMSE (%) at 512^3
# ===========================================================================
ax_rmse.set_xscale("log")
ax_rmse.set_yscale("log")
ax_rmse.set_xlim(3.2, 200)
ax_rmse.set_ylim(0.035, 14.0)
ax_rmse.grid(True, which="major", color=GRID, linewidth=0.85, alpha=0.85)
ax_rmse.grid(True, which="minor", color=GRID, linewidth=0.4, alpha=0.4)

# Reference horizontal guide at 0.15% RMSE
ax_rmse.axhline(0.15, color=GREEN, linestyle=":", linewidth=1.3, alpha=0.65, zorder=2)
ax_rmse.text(3.5, 0.172, "高精度ライン（RMSE ≤ 0.15% / PSNR ≥ 56.5 dB）",
             fontsize=8.8, color=GREEN, alpha=0.9)

# ZFP RGBA curve
ax_rmse.plot([p[2] for p in zfp_rgba], [p[4] for p in zfp_rgba],
             color=ORANGE, linewidth=2.3, marker="^", markersize=8.5,
             markeredgecolor="#0B1020", label="ZFP CUDA RGBA", zorder=4)
ax_rmse.scatter([32.0], [6.7601], s=140, marker="X", color=PINK, edgecolor="#FFF1F2", zorder=5)
ax_rmse.annotate("ZFP 1bpp (32:1)\nRMSE 6.76% へ崩壊",
                 xy=(32.0, 6.7601), xytext=(46, 5.0),
                 color="#FDA4AF", fontsize=9.2, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=PINK, lw=1.2))

# ASTC 3D curve
ax_rmse.plot([p[2] for p in astc_3d], [p[4] for p in astc_3d],
             color=PURPLE, linestyle="--", linewidth=1.9, marker="s", markersize=7.5,
             markeredgecolor="#0B1020", label="ASTC 3D（CPU 8T）", zorder=4)

# BC7f-VBC3D curve (stays at 0.07% - 0.10% up to 128:1!)
ax_rmse.plot([p[2] for p in bc7f_cg], [p[4] for p in bc7f_cg],
             color=CYAN, linewidth=2.6, marker="o", markersize=8.5,
             markeredgecolor="#0B1020", label="BC7f-VBC3D（M8〜M11）", zorder=5)

# Highlight M11 star
ax_rmse.scatter([128.0], [0.1027], s=480, marker="*", color=GOLD,
                edgecolor="#FFFFFF", linewidth=1.4, zorder=7)
ax_rmse.annotate("★ M11 (128:1)\nRMSE 0.10%\n(59.8 dB)",
                 xy=(128.0, 0.1027), xytext=(52, 0.36),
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
ax_rmse.set_title("③ 512³ 圧縮比 vs 正規化 RMSE（128:1 でも ZFP 16:1 や ASTC 6³ より低誤差）",
                  fontsize=12.4, fontweight="bold", color=TEXT, pad=10)
ax_rmse.legend(loc="upper left", fontsize=8.8, frameon=True,
               facecolor="#0E1529", edgecolor="#334155", labelcolor=TEXT)

# Footer note
fig.text(0.032, 0.018,
         "計測条件：512³ RGBA8 Animated Smoke（536,870,912 B = 512 MiB, Active 33.2%）を RTX 5070 Ti（公称 DRAM 帯域 896 GB/s）で同一条件実測。"
         " M11 は 1.507 ms（356.2 GB/s）、M8 1TPB は 0.726 ms（739.4 GB/s, 理論帯域の 82.5%）。NanoVDB Rgba8 は非空可逆のため RMSE 曲線外。",
         fontsize=8.8, color=MUTED)

fig.savefig(OUT_PATH, dpi=150, facecolor=BG)
plt.close(fig)
print(f"Saved: {OUT_PATH}")
