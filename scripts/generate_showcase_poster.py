import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import matplotlib.ticker as ticker

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = Path(r"C:\Users\rauzi\.gemini\antigravity\brain\840f3c64-e30f-4171-95ee-49e061b5bcdd\scratch\showcase_raw")
OUT_DIR = ROOT / "benchmark_results" / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_f16_rgb(path: Path, w=1280, h=720, gain=1.08, gamma=1.0 / 2.2):
    arr = np.fromfile(path, dtype=np.float16).reshape(h, w, 4).astype(np.float32)
    # Subtract tiny background floor, apply exposure gain + sRGB gamma so volumetric colors pop crisply
    rgb = np.clip(arr[:, :, :3] * gain, 0.0, 1.0)
    srgb = np.power(rgb, gamma)
    # Mild S-curve contrast boost (identical for orig & comp!)
    srgb = np.clip((srgb - 0.04) * 1.12 + 0.02, 0.0, 1.0)
    return (srgb * 255.0 + 0.5).astype(np.uint8)


def crop_center_square_ish(img_u8: np.ndarray, crop_w=760, crop_h=560):
    h, w, _ = img_u8.shape
    x0 = (w - crop_w) // 2
    y0 = (h - crop_h) // 2
    return img_u8[y0:y0 + crop_h, x0:x0 + crop_w].copy()


def build_split_render(name: str, gain=1.12):
    orig = crop_center_square_ish(load_f16_rgb(RAW_DIR / f"{name}_orig.f16", gain=gain))
    comp = crop_center_square_ish(load_f16_rgb(RAW_DIR / f"{name}_comp.f16", gain=gain))
    diff = crop_center_square_ish(load_f16_rgb(RAW_DIR / f"{name}_diff.f16", gain=1.0, gamma=1.0))

    h, w, _ = orig.shape
    mid = w // 2
    combined = np.zeros_like(orig)
    combined[:, :mid, :] = orig[:, :mid, :]
    combined[:, mid:, :] = comp[:, mid:, :]

    # Draw subtle glowing vertical divider line at split position
    combined[:, mid - 1:mid + 1, :] = np.array([226, 232, 240], dtype=np.uint8)
    return combined, diff


def make_showcase():
    smoke_img, smoke_diff = build_split_render("smoke_m11", gain=1.18)
    vortex_img, vortex_diff = build_split_render("vortex_m10", gain=1.15)
    meta_img, meta_diff = build_split_render("metaballs_m12", gain=1.18)

    fig = plt.figure(figsize=(19.2, 11.4), dpi=150, facecolor="#070B14")
    # Background subtle gradient via full-figure image axis
    bg_ax = fig.add_axes([0, 0, 1, 1], zorder=0)
    bg_ax.axis("off")
    yy = np.linspace(0, 1, 256)[:, None]
    xx = np.linspace(0, 1, 256)[None, :]
    r = 7 + 8 * (1 - yy) + 6 * np.exp(-((xx - 0.15) ** 2 + (yy - 0.1) ** 2) * 8)
    g = 11 + 12 * (1 - yy) + 18 * np.exp(-((xx - 0.85) ** 2 + (yy - 0.15) ** 2) * 7)
    b = 20 + 22 * (1 - yy) + 28 * np.exp(-((xx - 0.5) ** 2 + (yy - 0.1) ** 2) * 5)
    bg_rgb = np.stack([r, g, b], axis=-1) / 255.0
    bg_ax.imshow(np.clip(bg_rgb, 0, 1), aspect="auto", extent=[0, 1, 0, 1])

    # Top accent glow rule
    bg_ax.plot([0.025, 0.975], [0.875, 0.875], color="#38BDF8", alpha=0.35, lw=1.2)

    # -----------------------------------------------------------------------
    # Header Banner
    # -----------------------------------------------------------------------
    fig.text(
        0.028, 0.962,
        "REALTIME 3D VOLUME COMPRESSION   |   D3D12 / HLSL SM 6.6   |   NVIDIA GeForce RTX 5070 Ti   |   256³ RGBA8 (64.0 MiB)",
        color="#38BDF8", fontsize=10.5, fontweight="bold", family="DejaVu Sans"
    )
    fig.text(
        0.028, 0.922,
        "64 MiB の動的 3D ボリュームを GPU 上で 0.4 ms・最大 160:1 にリアルタイム圧縮",
        color="#F8FAFC", fontsize=21.5, fontweight="bold"
    )
    fig.text(
        0.028, 0.889,
        "3D Control Grid (M8–M11) & Adaptive Sparse VBC3D (M12)  —  分離型最小二乗フィッティング + GPU Prefix Sum による完全 GPU 常駐・CPU 転送ゼロ圧縮パイプライン",
        color="#94A3B8", fontsize=11.0
    )

    # Top-right KPI pill
    kpi_box = FancyBboxPatch((0.775, 0.892), 0.198, 0.082, boxstyle="round,pad=0.008,rounding_size=0.012",
                             facecolor="#0F1D36", edgecolor="#10B981", linewidth=1.6, transform=fig.transFigure, zorder=2)
    fig.patches.append(kpi_box)
    fig.text(0.874, 0.949, "MAX SPEEDUP vs ASTC 3D", color="#34D399", fontsize=8.5, fontweight="bold", ha="center", family="DejaVu Sans")
    fig.text(0.874, 0.916, "840× FASTER  (0.38 ms)", color="#F8FAFC", fontsize=14.5, fontweight="bold", ha="center", family="DejaVu Sans")
    fig.text(0.874, 0.898, "GPU Frame 1.19 ms (839 FPS @ 128:1)", color="#CBD5E1", fontsize=8.5, ha="center", family="DejaVu Sans")

    # -----------------------------------------------------------------------
    # Middle Row: 3 Real Rendered Volume Cards
    # -----------------------------------------------------------------------
    cards = [
        {
            "x": 0.025, "img": smoke_img, "diff": smoke_diff,
            "accent": "#10B981", "badge": "128 : 1", "sub_badge": "64.0 → 0.50 MiB (-99.2%)",
            "title": "① Animated Smoke — M11 Control Grid 8³/2³",
            "split_right": "M11 128:1 (0.50 MiB)",
            "stats": "Encode 0.39 ms  |  Decode 0.12 ms  |  PSNR 54.8 dB (Img 73.5 dB)",
            "desc": "8³ ブロックをわずか 16 Byte (2³ 制御格子) で表現。\n4:1 BC7 (54.0 dB) 超の画質を 1/32 容量・0.39 ms で毎フレーム生成。",
        },
        {
            "x": 0.348, "img": vortex_img, "diff": vortex_diff,
            "accent": "#38BDF8", "badge": "58.5 : 1", "sub_badge": "64.0 → 1.09 MiB (-98.3%)",
            "title": "② 3D Vortex — M10 Control Grid 8³/3³ (35B)",
            "split_right": "M10 58.5:1 (1.09 MiB)",
            "stats": "Encode 0.49–1.05 ms  |  Decode 0.21 ms  |  35B Tight Pack",
            "desc": "3³=27 制御点を ByteAddressBuffer に 35B 緊密パック。\n高周波な渦構造でも ASTC 3D 6³ と同等画質を 650 倍高速に達成。",
        },
        {
            "x": 0.671, "img": meta_img, "diff": meta_diff,
            "accent": "#F59E0B", "badge": "161 : 1", "sub_badge": "64.0 → 0.40 MiB (-99.4%)",
            "title": "③ Dynamic Metaballs — M12 Adaptive & Sparse",
            "split_right": "M12 Adaptive (0.40 MiB)",
            "stats": "Encode 0.41 ms  |  Decode 0.10 ms  |  PSNR 48.3 dB (Img 69.8 dB)",
            "desc": "7 モード適応圧縮 (Empty 0B / Const 4B / CG / VBC3D / Raw)。\nGPU Blelloch Prefix Sum で可変長パックを完全 GPU 完結。",
        },
    ]

    card_w = 0.304
    card_y = 0.395
    card_h = 0.460

    for c in cards:
        # Card frame
        frame = FancyBboxPatch((c["x"], card_y), card_w, card_h,
                               boxstyle="round,pad=0.004,rounding_size=0.012",
                               facecolor="#0E172A", edgecolor="#1E293B", linewidth=1.3,
                               transform=fig.transFigure, zorder=2)
        fig.patches.append(frame)

        # Colored top bar on card
        top_bar = FancyBboxPatch((c["x"] + 0.004, card_y + card_h - 0.004), card_w - 0.008, 0.004,
                                 boxstyle="square,pad=0", facecolor=c["accent"], edgecolor="none",
                                 transform=fig.transFigure, zorder=3)
        fig.patches.append(top_bar)

        # Card Title
        fig.text(c["x"] + 0.010, card_y + card_h - 0.028, c["title"],
                 color="#F8FAFC", fontsize=11.0, fontweight="bold", zorder=4)

        # Rendered image area
        img_ax = fig.add_axes([c["x"] + 0.008, card_y + 0.095, card_w - 0.016, card_h - 0.135], zorder=3)
        img_ax.imshow(c["img"])
        img_ax.set_xticks([])
        img_ax.set_yticks([])
        for sp in img_ax.spines.values():
            sp.set_edgecolor("#334155")
            sp.set_linewidth(1.0)

        # Split labels inside render
        img_ax.text(0.025, 0.955, "◀ Original (64.0 MiB)", transform=img_ax.transAxes,
                    color="#E2E8F0", fontsize=7.8, fontweight="bold", va="top", ha="left",
                    bbox=dict(boxstyle="round,pad=0.22", fc="#020617", ec="#475569", lw=0.7, alpha=0.80))
        img_ax.text(0.975, 0.955, f"{c['split_right']} ▶", transform=img_ax.transAxes,
                    color=c["accent"], fontsize=7.8, fontweight="bold", va="top", ha="right",
                    bbox=dict(boxstyle="round,pad=0.22", fc="#020617", ec=c["accent"], lw=0.9, alpha=0.85))

        # Big Compression Ratio Badge (bottom-left of render)
        img_ax.text(0.03, 0.045, f"{c['badge']}\n{c['sub_badge']}", transform=img_ax.transAxes,
                    color="#FFFFFF", fontsize=9.2, fontweight="bold", va="bottom", ha="left",
                    bbox=dict(boxstyle="round,pad=0.30", fc="#020617", ec=c["accent"], lw=1.3, alpha=0.86))

        # Inset 15x Error Heatmap (bottom-right of render)
        inset = img_ax.inset_axes([0.74, 0.03, 0.24, 0.28])
        inset.imshow(c["diff"])
        inset.set_xticks([])
        inset.set_yticks([])
        for sp in inset.spines.values():
            sp.set_edgecolor("#94A3B8")
            sp.set_linewidth(0.8)
        inset.text(0.5, 0.06, "15× Diff", transform=inset.transAxes,
                   color="#F8FAFC", fontsize=6.5, fontweight="bold", ha="center", va="bottom",
                   bbox=dict(boxstyle="round,pad=0.12", fc="#020617", ec="none", alpha=0.75))

        # Bottom metrics pill & description inside card
        fig.text(c["x"] + 0.011, card_y + 0.068, c["stats"],
                 color=c["accent"], fontsize=8.6, fontweight="bold", family="DejaVu Sans", zorder=4)
        fig.text(c["x"] + 0.011, card_y + 0.014, c["desc"],
                 color="#CBD5E1", fontsize=8.0, zorder=4, va="bottom", linespacing=1.4)

    # -----------------------------------------------------------------------
    # Bottom Row: 3 Infographic Panels (Architecture + Speed Bar + R-D Curve)
    # -----------------------------------------------------------------------
    bot_y = 0.025
    bot_h = 0.345

    # --- Panel 1: Architecture & Key Features ---
    p1_x, p1_w = 0.025, 0.375
    fig.patches.append(FancyBboxPatch((p1_x, bot_y), p1_w, bot_h,
                                      boxstyle="round,pad=0.004,rounding_size=0.012",
                                      facecolor="#0E172A", edgecolor="#1E293B", linewidth=1.3,
                                      transform=fig.transFigure, zorder=2))
    fig.text(p1_x + 0.012, bot_y + bot_h - 0.028, "本手法のコアアーキテクチャと 3 つの特徴",
             color="#F8FAFC", fontsize=11.5, fontweight="bold", zorder=4)

    # Pipeline diagram axis
    diag_ax = fig.add_axes([p1_x + 0.010, bot_y + 0.165, p1_w - 0.020, 0.140], zorder=3)
    diag_ax.set_xlim(0, 10)
    diag_ax.set_ylim(0, 2.2)
    diag_ax.axis("off")

    steps = [
        (0.05, 1.95, "#1E293B", "#64748B", "① 動的 3D 生成", "256³ RGBA8\n64.0 MiB"),
        (2.55, 2.25, "#0F2937", "#38BDF8", "② PCA + 分離 1D LS", "8³ ブロック 64スレッド\nPz⊗Py⊗Px 最小二乗"),
        (5.35, 2.20, "#2A1B0E", "#F59E0B", "③ 適応選択 + Scan", "7モード / 35B緊密\nGPU Prefix Sum"),
        (8.05, 1.90, "#0A2922", "#10B981", "④ 高速描画", "HW Tex3D / Direct\n0.4–1.7 ms"),
    ]
    for sx, sw, fc, ec, stitle, sbody in steps:
        box = FancyBboxPatch((sx, 0.25), sw, 1.65, boxstyle="round,pad=0.05,rounding_size=0.14",
                             facecolor=fc, edgecolor=ec, linewidth=1.5)
        diag_ax.add_patch(box)
        diag_ax.text(sx + sw * 0.5, 1.52, stitle, color="#F8FAFC", fontsize=8.2, fontweight="bold", ha="center", va="center")
        diag_ax.text(sx + sw * 0.5, 0.78, sbody, color="#CBD5E1", fontsize=7.3, ha="center", va="center")

    for ax_x in (2.05, 4.85, 7.60):
        diag_ax.annotate("", xy=(ax_x + 0.45, 1.07), xytext=(ax_x, 1.07),
                         arrowprops=dict(arrowstyle="->,head_width=0.25,head_length=0.25", color="#94A3B8", lw=1.6))

    # 3 bullet points under pipeline
    bullets = [
        ("● 100% GPU 常駐・CPU 転送ゼロ:", "生成→解析的圧縮→Prefix Sum パック→描画まで VRAM 完結。毎フレーム変形する煙・炎に対応。"),
        ("● 3D Control Grid + 分離型最小二乗:", "3D 連続場に適した低解像度制御格子(2³〜4³)と 1D 擬似逆行列により、16:1〜128:1 でも高画質。"),
        ("● 適応疎圧縮 (M12) & SW/Direct 両対応:", "誤差閾値で 45〜63 dB を自在に制御。VRAM 極小の Direct 描画と超高速 SW→HW Tex3D を切替可能。"),
    ]
    for bi, (bhead, btxt) in enumerate(bullets):
        by = bot_y + 0.125 - bi * 0.052
        fig.text(p1_x + 0.013, by, bhead, color="#38BDF8", fontsize=8.4, fontweight="bold", zorder=4)
        fig.text(p1_x + 0.020, by - 0.022, btxt, color="#CBD5E1", fontsize=7.8, zorder=4)

    # --- Panel 2: Encode Speed Comparison Bar Chart (Log Scale) ---
    p2_x, p2_w = 0.415, 0.285
    fig.patches.append(FancyBboxPatch((p2_x, bot_y), p2_w, bot_h,
                                      boxstyle="round,pad=0.004,rounding_size=0.012",
                                      facecolor="#0E172A", edgecolor="#1E293B", linewidth=1.3,
                                      transform=fig.transFigure, zorder=2))
    fig.text(p2_x + 0.012, bot_y + bot_h - 0.028, "エンコード速度比較 (256³ Smoke / 対数軸)",
             color="#F8FAFC", fontsize=11.0, fontweight="bold", zorder=4)

    bar_ax = fig.add_axes([p2_x + 0.095, bot_y + 0.048, p2_w - 0.115, bot_h - 0.098], zorder=3, facecolor="#0B1222")
    bar_labels = [
        "M11 CG 8³/2³\n(128:1)",
        "M12 Adaptive\n(146:1)",
        "M1 BC7 HW\n(4:1)",
        "M10 CG 8³/3³\n(58.5:1)",
        "ZFP CUDA\nRGBA (4:1)",
        "NanoVDB GPU\nRgba8 (2.4:1)",
        "ASTC 3D 6³\nCPU 8T (53:1)",
    ]
    bar_vals = [0.385, 0.427, 0.482, 0.489, 1.164, 7.011, 319.83]
    bar_cols = ["#10B981", "#F59E0B", "#64748B", "#38BDF8", "#8B5CF6", "#D97706", "#EC4899"]

    y_pos = np.arange(len(bar_labels))
    bars = bar_ax.barh(y_pos, bar_vals, color=bar_cols, height=0.62, edgecolor="#0F172A", linewidth=0.7)
    bar_ax.set_xscale("log")
    bar_ax.set_xlim(0.15, 4800)
    bar_ax.invert_yaxis()
    bar_ax.set_yticks(y_pos)
    bar_ax.set_yticklabels(bar_labels, color="#E2E8F0", fontsize=7.6)
    bar_ax.tick_params(axis="x", colors="#94A3B8", labelsize=7.5)
    bar_ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    bar_ax.set_xlabel("Encode Time (ms)  [短いほど高速]", color="#94A3B8", fontsize=8.0)
    bar_ax.grid(True, axis="x", linestyle="--", alpha=0.22, color="#64748B")
    bar_ax.axvline(16.67, color="#EF4444", linestyle=":", lw=1.1, alpha=0.8)
    bar_ax.text(18.5, 0.35, "60 FPS\n(16.7ms)", color="#F87171", fontsize=6.8, va="top")
    for sp in ("top", "right"):
        bar_ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        bar_ax.spines[sp].set_color("#334155")

    for rect, val in zip(bars, bar_vals):
        tag = f"{val:.2f} ms" if val < 10 else f"{val:.1f} ms"
        if val > 100:
            tag += " (840×)"
        bar_ax.text(val * 1.15, rect.get_y() + rect.get_height() * 0.5, tag,
                    color="#F8FAFC", fontsize=7.5, fontweight="bold", va="center", ha="left")

    # --- Panel 3: Rate-Distortion Mini Curve (Ours vs ZFP / ASTC / BC7) ---
    p3_x, p3_w = 0.715, 0.260
    fig.patches.append(FancyBboxPatch((p3_x, bot_y), p3_w, bot_h,
                                      boxstyle="round,pad=0.004,rounding_size=0.012",
                                      facecolor="#0E172A", edgecolor="#1E293B", linewidth=1.3,
                                      transform=fig.transFigure, zorder=2))
    fig.text(p3_x + 0.012, bot_y + bot_h - 0.028, "圧縮率 × 画質 (R-D 優位性 / 256³)",
             color="#F8FAFC", fontsize=11.0, fontweight="bold", zorder=4)

    rd_ax = fig.add_axes([p3_x + 0.036, bot_y + 0.052, p3_w - 0.050, bot_h - 0.102], zorder=3, facecolor="#0B1222")
    rd_ax.set_xscale("log")
    rd_ax.set_xlim(3.0, 220.0)
    rd_ax.set_ylim(22.0, 68.0)
    rd_ax.set_xticks([4, 8, 16, 32, 64, 128])
    rd_ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x)}:1"))
    rd_ax.tick_params(colors="#94A3B8", labelsize=7.5)
    rd_ax.set_xlabel("実効圧縮比 (:1)  [右ほど高圧縮]", color="#94A3B8", fontsize=8.0)
    rd_ax.set_ylabel("PSNR (dB)", color="#94A3B8", fontsize=8.0)
    rd_ax.grid(True, linestyle="--", alpha=0.22, color="#64748B")
    for sp in ("top", "right"):
        rd_ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        rd_ax.spines[sp].set_color("#334155")

    # Plot curves (real 256^3 Animated Smoke measurements)
    # Control Grid M8..M11
    rd_ax.plot([16.0, 28.44, 58.51, 128.0], [59.88, 55.93, 55.84, 55.01],
               "-D", color="#10B981", lw=2.0, ms=6.0, label="Control Grid (Ours)", zorder=5)
    # M12 Adaptive sweep
    rd_ax.plot([8.04, 11.33, 19.42, 92.82, 145.66, 169.89], [63.63, 61.45, 59.12, 54.81, 51.55, 44.89],
               "-*", color="#F59E0B", lw=1.9, ms=7.5, label="M12 Adaptive (Ours)", zorder=6)
    # ZFP CUDA RGBA
    rd_ax.plot([4.0, 8.0, 16.0, 32.0], [64.85, 61.65, 54.85, 23.41],
               "--^", color="#A78BFA", lw=1.6, ms=5.5, label="ZFP CUDA RGBA", zorder=4)
    # ASTC 3D
    rd_ax.plot([6.59, 16.0, 29.83, 52.75], [59.73, 58.06, 56.99, 55.97],
               ":X", color="#F472B6", lw=1.5, ms=5.5, label="ASTC 3D (CPU)", zorder=3)
    # BC7 HW
    rd_ax.scatter([4.0], [54.01], marker="s", s=45, color="#94A3B8", edgecolors="#F8FAFC", lw=0.7, label="BC7 HW (4:1)", zorder=4)

    # Key callout annotations inside mini R-D
    rd_ax.annotate("M8: 16:1\n59.9 dB", xy=(16.0, 59.88), xytext=(18.5, 63.2),
                   color="#34D399", fontsize=6.8, fontweight="bold",
                   arrowprops=dict(arrowstyle="-", color="#34D399", lw=0.8))
    rd_ax.annotate("M11: 128:1\n55.0 dB", xy=(128.0, 55.01), xytext=(62.0, 45.0),
                   color="#34D399", fontsize=6.8, fontweight="bold",
                   arrowprops=dict(arrowstyle="-", color="#34D399", lw=0.8))
    rd_ax.annotate("ZFP 32:1\n崩壊", xy=(32.0, 23.41), xytext=(44.0, 25.5),
                   color="#C4B5FD", fontsize=6.8,
                   arrowprops=dict(arrowstyle="-", color="#A78BFA", lw=0.8))

    leg = rd_ax.legend(loc="lower left", fontsize=6.6, frameon=True, facecolor="#0F172A", edgecolor="#334155")
    for text in leg.get_texts():
        text.set_color("#E2E8F0")

    out_png = OUT_DIR / "showcase_method_overview.png"
    fig.savefig(out_png, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved showcase image: {out_png}")


if __name__ == "__main__":
    make_showcase()
