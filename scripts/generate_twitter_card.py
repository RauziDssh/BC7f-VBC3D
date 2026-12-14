from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import matplotlib.ticker as ticker

plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = Path(r"C:\Users\rauzi\.gemini\antigravity\brain\840f3c64-e30f-4171-95ee-49e061b5bcdd\scratch\showcase_raw")
OUT_PNG = ROOT / "docs" / "images" / "twitter_bc7f_vbc3d_card.png"
OUT_PNG2 = ROOT / "benchmark_results" / "charts" / "twitter_bc7f_vbc3d_card.png"
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
OUT_PNG2.parent.mkdir(parents=True, exist_ok=True)


def tone_map(rgb_lin: np.ndarray, gain=1.22):
    # Apply identical linear exposure & sRGB gamma, subtracting the uniform dark background bias cleanly
    bg_lin = np.array([0.025, 0.032, 0.048], dtype=np.float32)
    fg = np.clip((rgb_lin - bg_lin * 0.85) * gain, 0.0, 1.0)
    srgb = np.power(fg, 1.0 / 2.2)
    # Add back sleek deep-navy studio backdrop (#090F1D)
    backdrop = np.array([9.0 / 255.0, 15.0 / 255.0, 29.0 / 255.0], dtype=np.float32)
    out = np.clip(backdrop + srgb * (1.0 - backdrop), 0.0, 1.0)
    return (out * 255.0 + 0.5).astype(np.uint8)


def crop_center(img_u8: np.ndarray, crop_w=640, crop_h=520):
    h, w, _ = img_u8.shape
    x0 = (w - crop_w) // 2
    y0 = (h - crop_h) // 2
    return img_u8[y0:y0 + crop_h, x0:x0 + crop_w].copy()


def main():
    W, H = 1280, 720
    d3d_orig = np.fromfile(RAW_DIR / "smoke_m9_t0_orig.f16", dtype=np.float16).reshape(H, W, 4).astype(np.float32)[:, :, :3]
    d3d_m9   = np.fromfile(RAW_DIR / "smoke_m9_t0_comp.f16", dtype=np.float16).reshape(H, W, 4).astype(np.float32)[:, :, :3]
    cu_orig  = np.fromfile(RAW_DIR / "cuda_orig_render.f32", dtype=np.float32).reshape(H, W, 4)[:, :, :3]
    cu_zfp   = np.fromfile(RAW_DIR / "zfp_1bpp_render.f32",  dtype=np.float32).reshape(H, W, 4)[:, :, :3]

    # Check if CUDA camera right vector is mirrored horizontally relative to D3D12
    diff_direct = float(np.mean(np.abs(d3d_orig - cu_orig)))
    diff_flipx  = float(np.mean(np.abs(d3d_orig - cu_orig[:, ::-1, :])))
    print(f"D3D12 vs CUDA orig mean abs diff: direct={diff_direct:.5f}, flipX={diff_flipx:.5f}")
    if diff_flipx < diff_direct:
        cu_orig = cu_orig[:, ::-1, :]
        cu_zfp  = cu_zfp[:, ::-1, :]
        print("Aligned CUDA horizontal camera orientation to match D3D12 exactly.")

    # Compute 10x error heatmaps for Ours M9 and ZFP CUDA
    def make_diff_heatmap(a, b, gain=12.0):
        err = np.mean(np.abs(a - b), axis=-1) * gain
        err = np.clip(err, 0.0, 1.0)
        # Turbo-like dark-blue -> cyan -> yellow -> red heatmap
        r = np.clip(err * 2.2 - 0.3, 0.0, 1.0)
        g = np.clip(1.5 - np.abs(err - 0.55) * 3.0, 0.0, 1.0) * np.clip(err * 4.0, 0.0, 1.0)
        bl = np.clip(0.18 + (1.0 - err) * 0.6, 0.0, 1.0) * (0.35 + 0.65 * np.clip(err * 5.0, 0.0, 1.0))
        hm = np.stack([r, g, bl], axis=-1)
        return (np.clip(hm, 0, 1) * 255.0 + 0.5).astype(np.uint8)

    img_orig = crop_center(tone_map(d3d_orig))
    img_m9   = crop_center(tone_map(d3d_m9))
    img_zfp  = crop_center(tone_map(cu_zfp))
    diff_m9  = crop_center(make_diff_heatmap(d3d_orig, d3d_m9, gain=12.0))
    diff_zfp = crop_center(make_diff_heatmap(cu_orig, cu_zfp, gain=12.0))

    # 16:9 Twitter/X optimal resolution: 1920 x 1080
    fig = plt.figure(figsize=(16.0, 9.0), dpi=120, facecolor="#070B14")
    bg_ax = fig.add_axes([0, 0, 1, 1], zorder=0)
    bg_ax.axis("off")

    yy = np.linspace(0, 1, 256)[:, None]
    xx = np.linspace(0, 1, 256)[None, :]
    r = 7 + 8 * (1 - yy) + 10 * np.exp(-((xx - 0.50) ** 2 + (yy - 0.05) ** 2) * 6)
    g = 11 + 12 * (1 - yy) + 22 * np.exp(-((xx - 0.50) ** 2 + (yy - 0.08) ** 2) * 5)
    b = 21 + 22 * (1 - yy) + 32 * np.exp(-((xx - 0.50) ** 2 + (yy - 0.08) ** 2) * 4)
    bg_ax.imshow(np.clip(np.stack([r, g, b], axis=-1) / 255.0, 0, 1), aspect="auto", extent=[0, 1, 0, 1])

    # -----------------------------------------------------------------------
    # Bold Mobile-Readable Twitter Header
    # -----------------------------------------------------------------------
    fig.text(
        0.028, 0.948,
        "BC7f-VBC3D  |  Real-Time Analytical 3D Volume Compression  |  256³ RGBA Smoke  |  RTX 5070 Ti",
        color="#38BDF8", fontsize=11.0, fontweight="bold", family="DejaVu Sans"
    )
    fig.text(
        0.028, 0.895,
        "67 MB → 2.36 MB（96.5% 削減）を 0.65 ms で GPU 圧縮・復号",
        color="#F8FAFC", fontsize=23.5, fontweight="bold"
    )
    fig.text(
        0.028, 0.858,
        "同圧縮率帯 (~30:1) の ZFP CUDA と比較：約 2 倍高速（0.65 ms vs 1.24 ms）＆ 描画品質 +34 dB 向上",
        color="#CBD5E1", fontsize=12.5
    )

    # Top-right punchy badge
    kpi = FancyBboxPatch((0.775, 0.855), 0.197, 0.112, boxstyle="round,pad=0.006,rounding_size=0.014",
                         facecolor="#0A2922", edgecolor="#10B981", linewidth=2.0, transform=fig.transFigure, zorder=2)
    fig.patches.append(kpi)
    fig.text(0.8735, 0.938, "VS ZFP CUDA (~30:1)", color="#6EE7B7", fontsize=9.0, fontweight="bold", ha="center", family="DejaVu Sans")
    fig.text(0.8735, 0.896, "1.9× FASTER", color="#FFFFFF", fontsize=17.5, fontweight="bold", ha="center", family="DejaVu Sans")
    fig.text(0.8735, 0.866, "+32 dB Vol / +34 dB Img", color="#34D399", fontsize=10.0, fontweight="bold", ha="center", family="DejaVu Sans")

    # -----------------------------------------------------------------------
    # Center Row: 3-Way Real Visual Comparison (Original | Ours M9 | ZFP CUDA)
    # -----------------------------------------------------------------------
    card_y = 0.335
    card_h = 0.495
    card_w = 0.304
    xs = [0.028, 0.348, 0.668]

    panels = [
        {
            "x": xs[0], "img": img_orig, "diff": None,
            "border": "#475569", "accent": "#E2E8F0", "title_bg": "#1E293B",
            "header": "Original（非圧縮リファレンス）",
            "big_stat": "67.1 MB",
            "sub_stat": "1.0 : 1  (32 bpp)  |  基準画質",
            "footer": "256³ RGBA8 生ボリューム（64.0 MiB）",
        },
        {
            "x": xs[1], "img": img_m9, "diff": diff_m9,
            "border": "#10B981", "accent": "#34D399", "title_bg": "#064E3B",
            "header": "Ours: M9 Control Grid 8³/4³ ★",
            "big_stat": "2.36 MB  (-96.5%)",
            "sub_stat": "28.4 : 1  |  圧縮+復号 0.65 ms",
            "footer": "Vol PSNR 55.5 dB  |  Img PSNR 78.6 dB（原画像とほぼ無劣化）",
        },
        {
            "x": xs[2], "img": img_zfp, "diff": diff_zfp,
            "border": "#A855F7", "accent": "#C084FC", "title_bg": "#3B0764",
            "header": "ZFP CUDA (RGBA 1.0 bpp)",
            "big_stat": "2.10 MB  (-96.9%)",
            "sub_stat": "32.0 : 1  |  圧縮+復号 1.24 ms",
            "footer": "Vol PSNR 23.4 dB  |  Img PSNR 44.5 dB（色・密度の崩壊が発生）",
        },
    ]

    for p in panels:
        # Card background
        lw = 2.4 if p["border"] == "#10B981" else 1.4
        fig.patches.append(FancyBboxPatch(
            (p["x"], card_y), card_w, card_h,
            boxstyle="round,pad=0.004,rounding_size=0.012",
            facecolor="#0E172A", edgecolor=p["border"], linewidth=lw,
            transform=fig.transFigure, zorder=2))

        # Top header ribbon
        fig.patches.append(FancyBboxPatch(
            (p["x"] + 0.004, card_y + card_h - 0.044), card_w - 0.008, 0.040,
            boxstyle="round,pad=0.002,rounding_size=0.008",
            facecolor=p["title_bg"], edgecolor="none",
            transform=fig.transFigure, zorder=3))
        fig.text(p["x"] + card_w * 0.5, card_y + card_h - 0.024, p["header"],
                 color="#FFFFFF", fontsize=12.0, fontweight="bold", ha="center", va="center", zorder=4)

        # Rendered image
        ax = fig.add_axes([p["x"] + 0.008, card_y + 0.072, card_w - 0.016, card_h - 0.125], zorder=3)
        ax.imshow(p["img"])
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(p["border"])
            sp.set_linewidth(1.2)

        # Bottom-left bold overlay inside image
        ax.text(0.03, 0.04, f"{p['big_stat']}\n{p['sub_stat']}", transform=ax.transAxes,
                color="#FFFFFF", fontsize=10.5, fontweight="bold", va="bottom", ha="left", linespacing=1.3,
                bbox=dict(boxstyle="round,pad=0.32", fc="#020617", ec=p["border"], lw=1.4, alpha=0.88))

        # Inset 12x diff heatmap for compressed methods
        if p["diff"] is not None:
            inset = ax.inset_axes([0.70, 0.03, 0.28, 0.30])
            inset.imshow(p["diff"])
            inset.set_xticks([])
            inset.set_yticks([])
            for sp in inset.spines.values():
                sp.set_edgecolor("#CBD5E1")
                sp.set_linewidth(1.0)
            inset.text(0.5, 0.06, "12× Error", transform=inset.transAxes,
                       color="#FFFFFF", fontsize=7.8, fontweight="bold", ha="center", va="bottom",
                       bbox=dict(boxstyle="round,pad=0.14", fc="#020617", ec="none", alpha=0.80))

        # Footer metric line
        fig.text(p["x"] + card_w * 0.5, card_y + 0.033, p["footer"],
                 color=p["accent"], fontsize=9.2, fontweight="bold", ha="center", va="center", zorder=4)

    # -----------------------------------------------------------------------
    # Bottom Row: 2 Bold Side-by-Side Data Comparison Bars (Speed + Quality)
    # -----------------------------------------------------------------------
    bot_y = 0.030
    bot_h = 0.280

    # Left bottom panel: Speed Comparison (Encode + Decode ms)
    b1_x, b1_w = 0.028, 0.458
    fig.patches.append(FancyBboxPatch(
        (b1_x, bot_y), b1_w, bot_h,
        boxstyle="round,pad=0.004,rounding_size=0.012",
        facecolor="#0E172A", edgecolor="#1E293B", linewidth=1.4,
        transform=fig.transFigure, zorder=2))
    fig.text(b1_x + 0.014, bot_y + bot_h - 0.030, "圧縮＋復号 時間比較（Encode + Decode / 短いほど高速）",
             color="#F8FAFC", fontsize=12.0, fontweight="bold", zorder=4)

    ax_spd = fig.add_axes([b1_x + 0.135, bot_y + 0.048, b1_w - 0.155, bot_h - 0.118], zorder=3, facecolor="#0B1222")
    y_lbl = ["Ours: M9 CG 8³/4³\n(2.36 MB / 28.4:1)", "ZFP CUDA 1.0 bpp\n(2.10 MB / 32.0:1)"]
    enc_v = [0.440, 0.388]
    dec_v = [0.208, 0.853]
    y_i = np.arange(2)
    ax_spd.barh(y_i, enc_v, color=["#10B981", "#7C3AED"], height=0.52, label="Encode (GPU)")
    ax_spd.barh(y_i, dec_v, left=enc_v, color=["#34D399", "#C084FC"], height=0.52, alpha=0.85, label="Decode (GPU)")
    ax_spd.set_yticks(y_i)
    ax_spd.set_yticklabels(y_lbl, color="#F8FAFC", fontsize=10.0, fontweight="bold")
    ax_spd.invert_yaxis()
    ax_spd.set_xlim(0, 1.85)
    ax_spd.set_xlabel("GPU Time (ms)", color="#94A3B8", fontsize=9.5)
    ax_spd.tick_params(axis="x", colors="#94A3B8", labelsize=9.0)
    ax_spd.grid(True, axis="x", linestyle="--", alpha=0.25, color="#64748B")
    for sp in ("top", "right"):
        ax_spd.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax_spd.spines[sp].set_color("#334155")

    ax_spd.text(0.648 + 0.04, 0, "0.65 ms  (1.9× FASTER!)", color="#34D399", fontsize=11.5, fontweight="bold", va="center")
    ax_spd.text(1.241 + 0.04, 1, "1.24 ms", color="#E9D5FF", fontsize=11.5, fontweight="bold", va="center")
    leg1 = ax_spd.legend(loc="upper right", bbox_to_anchor=(1.0, 1.24), ncol=2, fontsize=8.3, frameon=False)
    for t in leg1.get_texts():
        t.set_color("#CBD5E1")

    # Right bottom panel: Quality Comparison (Volume PSNR & Render Image PSNR)
    b2_x, b2_w = 0.514, 0.458
    fig.patches.append(FancyBboxPatch(
        (b2_x, bot_y), b2_w, bot_h,
        boxstyle="round,pad=0.004,rounding_size=0.012",
        facecolor="#0E172A", edgecolor="#1E293B", linewidth=1.4,
        transform=fig.transFigure, zorder=2))
    fig.text(b2_x + 0.014, bot_y + bot_h - 0.030, "画質比較（Volume PSNR / Render Image PSNR / 高いほど高画質）",
             color="#F8FAFC", fontsize=12.0, fontweight="bold", zorder=4)

    ax_q = fig.add_axes([b2_x + 0.115, bot_y + 0.048, b2_w - 0.135, bot_h - 0.118], zorder=3, facecolor="#0B1222")
    metrics = ["Volume PSNR\n(3D 全体)", "Render Img PSNR\n(1280×720 描画)"]
    ours_q = [55.54, 78.58]
    zfp_q  = [23.41, 44.53]
    yi = np.arange(2)
    h_bar = 0.34
    ax_q.barh(yi - h_bar * 0.52, ours_q, height=h_bar, color="#10B981", label="Ours: M9 CG 8³/4³ (2.36 MB)")
    ax_q.barh(yi + h_bar * 0.52, zfp_q,  height=h_bar, color="#9333EA", label="ZFP CUDA 1.0 bpp (2.10 MB)")
    ax_q.set_yticks(yi)
    ax_q.set_yticklabels(metrics, color="#F8FAFC", fontsize=10.0, fontweight="bold")
    ax_q.invert_yaxis()
    ax_q.set_xlim(0, 118)
    ax_q.set_xlabel("PSNR (dB)", color="#94A3B8", fontsize=9.5)
    ax_q.tick_params(axis="x", colors="#94A3B8", labelsize=9.0)
    ax_q.grid(True, axis="x", linestyle="--", alpha=0.25, color="#64748B")
    for sp in ("top", "right"):
        ax_q.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax_q.spines[sp].set_color("#334155")

    ax_q.text(ours_q[0] + 1.8, yi[0] - h_bar * 0.52, "55.5 dB  (+32.1 dB)", color="#34D399", fontsize=10.5, fontweight="bold", va="center")
    ax_q.text(zfp_q[0]  + 1.8, yi[0] + h_bar * 0.52, "23.4 dB", color="#D8B4FE", fontsize=9.8, fontweight="bold", va="center")
    ax_q.text(ours_q[1] + 1.8, yi[1] - h_bar * 0.52, "78.6 dB  (+34.1 dB)", color="#34D399", fontsize=10.5, fontweight="bold", va="center")
    ax_q.text(zfp_q[1]  + 1.8, yi[1] + h_bar * 0.52, "44.5 dB", color="#D8B4FE", fontsize=9.8, fontweight="bold", va="center")
    leg2 = ax_q.legend(loc="upper right", bbox_to_anchor=(1.0, 1.24), ncol=2, fontsize=8.0, frameon=False)
    for t in leg2.get_texts():
        t.set_color("#CBD5E1")

    # Subtle bottom footnote
    fig.text(0.5, 0.007,
             "Measured on NVIDIA GeForce RTX 5070 Ti | 256³ RGBA8 (67.1 MB / 64.0 MiB) Animated Smoke | Direct3D 12 HLSL SM 6.6 vs ZFP CUDA 13.1 | github.com/RauziDssh/BC7f-VBC3D",
             color="#64748B", fontsize=8.3, ha="center", family="DejaVu Sans")

    fig.savefig(OUT_PNG, dpi=120, facecolor=fig.get_facecolor())
    fig.savefig(OUT_PNG2, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved Twitter/X card: {OUT_PNG} (1920x1080)")


if __name__ == "__main__":
    main()
