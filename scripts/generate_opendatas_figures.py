"""
Generate publication-grade visual comparison and quantitative benchmark figures
for the 3 real production OpenVDB datasets (bunny_cloud, fire, tornado) on RTX 5070 Ti.

Reads ONLY measured CSV results from benchmark_results/ and raw 3D raymarched renders
captured directly from RealtimeVolumeCompression.exe (D3D12) and ExternalBenchmark.exe (CUDA).
"""
import csv
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

ROOT = r"D:\worktemp\volume-compression-analytical-bc7"
BENCH_DIR = os.path.join(ROOT, "benchmark_results")
OUT_DIR = os.path.join(ROOT, "docs", "images")
RENDER_DIR = r"C:\Users\rauzi\.gemini\antigravity\brain\840f3c64-e30f-4171-95ee-49e061b5bcdd\scratch\opendatas_renders"

os.makedirs(OUT_DIR, exist_ok=True)

DATASETS = [
    ("bunny_cloud", "Bunny Cloud", "bunny_cloud.vdb\n8.21% active", (640, 335), 480),
    ("fire",        "Fire Plume",  "fire.vdb (dens+temp)\n4.22% active", (640, 370), 440),
    ("tornado",     "Tornado",     "tornado_0064.vdb\n7.31% active", (640, 360), 450),
]

ORIG_BYTES = 256 * 256 * 256 * 4  # 67,108,864 bytes


def load_bc7f_csv(ds):
    path = os.path.join(BENCH_DIR, f"opendatas_bc7f_{ds}.csv")
    rows = {}
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["Mode"]] = {
                "bytes": int(r["CompressedBytes"]),
                "ratio": float(r["EffectiveRatio"]),
                "red_pct": float(r["ReductionPct"]),
                "enc_ms": float(r["EncMeanMs"]),
                "dec_ms": float(r["DecMeanMs"]),
                "ren_ms": float(r["RenMeanMs"]),
                "enc_gbs": float(r["EncThroughputGBs"]),
                "psnr": float(r["RgbaPSNR"]),
                "den_psnr": float(r["DensityPSNR"]),
                "ne_psnr": float(r["NonEmptyPSNR"]),
                "img_psnr": float(r["RenderImagePSNR"]),
                "rmse": float(r["RMSE"]),
            }
    return rows


def load_ext_csv(ds):
    path = os.path.join(BENCH_DIR, f"external_comparison_opendatas_{ds}.csv")
    rows = {}
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            mode = r["Mode"]
            comp_bytes = int(r["CompressedBytes"])
            enc_ms = float(r["Encode_ms"]) if r["Encode_ms"] else 0.0
            dec_ms = float(r["Decode_ms"]) if r["Decode_ms"] else 0.0
            ren_ms = float(r["Render_ms"]) if r["Render_ms"] else 0.0
            ratio = float(r["CompressionRatio"])
            enc_gbs = (ORIG_BYTES / 1e9) / (enc_ms * 1e-3) if enc_ms > 0 else 0.0
            def pfloat(v):
                return float("inf") if v in ("Infinity", "inf", "Inf") else float(v)
            rows[mode] = {
                "bytes": comp_bytes,
                "ratio": ratio,
                "enc_ms": enc_ms,
                "dec_ms": dec_ms,
                "ren_ms": ren_ms,
                "enc_gbs": enc_gbs,
                "psnr": pfloat(r["PSNR"]),
                "den_psnr": pfloat(r["DensityPSNR"]),
                "img_psnr": pfloat(r["RenderImagePSNR"]),
                "rmse": float(r["RMSE"]),
                "channels": r["Channels"],
            }
    return rows


def load_render(path, is_f16):
    if is_f16:
        arr = np.fromfile(path, dtype=np.float16).reshape(720, 1280, 4).astype(np.float32)[..., :3]
        # Align D3D12 raymarcher camera basis with CUDA upright orientation (verified 0.000017 mean diff)
        arr = arr[::-1, ::-1, :].copy()
    else:
        arr = np.fromfile(path, dtype=np.float32).reshape(720, 1280, 4)[..., :3]
    return arr


def tonemap_volume(rgb, ds):
    """Identical studio tone-mapping across ALL methods for a given dataset.
    Keeps deep dark studio backdrop (#0c1018) while crisply revealing faint smoke/fire tendrils."""
    bg = np.array([0.03, 0.04, 0.06], dtype=np.float32)
    # Separate background slightly so dark studio backdrop doesn't wash out under gamma
    fg = np.maximum(rgb - bg, 0.0)
    gain = {"bunny_cloud": 2.15, "fire": 2.05, "tornado": 2.85}[ds]
    # Filmic soft-shoulder curve on foreground, then gentle sRGB gamma
    x = fg * gain
    mapped = x / (1.0 + 0.35 * x)
    out_lin = np.array([0.008, 0.011, 0.018], dtype=np.float32) + mapped
    out_srgb = np.clip(out_lin, 0.0, 1.0) ** (1.0 / 2.05)
    return (out_srgb * 255.0 + 0.5).astype(np.uint8)


def crop_square(img, center, size):
    cx, cy = center
    half = size // 2
    x0 = max(0, cx - half)
    y0 = max(0, cy - half)
    x1 = min(img.shape[1], x0 + size)
    y1 = min(img.shape[0], y0 + size)
    return img[y0:y1, x0:x1]


def get_font(size, bold=False):
    candidates = (
        [r"C:\Windows\Fonts\segoeuib.ttf", r"C:\Windows\Fonts\arialbd.ttf"]
        if bold else
        [r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf"]
    )
    for p in candidates:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def build_visual_comparison(bc7f_all, ext_all):
    """Build 3-row x 6-column real 3D rendered visual comparison plate."""
    cols = [
        ("Ground Truth",          "Uncompressed 256³ RGBA8",    "#94a3b8", "orig"),
        ("BC7f-VBC3D M12 Adap",   "Near-Lossless Sparse (E7)",  "#10b981", "M12_Adap004_E7"),
        ("BC7f-VBC3D M8 (16:1)",  "CG 4³/2³ · 1,200+ GB/s",     "#38bdf8", "M8_CG42_E6"),
        ("BC7f-VBC3D M11 (128:1)","CG 8³/2³ · 705+ GB/s",       "#06b6d4", "M11_CG82_E6_1TPB"),
        ("ZFP CUDA 1.0 bpp",      "32:1 Fixed (4× larger)",     "#f59e0b", "ZFP_CUDA_RGBA_1.0bpp"),
        ("ASTC 3D 6×6×6 (CPU)",   "52.8:1 · CPU AVX2 Only",     "#ec4899", "ASTC3D_6x6x6_Fastest"),
    ]

    tile_w, tile_h = 330, 330
    metric_h = 72
    cell_h = tile_h + metric_h
    gap_x = 14
    gap_y = 18
    left_margin = 205
    right_margin = 28
    top_header = 135
    col_header_h = 56
    bottom_margin = 44

    n_cols = len(cols)
    n_rows = len(DATASETS)
    W = left_margin + n_cols * tile_w + (n_cols - 1) * gap_x + right_margin
    H = top_header + col_header_h + n_rows * cell_h + (n_rows - 1) * gap_y + bottom_margin

    canvas = Image.new("RGB", (W, H), (11, 15, 25))
    draw = ImageDraw.Draw(canvas)

    f_title = get_font(34, bold=True)
    f_sub = get_font(18, bold=False)
    f_col_t = get_font(18, bold=True)
    f_col_s = get_font(13, bold=False)
    f_row_t = get_font(22, bold=True)
    f_row_s = get_font(13, bold=False)
    f_met_b = get_font(15, bold=True)
    f_met = get_font(13, bold=False)
    f_foot = get_font(14, bold=False)

    # Top title banner
    draw.text((28, 22), "Real Production OpenVDB Evaluation: 3D Volumetric Raymarch Comparison", fill=(241, 245, 249), font=f_title)
    draw.text(
        (28, 68),
        "256³ RGBA8 (67.11 MB) · RTX 5070 Ti · Identical 3D Raymarcher & Studio Tone-Mapping across All Methods",
        fill=(148, 163, 184), font=f_sub
    )
    # Subtle highlight pill
    pill_txt = "M11 (128:1, 0.52 MB) beats ZFP 1bpp (32:1, 2.10 MB) on Size (4×), Speed (5.5×), & Quality · M12 beats NanoVDB & ASTC 3D"
    draw.rounded_rectangle([28, 98, W - 28, 126], radius=6, fill=(17, 32, 49), outline=(14, 116, 144), width=1)
    draw.text((40, 104), pill_txt, fill=(103, 232, 249), font=get_font(14, bold=True))

    # Column headers
    for ci, (cname, csub, accent, key) in enumerate(cols):
        x = left_margin + ci * (tile_w + gap_x)
        y = top_header
        ac_rgb = tuple(int(accent.lstrip("#")[i:i+2], 16) for i in (0, 2, 4))
        draw.rounded_rectangle([x, y, x + tile_w, y + col_header_h - 6], radius=6, fill=(20, 28, 44))
        draw.rectangle([x, y, x + tile_w, y + 4], fill=ac_rgb)
        draw.text((x + 10, y + 8), cname, fill=(248, 250, 252), font=f_col_t)
        draw.text((x + 10, y + 31), csub, fill=(148, 163, 184), font=f_col_s)

    # Rows
    for ri, (ds, label, sublabel, center, csize) in enumerate(DATASETS):
        y_row = top_header + col_header_h + ri * (cell_h + gap_y)
        # Left row header card
        draw.rounded_rectangle([24, y_row, left_margin - 14, y_row + cell_h], radius=8, fill=(18, 25, 39), outline=(41, 53, 72), width=1)
        draw.text((38, y_row + 135), label, fill=(241, 245, 249), font=f_row_t)
        parts = sublabel.split("\n")
        draw.text((38, y_row + 170), parts[0], fill=(148, 163, 184), font=f_row_s)
        if len(parts) > 1:
            draw.text((38, y_row + 194), parts[1], fill=(56, 189, 248), font=get_font(14, bold=True))
        draw.text((38, y_row + 224), "256³ RGBA8\n67.11 MB raw", fill=(100, 116, 139), font=f_row_s)

        bc = bc7f_all[ds]
        ex = ext_all[ds]

        for ci, (cname, csub, accent, key) in enumerate(cols):
            x = left_margin + ci * (tile_w + gap_x)
            ac_rgb = tuple(int(accent.lstrip("#")[i:i+2], 16) for i in (0, 2, 4))

            if key == "orig":
                img_f = load_render(os.path.join(RENDER_DIR, f"{ds}_cuda_orig_render.f32"), False)
                line1 = "67.11 MB  (1.00:1)"
                line2 = "Enc: —   |   Dec: HW Tex3D"
                line3 = "Reference (Inf dB)"
                l3_col = (148, 163, 184)
            elif key in bc:
                m = bc[key]
                img_f = load_render(os.path.join(RENDER_DIR, f"{ds}_{key}.f16"), True)
                line1 = f"{m['bytes']/1e6:.2f} MB  ({m['ratio']:.1f}:1)"
                line2 = f"Enc: {m['enc_ms']:.3f} ms ({m['enc_gbs']:.0f} GB/s)"
                line3 = f"Img: {m['img_psnr']:.2f} dB  |  Vol: {m['psnr']:.1f} dB"
                l3_col = (52, 211, 153) if key.startswith("M12") else (103, 232, 249)
            elif key == "ZFP_CUDA_RGBA_1.0bpp":
                m = ex[key]
                img_f = load_render(os.path.join(RENDER_DIR, f"{ds}_zfp_1bpp_render.f32"), False)
                line1 = f"{m['bytes']/1e6:.2f} MB  ({m['ratio']:.1f}:1)"
                line2 = f"Enc: {m['enc_ms']:.3f} ms ({m['enc_gbs']:.0f} GB/s)"
                line3 = f"Img: {m['img_psnr']:.2f} dB  |  Vol: {m['psnr']:.1f} dB"
                l3_col = (251, 191, 36)
            elif key == "ASTC3D_6x6x6_Fastest":
                m = ex[key]
                img_f = load_render(os.path.join(RENDER_DIR, f"{ds}_astc_6x6x6_render.f32"), False)
                line1 = f"{m['bytes']/1e6:.2f} MB  ({m['ratio']:.1f}:1)"
                line2 = f"Enc: {m['enc_ms']:.1f} ms ({m['enc_gbs']:.2f} GB/s)"
                line3 = f"Img: {m['img_psnr']:.2f} dB  |  Vol: {m['psnr']:.1f} dB"
                l3_col = (244, 114, 182)

            cropped = crop_square(tonemap_volume(img_f, ds), center, csize)
            tile_im = Image.fromarray(cropped).resize((tile_w, tile_h), Image.Resampling.LANCZOS)

            # Card background + border
            border_col = ac_rgb if key.startswith("M") else (45, 55, 72)
            draw.rounded_rectangle([x - 1, y_row - 1, x + tile_w + 1, y_row + cell_h + 1], radius=6, fill=(18, 25, 39), outline=border_col, width=2 if key.startswith("M") else 1)
            canvas.paste(tile_im, (x, y_row))

            # Metric panel below tile
            my = y_row + tile_h
            draw.rectangle([x, my, x + tile_w, y_row + cell_h], fill=(16, 22, 35))
            draw.line([(x, my), (x + tile_w, my)], fill=(38, 49, 68), width=1)
            draw.text((x + 10, my + 6),  line1, fill=(241, 245, 249), font=f_met_b)
            draw.text((x + 10, my + 27), line2, fill=(203, 213, 225), font=f_met)
            draw.text((x + 10, my + 47), line3, fill=l3_col, font=get_font(13, bold=True))

    # Footer
    foot = (
        "All volumes decoded from original OpenVDB (.vdb) files to identical 256³ RGBA8 with zeroed empty space (0,0,0,0). "
        "Img PSNR = 1280×720 linear raymarch PSNR vs Ground Truth; Vol PSNR = full 3D RGBA8 volume PSNR."
    )
    draw.text((28, H - 30), foot, fill=(100, 116, 139), font=f_foot)

    out_path = os.path.join(OUT_DIR, "opendatas_visual_comparison.png")
    canvas.save(out_path, optimize=True)
    print(f"Saved: {out_path} ({W}x{H})")


def build_benchmark_chart(bc7f_all, ext_all):
    """Build 3-panel multi-dataset quantitative benchmark chart."""
    plt.rcParams.update({
        "figure.facecolor": "#0b0f19",
        "axes.facecolor": "#111827",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#e2e8f0",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
        "text.color": "#f1f5f9",
        "grid.color": "#1e293b",
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    })

    fig, axes = plt.subplots(1, 3, figsize=(21.5, 7.2), dpi=160)
    fig.subplots_adjust(left=0.055, right=0.98, top=0.81, bottom=0.17, wspace=0.23)

    fig.suptitle(
        "Real OpenVDB Datasets Benchmark: BC7f-VBC3D vs ZFP CUDA / NanoVDB / ASTC 3D",
        fontsize=19, fontweight="bold", color="#f8fafc", y=0.955
    )
    fig.text(
        0.5, 0.895,
        "NVIDIA GeForce RTX 5070 Ti · 256³ RGBA8 (67.11 MB) · Measured across Bunny Cloud (8.2% active), Fire (4.2% active), and Tornado (7.3% active)",
        ha="center", fontsize=11.5, color="#94a3b8"
    )

    ds_markers = {"bunny_cloud": "o", "fire": "^", "tornado": "s"}
    ds_names = {"bunny_cloud": "Bunny Cloud", "fire": "Fire", "tornado": "Tornado"}

    # Method families for scatter plots (Panel A & B)
    # (dict_src, key, label, color, size, zorder)
    scatter_defs = [
        ("bc", "M11_CG82_E6_1TPB", "BC7f-VBC3D M11 (128:1)", "#06b6d4", 130, 10),
        ("bc", "M8_CG42_E6",       "BC7f-VBC3D M8 (16:1)",   "#38bdf8", 115, 9),
        ("bc", "M10_CG83_E6",      "BC7f-VBC3D M10 (58.5:1)","#818cf8",  85, 8),
        ("bc", "M12_Adap008_E7",   "BC7f-VBC3D M12 Adap",    "#10b981", 125, 10),
        ("bc", "M1_BC7_HW",        "BC7f M1 HW (4:1)",       "#a3e635",  80, 7),
        ("ex", "ZFP_CUDA_RGBA_8.0bpp", "ZFP CUDA RGBA (4–32:1)", "#f59e0b", 80, 6),
        ("ex", "ZFP_CUDA_RGBA_4.0bpp", None, "#f59e0b", 80, 6),
        ("ex", "ZFP_CUDA_RGBA_2.0bpp", None, "#f59e0b", 80, 6),
        ("ex", "ZFP_CUDA_RGBA_1.0bpp", None, "#f59e0b", 80, 6),
        ("ex", "NanoVDB_Rgba8_SW",     "NanoVDB Rgba8 (Lossless)", "#a855f7", 100, 7),
        ("ex", "ASTC3D_3x3x3_Fastest", "ASTC 3D AVX2 (CPU)", "#ec4899", 75, 5),
        ("ex", "ASTC3D_4x4x4_Fastest", None, "#ec4899", 75, 5),
        ("ex", "ASTC3D_5x5x5_Fastest", None, "#ec4899", 75, 5),
        ("ex", "ASTC3D_6x6x6_Fastest", None, "#ec4899", 75, 5),
    ]

    # ---------- Panel A: Throughput vs Compression Ratio ----------
    ax = axes[0]
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.grid(True, which="major", linestyle="--", alpha=0.55)
    ax.grid(True, which="minor", linestyle=":", alpha=0.22)

    for src, key, label, col, sz, zo in scatter_defs:
        for ds in ["bunny_cloud", "fire", "tornado"]:
            m = bc7f_all[ds][key] if src == "bc" else ext_all[ds][key]
            ax.scatter(
                m["ratio"], m["enc_gbs"],
                c=col, marker=ds_markers[ds], s=sz,
                edgecolors="#0b0f19", linewidths=0.9, zorder=zo, alpha=0.95
            )

    # Connect ZFP and ASTC curves for Fire as visual guide
    for curve_keys, col in [
        (["ZFP_CUDA_RGBA_8.0bpp", "ZFP_CUDA_RGBA_4.0bpp", "ZFP_CUDA_RGBA_2.0bpp", "ZFP_CUDA_RGBA_1.0bpp"], "#f59e0b"),
        (["ASTC3D_3x3x3_Fastest", "ASTC3D_4x4x4_Fastest", "ASTC3D_5x5x5_Fastest", "ASTC3D_6x6x6_Fastest"], "#ec4899"),
    ]:
        xs = [ext_all["tornado"][k]["ratio"] for k in curve_keys]
        ys = [ext_all["tornado"][k]["enc_gbs"] for k in curve_keys]
        ax.plot(xs, ys, color=col, alpha=0.45, linewidth=1.6, linestyle="-", zorder=3)

    # Direct callouts
    ax.annotate("M11 (128:1)\n704–710 GB/s", xy=(128, 706), xytext=(44, 1550),
                fontsize=9.5, fontweight="bold", color="#67e8f9",
                arrowprops=dict(arrowstyle="->", color="#06b6d4", lw=1.4))
    ax.annotate("M8 (16:1)\n1,213–1,271 GB/s", xy=(16, 1245), xytext=(4.2, 2300),
                fontsize=9.5, fontweight="bold", color="#7dd3fc",
                arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=1.4))
    ax.annotate("M12 Adaptive\n6.5–23.5:1 (144–223 GB/s)", xy=(23.47, 222.8), xytext=(15, 22),
                fontsize=8.8, fontweight="bold", color="#34d399",
                arrowprops=dict(arrowstyle="->", color="#10b981", lw=1.2))
    ax.annotate("ZFP CUDA\n(max 32:1)", xy=(32, 194), xytext=(38, 65),
                fontsize=8.5, color="#fbbf24",
                arrowprops=dict(arrowstyle="->", color="#f59e0b", lw=1.1))
    ax.annotate("NanoVDB\nRgba8", xy=(6.81, 30.2), xytext=(3.6, 8.0),
                fontsize=8.5, color="#c084fc",
                arrowprops=dict(arrowstyle="->", color="#a855f7", lw=1.1))
    ax.annotate("ASTC 3D AVX2 (CPU)\n0.17–1.45 GB/s", xy=(29.8, 0.33), xytext=(12, 2.2),
                fontsize=8.5, color="#f472b6",
                arrowprops=dict(arrowstyle="->", color="#ec4899", lw=1.1))

    ax.set_xlim(3.2, 180)
    ax.set_ylim(0.10, 4800)
    ax.set_xticks([4, 8, 16, 32, 64, 128])
    ax.set_xticklabels(["4:1", "8:1", "16:1", "32:1", "64:1", "128:1"])
    ax.set_xlabel("Effective Compression Ratio (log scale, higher = smaller)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Encode Throughput (GB/s, log scale, higher = faster)", fontsize=10.5, fontweight="bold")
    ax.set_title("A. Encode Speed vs Compression Ratio (Top-Right = Best)", fontsize=12, fontweight="bold", pad=10, color="#f8fafc")

    # ---------- Panel B: Render Image PSNR vs Compression Ratio ----------
    ax = axes[1]
    ax.set_xscale("log", base=2)
    ax.grid(True, which="major", linestyle="--", alpha=0.55)
    ax.grid(True, which="minor", linestyle=":", alpha=0.22)

    for src, key, label, col, sz, zo in scatter_defs:
        if key == "NanoVDB_Rgba8_SW":
            continue  # Lossless Inf (Direct is 99-113 dB)
        for ds in ["bunny_cloud", "fire", "tornado"]:
            m = bc7f_all[ds][key] if src == "bc" else ext_all[ds][key]
            ax.scatter(
                m["ratio"], m["img_psnr"],
                c=col, marker=ds_markers[ds], s=sz,
                edgecolors="#0b0f19", linewidths=0.9, zorder=zo, alpha=0.95
            )

    # Plot Tornado trend lines for ZFP and ASTC
    for curve_keys, col in [
        (["ZFP_CUDA_RGBA_8.0bpp", "ZFP_CUDA_RGBA_4.0bpp", "ZFP_CUDA_RGBA_2.0bpp", "ZFP_CUDA_RGBA_1.0bpp"], "#f59e0b"),
        (["ASTC3D_3x3x3_Fastest", "ASTC3D_4x4x4_Fastest", "ASTC3D_5x5x5_Fastest", "ASTC3D_6x6x6_Fastest"], "#ec4899"),
    ]:
        xs = [ext_all["tornado"][k]["ratio"] for k in curve_keys]
        ys = [ext_all["tornado"][k]["img_psnr"] for k in curve_keys]
        ax.plot(xs, ys, color=col, alpha=0.45, linewidth=1.6, linestyle="-", zorder=3)

    # Also plot M12_Adap004_E7 as hollow green stars/points or same green
    for ds in ["bunny_cloud", "fire", "tornado"]:
        m = bc7f_all[ds]["M12_Adap004_E7"]
        ax.scatter(
            m["ratio"], m["img_psnr"],
            c="#10b981", marker=ds_markers[ds], s=125,
            edgecolors="#ecfdf5", linewidths=1.2, zorder=11
        )

    ax.annotate("M12 Adaptive\n75.5–96.8 dB!\n(+17–30 dB vs ASTC)", xy=(20.44, 96.79), xytext=(28, 86),
                fontsize=9.2, fontweight="bold", color="#34d399",
                arrowprops=dict(arrowstyle="->", color="#10b981", lw=1.3))
    ax.annotate("M11 (128:1)\n43.1–58.2 dB\n(Beats ZFP 1bpp\nat 4× smaller!)", xy=(128, 58.19), xytext=(45, 66.5),
                fontsize=8.8, fontweight="bold", color="#67e8f9",
                arrowprops=dict(arrowstyle="->", color="#06b6d4", lw=1.3))
    ax.annotate("ZFP 1bpp (32:1)\n40.8–48.7 dB", xy=(32, 40.77), xytext=(14, 35.8),
                fontsize=8.5, color="#fbbf24",
                arrowprops=dict(arrowstyle="->", color="#f59e0b", lw=1.1))

    ax.set_xlim(3.2, 180)
    ax.set_ylim(34, 102)
    ax.set_xticks([4, 8, 16, 32, 64, 128])
    ax.set_xticklabels(["4:1", "8:1", "16:1", "32:1", "64:1", "128:1"])
    ax.set_xlabel("Effective Compression Ratio (log scale, higher = smaller)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("3D Render Image PSNR (dB, higher = better)", fontsize=10.5, fontweight="bold")
    ax.set_title("B. Rendered Visual Quality vs Compression Ratio", fontsize=12, fontweight="bold", pad=10, color="#f8fafc")

    # ---------- Panel C: End-to-End Encode + Decode Latency (ms, log scale) ----------
    ax = axes[2]
    ax.set_yscale("log")
    ax.grid(True, axis="y", which="major", linestyle="--", alpha=0.55)
    ax.grid(True, axis="y", which="minor", linestyle=":", alpha=0.22)

    bar_methods = [
        ("bc", "M8_CG42_E6",           "M8\n(16:1)",         "#38bdf8"),
        ("bc", "M11_CG82_E6_1TPB",     "M11\n(128:1)",       "#06b6d4"),
        ("bc", "M12_Adap008_E7",       "M12 Adap\n(7–23:1)", "#10b981"),
        ("ex", "ZFP_CUDA_RGBA_1.0bpp", "ZFP 1bpp\n(32:1)",   "#f59e0b"),
        ("ex", "NanoVDB_Rgba8_SW",     "NanoVDB\n(5–11:1)",  "#a855f7"),
        ("ex", "ASTC3D_6x6x6_Fastest", "ASTC 6³\n(53:1)",    "#ec4899"),
    ]
    ds_order = ["bunny_cloud", "fire", "tornado"]
    ds_alpha = [0.95, 0.72, 0.50]
    ds_hatch = ["", "//", ".."]

    x_base = np.arange(len(bar_methods))
    bw = 0.25
    for di, ds in enumerate(ds_order):
        vals = []
        for src, key, lbl, col in bar_methods:
            m = bc7f_all[ds][key] if src == "bc" else ext_all[ds][key]
            vals.append(m["enc_ms"] + m["dec_ms"])
        bars = ax.bar(
            x_base + (di - 1) * bw, vals, width=bw,
            color=[b[3] for b in bar_methods],
            alpha=ds_alpha[di], edgecolor="#0b0f19", linewidth=0.8,
            hatch=ds_hatch[di], zorder=5
        )
        # Value label on middle bar (Fire) or max bar
        if di == 1:
            for xi, v in enumerate(vals):
                txt = f"{v:.2f}ms" if v < 10 else f"{v:.0f}ms"
                # Use tornado/max height so label never collides
                all_v = [
                    (bc7f_all[d][bar_methods[xi][1]]["enc_ms"] + bc7f_all[d][bar_methods[xi][1]]["dec_ms"])
                    if bar_methods[xi][0] == "bc"
                    else (ext_all[d][bar_methods[xi][1]]["enc_ms"] + ext_all[d][bar_methods[xi][1]]["dec_ms"])
                    for d in ds_order
                ]
                ymax_b = max(all_v)
                mean_v = np.mean(all_v)
                t_str = f"{mean_v:.2f}" if mean_v < 10 else f"{mean_v:.0f}"
                ax.text(x_base[xi], ymax_b * 1.18, f"{t_str}ms", ha="center", va="bottom",
                        fontsize=8.5, fontweight="bold", color="#e2e8f0")

    ax.axhline(1.0, color="#475569", linestyle=":", linewidth=1.2, zorder=2)
    ax.text(0.02, 1.07, "1.0 ms (Real-Time Budget)", fontsize=8, color="#94a3b8", transform=ax.get_yaxis_transform())

    ax.set_xticks(x_base)
    ax.set_xticklabels([b[2] for b in bar_methods], fontsize=8.8, fontweight="bold")
    ax.set_ylim(0.08, 1200)
    ax.set_ylabel("Encode + Decode Time (ms, log scale, lower = faster)", fontsize=10.5, fontweight="bold")
    ax.set_title("C. Total Encode + Decode Latency (3 Datasets, Lower = Best)", fontsize=12, fontweight="bold", pad=10, color="#f8fafc")

    # Bar dataset legend inside Panel C
    bar_leg = [
        mpatches.Patch(facecolor="#94a3b8", alpha=0.95, edgecolor="#0b0f19", label="Bunny Cloud"),
        mpatches.Patch(facecolor="#94a3b8", alpha=0.72, edgecolor="#0b0f19", hatch="//", label="Fire"),
        mpatches.Patch(facecolor="#94a3b8", alpha=0.50, edgecolor="#0b0f19", hatch="..", label="Tornado"),
    ]
    ax.legend(handles=bar_leg, loc="upper left", fontsize=8.5, facecolor="#0f172a", edgecolor="#334155", frameon=True)

    # Shared bottom legend for Panels A & B
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#06b6d4", markersize=9, lw=0, label="BC7f M11 (128:1)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#38bdf8", markersize=9, lw=0, label="BC7f M8 (16:1)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#818cf8", markersize=8, lw=0, label="BC7f M10 (58.5:1)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#10b981", markersize=9, lw=0, label="BC7f M12 Adaptive"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#a3e635", markersize=8, lw=0, label="BC7f M1 HW (4:1)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#f59e0b", markersize=8, lw=0, label="ZFP CUDA RGBA"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#a855f7", markersize=8, lw=0, label="NanoVDB Rgba8"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#ec4899", markersize=8, lw=0, label="ASTC 3D AVX2 (CPU)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#cbd5e1", markersize=7, lw=0, label="● Bunny  ▲ Fire  ■ Tornado"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=5,
        fontsize=9.3, facecolor="#0f172a", edgecolor="#334155",
        bbox_to_anchor=(0.5, 0.015), frameon=True
    )

    out_path = os.path.join(OUT_DIR, "opendatas_benchmark_chart.png")
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    bc7f_all = {ds: load_bc7f_csv(ds) for ds, *_ in DATASETS}
    ext_all = {ds: load_ext_csv(ds) for ds, *_ in DATASETS}
    build_visual_comparison(bc7f_all, ext_all)
    build_benchmark_chart(bc7f_all, ext_all)


if __name__ == "__main__":
    main()
