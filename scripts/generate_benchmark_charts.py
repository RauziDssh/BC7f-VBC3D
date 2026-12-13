import csv
import math
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D

# Configure clean Japanese + English typography on Windows
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "benchmark_results"
OUT_DIR = BENCH_DIR / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Data loading from real measured CSVs (256^3 Animated Smoke, RTX 5070 Ti)
# ---------------------------------------------------------------------------
def parse_float(s, default=0.0):
    if s is None or s.strip() == "":
        return default
    if s.strip().lower() in ("inf", "infinity"):
        return float("inf")
    return float(s)


def load_all_points():
    pts = []

    # 1. Main M0..M12 benchmark CSV
    main_csv = BENCH_DIR / "benchmark_summary_20261213_224542.csv"
    with open(main_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mode = row["Mode"]
            dec_method = row["DecodeMethod"]  # Software or Direct
            enc = parse_float(row["AvgEncode_ms"], 0.0)
            copy = parse_float(row["AvgCopy_ms"], 0.0)
            dec = parse_float(row["AvgDecode_ms"], 0.0)
            ren = parse_float(row["AvgRender_ms"], 0.0)
            ratio = parse_float(row["EffectiveCompressionRatio"], 1.0)
            psnr = parse_float(row["PSNR"], 0.0)
            den_psnr = parse_float(row["DensityPSNR"], 0.0)
            img_psnr = parse_float(row["RenderImagePSNR"], 0.0)

            is_hw_or_direct = (mode in ("M0_Baseline", "M1_BC7_HW", "M4_VBC3D_Direct", "M5_VBC3D_DirectOpt")) or (dec_method == "Direct")
            if mode == "M0_Baseline":
                family = "Baseline"
                short = "M0 Baseline"
            elif mode == "M1_BC7_HW":
                family = "BC7 (Ours)"
                short = "M1 BC7 HW"
            elif mode == "M2_BC7_SW":
                family = "BC7 (Ours)"
                short = "M2 BC7 SW"
            elif mode in ("M3_VBC3D_SW", "M4_VBC3D_Direct", "M5_VBC3D_DirectOpt", "M6_VBC3D_2Bit", "M7_VBC3D_1Bit"):
                family = "VBC3D (Ours)"
                tag = "Direct" if is_hw_or_direct else "SW"
                base = {
                    "M3_VBC3D_SW": "M3 VBC3D",
                    "M4_VBC3D_Direct": "M4 VBC3D",
                    "M5_VBC3D_DirectOpt": "M5 Opt",
                    "M6_VBC3D_2Bit": "M6 2-bit",
                    "M7_VBC3D_1Bit": "M7 1-bit",
                }[mode]
                short = f"{base} ({'Dir' if is_hw_or_direct else 'SW'})"
            elif mode.startswith("M8_") or mode.startswith("M9_") or mode.startswith("M10_") or mode.startswith("M11_"):
                family = "ControlGrid (Ours)"
                base = {
                    "M8_CG_4_2": "M8 CG 4³/2³",
                    "M9_CG_8_4": "M9 CG 8³/4³",
                    "M10_CG_8_3": "M10 CG 8³/3³",
                    "M11_CG_8_2": "M11 CG 8³/2³",
                }[mode]
                short = f"{base} ({'Dir' if is_hw_or_direct else 'SW'})"
            else:
                family = "M12 Adaptive (Ours)"
                short = f"M12 ({'Dir' if is_hw_or_direct else 'SW'})"

            pts.append({
                "id": f"{mode}_{dec_method}",
                "label": short,
                "family": family,
                "decode_type": "HW" if mode == "M1_BC7_HW" else ("Direct" if is_hw_or_direct else "SW"),
                "sw_only_eligible": (not is_hw_or_direct) and (mode != "M0_Baseline"),
                "codec_ms": enc + copy + dec,
                "e2e_ms": enc + copy + dec + ren,
                "enc_ms": enc,
                "dec_ms": dec,
                "ren_ms": ren,
                "ratio": ratio,
                "psnr": psnr,
                "den_psnr": den_psnr,
                "img_psnr": img_psnr,
                "channels": "RGBA",
                "m12_sweep": (mode == "M12_Adaptive"),
            })

    # 2. Additional M12 Adaptive quality sweep CSVs (45 / 55 / 59 / 60 / 63 dB)
    m12_sweep_files = [
        ("benchmark_summary_20261213_231751.csv", "45dB"),
        ("benchmark_summary_20261213_231817.csv", "55dB"),
        ("benchmark_summary_20261213_231752.csv", "59dB"),
        ("benchmark_summary_20261213_231818.csv", "61dB"),
        ("benchmark_summary_20261213_231753.csv", "63dB"),
    ]
    for fname, qtag in m12_sweep_files:
        p = BENCH_DIR / fname
        if not p.exists():
            continue
        with open(p, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                dec_method = row["DecodeMethod"]
                enc = parse_float(row["AvgEncode_ms"], 0.0)
                copy = parse_float(row["AvgCopy_ms"], 0.0)
                dec = parse_float(row["AvgDecode_ms"], 0.0)
                ren = parse_float(row["AvgRender_ms"], 0.0)
                ratio = parse_float(row["EffectiveCompressionRatio"], 1.0)
                psnr = parse_float(row["PSNR"], 0.0)
                den_psnr = parse_float(row["DensityPSNR"], 0.0)
                img_psnr = parse_float(row["RenderImagePSNR"], 0.0)
                is_direct = (dec_method == "Direct")
                tag = "Direct" if is_direct else "SW"
                pts.append({
                    "id": f"M12_{qtag}_{dec_method}",
                    "label": f"M12 ({'Dir' if is_direct else 'SW'})",
                    "family": "M12 Adaptive (Ours)",
                    "decode_type": tag,
                    "sw_only_eligible": not is_direct,
                    "codec_ms": enc + copy + dec,
                    "e2e_ms": enc + copy + dec + ren,
                    "enc_ms": enc,
                    "dec_ms": dec,
                    "ren_ms": ren,
                    "ratio": ratio,
                    "psnr": psnr,
                    "den_psnr": den_psnr,
                    "img_psnr": img_psnr,
                    "channels": "RGBA",
                    "m12_sweep": True,
                })

    # 3. External benchmarks CSV (ZFP CUDA, NanoVDB, ASTC 3D - Animated Smoke)
    ext_csv = BENCH_DIR / "external_comparison_smoke_20261213_230957.csv"
    with open(ext_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cat = row["Category"]
            mode = row["Mode"]
            ch = row["Channels"]
            if cat == "Baseline":
                continue
            # Keep Fastest ASTC only on Smoke (Medium gave identical values on Smoke)
            if cat == "ASTC_3D" and "Medium" in mode:
                continue
            enc = parse_float(row["Encode_ms"], 0.0)
            dec = parse_float(row["Decode_ms"], 0.0)
            ren = parse_float(row["Render_ms"], 0.0)
            ratio = parse_float(row["CompressionRatio"], 1.0)
            psnr = parse_float(row["PSNR"], 0.0)
            den_psnr = parse_float(row["DensityPSNR"], 0.0)
            img_psnr = parse_float(row["RenderImagePSNR"], 0.0)
            is_direct = ("Direct" in row["DecodeMethod"])

            if cat == "ZFP_CUDA":
                family = "ZFP CUDA"
                short = mode.replace("ZFP_CUDA_RGBA_", "ZFP ").replace("ZFP_CUDA_Density_", "ZFP 1ch ")
            elif cat == "NanoVDB":
                family = "NanoVDB"
                short = mode.replace("NanoVDB_", "NVDB ").replace("_Density", " 1ch")
            else:
                family = "ASTC 3D (CPU)"
                short = mode.replace("ASTC3D_", "ASTC ").replace("_Fastest", "")

            pts.append({
                "id": mode,
                "label": short,
                "family": family,
                "decode_type": "Direct" if is_direct else ("CPU" if cat == "ASTC_3D" else "SW"),
                "sw_only_eligible": (not is_direct),
                "codec_ms": enc + dec,
                "e2e_ms": enc + dec + ren,
                "enc_ms": enc,
                "dec_ms": dec,
                "ren_ms": ren,
                "ratio": ratio,
                "psnr": psnr,
                "den_psnr": den_psnr,
                "img_psnr": img_psnr,
                "channels": "RGBA" if "RGBA" in ch else "Density",
                "m12_sweep": False,
            })

    return pts


FAMILY_STYLE = {
    "BC7 (Ours)":           {"color": "#64748B", "marker": "s", "z": 4},
    "VBC3D (Ours)":         {"color": "#2563EB", "marker": "o", "z": 5},
    "ControlGrid (Ours)":   {"color": "#059669", "marker": "D", "z": 6},
    "M12 Adaptive (Ours)":  {"color": "#DC2626", "marker": "*", "z": 7},
    "ZFP CUDA":             {"color": "#7C3AED", "marker": "^", "z": 5},
    "NanoVDB":              {"color": "#D97706", "marker": "P", "z": 5},
    "ASTC 3D (CPU)":        {"color": "#DB2777", "marker": "X", "z": 4},
}


def compute_pareto(points, x_key, y_key):
    """Pareto frontier: minimize x_key (time), maximize y_key (PSNR or ratio)."""
    valid = [p for p in points if math.isfinite(p[x_key]) and math.isfinite(p[y_key]) and p[x_key] > 0]
    valid.sort(key=lambda p: (p[x_key], -p[y_key]))
    front = []
    best_y = -float("inf")
    for p in valid:
        if p[y_key] > best_y:
            front.append(p)
            best_y = p[y_key]
    return front


def style_axes(ax, log_x=True, log_y=False):
    if log_x:
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{x:g}"))
    if log_y:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f"{y:g}"))
    ax.grid(True, which="major", linestyle="-", alpha=0.28, color="#94A3B8")
    ax.grid(True, which="minor", linestyle=":", alpha=0.16, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def smart_annotate(ax, points, x_key, y_key, fontsize=6.8):
    """Display-space greedy + iterative repulsion label placement with clean leader lines."""
    valid = [p for p in points if math.isfinite(p[x_key]) and math.isfinite(p[y_key]) and p[x_key] > 0]
    if not valid:
        return

    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    log_x = (ax.get_xscale() == "log")
    log_y = (ax.get_yscale() == "log")

    def to_norm(x, y):
        nx = (math.log10(x) - math.log10(xmin)) / (math.log10(xmax) - math.log10(xmin)) if log_x else (x - xmin) / (xmax - xmin)
        ny = (math.log10(y) - math.log10(ymin)) / (math.log10(ymax) - math.log10(ymin)) if log_y else (y - ymin) / (ymax - ymin)
        return nx, ny

    def from_norm(nx, ny):
        x = 10.0 ** (math.log10(xmin) + nx * (math.log10(xmax) - math.log10(xmin))) if log_x else (xmin + nx * (xmax - xmin))
        y = 10.0 ** (math.log10(ymin) + ny * (math.log10(ymax) - math.log10(ymin))) if log_y else (ymin + ny * (ymax - ymin))
        return x, y

    # Estimate normalized box size for each label
    pts_norm = []
    boxes = []  # [cx, cy, w, h, px, py, text]
    for p in valid:
        px, py = to_norm(p[x_key], p[y_key])
        pts_norm.append((px, py))
        lines = p["label"].split("\n")
        max_chars = max(len(l) for l in lines)
        w = min(0.36, max(0.11, max_chars * 0.0125))
        h = 0.042 * len(lines) + 0.012
        boxes.append([px, py, w, h, px, py, p["label"]])

    # Candidate initial offsets around each point (favoring clean open directions)
    candidates = [
        ( 0.02,  0.03, "left"),
        ( 0.02, -0.05, "left"),
        (-0.02,  0.03, "right"),
        (-0.02, -0.05, "right"),
        ( 0.00,  0.07, "center"),
        ( 0.00, -0.08, "center"),
        ( 0.08,  0.08, "left"),
        ( 0.08, -0.09, "left"),
        (-0.08,  0.08, "right"),
        (-0.08, -0.09, "right"),
        ( 0.14,  0.02, "left"),
        ( 0.14, -0.06, "left"),
        ( 0.14,  0.12, "left"),
        ( 0.14, -0.14, "left"),
        (-0.14,  0.12, "right"),
        (-0.14, -0.14, "right"),
    ]

    placed = []  # list of (x0, y0, x1, y1)

    def box_rect(cx, cy, w, h):
        return (cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5)

    def overlap_area(r1, r2):
        dx = min(r1[2], r2[2]) - max(r1[0], r2[0])
        dy = min(r1[3], r2[3]) - max(r1[1], r2[1])
        return (dx * dy) if (dx > 0 and dy > 0) else 0.0

    # Greedy placement in descending y then ascending x
    order = sorted(range(len(boxes)), key=lambda i: (-boxes[i][5], boxes[i][4]))
    chosen = [None] * len(boxes)

    for idx in order:
        _, _, w, h, px, py, text = boxes[idx]
        best_cost = 1e9
        best_pos = (px + w * 0.5 + 0.02, py)
        for ox, oy, align in candidates:
            if align == "left":
                cx = px + ox + w * 0.5
            elif align == "right":
                cx = px + ox - w * 0.5
            else:
                cx = px + ox
            cy = py + oy
            # Clamp inside axes with margin
            cx = max(w * 0.5 + 0.015, min(1.0 - w * 0.5 - 0.015, cx))
            cy = max(h * 0.5 + 0.02, min(1.0 - h * 0.5 - 0.02, cy))
            rect = box_rect(cx, cy, w, h)

            cost = ((cx - px) ** 2 + (cy - py) ** 2) * 1.2
            # Penalize overlap with already-placed boxes heavily
            for pr in placed:
                ov = overlap_area(rect, pr)
                if ov > 0:
                    cost += 200.0 * ov + 2.0
            # Penalize covering any data point
            for qx, qy in pts_norm:
                if rect[0] - 0.012 <= qx <= rect[2] + 0.012 and rect[1] - 0.015 <= qy <= rect[3] + 0.015:
                    cost += 1.5
            if cost < best_cost:
                best_cost = cost
                best_pos = (cx, cy)

        cx, cy = best_pos
        chosen[idx] = [cx, cy, w, h, px, py, text]
        placed.append(box_rect(cx, cy, w, h))

    # Iterative repulsion refinement (60 passes) to eliminate any residual overlaps
    for _ in range(60):
        moved = False
        for i in range(len(chosen)):
            for j in range(i + 1, len(chosen)):
                ri = box_rect(chosen[i][0], chosen[i][1], chosen[i][2], chosen[i][3])
                rj = box_rect(chosen[j][0], chosen[j][1], chosen[j][2], chosen[j][3])
                dx = min(ri[2], rj[2]) - max(ri[0], rj[0])
                dy = min(ri[3], rj[3]) - max(ri[1], rj[1])
                if dx > -0.004 and dy > -0.004:
                    moved = True
                    # Push apart primarily vertically, slightly horizontally
                    push_y = (dy + 0.008) * 0.52
                    if chosen[i][1] >= chosen[j][1]:
                        chosen[i][1] += push_y
                        chosen[j][1] -= push_y
                    else:
                        chosen[i][1] -= push_y
                        chosen[j][1] += push_y
                    if abs(chosen[i][0] - chosen[j][0]) < 0.06:
                        push_x = 0.012
                        if chosen[i][0] >= chosen[j][0]:
                            chosen[i][0] += push_x
                            chosen[j][0] -= push_x
                        else:
                            chosen[i][0] -= push_x
                            chosen[j][0] += push_x
            # Clamp inside axes
            w, h = chosen[i][2], chosen[i][3]
            chosen[i][0] = max(w * 0.5 + 0.012, min(1.0 - w * 0.5 - 0.012, chosen[i][0]))
            chosen[i][1] = max(h * 0.5 + 0.02, min(1.0 - h * 0.5 - 0.02, chosen[i][1]))
        if not moved:
            break

    for cx, cy, w, h, px, py, text in chosen:
        tx, ty = from_norm(cx, cy)
        dx_d = abs(cx - px)
        dy_d = abs(cy - py)
        use_arrow = (dx_d > w * 0.45 + 0.025) or (dy_d > h * 0.45 + 0.025)
        ax.annotate(
            text,
            xy=from_norm(px, py),
            xytext=(tx, ty),
            textcoords="data",
            fontsize=fontsize,
            ha="center",
            va="center",
            color="#0F172A",
            zorder=10,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#CBD5E1", lw=0.45, alpha=0.88),
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.65, alpha=0.75, shrinkA=2, shrinkB=3) if use_arrow else None,
        )


def ratio_bucket(ratio):
    """Map actual effective compression ratio to the 6 target buckets (4/8/16/32/64/128:1)."""
    targets = [4, 8, 16, 32, 64, 128]
    # Use log2 distance so 28.44->32, 58.51->64, 145.66->128, 10.67->8 or 16
    best = min(targets, key=lambda t: abs(math.log2(ratio) - math.log2(t)))
    return best


def add_family_legend(fig, include_decode_style=False):
    handles = []
    for fam, st in FAMILY_STYLE.items():
        handles.append(Line2D([0], [0], marker=st["marker"], color="w", label=fam,
                              markerfacecolor=st["color"], markersize=8, markeredgecolor="#0F172A", markeredgewidth=0.6))
    if include_decode_style:
        handles.append(Line2D([0], [0], marker="o", color="w", label="塗りつぶし = SW / CPU Decode",
                              markerfacecolor="#475569", markersize=7.5, markeredgecolor="#0F172A", markeredgewidth=0.8))
        handles.append(Line2D([0], [0], marker="o", color="w", label="白抜き太枠 = HW / Direct Decode",
                              markerfacecolor="white", markersize=7.5, markeredgecolor="#0F172A", markeredgewidth=1.8))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=True,
               facecolor="#F8FAFC", edgecolor="#CBD5E1", fontsize=8.5, bbox_to_anchor=(0.5, 0.005))


# ---------------------------------------------------------------------------
# Chart 1 & Chart 2: Fixed Compression Ratio (4 / 8 / 16 / 32 / 64 / 128:1)
#   X: Encode+Copy+Decode (Chart 1, SW)  /  Encode+Copy+Decode+Render (Chart 2, All)
#   Y: PSNR (linear)
# ---------------------------------------------------------------------------
def plot_fixed_ratio(pts, include_hw_direct: bool, filename: str):
    x_key = "e2e_ms" if include_hw_direct else "codec_ms"
    x_label = "Encode + Copy + Decode + Render (ms)  [対数軸 / 左ほど高速]" if include_hw_direct else "Encode + Copy + Decode (ms)  [対数軸 / 左ほど高速]"
    title_mode = "HW・Direct Decode 含む全方式（E2E 時間）" if include_hw_direct else "SW Decode 系（純粋コーデック時間）"

    # Filter RGBA points (exclude M0 Baseline from scatter; show M0 as reference line in Chart 2)
    rgba = [p for p in pts if p["channels"] == "RGBA" and p["family"] != "Baseline"]
    if not include_hw_direct:
        rgba = [p for p in rgba if p["sw_only_eligible"]]
    # Exclude NanoVDB Rgba8 full-volume 9.87 dB outlier from 4..128:1 buckets (its ratio is 2.44:1; note in subtitle)
    rgba = [p for p in rgba if p["ratio"] >= 3.0]

    buckets = [
        (4,   "4:1 帯 (3〜6:1)",         3.0,   6.0),
        (8,   "8:1 帯 (6〜12:1)",        6.0,  12.0),
        (16,  "16:1 帯 (12〜22:1)",     12.0,  22.0),
        (32,  "32:1 帯 (22〜45:1)",     22.0,  45.0),
        (64,  "64:1 帯 (45〜95:1)",     45.0,  95.0),
        (128, "128:1+ 帯 (95:1〜)",     95.0, 999.0),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.8))
    fig.subplots_adjust(left=0.055, right=0.98, top=0.88, bottom=0.125, wspace=0.22, hspace=0.30)

    fig.suptitle(
        f"圧縮比固定ベンチマーク（4 / 8 / 16 / 32 / 64 / 128:1）— {title_mode}\n"
        f"256³ Animated Smoke (RGBA8, 64 MiB) | RTX 5070 Ti | 左上ほど高速・高画質",
        fontsize=13, fontweight="bold", y=0.965, color="#0F172A"
    )

    m0_render = next((p["ren_ms"] for p in pts if p["family"] == "Baseline"), 0.153)

    for ax, (target_r, btitle, rmin, rmax) in zip(axes.flat, buckets):
        sub = [p for p in rgba if rmin <= p["ratio"] < rmax and p["psnr"] > 15.0]
        style_axes(ax, log_x=True, log_y=False)

        # Quality reference lines: 45 / 50 / 55 / 60 dB
        for qref in (45, 50, 55, 60):
            ax.axhline(qref, color="#94A3B8", linestyle="--", linewidth=0.75, alpha=0.55)
            ax.text(0.99, qref + 0.3, f"{qref} dB", transform=ax.get_yaxis_transform(),
                    ha="right", va="bottom", fontsize=7, color="#64748B", alpha=0.85)

        if include_hw_direct:
            ax.axvline(m0_render, color="#0F172A", linestyle=":", linewidth=1.0, alpha=0.5)
            ax.axvline(16.67, color="#EF4444", linestyle="--", linewidth=0.9, alpha=0.45)
            ax.text(16.67 * 1.08, 43.2, "60 FPS\n(16.7ms)", fontsize=6.5, color="#DC2626", alpha=0.8, va="bottom")

        # Plot points
        for p in sub:
            st = FAMILY_STYLE[p["family"]]
            is_hollow = include_hw_direct and p["decode_type"] in ("HW", "Direct")
            ms = 11 if st["marker"] == "*" else 8
            ax.scatter(
                p[x_key], p["psnr"],
                s=ms * ms * 1.15,
                marker=st["marker"],
                facecolors="white" if is_hollow else st["color"],
                edgecolors=st["color"] if is_hollow else "#0F172A",
                linewidths=1.9 if is_hollow else 0.7,
                zorder=st["z"],
            )

        # Pareto line inside bucket
        front = compute_pareto(sub, x_key, "psnr")
        if len(front) >= 2:
            ax.plot([p[x_key] for p in front], [p["psnr"] for p in front],
                    color="#0F172A", linestyle="-.", linewidth=1.1, alpha=0.55, zorder=3)

        # Customize label text with exact ratio
        labeled = []
        for p in sub:
            cp = dict(p)
            cp["label"] = f"{p['label']}\n({p['ratio']:.1f}:1, {p['psnr']:.1f}dB)"
            labeled.append(cp)

        # Set bounds cleanly before annotation
        ax.set_xlim(0.25 if not include_hw_direct else 0.12, 600.0)
        ymin = 20.0 if any(p["psnr"] < 40.0 for p in sub) else 42.0
        ymax = max([66.0] + [p["psnr"] + 4.5 for p in sub])
        ax.set_ylim(ymin, ymax)

        smart_annotate(ax, labeled, x_key, "psnr")

        ax.set_title(btitle, fontsize=10.5, fontweight="bold", color="#1E293B", pad=6)
        ax.set_ylabel("PSNR (dB) [線形軸]", fontsize=8.5, color="#334155")
        ax.set_xlabel(x_label, fontsize=8.0, color="#334155")

    add_family_legend(fig, include_decode_style=include_hw_direct)
    fig.savefig(OUT_DIR / f"{filename}.png")
    fig.savefig(OUT_DIR / f"{filename}.svg")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chart 3 & Chart 4: Fixed Quality (45 / 50 / 55 / 60 dB)
#   X: Encode+Copy+Decode (Chart 3, SW)  /  Encode+Copy+Decode+Render (Chart 4, All)
#   Y: Effective Compression Ratio (log)
# ---------------------------------------------------------------------------
def plot_fixed_quality(pts, include_hw_direct: bool, filename: str):
    x_key = "e2e_ms" if include_hw_direct else "codec_ms"
    x_label = "Encode + Copy + Decode + Render (ms)  [対数軸 / 左ほど高速]" if include_hw_direct else "Encode + Copy + Decode (ms)  [対数軸 / 左ほど高速]"
    title_mode = "HW・Direct Decode 含む全方式（E2E 時間）" if include_hw_direct else "SW Decode 系（純粋コーデック時間）"

    rgba = [p for p in pts if p["channels"] == "RGBA" and p["family"] != "Baseline"]
    if not include_hw_direct:
        rgba = [p for p in rgba if p["sw_only_eligible"]]

    quality_targets = [
        (45.0, "品質固定: ≥ 45 dB（高圧縮・実用プレビュー帯）"),
        (50.0, "品質固定: ≥ 50 dB（リアルタイム高品質帯）"),
        (55.0, "品質固定: ≥ 55 dB（高忠実度ボリューム帯）"),
        (60.0, "品質固定: ≥ 60 dB（ニアロスレス帯）"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2))
    fig.subplots_adjust(left=0.065, right=0.975, top=0.885, bottom=0.125, wspace=0.20, hspace=0.28)

    fig.suptitle(
        f"品質固定ベンチマーク（45 / 50 / 55 / 60 dB 以上を達成する手法比較）— {title_mode}\n"
        f"256³ Animated Smoke (RGBA8, 64 MiB) | RTX 5070 Ti | 左上ほど高速・高圧縮",
        fontsize=13, fontweight="bold", y=0.965, color="#0F172A"
    )

    m0_render = next((p["ren_ms"] for p in pts if p["family"] == "Baseline"), 0.153)

    for ax, (q_thresh, qtitle) in zip(axes.flat, quality_targets):
        # Allow a tiny 0.25 dB tolerance so 44.89 dB (~45 dB) and 59.88 dB (~60 dB) are visibly included with exact dB shown
        tol = 0.25
        qualifying = [p for p in rgba if p["psnr"] >= (q_thresh - tol)]

        # For each (family, decode_type), also highlight the highest-ratio qualifying points
        style_axes(ax, log_x=True, log_y=True)

        # Horizontal compression ratio guides: 4 / 8 / 16 / 32 / 64 / 128:1
        for rref in (4, 8, 16, 32, 64, 128):
            ax.axhline(rref, color="#94A3B8", linestyle="--", linewidth=0.75, alpha=0.5)
            ax.text(0.995, rref * 1.04, f"{rref}:1", transform=ax.get_yaxis_transform(),
                    ha="right", va="bottom", fontsize=7.5, color="#64748B", alpha=0.85)

        if include_hw_direct:
            ax.axvline(m0_render, color="#0F172A", linestyle=":", linewidth=1.0, alpha=0.45)
            ax.axvline(4.17, color="#10B981", linestyle=":", linewidth=0.9, alpha=0.55)
            ax.axvline(16.67, color="#EF4444", linestyle="--", linewidth=0.9, alpha=0.45)
            ax.text(4.17 * 1.06, 2.35, "240 FPS", fontsize=6.5, color="#059669", alpha=0.85)
            ax.text(16.67 * 1.06, 2.35, "60 FPS", fontsize=6.5, color="#DC2626", alpha=0.85)

        # Keep clean representative subset so plots don't clutter with redundant lower-ratio points of same family+decode
        # Keep Pareto-optimal per (family, decode_type)
        kept = []
        groups = {}
        for p in qualifying:
            groups.setdefault((p["family"], p["decode_type"]), []).append(p)
        for grp_pts in groups.values():
            # Sort by ratio descending, keep points that improve speed (pareto within group)
            gfront = compute_pareto(grp_pts, x_key, "ratio")
            kept.extend(gfront)

        # Plot non-kept qualifying points faintly for completeness
        kept_ids = {p["id"] for p in kept}
        for p in qualifying:
            st = FAMILY_STYLE[p["family"]]
            is_hollow = include_hw_direct and p["decode_type"] in ("HW", "Direct")
            is_main = p["id"] in kept_ids
            ms = (11.5 if st["marker"] == "*" else 8.5) if is_main else 5.5
            ax.scatter(
                p[x_key], p["ratio"],
                s=ms * ms * 1.15,
                marker=st["marker"],
                facecolors="white" if is_hollow else st["color"],
                edgecolors=st["color"] if is_hollow else "#0F172A",
                linewidths=(2.0 if is_hollow else 0.75) if is_main else 0.5,
                alpha=1.0 if is_main else 0.30,
                zorder=st["z"] if is_main else 2,
            )

        # Global Pareto frontier across all qualifying methods
        gfront_all = compute_pareto(qualifying, x_key, "ratio")
        if len(gfront_all) >= 2:
            ax.plot([p[x_key] for p in gfront_all], [p["ratio"] for p in gfront_all],
                    color="#0F172A", linestyle="-.", linewidth=1.3, alpha=0.65, zorder=3,
                    label="Pareto Frontier")

        ax.set_xlim(0.25 if not include_hw_direct else 0.12, 600.0)
        ax.set_ylim(2.0, 260.0)
        ax.set_yticks([2, 4, 8, 16, 32, 64, 128, 256])

        labeled = []
        for p in kept:
            cp = dict(p)
            cp["label"] = f"{p['label']}\n({p['ratio']:.1f}:1, {p['psnr']:.1f}dB)"
            labeled.append(cp)
        smart_annotate(ax, labeled, x_key, "ratio")

        ax.set_title(qtitle, fontsize=10.5, fontweight="bold", color="#1E293B", pad=6)
        ax.set_ylabel("実効圧縮比 Effective Ratio (:1) [対数軸]", fontsize=8.5, color="#334155")
        ax.set_xlabel(x_label, fontsize=8.5, color="#334155")

    add_family_legend(fig, include_decode_style=include_hw_direct)
    fig.savefig(OUT_DIR / f"{filename}.png")
    fig.savefig(OUT_DIR / f"{filename}.svg")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chart 5: Unified Rate-Distortion & Speed Pareto Overview (All Methods)
# ---------------------------------------------------------------------------
def plot_overview(pts, filename: str):
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.4))
    fig.subplots_adjust(left=0.05, right=0.985, top=0.84, bottom=0.19, wspace=0.23)

    fig.suptitle(
        "総合性能マップ（M0〜M12 vs ZFP CUDA / NanoVDB / ASTC 3D）— 256³ Animated Smoke, RTX 5070 Ti",
        fontsize=13.5, fontweight="bold", y=0.955, color="#0F172A"
    )

    rgba = [p for p in pts if p["channels"] == "RGBA" and p["family"] != "Baseline" and p["psnr"] > 15.0]

    # Panel A: Rate-Distortion Curve (Effective Ratio [log] vs PSNR [linear])
    ax = axes[0]
    style_axes(ax, log_x=True, log_y=False)
    for rref in (4, 8, 16, 32, 64, 128):
        ax.axvline(rref, color="#CBD5E1", linestyle="--", linewidth=0.75)
    for qref in (45, 50, 55, 60):
        ax.axhline(qref, color="#CBD5E1", linestyle="--", linewidth=0.75)

    # Connect curves per family (SW / best)
    curve_families = [
        ("ControlGrid (Ours)", "Direct"),
        ("VBC3D (Ours)", "SW"),
        ("M12 Adaptive (Ours)", "Direct"),
        ("ZFP CUDA", "SW"),
        ("ASTC 3D (CPU)", "CPU"),
    ]
    for fam, dt in curve_families:
        sub = sorted([p for p in rgba if p["family"] == fam and p["decode_type"] == dt], key=lambda p: p["ratio"])
        if len(sub) >= 2:
            st = FAMILY_STYLE[fam]
            ax.plot([p["ratio"] for p in sub], [p["psnr"] for p in sub],
                    color=st["color"], linewidth=1.8, alpha=0.85, zorder=st["z"] - 1)

    for p in rgba:
        if p["family"] == "M12 Adaptive (Ours)" and p["decode_type"] == "SW":
            continue
        if p["family"] == "ControlGrid (Ours)" and p["decode_type"] == "SW":
            continue
        st = FAMILY_STYLE[p["family"]]
        ms = 10 if st["marker"] == "*" else 7.5
        ax.scatter(p["ratio"], p["psnr"], s=ms * ms, marker=st["marker"],
                   color=st["color"], edgecolors="#0F172A", linewidths=0.65, zorder=st["z"])

    ax.set_xlim(2.5, 220.0)
    ax.set_xticks([4, 8, 16, 32, 64, 128])
    ax.set_ylim(20.0, 68.0)
    ax.set_xlabel("実効圧縮比 Effective Ratio (:1) [対数軸]", fontsize=9)
    ax.set_ylabel("Volume PSNR (dB) [線形軸]", fontsize=9)
    ax.set_title("(A) Rate-Distortion 曲線（右上ほど高圧縮・高画質）", fontsize=10, fontweight="bold")

    key_labels = [p for p in rgba if p["id"] in (
        "M1_BC7_HW_Direct", "M3_VBC3D_SW_Software", "M8_CG_4_2_Direct",
        "M9_CG_8_4_Direct", "M10_CG_8_3_Direct", "M11_CG_8_2_Direct",
        "M12_Adaptive_Direct", "M12_63dB_Direct",
        "ZFP_CUDA_RGBA_8.0bpp", "ZFP_CUDA_RGBA_2.0bpp", "ZFP_CUDA_RGBA_1.0bpp",
        "ASTC3D_4x4x4_Fastest", "ASTC3D_6x6x6_Fastest"
    )]
    smart_annotate(ax, key_labels, "ratio", "psnr")

    # Panel B: End-to-End Time (log) vs Render Image PSNR (linear) — includes NanoVDB Rgba8!
    ax = axes[1]
    style_axes(ax, log_x=True, log_y=False)
    rgba_all = [p for p in pts if p["channels"] == "RGBA" and p["family"] != "Baseline" and math.isfinite(p["img_psnr"])]
    ax.axvline(16.67, color="#EF4444", linestyle="--", linewidth=0.9, alpha=0.55)
    ax.text(16.67 * 1.08, 45.0, "60 FPS", fontsize=7.5, color="#DC2626")

    for p in rgba_all:
        st = FAMILY_STYLE[p["family"]]
        is_hollow = p["decode_type"] in ("HW", "Direct")
        ms = 10 if st["marker"] == "*" else 7.5
        ax.scatter(p["e2e_ms"], p["img_psnr"], s=ms * ms, marker=st["marker"],
                   facecolors="white" if is_hollow else st["color"],
                   edgecolors=st["color"] if is_hollow else "#0F172A",
                   linewidths=1.8 if is_hollow else 0.65, zorder=st["z"])

    ax.set_xlim(0.25, 600.0)
    ax.set_ylim(42.0, 105.0)
    ax.set_xlabel("Encode + Copy + Decode + Render (ms) [対数軸]", fontsize=9)
    ax.set_ylabel("Render Image PSNR (dB) [線形軸]", fontsize=9)
    ax.set_title("(B) E2E 時間 vs レンダリング画質（NanoVDB含む）", fontsize=10, fontweight="bold")

    img_labels = [p for p in rgba_all if p["id"] in (
        "M1_BC7_HW_Direct", "M3_VBC3D_SW_Software", "M8_CG_4_2_Direct",
        "M11_CG_8_2_Software", "M11_CG_8_2_Direct", "M12_Adaptive_Software",
        "M12_63dB_Software", "ZFP_CUDA_RGBA_8.0bpp", "ZFP_CUDA_RGBA_2.0bpp",
        "NanoVDB_Rgba8_SW", "NanoVDB_Rgba8_Direct", "ASTC3D_4x4x4_Fastest", "ASTC3D_6x6x6_Fastest"
    )]
    smart_annotate(ax, img_labels, "e2e_ms", "img_psnr")

    # Panel C: 1ch Density-only vs RGBA Density PSNR (E2E Time vs Density PSNR)
    ax = axes[2]
    style_axes(ax, log_x=True, log_y=False)
    dens_pts = [p for p in pts if p["family"] != "Baseline" and math.isfinite(p["den_psnr"]) and p["den_psnr"] < 140.0]
    for qref in (45, 50, 55, 60):
        ax.axhline(qref, color="#CBD5E1", linestyle="--", linewidth=0.75)

    for p in dens_pts:
        if p["family"] == "M12 Adaptive (Ours)" and p["decode_type"] == "Direct":
            continue
        st = FAMILY_STYLE[p["family"]]
        is_1ch = (p["channels"] == "Density")
        ms = 9.5 if is_1ch else 7.0
        ax.scatter(p["e2e_ms"], p["den_psnr"], s=ms * ms, marker=st["marker"],
                   facecolors=st["color"] if is_1ch else "white",
                   edgecolors="#0F172A" if is_1ch else st["color"],
                   linewidths=0.9 if is_1ch else 1.5,
                   alpha=1.0 if is_1ch else 0.85, zorder=st["z"])

    ax.set_xlim(0.25, 600.0)
    ax.set_ylim(35.0, 95.0)
    ax.set_xlabel("Encode + Copy + Decode + Render (ms) [対数軸]", fontsize=9)
    ax.set_ylabel("Density PSNR (dB) [線形軸]", fontsize=9)
    ax.set_title("(C) Density 品質比較（塗: 1ch専用 / 枠: 4ch RGBA）", fontsize=10, fontweight="bold")

    den_labels = [p for p in dens_pts if p["id"] in (
        "M1_BC7_HW_Direct", "M8_CG_4_2_Direct", "M11_CG_8_2_Software", "M12_63dB_Software",
        "ZFP_CUDA_Density_1.0bpp", "ZFP_CUDA_Density_4.0bpp",
        "NanoVDB_Fp4_Density_SW", "NanoVDB_Fp8_Density_Direct",
        "ASTC3D_4x4x4_Fastest"
    )]
    smart_annotate(ax, den_labels, "e2e_ms", "den_psnr")

    add_family_legend(fig, include_decode_style=True)
    fig.savefig(OUT_DIR / f"{filename}.png")
    fig.savefig(OUT_DIR / f"{filename}.svg")
    plt.close(fig)


def main():
    pts = load_all_points()
    print(f"Loaded {len(pts)} measured benchmark points.")

    plot_fixed_ratio(pts, include_hw_direct=False, filename="01_fixed_ratio_sw_codec_vs_psnr")
    plot_fixed_ratio(pts, include_hw_direct=True,  filename="02_fixed_ratio_all_e2e_vs_psnr")
    plot_fixed_quality(pts, include_hw_direct=False, filename="03_fixed_quality_sw_codec_vs_ratio")
    plot_fixed_quality(pts, include_hw_direct=True,  filename="04_fixed_quality_all_e2e_vs_ratio")
    plot_overview(pts, filename="05_overview_all_methods_pareto")

    print(f"Saved 5 charts (PNG + SVG) to: {OUT_DIR}")


if __name__ == "__main__":
    main()
