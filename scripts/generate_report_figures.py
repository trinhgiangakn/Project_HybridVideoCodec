"""Generate Part 1 report figures: R-D curves, BD-Rate/BD-PSNR, and ME speed/search_pts (Member 2).

Reads JSON/CSV outputs from ``hvc/benchmark.py`` and saves high-DPI PNG figures
into ``report_figures/``:
    - ``fig1_rd_curves_hybrid_vs_mjpeg.png``: R-D curves (PSNR-Y vs kbps) for each sequence
    - ``fig2_bd_rate_psnr_summary.png``: BD-Rate (%) and BD-PSNR (dB) summary across sequences
    - ``fig3_me_speed_and_search_pts.png``: FPS and average ``search_pts`` comparison across
      Full Search, Diamond Search, and 2D-FFT Phase Correlation.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Ensure package root is importable when invoked as a standalone script
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from hvc.codec import HybridVideoEncoder
from hvc.color_io import rgb_to_ycbcr420
from hvc.data_utils import generate_synthetic_video, load_video_frames
from hvc.halfpel_fir import build_halfpel_planes
from hvc.metrics import compute_psnr
from hvc.motion_estimation import (
    diamond_search_block,
    fft_phase_corr_block,
    full_search_block,
)
from hvc.types import CodecConfig

DEFAULT_BENCHMARK_JSON = _PROJECT_ROOT / "results" / "benchmark_results.json"
DEFAULT_BENCHMARK_CSV = _PROJECT_ROOT / "results" / "benchmark_results.csv"
DEFAULT_ME_JSON = _PROJECT_ROOT / "results" / "me_comparison.json"
DEFAULT_OUT_DIR = _PROJECT_ROOT / "report_figures"

_PALETTE = {
    "hybrid": "#0284C7",   # deep sky blue
    "mjpeg": "#DC2626",    # crimson
    "full": "#64748B",     # slate
    "diamond": "#0284C7",  # blue
    "fft": "#16A34A",      # green
    "y_bar": "#2563EB",
    "yuv_bar": "#0EA5E9",
    "grid": "#CBD5E1",
}


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#94A3B8",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": _PALETTE["grid"],
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.75,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def load_benchmark_data(
    json_path: Path = DEFAULT_BENCHMARK_JSON,
    csv_path: Path | None = DEFAULT_BENCHMARK_CSV,
) -> list[dict[str, Any]]:
    """Load sequence benchmark records from JSON (preferred) or flat CSV fallback."""
    if json_path.exists():
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        return list(raw.get("sequences", []))

    if csv_path is not None and csv_path.exists():
        grouped: dict[str, dict[str, Any]] = {}
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                seq = row["sequence"]
                if seq not in grouped:
                    grouped[seq] = {
                        "sequence": seq,
                        "num_frames": int(row["num_frames"]),
                        "fps": float(row["fps"]),
                        "width": int(row["width"]),
                        "height": int(row["height"]),
                        "bd_rate_y_pct": _parse_opt_float(row.get("bd_rate_y_pct")),
                        "bd_psnr_y_db": _parse_opt_float(row.get("bd_psnr_y_db")),
                        "bd_rate_yuv_pct": _parse_opt_float(row.get("bd_rate_yuv_pct")),
                        "bd_psnr_yuv_db": _parse_opt_float(row.get("bd_psnr_yuv_db")),
                        "mjpeg_points": [],
                        "hybrid_points": [],
                    }
                pt = {
                    "codec": row["codec"],
                    "variant": row.get("variant", row["codec"]),
                    "param_name": row["param_name"],
                    "param_value": int(row["param_value"]),
                    "bitrate_kbps": float(row["bitrate_kbps"]),
                    "psnr_y": float(row["psnr_y"]),
                    "psnr_yuv": float(row["psnr_yuv"]),
                    "ssim_y": float(row["ssim_y"]),
                    "encode_fps": float(row["encode_fps"]),
                    "decode_fps": float(row["decode_fps"]),
                }
                if row["codec"] == "mjpeg":
                    grouped[seq]["mjpeg_points"].append(pt)
                else:
                    grouped[seq]["hybrid_points"].append(pt)
        return list(grouped.values())

    raise FileNotFoundError(
        f"Benchmark results not found at {json_path} or {csv_path}. "
        "Run `python -m hvc.benchmark ...` first."
    )


def _parse_opt_float(value: str | None) -> float | None:
    if value is None or value.strip() == "":
        return None
    return float(value)


def _measure_me_search_pts(
    frames: Sequence[np.ndarray],
    search_range: int = 16,
    use_halfpel: bool = True,
    qp: int = 26,
) -> dict[str, dict[str, float]]:
    """Measure encode FPS, PSNR-Y, and average ``search_pts`` per 16x16 MB for 3 ME algos."""
    algos = ("full", "diamond", "fft")
    y_frames = [rgb_to_ycbcr420(f)[0] for f in frames]
    results: dict[str, dict[str, float]] = {}

    # Warm up Numba JIT paths before timing
    if len(y_frames) >= 2:
        w_planes = build_halfpel_planes(y_frames[0])
        w_blk = y_frames[1][:16, :16]
        full_search_block(w_blk, w_planes, 0, 0, 16, search_range, (0, 0), 1.0, use_halfpel)
        diamond_search_block(w_blk, w_planes, 0, 0, 16, search_range, 0, 0, 1.0, use_halfpel)
        fft_phase_corr_block(w_blk, w_planes, 0, 0, 16, search_range, (0, 0), 1.0, use_halfpel)

    # Measure average search_pts on consecutive frame pairs (16x16 blocks)
    pts_by_algo: dict[str, list[int]] = {a: [] for a in algos}
    lam_motion = float(np.sqrt(0.85 * (2.0 ** ((qp - 12) / 3.0))))
    pair_limit = min(len(y_frames) - 1, 8)
    for t in range(pair_limit):
        ref_planes = build_halfpel_planes(y_frames[t])
        cur_y = y_frames[t + 1]
        h, w = cur_y.shape
        for r in range(0, h, 16):
            for c in range(0, w, 16):
                cur_blk = cur_y[r : r + 16, c : c + 16]
                _, _, _, pts_f = full_search_block(
                    cur_blk, ref_planes, r, c, 16, search_range, (0, 0), lam_motion, use_halfpel
                )
                _, _, _, pts_d = diamond_search_block(
                    cur_blk, ref_planes, r, c, 16, search_range, 0, 0, lam_motion, use_halfpel
                )
                _, _, _, pts_fft = fft_phase_corr_block(
                    cur_blk, ref_planes, r, c, 16, search_range, (0, 0), lam_motion, use_halfpel
                )
                pts_by_algo["full"].append(int(pts_f))
                pts_by_algo["diamond"].append(int(pts_d))
                pts_by_algo["fft"].append(int(pts_fft))

    for algo in algos:
        cfg = CodecConfig(
            me_algo=algo,  # type: ignore[arg-type]
            qp=qp,
            search_range=search_range,
            use_halfpel=use_halfpel,
            gop_size=max(len(frames), 15),
        )
        enc = HybridVideoEncoder(cfg)
        t0 = time.perf_counter()
        data, _infos = enc.encode(frames)
        elapsed = max(time.perf_counter() - t0, 1e-9)

        psnr_list = []
        for idx, orig_y in enumerate(y_frames):
            rec_y = enc.recon_frames[idx][0]
            psnr_list.append(float(compute_psnr(orig_y, rec_y)))

        results[algo] = {
            "encode_fps": float(len(frames) / elapsed),
            "encode_time_sec": float(elapsed),
            "avg_search_pts": float(np.mean(pts_by_algo[algo])) if pts_by_algo[algo] else 0.0,
            "bitrate_kbps": float(len(data) * 8.0 * cfg.fps / len(frames) / 1000.0),
            "psnr_y": float(np.mean(psnr_list)) if psnr_list else 0.0,
        }

    return results


def _pchip_bd_rate_only(
    rates_ref: Sequence[float],
    psnrs_ref: Sequence[float],
    rates_test: Sequence[float],
    psnrs_test: Sequence[float],
) -> float | None:
    """Compute BD-Rate (%) over overlapping PSNR range even when bitrates do not overlap."""
    from scipy.interpolate import PchipInterpolator

    if len(rates_ref) < 2 or len(rates_test) < 2:
        return None
    pr = np.asarray(psnrs_ref, dtype=np.float64)
    lr = np.log10(np.asarray(rates_ref, dtype=np.float64))
    pt = np.asarray(psnrs_test, dtype=np.float64)
    lt = np.log10(np.asarray(rates_test, dtype=np.float64))

    or_idx = np.argsort(pr)
    ot_idx = np.argsort(pt)
    pr, lr = pr[or_idx], lr[or_idx]
    pt, lt = pt[ot_idx], lt[ot_idx]

    if np.any(np.diff(pr) <= 0.0) or np.any(np.diff(pt) <= 0.0):
        return None
    min_p = max(float(pr[0]), float(pt[0]))
    max_p = min(float(pr[-1]), float(pt[-1]))
    if max_p <= min_p:
        return None

    int_ref = float(PchipInterpolator(pr, lr).integrate(min_p, max_p))
    int_test = float(PchipInterpolator(pt, lt).integrate(min_p, max_p))
    return float((10.0 ** ((int_test - int_ref) / (max_p - min_p)) - 1.0) * 100.0)


def _ensure_bd_fields(sequences: Sequence[dict[str, Any]]) -> None:
    """Fill missing BD-Rate fields from overlapping PSNR when JSON returned None."""
    for seq in sequences:
        hyb = seq.get("hybrid_points", [])
        jpg = seq.get("mjpeg_points", [])
        if seq.get("bd_rate_y_pct") is None and hyb and jpg:
            seq["bd_rate_y_pct"] = _pchip_bd_rate_only(
                [p["bitrate_kbps"] for p in jpg],
                [p["psnr_y"] for p in jpg],
                [p["bitrate_kbps"] for p in hyb],
                [p["psnr_y"] for p in hyb],
            )
        if seq.get("bd_rate_yuv_pct") is None and hyb and jpg:
            seq["bd_rate_yuv_pct"] = _pchip_bd_rate_only(
                [p["bitrate_kbps"] for p in jpg],
                [p["psnr_yuv"] for p in jpg],
                [p["bitrate_kbps"] for p in hyb],
                [p["psnr_yuv"] for p in hyb],
            )


def plot_rd_curves(
    sequences: Sequence[dict[str, Any]],
    out_path: Path,
) -> Path:
    """Plot R-D curves (PSNR-Y vs Bitrate kbps) comparing Hybrid .dvid vs MJPEG."""
    n = len(sequences)
    cols = 2 if n > 1 else 1
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.2 * cols, 4.4 * rows), squeeze=False)

    for idx, seq in enumerate(sequences):
        ax = axes[idx // cols][idx % cols]
        name = seq["sequence"]
        hyb = sorted(seq.get("hybrid_points", []), key=lambda p: p["bitrate_kbps"])
        jpg = sorted(seq.get("mjpeg_points", []), key=lambda p: p["bitrate_kbps"])

        if hyb:
            hx = [p["bitrate_kbps"] for p in hyb]
            hy = [p["psnr_y"] for p in hyb]
            ax.plot(hx, hy, "-o", color=_PALETTE["hybrid"], lw=2.2, ms=6, label="Hybrid H.264-lite (.dvid)")
            for p in hyb:
                ax.annotate(
                    f"QP{p['param_value']}",
                    (p["bitrate_kbps"], p["psnr_y"]),
                    textcoords="offset points",
                    xytext=(4, 5),
                    fontsize=7.5,
                    color=_PALETTE["hybrid"],
                )

        if jpg:
            mx = [p["bitrate_kbps"] for p in jpg]
            my = [p["psnr_y"] for p in jpg]
            ax.plot(mx, my, "--s", color=_PALETTE["mjpeg"], lw=2.0, ms=5.5, label="MJPEG Baseline (3ch)")
            for p in jpg:
                ax.annotate(
                    f"Q{p['param_value']}",
                    (p["bitrate_kbps"], p["psnr_y"]),
                    textcoords="offset points",
                    xytext=(4, -10),
                    fontsize=7.5,
                    color=_PALETTE["mjpeg"],
                )

        bd_rate = seq.get("bd_rate_y_pct")
        bd_psnr = seq.get("bd_psnr_y_db")
        if bd_rate is not None:
            badge = f"BD-Rate: {bd_rate:+.1f}%"
            if bd_psnr is not None:
                badge += f"\nBD-PSNR: {bd_psnr:+.2f} dB"
            ax.text(
                0.97,
                0.06,
                badge,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#0F172A",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#E0F2FE", edgecolor="#0284C7", lw=1.0),
            )

        ax.set_title(f"{name.capitalize()} ({seq['width']}×{seq['height']}, {seq['num_frames']}f)")
        ax.set_xlabel("Bitrate (kbps)")
        ax.set_ylabel("PSNR-Y (dB)")
        ax.margins(x=0.08, y=0.14)
        ax.legend(loc="center right", fontsize=8.5)

    for idx in range(n, rows * cols):
        axes[idx // cols][idx % cols].set_visible(False)

    fig.suptitle("Rate–Distortion Curves: Hybrid H.264-lite (.dvid) vs MJPEG Baseline", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_bd_summary(
    sequences: Sequence[dict[str, Any]],
    out_path: Path,
) -> Path:
    """Plot BD-Rate (%) and BD-PSNR (dB) comparison bars across all sequences."""
    names = [s["sequence"].capitalize() for s in sequences]
    x = np.arange(len(names))
    w = 0.36

    bd_rate_y = [float(s["bd_rate_y_pct"]) if s.get("bd_rate_y_pct") is not None else 0.0 for s in sequences]
    bd_rate_yuv = [float(s["bd_rate_yuv_pct"]) if s.get("bd_rate_yuv_pct") is not None else 0.0 for s in sequences]
    bd_psnr_y = [float(s["bd_psnr_y_db"]) if s.get("bd_psnr_y_db") is not None else 0.0 for s in sequences]
    bd_psnr_yuv = [float(s["bd_psnr_yuv_db"]) if s.get("bd_psnr_yuv_db") is not None else 0.0 for s in sequences]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Left: BD-Rate (%)
    b1 = ax1.bar(x - w / 2, bd_rate_y, w, color="#16A34A", edgecolor="#14532D", lw=0.7, label="BD-Rate (Y)")
    b2 = ax1.bar(x + w / 2, bd_rate_yuv, w, color="#4ADE80", edgecolor="#14532D", lw=0.7, label="BD-Rate (YUV)")
    avg_r = float(np.mean(bd_rate_y)) if bd_rate_y else 0.0
    ax1.axhline(avg_r, color="#15803D", linestyle="--", lw=1.4, label=f"Avg Y: {avg_r:+.1f}%")
    ax1.axhline(0, color="#334155", lw=1.0)
    ax1.set_xticks(x, names)
    ax1.set_ylabel("BD-Rate (%)  [âm = tiết kiệm bit]")
    ax1.set_title("BD-Rate Savings vs MJPEG Baseline")
    ax1.legend(fontsize=8.5)
    if bd_rate_y:
        lo = min(min(bd_rate_y), min(bd_rate_yuv), 0.0)
        hi = max(max(bd_rate_y), max(bd_rate_yuv), 0.0)
        span = max(hi - lo, 10.0)
        ax1.set_ylim(lo - 0.18 * span, hi + 0.14 * span)
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            va = "top" if val < 0 else "bottom"
            offset = -0.025 * (ax1.get_ylim()[1] - ax1.get_ylim()[0]) if val < 0 else 0.02 * (ax1.get_ylim()[1] - ax1.get_ylim()[0])
            ax1.text(bar.get_x() + bar.get_width() / 2, val + offset, f"{val:+.1f}%", ha="center", va=va, fontsize=8)

    # Right: BD-PSNR (dB)
    has_bd_psnr = any(s.get("bd_psnr_y_db") is not None for s in sequences)
    if has_bd_psnr:
        p1 = ax2.bar(x - w / 2, bd_psnr_y, w, color=_PALETTE["y_bar"], edgecolor="#1E3A8A", lw=0.7, label="BD-PSNR (Y)")
        p2 = ax2.bar(x + w / 2, bd_psnr_yuv, w, color=_PALETTE["yuv_bar"], edgecolor="#0C4A6E", lw=0.7, label="BD-PSNR (YUV)")
        valid_py = [float(s["bd_psnr_y_db"]) for s in sequences if s.get("bd_psnr_y_db") is not None]
        avg_p = float(np.mean(valid_py)) if valid_py else 0.0
        ax2.axhline(avg_p, color="#1D4ED8", linestyle="--", lw=1.4, label=f"Avg Y (n={len(valid_py)}): {avg_p:+.2f} dB")
        ax2.axhline(0, color="#334155", lw=1.0)
        ax2.set_xticks(x, names)
        ax2.set_ylabel("BD-PSNR (dB)  [dương = tốt hơn]")
        ax2.set_title("BD-PSNR Gain vs MJPEG Baseline")
        ax2.legend(fontsize=8.5)
        for i, bar in enumerate(p1):
            raw_v = sequences[i].get("bd_psnr_y_db")
            label = f"{float(raw_v):+.2f}" if raw_v is not None else "N/A"
            y_pos = bar.get_height() + 0.12 if raw_v is not None else 0.18
            ax2.text(bar.get_x() + bar.get_width() / 2, y_pos, label, ha="center", va="bottom", fontsize=8)
        for i, bar in enumerate(p2):
            raw_v = sequences[i].get("bd_psnr_yuv_db")
            label = f"{float(raw_v):+.2f}" if raw_v is not None else "N/A"
            y_pos = bar.get_height() + 0.12 if raw_v is not None else 0.18
            ax2.text(bar.get_x() + bar.get_width() / 2, y_pos, label, ha="center", va="bottom", fontsize=8)
    else:
        # Show average PSNR-Y of Hybrid vs MJPEG at each sequence's lowest bitrate comparison
        hyb_avg = [float(np.mean([p["psnr_y"] for p in s.get("hybrid_points", [])])) for s in sequences]
        jpg_avg = [float(np.mean([p["psnr_y"] for p in s.get("mjpeg_points", [])])) for s in sequences]
        ax2.bar(x - w / 2, hyb_avg, w, color=_PALETTE["hybrid"], edgecolor="#0C4A6E", lw=0.7, label="Hybrid Avg PSNR-Y")
        ax2.bar(x + w / 2, jpg_avg, w, color=_PALETTE["mjpeg"], edgecolor="#7F1D1D", lw=0.7, label="MJPEG Avg PSNR-Y")
        ax2.set_xticks(x, names)
        ax2.set_ylabel("PSNR-Y (dB)")
        ax2.set_title("Avg PSNR-Y (BD-PSNR N/A: no bitrate overlap)")
        ax2.set_ylim(0, max(max(hyb_avg, default=40.0), max(jpg_avg, default=40.0)) * 1.28)
        ax2.legend(fontsize=8.5)
        for xi, (hv, jv) in enumerate(zip(hyb_avg, jpg_avg)):
            ax2.text(xi - w / 2, hv + 0.6, f"{hv:.1f}", ha="center", va="bottom", fontsize=7.8)
            ax2.text(xi + w / 2, jv + 0.6, f"{jv:.1f}", ha="center", va="bottom", fontsize=7.8)

    fig.suptitle("Bjøntegaard Delta Summary: Hybrid H.264-lite (.dvid) vs MJPEG Baseline", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_me_comparison(
    me_stats: dict[str, dict[str, float]],
    out_path: Path,
    subtitle: str = "",
) -> Path:
    """Plot encoding FPS (speedup) and average ``search_pts``/block for 3 ME algorithms."""
    order = ("full", "diamond", "fft")
    labels = ["Full Search\n(Vét cạn)", "Diamond Search\n(LDSP+SDSP)", "2D-FFT Phase\n(Hann+IFFT2)"]
    colors = [_PALETTE["full"], _PALETTE["diamond"], _PALETTE["fft"]]
    x = np.arange(len(order))

    fps_vals = [me_stats[k]["encode_fps"] for k in order]
    pts_vals = [me_stats[k]["avg_search_pts"] for k in order]
    psnr_vals = [me_stats[k]["psnr_y"] for k in order]
    base_fps = max(fps_vals[0], 1e-9)
    base_pts = max(pts_vals[0], 1e-9)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.8))

    # Left: Encode FPS
    bars1 = ax1.bar(x, fps_vals, width=0.55, color=colors, edgecolor="#0F172A", lw=0.8)
    ax1.set_xticks(x, labels)
    ax1.set_ylabel("Encode Speed (FPS)")
    ax1.set_title("Tốc độ mã hóa (FPS & Speedup vs Full Search)")
    for i, bar in enumerate(bars1):
        val = bar.get_height()
        speedup = val / base_fps
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.03,
            f"{val:.2f} FPS\n({speedup:.2f}× | {psnr_vals[i]:.2f} dB)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_ylim(0, max(fps_vals) * 1.28)

    # Right: Average search_pts (log scale)
    bars2 = ax2.bar(x, pts_vals, width=0.55, color=colors, edgecolor="#0F172A", lw=0.8)
    ax2.set_yscale("log")
    ax2.set_xticks(x, labels)
    ax2.set_ylabel("Avg search_pts / Macroblock (log scale)")
    ax2.set_title("Số điểm kiểm tra trung bình mỗi MB 16×16")
    for i, bar in enumerate(bars2):
        val = bar.get_height()
        reduction = base_pts / max(val, 1e-9)
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.18,
            f"{val:.1f} pts\n(−{(1.0 - val / base_pts) * 100:.1f}% | {reduction:.1f}× ít hơn)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax2.set_ylim(min(pts_vals) * 0.4, max(pts_vals) * 3.0)

    title = "So sánh 3 thuật toán Motion Estimation (Full / Diamond / 2D-FFT Phase Corr)"
    if subtitle:
        title += f"\n{subtitle}"
    fig.suptitle(title, fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _load_or_measure_me(
    me_json: Path,
    search_range: int,
    max_frames: int,
    qp: int,
) -> tuple[dict[str, dict[str, float]], str]:
    if me_json.exists():
        data = json.loads(me_json.read_text(encoding="utf-8"))
        return data["algorithms"], str(data.get("subtitle", ""))

    # Prefer real foreman CIF (.y4m or .yuv) if present; otherwise generate synthetic 12-frame CIF sequence
    foreman = next(
        (p for p in (_PROJECT_ROOT / "data" / "foreman_cif.y4m", _PROJECT_ROOT / "data" / "foreman_cif.yuv") if p.exists()),
        None,
    )
    if foreman is not None:
        frames, _fps = load_video_frames(foreman, max_frames=max_frames)
        subtitle = f"Foreman CIF ({frames[0].shape[1]}×{frames[0].shape[0]}, {len(frames)} frames, QP={qp}, R={search_range})"
    else:
        frames = generate_synthetic_video(num_frames=max_frames, height=288, width=352)
        subtitle = f"Synthetic CIF ({frames[0].shape[1]}×{frames[0].shape[0]}, {len(frames)} frames, QP={qp}, R={search_range})"

    stats = _measure_me_search_pts(frames, search_range=search_range, use_halfpel=True, qp=qp)
    me_json.parent.mkdir(parents=True, exist_ok=True)
    me_json.write_text(
        json.dumps({"subtitle": subtitle, "qp": qp, "search_range": search_range, "algorithms": stats}, indent=2),
        encoding="utf-8",
    )
    return stats, subtitle


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate Part 1 DSP report figures (R-D, BD-Rate, ME).")
    p.add_argument("--benchmark-json", type=Path, default=DEFAULT_BENCHMARK_JSON)
    p.add_argument("--benchmark-csv", type=Path, default=DEFAULT_BENCHMARK_CSV)
    p.add_argument("--me-json", type=Path, default=DEFAULT_ME_JSON)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--me-frames", type=int, default=12)
    p.add_argument("--me-search-range", type=int, default=16)
    p.add_argument("--me-qp", type=int, default=26)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    _configure_matplotlib()
    args = _build_parser().parse_args(argv)

    sequences = load_benchmark_data(args.benchmark_json, args.benchmark_csv)
    _ensure_bd_fields(sequences)
    fig1 = plot_rd_curves(sequences, args.out_dir / "fig1_rd_curves_hybrid_vs_mjpeg.png")
    fig2 = plot_bd_summary(sequences, args.out_dir / "fig2_bd_rate_psnr_summary.png")

    me_stats, subtitle = _load_or_measure_me(
        args.me_json,
        search_range=args.me_search_range,
        max_frames=args.me_frames,
        qp=args.me_qp,
    )
    fig3 = plot_me_comparison(me_stats, args.out_dir / "fig3_me_speed_and_search_pts.png", subtitle=subtitle)

    print(f"Saved: {fig1}")
    print(f"Saved: {fig2}")
    print(f"Saved: {fig3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
