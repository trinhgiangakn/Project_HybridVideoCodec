"""Sinh 6 biểu đồ độ phân giải cao (300 DPI) cho báo cáo đồ án DSP.

Đọc dữ liệu JSON/CSV xuất từ ``hvc/benchmark.py`` và chạy các phép đo DSP mục tiêu
để lưu 6 ảnh PNG vào thư mục ``report_figures/``:
    - ``fig1_rd_curves_hybrid_vs_mjpeg.png``: Đường cong R-D (PSNR-Y theo kbps) cho từng chuỗi.
    - ``fig2_bd_rate_psnr_summary.png``: Tổng hợp BD-Rate (%) và BD-PSNR (dB) trên các chuỗi.
    - ``fig3_me_speed_and_search_pts.png``: So sánh tốc độ FPS và ``search_pts`` trung bình
      giữa Full Search, Diamond Search và 2D-FFT Phase Correlation.
    - ``fig4_fft_corr_surface.png``: Bề mặt tương quan pha 2D-FFT (bản đồ nhiệt 2D, bề mặt 3D
      và ảnh cắt vùng tìm kiếm kèm chỉ số PSR).
    - ``fig5_cbr_vbv_rate_control.png``: Theo dõi điều khiển tốc độ CBR VBV (bitrate theo khung,
      bitrate trung bình tích lũy, diễn biến QP và mức đầy bộ đệm VBV).
    - ``fig6_dsp_visualizations.png``: Trực quan hóa nội khung DSP (trường vector chuyển động MV,
      bản đồ MBMode và so sánh trước/sau bộ lọc khử khối thích nghi kèm bản đồ sai khác).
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

# Bảo đảm thư mục gốc dự án nằm trong sys.path khi chạy độc lập.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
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
from hvc.types import CodecConfig, MBMode

DEFAULT_BENCHMARK_JSON = _PROJECT_ROOT / "results" / "benchmark_results.json"
DEFAULT_BENCHMARK_CSV = _PROJECT_ROOT / "results" / "benchmark_results.csv"
DEFAULT_ME_JSON = _PROJECT_ROOT / "results" / "me_comparison.json"
DEFAULT_CBR_JSON = _PROJECT_ROOT / "results" / "cbr_vbv_trace.json"
DEFAULT_OUT_DIR = _PROJECT_ROOT / "report_figures"

_PALETTE = {
    "hybrid": "#0284C7",   # Xanh dương đậm (Hybrid .dvid)
    "mjpeg": "#DC2626",    # Đỏ thẫm (MJPEG đối chứng)
    "full": "#64748B",     # Xám đá (Full Search)
    "diamond": "#0284C7",  # Xanh dương (Diamond Search)
    "fft": "#16A34A",      # Xanh lá (2D-FFT Phase Corr)
    "y_bar": "#2563EB",
    "yuv_bar": "#0EA5E9",
    "grid": "#CBD5E1",
}


def _configure_matplotlib() -> None:
    """Cấu hình kiểu chữ, màu sắc, lưới và độ tương phản mặc định cho Matplotlib."""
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
    """Đọc kết quả benchmark theo từng chuỗi từ tệp JSON (ưu tiên) hoặc CSV dự phòng.

    Args:
        json_path: Đường dẫn tới tệp ``benchmark_results.json``.
        csv_path: Đường dẫn tới tệp ``benchmark_results.csv`` dự phòng (có thể là ``None``).

    Returns:
        Danh sách dict chứa thông tin và các điểm đo R-D của từng chuỗi video.

    Raises:
        FileNotFoundError: Nếu không tìm thấy cả tệp JSON lẫn tệp CSV.
    """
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
    """Chuyển chuỗi số thực tùy chọn sang ``float``, trả về ``None`` nếu rỗng.

    Args:
        value: Chuỗi giá trị đọc từ CSV hoặc ``None``.

    Returns:
        Giá trị ``float`` tương ứng, hoặc ``None`` khi chuỗi rỗng/không tồn tại.
    """
    if value is None or value.strip() == "":
        return None
    return float(value)


def _measure_me_search_pts(
    frames: Sequence[np.ndarray],
    search_range: int = 16,
    use_halfpel: bool = True,
    qp: int = 26,
) -> dict[str, dict[str, float]]:
    """Đo FPS mã hóa, PSNR-Y và số điểm tìm kiếm trung bình mỗi MB 16×16 cho 3 thuật toán ME.

    Args:
        frames: Chuỗi khung hình RGB đầu vào.
        search_range: Bán kính tìm kiếm chuyển động (pixel).
        use_halfpel: Có bật tinh chỉnh half-pel hay không.
        qp: Tham số lượng tử hóa cố định khi mã hóa đo lường.

    Returns:
        Dict ánh xạ tên thuật toán (``"full"``, ``"diamond"``, ``"fft"``) sang các chỉ số đo được.
    """
    algos = ("full", "diamond", "fft")
    y_frames = [rgb_to_ycbcr420(f)[0] for f in frames]
    results: dict[str, dict[str, float]] = {}

    # Làm nóng JIT Numba trước khi bấm giờ để tránh nhiễu thời gian biên dịch lần đầu.
    if len(y_frames) >= 2:
        w_planes = build_halfpel_planes(y_frames[0])
        w_blk = y_frames[1][:16, :16]
        full_search_block(w_blk, w_planes, 0, 0, 16, search_range, (0, 0), 1.0, use_halfpel)
        diamond_search_block(w_blk, w_planes, 0, 0, 16, search_range, 0, 0, 1.0, use_halfpel)
        fft_phase_corr_block(w_blk, w_planes, 0, 0, 16, search_range, (0, 0), 1.0, use_halfpel)

    # Thống kê số điểm kiểm tra (search_pts) trung bình trên các cặp khung liên tiếp.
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
    """Tính BD-Rate (%) trên miền PSNR giao nhau bằng nội suy đơn điệu PCHIP.

    Dùng làm phương án bổ sung khi hai đường cong giao nhau theo PSNR nhưng không giao theo bitrate.

    Args:
        rates_ref: Chuỗi bitrate của bộ mã hóa tham chiếu (kbps).
        psnrs_ref: Chuỗi PSNR của bộ mã hóa tham chiếu (dB).
        rates_test: Chuỗi bitrate của bộ mã hóa cần đánh giá (kbps).
        psnrs_test: Chuỗi PSNR của bộ mã hóa cần đánh giá (dB).

    Returns:
        Giá trị BD-Rate (%, âm là tiết kiệm bit), hoặc ``None`` nếu không đủ điểm/không chồng lấn.
    """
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
    """Bổ sung các trường BD-Rate bị thiếu khi tệp JSON trả về ``None`` do lệch dải bitrate.

    Args:
        sequences: Danh sách dict dữ liệu các chuỗi benchmark được cập nhật trực tiếp.
    """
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
    """Vẽ và lưu biểu đồ đường cong Rate--Distortion (PSNR-Y theo bitrate kbps).

    Args:
        sequences: Danh sách dict dữ liệu benchmark của các chuỗi video.
        out_path: Đường dẫn tệp PNG đầu ra.

    Returns:
        Đường dẫn tệp ảnh đã lưu.
    """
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
    """Vẽ biểu đồ cột tổng hợp BD-Rate (%) và BD-PSNR (dB) trên tất cả các chuỗi.

    Args:
        sequences: Danh sách dict dữ liệu benchmark của các chuỗi video.
        out_path: Đường dẫn tệp PNG đầu ra.

    Returns:
        Đường dẫn tệp ảnh đã lưu.
    """
    names = [s["sequence"].capitalize() for s in sequences]
    x = np.arange(len(names))
    w = 0.36

    bd_rate_y = [float(s["bd_rate_y_pct"]) if s.get("bd_rate_y_pct") is not None else 0.0 for s in sequences]
    bd_rate_yuv = [float(s["bd_rate_yuv_pct"]) if s.get("bd_rate_yuv_pct") is not None else 0.0 for s in sequences]
    bd_psnr_y = [float(s["bd_psnr_y_db"]) if s.get("bd_psnr_y_db") is not None else 0.0 for s in sequences]
    bd_psnr_yuv = [float(s["bd_psnr_yuv_db"]) if s.get("bd_psnr_yuv_db") is not None else 0.0 for s in sequences]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    # Trái: BD-Rate (%)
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

    # Phải: BD-PSNR (dB)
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
        max_p = max(max(bd_psnr_y, default=1.0), max(bd_psnr_yuv, default=1.0), 1.0)
        ax2.set_ylim(0, max_p * 1.18)
        ax2.legend(fontsize=8.5, loc="upper left")
        lbl_bbox = dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.82)
        for i, bar in enumerate(p1):
            raw_v = sequences[i].get("bd_psnr_y_db")
            label = f"{float(raw_v):+.2f}" if raw_v is not None else "N/A"
            y_pos = bar.get_height() + 0.16 if raw_v is not None else 0.22
            ax2.text(bar.get_x() + bar.get_width() / 2, y_pos, label, ha="center", va="bottom", fontsize=8, bbox=lbl_bbox)
        for i, bar in enumerate(p2):
            raw_v = sequences[i].get("bd_psnr_yuv_db")
            label = f"{float(raw_v):+.2f}" if raw_v is not None else "N/A"
            y_pos = bar.get_height() + 0.16 if raw_v is not None else 0.22
            ax2.text(bar.get_x() + bar.get_width() / 2, y_pos, label, ha="center", va="bottom", fontsize=8, bbox=lbl_bbox)
    else:
        # Khi không có chồng lấn bitrate, hiển thị PSNR-Y trung bình để dễ đối chiếu.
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
    """Vẽ biểu đồ so sánh FPS mã hóa và số điểm kiểm tra trung bình cho 3 thuật toán ME.

    Args:
        me_stats: Dict số liệu đo được cho ``"full"``, ``"diamond"`` và ``"fft"``.
        out_path: Đường dẫn tệp PNG đầu ra.
        subtitle: Dòng phụ đề mô tả chuỗi dữ liệu và tham số thử nghiệm.

    Returns:
        Đường dẫn tệp ảnh đã lưu.
    """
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

    # Trái: Tốc độ mã hóa (FPS)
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

    # Phải: Số điểm kiểm tra search_pts trung bình (thang log)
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
    """Đọc kết quả so sánh ME đã lưu hoặc chạy đo mới và ghi bộ nhớ đệm JSON.

    Args:
        me_json: Đường dẫn tệp bộ nhớ đệm JSON.
        search_range: Bán kính tìm kiếm chuyển động (pixel).
        max_frames: Số khung hình tối đa dùng để đo.
        qp: Tham số lượng tử hóa cố định khi đo.

    Returns:
        Bộ ``(me_stats, subtitle)`` chứa số liệu đo và dòng mô tả chuỗi thử nghiệm.
    """
    if me_json.exists():
        data = json.loads(me_json.read_text(encoding="utf-8"))
        return data["algorithms"], str(data.get("subtitle", ""))

    # Ưu tiên chuỗi Foreman CIF thật nếu có sẵn; nếu không thì sinh chuỗi CIF tổng hợp.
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


def _load_sample_sequence(max_frames: int = 30) -> tuple[list[np.ndarray], float, str]:
    """Nạp chuỗi Foreman CIF nếu tồn tại, nếu không thì tạo chuỗi CIF tổng hợp.

    Args:
        max_frames: Số khung hình tối đa cần nạp hoặc sinh.

    Returns:
        Bộ ``(frames, fps, label)`` gồm danh sách khung hình RGB, FPS và nhãn hiển thị.
    """
    foreman = next(
        (
            p
            for p in (_PROJECT_ROOT / "data" / "foreman_cif.y4m", _PROJECT_ROOT / "data" / "foreman_cif.yuv")
            if p.exists()
        ),
        None,
    )
    if foreman is not None:
        frames, fps = load_video_frames(foreman, max_frames=max_frames)
        label = f"Foreman CIF ({frames[0].shape[1]}×{frames[0].shape[0]}, {len(frames)} frames)"
        return list(frames), float(fps), label
    frames = generate_synthetic_video(num_frames=max_frames, height=288, width=352)
    label = f"Synthetic CIF ({frames[0].shape[1]}×{frames[0].shape[0]}, {len(frames)} frames)"
    return list(frames), 30.0, label


def plot_fft_corr_surface(
    out_path: Path,
    search_range: int = 16,
    qp: int = 26,
) -> Path:
    """Vẽ bề mặt tương quan pha 2D-FFT gồm bản đồ nhiệt 2D, đồ thị 3D và ảnh cắt vùng tìm kiếm.

    Args:
        out_path: Đường dẫn tệp PNG đầu ra.
        search_range: Bán kính vùng quan tâm (ROI) quanh gốc dịch chuyển.
        qp: Tham số QP dùng để tính hệ số Lagrange cho ước lượng chuyển động.

    Returns:
        Đường dẫn tệp ảnh đã lưu.
    """
    frames, _fps, seq_label = _load_sample_sequence(max_frames=12)
    ref_y = rgb_to_ycbcr420(frames[4])[0]
    cur_y = rgb_to_ycbcr420(frames[6])[0]
    planes = build_halfpel_planes(ref_y)

    # Chọn một macroblock 16×16 giàu chi tiết và có chuyển động rõ rệt bên trong khung hình.
    h, w = cur_y.shape
    lam = float(np.sqrt(0.85 * (2.0 ** ((qp - 12) / 3.0))))
    best_score = -1.0
    best_pos = (h // 2 - 16, w // 2 - 16)
    best_tuple: tuple[np.int16, np.int16, int, int, np.ndarray] | None = None

    for r in range(32, h - 32, 16):
        for c in range(32, w - 32, 16):
            blk = cur_y[r : r + 16, c : c + 16]
            if float(np.std(blk)) < 20.0:
                continue
            mv_x, mv_y, sad, pts, surf = fft_phase_corr_block(
                blk, planes, r, c, 16, search_range, (0, 0), lam, True, return_surface=True
            )
            mag = np.hypot(float(mv_x) / 2.0, float(mv_y) / 2.0)
            if 1.0 <= mag <= search_range - 1:
                peak = float(np.max(surf))
                score = peak * (1.0 + 0.1 * mag)
                if score > best_score:
                    best_score = score
                    best_pos = (r, c)
                    best_tuple = (mv_x, mv_y, sad, pts, surf)

    if best_tuple is None:
        r, c = best_pos
        best_tuple = fft_phase_corr_block(
            cur_y[r : r + 16, c : c + 16],
            planes,
            r,
            c,
            16,
            search_range,
            (0, 0),
            lam,
            True,
            return_surface=True,
        )

    r, c = best_pos
    mv_x, mv_y, sad, search_pts, corr_surface = best_tuple
    win_size = corr_surface.shape[0]
    cy = win_size // 2
    cx = win_size // 2

    # Tính tỷ số đỉnh trên búp phụ (PSR) trong vùng ROI hợp lệ.
    roi = corr_surface[cy - search_range : cy + search_range + 1, cx - search_range : cx + search_range + 1]
    peak_val = float(np.max(roi))
    flat_idx = int(np.argmax(roi))
    rel_y, rel_x = divmod(flat_idx, roi.shape[1])
    py = cy - search_range + rel_y
    px = cx - search_range + rel_x
    est_dx = -(px - cx)
    est_dy = -(py - cy)

    mask = np.ones_like(roi, dtype=bool)
    mask[max(0, rel_y - 2) : rel_y + 3, max(0, rel_x - 2) : rel_x + 3] = False
    sidelobe = roi[mask]
    psr = (peak_val - float(np.mean(sidelobe))) / max(float(np.std(sidelobe)), 1e-9)

    fig = plt.figure(figsize=(14.4, 4.9))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.25, 0.95], wspace=0.28)

    # Hình 1: Bản đồ nhiệt bề mặt tương quan 2D theo tọa độ dịch chuyển (dx, dy).
    ax1 = fig.add_subplot(gs[0, 0])
    # Đảo trục để trục ngang là dx = -(x - cx) và trục dọc là dy = -(y - cy).
    disp_surf = np.flip(corr_surface)
    extent = [-cx - 0.5, cx + 0.5, cy + 0.5, -cy - 0.5]
    im = ax1.imshow(disp_surf, cmap="inferno", extent=extent, aspect="equal")
    roi_rect = Rectangle(
        (-search_range - 0.5, -search_range - 0.5),
        2 * search_range + 1,
        2 * search_range + 1,
        fill=False,
        edgecolor="#38BDF8",
        linestyle="--",
        linewidth=1.5,
        label=f"ROI [−{search_range}, +{search_range}]",
    )
    ax1.add_patch(roi_rect)
    ax1.axhline(0, color="white", lw=0.6, alpha=0.55, linestyle=":")
    ax1.axvline(0, color="white", lw=0.6, alpha=0.55, linestyle=":")
    ax1.scatter([est_dx], [est_dy], s=110, facecolors="none", edgecolors="#22C55E", lw=2.0, zorder=5)
    ax1.annotate(
        f"Peak ({est_dx:+d}, {est_dy:+d}) px\nR={peak_val:.3f} | PSR={psr:.1f}",
        xy=(est_dx, est_dy),
        xytext=(est_dx + (4 if est_dx < 4 else -19), est_dy + (6 if est_dy < 4 else -9)),
        color="white",
        fontsize=7.8,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#0F172A", alpha=0.78, edgecolor="#22C55E"),
        arrowprops=dict(arrowstyle="->", color="#22C55E", lw=1.2),
    )
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("Phase Correlation R(dx, dy)", fontsize=8.5)
    ax1.set_title("Bề mặt tương quan pha 2D")
    ax1.set_xlabel("Dịch chuyển ngang dx (pixel)")
    ax1.set_ylabel("Dịch chuyển dọc dy (pixel)")
    ax1.legend(loc="lower right", fontsize=7.5, framealpha=0.85)

    # Hình 2: Bề mặt 3D bên trong vùng tìm kiếm ROI.
    ax2 = fig.add_subplot(gs[0, 1], projection="3d")
    dx_vals = np.arange(-search_range, search_range + 1)
    dy_vals = np.arange(-search_range, search_range + 1)
    XX, YY = np.meshgrid(dx_vals, dy_vals)
    ZZ = np.flip(roi)
    surf_plot = ax2.plot_surface(XX, YY, ZZ, cmap="viridis", linewidth=0.15, antialiased=True, alpha=0.93)
    ax2.scatter([est_dx], [est_dy], [peak_val], color="#EF4444", s=45, zorder=10, label="Đỉnh tương quan")
    ax2.set_title("Biểu diễn 3D đỉnh xung Dirac (IFFT2)")
    ax2.set_xlabel("dx (px)", labelpad=6, fontsize=8.5)
    ax2.set_ylabel("dy (px)", labelpad=6, fontsize=8.5)
    ax2.set_zlabel("R(dx, dy)", labelpad=5, fontsize=8.5)
    ax2.tick_params(labelsize=7.5)
    ax2.view_init(elev=28, azim=-48)
    fig.colorbar(surf_plot, ax=ax2, fraction=0.032, pad=0.14, shrink=0.66)

    # Hình 3: Vùng tìm kiếm trên khung tham chiếu cùng khung gốc và mũi tên MV.
    ax3 = fig.add_subplot(gs[0, 2])
    pad = search_range
    rows = np.clip(np.arange(r - pad, r + 16 + pad), 0, h - 1)
    cols = np.clip(np.arange(c - pad, c + 16 + pad), 0, w - 1)
    ref_crop = ref_y[np.ix_(rows, cols)]
    ax3.imshow(ref_crop, cmap="gray", vmin=0, vmax=255)
    ax3.add_patch(
        Rectangle((pad - 0.5, pad - 0.5), 16, 16, fill=False, edgecolor="#F59E0B", lw=1.8, label="Vị trí gốc (cur)")
    )
    mv_x_px = float(mv_x) / 2.0
    mv_y_px = float(mv_y) / 2.0
    ax3.add_patch(
        Rectangle(
            (pad + mv_x_px - 0.5, pad + mv_y_px - 0.5),
            16,
            16,
            fill=False,
            edgecolor="#22C55E",
            lw=1.8,
            linestyle="--",
            label="Khối khớp (ref)",
        )
    )
    ax3.annotate(
        "",
        xy=(pad + 8 + mv_x_px, pad + 8 + mv_y_px),
        xytext=(pad + 8, pad + 8),
        arrowprops=dict(arrowstyle="->", color="#EF4444", lw=2.2),
    )
    ax3.set_title("Vector chuyển động tìm được")
    ax3.set_xlabel(
        f"MV tinh chỉnh = ({mv_x_px:+.1f}, {mv_y_px:+.1f}) px\n"
        f"SAD={sad} | search_pts={search_pts}",
        fontsize=8.5,
    )
    ax3.set_xticks([])
    ax3.set_yticks([])
    ax3.legend(loc="lower center", fontsize=7.5, framealpha=0.88)

    fig.suptitle(
        f"Bề mặt tương quan pha 2D-FFT (Hann + Cross-Power Spectrum) — {seq_label}, MB tại (r={r}, c={c})",
        fontsize=12.4,
        fontweight="bold",
    )
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.055, right=0.965)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _load_or_run_cbr_trace(
    cbr_json: Path,
    target_bitrate_kbps: float = 400.0,
    max_frames: int = 30,
    gop_size: int = 15,
    initial_qp: int = 26,
) -> dict[str, Any]:
    """Đọc lịch sử điều khiển tốc độ CBR VBV đã lưu hoặc chạy mã hóa mới và ghi JSON.

    Args:
        cbr_json: Đường dẫn tệp JSON bộ nhớ đệm vết CBR.
        target_bitrate_kbps: Bitrate mục tiêu (kbps).
        max_frames: Số khung hình tối đa dùng để chạy thử.
        gop_size: Kích thước chu kỳ GOP.
        initial_qp: Giá trị QP khởi tạo.

    Returns:
        Dict chứa thông số cấu hình và danh sách thống kê theo từng khung hình.
    """
    if cbr_json.exists():
        return json.loads(cbr_json.read_text(encoding="utf-8"))

    frames, fps, seq_label = _load_sample_sequence(max_frames=max_frames)
    cfg = CodecConfig(
        gop_size=gop_size,
        qp=initial_qp,
        rate_control="cbr",
        target_bitrate_kbps=target_bitrate_kbps,
        fps=fps,
        me_algo="diamond",
        search_range=16,
        use_halfpel=True,
        use_deblocking=True,
        use_scene_detect=True,
        enable_subblock_8x8=True,
    )
    enc = HybridVideoEncoder(cfg)
    data, infos = enc.encode(frames)

    avg_frame_bits = (target_bitrate_kbps * 1000.0) / fps
    vbv_kbits = 0.0
    records: list[dict[str, Any]] = []
    cum_bits = 0.0
    for idx, info in enumerate(infos):
        bits = float(info.bytes_used * 8)
        cum_bits += bits
        vbv_kbits += (bits - avg_frame_bits) / 1000.0
        inst_kbps = (bits * fps) / 1000.0
        cum_kbps = (cum_bits / ((idx + 1) / fps)) / 1000.0
        records.append(
            {
                "frame_idx": int(info.frame_idx),
                "frame_type": str(info.frame_type),
                "qp_used": int(info.qp_used),
                "bytes_used": int(info.bytes_used),
                "inst_bitrate_kbps": inst_kbps,
                "cum_bitrate_kbps": cum_kbps,
                "vbv_kbits": vbv_kbits,
                "psnr_y": float(info.psnr_y),
            }
        )

    final_kbps = (len(data) * 8.0 * fps / len(frames)) / 1000.0
    payload = {
        "sequence": seq_label,
        "target_bitrate_kbps": target_bitrate_kbps,
        "actual_bitrate_kbps": final_kbps,
        "fps": fps,
        "gop_size": gop_size,
        "initial_qp": initial_qp,
        "frames": records,
    }
    cbr_json.parent.mkdir(parents=True, exist_ok=True)
    cbr_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def plot_cbr_vbv_rate_control(
    trace: dict[str, Any],
    out_path: Path,
) -> Path:
    """Vẽ biểu đồ bám bitrate CBR, diễn biến QP và mức đầy bộ đệm ảo VBV.

    Args:
        trace: Dict dữ liệu vết mã hóa CBR trả về từ ``_load_or_run_cbr_trace``.
        out_path: Đường dẫn tệp PNG đầu ra.

    Returns:
        Đường dẫn tệp ảnh đã lưu.
    """
    recs = trace["frames"]
    fidx = np.array([r["frame_idx"] for r in recs])
    ftypes = [r["frame_type"] for r in recs]
    inst_kbps = np.array([r["inst_bitrate_kbps"] for r in recs])
    cum_kbps = np.array([r["cum_bitrate_kbps"] for r in recs])
    qps = np.array([r["qp_used"] for r in recs])
    vbv_kb = np.array([r["vbv_kbits"] for r in recs])
    target = float(trace["target_bitrate_kbps"])
    actual = float(trace["actual_bitrate_kbps"])
    err_pct = (actual - target) / max(target, 1e-9) * 100.0
    i_mask = np.array([t == "I" for t in ftypes])

    fig = plt.figure(figsize=(12.6, 6.8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.26)

    # Hàng trên (trải cả 2 cột): Bám bitrate tức thời và tích lũy.
    ax1 = fig.add_subplot(gs[0, :])
    bar_colors = ["#F97316" if t == "I" else "#38BDF8" for t in ftypes]
    ax1.bar(fidx, inst_kbps, width=0.68, color=bar_colors, alpha=0.65, edgecolor="#0F172A", lw=0.45)
    ax1.plot(fidx, cum_kbps, "-o", color="#0369A1", lw=2.2, ms=4.5, label=f"Bitrate TB tích lũy (tệp: {actual:.1f} kbps)")
    ax1.axhline(target, color="#DC2626", linestyle="--", lw=1.8, label=f"Target CBR ({target:.0f} kbps)")
    legend_handles = [
        Patch(facecolor="#F97316", alpha=0.75, edgecolor="#0F172A", lw=0.45, label="I-frame (kbps tức thời)"),
        Patch(facecolor="#38BDF8", alpha=0.75, edgecolor="#0F172A", lw=0.45, label="P-frame (kbps tức thời)"),
    ]
    h_lines, l_lines = ax1.get_legend_handles_labels()
    ax1.legend(handles=legend_handles + h_lines, loc="upper right", fontsize=8.3, ncol=2)
    ax1.set_title(
        f"Bám Bitrate CBR (Sai số bitrate toàn tệp: {err_pct:+.2f}% | GOP={trace['gop_size']})"
    )
    ax1.set_xlabel("Chỉ số frame (t)")
    ax1.set_ylabel("Bitrate (kbps)")
    ax1.set_xticks(fidx[:: max(1, len(fidx) // 15)])

    # Dưới trái: Diễn biến tham số lượng tử hóa QP.
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.plot(fidx, qps, "-s", color="#7C3AED", lw=2.0, ms=4.5, label="QP sử dụng")
    ax2.scatter(fidx[i_mask], qps[i_mask], color="#F97316", s=62, zorder=5, edgecolor="#0F172A", lw=0.6, label="I-frame")
    ax2.axhline(trace["initial_qp"], color="#94A3B8", linestyle=":", lw=1.3, label=f"QP khởi tạo ({trace['initial_qp']})")
    ax2.set_title("Diễn biến tham số lượng tử hóa QP")
    ax2.set_xlabel("Chỉ số frame (t)")
    ax2.set_ylabel("QP")
    ax2.set_ylim(max(0, int(qps.min()) - 4), min(51, int(qps.max()) + 4))
    ax2.legend(loc="best", fontsize=8.2)

    # Dưới phải: Mức đầy bộ đệm ảo VBV.
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.fill_between(fidx, 0.0, vbv_kb, where=(vbv_kb >= 0), color="#FCA5A5", alpha=0.55, interpolate=True, label="Vượt ngân sách (d_t > 0)")
    ax3.fill_between(fidx, 0.0, vbv_kb, where=(vbv_kb < 0), color="#86EFAC", alpha=0.55, interpolate=True, label="Dư ngân sách (d_t < 0)")
    ax3.plot(fidx, vbv_kb, "-o", color="#0F172A", lw=1.8, ms=3.8)
    ax3.axhline(0.0, color="#334155", lw=1.0, linestyle="--")
    ax3.set_title(r"Mức đầy bộ đệm ảo VBV ($d_t = d_{t-1} + R_{t-1} - \bar{R}$)")
    ax3.set_xlabel("Chỉ số frame (t)")
    ax3.set_ylabel("Độ lệch bộ đệm (kbits)")
    ax3.legend(loc="best", fontsize=8.0)

    fig.suptitle(
        f"Điều khiển tốc độ vòng kín CBR VBV & mô hình R-Q — {trace['sequence']}",
        fontsize=13.0,
        fontweight="bold",
    )
    fig.subplots_adjust(top=0.90, bottom=0.09, left=0.07, right=0.97)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def plot_dsp_visualizations(
    out_path: Path,
    qp: int = 32,
    frame_idx: int = 5,
) -> Path:
    """Vẽ các khung trực quan hóa DSP gồm trường MV, bản đồ MBMode và lọc khử khối trước/sau.

    Args:
        out_path: Đường dẫn tệp PNG đầu ra.
        qp: Tham số QP dùng khi mã hóa khung minh họa.
        frame_idx: Chỉ số khung hình cần trích xuất để trực quan hóa.

    Returns:
        Đường dẫn tệp ảnh đã lưu.
    """
    frames, fps, seq_label = _load_sample_sequence(max_frames=max(frame_idx + 2, 8))
    cfg = CodecConfig(
        gop_size=15,
        qp=qp,
        rate_control="cqp",
        fps=fps,
        me_algo="diamond",
        search_range=16,
        use_halfpel=True,
        use_deblocking=True,
        use_scene_detect=True,
        enable_subblock_8x8=True,
    )
    enc = HybridVideoEncoder(cfg)
    _data, infos = enc.encode(frames[: frame_idx + 1])
    info = infos[frame_idx]
    orig_y = rgb_to_ycbcr420(frames[frame_idx])[0]

    h, w = info.pre_dbf_y.shape
    mb_rows, mb_cols = info.mb_modes.shape
    psnr_pre = float(compute_psnr(orig_y, info.pre_dbf_y))
    psnr_post = float(compute_psnr(orig_y, info.post_dbf_y))
    delta_psnr = psnr_post - psnr_pre

    fig = plt.figure(figsize=(14.4, 8.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 0.95], hspace=0.28, wspace=0.18)

    # Hàng trên: Tách thành 2 khung con để căn đều tỷ lệ hiển thị.
    gs_top = gs[0, :].subgridspec(1, 2, wspace=0.14)

    # Khung 1: Trường vector chuyển động (Quiver MV).
    ax_mv = fig.add_subplot(gs_top[0, 0])
    ax_mv.imshow(info.post_dbf_y, cmap="gray", vmin=0, vmax=255, alpha=0.82)
    xs, ys, us, vs, mags = [], [], [], [], []
    for mr in range(mb_rows):
        for mc in range(mb_cols):
            mode = MBMode(int(info.mb_modes[mr, mc]))
            if mode in (MBMode.I_16x16, MBMode.I_8x8, MBMode.P_INTRA):
                continue
            if mode == MBMode.P_8x8:
                for sub_idx, (sr, sc) in enumerate(((0, 0), (0, 8), (8, 0), (8, 8))):
                    mvx = float(info.mv_field[mr, mc, sub_idx, 0]) / 2.0
                    mvy = float(info.mv_field[mr, mc, sub_idx, 1]) / 2.0
                    xs.append(mc * 16 + sc + 4)
                    ys.append(mr * 16 + sr + 4)
                    us.append(mvx)
                    vs.append(mvy)
                    mags.append(np.hypot(mvx, mvy))
            else:
                mvx = float(info.mv_field[mr, mc, 0, 0]) / 2.0
                mvy = float(info.mv_field[mr, mc, 0, 1]) / 2.0
                if mvx != 0.0 or mvy != 0.0:
                    xs.append(mc * 16 + 8)
                    ys.append(mr * 16 + 8)
                    us.append(mvx)
                    vs.append(mvy)
                    mags.append(np.hypot(mvx, mvy))
    if xs:
        q = ax_mv.quiver(
            xs,
            ys,
            us,
            vs,
            mags,
            cmap="plasma",
            angles="xy",
            scale_units="xy",
            scale=0.65,
            width=0.0045,
            headwidth=3.6,
            headlength=4.0,
        )
        cbar_mv = fig.colorbar(q, ax=ax_mv, fraction=0.036, pad=0.025)
        cbar_mv.set_label("|MV| (pixel)", fontsize=8.5)
    ax_mv.set_title(f"Trường Vector Chuyển Động (Quiver MV — {info.frame_type}-frame #{frame_idx}, QP={qp})")
    ax_mv.set_xticks([])
    ax_mv.set_yticks([])

    # Khung 2: Bản đồ phân vùng chế độ Macroblock (MBMode).
    ax_mode = fig.add_subplot(gs_top[0, 1])
    group_map = np.zeros((mb_rows, mb_cols), dtype=np.int32)
    counts = [0, 0, 0, 0]  # SKIP, P_16x16, P_8x8, Intra
    for mr in range(mb_rows):
        for mc in range(mb_cols):
            m = MBMode(int(info.mb_modes[mr, mc]))
            if m == MBMode.P_SKIP:
                g = 0
            elif m == MBMode.P_16x16:
                g = 1
            elif m == MBMode.P_8x8:
                g = 2
            else:
                g = 3
            group_map[mr, mc] = g
            counts[g] += 1

    mode_colors = ["#C9C9C9", "#257DE0", "#00B894", "#F47230"]
    mode_labels = ["P_SKIP", "P_16×16", "P_8×8", "Intra"]
    total_mbs = max(mb_rows * mb_cols, 1)
    ax_mode.imshow(info.post_dbf_y, cmap="gray", vmin=0, vmax=255)
    ax_mode.imshow(
        group_map,
        cmap=ListedColormap(mode_colors),
        vmin=0,
        vmax=3,
        alpha=0.55,
        extent=(-0.5, w - 0.5, h - 0.5, -0.5),
        interpolation="nearest",
    )
    for r_line in range(0, h + 1, 16):
        ax_mode.axhline(r_line - 0.5, color="#0F172A", lw=0.35, alpha=0.4)
    for c_line in range(0, w + 1, 16):
        ax_mode.axvline(c_line - 0.5, color="#0F172A", lw=0.35, alpha=0.4)
    patches = [
        Patch(facecolor=mode_colors[i], edgecolor="#0F172A", lw=0.6, label=f"{mode_labels[i]}: {counts[i] / total_mbs * 100:.1f}%")
        for i in range(4)
    ]
    ax_mode.legend(handles=patches, loc="lower center", bbox_to_anchor=(0.5, -0.11), ncol=4, fontsize=8.0, frameon=True)
    ax_mode.set_title(f"Bản đồ phân vùng MBMode (RDO — {mb_rows}×{mb_cols} MBs)")
    ax_mode.set_xticks([])
    ax_mode.set_yticks([])

    # Hàng dưới: Ảnh cắt phóng to trước/sau Deblocking và bản đồ nhiệt sai khác |Post - Pre|.
    diff_full = np.abs(info.post_dbf_y.astype(np.float64) - info.pre_dbf_y.astype(np.float64))
    crop_size = 96
    best_y0, best_x0, best_energy = h // 2 - crop_size // 2, w // 2 - crop_size // 2, -1.0
    for y0 in range(0, h - crop_size + 1, 16):
        for x0 in range(0, w - crop_size + 1, 16):
            e = float(np.mean(diff_full[y0 : y0 + crop_size, x0 : x0 + crop_size]))
            if e > best_energy:
                best_energy = e
                best_y0, best_x0 = y0, x0

    pre_crop = info.pre_dbf_y[best_y0 : best_y0 + crop_size, best_x0 : best_x0 + crop_size]
    post_crop = info.post_dbf_y[best_y0 : best_y0 + crop_size, best_x0 : best_x0 + crop_size]
    diff_crop = diff_full[best_y0 : best_y0 + crop_size, best_x0 : best_x0 + crop_size]

    # Đánh dấu vùng phóng to trực tiếp trên khung trường vector MV.
    ax_mv.add_patch(
        Rectangle((best_x0 - 0.5, best_y0 - 0.5), crop_size, crop_size, fill=False, edgecolor="#22C55E", lw=1.8, linestyle="--")
    )

    ax_pre = fig.add_subplot(gs[1, 0])
    ax_pre.imshow(pre_crop, cmap="gray", vmin=0, vmax=255)
    ax_pre.set_title(f"Trước Deblocking (vùng phóng {crop_size}×{crop_size})\nPSNR-Y toàn khung: {psnr_pre:.2f} dB")
    ax_pre.set_xticks([])
    ax_pre.set_yticks([])

    ax_post = fig.add_subplot(gs[1, 1])
    ax_post.imshow(post_crop, cmap="gray", vmin=0, vmax=255)
    ax_post.set_title(
        f"Sau Deblocking In-loop (H.264 α/β/tC0)\nPSNR-Y toàn khung: {psnr_post:.2f} dB ({delta_psnr:+.2f} dB)"
    )
    ax_post.set_xticks([])
    ax_post.set_yticks([])

    ax_diff = fig.add_subplot(gs[1, 2])
    vmax_d = max(float(np.percentile(diff_crop, 99.5)), 2.0)
    im_d = ax_diff.imshow(diff_crop, cmap="hot", vmin=0, vmax=vmax_d)
    cbar_d = fig.colorbar(im_d, ax=ax_diff, fraction=0.046, pad=0.04)
    cbar_d.set_label("|Post − Pre| (mức xám)", fontsize=8.3)
    ax_diff.set_title(f"Bản đồ sai khác biên lọc |Post − Pre|\nMAE vùng phóng: {best_energy:.2f} | Max: {diff_crop.max():.0f}")
    ax_diff.set_xticks([])
    ax_diff.set_yticks([])

    fig.suptitle(
        f"Trực quan hóa DSP nội khung: Quiver MV, MBMode & In-loop Deblocking — {seq_label}",
        fontsize=13.0,
        fontweight="bold",
    )
    fig.subplots_adjust(top=0.91, bottom=0.06, left=0.04, right=0.96)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    return out_path


def _build_parser() -> argparse.ArgumentParser:
    """Khởi tạo bộ phân tích tham số dòng lệnh cho kịch bản sinh biểu đồ.

    Returns:
        Đối tượng ``ArgumentParser`` đã khai báo đầy đủ tùy chọn.
    """
    p = argparse.ArgumentParser(description="Generate all 6 DSP report figures (R-D, BD-Rate, ME, FFT, CBR, DSP).")
    p.add_argument("--benchmark-json", type=Path, default=DEFAULT_BENCHMARK_JSON)
    p.add_argument("--benchmark-csv", type=Path, default=DEFAULT_BENCHMARK_CSV)
    p.add_argument("--me-json", type=Path, default=DEFAULT_ME_JSON)
    p.add_argument("--cbr-json", type=Path, default=DEFAULT_CBR_JSON)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--me-frames", type=int, default=12)
    p.add_argument("--me-search-range", type=int, default=16)
    p.add_argument("--me-qp", type=int, default=26)
    p.add_argument("--cbr-frames", type=int, default=30)
    p.add_argument("--cbr-target-kbps", type=float, default=400.0)
    p.add_argument("--dsp-qp", type=int, default=32)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Điểm vào dòng lệnh sinh toàn bộ 6 biểu đồ PNG cho báo cáo.

    Args:
        argv: Danh sách đối số dòng lệnh tùy chọn (mặc định đọc ``sys.argv``).

    Returns:
        Mã thoát tiến trình (``0`` khi thành công).
    """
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

    fig4 = plot_fft_corr_surface(
        args.out_dir / "fig4_fft_corr_surface.png",
        search_range=args.me_search_range,
        qp=args.me_qp,
    )

    cbr_trace = _load_or_run_cbr_trace(
        args.cbr_json,
        target_bitrate_kbps=args.cbr_target_kbps,
        max_frames=args.cbr_frames,
        gop_size=15,
        initial_qp=args.me_qp,
    )
    fig5 = plot_cbr_vbv_rate_control(cbr_trace, args.out_dir / "fig5_cbr_vbv_rate_control.png")

    fig6 = plot_dsp_visualizations(
        args.out_dir / "fig6_dsp_visualizations.png",
        qp=args.dsp_qp,
        frame_idx=5,
    )

    for fig_path in (fig1, fig2, fig3, fig4, fig5, fig6):
        print(f"Saved: {fig_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
