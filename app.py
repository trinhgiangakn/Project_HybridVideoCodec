"""Hybrid Video DSP Studio — giao diện Streamlit 3 tab hiện đại cho bộ mã hóa H.264-lite.

Chạy từ thư mục ``Project_HybridVideoCodec/``:
    python -m streamlit run app.py

Ba tab chức năng chính:
  - Tab 1 · Codec Studio & Playback: chọn nguồn, cấu hình DSP, mã hóa/giải mã, tải ``.dvid``,
    phát song song 3 luồng video và soi ảnh tĩnh từng khung hình.
  - Tab 2 · Frame-by-Frame DSP Inspector: trường MV, bản đồ chế độ MB, khung dự đoán/phần dư
    và phóng to so sánh trước/sau In-loop Adaptive Deblocking Filter.
  - Tab 3 · Rate–Distortion & Ablation Lab: bit từng khung hình, đường cong R–D đối chứng
    MJPEG, chỉ số Bjøntegaard, bảng ablation và báo cáo tổng hợp ``results/benchmark_results.json``.
"""

from __future__ import annotations

import glob
import io
import json
import os
import tempfile
import time
from dataclasses import replace
from typing import Any, Callable, Optional, Sequence, cast

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

from hvc.codec import DEPS, HybridVideoDecoder, HybridVideoEncoder  # noqa: E402
from hvc.data_utils import load_video_frames  # noqa: E402
from hvc.metrics import compute_bd_rate, compute_bd_rate_and_bd_psnr  # noqa: E402
from hvc.mjpeg_baseline import encode_mjpeg  # noqa: E402
from hvc.types import CodecConfig, FrameDebugInfo, MBMode, MEAlgorithm, RateControlMode  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
BENCHMARK_RESULTS_JSON = os.path.join(ROOT, "results", "benchmark_results.json")
BENCHMARK_JSON = os.path.join(ROOT, "results", "benchmark.json")
SYNTH = "__synthetic__"

# Bảng màu đồng bộ toàn bộ giao diện và biểu đồ Matplotlib (tách biệt rõ cho người mù màu).
C_HYB = "#2563EB"
C_MJPEG = "#EA580C"
C_AQUA = "#0D9488"
C_OK = "#16A34A"
C_INK = "#0F172A"
C_INK2 = "#475569"
C_GRID = "#E2E8F0"
C_SKIP = "#CBD5E1"
MODE_GROUPS = [
    ("SKIP", C_SKIP),
    ("Inter 16×16", C_HYB),
    ("Inter 8×8", C_AQUA),
    ("Intra", C_MJPEG),
]
MODE_TO_GROUP = {
    MBMode.P_SKIP: 0,
    MBMode.P_16x16: 1,
    MBMode.P_8x8: 2,
    MBMode.I_16x16: 3,
    MBMode.I_8x8: 3,
    MBMode.P_INTRA: 3,
}
DIVERGING = LinearSegmentedColormap.from_list(
    "res", ["#1D4ED8", "#93C5FD", "#F1F5F9", "#FCA5A5", "#DC2626"]
)

_ME_LABELS = {
    "diamond": "Diamond Search (LDSP+SDSP)",
    "full": "Full Search (Vét cạn)",
    "fft": "2D-FFT Phase Correlation",
}
_RC_LABELS = {
    "cqp": "CQP (QP cố định)",
    "cbr": "CBR (VBV / Bitrate mục tiêu)",
}
_PROFILE_LABELS = {
    "optimized": "Tối ưu (bảng Huffman gọn)",
    "plan": "Chuẩn kế hoạch (bảng đầy đủ)",
}


# =============================================================================
# Tiện ích giao diện (CSS & thành phần HTML)
# =============================================================================
def _inject_custom_css() -> None:
    """Tiêm CSS tùy biến giúp giao diện sáng thoáng, thẻ bo góc và thanh tab nổi bật."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }
        /* Card container (st.container(border=True)) */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0 !important;
            border-radius: 14px !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05), 0 1px 2px rgba(15, 23, 42, 0.03);
            padding: 0.9rem 1.05rem;
        }
        /* Hero Banner */
        .hvc-hero {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 58%, #2563EB 100%);
            border-radius: 16px;
            padding: 1.35rem 1.65rem 1.2rem 1.65rem;
            color: #FFFFFF;
            box-shadow: 0 10px 24px -12px rgba(30, 58, 138, 0.45);
            margin-bottom: 0.85rem;
        }
        .hvc-hero-eyebrow {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #BFDBFE;
            margin-bottom: 0.35rem;
        }
        .hvc-hero-title {
            font-size: 1.78rem;
            font-weight: 800;
            line-height: 1.2;
            margin: 0 0 0.35rem 0;
            color: #FFFFFF;
        }
        .hvc-hero-sub {
            font-size: 0.94rem;
            color: #DBEAFE;
            margin: 0 0 0.85rem 0;
            line-height: 1.45;
        }
        .hvc-pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.42rem;
        }
        .hvc-pill {
            background: rgba(255, 255, 255, 0.14);
            border: 1px solid rgba(255, 255, 255, 0.24);
            color: #F8FAFC;
            border-radius: 999px;
            padding: 0.2rem 0.68rem;
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.01em;
        }
        /* Active context bar */
        .hvc-ctx-bar {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.45rem;
            background: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-radius: 10px;
            padding: 0.48rem 0.85rem;
            margin-bottom: 0.85rem;
            font-size: 0.82rem;
            color: #1E3A8A;
        }
        .hvc-ctx-tag {
            background: #FFFFFF;
            border: 1px solid #DBEAFE;
            border-radius: 999px;
            padding: 0.14rem 0.56rem;
            font-weight: 600;
            color: #0F172A;
        }
        /* Pill Tabs */
        button[data-baseweb="tab"] {
            border-radius: 999px !important;
            padding: 0.46rem 1.05rem !important;
            margin-right: 0.4rem !important;
            background: #E2E8F0 !important;
            color: #334155 !important;
            font-weight: 600 !important;
            font-size: 0.9rem !important;
            border: 1px solid transparent !important;
            transition: all 0.15s ease;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            background: #2563EB !important;
            color: #FFFFFF !important;
            box-shadow: 0 4px 10px -4px rgba(37, 99, 235, 0.55);
        }
        div[data-baseweb="tab-highlight"] {
            display: none !important;
        }
        div[data-baseweb="tab-list"] {
            border-bottom: none !important;
            gap: 0.15rem;
            margin-bottom: 0.85rem;
        }
        /* Section headers inside cards */
        .hvc-card-title {
            font-size: 0.98rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0 0 0.55rem 0;
            display: flex;
            align-items: center;
            gap: 0.4rem;
        }
        .hvc-card-desc {
            font-size: 0.82rem;
            color: #64748B;
            margin: -0.35rem 0 0.65rem 0;
        }
        /* Badges */
        .hvc-badge {
            display: inline-block;
            border-radius: 999px;
            padding: 0.18rem 0.62rem;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.03em;
            vertical-align: middle;
        }
        .hvc-badge-ok { background: #DCFCE7; color: #166534; border: 1px solid #BBF7D0; }
        .hvc-badge-err { background: #FEE2E2; color: #991B1B; border: 1px solid #FECACA; }
        .hvc-badge-i { background: #FFEDD5; color: #9A3412; border: 1px solid #FED7AA; }
        .hvc-badge-p { background: #DBEAFE; color: #1E40AF; border: 1px solid #BFDBFE; }
        .hvc-badge-gray { background: #F1F5F9; color: #334155; border: 1px solid #CBD5E1; }
        /* Status banner */
        .hvc-banner-ok {
            background: #F0FDF4;
            border: 1px solid #86EFAC;
            border-left: 4px solid #16A34A;
            border-radius: 10px;
            padding: 0.68rem 0.95rem;
            color: #14532D;
            font-size: 0.9rem;
            font-weight: 600;
        }
        .hvc-banner-err {
            background: #FEF2F2;
            border: 1px solid #FCA5A5;
            border-left: 4px solid #DC2626;
            border-radius: 10px;
            padding: 0.68rem 0.95rem;
            color: #7F1D1D;
            font-size: 0.9rem;
            font-weight: 600;
        }
        /* Stream summary strip below video */
        .hvc-vid-meta {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.35rem;
            margin-top: 0.55rem;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.52rem 0.7rem;
            font-size: 0.8rem;
            color: #334155;
        }
        .hvc-vid-meta b { color: #0F172A; }
        /* Metrics polish */
        div[data-testid="stMetricValue"] {
            font-size: 1.5rem !important;
            font-weight: 800 !important;
            color: #0F172A !important;
        }
        div[data-testid="stMetricLabel"] p {
            font-size: 0.8rem !important;
            font-weight: 600 !important;
            color: #475569 !important;
        }
        /* Primary action button */
        button[kind="primary"] {
            border-radius: 10px !important;
            font-weight: 700 !important;
            padding-top: 0.55rem !important;
            padding-bottom: 0.55rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_hero() -> None:
    """Hiển thị Hero Banner giới thiệu kiến trúc DSP ở đầu trang."""
    pills = [
        "BT.601 YCbCr 4:2:0",
        "Causal Intra",
        "Integer 4×4 DCT",
        "6-tap FIR Half-pel",
        "In-loop Deblocking",
        "Zero-Drift .dvid",
    ]
    pill_html = "".join(f'<span class="hvc-pill">{label}</span>' for label in pills)
    st.markdown(
        f"""
        <div class="hvc-hero">
            <div class="hvc-hero-eyebrow">Digital Signal Processing · Video Coding Lab</div>
            <div class="hvc-hero-title">Hybrid H.264-lite Video DSP Studio</div>
            <div class="hvc-hero-sub">
                Mã hóa &amp; giải mã video.
            </div>
            <div class="hvc-pill-row">{pill_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_active_context_bar(
    source_name: str,
    frames: Sequence[np.ndarray],
    cfg: CodecConfig,
    profile: str,
    parity: bool,
) -> None:
    """Hiển thị thanh tóm tắt ngữ cảnh phiên mã hóa hiện tại dùng chung cho cả 3 tab.

    Args:
        source_name: Tên nguồn video hiển thị trên thanh trạng thái.
        frames: Danh sách khung hình RGB gốc của phiên hiện tại.
        cfg: Cấu hình bộ mã hóa :class:`CodecConfig` đang áp dụng.
        profile: Tên hồ sơ bitstream ``.dvid`` (``"optimized"`` hoặc ``"plan"``).
        parity: Kết quả xác minh khớp bit Zero-Drift giữa Encoder và Decoder.
    """
    h, w = frames[0].shape[:2]
    rc_tag = (
        f"CBR {cfg.target_bitrate_kbps:.0f} kbps"
        if cfg.rate_control == "cbr"
        else f"CQP {cfg.qp}"
    )
    parity_cls = "hvc-badge-ok" if parity else "hvc-badge-err"
    parity_txt = "ZERO-DRIFT 100%" if parity else "PHÁT HIỆN DRIFT"
    hp_txt = "Half-pel: BẬT" if cfg.use_halfpel else "Half-pel: TẮT"
    dbf_txt = "Deblock: BẬT" if cfg.use_deblocking else "Deblock: TẮT"
    st.markdown(
        f"""
        <div class="hvc-ctx-bar">
            <strong>Phiên hiện tại:</strong>
            <span class="hvc-ctx-tag">📹 {source_name}</span>
            <span class="hvc-ctx-tag">{w}×{h} · {len(frames)} frame</span>
            <span class="hvc-ctx-tag">ME: {cfg.me_algo}</span>
            <span class="hvc-ctx-tag">{rc_tag}</span>
            <span class="hvc-ctx-tag">GOP {cfg.gop_size}</span>
            <span class="hvc-ctx-tag">{hp_txt}</span>
            <span class="hvc-ctx-tag">{dbf_txt}</span>
            <span class="hvc-ctx-tag">Bitstream: {profile}</span>
            <span class="hvc-badge {parity_cls}">{parity_txt}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _card_header(title: str, subtitle: str = "") -> None:
    """Hiển thị tiêu đề và mô tả ngắn bên trong thẻ nội dung.

    Args:
        title: Tiêu đề chính của thẻ.
        subtitle: Dòng mô tả phụ tùy chọn đặt ngay dưới tiêu đề.
    """
    st.markdown(f'<div class="hvc-card-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="hvc-card-desc">{subtitle}</div>', unsafe_allow_html=True)


# =============================================================================
# Tiện ích dữ liệu & xử lý codec
# =============================================================================
def list_data_files() -> list[str]:
    """Liệt kê toàn bộ tệp video hợp lệ có sẵn trong thư mục ``data/``.

    Returns:
        Danh sách đường dẫn đã sắp xếp tăng dần.
    """
    files: list[str] = []
    for ext in ("*.yuv", "*.y4m", "*.mp4", "*.mov", "*.avi", "*.mkv"):
        files += glob.glob(os.path.join(DATA_DIR, ext))
    return sorted(files)


def _fit16(frames: list[np.ndarray], max_h: int = 480) -> list[np.ndarray]:
    """Chuẩn hóa khung hình về chiều cao <= ``max_h`` và hai chiều chia hết cho 16.

    Args:
        frames: Danh sách khung hình RGB ``uint8``.
        max_h: Chiều cao tối đa cho phép.

    Returns:
        Danh sách khung hình đã căn chỉnh kích thước bội số 16.
    """
    h, w = frames[0].shape[:2]
    s = min(1.0, max_h / h)
    nh, nw = max(16, int(h * s) // 16 * 16), max(16, int(w * s) // 16 * 16)
    if (nh, nw) == (h, w):
        return frames
    return [cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA) for f in frames]


def _load_file(path: str, max_frames: int) -> list[np.ndarray]:
    """Nạp tối đa ``max_frames`` khung hình RGB ``uint8`` từ tệp video bằng ``hvc.data_utils``.

    Args:
        path: Đường dẫn tới tệp video.
        max_frames: Số lượng khung hình tối đa cần nạp.

    Returns:
        Danh sách mảng RGB ``(H, W, 3)`` kiểu ``uint8`` dạng contiguous.
    """
    frames, _fps = load_video_frames(path, max_frames=max_frames)
    return [np.ascontiguousarray(f[..., :3], dtype=np.uint8) for f in frames[:max_frames]]


@st.cache_data(show_spinner=False)
def load_source(key: str, max_frames: int, upload_bytes: bytes | None = None) -> list[np.ndarray]:
    """Tải và đệm cache chuỗi khung hình nguồn từ tệp CIF, video upload hoặc chuỗi demo.

    Args:
        key: Khóa định danh nguồn (``SYNTH``, đường dẫn tệp hoặc tên tệp upload).
        max_frames: Số khung hình tối đa.
        upload_bytes: Dữ liệu byte nếu người dùng tải video lên trực tiếp.

    Returns:
        Danh sách khung hình RGB ``uint8`` đã căn chỉnh bội số 16.
    """
    if key == SYNTH:
        from tests.conftest import make_test_sequence

        return make_test_sequence(n=max_frames, w=352, h=288, cut=max_frames // 2)
    if upload_bytes is not None:
        with tempfile.NamedTemporaryFile(suffix=os.path.splitext(key)[1] or ".mp4", delete=False) as f:
            f.write(upload_bytes)
            tmp = f.name
        try:
            return _fit16(_load_file(tmp, max_frames))
        finally:
            os.unlink(tmp)
    return _fit16(_load_file(key, max_frames))


def frames_to_mp4(frames: list[np.ndarray], fps: float) -> bytes:
    """Đóng gói danh sách khung RGB thành MP4 để phát trên trình duyệt.

    Ưu tiên dùng ``PyAV`` (H.264 chất lượng cao); nếu môi trường chưa cài thì fallback
    sang ``cv2.VideoWriter``. Mọi số liệu PSNR/SSIM đều đo trực tiếp trên khung gốc trước
    khi qua bước hiển thị này.

    Args:
        frames: Danh sách khung hình RGB ``uint8``.
        fps: Tốc độ khung hình phát lại.

    Returns:
        Nội dung nhị phân của tệp MP4.

    Raises:
        RuntimeError: Nếu không thể khởi tạo cả PyAV lẫn bộ ghi OpenCV.
    """
    h, w = frames[0].shape[:2]
    h2, w2 = h - h % 2, w - w % 2
    try:
        import av

        buf = io.BytesIO()
        with av.open(buf, mode="w", format="mp4") as box:
            stream = box.add_stream("libx264", rate=max(1, round(fps)))
            cc = stream.codec_context
            cc.width, cc.height, cc.pix_fmt = w2, h2, "yuv420p"
            cc.options = {"crf": "16", "preset": "veryfast"}
            for f in frames:
                vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(f[:h2, :w2]), format="rgb24")
                for pkt in stream.encode(vf):
                    box.mux(pkt)
            for pkt in stream.encode():
                box.mux(pkt)
        return buf.getvalue()
    except ImportError:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
            tmp_path = tf.name
        try:
            writer = None
            for fourcc_name in ("avc1", "mp4v"):
                cand = cv2.VideoWriter(
                    tmp_path,
                    cv2.VideoWriter_fourcc(*fourcc_name),  # type: ignore[attr-defined]  # pyrefly: ignore[missing-attribute]
                    max(1.0, float(fps)),
                    (w2, h2),
                )
                if cand.isOpened():
                    writer = cand
                    break
                cand.release()
            if writer is None:
                raise RuntimeError("Không thể khởi tạo bộ ghi MP4 (thiếu cả PyAV và OpenCV codec).")
            for f in frames:
                writer.write(cv2.cvtColor(np.ascontiguousarray(f[:h2, :w2]), cv2.COLOR_RGB2BGR))
            writer.release()
            with open(tmp_path, "rb") as fh:
                return fh.read()
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)


def y_plane(rgb: np.ndarray) -> np.ndarray:
    """Trích xuất mặt phẳng độ chói Y đã cắt về đúng kích thước gốc của ảnh RGB.

    Args:
        rgb: Khung hình RGB ``(H, W, 3)`` kiểu ``uint8``.

    Returns:
        Mặt phẳng Y ``(H, W)`` kiểu ``uint8``.
    """
    h, w = rgb.shape[:2]
    return DEPS.rgb_to_ycbcr420(rgb)[0][:h, :w]


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Tính PSNR (dB) giữa hai mặt phẳng 2D cùng kích thước.

    Args:
        a: Mặt phẳng ảnh gốc.
        b: Mặt phẳng ảnh tái tạo.

    Returns:
        Giá trị PSNR (trả ``99.0`` khi MSE bằng 0 để giữ trục đồ thị hữu hạn).
    """
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else float(10.0 * np.log10(255.0**2 / mse))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Tính SSIM 2D theo cửa sổ trượt Gauss 11×11 (sigma = 1.5).

    Args:
        a: Mặt phẳng ảnh gốc.
        b: Mặt phẳng ảnh tái tạo.

    Returns:
        Giá trị SSIM trung bình trong đoạn ``[-1.0, 1.0]``.
    """
    from skimage.metrics import structural_similarity

    return float(
        structural_similarity(
            a,
            b,
            data_range=255,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
        )
    )


def quality_of(
    orig: Sequence[np.ndarray],
    rec: Sequence[np.ndarray],
) -> tuple[list[float], list[float]]:
    """Đo PSNR-Y và SSIM-Y đối xứng cho từng khung hình giữa ảnh gốc và ảnh tái tạo.

    Args:
        orig: Danh sách khung RGB gốc.
        rec: Danh sách khung RGB tái tạo.

    Returns:
        Cặp danh sách ``(psnr_list, ssim_list)`` theo từng khung hình.
    """
    ys = [(y_plane(o), y_plane(r)) for o, r in zip(orig, rec)]
    return [psnr(a, b) for a, b in ys], [ssim(a, b) for a, b in ys]


def run_mjpeg(
    frames: Sequence[np.ndarray],
    quality: int,
) -> tuple[bytes, list[np.ndarray], str, float]:
    """Chạy mã hóa đối chứng MJPEG Baseline 3 kênh màu.

    Args:
        frames: Chuỗi khung hình RGB gốc ``uint8``.
        quality: Hệ số chất lượng JPEG trong đoạn ``[5, 95]``.

    Returns:
        Bộ ``(bitstream_bytes, rec_rgb, label, elapsed_sec)``.
    """
    t0 = time.perf_counter()
    h, w = frames[0].shape[:2]
    ycc = [DEPS.rgb_to_ycbcr420(f) for f in frames]
    data, rec, _stats = encode_mjpeg(ycc, quality=quality, orig_shape=(h, w))
    rec_clean = [np.asarray(r)[:h, :w, :3].astype(np.uint8) for r in rec]
    return data, rec_clean, "MJPEG Baseline (3 kênh)", time.perf_counter() - t0


def bd_metrics(
    r_anchor: Sequence[float],
    p_anchor: Sequence[float],
    r_test: Sequence[float],
    p_test: Sequence[float],
) -> tuple[float, Optional[float]]:
    """Tính ``(bd_rate_pct, bd_psnr_db)``; nếu thiếu chồng lấn bitrate vẫn trả BD-Rate.

    Args:
        r_anchor: Bitrate (kbps) đường cong tham chiếu (MJPEG).
        p_anchor: PSNR (dB) đường cong tham chiếu.
        r_test: Bitrate (kbps) đường cong kiểm tra (Hybrid).
        p_test: PSNR (dB) đường cong kiểm tra.

    Returns:
        Bộ ``(bd_rate_pct, bd_psnr_db)`` với ``bd_psnr_db`` có thể là ``None``.
    """
    try:
        return compute_bd_rate_and_bd_psnr(r_anchor, p_anchor, r_test, p_test)
    except ValueError:
        return compute_bd_rate(r_anchor, p_anchor, r_test, p_test), None


def run_codec(
    frames: Sequence[np.ndarray],
    cfg: CodecConfig,
    profile: str,
    progress: Optional[Callable[[int, int], Any]] = None,
    debug: bool = True,
) -> dict[str, Any]:
    """Chạy mã hóa và giải mã độc lập Hybrid ``.dvid``, kèm kiểm tra Zero-Drift DPB.

    Args:
        frames: Chuỗi khung hình RGB gốc ``uint8``.
        cfg: Cấu hình :class:`CodecConfig`.
        profile: Định dạng bitstream (``"optimized"`` hoặc ``"plan"``).
        progress: Hàm callback cập nhật tiến độ ``(done, total)``.
        debug: Thu thập dữ liệu trực quan :class:`FrameDebugInfo` khi ``True``.

    Returns:
        Từ điển chứa ``data``, ``enc_infos``, ``rgb``, ``parity``, ``stats``, ``enc_s``,
        ``dec_s`` và ``kbps``.
    """
    enc = HybridVideoEncoder(cfg, bitstream_profile=profile, collect_debug=debug)
    data, enc_infos = enc.encode(frames, progress=progress)
    dec = HybridVideoDecoder(collect_debug=debug)
    rgb, _dec_infos = dec.decode(data)
    parity = len(enc.recon_frames) == len(dec.decoded_frames) and all(
        np.array_equal(a, b)
        for e, d in zip(enc.recon_frames, dec.decoded_frames)
        for a, b in zip(e, d)
    )
    n = len(frames)
    return {
        "data": data,
        "enc_infos": enc_infos,
        "rgb": rgb,
        "parity": parity,
        "stats": enc.stats,
        "enc_s": enc.stats["encode_seconds"],
        "dec_s": dec.stats["decode_seconds"],
        "kbps": len(data) * 8 * cfg.fps / n / 1000.0,
    }


# =============================================================================
# Vẽ biểu đồ Matplotlib thẩm mỹ cao (dpi=130)
# =============================================================================
def _style(ax: plt.Axes, title: Optional[str] = None) -> None:
    """Áp dụng kiểu trục lưới gọn sạch đồng bộ với giao diện sáng.

    Args:
        ax: Đối tượng trục Matplotlib cần định dạng.
        title: Tiêu đề trục tùy chọn (căn trái).
    """
    ax.set_facecolor("#FFFFFF")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#CBD5E1")
        ax.spines[s].set_linewidth(0.9)
    ax.tick_params(colors=C_INK2, labelsize=8.8)
    ax.grid(True, color=C_GRID, linestyle="--", linewidth=0.75, alpha=0.9)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=10.8, fontweight="bold", color=C_INK, pad=10)


def _img_ax(ax: plt.Axes, title: str) -> None:
    """Ẩn trục tọa độ cho khung ảnh minh họa DSP.

    Args:
        ax: Đối tượng trục Matplotlib hiển thị ảnh.
        title: Tiêu đề khung ảnh (căn trái).
    """
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#CBD5E1")
        s.set_linewidth(0.7)
    ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color=C_INK, pad=8)


def fig_mv_field(y: np.ndarray, info: FrameDebugInfo, gain: int) -> Figure:
    """Vẽ trường vector chuyển động (Quiver plot) chồng lên mặt phẳng độ chói Y.

    Args:
        y: Mặt phẳng độ chói gốc ``(H, W)``.
        info: Thông tin gỡ lỗi của khung hình hiện tại.
        gain: Hệ số phóng đại độ dài mũi tên vector chuyển động.

    Returns:
        Đối tượng :class:`matplotlib.figure.Figure`.
    """
    fig, ax = plt.subplots(figsize=(6.0, 4.6), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")
    ax.imshow(y, cmap="gray", vmin=0, vmax=255)
    xs, ys, us, vs = [], [], [], []
    for r in range(info.mb_modes.shape[0]):
        for c in range(info.mb_modes.shape[1]):
            if MBMode(int(info.mb_modes[r, c])) in (MBMode.I_16x16, MBMode.I_8x8, MBMode.P_INTRA):
                continue
            subs = (
                ((0, 0, 4), (0, 8, 4), (8, 0, 4), (8, 8, 4))
                if int(info.mb_modes[r, c]) == MBMode.P_8x8
                else ((0, 0, 8),)
            )
            for k, (dr, dc, off) in enumerate(subs):
                mx, my = info.mv_field[r, c, k]
                if mx or my:
                    xs.append(c * 16 + dc + off)
                    ys.append(r * 16 + dr + off)
                    us.append(mx / 2 * gain)
                    vs.append(my / 2 * gain)
    if xs:
        ax.quiver(
            xs,
            ys,
            us,
            vs,
            angles="xy",
            scale_units="xy",
            scale=1,
            color=C_HYB,
            width=0.0045,
            headwidth=4.2,
            headlength=4.5,
        )
    ax.set_xlim(0, y.shape[1])
    ax.set_ylim(y.shape[0], 0)
    _img_ax(ax, f"Trường vector chuyển động ({len(xs)} mũi tên · ×{gain})")
    fig.tight_layout()
    return fig


def fig_mode_map(y: np.ndarray, info: FrameDebugInfo) -> Figure:
    """Vẽ bản đồ phân bố chế độ Macroblock (SKIP / 16×16 / 8×8 / Intra).

    Args:
        y: Mặt phẳng độ chói gốc ``(H, W)``.
        info: Thông tin gỡ lỗi của khung hình hiện tại.

    Returns:
        Đối tượng :class:`matplotlib.figure.Figure`.
    """
    groups = np.vectorize(lambda m: MODE_TO_GROUP[MBMode(int(m))])(info.mb_modes)
    up = np.kron(groups, np.ones((16, 16), dtype=int))[: y.shape[0], : y.shape[1]]
    fig, ax = plt.subplots(figsize=(6.0, 4.6), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")
    ax.imshow(y, cmap="gray", vmin=0, vmax=255)
    ax.imshow(
        up,
        cmap=ListedColormap([c for _, c in MODE_GROUPS]),
        vmin=-0.5,
        vmax=3.5,
        alpha=0.52,
        interpolation="nearest",
    )
    for k in range(0, y.shape[1] + 1, 16):
        ax.axvline(k - 0.5, color="#FFFFFF", linewidth=0.45, alpha=0.8)
    for k in range(0, y.shape[0] + 1, 16):
        ax.axhline(k - 0.5, color="#FFFFFF", linewidth=0.45, alpha=0.8)
    counts = np.bincount(groups.ravel(), minlength=4)
    ax.legend(
        handles=[
            Patch(facecolor=c, edgecolor="#0F172A", linewidth=0.4, label=f"{n} ({counts[i]})")
            for i, (n, c) in enumerate(MODE_GROUPS)
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
        frameon=False,
        fontsize=8.6,
    )
    _img_ax(ax, "Bản đồ chế độ Macroblock 16×16")
    fig.tight_layout()
    return fig


def fig_pred_residual(info: FrameDebugInfo, h: int, w: int) -> Figure:
    """Vẽ song song khung dự đoán ``pred_y`` và bản đồ nhiệt phần dư ``residual_y``.

    Args:
        info: Thông tin gỡ lỗi của khung hình hiện tại.
        h: Chiều cao gốc của khung hình.
        w: Chiều rộng gốc của khung hình.

    Returns:
        Đối tượng :class:`matplotlib.figure.Figure`.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")
    axes[0].imshow(info.pred_y[:h, :w], cmap="gray", vmin=0, vmax=255)
    _img_ax(axes[0], "Khung dự đoán pred_y (Intra / Motion Comp.)")
    res = info.residual_y[:h, :w].astype(np.float64)
    lim = max(8.0, float(np.percentile(np.abs(res), 99.5)))
    im = axes[1].imshow(res, cmap=DIVERGING, vmin=-lim, vmax=lim)
    _img_ax(axes[1], f"Phần dư residual_y = gốc − dự đoán (±{lim:.0f})")
    cb = fig.colorbar(im, ax=axes[1], fraction=0.042, pad=0.02)
    cb.ax.tick_params(labelsize=8, colors=C_INK2)
    cb.outline.set_visible(False)
    fig.tight_layout()
    return fig


def fig_deblock_zoom(info: FrameDebugInfo, cy: int, cx: int, size: int = 48) -> Figure:
    """Phóng to so sánh vùng ảnh trước/sau In-loop Deblocking và bản đồ chênh lệch.

    Args:
        info: Thông tin gỡ lỗi của khung hình hiện tại.
        cy: Hàng tâm vùng phóng to.
        cx: Cột tâm vùng phóng to.
        size: Độ dài cạnh vùng vuông phóng to (mặc định ``48``).

    Returns:
        Đối tượng :class:`matplotlib.figure.Figure`.
    """
    pre, post = info.pre_dbf_y, info.post_dbf_y
    y0, x0 = max(0, min(cy - size // 2, pre.shape[0] - size)), max(0, min(cx - size // 2, pre.shape[1] - size))
    sl = (slice(y0, y0 + size), slice(x0, x0 + size))
    diff = post[sl].astype(np.int16) - pre[sl].astype(np.int16)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")
    for ax, img, t in (
        (axes[0], pre[sl], "Trước Deblocking"),
        (axes[1], post[sl], "Sau Deblocking"),
    ):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        for k in range((4 - x0 % 4) % 4, img.shape[1], 4):
            ax.axvline(
                k - 0.5,
                color=C_MJPEG if (x0 + k) % 16 == 0 else "#94A3B8",
                linewidth=0.75 if (x0 + k) % 16 == 0 else 0.45,
                alpha=0.75,
            )
        _img_ax(ax, t)
    lim = max(1, int(np.abs(diff).max()))
    im = axes[2].imshow(diff, cmap=DIVERGING, vmin=-lim, vmax=lim, interpolation="nearest")
    _img_ax(axes[2], f"Hiệu (Sau − Trước) · max ±{lim}")
    cb = fig.colorbar(im, ax=axes[2], fraction=0.045, pad=0.02)
    cb.ax.tick_params(labelsize=8, colors=C_INK2)
    cb.outline.set_visible(False)
    fig.tight_layout()
    return fig


def fig_bits_per_frame(infos: Sequence[FrameDebugInfo], fps: float) -> Figure:
    """Vẽ biểu đồ cột dung lượng (kbit) theo từng frame, đánh dấu I-frame và mức trung bình.

    Args:
        infos: Danh sách :class:`FrameDebugInfo` từ Encoder.
        fps: Tốc độ khung hình của chuỗi.

    Returns:
        Đối tượng :class:`matplotlib.figure.Figure`.
    """
    fig, ax = plt.subplots(figsize=(6.6, 3.6), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")
    x = np.arange(len(infos))
    kbit = np.array([i.bytes_used * 8.0 / 1000.0 for i in infos])
    is_i = np.array([i.frame_type == "I" for i in infos])
    if np.any(~is_i):
        ax.bar(x[~is_i], kbit[~is_i], color=C_HYB, width=0.78, label="P-frame", edgecolor="none")
    if np.any(is_i):
        ax.bar(x[is_i], kbit[is_i], color=C_MJPEG, width=0.78, label="I-frame", edgecolor="none")
    avg_kbit = float(kbit.mean())
    avg_kbps = avg_kbit * fps
    ax.axhline(avg_kbit, color="#0F172A", linestyle="--", linewidth=1.2, alpha=0.75, label=f"TB ({avg_kbit:.1f} kbit/f)")
    ax.set_xlabel("Chỉ số frame", color=C_INK2, fontsize=9)
    ax.set_ylabel("kbit / frame", color=C_INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.4, loc="upper right", ncol=3)
    _style(ax, f"Dung lượng từng frame (trung bình {avg_kbps:.0f} kbps)")
    fig.tight_layout()
    return fig


def fig_quality_per_frame(p_hyb: Sequence[float], p_jpg: Sequence[float]) -> Figure:
    """Vẽ biểu đồ PSNR-Y qua từng khung hình so sánh Hybrid ``.dvid`` và MJPEG.

    Args:
        p_hyb: Danh sách PSNR-Y từng frame của Hybrid.
        p_jpg: Danh sách PSNR-Y từng frame của MJPEG.

    Returns:
        Đối tượng :class:`matplotlib.figure.Figure`.
    """
    fig, ax = plt.subplots(figsize=(6.6, 3.6), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")
    x = np.arange(len(p_hyb))
    ax.plot(x, p_jpg, color=C_MJPEG, linewidth=2.0, linestyle="--", marker="s", markersize=3.5, label="MJPEG Baseline")
    ax.plot(x, p_hyb, color=C_HYB, linewidth=2.2, marker="o", markersize=3.8, label="Hybrid .dvid")
    ax.set_xlabel("Chỉ số frame", color=C_INK2, fontsize=9)
    ax.set_ylabel("PSNR-Y (dB)", color=C_INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.6, loc="best")
    _style(ax, "Độ biến thiên PSNR-Y theo từng frame")
    fig.tight_layout()
    return fig


def fig_rd(points: Sequence[dict[str, Any]], metric: str, ylabel: str) -> Figure:
    """Vẽ đường cong Rate–Distortion theo thang log10(bitrate) kèm nhãn mức QP/Q.

    Args:
        points: Danh sách điểm đo gồm khóa ``codec``, ``kbps``, ``metric`` và tùy chọn ``setting``.
        metric: Tên trường chất lượng (``"psnr"`` hoặc ``"ssim"``).
        ylabel: Nhãn trục tung.

    Returns:
        Đối tượng :class:`matplotlib.figure.Figure`.
    """
    fig, ax = plt.subplots(figsize=(6.6, 4.1), dpi=130)
    fig.patch.set_facecolor("#FFFFFF")
    for name, color, ls, marker in (
        ("MJPEG", C_MJPEG, "--", "s"),
        ("Hybrid .dvid", C_HYB, "-", "o"),
    ):
        pts = sorted((p for p in points if p["codec"] == name), key=lambda p: p["kbps"])
        if not pts:
            continue
        xs = [p["kbps"] for p in pts]
        ys = [p[metric] for p in pts]
        ax.plot(
            xs,
            ys,
            color=color,
            linestyle=ls,
            linewidth=2.2,
            marker=marker,
            markersize=7.0,
            markeredgecolor="#FFFFFF",
            markeredgewidth=1.4,
            label=name,
        )
        for p in pts:
            tag = p.get("setting", "")
            if tag:
                dy = 7 if name == "Hybrid .dvid" else -12
                ax.annotate(
                    tag,
                    (p["kbps"], p[metric]),
                    xytext=(0, dy),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.6,
                    color=color,
                    fontweight="bold",
                )
    ax.set_xlabel("Bitrate (kbps, thang log)", color=C_INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=C_INK2, fontsize=9)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.margins(x=0.12, y=0.15)
    ax.legend(frameon=False, fontsize=8.8, loc="lower right")
    _style(ax, f"Đường cong R–D: {ylabel} theo bitrate")
    fig.tight_layout()
    return fig


# =============================================================================
# Khởi tạo trang & Hero Header
# =============================================================================
st.set_page_config(
    page_title="Hybrid Video DSP Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)
_inject_custom_css()
_render_hero()

ss = st.session_state
if ss.get("res"):
    _render_active_context_bar(
        ss.get("source_label", "Chuỗi video"),
        ss.frames,
        ss.cfg,
        ss.profile,
        ss.res["parity"],
    )

tab1, tab2, tab3 = st.tabs(
    [
        "1 · Codec Studio & Playback",
        "2 · Frame-by-Frame DSP Inspector",
        "3 · Rate–Distortion & Ablation Lab",
    ]
)

# -----------------------------------------------------------------------------
# Tab 1 · Codec Studio & Playback
# -----------------------------------------------------------------------------
with tab1:
    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        with st.container(border=True):
            _card_header("1. Nguồn dữ liệu video", "Chọn chuỗi CIF chuẩn, video tải lên hoặc chuỗi demo.")
            files = list_data_files()
            src_kind = st.radio(
                "Loại nguồn",
                ["Chuỗi CIF có sẵn", "Upload video", "Chuỗi tổng hợp (demo)"],
                index=0 if files else 2,
                horizontal=False,
            )
            upload: Optional[bytes] = None
            key = SYNTH
            source_label = "Chuỗi tổng hợp (demo)"
            if src_kind == "Chuỗi CIF có sẵn":
                if files:
                    key = st.selectbox("Chọn chuỗi", files, format_func=os.path.basename)
                    source_label = os.path.basename(key)
                else:
                    st.warning(f"Chưa có tệp nào trong `{DATA_DIR}`. Đang dùng chuỗi tổng hợp.")
            elif src_kind == "Upload video":
                up = st.file_uploader(
                    "Tải lên video (tự thu về ≤ 480p, bội số 16)",
                    type=["mp4", "mov", "avi", "mkv"],
                )
                if up is not None:
                    key, upload = up.name, up.getvalue()
                    source_label = up.name
                else:
                    st.info("Chưa chọn tệp, đang dùng chuỗi tổng hợp.")
            max_frames = st.slider(
                "Số frame tối đa",
                4,
                90,
                30 if upload is None else 60,
                step=1,
                help="Giới hạn số khung hình để demo nhanh và trực quan hơn.",
            )

    with c2:
        with st.container(border=True):
            _card_header("2. Tham số mã hóa & chuyển động", "Điều chỉnh ước lượng chuyển động, QP và CBR.")
            me_algo = st.selectbox(
                "Thuật toán Motion Estimation",
                ["diamond", "full", "fft"],
                format_func=lambda k: _ME_LABELS[k],
                help="Diamond nhanh và cân bằng; Full Search chính xác nhất; 2D-FFT tìm trong miền tần số.",
            )
            rc_mode = st.radio(
                "Chế độ Rate Control",
                ["cqp", "cbr"],
                horizontal=True,
                format_func=lambda k: _RC_LABELS[k],
            )
            qp = st.slider(
                "QP khởi tạo / cố định",
                6,
                48,
                26,
                help="QP càng nhỏ chất lượng càng cao nhưng dung lượng càng lớn (tăng +6 QP ≈ gấp đôi bước lượng tử).",
            )
            target = st.number_input(
                "Bitrate mục tiêu (kbps, cho CBR)",
                50.0,
                5000.0,
                400.0,
                step=50.0,
                disabled=(rc_mode == "cqp"),
            )
            gop = st.slider("Kích thước GOP", 1, 60, 15, help="Khoảng cách tối đa giữa hai I-frame liên tiếp.")
            search_range = st.slider(
                "Phạm vi tìm kiếm (± pixel)",
                4,
                32,
                16,
                step=4,
                help="Bán kính cửa sổ tìm kiếm tính theo pixel nguyên (tương đương ±2× theo half-pel).",
            )

    with c3:
        with st.container(border=True):
            _card_header("3. Khối DSP nâng cao & đối chứng", "Bật/tắt các bộ lọc trong vòng lặp và MJPEG.")
            use_halfpel = st.toggle(
                "Nội suy Half-pel (FIR 6-tap)",
                value=True,
                help="Bộ lọc đối xứng [1, -5, 20, 20, -5, 1] / 32 cho độ chính xác nửa pixel.",
            )
            use_dbf = st.toggle(
                "In-loop Adaptive Deblocking",
                value=True,
                help="Làm mượt nhiễu ô vuông biên khối 4×4 nhưng vẫn bảo toàn cạnh thật.",
            )
            use_8x8 = st.toggle(
                "Chế độ phân khối P_8x8",
                value=True,
                help="Cho phép 4 vector chuyển động riêng cho 4 sub-block 8×8 trong một Macroblock.",
            )
            use_scene = st.toggle(
                "I-frame thích nghi (đổi cảnh)",
                value=True,
                help="Tự chèn I-frame khi phát hiện MAD ≥ 28 và tương quan histogram < 0.65.",
            )
            profile = st.selectbox(
                "Định dạng bitstream .dvid",
                ["optimized", "plan"],
                format_func=lambda k: _PROFILE_LABELS[k],
            )
            mjpeg_q = st.slider(
                "Chất lượng MJPEG đối chứng",
                5,
                95,
                75,
                help="Hệ số chất lượng của bộ nén MJPEG 3 kênh màu dùng để so sánh.",
            )

    run = st.button(" Mã hóa & Giải mã đối chứng", type="primary", width="stretch")

    cfg = CodecConfig(
        gop_size=gop,
        qp=qp,
        rate_control=cast(RateControlMode, rc_mode),
        target_bitrate_kbps=float(target),
        fps=30.0,
        me_algo=cast(MEAlgorithm, me_algo),
        search_range=search_range,
        use_halfpel=use_halfpel,
        use_deblocking=use_dbf,
        use_scene_detect=use_scene,
        enable_subblock_8x8=use_8x8,
    )

    if run:
        with st.spinner("Đang nạp chuỗi video..."):
            frames = load_source(key, max_frames, upload)
        bar = st.progress(0.0, text="Đang mã hóa Hybrid .dvid...")
        res = run_codec(
            frames,
            cfg,
            profile,
            progress=lambda i, n: bar.progress(i / n, text=f"Đang mã hóa frame {i}/{n}..."),
        )
        bar.progress(1.0, text="Đang chạy MJPEG đối chứng và đo PSNR/SSIM...")
        m_data, m_rec, m_label, m_time = run_mjpeg(frames, mjpeg_q)
        res["psnr"], res["ssim"] = quality_of(frames, res["rgb"])
        m_psnr, m_ssim = quality_of(frames, m_rec)
        bar.empty()
        ss.update(
            frames=frames,
            cfg=cfg,
            profile=profile,
            source_label=source_label,
            res=res,
            rd=None,
            ablation=None,
            mjpeg={
                "data": m_data,
                "rec": m_rec,
                "label": m_label,
                "time": m_time,
                "psnr": m_psnr,
                "ssim": m_ssim,
                "kbps": len(m_data) * 8 * cfg.fps / len(frames) / 1000.0,
            },
            videos=None,
        )
        st.rerun()

    if ss.get("res"):
        res, mj, frames, rcfg = ss.res, ss.mjpeg, ss.frames, ss.cfg
        h, w = frames[0].shape[:2]
        raw_bytes = w * h * 1.5 * len(frames)
        hyb_ratio = raw_bytes / len(res["data"])
        mj_ratio = raw_bytes / len(mj["data"])
        hyb_psnr = float(np.mean(res["psnr"]))
        mj_psnr = float(np.mean(mj["psnr"]))
        hyb_ssim = float(np.mean(res["ssim"]))
        mj_ssim = float(np.mean(mj["ssim"]))

        # Banner Zero-Drift + Nút tải bitstream .dvid
        b_left, b_right = st.columns([3.2, 1.2], vertical_alignment="center")
        with b_left:
            if res["parity"]:
                st.markdown(
                    f'<div class="hvc-banner-ok">✅ Xác minh Zero-Drift thành công: '
                    f'DPB của Encoder khớp tuyệt đối 100% đầu ra Decoder trên cả Y, Cb, Cr '
                    f'({len(frames)} frame).</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="hvc-banner-err">⚠️ Phát hiện sai lệch (drift) giữa DPB của Encoder '
                    'và đầu ra Decoder!</div>',
                    unsafe_allow_html=True,
                )
        with b_right:
            st.download_button(
                f"⬇️ Tải tệp .dvid ({len(res['data']) / 1024:.1f} KB)",
                res["data"],
                file_name="output.dvid",
                mime="application/octet-stream",
                width="stretch",
            )

        st.markdown("<div style='height:0.35rem'></div>", unsafe_allow_html=True)

        # 4 thẻ KPI tổng quan
        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1:
            with st.container(border=True):
                st.metric(
                    "Bitrate Hybrid (.dvid)",
                    f"{res['kbps']:.1f} kbps",
                    f"{(res['kbps'] / mj['kbps'] - 1.0) * 100.0:+.1f}% vs MJPEG",
                    delta_color="inverse",
                )
        with k2:
            with st.container(border=True):
                st.metric(
                    "Tỉ số nén Hybrid",
                    f"{hyb_ratio:.1f} : 1",
                    f"MJPEG: {mj_ratio:.1f} : 1",
                )
        with k3:
            with st.container(border=True):
                st.metric(
                    "PSNR-Y trung bình",
                    f"{hyb_psnr:.2f} dB",
                    f"{hyb_psnr - mj_psnr:+.2f} dB vs MJPEG",
                )
        with k4:
            with st.container(border=True):
                enc_fps = len(frames) / max(res["enc_s"], 1e-6)
                dec_fps = len(frames) / max(res["dec_s"], 1e-6)
                st.metric(
                    "SSIM-Y trung bình",
                    f"{hyb_ssim:.4f}",
                    f"Enc {enc_fps:.1f} · Dec {dec_fps:.1f} FPS",
                )

        # 3 thẻ phát video song song
        if ss.get("videos") is None:
            with st.spinner("Đang chuẩn bị 3 luồng video để phát trên trình duyệt..."):
                ss.videos = [frames_to_mp4(v, rcfg.fps) for v in (frames, mj["rec"], res["rgb"])]

        v1, v2, v3 = st.columns(3, gap="medium")
        stream_specs = [
            (
                v1,
                "Gốc (Raw RGB)",
                "hvc-badge-gray",
                "THAM CHIẾU",
                ss.videos[0],
                f"<div><b>Kích thước:</b> {w}×{h}</div>"
                f"<div><b>Số frame:</b> {len(frames)}</div>"
                f"<div><b>Thô 4:2:0:</b> {raw_bytes / 1024:.1f} KB</div>"
                f"<div><b>Tốc độ phát:</b> {rcfg.fps:.0f} FPS</div>",
            ),
            (
                v2,
                mj["label"],
                "hvc-badge-i",
                f"Q={mjpeg_q if 'mjpeg_q' in locals() else 'MJPEG'}",
                ss.videos[1],
                f"<div><b>Bitrate:</b> {mj['kbps']:.1f} kbps</div>"
                f"<div><b>Dung lượng:</b> {len(mj['data']) / 1024:.1f} KB</div>"
                f"<div><b>PSNR-Y:</b> {mj_psnr:.2f} dB</div>"
                f"<div><b>SSIM-Y:</b> {mj_ssim:.4f}</div>",
            ),
            (
                v3,
                "Hybrid H.264-lite (.dvid)",
                "hvc-badge-p",
                f"{rcfg.me_algo.upper()}",
                ss.videos[2],
                f"<div><b>Bitrate:</b> {res['kbps']:.1f} kbps</div>"
                f"<div><b>Dung lượng:</b> {len(res['data']) / 1024:.1f} KB</div>"
                f"<div><b>PSNR-Y:</b> {hyb_psnr:.2f} dB</div>"
                f"<div><b>SSIM-Y:</b> {hyb_ssim:.4f}</div>",
            ),
        ]
        for col, title, badge_cls, badge_txt, vid_bytes, meta_html in stream_specs:
            with col:
                with st.container(border=True):
                    st.markdown(
                        f'<div class="hvc-card-title" style="justify-content:space-between;">'
                        f'<span>{title}</span>'
                        f'<span class="hvc-badge {badge_cls}">{badge_txt}</span></div>',
                        unsafe_allow_html=True,
                    )
                    st.video(vid_bytes)
                    st.markdown(f'<div class="hvc-vid-meta">{meta_html}</div>', unsafe_allow_html=True)

        st.caption(
            "Lưu ý: video hiển thị trên trình duyệt được đóng gói lại thành MP4 chỉ để phát mượt; "
            "mọi chỉ số Bitrate, PSNR và SSIM đều đo trực tiếp trên khung hình giải mã gốc."
        )

        # Bảng đối chiếu chi tiết MJPEG vs Hybrid
        with st.container(border=True):
            _card_header("Bảng so sánh chi tiết", "Tổng hợp toàn bộ chỉ số giữa MJPEG Baseline và Hybrid .dvid.")
            summary_df = pd.DataFrame(
                [
                    {
                        "Bộ mã hóa": "MJPEG Baseline (3 kênh)",
                        "Dung lượng (KB)": len(mj["data"]) / 1024.0,
                        "Bitrate (kbps)": mj["kbps"],
                        "Tỉ số nén (:1)": mj_ratio,
                        "PSNR-Y (dB)": mj_psnr,
                        "SSIM-Y": mj_ssim,
                        "Thời gian nén (s)": mj["time"],
                        "Thời gian giải (s)": float("nan"),
                    },
                    {
                        "Bộ mã hóa": "Hybrid H.264-lite (.dvid)",
                        "Dung lượng (KB)": len(res["data"]) / 1024.0,
                        "Bitrate (kbps)": res["kbps"],
                        "Tỉ số nén (:1)": hyb_ratio,
                        "PSNR-Y (dB)": hyb_psnr,
                        "SSIM-Y": hyb_ssim,
                        "Thời gian nén (s)": res["enc_s"],
                        "Thời gian giải (s)": res["dec_s"],
                    },
                ]
            )
            st.dataframe(
                summary_df,
                hide_index=True,
                width="stretch",
                column_config={
                    "Dung lượng (KB)": st.column_config.NumberColumn(format="%.1f"),
                    "Bitrate (kbps)": st.column_config.NumberColumn(format="%.1f"),
                    "Tỉ số nén (:1)": st.column_config.NumberColumn(format="%.1f"),
                    "PSNR-Y (dB)": st.column_config.NumberColumn(format="%.2f"),
                    "SSIM-Y": st.column_config.NumberColumn(format="%.4f"),
                    "Thời gian nén (s)": st.column_config.NumberColumn(format="%.3f"),
                    "Thời gian giải (s)": st.column_config.NumberColumn(format="%.3f"),
                },
            )

        with st.expander("🔍 Soi ảnh tĩnh từng khung hình:"):
            st_idx = st.slider(
                "Chọn khung hình đối chiếu",
                0,
                len(frames) - 1,
                min(1, len(frames) - 1),
                key="static_cmp_idx",
            )
            sc1, sc2, sc3 = st.columns(3, gap="small")
            with sc1:
                st.image(frames[st_idx], caption=f"Gốc · Frame {st_idx}", width="stretch")
            with sc2:
                st.image(
                    mj["rec"][st_idx],
                    caption=f"MJPEG · PSNR-Y {mj['psnr'][st_idx]:.2f} dB",
                    width="stretch",
                )
            with sc3:
                st.image(
                    res["rgb"][st_idx],
                    caption=f"Hybrid .dvid · PSNR-Y {res['psnr'][st_idx]:.2f} dB",
                    width="stretch",
                )
    else:
        with st.container(border=True):
            st.info("Chọn nguồn video và cấu hình ở 3 thẻ phía trên, sau đó bấm **Mã hóa & Giải mã đối chứng** để bắt đầu.")

# -----------------------------------------------------------------------------
# Tab 2 · Frame-by-Frame DSP Inspector
# -----------------------------------------------------------------------------
with tab2:
    if not ss.get("res"):
        with st.container(border=True):
            st.info("Chưa có dữ liệu phiên chạy. Vui lòng bấm **Mã hóa & Giải mã đối chứng** ở Tab 1 trước.")
    else:
        res, frames = ss.res, ss.frames
        infos = res["enc_infos"]
        h, w = frames[0].shape[:2]

        with st.container(border=True):
            _card_header("Bộ điều khiển kiểm tra từng khung hình", "Kéo thanh trượt để soi các đại lượng DSP bên trong vòng lặp tái tạo.")
            ctrl_l, ctrl_r = st.columns([2.4, 1.2], gap="medium")
            with ctrl_l:
                idx = st.slider("Chọn khung hình (frame_idx)", 0, len(infos) - 1, min(1, len(infos) - 1))
            with ctrl_r:
                gain = st.select_slider("Hệ số phóng đại vector MV", [1, 2, 4, 8], value=2)

            info = infos[idx]
            ft_cls = "hvc-badge-i" if info.frame_type == "I" else "hvc-badge-p"
            ft_lbl = "I-FRAME" if info.frame_type == "I" else "P-FRAME"
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Frame #", f"{idx} / {len(infos) - 1}")
            m2.markdown(
                f"<div style='font-size:0.8rem;font-weight:600;color:#475569;margin-bottom:0.35rem;'>Loại khung</div>"
                f"<span class='hvc-badge {ft_cls}' style='font-size:0.86rem;padding:0.3rem 0.78rem;'>{ft_lbl}</span>",
                unsafe_allow_html=True,
            )
            m3.metric("QP thực tế", f"{info.qp_used}")
            m4.metric("Dung lượng", f"{info.bytes_used:,} B")
            m5.metric("PSNR-Y", f"{info.psnr_y:.2f} dB")
            m6.metric("SSIM-Y", f"{info.ssim_y:.4f}")

        y = y_plane(frames[idx])
        g_left, g_right = st.columns(2, gap="medium")
        with g_left:
            with st.container(border=True):
                _card_header("Trường vector chuyển động (Motion Vectors)", "Mũi tên thể hiện hướng và biên độ dịch chuyển half-pel.")
                st.pyplot(fig_mv_field(y, info, gain), clear_figure=True, width="stretch")
        with g_right:
            with st.container(border=True):
                _card_header("Bản đồ chế độ Macroblock", "Phân bố SKIP, Inter 16×16, Inter 8×8 và Intra do RDO lựa chọn.")
                st.pyplot(fig_mode_map(y, info), clear_figure=True, width="stretch")

        with st.container(border=True):
            _card_header(
                "Khung dự đoán & bản đồ nhiệt phần dư",
                "Màu xám nhạt = dự đoán chính xác (residual ≈ 0); xanh dương = âm; đỏ = dương.",
            )
            st.pyplot(fig_pred_residual(info, h, w), clear_figure=True, width="stretch")

        with st.container(border=True):
            _card_header(
                "Phóng to trước & sau In-loop Adaptive Deblocking Filter",
                "Vạch cam = biên Macroblock 16×16; vạch xám = biên khối biến đổi 4×4. Tâm mặc định tự trỏ vào vùng được lọc mạnh nhất.",
            )
            diff = np.abs(info.post_dbf_y.astype(np.int16) - info.pre_dbf_y.astype(np.int16))
            auto_y, auto_x = np.unravel_index(
                int(np.argmax(cv2.blur(diff.astype(np.float32), (24, 24)))), diff.shape
            )
            z1, z2 = st.columns(2, gap="medium")
            cy = z1.slider("Tâm vùng phóng to (hàng)", 0, info.post_dbf_y.shape[0] - 1, int(auto_y))
            cx = z2.slider("Tâm vùng phóng to (cột)", 0, info.post_dbf_y.shape[1] - 1, int(auto_x))
            st.pyplot(fig_deblock_zoom(info, cy, cx), clear_figure=True, width="stretch")
            if not ss.cfg.use_deblocking:
                st.caption("Bộ lọc In-loop Deblocking đang tắt ở Tab 1 nên hai ảnh Trước và Sau giống hệt nhau.")

# -----------------------------------------------------------------------------
# Tab 3 · Rate–Distortion & Ablation Lab
# -----------------------------------------------------------------------------
with tab3:
    if not ss.get("res"):
        with st.container(border=True):
            st.info("Chưa có dữ liệu phiên chạy. Vui lòng bấm **Mã hóa & Giải mã đối chứng** ở Tab 1 trước.")
    else:
        res, mj, frames, rcfg = ss.res, ss.mjpeg, ss.frames, ss.cfg

        # Card 1: Bitrate & PSNR theo thời gian
        with st.container(border=True):
            _card_header(
                "1. Biến thiên dung lượng & chất lượng theo từng khung hình",
                "Thấy rõ đỉnh I-frame màu cam, mức bit thấp của P-frame và đường PSNR-Y ổn định theo thời gian.",
            )
            t_l, t_r = st.columns(2, gap="medium")
            with t_l:
                st.pyplot(fig_bits_per_frame(res["enc_infos"], rcfg.fps), clear_figure=True, width="stretch")
            with t_r:
                st.pyplot(fig_quality_per_frame(res["psnr"], mj["psnr"]), clear_figure=True, width="stretch")

        # Card 2: Quét đường cong R-D & Bjøntegaard
        with st.container(border=True):
            _card_header(
                "2. Đường cong Rate–Distortion & chỉ số Bjøntegaard (BD-Rate / BD-PSNR)",
                "Quét 4 mức QP (20/26/32/38) cho Hybrid .dvid và 4 mức quality (30/50/70/90) cho MJPEG Baseline.",
            )
            rd_c1, rd_c2 = st.columns([1.8, 1.4], vertical_alignment="bottom", gap="medium")
            with rd_c1:
                if len(frames) <= 4:
                    n_rd = len(frames)
                    st.caption(f"Đang dùng toàn bộ {n_rd} frame cho quét R–D và ablation.")
                else:
                    n_rd = st.slider(
                        "Số frame dùng cho quét R–D và ablation",
                        4,
                        len(frames),
                        min(15, len(frames)),
                    )
            with rd_c2:
                run_rd = st.button("📈 Chạy quét đường cong R–D", type="primary", width="stretch")

            if run_rd:
                sub = frames[:n_rd]
                pts: list[dict[str, Any]] = []
                bar = st.progress(0.0, text="Đang quét đường cong Rate–Distortion...")
                for i, q in enumerate((20, 26, 32, 38)):
                    r = run_codec(sub, replace(rcfg, qp=q, rate_control="cqp"), ss.profile, debug=False)
                    p, s = quality_of(sub, r["rgb"])
                    pts.append(
                        {
                            "codec": "Hybrid .dvid",
                            "setting": f"QP{q}",
                            "kbps": r["kbps"],
                            "psnr": float(np.mean(p)),
                            "ssim": float(np.mean(s)),
                        }
                    )
                    bar.progress((i + 1) / 8, text=f"Hybrid QP={q} xong ({i + 1}/8)")
                for i, q in enumerate((30, 50, 70, 90)):
                    d, rec, _, _ = run_mjpeg(sub, q)
                    p, s = quality_of(sub, rec)
                    pts.append(
                        {
                            "codec": "MJPEG",
                            "setting": f"Q{q}",
                            "kbps": len(d) * 8 * rcfg.fps / len(sub) / 1000.0,
                            "psnr": float(np.mean(p)),
                            "ssim": float(np.mean(s)),
                        }
                    )
                    bar.progress((i + 5) / 8, text=f"MJPEG Q={q} xong ({i + 5}/8)")
                bar.empty()
                ss.rd = pts

            if ss.get("rd"):
                pts = ss.rd
                hy = [p for p in pts if p["codec"] == "Hybrid .dvid"]
                jp = [p for p in pts if p["codec"] == "MJPEG"]
                try:
                    bdr, bdp = bd_metrics(
                        [p["kbps"] for p in jp],
                        [p["psnr"] for p in jp],
                        [p["kbps"] for p in hy],
                        [p["psnr"] for p in hy],
                    )
                    bm1, bm2 = st.columns(2, gap="medium")
                    with bm1:
                        with st.container(border=True):
                            st.metric(
                                "BD-Rate (Hybrid vs MJPEG)",
                                f"{bdr:+.2f} %",
                                help="Giá trị âm nghĩa là Hybrid tiết kiệm bitrate ở cùng chất lượng PSNR.",
                            )
                    with bm2:
                        with st.container(border=True):
                            st.metric(
                                "BD-PSNR (Hybrid vs MJPEG)",
                                f"{bdp:+.2f} dB" if bdp is not None else "N/A",
                                help="Giá trị dương nghĩa là PSNR cao hơn ở cùng bitrate (N/A nếu bitrate không chồng lấn).",
                            )
                except Exception as exc:
                    st.warning(f"Không tính được BD-Rate: {exc}")
                r_l, r_r = st.columns(2, gap="medium")
                with r_l:
                    st.pyplot(fig_rd(pts, "psnr", "PSNR-Y (dB)"), clear_figure=True, width="stretch")
                with r_r:
                    st.pyplot(fig_rd(pts, "ssim", "SSIM-Y"), clear_figure=True, width="stretch")
                st.dataframe(
                    pd.DataFrame(pts),
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "codec": "Bộ mã hóa",
                        "setting": "Cấu hình",
                        "kbps": st.column_config.NumberColumn("Bitrate (kbps)", format="%.1f"),
                        "psnr": st.column_config.NumberColumn("PSNR-Y (dB)", format="%.2f"),
                        "ssim": st.column_config.NumberColumn("SSIM-Y", format="%.4f"),
                    },
                )

        # Card 3: Ablation & so sánh 3 thuật toán ME
        with st.container(border=True):
            _card_header(
                "3. So sánh thuật toán ME & Ablation các khối DSP",
                "Đo trực tiếp trên cùng số frame đã chọn phía trên để thấy rõ đóng góp của từng khối kỹ thuật.",
            )
            if st.button("🧪 Chạy so sánh 3 thuật toán ME + Ablation", width="stretch"):
                sub = frames[:n_rd]
                base = replace(rcfg, rate_control="cqp")
                runs = [(f"ME: {a.upper()}", replace(base, me_algo=a)) for a in ("full", "diamond", "fft")]
                runs += [
                    ("Tắt Half-pel (FIR 6-tap)", replace(base, use_halfpel=False)),
                    ("Tắt In-loop Deblocking", replace(base, use_deblocking=False)),
                    ("Tắt phân khối P_8x8", replace(base, enable_subblock_8x8=False)),
                    ("Tắt I-frame thích nghi", replace(base, use_scene_detect=False)),
                ]
                rows: list[dict[str, Any]] = []
                bar = st.progress(0.0, text="Đang chạy thí nghiệm ablation...")
                for i, (name, c) in enumerate(runs):
                    r = run_codec(sub, c, ss.profile, debug=False)
                    p, s = quality_of(sub, r["rgb"])
                    rows.append(
                        {
                            "Cấu hình": name,
                            "Bitrate (kbps)": r["kbps"],
                            "PSNR-Y (dB)": float(np.mean(p)),
                            "SSIM-Y": float(np.mean(s)),
                            "Mã hóa (ms/f)": r["enc_s"] / len(sub) * 1000.0,
                            "FPS mã hóa": len(sub) / max(r["enc_s"], 1e-6),
                            "Zero-Drift": "✅ Khớp" if r["parity"] else "❌ Lệch",
                        }
                    )
                    bar.progress((i + 1) / len(runs), text=f"Đã xong {name} ({i + 1}/{len(runs)})")
                bar.empty()
                ss.ablation = rows

            if ss.get("ablation"):
                st.dataframe(
                    pd.DataFrame(ss.ablation),
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "Bitrate (kbps)": st.column_config.NumberColumn(format="%.1f"),
                        "PSNR-Y (dB)": st.column_config.NumberColumn(format="%.2f"),
                        "SSIM-Y": st.column_config.NumberColumn(format="%.4f"),
                        "Mã hóa (ms/f)": st.column_config.NumberColumn(format="%.1f"),
                        "FPS mã hóa": st.column_config.NumberColumn(format="%.2f"),
                    },
                )

        # Card 4: Báo cáo benchmark 4 chuỗi CIF
        with st.container(border=True):
            _card_header(
                "4. Báo cáo tổng hợp Benchmark 4 chuỗi CIF",
                "Tự nạp tệp results/benchmark_results.json (xuất từ python -m hvc.benchmark) hoặc tải lên thủ công.",
            )
            bench = None
            for json_cand in (BENCHMARK_RESULTS_JSON, BENCHMARK_JSON):
                if os.path.exists(json_cand):
                    with open(json_cand, encoding="utf-8") as f:
                        bench = json.load(f)
                    break
            up = st.file_uploader(
                "Tải lên benchmark_results.json (tùy chọn)",
                type=["json"],
                key="bench",
            )
            if up is not None:
                bench = json.load(up)
            if bench is None:
                st.caption(
                    "Chưa tìm thấy `results/benchmark_results.json`. "
                    "Chạy lệnh `python -m hvc.benchmark --auto-download --max-frames 30` để sinh báo cáo."
                )
            elif isinstance(bench, dict) and isinstance(bench.get("sequences"), list):
                table = []
                for d in bench["sequences"]:
                    table.append(
                        {
                            "Chuỗi": d.get("sequence", ""),
                            "BD-Rate Y (%)": round(float(d["bd_rate_y_pct"]), 2) if d.get("bd_rate_y_pct") is not None else None,
                            "BD-PSNR Y (dB)": round(float(d["bd_psnr_y_db"]), 3) if d.get("bd_psnr_y_db") is not None else None,
                            "BD-Rate YUV (%)": round(float(d["bd_rate_yuv_pct"]), 2) if d.get("bd_rate_yuv_pct") is not None else None,
                            "BD-PSNR YUV (dB)": round(float(d["bd_psnr_yuv_db"]), 3) if d.get("bd_psnr_yuv_db") is not None else None,
                        }
                    )
                st.dataframe(
                    pd.DataFrame(table),
                    hide_index=True,
                    width="stretch",
                    column_config={
                        "BD-Rate Y (%)": st.column_config.NumberColumn(format="%+.2f"),
                        "BD-PSNR Y (dB)": st.column_config.NumberColumn(format="%+.3f"),
                        "BD-Rate YUV (%)": st.column_config.NumberColumn(format="%+.2f"),
                        "BD-PSNR YUV (dB)": st.column_config.NumberColumn(format="%+.3f"),
                    },
                )
                seq_names = [d.get("sequence", f"seq_{i}") for i, d in enumerate(bench["sequences"])]
                if seq_names:
                    chosen = st.selectbox("Xem đường cong R–D của chuỗi benchmark", seq_names, key="bench_seq")
                    d_sel = bench["sequences"][seq_names.index(chosen)]
                    rd_pts = [
                        {
                            "codec": "Hybrid .dvid",
                            "setting": f"QP{p['param_value']}",
                            "kbps": p["bitrate_kbps"],
                            "psnr": p["psnr_y"],
                            "ssim": p["ssim_y"],
                        }
                        for p in d_sel.get("hybrid_points", [])
                    ] + [
                        {
                            "codec": "MJPEG",
                            "setting": f"Q{p['param_value']}",
                            "kbps": p["bitrate_kbps"],
                            "psnr": p["psnr_y"],
                            "ssim": p["ssim_y"],
                        }
                        for p in d_sel.get("mjpeg_points", [])
                    ]
                    if rd_pts:
                        ca, cb = st.columns(2, gap="medium")
                        with ca:
                            st.pyplot(fig_rd(rd_pts, "psnr", "PSNR-Y (dB)"), clear_figure=True, width="stretch")
                        with cb:
                            st.pyplot(fig_rd(rd_pts, "ssim", "SSIM-Y"), clear_figure=True, width="stretch")
            elif isinstance(bench, dict) and isinstance(bench.get("sequences"), dict):
                table = []
                for seq, d in bench["sequences"].items():
                    hy, jp = d.get("hybrid", []), d.get("mjpeg", [])
                    row: dict[str, Any] = {"Chuỗi": seq}
                    if len(hy) >= 4 and len(jp) >= 4:
                        bdr, bdp = bd_metrics(
                            [p["kbps"] for p in jp],
                            [p["psnr"] for p in jp],
                            [p["kbps"] for p in hy],
                            [p["psnr"] for p in hy],
                        )
                        row.update(
                            {
                                "BD-Rate (%)": round(bdr, 2),
                                "BD-PSNR (dB)": round(bdp, 3) if bdp is not None else "N/A",
                            }
                        )
                    for k in ("search_pts", "fps"):
                        if k in d:
                            row[k] = json.dumps(d[k], ensure_ascii=False)
                    table.append(row)
                st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
            else:
                st.json(bench)
