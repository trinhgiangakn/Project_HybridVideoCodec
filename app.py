"""[TV3] Hybrid Video DSP Studio — giao diện Streamlit 3 tab.

Chạy:  streamlit run app.py   (từ thư mục Project_HybridVideoCodec/)

  Tab 1  Codec Studio & Playback      chọn nguồn + cấu hình, nén/giải mã, tải .dvid, phát 3 luồng
  Tab 2  Frame-by-Frame DSP Inspector  trường MV, bản đồ mode MB, dự đoán/phần dư, trước/sau Deblocking
  Tab 3  Rate–Distortion & Ablation    bitrate từng frame, đường R–D so với MJPEG, BD-Rate, so sánh ME

Chuỗi CIF chuẩn (*.yuv, *.y4m, *.mp4) đặt trong thư mục data/. Kết quả benchmark của TV1
(nếu có) đặt tại results/benchmark.json theo định dạng mô tả trong README_TV3.md.
"""
from __future__ import annotations

import glob
import importlib
import io
import json
import os
import tempfile
import time
import warnings
from dataclasses import replace

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from hvc.codec import DEPS, STUBBED_MODULES, HybridVideoDecoder, HybridVideoEncoder  # noqa: E402
from hvc.types import CodecConfig, MBMode  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
BENCHMARK_JSON = os.path.join(ROOT, "results", "benchmark.json")
SYNTH = "__synthetic__"

# Bảng màu (đã kiểm tra tách biệt cho người mù màu): xanh = Hybrid / P, cam = MJPEG / I / Intra
C_HYB, C_MJPEG, C_AQUA = "#257de0", "#f47230", "#00b894"
C_INK, C_INK2, C_GRID, C_SKIP = "#191919", "#666666", "#e6e6e6", "#c9c9c9"
MODE_GROUPS = [("SKIP", C_SKIP), ("Inter 16×16", C_HYB), ("Inter 8×8", C_AQUA), ("Intra", C_MJPEG)]
MODE_TO_GROUP = {MBMode.P_SKIP: 0, MBMode.P_16x16: 1, MBMode.P_8x8: 2,
                 MBMode.I_16x16: 3, MBMode.I_8x8: 3, MBMode.P_INTRA: 3}
DIVERGING = LinearSegmentedColormap.from_list("res", ["#1757ac", "#84b9f3", "#efefef", "#f39a9a", "#c42f30"])


# =============================================================================
# Tiện ích dữ liệu
# =============================================================================
def _try_import(name):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError:
        return None


def list_data_files() -> list[str]:
    files = []
    for ext in ("*.yuv", "*.y4m", "*.mp4", "*.mov", "*.avi", "*.mkv"):
        files += glob.glob(os.path.join(DATA_DIR, ext))
    return sorted(files)


def _fit16(frames: list[np.ndarray], max_h: int = 480) -> list[np.ndarray]:
    """Chuẩn hóa: chiều cao <= max_h, hai chiều chia hết cho 16."""
    h, w = frames[0].shape[:2]
    s = min(1.0, max_h / h)
    nh, nw = max(16, int(h * s) // 16 * 16), max(16, int(w * s) // 16 * 16)
    if (nh, nw) == (h, w):
        return frames
    return [cv2.resize(f, (nw, nh), interpolation=cv2.INTER_AREA) for f in frames]


def _load_file(path: str, max_frames: int) -> list[np.ndarray]:
    mod = _try_import("hvc.data_utils")
    if not hasattr(mod, "load_video_frames"):
        from hvc._dev_stubs import load_video_frames
    else:
        load_video_frames = mod.load_video_frames
    try:  # TV1: chữ ký chưa chốt trong bản kế hoạch, thử (path, max_frames=) trước
        frames = load_video_frames(path, max_frames=max_frames)
    except TypeError:
        frames = load_video_frames(path)
    if isinstance(frames, tuple) and len(frames) == 2 and isinstance(frames[0], (list, tuple)):
        frames = frames[0]
    return [np.ascontiguousarray(f[..., :3], dtype=np.uint8) for f in list(frames)[:max_frames]]


@st.cache_data(show_spinner=False)
def load_source(key: str, max_frames: int, upload_bytes: bytes | None = None) -> list[np.ndarray]:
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
    """Mã hóa lại bằng H.264 chỉ để trình duyệt phát được (số liệu đo trên frame gốc, không qua bước này)."""
    import av

    h, w = frames[0].shape[:2]
    h2, w2 = h - h % 2, w - w % 2
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as box:
        stream = box.add_stream("libx264", rate=max(1, int(round(fps))))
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


def y_plane(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    return DEPS.rgb_to_ycbcr420(rgb)[0][:h, :w]


def psnr(a, b) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else 10 * np.log10(255.0**2 / mse)


def ssim(a, b) -> float:
    from skimage.metrics import structural_similarity

    return float(structural_similarity(a, b, data_range=255, gaussian_weights=True, sigma=1.5, use_sample_covariance=False))


def quality_of(orig, rec):
    """PSNR/SSIM kênh Y, đo cùng một cách cho cả MJPEG và Hybrid (RGB -> Y)."""
    ys = [(y_plane(o), y_plane(r)) for o, r in zip(orig, rec)]
    return [psnr(a, b) for a, b in ys], [ssim(a, b) for a, b in ys]


def run_mjpeg(frames, quality):
    mod = _try_import("hvc.mjpeg_baseline")
    t0 = time.perf_counter()
    if not hasattr(mod, "encode_mjpeg"):
        from hvc._dev_stubs import encode_mjpeg

        data, rec, stats = encode_mjpeg(frames, quality)
        label = "MJPEG tạm (OpenCV JPEG)"
    else:  # TV1: encode_mjpeg(frames_ycbcr, quality, orig_shape)
        h, w = frames[0].shape[:2]
        ycc = [DEPS.rgb_to_ycbcr420(f) for f in frames]
        data, rec, stats = mod.encode_mjpeg(ycc, quality, orig_shape=(h, w))
        label = "MJPEG Lab 8 (TV1)"
    h, w = frames[0].shape[:2]
    rec = [np.asarray(r)[:h, :w, :3].astype(np.uint8) for r in rec]
    return data, rec, label, time.perf_counter() - t0


def bd_metrics(r_anchor, p_anchor, r_test, p_test):
    mod = _try_import("hvc.metrics")
    fn = getattr(mod, "compute_bd_rate_and_bd_psnr", None) if mod else None
    if fn is None:
        from hvc._dev_stubs import compute_bd_rate_and_bd_psnr as fn
    return fn(r_anchor, p_anchor, r_test, p_test)


def run_codec(frames, cfg: CodecConfig, profile: str, progress=None, debug=True) -> dict:
    enc = HybridVideoEncoder(cfg, bitstream_profile=profile, collect_debug=debug)
    data, enc_infos = enc.encode(frames, progress=progress)
    dec = HybridVideoDecoder(collect_debug=debug)
    rgb, dec_infos = dec.decode(data)
    parity = len(enc.recon_frames) == len(dec.decoded_frames) and all(
        np.array_equal(a, b) for e, d in zip(enc.recon_frames, dec.decoded_frames) for a, b in zip(e, d)
    )
    n = len(frames)
    return dict(data=data, enc_infos=enc_infos, rgb=rgb, parity=parity, stats=enc.stats,
                enc_s=enc.stats["encode_seconds"], dec_s=dec.stats["decode_seconds"],
                kbps=len(data) * 8 * cfg.fps / n / 1000)


# =============================================================================
# Vẽ biểu đồ
# =============================================================================
def _style(ax, title=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C_GRID)
    ax.tick_params(colors=C_INK2, labelsize=9)
    ax.grid(True, color=C_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=11, color=C_INK)


def _img_ax(ax, title):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", fontsize=11, color=C_INK)


def fig_mv_field(y, info, gain):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(y, cmap="gray", vmin=0, vmax=255)
    xs, ys, us, vs = [], [], [], []
    for r in range(info.mb_modes.shape[0]):
        for c in range(info.mb_modes.shape[1]):
            if MBMode(int(info.mb_modes[r, c])) in (MBMode.I_16x16, MBMode.I_8x8, MBMode.P_INTRA):
                continue
            # 1 mũi tên cho mỗi MB 16x16 / SKIP, 4 mũi tên cho MB P_8x8
            subs = ((0, 0, 4), (0, 8, 4), (8, 0, 4), (8, 8, 4)) if int(info.mb_modes[r, c]) == MBMode.P_8x8 else ((0, 0, 8),)
            for k, (dr, dc, off) in enumerate(subs):
                mx, my = info.mv_field[r, c, k]
                if mx or my:
                    xs.append(c * 16 + dc + off)
                    ys.append(r * 16 + dr + off)
                    us.append(mx / 2 * gain)
                    vs.append(my / 2 * gain)
    if xs:
        ax.quiver(xs, ys, us, vs, angles="xy", scale_units="xy", scale=1, color=C_HYB, width=0.004,
                  headwidth=4, headlength=4)
    ax.set_xlim(0, y.shape[1])
    ax.set_ylim(y.shape[0], 0)
    _img_ax(ax, f"Trường vector chuyển động (phóng đại ×{gain})")
    fig.tight_layout()
    return fig


def fig_mode_map(y, info):
    groups = np.vectorize(lambda m: MODE_TO_GROUP[MBMode(int(m))])(info.mb_modes)
    up = np.kron(groups, np.ones((16, 16), dtype=int))[: y.shape[0], : y.shape[1]]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(y, cmap="gray", vmin=0, vmax=255)
    ax.imshow(up, cmap=ListedColormap([c for _, c in MODE_GROUPS]), vmin=-0.5, vmax=3.5, alpha=0.5, interpolation="nearest")
    for k in range(0, y.shape[1] + 1, 16):
        ax.axvline(k - 0.5, color="white", linewidth=0.4)
    for k in range(0, y.shape[0] + 1, 16):
        ax.axhline(k - 0.5, color="white", linewidth=0.4)
    counts = np.bincount(groups.ravel(), minlength=4)
    ax.legend(handles=[Patch(facecolor=c, label=f"{n} ({counts[i]})") for i, (n, c) in enumerate(MODE_GROUPS)],
              loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4, frameon=False, fontsize=9)
    _img_ax(ax, "Bản đồ chế độ Macroblock")
    fig.tight_layout()
    return fig


def fig_pred_residual(info, h, w):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(info.pred_y[:h, :w], cmap="gray", vmin=0, vmax=255)
    _img_ax(axes[0], "Khung dự đoán pred_y")
    res = info.residual_y[:h, :w].astype(np.float64)
    lim = max(8.0, float(np.percentile(np.abs(res), 99.5)))
    im = axes[1].imshow(res, cmap=DIVERGING, vmin=-lim, vmax=lim)
    _img_ax(axes[1], "Phần dư residual_y = gốc − dự đoán")
    cb = fig.colorbar(im, ax=axes[1], fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=8, colors=C_INK2)
    cb.outline.set_visible(False)
    fig.tight_layout()
    return fig


def fig_deblock_zoom(info, cy, cx, size=48):
    pre, post = info.pre_dbf_y, info.post_dbf_y
    y0, x0 = max(0, cy - size // 2), max(0, cx - size // 2)
    sl = (slice(y0, y0 + size), slice(x0, x0 + size))
    diff = post[sl].astype(np.int16) - pre[sl].astype(np.int16)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    for ax, img, t in ((axes[0], pre[sl], "Trước Deblocking"), (axes[1], post[sl], "Sau Deblocking")):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        for k in range((4 - x0 % 4) % 4, img.shape[1], 4):
            ax.axvline(k - 0.5, color=C_MJPEG if (x0 + k) % 16 == 0 else C_GRID, linewidth=0.5, alpha=0.7)
        _img_ax(ax, t)
    lim = max(1, int(np.abs(diff).max()))
    im = axes[2].imshow(diff, cmap=DIVERGING, vmin=-lim, vmax=lim, interpolation="nearest")
    _img_ax(axes[2], f"Sau − trước (tối đa ±{lim})")
    cb = fig.colorbar(im, ax=axes[2], fraction=0.045, pad=0.02)
    cb.ax.tick_params(labelsize=8, colors=C_INK2)
    cb.outline.set_visible(False)
    fig.tight_layout()
    return fig


def fig_bits_per_frame(infos, fps):
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    x = np.arange(len(infos))
    kbit = np.array([i.bytes_used * 8 / 1000 for i in infos])
    is_i = np.array([i.frame_type == "I" for i in infos])
    ax.bar(x[~is_i], kbit[~is_i], color=C_HYB, width=0.8, label="P-frame")
    ax.bar(x[is_i], kbit[is_i], color=C_MJPEG, width=0.8, label="I-frame")
    avg = kbit.mean() * fps
    ax.set_xlabel("Frame", color=C_INK2, fontsize=9)
    ax.set_ylabel("kbit / frame", color=C_INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    _style(ax, f"Số bit từng frame (trung bình {avg:.0f} kbps)")
    fig.tight_layout()
    return fig


def fig_quality_per_frame(p_hyb, p_jpg):
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    x = np.arange(len(p_hyb))
    ax.plot(x, p_jpg, color=C_MJPEG, linewidth=2, label="MJPEG")
    ax.plot(x, p_hyb, color=C_HYB, linewidth=2, label="Hybrid .dvid")
    ax.set_xlabel("Frame", color=C_INK2, fontsize=9)
    ax.set_ylabel("PSNR-Y (dB)", color=C_INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=9)
    _style(ax, "PSNR-Y từng frame")
    fig.tight_layout()
    return fig


def fig_rd(points, metric, ylabel):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for name, color in (("MJPEG", C_MJPEG), ("Hybrid .dvid", C_HYB)):
        pts = sorted((p for p in points if p["codec"] == name), key=lambda p: p["kbps"])
        xs, ys = [p["kbps"] for p in pts], [p[metric] for p in pts]
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=7, markeredgecolor="white",
                markeredgewidth=1.5, label=name)
        ax.annotate(name, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", fontsize=9,
                    color=C_INK, va="center")
    ax.set_xlabel("Bitrate (kbps, thang log)", color=C_INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=C_INK2, fontsize=9)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    _style(ax, f"Đường cong R–D: {ylabel} theo bitrate")
    fig.tight_layout()
    return fig


# =============================================================================
# Giao diện
# =============================================================================
st.set_page_config(page_title="Hybrid Video DSP Studio", layout="wide")
st.title("Hybrid H.264-lite Video DSP Studio")
if STUBBED_MODULES:
    st.caption("Đang dùng hàm tạm (hvc/_dev_stubs.py) cho: " + ", ".join(STUBBED_MODULES)
               + ". Kết quả sẽ thay đổi khi TV1/TV2 merge module thật.")
ss = st.session_state
tab1, tab2, tab3 = st.tabs(["1 · Codec Studio & Playback", "2 · Frame-by-Frame DSP Inspector",
                            "3 · Rate–Distortion & Ablation Lab"])

# -----------------------------------------------------------------------------
# Tab 1
# -----------------------------------------------------------------------------
with tab1:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Nguồn video")
        files = list_data_files()
        src_kind = st.radio("Nguồn", ["Chuỗi CIF có sẵn", "Upload video", "Chuỗi tổng hợp (demo)"],
                            index=0 if files else 2, horizontal=False)
        upload = None
        key = SYNTH
        if src_kind == "Chuỗi CIF có sẵn":
            if files:
                key = st.selectbox("Chuỗi", files, format_func=os.path.basename)
            else:
                st.warning(f"Chưa có tệp nào trong {DATA_DIR}. Đang dùng chuỗi tổng hợp.")
        elif src_kind == "Upload video":
            up = st.file_uploader("Video MP4 (tự thu về cao ≤ 480p, chia hết cho 16)", type=["mp4", "mov", "avi", "mkv"])
            if up is not None:
                key, upload = up.name, up.getvalue()
            else:
                st.info("Chưa chọn tệp, đang dùng chuỗi tổng hợp.")
        max_frames = st.slider("Số frame tối đa", 4, 90, 30 if upload is None else 60, step=1)
    with c2:
        st.subheader("Cấu hình codec")
        me_algo = st.selectbox("Thuật toán ước lượng chuyển động", ["diamond", "full", "fft"],
                               format_func={"diamond": "Diamond Search", "full": "Full Search",
                                            "fft": "2D-FFT Phase Correlation"}.get)
        rc_mode = st.radio("Điều khiển tốc độ", ["cqp", "cbr"], horizontal=True,
                           format_func={"cqp": "CQP (QP cố định)", "cbr": "CBR (bitrate mục tiêu)"}.get)
        qp = st.slider("QP", 6, 48, 26)
        target = st.number_input("Bitrate mục tiêu (kbps, cho CBR)", 50.0, 5000.0, 400.0, step=50.0,
                                 disabled=rc_mode == "cqp")
        gop = st.slider("GOP size", 1, 60, 15)
        search_range = st.slider("Phạm vi tìm kiếm (± pixel)", 4, 32, 16, step=4)
    with c3:
        st.subheader("Khối DSP & đối chứng")
        use_halfpel = st.toggle("Nội suy Half-pel (FIR 6-tap)", value=True)
        use_dbf = st.toggle("In-loop Deblocking", value=True)
        use_8x8 = st.toggle("Chế độ P_8x8", value=True)
        use_scene = st.toggle("I-frame thích nghi (phát hiện đổi cảnh)", value=True)
        profile = st.selectbox("Định dạng bitstream", ["optimized", "plan"],
                               format_func={"optimized": "Tối ưu (bảng Huffman gọn)",
                                            "plan": "Đúng bản kế hoạch"}.get)
        mjpeg_q = st.slider("Chất lượng MJPEG đối chứng", 5, 95, 75)
        run = st.button("Mã hóa & giải mã", type="primary")

    cfg = CodecConfig(gop_size=gop, qp=qp, rate_control=rc_mode, target_bitrate_kbps=float(target), fps=30.0,
                      me_algo=me_algo, search_range=search_range, use_halfpel=use_halfpel,
                      use_deblocking=use_dbf, use_scene_detect=use_scene, enable_subblock_8x8=use_8x8)

    if run:
        with st.spinner("Đang đọc video..."):
            frames = load_source(key, max_frames, upload)
        bar = st.progress(0.0, text="Đang mã hóa Hybrid .dvid...")
        res = run_codec(frames, cfg, profile, progress=lambda i, n: bar.progress(i / n, text=f"Mã hóa frame {i}/{n}"))
        bar.progress(1.0, text="Đang chạy MJPEG đối chứng và đo chất lượng...")
        m_data, m_rec, m_label, m_time = run_mjpeg(frames, mjpeg_q)
        res["psnr"], res["ssim"] = quality_of(frames, res["rgb"])
        m_psnr, m_ssim = quality_of(frames, m_rec)
        bar.empty()
        ss.update(frames=frames, cfg=cfg, profile=profile, res=res, rd=None, ablation=None,
                  mjpeg=dict(data=m_data, rec=m_rec, label=m_label, time=m_time, psnr=m_psnr, ssim=m_ssim,
                             kbps=len(m_data) * 8 * cfg.fps / len(frames) / 1000),
                  videos=None)

    if ss.get("res"):
        res, mj, frames, rcfg = ss.res, ss.mjpeg, ss.frames, ss.cfg
        h, w = frames[0].shape[:2]
        raw = w * h * 1.5 * len(frames)
        if res["parity"]:
            st.success(f"Zero-Drift: DPB của Encoder khớp 100% đầu ra Decoder trên Y, Cb, Cr ({len(frames)} frame).")
        else:
            st.error("Phát hiện drift: DPB của Encoder khác đầu ra Decoder!")
        st.download_button("Tải tệp .dvid", res["data"], file_name="output.dvid", mime="application/octet-stream")

        if ss.get("videos") is None:
            with st.spinner("Đang chuẩn bị video để phát..."):
                ss.videos = [frames_to_mp4(v, rcfg.fps) for v in (frames, mj["rec"], res["rgb"])]
        v1, v2, v3 = st.columns(3)
        for col, title, vid in zip((v1, v2, v3), ("Gốc", mj["label"], "Hybrid .dvid"), ss.videos):
            with col:
                st.markdown(f"**{title}**")
                st.video(vid)
        st.caption("Video phát trên trình duyệt được mã hóa lại H.264 chất lượng cao; mọi số liệu đo trên frame gốc.")

        rows = [("MJPEG", mj["kbps"], raw / len(mj["data"]), np.mean(mj["psnr"]), np.mean(mj["ssim"]), mj["time"], None),
                ("Hybrid .dvid", res["kbps"], raw / len(res["data"]), np.mean(res["psnr"]), np.mean(res["ssim"]),
                 res["enc_s"], res["dec_s"])]
        for name, kbps, ratio, p, s, te, td in rows:
            cols = st.columns(6)
            cols[0].markdown(f"**{name}**")
            is_h = name.startswith("Hybrid")
            cols[1].metric("Bitrate", f"{kbps:.0f} kbps",
                           f"{(kbps / mj['kbps'] - 1) * 100:+.1f}% so với MJPEG" if is_h else None, delta_color="inverse")
            cols[2].metric("Tỉ số nén", f"{ratio:.1f} : 1")
            cols[3].metric("PSNR-Y", f"{p:.2f} dB", f"{p - np.mean(mj['psnr']):+.2f} dB" if is_h else None)
            cols[4].metric("SSIM-Y", f"{s:.4f}")
            cols[5].metric("Thời gian", f"mã {te:.2f} s" + (f" · giải {td:.2f} s" if td is not None else ""))
    else:
        st.info("Chọn nguồn và cấu hình rồi bấm **Mã hóa & giải mã**.")

# -----------------------------------------------------------------------------
# Tab 2
# -----------------------------------------------------------------------------
with tab2:
    if not ss.get("res"):
        st.info("Chạy mã hóa ở Tab 1 trước.")
    else:
        res, frames = ss.res, ss.frames
        infos = res["enc_infos"]
        h, w = frames[0].shape[:2]
        idx = st.slider("frame_idx", 0, len(infos) - 1, min(1, len(infos) - 1))
        info = infos[idx]
        st.markdown(f"Frame **{idx}** · loại **{info.frame_type}** · QP **{info.qp_used}** · "
                    f"{info.bytes_used:,} byte · PSNR-Y {info.psnr_y:.2f} dB · SSIM-Y {info.ssim_y:.4f}")
        y = y_plane(frames[idx])
        a, b = st.columns(2)
        with a:
            gain = st.select_slider("Phóng đại vector", [1, 2, 4, 8], value=2)
            st.pyplot(fig_mv_field(y, info, gain), clear_figure=True)
        with b:
            st.markdown("&nbsp;", unsafe_allow_html=True)
            st.pyplot(fig_mode_map(y, info), clear_figure=True)
        st.pyplot(fig_pred_residual(info, h, w), clear_figure=True)
        st.markdown("**So sánh vùng phóng to Trước vs Sau In-loop Deblocking** "
                    "(vạch cam = biên Macroblock, vạch xám = biên khối 4×4)")
        diff = np.abs(info.post_dbf_y.astype(np.int16) - info.pre_dbf_y.astype(np.int16))
        auto_y, auto_x = np.unravel_index(int(np.argmax(cv2.blur(diff.astype(np.float32), (24, 24)))), diff.shape)
        z1, z2 = st.columns(2)
        cy = z1.slider("Tâm vùng (hàng)", 0, info.post_dbf_y.shape[0] - 1, int(auto_y))
        cx = z2.slider("Tâm vùng (cột)", 0, info.post_dbf_y.shape[1] - 1, int(auto_x))
        st.pyplot(fig_deblock_zoom(info, cy, cx), clear_figure=True)
        if not ss.cfg.use_deblocking:
            st.caption("Deblocking đang tắt nên hai ảnh giống nhau.")

# -----------------------------------------------------------------------------
# Tab 3
# -----------------------------------------------------------------------------
with tab3:
    if not ss.get("res"):
        st.info("Chạy mã hóa ở Tab 1 trước.")
    else:
        res, mj, frames, rcfg = ss.res, ss.mjpeg, ss.frames, ss.cfg
        a, b = st.columns(2)
        with a:
            st.pyplot(fig_bits_per_frame(res["enc_infos"], rcfg.fps), clear_figure=True)
        with b:
            st.pyplot(fig_quality_per_frame(res["psnr"], mj["psnr"]), clear_figure=True)

        st.subheader("Đường cong Rate–Distortion so với MJPEG")
        n_rd = st.slider("Số frame dùng cho quét R–D và ablation", 4, len(frames), min(15, len(frames)))
        if st.button("Chạy quét R–D (QP 20/26/32/38 và MJPEG quality 30/50/70/90)"):
            sub = frames[:n_rd]
            pts = []
            bar = st.progress(0.0)
            for i, q in enumerate((20, 26, 32, 38)):
                r = run_codec(sub, replace(rcfg, qp=q, rate_control="cqp"), ss.profile, debug=False)
                p, s = quality_of(sub, r["rgb"])
                pts.append(dict(codec="Hybrid .dvid", setting=f"QP {q}", kbps=r["kbps"], psnr=np.mean(p), ssim=np.mean(s)))
                bar.progress((i + 1) / 8)
            for i, q in enumerate((30, 50, 70, 90)):
                d, rec, _, _ = run_mjpeg(sub, q)
                p, s = quality_of(sub, rec)
                pts.append(dict(codec="MJPEG", setting=f"quality {q}", kbps=len(d) * 8 * rcfg.fps / len(sub) / 1000,
                                psnr=np.mean(p), ssim=np.mean(s)))
                bar.progress((i + 5) / 8)
            bar.empty()
            ss.rd = pts
        if ss.get("rd"):
            pts = ss.rd
            hy = [p for p in pts if p["codec"] == "Hybrid .dvid"]
            jp = [p for p in pts if p["codec"] == "MJPEG"]
            try:
                bdr, bdp = bd_metrics([p["kbps"] for p in jp], [p["psnr"] for p in jp],
                                      [p["kbps"] for p in hy], [p["psnr"] for p in hy])
                m1, m2 = st.columns(2)
                m1.metric("BD-Rate (Hybrid so với MJPEG)", f"{bdr:+.1f} %", help="Âm = tiết kiệm bit ở cùng PSNR")
                m2.metric("BD-PSNR", f"{bdp:+.2f} dB", help="Dương = chất lượng cao hơn ở cùng bitrate")
            except Exception as e:  # dải PSNR không chồng lấn
                st.warning(f"Không tính được BD-Rate: {e}")
            a, b = st.columns(2)
            with a:
                st.pyplot(fig_rd(pts, "psnr", "PSNR-Y (dB)"), clear_figure=True)
            with b:
                st.pyplot(fig_rd(pts, "ssim", "SSIM-Y"), clear_figure=True)
            st.dataframe(pd.DataFrame(pts).round(3), hide_index=True)

        st.subheader("So sánh thuật toán ME và Ablation các khối DSP")
        if st.button("Chạy so sánh (3 thuật toán ME + tắt lần lượt từng khối)"):
            sub = frames[:n_rd]
            base = replace(rcfg, rate_control="cqp")
            runs = [(f"ME: {a}", replace(base, me_algo=a)) for a in ("full", "diamond", "fft")]
            runs += [("Tắt Half-pel", replace(base, use_halfpel=False)),
                     ("Tắt Deblocking", replace(base, use_deblocking=False)),
                     ("Tắt P_8x8", replace(base, enable_subblock_8x8=False)),
                     ("Tắt I-frame thích nghi", replace(base, use_scene_detect=False))]
            rows = []
            bar = st.progress(0.0)
            for i, (name, c) in enumerate(runs):
                r = run_codec(sub, c, ss.profile, debug=False)
                p, s = quality_of(sub, r["rgb"])
                rows.append({"Cấu hình": name, "kbps": r["kbps"], "PSNR-Y (dB)": np.mean(p), "SSIM-Y": np.mean(s),
                             "Mã hóa (ms/frame)": r["enc_s"] / len(sub) * 1000, "FPS mã hóa": len(sub) / r["enc_s"],
                             "Zero-Drift": "khớp" if r["parity"] else "LỆCH"})
                bar.progress((i + 1) / len(runs))
            bar.empty()
            ss.ablation = rows
        if ss.get("ablation"):
            st.dataframe(pd.DataFrame(ss.ablation).round(3), hide_index=True)
            st.caption("Số điểm kiểm tra SAD (search_pts) của từng thuật toán lấy từ benchmark của TV1/TV2 bên dưới.")

        st.subheader("Kết quả benchmark 4 chuỗi CIF (TV1)")
        bench = None
        if os.path.exists(BENCHMARK_JSON):
            with open(BENCHMARK_JSON, encoding="utf-8") as f:
                bench = json.load(f)
        up = st.file_uploader("Hoặc tải lên benchmark.json", type=["json"], key="bench")
        if up is not None:
            bench = json.load(up)
        if bench is None:
            st.caption("Chưa có results/benchmark.json.")
        elif isinstance(bench, dict) and "sequences" in bench:
            table = []
            for seq, d in bench["sequences"].items():
                hy, jp = d.get("hybrid", []), d.get("mjpeg", [])
                row = {"Chuỗi": seq}
                if len(hy) >= 4 and len(jp) >= 4:
                    bdr, bdp = bd_metrics([p["kbps"] for p in jp], [p["psnr"] for p in jp],
                                          [p["kbps"] for p in hy], [p["psnr"] for p in hy])
                    row.update({"BD-Rate (%)": round(bdr, 2), "BD-PSNR (dB)": round(bdp, 3)})
                for k in ("search_pts", "fps"):
                    if k in d:
                        row[k] = json.dumps(d[k], ensure_ascii=False)
                table.append(row)
            st.dataframe(pd.DataFrame(table), hide_index=True)
        else:
            st.json(bench)
