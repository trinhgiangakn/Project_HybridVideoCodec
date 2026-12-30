"""Module chạy đối chứng hiệu năng (R--D, BD-Rate, tốc độ và ablation) giữa MJPEG và Hybrid."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
import time
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from hvc.color_io import rgb_to_ycbcr420
from hvc.data_utils import (
    download_cif_sequence,
    generate_synthetic_video,
    load_video_frames,
)
from hvc.metrics import (
    compute_bd_rate,
    compute_bd_rate_and_bd_psnr,
    compute_bitrate_kbps,
    compute_psnr,
    compute_ssim,
    compute_yuv_psnr,
)
from hvc.mjpeg_baseline import decode_mjpeg, encode_mjpeg
from hvc.types import CodecConfig, FrameDebugInfo

DEFAULT_CIF_SEQUENCES: tuple[str, ...] = ("foreman", "akiyo", "mobile", "coastguard")
DEFAULT_HYBRID_QPS: tuple[int, ...] = (20, 26, 32, 38)
DEFAULT_MJPEG_QUALITIES: tuple[int, ...] = (15, 35, 60, 85)

_CSV_FIELDS: tuple[str, ...] = (
    "sequence",
    "codec",
    "variant",
    "param_name",
    "param_value",
    "num_frames",
    "fps",
    "width",
    "height",
    "total_bytes",
    "raw_bytes",
    "bitrate_kbps",
    "compression_ratio",
    "psnr_y",
    "psnr_cb",
    "psnr_cr",
    "psnr_yuv",
    "psnr_rgb",
    "ssim_y",
    "ssim_rgb",
    "encode_time_sec",
    "decode_time_sec",
    "encode_fps",
    "decode_fps",
    "dpb_parity_ok",
    "bd_rate_y_pct",
    "bd_psnr_y_db",
    "bd_rate_yuv_pct",
    "bd_psnr_yuv_db",
)


@dataclass
class RDPointResult:
    """Kết quả đo lường một điểm làm việc Rate--Distortion của một bộ mã hóa.

    Attributes:
        sequence: Tên chuỗi video đánh giá.
        codec: Tên bộ mã hóa (``"mjpeg"`` hoặc ``"hybrid"``).
        variant: Tên biến thể cấu hình (ví dụ ``"mjpeg"``, ``"hybrid"``, ``"diamond_no_dbf"``).
        param_name: Tên tham số chất lượng chính (``"quality"`` hoặc ``"qp"``).
        param_value: Giá trị tham số chất lượng đã dùng.
        num_frames: Tổng số khung hình đã mã hóa và giải mã.
        fps: Tốc độ khung hình của chuỗi gốc.
        width: Chiều rộng gốc của khung hình (pixel).
        height: Chiều cao gốc của khung hình (pixel).
        total_bytes: Tổng kích thước luồng nhị phân thực tế trên đĩa (byte).
        raw_bytes: Tổng dung lượng thô YCbCr 4:2:0 của chuỗi (byte).
        bitrate_kbps: Tốc độ bit trung bình (kbps, cơ số 1000).
        compression_ratio: Tỉ số nén ``raw_bytes / total_bytes``.
        psnr_y: PSNR trung bình kênh độ chói Y (dB).
        psnr_cb: PSNR trung bình kênh sắc độ Cb (dB).
        psnr_cr: PSNR trung bình kênh sắc độ Cr (dB).
        psnr_yuv: PSNR trọng số ITU ``(6*Y + Cb + Cr) / 8`` trung bình (dB).
        psnr_rgb: PSNR trung bình trên ảnh RGB tái tạo (dB).
        ssim_y: SSIM trung bình kênh độ chói Y.
        ssim_rgb: SSIM trung bình trên ảnh RGB tái tạo.
        encode_time_sec: Thời gian mã hóa toàn chuỗi (giây).
        decode_time_sec: Thời gian giải mã độc lập toàn chuỗi (giây).
        encode_fps: Tốc độ mã hóa trung bình (khung/giây).
        decode_fps: Tốc độ giải mã trung bình (khung/giây).
        bytes_per_frame: Danh sách số byte tương ứng từng khung hình.
        psnr_y_per_frame: Danh sách PSNR kênh Y của từng khung hình (dB).
        ssim_y_per_frame: Danh sách SSIM kênh Y của từng khung hình.
        dpb_parity_ok: Kết quả khớp bit DPB Encoder--Decoder (``None`` với MJPEG).
        extra: Siêu dữ liệu bổ sung (ví dụ ``header_bytes``, thống kê chế độ MB).
    """

    sequence: str
    codec: str
    variant: str
    param_name: str
    param_value: int
    num_frames: int
    fps: float
    width: int
    height: int
    total_bytes: int
    raw_bytes: int
    bitrate_kbps: float
    compression_ratio: float
    psnr_y: float
    psnr_cb: float
    psnr_cr: float
    psnr_yuv: float
    psnr_rgb: float
    ssim_y: float
    ssim_rgb: float
    encode_time_sec: float
    decode_time_sec: float
    encode_fps: float
    decode_fps: float
    bytes_per_frame: list[int]
    psnr_y_per_frame: list[float]
    ssim_y_per_frame: list[float]
    dpb_parity_ok: Optional[bool] = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Chuyển đổi bản ghi kết quả điểm R--D sang từ điển tuần tự hóa được JSON.

        Returns:
            Từ điển chứa toàn bộ các trường số liệu của điểm đo R--D.
        """
        return {
            "sequence": self.sequence,
            "codec": self.codec,
            "variant": self.variant,
            "param_name": self.param_name,
            "param_value": self.param_value,
            "num_frames": self.num_frames,
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
            "total_bytes": self.total_bytes,
            "raw_bytes": self.raw_bytes,
            "bitrate_kbps": self.bitrate_kbps,
            "compression_ratio": self.compression_ratio,
            "psnr_y": self.psnr_y,
            "psnr_cb": self.psnr_cb,
            "psnr_cr": self.psnr_cr,
            "psnr_yuv": self.psnr_yuv,
            "psnr_rgb": self.psnr_rgb,
            "ssim_y": self.ssim_y,
            "ssim_rgb": self.ssim_rgb,
            "encode_time_sec": self.encode_time_sec,
            "decode_time_sec": self.decode_time_sec,
            "encode_fps": self.encode_fps,
            "decode_fps": self.decode_fps,
            "bytes_per_frame": list(self.bytes_per_frame),
            "psnr_y_per_frame": list(self.psnr_y_per_frame),
            "ssim_y_per_frame": list(self.ssim_y_per_frame),
            "dpb_parity_ok": self.dpb_parity_ok,
            "extra": dict(self.extra),
        }


@dataclass
class SequenceBenchmarkResult:
    """Tổng hợp kết quả đối chứng R--D và chỉ số Bjøntegaard cho một chuỗi video.

    Attributes:
        sequence: Tên chuỗi video.
        num_frames: Số khung hình đã đánh giá.
        fps: Tốc độ khung hình (khung/giây).
        width: Chiều rộng gốc (pixel).
        height: Chiều cao gốc (pixel).
        mjpeg_points: Danh sách điểm đo của mô hình đối chứng MJPEG.
        hybrid_points: Danh sách điểm đo của bộ mã hóa Hybrid.
        bd_rate_y_pct: BD-Rate theo PSNR kênh Y (âm nghĩa là tiết kiệm bitrate).
        bd_psnr_y_db: BD-PSNR theo kênh Y (dương nghĩa là cải thiện chất lượng).
        bd_rate_yuv_pct: BD-Rate theo PSNR trọng số YUV.
        bd_psnr_yuv_db: BD-PSNR theo trọng số YUV.
        bd_note: Ghi chú khi không thể tính BD-Rate/BD-PSNR (ví dụ thiếu điểm hoặc không giao nhau).
    """

    sequence: str
    num_frames: int
    fps: float
    width: int
    height: int
    mjpeg_points: list[RDPointResult] = field(default_factory=list)
    hybrid_points: list[RDPointResult] = field(default_factory=list)
    bd_rate_y_pct: Optional[float] = None
    bd_psnr_y_db: Optional[float] = None
    bd_rate_yuv_pct: Optional[float] = None
    bd_psnr_yuv_db: Optional[float] = None
    bd_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Chuyển đổi toàn bộ kết quả đối chứng chuỗi sang từ điển tuần tự hóa được JSON.

        Returns:
            Từ điển gồm siêu dữ liệu chuỗi, chỉ số Bjøntegaard và các điểm đo con.
        """
        return {
            "sequence": self.sequence,
            "num_frames": self.num_frames,
            "fps": self.fps,
            "width": self.width,
            "height": self.height,
            "bd_rate_y_pct": self.bd_rate_y_pct,
            "bd_psnr_y_db": self.bd_psnr_y_db,
            "bd_rate_yuv_pct": self.bd_rate_yuv_pct,
            "bd_psnr_yuv_db": self.bd_psnr_yuv_db,
            "bd_note": self.bd_note,
            "mjpeg_points": [pt.to_dict() for pt in self.mjpeg_points],
            "hybrid_points": [pt.to_dict() for pt in self.hybrid_points],
        }


def _validate_frames(
    frames_rgb: Sequence[np.ndarray],
    fps: float,
) -> tuple[int, int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Kiểm tra danh sách khung hình RGB và chuyển sẵn sang không gian màu YCbCr 4:2:0.

    Args:
        frames_rgb: Chuỗi khung hình RGB ``(H, W, 3)`` kiểu ``uint8``.
        fps: Tốc độ khung hình dương (khung/giây).

    Returns:
        Bộ ba ``(orig_h, orig_w, orig_ycbcr)``, trong đó ``orig_ycbcr`` là danh sách
        bộ ``(y, cb, cr)`` đã đệm biên bội số 16.

    Raises:
        ValueError: Nếu chuỗi rỗng, ``fps <= 0``, sai ``dtype`` hoặc khung hình lệch kích thước.
    """
    if not frames_rgb:
        raise ValueError("Danh sách frames_rgb không được rỗng.")
    if fps <= 0.0:
        raise ValueError(f"fps phải lớn hơn 0, nhận được {fps}.")

    first = frames_rgb[0]
    if first.ndim != 3 or first.shape[2] != 3:
        raise ValueError(f"Khung hình phải có shape (H, W, 3), nhận được {first.shape}.")
    if first.dtype != np.uint8:
        raise ValueError(f"Khung hình RGB phải có dtype uint8, nhận được {first.dtype}.")

    orig_h, orig_w = int(first.shape[0]), int(first.shape[1])
    orig_ycbcr: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for idx, frame in enumerate(frames_rgb):
        if frame.shape != (orig_h, orig_w, 3):
            raise ValueError(
                f"Khung hình #{idx} có shape {frame.shape}, khác khung đầu ({orig_h}, {orig_w}, 3)."
            )
        if frame.dtype != np.uint8:
            raise ValueError(f"Khung hình #{idx} phải có dtype uint8, nhận được {frame.dtype}.")
        orig_ycbcr.append(rgb_to_ycbcr420(frame))

    return orig_h, orig_w, orig_ycbcr


def _raw_yuv420_bytes(num_frames: int, padded_h: int, padded_w: int) -> int:
    """Tính tổng dung lượng thô chưa nén của chuỗi video ở định dạng YCbCr 4:2:0.

    Args:
        num_frames: Tổng số khung hình.
        padded_h: Chiều cao mặt phẳng Y đã căn chỉnh bội số 16.
        padded_w: Chiều rộng mặt phẳng Y đã căn chỉnh bội số 16.

    Returns:
        Tổng số byte thô tương đương ``num_frames * (padded_h * padded_w * 3 // 2)``.
    """
    return int(num_frames * (padded_h * padded_w * 3 // 2))


def _safe_fps(num_frames: int, elapsed_sec: float) -> float:
    """Tính tốc độ xử lý trung bình (FPS) và tránh chia cho 0 khi thời gian đo quá nhỏ.

    Args:
        num_frames: Tổng số khung hình đã xử lý.
        elapsed_sec: Thời gian thực thi tính bằng giây.

    Returns:
        Tốc độ xử lý FPS; trả ``float("inf")`` nếu ``elapsed_sec <= 0``.
    """
    if elapsed_sec <= 0.0:
        return float("inf")
    return float(num_frames / elapsed_sec)


def _evaluate_reconstructed_frames(
    orig_rgb: Sequence[np.ndarray],
    orig_ycbcr: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    rec_rgb: Sequence[np.ndarray],
) -> dict[str, Any]:
    """Đánh giá đối xứng các chỉ số PSNR và SSIM giữa chuỗi gốc và chuỗi tái tạo.

    Mọi bộ mã hóa đều được quy đổi lại từ khung RGB tái tạo về YCbCr 4:2:0 để
    đảm bảo phép đo PSNR Y/Cb/Cr/YUV và SSIM Y hoàn toàn công bằng.

    Args:
        orig_rgb: Danh sách khung hình RGB gốc ``uint8``.
        orig_ycbcr: Danh sách bộ ``(y, cb, cr)`` gốc tương ứng ``orig_rgb``.
        rec_rgb: Danh sách khung hình RGB tái tạo từ bộ giải mã độc lập.

    Returns:
        Từ điển chứa giá trị trung bình ``psnr_y``, ``psnr_cb``, ``psnr_cr``, ``psnr_yuv``,
        ``psnr_rgb``, ``ssim_y``, ``ssim_rgb`` cùng hai chuỗi theo khung hình
        ``psnr_y_per_frame`` và ``ssim_y_per_frame``.

    Raises:
        ValueError: Nếu số lượng hoặc kích thước khung hình tái tạo không khớp bản gốc.
    """
    if len(rec_rgb) != len(orig_rgb):
        raise ValueError(
            f"Số khung giải mã ({len(rec_rgb)}) khác số khung gốc ({len(orig_rgb)})."
        )

    psnr_y_list: list[float] = []
    psnr_cb_list: list[float] = []
    psnr_cr_list: list[float] = []
    psnr_yuv_list: list[float] = []
    psnr_rgb_list: list[float] = []
    ssim_y_list: list[float] = []
    ssim_rgb_list: list[float] = []

    for orig_fr, orig_yuv, rec_fr in zip(orig_rgb, orig_ycbcr, rec_rgb):
        rec_yuv = rgb_to_ycbcr420(rec_fr)
        yuv_scores = compute_yuv_psnr(orig_yuv, rec_yuv)
        psnr_y_list.append(yuv_scores["psnr_y"])
        psnr_cb_list.append(yuv_scores["psnr_cb"])
        psnr_cr_list.append(yuv_scores["psnr_cr"])
        psnr_yuv_list.append(yuv_scores["psnr_yuv"])
        psnr_rgb_list.append(compute_psnr(orig_fr, rec_fr))
        ssim_y_list.append(compute_ssim(orig_yuv[0], rec_yuv[0]))
        ssim_rgb_list.append(compute_ssim(orig_fr, rec_fr))

    return {
        "psnr_y": float(np.mean(psnr_y_list)),
        "psnr_cb": float(np.mean(psnr_cb_list)),
        "psnr_cr": float(np.mean(psnr_cr_list)),
        "psnr_yuv": float(np.mean(psnr_yuv_list)),
        "psnr_rgb": float(np.mean(psnr_rgb_list)),
        "ssim_y": float(np.mean(ssim_y_list)),
        "ssim_rgb": float(np.mean(ssim_rgb_list)),
        "psnr_y_per_frame": psnr_y_list,
        "ssim_y_per_frame": ssim_y_list,
    }


def _load_hybrid_codec() -> tuple[type[Any], type[Any]]:
    """Tải động hai lớp ``HybridVideoEncoder`` và ``HybridVideoDecoder`` từ ``hvc.codec``.

    Dùng lazy import để các chức năng benchmark MJPEG và tiện ích xuất dữ liệu
    vẫn hoạt động bình thường khi ``hvc/codec.py`` chưa hoàn thiện.

    Returns:
        Cặp lớp ``(HybridVideoEncoder, HybridVideoDecoder)``.

    Raises:
        RuntimeError: Nếu không thể import ``HybridVideoEncoder`` hoặc ``HybridVideoDecoder``.
    """
    try:
        from hvc.codec import HybridVideoDecoder, HybridVideoEncoder
    except Exception as exc:
        raise RuntimeError(
            "Chưa thể nạp HybridVideoEncoder/HybridVideoDecoder từ hvc.codec. "
            "Hãy hoàn thiện hvc/codec.py hoặc truyền encoder_cls/decoder_cls vào hàm benchmark."
        ) from exc
    return HybridVideoEncoder, HybridVideoDecoder


def _summarize_debug_infos(
    enc_debug: Optional[Sequence[FrameDebugInfo]],
    dec_debug: Optional[Sequence[FrameDebugInfo]],
) -> tuple[Optional[bool], list[int], dict[str, Any]]:
    """Kiểm tra độ khớp DPB Zero-Drift và trích xuất thống kê khung hình từ ``FrameDebugInfo``.

    Args:
        enc_debug: Chuỗi thông tin gỡ lỗi phía Encoder (có thể ``None``).
        dec_debug: Chuỗi thông tin gỡ lỗi phía Decoder (có thể ``None``).

    Returns:
        Bộ ba ``(dpb_parity_ok, bytes_per_frame, extra)``:
        - ``dpb_parity_ok``: ``True`` nếu mọi khung ``post_dbf_y`` khớp tuyệt đối,
          ``False`` nếu có sai lệch hoặc khác số khung, ``None`` nếu thiếu dữ liệu đối chiếu.
        - ``bytes_per_frame``: Số byte dùng cho mỗi khung hình theo báo cáo của Encoder.
        - ``extra``: Từ điển thống kê loại khung, QP và phân bố chế độ Macroblock.
    """
    dpb_parity_ok: Optional[bool] = None
    if enc_debug is not None and dec_debug is not None:
        if len(enc_debug) != len(dec_debug):
            dpb_parity_ok = False
        else:
            dpb_parity_ok = all(
                np.array_equal(enc_info.post_dbf_y, dec_info.post_dbf_y)
                for enc_info, dec_info in zip(enc_debug, dec_debug)
            )

    bytes_per_frame: list[int] = []
    extra: dict[str, Any] = {}
    if enc_debug:
        bytes_per_frame = [int(info.bytes_used) for info in enc_debug]
        extra["frame_types"] = [str(info.frame_type) for info in enc_debug]
        extra["qp_per_frame"] = [int(info.qp_used) for info in enc_debug]

        # Tổng hợp số lượng từng chế độ MB để phục vụ phân tích ablation.
        mode_counts: dict[str, int] = {}
        for info in enc_debug:
            values, counts = np.unique(info.mb_modes, return_counts=True)
            for val, cnt in zip(values.tolist(), counts.tolist()):
                key = str(int(val))
                mode_counts[key] = mode_counts.get(key, 0) + int(cnt)
        extra["mb_mode_counts"] = mode_counts

    return dpb_parity_ok, bytes_per_frame, extra


def _compute_bd_summary(
    mjpeg_points: Sequence[RDPointResult],
    hybrid_points: Sequence[RDPointResult],
) -> tuple[Optional[float], Optional[float], Optional[float], Optional[float], str]:
    """Tính chỉ số BD-Rate và BD-PSNR trên cả kênh Y lẫn trọng số YUV giữa MJPEG và Hybrid.

    Args:
        mjpeg_points: Danh sách điểm đo của bộ mã hóa tham chiếu MJPEG.
        hybrid_points: Danh sách điểm đo của bộ mã hóa kiểm tra Hybrid.

    Returns:
        Bộ năm ``(bd_rate_y_pct, bd_psnr_y_db, bd_rate_yuv_pct, bd_psnr_yuv_db, bd_note)``.
        Khi thiếu dữ liệu (< 4 điểm) hoặc hai đường cong không giao nhau, các giá trị
        chênh lệch tương ứng được trả về ``None`` kèm ghi chú mô tả nguyên nhân.
    """
    if len(mjpeg_points) < 4 or len(hybrid_points) < 4:
        return (
            None,
            None,
            None,
            None,
            "Cần tối thiểu 4 điểm đo cho cả MJPEG và Hybrid để tính BD-Rate/BD-PSNR.",
        )

    notes: list[str] = []
    rates_ref = [pt.bitrate_kbps for pt in mjpeg_points]
    rates_test = [pt.bitrate_kbps for pt in hybrid_points]

    bd_rate_y: Optional[float] = None
    bd_psnr_y: Optional[float] = None
    psnrs_ref_y = [pt.psnr_y for pt in mjpeg_points]
    psnrs_test_y = [pt.psnr_y for pt in hybrid_points]
    try:
        bd_rate_y, bd_psnr_y = compute_bd_rate_and_bd_psnr(
            rates_ref, psnrs_ref_y, rates_test, psnrs_test_y
        )
    except ValueError as exc:
        notes.append(f"Kênh Y: {exc}")
        # Nếu chỉ thiếu chồng lấn bitrate nhưng còn chồng lấn PSNR, vẫn tính BD-Rate chính xác.
        try:
            bd_rate_y = compute_bd_rate(rates_ref, psnrs_ref_y, rates_test, psnrs_test_y)
        except ValueError:
            pass

    bd_rate_yuv: Optional[float] = None
    bd_psnr_yuv: Optional[float] = None
    psnrs_ref_yuv = [pt.psnr_yuv for pt in mjpeg_points]
    psnrs_test_yuv = [pt.psnr_yuv for pt in hybrid_points]
    try:
        bd_rate_yuv, bd_psnr_yuv = compute_bd_rate_and_bd_psnr(
            rates_ref, psnrs_ref_yuv, rates_test, psnrs_test_yuv
        )
    except ValueError as exc:
        notes.append(f"YUV: {exc}")
        try:
            bd_rate_yuv = compute_bd_rate(rates_ref, psnrs_ref_yuv, rates_test, psnrs_test_yuv)
        except ValueError:
            pass

    return bd_rate_y, bd_psnr_y, bd_rate_yuv, bd_psnr_yuv, " | ".join(notes)


def benchmark_mjpeg_point(
    frames_rgb: Sequence[np.ndarray],
    fps: float,
    quality: int,
    sequence_name: str = "custom",
    orig_ycbcr: Optional[Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
) -> RDPointResult:
    """Chạy đo lường đầy đủ một mức chất lượng ``quality`` của mô hình đối chứng MJPEG.

    Args:
        frames_rgb: Chuỗi khung hình RGB ``uint8`` cùng kích thước.
        fps: Tốc độ khung hình của chuỗi gốc.
        quality: Hệ số chất lượng JPEG trong đoạn ``[5, 95]``.
        sequence_name: Tên định danh chuỗi video.
        orig_ycbcr: Danh sách ``(y, cb, cr)`` tính sẵn để tránh chuyển màu lặp lại khi quét R--D.

    Returns:
        Đối tượng :class:`RDPointResult` chứa số liệu bitrate, chất lượng và tốc độ của MJPEG.

    Raises:
        ValueError: Nếu chuỗi khung hình, ``fps`` hoặc ``quality`` không hợp lệ.
    """
    if orig_ycbcr is None:
        orig_h, orig_w, ycbcr_list = _validate_frames(frames_rgb, fps)
    else:
        if not frames_rgb or len(orig_ycbcr) != len(frames_rgb):
            raise ValueError("orig_ycbcr phải có cùng số khung hình và không rỗng.")
        if fps <= 0.0:
            raise ValueError(f"fps phải lớn hơn 0, nhận được {fps}.")
        orig_h, orig_w = int(frames_rgb[0].shape[0]), int(frames_rgb[0].shape[1])
        ycbcr_list = list(orig_ycbcr)

    num_frames = len(frames_rgb)
    padded_h, padded_w = ycbcr_list[0][0].shape
    raw_bytes = _raw_yuv420_bytes(num_frames, padded_h, padded_w)

    t0 = time.perf_counter()
    bitstream, _, stats = encode_mjpeg(
        ycbcr_list,
        quality=int(quality),
        orig_shape=(orig_h, orig_w),
    )
    enc_time = time.perf_counter() - t0

    # Giải mã độc lập từ bitstream bytes để đo đúng thời gian và chất lượng đầu cuối.
    t1 = time.perf_counter()
    rec_rgb = decode_mjpeg(bitstream)
    dec_time = time.perf_counter() - t1

    quality_scores = _evaluate_reconstructed_frames(frames_rgb, ycbcr_list, rec_rgb)
    total_bytes = len(bitstream)
    bitrate_kbps = compute_bitrate_kbps(total_bytes, num_frames, fps)
    compression_ratio = float(raw_bytes / total_bytes) if total_bytes > 0 else float("inf")

    return RDPointResult(
        sequence=sequence_name,
        codec="mjpeg",
        variant="mjpeg",
        param_name="quality",
        param_value=int(quality),
        num_frames=num_frames,
        fps=float(fps),
        width=orig_w,
        height=orig_h,
        total_bytes=total_bytes,
        raw_bytes=raw_bytes,
        bitrate_kbps=bitrate_kbps,
        compression_ratio=compression_ratio,
        psnr_y=quality_scores["psnr_y"],
        psnr_cb=quality_scores["psnr_cb"],
        psnr_cr=quality_scores["psnr_cr"],
        psnr_yuv=quality_scores["psnr_yuv"],
        psnr_rgb=quality_scores["psnr_rgb"],
        ssim_y=quality_scores["ssim_y"],
        ssim_rgb=quality_scores["ssim_rgb"],
        encode_time_sec=enc_time,
        decode_time_sec=dec_time,
        encode_fps=_safe_fps(num_frames, enc_time),
        decode_fps=_safe_fps(num_frames, dec_time),
        bytes_per_frame=[int(b) for b in stats["bytes_per_frame"]],
        psnr_y_per_frame=quality_scores["psnr_y_per_frame"],
        ssim_y_per_frame=quality_scores["ssim_y_per_frame"],
        dpb_parity_ok=None,
        extra={"header_bytes": int(stats["header_bytes"])},
    )


def benchmark_hybrid_point(
    frames_rgb: Sequence[np.ndarray],
    config: CodecConfig,
    sequence_name: str = "custom",
    variant: str = "hybrid",
    orig_ycbcr: Optional[Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
    encoder_cls: Optional[type[Any]] = None,
    decoder_cls: Optional[type[Any]] = None,
) -> RDPointResult:
    """Chạy đo lường một cấu hình ``CodecConfig`` của bộ mã hóa và giải mã Hybrid.

    Hàm hỗ trợ truyền trực tiếp lớp ``encoder_cls`` và ``decoder_cls`` để kiểm thử
    tách rời; khi bỏ trống, hàm tự động nạp từ ``hvc.codec``.

    Args:
        frames_rgb: Chuỗi khung hình RGB ``uint8`` cùng kích thước.
        config: Cấu hình :class:`CodecConfig` cần chạy đo lường.
        sequence_name: Tên định danh chuỗi video.
        variant: Tên biến thể cấu hình dùng để phân biệt khi chạy ablation.
        orig_ycbcr: Danh sách ``(y, cb, cr)`` tính sẵn (nếu có).
        encoder_cls: Lớp Encoder thay thế (mặc định nạp ``HybridVideoEncoder``).
        decoder_cls: Lớp Decoder thay thế (mặc định nạp ``HybridVideoDecoder``).

    Returns:
        Đối tượng :class:`RDPointResult` gồm bitrate, PSNR/SSIM, tốc độ và trạng thái Zero-Drift.

    Raises:
        RuntimeError: Nếu chưa cài đặt ``hvc.codec`` khi không truyền lớp thay thế.
        ValueError: Nếu chuỗi khung hình không hợp lệ hoặc đầu ra giải mã lệch số khung.
    """
    fps = float(config.fps)
    if orig_ycbcr is None:
        orig_h, orig_w, ycbcr_list = _validate_frames(frames_rgb, fps)
    else:
        if not frames_rgb or len(orig_ycbcr) != len(frames_rgb):
            raise ValueError("orig_ycbcr phải có cùng số khung hình và không rỗng.")
        if fps <= 0.0:
            raise ValueError(f"fps phải lớn hơn 0, nhận được {fps}.")
        orig_h, orig_w = int(frames_rgb[0].shape[0]), int(frames_rgb[0].shape[1])
        ycbcr_list = list(orig_ycbcr)

    if encoder_cls is None or decoder_cls is None:
        loaded_enc, loaded_dec = _load_hybrid_codec()
        enc_cls = encoder_cls or loaded_enc
        dec_cls = decoder_cls or loaded_dec
    else:
        enc_cls = encoder_cls
        dec_cls = decoder_cls

    num_frames = len(frames_rgb)
    padded_h, padded_w = ycbcr_list[0][0].shape
    raw_bytes = _raw_yuv420_bytes(num_frames, padded_h, padded_w)

    encoder = enc_cls(config)
    t0 = time.perf_counter()
    enc_out = encoder.encode(list(frames_rgb))
    enc_time = time.perf_counter() - t0

    enc_debug: Optional[Sequence[FrameDebugInfo]]
    if isinstance(enc_out, tuple):
        bitstream, enc_debug = enc_out[0], enc_out[1]
    else:
        bitstream, enc_debug = enc_out, None

    decoder = dec_cls()
    t1 = time.perf_counter()
    dec_out = decoder.decode(bitstream)
    dec_time = time.perf_counter() - t1

    dec_debug: Optional[Sequence[FrameDebugInfo]]
    if isinstance(dec_out, tuple):
        rec_rgb, dec_debug = dec_out[0], dec_out[1]
    else:
        rec_rgb, dec_debug = dec_out, None

    quality_scores = _evaluate_reconstructed_frames(frames_rgb, ycbcr_list, rec_rgb)
    dpb_parity_ok, bytes_per_frame, debug_extra = _summarize_debug_infos(enc_debug, dec_debug)

    total_bytes = len(bitstream)
    bitrate_kbps = compute_bitrate_kbps(total_bytes, num_frames, fps)
    compression_ratio = float(raw_bytes / total_bytes) if total_bytes > 0 else float("inf")

    extra: dict[str, Any] = {
        "me_algo": config.me_algo,
        "rate_control": config.rate_control,
        "use_halfpel": bool(config.use_halfpel),
        "use_deblocking": bool(config.use_deblocking),
        "enable_subblock_8x8": bool(config.enable_subblock_8x8),
        "use_scene_detect": bool(config.use_scene_detect),
        "gop_size": int(config.gop_size),
    }
    extra.update(debug_extra)

    return RDPointResult(
        sequence=sequence_name,
        codec="hybrid",
        variant=variant,
        param_name="qp",
        param_value=int(config.qp),
        num_frames=num_frames,
        fps=fps,
        width=orig_w,
        height=orig_h,
        total_bytes=total_bytes,
        raw_bytes=raw_bytes,
        bitrate_kbps=bitrate_kbps,
        compression_ratio=compression_ratio,
        psnr_y=quality_scores["psnr_y"],
        psnr_cb=quality_scores["psnr_cb"],
        psnr_cr=quality_scores["psnr_cr"],
        psnr_yuv=quality_scores["psnr_yuv"],
        psnr_rgb=quality_scores["psnr_rgb"],
        ssim_y=quality_scores["ssim_y"],
        ssim_rgb=quality_scores["ssim_rgb"],
        encode_time_sec=enc_time,
        decode_time_sec=dec_time,
        encode_fps=_safe_fps(num_frames, enc_time),
        decode_fps=_safe_fps(num_frames, dec_time),
        bytes_per_frame=bytes_per_frame,
        psnr_y_per_frame=quality_scores["psnr_y_per_frame"],
        ssim_y_per_frame=quality_scores["ssim_y_per_frame"],
        dpb_parity_ok=dpb_parity_ok,
        extra=extra,
    )


def run_sequence_benchmark(
    sequence_name: str,
    frames_rgb: Sequence[np.ndarray],
    fps: float,
    hybrid_qps: Sequence[int] = DEFAULT_HYBRID_QPS,
    mjpeg_qualities: Sequence[int] = DEFAULT_MJPEG_QUALITIES,
    base_config: Optional[CodecConfig] = None,
    run_mjpeg: bool = True,
    run_hybrid: bool = True,
    encoder_cls: Optional[type[Any]] = None,
    decoder_cls: Optional[type[Any]] = None,
) -> SequenceBenchmarkResult:
    """Chạy quét đường cong R--D đối chứng MJPEG và Hybrid cho một chuỗi video.

    Args:
        sequence_name: Tên định danh chuỗi video.
        frames_rgb: Danh sách khung hình RGB ``uint8``.
        fps: Tốc độ khung hình của chuỗi gốc.
        hybrid_qps: Danh sách mức ``QP`` cho bộ mã hóa Hybrid (mặc định ``20, 26, 32, 38``).
        mjpeg_qualities: Danh sách mức ``quality`` cho MJPEG (mặc định ``15, 35, 60, 85``).
        base_config: Cấu hình gốc :class:`CodecConfig`; nếu ``None`` dùng mặc định.
        run_mjpeg: Bật chạy nhánh đối chứng MJPEG.
        run_hybrid: Bật chạy nhánh Hybrid.
        encoder_cls: Lớp Encoder tùy chọn thay cho ``HybridVideoEncoder``.
        decoder_cls: Lớp Decoder tùy chọn thay cho ``HybridVideoDecoder``.

    Returns:
        Đối tượng :class:`SequenceBenchmarkResult` chứa toàn bộ điểm đo và BD-Rate/BD-PSNR.

    Raises:
        ValueError: Nếu chuỗi khung hình hoặc ``fps`` không hợp lệ.
    """
    orig_h, orig_w, orig_ycbcr = _validate_frames(frames_rgb, fps)

    mjpeg_points: list[RDPointResult] = []
    if run_mjpeg:
        for quality in mjpeg_qualities:
            mjpeg_points.append(
                benchmark_mjpeg_point(
                    frames_rgb,
                    fps=fps,
                    quality=int(quality),
                    sequence_name=sequence_name,
                    orig_ycbcr=orig_ycbcr,
                )
            )

    hybrid_points: list[RDPointResult] = []
    if run_hybrid:
        cfg_template = replace(base_config or CodecConfig(), fps=float(fps))
        for qp in hybrid_qps:
            cfg = replace(cfg_template, qp=int(qp))
            hybrid_points.append(
                benchmark_hybrid_point(
                    frames_rgb,
                    config=cfg,
                    sequence_name=sequence_name,
                    variant="hybrid",
                    orig_ycbcr=orig_ycbcr,
                    encoder_cls=encoder_cls,
                    decoder_cls=decoder_cls,
                )
            )

    if run_mjpeg and run_hybrid:
        bd_rate_y, bd_psnr_y, bd_rate_yuv, bd_psnr_yuv, bd_note = _compute_bd_summary(
            mjpeg_points, hybrid_points
        )
    else:
        bd_rate_y = bd_psnr_y = bd_rate_yuv = bd_psnr_yuv = None
        bd_note = "Chưa chạy đủ cả hai bộ mã hóa MJPEG và Hybrid để tính BD-Rate."

    return SequenceBenchmarkResult(
        sequence=sequence_name,
        num_frames=len(frames_rgb),
        fps=float(fps),
        width=orig_w,
        height=orig_h,
        mjpeg_points=mjpeg_points,
        hybrid_points=hybrid_points,
        bd_rate_y_pct=bd_rate_y,
        bd_psnr_y_db=bd_psnr_y,
        bd_rate_yuv_pct=bd_rate_yuv,
        bd_psnr_yuv_db=bd_psnr_yuv,
        bd_note=bd_note,
    )


def run_ablation_benchmark(
    sequence_name: str,
    frames_rgb: Sequence[np.ndarray],
    fps: float,
    variants: Mapping[str, CodecConfig],
    encoder_cls: Optional[type[Any]] = None,
    decoder_cls: Optional[type[Any]] = None,
) -> list[RDPointResult]:
    """Chạy thí nghiệm ablation giữa nhiều cấu hình Hybrid trên cùng một chuỗi video.

    Args:
        sequence_name: Tên định danh chuỗi video.
        frames_rgb: Danh sách khung hình RGB ``uint8``.
        fps: Tốc độ khung hình của chuỗi gốc.
        variants: Ánh xạ ``{tên_biến_thể: CodecConfig}`` cần so sánh.
        encoder_cls: Lớp Encoder tùy chọn thay cho ``HybridVideoEncoder``.
        decoder_cls: Lớp Decoder tùy chọn thay cho ``HybridVideoDecoder``.

    Returns:
        Danh sách :class:`RDPointResult` theo đúng thứ tự biến thể trong ``variants``.

    Raises:
        ValueError: Nếu ``variants`` rỗng hoặc chuỗi khung hình không hợp lệ.
    """
    if not variants:
        raise ValueError("Ánh xạ variants không được rỗng.")

    _, _, orig_ycbcr = _validate_frames(frames_rgb, fps)
    results: list[RDPointResult] = []
    for variant_name, cfg in variants.items():
        cfg_with_fps = replace(cfg, fps=float(fps))
        results.append(
            benchmark_hybrid_point(
                frames_rgb,
                config=cfg_with_fps,
                sequence_name=sequence_name,
                variant=variant_name,
                orig_ycbcr=orig_ycbcr,
                encoder_cls=encoder_cls,
                decoder_cls=decoder_cls,
            )
        )
    return results


def _resolve_cif_frames(
    name: str,
    data_dir: str | Path,
    max_frames: int,
    auto_download: bool,
    fallback_synthetic: bool,
) -> tuple[list[np.ndarray], float]:
    """Nạp khung hình một chuỗi CIF từ đĩa, tải xuống tự động hoặc sinh video giả lập.

    Args:
        name: Tên chuỗi CIF (ví dụ ``"foreman"``) hoặc đường dẫn tệp video.
        data_dir: Thư mục lưu dữ liệu chuẩn CIF.
        max_frames: Số khung hình tối đa cần đọc.
        auto_download: Nếu ``True``, tự gọi :func:`download_cif_sequence` khi thiếu tệp.
        fallback_synthetic: Nếu ``True``, sinh video giả lập khi không thể đọc/tải tệp.

    Returns:
        Bộ ``(frames_rgb, fps)``.

    Raises:
        FileNotFoundError: Nếu không tìm thấy chuỗi và cả hai cờ fallback đều tắt.
    """
    data_path = Path(data_dir)
    candidate = Path(name)
    if candidate.exists():
        return load_video_frames(candidate, max_frames=max_frames)

    search_candidates = [
        data_path / name,
        data_path / f"{name}.y4m",
        data_path / f"{name}.yuv",
        data_path / f"{name}_cif.y4m",
        data_path / f"{name}_cif.yuv",
    ]
    for path in search_candidates:
        if path.exists():
            return load_video_frames(path, max_frames=max_frames)

    if auto_download and name.strip().lower() in DEFAULT_CIF_SEQUENCES:
        downloaded = download_cif_sequence(name, data_dir=data_path)
        return load_video_frames(downloaded, max_frames=max_frames)

    if fallback_synthetic:
        synth_frames = generate_synthetic_video(
            num_frames=max_frames,
            height=144,
            width=176,
            include_scene_cut=True,
        )
        return synth_frames, 30.0

    raise FileNotFoundError(
        f"Không tìm thấy chuỗi '{name}' trong '{data_path}'. "
        "Hãy đặt tệp CIF vào thư mục dữ liệu hoặc bật auto_download=True."
    )


def run_cif_benchmark(
    sequences: Sequence[str] = DEFAULT_CIF_SEQUENCES,
    data_dir: str | Path = "data",
    max_frames: int = 60,
    hybrid_qps: Sequence[int] = DEFAULT_HYBRID_QPS,
    mjpeg_qualities: Sequence[int] = DEFAULT_MJPEG_QUALITIES,
    base_config: Optional[CodecConfig] = None,
    run_mjpeg: bool = True,
    run_hybrid: bool = True,
    auto_download: bool = False,
    fallback_synthetic: bool = False,
    encoder_cls: Optional[type[Any]] = None,
    decoder_cls: Optional[type[Any]] = None,
) -> list[SequenceBenchmarkResult]:
    """Chạy đối chứng tự động trên bộ chuỗi video chuẩn CIF.

    Args:
        sequences: Danh sách tên chuỗi CIF hoặc đường dẫn tệp video.
        data_dir: Thư mục chứa các tệp ``.y4m`` / ``.yuv``.
        max_frames: Số khung hình tối đa mỗi chuỗi (mặc định ``60``).
        hybrid_qps: Các mức ``QP`` đánh giá cho bộ mã hóa Hybrid.
        mjpeg_qualities: Các mức ``quality`` đánh giá cho MJPEG.
        base_config: Cấu hình nền :class:`CodecConfig` cho Hybrid.
        run_mjpeg: Bật nhánh đối chứng MJPEG.
        run_hybrid: Bật nhánh Hybrid.
        auto_download: Tự tải chuỗi CIF còn thiếu từ kho chuẩn khi ``True``.
        fallback_synthetic: Dùng video giả lập nếu thiếu dữ liệu ngoại tuyến.
        encoder_cls: Lớp Encoder tùy chọn thay cho ``HybridVideoEncoder``.
        decoder_cls: Lớp Decoder tùy chọn thay cho ``HybridVideoDecoder``.

    Returns:
        Danh sách :class:`SequenceBenchmarkResult` tương ứng với từng chuỗi đầu vào.

    Raises:
        ValueError: Nếu danh sách ``sequences`` rỗng hoặc ``max_frames <= 0``.
        FileNotFoundError: Nếu thiếu chuỗi dữ liệu và không bật fallback.
    """
    if not sequences:
        raise ValueError("Danh sách sequences không được rỗng.")
    if max_frames <= 0:
        raise ValueError(f"max_frames phải lớn hơn 0, nhận được {max_frames}.")

    results: list[SequenceBenchmarkResult] = []
    for seq_name in sequences:
        frames_rgb, fps = _resolve_cif_frames(
            name=seq_name,
            data_dir=data_dir,
            max_frames=max_frames,
            auto_download=auto_download,
            fallback_synthetic=fallback_synthetic,
        )
        results.append(
            run_sequence_benchmark(
                sequence_name=seq_name,
                frames_rgb=frames_rgb,
                fps=fps,
                hybrid_qps=hybrid_qps,
                mjpeg_qualities=mjpeg_qualities,
                base_config=base_config,
                run_mjpeg=run_mjpeg,
                run_hybrid=run_hybrid,
                encoder_cls=encoder_cls,
                decoder_cls=decoder_cls,
            )
        )
    return results


def save_benchmark_json(
    results: Sequence[SequenceBenchmarkResult],
    output_path: str | Path,
) -> Path:
    """Lưu toàn bộ kết quả benchmark chi tiết (gồm mảng theo khung và BD-Rate) ra tệp JSON.

    Args:
        results: Danh sách kết quả đối chứng của các chuỗi video.
        output_path: Đường dẫn tệp JSON đầu ra.

    Returns:
        Đường dẫn ``Path`` tới tệp JSON đã ghi.
    """
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "num_sequences": len(results),
        "sequences": [item.to_dict() for item in results],
    }
    dest.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return dest


def save_benchmark_csv(
    results: Sequence[SequenceBenchmarkResult],
    output_path: str | Path,
) -> Path:
    """Xuất bảng phẳng kết quả R--D ra tệp CSV để vẽ biểu đồ và nạp vào giao diện.

    Args:
        results: Danh sách kết quả đối chứng của các chuỗi video.
        output_path: Đường dẫn tệp CSV đầu ra.

    Returns:
        Đường dẫn ``Path`` tới tệp CSV đã ghi.
    """
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        for seq_res in results:
            all_points = list(seq_res.mjpeg_points) + list(seq_res.hybrid_points)
            for pt in all_points:
                writer.writerow(
                    {
                        "sequence": pt.sequence,
                        "codec": pt.codec,
                        "variant": pt.variant,
                        "param_name": pt.param_name,
                        "param_value": pt.param_value,
                        "num_frames": pt.num_frames,
                        "fps": pt.fps,
                        "width": pt.width,
                        "height": pt.height,
                        "total_bytes": pt.total_bytes,
                        "raw_bytes": pt.raw_bytes,
                        "bitrate_kbps": pt.bitrate_kbps,
                        "compression_ratio": pt.compression_ratio,
                        "psnr_y": pt.psnr_y,
                        "psnr_cb": pt.psnr_cb,
                        "psnr_cr": pt.psnr_cr,
                        "psnr_yuv": pt.psnr_yuv,
                        "psnr_rgb": pt.psnr_rgb,
                        "ssim_y": pt.ssim_y,
                        "ssim_rgb": pt.ssim_rgb,
                        "encode_time_sec": pt.encode_time_sec,
                        "decode_time_sec": pt.decode_time_sec,
                        "encode_fps": pt.encode_fps,
                        "decode_fps": pt.decode_fps,
                        "dpb_parity_ok": pt.dpb_parity_ok,
                        "bd_rate_y_pct": seq_res.bd_rate_y_pct,
                        "bd_psnr_y_db": seq_res.bd_psnr_y_db,
                        "bd_rate_yuv_pct": seq_res.bd_rate_yuv_pct,
                        "bd_psnr_yuv_db": seq_res.bd_psnr_yuv_db,
                    }
                )
    return dest


def _build_arg_parser() -> argparse.ArgumentParser:
    """Khởi tạo bộ phân tích tham số dòng lệnh cho lệnh chạy benchmark.

    Returns:
        Đối tượng :class:`argparse.ArgumentParser` đã cấu hình đầy đủ tùy chọn.
    """
    parser = argparse.ArgumentParser(
        description="Chạy đối chứng R--D giữa MJPEG Baseline và Hybrid H.264-lite trên bộ chuỗi CIF."
    )
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=list(DEFAULT_CIF_SEQUENCES),
        help="Danh sách chuỗi CIF hoặc đường dẫn tệp video.",
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Thư mục chứa tệp video chuẩn CIF (mặc định: data).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=60,
        help="Số khung hình tối đa mỗi chuỗi (mặc định: 60).",
    )
    parser.add_argument(
        "--qps",
        nargs="+",
        type=int,
        default=list(DEFAULT_HYBRID_QPS),
        help="Danh sách mức QP cho Hybrid (mặc định: 20 26 32 38).",
    )
    parser.add_argument(
        "--qualities",
        nargs="+",
        type=int,
        default=list(DEFAULT_MJPEG_QUALITIES),
        help="Danh sách mức quality cho MJPEG (mặc định: 15 35 60 85).",
    )
    parser.add_argument(
        "--me-algo",
        choices=("full", "diamond", "fft"),
        default="diamond",
        help="Thuật toán tìm kiếm chuyển động cho Hybrid (mặc định: diamond).",
    )
    parser.add_argument(
        "--mjpeg-only",
        action="store_true",
        help="Chỉ chạy nhánh đối chứng MJPEG (hữu ích khi chưa tích hợp hvc.codec).",
    )
    parser.add_argument(
        "--auto-download",
        action="store_true",
        help="Tự động tải chuỗi CIF còn thiếu.",
    )
    parser.add_argument(
        "--fallback-synthetic",
        action="store_true",
        help="Dùng chuỗi video giả lập nếu thiếu dữ liệu ngoại tuyến.",
    )
    parser.add_argument(
        "--json-out",
        default="results/benchmark_results.json",
        help="Đường dẫn xuất tệp JSON (mặc định: results/benchmark_results.json).",
    )
    parser.add_argument(
        "--csv-out",
        default="results/benchmark_results.csv",
        help="Đường dẫn xuất tệp CSV (mặc định: results/benchmark_results.csv).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Điểm vào dòng lệnh chạy đối chứng và lưu báo cáo JSON/CSV.

    Args:
        argv: Danh sách đối số dòng lệnh tùy chọn (mặc định đọc từ ``sys.argv``).

    Returns:
        Mã thoát tiến trình (``0`` khi hoàn tất thành công).
    """
    args = _build_arg_parser().parse_args(argv)
    base_cfg = CodecConfig(me_algo=args.me_algo)
    results = run_cif_benchmark(
        sequences=args.sequences,
        data_dir=args.data_dir,
        max_frames=args.max_frames,
        hybrid_qps=args.qps,
        mjpeg_qualities=args.qualities,
        base_config=base_cfg,
        run_mjpeg=True,
        run_hybrid=not args.mjpeg_only,
        auto_download=args.auto_download,
        fallback_synthetic=args.fallback_synthetic,
    )
    json_path = save_benchmark_json(results, args.json_out)
    csv_path = save_benchmark_csv(results, args.csv_out)
    print(f"Đã lưu JSON: {json_path}")
    print(f"Đã lưu CSV:  {csv_path}")
    for seq_res in results:
        if seq_res.bd_rate_y_pct is not None:
            psnr_str = (
                f"{seq_res.bd_psnr_y_db:+.2f} dB"
                if seq_res.bd_psnr_y_db is not None
                else "N/A"
            )
            print(
                f"[{seq_res.sequence}] BD-Rate(Y)={seq_res.bd_rate_y_pct:+.2f}%, "
                f"BD-PSNR(Y)={psnr_str}"
            )
        elif seq_res.bd_note:
            print(f"[{seq_res.sequence}] {seq_res.bd_note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
