"""Các chỉ số đánh giá chất lượng video: PSNR, SSIM, Bitrate, BD-Rate và BD-PSNR."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter

# Tham số chuẩn theo Wang et al. (2004), tương ứng cửa sổ trượt Gauss 11x11.
_SSIM_K1: float = 0.01
_SSIM_K2: float = 0.03
_SSIM_SIGMA: float = 1.5
_SSIM_TRUNCATE: float = 3.5


def compute_psnr(
    orig: np.ndarray,
    rec: np.ndarray,
    max_val: float = 255.0,
) -> float:
    """Tính chỉ số tỉ số tín hiệu trên nhiễu đỉnh PSNR (dB) giữa hai mảng ảnh.

    Args:
        orig: Mảng ảnh gốc (2D hoặc 3D).
        rec: Mảng ảnh tái tạo có cùng ``shape`` với ``orig``.
        max_val: Giá trị biên độ cực đại của tín hiệu (mặc định ``255.0`` cho 8-bit).

    Returns:
        Giá trị PSNR tính theo dB; trả ``float("inf")`` khi hai ảnh trùng khớp hoàn toàn.

    Raises:
        ValueError: Nếu ``orig`` và ``rec`` khác ``shape``, rỗng hoặc ``max_val <= 0``.
    """
    if orig.shape != rec.shape:
        raise ValueError(f"Hai ảnh phải cùng shape, nhận được {orig.shape} và {rec.shape}.")
    if orig.size == 0:
        raise ValueError("Mảng ảnh đầu vào không được rỗng.")
    if max_val <= 0.0:
        raise ValueError(f"max_val phải lớn hơn 0, nhận được {max_val}.")

    # Ép float64 trước khi trừ để tránh tràn số âm và giữ độ chính xác MSE.
    diff = orig.astype(np.float64) - rec.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * math.log10((max_val * max_val) / mse))


def compute_yuv_psnr(
    orig_ycbcr: tuple[np.ndarray, np.ndarray, np.ndarray],
    rec_ycbcr: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, float]:
    """Tính PSNR từng kênh Y, Cb, Cr và trung bình trọng số chuẩn YUV 4:2:0.

    Sử dụng công thức trọng số chuẩn ITU: ``(6 * PSNR_Y + PSNR_Cb + PSNR_Cr) / 8``.

    Args:
        orig_ycbcr: Bộ ba ``(y, cb, cr)`` của khung hình gốc.
        rec_ycbcr: Bộ ba ``(y, cb, cr)`` của khung hình tái tạo.

    Returns:
        Từ điển gồm 4 khóa ``psnr_y``, ``psnr_cb``, ``psnr_cr`` và ``psnr_yuv``.

    Raises:
        ValueError: Nếu bất kỳ cặp kênh tương ứng nào không hợp lệ hoặc khác ``shape``.
    """
    psnr_y = compute_psnr(orig_ycbcr[0], rec_ycbcr[0])
    psnr_cb = compute_psnr(orig_ycbcr[1], rec_ycbcr[1])
    psnr_cr = compute_psnr(orig_ycbcr[2], rec_ycbcr[2])
    psnr_yuv = (6.0 * psnr_y + psnr_cb + psnr_cr) / 8.0
    return {
        "psnr_y": psnr_y,
        "psnr_cb": psnr_cb,
        "psnr_cr": psnr_cr,
        "psnr_yuv": psnr_yuv,
    }


def _ssim_2d(
    orig_2d: np.ndarray,
    rec_2d: np.ndarray,
    max_val: float,
) -> float:
    """Tính chỉ số SSIM trên một mặt phẳng ảnh 2D bằng cửa sổ trượt Gauss 11x11.

    Args:
        orig_2d: Mặt phẳng ảnh gốc 2D ``(H, W)``.
        rec_2d: Mặt phẳng ảnh tái tạo 2D ``(H, W)``.
        max_val: Giá trị biên độ cực đại của tín hiệu.

    Returns:
        Giá trị SSIM trung bình toàn khung hình trong đoạn ``[-1.0, 1.0]``.
    """
    x = orig_2d.astype(np.float64)
    y = rec_2d.astype(np.float64)
    c1 = (_SSIM_K1 * max_val) ** 2
    c2 = (_SSIM_K2 * max_val) ** 2

    filt_kw = {"sigma": _SSIM_SIGMA, "truncate": _SSIM_TRUNCATE, "mode": "reflect"}
    mu_x = gaussian_filter(x, **filt_kw)
    mu_y = gaussian_filter(y, **filt_kw)

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    # Kẹp phương sai về >= 0 để khử sai số làm tròn âm cực nhỏ khi vùng ảnh phẳng.
    sigma_x_sq = np.maximum(0.0, gaussian_filter(x * x, **filt_kw) - mu_x_sq)
    sigma_y_sq = np.maximum(0.0, gaussian_filter(y * y, **filt_kw) - mu_y_sq)
    sigma_xy = gaussian_filter(x * y, **filt_kw) - mu_xy

    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    ssim_map = numerator / denominator
    return float(np.mean(ssim_map))


def compute_ssim(
    orig: np.ndarray,
    rec: np.ndarray,
    max_val: float = 255.0,
) -> float:
    """Tính chỉ số tương đồng cấu trúc SSIM cho ảnh 2D hoặc ảnh màu 3D.

    Với ảnh 3D ``(H, W, C)``, hàm tính SSIM riêng cho từng kênh rồi lấy trung bình cộng.

    Args:
        orig: Mảng ảnh gốc 2D ``(H, W)`` hoặc 3D ``(H, W, C)``.
        rec: Mảng ảnh tái tạo có cùng ``shape`` với ``orig``.
        max_val: Giá trị biên độ cực đại của tín hiệu (mặc định ``255.0`` cho 8-bit).

    Returns:
        Giá trị SSIM trung bình (``1.0`` khi hai ảnh trùng khớp hoàn toàn).

    Raises:
        ValueError: Nếu hai ảnh khác ``shape``, số chiều khác ``2``/``3`` hoặc ``max_val <= 0``.
    """
    if orig.shape != rec.shape:
        raise ValueError(f"Hai ảnh phải cùng shape, nhận được {orig.shape} và {rec.shape}.")
    if orig.ndim not in (2, 3):
        raise ValueError(f"SSIM chỉ hỗ trợ mảng 2D hoặc 3D, nhận được shape {orig.shape}.")
    if orig.size == 0:
        raise ValueError("Mảng ảnh đầu vào không được rỗng.")
    if max_val <= 0.0:
        raise ValueError(f"max_val phải lớn hơn 0, nhận được {max_val}.")

    if orig.ndim == 2:
        return _ssim_2d(orig, rec, max_val)

    channel_scores = [_ssim_2d(orig[:, :, ch], rec[:, :, ch], max_val) for ch in range(orig.shape[2])]
    return float(np.mean(channel_scores))


def compute_bitrate_kbps(
    total_bytes: int,
    num_frames: int,
    fps: float,
) -> float:
    """Quy đổi tổng dung lượng tệp nén trên đĩa sang tốc độ bit trung bình (kbps).

    Args:
        total_bytes: Tổng số byte của luồng bitstream (gồm cả header).
        num_frames: Tổng số khung hình đã mã hóa.
        fps: Tốc độ khung hình của chuỗi video (khung/giây).

    Returns:
        Tốc độ bit trung bình theo đơn vị kilobit/giây (``kbps``, cơ số ``1000``).

    Raises:
        ValueError: Nếu ``total_bytes < 0``, ``num_frames <= 0`` hoặc ``fps <= 0``.
    """
    if total_bytes < 0:
        raise ValueError(f"total_bytes phải không âm, nhận được {total_bytes}.")
    if num_frames <= 0:
        raise ValueError(f"num_frames phải lớn hơn 0, nhận được {num_frames}.")
    if fps <= 0.0:
        raise ValueError(f"fps phải lớn hơn 0, nhận được {fps}.")

    duration_sec = float(num_frames) / float(fps)
    return float((total_bytes * 8.0) / (1000.0 * duration_sec))


def _prepare_rd_curve(
    rates: Sequence[float],
    psnrs: Sequence[float],
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Kiểm tra và sắp xếp tăng dần một đường cong Rate--Distortion theo bitrate.

    Args:
        rates: Chuỗi giá trị bitrate dương (ví dụ ``kbps``).
        psnrs: Chuỗi giá trị PSNR (dB) tương ứng với ``rates``.
        label: Tên định danh đường cong dùng trong thông báo lỗi.

    Returns:
        Bộ ``(rates_sorted, psnrs_sorted)`` kiểu ``float64`` đã sắp tăng dần theo ``rates``.

    Raises:
        ValueError: Nếu khác độ dài, ít hơn 4 điểm, chứa giá trị không hữu hạn hoặc bitrate <= 0.
    """
    if len(rates) != len(psnrs):
        raise ValueError(
            f"Đường cong '{label}' có số điểm rate ({len(rates)}) khác psnr ({len(psnrs)})."
        )
    if len(rates) < 4:
        raise ValueError(
            f"Đường cong '{label}' cần ít nhất 4 điểm đo để nội suy Bjøntegaard, nhận được {len(rates)}."
        )

    r_arr = np.asarray(rates, dtype=np.float64)
    p_arr = np.asarray(psnrs, dtype=np.float64)
    if not (np.all(np.isfinite(r_arr)) and np.all(np.isfinite(p_arr))):
        raise ValueError(f"Đường cong '{label}' chứa giá trị NaN hoặc vô cực.")
    if np.any(r_arr <= 0.0):
        raise ValueError(f"Mọi giá trị bitrate của '{label}' phải lớn hơn 0.")

    order = np.argsort(r_arr)
    return r_arr[order], p_arr[order]


def compute_bd_rate(
    rates_ref: Sequence[float],
    psnrs_ref: Sequence[float],
    rates_test: Sequence[float],
    psnrs_test: Sequence[float],
) -> float:
    """Tính chỉ số Bjøntegaard Delta Rate (BD-Rate, %) trên khoảng PSNR chồng lấn.

    Sử dụng nội suy spline khối đơn điệu (PCHIP) cho hàm ``log10(bitrate) = f(PSNR)``.
    Khác với :func:`compute_bd_rate_and_bd_psnr`, hàm này không yêu cầu khoảng bitrate
    giữa hai bộ mã hóa phải chồng lấn nhau.

    Args:
        rates_ref: Chuỗi bitrate (kbps) của bộ mã hóa tham chiếu (ví dụ MJPEG).
        psnrs_ref: Chuỗi PSNR (dB) tương ứng của bộ mã hóa tham chiếu.
        rates_test: Chuỗi bitrate (kbps) của bộ mã hóa cần đánh giá (ví dụ Hybrid).
        psnrs_test: Chuỗi PSNR (dB) tương ứng của bộ mã hóa cần đánh giá.

    Returns:
        Phần trăm thay đổi bitrate tại cùng PSNR (âm nghĩa là tiết kiệm bit).

    Raises:
        ValueError: Nếu dữ liệu không đủ 4 điểm, PSNR không phân biệt hoàn toàn hoặc không chồng lấn.
    """
    r_ref, p_ref = _prepare_rd_curve(rates_ref, psnrs_ref, label="ref")
    r_test, p_test = _prepare_rd_curve(rates_test, psnrs_test, label="test")

    log_r_ref = np.log10(r_ref)
    log_r_test = np.log10(r_test)

    # Sắp lại theo PSNR để dựng hàm ngược log10(bitrate) = f(PSNR) cho BD-Rate.
    order_p_ref = np.argsort(p_ref)
    order_p_test = np.argsort(p_test)
    p_ref_s, log_r_ref_s = p_ref[order_p_ref], log_r_ref[order_p_ref]
    p_test_s, log_r_test_s = p_test[order_p_test], log_r_test[order_p_test]

    if np.any(np.diff(p_ref_s) <= 0.0) or np.any(np.diff(p_test_s) <= 0.0):
        raise ValueError("Các điểm PSNR trong mỗi đường cong phải phân biệt hoàn toàn để tính BD-Rate.")

    min_p = max(float(p_ref_s[0]), float(p_test_s[0]))
    max_p = min(float(p_ref_s[-1]), float(p_test_s[-1]))
    if max_p <= min_p:
        raise ValueError("Hai đường cong R--D không có khoảng PSNR chồng lấn.")

    pchip_rate_ref = PchipInterpolator(p_ref_s, log_r_ref_s)
    pchip_rate_test = PchipInterpolator(p_test_s, log_r_test_s)
    int_rate_ref = float(pchip_rate_ref.integrate(min_p, max_p))
    int_rate_test = float(pchip_rate_test.integrate(min_p, max_p))
    avg_log_rate_diff = (int_rate_test - int_rate_ref) / (max_p - min_p)
    return float((10.0 ** avg_log_rate_diff - 1.0) * 100.0)


def compute_bd_rate_and_bd_psnr(
    rates_ref: Sequence[float],
    psnrs_ref: Sequence[float],
    rates_test: Sequence[float],
    psnrs_test: Sequence[float],
) -> tuple[float, float]:
    """Tính chỉ số Bjøntegaard Delta Rate (BD-Rate) và BD-PSNR giữa hai bộ mã hóa.

    Sử dụng nội suy spline khối đơn điệu (PCHIP) trên trục ``log10(bitrate)`` theo
    khuyến nghị JVT/VCEG hiện đại để tránh hiện tượng vọt lố (overshoot) của đa thức bậc 3.

    Args:
        rates_ref: Chuỗi bitrate (kbps) của bộ mã hóa tham chiếu (ví dụ MJPEG).
        psnrs_ref: Chuỗi PSNR (dB) tương ứng của bộ mã hóa tham chiếu.
        rates_test: Chuỗi bitrate (kbps) của bộ mã hóa cần đánh giá (ví dụ Hybrid).
        psnrs_test: Chuỗi PSNR (dB) tương ứng của bộ mã hóa cần đánh giá.

    Returns:
        Bộ ``(bd_rate_pct, bd_psnr_db)``:
        - ``bd_rate_pct``: Phần trăm thay đổi bitrate tại cùng PSNR (âm nghĩa là tiết kiệm bit).
        - ``bd_psnr_db``: Độ chênh lệch PSNR (dB) trung bình tại cùng bitrate (dương nghĩa là tốt hơn).

    Raises:
        ValueError: Nếu dữ liệu không đủ 4 điểm, không tăng ngặt hoặc hai đường cong không giao nhau.
    """
    r_ref, p_ref = _prepare_rd_curve(rates_ref, psnrs_ref, label="ref")
    r_test, p_test = _prepare_rd_curve(rates_test, psnrs_test, label="test")

    log_r_ref = np.log10(r_ref)
    log_r_test = np.log10(r_test)

    if np.any(np.diff(log_r_ref) <= 0.0) or np.any(np.diff(log_r_test) <= 0.0):
        raise ValueError("Các điểm bitrate trong mỗi đường cong phải phân biệt hoàn toàn.")

    # Tính BD-PSNR: tích phân PSNR theo trục log10(bitrate) trên khoảng chồng lấn.
    min_log_r = max(float(log_r_ref[0]), float(log_r_test[0]))
    max_log_r = min(float(log_r_ref[-1]), float(log_r_test[-1]))
    if max_log_r <= min_log_r:
        raise ValueError("Hai đường cong R--D không có khoảng bitrate chồng lấn.")

    pchip_psnr_ref = PchipInterpolator(log_r_ref, p_ref)
    pchip_psnr_test = PchipInterpolator(log_r_test, p_test)
    int_psnr_ref = float(pchip_psnr_ref.integrate(min_log_r, max_log_r))
    int_psnr_test = float(pchip_psnr_test.integrate(min_log_r, max_log_r))
    bd_psnr_db = (int_psnr_test - int_psnr_ref) / (max_log_r - min_log_r)

    bd_rate_pct = compute_bd_rate(r_ref, p_ref, r_test, p_test)
    return bd_rate_pct, bd_psnr_db
