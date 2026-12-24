"""Chuyển đổi không gian màu BT.601 RGB <-> YCbCr 4:2:0 và đệm biên khối 16x16."""

from __future__ import annotations

import numpy as np


def pad_to_multiple(image: np.ndarray, multiple: int = 16) -> np.ndarray:
    """Mở rộng biên dưới và biên phải để chiều cao và chiều rộng chia hết cho `multiple`.

    Sử dụng chế độ nhân bản pixel biên (`edge`) để tránh tạo cạnh giả sắc nét
    làm tăng sai số dự đoán và năng lượng tần số cao ở các Macroblock biên.

    Args:
        image: Mảng ảnh 2D ``(H, W)`` hoặc 3D ``(H, W, C)``.
        multiple: Bội số kích thước mục tiêu (mặc định là ``16`` cho Macroblock).

    Returns:
        Mảng đã đệm biên ở dạng contiguous với cùng ``dtype`` đầu vào.

    Raises:
        ValueError: Nếu ``multiple <= 0`` hoặc ``image`` không có 2 hay 3 chiều.
    """
    if multiple <= 0:
        raise ValueError(f"multiple phải lớn hơn 0, nhận được {multiple}.")
    if image.ndim not in (2, 3):
        raise ValueError(f"Chỉ hỗ trợ mảng 2D hoặc 3D, nhận được shape {image.shape}.")

    h, w = image.shape[:2]
    pad_h = (multiple - (h % multiple)) % multiple
    pad_w = (multiple - (w % multiple)) % multiple
    if pad_h == 0 and pad_w == 0:
        return np.ascontiguousarray(image)

    pad_width = ((0, pad_h), (0, pad_w)) if image.ndim == 2 else ((0, pad_h), (0, pad_w), (0, 0))
    return np.ascontiguousarray(np.pad(image, pad_width, mode="edge"))


def _downsample_2x2_box(plane: np.ndarray) -> np.ndarray:
    """Giảm mẫu mặt phẳng sắc độ xuống một nửa mỗi chiều bằng bộ lọc hộp 2x2 số nguyên.

    Áp dụng phép cộng bù làm tròn số nguyên ``(a + b + c + d + 2) >> 2`` nhằm
    loại bỏ độ lệch làm tròn có hệ thống.

    Args:
        plane: Mảng 2D ``(H, W)`` kiểu ``uint8`` có ``H, W`` chẵn.

    Returns:
        Mảng 2D ``(H // 2, W // 2)`` kiểu ``uint8``.
    """
    p = plane.astype(np.int32)
    avg = (p[0::2, 0::2] + p[0::2, 1::2] + p[1::2, 0::2] + p[1::2, 1::2] + 2) >> 2
    return np.ascontiguousarray(avg.astype(np.uint8))


def _upsample_1d_2x_bilinear(arr: np.ndarray, axis: int) -> np.ndarray:
    """Nội suy tuyến tính gấp đôi kích thước dọc theo một trục, khớp tâm bộ lọc hộp 2x2.

    Args:
        arr: Mảng 2D kiểu ``float32`` cần phóng to.
        axis: Trục nội suy (``0`` theo chiều dọc, ``1`` theo chiều ngang).

    Returns:
        Mảng ``float32`` đã nhân đôi kích thước dọc theo trục ``axis``.
    """
    n = arr.shape[axis]
    out_shape = list(arr.shape)
    out_shape[axis] = n * 2
    out = np.empty(out_shape, dtype=np.float32)

    # Mỗi mẫu sau box-filter 2x2 nằm tại tâm (2*i + 0.5), nên hai mẫu con
    # tại 2*i và 2*i+1 lần lượt lấy trọng số (0.75, 0.25) với lân cận trái/phải.
    prev_idx = np.maximum(np.arange(n) - 1, 0)
    next_idx = np.minimum(np.arange(n) + 1, n - 1)

    if axis == 0:
        out[0::2, :] = 0.75 * arr + 0.25 * arr[prev_idx, :]
        out[1::2, :] = 0.75 * arr + 0.25 * arr[next_idx, :]
    else:
        out[:, 0::2] = 0.75 * arr + 0.25 * arr[:, prev_idx]
        out[:, 1::2] = 0.75 * arr + 0.25 * arr[:, next_idx]
    return out


def _upsample_2x_bilinear(plane: np.ndarray) -> np.ndarray:
    """Nội suy song tuyến tính 2x cho mặt phẳng sắc độ về kích thước Luma.

    Args:
        plane: Mảng sắc độ 2D ``(H // 2, W // 2)`` kiểu ``uint8``.

    Returns:
        Mảng ``float32`` kích thước ``(H, W)`` dùng cho bước chuyển ngược sang RGB.
    """
    tmp = _upsample_1d_2x_bilinear(plane.astype(np.float32), axis=0)
    return _upsample_1d_2x_bilinear(tmp, axis=1)


def rgb_to_ycbcr420(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chuyển đổi ảnh RGB sang YCbCr 4:2:0 chuẩn BT.601 và đệm kích thước bội số 16.

    Args:
        rgb: Mảng ảnh đầu vào ``(H_orig, W_orig, 3)`` kiểu ``uint8``, thứ tự kênh R, G, B.

    Returns:
        Bộ ba ``(y, cb, cr)`` kiểu ``uint8`` dạng contiguous:
        - ``y`` có kích thước ``(H, W)`` với ``H, W`` là bội số của 16.
        - ``cb``, ``cr`` có kích thước ``(H // 2, W // 2)``.

    Raises:
        ValueError: Nếu ``rgb`` không đúng shape 3 kênh hoặc sai ``dtype == uint8``.
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Ảnh RGB phải có shape (H, W, 3), nhận được {rgb.shape}.")
    if rgb.dtype != np.uint8:
        raise ValueError(f"Ảnh RGB phải có dtype uint8, nhận được {rgb.dtype}.")

    padded = pad_to_multiple(rgb, multiple=16)
    r = padded[:, :, 0].astype(np.float64)
    g = padded[:, :, 1].astype(np.float64)
    b = padded[:, :, 2].astype(np.float64)

    # Ma trận BT.601 dải đầy đủ [0, 255]; ảnh xám cho chính xác Cb = Cr = 128.
    y_f = 0.299 * r + 0.587 * g + 0.114 * b
    cb_f = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0
    cr_f = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0

    y = np.ascontiguousarray(np.clip(np.rint(y_f), 0, 255).astype(np.uint8))
    cb_full = np.clip(np.rint(cb_f), 0, 255).astype(np.uint8)
    cr_full = np.clip(np.rint(cr_f), 0, 255).astype(np.uint8)

    cb = _downsample_2x2_box(cb_full)
    cr = _downsample_2x2_box(cr_full)
    return y, cb, cr


def ycbcr420_to_rgb(
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
    orig_h: int,
    orig_w: int,
) -> np.ndarray:
    """Chuyển đổi ngược YCbCr 4:2:0 sang RGB BT.601 và cắt về kích thước gốc.

    Args:
        y: Mặt phẳng độ chói ``(H, W)`` kiểu ``uint8``.
        cb: Mặt phẳng sắc độ xanh ``(H // 2, W // 2)`` kiểu ``uint8``.
        cr: Mặt phẳng sắc độ đỏ ``(H // 2, W // 2)`` kiểu ``uint8``.
        orig_h: Chiều cao gốc cần cắt trả.
        orig_w: Chiều rộng gốc cần cắt trả.

    Returns:
        Ảnh RGB kích thước ``(orig_h, orig_w, 3)`` kiểu ``uint8`` dạng contiguous.

    Raises:
        ValueError: Nếu sai kích thước, sai ``dtype`` hoặc ``orig_h, orig_w`` vượt kích thước ``y``.
    """
    if y.ndim != 2 or cb.ndim != 2 or cr.ndim != 2:
        raise ValueError("Các kênh y, cb, cr phải là mảng 2D.")
    if y.dtype != np.uint8 or cb.dtype != np.uint8 or cr.dtype != np.uint8:
        raise ValueError("Các kênh y, cb, cr bắt buộc phải có dtype uint8.")

    h, w = y.shape
    if h % 2 != 0 or w % 2 != 0:
        raise ValueError(f"Kích thước kênh Y phải chẵn, nhận được {y.shape}.")
    expected_c_shape = (h // 2, w // 2)
    if cb.shape != expected_c_shape or cr.shape != expected_c_shape:
        raise ValueError(
            f"Kích thước Cb/Cr phải là {expected_c_shape}, nhận được {cb.shape} và {cr.shape}."
        )
    if orig_h <= 0 or orig_w <= 0 or orig_h > h or orig_w > w:
        raise ValueError(
            f"Kích thước gốc ({orig_h}, {orig_w}) không hợp lệ so với Y ({h}, {w})."
        )

    y_f = y.astype(np.float32)
    cb_shift = _upsample_2x_bilinear(cb) - 128.0
    cr_shift = _upsample_2x_bilinear(cr) - 128.0

    r = y_f + 1.402 * cr_shift
    g = y_f - 0.344136 * cb_shift - 0.714136 * cr_shift
    b = y_f + 1.772 * cb_shift

    rgb_full = np.stack((r, g, b), axis=-1)
    rgb_cropped = rgb_full[:orig_h, :orig_w, :]
    return np.ascontiguousarray(np.clip(np.rint(rgb_cropped), 0, 255).astype(np.uint8))
