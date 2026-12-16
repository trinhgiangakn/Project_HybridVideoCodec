"""Dự đoán nội khung nhân quả (Causal Intra Prediction) cho Luma và Chroma."""

from __future__ import annotations

from enum import IntEnum
import numpy as np


class IntraMode(IntEnum):
    """Mã chế độ dự đoán nội khung nhân quả dùng chung cho Encoder và Decoder."""

    VERTICAL = 0
    HORIZONTAL = 1
    DC = 2
    PLANAR_DIAG = 3


DEFAULT_DC_VALUE: int = 128
_SUPPORTED_SIZES: tuple[int, ...] = (4, 8, 16)


def _validate_block_region(
    rec_plane: np.ndarray,
    r: int,
    c: int,
    size: int,
) -> None:
    """Kiểm tra tính hợp lệ của mặt phẳng tái tạo, tọa độ khối và kích thước khối.

    Args:
        rec_plane: Mặt phẳng ảnh đã tái tạo ``(H, W)`` kiểu ``uint8``.
        r: Chỉ số hàng góc trên-trái của khối cần kiểm tra.
        c: Chỉ số cột góc trên-trái của khối cần kiểm tra.
        size: Kích thước cạnh khối vuông (thuộc ``(4, 8, 16)``).

    Raises:
        ValueError: Nếu sai số chiều, sai ``dtype``, sai ``size`` hoặc khối vượt biên ảnh.
    """
    if rec_plane.ndim != 2:
        raise ValueError(f"Mặt phẳng rec_plane phải là mảng 2D, nhận được shape {rec_plane.shape}.")
    if rec_plane.dtype != np.uint8:
        raise ValueError(f"Mặt phẳng rec_plane phải có dtype uint8, nhận được {rec_plane.dtype}.")
    if size not in _SUPPORTED_SIZES:
        raise ValueError(f"Kích thước khối size phải thuộc {_SUPPORTED_SIZES}, nhận được {size}.")

    h, w = rec_plane.shape
    if r < 0 or c < 0 or r + size > h or c + size > w:
        raise ValueError(
            f"Khối tọa độ ({r}, {c}) kích thước {size}x{size} vượt ngoài khung hình ({h}, {w})."
        )


def _predict_dc(
    rec_plane: np.ndarray,
    r: int,
    c: int,
    size: int,
) -> np.ndarray:
    """Tính giá trị dự đoán DC hoàn toàn bằng số nguyên dựa trên các biên sẵn có.

    Args:
        rec_plane: Mặt phẳng ảnh đã tái tạo ``(H, W)`` kiểu ``uint8``.
        r: Chỉ số hàng góc trên-trái của khối.
        c: Chỉ số cột góc trên-trái của khối.
        size: Kích thước cạnh khối vuông (``4``, ``8`` hoặc ``16``).

    Returns:
        Khối dự đoán phẳng ``(size, size)`` kiểu ``uint8`` chứa giá trị DC đồng nhất.
    """
    # Tránh đọc chỉ số -1 khi r == 0 hoặc c == 0 vì Python sẽ cuộn sang mép đối diện.
    has_top = r > 0
    has_left = c > 0
    shift = int(np.log2(size))

    if has_top and has_left:
        # Dùng int32 khi cộng tổng biên để tránh tràn số khi cộng nhiều mẫu uint8.
        top_sum = int(np.sum(rec_plane[r - 1, c : c + size], dtype=np.int32))
        left_sum = int(np.sum(rec_plane[r : r + size, c - 1], dtype=np.int32))
        # Chia cho 2*size kèm cộng bù nửa mẫu số (size) để làm tròn nguyên chuẩn xác.
        dc_val = (top_sum + left_sum + size) >> (shift + 1)
    elif has_top:
        top_sum = int(np.sum(rec_plane[r - 1, c : c + size], dtype=np.int32))
        dc_val = (top_sum + (size >> 1)) >> shift
    elif has_left:
        left_sum = int(np.sum(rec_plane[r : r + size, c - 1], dtype=np.int32))
        dc_val = (left_sum + (size >> 1)) >> shift
    else:
        dc_val = DEFAULT_DC_VALUE

    return np.full((size, size), dc_val, dtype=np.uint8)


def _predict_planar(
    rec_plane: np.ndarray,
    r: int,
    c: int,
    size: int,
) -> np.ndarray:
    """Nội suy mặt phẳng dốc tuyến tính từ hàng trên T, cột trái L và góc trên-trái TL.

    Áp dụng thuật toán số nguyên chuẩn H.264 Intra Plane: ước lượng độ dốc ngang/dọc
    bằng tổng có trọng số đối xứng quanh tâm khối, chuẩn hóa về thang nhân 32 và
    dịch phải 5 bit để Encoder và Decoder khớp nhau tuyệt đối.

    Args:
        rec_plane: Mặt phẳng ảnh đã tái tạo ``(H, W)`` kiểu ``uint8``.
        r: Chỉ số hàng góc trên-trái của khối.
        c: Chỉ số cột góc trên-trái của khối.
        size: Kích thước cạnh khối vuông (``4``, ``8`` hoặc ``16``).

    Returns:
        Khối dự đoán ``(size, size)`` kiểu ``uint8`` dạng contiguous.
    """
    has_top = r > 0
    has_left = c > 0

    if not has_top and not has_left:
        return np.full((size, size), DEFAULT_DC_VALUE, dtype=np.uint8)
    if not has_top:
        left_col = rec_plane[r : r + size, c - 1 : c]
        return np.ascontiguousarray(np.repeat(left_col, size, axis=1))
    if not has_left:
        top_row = rec_plane[r - 1 : r, c : c + size]
        return np.ascontiguousarray(np.repeat(top_row, size, axis=0))

    # Ghép thêm pixel góc TL vào vị trí 0 để đoạn [-1 .. size-1] có tâm đối xứng nguyên.
    top_ext = np.empty(size + 1, dtype=np.int32)
    top_ext[0] = int(rec_plane[r - 1, c - 1])
    top_ext[1:] = rec_plane[r - 1, c : c + size].astype(np.int32)

    left_ext = np.empty(size + 1, dtype=np.int32)
    left_ext[0] = top_ext[0]
    left_ext[1:] = rec_plane[r : r + size, c - 1].astype(np.int32)

    half = size // 2
    weights = np.arange(1, half + 1, dtype=np.int32)
    # Trừ đối xứng nửa phải cho nửa trái (top_ext[1+x] là T[x], top_ext[0] là TL).
    h_grad = int(np.sum(weights * (top_ext[half + 1 :] - top_ext[half - 1 :: -1])))
    v_grad = int(np.sum(weights * (left_ext[half + 1 :] - left_ext[half - 1 :: -1])))

    # Chuẩn hóa độ dốc về xấp xỉ 32 lần gradient thực sao cho phép dịch >> 5 dùng chung.
    if size == 16:
        b = (5 * h_grad + 32) >> 6
        c_grad = (5 * v_grad + 32) >> 6
    elif size == 8:
        b = (17 * h_grad + 16) >> 5
        c_grad = (17 * v_grad + 16) >> 5
    else:  # size == 4
        b = (51 * h_grad + 8) >> 4
        c_grad = (51 * v_grad + 8) >> 4

    # Điểm (center_offset, center_offset) là trung điểm đoạn [-1 .. size-1].
    a = 16 * (int(top_ext[-1]) + int(left_ext[-1]))
    center_offset = half - 1
    yy, xx = np.mgrid[0:size, 0:size]
    pred_i32 = (a + b * (xx - center_offset) + c_grad * (yy - center_offset) + 16) >> 5
    return np.ascontiguousarray(np.clip(pred_i32, 0, 255).astype(np.uint8))


def predict_intra_block(
    rec_plane: np.ndarray,
    r: int,
    c: int,
    size: int,
    mode: int,
) -> np.ndarray:
    """Sinh khối dự đoán nội khung nhân quả từ các pixel lân cận đã tái tạo.

    Hàm chỉ đọc hàng ngay phía trên ``rec_plane[r-1, c:c+size]``, cột ngay bên trái
    ``rec_plane[r:r+size, c-1]`` và góc trên-trái ``rec_plane[r-1, c-1]`` nên đảm bảo
    đồng nhất tuyệt đối giữa vòng tái tạo của Encoder và bộ giải mã Decoder.

    Args:
        rec_plane: Mặt phẳng ảnh đã tái tạo (Luma hoặc Chroma) ``(H, W)`` kiểu ``uint8``.
        r: Chỉ số hàng góc trên-trái của khối cần dự đoán.
        c: Chỉ số cột góc trên-trái của khối cần dự đoán.
        size: Kích thước cạnh khối vuông (``16``, ``8`` hoặc ``4``).
        mode: Mã chế độ dự đoán (``0=VERTICAL``, ``1=HORIZONTAL``, ``2=DC``, ``3=PLANAR_DIAG``).

    Returns:
        Khối dự đoán kích thước ``(size, size)`` kiểu ``uint8`` dạng contiguous.

    Raises:
        ValueError: Nếu ``rec_plane``, tọa độ ``(r, c)``, ``size`` hoặc ``mode`` không hợp lệ.
    """
    _validate_block_region(rec_plane, r, c, size)

    try:
        intra_mode = IntraMode(int(mode))
    except ValueError as exc:
        raise ValueError(f"Chế độ Intra phải nằm trong 0..3, nhận được {mode}.") from exc

    if intra_mode == IntraMode.VERTICAL:
        if r == 0:
            return np.full((size, size), DEFAULT_DC_VALUE, dtype=np.uint8)
        # Cắt r-1:r để giữ mảng 2D (1, size), giúp np.repeat lặp dọc đúng size hàng.
        top_row = rec_plane[r - 1 : r, c : c + size]
        return np.ascontiguousarray(np.repeat(top_row, size, axis=0))

    if intra_mode == IntraMode.HORIZONTAL:
        if c == 0:
            return np.full((size, size), DEFAULT_DC_VALUE, dtype=np.uint8)
        # Cắt c-1:c để giữ mảng 2D (size, 1), giúp np.repeat lặp ngang đúng size cột.
        left_col = rec_plane[r : r + size, c - 1 : c]
        return np.ascontiguousarray(np.repeat(left_col, size, axis=1))

    if intra_mode == IntraMode.DC:
        return _predict_dc(rec_plane, r, c, size)

    return _predict_planar(rec_plane, r, c, size)


def select_best_intra_mode(
    cur_blk: np.ndarray,
    rec_plane: np.ndarray,
    r: int,
    c: int,
    size: int,
) -> tuple[int, np.ndarray, int]:
    """Đánh giá tất cả 4 chế độ Intra và chọn chế độ có tổng sai khác tuyệt đối (SAD) nhỏ nhất.

    Args:
        cur_blk: Khối ảnh gốc hiện tại kích thước ``(size, size)`` kiểu ``uint8``.
        rec_plane: Mặt phẳng ảnh đã tái tạo ``(H, W)`` kiểu ``uint8``.
        r: Chỉ số hàng góc trên-trái của khối.
        c: Chỉ số cột góc trên-trái của khối.
        size: Kích thước cạnh khối (``16``, ``8`` hoặc ``4``).

    Returns:
        Bộ ba ``(best_mode, pred, sad)``, trong đó:
        - ``best_mode``: Số nguyên ``0..3`` của chế độ tối ưu.
        - ``pred``: Khối dự đoán ``(size, size)`` kiểu ``uint8``.
        - ``sad``: Tổng trị tuyệt đối sai số kiểu ``int``.

    Raises:
        ValueError: Nếu ``cur_blk`` không khớp ``(size, size)`` hoặc sai ``dtype == uint8``.
    """
    _validate_block_region(rec_plane, r, c, size)
    if cur_blk.shape != (size, size) or cur_blk.dtype != np.uint8:
        raise ValueError(
            f"cur_blk phải có shape ({size}, {size}) và dtype uint8, "
            f"nhận được {cur_blk.shape}, {cur_blk.dtype}."
        )

    # Ép int32 trước khi trừ để tránh tràn số âm (underflow) trên kiểu uint8.
    cur_i32 = cur_blk.astype(np.int32)
    best_mode = 0
    best_pred = np.empty((size, size), dtype=np.uint8)
    best_sad = 1 << 60

    for mode in IntraMode:
        pred = predict_intra_block(rec_plane, r, c, size, int(mode))
        sad = int(np.sum(np.abs(cur_i32 - pred.astype(np.int32))))
        if sad < best_sad:
            best_sad = sad
            best_mode = int(mode)
            best_pred = pred

    return best_mode, best_pred, best_sad
