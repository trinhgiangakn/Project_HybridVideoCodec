"""Biến đổi Integer 4x4 DCT/IDCT chuẩn H.264 và lượng tử hóa Deadzone."""

from __future__ import annotations

import numpy as np

from hvc.types import ZIGZAG_4X4

MIN_QP: int = 0
MAX_QP: int = 51

# Bảng ánh xạ ngược từ vị trí zigzag 1D về chỉ số phẳng (row * 4 + col) của khối 4x4.
INV_ZIGZAG_4X4: np.ndarray = np.argsort(ZIGZAG_4X4).astype(np.int32)

# Ma trận lõi số nguyên thuận C_f chuẩn ITU-T H.264 (W = C_f @ X @ C_f^T).
CF_MATRIX: np.ndarray = np.array(
    [
        [1, 1, 1, 1],
        [2, 1, -1, -2],
        [1, -1, -1, 1],
        [1, -2, 2, -1],
    ],
    dtype=np.int64,
)


def _build_scaling_tables(
    a_vals: tuple[int, ...],
    b_vals: tuple[int, ...],
    c_vals: tuple[int, ...],
) -> np.ndarray:
    """Dựng bảng hệ số nhân kích thước ``(6, 4, 4)`` cho ``QP % 6`` trong ``0..5``.

    Quy tắc đặt hệ số theo tính chẵn/lẻ của chỉ số hàng ``i`` và cột ``j``:
    - ``(even, even)``: ``a``
    - ``(odd, odd)``: ``b``
    - ``(even, odd)`` và ``(odd, even)``: ``c``

    Args:
        a_vals: 6 hệ số cho các vị trí chẵn-chẵn.
        b_vals: 6 hệ số cho các vị trí lẻ-lẻ.
        c_vals: 6 hệ số cho các vị trí chẵn-lẻ và lẻ-chẵn.

    Returns:
        Mảng hệ số ``(6, 4, 4)`` kiểu ``int64``.
    """
    tables = np.empty((6, 4, 4), dtype=np.int64)
    for k in range(6):
        a, b, c = a_vals[k], b_vals[k], c_vals[k]
        tables[k] = np.array(
            [
                [a, c, a, c],
                [c, b, c, b],
                [a, c, a, c],
                [c, b, c, b],
            ],
            dtype=np.int64,
        )
    return tables


# Bảng hệ số nhân lượng tử hóa thuận (MF) và giải lượng tử (V) chuẩn ITU-T H.264.
MF_TABLES: np.ndarray = _build_scaling_tables(
    a_vals=(13107, 11916, 10082, 9362, 8192, 7282),
    b_vals=(5243, 4660, 4194, 3647, 3355, 2893),
    c_vals=(8066, 7490, 6554, 5825, 5243, 4559),
)

V_TABLES: np.ndarray = _build_scaling_tables(
    a_vals=(10, 11, 13, 14, 16, 18),
    b_vals=(16, 18, 20, 23, 25, 29),
    c_vals=(13, 14, 16, 18, 20, 23),
)


def _validate_qp(qp: int) -> tuple[int, int]:
    """Kiểm tra tham số lượng tử ``qp`` và tách thành ``(qp // 6, qp % 6)``.

    Args:
        qp: Tham số lượng tử hóa nguyên trong đoạn ``[0, 51]``.

    Returns:
        Bộ ``(qp_per, qp_rem)`` tương ứng với thương và số dư khi chia cho ``6``.

    Raises:
        ValueError: Nếu ``qp`` không nằm trong ``[0, 51]`` hoặc không phải số nguyên.
    """
    if isinstance(qp, bool) or not isinstance(qp, (int, np.integer)):
        raise ValueError(f"qp phải là số nguyên trong [{MIN_QP}, {MAX_QP}], nhận được {qp!r}.")
    qp_int = int(qp)
    if qp_int < MIN_QP or qp_int > MAX_QP:
        raise ValueError(f"qp phải nằm trong [{MIN_QP}, {MAX_QP}], nhận được {qp_int}.")
    return qp_int // 6, qp_int % 6


def _idct_1d_butterfly(blocks: np.ndarray, axis: int) -> np.ndarray:
    """Thực hiện biến đổi ngược cánh bướm 1D số nguyên chuẩn H.264 dọc theo một trục.

    Công thức với 4 phần tử ``(w0, w1, w2, w3)``:
        ``e0 = w0 + w2``, ``e1 = w0 - w2``,
        ``e2 = (w1 >> 1) - w3``, ``e3 = w1 + (w3 >> 1)``,
        đầu ra ``(e0 + e3, e1 + e2, e1 - e2, e0 - e3)``.

    Args:
        blocks: Mảng hệ số lô ``(N, 4, 4)`` kiểu ``int64``.
        axis: Trục biến đổi (``2`` theo hàng ngang, ``1`` theo cột dọc).

    Returns:
        Mảng kết quả cùng shape ``(N, 4, 4)`` kiểu ``int64``.
    """
    if axis == 2:
        w0, w1, w2, w3 = blocks[:, :, 0], blocks[:, :, 1], blocks[:, :, 2], blocks[:, :, 3]
    else:
        w0, w1, w2, w3 = blocks[:, 0, :], blocks[:, 1, :], blocks[:, 2, :], blocks[:, 3, :]

    e0 = w0 + w2
    e1 = w0 - w2
    # Dịch phải số học 1 bit giữ chính xác hệ số 1/2 của ma trận ngược H.264.
    e2 = (w1 >> 1) - w3
    e3 = w1 + (w3 >> 1)

    x0 = e0 + e3
    x1 = e1 + e2
    x2 = e1 - e2
    x3 = e0 - e3
    return np.stack((x0, x1, x2, x3), axis=axis)


def forward_4x4_dct(res_blocks: np.ndarray) -> np.ndarray:
    """Tính biến đổi thuận Integer 4x4 DCT: ``W = C_f @ X @ C_f^T``.

    Args:
        res_blocks: Lô khối phần dư ``(N, 4, 4)`` kiểu ``int16``.

    Returns:
        Lô ma trận hệ số nguyên ``(N, 4, 4)`` kiểu ``int64``.

    Raises:
        ValueError: Nếu ``res_blocks`` sai số chiều, kích thước hoặc ``dtype``.
    """
    if res_blocks.ndim != 3 or res_blocks.shape[1:] != (4, 4):
        raise ValueError(f"res_blocks phải có shape (N, 4, 4), nhận được {res_blocks.shape}.")
    if res_blocks.dtype != np.int16:
        raise ValueError(f"res_blocks phải có dtype int16, nhận được {res_blocks.dtype}.")

    x = res_blocks.astype(np.int64)
    # Tận dụng broadcast của NumPy để biến đổi đồng loạt N khối 4x4 bằng số nguyên.
    return (CF_MATRIX @ x) @ CF_MATRIX.T


def inverse_4x4_idct(scaled_blocks: np.ndarray) -> np.ndarray:
    """Thực hiện biến đổi ngược Integer 4x4 IDCT cánh bướm và dịch phải 6 bit.

    Args:
        scaled_blocks: Lô ma trận đã giải lượng tử ``(N, 4, 4)`` kiểu ``int64``.

    Returns:
        Lô khối phần dư tái tạo ``(N, 4, 4)`` kiểu ``int16`` dạng contiguous.

    Raises:
        ValueError: Nếu ``scaled_blocks`` không có shape ``(N, 4, 4)``.
    """
    if scaled_blocks.ndim != 3 or scaled_blocks.shape[1:] != (4, 4):
        raise ValueError(
            f"scaled_blocks phải có shape (N, 4, 4), nhận được {scaled_blocks.shape}."
        )
    if scaled_blocks.shape[0] == 0:
        return np.empty((0, 4, 4), dtype=np.int16)

    tmp = _idct_1d_butterfly(scaled_blocks.astype(np.int64, copy=False), axis=2)
    rec = _idct_1d_butterfly(tmp, axis=1)
    # Cộng bù 32 (nửa của 64) rồi dịch phải 6 bit để làm tròn nguyên chuẩn H.264.
    rec_shifted = (rec + 32) >> 6
    return np.ascontiguousarray(np.clip(rec_shifted, -32768, 32767).astype(np.int16))


def forward_4x4_quant(
    res_blocks: np.ndarray,
    qp: int,
    is_intra: bool,
) -> np.ndarray:
    """Biến đổi Integer 4x4 DCT, lượng tử hóa Deadzone và quét zigzag cho lô khối phần dư.

    Args:
        res_blocks: Lô khối phần dư ``(N, 4, 4)`` kiểu ``int16``.
        qp: Tham số lượng tử hóa nguyên trong đoạn ``[0, 51]``.
        is_intra: ``True`` dùng Deadzone ``2^qbits // 3`` (Intra),
            ``False`` dùng ``2^qbits // 6`` (Inter).

    Returns:
        Lô hệ số lượng tử hóa đã quét zigzag ``(N, 16)`` kiểu ``int32`` dạng contiguous.

    Raises:
        ValueError: Nếu ``res_blocks`` hoặc ``qp`` không hợp lệ.
    """
    qp_per, qp_rem = _validate_qp(qp)
    w = forward_4x4_dct(res_blocks)
    if w.shape[0] == 0:
        return np.empty((0, 16), dtype=np.int32)

    qbits = 15 + qp_per
    # Bù Deadzone: Inter nhỏ hơn Intra để ưu tiên triệt tiêu các hệ số nhiễu nhỏ về 0.
    offset = (1 << qbits) // 3 if is_intra else (1 << qbits) // 6
    mf = MF_TABLES[qp_rem]

    # Tính trên trị tuyệt đối rồi gắn lại dấu để vùng Deadzone đối xứng quanh 0.
    mag = (np.abs(w) * mf + offset) >> qbits
    q_mat = np.where(w < 0, -mag, mag)

    q_flat = q_mat.reshape(-1, 16)
    return np.ascontiguousarray(q_flat[:, ZIGZAG_4X4].astype(np.int32))


def inverse_4x4_dequant(
    q_zigzag: np.ndarray,
    qp: int,
) -> np.ndarray:
    """Khôi phục thứ tự 2D từ zigzag, giải lượng tử và biến đổi ngược Integer 4x4 IDCT.

    Args:
        q_zigzag: Lô hệ số lượng tử hóa đã quét zigzag ``(N, 16)`` kiểu ``int32``.
        qp: Tham số lượng tử hóa nguyên trong đoạn ``[0, 51]``.

    Returns:
        Lô khối phần dư tái tạo ``(N, 4, 4)`` kiểu ``int16`` dạng contiguous.

    Raises:
        ValueError: Nếu ``q_zigzag`` sai shape, sai ``dtype`` hoặc ``qp`` ngoài ``[0, 51]``.
    """
    qp_per, qp_rem = _validate_qp(qp)
    if q_zigzag.ndim != 2 or q_zigzag.shape[1] != 16:
        raise ValueError(f"q_zigzag phải có shape (N, 16), nhận được {q_zigzag.shape}.")
    if q_zigzag.dtype != np.int32:
        raise ValueError(f"q_zigzag phải có dtype int32, nhận được {q_zigzag.dtype}.")
    if q_zigzag.shape[0] == 0:
        return np.empty((0, 4, 4), dtype=np.int16)

    q_mat = q_zigzag[:, INV_ZIGZAG_4X4].reshape(-1, 4, 4).astype(np.int64)
    v_scale = V_TABLES[qp_rem]
    # Dịch trái qp_per bit nhân với 2^(QP // 6) để khôi phục đúng thang biên độ theo QP.
    scaled = (q_mat * v_scale) << qp_per
    return inverse_4x4_idct(scaled)
