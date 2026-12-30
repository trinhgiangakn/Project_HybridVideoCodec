"""Bộ lọc khử khối thích nghi trong vòng lặp (In-loop Adaptive Deblocking Filter).

Chạy giống hệt nhau ở cuối vòng tái tạo của Encoder và ở Decoder (giữ Zero-Drift):
  1. Tính độ mạnh biên BS cho mọi cạnh của lưới khối 4x4 (luma):
       BS = 4  cạnh nằm trên ranh giới Macroblock và một bên là MB Intra
       BS = 3  cạnh bên trong MB Intra
       BS = 2  một trong hai khối 4x4 có hệ số DCT khác 0 (CBF != 0)
       BS = 1  hai khối khác chế độ, hoặc |dMVx| >= 2 hoặc |dMVy| >= 2 (half-pel, tức >= 1 pixel)
       BS = 0  không lọc
  2. Lọc lần lượt TẤT CẢ cạnh dọc (trái -> phải) rồi TẤT CẢ cạnh ngang (trên -> dưới).
     Chỉ lọc khi |p0-q0| < alpha(QP), |p1-p0| < beta(QP), |q1-q0| < beta(QP):
     bước nhảy nhỏ (nhiễu ô vuông do lượng tử) bị làm mượt, cạnh thật tương phản cao được giữ nguyên.
  3. Chroma dùng lại BS của cạnh luma tương ứng; cạnh chroma nằm cách nhau 4 mẫu chroma.

Bảng alpha, beta (Bảng 8-16) và tC0 (Bảng 8-17) lấy theo chuẩn ITU-T H.264, chỉ số = QP.
"""
from __future__ import annotations

from typing import Any, Callable, TypeVar, overload

import numpy as np
try:
    from numba import njit
except ImportError:
    _F = TypeVar("_F", bound=Callable[..., Any])

    @overload
    def njit(fn: _F, **_kwargs: Any) -> _F: ...
    @overload
    def njit(fn: None = None, **_kwargs: Any) -> Callable[[_F], _F]: ...
    def njit(fn: Any = None, **_kwargs: Any) -> Any:
        """Decorator no-op dự phòng khi môi trường chưa cài đặt ``numba``.

        Args:
            fn: Hàm cần bọc trực tiếp (hoặc ``None`` khi gọi kèm tham số từ khóa).
            **_kwargs: Các tham số cấu hình Numba bị bỏ qua.

        Returns:
            Hàm gốc hoặc decorator giữ nguyên hàm gốc.
        """
        if fn is None:
            return lambda f: f
        return fn

ALPHA_TABLE = np.array(
    [0] * 16
    + [4, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 17, 20, 22, 25, 28]
    + [32, 36, 40, 45, 50, 56, 63, 71, 80, 90, 101, 113, 127, 144, 162, 182]
    + [203, 226, 255, 255],
    dtype=np.int32,
)
BETA_TABLE = np.array(
    [0] * 16
    + [2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 6, 6, 7, 7, 8, 8]
    + [9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16]
    + [17, 17, 18, 18],
    dtype=np.int32,
)
TC0_TABLE = np.array(
    [[0, 0, 0]] * 17
    + [[0, 0, 1]] * 4
    + [[0, 1, 1]] * 2
    + [[1, 1, 1]] * 4
    + [[1, 1, 2]] * 4
    + [[1, 2, 3]] * 2
    + [[2, 2, 3], [2, 2, 4], [2, 3, 4], [2, 3, 4], [3, 3, 5], [3, 4, 6], [3, 4, 6]]
    + [[4, 5, 7], [4, 5, 8], [4, 6, 9], [5, 7, 10], [6, 8, 11], [6, 8, 13], [7, 10, 14]]
    + [[8, 11, 16], [9, 12, 18], [10, 13, 20], [11, 15, 23], [13, 17, 25]],
    dtype=np.int32,
)
assert ALPHA_TABLE.shape == (52,) and BETA_TABLE.shape == (52,) and TC0_TABLE.shape == (52, 3)

INTRA_MODE_VALUES = (0, 1, 5)  # MBMode.I_16x16, I_8x8, P_INTRA


def alpha_beta(qp: int) -> tuple[int, int]:
    """Tra hai ngưỡng lọc khử khối ``(alpha, beta)`` chuẩn H.264 theo ``qp``.

    Args:
        qp: Tham số lượng tử hóa (tự kẹp về ``[0, 51]``).

    Returns:
        Cặp ngưỡng nguyên ``(alpha, beta)``.
    """
    idx = int(np.clip(qp, 0, 51))
    return int(ALPHA_TABLE[idx]), int(BETA_TABLE[idx])


# ----------------------------------------------------------------------------
# Boundary Strength
# ----------------------------------------------------------------------------
@njit(cache=True, inline="always")
def _is_intra(mode: int) -> bool:
    """Kiểm tra mã chế độ Macroblock có thuộc nhóm Intra hay không.

    Args:
        mode: Mã số nguyên của chế độ Macroblock.

    Returns:
        ``True`` nếu là ``I_16x16``, ``I_8x8`` hoặc ``P_INTRA``.
    """
    return mode == 0 or mode == 1 or mode == 5


@njit(cache=True)
def _bs_pair(mb_modes, mv_field, cbf, pby, pbx, qby, qbx, mb_edge) -> int:
    """Tính cường độ biên ``BS`` (``0..4``) cho một cặp khối ``4x4`` kề nhau.

    Args:
        mb_modes: Mảng chế độ từng Macroblock ``(mb_rows, mb_cols)``.
        mv_field: Trường vector chuyển động ``(mb_rows, mb_cols, 4, 2)``.
        cbf: Lưới cờ ``CBF`` của các khối ``4x4`` độ sáng.
        pby: Chỉ số hàng khối ``4x4`` phía ``p``.
        pbx: Chỉ số cột khối ``4x4`` phía ``p``.
        qby: Chỉ số hàng khối ``4x4`` phía ``q``.
        qbx: Chỉ số cột khối ``4x4`` phía ``q``.
        mb_edge: ``True`` nếu cạnh nằm trên ranh giới Macroblock ``16x16``.

    Returns:
        Giá trị cường độ biên ``BS`` trong ``0..4``.
    """
    mp = mb_modes[pby >> 2, pbx >> 2]
    mq = mb_modes[qby >> 2, qbx >> 2]
    if _is_intra(mp) or _is_intra(mq):
        return 4 if mb_edge else 3
    if cbf[pby, pbx] != 0 or cbf[qby, qbx] != 0:
        return 2
    if mp != mq:
        return 1
    sp = ((pby & 3) >> 1) * 2 + ((pbx & 3) >> 1)  # chỉ số khối 8x8 trong MB (Z-scan)
    sq = ((qby & 3) >> 1) * 2 + ((qbx & 3) >> 1)
    dx = abs(np.int32(mv_field[pby >> 2, pbx >> 2, sp, 0]) - np.int32(mv_field[qby >> 2, qbx >> 2, sq, 0]))
    dy = abs(np.int32(mv_field[pby >> 2, pbx >> 2, sp, 1]) - np.int32(mv_field[qby >> 2, qbx >> 2, sq, 1]))
    if dx >= 2 or dy >= 2:
        return 1
    return 0


@njit(cache=True)
def _compute_bs(mb_modes, mv_field, cbf):
    """Tính hai ma trận cường độ biên dọc và ngang cho lưới khối ``4x4`` toàn khung.

    Args:
        mb_modes: Mảng chế độ Macroblock ``(mb_rows, mb_cols)`` kiểu ``int32``.
        mv_field: Trường vector chuyển động ``(mb_rows, mb_cols, 4, 2)`` kiểu ``int16``.
        cbf: Lưới cờ ``CBF`` kích thước ``(H//4, W//4)`` kiểu ``uint8``.

    Returns:
        Bộ ``(bs_v, bs_h)`` cùng kích thước ``(H//4, W//4)`` kiểu ``uint8``.
    """
    h4, w4 = cbf.shape
    bs_v = np.zeros((h4, w4), dtype=np.uint8)  # cạnh dọc bên TRÁI khối (by, bx)
    bs_h = np.zeros((h4, w4), dtype=np.uint8)  # cạnh ngang phía TRÊN khối (by, bx)
    for by in range(h4):
        for bx in range(1, w4):
            bs_v[by, bx] = _bs_pair(mb_modes, mv_field, cbf, by, bx - 1, by, bx, (bx & 3) == 0)
    for by in range(1, h4):
        for bx in range(w4):
            bs_h[by, bx] = _bs_pair(mb_modes, mv_field, cbf, by - 1, bx, by, bx, (by & 3) == 0)
    return bs_v, bs_h


def compute_boundary_strength(mb_modes, mv_field, cbf_grid):
    """Tính hai ma trận cường độ biên ``(bs_v, bs_h)`` trên lưới khối ``4x4``.

    Args:
        mb_modes: Mảng chế độ Macroblock ``(mb_rows, mb_cols)``.
        mv_field: Trường vector chuyển động ``(mb_rows, mb_cols, 4, 2)``.
        cbf_grid: Lưới cờ ``CBF`` kích thước ``(H//4, W//4)``.

    Returns:
        Bộ ``(bs_v, bs_h)`` kích thước ``(H//4, W//4)`` kiểu ``uint8``.
    """
    return _compute_bs(
        np.ascontiguousarray(mb_modes, dtype=np.int32),
        np.ascontiguousarray(mv_field, dtype=np.int16),
        np.ascontiguousarray(cbf_grid, dtype=np.uint8),
    )


# ----------------------------------------------------------------------------
# Bộ lọc mẫu
# ----------------------------------------------------------------------------
@njit(cache=True, inline="always")
def _clip3(lo, hi, v):
    """Kẹp giá trị nguyên ``v`` vào đoạn ``[lo, hi]``.

    Args:
        lo: Cận dưới.
        hi: Cận trên.
        v: Giá trị cần kẹp.

    Returns:
        Giá trị đã kẹp trong ``[lo, hi]``.
    """
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@njit(cache=True)
def _filter_luma_line(p3, p2, p1, p0, q0, q1, q2, q3, bs, alpha, beta, tc0):
    """Lọc khử khối một hàng/cột 8 mẫu độ sáng quanh cạnh theo cường độ ``bs``.

    Args:
        p3: Mẫu độ sáng cách cạnh 4 pixel phía ``p``.
        p2: Mẫu độ sáng cách cạnh 3 pixel phía ``p``.
        p1: Mẫu độ sáng cách cạnh 2 pixel phía ``p``.
        p0: Mẫu độ sáng sát cạnh phía ``p``.
        q0: Mẫu độ sáng sát cạnh phía ``q``.
        q1: Mẫu độ sáng cách cạnh 2 pixel phía ``q``.
        q2: Mẫu độ sáng cách cạnh 3 pixel phía ``q``.
        q3: Mẫu độ sáng cách cạnh 4 pixel phía ``q``.
        bs: Cường độ biên (``1..4``).
        alpha: Ngưỡng chênh lệch biên ``alpha(QP)``.
        beta: Ngưỡng độ phẳng ``beta(QP)``.
        tc0: Ba giá trị giới hạn chỉnh sửa ứng với ``BS = 1, 2, 3``.

    Returns:
        Bộ sáu mẫu đã lọc ``(np2, np1, np0, nq0, nq1, nq2)``.
    """
    np2, np1, np0, nq0, nq1, nq2 = p2, p1, p0, q0, q1, q2
    if not (abs(p0 - q0) < alpha and abs(p1 - p0) < beta and abs(q1 - q0) < beta):
        return np2, np1, np0, nq0, nq1, nq2
    ap = abs(p2 - p0)
    aq = abs(q2 - q0)
    if bs < 4:
        t0 = tc0[bs - 1]
        tc = t0 + (1 if ap < beta else 0) + (1 if aq < beta else 0)
        delta = _clip3(-tc, tc, (((q0 - p0) << 2) + (p1 - q1) + 4) >> 3)
        np0 = _clip3(0, 255, p0 + delta)
        nq0 = _clip3(0, 255, q0 - delta)
        if ap < beta:
            np1 = _clip3(0, 255, p1 + _clip3(-t0, t0, (p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1))
        if aq < beta:
            nq1 = _clip3(0, 255, q1 + _clip3(-t0, t0, (q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1))
    else:
        small_gap = abs(p0 - q0) < ((alpha >> 2) + 2)
        if ap < beta and small_gap:
            np0 = (p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3
            np1 = (p2 + p1 + p0 + q0 + 2) >> 2
            np2 = (2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3
        else:
            np0 = (2 * p1 + p0 + q1 + 2) >> 2
        if aq < beta and small_gap:
            nq0 = (p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3
            nq1 = (p0 + q0 + q1 + q2 + 2) >> 2
            nq2 = (2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3
        else:
            nq0 = (2 * q1 + q0 + p1 + 2) >> 2
    return np2, np1, np0, nq0, nq1, nq2


@njit(cache=True)
def _filter_chroma_line(p1, p0, q0, q1, bs, alpha, beta, tc0):
    """Lọc khử khối một hàng/cột 4 mẫu sắc độ quanh cạnh theo cường độ ``bs``.

    Args:
        p1: Mẫu sắc độ cách cạnh 2 pixel phía ``p``.
        p0: Mẫu sắc độ sát cạnh phía ``p``.
        q0: Mẫu sắc độ sát cạnh phía ``q``.
        q1: Mẫu sắc độ cách cạnh 2 pixel phía ``q``.
        bs: Cường độ biên (``1..4``).
        alpha: Ngưỡng chênh lệch biên ``alpha(QP)``.
        beta: Ngưỡng độ phẳng ``beta(QP)``.
        tc0: Ba giá trị giới hạn chỉnh sửa ứng với ``BS = 1, 2, 3``.

    Returns:
        Cặp mẫu sát cạnh sau lọc ``(np0, nq0)``.
    """
    if not (abs(p0 - q0) < alpha and abs(p1 - p0) < beta and abs(q1 - q0) < beta):
        return p0, q0
    if bs < 4:
        tc = tc0[bs - 1] + 1
        delta = _clip3(-tc, tc, (((q0 - p0) << 2) + (p1 - q1) + 4) >> 3)
        return _clip3(0, 255, p0 + delta), _clip3(0, 255, q0 - delta)
    return (2 * p1 + p0 + q1 + 2) >> 2, (2 * q1 + q0 + p1 + 2) >> 2


@njit(cache=True)
def _deblock_luma(img, bs_v, bs_h, alpha, beta, tc0):
    """Áp dụng lọc khử khối tại chỗ trên kênh độ sáng (cạnh dọc trước, cạnh ngang sau).

    Args:
        img: Mảng độ sáng 2D kiểu ``int32`` được cập nhật trực tiếp.
        bs_v: Ma trận cường độ biên dọc.
        bs_h: Ma trận cường độ biên ngang.
        alpha: Ngưỡng ``alpha(QP)``.
        beta: Ngưỡng ``beta(QP)``.
        tc0: Mảng giới hạn chỉnh sửa theo ``BS``.
    """
    h, w = img.shape
    # 1) Cạnh dọc, từ trái sang phải
    for bx in range(1, w >> 2):
        x = bx << 2
        for y in range(h):
            bs = bs_v[y >> 2, bx]
            if bs == 0:
                continue
            r = _filter_luma_line(
                img[y, x - 4], img[y, x - 3], img[y, x - 2], img[y, x - 1],
                img[y, x], img[y, x + 1], img[y, x + 2], img[y, x + 3],
                bs, alpha, beta, tc0,
            )
            img[y, x - 3], img[y, x - 2], img[y, x - 1] = r[0], r[1], r[2]
            img[y, x], img[y, x + 1], img[y, x + 2] = r[3], r[4], r[5]
    # 2) Cạnh ngang, từ trên xuống dưới
    for by in range(1, h >> 2):
        y = by << 2
        for x in range(w):
            bs = bs_h[by, x >> 2]
            if bs == 0:
                continue
            r = _filter_luma_line(
                img[y - 4, x], img[y - 3, x], img[y - 2, x], img[y - 1, x],
                img[y, x], img[y + 1, x], img[y + 2, x], img[y + 3, x],
                bs, alpha, beta, tc0,
            )
            img[y - 3, x], img[y - 2, x], img[y - 1, x] = r[0], r[1], r[2]
            img[y, x], img[y + 1, x], img[y + 2, x] = r[3], r[4], r[5]


@njit(cache=True)
def _deblock_chroma(img, bs_v, bs_h, alpha, beta, tc0):
    """Áp dụng lọc khử khối tại chỗ trên một kênh sắc độ (cạnh dọc trước, cạnh ngang sau).

    Args:
        img: Mảng sắc độ 2D kiểu ``int32`` được cập nhật trực tiếp.
        bs_v: Ma trận cường độ biên dọc của kênh độ sáng.
        bs_h: Ma trận cường độ biên ngang của kênh độ sáng.
        alpha: Ngưỡng ``alpha(QP)``.
        beta: Ngưỡng ``beta(QP)``.
        tc0: Mảng giới hạn chỉnh sửa theo ``BS``.
    """
    h, w = img.shape
    for xc in range(4, w, 4):
        bx = xc >> 1  # cạnh luma tương ứng: x_luma = 2*xc -> bx = x_luma / 4
        for yc in range(h):
            bs = bs_v[yc >> 1, bx]
            if bs == 0:
                continue
            a, b = _filter_chroma_line(img[yc, xc - 2], img[yc, xc - 1], img[yc, xc], img[yc, xc + 1], bs, alpha, beta, tc0)
            img[yc, xc - 1] = a
            img[yc, xc] = b
    for yc in range(4, h, 4):
        by = yc >> 1
        for xc in range(w):
            bs = bs_h[by, xc >> 1]
            if bs == 0:
                continue
            a, b = _filter_chroma_line(img[yc - 2, xc], img[yc - 1, xc], img[yc, xc], img[yc + 1, xc], bs, alpha, beta, tc0)
            img[yc - 1, xc] = a
            img[yc, xc] = b


def deblock_frame(y, cb, cr, mb_modes, mv_field, cbf_grid, qp: int):
    """Áp dụng bộ lọc khử khối thích nghi trong vòng lặp cho cả 3 kênh Y, Cb, Cr.

    Args:
        y: Mặt phẳng độ chói ``(H, W)`` kiểu ``uint8``.
        cb: Mặt phẳng sắc độ Cb ``(H//2, W//2)`` kiểu ``uint8``.
        cr: Mặt phẳng sắc độ Cr ``(H//2, W//2)`` kiểu ``uint8``.
        mb_modes: Ma trận chế độ từng Macroblock ``(mb_rows, mb_cols)``.
        mv_field: Trường vector chuyển động ``(mb_rows, mb_cols, 4, 2)``.
        cbf_grid: Lưới cờ ``CBF`` kích thước ``(H//4, W//4)`` (có thể ``None``).
        qp: Tham số lượng tử hóa của khung hình.

    Returns:
        Bộ ba ``(y_f, cb_f, cr_f)`` kiểu ``uint8`` sau khi lọc.

    Raises:
        ValueError: Nếu kích thước khung ``y`` không chia hết cho ``16``.
    """
    h, w = y.shape
    if h % 16 or w % 16:
        raise ValueError("Khung Y phải có kích thước bội số của 16")
    if cbf_grid is None:
        cbf_grid = np.zeros((h // 4, w // 4), dtype=np.uint8)
    bs_v, bs_h = compute_boundary_strength(mb_modes, mv_field, cbf_grid)
    idx = int(np.clip(qp, 0, 51))
    alpha, beta = int(ALPHA_TABLE[idx]), int(BETA_TABLE[idx])
    tc0 = TC0_TABLE[idx].copy()

    yf = y.astype(np.int32)
    _deblock_luma(yf, bs_v, bs_h, alpha, beta, tc0)
    out = [yf.astype(np.uint8)]
    for c in (cb, cr):
        cf = c.astype(np.int32)
        _deblock_chroma(cf, bs_v, bs_h, alpha, beta, tc0)
        out.append(cf.astype(np.uint8))
    return out[0], out[1], out[2]
