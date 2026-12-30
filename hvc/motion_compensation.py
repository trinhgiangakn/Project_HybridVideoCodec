"""Bù chuyển động đa pha và dự đoán trung vị vector nhân quả (Median MVP)."""

from __future__ import annotations

import numpy as np


def _get_subblock_mv(mv_grid: np.ndarray, sr: int, sc: int) -> tuple[int, int]:
    """Đọc vector ``(mv_x, mv_y)`` từ ``mv_grid`` theo tọa độ khối con ``8x8`` toàn cục.

    Args:
        mv_grid: Lưới vector chuyển động ``(mb_rows, mb_cols, 4, 2)`` kiểu ``int16``.
        sr: Chỉ số hàng của khối con ``8x8`` trên toàn khung hình.
        sc: Chỉ số cột của khối con ``8x8`` trên toàn khung hình.

    Returns:
        Cặp ``(mv_x, mv_y)`` dạng ``int`` theo đơn vị half-pel.
    """
    mb_r = sr // 2
    mb_c = sc // 2
    sub_idx = (sr % 2) * 2 + (sc % 2)
    mv = mv_grid[mb_r, mb_c, sub_idx]
    return int(mv[0]), int(mv[1])


def predict_mvp(
    mv_grid: np.ndarray,
    mb_r: int,
    mb_c: int,
    sub_idx: int,
) -> tuple[np.int16, np.int16]:
    """Dự đoán vector ``(mvp_x, mvp_y)`` bằng trung vị nhân quả từ các khối lân cận A, B, C/D.

    Args:
        mv_grid: Mảng lưới vector ``(mb_rows, mb_cols, 4, 2)`` kiểu ``int16`` (đơn vị half-pel).
        mb_r: Chỉ số hàng của Macroblock hiện tại.
        mb_c: Chỉ số cột của Macroblock hiện tại.
        sub_idx: Chỉ số khối con ``8x8`` theo thứ tự quét Z-scan (``0..3``).

    Returns:
        Bộ ``(mvp_x, mvp_y)`` kiểu ``np.int16``.
    """
    _, mb_cols, _, _ = mv_grid.shape
    total_sc = mb_cols * 2

    sr = mb_r * 2 + (sub_idx // 2)
    sc = mb_c * 2 + (sub_idx % 2)

    neighbors: list[tuple[int, int]] = []

    # A: lân cận trái.
    if sc > 0:
        neighbors.append(_get_subblock_mv(mv_grid, sr, sc - 1))

    # B: lân cận trên.
    if sr > 0:
        neighbors.append(_get_subblock_mv(mv_grid, sr - 1, sc))

    # C: lân cận trên-phải (không hợp lệ khi vượt biên phải hoặc sub_idx == 3 chưa mã MB phải).
    if sr > 0 and (sc + 1) < total_sc and sub_idx != 3:
        neighbors.append(_get_subblock_mv(mv_grid, sr - 1, sc + 1))
    elif sr > 0 and sc > 0:
        # Dự phòng bằng D: lân cận trên-trái.
        neighbors.append(_get_subblock_mv(mv_grid, sr - 1, sc - 1))

    if not neighbors:
        return np.int16(0), np.int16(0)
    if len(neighbors) == 1:
        return np.int16(neighbors[0][0]), np.int16(neighbors[0][1])

    xs = [mv[0] for mv in neighbors]
    ys = [mv[1] for mv in neighbors]
    mvp_x = int(np.median(xs))
    mvp_y = int(np.median(ys))
    return np.int16(mvp_x), np.int16(mvp_y)


def compensate_luma_block(
    planes: np.ndarray,
    r: int,
    c: int,
    size: int,
    mv_x: int | np.integer,
    mv_y: int | np.integer,
) -> np.ndarray:
    """Trích xuất khối dự đoán độ chói (Luma) bù chuyển động từ 4 mặt phẳng half-pel.

    Args:
        planes: Bốn mặt phẳng tham chiếu half-pel ``(4, H, W)`` kiểu ``uint8``.
            Chỉ số pha: ``0=(0,0)``, ``1=(0.5,0)``, ``2=(0,0.5)``, ``3=(0.5,0.5)``.
        r: Tọa độ hàng góc trên-trái của khối đích.
        c: Tọa độ cột góc trên-trái của khối đích.
        size: Kích thước khối vuông (``16`` hoặc ``8``).
        mv_x: Thành phần ngang của vector chuyển động (đơn vị half-pel).
        mv_y: Thành phần dọc của vector chuyển động (đơn vị half-pel).

    Returns:
        Khối dự đoán độ chói ``(size, size)`` kiểu ``uint8``.
    """
    _, h, w = planes.shape
    mv_x_int = int(mv_x)
    mv_y_int = int(mv_y)

    phase_idx = ((mv_y_int & 1) << 1) | (mv_x_int & 1)
    dx = mv_x_int >> 1
    dy = mv_y_int >> 1

    rows = np.clip(np.arange(r + dy, r + dy + size), 0, h - 1)
    cols = np.clip(np.arange(c + dx, c + dx + size), 0, w - 1)
    return planes[phase_idx][np.ix_(rows, cols)]


def compensate_chroma_block(
    ref_c: np.ndarray,
    r_c: int,
    c_c: int,
    size_c: int,
    mv_x: int | np.integer,
    mv_y: int | np.integer,
) -> np.ndarray:
    """Trích xuất khối dự đoán sắc độ (4:2:0) bằng nội suy song tuyến ``1/4`` điểm ảnh.

    Args:
        ref_c: Mặt phẳng sắc độ tham chiếu tái tạo ``(H//2, W//2)`` kiểu ``uint8``.
        r_c: Tọa độ hàng góc trên-trái trên mặt phẳng sắc độ.
        c_c: Tọa độ cột góc trên-trái trên mặt phẳng sắc độ.
        size_c: Kích thước khối sắc độ (``8`` hoặc ``4``).
        mv_x: Vector ngang của kênh độ chói đơn vị half-pel (``1/4`` pixel trên sắc độ).
        mv_y: Vector dọc của kênh độ chói đơn vị half-pel (``1/4`` pixel trên sắc độ).

    Returns:
        Khối dự đoán sắc độ ``(size_c, size_c)`` kiểu ``uint8``.
    """
    hc, wc = ref_c.shape
    mv_x_int = int(mv_x)
    mv_y_int = int(mv_y)

    dx = mv_x_int >> 2
    dy = mv_y_int >> 2
    fx = mv_x_int & 3
    fy = mv_y_int & 3

    y0 = np.clip(np.arange(r_c + dy, r_c + dy + size_c), 0, hc - 1)
    x0 = np.clip(np.arange(c_c + dx, c_c + dx + size_c), 0, wc - 1)

    if fx == 0 and fy == 0:
        return ref_c[np.ix_(y0, x0)]

    y1 = np.clip(np.arange(r_c + dy + 1, r_c + dy + size_c + 1), 0, hc - 1)
    x1 = np.clip(np.arange(c_c + dx + 1, c_c + dx + size_c + 1), 0, wc - 1)

    a = ref_c[np.ix_(y0, x0)].astype(np.int32)
    b = ref_c[np.ix_(y0, x1)].astype(np.int32)
    c_px = ref_c[np.ix_(y1, x0)].astype(np.int32)
    d = ref_c[np.ix_(y1, x1)].astype(np.int32)

    wx0, wx1 = 4 - fx, fx
    wy0, wy1 = 4 - fy, fy
    pred = (wy0 * (wx0 * a + wx1 * b) + wy1 * (wx0 * c_px + wx1 * d) + 8) >> 4
    return pred.astype(np.uint8)
