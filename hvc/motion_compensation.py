"""Motion compensation and Median MVP prediction (Member 2)."""

from __future__ import annotations

import numpy as np


def _get_subblock_mv(mv_grid: np.ndarray, sr: int, sc: int) -> tuple[int, int]:
    """Read (mv_x, mv_y) from mv_grid using global 8x8 sub-block coordinates."""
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
    """Predict Motion Vector Predictor (mvp_x, mvp_y) using causal median of A, B, C/D.

    Args:
        mv_grid: Array of shape (mb_rows, mb_cols, 4, 2), dtype int16 (half-pel units).
        mb_r: Macroblock row index.
        mb_c: Macroblock column index.
        sub_idx: Sub-block 8x8 index in Z-scan order (0..3).

    Returns:
        Tuple (mvp_x, mvp_y) as np.int16.
    """
    _, mb_cols, _, _ = mv_grid.shape
    total_sc = mb_cols * 2

    sr = mb_r * 2 + (sub_idx // 2)
    sc = mb_c * 2 + (sub_idx % 2)

    neighbors: list[tuple[int, int]] = []

    # A: Left
    if sc > 0:
        neighbors.append(_get_subblock_mv(mv_grid, sr, sc - 1))

    # B: Top
    if sr > 0:
        neighbors.append(_get_subblock_mv(mv_grid, sr - 1, sc))

    # C: Top-Right (unavailable if out of right boundary or sub_idx == 3 whose right MB is not yet coded)
    if sr > 0 and (sc + 1) < total_sc and sub_idx != 3:
        neighbors.append(_get_subblock_mv(mv_grid, sr - 1, sc + 1))
    elif sr > 0 and sc > 0:
        # Fallback to D: Top-Left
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
    """Extract a motion-compensated Luma prediction block from half-pel planes.

    Args:
        planes: Half-pel reference planes of shape (4, H, W), dtype uint8.
            Phase index: 0=(0,0), 1=(0.5,0), 2=(0,0.5), 3=(0.5,0.5).
        r: Top-left row coordinate of the target block.
        c: Top-left column coordinate of the target block.
        size: Block size (16 or 8).
        mv_x: Horizontal motion vector in half-pel units.
        mv_y: Vertical motion vector in half-pel units.

    Returns:
        Predicted Luma block of shape (size, size), dtype uint8.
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
    """Extract a motion-compensated Chroma (4:2:0) block via 1/4-pixel bilinear interpolation.

    Args:
        ref_c: Reconstructed Chroma reference plane of shape (H//2, W//2), dtype uint8.
        r_c: Top-left row coordinate in Chroma plane.
        c_c: Top-left column coordinate in Chroma plane.
        size_c: Chroma block size (8 or 4).
        mv_x: Luma horizontal motion vector in half-pel units (1/4-pel in Chroma).
        mv_y: Luma vertical motion vector in half-pel units (1/4-pel in Chroma).

    Returns:
        Predicted Chroma block of shape (size_c, size_c), dtype uint8.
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
