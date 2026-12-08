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
