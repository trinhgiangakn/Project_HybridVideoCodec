"""Motion estimation algorithms and rate-constrained ME cost (Member 2)."""

from __future__ import annotations

import numpy as np
from numba import njit


@njit
def se_bits(val: int) -> int:
    """Return the exact Exp-Golomb se(v) bit length for a signed integer."""
    if val == 0:
        return 1
    code_num = (2 * val - 1) if val > 0 else (-2 * val)
    n = code_num + 1
    bits = 0
    while n > 1:
        n >>= 1
        bits += 1
    return 2 * bits + 1


@njit
def compute_me_cost(
    sad: int,
    mv_x: int,
    mv_y: int,
    mvp_x: int,
    mvp_y: int,
    lam: float,
) -> float:
    """Compute Lagrangian motion estimation cost J_ME = SAD + lam * bits(mv - mvp)."""
    mv_bits = se_bits(mv_x - mvp_x) + se_bits(mv_y - mvp_y)
    return float(sad) + lam * float(mv_bits)


@njit
def _compute_sad_clamped(
    cur_blk: np.ndarray,
    ref_plane: np.ndarray,
    r: int,
    c: int,
    size: int,
    dx: int,
    dy: int,
) -> int:
    """Compute SAD between cur_blk and ref_plane at integer offset (dx, dy) with edge clamping."""
    h, w = ref_plane.shape
    sad = 0
    for i in range(size):
        rr = r + dy + i
        if rr < 0:
            rr = 0
        elif rr >= h:
            rr = h - 1
        for j in range(size):
            cc = c + dx + j
            if cc < 0:
                cc = 0
            elif cc >= w:
                cc = w - 1
            diff = np.int32(cur_blk[i, j]) - np.int32(ref_plane[rr, cc])
            sad += int(abs(diff))
    return sad


@njit
def _compute_sad_halfpel_clamped(
    cur_blk: np.ndarray,
    planes: np.ndarray,
    r: int,
    c: int,
    size: int,
    mv_x: int,
    mv_y: int,
) -> int:
    """Compute SAD between cur_blk and half-pel planes at half-pel MV (mv_x, mv_y) with edge clamping."""
    _, h, w = planes.shape
    phase_idx = ((mv_y & 1) << 1) | (mv_x & 1)
    dx = mv_x >> 1
    dy = mv_y >> 1
    sad = 0
    for i in range(size):
        rr = r + dy + i
        if rr < 0:
            rr = 0
        elif rr >= h:
            rr = h - 1
        for j in range(size):
            cc = c + dx + j
            if cc < 0:
                cc = 0
            elif cc >= w:
                cc = w - 1
            diff = np.int32(cur_blk[i, j]) - np.int32(planes[phase_idx, rr, cc])
            sad += int(abs(diff))
    return sad


@njit
def _refine_halfpel_8_core(
    cur_blk: np.ndarray,
    planes: np.ndarray,
    r: int,
    c: int,
    size: int,
    base_mv_x: int,
    base_mv_y: int,
    base_sad: int,
    mvp_x: int,
    mvp_y: int,
    lam: float,
) -> tuple[int, int, int, int]:
    """Refine an integer-pixel MV by checking all 8 surrounding half-pel candidates."""
    best_mv_x = base_mv_x
    best_mv_y = base_mv_y
    best_sad = base_sad
    best_cost = compute_me_cost(base_sad, base_mv_x, base_mv_y, mvp_x, mvp_y, lam)
    search_pts = 0

    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            if ox == 0 and oy == 0:
                continue
            cand_mv_x = base_mv_x + ox
            cand_mv_y = base_mv_y + oy
            sad = _compute_sad_halfpel_clamped(cur_blk, planes, r, c, size, cand_mv_x, cand_mv_y)
            cost = compute_me_cost(sad, cand_mv_x, cand_mv_y, mvp_x, mvp_y, lam)
            search_pts += 1
            if cost < best_cost:
                best_cost = cost
                best_mv_x = cand_mv_x
                best_mv_y = cand_mv_y
                best_sad = sad

    return best_mv_x, best_mv_y, best_sad, search_pts


@njit
def _full_search_int_core(
    cur_blk: np.ndarray,
    planes: np.ndarray,
    r: int,
    c: int,
    size: int,
    search_range: int,
    mvp_x: int,
    mvp_y: int,
    lam: float,
) -> tuple[int, int, int, int]:
    """Numba-compatible integer-pixel full search core returning half-pel MV."""
    ref_plane = planes[0]
    best_cost = 1e18
    best_mv_x = 0
    best_mv_y = 0
    best_sad = 0
    search_pts = 0

    for dy in range(-search_range, search_range + 1):
        cand_mv_y = dy * 2
        for dx in range(-search_range, search_range + 1):
            cand_mv_x = dx * 2
            sad = _compute_sad_clamped(cur_blk, ref_plane, r, c, size, dx, dy)
            cost = compute_me_cost(sad, cand_mv_x, cand_mv_y, mvp_x, mvp_y, lam)
            search_pts += 1
            if cost < best_cost:
                best_cost = cost
                best_mv_x = cand_mv_x
                best_mv_y = cand_mv_y
                best_sad = sad

    return best_mv_x, best_mv_y, best_sad, search_pts


def full_search_block(
    cur_blk: np.ndarray,
    planes: np.ndarray,
    r: int,
    c: int,
    size: int,
    search_range: int,
    mvp: tuple[int | np.integer, int | np.integer],
    lam: float,
    use_halfpel: bool = False,
) -> tuple[np.int16, np.int16, int, int]:
    """Exhaustive full search over [-search_range, +search_range] with optional half-pel refinement.

    Args:
        cur_blk: Current Luma block of shape (size, size), dtype uint8.
        planes: Half-pel reference planes of shape (4, H, W), dtype uint8.
        r: Top-left row coordinate of the block.
        c: Top-left column coordinate of the block.
        size: Block size (16 or 8).
        search_range: Search window radius in integer pixels.
        mvp: Motion vector predictor (mvp_x, mvp_y) in half-pel units.
        lam: Lagrangian multiplier lambda_motion.
        use_halfpel: If True, refine the best integer MV over 8 surrounding half-pel points.

    Returns:
        Tuple (mv_x, mv_y, sad, search_pts) where mv_x, mv_y are np.int16 in half-pel units.
    """
    mvp_x = int(mvp[0])
    mvp_y = int(mvp[1])
    mv_x, mv_y, sad, search_pts = _full_search_int_core(
        cur_blk,
        planes,
        r,
        c,
        size,
        search_range,
        mvp_x,
        mvp_y,
        lam,
    )
    if use_halfpel:
        mv_x, mv_y, sad, hp_pts = _refine_halfpel_8_core(
            cur_blk,
            planes,
            r,
            c,
            size,
            mv_x,
            mv_y,
            sad,
            mvp_x,
            mvp_y,
            lam,
        )
        search_pts += hp_pts
    return np.int16(mv_x), np.int16(mv_y), sad, search_pts
