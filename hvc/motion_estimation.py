"""Motion estimation algorithms and rate-constrained ME cost (Member 2)."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Callable, Literal, TypeVar, overload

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
        """Fallback no-op decorator khi môi trường chưa cài numba."""
        if fn is None:
            return lambda f: f
        return fn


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


@njit
def diamond_search_block(
    cur_blk: np.ndarray,
    planes: np.ndarray,
    r: int,
    c: int,
    size: int,
    search_range: int,
    mvp_x: int,
    mvp_y: int,
    lam: float,
    use_halfpel: bool = True,
) -> tuple[int, int, int, int]:
    """Fast Diamond Search (LDSP + SDSP) with optional 8-point half-pel refinement.

    Args:
        cur_blk: Current Luma block of shape (size, size), dtype uint8.
        planes: Half-pel reference planes of shape (4, H, W), dtype uint8.
        r: Top-left row coordinate of the block.
        c: Top-left column coordinate of the block.
        size: Block size (16 or 8).
        search_range: Search window radius in integer pixels.
        mvp_x: Horizontal motion vector predictor in half-pel units.
        mvp_y: Vertical motion vector predictor in half-pel units.
        lam: Lagrangian multiplier lambda_motion.
        use_halfpel: If True, refine the best integer MV over 8 surrounding half-pel points.

    Returns:
        Tuple (mv_x, mv_y, sad, search_pts) where mv_x, mv_y are in half-pel units.
    """
    ref_plane = planes[0]
    side = 2 * search_range + 1
    visited = np.zeros((side, side), dtype=np.uint8)

    # 1. Initialize at the best point between (0, 0) and MVP (rounded/clamped to integer grid).
    visited[search_range, search_range] = 1
    best_sad = _compute_sad_clamped(cur_blk, ref_plane, r, c, size, 0, 0)
    best_cost = compute_me_cost(best_sad, 0, 0, mvp_x, mvp_y, lam)
    cx = 0
    cy = 0
    search_pts = 1

    mvp_dx = mvp_x >> 1
    mvp_dy = mvp_y >> 1
    if mvp_dx < -search_range:
        mvp_dx = -search_range
    elif mvp_dx > search_range:
        mvp_dx = search_range
    if mvp_dy < -search_range:
        mvp_dy = -search_range
    elif mvp_dy > search_range:
        mvp_dy = search_range

    if visited[mvp_dy + search_range, mvp_dx + search_range] == 0:
        visited[mvp_dy + search_range, mvp_dx + search_range] = 1
        sad = _compute_sad_clamped(cur_blk, ref_plane, r, c, size, mvp_dx, mvp_dy)
        cost = compute_me_cost(sad, mvp_dx * 2, mvp_dy * 2, mvp_x, mvp_y, lam)
        search_pts += 1
        if cost < best_cost:
            best_cost = cost
            best_sad = sad
            cx = mvp_dx
            cy = mvp_dy

    # 2. Large Diamond Search Pattern (LDSP: center + 8 surrounding points)
    ldsp_ox = (-2, -1, 0, 1, 2, 1, 0, -1)
    ldsp_oy = (0, -1, -2, -1, 0, 1, 2, 1)

    while True:
        new_cx = cx
        new_cy = cy
        for k in range(8):
            nx = cx + ldsp_ox[k]
            ny = cy + ldsp_oy[k]
            if -search_range <= nx <= search_range and -search_range <= ny <= search_range:
                vi = ny + search_range
                vj = nx + search_range
                if visited[vi, vj] == 0:
                    visited[vi, vj] = 1
                    sad = _compute_sad_clamped(cur_blk, ref_plane, r, c, size, nx, ny)
                    cost = compute_me_cost(sad, nx * 2, ny * 2, mvp_x, mvp_y, lam)
                    search_pts += 1
                    if cost < best_cost:
                        best_cost = cost
                        best_sad = sad
                        new_cx = nx
                        new_cy = ny
        if new_cx == cx and new_cy == cy:
            break
        cx = new_cx
        cy = new_cy

    # 3. Small Diamond Search Pattern (SDSP: center + 4 surrounding points)
    sdsp_ox = (-1, 1, 0, 0)
    sdsp_oy = (0, 0, -1, 1)
    best_cx = cx
    best_cy = cy
    for k in range(4):
        nx = cx + sdsp_ox[k]
        ny = cy + sdsp_oy[k]
        if -search_range <= nx <= search_range and -search_range <= ny <= search_range:
            vi = ny + search_range
            vj = nx + search_range
            if visited[vi, vj] == 0:
                visited[vi, vj] = 1
                sad = _compute_sad_clamped(cur_blk, ref_plane, r, c, size, nx, ny)
                cost = compute_me_cost(sad, nx * 2, ny * 2, mvp_x, mvp_y, lam)
                search_pts += 1
                if cost < best_cost:
                    best_cost = cost
                    best_sad = sad
                    best_cx = nx
                    best_cy = ny

    best_mv_x = best_cx * 2
    best_mv_y = best_cy * 2

    # 4. 8-point half-pel refinement
    if use_halfpel:
        best_mv_x, best_mv_y, best_sad, hp_pts = _refine_halfpel_8_core(
            cur_blk,
            planes,
            r,
            c,
            size,
            best_mv_x,
            best_mv_y,
            best_sad,
            mvp_x,
            mvp_y,
            lam,
        )
        search_pts += hp_pts

    return best_mv_x, best_mv_y, best_sad, search_pts


@lru_cache(maxsize=16)
def _hann_2d(height: int, width: int) -> np.ndarray:
    """Return a cached 2D separable Hann window of shape (height, width)."""
    wy = np.hanning(height)
    wx = np.hanning(width)
    return np.outer(wy, wx).astype(np.float64, copy=False)


def _parabolic_subpixel_offset(v_prev: float, v_curr: float, v_next: float) -> float:
    """Estimate sub-pixel peak offset in [-0.5, 0.5] using 3-point parabolic fit."""
    denom = v_prev - 2.0 * v_curr + v_next
    if abs(denom) <= 1e-12:
        return 0.0
    offset = 0.5 * (v_prev - v_next) / denom
    if offset < -0.5:
        return -0.5
    if offset > 0.5:
        return 0.5
    return offset


@njit
def _local_sad_refine_core(
    cur_blk: np.ndarray,
    ref_plane: np.ndarray,
    r: int,
    c: int,
    size: int,
    search_range: int,
    center_dx: int,
    center_dy: int,
    refine_radius: int,
    mvp_x: int,
    mvp_y: int,
    lam: float,
) -> tuple[int, int, int, int]:
    """Refine a candidate integer MV over a local window plus (0, 0) and MVP."""
    side = 2 * search_range + 1
    visited = np.zeros((side, side), dtype=np.uint8)
    best_cost = 1e18
    best_mv_x = 0
    best_mv_y = 0
    best_sad = 0
    search_pts = 0

    # Local square refinement around the phase-correlation candidate center
    for dy in range(center_dy - refine_radius, center_dy + refine_radius + 1):
        if dy < -search_range or dy > search_range:
            continue
        for dx in range(center_dx - refine_radius, center_dx + refine_radius + 1):
            if dx < -search_range or dx > search_range:
                continue
            vi = dy + search_range
            vj = dx + search_range
            if visited[vi, vj] == 0:
                visited[vi, vj] = 1
                sad = _compute_sad_clamped(cur_blk, ref_plane, r, c, size, dx, dy)
                cost = compute_me_cost(sad, dx * 2, dy * 2, mvp_x, mvp_y, lam)
                search_pts += 1
                if cost < best_cost:
                    best_cost = cost
                    best_sad = sad
                    best_mv_x = dx * 2
                    best_mv_y = dy * 2

    # Safety candidates: (0, 0) and MVP (integer-rounded, clamped to search_range)
    mvp_dx = mvp_x >> 1
    mvp_dy = mvp_y >> 1
    if mvp_dx < -search_range:
        mvp_dx = -search_range
    elif mvp_dx > search_range:
        mvp_dx = search_range
    if mvp_dy < -search_range:
        mvp_dy = -search_range
    elif mvp_dy > search_range:
        mvp_dy = search_range

    for dx, dy in ((0, 0), (mvp_dx, mvp_dy)):
        vi = dy + search_range
        vj = dx + search_range
        if visited[vi, vj] == 0:
            visited[vi, vj] = 1
            sad = _compute_sad_clamped(cur_blk, ref_plane, r, c, size, dx, dy)
            cost = compute_me_cost(sad, dx * 2, dy * 2, mvp_x, mvp_y, lam)
            search_pts += 1
            if cost < best_cost:
                best_cost = cost
                best_sad = sad
                best_mv_x = dx * 2
                best_mv_y = dy * 2

    return best_mv_x, best_mv_y, best_sad, search_pts


@overload
def fft_phase_corr_block(
    cur_blk: np.ndarray,
    planes: np.ndarray,
    r: int,
    c: int,
    size: int,
    search_range: int,
    mvp: tuple[int | np.integer, int | np.integer],
    lam: float,
    use_halfpel: bool = True,
    refine_radius: int = 2,
    return_surface: Literal[False] = False,
    eps: float = 1e-8,
) -> tuple[np.int16, np.int16, int, int]: ...


@overload
def fft_phase_corr_block(
    cur_blk: np.ndarray,
    planes: np.ndarray,
    r: int,
    c: int,
    size: int,
    search_range: int,
    mvp: tuple[int | np.integer, int | np.integer],
    lam: float,
    use_halfpel: bool = True,
    refine_radius: int = 2,
    return_surface: Literal[True] = ...,
    eps: float = 1e-8,
) -> tuple[np.int16, np.int16, int, int, np.ndarray]: ...


def fft_phase_corr_block(
    cur_blk: np.ndarray,
    planes: np.ndarray,
    r: int,
    c: int,
    size: int,
    search_range: int,
    mvp: tuple[int | np.integer, int | np.integer],
    lam: float,
    use_halfpel: bool = True,
    refine_radius: int = 2,
    return_surface: bool = False,
    eps: float = 1e-8,
) -> (
    tuple[np.int16, np.int16, int, int]
    | tuple[np.int16, np.int16, int, int, np.ndarray]
):
    """Frequency-domain 2D-FFT Phase Correlation ME with local SAD and half-pel refinement.

    Algorithm:
        1. Extract an expanded reference search window of shape
           ``(size + 2 * search_range, size + 2 * search_range)`` with edge clamping.
        2. Remove DC (mean) and apply 2D Hann windows to reduce boundary spectral leakage;
           embed the windowed current block at the center of a zero-padded canvas of the
           same size as the reference window.
        3. Compute the normalized cross-power spectrum
           ``R(u, v) = (F_cur * conj(F_ref)) / (|F_cur * conj(F_ref)| + eps)``
           and its inverse 2D FFT (``fftshift``-centered).
        4. Locate the peak within ``[-search_range, +search_range]`` and refine it with
           3-point parabolic sub-pixel interpolation to obtain a candidate MV center.
        5. Refine with local integer-pixel SAD around the candidate center (plus ``(0, 0)``
           and ``MVP``) using Lagrangian cost ``J_ME = SAD + lam * bits(mv - mvp)``,
           optionally followed by 8-point half-pel refinement.

    Args:
        cur_blk: Current Luma block of shape ``(size, size)``, dtype ``uint8``.
        planes: Half-pel reference planes of shape ``(4, H, W)``, dtype ``uint8``.
        r: Top-left row coordinate of the block.
        c: Top-left column coordinate of the block.
        size: Block size (16 or 8).
        search_range: Search window radius in integer pixels.
        mvp: Motion vector predictor ``(mvp_x, mvp_y)`` in half-pel units.
        lam: Lagrangian multiplier ``lambda_motion``.
        use_halfpel: If True, refine the best integer MV over 8 surrounding half-pel points.
        refine_radius: Radius (in integer pixels) of the local SAD refinement window.
        return_surface: If True, also return the fftshift-centered ``corr_surface``
            (dtype ``float64``) for inspection and report visualization.
        eps: Small positive constant to avoid division by zero in normalization.

    Returns:
        ``(mv_x, mv_y, sad, search_pts)`` if ``return_surface`` is False, otherwise
        ``(mv_x, mv_y, sad, search_pts, corr_surface)``.
        ``mv_x`` and ``mv_y`` are ``np.int16`` in half-pel units.
    """
    ref_plane = planes[0]
    _, h, w = planes.shape
    mvp_x = int(mvp[0])
    mvp_y = int(mvp[1])

    pad = max(1, search_range)
    win_size = size + 2 * pad

    # 1. Extract expanded reference search window with edge clamping
    rows = np.clip(np.arange(r - pad, r + size + pad), 0, h - 1)
    cols = np.clip(np.arange(c - pad, c + size + pad), 0, w - 1)
    ref_win = ref_plane[np.ix_(rows, cols)].astype(np.float64)

    # 2. Remove DC and apply 2D Hann windows to reduce spectral leakage
    cur_f = cur_blk.astype(np.float64)
    cur_f -= np.mean(cur_f)
    ref_win -= np.mean(ref_win)

    w_cur = _hann_2d(size, size)
    w_ref = _hann_2d(win_size, win_size)

    cur_canvas = np.zeros((win_size, win_size), dtype=np.float64)
    cur_canvas[pad : pad + size, pad : pad + size] = cur_f * w_cur
    ref_windowed = ref_win * w_ref

    # 3. Normalized cross-power spectrum R(u, v) and IFFT2(R)
    f_cur = np.fft.fft2(cur_canvas)
    f_ref = np.fft.fft2(ref_windowed)
    cross_power = f_cur * np.conj(f_ref)
    r_spec = cross_power / (np.abs(cross_power) + eps)
    corr_surface = np.fft.fftshift(np.real(np.fft.ifft2(r_spec)))

    # 4. Peak search inside valid [-search_range, +search_range] region
    # Convention: cur_blk[i, j] ~ ref[r + dy + i, c + dx + j]
    # => peak sits at (cy - dy, cx - dx) after fftshift.
    cy = win_size // 2
    cx = win_size // 2
    sr = max(0, search_range)

    y_min = max(0, cy - sr)
    y_max = min(win_size, cy + sr + 1)
    x_min = max(0, cx - sr)
    x_max = min(win_size, cx + sr + 1)

    roi = corr_surface[y_min:y_max, x_min:x_max]
    flat_idx = int(np.argmax(roi))
    rel_y, rel_x = divmod(flat_idx, roi.shape[1])
    py = y_min + rel_y
    px = x_min + rel_x

    # 3-point parabolic sub-pixel interpolation around peak
    sub_x = 0.0
    if 0 < px < win_size - 1:
        sub_x = _parabolic_subpixel_offset(
            float(corr_surface[py, px - 1]),
            float(corr_surface[py, px]),
            float(corr_surface[py, px + 1]),
        )
    sub_y = 0.0
    if 0 < py < win_size - 1:
        sub_y = _parabolic_subpixel_offset(
            float(corr_surface[py - 1, px]),
            float(corr_surface[py, px]),
            float(corr_surface[py + 1, px]),
        )

    est_dx = -(px + sub_x - cx)
    est_dy = -(py + sub_y - cy)

    cand_dx = int(np.clip(np.round(est_dx), -sr, sr))
    cand_dy = int(np.clip(np.round(est_dy), -sr, sr))

    # 5. Local integer-pixel SAD refinement + optional half-pel refinement
    best_mv_x, best_mv_y, best_sad, search_pts = _local_sad_refine_core(
        cur_blk,
        ref_plane,
        r,
        c,
        size,
        sr,
        cand_dx,
        cand_dy,
        max(0, refine_radius),
        mvp_x,
        mvp_y,
        lam,
    )

    if use_halfpel:
        best_mv_x, best_mv_y, best_sad, hp_pts = _refine_halfpel_8_core(
            cur_blk,
            planes,
            r,
            c,
            size,
            best_mv_x,
            best_mv_y,
            best_sad,
            mvp_x,
            mvp_y,
            lam,
        )
        search_pts += hp_pts

    if return_surface:
        return np.int16(best_mv_x), np.int16(best_mv_y), best_sad, search_pts, corr_surface
    return np.int16(best_mv_x), np.int16(best_mv_y), best_sad, search_pts
