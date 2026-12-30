"""Các thuật toán ước lượng chuyển động và hàm chi phí Lagrangian R--D cho ME."""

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


@njit
def se_bits(val: int) -> int:
    """Tính chính xác độ dài mã Exp-Golomb có dấu ``se(v)`` cho một số nguyên.

    Args:
        val: Giá trị nguyên có dấu (ví dụ thành phần ``mvd``).

    Returns:
        Số bit của từ mã ``se(val)``.
    """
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
    """Tính chi phí ước lượng chuyển động Lagrangian ``J_ME = SAD + lam * bits(mv - mvp)``.

    Args:
        sad: Tổng sai khác tuyệt đối của khối ứng viên.
        mv_x: Thành phần ngang vector ứng viên (đơn vị half-pel).
        mv_y: Thành phần dọc vector ứng viên (đơn vị half-pel).
        mvp_x: Thành phần ngang vector dự đoán MVP (đơn vị half-pel).
        mvp_y: Thành phần dọc vector dự đoán MVP (đơn vị half-pel).
        lam: Hệ số phạt Lagrangian ``lambda_motion``.

    Returns:
        Giá trị chi phí ``J_ME`` kiểu ``float``.
    """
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
    """Tính SAD giữa khối hiện tại và ảnh tham chiếu tại độ lệch nguyên ``(dx, dy)`` có kẹp biên.

    Args:
        cur_blk: Khối độ sáng hiện tại ``(size, size)`` kiểu ``uint8``.
        ref_plane: Mặt phẳng tham chiếu nguyên ``(H, W)`` kiểu ``uint8``.
        r: Tọa độ hàng góc trên-trái của khối đích.
        c: Tọa độ cột góc trên-trái của khối đích.
        size: Kích thước khối vuông.
        dx: Độ lệch ngang (pixel nguyên).
        dy: Độ lệch dọc (pixel nguyên).

    Returns:
        Tổng sai khác tuyệt đối SAD kiểu ``int``.
    """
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
    """Tính SAD tại vector half-pel ``(mv_x, mv_y)`` trên 4 mặt phẳng nội suy có kẹp biên.

    Args:
        cur_blk: Khối độ sáng hiện tại ``(size, size)`` kiểu ``uint8``.
        planes: Bốn mặt phẳng tham chiếu half-pel ``(4, H, W)`` kiểu ``uint8``.
        r: Tọa độ hàng góc trên-trái của khối đích.
        c: Tọa độ cột góc trên-trái của khối đích.
        size: Kích thước khối vuông.
        mv_x: Thành phần ngang vector ứng viên (đơn vị half-pel).
        mv_y: Thành phần dọc vector ứng viên (đơn vị half-pel).

    Returns:
        Tổng sai khác tuyệt đối SAD kiểu ``int``.
    """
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
    """Tinh chỉnh một vector nguyên bằng cách duyệt 8 điểm half-pel lân cận.

    Args:
        cur_blk: Khối độ sáng hiện tại ``(size, size)`` kiểu ``uint8``.
        planes: Bốn mặt phẳng tham chiếu half-pel ``(4, H, W)`` kiểu ``uint8``.
        r: Tọa độ hàng góc trên-trái của khối đích.
        c: Tọa độ cột góc trên-trái của khối đích.
        size: Kích thước khối vuông.
        base_mv_x: Vector ngang nguyên tốt nhất (đã đổi sang đơn vị half-pel chẵn).
        base_mv_y: Vector dọc nguyên tốt nhất (đã đổi sang đơn vị half-pel chẵn).
        base_sad: Giá trị SAD tại ``(base_mv_x, base_mv_y)``.
        mvp_x: Thành phần ngang vector dự đoán MVP (đơn vị half-pel).
        mvp_y: Thành phần dọc vector dự đoán MVP (đơn vị half-pel).
        lam: Hệ số phạt Lagrangian ``lambda_motion``.

    Returns:
        Bộ ``(best_mv_x, best_mv_y, best_sad, search_pts)``.
    """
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
    """Lõi tìm kiếm vét cạn (Full Search) trên lưới điểm nguyên tương thích Numba.

    Args:
        cur_blk: Khối độ sáng hiện tại ``(size, size)`` kiểu ``uint8``.
        planes: Bốn mặt phẳng tham chiếu half-pel ``(4, H, W)`` kiểu ``uint8``.
        r: Tọa độ hàng góc trên-trái của khối đích.
        c: Tọa độ cột góc trên-trái của khối đích.
        size: Kích thước khối vuông.
        search_range: Bán kính cửa sổ tìm kiếm (pixel nguyên).
        mvp_x: Thành phần ngang vector dự đoán MVP (đơn vị half-pel).
        mvp_y: Thành phần dọc vector dự đoán MVP (đơn vị half-pel).
        lam: Hệ số phạt Lagrangian ``lambda_motion``.

    Returns:
        Bộ ``(best_mv_x, best_mv_y, best_sad, search_pts)`` theo đơn vị half-pel.
    """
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
    """Tìm kiếm vét cạn (Full Search) trong ``[-search_range, +search_range]`` kèm tùy chọn half-pel.

    Args:
        cur_blk: Khối độ sáng hiện tại ``(size, size)`` kiểu ``uint8``.
        planes: Bốn mặt phẳng tham chiếu half-pel ``(4, H, W)`` kiểu ``uint8``.
        r: Tọa độ hàng góc trên-trái của khối đích.
        c: Tọa độ cột góc trên-trái của khối đích.
        size: Kích thước khối vuông (``16`` hoặc ``8``).
        search_range: Bán kính cửa sổ tìm kiếm tính theo pixel nguyên.
        mvp: Vector dự đoán chuyển động ``(mvp_x, mvp_y)`` đơn vị half-pel.
        lam: Hệ số phạt Lagrangian ``lambda_motion``.
        use_halfpel: Nếu ``True``, tinh chỉnh thêm 8 điểm half-pel xung quanh nghiệm nguyên.

    Returns:
        Bộ ``(mv_x, mv_y, sad, search_pts)`` với ``mv_x, mv_y`` kiểu ``np.int16`` (half-pel).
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
    """Tìm kiếm nhanh hình thoi (Diamond Search: LDSP + SDSP) kèm tùy chọn half-pel 8 điểm.

    Args:
        cur_blk: Khối độ sáng hiện tại ``(size, size)`` kiểu ``uint8``.
        planes: Bốn mặt phẳng tham chiếu half-pel ``(4, H, W)`` kiểu ``uint8``.
        r: Tọa độ hàng góc trên-trái của khối đích.
        c: Tọa độ cột góc trên-trái của khối đích.
        size: Kích thước khối vuông (``16`` hoặc ``8``).
        search_range: Bán kính cửa sổ tìm kiếm tính theo pixel nguyên.
        mvp_x: Thành phần ngang vector dự đoán MVP (đơn vị half-pel).
        mvp_y: Thành phần dọc vector dự đoán MVP (đơn vị half-pel).
        lam: Hệ số phạt Lagrangian ``lambda_motion``.
        use_halfpel: Nếu ``True``, tinh chỉnh thêm 8 điểm half-pel xung quanh nghiệm nguyên.

    Returns:
        Bộ ``(mv_x, mv_y, sad, search_pts)`` với đơn vị half-pel.
    """
    ref_plane = planes[0]
    side = 2 * search_range + 1
    visited = np.zeros((side, side), dtype=np.uint8)

    # 1. Khởi tạo tại điểm tốt hơn giữa (0, 0) và MVP (quy về lưới nguyên, kẹp biên).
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

    # 2. Mẫu hình thoi lớn LDSP (tâm + 8 điểm bao quanh).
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

    # 3. Mẫu hình thoi nhỏ SDSP (tâm + 4 điểm lân cận bán kính 1).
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

    # 4. Tinh chỉnh 8 điểm half-pel xung quanh vector nguyên tốt nhất.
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
    """Tạo và lưu đệm cửa sổ 2D Hann tách biến kích thước ``(height, width)``.

    Args:
        height: Chiều cao cửa sổ.
        width: Chiều rộng cửa sổ.

    Returns:
        Mảng cửa sổ 2D Hann ``(height, width)`` kiểu ``float64``.
    """
    wy = np.hanning(height)
    wx = np.hanning(width)
    return np.outer(wy, wx).astype(np.float64, copy=False)


def _parabolic_subpixel_offset(v_prev: float, v_curr: float, v_next: float) -> float:
    """Ước lượng độ lệch đỉnh dưới mức pixel trong ``[-0.5, 0.5]`` bằng nội suy parabol 3 điểm.

    Args:
        v_prev: Giá trị tương quan tại điểm liền trước.
        v_curr: Giá trị tương quan tại cực đại rời rạc.
        v_next: Giá trị tương quan tại điểm liền sau.

    Returns:
        Độ lệch dưới mức pixel đã kẹp trong ``[-0.5, 0.5]``.
    """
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
    """Tinh chỉnh vector nguyên quanh tâm ứng viên kèm hai điểm dự phòng ``(0, 0)`` và ``MVP``.

    Args:
        cur_blk: Khối độ sáng hiện tại ``(size, size)`` kiểu ``uint8``.
        ref_plane: Mặt phẳng tham chiếu nguyên ``(H, W)`` kiểu ``uint8``.
        r: Tọa độ hàng góc trên-trái của khối đích.
        c: Tọa độ cột góc trên-trái của khối đích.
        size: Kích thước khối vuông.
        search_range: Bán kính cửa sổ tìm kiếm (pixel nguyên).
        center_dx: Tâm ứng viên theo trục ngang (pixel nguyên).
        center_dy: Tâm ứng viên theo trục dọc (pixel nguyên).
        refine_radius: Bán kính vùng tinh chỉnh vuông quanh tâm ứng viên.
        mvp_x: Thành phần ngang vector dự đoán MVP (đơn vị half-pel).
        mvp_y: Thành phần dọc vector dự đoán MVP (đơn vị half-pel).
        lam: Hệ số phạt Lagrangian ``lambda_motion``.

    Returns:
        Bộ ``(best_mv_x, best_mv_y, best_sad, search_pts)``.
    """
    side = 2 * search_range + 1
    visited = np.zeros((side, side), dtype=np.uint8)
    best_cost = 1e18
    best_mv_x = 0
    best_mv_y = 0
    best_sad = 0
    search_pts = 0

    # Tinh chỉnh trên cửa sổ vuông cục bộ quanh tâm ứng viên từ tương quan pha.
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

    # Hai ứng viên dự phòng: (0, 0) và MVP (làm tròn về lưới nguyên và kẹp biên).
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
    """Ước lượng chuyển động tương quan pha 2D-FFT kèm tinh chỉnh SAD cục bộ và half-pel.

    Quy trình:
        1. Trích cửa sổ tham chiếu mở rộng ``(size + 2 * search_range)`` có kẹp biên.
        2. Trừ thành phần DC và nhân cửa sổ 2D Hann để giảm rò rỉ phổ biên; đặt khối
           hiện tại vào giữa khung đệm 0 cùng kích thước cửa sổ tham chiếu.
        3. Tính phổ công suất chéo chuẩn hóa
           ``R(u, v) = (F_cur * conj(F_ref)) / (|F_cur * conj(F_ref)| + eps)``
           và biến đổi ngược ``fftshift(real(ifft2(R)))``.
        4. Tìm cực đại trong vùng ``[-search_range, +search_range]`` kèm nội suy parabol 3 điểm.
        5. Tinh chỉnh SAD cục bộ quanh tâm ứng viên (cùng ``(0, 0)`` và ``MVP``) theo
           chi phí ``J_ME``, rồi tùy chọn tinh chỉnh 8 điểm half-pel.

    Args:
        cur_blk: Khối độ sáng hiện tại ``(size, size)`` kiểu ``uint8``.
        planes: Bốn mặt phẳng tham chiếu half-pel ``(4, H, W)`` kiểu ``uint8``.
        r: Tọa độ hàng góc trên-trái của khối đích.
        c: Tọa độ cột góc trên-trái của khối đích.
        size: Kích thước khối vuông (``16`` hoặc ``8``).
        search_range: Bán kính cửa sổ tìm kiếm (pixel nguyên).
        mvp: Vector dự đoán ``(mvp_x, mvp_y)`` đơn vị half-pel.
        lam: Hệ số phạt Lagrangian ``lambda_motion``.
        use_halfpel: Nếu ``True``, tinh chỉnh thêm 8 điểm half-pel xung quanh nghiệm nguyên.
        refine_radius: Bán kính cửa sổ tinh chỉnh SAD cục bộ (pixel nguyên).
        return_surface: Nếu ``True``, trả thêm bề mặt tương quan ``corr_surface`` (``float64``).
        eps: Hằng số dương nhỏ tránh chia cho 0 khi chuẩn hóa phổ chéo.

    Returns:
        ``(mv_x, mv_y, sad, search_pts)`` nếu ``return_surface=False``, ngược lại thêm
        ``corr_surface`` ở cuối. Hai thành phần ``mv_x, mv_y`` kiểu ``np.int16`` (half-pel).
    """
    ref_plane = planes[0]
    _, h, w = planes.shape
    mvp_x = int(mvp[0])
    mvp_y = int(mvp[1])

    pad = max(1, search_range)
    win_size = size + 2 * pad

    # 1. Trích cửa sổ tham chiếu mở rộng kèm kẹp biên.
    rows = np.clip(np.arange(r - pad, r + size + pad), 0, h - 1)
    cols = np.clip(np.arange(c - pad, c + size + pad), 0, w - 1)
    ref_win = ref_plane[np.ix_(rows, cols)].astype(np.float64)

    # 2. Trừ DC và nhân cửa sổ 2D Hann nhằm giảm rò rỉ phổ biên.
    cur_f = cur_blk.astype(np.float64)
    cur_f -= np.mean(cur_f)
    ref_win -= np.mean(ref_win)

    w_cur = _hann_2d(size, size)
    w_ref = _hann_2d(win_size, win_size)

    cur_canvas = np.zeros((win_size, win_size), dtype=np.float64)
    cur_canvas[pad : pad + size, pad : pad + size] = cur_f * w_cur
    ref_windowed = ref_win * w_ref

    # 3. Tính phổ công suất chéo chuẩn hóa R(u, v) và IFFT2(R).
    f_cur = np.fft.fft2(cur_canvas)
    f_ref = np.fft.fft2(ref_windowed)
    cross_power = f_cur * np.conj(f_ref)
    r_spec = cross_power / (np.abs(cross_power) + eps)
    corr_surface = np.fft.fftshift(np.real(np.fft.ifft2(r_spec)))

    # 4. Tìm đỉnh trong vùng hợp lệ [-search_range, +search_range].
    # Quy ước: cur_blk[i, j] ~ ref[r + dy + i, c + dx + j] => đỉnh nằm ở (cy - dy, cx - dx).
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

    # Nội suy parabol 3 điểm quanh đỉnh để ước lượng độ lệch dưới mức pixel.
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

    # 5. Tinh chỉnh SAD điểm nguyên cục bộ và tùy chọn half-pel 8 điểm.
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
