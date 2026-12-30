"""Bộ lọc nội suy FIR 6-tap Half-pixel (chuẩn H.264), tăng tốc tùy chọn bằng Numba.

Bộ lọc đối xứng ``h = [1, -5, 20, 20, -5, 1] / 32``:
    - Tổng hệ số = 32/32 = 1 -> giữ nguyên ảnh hằng số (độ lợi DC = 1).
    - Đối xứng quanh tâm nửa mẫu -> pha tuyến tính, trễ nhóm đúng 0.5 mẫu.
    - ``H(w) = (40cos(w/2) - 10cos(3w/2) + 2cos(5w/2)) / 32`` -> ``H(0) = 1``, ``H(pi) = 0``.

Mặt phẳng đầu ra ``planes (4, H, W)`` kiểu ``uint8``:
    - ``planes[0][r, c] = ref[r, c]`` tại ``(0, 0)``.
    - ``planes[1][r, c]`` tại ``(0.5, 0)`` (lọc ngang).
    - ``planes[2][r, c]`` tại ``(0, 0.5)`` (lọc dọc).
    - ``planes[3][r, c]`` tại ``(0.5, 0.5)`` (lọc dọc trên kết quả ngang chưa làm tròn).
Chỉ số pha được chọn theo ``phase_idx = ((mv_y & 1) << 1) | (mv_x & 1)``; biên khung được kẹp.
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

FIR_TAPS = np.array([1, -5, 20, 20, -5, 1], dtype=np.int32)


@njit(cache=True, inline="always")
def _clip_u8(v: int | np.int32) -> int:
    """Kẹp giá trị nguyên về miền byte không dấu ``[0, 255]``.

    Args:
        v: Giá trị nguyên đầu vào.

    Returns:
        Giá trị nguyên đã kẹp trong ``[0, 255]``.
    """
    if v < 0:
        return 0
    if v > 255:
        return 255
    return int(v)


@njit(cache=True, inline="always")
def _clamp(i: int, lo: int, hi: int) -> int:
    """Kẹp chỉ số nguyên vào đoạn ``[lo, hi]`` để lặp pixel biên.

    Args:
        i: Chỉ số cần kẹp.
        lo: Cận dưới hợp lệ.
        hi: Cận trên hợp lệ.

    Returns:
        Chỉ số đã kẹp trong ``[lo, hi]``.
    """
    if i < lo:
        return lo
    if i > hi:
        return hi
    return i


@njit(cache=True)
def _build_planes(ref: np.ndarray) -> np.ndarray:
    """Dựng 4 mặt phẳng half-pel từ kênh độ sáng tham chiếu bằng lọc FIR 6-tap.

    Args:
        ref: Mặt phẳng độ sáng tham chiếu ``(H, W)`` kiểu ``uint8``.

    Returns:
        Mảng 4 mặt phẳng ``(4, H, W)`` kiểu ``uint8``.
    """
    h, w = ref.shape
    out = np.empty((4, h, w), dtype=np.uint8)
    hmid = np.empty((h, w), dtype=np.int32)  # tổng lọc ngang CHƯA làm tròn (độ chính xác int32)

    for r in range(h):
        for c in range(w):
            out[0, r, c] = ref[r, c]
            s = (
                np.int32(ref[r, _clamp(c - 2, 0, w - 1)])
                - 5 * np.int32(ref[r, _clamp(c - 1, 0, w - 1)])
                + 20 * np.int32(ref[r, c])
                + 20 * np.int32(ref[r, _clamp(c + 1, 0, w - 1)])
                - 5 * np.int32(ref[r, _clamp(c + 2, 0, w - 1)])
                + np.int32(ref[r, _clamp(c + 3, 0, w - 1)])
            )
            hmid[r, c] = s
            out[1, r, c] = _clip_u8((s + 16) >> 5)

    for r in range(h):
        r0 = _clamp(r - 2, 0, h - 1)
        r1 = _clamp(r - 1, 0, h - 1)
        r3 = _clamp(r + 1, 0, h - 1)
        r4 = _clamp(r + 2, 0, h - 1)
        r5 = _clamp(r + 3, 0, h - 1)
        for c in range(w):
            v = (
                np.int32(ref[r0, c])
                - 5 * np.int32(ref[r1, c])
                + 20 * np.int32(ref[r, c])
                + 20 * np.int32(ref[r3, c])
                - 5 * np.int32(ref[r4, c])
                + np.int32(ref[r5, c])
            )
            out[2, r, c] = _clip_u8((v + 16) >> 5)
            d = (
                hmid[r0, c]
                - 5 * hmid[r1, c]
                + 20 * hmid[r, c]
                + 20 * hmid[r3, c]
                - 5 * hmid[r4, c]
                + hmid[r5, c]
            )
            out[3, r, c] = _clip_u8((d + 512) >> 10)
    return out


def build_halfpel_planes(ref_y: np.ndarray) -> np.ndarray:
    """Tính 4 mặt phẳng nội suy half-pel ``(0,0), (0.5,0), (0,0.5), (0.5,0.5)``.

    Args:
        ref_y: Mặt phẳng độ sáng tham chiếu ``(H, W)`` kiểu ``uint8``.

    Returns:
        Mảng 4 mặt phẳng nội suy ``(4, H, W)`` kiểu ``uint8``.

    Raises:
        ValueError: Nếu ``ref_y`` không phải mảng 2 chiều.
    """
    ref = np.ascontiguousarray(ref_y, dtype=np.uint8)
    if ref.ndim != 2:
        raise ValueError(f"ref_y phải là mảng 2 chiều, nhận shape {ref.shape}")
    return _build_planes(ref)
