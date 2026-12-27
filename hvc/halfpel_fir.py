"""[TV3] Bộ lọc nội suy FIR 6-tap Half-pixel (chuẩn H.264), tăng tốc bằng Numba.

Bộ lọc đối xứng h = [1, -5, 20, 20, -5, 1] / 32:
  * Tổng hệ số = 32/32 = 1  -> giữ nguyên ảnh hằng số (độ lợi DC = 1).
  * Đối xứng quanh tâm nửa mẫu -> pha tuyến tính, trễ đúng 0.5 mẫu.
  * H(w) = (40cos(w/2) - 10cos(3w/2) + 2cos(5w/2)) / 32 -> H(0) = 1, H(pi) = 0.

Mặt phẳng ra planes (4, H, W) uint8, đúng quy ước hvc/types.py:
  planes[0][r, c] = ref[r, c]                (0, 0)
  planes[1][r, c] = mẫu tại (r, c + 0.5)     (0.5, 0)  - lọc ngang
  planes[2][r, c] = mẫu tại (r + 0.5, c)     (0, 0.5)  - lọc dọc
  planes[3][r, c] = mẫu tại (r + 0.5, c + 0.5) (0.5, 0.5) - lọc dọc trên kết quả ngang chưa làm tròn
TV2 chọn pha bằng phase_idx = ((mv_y & 1) << 1) | (mv_x & 1).
Biên khung hình được mở rộng bằng kẹp biên (edge clamping).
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
        """Fallback no-op decorator khi môi trường chưa cài numba."""
        if fn is None:
            return lambda f: f
        return fn

FIR_TAPS = np.array([1, -5, 20, 20, -5, 1], dtype=np.int32)


@njit(cache=True, inline="always")
def _clip_u8(v: int | np.int32) -> int:
    if v < 0:
        return 0
    if v > 255:
        return 255
    return int(v)


@njit(cache=True, inline="always")
def _clamp(i: int, lo: int, hi: int) -> int:
    if i < lo:
        return lo
    if i > hi:
        return hi
    return i


@njit(cache=True)
def _build_planes(ref: np.ndarray) -> np.ndarray:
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
    """Vào: ref_y (H, W) uint8. Ra: planes (4, H, W) uint8 ứng với 4 pha (0,0), (0.5,0), (0,0.5), (0.5,0.5)."""
    ref = np.ascontiguousarray(ref_y, dtype=np.uint8)
    if ref.ndim != 2:
        raise ValueError(f"ref_y phải là mảng 2 chiều, nhận shape {ref.shape}")
    return _build_planes(ref)
