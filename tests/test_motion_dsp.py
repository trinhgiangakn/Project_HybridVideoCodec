"""Kiểm thử DSP theo thời gian: FIR 6-tap Half-pel (TV3) và 3 thuật toán ME (TV2)."""
import numpy as np
import pytest

from hvc.halfpel_fir import build_halfpel_planes

# =============================================================================
# [TV3] Bộ lọc nội suy FIR 6-tap Half-pixel
# =============================================================================


def test_fir_preserves_constant_image():
    for v in (0, 37, 128, 255):
        ref = np.full((24, 40), v, dtype=np.uint8)
        planes = build_halfpel_planes(ref)
        assert planes.shape == (4, 24, 40) and planes.dtype == np.uint8
        assert np.all(planes == v)


def _sine(h, w, period, dr=0.0, dc=0.0):
    r, c = np.mgrid[0:h, 0:w].astype(np.float64)
    k = 2 * np.pi / period
    return 128 + 90 * np.sin(k * (c + dc) + 0.7 * k * (r + dr))


def test_fir_shifts_exactly_half_sample_on_2d_sine():
    h, w = 48, 64
    ref = np.round(_sine(h, w, 16)).astype(np.uint8)
    planes = build_halfpel_planes(ref)
    inner = (slice(4, -4), slice(4, -4))
    expected = {
        1: _sine(h, w, 16, dc=0.5),
        2: _sine(h, w, 16, dr=0.5),
        3: _sine(h, w, 16, dr=0.5, dc=0.5),
    }
    assert np.array_equal(planes[0], ref)
    for phase, exp in expected.items():
        err = np.abs(planes[phase].astype(np.float64) - exp)[inner]
        assert err.max() <= 1.5, f"pha {phase} sai số {err.max():.2f}"


def test_fir_beats_bilinear_on_high_frequency():
    h, w, period = 32, 60, 6
    ref = np.round(_sine(h, w, period)).astype(np.uint8)
    planes = build_halfpel_planes(ref)
    exp = _sine(h, w, period, dc=0.5)[:, 4:-4]
    fir_err = np.abs(planes[1].astype(np.float64)[:, 4:-4] - exp).mean()
    bil = (ref[:, 4:-4].astype(np.float64) + ref[:, 5:-3]) / 2
    bil_err = np.abs(bil - exp).mean()
    assert fir_err < 0.5 * bil_err


def test_fir_edge_clamping_no_out_of_bounds():
    rng = np.random.default_rng(0)
    ref = rng.integers(0, 256, size=(16, 16), dtype=np.uint8)
    planes = build_halfpel_planes(ref)
    # Cột cuối của pha ngang: các mẫu ngoài biên phải bằng mẫu biên -> nội suy giữa 2 giá trị biên
    assert planes.shape == (4, 16, 16)
    edge = np.full((4, 4), 200, dtype=np.uint8)
    assert np.all(build_halfpel_planes(edge) == 200)


# =============================================================================
# [TV2] Full / Diamond / 2D-FFT Phase Correlation tìm đúng (dx, dy) = (+7, -5)
#        -> TV2 bổ sung các test của mình vào khu vực này.
# =============================================================================
