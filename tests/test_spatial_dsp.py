"""Kiểm thử DSP không gian: DCT/IDCT + Intra (TV1) và Deblocking (TV3).

Mỗi thành viên chỉ sửa phần của mình để tránh xung đột khi merge.
"""
import numpy as np
import pytest

from hvc.deblocking import ALPHA_TABLE, compute_boundary_strength, deblock_frame
from hvc.types import MBMode

# =============================================================================
# [TV1] Integer 4x4 DCT/IDCT (QP = 0 sai số <= 1), đơn điệu theo QP, Causal Intra
#        -> TV1 bổ sung các test của mình vào khu vực này.
# =============================================================================


# =============================================================================
# [TV3] In-loop Adaptive Deblocking Filter
# =============================================================================
def _frame_info(h, w, mode, cbf_value):
    mb_modes = np.full((h // 16, w // 16), int(mode), dtype=np.int32)
    mv_field = np.zeros((h // 16, w // 16, 4, 2), dtype=np.int16)
    cbf = np.full((h // 4, w // 4), cbf_value, dtype=np.uint8)
    return mb_modes, mv_field, cbf


def _step_image(h, w, left, right, x_edge):
    img = np.full((h, w), left, dtype=np.uint8)
    img[:, x_edge:] = right
    return img


def _chroma(h, w):
    return np.full((h // 2, w // 2), 128, dtype=np.uint8)


@pytest.mark.parametrize("mode,cbf_value", [(MBMode.P_16x16, 1), (MBMode.I_16x16, 0)])
def test_deblocking_smooths_small_step_at_block_edge(mode, cbf_value):
    h = w = 32
    qp = 32
    y = _step_image(h, w, 100, 106, 16)  # bước nhảy 6 < alpha(32) = 32 -> nhiễu ô vuông
    mb_modes, mv_field, cbf = _frame_info(h, w, mode, cbf_value)
    yf, _, _ = deblock_frame(y, _chroma(h, w), _chroma(h, w), mb_modes, mv_field, cbf, qp)
    before = int(y[5, 16]) - int(y[5, 15])
    after = int(yf[5, 16]) - int(yf[5, 15])
    assert abs(after) < abs(before)
    # Vùng phẳng xa cạnh không bị đụng tới
    assert np.array_equal(yf[:, :12], y[:, :12]) and np.array_equal(yf[:, 20:], y[:, 20:])


def test_deblocking_preserves_strong_real_edge():
    h = w = 32
    qp = 32
    alpha = int(ALPHA_TABLE[qp])
    y = _step_image(h, w, 40, 40 + alpha + 60, 16)  # cạnh thật: |p0 - q0| > alpha
    mb_modes, mv_field, cbf = _frame_info(h, w, MBMode.I_16x16, 1)
    yf, _, _ = deblock_frame(y, _chroma(h, w), _chroma(h, w), mb_modes, mv_field, cbf, qp)
    assert np.array_equal(yf, y)


def test_deblocking_off_when_qp_low_or_bs_zero():
    h = w = 32
    y = _step_image(h, w, 100, 106, 16)
    mb_modes, mv_field, cbf = _frame_info(h, w, MBMode.I_16x16, 1)
    yf, _, _ = deblock_frame(y, _chroma(h, w), _chroma(h, w), mb_modes, mv_field, cbf, 10)  # alpha = 0
    assert np.array_equal(yf, y)
    mb_modes, mv_field, cbf = _frame_info(h, w, MBMode.P_SKIP, 0)  # BS = 0 mọi nơi
    yf, _, _ = deblock_frame(y, _chroma(h, w), _chroma(h, w), mb_modes, mv_field, cbf, 40)
    assert np.array_equal(yf, y)


def test_boundary_strength_rules():
    h = w = 32
    mb_modes = np.array([[MBMode.I_16x16, MBMode.P_16x16], [MBMode.P_16x16, MBMode.P_16x16]], dtype=np.int32)
    mv_field = np.zeros((2, 2, 4, 2), dtype=np.int16)
    mv_field[1, 1, :, 0] = 2  # MB dưới-phải lệch 1 pixel theo x so với MB dưới-trái
    cbf = np.zeros((h // 4, w // 4), dtype=np.uint8)
    cbf[0, 6] = 1  # khối 4x4 ở hàng 0, cột 6 (thuộc MB trên-phải) có hệ số
    bs_v, bs_h = compute_boundary_strength(mb_modes, mv_field, cbf)
    assert bs_v[0, 4] == 4  # biên MB giáp MB intra
    assert bs_v[0, 2] == 3  # cạnh trong MB intra
    assert bs_v[0, 6] == 2 and bs_v[0, 7] == 2  # hai cạnh của khối có CBF
    assert bs_v[4, 4] == 1  # cùng chế độ nhưng lệch MV 2 half-pel
    assert bs_v[4, 6] == 0  # trong cùng MB, cùng MV, không hệ số
    assert bs_h[4, 0] == 4  # cạnh ngang giáp MB intra ở trên
    assert bs_h[4, 6] == 1  # MB trên-phải (MV 0) với MB dưới-phải (MV x = 2)
    assert bs_h[2, 6] == 0  # trong MB trên-phải, không hệ số, cùng MV


def test_deblocking_chroma_and_determinism():
    rng = np.random.default_rng(0)
    h, w = 48, 64
    y = rng.integers(90, 110, size=(h, w), dtype=np.uint8)
    cb = rng.integers(120, 136, size=(h // 2, w // 2), dtype=np.uint8)
    cr = rng.integers(120, 136, size=(h // 2, w // 2), dtype=np.uint8)
    mb_modes = rng.integers(0, 6, size=(h // 16, w // 16)).astype(np.int32)
    mv_field = rng.integers(-8, 8, size=(h // 16, w // 16, 4, 2)).astype(np.int16)
    cbf = rng.integers(0, 2, size=(h // 4, w // 4)).astype(np.uint8)
    out1 = deblock_frame(y, cb, cr, mb_modes, mv_field, cbf, 36)
    out2 = deblock_frame(y.copy(), cb.copy(), cr.copy(), mb_modes, mv_field, cbf, 36)
    for a, b, src in zip(out1, out2, (y, cb, cr)):
        assert a.dtype == np.uint8 and a.shape == src.shape
        assert np.array_equal(a, b)  # tất định -> encoder và decoder cho cùng kết quả
    assert not np.array_equal(out1[1], cb)  # chroma thực sự được lọc
