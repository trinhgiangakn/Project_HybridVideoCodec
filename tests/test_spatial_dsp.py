"""Kiểm thử các khối DSP không gian: BT.601, DCT/IDCT, Intra, MJPEG và Deblocking."""
import numpy as np
import pytest

from hvc.deblocking import ALPHA_TABLE, compute_boundary_strength, deblock_frame
from hvc.types import MBMode

# =============================================================================
# Chuyển đổi màu BT.601, Integer 4x4 DCT/IDCT, Causal Intra và MJPEG Baseline
# =============================================================================
def test_color_io_bt601_roundtrip_and_odd_padding():
    """Kiểm chứng đệm biên bội 16 và chất lượng khôi phục BT.601 với kích thước lẻ."""
    from hvc.color_io import rgb_to_ycbcr420, ycbcr420_to_rgb
    from hvc.metrics import compute_psnr

    h, w = 73, 99
    yy, xx = np.mgrid[0:h, 0:w]
    rgb = np.stack(
        (
            np.clip(xx * 2, 0, 255),
            np.clip(yy * 3, 0, 255),
            np.clip((xx + yy) * 1.5, 0, 255),
        ),
        axis=-1,
    ).astype(np.uint8)
    y, cb, cr = rgb_to_ycbcr420(rgb)
    assert y.shape == (80, 112) and y.dtype == np.uint8
    assert cb.shape == (40, 56) and cr.shape == (40, 56)
    rec = ycbcr420_to_rgb(y, cb, cr, orig_h=h, orig_w=w)
    assert rec.shape == (h, w, 3) and rec.dtype == np.uint8
    assert compute_psnr(rgb, rec) > 38.0


@pytest.mark.parametrize("is_intra", [True, False])
def test_integer_4x4_dct_idct_qp0_max_error_le_1(is_intra):
    """Kiểm chứng sai số tối đa của Integer ``4x4`` DCT/IDCT tại ``QP = 0`` không quá ``1``.

    Args:
        is_intra: Chọn bù Deadzone Intra (``True``) hoặc Inter (``False``).
    """
    from hvc.transform_quant import forward_4x4_quant, inverse_4x4_dequant

    rng = np.random.default_rng(42)
    res = rng.integers(-255, 256, size=(64, 4, 4), dtype=np.int16)
    q = forward_4x4_quant(res, qp=0, is_intra=is_intra)
    rec = inverse_4x4_dequant(q, qp=0)
    assert q.shape == (64, 16) and q.dtype == np.int32
    assert rec.shape == (64, 4, 4) and rec.dtype == np.int16
    assert int(np.max(np.abs(rec.astype(np.int32) - res.astype(np.int32)))) <= 1


def test_quantization_monotonic_distortion_across_qp():
    """Kiểm chứng MSE tăng dần và số hệ số khác ``0`` giảm dần khi tăng ``QP``."""
    from hvc.transform_quant import forward_4x4_quant, inverse_4x4_dequant

    rng = np.random.default_rng(7)
    res = rng.integers(-120, 121, size=(64, 4, 4), dtype=np.int16)
    prev_mse = -1.0
    prev_nnz = 64 * 16 + 1
    for qp in (0, 12, 24, 36, 48):
        q = forward_4x4_quant(res, qp=qp, is_intra=True)
        rec = inverse_4x4_dequant(q, qp=qp)
        mse = float(np.mean((res.astype(np.float64) - rec.astype(np.float64)) ** 2))
        nnz = int(np.count_nonzero(q))
        assert mse >= prev_mse
        assert nnz <= prev_nnz
        prev_mse = mse
        prev_nnz = nnz


@pytest.mark.parametrize("size", [8, 16])
def test_causal_intra_prediction_all_modes_and_causality(size):
    """Kiểm chứng đủ 4 chế độ Intra và tính nhân quả tuyệt đối cho khối ``size x size``.

    Args:
        size: Kích thước cạnh khối Intra (``8`` hoặc ``16``).
    """
    from hvc.intra import predict_intra_block, select_best_intra_mode

    rng = np.random.default_rng(123)
    plane_a = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    r, c = 16, 16
    plane_b = plane_a.copy()
    # Thay đổi vùng chưa mã hóa (bên trong, bên dưới, bên phải) không được ảnh hưởng dự đoán.
    plane_b[r:, c:] = 255 - plane_b[r:, c:]
    plane_b[r - 1, c + size :] = 0
    for mode in range(4):
        pa = predict_intra_block(plane_a, r, c, size, mode)
        pb = predict_intra_block(plane_b, r, c, size, mode)
        assert pa.shape == (size, size) and pa.dtype == np.uint8
        assert np.array_equal(pa, pb)
    cur = plane_a[r : r + size, c : c + size]
    best_mode, pred, sad = select_best_intra_mode(cur, plane_a, r, c, size)
    assert 0 <= best_mode <= 3 and pred.shape == (size, size) and sad >= 0


def test_mjpeg_baseline_3ch_encode_decode_parity():
    """Kiểm chứng MJPEG Baseline 3 kênh khớp bit mã hóa/giải mã và tăng PSNR theo ``quality``."""
    from hvc.color_io import rgb_to_ycbcr420
    from hvc.data_utils import generate_synthetic_video
    from hvc.metrics import compute_psnr
    from hvc.mjpeg_baseline import decode_mjpeg, encode_mjpeg

    frames = generate_synthetic_video(num_frames=3, height=64, width=80)
    h, w = frames[0].shape[:2]
    ycc = [rgb_to_ycbcr420(f) for f in frames]
    psnrs = []
    for q in (20, 50, 85):
        bs, enc_rec, stats = encode_mjpeg(ycc, quality=q, orig_shape=(h, w))
        dec_rec = decode_mjpeg(bs)
        assert len(dec_rec) == len(frames) and stats["total_bytes"] == len(bs)
        for a, b in zip(enc_rec, dec_rec):
            assert np.array_equal(a, b)
        psnrs.append(float(np.mean([compute_psnr(o, r) for o, r in zip(frames, dec_rec)])))
    assert psnrs[0] < psnrs[1] < psnrs[2]


# =============================================================================
# Bộ lọc khử khối thích nghi trong vòng lặp (In-loop Adaptive Deblocking Filter)
# =============================================================================
def _frame_info(h, w, mode, cbf_value):
    """Tạo bộ dữ liệu ``(mb_modes, mv_field, cbf)`` đồng nhất cho kiểm thử Deblocking.

    Args:
        h: Chiều cao khung hình (pixel).
        w: Chiều rộng khung hình (pixel).
        mode: Chế độ Macroblock điền cho toàn khung.
        cbf_value: Giá trị cờ ``CBF`` điền cho lưới khối ``4x4``.

    Returns:
        Bộ ba ``(mb_modes, mv_field, cbf)``.
    """
    mb_modes = np.full((h // 16, w // 16), int(mode), dtype=np.int32)
    mv_field = np.zeros((h // 16, w // 16, 4, 2), dtype=np.int16)
    cbf = np.full((h // 4, w // 4), cbf_value, dtype=np.uint8)
    return mb_modes, mv_field, cbf


def _step_image(h, w, left, right, x_edge):
    """Tạo ảnh mặt phẳng độ sáng gồm hai miền giá trị cách nhau tại cạnh dọc ``x_edge``.

    Args:
        h: Chiều cao ảnh.
        w: Chiều rộng ảnh.
        left: Mức xám bên trái cạnh dọc.
        right: Mức xám bên phải cạnh dọc.
        x_edge: Tọa độ cột đặt bước nhảy.

    Returns:
        Mảng ảnh ``(h, w)`` kiểu ``uint8``.
    """
    img = np.full((h, w), left, dtype=np.uint8)
    img[:, x_edge:] = right
    return img


def _chroma(h, w):
    """Tạo mặt phẳng sắc độ phẳng giá trị trung tính ``128`` kích thước ``(h//2, w//2)``.

    Args:
        h: Chiều cao mặt phẳng độ sáng gốc.
        w: Chiều rộng mặt phẳng độ sáng gốc.

    Returns:
        Mảng sắc độ ``(h//2, w//2)`` kiểu ``uint8``.
    """
    return np.full((h // 2, w // 2), 128, dtype=np.uint8)


@pytest.mark.parametrize("mode,cbf_value", [(MBMode.P_16x16, 1), (MBMode.I_16x16, 0)])
def test_deblocking_smooths_small_step_at_block_edge(mode, cbf_value):
    """Kiểm chứng bộ lọc làm mượt bước nhảy nhỏ tại biên khối nhưng giữ vùng phẳng xa cạnh.

    Args:
        mode: Chế độ Macroblock thử nghiệm.
        cbf_value: Giá trị cờ ``CBF`` đi kèm.
    """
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
    """Kiểm chứng bộ lọc giữ nguyên cạnh vật thể thật có chênh lệch lớn hơn ``alpha(QP)``."""
    h = w = 32
    qp = 32
    alpha = int(ALPHA_TABLE[qp])
    y = _step_image(h, w, 40, 40 + alpha + 60, 16)  # cạnh thật: |p0 - q0| > alpha
    mb_modes, mv_field, cbf = _frame_info(h, w, MBMode.I_16x16, 1)
    yf, _, _ = deblock_frame(y, _chroma(h, w), _chroma(h, w), mb_modes, mv_field, cbf, qp)
    assert np.array_equal(yf, y)


def test_deblocking_off_when_qp_low_or_bs_zero():
    """Kiểm chứng bộ lọc tự động tắt khi ``QP`` thấp (``alpha = 0``) hoặc ``BS = 0``."""
    h = w = 32
    y = _step_image(h, w, 100, 106, 16)
    mb_modes, mv_field, cbf = _frame_info(h, w, MBMode.I_16x16, 1)
    yf, _, _ = deblock_frame(y, _chroma(h, w), _chroma(h, w), mb_modes, mv_field, cbf, 10)  # alpha = 0
    assert np.array_equal(yf, y)
    mb_modes, mv_field, cbf = _frame_info(h, w, MBMode.P_SKIP, 0)  # BS = 0 mọi nơi
    yf, _, _ = deblock_frame(y, _chroma(h, w), _chroma(h, w), mb_modes, mv_field, cbf, 40)
    assert np.array_equal(yf, y)


def test_boundary_strength_rules():
    """Kiểm chứng đủ 5 mức cường độ biên ``BS`` (``0..4``) theo chế độ, ``CBF`` và ``dMV``."""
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
    """Kiểm chứng lọc sắc độ hoạt động thực tế và kết quả hoàn toàn tất định."""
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
