"""Kiểm thử đơn vị cho bù chuyển động, ước lượng chuyển động, chọn chế độ, điều khiển tốc độ và lọc FIR 6-tap."""

from __future__ import annotations

import numpy as np

from hvc.motion_compensation import (
    compensate_chroma_block,
    compensate_luma_block,
    predict_mvp,
)
from hvc.motion_estimation import (
    compute_me_cost,
    diamond_search_block,
    fft_phase_corr_block,
    full_search_block,
    se_bits,
)


def test_predict_mvp_causal_neighbors() -> None:
    """Kiểm tra suy đoán vector chuyển động MVP từ các khối lân cận nhân quả (A, B, C)."""
    mv_grid = np.zeros((2, 2, 4, 2), dtype=np.int16)
    # Khối con góc trên-trái không có lân cận -> (0, 0).
    assert predict_mvp(mv_grid, 0, 0, 0) == (np.int16(0), np.int16(0))

    # Chỉ có lân cận trái A khả dụng.
    mv_grid[0, 0, 0] = [6, -4]
    assert predict_mvp(mv_grid, 0, 0, 1) == (np.int16(6), np.int16(-4))

    # Trung vị của A, B, C tại MB(1,0) sub_idx=1: A=(1,0)[0], B=(0,0)[3], C=(0,1)[2].
    mv_grid[1, 0, 0] = [4, 4]   # A
    mv_grid[0, 0, 3] = [2, 8]   # B
    mv_grid[0, 1, 2] = [10, 0]  # C
    assert predict_mvp(mv_grid, 1, 0, 1) == (np.int16(4), np.int16(4))


def test_compensate_luma_block_phases_and_clamping() -> None:
    """Kiểm tra bù chuyển động kênh luma cho MV nguyên, half-pel âm và kẹp biên."""
    planes = np.zeros((4, 32, 32), dtype=np.uint8)
    for p in range(4):
        planes[p] = (np.arange(32 * 32, dtype=np.int32).reshape(32, 32) + p) % 256

    # MV nguyên (2, -2) -> dx=1, dy=-1, pha=0.
    b0 = compensate_luma_block(planes, 8, 8, 16, 2, -2)
    assert b0.shape == (16, 16)
    assert b0.dtype == np.uint8
    assert np.array_equal(b0, planes[0, 7:23, 9:25])

    # MV half-pel âm (-1, -3) -> dx=-1, dy=-2, pha=3.
    b3 = compensate_luma_block(planes, 8, 8, 8, np.int16(-1), np.int16(-3))
    assert b3.shape == (8, 8)
    assert np.array_equal(b3, planes[3, 6:14, 7:15])

    # Kẹp biên ngoài ảnh ở góc trên-trái.
    bc = compensate_luma_block(planes, 0, 0, 8, -4, -4)
    assert bc.shape == (8, 8)
    assert bc[0, 0] == planes[0, 0, 0]


def test_compensate_chroma_block_quarter_pel() -> None:
    """Kiểm tra bù chuyển động kênh sắc độ ở độ chính xác quarter-pel và kẹp biên."""
    ref_c = np.arange(16 * 16, dtype=np.uint8).reshape(16, 16)

    # MV luma (4, -4) -> dịch nguyên kênh chroma (1, -1).
    b0 = compensate_chroma_block(ref_c, 4, 4, 8, 4, -4)
    assert b0.shape == (8, 8)
    assert b0.dtype == np.uint8
    assert np.array_equal(b0, ref_c[3:11, 5:13])

    # MV luma (2, 2) -> nội suy song tuyến half-pel (0.5, 0.5) trên chroma.
    b2 = compensate_chroma_block(ref_c, 4, 4, 4, 2, 2)
    expected = (
        (
            ref_c[4:8, 4:8].astype(np.int32)
            + ref_c[4:8, 5:9]
            + ref_c[5:9, 4:8]
            + ref_c[5:9, 5:9]
            + 2
        )
        >> 2
    ).astype(np.uint8)
    assert np.array_equal(b2, expected)

    # Tọa độ quarter-pel âm kèm kẹp biên.
    bc = compensate_chroma_block(ref_c, 0, 0, 4, np.int16(-1), np.int16(-3))
    assert bc.shape == (4, 4)
    assert bc.dtype == np.uint8


def test_full_search_block_synthetic_shift() -> None:
    """Kiểm tra Full Search tìm đúng độ dịch nguyên tổng hợp và ưu tiên MVP ở vùng phẳng."""
    assert se_bits(0) == 1
    assert se_bits(1) == 3
    assert se_bits(-1) == 3
    assert compute_me_cost(10, 2, 0, 2, 0, 0.5) == 11.0

    rng = np.random.default_rng(42)
    ref = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    planes = np.zeros((4, 64, 64), dtype=np.uint8)
    planes[0] = ref

    # Dịch nguyên (+7, -5) pixel -> MV half-pel (+14, -10).
    cur_blk = ref[16 - 5 : 32 - 5, 16 + 7 : 32 + 7]
    mv_x, mv_y, sad, search_pts = full_search_block(
        cur_blk, planes, 16, 16, 16, 16, (0, 0), 0.5
    )
    assert (mv_x, mv_y) == (14, -10)
    assert isinstance(mv_x, np.int16)
    assert isinstance(mv_y, np.int16)
    assert sad == 0
    assert search_pts == 33 * 33

    # Vùng phẳng ưu tiên chọn đúng MVP vì chi phí MVD bằng 0.
    flat_planes = np.zeros((4, 32, 32), dtype=np.uint8)
    flat_blk = np.zeros((16, 16), dtype=np.uint8)
    mvx2, mvy2, sad2, pts2 = full_search_block(
        flat_blk, flat_planes, 8, 8, 16, 4, (4, -2), 1.0
    )
    assert (mvx2, mvy2) == (4, -2)
    assert sad2 == 0
    assert pts2 == 9 * 9


def test_full_search_block_halfpel_refinement() -> None:
    """Kiểm tra bước tinh chỉnh half-pel của Full Search khôi phục đúng MV lẻ nửa pixel."""
    rng = np.random.default_rng(123)
    planes = np.zeros((4, 64, 64), dtype=np.uint8)
    base_ref = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    planes[0] = base_ref
    # Dựng các mặt phẳng half-pel trung bình lân cận để bước tìm nguyên dừng gần (14, -10).
    planes[1] = ((base_ref.astype(np.int32) + np.roll(base_ref, -1, axis=1)) >> 1).astype(np.uint8)
    planes[2] = ((base_ref.astype(np.int32) + np.roll(base_ref, -1, axis=0)) >> 1).astype(np.uint8)
    planes[3] = (
        (
            base_ref.astype(np.int32)
            + np.roll(base_ref, -1, axis=1)
            + np.roll(base_ref, -1, axis=0)
            + np.roll(np.roll(base_ref, -1, axis=1), -1, axis=0)
            + 2
        )
        >> 2
    ).astype(np.uint8)

    # Khối mục tiêu khớp MV half-pel (15, -9): pha 3 (0.5, 0.5) tại độ dịch nguyên (dx=7, dy=-5).
    cur_blk = planes[3, 16 - 5 : 32 - 5, 16 + 7 : 32 + 7]
    mv_x, mv_y, sad, search_pts = full_search_block(
        cur_blk, planes, 16, 16, 16, 12, (0, 0), 0.5, use_halfpel=True
    )
    assert (mv_x, mv_y) == (15, -9)
    assert isinstance(mv_x, np.int16)
    assert isinstance(mv_y, np.int16)
    assert sad == 0
    assert search_pts == (25 * 25) + 8


def test_diamond_search_block_patterns_and_counts() -> None:
    """Kiểm tra mẫu tìm kiếm LDSP/SDSP và số điểm đánh giá chính xác của Diamond Search."""
    # Vùng phẳng với MVP=(0, 0): 1 (khởi tạo) + 8 (LDSP) + 4 (SDSP) = 13 điểm; bật half-pel thêm 8 = 21 điểm.
    flat_planes = np.zeros((4, 64, 64), dtype=np.uint8)
    flat_blk = np.zeros((16, 16), dtype=np.uint8)

    mvx, mvy, sad, pts = diamond_search_block(
        flat_blk, flat_planes, 16, 16, 16, 16, 0, 0, 1.0, False
    )
    assert (mvx, mvy) == (0, 0)
    assert sad == 0
    assert pts == 13

    mvx_hp, mvy_hp, sad_hp, pts_hp = diamond_search_block(
        flat_blk, flat_planes, 16, 16, 16, 16, 0, 0, 1.0, True
    )
    assert (mvx_hp, mvy_hp) == (0, 0)
    assert sad_hp == 0
    assert pts_hp == 21

    # Vùng phẳng với MVP != (0, 0): ưu tiên MVP sau 2 điểm khởi tạo (gốc + MVP) + 8 + 4 = 14 điểm.
    mvx_m, mvy_m, sad_m, pts_m = diamond_search_block(
        flat_blk, flat_planes, 16, 16, 16, 16, 10, -8, 1.0, False
    )
    assert (mvx_m, mvy_m) == (10, -8)
    assert sad_m == 0
    assert pts_m == 14


def test_diamond_search_block_smooth_shift_and_halfpel() -> None:
    """Kiểm tra Diamond Search hội tụ đúng trên bề mặt trơn đơn cực ở cả mức nguyên và half-pel."""
    # Dùng bề mặt sin/cos trơn đơn cực để Diamond Search hội tụ đúng về cực tiểu toàn cục.
    yy, xx = np.mgrid[0:80, 0:80].astype(np.float64)
    base = (
        127.0
        + 60.0 * np.sin(xx / 9.0) * np.cos(yy / 9.0)
        + 40.0 * np.cos((xx - yy) / 11.0)
    )
    base_ref = np.clip(np.round(base), 0, 255).astype(np.uint8)
    planes = np.zeros((4, 80, 80), dtype=np.uint8)
    planes[0] = base_ref
    planes[1] = ((base_ref.astype(np.int32) + np.roll(base_ref, -1, axis=1)) >> 1).astype(np.uint8)
    planes[2] = ((base_ref.astype(np.int32) + np.roll(base_ref, -1, axis=0)) >> 1).astype(np.uint8)
    planes[3] = (
        (
            base_ref.astype(np.int32)
            + np.roll(base_ref, -1, axis=1)
            + np.roll(base_ref, -1, axis=0)
            + np.roll(np.roll(base_ref, -1, axis=1), -1, axis=0)
            + 2
        )
        >> 2
    ).astype(np.uint8)

    # Dịch nguyên (+5, -4) -> MV half-pel (+10, -8).
    cur_int = planes[0, 24 - 4 : 40 - 4, 24 + 5 : 40 + 5]
    mvx_ds, mvy_ds, sad_ds, pts_ds = diamond_search_block(
        cur_int, planes, 24, 24, 16, 16, 0, 0, 0.5, False
    )
    mvx_fs, mvy_fs, sad_fs, pts_fs = full_search_block(
        cur_int, planes, 24, 24, 16, 16, (0, 0), 0.5, use_halfpel=False
    )
    assert (mvx_ds, mvy_ds) == (mvx_fs, mvy_fs) == (10, -8)
    assert sad_ds == sad_fs == 0
    assert pts_ds < pts_fs / 10

    # Dịch (+7, -5) -> MV half-pel (+14, -10).
    cur_75 = planes[0, 24 - 5 : 40 - 5, 24 + 7 : 40 + 7]
    mvx_75, mvy_75, sad_75, pts_75 = diamond_search_block(
        cur_75, planes, 24, 24, 16, 16, 0, 0, 0.5, False
    )
    assert (mvx_75, mvy_75) == (14, -10)
    assert sad_75 == 0
    assert pts_75 < pts_fs / 10

    # Dịch half-pel (+5.5, -3.5) -> MV half-pel (+11, -7), pha 3 tại (dx=5, dy=-4).
    cur_hp = planes[3, 24 - 4 : 40 - 4, 24 + 5 : 40 + 5]
    mvx_hp, mvy_hp, sad_hp, pts_hp = diamond_search_block(
        cur_hp, planes, 24, 24, 16, 16, 8, -6, 0.5, True
    )
    assert (mvx_hp, mvy_hp) == (11, -7)
    assert sad_hp == 0
    assert pts_hp < (33 * 33 + 8) / 10

    # Xác nhận hàm thực sự là bộ điều phối Numba @njit.
    assert hasattr(diamond_search_block, "py_func")


def _install_mock_spatial_modules(monkeypatch, *, intra_const: int = 0):
    """Cài đặt mô-đun giả lập ``hvc.transform_quant`` và ``hvc.intra`` phục vụ kiểm thử cô lập.

    Args:
        monkeypatch: Fixture ``monkeypatch`` của pytest để ghi đè ``sys.modules``.
        intra_const: Giá trị hằng số mặc định dùng cho dự đoán Intra giả lập.

    Returns:
        Danh sách ghi lại các lời gọi hàm biến đổi/lượng tử hóa.
    """
    import sys
    import types

    from hvc.types import ZIGZAG_4X4

    inv_zigzag = np.argsort(ZIGZAG_4X4)
    calls: list[tuple[str, tuple[int, ...], np.dtype, int, bool | None]] = []

    def mock_forward_4x4_quant(
        res_blocks: np.ndarray, qp: int, is_intra: bool
    ) -> np.ndarray:
        """Giả lập quét zigzag thuận không mất mát thay cho DCT/lượng tử hóa.

        Args:
            res_blocks: Lô khối phần dư ``(N, 4, 4)`` kiểu ``int16``.
            qp: Tham số lượng tử hóa.
            is_intra: Cờ chỉ khối Intra hay Inter.

        Returns:
            Mảng ``(N, 16)`` kiểu ``int32`` đã quét zigzag.
        """
        assert res_blocks.dtype == np.int16
        assert res_blocks.ndim == 3 and res_blocks.shape[1:] == (4, 4)
        assert isinstance(is_intra, bool)
        calls.append(("fwd", res_blocks.shape, res_blocks.dtype, qp, is_intra))
        flat = res_blocks.reshape(res_blocks.shape[0], 16)
        return flat[:, ZIGZAG_4X4].astype(np.int32)

    def mock_inverse_4x4_dequant(q_zigzag: np.ndarray, qp: int) -> np.ndarray:
        """Giả lập khôi phục zigzag ngược không mất mát thay cho giải lượng tử/IDCT.

        Args:
            q_zigzag: Mảng hệ số ``(N, 16)`` kiểu ``int32``.
            qp: Tham số lượng tử hóa.

        Returns:
            Lô khối ``(N, 4, 4)`` kiểu ``int16``.
        """
        assert q_zigzag.dtype == np.int32
        assert q_zigzag.ndim == 2 and q_zigzag.shape[1] == 16
        calls.append(("inv", q_zigzag.shape, q_zigzag.dtype, qp, None))
        unzigzag = q_zigzag[:, inv_zigzag]
        return unzigzag.reshape(q_zigzag.shape[0], 4, 4).astype(np.int16)

    def mock_predict_intra_block(
        rec_plane: np.ndarray, r: int, c: int, size: int, mode: int
    ) -> np.ndarray:
        """Giả lập dự đoán Intra đơn giản (Vertical, Horizontal, DC hoặc hằng số).

        Args:
            rec_plane: Mặt phẳng ảnh đã tái tạo nhân quả.
            r: Tọa độ hàng góc trên-trái khối.
            c: Tọa độ cột góc trên-trái khối.
            size: Kích thước cạnh khối vuông.
            mode: Mã chế độ dự đoán Intra.

        Returns:
            Khối dự đoán ``(size, size)`` kiểu ``uint8``.
        """
        if mode == 0 and r > 0:  # Vertical (dọc)
            return np.repeat(rec_plane[r - 1 : r, c : c + size], size, axis=0).astype(
                np.uint8
            )
        if mode == 1 and c > 0:  # Horizontal (ngang)
            return np.repeat(rec_plane[r : r + size, c - 1 : c], size, axis=1).astype(
                np.uint8
            )
        if mode == 2:  # DC (trung bình)
            vals = []
            if r > 0:
                vals.append(rec_plane[r - 1, c : c + size].astype(np.int32))
            if c > 0:
                vals.append(rec_plane[r : r + size, c - 1].astype(np.int32))
            dc = int(np.mean(np.concatenate(vals))) if vals else intra_const or 128
            return np.full((size, size), dc, dtype=np.uint8)
        return np.full((size, size), intra_const or 128, dtype=np.uint8)

    def mock_select_best_intra_mode(
        cur_blk: np.ndarray, rec_plane: np.ndarray, r: int, c: int, size: int
    ) -> tuple[int, np.ndarray, int]:
        """Chọn chế độ Intra giả lập có SAD nhỏ nhất trên 4 chế độ cơ bản.

        Args:
            cur_blk: Khối ảnh gốc ``(size, size)``.
            rec_plane: Mặt phẳng ảnh đã tái tạo nhân quả.
            r: Tọa độ hàng góc trên-trái khối.
            c: Tọa độ cột góc trên-trái khối.
            size: Kích thước cạnh khối vuông.

        Returns:
            Bộ ``(best_mode, best_pred, best_sad)``.
        """
        best_mode = 0
        best_sad = 1 << 30
        best_pred = np.full((size, size), 128, dtype=np.uint8)
        cur_i16 = cur_blk.astype(np.int16)
        for m in range(4):
            p = mock_predict_intra_block(rec_plane, r, c, size, m)
            sad = int(np.sum(np.abs(cur_i16 - p.astype(np.int16))))
            if sad < best_sad:
                best_sad = sad
                best_mode = m
                best_pred = p
        return best_mode, best_pred, best_sad

    fake_tq = types.ModuleType("hvc.transform_quant")
    fake_tq.forward_4x4_quant = mock_forward_4x4_quant  # type: ignore[attr-defined]
    fake_tq.inverse_4x4_dequant = mock_inverse_4x4_dequant  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hvc.transform_quant", fake_tq)

    fake_intra = types.ModuleType("hvc.intra")
    fake_intra.predict_intra_block = mock_predict_intra_block  # type: ignore[attr-defined]
    fake_intra.select_best_intra_mode = mock_select_best_intra_mode  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hvc.intra", fake_intra)
    return calls


def test_detect_scene_change() -> None:
    """Kiểm tra phát hiện chuyển cảnh phân biệt đúng giữa đổi sáng nhẹ, hoán vị histogram và cắt cảnh thật."""
    from hvc.mode_decision import detect_scene_change

    rng = np.random.default_rng(101)
    frame_a = rng.integers(0, 80, size=(64, 64), dtype=np.uint8)

    # Hai khung giống hệt -> False.
    assert detect_scene_change(frame_a, frame_a) is False

    # Thay đổi độ sáng nhẹ (MAD < 28) -> False.
    frame_small = np.clip(frame_a.astype(np.int16) + 5, 0, 255).astype(np.uint8)
    assert detect_scene_change(frame_small, frame_a) is False

    # MAD lớn (>= 28) nhưng histogram trùng khớp (tương quan == 1.0) -> False.
    frame_shuffled = frame_a.ravel().copy()
    rng.shuffle(frame_shuffled)
    frame_shuffled = frame_shuffled.reshape(frame_a.shape)
    assert np.mean(np.abs(frame_shuffled.astype(np.int16) - frame_a.astype(np.int16))) >= 20.0
    # Dựng cặp ảnh hai nửa đối xứng để chắc chắn MAD >= 28 và histogram giống hệt.
    stripes_a = np.zeros((64, 64), dtype=np.uint8)
    stripes_a[:, :32] = 20
    stripes_a[:, 32:] = 220
    stripes_b = np.fliplr(stripes_a)
    assert np.mean(np.abs(stripes_a.astype(np.int16) - stripes_b.astype(np.int16))) == 200.0
    assert detect_scene_change(stripes_b, stripes_a) is False

    # Cắt cảnh thật: độ sáng cao và histogram khác hẳn (MAD >= 28 và corr < 0.65).
    frame_cut = rng.integers(180, 256, size=(64, 64), dtype=np.uint8)
    assert detect_scene_change(frame_cut, frame_a) is True

    # Chuyển đột ngột từ đen tuyền sang trắng tinh -> True.
    black = np.zeros((32, 32), dtype=np.uint8)
    white = np.full((32, 32), 255, dtype=np.uint8)
    assert detect_scene_change(white, black) is True


def test_choose_p_macroblock_mode_p16x16_mock(monkeypatch) -> None:
    """Kiểm tra chọn chế độ ``P_16x16`` với mô-đun biến đổi và Intra giả lập.

    Args:
        monkeypatch: Fixture ``monkeypatch`` của pytest.
    """
    from hvc.mode_decision import choose_p_macroblock_mode
    from hvc.types import CodecConfig, MBMode, MacroblockData

    _install_mock_spatial_modules(monkeypatch)

    rng = np.random.default_rng(7)
    h, w = 64, 64
    ref_y = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    ref_planes = np.zeros((4, h, w), dtype=np.uint8)
    for p in range(4):
        ref_planes[p] = ref_y
    ref_cb = rng.integers(0, 256, size=(h // 2, w // 2), dtype=np.uint8)
    ref_cr = rng.integers(0, 256, size=(h // 2, w // 2), dtype=np.uint8)

    cur_y = ref_y.copy()
    cur_cb = ref_cb.copy()
    cur_cr = ref_cr.copy()
    # Đặt khối bị dịch chuyển kèm nhiễu nhỏ tại MB (1, 1) -> (r=16, c=16).
    cur_y[16:32, 16:32] = np.clip(
        ref_y[16 - 2 : 32 - 2, 16 + 3 : 32 + 3].astype(np.int16) + 2, 0, 255
    ).astype(np.uint8)
    cur_cb[8:16, 8:16] = rng.integers(0, 256, size=(8, 8), dtype=np.uint8)
    cur_cr[8:16, 8:16] = rng.integers(0, 256, size=(8, 8), dtype=np.uint8)

    rec_y = np.zeros_like(cur_y)
    rec_cb = np.zeros_like(cur_cb)
    rec_cr = np.zeros_like(cur_cr)

    mv_grid = np.zeros((h // 16, w // 16, 4, 2), dtype=np.int16)
    # Lân cận trái A của MB (1, 1) sub_idx=0 là MB (1, 0) sub_idx=1.
    mv_grid[1, 0, 1] = [2, -2]

    cfg = CodecConfig(me_algo="full", search_range=8, use_halfpel=False, qp=26)
    mb = choose_p_macroblock_mode(
        cur_y,
        cur_cb,
        cur_cr,
        ref_planes,
        ref_cb,
        ref_cr,
        rec_y,
        rec_cb,
        rec_cr,
        mv_grid,
        mb_r=1,
        mb_c=1,
        qp=26,
        config=cfg,
    )

    assert isinstance(mb, MacroblockData)
    assert mb.mb_r == 1 and mb.mb_c == 1
    assert mb.mode == MBMode.P_16x16
    assert mb.intra_modes_y == []
    assert mb.intra_mode_c == 0
    assert len(mb.mv_list) == 1
    assert len(mb.mvd_list) == 1
    assert mb.mv_list[0] == (6, -4)
    # MVP từ A=(2,-2), B=(0,0), C=(0,0) cho trung vị là (0, 0).
    assert mb.mvd_list[0] == (6, -4)

    # Cả 4 ô của mv_grid được ghi đồng nhất MV thắng để suy đoán MVP kế tiếp.
    assert np.all(mv_grid[1, 1, :, 0] == 6)
    assert np.all(mv_grid[1, 1, :, 1] == -4)

    assert mb.q_y.shape == (16, 16) and mb.q_y.dtype == np.int32
    assert mb.q_cb.shape == (4, 16) and mb.q_cb.dtype == np.int32
    assert mb.q_cr.shape == (4, 16) and mb.q_cr.dtype == np.int32
    assert mb.rec_y.shape == (16, 16) and mb.rec_y.dtype == np.uint8
    assert mb.rec_cb.shape == (8, 8) and mb.rec_cb.dtype == np.uint8
    assert mb.rec_cr.shape == (8, 8) and mb.rec_cr.dtype == np.uint8
    assert mb.pred_y.shape == (16, 16) and mb.pred_y.dtype == np.uint8

    # Với mock transform/quant không mất mát, tái tạo cục bộ phải khớp tuyệt đối MB hiện tại.
    assert np.array_equal(mb.rec_y, cur_y[16:32, 16:32])
    assert np.array_equal(mb.rec_cb, cur_cb[8:16, 8:16])
    assert np.array_equal(mb.rec_cr, cur_cr[8:16, 8:16])


def test_choose_p_macroblock_mode_all_rdo_candidates(monkeypatch) -> None:
    """Kiểm tra bộ quyết định RDO chọn đúng ``P_SKIP``, ``P_8x8`` và ``P_INTRA`` theo tình huống.

    Args:
        monkeypatch: Fixture ``monkeypatch`` của pytest.
    """
    from hvc.mode_decision import (
        _compute_lambda_mode,
        _estimate_rle_block_bits,
        _ue_bits,
        choose_p_macroblock_mode,
    )
    from hvc.types import CodecConfig, MBMode, SUB_8X8_OFFSETS

    # Kiểm tra công thức hệ số Lagrange lambda(QP) và các hàm ước lượng số bit.
    assert np.isclose(_compute_lambda_mode(12), 0.85)
    assert np.isclose(_compute_lambda_mode(15), 1.70)
    assert _ue_bits(0) == 1 and _ue_bits(1) == 3 and _ue_bits(3) == 5
    assert _estimate_rle_block_bits(np.zeros(16, dtype=np.int32)) == 1
    nz_blk = np.zeros(16, dtype=np.int32)
    nz_blk[0] = 3
    nz_blk[4] = -1
    assert _estimate_rle_block_bits(nz_blk) > 1

    _install_mock_spatial_modules(monkeypatch)

    rng = np.random.default_rng(2027)
    h, w = 64, 64
    ref_y = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
    ref_planes = np.broadcast_to(ref_y, (4, h, w)).copy()
    ref_cb = rng.integers(0, 256, size=(h // 2, w // 2), dtype=np.uint8)
    ref_cr = rng.integers(0, 256, size=(h // 2, w // 2), dtype=np.uint8)
    rec_y = np.zeros_like(ref_y)
    rec_cb = np.zeros_like(ref_cb)
    rec_cr = np.zeros_like(ref_cr)

    # 1. P_SKIP: MB hiện tại khớp chính xác MVP=(4, -2) với phần dư bằng 0.
    mv_grid_skip = np.zeros((h // 16, w // 16, 4, 2), dtype=np.int16)
    mv_grid_skip[1, 0, 1] = [4, -2]  # A
    mv_grid_skip[0, 1, 2] = [4, -2]  # B
    mv_grid_skip[0, 2, 2] = [4, -2]  # C
    cur_y_skip = ref_y.copy()
    cur_cb_skip = ref_cb.copy()
    cur_cr_skip = ref_cr.copy()
    # MVP=(4, -2) -> luma (dx=2, dy=-1), chroma (dx=1, dy=-0.5).
    from hvc.motion_compensation import compensate_chroma_block

    cur_y_skip[16:32, 16:32] = ref_y[15:31, 18:34]
    cur_cb_skip[8:16, 8:16] = compensate_chroma_block(ref_cb, 8, 8, 8, 4, -2)
    cur_cr_skip[8:16, 8:16] = compensate_chroma_block(ref_cr, 8, 8, 8, 4, -2)

    cfg_full = CodecConfig(me_algo="full", search_range=8, use_halfpel=False, qp=26)
    mb_skip = choose_p_macroblock_mode(
        cur_y_skip,
        cur_cb_skip,
        cur_cr_skip,
        ref_planes,
        ref_cb,
        ref_cr,
        rec_y,
        rec_cb,
        rec_cr,
        mv_grid_skip,
        1,
        1,
        26,
        cfg_full,
    )
    assert mb_skip.mode == MBMode.P_SKIP
    assert mb_skip.mvd_list == []
    assert mb_skip.mv_list == [(4, -2)]
    assert not np.any(mb_skip.q_y) and not np.any(mb_skip.q_cb) and not np.any(mb_skip.q_cr)
    assert np.all(mv_grid_skip[1, 1, :, 0] == 4)
    assert np.all(mv_grid_skip[1, 1, :, 1] == -2)

    # 2. P_8x8: 4 khối con có 4 độ dịch lớn khác nhau.
    cur_y_8x8 = ref_y.copy()
    shifts = [(2, -2), (-3, 2), (4, 3), (-2, -3)]
    for (ro, co), (dx, dy) in zip(SUB_8X8_OFFSETS, shifts):
        cur_y_8x8[16 + ro : 16 + ro + 8, 16 + co : 16 + co + 8] = ref_y[
            16 + ro + dy : 16 + ro + dy + 8,
            16 + co + dx : 16 + co + dx + 8,
        ]
    mv_grid_8x8 = np.zeros((h // 16, w // 16, 4, 2), dtype=np.int16)
    mb_8x8 = choose_p_macroblock_mode(
        cur_y_8x8,
        ref_cb,
        ref_cr,
        ref_planes,
        ref_cb,
        ref_cr,
        rec_y,
        rec_cb,
        rec_cr,
        mv_grid_8x8,
        1,
        1,
        26,
        cfg_full,
    )
    assert mb_8x8.mode == MBMode.P_8x8
    assert len(mb_8x8.mv_list) == 4 and len(mb_8x8.mvd_list) == 4
    expected_mvs = [(dx * 2, dy * 2) for dx, dy in shifts]
    assert mb_8x8.mv_list == expected_mvs
    for sub_idx, (ex, ey) in enumerate(expected_mvs):
        assert tuple(mv_grid_8x8[1, 1, sub_idx]) == (ex, ey)

    # Khi tắt enable_subblock_8x8 thì không được chọn chế độ P_8x8.
    cfg_no8 = CodecConfig(
        me_algo="full", search_range=8, use_halfpel=False, qp=26, enable_subblock_8x8=False
    )
    mv_grid_no8 = np.zeros((h // 16, w // 16, 4, 2), dtype=np.int16)
    mb_no8 = choose_p_macroblock_mode(
        cur_y_8x8,
        ref_cb,
        ref_cr,
        ref_planes,
        ref_cb,
        ref_cr,
        rec_y,
        rec_cb,
        rec_cr,
        mv_grid_no8,
        1,
        1,
        26,
        cfg_no8,
    )
    assert mb_no8.mode != MBMode.P_8x8

    # 3. P_INTRA: ảnh tham chiếu không liên quan nhưng khớp hoàn toàn hàng nhân quả phía trên (chế độ Vertical).
    rec_y_intra = np.full((h, w), 200, dtype=np.uint8)
    rec_cb_intra = np.full((h // 2, w // 2), 100, dtype=np.uint8)
    rec_cr_intra = np.full((h // 2, w // 2), 150, dtype=np.uint8)
    cur_y_intra = ref_y.copy()
    cur_cb_intra = ref_cb.copy()
    cur_cr_intra = ref_cr.copy()
    cur_y_intra[16:32, 16:32] = 200
    cur_cb_intra[8:16, 8:16] = 100
    cur_cr_intra[8:16, 8:16] = 150
    ref_noise = rng.integers(0, 120, size=(h, w), dtype=np.uint8)
    ref_noise_planes = np.broadcast_to(ref_noise, (4, h, w)).copy()
    mv_grid_intra = np.full((h // 16, w // 16, 4, 2), 7, dtype=np.int16)

    mb_intra = choose_p_macroblock_mode(
        cur_y_intra,
        cur_cb_intra,
        cur_cr_intra,
        ref_noise_planes,
        ref_cb,
        ref_cr,
        rec_y_intra,
        rec_cb_intra,
        rec_cr_intra,
        mv_grid_intra,
        1,
        1,
        26,
        cfg_full,
    )
    assert mb_intra.mode == MBMode.P_INTRA
    assert len(mb_intra.intra_modes_y) == 1
    assert mb_intra.mv_list == [] and mb_intra.mvd_list == []
    assert np.all(mv_grid_intra[1, 1] == 0)


def test_fft_phase_corr_block_synthetic_shift_and_surface() -> None:
    """Kiểm tra tương quan pha 2D-FFT tìm đúng độ dịch nguyên và trả về bề mặt ``corr_surface`` đúng tâm."""
    rng = np.random.default_rng(2026)
    ref = rng.integers(0, 256, size=(80, 80), dtype=np.uint8)
    planes = np.zeros((4, 80, 80), dtype=np.uint8)
    planes[0] = ref

    # Dịch nguyên (+7, -5) -> MV half-pel (+14, -10).
    cur_blk = ref[24 - 5 : 40 - 5, 24 + 7 : 40 + 7]

    # Mặc định return_surface=False trả về tuple 4 phần tử.
    res4 = fft_phase_corr_block(
        cur_blk, planes, 24, 24, 16, 16, (0, 0), 0.5, use_halfpel=False
    )
    assert len(res4) == 4
    mv_x, mv_y, sad, pts = res4
    assert (mv_x, mv_y) == (14, -10)
    assert isinstance(mv_x, np.int16)
    assert isinstance(mv_y, np.int16)
    assert sad == 0
    assert pts < 33 * 33

    # return_surface=True trả về tuple 5 phần tử kèm bề mặt corr_surface đã fftshift về giữa.
    mv_x2, mv_y2, sad2, pts2, corr_surface = fft_phase_corr_block(
        cur_blk,
        planes,
        24,
        24,
        16,
        16,
        (0, 0),
        0.5,
        use_halfpel=False,
        return_surface=True,
    )
    assert (mv_x2, mv_y2) == (14, -10)
    assert sad2 == 0
    assert pts2 == pts
    expected_win = 16 + 2 * 16
    assert corr_surface.shape == (expected_win, expected_win)
    assert corr_surface.dtype == np.float64
    assert np.all(np.isfinite(corr_surface))

    # Đỉnh trên bề mặt đã fftshift nằm tại (center - dy, center - dx).
    cy = cx = expected_win // 2
    py, px = np.unravel_index(int(np.argmax(corr_surface)), corr_surface.shape)
    assert (py, px) == (cy - (-5), cx - 7)


def test_fft_phase_corr_block_halfpel_and_edge_cases() -> None:
    """Kiểm tra tương quan pha 2D-FFT với tinh chỉnh half-pel, vùng phẳng và kẹp biên trên-trái."""
    rng = np.random.default_rng(99)
    planes = np.zeros((4, 80, 80), dtype=np.uint8)
    base_ref = rng.integers(0, 256, size=(80, 80), dtype=np.uint8)
    planes[0] = base_ref
    planes[1] = ((base_ref.astype(np.int32) + np.roll(base_ref, -1, axis=1)) >> 1).astype(np.uint8)
    planes[2] = ((base_ref.astype(np.int32) + np.roll(base_ref, -1, axis=0)) >> 1).astype(np.uint8)
    planes[3] = (
        (
            base_ref.astype(np.int32)
            + np.roll(base_ref, -1, axis=1)
            + np.roll(base_ref, -1, axis=0)
            + np.roll(np.roll(base_ref, -1, axis=1), -1, axis=0)
            + 2
        )
        >> 2
    ).astype(np.uint8)

    # Dịch half-pel (+6.5, -4.5) -> pha 3 tại (dx=6, dy=-5), MV half-pel (+13, -9).
    cur_hp = planes[3, 24 - 5 : 40 - 5, 24 + 6 : 40 + 6]
    mv_x, mv_y, sad, pts = fft_phase_corr_block(
        cur_hp, planes, 24, 24, 16, 16, (0, 0), 0.5, use_halfpel=True
    )
    assert (mv_x, mv_y) == (13, -9)
    assert sad == 0
    assert pts < 33 * 33

    # Vùng phẳng không được phát sinh NaN hoặc chia cho 0 và phải ưu tiên MVP.
    flat_planes = np.full((4, 48, 48), 128, dtype=np.uint8)
    flat_blk = np.full((16, 16), 128, dtype=np.uint8)
    mv_xf, mv_yf, sad_f, _pts_f, surf_f = fft_phase_corr_block(
        flat_blk,
        flat_planes,
        16,
        16,
        16,
        8,
        (4, -2),
        1.0,
        use_halfpel=False,
        return_surface=True,
    )
    assert (mv_xf, mv_yf) == (4, -2)
    assert sad_f == 0
    assert np.all(np.isfinite(surf_f))

    # Kẹp biên góc trên-trái hoạt động an toàn.
    edge_blk = planes[0, 0:16, 0:16]
    mv_xe, mv_ye, sad_e, _pts_e, surf_e = fft_phase_corr_block(
        edge_blk,
        planes,
        0,
        0,
        16,
        12,
        (0, 0),
        0.5,
        use_halfpel=False,
        return_surface=True,
    )
    assert (mv_xe, mv_ye) == (0, 0)
    assert sad_e == 0
    assert np.all(np.isfinite(surf_e))


def test_rate_control_gop_budget_and_vbv_update() -> None:
    """Kiểm tra phân bổ ngân sách bit GOP, cập nhật mức đầy bộ đệm VBV và đặt lại trạng thái."""
    from hvc.rate_control import RateController
    from hvc.types import CodecConfig

    cfg = CodecConfig(gop_size=15, qp=26, rate_control="cbr", target_bitrate_kbps=400.0, fps=30.0)
    rc = RateController.from_config(cfg)

    expected_avg_bits = (400.0 * 1000.0) / 30.0
    expected_gop_bits = expected_avg_bits * 15
    assert np.isclose(rc.avg_frame_bits, expected_avg_bits)
    assert np.isclose(rc.gop_bit_budget, expected_gop_bits)

    # Ngân sách I-frame gấp 3.5 lần P-frame và tổng đúng bằng B_GOP.
    t_i = rc.get_target_bits("I")
    t_p = rc.get_target_bits("P")
    assert np.isclose(t_i / t_p, 3.5)
    assert np.isclose(t_i + 14 * t_p, expected_gop_bits)
    assert rc.get_qp("I") == 26
    assert rc.get_qp("P") == 26

    # Cập nhật sau I-frame bằng số byte thực tế -> kiểm tra VBV d_t và MAD_t.
    i_bytes = int(round(t_i / 8.0))
    rc.update_bytes(i_bytes, frame_type="I", mad=12.0)
    assert np.isclose(rc.vbv_fullness, i_bytes * 8.0 - expected_avg_bits)
    assert np.isclose(rc.last_mad, 12.0)
    assert np.isclose(rc.mad_ema, 12.0)
    assert rc.frames_coded == 1
    assert rc.gop_frames_coded == 1

    # Cập nhật sau P-frame -> VBV tích lũy tiếp và MAD_ema biến thiên mượt.
    p_bytes = int(round(t_p / 8.0))
    prev_vbv = rc.vbv_fullness
    rc.update_bytes(p_bytes, frame_type="P", mad=20.0)
    assert np.isclose(rc.vbv_fullness, prev_vbv + p_bytes * 8.0 - expected_avg_bits)
    assert np.isclose(rc.last_mad, 20.0)
    assert 12.0 < rc.mad_ema < 20.0
    assert rc.frames_coded == 2

    # Chuyển GOP qua reset_gop giữ nguyên VBV; reset toàn phần xóa sạch mọi trạng thái.
    rc.reset_gop()
    assert rc.gop_frames_coded == 0
    assert np.isclose(rc.gop_bits_remaining, expected_gop_bits)
    assert rc.frames_coded == 2

    rc.reset()
    assert rc.current_qp == 26
    assert rc.vbv_fullness == 0.0
    assert rc.frames_coded == 0
    assert rc.total_bits_used == 0.0


def test_rate_control_qp_delta_and_clamping() -> None:
    """Kiểm tra giới hạn bước nhảy ``delta_QP`` trong ``[-4, +4]`` và kẹp QP trong ``[6, 48]``."""
    from hvc.rate_control import RateController

    # QP khởi tạo luôn bị kẹp vào đoạn [6, 48].
    rc_low = RateController(initial_qp=2)
    assert rc_low.current_qp == 6
    rc_high = RateController(initial_qp=51)
    assert rc_high.current_qp == 48

    # Vượt ngân sách mạnh: delta_QP không vượt +4 và QP không vượt 48.
    rc_up = RateController(target_bitrate_kbps=300.0, fps=30.0, gop_size=15, initial_qp=20)
    prev_qp = rc_up.current_qp
    for _ in range(15):
        next_qp = rc_up.update(bits_used=rc_up.target_p_bits * 100.0, frame_type="P", mad=30.0)
        assert 0 <= next_qp - prev_qp <= 4
        assert 6 <= next_qp <= 48
        prev_qp = next_qp
    assert rc_up.current_qp == 48

    # Hụt ngân sách mạnh: delta_QP không dưới -4 và QP không xuống dưới 6.
    rc_dn = RateController(target_bitrate_kbps=300.0, fps=30.0, gop_size=15, initial_qp=40)
    prev_qp = rc_dn.current_qp
    for _ in range(15):
        next_qp = rc_dn.update(bits_used=rc_dn.target_p_bits * 0.01, frame_type="P", mad=2.0)
        assert -4 <= next_qp - prev_qp <= 0
        assert 6 <= next_qp <= 48
        prev_qp = next_qp
    assert rc_dn.current_qp == 6


def test_rate_control_qp_convergence_simulation() -> None:
    """Mô phỏng vòng kín R-Q để kiểm chứng khả năng hội tụ QP và bám bitrate mục tiêu."""
    from hvc.rate_control import RateController

    target_kbps = 400.0
    fps = 30.0
    gop_size = 15
    num_frames = 60
    eq_qp = 30.0

    # Hiệu chuẩn mô hình R-Q tổng hợp sao cho tại eq_qp với MAD=10,
    # 1 I-frame (3.5x) + 14 P-frame đạt đúng target_bitrate_kbps.
    avg_bits = (target_kbps * 1000.0) / fps
    p_base_bits = (avg_bits * gop_size) / (3.5 + (gop_size - 1))
    mad_const = 10.0

    def simulate_bits(qp: int, frame_type: str, mad: float) -> float:
        """Tính số bit mô phỏng theo hàm R-Q mũ cơ số 2.

        Args:
            qp: Tham số lượng tử hóa hiện tại.
            frame_type: Loại khung (``"I"`` hoặc ``"P"``).
            mad: Độ phức tạp dự đoán (MAD) của khung.

        Returns:
            Số bit mô phỏng sinh ra cho khung hình.
        """
        type_scale = 3.5 if frame_type == "I" else 1.0
        return p_base_bits * type_scale * (mad / mad_const) * (2.0 ** ((eq_qp - qp) / 6.0))

    # Hội tụ từ cả hai phía QP khởi tạo thấp (16) và cao (42).
    for start_qp in (16, 42):
        rc = RateController(
            target_bitrate_kbps=target_kbps,
            fps=fps,
            gop_size=gop_size,
            initial_qp=start_qp,
        )
        qp_history: list[int] = []
        for idx in range(num_frames):
            frame_type = "I" if idx % gop_size == 0 else "P"
            qp_used = rc.get_qp(frame_type)
            if qp_history:
                assert abs(qp_used - qp_history[-1]) <= 4
            assert 6 <= qp_used <= 48
            qp_history.append(qp_used)

            bits = simulate_bits(qp_used, frame_type, mad_const)
            rc.update(bits_used=bits, frame_type=frame_type, mad=mad_const)

        # Bitrate trung bình phải nằm gọn trong sai số +/-15%.
        bitrate_err = abs(rc.average_bitrate_kbps - target_kbps) / target_kbps
        assert bitrate_err <= 0.15, f"start_qp={start_qp}, err={bitrate_err:.3f}, avg={rc.average_bitrate_kbps:.1f}"

        # QP ở GOP cuối hội tụ sát điểm cân bằng eq_qp=30.
        tail_mean_qp = float(np.mean(qp_history[-15:]))
        assert abs(tail_mean_qp - eq_qp) <= 2.0, f"start_qp={start_qp}, tail_mean_qp={tail_mean_qp:.2f}"

    # Khi độ phức tạp MAD tăng gấp đôi giữa chừng, QP phải tăng lên mượt mà.
    rc_spike = RateController(
        target_bitrate_kbps=target_kbps,
        fps=fps,
        gop_size=gop_size,
        initial_qp=30,
    )
    for idx in range(45):
        frame_type = "I" if idx % gop_size == 0 else "P"
        mad = 10.0 if idx < 15 else 20.0
        qp_used = rc_spike.get_qp(frame_type)
        prev = qp_used
        bits = simulate_bits(qp_used, frame_type, mad)
        nxt = rc_spike.update(bits_used=bits, frame_type=frame_type, mad=mad)
        assert abs(nxt - prev) <= 4
        assert 6 <= nxt <= 48

    # Khi MAD tăng 2x, QP cân bằng tăng khoảng +6 (từ 30 -> ~36).
    assert rc_spike.current_qp >= 34
    assert abs(rc_spike.average_bitrate_kbps - target_kbps) / target_kbps <= 0.15


# =============================================================================
# Bộ lọc nội suy FIR 6-tap Half-pixel
# =============================================================================
from hvc.halfpel_fir import build_halfpel_planes


def test_fir_preserves_constant_image():
    """Kiểm tra bộ lọc FIR 6-tap giữ nguyên tuyệt đối ảnh hằng số ở cả 4 pha."""
    for v in (0, 37, 128, 255):
        ref = np.full((24, 40), v, dtype=np.uint8)
        planes = build_halfpel_planes(ref)
        assert planes.shape == (4, 24, 40) and planes.dtype == np.uint8
        assert np.all(planes == v)


def _sine(h, w, period, dr=0.0, dc=0.0):
    """Sinh sóng sin 2D có thể dịch pha lẻ pixel để kiểm chứng nội suy half-pel.

    Args:
        h: Chiều cao ảnh.
        w: Chiều rộng ảnh.
        period: Chu kỳ sóng (pixel).
        dr: Độ dịch pha theo hàng (pixel).
        dc: Độ dịch pha theo cột (pixel).

    Returns:
        Mảng float64 ``(h, w)`` chứa tín hiệu sóng sin quanh mức 128.
    """
    r, c = np.mgrid[0:h, 0:w].astype(np.float64)
    k = 2 * np.pi / period
    return 128 + 90 * np.sin(k * (c + dc) + 0.7 * k * (r + dr))


def test_fir_shifts_exactly_half_sample_on_2d_sine():
    """Kiểm tra FIR 6-tap dịch chính xác nửa mẫu trên tín hiệu sóng sin 2D ở cả 3 pha nội suy."""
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
    """Kiểm tra FIR 6-tap có sai số nhỏ hơn hẳn nội suy song tuyến trên sóng tần số cao."""
    h, w, period = 32, 60, 6
    ref = np.round(_sine(h, w, period)).astype(np.uint8)
    planes = build_halfpel_planes(ref)
    exp = _sine(h, w, period, dc=0.5)[:, 4:-4]
    fir_err = np.abs(planes[1].astype(np.float64)[:, 4:-4] - exp).mean()
    bil = (ref[:, 4:-4].astype(np.float64) + ref[:, 5:-3]) / 2
    bil_err = np.abs(bil - exp).mean()
    assert fir_err < 0.5 * bil_err


def test_fir_edge_clamping_no_out_of_bounds():
    """Kiểm tra cơ chế kẹp biên của bộ lọc FIR 6-tap không gây truy cập ngoài vùng nhớ."""
    rng = np.random.default_rng(0)
    ref = rng.integers(0, 256, size=(16, 16), dtype=np.uint8)
    planes = build_halfpel_planes(ref)
    # Cột cuối của pha ngang: các mẫu ngoài biên phải bằng mẫu biên -> nội suy giữa 2 giá trị biên
    assert planes.shape == (4, 16, 16)
    edge = np.full((4, 4), 200, dtype=np.uint8)
    assert np.all(build_halfpel_planes(edge) == 200)
