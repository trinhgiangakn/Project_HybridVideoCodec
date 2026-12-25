"""Unit tests for Motion Compensation and Motion Estimation (Member 2)."""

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
    mv_grid = np.zeros((2, 2, 4, 2), dtype=np.int16)
    # Top-left sub-block has no neighbors -> (0, 0)
    assert predict_mvp(mv_grid, 0, 0, 0) == (np.int16(0), np.int16(0))

    # Only Left neighbor A available
    mv_grid[0, 0, 0] = [6, -4]
    assert predict_mvp(mv_grid, 0, 0, 1) == (np.int16(6), np.int16(-4))

    # Median of A, B, C for MB(1,0) sub_idx=1: A=(1,0)[0], B=(0,0)[3], C=(0,1)[2]
    mv_grid[1, 0, 0] = [4, 4]   # A
    mv_grid[0, 0, 3] = [2, 8]   # B
    mv_grid[0, 1, 2] = [10, 0]  # C
    assert predict_mvp(mv_grid, 1, 0, 1) == (np.int16(4), np.int16(4))


def test_compensate_luma_block_phases_and_clamping() -> None:
    planes = np.zeros((4, 32, 32), dtype=np.uint8)
    for p in range(4):
        planes[p] = (np.arange(32 * 32, dtype=np.int32).reshape(32, 32) + p) % 256

    # Integer MV (2, -2) -> dx=1, dy=-1, phase=0
    b0 = compensate_luma_block(planes, 8, 8, 16, 2, -2)
    assert b0.shape == (16, 16)
    assert b0.dtype == np.uint8
    assert np.array_equal(b0, planes[0, 7:23, 9:25])

    # Negative half-pel MV (-1, -3) -> dx=-1, dy=-2, phase=3
    b3 = compensate_luma_block(planes, 8, 8, 8, np.int16(-1), np.int16(-3))
    assert b3.shape == (8, 8)
    assert np.array_equal(b3, planes[3, 6:14, 7:15])

    # Out-of-bounds clamping at top-left corner
    bc = compensate_luma_block(planes, 0, 0, 8, -4, -4)
    assert bc.shape == (8, 8)
    assert bc[0, 0] == planes[0, 0, 0]


def test_compensate_chroma_block_quarter_pel() -> None:
    ref_c = np.arange(16 * 16, dtype=np.uint8).reshape(16, 16)

    # Luma MV (4, -4) -> Chroma integer shift (1, -1)
    b0 = compensate_chroma_block(ref_c, 4, 4, 8, 4, -4)
    assert b0.shape == (8, 8)
    assert b0.dtype == np.uint8
    assert np.array_equal(b0, ref_c[3:11, 5:13])

    # Luma MV (2, 2) -> Chroma half-pel (0.5, 0.5) bilinear average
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

    # Quarter-pel negative + clamping
    bc = compensate_chroma_block(ref_c, 0, 0, 4, np.int16(-1), np.int16(-3))
    assert bc.shape == (4, 4)
    assert bc.dtype == np.uint8


def test_full_search_block_synthetic_shift() -> None:
    assert se_bits(0) == 1
    assert se_bits(1) == 3
    assert se_bits(-1) == 3
    assert compute_me_cost(10, 2, 0, 2, 0, 0.5) == 11.0

    rng = np.random.default_rng(42)
    ref = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    planes = np.zeros((4, 64, 64), dtype=np.uint8)
    planes[0] = ref

    # Synthetic shift (+7, -5) integer pixels -> half-pel MV (+14, -10)
    cur_blk = ref[16 - 5 : 32 - 5, 16 + 7 : 32 + 7]
    mv_x, mv_y, sad, search_pts = full_search_block(
        cur_blk, planes, 16, 16, 16, 16, (0, 0), 0.5
    )
    assert (mv_x, mv_y) == (14, -10)
    assert isinstance(mv_x, np.int16)
    assert isinstance(mv_y, np.int16)
    assert sad == 0
    assert search_pts == 33 * 33

    # Flat region prefers MVP
    flat_planes = np.zeros((4, 32, 32), dtype=np.uint8)
    flat_blk = np.zeros((16, 16), dtype=np.uint8)
    mvx2, mvy2, sad2, pts2 = full_search_block(
        flat_blk, flat_planes, 8, 8, 16, 4, (4, -2), 1.0
    )
    assert (mvx2, mvy2) == (4, -2)
    assert sad2 == 0
    assert pts2 == 9 * 9


def test_full_search_block_halfpel_refinement() -> None:
    rng = np.random.default_rng(123)
    planes = np.zeros((4, 64, 64), dtype=np.uint8)
    base_ref = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    planes[0] = base_ref
    # Build slightly shifted/averaged half-pel planes so integer search lands near (14, -10)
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

    # Target matches half-pel MV (15, -9): phase 3 (0.5, 0.5), integer shift (dx=7, dy=-5)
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
    # Flat region with MVP=(0, 0): 1 (init) + 8 (LDSP) + 4 (SDSP) = 13 pts; +8 with half-pel = 21 pts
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

    # Flat region with MVP != (0, 0): prefers MVP with 2 (init: origin + MVP) + 8 + 4 = 14 pts
    mvx_m, mvy_m, sad_m, pts_m = diamond_search_block(
        flat_blk, flat_planes, 16, 16, 16, 16, 10, -8, 1.0, False
    )
    assert (mvx_m, mvy_m) == (10, -8)
    assert sad_m == 0
    assert pts_m == 14


def test_diamond_search_block_smooth_shift_and_halfpel() -> None:
    # Smooth unimodal surface so Diamond Search converges cleanly to the true minimum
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

    # Integer shift (+5, -4) -> half-pel MV (+10, -8)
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

    # Half-pel shift (+5.5, -3.5) -> half-pel MV (+11, -7), phase 3 at (dx=5, dy=-4)
    cur_hp = planes[3, 24 - 4 : 40 - 4, 24 + 5 : 40 + 5]
    mvx_hp, mvy_hp, sad_hp, pts_hp = diamond_search_block(
        cur_hp, planes, 24, 24, 16, 16, 8, -6, 0.5, True
    )
    assert (mvx_hp, mvy_hp) == (11, -7)
    assert sad_hp == 0
    assert pts_hp < (33 * 33 + 8) / 10

    # Verify it is a real Numba @njit dispatcher
    assert hasattr(diamond_search_block, "py_func")


def _install_mock_spatial_modules(monkeypatch, *, intra_const: int = 0):
    """Install lightweight mock hvc.transform_quant and hvc.intra modules."""
    import sys
    import types

    from hvc.types import ZIGZAG_4X4

    inv_zigzag = np.argsort(ZIGZAG_4X4)
    calls: list[tuple[str, tuple[int, ...], np.dtype, int, bool | None]] = []

    def mock_forward_4x4_quant(
        res_blocks: np.ndarray, qp: int, is_intra: bool
    ) -> np.ndarray:
        assert res_blocks.dtype == np.int16
        assert res_blocks.ndim == 3 and res_blocks.shape[1:] == (4, 4)
        assert isinstance(is_intra, bool)
        calls.append(("fwd", res_blocks.shape, res_blocks.dtype, qp, is_intra))
        flat = res_blocks.reshape(res_blocks.shape[0], 16)
        return flat[:, ZIGZAG_4X4].astype(np.int32)

    def mock_inverse_4x4_dequant(q_zigzag: np.ndarray, qp: int) -> np.ndarray:
        assert q_zigzag.dtype == np.int32
        assert q_zigzag.ndim == 2 and q_zigzag.shape[1] == 16
        calls.append(("inv", q_zigzag.shape, q_zigzag.dtype, qp, None))
        unzigzag = q_zigzag[:, inv_zigzag]
        return unzigzag.reshape(q_zigzag.shape[0], 4, 4).astype(np.int16)

    def mock_predict_intra_block(
        rec_plane: np.ndarray, r: int, c: int, size: int, mode: int
    ) -> np.ndarray:
        if mode == 0 and r > 0:  # Vertical
            return np.repeat(rec_plane[r - 1 : r, c : c + size], size, axis=0).astype(
                np.uint8
            )
        if mode == 1 and c > 0:  # Horizontal
            return np.repeat(rec_plane[r : r + size, c - 1 : c], size, axis=1).astype(
                np.uint8
            )
        if mode == 2:  # DC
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
    from hvc.mode_decision import detect_scene_change

    rng = np.random.default_rng(101)
    frame_a = rng.integers(0, 80, size=(64, 64), dtype=np.uint8)

    # Identical frame -> False
    assert detect_scene_change(frame_a, frame_a) is False

    # Small brightness shift (MAD < 28) -> False
    frame_small = np.clip(frame_a.astype(np.int16) + 5, 0, 255).astype(np.uint8)
    assert detect_scene_change(frame_small, frame_a) is False

    # High MAD (>= 28) but identical histogram (shuffled pixels -> corr == 1.0) -> False
    frame_shuffled = frame_a.ravel().copy()
    rng.shuffle(frame_shuffled)
    frame_shuffled = frame_shuffled.reshape(frame_a.shape)
    assert np.mean(np.abs(frame_shuffled.astype(np.int16) - frame_a.astype(np.int16))) >= 20.0
    # Construct guaranteed MAD >= 28 with exact same histogram using two distinct halves
    stripes_a = np.zeros((64, 64), dtype=np.uint8)
    stripes_a[:, :32] = 20
    stripes_a[:, 32:] = 220
    stripes_b = np.fliplr(stripes_a)
    assert np.mean(np.abs(stripes_a.astype(np.int16) - stripes_b.astype(np.int16))) == 200.0
    assert detect_scene_change(stripes_b, stripes_a) is False

    # True scene cut: bright texture with completely different histogram (MAD >= 28 and corr < 0.65)
    frame_cut = rng.integers(180, 256, size=(64, 64), dtype=np.uint8)
    assert detect_scene_change(frame_cut, frame_a) is True

    # Flat black to flat white scene cut -> True
    black = np.zeros((32, 32), dtype=np.uint8)
    white = np.full((32, 32), 255, dtype=np.uint8)
    assert detect_scene_change(white, black) is True


def test_choose_p_macroblock_mode_p16x16_mock(monkeypatch) -> None:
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
    # Put shifted block with tiny noise at MB (1, 1) -> (r=16, c=16)
    cur_y[16:32, 16:32] = np.clip(
        ref_y[16 - 2 : 32 - 2, 16 + 3 : 32 + 3].astype(np.int16) + 2, 0, 255
    ).astype(np.uint8)
    cur_cb[8:16, 8:16] = rng.integers(0, 256, size=(8, 8), dtype=np.uint8)
    cur_cr[8:16, 8:16] = rng.integers(0, 256, size=(8, 8), dtype=np.uint8)

    rec_y = np.zeros_like(cur_y)
    rec_cb = np.zeros_like(cur_cb)
    rec_cr = np.zeros_like(cur_cr)

    mv_grid = np.zeros((h // 16, w // 16, 4, 2), dtype=np.int16)
    # Left neighbor A for MB (1, 1) sub_idx=0 is MB (1, 0) sub_idx=1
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
    # MVP from A=(2,-2), B=(0,0), C=(0,0) -> median is (0, 0)
    assert mb.mvd_list[0] == (6, -4)

    # All 4 mv_grid slots filled uniformly with winning MV for Median MVP
    assert np.all(mv_grid[1, 1, :, 0] == 6)
    assert np.all(mv_grid[1, 1, :, 1] == -4)

    assert mb.q_y.shape == (16, 16) and mb.q_y.dtype == np.int32
    assert mb.q_cb.shape == (4, 16) and mb.q_cb.dtype == np.int32
    assert mb.q_cr.shape == (4, 16) and mb.q_cr.dtype == np.int32
    assert mb.rec_y.shape == (16, 16) and mb.rec_y.dtype == np.uint8
    assert mb.rec_cb.shape == (8, 8) and mb.rec_cb.dtype == np.uint8
    assert mb.rec_cr.shape == (8, 8) and mb.rec_cr.dtype == np.uint8
    assert mb.pred_y.shape == (16, 16) and mb.pred_y.dtype == np.uint8

    # With lossless mock transform/quant, local reconstruction matches current MB exactly
    assert np.array_equal(mb.rec_y, cur_y[16:32, 16:32])
    assert np.array_equal(mb.rec_cb, cur_cb[8:16, 8:16])
    assert np.array_equal(mb.rec_cr, cur_cr[8:16, 8:16])


def test_choose_p_macroblock_mode_all_rdo_candidates(monkeypatch) -> None:
    from hvc.mode_decision import (
        _compute_lambda_mode,
        _estimate_rle_block_bits,
        _ue_bits,
        choose_p_macroblock_mode,
    )
    from hvc.types import CodecConfig, MBMode, SUB_8X8_OFFSETS

    # Verify Lagrangian lambda(QP) formula and bit estimators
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

    # 1. P_SKIP: current MB matches MVP=(4, -2) exactly (zero residual)
    mv_grid_skip = np.zeros((h // 16, w // 16, 4, 2), dtype=np.int16)
    mv_grid_skip[1, 0, 1] = [4, -2]  # A
    mv_grid_skip[0, 1, 2] = [4, -2]  # B
    mv_grid_skip[0, 2, 2] = [4, -2]  # C
    cur_y_skip = ref_y.copy()
    cur_cb_skip = ref_cb.copy()
    cur_cr_skip = ref_cr.copy()
    # MVP=(4, -2) -> luma (dx=2, dy=-1), chroma (dx=1, dy=-0.5)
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

    # 2. P_8x8: four quadrants copied from distinct large shifts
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

    # With enable_subblock_8x8=False, P_8x8 must not be selected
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

    # 3. P_INTRA: unrelated random reference, exact match to causal top row (Vertical mode 0)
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
    rng = np.random.default_rng(2026)
    ref = rng.integers(0, 256, size=(80, 80), dtype=np.uint8)
    planes = np.zeros((4, 80, 80), dtype=np.uint8)
    planes[0] = ref

    # Synthetic integer shift (+7, -5) -> half-pel MV (+14, -10)
    cur_blk = ref[24 - 5 : 40 - 5, 24 + 7 : 40 + 7]

    # Default return_surface=False -> 4-tuple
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

    # return_surface=True -> 5-tuple with fftshift-centered corr_surface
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

    # Peak on fftshift-centered surface sits at (center - dy, center - dx)
    cy = cx = expected_win // 2
    py, px = np.unravel_index(int(np.argmax(corr_surface)), corr_surface.shape)
    assert (py, px) == (cy - (-5), cx - 7)


def test_fft_phase_corr_block_halfpel_and_edge_cases() -> None:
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

    # Half-pel shift (+6.5, -4.5) -> phase 3 at (dx=6, dy=-5), half-pel MV (+13, -9)
    cur_hp = planes[3, 24 - 5 : 40 - 5, 24 + 6 : 40 + 6]
    mv_x, mv_y, sad, pts = fft_phase_corr_block(
        cur_hp, planes, 24, 24, 16, 16, (0, 0), 0.5, use_halfpel=True
    )
    assert (mv_x, mv_y) == (13, -9)
    assert sad == 0
    assert pts < 33 * 33

    # Flat region: no NaN / division-by-zero, prefers MVP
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

    # Top-left boundary clamping works cleanly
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
    from hvc.rate_control import RateController
    from hvc.types import CodecConfig

    cfg = CodecConfig(gop_size=15, qp=26, rate_control="cbr", target_bitrate_kbps=400.0, fps=30.0)
    rc = RateController.from_config(cfg)

    expected_avg_bits = (400.0 * 1000.0) / 30.0
    expected_gop_bits = expected_avg_bits * 15
    assert np.isclose(rc.avg_frame_bits, expected_avg_bits)
    assert np.isclose(rc.gop_bit_budget, expected_gop_bits)

    # I-frame budget is 3.5x P-frame budget and sums exactly to B_GOP
    t_i = rc.get_target_bits("I")
    t_p = rc.get_target_bits("P")
    assert np.isclose(t_i / t_p, 3.5)
    assert np.isclose(t_i + 14 * t_p, expected_gop_bits)
    assert rc.get_qp("I") == 26
    assert rc.get_qp("P") == 26

    # Update after an I-frame using exact bytes -> verify VBV d_t and MAD_t tracking
    i_bytes = int(round(t_i / 8.0))
    rc.update_bytes(i_bytes, frame_type="I", mad=12.0)
    assert np.isclose(rc.vbv_fullness, i_bytes * 8.0 - expected_avg_bits)
    assert np.isclose(rc.last_mad, 12.0)
    assert np.isclose(rc.mad_ema, 12.0)
    assert rc.frames_coded == 1
    assert rc.gop_frames_coded == 1

    # Update after a P-frame -> VBV accumulates and MAD_ema updates smoothly
    p_bytes = int(round(t_p / 8.0))
    prev_vbv = rc.vbv_fullness
    rc.update_bytes(p_bytes, frame_type="P", mad=20.0)
    assert np.isclose(rc.vbv_fullness, prev_vbv + p_bytes * 8.0 - expected_avg_bits)
    assert np.isclose(rc.last_mad, 20.0)
    assert 12.0 < rc.mad_ema < 20.0
    assert rc.frames_coded == 2

    # GOP rollover via reset_gop keeps VBV intact; full reset clears everything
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
    from hvc.rate_control import RateController

    # Initial QP clamped into [6, 48]
    rc_low = RateController(initial_qp=2)
    assert rc_low.current_qp == 6
    rc_high = RateController(initial_qp=51)
    assert rc_high.current_qp == 48

    # Massive overshoot: delta_QP never exceeds +4, QP never exceeds 48
    rc_up = RateController(target_bitrate_kbps=300.0, fps=30.0, gop_size=15, initial_qp=20)
    prev_qp = rc_up.current_qp
    for _ in range(15):
        next_qp = rc_up.update(bits_used=rc_up.target_p_bits * 100.0, frame_type="P", mad=30.0)
        assert 0 <= next_qp - prev_qp <= 4
        assert 6 <= next_qp <= 48
        prev_qp = next_qp
    assert rc_up.current_qp == 48

    # Massive undershoot: delta_QP never drops below -4, QP never drops below 6
    rc_dn = RateController(target_bitrate_kbps=300.0, fps=30.0, gop_size=15, initial_qp=40)
    prev_qp = rc_dn.current_qp
    for _ in range(15):
        next_qp = rc_dn.update(bits_used=rc_dn.target_p_bits * 0.01, frame_type="P", mad=2.0)
        assert -4 <= next_qp - prev_qp <= 0
        assert 6 <= next_qp <= 48
        prev_qp = next_qp
    assert rc_dn.current_qp == 6


def test_rate_control_qp_convergence_simulation() -> None:
    from hvc.rate_control import RateController

    target_kbps = 400.0
    fps = 30.0
    gop_size = 15
    num_frames = 60
    eq_qp = 30.0

    # Calibrate synthetic R-Q plant so that at eq_qp with constant MAD=10,
    # 1 I-frame (3.5x) + 14 P-frames hit target_bitrate_kbps exactly.
    avg_bits = (target_kbps * 1000.0) / fps
    p_base_bits = (avg_bits * gop_size) / (3.5 + (gop_size - 1))
    mad_const = 10.0

    def simulate_bits(qp: int, frame_type: str, mad: float) -> float:
        type_scale = 3.5 if frame_type == "I" else 1.0
        return p_base_bits * type_scale * (mad / mad_const) * (2.0 ** ((eq_qp - qp) / 6.0))

    # Converge from both too-low (16) and too-high (42) starting QP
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

        # Average bitrate stays well within +/-15% gate
        bitrate_err = abs(rc.average_bitrate_kbps - target_kbps) / target_kbps
        assert bitrate_err <= 0.15, f"start_qp={start_qp}, err={bitrate_err:.3f}, avg={rc.average_bitrate_kbps:.1f}"

        # Final GOP QP converges tightly around equilibrium eq_qp=30
        tail_mean_qp = float(np.mean(qp_history[-15:]))
        assert abs(tail_mean_qp - eq_qp) <= 2.0, f"start_qp={start_qp}, tail_mean_qp={tail_mean_qp:.2f}"

    # Complexity spike (MAD doubles mid-stream): QP moves upward smoothly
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

    # At 2x MAD, equilibrium QP rises by ~6 (from 30 -> ~36)
    assert rc_spike.current_qp >= 34
    assert abs(rc_spike.average_bitrate_kbps - target_kbps) / target_kbps <= 0.15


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
