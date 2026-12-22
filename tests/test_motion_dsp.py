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


def test_choose_p_macroblock_mode_p16x16_mock(monkeypatch) -> None:
    import types
    import sys

    from hvc.mode_decision import choose_p_macroblock_mode
    from hvc.types import CodecConfig, MBMode, MacroblockData, ZIGZAG_4X4

    inv_zigzag = np.argsort(ZIGZAG_4X4)
    calls: list[tuple[str, tuple[int, ...], np.dtype, int, bool | None]] = []

    def mock_forward_4x4_quant(
        res_blocks: np.ndarray, qp: int, is_intra: bool
    ) -> np.ndarray:
        assert res_blocks.dtype == np.int16
        assert res_blocks.ndim == 3 and res_blocks.shape[1:] == (4, 4)
        assert is_intra is False
        calls.append(("fwd", res_blocks.shape, res_blocks.dtype, qp, is_intra))
        flat = res_blocks.reshape(res_blocks.shape[0], 16)
        return flat[:, ZIGZAG_4X4].astype(np.int32)

    def mock_inverse_4x4_dequant(q_zigzag: np.ndarray, qp: int) -> np.ndarray:
        assert q_zigzag.dtype == np.int32
        assert q_zigzag.ndim == 2 and q_zigzag.shape[1] == 16
        calls.append(("inv", q_zigzag.shape, q_zigzag.dtype, qp, None))
        unzigzag = q_zigzag[:, inv_zigzag]
        return unzigzag.reshape(q_zigzag.shape[0], 4, 4).astype(np.int16)

    fake_tq = types.ModuleType("hvc.transform_quant")
    fake_tq.forward_4x4_quant = mock_forward_4x4_quant  # type: ignore[attr-defined]
    fake_tq.inverse_4x4_dequant = mock_inverse_4x4_dequant  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "hvc.transform_quant", fake_tq)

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

    cfg = CodecConfig(search_range=8, use_halfpel=False, qp=26)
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

    # Confirm both forward and inverse were invoked for Y (16 blocks), Cb (4), Cr (4)
    assert [c[0:2] for c in calls] == [
        ("fwd", (16, 4, 4)),
        ("fwd", (4, 4, 4)),
        ("fwd", (4, 4, 4)),
        ("inv", (16, 16)),
        ("inv", (4, 16)),
        ("inv", (4, 16)),
    ]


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
