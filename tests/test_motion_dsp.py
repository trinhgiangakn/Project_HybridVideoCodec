"""Unit tests for Motion Compensation and Motion Estimation (Member 2)."""

from __future__ import annotations

import numpy as np

from hvc.motion_compensation import (
    compensate_chroma_block,
    compensate_luma_block,
    predict_mvp,
)
from hvc.motion_estimation import compute_me_cost, full_search_block, se_bits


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
