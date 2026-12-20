"""Macroblock mode decision and RDO for P-frames (Member 2)."""

from __future__ import annotations

import numpy as np

from hvc.motion_compensation import (
    compensate_chroma_block,
    compensate_luma_block,
    predict_mvp,
)
from hvc.motion_estimation import full_search_block
from hvc.types import (
    CHROMA_4X4_OFFSETS,
    MB_4X4_OFFSETS,
    CodecConfig,
    MBMode,
    MacroblockData,
)


def _split_4x4_blocks(
    residual: np.ndarray,
    offsets: tuple[tuple[int, int], ...],
) -> np.ndarray:
    """Split a 2D int16 residual block into (N, 4, 4) int16 blocks in scan order."""
    return np.stack(
        [residual[ro : ro + 4, co : co + 4] for ro, co in offsets],
        axis=0,
    ).astype(np.int16, copy=False)


def _merge_4x4_blocks(
    blocks: np.ndarray,
    height: int,
    width: int,
    offsets: tuple[tuple[int, int], ...],
) -> np.ndarray:
    """Reassemble (N, 4, 4) int16 residual blocks into a 2D int16 array."""
    out = np.zeros((height, width), dtype=np.int16)
    for idx, (ro, co) in enumerate(offsets):
        out[ro : ro + 4, co : co + 4] = blocks[idx]
    return out


def _compute_lambda_motion(qp: int) -> float:
    """Compute Lagrangian motion multiplier from QP (H.264-lite)."""
    lam_mode = 0.85 * (2.0 ** ((qp - 12) / 3.0))
    return float(np.sqrt(max(lam_mode, 0.0)))


def choose_p_macroblock_mode(
    cur_y: np.ndarray,
    cur_cb: np.ndarray,
    cur_cr: np.ndarray,
    ref_planes: np.ndarray,
    ref_cb: np.ndarray,
    ref_cr: np.ndarray,
    rec_y: np.ndarray,
    rec_cb: np.ndarray,
    rec_cr: np.ndarray,
    mv_grid: np.ndarray,
    mb_r: int,
    mb_c: int,
    qp: int,
    config: CodecConfig,
) -> MacroblockData:
    """MVP P-frame macroblock mode decision supporting P_16x16.

    Calls Member 1's ``forward_4x4_quant`` and ``inverse_4x4_dequant`` from
    ``hvc.transform_quant`` (lazy-imported so this module can be imported
    standalone before integration).
    """
    from hvc.transform_quant import forward_4x4_quant, inverse_4x4_dequant

    _ = rec_y, rec_cb, rec_cr  # Reserved for P_INTRA in Phase 2.

    r = mb_r * 16
    c = mb_c * 16
    r_c = mb_r * 8
    c_c = mb_c * 8

    cur_mb_y = cur_y[r : r + 16, c : c + 16]
    cur_mb_cb = cur_cb[r_c : r_c + 8, c_c : c_c + 8]
    cur_mb_cr = cur_cr[r_c : r_c + 8, c_c : c_c + 8]

    # 1. Causal Median MVP (sub_idx=0 for P_16x16)
    mvp_x, mvp_y = predict_mvp(mv_grid, mb_r, mb_c, sub_idx=0)
    lam_motion = _compute_lambda_motion(qp)

    # 2. Motion Estimation (MVP uses full_search_block)
    mv_x, mv_y, _sad, _pts = full_search_block(
        cur_mb_y,
        ref_planes,
        r,
        c,
        16,
        config.search_range,
        (mvp_x, mvp_y),
        lam_motion,
        use_halfpel=config.use_halfpel,
    )
    mv_tuple = (int(mv_x), int(mv_y))
    mvd_tuple = (int(mv_x) - int(mvp_x), int(mv_y) - int(mvp_y))

    # 3. Motion Compensation (Luma half-pel, Chroma 4:2:0 quarter-pel)
    pred_y = compensate_luma_block(ref_planes, r, c, 16, mv_x, mv_y)
    pred_cb = compensate_chroma_block(ref_cb, r_c, c_c, 8, mv_x, mv_y)
    pred_cr = compensate_chroma_block(ref_cr, r_c, c_c, 8, mv_x, mv_y)

    # 4. Residual in int16
    res_y = cur_mb_y.astype(np.int16) - pred_y.astype(np.int16)
    res_cb = cur_mb_cb.astype(np.int16) - pred_cb.astype(np.int16)
    res_cr = cur_mb_cr.astype(np.int16) - pred_cr.astype(np.int16)

    # 5. Split into 4x4 blocks (Z-scan) -> Forward DCT/Quant -> Inverse Dequant/IDCT
    res_y_blks = _split_4x4_blocks(res_y, MB_4X4_OFFSETS)
    res_cb_blks = _split_4x4_blocks(res_cb, CHROMA_4X4_OFFSETS)
    res_cr_blks = _split_4x4_blocks(res_cr, CHROMA_4X4_OFFSETS)

    q_y = np.asarray(forward_4x4_quant(res_y_blks, qp, False), dtype=np.int32)
    q_cb = np.asarray(forward_4x4_quant(res_cb_blks, qp, False), dtype=np.int32)
    q_cr = np.asarray(forward_4x4_quant(res_cr_blks, qp, False), dtype=np.int32)

    rec_res_y_blks = np.asarray(inverse_4x4_dequant(q_y, qp), dtype=np.int16)
    rec_res_cb_blks = np.asarray(inverse_4x4_dequant(q_cb, qp), dtype=np.int16)
    rec_res_cr_blks = np.asarray(inverse_4x4_dequant(q_cr, qp), dtype=np.int16)

    # 6. Local Reconstruction (Zero-Drift, pre-deblocking)
    rec_res_y = _merge_4x4_blocks(rec_res_y_blks, 16, 16, MB_4X4_OFFSETS)
    rec_res_cb = _merge_4x4_blocks(rec_res_cb_blks, 8, 8, CHROMA_4X4_OFFSETS)
    rec_res_cr = _merge_4x4_blocks(rec_res_cr_blks, 8, 8, CHROMA_4X4_OFFSETS)

    rec_mb_y = np.clip(pred_y.astype(np.int16) + rec_res_y, 0, 255).astype(np.uint8)
    rec_mb_cb = np.clip(pred_cb.astype(np.int16) + rec_res_cb, 0, 255).astype(np.uint8)
    rec_mb_cr = np.clip(pred_cr.astype(np.int16) + rec_res_cr, 0, 255).astype(np.uint8)

    return MacroblockData(
        mb_r=mb_r,
        mb_c=mb_c,
        mode=MBMode.P_16x16,
        intra_modes_y=[],
        intra_mode_c=0,
        mvd_list=[mvd_tuple],
        mv_list=[mv_tuple],
        q_y=q_y,
        q_cb=q_cb,
        q_cr=q_cr,
        rec_y=rec_mb_y,
        rec_cb=rec_mb_cb,
        rec_cr=rec_mb_cr,
        pred_y=pred_y,
    )
