"""Macroblock mode decision, scene-change detection, and Lagrangian RDO (Member 2)."""

from __future__ import annotations

from typing import Callable

import numpy as np

from hvc.motion_compensation import (
    compensate_chroma_block,
    compensate_luma_block,
    predict_mvp,
)
from hvc.motion_estimation import (
    diamond_search_block,
    fft_phase_corr_block,
    full_search_block,
    se_bits,
)
from hvc.types import (
    CHROMA_4X4_OFFSETS,
    MB_4X4_OFFSETS,
    SUB_8X8_OFFSETS,
    CodecConfig,
    MBMode,
    MacroblockData,
)

# Scene-change detection thresholds (H.264-lite adaptive I-frame insertion)
SCENE_CHANGE_MAD_THRESHOLD: float = 28.0
SCENE_CHANGE_HIST_CORR_THRESHOLD: float = 0.65

# P_SKIP fallback SAD threshold when residual DCT coeffs are not strictly all zero
SKIP_SAD_THRESHOLD: int = 256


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


def _compute_lambda_mode(qp: int) -> float:
    """Compute Lagrangian mode decision multiplier: lambda = 0.85 * 2^((QP-12)/3)."""
    return float(0.85 * (2.0 ** ((qp - 12) / 3.0)))


def _compute_lambda_motion(qp: int) -> float:
    """Compute Lagrangian motion multiplier from QP: sqrt(lambda_mode)."""
    return float(np.sqrt(max(_compute_lambda_mode(qp), 0.0)))


def _ue_bits(val: int) -> int:
    """Return the exact Exp-Golomb ue(v) bit length for a non-negative integer."""
    n = val + 1
    return 2 * (n.bit_length() - 1) + 1


def _estimate_rle_block_bits(q_block: np.ndarray) -> int:
    """Estimate bitstream length for one 16-element zigzagged 4x4 block (CBF + RLE + EOB)."""
    nz_indices = np.flatnonzero(q_block)
    if nz_indices.size == 0:
        return 1  # CBF = 0

    bits = 1  # CBF = 1
    prev_idx = -1
    for idx in nz_indices:
        run = int(idx) - prev_idx - 1
        level = int(q_block[idx])
        bits += _ue_bits(run) + se_bits(level)
        prev_idx = int(idx)
    bits += 1  # EOB marker estimate
    return bits


def _estimate_coeffs_bits(
    q_y: np.ndarray,
    q_cb: np.ndarray,
    q_cr: np.ndarray,
) -> int:
    """Estimate total Exp-Golomb + RLE bit cost for Y (16), Cb (4), and Cr (4) 4x4 blocks."""
    total = 0
    for i in range(q_y.shape[0]):
        total += _estimate_rle_block_bits(q_y[i])
    for i in range(q_cb.shape[0]):
        total += _estimate_rle_block_bits(q_cb[i])
    for i in range(q_cr.shape[0]):
        total += _estimate_rle_block_bits(q_cr[i])
    return total


def _compute_sse(orig: np.ndarray, rec: np.ndarray) -> float:
    """Compute Sum of Squared Errors (SSE) between two uint8 blocks."""
    diff = orig.astype(np.int32) - rec.astype(np.int32)
    return float(np.sum(diff * diff))


def _evaluate_rdo_cost(
    cur_y: np.ndarray,
    cur_cb: np.ndarray,
    cur_cr: np.ndarray,
    rec_y: np.ndarray,
    rec_cb: np.ndarray,
    rec_cr: np.ndarray,
    est_bits: int,
    lam_mode: float,
) -> float:
    """Evaluate Lagrangian RDO cost J = D + lambda(QP) * R where D = SSE."""
    sse = (
        _compute_sse(cur_y, rec_y)
        + _compute_sse(cur_cb, rec_cb)
        + _compute_sse(cur_cr, rec_cr)
    )
    return sse + lam_mode * float(est_bits)


def _run_me(
    cur_blk: np.ndarray,
    ref_planes: np.ndarray,
    r: int,
    c: int,
    size: int,
    mvp_x: int,
    mvp_y: int,
    lam_motion: float,
    config: CodecConfig,
) -> tuple[int, int, int]:
    """Dispatch motion estimation according to config.me_algo."""
    if config.me_algo == "full":
        mv_x, mv_y, sad, _pts = full_search_block(
            cur_blk,
            ref_planes,
            r,
            c,
            size,
            config.search_range,
            (mvp_x, mvp_y),
            lam_motion,
            use_halfpel=config.use_halfpel,
        )
        return int(mv_x), int(mv_y), sad
    if config.me_algo == "diamond":
        mv_x, mv_y, sad, _pts = diamond_search_block(
            cur_blk,
            ref_planes,
            r,
            c,
            size,
            config.search_range,
            mvp_x,
            mvp_y,
            lam_motion,
            use_halfpel=config.use_halfpel,
        )
        return mv_x, mv_y, sad
    if config.me_algo == "fft":
        mv_x, mv_y, sad, _pts = fft_phase_corr_block(
            cur_blk,
            ref_planes,
            r,
            c,
            size,
            config.search_range,
            (mvp_x, mvp_y),
            lam_motion,
            use_halfpel=config.use_halfpel,
        )
        return int(mv_x), int(mv_y), sad
    raise ValueError(f"Unsupported me_algo: {config.me_algo!r}")


def _transform_and_reconstruct(
    cur_mb_y: np.ndarray,
    cur_mb_cb: np.ndarray,
    cur_mb_cr: np.ndarray,
    pred_y: np.ndarray,
    pred_cb: np.ndarray,
    pred_cr: np.ndarray,
    qp: int,
    is_intra: bool,
    forward_4x4_quant: Callable[[np.ndarray, int, bool], np.ndarray],
    inverse_4x4_dequant: Callable[[np.ndarray, int], np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run forward/inverse 4x4 DCT+quant and return quantized coeffs and local reconstruction."""
    res_y = cur_mb_y.astype(np.int16) - pred_y.astype(np.int16)
    res_cb = cur_mb_cb.astype(np.int16) - pred_cb.astype(np.int16)
    res_cr = cur_mb_cr.astype(np.int16) - pred_cr.astype(np.int16)

    res_y_blks = _split_4x4_blocks(res_y, MB_4X4_OFFSETS)
    res_cb_blks = _split_4x4_blocks(res_cb, CHROMA_4X4_OFFSETS)
    res_cr_blks = _split_4x4_blocks(res_cr, CHROMA_4X4_OFFSETS)

    q_y = np.asarray(forward_4x4_quant(res_y_blks, qp, is_intra), dtype=np.int32)
    q_cb = np.asarray(forward_4x4_quant(res_cb_blks, qp, is_intra), dtype=np.int32)
    q_cr = np.asarray(forward_4x4_quant(res_cr_blks, qp, is_intra), dtype=np.int32)

    rec_res_y_blks = np.asarray(inverse_4x4_dequant(q_y, qp), dtype=np.int16)
    rec_res_cb_blks = np.asarray(inverse_4x4_dequant(q_cb, qp), dtype=np.int16)
    rec_res_cr_blks = np.asarray(inverse_4x4_dequant(q_cr, qp), dtype=np.int16)

    rec_res_y = _merge_4x4_blocks(rec_res_y_blks, 16, 16, MB_4X4_OFFSETS)
    rec_res_cb = _merge_4x4_blocks(rec_res_cb_blks, 8, 8, CHROMA_4X4_OFFSETS)
    rec_res_cr = _merge_4x4_blocks(rec_res_cr_blks, 8, 8, CHROMA_4X4_OFFSETS)

    rec_mb_y = np.clip(pred_y.astype(np.int16) + rec_res_y, 0, 255).astype(np.uint8)
    rec_mb_cb = np.clip(pred_cb.astype(np.int16) + rec_res_cb, 0, 255).astype(np.uint8)
    rec_mb_cr = np.clip(pred_cr.astype(np.int16) + rec_res_cr, 0, 255).astype(np.uint8)

    return q_y, q_cb, q_cr, rec_mb_y, rec_mb_cb, rec_mb_cr


def _select_shared_chroma_intra(
    cur_cb: np.ndarray,
    cur_cr: np.ndarray,
    rec_cb: np.ndarray,
    rec_cr: np.ndarray,
    r_c: int,
    c_c: int,
    predict_intra_block: Callable[[np.ndarray, int, int, int, int], np.ndarray],
) -> tuple[int, np.ndarray, np.ndarray]:
    """Choose a single Intra mode (0..3) shared between Cb and Cr minimizing combined SAD."""
    best_mode = 0
    best_sad = 1 << 30
    best_pred_cb = np.full((8, 8), 128, dtype=np.uint8)
    best_pred_cr = np.full((8, 8), 128, dtype=np.uint8)

    cur_cb_i16 = cur_cb.astype(np.int16)
    cur_cr_i16 = cur_cr.astype(np.int16)
    for mode in range(4):
        p_cb = np.asarray(predict_intra_block(rec_cb, r_c, c_c, 8, mode), dtype=np.uint8)
        p_cr = np.asarray(predict_intra_block(rec_cr, r_c, c_c, 8, mode), dtype=np.uint8)
        sad = int(
            np.sum(np.abs(cur_cb_i16 - p_cb.astype(np.int16)))
            + np.sum(np.abs(cur_cr_i16 - p_cr.astype(np.int16)))
        )
        if sad < best_sad:
            best_sad = sad
            best_mode = mode
            best_pred_cb = p_cb
            best_pred_cr = p_cr
    return best_mode, best_pred_cb, best_pred_cr


def detect_scene_change(cur_y: np.ndarray, prev_y: np.ndarray) -> bool:
    """Detect a hard scene cut between two Luma frames for adaptive I-frame insertion.

    Combines:
        - Mean Absolute Difference: ``MAD(cur_y, prev_y) >= 28.0``
        - Luma histogram Pearson correlation: ``corr(hist(cur_y), hist(prev_y)) < 0.65``

    Args:
        cur_y: Current frame Luma plane of shape (H, W), dtype uint8.
        prev_y: Previous frame Luma plane of shape (H, W), dtype uint8.

    Returns:
        True if both thresholds indicate a scene change, False otherwise.
    """
    if cur_y.shape != prev_y.shape:
        return True

    mad = float(np.mean(np.abs(cur_y.astype(np.int16) - prev_y.astype(np.int16))))
    if mad < SCENE_CHANGE_MAD_THRESHOLD:
        return False

    hist_cur = np.bincount(cur_y.ravel(), minlength=256).astype(np.float64)
    hist_prev = np.bincount(prev_y.ravel(), minlength=256).astype(np.float64)

    hc = hist_cur - np.mean(hist_cur)
    hp = hist_prev - np.mean(hist_prev)
    denom = float(np.sqrt(np.sum(hc * hc) * np.sum(hp * hp)))
    corr = float(np.sum(hc * hp) / denom) if denom > 1e-12 else 1.0

    return corr < SCENE_CHANGE_HIST_CORR_THRESHOLD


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
    """Select the optimal P-frame macroblock mode via full Lagrangian RDO.

    Evaluates ``J = D + lambda(QP) * R`` with ``lambda(QP) = 0.85 * 2^((QP - 12) / 3)``,
    ``D = SSE`` (Y + Cb + Cr), and ``R`` estimated from Exp-Golomb + RLE bit costs across
    all 4 candidates: ``P_SKIP``, ``P_16x16``, ``P_8x8`` (when ``config.enable_subblock_8x8``
    is True), and ``P_INTRA``.

    Updates ``mv_grid[mb_r, mb_c, 0..3]`` uniformly with the winning mode's motion vectors
    so downstream causal Median MVP predictions stay consistent:
        - ``P_SKIP`` / ``P_16x16``: all 4 slots filled with the single MV.
        - ``P_8x8``: each slot filled with its corresponding sub-block MV.
        - ``P_INTRA``: all 4 slots filled with ``(0, 0)``.
    """
    from hvc.intra import predict_intra_block, select_best_intra_mode  # type: ignore[import-not-found]  # pyrefly: ignore[missing-module-attribute]
    from hvc.transform_quant import forward_4x4_quant, inverse_4x4_dequant  # type: ignore[import-not-found]  # pyrefly: ignore[missing-module-attribute]

    r = mb_r * 16
    c = mb_c * 16
    r_c = mb_r * 8
    c_c = mb_c * 8

    cur_mb_y = cur_y[r : r + 16, c : c + 16]
    cur_mb_cb = cur_cb[r_c : r_c + 8, c_c : c_c + 8]
    cur_mb_cr = cur_cr[r_c : r_c + 8, c_c : c_c + 8]

    lam_mode = _compute_lambda_mode(qp)
    lam_motion = float(np.sqrt(max(lam_mode, 0.0)))

    # Causal Median MVP for whole MB (sub_idx=0)
    mvp_x, mvp_y = predict_mvp(mv_grid, mb_r, mb_c, sub_idx=0)
    mvp_tuple = (int(mvp_x), int(mvp_y))

    best_cost = float("inf")
    best_mb: MacroblockData | None = None

    # ------------------------------------------------------------------
    # Candidate 1: P_SKIP (direct Median MVP, zero transmitted residual)
    # ------------------------------------------------------------------
    skip_pred_y = compensate_luma_block(ref_planes, r, c, 16, mvp_x, mvp_y)
    skip_pred_cb = compensate_chroma_block(ref_cb, r_c, c_c, 8, mvp_x, mvp_y)
    skip_pred_cr = compensate_chroma_block(ref_cr, r_c, c_c, 8, mvp_x, mvp_y)

    skip_res_y = cur_mb_y.astype(np.int16) - skip_pred_y.astype(np.int16)
    skip_res_cb = cur_mb_cb.astype(np.int16) - skip_pred_cb.astype(np.int16)
    skip_res_cr = cur_mb_cr.astype(np.int16) - skip_pred_cr.astype(np.int16)

    skip_q_y = np.asarray(
        forward_4x4_quant(_split_4x4_blocks(skip_res_y, MB_4X4_OFFSETS), qp, False),
        dtype=np.int32,
    )
    skip_q_cb = np.asarray(
        forward_4x4_quant(_split_4x4_blocks(skip_res_cb, CHROMA_4X4_OFFSETS), qp, False),
        dtype=np.int32,
    )
    skip_q_cr = np.asarray(
        forward_4x4_quant(_split_4x4_blocks(skip_res_cr, CHROMA_4X4_OFFSETS), qp, False),
        dtype=np.int32,
    )

    all_zero_coeffs = (
        not np.any(skip_q_y) and not np.any(skip_q_cb) and not np.any(skip_q_cr)
    )
    skip_sad = int(np.sum(np.abs(skip_res_y)))

    if all_zero_coeffs or skip_sad <= SKIP_SAD_THRESHOLD:
        skip_bits = _ue_bits(MBMode.P_SKIP)
        skip_cost = _evaluate_rdo_cost(
            cur_mb_y,
            cur_mb_cb,
            cur_mb_cr,
            skip_pred_y,
            skip_pred_cb,
            skip_pred_cr,
            skip_bits,
            lam_mode,
        )
        if skip_cost < best_cost:
            best_cost = skip_cost
            best_mb = MacroblockData(
                mb_r=mb_r,
                mb_c=mb_c,
                mode=MBMode.P_SKIP,
                intra_modes_y=[],
                intra_mode_c=0,
                mvd_list=[],
                mv_list=[mvp_tuple],
                q_y=np.zeros((16, 16), dtype=np.int32),
                q_cb=np.zeros((4, 16), dtype=np.int32),
                q_cr=np.zeros((4, 16), dtype=np.int32),
                rec_y=skip_pred_y.copy(),
                rec_cb=skip_pred_cb.copy(),
                rec_cr=skip_pred_cr.copy(),
                pred_y=skip_pred_y,
            )

    # ------------------------------------------------------------------
    # Candidate 2: P_16x16 (1 MV for full 16x16 macroblock)
    # ------------------------------------------------------------------
    mv_x, mv_y, _sad = _run_me(
        cur_mb_y,
        ref_planes,
        r,
        c,
        16,
        int(mvp_x),
        int(mvp_y),
        lam_motion,
        config,
    )
    mv_tuple = (mv_x, mv_y)
    mvd_tuple = (mv_x - int(mvp_x), mv_y - int(mvp_y))

    p16_pred_y = compensate_luma_block(ref_planes, r, c, 16, mv_x, mv_y)
    p16_pred_cb = compensate_chroma_block(ref_cb, r_c, c_c, 8, mv_x, mv_y)
    p16_pred_cr = compensate_chroma_block(ref_cr, r_c, c_c, 8, mv_x, mv_y)

    p16_qy, p16_qcb, p16_qcr, p16_rec_y, p16_rec_cb, p16_rec_cr = _transform_and_reconstruct(
        cur_mb_y,
        cur_mb_cb,
        cur_mb_cr,
        p16_pred_y,
        p16_pred_cb,
        p16_pred_cr,
        qp,
        False,
        forward_4x4_quant,
        inverse_4x4_dequant,
    )
    p16_bits = (
        _ue_bits(MBMode.P_16x16)
        + se_bits(mvd_tuple[0])
        + se_bits(mvd_tuple[1])
        + _estimate_coeffs_bits(p16_qy, p16_qcb, p16_qcr)
    )
    p16_cost = _evaluate_rdo_cost(
        cur_mb_y,
        cur_mb_cb,
        cur_mb_cr,
        p16_rec_y,
        p16_rec_cb,
        p16_rec_cr,
        p16_bits,
        lam_mode,
    )
    if p16_cost < best_cost:
        best_cost = p16_cost
        best_mb = MacroblockData(
            mb_r=mb_r,
            mb_c=mb_c,
            mode=MBMode.P_16x16,
            intra_modes_y=[],
            intra_mode_c=0,
            mvd_list=[mvd_tuple],
            mv_list=[mv_tuple],
            q_y=p16_qy,
            q_cb=p16_qcb,
            q_cr=p16_qcr,
            rec_y=p16_rec_y,
            rec_cb=p16_rec_cb,
            rec_cr=p16_rec_cr,
            pred_y=p16_pred_y,
        )

    # ------------------------------------------------------------------
    # Candidate 3: P_8x8 (4 MVs for four 8x8 sub-blocks in Z-scan order)
    # ------------------------------------------------------------------
    if config.enable_subblock_8x8:
        saved_mv_slot = mv_grid[mb_r, mb_c].copy()
        p8_pred_y = np.zeros((16, 16), dtype=np.uint8)
        p8_pred_cb = np.zeros((8, 8), dtype=np.uint8)
        p8_pred_cr = np.zeros((8, 8), dtype=np.uint8)
        p8_mv_list: list[tuple[int, int]] = []
        p8_mvd_list: list[tuple[int, int]] = []
        p8_mvd_bits = 0

        for sub_idx, (ro, co) in enumerate(SUB_8X8_OFFSETS):
            sub_mvp_x, sub_mvp_y = predict_mvp(mv_grid, mb_r, mb_c, sub_idx=sub_idx)
            cur_sub_y = cur_mb_y[ro : ro + 8, co : co + 8]
            smv_x, smv_y, _ssad = _run_me(
                cur_sub_y,
                ref_planes,
                r + ro,
                c + co,
                8,
                int(sub_mvp_x),
                int(sub_mvp_y),
                lam_motion,
                config,
            )
            smvd_x = smv_x - int(sub_mvp_x)
            smvd_y = smv_y - int(sub_mvp_y)
            p8_mv_list.append((smv_x, smv_y))
            p8_mvd_list.append((smvd_x, smvd_y))
            p8_mvd_bits += se_bits(smvd_x) + se_bits(smvd_y)

            # Update mv_grid causally so next sub-block's Median MVP sees this MV
            mv_grid[mb_r, mb_c, sub_idx, 0] = np.int16(smv_x)
            mv_grid[mb_r, mb_c, sub_idx, 1] = np.int16(smv_y)

            p8_pred_y[ro : ro + 8, co : co + 8] = compensate_luma_block(
                ref_planes, r + ro, c + co, 8, smv_x, smv_y
            )
            ro_c, co_c = ro // 2, co // 2
            p8_pred_cb[ro_c : ro_c + 4, co_c : co_c + 4] = compensate_chroma_block(
                ref_cb, r_c + ro_c, c_c + co_c, 4, smv_x, smv_y
            )
            p8_pred_cr[ro_c : ro_c + 4, co_c : co_c + 4] = compensate_chroma_block(
                ref_cr, r_c + ro_c, c_c + co_c, 4, smv_x, smv_y
            )

        # Restore prior mv_grid slot before evaluating remaining candidates
        mv_grid[mb_r, mb_c] = saved_mv_slot

        p8_qy, p8_qcb, p8_qcr, p8_rec_y, p8_rec_cb, p8_rec_cr = _transform_and_reconstruct(
            cur_mb_y,
            cur_mb_cb,
            cur_mb_cr,
            p8_pred_y,
            p8_pred_cb,
            p8_pred_cr,
            qp,
            False,
            forward_4x4_quant,
            inverse_4x4_dequant,
        )
        p8_bits = (
            _ue_bits(MBMode.P_8x8)
            + p8_mvd_bits
            + _estimate_coeffs_bits(p8_qy, p8_qcb, p8_qcr)
        )
        p8_cost = _evaluate_rdo_cost(
            cur_mb_y,
            cur_mb_cb,
            cur_mb_cr,
            p8_rec_y,
            p8_rec_cb,
            p8_rec_cr,
            p8_bits,
            lam_mode,
        )
        if p8_cost < best_cost:
            best_cost = p8_cost
            best_mb = MacroblockData(
                mb_r=mb_r,
                mb_c=mb_c,
                mode=MBMode.P_8x8,
                intra_modes_y=[],
                intra_mode_c=0,
                mvd_list=p8_mvd_list,
                mv_list=p8_mv_list,
                q_y=p8_qy,
                q_cb=p8_qcb,
                q_cr=p8_qcr,
                rec_y=p8_rec_y,
                rec_cb=p8_rec_cb,
                rec_cr=p8_rec_cr,
                pred_y=p8_pred_y,
            )

    # ------------------------------------------------------------------
    # Candidate 4: P_INTRA (causal Intra fallback inside P-frame)
    # ------------------------------------------------------------------
    intra_mode_y, intra_pred_y, _intra_sad_y = select_best_intra_mode(
        cur_mb_y, rec_y, r, c, 16
    )
    intra_pred_y = np.asarray(intra_pred_y, dtype=np.uint8)
    intra_mode_c, intra_pred_cb, intra_pred_cr = _select_shared_chroma_intra(
        cur_mb_cb, cur_mb_cr, rec_cb, rec_cr, r_c, c_c, predict_intra_block
    )

    pi_qy, pi_qcb, pi_qcr, pi_rec_y, pi_rec_cb, pi_rec_cr = _transform_and_reconstruct(
        cur_mb_y,
        cur_mb_cb,
        cur_mb_cr,
        intra_pred_y,
        intra_pred_cb,
        intra_pred_cr,
        qp,
        True,
        forward_4x4_quant,
        inverse_4x4_dequant,
    )
    pi_bits = (
        _ue_bits(MBMode.P_INTRA)
        + 2  # intra_mode_y (2 bits)
        + 2  # intra_mode_c (2 bits)
        + _estimate_coeffs_bits(pi_qy, pi_qcb, pi_qcr)
    )
    pi_cost = _evaluate_rdo_cost(
        cur_mb_y,
        cur_mb_cb,
        cur_mb_cr,
        pi_rec_y,
        pi_rec_cb,
        pi_rec_cr,
        pi_bits,
        lam_mode,
    )
    if pi_cost < best_cost:
        best_cost = pi_cost
        best_mb = MacroblockData(
            mb_r=mb_r,
            mb_c=mb_c,
            mode=MBMode.P_INTRA,
            intra_modes_y=[int(intra_mode_y)],
            intra_mode_c=intra_mode_c,
            mvd_list=[],
            mv_list=[],
            q_y=pi_qy,
            q_cb=pi_qcb,
            q_cr=pi_qcr,
            rec_y=pi_rec_y,
            rec_cb=pi_rec_cb,
            rec_cr=pi_rec_cr,
            pred_y=intra_pred_y,
        )

    assert best_mb is not None

    # Populate mv_grid[mb_r, mb_c, 0..3] uniformly for Median MVP consistency
    if best_mb.mode in (MBMode.P_SKIP, MBMode.P_16x16):
        mv_x_w, mv_y_w = best_mb.mv_list[0]
        mv_grid[mb_r, mb_c, :, 0] = np.int16(mv_x_w)
        mv_grid[mb_r, mb_c, :, 1] = np.int16(mv_y_w)
    elif best_mb.mode == MBMode.P_8x8:
        for sub_idx, (smv_x, smv_y) in enumerate(best_mb.mv_list):
            mv_grid[mb_r, mb_c, sub_idx, 0] = np.int16(smv_x)
            mv_grid[mb_r, mb_c, sub_idx, 1] = np.int16(smv_y)
    else:  # P_INTRA
        mv_grid[mb_r, mb_c, :, :] = np.int16(0)

    return best_mb
