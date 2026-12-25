"""[TV3 - TẠM THỜI] Bản thay thế tối giản cho các hàm của TV1 và TV2.

Mục đích: cho phép TV3 chạy thử và kiểm thử Zero-Drift của codec.py, bitstream và giao diện
TRƯỚC khi code thật của TV1/TV2 được merge. Mọi hàm ở đây theo đúng chữ ký trong Bảng 3 và
Bảng 4 của bản kế hoạch.

codec.py chỉ dùng file này khi module thật (ví dụ hvc/intra.py) CHƯA tồn tại. Khi TV1/TV2
merge module của họ, codec.py tự động dùng code thật. Sau khi đủ module có thể xóa file này.
Đây KHÔNG phải lời giải chính thức cho phần việc của TV1/TV2.
"""
from __future__ import annotations

import math
import os

import numpy as np
from numba import njit

from .entropy import estimate_block_bits, se_bit_length, ue_bit_length
from .types import (
    CHROMA_4X4_OFFSETS,
    MB_4X4_OFFSETS,
    SUB_8X8_OFFSETS,
    ZIGZAG_4X4,
    CodecConfig,
    MacroblockData,
    MBMode,
)

# =============================================================================
# TV1 — data_utils.py / color_io.py
# =============================================================================


def load_video_frames(path: str, max_frames: int | None = None, size: tuple[int, int] = (352, 288)) -> list[np.ndarray]:
    """Đọc .yuv (yuv420p, mặc định CIF) hoặc video thường (MP4...) -> list RGB uint8."""
    frames: list[np.ndarray] = []
    if path.lower().endswith(".yuv"):
        w, h = size
        fsize = w * h * 3 // 2
        with open(path, "rb") as f:
            while max_frames is None or len(frames) < max_frames:
                buf = f.read(fsize)
                if len(buf) < fsize:
                    break
                a = np.frombuffer(buf, dtype=np.uint8)
                y = a[: w * h].reshape(h, w)
                cb = a[w * h : w * h + w * h // 4].reshape(h // 2, w // 2)
                cr = a[w * h + w * h // 4 :].reshape(h // 2, w // 2)
                frames.append(ycbcr420_to_rgb(y, cb, cr, h, w))
        return frames
    import imageio.v3 as iio

    for i, fr in enumerate(iio.imiter(path, plugin="pyav")):
        if max_frames is not None and i >= max_frames:
            break
        frames.append(np.ascontiguousarray(fr[..., :3], dtype=np.uint8))
    return frames


def _pad16(n: int) -> int:
    return (n + 15) // 16 * 16


def rgb_to_ycbcr420(rgb: np.ndarray):
    """RGB (H_o, W_o, 3) uint8 -> (y, cb, cr) uint8, đã padding bội số 16 (BT.601 full-range)."""
    h, w = rgb.shape[:2]
    ph, pw = _pad16(h), _pad16(w)
    x = np.pad(rgb, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge").astype(np.float64)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    y8 = np.clip(np.round(y), 0, 255).astype(np.uint8)

    def down(p):
        p = np.clip(np.round(p), 0, 255).astype(np.int32)
        s = p[0::2, 0::2] + p[0::2, 1::2] + p[1::2, 0::2] + p[1::2, 1::2]
        return ((s + 2) >> 2).astype(np.uint8)

    return y8, down(cb), down(cr)


def ycbcr420_to_rgb(y, cb, cr, orig_h: int, orig_w: int) -> np.ndarray:
    import cv2

    h, w = y.shape
    cbu = cv2.resize(cb, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float64) - 128.0
    cru = cv2.resize(cr, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float64) - 128.0
    yf = y.astype(np.float64)
    rgb = np.stack([yf + 1.402 * cru, yf - 0.344136 * cbu - 0.714136 * cru, yf + 1.772 * cbu], axis=-1)
    return np.clip(np.round(rgb), 0, 255).astype(np.uint8)[:orig_h, :orig_w]


# =============================================================================
# TV1 — intra.py
# =============================================================================


def predict_intra_block(rec_plane: np.ndarray, r: int, c: int, size: int, mode: int) -> np.ndarray:
    """4 chế độ: 0 VERTICAL, 1 HORIZONTAL, 2 DC, 3 PLANAR_DIAG. Chỉ dùng pixel đã tái tạo."""
    has_t, has_l = r > 0, c > 0
    t = rec_plane[r - 1, c : c + size].astype(np.int32) if has_t else None
    l = rec_plane[r : r + size, c - 1].astype(np.int32) if has_l else None
    shift = int(math.log2(size))
    if mode == 0:
        out = np.tile(t, (size, 1)) if has_t else np.full((size, size), 128, np.int32)
    elif mode == 1:
        out = np.tile(l[:, None], (1, size)) if has_l else np.full((size, size), 128, np.int32)
    elif mode == 2 or (mode == 3 and not (has_t and has_l)):
        if has_t and has_l:
            dc = (int(t.sum()) + int(l.sum()) + size) >> (shift + 1)
        elif has_t:
            dc = (int(t.sum()) + size // 2) >> shift
        elif has_l:
            dc = (int(l.sum()) + size // 2) >> shift
        else:
            dc = 128
        out = np.full((size, size), dc, np.int32)
    elif mode == 3:
        yy, xx = np.mgrid[0:size, 0:size]
        tr, lb = int(t[-1]), int(l[-1])
        out = ((size - 1 - yy) * t[None, :] + (yy + 1) * lb + (size - 1 - xx) * l[:, None] + (xx + 1) * tr + size) >> (shift + 1)
    else:
        raise ValueError(f"Chế độ intra không hợp lệ: {mode}")
    return np.clip(out, 0, 255).astype(np.uint8)


def select_best_intra_mode(cur_blk, rec_plane, r, c, size):
    best = None
    cur = cur_blk.astype(np.int32)
    for m in range(4):
        pred = predict_intra_block(rec_plane, r, c, size, m)
        sad = int(np.abs(cur - pred).sum())
        if best is None or sad < best[2]:
            best = (m, pred, sad)
    return best


# =============================================================================
# TV1 — transform_quant.py (Integer 4x4 DCT chuẩn H.264)
# =============================================================================
_CF = np.array([[1, 1, 1, 1], [2, 1, -1, -2], [1, -1, -1, 1], [1, -2, 2, -1]], dtype=np.int64)
_MF = np.array(
    [[13107, 5243, 8066], [11916, 4660, 7490], [10082, 4194, 6554], [9362, 3647, 5825], [8192, 3355, 5243], [7282, 2893, 4559]],
    dtype=np.int64,
)
_V = np.array([[10, 16, 13], [11, 18, 14], [13, 20, 16], [14, 23, 18], [16, 25, 20], [18, 29, 23]], dtype=np.int64)
_POS = np.array([[0, 2, 0, 2], [2, 1, 2, 1], [0, 2, 0, 2], [2, 1, 2, 1]])


def forward_4x4_quant(res_blocks: np.ndarray, qp: int, is_intra: bool) -> np.ndarray:
    x = res_blocks.astype(np.int64)
    w = np.einsum("ij,njk,lk->nil", _CF, x, _CF)
    qbits = 15 + qp // 6
    f = (1 << qbits) // 3 if is_intra else (1 << qbits) // 6
    mf = _MF[qp % 6][_POS]
    z = np.sign(w) * ((np.abs(w) * mf + f) >> qbits)
    return z.reshape(-1, 16)[:, ZIGZAG_4X4].astype(np.int32)


def _inv_1d(a0, a1, a2, a3):
    e0, e1 = a0 + a2, a0 - a2
    e2, e3 = (a1 >> 1) - a3, a1 + (a3 >> 1)
    return e0 + e3, e1 + e2, e1 - e2, e0 - e3


def inverse_4x4_dequant(q_zigzag: np.ndarray, qp: int) -> np.ndarray:
    n = q_zigzag.shape[0]
    z = np.zeros((n, 16), dtype=np.int64)
    z[:, ZIGZAG_4X4] = q_zigzag
    z = z.reshape(n, 4, 4)
    w = (z * _V[qp % 6][_POS]) << (qp // 6)
    rows = np.stack(_inv_1d(w[:, :, 0], w[:, :, 1], w[:, :, 2], w[:, :, 3]), axis=2)
    cols = np.stack(_inv_1d(rows[:, 0, :], rows[:, 1, :], rows[:, 2, :], rows[:, 3, :]), axis=1)
    return ((cols + 32) >> 6).astype(np.int16)


# =============================================================================
# TV1 — mjpeg_baseline.py / metrics.py (bản tạm dùng JPEG của OpenCV)
# =============================================================================


def encode_mjpeg(frames_rgb: list[np.ndarray], quality: int = 75):
    """Tạm: nén từng frame bằng JPEG của OpenCV. Trả (bitstream_bytes, rec_rgb, stats)."""
    import cv2

    chunks, recs = [], []
    for fr in frames_rgb:
        ok, buf = cv2.imencode(".jpg", fr[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
        assert ok
        chunks.append(len(buf).to_bytes(4, "little") + buf.tobytes())
        recs.append(cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].copy())
    data = b"".join(chunks)
    return data, recs, {"bytes": len(data), "frames": len(frames_rgb), "quality": quality}


def compute_bd_rate_and_bd_psnr(rates_anchor, psnr_anchor, rates_test, psnr_test):
    """BD-Rate (%) và BD-PSNR (dB) bằng đa thức bậc 3 theo log10(bitrate) (Bjøntegaard)."""
    la, lt = np.log10(np.asarray(rates_anchor, float)), np.log10(np.asarray(rates_test, float))
    pa, pt = np.asarray(psnr_anchor, float), np.asarray(psnr_test, float)
    # BD-PSNR
    fa, ft = np.polyfit(la, pa, 3), np.polyfit(lt, pt, 3)
    lo, hi = max(la.min(), lt.min()), min(la.max(), lt.max())
    ia, it = np.polyint(fa), np.polyint(ft)
    bd_psnr = ((np.polyval(it, hi) - np.polyval(it, lo)) - (np.polyval(ia, hi) - np.polyval(ia, lo))) / (hi - lo)
    # BD-Rate
    ga, gt = np.polyfit(pa, la, 3), np.polyfit(pt, lt, 3)
    lo, hi = max(pa.min(), pt.min()), min(pa.max(), pt.max())
    ia, it = np.polyint(ga), np.polyint(gt)
    avg = ((np.polyval(it, hi) - np.polyval(it, lo)) - (np.polyval(ia, hi) - np.polyval(ia, lo))) / (hi - lo)
    return float((10**avg - 1) * 100), float(bd_psnr)


# =============================================================================
# TV2 — motion_compensation.py
# =============================================================================


def predict_mvp(mv_grid: np.ndarray, mb_r: int, mb_c: int, sub_idx: int):
    """Median MVP theo từng thành phần của A (trái), B (trên), C (trên-phải, thiếu thì D trên-trái)."""
    rows8, cols8 = mv_grid.shape[0] * 2, mv_grid.shape[1] * 2
    br, bc = mb_r * 2 + sub_idx // 2, mb_c * 2 + sub_idx % 2
    cur_order = (mb_r, mb_c, sub_idx)

    def get(r8, c8):
        if r8 < 0 or c8 < 0 or r8 >= rows8 or c8 >= cols8:
            return None
        order = (r8 // 2, c8 // 2, (r8 % 2) * 2 + c8 % 2)
        if (order[0], order[1]) > (cur_order[0], cur_order[1]) or (
            (order[0], order[1]) == (cur_order[0], cur_order[1]) and order[2] >= cur_order[2]
        ):
            return None  # chưa được mã hóa
        v = mv_grid[order[0], order[1], order[2]]
        return int(v[0]), int(v[1])

    a, b = get(br, bc - 1), get(br - 1, bc)
    cc = get(br - 1, bc + 1)
    if cc is None:
        cc = get(br - 1, bc - 1)
    avail = [v for v in (a, b, cc) if v is not None]
    if not avail:
        return np.int16(0), np.int16(0)
    if len(avail) == 1:
        return np.int16(avail[0][0]), np.int16(avail[0][1])
    vs = [v if v is not None else (0, 0) for v in (a, b, cc)]
    return np.int16(sorted(v[0] for v in vs)[1]), np.int16(sorted(v[1] for v in vs)[1])


@njit(cache=True)
def _mc_luma(planes, r, c, size, mv_x, mv_y):
    h, w = planes.shape[1], planes.shape[2]
    ph = ((mv_y & 1) << 1) | (mv_x & 1)
    oy, ox = r + (mv_y >> 1), c + (mv_x >> 1)
    out = np.empty((size, size), np.uint8)
    for i in range(size):
        yy = min(max(oy + i, 0), h - 1)
        for j in range(size):
            xx = min(max(ox + j, 0), w - 1)
            out[i, j] = planes[ph, yy, xx]
    return out


def compensate_luma_block(planes, r, c, size, mv_x, mv_y):
    return _mc_luma(planes, int(r), int(c), int(size), int(mv_x), int(mv_y))


@njit(cache=True)
def _mc_chroma(ref, r, c, size, mv_x, mv_y):
    h, w = ref.shape
    fx, fy = mv_x & 3, mv_y & 3  # MV luma half-pel = 1/4 pixel chroma
    oy, ox = r + (mv_y >> 2), c + (mv_x >> 2)
    out = np.empty((size, size), np.uint8)
    for i in range(size):
        y0 = min(max(oy + i, 0), h - 1)
        y1 = min(max(oy + i + 1, 0), h - 1)
        for j in range(size):
            x0 = min(max(ox + j, 0), w - 1)
            x1 = min(max(ox + j + 1, 0), w - 1)
            v = (
                (4 - fx) * (4 - fy) * np.int32(ref[y0, x0])
                + fx * (4 - fy) * np.int32(ref[y0, x1])
                + (4 - fx) * fy * np.int32(ref[y1, x0])
                + fx * fy * np.int32(ref[y1, x1])
                + 8
            ) >> 4
            out[i, j] = v
    return out


def compensate_chroma_block(ref_c, r_c, c_c, size_c, mv_x, mv_y):
    return _mc_chroma(ref_c, int(r_c), int(c_c), int(size_c), int(mv_x), int(mv_y))


# =============================================================================
# TV2 — motion_estimation.py (tạm: full search Numba + tinh chỉnh half-pel)
# =============================================================================


@njit(cache=True, inline="always")
def _se_bits(v):
    u = 2 * v - 1 if v > 0 else -2 * v
    x = u + 1
    n = 0
    while x > 1:
        x >>= 1
        n += 1
    return 2 * n + 1


@njit(cache=True)
def _sad_at(cur, planes, r, c, size, mv_x, mv_y):
    h, w = planes.shape[1], planes.shape[2]
    ph = ((mv_y & 1) << 1) | (mv_x & 1)
    oy, ox = r + (mv_y >> 1), c + (mv_x >> 1)
    s = 0
    for i in range(size):
        yy = min(max(oy + i, 0), h - 1)
        for j in range(size):
            xx = min(max(ox + j, 0), w - 1)
            s += abs(np.int32(cur[i, j]) - np.int32(planes[ph, yy, xx]))
    return s


@njit(cache=True)
def _full_search(cur, planes, r, c, size, rng, mvp_x, mvp_y, lam, halfpel):
    best_cost = 1e30
    bx, by, bsad = 0, 0, 0
    pts = 0
    for dy in range(-rng, rng + 1):
        for dx in range(-rng, rng + 1):
            mx, my = 2 * dx, 2 * dy
            sad = _sad_at(cur, planes, r, c, size, mx, my)
            cost = sad + lam * (_se_bits(mx - mvp_x) + _se_bits(my - mvp_y))
            pts += 1
            if cost < best_cost:
                best_cost, bx, by, bsad = cost, mx, my, sad
    if halfpel:
        cx, cy = bx, by
        for ddy in range(-1, 2):
            for ddx in range(-1, 2):
                if ddx == 0 and ddy == 0:
                    continue
                mx, my = cx + ddx, cy + ddy
                sad = _sad_at(cur, planes, r, c, size, mx, my)
                cost = sad + lam * (_se_bits(mx - mvp_x) + _se_bits(my - mvp_y))
                pts += 1
                if cost < best_cost:
                    best_cost, bx, by, bsad = cost, mx, my, sad
    return bx, by, bsad, pts


def full_search_block(cur_blk, planes, r, c, size, search_range, mvp, lam, use_halfpel=True):
    mx, my, sad, pts = _full_search(
        np.ascontiguousarray(cur_blk), planes, int(r), int(c), int(size), int(search_range),
        int(mvp[0]), int(mvp[1]), float(lam), bool(use_halfpel),
    )
    return np.int16(mx), np.int16(my), int(sad), int(pts)


def diamond_search_block(cur_blk, planes, r, c, size, search_range, mvp, lam, use_halfpel=True):
    """Tạm: LDSP 9 điểm rồi SDSP 5 điểm, tinh chỉnh 8 điểm half-pel."""
    cur = np.ascontiguousarray(cur_blk)
    lim = 2 * search_range

    def cost(mx, my):
        return _sad_at(cur, planes, r, c, size, mx, my) + lam * (_se_bits(mx - mvp[0]) + _se_bits(my - mvp[1]))

    start = min([(0, 0), (int(mvp[0]) & ~1, int(mvp[1]) & ~1)], key=lambda m: cost(*m))
    cx, cy = start
    best = cost(cx, cy)
    pts = 2
    ldsp = [(0, -4), (2, -2), (4, 0), (2, 2), (0, 4), (-2, 2), (-4, 0), (-2, -2)]
    for _ in range(64):
        moved = False
        for dx, dy in ldsp:
            mx, my = cx + dx, cy + dy
            if abs(mx) > lim or abs(my) > lim:
                continue
            pts += 1
            v = cost(mx, my)
            if v < best:
                best, nx, ny, moved = v, mx, my, True
        if not moved:
            break
        cx, cy = nx, ny
    for dx, dy in [(0, -2), (2, 0), (0, 2), (-2, 0)]:
        mx, my = cx + dx, cy + dy
        if abs(mx) <= lim and abs(my) <= lim:
            pts += 1
            v = cost(mx, my)
            if v < best:
                best, cx, cy = v, mx, my
    if use_halfpel:
        bx, by = cx, cy
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx or dy:
                    pts += 1
                    v = cost(bx + dx, by + dy)
                    if v < best:
                        best, cx, cy = v, bx + dx, by + dy
    return np.int16(cx), np.int16(cy), int(_sad_at(cur, planes, r, c, size, cx, cy)), pts


def fft_phase_corr_block(cur_blk, planes, r, c, size, search_range, mvp, lam, use_halfpel=True):
    """Tạm: dùng full search (TV2 sẽ thay bằng tương quan pha 2D-FFT thật)."""
    mx, my, sad, pts = full_search_block(cur_blk, planes, r, c, size, search_range, mvp, lam, use_halfpel)
    return mx, my, sad, pts, None


# =============================================================================
# TV2 — mode_decision.py
# =============================================================================


def detect_scene_change(cur_y: np.ndarray, prev_y: np.ndarray) -> bool:
    mad = float(np.mean(np.abs(cur_y.astype(np.int16) - prev_y.astype(np.int16))))
    h1 = np.bincount(cur_y.ravel(), minlength=256).astype(np.float64)
    h2 = np.bincount(prev_y.ravel(), minlength=256).astype(np.float64)
    corr = np.corrcoef(h1, h2)[0, 1] if h1.std() > 0 and h2.std() > 0 else 1.0
    return (mad >= 28.0 and corr < 0.65) or mad >= 45.0


def _blocks4(plane16: np.ndarray, offsets) -> np.ndarray:
    return np.stack([plane16[r : r + 4, c : c + 4] for r, c in offsets])


def _assemble4(blocks: np.ndarray, offsets, size: int) -> np.ndarray:
    out = np.zeros((size, size), dtype=np.int32)
    for b, (r, c) in zip(blocks, offsets):
        out[r : r + 4, c : c + 4] = b
    return out


def _code_residual(cur, pred, offsets, size, qp, is_intra):
    res = cur.astype(np.int16) - pred.astype(np.int16)
    q = forward_4x4_quant(_blocks4(res, offsets), qp, is_intra)
    rec_res = _assemble4(inverse_4x4_dequant(q, qp), offsets, size)
    rec = np.clip(pred.astype(np.int32) + rec_res, 0, 255).astype(np.uint8)
    return q, rec


def _sse(a, b):
    d = a.astype(np.int32) - b.astype(np.int32)
    return int((d * d).sum())


def _coef_bits(*qs):
    return sum(estimate_block_bits(b) for q in qs for b in q)


def choose_p_macroblock_mode(cur_y, cur_cb, cur_cr, ref_planes, ref_cb, ref_cr, rec_y, rec_cb, rec_cr,
                             mv_grid, mb_r, mb_c, qp, config: CodecConfig) -> MacroblockData:
    r, c, rc, cc = mb_r * 16, mb_c * 16, mb_r * 8, mb_c * 8
    lam = 0.85 * 2 ** ((qp - 12) / 3.0)
    lam_me = math.sqrt(lam)
    search = {"full": full_search_block, "diamond": diamond_search_block}.get(config.me_algo, full_search_block)
    cy = cur_y[r : r + 16, c : c + 16]
    ccb, ccr = cur_cb[rc : rc + 8, cc : cc + 8], cur_cr[rc : rc + 8, cc : cc + 8]
    cands = []

    def inter_cand(mode, mvs):
        if mode == MBMode.P_8x8:
            py = np.zeros((16, 16), np.uint8)
            pcb = np.zeros((8, 8), np.uint8)
            pcr = np.zeros((8, 8), np.uint8)
            for (dr, dc), (mx, my) in zip(SUB_8X8_OFFSETS, mvs):
                py[dr : dr + 8, dc : dc + 8] = compensate_luma_block(ref_planes, r + dr, c + dc, 8, mx, my)
                pcb[dr // 2 : dr // 2 + 4, dc // 2 : dc // 2 + 4] = compensate_chroma_block(ref_cb, rc + dr // 2, cc + dc // 2, 4, mx, my)
                pcr[dr // 2 : dr // 2 + 4, dc // 2 : dc // 2 + 4] = compensate_chroma_block(ref_cr, rc + dr // 2, cc + dc // 2, 4, mx, my)
        else:
            mx, my = mvs[0]
            py = compensate_luma_block(ref_planes, r, c, 16, mx, my)
            pcb = compensate_chroma_block(ref_cb, rc, cc, 8, mx, my)
            pcr = compensate_chroma_block(ref_cr, rc, cc, 8, mx, my)
        return py, pcb, pcr

    # P_SKIP: dùng thẳng MVP, không residual
    mvp = predict_mvp(mv_grid, mb_r, mb_c, 0)
    py, pcb, pcr = inter_cand(MBMode.P_SKIP, [mvp])
    z16, z4 = np.zeros((16, 16), np.int32), np.zeros((4, 16), np.int32)
    d = _sse(cy, py) + _sse(ccb, pcb) + _sse(ccr, pcr)
    cands.append((d + lam * 1, MBMode.P_SKIP, [], 0, [mvp], (z16, z4, z4), (py, pcb, pcr), py))

    # P_16x16
    mx, my, _, _ = search(cy, ref_planes, r, c, 16, config.search_range, mvp, lam_me, config.use_halfpel)[:4]
    py, pcb, pcr = inter_cand(MBMode.P_16x16, [(mx, my)])
    qy, ry = _code_residual(cy, py, MB_4X4_OFFSETS, 16, qp, False)
    qb, rb = _code_residual(ccb, pcb, CHROMA_4X4_OFFSETS, 8, qp, False)
    qr, rr = _code_residual(ccr, pcr, CHROMA_4X4_OFFSETS, 8, qp, False)
    bits = 3 + se_bit_length(int(mx) - int(mvp[0])) + se_bit_length(int(my) - int(mvp[1])) + _coef_bits(qy, qb, qr)
    d = _sse(cy, ry) + _sse(ccb, rb) + _sse(ccr, rr)
    cands.append((d + lam * bits, MBMode.P_16x16, [], 0, [(mx, my)], (qy, qb, qr), (ry, rb, rr), py))

    # P_8x8
    if config.enable_subblock_8x8:
        saved = mv_grid[mb_r, mb_c].copy()
        mvs, mv_bits = [], 0
        for k, (dr, dc) in enumerate(SUB_8X8_OFFSETS):
            p = predict_mvp(mv_grid, mb_r, mb_c, k)
            sx, sy, _, _ = search(cy[dr : dr + 8, dc : dc + 8], ref_planes, r + dr, c + dc, 8, config.search_range, p, lam_me, config.use_halfpel)[:4]
            mvs.append((sx, sy))
            mv_grid[mb_r, mb_c, k] = (sx, sy)
            mv_bits += se_bit_length(int(sx) - int(p[0])) + se_bit_length(int(sy) - int(p[1]))
        mv_grid[mb_r, mb_c] = saved
        py, pcb, pcr = inter_cand(MBMode.P_8x8, mvs)
        qy, ry = _code_residual(cy, py, MB_4X4_OFFSETS, 16, qp, False)
        qb, rb = _code_residual(ccb, pcb, CHROMA_4X4_OFFSETS, 8, qp, False)
        qr, rr = _code_residual(ccr, pcr, CHROMA_4X4_OFFSETS, 8, qp, False)
        bits = 5 + mv_bits + _coef_bits(qy, qb, qr)
        d = _sse(cy, ry) + _sse(ccb, rb) + _sse(ccr, rr)
        cands.append((d + lam * bits, MBMode.P_8x8, [], 0, mvs, (qy, qb, qr), (ry, rb, rr), py))

    # P_INTRA (16x16)
    m, py, _ = select_best_intra_mode(cy, rec_y, r, c, 16)
    mc = min(range(4), key=lambda k: int(np.abs(ccb.astype(np.int32) - predict_intra_block(rec_cb, rc, cc, 8, k)).sum())
             + int(np.abs(ccr.astype(np.int32) - predict_intra_block(rec_cr, rc, cc, 8, k)).sum()))
    pcb, pcr = predict_intra_block(rec_cb, rc, cc, 8, mc), predict_intra_block(rec_cr, rc, cc, 8, mc)
    qy, ry = _code_residual(cy, py, MB_4X4_OFFSETS, 16, qp, True)
    qb, rb = _code_residual(ccb, pcb, CHROMA_4X4_OFFSETS, 8, qp, True)
    qr, rr = _code_residual(ccr, pcr, CHROMA_4X4_OFFSETS, 8, qp, True)
    bits = 8 + _coef_bits(qy, qb, qr)
    d = _sse(cy, ry) + _sse(ccb, rb) + _sse(ccr, rr)
    cands.append((d + lam * bits, MBMode.P_INTRA, [m], mc, [], (qy, qb, qr), (ry, rb, rr), py))

    _, mode, imodes, imc, mvs, (qy, qb, qr), (ry, rb, rr), py = min(cands, key=lambda t: t[0])
    mvs = [(np.int16(a), np.int16(b)) for a, b in mvs]
    # mvd tính tuần tự giống hệt decoder (codec.py tự tính lại và kiểm tra)
    mvds = []
    if mode == MBMode.P_16x16:
        mvds = [(int(mvs[0][0]) - int(mvp[0]), int(mvs[0][1]) - int(mvp[1]))]
    elif mode == MBMode.P_8x8:
        saved = mv_grid[mb_r, mb_c].copy()
        for k, mv in enumerate(mvs):
            p = predict_mvp(mv_grid, mb_r, mb_c, k)
            mvds.append((int(mv[0]) - int(p[0]), int(mv[1]) - int(p[1])))
            mv_grid[mb_r, mb_c, k] = mv
        mv_grid[mb_r, mb_c] = saved
    return MacroblockData(mb_r, mb_c, mode, imodes, imc, mvds, mvs, qy, qb, qr, ry, rb, rr, py)


# =============================================================================
# TV2 — rate_control.py (tạm: điều khiển tỉ lệ đơn giản + VBV)
# =============================================================================


class RateController:
    """Giao diện TV3 đang gọi (cần chốt với TV2):
        rc = RateController(config)
        qp = rc.next_qp(frame_type)                       # frame_type: "I" hoặc "P"
        rc.update(frame_type, bytes_used, mad)            # sau khi nén xong frame
    """

    I_WEIGHT = 3.5

    def __init__(self, config: CodecConfig):
        self.cfg = config
        self.qp = int(config.qp)
        n = max(1, config.gop_size)
        self.avg_bits = config.target_bitrate_kbps * 1000.0 / config.fps
        self.target_p = self.avg_bits * n / (self.I_WEIGHT + n - 1)
        self.target_i = self.I_WEIGHT * self.target_p
        self.vbv = 0.0

    def next_qp(self, frame_type: str) -> int:
        return int(np.clip(self.qp - (3 if frame_type == "I" else 0), 6, 48))

    def update(self, frame_type: str, bytes_used: int, mad: float = 0.0) -> None:
        bits = bytes_used * 8.0
        target = self.target_i if frame_type == "I" else self.target_p
        self.vbv += bits - self.avg_bits
        err = math.log2(max(bits, 1.0) / target) + 0.5 * self.vbv / (self.avg_bits * self.cfg.gop_size)
        dqp = int(np.clip(round(6.0 * err * 0.6), -4, 4))
        self.qp = int(np.clip(self.qp + dqp, 6, 48))
