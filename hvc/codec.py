"""[TV3] Bộ điều phối HybridVideoEncoder & HybridVideoDecoder (vòng Zero-Drift).

Nguyên tắc chống trôi:
  * Mọi điểm ảnh đưa vào DPB đều được tạo bởi CÙNG MỘT hàm `reconstruct_macroblock`, dùng chung
    cho Encoder và Decoder. Encoder không tin vào rec_y/rec_cb/rec_cr do mode_decision (TV2) trả
    về mà tự tái tạo lại từ đúng các phần tử cú pháp sẽ ghi vào bitstream.
  * MV/MVD cũng được suy ra tuần tự bằng `derive_motion_vectors` (dùng chung), nên mv_grid của
    hai phía luôn giống nhau. Encoder đặt mv_grid[mb] = 0 trước mỗi MB giống trạng thái Decoder.
  * Sau khi tái tạo đủ một frame: deblock_frame -> build_halfpel_planes -> nạp DPB (cả hai phía).

Thứ tự ghi mỗi frame (mục 5.2): frame header -> bảng Canonical Huffman -> các MB theo raster.
Mỗi MB: mode, (mode intra | MVD), rồi 16 khối Y, 4 khối Cb, 4 khối Cr (CBF + ký hiệu RLE).
"""
from __future__ import annotations

import importlib
import time
import warnings
from collections import Counter
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from .bitstream import (
    FLAG_COMPACT_HUFFMAN,
    FLAG_DEBLOCKING,
    FLAG_HALFPEL,
    FLAG_PMODE_REMAP,
    FLAG_SUBBLOCK_8X8,
    FRAME_HEADER_BYTES,
    HEADER_SIZE,
    BitReader,
    BitWriter,
    DvidFormatError,
    DvidHeader,
    build_dvid,
    fps_to_fraction,
    parse_file_header,
    read_frame_header,
    write_frame_header,
)
from .deblocking import deblock_frame
from .entropy import (
    EOB_SYMBOL,
    LEVEL_OFFSET,
    TABLE_FORMAT_COMPACT,
    TABLE_FORMAT_PLAN,
    CanonicalHuffmanCodec,
    clamp_levels,
    estimate_block_bits,
    rle_4x4,
)
from .halfpel_fir import build_halfpel_planes
from .types import (
    CHROMA_4X4_OFFSETS,
    MB_4X4_OFFSETS,
    SUB_8X8_OFFSETS,
    CodecConfig,
    FrameDebugInfo,
    MacroblockData,
    MBMode,
)

# =============================================================================
# Nạp hàm của TV1/TV2 (tự dùng stub tạm nếu module thật chưa được merge)
# =============================================================================
STUBBED_MODULES: list[str] = []


def _resolve(module: str, names: list[str]) -> dict:
    full = f"hvc.{module}"
    try:
        mod = importlib.import_module(full)
        missing = [n for n in names if not hasattr(mod, n)]
        if missing:  # file đã có nhưng chưa viết xong -> dùng stub tạm
            from . import _dev_stubs as mod

            STUBBED_MODULES.append(f"{module} (chưa có {', '.join(missing)})")
    except ModuleNotFoundError as e:
        if not (e.name or "").startswith("hvc."):
            raise  # thiếu thư viện bên ngoài -> báo lỗi thật
        from . import _dev_stubs as mod

        STUBBED_MODULES.append(module if e.name == full else f"{module} (thiếu {e.name})")
    return {n: getattr(mod, n) for n in names}


_deps: dict = {}
_deps.update(_resolve("color_io", ["rgb_to_ycbcr420", "ycbcr420_to_rgb"]))
_deps.update(_resolve("intra", ["predict_intra_block", "select_best_intra_mode"]))
_deps.update(_resolve("transform_quant", ["forward_4x4_quant", "inverse_4x4_dequant"]))
_deps.update(_resolve("motion_compensation", ["predict_mvp", "compensate_luma_block", "compensate_chroma_block"]))
_deps.update(_resolve("mode_decision", ["detect_scene_change", "choose_p_macroblock_mode"]))
_deps.update(_resolve("rate_control", ["RateController"]))
DEPS = SimpleNamespace(**_deps)
if STUBBED_MODULES:
    warnings.warn(
        "hvc.codec đang dùng stub tạm (hvc/_dev_stubs.py) cho: " + ", ".join(STUBBED_MODULES),
        stacklevel=2,
    )

# =============================================================================
# Hằng số cú pháp
# =============================================================================
INTRA_MODES = (MBMode.I_16x16, MBMode.I_8x8, MBMode.P_INTRA)
SUB4_IN_8X8 = CHROMA_4X4_OFFSETS  # vị trí 4 khối 4x4 bên trong một khối 8x8 (Z-scan)

# Hồ sơ "optimized": P_SKIP (hay gặp nhất) được mã ue(0) = 1 bit thay vì ue(2) = 3 bit.
PMODE_TO_CODE = {
    MBMode.P_SKIP: 0, MBMode.P_16x16: 1, MBMode.P_8x8: 2,
    MBMode.P_INTRA: 3, MBMode.I_16x16: 4, MBMode.I_8x8: 5,
}
CODE_TO_PMODE = {v: k for k, v in PMODE_TO_CODE.items()}

BITSTREAM_PROFILES = {
    # đúng bản kế hoạch: bảng Huffman (int32, uint8) và ue(mb.mode)
    "plan": 0,
    # tối ưu: bảng Huffman gọn + ánh xạ lại mode P-frame
    "optimized": FLAG_COMPACT_HUFFMAN | FLAG_PMODE_REMAP,
}


def _pad16(n: int) -> int:
    return (n + 15) // 16 * 16


# =============================================================================
# Các hàm dùng chung Encoder / Decoder
# =============================================================================
def _blocks4(plane: np.ndarray, offsets) -> np.ndarray:
    return np.stack([plane[r : r + 4, c : c + 4] for r, c in offsets])


def _residual_from_q(q: np.ndarray, qp: int, offsets, size: int) -> np.ndarray:
    blocks = DEPS.inverse_4x4_dequant(np.ascontiguousarray(q, dtype=np.int32), qp)
    out = np.zeros((size, size), dtype=np.int32)
    for b, (r, c) in zip(blocks, offsets):
        out[r : r + 4, c : c + 4] = b
    return out


def _add_clip(pred: np.ndarray, res: np.ndarray) -> np.ndarray:
    return np.clip(pred.astype(np.int32) + res, 0, 255).astype(np.uint8)


def derive_motion_vectors(mode, mv_grid, mb_r, mb_c, mvs=None, mvds=None):
    """Suy ra (mvs, mvds) tuần tự đúng thứ tự Decoder và ghi MV vào mv_grid[mb_r, mb_c].

    Encoder truyền mvs (MV tuyệt đối) -> nhận mvds để ghi; Decoder truyền mvds -> nhận mvs.
    mv_grid[mb_r, mb_c] phải đang bằng 0 khi gọi.
    """
    out_mvs: list[tuple[int, int]] = []
    out_mvds: list[tuple[int, int]] = []
    if mode == MBMode.P_8x8:
        for k in range(4):
            px, py = (int(v) for v in DEPS.predict_mvp(mv_grid, mb_r, mb_c, k))
            if mvs is not None:
                mx, my = int(mvs[k][0]), int(mvs[k][1])
                out_mvds.append((mx - px, my - py))
            else:
                mx, my = px + int(mvds[k][0]), py + int(mvds[k][1])
                out_mvds.append((int(mvds[k][0]), int(mvds[k][1])))
            out_mvs.append((mx, my))
            mv_grid[mb_r, mb_c, k] = (mx, my)
    elif mode in (MBMode.P_SKIP, MBMode.P_16x16):
        px, py = (int(v) for v in DEPS.predict_mvp(mv_grid, mb_r, mb_c, 0))
        if mode == MBMode.P_SKIP:
            mx, my = px, py  # P_SKIP luôn dùng đúng MVP
        elif mvs is not None:
            mx, my = int(mvs[0][0]), int(mvs[0][1])
            out_mvds.append((mx - px, my - py))
        else:
            mx, my = px + int(mvds[0][0]), py + int(mvds[0][1])
            out_mvds.append((int(mvds[0][0]), int(mvds[0][1])))
        out_mvs.append((mx, my))
        mv_grid[mb_r, mb_c, :] = (mx, my)
    else:
        mv_grid[mb_r, mb_c, :] = 0  # MB intra: quy ước MV = (0, 0) cho Median MVP
    for mx, my in out_mvs:
        if not (-32768 <= mx <= 32767 and -32768 <= my <= 32767):
            raise DvidFormatError("Motion vector vượt phạm vi int16")
    return out_mvs, out_mvds


def reconstruct_macroblock(mode, intra_modes_y, intra_mode_c, mvs, q_y, q_cb, q_cr, qp, mb_r, mb_c,
                           rec_y, rec_cb, rec_cr, ref=None):
    """Tái tạo 1 MB và GHI vào rec_y/rec_cb/rec_cr (ảnh trước Deblocking của frame hiện tại).

    Hàm DUY NHẤT tạo pixel tái tạo cho cả Encoder và Decoder. Trả (pred_y, res_y) cho debug.
    """
    r, c, rc, cc = mb_r * 16, mb_c * 16, mb_r * 8, mb_c * 8
    if mode in INTRA_MODES:
        if len(intra_modes_y) == 4:  # Intra 8x8: tái tạo lần lượt, khối sau dùng pixel khối trước
            pred_y = np.empty((16, 16), dtype=np.uint8)
            res_y = np.zeros((16, 16), dtype=np.int32)
            for k, (dr, dc) in enumerate(SUB_8X8_OFFSETS):
                p = DEPS.predict_intra_block(rec_y, r + dr, c + dc, 8, int(intra_modes_y[k]))
                res = _residual_from_q(q_y[4 * k : 4 * k + 4], qp, SUB4_IN_8X8, 8)
                rec_y[r + dr : r + dr + 8, c + dc : c + dc + 8] = _add_clip(p, res)
                pred_y[dr : dr + 8, dc : dc + 8] = p
                res_y[dr : dr + 8, dc : dc + 8] = res
        else:
            pred_y = DEPS.predict_intra_block(rec_y, r, c, 16, int(intra_modes_y[0]))
            res_y = _residual_from_q(q_y, qp, MB_4X4_OFFSETS, 16)
            rec_y[r : r + 16, c : c + 16] = _add_clip(pred_y, res_y)
        pred_cb = DEPS.predict_intra_block(rec_cb, rc, cc, 8, int(intra_mode_c))
        pred_cr = DEPS.predict_intra_block(rec_cr, rc, cc, 8, int(intra_mode_c))
    else:
        if ref is None:
            raise DvidFormatError("MB inter nhưng chưa có khung tham chiếu trong DPB")
        if mode == MBMode.P_8x8:
            pred_y = np.empty((16, 16), dtype=np.uint8)
            pred_cb = np.empty((8, 8), dtype=np.uint8)
            pred_cr = np.empty((8, 8), dtype=np.uint8)
            for (dr, dc), (mx, my) in zip(SUB_8X8_OFFSETS, mvs):
                pred_y[dr : dr + 8, dc : dc + 8] = DEPS.compensate_luma_block(ref.planes, r + dr, c + dc, 8, mx, my)
                hr, hc = dr // 2, dc // 2
                pred_cb[hr : hr + 4, hc : hc + 4] = DEPS.compensate_chroma_block(ref.cb, rc + hr, cc + hc, 4, mx, my)
                pred_cr[hr : hr + 4, hc : hc + 4] = DEPS.compensate_chroma_block(ref.cr, rc + hr, cc + hc, 4, mx, my)
        else:
            mx, my = mvs[0]
            pred_y = DEPS.compensate_luma_block(ref.planes, r, c, 16, mx, my)
            pred_cb = DEPS.compensate_chroma_block(ref.cb, rc, cc, 8, mx, my)
            pred_cr = DEPS.compensate_chroma_block(ref.cr, rc, cc, 8, mx, my)
        if mode == MBMode.P_SKIP:
            res_y = np.zeros((16, 16), dtype=np.int32)
            rec_y[r : r + 16, c : c + 16] = pred_y
            rec_cb[rc : rc + 8, cc : cc + 8] = pred_cb
            rec_cr[rc : rc + 8, cc : cc + 8] = pred_cr
            return pred_y, res_y
        res_y = _residual_from_q(q_y, qp, MB_4X4_OFFSETS, 16)
        rec_y[r : r + 16, c : c + 16] = _add_clip(pred_y, res_y)
    rec_cb[rc : rc + 8, cc : cc + 8] = _add_clip(pred_cb, _residual_from_q(q_cb, qp, CHROMA_4X4_OFFSETS, 8))
    rec_cr[rc : rc + 8, cc : cc + 8] = _add_clip(pred_cr, _residual_from_q(q_cr, qp, CHROMA_4X4_OFFSETS, 8))
    return pred_y, res_y


def apply_loop_filter_and_store(rec_y, rec_cb, rec_cr, mb_modes, mv_grid, cbf_grid, qp, use_deblocking):
    """Cuối vòng tái tạo (dùng chung): Deblocking -> mặt phẳng half-pel -> khung DPB mới."""
    if use_deblocking:
        y_f, cb_f, cr_f = deblock_frame(rec_y, rec_cb, rec_cr, mb_modes, mv_grid, cbf_grid, qp)
    else:
        y_f, cb_f, cr_f = rec_y.copy(), rec_cb.copy(), rec_cr.copy()
    return _RefFrame(build_halfpel_planes(y_f), y_f, cb_f, cr_f)


@dataclass
class _RefFrame:
    planes: np.ndarray  # (4, H, W) uint8
    y: np.ndarray
    cb: np.ndarray
    cr: np.ndarray


@dataclass
class _MBSyntax:
    """Các phần tử cú pháp thực sự được ghi/đọc trong bitstream cho 1 MB."""

    mode: MBMode
    intra_modes_y: list
    intra_mode_c: int
    mvds: list
    mvs: list
    q_y: np.ndarray
    q_cb: np.ndarray
    q_cr: np.ndarray


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(255.0**2 / mse)


def _ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity

    return float(structural_similarity(a, b, data_range=255, gaussian_weights=True, sigma=1.5, use_sample_covariance=False))


def _cbf_from_qy(q_y: np.ndarray) -> np.ndarray:
    return np.any(q_y != 0, axis=1)


# =============================================================================
# Encoder
# =============================================================================
class HybridVideoEncoder:
    """Điều phối TV1 + TV2 + Rate Control, thực hiện vòng tái tạo DPB.

    encode(frames_rgb) -> (bytes .dvid, list[FrameDebugInfo]).
    Sau khi chạy: `recon_frames` chứa (y, cb, cr) đã lọc của từng frame (nội dung DPB),
    `stats` chứa thống kê bit/thời gian phục vụ báo cáo.
    """

    def __init__(self, config: CodecConfig | None = None, bitstream_profile: str = "optimized",
                 collect_debug: bool = True):
        self.config = config or CodecConfig()
        if bitstream_profile not in BITSTREAM_PROFILES:
            raise ValueError(f"bitstream_profile phải thuộc {list(BITSTREAM_PROFILES)}")
        self.profile = bitstream_profile
        self.collect_debug = collect_debug
        self.recon_frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.stats: dict = {}

    # ---- vòng lặp chính ------------------------------------------------------
    def encode(self, frames_rgb, progress=None) -> tuple[bytes, list[FrameDebugInfo]]:
        frames = list(frames_rgb)
        if not frames:
            raise ValueError("Không có frame nào để mã hóa")
        cfg = self.config
        orig_h, orig_w = frames[0].shape[:2]
        flags = BITSTREAM_PROFILES[self.profile]
        flags |= FLAG_HALFPEL if cfg.use_halfpel else 0
        flags |= FLAG_DEBLOCKING if cfg.use_deblocking else 0
        flags |= FLAG_SUBBLOCK_8X8 if cfg.enable_subblock_8x8 else 0
        self._table_fmt = TABLE_FORMAT_COMPACT if flags & FLAG_COMPACT_HUFFMAN else TABLE_FORMAT_PLAN
        self._remap = bool(flags & FLAG_PMODE_REMAP)

        rc = DEPS.RateController.from_config(cfg) if cfg.rate_control == "cbr" else None
        self.recon_frames = []
        self.stats = {"frames": [], "tv2_rec_mismatch_mbs": 0, "tv2_mvd_mismatch_mbs": 0}
        chunks: list[bytes] = []
        infos: list[FrameDebugInfo] = []
        ref: _RefFrame | None = None
        prev_y = None
        since_i = 0
        t0 = time.perf_counter()
        for idx, rgb in enumerate(frames):
            if rgb.shape[:2] != (orig_h, orig_w):
                raise ValueError("Mọi frame phải cùng kích thước")
            y, cb, cr = DEPS.rgb_to_ycbcr420(rgb)
            scene_cut = False
            if idx == 0 or ref is None or since_i >= cfg.gop_size:
                ftype = "I"
            elif cfg.use_scene_detect and DEPS.detect_scene_change(y, prev_y):
                ftype, scene_cut = "I", True
            else:
                ftype = "P"
            qp = int(np.clip(rc.get_qp(ftype) if rc else cfg.qp, 0, 51))
            tf = time.perf_counter()
            chunk, info, ref, fstats = self._encode_frame(idx, ftype, qp, y, cb, cr, ref, orig_h, orig_w)
            fstats.update(scene_cut=scene_cut, seconds=time.perf_counter() - tf)
            chunks.append(chunk)
            infos.append(info)
            self.stats["frames"].append(fstats)
            self.recon_frames.append((ref.y, ref.cb, ref.cr))
            since_i = 1 if ftype == "I" else since_i + 1
            prev_y = y
            if rc:
                rc.update_bytes(bytes_used=len(chunk), frame_type=ftype, mad=fstats["mad"])
            if progress:
                progress(idx + 1, len(frames))

        fps_num, fps_den = fps_to_fraction(cfg.fps)
        hdr = DvidHeader(orig_w, orig_h, fps_num, fps_den, len(frames), min(cfg.gop_size, 0xFFFF),
                         int(np.clip(cfg.qp, 0, 51)), flags)
        data = build_dvid(hdr, chunks)
        self.stats.update(total_bytes=len(data), encode_seconds=time.perf_counter() - t0,
                          stubbed_modules=list(STUBBED_MODULES))
        if self.stats["tv2_rec_mismatch_mbs"]:
            warnings.warn(
                f"{self.stats['tv2_rec_mismatch_mbs']} MB có rec do mode_decision trả về khác rec tái tạo "
                "từ bitstream (codec đã dùng bản tái tạo chung nên KHÔNG drift, nhưng RDO của TV2 đang lệch).",
                stacklevel=2,
            )
        return data, infos

    # ---- 1 frame ---------------------------------------------------------------
    def _encode_frame(self, idx, ftype, qp, y, cb, cr, ref, orig_h, orig_w):
        cfg = self.config
        h, w = y.shape
        mbr, mbc = h // 16, w // 16
        rec_y, rec_cb, rec_cr = np.zeros_like(y), np.zeros_like(cb), np.zeros_like(cr)
        mv_grid = np.zeros((mbr, mbc, 4, 2), dtype=np.int16)
        mb_modes = np.zeros((mbr, mbc), dtype=np.int32)
        cbf_grid = np.zeros((h // 4, w // 4), dtype=np.uint8)
        pred_full = np.zeros((h, w), dtype=np.uint8)
        syntax: list[_MBSyntax] = []

        for mb_r in range(mbr):
            for mb_c in range(mbc):
                if ftype == "I":
                    mb = self._encode_intra_mb(y, cb, cr, rec_y, rec_cb, rec_cr, mb_r, mb_c, qp)
                else:
                    mv_grid[mb_r, mb_c] = 0
                    mb = DEPS.choose_p_macroblock_mode(
                        y, cb, cr, ref.planes, ref.cb, ref.cr, rec_y, rec_cb, rec_cr,
                        mv_grid, mb_r, mb_c, qp, cfg,
                    )
                    mv_grid[mb_r, mb_c] = 0  # TV2 có thể ghi tạm; trả về đúng trạng thái Decoder
                s = self._to_syntax(mb, ftype, mv_grid, mb_r, mb_c)
                pred_y, _ = reconstruct_macroblock(
                    s.mode, s.intra_modes_y, s.intra_mode_c, s.mvs, s.q_y, s.q_cb, s.q_cr, qp,
                    mb_r, mb_c, rec_y, rec_cb, rec_cr, ref,
                )
                if ftype == "P" and not np.array_equal(
                    np.asarray(mb.rec_y), rec_y[mb_r * 16 : mb_r * 16 + 16, mb_c * 16 : mb_c * 16 + 16]
                ):
                    self.stats["tv2_rec_mismatch_mbs"] += 1
                syntax.append(s)
                mb_modes[mb_r, mb_c] = int(s.mode)
                cbf = _cbf_from_qy(s.q_y)
                for k, (dr, dc) in enumerate(MB_4X4_OFFSETS):
                    cbf_grid[(mb_r * 16 + dr) // 4, (mb_c * 16 + dc) // 4] = cbf[k]
                pred_full[mb_r * 16 : mb_r * 16 + 16, mb_c * 16 : mb_c * 16 + 16] = pred_y

        payload, bit_stats = self._write_payload(ftype, syntax)
        hw = BitWriter()
        write_frame_header(hw, ftype, qp, len(payload))
        chunk = hw.to_bytes() + payload

        pre_dbf = rec_y.copy()
        new_ref = apply_loop_filter_and_store(rec_y, rec_cb, rec_cr, mb_modes, mv_grid, cbf_grid, qp, cfg.use_deblocking)

        residual = y.astype(np.int16) - pred_full.astype(np.int16)
        mad = float(np.mean(np.abs(residual)))
        oy = y[:orig_h, :orig_w]
        ry = new_ref.y[:orig_h, :orig_w]
        info = FrameDebugInfo(
            frame_idx=idx, frame_type=ftype, qp_used=qp, bytes_used=len(chunk),
            mb_modes=mb_modes, mv_field=mv_grid.copy(),
            pred_y=pred_full if self.collect_debug else np.empty((0, 0), np.uint8),
            residual_y=residual if self.collect_debug else np.empty((0, 0), np.int16),
            pre_dbf_y=pre_dbf if self.collect_debug else np.empty((0, 0), np.uint8),
            post_dbf_y=new_ref.y,
            psnr_y=_psnr(oy, ry), ssim_y=_ssim(oy, ry) if self.collect_debug else float("nan"),
        )
        counts = Counter(int(s.mode) for s in syntax)
        fstats = dict(frame_idx=idx, frame_type=ftype, qp=qp, bytes=len(chunk), mad=mad,
                      mode_counts={MBMode(k).name: v for k, v in sorted(counts.items())}, **bit_stats)
        return chunk, info, new_ref, fstats

    # ---- MB intra (I-frame) --------------------------------------------------
    def _encode_intra_mb(self, y, cb, cr, rec_y, rec_cb, rec_cr, mb_r, mb_c, qp) -> MacroblockData:
        """Chọn I_16x16 hay I_8x8 theo J = D + lambda*R, chọn mode chroma theo SAD(Cb)+SAD(Cr)."""
        r, c, rc, cc = mb_r * 16, mb_c * 16, mb_r * 8, mb_c * 8
        lam = 0.85 * 2 ** ((qp - 12) / 3.0)
        cy = y[r : r + 16, c : c + 16]

        # Ứng viên I_16x16 (dự đoán chỉ đọc pixel ngoài MB)
        m16 = int(DEPS.select_best_intra_mode(cy, rec_y, r, c, 16)[0])
        p16 = DEPS.predict_intra_block(rec_y, r, c, 16, m16)
        q16 = DEPS.forward_4x4_quant(_blocks4(cy.astype(np.int16) - p16.astype(np.int16), MB_4X4_OFFSETS), qp, True)
        r16 = _add_clip(p16, _residual_from_q(q16, qp, MB_4X4_OFFSETS, 16))
        j16 = float(np.sum((r16.astype(np.int32) - cy) ** 2)) + lam * (1 + 2 + sum(estimate_block_bits(b) for b in q16))

        # Ứng viên I_8x8 (tái tạo tuần tự ngay trên rec_y; vùng này sẽ bị ghi đè khi tái tạo chính thức)
        modes8, q8 = [], []
        for dr, dc in SUB_8X8_OFFSETS:
            blk = cy[dr : dr + 8, dc : dc + 8]
            m = int(DEPS.select_best_intra_mode(blk, rec_y, r + dr, c + dc, 8)[0])
            p = DEPS.predict_intra_block(rec_y, r + dr, c + dc, 8, m)
            q = DEPS.forward_4x4_quant(_blocks4(blk.astype(np.int16) - p.astype(np.int16), SUB4_IN_8X8), qp, True)
            rec_y[r + dr : r + dr + 8, c + dc : c + dc + 8] = _add_clip(p, _residual_from_q(q, qp, SUB4_IN_8X8, 8))
            modes8.append(m)
            q8.append(q)
        q8 = np.concatenate(q8).astype(np.int32)
        r8 = rec_y[r : r + 16, c : c + 16]
        j8 = float(np.sum((r8.astype(np.int32) - cy) ** 2)) + lam * (1 + 8 + sum(estimate_block_bits(b) for b in q8))

        if j8 < j16:
            mode, modes_y, q_y = MBMode.I_8x8, modes8, q8
        else:
            mode, modes_y, q_y = MBMode.I_16x16, [m16], q16

        # Chroma: 1 mode chung cho Cb, Cr
        ccb, ccr = cb[rc : rc + 8, cc : cc + 8].astype(np.int32), cr[rc : rc + 8, cc : cc + 8].astype(np.int32)
        best = None
        for m in range(4):
            pcb = DEPS.predict_intra_block(rec_cb, rc, cc, 8, m)
            pcr = DEPS.predict_intra_block(rec_cr, rc, cc, 8, m)
            sad = int(np.abs(ccb - pcb).sum() + np.abs(ccr - pcr).sum())
            if best is None or sad < best[0]:
                best = (sad, m, pcb, pcr)
        _, mc, pcb, pcr = best
        q_cb = DEPS.forward_4x4_quant(_blocks4((ccb - pcb).astype(np.int16), CHROMA_4X4_OFFSETS), qp, True)
        q_cr = DEPS.forward_4x4_quant(_blocks4((ccr - pcr).astype(np.int16), CHROMA_4X4_OFFSETS), qp, True)
        empty = np.zeros((0, 0), np.uint8)
        return MacroblockData(mb_r, mb_c, mode, modes_y, mc, [], [], q_y, q_cb, q_cr, empty, empty, empty, empty)

    # ---- chuẩn hóa dữ liệu MB thành cú pháp bitstream -------------------------
    def _to_syntax(self, mb: MacroblockData, ftype, mv_grid, mb_r, mb_c) -> _MBSyntax:
        mode = MBMode(int(mb.mode))
        if ftype == "I" and mode not in (MBMode.I_16x16, MBMode.I_8x8):
            raise ValueError(f"I-frame chỉ chứa I_16x16/I_8x8, nhận {mode.name}")
        if not self.config.enable_subblock_8x8 and mode == MBMode.P_8x8:
            raise ValueError("Nhận P_8x8 trong khi enable_subblock_8x8=False")
        modes_y = [int(m) for m in mb.intra_modes_y]
        if mode in INTRA_MODES:
            expected = {MBMode.I_16x16: (1,), MBMode.I_8x8: (4,), MBMode.P_INTRA: (1, 4)}[mode]
            if len(modes_y) not in expected or not all(0 <= m <= 3 for m in modes_y) or not 0 <= int(mb.intra_mode_c) <= 3:
                raise ValueError(f"Mode intra không hợp lệ tại MB ({mb_r}, {mb_c})")
        if mode == MBMode.P_SKIP:
            z16, z4 = np.zeros((16, 16), np.int32), np.zeros((4, 16), np.int32)
            q_y, q_cb, q_cr = z16, z4, z4.copy()
        else:
            q_y, q_cb, q_cr = (clamp_levels(np.asarray(q, dtype=np.int32)).reshape(n, 16) for q, n in
                               ((mb.q_y, 16), (mb.q_cb, 4), (mb.q_cr, 4)))
        mvs, mvds = derive_motion_vectors(mode, mv_grid, mb_r, mb_c, mvs=list(mb.mv_list))
        if mode in (MBMode.P_16x16, MBMode.P_8x8) and [tuple(map(int, d)) for d in mb.mvd_list] != mvds:
            self.stats["tv2_mvd_mismatch_mbs"] += 1
        return _MBSyntax(mode, modes_y, int(mb.intra_mode_c), mvds, mvs, q_y, q_cb, q_cr)

    # ---- ghi bitstream của 1 frame ---------------------------------------------
    def _write_payload(self, ftype, syntax: list[_MBSyntax]):
        rle = []
        freq: Counter = Counter()
        for s in syntax:
            blocks = [rle_4x4(b) for b in (*s.q_y, *s.q_cb, *s.q_cr)] if s.mode != MBMode.P_SKIP else None
            rle.append(blocks)
            if blocks:
                for _, syms in blocks:
                    freq.update(syms)
        huff = CanonicalHuffmanCodec.from_frequencies(freq)
        w = BitWriter()
        huff.serialize(w, self._table_fmt)
        table_bits = w.bit_length
        coef_bits = 0
        for s, blocks in zip(syntax, rle):
            self._write_mb_header(w, ftype, s)
            if blocks is None:
                continue
            start = w.bit_length
            for cbf, syms in blocks:
                w.write_bit(cbf)
                for sym in syms:
                    huff.encode(w, sym)
            coef_bits += w.bit_length - start
        w.align_byte()
        payload = w.to_bytes()
        total = len(payload) * 8
        return payload, dict(table_bits=table_bits, coef_bits=coef_bits,
                             mb_header_bits=total - table_bits - coef_bits,
                             frame_header_bits=FRAME_HEADER_BYTES * 8, huffman_symbols=huff.num_symbols)

    def _write_mb_header(self, w: BitWriter, ftype: str, s: _MBSyntax) -> None:
        if ftype == "I":
            w.write_ue(int(s.mode))
        else:
            w.write_ue(PMODE_TO_CODE[s.mode] if self._remap else int(s.mode))
            if s.mode == MBMode.P_SKIP:
                return
            if s.mode in (MBMode.P_16x16, MBMode.P_8x8):
                for dx, dy in s.mvds:
                    w.write_se(dx)
                    w.write_se(dy)
                return
            if s.mode == MBMode.P_INTRA:
                w.write_bit(1 if len(s.intra_modes_y) == 4 else 0)
        for m in s.intra_modes_y:
            w.write_bits(m, 2)
        w.write_bits(s.intra_mode_c, 2)


# =============================================================================
# Decoder
# =============================================================================
def _read_block(reader: BitReader, huff: CanonicalHuffmanCodec) -> np.ndarray:
    out = np.zeros(16, dtype=np.int32)
    if reader.read_bit() == 0:
        return out
    pos = 0
    while True:
        sym = huff.decode(reader)
        if sym == EOB_SYMBOL:
            return out
        pos += sym >> 16
        if pos >= 16:
            raise DvidFormatError("Chuỗi RLE vượt quá 16 hệ số")
        out[pos] = (sym & 0xFFFF) - LEVEL_OFFSET
        pos += 1


class HybridVideoDecoder:
    """Giải mã độc lập: chỉ nhận bytes .dvid, trả (list[rgb_uint8], list[FrameDebugInfo]).

    Sau khi chạy: `decoded_frames` chứa (y, cb, cr) sau Deblocking của từng frame, dùng cho
    kiểm thử Zero-Drift (so với encoder.recon_frames), `header` là DvidHeader đã đọc.
    """

    def __init__(self, collect_debug: bool = True):
        self.collect_debug = collect_debug
        self.decoded_frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.header: DvidHeader | None = None
        self.stats: dict = {}

    def decode(self, data: bytes, reference_frames=None, progress=None):
        """reference_frames (tùy chọn): list RGB gốc để tính PSNR/SSIM trong FrameDebugInfo."""
        t0 = time.perf_counter()
        hdr = parse_file_header(data)
        self.header = hdr
        h, w = _pad16(hdr.orig_h), _pad16(hdr.orig_w)
        mbr, mbc = h // 16, w // 16
        fmt = TABLE_FORMAT_COMPACT if hdr.has(FLAG_COMPACT_HUFFMAN) else TABLE_FORMAT_PLAN
        remap = hdr.has(FLAG_PMODE_REMAP)
        reader = BitReader(data, start_byte=HEADER_SIZE)
        ref: _RefFrame | None = None
        frames_rgb, infos = [], []
        self.decoded_frames = []
        for idx in range(hdr.num_frames):
            ftype, qp, plen = read_frame_header(reader)
            start = reader.byte_pos
            huff = CanonicalHuffmanCodec.deserialize(reader, fmt)
            rec_y = np.zeros((h, w), dtype=np.uint8)
            rec_cb = np.zeros((h // 2, w // 2), dtype=np.uint8)
            rec_cr = np.zeros((h // 2, w // 2), dtype=np.uint8)
            mv_grid = np.zeros((mbr, mbc, 4, 2), dtype=np.int16)
            mb_modes = np.zeros((mbr, mbc), dtype=np.int32)
            cbf_grid = np.zeros((h // 4, w // 4), dtype=np.uint8)
            pred_full = np.zeros((h, w), dtype=np.uint8)
            res_full = np.zeros((h, w), dtype=np.int16)
            if ftype == "P" and ref is None:
                raise DvidFormatError("P-frame đầu tiên không có khung tham chiếu")
            for mb_r in range(mbr):
                for mb_c in range(mbc):
                    mode, modes_y, mode_c, mvds = self._read_mb_header(reader, ftype, remap)
                    mvs, _ = derive_motion_vectors(mode, mv_grid, mb_r, mb_c, mvds=mvds)
                    if mode == MBMode.P_SKIP:
                        q_y = np.zeros((16, 16), np.int32)
                        q_cb = q_cr = np.zeros((4, 16), np.int32)
                    else:
                        q_y = np.stack([_read_block(reader, huff) for _ in range(16)])
                        q_cb = np.stack([_read_block(reader, huff) for _ in range(4)])
                        q_cr = np.stack([_read_block(reader, huff) for _ in range(4)])
                    pred_y, res_y = reconstruct_macroblock(
                        mode, modes_y, mode_c, mvs, q_y, q_cb, q_cr, qp, mb_r, mb_c, rec_y, rec_cb, rec_cr, ref
                    )
                    mb_modes[mb_r, mb_c] = int(mode)
                    cbf = _cbf_from_qy(q_y)
                    for k, (dr, dc) in enumerate(MB_4X4_OFFSETS):
                        cbf_grid[(mb_r * 16 + dr) // 4, (mb_c * 16 + dc) // 4] = cbf[k]
                    if self.collect_debug:
                        sl = (slice(mb_r * 16, mb_r * 16 + 16), slice(mb_c * 16, mb_c * 16 + 16))
                        pred_full[sl] = pred_y
                        res_full[sl] = res_y
            reader.align_byte()
            if reader.byte_pos - start != plen:
                raise DvidFormatError(
                    f"Frame {idx}: đọc {reader.byte_pos - start} byte nhưng payload_byte_len = {plen}"
                )
            pre_dbf = rec_y.copy() if self.collect_debug else None
            ref = apply_loop_filter_and_store(rec_y, rec_cb, rec_cr, mb_modes, mv_grid, cbf_grid, qp,
                                              hdr.has(FLAG_DEBLOCKING))
            self.decoded_frames.append((ref.y, ref.cb, ref.cr))
            rgb = DEPS.ycbcr420_to_rgb(ref.y, ref.cb, ref.cr, hdr.orig_h, hdr.orig_w)
            frames_rgb.append(rgb)
            psnr = ssim = float("nan")
            if reference_frames is not None and idx < len(reference_frames):
                oy = DEPS.rgb_to_ycbcr420(reference_frames[idx])[0][: hdr.orig_h, : hdr.orig_w]
                ry = ref.y[: hdr.orig_h, : hdr.orig_w]
                psnr, ssim = _psnr(oy, ry), _ssim(oy, ry)
            empty8, empty16 = np.empty((0, 0), np.uint8), np.empty((0, 0), np.int16)
            infos.append(FrameDebugInfo(
                frame_idx=idx, frame_type=ftype, qp_used=qp, bytes_used=FRAME_HEADER_BYTES + plen,
                mb_modes=mb_modes, mv_field=mv_grid,
                pred_y=pred_full if self.collect_debug else empty8,
                residual_y=res_full if self.collect_debug else empty16,
                pre_dbf_y=pre_dbf if self.collect_debug else empty8,
                post_dbf_y=ref.y, psnr_y=psnr, ssim_y=ssim,
            ))
            if progress:
                progress(idx + 1, hdr.num_frames)
        if reader.bits_left:
            raise DvidFormatError(f"Còn thừa {reader.bits_left // 8} byte sau frame cuối")
        self.stats = {"decode_seconds": time.perf_counter() - t0}
        return frames_rgb, infos

    @staticmethod
    def _read_mb_header(reader: BitReader, ftype: str, remap: bool):
        code = reader.read_ue()
        if ftype == "I":
            if code not in (0, 1):
                raise DvidFormatError(f"Mode MB không hợp lệ trong I-frame: {code}")
            mode = MBMode(code)
        else:
            try:
                mode = CODE_TO_PMODE[code] if remap else MBMode(code)
            except (KeyError, ValueError):
                raise DvidFormatError(f"Mode MB không hợp lệ trong P-frame: {code}") from None
        mvds = []
        if mode == MBMode.P_SKIP:
            return mode, [], 0, mvds
        if mode in (MBMode.P_16x16, MBMode.P_8x8):
            for _ in range(4 if mode == MBMode.P_8x8 else 1):
                mvds.append((reader.read_se(), reader.read_se()))
            return mode, [], 0, mvds
        n_modes = 4 if mode == MBMode.I_8x8 else 1
        if mode == MBMode.P_INTRA:
            n_modes = 4 if reader.read_bit() else 1
        modes_y = [reader.read_bits(2) for _ in range(n_modes)]
        return mode, modes_y, reader.read_bits(2), mvds
