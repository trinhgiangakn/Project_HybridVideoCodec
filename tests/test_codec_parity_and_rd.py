"""[Cả nhóm] Kiểm thử Zero-Drift 100% Encoder-Decoder và Rate-Distortion.

Chạy mã hóa rồi giải mã độc lập chuỗi 12 frame (có chuyển cảnh giả lập) qua các tổ hợp cấu hình.
"""
import itertools
from dataclasses import replace

import numpy as np
import pytest

from hvc.bitstream import DvidFormatError
from hvc.codec import DEPS, STUBBED_MODULES, HybridVideoDecoder, HybridVideoEncoder
from hvc.types import CodecConfig, MBMode

BASE = CodecConfig(qp=28, gop_size=15, search_range=8, fps=30.0, target_bitrate_kbps=150.0)


def _roundtrip(frames, cfg, profile="optimized"):
    enc = HybridVideoEncoder(cfg, bitstream_profile=profile)
    data, enc_infos = enc.encode(frames)
    dec = HybridVideoDecoder()
    rgb, dec_infos = dec.decode(data)
    return enc, dec, data, enc_infos, dec_infos, rgb


def _assert_parity(enc, dec):
    assert len(enc.recon_frames) == len(dec.decoded_frames)
    for i, (e, d) in enumerate(zip(enc.recon_frames, dec.decoded_frames)):
        for name, a, b in zip(("Y", "Cb", "Cr"), e, d):
            assert a.dtype == np.uint8 and b.dtype == np.uint8
            assert np.array_equal(a, b), f"Drift tại frame {i}, kênh {name}"


COMBOS = list(itertools.product(["full", "diamond", "fft"], [True, False], [True, False], ["cqp", "cbr"]))


@pytest.mark.parametrize("me_algo,halfpel,deblock,rc", COMBOS)
def test_zero_drift_all_config_combinations(test_sequence, me_algo, halfpel, deblock, rc):
    cfg = replace(BASE, me_algo=me_algo, use_halfpel=halfpel, use_deblocking=deblock, rate_control=rc)
    enc, dec, data, enc_infos, dec_infos, rgb = _roundtrip(test_sequence, cfg)
    _assert_parity(enc, dec)
    h, w = test_sequence[0].shape[:2]
    assert all(f.shape == (h, w, 3) and f.dtype == np.uint8 for f in rgb)
    assert [i.frame_type for i in enc_infos] == [i.frame_type for i in dec_infos]
    assert [i.bytes_used for i in enc_infos] == [i.bytes_used for i in dec_infos]
    for e, d in zip(enc_infos, dec_infos):
        assert np.array_equal(e.mb_modes, d.mb_modes) and np.array_equal(e.mv_field, d.mv_field)
        assert np.array_equal(e.pre_dbf_y, d.pre_dbf_y) and np.array_equal(e.pred_y, d.pred_y)


@pytest.mark.parametrize("profile", ["plan", "optimized"])
@pytest.mark.parametrize("sub8", [True, False])
def test_zero_drift_both_bitstream_profiles(test_sequence, profile, sub8):
    cfg = replace(BASE, enable_subblock_8x8=sub8)
    enc, dec, *_ = _roundtrip(test_sequence, cfg, profile)
    _assert_parity(enc, dec)
    if not sub8:
        assert all(MBMode.P_8x8.name not in f["mode_counts"] for f in enc.stats["frames"])


def test_scene_change_inserts_adaptive_iframe(test_sequence):
    _, _, _, infos, _, _ = _roundtrip(test_sequence, replace(BASE, use_scene_detect=True))
    types = "".join(i.frame_type for i in infos)
    assert types[0] == "I" and types[6] == "I" and types.count("I") == 2
    _, _, _, infos, _, _ = _roundtrip(test_sequence, replace(BASE, use_scene_detect=False))
    assert "".join(i.frame_type for i in infos)[1:].count("I") == 0


def test_gop_structure(test_sequence):
    _, _, _, infos, _, _ = _roundtrip(test_sequence, replace(BASE, gop_size=4, use_scene_detect=False))
    assert "".join(i.frame_type for i in infos) == "IPPPIPPPIPPP"


def test_p_frames_cheaper_than_i_frames_and_quality(test_sequence):
    enc, _, _, infos, _, _ = _roundtrip(test_sequence, BASE)
    i_bytes = np.mean([i.bytes_used for i in infos if i.frame_type == "I"])
    p_bytes = np.mean([i.bytes_used for i in infos if i.frame_type == "P"])
    assert p_bytes < 0.5 * i_bytes
    assert min(i.psnr_y for i in infos) > 30.0
    assert enc.stats["tv2_rec_mismatch_mbs"] == 0


def _random_mb_chooser(seed):
    """Giả lập một mode_decision 'tùy tiện': mọi loại MB, MV/hệ số ngẫu nhiên, rec/mvd SAI cố ý.

    Dùng để kiểm tra codec vẫn khớp bit tuyệt đối dù TV2 trả rec/mvd không nhất quán,
    và mọi nhánh cú pháp (P_INTRA 16x16 và 8x8, I_16x16/I_8x8 trong P-frame) đều giải mã được.
    """
    from hvc.types import MacroblockData

    rng = np.random.default_rng(seed)
    modes = [MBMode.P_SKIP, MBMode.P_16x16, MBMode.P_8x8, MBMode.P_INTRA, MBMode.I_16x16, MBMode.I_8x8]

    def coeffs(n):
        q = np.zeros((n, 16), np.int32)
        mask = rng.random((n, 16)) < 0.08
        q[mask] = rng.integers(-6, 7, size=mask.sum())
        return q

    def chooser(cur_y, cur_cb, cur_cr, ref_planes, ref_cb, ref_cr, rec_y, rec_cb, rec_cr, mv_grid, mb_r, mb_c, qp, config):
        mode = modes[int(rng.integers(0, len(modes)))]
        n_mv = {MBMode.P_16x16: 1, MBMode.P_8x8: 4}.get(mode, 0)
        mvs = [tuple(int(v) for v in rng.integers(-20, 21, size=2)) for _ in range(n_mv)]
        n_intra = {MBMode.I_16x16: 1, MBMode.I_8x8: 4, MBMode.P_INTRA: int(rng.choice([1, 4]))}.get(mode, 0)
        junk = rng.integers(0, 256, size=(16, 16), dtype=np.uint8)  # rec sai cố ý
        mv_grid[mb_r, mb_c] = 99  # ghi bậy vào mv_grid cố ý
        return MacroblockData(
            mb_r, mb_c, mode, [int(v) for v in rng.integers(0, 4, size=n_intra)], int(rng.integers(0, 4)),
            [(7, -7)] * n_mv, mvs, coeffs(16), coeffs(4), coeffs(4), junk, junk[:8, :8], junk[:8, :8], junk,
        )

    return chooser


@pytest.mark.parametrize("profile", ["plan", "optimized"])
def test_zero_drift_with_inconsistent_mode_decision(test_sequence, monkeypatch, profile):
    monkeypatch.setattr(DEPS, "choose_p_macroblock_mode", _random_mb_chooser(1))
    enc, dec, *_ = _roundtrip(test_sequence[:6], replace(BASE, use_scene_detect=False), profile)
    _assert_parity(enc, dec)
    assert enc.stats["tv2_rec_mismatch_mbs"] > 0 and enc.stats["tv2_mvd_mismatch_mbs"] > 0
    seen = set().union(*(f["mode_counts"] for f in enc.stats["frames"][1:]))
    assert seen == {m.name for m in MBMode}


def test_corrupted_file_is_rejected(test_sequence):
    _, _, data, *_ = _roundtrip(test_sequence[:3], BASE)
    bad = bytearray(data)
    bad[len(bad) // 2] ^= 0x10
    with pytest.raises(DvidFormatError):
        HybridVideoDecoder().decode(bytes(bad))
    with pytest.raises(DvidFormatError):
        HybridVideoDecoder().decode(data[:-1])


# ----------------------------------------------------------------------------
# Rate-Distortion
# ----------------------------------------------------------------------------
def _y_psnr(orig_rgb, rec_rgb):
    a = DEPS.rgb_to_ycbcr420(orig_rgb)[0].astype(np.float64)
    b = DEPS.rgb_to_ycbcr420(rec_rgb)[0].astype(np.float64)
    h, w = orig_rgb.shape[:2]
    mse = np.mean((a[:h, :w] - b[:h, :w]) ** 2)
    return 10 * np.log10(255**2 / mse)


def test_rd_beats_mjpeg_bd_rate(test_sequence):
    """Ở cùng PSNR, .dvid phải tốn ít bit hơn MJPEG (BD-Rate < 0)."""
    from hvc.color_io import rgb_to_ycbcr420
    from hvc.metrics import compute_bd_rate, compute_bd_rate_and_bd_psnr
    from hvc.mjpeg_baseline import encode_mjpeg

    n, fps = len(test_sequence), BASE.fps
    h, w = test_sequence[0].shape[:2]
    ycc = [rgb_to_ycbcr420(f) for f in test_sequence]
    hyb_rate, hyb_psnr, jpg_rate, jpg_psnr = [], [], [], []
    for qp in (20, 26, 32, 38):
        _, _, data, _, _, rgb = _roundtrip(test_sequence, replace(BASE, qp=qp))
        hyb_rate.append(len(data) * 8 * fps / n / 1000)
        hyb_psnr.append(np.mean([_y_psnr(o, r) for o, r in zip(test_sequence, rgb)]))
    for q in (15, 35, 60, 85):
        data, rec, _ = encode_mjpeg(ycc, quality=q, orig_shape=(h, w))
        jpg_rate.append(len(data) * 8 * fps / n / 1000)
        jpg_psnr.append(np.mean([_y_psnr(o, r) for o, r in zip(test_sequence, rec)]))
    try:
        bd_rate, bd_psnr = compute_bd_rate_and_bd_psnr(jpg_rate, jpg_psnr, hyb_rate, hyb_psnr)
        assert bd_rate < 0 and bd_psnr > 0, f"BD-Rate {bd_rate:.1f}%, BD-PSNR {bd_psnr:.2f} dB"
    except ValueError:
        bd_rate = compute_bd_rate(jpg_rate, jpg_psnr, hyb_rate, hyb_psnr)
        assert bd_rate < 0, f"BD-Rate {bd_rate:.1f}%"


@pytest.mark.skipif("rate_control" in STUBBED_MODULES, reason="Cần hvc/rate_control.py thật của TV2")
def test_cbr_bitrate_within_15_percent():
    from tests.conftest import make_test_sequence

    frames = make_test_sequence(n=30, cut=100)
    cfg = replace(BASE, rate_control="cbr", target_bitrate_kbps=120.0, gop_size=15)
    _, _, data, *_ = _roundtrip(frames, cfg)
    kbps = len(data) * 8 * cfg.fps / len(frames) / 1000
    assert abs(kbps - cfg.target_bitrate_kbps) / cfg.target_bitrate_kbps <= 0.15
