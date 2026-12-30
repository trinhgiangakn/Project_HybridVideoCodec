"""Đối chứng hiệu quả nén R--D giữa Hybrid ``.dvid``, ``MJP8`` và ``libjpeg`` (Pillow 4:2:0).

Kịch bản này tái sử dụng trực tiếp :func:`hvc.benchmark.run_sequence_benchmark`
để đo bộ mã hóa Hybrid ``.dvid`` và mô hình đối chứng nội bộ ``MJP8``, đồng thời
đo thêm chuẩn JPEG thương mại ``libjpeg`` thông qua Pillow ở cả hai chế độ bảng
Huffman chuẩn (``optimize=False``) và tối ưu (``optimize=True``) trên cùng số khung
và cùng dải ``quality`` để kiểm chứng chênh lệch thực tế của BD-Rate / BD-PSNR.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image

# Bảo đảm thư mục gốc dự án nằm trong sys.path khi chạy độc lập.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from hvc.benchmark import (
    DEFAULT_CIF_SEQUENCES,
    DEFAULT_HYBRID_QPS,
    DEFAULT_MJPEG_QUALITIES,
    run_sequence_benchmark,
)
from hvc.color_io import rgb_to_ycbcr420
from hvc.data_utils import download_cif_sequence, load_video_frames
from hvc.metrics import (
    compute_bd_rate,
    compute_bd_rate_and_bd_psnr,
    compute_bitrate_kbps,
    compute_yuv_psnr,
)
from hvc.types import CodecConfig

DEFAULT_DATA_DIR = _PROJECT_ROOT / "data"
DEFAULT_OUT_JSON = _PROJECT_ROOT / "results" / "libjpeg_comparison.json"


def _resolve_sequence_path(
    name: str,
    data_dir: Path,
    auto_download: bool,
) -> Path:
    """Tìm tệp chuỗi video CIF ``.y4m`` hoặc ``.yuv`` trong thư mục dữ liệu.

    Args:
        name: Tên ngắn của chuỗi CIF (ví dụ ``"foreman"``).
        data_dir: Thư mục chứa dữ liệu video.
        auto_download: Tự động tải chuỗi từ mạng nếu chưa có sẵn trên đĩa.

    Returns:
        Đường dẫn tới tệp video hợp lệ.

    Raises:
        FileNotFoundError: Nếu không tìm thấy tệp và không bật ``auto_download``.
    """
    for ext in (".y4m", ".yuv"):
        candidate = data_dir / f"{name}_cif{ext}"
        if candidate.exists():
            return candidate
    if auto_download:
        return download_cif_sequence(name, out_dir=data_dir)
    raise FileNotFoundError(
        f"Không tìm thấy chuỗi '{name}' trong {data_dir}. "
        "Hãy truyền --auto-download để tải tự động."
    )


def _measure_libjpeg_points(
    frames_rgb: Sequence[np.ndarray],
    orig_ycbcr: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    fps: float,
    qualities: Sequence[int],
    optimize: bool,
) -> list[dict[str, float | int | bool]]:
    """Mã hóa và giải mã từng khung bằng Pillow ``libjpeg`` (4:2:0) qua nhiều mức chất lượng.

    Args:
        frames_rgb: Danh sách khung hình RGB gốc kiểu ``uint8``.
        orig_ycbcr: Danh sách bộ ``(y, cb, cr)`` gốc tương ứng để tính PSNR chính xác.
        fps: Tốc độ khung hình (khung/giây).
        qualities: Dải hệ số chất lượng JPEG cần quét.
        optimize: ``True`` bật tối ưu hóa bảng Huffman hai lượt của ``libjpeg``.

    Returns:
        Danh sách từ điển chứa ``quality``, ``total_bytes``, ``bitrate_kbps``,
        ``psnr_y`` và ``psnr_yuv`` cho từng mức chất lượng.
    """
    num_frames = len(frames_rgb)
    points: list[dict[str, float | int | bool]] = []

    for q in qualities:
        total_bytes = 0
        psnr_y_list: list[float] = []
        psnr_yuv_list: list[float] = []

        for frame_rgb, orig_planes in zip(frames_rgb, orig_ycbcr):
            buf = io.BytesIO()
            # subsampling=2 tương ứng chroma 4:2:0, khớp với cả MJPEG MJP8 và Hybrid .dvid.
            Image.fromarray(frame_rgb).save(
                buf,
                format="JPEG",
                quality=int(q),
                subsampling=2,
                optimize=optimize,
            )
            total_bytes += buf.tell()
            buf.seek(0)
            rec_rgb = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
            rec_planes = rgb_to_ycbcr420(rec_rgb)
            scores = compute_yuv_psnr(orig_planes, rec_planes)
            psnr_y_list.append(scores["psnr_y"])
            psnr_yuv_list.append(scores["psnr_yuv"])

        points.append(
            {
                "quality": int(q),
                "optimize": optimize,
                "total_bytes": int(total_bytes),
                "bitrate_kbps": compute_bitrate_kbps(total_bytes, num_frames, fps),
                "psnr_y": float(np.mean(psnr_y_list)),
                "psnr_yuv": float(np.mean(psnr_yuv_list)),
            }
        )
    return points


def _safe_bd_metrics(
    rates_ref: Sequence[float],
    psnrs_ref_y: Sequence[float],
    psnrs_ref_yuv: Sequence[float],
    rates_test: Sequence[float],
    psnrs_test_y: Sequence[float],
    psnrs_test_yuv: Sequence[float],
) -> dict[str, float | None]:
    """Tính an toàn các chỉ số BD-Rate và BD-PSNR (trả ``None`` nếu thiếu vùng giao bitrate).

    Args:
        rates_ref: Chuỗi bitrate tham chiếu (kbps).
        psnrs_ref_y: Chuỗi PSNR-Y tham chiếu (dB).
        psnrs_ref_yuv: Chuỗi PSNR-YUV tham chiếu (dB).
        rates_test: Chuỗi bitrate bộ mã hóa cần đánh giá (kbps).
        psnrs_test_y: Chuỗi PSNR-Y bộ mã hóa cần đánh giá (dB).
        psnrs_test_yuv: Chuỗi PSNR-YUV bộ mã hóa cần đánh giá (dB).

    Returns:
        Từ điển gồm ``bd_rate_y_pct``, ``bd_psnr_y_db``, ``bd_rate_yuv_pct`` và ``bd_psnr_yuv_db``.
    """
    bd_rate_y: float | None = None
    bd_psnr_y: float | None = None
    bd_rate_yuv: float | None = None
    bd_psnr_yuv: float | None = None

    try:
        bd_rate_y, bd_psnr_y = compute_bd_rate_and_bd_psnr(
            rates_ref, psnrs_ref_y, rates_test, psnrs_test_y
        )
    except ValueError:
        try:
            bd_rate_y = compute_bd_rate(rates_ref, psnrs_ref_y, rates_test, psnrs_test_y)
        except ValueError:
            pass

    try:
        bd_rate_yuv, bd_psnr_yuv = compute_bd_rate_and_bd_psnr(
            rates_ref, psnrs_ref_yuv, rates_test, psnrs_test_yuv
        )
    except ValueError:
        try:
            bd_rate_yuv = compute_bd_rate(rates_ref, psnrs_ref_yuv, rates_test, psnrs_test_yuv)
        except ValueError:
            pass

    return {
        "bd_rate_y_pct": bd_rate_y,
        "bd_psnr_y_db": bd_psnr_y,
        "bd_rate_yuv_pct": bd_rate_yuv,
        "bd_psnr_yuv_db": bd_psnr_yuv,
    }


def _fmt_pct(value: float | None) -> str:
    """Định dạng phần trăm BD-Rate hoặc trả ``N/A`` khi thiếu giá trị.

    Args:
        value: Giá trị BD-Rate (%) hoặc ``None``.

    Returns:
        Chuỗi hiển thị gọn gàng.
    """
    return f"{value:+.2f}%" if value is not None else "N/A"


def _fmt_db(value: float | None) -> str:
    """Định dạng độ lợi BD-PSNR (dB) hoặc trả ``N/A`` khi thiếu giá trị.

    Args:
        value: Giá trị BD-PSNR (dB) hoặc ``None``.

    Returns:
        Chuỗi hiển thị gọn gàng.
    """
    return f"{value:+.2f} dB" if value is not None else "N/A"


def _build_parser() -> argparse.ArgumentParser:
    """Khởi tạo bộ phân tích tham số dòng lệnh cho kịch bản đối chứng ``libjpeg``.

    Returns:
        Đối tượng :class:`argparse.ArgumentParser` đã cấu hình đầy đủ tùy chọn.
    """
    parser = argparse.ArgumentParser(
        description="Đối chứng R-D giữa Hybrid .dvid, MJPEG MJP8 và libjpeg (Pillow 4:2:0)."
    )
    parser.add_argument("--sequences", nargs="+", default=list(DEFAULT_CIF_SEQUENCES))
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--max-frames", type=int, default=15)
    parser.add_argument("--gop-size", type=int, default=15)
    parser.add_argument("--qps", nargs="+", type=int, default=list(DEFAULT_HYBRID_QPS))
    parser.add_argument("--qualities", nargs="+", type=int, default=list(DEFAULT_MJPEG_QUALITIES))
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--auto-download", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Thực thi phép đo đối chứng trên các chuỗi CIF, lưu JSON và in bảng tóm tắt.

    Args:
        argv: Danh sách đối số dòng lệnh tùy chọn (mặc định đọc ``sys.argv``).

    Returns:
        Mã thoát tiến trình (``0`` khi hoàn tất).
    """
    args = _build_parser().parse_args(argv)
    base_cfg = CodecConfig(
        gop_size=args.gop_size,
        me_algo="diamond",
        search_range=16,
        use_halfpel=True,
        use_deblocking=True,
        use_scene_detect=True,
        enable_subblock_8x8=True,
    )

    records: list[dict[str, Any]] = []
    for seq_name in args.sequences:
        seq_path = _resolve_sequence_path(seq_name, args.data_dir, args.auto_download)
        frames_rgb, fps = load_video_frames(seq_path, max_frames=args.max_frames)
        orig_ycbcr = [rgb_to_ycbcr420(f) for f in frames_rgb]

        res = run_sequence_benchmark(
            sequence_name=seq_name,
            frames_rgb=frames_rgb,
            fps=fps,
            hybrid_qps=args.qps,
            mjpeg_qualities=args.qualities,
            base_config=base_cfg,
        )
        lib_std = _measure_libjpeg_points(frames_rgb, orig_ycbcr, fps, args.qualities, optimize=False)
        lib_opt = _measure_libjpeg_points(frames_rgb, orig_ycbcr, fps, args.qualities, optimize=True)

        hyb_rates = [p.bitrate_kbps for p in res.hybrid_points]
        hyb_py = [p.psnr_y for p in res.hybrid_points]
        hyb_pyuv = [p.psnr_yuv for p in res.hybrid_points]

        bd_mjp8 = _safe_bd_metrics(
            [p.bitrate_kbps for p in res.mjpeg_points],
            [p.psnr_y for p in res.mjpeg_points],
            [p.psnr_yuv for p in res.mjpeg_points],
            hyb_rates,
            hyb_py,
            hyb_pyuv,
        )
        bd_std = _safe_bd_metrics(
            [float(p["bitrate_kbps"]) for p in lib_std],
            [float(p["psnr_y"]) for p in lib_std],
            [float(p["psnr_yuv"]) for p in lib_std],
            hyb_rates,
            hyb_py,
            hyb_pyuv,
        )
        bd_opt = _safe_bd_metrics(
            [float(p["bitrate_kbps"]) for p in lib_opt],
            [float(p["psnr_y"]) for p in lib_opt],
            [float(p["psnr_yuv"]) for p in lib_opt],
            hyb_rates,
            hyb_py,
            hyb_pyuv,
        )

        rec = {
            "sequence": seq_name,
            "num_frames": res.num_frames,
            "fps": res.fps,
            "width": res.width,
            "height": res.height,
            "qps": list(args.qps),
            "qualities": list(args.qualities),
            "dpb_parity_all_ok": all(bool(p.dpb_parity_ok) for p in res.hybrid_points),
            "bd_vs_mjp8": bd_mjp8,
            "bd_vs_libjpeg_std": bd_std,
            "bd_vs_libjpeg_opt": bd_opt,
            "hybrid_points": [
                {
                    "qp": p.param_value,
                    "bitrate_kbps": p.bitrate_kbps,
                    "psnr_y": p.psnr_y,
                    "psnr_yuv": p.psnr_yuv,
                }
                for p in res.hybrid_points
            ],
            "mjp8_points": [
                {
                    "quality": p.param_value,
                    "bitrate_kbps": p.bitrate_kbps,
                    "psnr_y": p.psnr_y,
                    "psnr_yuv": p.psnr_yuv,
                }
                for p in res.mjpeg_points
            ],
            "libjpeg_std_points": lib_std,
            "libjpeg_opt_points": lib_opt,
        }
        records.append(rec)
        print(
            f"{seq_name:10s} ({res.num_frames}f): "
            f"vs MJP8={_fmt_pct(bd_mjp8['bd_rate_y_pct'])} ({_fmt_db(bd_mjp8['bd_psnr_y_db'])}) | "
            f"vs libjpeg(std)={_fmt_pct(bd_std['bd_rate_y_pct'])} ({_fmt_db(bd_std['bd_psnr_y_db'])}) | "
            f"vs libjpeg(opt)={_fmt_pct(bd_opt['bd_rate_y_pct'])} ({_fmt_db(bd_opt['bd_psnr_y_db'])})"
        )

    def _mean(key: str, metric: str) -> float | None:
        """Tính trung bình các giá trị hợp lệ của một chỉ số BD trên danh sách chuỗi.

        Args:
            key: Tên nhánh đối chứng (``"bd_vs_mjp8"``, ``"bd_vs_libjpeg_std"`` hoặc ``"bd_vs_libjpeg_opt"``).
            metric: Tên chỉ số trong từ điển BD.

        Returns:
            Giá trị trung bình hoặc ``None`` nếu không có phần tử hợp lệ nào.
        """
        vals = [float(r[key][metric]) for r in records if r[key][metric] is not None]
        return float(np.mean(vals)) if vals else None

    summary = {
        "max_frames": args.max_frames,
        "gop_size": args.gop_size,
        "qps": list(args.qps),
        "qualities": list(args.qualities),
        "average": {
            "bd_vs_mjp8": {
                m: _mean("bd_vs_mjp8", m)
                for m in ("bd_rate_y_pct", "bd_psnr_y_db", "bd_rate_yuv_pct", "bd_psnr_yuv_db")
            },
            "bd_vs_libjpeg_std": {
                m: _mean("bd_vs_libjpeg_std", m)
                for m in ("bd_rate_y_pct", "bd_psnr_y_db", "bd_rate_yuv_pct", "bd_psnr_yuv_db")
            },
            "bd_vs_libjpeg_opt": {
                m: _mean("bd_vs_libjpeg_opt", m)
                for m in ("bd_rate_y_pct", "bd_psnr_y_db", "bd_rate_yuv_pct", "bd_psnr_yuv_db")
            },
        },
        "sequences": records,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    avg = summary["average"]
    print(
        f"AVERAGE    ({args.max_frames}f): "
        f"vs MJP8={_fmt_pct(avg['bd_vs_mjp8']['bd_rate_y_pct'])} ({_fmt_db(avg['bd_vs_mjp8']['bd_psnr_y_db'])}) | "
        f"vs libjpeg(std)={_fmt_pct(avg['bd_vs_libjpeg_std']['bd_rate_y_pct'])} ({_fmt_db(avg['bd_vs_libjpeg_std']['bd_psnr_y_db'])}) | "
        f"vs libjpeg(opt)={_fmt_pct(avg['bd_vs_libjpeg_opt']['bd_rate_y_pct'])} ({_fmt_db(avg['bd_vs_libjpeg_opt']['bd_psnr_y_db'])})"
    )
    print(f"Saved: {args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
