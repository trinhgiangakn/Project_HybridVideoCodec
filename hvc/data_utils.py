"""Tiện ích tải dữ liệu video chuẩn CIF, đọc tệp YUV/Y4M/MP4 và chuẩn hóa khung hình."""

from __future__ import annotations

from pathlib import Path
from typing import Optional
import urllib.request

import cv2
import numpy as np

from hvc.color_io import rgb_to_ycbcr420, ycbcr420_to_rgb

CIF_WIDTH: int = 352
CIF_HEIGHT: int = 288

CIF_SEQUENCES: dict[str, str] = {
    "foreman": "https://media.xiph.org/video/derf/y4m/foreman_cif.y4m",
    "akiyo": "https://media.xiph.org/video/derf/y4m/akiyo_cif.y4m",
    "mobile": "https://media.xiph.org/video/derf/y4m/mobile_cif.y4m",
    "coastguard": "https://media.xiph.org/video/derf/y4m/coastguard_cif.y4m",
}

_SUPPORTED_Y4M_CHROMA = {"420", "420jpeg", "420paldv", "420mpeg2"}
_CONTAINER_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def resize_frame_for_codec(
    frame_rgb: np.ndarray,
    max_height: int = 480,
    align: int = 16,
) -> np.ndarray:
    """Chuẩn hóa kích thước khung hình RGB về chiều cao <= ``max_height`` và chia hết cho ``align``.

    Args:
        frame_rgb: Khung hình RGB ``(H, W, 3)`` kiểu ``uint8``.
        max_height: Chiều cao tối đa cho phép (mặc định ``480``).
        align: Bội số căn chỉnh chiều cao và chiều rộng (mặc định ``16``).

    Returns:
        Khung hình RGB ``(H_new, W_new, 3)`` kiểu ``uint8`` dạng contiguous.

    Raises:
        ValueError: Nếu ảnh đầu vào không hợp lệ hoặc ``max_height < align``.
    """
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise ValueError(f"Khung hình phải có shape (H, W, 3), nhận được {frame_rgb.shape}.")
    if align <= 0 or max_height < align:
        raise ValueError(f"Tham số không hợp lệ: max_height={max_height}, align={align}.")

    h, w = frame_rgb.shape[:2]
    scale = min(1.0, max_height / float(h))

    target_h = int((h * scale) // align) * align
    target_w = int(round((w * scale) / align)) * align
    target_h = max(align, min(target_h, (max_height // align) * align))
    target_w = max(align, target_w)

    if target_h == h and target_w == w:
        return np.ascontiguousarray(frame_rgb.astype(np.uint8, copy=False))

    interp = cv2.INTER_AREA if (target_h < h or target_w < w) else cv2.INTER_LINEAR
    resized = cv2.resize(frame_rgb, (target_w, target_h), interpolation=interp)
    return np.ascontiguousarray(resized.astype(np.uint8, copy=False))


def _parse_y4m_header(header_line: bytes) -> tuple[int, int, float]:
    """Phân tích dòng header chuẩn YUV4MPEG2 để lấy chiều rộng, chiều cao và fps.

    Args:
        header_line: Dòng byte đầu tiên của tệp ``.y4m``.

    Returns:
        Bộ ba ``(width, height, fps)``.

    Raises:
        ValueError: Nếu thiếu header ``YUV4MPEG2``, sai kích thước hoặc khác định dạng 4:2:0.
    """
    tokens = header_line.decode("ascii").strip().split()
    if not tokens or tokens[0] != "YUV4MPEG2":
        raise ValueError("Tệp không có header chuẩn YUV4MPEG2.")

    width = 0
    height = 0
    fps = 30.0
    chroma = "420"

    for tok in tokens[1:]:
        tag, val = tok[:1], tok[1:]
        if tag == "W":
            width = int(val)
        elif tag == "H":
            height = int(val)
        elif tag == "F" and ":" in val:
            num_s, den_s = val.split(":", 1)
            den = float(den_s)
            if den > 0:
                fps = float(num_s) / den
        elif tag == "C":
            chroma = val.lower()

    if width <= 0 or height <= 0:
        raise ValueError(f"Header Y4M thiếu kích thước hợp lệ: W={width}, H={height}.")
    if chroma not in _SUPPORTED_Y4M_CHROMA:
        raise ValueError(f"Chỉ hỗ trợ Y4M 4:2:0, nhận được C{chroma}.")
    return width, height, fps


def read_y4m_frames(
    path: str | Path,
    max_frames: Optional[int] = None,
) -> tuple[list[np.ndarray], float]:
    """Đọc tệp video YUV4MPEG2 (.y4m) thành danh sách khung hình RGB ``uint8`` và tốc độ khung hình.

    Args:
        path: Đường dẫn tới tệp ``.y4m``.
        max_frames: Số khung hình tối đa cần đọc (``None`` để đọc toàn bộ).

    Returns:
        Bộ ``(frames_rgb, fps)``, trong đó mỗi phần tử có shape ``(H, W, 3)`` kiểu ``uint8``.

    Raises:
        ValueError: Nếu header sai chuẩn hoặc dấu ``FRAME`` trong tệp không hợp lệ.
    """
    file_path = Path(path)
    frames: list[np.ndarray] = []

    with file_path.open("rb") as f:
        header_line = f.readline()
        width, height, fps = _parse_y4m_header(header_line)
        y_size = width * height
        c_h, c_w = height // 2, width // 2
        c_size = c_h * c_w
        frame_bytes = y_size + 2 * c_size

        while max_frames is None or len(frames) < max_frames:
            marker = f.readline()
            if not marker:
                break
            if not marker.startswith(b"FRAME"):
                raise ValueError(f"Dấu khung hình Y4M không hợp lệ tại khung {len(frames)}.")

            raw = f.read(frame_bytes)
            if len(raw) < frame_bytes:
                break

            buf = np.frombuffer(raw, dtype=np.uint8)
            y = buf[:y_size].reshape((height, width))
            cb = buf[y_size : y_size + c_size].reshape((c_h, c_w))
            cr = buf[y_size + c_size :].reshape((c_h, c_w))
            frames.append(ycbcr420_to_rgb(y, cb, cr, orig_h=height, orig_w=width))

    return frames, fps


def read_yuv420_frames(
    path: str | Path,
    width: int = CIF_WIDTH,
    height: int = CIF_HEIGHT,
    max_frames: Optional[int] = None,
) -> list[np.ndarray]:
    """Đọc tệp YUV planar thô (``yuv420p``) thành danh sách khung hình RGB ``uint8``.

    Args:
        path: Đường dẫn tới tệp ``.yuv``.
        width: Chiều rộng khung hình (phải chẵn, mặc định ``352``).
        height: Chiều cao khung hình (phải chẵn, mặc định ``288``).
        max_frames: Số khung hình tối đa cần đọc.

    Returns:
        Danh sách các mảng RGB ``(height, width, 3)`` kiểu ``uint8``.

    Raises:
        ValueError: Nếu kích thước không chẵn hoặc tệp không đủ dữ liệu cho 1 khung hình.
    """
    if width <= 0 or height <= 0 or width % 2 != 0 or height % 2 != 0:
        raise ValueError(f"Kích thước YUV420p phải dương và chẵn, nhận được {width}x{height}.")

    file_path = Path(path)
    y_size = width * height
    c_h, c_w = height // 2, width // 2
    c_size = c_h * c_w
    frame_bytes = y_size + 2 * c_size

    frames: list[np.ndarray] = []
    with file_path.open("rb") as f:
        while max_frames is None or len(frames) < max_frames:
            raw = f.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            buf = np.frombuffer(raw, dtype=np.uint8)
            y = buf[:y_size].reshape((height, width))
            cb = buf[y_size : y_size + c_size].reshape((c_h, c_w))
            cr = buf[y_size + c_size :].reshape((c_h, c_w))
            frames.append(ycbcr420_to_rgb(y, cb, cr, orig_h=height, orig_w=width))

    if not frames:
        raise ValueError(f"Tệp {file_path} không chứa đủ dữ liệu cho một khung hình {width}x{height}.")
    return frames


def save_yuv420_frames(
    path: str | Path,
    frames_rgb: list[np.ndarray],
) -> tuple[int, int]:
    """Lưu danh sách khung hình RGB thành tệp ``yuv420p`` thô (đã đệm bội số 16).

    Args:
        path: Đường dẫn tệp ``.yuv`` đầu ra.
        frames_rgb: Danh sách khung hình RGB ``uint8``.

    Returns:
        Bộ ``(width_padded, height_padded)`` thực tế được ghi xuống đĩa.

    Raises:
        ValueError: Nếu ``frames_rgb`` rỗng.
    """
    if not frames_rgb:
        raise ValueError("Danh sách frames_rgb không được rỗng.")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    saved_w = 0
    saved_h = 0
    with out_path.open("wb") as f:
        for frame in frames_rgb:
            y, cb, cr = rgb_to_ycbcr420(frame)
            saved_h, saved_w = y.shape
            f.write(y.tobytes())
            f.write(cb.tobytes())
            f.write(cr.tobytes())

    return saved_w, saved_h


def _read_with_cv2(
    file_path: Path,
    max_frames: Optional[int],
) -> tuple[list[np.ndarray], float]:
    """Đọc các khung hình RGB từ container video bằng OpenCV.

    Args:
        file_path: Đường dẫn tới tệp video container.
        max_frames: Số khung hình tối đa cần đọc (``None`` để đọc toàn bộ).

    Returns:
        Bộ ``(frames_rgb, fps)``; trả ``([], 0.0)`` nếu OpenCV không mở được tệp.
    """
    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        return [], 0.0

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames: list[np.ndarray] = []
    try:
        while max_frames is None or len(frames) < max_frames:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frames.append(np.ascontiguousarray(rgb))
    finally:
        cap.release()
    return frames, fps


def read_video_container_frames(
    path: str | Path,
    max_frames: Optional[int] = 60,
    max_height: Optional[int] = 480,
) -> tuple[list[np.ndarray], float]:
    """Đọc video container (.mp4, .avi, .mov, .mkv) thành danh sách khung hình RGB ``uint8``.

    Ưu tiên dùng OpenCV; tự động chuyển sang PyAV hoặc imageio nếu OpenCV không đọc được codec.

    Args:
        path: Đường dẫn tới tệp video.
        max_frames: Số khung hình tối đa cần đọc (mặc định ``60``).
        max_height: Nếu khác ``None``, chuẩn hóa chiều cao <= ``max_height`` và chia hết cho 16.

    Returns:
        Bộ ``(frames_rgb, fps)``.

    Raises:
        RuntimeError: Nếu không có backend nào giải mã được tệp video đầu vào.
    """
    file_path = Path(path)
    frames, fps = _read_with_cv2(file_path, max_frames=max_frames)

    if not frames:
        try:
            import av  # type: ignore[import-not-found]

            with av.open(str(file_path)) as container:
                stream = container.streams.video[0]
                if stream.average_rate:
                    fps = float(stream.average_rate)
                for frame in container.decode(video=0):
                    frames.append(np.ascontiguousarray(frame.to_ndarray(format="rgb24")))
                    if max_frames is not None and len(frames) >= max_frames:
                        break
        except Exception:
            frames = []

    if not frames:
        try:
            import imageio.v3 as iio  # type: ignore[import-not-found]

            meta = iio.immeta(file_path, plugin="pyav") if file_path.suffix.lower() == ".mp4" else {}
            fps = float(meta.get("fps", fps or 30.0))
            for idx, frame in enumerate(iio.imiter(file_path)):
                frames.append(np.ascontiguousarray(frame[:, :, :3].astype(np.uint8, copy=False)))
                if max_frames is not None and idx + 1 >= max_frames:
                    break
        except Exception as exc:
            raise RuntimeError(f"Không thể đọc tệp video {file_path}: {exc}") from exc

    if max_height is not None:
        frames = [resize_frame_for_codec(fr, max_height=max_height, align=16) for fr in frames]

    return frames, (fps if fps > 0.0 else 30.0)


def download_cif_sequence(
    name: str,
    data_dir: str | Path = "data",
    overwrite: bool = False,
) -> Path:
    """Tải và lưu bộ đệm một trong 4 chuỗi video chuẩn CIF (``.y4m``) vào thư mục dữ liệu.

    Args:
        name: Tên chuỗi (``foreman``, ``akiyo``, ``mobile`` hoặc ``coastguard``).
        data_dir: Thư mục lưu trữ cục bộ (mặc định ``"data"``).
        overwrite: Tải đè ngay cả khi tệp đã tồn tại.

    Returns:
        Đường dẫn ``Path`` tới tệp ``.y4m`` đã tải.

    Raises:
        ValueError: Nếu ``name`` không nằm trong danh sách 4 chuỗi chuẩn CIF.
    """
    key = name.strip().lower()
    if key not in CIF_SEQUENCES:
        supported = ", ".join(sorted(CIF_SEQUENCES))
        raise ValueError(f"Chuỗi CIF '{name}' không hợp lệ. Chọn một trong: {supported}.")

    dest_dir = Path(data_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / f"{key}_cif.y4m"
    if dest_path.exists() and not overwrite:
        return dest_path

    tmp_path = dest_path.with_suffix(".y4m.part")
    urllib.request.urlretrieve(CIF_SEQUENCES[key], tmp_path)
    tmp_path.replace(dest_path)
    return dest_path


def _resolve_video_source(source: str | Path, data_dir: str | Path = "data") -> Path:
    """Tìm đường dẫn thực tế từ đường dẫn trực tiếp hoặc tên chuỗi chuẩn trong thư mục data.

    Args:
        source: Đường dẫn tệp trực tiếp hoặc tên chuỗi ngắn (ví dụ ``"foreman"``).
        data_dir: Thư mục tìm kiếm mặc định khi ``source`` không tồn tại trực tiếp.

    Returns:
        Đường dẫn ``Path`` tới tệp video tồn tại trên đĩa.

    Raises:
        FileNotFoundError: Nếu không tìm thấy tệp phù hợp ở cả đường dẫn trực tiếp lẫn ``data_dir``.
    """
    candidate = Path(source)
    if candidate.exists():
        return candidate

    base_dir = Path(data_dir)
    name = str(source).strip()
    search_names = [
        name,
        f"{name}.y4m",
        f"{name}.yuv",
        f"{name}_cif.y4m",
        f"{name}_cif.yuv",
    ]
    for rel in search_names:
        alt = base_dir / rel
        if alt.exists():
            return alt

    raise FileNotFoundError(
        f"Không tìm thấy nguồn video '{source}'. Đặt tệp vào '{base_dir}' hoặc gọi download_cif_sequence()."
    )


def load_video_frames(
    source: str | Path,
    max_frames: int = 90,
    width: Optional[int] = None,
    height: Optional[int] = None,
    default_fps: float = 30.0,
    max_height: Optional[int] = None,
) -> tuple[list[np.ndarray], float]:
    """Đọc chuỗi YUV/Y4M chuẩn CIF hoặc tệp video container thành danh sách khung RGB ``uint8``.

    Args:
        source: Đường dẫn tệp (``.yuv``, ``.y4m``, ``.mp4``, ``.avi``...) hoặc tên chuỗi CIF.
        max_frames: Số khung hình tối đa cần nạp (mặc định ``90``).
        width: Chiều rộng bắt buộc khi đọc tệp ``.yuv`` thô (mặc định ``352`` nếu bỏ trống).
        height: Chiều cao bắt buộc khi đọc tệp ``.yuv`` thô (mặc định ``288`` nếu bỏ trống).
        default_fps: FPS mặc định trả về cho định dạng ``.yuv`` không có header (mặc định ``30.0``).
        max_height: Chuẩn hóa chiều cao tối đa cho video container (nếu khác ``None``).

    Returns:
        Bộ ``(frames_rgb, fps)`` với mỗi khung hình có shape ``(H, W, 3)`` và dtype ``uint8``.

    Raises:
        FileNotFoundError: Nếu không tìm thấy nguồn video.
        ValueError: Nếu định dạng phần mở rộng không được hỗ trợ.
    """
    resolved = _resolve_video_source(source)
    ext = resolved.suffix.lower()

    if ext == ".yuv":
        w = width if width is not None else CIF_WIDTH
        h = height if height is not None else CIF_HEIGHT
        return read_yuv420_frames(resolved, width=w, height=h, max_frames=max_frames), float(default_fps)

    if ext == ".y4m":
        return read_y4m_frames(resolved, max_frames=max_frames)

    if ext in _CONTAINER_EXTENSIONS:
        return read_video_container_frames(resolved, max_frames=max_frames, max_height=max_height)

    raise ValueError(f"Định dạng video '{ext}' chưa được hỗ trợ: {resolved}")


def generate_synthetic_video(
    num_frames: int = 12,
    height: int = 144,
    width: int = 176,
    include_scene_cut: bool = False,
) -> list[np.ndarray]:
    """Sinh chuỗi khung hình RGB giả lập có chuyển động khối phục vụ kiểm thử ngoại tuyến.

    Args:
        num_frames: Số khung hình cần tạo.
        height: Chiều cao khung hình (nên chia hết cho 16).
        width: Chiều rộng khung hình (nên chia hết cho 16).
        include_scene_cut: Nếu ``True``, tạo cảnh chuyển cảnh đột ngột tại giữa chuỗi.

    Returns:
        Danh sách ``num_frames`` mảng RGB ``(height, width, 3)`` kiểu ``uint8``.

    Raises:
        ValueError: Nếu ``num_frames``, ``height`` hoặc ``width`` không dương.
    """
    if num_frames <= 0 or height <= 0 or width <= 0:
        raise ValueError("num_frames, height và width phải là số nguyên dương.")

    yy, xx = np.mgrid[0:height, 0:width]
    bg_a = np.stack(
        (
            ((xx * 2 + yy) % 256).astype(np.uint8),
            ((xx + yy * 2 + 40) % 256).astype(np.uint8),
            ((xx + yy + 90) % 256).astype(np.uint8),
        ),
        axis=-1,
    )
    bg_b = np.stack(
        (
            np.full((height, width), 215, dtype=np.uint8),
            ((255 - yy * 2) % 256).astype(np.uint8),
            ((xx * 3) % 256).astype(np.uint8),
        ),
        axis=-1,
    )

    box_size = max(16, min(height, width) // 4)
    cut_idx = num_frames // 2
    frames: list[np.ndarray] = []

    for idx in range(num_frames):
        after_cut = include_scene_cut and idx >= cut_idx
        frame = (bg_b if after_cut else bg_a).copy()

        # Dịch chuyển khối vuông với bước lẻ/chẵn để kiểm tra cả tìm kiếm nguyên và half-pel.
        r0 = (16 + idx * 5) % max(1, height - box_size)
        c0 = (20 + idx * 7) % max(1, width - box_size)
        color = np.array([25, 40, 220] if after_cut else [235, 65, 45], dtype=np.uint8)
        frame[r0 : r0 + box_size, c0 : c0 + box_size] = color
        frames.append(np.ascontiguousarray(frame))

    return frames
