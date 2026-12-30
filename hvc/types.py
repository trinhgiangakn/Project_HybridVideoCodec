"""Định nghĩa kiểu dữ liệu, cấu hình và hằng số thứ tự quét dùng chung trong gói ``hvc``."""

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Literal, Optional
import numpy as np

MEAlgorithm = Literal["full", "diamond", "fft"]
RateControlMode = Literal["cqp", "cbr"]


class MBMode(IntEnum):
    """Mã hóa số nguyên cho các chế độ dự đoán của một Macroblock ``16x16``."""

    I_16x16 = 0     # Intra toàn khối 16x16 (chỉ dùng trong I-frame hoặc P_INTRA)
    I_8x8 = 1       # Intra chia 4 khối 8x8
    P_SKIP = 2      # Bỏ qua residual, dùng trực tiếp Median MVP
    P_16x16 = 3     # 1 Motion Vector cho toàn khối 16x16
    P_8x8 = 4       # 4 Motion Vector cho 4 sub-block 8x8
    P_INTRA = 5     # Fallback sang Intra trong P-frame


# Tọa độ (row_offset, col_offset) chuẩn H.264 Z-scan.
SUB_8X8_OFFSETS: tuple[tuple[int, int], ...] = ((0, 0), (0, 8), (8, 0), (8, 8))

MB_4X4_OFFSETS: tuple[tuple[int, int], ...] = (
    # Sub-block 8x8 #0                  # Sub-block 8x8 #1
    (0, 0), (0, 4), (4, 0), (4, 4),     (0, 8), (0, 12), (4, 8), (4, 12),
    # Sub-block 8x8 #2                  # Sub-block 8x8 #3
    (8, 0), (8, 4), (12, 0), (12, 4),   (8, 8), (8, 12), (12, 8), (12, 12),
)

CHROMA_4X4_OFFSETS: tuple[tuple[int, int], ...] = ((0, 0), (0, 4), (4, 0), (4, 4))

ZIGZAG_4X4: np.ndarray = np.array(
    [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15], dtype=np.int32
)


@dataclass
class CodecConfig:
    """Tham số cấu hình cho bộ mã hóa và giải mã video lai H.264-lite.

    Attributes:
        gop_size: Khoảng cách tối đa giữa hai I-frame liên tiếp.
        qp: Tham số lượng tử hóa cơ sở (hoặc cố định ở chế độ CQP).
        rate_control: Chế độ điều khiển tốc độ (``"cqp"`` hoặc ``"cbr"``).
        target_bitrate_kbps: Tốc độ bit mục tiêu (kbps) khi bật chế độ CBR.
        fps: Tốc độ khung hình của chuỗi video (khung/giây).
        me_algo: Thuật toán ước lượng chuyển động (``"full"``, ``"diamond"``, ``"fft"``).
        search_range: Bán kính cửa sổ tìm kiếm tính theo pixel nguyên.
        use_halfpel: Bật nội suy FIR 6-tap nửa điểm ảnh cho kênh độ sáng.
        use_deblocking: Bật bộ lọc khử khối thích nghi trong vòng lặp DPB.
        use_scene_detect: Bật phát hiện chuyển cảnh để chèn I-frame thích nghi.
        enable_subblock_8x8: Cho phép chế độ phân khối ``P_8x8`` (4 vector mỗi MB).
    """

    gop_size: int = 15
    qp: int = 26
    rate_control: RateControlMode = "cqp"
    target_bitrate_kbps: float = 400.0
    fps: float = 30.0
    me_algo: MEAlgorithm = "diamond"
    search_range: int = 16          # Đơn vị integer pixel (tức +/- 32 half-pel)
    use_halfpel: bool = True
    use_deblocking: bool = True
    use_scene_detect: bool = True
    enable_subblock_8x8: bool = True


@dataclass
class MacroblockData:
    """Dữ liệu kết quả quyết định chế độ và tái tạo tạm của một Macroblock ``16x16``.

    Attributes:
        mb_r: Chỉ số hàng của Macroblock trong lưới khung hình.
        mb_c: Chỉ số cột của Macroblock trong lưới khung hình.
        mode: Chế độ dự đoán được chọn (:class:`MBMode`).
        intra_modes_y: Danh sách hướng Intra kênh Y (dài 1 cho ``I_16x16`` hoặc 4 cho ``I_8x8``).
        intra_mode_c: Hướng Intra dùng chung cho hai kênh sắc độ Cb, Cr (``0..3``).
        mvd_list: Danh sách hiệu vector chuyển động ``(mvd_x, mvd_y)`` đơn vị half-pel.
        mv_list: Danh sách vector chuyển động tuyệt đối ``(mv_x, mv_y)`` đơn vị half-pel.
        q_y: Mảng hệ số lượng tử hóa độ chói đã quét zigzag ``(16, 16)`` kiểu ``int32``.
        q_cb: Mảng hệ số lượng tử hóa kênh Cb đã quét zigzag ``(4, 16)`` kiểu ``int32``.
        q_cr: Mảng hệ số lượng tử hóa kênh Cr đã quét zigzag ``(4, 16)`` kiểu ``int32``.
        rec_y: Khối độ chói tái tạo tạm trước Deblocking ``(16, 16)`` kiểu ``uint8``.
        rec_cb: Khối sắc độ Cb tái tạo tạm ``(8, 8)`` kiểu ``uint8``.
        rec_cr: Khối sắc độ Cr tái tạo tạm ``(8, 8)`` kiểu ``uint8``.
        pred_y: Khối dự đoán độ chói ``(16, 16)`` kiểu ``uint8`` phục vụ trực quan hóa.
    """

    mb_r: int
    mb_c: int
    mode: MBMode
    intra_modes_y: list[int]        # Độ dài 1 (I_16x16) hoặc 4 (I_8x8), giá trị 0..3
    intra_mode_c: int               # 0..3 dùng chung cho Cb, Cr
    mvd_list: list[tuple[int, int]] # Độ dài 0 (SKIP/INTRA), 1 (P_16x16) hoặc 4 (P_8x8)
    mv_list: list[tuple[int, int]]  # MV tuyệt đối (half-pel int16) để lưu vào mv_grid
    q_y: np.ndarray                 # shape (16, 16), dtype int32: 16 khối 4x4 đã zigzag
    q_cb: np.ndarray                # shape (4, 16), dtype int32
    q_cr: np.ndarray                # shape (4, 16), dtype int32
    rec_y: np.ndarray               # shape (16, 16), dtype uint8 (trước Deblocking)
    rec_cb: np.ndarray              # shape (8, 8), dtype uint8
    rec_cr: np.ndarray              # shape (8, 8), dtype uint8
    pred_y: np.ndarray              # shape (16, 16), dtype uint8 (phục vụ FrameDebugInfo)


@dataclass
class FrameDebugInfo:
    """Dữ liệu trực quan mỗi frame phục vụ Streamlit Studio và notebook báo cáo.

    Attributes:
        frame_idx: Chỉ số thứ tự khung hình (bắt đầu từ ``0``).
        frame_type: Loại khung hình (``"I"`` hoặc ``"P"``).
        qp_used: Giá trị tham số lượng tử hóa thực tế dùng cho khung hình.
        bytes_used: Tổng số byte của khung hình trong luồng bitstream.
        mb_modes: Ma trận chế độ từng Macroblock ``(mb_rows, mb_cols)`` kiểu ``int32``.
        mv_field: Trường vector chuyển động half-pel ``(mb_rows, mb_cols, 4, 2)`` kiểu ``int16``.
        pred_y: Mặt phẳng dự đoán kênh Y ``(H, W)`` kiểu ``uint8``.
        residual_y: Mặt phẳng phần dư kênh Y ``(H, W)`` kiểu ``int16``.
        pre_dbf_y: Mặt phẳng kênh Y tái tạo trước lọc Deblocking ``(H, W)`` kiểu ``uint8``.
        post_dbf_y: Mặt phẳng kênh Y tái tạo sau lọc Deblocking ``(H, W)`` kiểu ``uint8``.
        psnr_y: Chỉ số PSNR kênh độ chói Y (dB).
        ssim_y: Chỉ số SSIM kênh độ chói Y.
    """

    frame_idx: int
    frame_type: Literal["I", "P"]
    qp_used: int
    bytes_used: int
    mb_modes: np.ndarray            # shape (mb_rows, mb_cols), dtype int32 (MBMode)
    mv_field: np.ndarray            # shape (mb_rows, mb_cols, 4, 2), dtype int16
    pred_y: np.ndarray              # shape (H, W), dtype uint8
    residual_y: np.ndarray          # shape (H, W), dtype int16
    pre_dbf_y: np.ndarray           # shape (H, W), dtype uint8
    post_dbf_y: np.ndarray          # shape (H, W), dtype uint8
    psnr_y: float
    ssim_y: float
