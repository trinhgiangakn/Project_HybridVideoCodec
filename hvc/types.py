"""Hợp đồng dữ liệu dùng chung của cả nhóm (mục 2.3 bản kế hoạch).

KHÔNG tự ý đổi tên trường, dtype, thứ tự trục (mv_x, mv_y) hay MB_4X4_OFFSETS.
Mọi thay đổi phải được cả 3 thành viên đồng thuận trước khi merge vào main.
"""
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Literal, Optional

import numpy as np

MEAlgorithm = Literal["full", "diamond", "fft"]
RateControlMode = Literal["cqp", "cbr"]


class MBMode(IntEnum):
    I_16x16 = 0  # Intra toàn khối 16x16 (chỉ dùng trong I-frame hoặc P_INTRA)
    I_8x8 = 1  # Intra chia 4 khối 8x8
    P_SKIP = 2  # Bỏ qua residual, dùng trực tiếp Median MVP
    P_16x16 = 3  # 1 Motion Vector cho toàn khối 16x16
    P_8x8 = 4  # 4 Motion Vector cho 4 sub-block 8x8
    P_INTRA = 5  # Fallback sang Intra trong P-frame


# Tọa độ (row_offset, col_offset) chuẩn H.264 Z-scan
SUB_8X8_OFFSETS: tuple[tuple[int, int], ...] = ((0, 0), (0, 8), (8, 0), (8, 8))

MB_4X4_OFFSETS: tuple[tuple[int, int], ...] = (
    # Sub-block 8x8 #0                    # Sub-block 8x8 #1
    (0, 0), (0, 4), (4, 0), (4, 4), (0, 8), (0, 12), (4, 8), (4, 12),
    # Sub-block 8x8 #2                    # Sub-block 8x8 #3
    (8, 0), (8, 4), (12, 0), (12, 4), (8, 8), (8, 12), (12, 8), (12, 12),
)

CHROMA_4X4_OFFSETS: tuple[tuple[int, int], ...] = ((0, 0), (0, 4), (4, 0), (4, 4))

ZIGZAG_4X4: np.ndarray = np.array(
    [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15], dtype=np.int32
)


@dataclass
class CodecConfig:
    gop_size: int = 15
    qp: int = 26
    rate_control: RateControlMode = "cqp"
    target_bitrate_kbps: float = 400.0
    fps: float = 30.0
    me_algo: MEAlgorithm = "diamond"
    search_range: int = 16  # Đơn vị integer pixel (tức +/- 32 half-pel)
    use_halfpel: bool = True
    use_deblocking: bool = True
    use_scene_detect: bool = True
    enable_subblock_8x8: bool = True


@dataclass
class MacroblockData:
    """Cấu trúc giao tiếp giữa mode_decision (TV2) và bitstream/codec (TV3)."""

    mb_r: int
    mb_c: int
    mode: MBMode
    intra_modes_y: list[int]  # Độ dài 1 (I_16x16) hoặc 4 (I_8x8), giá trị 0..3
    intra_mode_c: int  # 0..3 dùng chung cho Cb, Cr
    mvd_list: list[tuple[int, int]]  # Độ dài 0 (SKIP/INTRA), 1 (P_16x16) hoặc 4 (P_8x8)
    mv_list: list[tuple[int, int]]  # MV tuyệt đối (half-pel int16) để lưu vào mv_grid
    q_y: np.ndarray  # shape (16, 16), dtype int32: 16 khối 4x4 đã zigzag
    q_cb: np.ndarray  # shape (4, 16), dtype int32
    q_cr: np.ndarray  # shape (4, 16), dtype int32
    rec_y: np.ndarray  # shape (16, 16), dtype uint8 (trước Deblocking)
    rec_cb: np.ndarray  # shape (8, 8), dtype uint8
    rec_cr: np.ndarray  # shape (8, 8), dtype uint8
    pred_y: np.ndarray  # shape (16, 16), dtype uint8 (phục vụ FrameDebugInfo)


@dataclass
class FrameDebugInfo:
    """Dữ liệu trực quan mỗi frame phục vụ Streamlit Studio & Notebook báo cáo."""

    frame_idx: int
    frame_type: Literal["I", "P"]
    qp_used: int
    bytes_used: int
    mb_modes: np.ndarray  # shape (mb_rows, mb_cols), dtype int32 (MBMode)
    mv_field: np.ndarray  # shape (mb_rows, mb_cols, 4, 2), dtype int16
    pred_y: np.ndarray  # shape (H, W), dtype uint8
    residual_y: np.ndarray  # shape (H, W), dtype int16
    pre_dbf_y: np.ndarray  # shape (H, W), dtype uint8
    post_dbf_y: np.ndarray  # shape (H, W), dtype uint8
    psnr_y: float
    ssim_y: float
