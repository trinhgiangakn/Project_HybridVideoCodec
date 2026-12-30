"""Điều khiển tốc độ vòng đóng CBR với bộ đệm ảo VBV và mô hình R--Q."""

from __future__ import annotations

import math
from typing import Literal

from hvc.types import CodecConfig

FrameType = Literal["I", "P"]

DEFAULT_MIN_QP: int = 6
DEFAULT_MAX_QP: int = 48
DEFAULT_MAX_DELTA_QP: int = 4
DEFAULT_I_TO_P_RATIO: float = 3.5

# Hệ số khuếch đại R--Q và phản hồi VBV giúp hội tụ mượt, hạn chế dao động QP.
_RQ_RATE_GAIN: float = 0.55
_VBV_FEEDBACK_GAIN: float = 0.45
_MAD_ADAPT_GAIN: float = 0.35
_MAD_EMA_ALPHA: float = 0.30
_MIN_SAFE_BITS: float = 1.0
_MIN_SAFE_MAD: float = 1e-3


def qp_to_qstep(qp: float) -> float:
    """Xấp xỉ bước lượng tử hóa H.264 tương ứng với tham số ``qp``.

    Args:
        qp: Giá trị tham số lượng tử hóa.

    Returns:
        Bước lượng tử xấp xỉ ``0.625 * 2^(qp / 6)``.
    """
    return 0.625 * (2.0 ** (qp / 6.0))


def _clamp_int(value: int, low: int, high: int) -> int:
    """Kẹp giá trị nguyên vào đoạn ``[low, high]``.

    Args:
        value: Giá trị nguyên đầu vào.
        low: Cận dưới hợp lệ.
        high: Cận trên hợp lệ.

    Returns:
        Giá trị nguyên đã kẹp trong ``[low, high]``.
    """
    return max(low, min(high, value))


def _clamp_float(value: float, low: float, high: float) -> float:
    """Kẹp giá trị số thực vào đoạn ``[low, high]``.

    Args:
        value: Giá trị số thực đầu vào.
        low: Cận dưới hợp lệ.
        high: Cận trên hợp lệ.

    Returns:
        Giá trị số thực đã kẹp trong ``[low, high]``.
    """
    return max(low, min(high, value))


class RateController:
    """Bộ điều khiển tốc độ vòng đóng CBR dùng ngân sách GOP, đệm ảo VBV và mô hình R--Q.

    Phân bổ ngân sách bit theo nhóm ảnh GOP:
        - ``B_GOP = (target_bitrate_kbps * 1000 / fps) * gop_size``
        - ``R_bar = B_GOP / gop_size``
        - ``T_I / T_P = i_to_p_ratio`` (mặc định ``3.5``)

    Cập nhật bộ đệm ảo VBV sau mỗi khung ``t``:
        - ``d_t = d_{t-1} + R_{t-1} - R_bar``

    Cập nhật tham số lượng tử hóa ``QP`` (mô hình R--Q trên miền log2):
        - ``delta_QP = round(6 * g_rq * log2(R_actual / T_frame) + g_vbv * (d_t / R_bar)
          + 6 * g_mad * log2(MAD_t / MAD_ema))``
        với ``|delta_QP| <= max_delta_qp`` (mặc định ``4``) và kẹp ``QP`` trong ``[min_qp, max_qp]``.
    """

    def __init__(
        self,
        target_bitrate_kbps: float = 400.0,
        fps: float = 30.0,
        gop_size: int = 15,
        initial_qp: int = 26,
        i_to_p_ratio: float = DEFAULT_I_TO_P_RATIO,
        min_qp: int = DEFAULT_MIN_QP,
        max_qp: int = DEFAULT_MAX_QP,
        max_delta_qp: int = DEFAULT_MAX_DELTA_QP,
        vbv_seconds: float = 1.0,
    ) -> None:
        """Khởi tạo bộ điều khiển tốc độ CBR theo ngân sách bit GOP và đệm ảo VBV.

        Args:
            target_bitrate_kbps: Tốc độ bit mục tiêu (kbps, cơ số 1000).
            fps: Tốc độ khung hình của chuỗi video (khung/giây).
            gop_size: Độ dài chu kỳ GOP.
            initial_qp: Giá trị QP khởi tạo.
            i_to_p_ratio: Tỷ lệ ngân sách bit mục tiêu giữa I-frame và P-frame.
            min_qp: Giới hạn dưới của tham số QP.
            max_qp: Giới hạn trên của tham số QP.
            max_delta_qp: Độ thay đổi QP tối đa cho phép giữa hai khung liên tiếp.
            vbv_seconds: Độ sâu đệm ảo VBV tính theo giây.

        Raises:
            ValueError: Nếu bất kỳ tham số nào không hợp lệ.
        """
        if target_bitrate_kbps <= 0.0:
            raise ValueError("target_bitrate_kbps must be > 0")
        if fps <= 0.0:
            raise ValueError("fps must be > 0")
        if gop_size < 1:
            raise ValueError("gop_size must be >= 1")
        if i_to_p_ratio <= 0.0:
            raise ValueError("i_to_p_ratio must be > 0")
        if min_qp > max_qp:
            raise ValueError("min_qp must be <= max_qp")
        if max_delta_qp < 0:
            raise ValueError("max_delta_qp must be >= 0")

        self.target_bitrate_kbps: float = target_bitrate_kbps
        self.fps: float = fps
        self.gop_size: int = gop_size
        self.i_to_p_ratio: float = i_to_p_ratio
        self.min_qp: int = min_qp
        self.max_qp: int = max_qp
        self.max_delta_qp: int = max_delta_qp
        self.initial_qp: int = _clamp_int(initial_qp, self.min_qp, self.max_qp)

        # Phân bổ ngân sách GOP và tỷ trọng bit mục tiêu I/P.
        self.avg_frame_bits: float = (self.target_bitrate_kbps * 1000.0) / self.fps
        self.gop_bit_budget: float = self.avg_frame_bits * self.gop_size
        if self.gop_size == 1:
            self.target_i_bits: float = self.gop_bit_budget
            self.target_p_bits: float = self.gop_bit_budget
        else:
            total_weight = self.i_to_p_ratio + float(self.gop_size - 1)
            self.target_p_bits = self.gop_bit_budget / total_weight
            self.target_i_bits = self.target_p_bits * self.i_to_p_ratio

        # Dung lượng đệm ảo chặn dao động cực đoan nhưng vẫn giữ độ nhạy phản hồi.
        self.vbv_size: float = max(
            self.target_bitrate_kbps * 1000.0 * vbv_seconds,
            2.0 * self.gop_bit_budget,
        )

        # Trạng thái động.
        self.current_qp: int = self.initial_qp
        self.vbv_fullness: float = 0.0
        self.last_mad: float = 0.0
        self.mad_ema: float = 0.0
        self._has_mad: bool = False

        self.frames_coded: int = 0
        self.total_bits_used: float = 0.0
        self.gop_frames_coded: int = 0
        self.gop_bits_used: float = 0.0
        self.gop_bits_remaining: float = self.gop_bit_budget

    @classmethod
    def from_config(cls, config: CodecConfig) -> RateController:
        """Khởi tạo ``RateController`` từ cấu hình dùng chung :class:`CodecConfig`.

        Args:
            config: Cấu hình bộ mã hóa chứa bitrate mục tiêu, fps, GOP và QP đầu.

        Returns:
            Thực thể :class:`RateController` đã cấu hình.
        """
        return cls(
            target_bitrate_kbps=config.target_bitrate_kbps,
            fps=config.fps,
            gop_size=config.gop_size,
            initial_qp=config.qp,
        )

    @property
    def average_bitrate_kbps(self) -> float:
        """Tốc độ bit trung bình thực tế (kbps) trên các khung hình đã mã hóa.

        Returns:
            Giá trị bitrate trung bình (kbps), trả ``0.0`` nếu chưa mã hóa khung nào.
        """
        if self.frames_coded == 0:
            return 0.0
        duration_sec = self.frames_coded / self.fps
        return (self.total_bits_used / duration_sec) / 1000.0

    def get_target_bits(self, frame_type: FrameType = "P") -> float:
        """Trả ngân sách bit mục tiêu cơ sở theo GOP cho khung I hoặc P.

        Args:
            frame_type: Loại khung hình (``"I"`` hoặc ``"P"``).

        Returns:
            Số bit mục tiêu của khung hình tương ứng.

        Raises:
            ValueError: Nếu ``frame_type`` khác ``"I"`` và ``"P"``.
        """
        if frame_type == "I":
            return self.target_i_bits
        if frame_type == "P":
            return self.target_p_bits
        raise ValueError(f"Unsupported frame_type: {frame_type!r}")

    def get_qp(self, frame_type: FrameType = "P") -> int:
        """Trả giá trị QP đã kẹp hợp lệ cho khung hình sắp mã hóa.

        Args:
            frame_type: Loại khung hình (``"I"`` hoặc ``"P"``).

        Returns:
            Giá trị QP nguyên hiện hành.

        Raises:
            ValueError: Nếu ``frame_type`` khác ``"I"`` và ``"P"``.
        """
        if frame_type not in ("I", "P"):
            raise ValueError(f"Unsupported frame_type: {frame_type!r}")
        return self.current_qp

    def reset_gop(self) -> None:
        """Đặt lại bộ đếm ngân sách GOP khi bắt đầu GOP mới hoặc sau chuyển cảnh."""
        self.gop_frames_coded = 0
        self.gop_bits_used = 0.0
        self.gop_bits_remaining = self.gop_bit_budget

    def reset(self) -> None:
        """Đặt lại toàn bộ trạng thái bộ điều khiển về giá trị khởi tạo ban đầu."""
        self.current_qp = self.initial_qp
        self.vbv_fullness = 0.0
        self.last_mad = 0.0
        self.mad_ema = 0.0
        self._has_mad = False
        self.frames_coded = 0
        self.total_bits_used = 0.0
        self.reset_gop()

    def update(
        self,
        bits_used: int | float,
        frame_type: FrameType = "P",
        mad: float | None = None,
    ) -> int:
        """Cập nhật bộ đệm ảo VBV, độ phức tạp MAD và tính QP cho khung tiếp theo.

        Args:
            bits_used: Số bit thực tế đã dùng cho khung hình vừa mã hóa.
            frame_type: Loại khung hình vừa mã hóa (``"I"`` hoặc ``"P"``).
            mad: Sai khác tuyệt đối trung bình (độ phức tạp phần dư) tùy chọn.

        Returns:
            Giá trị QP nguyên mới đã được kẹp trong ``[min_qp, max_qp]``.

        Raises:
            ValueError: Nếu ``bits_used < 0`` hoặc ``mad`` không hữu hạn.
        """
        if bits_used < 0.0:
            raise ValueError("bits_used must be >= 0")

        actual_bits = float(bits_used)
        target_bits = max(self.get_target_bits(frame_type), _MIN_SAFE_BITS)

        # Tự chuyển sang chu kỳ GOP mới khi gặp I-frame giữa chừng hoặc đủ độ dài GOP.
        if (frame_type == "I" and self.gop_frames_coded > 0) or (
            self.gop_frames_coded >= self.gop_size
        ):
            self.reset_gop()

        # 1. Cập nhật bộ đệm ảo VBV: d_t = d_{t-1} + R_{t-1} - R_bar.
        self.vbv_fullness = _clamp_float(
            self.vbv_fullness + actual_bits - self.avg_frame_bits,
            -self.vbv_size,
            self.vbv_size,
        )

        # 2. Cập nhật thống kê bit tích lũy toàn chuỗi và theo GOP.
        self.frames_coded += 1
        self.total_bits_used += actual_bits
        self.gop_frames_coded += 1
        self.gop_bits_used += actual_bits
        self.gop_bits_remaining = self.gop_bit_budget - self.gop_bits_used

        # 3. Cập nhật độ phức tạp khung hình (MAD_t) và thành phần điều chỉnh tương ứng.
        mad_term = 0.0
        if mad is not None:
            mad_val = max(float(mad), _MIN_SAFE_MAD)
            if not math.isfinite(mad_val):
                raise ValueError("mad must be finite")
            self.last_mad = mad_val
            if not self._has_mad:
                self.mad_ema = mad_val
                self._has_mad = True
            else:
                prev_ema = max(self.mad_ema, _MIN_SAFE_MAD)
                mad_term = 6.0 * _MAD_ADAPT_GAIN * math.log2(mad_val / prev_ema)
                self.mad_ema = (1.0 - _MAD_EMA_ALPHA) * prev_ema + _MAD_EMA_ALPHA * mad_val

        # 4. Điều chỉnh theo mô hình R--Q (tăng/giảm 6 bậc QP tương ứng gấp đôi/giảm nửa Qstep).
        safe_actual = max(actual_bits, _MIN_SAFE_BITS)
        rq_term = 6.0 * _RQ_RATE_GAIN * math.log2(safe_actual / target_bits)

        # 5. Phản hồi tỷ lệ từ đệm ảo VBV kéo sai số bitrate tích lũy về 0.
        vbv_term = _VBV_FEEDBACK_GAIN * (self.vbv_fullness / max(self.avg_frame_bits, _MIN_SAFE_BITS))

        raw_delta = rq_term + vbv_term + mad_term
        delta_qp = _clamp_int(round(raw_delta), -self.max_delta_qp, self.max_delta_qp)

        self.current_qp = _clamp_int(self.current_qp + delta_qp, self.min_qp, self.max_qp)
        return self.current_qp

    def update_bytes(
        self,
        bytes_used: int,
        frame_type: FrameType = "P",
        mad: float | None = None,
    ) -> int:
        """Hàm tiện ích cập nhật bộ điều khiển khi bộ mã hóa báo kích thước khung theo byte.

        Args:
            bytes_used: Số byte thực tế của khung hình vừa mã hóa.
            frame_type: Loại khung hình (``"I"`` hoặc ``"P"``).
            mad: Giá trị độ phức tạp MAD tùy chọn.

        Returns:
            Giá trị QP nguyên mới cho khung hình tiếp theo.
        """
        return self.update(float(bytes_used) * 8.0, frame_type=frame_type, mad=mad)
