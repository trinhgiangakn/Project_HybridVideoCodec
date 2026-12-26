"""Closed-loop CBR Rate Control with VBV buffer and R-Q QP adaptation (Member 2)."""

from __future__ import annotations

import math
from typing import Literal

from hvc.types import CodecConfig

FrameType = Literal["I", "P"]

DEFAULT_MIN_QP: int = 6
DEFAULT_MAX_QP: int = 48
DEFAULT_MAX_DELTA_QP: int = 4
DEFAULT_I_TO_P_RATIO: float = 3.5

# R-Q and VBV feedback gains tuned for smooth convergence without QP oscillation.
_RQ_RATE_GAIN: float = 0.55
_VBV_FEEDBACK_GAIN: float = 0.45
_MAD_ADAPT_GAIN: float = 0.35
_MAD_EMA_ALPHA: float = 0.30
_MIN_SAFE_BITS: float = 1.0
_MIN_SAFE_MAD: float = 1e-3


def qp_to_qstep(qp: float) -> float:
    """Approximate H.264 quantization step size for a given QP."""
    return 0.625 * (2.0 ** (qp / 6.0))


def _clamp_int(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _clamp_float(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class RateController:
    """Closed-loop CBR rate controller using GOP bit budgeting, VBV, and an R-Q model.

    Bit budget allocation per GOP:
        B_GOP = (target_bitrate_kbps * 1000 / fps) * gop_size
        R_bar = B_GOP / gop_size
        T_I / T_P = i_to_p_ratio (default 3.5)

    Virtual Buffer Verifier (VBV) update after each frame t:
        d_t = d_{t-1} + R_{t-1} - R_bar

    Quantization parameter update (R-Q model in log2/Q domain):
        delta_QP = round(
            6 * g_rq * log2(R_actual / T_frame)
            + g_vbv * (d_t / R_bar)
            + 6 * g_mad * log2(MAD_t / MAD_ema)
        )
    with |delta_QP| <= max_delta_qp (default 4) and QP clamped to [min_qp, max_qp] ([6, 48]).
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

        # GOP bit budget and weighted I/P target allocation.
        self.avg_frame_bits: float = (self.target_bitrate_kbps * 1000.0) / self.fps
        self.gop_bit_budget: float = self.avg_frame_bits * self.gop_size
        if self.gop_size == 1:
            self.target_i_bits: float = self.gop_bit_budget
            self.target_p_bits: float = self.gop_bit_budget
        else:
            total_weight = self.i_to_p_ratio + float(self.gop_size - 1)
            self.target_p_bits = self.gop_bit_budget / total_weight
            self.target_i_bits = self.target_p_bits * self.i_to_p_ratio

        # Virtual buffer capacity bounds extreme excursions without starving feedback.
        self.vbv_size: float = max(
            self.target_bitrate_kbps * 1000.0 * vbv_seconds,
            2.0 * self.gop_bit_budget,
        )

        # Dynamic state.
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
        """Construct a RateController from a shared CodecConfig contract."""
        return cls(
            target_bitrate_kbps=config.target_bitrate_kbps,
            fps=config.fps,
            gop_size=config.gop_size,
            initial_qp=config.qp,
        )

    @property
    def average_bitrate_kbps(self) -> float:
        """Observed average bitrate across all coded frames so far."""
        if self.frames_coded == 0:
            return 0.0
        duration_sec = self.frames_coded / self.fps
        return (self.total_bits_used / duration_sec) / 1000.0

    def get_target_bits(self, frame_type: FrameType = "P") -> float:
        """Return the base GOP-allocated target bit budget for an I or P frame."""
        if frame_type == "I":
            return self.target_i_bits
        if frame_type == "P":
            return self.target_p_bits
        raise ValueError(f"Unsupported frame_type: {frame_type!r}")

    def get_qp(self, frame_type: FrameType = "P") -> int:
        """Return the clamped QP to use for the upcoming frame."""
        if frame_type not in ("I", "P"):
            raise ValueError(f"Unsupported frame_type: {frame_type!r}")
        return self.current_qp

    def reset_gop(self) -> None:
        """Reset GOP bit accounting at the start of a new GOP or scene cut."""
        self.gop_frames_coded = 0
        self.gop_bits_used = 0.0
        self.gop_bits_remaining = self.gop_bit_budget

    def reset(self) -> None:
        """Reset all controller state back to initial values."""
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
        """Update VBV buffer, MAD complexity, and compute the next frame's QP.

        Args:
            bits_used: Actual bits spent encoding the just-finished frame.
            frame_type: Frame type of the just-finished frame ("I" or "P").
            mad: Optional mean absolute difference (complexity) of the frame.

        Returns:
            Updated integer QP clamped to [min_qp, max_qp].
        """
        if bits_used < 0.0:
            raise ValueError("bits_used must be >= 0")

        actual_bits = float(bits_used)
        target_bits = max(self.get_target_bits(frame_type), _MIN_SAFE_BITS)

        # Roll over GOP accounting automatically when a new I-frame starts mid-stream
        # or when the previous GOP reached its nominal length.
        if (frame_type == "I" and self.gop_frames_coded > 0) or (
            self.gop_frames_coded >= self.gop_size
        ):
            self.reset_gop()

        # 1. Update virtual buffer verifier (VBV): d_t = d_{t-1} + R_{t-1} - R_bar.
        self.vbv_fullness = _clamp_float(
            self.vbv_fullness + actual_bits - self.avg_frame_bits,
            -self.vbv_size,
            self.vbv_size,
        )

        # 2. Update cumulative and GOP bit statistics.
        self.frames_coded += 1
        self.total_bits_used += actual_bits
        self.gop_frames_coded += 1
        self.gop_bits_used += actual_bits
        self.gop_bits_remaining = self.gop_bit_budget - self.gop_bits_used

        # 3. Update frame complexity (MAD_t) and compute complexity adjustment term.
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

        # 4. R-Q model adjustment in QP units (6 QP steps double/halve quantization step).
        safe_actual = max(actual_bits, _MIN_SAFE_BITS)
        rq_term = 6.0 * _RQ_RATE_GAIN * math.log2(safe_actual / target_bits)

        # 5. VBV proportional feedback pulls cumulative bitrate error back to zero.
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
        """Convenience wrapper when the encoder reports actual frame size in bytes."""
        return self.update(float(bytes_used) * 8.0, frame_type=frame_type, mad=mad)
