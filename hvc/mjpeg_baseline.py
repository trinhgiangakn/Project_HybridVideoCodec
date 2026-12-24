"""Mô hình đối chứng MJPEG Baseline 3 kênh màu (Y, Cb, Cr) với DCT 8x8 và Canonical Huffman."""

from __future__ import annotations

from collections import Counter
import heapq
import struct
from typing import Any, Sequence

import numpy as np

from hvc.color_io import ycbcr420_to_rgb

MJPEG_MAGIC: bytes = b"MJP8"
MJPEG_VERSION: int = 1
EOB_SYMBOL: int = -1
_DC_RUN_TAG: int = 0xFF
_LEVEL_OFFSET: int = 32768
_LEVEL_LIMIT: int = 32767

_FILE_HEADER_STRUCT = struct.Struct("<4sHHHHHI")  # magic, ver, orig_w, orig_h, pad_w, pad_h, n_frames
_FRAME_HEADER_STRUCT = struct.Struct("<BIIB")     # quality, num_symbols, payload_bytes, valid_bits_last
_HUFF_ENTRY_STRUCT = struct.Struct("<iB")         # symbol (int32), code_len (uint8)

# Bảng lượng tử hóa chuẩn ITU-T T.81 (Annex K) tại mức chất lượng Q50.
Q50_LUMA: np.ndarray = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.int32,
)

Q50_CHROMA: np.ndarray = np.array(
    [
        [17, 18, 24, 47, 99, 99, 99, 99],
        [18, 21, 26, 66, 99, 99, 99, 99],
        [24, 26, 56, 99, 99, 99, 99, 99],
        [47, 66, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
    ],
    dtype=np.int32,
)

# Bảng thứ tự quét zigzag 8x8 chuẩn JPEG (ánh xạ vị trí 1D về row * 8 + col).
ZIGZAG_8X8: np.ndarray = np.array(
    [
        0, 1, 8, 16, 9, 2, 3, 10,
        17, 24, 32, 25, 18, 11, 4, 5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63,
    ],
    dtype=np.int32,
)
INV_ZIGZAG_8X8: np.ndarray = np.argsort(ZIGZAG_8X8).astype(np.int32)


def _build_dct_8x8_matrix() -> np.ndarray:
    """Dựng ma trận biến đổi trực giao DCT-II kích thước ``(8, 8)`` kiểu ``float64``.

    Returns:
        Ma trận trực giao ``(8, 8)`` kiểu ``float64`` thỏa ``T @ T.T == I``.
    """
    mat = np.empty((8, 8), dtype=np.float64)
    for k in range(8):
        alpha = np.sqrt(1.0 / 8.0) if k == 0 else np.sqrt(2.0 / 8.0)
        for n in range(8):
            mat[k, n] = alpha * np.cos(((2 * n + 1) * k * np.pi) / 16.0)
    return mat


DCT_8X8: np.ndarray = _build_dct_8x8_matrix()


def scale_quant_matrix(q50: np.ndarray, quality: int) -> np.ndarray:
    """Nhân tỉ lệ bảng lượng tử chuẩn Q50 theo hệ số chất lượng IJG ``quality``.

    Args:
        q50: Bảng lượng tử gốc ``(8, 8)`` (``Q50_LUMA`` hoặc ``Q50_CHROMA``).
        quality: Hệ số chất lượng trong đoạn ``[5, 95]``.

    Returns:
        Bảng lượng tử đã điều chỉnh ``(8, 8)`` kiểu ``int32`` kẹp trong ``[1, 255]``.

    Raises:
        ValueError: Nếu ``quality`` nằm ngoài ``[5, 95]`` hoặc sai kích thước bảng.
    """
    if isinstance(quality, bool) or not isinstance(quality, (int, np.integer)):
        raise ValueError(f"quality phải là số nguyên trong [5, 95], nhận được {quality!r}.")
    q = int(quality)
    if q < 5 or q > 95:
        raise ValueError(f"quality phải nằm trong [5, 95], nhận được {q}.")
    if q50.shape != (8, 8):
        raise ValueError(f"Bảng q50 phải có shape (8, 8), nhận được {q50.shape}.")

    scale = (5000.0 / q) if q < 50 else (200.0 - 2.0 * q)
    q_scaled = np.floor((q50.astype(np.float64) * scale + 50.0) / 100.0)
    return np.clip(q_scaled, 1, 255).astype(np.int32)


def _split_plane_to_8x8(plane: np.ndarray) -> np.ndarray:
    """Tách mặt phẳng ``(H, W)`` (``H, W`` chia hết cho 8) thành lô khối ``(N, 8, 8)``.

    Args:
        plane: Mặt phẳng ảnh 2D ``(H, W)`` có cả hai chiều chia hết cho ``8``.

    Returns:
        Lô ``N = (H // 8) * (W // 8)`` khối ``(N, 8, 8)`` theo thứ tự raster.
    """
    h, w = plane.shape
    return plane.reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)


def _merge_8x8_to_plane(blocks: np.ndarray, height: int, width: int) -> np.ndarray:
    """Ghép lô khối ``(N, 8, 8)`` trở lại mặt phẳng ``(height, width)``.

    Args:
        blocks: Lô khối ``(N, 8, 8)`` theo thứ tự raster.
        height: Chiều cao mặt phẳng cần khôi phục (chia hết cho ``8``).
        width: Chiều rộng mặt phẳng cần khôi phục (chia hết cho ``8``).

    Returns:
        Mặt phẳng ảnh 2D ``(height, width)``.
    """
    return (
        blocks.reshape(height // 8, width // 8, 8, 8)
        .transpose(0, 2, 1, 3)
        .reshape(height, width)
    )


def _forward_dct_quant_plane(plane: np.ndarray, q_mat: np.ndarray) -> np.ndarray:
    """Dịch mức -128, biến đổi DCT 8x8, lượng tử hóa và quét zigzag cho 1 kênh ảnh.

    Args:
        plane: Mảng 2D ``(H, W)`` kiểu ``uint8`` có ``H, W`` chia hết cho 8.
        q_mat: Bảng lượng tử ``(8, 8)`` kiểu ``int32``.

    Returns:
        Mảng hệ số lượng tử hóa đã quét zigzag ``(N, 64)`` kiểu ``int32``.
    """
    blocks = _split_plane_to_8x8(plane).astype(np.float64) - 128.0
    coeffs = (DCT_8X8 @ blocks) @ DCT_8X8.T
    quantized = np.rint(coeffs / q_mat.astype(np.float64)).astype(np.int32)
    flat = quantized.reshape(-1, 64)
    return np.ascontiguousarray(flat[:, ZIGZAG_8X8])


def _inverse_dequant_idct_plane(
    zz_blocks: np.ndarray,
    q_mat: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    """Đảo zigzag, giải lượng tử, biến đổi IDCT 8x8 và kẹp biên ``[0, 255]`` cho 1 kênh ảnh.

    Args:
        zz_blocks: Mảng hệ số đã quét zigzag ``(N, 64)`` kiểu ``int32``.
        q_mat: Bảng lượng tử ``(8, 8)`` kiểu ``int32``.
        height: Chiều cao mặt phẳng đầu ra.
        width: Chiều rộng mặt phẳng đầu ra.

    Returns:
        Mặt phẳng ảnh tái tạo ``(height, width)`` kiểu ``uint8``.
    """
    q_blocks = zz_blocks[:, INV_ZIGZAG_8X8].reshape(-1, 8, 8).astype(np.float64)
    coeffs = q_blocks * q_mat.astype(np.float64)
    # Do DCT_8X8 trực giao nên nghịch đảo của nó chính là ma trận chuyển vị.
    rec_blocks = (DCT_8X8.T @ coeffs) @ DCT_8X8 + 128.0
    plane = _merge_8x8_to_plane(rec_blocks, height, width)
    return np.ascontiguousarray(np.clip(np.rint(plane), 0, 255).astype(np.uint8))


def _rle_encode_plane(zz_blocks: np.ndarray) -> list[int]:
    """Mã hóa DPCM cho hệ số DC và RLE ``(run, level)`` cho 63 hệ số AC mỗi khối 8x8.

    Quy ước đóng gói không chồng lấn vào số nguyên 32-bit:
    - Ký hiệu DC: ``(0xFF << 16) | (dc_diff + 32768)``.
    - Ký hiệu AC: ``(run << 16) | (level + 32768)`` với ``0 <= run <= 62``.
    - Kết thúc khối: ``EOB_SYMBOL = -1``.

    Args:
        zz_blocks: Lô hệ số 8x8 đã quét zigzag ``(N, 64)`` kiểu ``int32``.

    Returns:
        Danh sách ký hiệu số nguyên của toàn bộ mặt phẳng.
    """
    symbols: list[int] = []
    prev_dc = 0
    for row in zz_blocks:
        dc = int(row[0])
        dc_diff = max(-_LEVEL_LIMIT, min(_LEVEL_LIMIT, dc - prev_dc))
        prev_dc = dc
        symbols.append((_DC_RUN_TAG << 16) | (dc_diff + _LEVEL_OFFSET))

        zero_run = 0
        for idx in range(1, 64):
            val = int(row[idx])
            if val == 0:
                zero_run += 1
            else:
                level = max(-_LEVEL_LIMIT, min(_LEVEL_LIMIT, val))
                symbols.append((zero_run << 16) | (level + _LEVEL_OFFSET))
                zero_run = 0
        symbols.append(EOB_SYMBOL)
    return symbols


def _rle_decode_plane(
    symbols: Sequence[int],
    start_idx: int,
    num_blocks: int,
) -> tuple[np.ndarray, int]:
    """Giải mã ``num_blocks`` khối 8x8 từ chuỗi ký hiệu DPCM + RLE.

    Args:
        symbols: Chuỗi ký hiệu đã giải mã Huffman của cả khung hình.
        start_idx: Vị trí bắt đầu của mặt phẳng hiện tại trong ``symbols``.
        num_blocks: Số lượng khối 8x8 cần khôi phục.

    Returns:
        Bộ ``(zz_blocks, next_idx)`` gồm mảng ``(num_blocks, 64)`` kiểu ``int32``
        và chỉ số ký hiệu tiếp theo chưa đọc.

    Raises:
        ValueError: Nếu luồng ký hiệu bị cắt cụt hoặc sai cấu trúc khối.
    """
    out = np.zeros((num_blocks, 64), dtype=np.int32)
    pos = start_idx
    total = len(symbols)
    prev_dc = 0

    for b in range(num_blocks):
        if pos >= total:
            raise ValueError("Luồng ký hiệu MJPEG bị cắt cụt khi đọc hệ số DC.")
        dc_sym = symbols[pos]
        pos += 1
        if (dc_sym >> 16) != _DC_RUN_TAG:
            raise ValueError("Ký hiệu đầu khối MJPEG không phải thẻ DC hợp lệ.")
        dc_diff = (dc_sym & 0xFFFF) - _LEVEL_OFFSET
        dc_val = prev_dc + dc_diff
        prev_dc = dc_val
        out[b, 0] = dc_val

        ac_idx = 1
        while True:
            if pos >= total:
                raise ValueError("Luồng ký hiệu MJPEG bị cắt cụt trước EOB.")
            sym = symbols[pos]
            pos += 1
            if sym == EOB_SYMBOL:
                break
            run = sym >> 16
            level = (sym & 0xFFFF) - _LEVEL_OFFSET
            ac_idx += run
            if ac_idx >= 64:
                raise ValueError("Chỉ số hệ số AC vượt quá kích thước khối 8x8.")
            out[b, ac_idx] = level
            ac_idx += 1

    return out, pos


class _CanonicalHuffman:
    """Bộ mã Huffman chuẩn tắc (Canonical Huffman) tối ưu hóa đóng gói bảng và giải mã."""

    def __init__(self, sym_lengths: list[tuple[int, int]]) -> None:
        """Khởi tạo bảng mã chuẩn tắc từ danh sách ``(symbol, code_len)``.

        Args:
            sym_lengths: Danh sách cặp ``(symbol, code_len)`` đã được sắp tăng dần
                theo ``(code_len, symbol)``.
        """
        self.sym_lengths = sym_lengths
        self.encode_map: dict[int, tuple[int, int]] = {}
        self.max_len = 0

        # Các bảng tra giải mã nhanh theo độ dài bit mà không cần dựng lại cây.
        self._ordered_syms: list[int] = [sym for sym, _ in sym_lengths]
        self._first_code: dict[int, int] = {}
        self._first_idx: dict[int, int] = {}
        self._count: dict[int, int] = {}

        code = 0
        prev_len = 0
        for idx, (sym, length) in enumerate(sym_lengths):
            if length > prev_len:
                code <<= length - prev_len
                self._first_code[length] = code
                self._first_idx[length] = idx
                self._count[length] = 0
                prev_len = length
            self._count[length] += 1
            self.encode_map[sym] = (code, length)
            code += 1
        self.max_len = prev_len

    @classmethod
    def from_symbols(cls, symbols: Sequence[int]) -> "_CanonicalHuffman":
        """Dựng bảng mã Huffman chuẩn tắc từ tần suất xuất hiện của ``symbols``.

        Args:
            symbols: Chuỗi ký hiệu số nguyên đầu vào dùng để thống kê tần suất.

        Returns:
            Thực thể :class:`_CanonicalHuffman` đã sinh đầy đủ mã chuẩn tắc.
        """
        freqs = Counter(symbols)
        if not freqs:
            return cls([])

        if len(freqs) == 1:
            only_sym = next(iter(freqs))
            return cls([(only_sym, 1)])

        # Dùng biến đếm tie-breaker để heap không bao giờ so sánh trực tiếp cấu trúc nút.
        heap: list[tuple[int, int, Any]] = []
        counter = 0
        for sym, freq in freqs.items():
            heapq.heappush(heap, (freq, counter, sym))
            counter += 1

        while len(heap) > 1:
            f1, _, n1 = heapq.heappop(heap)
            f2, _, n2 = heapq.heappop(heap)
            heapq.heappush(heap, (f1 + f2, counter, (n1, n2)))
            counter += 1

        lengths: list[tuple[int, int]] = []
        stack: list[tuple[Any, int]] = [(heap[0][2], 0)]
        while stack:
            node, depth = stack.pop()
            if isinstance(node, tuple):
                stack.append((node[0], depth + 1))
                stack.append((node[1], depth + 1))
            else:
                lengths.append((node, max(1, depth)))

        lengths.sort(key=lambda item: (item[1], item[0]))
        return cls(lengths)

    def serialize_entries(self) -> bytes:
        """Tuần tự hóa bảng ``(symbol: int32, code_len: uint8)`` thành chuỗi byte.

        Returns:
            Chuỗi byte nhị phân gồm ``5 * len(self.sym_lengths)`` bytes (Little-Endian).
        """
        buf = bytearray(_HUFF_ENTRY_STRUCT.size * len(self.sym_lengths))
        offset = 0
        for sym, length in self.sym_lengths:
            _HUFF_ENTRY_STRUCT.pack_into(buf, offset, sym, length)
            offset += _HUFF_ENTRY_STRUCT.size
        return bytes(buf)

    @classmethod
    def deserialize_entries(cls, data: bytes, num_symbols: int) -> "_CanonicalHuffman":
        """Khôi phục bảng mã Huffman chuẩn tắc từ ``num_symbols`` bản ghi nhị phân.

        Args:
            data: Chuỗi byte chứa bảng mã đã tuần tự hóa (``5`` bytes mỗi ký hiệu).
            num_symbols: Số lượng cặp ``(symbol, code_len)`` cần đọc.

        Returns:
            Thực thể :class:`_CanonicalHuffman` sẵn sàng giải mã.
        """
        entries: list[tuple[int, int]] = []
        stride = _HUFF_ENTRY_STRUCT.size
        for i in range(num_symbols):
            sym, length = _HUFF_ENTRY_STRUCT.unpack_from(data, i * stride)
            entries.append((sym, length))
        entries.sort(key=lambda item: (item[1], item[0]))
        return cls(entries)

    def encode_to_bytes(self, symbols: Sequence[int]) -> tuple[bytes, int]:
        """Mã hóa danh sách ký hiệu thành ``(payload_bytes, valid_bits_last_byte)``.

        Args:
            symbols: Danh sách ký hiệu cần mã hóa theo thứ tự.

        Returns:
            Bộ ``(payload_bytes, valid_bits_last)`` với ``valid_bits_last`` nằm trong ``1..8``
            (hoặc ``0`` khi ``symbols`` rỗng).
        """
        if not symbols:
            return b"", 0

        out = bytearray()
        bit_buf = 0
        bit_len = 0
        enc = self.encode_map

        for sym in symbols:
            code, length = enc[sym]
            bit_buf = (bit_buf << length) | code
            bit_len += length
            while bit_len >= 8:
                bit_len -= 8
                out.append((bit_buf >> bit_len) & 0xFF)
                bit_buf &= (1 << bit_len) - 1

        if bit_len > 0:
            out.append((bit_buf << (8 - bit_len)) & 0xFF)
            return bytes(out), bit_len
        return bytes(out), 8

    def decode_from_bytes(
        self,
        payload: bytes,
        valid_bits_last: int,
        expected_symbols: int,
    ) -> list[int]:
        """Giải mã chuỗi byte về danh sách ký hiệu chuẩn tắc.

        Args:
            payload: Chuỗi byte nén chứa luồng bit Huffman (MSB-first).
            valid_bits_last: Số bit hợp lệ ``1..8`` trong byte cuối cùng của ``payload``.
            expected_symbols: Số lượng ký hiệu tối đa cần giải mã.

        Returns:
            Danh sách ký hiệu số nguyên đã khôi phục.

        Raises:
            ValueError: Nếu luồng bit không khớp bất kỳ mã nào trong phạm vi ``self.max_len``.
        """
        if not payload or expected_symbols == 0:
            return []

        total_bits = (len(payload) - 1) * 8 + valid_bits_last
        decoded: list[int] = []
        first_code = self._first_code
        first_idx = self._first_idx
        count = self._count
        ordered = self._ordered_syms

        byte_idx = 0
        bit_pos = 0
        bits_read = 0
        cur_code = 0
        cur_len = 0

        while len(decoded) < expected_symbols and bits_read < total_bits:
            bit = (payload[byte_idx] >> (7 - bit_pos)) & 1
            bit_pos += 1
            if bit_pos == 8:
                bit_pos = 0
                byte_idx += 1
            bits_read += 1

            cur_code = (cur_code << 1) | bit
            cur_len += 1
            cnt = count.get(cur_len, 0)
            if cnt > 0:
                base = first_code[cur_len]
                if base <= cur_code < base + cnt:
                    decoded.append(ordered[first_idx[cur_len] + (cur_code - base)])
                    cur_code = 0
                    cur_len = 0
                    continue
            if cur_len > self.max_len:
                raise ValueError("Dữ liệu bit Huffman MJPEG bị lỗi hoặc không đồng bộ.")

        return decoded


def encode_mjpeg(
    frames_ycbcr: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    quality: int = 50,
    orig_shape: tuple[int, int] | None = None,
) -> tuple[bytes, list[np.ndarray], dict[str, Any]]:
    """Mã hóa chuỗi YCbCr 4:2:0 theo chuẩn MJPEG 3 kênh có đầy đủ frame header.

    Mỗi khung hình lưu hệ số ``quality``, bảng mã Canonical Huffman riêng và
    dữ liệu bit của đủ 3 kênh ``Y, Cb, Cr`` để đảm bảo phép so sánh dung lượng
    với chuẩn ``.dvid`` là công bằng.

    Args:
        frames_ycbcr: Danh sách bộ ``(y, cb, cr)`` kiểu ``uint8``, với kích thước
            ``y`` chia hết cho 16 và ``cb, cr`` bằng một nửa ``y``.
        quality: Hệ số chất lượng JPEG trong đoạn ``[5, 95]`` (mặc định ``50``).
        orig_shape: Cặp ``(orig_h, orig_w)`` dùng để cắt bỏ phần đệm khi xuất RGB.
            Nếu ``None``, giữ nguyên kích thước của ``y``.

    Returns:
        Bộ ba ``(bitstream_bytes, rec_rgb, stats)``:
        - ``bitstream_bytes``: Toàn bộ tệp nhị phân MJPEG đã đóng gói.
        - ``rec_rgb``: Danh sách khung hình RGB ``uint8`` sau giải lượng tử/IDCT.
        - ``stats``: Từ điển thống kê ``num_frames``, ``quality``, ``total_bytes``,
          ``bytes_per_frame`` và ``header_bytes``.

    Raises:
        ValueError: Nếu danh sách khung hình rỗng, sai kích thước hoặc ``quality`` lỗi.
    """
    if not frames_ycbcr:
        raise ValueError("Chuỗi frames_ycbcr không được rỗng.")

    q_luma = scale_quant_matrix(Q50_LUMA, quality)
    q_chroma = scale_quant_matrix(Q50_CHROMA, quality)

    y0, cb0, cr0 = frames_ycbcr[0]
    padded_h, padded_w = y0.shape
    if padded_h % 16 != 0 or padded_w % 16 != 0:
        raise ValueError(f"Kích thước kênh Y phải chia hết cho 16, nhận được {y0.shape}.")
    if cb0.shape != (padded_h // 2, padded_w // 2) or cr0.shape != cb0.shape:
        raise ValueError("Kích thước kênh Cb/Cr phải bằng một nửa kênh Y.")

    if orig_shape is None:
        orig_h, orig_w = padded_h, padded_w
    else:
        orig_h, orig_w = orig_shape

    bitstream = bytearray(
        _FILE_HEADER_STRUCT.pack(
            MJPEG_MAGIC,
            MJPEG_VERSION,
            orig_w,
            orig_h,
            padded_w,
            padded_h,
            len(frames_ycbcr),
        )
    )
    header_bytes = _FILE_HEADER_STRUCT.size
    bytes_per_frame: list[int] = []
    rec_rgb: list[np.ndarray] = []

    c_h, c_w = padded_h // 2, padded_w // 2
    for y, cb, cr in frames_ycbcr:
        if y.shape != (padded_h, padded_w) or cb.shape != (c_h, c_w) or cr.shape != (c_h, c_w):
            raise ValueError("Mọi khung hình trong chuỗi MJPEG phải có cùng kích thước.")
        if y.dtype != np.uint8 or cb.dtype != np.uint8 or cr.dtype != np.uint8:
            raise ValueError("Các kênh y, cb, cr phải có dtype uint8.")

        zz_y = _forward_dct_quant_plane(y, q_luma)
        zz_cb = _forward_dct_quant_plane(cb, q_chroma)
        zz_cr = _forward_dct_quant_plane(cr, q_chroma)

        # Gộp chuỗi ký hiệu theo đúng thứ tự Y -> Cb -> Cr của khung hình.
        symbols = (
            _rle_encode_plane(zz_y)
            + _rle_encode_plane(zz_cb)
            + _rle_encode_plane(zz_cr)
        )
        codec = _CanonicalHuffman.from_symbols(symbols)
        table_bytes = codec.serialize_entries()
        payload_bytes, valid_bits_last = codec.encode_to_bytes(symbols)

        frame_hdr = _FRAME_HEADER_STRUCT.pack(
            int(quality),
            len(codec.sym_lengths),
            len(payload_bytes),
            valid_bits_last,
        )
        bitstream.extend(frame_hdr)
        bitstream.extend(table_bytes)
        bitstream.extend(payload_bytes)

        frame_hdr_size = len(frame_hdr) + len(table_bytes)
        header_bytes += frame_hdr_size
        bytes_per_frame.append(frame_hdr_size + len(payload_bytes))

        rec_y = _inverse_dequant_idct_plane(zz_y, q_luma, padded_h, padded_w)
        rec_cb = _inverse_dequant_idct_plane(zz_cb, q_chroma, c_h, c_w)
        rec_cr = _inverse_dequant_idct_plane(zz_cr, q_chroma, c_h, c_w)
        rec_rgb.append(ycbcr420_to_rgb(rec_y, rec_cb, rec_cr, orig_h=orig_h, orig_w=orig_w))

    stats: dict[str, Any] = {
        "num_frames": len(frames_ycbcr),
        "quality": int(quality),
        "total_bytes": len(bitstream),
        "header_bytes": header_bytes,
        "bytes_per_frame": bytes_per_frame,
    }
    return bytes(bitstream), rec_rgb, stats


def decode_mjpeg(bitstream_bytes: bytes) -> list[np.ndarray]:
    """Giải mã độc lập chuỗi byte MJPEG Baseline về danh sách khung hình RGB ``uint8``.

    Args:
        bitstream_bytes: Dữ liệu nhị phân do :func:`encode_mjpeg` tạo ra.

    Returns:
        Danh sách khung hình RGB kích thước ``(orig_h, orig_w, 3)`` kiểu ``uint8``.

    Raises:
        ValueError: Nếu magic bytes sai, phiên bản không khớp hoặc dữ liệu bị cắt cụt.
    """
    if len(bitstream_bytes) < _FILE_HEADER_STRUCT.size:
        raise ValueError("Dữ liệu MJPEG quá ngắn, thiếu file header.")

    magic, version, orig_w, orig_h, padded_w, padded_h, num_frames = _FILE_HEADER_STRUCT.unpack_from(
        bitstream_bytes, 0
    )
    if magic != MJPEG_MAGIC:
        raise ValueError(f"Magic bytes MJPEG không hợp lệ: {magic!r}.")
    if version != MJPEG_VERSION:
        raise ValueError(f"Phiên bản MJPEG không được hỗ trợ: {version}.")

    c_h, c_w = padded_h // 2, padded_w // 2
    n_blocks_y = (padded_h // 8) * (padded_w // 8)
    n_blocks_c = (c_h // 8) * (c_w // 8)
    # Mỗi khối 8x8 có tối đa 1 DC + 63 AC + 1 EOB = 65 ký hiệu.
    max_symbols_per_frame = (n_blocks_y + 2 * n_blocks_c) * 65

    offset = _FILE_HEADER_STRUCT.size
    entry_stride = _HUFF_ENTRY_STRUCT.size
    frames_rgb: list[np.ndarray] = []

    for _ in range(num_frames):
        if offset + _FRAME_HEADER_STRUCT.size > len(bitstream_bytes):
            raise ValueError("Dữ liệu MJPEG bị cắt cụt ở frame header.")
        quality, num_symbols, payload_len, valid_bits_last = _FRAME_HEADER_STRUCT.unpack_from(
            bitstream_bytes, offset
        )
        offset += _FRAME_HEADER_STRUCT.size

        table_len = num_symbols * entry_stride
        if offset + table_len + payload_len > len(bitstream_bytes):
            raise ValueError("Dữ liệu MJPEG bị cắt cụt ở bảng Huffman hoặc payload.")
        table_data = bitstream_bytes[offset : offset + table_len]
        offset += table_len
        payload = bitstream_bytes[offset : offset + payload_len]
        offset += payload_len

        codec = _CanonicalHuffman.deserialize_entries(table_data, num_symbols)
        symbols = codec.decode_from_bytes(payload, valid_bits_last, max_symbols_per_frame)

        zz_y, pos = _rle_decode_plane(symbols, 0, n_blocks_y)
        zz_cb, pos = _rle_decode_plane(symbols, pos, n_blocks_c)
        zz_cr, _ = _rle_decode_plane(symbols, pos, n_blocks_c)

        q_luma = scale_quant_matrix(Q50_LUMA, quality)
        q_chroma = scale_quant_matrix(Q50_CHROMA, quality)
        rec_y = _inverse_dequant_idct_plane(zz_y, q_luma, padded_h, padded_w)
        rec_cb = _inverse_dequant_idct_plane(zz_cb, q_chroma, c_h, c_w)
        rec_cr = _inverse_dequant_idct_plane(zz_cr, q_chroma, c_h, c_w)
        frames_rgb.append(ycbcr420_to_rgb(rec_y, rec_cb, rec_cr, orig_h=orig_h, orig_w=orig_w))

    return frames_rgb
