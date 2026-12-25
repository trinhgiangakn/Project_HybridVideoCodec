"""[TV3] Mã hóa nguồn Entropy: Exp-Golomb (ue/se), RLE 4x4 và Canonical Huffman.

Quy ước (mục 5.2 bản kế hoạch):
  * Khối 4x4 toàn 0  -> chỉ 1 bit CBF = 0.
  * Khối có hệ số   -> 1 bit CBF = 1, rồi chuỗi ký hiệu (run_zeros, level) đã gói
                       sym = (run_zeros << 16) | (level + 32768), kết thúc bằng EOB = -1.
  * Ký hiệu được mã bằng bảng Canonical Huffman riêng cho từng frame.

Module này không import bitstream.py: các hàm encode/decode nhận bất kỳ đối tượng
writer/reader nào có write_bits / read_bit / read_bits / peek_bits (duck typing).
"""
from __future__ import annotations

import heapq
from collections import Counter
from typing import Iterable

import numpy as np

EOB_SYMBOL: int = -1
LEVEL_OFFSET: int = 32768
MAX_ABS_LEVEL: int = 32767
MAX_RUN: int = 15

TABLE_FORMAT_PLAN = "plan"  # K (uint16) + K cặp (symbol int32, code_len uint8) — đúng bản kế hoạch
TABLE_FORMAT_COMPACT = "compact"  # Bản gọn: số mã theo từng độ dài + ký hiệu mã bằng ue/se


# ----------------------------------------------------------------------------
# Exp-Golomb
# ----------------------------------------------------------------------------
def ue_code(v: int) -> tuple[int, int]:
    """Trả (code, số_bit) của ue(v). Ví dụ 0->'1', 1->'010', 2->'011', 3->'00100'."""
    if v < 0:
        raise ValueError(f"ue(v) chỉ nhận v >= 0, nhận {v}")
    x = v + 1
    m = x.bit_length() - 1
    return x, 2 * m + 1


def se_to_ue(k: int) -> int:
    """Ánh xạ số có dấu sang không dấu: 0->0, 1->1, -1->2, 2->3, -2->4..."""
    return 2 * k - 1 if k > 0 else -2 * k


def ue_to_se(u: int) -> int:
    return (u + 1) // 2 if (u & 1) else -(u // 2)


def ue_bit_length(v: int) -> int:
    return 2 * ((v + 1).bit_length() - 1) + 1


def se_bit_length(k: int) -> int:
    return ue_bit_length(se_to_ue(k))


def encode_ue(writer, v: int) -> None:
    code, n = ue_code(int(v))
    writer.write_bits(code, n)


def encode_se(writer, k: int) -> None:
    code, n = ue_code(se_to_ue(int(k)))
    writer.write_bits(code, n)


def decode_ue(reader) -> int:
    # Đếm số bit 0 đứng đầu, rồi đọc phần đuôi cùng độ dài.
    peek = reader.peek_bits(32)
    if peek:
        lz = 32 - peek.bit_length()
        reader.skip_bits(lz + 1)
    else:  # đường chậm cho mã rất dài (> 31 bit 0 đứng đầu)
        lz = 0
        while reader.read_bit() == 0:
            lz += 1
    return (1 << lz) - 1 + (reader.read_bits(lz) if lz else 0)


def decode_se(reader) -> int:
    return ue_to_se(decode_ue(reader))


# ----------------------------------------------------------------------------
# RLE cho khối 4x4 (16 hệ số đã quét zigzag)
# ----------------------------------------------------------------------------
def pack_symbol(run: int, level: int) -> int:
    if not (0 <= run <= MAX_RUN):
        raise ValueError(f"run ngoài [0, {MAX_RUN}]: {run}")
    if level == 0 or abs(level) > MAX_ABS_LEVEL:
        raise ValueError(f"level phải khác 0 và |level| <= {MAX_ABS_LEVEL}: {level}")
    return (run << 16) | (level + LEVEL_OFFSET)


def unpack_symbol(sym: int) -> tuple[int, int]:
    return sym >> 16, (sym & 0xFFFF) - LEVEL_OFFSET


def clamp_levels(q: np.ndarray) -> np.ndarray:
    """Kẹp hệ số về [-32767, 32767]. Encoder phải tái tạo bằng giá trị đã kẹp để giữ Zero-Drift."""
    return np.clip(q, -MAX_ABS_LEVEL, MAX_ABS_LEVEL).astype(np.int32, copy=False)


def rle_4x4(coeffs: np.ndarray) -> tuple[int, list[int]]:
    """Mã RLE 1 khối 16 hệ số zigzag.

    Trả (cbf, symbols): cbf = 0 và symbols = [] nếu cả khối bằng 0; ngược lại cbf = 1 và
    symbols là danh sách ký hiệu (run, level) đã gói, luôn kết thúc bằng EOB_SYMBOL.
    """
    c = np.asarray(coeffs).ravel()
    if c.shape[0] != 16:
        raise ValueError(f"rle_4x4 cần đúng 16 hệ số, nhận {c.shape[0]}")
    nz = np.flatnonzero(c)
    if nz.size == 0:
        return 0, []
    symbols: list[int] = []
    prev = -1
    for idx in nz.tolist():
        symbols.append(pack_symbol(idx - prev - 1, int(c[idx])))
        prev = idx
    symbols.append(EOB_SYMBOL)
    return 1, symbols


def unrle_4x4(symbols: Iterable[int]) -> np.ndarray:
    """Ngược của rle_4x4: danh sách ký hiệu (có hoặc không có EOB ở cuối) -> mảng (16,) int32."""
    out = np.zeros(16, dtype=np.int32)
    pos = 0
    for sym in symbols:
        if sym == EOB_SYMBOL:
            break
        run, level = unpack_symbol(sym)
        pos += run
        if pos >= 16:
            raise ValueError("Chuỗi RLE vượt quá 16 hệ số")
        out[pos] = level
        pos += 1
    return out


def estimate_block_bits(coeffs: np.ndarray) -> int:
    """Ước lượng nhanh số bit của 1 khối (phục vụ quyết định chế độ Intra ở codec).

    Xấp xỉ mỗi cặp (run, level) bằng độ dài ue(run) + se(level); không cần bảng Huffman.
    """
    c = np.asarray(coeffs).ravel()
    nz = np.flatnonzero(c)
    if nz.size == 0:
        return 1
    bits = 1 + 2  # CBF + EOB
    prev = -1
    for idx in nz.tolist():
        bits += ue_bit_length(idx - prev - 1) + se_bit_length(int(c[idx]))
        prev = idx
    return bits


# ----------------------------------------------------------------------------
# Canonical Huffman
# ----------------------------------------------------------------------------
def huffman_code_lengths(freqs: dict[int, int]) -> dict[int, int]:
    """Tính độ dài mã Huffman tối ưu (xác định, không phụ thuộc thứ tự dict)."""
    items = sorted((s, f) for s, f in freqs.items() if f > 0)
    if not items:
        return {}
    if len(items) == 1:
        return {items[0][0]: 1}  # 1 ký hiệu duy nhất vẫn phải tốn 1 bit
    # Phần tử heap: (tần suất, khóa phá hòa, danh sách ký hiệu trong nút)
    heap = [(f, i, [s]) for i, (s, f) in enumerate(items)]
    heapq.heapify(heap)
    lengths = {s: 0 for s, _ in items}
    tie = len(heap)
    while len(heap) > 1:
        f1, _, s1 = heapq.heappop(heap)
        f2, _, s2 = heapq.heappop(heap)
        for s in s1:
            lengths[s] += 1
        for s in s2:
            lengths[s] += 1
        heapq.heappush(heap, (f1 + f2, tie, s1 + s2))
        tie += 1
    return lengths


class CanonicalHuffmanCodec:
    """Bảng mã Huffman chuẩn tắc dựng từ danh sách (symbol, code_len).

    Encoder và Decoder cùng gọi _build() trên cùng danh sách đã sắp xếp theo
    (code_len, symbol) nên bảng mã luôn khớp 100%.
    """

    LUT_BITS = 10  # tra bảng nhanh cho các mã dài <= 10 bit

    def __init__(self, code_lengths: dict[int, int]):
        self.code_lengths: dict[int, int] = {int(s): int(l) for s, l in code_lengths.items()}
        self._build()

    # ---- dựng bảng ---------------------------------------------------------
    @classmethod
    def from_frequencies(cls, freqs: dict[int, int]) -> "CanonicalHuffmanCodec":
        return cls(huffman_code_lengths(freqs))

    @classmethod
    def from_symbols(cls, symbols: Iterable[int]) -> "CanonicalHuffmanCodec":
        return cls.from_frequencies(Counter(symbols))

    def sorted_entries(self) -> list[tuple[int, int]]:
        """Danh sách (symbol, code_len) tăng dần theo (code_len, symbol)."""
        return sorted(self.code_lengths.items(), key=lambda e: (e[1], e[0]))

    def _build(self) -> None:
        entries = self.sorted_entries()
        self.num_symbols = len(entries)
        self.max_len = entries[-1][1] if entries else 0
        if entries and entries[0][1] < 1:
            raise ValueError("Độ dài mã phải >= 1")
        self.codes: dict[int, tuple[int, int]] = {}
        # Thông tin cho giải mã theo độ dài: first_code[L], count[L], offset[L]
        self._first = [0] * (self.max_len + 2)
        self._count = [0] * (self.max_len + 2)
        self._offset = [0] * (self.max_len + 2)
        self._symbols = [s for s, _ in entries]
        code = 0
        prev_len = entries[0][1] if entries else 0
        for i, (sym, length) in enumerate(entries):
            if length > prev_len:
                code <<= length - prev_len
                prev_len = length
            if self._count[length] == 0:
                self._first[length] = code
                self._offset[length] = i
            self._count[length] += 1
            self.codes[sym] = (code, length)
            code += 1
        if entries and code > (1 << prev_len):
            raise ValueError("Tập độ dài mã không hợp lệ (vi phạm bất đẳng thức Kraft)")
        # Bảng tra nhanh LUT_BITS bit
        lb = min(self.LUT_BITS, self.max_len) if self.max_len else 0
        self._lut_bits = lb
        self._lut_sym = [None] * (1 << lb) if lb else []
        self._lut_len = [0] * (1 << lb) if lb else []
        for sym, (c, length) in self.codes.items():
            if length <= lb:
                start = c << (lb - length)
                for k in range(start, start + (1 << (lb - length))):
                    self._lut_sym[k] = sym
                    self._lut_len[k] = length

    # ---- mã hóa / giải mã ký hiệu ------------------------------------------
    def encode(self, writer, sym: int) -> None:
        code, length = self.codes[sym]
        writer.write_bits(code, length)

    def code_length(self, sym: int) -> int:
        return self.codes[sym][1]

    def decode(self, reader) -> int:
        if self.num_symbols == 0:
            raise ValueError("Bảng Huffman rỗng nhưng bitstream vẫn yêu cầu ký hiệu")
        lb = self._lut_bits
        peek = reader.peek_bits(lb)
        length = self._lut_len[peek]
        if length:
            reader.skip_bits(length)
            return self._lut_sym[peek]
        # Mã dài hơn LUT_BITS: dò theo từng độ dài
        peek = reader.peek_bits(self.max_len)
        for length in range(lb + 1, self.max_len + 1):
            if self._count[length] == 0:
                continue
            code = peek >> (self.max_len - length)
            idx = code - self._first[length]
            if 0 <= idx < self._count[length]:
                reader.skip_bits(length)
                return self._symbols[self._offset[length] + idx]
        raise ValueError("Mã Huffman không hợp lệ trong bitstream")

    # ---- ghi / đọc bảng trong frame header ---------------------------------
    def serialize(self, writer, fmt: str = TABLE_FORMAT_COMPACT) -> None:
        entries = self.sorted_entries()
        if fmt == TABLE_FORMAT_PLAN:
            if len(entries) > 0xFFFF:
                raise ValueError("Quá 65535 ký hiệu, không vừa trường K (uint16)")
            writer.write_bits(len(entries), 16)
            for sym, length in entries:
                writer.write_bits(sym & 0xFFFFFFFF, 32)
                writer.write_bits(length, 8)
        elif fmt == TABLE_FORMAT_COMPACT:
            encode_ue(writer, len(entries))
            if not entries:
                return
            encode_ue(writer, self.max_len)
            for length in range(1, self.max_len + 1):
                encode_ue(writer, self._count[length])
            for sym, _ in entries:
                if sym == EOB_SYMBOL:
                    encode_ue(writer, 0)
                else:
                    if sym < 0:
                        raise ValueError(f"Ký hiệu không hợp lệ cho bảng compact: {sym}")
                    run, level = unpack_symbol(sym)
                    encode_ue(writer, run + 1)
                    encode_se(writer, level)
        else:
            raise ValueError(f"Định dạng bảng không hỗ trợ: {fmt}")

    @classmethod
    def deserialize(cls, reader, fmt: str = TABLE_FORMAT_COMPACT) -> "CanonicalHuffmanCodec":
        lengths: dict[int, int] = {}
        if fmt == TABLE_FORMAT_PLAN:
            k = reader.read_bits(16)
            for _ in range(k):
                sym = reader.read_bits(32)
                if sym >= 0x80000000:
                    sym -= 1 << 32  # int32 có dấu (EOB = -1)
                lengths[sym] = reader.read_bits(8)
        elif fmt == TABLE_FORMAT_COMPACT:
            k = decode_ue(reader)
            if k == 0:
                return cls({})
            max_len = decode_ue(reader)
            counts = [decode_ue(reader) for _ in range(max_len)]
            if sum(counts) != k:
                raise ValueError("Bảng Huffman compact hỏng: tổng số mã khác K")
            for length, cnt in enumerate(counts, start=1):
                for _ in range(cnt):
                    tag = decode_ue(reader)
                    if tag == 0:
                        sym = EOB_SYMBOL
                    else:
                        sym = pack_symbol(tag - 1, decode_se(reader))
                    lengths[sym] = length
        else:
            raise ValueError(f"Định dạng bảng không hỗ trợ: {fmt}")
        return cls(lengths)

    def table_bits(self, fmt: str = TABLE_FORMAT_COMPACT) -> int:
        """Số bit bảng chiếm trong frame header (dùng để đo/so sánh)."""

        class _Counter:
            n = 0

            def write_bits(self, val, n):
                self.n += n

        c = _Counter()
        self.serialize(c, fmt)
        return c.n
