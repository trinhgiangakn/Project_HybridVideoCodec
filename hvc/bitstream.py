"""[TV3] Thao tác cấp bit (BitWriter / BitReader) và container nhị phân .dvid.

File header cố định 32 byte, Little-Endian, định dạng struct "<4sHHHHIIIHBBI":

  Byte    Trường          Kiểu    Ghi chú
  0..3    magic           4s      b"DVID"
  4..5    version         uint16  = 1
  6..7    flags           uint16  bit0 use_halfpel, bit1 use_deblocking, bit2 enable_8x8,
                                  bit3 bảng Huffman compact, bit4 ánh xạ lại mode P-frame
  8..9    orig_w          uint16
  10..11  orig_h          uint16
  12..15  fps_num         uint32
  16..19  fps_den         uint32
  20..23  num_frames      uint32
  24..25  gop_size        uint16
  26      base_qp         uint8
  27      reserved        uint8
  28..31  crc32           uint32  zlib.crc32 của toàn bộ dữ liệu SAU header

Ghi chú: bản kế hoạch ghi "Bytes 4..5: version + flags" và thêm 2 byte dự phòng ở cuối,
cộng lại thành 34 byte. Bố cục trên bỏ 2 byte dự phòng để đúng 32 byte.

Frame header (mỗi frame, bắt đầu ở vị trí byte chẵn):
  frame_type (1 bit: 0 = I, 1 = P), qp (6 bit), căn byte, payload_byte_len (32 bit).
  payload = bảng Canonical Huffman + dữ liệu Macroblock, kết thúc bằng căn byte.
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from fractions import Fraction

from .entropy import decode_se, decode_ue, se_to_ue, ue_code

MAGIC = b"DVID"
VERSION = 1
HEADER_FORMAT = "<4sHHHHIIIHBBI"
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
assert HEADER_SIZE == 32

FLAG_HALFPEL = 1 << 0
FLAG_DEBLOCKING = 1 << 1
FLAG_SUBBLOCK_8X8 = 1 << 2
FLAG_COMPACT_HUFFMAN = 1 << 3
FLAG_PMODE_REMAP = 1 << 4

FRAME_HEADER_BYTES = 5  # 1 byte (type + qp + đệm) + 4 byte payload_byte_len


class DvidFormatError(ValueError):
    """Tệp .dvid sai định dạng (magic, version, CRC hoặc bị cắt cụt)."""


# ----------------------------------------------------------------------------
# BitWriter
# ----------------------------------------------------------------------------
class BitWriter:
    """Ghi bit theo thứ tự MSB trước. Gom bit trong một số nguyên rồi xả ra bytearray."""

    __slots__ = ("_buf", "_acc", "_nacc")

    def __init__(self) -> None:
        self._buf = bytearray()
        self._acc = 0
        self._nacc = 0

    def write_bit(self, bit: int) -> None:
        self.write_bits(1 if bit else 0, 1)

    def write_bits(self, val: int, n: int) -> None:
        if n <= 0:
            if n < 0:
                raise ValueError("Số bit phải >= 0")
            return
        if val < 0 or val >= (1 << n):
            raise ValueError(f"Giá trị {val} không vừa {n} bit")
        self._acc = (self._acc << n) | val
        self._nacc += n
        if self._nacc >= 64:
            nbytes = self._nacc >> 3
            rem = self._nacc & 7
            self._buf += (self._acc >> rem).to_bytes(nbytes, "big")
            self._acc &= (1 << rem) - 1
            self._nacc = rem

    def write_ue(self, v: int) -> None:
        code, n = ue_code(int(v))
        self.write_bits(code, n)

    def write_se(self, k: int) -> None:
        code, n = ue_code(se_to_ue(int(k)))
        self.write_bits(code, n)

    def align_byte(self) -> None:
        pad = (-self._nacc) & 7
        if pad:
            self.write_bits(0, pad)

    def write_bytes(self, data: bytes) -> None:
        if self._nacc & 7:
            raise ValueError("write_bytes cần BitWriter đang căn byte")
        self._flush_full_bytes()
        self._buf += data

    def _flush_full_bytes(self) -> None:
        if self._nacc >= 8:
            nbytes = self._nacc >> 3
            rem = self._nacc & 7
            self._buf += (self._acc >> rem).to_bytes(nbytes, "big")
            self._acc &= (1 << rem) - 1
            self._nacc = rem

    @property
    def bit_length(self) -> int:
        return len(self._buf) * 8 + self._nacc

    def to_bytes(self) -> bytes:
        """Trả dữ liệu đã ghi (phần bit lẻ cuối được đệm 0 tới hết byte), không làm thay đổi writer."""
        out = bytes(self._buf)
        if self._nacc:
            pad = (-self._nacc) & 7
            n = self._nacc + pad
            out += (self._acc << pad).to_bytes(n >> 3, "big")
        return out


# ----------------------------------------------------------------------------
# BitReader
# ----------------------------------------------------------------------------
class BitReader:
    """Đọc bit theo thứ tự MSB trước từ một đối tượng bytes."""

    __slots__ = ("_data", "_pos", "_nbits")

    def __init__(self, data: bytes, start_byte: int = 0) -> None:
        self._data = bytes(data)
        self._pos = start_byte * 8
        self._nbits = len(self._data) * 8

    @property
    def pos(self) -> int:
        """Vị trí hiện tại tính bằng bit."""
        return self._pos

    @property
    def byte_pos(self) -> int:
        return self._pos >> 3

    @property
    def bits_left(self) -> int:
        return self._nbits - self._pos

    def seek_byte(self, byte_pos: int) -> None:
        self._pos = byte_pos * 8

    def read_bit(self) -> int:
        if self._pos >= self._nbits:
            raise DvidFormatError("Đọc vượt quá cuối bitstream")
        b = (self._data[self._pos >> 3] >> (7 - (self._pos & 7))) & 1
        self._pos += 1
        return b

    def read_bits(self, n: int) -> int:
        if n == 0:
            return 0
        if self._pos + n > self._nbits:
            raise DvidFormatError("Đọc vượt quá cuối bitstream")
        val = self._peek(n)
        self._pos += n
        return val

    def peek_bits(self, n: int) -> int:
        """Xem trước n bit mà không dịch con trỏ (phần vượt cuối dữ liệu coi là 0)."""
        if n == 0:
            return 0
        return self._peek(n)

    def _peek(self, n: int) -> int:
        start = self._pos >> 3
        off = self._pos & 7
        nbytes = (off + n + 7) >> 3
        chunk = self._data[start : start + nbytes]
        if len(chunk) < nbytes:
            chunk = chunk + bytes(nbytes - len(chunk))
        val = int.from_bytes(chunk, "big")
        return (val >> (nbytes * 8 - off - n)) & ((1 << n) - 1)

    def skip_bits(self, n: int) -> None:
        if self._pos + n > self._nbits:
            raise DvidFormatError("Đọc vượt quá cuối bitstream")
        self._pos += n

    def read_ue(self) -> int:
        return decode_ue(self)

    def read_se(self) -> int:
        return decode_se(self)

    def align_byte(self) -> None:
        self._pos = (self._pos + 7) & ~7

    def read_bytes(self, n: int) -> bytes:
        if self._pos & 7:
            raise DvidFormatError("read_bytes cần BitReader đang căn byte")
        start = self._pos >> 3
        if start + n > len(self._data):
            raise DvidFormatError("Đọc vượt quá cuối bitstream")
        self._pos += n * 8
        return self._data[start : start + n]


# ----------------------------------------------------------------------------
# File header .dvid
# ----------------------------------------------------------------------------
@dataclass
class DvidHeader:
    orig_w: int
    orig_h: int
    fps_num: int
    fps_den: int
    num_frames: int
    gop_size: int
    base_qp: int
    flags: int = 0
    version: int = VERSION
    crc32: int = 0

    @property
    def fps(self) -> float:
        return self.fps_num / self.fps_den if self.fps_den else 0.0

    def has(self, flag: int) -> bool:
        return bool(self.flags & flag)


def fps_to_fraction(fps: float) -> tuple[int, int]:
    f = Fraction(fps).limit_denominator(1001)
    return f.numerator, f.denominator


def pack_file_header(hdr: DvidHeader, body: bytes) -> bytes:
    """Đóng gói 32 byte header; crc32 được tính trên body (toàn bộ dữ liệu sau header)."""
    crc = zlib.crc32(body) & 0xFFFFFFFF
    hdr.crc32 = crc
    return struct.pack(
        HEADER_FORMAT,
        MAGIC,
        hdr.version,
        hdr.flags,
        hdr.orig_w,
        hdr.orig_h,
        hdr.fps_num,
        hdr.fps_den,
        hdr.num_frames,
        hdr.gop_size,
        hdr.base_qp,
        0,
        crc,
    )


def build_dvid(hdr: DvidHeader, frame_chunks: list[bytes]) -> bytes:
    body = b"".join(frame_chunks)
    return pack_file_header(hdr, body) + body


def parse_file_header(data: bytes, verify_crc: bool = True) -> DvidHeader:
    if len(data) < HEADER_SIZE:
        raise DvidFormatError("Tệp quá ngắn, không đủ 32 byte header")
    (magic, version, flags, w, h, fnum, fden, nfr, gop, qp, _res, crc) = struct.unpack(
        HEADER_FORMAT, data[:HEADER_SIZE]
    )
    if magic != MAGIC:
        raise DvidFormatError(f"Sai magic bytes: {magic!r} (cần {MAGIC!r})")
    if version != VERSION:
        raise DvidFormatError(f"Không hỗ trợ version {version}")
    if verify_crc:
        actual = zlib.crc32(data[HEADER_SIZE:]) & 0xFFFFFFFF
        if actual != crc:
            raise DvidFormatError(f"Sai CRC32: header ghi {crc:#010x}, dữ liệu tính được {actual:#010x}")
    return DvidHeader(w, h, fnum, fden, nfr, gop, qp, flags, version, crc)


# ----------------------------------------------------------------------------
# Frame header
# ----------------------------------------------------------------------------
def write_frame_header(writer: BitWriter, frame_type: str, qp: int, payload_len: int) -> None:
    if not 0 <= qp <= 51:
        raise ValueError(f"QP ngoài [0, 51]: {qp}")
    writer.write_bit(0 if frame_type == "I" else 1)
    writer.write_bits(qp, 6)
    writer.align_byte()
    writer.write_bits(payload_len, 32)


def read_frame_header(reader: BitReader) -> tuple[str, int, int]:
    frame_type = "P" if reader.read_bit() else "I"
    qp = reader.read_bits(6)
    reader.align_byte()
    payload_len = reader.read_bits(32)
    return frame_type, qp, payload_len
