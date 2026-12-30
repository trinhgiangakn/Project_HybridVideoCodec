"""Thao tác cấp bit (``BitWriter`` / ``BitReader``) và container nhị phân ``.dvid``.

File header cố định 32 byte, Little-Endian, định dạng struct ``"<4sHHHHIIIHBBI"``:
    - ``0..3`` ``magic`` (4s): ``b"DVID"``.
    - ``4..5`` ``version`` (uint16): ``1``.
    - ``6..7`` ``flags`` (uint16): bit0 half-pel, bit1 deblocking, bit2 ``P_8x8``,
      bit3 bảng Huffman compact, bit4 ánh xạ lại mã chế độ P-frame.
    - ``8..9`` ``orig_w`` (uint16), ``10..11`` ``orig_h`` (uint16).
    - ``12..15`` ``fps_num`` (uint32), ``16..19`` ``fps_den`` (uint32).
    - ``20..23`` ``num_frames`` (uint32), ``24..25`` ``gop_size`` (uint16).
    - ``26`` ``base_qp`` (uint8), ``27`` ``reserved`` (uint8).
    - ``28..31`` ``crc32`` (uint32): ``zlib.crc32`` của toàn bộ dữ liệu sau header.

Frame header (mỗi frame, căn byte):
    - ``frame_type`` (1 bit: ``0 = I``, ``1 = P``), ``qp`` (6 bit), căn byte,
      ``payload_byte_len`` (32 bit).
    - ``payload`` = bảng Canonical Huffman + dữ liệu Macroblock, kết thúc căn byte.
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
        """Khởi tạo bộ đệm ghi bit rỗng."""
        self._buf = bytearray()
        self._acc = 0
        self._nacc = 0

    def write_bit(self, bit: int) -> None:
        """Ghi một bit đơn lẻ (``0`` hoặc ``1``) vào luồng.

        Args:
            bit: Giá trị bit (mọi giá trị khác ``0`` đều ghi thành ``1``).
        """
        self.write_bits(1 if bit else 0, 1)

    def write_bits(self, val: int, n: int) -> None:
        """Ghi ``n`` bit thấp của số nguyên không âm ``val`` theo thứ tự MSB trước.

        Args:
            val: Giá trị nguyên không âm cần ghi.
            n: Số bit cần ghi (``>= 0``).

        Raises:
            ValueError: Nếu ``n < 0`` hoặc ``val`` không nằm vừa trong ``n`` bit.
        """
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
        """Ghi số nguyên không âm ``v`` bằng mã Exp-Golomb không dấu ``ue(v)``.

        Args:
            v: Số nguyên không âm.
        """
        code, n = ue_code(int(v))
        self.write_bits(code, n)

    def write_se(self, k: int) -> None:
        """Ghi số nguyên có dấu ``k`` bằng mã Exp-Golomb có dấu ``se(k)``.

        Args:
            k: Số nguyên có dấu.
        """
        code, n = ue_code(se_to_ue(int(k)))
        self.write_bits(code, n)

    def align_byte(self) -> None:
        """Đệm thêm các bit ``0`` cho tới ranh giới byte kế tiếp."""
        pad = (-self._nacc) & 7
        if pad:
            self.write_bits(0, pad)

    def write_bytes(self, data: bytes) -> None:
        """Ghi nguyên khối mảng ``data`` khi bộ đệm đang nằm đúng ranh giới byte.

        Args:
            data: Dữ liệu byte cần nối vào luồng.

        Raises:
            ValueError: Nếu bộ ghi bit chưa được căn byte.
        """
        if self._nacc & 7:
            raise ValueError("write_bytes cần BitWriter đang căn byte")
        self._flush_full_bytes()
        self._buf += data

    def _flush_full_bytes(self) -> None:
        """Xả toàn bộ các byte đầy từ thanh ghi tích lũy ``_acc`` ra ``_buf``."""
        if self._nacc >= 8:
            nbytes = self._nacc >> 3
            rem = self._nacc & 7
            self._buf += (self._acc >> rem).to_bytes(nbytes, "big")
            self._acc &= (1 << rem) - 1
            self._nacc = rem

    @property
    def bit_length(self) -> int:
        """Tổng số bit hiện đã ghi vào ``BitWriter``.

        Returns:
            Số bit đã ghi.
        """
        return len(self._buf) * 8 + self._nacc

    def to_bytes(self) -> bytes:
        """Trả dữ liệu đã ghi (bit lẻ cuối được đệm ``0`` tới hết byte) không sửa writer.

        Returns:
            Đối tượng ``bytes`` chứa toàn bộ dữ liệu hiện tại.
        """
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
        """Khởi tạo bộ đọc bit tại vị trí ``start_byte`` của dữ liệu ``data``.

        Args:
            data: Chuỗi byte nguồn.
            start_byte: Vị trí byte bắt đầu đọc (mặc định ``0``).
        """
        self._data = bytes(data)
        self._pos = start_byte * 8
        self._nbits = len(self._data) * 8

    @property
    def pos(self) -> int:
        """Vị trí con trỏ đọc hiện tại tính bằng bit.

        Returns:
            Chỉ số bit hiện tại.
        """
        return self._pos

    @property
    def byte_pos(self) -> int:
        """Vị trí con trỏ đọc hiện tại tính bằng byte (làm tròn xuống).

        Returns:
            Chỉ số byte hiện tại.
        """
        return self._pos >> 3

    @property
    def bits_left(self) -> int:
        """Số bit còn lại chưa đọc trong luồng.

        Returns:
            Số bit còn lại.
        """
        return self._nbits - self._pos

    def seek_byte(self, byte_pos: int) -> None:
        """Di chuyển con trỏ đọc tới ranh giới byte ``byte_pos``.

        Args:
            byte_pos: Vị trí byte đích.
        """
        self._pos = byte_pos * 8

    def read_bit(self) -> int:
        """Đọc một bit đơn lẻ và tăng con trỏ đọc thêm 1 bit.

        Returns:
            Giá trị bit ``0`` hoặc ``1``.

        Raises:
            DvidFormatError: Nếu đọc vượt quá cuối dữ liệu.
        """
        if self._pos >= self._nbits:
            raise DvidFormatError("Đọc vượt quá cuối bitstream")
        b = (self._data[self._pos >> 3] >> (7 - (self._pos & 7))) & 1
        self._pos += 1
        return b

    def read_bits(self, n: int) -> int:
        """Đọc ``n`` bit kế tiếp theo thứ tự MSB trước và dịch con trỏ đọc.

        Args:
            n: Số bit cần đọc.

        Returns:
            Giá trị số nguyên không dấu đọc được.

        Raises:
            DvidFormatError: Nếu đọc vượt quá cuối dữ liệu.
        """
        if n == 0:
            return 0
        if self._pos + n > self._nbits:
            raise DvidFormatError("Đọc vượt quá cuối bitstream")
        val = self._peek(n)
        self._pos += n
        return val

    def peek_bits(self, n: int) -> int:
        """Xem trước ``n`` bit mà không dịch con trỏ (phần vượt cuối dữ liệu coi là ``0``).

        Args:
            n: Số bit cần xem trước.

        Returns:
            Giá trị số nguyên không dấu của ``n`` bit kế tiếp.
        """
        if n == 0:
            return 0
        return self._peek(n)

    def _peek(self, n: int) -> int:
        """Trích xuất giá trị ``n`` bit bắt đầu từ ``_pos`` không thay đổi trạng thái đọc.

        Args:
            n: Số bit cần xem trước.

        Returns:
            Giá trị số nguyên không dấu tương ứng.
        """
        start = self._pos >> 3
        off = self._pos & 7
        nbytes = (off + n + 7) >> 3
        chunk = self._data[start : start + nbytes]
        if len(chunk) < nbytes:
            chunk = chunk + bytes(nbytes - len(chunk))
        val = int.from_bytes(chunk, "big")
        return (val >> (nbytes * 8 - off - n)) & ((1 << n) - 1)

    def skip_bits(self, n: int) -> None:
        """Bỏ qua ``n`` bit kế tiếp bằng cách cộng thẳng vào con trỏ đọc.

        Args:
            n: Số bit cần bỏ qua.

        Raises:
            DvidFormatError: Nếu vượt quá cuối dữ liệu.
        """
        if self._pos + n > self._nbits:
            raise DvidFormatError("Đọc vượt quá cuối bitstream")
        self._pos += n

    def read_ue(self) -> int:
        """Đọc và giải mã một số nguyên Exp-Golomb không dấu ``ue(v)``.

        Returns:
            Giá trị nguyên không dấu.
        """
        return decode_ue(self)

    def read_se(self) -> int:
        """Đọc và giải mã một số nguyên Exp-Golomb có dấu ``se(v)``.

        Returns:
            Giá trị nguyên có dấu.
        """
        return decode_se(self)

    def align_byte(self) -> None:
        """Dịch con trỏ đọc tới ranh giới byte kế tiếp."""
        self._pos = (self._pos + 7) & ~7

    def read_bytes(self, n: int) -> bytes:
        """Đọc ``n`` byte liên tiếp khi con trỏ đang nằm đúng ranh giới byte.

        Args:
            n: Số byte cần đọc.

        Returns:
            Chuỗi ``bytes`` gồm ``n`` byte.

        Raises:
            DvidFormatError: Nếu con trỏ chưa căn byte hoặc vượt cuối dữ liệu.
        """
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
    """Cấu trúc siêu dữ liệu trong header cố định 32 byte của tệp ``.dvid``."""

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
        """Tốc độ khung hình thực tế tính từ phân số ``fps_num / fps_den``.

        Returns:
            Giá trị FPS kiểu ``float`` (``0.0`` nếu ``fps_den == 0``).
        """
        return self.fps_num / self.fps_den if self.fps_den else 0.0

    def has(self, flag: int) -> bool:
        """Kiểm tra một bit cờ cấu hình có đang bật trong ``flags`` hay không.

        Args:
            flag: Mặt nạ bit cờ cần kiểm tra.

        Returns:
            ``True`` nếu cờ được bật.
        """
        return bool(self.flags & flag)


def fps_to_fraction(fps: float) -> tuple[int, int]:
    """Chuyển đổi giá trị FPS số thực sang phân số tối giản ``(fps_num, fps_den)``.

    Args:
        fps: Tốc độ khung hình (khung/giây).

    Returns:
        Cặp ``(numerator, denominator)`` với mẫu số tối đa ``1001``.
    """
    f = Fraction(fps).limit_denominator(1001)
    return f.numerator, f.denominator


def pack_file_header(hdr: DvidHeader, body: bytes) -> bytes:
    """Đóng gói 32 byte header và tính ``crc32`` trên toàn bộ dữ liệu ``body`` sau header.

    Args:
        hdr: Đối tượng :class:`DvidHeader` cần đóng gói.
        body: Toàn bộ phần byte payload sau header.

    Returns:
        Chuỗi đúng 32 byte header.
    """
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
    """Ghép danh sách chunk khung hình kèm header 32 byte và CRC32 thành tệp ``.dvid``.

    Args:
        hdr: Siêu dữ liệu tiêu đề tệp :class:`DvidHeader`.
        frame_chunks: Danh sách dữ liệu byte của từng khung hình theo thứ tự.

    Returns:
        Toàn bộ nội dung tệp nhị phân ``.dvid``.
    """
    body = b"".join(frame_chunks)
    return pack_file_header(hdr, body) + body


def parse_file_header(data: bytes, verify_crc: bool = True) -> DvidHeader:
    """Phân tích và kiểm tra hợp lệ 32 byte header của tệp ``.dvid``.

    Args:
        data: Toàn bộ dữ liệu byte của tệp ``.dvid``.
        verify_crc: Nếu ``True``, kiểm tra mã ``crc32`` trên phần dữ liệu sau header.

    Returns:
        Đối tượng :class:`DvidHeader` đã giải mã.

    Raises:
        DvidFormatError: Nếu tệp quá ngắn, sai magic, sai version hoặc sai CRC32.
    """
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
    """Ghi tiêu đề cố định 5 byte của một khung hình vào ``writer``.

    Args:
        writer: Bộ ghi bit :class:`BitWriter`.
        frame_type: Loại khung hình (``"I"`` hoặc ``"P"``).
        qp: Tham số lượng tử hóa trong đoạn ``[0, 51]``.
        payload_len: Độ dài byte của payload đi ngay sau frame header.

    Raises:
        ValueError: Nếu ``qp`` nằm ngoài đoạn ``[0, 51]``.
    """
    if not 0 <= qp <= 51:
        raise ValueError(f"QP ngoài [0, 51]: {qp}")
    writer.write_bit(0 if frame_type == "I" else 1)
    writer.write_bits(qp, 6)
    writer.align_byte()
    writer.write_bits(payload_len, 32)


def read_frame_header(reader: BitReader) -> tuple[str, int, int]:
    """Đọc tiêu đề cố định 5 byte của một khung hình từ ``reader``.

    Args:
        reader: Bộ đọc bit :class:`BitReader`.

    Returns:
        Bộ ba ``(frame_type, qp, payload_len)``.
    """
    frame_type = "P" if reader.read_bit() else "I"
    qp = reader.read_bits(6)
    reader.align_byte()
    payload_len = reader.read_bits(32)
    return frame_type, qp, payload_len
