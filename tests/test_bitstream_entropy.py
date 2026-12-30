"""Kiểm thử round-trip tầng bit, Exp-Golomb, RLE ``4x4``, Canonical Huffman và header ``.dvid``."""
import numpy as np
import pytest

from hvc.bitstream import (
    HEADER_SIZE,
    BitReader,
    BitWriter,
    DvidFormatError,
    DvidHeader,
    build_dvid,
    parse_file_header,
    read_frame_header,
    write_frame_header,
)
from hvc.entropy import (
    EOB_SYMBOL,
    TABLE_FORMAT_COMPACT,
    TABLE_FORMAT_PLAN,
    CanonicalHuffmanCodec,
    decode_se,
    decode_ue,
    encode_se,
    encode_ue,
    rle_4x4,
    unrle_4x4,
)


def test_random_odd_bit_lengths_roundtrip():
    """Kiểm chứng ghi và đọc lại 5000 trường bit có độ dài lẻ ngẫu nhiên."""
    rng = np.random.default_rng(0)
    fields = []
    w = BitWriter()
    for _ in range(5000):
        n = int(rng.integers(0, 40))
        v = int(rng.integers(0, 1 << n)) if n else 0
        fields.append((v, n))
        w.write_bits(v, n)
    total = sum(n for _, n in fields)
    assert w.bit_length == total
    r = BitReader(w.to_bytes())
    for v, n in fields:
        assert r.read_bits(n) == v
    assert r.bits_left == (-total) % 8  # chỉ còn phần đệm


def test_single_bits_and_alignment():
    """Kiểm chứng ghi/đọc từng bit đơn lẻ và thao tác căn ranh giới byte."""
    w = BitWriter()
    bits = [1, 0, 1, 1, 0, 0, 1]
    for b in bits:
        w.write_bit(b)
    w.align_byte()
    w.write_bits(0xABCD, 16)
    data = w.to_bytes()
    assert data == bytes([0b10110010, 0xAB, 0xCD])
    r = BitReader(data)
    assert [r.read_bit() for _ in bits] == bits
    r.align_byte()
    assert r.read_bits(16) == 0xABCD


def test_read_past_end_raises():
    """Kiểm chứng ``BitReader`` ném ``DvidFormatError`` khi đọc vượt cuối luồng."""
    r = BitReader(b"\x80")
    r.read_bits(8)
    with pytest.raises(DvidFormatError):
        r.read_bit()


def test_exp_golomb_known_codes():
    """Kiểm chứng mã Exp-Golomb ``ue(v)`` với các giá trị chuẩn ``0..3``."""
    w = BitWriter()
    for v in (0, 1, 2, 3):
        encode_ue(w, v)
    # 1 | 010 | 011 | 00100  -> 1010 0110 0100 (đệm 0)
    assert w.to_bytes() == bytes([0b10100110, 0b01000000])


def test_ue_se_roundtrip_range():
    """Kiểm chứng giải mã ngược chính xác ``ue(v)`` và ``se(v)`` trên ``[-1024, 1024]``."""
    w = BitWriter()
    values = list(range(-1024, 1025))
    for v in values:
        encode_se(w, v)
        encode_ue(w, abs(v))
        w.write_se(v)
        w.write_ue(abs(v))
    r = BitReader(w.to_bytes())
    for v in values:
        assert decode_se(r) == v
        assert decode_ue(r) == abs(v)
        assert r.read_se() == v
        assert r.read_ue() == abs(v)


def test_ue_very_large_value():
    """Kiểm chứng nhánh giải mã chậm của ``ue(v)`` với giá trị rất lớn (``> 2^40``)."""
    w = BitWriter()
    big = (1 << 40) + 12345
    w.write_ue(big)
    assert BitReader(w.to_bytes()).read_ue() == big


def test_rle_4x4_basic():
    """Kiểm chứng mã hóa và giải mã RLE ``4x4`` cho khối toàn 0 và khối thưa."""
    assert rle_4x4(np.zeros(16, dtype=np.int32)) == (0, [])
    c = np.zeros(16, dtype=np.int32)
    c[0], c[3], c[15] = 5, -2, 1
    cbf, syms = rle_4x4(c)
    assert cbf == 1 and syms[-1] == EOB_SYMBOL and len(syms) == 4
    assert np.array_equal(unrle_4x4(syms), c)


def _random_blocks(rng, n):
    """Sinh ngẫu nhiên ``n`` khối 16 hệ số ``4x4`` thưa để kiểm thử RLE và Huffman.

    Args:
        rng: Bộ sinh số ngẫu nhiên NumPy.
        n: Số lượng khối cần sinh.

    Returns:
        Mảng hệ số ``(n, 16)`` kiểu ``int32``.
    """
    blocks = np.zeros((n, 16), dtype=np.int32)
    for b in blocks:
        k = int(rng.integers(0, 7))
        idx = rng.choice(16, size=k, replace=False)
        vals = rng.integers(1, 40, size=k) * rng.choice([-1, 1], size=k)
        b[idx] = vals
    return blocks


@pytest.mark.parametrize("fmt", [TABLE_FORMAT_PLAN, TABLE_FORMAT_COMPACT])
def test_rle_with_canonical_huffman_roundtrip(fmt):
    """Kiểm chứng khôi phục chính xác RLE + Canonical Huffman với định dạng bảng ``fmt``.

    Args:
        fmt: Định dạng tuần tự hóa bảng Huffman (``"plan"`` hoặc ``"compact"``).
    """
    rng = np.random.default_rng(1)
    blocks = _random_blocks(rng, 3000)
    encoded = [rle_4x4(b) for b in blocks]
    codec = CanonicalHuffmanCodec.from_symbols(s for _, syms in encoded for s in syms)

    w = BitWriter()
    codec.serialize(w, fmt)
    for cbf, syms in encoded:
        w.write_bit(cbf)
        for s in syms:
            codec.encode(w, s)

    r = BitReader(w.to_bytes())
    dec = CanonicalHuffmanCodec.deserialize(r, fmt)
    assert dec.codes == codec.codes  # bảng dựng lại khớp 100%
    for b in blocks:
        if r.read_bit() == 0:
            out = np.zeros(16, dtype=np.int32)
        else:
            syms = []
            while True:
                s = dec.decode(r)
                syms.append(s)
                if s == EOB_SYMBOL:
                    break
            out = unrle_4x4(syms)
        assert np.array_equal(out, b)


def test_canonical_codes_are_prefix_free_and_ordered():
    """Kiểm chứng bảng mã chuẩn tắc có tính tiền tố và thỏa đẳng thức Kraft."""
    freqs = {i: int(f) for i, f in enumerate(np.random.default_rng(2).integers(1, 1000, size=200))}
    codec = CanonicalHuffmanCodec.from_frequencies(freqs)
    words = sorted(format(c, f"0{l}b") for c, l in codec.codes.values())
    for a, b in zip(words, words[1:]):
        assert not b.startswith(a)
    kraft = sum(2.0 ** -l for _, l in codec.codes.values())
    assert abs(kraft - 1.0) < 1e-12  # Huffman đầy đủ


def test_huffman_long_codes_beyond_lut():
    """Kiểm chứng giải mã chính xác các mã Huffman dài hơn bảng tra nhanh ``LUT_BITS``."""
    # Tần suất Fibonacci tạo mã dài > LUT_BITS để kiểm tra đường giải mã chậm
    fib = [1, 1]
    while len(fib) < 22:
        fib.append(fib[-1] + fib[-2])
    codec = CanonicalHuffmanCodec.from_frequencies({i: f for i, f in enumerate(fib)})
    assert codec.max_len > CanonicalHuffmanCodec.LUT_BITS
    seq = list(range(22)) * 3
    w = BitWriter()
    for s in seq:
        codec.encode(w, s)
    r = BitReader(w.to_bytes())
    assert [codec.decode(r) for _ in seq] == seq


@pytest.mark.parametrize("fmt", [TABLE_FORMAT_PLAN, TABLE_FORMAT_COMPACT])
def test_huffman_edge_cases_zero_and_one_symbol(fmt):
    """Kiểm chứng hai trường hợp biên của bảng Huffman (0 ký hiệu và 1 ký hiệu).

    Args:
        fmt: Định dạng tuần tự hóa bảng Huffman (``"plan"`` hoặc ``"compact"``).
    """
    empty = CanonicalHuffmanCodec({})
    w = BitWriter()
    empty.serialize(w, fmt)
    assert CanonicalHuffmanCodec.deserialize(BitReader(w.to_bytes()), fmt).num_symbols == 0

    one = CanonicalHuffmanCodec.from_symbols([EOB_SYMBOL] * 7)
    assert one.code_length(EOB_SYMBOL) == 1
    w = BitWriter()
    one.serialize(w, fmt)
    for _ in range(7):
        one.encode(w, EOB_SYMBOL)
    r = BitReader(w.to_bytes())
    dec = CanonicalHuffmanCodec.deserialize(r, fmt)
    assert [dec.decode(r) for _ in range(7)] == [EOB_SYMBOL] * 7


def test_compact_table_is_smaller_than_plan_table():
    """Kiểm chứng định dạng bảng Huffman gọn nhỏ hơn đáng kể so với bảng đầy đủ."""
    rng = np.random.default_rng(3)
    syms = [s for b in _random_blocks(rng, 2000) for s in rle_4x4(b)[1]]
    codec = CanonicalHuffmanCodec.from_symbols(syms)
    assert codec.table_bits(TABLE_FORMAT_COMPACT) < codec.table_bits(TABLE_FORMAT_PLAN) / 2


def _sample_dvid():
    """Tạo một tệp ``.dvid`` mẫu tối giản phục vụ kiểm thử đọc/ghi header.

    Returns:
        Dữ liệu byte của tệp ``.dvid`` mẫu.
    """
    hdr = DvidHeader(orig_w=352, orig_h=288, fps_num=30, fps_den=1, num_frames=2, gop_size=15, base_qp=26, flags=7)
    w = BitWriter()
    write_frame_header(w, "P", 31, 3)
    w.write_bytes(b"abc")
    return build_dvid(hdr, [w.to_bytes()])


def test_dvid_header_roundtrip():
    """Kiểm chứng đóng gói và phân tích đúng cả file header 32 byte lẫn frame header."""
    data = _sample_dvid()
    hdr = parse_file_header(data)
    assert (hdr.orig_w, hdr.orig_h, hdr.fps, hdr.num_frames, hdr.gop_size, hdr.base_qp, hdr.flags) == (
        352, 288, 30.0, 2, 15, 26, 7
    )
    r = BitReader(data, start_byte=HEADER_SIZE)
    assert read_frame_header(r) == ("P", 31, 3)
    assert r.read_bytes(3) == b"abc"


def test_dvid_wrong_magic_detected():
    """Kiểm chứng ``parse_file_header`` từ chối tệp có chuỗi magic không hợp lệ."""
    data = bytearray(_sample_dvid())
    data[0:4] = b"XVID"
    with pytest.raises(DvidFormatError, match="magic"):
        parse_file_header(bytes(data))


def test_dvid_wrong_crc_detected():
    """Kiểm chứng ``parse_file_header`` phát hiện bit bị lật thông qua mã CRC32."""
    data = bytearray(_sample_dvid())
    data[-1] ^= 0x01  # lật 1 bit trong payload
    with pytest.raises(DvidFormatError, match="CRC"):
        parse_file_header(bytes(data))
