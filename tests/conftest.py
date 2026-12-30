"""Dữ liệu tổng hợp dùng chung cho các bài kiểm thử codec."""
import cv2
import numpy as np
import pytest


def make_test_sequence(n=12, w=96, h=72, cut=6, seed=0):
    """Tạo chuỗi RGB tổng hợp có chuyển động lẻ pixel và một lần chuyển cảnh tại ``cut``.

    Kích thước mặc định ``96x72`` cố ý không chia hết cho ``16`` theo chiều cao để kiểm tra padding.

    Args:
        n: Tổng số khung hình.
        w: Chiều rộng khung hình (pixel).
        h: Chiều cao khung hình (pixel).
        cut: Chỉ số khung bắt đầu đổi cảnh giả lập.
        seed: Hạt giống sinh nhiễu tất định.

    Returns:
        Danh sách ``n`` mảng khung hình RGB ``(h, w, 3)`` kiểu ``uint8``.
    """
    from skimage import data

    a, b = data.astronaut(), data.coffee()
    rng = np.random.default_rng(seed)
    frames = []
    for i in range(n):
        src = a if i < cut else b
        m = np.float32([[1, 0, -40 - 1.5 * i], [0, 1, -30 - 0.75 * i]])
        f = cv2.warpAffine(src, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        noise = rng.integers(-2, 3, size=f.shape)
        frames.append(np.clip(f.astype(np.int16) + noise, 0, 255).astype(np.uint8))
    return frames


@pytest.fixture(scope="session")
def test_sequence():
    """Fixture pytest cung cấp chuỗi video kiểm thử tổng hợp dùng chung toàn phiên.

    Returns:
        Danh sách khung hình RGB tổng hợp mặc định.
    """
    return make_test_sequence()
