"""Dữ liệu tổng hợp dùng chung cho các bài kiểm thử codec."""
import cv2
import numpy as np
import pytest


def make_test_sequence(n=12, w=96, h=72, cut=6, seed=0):
    """Chuỗi RGB có chuyển động tịnh tiến lẻ pixel và một lần chuyển cảnh giả lập tại frame `cut`.

    Kích thước 96x72 cố ý không chia hết cho 16 theo chiều cao để kiểm tra padding.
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
    return make_test_sequence()
