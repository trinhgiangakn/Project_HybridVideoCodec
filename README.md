# Project HybridVideoCodec (H.264-lite Zero-Drift DSP)

Hệ thống mã hóa và giải mã video lai không gian -- thời gian (Hybrid H.264-lite Video Codec) bằng Python (NumPy, SciPy, Numba JIT) và giao diện cục bộ Streamlit.

## 1. Cấu trúc phân công 3 thành viên (Cân đối DSP)

| Thành viên | Nhánh Git | Trụ cột DSP | Module sở hữu |
| :--- | :--- | :--- | :--- |
| **Thành viên 1** | `feat/tv1-transform-intra` | BT.601 YCbCr 4:2:0, Causal Intra, Integer 4x4 DCT/IDCT & Deadzone Quant, MJPEG 8x8 DCT, PSNR/SSIM/BD-Rate | `hvc/data_utils.py`, `hvc/color_io.py`, `hvc/intra.py`, `hvc/transform_quant.py`, `hvc/mjpeg_baseline.py`, `hvc/metrics.py`, `hvc/benchmark.py` |
| **Thành viên 2** | `feat/tv2-motion-rdo` | Full Search, Diamond Search, 2D-FFT Phase Correlation (Hann + IFFT2), Median MVP, Lagrangian RDO, VBV/R-Q Rate Control | `hvc/motion_estimation.py`, `hvc/motion_compensation.py`, `hvc/mode_decision.py`, `hvc/rate_control.py`, `scripts/generate_report_figures.py` |
| **Thành viên 3** | `feat/tv3-filters-codec-ui` | 6-tap FIR Half-pixel, In-loop Adaptive Deblocking, BitWriter/Reader `.dvid`, Exp-Golomb + RLE + Canonical Huffman, Zero-Drift Loop, Streamlit UI | `hvc/halfpel_fir.py`, `hvc/deblocking.py`, `hvc/bitstream.py`, `hvc/entropy.py`, `hvc/codec.py`, `app.py` |

## 2. Hợp đồng dữ liệu dùng chung

Tệp `hvc/types.py` được **khóa trên nhánh `main`**. Không thành viên nào tự ý đổi tên trường, `dtype`, thứ tự `(mv_x, mv_y)` hay `MB_4X4_OFFSETS` khi chưa có đồng thuận cả nhóm.

## 3. Cài đặt & Kiểm thử nhanh

```bash
pip install -e .
pytest
streamlit run app.py
```
