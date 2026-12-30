# Project HybridVideoCodec (H.264-lite Zero-Drift DSP)

Hệ thống mã hóa và giải mã video lai (**Hybrid H.264-lite Video Codec**) được tự cài đặt từ nguyên lý toán học bằng Python (**NumPy**, **SciPy**, **Numba JIT**), đi kèm định dạng nhị phân thực **`.dvid`**, mô hình đối chứng **MJPEG Baseline 3 kênh màu**, giao diện tương tác **Streamlit Video DSP Studio** và bộ **85 bài kiểm thử tự động `pytest`**.

> Project cuối kỳ môn **Lập trình DSP** — Khoa Điện tử Viễn thông, Trường Đại học Công nghệ (UET), ĐHQGHN.

---

## 1. Tổng quan & Điểm nổi bật

- **Tự cài đặt trọn vẹn các khối DSP cốt lõi:** đệm biên bội số 16 và chuyển đổi màu BT.601 dải đầy đủ (quy ước JFIF) YCbCr 4:2:0, dự đoán nội khung nhân quả (Causal Intra), biến đổi trực giao số nguyên Integer 4×4 DCT/IDCT & lượng tử hóa Deadzone, 3 thuật toán ước lượng chuyển động (Full Search, Diamond Search, 2D-FFT Phase Correlation), bộ lọc nội suy FIR 6-tap Half-pixel, bộ lọc khử khối thích nghi trong vòng lặp (In-loop Adaptive Deblocking Filter) và điều khiển tốc độ vòng đóng CBR/VBV.
- **Khớp bit tuyệt đối (Zero-Drift 100%):** vòng tái tạo cục bộ của bộ mã hóa và bộ giải mã độc lập dùng chung hàm tái tạo Macroblock và bộ lọc khử khối, đảm bảo `np.array_equal == True` trên cả 3 kênh `Y, Cb, Cr` qua mọi tổ hợp cấu hình.
- **Định dạng container nhị phân `.dvid` thực tế:** header cố định 32 byte (magic `b"DVID"`, cờ cấu hình, FPS, GOP, QP, kiểm lỗi `CRC32`), hỗ trợ cả 2 hồ sơ bitstream (`optimized` với bảng Canonical Huffman gọn + ánh xạ mode P-frame, và `plan` đầy đủ).
- **Đánh giá định lượng minh bạch:** đối chứng trực tiếp với MJPEG Baseline 3 kênh màu (có header `MJP8` và bảng Huffman riêng theo khung) trên bộ 4 chuỗi chuẩn CIF (`foreman`, `akiyo`, `mobile`, `coastguard`), kèm kịch bản đối chứng bổ sung với `libjpeg` (Pillow 4:2:0, `scripts/compare_libjpeg.py`) qua PSNR, YUV-PSNR (trọng số ITU `6:1:1`), SSIM (cửa sổ Gauss 11×11), bitrate thực tế trên đĩa, BD-Rate và BD-PSNR (nội suy PCHIP).
- **Giao diện web trực quan 3 tab:** phát song song 3 luồng video (Gốc / MJPEG / Hybrid `.dvid`), soi ảnh tĩnh pixel gốc, kiểm tra trường vector chuyển động / bản đồ chế độ MB / phần dư / Deblocking theo từng frame, quét R–D và chạy ablation trực tiếp trên trình duyệt.

---

## 2. Kiến trúc hệ thống & Các trụ cột DSP

### Sơ đồ luồng xử lý tổng thể

```mermaid
flowchart LR
    subgraph ENC["Bộ mã hóa lai (Zero-Drift Encoder)"]
        A["Đệm biên x16 -> YCbCr 4:2:0"] --> B["Phát hiện đổi cảnh & Chia GOP (I / P)"]
        B --> C["Dự đoán Intra / Inter (ME + MC + RDO)"]
        B --> D["Trừ tạo phần dư"]
        C --> D
        D --> E["Integer 4x4 DCT & Lượng tử hóa Deadzone"]
        E --> F["Entropy (Exp-Golomb + RLE + Canonical Huffman)"]
        E --> G["Giải lượng tử & Inverse 4x4 IDCT"]
        G --> H["Cộng dự đoán & In-loop Deblocking"]
        C --> H
        H --> I["DPB & Bộ lọc 6-tap FIR Half-pel"]
        I --> C
        F --> J["CBR Rate Control (VBV & Cập nhật QP)"]
        J -.-> E
    end

    F --> K["Tệp nhị phân .dvid (Header 32B + CRC32)"]

    subgraph DEC["Bộ giải mã độc lập (Standalone Decoder)"]
        K --> L["Giải mã BitReader & Entropy"]
        L --> M["Giải lượng tử & Inverse 4x4 IDCT"]
        M --> N["Cộng dự đoán & In-loop Deblocking"]
        N --> O["DPB & Tái tạo Intra / MC 6-tap FIR"]
        O --> N
        N --> P["Xuất RGB tái tạo"]
    end
```

### 6 trụ cột DSP đã cài đặt

| Nhóm kỹ thuật | Module chính | Chi tiết cài đặt |
| :--- | :--- | :--- |
| **1. Không gian màu & dữ liệu** | `hvc/data_utils.py`, `hvc/color_io.py` | Đọc `.y4m`, `.yuv`, `.mp4` và tải 4 chuỗi CIF; đệm biên `edge` bội số 16; chuyển đổi BT.601 RGB ↔ YCbCr 4:2:0 bằng box filter 2×2 `(a+b+c+d+2)>>2` và nội suy song tuyến tính khớp tâm. |
| **2. Dự đoán nội khung & biến đổi** | `hvc/intra.py`, `hvc/transform_quant.py` | Causal Intra (`VERTICAL`, `HORIZONTAL`, `DC`, `PLANAR_DIAG`) cho Luma 16×16/8×8 và Chroma 8×8; Integer 4×4 DCT/IDCT chuẩn H.264, bảng `MF`/`V`, lượng tử hóa Deadzone (Intra `1/3`, Inter `1/6`) và quét `ZIGZAG_4X4`. |
| **3. Ước lượng & bù chuyển động** | `hvc/motion_estimation.py`, `hvc/motion_compensation.py` | Full Search, Diamond Search (LDSP + SDSP) và 2D-FFT Phase Correlation (cửa sổ Hann 2D + phổ chéo chuẩn hóa + IFFT2 + nội suy parabol) kèm tinh chỉnh 8 điểm half-pel; Median MVP nhân quả và nội suy Chroma 1/4-pel. |
| **4. RDO & Rate Control** | `hvc/mode_decision.py`, `hvc/rate_control.py` | Phát hiện chuyển cảnh (`MAD >= 28` và tương quan histogram `< 0.65`); tối ưu Lagrangian $J = D + \lambda(QP) R$ giữa `P_SKIP`, `P_16x16`, `P_8x8`, `P_INTRA`; điều khiển CBR vòng đóng dùng ngân sách GOP ($I:P = 3.5$), bộ đệm ảo VBV và mô hình R–Q ($|\Delta QP| \le 4$). |
| **5. Bộ lọc vòng lặp & `.dvid`** | `hvc/halfpel_fir.py`, `hvc/deblocking.py`, `hvc/entropy.py`, `hvc/bitstream.py`, `hvc/codec.py` | Bộ lọc FIR 6-tap `[1, -5, 20, 20, -5, 1] / 32` (4 pha, giữ `int32` trung gian); In-loop Adaptive Deblocking (BS 0–4, bảng $\alpha, \beta, t_{C0}$); Exp-Golomb `ue/se`, `CBF` + `rle_4x4`, Canonical Huffman và container `.dvid` kiểm lỗi CRC32. |
| **6. Đối chứng & đánh giá** | `hvc/mjpeg_baseline.py`, `hvc/metrics.py`, `hvc/benchmark.py`, `scripts/compare_libjpeg.py` | MJPEG Baseline 3 kênh màu (8×8 DCT, `Q50_LUMA`/`Q50_CHROMA`, DPCM DC, RLE AC, Huffman, header `MJP8`); đối chứng bổ sung `libjpeg` (Pillow 4:2:0); PSNR, YUV-PSNR (`6:1:1`), SSIM (Gauss 11×11), bitrate thực (kbps, cơ số 1000), `compute_bd_rate` và `compute_bd_rate_and_bd_psnr` (PCHIP). |

---

## 3. Cấu trúc thư mục

```text
Project_HybridVideoCodec/
├── .streamlit/
│   └── config.toml                    # Cấu hình theme sáng cho giao diện Streamlit
├── data/
│   └── .gitkeep                       # Nơi lưu 4 chuỗi video chuẩn CIF (.y4m / .yuv)
├── hvc/
│   ├── __init__.py                    # Export các kiểu dữ liệu & hằng số dùng chung
│   ├── types.py                       # Hợp đồng dữ liệu (MBMode, CodecConfig, MacroblockData, FrameDebugInfo)
│   ├── data_utils.py                  # Tải chuỗi CIF, đọc Y4M/YUV/MP4, chuẩn hóa kích thước & tạo video demo
│   ├── color_io.py                    # Chuyển đổi BT.601 RGB <-> YCbCr 4:2:0 và padding bội số 16
│   ├── intra.py                       # Dự đoán nội khung nhân quả (4 chế độ Luma & Chroma)
│   ├── transform_quant.py             # Integer 4x4 DCT/IDCT & lượng tử hóa Deadzone
│   ├── mjpeg_baseline.py              # Mô hình đối chứng MJPEG Baseline 3 kênh màu (MJP8)
│   ├── metrics.py                     # PSNR, YUV-PSNR, SSIM, Bitrate, BD-Rate & BD-PSNR (PCHIP)
│   ├── benchmark.py                   # Chạy đối chứng R–D, ablation, CLI & xuất JSON/CSV
│   ├── motion_estimation.py           # Full Search, Diamond Search & 2D-FFT Phase Correlation
│   ├── motion_compensation.py         # Median MVP & bù chuyển động Luma half-pel / Chroma quarter-pel
│   ├── mode_decision.py               # Phát hiện chuyển cảnh & tối ưu Lagrangian RDO
│   ├── rate_control.py                # Điều khiển tốc độ vòng đóng CBR với VBV & mô hình R–Q
│   ├── halfpel_fir.py                 # Bộ lọc nội suy FIR 6-tap Half-pixel (Numba JIT)
│   ├── deblocking.py                  # Bộ lọc khử khối thích nghi In-loop Deblocking (Numba JIT)
│   ├── entropy.py                     # Exp-Golomb (ue/se), RLE 4x4 & Canonical Huffman
│   ├── bitstream.py                   # BitWriter / BitReader & container nhị phân .dvid (CRC32)
│   └── codec.py                       # HybridVideoEncoder & HybridVideoDecoder (Zero-Drift)
├── notebooks/
│   └── experiments_report.ipynb       # Notebook phân tích kết quả thực nghiệm (đã chạy sẵn output)
├── report_figures/
│   └── .gitkeep                       # Thư mục lưu 6 biểu đồ PNG báo cáo (300 DPI)
├── scripts/
│   ├── compare_libjpeg.py             # Đối chứng R–D giữa Hybrid .dvid, MJP8 và libjpeg (Pillow 4:2:0)
│   └── generate_report_figures.py     # Xuất 6 biểu đồ (R–D, BD, 3 thuật toán ME, 2D-FFT, CBR VBV, DSP)
├── tests/
│   ├── __init__.py
│   ├── conftest.py                    # Fixture tạo chuỗi RGB kiểm thử 12 frame có chuyển cảnh
│   ├── test_bitstream_entropy.py      # Kiểm thử cấp bit, Exp-Golomb, Huffman & header .dvid
│   ├── test_spatial_dsp.py            # Kiểm thử BT.601, DCT/IDCT, Intra, MJPEG & Deblocking
│   ├── test_motion_dsp.py             # Kiểm thử MVP, MC, 3 thuật toán ME, FIR 6-tap & CBR
│   └── test_codec_parity_and_rd.py    # Kiểm thử Zero-Drift 24 tổ hợp, R–D & sai số CBR <= 15%
├── app.py                             # Giao diện Web App Streamlit Video DSP Studio (3 tab)
├── pyproject.toml                     # Khai báo package hvc, phụ thuộc và cấu hình pytest
├── .gitignore
└── README.md
```

---

## 4. Cài đặt môi trường & Tải dữ liệu chuẩn CIF

Yêu cầu: **Python >= 3.10**.

```bash
cd Project_HybridVideoCodec

# Cài đặt package hvc ở chế độ editable cùng các thư viện cần thiết
python -m pip install -e .
```

> **Lưu ý về `numba` và `av`:**
> - Các module tăng tốc (`halfpel_fir.py`, `deblocking.py`, `motion_estimation.py`) có sẵn fallback `@njit` an toàn nếu máy chưa cài `numba`, nhưng nên cài `numba` để đạt tốc độ nhanh nhất.
> - Giao diện `app.py` ưu tiên dùng `av` (PyAV) để đóng gói H.264 phát trên trình duyệt; nếu thiếu `av` sẽ tự chuyển sang fallback `cv2.VideoWriter`.

### Tải bộ 4 chuỗi video chuẩn CIF (1 lần duy nhất)

```bash
python -c "from hvc.data_utils import CIF_SEQUENCES, download_cif_sequence; [print(download_cif_sequence(s)) for s in CIF_SEQUENCES]"
```

Các tệp `foreman_cif.y4m`, `akiyo_cif.y4m`, `mobile_cif.y4m`, `coastguard_cif.y4m` ($352 \times 288$, 4:2:0) sẽ được lưu vào thư mục `data/`.

---

## 5. Hướng dẫn sử dụng

### 5.1. Mở giao diện Web App (Streamlit Studio)

```bash
python -m streamlit run app.py
```

Trình duyệt mở tại `http://localhost:8501` gồm **3 tab**:
1. **1 · Codec Studio & Playback:** chọn nguồn (CIF có sẵn / upload `.mp4` / chuỗi demo), cấu hình ME, CQP/CBR, GOP, bật/tắt Half-pel, Deblocking, `P_8x8`, đổi cảnh thích nghi; mã hóa/giải mã đối chứng, xác minh **Zero-Drift 100%**, tải tệp `.dvid`, phát song song 3 luồng video và soi ảnh tĩnh pixel gốc.
2. **2 · Frame-by-Frame DSP Inspector:** thanh trượt soi từng khung hình (`I-FRAME` / `P-FRAME`, QP, dung lượng, PSNR-Y, SSIM-Y) với trường vector chuyển động (Quiver plot), bản đồ màu chế độ Macroblock, khung dự đoán `pred_y` cạnh bản đồ nhiệt phần dư `residual_y`, và vùng phóng to trước/sau Deblocking.
3. **3 · Rate–Distortion & Ablation Lab:** biểu đồ dung lượng & PSNR-Y từng frame, quét đường cong R–D tính **BD-Rate / BD-PSNR** so với MJPEG, bảng so sánh 3 thuật toán ME + ablation tắt từng khối DSP, và trình xem báo cáo tổng hợp `results/benchmark_results.json`.

### 5.2. Sử dụng trực tiếp trong Python (Quickstart)

```python
import numpy as np
from hvc.codec import HybridVideoDecoder, HybridVideoEncoder
from hvc.data_utils import generate_synthetic_video
from hvc.types import CodecConfig

frames = generate_synthetic_video(num_frames=8, height=144, width=176, include_scene_cut=True)
cfg = CodecConfig(qp=26, gop_size=15, me_algo="diamond", use_halfpel=True, use_deblocking=True)

enc = HybridVideoEncoder(cfg)
bitstream, enc_infos = enc.encode(frames)

dec = HybridVideoDecoder()
rec_rgb, dec_infos = dec.decode(bitstream)

# Kiểm chứng Zero-Drift tuyệt đối 100% trên cả 3 kênh Y, Cb, Cr
parity_ok = all(
    np.array_equal(a, b)
    for e, d in zip(enc.recon_frames, dec.decoded_frames)
    for a, b in zip(e, d)
)
print(f"Kích thước .dvid: {len(bitstream)} bytes | Khớp bit Zero-Drift: {parity_ok}")
```

### 5.3. Chạy Benchmark CLI & Xuất biểu đồ báo cáo

```bash
# Chạy đối chứng MJPEG vs Hybrid trên 4 chuỗi CIF (tự tải nếu thiếu)
python -m hvc.benchmark --auto-download --max-frames 30

# Đối chứng bổ sung Hybrid .dvid với MJP8 và libjpeg (Pillow 4:2:0) trên 15 khung
python scripts/compare_libjpeg.py --max-frames 15

# Xuất 6 biểu đồ PNG độ phân giải cao (300 DPI) vào report_figures/
python scripts/generate_report_figures.py
```

Kết quả đầu ra:
- `results/benchmark_results.json` và `results/benchmark_results.csv` (số liệu chi tiết R–D, BD-Rate, BD-PSNR, FPS, `dpb_parity_ok`).
- `results/libjpeg_comparison.json` (kết quả đối chứng 15 khung trên 4 chuỗi CIF, $q \in \{15, 35, 60, 85\}$: BD-Rate Y trung bình **`−75.77%`** vs `MJP8`, **`−73.36%`** vs `libjpeg` chuẩn và **`−71.66%`** vs `libjpeg` `optimize=True`).
- `results/me_comparison.json` và `results/cbr_vbv_trace.json` (số liệu so sánh 3 thuật toán ME và vết hội tụ CBR/VBV 30 frame).
- `report_figures/fig1_rd_curves_hybrid_vs_mjpeg.png` (đường cong R–D của 4 chuỗi CIF).
- `report_figures/fig2_bd_rate_psnr_summary.png` (biểu đồ cột BD-Rate & BD-PSNR).
- `report_figures/fig3_me_speed_and_search_pts.png` (so sánh FPS & `search_pts` trung bình giữa Full / Diamond / 2D-FFT).
- `report_figures/fig4_fft_corr_surface.png` (bề mặt tương quan pha 2D-FFT, biểu diễn 3D đỉnh Dirac & vector tinh chỉnh).
- `report_figures/fig5_cbr_vbv_rate_control.png` (bám bitrate CBR, diễn biến QP và mức đầy bộ đệm ảo VBV).
- `report_figures/fig6_dsp_visualizations.png` (trường Quiver MV, bản đồ chế độ MBMode và phóng to trước/sau In-loop Deblocking).

*(Khi chưa có tệp CIF hoặc mạng ngoại tuyến, thêm cờ `--fallback-synthetic` vào lệnh `python -m hvc.benchmark`.)*

### 5.4. Chạy bộ kiểm thử tự động (`pytest`)

```bash
python -m pytest -v tests/
```

| Tệp kiểm thử | Số test | Nội dung kiểm chứng |
| :--- | :---: | :--- |
| `tests/test_bitstream_entropy.py` | 17 | Ghi/đọc bit lẻ, Exp-Golomb (`ue`/`se`), RLE 4×4, Canonical Huffman (`plan`/`compact`), header `.dvid` & CRC32. |
| `tests/test_spatial_dsp.py` | 13 | BT.601 padding lẻ, Integer 4×4 DCT/IDCT (`QP=0`, sai số ≤ 1), tính đơn điệu theo QP, Causal Intra, MJPEG 3 kênh & Deblocking. |
| `tests/test_motion_dsp.py` | 19 | Median MVP, bù chuyển động Luma/Chroma, Full/Diamond/2D-FFT ME, FIR 6-tap half-pel & hội tụ CBR Rate Control. |
| `tests/test_codec_parity_and_rd.py` | 36 | Zero-Drift 100% qua 24 tổ hợp cấu hình, 2 hồ sơ bitstream, chuyển cảnh, R–D thắng MJPEG (BD-Rate < 0) & sai số CBR ≤ 15%. |
| **Tổng cộng** | **85** | **85 / 85 PASS** |

---

## 6. Phân công thành viên

| Thành viên | Nhánh Git | Trụ cột DSP | Module sở hữu |
| :--- | :--- | :--- | :--- |
| **Trịnh Văn Giang** | `feat/giang-transform-intra` | BT.601 YCbCr 4:2:0, Causal Intra, Integer 4×4 DCT/IDCT & Deadzone Quant, MJPEG Baseline 3 kênh, PSNR/SSIM/BD-Rate | `hvc/data_utils.py`, `hvc/color_io.py`, `hvc/intra.py`, `hvc/transform_quant.py`, `hvc/mjpeg_baseline.py`, `hvc/metrics.py`, `hvc/benchmark.py`, `scripts/compare_libjpeg.py` |
| **Phùng Minh Hiếu** | `feat/hieu-motion-rdo` | Full Search, Diamond Search, 2D-FFT Phase Correlation (Hann + IFFT2), Median MVP, Lagrangian RDO, CBR/VBV Rate Control | `hvc/motion_estimation.py`, `hvc/motion_compensation.py`, `hvc/mode_decision.py`, `hvc/rate_control.py`, `scripts/generate_report_figures.py` |
| **Nguyễn Đức Duân** | `feat/duan-filters-codec-ui` | 6-tap FIR Half-pixel, In-loop Adaptive Deblocking, BitWriter/Reader `.dvid`, Exp-Golomb + RLE + Canonical Huffman, Zero-Drift Loop, Streamlit UI | `hvc/halfpel_fir.py`, `hvc/deblocking.py`, `hvc/bitstream.py`, `hvc/entropy.py`, `hvc/codec.py`, `app.py` |

Tệp `hvc/types.py` là hợp đồng dữ liệu dùng chung đã được khóa trên nhánh `main`.
