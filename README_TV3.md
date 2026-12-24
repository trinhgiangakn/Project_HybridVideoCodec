# Phần việc Thành viên 3 — Bộ lọc DSP, Entropy, Bitstream .dvid, Codec, Giao diện

## 1. Danh sách file

| File | Nội dung | Ghi chú |
|---|---|---|
| `hvc/halfpel_fir.py` | `build_halfpel_planes`: FIR 6-tap `[1,-5,20,20,-5,1]/32`, 4 pha, Numba | < 1 ms/frame CIF |
| `hvc/deblocking.py` | `deblock_frame`, `compute_boundary_strength`: BS 0–4, bảng α/β/tC0 chuẩn H.264 | < 1 ms/frame CIF |
| `hvc/bitstream.py` | `BitWriter`/`BitReader`, header .dvid 32 byte, CRC32, frame header | |
| `hvc/entropy.py` | `encode_ue/se`, `decode_ue/se`, `rle_4x4/unrle_4x4`, `CanonicalHuffmanCodec` | |
| `hvc/codec.py` | `HybridVideoEncoder`, `HybridVideoDecoder`, vòng tái tạo dùng chung | |
| `app.py` | Streamlit 3 tab | `streamlit run app.py` |
| `hvc/_dev_stubs.py` | Hàm TẠM của TV1/TV2 theo đúng chữ ký Bảng 3–4 | Tự bị thay khi TV1/TV2 merge |
| `tests/test_bitstream_entropy.py` | Test của TV3 (17 test) | |
| `tests/test_spatial_dsp.py` | Phần Deblocking của TV3; có chỗ trống cho TV1 | |
| `tests/test_motion_dsp.py` | Phần FIR 6-tap của TV3; có chỗ trống cho TV2 | |
| `tests/test_codec_parity_and_rd.py` | Zero-Drift qua 24 tổ hợp cấu hình, R–D, CBR | Test chung cả nhóm |
| `tests/conftest.py` | Chuỗi tổng hợp 12 frame có chuyển cảnh | |
| `hvc/types.py`, `pyproject.toml` | Hợp đồng chung, chép đúng mục 2.3 | File CHUNG, chốt ở Ngày 1 |

## 2. Cách chạy

```bash
cd Project_HybridVideoCodec
pip install -e .            # hoặc: pip install numba streamlit pytest av imageio-ffmpeg scikit-image opencv-python
pytest -v tests/            # hiện tại: 62 passed, 1 skipped (test CBR chờ rate_control.py thật của TV2)
streamlit run app.py
```

Chuỗi CIF chuẩn (`foreman_cif.yuv`, ...) đặt vào thư mục `data/`. Nếu chưa có, app dùng chuỗi tổng hợp.

## 3. Thiết kế chống trôi (Zero-Drift)

- Mọi pixel vào DPB đều được tạo bởi một hàm duy nhất là `reconstruct_macroblock`, dùng chung cho Encoder và Decoder. Encoder không dùng `rec_y` do `choose_p_macroblock_mode` (TV2) trả về, mà tự tái tạo lại từ đúng các phần tử sẽ ghi vào bitstream.
- MV/MVD được suy ra tuần tự bằng `derive_motion_vectors` (dùng chung). Trước mỗi MB, Encoder đặt `mv_grid[mb] = 0` cho giống trạng thái của Decoder.
- Cuối mỗi frame, cả hai phía gọi `apply_loop_filter_and_store`, tức là `deblock_frame` rồi `build_halfpel_planes`, sau đó nạp DPB.
- Nếu `rec`/`mvd` của TV2 lệch với bản tái tạo chung, codec vẫn khớp bit, chỉ cảnh báo và đếm trong `encoder.stats["tv2_rec_mismatch_mbs"]`. Test `test_zero_drift_with_inconsistent_mode_decision` cố ý dùng một mode_decision ngẫu nhiên, trả rec sai, để chứng minh điều này.
- Kiểm tra parity: `encoder.recon_frames` (DPB) được so với `decoder.decoded_frames` trên cả Y, Cb và Cr.

## 4. Những điểm đã chốt hoặc bổ sung so với bản kế hoạch (cần báo nhóm)

1. **Header đúng 32 byte.** Bản kế hoạch cộng lại thành 34 byte. Bố cục mới là `struct "<4sHHHHIIIHBBI"`, bỏ 2 byte dự phòng. Bit `flags`: 0 half-pel, 1 deblocking, 2 8x8, 3 bảng Huffman gọn, 4 ánh xạ lại mode P.
2. **CRC32** được tính trên toàn bộ dữ liệu sau header.
3. **`payload_byte_len`** = số byte sau trường này (bảng Huffman + dữ liệu MB, đã căn byte).
4. **Hai hồ sơ bitstream**, Decoder đọc được cả hai nhờ cờ trong header:
   - `plan`: đúng bản kế hoạch, bảng Huffman gồm K × (int32, uint8) và mode ghi bằng `ue(mb.mode)`.
   - `optimized` (mặc định): bảng Huffman gọn (số mã theo từng độ dài, ký hiệu mã bằng ue/se), và P-frame ghi mode bằng `ue` theo thứ tự SKIP=0, 16x16=1, 8x8=2, P_INTRA=3.
   - Số đo trên chuỗi CIF tổng hợp 15 frame:

     | QP | `plan` | `optimized` | Bảng Huffman / bit P-frame |
     |---|---|---|---|
     | 32 | 391 kbps | 330 kbps (−15.7%) | 19.0% → 6.3% |
     | 26 | 972 kbps | 886 kbps (−8.8%) | 10.6% → 3.2% |
5. **P_INTRA** ghi thêm 1 bit cho biết intra 16x16 (0) hay 8x8 (1), vì bản kế hoạch không nói Decoder biết số mode Y bằng cách nào. Nếu TV2 trả `I_16x16`/`I_8x8` trong P-frame thì cũng được hỗ trợ.
6. **MB intra trong P-frame lưu MV = (0, 0)** trong `mv_grid` để tính Median MVP. TV2 cần thống nhất quy ước này.
7. **P_SKIP luôn dùng đúng MVP**, không ghi hệ số.
8. **Mỗi khối có hệ số luôn kết thúc bằng EOB**, kể cả khi hệ số thứ 16 khác 0.
9. **Mã hóa MB của I-frame nằm trong `codec.py`** (`_encode_intra_mb`), vì bản kế hoạch không giao cho ai. Hàm chọn I_16x16 hay I_8x8 theo J = D + λR, với λ = 0.85·2^((QP−12)/3).
10. **`cbf_grid`** có shape `(H//4, W//4)` và được suy ra từ `q_y`. Chroma dùng cùng QP và cùng BS với cạnh luma tương ứng.

## 5. Chữ ký TV3 đang gọi từ TV1/TV2 (phải khớp)

| Module | Hàm | TV3 gọi như sau |
|---|---|---|
| color_io | `rgb_to_ycbcr420(rgb)` → `(y, cb, cr)` đã pad 16 | |
| color_io | `ycbcr420_to_rgb(y, cb, cr, orig_h, orig_w)` | |
| intra | `predict_intra_block(rec_plane, r, c, size, mode)` | Encoder và Decoder đều gọi |
| intra | `select_best_intra_mode(cur_blk, rec_plane, r, c, size)` → `(mode, pred, sad)` | |
| transform_quant | `forward_4x4_quant(res (N,4,4) int16, qp, is_intra)` → `(N,16)` | |
| transform_quant | `inverse_4x4_dequant(q (N,16), qp)` → `(N,4,4)` | |
| motion_compensation | `predict_mvp(mv_grid, mb_r, mb_c, sub_idx)` | Gọi tuần tự sub 0..3 |
| motion_compensation | `compensate_luma_block(planes, r, c, size, mv_x, mv_y)` | |
| motion_compensation | `compensate_chroma_block(ref_c, r_c, c_c, size_c, mv_x, mv_y)` | size_c = 8 hoặc 4 (P_8x8) |
| mode_decision | `detect_scene_change(cur_y, prev_y)` | `prev_y` = Y gốc của frame trước |
| mode_decision | `choose_p_macroblock_mode(cur_y, cur_cb, cur_cr, ref_planes, ref_cb, ref_cr, rec_y, rec_cb, rec_cr, mv_grid, mb_r, mb_c, qp, config)` | Truyền theo vị trí |
| rate_control | `RateController(config)`, `.next_qp(frame_type) -> int`, `.update(frame_type, bytes_used, mad)` | **Bản kế hoạch chưa có, cần chốt với TV2** |
| data_utils (app) | `load_video_frames(path, max_frames=...)` | Nếu không có `max_frames` thì app tự cắt |
| mjpeg_baseline (app) | `encode_mjpeg(ys, cbs, crs, quality)` → `(bytes, rec_rgb, stats)` | Sửa trong hàm `run_mjpeg` của app nếu khác |
| metrics (app) | `compute_bd_rate_and_bd_psnr(rate_anchor, psnr_anchor, rate_test, psnr_test)` → `(bd_rate_%, bd_psnr_dB)` | |

`hvc/codec.py` tự dùng `hvc/_dev_stubs.py` cho module nào chưa tồn tại, và in cảnh báo liệt kê các module đó. Khi đủ module thật thì có thể xóa `_dev_stubs.py`.

## 6. Định dạng `results/benchmark.json` cho Tab 3 (đề xuất cho TV1)

```json
{"sequences": {"foreman": {
    "hybrid": [{"qp": 20, "kbps": 812.4, "psnr": 41.2, "ssim": 0.981}, ...],
    "mjpeg":  [{"quality": 90, "kbps": 3010.0, "psnr": 40.8, "ssim": 0.979}, ...],
    "search_pts": {"full": 1089, "diamond": 21, "fft": 34},
    "fps": {"full": 0.8, "diamond": 6.5, "fft": 3.1}}}}
```

## 7. Hiệu năng hiện tại (với stub TV1/TV2, máy 2 nhân)

- Mã hóa CIF khoảng 0.5 s/frame (diamond search), giải mã khoảng 30–45 ms/frame.
- Hai bộ lọc của TV3 đều dưới 1 ms/frame CIF (Numba). Nên chạy làm nóng JIT trước khi demo.
