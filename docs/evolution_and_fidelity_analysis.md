# Tổng hợp Tiến hóa Pipeline, Phân tích Điểm mạnh / Điểm yếu & Đối chiếu Cải tiến IterCOMP

*Cập nhật: 17/12/2026 · Phạm vi: MuSiQue-Ans (EN), VIMQA (VI, n=1,003), VixSTORY (VI, n=1,700)*

Tài liệu này tổng hợp toàn bộ lộ trình thực nghiệm từ lúc tái lập nguyên bản bài báo gốc (*IterCOMP: Reasoning-aware Adaptive Prompt Compression*, ACL 2026) cho đến phiên bản thích nghi tiếng Việt hoàn chỉnh (`qwen-vi-v2`, bản chốt `r3`), phân tích rõ kết quả, ưu/nhược điểm theo từng giai đoạn, ánh xạ trực tiếp từng cải tiến kỹ thuật đã thực hiện với tác động định lượng đo được, và đối chiếu mức độ bám sát tinh thần bài báo gốc.

---

## 1. Bảng tổng hợp toàn diện các giai đoạn & mức độ bám sát bài báo gốc

### 1.1. Bảng đối chiếu cấu hình và độ trung thành (*Fidelity Matrix*)

| Giai đoạn | Tên biến thể / Track | Cấu hình | Backbone (Controller / Reader) | Encoder & Tách câu | Chính sách vòng lặp & lọc | Prompt & Ngữ cảnh | Mức độ bám sát bài báo gốc |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GĐ 0** | **MuSiQue-Ans gốc** (`stall=none`) | [itercomp_llama_mistral.yaml](../configs/itercomp_llama_mistral.yaml) | Mistral-7B-v0.3 / Llama-3-8B | BGE-M3 (0.6/0.4), `spacy_sentencizer` (`en`) | p90 linear, `max_iter=5`, `stall=none` | Prompt EN gốc (có `INSUFFICIENT_INFORMATION`) & bản đối chiếu không từ chối | **Tái lập nguyên bản (100%)** |
| **GĐ 1a** | **Phase 1: Stall-Stop** (`stall=stop`) | [itercomp_stall_stop.yaml](../configs/itercomp_stall_stop.yaml) | Mistral-7B-v0.3 / Llama-3-8B | Giữ nguyên GĐ 0 | p90 linear, `max_iter=5`, `stall=stop` | Giữ nguyên GĐ 0 | **Tương đương toán học 100%** (chỉ cắt mạch vòng lặp trùng lặp) |
| **GĐ 1b** | **Phase 2: Stall-Explore** (không giới hạn) | [itercomp_stall_explore.yaml](../configs/itercomp_stall_explore.yaml) | Mistral-7B-v0.3 / Llama-3-8B | Giữ nguyên GĐ 0 | p90 linear, `max_iter=5`, `stall=explore`, `m∈{1,2,3}` (không trần `max_explore_passes`) | Giữ nguyên GĐ 0 | **Cải tiến thuật toán nhẹ** (dùng chính hạng BGE-M3 khi p90 bão hòa) |
| **GĐ 2** | **Track 1: Cross-Lingual Transfer** (`transfer`) | [itercomp_vimqa.yaml](../configs/itercomp_vimqa.yaml), [itercomp_vixstory.yaml](../configs/itercomp_vixstory.yaml) | Mistral-7B-v0.3 / Llama-3-8B | BGE-M3 (0.6/0.4), `spacy_sentencizer` (`en`) | p90 linear, `max_iter=5`, `stall=stop` | Prompt EN gốc; VixSTORY gắn header `[Trường \| Tiêu đề]` từng câu | **Chuyển giao nguyên bản** (mốc neo đối chiếu với bài báo gốc) |
| **GĐ 3a** | **Language Lock** (`vi-prompt`, chỉ pilot) | [itercomp_vimqa_vi_prompt.yaml](../configs/itercomp_vimqa_vi_prompt.yaml), [itercomp_vixstory_vi_prompt.yaml](../configs/itercomp_vixstory_vi_prompt.yaml) | Mistral-7B-v0.3 / Llama-3-8B | Giữ nguyên GĐ 2 | Giữ nguyên GĐ 2 | Thêm dòng yêu cầu trả lời/follow-up tiếng Việt vào prompt EN | **Bản địa hóa tối thiểu** (bị loại sau pilot) |
| **GĐ 3b** | **Backbone Ablation v1** (`qwen-ablation-vi-prompt` — Qwen v1) | [itercomp_vi_qwen_ablation_vi_prompt.yaml](../configs/itercomp_vi_qwen_ablation_vi_prompt.yaml) | Qwen3-4B-Instruct-2507 (cả 2 vai) | BGE-M3 (0.6/0.4), `spacy_sentencizer` (`en`) | p90 linear, `max_iter=5`, `stall=stop` | Prompt EN có khóa ngôn ngữ VI; VixSTORY gắn header từng câu | **Thử nghiệm đổi backbone** (còn nguyên lỗi phân câu, kẹt vòng 2 & định dạng) |
| **GĐ 4a** | **Vietnamese v2 — VIMQA** (`qwen-vi-v2`, R3) | [itercomp_vimqa_qwen_vi_v2.yaml](../configs/vi_v2/itercomp_vimqa_qwen_vi_v2.yaml) | Qwen3-4B-Instruct-2507 (cả 2 vai) | BGE-M3 (0.6/0.4) + **`include_titles=true`**, **`vi_sentencizer`** | p90 linear, **`max_iter=4`**, **`explore` có trần (`m=2`, `max_explore=1`)**, `neighbor_window=0` | Prompt **tiếng Việt bản địa** (`controller_vi_v2`, `reader_vimqa_vi_v2`), không header khi đọc | **Thích nghi ngôn ngữ + cải tiến nhẹ** (rất sát tinh thần extractive p90 gốc) |
| **GĐ 4b** | **Vietnamese v2 — VixSTORY** (`qwen-vi-v2`, R2 → R3) | [itercomp_vixstory_qwen_vi_v2.yaml](../configs/vi_v2/itercomp_vixstory_qwen_vi_v2.yaml) | Qwen3-4B-Instruct-2507 (cả 2 vai) | BGE-M3 (0.6/0.4) + **`include_titles=true`**, **`vi_sentencizer`** | p90 linear, **`max_iter=3`**, **`explore` có trần (`m=2`, `max_explore=1`)**, **`neighbor_window=1`** | Prompt **tiếng Việt bản địa** (`controller_vi_v2`, `reader_vixstory_vi_v2`), **`group_titles_by_paragraph=true`** | **Thích nghi miền văn bản quy chế dài** (`neighbor_window=1` là điểm lệch cấu trúc rõ nhất) |

> **Nguyên tắc bất biến xuyên suốt cả 5 giai đoạn:** Training-free 100%, nén trích xuất câu (*sentence-level extractive*) không viết lại văn bản, đúng công thức chấm điểm lai `0.6 × dense + 0.4 × sparse` của BGE-M3 ([relevance.py](../src/itercomp/relevance.py)), đúng ngưỡng lọc phân vị `p90 linear inclusive` ([filtering.py](../src/itercomp/filtering.py)), tích lũy đơn điệu theo thứ tự tài liệu (`order: source`), Controller tách biệt Reader ([pipeline.py](../src/itercomp/pipeline.py)), và dùng chung tập `BM25@10` đóng băng trên VixSTORY.

---

### 1.2. Bảng tổng hợp kết quả định lượng trên các tập chuẩn đầy đủ (*Full Benchmark Results*)

#### A. Tiếng Anh — MuSiQue-Ans Dev (`n = 2,417`) & Calibration (`n = 150`)

| Biến thể / Cấu hình | Tập | Raw F1 / EM | IterCOMP F1 / EM | Oracle F1 / EM | Tỷ lệ nén | Số vòng | Tổng LLM tok | Thời gian (s) | Nguồn |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| Bài báo gốc (Table 3) | Dev (2,417) | 19.92 / 9.69 | **27.36 / 16.67** | 37.51 / 21.53 | 14.00% | ~2.3 | — | — | [paper_reproduction_comparison.json](../analysis/paper_reproduction_comparison.json) |
| GĐ 0: Tái lập prompt gốc (`stall=none`) | Dev (2,417) | — | 17.80 / 12.78 | — | 18.49% | 4.24 | 3,524.5 | 15.15 | [stall_stop_replay_dev.json](../analysis/stall_stop_replay_dev.json) |
| GĐ 0: Tái lập prompt sửa (không từ chối) | Dev (2,417) | 25.87 / 15.14 | **30.33 / 20.31** | 53.98 / 40.17 | 18.49% | 4.24 | 3,522.0 | 15.49 | [revised_dev_audit.json](../analysis/revised_dev_audit.json) |
| GĐ 1a: Phase 1 (`stall=stop`, prompt gốc) | Dev (2,417) | — | **17.80 / 12.78** | — | 18.33% | **2.46** | **2,218.2** (−37.1%) | **9.18** (−39.4%) | [stall_stop_replay_dev.json](../analysis/stall_stop_replay_dev.json) |
| GĐ 1b: Baseline `stall=none` (calibration) | Cal (150) | 7.04 / 5.33 | 13.96 / 10.00 | 34.53 / 26.67 | 19.50% | — | — | — | [stall_explore_calibration.json](../analysis/stall_explore_calibration.json) |
| GĐ 1b: Phase 2 `explore` (`m=1 / m=2 / m=3`) | Cal (150) | 7.04 / 5.33 | 14.59 / 14.41 / 13.19 (F1) | 34.53 / 26.67 | 22.5 / 24.9 / 27.4% | 4.43 | 3,923 / 4,087 / 4,249 | 15.05–15.51 | [stall_explore_calibration.json](../analysis/stall_explore_calibration.json) |

#### B. Tiếng Việt — VIMQA Held-Out Test (`n = 1,003`, 3 nhánh: Raw / IterCOMP / Oracle)

| Giai đoạn / Cấu hình | Raw F1 | IterCOMP F1 | Oracle F1 | Δ (Base−Raw) [95% CI] | boolF1 (Base) | EM (Base) | Giữ ngữ cảnh | Tỷ số LLM tok | Thời gian (Raw→Base) | SentRec (p1→final) | EN follow-up | p2 stall | Kết luận tiêu chuẩn* |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :--- |
| **GĐ 2: Track 1 `transfer`** ([report](../analysis/vimqa/test/vimqa_test1003_transfer_report.json)) | 33.83% | 36.14% | 46.94% | **+2.31 [+0.16, +4.42]** | 48.00% | 21.34% | 16.10% | 1.007× | 2.01→6.08s | 80.77%→84.96% | 80.87% | 17.52% | **Pass** (`meets_threshold`) |
| **GĐ 3b: Qwen v1** ([report](../analysis/vimqa/test/vimqa_test1003_qwen3_4b_vi_prompt_report.json)) | 32.29% | 32.07% | 42.99% | −0.23 [−2.38, +1.92] | 39.54% | 14.36% | 13.98% | **0.532×** | 2.78→4.77s | 80.77%→82.83% | **0.00%** | 52.12% | Inconclusive |
| **GĐ 4a: Qwen v2 R3** ([report](../analysis/vimqa/test/vimqa_test1003_qwen3_4b_vi_v2_r3_report.json)) | **60.40%** | **60.95%** | **75.13%** | +0.55 [−2.16, +3.35] | **61.05%** | **46.26%** | 15.97% | **0.733×** | **1.45→4.56s** | **83.82%→89.18%** | **0.00%** | **0.00%** | Inconclusive (hụt biên dưới 0.16 pp) |

#### C. Tiếng Việt — VixSTORY Held-Out Test (`n = 1,700`, `BM25@10` đóng băng, 4 nhánh: Raw / IterCOMP / RG / Oracle)

| Giai đoạn / Cấu hình | Raw F1 | IterCOMP F1 | RG F1 | Oracle F1 | Δ (Base−Raw) [95% CI] | Abst (Raw→Base) | Giữ ngữ cảnh | Tỷ số LLM tok | Thời gian (Raw→Base) | CondRet (gold) | Lỗi (Raw/Base/Ora) | EN follow-up | p2 stall | Kết luận tiêu chuẩn* |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: | ---: | ---: | :---: | ---: | :---: | ---: | ---: | :--- |
| **GĐ 2: Track 1 `transfer`** ([report](../analysis/vixstory/test/vixstory_test1700_transfer_v2_headers_report.json)) | 1.47% | 11.00% | 14.13% | 19.91% | **+9.53 [+8.58, +10.50]** | 94.16%→65.19% | 32.94% | 1.394× | 4.72→13.71s | 79.71% | 74 / 5 / 6 | 86.38% | 5.71% | **Pass** (nhưng do Raw sập) |
| **GĐ 3b: Qwen v1** ([report](../analysis/vixstory/test/vixstory_test1700_qwen3_4b_vi_prompt_v2_headers_report.json)) | 38.59% | 32.82% | 22.26% | 47.91% | −5.77 [−6.60, −4.94] | 23.00%→32.57% | 35.54% | **1.056×** | 11.95→19.23s | 82.35% | 0 / 2 / 0 | 0.18% | 20.69% | Below margin |
| **GĐ 4b: Qwen v2 R3** ([report](../analysis/vixstory/test/vixstory_test1700_qwen3_4b_vi_v2_r3_report.json)) | **42.37%** | **40.53%** | **29.80%** | **54.17%** | **−1.84 [−2.57, −1.15]** | **18.47%→21.18%** | 43.25% | 1.445× (`0.75×` khi đủ pool) | 11.77→23.44s | **85.57%** | **0 / 0 / 0** | **0.00%** | **0.00%** | Inconclusive (thu hẹp độ sụt >3×) |

*\*Tiêu chuẩn đặt trước ([vietnamese_benchmarks.md](vietnamese_benchmarks.md)): cận dưới CI 95% ghép cặp của `(IterCOMP − Raw) F1 > −2.00 điểm` VÀ tỷ lệ giữ ngữ cảnh gộp (đo theo tokenizer Llama-3) `≤ 50%`.*

#### D. Tóm tắt các Pilot trung gian trên Validation (`n = 60` cố định mỗi tập)

| Tập | Pilot | Raw F1 | IterCOMP F1 | RG F1 | Oracle F1 | Δ (Base−Raw) [95% CI] | Giữ ngữ cảnh | LLM tok / Raw | EN follow-up | p2 stall | Ghi chú vai trò |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :--- |
| VIMQA | `transfer` ([json](../analysis/vimqa/pilot/vimqa_val_pilot60_transfer_report.json)) | 22.91 | 24.36 | — | 38.61 | +1.45 [−5.96, +8.98] | 15.84% | 0.931× | 79.37% | 27.27% | Khóa làm Track 1 |
| VIMQA | `vi-prompt` ([json](../analysis/vimqa/pilot/vimqa_val_pilot60_vi_prompt_report.json)) | 24.54 | 29.14 | — | 39.13 | +4.61 [−2.28, +12.05] | 15.75% | 1.013× | 71.83% | 26.47% | Dừng (EN drift vẫn 71.8%, fmt_warn tăng 6.4%→13.1%) |
| VIMQA | `qwen v1` ([json](../analysis/vimqa/pilot/vimqa_val_pilot60_qwen3_4b_vi_prompt_report.json)) | 24.19 | 22.08 | — | 35.19 | −2.11 [−11.59, +6.99] | 13.11% | 0.476× | 0.00% | 66.67% | Chẩn đoán lỗi kẹt vòng 2 & định dạng Boolean |
| VIMQA | `qwen v2 R3` ([json](../analysis/vimqa/pilot/vimqa_val_pilot60_qwen3_4b_vi_v2_r3_report.json)) | **56.94** | **59.20** | — | **74.18** | +2.26 [−12.75, +17.10] | 15.11% | 0.661× | 0.00% | 0.00% | Khóa chạy Full Test VIMQA R3 |
| VixSTORY | `transfer v1` không header ([json](../analysis/vixstory/pilot/vixstory_val_pilot60_transfer_v1_no_headers_report.json)) | 3.27 | 21.06 | 16.33 | 18.75 | +17.79 [+10.63, +25.44] | 24.96% | 1.001× | 85.71% | 0.00% | Lỗi đảo thứ tự: Base > Oracle do thiếu tên trường |
| VixSTORY | `transfer v2` có header ([json](../analysis/vixstory/pilot/vixstory_val_pilot60_transfer_v2_headers_report.json)) | 5.91 | 18.22 | 21.01 | 23.01 | +12.32 [+5.65, +19.24] | 27.22% | 1.021× | 87.50% | 0.00% | Khôi phục thứ tự Raw < Base < RG < Ora → Khóa Track 1 |
| VixSTORY | `vi-prompt` có header ([json](../analysis/vixstory/pilot/vixstory_val_pilot60_vi_prompt_v2_headers_report.json)) | 4.91 | 19.76 | 23.76 | 26.08 | +14.85 [+8.80, +21.32] | 27.60% | 1.121× | 92.59% | 8.33% | Dừng (EN drift tệ hơn 92.6%, fmt_warn 58.0%) |
| VixSTORY | `qwen v1` có header ([json](../analysis/vixstory/pilot/vixstory_val_pilot60_qwen3_4b_vi_prompt_v2_headers_report.json)) | 42.21 | 40.22 | 32.30 | 45.35 | −1.99 [−6.70, +2.25] | 27.74% | 0.698× | 0.00% | 19.05% | Khóa diagnostic chạy Full Test v1 |
| VixSTORY | `qwen v2 R2` ([json](../analysis/vixstory/pilot/vixstory_val_pilot60_qwen3_4b_vi_v2_r2_report.json)) | **47.45** | **47.48** | **45.83** | **53.84** | +0.04 [−2.20, +2.37] | 32.67% | 0.914× | 0.00% | 0.00% | Phát hiện câu mào từ chối thổi F1 giả (RG `none` = 27.94%) |
| VixSTORY | `qwen v2 R3` ([json](../analysis/vixstory/pilot/vixstory_val_pilot60_qwen3_4b_vi_v2_r3_report.json)) | 44.72 | 44.05 | 38.54 | 51.55 | −0.66 [−4.91, +3.43] | 32.67% | 0.914× | 0.00% | 0.00% | Sửa triệt để tuân thủ từ chối → Khóa chạy Full Test R3 |

---

## 2. Phân tích chi tiết kết quả, điểm mạnh và điểm yếu theo từng giai đoạn

### Giai đoạn 0: Tái lập nguyên bản IterCOMP trên MuSiQue-Ans (tiếng Anh)

* **Kết quả chính:**
  * Với **prompt gốc** (có hướng dẫn trả `INSUFFICIENT_INFORMATION`), IterCOMP đạt **17.80% F1 / 12.78% EM** ở tỷ lệ nén `18.49%` (419.3 token), trung bình `4.24` vòng lặp, tiêu tốn `3,524.5` tổng LLM token và `15.15s`/câu ([stall_stop_replay_dev.json](../analysis/stall_stop_replay_dev.json)).
  * Với **prompt sửa** (bỏ câu lệnh từ chối trên tập all-answerable để đối chiếu), trên chính các ngữ cảnh nén đó: Raw `25.87% F1 / 15.14% EM`, IterCOMP **`30.33% F1 / 20.31% EM`**, Oracle `53.98% F1 / 40.17% EM` — tái lập vượt bảng 3 bài báo gốc (`19.92 / 27.36 / 37.51` F1) và xác nhận cơ chế nén thực sự tăng chất lượng trả lời **+4.46 điểm F1** so với Raw ([revised_dev_audit.json](../analysis/revised_dev_audit.json)).
* **Điểm mạnh:**
  * Xác minh pipeline cài đặt trong [src/itercomp/](../src/itercomp/) tái lập đúng hành vi nén (~18% ngữ cảnh) và giữ đúng lợi ích trích xuất thông tin đa chặng của bài báo gốc.
  * Tách bạch hoàn toàn giai đoạn nén (`compress`) và đọc (`read`), cho phép kiểm chứng độ nhạy prompt trên cùng một tập ngữ cảnh nén cố định (`2,417/2,417` khớp SHA-256).
* **Điểm yếu bị phát hiện:**
  1. **Vòng lặp chết (*stall loop*) gây lãng phí khổng lồ:** `1,777 / 2,417` câu hỏi (73.5%) bị bão hòa tập bằng chứng — bước follow-up truy vấn lại đúng những câu đã chọn ở vòng trước, khiến Controller nhận prompt giống hệt vòng trước và lặp lại câu trả lời y hệt (`1,777/1,777`) cho tới khi đụng trần `max_iterations = 5` (`1,913/2,417` câu).
  2. **Độ nhạy quá cao với hành vi từ chối (*abstention*) của Reader:** chỉ cần giữ câu lệnh `INSUFFICIENT_INFORMATION` trong prompt gốc, Llama-3-8B chuyển sang từ chối hàng loạt (kéo F1 từ `30.33%` xuống `17.80%`).
  3. **Mất mát bằng chứng ở câu 3–4 chặng:** tỷ lệ thu hồi đủ toàn bộ đoạn hỗ trợ (`all_support_recovered`) tụt mạnh theo số hop (`62.7%` ở 2-hop → `47.1%` ở 3-hop → `26.2%` ở 4-hop).

---

### Giai đoạn 1: Cải tiến thuật toán Stall-Aware trên MuSiQue-Ans (`stop` & `explore`)

#### 1a. Phase 1 — `stall_policy: stop` (Replay trên toàn bộ 2,417 câu Dev)
* **Kết quả chính:** Khớp **100% dự đoán và F1/EM** trên toàn bộ `2,417/2,417` mẫu (`17.80% F1 / 12.78% EM` bản gốc; `30.33% F1 / 20.31% EM` bản prompt sửa), trong khi cắt giảm:
  * Số vòng lặp trung bình: `4.24 → 2.46` (**−42.0%**).
  * Tổng LLM token: `3,524.5 → 2,218.2` (**−37.1%**), đưa tổng chi phí LLM xuống **thấp hơn cả Raw** (`2,338.9` token).
  * Tổng thời gian xử lý: `15.15s → 9.18s` (**−39.4%**).
* **Điểm mạnh:** Là cải tiến "bữa trưa miễn phí" (*Pareto-dominating*): không làm sai lệch bất kỳ đầu ra nào, giữ nguyên 100% ngữ nghĩa thuật toán bài báo gốc nhưng loại bỏ hoàn toàn các lệnh gọi LLM vô ích.
* **Điểm yếu:** Chỉ **dừng sớm** khi p90 bị kẹt chứ không mở rộng được tập bằng chứng; những câu hỏi bị thiếu thông tin do ngưỡng p90 quá gắt vẫn bị bỏ dở tại `no_progress` (`1,777/2,417` mẫu).

#### 1b. Phase 2 — `stall_policy: explore` (Hiệu chỉnh trên tập Calibration `n = 150`, không giới hạn số lượt explore)
* **Kết quả chính:** Khi phát hiện stall, chèn thêm `m ∈ {1, 2, 3}` câu chưa chọn có điểm BGE-M3 cao nhất:
  * Thu hồi đủ bằng chứng (`all_support_recovered`) tăng mạnh từ `39.3%` (`59/150` baseline) → `47.3%` (`71`, `m=1`) → `50.7%` (`76`, `m=2`) → `56.0%` (`84`, `m=3`), không mất một mẫu nào (`gold_lost = 0`).
  * Tuy nhiên, F1 chỉ nhích nhẹ ở `m=1` (`13.96 → 14.59`, `+0.63 [−2.56, +4.15]`) và `m=2` (`14.41`, `+0.45 [−1.96, +3.04]`), rồi **giảm** ở `m=3` (`13.19`, `−0.77 [−3.51, +2.04]`) do phần lớn câu hỏi vừa cứu thêm được bằng chứng vẫn bị Llama-3 từ chối (`8/12`, `13/17`, `18/25` ca `gold_gained_then_abstain`).
* **Điểm mạnh:** Chứng minh cơ chế lấy thêm `top_unselected` phá được thế kẹt p90 và tăng mạnh khả năng thu hồi bằng chứng thật.
* **Điểm yếu:** Do không đặt trần số lượt explore, thuật toán kéo dài vòng lặp về lại `4.42–4.43` vòng, đẩy tổng LLM token phình to lên `3,923–4,249` và độ trễ lên `15.05–15.51s`. **Bài học rút ra:** muốn dùng `explore` phải đặt trần chặt (`max_explore_passes = 1`) — đây là cơ sở thiết kế trực tiếp cho GĐ 4.

---

### Giai đoạn 2: Chuyển giao nguyên bản sang tiếng Việt (`Track 1: transfer`)

Dùng nguyên stack MuSiQue (`Mistral-7B` + `Llama-3-8B` + `BGE-M3` + `stall_policy: stop` + `spacy en` + prompt EN gốc).

#### 2a. VIMQA Held-Out Test (`n = 1,003`)
* **Kết quả chính:** Raw `33.83%` → IterCOMP **`36.14%`** (`+2.31 [+0.16, +4.42]`), Oracle `46.94%`; `boolF1`: `38.01% → 48.00%` (`+9.99`); tỷ lệ giữ ngữ cảnh **`16.10%`** → **ĐẠT tiêu chuẩn**. Lợi ích đến từ nhóm đa đoạn 2-paragraph (`+4.34 pp`) và ngữ cảnh dài (`+3.06 pp`), đồng thời giảm tỷ lệ từ chối của Llama-3 từ `28.81%` xuống `17.55%`.
* **Điểm mạnh:**
  * Chứng minh nguyên lý nén trích xuất IterCOMP vẫn hoạt động tích cực trên dữ liệu đa chặng tiếng Việt mà không cần chỉnh sửa mô hình hay prompt.
  * Là **mốc chuẩn duy nhất đạt tiêu chuẩn ghép cặp trên cả hai bộ dữ liệu** theo giao thức đặt trước.
* **Điểm yếu:**
  1. **Trôi ngôn ngữ (*language drift*) nghiêm trọng ở Controller:** `799/988` (`80.87%`) câu hỏi phụ do Mistral sinh ra là **tiếng Anh** thay vì tiếng Việt, làm giảm chất lượng khớp từ vựng (lexical) của BGE-M3 với đoạn văn tiếng Việt.
  2. **Không hiểu quy ước câu hỏi Có/Không của VIMQA:** trên `302` câu hỏi Boolean (`248` `đúng`, `54` `không`), cả 3 nhánh Raw/Base/Oracle đạt **`0.00%` unmapped F1** (vì Llama trả `Yes`/`No`/`Có`/`Không` hoặc từ chối `62.9%` ở Raw và `35.1%` ở Base).
  3. **Tỷ lệ `no_progress` cao (`38.19%`) và chi phí tổng chưa giảm:** tổng LLM token là `1.007×` Raw (`1,459.6` vs `1,450.1`), thời gian tăng gấp 3 lần (`2.01s → 6.08s`).

#### 2b. VixSTORY Held-Out Test (`n = 1,700`, `BM25@10` đóng băng)
* **Kết quả chính:**
  * **Sàng lọc Stage-1 trên Validation (`n = 246`):** `BM25@10` đạt `45.53%` Recall@10 (cao hơn `BGE-M3 hybrid@10` là `40.79%`); `BM25@15` tăng lên `49.59%` nhưng có tới `32/246` ngữ cảnh vượt ngưỡng 7,936 token nên khóa `BM25@10`. Khi chuyển sang tập Test (`n = 1,700`), `BM25@10` tụt xuống **`33.05%` Recall@10** — chỉ **`15.88%` (`270/1,700`)** câu đủ bằng chứng, `46.82%` (`796`) thiếu một phần, và **`37.29%` (`634`)** không có đoạn gold nào (đặc biệt **0%** câu liên trường `cross` có đủ pool).
  * **Pilot không header vs có header (`n = 60`):** thiếu header làm Base (`21.06%`) vượt cả Oracle (`18.75%`) vì văn bản mất danh tính trường đại học; gắn header `[Trường | Tiêu đề]` khôi phục đúng thứ tự chẩn đoán `Raw (5.91%) < Base (18.22%) < RG (21.01%) < Oracle (23.01%)`.
  * **Held-out Test (`n = 1,700`):** Raw `1.47%` → IterCOMP **`11.00%`** (`+9.53 [+8.58, +10.50]`), RG `14.13%`, Oracle `19.91%`; giữ ngữ cảnh `32.94%` → **ĐẠT tiêu chuẩn**.
* **Điểm mạnh:** Cho thấy rõ việc nén ngữ cảnh dài (`~4.2k` token) cứu Llama-3 khỏi tràn ngữ cảnh (giảm lỗi context-limit từ `74` xuống `3`) và giảm một phần tình trạng từ chối hàng loạt (`94.2% → 65.2%`).
* **Điểm yếu nghiêm trọng:**
  1. **Điểm tuyệt đối cực thấp — thắng lợi `+9.53 pp` chủ yếu do Raw bị sụp đổ:** Llama-3 từ chối tới **`94.16%`** ở Raw (nên Raw F1 chỉ `1.47%`) và vẫn từ chối `51.06%` ngay cả ở Oracle (`19.91%`).
  2. **Mistral Controller mất kiểm soát trên văn bản quy chế tiếng Việt dài:** `86.38%` follow-up bằng tiếng Anh (`723/837`), `42.11%` lời gọi bị `format_warning`, và **`64.47%`** câu hỏi bị chốt sớm `answerable` ngay vòng 1 dù thiếu bằng chứng (`p1AnsInc = 64.47%`), khiến bước lặp chỉ bổ sung thêm được gold ở `1.53%` câu hỏi.
  3. **Chi phí LLM token vượt Raw gần 40% (`1.394×`)** và thời gian gần gấp 3 (`4.72s → 13.71s`).
  4. **Tràn cửa sổ 8,192 token** gây `74` lỗi ở Raw, `5` lỗi ở Base (`3` context limit + `2` parse error) và `6` lỗi ở Oracle.

---

### Giai đoạn 3: Thử nghiệm Khóa ngôn ngữ (`vi-prompt`) & Đổi Backbone Qwen3-4B lần 1 (`Qwen v1`)

#### 3a. `vi-prompt` trên Mistral + Llama (chỉ chạy Pilot `n = 60` rồi dừng)
* **Kết quả:** VIMQA Base nhích `24.36% → 29.14%`; VixSTORY Base nhích `18.22% → 19.76%`.
* **Điểm yếu khiến phải dừng:** chỉ thêm câu nhắc tiếng Việt vào prompt tiếng Anh **không ngăn nổi Mistral drift sang tiếng Anh** (`71.83%` trên VIMQA, thậm chí tăng từ `87.5% → 92.59%` trên VixSTORY) và làm **tệ thêm lỗi định dạng JSON** (`fmt_warn`: `6.38% → 13.13%` ở VIMQA; `42.47% → 58.02%` ở VixSTORY). Kết luận: nút thắt nằm ở năng lực tiếng Việt của cặp `Mistral-7B + Llama-3-8B`, không thể sửa chỉ bằng 1 dòng nhắc ngôn ngữ.

#### 3b. `qwen-ablation-vi-prompt` — Qwen v1 (Full Test: VIMQA `1,003q` + VixSTORY `1,700q`)
Thay cả Controller và Reader bằng `Qwen/Qwen3-4B-Instruct-2507` (cửa sổ ngữ cảnh dài hơn, hỗ trợ tiếng Việt tốt hơn), nhưng vẫn giữ nguyên toàn bộ cơ sở hạ tầng cũ (`spacy en`, prompt tiếng Anh kèm 1 dòng khóa ngôn ngữ, `stall=stop`, không `include_titles`, không nhóm header, không `neighbor_window`).

* **Kết quả chính:**
  * **VIMQA (`n = 1,003`):** Raw `32.29%`, IterCOMP `32.07%` (`−0.23 [−2.38, +1.92]`, `inconclusive`), Oracle `42.99%`; giữ `13.98%` ngữ cảnh, tiết kiệm gần một nửa LLM token (**`0.532×` Raw**).
  * **VixSTORY (`n = 1,700`):** Raw nhảy vọt **`38.59%`** (từ `1.47%` của Llama), IterCOMP **`32.82%`** (`+21.82 pp` so với `transfer`), Oracle `47.91%` — nhưng **nén làm rơi mạnh `−5.77 pp [−6.60, −4.94]`** (`below_margin`, rơi trên mọi số hop, cả khi `pool_coverage = all`: `59.21% → 54.70%`).
* **Điểm mạnh:**
  * **Xóa sổ drift ngôn ngữ & lỗi JSON:** follow-up tiếng Anh rơi từ `80.9% / 86.4%` xuống **`0.00%` (VIMQA) và `0.18%` (VixSTORY)**; `format_warning = 0.00%`; lỗi context-limit Raw rơi từ `74` xuống **`0`**.
  * **Kéo mặt bằng chất lượng VixSTORY lên vùng thực dụng** (`32.8–47.9%` F1 thay vì `1.5–19.9%`).
  * **Giảm gần 47% tổng LLM token trên VIMQA (`0.532×`)** nhờ mô hình nhỏ và câu trả lời ngắn gọn hơn.
* **Điểm yếu (6 nguyên nhân gốc rễ lộ rõ qua chẩn đoán):**
  1. **Kẹt ngay vòng 2 (*pass-2 immediate stall*) cực nặng:** `52.12%` trên VIMQA (`n = 378`) và `20.69%` trên VixSTORY (`n = 1,097`), kéo `no_progress` lên `33.1%` (VIMQA) và **`56.71%`** (VixSTORY). Vì câu hỏi phụ tiếng Việt của Qwen vẫn chứa từ khóa gần câu gốc nên `p90` lọc ra đúng tập câu cũ, rồi `stall=stop` cắt ngang luôn vòng lặp! Hệ quả là `followup_gold_added` chỉ còn `4.09%` (VIMQA) và `4.00%` (VixSTORY).
  2. **Prompt tiếng Anh lệch định dạng câu trả lời tiếng Việt:** trên VIMQA, Qwen vẫn trả lời dài dòng thay vì `đúng`/`không` (`Boolean unmapped F1 = 1.75%`, `EM` chỉ `14.36%`, `cap hit = 6.08%` ở Raw); trên VixSTORY, `cap hit` là `5.65%` (Raw) và `6.94%` (Oracle).
  3. **Tách câu bằng `spacy_sentencizer` (`en`) cắt nát văn bản tiếng Việt:** cắt vụn ở viết tắt (`TP.`, `TS.`, `ĐH.`), đánh số pháp quy (`Điều 12.`, `1.`), làm đứt gãy điều kiện tuyển sinh trên VixSTORY và vỡ câu Wikipedia trên VIMQA.
  4. **Encode BGE-M3 không có tiêu đề (`include_titles = false`):** các câu tách rời khỏi đoạn quy chế mất tên trường/tên thực thể nên điểm khớp truy vấn liên trường tụt nặng (`cross` rơi `28.63% → 22.11%`, `−6.52 pp`).
  5. **Lặp header trên từng câu & đứt ngữ cảnh điều khoản quy chế (VixSTORY):** mỗi câu trích xuất đều bị lặp `[Trường | Tiêu đề]: ...` gây lãng phí token, trong khi các quy định nhiều câu liền kề bị cắt rời làm Qwen nhảy từ trả lời ở Raw sang từ chối ở Base tới **`198` câu** (trong khi chiều ngược lại chỉ cứu được `36` câu).
  6. **Cơ chế phát hiện từ chối còn sót câu mào tiếng Việt:** một số câu trả lời kiểu *"Thông tin không cung cấp..."* chưa được gắn nhãn abstention.

---

### Giai đoạn 4: Pipeline thích nghi tiếng Việt v2 (`qwen-vi-v2`: Pilot R2 → Pilot R3 → Full Test R3)

Thiết kế đồng bộ 7 cải tiến nhắm thẳng vào 6 điểm yếu của GĐ 3b (chi tiết ở Mục 3). Quá trình chốt đi qua 2 bản pilot trên VixSTORY (`R2` → `R3`):
* **Chuyển từ R2 sang R3 (khắc phục "F1 giả" từ câu mào từ chối):** Ở pilot `R2`, VixSTORY đạt F1 cao hơn trên bề mặt (`47.45% / 47.48%`), nhưng kiểm tra nhánh `Retrieved Gold` trên `20` câu có ngữ cảnh rỗng phát hiện Qwen chỉ viết đúng sentinel `INSUFFICIENT_INFORMATION` ở **`4/20`** câu, còn lại viết câu mào tiếng Việt kèm nhắc lại câu hỏi nên ăn điểm token overlap giả (`RG` trên nhóm `none` ăn tới `27.94%` F1!). Bản **R3** siết chặt prompt cấm viết lời dẫn/dùng kiến thức ngoài + mở rộng `REFUSAL_PREFIXES` trong [metrics.py](../src/vi_benchmark/metrics.py): tỷ lệ tuân thủ chính xác sentinel tăng từ **`4/20 → 16/20`**, phát hiện từ chối tổng đạt **`18/20`** (`RG none` abstention đạt **`90.0%`** trên pilot và **`85.33%`** trên full test `1,700` câu), và độ chênh `refusal_zeroed_f1` so với F1 gốc thu hẹp chỉ còn `0.74–0.89` điểm.

#### 4a. VIMQA Full Held-Out Test — `qwen-vi-v2` R3 (`n = 1,003`)
* **Kết quả chính ([report](../analysis/vimqa/test/vimqa_test1003_qwen3_4b_vi_v2_r3_report.json)):**
  * **F1 toàn tập:** Raw **`60.40%`** → IterCOMP **`60.95%`** (`+0.55 [−2.16, +3.35]`), Oracle **`75.13%`**.
  * **EM toàn tập:** Raw `44.87%` → IterCOMP **`46.26%`** (gấp **2.17×** `transfer` và **3.22×** `Qwen v1`), Oracle `58.13%`.
  * **Đối chiếu ghép cặp vượt trội (10,000 bootstrap, seed 42):**
    * So với `transfer`: IterCOMP tăng **`+24.82 pp [+21.50, +28.16]`**, `boolF1` tăng **`+13.05 pp [+9.98, +16.18]`**, và ngay cả trên **701 câu non-Boolean** vẫn tăng **`+5.70 pp [+2.31, +9.09]`** (`57.40%` vs `51.70%`).
    * So với `Qwen v1`: IterCOMP tăng **`+28.89 pp [+25.73, +32.07]`**, non-Boolean tăng **`+12.27 pp [+9.06, +15.42]`** (`57.40%` vs `45.13%`).
  * **Kiểm chứng chính xác từng nhãn Boolean (`n = 302`) — giải tỏa nghi ngờ đoán theo lớp đa số:**
    * Nhãn thiểu số **`không` (`n = 54`)**: Raw EM `55.56%` → IterCOMP EM **`64.81%`** (`boolEM 66.67%`, **+9.25 pp** nhờ nén!), Oracle EM `77.78%` (so với `0.00%` ở `transfer` và `1.85%` ở `Qwen v1`).
    * Nhãn **`đúng` (`n = 248`)**: Raw EM `65.32%` → IterCOMP EM **`70.16%`** (**+4.84 pp** nhờ nén!), Oracle EM `77.02%`.
  * **Chất lượng thu hồi & hiệu quả tài nguyên:**
    * `pass_one_support_recall` tăng từ `80.77% → 83.82%` (+3.05 pp nhờ `vi_sentencizer` + `include_titles`), và sau vòng lặp đạt **`final_sentence_recall = 89.18%`** (`all_support_sentences = 81.16%`, cao nhất mọi biến thể!).
    * `pass2_immediate_stall = 0.00%` (từ `52.12%` ở v1), `no_progress = 18.54%` (giảm gần nửa), `followup_gold_added = 10.57%` (gấp **2.6×** v1; `251/1,003` câu chạy 1 lượt `explore`, trong đó `68` câu lấy thêm được câu gold mới).
    * Giữ ngữ cảnh **`15.97%`**, tiết kiệm **`26.7%` tổng LLM token (`0.733×` Raw)**, `0` lỗi thực thi, `0.00%` follow-up tiếng Anh (`666/666`), `cap hit ≤ 0.30%`.
* **Điểm yếu còn lại (VIMQA R3):**
  1. **Trượt ngưỡng quyết định chính thức đúng `0.16` điểm:** điểm ước lượng dương (`+0.55 pp`), nhưng khoảng tin cậy ghép cặp `[−2.16, +3.35]` có cận dưới `−2.16 < −2.00`, nên vẫn bị xếp `inconclusive` theo quy tắc nghiêm ngặt (một phần do phương sai lớn ở tập câu hỏi ngắn/trả lời 1–2 từ khi EM cao).
  2. **Nhóm non-Boolean (`n = 701`) và 1-paragraph (`n = 385`) hơi giảm khi nén:** lần lượt là `−1.64 pp` (`59.04% → 57.40%`) và `−1.88 pp` (`64.83% → 62.95%`), trong khi lợi ích nén tập trung ở Boolean (`+5.63 pp`) và 2-paragraph đa chặng (`+2.06 pp`).
  3. **Khoảng cách tới Oracle vẫn còn `14.17 pp`** (`60.95%` vs `75.13%`), cho thấy vẫn còn ~10.8% câu hỗ trợ bị bỏ sót (`18.8%` câu chưa đủ toàn bộ câu gold) và `13.36%` câu chốt sớm `answerable` ở vòng 1 khi thiếu chứng cứ.
  4. **Độ trễ vẫn cao hơn Raw** (`4.56s` vs `1.45s`) do bản chất gọi Controller nối tiếp trước Reader.

#### 4b. VixSTORY Full Held-Out Test — `qwen-vi-v2` R3 (`n = 1,700`)
* **Kết quả chính ([report](../analysis/vixstory/test/vixstory_test1700_qwen3_4b_vi_v2_r3_report.json)):**
  * **F1 toàn tập:** Raw **`42.37%`** (ref0 `41.48%`), IterCOMP **`40.53%`** (ref0 `39.79%`), Retrieved Gold **`29.80%`**, Oracle **`54.17%`**.
  * **Đối chiếu ghép cặp vượt trội (10,000 bootstrap, seed 42):**
    * So với `transfer`: IterCOMP tăng **`+29.53 pp [+28.41, +30.68]`**, Oracle tăng **`+34.26 pp [+33.01, +35.51]`**.
    * So với `Qwen v1`: IterCOMP tăng **`+7.71 pp [+6.79, +8.61]`** — **gấp đôi** mức tăng của Raw (`+3.78 pp [+3.09, +4.48]`), nhờ đó **thu hẹp độ sụt nén hơn 3 lần** từ `−5.77 pp` xuống **`−1.84 pp [−2.57, −1.15]`** (ref0: `−1.70 pp [−2.44, −0.98]`), tức **cải thiện hiệu quả nén `Δ(Base − Raw)` thêm `+3.93 pp [+2.95, +4.88]`**!
  * **Phân tầng theo độ khó & phạm vi (mọi phân tầng đều cải thiện mạnh so với v1):**
    * `1-hop` (`n = 212`): Raw `60.51%` vs Base **`60.41%`** (**`−0.10 pp`**, gần như không mất chất lượng; v1 là `−4.33 pp`).
    * `within-institution` (`n = 724`): `54.38% → 53.20%` (`−1.18 pp` vs `−4.77 pp` ở v1).
    * `cross-institution` (`n = 976`): `33.46% → 31.13%` (`−2.33 pp` vs `−6.52 pp` ở v1).
    * `pool_coverage = all` (`n = 270`): `62.24% → 60.63%` (`−1.60 pp` vs `−4.51 pp` ở v1; `RG = 63.72% ≈ Oracle = 63.60%`).
  * **Độ tin cậy vận hành hoàn hảo:** **`0` lỗi thực thi** trên cả 4 nhánh (`0/1,700`), `0.00%` follow-up tiếng Anh (`2,935/2,935`), `0.03%` format warning, `0.00%` pass-2 stall (`n = 1,093`), `no_progress` rơi mạnh `56.71% → 4.88%`, `cap hit` rơi xuống `0.71%–1.29%`, `conditional_support_retention` tăng `82.35% → 85.57%`, `followup_gold_added` gần gấp đôi `4.00% → 7.41%`, tỷ lệ câu bị chuyển từ Raw trả lời sang Base từ chối giảm đúng một nửa (`198 → 99` câu).
* **Điểm yếu còn lại (VixSTORY R3) — phân tích nguyên nhân gốc rễ:**
  1. **Tổng LLM token (`1.445×` Raw, `7,447.8` vs `5,154.3`) và thời gian (`23.44s` vs `11.77s`) tăng rõ rệt.** Tuy nhiên, phân tách theo `pool_coverage` chỉ ra nguyên nhân nằm ở **Stage-1 BM25@10**, không phải lỗi thuật toán nén:
     * Nhóm **`all` (`n = 270`, BM25 tìm đủ đoạn gold):** `94.1%` dừng sớm ở `answerable`, trung bình chỉ **`1.18` vòng**, giữ **`30.1%`** ngữ cảnh, và **tiết kiệm 25% tổng LLM token (`3,724.1` = `0.75×` Raw)**!
     * Nhóm **`partial` (`n = 796`)** và **`none` (`n = 634`)** chiếm **84.12%** tập test: vì đoạn gold không tồn tại trong pool, Controller *đúng đắn* từ chối kết luận `answerable` và chạy kịch trần `max_iterations = 3` (`53.4%` ở `partial`, `66.4%` ở `none`), chiếm tới **`846 / 860` (`98.4%`)** tổng số ca đụng trần vòng lặp — kéo token ratio lên `1.50×` (`partial`) và `1.66×` (`none`), đồng thời đẩy tỷ lệ giữ ngữ cảnh gộp từ `30.1%` lên `43.25%`.
  2. **Vẫn còn khoảng cách `−1.84 pp` so với Raw (cận dưới `−2.57 < −2.00` → `inconclusive`):** ngay cả trên nhóm `all` (`n = 270`), độ phủ ký tự đoạn gold `gold_passage_char_coverage` đạt `70.9%` (`72.15%` toàn tập). Văn bản quy chế tuyển sinh dài có nhiều điều khoản ngoại lệ, bảng điểm, tổ hợp môn nằm cách xa câu chứa từ khóa chính quá ±1 câu nên vẫn bị tỉa mất ~28% nội dung chi tiết.
  3. **Trần trên bị khóa bởi Stage-1 `BM25@10`:** khoảng cách `Oracle − RG = +24.37 pp` (`54.17%` vs `29.80%`) lớn gấp hơn **13 lần** khoảng cách `Raw − Base = 1.84 pp`. Không một bộ nén nào trong pool đóng băng có thể bù được `37.29%` câu không có gold và `0%` câu liên trường đủ pool.

---

## 3. Bảng đối chiếu: Nhược điểm các giai đoạn trước → Cải tiến đã thực hiện → Hiệu quả định lượng

| # | Nhược điểm phát hiện ở giai đoạn trước | Cải tiến đã cài đặt | Vị trí trong mã nguồn / cấu hình | Tác động định lượng đo được | Tình trạng |
| :-: | :--- | :--- | :--- | :--- | :--- |
| **1** | **Vòng lặp chết (*stall*) tốn 4.24 vòng vô ích** trên MuSiQue-Ans (`1,777/2,417` mẫu lặp prompt y hệt). | Thêm **`stall_policy: stop`** — phát hiện tập câu tích lũy không tăng thì dừng trước khi gọi Controller. | [stopping.py](../src/itercomp/stopping.py), [pipeline.py](../src/itercomp/pipeline.py#L100-L127), [itercomp_stall_stop.yaml](../configs/itercomp_stall_stop.yaml) | Khớp **2,417/2,417** F1/EM; giảm **−42.0%** vòng lặp, **−37.1%** LLM token, **−39.4%** thời gian trên MuSiQue-Ans. | **Đã giải quyết triệt để** |
| **2** | **Kẹt ngay vòng 2 (`p2_stall = 52.1%` VIMQA, `20.7%` VixSTORY)** khi dùng `stall=stop` với Qwen tiếng Việt; trong khi `explore` không giới hạn ở GĐ 1b gây phình token. | Thêm **bounded `explore`** (`stall_policy: explore`, `explore_top_m: 2`, **`max_explore_passes: 1`**) + giảm `max_iterations` (`4` VIMQA / `3` VixSTORY). | [filtering.py](../src/itercomp/filtering.py#L18-L28), [pipeline.py](../src/itercomp/pipeline.py#L106-L131), [configs/vi_v2/](../configs/vi_v2/) | **`p2_stall` → `0.00%`** trên cả 2 tập; `no_progress` giảm `33.1%→18.5%` (VIMQA) & `56.7%→4.9%` (VixSTORY); `followup_gold_added` tăng `4.1%→10.6%` (VIMQA) & `4.0%→7.4%` (VixSTORY); `sentRec` VIMQA lên **`89.18%`**. | **Đã giải quyết kẹt vòng 2** (nhưng trên VixSTORY gây tăng token ở nhóm `BM25` hụt pool) |
| **3** | **Drift tiếng Anh (`80.9%–86.4%`)**, lỗi định dạng JSON (`42.1%`), Llama từ chối `94.2%` và 74 lỗi tràn 8,192 token trên VixSTORY. | Thay cặp Mistral/Llama bằng **`Qwen3-4B-Instruct-2507`** + viết **prompt tiếng Việt bản địa chuyên biệt** (`controller_vi_v2`, `reader_vimqa_vi_v2`, `reader_vixstory_vi_v2`). | [controller_vi_v2.txt](../configs/prompts/controller_vi_v2.txt), [reader_vimqa_vi_v2.txt](../configs/prompts/reader_vimqa_vi_v2.txt), [reader_vixstory_vi_v2.txt](../configs/prompts/reader_vixstory_vi_v2.txt) | EN follow-up **`0.00%`** (`666/666` VIMQA, `2,935/2,935` VixSTORY); `0` lỗi thực thi trên cả 2 tập; VIMQA IterCOMP nhảy **`36.14% → 60.95%`** (Boolean `không` EM `0% → 64.8%`, `đúng` `70.2%`); VixSTORY Raw nhảy **`1.47% → 42.37%`**, `cap hit` rơi xuống `≤ 1.3%`. | **Đã giải quyết triệt để** |
| **4** | **`spacy_sentencizer` (`en`) cắt vụn tiếng Việt** (viết tắt `TP.`, `TS.`, điều khoản `Điều 12.`, danh sách đánh số, văn bản quy chế không dấu chấm). | Viết **`vi_sentencizer`** bảo toàn exact character offset, giữ nguyên viết tắt/điều khoản/URL và tách khối dài không dấu câu. | [decomposition.py](../src/itercomp/decomposition.py#L5-L185) | Góp phần nâng `pass_one_support_recall` VIMQA từ `80.77% → 83.82%` (+3.05 pp) và giữ nguyên câu quy chế trên VixSTORY mà không phá chuẩn offset chấm điểm. | **Đã giải quyết triệt để** |
| **5** | **Câu trích xuất mất danh tính trường/thực thể** khi BGE-M3 chỉ encode thân câu rời rạc (`cross` VixSTORY rơi `−6.52 pp` ở v1). | Bật **`embedding.include_titles: true`** (mã hóa `"{title}: {text}"` trước khi chấm điểm BGE-M3) giữ nguyên hiển thị Reader sạch. | [pipeline.py](../src/itercomp/pipeline.py#L82), [configs/vi_v2/](../configs/vi_v2/) | Cùng `vi_sentencizer` nâng thu hồi vòng 1 VIMQA lên `83.82%` (`allSent = 81.16%`) và giúp VixSTORY `cross` thu hẹp độ sụt nén từ `−6.52 pp` xuống `−2.33 pp`. | **Đã giải quyết tốt** |
| **6** | **Lặp header `[Trường \| Tiêu đề]` trên từng câu** (lãng phí ngân sách nén) & **cắt đứt các câu liền kề** trong quy chế VixSTORY (`198` câu bị tụt sang abstention khi nén ở v1). | Thêm **`group_titles_by_paragraph: true`** (gom tiêu đề 1 lần mỗi đoạn) và **`neighbor_window: 1`** (chỉ bật trên VixSTORY: lấy ±1 câu liền kề trong cùng đoạn). | [prompt_builder.py](../src/itercomp/prompt_builder.py#L21-L32), [pipeline.py](../src/itercomp/pipeline.py#L18-L35) | Header chỉ còn chiếm **`7.37%`** ký tự nén; VixSTORY `condRet` tăng `82.35% → 85.57%`, `goldCharCov = 72.15%`, độ sụt `Base − Raw` giảm hơn 3× (`−5.77 → −1.84 pp`), ca lật sang abstention giảm một nửa (`198 → 99`). | **Cải thiện lớn** (đánh đổi tăng retention `35.5% → 43.3%`, và là điểm mở rộng cấu trúc xa bản gốc nhất) |
| **7** | **Câu mào từ chối tiếng Việt gây F1 giả** ở pilot R2 (`RG none` F1 = `27.94%`, chỉ `4/20` câu rỗng trả đúng `INSUFFICIENT_INFORMATION`). | Siết prompt cấm lời dẫn/kiến thức ngoài (**Hướng A / R3**) + mở rộng `REFUSAL_PREFIXES` và bổ sung chỉ số `refusal_zeroed_f1` & phân rã `exact` vs `phrase`. | [metrics.py](../src/vi_benchmark/metrics.py), [reader_vixstory_vi_v2.txt](../configs/prompts/reader_vixstory_vi_v2.txt), [reader_vimqa_vi_v2.txt](../configs/prompts/reader_vimqa_vi_v2.txt) | Tuân thủ đúng sentinel trên ngữ cảnh rỗng tăng **`4/20 → 16/20`** (`18/20` phát hiện từ chối); `RG none` abstention đạt **`85.33%`** trên full test; `0` false positive trên toàn bộ Track 1 lịch sử. | **Đã giải quyết triệt để** |

---

## 4. Ba nút thắt gốc rễ còn tồn đọng (để định hướng bước tiếp theo hoặc bàn luận *Limitations*)

1. **Nút thắt Stage-1 Retrieval trên VixSTORY (`BM25@10` chỉ đạt `33.05%` Recall@10 trên Test):**
   * `84.12%` câu hỏi thiếu ít nhất 1 đoạn gold trong pool (`37.29%` thiếu trắng, `0%` câu liên trường đủ pool). Đây vừa là nguyên nhân tạo hố ngăn cách `+24.37 pp` (`Oracle − RG`), vừa là lý do kéo chi phí LLM của IterCOMP v2 lên `1.445×` (vì trên nhóm `all` đủ pool, IterCOMP thực chất chỉ tốn **`0.75×` Raw**).
   * *Hướng mở tương lai:* nâng cấp Stage-1 retrieval (vd. query decomposition / dense+BM25 reranker đa truy vấn) thay vì chỉ tối ưu nén trong pool `BM25@10` cố định.
2. **Đánh đổi giữa tỷ lệ giữ ngữ cảnh và độ phủ chi tiết quy chế trên VixSTORY (`goldCharCov = 72.15%`, `Δ = −1.84 pp`):**
   * Ngay cả khi mở `neighbor_window = 1` và nâng retention lên `43.25%`, ~28% ký tự trong đoạn gold (thường là bảng/danh sách dài hoặc ngoại lệ nằm xa câu trọng tâm) vẫn bị cắt. Việc tiếp tục nới cửa sổ sẽ đụng trần nén `50%`, phản ánh giới hạn tự nhiên của nén cấp độ câu đối với văn bản pháp quy dày đặc thông tin.
3. **Độ trễ nối tiếp (*wall-clock latency*) của vòng lặp Controller → Reader:**
   * Dù giảm mạnh số token ngữ cảnh đưa vào Reader (giúp thời gian đọc giảm sâu), tổng thời gian cả 2 chặng trên GPU vẫn cao hơn Raw (`1.45s → 4.56s` trên VIMQA; `11.77s → 23.44s` trên VixSTORY) vì mỗi vòng nén phải gọi LLM Controller tuần tự. Nén IterCOMP vì vậy phát huy giá trị cao nhất về **tiết kiệm tổng token trên tập sạch** (`0.733×` trên VIMQA, `0.75×` trên VixSTORY `cov=all`) và **bảo vệ Reader có cửa sổ hẹp**, chứ chưa rút ngắn độ trễ đầu-cuối khi dùng cùng một mô hình 4B trên GPU đơn.
