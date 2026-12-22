# Pipeline VIMQA IterCOMP & Bảng phân tích đối chiếu với Baseline MuSiQue-Ans

*Cập nhật: 17/12/2026 · Nhánh: `feature/vietnamese-benchmarks`*

Tài liệu này mô tả luồng pipeline đầy đủ của **IterCOMP** trên tiếng Việt (**VIMQA**) và đối chiếu trực tiếp giữa **Baseline MuSiQue-Ans của nhóm** (`stall_stop`), **VIMQA Track 1 (`transfer`)**, và **VIMQA `qwen-vi-v2` R3**.

---

## 1. Kiến trúc Pipeline (So sánh luồng chạy chuẩn nhóm vs. VIMQA `qwen-vi-v2` R3)

```mermaid
flowchart TD
    IN["Đầu vào: Câu hỏi Q + Tập ứng viên cố định\n(MuSiQue: 20 đoạn | VIMQA: 10 đoạn)"] --> DEC

    DEC{"1. Tách câu (Decomposition)"}
    DEC -->|"MuSiQue & VIMQA transfer"| DEC_EN["spacy_sentencizer (en)"]
    DEC -->|"VIMQA qwen-vi-v2 R3"| DEC_VI["vi_sentencizer (vi)\nGiữ viết tắt, số thứ tự, exact offset"]

    DEC_EN --> ENC_EN["2. Encode BGE-M3 (chỉ thân câu)\nembedding.include_titles = false"]
    DEC_VI --> ENC_VI["2. Encode BGE-M3 (kèm tiêu đề)\nembedding.include_titles = true: 'Title: text'"]

    ENC_EN --> LOOP["Khởi tạo vòng lặp t = 1\nQuery hiện tại q_1 = Q, Tập tích lũy E_0 = rỗng"]
    ENC_VI --> LOOP

    LOOP --> SCORE["3. Chấm điểm lai BGE-M3 (Eq. 1-4)\nScore(q_t, s) = 0.6 * Dense + 0.4 * Sparse"]
    SCORE --> FILT["4. Lọc thích nghi phân vị toàn cục (Eq. 5)\nChọn câu có Score >= p90 (linear, inclusive)"]
    FILT --> ACC["5. Hợp đơn điệu vào tập tích lũy\nE_t = E_(t-1) U R_t (giữ thứ tự gốc, neighbor = 0)"]

    ACC --> STALL{"6. Kiểm tra Stall\n(t >= 2 và E_t == E_(t-1))?"}
    STALL -->|"Không stall (có câu mới)"| RENDER["7. Ghép ngữ cảnh nén C_t\n(order: source, không in tiêu đề)"]
    STALL -->|"Có stall — MuSiQue & transfer\n(stall_policy = stop)"| STOP_NP["Dừng sớm: no_progress\n(Bỏ qua lệnh gọi Controller trùng lặp)"]
    STALL -->|"Có stall — qwen-vi-v2 R3\n(bounded explore)"| EXP{"Còn ngân sách explore?\n(max_explore_passes = 1)"}
    EXP -->|"Còn (lần đầu stall)"| ADD_M["Lấy thêm top m = 2 câu chưa chọn\ncó điểm BGE-M3 cao nhất -> cập nhật E_t"]
    ADD_M --> RENDER
    EXP -->|"Hết ngân sách / hết pool"| STOP_NP

    RENDER --> CTRL["8. LLM Controller đánh giá đủ bằng chứng\n• MuSiQue & transfer: Mistral-7B + Prompt EN\n• qwen-vi-v2 R3: Qwen3-4B + Prompt VI (controller_vi_v2)"]
    CTRL --> JUDG{"Controller trả JSON"}
    JUDG -->|"answer = answerable"| STOP_ANS["Dừng: answerable"]
    JUDG -->|"answer = unanswerable\n& t < max_iter (5 hoặc 4)"| NEXT["Cập nhật q_(t+1) = follow_up_question\nt = t + 1"]
    NEXT --> SCORE
    JUDG -->|"answer = unanswerable\n& t == max_iter"| STOP_MAX["Dừng: max_iterations"]

    STOP_NP --> READ
    STOP_ANS --> READ
    STOP_MAX --> READ

    READ["9. LLM Reader trả lời 1 lần từ ngữ cảnh nén cuối C_final\n• MuSiQue & transfer: Llama-3-8B + Prompt EN (cap = 64)\n• qwen-vi-v2 R3: Qwen3-4B + Prompt VI (ép đúng/không, cap = 64)"]
    READ --> EVAL["10. Chấm điểm & Đối chứng 3 nhánh\nRaw (100%) vs. IterCOMP (~16%) vs. Oracle (~19.3%)\nF1, EM, boolF1, Sentence Recall, Token Economy, Paired Bootstrap CI"]
```

### Tóm tắt 6 điểm giống nhau & 6 điểm khác biệt so với Baseline MuSiQue của nhóm

- **6 điểm giữ nguyên 100% (bảo toàn lõi IterCOMP):**
  1. Training-free, trích xuất nguyên văn cấp độ câu (*extractive sentence-level*), không viết lại văn bản.
  2. Cùng encoder `BAAI/bge-m3` (FP16) và công thức lai `0.6 × dense + 0.4 × sparse` ([relevance.py](../src/itercomp/relevance.py)).
  3. Cùng ngưỡng lọc phân vị `p90 linear inclusive` ([filtering.py](../src/itercomp/filtering.py)).
  4. Cùng cơ chế tích lũy đơn điệu theo thứ tự tài liệu (`order: source`, `separator: "\n"`, `context.include_titles: false`, `neighbor_window: 0`).
  5. Cùng thiết lập suy luận `greedy decoding` (`seed: 42`, 4-bit `NF4`, `controller_retries: 0`, `reader.max_new_tokens: 64`) và sentinel `INSUFFICIENT_INFORMATION`.
  6. Cùng đo tỷ lệ giữ ngữ cảnh gộp trên một tokenizer chuẩn duy nhất (`Meta-Llama-3-8B-Instruct`).
- **6 điểm khác biệt ở `VIMQA qwen-vi-v2` R3:**
  1. Đổi backbone `Mistral-7B / Llama-3-8B` → `Qwen3-4B-Instruct-2507` cho cả Controller và Reader.
  2. Đổi `spacy_sentencizer (en)` → `vi_sentencizer (vi)` ([decomposition.py](../src/itercomp/decomposition.py)).
  3. Bật `embedding.include_titles: true` khi encode câu bằng BGE-M3 ([pipeline.py](../src/itercomp/pipeline.py)).
  4. Nâng `stall_policy: stop` → `explore` có trần (`explore_top_m: 2`, `max_explore_passes: 1`).
  5. Rút trần vòng lặp `max_iterations`: `5` → `4`.
  6. Dùng prompt tiếng Việt bản địa ([controller_vi_v2.txt](../configs/prompts/controller_vi_v2.txt), [reader_vimqa_vi_v2.txt](../configs/prompts/reader_vimqa_vi_v2.txt)) thay prompt tiếng Anh gốc.

---

## 2. Bảng phân tích đối chiếu: Baseline MuSiQue của nhóm vs. VIMQA `transfer` vs. VIMQA `qwen-vi-v2` R3

| Hạng mục phân tích | **MuSiQue-Ans — Baseline của nhóm** (`stall_stop`, EN) | **VIMQA — `Track 1: transfer`** (Cầu nối ngang hàng 100%) | **VIMQA — `qwen-vi-v2` R3** (Baseline tiếng Việt tốt nhất) |
| :--- | :--- | :--- | :--- |
| **Tập dữ liệu & quy mô** | MuSiQue-Ans Dev (`n = 2,417`, 20 đoạn/câu) | VIMQA Held-out Test (`n = 1,003`, 10 đoạn/câu) | VIMQA Held-out Test (`n = 1,003`, 10 đoạn/câu) |
| **File cấu hình** | [itercomp_stall_stop.yaml](../configs/itercomp_stall_stop.yaml) | [itercomp_vimqa.yaml](../configs/itercomp_vimqa.yaml) | [itercomp_vimqa_qwen_vi_v2.yaml](../configs/vi_v2/itercomp_vimqa_qwen_vi_v2.yaml) |
| **Controller / Reader** | `Mistral-7B-v0.3` / `Llama-3-8B` (NF4) | `Mistral-7B-v0.3` / `Llama-3-8B` (NF4) | `Qwen3-4B-Instruct-2507` cho cả 2 vai (NF4) |
| **Encoder & chấm điểm** | `BGE-M3` (`0.6` dense + `0.4` sparse), `include_titles = false` | `BGE-M3` (`0.6` dense + `0.4` sparse), `include_titles = false` | `BGE-M3` (`0.6` dense + `0.4` sparse), **`include_titles = true`** |
| **Tách câu (`decomposition`)** | `spacy_sentencizer` (`en`) | `spacy_sentencizer` (`en`) | **`vi_sentencizer`** (`vi`, bảo toàn exact offset) |
| **Lọc & chính sách stall** | `p90 linear`, `stall = stop`, `max_iter = 5`, `neighbor = 0` | `p90 linear`, `stall = stop`, `max_iter = 5`, `neighbor = 0` | `p90 linear`, **`explore` có trần (`m=2`, `max_exp=1`)**, `max_iter = 4`, `neighbor = 0` |
| **Prompt & ngữ cảnh đọc** | Prompt EN gốc (có `INSUFFICIENT_INFORMATION`), không header | Prompt EN gốc (có `INSUFFICIENT_INFORMATION`), không header | **Prompt VI bản địa** (ép `đúng`/`không`, cấm lời dẫn từ chối), không header |
| **Raw F1** *(không nén)* | 6.63% *(prompt sửa: 25.87%)* | 33.83% *(boolF1: 38.01%)* | **60.40%** *(EM: 44.87%)* |
| **IterCOMP F1 / EM** | **17.80% / 12.78%** *(prompt sửa: 30.33% / 20.31%)* | **36.14% / 21.34%** *(boolF1: 48.00%)* | **60.95% / 46.26%** *(boolF1: 61.05%)* |
| **Oracle F1** *(cận trên)* | 39.26% *(prompt sửa: 53.98%)* | 46.94% *(boolF1: 63.20%)* | **75.13%** *(EM: 58.13%)* |
| **Δ F1 (`IterCOMP − Raw`)** | **+11.17 pp** *(prompt sửa: +4.46 pp)* | **+2.31 pp `[+0.16, +4.42]`** → **Pass** | **+0.55 pp `[−2.16, +3.35]`** → Inconclusive *(hụt biên −2.00 đúng 0.16 pp)* |
| **Phân tầng nổi bật** | 2-hop `23.38%`, 3-hop `13.81%`, 4-hop `8.06%` | Non-bool `+3.31 pp`; 2-đoạn **`+4.34 pp`**; Bool unmapped **`0.00%`** | 2-đoạn **`+2.06 pp`**; Bool **`+5.63 pp`** (`không` EM `64.8%`, `đúng` `70.2%`); Non-bool `−1.64 pp` |
| **Phục hồi so với Oracle (`Base/Ora`)** | 45.34% | 76.98% | **81.13%** |
| **Thu hồi bằng chứng** | `all_support_paragraphs = 51.68%` | `sentRec`: `80.77% → 84.96%` (`allSent = 75.87%`) | `sentRec`: **`83.82% → 89.18%`** (**`allSent = 81.16%`**) |
| **Vòng lặp & tắc nghẽn** | `2.46` vòng · `no_progress = 73.5%` | `1.59` vòng · `no_progress = 38.2%` · `p2_stall = 17.5%` | **`1.46` vòng** · **`no_progress = 18.5%`** · **`p2_stall = 0.00%`** |
| **Drift tiếng Anh & lỗi parse** | N/A (tiếng Anh) · parse err `0.08%` | **EN follow-up = `80.87%`** · `fmt_warn = 6.58%` · parse err `0.00%` | **EN follow-up = `0.00%` (0/666)** · `fmt_warn = 1.64%` · parse err `0.00%` |
| **Tỷ lệ từ chối (`Raw → Base`)** | `84.4% → 60.8%` *(rất cao do Llama)* | `28.8% → 17.6%` | **`7.0% → 8.0%`** *(trả lời thực chất)* |
| **Tỷ lệ giữ ngữ cảnh gộp** | 18.49% | 16.10% | **15.97%** |
| **Tổng LLM token (`Base / Raw`)** | **0.947×** (`2,218.2` tok — tiết kiệm `5.3%`) | 1.007× (`1,459.6` vs `1,450.1` tok) | **0.733×** (`1,220.3` vs `1,664.6` tok — **tiết kiệm `26.7%`**) |
| **Thời gian (`Raw → Base`)** | `3.57s → 9.18s` | `2.01s → 6.08s` | **`1.45s → 4.56s`** |
| **Điểm mạnh cốt lõi** | Bám sát bài báo gốc 100%; `stop` cắt −37.1% token so với `stall=none` mà không đổi 1 dự đoán nào. | **So sánh ngang hàng 100%** với MuSiQue của nhóm; đạt tiêu chuẩn thống kê (`+2.31 pp`, giữ `16.1%`). | Chất lượng vượt trội (**+24.82 pp** vs `transfer`, non-bool **+5.70 pp**), sạch lỗi tiếng Việt, thu hồi câu cao nhất (`89.2%`), tiết kiệm token tốt nhất (`0.733×`). |
| **Hạn chế chính** | Llama từ chối quá nặng ở prompt gốc (`84.4%`); 73.5% câu dừng vì `no_progress`. | 80.9% follow-up bằng tiếng Anh; 0% Boolean gốc; tổng token chưa giảm (`1.007×`). | Khác 6 cấu hình so với MuSiQue (không so *apples-to-apples* trực tiếp); biên dưới CI hơi lố `−2.00` (`−2.16`) do nhóm 1-đoạn/non-bool hơi giảm nhẹ. |
| **Vai trò khuyến nghị trong nhóm** | **Mốc gốc tiếng Anh** của cả nhóm. | **Cầu nối bắt buộc** để đối chiếu trực tiếp với MuSiQue trong bảng chung. | **Hệ thống tiếng Việt chính / baseline làm việc** cho các cải tiến & ablation tiếp theo. |

---

## 3. Khuyến nghị trình bày khi ghép chung với kết quả của nhóm

1. **Giữ `VIMQA Track 1 (transfer)` làm cầu nối so sánh trực tiếp với MuSiQue-Ans:** đây là cấu hình giống 100% baseline của nhóm, giúp bảng so sánh liên ngôn ngữ (*EN ↔ VI*) hoàn toàn công bằng và đạt chuẩn thống kê (`+2.31 [+0.16, +4.42]`, giữ `16.10%` ngữ cảnh).
2. **Đặt `VIMQA qwen-vi-v2` R3 làm nhánh thích nghi tiếng Việt tốt nhất (hoặc working baseline mới):** giải quyết dứt điểm 3 lỗi lớn của `transfer` (`80.9%` drift tiếng Anh → `0%`, `0%` Boolean unmapped → `64.8%`/`70.2%` EM theo nhãn `không`/`đúng`, `1.007×` token → `0.733×`), đồng thời đẩy chất lượng tuyệt đối tăng `+24.82 pp` (`36.14% → 60.95%`).

**Nguồn dữ liệu kiểm chứng:**
- [cross_benchmark_primary_comparison.json](../analysis/cross_benchmark_primary_comparison.json)
- [stall_stop_replay_dev.json](../analysis/stall_stop_replay_dev.json)
- [vimqa_test1003_transfer_report.json](../analysis/vimqa/test/vimqa_test1003_transfer_report.json)
- [vimqa_test1003_qwen3_4b_vi_v2_r3_report.json](../analysis/vimqa/test/vimqa_test1003_qwen3_4b_vi_v2_r3_report.json)
