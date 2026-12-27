# Báo cáo Toàn diện: Đánh giá Khả năng Tổng quát hóa (*Carry-Over*) & Đối chiếu 2 Bản `origin/main` trên VIMQA

*Cập nhật: 27/12/2026 · Mốc kiến trúc kiểm thử: `origin/main` (`9af8287`, nguyên bản 100%) · Phạm vi: VIMQA Validation `pilot60` (`n = 60`), VIMQA Held-Out `test1003` (`n = 1,003`), đối chiếu với MuSiQue-Ans Dev (`n = 2,417`)*

---

## 1. Tóm tắt điều hành (*Executive Summary*)

Báo cáo này tổng hợp trọn bộ 3 đợt thực nghiệm kiểm chứng tính tổng quát hóa xuyên tập dữ liệu và xuyên ngôn ngữ (*cross-dataset & cross-lingual carry-over*) của **2 bản chính thức trên nhánh `origin/main` (`9af8287`)** — **Bản 1 (`Original IterCOMP`: `itercomp_original.yaml`, `stall = none`, không tiêu đề)** và **Bản 2 (`Final baseline`: `stop_titled_revised_non_compact_reader`)** — khi chuyển từ **MuSiQue-Ans (EN)** sang **VIMQA (VI)** mà **không sửa bất kỳ dòng mã nào trong `src/itercomp/`**.

### 5 kết luận cốt lõi đã được chứng minh bằng số liệu thực nghiệm trên đủ `1,003` câu held-out test

1. **`+ stop` tương đương toán học tuyệt đối (`0 / 1,003` câu khác biệt) và tiết kiệm >36% chi phí:** Chạy trực tiếp trên GPU cho Bản 1 (`orig_en_llama`, `stall = none`) và `transfer` (`stall = stop`) cho **kết quả chất lượng khớp 100.00%** (`36.14% F1 / 21.34% EM / 48.00% BoolF1`), trong khi `stop` cắt **`−40.2%` số vòng** (`2.66 → 1.59`), **`−36.1%` tổng LLM token** (`2,284 → 1,460`) và **`−36.9%` thời gian** (`9.63s → 6.08s`), đồng nhất với MuSiQue Dev (`−42.0%` vòng, `−37.1%` token).
2. **`+ paragraph titles` (cả BGE-M3 lẫn Context) là cải tiến carry-over mạnh nhất, Pareto-dominating trên mọi cấu hình:**
   - Trên `VIMQA test1003` với cùng Reader Llama EN (`titles_orig_reader − orig_en_llama`): **Ans F1 `+2.81 pp`** `[+0.91, +4.72]`, **Ans EM `+3.59 pp`** (`p = 0.0011`), **BoolF1 `+3.61 pp`** `[+1.05, +6.14]`, **Non-Boolean `+4.02 pp`**, `SentRec` tăng `84.96% → 87.14%`, đồng thời **giảm `−39.3%` LLM token** (`2,284 → 1,387`, thấp hơn cả `Raw` `1,450`) và **nhanh hơn `−46.3%`** (`9.63s → 5.17s`).
   - Khi ghép bộ nén `stop + titles` của Bản 2 với Reader `Qwen3-4B` tiếng Việt (`orig_reader_vi_qwen`), hệ thống lập đỉnh cao nhất toàn dự án trên `VIMQA test1003`: **`62.54% F1 / 47.06% EM`**, vượt cả `orig_vi_qwen` (**`+3.76 pp`**, `p = 0.0087`, nhanh hơn `−30.3%`) lẫn `qwen_vi_v2_r3` (`60.95%`, riêng Non-Boolean **`+2.69 pp`** và 1-đoạn **`+5.41 pp`** nhờ bật `context.include_titles = true`).
3. **`+ revised_cited_facts` KHÔNG carry-over zero-shot nếu giữ prompt EN, nhưng CARRY-OVER RÕ Ở NHÓM ĐA CHẶNG khi bản địa hóa prompt Reader sang VI (giữ 100% trọng số `Llama-3-8B`):**
   - Trên `pilot60`, giữ nguyên prompt EN làm sập điểm tự động (`25.73% → 14.32% F1`, `42.39% → 15.98% BoolF1`) do viết cả câu tiếng Anh dài và dịch đáp án (`26.67%`), dù kiểm toán ngữ nghĩa nhóm Boolean cho thấy độ đúng thực tăng từ **`41.7% → 62.5%`**.
   - Sau khi bản địa hóa duy nhất prompt Reader ([reader_cited_facts_vi.txt](../configs/prompts/reader_cited_facts_vi.txt)) và khóa sang `VIMQA test1003`, **`cited_reader_vi_llama`** đạt **`52.55% F1 / 37.79% EM / 52.75% BoolF1`** (`97.4% parsed`, `1.60% invalid_answer_line`, từ chối giảm `15.55% → 5.78%`, tổng token vẫn **ít hơn Bản 1 `−17.7%`**).
   - Tách riêng trên cùng ngữ cảnh `titles_orig_reader`, lợi ích tập trung chính xác vào nhóm **2-đoạn đa chặng (`+4.53 pp` BoolF1 `[+0.37, +8.62]`)** và **ngữ cảnh dài (`+5.15 pp` BoolF1 `[+0.78, +9.48]`)** — khớp gần như từng điểm phần trăm với mức tăng `+4.39 pp` trên MuSiQue Dev — còn ở nhóm **1-đoạn** bị giảm `−3.78 pp` do ép đáp án ngắn cắt gọn span kiểu ViQuAD.
   - Ngay cả khi so ngang cùng có prompt tiếng Việt với Bản 1 (`cited_reader_vi_llama − orig_vi_llama`), Bản 2 vẫn thắng có ý nghĩa thống kê **`+4.57 pp` Ans F1 `[+1.56, +7.53]`**, **`+4.77 pp` BoolF1 `[+1.77, +7.73]`**, và **`+7.08 pp` ở nhóm 2-đoạn `[+2.89, +11.19]`**.
4. **Hiệu ứng của `cited_reader` phụ thuộc backbone (*model-dependent*):** Giúp mạnh cho `Llama-3-8B` (vốn từ chối nặng và yếu suy luận 2-hop), nhưng trên `Qwen3-4B` (`pilot60`) lại phản tác dụng ở câu Boolean (`75.0% → 37.5%`) do mô hình 4B tự đảo chiều so sánh năm sinh khi viết CoT dài và quá nhạy với `MISSING:` trên câu phủ định gián tiếp.
5. **Hiệu ứng cộng hưởng siêu cộng (*super-additive synergy*) trên Bản 1:** Trên `VIMQA test1003` (`stall = none`, no titles), chỉ đổi sang `Qwen3-4B` giữ prompt EN (`orig_en_qwen`) làm `BoolF1` tụt `−3.57 pp`; chỉ dịch prompt VI trên `Mistral/Llama` (`orig_vi_llama`) giữ `BoolF1` đi ngang `−0.01 pp`; nhưng **kết hợp cả hai (`orig_vi_qwen`) bật nhảy `+10.88 pp` BoolF1 / `+22.64 pp` F1** (`48.00% → 58.88% BoolF1`, hiệu ứng tương tác thuần **`+14.46 pp`**).

---

## 2. Thiết kế thực nghiệm & Kiểm soát tính nguyên bản

### 2.1. Hai bản chính thức trên nhánh `origin/main` (`9af8287`)

| Hạng mục | Bản 1: **Original IterCOMP** (`itercomp_original.yaml`) | Bản 2: **Final Baseline** (`itercomp_stall_stop_with_titles_revised_cited_reader.yaml`) |
| :--- | :--- | :--- |
| **Backbone** | `BGE-M3` / `Mistral-7B-v0.3` / `Llama-3-8B` (NF4, greedy `seed=42`) | Cùng 3 model, pin revision cứng (`5617a9f6`, `c170c708`, `8afb486c`) |
| **Tách câu & lọc** | `spacy_sentencizer (en)`, `0.6 dense + 0.4 sparse`, `p90 linear`, `order: source` | Giữ nguyên 100% |
| **Tiêu đề đoạn** | `embedding.include_titles: false`, `context.include_titles: false` | **`embedding.include_titles: true`**, **`context.include_titles: true`** |
| **Chính sách dừng** | `stall_policy: none` (`max_iterations = 5`) | **`stall_policy: stop`** (`max_iterations = 5`) |
| **Reader & Cap** | `answer_only` (`reader.txt`), `max_new_tokens = 64` | **`revised_cited_facts`** (`reader_cited_facts.txt`, SHA `aa002842...`), **`max_new_tokens = 384`** |

### 2.2. Quy trình kiểm thử 3 giai đoạn trên VIMQA & công cụ tái lập

Toàn bộ suy luận GPU đều chạy trực tiếp từ gói mã nguồn nguyên bản `origin/main` (`src/itercomp/` không đổi, đảm bảo `algorithm_source_sha256` bất biến):
- **GĐ 1 (`pilot60`, `n = 60`, Zero-Shot EN):** [run_vimqa_origin_main_cited_reader_kaggle.ipynb](../notebooks/run_vimqa_origin_main_cited_reader_kaggle.ipynb) → [report.json](../analysis/vimqa/pilot/origin_main_cited_reader/report.json).
- **GĐ 2 (`pilot60`, `n = 60`, Bản địa hóa Reader VI trên cùng file nén GĐ 1):** [run_vimqa_cited_reader_vi_kaggle.ipynb](../notebooks/run_vimqa_cited_reader_vi_kaggle.ipynb) → [report.json](../analysis/vimqa/pilot/origin_main_cited_reader_vi/report.json).
- **GĐ 3a (`test1003`, `n = 1,003`, Full Held-Out Bản 2):** [run_vimqa_test1003_origin_main_carryover_kaggle.ipynb](../notebooks/run_vimqa_test1003_origin_main_carryover_kaggle.ipynb) → [report.json](../analysis/vimqa/test/origin_main_carryover/report.json).
- **GĐ 3b (`test1003`, `n = 1,003`, Ma trận 2 × 2 Bản 1 Original):** [run_vimqa_original_ablation_kaggle.ipynb](../notebooks/run_vimqa_original_ablation_kaggle.ipynb) → [report.json](../analysis/vimqa/test/original_ablation/report.json).
- **Chấm điểm thống nhất:** [evaluate_vimqa_cited_reader.py](../scripts/evaluate_vimqa_cited_reader.py) (đọc cờ `reader_abstained` / `reader_parse_status` cho các nhánh `cited_reader`, ưu tiên `reference_*_context_tokens` trên tokenizer Llama-3 cho các nhánh Qwen, kiểm định ghép cặp 10,000 bootstrap reps trên `test1003` và 2,000 reps trên `pilot60`).

---

## 3. Giai đoạn 1 — Kiểm thử Zero-Shot nguyên bản (`VIMQA pilot60`, `n = 60`)

Nguồn: [origin_main_cited_reader/report.json](../analysis/vimqa/pilot/origin_main_cited_reader/report.json) · [paired_questions.csv](../analysis/vimqa/pilot/origin_main_cited_reader/paired_questions.csv).

### 3.1. Kết quả đối chứng 3 nấc trên `pilot60`

| Nhánh | Ans F1 | Ans EM | BoolF1 | BoolEM | Non-Bool (`n=36`) | Bool (`n=24`) BoolF1 | Từ chối | SentRec | Ret% | Số vòng | Thời gian |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `transfer_raw` | 22.91% | 13.33% | 24.58% | 15.00% | 38.18% | 4.17% | 41.67% | 100.0% | 100.0% | 0.00 | 1.79s |
| `transfer` *(stop, no titles)* | 24.36% | 15.00% | 37.69% | 28.33% | 40.59% | 33.33% | 25.00% | 84.83% | 15.84% | 1.57 | 6.28s |
| **`titles_orig_reader`** *(+ titles)* | **25.73%** | **18.33%** | **42.39%** | **35.00%** | **42.88%** | **41.67%** | **20.00%** | 84.83% | 16.15% | **1.50** | **5.82s** |
| **`cited_reader`** *(+ titles + cited EN)* | **14.32%** | **10.00%** | **15.98%** | **11.67%** | **23.86%** | **4.17%** | **20.00%** | 84.83% | 16.15% | 1.50 | 14.76s |
| `transfer_oracle` | 38.61% | 26.67% | 53.61% | 41.67% | 64.35% | 37.50% | 15.00% | 100.0% | 19.80% | 0.00 | 0.85s |

- `titles_orig_reader − transfer`: Ans F1 **`+1.37 pp`** `[−5.99, +8.85]`, Ans EM **`+3.33 pp`**, BoolF1 **`+4.70 pp`** `[−5.04, +14.48]`, BoolEM **`+6.67 pp`** (7/3), giảm `no_progress` (`48.3% → 38.3%`), giảm drift tiếng Anh ở controller (`79.4% → 64.8%`).
- `cited_reader − titles_orig_reader`: Ans F1 **`−11.41 pp`** `[−19.73, −4.12]`, BoolF1 **`−26.41 pp`** `[−37.97, −15.98]`, BoolEM **`−23.33 pp`** (`0` thắng / `14` thua, **`p = 0.00012`**), dù định dạng đạt **`60/60` `parsed`**, `0%` `invalid_answer_line`, `0%` `truncated`, chỉ `1/60` `unknown_citations`.

### 3.2. Kiểm toán định tính từng câu — Tại sao suy luận tốt hơn nhưng điểm lại sập?

1. **Viết cả câu tiếng Anh dài sau `ANSWER:` (nguyên nhân lớn nhất):**
   - Trên **24 câu Boolean**, kiểm toán thủ công từng câu cho thấy `cited_reader` thực chất **suy luận đúng ngữ nghĩa `15/24` câu (`62.5%`)**, vượt xa `titles_orig_reader` (`10/24 = 41.7%`, cứu 5 câu từ chối và sửa 2 câu đoán sai `NO`, chỉ mất 2 câu). Nhưng `14/15` câu đó viết cả câu kiểu `"Yes, David Seaman is younger than Lyndon B. Johnson."` → bộ map `BOOLEAN_EQUIVALENTS` chấm `0.00`, kéo `BoolF1` từ `41.67% → 4.17%`.
   - Trên Non-Boolean 2-đoạn, `cited_reader` cũng giải đúng thêm 3 ca khó mà `orig` sai (`Skelleftehamn`, `Trung Tây / Midwest`, `Tây / west`), nhưng chỉ đạt `0.00–0.20` F1 vì viết câu tiếng Anh dài.
2. **Quán tính dịch đáp án sang tiếng Anh (*English answer drift*):** Tỷ lệ đáp án tiếng Anh ở Non-Boolean vọt từ **`0.00% → 26.67%`** (`17/48` câu trả lời chuyển sang tiếng Anh, vd. `'Tổng thống Hoa Kỳ.' → 'The President of the United States.'`, `'Hiệp hội Viện Đại học Bắc Mỹ' → '...Association of American Universities.'`).
3. **Lỗi chốt nhầm thực thể cầu nối (*Bridge-Entity Slip*, 3 ca 2-đoạn):** Ở `Liverpool`, `Hoa Đông`, `Interscope Records`, Llama đã trích đúng đáp án cuối trong phần facts nhưng chốt nhầm thực thể trung gian (`The Beatles.`, `Japan.`, `Born This Way`) ở dòng `ANSWER:`.

→ **Quyết định sau GĐ 1:** Dừng, **không** chạy `test1003` với bản prompt EN nguyên xi; chuyển sang GĐ 2 bản địa hóa prompt Reader sang tiếng Việt.

---

## 4. Giai đoạn 2 — Bản địa hóa Prompt Reader sang Tiếng Việt (`VIMQA pilot60`, `n = 60`)

Nguồn: [origin_main_cited_reader_vi/report.json](../analysis/vimqa/pilot/origin_main_cited_reader_vi/report.json) · [paired_questions.csv](../analysis/vimqa/pilot/origin_main_cited_reader_vi/paired_questions.csv).

Trên **chính xác cùng file nén `stop + titles` của GĐ 1** (không nén lại), chúng tôi chạy `--stage read` cho 3 nhánh mới với prompt [reader_cited_facts_vi.txt](../configs/prompts/reader_cited_facts_vi.txt) (giữ nguyên parser `[pX_sY]`, `MISSING:`, `ANSWER:`, `INSUFFICIENT_INFORMATION`, khóa cụm ngắn tiếng Việt & `đúng`/`không`) và prompt đối chứng [reader_vimqa_vi_v2.txt](../configs/prompts/reader_vimqa_vi_v2.txt):

| Nhánh trên cùng nén `origin/main` (`pilot60`) | Ans F1 | Ans EM | BoolF1 | Non-Bool (`36`) | Bool (`24`) BoolF1 | 2-đoạn (`36`) BoolF1 | Từ chối | ReadTok | Thời gian |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `titles_orig_reader` *(Llama EN orig)* | 25.73% | 18.33% | 42.39% | 42.88% | 41.67% | 34.13% | 20.00% | 5.6 | 5.82s |
| `cited_reader` *(Llama EN cited)* | 14.32% | 10.00% | 15.98% | 23.86% | 4.17% | 9.68% | 20.00% | 128.2 | 14.76s |
| **`cited_reader_vi_llama`** *(Llama VI cited)* | **47.51%** | **40.00%** | **47.51%** | **45.85%** | **50.00%** | **47.09%** | **10.00%** | 180.7 | 18.54s |
| **`orig_reader_vi_qwen`** *(Qwen VI orig)* | **61.20%** | **50.00%** | **61.20%** | 52.00% | **75.00%** | **59.63%** | 13.33% | 5.5 | **5.74s** |
| `cited_reader_vi_qwen` *(Qwen VI cited)* | 46.59% | 35.00% | 46.59% | **52.65%** | 37.50% | 42.96% | 26.67% | 156.8 | 19.52s |
| *Tham chiếu: `qwen_vi_v2_r3`* | 59.20% | 46.67% | 59.20% | 57.00% | 62.50% | 57.22% | 13.33% | 5.8 | 4.18s |

- **Trên `Llama-3-8B` (`cited_reader_vi_llama`):** Chỉ đổi prompt Reader `EN → VI` trên đúng trọng số `origin/main` lập tức đảo ngược hoàn toàn: **`+33.20 pp` F1** `[+20.76, +45.45]` / **`+31.53 pp` BoolF1** so với `cited_reader` EN (`non_bool_english_answer_rate: 26.67% → 0.00%`), và vượt hẳn `titles_orig_reader` (**`+21.78 pp` F1**, **`+5.12 pp` BoolF1**, riêng 2-đoạn **`+12.96 pp`**). Sửa được 2/3 ca bridge-entity slip (`Liverpool`, `Interscope Records`).
- **Trên `Qwen3-4B` (`cited_reader_vi_qwen` vs `orig_reader_vi_qwen`):** Nhóm Non-Boolean nhỉnh hơn (`52.00% → 52.65%`, giải đẹp `Skelleftehamn`, `Liverpool`, `Trung Tây`), nhưng nhóm Boolean rớt mạnh (`75.00% → 37.50%`, tổng thể `−14.61 pp`, `p = 0.049`) do 3 nguyên nhân: (i) mô hình 4B tự đảo ngược logic so sánh năm sinh khi viết CoT dài (3 ca `Roy Makaay`, `Adrian Cronauer`, `David Seaman` kết luận *sinh sau → lớn tuổi hơn*), (ii) chốt tên thực thể thay vì `đúng`/`không` (5 ca), và (iii) quá nhạy với `MISSING:` trên câu phủ định gián tiếp (`13.3% → 26.7%` từ chối).
- **Phát hiện bất ngờ:** `orig_reader_vi_qwen` (bộ nén `origin/main` + Reader Qwen VI gọn) đạt **`61.20% F1 / 50.00% EM`**, vượt cả `qwen_vi_v2_r3` (`59.20%`) trên `pilot60`.

→ **Quyết định sau GĐ 2:** Khóa nguyên prompt `reader_cited_facts_vi.txt` (`046597fd...`) và chạy full held-out `test1003` cho 3 nhánh chiến lược của Bản 2 (`titles_orig_reader`, `cited_reader_vi_llama`, `orig_reader_vi_qwen`, bỏ 2 nhánh `cited_reader` EN và `cited_reader_vi_qwen`) + chạy ma trận 2 × 2 đầy đủ của Bản 1 Original để đối chiếu trọn vẹn.

---

## 5. Giai đoạn 3 — Đánh giá Toàn diện & Đối chiếu 2 Bản `origin/main` trên Held-Out `VIMQA test1003` (`n = 1,003`)

Nguồn: [origin_main_carryover/report.json](../analysis/vimqa/test/origin_main_carryover/report.json) · [original_ablation/report.json](../analysis/vimqa/test/original_ablation/report.json) · 10,000 bootstrap reps.

### 5.1. Ma trận 2 × 2 trên Bản 1 (`Original IterCOMP`, `stall = none`, no titles)

| Nhánh (`test1003`, `n = 1,003`) | Ans F1 | Ans EM | BoolF1 | BoolEM | Non-Bool (`701`) | Bool (`302`) BoolF1 | 2-đoạn (`618`) BoolF1 | Từ chối | SentRec | Ret% | Vòng | LLM tok | Thời gian |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `transfer_raw` *(mốc Raw)* | 33.83% | 18.84% | 38.01% | 23.03% | 48.40% | 13.91% | 24.75% | 28.81% | 100.0% | 100.0% | 0.00 | 1,450 | 2.01s |
| **`orig_en_llama`** *(Bản 1 giữ nguyên)* | 36.14% | 21.34% | 48.00% | 33.20% | 51.70% | 39.40% | 41.23% | 17.55% | 84.96% | 16.10% | 2.66 | 2,284 | 9.63s |
| **`orig_en_qwen`** *(Bản 1 + Qwen, EN)* | 36.35% | 18.74% | 44.43% | 26.82% | 51.06% | 29.03% | 35.27% | 9.67% | 82.98% | 14.08% | 2.40 | 1,352 | 9.52s |
| **`orig_vi_llama`** *(Bản 1 + VI, Llama)* | 47.99% | 34.30% | 47.99% | 34.30% | 51.83% | 39.07% | 41.63% | 1.79% | 82.02% | 14.00% | 1.53 | 2,072 | 10.16s |
| **`orig_vi_qwen`** *(Bản 1 + Qwen + VI)* | **58.78%** | **43.27%** | **58.88%** | **43.37%** | **55.86%** | **65.89%** | **57.01%** | 8.77% | 83.12% | 14.12% | 2.15 | 1,543 | **7.40s** |
| *Đối chiếu: `transfer` (`Bản 1 + stop`)* | 36.14% | 21.34% | 48.00% | 33.20% | 51.70% | 39.40% | 41.23% | 17.55% | 84.96% | 16.10% | 1.59 | 1,460 | 6.08s |

- **Xác thực GPU `stall = none` vs `stall = stop`:** `transfer − orig_en_llama` đạt **`+0.00` F1 / `+0.00` EM (`0/0` câu khác biệt) / `+0.00` BoolF1**, còn `stop` giảm **`−40.2%` vòng** (`2.66 → 1.59`), **`−36.1%` token** (`2,284 → 1,460`) và **`−36.9%` thời gian** (`9.63s → 6.08s`).
- **Hiệu ứng cộng hưởng siêu cộng (*Super-Additive Synergy*):**
  - Chỉ đổi sang Qwen giữ prompt EN (`orig_en_qwen − orig_en_llama`): F1 `+0.21 pp` `[−1.99, +2.41]`, nhưng **EM tụt `−2.59 pp`** (`p = 0.042`) và **BoolF1 tụt `−3.57 pp`** `[−6.41, −0.64]` (Boolean rớt `39.40% → 29.03%`).
  - Chỉ đổi prompt VI giữ Mistral/Llama (`orig_vi_llama − orig_en_llama`): Ans F1 tăng `+11.85 pp` nhờ xuất đúng `đúng`/`không`, nhưng **BoolF1 đi ngang `−0.01 pp`** (`48.00% → 47.99%`) và Non-Boolean `+0.13 pp` (do Mistral dừng quá sớm `883/1,003` câu, kéo `SentRec` xuống `82.02%`, và Llama chỉ từ chối `1.79%`).
  - Kết hợp cả hai (`orig_vi_qwen − orig_en_llama`): **Ans F1 `+22.64 pp`** `[+19.41, +25.84]`, **Ans EM `+21.93 pp`** (`p = 2.41e-35`), **BoolF1 `+10.88 pp`** `[+7.97, +13.88]` — tạo hiệu ứng tương tác thuần **`+14.46 pp` BoolF1** so với tổng tuyến tính (`−3.58 pp`), đồng thời nhanh hơn `−23.2%` và rẻ hơn `−32.4%` token.

### 5.2. Các biến thể của Bản 2 (`origin/main` `stop + titles + cited_reader`) trên `test1003`

| Nhánh (`test1003`, `n = 1,003`) | Ans F1 | Ans EM | BoolF1 | BoolEM | Non-Bool (`701`) | Bool (`302`) BoolF1 | 1-đoạn (`385`) BoolF1 | 2-đoạn (`618`) BoolF1 | Từ chối | SentRec | Ret% | LLM tok | Thời gian |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `titles_orig_reader` *(+ stop + titles, EN)* | 38.95% | 24.93% | 51.61% | 37.59% | 55.73% | 42.05% | 63.53% | 44.18% | 15.55% | 87.14% | 16.49% | **1,387** | **5.17s** |
| **`cited_reader_vi_llama`** *(+ cited VI)* | **52.55%** | **37.79%** | **52.75%** | **37.99%** | **56.32%** | **44.47%** | 59.24% | **48.71%** | **5.78%** | 87.14% | 16.49% | 1,880 | 16.49s |
| **`orig_reader_vi_qwen`** *(nén Bản 2 + Qwen VI)* | **62.54%** | **47.06%** | **62.54%** | **47.06%** | **60.09%** | 68.21% | **68.36%** | 58.91% | 8.87% | 87.14% | 16.49% | 1,517 | **5.16s** |
| *Tham chiếu: `qwen_vi_v2_r3`* | 60.95% | 46.26% | 61.05% | 46.36% | 57.40% | **69.54%** | 62.95% | **59.87%** | 7.98% | **89.18%** | **15.97%** | **1,220** | **4.56s** |
| *Tham chiếu: `transfer_oracle`* | 46.94% | 30.71% | 63.20% | 46.96% | 67.17% | 53.97% | — | — | 9.57% | 100.0% | 19.33% | 337 | 0.86s |

- **Độ ổn định của `cited_reader_vi_llama` trên 1,003 câu:** `977/1,003` (`97.4%`) `parsed`, `invalid_answer_line = 1.60%` *(thấp hơn mức `1.90%` của MuSiQue Dev)*, `truncated = 1.00%`, `unknown_citations = 2.39%`, `non_bool_english_answer_rate = 1.06%`.
- **Phân hóa 1-đoạn vs. 2-đoạn của `cited_reader_vi_llama − titles_orig_reader`:**
  - **2-đoạn đa chặng (`n = 618`):** **BoolF1 `+4.53 pp`** `[+0.37, +8.62]` (`44.18% → 48.71%`, từ chối `22.98% → 6.47%`).
  - **Ngữ cảnh dài (`n = 494`):** **BoolF1 `+5.15 pp`** `[+0.78, +9.48]` (`46.29% → 51.44%`).
  - **1-đoạn (`n = 385`):** **F1 `−3.78 pp` / BoolF1 `−4.29 pp`** `[−7.49, −1.17]` do luật ép cụm đáp án ngắn cắt gọn các câu trích xuất span dài kiểu ViQuAD (vd. `februarius trong tiếng Latin → februarius`).
- **Lý do `orig_reader_vi_qwen` lập đỉnh `62.54% F1` (vượt `qwen_vi_v2_r3` `+1.58 pp` tổng thể, `+2.69 pp` `[+0.01, +5.46]` Non-Boolean, `+5.41 pp` `[+2.39, +8.64]` 1-đoạn):** `qwen_vi_v2_r3` để `context.include_titles = false`, trong khi bộ nén Bản 2 truyền cả **`Title: sentence`** vào ngữ cảnh Reader (`context.include_titles = true`), giúp Qwen định danh thực thể chính xác hơn hẳn và đạt **`+2.13 pp` `[−0.49, +4.83]`** so với `qwen_vi_v2_r3 Raw` (`60.40%`).

### 5.3. Bảng đối chiếu trực tiếp Bản 2 vs. Bản 1 trên cả MuSiQue-Ans (EN) & VIMQA (VI)

#### A. Bảng ghép cặp chính xác Bản 2 vs. Bản 1 trên `VIMQA test1003` (`n = 1,003`, 10,000 bootstrap reps)

| Phép đối chiếu ngang hàng (`Bản 2 − Bản 1`) | Δ Ans F1 `[95% CI]` | Δ BoolF1 `[95% CI]` | Δ Ans EM *(Thắng/Thua, `p`)* | Phân tầng nổi bật (BoolF1) | Δ Chi phí (`Tok` / `Giây`) |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **1. Cùng EN gốc, cùng `Mistral/Llama`:**<br>`titles_orig_reader − orig_en_llama` | **`+2.81 pp`** `[+0.91, +4.72]` | **`+3.61 pp`** `[+1.05, +6.14]` | **`+3.59 pp`** *(76/40, `p = 0.0011`)* | Non-Bool `+4.02` · 1-đoạn `+4.67` · Dài `+4.43` | **`−39.3%` / `−46.3%`** |
| **2. Tổng Bản 2 (VI cited) vs. Bản 1 (EN gốc):**<br>`cited_reader_vi_llama − orig_en_llama` | **`+16.42 pp`** `[+13.43, +19.49]` | **`+4.75 pp`** `[+1.55, +7.94]` | **`+16.45 pp`** *(223/58, `p = 5.6e-24`)* | Non-Bool `+4.62` · 2-đoạn **`+7.48`** · Dài **`+9.58`** | **`−17.7%`** / `+71.2%` |
| **3. Cùng prompt VI, cùng `Mistral/Llama`:**<br>`cited_reader_vi_llama − orig_vi_llama` *(cô lập kiến trúc Bản 2)* | **`+4.57 pp`** `[+1.56, +7.53]` | **`+4.77 pp`** `[+1.77, +7.73]` | **`+3.49 pp`** *(142/107, `p = 0.031`)* | Non-Bool **`+4.50`** · **2-đoạn `+7.08`** `[+2.89, +11.19]` · `SentRec +5.12` | **`−9.3%`** / `+62.3%` |
| **4. Cùng Reader `Qwen3-4B` + prompt VI:**<br>`orig_reader_vi_qwen − orig_vi_qwen` *(cô lập bộ nén Bản 2)* | **`+3.76 pp`** `[+1.11, +6.41]` | **`+3.66 pp`** `[+1.01, +6.30]` | **`+3.79 pp`** *(119/81, `p = 0.0087`)* | Non-Bool **`+4.24`** · **1-đoạn `+6.47`** `[+3.18, +9.85]` · `SentRec +4.02` | **`−1.7%` / `−30.3%`** |
| **5. Bản 1 + Qwen (EN) → Bộ nén Bản 2 + Qwen (VI):**<br>`orig_reader_vi_qwen − orig_en_qwen` | **`+26.19 pp`** `[+23.10, +29.29]` | **`+18.11 pp`** `[+15.12, +21.05]` | **`+28.32 pp`** *(329/45, `p = 1.9e-54`)* | Toàn diện trên mọi tầng | `+12.2%` / **`−45.8%`** |

#### B. Tính nhất quán của từng bước cải tiến qua 2 bộ dữ liệu (MuSiQue-Ans ↔ VIMQA)

| Bước cải tiến từ Bản 1 → Bản 2 | MuSiQue-Ans Dev (`n = 2,417`, EN) | VIMQA Test (`n = 1,003`, VI) | Nhận định tổng quát hóa |
| :--- | :--- | :--- | :--- |
| **`+ stop`** | F1 `+0.00` · Vòng `−42.0%` · Tok `−37.1%` · Giây `−39.4%` | F1 `+0.00` *(0/1,003 khác)* · Vòng `−40.2%` · Tok `−36.1%` · Giây `−36.9%` | **Bất biến 100%** qua ngôn ngữ |
| **`+ paragraph titles`** | EM `+2.03` · F1 `+2.42` (`17.80 → 20.22%`) | EM **`+3.59`** · F1 **`+2.81`** · BoolF1 **`+3.61`** · Giây `−15.0%` | **Carry-over xuất sắc** (cả trên Llama lẫn Qwen) |
| **`+ revised_cited_facts`** | EM `+1.82` · F1 **`+4.39`** (`20.22 → 24.61%`) · Đọc `1.0 → 11.0s` | Prompt EN: gãy định dạng/dịch ở `pilot60`.<br>Prompt VI (`Llama`): **2-đoạn `+4.53` BoolF1**, **ngữ cảnh dài `+5.15`**, Đọc `0.82 → 12.15s` | **Carry-over rõ ở câu đa chặng** khi bản địa hóa prompt Reader |
| **Tổng Bản 2 vs. Bản 1** | EM `+3.85` · F1 `+6.81` · Vòng `−44.8%` · Tok `−23.4%` · Giây `+26.7%` | Llama (`cited VI` vs `orig EN`): EM `+16.45` · F1 `+16.42` · BoolF1 `+4.75` · Vòng `−46.1%` · Tok `−17.7%` · Giây `+71.2%`<br>Cùng VI (`cited VI` vs `orig VI`): EM **`+3.49`** · F1 **`+4.57`** · BoolF1 **`+4.77`** · Tok `−9.3%` | **Bản 2 vượt Bản 1 có ý nghĩa thống kê** ở cả 2 dataset & cả khi cố định ngôn ngữ prompt |

---

## 6. Đánh đổi Chi phí & Độ trễ trên `VIMQA test1003`

- **Nhóm nén + đọc gọn (`answer_only`, cap 64):**
  - `titles_orig_reader` (`1,387` tok, `5.17s`) và `orig_reader_vi_qwen` (`1,517` tok, `5.16s`) đều **cắt gần một nửa thời gian** so với Bản 1 `orig_en_llama` (`9.63s`, `−46.3%`) và cắt `−33.6%` đến `−39.3%` tổng token — mang lại tỷ lệ chất lượng/chi phí tốt nhất.
- **Nhóm `cited_reader` (`max_new_tokens = 384`):**
  - Nhờ `stop` cắt giảm mạnh số vòng nén (`2.66 → 1.43`), ngay cả khi `cited_reader_vi_llama` sinh trung bình `159.8` output token/câu, **tổng LLM token (`1,880`) vẫn rẻ hơn Bản 1 (`2,284`, `−17.7%`) và rẻ hơn `orig_vi_llama` (`2,072`, `−9.3%`)**.
  - Tuy nhiên, thời gian tạo chuỗi sinh dài đẩy `reader_seconds` lên `12.15s` (tổng `16.49s`/câu, gấp `3.2×` so với `titles_orig_reader` và `+71.2%` so với Bản 1).

---

## 7. Khuyến nghị cấu hình cho Báo cáo & Triển khai

1. **Khẳng định chính về khả năng tổng quát hóa của `origin/main`:** Cải tiến chốt cuối trên `origin/main` (**`stop + paragraph titles + revised_cited_facts`**) **KHÔNG bị overfit vào MuSiQue-Ans**. Trên `VIMQA test1003` (`n = 1,003`), phần nén `stop + titles` tự carry-over zero-shot với mức thắng có ý nghĩa thống kê toàn diện, còn `cited_reader` cần bản địa hóa prompt Reader sang tiếng Việt để phát huy đúng lợi thế suy luận đa chặng (`+4.53` đến `+7.08 pp` ở nhóm 2-đoạn).
2. **Lựa chọn hệ thống theo mục tiêu:**
   - **Cầu nối so sánh trực tiếp 100% cùng backbone `Mistral-7B / Llama-3-8B`:** `orig_en_llama` (`36.14% F1 / 48.00% BoolF1`) → `titles_orig_reader` (`38.95% / 51.61%`, rẻ & nhanh nhất) → `cited_reader_vi_llama` (`52.55% / 52.75%`, tốt nhất trên Llama, đặc biệt ở 2-đoạn).
   - **Hệ thống tiếng Việt thực chiến mạnh nhất (chất lượng cao nhất + nhanh):** **`orig_reader_vi_qwen`** (`62.54% F1 / 47.06% EM`, `5.16s`/câu, giữ `16.49%` ngữ cảnh) — gợi ý trực tiếp rằng nếu bật thêm `context.include_titles = true` cho `qwen_vi_v2_r3`, có thể đạt đồng thời cả độ chính xác `≥ 62.5%` lẫn chi phí siêu thấp (`~1,220` tok, `~4.5s`).
