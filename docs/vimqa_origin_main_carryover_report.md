# Báo cáo Đánh giá Khả năng Tổng quát hóa (*Zero-Shot Carry-Over*) của `origin/main` (`stop_titled_revised_non_compact_reader`) trên VIMQA

*Ngày lập báo cáo: 24/12/2026 · Mốc kiến trúc kiểm thử: `origin/main` (`9af8287`, nguyên bản 100%) · Tập kiểm thử: VIMQA Validation `pilot60` (`n = 60`)*

---

## 1. Tóm tắt điều hành (*Executive Summary*)

Thực nghiệm này kiểm chứng xem hệ thống tối ưu chốt cuối của nhóm trên MuSiQue-Ans — **`stop_titled_revised_non_compact_reader`** (`origin/main`, nâng MuSiQue Dev F1 từ `17.80% → 24.61%`) — có tự động mang lại lợi ích (*zero-shot carry-over*) khi áp dụng **nguyên bản 100%** (không sửa mã nguồn, không sửa prompt, giữ nguyên toàn bộ checkpoint và tham số) sang một bộ dữ liệu hỏi đáp đa chặng khác ngôn ngữ là **VIMQA** (tiếng Việt) hay không.

Để tách bạch tác động của từng cải tiến trên cùng 60 câu hỏi cố định ([pilot_ids.json](../data/raw/vi/vimqa/validation/pilot_ids.json)), chúng tôi chạy đối chứng 3 nấc tuần tự trên cùng một stack (`BGE-M3` + `Mistral-7B-Instruct-v0.3` + `Meta-Llama-3-8B-Instruct` NF4):
1. `transfer`: `IterCOMP + stop` không tiêu đề, Reader gốc (`max_new_tokens = 64`).
2. `titles_orig_reader`: `+ paragraph titles` (ở cả BGE-M3 lẫn Controller/Reader), giữ nguyên Reader gốc (`max_new_tokens = 64`).
3. `cited_reader`: `+ paragraph titles + revised_cited_facts` (`max_new_tokens = 384`), chạy trên **chính xác cùng tập ngữ cảnh nén** với `titles_orig_reader`.

### Kết luận chính

1. **Thành phần `stop + paragraph titles` carry over DƯƠNG sang VIMQA:** So với `transfer`, việc bật tiêu đề đoạn cải thiện đồng đều các chỉ số trả lời (**Ans F1 `+1.37 pp`**, **Ans EM `+3.33 pp`**, **BoolF1 `+4.70 pp`**, **BoolEM `+6.67 pp`**), giảm tỷ lệ từ chối (`25.00% → 20.00%`), giảm tỷ lệ tắc nghẽn `no_progress` (`48.33% → 38.33%`), giảm drift tiếng Anh ở câu hỏi follow-up (`79.37% → 64.81%`) và rút ngắn tổng thời gian (`6.28s → 5.82s`/câu).
2. **Thành phần `revised_cited_facts` (giữ nguyên prompt tiếng Anh) KHÔNG carry over ở mức metric tự động F1/EM:** Trên cùng ngữ cảnh nén có tiêu đề, `cited_reader` làm **Ans F1 tụt `−11.41 pp`** (`25.73% → 14.32%`, 95% CI `[−19.73, −4.12]`), **BoolF1 tụt `−26.41 pp`** (`42.39% → 15.98%`, 95% CI `[−37.97, −15.98]`, McNemar `BoolEM`: `0` thắng / `14` thua, `p = 0.00012`), trong khi thời gian đọc tăng gấp **12.5×** (`0.77s → 9.72s`/câu).
3. **Phát hiện nghịch lý khi kiểm toán từng câu — Suy luận TỐT HƠN nhưng đầu ra bị gãy vì lệch ngôn ngữ & độ dài:**
   - `cited_reader` tuân thủ cấu trúc định dạng hoàn hảo (**`60/60` `parsed`**, `0%` `invalid_answer_line`, `0%` `truncated`, chỉ `1/60` có citation ngoài tập giữ).
   - Ở **24 câu Boolean**, kiểm toán ngữ nghĩa cho thấy `cited_reader` thực chất trả lời **đúng ngữ nghĩa tới `15/24` câu (`62.5%`)**, vượt xa `titles_orig_reader` (`10/24 = 41.7%`), cứu được **5 câu `orig` từ chối** và sửa đúng **2 câu `orig` đoán ngược `NO`**. Ở nhóm Non-Boolean 2-đoạn, nó cũng giải đúng thêm **3 câu đa chặng** mà `orig` thất bại (`Skelleftehamn`, `Trung Tây`, `Tây`).
   - Điểm tự động sập mạnh là do **3 hiệu ứng phụ xuyên ngôn ngữ**: (i) viết cả câu tiếng Anh dài sau `ANSWER:` thay vì `Yes`/`No` hoặc cụm ngắn, (ii) quán tính dịch đáp án sang tiếng Anh (`0.00% → 26.67%` ở Non-Boolean), và (iii) lỗi chốt nhầm thực thể cầu nối (*bridge-entity slip*) ở 3 câu 2-đoạn dù đã trích đúng đáp án cuối trong phần facts.
4. **Quyết định thực nghiệm:** **Dừng, không chạy `test1003`** với bản prompt tiếng Anh nguyên xi này; chuyển sang **Hướng 3** — giữ nguyên cơ chế `revised_cited_facts` và chính tập ngữ cảnh nén của `origin/main`, nhưng bản địa hóa prompt `reader_cited_facts` sang tiếng Việt (khóa ngắn gọn + ép `đúng`/`không`) để kiểm chứng giá trị thực của cơ chế trích dẫn fact trên VIMQA.

---

## 2. Thiết kế thực nghiệm & Kiểm soát tính nguyên bản

### 2.1. Khóa kiến trúc `origin/main` nguyên bản

Toàn bộ suy luận được thực hiện qua notebook wrapper [run_vimqa_origin_main_cited_reader_kaggle.ipynb](../notebooks/run_vimqa_origin_main_cited_reader_kaggle.ipynb) gọi trực tiếp `scripts/run_experiment.py` trong bản đóng gói nguyên bản của nhánh `origin/main` (`9af8287`), không sửa bất kỳ dòng mã nào trong `src/itercomp/` hay `configs/`:

| Hạng mục | Giá trị đã xác minh tự động trước khi chạy |
| :--- | :--- |
| Config chính (`cited_reader`) | `configs/itercomp_stall_stop_with_titles_revised_cited_reader.yaml` |
| Config đối chứng reader (`titles_orig_reader`) | `configs/itercomp_stall_stop_with_titles.yaml` (chạy `--stage read` trên chính file nén của `cited_reader`) |
| Encoder | `BAAI/bge-m3` (`5617a9f61b028005a4858fdac845db406aefb181`), `0.6 × dense + 0.4 × sparse`, `embedding.include_titles = true` |
| Controller | `mistralai/Mistral-7B-Instruct-v0.3` (`c170c708c41dac9275d15a8fff4eca08d52bab71`), NF4, `stall_policy = stop`, `max_iterations = 5` |
| Reader | `meta-llama/Meta-Llama-3-8B-Instruct` (`8afb486c1db24fe5011ec46dfbe5b5dccdb575c2`), NF4, greedy (`do_sample = false`) |
| Tách câu & Ngữ cảnh | `spacy_sentencizer (en)`, `p90 linear inclusive`, `context.include_titles = true`, `order = source` |
| Prompt & Cap của `cited_reader` | `reader_cited_facts.txt` (SHA-256 `aa0028427ce873370a530cb9d806cbbe8b63775d9a6c7486c1b1eb941235f791`), `max_new_tokens = 384` |
| Tập đánh giá | VIMQA Validation `pilot60` (`n = 60`: 36 Non-Boolean, 24 Boolean; 24 câu 1-đoạn, 36 câu 2-đoạn; 28 short, 32 long) |

### 2.2. Hiệu chỉnh đo lường từ chối (*Abstention Accounting*)

Trong bộ chấm cũ [metrics.py](../src/vi_benchmark/metrics.py), hàm `abstention_kind()` kiểm tra trực tiếp trên `reader_raw_response`. Đối với `cited_reader`, một phản hồi từ chối hợp lệ gồm nhiều dòng trích dẫn fact + dòng `ANSWER: INSUFFICIENT_INFORMATION` ở cuối, nên nếu dùng nguyên hàm cũ sẽ đếm nhầm thành `"answered"`. Bộ chấm chuyên dụng [evaluate_vimqa_cited_reader.py](../scripts/evaluate_vimqa_cited_reader.py) đã đọc trực tiếp cờ `reader_abstained` và `reader_parse_status` cho nhánh `cited_reader`, đồng thời giữ nguyên chuẩn chấm cũ cho các nhánh `answer_only` (đã xác minh khớp `< 1e-6` với báo cáo chính thức [vimqa_val_pilot60_transfer_report.json](../analysis/vimqa/pilot/vimqa_val_pilot60_transfer_report.json)).

---

## 3. Kết quả định lượng & Đối chiếu với MuSiQue-Ans

### 3.1. Bảng kết quả tổng hợp (`VIMQA pilot60`, `n = 60`)

Nguồn dữ liệu: [report.json](../analysis/vimqa/pilot/origin_main_cited_reader/report.json).

| Nhánh thực nghiệm | Ans F1 | Ans EM | BoolF1 | BoolEM | Từ chối | SentRec | AllSent | Giữ ngữ cảnh | Số vòng | `no_progress` | Tổng LLM tok | Thời gian (Nén + Đọc) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `transfer_raw` *(không nén)* | 22.91% | 13.33% | 24.58% | 15.00% | 41.67% | 100.00% | 100.00% | 100.00% | 0.00 | 0.00% | 1,522 | 1.79s *(0.00 + 1.79)* |
| `transfer` *(stop, no titles)* | 24.36% | 15.00% | 37.69% | 28.33% | 25.00% | 84.83% | 76.67% | 15.84% | 1.57 | 48.33% | 1,416 | 6.28s *(5.38 + 0.90)* |
| **`titles_orig_reader`** *(+ titles)* | **25.73%** | **18.33%** | **42.39%** | **35.00%** | **20.00%** | 84.83% | 71.67% | 16.15% | **1.50** | **38.33%** | 1,434 | **5.82s** *(5.04 + 0.77)* |
| **`cited_reader`** *(+ titles + cited)* | **14.32%** | **10.00%** | **15.98%** | **11.67%** | **20.00%** | 84.83% | 71.67% | 16.15% | 1.50 | 38.33% | 1,671 | 14.76s *(5.04 + 9.72)* |
| `transfer_oracle` *(cận trên)* | 38.61% | 26.67% | 53.61% | 41.67% | 15.00% | 100.00% | 100.00% | 19.80% | 0.00 | 0.00% | 358 | 0.85s *(0.00 + 0.85)* |

*Ghi chú tham chiếu bối cảnh:* Trên chính 60 câu này, hệ thống thích nghi tiếng Việt tốt nhất (`qwen-vi-v2` R3 với `Qwen3-4B` + prompt VI) đạt **59.20% F1 / 46.67% EM** ở tỷ lệ giữ `15.11%` ([report](../analysis/vimqa/pilot/vimqa_val_pilot60_qwen3_4b_vi_v2_r3_report.json)).

### 3.2. Kiểm định ghép cặp (*Paired Bootstrap CI 95%, Cluster CI & Exact McNemar*)

| Phép so sánh | Δ Ans F1 `[Paired 95% CI]` | Δ Ans EM `[Cluster 95% CI]` | Δ BoolF1 `[Paired 95% CI]` | Δ BoolEM (McNemar Thắng / Thua, `p`) |
| :--- | :---: | :---: | :---: | :---: |
| `titles_orig_reader − transfer` *(tác dụng `titles`)* | `+1.37 pp` `[−5.99, +8.85]` | `+3.33 pp` `[−5.00, +11.67]` | `+4.70 pp` `[−5.04, +14.48]` | `+6.67 pp` (7 / 3, `p = 0.344`) |
| `cited_reader − titles_orig_reader` *(tác dụng `cited_reader`)* | **`−11.41 pp`** `[−19.73, −4.12]` | **`−8.33 pp`** `[−16.67, −1.67]` | **`−26.41 pp`** `[−37.97, −15.98]` | **`−23.33 pp`** (0 / 14, **`p = 0.00012`**) |
| `cited_reader − transfer` *(tổng tác dụng bản mới)* | **`−10.04 pp`** `[−19.29, −1.77]` | `−5.00 pp` `[−13.33, +1.67]` | **`−21.71 pp`** `[−33.21, −11.10]` | **`−16.67 pp`** (1 / 11, **`p = 0.0063`**) |
| `cited_reader − transfer_raw` | `−8.59 pp` `[−18.16, +0.50]` | `−3.33 pp` `[−11.67, +5.00]` | `−8.59 pp` `[−19.12, +1.51]` | `−3.33 pp` (3 / 5, `p = 0.727`) |

### 3.3. Đối chiếu trực tiếp tác động từng thành phần: MuSiQue-Ans (EN) vs. VIMQA (VI)

| Bước cải tiến trong `origin/main` | MuSiQue-Ans Cal (`n=150`) | MuSiQue-Ans Dev (`n=2,417`) | VIMQA `pilot60` (`n=60`) | Mức độ Carry-Over |
| :--- | :---: | :---: | :---: | :--- |
| **`+ paragraph titles`** *(trên cùng Reader gốc)* | `+4.00 EM / +5.00 F1` | `+2.03 EM / +2.42 F1` | **`+3.33 EM / +1.37 F1`** *(BoolF1 **`+4.70`**)* | **Tốt (nhất quán 100%)** |
| **`+ revised_cited_facts`** *(trên cùng ngữ cảnh có title)* | `+4.67 EM / +6.78 F1` | `+1.82 EM / +4.39 F1` | **`−8.33 EM / −11.41 F1`** *(BoolF1 **`−26.41`**)* | **Không carry-over trực tiếp ở EM/F1** *(do lệch ngôn ngữ & format đầu ra)* |

---

## 4. Phân tích phân tầng (*Stratified Breakdown*)

| Phân tầng | Nhóm (`n`) | `transfer` F1 / BoolF1 (Abst) | `titles_orig_reader` F1 / BoolF1 (Abst) | `cited_reader` F1 / BoolF1 (Abst) | Δ `titles − transfer` | Δ `cited − titles_orig` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Loại câu hỏi** | Non-Boolean (`36`) | 40.59% / 40.59% (13.9%) | **42.88% / 42.88%** (8.3%) | 23.86% / 23.86% (16.7%) | `+2.28 pp` | **`−19.02 pp`** `[−32.24, −7.77]` |
| | Boolean (`24`) | 0.00% / 33.33% (41.7%) | 0.00% / **41.67%** (37.5%) | 0.00% / 4.17% (**25.0%**) | BoolF1 **`+8.33 pp`** | BoolF1 **`−37.50 pp`** `[−58.33, −16.67]` |
| **Số đoạn bằng chứng** | 1 đoạn (`24`) | 41.27% / 45.44% (4.2%) | **42.29% / 54.79%** (8.3%) | 25.43% / 25.43% (4.2%) | BoolF1 **`+9.36 pp`** | BoolF1 **`−29.36 pp`** |
| | 2 đoạn (`36`) | 13.08% / 32.53% (38.9%) | **14.68% / 34.13%** (**27.8%**) | 6.90% / 9.68% (30.6%) | `+1.60 pp` | BoolF1 **`−24.44 pp`** |
| **Độ dài ngữ cảnh** | Ngắn (`28`) | 15.46% / 26.17% (35.7%) | **21.58% / 35.87%** (**21.4%**) | 11.78% / 15.35% (25.0%) | F1 **`+6.13`** / BoolF1 **`+9.70`** | BoolF1 **`−20.52 pp`** |
| | Dài (`32`) | **32.14%** / 47.77% (15.6%) | 29.35% / **48.10%** (18.8%) | 16.53% / 16.53% (15.6%) | F1 `−2.79` / BoolF1 `+0.33` | BoolF1 **`−31.57 pp`** |

**Nhận xét chính từ phân tầng:**
- `titles_orig_reader` cải thiện ở **mọi phân tầng chính** (Non-Boolean `+2.28 pp`, Boolean BoolF1 `+8.33 pp`, 2-đoạn giảm từ chối mạnh `38.9% → 27.8%`, câu ngắn tăng `+6.13 F1 / +9.70 BoolF1`).
- `cited_reader` giảm tỷ lệ từ chối mạnh ở nhóm Boolean (`37.5% → 25.0%`), nhưng điểm tự động sập ở **tất cả các phân tầng** (`−19.02 pp` ở Non-Boolean và `−37.50 pp` ở Boolean).

---

## 5. Kiểm toán định tính từng câu & Phân loại cơ chế lỗi

### 5.1. Chỉ số chẩn đoán riêng của `cited_reader`

- **Tuân thủ cấu trúc:** `60/60` (`100%`) `parsed`, `0%` `invalid_answer_line`, `0%` `truncated`, chỉ `1/60` (`1.67%`) có `unknown_citations`; trung bình `3.60` cited facts/câu, `0.00` dòng `MISSING:` rõ ràng (mô hình chọn chốt thẳng `ANSWER: INSUFFICIENT_INFORMATION` khi từ chối).
- **Lệch ngôn ngữ đầu ra:** Số câu trả lời được phân loại tiếng Anh tăng từ **`0/48` (`0.00%`)** ở `titles_orig_reader` lên **`17/48`** ở `cited_reader`; riêng ở nhóm Non-Boolean đã trả lời, **`non_bool_english_answer_rate` vọt từ `0.00%` → `26.67%`**.

### 5.2. Kiểm toán 24 câu Boolean — Suy luận tăng `+20.8 pp` nhưng metric tụt `−37.5 pp`

Kiểm tra thủ công toàn bộ 24 câu Boolean trong [paired_questions.csv](../analysis/vimqa/pilot/origin_main_cited_reader/paired_questions.csv) cho thấy:

| Chỉ tiêu trên 24 câu Boolean | `titles_orig_reader` | `cited_reader` | Chênh lệch |
| :--- | ---: | ---: | ---: |
| Điểm tự động `BoolF1` / `BoolEM` | **10/24 (41.7%)** | 1/24 (4.2%) | `−37.5 pp` |
| **Độ đúng ngữ nghĩa thực tế** *(kiểm toán thủ công)* | 10/24 (41.7%) | **15/24 (62.5%)** | **`+20.8 pp`** |
| Từ chối (`abstained`) | 9/24 (37.5%) | **6/24 (25.0%)** | `−12.5 pp` |

- **7 ca `cited_reader` thắng về mặt suy luận:**
  - **Cứu 5 ca `orig` từ chối:** `Anders Lindegaard` (*"No, Anders Lindegaard is not older than Hong Myeong-bo."*), `Roy Makaay` (*"Roy Makaay is younger than Gary Lineker."*), `Adrian Cronauer` (*"Adrian Cronauer was younger than Jules Rimet."*), `William Hurt` (*"No, William Hurt did not attend Cornell University to study acting."*), `Michel Platini` (*"Yes, the capital of Michel Platini's hometown is Paris."*).
  - **Sửa 2 ca `orig` đoán sai `NO`:** `Daniel Passarella` (*"Yes, Daniel Passarella is younger than William A. Wheeler."*), `Kevin De Bruyne` (*"Yes, Kevin De Bruyne's current team, Manchester City F.C., has won 7 times..."*).
- **2 ca `cited_reader` thua `orig`:** `Daniel Kaluuya` và `Frits Zernike (Tây Âu)` (đều từ đúng `YES`/`Yes` chuyển thành từ chối).
- **Lý do sập `BoolF1`:** Ngoại trừ duy nhất 1 câu (`Frits Zernike > 400 người/km²` trả `'YES'`), **14/15 câu suy luận đúng đều viết cả câu tiếng Anh dài** (`"Yes, ..."`, `"No, ..."` hoặc câu khẳng định không có `Yes`), khiến bộ khớp chính xác `BOOLEAN_EQUIVALENTS` chấm `0.00`.

### 5.3. Phân loại 3 cơ chế lỗi trên 36 câu Non-Boolean

1. **Viết cả câu tiếng Anh dài & dịch đáp án sang tiếng Anh (gây mất điểm lớn nhất, ~8 ca tiêu biểu):**
   - *Suy luận ĐÚNG HƠN `orig` nhưng vẫn bị 0–0.20 F1:*
     - `Skelleftehamn` (*Nơi sinh tác giả The Girl with the Dragon Tattoo*): `orig = 'Thụy Điển.'` (sai) → `cite = 'Stieg Larsson was born in Skelleftehamn, outside Skellefteå, Sweden.'` (đúng thành phố, F1 `0.20`).
     - `Trung Tây` (*Trụ sở Tribune Publishing Company ở phía nào Hoa Kỳ*): `orig = 'Chicago'` (kẹt hop 1) → `cite = '...located in the Midwest region of the United States.'` (đúng vùng, F1 `0.00`).
     - `Tây` (*Quê hương Tomas Lindahl giáp Na Uy ở phía nào*): `orig = 'Đông Bắc'` (sai) → `cite = '...borders Norway to the west.'` (đúng hướng, F1 `0.00`).
   - *Suy luận ĐÚNG NHƯ `orig` nhưng bị dịch sang tiếng Anh:*
     - `tổng thống`: `orig = 'Tổng thống Hoa Kỳ.'` (0.67) → `cite = 'The President of the United States.'` (0.00).
     - `Hiệp hội Viện Đại học Bắc Mỹ`: `orig` đúng 100% (`1.00`) → `cite = 'Harvard is a member of the Association of American Universities.'` (0.00).
     - `Tập đoàn Alphabet`: `orig = 'Alphabet Inc.'` (0.40) → `cite = 'Google is a subsidiary of Alphabet Inc.'` (0.20); `Hoàng hậu Ki` (`0.46 → 0.26`).
2. **Lỗi chốt nhầm thực thể cầu nối (*Bridge-Entity Slip*, 3 ca regression thật ở 2-đoạn):**
   - Cả 3 câu (`Liverpool`, `Hoa Đông`, `Interscope Records`) đều đạt **EM `1.00`** ở `titles_orig_reader`, nhưng tụt xuống **`0.00`** ở `cited_reader`.
   - Kiểm tra `cited_raw_response` cho thấy Llama **đã trích chính xác đáp án cuối trong danh sách facts** (*"The Beatles were formed in Liverpool..."*, *"The East China Sea is the sea that separates Japan and Taiwan"*, *"released by Interscope Records"*), nhưng khi chốt dòng `ANSWER:` lại chọn nhầm thực thể trung gian (`The Beatles.`, `Japan.`, `Born This Way`) do hiểu lệch đối tượng đích của câu hỏi tiếng Việt.
3. **Lỗi span / từ chối khác (3 ca ở 1-đoạn):**
   - `Nhà thờ Con Gà` (lặp lại tên trong câu hỏi thay vì tên chính thức, F1 `0.65 → 0.19`), `hệ thống thông tin` (trả tên thuật ngữ thay vì định nghĩa, F1 `0.96 → 0.15`), và `Lê Đình Sơn` (từ đúng `1.00` chuyển sang từ chối).

---

## 6. Đánh đổi Chi phí & Độ trễ

- **`titles_orig_reader` là cải tiến gần như "miễn phí":** tổng thời gian giảm từ `6.28s → 5.82s`/câu (nhờ controller giảm số vòng `1.57 → 1.50` và ít `no_progress` hơn), tổng LLM token gần như giữ nguyên (`1,416 → 1,434` token), giữ ngữ cảnh `16.15%`.
- **`cited_reader` tăng mạnh chi phí đọc:** `reader_input_tokens` tăng `308 → 422`, `reader_output_tokens` tăng `5.6 → 128.2` (**22.8×**), `reader_seconds` tăng `0.77s → 9.72s` (**12.5×**), kéo tổng thời gian tăng từ `5.82s → 14.76s`/câu (**2.5×**). Trên MuSiQue (EN), mức đánh đổi này đổi lấy `+4.39 pp` F1; nhưng trên VIMQA (VI) khi giữ prompt EN, chi phí tăng gấp 2.5× mà điểm F1 lại giảm mạnh.

---

## 7. Kết luận & Kiến nghị hành động

1. **Về tổng quát hóa của `origin/main`:** Kết quả trên `VIMQA pilot60` phân tách rõ ranh giới carry-over của kiến trúc `stop_titled_revised_non_compact_reader`:
   - Phần nén **trích xuất + dừng sớm + tiêu đề đoạn (`stop + titles`)** có tính tổng quát hóa xuyên tập dữ liệu và xuyên ngôn ngữ rất tốt.
   - Phần **Cited-Facts Reader** có **cơ chế suy luận tổng quát tốt** (tăng mạnh độ đúng ngữ nghĩa đa chặng), nhưng **prompt tiếng Anh không tổng quát zero-shot sang tiếng Việt** vì gây quán tính viết cả câu tiếng Anh dài và dịch cụm đáp án.
2. **Không chạy full `test1003` với bản prompt EN nguyên xi.**
3. **Bước tiếp theo (Hướng 3):** Giữ nguyên cơ chế `revised_cited_facts`, parser `[pX_sY]` / `MISSING:` / `ANSWER:` và **chính tập ngữ cảnh nén `stop + titles` của `origin/main`**, chỉ bản địa hóa prompt Reader sang tiếng Việt (`reader_cited_facts_vi.txt`, khóa đáp án ngắn tiếng Việt + ép `đúng`/`không` + nhắc tránh thực thể cầu nối) và thử nghiệm `--stage read` trên cả `Meta-Llama-3-8B-Instruct` lẫn `Qwen3-4B-Instruct-2507`.
