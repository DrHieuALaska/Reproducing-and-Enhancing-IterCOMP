# Tái hiện và cải tiến IterCOMP

Bài seminar tiếng Việt gồm **20 slide**, tính cả trang tiêu đề và tài liệu tham khảo. Các sơ đồ và biểu đồ đều được vẽ trong Beamer bằng TikZ và PGFPlots. Mã nguồn chứa ghi chú để người trình bày tra các số liệu bổ sung.

## Cấu trúc seminar

Đối chiếu với Mục II của `~/Downloads/LM-code_requirements.pdf`.

| Slide | Nội dung |
| --- | --- |
| 1 | Tiêu đề |
| 2 | 1. Giới thiệu và động lực |
| 3–4 | 2. Mô tả bài toán |
| 5 | 3. Các hướng tiếp cận/phương pháp liên quan |
| 6–8 | 4. Dữ liệu |
| 9–10 | 5. Mô hình/phương pháp dự kiến |
| 11–12 | 6. Kế hoạch thực nghiệm và đánh giá |
| 13–14 | 7. Kế hoạch phân tích kết quả |
| 15–19 | 8. Hướng phát triển |
| 20 | 9. Tài liệu tham khảo |

Theme Moloch lấy bố cục trình chiếu và thanh tiến độ từ Beamer. Cách trình bày sơ đồ cạnh giải thích và dùng tiêu đề theo phát hiện tham khảo các bài trình bày công khai. [The Moloch Beamer Theme, TUG 2024](https://raw.githubusercontent.com/samcarter/samcarter/main/ressouces/TUG2024_Moloch.pdf) · [Minimal Embeddable Dimension, ICML 2026](https://raw.githubusercontent.com/zihao-wang/med/main/presentation/icml2026_5min/icml2026_5min_beamer.pdf) · [Theme Moloch](https://ctan.org/pkg/moloch).

Tham chiếu về quy trình biên soạn slide khoa học. [Kassis và cs. (2026), Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065).

## Biên dịch

Chọn **XeLaTeX** nếu mở trên Overleaf. Trên máy có TeX Live cùng Beamer, theme Moloch, Fontspec, TeX Gyre, PGFPlots và Latexmk, chạy từ thư mục này:

```sh
latexmk -xelatex IterCOMP.tex
```

Điền tên nhóm, thành viên, MSSV và mã đề tài bằng `\author{...}` và `\ProjectCode` ở đầu `IterCOMP.tex`. Hai tài liệu nguồn để trống các mục này. Để tạo bản riêng cho người trình bày có trang ghi chú, đổi `hide notes` thành `show notes`. PDF nộp seminar nằm tại [output/pdf/IterCOMP_seminar.pdf](../output/pdf/IterCOMP_seminar.pdf).

## Nguồn số liệu

Các đường dẫn tương đối trong bảng bắt đầu từ thư mục gốc của repo. Mỗi dòng chỉ đến nhánh chứa artifact hoặc notebook tương ứng.

| Nhánh | Artifact |
| --- | --- |
| `main` và `reproduce_itercomp` (`8d9f441`) | `analysis/full_evaluation_audit/audit.json`, `analysis/full_evaluation_audit/per_sample.csv`, `analysis/revised_dev_audit.json`, `analysis/official_musique_score_check.json`. |
| `feature/stall-aware-itercomp` (`8fca366`) | `analysis/stall_stop_replay_dev.json`, `analysis/stall_explore_calibration.json`, `docs/stall_aware_itercomp_report.pdf`, `output/pdf/musique_dataset_eda.pdf`. |
| `feature/stall-ware-one-retry` (`976e561`) | `notebooks/run_stall_one_retry_kaggle.ipynb`, `notebooks/run_stall_one_retry_verified_kaggle.ipynb`. Báo cáo một lần retry nằm trên nhánh lọc, trong `output/pdf/itercomp_one_retry_parser_report.pdf`. |
| `feature/filtering_evience` (`ca5c9e9`) | `output/pdf/itercomp_followup_evidence_filtering_report.pdf` cho calibration. Export dev của top-2 lưu riêng bên dưới. |
| `feature/structured-context` (`8dc90b1`) | `analysis/structured_context_calibration.json`, `analysis/structured_context_dev.json`, `docs/structured_context_report.pdf`. |
| `feature/vietnamese-benchmarks` (`c8a42be`+) | `analysis/vimqa/test/vimqa_test1003_transfer_report.json`, `analysis/vimqa/test/vimqa_test1003_qwen3_4b_vi_prompt_report.json`, `analysis/vixstory/test/vixstory_test1700_transfer_v2_headers_report.json`, `analysis/cross_benchmark_primary_comparison.json`, `output/pdf/itercomp_cross_benchmark_comparison.pdf`. |

Đọc file trên nhánh khác trực tiếp bằng `git show origin/<tên-nhánh>:<đường-dẫn>`.

Các nguồn ngoài Git hiện lưu trên máy:

- `~/Downloads/Seminar_IterCOMP-2.pptx` và `~/Downloads/Giai_thich_slide.md` là slide và tài liệu giải thích gốc.
- `~/Downloads/eda/EDA_MuSiQue.pdf`, `~/Downloads/eda/musique_dataset_eda.pdf`, `~/Downloads/eda/VIMQA_EDA.pdf` và `~/Downloads/eda/VixSTORY_EDA.pdf` chứa số liệu khám phá dữ liệu.
- `~/Downloads/reproduced_itercomp/itercomp_runs_export_evaluation/` chứa trace nén và dự đoán IterCOMP trên dev.
- `~/Downloads/Baseline_reproduced_stall/evaluation_stop_oracle_raw.png` là ảnh bảng Raw và Oracle trên dev dùng prompt gốc. Thư mục `calibration_stop_baselines_raw_oracle/` ở cùng vị trí chứa export của calibration.
- `~/Downloads/Optimization/followup_top2/evaluation_followup_top2/` chứa `sweep_summary.csv`, `provenance.json` và `evaluation_followup_top2_full/predictions.jsonl` của top-2 trên dev. Slide 16 dùng kết quả chấm lại với `benchmark.py evaluate` và ghép ID với `analysis/full_evaluation_audit/per_sample.csv`. Bootstrap percentile theo câu hỏi gồm 10.000 lượt, seed 42. Hash của input và gold trong export khớp sau khi đối chiếu khác biệt LF/CRLF.

Hồ sơ lịch sử dự án được dùng để tìm các export. Bản trình bày dùng số liệu từ báo cáo và file kết quả. Raw/Oracle dev với prompt gốc được đối chiếu qua ảnh bảng. Kết quả top-2 cập nhật theo export dev, F1 17,88 so với 17,80 của stop và 2.479 so với 2.218 token LLM/câu.
