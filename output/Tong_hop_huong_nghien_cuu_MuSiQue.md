# Tổng hợp các hướng nghiên cứu trên MuSiQue

*Cập nhật 10/12/2026. Nguồn: tìm kiếm arXiv, ACL Anthology. Số liệu lấy từ phần tóm tắt và bảng trích trong kết quả tìm kiếm, chưa đối chiếu với toàn văn. Mỗi bài dùng retriever, reader và thước đo khác nhau, nên **không so trực tiếp số giữa các bài**.*

## 0. MuSiQue là gì

- [MuSiQue (Trivedi et al., TACL 2022)](https://arxiv.org/abs/2108.00573): khoảng 25K câu hỏi 2–4 bước, được ghép từ các câu hỏi một bước theo kiểu bước sau phụ thuộc vào đáp án bước trước. Bài được thiết kế để khó "đi tắt": mô hình một bước kém hơn khoảng 30 F1. Mức "suy luận rời rạc" (đúng đáp án mà không dùng đủ bằng chứng) thấp hơn hẳn HotpotQA và 2Wiki.
- Có hai phiên bản. **MuSiQue-Ans** chỉ gồm câu trả lời được. **MuSiQue-Full** thêm câu đối chứng không trả lời được (bỏ đoạn hỗ trợ), khiến điểm giảm thêm khoảng 13–14 F1.
- Trong hầu hết các bài gần đây, MuSiQue là bộ **khó nhất** trong ba bộ HotpotQA / 2Wiki / MuSiQue (ví dụ [PIKE-RAG](https://arxiv.org/pdf/2501.11551)).

## 1. Truy hồi lặp, đan xen với suy luận

Ý tưởng: mỗi bước suy luận sinh ra một truy vấn mới, truy hồi tiếp, rồi lặp lại cho tới khi đủ thông tin.

- [IRCoT](https://arxiv.org/abs/2212.10509) là bài nền: đan xen CoT với truy hồi, truy hồi tăng tới 21 điểm và QA tăng tới 15 điểm. Flan-T5-XL dùng IRCoT còn hơn GPT-3 truy hồi một lần.
- [Self-Ask](https://arxiv.org/abs/2210.03350) và [ReAct](https://arxiv.org/abs/2210.03629): LLM tự đặt câu hỏi phụ, truy hồi, trả lời, rồi quyết định có hỏi tiếp không.
- [Tree of Reviews](https://arxiv.org/pdf/2404.14464): mở rộng chuỗi thành cây, cho phép rẽ nhánh và loại nhánh nhiễu.
- [EfficientRAG](https://arxiv.org/pdf/2408.04259): giảm số lần gọi LLM trong vòng lặp bằng mô hình nhỏ.
- [ReSCORE](https://arxiv.org/pdf/2505.21250): huấn luyện retriever lặp không cần nhãn, đề xuất thước đo recall nhiều bước.
- [PRISM](https://arxiv.org/pdf/2510.14278): retriever kiểu agent, precision và recall đều cao hơn các baseline trên MuSiQue.
- [Beyond Static Retrieval](https://arxiv.org/pdf/2509.25530): áp IRCoT lên GraphRAG. Lợi ích nhỏ trên HotpotQA nhưng rõ trên 2Wiki và **MuSiQue**.

## 2. Phân rã câu hỏi và lập kế hoạch

- [Question Decomposition for RAG](https://arxiv.org/abs/2507.00355): tách thành câu hỏi con, truy hồi riêng từng câu, gộp lại rồi rerank. Không cần huấn luyện.
- [Beyond the Answer (ACL 2025)](https://preview.aclanthology.org/ingestion-acl-25/2025.acl-long.1142.pdf): planner dựng kế hoạch dạng đồ thị, executor thực thi từng bước.
- [arXiv 2508.09755](https://arxiv.org/pdf/2508.09755v1): phân rã ở phía câu hỏi, đồng thời sinh câu hỏi trả lời được ở phía tài liệu, rồi rerank.
- [GenDec](https://arxiv.org/pdf/2402.11166): sinh câu hỏi con bằng mô hình sinh, hướng tới độ bền.
- [SEARCH-R](https://arxiv.org/pdf/2604.24515): truy hồi theo thực thể cộng với "navigator" chuỗi suy luận. Bộ phân rã huấn luyện trên MuSiQue tổng quát hóa tốt.
- [arXiv 2602.04853 (Findings ACL 2026)](https://arxiv.org/pdf/2602.04853): với mô hình mạnh, lợi ích của phân rã **thu hẹp dần**. Tuy vậy, khi các cách prompt cho kết quả lệch nhau thì đó là tín hiệu tốt để phát hiện câu sai.
- [MoreHopQA](https://arxiv.org/abs/2406.13397): chỉ khoảng 34–39% câu được GPT-4 hoặc Llama3-70B trả lời đúng **mọi** câu hỏi con. Đúng đáp án cuối chưa chắc đã suy luận đúng.

## 3. Truy hồi có cấu trúc: đồ thị tri thức, đồ thị đoạn văn

- [HippoRAG (NeurIPS 2024)](https://arxiv.org/abs/2405.14831): LLM dựng đồ thị tri thức không schema, rồi chạy Personalized PageRank từ các khái niệm trong câu hỏi. Truy hồi đa bước **trong một lần**, ngang hoặc hơn IRCoT mà rẻ hơn 10–20 lần.
- [HippoRAG 2 (ICML 2025)](https://arxiv.org/abs/2502.14802): đưa cả đoạn văn vào đồ thị, cao hơn RAG thường khoảng 7 điểm ở nhóm tác vụ liên kết (MuSiQue, 2Wiki, HotpotQA). Code ở [OSU-NLP-Group/HippoRAG](https://github.com/osu-nlp-group/hipporag).
- [HopRAG](https://arxiv.org/pdf/2502.12442): đồ thị giữa các đoạn văn, cạnh là câu hỏi giả. Trong bảng của bài, RAPTOR (35,3 EM) hơn HippoRAG (32,6 EM) trên MuSiQue.
- [Hypergraph RAG đa độ mịn](https://arxiv.org/pdf/2508.11247): nhận xét rằng trên MuSiQue (chuỗi dài) cấu trúc đồ thị dễ **thiếu và sai**, nên lợi thế không ổn định.
- [Distill-SynthKG](https://arxiv.org/abs/2410.16597): chưng cất quy trình dựng KG xuống mô hình nhỏ, dựng KG trong một bước suy luận.

## 4. Retriever có giám sát, huấn luyện đầu cuối

- [Beam Retrieval (NAACL 2024)](https://arxiv.org/abs/2308.08973): giữ một beam các chuỗi đoạn qua từng bước và huấn luyện đầu cuối. Trên MuSiQue-Ans test đạt 69,2 F1 đáp án và 91,4 F1 đoạn hỗ trợ, so với 52,3 và 75,2 của SOTA trước đó. Đây là hướng mạnh nhất ở setting distractor có giám sát. Code ở [canghongjian/beam_retriever](https://github.com/canghongjian/beam_retriever).

## 5. Truy hồi thích ứng: khi nào truy hồi, truy hồi bao nhiêu

- [Adaptive-RAG](https://arxiv.org/abs/2403.14403): bộ phân loại độ khó chọn chiến lược không truy hồi, truy hồi một bước hoặc nhiều bước. Có bài chạy lại thấy trên MuSiQue bộ phân loại đẩy 959/1000 câu sang nhiều bước.
- [DRAGIN](https://arxiv.org/abs/2403.10081): quyết định truy hồi ngay trong lúc sinh, dựa trên độ bất định của token.
- [LLM-independent adaptive RAG (EMNLP 2025)](https://aclanthology.org/2025.emnlp-main.439.pdf): dùng đặc trưng ngoài như độ phổ biến thực thể và loại câu hỏi. Theo bài, trên MuSiQue Adaptive-RAG đạt 14,0 với khoảng 3,6 bước, DRAGIN 13,4 với khoảng 6,3 bước, còn luôn truy hồi chỉ được 10,0.
- [Hi-Q](https://arxiv.org/pdf/2608.30468): tinh chỉnh truy vấn theo bằng chứng phân cấp.

## 6. Học tăng cường cho agent tìm kiếm

Đây là hướng "nóng" nhất 2025–2026.

- [Search-R1](https://arxiv.org/abs/2503.09516): RL (PPO/GRPO) với phần thưởng chỉ theo đáp án cuối, che token truy hồi để huấn luyện ổn định. Code ở [PeterGriffinJin/Search-R1](https://github.com/PeterGriffinJin/Search-R1).
- [ReSearch](https://arxiv.org/abs/2503.19470): GRPO, không cần dữ liệu giám sát các bước suy luận.
- [StepSearch](https://arxiv.org/abs/2505.15107): thưởng theo **từng bước** thay vì chỉ theo kết quả cuối, hơn baseline RL 5,7–15,2 điểm tuyệt đối.
- [S³-R1](https://arxiv.org/abs/2605.01248): RL trên Qwen-2.5-7B với MuSiQue cộng câu hỏi đa bước tổng hợp đã kiểm chứng.
- [PACE-GRPO (Findings EMNLP 2026)](https://aclanthology.org/2026.findings-emnlp.1203.pdf): học chính sách chỉ gọi truy hồi đắt khi thật sự có lợi.
- [Synthetic-to-real (arXiv 2603.02091)](https://arxiv.org/pdf/2603.02091): RL trên dữ liệu tổng hợp theo luật (PhantomWiki) cho Qwen3-0.6B. Điểm trên MuSiQue tăng đơn điệu theo lượng dữ liệu tổng hợp.

## 7. Nén ngữ cảnh

Đây là hướng của đồ án.

- [RECOMP](https://arxiv.org/abs/2310.04408): bộ nén trích xuất hoặc trừu tượng hóa, chưng cất từ LLM lớn.
- [CompAct](https://arxiv.org/abs/2407.09014): nén chủ động, lặp qua từng nhóm tài liệu và cập nhật ngữ cảnh đã nén.
- [EXIT](https://arxiv.org/abs/2412.12559): nén trích xuất có xét ngữ cảnh. Với reader Llama3-8B, trên MuSiQue mọi bộ nén chỉ hơn tài liệu gốc khoảng 1 F1.
- [ECoRAG](https://arxiv.org/abs/2506.05167): nén theo "tính bằng chứng". Trên LongBench-MuSiQue, RECOMP còn **thấp hơn** RAG thường.
- [BRIEF-Pro](https://arxiv.org/abs/2510.13799): nén tổng quát cho ngữ cảnh dài, huấn luyện từ dữ liệu ngắn tổng hợp thành dài.
- [LongLLMLingua](https://arxiv.org/abs/2310.06839): nén prompt ở mức token theo câu hỏi.
- [IterCOMP](https://arxiv.org/abs/2608.13588): nén thích ứng, có nhận biết suy luận. Theo bảng của bài: 27,36 F1, so với CompAct 18,77 và RECOMP-extractive 16,76.
- **Nhận xét chung:** lợi ích của nén trên MuSiQue nhỏ và phụ thuộc nhiều vào phương pháp. Số tuyệt đối giữa các bài chênh nhau rất lớn.

## 8. Phía reader: ngữ cảnh dài, vị trí bằng chứng, suy luận có dẫn chứng

- [Lost in the Middle, and In-Between](https://arxiv.org/abs/2412.10079): điểm giảm không chỉ khi bằng chứng nằm giữa ngữ cảnh, mà còn khi các mẩu bằng chứng **cách xa nhau**. Tóm tắt hay trích bộ ba KG đều chưa đủ để khắc phục.
- [Weakest Link Law (arXiv 2601.12499)](https://arxiv.org/abs/2601.12499): điểm bị quyết định bởi vị trí của mẩu bằng chứng **khó thấy nhất**. Mô hình "thinking" (Qwen3-8B-Think) gần như hết bị ảnh hưởng bởi vị trí, ngang với khi chỉ đưa đoạn vàng.
- [Reasoning with Attributions (ACL 2024)](https://arxiv.org/abs/2408.03246): bắt mô hình dẫn nguồn cho từng khẳng định khi suy luận, kèm bộ dữ liệu MuSiQue-Attribute (1.358 mẫu) để fine-tune. Bài cũng ghi nhận khoảng 9% câu MuSiQue vẫn đi tắt được bằng khớp từ khóa.
- [LongFaith](https://arxiv.org/abs/2502.12583): dữ liệu tổng hợp "trung thực" cho suy luận ngữ cảnh dài.
- [arXiv 2507.14849](https://arxiv.org/abs/2507.14849): chưng cất chuỗi suy luận dài vào mô hình nhỏ **giúp** hiểu ngữ cảnh dài tốt hơn.
- [STEPER](https://arxiv.org/abs/2510.07923): chưng cất tri thức theo từng bước cho mô hình RAG nhiều bước.

## 9. Trả lời được hay không, từ chối, tính trung thực

- MuSiQue-Full là bộ có sẵn để đánh giá câu không trả lời được, nhưng ít bài dùng. [Một benchmark năm 2025](https://arxiv.org/html/2510.11956v1) chỉ ra rằng các benchmark RAG đa bước hiếm khi kiểm tra truy vấn không trả lời được.
- [FaithRL](https://arxiv.org/abs/2602.03507): RL tối đa hóa tính trung thực theo từng bước, dùng MuSiQue-Full với ngưỡng từ chối theo độ tin cậy.
- [Detecting (Un)answerability with Linear Directions](https://arxiv.org/abs/2509.22449): tìm "hướng tuyến tính" trong activation để phát hiện câu không trả lời được. Bài tạo bản MuSiQue không trả lời được bằng cách thay đoạn vàng bằng đoạn nhiễu giống nhất.
- [Predictable Failure in Multi-Hop Retrieval](https://arxiv.org/abs/2609.22056): từ chối dựa trên phân phối điểm truy hồi. Trên MuSiQue, 39,5% truy vấn không lấy đủ đoạn vàng trong top-5.
- [EvidentialRAG](https://arxiv.org/abs/2607.10491): định lượng xung đột thông tin giữa các nguồn. Bài đo cả tỉ lệ từ chối của Self-RAG trên MuSiQue (8,4%, so với 2,1% của RAG thường).
- [Self-Correcting RAG](https://arxiv.org/abs/2604.10734): chọn ngữ cảnh kết hợp MCTS có NLI dẫn hướng để tăng tính trung thực.

## 10. Benchmark mở rộng và biến thể

- [MoreHopQA](https://arxiv.org/abs/2406.13397): thêm bước suy luận số học, ký hiệu và thường thức sau phần đa bước.
- [MARCH](https://arxiv.org/abs/2509.22750): câu hỏi vừa mơ hồ vừa cần đa bước.
- [ConRAG](https://arxiv.org/abs/2605.28093): luồng bằng chứng theo đồng thuận, đánh giá trên 1.000 câu validation của MuSiQue.

---

## Liên hệ với đồ án IterCOMP

| Hướng | Mức liên quan | Lý do |
|---|---|---|
| 8. Reader (suy luận có dẫn chứng, mô hình thinking, vị trí bằng chứng) | **Cao** | Phân tích ngày 10/12 cho thấy reader là nút thắt: ở nhóm có đủ đoạn vàng và đáp án nằm trong ngữ cảnh, reader vẫn từ chối 47%. Hai bài Weakest Link và Reasoning with Attributions khớp trực tiếp với hướng "suy luận rồi trả lời". |
| 9. Từ chối / MuSiQue-Full | **Cao** | Nếu cho reader giữ quyền từ chối thì nên đo thêm trên MuSiQue-Full. Có sẵn baseline (FaithRL, linear directions). |
| 1, 2. Truy hồi lặp / phân rã có thực thể cầu nối | Trung bình | Khoảng 48% câu bị sót đoạn vàng hoàn toàn. Follow-up có thực thể cầu nối giống Self-Ask hoặc IRCoT, nhưng tốn GPU và phải nén lại. |
| 7. Nén ngữ cảnh | Nền | Đây là bối cảnh của đồ án. Các bài cho thấy lợi ích của nén trên MuSiQue thường nhỏ, phù hợp với kết quả trung tính của Structured-context. |
| 3, 4, 5, 6. Đồ thị / retriever có giám sát / thích ứng / RL | Thấp (cho giai đoạn này) | Đòi hỏi dựng lại pipeline hoặc huấn luyện. Nên nhắc ở phần "công trình liên quan" và "hướng tương lai". |
