# Ôn bảo vệ • Dịch ASL sang văn bản và giọng nói tiếng Anh

**Mốc 26/12/2026 · Đã so sánh ba cách giải mã trên validation.** Epoch 18 có validation loss thấp nhất (4,3388). Ở epoch 22, BLEU-4 đạt 5,5439 với Greedy và 6,7720 với Beam 5. Chưa đánh giá test. Nhánh âm thanh vẫn ở giai đoạn thiết kế.

## Nếu chỉ còn 10 phút

Đọc bài nói bên dưới, tự vẽ lại luồng của một mẫu trong [bài 03](03-visual-frontend.md), rồi che cột trả lời ở [bài 08](08-questions.md) để tự kiểm tra.

| Bài                                                              | Sau khi đọc, bạn cần giải thích được                                           |
| ---------------------------------------------------------------- | ------------------------------------------------------------------------------ |
| [01 · Bài toán và hai lượt giải mã](01-two-pass.md)              | Vì sao dịch cả câu? Lượt hai nhận gì?                                          |
| [02 · How2Sign và chia tập](02-how2sign.md)                      | Vì sao có cả 30.342 và 30.320 mẫu train?                                       |
| [03 · I3D, Conv1D và vị trí](03-visual-frontend.md)              | Một video dài 337 bước còn bao nhiêu bước?                                     |
| [04 · Transformer Encoder](04-encoder.md)                        | Q, K, V làm gì? 3.817.216 tham số từ đâu?                                      |
| [05 · BPE và Token Embedding](05-text.md)                        | Vì sao còn UNK, tại sao nhân 16?                                               |
| [06 · Mask và Text Decoder](06-decoder.md)                       | Vì sao học song song nhưng sinh từng token?                                    |
| [07 · Kiểm thử và đánh giá](07-evaluation.md)                    | 381 test, TF32, BLEU và giới hạn của bằng chứng                                |
| [08 · Hỏi đáp tại hội đồng](08-questions.md)                     | Tập trả lời ngắn, có ví dụ và số liệu                                          |
| [09 · Loss và bước cập nhật đầu tiên](09-loss-functions.md)      | Vì sao có ba giá trị loss trên cùng batch?                                     |
| [10 · AdamW và thử học thuộc 8 mẫu](10-optimization.md)          | Tại sao 132/133 token đúng chỉ cho 7/8 câu đúng?                               |
| [11 · Tái hiện thí nghiệm](11-reproduce-overfit.md)              | Cách lưu và kiểm tra lại checkpoint cùng các biểu đồ                           |
| [12 · Checkpoint và dừng sớm](12-checkpoint-early-stopping.md)   | Chọn mô hình và khôi phục trạng thái huấn luyện                                |
| [13 · Quy trình huấn luyện](13-training-pipeline.md)             | Vì sao loss giảm mà câu tự sinh vẫn rỗng                                       |
| [14 · Tối ưu tốc độ](14-training-performance-optimization.md)    | Cách đo tốc độ, chi phí tạo cache và giới hạn của kết quả                      |
| [15 · Kết quả huấn luyện](15-how2sign-validation.md)             | Chọn checkpoint, giải thích dừng sớm và phân tích lỗi dịch                     |
| [16 · Beam Search](16-beam-search.md)                            | So sánh chất lượng dịch, lỗi lặp và tốc độ trên 1.713 mẫu                      |
| [17 · Tối ưu giải mã](17-decoding-optimization.md)               | Length Penalty, No Repeat Trigram và so sánh 7 cấu hình giải mã                |
| [18 · Visual Feature Ablation](18-visual-feature-ablation.md)    | Phân tích vai trò của đặc trưng thị giác và thứ tự chuyển động                 |
| [19 · Phân tích lỗi dịch](19-translation-error-analysis.md)      | Phân tích độ dài, lỗi ngữ nghĩa và hướng cải tiến                              |
| [20 · Tổng kết Baseline V1](20-baseline-v1-results.md)           | Kiến trúc, huấn luyện, kết quả thực nghiệm và hạn chế                          |
| [21 · Temporal Subsampling V2-A](21-temporal-subsampling-v2a.md) | Phân tích stride, độ phân giải thời gian, chi phí attention và Smoke Test V2-A |
| [22 · Kiến trúc V2-A](22-v2a-architecture-comparison.md) | So sánh độ phân giải thời gian, số tham số và chi phí Attention |
| [23 · Lossless RAM Cache](23-lossless-ram-cache.md) | Tối ưu bộ nhớ RAM, FP16 và kiểm chứng tính toàn vẹn dữ liệu |
| [24 · So sánh V1 và V2-A](24-v1-v2a-training-comparison.md) | So sánh quá trình huấn luyện, chất lượng dịch và chi phí tính toán |

## Bài nói mở đầu khoảng một phút

> Nhóm em hướng tới dịch một đoạn ngôn ngữ ký hiệu Mỹ thành một câu tiếng Anh và tạo lời nói tương ứng. Đầu vào hiện tại là chuỗi đặc trưng I3D đã trích sẵn. Mỗi bước có 1.024 giá trị. Nhóm chiếu xuống 256 chiều, giảm số bước thời gian bằng hai lớp tích chập rồi dùng Transformer để học quan hệ giữa các phần của câu.
>
> Nhóm huấn luyện nhánh dịch văn bản trên 30.320 mẫu. Khi lưu đặc trưng trong RAM, mỗi epoch mất trung bình khoảng 127 giây sau khi tạo cache. Trên 1.713 mẫu validation, thay Greedy bằng Beam 5 ở epoch 22 giúp BLEU-4 tăng từ 5,54 lên 6,77. Tuy nhiên, tỷ lệ câu lặp cụm ba từ cũng tăng từ 38,12% lên 40,46%. Lượt hai dự kiến dùng biểu diễn video và trạng thái ẩn của nhánh văn bản để dự đoán đơn vị âm thanh. Nhánh này cần thêm nhãn âm thanh phù hợp.

## Gợi ý chia cho nhóm bốn người

1. Người phụ trách dữ liệu giải thích cách chia tập và dẫn một ví dụ chênh lệch độ dài.
2. Người phụ trách thị giác tính kích thước qua Conv1D và giải thích self-attention.
3. Người phụ trách văn bản minh họa BPE, dịch nhãn một bước và causal mask.
4. Người phụ trách thực nghiệm trình bày lỗi TF32, cách đánh giá và điều kiện để có giọng nói.

Mỗi người nên trả lời được ba câu chung về đầu vào, đầu ra và kết quả đã đo. Khi có checkpoint mới, cập nhật bài nói và [nhật ký thực nghiệm](../experiment-template.md) theo cùng một lần chạy.
