# Ôn bảo vệ • Dịch ASL sang văn bản và giọng nói tiếng Anh

**Mốc 25/12/2026 · Huấn luyện thử.** Mô hình ghi nhớ 8/8 câu sau 50 bước trên một batch cố định. Trong thí nghiệm riêng với 24 mẫu train và 8 mẫu validation, nhóm đã kiểm tra việc tiếp tục huấn luyện từ checkpoint. Sau 6 lần cập nhật, cả 8 câu tự sinh trên validation đều rỗng. Nhánh âm thanh vẫn ở giai đoạn thiết kế.

## Nếu chỉ còn 10 phút

Đọc bài nói bên dưới, tự vẽ lại luồng của một mẫu trong [bài 03](03-visual-frontend.md), rồi che cột trả lời ở [bài 08](08-questions.md) để tự kiểm tra.

| Bài | Sau khi đọc, bạn cần giải thích được |
| --- | --- |
| [01 · Bài toán và hai lượt giải mã](01-two-pass.md) | Vì sao dịch cả câu? Lượt hai nhận gì? |
| [02 · How2Sign và chia tập](02-how2sign.md) | Vì sao có cả 30.342 và 30.320 mẫu train? |
| [03 · I3D, Conv1D và vị trí](03-visual-frontend.md) | Một video dài 337 bước còn bao nhiêu bước? |
| [04 · Transformer Encoder](04-encoder.md) | Q, K, V làm gì? 3.817.216 tham số từ đâu? |
| [05 · BPE và Token Embedding](05-text.md) | Vì sao còn UNK, tại sao nhân 16? |
| [06 · Mask và Text Decoder](06-decoder.md) | Vì sao học song song nhưng sinh từng token? |
| [07 · Kiểm thử và đánh giá](07-evaluation.md) | 381 test, TF32, BLEU và giới hạn của bằng chứng |
| [08 · Hỏi đáp tại hội đồng](08-questions.md) | Tập trả lời ngắn, có ví dụ và số liệu |
| [09 · Loss và bước cập nhật đầu tiên](09-loss-functions.md) | Vì sao có ba giá trị loss trên cùng batch? |
| [10 · AdamW và thử học thuộc 8 mẫu](10-optimization.md) | Tại sao 132/133 token đúng chỉ cho 7/8 câu đúng? |
| [11 · Tái hiện thí nghiệm](11-reproduce-overfit.md) | Cách lưu và kiểm tra lại checkpoint cùng các biểu đồ |
| [12 · Checkpoint và dừng sớm](12-checkpoint-early-stopping.md) | Chọn mô hình và khôi phục trạng thái huấn luyện |
| [13 · Quy trình huấn luyện](13-training-pipeline.md) | Vì sao loss giảm mà câu tự sinh vẫn rỗng |

## Bài nói mở đầu khoảng một phút

> Nhóm em hướng tới dịch một đoạn ngôn ngữ ký hiệu Mỹ thành một câu tiếng Anh và tạo lời nói tương ứng. Đầu vào hiện tại là chuỗi đặc trưng I3D đã trích sẵn. Mỗi bước có 1.024 giá trị. Nhóm chiếu xuống 256 chiều, giảm số bước thời gian bằng hai lớp tích chập rồi dùng Transformer để học quan hệ giữa các phần của câu.
>
> Kiến trúc đề xuất có hai lượt. Lượt đầu sinh văn bản. Lượt sau dự kiến dùng biểu diễn video và trạng thái ẩn của nhánh văn bản để dự đoán đơn vị âm thanh. Nhóm đã kiểm tra được lượt đầu từ đặc trưng I3D đến câu tự sinh, kể cả khi huấn luyện bị ngắt giữa hai epoch. Mô hình đã ghi nhớ được một batch nhỏ. Trên tám mẫu validation của lần chạy thử riêng, mô hình vẫn kết thúc câu ngay. Bước tiếp theo là huấn luyện trên tập train đầy đủ và đo chất lượng dịch trên validation. Nhánh giọng nói cần thêm nhãn âm thanh phù hợp.

## Gợi ý chia cho nhóm bốn người

1. Người phụ trách dữ liệu giải thích cách chia tập và dẫn một ví dụ chênh lệch độ dài.
2. Người phụ trách thị giác tính kích thước qua Conv1D và giải thích self-attention.
3. Người phụ trách văn bản minh họa BPE, dịch nhãn một bước và causal mask.
4. Người phụ trách thực nghiệm trình bày lỗi TF32, cách đánh giá và điều kiện để có giọng nói.

Mỗi người nên trả lời được ba câu chung về đầu vào, đầu ra và kết quả đã đo. Khi có checkpoint mới, cập nhật bài nói và [nhật ký thực nghiệm](../experiment-template.md) theo cùng một lần chạy.
