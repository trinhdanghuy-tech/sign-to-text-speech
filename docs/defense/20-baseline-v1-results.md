# 20. Tổng kết Sign-to-Text Transformer Baseline V1

## 1. Phạm vi

Baseline V1 thực hiện dịch đặc trưng video
ngôn ngữ ký hiệu sang văn bản tiếng Anh.

Đây là thành phần Sign-to-Text trong hệ thống
Sign-to-Text-and-Speech dự kiến.

Phần sinh đơn vị âm thanh và tổng hợp giọng nói
chưa được đánh giá trong phiên bản này.

## 2. Dataset

| Thuộc tính          |  Giá trị |
| ------------------- | -------: |
| Dataset             | How2Sign |
| Tổng số mẫu         |   34.377 |
| Tổng số video nguồn |    2.424 |
| Train ban đầu       |   30.342 |
| Train sử dụng       |   30.320 |
| Train bị loại       |       22 |
| Validation          |    1.713 |
| Test                |    2.322 |

Không có ID mẫu hoặc video nguồn trùng nhau
giữa các tập theo kết quả kiểm tra metadata.

22 mẫu Train bị loại do vượt giới hạn độ dài Decoder.

## 3. Kiến trúc

Luồng xử lý:

1. I3D Features.
2. Feature Projection.
3. Temporal Subsampling.
4. Sinusoidal Positional Encoding.
5. Transformer Encoder.
6. Autoregressive Transformer Decoder.
7. Output Projection.
8. SentencePiece Decoding.

| Thành phần             | Cấu hình |
| ---------------------- | -------- |
| Input dimension        | 1.024    |
| Model dimension        | 256      |
| Encoder layers         | 4        |
| Decoder layers         | 3        |
| Attention heads        | 4        |
| Feed-forward dimension | 1.024    |
| Dropout                | 0.1      |
| Vocabulary             | 4.096    |
| Maximum source length  | 512      |
| Maximum target length  | 128      |
| Weight tying           | Có       |

## 4. Số lượng tham số

| Thành phần   |   Tham số |
| ------------ | --------: |
| Sign Encoder | 3.817.216 |
| Text Decoder | 4.209.408 |
| Tổng cộng    | 8.026.624 |

## 5. Cấu hình huấn luyện

| Thông số                        | Giá trị  |
| ------------------------------- | -------- |
| GPU                             | Tesla T4 |
| Precision                       | FP16     |
| Optimizer                       | AdamW    |
| Learning rate cực đại           | 0.0003   |
| Weight decay                    | 0.01     |
| Batch size                      | 32       |
| Gradient accumulation           | 2        |
| Effective batch size danh nghĩa | 64       |
| Label smoothing                 | 0.1      |
| Gradient clipping               | 1.0      |
| Warmup ratio                    | 0.1      |
| Maximum epochs                  | 30       |
| Early stopping patience         | 5        |
| Epoch đã hoàn thành             | 23       |

## 6. Kết quả huấn luyện

| Chỉ số                    |   Tốt nhất | Epoch |
| ------------------------- | ---------: | ----: |
| Validation Loss           |   4.338771 |    18 |
| Validation Token Accuracy | 34.927653% |    23 |
| Greedy BLEU-4             |   5.543910 |    22 |
| Greedy ROUGE-L            |  25.347989 |    23 |

Quá trình huấn luyện hoàn thành 23 epoch.

Checkpoint epoch 18 đạt Validation Loss thấp nhất.

Checkpoint epoch 22 được lựa chọn cho thí nghiệm
giải mã vì đạt Greedy BLEU-4 cao nhất trên Validation.

## 7. Kết quả sau tối ưu giải mã

Cấu hình lựa chọn:

- Beam size 5.
- Length penalty 1.0.
- No Repeat Trigram.
- Maximum generated tokens 128.

| Chỉ số                 | Validation |
| ---------------------- | ---------: |
| BLEU-1                 |    33.0179 |
| BLEU-2                 |    17.9680 |
| BLEU-3                 |    10.9579 |
| BLEU-4                 |     7.0445 |
| ROUGE-L                |    26.5528 |
| Exact Match            |    0.6421% |
| EOS Rate               |       100% |
| Empty Prediction Rate  |         0% |
| Unique Prediction Rate |   96.0887% |
| Repeated Trigram Rate  |    0.8757% |
| Length Ratio           |     0.9991 |

Các kết quả trên thuộc tập Validation.
Tập Test được giữ riêng cho đánh giá cuối cùng.

## 8. Kết quả Visual Feature Ablation

| Điều kiện | BLEU-4 | Suy giảm |
| --------- | -----: | -------: |
| Original  | 7.0445 |       0% |
| Shuffled  | 0.8863 |   87.42% |
| Zero      | 1.5125 |   78.53% |
| Reversed  | 4.1219 |   41.49% |

## 9. Kết quả tối ưu hiệu năng

Epoch đầu tiên mất khoảng 1.247 giây.

Sau khi sử dụng RAM Cache, thời gian trung bình
của các epoch được ghi nhận là 126.88 giây.

Tốc độ quan sát được tăng khoảng 9.83 lần.

So sánh này chưa tách riêng hoàn toàn ảnh hưởng
của cache, khởi động ban đầu và biến động thời gian
sinh câu giữa các epoch.

## 10. Kết luận

Baseline V1 đã hoàn thành các thành phần:

- Tiền xử lý dữ liệu.
- Quản lý cấu hình.
- Huấn luyện tokenizer.
- Xây dựng Transformer Encoder–Decoder.
- Huấn luyện với mixed precision.
- Checkpoint và resume.
- Greedy và Beam Search.
- Tối ưu chiến lược giải mã.
- Visual Feature Ablation.
- Phân tích lỗi dịch.

Mô hình đạt BLEU-4 bằng 7.0445 trên Validation.

Các thí nghiệm cho thấy dự đoán phụ thuộc vào
đặc trưng thị giác và thứ tự thời gian.

Chất lượng ngữ nghĩa vẫn còn hạn chế.
Baseline V1 được sử dụng làm mốc đối chiếu
cho các thí nghiệm cải tiến tiếp theo.

## 11. Những con số cần nhớ khi bảo vệ

| Nội dung                          |   Giá trị |
| --------------------------------- | --------: |
| Tổng dữ liệu                      |    34.377 |
| Train sử dụng                     |    30.320 |
| Validation                        |     1.713 |
| Test                              |     2.322 |
| Input dimension                   |     1.024 |
| Model dimension                   |       256 |
| Vocabulary                        |     4.096 |
| Tổng tham số                      | 8.026.624 |
| Epoch hoàn thành                  |        23 |
| Checkpoint lựa chọn               |        22 |
| BLEU-4 Validation                 |    7.0445 |
| ROUGE-L Validation                |   26.5528 |
| Mức giảm BLEU-4 khi Zero I3D      |    78.53% |
| Mức giảm BLEU-4 khi đảo thời gian |    41.49% |
