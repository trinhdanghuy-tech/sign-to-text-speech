# 19. Phân tích lỗi dịch Sign-to-Text

## 1. Mục tiêu

Xác định các hạn chế của Baseline V1 để lựa chọn
hướng cải tiến cho những phiên bản tiếp theo.

Dữ liệu phân tích gồm 1.713 dự đoán trên Validation
với checkpoint epoch 22.

## 2. Phân tích theo độ dài câu

Các câu được phân nhóm theo số từ của câu tham chiếu,
sử dụng phép tách theo khoảng trắng.

| Số từ   | Số mẫu | BLEU-4 | ROUGE-L |
| ------- | -----: | -----: | ------: |
| 1–5     |    191 | 5.2056 | 24.8557 |
| 6–10    |    357 | 5.6677 | 24.9247 |
| 11–20   |    606 | 7.5648 | 27.9046 |
| 21–30   |    342 | 7.3470 | 27.1938 |
| Trên 30 |    217 | 5.9009 | 25.9392 |
| Tổng    |  1.713 | 7.0445 | 26.5528 |

BLEU được tính ở cấp corpus cho từng nhóm.

Nhóm câu 11–20 từ đạt kết quả cao nhất trong
các nhóm được khảo sát.

Các câu ngắn có ít cụm bốn từ nên cần thận trọng
khi so sánh BLEU-4 giữa các nhóm độ dài.

## 3. Phân tích độ dài dự đoán

| Nhóm    | Tham chiếu TB | Dự đoán TB |
| ------- | ------------: | ---------: |
| 1–5     |          3.35 |       4.74 |
| 6–10    |          8.05 |       9.91 |
| 11–20   |         15.03 |      15.68 |
| 21–30   |         25.09 |      24.49 |
| Trên 30 |         40.98 |      35.69 |

Trên toàn bộ Validation:

- 69 câu dự đoán dài hơn hai lần tham chiếu.
- 70 câu dự đoán ngắn hơn một nửa tham chiếu.
- Độ dài tham chiếu trung bình đạt 17.57 từ.
- Độ dài dự đoán trung bình đạt 17.55 từ.

Length Ratio tổng thể gần 1 nhưng vẫn tồn tại
sai lệch đáng kể ở từng nhóm câu.

## 4. Các nhóm lỗi cần quan tâm

### 4.1. Omission — Thiếu thông tin

Mô hình bỏ qua một hoặc nhiều hành động, đối tượng
hoặc nội dung xuất hiện trong câu tham chiếu.

Các nguyên nhân cần khảo sát:

- Mất thông tin trong quá trình giảm chiều thời gian.
- Khả năng biểu diễn đặc trưng chưa đủ.
- Mô hình sinh EOS quá sớm.

### 4.2. Addition — Thêm thông tin

Mô hình sinh thêm chi tiết mà câu tham chiếu
không đề cập.

Cần kiểm tra video gốc để xác định chi tiết đó
có xuất hiện trong ký hiệu hay không.

### 4.3. Semantic Error — Sai ngữ nghĩa

Ví dụ từ Validation.

Reference:

> Open, relax and open those eyes.

Prediction:

> You're going to want to keep your eyes on your eyes.

Mô hình sinh được từ liên quan đến mắt nhưng
không truyền đạt đúng hành động của câu tham chiếu.

### 4.4. Repetition — Lặp từ

Mô hình lặp lại từ hoặc cụm từ nhiều lần.

Sau khi áp dụng No Repeat Trigram với Beam 5,
tỷ lệ câu chứa trigram từ lặp giảm từ 40.4553%
xuống 0.8757%.

### 4.5. Hallucination — Sinh nội dung thiếu căn cứ

Mô hình có thể sinh câu đúng ngữ pháp nhưng
không phù hợp với nội dung ký hiệu.

Việc xác nhận lỗi này cần đối chiếu trực tiếp
với video đầu vào.

## 5. Hướng nghiên cứu cải tiến

| Hạn chế                        | Hướng thử nghiệm                |
| ------------------------------ | ------------------------------- |
| Thiếu thông tin chuyển động    | Giảm mức temporal subsampling   |
| Đặc trưng thị giác hạn chế     | Kết hợp I3D và MediaPipe        |
| Khả năng sinh ngôn ngữ hạn chế | Khảo sát Decoder pretrained     |
| Sai lệch độ dài                | Phân tích EOS và length penalty |
| Overfitting                    | Điều chỉnh regularization       |
| Sai ngữ nghĩa                  | Bổ sung đánh giá thủ công       |

Mỗi thay đổi cần được thực nghiệm riêng trước khi
kết hợp nhiều kỹ thuật nhằm xác định đóng góp cụ thể.

## 6. Câu hỏi bảo vệ

### Tại sao BLEU-4 còn thấp?

Dịch ngôn ngữ ký hiệu là bài toán chuyển đổi
giữa hai dạng biểu diễn có cấu trúc khác nhau.

Mô hình hiện sử dụng đặc trưng I3D trích xuất sẵn
và Transformer huấn luyện từ đầu trên 30.320 mẫu.

Các yếu tố giới hạn có thể bao gồm dữ liệu,
biểu diễn thị giác và khả năng học quan hệ
giữa chuyển động với ngôn ngữ.

### Tại sao Length Ratio gần 1 nhưng câu vẫn sai?

Length Ratio chỉ phản ánh độ dài tổng thể.
Hai câu có cùng độ dài vẫn có thể khác hoàn toàn
về nội dung và ngữ nghĩa.

### Tại sao Exact Match thấp?

Một nội dung có thể được diễn đạt bằng nhiều cách.
Exact Match yêu cầu trùng khớp toàn bộ câu
sau khi chuẩn hóa khoảng trắng.

Tuy nhiên, các ví dụ thực tế cũng cho thấy
mô hình hiện còn nhiều lỗi dịch ngữ nghĩa.
