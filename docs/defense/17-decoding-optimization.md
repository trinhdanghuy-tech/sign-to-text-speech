# 17. Tối ưu chiến lược giải mã văn bản

## 1. Mục tiêu

Cải thiện chất lượng dịch Sign-to-Text thông qua chiến lược
giải mã mà không cần huấn luyện lại mô hình.

Các vấn đề cần giải quyết gồm:

- Hiện tượng lặp từ và lặp cụm từ.
- Xu hướng ưu tiên câu ngắn.
- Khả năng lựa chọn chuỗi dịch phù hợp.
- Sự cân bằng giữa chất lượng và tốc độ suy luận.

## 2. Greedy Decoding

Tại mỗi bước thời gian, Greedy Decoding lựa chọn token
có xác suất cao nhất dựa trên chuỗi đã sinh và biểu diễn
đầu ra của Encoder.

$$
y_t = \arg\max_y P(y \mid y_{<t}, X)
$$

Trong đó:

- X là chuỗi đặc trưng thị giác.
- y_t là token tại bước hiện tại.
- y\_{<t} là các token đã sinh trước đó.

Ưu điểm:

- Tốc độ nhanh.
- Chi phí bộ nhớ thấp.
- Dễ triển khai.

Hạn chế:

- Chỉ giữ một phương án tại mỗi bước.
- Quyết định sai ở bước trước có thể ảnh hưởng đến các bước sau.
- Không đảm bảo tìm được chuỗi có xác suất tổng thể cao nhất.

## 3. Beam Search

Beam Search duy trì K chuỗi ứng viên tốt nhất
tại mỗi bước giải mã.

Điểm xác suất tích lũy của một chuỗi được tính bằng:

$$
S(Y)=\sum_{t=1}^{T}\log P(y_t \mid y_{<t},X)
$$

Việc sử dụng log giúp hạn chế hiện tượng tràn dưới số học
khi nhân nhiều xác suất nhỏ.

Với beam size bằng 5, mô hình giữ tối đa 5 ứng viên
cho mỗi mẫu tại từng bước giải mã.

Beam Search là thuật toán tìm kiếm gần đúng.
Tăng beam size không đảm bảo chất lượng dịch luôn tăng.

## 4. Length Penalty

Do log xác suất thường có giá trị âm, chuỗi dài
có thể nhận tổng điểm thấp hơn chuỗi ngắn.

Dự án sử dụng công thức chuẩn hóa:

$$
LP(Y)=\left(\frac{5+|Y|}{6}\right)^\alpha
$$

$$
Score(Y)=\frac{S(Y)}{LP(Y)}
$$

Trong đó:

- |Y| là độ dài chuỗi, tính EOS và loại BOS, PAD.
- Alpha là hệ số điều chỉnh ảnh hưởng của độ dài.

Khi alpha tăng, mức bất lợi của chuỗi dài có xu hướng giảm.

Ví dụ với tổng log xác suất bằng -20 và độ dài bằng 10:

| Alpha | Length Penalty |   Điểm |
| ----: | -------------: | -----: |
|   0.0 |          1.000 | -20.00 |
|   0.6 |          1.733 | -11.54 |
|   1.0 |          2.500 |  -8.00 |

## 5. No Repeat Trigram

### Nguyên nhân lặp

Mô hình tự hồi quy sử dụng các token đã sinh
để dự đoán token tiếp theo.

Khi một cụm từ lặp được mô hình gán xác suất cao,
quá trình giải mã có thể tiếp tục lựa chọn cụm từ đó.

### Nguyên lý hoạt động

No Repeat Trigram ngăn một chuỗi ba token BPE
xuất hiện nhiều lần trong cùng một ứng viên.

Ví dụ minh họa bằng token rời:

```text
Chuỗi hiện tại     A B C D A B
Token bị chặn      C
```

Nếu tiếp tục sinh C, cụm A B C sẽ xuất hiện lần thứ hai.

Điểm của token bị chặn được đặt thành âm vô cùng:

$$
\log P(y_t)=-\infty
$$

Trong implementation của dự án, thao tác chặn được
thực hiện sau log-softmax và trước khi lựa chọn Top-K.

Mỗi ứng viên Beam Search có lịch sử chặn riêng.

### Hạn chế

Một số câu tự nhiên có thể chứa cụm từ lặp hợp lệ.
Ràng buộc quá mạnh có thể gây mất thông tin.

Dự án chặn lặp ở mức token BPE và đo tỷ lệ lặp
ở mức từ, vì vậy tỷ lệ lặp đo được vẫn có thể lớn hơn 0.

## 6. Thiết lập thực nghiệm

| Thông số                 | Giá trị      |
| ------------------------ | ------------ |
| Dataset                  | How2Sign     |
| Split                    | Validation   |
| Số mẫu                   | 1.713        |
| Checkpoint               | epoch_022.pt |
| Vocabulary               | 4.096        |
| Maximum generated tokens | 128          |
| Precision                | FP32         |
| GPU                      | Tesla T4     |

## 7. Kết quả thực nghiệm

| Phương pháp            | BLEU-4 | ROUGE-L | Lặp trigram (%) |
| ---------------------- | -----: | ------: | --------------: |
| Greedy                 | 5.5439 | 25.1585 |         38.1203 |
| Beam 3                 | 6.4640 | 26.0862 |         39.7548 |
| Beam 5                 | 6.7720 | 26.0939 |         40.4553 |
| Beam 5, alpha 0.6, Tri | 6.9184 | 26.5771 |          0.8757 |
| Beam 5, alpha 0.8, Tri | 6.9465 | 26.5221 |          0.8757 |
| Beam 5, alpha 1.0, Tri | 7.0445 | 26.5528 |          0.8757 |
| Beam 3, alpha 0.6, Tri | 6.8534 | 26.6941 |          0.7589 |

Tri biểu thị việc bật No Repeat Trigram.

### Phân tích tác động riêng

Khi giữ beam size 5 và alpha 0.6, việc bật chặn lặp
giúp BLEU-4 tăng từ 6.7720 lên 6.9184.

Tỷ lệ lặp giảm từ 40.4553% xuống 0.8757%.

Khi tiếp tục tăng alpha từ 0.6 lên 1.0 với cùng
ràng buộc chặn lặp, BLEU-4 tăng lên 7.0445.

## 8. Cấu hình lựa chọn

```yaml
beam_size: 5
length_penalty: 1.0
block_trigrams: true
max_new_tokens: 128
```

Cấu hình trên đạt BLEU-4 cao nhất trong các phương án
đã khảo sát trên Validation.

Beam 3 kết hợp chặn lặp đạt ROUGE-L cao nhất
và có thời gian suy luận thấp hơn Beam 5.

## 9. Câu hỏi bảo vệ

### Tại sao không sử dụng Greedy?

Greedy có tốc độ cao nhưng chỉ giữ một ứng viên.
Beam Search cho phép khảo sát đồng thời nhiều chuỗi
và cải thiện BLEU-4 trong thực nghiệm.

### Tại sao chọn beam size bằng 5?

Đây là cấu hình đạt BLEU-4 cao nhất trong phạm vi
các cấu hình đã đánh giá.

### Tại sao tối ưu giải mã mà không cần train lại?

Các kỹ thuật này điều chỉnh quá trình tìm kiếm
và lựa chọn token khi suy luận. Trọng số mô hình
được giữ nguyên.

### BLEU-4 tăng có đồng nghĩa mô hình hiểu đúng ký hiệu?

Chưa đủ để kết luận. Cần kết hợp đánh giá định tính,
phân tích lỗi và thí nghiệm đối chứng đặc trưng thị giác.

## 10. Mã nguồn liên quan

- `src/sign_to_speech/inference/greedy.py`
- `src/sign_to_speech/inference/beam.py`
- `scripts/compare_decoding.py`
- `scripts/build_decoding_sweep.py`
- `tests/test_beam.py`
- `notebooks/04_how2sign_decoding.ipynb`
