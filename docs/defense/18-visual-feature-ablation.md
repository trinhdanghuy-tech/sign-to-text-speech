# 18. Visual Feature Ablation Study

## 1. Mục tiêu

Đánh giá mức độ phụ thuộc của mô hình Sign-to-Text
Transformer vào đặc trưng thị giác I3D.

Thí nghiệm tập trung vào ba câu hỏi:

- Mô hình có khai thác nội dung hình ảnh không?
- Mô hình có nhạy cảm với thứ tự chuyển động không?
- Sự tương ứng giữa video và văn bản có ảnh hưởng
  đến chất lượng dịch không?

## 2. Khái niệm Ablation Study

Ablation Study là phương pháp nghiên cứu ảnh hưởng
của một thành phần bằng cách loại bỏ hoặc thay đổi
thành phần đó trong điều kiện được kiểm soát.

Trong thí nghiệm này, nhóm giữ nguyên trọng số mô hình
và cấu hình giải mã, sau đó thay đổi thông tin đầu vào
hoặc sự tương ứng giữa dự đoán và tham chiếu.

## 3. Thiết lập thí nghiệm

| Thông số          | Giá trị    |
| ----------------- | ---------- |
| Dataset           | How2Sign   |
| Split             | Validation |
| Số mẫu            | 1.713      |
| Video nguồn       | 115        |
| Checkpoint        | Epoch 22   |
| Beam size         | 5          |
| Length penalty    | 1.0        |
| No Repeat Trigram | Bật        |
| Random seed       | 42         |
| Precision         | FP32       |

## 4. Các phương pháp đối chứng

### 4.1. Original I3D

Sử dụng đặc trưng I3D gốc.

$$
X' = X
$$

Đây là mốc tham chiếu của thí nghiệm.

### 4.2. Zero I3D

Đặt toàn bộ giá trị đặc trưng bằng 0.

$$
X' = 0
$$

Giữ nguyên độ dài chuỗi và padding mask.

Mô hình vẫn nhận được thông tin độ dài,
positional encoding và các thành phần bias.

Vì vậy, Zero I3D chưa tương đương với việc loại bỏ
hoàn toàn Encoder hoặc Cross-Attention.

### 4.3. Shuffled I3D

Hoán vị dự đoán Original giữa các mẫu thuộc
những video nguồn khác nhau.

$$
\hat{Y}'_i = \hat{Y}_{\pi(i)}
$$

Các điều kiện:

- Không ghép một mẫu với chính nó.
- Không ghép các mẫu cùng video nguồn.
- Mỗi dự đoán được sử dụng đúng một lần.
- Giữ nguyên câu tham chiếu.

Dự án sử dụng lại kết quả suy luận đã lưu
để giảm chi phí tính toán.

Thí nghiệm đo ảnh hưởng của việc phá vỡ sự tương ứng
giữa đầu vào và câu tham chiếu trên các dự đoán đã sinh.

### 4.4. Reversed I3D

Đảo ngược thứ tự thời gian của đặc trưng hợp lệ.

$$
X'_t = X_{T-t+1}
$$

Ví dụ:

```text
Original    A B C D PAD PAD
Reversed    D C B A PAD PAD
```

Các vị trí padding được giữ nguyên.

## 5. Kết quả thực nghiệm

| Phương pháp | BLEU-4 | ROUGE-L | Giảm BLEU-4 |
| ----------- | -----: | ------: | ----------: |
| Original    | 7.0445 | 26.5528 |          0% |
| Shuffled    | 0.8863 | 10.0253 |      87.42% |
| Zero        | 1.5125 | 12.8084 |      78.53% |
| Reversed    | 4.1219 | 18.8859 |      41.49% |

Công thức tính mức suy giảm tương đối:

$$
Drop = \frac{M_{original}-M_{modified}}
{M_{original}}\times100\%
$$

## 6. Độ đa dạng của dự đoán

| Phương pháp | Câu khác nhau |  Tỷ lệ |
| ----------- | ------------: | -----: |
| Original    |         1.646 | 96.09% |
| Shuffled    |         1.646 | 96.09% |
| Zero        |            33 |  1.93% |
| Reversed    |         1.626 | 94.92% |

Khi đặc trưng đầu vào bằng 0, mô hình chỉ sinh ra
33 câu khác nhau trên 1.713 mẫu.

Đây là dấu hiệu cho thấy nội dung đặc trưng thị giác
đóng vai trò quan trọng đối với sự đa dạng của đầu ra.

## 7. Độ nhạy của dự đoán

| Phương pháp | Câu thay đổi |  Tỷ lệ |
| ----------- | -----------: | -----: |
| Zero        |        1.702 | 99.36% |
| Shuffled    |        1.713 |   100% |
| Reversed    |        1.652 | 96.44% |

## 8. Kết luận

Các kết quả thực nghiệm cung cấp bằng chứng rằng
mô hình khai thác thông tin từ đặc trưng thị giác
và nhạy cảm với thứ tự thời gian.

Khi phá vỡ sự tương ứng giữa video và văn bản,
chất lượng dịch suy giảm rõ rệt.

## 9. Giới hạn của thí nghiệm

- Mới đánh giá trên Validation.
- Shuffled sử dụng một hoán vị với seed 42.
- Zero và Reversed có thể tạo đầu vào khác phân phối
  dữ liệu huấn luyện.
- Chưa xác định riêng đóng góp của từng lớp Encoder.
- BLEU và ROUGE-L chưa phản ánh đầy đủ ngữ nghĩa.
- Chưa thực hiện đánh giá thủ công bởi chuyên gia
  ngôn ngữ ký hiệu.

## 10. Câu hỏi bảo vệ

### Làm thế nào chứng minh mô hình khai thác hình ảnh?

Khi đưa đặc trưng I3D về 0, BLEU-4 giảm 78.53%
và số dự đoán khác nhau giảm từ 1.646 xuống 33.

### Làm thế nào kiểm tra vai trò thứ tự thời gian?

Nhóm đảo ngược chuỗi đặc trưng hợp lệ.
BLEU-4 giảm 41.49% và 96.44% câu dự đoán thay đổi.

### Tại sao Zero I3D vẫn sinh được văn bản?

Decoder đã học được các quy luật ngôn ngữ.
Mô hình cũng vẫn nhận thông tin độ dài và vị trí.

### Tại sao Zero có BLEU cao hơn Shuffled?

Đầu vào bằng 0 có thể khiến mô hình sinh những câu
phổ biến và trùng một số cụm từ với tham chiếu.

Shuffled đưa vào dự đoán gắn với nội dung video khác.

Đây là một cách giải thích có thể kiểm chứng thêm
bằng phân tích tần suất và lỗi ngữ nghĩa.

### Có thể kết luận mô hình đã hiểu ngôn ngữ ký hiệu chưa?

Các thí nghiệm chứng minh sự phụ thuộc của đầu ra
vào đặc trưng thị giác trong phạm vi khảo sát.
Khả năng hiểu ngữ nghĩa vẫn cần đánh giá sâu hơn.
