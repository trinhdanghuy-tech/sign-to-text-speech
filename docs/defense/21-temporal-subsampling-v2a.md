# 21. Temporal Subsampling V2-A

## 1. Động lực nghiên cứu

Phiên bản Baseline V1 sử dụng hai lớp Conv1D
với stride bằng 2 ở mỗi lớp.

Chuỗi đặc trưng sau Temporal Subsampling có
độ dài xấp xỉ một phần tư đầu vào.

Trong Visual Feature Ablation Study của V1,
việc đảo ngược thứ tự thời gian khiến BLEU-4
giảm từ 7.0445 xuống 4.1219, tương ứng 41.49%.

Kết quả cho thấy mô hình nhạy cảm với thứ tự
chuyển động của chuỗi đặc trưng.

Nhóm đặt ra giả thuyết rằng việc giữ lại nhiều
vị trí thời gian hơn có thể cải thiện khả năng
biểu diễn chuyển động và chất lượng dịch.

Giả thuyết này cần được kiểm chứng bằng thực nghiệm.

## 2. Mục tiêu

- Giảm mức độ nén chuỗi thời gian.
- Giữ lại nhiều thông tin chuyển động hơn.
- Giữ nguyên số lượng tham số mô hình.
- Duy trì khả năng tương thích với cấu hình V1.
- Đánh giá sự cân bằng giữa chất lượng và tài nguyên.

## 3. Temporal Subsampling

Temporal Subsampling là quá trình giảm số bước
thời gian của chuỗi đặc trưng đầu vào.

Tác dụng:

- Giảm chi phí tính toán Self-Attention.
- Giảm mức sử dụng bộ nhớ.
- Tổng hợp thông tin cục bộ giữa các bước thời gian.
- Hạn chế sự dư thừa giữa các đặc trưng liên tiếp.

Hạn chế:

- Có thể làm mất thông tin chuyển động ngắn.
- Có thể ảnh hưởng đến khả năng phân biệt
  những ký hiệu có chuyển động gần giống nhau.

## 4. Công thức Conv1D

Công thức tổng quát:

$$
L_{out} =
\left\lfloor
\frac{L_{in}+2P-D(K-1)-1}{S}+1
\right\rfloor
$$

Trong đó:

- L_in là độ dài đầu vào.
- L_out là độ dài đầu ra.
- P là padding.
- D là dilation.
- K là kernel size.
- S là stride.

Dự án sử dụng:

- Kernel size bằng 3.
- Padding bằng 1.
- Dilation bằng 1.

Công thức được rút gọn thành:

$$
L_{out}=\left\lceil\frac{L_{in}}{S}\right\rceil
$$

## 5. So sánh kiến trúc

| Thành phần         |        V1 |      V2-A |
| ------------------ | --------: | --------: |
| Input dimension    |      1024 |      1024 |
| Model dimension    |       256 |       256 |
| Conv1D layers      |         2 |         2 |
| Kernel size        |         3 |         3 |
| Padding            |         1 |         1 |
| Stride lớp 1       |         2 |         2 |
| Stride lớp 2       |         2 |         1 |
| Temporal reduction |         4 |         2 |
| Encoder layers     |         4 |         4 |
| Decoder layers     |         3 |         3 |
| Attention heads    |         4 |         4 |
| Parameters         | 8.026.624 | 8.026.624 |

### V1

$$
L_{V1}=\left\lceil\frac{T}{4}\right\rceil
$$

### V2-A

$$
L_{V2A}=\left\lceil\frac{T}{2}\right\rceil
$$

### Ví dụ

| Input |  V1 | V2-A |
| ----: | --: | ---: |
|     1 |   1 |    1 |
|    34 |   9 |   17 |
|    61 |  16 |   31 |
|   128 |  32 |   64 |
|   337 |  85 |  169 |
|   511 | 128 |  256 |
|   512 | 128 |  256 |

## 6. Tại sao số lượng tham số giữ nguyên?

Số tham số của Conv1D có bias và groups bằng 1:

$$
Parameters=C_{out}(C_{in}K+1)
$$

Với cấu hình của dự án:

$$
256(256\times3+1)=196864
$$

Mỗi lớp Conv1D có 196.864 tham số.

Stride quyết định khoảng dịch chuyển của kernel.
Stride không làm thay đổi kích thước tensor trọng số.

## 7. Chi phí tính toán

Thành phần tính toán tương tác giữa các vị trí
trong Self-Attention có độ phức tạp:

$$
O(T^2d)
$$

Khi độ dài Encoder tăng từ 128 lên 256:

$$
\frac{256^2}{128^2}=4
$$

Số phần tử trong ma trận attention lý thuyết
tăng gấp bốn lần.

Tổng thời gian huấn luyện và mức sử dụng VRAM
còn phụ thuộc vào implementation attention,
Decoder, optimizer và độ dài thực tế của batch.

## 8. Cập nhật Padding Mask

Độ dài chuỗi được tính lại sau mỗi lớp Conv1D
theo stride thực tế của lớp đó.

Quy trình:

1. Loại bỏ ảnh hưởng của padding đầu vào.
2. Tính độ dài đầu ra của Conv1D.
3. Thực hiện tích chập.
4. Áp dụng LayerNorm, GELU và Dropout.
5. Tạo lại padding mask.
6. Đặt các vị trí padding về 0.

Quá trình này giúp hạn chế việc thông tin padding
lan truyền sang các vị trí hợp lệ.

## 9. Khả năng tương thích ngược

V1 sử dụng:

```yaml
stride: 2
```

V2-A sử dụng:

```yaml
stride: [2, 1]
```

Implementation mới hỗ trợ cả hai cấu hình.

Cấu hình stride bằng 2 tương đương với danh sách
[2, 2] khi sử dụng hai lớp Conv1D.

Unit test kiểm tra sự tương đương bằng cách
sử dụng cùng trọng số và cùng dữ liệu đầu vào.

## 10. Benchmark Encoder trên dữ liệu thật

Môi trường:

- NVIDIA GeForce RTX 3050 Laptop GPU.
- Batch size 8.
- Precision FP32.
- 24 mẫu Train và 8 mẫu Validation.
- Tổng cộng 4 batch.

| Chỉ số                |        V1 |      V2-A |
| --------------------- | --------: | --------: |
| Parameters            | 8.026.624 | 8.026.624 |
| Maximum memory length |       128 |       256 |
| Peak VRAM (MiB)       |    158.54 |    235.73 |
| Forward               |       Đạt |       Đạt |
| Backward              |       Đạt |       Đạt |
| Padding mask          |       Đạt |       Đạt |

Peak VRAM tăng khoảng 48.69%.

Kết quả này được đo khi thực hiện Forward và Backward
qua Encoder với mô hình đã được khởi tạo.

Đây chưa phải benchmark huấn luyện toàn bộ mô hình.

## 11. Smoke Test Training V2-A

### Cấu hình

| Thông số              | Giá trị         |
| --------------------- | --------------- |
| GPU                   | RTX 3050 Laptop |
| Precision             | BF16            |
| Training samples      | 24              |
| Validation samples    | 8               |
| Batch size            | 8               |
| Gradient accumulation | 2               |
| Epochs                | 3               |
| Optimizer steps       | 6               |
| Skipped steps         | 0               |

### Kết quả

| Epoch | Train Loss | Validation Loss |
| ----: | ---------: | --------------: |
|     1 |   8.983828 |        8.250214 |
|     2 |   7.899296 |        8.000229 |
|     3 |   7.629550 |        7.968449 |

Thông tin bổ sung:

- Peak GPU memory đạt 329.90 MiB.
- Thời gian huấn luyện khoảng 2.924 giây.
- Best epoch bằng 3.
- Best validation loss bằng 7.968449.
- Checkpoint được lưu và nạp lại thành công.

### Hiện tượng Empty Prediction

Trong cả ba epoch, mô hình sinh câu rỗng
trên toàn bộ tám mẫu Validation.

Kiểm tra checkpoint epoch 2 và epoch 3
cho thấy Greedy Decoding sinh EOS ngay
tại bước giải mã đầu tiên.

Mô hình mới trải qua sáu lần cập nhật trọng số.

Cần tiếp tục theo dõi hiện tượng này khi
huấn luyện trên toàn bộ dữ liệu.

Smoke Test được sử dụng để đánh giá khả năng
vận hành của pipeline, chưa đủ để kết luận
về chất lượng dịch.

## 12. Thiết kế thí nghiệm chính thức

V2-A sẽ được huấn luyện từ đầu.

Các yếu tố giữ nguyên:

- Dataset và cách chia tập.
- Tokenizer.
- Random seed.
- Số lượng tham số.
- Optimizer.
- Learning rate.
- Learning rate scheduler.
- Batch size.
- Gradient accumulation.
- Dropout.
- Label smoothing.
- Early stopping.
- Cấu hình giải mã khi so sánh.

Yếu tố kiến trúc thay đổi là stride
của lớp Conv1D thứ hai.

## 13. Tiêu chí đánh giá

- Validation Loss.
- Token Accuracy.
- BLEU-1 đến BLEU-4.
- ROUGE-L.
- Exact Match.
- Repeated Trigram Rate.
- Empty Prediction Rate.
- Thời gian huấn luyện.
- Peak GPU memory.
- Chất lượng dịch theo độ dài câu.

Tập Test được giữ riêng cho đánh giá cuối cùng.

## 14. Câu hỏi bảo vệ

### Tại sao chọn stride [2, 1]?

Cấu hình này giữ lại nhiều vị trí thời gian hơn
trong khi vẫn duy trì hai lớp Conv1D
và số lượng tham số của mô hình.

### Tại sao không bỏ luôn một lớp Conv1D?

Việc bỏ một lớp sẽ làm thay đổi cả độ sâu
và số lượng tham số.

Giữ nguyên hai lớp giúp kiểm soát tốt hơn
yếu tố cần khảo sát.

### Tại sao không sử dụng stride [1, 1]?

Độ dài chuỗi có thể tăng lên 512 vị trí,
làm tăng đáng kể chi phí Self-Attention.

Cấu hình [2, 1] là phương án trung gian
để khảo sát trước.

### Tại sao không tiếp tục train từ checkpoint V1?

Checkpoint V1 đã trải qua nhiều lần cập nhật
trọng số với kiến trúc giảm chiều thời gian khác.

Huấn luyện từ đầu giúp so sánh hai cấu hình
trong điều kiện gần tương đương.

### V2-A có chắc chắn tốt hơn V1 không?

Không thể kết luận trước khi hoàn thành
huấn luyện và đánh giá thực nghiệm.

Giữ lại nhiều thông tin thời gian hơn cũng có thể
làm tăng nhiễu hoặc chi phí tính toán.

### Tại sao Smoke Test có BLEU bằng 0?

Mô hình mới được cập nhật sáu bước và sinh EOS
ngay tại bước đầu tiên trên các mẫu Validation.

Cần huấn luyện đầy đủ để đánh giá khả năng dịch.

## 15. Mã nguồn liên quan

- `configs/model/encoder.yaml`
- `configs/model/encoder_v2a.yaml`
- `configs/training/sign_to_text_v2a.yaml`
- `src/sign_to_speech/models/layers/temporal_subsampling.py`
- `tests/test_temporal_subsampling_v2a.py`
- `scripts/train_sign_to_text.py`
