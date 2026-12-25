# 04 · Transformer Encoder và cách tính tham số

**Câu cần nhớ.** Conv1D tổng hợp thông tin lân cận. Self-attention cho phép một vị trí tham khảo mọi vị trí hợp lệ trong đoạn để hiểu ngữ cảnh.

## Giải thích Q, K, V trên bảng

Giả sử cần cập nhật biểu diễn ở bước thứ 9. Query của bước 9 được so với key của từng bước hợp lệ. Sau softmax, các trọng số dùng để cộng có trọng số các vector value.

$$
Attention(Q,K,V) = softmax(QK^T / \sqrt{d_k} + M)V
$$

- **Query** biểu diễn thông tin vị trí đang cần tìm. **Key** là thông tin dùng để so khớp. **Value** chứa nội dung được tổng hợp. Ba ma trận được chiếu từ cùng chuỗi khi dùng self-attention.
- Trong công thức, M bằng 0 ở vị trí hợp lệ và âm vô cùng ở vị trí bị che. Trong mã dùng mask boolean của `nn.TransformerEncoder`. True tương ứng vị trí bị che.
- Mỗi head có `256 / 4 = 64` chiều. Chia tích vô hướng cho `√64 = 8` để hạn chế logits quá lớn khiến softmax gần bão hòa. Sau đó ghép bốn head và chiếu kết quả về 256 chiều.
- Nhiều head cho phép học các quan hệ khác nhau. Chưa có phân tích nào cho phép gán cố định một head cho tay trái, tay phải hay nét mặt.

## Bên trong một lớp Pre-LayerNorm

1. `u = x + Dropout(SelfAttention(LayerNorm(x)))`.
2. `y = u + Dropout(FFN(LayerNorm(u)))`.

Residual giữ đường truyền thông tin và gradient trực tiếp. LayerNorm chuẩn hóa trên các chiều đặc trưng của từng bước. FFN áp dụng cùng mạng `256 → 1024 → 256` với GELU tại mỗi vị trí. Attention trộn thông tin giữa các bước, còn FFN biến đổi đặc trưng trong từng bước. Mô hình xếp 4 lớp, thêm LayerNorm cuối và đặt đầu ra padding về 0.

Encoder dùng ngữ cảnh hai chiều vì đầu vào là cả đoạn video. Muốn hỗ trợ dịch trực tuyến, cần giới hạn lượng thông tin tương lai và đo độ trễ.

## Tính lại 3.817.216 tham số

Với `D = 256` và `F = 1024`, mỗi Linear có số trọng số bằng đầu vào nhân đầu ra, cộng bias nếu có. Mỗi LayerNorm có D hệ số nhân và D hệ số dịch.

| Thành phần | Phép tính | Tham số |
| --- | --- | ---: |
| Projection và LayerNorm | 1024 × D + D + 2D | 262.912 |
| Hai Conv1D và LayerNorm | 2 × (3D² + D + 2D) | 394.752 |
| Q, K, V và chiếu đầu ra mỗi lớp | 4 × (D² + D) | 263.168 |
| FFN mỗi lớp | DF + F + FD + D | 525.568 |
| Hai LayerNorm mỗi lớp | 4D | 1.024 |
| Tổng một lớp Transformer | 263.168 + 525.568 + 1.024 | 789.760 |
| Tổng Encoder gồm frontend | 657.664 + 4 × 789.760 + 512 | **3.817.216** |

**Câu hỏi gài.** Giảm từ 512 còn 128 bước có nhanh gấp 16 lần không? Số cặp vị trí trên một head giảm từ 262.144 còn 16.384, tức 16 lần. Chi phí chiếu, FFN, I/O và kernel cũng ảnh hưởng thời gian chạy. Muốn kết luận về tốc độ phải đo trên cùng phần cứng.

[Cấu hình Encoder](../../configs/model/encoder.yaml) · [SignEncoder](../../src/sign_to_speech/models/encoders/sign_encoder.py) · [Các kiểm thử](../../tests/test_sign_encoder.py)

[Quay lại mục lục ôn bảo vệ](README.md)
