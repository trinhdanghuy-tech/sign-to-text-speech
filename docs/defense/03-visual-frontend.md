# 03 · Từ đặc trưng I3D đến đầu vào Transformer

**Câu cần nhớ.** 1.024 là số đặc trưng tại mỗi bước. 512 là giới hạn số bước nguồn sau tiền xử lý. 256 là chiều biểu diễn bên trong mô hình.

## Theo một mẫu thật qua từng phép biến đổi

Mẫu train `--7E2sU6zP4_10-5-rgb_front` có độ dài metadata 336 nhưng tệp I3D là `[337, 1024]`. Trong 32 mẫu đã kiểm tra, 14 mẫu có độ dài khác metadata. Dùng kích thước thực của mảng sau xử lý để tạo mask. Chưa xác định nguyên nhân từng chênh lệch.

| Bước | Phần hợp lệ của mẫu | Ý nghĩa |
| --- | --- | --- |
| Đọc tệp I3D | 337 × 1.024 | Mỗi hàng là đặc trưng theo thời gian |
| Linear + LayerNorm + Dropout | 337 × 256 | Chiếu từng bước bằng cùng một ma trận |
| Conv1D thứ nhất | 169 × 256 | Học mẫu chuyển động cục bộ |
| Conv1D thứ hai | 85 × 256 | Rút ngắn chuỗi thêm một lần |
| Cộng mã vị trí | 85 × 256 | Cung cấp thông tin thứ tự |
| Ghép với mẫu dài 512 bước | 85 vị trí hợp lệ trong 128 | Mask che 43 vị trí còn lại |

I3D là mạng tích chập 3D học đặc trưng không gian và thời gian. Nhóm dùng file đặc trưng được trích sẵn. Một bước I3D không mặc nhiên tương ứng với một frame gốc. Muốn nhận video webcam phải tái tạo đúng cách trích đặc trưng, bao gồm mô hình, trọng số và tiền xử lý.

## Hai lần giảm độ dài phục vụ hai mục đích

1. **Lấy mẫu đều trước khi ghép batch.** Với chuỗi dài hơn 512, chọn các chỉ số trải đều trên toàn đoạn để còn thấy cả phần cuối. Chuỗi ngắn giữ nguyên. Không có tham số học được.
2. **Tích chập trong mô hình.** Hai Conv1D có trọng số học được, mỗi lớp dùng kernel 3, stride 2, padding 1. Mỗi lớp có LayerNorm, GELU và dropout. Hai lớp liên tiếp có vùng tiếp nhận tối đa 7 bước trên chuỗi đã lấy mẫu.

Công thức khi dilation bằng 1 là `L_out = floor((L + 2p − k)/s) + 1`. Thay số được `ceil(L/2)` mỗi lớp, sau hai lớp là `ceil(L/4)` hay `(L + 3) // 4`.

**Tự tính nhanh.** 34 → 17 → 9. Với 1.925 bước, lấy mẫu còn 512 rồi tích chập 512 → 256 → 128. Giảm quá nhiều có thể làm mất cử động ngắn. Cần so sánh chất lượng dịch khi thay đổi mức giảm mẫu.

## Vì sao cần mã vị trí?

Self-attention thuần túy không tự gắn chỉ số thời gian tuyệt đối. Ở vị trí `p`, cặp chiều `2i` và `2i+1` lần lượt nhận sin và cos của `p / 10000^(2i/D)`. Các tần số khác nhau giúp biểu diễn vị trí ở nhiều thang. Khi `p = 0`, vector bắt đầu bằng `[0, 1, 0, 1, …]`. Bảng này là buffer, có 0 tham số học được.

Sau mỗi tích chập cần tính lại mask và đưa padding về 0. Nếu bỏ qua, giá trị sinh ra ở vùng đệm của lớp trước có thể lọt vào cửa sổ tích chập ở biên của lớp sau.

[Đọc và lấy mẫu](../../src/sign_to_speech/preprocessing/feature_processor.py) · [Visual Frontend](../../src/sign_to_speech/models/layers/visual_frontend.py) · [Conv1D](../../src/sign_to_speech/models/layers/temporal_subsampling.py) · [Mã vị trí](../../src/sign_to_speech/models/layers/positional_encoding.py)

[Quay lại mục lục ôn bảo vệ](README.md)
