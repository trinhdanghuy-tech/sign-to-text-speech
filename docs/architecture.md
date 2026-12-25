# Kiến trúc và dữ liệu

[Trang chính](../README.md) · [Thực nghiệm](experiments.md)

**Đơn vị dự đoán là một câu.** Đầu vào là một đoạn ASL liên tục. Đầu ra mục tiêu gồm văn bản tiếng Anh và âm thanh cùng nội dung. Sơ đồ mô tả kiến trúc đề xuất. Tại bước 6.6, nhóm đã kiểm tra Encoder và embedding văn bản trên 32 mẫu I3D. Xem [tài liệu ôn bảo vệ](defense/README.md) để phân biệt kết quả đã đo với kế hoạch giải mã.

```mermaid
flowchart TD
    A[Đoạn ký hiệu ASL] --> B[Chuẩn hóa đặc trưng]
    B --> C[1D-CNN và Transformer Encoder]
    C -->|Henc| D[Text Decoder]
    D --> E[Câu tiếng Anh]
    C -->|Henc| F[Unit Decoder]
    D -->|Htext| F
    F --> G[Speech units]
    G --> H[Unit HiFi-GAN]
    H --> I[Giọng nói tiếng Anh]
```

## Hai lượt giải mã

1. **Text Decoder** dùng biểu diễn chuyển động `Henc` để sinh chuỗi token tiếng Anh. Giữ lại trạng thái ẩn `Htext` của từng bước cho lượt tiếp theo.
2. **Unit Decoder** dùng cross-attention với `Henc` và `Htext` để dự đoán mã âm thanh. Vocoder tương thích với bảng mã sẽ tái tạo sóng âm.

Khi đánh giá, lượt hai dùng thông tin từ câu **mô hình tự sinh**. Nếu cấp câu tham chiếu để phân tích lỗi, ghi riêng thí nghiệm đó. Nếu demo tạm dùng TTS đọc câu dự đoán, ghi rõ đây là đường nối tầng.

## Kiểm tra nguồn dữ liệu trước khi viết DataLoader

Nguồn dự kiến là [How2Sign I3D và MediaPipe trên Kaggle](https://www.kaggle.com/datasets/rabeyaakter23/how2sign-i3d-features-mediapipe-features). Đối chiếu [How2Sign gốc](https://how2sign.github.io/) khi kiểm tra ID, thời gian và điều kiện sử dụng. Nội dung chi tiết của bản Kaggle cần được xác minh bằng dữ liệu thật.

| Kiểm tra | Bằng chứng cần ghi |
| --- | --- |
| Ghép nhãn | Một ID có đường dẫn đặc trưng và câu tương ứng. Ghi số ID trùng, thiếu hoặc ghép nhiều dòng. |
| Đặc trưng | Tên khóa, định dạng, dtype, shape, trục thời gian và tỉ lệ giá trị thiếu của từng loại. |
| Chia tập | Số mẫu mỗi tập, ID giao nhau và nguy cơ cùng video nguồn lọt qua nhiều tập. |
| Âm thanh | Có audio hoặc speech units cùng ID không? Nếu có, ghi nguồn, tần số lấy mẫu hoặc bộ mã đã dùng. |
| Khả năng chạy webcam | Kiểm tra thứ tự điểm, hướng ảnh, chuẩn hóa và tốc độ lấy mẫu có thể tái tạo khi suy luận. |

Nếu chỉ có đặc trưng và câu, nhóm có thể huấn luyện nhánh văn bản. Để huấn luyện nhánh âm thanh cần có nhãn tương ứng. Khi dùng giọng tổng hợp, xác nhận thay đổi với giảng viên và tách rõ nguồn nhãn trong báo cáo.

## Quy ước trao đổi dữ liệu đề xuất

| Trường | Dạng | Ý nghĩa |
| --- | --- | --- |
| `sample_id` | Chuỗi | ID dùng để nối các nguồn và truy vết lỗi |
| `features` | `[B, T, D]` | Đặc trưng sau tiền xử lý và padding |
| `feature_lengths` | `[B]` | Số bước hợp lệ của từng mẫu trước padding |
| `text_ids` | `[B, L]` | Token câu đích, có ký hiệu bắt đầu và kết thúc |
| `unit_ids` | `[B, U]` | Mã âm thanh khi có nhãn hợp lệ |

`B` là số mẫu trong batch. `T`, `L` và `U` lần lượt là độ dài chuỗi hình ảnh, văn bản và âm thanh đã đệm. `D` phụ thuộc đặc trưng thực tế. Sau khi CNN giảm chiều thời gian, tính lại độ dài cho mask của encoder. Loại PAD khỏi loss và ghi rõ chiều mà mask áp dụng.

Trước khi chạy dài, kiểm tra một batch có độ dài khác nhau, thử học thuộc một nhóm mẫu nhỏ và thử nạp lại checkpoint. Giữ kết quả kiểm tra kỹ thuật riêng với kết quả đánh giá bản dịch.
