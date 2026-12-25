# 01 · Bài toán và hai lượt giải mã

**Câu cần nhớ.** Video và câu đích có độ dài khác nhau. Mô hình cần học cách diễn đạt ý của cả đoạn ASL bằng tiếng Anh.

## Vì sao không phân loại từng ký hiệu rồi nối lại?

Bài toán phân loại một ký hiệu riêng lẻ thường cho một nhãn trên một đoạn đã tách sẵn. Ở đây, mỗi mẫu có một chuỗi đặc trưng đi kèm một bản dịch. Dữ liệu đang dùng không chỉ rõ token tiếng Anh nào ứng với từng bước I3D. Trật tự và cách diễn đạt giữa hai ngôn ngữ cũng có thể khác nhau.

Ví dụ trong manifest, bản dịch `Hi!` đi với `metadata_length = 164`. Con số này không cho biết có 164 ký hiệu. Đó là thông tin độ dài của chuỗi nguồn. Mô hình phải sinh một câu đích ngắn từ nhiều bước nguồn.

## Vẽ sơ đồ trên bảng

```mermaid
flowchart TD
    A["Đặc trưng I3D"] --> B["Encoder · Henc"]
    B --> C["Lượt 1 · Text Decoder"]
    C --> D["Câu tiếng Anh"]
    C -->|Htext| E["Lượt 2 · Unit Decoder"]
    B --> E
    E --> F["Chuỗi mã âm thanh"]
    F --> G["Vocoder → Sóng âm"]
```

- **Henc** lưu ngữ cảnh theo thời gian của video. Mốc hiện tại đã chạy được phần này.
- **Htext** là trạng thái ẩn theo từng bước giải mã văn bản. Vector này giàu thông tin hơn một ID rời rạc. Chỉ sau khi chạy Text Decoder mới có Htext.
- **Speech unit** là chỉ số của một cụm biểu diễn âm thanh trong một bảng mã. ID của BPE và ID của speech unit thuộc hai hệ mã khác nhau.
- **Vocoder** cần tương thích với bảng mã, cách biểu diễn thời lượng và tần số lấy mẫu để tái tạo âm thanh.

## Hai lượt và đa nhiệm khác nhau ở đâu?

Hai lượt mô tả luồng thông tin. Lượt hai được thiết kế để sử dụng kết quả trung gian của lượt một. Đa nhiệm mô tả cách huấn luyện các phần dùng chung. Một phương án là tối ưu tổng có trọng số

$$
L = α L_{text} + (1-α)L_{unit}.
$$

Ở đây α tăng thì trọng số của nhánh văn bản tăng. Cần lấy trung bình từng loss trên các vị trí hợp lệ của từng nhánh, vì chuỗi đơn vị âm thanh có thể dài hơn chuỗi chữ. Chọn α trên validation và ghi lại quy ước. Chưa có α tối ưu từ thực nghiệm.

**Nếu hỏi lượt hai có chắc tốt hơn TTS không?** Chưa có bằng chứng. Có thể so sánh hệ dùng Henc và Htext với hệ chỉ đọc câu dự đoán, giữ cùng tập đánh giá. Để đo riêng đóng góp của Henc, so sánh hai Unit Decoder có và không có kết nối trực tiếp tới Henc trong cùng điều kiện.

## Điều kiện để tuyên bố chạy trọn hệ thống

Bản dữ liệu Kaggle đang dùng có đặc trưng và bản dịch. Nhóm chưa có nhãn speech unit ghép cặp. Nếu tạo âm thanh từ bản dịch bằng TTS để huấn luyện, cần công bố nguồn nhãn tổng hợp. Khi đánh giá đầu cuối, lượt hai phải dùng câu do mô hình sinh. Nếu demo chỉ đọc câu dự đoán bằng TTS, hãy gọi đúng là hệ dịch nối tiếp TTS.

[Kiến trúc đề xuất](../architecture.md) · [Cấu hình nguồn](../../configs/data/how2sign.yaml)

[Quay lại mục lục ôn bảo vệ](README.md)
