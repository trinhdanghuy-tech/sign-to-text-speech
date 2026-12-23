# Nhật ký thực nghiệm · <mã lần chạy>

**Người phụ trách** · …

**Ngày và trạng thái** · …

**Câu hỏi cần kiểm chứng** · …

**Thay đổi so với lượt trước** · …

## Thông tin để chạy lại

| Mục | Giá trị |
| --- | --- |
| Commit và phiên bản notebook | |
| Dữ liệu, revision, loại đặc trưng | |
| Số mẫu train / validation / test sau lọc | |
| Mẫu bị loại, kiểm tra trùng ID | |
| Shape, chuẩn hóa, padding và mask | |
| Tokenizer, nguồn audio, HuBERT, K-Means, vocoder | |
| Thiết bị, Python, PyTorch, CUDA | |
| File cấu hình, seed, batch, epoch, LR, alpha | |
| Lệnh hoặc thứ tự các ô cần chạy | |
| Tiêu chí chọn checkpoint và epoch được chọn | |
| Đường dẫn checkpoint, log và kết quả đã lưu | |

## Kết quả

| Tập | Số câu | BLEU-4 | ROUGE-L | ASR-BLEU | Độ trễ |
| --- | --- | --- | --- | --- | --- |
| Validation | | Chưa đo | Chưa đo | Chưa đo | Chưa đo |
| Test | | Chưa đo | Chưa đo | Chưa đo | Chưa đo |

Ghi phiên bản công cụ, thang điểm, cấu hình giải mã và cách đo độ trễ.

## Phân tích và quyết định

- ID mẫu đáng chú ý, dự đoán và loại lỗi
- Cách kiểm tra checkpoint sau khi nạp lại
- Kết luận dựa trên số liệu
- Hạn chế và việc cần thử tiếp
