# 12. Checkpoint, Resume Training và Early Stopping

## 1. Checkpoint

Checkpoint là bản lưu trạng thái của quá trình huấn luyện
tại một thời điểm xác định.

Dự án lưu checkpoint sau epoch để hỗ trợ khôi phục
quá trình huấn luyện khi bị gián đoạn.

## 2. Các thành phần được lưu

- Model state dictionary.
- Optimizer state dictionary.
- Learning rate scheduler.
- Gradient scaler.
- Epoch và global step.
- Early stopping state.
- Random number generator state.
- Training configuration.
- Training history.
- Tokenizer SHA256.

## 3. Chiến lược lưu checkpoint

### best.pt

Lưu mô hình có kết quả validation tốt nhất.

Được sử dụng khi đánh giá và triển khai inference.

### last.pt

Lưu trạng thái huấn luyện gần nhất.

Được sử dụng khi tiếp tục huấn luyện.

### Periodic checkpoint

Lưu dự phòng theo từng epoch.

Dự án giữ lại hai checkpoint định kỳ gần nhất.

## 4. Atomic Save

Checkpoint được ghi vào tệp tạm trước khi thay thế
tệp chính nhằm hạn chế nguy cơ hỏng checkpoint
khi quá trình ghi bị gián đoạn.

## 5. Early Stopping

Early Stopping là kỹ thuật dừng huấn luyện khi metric
trên tập validation không còn cải thiện đáng kể.

Cấu hình dự án:

- Monitor: Validation Loss.
- Mode: Min.
- Patience: 5.
- Min delta: 0.0001.

## 6. Câu hỏi bảo vệ

### Tại sao không chỉ lưu trọng số mô hình?

Do AdamW lưu thêm trạng thái moment bậc nhất
và moment bậc hai.

Nếu mất trạng thái optimizer, quá trình cập nhật
trọng số sau khi khôi phục có thể thay đổi.

### Tại sao cần lưu scheduler?

Để tiếp tục đúng tiến trình learning rate thay vì
khởi động lại warmup và cosine decay.

### Tại sao cần lưu Early Stopping?

Để bảo toàn số lần validation không cải thiện
khi tiếp tục huấn luyện.

### Tại sao sử dụng Validation Loss để chọn checkpoint?

Validation Loss phản ánh sai số dự đoán token
trên dữ liệu không được dùng để cập nhật trọng số.

BLEU và ROUGE-L được sử dụng bổ sung để đánh giá
chất lượng câu dịch tự sinh.

### Tại sao không sử dụng tập test để chọn mô hình?

Việc sử dụng tập test để lựa chọn checkpoint
có thể gây thiên lệch kết quả đánh giá cuối cùng.

### Resume Training có đảm bảo kết quả giống hoàn toàn?

Không phải trong mọi trường hợp.

Sự khác biệt phần cứng, phép toán GPU, phiên bản
thư viện và trạng thái DataLoader worker có thể
ảnh hưởng đến khả năng tái lập kết quả.
