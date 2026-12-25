# 09 · Cross entropy và bước cập nhật đầu tiên

**Cách trình bày trong 20 giây.** Nhóm kiểm tra mô hình 8.026.624 tham số trên 24 mẫu train và 8 mẫu validation. Sau một bước AdamW trên 8 mẫu đầu, loss của chính batch đó giảm từ 9,181879 xuống 8,497757 khi tắt dropout. Kết quả xác nhận mô hình có thể cập nhật trọng số. Khả năng dịch câu mới cần được đánh giá riêng.

## Từ logits đến một số duy nhất

Batch đầu có logits dạng `[8, 35, 4096]`. Mỗi vị trí dự đoán một phân phối trên 4.096 token. Trong 280 vị trí có 133 nhãn hợp lệ và 147 nhãn PAD. Với cross entropy mặc định, không gán trọng số lớp và không làm mượt nhãn, ta lấy trung bình âm log xác suất của 133 token đúng.

$$
L = -\frac{1}{N}\sum_{(b,t): y_{bt}\ne 0}\log p_\theta(y_{bt}\mid y_{b,<t},X_b)
$$

Đưa logits thô vào `cross_entropy` sau khi chuyển trục thành `[B, V, L]`. Nhãn có dạng `[B, L]`. Dùng `ignore_index=0` để bỏ nhãn PAD. EOS vẫn góp vào loss vì mô hình cần học khi nào kết thúc. Bỏ nhãn PAD khác với loại lớp PAD khỏi mẫu số softmax.

## Vì sao có ba giá trị loss?

| Lần đo trên batch đầu | Loss | Điều kiện |
| --- | ---: | --- |
| Trước cập nhật | 9,181879 | eval, tắt dropout |
| Tính gradient | 9,154536 | train, bật dropout |
| Sau cập nhật | 8,497757 | eval, tắt dropout |

Hai lần eval dùng cùng dữ liệu và cùng chế độ. Chênh lệch là −0,684122. Lần train có dropout nên không dùng làm mốc so sánh. Cả ba lần đều cấp tiền tố đúng theo teacher forcing. Mức giảm loss không chuyển thành phần trăm dịch đúng.

## Bằng chứng về cập nhật trọng số

- AdamW dùng learning rate 0,0001 và weight decay 0,01. Norm gradient trước clipping là 5,583496. Ngưỡng 1,0 giới hạn norm chung của gradient trước bước AdamW, không giới hạn trực tiếp độ dài bước cập nhật.
- Norm chênh lệch của ma trận chiếu đầu Encoder là 0,051180 và của bảng embedding Decoder là 0,101996. Đây là hai ma trận được kiểm tra, không phải norm thay đổi của toàn bộ hai khối.
- Ba batch train đều chạy backward nhưng chỉ batch đầu gọi `optimizer.step()`. Batch validation có 197 token hợp lệ, loss 8,824263 và không tính gradient. Đó là 8 mẫu chọn theo độ dài, chưa đại diện cho toàn bộ 1.713 mẫu validation.
- Trọng số FP32 chiếm 30,619 MiB. Đỉnh bộ nhớ cấp phát trong bài kiểm tra là 268,42 MiB trên RTX 3050. Ngoài trọng số còn có gradient, activation và trạng thái optimizer. Không cộng thêm 304 MiB reserved vì vùng đã đặt trước bao gồm bộ nhớ đang cấp phát.

## Kiểm tra hàm loss ở bước 6.9

Với logits đều, mỗi token nhận xác suất 1/4.096. Loss lý thuyết là ln(4.096) ≈ 8,317766, khớp kết quả GPU. Trong bài kiểm tra riêng có đáp án đặt trước, mô hình giả lập đoán đúng 5/7 token hợp lệ. **71,4286% là kết quả kiểm tra cách đếm**, không dùng để báo cáo độ chính xác dịch How2Sign.

Với nhãn PAD, gradient tại các vị trí bị bỏ qua bằng 0. Batch toàn PAD trả về 0 token và loss bằng 0. Trainer cần bỏ qua bước cập nhật batch đó vì AdamW vẫn có thể thay đổi trọng số do moment hoặc weight decay.

Khi thử các hệ số 0, 0,05, 0,1 và 0,2, loss khớp phép tính đối chứng trên các vị trí hợp lệ trong sai số số học. Mức 0,1 cho 1,735516 so với 1,735515. Phép thử xác nhận cách xử lý padding, chưa chọn được hệ số tối ưu.

## Nếu hỏi về label smoothing ở lần cập nhật đầu tiên

Lần chạy này dùng nhãn cứng. Label smoothing trộn phân phối tập trung vào nhãn đúng với một phần phân phối đều để hạn chế dự đoán quá tự tin. Nếu dùng, cần ghi hệ số và cách xử lý lớp PAD. Khi so sánh các cấu hình nên đo thêm loss không smoothing theo cùng quy ước. Để tính loss trung bình theo token trên cả tập, cộng tổng loss rồi chia tổng số nhãn hợp lệ.

[Mã mô hình](../../src/sign_to_speech/models/sign_to_text.py) · [Đánh giá](07-evaluation.md) · [Mục lục](README.md)
