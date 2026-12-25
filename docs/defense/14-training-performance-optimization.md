# 14 · Tối ưu tốc độ huấn luyện How2Sign

**Kết quả chính.** Trên một Tesla T4, thời gian train và validation trung bình của epoch 2–3 là **154,31 giây**. Cả hai epoch đều đạt mục tiêu dưới 180 giây khi dữ liệu đã nằm trong RAM. Toàn bộ lần chạy hai epoch mất 7,19 phút, tương đương 3 phút 36 giây mỗi epoch nếu chia đều chi phí khởi động.

## Đo từ đâu đến đâu?

Trainer bắt đầu tính `epoch_seconds` trước vòng train, kết thúc sau validation và đồng bộ CUDA, trước khi ghi checkpoint. Mỗi epoch có 30.320 mẫu train, 1.713 mẫu validation và 474 lần cập nhật AdamW thành công. Batch size 32, tích lũy gradient qua hai batch, FP16 và 8.026.624 tham số được giữ nguyên.

| Epoch | Nguồn I3D | Train + validation (giây) | Val loss | Token đúng trên val (%) | BLEU-4 | ROUGE-L | EOS (%) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | Đọc từng tệp | 1.247,38 | 5,7881 | 19,69 | 1,2467 | 13,8457 | 99,47 |
| 2 | RAM | 166,18 | 5,2801 | 23,23 | 1,4065 | 14,3600 | 92,59 |
| 3 | RAM | 142,45 | 5,0217 | 25,48 | 1,9335 | 15,0454 | 93,46 |

### Thời gian train và validation theo epoch

Mỗi khối tương ứng khoảng 30 giây. Số bên phải lấy từ log.

```text
Epoch 1  ██████████████████████████████████████████  20 phút 47 giây
Epoch 2  ██████                                       2 phút 46 giây
Epoch 3  █████                                        2 phút 22 giây
```

## Vì sao nhanh hơn?

Trước đây Dataset mở từng tệp I3D và xử lý lại khi mẫu được gọi. Bản chạy sau dùng 8 luồng đọc tệp, kiểm tra dữ liệu và lấy mẫu theo thời gian một lần. DataLoader lấy tensor đã xử lý từ RAM với `num_workers=0`. Việc dựng cache mất 99,32 giây cho train và 8,41 giây cho validation. Cache dùng 9,578 + 0,559 = **10,137 GiB** cho tensor đặc trưng và token. Tổng RAM của phiên còn bao gồm các tiến trình, đối tượng Python và bộ nhớ tạm.

Chỉ lưu đặc trưng bằng FP16 khi chuyển ngược về FP32 khớp từng giá trị theo `np.array_equal`. Khi lấy mẫu, đặc trưng được trả về dưới dạng FP32. Cách lưu này độc lập với việc dùng AMP trong mô hình. Cache tồn tại trong tiến trình huấn luyện và được tạo lại khi chạy tiến trình mới. Chính sách này phù hợp với phép lấy mẫu xác định hiện tại. Nếu thêm tăng cường dữ liệu ngẫu nhiên, nên thực hiện phần ngẫu nhiên sau khi đọc cache.

## Câu hỏi khi bảo vệ

**Có thể nói nhanh hơn 10 lần không?** Con số 9,97 lần so sánh throughput trên hai benchmark ngắn. Với các epoch đầy đủ, lấy 1.247,38 chia cho trung bình 166,18 và 142,45 cho tỷ số **8,08 lần**. Hai lần chạy khác epoch, cách cấp dữ liệu và độ dài câu sinh. Muốn tách riêng tác động của cache, cần chạy lặp từ cùng checkpoint với cùng thứ tự batch và đo riêng chi phí tạo cache.

**Cache có giúp dịch tốt hơn không?** Chưa thể kết luận. Mô hình học thêm 948 bước sau epoch 1. BLEU-4 và ROUGE-L tăng trong khi BLEU-1 giảm. Ở epoch 3 chỉ 1/1.713 câu khớp hoàn toàn và 112 câu chưa sinh EOS. Cần xem thêm lỗi lặp và mức độ phù hợp với nội dung ký hiệu.

**Tại sao dừng ở epoch 3?** Lần chạy đặt giới hạn thủ công. Bộ đếm dừng sớm vẫn bằng 0. Tại bước 1.422, warmup hoàn tất và learning rate đạt 0,0003. Dùng `last.pt` của epoch 3 để tiếp tục từ epoch 4 với cùng một GPU hiển thị.

## Dấu vết thực nghiệm

- Mã huấn luyện gốc ở commit `ea719bf`, bổ sung script cache trong Notebook 03.
- Run ID `20261225-164938-299804`, thư mục chạy cache `20261225-172207-277288`.
- Số liệu lấy từ các bản tổng kết epoch và thời gian chạy script trên Kaggle. Tập test chưa được dùng để chọn checkpoint.
