# 10 · AdamW và thử học thuộc một batch How2Sign

**Cách trình bày.** Nhóm cố ý cho mô hình học lặp lại 8 mẫu train để kiểm tra khả năng tối ưu và sinh câu. Sau 50 bước, cả 8 chuỗi sinh từ BOS đều khớp nhãn, kể cả EOS. Kết quả này chưa đo khả năng dịch một video mới.

## Thiết kế thí nghiệm

Thử nghiệm cục bộ ngày 25/12/2026 trên RTX 3050 Laptop. Khởi tạo ngẫu nhiên với seed 42, tạo mô hình trước khi lấy batch đầu tiên từ 24 mẫu train cục bộ. Dùng cùng một batch có 133 nhãn hợp lệ cho mọi lần cập nhật. Không nạp hay lưu checkpoint trong lần chạy này.

- AdamW, learning rate 0,0005, weight decay 0, label smoothing 0, gradient clipping theo norm chung ở ngưỡng 1,0.
- AdamW dùng trung bình trượt của gradient và bình phương gradient để điều chỉnh bước cập nhật. Weight decay tách khỏi gradient của loss. Đặt hệ số này về 0 để giảm tác động của regularization khi thử ghi nhớ.
- Giữ mô hình ở chế độ `eval()` để tắt dropout. PyTorch vẫn tính gradient khi chạy forward ngoài `no_grad()` và `inference_mode()`. Đây là lựa chọn riêng cho bài kiểm tra. Khi train chính thức, dùng `train()` để bật lại dropout.
- Cứ 25 bước, đánh giá hai cách trên cùng batch. Teacher forcing cấp tiền tố đúng. Greedy chỉ nhận đặc trưng và độ dài nguồn, bắt đầu bằng BOS và giới hạn 64 bước. So khớp chính xác chuỗi ID sau khi bỏ PAD, giữ EOS.

| Bước | Cross entropy | Token đúng khi cấp tiền tố | Câu tự sinh khớp hoàn toàn | Có EOS |
| ---: | ------------: | -------------------------: | -------------------------: | -----: |
|    0 |      9,181878 |                      0/133 |                        0/8 |    0/8 |
|   25 |      0,084542 |                    132/133 |                        7/8 |    8/8 |
|   50 |      0,004611 |                    133/133 |                        8/8 |    8/8 |

Ở bước 25, chỉ một token sai cũng đủ làm cả câu không khớp. Khi tự sinh, lỗi còn có thể lan sang các bước tiếp theo. EOS xuất hiện cho biết mô hình biết dừng, chưa xác nhận nội dung đúng. Bước 50 là mốc đầu tiên quan sát được 8/8 theo lịch đo này.

Ví dụ sau 50 bước, mô hình tự sinh đúng “Let me show you what a window is.” và “Look up for me.”. Đỉnh bộ nhớ tensor do PyTorch ghi nhận là 258,01 MiB trong lần chạy thử.

## Tám ID theo thứ tự trong batch

```text
1Yp-xuljnDM_3-8-rgb_front
23LLbhn_Mjg_22-5-rgb_front
c6difzHesqQ_6-8-rgb_front
a6xKFGeHX4A_19-5-rgb_front
-Db1NJJFmVI_2-8-rgb_front
-cv1gZaGtNk_19-5-rgb_front
-dXU26rkB7I_3-5-rgb_front
1T7lJGCShG0_12-5-rgb_front
```

## Nếu hội đồng hỏi vì sao trước đó chỉ sinh “webs”

Ở lần chạy trước, mô hình khởi tạo ngẫu nhiên lặp một token trên mỗi mẫu validation và không sinh EOS trong 16 bước. Greedy luôn chọn logit cao nhất nên một token có thể tiếp tục được chọn khi chính nó trở thành đầu vào. Chưa đủ bằng chứng để gán nguyên nhân cho riêng weight tying hay mask. So sánh có kiểm soát là các dòng trong bảng trên, vì chúng dùng cùng tám video và cùng giới hạn giải mã.

Muốn đo khả năng tổng quát hóa, huấn luyện trên tập train, chọn checkpoint bằng validation và đánh giá câu tự sinh trên test sau khi chốt cấu hình. Không dùng điểm 8/8 làm độ chính xác trên How2Sign.

[Greedy decoding](06-decoder.md) · [Loss](09-loss-functions.md) · [Mục lục](README.md)

## Mixed Precision Training

Mixed Precision kết hợp FP32 và các kiểu dữ liệu
16-bit trong quá trình huấn luyện nhằm giảm sử dụng
bộ nhớ GPU và có thể tăng tốc tính toán.

Dự án sử dụng torch.autocast và tự động lựa chọn
BF16 hoặc FP16 trên GPU CUDA.

GradScaler được sử dụng với FP16 để hạn chế
gradient underflow.

BF16 không sử dụng GradScaler trong dự án.

## AdamW Parameter Groups

Các trọng số ma trận được áp dụng weight decay 0.01.
Bias và tham số LayerNorm không áp dụng weight decay.

Các tham số bị đóng băng không được đưa vào optimizer.

## Learning Rate Scheduling

Dự án kết hợp Linear Warmup và Cosine Decay.

- Base learning rate: 0.0003.
- Minimum learning rate: 0.00001.
- Warmup ratio: 10%.
- Gradient accumulation: 2.
- Batch size: 32.
- Effective batch size danh nghĩa: 64.

Với 30.320 mẫu huấn luyện:

- 948 mini-batch mỗi epoch.
- 474 optimizer step mỗi epoch.
- Tối đa 14.220 optimizer step.
- 1.422 warmup step.

Scheduler chỉ cập nhật sau khi optimizer thực hiện
thành công một bước cập nhật trọng số.

## Câu hỏi bảo vệ

### Tại sao sử dụng AdamW thay vì Adam?

AdamW tách weight decay khỏi cơ chế cập nhật
gradient thích ứng của Adam.

### Tại sao sử dụng Warmup?

Giúp learning rate tăng từ từ trong giai đoạn
đầu, hạn chế cập nhật trọng số quá lớn.

### Tại sao cần Gradient Clipping?

Giới hạn chuẩn gradient nhằm hạn chế hiện tượng
exploding gradients và ổn định quá trình tối ưu.

### Tại sao sử dụng Gradient Accumulation?

Cho phép tăng effective batch size mà không cần
xử lý toàn bộ mẫu trong cùng một lần forward.

### Tại sao không sử dụng Scheduler sau mỗi mini-batch?

Vì learning rate cần thay đổi theo số lần cập nhật
trọng số thực tế, không phải số lần backward.
