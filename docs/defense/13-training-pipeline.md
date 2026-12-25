# 13 · Huấn luyện Sign-to-Text và đọc kết quả

**Câu hỏi khi bảo vệ — Vì sao EOS đạt 100% mà BLEU bằng 0?**

EOS chỉ báo mô hình đã phát tín hiệu kết thúc. Nếu ngay sau BOS mô hình chọn EOS, chuỗi sau khi bỏ token đặc biệt có độ dài bằng 0. Vì vậy cần đọc tỷ lệ EOS cùng tỷ lệ câu rỗng, độ dài trung bình và ví dụ dự đoán.

## Hai thí nghiệm trả lời hai câu hỏi

| Thí nghiệm | Điều cần kiểm tra | Kết quả |
|---|---|---|
| Học lặp trên một batch train | Mô hình và hàm loss có thể học thuộc dữ liệu nhỏ không? | Khớp 8/8 câu sau 50 bước AdamW |
| Chạy thử rồi tiếp tục từ checkpoint | Trainer có lưu lịch sử, khôi phục trạng thái và đánh giá trên validation không? | 24 mẫu train, 8 mẫu validation, 3 epoch và 6 lần cập nhật |

Hai lần chạy độc lập. Không dùng kết quả 8/8 trên train làm độ chính xác dịch video mới.

## Đọc lịch sử chạy thử

Nguồn là `outputs/experiments/sign_to_text_smoke/20261225-230708-857855/history.csv` trên máy phát triển, RTX 3050 Laptop, BF16.

| Epoch | Bước tích lũy | Train loss | Val loss | Token đúng trên val | Câu rỗng | EOS |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 8,9371 | 8,2506 | 0/197 | 8/8 | 8/8 |
| 2 | 4 | 7,8761 | 8,0081 | 3/197 | 8/8 | 8/8 |
| 3 | 6 | 7,6126 | 7,9762 | 3/197 | 8/8 | 8/8 |

**Vì sao loss giảm mà câu vẫn rỗng?** Khi tính loss với teacher forcing, decoder nhận tiền tố đúng. Xác suất dành cho token đúng có thể tăng dù nó chưa đứng đầu. Khi tự sinh bằng greedy, decoder chọn token có điểm cao nhất ở từng bước. Chọn EOS ở bước đầu sẽ kết thúc ngay. Cả BLEU-4, ROUGE-L và tỷ lệ khớp câu đều bằng 0 ở lần kiểm tra cuối. Sáu bước cập nhật chưa đủ để kết luận về chất lượng cuối cùng.

**Vì sao ba batch chỉ có hai cập nhật mỗi epoch?** Batch size là 8 và nhóm tích lũy gradient gồm 2 batch. Lần đầu dùng 16 mẫu, lần cuối dùng 8 mẫu còn lại. Loss được chuẩn hóa theo tổng số token đích hợp lệ trong nhóm, bỏ qua PAD. Cột `learning_rate` trong lịch sử ghi tốc độ học của lần cập nhật thành công cuối epoch.

## Tái hiện trong PowerShell tại thư mục gốc

Chạy với bộ mẫu cục bộ và tokenizer đã chuẩn bị. Dừng sau epoch 2 để giữ nguyên lịch học dự kiến cho cả 3 epoch.

```powershell
python .\scripts\train_sign_to_text.py --smoke-test --stop-after-epoch 2
```

Lấy đúng đường dẫn thư mục checkpoint mà lần chạy vừa in ra, thay cho `<run-id>` bên dưới.

```powershell
python .\scripts\train_sign_to_text.py --smoke-test --resume ".\checkpoints\sign_to_text_smoke\<run-id>\last.pt"
```

Đối chiếu lịch sử có đủ ba dòng, số bước lần lượt 2, 4, 6. Dùng `last.pt` để tiếp tục và `best.pt` để lấy mô hình có val loss thấp nhất. Bài kiểm thử CPU trong `tests/test_trainer.py` so sánh trọng số sau khi chạy liền và sau khi nạp lại, đồng thời kiểm tra Trainer từ chối dữ liệu có dấu nhận dạng khác.

## Trước khi báo cáo chất lượng dịch

Trên Kaggle, kiểm tra GPU và đường dẫn I3D, metadata, tokenizer. Chạy thử một epoch trên tập đầy đủ với `--stop-after-epoch 1` để giữ lịch học 30 epoch. Kiểm tra số mẫu dự kiến 30.320 train và 1.713 validation, bộ nhớ GPU, số bước bị bỏ qua và một số câu tự sinh. Dùng validation để chọn checkpoint. Chỉ đánh giá test sau khi chốt mô hình và cách giải mã.
