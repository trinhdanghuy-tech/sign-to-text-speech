# 24. So sánh V1 và V2-A trên How2Sign

## Kết luận để trình bày

V2-A đạt BLEU-4 greedy cao hơn 0,0141 điểm trên validation. Chi phí thời gian trung bình mỗi epoch tăng khoảng 17,9% trong giai đoạn so sánh. Với một seed, chưa đủ bằng chứng để ưu tiên V2-A. Giữ V1 làm mốc và đánh giá tiếp cả hai với cùng phương pháp giải mã.

## So sánh tại checkpoint chọn theo BLEU-4

| Mô hình | Epoch | Validation loss | Token accuracy | BLEU-4 | ROUGE-L |
|---|---:|---:|---:|---:|---:|
| V1 | 22 | 4,3523 | 34,8709% | 5,5439 | 25,1585 |
| V2-A | 19 | 4,3740 | 34,5777% | 5,5580 | 25,0272 |

Các giá trị trong từng dòng thuộc cùng một checkpoint. Khi chọn theo loss, V1 đạt 4,3388 ở epoch 18 và V2-A đạt 4,3511 ở epoch 15. Không gán tất cả các cực trị cho một checkpoint.

## Chi phí và điều kiện so sánh

Hai lần chạy dùng 30.320 mẫu train, 1.713 mẫu validation, seed 42, batch 32, tích lũy 2 bước và AMP FP16. So trung bình epoch_seconds từ epoch 2 đến 20, tính cả hai đầu. V1 mất 128,01 giây và V2-A mất 150,97 giây. V1 đọc trực tiếp ở epoch 1, còn V2-A đã dùng cache. Cả hai đều có cache ở 19 epoch được chọn. Phép đo gồm cả validation và sinh văn bản, chưa tách riêng chi phí encoder.

## Câu hỏi phản biện

**Vì sao V2-A dừng ở epoch 20 dù BLEU-4 tốt nhất tại epoch 19?** Early stopping theo dõi validation loss với patience 5. Sau epoch 15, train loss giảm từ 3,7871 xuống 3,5558 nhưng validation loss tăng từ 4,3511 lên 4,3830. Đây là dấu hiệu overfitting theo loss. BLEU-4 đánh giá chuỗi sinh tự hồi quy nên có thể đạt đỉnh ở epoch khác.

**Token accuracy 34,6% có nghĩa 34,6% số câu được dịch đúng không?** Không. Chỉ số này tính trên token hợp lệ khi decoder nhận tiền tố tham chiếu. Exact match yêu cầu toàn câu trùng khớp. Cả hai dễ bỏ qua các cách diễn đạt tương đương.

**Bước tiếp theo là gì?** Đối chiếu V1 epoch 22 với V2-A epoch 19 trên cùng validation, beam 5, length penalty 1,0, chặn trigram BPE, tối đa 128 token, FP32. Giữ nguyên tokenizer và cách tính metric. BLEU-4 7,0445 của V1 thuộc cấu hình beam này. Chưa có kết quả beam V2-A. Chỉ dùng test sau khi chốt mô hình và giải mã.

Nguồn gồm lịch sử 23 epoch V1 và 20 epoch V2-A, run 20261226-054219-560808. Dùng scripts/compare_v1_v2a.py để tái tạo bảng và hình từ hai tệp history.csv.
