# 15 · Kết quả dịch How2Sign và cách chọn checkpoint

Nhóm huấn luyện Transformer 8.026.624 tham số trên một Tesla T4 với FP16. Sau khi lọc 22 mẫu, tập train còn 30.320 mẫu. Tất cả điểm dưới đây đo trên 1.713 mẫu validation. Tập test được giữ riêng.

## Vì sao dừng ở epoch 23 khi cấu hình cho phép 30?

Validation loss đạt đáy ở epoch 18. Trong 5 epoch tiếp theo, train loss giảm từ 3,7004 xuống 3,5421 nhưng validation loss tăng lên 4,3566. Diễn biến này phù hợp với dấu hiệu học quá khớp và ngưỡng dừng sớm 5 epoch. Tổng cộng có 10.901 lần cập nhật thành công và một bước bị bỏ qua.

| Checkpoint | Epoch | Val loss | Token accuracy (%) | BLEU-4 | ROUGE-L |
|---|---:|---:|---:|---:|---:|
| best.pt | 18 | **4,3388** | 34,50 | 5,2569 | 24,8031 |
| epoch_022.pt | 22 | 4,3523 | 34,87 | **5,5439** | 25,1585 |
| last.pt | 23 | 4,3566 | **34,93** | 5,4281 | **25,3480** |

## Vì sao các chỉ số chọn các epoch khác nhau?

Khi tính loss và độ chính xác token, decoder nhận tiền tố đúng của câu tham chiếu (teacher forcing). Khi dịch tự hồi quy, decoder dùng chính các token đã sinh. Một từ sai có thể làm thay đổi cả phần còn lại. BLEU-4 đo mức khớp các cụm từ đến bậc 4 trên toàn tập và có hệ số phạt câu ngắn. ROUGE-L dựa trên dãy con chung dài nhất, cho phép các từ khớp cách nhau.

Nếu chọn BLEU-4 làm tiêu chí chính cho câu tự sinh, dùng epoch 22 làm ứng viên. So sánh greedy và beam search trên cùng validation, cố định cách giải mã rồi đánh giá một lần trên test. Báo cáo các điểm của cùng một cấu hình. Chênh lệch BLEU-4 nhỏ giữa hai epoch chưa đủ để kết luận có ý nghĩa thống kê.

## Mô hình còn sai ở đâu?

Ở epoch 22, câu tham chiếu “And we're basically combining a squat and a shoulder press, but it's not that simple.” được dịch thành “Then you're going to take your shoulders and take your shoulders and bring it back.” Mô hình nhắc đến vai nhưng bỏ mất động tác squat, lặp cụm từ và thêm chỉ dẫn khác.

| Epoch | Số câu dự đoán khác nhau | Tỷ lệ câu lặp cụm 3 từ |
|---|---:|---:|
| 1 | 402 | 45,94% |
| 18 | 1.677 | 43,49% |
| 22 | 1.676 | 38,12% |
| 23 | 1.682 | 40,86% |

Đếm các chuỗi dự đoán khác nhau trên toàn tập. Với từng câu, chuyển về chữ thường, tách theo khoảng trắng, giữ dấu câu và kiểm tra có bộ ba từ liên tiếp nào xuất hiện từ hai lần trở lên. Hai lần có thể chồng lấn. Có 126/1.713 câu tham chiếu (7,36%) cũng thỏa điều kiện. Chỉ số này giúp sàng lọc lỗi lặp. Một số câu có chủ ý lặp để mô tả động tác.

## Tái lập phân tích

Chạy `python scripts/analyze_sign_to_text.py` từ thư mục gốc với môi trường dự án. Cần có manifest validation cục bộ và bản xuất trong `outputs/experiments/sign_to_text/how2sign_v1` gồm `results` và `previous_runs`. Script đối chiếu ID và câu tham chiếu của 23 epoch, tính lại các chỉ số sinh câu ở epoch 1, 18, 22, 23 và ghi `analysis/validation.csv` cùng `analysis/validation.png`. Script đọc dự đoán đã lưu, không chạy lại suy luận.

Epoch đầu mất 1.247,38 giây. Trung bình 22 epoch còn lại là 126,88 giây sau khi tạo cache. So sánh này loại trừ thời gian dựng cache và có thể chịu ảnh hưởng của độ dài câu sinh khi validation.
