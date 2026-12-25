# 16 · Chọn cách giải mã cho How2Sign

**Beam 5 đạt BLEU-4 cao nhất trên validation, nhưng Greedy ít lặp hơn.** Nhóm dùng Beam 5 làm mốc để thử giảm lặp và giữ Greedy làm đối chứng.

## Cách giải mã

Greedy chọn token có xác suất lớn nhất ở từng bước. Một khi chọn sai, các bước sau tiếp tục dựa vào tiền tố đó. Beam Search giữ tối đa K chuỗi ứng viên cho mỗi video. Mỗi bước mở rộng các chuỗi và chọn lại K ứng viên có điểm cao nhất. Cách này có thể giữ được một tiền tố ban đầu ít nổi bật nhưng dẫn đến chuỗi tốt hơn về sau.

Điểm xếp hạng bằng tổng log xác suất của các token chia cho `((5 + L) / 6)^α`. Độ dài L tính cả EOS, bỏ BOS và PAD. Tổng log xác suất thường âm nên khi α dương, phép chia giảm bất lợi cho các chuỗi dài. Thí nghiệm dùng α = 0,6 cho cả hai cấu hình Beam. Chuỗi đã gặp EOS giữ nguyên điểm và chỉ thêm PAD.

## Thí nghiệm và kết quả

Notebook 04 trên Kaggle, lần chạy `20261225-185004`. Cả ba phương pháp dùng cùng checkpoint epoch 22, bước 10.427, cùng thứ tự 1.713 mẫu validation, FP32, một Tesla T4, tối đa 128 token. Tổng thời gian đánh giá là 4,04 phút. Nhóm chọn batch size theo tốc độ đo trên 64 mẫu nên thời gian bên dưới phản ánh cả cách giải mã và batch size.

| Cấu hình | Batch | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | ROUGE-L | Exact Match (%) | Giây |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Greedy | 32 | 28,0384 | 14,8052 | 8,8174 | 5,5439 | 25,1585 | 0,7589 | 37,90 |
| Beam 3 | 8 | 30,3556 | 16,4402 | 10,0344 | 6,4640 | 26,0862 | 0,7005 | 82,97 |
| Beam 5 | 8 | 30,7875 | 16,7822 | 10,3420 | 6,7720 | 26,0939 | 0,7589 | 118,12 |

| Cấu hình | EOS (%) | Câu khác nhau (%) | Câu lặp cụm 3 từ (%) | Số từ trung bình |
|---|---:|---:|---:|---:|
| Greedy | 98,95 | 97,84 | 38,12 | 20,61 |
| Beam 3 | 99,53 | 96,96 | 39,75 | 18,93 |
| Beam 5 | 99,71 | 96,09 | 40,46 | 18,22 |

Không có câu rỗng. Câu tham chiếu dài trung bình 17,57 từ. Quy tắc đếm lặp được mô tả trong [bài 15](15-how2sign-validation.md). Câu khác nhau đo độ đa dạng giữa các mẫu. Tỷ lệ lặp đo việc lặp cụm từ trong một câu.

## Câu hỏi khi bảo vệ

**Vì sao chọn Beam 5 khi Beam 3 thắng ở batch thử?** Tám mẫu đầu thuộc cùng video. Trên toàn bộ validation, Beam 5 hơn Beam 3 0,3080 điểm BLEU-4 và 0,0077 điểm ROUGE-L, mất thêm khoảng 35 giây. Nếu ưu tiên tốc độ, Beam 3 là phương án đáng cân nhắc.

**BLEU tăng có nghĩa là dịch đúng động tác hơn không?** Điểm chỉ cho thấy mức khớp cụm từ với bản tham chiếu trên toàn tập tăng. Greedy và Beam 5 cùng khớp hoàn toàn 13 câu. Cần xem các ví dụ sai động tác và so sánh đầu vào đúng với đầu vào bị hoán đổi để đánh giá mức phụ thuộc vào video.

**Có nên cấm lặp mọi cụm ba từ?** Trong tập tham chiếu, 126 câu cũng có lặp. Nếu chặn lặp, chỉ số lặp có thể giảm do chính quy tắc giải mã. Cần kiểm tra BLEU, ROUGE-L, độ dài và các câu mô tả động tác lặp trước khi lựa chọn. Chỉ dùng test sau khi đã cố định cấu hình trên validation.
