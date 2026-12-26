# 22. Độ phân giải thời gian của Encoder V2-A

## Câu trả lời ngắn khi bảo vệ

Em thay stride của lớp Conv1D thứ hai từ 2 thành 1 để kiểm tra liệu giữ nhiều bước thời gian hơn có giúp dịch tốt hơn hay không. Hai encoder đều có 3.817.216 tham số. Khi đầu vào dài 512 bước, V1 tạo 128 vector và V2-A tạo 256 vector, mỗi vector có 256 chiều.

## Cách tính

Hai lớp có kernel 3, padding 1 và dilation 1. Với stride s, độ dài sau một lớp bằng floor((T − 1)/s) + 1, tương đương ceil(T/s). V1 áp dụng hai lần stride 2. V2-A áp dụng stride 2 rồi stride 1.

| Số bước I3D hợp lệ | V1 | V2-A |
|---:|---:|---:|
| 1 | 1 | 1 |
| 165 | 42 | 83 |
| 337 | 85 | 169 |
| 512 | 128 | 256 |

Dùng chiều dài thực của tensor sau tiền xử lý để tạo mask. Trong ví dụ train, metadata ghi 336 nhưng tệp có 337 bước. Nếu dùng 336 thì V2-A chỉ giữ 168 vị trí hợp lệ và che nhầm vị trí thứ 169.

## Câu hỏi phản biện

**Vì sao số tham số giữ nguyên?** Mỗi Conv1D có 256 × 256 × 3 + 256 = 196.864 tham số. Stride điều khiển bước dịch của cùng bộ lọc. Mô hình đầy đủ có 8.026.624 tham số với embedding và lớp chiếu đầu ra dùng chung trọng số.

**Có phải thời gian chạy tăng bốn lần?** Khi T bằng 512, số cặp self-attention trên mỗi head tăng từ 16.384 lên 65.536. Số cặp cross-attention tăng gấp đôi nếu chiều dài đích giữ nguyên. Các phép tính khác và thời gian nạp dữ liệu có chi phí riêng. Cần đo thời gian thực tế.

**Vì sao thử giả thuyết này?** Trên V1 với beam 5, đảo thứ tự các vector I3D làm BLEU-4 giảm từ 7,0445 xuống 4,1219. Kết quả cho thấy mô hình nhạy với trật tự thời gian. Thay stride kiểm tra một câu hỏi khác về mật độ lấy mẫu.

Nguồn kiểm tra gồm Notebook 05, hai cấu hình encoder và bảng temporal_length_comparison.csv. Có 15 độ dài được thử, trong đó 2 mẫu thật.
