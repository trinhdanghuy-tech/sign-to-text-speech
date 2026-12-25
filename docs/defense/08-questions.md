# 08 · Luyện hỏi đáp tại hội đồng

Che cột bên phải và trả lời mỗi câu trong 20–30 giây. Nêu ý chính trước, sau đó đưa một ví dụ từ dự án.

## Dữ liệu

| Hội đồng hỏi | Câu trả lời gợi ý |
| --- | --- |
| Nhóm nhận đầu vào gì ngay bây giờ? | Mỗi mẫu là tệp I3D dạng T × 1.024 kèm câu tiếng Anh. Nếu nhận webcam, nhóm phải bổ sung bước trích đặc trưng tương thích. |
| Tại sao chưa kết hợp MediaPipe? | Cấu hình hiện tại tắt MediaPipe. Dữ liệu pose có 33 điểm, mỗi điểm 3 tọa độ. Muốn kết hợp cần kiểm tra căn chỉnh thời gian và so sánh với I3D đơn lẻ. Chưa có bằng chứng I3D tốt hơn. |
| Cùng câu “Hi!” ở train và test có phải rò rỉ? | Câu chào có thể lặp ở video khác nhau. Nhóm kiểm tra ID mẫu và ID video nguồn độc lập với trùng văn bản. Chưa xác nhận độc lập theo người ký hiệu. |
| Tại sao chỉ dùng 30.320 mẫu train? | Sau làm sạch có 30.342. Dataset loại 22 câu vượt 128 bước Decoder khi train. Tokenizer đã học trên 30.342 câu train. |
| Tại sao không dùng metadata làm mask? | Một mẫu ghi 336 nhưng file thật có 337 bước. Nếu lấy số ghi sẵn có thể che nhầm dữ liệu. Nhóm tính độ dài từ tensor sau tiền xử lý. |

## Kiến trúc

| Hội đồng hỏi | Câu trả lời gợi ý |
| --- | --- |
| 512, 256 và 128 có ý nghĩa gì? | Tối đa 512 bước I3D, mỗi bước chiếu về 256 chiều. Sau hai Conv1D còn tối đa 128 bước nguồn. Giới hạn 128 bước sinh văn bản là lựa chọn riêng. |
| Có mất thông tin khi giảm mẫu không? | Có thể mất cử động nhanh. Lấy mẫu đều giúp giữ phạm vi toàn đoạn, còn Conv1D học đặc trưng cục bộ. Cần so sánh chất lượng khi đổi stride để định lượng. |
| Encoder có nhìn tương lai không? | Có, vì đầu vào là đoạn hoàn chỉnh. Decoder văn bản chỉ được đọc tiền tố đã sinh, nên dùng causal mask. |
| Self-attention và cross-attention khác gì? | Self-attention lấy Q, K, V từ cùng chuỗi. Trong cross-attention của Text Decoder, Q từ văn bản và K, V từ Encoder. |
| Tại sao có cả chia 8 và nhân 16? | Mỗi head có 64 chiều nên chia điểm attention cho căn 64. Embedding có 256 chiều nên nhân căn 256 trước khi cộng mã vị trí. |
| Vector toàn 0 có phải padding? | Không thể kết luận từ giá trị. Nhóm tạo mask theo độ dài hợp lệ để giữ được cả những bước thật có giá trị 0. |
| Tại sao cần BOS và EOS? | BOS khởi động sinh câu. EOS cho biết mô hình dự đoán đã kết thúc. PAD chỉ dùng để ghép các câu khác độ dài. |
| Đã có Htext chưa? | Decoder đã trả về trạng thái ẩn 256 chiều tại mỗi bước. Nhóm chưa huấn luyện lượt hai sử dụng Htext. |
| Làm sao biết cross-attention thực sự đọc video? | Giữ nguyên token và đổi memory hợp lệ của một mẫu. Logits mẫu đó phải thay đổi, còn mẫu khác vẫn ổn định. Đổi riêng vùng padding thì logits phải giữ nguyên. |
| Làm sao xác nhận weight tying? | Hai lớp tham chiếu cùng một tham số, kể cả sau khi nạp lại trọng số. Tắt chia sẻ làm số tham số tăng từ 4.209.408 lên 5.257.984. |
| Teacher forcing có làm lộ đáp án không? | Nhãn được dịch một bước và causal mask chặn token tương lai. Khi suy luận, mô hình dùng tiền tố tự sinh nên lỗi có thể tích lũy. |

## Thực nghiệm và giới hạn

| Hội đồng hỏi | Câu trả lời gợi ý |
| --- | --- |
| Coverage 98% có nghĩa dịch đúng 98% không? | Coverage đếm câu lệnh được chạy qua khi test. Chất lượng dịch phải đo trên câu tự sinh so với bản dịch tham chiếu. |
| Tại sao thay padding mà kết quả vẫn khác? | Khi giữ nguyên shape và thay nội dung padding thì chênh lệch bằng 0. Sai số xuất hiện khi đổi shape giữa chạy riêng và chạy batch. Tắt TF32 trong kiểm thử đưa sai số xuống dưới ngưỡng. |
| Có thể huấn luyện với 66 MB VRAM không? | 65,73 MB chỉ đo lần chạy Encoder và embedding ở eval. Huấn luyện còn lưu activation, gradient, trạng thái optimizer và các lớp giải mã. |
| Vì sao không lấy câu chuẩn đưa thẳng cho nhánh âm thanh khi đánh giá? | Cách đó bỏ qua lỗi của lượt sinh chữ và làm sai ý nghĩa đánh giá đầu cuối. Có thể dùng riêng để phân tích giới hạn của lượt hai. |
| Đóng góp của nhóm là gì? | Nhóm đã xây dựng quy trình dữ liệu, tích hợp Encoder và embedding, kiểm tra mask và xử lý sai số GPU. Thiết kế hai lượt cần kết quả đối chứng trước khi kết luận có cải thiện. |
| Nếu mô hình không dịch tốt, nhóm kiểm tra gì trước? | Kiểm tra ghép ID, dịch nhãn, mask, khả năng học thuộc một batch và sinh từ BOS. Sau đó phân tích lỗi theo câu dài, từ hiếm và nhóm câu chưa gặp. |

## Bài tập trước khi lên trình bày

1. Tự vẽ hai đường song song của batch đầu. Nguồn `[8,512,1024] → [8,128,256]`. Đích `[8,35] → [8,35,256]`. Chỉ vị trí cross-attention sẽ nối hai đường.
2. Tính bằng tay `337 → 169 → 85` và giải thích vì sao dùng 336 sẽ cho 84 bước.
3. Giải thích trong một câu vì sao lỗi dấu `*` trong `*73` khác với lỗi dịch sai nghĩa.
4. Kết thúc bằng một giới hạn và một phép đo dự kiến để kiểm chứng. Ví dụ, so sánh BLEU trên cùng validation khi thay đổi mức giảm mẫu.

[Quay lại mục lục ôn bảo vệ](README.md)
