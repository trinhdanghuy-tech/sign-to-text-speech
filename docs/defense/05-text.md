# 05 · Từ câu tiếng Anh đến Token Embedding

**Câu cần nhớ.** Tokenizer biến chuỗi ký tự thành ID. Embedding biến mỗi ID thành vector có trọng số học được. ID lớn hơn không có nghĩa là từ quan trọng hơn.

## Vì sao dùng SentencePiece BPE?

Trong 15.250 dạng từ khác nhau của train, 10.498 dạng chỉ xuất hiện tối đa 5 lần. Học một vector riêng cho mỗi từ hiếm sẽ có ít ví dụ. BPE bắt đầu từ các đơn vị nhỏ và dần gộp những cặp liền kề thường gặp. Một từ chưa gặp nguyên dạng vẫn có thể ghép từ các mảnh đã biết.

**4.096 là cấu hình thử nghiệm.** Từ vựng nhỏ thường tạo chuỗi dài hơn. Từ vựng lớn làm tăng số hàng embedding và số lớp dự đoán. Để chứng minh lựa chọn này tốt nhất cần huấn luyện đối chứng với các kích thước khác trên cùng dữ liệu.

| Phép đo | Tử số / mẫu số | Kết quả |
| --- | --- | ---: |
| Lượt từ validation ngoài từ vựng ở cấp từ | 594 / 30.162 | 1,969% |
| Token nội dung validation mang ID UNK | 2 / 40.583 | 0,004928% |
| Câu train vừa giới hạn Decoder | 30.320 / 30.342 | 99,9275% |

Ba mẫu số có đơn vị khác nhau. Không lấy tỷ lệ OOV cấp từ trừ tỷ lệ UNK cấp token để kết luận chất lượng dịch tăng bao nhiêu. Tương tự, độ bao phủ 95,456% của 4.096 **từ phổ biến** trong EDA không phải độ bao phủ của BPE.

## Vì sao có hai lỗi giải mã dù character coverage bằng 1?

Hai câu validation có `*73`, sau bước encode rồi decode thì dấu `*` bị thay bằng ký hiệu lạ. `character_coverage = 1.0` áp dụng cho dữ liệu huấn luyện tokenizer. Nó không cam kết bao phủ mọi ký tự của dữ liệu mới. Giữ nguyên hai bản dịch tham chiếu, ghi nhận lỗi và không đưa validation vào tập học tokenizer.

## Tính kích thước và hệ số

- PAD = 0 dùng để đệm, UNK = 1 cho đơn vị chưa biết, BOS = 2 mở đầu và EOS = 3 kết thúc.
- Bảng embedding có `4096 × 256 = 1.048.576` tham số. Tra cứu `[8, 35]` ID thu được `[8, 35, 256]`. Số 35 là độ dài đã đệm của batch đầu tiên trong lần chạy mẫu.
- Độ lệch chuẩn khởi tạo là `1/√256 = 0,0625`. Nhân embedding với `√256 = 16` đưa độ lệch chuẩn ban đầu xấp xỉ 1 trước khi cộng mã vị trí. Hệ số này khác phép chia cho 8 trong attention.
- Encoder cộng embedding hiện có `3.817.216 + 1.048.576 = 4.865.792` tham số. Con số này chưa tính các lớp Transformer Decoder.

## Nếu hội đồng hỏi về chia sẻ trọng số

Cấu hình dự kiến dùng cùng ma trận cho tra cứu và chiếu về từ vựng, tiết kiệm 1.048.576 trọng số so với hai ma trận riêng. Cần kiểm tra hai lớp có thực sự tham chiếu cùng tham số sau khi triển khai.

Trong test embedding riêng, norm gradient hàng PAD bằng 0. Khi nối lớp dự đoán dùng chung trọng số, hàng PAD vẫn có thể nhận gradient từ softmax tại các vị trí hợp lệ. `ignore_index=0` chỉ bỏ các nhãn đệm khỏi loss. Mã embedding hiện che đầu ra PAD về 0. Khi sinh câu, cần ngăn chọn PAD làm nội dung.

[Cấu hình BPE](../../configs/data/tokenizer.yaml) · [Tokenizer](../../src/sign_to_speech/preprocessing/tokenizer.py) · [Đánh giá tokenizer](../../scripts/evaluate_tokenizer.py) · [TokenEmbedding](../../src/sign_to_speech/models/layers/token_embedding.py)

[Quay lại mục lục ôn bảo vệ](README.md)
