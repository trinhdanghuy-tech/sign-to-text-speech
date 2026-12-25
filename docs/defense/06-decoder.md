# 06 · Teacher forcing, attention mask và Text Decoder

**Bước 6.7.** Decoder 3 lớp đã trả về logits và Htext trên GPU. Trọng số vẫn ở trạng thái khởi tạo. Chưa có kết quả dịch sau huấn luyện.

## Tự viết ví dụ lên bảng

Giả sử câu được mã hóa thành ba token nội dung A, B, C. Đây là ký hiệu minh họa, không giả định một từ tương ứng một token.

| Bước | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| `tgt_input_ids` | BOS | A | B | C | PAD |
| `tgt_labels` | A | B | C | EOS | PAD |
| `tgt_padding_mask` | False | False | False | False | True |
| Tính loss | Có | Có | Có | Có | Bỏ qua |

Tại bước 2, mô hình đã thấy BOS và A, cần dự đoán B. Nếu đưa B vào cùng vị trí đầu vào, đáp án có thể bị lộ. Khi huấn luyện bằng teacher forcing, tiền tố đúng đã có sẵn nên có thể tính các bước song song với causal mask. Khi suy luận, bắt đầu bằng BOS, nối token vừa sinh và dừng ở EOS hoặc giới hạn bước. Lỗi sớm có thể tác động tới phần còn lại của câu.

## Ba mask đặt ở đâu?

| Mask | Kích thước | Công dụng |
| --- | --- | --- |
| `tgt_mask` | L × L | Che các cột j > i trong self-attention của Decoder |
| `tgt_key_padding_mask` | B × L | Bỏ qua các key văn bản được đệm |
| `memory_key_padding_mask` | B × S | Bỏ qua padding của Encoder khi cross-attention |

Trong API `nn.TransformerDecoder`, True nghĩa là che. `S` là độ dài sau hai Conv1D, lấy mask Encoder trả về. Ví dụ batch 1 có `L = 35` và `S = 128`. Mask nguồn ban đầu dài 512 không còn khớp. Padding mask và causal mask giải quyết hai vấn đề khác nhau. Bỏ nhãn PAD khỏi loss là thao tác riêng.

## Hình dung một lượt giải mã

1. Masked self-attention dùng Q, K, V từ chuỗi đích để đọc tiền tố.
2. Cross-attention lấy Q từ nhánh văn bản, K và V từ Henc. Một token có thể tham khảo nhiều bước video mà không cần căn chỉnh cứng.
3. FFN biến đổi từng vị trí. Sau các lớp Decoder, giữ Htext dạng `[8, 35, 256]` cho lượt hai.
4. Lớp chiếu cho logits dự kiến `[8, 35, 4096]`. Đưa logits trực tiếp vào cross entropy và bỏ qua nhãn PAD. Loss trung bình đo mức bất ngờ của nhãn đúng ở từng vị trí hợp lệ.

**Vì sao 128 và 512 cùng xuất hiện?** 128 là giới hạn số bước giải mã đã chọn. 512 trong cấu hình mã vị trí văn bản là sức chứa của bảng vị trí. Nó độc lập với giới hạn 512 bước I3D ở nhánh nguồn.

## Tính 4.209.408 tham số Decoder

Với D = 256, mỗi khối attention có bốn phép chiếu Q, K, V và đầu ra, tổng cộng 4 × (256² + 256) = 263.168 tham số.

| Thành phần | Phép tính | Tham số |
| --- | --- | ---: |
| Self-attention và cross-attention mỗi lớp | 2 × 263.168 | 526.336 |
| FFN mỗi lớp | 256 × 1.024 + 1.024 + 1.024 × 256 + 256 | 525.568 |
| Ba LayerNorm mỗi lớp | 3 × 2 × 256 | 1.536 |
| Ba lớp Decoder | 3 × 1.053.440 | 3.160.320 |
| LayerNorm cuối | 2 × 256 | 512 |
| Embedding dùng chung với lớp chiếu, không có bias đầu ra | 4.096 × 256 | 1.048.576 |
| **Tổng Decoder** | 3.160.320 + 512 + 1.048.576 | **4.209.408** |

Cộng 3.817.216 tham số Encoder được **8.026.624** cho hai khối. Embedding đã nằm trong Decoder nên chỉ tính một lần.

## Đọc kết quả GPU

Với 4 chuỗi dài 8 vị trí và memory giả lập kích thước `[4,128,256]`, Htext có dạng `[4,8,256]` và logits có dạng `[4,8,4096]`. Cross entropy 9,584918 dùng để kiểm tra backward. Norm gradient của memory đạt 0,040625, riêng vùng bị che bằng 0. Kết quả xác nhận đường truyền gradient trong phép thử này.

## Hai phép thử đã đạt và bước kiểm tra tiếp theo

- Đổi token tương lai trong chế độ eval. Sai lệch lớn nhất của logits tiền tố bằng 0.
- Thay nội dung vùng padding của Henc bằng 1.000, giữ nguyên mask. Sai lệch lớn nhất của logits bằng 0.
- Thử học thuộc một batch nhỏ, rồi cho mô hình sinh từ BOS mà không cấp câu đúng. Phép thử này giúp tìm lỗi đường truyền, chưa đo khả năng khái quát.

[Collator](../../src/sign_to_speech/data/collate.py) · [Causal mask](../../src/sign_to_speech/models/layers/attention_masks.py) · [Text Decoder](../../src/sign_to_speech/models/decoders/text_decoder.py) · [Cấu hình](../../configs/model/text_decoder.yaml)

## Greedy decoding và điều kiện dừng

Khi suy luận, chỉ cấp đặc trưng và độ dài nguồn. Mã hóa video một lần, khởi đầu bằng BOS rồi chọn token có logit lớn nhất ở vị trí cuối, sau khi chặn BOS và PAD. Softmax bảo toàn thứ tự nên có thể dùng argmax trực tiếp. Chiến lược này chọn tốt nhất từng bước, không đảm bảo chuỗi có xác suất chung cao nhất.

Mỗi mẫu dừng độc lập ở EOS. Mẫu kết thúc sớm được đệm PAD trong lúc các mẫu khác tiếp tục. Nếu hết số bước mà chưa gặp EOS, ghi nhận đã chạm giới hạn. Không tự thêm EOS để che giấu tình huống này.

**Thử nghiệm trước huấn luyện.** Trên 8 mẫu validation cục bộ với giới hạn thử 16 token, bản thử trong bộ nhớ trả về 8 chuỗi, chưa chuỗi nào sinh EOS. Kết quả chỉ xác nhận đường suy luận và giới hạn vòng lặp. Khi kiểm tra overfit, cần so câu tự sinh từ BOS với tham chiếu, tách riêng accuracy khi cấp tiền tố đúng.

[Quay lại mục lục ôn bảo vệ](README.md)
