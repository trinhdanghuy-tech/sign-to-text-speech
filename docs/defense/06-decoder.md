# 06 · Teacher forcing, attention mask và Text Decoder

**Mốc hiện tại.** Collator đã dịch nhãn, causal mask đã qua kiểm thử và embedding đã chạy trên dữ liệu thật. Decoder 3 lớp là cấu hình dự kiến. Chưa có logits từ Decoder đã huấn luyện.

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

## Ba phép thử cần làm sau khi có Decoder

- Ở chế độ eval, đổi token sau vị trí k rồi so logits đến hết k. Nếu chúng thay đổi quá sai số số học, kiểm tra causal mask.
- Thay nội dung vùng padding của Henc, giữ nguyên mask. Logits ở các vị trí đích hợp lệ phải ổn định.
- Thử học thuộc một batch nhỏ, rồi cho mô hình sinh từ BOS mà không cấp câu đúng. Phép thử này giúp tìm lỗi đường truyền, chưa đo khả năng khái quát.

[Collator](../../src/sign_to_speech/data/collate.py) · [Causal mask](../../src/sign_to_speech/models/layers/attention_masks.py) · [Cấu hình dự kiến](../../configs/model/text_decoder.yaml)

[Quay lại mục lục ôn bảo vệ](README.md)
