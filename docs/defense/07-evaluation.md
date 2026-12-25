# 07 · Kiểm thử kỹ thuật và đánh giá chất lượng dịch

**Câu cần nhớ.** Mỗi con số chỉ trả lời một câu hỏi. Khi báo cáo cần nêu tập dữ liệu, chế độ chạy và phép đo.

## Bằng chứng đã có tại mốc 25/12/2026

| Kết quả từ log                                         | Kết luận có thể bảo vệ                                                                        | Giới hạn                                      |
| ------------------------------------------------------ | --------------------------------------------------------------------------------------------- | --------------------------------------------- |
| 381/381 test đạt, coverage 98% ở mốc Encoder `6b9d4f1` | Các trường hợp đã viết chạy đạt, 12/744 câu lệnh chưa được thực thi                           | Chưa bao gồm bộ test riêng cho TokenEmbedding |
| 24 train và 8 validation, 4 batch                      | Encoder và embedding tương thích về chiều, mask và giá trị hữu hạn                            | Chưa chạy Text Decoder                        |
| 65,73 MB peak allocated trên RTX 3050                  | Đỉnh bộ nhớ tensor do PyTorch ghi nhận trong lần chạy tích hợp ở eval, không gradient         | Không dự báo đủ VRAM lúc train                |
| Diagnostic loss embedding 2,752243                     | MSE với mục tiêu ngẫu nhiên giúp kiểm tra backward                                            | Không dùng để so chất lượng với loss Encoder  |
| Gradient norm embedding 1,029142 và PAD 0              | Có gradient trong bảng embedding, hàng đệm không nhận gradient từ phép tra cứu trong test này | Chưa kiểm tra sau khi chia sẻ trọng số        |

## Kể lại một lỗi nhóm đã xử lý

**Hiện tượng.** Cùng mẫu dài 34 bước, chạy riêng và chạy trong batch đệm tới 512 cho ra 9 × 256 = 2.304 giá trị hợp lệ. Có 24 phần tử vượt ngưỡng so sánh. Sai lệch tuyệt đối lớn nhất khoảng 0,000265.

**Đặt hai giả thuyết.** Có thể nội dung padding lọt vào kết quả, hoặc GPU tính hơi khác khi đổi kích thước tensor.

1. Giữ shape và độ dài, thay phần đệm bằng 1.000. Sai lệch đầu ra bằng 0. Điều này kiểm tra trực tiếp ảnh hưởng của nội dung đệm.
2. Chạy ở `eval()` để tắt dropout và dùng `no_grad()` để tránh lưu đồ thị gradient. Hai thao tác có tác dụng khác nhau.
3. Đối chiếu CPU và GPU. Khi tắt TF32 của cuDNN, sai lệch ở mẫu đầu giảm còn khoảng 0,000002503. Lần kiểm tra cả 8 mẫu với FP32 cho sai lệch lớn nhất 0,000003576. Giữ nguyên `atol = rtol = 1e-4`.

**Kết luận.** Kết quả phù hợp với sai số số học phụ thuộc cách tính của GPU trong phép thử này. Fixture khôi phục tùy chọn TF32 sau test. Quyết định dùng độ chính xác nào khi train cần xem thêm tốc độ, bộ nhớ và độ ổn định.

## Sau khi có mô hình dịch

- **Cross entropy** đo mức mô hình gán xác suất cho token đúng dưới tiền tố được cung cấp. Loss giảm chưa đảm bảo mô hình tự sinh được câu.
- **BLEU-4** kết hợp độ chính xác n-gram từ 1 tới 4 có giới hạn số lần khớp, kèm hệ số phạt câu quá ngắn. Nên tính trên toàn tập và ghi cấu hình tách token, hoa thường và phiên bản công cụ.
- **ROUGE-L** dựa trên dãy con chung dài nhất có giữ thứ tự. Ghi rõ cách tổng hợp F1. Hai câu đồng nghĩa dùng từ khác nhau vẫn có thể bị chấm thấp.
- **Giọng nói** có thể đánh giá qua bản chép lại bằng ASR so với câu tham chiếu. Phép đo chịu ảnh hưởng của mô hình ASR. Cần kiểm tra riêng độ dễ nghe và độ trễ.

Chọn checkpoint theo validation. Khi đánh giá cuối, sinh từ BOS, giải mã BPE, so với bản dịch gốc và báo cáo riêng các câu sinh chạm giới hạn 128. Ghi cả ví dụ sai như mất phủ định hoặc sai số lượng. Chưa có điểm BLEU, ROUGE-L hay ASR-BLEU ở mốc này.

[Kiểm thử Encoder](../../tests/test_sign_encoder.py) · [Kiểm thử mask](../../tests/test_attention_masks.py) · [Quy trình thí nghiệm](../experiments.md)

## Phương pháp đánh giá Sign-to-Text

Dự án sử dụng hai hình thức đánh giá:

1. Teacher-forced evaluation:
   - Cross Entropy Loss.
   - Token Accuracy.

2. Autoregressive evaluation:
   - Corpus BLEU-1 đến BLEU-4.
   - ROUGE-L F1.
   - Exact Match.
   - EOS Rate.

BLEU sử dụng SacreBLEU, tokenizer 13a,
phân biệt chữ hoa và chữ thường.

ROUGE-L sử dụng rouge-score với use_stemmer=False.

Tất cả chỉ số chất lượng dịch được biểu diễn
trên thang điểm 0-100.

Các câu dự đoán được sinh bằng Greedy Decoding.
Mô hình không được cung cấp câu tham chiếu
trong quá trình sinh văn bản.

## Tại sao không chỉ sử dụng Accuracy?

Token Accuracy đo khả năng dự đoán token khi mô hình
được cung cấp tiền tố đúng.

Trong thực tế, mô hình phải sử dụng các token do
chính nó sinh ra để dự đoán token tiếp theo.

BLEU và ROUGE-L giúp đánh giá chất lượng câu hoàn chỉnh
trong điều kiện suy luận tự hồi quy.

## Tại sao Corpus BLEU không được tính trung bình từng batch?

BLEU phụ thuộc vào thống kê n-gram và brevity penalty
trên toàn bộ corpus.

Tính riêng từng batch rồi lấy trung bình có thể
cho kết quả khác với Corpus BLEU.

[Quay lại mục lục ôn bảo vệ](README.md)
