# 02 · How2Sign, làm sạch và kiểm soát rò rỉ dữ liệu

**Câu cần nhớ.** Đơn vị dự đoán là một đoạn có bản dịch. Một video nguồn có thể cung cấp nhiều đoạn, nên kiểm tra ID mẫu thôi chưa đủ.

## Giải thích các con số trên slide

| Tập | Mẫu sau làm sạch | Video nguồn suy ra từ ID | Lượt từ | Mẫu dùng sau lọc train |
| --- | ---: | ---: | ---: | ---: |
| Train | 30.342 | 2.160 | 538.507 | 30.320 |
| Validation | 1.713 | 115 | 30.162 | 1.713 |
| Test | 2.322 | 149 | 41.102 | Giữ 2.322 tham chiếu |

- EDA cách ly 4 bản ghi train, từ 30.346 còn 30.342. Có 191 văn bản được sửa mã hóa trên cả ba tập. Sửa nội dung và loại bản ghi là hai phép xử lý khác nhau.
- Tổng sau làm sạch là **34.377 mẫu**, 609.771 lượt từ. Chạy lại chuẩn hóa trên dữ liệu đã xử lý cho 0 câu thay đổi, 0 câu rỗng. Đây là kiểm tra tính ổn định của phép chuẩn hóa.
- Tokenizer học từ cả 30.342 bản dịch train. Khi xây dựng Dataset để huấn luyện mô hình dịch, 22 mẫu có độ dài Decoder vượt 128 được loại. Còn **30.320 mẫu**. Quy tắc này tránh cắt mất cuối câu nhưng làm giảm đại diện của câu dài.
- 12 tiêu chí chất lượng đều đạt trong lần EDA đã ghi. SHA-256 đối chiếu nội dung file với manifest đã xuất. Việc này không phát hiện được mọi nhãn dịch sai về nghĩa.

## Có rò rỉ dữ liệu không?

Không tìm thấy ID mẫu hay ID video nguồn trùng nhau giữa các cặp tập theo cách tách ID hiện tại. Vẫn có 43/1.713 mẫu validation và 70/2.322 mẫu test có câu đã xuất hiện trong train. Ví dụ `Hi!` có thể được nhiều người ký hiệu ở nhiều video khác nhau.

**Cách trả lời an toàn.** Nhóm đã kiểm tra hai mức ID và thống kê trùng văn bản riêng. Chưa đủ thông tin để khẳng định người ký hiệu độc lập giữa các tập. Muốn chứng minh cần định danh người ký hiệu đáng tin cậy. Có thể báo cáo thêm điểm trên nhóm câu mới.

## Vì sao chỉ kiểm tra 32 mẫu cục bộ?

Bộ mẫu chọn theo bốn khoảng độ dài 1–64, 65–128, 129–512 và trên 512. Mỗi khoảng lấy 6 mẫu train và 2 validation để kiểm tra cả trường hợp biên. Có 8/32 chuỗi dài vượt 512 do cách chọn. Trên toàn train, thống kê theo metadata là 969/30.342, khoảng 3,19%. Không suy rộng tỷ lệ 25% của bộ mẫu.

**Train** dùng để học tham số. **Validation** dùng chọn cấu hình và checkpoint. **Test** dành cho đánh giá cuối khi đã chốt mô hình. Thống kê mô tả cấu trúc tập test trong EDA không phải kết quả chất lượng dịch.

## Khi cần mở minh chứng

[Notebook EDA](../../notebooks/01_how2sign_eda.ipynb) · [Manifest](../../src/sign_to_speech/data/manifest.py) · [Dataset](../../src/sign_to_speech/data/dataset.py) · [Cấu hình](../../configs/data/how2sign.yaml)

Các báo cáo cục bộ `outputs/eda/reports/leakage_summary.csv` và `cleaning_comparison.csv` lưu số liệu EDA. Thư mục kết quả được Git bỏ qua. Khi trình chiếu, chuẩn bị sẵn bản có output.

[Quay lại mục lục ôn bảo vệ](README.md)
