# 11 · Tái hiện thí nghiệm học thuộc 8 mẫu

Chạy từ thư mục gốc với môi trường đã cài các nhóm phụ thuộc data, ml và viz. Cần có 24 mẫu train cục bộ trong `data/samples/how2sign/v1` và tokenizer How2Sign v1. Script lấy đúng một batch từ train, không dùng validation hay test. Cấu hình nằm trong [overfit.yaml](../../configs/training/overfit.yaml).

## Đọc kết quả

Chạy `python scripts/overfit_sign_to_text.py` theo [script của dự án](../../scripts/overfit_sign_to_text.py). Mỗi lần chạy có thư mục riêng theo thời gian. Đối chiếu tên thư mục trong hai vị trí sau.

- `outputs/experiments/overfit_sign_to_text/<run>/` lưu 3 biểu đồ, lịch sử đánh giá trong metrics.csv, danh sách ID, dự đoán tại bước tốt nhất và tóm tắt JSON. Đối chiếu thứ tự ID với [bài 10](10-optimization.md) khi so sánh các lần chạy.
- `checkpoints/overfit_sign_to_text/<run>/best.pt` chứa trọng số, cấu hình Encoder, Decoder, mã kiểm tra tokenizer và chỉ số tốt nhất. Chọn nhiều câu khớp nhất, nếu bằng nhau thì chọn loss thấp hơn. File phục vụ suy luận, không chứa trạng thái optimizer để tiếp tục huấn luyện.

`reload_verified` bằng true khi một mô hình mới nạp lại checkpoint và sinh đúng các chuỗi ID đã lưu. Kiểm tra thêm `best.exact` để biết có bao nhiêu câu khớp tham chiếu. Hai điều kiện kiểm tra hai thuộc tính khác nhau. Giá trị loss trong CSV được đo khi tắt dropout và không làm mượt nhãn. Các biểu đồ chỉ mô tả batch train cố định.

## Kết quả đã lưu trên RTX 3050 Laptop

Mã lần chạy `20261225-201553-166488`, seed 42, PyTorch `2.12.1+cu130`. Chạy trên 8 mẫu train với 133 token hợp lệ. Bộ nhớ tensor cấp phát đỉnh trong quá trình huấn luyện là 258,01 MiB.

| Bước | Cross entropy | Token đúng khi cấp tiền tố | Chuỗi tự sinh khớp | Có EOS |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 9,181878 | 0/133 | 0/8 | 0/8 |
| 25 | 0,084542 | 132/133 | 7/8 | 8/8 |
| 50 | 0,004611 | 133/133 | 8/8 | 8/8 |

Mô hình mới nạp `best.pt` đã tái tạo cả 8 chuỗi. SHA-256 của tokenizer khớp với checkpoint và báo cáo. Khi trình bày biểu đồ, chỉ ba điểm trên là kết quả đo. Đoạn nối giữa các điểm không cho biết chính xác lúc nào mô hình bắt đầu khớp cả 8 câu.

**Giới hạn.** Dữ liệu dùng để đánh giá cũng là dữ liệu dùng để cập nhật trọng số. Lần chạy này kiểm tra khả năng ghi nhớ và khôi phục mô hình. Khi đánh giá khả năng dịch câu mới, cần báo cáo riêng trên validation và test.

[Quay lại mục lục](README.md)
