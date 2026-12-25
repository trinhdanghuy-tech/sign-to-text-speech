# Sign-to-Text-and-Speech

Đồ án Học máy nâng cao của nhóm 4 thành viên. Mục tiêu là dịch một đoạn ngôn ngữ ký hiệu Mỹ (ASL) liên tục thành **một câu tiếng Anh và giọng nói tương ứng**.

**Trạng thái** · Đã khởi tạo Python package và kiểm tra Transformer Encoder với tensor ngẫu nhiên trên RTX 3050 Laptop. Nhóm chưa huấn luyện mô hình dịch, chưa có điểm đánh giá trên How2Sign và chưa triển khai ứng dụng demo.

## Bắt đầu làm việc

| Bạn cần làm gì? | Đọc ở đâu? |
| --- | --- |
| Clone dự án, cài CPU hoặc CUDA và kiểm tra môi trường | [Cài đặt trên Windows](docs/setup.md) |
| Tạo nhánh, đặt tên commit, gửi và duyệt PR | [Quy ước đóng góp](CONTRIBUTING.md) |
| Hiểu hai lượt giải mã và kiểm tra dữ liệu đầu vào | [Kiến trúc và dữ liệu](docs/architecture.md) |
| Ôn lý thuyết, tính kích thước tensor và luyện trả lời hội đồng | [Ôn bảo vệ đồ án](docs/defense/README.md) |
| Chạy thí nghiệm trên Kaggle và bàn giao kết quả | [Quy trình thực nghiệm](docs/experiments.md) |
| Ghi lại một lần chạy | [Mẫu nhật ký thực nghiệm](docs/experiment-template.md) |

Nếu đã cài dự án, mở PowerShell tại thư mục gốc và chạy nhanh ba lệnh sau.

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip check
python -c "import sign_to_speech as s; print(s.__file__)"
```

## Mục tiêu gần nhất

Ưu tiên **Two-Pass Multi-Task Transformer**. Trước khi chọn kích thước đầu vào, nhóm cần kiểm tra [bộ How2Sign trên Kaggle](https://www.kaggle.com/datasets/rabeyaakter23/how2sign-i3d-features-mediapipe-features) và nối được bằng ID ít nhất một đoạn ký hiệu với câu tiếng Anh tương ứng. Nhánh âm thanh còn cần xác minh nguồn audio hoặc nhãn speech units cùng đoạn.

## Cấu trúc dự án

| Đường dẫn | Phạm vi |
| --- | --- |
| [src/sign_to_speech](src/sign_to_speech/) | Mã Python dùng chung cho dữ liệu, mô hình, huấn luyện và suy luận |
| [configs](configs/) | Cấu hình dữ liệu, mô hình và huấn luyện |
| [notebooks](notebooks/) · [scripts](scripts/) | Khảo sát, chạy thử và các điểm vào của chương trình |
| [tests](tests/) | Kiểm thử có thể chạy lại |
| [backend](backend/) · [frontend](frontend/) | Vị trí dự kiến cho API và giao diện webcam |
| [data](data/) · [checkpoints](checkpoints/) · [outputs](outputs/) | Dữ liệu, trọng số và kết quả lưu riêng ngoài Git |

Các thư mục chỉ có `.gitkeep` hoặc `__init__.py` là phần khung. Dự án chưa có lệnh train hay demo hoàn chỉnh.
