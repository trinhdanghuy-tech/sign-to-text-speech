# Thực nghiệm trên Kaggle

[Trang chính](../README.md) · [Kiến trúc](architecture.md) · [Mẫu nhật ký](experiment-template.md)

Nhóm ưu tiên chạy mô hình Two-Pass. Chưa có notebook huấn luyện hoặc checkpoint trong repository. Bắt đầu bằng việc kiểm tra dữ liệu, sau đó mới chốt thiết kế mô hình.

## 1. Khảo sát đầu vào trên CPU

Tạo notebook riêng tư và gắn [bộ How2Sign dự kiến](https://www.kaggle.com/datasets/rabeyaakter23/how2sign-i3d-features-mediapipe-features) vào Input. Chạy ô sau để xem cấu trúc thật mà không đọc toàn bộ dữ liệu vào RAM.

```python
from itertools import islice
from pathlib import Path

root = Path("/kaggle/input")
for source in sorted(root.iterdir()):
    print(source.name)
    files = (p for p in source.rglob("*") if p.is_file())
    for path in islice(files, 12):
        print("  ", path.relative_to(source), path.stat().st_size, "bytes")
```

Đoạn trên chỉ liệt kê tối đa 12 tệp đầu mỗi nguồn. Kiểm tra tiếp metadata và các thư mục khác trước khi kết luận thiếu transcript hay audio. Ghi kết quả vào [bảng kiểm tra dữ liệu](architecture.md). Tên notebook gợi ý là `01_how2sign_eda.ipynb`.

## 2. Chuẩn bị một lần chạy

1. Từ thư mục gốc trên máy, chạy `git status --short` và `git rev-parse HEAD`. Nếu còn sửa đổi chưa commit thì mã commit chưa đại diện đầy đủ cho lần chạy.
2. Chuyển đúng phiên bản mã nguồn sang Kaggle theo phương thức nhóm được phép sử dụng. Ghi đường dẫn Input, phiên bản dataset và phiên bản notebook. Không dán token vào code hoặc output.
3. Kiểm tra phiên bản Python, PyTorch, CUDA và thiết bị thực tế. Khi đã có PyTorch phù hợp trên Kaggle, giữ môi trường đó và chỉ cài phần còn thiếu. Không dùng nguyên bộ thư viện Windows trên Kaggle.
4. Sao chép [mẫu nhật ký](experiment-template.md) thành `docs/experiments/YYYYMMDD-ten-thu-nghiem-seed42.md`. Tạo thư mục khi có lần chạy đầu tiên. Mỗi lượt cần một mã riêng. Ghi rõ biến nào thay đổi giữa hai lượt.

## 3. Chạy và lưu kết quả

- **Dữ liệu** · Giữ split đã xác minh. Chỉ học từ điển và các phép biến đổi cần fit trên tập train. Ghi rõ các mẫu bị loại và nguyên nhân.
- **Huấn luyện** · Ghi seed, batch size, số epoch, learning rate, độ chính xác số, cấu hình attention và trọng số loss. Lưu riêng loss văn bản và loss âm thanh.
- **Chọn checkpoint** · Chốt tiêu chí trên validation trước khi đánh giá test. Giữ checkpoint tốt nhất cùng cấu hình, tokenizer, bảng mã âm thanh và phiên bản vocoder tương ứng.
- **Bàn giao** · Lưu tệp cần giữ trong `/kaggle/working` và kiểm tra Output của phiên bản đã lưu trước khi kết thúc. Ghi liên kết mà thành viên được phép truy cập vào nhật ký. Thử nạp lại checkpoint từ một phiên sạch.

## 4. Báo cáo chỉ số

| Chỉ số | Cần ghi kèm |
| --- | --- |
| BLEU-4 | Điểm toàn corpus, số câu, cách chuẩn hóa và chữ ký SacreBLEU |
| ROUGE-L | F1, cách lấy trung bình và thang điểm |
| ASR-BLEU | Model ASR, cấu hình giải mã, nguồn âm thanh và transcript tham chiếu |
| Độ trễ | Thiết bị, batch size, số lượt, thời gian làm nóng, trung vị và p95 nếu đủ mẫu |

Tách thời gian suy luận model khỏi thời gian từ lúc kết thúc ký hiệu đến lúc loa phát tiếng. Đồng bộ CUDA trước và sau phép đo GPU. Ghi **chưa đo** nếu thiếu kết quả và **không áp dụng** nếu mô hình không có đầu ra tương ứng. Không điền số 0 thay cho dữ liệu thiếu.

Khi bổ sung Cascaded, Direct S2U hoặc Parallel Multi-Task, đối chiếu cùng tập dữ liệu, cách giải mã và cách tính điểm. Kết quả trích từ bài báo cần dẫn nguồn và đặt riêng khỏi số nhóm tự đo.
