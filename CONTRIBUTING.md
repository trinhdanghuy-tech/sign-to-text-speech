# Quy ước làm việc nhóm

[Trang chính](README.md) · [Cài đặt](docs/setup.md) · [Thực nghiệm](docs/experiments.md)

## 1. Chọn nhánh

`main` giữ phiên bản ổn định để bảo vệ. `develop` tích hợp công việc của nhóm. Mỗi nhiệm vụ bắt đầu bằng một nhánh ngắn từ `develop` và kết thúc bằng Pull Request (PR) về `develop`. Khi đã kiểm thử bản tích hợp, nhóm mở PR từ `develop` vào `main`.

| Nhánh | Khi nào dùng | Ví dụ |
| --- | --- | --- |
| `feature/` | Thêm chức năng | `feature/how2sign-loader` |
| `fix/` | Sửa lỗi | `fix/padding-mask` |
| `experiment/` | Thử giả thuyết | `experiment/loss-alpha` |
| `docs/` | Cập nhật tài liệu | `docs/kaggle-setup` |

Dùng tiếng Anh, chữ thường và dấu gạch nối. Trước khi bắt đầu, báo nhóm tên nhánh và phần mình phụ trách. Khi thay đổi đầu vào của module dùng chung, thống nhất với người dùng đầu ra đó.

## 2. Bắt đầu công việc

Chạy từ thư mục gốc trong PowerShell. Nếu `git status` cho thấy thay đổi đang làm dở, lưu chúng trên đúng nhánh trước khi chuyển.

```powershell
git status -sb
git switch develop
git pull --ff-only origin develop
git switch -c feature/how2sign-loader
```

Nếu nhánh đã có trên máy, dùng `git switch feature/how2sign-loader`. Nếu chỉ có trên GitHub, chạy `git fetch origin` rồi `git switch --track origin/feature/how2sign-loader`.

## 3. Viết code và đặt tên commit

- Tên file, hàm và biến dùng `snake_case`. Tên lớp dùng `PascalCase`. Hằng số dùng `UPPER_CASE`.
- Dùng import từ `sign_to_speech`. Đặt logic tái sử dụng trong `src/`, giữ notebook cho thao tác chạy thử và phân tích.
- Ghi rõ thứ tự chiều, kiểu dữ liệu và ý nghĩa của mask ở hàm xử lý tensor. Đặt siêu tham số trong cấu hình, tránh đường dẫn tuyệt đối theo máy cá nhân.
- Mỗi commit giải quyết một việc. Viết tiêu đề tiếng Anh theo dạng `type(scope): mô tả ngắn`. Có thể bỏ scope.

| Loại | Ví dụ |
| --- | --- |
| `feat` | `feat(data): load paired How2Sign clips and transcripts` |
| `fix` | `fix(model): mask padded frames in cross-attention` |
| `test` | `test(data): cover missing transcript IDs` |
| `docs` | `docs: document the Kaggle workflow` |
| `refactor` | `refactor(audio): separate unit extraction from decoding` |
| `perf` | `perf(data): cache normalized landmarks` |
| `chore` | `chore: update development dependencies` |

## 4. Kiểm tra và gửi PR

Với thay đổi Python, chạy các lệnh sau trong môi trường đã cài nhóm `dev`.

```powershell
python -m ruff check src tests
python -m ruff format --check src tests
python -m pytest
```

Nếu pytest báo `no tests ran`, ghi rõ chưa có test và mô tả cách kiểm tra thủ công. Với PR chỉ sửa tài liệu, kiểm tra liên kết và các lệnh được nêu. Với notebook, xóa output chứa token, dữ liệu gốc hoặc thông tin cá nhân trước khi commit.

Ví dụ sau áp dụng khi bạn đã tạo hai file tương ứng. Thay đường dẫn và tên nhánh theo nhiệm vụ thực tế.

```powershell
git add -- src/sign_to_speech/data/how2sign.py tests/test_how2sign.py
git diff --cached --stat
git diff --cached --check
git diff --cached
git commit -m "feat(data): load paired How2Sign clips and transcripts"
git push -u origin feature/how2sign-loader
```

Nếu chọn nhầm file, dùng `git restore --staged -- <đường-dẫn>` để bỏ khỏi vùng chờ commit và giữ nội dung trên máy.

Trên [GitHub Pull Requests](https://github.com/trinhdanghuy-tech/sign-to-text-speech/pulls), chọn **base = develop** và **compare = nhánh vừa push**. Điền [mẫu PR](.github/pull_request_template.md), nhờ một thành viên khác xem thay đổi và thử lại. Đây là quy ước nhóm, chưa xác nhận GitHub đã bật bảo vệ nhánh.

## 5. Khi có xung đột

Trên nhánh công việc đã commit sạch, lấy thay đổi mới nhất.

```powershell
git fetch origin
git merge origin/develop
```

Nếu có conflict, xem `git status`, xử lý từng file cùng người sửa, chạy lại kiểm thử, rồi `git add` các file đã giải quyết và `git merge --continue`. Muốn hủy lần merge đang dở, dùng `git merge --abort`. Tránh force-push lên nhánh dùng chung.

Sau khi PR đã merge, chuyển về `develop` và chạy `git pull --ff-only origin develop` trước khi tạo nhánh tiếp theo.

## 6. Nội dung giữ ngoài Git

Không commit `.env`, `.venv/`, khóa API, thông tin đăng nhập Kaggle, dữ liệu người tham gia hoặc checkpoint. Kiểm tra cả output notebook và tệp đính kèm PR. Chỉ lưu tên biến và giá trị mẫu an toàn trong `.env.example`. Nếu đã đẩy nhầm token, thu hồi hoặc đổi token ngay và báo nhóm xử lý lịch sử Git.
