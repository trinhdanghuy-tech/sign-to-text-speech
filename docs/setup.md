# Cài đặt trên Windows

[Trang chính](../README.md) · [Quy ước Git](../CONTRIBUTING.md)

Dùng **PowerShell**. Nếu đầu dòng chỉ có `D:\...>`, có thể bạn đang ở CMD. Gõ `powershell` để chuyển trước khi chạy các khối bên dưới. Không mở `Activate.ps1` bằng cách nhấp đúp.

## 1. Lấy mã nguồn

Máy đã có repository thì mở Terminal tại thư mục chứa `pyproject.toml` và sang bước 2. Thành viên mới có quyền truy cập chạy từ thư mục muốn chứa dự án.

```powershell
git clone https://github.com/trinhdanghuy-tech/sign-to-text-speech.git
Set-Location .\sign-to-text-speech
git switch develop
git status -sb
```

## 2. Tạo môi trường riêng

Dự án khai báo Python từ 3.10. Cấu hình tham chiếu đã chạy thử là Windows x64, Python 3.10.0 và RTX 3050 Laptop 4 GB. Dùng `py -0p` để xem các bản Python hiện có.

```powershell
if (-not (Test-Path .\.venv\Scripts\python.exe)) {
    py -3.10 -m venv .venv
}
if (-not (Test-Path .\.env)) {
    Copy-Item -LiteralPath .\.env.example -Destination .\.env
}
.\.venv\Scripts\Activate.ps1
python -c "import sys; print(sys.executable)"
```

Đường dẫn cần kết thúc bằng `.venv\Scripts\python.exe`. Nếu PowerShell chặn kích hoạt, thay `python` trong các lệnh bên dưới bằng `.\.venv\Scripts\python.exe`. Khi mở lại Terminal, chỉ cần kích hoạt lại môi trường đang có.

## 3. Chọn nhóm thư viện

**Chỉ phát triển package và viết test** — chạy hai lệnh sau. Nếu cần train hoặc chạy mô hình, làm thêm bước chọn PyTorch.

```powershell
python -m pip --require-virtualenv install --upgrade pip
python -m pip --require-virtualenv install -r requirements-dev.txt
```

[requirements.txt](../requirements.txt) cài package cơ bản. [requirements-dev.txt](../requirements-dev.txt) thêm pytest, pytest-cov và Ruff. Các nhóm khác nằm trong [pyproject.toml](../pyproject.toml).

**Chạy mô hình** — chọn đúng một lệnh PyTorch cho một môi trường mới. Nếu đã có bản hoạt động, giữ nguyên và sang lệnh cài các nhóm thư viện.

Với cấu hình NVIDIA đã kiểm thử của nhóm, dùng bản CUDA 13.0.

```powershell
python -m pip --require-virtualenv install "torch==2.12.1+cu130" --index-url https://download.pytorch.org/whl/cu130 --no-cache-dir
```

Nếu chỉ dùng CPU, chọn bản CPU.

```powershell
python -m pip --require-virtualenv install "torch==2.12.1" --index-url https://download.pytorch.org/whl/cpu --no-cache-dir
```

Máy có phiên bản Python hoặc GPU khác nên đối chiếu [bảng cài đặt PyTorch](https://pytorch.org/get-started/locally/). Sau khi đã chọn PyTorch, cài các nhóm còn lại.

```powershell
python -m pip --require-virtualenv install -e ".[dev,data,ml,viz,evaluation]" --no-cache-dir
```

## 4. Kiểm tra

```powershell
python -m pip check
python -c "import sign_to_speech as s; print(s.__file__)"
python -m ruff check src tests
```

Kỳ vọng pip báo `No broken requirements found` và import trỏ vào `src\sign_to_speech\__init__.py`. Sau khi cài nhóm ML, thử một lượt suy luận với tensor ngẫu nhiên.

```powershell
@'
import torch
from torch import nn

device = "cuda" if torch.cuda.is_available() else "cpu"
print(torch.__version__, torch.version.cuda, device)
if device == "cuda":
    print(torch.cuda.get_device_name(0))
layer = nn.TransformerEncoderLayer(256, 4, 1024, batch_first=True)
encoder = nn.TransformerEncoder(layer, 2).to(device).eval()
with torch.inference_mode():
    x = torch.randn(4, 120, 256, device=device)
    y = encoder(x)
assert y.shape == x.shape and torch.isfinite(y).all()
print(y.shape, y.device)
'@ | python -
```

Nếu mục tiêu là chạy GPU, kiểm tra dòng cuối có `cuda:0`. Kết quả `cpu` chỉ xác nhận đường chạy CPU. Các kích thước 4, 120 và 256 dành cho kiểm tra môi trường, không phải kích thước mặc định của How2Sign.

## 5. Kiểm tra cấu hình cục bộ

| Biến trong [.env.example](../.env.example) | Cách dùng dự kiến |
| --- | --- |
| `DATA_DIR`, `RAW_DATA_DIR`, `PROCESSED_DATA_DIR` | Trỏ đến dữ liệu trên từng máy |
| `TOKENIZER_DIR`, `SPEECH_UNITS_DIR` | Nơi lưu tokenizer và nhãn âm thanh |
| `CHECKPOINT_DIR`, `OUTPUT_DIR` | Nơi lưu trọng số và kết quả |
| `DEVICE` | Giữ `auto` cho đến khi cần chọn thiết bị cụ thể |
| `HF_TOKEN` | Để trống nếu không cần xác thực |

Các biến này là quy ước cấu hình. Mã đọc cấu hình tập trung chưa được triển khai. Trên Kaggle, dùng đường dẫn Input thực tế của phiên chạy. Không đưa `.env` cá nhân vào notebook.
