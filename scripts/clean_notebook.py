"""Loại bỏ kết quả thực thi khỏi Jupyter Notebook trước khi commit."""

import argparse
import json
from pathlib import Path


def clean_notebook(notebook_path: Path) -> None:
    """Làm sạch output và thông tin thực thi của notebook."""

    if not notebook_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy notebook: {notebook_path}")

    if notebook_path.suffix.lower() != ".ipynb":
        raise ValueError("Tệp đầu vào phải có định dạng .ipynb")

    original_size = notebook_path.stat().st_size

    with notebook_path.open("r", encoding="utf-8") as file:
        notebook = json.load(file)

    original_sources = [cell.get("source", []) for cell in notebook["cells"]]

    code_cell_count = 0
    removed_outputs = 0

    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue

        code_cell_count += 1

        removed_outputs += len(cell.get("outputs", []))

        # Xóa kết quả thực thi
        cell["outputs"] = []

        # Xóa thứ tự thực thi
        cell["execution_count"] = None

        # Xóa thông tin thời gian thực thi
        metadata = cell.get("metadata", {})

        metadata.pop("execution", None)
        metadata.pop("ExecuteTime", None)

    # Loại bỏ trạng thái widget đã được lưu
    notebook.get("metadata", {}).pop("widgets", None)

    # Kiểm tra tính toàn vẹn trước khi ghi
    cleaned_sources = [cell.get("source", []) for cell in notebook["cells"]]

    if original_sources != cleaned_sources:
        raise RuntimeError("Nội dung mã nguồn của notebook đã bị thay đổi.")

    # Ghi ra tệp tạm trước khi thay thế tệp chính
    temporary_path = notebook_path.with_suffix(".ipynb.tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(notebook, file, ensure_ascii=False, indent=1)
        file.write("\n")

    # Đọc lại tệp tạm để kiểm tra
    with temporary_path.open("r", encoding="utf-8") as file:
        verified_notebook = json.load(file)

    if [cell.get("source", []) for cell in verified_notebook["cells"]] != original_sources:
        raise RuntimeError("Kiểm tra mã nguồn sau khi ghi thất bại.")

    if any(
        cell.get("outputs")
        for cell in verified_notebook["cells"]
        if cell.get("cell_type") == "code"
    ):
        raise RuntimeError("Notebook vẫn còn output.")

    temporary_path.replace(notebook_path)

    cleaned_size = notebook_path.stat().st_size

    reduction = (original_size - cleaned_size) / original_size * 100

    print("=" * 65)
    print("KẾT QUẢ LÀM SẠCH NOTEBOOK")
    print("=" * 65)

    print(f"Tên notebook: {notebook_path.name}")
    print(f"Tổng số cell: {len(notebook['cells'])}")
    print(f"Số cell code: {code_cell_count}")
    print(f"Số output đã loại bỏ: {removed_outputs}")
    print(f"Dung lượng ban đầu: {original_size / 1024**2:.3f} MB")
    print(f"Dung lượng sau xử lý: {cleaned_size / 1024**2:.3f} MB")
    print(f"Tỷ lệ giảm dung lượng: {reduction:.2f}%")

    print("=" * 65)
    print("Làm sạch notebook thành công!")
    print("=" * 65)


def main() -> None:
    """Điểm khởi chạy chương trình."""

    parser = argparse.ArgumentParser(description="Làm sạch Jupyter Notebook trước khi commit.")

    parser.add_argument("notebook", type=Path, help="Đường dẫn đến notebook cần làm sạch.")

    args = parser.parse_args()

    clean_notebook(args.notebook)


if __name__ == "__main__":
    main()
