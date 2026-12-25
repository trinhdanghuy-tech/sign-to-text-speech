"""Thuật toán Greedy Decoding cho mô hình Sign-to-Text."""

import torch

from sign_to_speech.models.sign_to_text import SignToTextModel


@torch.inference_mode()
def greedy_decode(
    model: SignToTextModel,
    src_features: torch.Tensor,
    src_lengths: torch.Tensor,
    max_new_tokens: int | None = None,
) -> torch.Tensor:
    """Sinh chuỗi token bằng thuật toán Greedy Decoding.

    Encoder được thực hiện một lần cho toàn bộ batch.
    Decoder sinh tuần tự từng token cho đến khi tất cả mẫu
    gặp EOS hoặc đạt giới hạn độ dài.

    Args:
        model:
            Mô hình Sign-to-Text ở chế độ evaluation.

        src_features:
            Đặc trưng I3D [B, T, D].

        src_lengths:
            Độ dài hợp lệ của chuỗi nguồn [B].

        max_new_tokens:
            Số token tối đa được sinh, bao gồm EOS
            và không bao gồm BOS.

    Returns:
        Tensor token ID có dạng [B, L].
        Kết quả không chứa BOS khởi tạo.
        Các vị trí sau EOS được đệm bằng PAD.
    """

    if model.training:
        raise ValueError("Cần gọi model.eval() trước khi giải mã.")

    if max_new_tokens is None:
        limit = model.max_target_length
    else:
        limit = max_new_tokens

    if isinstance(limit, bool) or not isinstance(limit, int):
        raise TypeError("max_new_tokens phải là số nguyên.")

    if not 1 <= limit <= model.max_target_length:
        raise ValueError("Giới hạn số token sinh không hợp lệ.")

    # Bước 1: Mã hóa đặc trưng video một lần.
    memory, _, memory_padding_mask = model.encode(
        src_features,
        src_lengths,
    )

    batch_size = memory.size(0)

    device = memory.device

    # Bước 2: Khởi tạo chuỗi bằng BOS.
    generated_ids = torch.full(
        (batch_size, 1),
        fill_value=model.bos_id,
        dtype=torch.long,
        device=device,
    )

    # Theo dõi trạng thái kết thúc của từng mẫu.
    finished = torch.zeros(
        batch_size,
        dtype=torch.bool,
        device=device,
    )

    # Bước 3: Sinh tuần tự từng token.
    for _ in range(limit):
        logits, _ = model.decode(
            generated_ids,
            memory,
            memory_padding_mask,
        )

        # Chỉ lấy phân phối tại vị trí cuối cùng.
        next_token_logits = logits[:, -1, :].clone()

        # Không cho phép sinh PAD hoặc BOS.
        next_token_logits[:, model.pad_id] = -torch.inf

        next_token_logits[:, model.bos_id] = -torch.inf

        # Chọn token có điểm số lớn nhất.
        next_tokens = next_token_logits.argmax(dim=-1)

        # Các mẫu đã kết thúc chỉ nhận thêm PAD.
        next_tokens = next_tokens.masked_fill(
            finished,
            model.pad_id,
        )

        # Nối token mới vào chuỗi.
        generated_ids = torch.cat(
            [
                generated_ids,
                next_tokens.unsqueeze(1),
            ],
            dim=1,
        )

        # Cập nhật trạng thái kết thúc.
        finished = finished | next_tokens.eq(model.eos_id)

        # Dừng sớm khi toàn bộ batch đã sinh EOS.
        if finished.all():
            break

    # Loại bỏ BOS được sử dụng để khởi tạo.
    return generated_ids[:, 1:]
