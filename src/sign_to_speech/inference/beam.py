"""Giải mã beam search theo batch cho Sign-to-Text."""

import math

import torch

from sign_to_speech.inference.greedy import greedy_decode
from sign_to_speech.models.sign_to_text import SignToTextModel


@torch.inference_mode()
def beam_decode(
    model: SignToTextModel,
    src_features: torch.Tensor,
    src_lengths: torch.Tensor,
    beam_size: int = 3,
    length_penalty: float = 0.6,
    max_new_tokens: int | None = None,
    block_trigrams: bool = False,
) -> torch.Tensor:
    """Giữ K chuỗi mỗi mẫu, gồm cả chuỗi đã kết thúc.

    Điểm = tổng log xác suất / ((5 + L) / 6) ** alpha.
    L tính cả EOS, bỏ BOS và PAD. Đầu ra [batch, length] như greedy.
    block_trigrams chặn cụm ba token BPE lặp trong từng ứng viên.
    """
    if type(beam_size) is not int or not 1 <= beam_size <= model.vocab_size - 2:
        raise ValueError("Invalid beam_size")
    if not math.isfinite(length_penalty) or length_penalty < 0:
        raise ValueError("Invalid length_penalty")
    if beam_size == 1:
        if block_trigrams:
            raise ValueError("Trigram blocking requires beam_size > 1")
        return greedy_decode(model, src_features, src_lengths, max_new_tokens)
    limit = model.max_target_length if max_new_tokens is None else max_new_tokens
    if type(limit) is not int or not 1 <= limit <= model.max_target_length:
        raise ValueError("Invalid max_new_tokens")
    if model.training:
        raise ValueError("Call model.eval() before decoding")

    memory, _, mask = model.encode(src_features, src_lengths)
    batch = memory.size(0)
    device = memory.device
    ids = torch.full((batch, 1, 1), model.bos_id, device=device, dtype=torch.long)
    scores = torch.zeros((batch, 1), device=device)
    lengths = torch.zeros_like(scores)
    done = torch.zeros_like(scores, dtype=torch.bool)
    for step in range(limit):
        logits, _ = model.decode(ids.flatten(0, 1), memory, mask)
        probs = logits[:, -1].float().log_softmax(-1).view(batch, ids.size(1), -1)
        probs[:, :, [model.pad_id, model.bos_id]] = -torch.inf
        if block_trigrams and step >= 3:
            triples = ids[:, :, 1:].unfold(-1, 3, 1)
            matches = (triples[..., :2] == ids[..., None, -2:]).all(-1)
            blocked = triples[..., 2].masked_fill(~matches, model.pad_id)
            probs.scatter_(-1, blocked, -torch.inf)
        # Chuỗi đã kết thúc chỉ được thêm PAD với chi phí bằng 0.
        probs.masked_fill_(done.unsqueeze(-1), -torch.inf)
        probs[:, :, model.pad_id].masked_fill_(done, 0)
        raw = scores.unsqueeze(-1) + probs
        lengths = lengths + (~done).float()
        rank = raw / ((5 + lengths.unsqueeze(-1)) / 6).pow(length_penalty)
        indices = rank.flatten(1).topk(beam_size, dim=1).indices
        parent = indices // model.vocab_size
        token = indices % model.vocab_size
        scores = raw.flatten(1).gather(1, indices)
        lengths = lengths.gather(1, parent)
        done = done.gather(1, parent) | token.eq(model.eos_id)
        prefix = ids.gather(1, parent.unsqueeze(-1).expand(-1, -1, ids.size(-1)))
        ids = torch.cat((prefix, token.unsqueeze(-1)), dim=-1)
        if done.all():
            break
        if step == 0:
            memory = memory.repeat_interleave(beam_size, dim=0)
            mask = mask.repeat_interleave(beam_size, dim=0)
    best = ids[:, 0, 1:]
    return best[:, : best.ne(model.pad_id).sum(1).max().item()]
