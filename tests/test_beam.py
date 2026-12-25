"""Kiểm tra beam search trên phân phối biết trước."""

from unittest.mock import Mock

import pytest
import torch

from sign_to_speech.inference.beam import beam_decode


@pytest.fixture
def case():
    model = Mock(training=False, pad_id=0, bos_id=2, eos_id=3, vocab_size=6, max_target_length=5)
    x = torch.arange(2).view(2, 1, 1)
    lengths = torch.ones(2, dtype=torch.long)
    model.encode.return_value = x, lengths, torch.zeros(2, 1, dtype=torch.bool)

    def decode(ids, memory, mask):
        assert len(ids) == len(memory) == len(mask)
        logits = torch.full((*ids.shape, 6), -100.0)
        for i, seq in enumerate(ids.tolist()):
            if len(seq) == 1:
                if memory[i].item():
                    logits[i, -1, [3, 4]] = torch.tensor([0.0, -4.0])
                else:
                    logits[i, -1, [4, 5]] = torch.tensor([0.1, 0.0])
            elif seq[-1] == 4:
                logits[i, -1, [3, 5]] = torch.tensor([0.1, 0.0])
            else:
                logits[i, -1, 3] = 0
        return logits, None

    model.decode.side_effect = decode
    return model, x, lengths


def test_beam_recovers_better_sequence(case):
    assert beam_decode(*case, beam_size=2).tolist() == [[5, 3], [3, 0]]
    case[0].encode.assert_called_once()
    assert beam_decode(*case, beam_size=1).tolist() == [[4, 3], [3, 0]]


def test_length_limit(case):
    assert beam_decode(*case, beam_size=2, max_new_tokens=1).tolist() == [[4], [3]]


def test_penalty_and_special_tokens(case):
    def decode(ids, *args):
        logits = torch.full((*ids.shape, 6), -100.0)
        if ids.size(1) == 1:
            logits[:, -1, [0, 2, 3, 4]] = torch.tensor([1.0, 1.0, 0.05, 0.0])
        else:
            logits[:, -1, 3] = 0
        return logits, None

    case[0].decode.side_effect = decode
    assert beam_decode(*case, beam_size=2, length_penalty=0).tolist() == [[3], [3]]
    assert beam_decode(*case, beam_size=2, length_penalty=1).tolist() == [[4, 3], [4, 3]]


@pytest.mark.parametrize(
    "options",
    [
        {"beam_size": 0},
        {"beam_size": 5},
        {"beam_size": True},
        {"length_penalty": -1},
        {"length_penalty": float("nan")},
        {"max_new_tokens": 6},
        {"max_new_tokens": 0},
    ],
)
def test_bad_options(case, options):
    with pytest.raises(ValueError):
        beam_decode(*case, **options)


def test_training_mode(case):
    case[0].training = True
    with pytest.raises(ValueError):
        beam_decode(*case)


def test_trigram_blocking(case):
    def decode(ids, memory, mask):
        logits = torch.full((*ids.shape, 6), -100.0)
        logits[:, -1, 3] = 0
        logits[:, -1, 4] = 6
        return logits, None

    case[0].decode.side_effect = decode
    assert beam_decode(*case, beam_size=2).tolist() == [[4] * 5] * 2
    assert beam_decode(*case, beam_size=2, block_trigrams=True).tolist() == [[4, 4, 4, 3]] * 2
    with pytest.raises(ValueError):
        beam_decode(*case, beam_size=1, block_trigrams=True)
