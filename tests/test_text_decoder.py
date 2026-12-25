"""Kiểm thử Transformer Decoder sinh văn bản."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from sign_to_speech.models.decoders.text_decoder import TextDecoder
from sign_to_speech.utils.config import PROJECT_ROOT, load_yaml


@pytest.fixture
def decoder_config():
    return load_yaml(PROJECT_ROOT / "configs/model/text_decoder.yaml")


@pytest.fixture
def decoder(decoder_config):
    model = TextDecoder(decoder_config)
    model.eval()

    return model


@pytest.fixture
def decoder_inputs():
    ids = torch.tensor(
        [
            [2, 10, 11, 12],
            [2, 20, 0, 0],
        ]
    )

    memory = torch.randn(2, 5, 256)

    mask = torch.tensor(
        [
            [False, False, False, False, False],
            [False, False, False, True, True],
        ]
    )

    return ids, memory, mask


def test_configuration(decoder):
    assert decoder.d_model == 256
    assert decoder.vocab_size == 4096
    assert decoder.num_layers == 3
    assert decoder.nhead == 4
    assert decoder.max_target_length == 128


def test_parameter_count(decoder):
    assert decoder.count_parameters() == 4209408


def test_weight_tying(decoder):
    assert decoder.output_projection.weight is decoder.embedding.weight


def test_disable_weight_tying(decoder_config):
    decoder_config["embedding"]["tie_weights"] = False

    model = TextDecoder(decoder_config)

    assert model.output_projection.weight is not model.embedding.weight

    assert model.count_parameters() == 5257984


def test_config_preserved(decoder_config):
    original = deepcopy(decoder_config)

    TextDecoder(decoder_config)

    assert decoder_config == original


def test_decoder_architecture(decoder):
    assert isinstance(
        decoder.transformer,
        nn.TransformerDecoder,
    )

    assert len(decoder.transformer.layers) == 3


def test_independent_weights(decoder):
    first = decoder.transformer.layers[0]
    second = decoder.transformer.layers[1]

    assert not torch.equal(
        first.self_attn.in_proj_weight,
        second.self_attn.in_proj_weight,
    )

    assert not torch.equal(
        first.multihead_attn.in_proj_weight,
        second.multihead_attn.in_proj_weight,
    )


@torch.no_grad()
def test_output_shape(decoder, decoder_inputs):
    ids, memory, mask = decoder_inputs

    logits, hidden = decoder(ids, memory, mask)

    assert logits.shape == (2, 4, 4096)
    assert hidden.shape == (2, 4, 256)

    assert torch.isfinite(logits).all()
    assert torch.isfinite(hidden).all()


@torch.no_grad()
def test_padding_hidden_states(decoder, decoder_inputs):
    ids, memory, mask = decoder_inputs

    _, hidden = decoder(ids, memory, mask)

    assert torch.count_nonzero(hidden[ids == 0]) == 0


@torch.no_grad()
def test_causal_attention(decoder, decoder_inputs):
    ids, memory, mask = decoder_inputs

    original, _ = decoder(ids, memory, mask)

    changed = ids.clone()

    changed[0, 2:] = 90

    modified, _ = decoder(changed, memory, mask)

    torch.testing.assert_close(
        original[:, :2],
        modified[:, :2],
        atol=1e-5,
        rtol=1e-5,
    )


@torch.no_grad()
def test_cross_attention_padding(decoder, decoder_inputs):
    ids, memory, mask = decoder_inputs

    original, _ = decoder(ids, memory, mask)

    changed_memory = memory.masked_fill(
        mask.unsqueeze(-1),
        1000.0,
    )

    modified, _ = decoder(
        ids,
        changed_memory,
        mask,
    )

    torch.testing.assert_close(
        original,
        modified,
        atol=1e-5,
        rtol=1e-5,
    )


@torch.no_grad()
def test_cross_attention_uses_memory(decoder, decoder_inputs):
    ids, memory, mask = decoder_inputs

    original, _ = decoder(ids, memory, mask)

    changed = memory.clone()

    changed[0] = torch.randn_like(changed[0])

    modified, _ = decoder(ids, changed, mask)

    assert not torch.allclose(
        original[0],
        modified[0],
    )

    torch.testing.assert_close(
        original[1],
        modified[1],
    )


@torch.no_grad()
def test_eval_deterministic(decoder, decoder_inputs):
    ids, memory, mask = decoder_inputs

    first, _ = decoder(ids, memory, mask)

    second, _ = decoder(ids, memory, mask)

    torch.testing.assert_close(first, second)


@torch.no_grad()
def test_single_token(decoder):
    ids = torch.tensor([[2]])

    memory = torch.randn(1, 10, 256)

    mask = torch.zeros(1, 10, dtype=torch.bool)

    logits, hidden = decoder(ids, memory, mask)

    assert logits.shape == (1, 1, 4096)
    assert hidden.shape == (1, 1, 256)


@torch.no_grad()
def test_maximum_generation_length(decoder):
    ids = torch.randint(4, 4096, (2, 128))

    memory = torch.randn(2, 64, 256)

    mask = torch.zeros(2, 64, dtype=torch.bool)

    logits, hidden = decoder(ids, memory, mask)

    assert logits.shape == (2, 128, 4096)
    assert hidden.shape == (2, 128, 256)


@torch.no_grad()
def test_long_reference(decoder):
    ids = torch.randint(4, 4096, (1, 150))

    memory = torch.randn(1, 32, 256)

    mask = torch.zeros(1, 32, dtype=torch.bool)

    logits, _ = decoder(ids, memory, mask)

    assert logits.shape == (1, 150, 4096)


def test_backward(decoder, decoder_inputs):
    ids, memory, mask = decoder_inputs

    decoder.train()

    memory.requires_grad_()

    logits, _ = decoder(ids, memory, mask)

    labels = torch.tensor(
        [
            [10, 11, 12, 3],
            [20, 3, 0, 0],
        ]
    )

    loss = nn.functional.cross_entropy(
        logits.transpose(1, 2),
        labels,
        ignore_index=0,
    )

    loss.backward()

    assert torch.isfinite(loss)

    assert memory.grad is not None

    assert torch.count_nonzero(memory.grad[mask]) == 0

    assert memory.grad[~mask].norm().item() > 0

    assert decoder.embedding.weight.grad is not None

    assert decoder.embedding.weight.grad.norm().item() > 0

    for name, parameter in decoder.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None, name

            assert torch.isfinite(parameter.grad).all(), name


@torch.no_grad()
def test_state_dict_roundtrip(
    decoder,
    decoder_config,
    decoder_inputs,
):
    restored = TextDecoder(decoder_config)

    restored.load_state_dict(decoder.state_dict())
    restored.eval()

    ids, memory, mask = decoder_inputs

    original, _ = decoder(ids, memory, mask)

    reloaded, _ = restored(ids, memory, mask)

    torch.testing.assert_close(
        original,
        reloaded,
    )

    assert restored.output_projection.weight is restored.embedding.weight


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("transformer", "num_layers", 0),
        ("transformer", "nhead", 0),
        ("transformer", "nhead", 3),
        ("transformer", "dim_feedforward", 0),
        ("transformer", "batch_first", False),
        ("positional_encoding", "type", "invalid"),
        ("decoder", "max_target_length", 0),
        ("decoder", "max_target_length", 513),
        ("special_tokens", "bos_id", 0),
        ("special_tokens", "eos_id", 4096),
    ],
)
def test_invalid_configuration(
    decoder_config,
    section,
    key,
    value,
):
    decoder_config[section][key] = value

    with pytest.raises(ValueError):
        TextDecoder(decoder_config)


def test_invalid_token_rank(decoder, decoder_inputs):
    _, memory, mask = decoder_inputs

    with pytest.raises(ValueError):
        decoder(torch.tensor([2, 10]), memory, mask)


def test_invalid_memory_rank(decoder, decoder_inputs):
    ids, _, mask = decoder_inputs

    with pytest.raises(ValueError):
        decoder(ids, torch.randn(2, 256), mask)


def test_invalid_memory_dimension(decoder, decoder_inputs):
    ids, _, mask = decoder_inputs

    with pytest.raises(ValueError):
        decoder(ids, torch.randn(2, 5, 128), mask)


def test_invalid_batch_size(decoder, decoder_inputs):
    ids, _, mask = decoder_inputs

    with pytest.raises(ValueError):
        decoder(ids, torch.randn(3, 5, 256), mask)


def test_invalid_mask_shape(decoder, decoder_inputs):
    ids, memory, _ = decoder_inputs

    with pytest.raises(ValueError):
        decoder(
            ids,
            memory,
            torch.zeros(2, 4, dtype=torch.bool),
        )


def test_invalid_mask_dtype(decoder, decoder_inputs):
    ids, memory, _ = decoder_inputs

    with pytest.raises(TypeError):
        decoder(
            ids,
            memory,
            torch.zeros(2, 5),
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA không khả dụng",
)
def test_cuda_forward_backward(decoder, decoder_inputs):
    ids, memory, mask = decoder_inputs

    model = decoder.cuda()

    ids = ids.cuda()
    memory = memory.cuda().requires_grad_()
    mask = mask.cuda()

    logits, hidden = model(
        ids,
        memory,
        mask,
    )

    assert logits.is_cuda
    assert hidden.is_cuda

    assert model.output_projection.weight is model.embedding.weight

    loss = logits.square().mean()

    loss.backward()

    assert memory.grad is not None
    assert torch.isfinite(memory.grad).all()

    for layer in model.transformer.layers:
        gradient = layer.multihead_attn.in_proj_weight.grad

        assert gradient is not None
        assert torch.isfinite(gradient).all()
