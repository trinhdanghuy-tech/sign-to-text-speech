"""Kiểm thử Temporal Subsampling cho kiến trúc V2-A."""

import pytest
import torch

from sign_to_speech.models.layers.temporal_subsampling import TemporalSubsampling
from sign_to_speech.utils.config import PROJECT_ROOT, load_yaml


@pytest.mark.parametrize(
    "stride",
    [
        [],
        [2],
        [2, 1, 1],
        [2, 0],
        [2, -1],
        [2, True],
        [2, 1.5],
    ],
)
def test_invalid_strides(stride):
    """Kiểm tra cấu hình stride không hợp lệ."""

    with pytest.raises(ValueError):
        TemporalSubsampling(stride=stride)


def test_v2a_lengths_and_padding():
    """Kiểm tra độ dài, padding và gradient của V2-A."""

    cfg = load_yaml(PROJECT_ROOT / "configs/model/encoder_v2a.yaml")

    layer = TemporalSubsampling(
        d_model=8,
        **cfg["temporal_subsampling"],
    ).eval()

    # Kiểm tra stride của từng lớp Conv1D
    assert [c.stride[0] for c in layer.convolutions] == [2, 1]

    lengths = torch.tensor([1, 34, 61, 337, 511, 512])

    x = torch.randn(
        6,
        512,
        8,
        requires_grad=True,
    )

    y, out_lengths, mask = layer(x, lengths)

    # V2-A giảm độ dài theo hệ số 2
    expected = (lengths + 1) // 2

    assert y.shape == (6, 256, 8)

    assert torch.equal(
        out_lengths,
        expected,
    )

    assert torch.equal(
        mask,
        torch.arange(256) >= expected[:, None],
    )

    # Kiểm tra giá trị padding đầu ra
    assert torch.count_nonzero(y[mask]) == 0

    # Thay đổi nội dung vùng padding đầu vào
    pad = torch.arange(512) >= lengths[:, None]

    changed, _, _ = layer(
        x.detach().masked_fill(
            pad.unsqueeze(-1),
            99,
        ),
        lengths,
    )

    # Vùng padding không được ảnh hưởng đến đầu ra
    torch.testing.assert_close(y, changed)

    # Kiểm tra lan truyền ngược
    y[..., 0].sum().backward()

    assert torch.isfinite(x.grad).all()

    assert torch.count_nonzero(x.grad[pad]) == 0

    assert torch.count_nonzero(x.grad[~pad]) > 0


def test_v1_scalar_matches_explicit_strides():
    """Đảm bảo cấu hình V1 cũ vẫn hoạt động chính xác."""

    a = TemporalSubsampling(
        d_model=8,
        stride=2,
    ).eval()

    b = TemporalSubsampling(
        d_model=8,
        stride=[2, 2],
    ).eval()

    # Sử dụng cùng trọng số để so sánh
    b.load_state_dict(a.state_dict())

    x = torch.randn(2, 65, 8)

    lengths = torch.tensor([17, 65])

    torch.testing.assert_close(
        a(x, lengths),
        b(x, lengths),
    )
