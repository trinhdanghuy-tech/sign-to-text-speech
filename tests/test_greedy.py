"""Kiểm thử thuật toán Greedy Decoding."""

from unittest.mock import Mock

import pytest
import torch

from sign_to_speech.inference.greedy import greedy_decode


@pytest.fixture
def case():
    """Khởi tạo mô hình giả lập có kết quả xác định trước."""

    model = Mock(
        training=False,
        pad_id=0,
        bos_id=2,
        eos_id=3,
        max_target_length=5,
    )

    features = torch.zeros(2, 4, 8)

    lengths = torch.tensor([4, 4])

    model.encode.return_value = (
        features,
        lengths,
        torch.zeros(2, 4, dtype=torch.bool),
    )

    def decode(ids, memory, mask):
        """Mô phỏng hai mẫu kết thúc ở thời điểm khác nhau."""

        assert not torch.is_grad_enabled()

        assert ids[:, 0].eq(2).all()

        scores = torch.zeros(
            2,
            ids.size(1),
            8,
        )

        # Đặt điểm BOS và PAD cao để kiểm tra cơ chế lọc.
        scores[:, -1, [0, 2]] = 100

        # Mẫu đầu tiên sinh EOS ngay lập tức.
        scores[0, -1, 3] = 10

        # Mẫu thứ hai sinh token 5 hai lần rồi sinh EOS.
        next_id = 5 if ids.size(1) < 3 else 3

        scores[1, -1, next_id] = 10

        return scores, None

    model.decode.side_effect = decode

    return model, features, lengths


def test_independent_eos(case):
    """Kiểm tra EOS độc lập và khả năng tái sử dụng Encoder."""

    model, features, lengths = case

    result = greedy_decode(
        model,
        features,
        lengths,
    )

    assert result.tolist() == [
        [3, 0, 0],
        [5, 5, 3],
    ]

    assert model.encode.call_count == 1
    assert model.decode.call_count == 3


def test_limit(case):
    """Kiểm tra giới hạn độ dài khi chưa sinh EOS."""

    result = greedy_decode(
        *case,
        max_new_tokens=2,
    )

    assert result.tolist() == [
        [3, 0],
        [5, 5],
    ]


def test_training_mode(case):
    """Không cho phép giải mã khi mô hình đang ở chế độ train."""

    case[0].training = True

    with pytest.raises(ValueError):
        greedy_decode(*case)


@pytest.mark.parametrize(
    "limit",
    [True, 1.5],
)
def test_invalid_type(case, limit):
    """Kiểm tra kiểu dữ liệu giới hạn không hợp lệ."""

    with pytest.raises(TypeError):
        greedy_decode(
            *case,
            max_new_tokens=limit,
        )


@pytest.mark.parametrize(
    "limit",
    [0, -1, 6],
)
def test_invalid_limit(case, limit):
    """Kiểm tra giá trị giới hạn không hợp lệ."""

    with pytest.raises(ValueError):
        greedy_decode(
            *case,
            max_new_tokens=limit,
        )
