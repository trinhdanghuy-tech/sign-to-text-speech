"""Kiểm thử bộ mã hóa SentencePiece."""

from pathlib import Path

import pytest
import sentencepiece as spm

from sign_to_speech.preprocessing.tokenizer import (
    SentencePieceTokenizer,
)


@pytest.fixture(scope="module")
def tokenizer(
    tmp_path_factory: pytest.TempPathFactory,
) -> SentencePieceTokenizer:
    """Huấn luyện tokenizer nhỏ phục vụ kiểm thử."""

    directory = tmp_path_factory.mktemp("tokenizer")

    model_prefix = directory / "test_bpe"

    sentences = [
        "Hello world.",
        "I love machine learning.",
        "How are you?",
        "I am learning sign language.",
        "This is a test sentence.",
        "Welcome to the English class.",
        "Good morning.",
        "Thank you.",
        "I have two apples.",
        "We are building a Transformer.",
    ]

    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(sentences),
        model_prefix=str(model_prefix),
        model_type="bpe",
        vocab_size=100,
        character_coverage=1.0,
        normalization_rule_name="identity",
        shuffle_input_sentence=False,
        num_threads=1,
        hard_vocab_limit=False,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<bos>",
        eos_piece="<eos>",
    )

    return SentencePieceTokenizer(model_prefix.with_suffix(".model"))


def test_load_tokenizer(
    tokenizer: SentencePieceTokenizer,
) -> None:
    """Kiểm tra tải tokenizer."""

    assert tokenizer.vocab_size > 0

    assert tokenizer.model_path.is_file()


def test_missing_model(tmp_path: Path) -> None:
    """Kiểm tra trường hợp không tìm thấy mô hình."""

    with pytest.raises(FileNotFoundError):
        SentencePieceTokenizer(tmp_path / "missing.model")


def test_special_token_ids(
    tokenizer: SentencePieceTokenizer,
) -> None:
    """Kiểm tra các token đặc biệt."""

    assert tokenizer.pad_id == 0
    assert tokenizer.unk_id == 1
    assert tokenizer.bos_id == 2
    assert tokenizer.eos_id == 3


def test_vocabulary_length(
    tokenizer: SentencePieceTokenizer,
) -> None:
    """Kiểm tra kích thước từ vựng."""

    assert len(tokenizer) == tokenizer.vocab_size


def test_encode(
    tokenizer: SentencePieceTokenizer,
) -> None:
    """Kiểm tra mã hóa văn bản thành token ID."""

    ids = tokenizer.encode("Hello world.")

    assert isinstance(ids, list)

    assert all(isinstance(token_id, int) for token_id in ids)

    assert ids[0] == tokenizer.bos_id
    assert ids[-1] == tokenizer.eos_id

    assert len(ids) > 2


def test_encode_without_special_tokens(
    tokenizer: SentencePieceTokenizer,
) -> None:
    """Kiểm tra mã hóa không thêm BOS và EOS."""

    ids = tokenizer.encode(
        "Hello world.",
        add_bos=False,
        add_eos=False,
    )

    assert tokenizer.bos_id not in ids
    assert tokenizer.eos_id not in ids


def test_encode_as_pieces(
    tokenizer: SentencePieceTokenizer,
) -> None:
    """Kiểm tra mã hóa thành các đơn vị từ con."""

    pieces = tokenizer.encode_as_pieces("Hello world.")

    assert len(pieces) > 0

    assert all(isinstance(piece, str) for piece in pieces)


@pytest.mark.parametrize(
    "text",
    [
        "Hello world.",
        "I love machine learning.",
        "How are you?",
        "Good morning.",
        "Thank you.",
    ],
)
def test_encode_decode_roundtrip(
    tokenizer: SentencePieceTokenizer,
    text: str,
) -> None:
    """Kiểm tra mã hóa và giải mã ngược."""

    ids = tokenizer.encode(text)

    decoded = tokenizer.decode(ids)

    assert decoded == text


def test_decode_with_padding(
    tokenizer: SentencePieceTokenizer,
) -> None:
    """Kiểm tra giải mã chuỗi có padding."""

    text = "Hello world."

    ids = tokenizer.encode(
        text,
        add_eos=False,
    )

    ids.extend(
        [
            tokenizer.pad_id,
            tokenizer.pad_id,
            tokenizer.eos_id,
        ]
    )

    assert tokenizer.decode(ids) == text


def test_decode_stops_at_eos(
    tokenizer: SentencePieceTokenizer,
) -> None:
    """Kiểm tra dừng giải mã khi gặp EOS."""

    first = tokenizer.encode("Hello world.")

    second = tokenizer.encode("Good morning.")

    combined = first + second

    decoded = tokenizer.decode(combined)

    assert decoded == "Hello world."


def test_encode_batch(
    tokenizer: SentencePieceTokenizer,
) -> None:
    """Kiểm tra mã hóa nhiều câu."""

    sentences = [
        "Hello world.",
        "Good morning.",
        "Thank you.",
    ]

    batch = tokenizer.encode_batch(sentences)

    assert len(batch) == len(sentences)

    for ids in batch:
        assert ids[0] == tokenizer.bos_id
        assert ids[-1] == tokenizer.eos_id


def test_decode_batch(
    tokenizer: SentencePieceTokenizer,
) -> None:
    """Kiểm tra giải mã nhiều câu."""

    sentences = [
        "Hello world.",
        "Good morning.",
        "Thank you.",
    ]

    batch_ids = tokenizer.encode_batch(sentences)

    decoded = tokenizer.decode_batch(batch_ids)

    assert decoded == sentences


def test_empty_text(
    tokenizer: SentencePieceTokenizer,
) -> None:
    """Kiểm tra mã hóa chuỗi rỗng."""

    ids = tokenizer.encode("")

    assert ids == [
        tokenizer.bos_id,
        tokenizer.eos_id,
    ]


def test_empty_decode(
    tokenizer: SentencePieceTokenizer,
) -> None:
    """Kiểm tra giải mã danh sách rỗng."""

    assert tokenizer.decode([]) == ""


def test_unknown_character(
    tokenizer: SentencePieceTokenizer,
) -> None:
    """Kiểm tra ký tự chưa xuất hiện trong tập huấn luyện."""

    ids = tokenizer.encode("Hello 漢")

    assert tokenizer.unk_id in ids


def test_id_to_piece(
    tokenizer: SentencePieceTokenizer,
) -> None:
    """Kiểm tra chuyển đổi ID sang token."""

    assert tokenizer.id_to_piece(0) == "<pad>"
    assert tokenizer.id_to_piece(1) == "<unk>"
    assert tokenizer.id_to_piece(2) == "<bos>"
    assert tokenizer.id_to_piece(3) == "<eos>"


@pytest.mark.parametrize(
    "token_id",
    [-1, 999999],
)
def test_invalid_token_id(
    tokenizer: SentencePieceTokenizer,
    token_id: int,
) -> None:
    """Kiểm tra token ID nằm ngoài phạm vi."""

    with pytest.raises(ValueError):
        tokenizer.id_to_piece(token_id)


@pytest.mark.parametrize(
    "value",
    [None, 123, [], {}],
)
def test_invalid_text_input(
    tokenizer: SentencePieceTokenizer,
    value,
) -> None:
    """Kiểm tra đầu vào không phải chuỗi."""

    with pytest.raises(TypeError):
        tokenizer.encode(value)
