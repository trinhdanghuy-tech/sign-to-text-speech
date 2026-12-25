"""Các fixture dùng chung cho kiểm thử pipeline dữ liệu."""

from pathlib import Path

import numpy as np
import pytest
import sentencepiece as spm

from sign_to_speech.data.dataset import How2SignDataset
from sign_to_speech.data.manifest import ManifestRecord
from sign_to_speech.preprocessing.feature_processor import (
    I3DFeatureProcessor,
)
from sign_to_speech.preprocessing.tokenizer import (
    SentencePieceTokenizer,
)


@pytest.fixture(scope="session")
def pipeline_tokenizer(
    tmp_path_factory: pytest.TempPathFactory,
) -> SentencePieceTokenizer:
    """Tạo tokenizer nhỏ dùng chung cho các bài kiểm thử."""

    directory = tmp_path_factory.mktemp("pipeline_tokenizer")

    model_prefix = directory / "test_tokenizer"

    sentences = [
        "Hello world.",
        "I love machine learning.",
        "Good morning.",
        "Thank you.",
        "How are you?",
        "This is a test sentence.",
        "I am learning sign language.",
        "Welcome to the English class.",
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


@pytest.fixture
def pipeline_processor() -> I3DFeatureProcessor:
    """Tạo bộ xử lý đặc trưng cho kiểm thử."""

    return I3DFeatureProcessor(
        input_dim=1024,
        max_source_length=512,
    )


@pytest.fixture
def pipeline_config() -> dict:
    """Tạo cấu hình DataLoader phục vụ kiểm thử."""

    return {
        "seed": 42,
        "preprocessing": {
            "padding_value": 0.0,
        },
        "dataloader": {
            "batch_size": 2,
            "num_workers": 0,
            "pin_memory": False,
            "persistent_workers": False,
            "prefetch_factor": 2,
            "shuffle_train": True,
            "drop_last_train": False,
        },
    }


@pytest.fixture
def pipeline_records(
    tmp_path: Path,
) -> list[ManifestRecord]:
    """Tạo metadata và các tệp đặc trưng giả lập."""

    rng = np.random.default_rng(42)

    texts = [
        "Hello world.",
        "I love machine learning.",
        "Good morning.",
        "Thank you.",
        "How are you?",
    ]

    lengths = [17, 90, 120, 337, 638]

    records = []

    for index, (text, length) in enumerate(zip(texts, lengths, strict=True)):
        sample_id = f"sample_{index:03d}"

        relative_path = f"i3d/train/{sample_id}.npy"

        feature_path = tmp_path / relative_path

        feature_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        features = rng.random(
            (length, 1024),
            dtype=np.float32,
        )

        np.save(feature_path, features)

        record = ManifestRecord.from_dict(
            {
                "id": sample_id,
                "split": "train",
                "source_video_id": f"video_{index:03d}",
                "i3d_path": relative_path,
                "mediapipe_path": (f"mediapipe/train/{sample_id}.npy"),
                "translation": text,
                "metadata_length": length,
                "metadata_offset": 0,
                "word_count": len(text.split()),
                "char_count": len(text),
                "topic": 1,
            }
        )

        records.append(record)

    return records


@pytest.fixture
def pipeline_dataset(
    tmp_path: Path,
    pipeline_records: list[ManifestRecord],
    pipeline_tokenizer: SentencePieceTokenizer,
    pipeline_processor: I3DFeatureProcessor,
) -> How2SignDataset:
    """Tạo Dataset hoàn chỉnh phục vụ kiểm thử."""

    return How2SignDataset(
        records=pipeline_records,
        dataset_root=tmp_path,
        tokenizer=pipeline_tokenizer,
        feature_processor=pipeline_processor,
        max_target_length=128,
    )
