"""Kiểm thử Trainer trên CPU với Transformer thu nhỏ và dữ liệu tổng hợp."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader

from sign_to_speech.models.sign_to_text import SignToTextModel
from sign_to_speech.training.config import load_training_config
from sign_to_speech.training.device import TrainingRuntime
from sign_to_speech.training.trainer import Trainer
from sign_to_speech.utils.config import PROJECT_ROOT, load_yaml


@pytest.fixture
def make_trainer(tmp_path):
    def create(name="run", fingerprint="samples-v1"):
        config = load_training_config()
        config["training"].update(max_epochs=2, gradient_accumulation_steps=2)
        config["validation"].update(max_new_tokens=3)
        encoder = load_yaml(PROJECT_ROOT / config["model"]["encoder_config"])
        decoder = load_yaml(PROJECT_ROOT / config["model"]["decoder_config"])
        encoder["encoder"]["d_model"] = 16
        decoder["decoder"].update(d_model=16, vocab_size=16)
        for section in (encoder, decoder):
            section["transformer"].update(num_layers=1, dim_feedforward=32)
        tokenizer = SimpleNamespace(
            vocab_size=16, **decoder["special_tokens"], decode=lambda ids: ""
        )
        samples = [
            dict(
                src_features=torch.full((5, 1024), float(i)),
                src_lengths=5,
                tgt_input_ids=torch.tensor([2, i]),
                tgt_labels=torch.tensor([i, 3]),
                sample_ids=str(i),
                translations="hello",
            )
            for i in range(4, 10)
        ]
        return Trainer(
            model=SignToTextModel(encoder, decoder),
            train_loader=DataLoader(
                samples[:5], batch_size=2, shuffle=True, generator=torch.Generator().manual_seed(42)
            ),
            val_loader=DataLoader(samples[5:], batch_size=1),
            tokenizer=tokenizer,
            tokenizer_sha256="test-tokenizer",
            runtime=TrainingRuntime(device=torch.device("cpu"), precision="fp32"),
            config=config,
            output_dir=tmp_path / name / "outputs",
            checkpoint_dir=tmp_path / name / "checkpoints",
            dataset_fingerprint=fingerprint,
        )

    return create


def test_resume_matches_uninterrupted_training(make_trainer):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        baseline = make_trainer("baseline")
        baseline.fit()
        torch.manual_seed(42)
        first = make_trainer()
        result = first.fit(stop_after_epoch=1)
        assert result["stop_reason"] == "manual_epoch_limit"
        assert result["global_step"] == 2
        resumed = make_trainer()
        resumed.resume(first.checkpoint_dir / "last.pt")
        assert resumed.start_epoch == 2
        summary = resumed.fit()
        assert summary["global_step"] == 4
        assert summary["stop_reason"] == "max_epochs"
        assert [row["epoch"] for row in resumed.history.records] == [1, 2]
        assert resumed.history.records[-1]["empty_prediction_rate"] == 100
        assert resumed.history.records[-1]["mean_prediction_length"] == 0
        assert (resumed.checkpoint_dir / "best.pt").is_file()
        torch.testing.assert_close(resumed.model.state_dict(), baseline.model.state_dict())


def test_resume_rejects_changed_dataset(make_trainer):
    first = make_trainer()
    first.fit(stop_after_epoch=1)
    with pytest.raises(ValueError, match="dataset_fingerprint"):
        make_trainer(fingerprint="samples-v2").resume(first.checkpoint_dir / "last.pt")


@pytest.mark.parametrize("limit", [0, 3])
def test_invalid_epoch_limit(make_trainer, limit):
    with pytest.raises(ValueError, match="stop_after_epoch"):
        make_trainer().fit(stop_after_epoch=limit)
