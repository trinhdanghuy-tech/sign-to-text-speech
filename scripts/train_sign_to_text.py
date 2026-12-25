"""Huấn luyện Sign-to-Text Transformer trên How2Sign."""

import argparse
import hashlib
import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import torch

from sign_to_speech.data.dataloader import create_dataloader
from sign_to_speech.data.dataset import How2SignDataset
from sign_to_speech.data.manifest import load_manifest
from sign_to_speech.models.sign_to_text import SignToTextModel
from sign_to_speech.preprocessing.feature_processor import (
    I3DFeatureProcessor,
)
from sign_to_speech.preprocessing.tokenizer import (
    SentencePieceTokenizer,
)
from sign_to_speech.training.config import (
    load_training_config,
    validate_training_config,
)
from sign_to_speech.training.device import resolve_runtime
from sign_to_speech.training.trainer import Trainer
from sign_to_speech.utils.config import (
    PROJECT_ROOT,
    get_project_paths,
    load_yaml,
)
from sign_to_speech.utils.seed import set_seed


def parse_args() -> argparse.Namespace:
    """Đọc tham số dòng lệnh."""

    parser = argparse.ArgumentParser(description="Train How2Sign Sign-to-Text Transformer")

    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/training/sign_to_text.yaml",
    )

    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--metadata-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--smoke-test",
        action="store_true",
    )

    parser.add_argument(
        "--stop-after-epoch",
        type=int,
        default=None,
    )

    return parser.parse_args()


def file_sha256(path: Path) -> str:
    """Tính SHA256 của một tệp."""

    if not path.is_file():
        raise FileNotFoundError(path)

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def apply_smoke_test_config(config: dict) -> dict:
    """Tạo cấu hình kiểm thử quy mô nhỏ."""

    config = deepcopy(config)

    config["experiment"]["name"] = "how2sign_sign_to_text_smoke"

    config["training"]["max_epochs"] = 3

    config["data"].update(
        batch_size=8,
        validation_batch_size=8,
        num_workers=0,
        persistent_workers=False,
        shuffle_train=True,
        drop_last=False,
    )

    config["validation"].update(
        every_n_epochs=1,
        compute_generation_metrics=True,
        generation_every_n_epochs=1,
        max_new_tokens=16,
    )

    config["logging"]["log_every_n_steps"] = 1

    return config


def build_loader_config(
    data_config: dict,
    training_config: dict,
    split: str,
) -> dict:
    """Chuyển cấu hình training sang cấu hình DataLoader."""

    result = deepcopy(data_config)

    settings = training_config["data"]

    result["seed"] = training_config["experiment"]["seed"]

    batch_size = settings["batch_size"] if split == "train" else settings["validation_batch_size"]

    result["dataloader"].update(
        batch_size=batch_size,
        num_workers=settings["num_workers"],
        pin_memory=settings["pin_memory"],
        persistent_workers=settings["persistent_workers"],
        prefetch_factor=settings["prefetch_factor"],
        shuffle_train=settings["shuffle_train"],
        drop_last_train=settings["drop_last"],
    )

    return result


def build_dataset_fingerprint(
    train_path: Path,
    val_path: Path,
    data_config: dict,
    encoder_config: dict,
    decoder_config: dict,
) -> str:
    """Tạo fingerprint cho dữ liệu và kiến trúc mô hình."""

    information = {
        "train_sha256": file_sha256(train_path),
        "val_sha256": file_sha256(val_path),
        "dataset": data_config["dataset"],
        "features": data_config["features"],
        "preprocessing": data_config["preprocessing"],
        "text": data_config["text"],
        "encoder": encoder_config,
        "decoder": decoder_config,
    }

    content = json.dumps(
        information,
        ensure_ascii=False,
        sort_keys=True,
    ).encode("utf-8")

    return hashlib.sha256(content).hexdigest()


def main() -> None:
    """Điểm bắt đầu chương trình huấn luyện."""

    args = parse_args()

    paths = get_project_paths()

    config = load_training_config(args.config)

    if args.smoke_test:
        config = apply_smoke_test_config(config)

    validate_training_config(config)

    print("=" * 80)
    print("HOW2SIGN SIGN-TO-TEXT TRAINING PIPELINE")
    print("=" * 80)

    print(
        "Execution mode:",
        "SMOKE TEST" if args.smoke_test else "FULL TRAINING",
    )

    # ============================================================
    # 1. Khởi tạo môi trường
    # ============================================================

    set_seed(
        config["experiment"]["seed"],
        deterministic=config["experiment"]["deterministic"],
    )

    runtime = resolve_runtime(config)

    print("PyTorch:", torch.__version__)
    print("Device:", runtime.device)
    print("Precision:", runtime.precision)

    if runtime.device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(runtime.device),
        )

        properties = torch.cuda.get_device_properties(runtime.device)

        print(
            "GPU memory:",
            round(properties.total_memory / 1024**3, 2),
            "GiB",
        )

    elif not args.smoke_test:
        print("WARNING: Full training is running on CPU.")

    # ============================================================
    # 2. Đọc cấu hình dữ liệu và mô hình
    # ============================================================

    data_config = load_yaml(PROJECT_ROOT / config["data"]["dataset_config"])

    tokenizer_config = load_yaml(PROJECT_ROOT / config["data"]["tokenizer_config"])

    encoder_config = load_yaml(PROJECT_ROOT / config["model"]["encoder_config"])

    decoder_config = load_yaml(PROJECT_ROOT / config["model"]["decoder_config"])

    if config["model"]["pretrained_checkpoint"] is not None:
        raise ValueError("Pretrained initialization is not implemented.")

    # ============================================================
    # 3. Xác định đường dẫn
    # ============================================================

    if args.smoke_test:
        dataset_root = args.dataset_root or paths.samples_dir / "how2sign/v1"

        metadata_dir = args.metadata_dir or dataset_root / "metadata"

    else:
        if args.dataset_root is None:
            raise ValueError("Full training requires --dataset-root.")

        dataset_root = args.dataset_root

        metadata_dir = (
            args.metadata_dir or paths.processed_data_dir / data_config["dataset"]["manifest_dir"]
        )

    tokenizer_settings = tokenizer_config["tokenizer"]

    tokenizer_dir = args.tokenizer_dir or paths.tokenizer_dir / tokenizer_settings["output_dir"]

    tokenizer_path = tokenizer_dir / (tokenizer_settings["model_prefix"] + ".model")

    train_path = metadata_dir / data_config["dataset"]["manifests"]["train"]

    val_path = metadata_dir / data_config["dataset"]["manifests"]["val"]

    for directory in (
        dataset_root,
        metadata_dir,
        tokenizer_dir,
    ):
        if not directory.is_dir():
            raise FileNotFoundError(f"Directory not found: {directory}")

    for path in (
        tokenizer_path,
        train_path,
        val_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    print()
    print("=" * 80)
    print("DATASET PATHS")
    print("=" * 80)

    print("Dataset root:", dataset_root)
    print("Metadata:", metadata_dir)
    print("Tokenizer:", tokenizer_path)

    # ============================================================
    # 4. Khởi tạo Tokenizer
    # ============================================================

    tokenizer = SentencePieceTokenizer(tokenizer_path)

    tokenizer_hash = file_sha256(tokenizer_path)

    tokenizer_summary = tokenizer_dir / "tokenizer_summary.json"

    if tokenizer_summary.is_file():
        summary = json.loads(tokenizer_summary.read_text(encoding="utf-8"))

        if tokenizer_hash != summary["model_sha256"]:
            raise ValueError("Tokenizer SHA256 mismatch.")

    if tokenizer.vocab_size != tokenizer_settings["vocab_size"]:
        raise ValueError("Tokenizer vocabulary size mismatch.")

    print()
    print("Vocabulary size:", tokenizer.vocab_size)
    print("PAD ID:", tokenizer.pad_id)
    print("UNK ID:", tokenizer.unk_id)
    print("BOS ID:", tokenizer.bos_id)
    print("EOS ID:", tokenizer.eos_id)

    # ============================================================
    # 5. Đọc Metadata
    # ============================================================

    manifest_options = {
        "train": {},
        "val": {},
    }

    if not args.smoke_test:
        summary_path = metadata_dir / "dataset_summary.json"

        if not summary_path.is_file():
            raise FileNotFoundError(summary_path)

        dataset_summary = json.loads(summary_path.read_text(encoding="utf-8"))

        for split in ("train", "val"):
            manifest_options[split] = {
                "expected_count": data_config["dataset"]["expected_samples"][split],
                "expected_sha256": dataset_summary["manifest"][split]["sha256"],
            }

    train_records = load_manifest(
        train_path,
        expected_split="train",
        **manifest_options["train"],
    )

    val_records = load_manifest(
        val_path,
        expected_split="val",
        **manifest_options["val"],
    )

    train_ids = {record.id for record in train_records}

    val_ids = {record.id for record in val_records}

    if train_ids & val_ids:
        raise ValueError("Train and validation sample IDs overlap.")

    dataset_fingerprint = build_dataset_fingerprint(
        train_path,
        val_path,
        data_config,
        encoder_config,
        decoder_config,
    )

    print()
    print("=" * 80)
    print("METADATA INFORMATION")
    print("=" * 80)

    print("Train records:", len(train_records))
    print("Validation records:", len(val_records))
    print("Dataset fingerprint:", dataset_fingerprint)
    print("Tokenizer SHA256:", tokenizer_hash)

    # ============================================================
    # 6. Khởi tạo mô hình
    # ============================================================

    model = SignToTextModel(
        encoder_config,
        decoder_config,
    )

    if data_config["text"]["max_target_length"] != model.max_target_length:
        raise ValueError("Dataset and decoder target length mismatch.")

    print()
    print("=" * 80)
    print("MODEL INFORMATION")
    print("=" * 80)

    for key, value in model.parameter_summary().items():
        print(f"{key:<25} {value:,}")

    # ============================================================
    # 7. Dataset và DataLoader
    # ============================================================

    feature_processor = I3DFeatureProcessor.from_config(data_config)

    train_dataset = How2SignDataset(
        records=train_records,
        dataset_root=dataset_root,
        tokenizer=tokenizer,
        feature_processor=feature_processor,
        max_target_length=model.max_target_length,
    )

    val_dataset = How2SignDataset(
        records=val_records,
        dataset_root=dataset_root,
        tokenizer=tokenizer,
        feature_processor=feature_processor,
        max_target_length=model.max_target_length,
    )

    train_loader = create_dataloader(
        train_dataset,
        build_loader_config(
            data_config,
            config,
            "train",
        ),
    )

    val_loader = create_dataloader(
        val_dataset,
        build_loader_config(
            data_config,
            config,
            "val",
        ),
    )

    print()
    print("=" * 80)
    print("DATALOADER INFORMATION")
    print("=" * 80)

    print("Train dataset:", train_dataset)
    print("Validation dataset:", val_dataset)

    print("Train batches:", len(train_loader))
    print("Validation batches:", len(val_loader))

    # Kiểm tra một mẫu thật của mỗi tập dữ liệu.
    for dataset in (train_dataset, val_dataset):
        sample = dataset[0]

        print(
            f"{dataset.split.upper()} | "
            f"Feature shape: {tuple(sample.features.shape)} | "
            f"Tokens: {sample.token_ids.numel()}"
        )

    # ============================================================
    # 8. Quản lý thư mục thực nghiệm
    # ============================================================

    resume_path = args.resume

    if resume_path is None:
        configured_resume = config["checkpoint"]["resume_from"]

        if configured_resume:
            resume_path = Path(configured_resume)

    experiment_name = "sign_to_text_smoke" if args.smoke_test else config["checkpoint"]["directory"]

    output_root = args.output_dir or paths.output_dir / (
        "experiments/sign_to_text_smoke" if args.smoke_test else config["logging"]["directory"]
    )

    checkpoint_root = args.checkpoint_dir or paths.checkpoint_dir / experiment_name

    if resume_path is not None:
        resume_path = resume_path.resolve()

        if not resume_path.is_file():
            raise FileNotFoundError(resume_path)

        run_id = resume_path.parent.name

        checkpoint_dir = checkpoint_root / run_id

    else:
        run_id = datetime.now().strftime("%Y%m%d-%H%M%S-%f")

        checkpoint_dir = checkpoint_root / run_id

    output_dir = output_root / run_id

    print()
    print("=" * 80)
    print("EXPERIMENT INFORMATION")
    print("=" * 80)

    print("Run ID:", run_id)
    print("Output directory:", output_dir)
    print("Checkpoint directory:", checkpoint_dir)
    print("Resume checkpoint:", resume_path)

    # ============================================================
    # 9. Khởi tạo Trainer
    # ============================================================

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        tokenizer=tokenizer,
        tokenizer_sha256=tokenizer_hash,
        runtime=runtime,
        config=config,
        output_dir=output_dir,
        checkpoint_dir=checkpoint_dir,
        dataset_fingerprint=dataset_fingerprint,
    )

    # ============================================================
    # 10. Resume Training
    # ============================================================

    if resume_path is not None:
        trainer.resume(resume_path)

    # ============================================================
    # 11. Huấn luyện
    # ============================================================

    result = trainer.fit(stop_after_epoch=args.stop_after_epoch)

    print()
    print("=" * 80)
    print("EXPERIMENT COMPLETED")
    print("=" * 80)

    print("Completed epochs:", result["completed_epochs"])
    print("Global step:", result["global_step"])
    print("Best epoch:", result["best_epoch"])
    print("Best validation loss:", result["best_val_loss"])
    print("Stop reason:", result["stop_reason"])

    print(
        "Elapsed seconds:",
        round(result["elapsed_seconds"], 3),
    )

    print("Results:", output_dir)
    print("Checkpoints:", checkpoint_dir)

    print("=" * 80)


if __name__ == "__main__":
    main()
