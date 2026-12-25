"""Điều phối quá trình huấn luyện mô hình Sign-to-Text."""

import json
import time
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

from sign_to_speech.models.sign_to_text import SignToTextModel
from sign_to_speech.preprocessing.tokenizer import (
    SentencePieceTokenizer,
)
from sign_to_speech.training.checkpoint import (
    CheckpointManager,
    build_checkpoint,
    restore_checkpoint,
)
from sign_to_speech.training.device import TrainingRuntime
from sign_to_speech.training.early_stopping import EarlyStopping
from sign_to_speech.training.engine import (
    train_epoch,
    validate_epoch,
)
from sign_to_speech.training.history import TrainingHistory
from sign_to_speech.training.optimization import (
    build_optimizer,
    build_scheduler,
    calculate_training_steps,
)


class Trainer:
    """Quản lý quá trình huấn luyện và đánh giá mô hình."""

    def __init__(
        self,
        *,
        model: SignToTextModel,
        train_loader: DataLoader,
        val_loader: DataLoader,
        tokenizer: SentencePieceTokenizer,
        tokenizer_sha256: str,
        runtime: TrainingRuntime,
        config: dict[str, Any],
        output_dir: str | Path,
        checkpoint_dir: str | Path,
        dataset_fingerprint: str,
    ) -> None:

        self.config = deepcopy(config)

        self.runtime = runtime
        self.device = runtime.device

        self.model = model.to(self.device)

        self.train_loader = train_loader
        self.val_loader = val_loader

        self.tokenizer = tokenizer
        self.tokenizer_sha256 = tokenizer_sha256

        self.dataset_fingerprint = dataset_fingerprint

        self.output_dir = Path(output_dir)
        self.checkpoint_dir = Path(checkpoint_dir)

        self.training_config = self.config["training"]
        self.validation_config = self.config["validation"]
        self.logging_config = self.config["logging"]
        self.checkpoint_config = self.config["checkpoint"]

        self.max_epochs = self.training_config["max_epochs"]

        self.start_epoch = 1
        self.global_step = 0

        self.best_val_loss: float | None = None
        self.best_epoch: int | None = None

        self.history = TrainingHistory()

        self._validate_inputs()

        # Đóng băng Encoder nếu được cấu hình.
        if self.config["model"]["freeze_encoder"]:
            self.model.encoder.requires_grad_(False)

        # Tính số bước huấn luyện thực tế.
        self.steps = calculate_training_steps(
            num_batches=len(self.train_loader),
            accumulation_steps=self.training_config["gradient_accumulation_steps"],
            max_epochs=self.max_epochs,
            warmup_ratio=self.config["scheduler"]["warmup_ratio"],
        )

        # Khởi tạo Optimizer.
        self.optimizer = build_optimizer(
            self.model,
            self.config["optimizer"],
        )

        # Khởi tạo Learning Rate Scheduler.
        self.scheduler = build_scheduler(
            self.optimizer,
            total_steps=self.steps.total_steps,
            warmup_steps=self.steps.warmup_steps,
            min_learning_rate=self.config["scheduler"]["min_learning_rate"],
        )

        # Mixed Precision.
        self.scaler = self.runtime.create_grad_scaler()

        # Early Stopping.
        self.early_stopping = EarlyStopping.from_config(self.config["early_stopping"])

        # Quản lý thư mục thực nghiệm.
        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.checkpoint_manager = CheckpointManager(
            directory=self.checkpoint_dir,
            keep_last_n=self.checkpoint_config["keep_last_n"],
        )

    def _validate_inputs(self) -> None:
        """Kiểm tra tính tương thích giữa các thành phần."""

        if len(self.train_loader) == 0:
            raise ValueError("Training DataLoader is empty.")

        if len(self.val_loader) == 0:
            raise ValueError("Validation DataLoader is empty.")

        if self.model.vocab_size != self.tokenizer.vocab_size:
            raise ValueError("Vocabulary size mismatch.")

        for name in ("pad_id", "bos_id", "eos_id", "unk_id"):
            if getattr(self.model, name) != getattr(
                self.tokenizer,
                name,
            ):
                raise ValueError(f"Special token mismatch: {name}")

        if self.validation_config["max_new_tokens"] > self.model.max_target_length:
            raise ValueError("Generation length exceeds decoder limit.")

        if not self.tokenizer_sha256:
            raise ValueError("Missing tokenizer fingerprint.")

        if not self.dataset_fingerprint:
            raise ValueError("Missing dataset fingerprint.")

    def _resume_signature(self) -> dict[str, Any]:
        """Thông tin phải tương thích khi resume."""

        return {
            "steps": asdict(self.steps),
            "precision": self.runtime.precision,
            "batch_size": self.train_loader.batch_size,
            "accumulation_steps": self.training_config["gradient_accumulation_steps"],
            "optimizer": self.config["optimizer"],
            "scheduler": self.config["scheduler"],
            "loss": self.config["loss"],
            "freeze_encoder": self.config["model"]["freeze_encoder"],
            "dataset_fingerprint": self.dataset_fingerprint,
            "tokenizer_sha256": self.tokenizer_sha256,
            "gradient_clip_norm": self.training_config["gradient_clip_norm"],
            "seed": self.config["experiment"]["seed"],
            "shuffle_train": self.config["data"]["shuffle_train"],
            "drop_last": self.config["data"]["drop_last"],
        }

    def _save_json(
        self,
        filename: str,
        data: Any,
    ) -> None:
        """Lưu dữ liệu JSON thông qua tệp tạm."""

        path = self.output_dir / filename

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary = path.with_suffix(path.suffix + ".tmp")

        try:
            temporary.write_text(
                json.dumps(
                    data,
                    indent=4,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n",
                encoding="utf-8",
            )

            temporary.replace(path)

        finally:
            temporary.unlink(missing_ok=True)

    def _save_config(self) -> None:
        """Lưu cấu hình thực nghiệm."""

        if not self.logging_config["save_config"]:
            return

        path = self.output_dir / "config.yaml"

        path.write_text(
            yaml.safe_dump(
                self.config,
                allow_unicode=True,
                sort_keys=False,
            ),
            encoding="utf-8",
        )

        self._save_json(
            "runtime.json",
            {
                "device": str(self.device),
                "precision": self.runtime.precision,
                "torch_version": str(torch.__version__),
                "cuda_version": torch.version.cuda,
                "gpu_name": (
                    torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None
                ),
                "steps": asdict(self.steps),
                "parameters": self.model.count_parameters(trainable_only=False),
                "trainable_parameters": self.model.count_parameters(),
                "tokenizer_sha256": self.tokenizer_sha256,
                "dataset_fingerprint": self.dataset_fingerprint,
            },
        )

    def _save_history(self) -> None:
        """Lưu lịch sử dưới dạng JSON và CSV."""

        if self.logging_config["save_metrics_json"]:
            self.history.save_json(self.output_dir / "history.json")

        if self.logging_config["save_metrics_csv"]:
            self.history.save_csv(self.output_dir / "history.csv")

    def _save_predictions(
        self,
        epoch: int,
        predictions: list[dict[str, Any]],
    ) -> None:
        """Lưu các câu dịch được sinh trong validation."""

        if not self.logging_config["save_predictions"]:
            return

        if not predictions:
            return

        self._save_json(
            f"predictions/epoch_{epoch:03d}.json",
            predictions,
        )

    def _save_checkpoint(
        self,
        epoch: int,
        metrics: dict[str, Any],
        is_best: bool,
    ) -> None:
        """Lưu trạng thái huấn luyện cuối epoch."""

        state = build_checkpoint(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            early_stopping=self.early_stopping,
            epoch=epoch,
            global_step=self.global_step,
            config=self.config,
            metrics=metrics,
            history=self.history.records,
            tokenizer_sha256=self.tokenizer_sha256,
            generator=self.train_loader.generator,
        )

        state["resume_signature"] = self._resume_signature()

        state["best_val_loss"] = self.best_val_loss
        state["best_epoch"] = self.best_epoch

        save_periodic = epoch % self.checkpoint_config["save_every_n_epochs"] == 0

        self.checkpoint_manager.save(
            state,
            is_best=(is_best and self.checkpoint_config["save_best"]),
            save_last=self.checkpoint_config["save_last"],
            save_periodic=save_periodic,
        )

    def resume(
        self,
        checkpoint_path: str | Path,
    ) -> None:
        """Tiếp tục huấn luyện từ checkpoint."""

        state = self.checkpoint_manager.load(checkpoint_path)

        saved_signature = state.get("resume_signature")

        if saved_signature is None:
            raise ValueError("Checkpoint has no resume signature.")

        current_signature = self._resume_signature()

        for key, value in current_signature.items():
            if saved_signature.get(key) != value:
                raise ValueError(f"Incompatible resume configuration: {key}")

        if state["epoch"] >= self.max_epochs:
            raise ValueError("Training has already reached max_epochs.")

        if state["early_stopping"]["should_stop"]:
            raise ValueError("Checkpoint has already triggered early stopping.")

        restored = restore_checkpoint(
            state=state,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            early_stopping=self.early_stopping,
            tokenizer_sha256=self.tokenizer_sha256,
            generator=self.train_loader.generator,
        )

        self.start_epoch = restored["start_epoch"]

        self.global_step = restored["global_step"]

        self.history.load_records(restored["history"])

        self.best_val_loss = state["best_val_loss"]
        self.best_epoch = state["best_epoch"]

        print("=" * 75)
        print("RESUME TRAINING")
        print("=" * 75)
        print("Checkpoint:", checkpoint_path)
        print("Start epoch:", self.start_epoch)
        print("Global step:", self.global_step)
        print("Best validation loss:", self.best_val_loss)
        print("Best epoch:", self.best_epoch)

    def print_summary(self) -> None:
        """Hiển thị cấu hình huấn luyện."""

        print("=" * 75)
        print("SIGN-TO-TEXT TRAINER")
        print("=" * 75)

        print("Device:", self.device)
        print("Precision:", self.runtime.precision)

        print(
            "Trainable parameters:",
            f"{self.model.count_parameters():,}",
        )

        print(
            "Training samples:",
            f"{len(self.train_loader.dataset):,}",
        )

        print(
            "Validation samples:",
            f"{len(self.val_loader.dataset):,}",
        )

        print("Maximum epochs:", self.max_epochs)

        print(
            "Batch size:",
            self.train_loader.batch_size,
        )

        print(
            "Batches per epoch:",
            self.steps.batches_per_epoch,
        )

        print(
            "Optimizer steps per epoch:",
            self.steps.optimizer_steps_per_epoch,
        )

        print(
            "Total optimizer steps:",
            self.steps.total_steps,
        )

        print(
            "Warmup steps:",
            self.steps.warmup_steps,
        )

        print("Output directory:", self.output_dir)
        print("Checkpoint directory:", self.checkpoint_dir)

        print("=" * 75)

    def fit(
        self,
        stop_after_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Thực hiện quá trình huấn luyện nhiều epoch."""

        if stop_after_epoch is not None:
            if not (self.start_epoch <= stop_after_epoch <= self.max_epochs):
                raise ValueError("Invalid stop_after_epoch.")

        self.print_summary()

        self._save_config()

        start_time = time.perf_counter()

        stop_reason = "max_epochs"

        for epoch in range(
            self.start_epoch,
            self.max_epochs + 1,
        ):
            epoch_start = time.perf_counter()

            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)

            print()
            print("=" * 75)
            print(f"EPOCH {epoch}/{self.max_epochs}")
            print("=" * 75)

            # Huấn luyện một epoch.
            train_metrics = train_epoch(
                model=self.model,
                dataloader=self.train_loader,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.scaler,
                runtime=self.runtime,
                config=self.config,
            )

            if train_metrics["optimizer_steps"] == 0:
                raise RuntimeError("No optimizer update completed.")

            self.global_step += train_metrics["optimizer_steps"]

            record = {
                "epoch": epoch,
                "global_step": self.global_step,
                "train_loss": train_metrics["loss"],
                "train_token_accuracy": train_metrics["token_accuracy"],
                "train_tokens": train_metrics["tokens"],
                "train_samples": train_metrics["samples"],
                "optimizer_steps": train_metrics["optimizer_steps"],
                "skipped_steps": train_metrics["skipped_steps"],
                "learning_rate": train_metrics.get(
                    "last_used_lr",
                    train_metrics["learning_rate"],
                ),
            }

            is_best = False

            should_validate = (
                epoch % self.validation_config["every_n_epochs"] == 0 or epoch == self.max_epochs
            )

            predictions = []

            # Đánh giá trên Validation.
            if should_validate:
                compute_generation = self.validation_config["compute_generation_metrics"] and (
                    epoch % self.validation_config["generation_every_n_epochs"] == 0
                    or epoch == self.max_epochs
                )

                val_metrics, predictions = validate_epoch(
                    model=self.model,
                    dataloader=self.val_loader,
                    tokenizer=self.tokenizer,
                    runtime=self.runtime,
                    config=self.config,
                    compute_generation=compute_generation,
                )

                val_loss = val_metrics["loss"]

                record.update(
                    {
                        "val_loss": val_loss,
                        "val_token_accuracy": val_metrics["token_accuracy"],
                        "val_samples": val_metrics["samples"],
                        "val_tokens": val_metrics["tokens"],
                    }
                )

                for metric in self.validation_config["metrics"]:
                    if metric in val_metrics:
                        record[metric] = val_metrics[metric]

                # Best checkpoint độc lập với min_delta.
                if self.best_val_loss is None or val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.best_epoch = epoch
                    is_best = True

                # Early Stopping có sử dụng min_delta.
                self.early_stopping.update(
                    val_loss,
                    epoch,
                )

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

                record["peak_gpu_memory_mib"] = (
                    torch.cuda.max_memory_allocated(self.device) / 1024**2
                )

            record["epoch_seconds"] = time.perf_counter() - epoch_start

            record["early_stopping_counter"] = self.early_stopping.counter

            record["is_best"] = is_best

            # Lưu lịch sử và kết quả thực nghiệm.
            self.history.append(record)

            self._save_checkpoint(
                epoch,
                record,
                is_best,
            )

            self._save_history()

            self._save_predictions(
                epoch,
                predictions,
            )

            print()
            print("-" * 75)
            print("EPOCH SUMMARY")
            print("-" * 75)

            for key, value in record.items():
                if isinstance(value, float):
                    print(f"{key:<30} {value:.6f}")
                else:
                    print(f"{key:<30} {value}")

            print("Best epoch:", self.best_epoch)
            print("Best validation loss:", self.best_val_loss)

            if self.early_stopping.should_stop:
                stop_reason = "early_stopping"

                print("EARLY STOPPING TRIGGERED!")

                break

            if (
                stop_after_epoch is not None
                and epoch >= stop_after_epoch
                and epoch < self.max_epochs
            ):
                stop_reason = "manual_epoch_limit"

                break

        summary = {
            "experiment": self.config["experiment"]["name"],
            "device": str(self.device),
            "precision": self.runtime.precision,
            "completed_epochs": self.history.last_epoch,
            "global_step": self.global_step,
            "best_epoch": self.best_epoch,
            "best_val_loss": self.best_val_loss,
            "stop_reason": stop_reason,
            "elapsed_seconds": time.perf_counter() - start_time,
            "tokenizer_sha256": self.tokenizer_sha256,
            "dataset_fingerprint": self.dataset_fingerprint,
        }

        self._save_json(
            "experiment_summary.json",
            summary,
        )

        print()
        print("=" * 75)
        print("TRAINING SUMMARY")
        print("=" * 75)

        for key, value in summary.items():
            print(f"{key:<30} {value}")

        return summary
