"""Vòng lặp huấn luyện và xác thực Sign-to-Text."""

from collections.abc import Iterable
from itertools import islice
from typing import Any

import torch

from sign_to_speech.data.collate import SignBatch
from sign_to_speech.evaluation.metrics import (
    compute_translation_metrics,
)
from sign_to_speech.inference.greedy import greedy_decode
from sign_to_speech.models.sign_to_text import SignToTextModel
from sign_to_speech.preprocessing.tokenizer import (
    SentencePieceTokenizer,
)
from sign_to_speech.training.device import TrainingRuntime
from sign_to_speech.training.losses import compute_text_loss


def move_batch_to_device(
    batch: SignBatch,
    device: torch.device,
) -> SignBatch:
    """Chuyển các tensor cần thiết sang thiết bị."""

    return {
        key: (value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value)
        for key, value in batch.items()
    }


def train_epoch(
    model: SignToTextModel,
    dataloader: Iterable[SignBatch],
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: torch.amp.GradScaler,
    runtime: TrainingRuntime,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Huấn luyện mô hình trong một epoch."""

    model.train()

    training_config = config["training"]

    accumulation_steps = training_config["gradient_accumulation_steps"]

    clip_norm = training_config["gradient_clip_norm"]

    label_smoothing = config["loss"]["label_smoothing"]

    log_interval = config["logging"]["log_every_n_steps"]

    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    total_samples = 0
    total_batches = 0

    optimizer_steps = 0
    skipped_steps = 0
    last_used_lr = None

    iterator = iter(dataloader)

    while True:
        # Chỉ giữ các mini-batch hiện tại trên CPU.
        group = list(islice(iterator, accumulation_steps))

        if not group:
            break

        # Tổng số token hợp lệ trong nhóm tích lũy.
        token_counts = [int(batch["tgt_labels"].ne(model.pad_id).sum().item()) for batch in group]

        group_tokens = sum(token_counts)

        if group_tokens == 0:
            raise ValueError("Training group contains no valid tokens.")

        optimizer.zero_grad(set_to_none=True)

        for batch, token_count in zip(
            group,
            token_counts,
            strict=True,
        ):
            if token_count == 0:
                raise ValueError("Training batch contains no valid tokens.")

            batch = move_batch_to_device(
                batch,
                runtime.device,
            )

            # Forward và tính loss.
            with runtime.autocast():
                output = model(
                    batch["src_features"],
                    batch["src_lengths"],
                    batch["tgt_input_ids"],
                )

                stats = compute_text_loss(
                    output.logits,
                    batch["tgt_labels"],
                    pad_id=model.pad_id,
                    label_smoothing=label_smoothing,
                )

                # Chuẩn hóa theo tổng token của nhóm.
                backward_loss = stats.loss * token_count / group_tokens

            if not torch.isfinite(backward_loss):
                raise FloatingPointError("Non-finite training loss detected.")

            scaler.scale(backward_loss).backward()

            total_loss += stats.loss_sum.item()
            total_correct += stats.correct.item()
            total_tokens += stats.tokens.item()

            total_samples += len(batch["sample_ids"])
            total_batches += 1

            del output, stats, backward_loss, batch

        # Gradient clipping sau khi tích lũy.
        scaler.unscale_(optimizer)

        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=clip_norm,
            error_if_nonfinite=not scaler.is_enabled(),
        )

        previous_scale = scaler.get_scale()

        used_lr = optimizer.param_groups[0]["lr"]

        scaler.step(optimizer)
        scaler.update()

        skipped = scaler.get_scale() < previous_scale

        if skipped:
            skipped_steps += 1

        else:
            optimizer_steps += 1
            last_used_lr = used_lr

            if scheduler is not None:
                scheduler.step()

            if optimizer_steps % log_interval == 0:
                print(
                    f"Step {optimizer_steps} | "
                    f"Loss: {total_loss / total_tokens:.4f} | "
                    f"Accuracy: "
                    f"{100.0 * total_correct / total_tokens:.2f}% | "
                    f"Grad norm: {gradient_norm.item():.4f} | "
                    f"LR: {used_lr:.8f}",
                    flush=True,
                )

        optimizer.zero_grad(set_to_none=True)

    if total_tokens == 0:
        raise ValueError("Empty training epoch.")

    return {
        "loss": total_loss / total_tokens,
        "token_accuracy": (100.0 * total_correct / total_tokens),
        "tokens": total_tokens,
        "samples": total_samples,
        "batches": total_batches,
        "optimizer_steps": optimizer_steps,
        "skipped_steps": skipped_steps,
        "learning_rate": optimizer.param_groups[0]["lr"],
        "last_used_lr": last_used_lr,
    }


@torch.inference_mode()
def validate_epoch(
    model: SignToTextModel,
    dataloader: Iterable[SignBatch],
    tokenizer: SentencePieceTokenizer,
    runtime: TrainingRuntime,
    config: dict[str, Any],
    compute_generation: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Đánh giá mô hình trên tập validation."""

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    total_samples = 0
    total_batches = 0

    predictions = []

    label_smoothing = config["loss"]["label_smoothing"]

    max_new_tokens = config["validation"]["max_new_tokens"]

    for batch in dataloader:
        batch = move_batch_to_device(
            batch,
            runtime.device,
        )

        if batch["tgt_input_ids"].shape[1] > model.max_target_length:
            raise ValueError("Validation target exceeds model position limit.")

        # Validation sử dụng FP32 để ổn định.
        output = model(
            batch["src_features"],
            batch["src_lengths"],
            batch["tgt_input_ids"],
        )

        stats = compute_text_loss(
            output.logits,
            batch["tgt_labels"],
            pad_id=model.pad_id,
            label_smoothing=label_smoothing,
        )

        if not torch.isfinite(stats.loss):
            raise FloatingPointError("Non-finite validation loss detected.")

        total_loss += stats.loss_sum.item()
        total_correct += stats.correct.item()
        total_tokens += stats.tokens.item()

        total_samples += len(batch["sample_ids"])
        total_batches += 1

        del output, stats

        if compute_generation:
            generated_ids = greedy_decode(
                model,
                batch["src_features"],
                batch["src_lengths"],
                max_new_tokens=max_new_tokens,
            )

            generated_ids = generated_ids.cpu().tolist()

            for index, token_ids in enumerate(generated_ids):
                predictions.append(
                    {
                        "id": batch["sample_ids"][index],
                        "reference": batch["translations"][index],
                        "prediction": tokenizer.decode(token_ids),
                        "eos": model.eos_id in token_ids,
                    }
                )

    if total_tokens == 0:
        raise ValueError("Empty validation epoch.")

    metrics = {
        "loss": total_loss / total_tokens,
        "token_accuracy": (100.0 * total_correct / total_tokens),
        "tokens": total_tokens,
        "samples": total_samples,
        "batches": total_batches,
    }

    if compute_generation:
        generation_metrics = compute_translation_metrics(
            predictions=[item["prediction"] for item in predictions],
            references=[item["reference"] for item in predictions],
            eos_flags=[item["eos"] for item in predictions],
        )

        metrics.update(generation_metrics)

    return metrics, predictions
