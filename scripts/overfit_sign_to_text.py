"""Thử học thuộc một batch train How2Sign và kiểm tra checkpoint."""

import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import torch

from sign_to_speech.data.dataloader import create_dataloader
from sign_to_speech.data.dataset import How2SignDataset
from sign_to_speech.data.manifest import load_manifest
from sign_to_speech.inference.greedy import greedy_decode
from sign_to_speech.models.sign_to_text import SignToTextModel
from sign_to_speech.preprocessing.feature_processor import I3DFeatureProcessor
from sign_to_speech.preprocessing.tokenizer import SentencePieceTokenizer
from sign_to_speech.training.losses import compute_text_loss
from sign_to_speech.utils.config import (
    PROJECT_ROOT,
    get_project_paths,
    load_data_config,
    load_tokenizer_config,
    load_yaml,
)
from sign_to_speech.utils.seed import set_seed


def save_json(path: Path, obj) -> None:
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def save_figures(folder, history):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for key, name, title, color in [
        ("loss", "training_loss", "Cross entropy", "#2563eb"),
        ("accuracy_pct", "token_accuracy", "Token đúng khi có tiền tố chuẩn (%)", "#087f5b"),
        ("exact_pct", "exact_match", "Chuỗi tự sinh khớp hoàn toàn (%)", "#9333ea"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        ax.plot([r["step"] for r in history], [r[key] for r in history], "o-", color=color)
        ax.set(title=title + " · Một batch train How2Sign", xlabel="Số bước AdamW")
        if key != "loss":
            ax.set_ylim(-3, 103)
        ax.grid(alpha=0.2)
        fig.savefig(folder / f"{name}.png", dpi=160)
        plt.close(fig)


def main():
    cfg = PROJECT_ROOT / "configs"
    config = load_yaml(cfg / "training/overfit.yaml")
    exp, ds, train = config["experiment"], config["dataset"], config["training"]
    opt, gen, out = config["optimizer"], config["generation"], config["output"]
    if (ds["split"], opt["name"], config["loss"]["name"], gen["strategy"]) != (
        "train",
        "adamw",
        "cross_entropy",
        "greedy",
    ):
        raise ValueError("Chỉ hỗ trợ train, AdamW, cross entropy và greedy.")
    if min(train[k] for k in ("max_steps", "evaluation_interval", "log_interval")) < 1:
        raise ValueError("Số bước và chu kỳ phải dương.")
    set_seed(exp["seed"])
    device = exp["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    paths = get_project_paths()
    data = load_data_config()
    data["seed"] = exp["seed"]
    data["dataloader"].update(batch_size=ds["batch_size"], shuffle_train=ds["shuffle"])
    enc = load_yaml(cfg / "model/encoder.yaml")
    dec = load_yaml(cfg / "model/text_decoder.yaml")
    model = SignToTextModel(enc, dec).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=opt["learning_rate"],
        betas=tuple(opt["betas"]),
        weight_decay=opt["weight_decay"],
        eps=opt["eps"],
    )
    t = load_tokenizer_config()["tokenizer"]
    token_path = paths.tokenizer_dir / t["output_dir"] / (t["model_prefix"] + ".model")
    tokenizer = SentencePieceTokenizer(token_path)
    token_hash = hashlib.sha256(token_path.read_bytes()).hexdigest()
    root = paths.samples_dir / ds["sample_dir"]
    rows = load_manifest(root / "metadata/train.jsonl", expected_split="train")
    dataset = How2SignDataset(
        rows, root, tokenizer, I3DFeatureProcessor.from_config(data), model.max_target_length
    )
    if len(dataset) < ds["batch_size"]:
        raise ValueError("Không đủ mẫu train cho batch.")
    # Chỉ lấy một batch duy nhất, giữ nguyên cho mọi bước.
    batch = next(iter(create_dataloader(dataset, data)))
    x, lengths, ids, labels = [
        batch[k].to(device) for k in ("src_features", "src_lengths", "tgt_input_ids", "tgt_labels")
    ]
    refs = [row[row != model.pad_id].tolist() for row in labels]
    limit = gen["max_new_tokens"]
    if not max(map(len, refs)) <= limit <= model.max_target_length:
        raise ValueError("Kiểm tra max_new_tokens và độ dài nhãn gồm EOS.")
    if any(not r or r[-1] != model.eos_id for r in refs):
        raise ValueError("Thiếu EOS ở nhãn.")
    n = len(refs)
    run = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    folder = paths.output_dir / out["experiment_dir"] / run
    checkpoint = paths.checkpoint_dir / out["checkpoint_dir"] / run / "best.pt"
    folder.mkdir(parents=True, exist_ok=False)
    if out["save_checkpoint"]:
        checkpoint.parent.mkdir(parents=True, exist_ok=False)
    save_json(folder / "selected_samples.json", batch["sample_ids"])
    print("Thư mục kết quả", folder)
    print("Thiết bị", device, "Số mẫu", n, "Tham số", model.count_parameters())

    @torch.no_grad()
    def evaluate(net, step):
        net.eval()
        stats = compute_text_loss(net(x, lengths, ids).logits, labels, net.pad_id)
        generated = greedy_decode(net, x, lengths, limit).tolist()
        predictions = []
        for i, row in enumerate(generated):
            tokens = [v for v in row if v != net.pad_id]
            predictions.append(
                dict(
                    id=batch["sample_ids"][i],
                    reference=batch["translations"][i],
                    prediction=tokenizer.decode(tokens),
                    token_ids=tokens,
                    exact=tokens == refs[i],
                    eos=net.eos_id in tokens,
                )
            )
        exact = sum(p["exact"] for p in predictions)
        metric = dict(
            step=step,
            loss=stats.loss.item(),
            correct=stats.correct.item(),
            tokens=stats.tokens.item(),
            accuracy_pct=100 * stats.correct.item() / stats.tokens.item(),
            exact=exact,
            exact_pct=100 * exact / n,
            eos=sum(p["eos"] for p in predictions),
        )
        return metric, predictions

    history = []
    best_key = None
    best_preds = None
    restored = False
    for step in range(train["max_steps"] + 1):
        if step % train["evaluation_interval"] == 0 or step == train["max_steps"]:
            metric, preds = evaluate(model, step)
            history.append(metric)
            print("Đánh giá", metric, flush=True)
            key = (metric["exact"], -metric["loss"])
            if best_key is None or key > best_key:
                best_key, best, best_preds = key, metric, preds
                if out["save_checkpoint"]:
                    torch.save(
                        dict(
                            model=model.state_dict(),
                            encoder=enc,
                            decoder=dec,
                            tokenizer_sha256=token_hash,
                            metrics=best,
                        ),
                        checkpoint,
                    )
            if train["early_stop_on_exact_match"] and metric["exact"] == n:
                break
        if step == train["max_steps"]:
            break
        # eval() tắt dropout nhưng vẫn cho phép tính gradient.
        model.train(not train["disable_dropout"])
        optimizer.zero_grad(set_to_none=True)
        loss = compute_text_loss(
            model(x, lengths, ids).logits, labels, model.pad_id, config["loss"]["label_smoothing"]
        ).loss
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), train["gradient_clip_norm"], error_if_nonfinite=True
        )
        optimizer.step()
        if (step + 1) % train["log_interval"] == 0:
            print(
                f"Bước {step + 1} | loss trước cập nhật {loss.item():.5f} | norm {norm.item():.4f}"
            )

    peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    if out["save_checkpoint"]:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        reloaded = SignToTextModel(state["encoder"], state["decoder"])
        reloaded.load_state_dict(state["model"])
        _, replay = evaluate(reloaded.to(device), best["step"])
        if replay != best_preds:
            raise RuntimeError("Chuỗi sau nạp checkpoint không khớp.")
        restored = True
        print("Đã nạp lại và kiểm tra", checkpoint)
    if out["save_metrics"]:
        with (folder / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
    if out["save_predictions"]:
        save_json(folder / "predictions.json", best_preds)
    save_json(
        folder / "experiment_summary.json",
        dict(
            config=config,
            device=str(device),
            torch_version=str(torch.__version__),
            best=best,
            steps=step,
            samples=n,
            peak_mib=peak,
            tokenizer_sha256=token_hash,
            checkpoint=str(checkpoint) if restored else None,
            reload_verified=restored,
        ),
    )
    if out["save_figures"]:
        save_figures(folder, history)
    for p in best_preds:
        print(p["exact"], p["prediction"])
    print(f"Kết quả tốt nhất trên batch train {best['exact']}/{n} tại bước {best['step']}")


if __name__ == "__main__":
    main()
