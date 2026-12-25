"""Đối chiếu bản xuất How2Sign v1 với validation và vẽ lịch sử huấn luyện."""

import csv
import json
import math
from pathlib import Path

from matplotlib.figure import Figure

from sign_to_speech.evaluation.metrics import compute_translation_metrics

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs/experiments/sign_to_text/how2sign_v1"
DATA = ROOT / "data/processed/how2sign/v1"


def repeats(text: str) -> bool:
    words = text.casefold().split()
    triples = list(zip(words, words[1:], words[2:], strict=False))
    return len(triples) > len(set(triples))


def analyze():
    with (DATA / "val.jsonl").open(encoding="utf8") as f:
        val = {r["id"]: r["translation"] for r in map(json.loads, f)}
    with (RUN / "results/history.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    if len(val) != 1713 or [int(r["epoch"]) for r in rows] != list(range(1, 24)):
        raise ValueError("Unexpected validation size or epoch history")
    print("Repeated references", sum(map(repeats, val.values())))
    for row in rows:
        epoch = int(row["epoch"])
        (path,) = RUN.rglob(f"epoch_{epoch:03}.json")
        items = json.loads(path.read_text(encoding="utf8"))
        if len(items) != len(val) or {p["id"]: p["reference"] for p in items} != val:
            raise ValueError(f"Validation mismatch in {path}")
        texts = [p["prediction"] for p in items]
        row["unique_predictions"] = len(set(texts))
        row["repeated_trigrams_pct"] = 100 * sum(map(repeats, texts)) / len(items)
        if epoch in (1, 18, 22, 23):
            print(epoch, row["unique_predictions"], row["repeated_trigrams_pct"])
            scores = compute_translation_metrics(
                texts, [p["reference"] for p in items], [p["eos"] for p in items]
            )
            for key, value in scores.items():
                if not math.isclose(value, float(row[key]), abs_tol=1e-6):
                    raise ValueError(f"Epoch {epoch}, {key} mismatch: {value} vs {row[key]}")
    return rows


def main():
    rows = analyze()
    out = RUN / "analysis"
    out.mkdir(exist_ok=True)
    with (out / "validation.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig = Figure(figsize=(12, 9), layout="constrained")
    fig.suptitle("How2Sign  •  30.320 mẫu train và 1.713 mẫu validation", size=17)
    panels = [
        ("Loss", ["train_loss", "val_loss"]),
        ("Độ chính xác token (%)", ["train_token_accuracy", "val_token_accuracy"]),
        ("BLEU-4", ["bleu_4"]),
        ("ROUGE-L", ["rouge_l"]),
        ("Câu có cụm 3 từ lặp lại (%)", ["repeated_trigrams_pct"]),
        ("Số câu dự đoán khác nhau", ["unique_predictions"]),
    ]
    for ax, (title, keys) in zip(fig.subplots(3, 2).flat, panels, strict=True):
        for key in keys:
            train = key.startswith("train")
            ax.plot(
                range(1, 24),
                [float(r[key]) for r in rows],
                color="#b54c19" if train else "#006d77",
                marker=".",
                lw=2,
                label="Train" if train else "Validation",
            )
        ax.set_title(title, loc="left", weight="bold")
        ax.set_xticks([1, 5, 10, 15, 18, 22, 23])
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
        if len(keys) == 2:
            ax.legend(frameon=False)
    fig.savefig(out / "validation.png", dpi=160)
    print(out)


if __name__ == "__main__":
    main()
