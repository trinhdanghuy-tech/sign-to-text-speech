"""So sánh hai lần huấn luyện How2Sign trên validation. Chạy từ thư mục dự án."""
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

BASE = Path("outputs/experiments/sign_to_text")
RUN = "20261226-054219-560808"
COLORS = {"V1": "#22549b", "V2-A": "#ba4b17"}
METRICS = {
    "val_loss": "Validation loss", "val_token_accuracy": "Token accuracy (%)",
    "bleu_1": "BLEU-1", "bleu_2": "BLEU-2", "bleu_3": "BLEU-3",
    "bleu_4": "BLEU-4", "rouge_l": "ROUGE-L", "exact_match": "Exact match (%)"
}


def read_run(folder, epochs):
    path = folder / "results/history.csv"
    df = pd.read_csv(path).set_index("epoch").sort_index()
    if df.index.tolist() != list(range(1, epochs + 1)):
        raise ValueError(f"Unexpected epoch sequence in {path}")
    keys = [*METRICS, "train_loss", "epoch_seconds", "peak_gpu_memory_mib"]
    if not np.isfinite(df[keys].to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite metrics in {path}")
    if "val_samples" in df and not df.val_samples.eq(1713).all():
        raise ValueError(f"Unexpected validation split in {path}")
    df["gap"] = df.val_loss - df.train_loss
    return df


def main():
    runs = {"V1": read_run(BASE / "how2sign_v1", 23),
            "V2-A": read_run(BASE / "how2sign_v2a" / RUN, 20)}
    out = BASE / "how2sign_v2a" / RUN / "comparison" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    best, picks, costs = [], [], []
    for name, df in runs.items():
        for key in METRICS:
            ep = df[key].idxmin() if key == "val_loss" else df[key].idxmax()
            best.append(dict(model=name, metric=key, epoch=ep, value=df.at[ep, key]))
        for key, ep in [("val_loss", df.val_loss.idxmin()), ("bleu_4", df.bleu_4.idxmax())]:
            picks.append(dict(model=name, selected_by=key, epoch=ep,
                              **df.loc[ep, list(METRICS)].to_dict()))
        shared = df.loc[2:20]
        costs.append(dict(model=name, seconds_mean=shared.epoch_seconds.mean(),
                          peak_mib=shared.peak_gpu_memory_mib.max()))
    best = pd.DataFrame(best)
    cost = pd.DataFrame(costs)
    for file, frame in [("best_metrics", best), ("selected_checkpoints", pd.DataFrame(picks)),
                        ("cost_epochs_02_20", cost)]:
        frame.to_csv(out / f"{file}.csv", index=False, encoding="utf-8-sig")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "pdf.fonttype": 42, "text.color": "#142b45",
                         "axes.spines.top": False, "axes.spines.right": False})

    def page(title, note, n=1):
        fig, axes = plt.subplots(1, n, figsize=(11, 6.2))
        fig.subplots_adjust(left=.10, right=.96, top=.77, bottom=.16, wspace=.29)
        fig.text(.075, .927, "HOW2SIGN    /    VALIDATION    •    GREEDY DECODING",
                 fontsize=10, color="#536880", weight="bold")
        fig.text(.075, .85, title, fontsize=19, weight="bold")
        fig.text(.075, .045, note, fontsize=10, color="#536880")
        return fig, axes

    def save(fig, stem):
        fig.savefig(out / f"{stem}.png", dpi=300)
        fig.savefig(out / f"{stem}.pdf")
        book.savefig(fig)
        plt.close(fig)

    with PdfPages(out / "How2Sign_V1_V2A.pdf") as book:
        for number, (key, title, unit) in enumerate([
            ("train_loss", "Loss trên tập huấn luyện", "Train loss"),
            ("val_loss", "Loss trên tập validation", "Validation loss"),
            ("val_token_accuracy", "Độ chính xác dự đoán token", "Token accuracy (%)"),
            ("bleu_4", "Chất lượng dịch theo BLEU-4", "BLEU-4"),
            ("rouge_l", "Chất lượng dịch theo ROUGE-L", "ROUGE-L"),
            ("gap", "Khoảng cách giữa validation loss và train loss", "Val loss − train loss")
        ], 1):
            note = "V2-A dừng tại epoch 20. V1 tiếp tục đến epoch 23."
            if key == "gap":
                note = "Loss huấn luyện được ghi trong quá trình cập nhật. Loss validation được đo cuối epoch."
            fig, ax = page(title, note)
            for name, df in runs.items():
                y = df[key]
                label = name
                if key != "gap":
                    ep = y.idxmin() if key.endswith("loss") else y.idxmax()
                    label += f"   {y.loc[ep]:.4f} (epoch {ep})"
                    ax.scatter(ep, y.loc[ep], s=90, color=COLORS[name], edgecolor="white", zorder=4)
                ax.plot(y.index, y, "o-" if name == "V1" else "s--", ms=4,
                        lw=2, color=COLORS[name], label=label)
            ax.grid(axis="y", alpha=.22)
            ax.set(xlabel="Epoch", ylabel=unit, xticks=range(1,24,2))
            ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0,1))
            save(fig, f"{number:02}_{key}")

        fig, axes = page("Chi phí tính toán trong các epoch 2–20",
                         "Hai lần chạy đều dùng RAM cache trong giai đoạn này. V1 đọc trực tiếp ở epoch 1.", 2)
        for ax, key, title in zip(axes, ["seconds_mean", "peak_mib"],
                                  ["Thời gian trung bình (giây/epoch)", "VRAM cấp phát cực đại (MiB)"]):
            bars = ax.bar(cost.model, cost[key], width=.54, color=list(COLORS.values()))
            ax.bar_label(bars, fmt="%.2f", padding=5)
            ax.set_title(title, fontsize=12)
            ax.set_ylim(0, cost[key].max()*1.2)
        save(fig, "07_resources")

        fig, ax = page("Giá trị tốt nhất của từng chỉ số",
                       "Mỗi dòng chọn epoch riêng. Chênh lệch = V2-A − V1. Với loss, giá trị thấp hơn là tốt hơn.")
        ax.axis("off")
        rows = []
        for key, label in METRICS.items():
            a, b = best[best.metric == key].itertuples(index=False)
            rows.append([label, f"{a.value:.4f}", int(a.epoch), f"{b.value:.4f}", int(b.epoch),
                         f"{b.value-a.value:+.4f}"])
        table = ax.table(cellText=rows, cellLoc="center", bbox=[0,0,1,1],
                         colWidths=[.26,.14,.12,.14,.12,.18],
                         colLabels=["Chỉ số","V1","Epoch","V2-A","Epoch","Chênh lệch"])
        table.auto_set_font_size(False)
        table.set_fontsize(11)
        for (i,j), cell in table.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_facecolor("#183951" if i == 0 else ("#eaf1f6" if i%2 else "#f7f9fb"))
            if i == 0:
                cell.set_text_props(color="white", weight="bold")
        save(fig, "08_best_metrics")
    print(cost.to_string(index=False))
    print("Saved 8 PNG, 8 PDF, 1 combined PDF, 3 CSV")
    print(out.resolve())


if __name__ == "__main__":
    main()
