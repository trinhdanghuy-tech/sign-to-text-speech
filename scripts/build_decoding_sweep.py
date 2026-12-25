"""Build a paste-ready Kaggle cell for Notebook 04 after step 8."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RUNNER = """
from functools import partial
from IPython.display import FileLink, display
import shutil
import hashlib

assert checkpoint["epoch"] == 22 and len(validation_cache) == 1713
assert MAX_NEW_TOKENS == 128 and not model.training
assert PREDICTION_DIR.parent == METRICS_DIR.parent == OUTPUT_DIR
assert evaluation_loaders["beam_5"].batch_size == 8
assert evaluation_loaders["beam_3"].batch_size == 8
trials = [
    ("beam5_a06_tri", 5, 0.6),
    ("beam5_a08_tri", 5, 0.8),
    ("beam5_a10_tri", 5, 1.0),
    ("beam3_a06_tri", 3, 0.6),
]
results_tri = evaluation_df.to_dict("records")
original_decoder = beam_decode
try:
    beam_decode = partial(decode_trial, block_trigrams=True)
    for name, width, alpha in trials:
        cfg = dict(beam_size=width, batch_size=8, length_penalty=alpha)
        row = evaluate_decoding_method(name, cfg, evaluation_loaders[f"beam_{width}"])
        row["blocked_bpe_ngram"] = 3
        results_tri.append(row)
        pd.DataFrame(results_tri).to_csv(OUTPUT_DIR / "sweep.csv", index=False)
finally:
    beam_decode = original_decoder

summary_tri = pd.DataFrame(results_tri).sort_values("bleu_4", ascending=False)
display(summary_tri[["method", "bleu_4", "rouge_l", "repeated_trigram_rate",
                     "length_ratio", "eos_rate", "empty_prediction_rate",
                     "inference_seconds"]].round(4))
archive_tri = Path(shutil.make_archive(
    str(Path("/kaggle/working") / ("how2sign_sweep_" + OUTPUT_DIR.name)),
    "zip", root_dir=OUTPUT_DIR))
digest_tri = hashlib.sha256(archive_tri.read_bytes()).hexdigest()
checksum_tri = archive_tri.with_suffix(".sha256")
checksum_tri.write_text(digest_tri + "  " + archive_tri.name + chr(10))
print(digest_tri)
display(FileLink(archive_tri.name))
display(FileLink(checksum_tri.name))
"""


def main():
    source = (ROOT / "src/sign_to_speech/inference/beam.py").read_text(encoding="utf8")
    cell = source.replace("def beam_decode(", "def decode_trial(", 1) + RUNNER
    compile(cell, "step_09", "exec")
    target = ROOT / "outputs/experiments/sign_to_text/how2sign_v1/step_09.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(cell, encoding="utf8")
    print(target)


if __name__ == "__main__":
    main()
