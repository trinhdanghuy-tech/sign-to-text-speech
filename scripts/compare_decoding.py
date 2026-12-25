"""So sánh greedy, beam 3 và beam 5 trên cùng các video validation."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from sign_to_speech.data.collate import SignCollator
from sign_to_speech.data.dataset import How2SignDataset
from sign_to_speech.data.manifest import load_manifest
from sign_to_speech.evaluation.metrics import compute_translation_metrics
from sign_to_speech.inference.beam import beam_decode
from sign_to_speech.models.sign_to_text import SignToTextModel
from sign_to_speech.preprocessing.feature_processor import I3DFeatureProcessor
from sign_to_speech.preprocessing.tokenizer import SentencePieceTokenizer
from sign_to_speech.utils.config import load_yaml

ROOT = Path(__file__).resolve().parents[1]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root", type=Path, help="Full I3D dataset root (default: local sample)"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "checkpoints/sign_to_text/how2sign_v1/epoch_022.pt",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=ROOT / "data/tokenizers/how2sign/v1/how2sign_bpe_4096.model",
    )
    parser.add_argument("--metadata", type=Path, default=ROOT / "data/processed/how2sign/v1")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs/experiments/sign_to_text/how2sign_v1/analysis",
    )
    args = parser.parse_args()
    full = args.dataset_root is not None
    root = args.dataset_root or ROOT / "data/samples/how2sign/v1"
    meta = args.metadata if full else root / "metadata"
    records = load_manifest(
        meta / "val.jsonl", expected_split="val", expected_count=1713 if full else 8
    )
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if hashlib.sha256(args.tokenizer.read_bytes()).hexdigest() != state["tokenizer_sha256"]:
        raise ValueError("Tokenizer mismatch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SignToTextModel(
        load_yaml(ROOT / "configs/model/encoder.yaml"),
        load_yaml(ROOT / "configs/model/text_decoder.yaml"),
    )
    model.load_state_dict(state["model"])
    model.to(device).eval()
    tokenizer = SentencePieceTokenizer(args.tokenizer)
    data = How2SignDataset(
        records,
        root,
        tokenizer,
        I3DFeatureProcessor.from_config(load_yaml(ROOT / "configs/data/how2sign.yaml")),
        model.max_target_length,
    )
    if len(data) != len(records):
        raise ValueError("Validation samples filtered")
    loader = DataLoader(data, batch_size=8, collate_fn=SignCollator(pad_id=model.pad_id))
    groups = {"greedy": 1, "beam_3": 3, "beam_5": 5}
    results = {key: [] for key in groups}
    print(device, len(data), "epoch", state["epoch"])
    for i, batch in enumerate(loader, 1):
        x = batch["src_features"].to(device)
        lengths = batch["src_lengths"].to(device)
        for key, width in groups.items():
            ids = beam_decode(model, x, lengths, beam_size=width, length_penalty=0.6)
            for name, ref, tokens in zip(
                batch["sample_ids"], batch["translations"], ids.tolist(), strict=True
            ):
                results[key].append(
                    dict(
                        id=name,
                        reference=ref,
                        prediction=tokenizer.decode(tokens),
                        eos=model.eos_id in tokens,
                    )
                )
        if i % 10 == 0:
            print(i, "/", len(loader), flush=True)
    metrics = {}
    for key, items in results.items():
        metrics[key] = compute_translation_metrics(
            [r["prediction"] for r in items],
            [r["reference"] for r in items],
            [r["eos"] for r in items],
        )
        print(key, metrics[key])
    scope = "validation" if full else "smoke"
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"decoding_{scope}_epoch_{state['epoch']:03}.json"
    path.write_text(
        json.dumps(
            dict(
                scope=scope,
                count=len(data),
                epoch=state["epoch"],
                length_penalty=0.6,
                metrics=metrics,
                predictions=results,
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
