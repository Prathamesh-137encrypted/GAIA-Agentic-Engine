"""CLI inference script for GAIA Pipeline B Two-Stage Hybrid plant leaf diagnosis."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(_REPO_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(_REPO_ROOT / ".cache" / "torch"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from gaia_vlm.classifier import DEFAULT_CLASSIFIER_PATH, HybridDiseaseClassifier
from gaia_vlm.modeling import (
    BASE_MODEL_ID,
    load_finetuned_model,
    predict_hybrid_diagnosis,
    resolve_adapter_dir,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose a plant leaf image with GAIA Two-Stage Hybrid model")
    parser.add_argument("image", type=Path, help="Path to leaf image file")
    parser.add_argument("--crop", type=str, default=None, help="Farmer-reported crop name (e.g. Tomato, Cotton, Sugarcane)")
    parser.add_argument("--adapter-dir", type=Path, default=None)
    parser.add_argument("--classifier-ckpt", type=Path, default=DEFAULT_CLASSIFIER_PATH)
    parser.add_argument("--conf-threshold", type=float, default=0.70)
    parser.add_argument("--margin-threshold", type=float, default=0.20)
    parser.add_argument("--max-new-tokens", type=int, default=360)
    args = parser.parse_args()

    adapter_dir = resolve_adapter_dir(args.adapter_dir)
    classifier = (
        HybridDiseaseClassifier(args.classifier_ckpt)
        if args.classifier_ckpt.exists()
        else None
    )
    model, processor = load_finetuned_model(adapter_dir, BASE_MODEL_ID, local_files_only=True)
    result = predict_hybrid_diagnosis(
        model,
        processor,
        classifier,
        args.image,
        crop_hint=args.crop,
        conf_threshold=args.conf_threshold,
        margin_threshold=args.margin_threshold,
        max_new_tokens=args.max_new_tokens,
    )
    if result["parsed"] is not None:
        print(json.dumps(result["parsed"], indent=2, ensure_ascii=False))
    else:
        print(result["raw_text"])


if __name__ == "__main__":
    main()
