"""Evaluate base vs fine-tuned Qwen3-VL-2B on held-out crop & disease test images."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(_REPO_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from gaia_vlm.dataset_utils import (
    get_entry_any,
    load_maharashtra_splits,
    load_plantvillage_splits,
    stratified_sample,
)
from gaia_vlm.modeling import (
    BASE_MODEL_ID,
    DEFAULT_ADAPTER_DIR,
    load_base_model,
    load_finetuned_model,
    load_processor,
    predict_diagnosis,
)


def normalize_text(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def match_plant(pred_parsed: dict[str, Any] | None, raw_text: str, expected_plant: str) -> bool:
    exp = normalize_text(expected_plant)
    aliases = {exp}
    if "corn" in exp or "maize" in exp:
        aliases.update({"corn", "maize"})
    if "bell pepper" in exp:
        aliases.update({"pepper", "bell pepper", "capsicum"})
    if "eggplant" in exp or "brinjal" in exp:
        aliases.update({"eggplant", "brinjal", "aubergine"})
    if "okra" in exp or "bhindi" in exp:
        aliases.update({"okra", "bhindi", "ladies finger"})
    if "pigeon pea" in exp or "tur" in exp:
        aliases.update({"pigeon pea", "tur", "arhar"})
    if "blackgram" in exp or "urad" in exp:
        aliases.update({"blackgram", "black gram", "urad"})
    if "groundnut" in exp or "peanut" in exp:
        aliases.update({"groundnut", "peanut"})
    if "finger millet" in exp or "ragi" in exp:
        aliases.update({"finger millet", "ragi", "mandua"})
    if "citrus" in exp or "mosambi" in exp:
        aliases.update({"citrus", "orange", "mosambi"})
    if "cowpea" in exp or "chavli" in exp:
        aliases.update({"cowpea", "chavli", "bean"})

    if pred_parsed and isinstance(pred_parsed.get("plant"), str):
        pred_p = normalize_text(pred_parsed["plant"])
        if any(a in pred_p or pred_p in a for a in aliases if pred_p):
            return True
    raw_norm = normalize_text(raw_text)
    return any(a in raw_norm for a in aliases)


def match_health_status(
    pred_parsed: dict[str, Any] | None, expected_health: str
) -> bool:
    if not pred_parsed:
        return False
    pred_h = normalize_text(str(pred_parsed.get("health_status", "")))
    return pred_h == normalize_text(expected_health)


def match_condition(
    pred_parsed: dict[str, Any] | None,
    raw_text: str,
    expected_condition: str,
    expected_health: str,
) -> bool:
    exp = normalize_text(expected_condition)
    candidates: list[str] = []
    if pred_parsed:
        for key in ("condition", "possible_diagnosis"):
            val = pred_parsed.get(key)
            if isinstance(val, str):
                candidates.append(normalize_text(val))
    else:
        candidates.append(normalize_text(raw_text))

    if expected_health == "healthy":
        return any("healthy" in c for c in candidates)

    core_exp = normalize_text(re.sub(r"\(.*?\)", "", expected_condition))
    tokens = [t for t in core_exp.split() if len(t) > 2]
    for cand in candidates:
        if exp and exp in cand:
            return True
        if core_exp and core_exp in cand:
            return True
        if tokens and all(tok in cand for tok in tokens):
            return True
    return False


def evaluate_model_on_split(
    model: Any,
    processor: Any,
    eval_ds: Any,
    label_names: list[str],
    tag: str,
) -> dict[str, Any]:
    n = len(eval_ds)
    valid_json_cnt = 0
    plant_ok = 0
    health_ok = 0
    condition_ok = 0
    exact_joint_ok = 0
    per_crop_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "plant_ok": 0, "health_ok": 0, "disease_ok": 0, "joint_ok": 0}
    )
    samples_preview: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for idx in range(n):
        row = eval_ds[idx]
        label_name = label_names[int(row["label"])]
        expected = get_entry_any(label_name)
        res = predict_diagnosis(model, processor, row["image"], max_new_tokens=180)
        parsed = res["parsed"]

        is_json = res["valid_json"]
        p_ok = match_plant(parsed, res["raw_text"], expected.plant)
        h_ok = match_health_status(parsed, expected.health_status)
        c_ok = match_condition(parsed, res["raw_text"], expected.condition, expected.health_status)
        j_ok = p_ok and h_ok and c_ok

        valid_json_cnt += int(is_json)
        plant_ok += int(p_ok)
        health_ok += int(h_ok)
        condition_ok += int(c_ok)
        exact_joint_ok += int(j_ok)

        cs = per_crop_stats[expected.plant]
        cs["total"] += 1
        cs["plant_ok"] += int(p_ok)
        cs["health_ok"] += int(h_ok)
        cs["disease_ok"] += int(c_ok)
        cs["joint_ok"] += int(j_ok)

        if idx < 15 or (not j_ok and len(samples_preview) < 30):
            samples_preview.append(
                {
                    "idx": idx,
                    "expected_label": label_name,
                    "expected_plant": expected.plant,
                    "expected_condition": expected.condition,
                    "valid_json": is_json,
                    "plant_ok": p_ok,
                    "health_ok": h_ok,
                    "condition_ok": c_ok,
                    "predicted": parsed if parsed else res["raw_text"][:200],
                }
            )
        if (idx + 1) % 10 == 0 or (idx + 1) == n:
            print(
                f"[{tag}] {idx+1}/{n} | json={valid_json_cnt}/{idx+1} "
                f"plant={plant_ok}/{idx+1} health={health_ok}/{idx+1} "
                f"disease={condition_ok}/{idx+1} joint={exact_joint_ok}/{idx+1}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    return {
        "tag": tag,
        "num_samples": n,
        "elapsed_sec": round(elapsed, 1),
        "valid_json_rate": round(valid_json_cnt / n, 4),
        "plant_accuracy": round(plant_ok / n, 4),
        "health_status_accuracy": round(health_ok / n, 4),
        "disease_accuracy": round(condition_ok / n, 4),
        "joint_exact_accuracy": round(exact_joint_ok / n, 4),
        "per_crop": dict(sorted(per_crop_stats.items())),
        "samples_preview": samples_preview,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate base vs fine-tuned Qwen3-VL-2B")
    parser.add_argument("--dataset", choices=("maharashtra", "plantvillage"), default="maharashtra")
    parser.add_argument("--per-class", type=int, default=1, help="Test samples per class")
    parser.add_argument("--adapter-dir", type=Path, default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--skip-base", action="store_true")
    parser.add_argument(
        "--output-file",
        type=Path,
        default=_REPO_ROOT / "outputs" / "eval_maharashtra.json",
    )
    args = parser.parse_args()

    if args.dataset == "maharashtra":
        _, _, test_full, label_names = load_maharashtra_splits()
    else:
        _, test_full, label_names = load_plantvillage_splits()

    eval_ds = stratified_sample(test_full, label_names, samples_per_class=args.per_class, seed=99)
    print(f"Dataset={args.dataset} | Evaluating on {len(eval_ds)} held-out test images ({args.per_class}/class)...")

    results: dict[str, Any] = {}
    if not args.skip_base:
        proc = load_processor(BASE_MODEL_ID, local_files_only=True)
        base = load_base_model(BASE_MODEL_ID, local_files_only=True)
        base.eval()
        results["base"] = evaluate_model_on_split(base, proc, eval_ds, label_names, "base")
        del base
        import torch
        torch.cuda.empty_cache()

    ft_model, ft_proc = load_finetuned_model(args.adapter_dir, BASE_MODEL_ID, local_files_only=True)
    results["finetuned"] = evaluate_model_on_split(ft_model, ft_proc, eval_ds, label_names, "finetuned")

    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved evaluation results to {args.output_file}")


if __name__ == "__main__":
    main()
