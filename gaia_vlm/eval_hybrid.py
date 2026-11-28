"""Benchmark Two-Stage Hybrid pipeline (Blind vs Crop-Hinted vs Selective Confident)."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(_REPO_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(_REPO_ROOT / ".cache" / "torch"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from PIL import ImageFilter

from gaia_vlm.classifier import DEFAULT_CLASSIFIER_PATH, HybridDiseaseClassifier
from gaia_vlm.dataset_utils import HYBRID_DATASET_DIR, get_entry_any, load_maharashtra_splits
from gaia_vlm.eval_model import match_condition, match_health_status, match_plant
from gaia_vlm.modeling import (
    BASE_MODEL_ID,
    load_finetuned_model,
    predict_hybrid_batch,
    predict_hybrid_diagnosis,
    resolve_adapter_dir,
)


def run_eval_mode(
    vlm_model: Any,
    vlm_processor: Any,
    classifier: HybridDiseaseClassifier,
    test_ds: Any,
    label_names: list[str],
    use_crop_hint: bool,
    conf_threshold: float,
    margin_threshold: float,
    batch_size: int = 4,
) -> dict[str, Any]:
    n = len(test_ds)
    valid_json_cnt = 0
    vlm_valid_json_cnt = 0
    vlm_raw_first_cnt = 0
    vlm_disease_ok = 0
    plant_ok = 0
    health_ok = 0
    disease_ok = 0
    joint_ok = 0
    uncertain_cnt = 0
    confused_cnt = 0
    conf_answered = 0
    conf_disease_ok = 0
    top2_covered = 0
    per_crop: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "disease_ok": 0, "confident": 0, "confident_ok": 0}
    )
    previews: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        rows = [test_ds[i] for i in range(start, end)]
        expected_list = [get_entry_any(label_names[int(r["label"])]) for r in rows]
        label_list = [label_names[int(r["label"])] for r in rows]
        hints = [exp.plant if use_crop_hint else None for exp in expected_list]
        imgs = [r["image"] for r in rows]

        results = predict_hybrid_batch(
            vlm_model,
            vlm_processor,
            classifier,
            imgs,
            crop_hints=hints,
            conf_threshold=conf_threshold,
            margin_threshold=margin_threshold,
        )
        for offset, (res, expected, label_name) in enumerate(zip(results, expected_list, label_list)):
            idx = start + offset
            parsed = res["parsed"]
            is_json = bool(res["valid_json"] and parsed is not None)
            valid_json_cnt += int(is_json)
            vlm_valid_json_cnt += int(bool(res.get("vlm_valid_json")))
            vlm_raw_first_cnt += int(bool(res.get("vlm_raw_first")))

            vlm_parsed = res.get("vlm_parsed") or {}
            if vlm_parsed and match_condition(
                vlm_parsed, res["raw_text"], expected.condition, expected.health_status
            ):
                vlm_disease_ok += 1

            cands = parsed.get("top_candidates", []) if parsed else []
            top2_ids = [c["class_id"] for c in cands[:2]]
            if label_name in top2_ids:
                top2_covered += 1

            is_unc = bool(parsed and parsed.get("health_status") == "uncertain")
            is_conf = bool(parsed and parsed.get("is_confused"))
            uncertain_cnt += int(is_unc)
            confused_cnt += int(is_conf)

            # Evaluate raw top-1 candidate accuracy and selective accuracy when not uncertain
            top1_cond = cands[0]["condition"] if cands else (parsed.get("condition") if parsed else "")
            top1_plant = cands[0]["plant"] if cands else (parsed.get("plant") if parsed else "")
            top1_health = cands[0]["health_status"] if cands else (parsed.get("health_status") if parsed else "")

            p_ok = match_plant({"plant": top1_plant}, res["raw_text"], expected.plant)
            h_ok = match_health_status({"health_status": top1_health}, expected.health_status)
            c_ok = match_condition(
                {"condition": top1_cond, "possible_diagnosis": top1_cond},
                res["raw_text"],
                expected.condition,
                expected.health_status,
            )
            j_ok = p_ok and h_ok and c_ok

            plant_ok += int(p_ok)
            health_ok += int(h_ok)
            disease_ok += int(c_ok)
            joint_ok += int(j_ok)

            cs = per_crop[expected.plant]
            cs["total"] += 1
            cs["disease_ok"] += int(c_ok)

            if not is_unc:
                conf_answered += 1
                conf_disease_ok += int(c_ok)
                cs["confident"] += 1
                cs["confident_ok"] += int(c_ok)

            if idx < 10 or (is_unc and len(previews) < 20):
                previews.append(
                    {
                        "idx": idx,
                        "expected_label": label_name,
                        "use_crop_hint": use_crop_hint,
                        "top1_ok": c_ok,
                        "uncertain": is_unc,
                        "confused": is_conf,
                        "predicted": parsed,
                    }
                )

        print(
            f"[hybrid crop_hint={use_crop_hint}] {end}/{n} | "
            f"plant={plant_ok}/{end} disease={disease_ok}/{end} top2={top2_covered}/{end} "
            f"vlm_json={vlm_valid_json_cnt}/{end} vlm_obs1st={vlm_raw_first_cnt}/{end} | "
            f"confident_acc={conf_disease_ok}/{max(conf_answered,1)} ({conf_answered} answered, {uncertain_cnt} uncertain)",
            flush=True,
        )

    return {
        "use_crop_hint": use_crop_hint,
        "num_samples": n,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "valid_json_rate": round(valid_json_cnt / max(n, 1), 4),
        "vlm_valid_json_rate": round(vlm_valid_json_cnt / max(n, 1), 4),
        "vlm_raw_observations_first_rate": round(vlm_raw_first_cnt / max(n, 1), 4),
        "vlm_disease_accuracy": round(vlm_disease_ok / max(n, 1), 4),
        "plant_accuracy": round(plant_ok / max(n, 1), 4),
        "health_accuracy": round(health_ok / max(n, 1), 4),
        "disease_top1_accuracy": round(disease_ok / max(n, 1), 4),
        "disease_top2_coverage": round(top2_covered / max(n, 1), 4),
        "joint_exact_accuracy": round(joint_ok / max(n, 1), 4),
        "confident_coverage": round(conf_answered / max(n, 1), 4),
        "selective_disease_accuracy": round(conf_disease_ok / max(conf_answered, 1), 4),
        "uncertain_rate": round(uncertain_cnt / max(n, 1), 4),
        "confused_rate": round(confused_cnt / max(n, 1), 4),
        "per_crop": dict(sorted(per_crop.items())),
        "previews": previews,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=1, help="Held-out samples per class (up to 3)")
    parser.add_argument("--batch-size", type=int, default=4, help="VLM evaluation batch size")
    parser.add_argument("--conf-threshold", type=float, default=0.70)
    parser.add_argument("--margin-threshold", type=float, default=0.20)
    parser.add_argument("--output-file", type=Path, default=_REPO_ROOT / "outputs" / "eval_hybrid.json")
    args = parser.parse_args()

    _, _, test_full, label_names = load_maharashtra_splits(HYBRID_DATASET_DIR)
    from gaia_vlm.dataset_utils import stratified_sample

    eval_ds = stratified_sample(test_full, label_names, samples_per_class=args.per_class, seed=99)
    classifier = HybridDiseaseClassifier(DEFAULT_CLASSIFIER_PATH)
    vlm_model, vlm_proc = load_finetuned_model(resolve_adapter_dir(), BASE_MODEL_ID, local_files_only=True)

    # Verify blur gate on deliberately blurred sample
    blurred = eval_ds[0]["image"].filter(ImageFilter.GaussianBlur(radius=4.5))
    blur_res = predict_hybrid_diagnosis(
        vlm_model, vlm_proc, classifier, blurred, crop_hint=get_entry_any(label_names[int(eval_ds[0]["label"])]).plant
    )
    assert blur_res["parsed"]["health_status"] == "uncertain", blur_res
    assert blur_res["parsed"]["recommended_capture"], blur_res

    results = {
        "blur_gate_check": blur_res["parsed"],
        "blind": run_eval_mode(
            vlm_model, vlm_proc, classifier, eval_ds, label_names,
            use_crop_hint=False,
            conf_threshold=args.conf_threshold,
            margin_threshold=args.margin_threshold,
            batch_size=args.batch_size,
        ),
        "crop_hinted": run_eval_mode(
            vlm_model, vlm_proc, classifier, eval_ds, label_names,
            use_crop_hint=True,
            conf_threshold=args.conf_threshold,
            margin_threshold=args.margin_threshold,
            batch_size=args.batch_size,
        ),
    }
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved hybrid evaluation to {args.output_file}")


if __name__ == "__main__":
    main()
