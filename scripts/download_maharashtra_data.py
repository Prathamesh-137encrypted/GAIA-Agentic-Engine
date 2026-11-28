"""Download and stage up to N stratified samples per class for Maharashtra crop datasets.

Stages each dataset one at a time in a temporary HF cache under <repo_root>/tmp_hf_cache,
extracts up to `per_class` images per class into <repo_root>/data/staged/<slug>, and deletes
the raw HF cache after each dataset so disk usage stays bounded.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps

_REPO_ROOT = Path(__file__).resolve().parents[1]
TMP_HF_ROOT = _REPO_ROOT / "tmp_hf_cache"
STAGED_ROOT = _REPO_ROOT / "data" / "staged"
_TMP_DIR = _REPO_ROOT / "tmp"

os.environ.setdefault("HF_HOME", str(TMP_HF_ROOT))
os.environ.setdefault("HF_HUB_CACHE", str(TMP_HF_ROOT / "hub"))
os.environ.setdefault("HF_DATASETS_CACHE", str(TMP_HF_ROOT / "datasets"))
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ.setdefault("TMP", str(_TMP_DIR))
os.environ.setdefault("TEMP", str(_TMP_DIR))

from datasets import Dataset, Features, Image as HFImage, Value, concatenate_datasets, load_dataset


DATASETS: list[tuple[str, str]] = [
    ("sugarcane", "Project-AgML/sugarcane_leaf_disease_classification"),
    ("cotton_1", "Project-AgML/cotton_leaf_disease_classification"),
    ("cotton_2", "Project-AgML/cotton_leaf_disease_classification_bangladesh_2"),
    ("rice_india", "Project-AgML/rice_leaf_disease_classification_india"),
    ("rice_dhan", "Project-AgML/Dhan-Shomadhan_rice_leaf_disease_classification"),
    ("rice_bd", "Project-AgML/rice_disease_classification_bangladesh"),
    ("soybean", "Project-AgML/soybean_leaf_disease_classification"),
    ("blackgram_1", "Project-AgML/blackgram_plant_leaf_disease_classification"),
    ("blackgram_2", "Project-AgML/black_gram_disease_classification"),
    ("groundnut_1", "Project-AgML/groundnut_leaf_disease_classification"),
    ("groundnut_2", "Project-AgML/groundnut_leaf_disease_classification_2"),
    ("onion", "Project-AgML/COLD_onion_leaf_disease_classification"),
    ("turmeric", "Project-AgML/turmeric_leaf_disease_classification"),
    ("pomegranate_india", "Project-AgML/pomegranate_disease_classification_india"),
    ("pomegranate_2", "Project-AgML/pomegranate_disease_classification"),
    ("mango", "Project-AgML/MangoLeafBD_disease_classification"),
    ("grape", "Project-AgML/grape_leaf_disease_classification"),
    ("citrus", "Project-AgML/citrus_fruit_leaf_disease_classification"),
    ("banana", "Project-AgML/banana_leaf_disease_classification"),
    ("guava", "Project-AgML/guava_disease_classification_bangladesh"),
    ("eggplant", "Project-AgML/eggplant_leaf_disease_classification"),
    ("chilli", "WaruniSHA/chilli-diseases"),
    ("cowpea", "Project-AgML/bean_cowpea_leaf_disease_classification"),
    ("okra", "Project-AgML/OkraDiseaseNet_disease_classification"),
    ("papaya", "Project-AgML/papaya_leaf_disease_classification_bd"),
    ("cauliflower", "Project-AgML/cauliflower_leaf_disease_classification"),
    ("beejx", "bf369/BeejX-Crop-Disease-Dataset"),
]


def _clear_tmp_cache() -> None:
    if TMP_HF_ROOT.exists():
        shutil.rmtree(TMP_HF_ROOT, ignore_errors=True)
    TMP_HF_ROOT.mkdir(parents=True, exist_ok=True)


def _normalize_image_bytes(img: Image.Image, max_side: int = 512) -> dict:
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    if max(rgb.size) > max_side:
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=92)
    return {"bytes": buf.getvalue(), "path": None}


def stage_one(slug: str, repo_id: str, per_class: int, seed: int) -> dict:
    out_dir = STAGED_ROOT / slug
    meta_path = out_dir / "stage_meta.json"
    if meta_path.exists():
        print(f"[SKIP] {slug} ({repo_id}) already staged.")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    _clear_tmp_cache()
    print(f"[DOWNLOADING] {slug} <- {repo_id} ...", flush=True)
    ds_dict = load_dataset(repo_id)

    split_names = list(ds_dict.keys())
    combined = concatenate_datasets([ds_dict[s] for s in split_names]) if len(split_names) > 1 else ds_dict[split_names[0]]
    label_feat = combined.features["label"]
    names = list(label_feat.names) if hasattr(label_feat, "names") else None

    by_label: dict[str, list[int]] = defaultdict(list)
    for idx, lbl in enumerate(combined["label"]):
        lbl_str = names[int(lbl)] if names is not None else str(lbl)
        by_label[lbl_str].append(idx)

    rng = random.Random(seed)
    records = []
    class_counts = {}
    for lbl_str in sorted(by_label.keys()):
        indices = by_label[lbl_str]
        class_counts[lbl_str] = len(indices)
        chosen = rng.sample(indices, per_class) if len(indices) > per_class else list(indices)
        sub = combined.select(chosen)
        for row in sub:
            try:
                img_dict = _normalize_image_bytes(row["image"])
                records.append(
                    {
                        "image": img_dict,
                        "source_slug": slug,
                        "source_repo": repo_id,
                        "raw_label": lbl_str,
                    }
                )
            except Exception as exc:
                print(f"  [WARN] skipped bad image in {slug}/{lbl_str}: {exc}")
        del sub

    total_rows = len(combined)
    del ds_dict, combined
    gc.collect()

    features = Features(
        {
            "image": HFImage(),
            "source_slug": Value("string"),
            "source_repo": Value("string"),
            "raw_label": Value("string"),
        }
    )
    num_records = len(records)
    staged_ds = Dataset.from_list(records, features=features)
    if out_dir.exists():
        shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    staged_ds.save_to_disk(str(out_dir / "hf_dataset"))
    del staged_ds, records
    gc.collect()

    meta = {
        "slug": slug,
        "repo_id": repo_id,
        "total_source_rows": total_rows,
        "staged_rows": num_records,
        "raw_class_counts": class_counts,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    _clear_tmp_cache()
    print(
        f"[STAGED] {slug}: {num_records} rows across {len(class_counts)} classes in {meta['elapsed_sec']}s",
        flush=True,
    )
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=45, help="Max images staged per raw class")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    STAGED_ROOT.mkdir(parents=True, exist_ok=True)
    _TMP_DIR.mkdir(parents=True, exist_ok=True)

    summary = []
    for slug, repo_id in DATASETS:
        try:
            meta = stage_one(slug, repo_id, per_class=args.per_class, seed=args.seed)
            summary.append(meta)
        except Exception as exc:
            print(f"[ERROR] Failed {slug} ({repo_id}): {exc}", flush=True)
            summary.append({"slug": slug, "repo_id": repo_id, "error": str(exc)})
            _clear_tmp_cache()

    (STAGED_ROOT / "all_stages_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("DONE staging all datasets. Summary written to", STAGED_ROOT / "all_stages_summary.json")


if __name__ == "__main__":
    main()
