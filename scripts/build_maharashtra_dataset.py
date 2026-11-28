"""Assemble unified train/val/test Maharashtra crop disease dataset on disk."""

from __future__ import annotations

import io
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(_REPO_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from datasets import ClassLabel, Dataset, DatasetDict, Features, Image as HFImage, Value, load_dataset, load_from_disk
from PIL import Image, ImageOps

from gaia_vlm.maharashtra_schema import MAHARASHTRA_CLASSES, RAW_TO_CANONICAL

STAGED_ROOT = _REPO_ROOT / "data" / "staged"
OUT_DATASET_DIR = _REPO_ROOT / "data" / "maharashtra_dataset"


def _to_jpeg_bytes(img: Image.Image, max_side: int = 512) -> dict:
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    if max(rgb.size) > max_side:
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=92)
    return {"bytes": buf.getvalue(), "path": None}


def main(train_per_class: int = 20, test_per_class: int = 3, val_per_class: int = 1, seed: int = 42) -> None:
    rng = random.Random(seed)
    per_class_pool: dict[str, list[dict]] = defaultdict(list)

    # 1. Load staged Maharashtra datasets
    for stage_dir in sorted(STAGED_ROOT.iterdir()):
        hf_dir = stage_dir / "hf_dataset"
        if not hf_dir.exists():
            continue
        ds = load_from_disk(str(hf_dir))
        slug = stage_dir.name
        for row in ds:
            raw_lbl = row["raw_label"]
            key = (slug, raw_lbl)
            if key not in RAW_TO_CANONICAL:
                raise KeyError(f"Unmapped key in staged dataset: {key}")
            canon = RAW_TO_CANONICAL[key]
            if canon is None:
                continue
            if canon not in MAHARASHTRA_CLASSES:
                raise KeyError(f"Mapped canonical id {canon!r} missing from MAHARASHTRA_CLASSES")
            per_class_pool[canon].append(
                {
                    "image_obj": row["image"],
                    "source_slug": slug,
                    "raw_label": raw_lbl,
                    "class_id": canon,
                }
            )

    # 2. Load cached PlantVillage (keeping only Maharashtra crops)
    pv = load_dataset("BrandonFors/Plant-Diseases-PlantVillage-Dataset")
    pv_names = list(pv["train"].features["label"].names)
    pv_by_canon: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    for split_name in ("train", "test"):
        for idx, lbl_id in enumerate(pv[split_name]["label"]):
            raw_lbl = pv_names[int(lbl_id)]
            canon = RAW_TO_CANONICAL[("plantvillage", raw_lbl)]
            if canon is not None:
                pv_by_canon[canon].append((split_name, idx, raw_lbl))

    # Add up to 35 stratified PlantVillage examples per canonical class (preferring train/test split separation where relevant)
    for canon, items in pv_by_canon.items():
        need = max(0, 35 - len(per_class_pool[canon]))
        if need == 0:
            continue
        chosen = rng.sample(items, min(need, len(items)))
        for split_name, idx, raw_lbl in chosen:
            per_class_pool[canon].append(
                {
                    "image_obj": pv[split_name][idx]["image"],
                    "source_slug": f"plantvillage_{split_name}",
                    "raw_label": raw_lbl,
                    "class_id": canon,
                }
            )

    # Verify every canonical class has samples
    missing = sorted(set(MAHARASHTRA_CLASSES.keys()) - set(per_class_pool.keys()))
    if missing:
        raise RuntimeError(f"Canonical classes with 0 samples: {missing}")

    class_names = sorted(MAHARASHTRA_CLASSES.keys())
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    train_records: list[dict] = []
    val_records: list[dict] = []
    test_records: list[dict] = []
    stats: dict[str, dict[str, int]] = {}

    for canon in class_names:
        items = list(per_class_pool[canon])
        rng.shuffle(items)
        n = len(items)
        # Ensure val >= 1 and test >= 2 when possible while giving train up to train_per_class
        if n >= train_per_class + val_per_class + test_per_class:
            n_val = val_per_class
            n_test = test_per_class
            n_train = train_per_class
        else:
            n_val = 1 if n >= 4 else 0
            n_test = min(2, max(1, (n - n_val) // 5))
            n_train = n - n_val - n_test

        splits_slice = {
            "val": items[:n_val],
            "test": items[n_val : n_val + n_test],
            "train": items[n_val + n_test : n_val + n_test + n_train],
        }
        stats[canon] = {
            "pool": n,
            "train": len(splits_slice["train"]),
            "val": len(splits_slice["val"]),
            "test": len(splits_slice["test"]),
        }
        lbl_idx = class_to_idx[canon]
        for split_target, bucket in (
            (train_records, splits_slice["train"]),
            (val_records, splits_slice["val"]),
            (test_records, splits_slice["test"]),
        ):
            for rec in bucket:
                split_target.append(
                    {
                        "image": _to_jpeg_bytes(rec["image_obj"]),
                        "label": lbl_idx,
                        "class_id": canon,
                        "source_slug": rec["source_slug"],
                    }
                )

    rng.shuffle(train_records)
    rng.shuffle(val_records)
    rng.shuffle(test_records)

    features = Features(
        {
            "image": HFImage(),
            "label": ClassLabel(names=class_names),
            "class_id": Value("string"),
            "source_slug": Value("string"),
        }
    )

    ds_dict = DatasetDict(
        {
            "train": Dataset.from_list(train_records, features=features),
            "validation": Dataset.from_list(val_records, features=features),
            "test": Dataset.from_list(test_records, features=features),
        }
    )

    if OUT_DATASET_DIR.exists():
        shutil.rmtree(OUT_DATASET_DIR, ignore_errors=True)
    OUT_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    ds_dict.save_to_disk(str(OUT_DATASET_DIR))

    summary = {
        "num_classes": len(class_names),
        "num_crops": len({MAHARASHTRA_CLASSES[c].plant for c in class_names}),
        "crops": sorted({MAHARASHTRA_CLASSES[c].plant for c in class_names}),
        "train_rows": len(train_records),
        "val_rows": len(val_records),
        "test_rows": len(test_records),
        "per_class": stats,
    }
    (OUT_DATASET_DIR / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"Built Maharashtra dataset at {OUT_DATASET_DIR}: "
        f"{summary['num_crops']} crops, {summary['num_classes']} classes | "
        f"train={summary['train_rows']}, val={summary['val_rows']}, test={summary['test_rows']}"
    )


if __name__ == "__main__":
    main()
