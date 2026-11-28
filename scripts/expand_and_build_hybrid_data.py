"""Build SHA-256 deduplicated expanded dataset for Stage 1 ConvNeXt & Stage 2 Qwen3-VL.

1. Preserves the exact held-out test & validation images from <repo_root>/data/maharashtra_dataset
   (remapping Early/Late groundnut tikka into Groundnut___Tikka_Leaf_Spot).
2. Re-stages small/fast Maharashtra datasets (<0.85 GB each) at up to 120/class into
   <repo_root>/data/staged_cls (skipping multi-GB datasets already staged at 35/class).
3. Pulls up to 120/class from already-cached PlantVillage (Tomato, Potato, Corn, Grape, etc.).
4. Deduplicates strictly by normalized SHA-256 so zero test/val images leak into train.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TMP_HF = _REPO_ROOT / "tmp_hf_cache"
_TMP_DIR = _REPO_ROOT / "tmp"

os.environ.setdefault("HF_HOME", str(_TMP_HF))
os.environ.setdefault("HF_HUB_CACHE", str(_TMP_HF / "hub"))
os.environ.setdefault("HF_DATASETS_CACHE", str(_TMP_HF / "datasets"))
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ.setdefault("TMP", str(_TMP_DIR))
os.environ.setdefault("TEMP", str(_TMP_DIR))

from datasets import ClassLabel, Dataset, DatasetDict, Features, Image as HFImage, Value, load_dataset, load_from_disk
from PIL import Image, ImageOps

from gaia_vlm.maharashtra_schema import MAHARASHTRA_CLASSES, RAW_TO_CANONICAL
from scripts.download_maharashtra_data import _clear_tmp_cache

BASE_DATASET_DIR = _REPO_ROOT / "data" / "maharashtra_dataset"
STAGED_BASE_DIR = _REPO_ROOT / "data" / "staged"
STAGED_CLS_DIR = _REPO_ROOT / "data" / "staged_cls"
OUT_HYBRID_DIR = _REPO_ROOT / "data" / "maharashtra_hybrid_dataset"
PV_HF_CACHE = _REPO_ROOT / ".cache" / "huggingface"

# Small, fast datasets (<0.85 GB) to top up to 120/class for higher disease classifier accuracy.
FAST_TOPUP_DATASETS: list[tuple[str, str]] = [
    ("banana", "Project-AgML/banana_leaf_disease_classification"),
    ("grape", "Project-AgML/grape_leaf_disease_classification"),
    ("onion", "Project-AgML/COLD_onion_leaf_disease_classification"),
    ("citrus", "Project-AgML/citrus_fruit_leaf_disease_classification"),
    ("blackgram_1", "Project-AgML/blackgram_plant_leaf_disease_classification"),
    ("mango", "Project-AgML/MangoLeafBD_disease_classification"),
    ("rice_india", "Project-AgML/rice_leaf_disease_classification_india"),
    ("rice_dhan", "Project-AgML/Dhan-Shomadhan_rice_leaf_disease_classification"),
    ("cotton_1", "Project-AgML/cotton_leaf_disease_classification"),
    ("groundnut_1", "Project-AgML/groundnut_leaf_disease_classification"),
    ("groundnut_2", "Project-AgML/groundnut_leaf_disease_classification_2"),
    ("pomegranate_2", "Project-AgML/pomegranate_disease_classification"),
    ("sugarcane", "Project-AgML/sugarcane_leaf_disease_classification"),
]


def _jpeg_bytes_and_hash(img: Image.Image, max_side: int = 512) -> tuple[dict, str]:
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    if max(rgb.size) > max_side:
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=92)
    raw = buf.getvalue()
    h = hashlib.sha256(raw).hexdigest()
    return {"bytes": raw, "path": None}, h


def _remap_existing_class_id(cid: str) -> str:
    if cid in ("Groundnut___Early_Leaf_Spot", "Groundnut___Late_Leaf_Spot"):
        return "Groundnut___Tikka_Leaf_Spot"
    return cid


def stage_fast_topups(per_class: int = 120, seed: int = 101) -> None:
    import gc
    from datasets import concatenate_datasets

    STAGED_CLS_DIR.mkdir(parents=True, exist_ok=True)
    for slug, repo_id in FAST_TOPUP_DATASETS:
        out_dir = STAGED_CLS_DIR / slug
        meta_path = out_dir / "stage_meta.json"
        if meta_path.exists():
            print(f"[SKIP TOPUP] {slug} already staged.")
            continue
        _clear_tmp_cache()
        print(f"[TOPUP] {slug} <- {repo_id} (up to {per_class}/class)...", flush=True)
        ds_dict = load_dataset(repo_id)
        splits = list(ds_dict.keys())
        combined = concatenate_datasets([ds_dict[s] for s in splits]) if len(splits) > 1 else ds_dict[splits[0]]
        feat = combined.features["label"]
        names = list(feat.names) if hasattr(feat, "names") else None

        by_lbl: dict[str, list[int]] = defaultdict(list)
        for i, lbl in enumerate(combined["label"]):
            lbl_str = names[int(lbl)] if names is not None else str(lbl)
            by_lbl[lbl_str].append(i)

        rng = random.Random(seed)
        records = []
        counts = {}
        for lbl_str in sorted(by_lbl.keys()):
            idxs = by_lbl[lbl_str]
            counts[lbl_str] = len(idxs)
            chosen = rng.sample(idxs, per_class) if len(idxs) > per_class else list(idxs)
            sub = combined.select(chosen)
            for row in sub:
                try:
                    jdict, _ = _jpeg_bytes_and_hash(row["image"])
                    records.append({"image": jdict, "source_slug": slug, "raw_label": lbl_str})
                except Exception:
                    pass
            del sub
        del ds_dict, combined
        gc.collect()

        features = Features({"image": HFImage(), "source_slug": Value("string"), "raw_label": Value("string")})
        sds = Dataset.from_list(records, features=features)
        if out_dir.exists():
            shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        sds.save_to_disk(str(out_dir / "hf_dataset"))
        meta_path.write_text(
            json.dumps({"slug": slug, "staged_rows": len(records), "raw_class_counts": counts}, indent=2),
            encoding="utf-8",
        )
        del sds, records
        gc.collect()
        _clear_tmp_cache()
        print(f"[TOPUP DONE] {slug}: {sum(min(per_class, c) for c in counts.values())} rows", flush=True)


def main(max_train_per_class: int = 120, seed: int = 42) -> None:
    rng = random.Random(seed)
    stage_fast_topups(per_class=max_train_per_class, seed=seed + 59)

    class_names = sorted(MAHARASHTRA_CLASSES.keys())
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    base_ds = load_from_disk(str(BASE_DATASET_DIR))
    heldout_hashes: set[str] = set()
    train_hashes_per_class: dict[str, set[str]] = defaultdict(set)

    val_records: list[dict] = []
    test_records: list[dict] = []
    train_pool: dict[str, list[dict]] = defaultdict(list)

    # 1. Preserve existing validation and test splits strictly disjoint from train
    for split_name, target_list in (("validation", val_records), ("test", test_records)):
        for row in base_ds[split_name]:
            canon = _remap_existing_class_id(row["class_id"])
            if canon not in class_to_idx:
                continue
            jdict, h = _jpeg_bytes_and_hash(row["image"])
            heldout_hashes.add(h)
            target_list.append(
                {
                    "image": jdict,
                    "label": class_to_idx[canon],
                    "class_id": canon,
                    "source_slug": row["source_slug"],
                }
            )

    # Also seed train_pool from existing base_ds["train"]
    for row in base_ds["train"]:
        canon = _remap_existing_class_id(row["class_id"])
        if canon not in class_to_idx:
            continue
        jdict, h = _jpeg_bytes_and_hash(row["image"])
        if h in heldout_hashes or h in train_hashes_per_class[canon]:
            continue
        train_hashes_per_class[canon].add(h)
        train_pool[canon].append(
            {
                "image": jdict,
                "label": class_to_idx[canon],
                "class_id": canon,
                "source_slug": row["source_slug"],
            }
        )

    # 2. Add samples from fast topups (staged_cls) and remaining base staged (staged)
    for root_dir in (STAGED_CLS_DIR, STAGED_BASE_DIR):
        if not root_dir.exists():
            continue
        for stage_dir in sorted(root_dir.iterdir()):
            hf_dir = stage_dir / "hf_dataset"
            if not hf_dir.exists():
                continue
            ds = load_from_disk(str(hf_dir))
            slug = stage_dir.name
            for row in ds:
                canon = RAW_TO_CANONICAL[(slug, row["raw_label"])]
                if canon is None or canon not in class_to_idx:
                    continue
                if len(train_pool[canon]) >= max_train_per_class:
                    continue
                jdict, h = _jpeg_bytes_and_hash(row["image"])
                if h in heldout_hashes or h in train_hashes_per_class[canon]:
                    continue
                train_hashes_per_class[canon].add(h)
                train_pool[canon].append(
                    {
                        "image": jdict,
                        "label": class_to_idx[canon],
                        "class_id": canon,
                        "source_slug": slug,
                    }
                )

    # 3. Top up PlantVillage classes up to 120/class from already-cached HF hub
    pv = load_dataset(
        "BrandonFors/Plant-Diseases-PlantVillage-Dataset",
        cache_dir=str(PV_HF_CACHE / "datasets"),
    )
    pv_names = list(pv["train"].features["label"].names)
    pv_by_canon: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for sp in ("train", "test"):
        for idx, lbl_id in enumerate(pv[sp]["label"]):
            canon = RAW_TO_CANONICAL[("plantvillage", pv_names[int(lbl_id)])]
            if canon is not None and canon in class_to_idx:
                pv_by_canon[canon].append((sp, idx))

    for canon, items in pv_by_canon.items():
        if len(train_pool[canon]) >= max_train_per_class:
            continue
        rng.shuffle(items)
        for sp, idx in items:
            if len(train_pool[canon]) >= max_train_per_class:
                break
            jdict, h = _jpeg_bytes_and_hash(pv[sp][idx]["image"])
            if h in heldout_hashes or h in train_hashes_per_class[canon]:
                continue
            train_hashes_per_class[canon].add(h)
            train_pool[canon].append(
                {
                    "image": jdict,
                    "label": class_to_idx[canon],
                    "class_id": canon,
                    "source_slug": f"plantvillage_{sp}",
                }
            )

    train_records: list[dict] = []
    per_class_stats: dict[str, dict[str, int]] = {}
    val_counts = defaultdict(int)
    test_counts = defaultdict(int)
    for r in val_records:
        val_counts[r["class_id"]] += 1
    for r in test_records:
        test_counts[r["class_id"]] += 1

    for canon in class_names:
        rows = train_pool[canon]
        if len(rows) > max_train_per_class:
            rows = rng.sample(rows, max_train_per_class)
        train_records.extend(rows)
        per_class_stats[canon] = {
            "train": len(rows),
            "val": val_counts[canon],
            "test": test_counts[canon],
        }

    rng.shuffle(train_records)
    features = Features(
        {
            "image": HFImage(),
            "label": ClassLabel(names=class_names),
            "class_id": Value("string"),
            "source_slug": Value("string"),
        }
    )
    out_ds = DatasetDict(
        {
            "train": Dataset.from_list(train_records, features=features),
            "validation": Dataset.from_list(val_records, features=features),
            "test": Dataset.from_list(test_records, features=features),
        }
    )
    if OUT_HYBRID_DIR.exists():
        shutil.rmtree(OUT_HYBRID_DIR, ignore_errors=True)
    OUT_HYBRID_DIR.mkdir(parents=True, exist_ok=True)
    out_ds.save_to_disk(str(OUT_HYBRID_DIR))

    summary = {
        "num_classes": len(class_names),
        "num_crops": len({MAHARASHTRA_CLASSES[c].plant for c in class_names}),
        "train_rows": len(train_records),
        "val_rows": len(val_records),
        "test_rows": len(test_records),
        "per_class": per_class_stats,
    }
    (OUT_HYBRID_DIR / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"Built hybrid dataset at {OUT_HYBRID_DIR}: {summary['num_crops']} crops, "
        f"{summary['num_classes']} classes | train={summary['train_rows']}, "
        f"val={summary['val_rows']}, test={summary['test_rows']}"
    )


if __name__ == "__main__":
    main()
