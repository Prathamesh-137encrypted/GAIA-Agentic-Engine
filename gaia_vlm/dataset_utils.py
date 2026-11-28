"""Dataset loading, stratified sampling, and Visual-First GAIA JSON formatting."""

from __future__ import annotations

import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(_REPO_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from datasets import Dataset, load_dataset, load_from_disk
from PIL import Image, ImageEnhance, ImageFilter

from gaia_vlm.maharashtra_schema import (
    MAHARASHTRA_CLASSES,
    build_user_prompt,
    class_ids_for_crop,
)
from gaia_vlm.plantvillage_schema import PLANTVILLAGE_CLASSES, SYSTEM_PROMPT as PV_SYSTEM_PROMPT, USER_PROMPT as PV_USER_PROMPT
from gaia_vlm.maharashtra_schema import SYSTEM_PROMPT as MH_SYSTEM_PROMPT

PLANTVILLAGE_DATASET_ID = "BrandonFors/Plant-Diseases-PlantVillage-Dataset"
MAHARASHTRA_DATASET_DIR = _REPO_ROOT / "data" / "maharashtra_dataset"
HYBRID_DATASET_DIR = _REPO_ROOT / "data" / "maharashtra_hybrid_dataset"


def get_entry_any(label_name: str):
    """Lookup class metadata across Maharashtra schema and PlantVillage fallback."""
    if label_name in MAHARASHTRA_CLASSES:
        return MAHARASHTRA_CLASSES[label_name]
    if label_name in PLANTVILLAGE_CLASSES:
        return PLANTVILLAGE_CLASSES[label_name]
    raise KeyError(f"Unknown crop/disease label: {label_name!r}")


def load_plantvillage_splits() -> tuple[Dataset, Dataset, list[str]]:
    ds = load_dataset(PLANTVILLAGE_DATASET_ID)
    train_ds = ds["train"]
    test_ds = ds["test"]
    label_names = list(train_ds.features["label"].names)
    return train_ds, test_ds, label_names


def load_maharashtra_splits(
    dataset_dir: Path = HYBRID_DATASET_DIR,
) -> tuple[Dataset, Dataset, Dataset, list[str]]:
    """Load unified Maharashtra crop-disease splits (falls back to base dir if hybrid absent)."""
    target_dir = dataset_dir if dataset_dir.exists() else MAHARASHTRA_DATASET_DIR
    ds = load_from_disk(str(target_dir))
    train_ds = ds["train"]
    val_ds = ds["validation"]
    test_ds = ds["test"]
    label_names = list(train_ds.features["label"].names)
    return train_ds, val_ds, test_ds, label_names


def stratified_sample(
    dataset: Dataset,
    label_names: list[str],
    samples_per_class: int,
    seed: int = 42,
) -> Dataset:
    """Select up to `samples_per_class` examples per class in a deterministic order."""
    rng = random.Random(seed)
    by_label: dict[int, list[int]] = defaultdict(list)
    for idx, label_id in enumerate(dataset["label"]):
        by_label[int(label_id)].append(idx)

    selected_indices: list[int] = []
    for label_id in sorted(by_label.keys()):
        indices = by_label[label_id]
        if len(indices) > samples_per_class:
            indices = rng.sample(indices, samples_per_class)
        selected_indices.extend(indices)

    rng.shuffle(selected_indices)
    return dataset.select(selected_indices)


def _degrade_image_for_uncertain(
    image: Image.Image, rng: random.Random
) -> tuple[Image.Image, dict[str, Any]]:
    """Synthesize realistic blurry, dark, or overexposed frames labeled as uncertain."""
    mode = rng.choice(["blur", "dark", "glare"])
    rgb = image.convert("RGB")
    if mode == "blur":
        degraded = rgb.filter(ImageFilter.GaussianBlur(radius=rng.uniform(3.8, 5.2)))
        obs = {
            "leaf_shape": "blurred indistinct leaf outline",
            "lesion_color": "colors smeared and unresolvable",
            "lesion_texture_and_elevation": "cannot determine due to motion blur",
            "pattern_location": "unresolvable due to out-of-focus blur",
        }
        ev = ["Severe motion or focus blur prevents reliable inspection of lesion margins or texture."]
        cond = "Uncertain - Blurry Image"
    elif mode == "dark":
        degraded = ImageEnhance.Brightness(rgb).enhance(rng.uniform(0.18, 0.28))
        obs = {
            "leaf_shape": "partially obscured in heavy shadow",
            "lesion_color": "too dark to resolve color accurately",
            "lesion_texture_and_elevation": "cannot determine under low illumination",
            "pattern_location": "obscured by underexposure",
        }
        ev = ["Severe underexposure and shadow prevent reliable visual symptom inspection."]
        cond = "Uncertain - Too Dark"
    else:
        degraded = ImageEnhance.Brightness(rgb).enhance(rng.uniform(2.2, 2.7))
        obs = {
            "leaf_shape": "washed-out bright leaf outline",
            "lesion_color": "bleached by harsh glare / overexposure",
            "lesion_texture_and_elevation": "cannot determine due to specular washout",
            "pattern_location": "unresolvable in overexposed areas",
        }
        ev = ["Harsh glare / overexposure washes out lesion contrast and leaf coloration."]
        cond = "Uncertain - Overexposed Image"

    return degraded, {
        "raw_observations": obs,
        "condition": cond,
        "visible_evidence": ev,
    }


def build_conversation(
    image: Any,
    label_name: str | None = None,
    crop_hint: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
    rng: random.Random | None = None,
    enable_uncertain_aug: bool = False,
) -> list[dict[str, Any]]:
    """Build a Visual-First Qwen3-VL conversation list with optional crop_hint and candidates."""
    if label_name is not None and label_name in PLANTVILLAGE_CLASSES and label_name not in MAHARASHTRA_CLASSES:
        # Backward-compatible PlantVillage fallback
        entry = PLANTVILLAGE_CLASSES[label_name]
        return [
            {"role": "system", "content": [{"type": "text", "text": PV_SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": PV_USER_PROMPT},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": entry.to_json()}]},
        ]

    used_image = image
    target_json: str | None = None

    if label_name is not None:
        import json

        entry = get_entry_any(label_name)
        r = rng or random.Random(0)

        # Synthetic uncertain example (6% during training)
        if enable_uncertain_aug and r.random() < 0.06:
            used_image, deg = _degrade_image_for_uncertain(image, r)
            used_crop = entry.plant if r.random() < 0.8 else None
            crop_hint = used_crop
            candidates = None
            payload = {
                "raw_observations": deg["raw_observations"],
                "plant": used_crop or "Uncertain",
                "health_status": "uncertain",
                "condition": deg["condition"],
                "possible_diagnosis": "Cannot reliably diagnose from this poor-quality image; retake required",
                "issue_categories": [],
                "visible_evidence": deg["visible_evidence"],
                "assumptions": ["Image quality is insufficient for reliable symptom identification."],
                "differential": [],
                "image_quality": "poor",
            }
            target_json = json.dumps(payload, ensure_ascii=False)
        else:
            # 80% crop-conditioned + candidate-guided; 20% blind auto-detect
            if crop_hint is None and r.random() < 0.80:
                crop_hint = entry.plant
                same_crop = [c for c in class_ids_for_crop(entry.plant) if c != label_name]
                other_entry = MAHARASHTRA_CLASSES[r.choice(same_crop)] if same_crop else None
                if other_entry is not None:
                    p1 = round(r.uniform(0.74, 0.96), 2)
                    p2 = round(1.0 - p1, 2)
                    candidates = [
                        {"condition": entry.condition, "probability": p1},
                        {"condition": other_entry.condition, "probability": p2},
                    ]
                else:
                    candidates = [{"condition": entry.condition, "probability": 0.95}]
            variant = r.randint(0, 1)
            target_json = entry.to_json(evidence_variant=variant, image_quality="good")

    user_prompt = build_user_prompt(crop_hint=crop_hint, candidates=candidates)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": MH_SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": used_image},
                {"type": "text", "text": user_prompt},
            ],
        },
    ]
    if target_json is not None:
        messages.append(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": target_json}],
            }
        )
    return messages


def verify_schema_coverage(label_names: list[str]) -> None:
    missing = [
        name
        for name in label_names
        if name not in MAHARASHTRA_CLASSES and name not in PLANTVILLAGE_CLASSES
    ]
    if missing:
        raise ValueError(f"Unmapped crop/disease classes: {missing}")
