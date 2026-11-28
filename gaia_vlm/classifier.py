"""Stage 1 ConvNeXt-Tiny supervised disease classifier with crop-hint masking & calibration."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(_PACKAGE_ROOT / ".cache" / "torch"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

from gaia_vlm.maharashtra_schema import MAHARASHTRA_CLASSES, resolve_crop_name

DEFAULT_CLASSIFIER_PATH = Path(
    os.getenv(
        "GAIA_CLASSIFIER_PATH",
        str(_PACKAGE_ROOT / "outputs" / "convnext-tiny-maharashtra" / "model.pt"),
    )
)


def build_convnext_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
    model = models.convnext_tiny(weights=weights)
    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_eval_transform(image_size: int = 320) -> transforms.Compose:
    resize_dim = int(round(image_size * 1.1))
    return transforms.Compose(
        [
            transforms.Resize(resize_dim),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class HybridDiseaseClassifier:
    """Inference wrapper for Stage 1 ConvNeXt-Tiny with crop-hint logit masking."""

    def __init__(
        self,
        checkpoint_path: str | Path = DEFAULT_CLASSIFIER_PATH,
        device: str = "cuda:0",
    ) -> None:
        ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        self.class_names: list[str] = list(ckpt["class_names"])
        self.temperature: float = float(ckpt.get("temperature", 1.0))
        self.image_size: int = int(ckpt.get("image_size", 320))
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")

        self.model = build_convnext_model(len(self.class_names), pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.transform = build_eval_transform(self.image_size)

        self.crop_to_indices: dict[str, list[int]] = {}
        for idx, cid in enumerate(self.class_names):
            plant = MAHARASHTRA_CLASSES[cid].plant.lower()
            self.crop_to_indices.setdefault(plant, []).append(idx)

    @torch.inference_mode()
    def predict_candidates(
        self,
        image: Image.Image,
        crop_hint: str | None = None,
        top_k: int = 3,
    ) -> dict[str, Any]:
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.amp.autocast("cuda" if self.device.type == "cuda" else "cpu", dtype=torch.bfloat16):
            logits = self.model(tensor).float()[0]

        resolved_crop = resolve_crop_name(crop_hint)
        valid_indices: list[int] | None = None
        if resolved_crop and resolved_crop.lower() in self.crop_to_indices:
            valid_indices = self.crop_to_indices[resolved_crop.lower()]
            masked_logits = torch.full_like(logits, -1e9)
            masked_logits[valid_indices] = logits[valid_indices]
            probs = F.softmax(masked_logits / max(self.temperature, 0.05), dim=0)
        else:
            probs = F.softmax(logits / max(self.temperature, 0.05), dim=0)

        k = min(top_k, len(self.class_names) if valid_indices is None else len(valid_indices))
        top_probs, top_idxs = torch.topk(probs, k=k)
        candidates = []
        for p, idx in zip(top_probs.tolist(), top_idxs.tolist()):
            cid = self.class_names[idx]
            entry = MAHARASHTRA_CLASSES[cid]
            candidates.append(
                {
                    "class_id": cid,
                    "plant": entry.plant,
                    "condition": entry.condition,
                    "health_status": entry.health_status,
                    "probability": round(float(p), 4),
                }
            )

        p1 = candidates[0]["probability"] if candidates else 0.0
        p2 = candidates[1]["probability"] if len(candidates) > 1 else 0.0
        return {
            "resolved_crop": resolved_crop,
            "candidates": candidates,
            "top1_prob": p1,
            "margin": round(p1 - p2, 4),
        }
