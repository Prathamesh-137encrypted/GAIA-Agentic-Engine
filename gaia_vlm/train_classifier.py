"""Train & temperature-calibrate Stage 1 ConvNeXt-Tiny classifier on 169 Maharashtra classes."""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(_REPO_ROOT / ".cache" / "torch"))
os.environ.setdefault("HF_HOME", str(_REPO_ROOT / ".cache" / "huggingface"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_from_disk
from PIL import Image
from torch.utils.data import DataLoader, Dataset as TorchDataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.transforms import functional as TF, v2

from gaia_vlm.classifier import build_convnext_model, build_eval_transform
from gaia_vlm.maharashtra_schema import MAHARASHTRA_CLASSES

HYBRID_DATASET_DIR = _REPO_ROOT / "data" / "maharashtra_hybrid_dataset"
OUT_DIR = _REPO_ROOT / "outputs" / "convnext-tiny-maharashtra"


class HFVisionDataset(TorchDataset):
    def __init__(self, hf_ds, transform: transforms.Compose | None = None, resize_uint8: int = 0) -> None:
        self.ds = hf_ds
        self.transform = transform
        self.resize_uint8 = resize_uint8

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int):
        row = self.ds[idx]
        img = row["image"].convert("RGB")
        if self.resize_uint8 > 0:
            if img.size != (self.resize_uint8, self.resize_uint8):
                img = img.resize((self.resize_uint8, self.resize_uint8), Image.BILINEAR)
            return TF.pil_to_tensor(img), int(row["label"])
        assert self.transform is not None
        return self.transform(img), int(row["label"])


def build_gpu_train_aug(image_size: int = 320) -> v2.Compose:
    """Fast GPU-resident batch augmentation returning float32 normalized tensors."""
    return v2.Compose(
        [
            v2.RandomResizedCrop(image_size, scale=(0.65, 1.0), antialias=True),
            v2.RandomHorizontalFlip(),
            v2.RandomVerticalFlip(p=0.25),
            v2.RandomRotation(25),
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


def apply_chunked_gpu_aug(aug: v2.Compose, x_uint8: torch.Tensor, chunks: int = 4) -> torch.Tensor:
    """Apply GPU augmentations on sub-batches so samples get diverse random transforms."""
    if x_uint8.size(0) <= chunks:
        return aug(x_uint8)
    return torch.cat([aug(c) for c in torch.chunk(x_uint8, chunks=chunks, dim=0)], dim=0)


def iter_prefetched(loader: DataLoader, prefetch_size: int = 4):
    """Overlap single-thread CPU dataset decoding with GPU forward/backward without spawning processes."""
    q: queue.Queue = queue.Queue(maxsize=prefetch_size)
    sentinel = object()

    def _producer() -> None:
        try:
            for batch in loader:
                q.put(batch)
        except BaseException as exc:  # pragma: no cover - propagated immediately
            q.put(exc)
        finally:
            q.put(sentinel)

    t = threading.Thread(target=_producer, daemon=True)
    t.start()
    while True:
        item = q.get()
        if item is sentinel:
            break
        if isinstance(item, BaseException):
            raise item
        yield item
    t.join(timeout=1.0)


@torch.inference_mode()
def collect_logits(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    all_logits = []
    all_labels = []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x).float()
        all_logits.append(logits.cpu())
        all_labels.append(y)
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


def compute_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_names: list[str],
    crop_to_indices: dict[str, list[int]],
    temperature: float = 1.0,
) -> dict[str, float]:
    n = len(labels)
    preds_blind = logits.argmax(dim=1)
    blind_acc = float((preds_blind == labels).float().mean().item())

    crop_correct = 0
    top2_crop_correct = 0
    conf_total = 0
    conf_correct = 0

    for i in range(n):
        true_idx = int(labels[i].item())
        crop = MAHARASHTRA_CLASSES[class_names[true_idx]].plant.lower()
        idxs = crop_to_indices[crop]
        masked = torch.full_like(logits[i], -1e9)
        masked[idxs] = logits[i, idxs]
        probs = F.softmax(masked / max(temperature, 0.05), dim=0)
        k = min(2, len(idxs))
        top_p, top_i = torch.topk(probs, k=k)
        p1 = float(top_p[0].item())
        p2 = float(top_p[1].item()) if k > 1 else 0.0
        pred1 = int(top_i[0].item())
        if pred1 == true_idx:
            crop_correct += 1
        if true_idx in top_i.tolist():
            top2_crop_correct += 1
        if p1 >= 0.70 and (p1 - p2) >= 0.20:
            conf_total += 1
            if pred1 == true_idx:
                conf_correct += 1

    return {
        "blind_top1": round(blind_acc, 4),
        "crop_hint_top1": round(crop_correct / max(n, 1), 4),
        "crop_hint_top2": round(top2_crop_correct / max(n, 1), 4),
        "confident_coverage": round(conf_total / max(n, 1), 4),
        "confident_accuracy": round(conf_correct / max(conf_total, 1), 4),
    }


def fit_temperature(val_logits: torch.Tensor, val_labels: torch.Tensor, class_names: list[str], crop_to_indices: dict[str, list[int]]) -> float:
    """Calibrate scalar temperature on crop-masked validation logits via NLL minimization."""
    logits_norm = val_logits.detach().clone()
    labels_norm = val_labels.detach().clone()
    masked_logits = torch.full_like(logits_norm, -1e9)
    for i in range(len(labels_norm)):
        crop = MAHARASHTRA_CLASSES[class_names[int(labels_norm[i].item())]].plant.lower()
        idxs = crop_to_indices[crop]
        masked_logits[i, idxs] = logits_norm[i, idxs]

    log_t = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def closure():
        opt.zero_grad()
        t = torch.exp(log_t).clamp(0.2, 5.0)
        loss = F.cross_entropy(masked_logits / t, labels_norm)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).clamp(0.2, 5.0).item())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=0, help="Optional step cap for smoke test")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ds = load_from_disk(str(HYBRID_DATASET_DIR))
    class_names = list(ds["train"].features["label"].names)
    num_classes = len(class_names)

    crop_to_indices: dict[str, list[int]] = defaultdict(list)
    for i, cid in enumerate(class_names):
        crop_to_indices[MAHARASHTRA_CLASSES[cid].plant.lower()].append(i)

    train_labels = [int(x) for x in ds["train"]["label"]]
    counts = Counter(train_labels)
    sample_weights = [1.0 / math.sqrt(counts[lbl]) for lbl in train_labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_labels), replacement=True)

    train_resize = int(round(args.image_size * 1.1))
    train_ds = HFVisionDataset(ds["train"], resize_uint8=train_resize)
    val_ds = HFVisionDataset(ds["validation"], build_eval_transform(args.image_size))
    test_ds = HFVisionDataset(ds["test"], build_eval_transform(args.image_size))

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        pin_memory=True,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    gpu_train_aug = build_gpu_train_aug(args.image_size).to(device)

    steps_per_epoch = min(len(train_loader), args.max_steps) if args.max_steps else len(train_loader)
    print(
        f"Training ConvNeXt-Tiny on {len(train_ds)} train / {len(val_ds)} val / {len(test_ds)} test "
        f"({num_classes} classes, {steps_per_epoch} steps/epoch)",
        flush=True,
    )

    model = build_convnext_model(num_classes, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs * steps_per_epoch, 1))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_score = -1.0
    best_state = None
    history = []
    t0 = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        steps_done = 0
        batch_iter = iter_prefetched(train_loader) if args.num_workers == 0 else train_loader
        for step_idx, (x_u8, y) in enumerate(batch_iter, start=1):
            x_dev = x_u8.to(device, non_blocking=True)
            with torch.no_grad():
                x = apply_chunked_gpu_aug(gpu_train_aug, x_dev, chunks=4)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())
            steps_done = step_idx
            if step_idx % 300 == 0:
                print(
                    f"  [Ep {epoch:02d}] step {step_idx}/{steps_per_epoch} | "
                    f"loss={total_loss/steps_done:.4f} | elapsed={(time.perf_counter()-t0)/60:.1f}m",
                    flush=True,
                )
            if args.max_steps and step_idx >= args.max_steps:
                break

        val_logits, val_labels = collect_logits(model, val_loader, device)
        metrics = compute_metrics(val_logits, val_labels, class_names, crop_to_indices)
        score = 0.5 * metrics["crop_hint_top1"] + 0.5 * metrics["blind_top1"]
        avg_loss = total_loss / max(steps_done, 1)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | loss={avg_loss:.4f} | "
            f"val_blind={metrics['blind_top1']:.4f} val_crop_hint={metrics['crop_hint_top1']:.4f} "
            f"| elapsed={(time.perf_counter()-t0)/60:.1f}m",
            flush=True,
        )
        history.append({"epoch": epoch, "loss": round(avg_loss, 4), **metrics})
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "state_dict": best_state,
                    "class_names": class_names,
                    "temperature": 1.0,
                    "image_size": args.image_size,
                },
                OUT_DIR / "model.pt",
            )

    model.load_state_dict(best_state)
    val_logits, val_labels = collect_logits(model, val_loader, device)
    temperature = fit_temperature(val_logits, val_labels, class_names, crop_to_indices)
    val_metrics = compute_metrics(val_logits, val_labels, class_names, crop_to_indices, temperature=temperature)

    test_logits, test_labels = collect_logits(model, test_loader, device)
    test_metrics = compute_metrics(test_logits, test_labels, class_names, crop_to_indices, temperature=temperature)

    ckpt_path = OUT_DIR / "model.pt"
    torch.save(
        {
            "state_dict": best_state,
            "class_names": class_names,
            "temperature": temperature,
            "image_size": args.image_size,
        },
        ckpt_path,
    )

    report = {
        "temperature": round(temperature, 4),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "history": history,
        "elapsed_minutes": round((time.perf_counter() - t0) / 60.0, 2),
    }
    (OUT_DIR / "classifier_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved calibrated ConvNeXt-Tiny to {ckpt_path} (T={temperature:.3f})")
    print("TEST METRICS:", json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()
