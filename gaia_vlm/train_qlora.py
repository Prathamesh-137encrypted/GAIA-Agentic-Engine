"""QLoRA fine-tuning script for Qwen3-VL-2B-Instruct on PlantVillage (GAIA Pipeline B)."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(_REPO_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
import torch.nn.functional as F
from bitsandbytes.optim import PagedAdamW8bit
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from gaia_vlm.dataset_utils import (
    HYBRID_DATASET_DIR,
    load_maharashtra_splits,
    load_plantvillage_splits,
    stratified_sample,
    verify_schema_coverage,
)
from gaia_vlm.modeling import (
    BASE_MODEL_ID,
    DEFAULT_ADAPTER_DIR,
    PlantVillageCollator,
    attach_qlora_adapter,
    load_base_model,
    load_processor,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen3-VL-2B for GAIA plant diagnosis")
    parser.add_argument(
        "--dataset",
        choices=("maharashtra", "plantvillage"),
        default="maharashtra",
        help="Dataset bundle to train on",
    )
    parser.add_argument("--train-per-class", type=int, default=20, help="Samples per class for training")
    parser.add_argument("--val-per-class", type=int, default=1, help="Samples per class for validation loss")
    parser.add_argument("--epochs", type=float, default=2.0, help="Number of training epochs")
    parser.add_argument("--grad-accum", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--eval-every", type=int, default=100, help="Validate every N optimizer steps")
    parser.add_argument("--lr", type=float, default=2e-4, help="Peak learning rate")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_ADAPTER_DIR,
        help="Directory to save LoRA adapter and processor",
    )
    return parser.parse_args()


def prepare_kept_response_batch(
    batch: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], torch.Tensor, int]:
    """Slice trailing labels and pass ``logits_to_keep`` to avoid projecting prompt tokens."""
    labels = batch.pop("labels")
    valid_shift = labels[:, 1:] != -100
    row_has_valid = valid_shift.any(dim=1)
    if bool(row_has_valid.any()):
        first_valid = int(valid_shift[row_has_valid].int().argmax(dim=1).min().item())
        keep = labels.shape[1] - first_valid
        return batch, labels[:, first_valid:], keep
    return batch, labels, 0


@torch.no_grad()
def evaluate_loss(model: torch.nn.Module, val_loader: DataLoader) -> float:
    model.eval()
    total_loss = 0.0
    count = 0
    for batch in val_loader:
        batch = {k: v.to("cuda:0") for k, v in batch.items()}
        batch, kept_labels, keep = prepare_kept_response_batch(batch)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(**batch, logits_to_keep=keep) if keep > 0 else model(**batch)
            shift_logits = out.logits[:, :-1, :].contiguous()
            shift_labels = kept_labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        total_loss += float(loss.item())
        count += 1
    model.train()
    return total_loss / max(count, 1)


def compute_weighted_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Upweight raw_observations + plant/health/condition tokens (first ~80 tokens)."""
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid = shift_labels != -100
    active_logits = shift_logits[valid].float()
    active_labels = shift_labels[valid]
    weights = torch.ones(active_labels.shape[0], device=active_labels.device, dtype=torch.float32)
    weights[: min(80, weights.shape[0])] = 2.0
    per_tok = F.cross_entropy(active_logits, active_labels, reduction="none")
    return (per_tok * weights).sum() / weights.sum()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "maharashtra":
        train_full, val_full, _, label_names = load_maharashtra_splits(HYBRID_DATASET_DIR)
        verify_schema_coverage(label_names)
        train_ds = stratified_sample(
            train_full, label_names, samples_per_class=args.train_per_class, seed=args.seed
        )
        val_ds = stratified_sample(
            val_full, label_names, samples_per_class=args.val_per_class, seed=args.seed + 1
        )
    else:
        train_full, test_full, label_names = load_plantvillage_splits()
        verify_schema_coverage(label_names)
        train_ds = stratified_sample(
            train_full, label_names, samples_per_class=args.train_per_class, seed=args.seed
        )
        val_ds = stratified_sample(
            test_full, label_names, samples_per_class=args.val_per_class, seed=args.seed + 1
        )

    print(
        f"Dataset={args.dataset} | Training samples: {len(train_ds)} "
        f"(up to {args.train_per_class}/class across {len(label_names)} classes)"
    )
    print(f"Validation samples: {len(val_ds)}")

    processor = load_processor(BASE_MODEL_ID, local_files_only=True)
    model = load_base_model(BASE_MODEL_ID, local_files_only=True)
    model = attach_qlora_adapter(model, r=args.lora_r, lora_alpha=args.lora_alpha)
    model.print_trainable_parameters()

    collator = PlantVillageCollator(
        processor,
        label_names,
        seed=args.seed,
        enable_uncertain_aug=(args.dataset == "maharashtra"),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=1,
        shuffle=True,
        collate_fn=collator,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        collate_fn=collator,
    )

    total_micro_steps = max(1, int(math.ceil(len(train_loader) * args.epochs)))
    total_opt_steps = max(1, math.ceil(total_micro_steps / args.grad_accum))
    warmup_steps = max(1, int(0.08 * total_opt_steps))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = PagedAdamW8bit(trainable_params, lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps
    )

    init_val_loss = evaluate_loss(model, val_loader)
    print(f"Initial validation loss: {init_val_loss:.4f}")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    best_val_loss = init_val_loss
    history: list[dict[str, float | int]] = [{"step": 0, "val_loss": round(init_val_loss, 4)}]

    running_loss = 0.0
    micro_step = 0
    opt_step = 0
    t_start = time.perf_counter()

    while micro_step < total_micro_steps:
        for batch in train_loader:
            if micro_step >= total_micro_steps:
                break
            batch = {k: v.to("cuda:0") for k, v in batch.items()}
            batch, kept_labels, keep = prepare_kept_response_batch(batch)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch, logits_to_keep=keep) if keep > 0 else model(**batch)
                raw_loss = compute_weighted_loss(out.logits, kept_labels)
                loss = raw_loss / args.grad_accum
            loss.backward()
            running_loss += float(raw_loss.item())
            micro_step += 1

            is_accum_boundary = (micro_step % args.grad_accum == 0) or (
                micro_step == total_micro_steps
            )
            if is_accum_boundary:
                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % 5 == 0 or micro_step == total_micro_steps:
                    avg_loss = running_loss / (args.grad_accum if micro_step % args.grad_accum == 0 else (micro_step % args.grad_accum))
                    elapsed = time.perf_counter() - t_start
                    eta = (elapsed / micro_step) * (total_micro_steps - micro_step)
                    print(
                        f"opt_step={opt_step}/{total_opt_steps} "
                        f"micro={micro_step}/{total_micro_steps} "
                        f"train_loss={avg_loss:.4f} lr={scheduler.get_last_lr()[0]:.2e} "
                        f"elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m",
                        flush=True,
                    )
                running_loss = 0.0

                if opt_step % args.eval_every == 0 and micro_step < total_micro_steps:
                    val_loss = evaluate_loss(model, val_loader)
                    print(f"[ckpt @ opt_step={opt_step}] val_loss={val_loss:.4f}", flush=True)
                    history.append({"step": opt_step, "val_loss": round(val_loss, 4)})
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        model.save_pretrained(args.output_dir)
                        processor.save_pretrained(args.output_dir)

    final_val_loss = evaluate_loss(model, val_loader)
    print(f"Final validation loss: {final_val_loss:.4f} (best={min(best_val_loss, final_val_loss):.4f})")
    history.append({"step": opt_step, "val_loss": round(final_val_loss, 4)})

    if final_val_loss <= best_val_loss:
        model.save_pretrained(args.output_dir)
        processor.save_pretrained(args.output_dir)
        print(f"Saved final LoRA adapter to {args.output_dir}")
    else:
        print(f"Kept best checkpoint already saved at {args.output_dir} (val_loss={best_val_loss:.4f})")

    meta = {
        "dataset": args.dataset,
        "num_classes": len(label_names),
        "base_model": BASE_MODEL_ID,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "epochs": args.epochs,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "total_minutes": round((time.perf_counter() - t_start) / 60.0, 2),
        "init_val_loss": round(init_val_loss, 4),
        "final_val_loss": round(final_val_loss, 4),
        "best_val_loss": round(min(best_val_loss, final_val_loss), 4),
        "history": history,
    }
    (args.output_dir / "training_summary.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
