"""Shared Qwen3-VL & Two-Stage Hybrid loading, collation, JSON parsing, and inference."""

from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path
from typing import Any

_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(_PACKAGE_ROOT / ".cache" / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(_PACKAGE_ROOT / ".cache" / "torch"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
from PIL import Image, ImageOps
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration

from gaia_vlm.capture_guidance import assess_image_quality, get_recapture_guidance
from gaia_vlm.dataset_utils import build_conversation
from gaia_vlm.maharashtra_schema import MAHARASHTRA_CLASSES, resolve_crop_name

BASE_MODEL_ID = os.getenv("GAIA_BASE_MODEL_ID", "unsloth/Qwen3-VL-2B-Instruct-bnb-4bit")
DEFAULT_ADAPTER_DIR = Path(
    os.getenv(
        "GAIA_ADAPTER_DIR",
        str(_PACKAGE_ROOT / "outputs" / "qwen3-vl-2b-gaia-maharashtra-v2"),
    )
)
FALLBACK_ADAPTER_DIR = Path(
    os.getenv(
        "GAIA_FALLBACK_ADAPTER_DIR",
        str(_PACKAGE_ROOT / "outputs" / "qwen3-vl-2b-gaia-maharashtra"),
    )
)
MIN_PIXELS = 112 * 112
MAX_PIXELS = 384 * 384

SKIP_QUANT_MODULES = [
    "model.visual",
    "model.language_model.embed_tokens",
    "lm_head",
    "visual",
    "embed_tokens",
    "merger",
]


def resolve_adapter_dir(adapter_dir: str | Path | None = None) -> Path:
    if adapter_dir is not None:
        return Path(adapter_dir)
    env_dir = os.getenv("GAIA_ADAPTER_DIR")
    if env_dir:
        return Path(env_dir)
    if (DEFAULT_ADAPTER_DIR / "adapter_config.json").exists():
        return DEFAULT_ADAPTER_DIR
    return FALLBACK_ADAPTER_DIR


def prepare_image(image_or_path: Image.Image | str | Path, max_side: int = 1600) -> Image.Image:
    """Apply GAIA Pipeline B image preparation: EXIF fix, RGB convert, bounded resize."""
    if isinstance(image_or_path, (str, Path)):
        img = Image.open(image_or_path)
    else:
        img = image_or_path
    img = ImageOps.exif_transpose(img).convert("RGB")
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return img


def load_processor(
    model_id: str = BASE_MODEL_ID,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
    local_files_only: bool = True,
) -> Any:
    return AutoProcessor.from_pretrained(
        model_id,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        local_files_only=local_files_only,
    )


def load_base_model(
    model_id: str = BASE_MODEL_ID,
    local_files_only: bool = True,
    device_map: Any | None = None,
) -> Qwen3VLForConditionalGeneration:
    cfg = AutoConfig.from_pretrained(model_id, local_files_only=local_files_only)
    if getattr(cfg, "quantization_config", None):
        cfg.quantization_config["llm_int8_skip_modules"] = list(SKIP_QUANT_MODULES)
    has_cuda = torch.cuda.is_available()
    resolved_device_map = device_map if device_map is not None else ({"": 0} if has_cuda else "cpu")
    dtype = torch.bfloat16 if has_cuda else torch.float32
    return Qwen3VLForConditionalGeneration.from_pretrained(
        model_id,
        config=cfg,
        dtype=dtype,
        device_map=resolved_device_map,
        local_files_only=local_files_only,
    )


def attach_qlora_adapter(
    model: Qwen3VLForConditionalGeneration,
    r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
) -> Any:
    model.config.use_cache = False
    for param in model.parameters():
        param.requires_grad = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lora_cfg = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
            "qkv",
            "proj",
            "linear_fc1",
            "linear_fc2",
        ],
    )
    return get_peft_model(model, lora_cfg)


def load_finetuned_model(
    adapter_dir: str | Path | None = None,
    model_id: str = BASE_MODEL_ID,
    local_files_only: bool = True,
) -> tuple[Any, Any]:
    adapter_path = resolve_adapter_dir(adapter_dir)
    processor = AutoProcessor.from_pretrained(
        str(adapter_path) if (adapter_path / "preprocessor_config.json").exists() else model_id,
        min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS,
        local_files_only=local_files_only,
    )
    base_model = load_base_model(model_id=model_id, local_files_only=local_files_only)
    model = PeftModel.from_pretrained(base_model, str(adapter_path))
    model.eval()
    return model, processor


class PlantVillageCollator:
    """Tokenizes and collates image+JSON examples with prompt tokens masked to -100."""

    def __init__(
        self,
        processor: Any,
        label_names: list[str],
        seed: int = 42,
        enable_uncertain_aug: bool = False,
    ) -> None:
        self.processor = processor
        self.label_names = label_names
        self.rng = random.Random(seed)
        self.enable_uncertain_aug = enable_uncertain_aug

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        full_texts: list[str] = []
        prompt_texts: list[str] = []
        images: list[Image.Image] = []

        for ex in features:
            img = ex["image"]
            if not isinstance(img, Image.Image):
                img = Image.open(img)
            img = img.convert("RGB")
            label_name = self.label_names[int(ex["label"])]
            msgs = build_conversation(
                img,
                label_name=label_name,
                rng=self.rng,
                enable_uncertain_aug=self.enable_uncertain_aug,
            )
            used_img = msgs[1]["content"][0]["image"]
            full_texts.append(
                self.processor.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False
                )
            )
            prompt_texts.append(
                self.processor.apply_chat_template(
                    msgs[:-1], tokenize=False, add_generation_prompt=True
                )
            )
            images.append(used_img)

        batch = self.processor(
            text=full_texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )
        labels = batch["input_ids"].clone()

        for idx, (p_text, img) in enumerate(zip(prompt_texts, images)):
            p_inputs = self.processor(
                text=[p_text],
                images=[img],
                return_tensors="pt",
            )
            prompt_len = int(p_inputs["input_ids"].shape[1])
            labels[idx, :prompt_len] = -100

        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return batch


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Parse a JSON object from raw model output, stripping optional code fences."""
    text = raw_text.strip()
    if not text:
        return None
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


@torch.inference_mode()
def predict_diagnosis_batch(
    model: Any,
    processor: Any,
    images_or_paths: list[Image.Image | str | Path],
    crop_hints: list[str | None] | None = None,
    candidates_list: list[list[dict[str, Any]] | None] | None = None,
    max_new_tokens: int = 360,
) -> list[dict[str, Any]]:
    """Run batched left-padded VLM diagnosis cleanly and preserve tokenizer padding_side."""
    if not images_or_paths:
        return []
    n = len(images_or_paths)
    crop_list = crop_hints if crop_hints is not None else [None] * n
    cand_batches = candidates_list if candidates_list is not None else [None] * n

    imgs: list[Image.Image] = []
    prompt_texts: list[str] = []
    for img_item, ch, cands in zip(images_or_paths, crop_list, cand_batches):
        img = prepare_image(img_item)
        resolved_crop = resolve_crop_name(ch)
        msgs = build_conversation(
            img,
            label_name=None,
            crop_hint=resolved_crop,
            candidates=cands,
        )
        imgs.append(img)
        prompt_texts.append(
            processor.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        )

    tokenizer = getattr(processor, "tokenizer", None)
    orig_pad_side = getattr(tokenizer, "padding_side", None)
    if tokenizer is not None and n > 1:
        tokenizer.padding_side = "left"
    try:
        inputs = processor(
            text=prompt_texts,
            images=imgs,
            padding=(n > 1),
            return_tensors="pt",
        ).to(model.device)
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    finally:
        if tokenizer is not None and orig_pad_side is not None:
            tokenizer.padding_side = orig_pad_side

    prompt_width = int(inputs["input_ids"].shape[1])
    gen_ids = output_ids[:, prompt_width:]
    decoded = processor.batch_decode(gen_ids, skip_special_tokens=True)
    results: list[dict[str, Any]] = []
    for raw in decoded:
        raw_text = raw.strip()
        parsed = extract_json_object(raw_text)
        results.append(
            {
                "raw_text": raw_text,
                "parsed": parsed,
                "valid_json": parsed is not None,
            }
        )
    return results


@torch.inference_mode()
def predict_diagnosis(
    model: Any,
    processor: Any,
    image_or_path: Image.Image | str | Path,
    crop_hint: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
    max_new_tokens: int = 360,
) -> dict[str, Any]:
    """Run VLM diagnosis with optional crop_hint and Stage-1 visual candidates."""
    return predict_diagnosis_batch(
        model,
        processor,
        [image_or_path],
        crop_hints=[crop_hint],
        candidates_list=[candidates],
        max_new_tokens=max_new_tokens,
    )[0]


def _build_quality_rejected_result(
    quality_info: dict[str, Any],
    resolved_crop: str | None,
    cls_res: dict[str, Any] | None,
) -> dict[str, Any]:
    candidates = cls_res["candidates"] if cls_res else []
    top_ids = [c["class_id"] for c in candidates[:2]]
    plant_out = resolved_crop or (candidates[0]["plant"] if candidates else "Uncertain")
    issues_str = ", ".join(quality_info["issues"])
    result = {
        "raw_observations": {
            "leaf_shape": "unresolvable due to poor image quality",
            "lesion_color": "cannot determine reliably",
            "lesion_texture_and_elevation": "cannot determine reliably",
            "pattern_location": "unresolvable",
        },
        "plant": plant_out,
        "health_status": "uncertain",
        "condition": "Uncertain - Poor Image Quality",
        "possible_diagnosis": f"Cannot reliably diagnose ({issues_str}). Please retake the photo.",
        "issue_categories": [],
        "visible_evidence": [f"Image quality check flagged: {issues_str}."],
        "assumptions": ["Poor image sharpness or exposure prevents trustworthy visual diagnosis."],
        "differential": [c["condition"] for c in candidates[:2]],
        "image_quality": quality_info["image_quality"],
        "is_confused": False,
        "confidence": round(float(cls_res["top1_prob"]), 4) if cls_res else None,
        "confidence_caveat": "Calibrated rough indicator only; photo retake required.",
        "top_candidates": candidates,
        "uncertainty_reason": f"Image quality failed pre-check ({issues_str}).",
        "recommended_capture": get_recapture_guidance(plant_out, top_ids, quality_info),
        "quality_metrics": quality_info,
    }
    return {"raw_text": "", "parsed": result, "valid_json": True, "vlm_valid_json": None}


def _assemble_hybrid_result(
    quality_info: dict[str, Any],
    resolved_crop: str | None,
    cls_res: dict[str, Any] | None,
    vlm_res: dict[str, Any],
    conf_threshold: float,
    margin_threshold: float,
) -> dict[str, Any]:
    parsed = dict(vlm_res["parsed"]) if vlm_res["parsed"] else {}
    raw_obs = parsed.get("raw_observations") if isinstance(parsed.get("raw_observations"), dict) else {}
    vlm_valid = bool(vlm_res["valid_json"] and parsed)
    vlm_raw_first = bool(parsed and list(parsed.keys())[0] == "raw_observations" and raw_obs)
    candidates = cls_res["candidates"] if cls_res else None

    if cls_res is not None and candidates:
        p1 = cls_res["top1_prob"]
        margin = cls_res["margin"]
        c1 = candidates[0]
        c2 = candidates[1] if len(candidates) > 1 else None
        plant_out = resolved_crop or c1["plant"]

        is_low_conf = p1 < conf_threshold
        is_small_margin = (c2 is not None) and (margin < margin_threshold)

        if is_low_conf or is_small_margin or parsed.get("health_status") == "uncertain":
            top_ids = [c["class_id"] for c in candidates[:2]]
            if is_small_margin and c2 is not None:
                cond_str = f"Uncertain ({c1['condition']} vs {c2['condition']})"
                poss_str = (
                    f"Confused between {c1['condition']} ({round(p1 * 100)}%) and "
                    f"{c2['condition']} ({round(c2['probability'] * 100)}%) — retake needed to separate them"
                )
                reason = (
                    f"Top-2 diseases are too close in visual confidence: {c1['condition']} ({round(p1*100)}%) "
                    f"vs {c2['condition']} ({round(c2['probability']*100)}%)."
                )
            else:
                cond_str = "Uncertain - Cannot Reliably Identify"
                poss_str = "Cannot reliably identify a single disease from this photo"
                reason = f"Highest candidate confidence ({c1['condition']}: {round(p1*100)}%) is below the {round(conf_threshold*100)}% certainty threshold."

            result = {
                "raw_observations": raw_obs,
                "plant": plant_out,
                "health_status": "uncertain",
                "condition": cond_str,
                "possible_diagnosis": poss_str,
                "issue_categories": parsed.get("issue_categories") or [],
                "visible_evidence": parsed.get("visible_evidence") or [],
                "assumptions": parsed.get("assumptions") or [
                    "Visual signs are ambiguous between top candidates from a single angle."
                ],
                "differential": [c["condition"] for c in candidates[:3]],
                "image_quality": quality_info["image_quality"],
                "is_confused": bool(is_small_margin),
                "confidence": round(float(p1), 4),
                "confidence_caveat": "Model confidence is a rough indicator, not a guaranteed clinical probability; consult KVK/agronomist before spraying.",
                "top_candidates": candidates,
                "uncertainty_reason": reason,
                "recommended_capture": get_recapture_guidance(plant_out, top_ids, quality_info),
                "quality_metrics": quality_info,
            }
            return {
                "raw_text": vlm_res["raw_text"],
                "parsed": result,
                "valid_json": True,
                "vlm_valid_json": vlm_valid,
                "vlm_raw_first": vlm_raw_first,
                "vlm_parsed": parsed,
            }

        top_entry = MAHARASHTRA_CLASSES[c1["class_id"]]
        result = {
            "raw_observations": raw_obs or dict(top_entry.raw_observations),
            "plant": plant_out,
            "health_status": top_entry.health_status,
            "condition": top_entry.condition,
            "possible_diagnosis": parsed.get("possible_diagnosis") or top_entry.possible_diagnosis,
            "issue_categories": list(top_entry.issue_categories),
            "visible_evidence": parsed.get("visible_evidence") or list(top_entry.visible_evidence),
            "assumptions": parsed.get("assumptions") or list(top_entry.assumptions),
            "differential": [c["condition"] for c in candidates[1:3]] or list(top_entry.differential),
            "image_quality": quality_info["image_quality"],
            "is_confused": False,
            "confidence": round(float(p1), 4),
            "confidence_caveat": "Model confidence is a rough indicator, not a guaranteed probability; verify chemical dosages on product label or with local KVK.",
            "top_candidates": candidates,
            "uncertainty_reason": None,
            "recommended_capture": [],
            "quality_metrics": quality_info,
        }
        return {
            "raw_text": vlm_res["raw_text"],
            "parsed": result,
            "valid_json": True,
            "vlm_valid_json": vlm_valid,
            "vlm_raw_first": vlm_raw_first,
            "vlm_parsed": parsed,
        }

    if parsed:
        parsed.setdefault("image_quality", quality_info["image_quality"])
        parsed["quality_metrics"] = quality_info
        parsed.setdefault(
            "recommended_capture",
            [] if parsed.get("health_status") != "uncertain" else get_recapture_guidance(parsed.get("plant"), [], quality_info),
        )
    return {
        **vlm_res,
        "vlm_valid_json": vlm_valid,
        "vlm_raw_first": vlm_raw_first,
        "vlm_parsed": parsed,
    }


def predict_hybrid_batch(
    vlm_model: Any,
    vlm_processor: Any,
    classifier: Any | None,
    images_or_paths: list[Image.Image | str | Path],
    crop_hints: list[str | None] | None = None,
    conf_threshold: float = 0.70,
    margin_threshold: float = 0.20,
    max_new_tokens: int = 360,
) -> list[dict[str, Any]]:
    """Run Two-Stage Hybrid diagnosis over a batch (short-circuiting poor quality before VLM)."""
    if not images_or_paths:
        return []
    n = len(images_or_paths)
    hint_list = crop_hints if crop_hints is not None else [None] * n

    outputs: list[dict[str, Any] | None] = [None] * n
    vlm_indices: list[int] = []
    vlm_imgs: list[Image.Image] = []
    vlm_crops: list[str | None] = []
    vlm_cands: list[list[dict[str, Any]] | None] = []
    vlm_meta: list[tuple[dict[str, Any], str | None, dict[str, Any] | None]] = []

    for idx, (img_item, ch) in enumerate(zip(images_or_paths, hint_list)):
        img = prepare_image(img_item)
        quality_info = assess_image_quality(img)
        resolved_crop = resolve_crop_name(ch)
        cls_res = classifier.predict_candidates(img, crop_hint=resolved_crop, top_k=3) if classifier is not None else None
        if not quality_info["is_acceptable"]:
            outputs[idx] = _build_quality_rejected_result(quality_info, resolved_crop, cls_res)
            continue
        vlm_indices.append(idx)
        vlm_imgs.append(img)
        vlm_crops.append(resolved_crop)
        vlm_cands.append(cls_res["candidates"] if cls_res else None)
        vlm_meta.append((quality_info, resolved_crop, cls_res))

    if vlm_imgs:
        vlm_results = predict_diagnosis_batch(
            vlm_model,
            vlm_processor,
            vlm_imgs,
            crop_hints=vlm_crops,
            candidates_list=vlm_cands,
            max_new_tokens=max_new_tokens,
        )
        for idx, (q_info, r_crop, c_res), v_res in zip(vlm_indices, vlm_meta, vlm_results):
            outputs[idx] = _assemble_hybrid_result(
                q_info, r_crop, c_res, v_res, conf_threshold, margin_threshold
            )

    return [o for o in outputs if o is not None]


def predict_hybrid_diagnosis(
    vlm_model: Any,
    vlm_processor: Any,
    classifier: Any | None,
    image_or_path: Image.Image | str | Path,
    crop_hint: str | None = None,
    conf_threshold: float = 0.70,
    margin_threshold: float = 0.20,
    max_new_tokens: int = 360,
) -> dict[str, Any]:
    """Two-stage hybrid diagnosis: quality gate -> Stage 1 calibrated classifier -> Stage 2 Visual-First VLM."""
    return predict_hybrid_batch(
        vlm_model,
        vlm_processor,
        classifier,
        [image_or_path],
        crop_hints=[crop_hint],
        conf_threshold=conf_threshold,
        margin_threshold=margin_threshold,
        max_new_tokens=max_new_tokens,
    )[0]
