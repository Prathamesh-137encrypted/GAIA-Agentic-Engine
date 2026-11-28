"""Canonical Visual Diagnosis Service wrapping the existing ConvNeXt + Qwen3-VL hybrid model."""

from __future__ import annotations

import asyncio
import hashlib
import io
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from gaia.config import Settings, get_settings
from gaia_vlm.classifier import HybridDiseaseClassifier
from gaia_vlm.maharashtra_schema import resolve_crop_name
from gaia_vlm.modeling import (
    load_finetuned_model,
    predict_hybrid_diagnosis,
    resolve_adapter_dir,
)


class ImageValidationError(ValueError):
    """Raised when uploaded image bytes fail size, decoding, or dimension checks."""

    def __init__(self, message: str, *, code: str = "invalid_image", status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class RawObservationsSchema(BaseModel):
    leaf_shape: str = ""
    lesion_color: str = ""
    lesion_texture_and_elevation: str = ""
    pattern_location: str = ""


class TopCandidateSchema(BaseModel):
    class_id: str
    plant: str
    condition: str
    health_status: str
    probability: float
    score_type: Literal["model_score"] = "model_score"


class QualityMetricsSchema(BaseModel):
    image_quality: str = "unknown"
    is_acceptable: bool = True
    blur_score: float | None = None
    brightness: float | None = None
    contrast: float | None = None
    issues: list[str] = Field(default_factory=list)
    tips: list[str] = Field(default_factory=list)


class ModelReadiness(BaseModel):
    loaded: bool
    available: bool
    model_id: str
    device: str
    degraded: bool = False
    detail: str | None = None


class HybridReadinessReport(BaseModel):
    ready: bool
    mode: Literal["hybrid", "vlm_only_degraded", "unavailable"]
    degraded: bool
    stage1: ModelReadiness
    stage2: ModelReadiness


class VisualDiagnosisTimings(BaseModel):
    validate_ms: float = 0.0
    inference_ms: float = 0.0
    total_ms: float = 0.0


class CanonicalVisualDiagnosis(BaseModel):
    """Canonical hybrid visual diagnosis output preserving existing GAIA semantics."""

    raw_observations: RawObservationsSchema = Field(default_factory=RawObservationsSchema)
    plant: str = "Uncertain"
    health_status: Literal["healthy", "unhealthy", "uncertain"] = "uncertain"
    condition: str = "Uncertain"
    possible_diagnosis: str = ""
    issue_categories: list[str] = Field(default_factory=list)
    visible_evidence: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    differential: list[str] = Field(default_factory=list)
    image_quality: str = "unknown"
    is_confused: bool = False
    confidence: float | None = None
    score_type: Literal["model_score"] = "model_score"
    confidence_caveat: str = (
        "Model confidence is a rough indicator, not a guaranteed clinical probability; consult KVK/agronomist."
    )
    top_candidates: list[TopCandidateSchema] = Field(default_factory=list)
    uncertainty_reason: str | None = None
    recommended_capture: list[str] = Field(default_factory=list)
    quality_metrics: QualityMetricsSchema = Field(default_factory=QualityMetricsSchema)

    # Canonical metadata added cleanly around the preserved payload
    is_plant: bool = True
    terminal_hint: Literal["completed", "needs_retake", "not_plant"] = "completed"
    hybrid_mode: Literal["hybrid", "vlm_only_degraded"] = "hybrid"
    classifier_available: bool = True
    crop_hint_applied: str | None = None
    image_sha256: str | None = None
    image_width: int = 0
    image_height: int = 0
    timings: VisualDiagnosisTimings = Field(default_factory=VisualDiagnosisTimings)


class VisualDiagnosisExecution(BaseModel):
    """Internal wrapper pairing the public canonical diagnosis with protected raw output."""

    diagnosis: CanonicalVisualDiagnosis
    raw_text: str = ""
    vlm_valid_json: bool | None = None


_NON_PLANT_LABELS = {
    "not a plant",
    "non-plant",
    "non plant",
    "not plant",
    "no plant",
    "background",
    "inanimate object",
    "other object",
}


def _safe_device_name(obj: Any, fallback: str) -> str:
    dev = getattr(obj, "device", None)
    return str(dev) if dev is not None else fallback


class VisionDiagnosisService:
    """Single-lifecycle, concurrency-bounded wrapper over ``predict_hybrid_diagnosis``."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        vlm_model: Any | None = None,
        vlm_processor: Any | None = None,
        classifier: Any | None = None,
        predict_fn: Callable[..., dict[str, Any]] = predict_hybrid_diagnosis,
        classifier_factory: Callable[[Path, str], Any] | None = None,
        vlm_loader: Callable[[Path, str, bool], tuple[Any, Any]] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._vlm_model = vlm_model
        self._vlm_processor = vlm_processor
        self._classifier = classifier
        self._predict_fn = predict_fn
        self._classifier_factory = classifier_factory or (
            lambda path, device: HybridDiseaseClassifier(path, device=device)
        )
        self._vlm_loader = vlm_loader or (
            lambda adapter_dir, base_id, local_only: load_finetuned_model(
                adapter_dir=adapter_dir,
                model_id=base_id,
                local_files_only=local_only,
            )
        )
        self._load_lock = threading.Lock()
        self._inference_sem = threading.Semaphore(max(1, self.settings.gpu_concurrency))
        self._loaded = (self._vlm_model is not None and self._vlm_processor is not None)
        self._stage1_failed_reason: str | None = None
        self._stage2_failed_reason: str | None = None

    def _effective_adapter_dir(self) -> Path:
        if (self.settings.adapter_dir / "adapter_config.json").exists():
            return self.settings.adapter_dir
        if (self.settings.fallback_adapter_dir / "adapter_config.json").exists():
            return self.settings.fallback_adapter_dir
        return self.settings.adapter_dir

    def ensure_loaded(self) -> None:
        """Lazily load Stage 1 and Stage 2 weights once per worker safely under a lock."""
        if self._loaded:
            return
        with self._load_lock:
            if self._loaded:
                return
            if self._vlm_model is None or self._vlm_processor is None:
                adapter_path = self._effective_adapter_dir()
                try:
                    self._vlm_model, self._vlm_processor = self._vlm_loader(
                        adapter_path,
                        self.settings.base_model_id,
                        self.settings.local_files_only,
                    )
                    self._stage2_failed_reason = None
                except Exception as exc:
                    self._stage2_failed_reason = f"{type(exc).__name__}: {exc}"
                    raise

            if self._classifier is None:
                ckpt_path = self.settings.classifier_path
                if ckpt_path.exists():
                    try:
                        self._classifier = self._classifier_factory(
                            ckpt_path,
                            self.settings.classifier_device,
                        )
                        self._stage1_failed_reason = None
                    except Exception as exc:
                        self._classifier = None
                        self._stage1_failed_reason = f"Stage 1 classifier failed to load ({type(exc).__name__})."
                else:
                    self._stage1_failed_reason = (
                        "Stage 1 classifier checkpoint missing; running in degraded VLM-only mode."
                    )

            self._loaded = True

    def readiness(self) -> HybridReadinessReport:
        """Report Stage 1 and Stage 2 readiness separately without leaking local host paths."""
        ckpt_exists = self._classifier is not None or self.settings.classifier_path.exists()
        adapter_dir = self._effective_adapter_dir()
        adapter_exists = (
            self._vlm_model is not None
            or (adapter_dir / "adapter_config.json").exists()
        )
        default_dev = "cuda:0" if torch.cuda.is_available() else "cpu"

        stage1 = ModelReadiness(
            loaded=self._classifier is not None,
            available=ckpt_exists and self._stage1_failed_reason is None,
            model_id="convnext-tiny-maharashtra",
            device=_safe_device_name(self._classifier, default_dev if self._classifier else "unloaded"),
            degraded=not ckpt_exists or self._stage1_failed_reason is not None,
            detail=self._stage1_failed_reason,
        )
        stage2 = ModelReadiness(
            loaded=self._vlm_model is not None and self._vlm_processor is not None,
            available=adapter_exists and self._stage2_failed_reason is None,
            model_id=f"{self.settings.base_model_id}+{adapter_dir.name}",
            device=_safe_device_name(self._vlm_model, default_dev if self._vlm_model else "unloaded"),
            degraded=self._stage2_failed_reason is not None,
            detail=self._stage2_failed_reason,
        )

        if not stage2.available:
            mode: Literal["hybrid", "vlm_only_degraded", "unavailable"] = "unavailable"
            ready = False
            degraded = True
        elif stage1.degraded or (self._loaded and self._classifier is None):
            mode = "vlm_only_degraded"
            ready = True
            degraded = True
        else:
            mode = "hybrid"
            ready = True
            degraded = False

        return HybridReadinessReport(
            ready=ready,
            mode=mode,
            degraded=degraded,
            stage1=stage1,
            stage2=stage2,
        )

    def validate_image_input(
        self, image_or_bytes: Image.Image | bytes | bytearray | str | Path
    ) -> tuple[Image.Image, str, tuple[int, int]]:
        """Validate uploaded image bytes/PIL image against size, format, and pixel limits."""
        sha256_hex: str
        if isinstance(image_or_bytes, (bytes, bytearray)):
            raw = bytes(image_or_bytes)
            if not raw:
                raise ImageValidationError("Uploaded image file is empty.", code="empty_upload", status_code=400)
            if len(raw) > self.settings.max_image_bytes:
                raise ImageValidationError(
                    f"Image exceeds max upload size ({self.settings.max_image_bytes} bytes).",
                    code="file_too_large",
                    status_code=413,
                )
            sha256_hex = hashlib.sha256(raw).hexdigest()
            try:
                with Image.open(io.BytesIO(raw)) as probe:
                    probe.verify()
                img = Image.open(io.BytesIO(raw))
                img.load()
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                raise ImageValidationError(
                    f"Corrupt or unsupported image file: {exc}",
                    code="invalid_image",
                    status_code=400,
                ) from exc
        elif isinstance(image_or_bytes, (str, Path)):
            path = Path(image_or_bytes)
            if not path.exists() or not path.is_file():
                raise ImageValidationError("Image path does not exist.", code="invalid_image", status_code=400)
            raw = path.read_bytes()
            return self.validate_image_input(raw)
        elif isinstance(image_or_bytes, Image.Image):
            img = image_or_bytes.copy()
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="PNG")
            sha256_hex = hashlib.sha256(buf.getvalue()).hexdigest()
        else:
            raise ImageValidationError("Unsupported image input type.", code="invalid_image", status_code=400)

        img = ImageOps.exif_transpose(img).convert("RGB")
        width, height = img.size
        if width <= 0 or height <= 0:
            raise ImageValidationError("Image has zero width or height.", code="invalid_image", status_code=400)
        if width > self.settings.max_image_side or height > self.settings.max_image_side or (width * height) > self.settings.max_image_pixels:
            raise ImageValidationError(
                f"Image dimensions ({width}x{height}) exceed safety limits.",
                code="image_too_large",
                status_code=400,
            )
        return img, sha256_hex, (width, height)

    def _to_canonical(
        self,
        raw_result: dict[str, Any],
        *,
        resolved_crop: str | None,
        classifier_used: bool,
        image_sha256: str,
        image_size: tuple[int, int],
        timings: VisualDiagnosisTimings,
    ) -> VisualDiagnosisExecution:
        parsed = dict(raw_result.get("parsed") or {})
        raw_obs_dict = parsed.get("raw_observations")
        raw_obs = RawObservationsSchema(
            **(raw_obs_dict if isinstance(raw_obs_dict, dict) else {})
        )
        qm_dict = parsed.get("quality_metrics")
        quality_metrics = QualityMetricsSchema(
            **(qm_dict if isinstance(qm_dict, dict) else {})
        )

        # Preserve classifier candidates verbatim without fabrication or averaging
        raw_cands = parsed.get("top_candidates") or []
        top_candidates = [
            TopCandidateSchema(
                class_id=str(c.get("class_id", "")),
                plant=str(c.get("plant", "")),
                condition=str(c.get("condition", "")),
                health_status=str(c.get("health_status", "uncertain")),
                probability=float(c.get("probability", 0.0)),
                score_type="model_score",
            )
            for c in raw_cands
            if isinstance(c, dict)
        ]

        plant = str(parsed.get("plant") or "Uncertain")
        health_raw = str(parsed.get("health_status") or "uncertain").strip().lower()
        health_status: Literal["healthy", "unhealthy", "uncertain"] = (
            health_raw if health_raw in {"healthy", "unhealthy", "uncertain"} else "uncertain"
        )
        condition = str(parsed.get("condition") or "Uncertain")
        recommended_capture = [str(x) for x in (parsed.get("recommended_capture") or [])]

        # Honest non-plant check if predictor signals non-plant object
        is_plant = parsed.get("is_plant")
        if is_plant is None:
            is_plant = plant.strip().lower() not in _NON_PLANT_LABELS
        is_plant = bool(is_plant)

        is_retake = (not quality_metrics.is_acceptable) or (
            condition == "Uncertain - Poor Image Quality"
        )
        if not is_plant:
            terminal_hint: Literal["completed", "needs_retake", "not_plant"] = "not_plant"
            health_status = "uncertain"
        elif is_retake:
            terminal_hint = "needs_retake"
            health_status = "uncertain"
        else:
            terminal_hint = "completed"

        hybrid_mode: Literal["hybrid", "vlm_only_degraded"] = (
            "hybrid" if classifier_used else "vlm_only_degraded"
        )
        caveat = str(
            parsed.get("confidence_caveat")
            or "Model confidence is a rough indicator, not a guaranteed clinical probability; consult KVK/agronomist."
        )
        if not classifier_used:
            caveat = (
                "Degraded VLM-only mode: Stage 1 classifier checkpoint was unavailable, so calibrated candidate screening did not run. "
                + caveat
            )

        diagnosis = CanonicalVisualDiagnosis(
            raw_observations=raw_obs,
            plant=plant,
            health_status=health_status,
            condition=condition,
            possible_diagnosis=str(parsed.get("possible_diagnosis") or ""),
            issue_categories=[str(x) for x in (parsed.get("issue_categories") or [])],
            visible_evidence=[str(x) for x in (parsed.get("visible_evidence") or [])],
            assumptions=[str(x) for x in (parsed.get("assumptions") or [])],
            differential=[str(x) for x in (parsed.get("differential") or [])],
            image_quality=str(parsed.get("image_quality") or quality_metrics.image_quality or "unknown"),
            is_confused=bool(parsed.get("is_confused", False)),
            confidence=float(parsed["confidence"]) if parsed.get("confidence") is not None else None,
            score_type="model_score",
            confidence_caveat=caveat,
            top_candidates=top_candidates,
            uncertainty_reason=parsed.get("uncertainty_reason"),
            recommended_capture=recommended_capture,
            quality_metrics=quality_metrics,
            is_plant=is_plant,
            terminal_hint=terminal_hint,
            hybrid_mode=hybrid_mode,
            classifier_available=classifier_used,
            crop_hint_applied=resolved_crop,
            image_sha256=image_sha256,
            image_width=image_size[0],
            image_height=image_size[1],
            timings=timings,
        )
        return VisualDiagnosisExecution(
            diagnosis=diagnosis,
            raw_text=str(raw_result.get("raw_text") or ""),
            vlm_valid_json=raw_result.get("vlm_valid_json"),
        )

    def diagnose_image(
        self,
        image_or_bytes: Image.Image | bytes | bytearray | str | Path,
        *,
        crop_hint: str | None = None,
        conf_threshold: float | None = None,
        margin_threshold: float | None = None,
        max_new_tokens: int | None = None,
    ) -> VisualDiagnosisExecution:
        """Validate upload, run serialized hybrid inference, and return canonical result."""
        t_total = time.perf_counter()
        t_val0 = time.perf_counter()
        img, sha256_hex, size = self.validate_image_input(image_or_bytes)
        validate_ms = (time.perf_counter() - t_val0) * 1000.0

        self.ensure_loaded()
        resolved_crop = resolve_crop_name(crop_hint)
        eff_conf = self.settings.conf_threshold if conf_threshold is None else conf_threshold
        eff_margin = self.settings.margin_threshold if margin_threshold is None else margin_threshold
        eff_tokens = self.settings.max_new_tokens if max_new_tokens is None else max_new_tokens

        t_inf0 = time.perf_counter()
        with self._inference_sem:
            raw_res = self._predict_fn(
                self._vlm_model,
                self._vlm_processor,
                self._classifier,
                img,
                crop_hint=resolved_crop,
                conf_threshold=eff_conf,
                margin_threshold=eff_margin,
                max_new_tokens=eff_tokens,
            )
        inference_ms = (time.perf_counter() - t_inf0) * 1000.0
        total_ms = (time.perf_counter() - t_total) * 1000.0

        return self._to_canonical(
            raw_res,
            resolved_crop=resolved_crop,
            classifier_used=self._classifier is not None,
            image_sha256=sha256_hex,
            image_size=size,
            timings=VisualDiagnosisTimings(
                validate_ms=round(validate_ms, 2),
                inference_ms=round(inference_ms, 2),
                total_ms=round(total_ms, 2),
            ),
        )

    async def diagnose_image_async(
        self,
        image_or_bytes: Image.Image | bytes | bytearray | str | Path,
        *,
        crop_hint: str | None = None,
        conf_threshold: float | None = None,
        margin_threshold: float | None = None,
        max_new_tokens: int | None = None,
    ) -> VisualDiagnosisExecution:
        """Run hybrid diagnosis off the asyncio event loop."""
        return await asyncio.to_thread(
            self.diagnose_image,
            image_or_bytes,
            crop_hint=crop_hint,
            conf_threshold=conf_threshold,
            margin_threshold=margin_threshold,
            max_new_tokens=max_new_tokens,
        )
