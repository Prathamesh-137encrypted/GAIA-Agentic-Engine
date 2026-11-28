"""Unit tests for GAIA Agent B VisionDiagnosisService wrapper (no GPU/checkpoints required)."""

from __future__ import annotations

import asyncio
import io
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from gaia.config import Settings
from gaia.services.vision_diagnosis import (
    ImageValidationError,
    VisionDiagnosisService,
)


def _make_png_bytes(size: tuple[int, int] = (128, 128), color: tuple[int, int, int] = (40, 120, 45)) -> bytes:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _sample_hybrid_payload(
    *,
    plant: str = "Sugarcane",
    health_status: str = "unhealthy",
    condition: str = "Red Rot",
    confidence: float = 0.91,
    is_confused: bool = False,
    is_acceptable: bool = True,
    recommended_capture: list[str] | None = None,
    uncertainty_reason: str | None = None,
    include_candidates: bool = True,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cands = (
        [
            {
                "class_id": "Sugarcane___Red_Rot",
                "plant": "Sugarcane",
                "condition": "Red Rot",
                "health_status": "unhealthy",
                "probability": confidence,
            },
            {
                "class_id": "Sugarcane___Brown_Spot",
                "plant": "Sugarcane",
                "condition": "Brown Spot",
                "health_status": "unhealthy",
                "probability": round(max(0.0, 1.0 - confidence), 4),
            },
        ]
        if include_candidates
        else []
    )
    parsed: dict[str, Any] = {
        "raw_observations": {
            "leaf_shape": "long narrow strap-like monocot blade with prominent central midrib",
            "lesion_color": "reddish-purple to dark brown",
            "lesion_texture_and_elevation": "flat to sunken dry necrotic lesions",
            "pattern_location": "strictly along veins, midrib, or interveinal bands",
        },
        "plant": plant,
        "health_status": health_status,
        "condition": condition,
        "possible_diagnosis": "Possible Sugarcane red rot" if health_status != "healthy" else "Healthy leaf",
        "issue_categories": ["disease", "fungal"] if health_status == "unhealthy" else [],
        "visible_evidence": ["Reddish necrotic lesions along midrib"],
        "assumptions": ["Midrib reddening suggests Colletotrichum red rot."],
        "differential": ["Brown Spot"] if health_status != "healthy" else [],
        "image_quality": "good" if is_acceptable else "poor",
        "is_confused": is_confused,
        "confidence": confidence if include_candidates else None,
        "confidence_caveat": "Model confidence is a rough indicator, not a guaranteed clinical probability.",
        "top_candidates": cands,
        "uncertainty_reason": uncertainty_reason,
        "recommended_capture": recommended_capture or [],
        "quality_metrics": {
            "image_quality": "good" if is_acceptable else "poor",
            "is_acceptable": is_acceptable,
            "blur_score": 210.0 if is_acceptable else 9.0,
            "brightness": 128.0,
            "contrast": 42.0,
            "issues": [] if is_acceptable else ["blurry or out of focus"],
            "tips": [] if is_acceptable else ["Hold camera steady 15–25 cm away."],
        },
    }
    if extra:
        parsed.update(extra)
    return {
        "raw_text": '{"raw_observations": {...}}',
        "parsed": parsed,
        "valid_json": True,
        "vlm_valid_json": True if is_acceptable else None,
    }


def test_forwards_to_predict_hybrid_diagnosis_and_resolves_crop_hint(tmp_path: Path) -> None:
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"stub")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")

    captured_calls: list[dict[str, Any]] = []

    def fake_predict(vlm_model, vlm_processor, classifier, img, **kwargs):
        captured_calls.append(
            {
                "vlm_model": vlm_model,
                "vlm_processor": vlm_processor,
                "classifier": classifier,
                "img_size": img.size,
                **kwargs,
            }
        )
        return _sample_hybrid_payload()

    settings = Settings(
        classifier_path=ckpt,
        adapter_dir=adapter,
        fallback_adapter_dir=adapter,
        conf_threshold=0.70,
        margin_threshold=0.20,
    )
    service = VisionDiagnosisService(
        settings=settings,
        predict_fn=fake_predict,
        classifier_factory=lambda p, d: type("StubClf", (), {"device": "cpu"})(),
        vlm_loader=lambda ad, bid, loc: (type("StubVLM", (), {"device": "cpu"})(), object()),
    )

    execution = service.diagnose_image(_make_png_bytes((200, 150)), crop_hint="oos")

    assert len(captured_calls) == 1
    call = captured_calls[0]
    assert call["crop_hint"] == "Sugarcane"
    assert call["conf_threshold"] == 0.70
    assert call["margin_threshold"] == 0.20
    assert call["max_new_tokens"] == 360

    diag = execution.diagnosis
    assert diag.plant == "Sugarcane"
    assert diag.condition == "Red Rot"
    assert diag.health_status == "unhealthy"
    assert diag.crop_hint_applied == "Sugarcane"
    assert diag.hybrid_mode == "hybrid"
    assert diag.classifier_available is True
    assert diag.terminal_hint == "completed"
    assert diag.score_type == "model_score"
    assert len(diag.top_candidates) == 2
    assert diag.top_candidates[0].score_type == "model_score"
    assert diag.raw_observations.leaf_shape.startswith("long narrow")
    assert diag.visible_evidence == ["Reddish necrotic lesions along midrib"]
    assert diag.assumptions == ["Midrib reddening suggests Colletotrichum red rot."]
    assert diag.differential == ["Brown Spot"]
    assert diag.image_width == 200 and diag.image_height == 150
    assert len(diag.image_sha256 or "") == 64
    assert execution.raw_text == '{"raw_observations": {...}}'


def test_poor_quality_returns_needs_retake_and_guidance(tmp_path: Path) -> None:
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"stub")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")

    def fake_predict(*args, **kwargs):
        return _sample_hybrid_payload(
            plant="Cotton",
            health_status="uncertain",
            condition="Uncertain - Poor Image Quality",
            is_acceptable=False,
            uncertainty_reason="Image quality failed pre-check (blurry or out of focus).",
            recommended_capture=["Hold camera steady 15–25 cm away."],
        )

    settings = Settings(classifier_path=ckpt, adapter_dir=adapter, fallback_adapter_dir=adapter)
    service = VisionDiagnosisService(
        settings=settings,
        predict_fn=fake_predict,
        classifier_factory=lambda p, d: object(),
        vlm_loader=lambda ad, bid, loc: (object(), object()),
    )

    diag = service.diagnose_image(_make_png_bytes(), crop_hint="kapus").diagnosis
    assert diag.terminal_hint == "needs_retake"
    assert diag.health_status == "uncertain"
    assert diag.quality_metrics.is_acceptable is False
    assert diag.recommended_capture == ["Hold camera steady 15–25 cm away."]


def test_non_plant_detection_sets_not_plant_terminal_hint(tmp_path: Path) -> None:
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"stub")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")

    def fake_predict(*args, **kwargs):
        return _sample_hybrid_payload(
            plant="Not a plant",
            health_status="unhealthy",
            condition="Non-plant object",
            extra={"is_plant": False},
        )

    settings = Settings(classifier_path=ckpt, adapter_dir=adapter, fallback_adapter_dir=adapter)
    service = VisionDiagnosisService(
        settings=settings,
        predict_fn=fake_predict,
        classifier_factory=lambda p, d: object(),
        vlm_loader=lambda ad, bid, loc: (object(), object()),
    )

    diag = service.diagnose_image(_make_png_bytes()).diagnosis
    assert diag.is_plant is False
    assert diag.terminal_hint == "not_plant"
    assert diag.health_status == "uncertain"


def test_missing_classifier_reports_degraded_vlm_only_honestly(tmp_path: Path) -> None:
    missing_ckpt = tmp_path / "missing_model.pt"
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")

    seen_classifiers: list[Any] = []

    def fake_predict(vlm_model, vlm_processor, classifier, img, **kwargs):
        seen_classifiers.append(classifier)
        return _sample_hybrid_payload(include_candidates=False)

    settings = Settings(classifier_path=missing_ckpt, adapter_dir=adapter, fallback_adapter_dir=adapter)
    service = VisionDiagnosisService(
        settings=settings,
        predict_fn=fake_predict,
        vlm_loader=lambda ad, bid, loc: (type("StubVLM", (), {"device": "cpu"})(), object()),
    )

    pre = service.readiness()
    assert pre.ready is True
    assert pre.mode == "vlm_only_degraded"
    assert pre.degraded is True
    assert pre.stage1.degraded is True
    assert pre.stage1.loaded is False

    diag = service.diagnose_image(_make_png_bytes()).diagnosis
    post = service.readiness()
    assert seen_classifiers == [None]
    assert diag.hybrid_mode == "vlm_only_degraded"
    assert diag.classifier_available is False
    assert diag.top_candidates == []
    assert "Degraded VLM-only mode" in diag.confidence_caveat
    assert post.mode == "vlm_only_degraded"
    assert post.stage2.loaded is True
    assert post.stage1.loaded is False


def test_single_load_and_gpu_concurrency_lock(tmp_path: Path) -> None:
    ckpt = tmp_path / "model.pt"
    ckpt.write_bytes(b"stub")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")

    load_counts = {"vlm": 0, "clf": 0}
    active = 0
    max_active = 0
    counter_lock = threading.Lock()

    def vlm_loader(ad, bid, loc):
        load_counts["vlm"] += 1
        return type("StubVLM", (), {"device": "cpu"})(), object()

    def clf_loader(p, d):
        load_counts["clf"] += 1
        return type("StubClf", (), {"device": "cpu"})()

    def slow_predict(*args, **kwargs):
        nonlocal active, max_active
        with counter_lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        with counter_lock:
            active -= 1
        return _sample_hybrid_payload()

    settings = Settings(
        classifier_path=ckpt,
        adapter_dir=adapter,
        fallback_adapter_dir=adapter,
        gpu_concurrency=1,
    )
    service = VisionDiagnosisService(
        settings=settings,
        predict_fn=slow_predict,
        classifier_factory=clf_loader,
        vlm_loader=vlm_loader,
    )

    raw = _make_png_bytes()

    async def _run_concurrent():
        return await asyncio.gather(
            service.diagnose_image_async(raw),
            service.diagnose_image_async(raw),
            service.diagnose_image_async(raw),
        )

    results = asyncio.run(_run_concurrent())
    assert len(results) == 3
    assert load_counts == {"vlm": 1, "clf": 1}
    assert max_active == 1


def test_readiness_hides_full_filesystem_paths(tmp_path: Path) -> None:
    secret_sub = tmp_path / "private_developer_path" / "secret_user"
    secret_sub.mkdir(parents=True)
    missing_adapter = secret_sub / "qwen_adapter"
    missing_ckpt = secret_sub / "convnext.pt"

    settings = Settings(
        classifier_path=missing_ckpt,
        adapter_dir=missing_adapter,
        fallback_adapter_dir=missing_adapter,
    )
    service = VisionDiagnosisService(settings=settings)
    rep = service.readiness()
    serialized = rep.model_dump_json()
    assert rep.ready is False
    assert rep.mode == "unavailable"
    assert "private_developer_path" not in serialized
    assert str(tmp_path) not in serialized


def test_image_validation_errors(tmp_path: Path) -> None:
    settings = Settings(max_image_bytes=200, max_image_side=64, max_image_pixels=4096)
    service = VisionDiagnosisService(settings=settings)

    with pytest.raises(ImageValidationError) as empty_err:
        service.validate_image_input(b"")
    assert empty_err.value.code == "empty_upload"

    with pytest.raises(ImageValidationError) as corrupt_err:
        service.validate_image_input(b"not-an-image")
    assert corrupt_err.value.code == "invalid_image"

    with pytest.raises(ImageValidationError) as big_bytes:
        service.validate_image_input(b"x" * 250)
    assert big_bytes.value.code == "file_too_large"
    assert big_bytes.value.status_code == 413

    big_png = _make_png_bytes((120, 120))
    big_settings = Settings(max_image_bytes=1_000_000, max_image_side=64, max_image_pixels=4096)
    with pytest.raises(ImageValidationError) as big_dims:
        VisionDiagnosisService(settings=big_settings).validate_image_input(big_png)
    assert big_dims.value.code == "image_too_large"
