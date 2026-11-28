r"""Opt-in integration test exercising the real local ConvNeXt + Qwen3-VL checkpoints.

Run explicitly with:
    $env:GAIA_RUN_INTEGRATION = "1"
    $env:GAIA_HYBRID_SAMPLE_IMAGE = "/path/to/leaf.jpg"
    .\venv\Scripts\python.exe -m pytest tests/test_integration_hybrid.py -v
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from gaia.config import get_settings
from gaia.services.vision_diagnosis import VisionDiagnosisService

RUN_INTEGRATION = os.getenv("GAIA_RUN_INTEGRATION", "").strip().lower() in {"1", "true", "yes"}


@pytest.mark.integration
@pytest.mark.skipif(not RUN_INTEGRATION, reason="Set GAIA_RUN_INTEGRATION=1 to run local GPU/checkpoint test.")
def test_real_checkpoints_diagnose_sample_image() -> None:
    settings = get_settings()
    sample_env = os.getenv("GAIA_HYBRID_SAMPLE_IMAGE", "").strip()
    sample = Path(sample_env) if sample_env else (settings.repo_root / "samples" / "Cotton___Bacterial_Blight.jpg")
    if not sample.exists():
        pytest.skip(f"Supply local leaf image via GAIA_HYBRID_SAMPLE_IMAGE to run real hybrid test (missing: {sample}).")

    service = VisionDiagnosisService(settings=settings)
    execution = service.diagnose_image(sample.read_bytes(), crop_hint="kapus")

    rep = service.readiness()
    assert rep.ready is True
    assert rep.mode == "hybrid"
    assert rep.stage1.loaded is True and rep.stage2.loaded is True

    diag = execution.diagnosis
    assert diag.plant == "Cotton"
    assert diag.health_status == "unhealthy"
    assert diag.condition == "Bacterial Blight"
    assert diag.crop_hint_applied == "Cotton"
    assert diag.hybrid_mode == "hybrid"
    assert diag.terminal_hint == "completed"
    assert diag.raw_observations.leaf_shape
    assert len(diag.top_candidates) >= 1
    assert diag.timings.total_ms > 0
