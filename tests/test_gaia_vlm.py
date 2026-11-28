"""Unit tests for GAIA Visual-First schemas, quality gate, recapture tips, and crop resolution."""

import json
import sys
from pathlib import Path
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gaia_vlm.capture_guidance import assess_image_quality, get_recapture_guidance
from gaia_vlm.maharashtra_schema import (
    MAHARASHTRA_CLASSES,
    RAW_TO_CANONICAL,
    build_user_prompt,
    class_ids_for_crop,
    get_maharashtra_entry,
    list_crops,
    resolve_crop_name,
)
from gaia_vlm.modeling import extract_json_object
from gaia_vlm.plantvillage_schema import ISSUE_CATEGORIES, PLANTVILLAGE_CLASSES, get_entry


def _assert_valid_entries(mapping):
    for key, entry in mapping.items():
        assert entry.health_status in {"healthy", "unhealthy"}, key
        payload = json.loads(entry.to_json())
        assert payload["plant"], key
        assert payload["condition"], key
        assert payload["image_quality"] == "good", key
        if "raw_observations" in payload:
            keys_order = list(payload.keys())
            assert keys_order[0] == "raw_observations", (key, keys_order)
            ro = payload["raw_observations"]
            for subk in ("leaf_shape", "lesion_color", "lesion_texture_and_elevation", "pattern_location"):
                assert ro.get(subk), (key, subk)
        for cat in payload["issue_categories"]:
            assert cat in ISSUE_CATEGORIES, (key, cat)
        if entry.health_status == "healthy":
            assert payload["issue_categories"] == [], key
            assert "healthy" in payload["possible_diagnosis"].lower(), key
        else:
            assert len(payload["issue_categories"]) >= 1, key
            assert payload["possible_diagnosis"].lower().startswith("possible "), key


def test_all_38_classes_valid():
    assert len(PLANTVILLAGE_CLASSES) == 38
    _assert_valid_entries(PLANTVILLAGE_CLASSES)


def test_all_maharashtra_classes_valid():
    assert len(MAHARASHTRA_CLASSES) == 169
    crops = list_crops()
    assert len(crops) == 27
    for excluded in ("Apple___Apple_scab", "Blueberry___healthy", "Cherry_(including_sour)___healthy", "Peach___healthy", "Raspberry___healthy", "Strawberry___healthy"):
        assert RAW_TO_CANONICAL[("plantvillage", excluded)] is None
    _assert_valid_entries(MAHARASHTRA_CLASSES)
    for k, target in RAW_TO_CANONICAL.items():
        if target is not None:
            assert target in MAHARASHTRA_CLASSES, (k, target)


def test_crop_resolution_and_prompt():
    assert resolve_crop_name("kapus") == "Cotton"
    assert resolve_crop_name("oos") == "Sugarcane"
    assert resolve_crop_name("Auto-detect") is None
    assert len(class_ids_for_crop("Tomato")) == 10
    p = build_user_prompt(crop_hint="Mango", candidates=[{"condition": "Anthracnose", "probability": 0.82}])
    assert "Farmer-reported crop: Mango" in p
    assert "Anthracnose (82%)" in p


def test_quality_gate_and_recapture_guidance():
    flat = Image.new("RGB", (256, 256), (40, 40, 40))
    q_poor = assess_image_quality(flat)
    assert not q_poor["is_acceptable"]
    assert q_poor["image_quality"] == "poor"

    tips_mold = get_recapture_guidance("Tomato", ["Tomato___Leaf_Mold", "Tomato___Spider_Mites"])
    assert any("UNDERSIDE" in t for t in tips_mold)
    tips_stem = get_recapture_guidance("Sugarcane", ["Sugarcane___Red_Rot", "Sugarcane___Sett_Rot"])
    assert any("split stem" in t for t in tips_stem)


def test_get_entry_unknown_raises():
    try:
        get_entry("Unknown___Plant")
        assert False, "Expected KeyError"
    except KeyError:
        pass
    try:
        get_maharashtra_entry("Unknown___Crop")
        assert False, "Expected KeyError"
    except KeyError:
        pass


def test_extract_json_object_handles_fences_and_noise():
    raw = 'Here is the result:\n```json\n{"plant": "Tomato", "health_status": "unhealthy"}\n```'
    parsed = extract_json_object(raw)
    assert parsed == {"plant": "Tomato", "health_status": "unhealthy"}
    assert extract_json_object("not json at all") is None
