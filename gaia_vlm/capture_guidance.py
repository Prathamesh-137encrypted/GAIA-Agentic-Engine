"""Image quality gate, confusion-pair disambiguation, and photo recapture guidance."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image


def assess_image_quality(img: Image.Image) -> dict[str, Any]:
    """Check sharpness (Laplacian variance) and exposure without external cv2 dependency."""
    gray_img = img.convert("L")
    if max(gray_img.size) > 384:
        gray_img = gray_img.copy()
        gray_img.thumbnail((384, 384), Image.Resampling.BILINEAR)
    arr = np.asarray(gray_img, dtype=np.float32)

    # Discrete 4-neighbor Laplacian
    lap = (
        arr[:-2, 1:-1]
        + arr[2:, 1:-1]
        + arr[1:-1, :-2]
        + arr[1:-1, 2:]
        - 4.0 * arr[1:-1, 1:-1]
    )
    blur_score = float(np.var(lap))
    mean_brightness = float(np.mean(arr))
    contrast_std = float(np.std(arr))

    issues: list[str] = []
    tips: list[str] = []

    # PlantVillage/field photos have typical blur_score ~80-3000; <22 is severely blurred.
    if blur_score < 22.0:
        issues.append("blurry or out of focus")
        tips.append(
            "Hold the camera steady 15–25 cm away from a single leaf, tap to focus on the spots, and avoid motion blur."
        )
    if mean_brightness < 35.0:
        issues.append("too dark / underexposed")
        tips.append(
            "Take the photo in brighter indirect daylight without heavy shadow blocking the leaf."
        )
    elif mean_brightness > 235.0:
        issues.append("overexposed / washed out")
        tips.append(
            "Avoid harsh direct midday glare; shade the leaf slightly so spot colors and margins remain clear."
        )
    if contrast_std < 12.0:
        issues.append("very low contrast / blank frame")
        tips.append(
            "Center one symptomatic leaf against a plain contrasting background so lesions are clearly visible."
        )

    quality = "poor" if issues else ("moderate" if blur_score < 55.0 else "good")
    return {
        "image_quality": quality,
        "is_acceptable": len(issues) == 0,
        "blur_score": round(blur_score, 1),
        "brightness": round(mean_brightness, 1),
        "contrast": round(contrast_std, 1),
        "issues": issues,
        "tips": tips,
    }


_UNDERSIDE_TOKENS = (
    "leaf_mold",
    "spider_mites",
    "mite",
    "downy_mildew",
    "powdery_mildew",
    "red_rust",
    "rust",
    "mealybug",
    "aphids",
    "sooty_mould",
    "leafhopper",
    "gall_midge",
)

_STEM_COLLAR_TOKENS = (
    "red_rot",
    "sett_rot",
    "smut",
    "pokkah_boeng",
    "fusarium_wilt",
    "verticillium_wilt",
    "bacterial_wilt",
    "xanthomonas_wilt",
    "leaf_wilt",
    "wilt",
    "styler_end_rot",
    "die_back",
)

_SHOOT_CROWN_TOKENS = (
    "leaf_curl",
    "yellow_leaf_curl",
    "mosaic",
    "ring_spot",
    "sterility_mosaic",
    "rosette",
    "tungro",
    "grassy_shoot",
    "yellow_leaf",
    "banded_chlorosis",
    "mottle",
    "viral",
)

_MACRO_LESION_TOKENS = (
    "early_blight",
    "late_blight",
    "septoria",
    "bacterial_spot",
    "bacterial_blight",
    "anthracnose",
    "gall_midge",
    "black_spot",
    "canker",
    "blast",
    "brown_spot",
    "alternaria",
    "cercospora",
    "target_spot",
    "purple_blotch",
    "stemphylium",
    "scab",
)

_CANOPY_NUTRIENT_TOKENS = (
    "leaf_reddening",
    "nutrition_deficiency",
    "herbicide_injury",
    "dry_leaf",
    "dried",
    "sunburn",
)


def get_recapture_guidance(
    plant: str | None,
    candidate_ids: list[str],
    quality_info: dict[str, Any] | None = None,
) -> list[str]:
    """Return concrete photo-angle and plant-part capture instructions."""
    tips: list[str] = []
    if quality_info and quality_info.get("tips"):
        tips.extend(quality_info["tips"])

    joined = " ".join(c.lower() for c in candidate_ids)

    if any(tok in joined for tok in _UNDERSIDE_TOKENS):
        tips.append(
            "Take a clear photo of the UNDERSIDE (backside) of the leaf to show mold, rust pustules, webbing, or sucking pests."
        )
    if any(tok in joined for tok in _MACRO_LESION_TOKENS):
        tips.append(
            "Take a sharp close-up (10–15 cm away) of 1–2 individual lesions at a slight 30° side angle to distinguish flat/concentric rings from raised warts or corky scabs."
        )
    if any(tok in joined for tok in _STEM_COLLAR_TOKENS):
        tips.append(
            "Also photograph the leaf sheath, midrib, or lower stem/collar (and a split stem if wilting/rotting) to check for internal reddening or vascular browning."
        )
    if any(tok in joined for tok in _SHOOT_CROWN_TOKENS):
        tips.append(
            "Capture the top growing shoot and youngest emerging leaves from a 45° angle in even daylight to show curling, vein clearing, or mosaic mottling."
        )
    if any(tok in joined for tok in _CANOPY_NUTRIENT_TOKENS):
        tips.append(
            "Include a wider shot showing both older lower leaves and younger upper leaves to distinguish nutrient/heat stress from spreading infection."
        )

    if not tips:
        crop_label = plant or "crop"
        tips.append(
            f"Retake two sharp photos of the {crop_label} plant in bright diffuse daylight: one straight-on upper leaf close-up and one of the leaf underside."
        )
    # Deduplicate while preserving order
    return list(dict.fromkeys(tips))
