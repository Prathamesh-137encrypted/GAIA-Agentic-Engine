"""GAIA Pipeline B strict JSON schema and PlantVillage 38-class metadata.

Maps every PlantVillage class label to a structured GAIA Pipeline B diagnosis
payload (Section VII of the GAIA paper): plant identity, health status,
diagnosis phrased as a possibility, issue categories, visible evidence,
assumptions, differential, and image quality.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


ISSUE_CATEGORIES = (
    "disease",
    "nutrient deficiency",
    "pest damage",
    "fungal",
    "bacterial",
    "viral",
    "environmental stress",
    "physical damage",
    "abnormal colouring",
)

SYSTEM_PROMPT = (
    "You are GAIA Pipeline B, an agricultural vision-language diagnostic assistant. "
    "Analyze the provided plant leaf photograph and return ONLY one valid JSON object "
    "with keys: plant, health_status, condition, possible_diagnosis, issue_categories, "
    "visible_evidence, assumptions, differential, image_quality. "
    "Use 'healthy', 'unhealthy', or 'uncertain' for health_status. "
    "Phrase unhealthy diagnoses as a possibility."
)

USER_PROMPT = (
    "Diagnose this plant leaf image for GAIA Pipeline B. "
    "Identify the plant species, health status, condition/disease, issue categories, "
    "visible evidence, assumptions, and differential diagnosis as strict JSON."
)


@dataclass(frozen=True)
class PlantVillageEntry:
    label_name: str
    plant: str
    condition: str
    health_status: str
    possible_diagnosis: str
    issue_categories: tuple[str, ...]
    visible_evidence: tuple[str, ...]
    assumptions: tuple[str, ...]
    differential: tuple[str, ...]

    def to_gaia_dict(self) -> dict[str, Any]:
        return {
            "plant": self.plant,
            "health_status": self.health_status,
            "condition": self.condition,
            "possible_diagnosis": self.possible_diagnosis,
            "issue_categories": list(self.issue_categories),
            "visible_evidence": list(self.visible_evidence),
            "assumptions": list(self.assumptions),
            "differential": list(self.differential),
            "image_quality": "good",
        }

    def to_json(self) -> str:
        return json.dumps(self.to_gaia_dict(), ensure_ascii=False)


# Exact 38 class names from BrandonFors/Plant-Diseases-PlantVillage-Dataset
PLANTVILLAGE_CLASSES: dict[str, PlantVillageEntry] = {
    "Apple___Apple_scab": PlantVillageEntry(
        label_name="Apple___Apple_scab",
        plant="Apple",
        condition="Apple scab",
        health_status="unhealthy",
        possible_diagnosis="Possible Apple scab (Venturia inaequalis)",
        issue_categories=("disease", "fungal"),
        visible_evidence=(
            "Olive-green to dark brown velvety or scabby lesions on the leaf surface",
            "Irregular or circular spots coalescing along veins or lamina",
        ),
        assumptions=("Lesions are indicative of fungal infection rather than mechanical injury.",),
        differential=("Apple black rot", "Alternaria leaf blotch"),
    ),
    "Apple___Black_rot": PlantVillageEntry(
        label_name="Apple___Black_rot",
        plant="Apple",
        condition="Black rot",
        health_status="unhealthy",
        possible_diagnosis="Possible Apple black rot (Botryosphaeria obtusa)",
        issue_categories=("disease", "fungal"),
        visible_evidence=(
            "Circular frogeye-like brown lesions with darker margins",
            "Necrotic spots surrounded by chlorotic or purplish rings",
        ),
        assumptions=("Fungal foliar infection is inferred from frogeye lesion morphology.",),
        differential=("Apple scab", "Cedar apple rust"),
    ),
    "Apple___Cedar_apple_rust": PlantVillageEntry(
        label_name="Apple___Cedar_apple_rust",
        plant="Apple",
        condition="Cedar apple rust",
        health_status="unhealthy",
        possible_diagnosis="Possible Cedar apple rust (Gymnosporangium juniperi-virginianae)",
        issue_categories=("disease", "fungal", "abnormal colouring"),
        visible_evidence=(
            "Bright yellow-orange spots on the upper leaf surface",
            "Distinct rust-colored lesions with darker centers",
        ),
        assumptions=("Orange pustular spots suggest rust fungus infection.",),
        differential=("Apple black rot", "Nutrient chlorosis"),
    ),
    "Apple___healthy": PlantVillageEntry(
        label_name="Apple___healthy",
        plant="Apple",
        condition="Healthy",
        health_status="healthy",
        possible_diagnosis="Healthy Apple leaf with no visible disease symptoms",
        issue_categories=(),
        visible_evidence=("Uniform green leaf lamina without necrotic spots, rust, or curling",),
        assumptions=(),
        differential=(),
    ),
    "Blueberry___healthy": PlantVillageEntry(
        label_name="Blueberry___healthy",
        plant="Blueberry",
        condition="Healthy",
        health_status="healthy",
        possible_diagnosis="Healthy Blueberry leaf with no visible disease symptoms",
        issue_categories=(),
        visible_evidence=("Intact green foliage free of blight, spots, or discoloration",),
        assumptions=(),
        differential=(),
    ),
    "Cherry_(including_sour)___Powdery_mildew": PlantVillageEntry(
        label_name="Cherry_(including_sour)___Powdery_mildew",
        plant="Cherry",
        condition="Powdery mildew",
        health_status="unhealthy",
        possible_diagnosis="Possible Cherry powdery mildew (Podosphaera clandestina)",
        issue_categories=("disease", "fungal"),
        visible_evidence=(
            "White to grayish powdery fungal growth across the leaf blade",
            "Slight leaf curling or puckering near affected patches",
        ),
        assumptions=("Superficial white mycelium indicates powdery mildew.",),
        differential=("Leaf spot", "Spray residue"),
    ),
    "Cherry_(including_sour)___healthy": PlantVillageEntry(
        label_name="Cherry_(including_sour)___healthy",
        plant="Cherry",
        condition="Healthy",
        health_status="healthy",
        possible_diagnosis="Healthy Cherry leaf with no visible disease symptoms",
        issue_categories=(),
        visible_evidence=("Clean green serrated leaf surface without mildew or lesions",),
        assumptions=(),
        differential=(),
    ),
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": PlantVillageEntry(
        label_name="Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
        plant="Corn (Maize)",
        condition="Gray leaf spot (Cercospora leaf spot)",
        health_status="unhealthy",
        possible_diagnosis="Possible Gray leaf spot / Cercospora leaf spot (Cercospora zeae-maydis)",
        issue_categories=("disease", "fungal"),
        visible_evidence=(
            "Rectangular tan to gray lesions bounded by parallel leaf veins",
            "Elongated necrotic streaks along the maize leaf",
        ),
        assumptions=("Vein-delimited rectangular lesions suggest Cercospora infection.",),
        differential=("Northern corn leaf blight", "Southern corn leaf blight"),
    ),
    "Corn_(maize)___Common_rust_": PlantVillageEntry(
        label_name="Corn_(maize)___Common_rust_",
        plant="Corn (Maize)",
        condition="Common rust",
        health_status="unhealthy",
        possible_diagnosis="Possible Corn common rust (Puccinia sorghi)",
        issue_categories=("disease", "fungal"),
        visible_evidence=(
            "Small elongated cinnamon-brown pustules scattered across the leaf",
            "Raised uredinial blisters rupturing the leaf epidermis",
        ),
        assumptions=("Reddish-brown pustules are consistent with Puccinia rust infection.",),
        differential=("Southern rust", "Gray leaf spot"),
    ),
    "Corn_(maize)___Northern_Leaf_Blight": PlantVillageEntry(
        label_name="Corn_(maize)___Northern_Leaf_Blight",
        plant="Corn (Maize)",
        condition="Northern Leaf Blight",
        health_status="unhealthy",
        possible_diagnosis="Possible Northern corn leaf blight (Exserohilum turcicum)",
        issue_categories=("disease", "fungal"),
        visible_evidence=(
            "Long elliptical cigar-shaped grayish-green to tan lesions",
            "Large necrotic areas extending across leaf veins",
        ),
        assumptions=("Cigar-shaped necrotic lesions indicate Northern leaf blight.",),
        differential=("Gray leaf spot", "Goss's wilt"),
    ),
    "Corn_(maize)___healthy": PlantVillageEntry(
        label_name="Corn_(maize)___healthy",
        plant="Corn (Maize)",
        condition="Healthy",
        health_status="healthy",
        possible_diagnosis="Healthy Corn (Maize) leaf with no visible disease symptoms",
        issue_categories=(),
        visible_evidence=("Uniformly green maize blade without rust pustules or necrotic streaks",),
        assumptions=(),
        differential=(),
    ),
    "Grape___Black_rot": PlantVillageEntry(
        label_name="Grape___Black_rot",
        plant="Grape",
        condition="Black rot",
        health_status="unhealthy",
        possible_diagnosis="Possible Grape black rot (Guignardia bidwellii)",
        issue_categories=("disease", "fungal"),
        visible_evidence=(
            "Reddish-brown circular lesions with dark brown borders",
            "Small black pycnidia specks visible inside necrotic spots",
        ),
        assumptions=("Fungal black rot is inferred from bordered necrotic lesions.",),
        differential=("Grape leaf blight", "Phomopsis leaf spot"),
    ),
    "Grape___Esca_(Black_Measles)": PlantVillageEntry(
        label_name="Grape___Esca_(Black_Measles)",
        plant="Grape",
        condition="Esca (Black Measles)",
        health_status="unhealthy",
        possible_diagnosis="Possible Grape Esca / Black Measles",
        issue_categories=("disease", "fungal", "abnormal colouring"),
        visible_evidence=(
            "Interveinal chlorotic and reddish-brown tiger-stripe necrosis",
            "Irregular dark blotches between green leaf veins",
        ),
        assumptions=("Tiger-stripe interveinal scorching suggests Esca complex.",),
        differential=("Grape black rot", "Magnesium deficiency"),
    ),
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": PlantVillageEntry(
        label_name="Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
        plant="Grape",
        condition="Leaf blight (Isariopsis Leaf Spot)",
        health_status="unhealthy",
        possible_diagnosis="Possible Grape leaf blight / Isariopsis leaf spot",
        issue_categories=("disease", "fungal"),
        visible_evidence=(
            "Irregular dark brown to dull red necrotic patches",
            "Coalescing angular spots across older leaf tissue",
        ),
        assumptions=("Irregular necrotic spotting indicates Isariopsis fungal blight.",),
        differential=("Grape black rot", "Downy mildew"),
    ),
    "Grape___healthy": PlantVillageEntry(
        label_name="Grape___healthy",
        plant="Grape",
        condition="Healthy",
        health_status="healthy",
        possible_diagnosis="Healthy Grape leaf with no visible disease symptoms",
        issue_categories=(),
        visible_evidence=("Healthy lobed green grape leaf free of spots or tiger-striping",),
        assumptions=(),
        differential=(),
    ),
    "Orange___Haunglongbing_(Citrus_greening)": PlantVillageEntry(
        label_name="Orange___Haunglongbing_(Citrus_greening)",
        plant="Orange",
        condition="Huanglongbing (Citrus greening)",
        health_status="unhealthy",
        possible_diagnosis="Possible Citrus greening / Huanglongbing (HLB)",
        issue_categories=("disease", "bacterial", "abnormal colouring"),
        visible_evidence=(
            "Asymmetrical blotchy yellow mottling across leaf veins",
            "Irregular pale-green and yellow patches contrasting on the lamina",
        ),
        assumptions=("Asymmetric blotchy mottle suggests vascular bacterial infection.",),
        differential=("Zinc or manganese deficiency", "Citrus stubborn disease"),
    ),
    "Peach___Bacterial_spot": PlantVillageEntry(
        label_name="Peach___Bacterial_spot",
        plant="Peach",
        condition="Bacterial spot",
        health_status="unhealthy",
        possible_diagnosis="Possible Peach bacterial spot (Xanthomonas arboricola)",
        issue_categories=("disease", "bacterial"),
        visible_evidence=(
            "Small angular dark brown to purplish water-soaked spots",
            "Necrotic centers dropping out to leave shot-hole perforations",
        ),
        assumptions=("Angular shot-hole lesions suggest bacterial spot infection.",),
        differential=("Peach scab", "Coryneum blight"),
    ),
    "Peach___healthy": PlantVillageEntry(
        label_name="Peach___healthy",
        plant="Peach",
        condition="Healthy",
        health_status="healthy",
        possible_diagnosis="Healthy Peach leaf with no visible disease symptoms",
        issue_categories=(),
        visible_evidence=("Smooth lance-shaped green peach leaf without shot-holes or spots",),
        assumptions=(),
        differential=(),
    ),
    "Pepper,_bell___Bacterial_spot": PlantVillageEntry(
        label_name="Pepper,_bell___Bacterial_spot",
        plant="Bell Pepper",
        condition="Bacterial spot",
        health_status="unhealthy",
        possible_diagnosis="Possible Bell pepper bacterial spot (Xanthomonas campestris)",
        issue_categories=("disease", "bacterial"),
        visible_evidence=(
            "Small dark brown circular to irregular water-soaked lesions",
            "Yellowing halos around necrotic spots",
        ),
        assumptions=("Water-soaked necrotic spots with halos suggest bacterial spot.",),
        differential=("Cercospora leaf spot", "Phytophthora blight"),
    ),
    "Pepper,_bell___healthy": PlantVillageEntry(
        label_name="Pepper,_bell___healthy",
        plant="Bell Pepper",
        condition="Healthy",
        health_status="healthy",
        possible_diagnosis="Healthy Bell Pepper leaf with no visible disease symptoms",
        issue_categories=(),
        visible_evidence=("Glossy green bell pepper leaf without lesions or chlorosis",),
        assumptions=(),
        differential=(),
    ),
    "Potato___Early_blight": PlantVillageEntry(
        label_name="Potato___Early_blight",
        plant="Potato",
        condition="Early blight",
        health_status="unhealthy",
        possible_diagnosis="Possible Potato early blight (Alternaria solani)",
        issue_categories=("disease", "fungal"),
        visible_evidence=(
            "Dark brown lesions with characteristic concentric target-board rings",
            "Yellow chlorotic halo surrounding necrotic spots",
        ),
        assumptions=("Concentric ring necrosis is consistent with Alternaria solani.",),
        differential=("Potato late blight", "Septoria leaf spot"),
    ),
    "Potato___Late_blight": PlantVillageEntry(
        label_name="Potato___Late_blight",
        plant="Potato",
        condition="Late blight",
        health_status="unhealthy",
        possible_diagnosis="Possible Potato late blight (Phytophthora infestans)",
        issue_categories=("disease", "fungal"),
        visible_evidence=(
            "Large irregular dark brown to black water-soaked blotches",
            "Rapidly spreading marginal necrosis with pale green border",
        ),
        assumptions=("Expanding water-soaked blotches indicate oomycete late blight.",),
        differential=("Potato early blight", "Botrytis gray mold"),
    ),
    "Potato___healthy": PlantVillageEntry(
        label_name="Potato___healthy",
        plant="Potato",
        condition="Healthy",
        health_status="healthy",
        possible_diagnosis="Healthy Potato leaf with no visible disease symptoms",
        issue_categories=(),
        visible_evidence=("Uniformly green potato leaflet with no necrotic rings or blight",),
        assumptions=(),
        differential=(),
    ),
    "Raspberry___healthy": PlantVillageEntry(
        label_name="Raspberry___healthy",
        plant="Raspberry",
        condition="Healthy",
        health_status="healthy",
        possible_diagnosis="Healthy Raspberry leaf with no visible disease symptoms",
        issue_categories=(),
        visible_evidence=("Intact green serrated raspberry leaf free of rust or mosaic",),
        assumptions=(),
        differential=(),
    ),
    "Soybean___healthy": PlantVillageEntry(
        label_name="Soybean___healthy",
        plant="Soybean",
        condition="Healthy",
        health_status="healthy",
        possible_diagnosis="Healthy Soybean leaf with no visible disease symptoms",
        issue_categories=(),
        visible_evidence=("Healthy green soybean leaf without blight, rust, or mottling",),
        assumptions=(),
        differential=(),
    ),
    "Squash___Powdery_mildew": PlantVillageEntry(
        label_name="Squash___Powdery_mildew",
        plant="Squash",
        condition="Powdery mildew",
        health_status="unhealthy",
        possible_diagnosis="Possible Squash powdery mildew (Podosphaera xanthii)",
        issue_categories=("disease", "fungal"),
        visible_evidence=(
            "Powdery white circular colonies coalescing over the upper leaf surface",
            "Mild yellowing beneath dense white fungal patches",
        ),
        assumptions=("White talcum-like coating indicates powdery mildew fungus.",),
        differential=("Downy mildew", "Silverleaf"),
    ),
    "Strawberry___Leaf_scorch": PlantVillageEntry(
        label_name="Strawberry___Leaf_scorch",
        plant="Strawberry",
        condition="Leaf scorch",
        health_status="unhealthy",
        possible_diagnosis="Possible Strawberry leaf scorch (Diplocarpon earliana)",
        issue_categories=("disease", "fungal"),
        visible_evidence=(
            "Numerous small irregular dark purple to reddish-brown blotches",
            "Scorched drying leaf margins where lesions coalesce",
        ),
        assumptions=("Purplish blotches and margin scorching suggest Diplocarpon infection.",),
        differential=("Strawberry leaf spot", "Leaf blight"),
    ),
    "Strawberry___healthy": PlantVillageEntry(
        label_name="Strawberry___healthy",
        plant="Strawberry",
        condition="Healthy",
        health_status="healthy",
        possible_diagnosis="Healthy Strawberry leaf with no visible disease symptoms",
        issue_categories=(),
        visible_evidence=("Clean green trifoliate strawberry leaf without purple blotches",),
        assumptions=(),
        differential=(),
    ),
    "Tomato___Bacterial_spot": PlantVillageEntry(
        label_name="Tomato___Bacterial_spot",
        plant="Tomato",
        condition="Bacterial spot",
        health_status="unhealthy",
        possible_diagnosis="Possible Tomato bacterial spot (Xanthomonas spp.)",
        issue_categories=("disease", "bacterial"),
        visible_evidence=(
            "Small dark brown to black water-soaked circular spots",
            "Greasy or chlorotic halos around clustered lesions",
        ),
        assumptions=("Small dark clustered spots suggest bacterial infection.",),
        differential=("Septoria leaf spot", "Bacterial speck"),
    ),
    "Tomato___Early_blight": PlantVillageEntry(
        label_name="Tomato___Early_blight",
        plant="Tomato",
        condition="Early blight",
        health_status="unhealthy",
        possible_diagnosis="Possible Tomato early blight (Alternaria solani)",
        issue_categories=("disease", "fungal"),
        visible_evidence=(
            "Dark brown necrotic lesions showing concentric target-like rings",
            "Yellowing surrounding older lesions on the leaflet",
        ),
        assumptions=("Concentric target lesions are indicative of Alternaria solani.",),
        differential=("Tomato target spot", "Septoria leaf spot"),
    ),
    "Tomato___Late_blight": PlantVillageEntry(
        label_name="Tomato___Late_blight",
        plant="Tomato",
        condition="Late blight",
        health_status="unhealthy",
        possible_diagnosis="Possible Tomato late blight (Phytophthora infestans)",
        issue_categories=("disease", "fungal"),
        visible_evidence=(
            "Large irregular greenish-black water-soaked lesions",
            "Spreading dark brown necrosis across leaf margins",
        ),
        assumptions=("Rapid irregular water-soaked lesions indicate late blight.",),
        differential=("Tomato early blight", "Gray mold"),
    ),
    "Tomato___Leaf_Mold": PlantVillageEntry(
        label_name="Tomato___Leaf_Mold",
        plant="Tomato",
        condition="Leaf Mold",
        health_status="unhealthy",
        possible_diagnosis="Possible Tomato leaf mold (Passalora fulva)",
        issue_categories=("disease", "fungal"),
        visible_evidence=(
            "Pale greenish-yellow irregular patches on the upper leaf surface",
            "Olive-green to brownish velvety mold on affected regions",
        ),
        assumptions=("Yellow upper patches with velvety mold suggest Passalora fulva.",),
        differential=("Powdery mildew", "Early blight"),
    ),
    "Tomato___Septoria_leaf_spot": PlantVillageEntry(
        label_name="Tomato___Septoria_leaf_spot",
        plant="Tomato",
        condition="Septoria leaf spot",
        health_status="unhealthy",
        possible_diagnosis="Possible Tomato Septoria leaf spot (Septoria lycopersici)",
        issue_categories=("disease", "fungal"),
        visible_evidence=(
            "Numerous small circular spots with gray-tan centers and dark margins",
            "Dense stippling of tiny lesions across the leaflet",
        ),
        assumptions=("Small circular gray-centered spots suggest Septoria lycopersici.",),
        differential=("Tomato bacterial spot", "Early blight"),
    ),
    "Tomato___Spider_mites Two-spotted_spider_mite": PlantVillageEntry(
        label_name="Tomato___Spider_mites Two-spotted_spider_mite",
        plant="Tomato",
        condition="Spider mites (Two-spotted spider mite)",
        health_status="unhealthy",
        possible_diagnosis="Possible Two-spotted spider mite infestation (Tetranychus urticae)",
        issue_categories=("pest damage", "abnormal colouring"),
        visible_evidence=(
            "Fine yellow-white stippling and bronzing across the leaf surface",
            "Speckled chlorotic damage from sap feeding",
        ),
        assumptions=("Fine stippling and bronzing suggest mite feeding damage.",),
        differential=("Nutrient deficiency", "Thrips damage"),
    ),
    "Tomato___Target_Spot": PlantVillageEntry(
        label_name="Tomato___Target_Spot",
        plant="Tomato",
        condition="Target Spot",
        health_status="unhealthy",
        possible_diagnosis="Possible Tomato target spot (Corynespora cassiicola)",
        issue_categories=("disease", "fungal"),
        visible_evidence=(
            "Brown circular to irregular lesions with faint concentric rings",
            "Light brown centers surrounded by darker borders",
        ),
        assumptions=("Zonate brown lesions are consistent with Corynespora target spot.",),
        differential=("Tomato early blight", "Septoria leaf spot"),
    ),
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": PlantVillageEntry(
        label_name="Tomato___Tomato_Yellow_Leaf_Curl_Virus",
        plant="Tomato",
        condition="Tomato Yellow Leaf Curl Virus",
        health_status="unhealthy",
        possible_diagnosis="Possible Tomato Yellow Leaf Curl Virus (TYLCV)",
        issue_categories=("disease", "viral", "abnormal colouring"),
        visible_evidence=(
            "Upward cupping and curling of leaflet margins",
            "Interveinal and marginal yellowing with stunted, crinkled foliage",
        ),
        assumptions=("Upward leaf curl and yellowing suggest whitefly-transmitted TYLCV.",),
        differential=("Herbicide injury", "Magnesium deficiency"),
    ),
    "Tomato___Tomato_mosaic_virus": PlantVillageEntry(
        label_name="Tomato___Tomato_mosaic_virus",
        plant="Tomato",
        condition="Tomato mosaic virus",
        health_status="unhealthy",
        possible_diagnosis="Possible Tomato mosaic virus (ToMV)",
        issue_categories=("disease", "viral", "abnormal colouring"),
        visible_evidence=(
            "Mottled light-green and dark-green mosaic pattern on the leaf",
            "Slight leaf distortion and uneven blade coloration",
        ),
        assumptions=("Light/dark green mottling suggests viral mosaic infection.",),
        differential=("Tobacco mosaic virus", "Nutrient chlorosis"),
    ),
    "Tomato___healthy": PlantVillageEntry(
        label_name="Tomato___healthy",
        plant="Tomato",
        condition="Healthy",
        health_status="healthy",
        possible_diagnosis="Healthy Tomato leaf with no visible disease symptoms",
        issue_categories=(),
        visible_evidence=("Uniform green tomato leaflet without spots, curling, or mottling",),
        assumptions=(),
        differential=(),
    ),
}


def get_entry(label_name: str) -> PlantVillageEntry:
    """Return the PlantVillageEntry for a dataset ClassLabel string."""
    if label_name not in PLANTVILLAGE_CLASSES:
        raise KeyError(f"Unknown PlantVillage label: {label_name!r}")
    return PLANTVILLAGE_CLASSES[label_name]
