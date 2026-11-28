"""Unified Maharashtra crop & disease schema with Visual-First raw_observations.

Covers 27 Maharashtra / Indian agricultural crops across 169 canonical classes,
plus strict non-hallucination rules, Indian crop disambiguation priors,
crop_hint conditioning, and pixel-level raw_observations before diagnosis.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from gaia_vlm.plantvillage_schema import ISSUE_CATEGORIES

SYSTEM_PROMPT = (
    "You are GAIA Pipeline B, a cautious agricultural vision-language diagnostic assistant "
    "specialized for Maharashtra and Indian crops. "
    "Return ONLY one valid JSON object. "
    "CRITICAL GROUNDING RULES:\n"
    "1) FIRST fill `raw_observations` (`leaf_shape`, `lesion_color`, `lesion_texture_and_elevation`, `pattern_location`) "
    "strictly from what is visibly present in the image pixels BEFORE naming any crop or disease.\n"
    "2) Do NOT invent dark necrotic spots if only pale-yellow chlorosis is visible, and do NOT claim wilting "
    "if the leaf blade is turgid with discrete spots. Every item in `visible_evidence` must strictly match `raw_observations`.\n"
    "3) Regional Indian Crop Disambiguation:\n"
    "   - Trifoliate legumes: Do not default automatically to Soybean. Distinguish Blackgram/Urad (narrower leaflets, "
    "broad golden-yellow mosaic blotches) from Soybean (broader ovate leaflets, reddish-brown vein necrosis) and Pigeon Pea/Tur.\n"
    "   - Broad monocot leaves: Differentiate Turmeric (smaller scale, oval reddish-brown blotches with bright yellow halos) "
    "from Banana (large scale, parallel vein streaks for Sigatoka or margin-inward collapse for Xanthomonas Wilt) and Sugarcane (long narrow strap leaves).\n"
    "   - Dots vs. galls (e.g., Mango): Distinguish flat/sunken dark brown necrotic lesions with yellow halos (Anthracnose) "
    "from raised 3D dome-shaped blisters/warts (Gall Midge).\n"
    "   - Viral rings/mottling vs. bacterial spots (e.g., Papaya/Okra): Pale-yellow circular rings or vein clearing without dark tissue death "
    "indicates Viral infection (PRSV / Yellow Vein Mosaic), not Bacterial Spot.\n"
    "4) Use `health_status`: 'healthy', 'unhealthy', or 'uncertain'. Phrase unhealthy diagnoses as a possibility. "
    "If the image is blurry, dark, ambiguous, or shows conflicting candidates, set `health_status` to 'uncertain'."
)

# Botanical leaf shape descriptions for visual-first raw_observations grounding.
CROP_LEAF_SHAPE: dict[str, str] = {
    "Banana": "large broad monocot leaf blade with parallel lateral veins",
    "Bell Pepper": "smooth ovate-lanceolate simple leaf",
    "Blackgram (Urad)": "trifoliate legume leaf with narrower ovate-rhomboid leaflets",
    "Cauliflower": "broad bluish-green waxy cabbage-family leaf",
    "Chilli": "small glossy lance-shaped pointed leaf",
    "Citrus (Orange/Mosambi)": "ovate glossy citrus leaf with winged petiole",
    "Corn (Maize)": "long broad strap-shaped monocot blade with parallel veins",
    "Cotton": "palmately lobed broad dicot leaf",
    "Cowpea (Chavli)": "trifoliate legume leaf with three ovate leaflets",
    "Eggplant (Brinjal)": "large broad ovate slightly lobed pubescent leaf",
    "Finger Millet (Ragi)": "narrow linear grass-like monocot blade",
    "Grape": "palmately lobed serrated grapevine leaf",
    "Groundnut (Peanut)": "tetrafoliate compound leaf with four rounded-oblong leaflets",
    "Guava": "elliptical-oblong dicot leaf with prominent pinnate veins",
    "Mango": "long narrow leathery lance-shaped mango leaf",
    "Okra (Bhindi)": "palmately 5-7 lobed serrated leaf",
    "Onion": "tubular hollow cylindrical green leaf",
    "Papaya": "large deeply palmately lobed leaf",
    "Pigeon Pea (Tur)": "trifoliate legume leaf with narrow elongated lanceolate leaflets",
    "Pomegranate": "small narrow glossy oblong leaf or smooth leathery fruit rind",
    "Potato": "pinnately compound leaf with rounded-ovate leaflets",
    "Rice": "long narrow linear grass blade with parallel venation",
    "Soybean": "trifoliate legume leaf with broad ovate leaflets",
    "Squash": "large broad rough palmately lobed cucurbit leaf",
    "Sugarcane": "long narrow strap-like monocot blade with prominent central midrib",
    "Tomato": "pinnately compound deeply serrated tomato leaflets",
    "Turmeric": "broad elliptical monocot leaf blade with parallel curving veins",
}


def build_user_prompt(
    crop_hint: str | None = None,
    candidates: list[dict[str, Any]] | None = None,
) -> str:
    """Build the Visual-First GAIA user prompt with optional farmer crop_hint and Stage-1 priors."""
    parts = [
        "Diagnose this plant leaf image for GAIA Pipeline B.",
        "Step 1: Populate `raw_observations` (`leaf_shape`, `lesion_color`, `lesion_texture_and_elevation`, `pattern_location`) purely from visible pixels.",
        "Step 2: Populate `plant`, `health_status`, `condition`, `possible_diagnosis`, `issue_categories`, `visible_evidence`, `assumptions`, `differential`, and `image_quality` consistent with `raw_observations`.",
    ]
    if crop_hint:
        parts.append(f"Farmer-reported crop: {crop_hint}.")
    if candidates:
        cand_str = "; ".join(
            f"{c['condition']} ({round(float(c['probability']) * 100)}%)"
            for c in candidates[:3]
        )
        parts.append(
            f"Visual screening candidates (verify strictly against image pixels): {cand_str}."
        )
    return " ".join(parts)


def _infer_lesion_color(condition: str, categories: tuple[str, ...], evidence: tuple[str, ...]) -> str:
    txt = f"{condition} {' '.join(evidence)}".lower()
    if "powdery" in txt or "white" in txt or "mealybug" in txt:
        return "white powdery or waxy patches"
    if "sooty" in txt or "smut" in txt or "black" in txt:
        return "dark brown to black"
    if "rust" in txt or "orange" in txt:
        return "reddish-brown to orange-rust"
    if "yellow" in txt or "mosaic" in txt or "chlorotic" in txt or "greening" in txt or "mottle" in txt or "tungro" in txt or "variegation" in txt:
        if "brown" in txt or "necrotic" in txt or "purple" in txt:
            return "brown necrotic lesions with yellow halos"
        return "pale yellow to golden-yellow chlorosis"
    if "reddening" in txt or "red rot" in txt or "purple" in txt:
        return "reddish-purple to dark brown"
    if "brown" in txt or "blight" in txt or "spot" in txt or "rot" in txt or "anthracnose" in txt or "scab" in txt or "canker" in txt:
        return "brown to dark brown necrotic spots"
    if "viral" in categories or "nutrient deficiency" in categories:
        return "pale yellow or light-green mottling"
    return "tan to brown localized discoloration"


def _infer_texture_and_elevation(condition: str, categories: tuple[str, ...], evidence: tuple[str, ...]) -> str:
    txt = f"{condition} {' '.join(evidence)}".lower()
    if "gall" in txt or "wart" in txt or "rust" in txt or "pustule" in txt or "canker" in txt or "scab" in txt or "smut" in txt or "mealybug" in txt:
        return "raised 3D bumps, galls, corky scabs, or pustules"
    if "powdery" in txt or "sooty" in txt or "velvety" in txt or "mold" in txt:
        return "superficial powdery or velvety surface film"
    if "water-soaked" in txt or "water soaked" in txt or "late blight" in txt or "bacterial" in txt or "phytophthora" in txt:
        return "water-soaked margin turning dark necrotic"
    if "hole" in txt or "weevil" in txt or "webber" in txt or "beetle" in txt or "worm" in txt or "chewed" in txt or "folder" in txt:
        return "physical chewing holes, cuts, or rolled/webbed tissue"
    if "mosaic" in txt or "curl" in txt or "yellow" in txt or "chlorosis" in txt or "reddening" in txt or "greening" in txt or "variegation" in txt:
        return "flat color change or mottling without deep necrosis"
    return "flat to sunken dry necrotic lesions"


def _infer_pattern_location(condition: str, evidence: tuple[str, ...]) -> str:
    txt = f"{condition} {' '.join(evidence)}".lower()
    if "concentric" in txt or "target" in txt or "zonate" in txt or "ring" in txt:
        return "concentric rings or zonate spots"
    if "vein" in txt or "midrib" in txt or "interveinal" in txt or "banded" in txt or "stripe" in txt or "streak" in txt:
        return "strictly along veins, midrib, or interveinal bands"
    if "margin" in txt or "tip" in txt or "die back" in txt or "dieback" in txt or "scald" in txt or "wilt" in txt:
        return "margin-to-center or tip-to-base spreading"
    if "curl" in txt or "crinkle" in txt or "rosette" in txt or "stunt" in txt:
        return "whole-lamina curling or shoot distortion"
    return "scattered discrete spots or blotches across the blade"


@dataclass(frozen=True)
class CropDiseaseEntry:
    class_id: str
    plant: str
    condition: str
    health_status: str
    possible_diagnosis: str
    issue_categories: tuple[str, ...]
    visible_evidence: tuple[str, ...]
    assumptions: tuple[str, ...]
    differential: tuple[str, ...]
    raw_observations: dict[str, str]

    def to_gaia_dict(
        self,
        evidence_variant: int = 0,
        image_quality: str = "good",
    ) -> dict[str, Any]:
        # Allow selecting concise grounded evidence variants so training doesn't memorize 1 static string.
        ev_list = list(self.visible_evidence)
        if evidence_variant % 2 == 1 and len(ev_list) > 1:
            ev_list = list(reversed(ev_list))
        return {
            "raw_observations": dict(self.raw_observations),
            "plant": self.plant,
            "health_status": self.health_status,
            "condition": self.condition,
            "possible_diagnosis": self.possible_diagnosis,
            "issue_categories": list(self.issue_categories),
            "visible_evidence": ev_list,
            "assumptions": list(self.assumptions),
            "differential": list(self.differential),
            "image_quality": image_quality,
        }

    def to_json(self, evidence_variant: int = 0, image_quality: str = "good") -> str:
        return json.dumps(
            self.to_gaia_dict(evidence_variant=evidence_variant, image_quality=image_quality),
            ensure_ascii=False,
        )


def _healthy(
    class_id: str,
    plant: str,
    evidence: str = "Uniform healthy green foliage without visible lesions, chlorosis, or pest injury",
) -> CropDiseaseEntry:
    leaf_shape = CROP_LEAF_SHAPE.get(plant, "intact dicot or monocot leaf")
    return CropDiseaseEntry(
        class_id=class_id,
        plant=plant,
        condition="Healthy",
        health_status="healthy",
        possible_diagnosis=f"Healthy {plant} leaf with no visible disease symptoms",
        issue_categories=(),
        visible_evidence=(evidence,),
        assumptions=(),
        differential=(),
        raw_observations={
            "leaf_shape": leaf_shape,
            "lesion_color": "none (uniform green)",
            "lesion_texture_and_elevation": "healthy uniform lamina",
            "pattern_location": "none (uniform green)",
        },
    )


def _unhealthy(
    class_id: str,
    plant: str,
    condition: str,
    possible_diagnosis: str,
    categories: tuple[str, ...],
    evidence: tuple[str, ...],
    assumption: str,
    differential: tuple[str, ...],
) -> CropDiseaseEntry:
    for cat in categories:
        if cat not in ISSUE_CATEGORIES:
            raise ValueError(f"Invalid category {cat!r} in {class_id}")
    leaf_shape = CROP_LEAF_SHAPE.get(plant, "intact dicot or monocot leaf")
    return CropDiseaseEntry(
        class_id=class_id,
        plant=plant,
        condition=condition,
        health_status="unhealthy",
        possible_diagnosis=possible_diagnosis,
        issue_categories=categories,
        visible_evidence=evidence,
        assumptions=(assumption,),
        differential=differential,
        raw_observations={
            "leaf_shape": leaf_shape,
            "lesion_color": _infer_lesion_color(condition, categories, evidence),
            "lesion_texture_and_elevation": _infer_texture_and_elevation(condition, categories, evidence),
            "pattern_location": _infer_pattern_location(condition, evidence),
        },
    )


_ENTRIES: list[CropDiseaseEntry] = [
    # 1. Sugarcane (13 classes)
    _healthy("Sugarcane___Healthy", "Sugarcane", "Uniform green sugarcane leaf blade without chlorotic stripes, rust pustules, or red rot"),
    _unhealthy("Sugarcane___Banded_Chlorosis", "Sugarcane", "Banded Chlorosis", "Possible Sugarcane banded chlorosis", ("environmental stress", "abnormal colouring"), ("Transverse chlorotic bands across the sugarcane leaf blade",), "Temperature or cold-shock stress can produce banded leaf chlorosis.", ("Viral mosaic", "Nutrient deficiency")),
    _unhealthy("Sugarcane___Brown_Spot", "Sugarcane", "Brown Spot", "Possible Sugarcane brown spot (Cercospora longipes)", ("disease", "fungal"), ("Small elongated reddish-brown spots with narrow yellow halos along the blade",), "Oval reddish-brown foliar lesions indicate Cercospora brown spot.", ("Sugarcane ring spot", "Brown rust")),
    _unhealthy("Sugarcane___Brown_Rust", "Sugarcane", "Brown Rust", "Possible Sugarcane brown rust (Puccinia melanocephala)", ("disease", "fungal"), ("Elongated orange-brown to dark brown uredinial pustules on leaf tissue",), "Raised rust pustules suggest Puccinia fungal rust infection.", ("Orange rust", "Brown spot")),
    _unhealthy("Sugarcane___Dried", "Sugarcane", "Dried / Leaf Scorch", "Possible Sugarcane leaf drying / foliar scorch", ("environmental stress", "physical damage"), ("Dry straw-colored necrotic leaf margins and wilted blade tissue",), "Desiccation may stem from moisture stress, root rot, or late foliar disease.", ("Sett rot", "Red rot")),
    _unhealthy("Sugarcane___Grassy_Shoot", "Sugarcane", "Grassy Shoot", "Possible Sugarcane grassy shoot disease (Phytoplasma)", ("disease", "bacterial", "abnormal colouring"), ("Narrow chlorotic pale-green to white grass-like tillers and leaves",), "Slender chlorotic proliferation is characteristic of phytoplasma infection.", ("White leaf disease", "Nitrogen deficiency")),
    _unhealthy("Sugarcane___Mosaic", "Sugarcane", "Mosaic Virus", "Possible Sugarcane mosaic virus (SCMV)", ("disease", "viral", "abnormal colouring"), ("Irregular light-green and yellowish-green mottling along leaf veins",), "Interveinal mosaic streaking indicates viral infection.", ("Yellow leaf", "Iron chlorosis")),
    _unhealthy("Sugarcane___Pokkah_Boeng", "Sugarcane", "Pokkah Boeng", "Possible Sugarcane Pokkah Boeng (Fusarium verticillioides)", ("disease", "fungal"), ("Chlorotic basal wrinkling, twisting, and necrotic ladder-like lesions",), "Basal leaf distortion and reddening suggest Fusarium Pokkah Boeng.", ("Top rot", "Herbicide injury")),
    _unhealthy("Sugarcane___Red_Rot", "Sugarcane", "Red Rot", "Possible Sugarcane red rot (Colletotrichum falcatum)", ("disease", "fungal"), ("Reddish necrotic lesions along the leaf midrib with pale margins",), "Midrib reddening and foliar yellowing suggest Colletotrichum red rot.", ("Sugarcane wilt", "Brown spot")),
    _unhealthy("Sugarcane___Sett_Rot", "Sugarcane", "Sett Rot", "Possible Sugarcane sett rot / pineapple disease", ("disease", "fungal"), ("Yellowing, stunting, and premature drying of foliage from basal rot",), "Foliar decline may reflect fungal sett rot impairing uptake.", ("Red rot", "Waterlogging stress")),
    _unhealthy("Sugarcane___Smut", "Sugarcane", "Smut", "Possible Sugarcane smut (Sporisorium scitamineum)", ("disease", "fungal"), ("Black whip-like sorus or dark powdery spore mass on shoot/foliage",), "Dark sooty spore whip is characteristic of sugarcane smut.", ("Grassy shoot", "Pokkah Boeng")),
    _unhealthy("Sugarcane___Viral_Disease", "Sugarcane", "Viral Disease", "Possible Sugarcane viral infection", ("disease", "viral", "abnormal colouring"), ("Chlorotic streaking, mottling, and leaf yellowing across the blade",), "Systemic chlorotic patterning suggests viral disease.", ("Sugarcane mosaic virus", "Yellow leaf virus")),
    _unhealthy("Sugarcane___Yellow_Leaf", "Sugarcane", "Yellow Leaf", "Possible Sugarcane yellow leaf virus (SCYLV)", ("disease", "viral", "abnormal colouring"), ("Intense yellowing of the midrib spreading laterally into the leaf lamina",), "Midrib-centered yellowing indicates SCYLV infection.", ("Water stress", "Nitrogen deficiency")),

    # 2. Cotton (10 classes)
    _healthy("Cotton___Healthy", "Cotton", "Healthy green palmately lobed cotton leaf free of blight, curling, or reddening"),
    _unhealthy("Cotton___Alternaria_Leaf_Spot", "Cotton", "Alternaria Leaf Spot", "Possible Cotton Alternaria leaf spot (Alternaria macrospora)", ("disease", "fungal"), ("Circular brown necrotic lesions with faint concentric rings",), "Concentric dark brown leaf spots indicate Alternaria fungal infection.", ("Cercospora leaf spot", "Bacterial blight")),
    _unhealthy("Cotton___Bacterial_Blight", "Cotton", "Bacterial Blight", "Possible Cotton bacterial blight / angular leaf spot (Xanthomonas citri)", ("disease", "bacterial"), ("Angular dark brown to black water-soaked lesions bounded by veins",), "Vein-delimited angular lesions suggest Xanthomonas bacterial blight.", ("Alternaria leaf spot", "Ascochyta blight")),
    _unhealthy("Cotton___Fusarium_Wilt", "Cotton", "Fusarium Wilt", "Possible Cotton Fusarium wilt (Fusarium oxysporum)", ("disease", "fungal"), ("Marginal yellowing, browning, and wilting across the cotton leaf",), "Vascular wilt symptoms suggest soil-borne Fusarium infection.", ("Verticillium wilt", "Root rot")),
    _unhealthy("Cotton___Verticillium_Wilt", "Cotton", "Verticillium Wilt", "Possible Cotton Verticillium wilt (Verticillium dahliae)", ("disease", "fungal", "abnormal colouring"), ("Interveinal chlorotic mottling turning necrotic and bronze-brown",), "Interveinal tiger-stripe necrosis suggests Verticillium wilt.", ("Fusarium wilt", "Magnesium deficiency")),
    _unhealthy("Cotton___Leaf_Curl_Virus", "Cotton", "Leaf Curl Virus", "Possible Cotton leaf curl virus (CLCuV)", ("disease", "viral", "abnormal colouring"), ("Upward or downward leaf cupping, vein thickening, and crinkled margins",), "Vein swelling and leaf curling indicate whitefly-transmitted CLCuV.", ("Herbicide injury", "Thrips damage")),
    _unhealthy("Cotton___Herbicide_Injury", "Cotton", "Herbicide Growth Damage", "Possible Cotton herbicide drift / phytotoxicity", ("environmental stress", "physical damage"), ("Strapping, narrowed leaf lobes, and distorted crinkled venation",), "Malformed narrow leaves suggest phenoxy or chemical herbicide injury.", ("Cotton leaf curl virus", "Boron deficiency")),
    _unhealthy("Cotton___Leafhopper_Damage", "Cotton", "Leafhopper / Jassid Damage", "Possible Cotton jassid / leafhopper feeding injury (Amrasca biguttula)", ("pest damage", "abnormal colouring"), ("Marginal yellowing, bronzing, and downward curling (hopper burn)",), "Marginal chlorosis and curling indicate sucking jassid damage.", ("Potassium deficiency", "Aphid damage")),
    _unhealthy("Cotton___Leaf_Reddening", "Cotton", "Leaf Reddening (Lalya)", "Possible Cotton leaf reddening / Lalya physiological disorder", ("nutrient deficiency", "environmental stress", "abnormal colouring"), ("Distinct reddish-purple pigmentation across interveinal leaf lamina",), "Anthocyanin reddening commonly reflects nitrogen/magnesium stress or cold nights.", ("Verticillium wilt", "Mite injury")),
    _unhealthy("Cotton___Leaf_Variegation", "Cotton", "Leaf Variegation", "Possible Cotton foliar variegation / mosaic", ("abnormal colouring", "viral"), ("Irregular white, pale yellow, and green variegated patches on the leaf",), "Sectorial chlorotic variegation may reflect genetic chimera or viral mosaic.", ("Nutrient chlorosis", "Herbicide bleaching")),

    # 3. Rice / Paddy (10 classes)
    _healthy("Rice___Healthy", "Rice", "Clean green rice leaf blade without blast lesions, brown spots, or blight"),
    _unhealthy("Rice___Bacterial_Blight", "Rice", "Bacterial Blight", "Possible Rice bacterial leaf blight (Xanthomonas oryzae)", ("disease", "bacterial"), ("Water-soaked yellow-orange to straw-colored stripes along leaf margins",), "Wavy marginal yellowing progressing inward suggests bacterial blight.", ("Leaf scald", "Nitrogen burn")),
    _unhealthy("Rice___Blast", "Rice", "Rice Blast", "Possible Rice blast (Magnaporthe oryzae)", ("disease", "fungal"), ("Spindle- or diamond-shaped lesions with gray centers and dark brown borders",), "Diamond-shaped gray-centered lesions are classic for rice blast.", ("Brown spot", "Sheath blight")),
    _unhealthy("Rice___Brown_Spot", "Rice", "Brown Spot", "Possible Rice brown spot (Bipolaris oryzae)", ("disease", "fungal"), ("Numerous oval dark brown spots with yellow halos scattered on the blade",), "Scattered oval sesame-like brown spots suggest Bipolaris oryzae.", ("Rice blast", "Narrow brown leaf spot")),
    _unhealthy("Rice___Leaf_Scald", "Rice", "Leaf Scald", "Possible Rice leaf scald (Microdochium oryzae)", ("disease", "fungal"), ("Zonate alternating light-tan and dark-brown bands spreading from leaf tips",), "Zonate tip-blight banding indicates Microdochium leaf scald.", ("Bacterial leaf blight", "Sheath blight")),
    _unhealthy("Rice___Sheath_Blight", "Rice", "Sheath Blight", "Possible Rice sheath blight (Rhizoctonia solani)", ("disease", "fungal"), ("Large irregular greenish-gray to pale tan lesions with dark brown margins",), "Irregular banded lesions suggest Rhizoctonia sheath blight.", ("Leaf scald", "Brown spot")),
    _unhealthy("Rice___Tungro", "Rice", "Tungro Virus", "Possible Rice tungro viral disease", ("disease", "viral", "abnormal colouring"), ("Yellow to yellow-orange discoloration starting from leaf tips with stunting",), "Orange-yellow leaf discoloration suggests leafhopper-borne tungro virus.", ("Nitrogen deficiency", "Bacterial leaf blight")),
    _unhealthy("Rice___Insect_Damage", "Rice", "Insect / Pest Damage", "Possible Rice defoliator / stem-borer or hispa feeding", ("pest damage", "physical damage"), ("Scraped, chewed, or ragged leaf blades from rice insect pests",), "Chewed or scraped leaf margins indicate insect pest injury.", ("Rice leaf folder", "Mechanical damage")),
    _unhealthy("Rice___Leaf_Folder", "Rice", "Rice Leaffolder", "Possible Rice leaffolder infestation (Cnaphalocrocis medinalis)", ("pest damage", "physical damage"), ("Longitudinally folded leaves with whitish translucent scraped streaks",), "Folded leaf tubes with scraped chlorophyll indicate leaffolder larvae.", ("Rice hispa", "Bacterial leaf blight")),
    _unhealthy("Rice___Stripe_Disease", "Rice", "Rice Stripe / Bacterial Streak", "Possible Rice stripe virus or bacterial leaf streak", ("disease", "viral", "abnormal colouring"), ("Pale chlorotic or yellow-green stripes running parallel along the leaf blade",), "Parallel chlorotic striping suggests rice stripe or bacterial streak.", ("Rice tungro", "Nitrogen deficiency")),

    # 4. Soybean (5 classes)
    _healthy("Soybean___Healthy", "Soybean", "Uniformly green broad ovate trifoliate soybean leaf free of blight or vein necrosis"),
    _unhealthy("Soybean___Bacterial_Blight", "Soybean", "Bacterial Blight", "Possible Soybean bacterial blight (Pseudomonas savastanoi)", ("disease", "bacterial"), ("Small angular water-soaked spots turning dark brown with yellow halos",), "Angular dark lesions with chlorotic halos suggest bacterial blight.", ("Septoria brown spot", "Frogeye leaf spot")),
    _unhealthy("Soybean___Dry_Leaf", "Soybean", "Dry Leaf / Leaf Scorch", "Possible Soybean leaf drying / senescence stress", ("environmental stress", "physical damage"), ("Dry brownish-tan brittle leaf areas and marginal desiccation",), "Foliar drying may reflect drought, heat, or late-stage stress.", ("Charcoal rot", "Potassium deficiency")),
    _unhealthy("Soybean___Septoria_Brown_Spot", "Soybean", "Septoria Brown Spot", "Possible Soybean Septoria brown spot (Septoria glycines)", ("disease", "fungal"), ("Irregular dark brown specks coalescing into rusty blotches with yellowing",), "Irregular clustered brown spots indicate Septoria glycines.", ("Bacterial blight", "Cercospora blight")),
    _unhealthy("Soybean___Vein_Necrosis", "Soybean", "Vein Necrosis", "Possible Soybean vein necrosis virus (SVNV)", ("disease", "viral", "abnormal colouring"), ("Reddish-brown to dark necrotic clearing and yellowing strictly along leaf veins",), "Vein-associated necrosis on broad ovate trifoliate leaflets suggests SVNV.", ("Soybean mosaic virus", "Herbicide injury")),

    # 5. Pigeon Pea / Tur / Arhar (4 classes)
    _healthy("Pigeon_Pea___Healthy", "Pigeon Pea (Tur)", "Healthy green narrow-trifoliate pigeon pea leaflets without mosaic or spots"),
    _unhealthy("Pigeon_Pea___Leaf_Spot", "Pigeon Pea (Tur)", "Leaf Spot", "Possible Pigeon pea Cercospora / Alternaria leaf spot", ("disease", "fungal"), ("Circular to irregular brown necrotic spots on the leaflets",), "Dark brown foliar lesions indicate fungal leaf spot.", ("Phyllosticta leaf spot", "Bacterial leaf spot")),
    _unhealthy("Pigeon_Pea___Leaf_Webber", "Pigeon Pea (Tur)", "Leaf Webber Damage", "Possible Pigeon pea leaf webber infestation (Grapholita critica)", ("pest damage", "physical damage"), ("Folded, webbed, and skeletonized leaflets chewed by larvae",), "Leaf webbing and defoliation indicate leaf webber caterpillar feeding.", ("Pod borer", "Leaf miner")),
    _unhealthy("Pigeon_Pea___Sterility_Mosaic", "Pigeon Pea (Tur)", "Sterility Mosaic Disease", "Possible Pigeon pea sterility mosaic virus (PPSMV)", ("disease", "viral", "abnormal colouring"), ("Pale green chlorotic mosaic mottling and reduced, bushy leaf size",), "Mosaic mottling indicates eriophyid-mite transmitted sterility mosaic.", ("Yellow mosaic virus", "Micronutrient deficiency")),

    # 6. Blackgram / Urad (7 classes)
    _healthy("Blackgram___Healthy", "Blackgram (Urad)", "Healthy dark-green blackgram leaf without mosaic, mildew, or crinkling"),
    _unhealthy("Blackgram___Anthracnose", "Blackgram (Urad)", "Anthracnose", "Possible Blackgram anthracnose (Colletotrichum truncatum)", ("disease", "fungal"), ("Dark brown sunken necrotic spots and vein darkening on leaves",), "Dark sunken lesions along veins suggest Colletotrichum anthracnose.", ("Cercospora leaf spot", "Bacterial blight")),
    _unhealthy("Blackgram___Cercospora_Leaf_Spot", "Blackgram (Urad)", "Cercospora Leaf Spot", "Possible Blackgram Cercospora leaf spot (Cercospora canescens)", ("disease", "fungal"), ("Circular brown spots with gray centers and reddish-brown margins",), "Gray-centered circular spots indicate Cercospora leaf spot.", ("Anthracnose", "Alternaria leaf spot")),
    _unhealthy("Blackgram___Insect_Damage", "Blackgram (Urad)", "Insect / Pest Damage", "Possible Blackgram defoliator / insect feeding damage", ("pest damage", "physical damage"), ("Irregular chewed leaf holes and skeletonized lamina margins",), "Missing leaf tissue with ragged edges indicates insect feeding.", ("Cercospora leaf spot", "Hail damage")),
    _unhealthy("Blackgram___Leaf_Crinkle", "Blackgram (Urad)", "Leaf Crinkle", "Possible Blackgram urdbean leaf crinkle disease (ULCD)", ("disease", "viral"), ("Puckering, curling, crinkling, and enlarged distorted leaf lamina",), "Severe foliar crinkling indicates Urdbean leaf crinkle viral disease.", ("Mite damage", "Yellow mosaic")),
    _unhealthy("Blackgram___Powdery_Mildew", "Blackgram (Urad)", "Powdery Mildew", "Possible Blackgram powdery mildew (Erysiphe polygoni)", ("disease", "fungal"), ("White powdery fungal mycelium coating the upper leaf surface",), "White talcum-like coating confirms powdery mildew.", ("Downy mildew", "Dust residue")),
    _unhealthy("Blackgram___Yellow_Mosaic", "Blackgram (Urad)", "Yellow Mosaic Virus", "Possible Blackgram mungbean yellow mosaic virus (MYMV)", ("disease", "viral", "abnormal colouring"), ("Broad golden-yellow and green mosaic blotches across narrower trifoliate leaflets",), "Vibrant golden-yellow mottling indicates whitefly-transmitted MYMV.", ("Nitrogen deficiency", "Leaf crinkle")),

    # 7. Groundnut / Peanut (6 classes — merged Tikka Leaf Spot)
    _healthy("Groundnut___Healthy", "Groundnut (Peanut)", "Clean green groundnut leaflets free of tikka spots, rust pustules, or chlorosis"),
    _unhealthy("Groundnut___Alternaria_Leaf_Spot", "Groundnut (Peanut)", "Alternaria Leaf Spot", "Possible Groundnut Alternaria leaf spot (Alternaria alternata)", ("disease", "fungal"), ("Irregular dark brown necrotic lesions spreading from leaflet tips/margins",), "Dark brown marginal blighting suggests Alternaria infection.", ("Tikka leaf spot", "Rust")),
    _unhealthy("Groundnut___Tikka_Leaf_Spot", "Groundnut (Peanut)", "Tikka Leaf Spot", "Possible Groundnut tikka / Cercospora leaf spot (Early or Late)", ("disease", "fungal"), ("Circular dark brown to black necrotic spots with or without yellow halos",), "Circular dark tikka lesions indicate Cercospora/Phaeoisariopsis leaf spot.", ("Alternaria leaf spot", "Groundnut rust")),
    _unhealthy("Groundnut___Nutrition_Deficiency", "Groundnut (Peanut)", "Nutrition Deficiency", "Possible Groundnut iron / nitrogen nutrient chlorosis", ("nutrient deficiency", "abnormal colouring"), ("Uniform or interveinal yellowing without necrotic fungal spots",), "Chlorotic yellowing without pustules suggests nutrient deficiency.", ("Rosette virus", "Waterlogging stress")),
    _unhealthy("Groundnut___Rosette", "Groundnut (Peanut)", "Rosette Virus", "Possible Groundnut rosette viral disease", ("disease", "viral", "abnormal colouring"), ("Chlorotic mottled, curled, and stunted small leaflets in a rosette pattern",), "Leaf distortion and chlorotic mottling suggest groundnut rosette virus.", ("Nutrient deficiency", "Thrips injury")),
    _unhealthy("Groundnut___Rust", "Groundnut (Peanut)", "Groundnut Rust", "Possible Groundnut rust (Puccinia arachidis)", ("disease", "fungal"), ("Raised reddish-brown pustules clustered on the leaflet surface",), "Orange-brown erupting pustules indicate Puccinia rust.", ("Tikka leaf spot", "Alternaria leaf spot")),

    # 8. Onion (4 classes)
    _healthy("Onion___Healthy", "Onion", "Healthy tubular green onion leaves without purple blotches or blight"),
    _unhealthy("Onion___Iris_Yellow_Virus", "Onion", "Iris Yellow Spot Virus", "Possible Onion Iris yellow spot virus (IYSV)", ("disease", "viral", "abnormal colouring"), ("Straw-colored diamond- or spindle-shaped chlorotic lesions on leaves",), "Diamond-shaped straw lesions suggest thrips-transmitted IYSV.", ("Stemphylium blight", "Thrips feeding")),
    _unhealthy("Onion___Purple_Blotch", "Onion", "Purple Blotch", "Possible Onion purple blotch (Alternaria porri)", ("disease", "fungal"), ("Sunken elliptical lesions with purple centers and yellow-brown margins",), "Purplish zonate lesions on tubular leaves indicate Alternaria porri.", ("Stemphylium blight", "Downy mildew")),
    _unhealthy("Onion___Stemphylium_Blight", "Onion", "Stemphylium / Colletotrichum Blight", "Possible Onion Stemphylium / Colletotrichum leaf blight", ("disease", "fungal"), ("Yellow-tan elongated water-soaked lesions and tip dieback",), "Tip blighting and tan necrotic streaks suggest fungal blight.", ("Purple blotch", "Iris yellow spot virus")),

    # 9. Turmeric (5 classes)
    _healthy("Turmeric___Healthy", "Turmeric", "Healthy broad green turmeric leaf blade without blotches or insect feeding"),
    _unhealthy("Turmeric___Aphids", "Turmeric", "Aphid Infestation", "Possible Turmeric aphid infestation", ("pest damage", "abnormal colouring"), ("Curling, yellowing, and clusters of aphids or honeydew on foliage",), "Leaf distortion and sap-sucking clusters indicate aphid infestation.", ("Leaf blotch", "Mite damage")),
    _unhealthy("Turmeric___Dry_Leaf", "Turmeric", "Dry Leaf / Scorch", "Possible Turmeric leaf drying / senescence", ("environmental stress", "physical damage"), ("Dry brownish-tan desiccated leaf blade and necrotic margins",), "Widespread leaf drying may indicate moisture stress or rhizome stress.", ("Leaf blotch", "Rhizome rot")),
    _unhealthy("Turmeric___Leaf_Blotch", "Turmeric", "Leaf Blotch", "Possible Turmeric leaf blotch (Taphrina maculans)", ("disease", "fungal"), ("Numerous discrete oval reddish-brown blotches with bright yellow halos on smaller monocot blade",), "Dense reddish-brown blotches with yellow halos indicate Taphrina maculans.", ("Turmeric leaf spot", "Nutrient scorch")),
    _unhealthy("Turmeric___Leaf_Spot", "Turmeric", "Leaf Spot", "Possible Turmeric Colletotrichum leaf spot (Colletotrichum capsici)", ("disease", "fungal"), ("Elliptical brown spots with pale gray centers and bright yellow halos",), "Zonate gray-centered elliptical lesions indicate Colletotrichum leaf spot.", ("Turmeric leaf blotch", "Bacterial blight")),

    # 10. Finger Millet / Ragi / Nachni (7 classes)
    _healthy("Finger_Millet___Healthy", "Finger Millet (Ragi)", "Healthy green finger millet leaves free of blast, rust, or downy mildew"),
    _unhealthy("Finger_Millet___Blast", "Finger Millet (Ragi)", "Blast", "Possible Finger millet blast (Pyricularia grisea)", ("disease", "fungal"), ("Spindle-shaped lesions with grayish centers and brown margins",), "Spindle lesions on millet foliage indicate Pyricularia blast.", ("Cercospora leaf spot", "Leaf blight")),
    _unhealthy("Finger_Millet___Downy_Mildew", "Finger Millet (Ragi)", "Downy Mildew", "Possible Finger millet downy mildew (Sclerophthora macrospora)", ("disease", "fungal", "abnormal colouring"), ("Pale yellow chlorotic streaking and twisted deformed leaves",), "Chlorotic streaking and leaf proliferation suggest downy mildew.", ("Mottle virus", "Nitrogen deficiency")),
    _unhealthy("Finger_Millet___Mottle", "Finger Millet (Ragi)", "Mottle Virus", "Possible Finger millet mottle viral disease", ("disease", "viral", "abnormal colouring"), ("Light-green and yellow mottling across narrow millet leaf blades",), "Systemic chlorotic mottling indicates viral infection.", ("Downy mildew", "Nutrient chlorosis")),
    _unhealthy("Finger_Millet___Rust", "Finger Millet (Ragi)", "Rust", "Possible Finger millet rust (Uromyces eragrostidis)", ("disease", "fungal"), ("Small dark brown to reddish-brown rust pustules on the leaf blade",), "Raised brown uredinial pustules suggest millet rust.", ("Finger millet blast", "Leaf spot")),
    _unhealthy("Finger_Millet___Smut", "Finger Millet (Ragi)", "Smut", "Possible Finger millet smut (Melanopsichium eleusinis)", ("disease", "fungal"), ("Dark sooty galls or blackened spore-filled tissue",), "Blackened spore masses indicate fungal smut infection.", ("Ergot", "Head mold")),
    _unhealthy("Finger_Millet___Wilt", "Finger Millet (Ragi)", "Wilt", "Possible Finger millet wilt / foot rot", ("disease", "fungal"), ("Drooping, yellowing, and drying foliage from vascular wilt",), "Systemic wilting suggests soil-borne fungal root or wilt infection.", ("Drought stress", "Stem borer")),

    # 11. Pomegranate (7 classes)
    _healthy("Pomegranate___Healthy", "Pomegranate", "Healthy green pomegranate leaves/fruit free of bacterial blight or anthracnose"),
    _unhealthy("Pomegranate___Alternaria_Blight", "Pomegranate", "Alternaria Blight", "Possible Pomegranate Alternaria spot (Alternaria alternata)", ("disease", "fungal"), ("Dark brown to black concentric spots on pomegranate tissue",), "Dark necrotic spots indicate Alternaria fungal infection.", ("Anthracnose", "Bacterial blight")),
    _unhealthy("Pomegranate___Anthracnose", "Pomegranate", "Anthracnose", "Possible Pomegranate anthracnose (Colletotrichum gloeosporioides)", ("disease", "fungal"), ("Dark brown to black sunken lesions with irregular halos",), "Sunken dark lesions indicate Colletotrichum anthracnose.", ("Bacterial blight (Telya)", "Alternaria blight")),
    _unhealthy("Pomegranate___Bacterial_Blight", "Pomegranate", "Bacterial Blight (Telya)", "Possible Pomegranate bacterial blight / Telya (Xanthomonas axonopodis)", ("disease", "bacterial"), ("Water-soaked oily dark brown to black spots with yellow halos and cracking",), "Oily dark lesions suggest Xanthomonas bacterial blight (Telya).", ("Anthracnose", "Cercospora spot")),
    _unhealthy("Pomegranate___Cercospora_Spot", "Pomegranate", "Cercospora Spot", "Possible Pomegranate Cercospora spot (Cercospora punicae)", ("disease", "fungal"), ("Circular dark brown spots with reddish borders and pale centers",), "Small circular dark spots indicate Cercospora fungal infection.", ("Anthracnose", "Bacterial blight")),
    _unhealthy("Pomegranate___Fruit_Borer", "Pomegranate", "Fruit Borer (Carob Moth)", "Possible Pomegranate fruit borer / Ectomyelois damage", ("pest damage", "physical damage"), ("Bore holes, frass, and internal rotting on pomegranate fruit",), "Entry holes and larval frass indicate borer pest injury.", ("Bacterial blight", "Sunburn")),
    _unhealthy("Pomegranate___Sunburn", "Pomegranate", "Sunburn / Sunscald", "Possible Pomegranate sunburn / solar injury", ("environmental stress", "physical damage"), ("Dry bleached brown-tan leathery patches on exposed surface",), "Exposed bleached necrosis suggests high-solar heat sunburn.", ("Anthracnose", "Alternaria blight")),

    # 12. Mango (8 classes)
    _healthy("Mango___Healthy", "Mango", "Glossy green mango leaf free of anthracnose, canker, galls, or powdery mildew"),
    _unhealthy("Mango___Anthracnose", "Mango", "Anthracnose", "Possible Mango anthracnose (Colletotrichum gloeosporioides)", ("disease", "fungal"), ("Flat or sunken dark brown to black necrotic blotches with yellow halos",), "Flat/sunken dark leaf blotches suggest Colletotrichum anthracnose rather than 3D galls.", ("Bacterial canker", "Die back")),
    _unhealthy("Mango___Bacterial_Canker", "Mango", "Bacterial Canker", "Possible Mango bacterial canker (Xanthomonas citri)", ("disease", "bacterial"), ("Angular dark brown water-soaked lesions surrounded by yellow halos",), "Angular vein-limited spots with yellow halos suggest bacterial canker.", ("Mango anthracnose", "Phoma blight")),
    _unhealthy("Mango___Cutting_Weevil", "Mango", "Cutting Weevil Damage", "Possible Mango leaf-cutting weevil damage (Deporaus marginatus)", ("pest damage", "physical damage"), ("Cleanly severed leaf blades cut straight across the midrib",), "Straight scissor-like cuts across young leaves indicate cutting weevil.", ("Caterpillar feeding", "Mechanical tear")),
    _unhealthy("Mango___Die_Back", "Mango", "Die Back", "Possible Mango dieback (Lasiodiplodia theobromae)", ("disease", "fungal"), ("Browning and drying spreading backward from leaf tips and margins",), "Tip-to-base browning and necrosis suggest fungal dieback.", ("Anthracnose", "Salt burn")),
    _unhealthy("Mango___Gall_Midge", "Mango", "Gall Midge", "Possible Mango leaf gall midge infestation (Procontarinia matteiana)", ("pest damage", "disease"), ("Raised 3D dome-shaped wart-like blisters/galls studded across the leaf blade",), "Raised 3D dome-shaped warts indicate gall midge oviposition rather than flat necrosis.", ("Anthracnose", "Scab")),
    _unhealthy("Mango___Powdery_Mildew", "Mango", "Powdery Mildew", "Possible Mango powdery mildew (Oidium mangiferae)", ("disease", "fungal"), ("White powdery fungal coating across the leaf surface",), "Superficial white powdery growth indicates Oidium mangiferae.", ("Sooty mould", "Spray residue")),
    _unhealthy("Mango___Sooty_Mould", "Mango", "Sooty Mould", "Possible Mango sooty mould (Capnodium spp.)", ("disease", "fungal"), ("Black velvety soot-like fungal film coating the upper leaf surface",), "Superficial black sooty coating develops on sap-sucker honeydew.", ("Anthracnose", "Dust/soot deposit")),

    # 13. Grape (7 classes)
    _healthy("Grape___Healthy", "Grape", "Healthy lobed green grape leaf free of mildew, black rot, or tiger-striping"),
    _unhealthy("Grape___Bacterial_Leaf_Spot", "Grape", "Bacterial Leaf Spot", "Possible Grape bacterial leaf spot (Xanthomonas / Pseudomonas)", ("disease", "bacterial"), ("Small angular dark brown spots often surrounded by chlorotic borders",), "Angular necrotic spotting suggests bacterial leaf spot.", ("Grape black rot", "Isariopsis leaf spot")),
    _unhealthy("Grape___Black_Rot", "Grape", "Black Rot", "Possible Grape black rot (Guignardia bidwellii)", ("disease", "fungal"), ("Reddish-brown circular lesions with dark borders and tiny black pycnidia",), "Bordered reddish-brown lesions indicate Guignardia black rot.", ("Isariopsis leaf spot", "Downy mildew")),
    _unhealthy("Grape___Downy_Mildew", "Grape", "Downy Mildew", "Possible Grape downy mildew (Plasmopara viticola)", ("disease", "fungal", "abnormal colouring"), ("Yellowish oil-spot patches on upper surface or whitish downy growth",), "Translucent yellow oil spots indicate Plasmopara downy mildew.", ("Powdery mildew", "Esca")),
    _unhealthy("Grape___Esca", "Grape", "Esca (Black Measles)", "Possible Grape Esca / Black Measles", ("disease", "fungal", "abnormal colouring"), ("Interveinal chlorotic and reddish-brown tiger-stripe necrosis",), "Tiger-stripe interveinal scorching suggests Esca complex.", ("Magnesium deficiency", "Downy mildew")),
    _unhealthy("Grape___Leaf_Blight", "Grape", "Leaf blight (Isariopsis Leaf Spot)", "Possible Grape leaf blight / Isariopsis leaf spot", ("disease", "fungal"), ("Irregular dark brown to dull red coalescing necrotic patches",), "Irregular dark patches indicate Isariopsis fungal blight.", ("Grape black rot", "Downy mildew")),
    _unhealthy("Grape___Powdery_Mildew", "Grape", "Powdery Mildew", "Possible Grape powdery mildew (Erysiphe necator)", ("disease", "fungal"), ("Dusty grayish-white powdery fungal colonies across leaf surface",), "Powdery white surface mycelium indicates Erysiphe necator.", ("Downy mildew", "Spray residue")),

    # 14. Citrus / Orange / Mosambi (6 classes)
    _healthy("Citrus___Healthy", "Citrus (Orange/Mosambi)", "Healthy glossy green citrus leaf free of canker, greening, or black spot"),
    _unhealthy("Citrus___Black_Spot", "Citrus (Orange/Mosambi)", "Black Spot", "Possible Citrus black spot (Phyllosticta citricarpa)", ("disease", "fungal"), ("Small dark sunken brown-black spots with light gray centers",), "Sunken dark lesions indicate fungal black spot.", ("Citrus canker", "Melanose")),
    _unhealthy("Citrus___Canker", "Citrus (Orange/Mosambi)", "Citrus Canker", "Possible Citrus canker (Xanthomonas citri)", ("disease", "bacterial"), ("Raised corky tan-brown crater-like lesions surrounded by yellow halos",), "Raised corky haloed lesions are characteristic of citrus canker.", ("Citrus scab", "Melanose")),
    _unhealthy("Citrus___Greening", "Citrus (Orange/Mosambi)", "Huanglongbing (Citrus Greening)", "Possible Citrus greening / Huanglongbing (HLB)", ("disease", "bacterial", "abnormal colouring"), ("Asymmetrical blotchy yellow mottling across leaf veins",), "Asymmetric blotchy mottle suggests vascular HLB bacterial infection.", ("Zinc deficiency", "Magnesium deficiency")),
    _unhealthy("Citrus___Melanose", "Citrus (Orange/Mosambi)", "Melanose", "Possible Citrus melanose (Diaporthe citri)", ("disease", "fungal"), ("Tiny scattered dark brown raised sandpaper-like specks",), "Fine dark raised pustular specks suggest Diaporthe melanose.", ("Citrus scab", "Rust mite")),
    _unhealthy("Citrus___Scab", "Citrus (Orange/Mosambi)", "Citrus Scab", "Possible Citrus scab (Elsinoe fawcettii)", ("disease", "fungal"), ("Irregular warty corky tan-gray scabs distorting the leaf",), "Warty corky outgrowths indicate fungal citrus scab.", ("Citrus canker", "Melanose")),

    # 15. Banana (3 classes)
    _healthy("Banana___Healthy", "Banana", "Healthy broad green banana leaf free of Sigatoka streaks or Xanthomonas wilt"),
    _unhealthy("Banana___Sigatoka", "Banana", "Sigatoka Leaf Spot", "Possible Banana Sigatoka leaf spot (Pseudocercospora spp.)", ("disease", "fungal"), ("Parallel reddish-brown streaks coalescing into dark necrotic blotches on large monocot blade",), "Parallel vein streaks on large banana leaves indicate Sigatoka disease.", ("Cordana leaf spot", "Xanthomonas wilt")),
    _unhealthy("Banana___Xanthomonas_Wilt", "Banana", "Xanthomonas Wilt", "Possible Banana Xanthomonas wilt (BXW)", ("disease", "bacterial"), ("Yellowing, browning, and margin-to-center collapse along the large blade",), "Rapid yellowing and margin-inward collapse indicate Xanthomonas wilt.", ("Panama wilt", "Sigatoka leaf spot")),

    # 16. Guava (5 classes)
    _healthy("Guava___Healthy", "Guava", "Healthy green guava leaf/fruit free of red rust, scab, or Phytophthora"),
    _unhealthy("Guava___Phytophthora", "Guava", "Phytophthora Blight / Rot", "Possible Guava Phytophthora blight / fruit rot", ("disease", "fungal"), ("Water-soaked dark brown spreading blotches with whitish mold edge",), "Rapid water-soaked necrotic blotches suggest Phytophthora.", ("Anthracnose", "Styler end rot")),
    _unhealthy("Guava___Red_Rust", "Guava", "Red Rust (Algal Spot)", "Possible Guava algal red rust (Cephaleuros virescens)", ("disease", "fungal"), ("Velvety circular orange-red to rust-brown spots on upper leaf surface",), "Raised circular rusty-red velvety colonies indicate Cephaleuros algal rust.", ("Guava scab", "Cercospora spot")),
    _unhealthy("Guava___Scab", "Guava", "Guava Scab", "Possible Guava scab (Pestalotia / Elsinoe)", ("disease", "fungal"), ("Corky raised brown scabby lesions across the surface",), "Corky scabby lesions indicate fungal guava scab.", ("Guava canker", "Red rust")),
    _unhealthy("Guava___Styler_End_Rot", "Guava", "Styler End Rot", "Possible Guava styler end rot (Phomopsis psidii)", ("disease", "fungal"), ("Dark brown soft-to-dry discoloration starting from the blossom end",), "Apical brown rot spreading inward indicates styler end rot.", ("Phytophthora rot", "Anthracnose")),

    # 17. Tomato (10 classes)
    _healthy("Tomato___Healthy", "Tomato", "Uniform green tomato leaflet without spots, curling, or mottling"),
    _unhealthy("Tomato___Bacterial_Spot", "Tomato", "Bacterial Spot", "Possible Tomato bacterial spot (Xanthomonas spp.)", ("disease", "bacterial"), ("Small dark brown to black water-soaked circular spots with halos",), "Small dark clustered spots suggest bacterial infection.", ("Septoria leaf spot", "Bacterial speck")),
    _unhealthy("Tomato___Early_Blight", "Tomato", "Early Blight", "Possible Tomato early blight (Alternaria solani)", ("disease", "fungal"), ("Dark brown necrotic lesions showing concentric target-like rings and yellow halos",), "Concentric target lesions are indicative of Alternaria solani.", ("Tomato target spot", "Septoria leaf spot")),
    _unhealthy("Tomato___Late_Blight", "Tomato", "Late Blight", "Possible Tomato late blight (Phytophthora infestans)", ("disease", "fungal"), ("Large irregular greenish-black water-soaked lesions along margins",), "Rapid irregular water-soaked lesions indicate late blight.", ("Tomato early blight", "Gray mold")),
    _unhealthy("Tomato___Leaf_Mold", "Tomato", "Leaf Mold", "Possible Tomato leaf mold (Passalora fulva)", ("disease", "fungal"), ("Pale greenish-yellow patches on upper surface with velvety olive mold",), "Yellow patches with velvety mold suggest Passalora fulva.", ("Powdery mildew", "Early blight")),
    _unhealthy("Tomato___Septoria_Leaf_Spot", "Tomato", "Septoria Leaf Spot", "Possible Tomato Septoria leaf spot (Septoria lycopersici)", ("disease", "fungal"), ("Numerous small circular spots with gray-tan centers and dark borders",), "Dense small gray-centered circular spots suggest Septoria lycopersici.", ("Tomato bacterial spot", "Early blight")),
    _unhealthy("Tomato___Spider_Mites", "Tomato", "Spider Mites (Two-spotted spider mite)", "Possible Two-spotted spider mite infestation (Tetranychus urticae)", ("pest damage", "abnormal colouring"), ("Fine yellow-white stippling and bronzing across the leaflet",), "Fine stippling and bronzing suggest mite sap-feeding damage.", ("Nutrient deficiency", "Thrips damage")),
    _unhealthy("Tomato___Target_Spot", "Tomato", "Target Spot", "Possible Tomato target spot (Corynespora cassiicola)", ("disease", "fungal"), ("Brown circular lesions with light centers and faint concentric rings",), "Zonate brown lesions suggest Corynespora target spot.", ("Tomato early blight", "Septoria leaf spot")),
    _unhealthy("Tomato___Yellow_Leaf_Curl_Virus", "Tomato", "Tomato Yellow Leaf Curl Virus", "Possible Tomato Yellow Leaf Curl Virus (TYLCV)", ("disease", "viral", "abnormal colouring"), ("Upward cupping of leaflet margins with interveinal and marginal yellowing",), "Upward leaf curl and yellowing suggest whitefly-transmitted TYLCV.", ("Herbicide injury", "Magnesium deficiency")),
    _unhealthy("Tomato___Mosaic_Virus", "Tomato", "Tomato Mosaic Virus", "Possible Tomato mosaic virus (ToMV)", ("disease", "viral", "abnormal colouring"), ("Mottled light-green and dark-green mosaic pattern with slight distortion",), "Light/dark green mottling suggests viral mosaic infection.", ("Tobacco mosaic virus", "Nutrient chlorosis")),

    # 18. Potato (8 classes)
    _healthy("Potato___Healthy", "Potato", "Uniformly green potato leaflet without necrotic rings, blight, or virus mottling"),
    _unhealthy("Potato___Bacterial_Disease", "Potato", "Bacterial Disease / Wilt", "Possible Potato bacterial leaf spot or brown rot", ("disease", "bacterial"), ("Dark water-soaked necrotic spots or wilting leaflets",), "Water-soaked bacterial lesions or wilt indicate bacterial infection.", ("Potato late blight", "Fungal blight")),
    _unhealthy("Potato___Early_Blight", "Potato", "Early Blight", "Possible Potato early blight (Alternaria solani)", ("disease", "fungal"), ("Dark brown lesions with characteristic concentric target-board rings",), "Concentric ring necrosis is consistent with Alternaria solani.", ("Potato late blight", "Septoria leaf spot")),
    _unhealthy("Potato___Fungal_Blight", "Potato", "Fungal Leaf Spot / Blight", "Possible Potato fungal leaf blight", ("disease", "fungal"), ("Brown to dark necrotic foliar spots and spreading fungal lesions",), "Necrotic fungal blotches indicate fungal foliar disease.", ("Early blight", "Late blight")),
    _unhealthy("Potato___Late_Blight", "Potato", "Late Blight (Phytophthora)", "Possible Potato late blight (Phytophthora infestans)", ("disease", "fungal"), ("Large irregular dark brown to black water-soaked blotches",), "Expanding water-soaked blotches indicate oomycete late blight.", ("Potato early blight", "Gray mold")),
    _unhealthy("Potato___Nematode_Damage", "Potato", "Nematode Damage", "Possible Potato cyst / root-knot nematode stress", ("pest damage", "abnormal colouring"), ("Stunted yellowing foliage with patchy marginal scorching",), "Stunted chlorotic foliage may reflect root nematode damage.", ("Nutrient deficiency", "Verticillium wilt")),
    _unhealthy("Potato___Pest_Damage", "Potato", "Insect / Pest Damage", "Possible Potato beetle / caterpillar chewing injury", ("pest damage", "physical damage"), ("Chewed leaf holes, missing margins, or insect feeding scars",), "Defoliation holes indicate foliar insect pest feeding.", ("Hail damage", "Flea beetle")),
    _unhealthy("Potato___Viral_Disease", "Potato", "Viral Disease (PVY / Leafroll)", "Possible Potato viral mosaic or leafroll", ("disease", "viral", "abnormal colouring"), ("Mosaic mottling, crinkling, or upward rolling of potato leaflets",), "Foliar mottling and leaf rolling suggest potato virus infection.", ("Nutrient deficiency", "Herbicide injury")),

    # 19. Corn / Maize (4 classes)
    _healthy("Corn___Healthy", "Corn (Maize)", "Uniformly green maize blade without rust pustules or necrotic streaks"),
    _unhealthy("Corn___Gray_Leaf_Spot", "Corn (Maize)", "Gray Leaf Spot (Cercospora)", "Possible Maize gray leaf spot (Cercospora zeae-maydis)", ("disease", "fungal"), ("Rectangular tan to gray lesions bounded by parallel leaf veins",), "Vein-delimited rectangular lesions suggest Cercospora infection.", ("Northern corn leaf blight", "Southern leaf blight")),
    _unhealthy("Corn___Common_Rust", "Corn (Maize)", "Common Rust", "Possible Maize common rust (Puccinia sorghi)", ("disease", "fungal"), ("Small elongated cinnamon-brown pustules scattered across the leaf",), "Reddish-brown pustules are consistent with Puccinia rust infection.", ("Southern rust", "Gray leaf spot")),
    _unhealthy("Corn___Northern_Leaf_Blight", "Corn (Maize)", "Northern Leaf Blight", "Possible Northern corn leaf blight (Exserohilum turcicum)", ("disease", "fungal"), ("Long elliptical cigar-shaped grayish-green to tan lesions",), "Cigar-shaped necrotic lesions indicate Northern leaf blight.", ("Gray leaf spot", "Goss's wilt")),

    # 20. Eggplant / Brinjal (8 classes)
    _healthy("Eggplant___Healthy", "Eggplant (Brinjal)", "Healthy broad green brinjal leaf without aphids, flea beetle holes, or blight"),
    _unhealthy("Eggplant___Aphids", "Eggplant (Brinjal)", "Aphid Infestation", "Possible Brinjal aphid infestation", ("pest damage", "abnormal colouring"), ("Curling leaves with clustered aphids or chlorotic feeding distortion",), "Leaf puckering and sap-feeding indicate aphid infestation.", ("Whitefly", "Mosaic virus")),
    _unhealthy("Eggplant___Cercospora_Leaf_Spot", "Eggplant (Brinjal)", "Cercospora Leaf Spot", "Possible Brinjal Cercospora leaf spot (Cercospora melongenae)", ("disease", "fungal"), ("Circular to irregular brown-gray spots with yellow halos",), "Zonate chlorotic-haloed spots suggest Cercospora infection.", ("Alternaria leaf spot", "Phytophthora blight")),
    _unhealthy("Eggplant___Flea_Beetles", "Eggplant (Brinjal)", "Flea Beetle Damage", "Possible Brinjal flea beetle shot-hole feeding", ("pest damage", "physical damage"), ("Numerous tiny round shot-hole perforations across the leaf blade",), "Dense small shot-holes indicate adult flea beetle feeding.", ("Epilachna beetle", "Bacterial spot")),
    _unhealthy("Eggplant___Leaf_Wilt", "Eggplant (Brinjal)", "Leaf Wilt", "Possible Brinjal bacterial / Verticillium wilt", ("disease", "bacterial"), ("Drooping, flaccid, and yellowing wilted leaf lamina",), "Foliar wilting suggests vascular bacterial or fungal wilt.", ("Fusarium wilt", "Water stress")),
    _unhealthy("Eggplant___Phytophthora_Blight", "Eggplant (Brinjal)", "Phytophthora Blight", "Possible Brinjal Phytophthora blight (Phytophthora nicotianae)", ("disease", "fungal"), ("Large dark brown water-soaked necrotic blotches across foliage",), "Rapidly expanding dark blotches suggest Phytophthora blight.", ("Alternaria blight", "Cercospora leaf spot")),
    _unhealthy("Eggplant___Powdery_Mildew", "Eggplant (Brinjal)", "Powdery Mildew", "Possible Brinjal powdery mildew (Leveillula taurica)", ("disease", "fungal"), ("White powdery fungal patches on leaf surfaces with mild chlorosis",), "Powdery white patches indicate powdery mildew infection.", ("Downy mildew", "Mealybug")),
    _unhealthy("Eggplant___Tobacco_Mosaic_Virus", "Eggplant (Brinjal)", "Tobacco Mosaic Virus", "Possible Brinjal mosaic virus (TMV)", ("disease", "viral", "abnormal colouring"), ("Mottled light- and dark-green mosaic patterning with leaf distortion",), "Systemic mosaic mottling suggests viral TMV infection.", ("Little leaf phytoplasma", "Nutrient chlorosis")),

    # 21. Chilli (6 classes)
    _healthy("Chilli___Healthy", "Chilli", "Healthy green chilli leaves free of leaf curl, frog-eye spots, or mildew"),
    _unhealthy("Chilli___Anthracnose", "Chilli", "Anthracnose", "Possible Chilli anthracnose / dieback (Colletotrichum capsici)", ("disease", "fungal"), ("Dark brown sunken necrotic spots with concentric rings or tip dieback",), "Sunken zonate lesions indicate Colletotrichum anthracnose.", ("Cercospora leaf spot", "Bacterial spot")),
    _unhealthy("Chilli___Cercospora_Leaf_Spot", "Chilli", "Cercospora (Frog-Eye) Leaf Spot", "Possible Chilli Cercospora frog-eye leaf spot (Cercospora capsici)", ("disease", "fungal"), ("Circular spots with light gray centers and dark brown borders",), "White-gray centered frog-eye spots indicate Cercospora capsici.", ("Bacterial leaf spot", "Anthracnose")),
    _unhealthy("Chilli___Leaf_Curl_Virus", "Chilli", "Chilli Leaf Curl Virus", "Possible Chilli leaf curl viral disease (ChiLCV)", ("disease", "viral", "abnormal colouring"), ("Severe upward curling, puckering, and vein yellowing of small leaves",), "Upward boat-like curling and stunting indicate whitefly/thrips leaf curl.", ("Mite damage", "Thrips injury")),
    _unhealthy("Chilli___Powdery_Mildew", "Chilli", "Powdery Mildew", "Possible Chilli powdery mildew (Leveillula taurica)", ("disease", "fungal"), ("Powdery white fungal patches with yellow blotches on leaf surface",), "Powdery white coating indicates Leveillula taurica mildew.", ("Cercospora leaf spot", "Thrips bronzing")),
    _unhealthy("Chilli___Worm_Damage", "Chilli", "Caterpillar / Worm Damage", "Possible Chilli caterpillar / armyworm feeding injury", ("pest damage", "physical damage"), ("Chewed leaf margins, irregular holes, or visible larval damage",), "Ragged defoliation indicates caterpillar feeding.", ("Flea beetle", "Mechanical tear")),

    # 22. Cowpea (6 classes)
    _healthy("Cowpea___Healthy", "Cowpea (Chavli)", "Healthy green cowpea trifoliate leaf without mosaic, rust, or blight"),
    _unhealthy("Cowpea___Bacterial_Wilt", "Cowpea (Chavli)", "Bacterial Wilt", "Possible Cowpea bacterial wilt / blight", ("disease", "bacterial"), ("Water-soaked necrotic blotches and wilting leaf margins",), "Water-soaked blighting and wilt indicate bacterial infection.", ("Fusarium wilt", "Septoria leaf spot")),
    _unhealthy("Cowpea___Blight", "Cowpea (Chavli)", "Leaf Blight", "Possible Cowpea bacterial or web blight", ("disease", "fungal"), ("Irregular tan-brown necrotic blight patches across leaflets",), "Rapid spreading necrotic blotches indicate foliar blight.", ("Bacterial wilt", "Septoria leaf spot")),
    _unhealthy("Cowpea___Mosaic_Virus", "Cowpea (Chavli)", "Mosaic Virus", "Possible Cowpea mosaic viral disease", ("disease", "viral", "abnormal colouring"), ("Yellow-green mosaic mottling and puckered deformed leaflets",), "Mottling and distortion indicate aphid-borne cowpea mosaic virus.", ("Yellow mosaic", "Nitrogen deficiency")),
    _unhealthy("Cowpea___Rust", "Cowpea (Chavli)", "Rust", "Possible Cowpea rust (Uromyces vignae)", ("disease", "fungal"), ("Small reddish-brown rust pustules with pale halos on leaflets",), "Erupting reddish-brown pustules confirm fungal rust.", ("Septoria leaf spot", "Bacterial blight")),
    _unhealthy("Cowpea___Septoria_Leaf_Spot", "Cowpea (Chavli)", "Septoria Leaf Spot", "Possible Cowpea Septoria leaf spot (Septoria vignae)", ("disease", "fungal"), ("Numerous small circular to angular dark brown leaf spots",), "Clustered small brown spots suggest Septoria infection.", ("Cercospora leaf spot", "Cowpea rust")),

    # 23. Okra / Bhindi (6 classes)
    _healthy("Okra___Healthy", "Okra (Bhindi)", "Healthy green lobed okra leaf free of yellow vein mosaic, mildew, or spots"),
    _unhealthy("Okra___Alternaria_Leaf_Spot", "Okra (Bhindi)", "Alternaria Leaf Spot", "Possible Okra Alternaria leaf spot (Alternaria hibiscinum)", ("disease", "fungal"), ("Dark brown circular to irregular lesions with faint concentric rings",), "Concentric brown lesions suggest Alternaria infection.", ("Cercospora leaf spot", "Phyllosticta leaf spot")),
    _unhealthy("Okra___Cercospora_Leaf_Spot", "Okra (Bhindi)", "Cercospora Leaf Spot", "Possible Okra Cercospora leaf spot (Cercospora abelmoschi)", ("disease", "fungal"), ("Sooty dark brown to grayish angular spots across leaf tissue",), "Angular sooty spots suggest Cercospora infection.", ("Alternaria leaf spot", "Downy mildew")),
    _unhealthy("Okra___Downy_Mildew", "Okra (Bhindi)", "Downy Mildew", "Possible Okra downy mildew", ("disease", "fungal", "abnormal colouring"), ("Angular pale yellow patches bounded by veins on the upper leaf",), "Vein-bounded chlorotic patches indicate downy mildew.", ("Cercospora leaf spot", "Yellow vein mosaic")),
    _unhealthy("Okra___Leaf_Curl_Virus", "Okra (Bhindi)", "Yellow Vein / Leaf Curl Virus", "Possible Okra yellow vein mosaic / leaf curl virus", ("disease", "viral", "abnormal colouring"), ("Prominent pale-yellow vein clearing and upward curling without dark tissue necrosis",), "Yellow vein clearing without dark necrosis confirms viral infection.", ("Nutrient chlorosis", "Mite damage")),
    _unhealthy("Okra___Phyllosticta_Leaf_Spot", "Okra (Bhindi)", "Phyllosticta Leaf Spot", "Possible Okra Phyllosticta leaf spot", ("disease", "fungal"), ("Circular tan-gray spots with reddish-purple borders",), "Purple-bordered pale lesions suggest Phyllosticta infection.", ("Cercospora leaf spot", "Alternaria leaf spot")),

    # 24. Papaya (8 classes)
    _healthy("Papaya___Healthy", "Papaya", "Healthy palmately lobed green papaya leaf free of curl, mosaic, or mites"),
    _unhealthy("Papaya___Anthracnose", "Papaya", "Anthracnose", "Possible Papaya anthracnose (Colletotrichum gloeosporioides)", ("disease", "fungal"), ("Brown water-soaked to sunken circular spots across leaf/tissue",), "Dark sunken circular lesions suggest Colletotrichum anthracnose.", ("Bacterial spot", "Alternaria spot")),
    _unhealthy("Papaya___Bacterial_Spot", "Papaya", "Bacterial Spot", "Possible Papaya bacterial leaf spot", ("disease", "bacterial"), ("Small angular water-soaked dark brown spots with yellow halos",), "Angular haloed dark lesions indicate bacterial infection.", ("Papaya anthracnose", "Cercospora spot")),
    _unhealthy("Papaya___Leaf_Curl", "Papaya", "Leaf Curl Virus", "Possible Papaya leaf curl virus (PaLCV)", ("disease", "viral"), ("Severe downward/inward leaf curling, crinkling, and thickened veins",), "Crinkled distorted curling indicates whitefly-transmitted PaLCV.", ("Mite damage", "Herbicide injury")),
    _unhealthy("Papaya___Mealybug", "Papaya", "Mealybug Infestation", "Possible Papaya mealybug infestation (Paracoccus marginatus)", ("pest damage", "disease"), ("White cottony waxy clusters along veins and leaf surfaces with distortion",), "White cottony pest masses confirm mealybug infestation.", ("Powdery mildew", "Whitefly")),
    _unhealthy("Papaya___Mite_Disease", "Papaya", "Mite Damage", "Possible Papaya spider/broad mite damage", ("pest damage", "abnormal colouring"), ("Bronzing, silvery stippling, and stunted distorted young foliage",), "Fine stippling and leathery distortion indicate mite feeding.", ("Leaf curl virus", "Nutrient deficiency")),
    _unhealthy("Papaya___Mosaic", "Papaya", "Papaya Mosaic Virus", "Possible Papaya mosaic virus", ("disease", "viral", "abnormal colouring"), ("Yellow-green mosaic mottling and shoestring narrowing of leaf lobes",), "Mosaic mottling and lobe narrowing suggest viral infection.", ("Papaya ringspot virus", "Nutrient chlorosis")),
    _unhealthy("Papaya___Ring_Spot", "Papaya", "Papaya Ringspot Virus", "Possible Papaya ringspot virus (PRSV)", ("disease", "viral", "abnormal colouring"), ("Pale-yellow circular rings, mottling, and vein clearing without dark tissue death",), "Pale-yellow ring mottling without necrotic spots confirms viral PRSV.", ("Papaya mosaic virus", "Boron deficiency")),

    # 25. Cauliflower (3 classes)
    _healthy("Cauliflower___Healthy", "Cauliflower", "Healthy bluish-green cauliflower leaf free of V-shaped rot or insect holes"),
    _unhealthy("Cauliflower___Black_Rot", "Cauliflower", "Black Rot", "Possible Cauliflower black rot (Xanthomonas campestris)", ("disease", "bacterial"), ("Characteristic yellow V-shaped lesions extending inward from leaf margins with black veins",), "Marginal V-shaped chlorosis with darkened veins confirms black rot.", ("Alternaria leaf spot", "Downy mildew")),
    _unhealthy("Cauliflower___Insect_Hole", "Cauliflower", "Insect / Caterpillar Hole Damage", "Possible Cauliflower diamondback moth / caterpillar feeding", ("pest damage", "physical damage"), ("Irregular chewed holes and windowpane feeding windows in leaves",), "Chewed foliar perforations indicate lepidopteran pest feeding.", ("Slug damage", "Hail injury")),

    # 26. Bell Pepper (2 classes)
    _healthy("Bell_Pepper___Healthy", "Bell Pepper", "Glossy green bell pepper leaf without bacterial spots or chlorosis"),
    _unhealthy("Bell_Pepper___Bacterial_Spot", "Bell Pepper", "Bacterial Spot", "Possible Bell pepper bacterial spot (Xanthomonas campestris)", ("disease", "bacterial"), ("Small dark brown water-soaked lesions surrounded by yellowing halos",), "Water-soaked necrotic spots with halos suggest bacterial spot.", ("Cercospora leaf spot", "Phytophthora blight")),

    # 27. Squash / Cucurbits (1 class)
    _unhealthy("Squash___Powdery_Mildew", "Squash", "Powdery Mildew", "Possible Squash powdery mildew (Podosphaera xanthii)", ("disease", "fungal"), ("Powdery white circular fungal colonies coalescing across the leaf",), "White talcum-like coating indicates powdery mildew fungus.", ("Downy mildew", "Silverleaf")),
]


MAHARASHTRA_CLASSES: dict[str, CropDiseaseEntry] = {e.class_id: e for e in _ENTRIES}


RAW_TO_CANONICAL: dict[tuple[str, str], str | None] = {
    ("plantvillage", "Apple___Apple_scab"): None,
    ("plantvillage", "Apple___Black_rot"): None,
    ("plantvillage", "Apple___Cedar_apple_rust"): None,
    ("plantvillage", "Apple___healthy"): None,
    ("plantvillage", "Blueberry___healthy"): None,
    ("plantvillage", "Cherry_(including_sour)___Powdery_mildew"): None,
    ("plantvillage", "Cherry_(including_sour)___healthy"): None,
    ("plantvillage", "Peach___Bacterial_spot"): None,
    ("plantvillage", "Peach___healthy"): None,
    ("plantvillage", "Raspberry___healthy"): None,
    ("plantvillage", "Strawberry___Leaf_scorch"): None,
    ("plantvillage", "Strawberry___healthy"): None,
    ("plantvillage", "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot"): "Corn___Gray_Leaf_Spot",
    ("plantvillage", "Corn_(maize)___Common_rust_"): "Corn___Common_Rust",
    ("plantvillage", "Corn_(maize)___Northern_Leaf_Blight"): "Corn___Northern_Leaf_Blight",
    ("plantvillage", "Corn_(maize)___healthy"): "Corn___Healthy",
    ("plantvillage", "Grape___Black_rot"): "Grape___Black_Rot",
    ("plantvillage", "Grape___Esca_(Black_Measles)"): "Grape___Esca",
    ("plantvillage", "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)"): "Grape___Leaf_Blight",
    ("plantvillage", "Grape___healthy"): "Grape___Healthy",
    ("plantvillage", "Orange___Haunglongbing_(Citrus_greening)"): "Citrus___Greening",
    ("plantvillage", "Pepper,_bell___Bacterial_spot"): "Bell_Pepper___Bacterial_Spot",
    ("plantvillage", "Pepper,_bell___healthy"): "Bell_Pepper___Healthy",
    ("plantvillage", "Potato___Early_blight"): "Potato___Early_Blight",
    ("plantvillage", "Potato___Late_blight"): "Potato___Late_Blight",
    ("plantvillage", "Potato___healthy"): "Potato___Healthy",
    ("plantvillage", "Soybean___healthy"): "Soybean___Healthy",
    ("plantvillage", "Squash___Powdery_mildew"): "Squash___Powdery_Mildew",
    ("plantvillage", "Tomato___Bacterial_spot"): "Tomato___Bacterial_Spot",
    ("plantvillage", "Tomato___Early_blight"): "Tomato___Early_Blight",
    ("plantvillage", "Tomato___Late_blight"): "Tomato___Late_Blight",
    ("plantvillage", "Tomato___Leaf_Mold"): "Tomato___Leaf_Mold",
    ("plantvillage", "Tomato___Septoria_leaf_spot"): "Tomato___Septoria_Leaf_Spot",
    ("plantvillage", "Tomato___Spider_mites Two-spotted_spider_mite"): "Tomato___Spider_Mites",
    ("plantvillage", "Tomato___Target_Spot"): "Tomato___Target_Spot",
    ("plantvillage", "Tomato___Tomato_Yellow_Leaf_Curl_Virus"): "Tomato___Yellow_Leaf_Curl_Virus",
    ("plantvillage", "Tomato___Tomato_mosaic_virus"): "Tomato___Mosaic_Virus",
    ("plantvillage", "Tomato___healthy"): "Tomato___Healthy",

    ("sugarcane", "Banded Chlorosis"): "Sugarcane___Banded_Chlorosis",
    ("sugarcane", "Brown Spot"): "Sugarcane___Brown_Spot",
    ("sugarcane", "BrownRust"): "Sugarcane___Brown_Rust",
    ("sugarcane", "Dried"): "Sugarcane___Dried",
    ("sugarcane", "Grassy shoot"): "Sugarcane___Grassy_Shoot",
    ("sugarcane", "Healthy"): "Sugarcane___Healthy",
    ("sugarcane", "Pokkah Boeng"): "Sugarcane___Pokkah_Boeng",
    ("sugarcane", "Sett Rot"): "Sugarcane___Sett_Rot",
    ("sugarcane", "Smut"): "Sugarcane___Smut",
    ("sugarcane", "Viral Disease"): "Sugarcane___Viral_Disease",
    ("sugarcane", "Yellow Leaf"): "Sugarcane___Yellow_Leaf",

    ("cotton_1", "Alternaria_Leaf"): "Cotton___Alternaria_Leaf_Spot",
    ("cotton_1", "Bacterial_Blight"): "Cotton___Bacterial_Blight",
    ("cotton_1", "Fusarium_Wilt"): "Cotton___Fusarium_Wilt",
    ("cotton_1", "Healthy_Leaf"): "Cotton___Healthy",
    ("cotton_1", "Verticillium_Wilt"): "Cotton___Verticillium_Wilt",
    ("cotton_2", "Bacterial Blight"): "Cotton___Bacterial_Blight",
    ("cotton_2", "Curl Virus"): "Cotton___Leaf_Curl_Virus",
    ("cotton_2", "Healthy Leaf"): "Cotton___Healthy",
    ("cotton_2", "Herbicide Growth Damage"): "Cotton___Herbicide_Injury",
    ("cotton_2", "Leaf Hopper Jassids"): "Cotton___Leafhopper_Damage",
    ("cotton_2", "Leaf Redding"): "Cotton___Leaf_Reddening",
    ("cotton_2", "Leaf Variegation"): "Cotton___Leaf_Variegation",

    ("rice_india", "Bacterialblight"): "Rice___Bacterial_Blight",
    ("rice_india", "Blast"): "Rice___Blast",
    ("rice_india", "Brownspot"): "Rice___Brown_Spot",
    ("rice_india", "Tungro"): "Rice___Tungro",
    ("rice_dhan", "Brown Spot"): "Rice___Brown_Spot",
    ("rice_dhan", "Browon Spot"): "Rice___Brown_Spot",
    ("rice_dhan", "Leaf Scaled"): "Rice___Leaf_Scald",
    ("rice_dhan", "Rice Blast"): "Rice___Blast",
    ("rice_dhan", "Rice Tungro"): "Rice___Tungro",
    ("rice_dhan", "Rice Turgro"): "Rice___Tungro",
    ("rice_dhan", "Shath Blight"): "Rice___Sheath_Blight",
    ("rice_dhan", "Sheath Blight"): "Rice___Sheath_Blight",
    ("rice_bd", "Healthy"): "Rice___Healthy",
    ("rice_bd", "Insect"): "Rice___Insect_Damage",
    ("rice_bd", "Leaf Scald"): "Rice___Leaf_Scald",
    ("rice_bd", "Rice"): None,
    ("rice_bd", "Rice Blast"): "Rice___Blast",
    ("rice_bd", "Rice Leaffolder"): "Rice___Leaf_Folder",
    ("rice_bd", "Rice Stripes"): "Rice___Stripe_Disease",
    ("rice_bd", "Rice Tungro"): "Rice___Tungro",

    ("soybean", "Bacterial leaf Blight"): "Soybean___Bacterial_Blight",
    ("soybean", "Dry_leaf"): "Soybean___Dry_Leaf",
    ("soybean", "Healthy"): "Soybean___Healthy",
    ("soybean", "Root_images"): None,
    ("soybean", "Septoria_Brown_Spot"): "Soybean___Septoria_Brown_Spot",
    ("soybean", "Vein Necrosis"): "Soybean___Vein_Necrosis",

    ("blackgram_1", "anthracnose"): "Blackgram___Anthracnose",
    ("blackgram_1", "healthy"): "Blackgram___Healthy",
    ("blackgram_1", "leaf_crinckle"): "Blackgram___Leaf_Crinkle",
    ("blackgram_1", "powdery_mildew"): "Blackgram___Powdery_Mildew",
    ("blackgram_1", "yellow_mosaic"): "Blackgram___Yellow_Mosaic",
    ("blackgram_2", "Cercospora leaf spot"): "Blackgram___Cercospora_Leaf_Spot",
    ("blackgram_2", "Healthy"): "Blackgram___Healthy",
    ("blackgram_2", "Insect"): "Blackgram___Insect_Damage",
    ("blackgram_2", "Leaf Crinkle"): "Blackgram___Leaf_Crinkle",
    ("blackgram_2", "Yellow Mosaic"): "Blackgram___Yellow_Mosaic",

    # Merged Tikka leaf spot (Early/Late/Tikka) for clean Groundnut classification
    ("groundnut_1", "ALTERNARIA LEAF SPOT"): "Groundnut___Alternaria_Leaf_Spot",
    ("groundnut_1", "HEALTHY"): "Groundnut___Healthy",
    ("groundnut_1", "LEAF SPOT"): "Groundnut___Tikka_Leaf_Spot",
    ("groundnut_1", "ROSETTE"): "Groundnut___Rosette",
    ("groundnut_1", "RUST"): "Groundnut___Rust",
    ("groundnut_2", "early_leaf_spot"): "Groundnut___Tikka_Leaf_Spot",
    ("groundnut_2", "healthy leaf"): "Groundnut___Healthy",
    ("groundnut_2", "late leaf spot"): "Groundnut___Tikka_Leaf_Spot",
    ("groundnut_2", "nutrition deficiency"): "Groundnut___Nutrition_Deficiency",
    ("groundnut_2", "rust"): "Groundnut___Rust",

    ("onion", "Iris yellow virus"): "Onion___Iris_Yellow_Virus",
    ("onion", "Stemphylium leaf blight and collectrichum leaf blight"): "Onion___Stemphylium_Blight",
    ("onion", "healthy"): "Onion___Healthy",
    ("onion", "purple blotch"): "Onion___Purple_Blotch",

    ("turmeric", "Aphids_Disease"): "Turmeric___Aphids",
    ("turmeric", "Blotch"): "Turmeric___Leaf_Blotch",
    ("turmeric", "Healthy_Leaf"): "Turmeric___Healthy",
    ("turmeric", "Leaf_Spot"): "Turmeric___Leaf_Spot",

    ("pomegranate_india", "Alternaria"): "Pomegranate___Alternaria_Blight",
    ("pomegranate_india", "Anthracnose"): "Pomegranate___Anthracnose",
    ("pomegranate_india", "Bacterial_Blight"): "Pomegranate___Bacterial_Blight",
    ("pomegranate_india", "Cercospora"): "Pomegranate___Cercospora_Spot",
    ("pomegranate_india", "Healthy"): "Pomegranate___Healthy",
    ("pomegranate_2", "Colletotrichum spp"): "Pomegranate___Anthracnose",
    ("pomegranate_2", "Ectomyelois ceratoniae"): "Pomegranate___Fruit_Borer",
    ("pomegranate_2", "Healthy"): "Pomegranate___Healthy",
    ("pomegranate_2", "Sunburn"): "Pomegranate___Sunburn",

    ("mango", "Anthracnose"): "Mango___Anthracnose",
    ("mango", "Bacterial Canker"): "Mango___Bacterial_Canker",
    ("mango", "Cutting Weevil"): "Mango___Cutting_Weevil",
    ("mango", "Die Back"): "Mango___Die_Back",
    ("mango", "Gall Midge"): "Mango___Gall_Midge",
    ("mango", "Healthy"): "Mango___Healthy",
    ("mango", "Powdery Mildew"): "Mango___Powdery_Mildew",
    ("mango", "Sooty Mould"): "Mango___Sooty_Mould",

    ("grape", "Bacterial Leaf Spot"): "Grape___Bacterial_Leaf_Spot",
    ("grape", "Downy Mildew"): "Grape___Downy_Mildew",
    ("grape", "Healthy Leaves"): "Grape___Healthy",
    ("grape", "Powdery Mildew"): "Grape___Powdery_Mildew",

    ("citrus", "black_spot"): "Citrus___Black_Spot",
    ("citrus", "canker"): "Citrus___Canker",
    ("citrus", "greening"): "Citrus___Greening",
    ("citrus", "healthy"): "Citrus___Healthy",
    ("citrus", "melanose"): "Citrus___Melanose",
    ("citrus", "scab"): "Citrus___Scab",

    ("banana", "healthy"): "Banana___Healthy",
    ("banana", "segatoka"): "Banana___Sigatoka",
    ("banana", "xamthomonas"): "Banana___Xanthomonas_Wilt",

    ("guava", "Disease Free"): "Guava___Healthy",
    ("guava", "Phytopthora"): "Guava___Phytophthora",
    ("guava", "Red rust"): "Guava___Red_Rust",
    ("guava", "Scab"): "Guava___Scab",
    ("guava", "Styler and Root"): "Guava___Styler_End_Rot",

    ("eggplant", "Aphids"): "Eggplant___Aphids",
    ("eggplant", "Cercospora Leaf Spot"): "Eggplant___Cercospora_Leaf_Spot",
    ("eggplant", "Defect Eggplant"): None,
    ("eggplant", "Flea Beetles"): "Eggplant___Flea_Beetles",
    ("eggplant", "Fresh Eggplant"): None,
    ("eggplant", "Fresh Eggplant Leaf"): "Eggplant___Healthy",
    ("eggplant", "Leaf Wilt"): "Eggplant___Leaf_Wilt",
    ("eggplant", "Phytophthora Blight"): "Eggplant___Phytophthora_Blight",
    ("eggplant", "Powdery Mildew"): "Eggplant___Powdery_Mildew",
    ("eggplant", "Tobacco Mosaic Virus"): "Eggplant___Tobacco_Mosaic_Virus",

    ("chilli", "Anthracnose"): "Chilli___Anthracnose",
    ("chilli", "Cercospora leaf spot Cercospora capsicib  (frog -eye)"): "Chilli___Cercospora_Leaf_Spot",
    ("chilli", "Chilli Leaf Curl Disease"): "Chilli___Leaf_Curl_Virus",
    ("chilli", "Powdery mildew - Leveillula taurica"): "Chilli___Powdery_Mildew",
    ("chilli", "good"): "Chilli___Healthy",
    ("chilli", "naarati gana weema"): None,
    ("chilli", "others"): None,
    ("chilli", "warms"): "Chilli___Worm_Damage",

    ("cowpea", "Bacterial wilt"): "Cowpea___Bacterial_Wilt",
    ("cowpea", "Blight"): "Cowpea___Blight",
    ("cowpea", "Fresh Leaf"): "Cowpea___Healthy",
    ("cowpea", "Mosaic Virus"): "Cowpea___Mosaic_Virus",
    ("cowpea", "Rust"): "Cowpea___Rust",
    ("cowpea", "Septoria leaf spot"): "Cowpea___Septoria_Leaf_Spot",

    ("okra", "Alternaria Leaf Spot"): "Okra___Alternaria_Leaf_Spot",
    ("okra", "Cercospora Leaf Spot"): "Okra___Cercospora_Leaf_Spot",
    ("okra", "Downy Mildew"): "Okra___Downy_Mildew",
    ("okra", "Healthy"): "Okra___Healthy",
    ("okra", "Leaf curly virus"): "Okra___Leaf_Curl_Virus",
    ("okra", "Phyllosticta leaf spot"): "Okra___Phyllosticta_Leaf_Spot",

    ("papaya", "Antracnose"): "Papaya___Anthracnose",
    ("papaya", "Bacterial Spot"): "Papaya___Bacterial_Spot",
    ("papaya", "Healthy Leaf"): "Papaya___Healthy",
    ("papaya", "Leaf Curl"): "Papaya___Leaf_Curl",
    ("papaya", "Mealybug"): "Papaya___Mealybug",
    ("papaya", "Mite Disease"): "Papaya___Mite_Disease",
    ("papaya", "Mosaic"): "Papaya___Mosaic",
    ("papaya", "Ring Spot"): "Papaya___Ring_Spot",

    ("cauliflower", "Black Rot"): "Cauliflower___Black_Rot",
    ("cauliflower", "Healthy"): "Cauliflower___Healthy",
    ("cauliflower", "Insect Hole"): "Cauliflower___Insect_Hole",

    ("beejx", "Augmented_Mango_dataset_Anthracnose"): "Mango___Anthracnose",
    ("beejx", "Augmented_Mango_dataset_Die_Black"): "Mango___Die_Back",
    ("beejx", "Augmented_Mango_dataset_Gall_Midge"): "Mango___Gall_Midge",
    ("beejx", "Augmented_Mango_dataset_Healthy"): "Mango___Healthy",
    ("beejx", "Augmented_Mango_dataset_Powdery_Mildew"): "Mango___Powdery_Mildew",
    ("beejx", "CUCUMBER_Bad"): None,
    ("beejx", "CUCUMBER_Good"): None,
    ("beejx", "Mandua_blast"): "Finger_Millet___Blast",
    ("beejx", "Mandua_downy"): "Finger_Millet___Downy_Mildew",
    ("beejx", "Mandua_healthy"): "Finger_Millet___Healthy",
    ("beejx", "Mandua_mottle"): "Finger_Millet___Mottle",
    ("beejx", "Mandua_rust"): "Finger_Millet___Rust",
    ("beejx", "Mandua_seedling"): None,
    ("beejx", "Mandua_smut"): "Finger_Millet___Smut",
    ("beejx", "Mandua_wilt"): "Finger_Millet___Wilt",
    ("beejx", "Mulberry_Leaf_Dataset_01_ChiangMai60"): None,
    ("beejx", "Mulberry_Leaf_Dataset_02_RedKing"): None,
    ("beejx", "Mulberry_Leaf_Dataset_03_WhiteKing"): None,
    ("beejx", "Mulberry_Leaf_Dataset_04_BlackOodTurkey"): None,
    ("beejx", "Mulberry_Leaf_Dataset_05_TaiwanStraberry"): None,
    ("beejx", "Mulberry_Leaf_Dataset_06_BlackAustralia"): None,
    ("beejx", "Mulberry_Leaf_Dataset_07_Buriram60"): None,
    ("beejx", "Mulberry_Leaf_Dataset_08_Kamphaengsaeng42"): None,
    ("beejx", "Mulberry_Leaf_Dataset_09_TaiwanMeacho"): None,
    ("beejx", "Mulberry_Leaf_Dataset_10_ChiangMaiBuriram60"): None,
    ("beejx", "Pigeon_Pea_Healthy"): "Pigeon_Pea___Healthy",
    ("beejx", "Pigeon_Pea_Leaf_Spot"): "Pigeon_Pea___Leaf_Spot",
    ("beejx", "Pigeon_Pea_Leaf_webber"): "Pigeon_Pea___Leaf_Webber",
    ("beejx", "Pigeon_Pea_Sterilic_mosaic"): "Pigeon_Pea___Sterility_Mosaic",
    ("beejx", "Potato_Leaf_Disease_Dataset_in_Uncontrolled_Environment_Bacteria"): "Potato___Bacterial_Disease",
    ("beejx", "Potato_Leaf_Disease_Dataset_in_Uncontrolled_Environment_Fungi"): "Potato___Fungal_Blight",
    ("beejx", "Potato_Leaf_Disease_Dataset_in_Uncontrolled_Environment_Healthy"): "Potato___Healthy",
    ("beejx", "Potato_Leaf_Disease_Dataset_in_Uncontrolled_Environment_Nematode"): "Potato___Nematode_Damage",
    ("beejx", "Potato_Leaf_Disease_Dataset_in_Uncontrolled_Environment_Pest"): "Potato___Pest_Damage",
    ("beejx", "Potato_Leaf_Disease_Dataset_in_Uncontrolled_Environment_Phytopthora"): "Potato___Late_Blight",
    ("beejx", "Potato_Leaf_Disease_Dataset_in_Uncontrolled_Environment_Virus"): "Potato___Viral_Disease",
    ("beejx", "Rose_Leaf_Augmented_Dataset_Black_Spot"): None,
    ("beejx", "Rose_Leaf_Augmented_Dataset_Dry_Leaf"): None,
    ("beejx", "Rose_Leaf_Augmented_Dataset_Healthy_Leaf"): None,
    ("beejx", "Rose_Leaf_Augmented_Dataset_Leaf_Hole"): None,
    ("beejx", "SugarCane_Healthy"): "Sugarcane___Healthy",
    ("beejx", "SugarCane_Mosaic"): "Sugarcane___Mosaic",
    ("beejx", "SugarCane_RedRot"): "Sugarcane___Red_Rot",
    ("beejx", "SugarCane_Rust"): "Sugarcane___Brown_Rust",
    ("beejx", "SugarCane_Yellow"): "Sugarcane___Yellow_Leaf",
    ("beejx", "Turmeric_Plant_Disease_Dry_Leaf"): "Turmeric___Dry_Leaf",
    ("beejx", "Turmeric_Plant_Disease_Healthy_Leaf"): "Turmeric___Healthy",
    ("beejx", "Turmeric_Plant_Disease_Leaf_Blotch"): "Turmeric___Leaf_Blotch",
    ("beejx", "Turmeric_Plant_Disease_Rhizome_Disease_Root"): None,
    ("beejx", "Turmeric_Plant_Disease_Rhizome_Healthy_Root"): None,
}


def get_maharashtra_entry(class_id: str) -> CropDiseaseEntry:
    """Return CropDiseaseEntry for a canonical Maharashtra class_id."""
    if class_id not in MAHARASHTRA_CLASSES:
        raise KeyError(f"Unknown Maharashtra class_id: {class_id!r}")
    return MAHARASHTRA_CLASSES[class_id]


def list_crops() -> list[str]:
    """Return sorted canonical crop names supported across Maharashtra classes."""
    return sorted({entry.plant for entry in MAHARASHTRA_CLASSES.values()})


def resolve_crop_name(crop_hint: str | None) -> str | None:
    """Resolve user-supplied crop name (or common Indian alias) to canonical plant string."""
    if not crop_hint:
        return None
    q = crop_hint.strip().lower()
    if not q or q in {"auto", "auto-detect", "unknown", "none"}:
        return None
    alias_map = {
        "urad": "Blackgram (Urad)",
        "blackgram": "Blackgram (Urad)",
        "black gram": "Blackgram (Urad)",
        "maize": "Corn (Maize)",
        "corn": "Corn (Maize)",
        "makka": "Corn (Maize)",
        "orange": "Citrus (Orange/Mosambi)",
        "mosambi": "Citrus (Orange/Mosambi)",
        "citrus": "Citrus (Orange/Mosambi)",
        "sweet lime": "Citrus (Orange/Mosambi)",
        "chavli": "Cowpea (Chavli)",
        "cowpea": "Cowpea (Chavli)",
        "brinjal": "Eggplant (Brinjal)",
        "eggplant": "Eggplant (Brinjal)",
        "vangi": "Eggplant (Brinjal)",
        "ragi": "Finger Millet (Ragi)",
        "nachni": "Finger Millet (Ragi)",
        "finger millet": "Finger Millet (Ragi)",
        "mandua": "Finger Millet (Ragi)",
        "peanut": "Groundnut (Peanut)",
        "groundnut": "Groundnut (Peanut)",
        "bhui mung": "Groundnut (Peanut)",
        "bhindi": "Okra (Bhindi)",
        "okra": "Okra (Bhindi)",
        "ladies finger": "Okra (Bhindi)",
        "tur": "Pigeon Pea (Tur)",
        "arhar": "Pigeon Pea (Tur)",
        "pigeon pea": "Pigeon Pea (Tur)",
        "kanda": "Onion",
        "halad": "Turmeric",
        "mirchi": "Chilli",
        "dalimb": "Pomegranate",
        "amba": "Mango",
        "keli": "Banana",
        "peru": "Guava",
        "drakshe": "Grape",
        "kapus": "Cotton",
        "oos": "Sugarcane",
        "us": "Sugarcane",
        "bhat": "Rice",
        "paddy": "Rice",
    }
    if q in alias_map:
        return alias_map[q]
    for crop in list_crops():
        cl = crop.lower()
        if q == cl or q in cl:
            return crop
    return crop_hint.strip()


def class_ids_for_crop(crop_hint: str | None) -> list[str]:
    """Return all canonical class_ids matching a crop_hint (or all if unresolved/None)."""
    resolved = resolve_crop_name(crop_hint)
    if resolved is None:
        return sorted(MAHARASHTRA_CLASSES.keys())
    matches = [cid for cid, e in MAHARASHTRA_CLASSES.items() if e.plant.lower() == resolved.lower()]
    return sorted(matches) if matches else sorted(MAHARASHTRA_CLASSES.keys())
