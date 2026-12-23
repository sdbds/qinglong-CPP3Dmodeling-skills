"""Canonical VRM 1.0 constants, mesh/material name classifiers, and topology primitive role classification."""

import re

REQUIRED_54_HUMANOID_BONES = {
    "hips", "spine", "chest", "upperChest", "neck", "head",
    "leftEye", "rightEye",
    "leftShoulder", "leftUpperArm", "leftLowerArm", "leftHand",
    "rightShoulder", "rightUpperArm", "rightLowerArm", "rightHand",
    "leftThumbMetacarpal", "leftThumbProximal", "leftThumbDistal",
    "leftIndexProximal", "leftIndexIntermediate", "leftIndexDistal",
    "leftMiddleProximal", "leftMiddleIntermediate", "leftMiddleDistal",
    "leftRingProximal", "leftRingIntermediate", "leftRingDistal",
    "leftLittleProximal", "leftLittleIntermediate", "leftLittleDistal",
    "rightThumbMetacarpal", "rightThumbProximal", "rightThumbDistal",
    "rightIndexProximal", "rightIndexIntermediate", "rightIndexDistal",
    "rightMiddleProximal", "rightMiddleIntermediate", "rightMiddleDistal",
    "rightRingProximal", "rightRingIntermediate", "rightRingDistal",
    "rightLittleProximal", "rightLittleIntermediate", "rightLittleDistal",
    "leftUpperLeg", "leftLowerLeg", "leftFoot", "leftToes",
    "rightUpperLeg", "rightLowerLeg", "rightFoot", "rightToes",
}

LEFT_HAND_BONES = {
    "leftHand",
    "leftThumbMetacarpal", "leftThumbProximal", "leftThumbDistal",
    "leftIndexProximal", "leftIndexIntermediate", "leftIndexDistal",
    "leftMiddleProximal", "leftMiddleIntermediate", "leftMiddleDistal",
    "leftRingProximal", "leftRingIntermediate", "leftRingDistal",
    "leftLittleProximal", "leftLittleIntermediate", "leftLittleDistal",
}

RIGHT_HAND_BONES = {
    "rightHand",
    "rightThumbMetacarpal", "rightThumbProximal", "rightThumbDistal",
    "rightIndexProximal", "rightIndexIntermediate", "rightIndexDistal",
    "rightMiddleProximal", "rightMiddleIntermediate", "rightMiddleDistal",
    "rightRingProximal", "rightRingIntermediate", "rightRingDistal",
    "rightLittleProximal", "rightLittleIntermediate", "rightLittleDistal",
}

LEFT_DISTAL_FINGER_BONES = {b for b in LEFT_HAND_BONES if b.endswith("Distal") or b.endswith("Intermediate")}
RIGHT_DISTAL_FINGER_BONES = {b for b in RIGHT_HAND_BONES if b.endswith("Distal") or b.endswith("Intermediate")}
FINGER_CHAINS = ("Thumb", "Index", "Middle", "Ring", "Little")
LEFT_FINGER_CHAINS = {ch: {b for b in LEFT_DISTAL_FINGER_BONES if b.startswith(f"left{ch}")} for ch in FINGER_CHAINS}
RIGHT_FINGER_CHAINS = {ch: {b for b in RIGHT_DISTAL_FINGER_BONES if b.startswith(f"right{ch}")} for ch in FINGER_CHAINS}

_NON_SKIN_MAT_EXCLUDE = {
    "lash", "lashes", "eyelash", "eyelashes", "brow", "brows", "eyebrow", "eyebrows",
    "eye", "eyes", "eyeball", "eyeballs", "iris", "irises", "pupil", "pupils",
    "sclera", "cornea", "corneas", "eyeshadow", "eyeshadows", "eyeliner", "eyeliners",
    "mouth", "teeth", "tongue", "oral",
    "suit", "bodysuit", "tights", "stocking", "stockings",
    "armor", "armour", "belt", "shoe", "shoes", "glove", "gloves", "boot", "boots",
    "hair", "glasses", "sunglasses", "eyewear", "eyepatch", "goggles",
    "dress", "dresses", "skirt", "skirts", "shirt", "shirts", "blouse", "blouses",
    "coat", "coats", "jacket", "jackets", "cape", "capes", "cloak", "cloaks",
    "collar", "collars", "cloth", "clothes", "clothing", "garment", "garments",
    "ribbon", "ribbons", "bow", "bows", "hat", "hats", "beret", "berets",
    "headband", "hairband", "mask", "masks", "scarf", "scarves", "shawl", "shawls",
    "underwear", "harness",
}

REQUIRED_26_EA_MORPHS = {
    "EA_blink", "EA_blink_L", "EA_blink_R",
    "EA_blink_smile", "EA_blink_smile_L", "EA_blink_smile_R",
    "EA_happy_eye", "EA_angry_eye", "EA_sad_eye", "EA_relaxed_eye", "EA_surprised_eye",
    "EA_aa", "EA_ih", "EA_ou", "EA_ee", "EA_oh",
    "EA_happy_mouth", "EA_angry_mouth", "EA_sad_mouth", "EA_relaxed_mouth", "EA_surprised_mouth",
    "EA_brow_happy", "EA_brow_angry", "EA_brow_sad", "EA_brow_relaxed", "EA_brow_surprised",
}

REQUIRED_PRESET_EXPRESSIONS = {
    "neutral", "aa", "ih", "ou", "ee", "oh",
    "blink", "blinkLeft", "blinkRight",
    "happy", "angry", "sad", "relaxed", "surprised",
}

REQUIRED_CUSTOM_EXPRESSIONS = {
    "blink_smile", "blink_smile_L", "blink_smile_R",
    "happy_eye", "angry_eye", "sad_eye", "relaxed_eye", "surprised_eye",
    "happy_mouth", "angry_mouth", "sad_mouth", "relaxed_mouth", "surprised_mouth",
    "brow_happy", "brow_angry", "brow_sad", "brow_relaxed", "brow_surprised",
}

EMOTION_PRESETS = {"happy", "angry", "sad", "relaxed", "surprised"}

_GARMENT_BODY_TOKENS = {
    "shirt", "shirts", "blouse", "blouses", "sleeve", "sleeves",
    "jacket", "jackets", "coat", "coats",
    "overcoat", "overcoats", "undercoat", "raincoat", "waistcoat",
    "dress", "dresses",
    "skirt", "skirts", "pants", "trouser", "trousers", "vest", "vests",
    "sweater", "sweaters", "hoodie", "hoodies", "garment", "garments",
    "cloth", "clothes", "clothing",
    "scarf", "scarves", "shawl", "shawls", "cape", "capes", "cloak", "cloaks",
    "sash", "sashes", "belt", "belts", "tassel", "tassels", "trim", "trims",
    "underwear", "corset", "corsets", "apron", "aprons", "kimono", "obi",
    "bodice", "bikini", "lingerie", "stocking", "stockings", "tight", "tights",
    "sock", "socks", "legging", "leggings", "bodysuit", "suit", "robe",
    "shoe", "shoes", "boot", "boots", "loafer", "loafers", "sneaker", "sneakers",
    "sandal", "sandals", "heel", "heels", "footwear", "slipper", "slippers", "clog", "clogs",
    "glove", "gloves", "warmer", "warmers", "legwarmer", "legwarmers", "armwarmer", "armwarmers",
    "harness", "harnesses", "guard", "guards", "pad", "pads",
    "pauldron", "pauldrons", "bracer", "bracers", "armor", "armour",
}
_GARMENT_BODY_EXCLUDE_TOKENS = _GARMENT_BODY_TOKENS

_GARMENT_EXCLUDE_TOKENS = _GARMENT_BODY_TOKENS | {
    "wear", "outfit", "shorts", "top", "garter",
    "cincher", "cummerbund", "peplum",
    "inlay", "inlays", "piping", "lace", "ruffle", "ruffles", "frill", "frills",
    "pleat", "pleats", "hem", "hems", "cuff", "cuffs", "lapel", "lapels", "placket",
    "panel", "panels", "patch", "patches", "band", "bands", "cross", "crosses",
    "emblem", "emblems", "stitch", "stitches", "ornament", "ornaments", "deco", "decor", "accent", "accents",
    "buckle", "buckles", "button", "buttons", "brooch", "brooches", "badge", "badges",
    "clasp", "clasps", "chain", "chains", "hardware", "metal", "jewel", "jewels", "gem", "gems",
    "tie", "ties", "cravat", "necktie", "knot", "knots",
    "hat", "cap", "beret", "helmet", "headband", "headphones",
    "headset", "headwear", "eyepatch", "eyewear", "glasses", "goggles", "visor",
    "hair", "bag", "pouch", "acs", "accessory", "accessories", "strap", "straps",
    "ribbon", "ribbons", "bow", "bows", "collar", "wing", "wings", "tail",
    "horn", "horns", "antler", "antlers", "halo", "halos",
    "weapon", "prop", "charm", "jewelry", "earring", "necklace", "bracelet",
}

_BODY_TOKENS = {
    "body", "basebody", "skin", "torso", "shoulder", "shoulders",
    "leg", "legs", "arm", "arms", "hand", "hands", "foot", "feet",
}

_FACE_TOKENS = {
    "face", "head", "eye", "eyes", "eyeball", "eyeballs", "iris", "irises", "sclera", "cornea", "corneas",
    "mouth", "teeth", "tongue", "brow", "brows", "eyebrow", "eyebrows",
    "lash", "lashes", "eyelash", "eyelashes", "ear", "ears",
    "eyeshadow", "eyeshadows", "eyeliner", "eyeliners",
}

_FACE_SUBPART_EXCLUDE_TOKENS = {
    "eye", "eyes", "eyeball", "eyeballs", "iris", "irises", "sclera", "cornea", "corneas",
    "mouth", "teeth", "tongue", "brow", "brows", "eyebrow", "eyebrows",
    "lash", "lashes", "eyelash", "eyelashes", "eyeshadow", "eyeshadows", "eyeliner", "eyeliners",
}

_FACE_JAW_DECAL_EXCLUDE_TOKENS = {
    "blush", "decal", "decals", "sticker", "stickers",
}

_FACE_JAW_EAR_LIP_TOKENS = {
    "ear", "ears", "lip", "lips",
}

_FACE_JAW_PRIMARY_SKIN_TOKENS = {
    "face", "head", "skin",
}

_FACE_JAW_SUBPART_EXCLUDE_TOKENS = _FACE_JAW_EAR_LIP_TOKENS | _FACE_JAW_DECAL_EXCLUDE_TOKENS

_HEAD_NON_FACE_PAIR_TOKENS = {
    "dress", "phone", "phones", "set", "gear", "piece", "wrap", "scarf", "band", "wear",
}

_HEADWEAR_EYEWEAR_TOKENS = {
    "headphone", "headphones", "headband", "headset", "headwear", "headdress", "hat", "cap",
    "beret", "helmet", "eyepatch", "eyewear", "glasses", "sunglasses", "goggles", "visor",
    "hair", "earring", "earrings", "mask", "masks",
    "ribbon", "ribbons", "bow", "bows", "crown", "tiara", "hood", "veil",
    "collar", "cloth", "clothes", "clothing", "garment", "garments", "armor", "armour",
    "horn", "horns", "antler", "antlers", "halo", "halos",
}

_ANIMAL_EAR_PREFIXES = (
    "animal", "kemono", "kemonomimi", "bunny", "rabbit", "cat", "neko", "fox", "kitsune",
    "wolf", "dog", "inu", "bear", "mouse", "sheep", "goat", "deer", "elf", "demon", "lop",
)
_ANIMAL_EAR_PREFIX_SET = set(_ANIMAL_EAR_PREFIXES)

_FOOTWEAR_TOKENS = {
    "shoe", "shoes", "loafer", "loafers", "boot", "boots", "sneaker", "sneakers",
    "sandal", "sandals", "heel", "heels", "slipper", "slippers", "clog", "clogs",
    "footwear",
}

_FACE_ONLY_EXCLUDE_FOR_BODY = {
    "face", "head", "eye", "eyes", "eyeball", "eyeballs", "iris", "irises", "sclera", "cornea", "corneas",
    "mouth", "teeth", "tongue", "brow", "brows", "eyebrow", "eyebrows",
    "lash", "lashes", "eyelash", "eyelashes", "eyeshadow", "eyeshadows", "eyeliner", "eyeliners",
}

_HAIR_CROWN_DYN_TOKENS = {
    "arch", "arches", "peak", "peaks", "tuft", "tufts",
    "lock", "locks", "strand", "strands", "wisp", "wisps", "card", "cards",
    "flyaway", "flyaways",
    "curl", "curls", "clump", "clumps", "canopy", "curtain", "mane", "volume",
    "front", "side", "back", "top",
    "bang", "bangs", "fringe", "cheek", "cheeks", "tail", "tails", "ahoge", "braid", "braids",
    "dynamic", "inner", "forelock", "forelocks",
    "sidelock", "sidelocks", "cheeklock", "cheeklocks", "temple", "temples",
    "ponytail", "ponytails", "twintail", "twintails", "pigtail", "pigtails",
    "sideburn", "sideburns", "odango", "bun", "buns", "bob", "afro",
}

_HAIR_EXPLICIT_STRAND_TOKENS = {
    "curl", "curls", "canopy", "curtain", "ahoge",
    "strand", "strands", "wisp", "wisps", "card", "cards",
    "lock", "locks", "clump", "clumps", "tuft", "tufts",
    "flyaway", "flyaways", "mane", "forelock", "forelocks",
}

_HAIR_SHAPE_OVERRIDABLE_ACC = {
    "pin", "pins", "clip", "clips", "bell", "bells", "star", "stars",
    "flower", "flowers", "crown", "cap", "ribbon", "ribbons", "bow", "bows",
    "comb", "combs", "ring", "rings", "chain", "chains", "pearl", "pearls",
    "jewel", "jewels", "gem", "gems", "charm", "charms", "brooch", "brooches",
    "ornament", "ornaments", "deco", "accent", "accents", "trim", "trims",
    "tie", "ties", "cuff", "cuffs",
}

_HAIR_CARD_TOKENS = {"card", "cards", "wisp", "wisps", "flyaway", "flyaways"}

_HAIR_DYN_BARE_TOKENS = {
    "ponytail", "ponytails", "twintail", "twintails", "pigtail", "pigtails",
    "bang", "bangs", "fringe", "forelock", "forelocks",
    "sidelock", "sidelocks", "cheeklock", "cheeklocks",
    "ahoge", "braid", "braids", "sideburn", "sideburns", "odango",
}
_HAIR_DYN_WITH_HAIR_TOKENS = _HAIR_DYN_BARE_TOKENS | _HAIR_CROWN_DYN_TOKENS
_HAIR_DYN_COMPOUND_PAIRS = (
    {"twin", "tail"}, {"twin", "tails"},
    {"pony", "tail"}, {"pony", "tails"},
    {"pig", "tail"}, {"pig", "tails"},
    {"side", "burn"}, {"side", "burns"},
    {"side", "lock"}, {"side", "locks"},
    {"cheek", "lock"}, {"cheek", "locks"},
    {"fore", "lock"}, {"fore", "locks"},
)
_HAIR_BASE_ACC_EXCLUDE_TOKENS = {
    "flower", "flowers", "tiara", "ribbon", "ribbons", "bow", "bows",
    "halo", "halos", "veil", "veils", "headband", "hairband",
    "ornament", "ornaments", "accessory", "accessories", "acs",
    "pin", "pins", "clip", "clips", "barrette", "barrettes",
    "comb", "combs", "brooch", "brooches", "charm", "charms",
    "jewel", "jewels", "jewelry", "gem", "gems", "pearl", "pearls",
    "bell", "bells", "star", "stars", "scrunchie", "scrunchies",
    "tie", "ties", "cuff", "cuffs", "tiecuff", "tiecuffs",
    "beret", "hat", "helmet", "headwear", "headdress", "bonnet", "beanie", "hood", "visor", "brim", "baseball",
}
_HAIR_ACC_EXCLUDE_TOKENS = {
    "beret", "hat", "cap", "helmet", "headwear", "headdress", "headband", "hairband",
    "crown", "tiara", "bonnet", "beanie", "hood", "veil", "veils", "turban", "visor", "halo", "halos", "brim", "baseball",
    "headphone", "headphones", "headset", "earring", "earrings",
    "eyewear", "eyepatch", "glasses", "sunglasses", "goggles",
    "pin", "pins", "clip", "clips", "ribbon", "ribbons", "bow", "bows",
    "tie", "ties", "cuff", "cuffs", "tiecuff", "tiecuffs",
    "ornament", "ornaments", "scrunchie", "scrunchies", "barrette", "barrettes",
    "comb", "combs", "hairpin", "hairpins", "hairclip", "hairclips",
    "hairribbon", "hairribbons", "hairbow", "hairbows", "hairtie", "hairties",
    "haircuff", "haircuffs", "hairornament", "hairornaments",
    "hairscrunchie", "hairscrunchies", "hairbarrette", "hairbarrettes",
    "haircomb", "haircombs",
    "accessory", "accessories", "acs", "brooch", "brooches", "charm", "charms",
    "bell", "bells", "badge", "badges", "buckle", "buckles",
    "strap", "straps", "button", "buttons", "clasp", "clasps",
    "chain", "chains", "ring", "rings", "band", "bands", "bag", "pouch", "prop",
    "hardware", "jewel", "jewels", "jewelry", "gem", "gems", "pearl", "pearls",
    "flower", "flowers", "star", "stars", "deco", "trim", "trims",
}
_NON_HAIR_TRIM_METAL_TOKENS = {
    "gold", "golden", "silver", "brass", "bronze", "copper",
    "metal", "metallic", "cord", "rope", "lace", "piping",
    "epaulette", "epaulettes", "embroidery", "uniform", "military",
}
_VOL_CORE_TOKENS = {"core", "volume", "cloud", "fluff"}
_VOL_CORE_STRICT_EXCLUDE = {
    "collar", "collars", "skirt", "skirts", "coat", "coats", "dress", "dresses",
    "cape", "capes", "cloak", "cloaks", "sleeve", "sleeves", "shirt", "shirts",
    "jacket", "jackets", "blouse", "blouses", "vest", "vests", "sweater", "sweaters",
    "hoodie", "hoodies", "pants", "trouser", "trousers", "garment", "garments",
    "cloth", "clothes", "clothing", "shoe", "shoes", "boot", "boots", "sock", "socks",
    "stocking", "stockings", "tights", "glove", "gloves", "apron", "aprons",
    "ribbon", "ribbons", "bow", "bows", "scarf", "scarves", "shawl", "shawls",
    "belt", "belts", "sash", "sashes", "hat", "hats", "beret", "berets", "helmet",
    "glasses", "wing", "wings", "horn", "horns", "antler", "antlers", "halo", "halos",
    "brow", "brows", "eyebrow", "eyebrows", "lash", "lashes", "eyelash", "eyelashes",
    "body", "eye", "eyes", "eyeball", "eyeballs", "cornea", "corneas", "iris", "irises",
    "sclera", "mouth", "teeth", "tongue", "hand", "hands", "foot", "feet",
    "leg", "legs", "arm", "arms", "torso",
    "tiecuff", "tiecuffs", "hairpin", "hairpins", "hairclip", "hairclips",
    "hairtie", "hairties", "hairribbon", "hairribbons", "hairbow", "hairbows",
    "scrunchie", "scrunchies", "barrette", "barrettes",
    "headband", "headbands", "hairband", "hairbands",
    "headdress", "headdresses", "headscarf", "headscarves",
    "headgear", "headphone", "headphones", "headset", "headsets",
    "headwear", "headwrap", "headwraps", "headpiece", "headpieces",
}
_VOL_CORE_ANAT_QUALIFIERS = {
    "head", "face", "neck", "shoulder", "shoulders",
    "chest", "waist", "hip", "hips",
    "tail", "tails", "ear", "ears",
}
_VOL_CORE_HEAD_ACC_PAIR = {
    "band", "bands", "gear", "dress", "dresses", "scarf", "scarves",
    "wrap", "wraps", "phone", "phones", "set", "sets", "wear", "piece", "pieces",
}
_VOL_CORE_NON_HAIR_EXCLUDE = _VOL_CORE_STRICT_EXCLUDE | _VOL_CORE_ANAT_QUALIFIERS


def tokenize_name(name):
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name or "")
    return [t for t in re.split(r"[^a-z0-9]+", s.lower()) if t]


_tokenize_name = tokenize_name


def tokenize_set(text):
    if not text:
        return set()
    return set(tokenize_name(text))


_tokenize = tokenize_set


def _is_animal_ear_tokens(toks, low):
    if not toks:
        return False
    if toks & {"earring", "earrings"}:
        return False
    compact = (low or "").lower().replace("_", "").replace("-", "")
    if any(f"{pre}ear" in compact for pre in _ANIMAL_EAR_PREFIXES):
        return True
    if (toks & {"ear", "ears"}) and (toks & _ANIMAL_EAR_PREFIX_SET):
        return True
    return False


def is_animal_ear_name(name):
    tokens = tokenize_name(name)
    if not tokens:
        return False
    return _is_animal_ear_tokens(set(tokens), name or "")


_is_animal_ear_name = is_animal_ear_name


def is_outline_material(mat):
    if not isinstance(mat, dict):
        return False
    name = (mat.get("name") or "").lower()
    if any(k in name for k in ("ink_hull", "outline_hull", "inverted_hull")):
        return True
    pbr = mat.get("pbrMetallicRoughness")
    has_tex = isinstance(pbr, dict) and pbr.get("baseColorTexture") is not None
    if any(k in name for k in ("contour", "outline")) and not has_tex:
        return True
    return False


def _is_head_compound_accessory(tokens):
    return ("head" in tokens) and bool(tokens & _HEAD_NON_FACE_PAIR_TOKENS)


def _is_eye_compound_hardware(tokens):
    return bool(tokens & {"eye", "eyes"}) and bool(tokens & {"patch", "patches", "wear"})


def is_face_mesh_name(name):
    tokens = set(tokenize_name(name))
    if not tokens:
        return False
    if is_animal_ear_name(name):
        return False
    if (
        (tokens & _HEADWEAR_EYEWEAR_TOKENS)
        or _is_head_compound_accessory(tokens)
        or _is_eye_compound_hardware(tokens)
        or ({"ear", "ring"} <= tokens)
        or ({"ear", "rings"} <= tokens)
    ):
        return False
    return bool(tokens & _FACE_TOKENS)


def is_facial_skin_mesh_name(name):
    tokens = set(tokenize_name(name))
    if not tokens or is_animal_ear_name(name):
        return False
    if (
        (tokens & _HEADWEAR_EYEWEAR_TOKENS)
        or _is_head_compound_accessory(tokens)
        or ({"ear", "ring"} <= tokens)
        or ({"ear", "rings"} <= tokens)
    ):
        return False
    if tokens & _FACE_SUBPART_EXCLUDE_TOKENS:
        return False
    if not (tokens & {"face", "head"}):
        return False
    return True


def is_face_jaw_subpart_only(mesh_name, mat_name=""):
    """Return True if mesh/material designates an isolated ear, lip, or blush decal sub-primitive."""
    m_toks = set(tokenize_name(mesh_name or ""))
    t_toks = set(tokenize_name(mat_name or ""))
    if (m_toks | t_toks) & _FACE_JAW_DECAL_EXCLUDE_TOKENS:
        return True
    if (m_toks & _FACE_JAW_EAR_LIP_TOKENS) and not (m_toks & _FACE_JAW_PRIMARY_SKIN_TOKENS):
        return True
    if (t_toks & _FACE_JAW_EAR_LIP_TOKENS) and not (t_toks & _FACE_JAW_PRIMARY_SKIN_TOKENS):
        return True
    return False


def is_body_mesh_name(name, has_humanoid_skin=False):
    tokens = set(tokenize_name(name))
    if not tokens or is_animal_ear_name(name):
        return False
    if tokens & _GARMENT_EXCLUDE_TOKENS:
        return False
    if (tokens & _FACE_ONLY_EXCLUDE_FOR_BODY) and not (tokens & {"body", "torso", "basebody", "avatar", "character"}):
        return False
    if tokens & _BODY_TOKENS:
        return True
    if has_humanoid_skin and (
        (tokens & {"avatar", "basemesh", "character"})
        or ("base" in tokens and "mesh" in tokens)
    ):
        return True
    return False


def is_footwear_mesh_name(name):
    tokens = set(tokenize_name(name))
    return bool(tokens & _FOOTWEAR_TOKENS)


def _is_bare_hair_dyn_tokens(tokens):
    if not tokens or (tokens & _GARMENT_BODY_TOKENS):
        return False
    if ("hair" not in tokens) and (tokens & {"braid", "braids", "fringe"}) and (tokens & _NON_HAIR_TRIM_METAL_TOKENS):
        return False
    return bool(tokens & _HAIR_DYN_BARE_TOKENS) or any(pair <= tokens for pair in _HAIR_DYN_COMPOUND_PAIRS)


def _is_hair_base_tokens(tokens, low):
    if not tokens:
        return False
    dyn_hits = tokens & _HAIR_CROWN_DYN_TOKENS
    if dyn_hits and not (dyn_hits == {"top"} and bool(re.search(r"(?:^|[^a-z])haircap(?:[^a-z]|$)", low))):
        return False
    if tokens & _HAIR_BASE_ACC_EXCLUDE_TOKENS:
        return False
    if tokens & {
        "eyelash", "eyelashes", "lash", "lashes", "eyebrow", "eyebrows", "brow", "brows",
        "eyeball", "eyeballs", "cornea", "corneas", "sclera", "iris", "irises",
        "mouth", "mouthinner", "teeth", "tongue", "oral",
        "mask", "masks",
    }:
        return False
    if low.startswith("cap_") or low.startswith("cap "):
        return False
    is_hair_cap = ("haircap" in tokens) or ({"hair", "cap"} <= tokens)
    if (not is_hair_cap) and ("cap" in tokens):
        return False
    return (
        is_hair_cap
        or ("hair_base" in low)
        or ("hairbase" in tokens)
        or ("hair_crown" in low)
        or ("haircrown" in tokens)
        or ("scalp" in tokens)
        or ({"hair", "base"} <= tokens)
        or ({"hair", "crown"} <= tokens)
    )


def is_hair_base_mesh_name(name):
    tokens = set(tokenize_name(name))
    low = (name or "").lower()
    return _is_hair_base_tokens(tokens, low)


def _hair_acc_exclude_for_tokens(tokens):
    excl = _HAIR_ACC_EXCLUDE_TOKENS
    if tokens & _HAIR_EXPLICIT_STRAND_TOKENS:
        excl = excl - _HAIR_SHAPE_OVERRIDABLE_ACC
    elif (
        (("hair" in tokens) and bool(tokens & (_HAIR_CROWN_DYN_TOKENS | _HAIR_CARD_TOKENS)))
        or _is_bare_hair_dyn_tokens(tokens)
    ):
        excl = excl - {"crown", "cap"}
    return excl


def _is_hair_dynamic_tokens(tokens, low):
    if not tokens:
        return False
    acc_excl = _hair_acc_exclude_for_tokens(tokens)
    if (tokens & acc_excl) or ({"hair", "band"} <= tokens) or ({"head", "band"} <= tokens):
        return False
    if _is_hair_base_tokens(tokens, low):
        return False
    if tokens & _GARMENT_BODY_TOKENS:
        return False
    if ("hair" not in tokens) and (tokens & {"braid", "braids", "fringe"}) and (tokens & _NON_HAIR_TRIM_METAL_TOKENS):
        return False
    if tokens & {
        "eyelash", "eyelashes", "lash", "lashes", "eyebrow", "eyebrows", "brow", "brows",
        "eyeball", "eyeballs", "cornea", "corneas", "sclera", "iris", "irises",
        "mouth", "mouthinner", "teeth", "tongue", "oral",
        "mask", "masks",
    }:
        return False
    if "hair" in tokens:
        return True
    if (tokens & _HAIR_DYN_BARE_TOKENS) or any(pair <= tokens for pair in _HAIR_DYN_COMPOUND_PAIRS):
        return True
    if _is_animal_ear_tokens(tokens, low) and bool(tokens & {"peak", "peaks", "tuft", "tufts"}):
        return True
    return False


def is_hair_dynamic_mesh_name(name):
    tokens = set(tokenize_name(name))
    low = (name or "").lower()
    return _is_hair_dynamic_tokens(tokens, low)


def is_hair_card_mesh_name(name):
    tokens = set(tokenize_name(name))
    low = (name or "").lower()
    if not _is_hair_dynamic_tokens(tokens, low):
        return False
    return (
        ("hair_card" in low)
        or ("hair_wisp" in low)
        or ("hair_flyaway" in low)
        or ("hair" in tokens and bool(tokens & _HAIR_CARD_TOKENS))
    )


_is_hair_card_mesh_name = is_hair_card_mesh_name


def is_vol_core_non_hair_mesh_name(name):
    """Return True if mesh name carries an unconditional garment/organ/accessory or unqualified anatomical exclusion for volumetric cores."""
    m_toks = set(tokenize_name(name))
    if not m_toks:
        return False
    has_strict = (
        bool(m_toks & _VOL_CORE_STRICT_EXCLUDE)
        or (("head" in m_toks) and bool(m_toks & _VOL_CORE_HEAD_ACC_PAIR))
        or (("hair" in m_toks) and bool(m_toks & {"band", "bands", "pin", "pins", "clip", "clips", "tie", "ties", "cuff", "cuffs"}))
    )
    if has_strict:
        return True
    anat_hits = m_toks & _VOL_CORE_ANAT_QUALIFIERS
    if "hair" in m_toks:
        anat_hits = set()
    else:
        if (anat_hits & {"tail", "tails"}) and bool(m_toks & {"twin", "pony", "pig", "side"}):
            anat_hits = anat_hits - {"tail", "tails"}
        if (anat_hits & {"ear", "ears"}) and bool(m_toks & {"peak", "peaks", "tuft", "tufts"}):
            anat_hits = anat_hits - {"ear", "ears"}
    return bool(anat_hits)


def is_hair_base_vol_name(name):
    """Return True if mesh name designates a scalp/cap hair-base mesh (with or without volumetric core tokens)."""
    m_toks_raw = tokenize_name(name)
    if not m_toks_raw:
        return False
    if is_hair_base_mesh_name(name):
        return True
    if set(m_toks_raw) & _VOL_CORE_TOKENS:
        stripped = "_".join(t for t in m_toks_raw if t not in _VOL_CORE_TOKENS)
        if stripped and is_hair_base_mesh_name(stripped):
            return True
    return False


def is_hair_volume_core_name(mesh_name, mat_name=""):
    """Return True if (mesh_name, mat_name) designates a genuine hair volumetric core consistent with hair.py."""
    m_toks = set(tokenize_name(mesh_name))
    if not (m_toks & _VOL_CORE_TOKENS):
        return False
    if is_hair_base_vol_name(mesh_name):
        return False
    if is_vol_core_non_hair_mesh_name(mesh_name):
        return False
    return bool(is_hair_dynamic_mesh_name(mesh_name) or (mat_name and is_hair_dynamic_mesh_name(mat_name)))


def hair_segment_of_mesh_name(name, mat_name=""):
    """Classify a hair/headwear mesh into scalp 'base' or one of the 4 dynamic segments ('front'|'side'|'back'|'top'), or None."""
    tokens = set(tokenize_name(name))
    low = (name or "").lower()
    if not tokens:
        return None
    if is_hair_base_vol_name(name):
        return "base"
    if is_hair_cuff_anchor_name(name):
        return "top"
    role = _role_from_tokens(tokens, low, 0)
    if role == "headwear" or (
        role == "accessory"
        and (
            bool(tokens & _HAIR_ACC_PREFIXES)
            or bool(tokens & _HAIR_ACC_COMPOUND)
            or any(pair <= tokens for pair in _HAIR_COMPOUND_PAIRS)
        )
    ):
        return "top"
    is_vol_core = bool(mat_name) and is_hair_volume_core_name(name, mat_name)
    if not _is_hair_dynamic_tokens(tokens, low) and not is_vol_core:
        return None
    if (
        (tokens & {"front", "bang", "bangs", "fringe", "forelock", "forelocks"})
        or ({"fore", "lock"} <= tokens)
        or ({"fore", "locks"} <= tokens)
    ):
        return "front"
    if (
        (tokens & {"side", "cheek", "cheeks", "sidelock", "sidelocks", "cheeklock", "cheeklocks", "sideburn", "sideburns", "temple", "temples"})
        or ({"side", "burn"} <= tokens)
        or ({"side", "burns"} <= tokens)
        or ({"side", "lock"} <= tokens)
        or ({"side", "locks"} <= tokens)
        or ({"cheek", "lock"} <= tokens)
        or ({"cheek", "locks"} <= tokens)
    ):
        return "side"
    has_back_hair_tok = (
        bool(tokens & {"back", "braid", "braids", "ponytail", "ponytails", "twintail", "twintails", "pigtail", "pigtails", "odango"})
        or ({"pony", "tail"} <= tokens)
        or ({"pony", "tails"} <= tokens)
        or ({"twin", "tail"} <= tokens)
        or ({"twin", "tails"} <= tokens)
        or ({"pig", "tail"} <= tokens)
        or ({"pig", "tails"} <= tokens)
    )
    if (
        (tokens & {"top", "ahoge", "peak", "peaks", "tuft", "tufts", "arch", "arches"})
        or ("crown" in tokens and not has_back_hair_tok)
        or _is_animal_ear_tokens(tokens, low)
    ):
        return "top"
    return "back"


def is_hair_cuff_anchor_name(name):
    tokens = set(tokenize_name(name))
    if not tokens or (tokens & _GARMENT_BODY_TOKENS):
        return False
    if (
        (tokens & {"tiecuff", "tiecuffs", "hairtie", "hairties", "haircuff", "haircuffs", "scrunchie", "scrunchies"})
        or ({"tie", "cuff"} <= tokens)
        or ({"tie", "cuffs"} <= tokens)
    ):
        return True
    if tokens & _HAIR_EXPLICIT_STRAND_TOKENS:
        return False
    has_hair_ref = (
        ("hair" in tokens)
        or bool(tokens & _HAIR_DYN_BARE_TOKENS)
        or any(pair <= tokens for pair in _HAIR_DYN_COMPOUND_PAIRS)
    )
    return has_hair_ref and bool(tokens & {"tie", "ties", "cuff", "cuffs", "ribbon", "ribbons", "bow", "bows", "scrunchie", "scrunchies", "barrette", "barrettes"})


_is_hair_cuff_anchor_name = is_hair_cuff_anchor_name


def is_eye_shadow_name(name):
    tokens = set(tokenize_name(name))
    low = (name or "").lower()
    return (
        ("eye_shadow" in low)
        or ("eyeshadow" in low)
        or bool(tokens & {"eyeshadow", "eyeshadows"})
        or (bool(tokens & {"eye", "eyes"}) and bool(tokens & {"shadow", "shadows"}))
    )


_is_eye_shadow_name = is_eye_shadow_name


def is_cornea_name(name):
    tokens = set(tokenize_name(name))
    return bool(tokens & {"cornea", "corneas"})


_is_cornea_name = is_cornea_name


def is_lash_mesh_name(name):
    tokens = set(tokenize_name(name))
    return bool(tokens & {"lash", "lashes", "eyelash", "eyelashes"})


_is_lash_mesh_name = is_lash_mesh_name


def is_eyeball_name(name):
    tokens = set(tokenize_name(name))
    if not tokens or (tokens & _HEADWEAR_EYEWEAR_TOKENS):
        return False
    if is_eye_shadow_name(name) or is_cornea_name(name):
        return False
    if tokens & {
        "lash", "lashes", "eyelash", "eyelashes",
        "brow", "brows", "eyebrow", "eyebrows",
        "skin",
        "overlay", "overlays", "highlight", "highlights", "glint", "glints",
        "wet", "tear", "tears", "lid", "lids", "eyelid", "eyelids",
        "socket", "sockets", "crease", "liner", "eyeliner", "wear", "makeup",
        "patch", "patches", "caruncle", "eyeshadow", "eyeshadows", "eyewear",
    }:
        return False
    if tokens & {"face", "head"}:
        core_tokens = {
            t for t in tokens
            if not t.isdigit() and not re.fullmatch(r"(?:mesh|geo|prim|part|sub|obj)\d*", t)
        }
        has_side_tok = any(re.fullmatch(r"(?:l|r|left|right)\d*", t) for t in tokens)
        has_explicit_eye = (
            bool(tokens & {"eyeball", "eyeballs", "iris", "sclera"})
            or (bool(tokens & {"eye", "eyes"}) and has_side_tok)
            or (
                bool(core_tokens & {"eye", "eyes"})
                and core_tokens <= {"face", "head", "eye", "eyes", "mesh", "geo", "prim", "part", "sub", "obj", "main", "base"}
            )
        )
        if not has_explicit_eye:
            return False
    return bool(tokens & {"eye", "eyes", "eyeball", "eyeballs", "iris", "sclera"})


_is_eyeball_name = is_eyeball_name


def eye_side_from_name(name):
    """Determine explicit left/right eye side from mesh name tokens, or None if bilateral/ambiguous."""
    toks = set(tokenize_name(name))
    has_l = any(re.fullmatch(r"(?:left|l)\d*", t) for t in toks)
    has_r = any(re.fullmatch(r"(?:right|r)\d*", t) for t in toks)
    if has_l and not has_r:
        return "left"
    if has_r and not has_l:
        return "right"
    return None


_eye_side_from_name = eye_side_from_name

# --- Topology primitive role classification (from check_topology.py) ---

_HAIR_ACC_PREFIXES = {
    "hair", "head", "ponytail", "ponytails", "twintail", "twintails",
    "pigtail", "pigtails", "braid", "braids", "bang", "bangs", "fringe",
    "forelock", "forelocks", "sidelock", "sidelocks", "cheeklock", "cheeklocks",
    "ahoge", "sideburn", "sideburns", "odango",
}
_HAIR_ACC_SUFFIXES = {
    "ribbon", "ribbons", "bow", "bows", "tie", "ties", "cuff", "cuffs",
    "tiecuff", "tiecuffs", "pin", "pins", "clip", "clips",
    "ornament", "ornaments", "scrunchie", "scrunchies", "barrette", "barrettes",
    "comb", "combs", "hairpin", "hairpins", "hairclip", "hairclips",
    "bell", "bells", "flower", "flowers", "star", "stars",
    "charm", "charms", "brooch", "brooches", "pearl", "pearls",
    "jewel", "jewels", "gem", "gems", "accessory", "accessories",
}
_HAIR_ACC_COMPOUND = {
    "hairpin", "hairpins", "hairclip", "hairclips", "hairribbon", "hairribbons",
    "hairbow", "hairbows", "hairtie", "hairties", "hairornament", "hairornaments",
    "hairscrunchie", "hairscrunchies", "hairbarrette", "hairbarrettes", "haircomb", "haircombs",
    "haircuff", "haircuffs", "scrunchie", "scrunchies", "barrette", "barrettes",
}
_STRICT_HEADWEAR_TOKENS = {
    "beret", "headwear", "hat", "helmet", "headdress", "headband", "hairband",
    "crown", "tiara", "bonnet", "beanie", "hood", "visor", "veil", "veils",
    "halo", "halos", "turban",
}
_CLOTH_ROLE_TOKENS = {
    "skirt", "skirts", "dress", "dresses", "cape", "capes", "cloak", "cloaks", "coat", "coats",
    "overcoat", "overcoats", "undercoat", "raincoat", "waistcoat",
    "jacket", "jackets", "outerwear", "blouse", "blouses", "shirt", "shirts", "top", "bottom", "bottoms",
    "sweater", "sweaters", "hoodie", "hoodies", "vest", "vests", "pants", "trouser", "trousers", "short", "shorts",
    "bodysuit", "legging", "leggings", "suit", "robe", "bikini", "necktie", "swimsuit", "kimono", "obi",
    "corset", "corsets", "cincher", "cummerbund", "bodice", "peplum", "inlay", "inlays", "trim", "trims",
    "piping", "lace", "ruffle", "ruffles", "frill", "frills", "pleat", "pleats", "hem", "hems",
    "lapel", "lapels", "placket", "collar", "collars", "sash", "sashes", "ribbon", "ribbons",
    "bow", "bows", "tie", "ties", "sleeve", "sleeves", "sock", "socks", "stocking", "stockings",
    "tight", "tights", "glove", "gloves", "underwear", "lingerie", "apron", "aprons",
    "scarf", "scarves", "shawl", "shawls", "tassel", "tassels",
    "warmer", "warmers", "legwarmer", "legwarmers", "armwarmer", "armwarmers",
    "garment", "garments", "cloth", "clothes", "clothing", "armor", "armour",
}
_SKIN_COLLAR_EXPLICIT_GARMENT_TOKENS = {
    "suit", "suits", "dress", "dresses", "cloth", "clothes", "clothing",
    "shirt", "shirts", "blouse", "blouses", "coat", "coats",
    "overcoat", "overcoats", "undercoat", "raincoat", "waistcoat",
    "jacket", "jackets", "armor", "armour",
    "shoe", "shoes", "boot", "boots", "glove", "gloves", "sock", "socks",
    "garment", "garments",
}
_HAIR_COMPOUND_PAIRS = _HAIR_DYN_COMPOUND_PAIRS


def _role_from_tokens(toks, low, ntris):
    is_animal_ear = _is_animal_ear_tokens(toks, low)
    if toks & {"lash", "lashes", "eyelash", "eyelashes", "brow", "brows", "eyebrow", "eyebrows"}:
        return "face_detail"
    if (
        (toks & {"eyepatch", "eyewear", "glasses", "sunglasses", "goggles", "headphones", "headset",
                 "mask", "masks", "earring", "earrings"})
        or _is_eye_compound_hardware(toks)
        or ("head" in toks and bool(toks & {"phone", "phones", "set"}))
        or ({"ear", "ring"} <= toks)
        or ({"ear", "rings"} <= toks)
    ):
        return "hardware"
    if (
        (toks & {"mouthinner", "teeth", "tongue", "oral", "gum", "gums"})
        or ({"mouth", "inner"} <= toks)
        or ("mouth" in toks and "skin" not in toks)
    ):
        return "mouth_inner"
    has_explicit_hair_strand = bool(toks & _HAIR_EXPLICIT_STRAND_TOKENS)
    has_hair_acc_prefix = bool(toks & _HAIR_ACC_PREFIXES) or any(pair <= toks for pair in _HAIR_COMPOUND_PAIRS)
    is_bare_tiecuff = (
        not (toks & _GARMENT_BODY_TOKENS)
        and (bool(toks & {"tiecuff", "tiecuffs"}) or ({"tie", "cuff"} <= toks) or ({"tie", "cuffs"} <= toks))
    )
    if (
        (toks & _HAIR_ACC_COMPOUND)
        or is_bare_tiecuff
        or (
            not has_explicit_hair_strand
            and not (toks & _STRICT_HEADWEAR_TOKENS)
            and has_hair_acc_prefix
            and bool(toks & _HAIR_ACC_SUFFIXES)
        )
    ):
        return "accessory"
    if _is_hair_base_tokens(toks, low):
        return "hair_base"
    is_hair_crown_dyn = bool(toks & _HAIR_CROWN_DYN_TOKENS) or has_explicit_hair_strand
    headwear_role_toks = set(_STRICT_HEADWEAR_TOKENS) | {"cap"}
    if toks & {"knee", "shoulder", "elbow", "toe", "heel", "shoe", "boot", "hub", "end", "joint"}:
        headwear_role_toks = headwear_role_toks - {"cap"}
    if (
        (("hair" in toks) and is_hair_crown_dyn)
        or (has_explicit_hair_strand and not (toks & _GARMENT_BODY_TOKENS))
        or _is_bare_hair_dyn_tokens(toks)
    ):
        headwear_role_toks = headwear_role_toks - {"crown", "cap"}
    if (
        (toks & headwear_role_toks)
        or ({"hair", "band"} <= toks)
        or ("head" in toks and bool(toks & {"dress", "gear", "piece", "wrap", "scarf", "band", "wear"}))
    ):
        return "headwear"
    if (
        (toks & {
            "eyeliner", "liner", "liners", "eyeshadow", "eyeshadows",
            "eyelash", "eyelashes", "lash", "lashes",
            "brow", "brows", "eyebrow", "eyebrows", "caruncle",
            "lid", "lids", "eyelid", "eyelids",
        })
        or (
            bool(toks & {"eye", "eyes", "eyeball", "eyeballs", "iris", "irises", "cornea", "corneas", "sclera", "pupil", "pupils"})
            and bool(toks & {
                "shadow", "shadows",
                "highlight", "highlights", "glint", "glints",
                "overlay", "overlays", "tear", "tears", "wet",
                "socket", "sockets", "crease", "caruncle", "makeup",
            })
        )
    ):
        return "face_detail"
    if (
        (toks & {"eyeball", "eyeballs", "iris", "irises", "cornea", "corneas", "sclera", "eye", "eyes"})
        or bool(re.search(r"\beye_[lr]\b", low))
    ) and not (toks & {"lid", "lids", "eyelid", "eyelids", "patch", "patches", "wear", "makeup"}):
        return "eye"
    if toks & _FOOTWEAR_TOKENS:
        return "footwear"
    if (
        (not is_animal_ear)
        and (toks & {"face", "head"})
        and not _is_head_compound_accessory(toks)
        and not (toks & {"cloth", "collar", "ribbon", "bow", "tie", "garment", "armor", "armour", "hair"})
    ):
        return "face_skin"
    if _is_hair_dynamic_tokens(toks, low):
        return "hair_dynamic"
    if (toks & {"buckle", "buckles", "button", "buttons", "zip", "zipper", "clasp", "clasps",
                "pin", "pins", "clip", "clips", "badge", "badges", "ring", "rings", "chain", "chains",
                "rivet", "rivets", "metal", "jewelry", "jewel", "brooch", "charm", "bell", "hardware",
                "harness", "harnesses", "pauldron", "pauldrons", "bracer", "bracers", "guard", "guards", "pad", "pads"}) and ntris < 1200:
        return "hardware"
    cloth_hits = toks & _CLOTH_ROLE_TOKENS
    if ("skin" in toks) and not (toks & _SKIN_COLLAR_EXPLICIT_GARMENT_TOKENS):
        cloth_hits = cloth_hits - {"collar", "collars"}
    if cloth_hits:
        return "cloth"
    if toks & {"buckle", "buckles", "button", "buttons", "zip", "zipper", "clasp", "clasps", "pin", "pins",
               "clip", "clips", "badge", "badges", "ring", "rings", "chain", "chains", "brooch", "brooches",
               "emblem", "emblems", "cross", "crosses", "pouch", "bag", "belt", "belts", "strap", "straps",
               "band", "bands", "hardware", "prop", "acs", "ornament", "ornaments",
               "accent", "accents", "deco", "decor", "charm", "charms", "accessory", "accessories",
               "harness", "harnesses", "pauldron", "pauldrons", "bracer", "bracers", "guard", "guards", "pad", "pads"}:
        return "hardware"
    if (
        (not is_animal_ear)
        and not (toks & _GARMENT_BODY_TOKENS)
        and (
            (toks & {"body", "skin", "torso", "nude", "basebody", "avatar", "basemesh", "character"})
            or ({"base", "mesh"} <= toks)
        )
        and not (
            toks & {"acs", "prop", "belt", "bag", "pouch", "buckle", "tail", "tails", "wing", "wings", "horn", "horns", "antler", "antlers"}
        )
    ):
        return "body_skin"
    return None


def classify_primitive(mesh_name, mat_name, ntris, bbox_extents, has_tex=False):
    ml = (mesh_name or "").lower()
    mt = (mat_name or "").lower()
    m_toks = tokenize_set(mesh_name)
    t_toks = tokenize_set(mat_name)

    if (
        "ink_hull" in ml or "outline_hull" in ml or "inverted_hull" in ml
        or "ink_hull" in mt or "outline_hull" in mt or "inverted_hull" in mt
        or ((not has_tex) and ((m_toks & {"outline"}) or (t_toks & {"outline", "contour"})))
    ):
        return "outline"

    # Hair base with volumetric token (e.g. Hair_Base_Volume / Scalp_Volume / HairCap_Fluff) -> hair_base
    if is_hair_base_vol_name(mesh_name):
        return "hair_base"

    # Prioritize mesh name tokens before falling back to material tokens
    role = _role_from_tokens(m_toks, ml, ntris)
    if role is not None:
        return role

    # Volumetric core mesh bound to dynamic hair material (e.g. Cloud_Core + Mat_Hair_Dynamic)
    if is_hair_volume_core_name(mesh_name, mat_name):
        return "hair_dynamic"

    toks = m_toks | t_toks
    role = _role_from_tokens(toks, f"{ml} {mt}".strip(), ntris)
    if role == "hair_dynamic" and (m_toks & _VOL_CORE_TOKENS) and is_vol_core_non_hair_mesh_name(mesh_name):
        role = None
    if role is not None:
        return role

    if ntris < 400:
        return "hardware"
    return "other"
