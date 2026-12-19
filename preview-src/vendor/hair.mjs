// Read-only extract of the 1.0.0-v1 viewer's hair classifications.
function isOutlineMesh(obj) {
  if (obj?.isOutline === true) return true;
  if (!obj?.material) return false;
  const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
  return mats.length > 0 && mats.every(m => m?.isOutline === true);
}

export const normTokens = s =>
  (s || '').replace(/matcap/gi, m => m[0] + 'atcap').replace(/([a-z0-9])([A-Z])/g, '$1_$2').toLowerCase();

const HAIR_FACE_PART_EXCLUDE_RE =
  /(?:^|[^a-z])(?:eye_?lash(?:es)?|lash(?:es)?|eye_?brows?|brows?|eye_?balls?|corneas?|sclera|iris(?:es)?|pupils?|eye_?shadows?|eye_?liners?|mouths?|mouth_?inner|teeth|tongue|oral|masks?)(?:[^a-z]|$)/i;
const HAIR_HARDWARE_EXCLUDE_RE =
  /(?:^|[^a-z])(?:head_?phones?|head_?sets?|ear_?rings?|ear_?cuffs?|face_?masks?|eye_?patch(?:es)?|eye_?wear|sun_?glasses|glasses|goggles|monocles?)(?:[^a-z]|$)/i;
const CLOTHING_TIE_PREFIX_RE =
  /(?:^|[^a-z])(?:shirts?|blouses?|sleeves?|coats?|jackets?|(?<!head_)dress(?:es)?|skirts?|vests?|pants|trousers?|sweaters?|hoodies?|garments?|cloth(?:ing|es)?|shoes?|boots?|sandals?|heels?|sneakers?|loafers?|footwear|gloves?|(?<!head_)scarf|(?<!head_)scarves|shawls?|capes?|cloaks?|sash(?:es)?|belts?|tassels?|trims?|corsets?|aprons?|kimonos?|obis?|bodice|robes?|suits?|body_?suits?|stockings?|socks?|tights|leggings?|uniforms?|armor|armour)(?:[^a-z]|$)/i;
const NON_HAIR_TRIM_METAL_RE =
  /(?:^|[^a-z])(?:gold(?:en)?|silver|brass|bronze|copper|metal(?:lic)?|cord|rope|lace|piping|epaulettes?|embroidery|uniforms?|military)(?:[^a-z]|$)/i;
const HAIR_BASE_DYN_EXCLUDE_RE =
  /(?:^|[^a-z])(?:front|bangs?|fringe|fore_?locks?|side|cheeks?|side_?locks?|cheek_?locks?|side_?burns?|temples?|back|top|ahoge|peaks?|tufts?|arch(?:es)?|dynamic|inner|cards?|wisps?|flyaways?|strands?|locks?|curls?|clumps?|canopy|curtain|mane|volume|braids?|tails?|pony_?tails?|twin_?tails?|pig_?tails?|side_?tails?|odangos?|buns?|bob|afro)(?:[^a-z]|$)/i;
const HAIR_BASE_ACC_EXCLUDE_RE =
  /(?:^|[^a-z])(?:hats?|berets?|helmets?|hoods?|head_?wear|head_?dress(?:es)?|head_?scar(?:f|ves)|head_?bands?|hair_?bands?|bonnets?|beanies?|tiaras?|veils?|turbans?|visors?|halos?|ribbons?|bows?|pins?|clips?|combs?|ties?|cuffs?|tie_?cuffs?|ornaments?|scrunchies?|barrettes?|flowers?|bells?|stars?|brooch(?:es)?|charms?|jewels?|jewelry|gems?|pearls?|accessories|accessory|acs)(?:[^a-z]|$)/i;
const EXPLICIT_HEADWEAR_RE =
  /(?:^|[^a-z])(?:hats?|berets?|helmets?|hoods?|head_?wear|head_?dress(?:es)?|head_?scar(?:f|ves)|head_?wraps?|head_?gear|head_?pieces?|head_?bands?|hair_?bands?|bonnets?|beanies?|tiaras?|veils?|turbans?|visors?|halos?)(?:[^a-z]|$)/i;
const HAIR_BAND_PAIR_RE1 = /(?:^|[^a-z])(?:hair|head)(?:[^a-z]|$)/i;
const HAIR_BAND_PAIR_RE2 = /(?:^|[^a-z])bands?(?:[^a-z]|$)/i;
const HAIR_BAND_NON_HEADWEAR_EXCL_RE =
  /(?:^|[^a-z])(?:(?:arm|wrist|hand|leg|thigh|calf|ankle|foot|waist|hip|chest|bust|torso|neck|shoulder|elbow|knee)_?bands?|(?:arm|wrist|leg|thigh|ankle|waist|hip|chest|torso|neck|sleeve|shirt|blouse|jacket|coat|skirt|pants|trousers|vest|sweater|hoodie|corset|apron|sock|stocking|shoe|boot|glove|garment|armor|armour)s?)(?:[^a-z]|$)/i;
const isNonContigHairBand = s =>
  !HAIR_BAND_NON_HEADWEAR_EXCL_RE.test(s) &&
  !HAIR_FACE_PART_EXCLUDE_RE.test(s) &&
  !HAIR_HARDWARE_EXCLUDE_RE.test(s) &&
  HAIR_BAND_PAIR_RE1.test(s) &&
  HAIR_BAND_PAIR_RE2.test(s);
const isExplicitHeadwear = s => EXPLICIT_HEADWEAR_RE.test(s) || isNonContigHairBand(s);
const GUARDED_CAP_CROWN_RE =
  /(?:^|[^a-z])(?:(?<!(?:knee|shoulder|elbow|toe|heel|shoe|boot|hub|end|joint)_)caps?|crowns?)(?:[^a-z]|$)/i;
const HAIR_EXPLICIT_STRAND_RE =
  /(?:^|[^a-z])(?:curls?|canopy|curtain|ahoge|strands?|wisps?|cards?|locks?|clumps?|tufts?|flyaways?|mane|fore_?locks?)(?:[^a-z]|$)/i;
const HAIR_CORE_RE =
  /(?:^|[^a-z])(?:hairs?|hair_?inner|hair_?tails?|bangs?|fringe|fore_?locks?|side_?locks?|cheek_?locks?|ahoge|pony_?tails?|twin_?tails?|pig_?tails?|side_?tails?|braids?|side_?burns?|odangos?|(?:cat|neko|bunny|fox|kitsune|wolf)_?ears?_(?:peaks?|tufts?))(?:[^a-z]|$)/i;
const HAIR_ACC_COMPOUND_RE =
  /(?:^|[^a-z])(?:hair_?(?:pins?|clips?|bows?|ribbons?|ornaments?|cuffs?|ties?|combs?|scrunchies?|barrettes?|bells?|flowers?|stars?|charms?|brooch(?:es)?|pearls?|jewels?|gems?|accessor(?:y|ies))|scrunchies?|barrettes?|head_?(?:ribbons?|bows?|ornaments?|bells?|flowers?|stars?|charms?|brooch(?:es)?|pearls?|jewels?|gems?|accessor(?:y|ies))|(?:pony|twin|pig|side)_?tails?_?(?:ribbons?|bows?|ties?|cuffs?|ornaments?|scrunchies?|barrettes?|bells?|flowers?|stars?|charms?|brooch(?:es)?|pearls?|jewels?|gems?|accessor(?:y|ies))|(?:ribbons?|bows?|pins?|clips?|combs?|ornaments?|bells?|flowers?|stars?|charms?|brooch(?:es)?|pearls?|jewels?|gems?|accessor(?:y|ies))_?hair)(?:[^a-z]|$)/i;
const HAIR_ACC_PREFIX_RE =
  /(?:^|[^a-z])(?:hairs?|heads?|hair_?tails?|pony_?tails?|twin_?tails?|pig_?tails?|side_?tails?|bangs?|fringe|fore_?locks?|side_?locks?|cheek_?locks?|ahoge|braids?|side_?burns?|odangos?)(?:[^a-z]|$)/i;
const HAIR_ACC_SUFFIX_RE =
  /(?:^|[^a-z])(?:ribbons?|bows?|ties?|cuffs?|tie_?cuffs?|pins?|clips?|ornaments?|scrunchies?|barrettes?|combs?|bells?|flowers?|stars?|charms?|brooch(?:es)?|pearls?|jewels?|gems?|accessor(?:y|ies))(?:[^a-z]|$)/i;
const TIE_CUFF_RE = /(?:^|[^a-z])tie_?cuffs?(?:[^a-z]|$)/i;
const GENERIC_MESH_NAME_RE = /^(?:mesh|geo|prim|primitive|part|sub|submesh|node|obj|outline)(?:[_\-]?\d+)?$/i;
const GENERIC_PARENT_NAME_RE =
  /^(?:aux_?scene|scene|root|root_?node|world|armature|skeleton|vrm|avatar|model|character|group|container|empty|head|neck|chest|upper_?chest|spine|hips)(?:[_\-]?\d+)?$/i;
const EXPLICIT_NON_HAIR_MAT_RE =
  /(?:^|[^a-z])(?:body|base_?body|skin|torso|face|eye|eyes|eye_?balls?|iris(?:es)?|pupils?|corneas?|sclera|eye_?shadows?|eye_?liners?|brows?|eye_?brows?|lash(?:es)?|eye_?lash(?:es)?|mouths?|mouth_?inner|teeth|tongue|dress(?:es)?|shirts?|blouses?|skirts?|sleeves?|coats?|jackets?|pants|trousers?|shoes?|boots?|socks?|gloves?|collars?|scarf|scarves|capes?|cloaks?|belts?|armor|armour|head_?phones?|head_?sets?|ear_?rings?|ear_?cuffs?|masks?|glasses|goggles)(?:[^a-z]|$)/i;
const NON_HAIR_PARENT_HOST_RE =
  /(?:^|[^a-z])(?:body|skin|face|head_?skin|torso|limbs?|hands?|feet|shoes?|boots?|(?<!head_)dress(?:es)?|skirts?|shirts?|pants|jackets?|coats?|cloth(?:ing|es)?|garments?|eyes?)(?:[^a-z]|$)/i;
const VOL_CORE_TOKEN_RE = /(?:^|[^a-z])(?:core|volume|cloud|fluff)(?:[^a-z]|$)/i;
const VOL_CORE_STRICT_EXCL_RE =
  /(?:^|[^a-z])(?:collars?|skirts?|coats?|dress(?:es)?|capes?|cloaks?|sleeves?|shirts?|jackets?|blouses?|vests?|sweaters?|hoodies?|pants|trousers?|garments?|cloth(?:ing|es)?|shoes?|boots?|socks?|stockings?|tights|gloves?|aprons?|ribbons?|bows?|scarf|scarves|shawls?|belts?|sash(?:es)?|hats?|berets?|helmets?|glasses|wings?|horns?|antlers?|halos?|brows?|eye_?brows?|lash(?:es)?|eye_?lash(?:es)?|body|eyes?|eye_?balls?|corneas?|iris(?:es)?|sclera|mouths?|teeth|tongue|hands?|foot|feet|legs?|arms?|torso|tie_?cuffs?|hair_?pins?|hair_?clips?|hair_?ties?|hair_?ribbons?|hair_?bows?|scrunchies?|barrettes?|head_?bands?|hair_?bands?|head_?dress(?:es)?|head_?scar(?:f|ves)|head_?gear|head_?phones?|head_?sets?|head_?wear|head_?wraps?|head_?pieces?)(?:[^a-z]|$)/i;
const VOL_CORE_ANAT_QUAL_RE = /(?:^|[^a-z])(?:head|face|neck|shoulders?|chest|waist|hips?|tails?|ears?)(?:[^a-z]|$)/i;

function isVolCoreNonHairName(s) {
  if (!s) return false;
  if (VOL_CORE_STRICT_EXCL_RE.test(s)) return true;
  if (/(?:^|[^a-z])head(?:[^a-z]|$)/i.test(s) && /(?:^|[^a-z])(?:bands?|gear|dress(?:es)?|scarf|scarves|wraps?|phones?|sets?|wear|pieces?)(?:[^a-z]|$)/i.test(s)) return true;
  if (/(?:^|[^a-z])hair(?:[^a-z]|$)/i.test(s) && /(?:^|[^a-z])(?:bands?|pins?|clips?|ties?|cuffs?)(?:[^a-z]|$)/i.test(s)) return true;
  if (/(?:^|[^a-z])hair(?:[^a-z]|$)/i.test(s)) return false;
  let rem = s;
  if (/(?:^|[^a-z])(?:twin|pony|pig|side)(?:[^a-z]|$)/i.test(s)) {
    rem = rem.replace(/(?:^|[^a-z])tails?(?=[^a-z]|$)/gi, ' ');
  }
  if (/(?:^|[^a-z])(?:peaks?|tufts?)(?:[^a-z]|$)/i.test(s)) {
    rem = rem.replace(/(?:^|[^a-z])ears?(?=[^a-z]|$)/gi, ' ');
  }
  return VOL_CORE_ANAT_QUAL_RE.test(rem);
}

function isHairBaseVolName(rawName) {
  const low = normTokens(rawName);
  if (!low || !VOL_CORE_TOKEN_RE.test(low)) return false;
  const stripped = low.replace(/(?:^|[^a-z])(?:core|volume|cloud|fluff)(?=[^a-z]|$)/gi, ' ').replace(/[^a-z0-9]+/g, '_').replace(/^_+|_+$/g, '');
  return Boolean(stripped) && classifyHairSegmentDetailed(stripped).seg === 'base';
}

function volCoreExplicitDir(low) {
  if (/(?:^|[^a-z])(?:front|bangs?|fringe|fore_?locks?)(?:[^a-z]|$)/i.test(low)) return 'front';
  if (/(?:^|[^a-z])(?:side|cheeks?|side_?locks?|cheek_?locks?|side_?burns?|temples?)(?:[^a-z]|$)/i.test(low)) return 'side';
  if (/(?:^|[^a-z])(?:top|ahoge|peaks?|tufts?|arch(?:es)?)(?:[^a-z]|$)/i.test(low)) return 'top';
  if (/(?:^|[^a-z])(?:back|braids?|pony_?tails?|twin_?tails?|pig_?tails?|odangos?)(?:[^a-z]|$)/i.test(low)) return 'back';
  return null;
}

function isVolCoreMatHairObj(rawName, mats) {
  const low = normTokens(rawName);
  if (!low || !VOL_CORE_TOKEN_RE.test(low)) return false;
  if (isHairBaseVolName(rawName) || isVolCoreNonHairName(low)) return false;
  return mats.some(m => {
    if (!m?.name) return false;
    const d = classifyHairSegmentDetailed(m.name);
    return Boolean(d.seg && d.seg !== 'base' && d.isHair);
  });
}

function volCoreSegmentDir(low, mats = []) {
  const meshDir = volCoreExplicitDir(low);
  if (meshDir) return meshDir;
  if (Array.isArray(mats)) {
    for (const m of mats) {
      if (!m?.name) continue;
      const d = classifyHairSegmentDetailed(m.name);
      if (!d.seg || d.seg === 'base' || !d.isHair) continue;
      if (d.seg !== 'back' || volCoreExplicitDir(normTokens(m.name)) === 'back') return d.seg;
    }
  }
  return 'back';
}

export function isGenericMeshName(rawName) {
  const low = normTokens(rawName);
  return !low || GENERIC_MESH_NAME_RE.test(low);
}

function stripOutlineMarkers(rawName) {
  return normTokens(rawName)
    .replace(/(?:^|[^a-z0-9])(?:mtoon_?outline|inverted_?hull|outline_?hull|ink_?hull|outline|contour)(?:[_\-]?\d+)?(?=$|[^a-z0-9])/gi, ' ')
    .replace(/(?:^|[^a-z0-9])hull(?:[_\-]?\d+)?$/gi, '')
    .replace(/^[^a-z0-9]+|[^a-z0-9]+$/g, '');
}

function isGenericOutlineName(rawName) {
  if (isGenericMeshName(rawName)) return true;
  const stripped = stripOutlineMarkers(rawName);
  return !stripped || GENERIC_MESH_NAME_RE.test(stripped);
}

function classifyHairSegmentDetailed(rawName) {
  const low = normTokens(rawName);
  if (!low) return { seg: null, isHair: false };
  if (HAIR_HARDWARE_EXCLUDE_RE.test(low) || HAIR_FACE_PART_EXCLUDE_RE.test(low)) return { seg: null, isHair: false };
  if (isHairBaseVolName(rawName)) return { seg: 'base', isHair: true };

  const isGarmentBody = CLOTHING_TIE_PREFIX_RE.test(low);
  const isClothingTieCuff = isGarmentBody && TIE_CUFF_RE.test(low);

  const isFusedHairCapTop =
    /(?:^|[^a-z])haircap_top(?:[^a-z]|$)/i.test(rawName || '') &&
    !/(?:^|[^a-z])(?:front|bangs?|fringe|fore_?locks?|side|cheeks?|side_?locks?|cheek_?locks?|side_?burns?|temples?|back|ahoge|peaks?|tufts?|arch(?:es)?|dynamic|inner|cards?|braids?|tails?|odangos?)(?:[^a-z]|$)/i.test(low);
  const isBase =
    (!HAIR_BASE_DYN_EXCLUDE_RE.test(low) || isFusedHairCapTop) &&
    !HAIR_BASE_ACC_EXCLUDE_RE.test(low) &&
    !isExplicitHeadwear(low) &&
    !/^cap(?:_| |$)/.test(low) &&
    (/(?:^|[^a-z])(?:hair_?base|hair_?scalp|scalp|hair_?cap|hair_?crown|hair_?whorl)(?:[^a-z]|$)/i.test(low) ||
      (/(?:^|[^a-z])hair(?:[^a-z]|$)/i.test(low) && /(?:^|[^a-z])(?:cap|crown|base|scalp|whorl)(?:[^a-z]|$)/i.test(low)));
  if (isBase) return { seg: 'base', isHair: true };

  if (isExplicitHeadwear(low)) return { seg: 'top', isHair: false };

  const hasHairCore = HAIR_CORE_RE.test(low) || HAIR_EXPLICIT_STRAND_RE.test(low);
  if (GUARDED_CAP_CROWN_RE.test(low) && !hasHairCore && !/(?:^|[^a-z])scalp(?:[^a-z]|$)/i.test(low)) {
    return { seg: 'top', isHair: false };
  }

  const isHairAcc =
    !isGarmentBody &&
    !isClothingTieCuff &&
    !HAIR_EXPLICIT_STRAND_RE.test(low) &&
    (HAIR_ACC_COMPOUND_RE.test(low) ||
      TIE_CUFF_RE.test(low) ||
      (HAIR_ACC_PREFIX_RE.test(low) && HAIR_ACC_SUFFIX_RE.test(low)));
  if (isHairAcc) return { seg: 'top', isHair: false };

  if (isGarmentBody) return { seg: null, isHair: false };
  if (
    !/(?:^|[^a-z])hairs?(?:[^a-z]|$)/i.test(low) &&
    /(?:^|[^a-z])(?:braids?|fringe)(?:[^a-z]|$)/i.test(low) &&
    NON_HAIR_TRIM_METAL_RE.test(low)
  ) {
    return { seg: null, isHair: false };
  }

  if (!HAIR_CORE_RE.test(low)) return { seg: null, isHair: false };
  if (/(?:^|[^a-z])(?:front|bangs?|fringe|fore_?locks?)(?:[^a-z]|$)/i.test(low)) return { seg: 'front', isHair: true };
  if (/(?:^|[^a-z])(?:side|cheeks?|side_?locks?|cheek_?locks?|side_?burns?|temples?)(?:[^a-z]|$)/i.test(low)) return { seg: 'side', isHair: true };
  if (
    /(?:^|[^a-z])(?:top|ahoge|peaks?|tufts?|arch(?:es)?|(?:cat|neko|bunny|fox|kitsune|wolf)_?ears?)(?:[^a-z]|$)/i.test(low) ||
    (/(?:^|[^a-z])crown(?:[^a-z]|$)/i.test(low) && !/(?:^|[^a-z])(?:back|braids?|pony_?tails?|twin_?tails?|pig_?tails?|odangos?)(?:[^a-z]|$)/i.test(low))
  ) {
    return { seg: 'top', isHair: true };
  }
  return { seg: 'back', isHair: true };
}

export function classifyHairSegmentName(rawName) {
  return classifyHairSegmentDetailed(rawName).seg;
}

export function resolveMeshHairSegment(obj) {
  if (!obj) return null;
  const direct = classifyHairSegmentName(obj.name);
  if (direct) return direct;
  const outline = isOutlineMesh(obj);
  const generic = isGenericMeshName(obj.name);
  const rawMats = Array.isArray(obj.material) ? obj.material : [obj.material];
  const mats = rawMats.filter(m => m && (outline || !m.isOutline));
  if (!generic && !outline) {
    if (isVolCoreMatHairObj(obj.name, mats)) {
      return volCoreSegmentDir(normTokens(obj.name), mats);
    }
    return null;
  }
  if (outline && !isGenericOutlineName(obj.name)) {
    const hostFromSelf = stripOutlineMarkers(obj.name);
    if (hostFromSelf && !isGenericMeshName(hostFromSelf) && !isGenericOutlineName(hostFromSelf)) {
      const hs = classifyHairSegmentName(hostFromSelf);
      if (hs) return hs;
      if (isVolCoreMatHairObj(hostFromSelf, mats)) {
        return volCoreSegmentDir(normTokens(hostFromSelf), mats);
      }
      return null;
    }
  }
  let matSeg = null;
  let hasExplicitNonHairMat = false;
  for (const m of mats) {
    if (!matSeg) {
      const ms = classifyHairSegmentName(m.name);
      if (ms) matSeg = ms;
    }
    if (m.name && EXPLICIT_NON_HAIR_MAT_RE.test(normTokens(m.name))) {
      hasExplicitNonHairMat = true;
    }
  }
  const getParentCombinedMats = () => {
    const pRaw = obj.parent?.material;
    if (!pRaw) return mats;
    const pList = (Array.isArray(pRaw) ? pRaw : [pRaw]).filter(m => m && !m.isOutline);
    return pList.length > 0 ? [...mats, ...pList] : mats;
  };
  if (outline) {
    if (hasExplicitNonHairMat && !matSeg) return null;
    if (obj.parent?.name) {
      const parentHost = stripOutlineMarkers(obj.parent.name);
      if (
        parentHost &&
        !isGenericMeshName(parentHost) &&
        !isGenericOutlineName(parentHost) &&
        !GENERIC_PARENT_NAME_RE.test(parentHost)
      ) {
        const ps = classifyHairSegmentName(parentHost);
        if (ps) return ps;
        const pMats = getParentCombinedMats();
        if (isVolCoreMatHairObj(parentHost, pMats)) {
          return volCoreSegmentDir(normTokens(parentHost), pMats);
        }
        if (
          HAIR_FACE_PART_EXCLUDE_RE.test(parentHost) ||
          HAIR_HARDWARE_EXCLUDE_RE.test(parentHost) ||
          NON_HAIR_PARENT_HOST_RE.test(parentHost) ||
          (VOL_CORE_TOKEN_RE.test(parentHost) && isVolCoreNonHairName(parentHost))
        ) {
          return null;
        }
      }
    }
    return matSeg;
  }
  if (matSeg) return matSeg;
  if (!hasExplicitNonHairMat && generic && obj.parent?.name && !isGenericMeshName(obj.parent.name)) {
    const ps = classifyHairSegmentName(obj.parent.name);
    if (ps) return ps;
    const pMats = getParentCombinedMats();
    if (isVolCoreMatHairObj(obj.parent.name, pMats)) {
      return volCoreSegmentDir(normTokens(obj.parent.name), pMats);
    }
  }
  return null;
}
