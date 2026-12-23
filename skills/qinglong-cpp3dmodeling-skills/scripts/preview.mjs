import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';
import { bindMToonTangents } from './mtoon_tangents.mjs';

const $ = selector => document.querySelector(selector);
const angle = THREE.MathUtils.degToRad;

const SVG_NS = 'http://www.w3.org/2000/svg';
const ICON_SPECS = {
  box: [
    ['path', { d: 'M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z' }],
    ['path', { d: 'm3.3 7 8.7 5 8.7-5' }],
    ['path', { d: 'M12 22V12' }],
  ],
  sun: [
    ['circle', { cx: '12', cy: '12', r: '4' }],
    ['path', { d: 'M12 2v2' }],
    ['path', { d: 'M12 20v2' }],
    ['path', { d: 'm4.93 4.93 1.41 1.41' }],
    ['path', { d: 'm17.66 17.66 1.41 1.41' }],
    ['path', { d: 'M2 12h2' }],
    ['path', { d: 'M20 12h2' }],
    ['path', { d: 'm6.34 17.66-1.41 1.41' }],
    ['path', { d: 'm19.07 4.93-1.41 1.41' }],
  ],
  rotateCcw: [
    ['path', { d: 'M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8' }],
    ['path', { d: 'M3 3v5h5' }],
  ],
  rotate3d: [
    ['path', { d: 'M16.466 7.5C15.643 4.237 13.952 2 12 2 9.239 2 7 6.477 7 12s2.239 10 5 10c.342 0 .677-.069 1-.2' }],
    ['path', { d: 'm15.194 13.707 3.814 1.86-1.86 3.814' }],
    ['path', { d: 'M19 15.57c-1.804.885-4.274 1.43-7 1.43-5.523 0-10-2.239-10-5s4.477-5 10-5c4.838 0 8.873 1.718 9.8 4' }],
  ],
  pause: [
    ['rect', { x: '14', y: '4', width: '4', height: '16', rx: '1' }],
    ['rect', { x: '6', y: '4', width: '4', height: '16', rx: '1' }],
  ],
  camera: [
    ['path', { d: 'M14.5 4h-5L7 7H4a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2V9a2 2 0 0 0-2-2h-3l-2.5-3z' }],
    ['circle', { cx: '12', cy: '13', r: '3' }],
  ],
};

function svgIcon(name) {
  const svg = document.createElementNS(SVG_NS, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke', 'currentColor');
  svg.setAttribute('stroke-width', '1.8');
  svg.setAttribute('stroke-linecap', 'round');
  svg.setAttribute('stroke-linejoin', 'round');
  svg.setAttribute('aria-hidden', 'true');
  for (const [tag, attrs] of ICON_SPECS[name] || []) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    svg.appendChild(el);
  }
  return svg;
}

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
  if (isHairBaseVolName(rawName)) return { seg: 'base', isHair: true };
  if (HAIR_HARDWARE_EXCLUDE_RE.test(low) || HAIR_FACE_PART_EXCLUDE_RE.test(low)) return { seg: null, isHair: false };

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

function configureModelMeshes(root) {
  root.traverse(o => {
    if (o.isSkinnedMesh) o.frustumCulled = false;
    if (!o.isMesh) return;
    if (isOutlineMesh(o)) {
      o.castShadow = false;
      o.receiveShadow = false;
    } else {
      o.castShadow = true;
      o.receiveShadow = true;
      if (Array.isArray(o.material)) {
        for (const m of o.material) {
          if (m?.isOutline === true) m.shadowSide = THREE.BackSide;
        }
      }
    }
  });
}

export async function decodeBase64ToArrayBuffer(b64) {
  if (!b64) return new ArrayBuffer(0);
  if (typeof Uint8Array.fromBase64 === 'function') {
    try {
      return Uint8Array.fromBase64(b64).buffer;
    } catch { /* fall through to fetch / chunked atob */ }
  }
  if (typeof fetch === 'function' && b64.length <= 1024 * 1024) {
    try {
      const res = await fetch('data:application/octet-stream;base64,' + b64);
      if (res.ok) return await res.arrayBuffer();
    } catch { /* fall through to chunked atob */ }
  }
  let clean = /\s/.test(b64) ? b64.replace(/\s+/g, '') : b64;
  if (!clean) return new ArrayBuffer(0);
  const rem = clean.length % 4;
  if (rem === 1) throw new Error('Invalid base64 payload length');
  if (rem === 2) clean += '==';
  else if (rem === 3) clean += '=';
  const pad = clean.endsWith('==') ? 2 : (clean.endsWith('=') ? 1 : 0);
  const totalBytes = (clean.length / 4) * 3 - pad;
  const out = new Uint8Array(totalBytes);
  const CHUNK_CHARS = 4 * 1024 * 1024;
  let outPos = 0;
  for (let offset = 0; offset < clean.length; offset += CHUNK_CHARS) {
    const bin = atob(clean.slice(offset, offset + CHUNK_CHARS));
    for (let j = 0; j < bin.length; j++) {
      out[outPos++] = bin.charCodeAt(j);
    }
  }
  return out.buffer;
}

async function readEmbeddedModelBytes() {
  const vrmEl = $('#vrm');
  const b64 = vrmEl.textContent.trim();
  vrmEl.remove();
  return decodeBase64ToArrayBuffer(b64);
}

async function start() {
  const info = $('#info');
  try {
    $('h1').prepend(svgIcon('box'));
    $('label').prepend(svgIcon('sun'));
    $('#snapPng')?.append(svgIcon('camera'));
    $('#reset').append(svgIcon('rotateCcw'));

    const renderer = new THREE.WebGLRenderer({ canvas: $('canvas'), alpha: true, antialias: true, preserveDrawingBuffer: true });
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.02;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    let contextLost = false;
    let queued = false;
    let sceneReady = false;
    let envRT = null;
    let environment = null;
    let activeMode = 'toon';
    renderer.domElement.addEventListener('webglcontextlost', e => {
      e.preventDefault();
      contextLost = true;
      queued = false;
      info.hidden = false;
      info.textContent = 'WebGL 上下文已丢失，请刷新页面恢复预览。';
    });
    renderer.domElement.addEventListener('webglcontextrestored', () => {
      contextLost = false;
      if (envRT) {
        envRT.dispose();
        envRT = null;
      }
      if (environment) {
        environment.dispose();
        environment = null;
      }
      if (sceneReady) {
        if (typeof bboxInvalid !== 'undefined' && bboxInvalid && info) {
          info.hidden = false;
          info.textContent = '模型边界框为空或无效（0 可见顶点），已使用默认视角范围。';
        } else {
          info.hidden = true;
        }
        scene.environment = null;
        ensureEnvironment();
        scene.environment = environment;
        refresh();
      } else {
        info.hidden = false;
        info.textContent = 'WebGL context restored — reload page to finish loading.';
      }
    });

    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0xe9edf2);
    const camera = new THREE.PerspectiveCamera(38, 1, 0.007, 25);
    const orbit = new OrbitControls(camera, renderer.domElement);
    orbit.minDistance = 0.16;
    orbit.maxDistance = 12;
    orbit.minPolarAngle = 0.09;
    orbit.maxPolarAngle = Math.PI * 0.72;
    orbit.autoRotateSpeed = 1.65;
    orbit.zoomToCursor = true;

    const key = new THREE.DirectionalLight(0xffffff, 2.24);
    const fill = new THREE.HemisphereLight(0xf6f8ff, 0xe8dee0, 0.72);
    const rim = new THREE.DirectionalLight(0xfff1e0, 0.28);
    key.castShadow = true;
    key.shadow.mapSize.set(2048, 2048);
    key.shadow.bias = -0.00011;
    key.shadow.normalBias = 0.0017;
    scene.add(key, key.target, fill, rim, rim.target);

    const ground = new THREE.Mesh(
      new THREE.PlaneGeometry(14, 14),
      new THREE.ShadowMaterial({ opacity: 0.085, color: 0x192843, depthWrite: false })
    );
    ground.rotation.x = -Math.PI / 2;
    ground.receiveShadow = true;
    scene.add(ground);

    let bytes = await readEmbeddedModelBytes();

    const loader = new GLTFLoader()
      .register(parser => new VRMLoaderPlugin(parser))
      .register(parser => ({
        name: 'PBR_METALLIC_ROUGHNESS_BACKUP',
        async afterRoot(gltf) {
          const jsonMats = parser.json?.materials;
          if (!Array.isArray(jsonMats) || jsonMats.length === 0) return;
          const texCache = new Map();
          const loadTex = async info => {
            const idx = info?.index;
            if (typeof idx !== 'number') return null;
            const tt = info?.extensions?.KHR_texture_transform || null;
            const tc = typeof tt?.texCoord === 'number'
              ? tt.texCoord
              : (typeof info?.texCoord === 'number' ? info.texCoord : 0);
            const ttKey = tt ? JSON.stringify([tt.offset || null, tt.scale || null, tt.rotation || 0]) : '';
            const key = `${idx}:${tc}:${ttKey}`;
            if (!texCache.has(key)) {
              texCache.set(key, parser.getDependency('texture', idx).then(t => {
                if (!t) return null;
                const needClone = (t.channel !== tc) || Boolean(tt);
                if (!needClone) return t;
                const cloned = t.clone();
                cloned.channel = tc;
                if (tt) {
                  if (Array.isArray(tt.offset) && tt.offset.length >= 2) {
                    const ox = Number(tt.offset[0]);
                    const oy = Number(tt.offset[1]);
                    cloned.offset.set(Number.isFinite(ox) ? ox : 0, Number.isFinite(oy) ? oy : 0);
                  }
                  if (Array.isArray(tt.scale) && tt.scale.length >= 2) {
                    const sx = Number(tt.scale[0]);
                    const sy = Number(tt.scale[1]);
                    cloned.repeat.set(Number.isFinite(sx) ? sx : 1, Number.isFinite(sy) ? sy : 1);
                  }
                  if (typeof tt.rotation === 'number' && Number.isFinite(tt.rotation)) {
                    cloned.rotation = tt.rotation;
                  }
                }
                cloned.needsUpdate = true;
                return cloned;
              }).catch(() => null));
            }
            return texCache.get(key);
          };
          const matsSeen = new Set();
          const meshPrimMatIdx = new Map();
          const rootScene = gltf.userData?.vrm?.scene || gltf.scene;
          if (!rootScene) return;
          rootScene.traverse(o => {
            if (!o?.isMesh) return;
            const arr = Array.isArray(o.material) ? o.material : [o.material];
            const nonOutline = [];
            for (const m of arr) {
              if (m && !m.isOutline) {
                matsSeen.add(m);
                nonOutline.push(m);
              }
            }
            if (nonOutline.length === 1 && !meshPrimMatIdx.has(nonOutline[0])) {
              const meshAssoc = parser.associations?.get?.(o);
              if (typeof meshAssoc?.meshes === 'number' && typeof meshAssoc?.primitives === 'number') {
                const pMatIdx = parser.json?.meshes?.[meshAssoc.meshes]?.primitives?.[meshAssoc.primitives]?.material;
                if (typeof pMatIdx === 'number' && pMatIdx >= 0 && pMatIdx < jsonMats.length) {
                  meshPrimMatIdx.set(nonOutline[0], pMatIdx);
                }
              }
            }
          });
          // Pass 1: resolve materials with exact GLTFLoader associations or mesh-primitive links first
          const resolvedIdx = new Map();
          const claimedJsonIdxs = new Set();
          for (const mat of matsSeen) {
            const assoc = parser.associations?.get?.(mat);
            let matIdx = typeof assoc?.materials === 'number' ? assoc.materials : -1;
            if ((matIdx < 0 || matIdx >= jsonMats.length) && meshPrimMatIdx.has(mat)) {
              matIdx = meshPrimMatIdx.get(mat);
            }
            if (matIdx >= 0 && matIdx < jsonMats.length) {
              resolvedIdx.set(mat, matIdx);
              claimedJsonIdxs.add(matIdx);
            }
          }
          // Pass 2: match remaining unassociated materials sequentially against unclaimed JSON slots by name
          const unclaimedByName = new Map();
          const allByName = new Map();
          for (let i = 0; i < jsonMats.length; i++) {
            const jm = jsonMats[i];
            if (!jm || !jm.name) continue;
            if (!allByName.has(jm.name)) allByName.set(jm.name, []);
            allByName.get(jm.name).push(i);
            if (!claimedJsonIdxs.has(i)) {
              if (!unclaimedByName.has(jm.name)) unclaimedByName.set(jm.name, []);
              unclaimedByName.get(jm.name).push(i);
            }
          }
          const tasks = [];
          for (const mat of matsSeen) {
            let matIdx = resolvedIdx.has(mat) ? resolvedIdx.get(mat) : -1;
            if (matIdx < 0 && mat.name) {
              const pool = unclaimedByName.get(mat.name);
              if (pool && pool.length > 0) {
                matIdx = pool.shift();
                claimedJsonIdxs.add(matIdx);
              } else {
                const all = allByName.get(mat.name);
                if (all && all.length > 0) matIdx = all[0];
              }
            }
            if (matIdx < 0 || matIdx >= jsonMats.length) continue;
            const def = jsonMats[matIdx];
            if (!def) continue;
            const pbrDef = def.pbrMetallicRoughness || {};
            const occDef = def.occlusionTexture || null;
            tasks.push((async () => {
              const [ormTex, aoTex] = await Promise.all([
                loadTex(pbrDef.metallicRoughnessTexture),
                loadTex(occDef),
              ]);
              mat.userData = mat.userData || {};
              mat.userData._pbrBackup = {
                roughnessFactor: typeof pbrDef.roughnessFactor === 'number' ? pbrDef.roughnessFactor : 1.0,
                metallicFactor: typeof pbrDef.metallicFactor === 'number'
                  ? pbrDef.metallicFactor
                  : (pbrDef.metallicRoughnessTexture != null ? 1.0 : 0.0),
                roughnessMap: ormTex || null,
                metalnessMap: ormTex || null,
                aoMap: aoTex || null,
                aoMapIntensity: typeof occDef?.strength === 'number' ? occDef.strength : 1.0,
              };
            })());
          }
          await Promise.all(tasks);
        },
      }));
    const data = await loader.parseAsync(bytes, '');
    bytes = null; // Free raw embedded ArrayBuffer immediately (no duplicate 2nd parseAsync!)
    const vrm = data.userData.vrm || null;
    if (vrm) VRMUtils.rotateVRM0(vrm);
    const toon = vrm ? vrm.scene : data.scene;
    bindMToonTangents(toon, { computeMissing: true });
    configureModelMeshes(toon);
    const hasMToon = (() => {
      let found = false;
      toon.traverse(o => {
        if (!o.isMesh) return;
        const arr = Array.isArray(o.material) ? o.material : [o.material];
        if (arr.some(m => Boolean(m?.isMToonMaterial))) found = true;
      });
      return found;
    })();
    if (!hasMToon) {
      const sh = $('#shaders');
      if (sh) sh.hidden = true;
      const sm = $('header h1 small');
      if (sm) sm.textContent = 'PBR';
    }

    // Dynamically compute framing, ground, and shadow frustum from humanoid bones + bounding box
    toon.updateMatrixWorld(true);
    const bbox = new THREE.Box3().setFromObject(toon);
    const sz = bbox.getSize(new THREE.Vector3());
    const bboxInvalid =
      bbox.isEmpty() ||
      !Number.isFinite(bbox.min.x) || !Number.isFinite(bbox.min.y) || !Number.isFinite(bbox.min.z) ||
      !Number.isFinite(bbox.max.x) || !Number.isFinite(bbox.max.y) || !Number.isFinite(bbox.max.z) ||
      !Number.isFinite(sz.x) || !Number.isFinite(sz.y) || !Number.isFinite(sz.z) ||
      sz.lengthSq() === 0;
    if (bboxInvalid) {
      bbox.min.set(-0.5, 0, -0.5);
      bbox.max.set(0.5, 1, 0.5);
      bbox.getSize(sz);
      console.warn('[preview] Scene has empty or non-finite bounding box (0 visible vertices); using fallback bounds.');
    }
    const ctr = bbox.getCenter(new THREE.Vector3());
    const maxDim = Math.max(sz.x, sz.y, sz.z, 0.25);

    ground.position.y = bbox.min.y - 0.0003;
    const groundScale = Math.max(1, maxDim / 1.65);
    ground.scale.setScalar(groundScale);

    key.target.position.copy(ctr);
    rim.target.position.copy(ctr);
    const sRad = Math.max(sz.y, sz.x, sz.z) * 0.68;
    Object.assign(key.shadow.camera, {
      left: -sRad,
      right: sRad,
      top: sRad,
      bottom: -sRad,
      near: Math.max(0.1, maxDim * 0.1),
      far: Math.max(8, maxDim * 8),
    });
    key.shadow.camera.updateProjectionMatrix();

    camera.near = Math.max(0.005, maxDim * 0.004);
    camera.far = Math.max(25, maxDim * 20);
    orbit.minDistance = Math.max(0.05, maxDim * 0.08);
    orbit.maxDistance = Math.max(12, maxDim * 8);

    const getBoneWorld = name => {
      const node = vrm?.humanoid?.getNormalizedBoneNode(name);
      if (!node) return null;
      return node.getWorldPosition(new THREE.Vector3());
    };
    const isValidBonePos = (p, minYFrac = 0.03) => Boolean(
      p && Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z) &&
      p.y > bbox.min.y + sz.y * minYFrac &&
      p.y <= bbox.max.y + sz.y * 0.15
    );
    const getElevatedBoneWorld = (name, minYFrac = 0.03) => {
      const p = getBoneWorld(name);
      return isValidBonePos(p, minYFrac) ? p : null;
    };
    const headPos = getElevatedBoneWorld('head');
    const neckPos = getElevatedBoneWorld('neck');
    const lEyePos = getElevatedBoneWorld('leftEye');
    const rEyePos = getElevatedBoneWorld('rightEye');
    const hipsPos = getElevatedBoneWorld('hips');
    const lFootPos = getElevatedBoneWorld('leftFoot', 0.015);
    const rFootPos = getElevatedBoneWorld('rightFoot', 0.015);

    // Exclude hats/bunny ears/hair from face framing so tall headwear doesn't push the Face preset camera away
    const pureFaceBox = new THREE.Box3();
    const nonHairBox = new THREE.Box3();
    const nonFaceRe = /(?:^|[^a-z])(hairs?|hair_?inner|hair_?tails?|bangs|fringe|ahoge|pony_?tails?|twin_?tails?|pig_?tails?|side_?tails?|braids?|side_?burns?|cheek_?locks?|side_?locks?|fore_?locks?|odangos?|curls?|canopy|strands?|wisps?|cards?|flyaways?|(?:cat|neko|bunny|fox|kitsune|wolf)_?ears?_(?:peaks?|tufts?)|hats?|berets?|helmets?|hoods?|(?<!(?:knee|shoulder|elbow|toe|heel|shoe|boot|hub|end|joint)_)caps?|crowns?|tiaras?|veils?|head_?bands?|hair_?bands?|head_?wear|head_?dress(?:es)?|head_?scar(?:f|ves)|head_?wraps?|head_?gear|head_?pieces?|head_?phones?|head_?sets?|head_?ribbons?|head_?bows?|head_?ornaments?|face_?masks?|glasses|goggles|eye_?wear|eye_?patch(?:es)?|hair_?pins?|hair_?clips?|tie_?cuffs?|bonnets?|beanies?|turbans?|visors?|horns?|antlers?|halos?|(?:animal|kemono|kemonomimi|bunny|rabbit|cat|neko|fox|kitsune|wolf|dog|inu|bear|mouse|sheep|goat|deer|elf|demon|lop|floppy|droop)_?ears?)(?:[^a-z]|$)/i;
    const bodyGarmentRe = /(?:^|[^a-z])(?:body|base_?body|torso|waist|hips?|pelvis|chest|arms?|fore_?arms?|hands?|legs?|thighs?|calves|feet|foot|toes?|(?<!head_)dress(?:es)?|shirts?|over_?shirts?|under_?shirts?|blouses?|sleeves?|jackets?|coats?|blazers?|cardigans?|tunics?|vests?|sweaters?|hoodies?|skirts?|mini_?skirts?|over_?skirts?|pants|trousers?|shorts|(?<!(?:foot|chin|jaw|lip|eye|neck|palm|sole|ear)_)bottoms?|outer_?wear|under_?wear|garments?|cloth(?:ing|es)?|outfit|costume|(?<!head_)scarf|(?<!head_)scarves|shawls?|capes?|cloaks?|ponchos?|sash(?:es)?|belts?|corsets?|aprons?|kimonos?|hakamas?|obis?|bodice|bikini|lingerie|robes?|suits?|body_?suits?|swim_?suits?|uniforms?|stockings?|tights|socks?|leggings?|leg_?warmers?|arm_?warmers?|shoes?|boots?|loafers?|sneakers?|sandals?|heels?|slippers?|clogs?|foot_?wear|gloves?|mittens?|armor|armour|pauldrons?|bracers?|harness(?:es)?)(?:[^a-z]|$)/i;
    const bareTopGarmentRe = /^(?:(?:mat|material|mtl)_)?(?:top|tops|tank_?top|crop_?top|tube_?top|halter_?top|bikini_?top|shirt_?top|top_?wear)(?:_\d+)?$/i;
    const isPureFaceToken = s =>
      (/(?:^|[^a-z])face/i.test(s) || (/(?:^|[^a-z])head/i.test(s) && !s.includes('band') && !s.includes('phone') && !s.includes('set') && !s.includes('wear') && !s.includes('dress') && !s.includes('scarf') && !/(?:^|[^a-z])(?:head_?wraps?|head_?gear|head_?pieces?)(?:[^a-z]|$)/i.test(s))) &&
      !nonFaceRe.test(s);
    const isBodyGarmentToken = s => bodyGarmentRe.test(s) || bareTopGarmentRe.test(s);
    let hasBodyMesh = false;
    toon.traverse(o => {
      if (!o.isMesh || isOutlineMesh(o) || o.visible === false) return;
      const lowN = normTokens(o.name);
      const genericMesh = isGenericMeshName(o.name);
      const nonOutlineMats = genericMesh
        ? (Array.isArray(o.material) ? o.material : [o.material]).filter(m => m && !m.isOutline)
        : [];
      const matTokens = nonOutlineMats.map(m => normTokens(m.name)).filter(Boolean);
      if (isBodyGarmentToken(lowN) || (genericMesh && matTokens.some(isBodyGarmentToken))) {
        hasBodyMesh = true;
      }
      const isNonFaceHeight = nonFaceRe.test(lowN) || (genericMesh && matTokens.length > 0 && matTokens.every(mn => nonFaceRe.test(mn)));
      if (!isNonFaceHeight) {
        nonHairBox.expandByObject(o);
      }
      const hasUnnamedSiblingMat = genericMesh && nonOutlineMats.length > matTokens.length;
      const isPureFace = isPureFaceToken(lowN) || (
        genericMesh &&
        !hasUnnamedSiblingMat &&
        matTokens.some(isPureFaceToken) &&
        !matTokens.some(mn => isBodyGarmentToken(mn) || nonFaceRe.test(mn))
      );
      if (isPureFace) {
        pureFaceBox.expandByObject(o);
      }
    });
    const pureFaceH = !pureFaceBox.isEmpty() ? (pureFaceBox.max.y - pureFaceBox.min.y) : 0;
    const nonHairH = !nonHairBox.isEmpty() ? (nonHairBox.max.y - nonHairBox.min.y) : 0;
    const hasBodyBone = ['hips', 'spine', 'chest', 'leftUpperLeg', 'rightUpperLeg', 'leftFoot', 'rightFoot']
      .some(b => Boolean(typeof getElevatedBoneWorld === 'function' ? getElevatedBoneWorld(b, b.endsWith('Foot') ? 0.015 : 0.03) : getBoneWorld(b)));
    const hasBodyStructure = hasBodyBone || hasBodyMesh || (nonHairH >= 0.45 && pureFaceH > 0 && nonHairH > pureFaceH * 1.85);
    const eyeMidY = (lEyePos && rEyePos) ? (lEyePos.y + rEyePos.y) * 0.5 : null;
    const minFaceFloor = Math.min(0.14, sz.y * 0.25);
    const maxEstSpanCap = hasBodyStructure ? (sz.y * 0.45) : (sz.y * 1.05);
    const maxFaceHCap = hasBodyStructure ? (sz.y * 0.48) : (sz.y * 1.05);
    const boneFaceH = (eyeMidY != null && (neckPos || headPos))
      ? Math.max(minFaceFloor, (eyeMidY - (neckPos ? neckPos.y : headPos.y)) * 2.2)
      : 0;
    const estFaceSpan = pureFaceH >= Math.min(0.10, sz.y * 0.12)
      ? Math.min(maxEstSpanCap, pureFaceH * 1.15)
      : (boneFaceH >= minFaceFloor
          ? Math.min(maxEstSpanCap, boneFaceH)
          : (headPos
              ? Math.min(hasBodyStructure ? (sz.y * 0.36) : maxEstSpanCap, Math.max(sz.y * 0.14, bbox.max.y - headPos.y))
              : (hasBodyStructure ? (sz.y * 0.22) : (sz.y * 0.90))));

    const faceY = eyeMidY != null
      ? eyeMidY - estFaceSpan * 0.06
      : (!pureFaceBox.isEmpty()
          ? pureFaceBox.getCenter(new THREE.Vector3()).y
          : (headPos
              ? headPos.y + Math.min(hasBodyStructure ? (sz.y * 0.22) : (sz.y * 0.50), Math.max(sz.y * 0.04, estFaceSpan * 0.38))
              : (hasBodyStructure ? (bbox.max.y - sz.y * 0.105) : ctr.y)));
    const faceZ = (lEyePos && rEyePos)
      ? (lEyePos.z + rEyePos.z) * 0.5 + 0.02
      : (headPos ? headPos.z + sz.z * 0.12 : ctr.z + 0.04);
    const faceH = Math.max(sz.y * 0.16, Math.min(maxFaceHCap, estFaceSpan * 1.25));

    const costumeY = (hipsPos && headPos && headPos.y > hipsPos.y + sz.y * 0.05)
      ? (hipsPos.y + headPos.y) * 0.5
      : bbox.min.y + sz.y * 0.62;
    const costumeH = (hipsPos && headPos && headPos.y > hipsPos.y + sz.y * 0.05)
      ? Math.max(sz.y * 0.36, (headPos.y - hipsPos.y) * 1.22)
      : sz.y * 0.46;

    const footPos = (lFootPos && rFootPos)
      ? lFootPos.clone().add(rFootPos).multiplyScalar(0.5)
      : (lFootPos || rFootPos);
    const shoesY = footPos
      ? Math.max(bbox.min.y + sz.y * 0.03, (bbox.min.y + footPos.y) * 0.55)
      : bbox.min.y + sz.y * 0.06;
    const shoesH = footPos
      ? Math.max(sz.y * 0.20, (footPos.y - bbox.min.y) * 2.5)
      : sz.y * 0.24;

    const OBLIQUE_ANGLES = [[40, 35], [-40, 35], [0, 35], [45, 45]];
    let activeShot = '';
    let obliqueIdx = 0;
    let manualOrbit = false;
    const faceX = (lEyePos && rEyePos)
      ? (lEyePos.x + rEyePos.x) * 0.5
      : (!pureFaceBox.isEmpty()
          ? pureFaceBox.getCenter(new THREE.Vector3()).x
          : (headPos ? headPos.x : ctr.x));
    const padBase = Math.max(0.03, sz.y * 0.045);
    const shots = {
      body:    [[ctr.x, ctr.y, ctr.z],                                   sz.y * 1.06, Math.max(sz.x, sz.z, sz.y * 0.55) * 1.06, padBase * 1.8, 4, 2],
      face:    [[faceX, faceY, faceZ],                                   faceH,       faceH * 0.92,                               padBase * 0.5, 0, 0],
      oblique: [[faceX, faceY, faceZ],                                   faceH * 1.08, faceH * 1.02,                              padBase * 0.55, 40, 35],
      costume: [[hipsPos ? hipsPos.x : ctr.x, costumeY, ctr.z + 0.03],   costumeH,    Math.max(costumeH * 0.92, sz.x * 0.48),     padBase * 1.0, 14, 6],
      shoes:   [[footPos ? footPos.x : ctr.x, shoesY, (footPos ? footPos.z : ctr.z) + 0.03], shoesH, shoesH * 1.12,               padBase * 0.85, 34, 22],
    };

    activeMode = hasMToon ? 'toon' : 'pbr';
    let lastTick = performance.now();
    let settleUntil = performance.now() + 1500;
    const light = $('#light-angle') || $('input[type="range"]');
    const lightOut = $('#light-output') || $('output');
    const lightScale = Math.max(maxDim / 1.65, 0.5);

    // Single-parse PBR material swap sharing existing BufferGeometry, Skeleton, and decoded textures (~50% lower RAM/VRAM)
    const toonMatCache = new Map();
    const pbrMatCache = new Map();
    const origVisMap = new Map();
    const hairSegMap = new Map();
    const hairSegCounts = { base: 0, front: 0, side: 0, back: 0, top: 0 };
    const hairSegState = { base: true, front: true, side: true, back: true, top: true };

    toon.traverse(o => {
      if (!o.isMesh) return;
      origVisMap.set(o, o.visible);
      toonMatCache.set(o, o.material);
      const seg = resolveMeshHairSegment(o);
      if (seg) {
        hairSegMap.set(o, seg);
        if (!isOutlineMesh(o)) hairSegCounts[seg]++;
      }
    });

    function applyHairSegVisibility() {
      const isToon = activeMode === 'toon';
      for (const [obj] of toonMatCache.entries()) {
        const seg = hairSegMap.get(obj);
        const baseVis = origVisMap.get(obj) ?? true;
        const segAllowed = seg ? Boolean(hairSegState[seg]) : true;
        if (isOutlineMesh(obj)) {
          obj.visible = isToon ? (baseVis && segAllowed) : false;
        } else {
          obj.visible = baseVis && segAllowed;
        }
      }
      const segBar = $('#hair-segs');
      if (segBar) {
        const presentKeys = Object.keys(hairSegCounts).filter(k => hairSegCounts[k] > 0);
        const allOn = presentKeys.every(k => hairSegState[k]);
        const allOff = presentKeys.every(k => !hairSegState[k]);
        const allBtn = segBar.querySelector('[data-hair-action="all"]');
        const noneBtn = segBar.querySelector('[data-hair-action="none"]');
        if (allBtn) allBtn.setAttribute('aria-pressed', String(allOn));
        if (noneBtn) noneBtn.setAttribute('aria-pressed', String(allOff));
        for (const btn of segBar.querySelectorAll('[data-hair-seg]')) {
          const k = btn.dataset.hairSeg;
          btn.setAttribute('aria-pressed', String(Boolean(hairSegState[k]) && hairSegCounts[k] > 0));
        }
      }
      refresh();
    }

    const invisibleOutlineMat = new THREE.MeshBasicMaterial({ visible: false });

    function toStandardPbrMat(m) {
      if (!m) return m;
      if (m.isOutline) return invisibleOutlineMat;
      if (!m.isMToonMaterial) return m;
      if (pbrMatCache.has(m)) return pbrMatCache.get(m);
      const bak = m.userData?._pbrBackup || null;
      const pbr = new THREE.MeshStandardMaterial({
        name: m.name ? `${m.name}_PBR` : 'PBR',
        color: m.color ? m.color.clone() : new THREE.Color(0xffffff),
        map: m.map || null,
        normalMap: m.normalMap || null,
        normalScale: m.normalScale ? m.normalScale.clone() : new THREE.Vector2(1, 1),
        aoMap: bak?.aoMap || m.aoMap || null,
        aoMapIntensity: typeof bak?.aoMapIntensity === 'number' ? bak.aoMapIntensity : (typeof m.aoMapIntensity === 'number' ? m.aoMapIntensity : 1.0),
        emissive: m.emissive ? m.emissive.clone() : new THREE.Color(0x000000),
        emissiveMap: m.emissiveMap || null,
        emissiveIntensity: typeof m.emissiveIntensity === 'number' ? m.emissiveIntensity : 1.0,
        roughness: typeof bak?.roughnessFactor === 'number' ? bak.roughnessFactor : (typeof m.roughness === 'number' ? m.roughness : 0.72),
        metalness: typeof bak?.metallicFactor === 'number'
          ? bak.metallicFactor
          : (typeof bak?.metalnessFactor === 'number' ? bak.metalnessFactor : (typeof m.metalness === 'number' ? m.metalness : 0.0)),
        roughnessMap: bak?.roughnessMap || m.roughnessMap || null,
        metalnessMap: bak?.metalnessMap || m.metalnessMap || null,
        vertexColors: Boolean(m.vertexColors),
        transparent: Boolean(m.transparent),
        opacity: typeof m.opacity === 'number' ? m.opacity : 1.0,
        alphaTest: typeof m.alphaTest === 'number' ? m.alphaTest : 0.0,
        depthWrite: m.depthWrite !== false,
        side: m.side,
      });
      pbrMatCache.set(m, pbr);
      return pbr;
    }

    function ensureEnvironment() {
      if (envRT && environment) return;
      const pmrem = new THREE.PMREMGenerator(renderer);
      const room = new RoomEnvironment();
      envRT = pmrem.fromScene(room, 0.04);
      environment = envRT.texture;
      room.dispose();
      pmrem.dispose();
    }

    function bumpSettle(ms = 1500) {
      settleUntil = Math.max(settleUntil, performance.now() + ms);
      refresh();
    }

    function draw() {
      queued = false;
      if (contextLost) return;
      const now = performance.now();
      const dt = Math.min(0.033, Math.max(0.001, (now - lastTick) / 1000));
      lastTick = now;
      const a = orbit.getAzimuthalAngle() + angle(Number(light.value));
      key.position.set(
        ctr.x + 3.65 * lightScale * Math.sin(a),
        ctr.y + 2.55 * lightScale,
        ctr.z + 3.65 * lightScale * Math.cos(a)
      );
      rim.position.set(
        ctr.x - 1.8 * lightScale * Math.sin(a),
        ctr.y + 0.8 * lightScale,
        ctr.z - 2.7 * lightScale * Math.cos(a)
      );
      if (vrm) vrm.update(dt);
      renderer.render(scene, camera);
      if (orbit.autoRotate) orbit.update();
      if (orbit.autoRotate || (vrm && now < settleUntil)) refresh(true);
    }
    function refresh(fromLoop = false) {
      if (contextLost) return;
      if (!queued) {
        queued = true;
        if (!fromLoop) lastTick = performance.now();
        requestAnimationFrame(draw);
      }
    }
    function flag(query, attribute, value) {
      document.querySelectorAll(query).forEach(b => b.setAttribute('aria-pressed', b.dataset[attribute] === value));
    }
    let _lastW = 0, _lastH = 0, _lastDpr = 0;
    function updateViewport() {
      const W = Math.max(1, innerWidth), H = Math.max(1, innerHeight);
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      const segBar = $('#hair-segs');
      const top = Math.max(
        $('header').getBoundingClientRect().bottom,
        (segBar && !segBar.hidden) ? segBar.getBoundingClientRect().bottom : 0
      );
      const bottom = $('nav').getBoundingClientRect().top;
      if (W !== _lastW || H !== _lastH || dpr !== _lastDpr) {
        renderer.setPixelRatio(dpr);
        renderer.setSize(W, H, false);
        renderer.domElement.style.width = `${W}px`;
        renderer.domElement.style.height = `${H}px`;
        _lastW = W;
        _lastH = H;
        _lastDpr = dpr;
      }
      camera.aspect = W / H;
      const offsetY = bottom > top ? (H - top - bottom) / 2 : 0;
      camera.setViewOffset(W, H, 0, offsetY, W, H);
      camera.updateProjectionMatrix();
      refresh();
      return { W, H, top, bottom };
    }
    scene.add(toon);
    sceneReady = true;
    function select(mode) {
      activeMode = mode;
      const isToon = mode === 'toon';
      ensureEnvironment();
      for (const [obj, origMat] of toonMatCache.entries()) {
        if (isOutlineMesh(obj)) {
          const seg = hairSegMap.get(obj);
          const segAllowed = seg ? Boolean(hairSegState[seg]) : true;
          obj.visible = isToon ? ((origVisMap.get(obj) ?? true) && segAllowed) : false;
        } else if (Array.isArray(origMat)) {
          obj.material = isToon ? origMat : origMat.map(m => toStandardPbrMat(m));
        } else {
          obj.material = isToon ? origMat : toStandardPbrMat(origMat);
        }
      }
      scene.environment = environment;
      scene.environmentIntensity = 0.22;
      key.intensity = isToon ? 2.24 : 2.1;
      fill.intensity = isToon ? 0.72 : 1.0;
      rim.intensity = isToon ? 0.28 : 0.8;
      if (bboxInvalid && info) {
        info.hidden = false;
        info.textContent = '模型边界框为空或无效（0 可见顶点），已使用默认视角范围。';
      } else {
        info.hidden = true;
      }
      flag('[data-mode]', 'mode', mode);
      bumpSettle(800);
    }
    function frame(id) {
      obliqueIdx = id === 'oblique' && activeShot === 'oblique' && !manualOrbit
        ? (obliqueIdx + 1) % OBLIQUE_ANGLES.length
        : 0;
      manualOrbit = false;
      activeShot = id;
      const [target, h, w, pad, baseYaw, basePitch] = shots[id];
      const [yaw, pitch] = id === 'oblique' ? OBLIQUE_ANGLES[obliqueIdx] : [baseYaw, basePitch];
      const { W, H, top, bottom } = updateViewport();
      const usableH = Math.max(bottom - top, H * 0.25);
      const span = Math.max(h * H / usableH, w * H / W);
      const dist = pad + span / (2 * Math.tan(angle(camera.fov * 0.5)));
      orbit.target.fromArray(target);
      // Only spend visible headroom: a wrapped segment bar is not space above the crown.
      const spareHeight = Math.max(0, span * usableH / H - h);
      if (id === 'face') orbit.target.y -= Math.min(h * 0.3, spareHeight * 0.35);
      camera.position.setFromSphericalCoords(dist, angle(90 - pitch), angle(yaw)).add(orbit.target);
      orbit.update();
      flag('[data-shot]', 'shot', id);
      bumpSettle(1000);
    }
    function snapshotPng() {
      const canvas = renderer.domElement;
      const gl = renderer.getContext?.();
      if (contextLost || !sceneReady || !gl || gl.isContextLost() || !(canvas.width > 0 && canvas.height > 0)) return null;
      const prevBg = scene.background;
      const prevGround = ground.visible;
      const prevClearColor = renderer.getClearColor(new THREE.Color());
      const prevClearAlpha = renderer.getClearAlpha();
      let dataUrl = null;
      try {
        scene.background = null;
        ground.visible = false;
        renderer.setClearColor(0x000000, 0);
        const a = orbit.getAzimuthalAngle() + angle(Number(light.value));
        key.position.set(
          ctr.x + 3.65 * lightScale * Math.sin(a),
          ctr.y + 2.55 * lightScale,
          ctr.z + 3.65 * lightScale * Math.cos(a)
        );
        rim.position.set(
          ctr.x - 1.8 * lightScale * Math.sin(a),
          ctr.y + 0.8 * lightScale,
          ctr.z - 2.7 * lightScale * Math.cos(a)
        );
        renderer.clear(true, true, true);
        renderer.render(scene, camera);
        if (!contextLost && !gl.isContextLost()) {
          const raw = canvas.toDataURL('image/png');
          if (raw && (raw.split(',')[1] || '').length > 0) dataUrl = raw;
        }
      } finally {
        scene.background = prevBg;
        ground.visible = prevGround;
        renderer.setClearColor(prevClearColor, prevClearAlpha);
        if (!contextLost && !gl.isContextLost()) {
          renderer.render(scene, camera);
        }
      }
      return dataUrl;
    }
    function spin(on) {
      orbit.autoRotate = on;
      const btn = $('#turn');
      btn.title = on ? '暂停旋转' : '自动旋转';
      btn.setAttribute('aria-label', btn.title);
      btn.setAttribute('aria-pressed', on);
      btn.replaceChildren(svgIcon(on ? 'pause' : 'rotate3d'));
      refresh();
    }
    function reset() {
      spin(false);
      light.value = -28;
      light.oninput();
      for (const sk of Object.keys(hairSegState)) hairSegState[sk] = true;
      applyHairSegVisibility();
      obliqueIdx = 0;
      manualOrbit = false;
      frame(innerHeight > innerWidth * 1.2 ? 'face' : 'body');
    }

    orbit.addEventListener('change', refresh);
    orbit.addEventListener('end', () => bumpSettle(1200));
    orbit.addEventListener('start', () => { manualOrbit = true; if (orbit.autoRotate) spin(false); });
    $('#turn').onclick = () => spin(!orbit.autoRotate);
    const snapBtn = $('#snapPng');
    if (snapBtn) {
      snapBtn.onclick = () => {
        const dataUrl = snapshotPng();
        if (!dataUrl) return;
        const b64 = dataUrl.split(',')[1] || '';
        if (!b64.length) return;
        let bytes;
        if (typeof Uint8Array.fromBase64 === 'function') {
          bytes = Uint8Array.fromBase64(b64);
        } else {
          const bin = atob(b64);
          bytes = new Uint8Array(bin.length);
          for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        }
        if (!bytes.byteLength) return;
        const url = URL.createObjectURL(new Blob([bytes], { type: 'image/png' }));
        const link = document.createElement('a');
        let base = (document.title || 'avatar')
          .trim()
          .replace(/\.(?:vrm|glb|gltf|png)$/i, '')
          .replace(/[<>:"/\\|?*\x00-\x1f\x7f]+/g, '_')
          .replace(/^\s+|[.\s]+$/g, '') || 'avatar';
        if (/^(?:con|prn|aux|nul|com[1-9\xb9\xb2\xb3]|lpt[1-9\xb9\xb2\xb3])(?:$|\.)/i.test(base)) {
          base = `_${base}`;
        }
        link.href = url;
        link.download = `${base}.png`;
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 10000);
      };
    }
    light.oninput = () => { if (lightOut) lightOut.value = light.value + '°'; refresh(); };
    $('#reset').onclick = reset;
    for (const button of document.querySelectorAll('[data-shot]')) button.onclick = () => frame(button.dataset.shot);
    for (const button of document.querySelectorAll('[data-mode]')) button.onclick = () => {
      select(button.dataset.mode);
    };

    const segBar = $('#hair-segs');
    const totalHairMeshes = Object.values(hairSegCounts).reduce((a, b) => a + b, 0);
    if (segBar && totalHairMeshes > 0) {
      segBar.hidden = false;
      updateViewport();
      for (const btn of segBar.querySelectorAll('[data-hair-seg]')) {
        const k = btn.dataset.hairSeg;
        if (hairSegCounts[k] === 0) {
          btn.disabled = true;
          btn.setAttribute('aria-pressed', 'false');
        }
        const soloSeg = () => {
          for (const sk of Object.keys(hairSegState)) {
            hairSegState[sk] = (sk === k) || (sk === 'base' && k !== 'base');
          }
          applyHairSegVisibility();
        };
        btn.onclick = e => {
          if (e.shiftKey) { soloSeg(); return; }
          hairSegState[k] = !hairSegState[k];
          applyHairSegVisibility();
        };
        btn.ondblclick = e => {
          e.preventDefault();
          soloSeg();
        };
      }
      const allBtn = segBar.querySelector('[data-hair-action="all"]');
      if (allBtn) {
        allBtn.onclick = () => {
          for (const sk of Object.keys(hairSegState)) hairSegState[sk] = true;
          applyHairSegVisibility();
        };
      }
      const noneBtn = segBar.querySelector('[data-hair-action="none"]');
      if (noneBtn) {
        noneBtn.onclick = () => {
          for (const sk of Object.keys(hairSegState)) hairSegState[sk] = false;
          applyHairSegVisibility();
        };
      }
      applyHairSegVisibility();
    }

    addEventListener('resize', updateViewport);
    select(hasMToon ? 'toon' : 'pbr');
    reset();
  } catch (error) {
    if (info) {
      info.hidden = false;
      info.textContent = '模型加载失败，请使用支持 WebGL 2 的浏览器。';
    }
    console.error(error);
  }
}

if (typeof document !== 'undefined') start();
