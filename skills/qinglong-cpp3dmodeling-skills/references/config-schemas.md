# Configuration & Pipeline State JSON Schemas

Minimal canonical JSON schemas for `config/*.json` and `state/pipeline_state.json`.

---

## 1. `config/traits.json` (Stage 1 & Gate 2)

**Parsed by:** Runtime machine-parsed config — `qa_lib/cv/face_anchors.py` (`check_face_likeness.py --traits`) & `qa_lib/cv/silhouette_bands.py` (`check_silhouette.py --conflicts`).

```json
{
  "character_name": "ExampleAvatar",
  "archetype": "anime_standard",
  "gender_presentation": "female",
  "must_keep_traits": [
    "asymmetric_side_part_bangs",
    "exposed_left_ear",
    "contrasting_inner_lining_cape",
    "two_tone_eyes_with_single_top_catchlight"
  ],
  "palette_srgb": {
    "skin": "#F3D7CA",
    "hair_outer": "#2B3248",
    "hair_inner": "#7A94C8",
    "eye_iris": "#3864B0",
    "costume_primary": "#ECEEF4",
    "costume_secondary": "#262A36",
    "costume_accent": "#A63A48"
  },
  "hidden_layer_intent": {
    "under_gloves": "complete_bare_5_finger_hands",
    "under_shoes": "complete_bare_feet_in_socks",
    "under_outerwear": "fitted_inner_top_and_underwear"
  },
  "reference_conflicts": [
    {
      "source": "user_supplied",
      "user_approved": false,
      "view": "head_left",
      "authoritative_view": "head_front",
      "feature": "tilted_hat_brim_depth",
      "measured_delta_mm": 24.0,
      "y_range": [0.02, 0.28],
      "edge": "left",
      "x_range": [0.10, 0.55],
      "notes": "Keep user_approved=false unless the user explicitly signs off on a read-only user-supplied 2D contradiction."
    }
  ]
}
```
> Omit `reference_conflicts` (or leave `[]`) unless Gate 2 Case B applies. `check_silhouette.py --conflicts` strictly rejects any entry missing `"source": "user_supplied"` or `"user_approved": true`.

---

## 2. `config/anatomy.json` (Stage 1 & Stage 4)

**Parsed by:** Runtime machine-parsed config — `assets/engine/skeleton_template.hpp::loadFromAnatomyJson()` (populates 54-bone hierarchy, standing/head heights, and grounding metadata; also guides CLI `--height-m`/`--head-height-m`).

```json
{
  "standing_height_m": 1.68,
  "head_height_crown_to_chin_m": 0.220,
  "head_to_body_ratio": 7.4,
  "pose": "tpose",
  "grounding": {
    "outer_sole_y_m": 0.0,
    "sole_thickness_m": 0.024,
    "bare_foot_sole_y_m": 0.024,
    "heel_pitch_deg": 0.0
  },
  "head_params_mm": {
    "chinY": 1428.0,
    "headHeight": 218.0,
    "headHalfW": 71.0,
    "buildEars": true,
    "openNeckBottom": true,
    "eyeballRadius": 21.5,
    "eyeCantDeg": 18.0,
    "noseProjection": 12.0,
    "mouthHalfW": 11.2
  },
  "humanoid_joints_m": {
    "hips": [0.0, 0.90, 0.0],
    "spine": [0.0, 1.00, 0.0],
    "chest": [0.0, 1.13, 0.0],
    "upperChest": [0.0, 1.26, 0.0],
    "neck": [0.0, 1.37, 0.0],
    "head": [0.0, 1.44, 0.0],
    "leftEye": [0.032, 1.515, 0.068],
    "rightEye": [-0.032, 1.515, 0.068]
  }
}
```
> - Populate all 54 VRM 1.0 Humanoid bone coordinates under `humanoid_joints_m` in meters (`+Y` up, `+Z` forward, symmetric `±X`).
> - Note on crown heights: `standing_height_m: 1.68` and `head_height_crown_to_chin_m: 0.220` include hair crown volume (matching `views/*.png`), whereas `head_params_mm.chinY` (`1428.0`) + `head_params_mm.headHeight` (`218.0`) = `1.646 m` bare-skull crown.

---

## 2B. `config/face_anchors.json` (Stage 2 semantic anchors and Stage 3A priors)

For new head builds extend the front view below with the mandatory [Stage 3A contours](face-priors.md). Existing likeness reports and the later checker's optional-anchor behavior are unchanged.

**Parsed by:** Runtime machine-parsed config — `qa_lib/cv/face_anchors.py` (`check_face_likeness.py --anchors`, auto-discovered in `--views-dir` mode).

Authored directly by the multimodal LLM after inspecting `views/head_{front,left,right}.png` in Stage 2. All coordinates are normalized `[0.0 .. 1.0]` relative to each image's `(width, height)` (`x`: left → right, `y`: top → bottom). Eliminates CV color/crop misclassification on pastel/pink/white hair, large fluffy manes, monochrome lineart, and animal ears while letting `check_face_likeness.py` compute exact pixel-level IoU and millimeter contour errors.

```json
{
  "skin_hex": "#FEE4DF",
  "hair_hexes": ["#FFE7EE", "#E390A3", "#FCFFFF"],
  "views": {
    "head_front": {
      "face_box": [0.36, 0.24, 0.64, 0.48],
      "eye_boxes": [
        [0.40, 0.31, 0.49, 0.40],
        [0.51, 0.31, 0.60, 0.40]
      ],
      "crown_xy": [0.50, 0.08],
      "chin_xy": [0.50, 0.46],
      "skin_samples_xy": [[0.50, 0.41], [0.43, 0.42], [0.57, 0.42]],
      "hair_samples_xy": [[0.50, 0.14], [0.34, 0.56], [0.50, 0.65]],
      "non_face_boxes": [
        [0.04, 0.20, 0.32, 0.50],
        [0.68, 0.20, 0.96, 0.50]
      ]
    },
    "head_left": {
      "face_box": [0.22, 0.24, 0.48, 0.48],
      "eye_boxes": [[0.29, 0.31, 0.37, 0.40]],
      "crown_xy": [0.38, 0.08],
      "nose_tip_xy": [0.24, 0.38],
      "chin_xy": [0.29, 0.46],
      "skin_samples_xy": [[0.33, 0.41], [0.38, 0.43]],
      "hair_samples_xy": [[0.46, 0.15], [0.45, 0.60]]
    },
    "head_right": {
      "face_box": [0.52, 0.24, 0.78, 0.48],
      "eye_boxes": [[0.63, 0.31, 0.71, 0.40]],
      "crown_xy": [0.62, 0.08],
      "nose_tip_xy": [0.76, 0.38],
      "chin_xy": [0.71, 0.46],
      "skin_samples_xy": [[0.67, 0.41], [0.62, 0.43]],
      "hair_samples_xy": [[0.54, 0.15], [0.55, 0.60]]
    }
  }
}
```
> Every field inside a view entry is optional — omit `non_face_boxes` or `nose_tip_xy` when unnecessary. `check_face_likeness.py` auto-discovers `config/face_anchors.json` and `config/traits.json` in batch `--views-dir` mode (or pass `--anchors <path>` / `--anchors none`).

---

## 2C. `config/garment_details.json` (Stage 2 LLM Garment Motif Manifest for `check_textures.py`)

**Parsed by:** Runtime machine-parsed config — `qa_lib/textures/motif_eval.py` (`check_textures.py --details`, auto-discovered in `--views-dir` mode).

Authored by the multimodal LLM after inspecting `views/body_{front,back,left,right}.png` in Stage 2 (6–15 key garment details: chest bows/collars, corset seams/crosses, cuff cross-stitching, buttons, lace trims, asymmetric belts/buckles/straps, hem patterns, shoe straps). Allows `check_textures.py` (Layer C) to verify each detail at full `1024px` resolution with `±6 px` local registration, hex palette recall, high-frequency edge recall, Left/Right asymmetry mirror checks, and Stage 3 `--allow-clay` structural checks on `geometry_and_texture` motifs.

```json
{
  "version": 1,
  "coord_space": "fg_bbox_norm",
  "views_source": "views/body_{front,back,left,right}.png",
  "motifs": [
    {
      "id": "waist_cross_emblem",
      "view": "body_front",
      "box": [0.43, 0.34, 0.57, 0.44],
      "kind": "geometry_and_texture",
      "expected_colors_hex": ["#DCDDE2", "#2C2E35"],
      "asymmetric": false,
      "description": "Silver cross emblem and corset seam lacing at center waist"
    },
    {
      "id": "left_cuff_cross_stitch",
      "view": "body_front",
      "box": [0.74, 0.22, 0.88, 0.30],
      "kind": "trim_stitch",
      "expected_colors_hex": ["#E8E8EE", "#24262C"],
      "asymmetric": false,
      "description": "Crisp white X-cross stitching along outer sleeve cuff"
    },
    {
      "id": "right_thigh_strap_buckle",
      "view": "body_front",
      "box": [0.35, 0.58, 0.49, 0.67],
      "kind": "asymmetric_mark",
      "expected_colors_hex": ["#C8CCD6", "#222429"],
      "asymmetric": true,
      "description": "Asymmetric silver garter buckle on character right thigh only"
    }
  ]
}
```
> - `coord_space`: `"fg_bbox_norm"` (default — normalized `[x0, y0, x1, y1]` inside the character foreground silhouette bounding box of `view`) or `"image_norm"` (raw `views/<view>.png` normalized image coordinates; automatically transformed into the aligned `1024px` canvas).
> - `kind`: `"geometry_and_texture"` (checked structurally even in Stage 3 `--allow-clay`!), `"texture_motif"`, `"trim_stitch"`, or `"asymmetric_mark"` (implies `asymmetric: true` — fails if the render accidentally mirrors the motif onto the opposite L/R side).
> - `check_textures.py` auto-discovers `../config/garment_details.json` next to `--views-dir` (or pass `--details <path>`).

---

## 2D. `config/hair_plan.json` (Optional Stage 3B Declarative Hair IR for `hair_template::buildHairFromJsonFile`)

**Parsed by:** Runtime machine-parsed config — `hair_template.hpp::parseHairPlanIRJson()` (via `loadHairPlanIRFile()` / `buildHairFromJsonFile()`).

Compact declarative hairstyle intermediate representation combining `UsdGeomBasisCurves` spline bases (`"catmull_rom"` | `"cubic_bezier"` | `"b_spline"` | `"linear"`), `groom_root_uv`-style scalp-anchored coordinates (`"scalp_offset_mm"` via `root_az_deg` & `root_elev_frac`, or `"head_relative_mm"` / `"world_mm"`), high-DOF `widths_mm`/`thicks_mm`/`rolls_deg`, `mirror: true` bilateral symmetry, and composable `crown_arches` / `shingled_fluff` / `braids` / `buns` / `bangs` / `cheek_locks` / `strands` blocks:

```json
{
  "version": 1,
  "base_preset": "none",
  "part_x_offset_mm": 0.0,
  "separate_inner_mesh": true,
  "crown_arches": { "enabled": true, "arch_loft_mm": 30.0, "peak_x_frac": 0.44, "peak_sharpness": 0.32, "build_inner_lining": true },
  "shingled_fluff": { "enabled": true, "tier_count": 3, "top_drop_mm": 168.0, "total_drop_mm": 312.0, "base_lobes": 7, "notch_frac": 0.42, "tip_curl_up_mm": 9.0, "add_inner_fluff": true },
  "bangs": { "enabled": true, "solid_locks": 10, "drop_frac": 0.52 },
  "cheek_locks": { "enabled": true, "drop_below_eye_mm": 82.0 },
  "braids": [
    { "name": "SideBraid", "segment": "side", "mirror": true, "root_az_deg": 92.0, "root_elev_frac": 0.42, "length_mm": 220.0, "width_mm": 20.0, "plait_cycles": 5.5, "build_tie_cuff": true }
  ],
  "buns": [
    { "name": "TwinOdango", "segment": "top", "mirror": true, "anchor_az_deg": 56.0, "anchor_elev_frac": 0.72, "radius_mm": 34.0, "height_mm": 29.0, "wrap_strands": 3, "build_tie_ring": true }
  ],
  "strands": [
    {
      "name": "HeroBangSweep",
      "segment": "front",
      "layer": "dynamic",
      "profile": "ScytheBlade",
      "mirror": true,
      "coord_mode": "scalp_offset_mm",
      "root_az_deg": 24.0,
      "root_elev_frac": 0.56,
      "basis": "cubic_bezier",
      "points": [[0.0, 0.0, 0.0], [10.0, -24.0, 12.0], [16.0, -56.0, 10.0], [8.0, -90.0, 4.0]],
      "widths_mm": [12.0, 16.0, 11.0, 2.0],
      "thicks_mm": [4.0, 5.2, 3.8, 1.1],
      "rolls_deg": [0.0, 5.0, 9.0, 12.0],
      "axial_rings": 14,
      "atlas_slot": 1
    }
  ]
}
```
> - `"version"` is optional metadata; `parseHairPlanIRJson()` parses `base_preset`, `part_x_offset_mm`, `separate_inner_mesh`, `crown_arches`, `cat_ears`, `canopies`, `shingled_fluff` (including `root_y_frac`, `inner_inset_mm`, `record_chains`), `clump_tiers`, `bangs`, `cheek_locks`, `flyaway_cards`, `braids`, `buns` (including `buns[*].name`), `ahoges`, and `strands` with type guards.
> - Load directly in C++ via `hair_template::buildHairFromJsonFile(hs, "config/hair_plan.json")` (or `parseHairPlanIRJson()` + `buildHairFromPlanIR()`), then inspect segment-by-segment with `splitHairPackToFourParts()` + `verify_avatar.mjs --mode hair_segments`.

---

## 3. `config/materials.json` (Stage 4)

**Parsed by:** Runtime machine-parsed config — `assets/engine/export_vrm.cpp::loadMaterialsJson()` (auto-registers `<Atlas>_{BaseColor,Shade,Normal,ORM,OutlineMask,Matcap,Emissive}.png` and binds dual PBR + MToon 1.0 material specs directly into `.vrm` and `.glb`).

```json
{
  "atlases": [
    { "name": "Tex_Face_Eyes", "baseColor": 2048, "shade": 1024, "normal": 1024, "orm": 512, "outlineMask": 512 },
    { "name": "Tex_Body",      "baseColor": 1024, "shade": 1024, "normal": 1024, "orm": 512 },
    { "name": "Tex_Hair",      "baseColor": 1024, "shade": 1024, "normal": 1024, "orm": 512, "outlineMask": 512, "alpha": true },
    { "name": "Tex_Costume_A", "baseColor": 2048, "shade": 1024, "normal": 1024, "orm": 1024, "outlineMask": 512 }
  ],
  "materials": [
    {
      "name": "Mat_Face_Skin",
      "atlas": "Tex_Face_Eyes",
      "alphaMode": "OPAQUE",
      "doubleSided": false,
      "roughness": 0.82,
      "metallic": 0.0,
      "mtoon": {
        "shadeColorFactor": [1.0, 1.0, 1.0],
        "shadingShiftFactor": -0.04,
        "shadingToonyFactor": 0.88,
        "outlineWidthMode": "worldCoordinates",
        "outlineWidthFactor": 0.0008,
        "outlineColorFactor": [0.27, 0.10, 0.11],
        "outlineLightingMixFactor": 0.65
      }
    }
  ]
}
```
> - `"atlases"` is optional metadata/pre-registration: each material's `"atlas"` key also auto-resolves `<Atlas>_{BaseColor,Shade,Normal,ORM,OutlineMask,Matcap,Emissive}.png` from `texturesDir`. `hair_template::bakeHairMapsV2()` generates all 5 hair maps at `HairBakeSpec::size` (default `1024`); optionally downsample `orm` and `outlineMask` to `512` to match the minimal VRAM tier.
> - **Per-Slot `*Texture` Overrides (7 slots)**: Any material entry may override individual atlas slots via `baseColorTexture`, `shadeTexture`, `normalTexture`, `ormTexture`, `outlineMaskTexture`, `matcapTexture`, and `emissiveTexture`:
>   - Trailing `.png` suffixes are stripped case-insensitively (e.g. `"Tex_Eye_Matcap.PNG"` resolves to canonical `"Tex_Eye_Matcap"` while matching the file in `texturesDir`).
>   - Setting a `*Texture` key to `null` or `""` explicitly **unbinds** the atlas-derived slot (useful for omitting `outlineMaskTexture` on eyes or `matcapTexture` on matte skin).
>   - Passing a non-empty `*Texture` string that cannot be resolved in `scene.textures` or `texturesDir` **throws `std::runtime_error`** (fail-fast against typos).
> - **Supported Extra PBR & MToon Keys**: Beyond the minimal fields above, `loadMaterialsJson()` parses top-level PBR keys `alphaCutoff`, `baseColorFactor` (`[r,g,b,a]` in `[0,1]`), `emissiveFactor` (`[r,g,b] >= 0`; values `> 1.0` auto-emit `KHR_materials_emissive_strength`), `occlusionStrength`, `normalScale`, `roughness`/`roughnessFactor`, `metallic`/`metallicFactor`, and `mtoon` keys `giEqualizationFactor`, `matcapFactor`, `parametricRimColorFactor`, `parametricRimFresnelPowerFactor`, `parametricRimLiftFactor`, `rimLightingMixFactor`, `transparentWithZWrite`, and `renderQueueOffsetNumber` (`-9..9`).

---

## 4. `config/springbones.json` (Stage 5)

**Parsed by:** Runtime machine-parsed config — `assets/engine/skeleton_template.hpp::applySpringBonesJson()` (parses/creates colliders including `plane`, `colliderGroups`, and spring chains, while `skel.validateVrm1Invariants()` — called automatically in `export_vrm.cpp` and verified by `audit_avatar.py` — validates VRM 1.0 `VRMC_springBone` + `VRMC_springBone_extended_collider` invariants).

```json
{
  "colliders": [
    { "name": "Col_Head", "node": "head", "shape": "sphere", "offset": [0.0, 0.07, -0.01], "radius": 0.095 },
    { "name": "Col_Chest", "node": "chest", "shape": "capsule", "offset": [0.0, 0.0, 0.0], "tail": [0.0, 0.14, 0.0], "radius": 0.095 },
    { "name": "Col_UpperArmL", "node": "leftUpperArm", "shape": "capsule", "offset": [0.0, 0.0, 0.0], "tail": [0.22, 0.0, 0.0], "radius": 0.045 }
  ],
  "colliderGroups": [
    { "name": "HeadOnly", "colliders": ["Col_Head"] },
    { "name": "HeadBody", "colliders": ["Col_Head", "Col_Chest", "Col_UpperArmL"] }
  ],
  "springs": [
    {
      "name": "Hair_Front_Center",
      "center": "head",
      "joints": [
        { "node": "Hair_Front_01", "hitRadius": 0.012, "stiffness": 1.8, "gravityPower": 0.08, "gravityDir": [0.0, -1.0, 0.0], "dragForce": 0.62 },
        { "node": "Hair_Front_TipDummy", "hitRadius": 0.010 }
      ],
      "colliderGroups": ["HeadOnly"]
    },
    {
      "name": "Hair_Back_Center",
      "parent": "head",
      "center": "hips",
      "joints": [
        { "node": "Hair_Back_01", "hitRadius": 0.022, "stiffness": 1.1, "gravityPower": 0.28, "gravityDir": [0.0, -1.0, 0.0], "dragForce": 0.45 },
        { "node": "Hair_Back_02", "hitRadius": 0.020, "stiffness": 0.9, "gravityPower": 0.32, "gravityDir": [0.0, -1.0, 0.0], "dragForce": 0.45 },
        { "node": "Hair_Back_TipDummy", "hitRadius": 0.016 }
      ],
      "colliderGroups": ["HeadBody"]
    }
  ]
}
```
> - The two example chains `Hair_Front_Center` and `Hair_Back_Center` use head-height-scaled guides on the **+Z** and **-Z** sides of `head` respectively, only for new chains attached to `head` with all joints named, new and unpositioned. For custom placement, use `world_pos_m` (absolute) or `offset_m` (relative to the parent), in meters. For existing hair chains, reference their real joint names and omit coordinates to retain their positions.
> - Always end every `joints` array with an unrotated tip dummy node (`joints[k]` must be a strict ancestor of `joints[k+1]`), and set `"center": "hips"` on long hair/capes/skirts (`center` must be `joints[0]` or a strict ancestor of `joints[0]`, never a spring descendant).
> - **Parent Fallback Hierarchy (`applySpringBonesJson()`)**: When `"parent"` is omitted on a chain, parent attachment resolves in order: (1) explicit `"parent"` if specified; (2) hair-named chains (`hair`/`bang`/`braid`/`ahoge`/`fringe`/`lock`/`ponytail`/`twintail`/ear tokens) or head-accessory chains -> `"head"` (falling back to `"hips"` if `"head"` is missing); (3) valid `"center"` joint if present in the skeleton; (4) upper-body garment chains (`cape`/`cloak`/`coat`/`collar`/`scarf`/`shawl`/`sleeve`/`chest`/`bust`/`wing`/`ribbon`/`bow`/`tie`/`pendant`) -> `"upperChest"` (falling back to `"chest"`, then `"hips"`); (5) all remaining non-hair chains (skirts, aprons, belts, sashes, tails, generic cloth) -> `"hips"` (never falling back to `"head"`). Prefer specifying `"parent"` explicitly for skirts, capes, and ribbons. See `references/vrm1-schema-contract.md` §6 for the 4-segment parameter table and troubleshooting decision table.

---

## 5. `config/vrm_meta.json` (Stage 7)

**Parsed by:** Runtime machine-parsed config — `assets/engine/export_vrm.cpp::loadVrmMetaJson()` (serialized directly into `VRMC_vrm.meta` by `writeVRM()`).

The native exporter's scene root mirrors `meta.name`. Only the Stage 7 `--preserve-scope all` release audit accepts that display-name change, without exempting joint names, hierarchy, transforms, skin bindings, or expressions.

```json
{
  "name": "ExampleAvatar",
  "version": "1.0.0",
  "authors": ["Studio / Creator Name"],
  "licenseUrl": "https://vrm.dev/licenses/1.0/",
  "avatarPermission": "onlyAuthor",
  "allowExcessivelyViolentUsage": false,
  "allowExcessivelySexualUsage": false,
  "commercialUsage": "personalNonProfit",
  "allowPoliticalOrReligiousUsage": false,
  "allowAntisocialOrHateUsage": false,
  "creditNotation": "required",
  "allowRedistribution": false,
  "modification": "prohibited"
}
```
> - **Strict VRM 1.0 Enum Sets**: `avatarPermission` ∈ `{"onlyAuthor", "onlySeparatelyLicensedPerson", "everyone"}`; `commercialUsage` ∈ `{"personalNonProfit", "personalProfit", "corporation"}`; `creditNotation` ∈ `{"required", "unnecessary"}`; `modification` ∈ `{"prohibited", "allowModification", "allowModificationRedistribution"}`.
> - **`"authors"` Replacement Semantics**: Whenever `"authors"` is present as a JSON array in `config/vrm_meta.json`, `loadVrmMetaJson()` completely replaces `scene.meta.authors` (even when empty `"authors": []` or whitespace-only, so `writeVRM()` catches an explicitly emptied author list instead of silently falling back to the default author).

---

## 6. `state/pipeline_state.json`

**Parsed by:** LLM-authoring design/workflow spec (tracks stage approvals, immutable snapshot SHA-256 hashes, and canonical `output/` records; not auto-parsed by bundled engine/QA scripts).

```json
{
  "character_name": "ExampleAvatar",
  "active_stage": 4,
  "approved_stages": [1, 2, 3],
  "snapshots": {
    "stage-3": {
      "path": "state/snapshots/stage-3/stage3_assembled.glb",
      "sha256": "<64-hex-sha256>",
      "audit_pass": true,
      "timestamp_utc": "2026-12-16T00:00:00Z"
    }
  },
  "canonical_outputs": {
    "vrm": { "path": "output/ExampleAvatar.vrm", "sha256": "" },
    "glb": { "path": "output/ExampleAvatar.glb", "sha256": "" }
  }
}
```
