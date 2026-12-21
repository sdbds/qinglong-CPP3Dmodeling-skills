# VRM 1.0, MToon + PBR & Expression Schema Contract

Reference contract for native C++ glTF 2.0 / VRM 1.0 serialization (`src/export_vrm.cpp`), skeleton design (`src/skeleton_template.hpp`), facial morphs (`src/expressions_template.hpp`), and texture baking (`src/bake.cu`, or `src/bake.cpp` on CPU).

---

## 1. File Outputs, Coordinates & Vertex Attributes

Produce two synchronized binaries from the same C++ scene graph:
1. **`output/<Name>.vrm`**: glTF 2.0 binary (`0x46546C67`, version `2`) containing:
   - `"extensionsUsed": ["VRMC_vrm", "VRMC_materials_mtoon", "VRMC_springBone"]` (add `"VRMC_springBone_extended_collider"` when extended plane colliders are used, `"KHR_materials_emissive_strength"` automatically when any material has `emissiveFactor > 1.0`, and `"VRMC_node_constraint"` only when constraints are authored; **never** leave any material on `KHR_materials_unlit` without `VRMC_materials_mtoon`).
   - Complete `skins`, `meshes` (with `targets` and `extras.targetNames`), `materials`, `textures`, `images` (PNG), `nodes`, `accessors`, `bufferViews`, and 4-byte padded binary chunk (`0x20` JSON padding, `0x00` BIN padding).
2. **`output/<Name>.glb`**: Standard glTF 2.0 PBR mirror sharing identical geometry, skeleton, weights, morphs, and PBR textures, with `VRMC_*` extensions stripped for generic PBR engines (preserving `"KHR_materials_emissive_strength"` whenever `emissiveFactor > 1.0`).

### Coordinate & Rest-Pose Convention
- **Units**: 1.0 = 1 meter, right-handed, **+Y up**, **+Z character forward** (VRM 1.0 faces `+Z`).
- **Root & Grounding**: Node 0 is root with identity TRS (`[0,0,0]`, `[0,0,0,1]`, `[1,1,1]`). The outermost standing contact surface rests on **`Y = 0.000`** (shoe outsoles when wearing footwear, or bare foot soles when barefoot). Complete bare feet are seated inside the shoe cavity at `Y = +sole_thickness_m` (or plantarflexed for high heels), documented in `config/anatomy.json`.
- **T-Pose & Uniform Scale**: All 54 Humanoid joints have identity local rotation (`[0,0,0,1]`) in bind pose, and every Humanoid bone plus its ancestor chain MUST have **positive uniform scale** (`VRMC_vrm-1.0` requirement — NEVER insert a non-uniform `EyeSocket_Scale` parent above `leftEye`/`rightEye`!). Arms extend straight along `+X` (character left) and `-X` (character right); palms face `-Y`; fingers extend along `±X` with thumbs angled slightly toward `+Z`.

### Vertex Attributes & Stylized Normal / Morph Ordering
- `POSITION` (`VEC3`, `FLOAT`, exact finite `min`/`max` bounds on accessor)
- `NORMAL` (`VEC3`, `FLOAT`, unit length) — for `Face`, run `head_template::computeStylizedFaceNormals()` **BEFORE** computing MikkTSpace `TANGENT` so `TANGENT` is orthonormal to the exported stylized `NORMAL` (`mtoon_tangents.mjs`).
- `TANGENT` (`VEC4`, `FLOAT`, MikkTSpace-compatible with handedness sign `w ∈ {-1, +1}`)
- `TEXCOORD_0` (`VEC2`, `FLOAT`, normalized in `[0, 1]`)
- Optional `TEXCOORD_1` (`VEC2`, `FLOAT`, e.g., root-to-tip hair strand UV `v ∈ [0, 1]`)
- `JOINTS_0` (`VEC4`, `UNSIGNED_SHORT` or `UNSIGNED_BYTE`)
- `WEIGHTS_0` (`VEC4`, `FLOAT`, normalized so `w0 + w1 + w2 + w3 = 1.0 ± 1e-3`)
- **Stage 6 Facial Morph `NORMAL` Deltas & 3-Tier Morph Encoding (`export_vrm.cpp`)**: When `Face` exports stylized proxy normals at rest, in Stage 6 `src/expressions_template.hpp` either **omit `targets[k].NORMAL`** (glTF 2.0 freezes base stylized normals natively at zero cost) OR compute `targets[k].NORMAL = computeStylizedFaceNormals(morphed) - computeStylizedFaceNormals(rest)` — **NEVER** add raw geometric normal deltas (`n_geo_morphed - n_geo_rest`) onto stylized rest normals (causes cel shadow flicker on `aa`/`happy`!). `export_vrm.cpp` encodes each morph target `POSITION` accessor using a 3-tier strategy:
  1. **`ZeroOnly`** (`nnz == 0`): glTF 2.0 §3.6.2.1 bufferView-less zero-byte accessor (`min/max = [0, 0, 0]`, `0` BIN bytes).
  2. **`Sparse`** (`0 < nnz` and `sparseBytes < 0.75 * denseBytes`): glTF 2.0 sparse accessor using `componentType: 5123` (`UNSIGNED_SHORT`) for `< 65,535` verts or `5125` (`UNSIGNED_INT`) for `>= 65,535` verts, omitting `target` on sparse bufferViews and including implicit `0.0` in `min`/`max`.
  3. **`Dense`**: standard dense `VEC3` `FLOAT` accessor when non-zero deltas exceed 75% of dense size.
- **NEVER use `COLOR_0` for outline width masks or physics pin weights!** Under glTF 2.0 and VRM 1.0 MToon, `COLOR_0` is strictly multiplied into `baseColor` albedo — setting `0.0` on eyes, nostrils, or mouth interior turns those surfaces pitch black. Use `VRMC_materials_mtoon.outlineWidthMultiplyTexture` (green channel) for outline modulation.

---

## 2. Canonical Mesh, Material & Image Naming Contract

Both `audit_avatar.py` and `verify_avatar.mjs` use word-boundary/camelCase tokenized matching. Follow these canonical names so automated audits, semantic masks, and strip checks classify every part accurately:

| Role | Canonical Mesh Name(s) | Semantic Mask ID (`verify_avatar.mjs`) | Notes |
| :--- | :--- | :--- | :--- |
| Head / Face Skin | `Face`, human `Ear` / `Ear_L` / `Ear_R` | Green `#00FF00` | Required for jaw-pinch, split-normal cheek continuity & exposed-ear checks (human `Ear*` stays Green & kept in `--mode strip`). **Never** name non-human animal ears `Ear_L/R` — use `AnimalEar_L/R` below! Keep `Face` separate from `Body` with seam-matched neck ring! Name `Face`'s material `Mat_Face_Skin` (avoiding `Eye`/`Eyes` or other non-skin `Lash`/`Brow`/`Mouth`/`Hair` tokens via tokenized matching, even when sharing `Tex_Face_Eyes`). |
| Non-Human Ears & Horns | `AnimalEar_L`, `AnimalEar_R` (or `BunnyEar_*`, `CatEar_*`, `FoxEar_*`, `KemonoEar_*`), `Horn_L`, `Horn_R`, `Antler_*` | Dark Grey `#404040` | Visible in `--head-only-portrait`, excluded from Green `#00FF00` face skin masks (even generic `Ear_L/R` meshes extending far outside `Face` are auto-demoted by `verify_avatar.mjs` with an advisory warning), and exempted from hair-root passage collisions in `clearance.cu`. |
| Underlying Bare Body | `Body` (or `Base_Body`) | Dark Grey `#404040` | Required for bare anatomy & `--mode strip`. Avoid ambiguous bare substrings (`Garment_*`, `Armor_*` are safely excluded by token matching). Sculpted fingernails are tagged via `HandFaceGroup::GroupNail` on the welded `Body`/`Hand` mesh rather than a separate `Fingernail` mesh. |
| Eyeballs / Lashes / Brows | `Eye_L`, `Eye_R`, `Cornea_L`, `Cornea_R`, `Brows_Lashes`, optional standalone `Brows` (plus `Eye_Shadow`) | Blue `#0000FF` (`Eye_Shadow` omitted/invisible) | `Eye_*`, `Cornea_*`, and `Eye_Shadow` use `outlineWidthMode: "none"`. `Cornea_*` and `Eye_Shadow` are auto-hidden in Stage 3 untextured clay/ortho so sculpted concave irises remain unobstructed, and `Eye_Shadow` is skipped (`invisibleMat`) in semantic masks so translucent upper-lid cast shadows do not distort Blue iris bounds (bind `Eye_Shadow` strictly to `head`, not `leftEye`/`rightEye`). Use standalone `Brows` (`EyeParams::separateBrowsMesh = true`) when brows should take hair-matched soft ink separately from black lashes (`verify_avatar.mjs` paints standalone `Brows` and `Face_Brow`/`Face_Lash` material slots Blue `#0000FF` even when sharing `Mat_Hair` or prefixed with `Face_`). Name eyewear/eyepatches `Glasses_*` / `Eyepatch_*` (excluded from Blue eye mask). |
| Oral Interior | `MouthInner` (or `Teeth`, `Tongue`) | Yellow `#FFFF00` | Recessed behind lip opening; zero outline or masked `0`. |
| Hair Scalp, Clumps & Cards | `Hair_Base`, `Hair_Dynamic`, `Hair_Inner`, `Hair_Cards` (plus `Hair_Crown_Arch`, `Hair_Canopy`, `CatEarPeaks`; Stage 3B 4-part debug: `Hair_Front`, optional `Hair_Front_Inner`, `Hair_Front_Cards`, `Hair_Side`, optional `Hair_Side_Inner`, `Hair_Side_Cards`, `Hair_Back`, `Hair_Back_Inner`, `Hair_Back_Cards`, `Hair_Top`, `Hair_Top_Inner`, optional `Hair_Top_Cards`) | Red `#FF0000` | `Hair_Base` (L0 watertight double-walled canopy) + `Hair_Dynamic` (L1 `MacroCanopy` + L2 surface-coupled sculpted clumps) + optional `Hair_Inner` (peekaboo dye Slot 7) + L3 `Hair_Cards` (ultra-thin curved single-sheet open Alpha-feathered cards on Slots `5..6`, `doubleSided: true`, `alphaMode: "MASK"`, `outlineMask = 0`); hair ear-tufts (`CatEarPeaks`, `Hair_CatEar`, classified as hair `partClass = 2` in `clearance.cu`) and `Hair_Crown_Arch` stay Red `#FF0000`, never expand `faceBox`, & stay kept in `--mode strip` (distinct from true kemonomimi `AnimalEar_L/R` / `CatEar_L/R` which stay neutral Grey `#404040`). Stage 3B 4-part debug meshes (`Hair_Front`, optional `Hair_Front_Inner`, `Hair_Front_Cards`, `Hair_Side`, optional `Hair_Side_Inner`, `Hair_Side_Cards`, `Hair_Back`, `Hair_Back_Inner`, `Hair_Back_Cards`, `Hair_Top`, `Hair_Top_Inner`, optional `Hair_Top_Cards`; optional `Hair_Front_Inner`/`Hair_Side_Inner`/`Hair_Top_Cards` are emitted in `appendTo()` only when non-empty) classify as `hair_dynamic` (Red `#FF0000`) for Stage 3B debug only — merge back to `Hair_Base`/`Hair_Dynamic`/`Hair_Inner`/`Hair_Cards` for Stage 4–7 VRM export to preserve draw-call budget. |
| Headwear | `Headwear_*` (`Beret`, `Hat`, `Helmet`, `Crown`, `Hood`, `Headband`, `Hairband`) | Magenta `#FF00FF` | Keep separate from `Hair_*`; note `matcap` is safely excluded from `cap`. `Headwear_*`, `TieCuff`, and hair accessories share the `'top'` (`呆毛/头饰`) visibility toggle group in `verify_avatar.mjs` (`--mode hair_segments`, `--hair-segments`) and `preview.mjs` (`#hair-segs`). |
| Head Accessories | `Headphones`, `Headset`, `Earrings`, `Hairpin`, `Hairclip`, `Hair_Ribbon` / `Hair_Bow`, `TieCuff` (`HairPack::tieCuff`), `Monocle` | Dark Grey `#404040` | Excluded from Green/Red/Blue face & hair masks and `faceBox`; auto-hidden during `--mode strip` while staying visible in `--head-only-portrait` (also covers `Tie_Cuff`, `Hair_TieCuff`, `Hair_Tie`, `Hair_Cuff`, `Hair_Ornament`, `Hair_Scrunchie`, `Hair_Barrette`, `Hair_Comb`, `EarCuff`). Shares the `'top'` (`呆毛/头饰`) visibility toggle group with `Headwear_*` in `verify_avatar.mjs` and `preview.mjs`. Bind `TieCuff` to `Tex_Costume_*` (not `Tex_Hair`) to avoid cross-mesh UV overlap QA failure. |
| Garments & Footwear | `Underwear`, `Top`, `Bottom`, `Dress`, `Outerwear`, `Cape`, `Gloves`, `Socks`, `Tights`, `Shoes`, `Boots`, `Sandals`, `Heels`, `Accessories` | Dark Grey `#404040` | Hidden automatically during `--mode strip`. Bare `Top` is Dark Grey garment (`cloth`), whereas `Hair_Top` / `Hair_Top_Inner` / `Hair_Top_Cards` are Red `#FF0000` hair (`hair_dynamic`). Bind `TieCuff` (`HairPack::tieCuff`) to `Tex_Costume_*` (not `Tex_Hair`) to avoid cross-mesh UV overlap QA failure. Footwear trims/laces should include `shoe`/`boot`/`sandal`/`heel`/`lace`/`strap`/`welt` tokens. |
| Texture Image Names | `<Atlas>_BaseColor`, `<Atlas>_Shade`, `<Atlas>_Normal`, `<Atlas>_ORM`, `<Atlas>_OutlineMask` | — | Include `BaseColor` in `gltf["images"][i]["name"]` so flat-fill detection (`< 90 KB`) targets albedo maps accurately. |

---

## 3. Canonical 54-Bone VRM 1.0 Humanoid Hierarchy

Every character MUST define all **54 standard Humanoid bones** under `extensions.VRMC_vrm.humanoid.humanBones` pointing to valid, distinct node indices:

- **Trunk & Head (8)**: `hips` → `spine` → `chest` → `upperChest` → `neck` → `head` → {`leftEye`, `rightEye`}
- **Arms (8)**: under `upperChest` → `{left|right}Shoulder` → `{left|right}UpperArm` → `{left|right}LowerArm` → `{left|right}Hand`
- **Fingers (30 — 15/hand)**: under `{left|right}Hand`:
  - `{left|right}ThumbMetacarpal` → `ThumbProximal` → `ThumbDistal`
  - `{left|right}{Index|Middle|Ring|Little}Proximal` → `Intermediate` → `Distal`
- **Legs & Feet (8)**: under `hips` → `{left|right}UpperLeg` → `{left|right}LowerLeg` → `{left|right}Foot` → `{left|right}Toes`
- **Auxiliary & Rigid Helper Bones** (outside `humanBones`, inside `skins[0].joints`): hair chains under `head`, cloth/cape/tail chains under `hips`/`spine`/`chest`, and 100%-rigid helper bones for buckles/clasps/pouches/glasses.

---

## 4. Dual-Channel Material Spec: Standard PBR + VRM 1.0 MToon

Every material MUST populate **both** `pbrMetallicRoughness` **and** `extensions.VRMC_materials_mtoon`.

### Texture Channel Roles (`src/bake.cu` or `src/bake.cpp` on CPU)
1. **`BaseColor` (sRGB PNG)**: Strictly **de-lit** local albedo + patterns/seams/blush/iris. Zero baked directional light, view-fixed specular, or T-pose cast shadows.
2. **`Shade` (sRGB PNG)**: Stylized shadow palette bound to `VRMC_materials_mtoon.shadeMultiplyTexture`. Because `Shade` already encodes the full shadow tint, set **`shadeColorFactor: [1.0, 1.0, 1.0]`** (do NOT multiply a second darkening factor like `[0.85, 0.85, 0.90]` on top of a pre-shaded texture!).
3. **`Normal` (Linear RGB PNG)**: MikkTSpace / glTF 2.0 tangent-space normal map (`+X = +u` right, `+Y = +v` down in glTF top-left UV coordinates—aligned with MikkTSpace bitangent `B = w * (N × T)`—and `+Z` out).
4. **`ORM` (Linear RGB PNG)**: **R = Micro-Cavity AO** (intrinsic self-mesh folds only, `<= 1.5 cm`), **G = Roughness**, **B = Metallic**. Bound to both `occlusionTexture` and `metallicRoughnessTexture`.
5. **Optional `OutlineWidthMask` (Linear PNG)**: Bound to `VRMC_materials_mtoon.outlineWidthMultiplyTexture` (MToon 1.0 reads the **green channel**): `1.0` on silhouettes, `0.0` on eyes, nostrils, mouth interior, inner lash edges, and feathered hair tips.

### Per-Material Harmonized Outlines (sRGB & Linear Factors)

> Always tint each material's `outlineColorFactor` (in **linear RGB**, per glTF/VRM 1.0 spec!) to a deeper warm/cool shift of its own palette (`outlineLightingMixFactor: 0.55–0.80`). For dark-skinned characters or black fabrics, match the darker base naturally rather than forcing pale outlines.

| Surface Type | PBR Roughness / Metallic | MToon `toony` / `shift` | Outline Width (`worldCoordinates`) | `outlineColorFactor` (sRGB → Linear RGB) |
| :--- | :---: | :---: | :---: | :--- |
| Light / Mid Face Skin | `0.78–0.85` / `0.0` | `0.85–0.92` / `-0.06~0.0` | **`0.0006–0.0009 m`** (masked `0` on eyes/nose/mouth) | `#8E5A5E` → `[0.27, 0.10, 0.11]` (scale darker for deep skin) |
| Body Skin / Hands | `0.72–0.82` / `0.0` | `0.82–0.90` / `-0.04~0.0` | **`0.0007–0.0010 m`** | `#885458` → `[0.24, 0.09, 0.10]` (scale darker for deep skin) |
| Eyes (Iris/Sclera) | `0.08–0.16` / `0.0` | `0.45–0.65` / `-0.10` | **`outlineWidthMode: "none"`** | *(none; optional `matcapTexture` wet glint + `emissiveTexture`)* |
| Cornea (`Cornea_L/R`, `alphaMode: "BLEND"`) | `0.03–0.06` / `0.0` | `0.35–0.55` / `-0.10` | **`outlineWidthMode: "none"`** | *(none; `matcapTexture` wet glint; bound to `leftEye`/`rightEye`)* |
| Eye Shadow (`Eye_Shadow`, `alphaMode: "BLEND"`) | `0.85–0.95` / `0.0` | `0.80–0.90` / `0.0` | **`outlineWidthMode: "none"`** | *(none; stationary upper-lid cast shadow; bound strictly to `head`)* |
| Hair Solid (`Hair_Base`/`Dynamic`/`Inner`, `alphaMode: "OPAQUE"`) | `0.38–0.52` / `0.0` | `0.78–0.88` / `-0.05` | **`0.0006–0.0010 m`** (masked `0` near tips/roots) | Hue-matched deep hair shadow (linear; safe to share RGBA atlas with `MASK` `Hair_Cards`) |
| Hair L3 Cards (`Hair_Cards`, `doubleSided: true`, `alphaMode: "MASK"`) | `0.38–0.52` / `0.0` | `0.78–0.88` / `-0.05` | **`outlineWidthMode: "none"`** (or `outlineMask = 0` on Slots `5..6`) | *(zero outline on transparent card borders!)* |
| White / Pastel Cloth | `0.82–0.92` / `0.0` | `0.80–0.88` / `-0.04` | **`0.0009–0.0013 m`** | `#5B6074` → `[0.10, 0.12, 0.17]` |
| Dark Cloth / Tights | `0.75–0.90` / `0.0` | `0.78–0.86` / `-0.04` | **`0.0010–0.0014 m`** | `#1E202C` → `[0.013, 0.014, 0.025]` |
| Glossy Leather / Shoes | `0.22–0.38` / `0.05–0.12` | `0.65–0.78` / `-0.02` | **`0.0010–0.0014 m`** | `#1A1820` → `[0.010, 0.009, 0.014]` |
| Metal / Jewelry | `0.15–0.30` / `0.85–0.98` | `0.55–0.70` / `0.0` | **`0.0007–0.0011 m`** | `#2B2E36` → `[0.024, 0.027, 0.037]` |

### Compliant JSON Material Template
```json
{
  "name": "Mat_Costume_Leather",
  "alphaMode": "OPAQUE",
  "doubleSided": false,
  "pbrMetallicRoughness": {
    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
    "baseColorTexture": { "index": 0 },
    "metallicFactor": 1.0,
    "roughnessFactor": 1.0,
    "metallicRoughnessTexture": { "index": 2 }
  },
  "normalTexture": { "index": 1, "scale": 1.0 },
  "occlusionTexture": { "index": 2, "strength": 0.65 },
  "emissiveFactor": [0.0, 0.0, 0.0],
  "extensions": {
    "VRMC_materials_mtoon": {
      "specVersion": "1.0",
      "transparentWithZWrite": false,
      "renderQueueOffsetNumber": 0,
      "shadeColorFactor": [1.0, 1.0, 1.0],
      "shadeMultiplyTexture": { "index": 3 },
      "shadingShiftFactor": -0.02,
      "shadingToonyFactor": 0.78,
      "giEqualizationFactor": 0.85,
      "matcapFactor": [0.0, 0.0, 0.0],
      "parametricRimColorFactor": [0.22, 0.22, 0.26],
      "parametricRimFresnelPowerFactor": 4.5,
      "parametricRimLiftFactor": 0.05,
      "rimLightingMixFactor": 0.6,
      "outlineWidthMode": "worldCoordinates",
      "outlineWidthFactor": 0.0012,
      "outlineWidthMultiplyTexture": { "index": 4 },
      "outlineColorFactor": [0.010, 0.009, 0.014],
      "outlineLightingMixFactor": 0.65
    }
  }
}
```
> Use `doubleSided: true` ONLY on single-ply cloth hems/ribbons or alpha-cutout hair/eyelashes; keep closed solid meshes single-sided. For feathered hair cards (`Hair_Cards`), use `"alphaMode": "MASK", "alphaCutoff": 0.45`–`0.50` with a 32-bit RGBA PNG (`savePngRGBA(..., true)`).
> **HDR Emissive (`KHR_materials_emissive_strength`)**: Per glTF 2.0, `emissiveFactor` channels must remain in `[0, 1]`. Whenever any authored `MaterialSpec::emissiveFactor` channel exceeds `1.0`, `export_vrm.cpp` automatically normalizes `emissiveFactor` by `peak = max(r, g, b)`, emits `"KHR_materials_emissive_strength": { "emissiveStrength": peak }` under `material.extensions`, and registers `"KHR_materials_emissive_strength"` in top-level `extensionsUsed` (for both `.vrm` and `.glb`).

---

## 5. 26-Key (`EA_*`) → 36 VRM 1.0 Expression Contract

Author **26 independent morph targets** on `Face` (`mesh.extras.targetNames`) and bind them to **32 required morph/neutral VRM 1.0 Expressions** (`14` required morph/neutral presets + `18` required custom part keys) plus `VRMC_vrm.lookAt` (`type: "bone"`, with `4` optional `look*` preset entries -> **18 VRM 1.0 `preset` keys** + **18 `custom` keys** = **36 total**). Every non-`neutral` morph expression MUST include non-empty, in-bounds `morphTargetBinds`.

- **Active-Only Secondary Morph Pruning (`expressions_template.hpp`) & Zero-Delta Bind Filtering (`export_vrm.cpp`)**: While `Face` carries all 26 `EA_*` targets, synchronized secondary facial meshes prune guaranteed-zero and all-zero targets: **`Brows_Lashes <= 16`** (11 eye + 5 brow targets only; omits all 10 mouth targets), standalone **`Brows <= 5`** (`EA_brow_*` only), and **`MouthInner <= 10`** (10 mouth targets only). During VRM export, `export_vrm.cpp` automatically filters out zero-delta mesh `morphTargetBinds` whenever at least one mesh carries non-zero deltas for that `EA_*` morph.
- **Strict Expression `override*` & Preset Key Contract**: Each expression's `overrideBlink`, `overrideLookAt`, and `overrideMouth` fields MUST strictly belong to **`{"none", "block", "blend"}`**. The **18 official VRM 1.0 `preset` expression keys** are: `neutral`, `aa`, `ih`, `ou`, `ee`, `oh`, `blink`, `blinkLeft`, `blinkRight`, `happy`, `angry`, `sad`, `relaxed`, `surprised`, `lookUp`, `lookDown`, `lookLeft`, and `lookRight`.

### The 26 Morph Keys (`EA_*`)
- **Eyes (11)**: `EA_blink`, `EA_blink_L`, `EA_blink_R`, `EA_blink_smile`, `EA_blink_smile_L`, `EA_blink_smile_R`, `EA_happy_eye`, `EA_angry_eye`, `EA_sad_eye`, `EA_relaxed_eye`, `EA_surprised_eye`
- **Mouth (10)**: `EA_aa`, `EA_ih`, `EA_ou`, `EA_ee`, `EA_oh`, `EA_happy_mouth`, `EA_angry_mouth`, `EA_sad_mouth`, `EA_relaxed_mouth`, `EA_surprised_mouth`
- **Brows (5)**: `EA_brow_happy`, `EA_brow_angry`, `EA_brow_sad`, `EA_brow_relaxed`, `EA_brow_surprised`

### Exact VRM 1.0 Expression Mapping (36 Total)

| Section | Exact Expression Keys | Count | Bound `EA_*` Keys (Weight `1.0`) | `overrideBlink` | `overrideLookAt` | `overrideMouth` |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `preset` | `neutral` | 1 | *(none)* | `"none"` | `"none"` | `"none"` |
| `preset` | `aa`, `ih`, `ou`, `ee`, `oh` | 5 | `EA_aa` .. `EA_oh` (1:1) | `"none"` | `"none"` | `"none"` |
| `preset` | `blink`, `blinkLeft`, `blinkRight` | 3 | `EA_blink`, `EA_blink_L`, `EA_blink_R` | `"none"` | `"none"` | `"none"` |
| `preset` | `happy`, `angry`, `sad`, `relaxed`, `surprised` | 5 | `EA_<e>_eye` + `EA_<e>_mouth` + `EA_brow_<e>` | `"block"` | `"block"` | `"block"` |
| `preset` (`lookAt`, *opt.*) | `lookUp`, `lookDown`, `lookLeft`, `lookRight` | 4 | Driven via `VRMC_vrm.lookAt` (`type: "bone"`) | `"none"` | `"none"` | `"none"` |
| `custom` | `blink_smile`, `blink_smile_L`, `blink_smile_R` | 3 | `EA_blink_smile`, `EA_blink_smile_L`, `EA_blink_smile_R` | `"block"` | `"block"` | `"none"` |
| `custom` | `happy_eye`, `angry_eye`, `sad_eye`, `relaxed_eye`, `surprised_eye` | 5 | `EA_<e>_eye` | `"block"` | `"block"` | `"none"` |
| `custom` | `happy_mouth`, `angry_mouth`, `sad_mouth`, `relaxed_mouth`, `surprised_mouth` | 5 | `EA_<e>_mouth` | `"none"` | `"none"` | `"block"` |
| `custom` | `brow_happy`, `brow_angry`, `brow_sad`, `brow_relaxed`, `brow_surprised` | 5 | `EA_brow_<e>` | `"none"` | `"none"` | `"none"` |

> Handedness check: `blinkLeft` closes the character's **left** eye (`+X` in VRM 1.0 facing `+Z`); `blinkRight` closes the **right** eye (`-X`).

### `VRMC_vrm.lookAt` Configuration
```json
{
  "lookAt": {
    "offsetFromHeadBone": [0.0, 0.06, 0.0],
    "type": "bone",
    "rangeMapHorizontalInner": { "inputMaxValue": 90.0, "outputScale": 10.0 },
    "rangeMapHorizontalOuter": { "inputMaxValue": 90.0, "outputScale": 10.0 },
    "rangeMapVerticalDown":    { "inputMaxValue": 90.0, "outputScale": 10.0 },
    "rangeMapVerticalUp":      { "inputMaxValue": 90.0, "outputScale": 10.0 }
  }
}
```
> `"lookAt.type": "bone"` is required for spherical/lens eyeballs (`audit_avatar.py --stage 6` hard-checks `"bone"`). In `export_vrm.cpp`, `"type": "bone"` is emitted iff both valid `leftEye` and `rightEye` humanoid bones exist in `humanoidToJoint`; if eye bones are absent, `export_vrm.cpp` automatically falls back to `"type": "expression"` so the output stays VRM 1.0 schema-valid.

---

## 6. `VRMC_springBone` (VRM 1.0 Spec) & Required `VRMC_vrm.meta`

- **Official `VRMC_springBone-1.0` Structural Invariants (Hard-Checked by `audit_avatar.py --stage 5`)**:
  - **Head → Tail Ancestor Chain**: Every consecutive pair `(joints[k], joints[k+1])` MUST have `joints[k]` as a strict ancestor of `joints[k+1]` (zero duplicate or sibling nodes in a chain).
  - **Tail Dummy Joint Rule**: The final node (`joints[-1]`) provides only the tail tip position and does not rotate itself — always include an unrotated tip dummy node (`10–30 mm` tangent extension on short bangs/side locks prevents tip jitter!).
  - **Center Space (`springs[*].center`)**: Set `center` to `hips` on long back hair, twin-tails, braids, skirts, and capes (or `head` on delicate bangs) so inertia evaluates in local space during running/teleporting instead of exploding horizontally. Per spec, `center` MUST be `joints[0]` or a strict ancestor of `joints[0]`, and MUST NOT be another chain's joint or descendant.
  - **Gravity & Colliders**: `gravityDir` must be non-zero whenever `gravityPower > 0`. Author `sphere`/`capsule` colliders on `head`, `neck`, `chest`, `upperChest`, `leftUpperArm`, `rightUpperArm`, `hips`, `leftUpperLeg`, `rightUpperLeg` grouped into `colliderGroups` (`HeadBody`, `PelvisLegs`), and optionally use `VRMC_springBone_extended_collider` `plane` on `head` as a forehead/cheek guard against bangs clipping into the face.
- **VRM 1.0 4-Segment Hair & Cloth Starting Parameters** *(VRM 1.0 native scale — NEVER paste Unreal KawaiiPhysics `0.05–0.25` stiffness directly into VRM 1.0!)*:

| Segment / Part | `stiffness` | `dragForce` | `gravityPower` | `hitRadius` (m) | Recommended `center` & Colliders |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Front / Bangs** | `1.5–2.2` | `0.55–0.75` | `0.05–0.15` | `0.010–0.015` | `head` (opt.) + `Head` sphere / forehead `plane`, +15–25 mm tail dummy |
| **Side / Cheek Locks** | `1.2–1.7` | `0.45–0.60` | `0.12–0.22` | `0.012–0.018` | `hips` or `head` + `Head` + `Neck` + `UpperChest` |
| **Back / Shingled Long Hair** | `0.7–1.2` | `0.35–0.50` | `0.22–0.38` | `0.018–0.025` | **`hips`** + `HeadBody` + `UpperArms` capsules |
| **Top / Ahoge / Tails / Braids** | `1.3–2.0` (ahoge) / `0.9–1.5` (tails/braids) | `0.40–0.55` | `0.05–0.12` / `0.25–0.45` | `0.010–0.020` | **`hips`** + `HeadBody` + `UpperArms` |
| **Skirts / Capes / Coat Hems** | `0.7–1.4` | `0.40–0.60` | `0.40–0.80` | `0.020–0.035` | **`hips`** + `PelvisLegs` |
| **Thin Ribbons / Ties / Tassels** | `0.5–1.0` | `0.30–0.45` | `0.50–0.90` | `0.010–0.015` | **`hips`** + `HeadBody` / `PelvisLegs` |

- **Symptom → VRM 1.0 SpringBone Tuning Decision Table** *(for Stage 5 `rig` & Stage 7 `motion` fixes)*:
  - **Excessive micro-jitter / buzzing**: increase `dragForce` (`+0.10..0.15`), lower `stiffness` slightly, and extend the unrotated final tail dummy joint by `15–25 mm` along the hair tangent.
  - **Stiff plastic board / no sway**: lower `stiffness` toward `0.7–1.1`, lower `dragForce` toward `0.35–0.45`, and confirm the chain has `>= 3` joints ending in a real tail dummy.
  - **Bone explosion / hair streams horizontally when walking or running**: set `springs[*].center` to the `hips` node index (never omit `center` on long back hair or capes!).
  - **Hair clips into face / chest / shoulders / arms**: increase `hitRadius` (`+0.005 m`), verify `colliderGroups` are bound to the chain, and widen/re-seat `head`/`chest`/`upperArm` capsules (or add a forehead `plane` extended collider for bangs).

```json
{
  "meta": {
    "name": "<CharacterName>",
    "version": "1.0.0",
    "authors": ["<AuthorName>"],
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
}
```
Populate user-approved metadata from `config/vrm_meta.json` in Stage 7 (`name`, non-empty `authors`, and `licenseUrl` are mandatory). `export_vrm.cpp` strictly validates the four VRM 1.0 `VrmMeta` enum fields:
- `avatarPermission`: `"onlyAuthor"` | `"onlySeparatelyLicensedPerson"` | `"everyone"`
- `commercialUsage`: `"personalNonProfit"` | `"personalProfit"` | `"corporation"`
- `creditNotation`: `"required"` | `"unnecessary"`
- `modification`: `"prohibited"` | `"allowModification"` | `"allowModificationRedistribution"`
