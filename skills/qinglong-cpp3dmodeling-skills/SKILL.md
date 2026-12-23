---
name: qinglong-cpp3dmodeling-skills
description: "[V1] End-to-end C++17 CPU or CUDA pipeline on Linux, macOS and Windows to build rigged, expressive, dynamically lit VRM 1.0 (.vrm) and glTF 2.0 (.glb) 3D character avatars from a single concept art illustration (with automated 8-view orthogonal turnaround synthesis and zero Blender or external 3D AI mesh generators). Covers welded quad-cage topology, configurable full/culled base anatomy, dual PBR + MToon 1.0 de-lit textures, 54 Humanoid bones, 26 EA_* morphs mapped to 32-36 VRM expressions, SpringBones, and automated geometric/likeness/WebGL QA gates. Trigger when building, rebuilding, or refining procedural C++ 3D character avatars (V1 baseline), or for live preview, visual QA playback and snapshot comparison of projects built with this skill."
---

# qinglong-cpp3dmodeling-skills (`V1 / 1.0.0-v1`)

Build a **universal, production-ready 3D character avatar** from a **single concept illustration** (Stage 2 synthesizes missing orthogonal turnarounds) using **C++17 with a CPU or CUDA profile** (zero Blender, zero external 3D AI mesh generators). Engine & schema version is locked by `engine_manifest.json` + `assets/engine/engine_version.hpp` (`1.0.0-v1`) to prevent mid-build template drift.

Deliverables: native **VRM 1.0 (`output/<Name>.vrm`)** + standard **glTF 2.0 PBR mirror (`output/<Name>.glb`)** + external lossless PNG channel maps (`output/textures/`), compatible with Unity (URP/UniVRM), Unreal, Godot, VRChat/VTuber apps, and Three.js (`@pixiv/three-vrm`).

---

## Live Preview & Visual QA (optional)

For preview-only requests, use the prebuilt [qinglong-CPP3Dmodeling-skills viewer](preview/README.txt) in this skill, not the production setup below. On Linux/macOS run `node --no-global-search-paths --no-addons preview/preview_server.mjs <avatar_workspace> --port 14832` from the skill root. For headless servers use SSH port forwarding as in [CPU setup](references/cpu.md). On Windows run `preview/Start.cmd` and select the avatar project root. The UI follows the browser language (English, Chinese, Japanese or Korean) until changed in its language menu. From the skill root in PowerShell:

```powershell
$node = if (Test-Path .\preview\runtime\node.exe) { '.\preview\runtime\node.exe' } else { 'node' }
& $node --no-global-search-paths --no-addons .\preview\preview_server.mjs "<avatar_workspace>" --port 0
```

Keep the server running during review and share its printed loopback URL. Read existing exports, reports and snapshots only. Do not generate viewer code, install packages, sync `preview/` into projects, rerun gates or change approvals to open the viewer. The source checkout uses an existing Node 22+; the standalone Windows package includes its own runtime.

QA comparisons default to aligned crossfades with an optional wipe. Distinguish actual reports and captured frames from illustrative animation; a verified snapshot is not a QA pass. Keep using `tools/build_preview.mjs` for offline single-file HTML.

## Host Requirements & Profile Selection (Choose One Before Building)

Choose **either** the **CUDA Profile** or the **Portable CPU Profile** before Stage 3, and stay on that profile for the entire run. Never run setup for preview-only requests.

| Aspect | Profile A: CUDA (Windows MSVC + NVIDIA GPU) | Profile B: Portable CPU (Linux / macOS / GPU-less Windows) |
| :--- | :--- | :--- |
| **Setup** | Run `setup-uv.ps1` from the workspace after approval; activate `.\.venv\Scripts\Activate.ps1`; install Node QA deps (`npm install --prefix tools --ignore-scripts`). | POSIX: `sh "$SKILL/setup-cpu.sh" "$WORK"` (or `setup-uv.sh` for Python only), then `. .venv/bin/activate` and `export AVATAR_SOFTWARE_RENDERING=1`. Windows CPU: `setup-uv.ps1` + MSVC `cl`. |
| **Compiler & Backends** | MSVC `cl` (C++17) + CUDA Toolkit `nvcc` 12+/13+ (`-DAVATAR_USE_HAIR_CUDA`, `-DAVATAR_USE_SKINNING_CUDA`, `clearance.cu`). | `python -B tools/run_cpu.py --stage N` (`-DAVATAR_CPU_ONLY`, C++17 CPU hair/skinning backends, `libpng` on POSIX / WIC on Windows). |
| **Texture Baker** | `src/bake.cu` (CUDA-accelerated hair atlas + 5-map rasterizer). | `src/bake.cpp` (C++17 5-map CPU rasterizer + CPU hair atlas fallback). |
| **Clearance Gate** | Mandatory `clearance.cu` check (`0` static intersections & `0` interior penetrations). | CUDA static intersection, interior penetration, and spacing measurements are **SKIPPED** (must be disclosed in snapshots & delivery; never claim zero collisions). |
| **Fallback Rule** | **A failing CUDA run must NEVER silently fall back to CPU.** | CPU builds may proceed after all applicable non-CUDA checks and user approvals pass. |

- **Common QA runtime (both profiles):** Python 3.11+ (`numpy`, `Pillow 13.0.0`, `scipy` for 50–100x faster CV gates — always invoke QA scripts with `python -B` to avoid `__pycache__` files), and Node.js 22+ (`verify_avatar.mjs` auto-detects `msedge` → `chrome` → bundled Chromium).
- **Detailed CPU instructions:** see [portable CPU workflow](references/cpu.md).

**Read references on demand (do not load all at once):**

| Reference File | Load When | Contents |
| :--- | :--- | :--- |
| `references/config-schemas.md` | Stage 1, 2, 4, 5, 7 | Canonical JSON schemas for `config/{traits,anatomy,face_anchors,garment_details,materials,springbones,vrm_meta}.json` and `state/pipeline_state.json`. |
| `references/engine-and-cli.md` | Stage 3–7 | Exact APIs for `assets/engine/*` (C++17/CUDA) and CLI flags, exit codes, and `verify_report.json` schema for all `scripts/*`. |
| `references/quad-cage-topology.md` | Stage 3–4 | Welded quad-cage anatomy, multi-archetype head/body/hair rules, layered clearances, resolution-tiered atlases (`<= 35 MiB`), de-lit CPU/CUDA baking. |
| `references/vrm1-schema-contract.md` | Stage 4–7 | glTF 2.0 / VRM 1.0 container rules, canonical naming contract, 54 bones, dual PBR + MToon 1.0 template, 26 `EA_*` → 36 VRM expressions, SpringBones, Meta. |
| `references/qa-gates-and-checklist.md` | Stage 3–8 | Exact 5-layer quantitative gate thresholds, multi-archetype CLI knobs, 12-Point Visual Checklist, **17-Item S/A/B/C Independent Subagent Scorecard**, Anti-Overcorrection Table, escalation rules. |
| `references/cpu.md` | Setup, Stage 3–8 (CPU) | Portable CPU profile setup (Linux/macOS/Windows CPU), headless SwiftShader validation, `run_cpu.py`, and clearance-skip disclosure policy. |
| `references/reference-normals.md` | Stage 2.5 (optional, **off by default, head-only**) | Opt-in head-only RGB-to-normal inference (`source` + 4 `head_*` views = 5 maps; ~428 MiB DAViD ONNX) or aligned `--normals-dir` import before modeling. |
| `references/normal-draft.md` | Start of Stage 3 (optional, requires Stage 2.5) | Build an experimental head-only quad draft from registered head silhouettes and Stage 2.5 four-view head normals. |
| `references/normal-fit.md` | Stage 3A/3B (optional, requires Stage 2.5) | Propose bounded position changes directly on existing neutral head/hair/headwear quad cages, with reference regions, occlusion and a held-out head view. |
| `references/face-priors.md` | Stage 2, 3A | Stage 3A pre-hair bare-face contour contract, `views.head_front.contours` schema, `check_face_priors.py` CLI, and blocking rules. |

---

## Non-Negotiable Engineering Rules

> **Quality Priority Order (higher rank wins whenever trade-offs arise):**
> `1. Concept-art identity` (never genericize unique traits/charm to stock anime templates) → `2. Front-face, eye & catchlight 1:1 likeness` (lock best face state across later stages) →
> `3. 360° & high-angle oblique (+35°/+45°俯视) cheek/face volume appeal` → `4. Layered hair delicacy, scalp rooting & tapered tips` →
> `5. Head-to-body proportion balance` → `6. Garments/materials` → `7. Quarter-step blink/expressions & rig` → `8. Render budget`.

1. **Decouple Head and Body until Stage 4.** Validate `Head` and `Body` independently in clay + quad wireframe before texturing or rigging so geometry defects never hide behind paint. Keep `Face` and `Body` as **separate named meshes with a seam-matched neck ring** (identical boundary positions, normals, and bone weights) rather than merging them into one monolithic mesh (preserves single-atlas isolation, compact 26-key facial morph targets, and exact auditor hooks).
2. **Base Anatomy & Hair Representation Modes (`--anatomy-mode` & `--hair-style`).**
   - **Quad-cage foundation:** Build `Body` and `Face` from welded quad control cages + Catmull-Clark subdivision (`subdiv.hpp`, `head_template.hpp`, `eye_common.hpp`, `eye_template.hpp`, `hair_template.hpp`, `hand_template.hpp`).
   - **Anatomy mode (`--anatomy-mode`):**
     - `full` (default): Continuous skin neck ↔ torso ↔ pelvis ↔ legs ↔ bare feet inside socks/shoes and arms ↔ bare 5-finger hands + sculpted nailbeds under gloves (`hand_template.hpp::attachToBody()`, `>= 3` loops/joint, true 3D thumb opposition).
     - `culled`: Allowed on non-removable opaque outfits/footwear to cull hidden under-garment body meshes and reclaim `15k–30k` triangles for hero costume/hair details.
   - **Eyes & oral cavity:** Model true 3D recessed eye sockets, multi-layer concave-dish eyeballs + wet cornea dome (`eye_template.hpp`; set `useLensEyeball = true` on large moe/chibi eyes to prevent bug-eye bulging, and `hp.buildLegacyEyeBrows = false` in `head_template.hpp`) centered on `leftEye`/`rightEye`, plus an inner oral cavity with teeth and tongue.
   - **Hair style (`--hair-style`):**
     - `layered` (default): Discrete layered overlapping sculpted quad ribbons with monotonic root-to-tip UVs (short hair `< max(0.25, 0.22 * height_m)` with `>= 6` non-fragment ribbons and valid UVs is exempted from single-blob FAIL).
     - `volumetric-cloud`: For massive fluffy/cloud/curled manes, pass `--hair-style volumetric-cloud` or name an inner volume core using hair + `{core, volume, cloud, fluff}` (`Hair_Core`/`Hair_Volume`/`Hair_Cloud`/`Hair_Fluff`). Both still require `>= 8` non-fragment (`>= 20`-vert) layered **outer** `Hair_Dynamic` ribbons (`hair_outer_comp_count`); degenerate UVs, `< 8` ribbons, or unrelated `>= 58 mm` non-core sausage strands still hard-FAIL.
   - **Naming ban:** Name non-human animal ears **`AnimalEar_L/R`** — **NEVER** `Ear_L/R` (reserved for human temporal ears painted Green `#00FF00` in semantic masks).
3. **Dual VRM 1.0 MToon + PBR Materials (De-Lit Yet Painterly).** Populate both `pbrMetallicRoughness` and `VRMC_materials_mtoon` (`specVersion: "1.0"`). Export **0 static inverted-hull outline triangles**; configure outlines strictly via MToon shader properties (`outlineWidthMode` + `outlineWidthMultiplyTexture` green channel — **NEVER** store outline masks in `COLOR_0`, which multiplies into `baseColor`!). Tint `outlineColorFactor` per material to its own shade palette (never blanket pure black on light skin/pastels). Load `views/*.png` via `png_io.hpp::loadPngRGBA` + **`texture_bake.hpp`** (`OrthoProjectionRig`, 5-map `AtlasCanvas`/`dilateAtlasSeams`/`exportCanvasPngs` for `BaseColor`/`Shade`/`Normal`/`ORM`/`OutlineMask`, plus synchronized 4-map `BaseColor`/`Shade`/`Normal`/`ORM` vector garment detail `stamp*()` helpers) into `bake.cpp` (CPU) or `bake.cu` (CUDA) to author rich de-lit albedo with 1:1 clothing motifs (zero baked directional lights or T-pose cast shadows, yet faithful iris/pupil art, lashes, blush/lips, fabric structure, stitches, emblems, buttons, lace, and gradients).
4. **Immutable Snapshots, Full Recursive Script Sync & Preservation Audits.** Save immutable artifacts in `state/snapshots/stage-N/` and SHA-256 hashes in `state/pipeline_state.json`. Before Stage 3 or Stage 4 gates, recursively sync **ALL files under `scripts/`** (all Python entry points incl. `check_textures.py`, the entire **`scripts/qa_lib/`** package, and all Node/Web files) into `tools/` and run `npm install --prefix tools --ignore-scripts`. From Stage 6 onward (and all post-completion edits), run `audit_avatar.py --preserve-from <prev.vrm>`.

---

## Production Budgets & Harmonized Core Gates

| Dimension | Target Budget | Hard Fail Threshold |
| :--- | :--- | :--- |
| Total Triangles | **60,000 ~ 120,000** (Face+Eyes 8k–18k, Body 14k–24k, Hair 10k–30k, Costume 23k–50k) | `> 150,000` |
| Static Outline Geometry | **0 tris** | `> 0` |
| Meshes / Primitives / Materials | **6–14 meshes** / `<= 28` primitives / `<= 16` materials | `> 36` primitives or `> 24` materials |
| Mesh Integrity | **0** degenerate tris (`area < 1e-10 m²`), **0** zero edges, **0** non-manifold edges on `Body`/`Face`/cloth | Any `> 0` |
| Base Body & Grounding | Continuous skin (`--anatomy-mode full` includes bare 5-finger hands & bare feet; `--anatomy-mode culled` permits hidden body culling under opaque shoes/gloves); outer standing soles at `Y = 0.000 ± 0.020 m` (hard-FAIL at Stage 4+), bare-foot elevation/heel pitch recorded in `config/anatomy.json` | Missing `Body` mesh, missing hands/feet in `full` mode, or ungrounded root (`|min Y| > 0.02 m` at Stage 4+) |
| Rest Clearances (CUDA measurement; CPU design targets) | **0** static intersections or buried interior penetrations (`clearance.cu`, which natively exempts overlapping `Hair_*` layering/rooting, `Hair_*` around `AnimalEar_*`/`Horn_*`, and the `Face`↔`Body` shared neck ring); layer minimums: L5 hardware/trims `>= 0.8 mm`, L1 base `>= 1.0 mm` (target `1.5–2.5 mm`), Hair vs skin `>= 1.5 mm`, L2–L4 garments `>= 2.0 mm`; **footwear trims/laces strictly `min <= 1.5 mm, max <= 5.5 mm`** | Static interpenetration, interior burial, or floating footwear trim |
| Texture Atlases & VRAM | **3–5 semantic sheets** (target `<= 6` sheets: `Face_Eyes`, `Body`, `Hair`, `Costume_A/B`), tiered resolutions (`2048²` primary `BaseColor` + `1024²`/`512²` secondary/channel maps) keeping BC7+Mip **`<= 35 MiB`**; UV fill `>= 75%`, bleed `>= 12 px` | Any texture `> 2048 px`, VRAM `> 45 MiB`, or single mesh split across `>= 3` `BaseColor` atlases |
| Rig & Skinning | **54 VRM 1.0 Humanoid bones** (unique valid nodes, positive uniform scale) + physics/rigid helpers; `WEIGHTS_0` normalized (`1.0 ± 1e-3`) | Missing/invalid Humanoid bone, non-uniform scale, or bad weights |
| Expressions | **26 `EA_*` morphs → 32 required VRM 1.0 Expressions** (`14` required morph/neutral presets + `18` required custom keys + mandatory `lookAt.type = "bone"` in Stage 6 QA — `export_vrm.cpp` falls back to `lookAt.type = "expression"` when eye bones are absent — up to **36** with 4 optional `look*` gaze presets), non-empty `morphTargetBinds`, mandatory `override* = "block"` | Missing required expression, `lookAt.type != "bone"`, empty bind, or cornea poke-through |
| Coordinates & Pose | Meters, right-handed, `+Y` up, `+Z` forward (VRM 1.0), Node 0 identity TRS, T-pose identity local bone rotations | Inverted winding or wrong facing |

---

## Project Directory Layout

```text
<avatar_workspace>/
├── input/                         # Original concept illustration(s) (read-only)
├── views/                         # Stage 2 orthogonal 8-view turnarounds (head_*, body_*)
├── config/                        # traits.json, anatomy.json, face_anchors.json, garment_details.json, hair_plan.json (opt.), materials.json, springbones.json, vrm_meta.json
├── src/                           # Copied assets/engine/* (incl. eye_common.hpp, skeleton_template.hpp, skinning.{hpp,cu}, expressions_template.hpp, export_vrm.{hpp,cpp}, texture_bake.hpp, engine_version.hpp) + character drivers (head_mesh.hpp, body_mesh.hpp, bake.cpp or bake.cu, main.cpp)
├── build/                         # stage3_{head,body,assembled}.glb, optional stage3_hair_4parts.glb (Stage 3B debug), stage4_assembled.{vrm,glb}, qa/
├── state/                         # pipeline_state.json + immutable snapshots/stage-{1..7}/
├── tools/                         # Recursively synced scripts/* including qa_lib/**; not preview/
└── output/                        # Canonical <Name>.vrm, <Name>.glb, textures/*.png
```

---

## 7-Stage Gated Workflow (+ Stage 8 Scoped Revisions)

Execute stages sequentially. Measure landmarks from `views/*.png` before coding (within ±5%). Before presenting Stage 3 or Stage 4 to the user, run up to **5 autonomous fix → re-render → re-audit loops** internally against all 5 QA layers (see `references/qa-gates-and-checklist.md` for thresholds, archetype knobs, and escalation rules if all 5 rounds still fail). Stop for user review at each stage gate unless autonomous multi-stage execution was explicitly requested.

### Stage 1: Source Intake & Trait Spec
1. Inspect `input/` (a single full-body concept illustration is sufficient).
2. Author `config/traits.json` (must-keep visual traits, palette, asymmetries, hidden layer intent) and initial `config/anatomy.json` (archetype, standing height `H`, crown-to-chin `HH`, sole offset, preliminary 54-bone coordinates in meters) following `references/config-schemas.md`.

### Stage 2: AI Multi-View Turnaround Generation & Review
1. Generate missing orthogonal reference views into `views/` conditioned on `input/` and `config/traits.json`:
   - `views/head_{front,left,right,back}.png`: high-res neutral-expression head close-ups, flat even lighting, uniform backdrop, aligned crown/eye/chin horizontals, and a **consistent bottom crop line** (neck/upper-chest bust level across all 4 head views so silhouette bands align cleanly).
   - `views/body_{front,left,right,back}.png`: full-body strict orthographic T-pose (arms horizontal, palms `-Y`, 5 spread fingers, grounded feet), flat de-lit lighting, uniform backdrop.
2. **Gate 2 & LLM Semantic Anchors (`face_anchors.json` + `garment_details.json`)**: Assemble `views/stage2_8views_review.png` (on POSIX run `python -B tools/build_view_sheet.py`; Windows may use `avatar::review::Plate` in `review_sheet.hpp`) with landmark guide lines. Visually inspect `views/head_{front,left,right}.png` to author **`config/face_anchors.json`** (normalized `[0..1]` `face_box`, `eye_boxes`, `chin_xy`, `crown_xy`, `nose_tip_xy`, `skin_samples_xy`, `hair_samples_xy`, `non_face_boxes`), AND inspect `views/body_{front,back,left,right}.png` to author **`config/garment_details.json`** (6–15 key clothing details: collar/bow, corset/waist crosses, cuff cross-stitches, buttons, lace trims, asymmetric buckles/straps, shoe details — per `references/config-schemas.md`) so Stage 3/4 face & garment checks combine **LLM semantic anchors + pixel-exact 1024px CV**. Check cross-view left/right handedness and Z-depth consistency (`<= 20 mm`):
   - **Case A — Stage 2 AI-generated view contradicts by `>= 20 mm`**: Regenerate or locally edit that offending view BEFORE Stage 3 (if image editing is unavailable, regenerate with tighter geometric prompt constraints or stop for user help). **NEVER waive AI-generated views!**
   - **Case B — User-supplied read-only multi-views contradict by `>= 20 mm`**: Never overwrite user files or self-waive. Measure the exact delta, ask the user either to provide a registered copy in `views/registered/` OR to explicitly approve a localized `"reference_conflicts"` entry (`source: "user_supplied"`, `user_approved: true`) in `config/traits.json` for `check_silhouette.py --conflicts`.
3. Refine `config/anatomy.json` from approved views. Record the visible eye openings, upper lash endpoints and two face widths in `views.head_front.contours` of `config/face_anchors.json` per [Stage 3A contour priors](references/face-priors.md). Never infer the reference from the model. Pause for user confirmation.

### Stage 2.5: Head Reference Surface Normals (Optional — Disabled by Default, Head-Only)
**Disabled by default** because local inference requires a ~428 MiB ONNX model download (`build/models/normal-model-vitb16_384.onnx` + `onnxruntime`) or user-supplied camera-space normal maps (`--normals-dir`). **In standard runs, proceed directly from Gate 2 approval to Stage 3 (`check_face_priors.py --prepare`)** without prompting to download weights.

Run Stage 2.5 **only** when the user explicitly opts in (or supplies `--normals-dir` / pre-staged weights and asks to use normals): follow [reference normals](references/reference-normals.md), run `python -B tools/prepare_reference_normals.py --source input/concept.png` (**head-only**: processes `source` + the 4 head views `views/head_{front,left,right,back}.png`, 5 normal maps total; `body_*` views are skipped), inspect `build/qa/stage2_5/normal_review.png`, and verify freshness with `--check`. Keep `input/` and `views/` read-only, and never substitute these maps for approved contours, metric dimensions, or Stage 4 tangent-space textures.

### Stage 3: Decoupled Head & Body Clay / Wireframe Check
Read `references/engine-and-cli.md` and `references/quad-cage-topology.md`. Copy `assets/engine/*` into `src/` and sync **all** `scripts/*` into `tools/`.

**Optional head-only normal-driven blockout / quad-fit (only when Stage 2.5 is enabled; skipped by default):** If Stage 2.5 was explicitly enabled and no head cage exists yet, you may build an experimental head-only draft via [normal draft](references/normal-draft.md) (`python -B tools/build_normal_draft.py --source input/concept.png`, kept outside production exports and gate directories); or if a neutral head/hair cage already exists, optionally [fit existing head quads](references/normal-fit.md) using visible RGB regions, locked seams, and a held-out head camera. Never apply automatically, substitute an angle for likeness, or skip the bare-face stop below.

**Agent responsibility:** after Gate 2 approval (and Stage 2.5 review only if enabled), run both Stage 3A contour checks below yourself in the avatar workspace, before and after building the bare face. Show the user the overlays and summarize discrepancies, not a list of commands to run. If input, permissions or tools are missing, stop at that step and request only what is missing. Never infer a pass.

**Before shaping the face:** read [the contour contract](references/face-priors.md), run `python -B tools/check_face_priors.py --prepare` and visually verify the trace in `build/qa/stage3/face_priors/face_targets.png`. Use the visible eye angles, offsets, sizes and jaw widths in `face_targets.json` as priors, not a generic preset's proportions. For an `OCCLUDED` eye, request a clear reference instead of fitting the visible fragment or mirroring the other eye. REVIEW cannot advance to hair.
1. **Stage 3A — Bare Head, Eyes & Lashes First (`src/head_mesh.hpp`)**:
   - **Head & orbital setup:** Start from `avatar::head_template::makeHeadPreset(HeadArchetype::...)` + optional `applyEyeLashPreset(hp, EyeLashPreset::...)` (`ClassicAnime`, `BoldMoeDoll`, `SleekCatEye`, `IdolGraphic`, `DramaticDoubleWing`, `DreamyFeathered`, `CoolHalfLidded`, `RealisticCurled`), then override `HeadParams` (`openNeckBottom = true`, `buildEars = false` for kemonomimi with `AnimalEar_L/R`, `chinBowlRoundness`, `jawLiftFrac`, `eyeCantDeg` `14–18°`, 5 `EyeApertureShape` modes + `customLidContour`, `outerCanthusWrapDeg`, `irisOffsetXMm`, `useLensEyeball = true` when large moe eyes wrap `> 72%` of sphere radius, `gazeCantFactor = 0.45–0.58`, `browWidthMm = 0.65–1.0 mm` — full knobs in `references/engine-and-cli.md` & `references/quad-cage-topology.md`).
   - **Silhouette fit:** Refine front cheek/jaw and side-profile curves with `applySymmetricRbfResidual()` against `views/head_{front,left}.png`.
   - **Eyes & lashes:** Replace `head.eyeL`, `head.eyeR`, and `head.browsLashes` using **`eye_template.hpp`** (`fromHeadParams(hp, head.leftEyeCenter)` + `makeOrbitalSurfaceProjector(head.face, head.leftEyeCenter, head.rightEyeCenter)` + `build(ep)`), selecting from the 8 `LashStyle` modes + orthogonal lash toggles + freeform `customLashTufts`, keeping translucent `Eye_Shadow` opacity `<= 0.45`.
   - **Hard bans (Stage 3A):**
     - **NEVER** locally hack `head_template.hpp`.
     - **NEVER** export duplicate `head.*` eye/brow meshes.
     - **NEVER** replace `eye_template::build()` with flat paper strips or apply manual `+Z` floating lash lifts.
   - **Verify before hair:** Visually inspect the bare face/eyes/lashes contour in front & 90° profile, then pass the hard stop below.
   **Hard stop before hair:** export the hairless neutral head as `build/stage3_face.glb`. Run `python -B tools/check_face_priors.py --model build/stage3_face.glb` and inspect the chin-locked overlay and both side profiles. Require exit 0 and a current `bare_head` PASS before Stage 3B. On FAIL adjust the face, eyes or lashes, re-export and repeat; on REVIEW/ERROR resolve the reference or missing evidence first. Never use bangs to hide an error. Recheck after face changes. This is independent of all later Stage 3/4 gates.

2. **Stage 3B — Layered Hair (`src/head_mesh.hpp`) & Body (`src/body_mesh.hpp`)**:
   - **Hair Build Steps (Hair Engine v2 — `10k–30k` tris total):**
     - *Profile fork:* **CUDA** compiles `hair_template.hpp` + `hair_field.hpp` + `hair_field.cu` with `-DAVATAR_USE_HAIR_CUDA`; **CPU** uses the C++17 CPU fallback via `run_cpu.py --stage 3`.
     - *L0 base & flow field:* Initialize `HairSpec::fromHeadParams(hp)` (with optional `PartingBarrier`, `TieZone`, `GuideCurve`) and call `buildHairBaseAndField(spec)` (`Hair_Base` + 3-stage Sparse Jacobi-PCG `HairFlowField`).
     - *L1 macro canopy:* Compose `addFlowMacroCanopy()` (staggered V-notch split-hem cutouts `hemSplitStartT >= 0.28`, `hemTipCurlUpMm`, optional `Hair_Inner` on Slot 7) or multi-tier **`addShingledFluffLayers()`** (2–4 staggered split-hem cloud-fluff tiers + deep-notched `Hair_Inner`).
     - *L2 sculpted clumps:* Add surface-coupled `addCoupledClumpTier()`, `addAiryBangs()`, `addCheekFramingLocks()`, **`addCrownPartingArches()`** (closing bald 90° side temples), `addCatEarPeaks()`, **`addBraidStrand()`**, **`addHairBun()`**, `addFlowTailBundle()` (with separate `TieCuff`), and `addAhoge()`.
     - *L3 flyaways & finalize:* Add open alpha-feathered `addAlphaFlyawayCards()` (`Hair_Cards`, `nm = 0`, `outlineMask = 0`), then call `finalizeHairPack()` (clearance + Spatial Normal Transfer + 3D Spatial AO).
     - *Alternative declarative / preset entry:* Load `config/hair_plan.json` via `buildHairFromJsonFile()` (`evalScalpAnchor()` + spline strands) or start from 7 presets via `buildHairPreset()` (full API in `references/engine-and-cli.md`).
   - **Hair 4-Segment Debug & Toggle Preview (Optional Stage 3B):**
     - Use `splitHairPackToFourParts(pack)` (`Hair_Base`, `Hair_{Front,Side,Back,Top}[_Inner|_Cards]`, `TieCuff`), `filterHairPackBySegments(pack, ...)`, or `HairSpec::enabledSegments` to export `build/stage3_hair_4parts.glb` (bare head + `HairFourPartMeshes::appendTo(parts)`), while keeping `build/stage3_assembled.glb` and Stage 4–7 VRM merged.
     - Inspect segment-by-segment via `node tools/verify_avatar.mjs build/stage3_hair_4parts.glb --mode hair_segments --out build/qa/stage3` (add `--head-only-portrait` if body meshes are present; supports `--hair-segments front,side`) and `node tools/build_preview.mjs build/stage3_hair_4parts.glb views/stage3_hair_preview.html`.
   - **Hair Hard Bans (NEVER violate):**
     - **NEVER** voxel/SDF-remesh hair into one solid blob.
     - **NEVER** assemble a mane out of thick separated `70–90 mm × 15–28 mm` banana/octopus logs (hard-FAILED by `audit_avatar.py`).
     - **NEVER** inflate `>= 58 mm` bloated sausage tubes.
     - **NEVER** pass wide blunt `widthTipMm >= 22 mm` on tapered solid bangs.
   - **Export head clay:** Export `build/stage3_head.glb`.
   - **Body (`src/body_mesh.hpp`):**
     - Build watertight `Body` using `subdiv.hpp` + `topology_kit.hpp` (`buildShoulderSpiralBranch`, `buildPelvisBriefsBranch`, **`carveSymmetricChestHoles()`** leaving `sternumGapCols >= 1` around `X = 0` + `makeBustPreset()` + circular-teardrop **`insetChestLoops()`**, `addJointFlexRings`, `evalSagittalSpineOffsetMm`, `makeIsotropicCloth` / `splitLongBands`, `gridCap` / `quadEllipsoid`) + **`hand_template.hpp`** (`attachToBody()` welded to a 16-vert forearm ring before unified `body.subdivide(1)`) + bare feet, top neck ring matched to `HeadPack::neckBottomLoop`, plus modular seam-welded garments (`Top`, `Bottom`, `Outerwear`, `Gloves`, `Socks`, `Shoes`, `Accessories`) with per-layer clearances.
     - **Body Hard Bans:** **NEVER** punch chest holes touching `X = 0` or extrude rectangular chest bricks; verify asymmetric panel `[minX, maxX]` handedness (`u_back = π - u_front`, **NEVER** `u_front + π`).
     - *Profile fork:* **CUDA** runs `clearance.cu` (`0` surface intersections AND `0` interior buried penetrations); **CPU** skips `clearance.cu` and records the omission per `references/cpu.md`. Export `build/stage3_body.glb`.
3. **Assembled Clay Export**: Export combined (unwelded `Face` + `Body` + hair + garments) `build/stage3_assembled.glb` via `export_glb.cpp::writeGLB` (supports open neck on `Face` and preserves populated UVs).
4. **Gate 3 Verification**:
   - `python -B tools/audit_avatar.py build/stage3_assembled.glb --stage 3 [--anatomy-mode full|culled] [--hair-style layered|volumetric-cloud]` (automatically runs `check_topology.py` T1–T6 plus hair voxel-blob, eye bulge wrap, and floating lash audits; also run on `stage3_head.glb` / `stage3_body.glb`).
   - Single-session renders (add `--head-only-portrait` if `views/head_*.png` omit shoulders; default `--head-frame-mode auto` prevents cropping fluffy manes/wide animal ears when `--head-only-portrait` is set, or pass `--head-frame-mode full`; `clay` also emits **`stage3_oblique_face.png`** high-angle `+35°/+45°`俯视 face closeups):
     `node tools/verify_avatar.mjs build/stage3_assembled.glb --mode clay,ortho,strip --out build/qa/stage3`
   - Once `verify_avatar.mjs` finishes, the Python checks below can run in parallel:
   - **Optional head-only advisory (only if Stage 2.5 was enabled; skipped by default):** `python -B tools/check_normals.py --source input/concept.png --head-height-m <HH>` (compares the 4 head views `head_{front,left,right,back}` using the same original, crop and views as Stage 2.5). Show `build/qa/stage3/normal_comparison/normal_comparison.png` and summarize [per-pixel angular differences](references/reference-normals.md#stage-3-clay-comparison), coverage, and any unavailable head views. No angle/coverage threshold, automatic correction, retry, or gate failure from this diagnostic.
   - `python -B tools/check_silhouette.py --views-dir views --renders-dir build/qa/stage3 --height-m <H> --head-height-m <HH> --out-dir build/qa/stage3/silhouette` (optional `--conflicts config/traits.json` only for Case B; optional `--pose apose` if reference is A-pose).
   - `python -B tools/check_face_likeness.py --views-dir views --renders-dir build/qa/stage3 --masks-dir build/qa/stage3/masks --traits config/traits.json --anchors config/face_anchors.json --head-height-m <HH> --allow-clay --out-dir build/qa/stage3/face_likeness`
   - When `config/garment_details.json` is authored, also run Stage 3 structural motif check (catches missing 3D collars, belts, straps, buckles, and crosses BEFORE Stage 4 texturing!):
     `python -B tools/check_textures.py --views-dir views --renders-dir build/qa/stage3 --details config/garment_details.json --allow-clay --out-dir build/qa/stage3/textures`
   - Visually inspect **`stage3_oblique_face.png`** (high-angle `+35°/+45°`俯视 face closeups for sunken cheeks or far-side hair spikes), `face_diff_head_{front,left}.png`, `eye_closeup_diff.png`, and `stage3/textures/garment_details_sheet.png` (confirming the reference green mask tracks the real face cleanly before trusting numbers!) and complete the 12-Point Visual Checklist (`references/qa-gates-and-checklist.md`).
   - **Independent Subagent 17-Item S/A/B/C Blind Evaluation (Stage 3 / 4 / 7 handoff):** Summon a fresh read-only review subagent (giving it **ONLY** `input/`, `views/`, rendered ortho/oblique/closeup/expression PNGs, and the [17-Item S/A/B/C Rubric](references/qa-gates-and-checklist.md#6-independent-subagent-17-item-sabc-evaluation-rubric) — **NEVER** pass builder self-evaluations) to score all applicable items (`S`/`A`/`B`/`C` with concrete visual evidence) and write `build/qa/stage3/independent_review.json`. Fix any `B` or `C` item before user handoff.

### Stage 4: Seam-Matched Assembly, Semantic UV & De-Lit MToon/PBR Materials
Read `references/vrm1-schema-contract.md`.
1. Seam-match `Face` and `Body` neck boundary rings (identical positions and normals; match the weights when binding below) while keeping separate named meshes. Apply C¹-continuous `computeStylizedFaceNormals()`.
2. Unwrap & pack semantic atlases with `uv_harmonic.hpp` (`applyBoxes` normalizes to `[0, 1]` by default; follow tiered resolutions in `references/quad-cage-topology.md` so BC7+Mip `<= 35 MiB`). Compute MikkTSpace `TANGENT` (`third_party/mikktspace.c`).
3. **Texture Baking** (*Profile fork:* **CUDA** authors `src/bake.cu`; **CPU** authors `src/bake.cpp` and runs `python -B tools/run_cpu.py --stage 4`):
   - Load `views/*.png` via `png_io.hpp::loadPngRGBA` + **`texture_bake.hpp`** (`OrthoProjectionRig` 4-view garment projection, 5-map `AtlasCanvas`, synchronized 4-map vector detail stamps, `dilateAtlasSeams(canvas, 16)`, `exportCanvasPngs()`) to bake de-lit `BaseColor`, `Shade`, `Normal`, `ORM`, and `OutlineMask` (linear green channel) plus optional `Matcap` / `Emissive`.
   - Use `eye_template::bakeIrisMaps()` for optical eye/cornea/`Eye_Shadow` maps and `hair_template::bakeHairMapsV2()` (GPU via `hair_field.cu` on CUDA; C++17 fallback on CPU) for the 1024×1024 8-slot FBM Hair Atlas (`Hair_Cards` on Slots `5..6` with `doubleSided: true`, `alphaMode: "MASK"`, `outlineMask = 0`) + `256×256` `angelRingMatcap`, writing `HairPack::dynamicNormals`/`innerNormals`/`cardsNormals` into glTF `NORMAL` and `dynamicAo` into hair ORM/color.

4. **Stage 4 bind skeleton (required before VRM export)**: In the character driver, initialize the fresh `avatar::vrm_export::VrmScene scene` using the final Stage 3 `head` (eye centers in mm). A PBR-only GLB may be unrigged, but `writeVRM` and `writeVrmAndGlb` require a valid Humanoid. Do not defer this setup to Stage 5.

   ```cpp
   scene.skeleton = avatar::skeleton_template::loadFromAnatomyJson("config/anatomy.json");
   avatar::skeleton_template::snapEyesFromHeadPack(scene.skeleton, head.leftEyeCenter, head.rightEyeCenter);
   scene.skeleton.validateVrm1Invariants();
   scene.exportRig = true;
   scene.exportExpressions = false;
   ```

   For this rest-pose preview, use temporary `skinRigid` bindings (eyes to their eye bones, head parts to head, body to hips) and `matchNeckSeamWeights`. Replace preview weights in Stage 5. Use `writeVrmAndGlb` for `build/stage4_assembled.vrm` and `build/stage4_assembled.glb`, then build the offline viewer:
   `node tools/build_preview.mjs build/stage4_assembled.vrm views/stage4_preview.html` (uses the merged Stage 4 VRM, where `Hair_Dynamic`/`Hair_Inner`/`Hair_Cards` group under `后发` — disabling `前发`/`侧发` — while `Headwear_*`/`TieCuff`/hair accessories remain toggleable under `呆毛/头饰`, and `--hair-segments back` or `none` hides `'top'` headwear/accessories too; use `build/stage3_hair_4parts.glb` for per-segment 4-way hair toggling).
5. **Gate 4 Verification**:
   - `python -B tools/audit_avatar.py build/stage4_assembled.vrm --stage 4 [--anatomy-mode full|culled] [--hair-style layered|volumetric-cloud]`
   - `node tools/verify_avatar.mjs build/stage4_assembled.vrm --mode ortho,stage4 --out build/qa/stage4` (add `--head-only-portrait` if `views/head_*.png` omit shoulders; outputs 8 ortho views, MSAA-free semantic masks, perspective FoV 38° turnaround + close-ups, **`stage4_oblique_face.png`** high-angle `+35°/+45°`俯视 face closeups, Dynamic 3-Light Rotation Sheet, **zoomed 6-tile `stage4_garment_closeups.png`**, and `verify_report.json`).
   - Run all **four** orthographic likeness & texture gates against `build/qa/stage4` (once `verify_avatar.mjs` finishes, these four read-only Python checks can be run in parallel):
     1. `python -B tools/check_silhouette.py --views-dir views --renders-dir build/qa/stage4 --height-m <H> --head-height-m <HH> --out-dir build/qa/stage4/silhouette`
     2. `python -B tools/check_face_likeness.py --views-dir views --renders-dir build/qa/stage4 --masks-dir build/qa/stage4/masks --traits config/traits.json --anchors config/face_anchors.json --head-height-m <HH> --out-dir build/qa/stage4/face_likeness`
     3. `python -B tools/check_body_likeness.py --views-dir views --renders-dir build/qa/stage4 --height-m <H> --out-dir build/qa/stage4/body_likeness`
     4. **`python -B tools/check_textures.py --model build/stage4_assembled.vrm --views-dir views --renders-dir build/qa/stage4 --details config/garment_details.json --out-dir build/qa/stage4/textures`** (audits UV overlap/stretch/texel-density/seam-dilation, Normal/ORM/Shade/BaseColor channels, full-1024px high-frequency garment edges, and every per-motif ROI in `garment_details.json`!).
   - Visually inspect **`stage4_oblique_face.png`** (for high-angle `+35°/+45°`俯视 sunken cheeks, cross-eyed gaze, catchlight drift, or far-side hair spikes), `stage4_garment_closeups.png`, `texture_atlas_review.png`, `texture_detail_diff_*.png`, and `garment_details_sheet.png`, then summon an independent read-only subagent to execute the **17-Item S/A/B/C Blind Evaluation** ([17-Item S/A/B/C Rubric](references/qa-gates-and-checklist.md#6-independent-subagent-17-item-sabc-evaluation-rubric) → `build/qa/stage4/independent_review.json`; zero `B`/`C` grades allowed on applicable items) before user handoff.

### Stage 5: 54-Bone Rigging, Skinning & SpringBones
1. Reuse the Stage 4 skeleton (or reconstruct it from the same anatomy and snapped eye pivots). Add physics with `avatar::skeleton_template::applySpringBonesJson(skel, "config/springbones.json")`, then call `skel.validateVrm1Invariants()` again.
2. Compute normalized `JOINTS_0`/`WEIGHTS_0` via built-in **`skinning.hpp` + `skinning.cu`** (`skinBodyAnatomical`, `skinFace`, `matchNeckSeamWeights`, GPU/CPU `transferWeightsFromSurface` for garments, `skinHairWithSpringChains`, `skinRigid` for 100%-rigid hardware helpers). Export `build/stage5_rigged.vrm` (and synchronized PBR `.glb` mirrors) using built-in **`export_vrm.hpp` / `export_vrm.cpp`** (`loadMaterialsJson`, `loadVrmMetaJson`, `writeVRM`, `writeVrmAndGlb` — with automatic glTF 2.0 sparse morph target encoding for compact facial blendshapes).
3. **Gate 5**:
   - `python -B tools/audit_avatar.py build/stage5_rigged.vrm --stage 5 [--anatomy-mode full|culled] [--hair-style layered|volumetric-cloud]`
   - `node tools/verify_avatar.mjs build/stage5_rigged.vrm --mode rig,strip --out build/qa/stage5` (verifies `missingBones` for all 54 humanoid bones and zero blank frames in `verify_report.json`, while rendering live A-pose, overhead+elbow, 90° seated, spine twist, head turn, 5-finger fist, hip-sway SpringBone settlement, and posed/bare-body strips to `stage5_rig_stress.png` and `strip_bare_body.png` for visual inspection).

### Stage 6: 26-Key Decomposed Expressions (`EA_*` → 32 Required / 36 Total VRM Expressions)
1. Generate all 26 cornea-safe `EA_*` morph targets and 32 required (+ 4 optional `look*`) VRM 1.0 expression bindings via built-in **`expressions_template.hpp`** (`fromHeadParams(hp, head)` + `buildDefaultExpressions(face, fp)`), customize any character-specific expressions on top, set `scene.exportExpressions = true`, and export via `export_vrm.cpp` (`VRMC_vrm.lookAt.type = "bone"` + mandatory `override* = "block"`). Stage 6 `--preserve-from` allows `VRMC_vrm.lookAt` authoring under `--preserve-scope non-face` and locks `lookAt` from Stage 7+.
2. **Gate 6**:
   - `python -B tools/audit_avatar.py build/stage6_expressive.vrm --stage 6 --preserve-from state/snapshots/stage-5/stage5_rigged.vrm`
   - `node tools/verify_avatar.mjs build/stage6_expressive.vrm --mode expressions --out build/qa/stage6` (verifies quarter-step `blink@0.25/0.5/0.75/1.0` + 0.5/1.0 expression weights, `lookUp/Down/Left/Right` gaze, `happy+blink` / `happy+lookLeft` / `surprised+aa` override blocks, and non-zero pixel deltas in `verify_report.json`).

### Stage 7: VRMA Motion Test, VRM Meta & Atomic Release
1. Populate `config/vrm_meta.json` (`authors` non-empty). Use `writeVrmAndGlb` for the candidate pair `build/stage7_release.{vrm,glb}`, not the live output paths.
2. Run `node tools/verify_avatar.mjs build/stage7_release.vrm --mode motion --vrma <clip.vrma> --out build/qa/stage7` (omit `--vrma` only when testing built-in procedural walk; if `--vrma` is given, 0 clips/tracks fails non-zero).
3. Run `python -B tools/audit_avatar.py build/stage7_release.vrm --stage 7 --preserve-from state/snapshots/stage-6/stage6_expressive.vrm --preserve-scope all` to freeze the approved facial morphs and bindings as well as the rig and materials. Verify `gltf_validator.json` has `0` errors, `verify_report.json` has `"ok": true`, and summon an independent read-only subagent to score **all 17 items** on the [17-Item S/A/B/C Rubric](references/qa-gates-and-checklist.md#6-independent-subagent-17-item-sabc-evaluation-rubric) (`build/qa/stage7/independent_review.json`; targeting `S` on face/eyes/cheeks/oblique/hair/multi-angle, with `0` `B` or `C` grades across all 17 items).
4. Promote only the verified `output/<Name>.vrm`, `output/<Name>.glb`, and `output/textures/*.png` with one publisher and rollback on failure. Commit `state/pipeline_state.json` last by atomic replacement. Readers needing a consistent snapshot must use the committed snapshot rather than observing two live renames. Retain previous canonical outputs if any gate fails.

### Stage 8 (Post-Completion): Scoped Free-Request Revisions
Classify follow-up edits to prevent regressions:
1. `color_pattern`: Edit `config/materials.json`/`bake.cpp` or `bake.cu` → re-bake textures only (`--preserve-scope materials-only` or full geometry/rig preservation).
2. `shape_tweak`: Edit target mesh (`head_mesh.hpp` or `body_mesh.hpp`) → re-run the selected profile (including `clearance.cu` on CUDA), skinning, and affected visual gates.
3. `spring_physics`: Edit `config/springbones.json` → re-export metadata only (`--preserve-scope physics-only`).
4. `expression_edit`: Edit `src/expressions_template.hpp` / `src/main.cpp` → re-run Stage 6 expression sheet + preservation audit (`--preserve-scope non-face`).
5. `stage_rollback`: Branch from `state/snapshots/stage-K/` without overwriting canonical `output/` unless confirmed.
