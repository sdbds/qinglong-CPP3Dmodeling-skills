# Stage 3: head draft from the four head normal maps (optional — requires opt-in Stage 2.5)

> **Opt-in & head-only (off by default):** Requires reviewed [Stage 2.5](reference-normals.md) head normal maps (which are disabled by default to avoid the ~428 MiB ONNX download). Standard builds author C++ quad cages directly starting with Stage 3A (`check_face_priors.py --prepare`).

Make a head reference mesh **before** tuning the character drivers. This is an experimental **head-only** blockout (`head_{front,left,right,back}`), not a new gate. Use the reviewed Stage 2.5 head maps. Keep the approved input images read-only. Never synthesize reference normals from the candidate's renders.

If the character already has a neutral head/hair quad cage, use [direct cage fitting](normal-fit.md) instead of re-creating a dense shell. Reuse the head registration values below, not the traced layer polygons.

## Registration and layers

Author `config/normal_draft.json` from the approved head images and anatomy. The four head views (`views/head_{front,left,right,back}.png`) must share one resolution, vertical registration and scale (`body_*` views are not fitted). Place the character midline on the horizontal image center in front/back, and the same depth origin on the horizontal center in both profiles. Image Y increases down. Use a consistent physical top datum (e.g. top of skull or hat if included in `head_height_crown_to_chin_m`). Example only:

```json
{
  "standing_height_m": 1.68,
  "head_height_crown_to_chin_m": 0.2567,
  "head_top_px": 38,
  "head_chin_px": 392
}
```

Without layers the script estimates one connected outer head shell by rounding horizontal silhouette sections across the four head views. Use that only for a rough first look: a front bang lock, a nose and the back of the head can share a row without sharing a surface.

For overlapping head/hair/headwear parts add a `layers.head` array, which replaces the single outer shell. Give every piece a unique ASCII mesh `name` and two closed contour traces `front` and `left`, each a list of `[x, y]` pixel points in `head_front.png` and `head_left.png`. Trace visible edges; flag guessed hidden bounds for review. An `opening` polygon in the front image removes material from the camera-facing side (e.g. open hood or parted curtain bangs); `cut` is its depth as a fraction of the section radius from its center toward +Z, default 0. Split disjoint pieces into separate layers. Only the largest connected island of each layer is retained. The `Face` profile confines nose/lip protrusions to the midline.

## From images to geometry

Use the existing NumPy, Pillow and SciPy QA environment. Substitute the actual source and any `--crop` and `--views-dir` arguments from Stage 2.5:

```sh
python -B tools/build_normal_draft.py --source input/concept.png [--head-res 160]
```

The script checks Stage 2.5 fingerprints, extracts head quads on the silhouette volume, projects the vertices into the four head cameras and rejects hidden samples with a shared depth buffer. It converts camera normals to world directions and solves for vertex offsets that make edges tangent to the observed surfaces while limiting drift from the seed. No normal texture or painted illumination is used. `--head-res` (default 160, range `32..320`) sets samples per calibrated head height, not final polygon budgets (`body_*` is not generated).

Inspect `build/normal_draft/draft_report.json` and both head OBJ files (`seed.obj` and `sculpt.obj`). Rerunning replaces the generated `seed.obj` and `sculpt.obj`. Keep edits in a separate copy. Convert to GLB with the existing engine in an initialized avatar workspace:

```sh
# Linux / macOS
c++ -std=c++17 -O2 -Isrc tools/export_normal_draft.cpp src/export_glb.cpp -o build/normal_draft/export
build/normal_draft/export
```

```powershell
# Windows Developer PowerShell
cl /nologo /std:c++17 /EHsc /O2 /utf-8 /Isrc tools/export_normal_draft.cpp src/export_glb.cpp /Fe:build/normal_draft/export.exe
& .\build\normal_draft\export.exe
```

OBJ units are meters. The C++ bridge accepts only the position-only quad OBJ subset emitted here. It recalculates normals from geometry. For edits in that same format, `export --refined` converts `refined.obj` independently.

## Review and continue

Run the following for both `seed` and `sculpt`, replacing NAME and the calibrated HH in meters. Use matching framing (`--head-only-portrait` for head close-ups without shoulders).

```sh
node tools/verify_avatar.mjs build/normal_draft/NAME.glb --mode clay,ortho --head-only-portrait --out build/normal_draft/NAME
python -B tools/check_normals.py --source input/concept.png --model build/normal_draft/NAME.glb --renders-dir build/normal_draft/NAME --head-height-m HH
```

Check RGB likeness, silhouette coverage and [per-view head angles](reference-normals.md#stage-3-clay-comparison) together across all four head views. Report changes in coverage. A lower angle against the same maps used for fitting measures fit, not independent likeness. Compare later edits separately. Keep useful surface turns and correct anatomy, occlusions, expression landmarks and layer gaps by hand. The dense draft mesh can have intersections, missing back surfaces and unresolved details. It has no anatomical topology, UV contract, rig or expressions. Do not use it as `stage3_face.glb`, `stage3_assembled.glb` or a release candidate.
