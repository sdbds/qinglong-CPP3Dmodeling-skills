# Stage 3: sculpt from the eight normal maps

Make a reference mesh **before** tuning the character drivers. This is an experimental blockout, not a new gate. Use the reviewed Stage 2.5 maps. Keep the eight input images read-only. Never synthesize reference normals from the candidate's renders.

## Registration and layers

Author `config/normal_draft.json` from the approved images and anatomy. The four head views must share one resolution, vertical registration and scale, and likewise the four body views. Place the character midline on the horizontal image center in front/back, and the same depth origin on the horizontal center in both profiles. Image Y increases down. Use the same physical top datum in both sets (e.g. top of hat if included in both heights). Example only:

```json
{
  "standing_height_m": 1.68,
  "head_height_crown_to_chin_m": 0.2567,
  "head_top_px": 38,
  "head_chin_px": 392,
  "body_top_px": 35,
  "body_sole_px": 829
}
```

Without layers the script estimates one connected outer shell per set. It rounds horizontal silhouette sections, keeping separate legs and limiting the thickness of outstretched arms. Use that only for a rough first look. A front lock, a nose and the back of the head can share a row without sharing a surface.

For overlapping parts add `layers.head` and/or `layers.body` arrays. Each replaces that group's entire shell. Give every piece a unique ASCII mesh `name` and two closed contour traces `front` and `left`, each a list of [x,y] pixel points in the corresponding registered image. These describe the same part in front and character-left projection. Trace visible edges; flag guessed hidden bounds for review. Use the optional `axis: "x"` for horizontal sleeves. An `opening` polygon in the front image removes material from the camera-facing side (e.g. the opening of a jacket); `cut` is its depth as a fraction of the section radius from its center toward +Z, default 0. Split disjoint pieces into separate layers. Only the largest connected island of each layer is retained. The `Face` profile confines nose/lip protrusions to the midline.

## From images to geometry

Use the existing NumPy, Pillow and SciPy QA environment. Substitute the actual source and any `--crop` and `--views-dir` arguments from Stage 2.5:

```sh
python -B tools/build_normal_draft.py --source input/concept.png
```

The script checks Stage 2.5 fingerprints, extracts quads on the silhouette volume, projects the vertices into the four cameras for each group and rejects hidden samples with a shared depth buffer. It converts camera normals to world directions and solves for vertex offsets that make edges tangent to the observed surfaces while limiting drift from the seed. No normal texture or painted illumination is used. `--head-res` (default 160) and `--body-res` (384) set samples per calibrated height, not final polygon budgets.

Inspect `build/normal_draft/draft_report.json` and both OBJ files. Rerunning replaces the generated `seed.obj` and `sculpt.obj`. Keep edits in a separate copy. Convert to GLB with the existing engine in an initialized avatar workspace:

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

Run the following for both `seed` and `sculpt`, replacing NAME and the calibrated HH in meters. Use matching framing. For a close-up without shoulders use `--head-only-portrait`.

```sh
node tools/verify_avatar.mjs build/normal_draft/NAME.glb --mode clay,ortho --head-only-portrait --out build/normal_draft/NAME
python -B tools/check_normals.py --source input/concept.png --model build/normal_draft/NAME.glb --renders-dir build/normal_draft/NAME --head-height-m HH
```

Check RGB likeness, silhouette coverage and [per-view angles](reference-normals.md#stage-3-clay-comparison) together. Report changes in coverage. A lower angle against the same maps used for fitting measures fit, not independent likeness. Compare later edits separately. Keep useful surface turns and correct anatomy, occlusions, expression landmarks and layer gaps by hand. The dense mesh can have intersections, missing back surfaces and unresolved details. It has no anatomical topology, UV contract, rig or expressions. Do not use it as `stage3_face.glb`, `stage3_assembled.glb` or a release candidate.
