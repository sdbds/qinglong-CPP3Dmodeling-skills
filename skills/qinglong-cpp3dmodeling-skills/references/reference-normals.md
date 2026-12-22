# Stage 2.5: reference normals

Start after the eight views have been approved, before Stage 3A. This step reads the original illustration and the eight clean `views/{head,body}_{front,left,right,back}.png` files independently. Never feed in the annotated contact sheet: guide lines, skeleton markers and labels can appear as false ridges. Do not regenerate approved views based on a prediction.

## Run in the avatar workspace

Use the synced `tools/` and the active QA environment. Choose one source for the normals:

- **Local inference (default).** The [Microsoft DAViD Base surface normal estimator](https://github.com/microsoft/DAViD/blob/main/model_cards/surface_normal_model.md) runs on CPU. With permission, prepare the optional dependency and [ONNX weights](https://github.com/microsoft/DAViD) once. Reuse an existing ONNX Runtime installation and cached model when available. The script does not download anything or send images out.
- **Existing camera-space maps.** Use `--normals-dir input/camera_normals` instead of a model. Supply `source.png` and eight identically named view PNGs in that separate directory. They must be registered to the corresponding RGB images at the same size, including any selected source crop. This path uses only the existing QA dependencies.

For a fresh local setup (use `curl.exe` on Windows), skip any already prepared item:

```sh
uv pip install onnxruntime
curl -fL --create-dirs -o build/models/normal-model-vitb16_384.onnx https://facesyntheticspubwedata.z6.web.core.windows.net/iccv-2025/models/normal-model-vitb16_384.onnx
```

The download is about 428 MiB. The script checks SHA-256 before loading. Use `--model <path>` to reuse the same weights elsewhere. If neither route is available, ask for the missing dependency or aligned maps; do not fabricate normals from luminance or depth gradients.

```sh
python -B tools/prepare_reference_normals.py --source input/concept.png
# Inspect the pairs, then verify freshness before modeling or resuming:
python -B tools/prepare_reference_normals.py --source input/concept.png --check
```

Use the actual original path. For a design board select one clean panel with `--crop LEFT TOP RIGHT BOTTOM` in oriented pixels (right/bottom exclusive). This never crops the views. Use `--views-dir` for a complete, approved registered set. Repeat the source, crop and view arguments with `--check`, **without** `--model` or `--normals-dir`.

Outputs in `build/qa/stage2_5/`: nine `normals/*.png` files, paired RGB/normal `normal_review.png`, and `normal_report.json` with input and output hashes. A successful run returns 0 and **REVIEW** only. `--check` checks freshness without inference, not accuracy or approval. Exit 2 means stop: fix the inputs or regenerate and inspect the evidence. Never use leftover images after an error. Preserve the reviewed evidence with the Stage 3 snapshot, not in the approved Stage 2 snapshot.

## Read the maps

RGB stores linear camera-space XYZ: `n = RGB / 127.5 - 1`, +X image right, +Y up, +Z toward the viewer. Approximately (128,128,255) faces the camera. Black or transparent means invalid, not a surface. Imported pixels must be near unit length (within 0.1); at least 80% of the detected foreground must have usable directions. Equal colors in different views do **not** imply the same world direction.

1. Check the foreground boundary, orientation and major changes in slope against each RGB partner. Reject cues caused by ink, highlights, accessories or occlusion. A model trained on humans can misread stylized anatomy. Report unreliable areas; do not force the geometry to reproduce them.
2. For Stage 3A, use visible brow, nose, cheek and chin transitions to guide curvature. Keep the approved eye and jaw contours, height calibration and side silhouettes authoritative. Never sculpt bangs into the bare face.
3. For Stage 3B, compare separate profiles for hair mass, folds and which way panels turn. In the standard orthographic rig, camera `(x,y,z)` maps to world `(x,y,z)` in front, `(z,y,-x)` on character left, `(-z,y,x)` on right and `(-x,y,-z)` in back. Do not assume an orthographic camera for the original illustration. Normals alone give neither thickness nor hidden geometry. Never bake these camera-space values into UV normal maps.

## Stage 3 clay comparison

Use the assembled, neutral GLB, not the bare head or a wireframe screenshot. The usual Stage 3 `--mode clay,ortho,strip` run also captures eight linear, unlit camera-space vertex-normal images at the same orthographic cameras, without textures, normal maps or MSAA. No second render session or inference on the clay RGB is needed.

```sh
python -B tools/check_normals.py --source input/concept.png --head-height-m <HH>
```

Use the Stage 2.5 source, crop and views, and the approved head height in meters. The original is checked for freshness but is **not** a ninth orthographic pair. The comparison checks the reference hashes, GLB and render hashes. It projects the reference onto the clay grid using a single uniform scale and translation. Calibrated heads use the traced and projected chin plus camera span; other views use the silhouette bounds and core center. There is no per-part fit, mirroring or angular optimization.

Inspect `build/qa/stage3/normal_comparison/`:

- `normal_comparison.png` and `heatmaps/<view>.png`: aligned reference, rendered normals and angular differences. Teal is reference only, violet clay only, gray the excluded one-pixel rim. Only valid overlapping interiors count. The color scale is not a tolerance.
- `angles/<view>.png`: 16-bit angular errors in hundredths of a degree (0–18000), 65535 for unmeasured pixels. Angles use `atan2(length(cross(a,b)), dot(a,b))` on signed vectors after resampling. Reversed normals are 180°, not 0°.
- `normal_comparison.json`: mean, median, P95, sample count, registration and coverage (compared pixels divided by the union of both valid supports in the clay frame). Trust only views marked REVIEW in the current report. UNAVAILABLE means missing, stale or unusable evidence, not zero error.

**Advisory only.** Large differences can come from image-based estimation, boundary shifts or different visible layers. Check the same area across views and the RGB/semantic masks before proposing a shape change. Never alter an existing Stage 3 verdict or trigger retries on this report alone.
