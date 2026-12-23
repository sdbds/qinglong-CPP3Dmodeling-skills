# Stage 3: fit existing neutral head quad cages (optional — requires opt-in Stage 2.5)

> **Opt-in & head-only (off by default):** Requires reviewed [Stage 2.5](reference-normals.md) head normal maps (`source` + `views/head_{front,left,right,back}.png`). Standard builds skip Stage 2.5 and tune C++ `head_template.hpp` / `hair_template.hpp` parameters directly.

Use when a driver already builds the correct head/hair/headwear layers and roughly matches the approved head views. This is an **opt-in, head-only** shape proposal before manual refinement (`body_*` cages are not fitted). It cannot infer hidden surfaces behind bangs/headwear, add missing hair locks, recover an occluded eye or fix an incorrect camera. Never run it as an automatic response to an angle report. No threshold, retry or approval depends on it.

## References

1. Review [Stage 2.5](reference-normals.md) and verify the source, crop and four head views (`head_{front,left,right,back}.png`). Reuse the four [head registration values](normal-draft.md#registration-and-layers) in `config/normal_draft.json` (`standing_height_m`, `head_height_crown_to_chin_m`, `head_top_px`, `head_chin_px`). The map top and the world height must describe the same physical point. The meshes must be in world millimeters, +Y up, +Z front, with the same origin as the registered images. Do not fit a posed, bound or already displaced mesh.
2. Use the Stage 2 `face_anchors.json` skin/hair samples and eye exclusions, and `traits.json` skin/hair palette. Face segmentation restricts head skin to exposed areas in front and profiles. Missing or suspect skin is not guessed. The back view is not a face observation.
3. For non-skin head materials (such as hats, ribbons, or distinct hair tones) add a `regions.head` field alongside the head registration numbers, for example:

```json
{
  "regions": {
    "head": {"hat": ["#524735", "#39302C"]}
  }
}
```

Use the character's actual RGB swatches, not these example colors. Include competing head materials even if they are fixed. Pick colors from the original or fitting head views only. The tool compares Lab colors, ignores ambiguous pixels and erodes borders. This labels visible material, not individual hair strands. Skip indistinguishable regions, registration errors and monochrome ambiguities rather than painting a model-derived reference. No `layers` polygons are needed.

## Export the base

Sync `scripts/` into `tools/` and use matching `assets/engine/` headers in `src/` (including `normal_fit.hpp` and `third_party/json.hpp`). Use the existing NumPy, Pillow and SciPy QA environment. In **Stage 3A**, run `check_face_priors.py --prepare` and review the reference before making the bare face. After building the neutral head and eyes as usual, bind the actual oriented meshes, not a triangulated GLB:

```cpp
#include "normal_fit.hpp"
// In the driver, after head_template::build(hp) and eye_template::build(ep):
std::vector<avatar::normal_fit::Part> parts{
    avatar::normal_fit::face(head, hp, 0.8),
    {eyes.eyeL}, {eyes.eyeR}, {eyes.browsLashes}
};
avatar::normal_fit::writeCage("build/head_cage.json", parts);
```

Include other nonempty head occluders when present. A mesh alone is fixed but participates in depth. `face()` requests symmetric skin offsets and pins the neck loop, chin band, nose tip neighborhood, lips and orbital area. Add project-specific pins to `parts[0].pins` before writing and before applying. Use measured limits in mm, not the example as a universal scale.

Only **after a current bare-head PASS**, the same pattern works for layered hair or headwear in a separate head job. For example, `{hat, "hat", 1.5, seamIndices, false}` binds a named head/hairwear quad mesh to a `regions.head` swatch, caps movement at 1.5 mm and fixes those extra vertex indices, while `{head.face}` keeps the approved face fixed as an occluder. Names must be unique. Include overlapping head pieces in the same job. Keep separate role meshes when one material would occlude another. Pin scalp roots, attachment points and any closed seams not identified as boundaries.

Keep accepted proposals and their original inputs in immutable snapshots. For a later hair or headwear experiment, write a **different** cage file with the accepted face as a fixed occluder. Add `--cage build/hair_cage.json --job hair` to the fit and check commands. The proposal then lives in `build/normal_fit/head/hair/` without replacing the face job. Reusing the same job replaces its generated files.

## Fit, inspect, then decide

```sh
python -B tools/fit_normal_cage.py --part head --source input/concept.png
python -B tools/fit_normal_cage.py --part head --source input/concept.png --check
```

For a hair/headwear job whose Stage 2.5 source used a crop (replace all four coordinates with the original crop):

```sh
python -B tools/fit_normal_cage.py --part head --cage build/hair_cage.json --job hair --source input/concept.png --crop 32 24 800 792 --holdout right
python -B tools/fit_normal_cage.py --part head --cage build/hair_cage.json --job hair --source input/concept.png --crop 32 24 800 792 --holdout right --check
```

Use identical Stage 2.5 source, crop and view arguments on both commands. Default `--holdout right` excludes `head_right` from the solve. Alternatives: `front`, `left`, `back` or `none`. Report which camera was held out. A view used to build the base or select edits is not an independent test of identity. The original illustration is never a fitting camera.

- Open `build/normal_fit/head/review.png` (or `build/normal_fit/head/<job>/review.png`). Verify the visible regions against the original. The solver requires the projected vertex to belong to the foremost triangle of the right material, discounts grazing or contrary directions and solves bounded offsets along the cage normals. Unobserved vertices, open boundaries and their neighbors, creases and projected contour neighborhoods stay fixed. Symmetric pairs need support on both sides.
- Read `fit_report.json`: check moved vertices, maximum displacement, mean and P95 **per mesh and head view**. `common_px` counts pixels on the same visible mesh and matching reference region before and after, not full coverage. Compare `before_px`, `after_px` and `regions_px`. Even with zero `silhouette_xor_px`, a different piece can become visible inside the silhouette (`owner_changed_px`). Missing observations and zero edits are not agreement.
- The review uses the original triangle split; the GLB export may choose different diagonals. Reject local regressions and keep the original if results are inconclusive.
- Run `--check` immediately before using `patch.json`. On stale inputs or outputs, do not apply it. A failed fit invalidates the previous proposal. No command edits a driver or GLB.

Only to try reviewed changes, regenerate **the same untouched base** in the same build and replace the `writeCage` call with:

```cpp
avatar::normal_fit::apply("build/normal_fit/head/patch.json", parts, {"Face"});
```

Pass the chosen mesh names together in one call. Omitting the selection applies all proposed meshes. A mismatched base, index order, binding, pin, limit or invalid triangle rejects the proposal before changing any positions. UVs, groups, creases and quad indices remain untouched. Keep a separate baseline; never stack patches.

Export both GLBs and re-render with identical cameras. Inspect the actual contours, eye openings, wireframe and layer clearances. Re-run the [bare-face check](face-priors.md) after any face edit and before hair. Run all ordinary Stage 3 gates plus the 4-head-view [advisory comparison](reference-normals.md#stage-3-clay-comparison). A better average can still hide worse anatomy or an unsupported region.
