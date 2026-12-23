# Stage 3A: measure the face before adding hair

The source is a neutral, straight-on, approved reference. Use the original design for identity. If the turnaround has already changed the eye slant or jaw, resolve that at Stage 2. Keep the side-profile review for depth; the numerical gate below is front-only.

## Reference trace

Extend `config/face_anchors.json` at `views.head_front`. Merge this example with the existing anchor fields, do not remove eye boxes or profile views. **Example coordinates are not defaults.** Trace the actual image in normalized (x/width, y/height) coordinates, with positive y down.

```json
{
  "views": {
    "head_front": {
      "crown_xy": [0.50,0.08],
      "chin_xy": [0.50,0.46],
      "contours": {
        "viewer_left": {
          "opening": [[0.478,0.344],[0.46,0.324],[0.437,0.321],[0.41,0.334],[0.40,0.355],[0.42,0.379],[0.451,0.383],[0.469,0.368]],
          "lash": [[0.478,0.344],[0.392,0.358]],
          "occluded": false
        },
        "viewer_right": {
          "opening": [[0.522,0.344],[0.54,0.324],[0.563,0.321],[0.59,0.334],[0.60,0.355],[0.58,0.379],[0.549,0.383],[0.531,0.368]],
          "lash": [[0.522,0.344],[0.608,0.358]],
          "occluded": false
        },
        "lower_cheek": [[0.39,0.392],[0.61,0.392]],
        "jaw": [[0.44,0.437],[0.56,0.437]],
        "occluded": false
      }
    }
  }
}
```

- Use viewer left/right (not the character's anatomy). Trace each visible opening separately, around the inner margin of the lids. Use at least five ordered points, preferably 16–32. Do not trace the iris, white highlight, eyebrow or outer edge of a thick lash.
- Mark the start of the upper ink line at the nose and the distal end of the lash wing. The lash line is **not** the lid line. At the lower cheek and jaw draw horizontal segments between actual skin edges, excluding hair, ears and clothing.
- Preserve deliberate asymmetry. If bangs, glasses or a closed eye obscure a required landmark, mark that eye or the face `occluded: true`. For a covered eye, `{"occluded": true}` alone is sufficient: the tool emits `OCCLUDED` instead of turning a visible fragment into a false size or displacement target. The clear eye remains measurable, but the model check stays at REVIEW, not PASS. Request an unobstructed view or corrected trace. Do not mirror a hidden side, trace the model instead, or silently pass it.
- Provide a consistent crown-to-chin span in `config/anatomy.json` as `head_height_crown_to_chin_m`, and the actual head driver datum in millimeters as `head_params_mm.chinY`. Never move the datum to improve scores. The crown is the top of the calibrated head, not an ear or hat.

## Run from the avatar workspace

```powershell
python -B tools/check_face_priors.py --prepare
if ($LASTEXITCODE) { throw "Invalid face priors" }
# Inspect the trace and design the bare face. Export a neutral GLB.
python -B tools/check_face_priors.py --model build/stage3_face.glb
if ($LASTEXITCODE) { throw "Stop before hair" }
```

Defaults: `--reference views/head_front.png`, `--anchors config/face_anchors.json`, `--anatomy config/anatomy.json`, `--out-dir build/qa/stage3/face_priors`. Use the same paths on both runs. The source files are fingerprinted. Re-prepare after approved reference or calibration changes, not to relax a failed fit.

1. Preparation writes `face_targets.json` (millimeters, signed angles, location) and `face_targets.png`. A successful preparation is a **REVIEW**, never a model pass. Confirm the trace against the approved reference.
2. Use those priors for eye center spacing, height, aperture width and the upper/lower contour. Tune `eyeTiltDeg` in the engine's convention (positive lifts the temple, opposite to downward image angles). `eyeCantDeg` controls the orbit, not the 2D lid slope. Use `customLidContour` for residuals, `lashWingPitchDeg` and `lashWingLenMm` for the ink tip, cheek/jaw control curves or symmetric RBF landmarks for widths. Keep the neck seam pinned.
3. Export the actual bare `Face`, `Eye_L`, `Eye_R`, `Brows_Lashes` as distinct named meshes in meters; use +Y up, +Z forward, head midline x=0. No hair, headwear, applied expressions or posed rig. The checker projects neutral triangles at their world transforms with depth testing. The diagnostic panel is a geometry rendering, not a textured screenshot. Corneas, shading overlays, mouth and accessories are not measured.
4. Inspect `face_prior_overlay.png` and `face_priors_report.json`. Check the visible boundaries and endpoints; if the detector selected a brow or if a trace is unreliable, stop and correct the input. The viewer reads the same images. Keep the bare GLB for later verification.

## Comparisons and defaults

A 1024-square plane uses 640 pixels per calibrated head height. The chin and horizontal midline are fixed. Neither eye is independently rotated, resized or warped. Sample upper/lower edges at 10% and 90% of the opening width. The axis joins the two vertical midpoints. All directions run from nose to temple; a downward slope is positive for **both** eyes.

| Measurement | Stage 3A default |
|---|---:|
| Absolute error, upper / lower / axis / lash | 6° / 6° / 4° / 7° |
| Eye width or height relative error | ≤ 10% |
| Center / lash-tip displacement | ≤ 1.5% / 2.5% of calibrated head height |
| Chin-locked opening IoU | ≥ 0.72 |
| Center-translation-only opening IoU | ≥ 0.80 |
| Jaw and lower-cheek width relative error, each | ≤ 8% |

These are project guardrails, not universal anatomy constants. Angles and ratios report model minus reference. The corrective offset instead tells where to move the model (outward, down). The translated IoU diagnoses shape independently of placement and cannot cancel a failed locked comparison. For example +17.8° versus −3.3° is a −21.1° lash error, not an instruction to use +17.8° on every avatar.

Use `face_targets.json`'s `mm_per_px` for a first correction. On a visible eye, convert `correct_out_px` to millimeters for the horizontal center and **subtract** `correct_down_px * mm_per_px / hp.headHeight` from the center height fraction (+Y up). Check the two sides separately. Correct width, height and wing direction in the driver, then re-render. Normal offsets deliberately leave the orbital region alone. If a driver change alters the base, regenerate any normal proposal.

The model check returns 0 only for PASS, 1 for FAIL or unresolved REVIEW and 2 for input errors. Missing evidence must not be read as zero error. Finish the remaining Stage 3 and 4 QA independently.
