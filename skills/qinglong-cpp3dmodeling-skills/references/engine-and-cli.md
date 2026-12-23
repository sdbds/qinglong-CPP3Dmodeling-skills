# Engine APIs (`assets/engine/`) & Script CLI Reference (`scripts/`)

Exact API and CLI contract for all bundled C++17 CPU/CUDA engine modules and Python/Node.js verification scripts.

---

## 1. Bundled C++17 / CUDA Engine Kit (`assets/engine/`)

Copy all files (plus `third_party/{json.hpp,mikktspace.h,mikktspace.c}`) into `<avatar_workspace>/src/`. Every header includes both `#pragma once` and traditional `#ifndef` guards (safe across Windows directory junctions).

| File | Namespace / Entry Points | Key Capabilities & Guarantees |
| :--- | :--- | :--- |
| `engine_version.hpp` | `avatar::` (`kEngineVersionMajor/Minor/Patch`, `kEngineVersionString`, `engineVersionString`) | Canonical engine version lock (`1.0.0-v1`, paired with skill-root `engine_manifest.json` SHA-256 inventory) preventing silent mid-build template drift. |
| `eye_common.hpp` | `avatar::eye_common::` (`EyeApertureShape`, `LashStyle`, `LidContourControl`, `CustomLashTuft`) | Single canonical definition of eye aperture shapes, lash styles, and freeform lid/lash controls shared via `using` declarations into both `head_template.hpp` and `eye_template.hpp` (zero cross-namespace duplication). |
| `skeleton_template.hpp` | `avatar::skeleton_template::` (`kDefaultHumanoid54`, `JointNode`, `SpringCollider`, `SpringColliderGroup`, `SpringChainSpec`, `SkeletonPack`, `makeDefaultSkeleton`, `addDefaultBodyColliders`, `snapEyesFromHeadPack`, `loadFromAnatomyJson`, `applySpringBonesJson`) | Built-in 54-bone VRM 1.0 Humanoid + SpringBone builder that **auto-parses `config/anatomy.json` and `config/springbones.json`** via `third_party/json.hpp`, supports standard sphere/capsule plus extended `plane` colliders, builds valid tail-dummy spring chains, and enforces all VRM 1.0 uniform-scale / ancestor-chain invariants via `SkeletonPack::validateVrm1Invariants()`. |
| `skinning.hpp` + `skinning.cu` | `avatar::skinning::` (`VertexSkin`, `MeshSkin`, `normalizeVertexSkin`, `skinRigid`, `skinFace`, `skinBodyAnatomical`, `transferWeightsFromSurface`, `skinHairWithSpringChains`, `matchNeckSeamWeights`, `releaseThreadLocalSkinBuffersCUDA`) | Built-in 54-bone anatomical body skinning (with arm/torso, L/R leg, and 5-finger phalanx isolation), smooth Face/Neck skinning, neck-seam weight matching, hair SpringBone chain weighting, rigid hardware binding, and GPU-accelerated (`-DAVATAR_USE_SKINNING_CUDA` via `skinning.cu`, with exact CPU fallback) k-NN surface weight transfer from `Body` onto layered garments (`releaseThreadLocalSkinBuffersCUDA()` explicitly releases thread-local CUDA scratch buffers/streams prior to thread teardown or `cudaDeviceReset()`, with a no-op inline stub in CPU-only builds). Guarantees normalized `WEIGHTS_0` (`1.0 ± 1e-6`) and valid `JOINTS_0`. |
| `expressions_template.hpp` | `avatar::expressions_template::` (`kRequired26EaMorphs`, `MorphTarget`, `VrmExpressionDef`, `ExpressionPack`, `FaceExpressionParams`, `fromHeadParams`, `buildDefaultExpressions`) | Built-in 26 `EA_*` facial morph target generator on `Face` (11 eye + 10 mouth + 5 brow; omits `NORMAL` deltas to preserve stylized rest normals, with optional synchronized active-only pruned morphs: `Brows_Lashes <= 16` [eye + brow only], standalone `Brows <= 5`, and `MouthInner <= 10`) with spherical cornea-safe blink clearance arc projection (`maxCorneaRadiusMm + 0.55 mm`), emitting all 32 required (+ 4 optional `look*` -> 18 VRM 1.0 presets + 18 custom) VRM 1.0 expression bindings with mandatory `override* = "block"` rules and `lookAt.type = "bone"`. |
| `export_vrm.hpp` + `export_vrm.cpp` | `avatar::vrm_export::` (`TextureAsset`, `MaterialSpec`, `VrmMeta`, `MeshPart`, `VrmScene`, `loadMaterialsJson`, `loadVrmMetaJson`, `writeVRM`, `writePbrGLB`, `writeVrmAndGlb`) | Native glTF 2.0 + VRM 1.0 binary serializer (compile with `third_party/mikktspace.c`): **auto-parses `config/materials.json` and `config/vrm_meta.json`**, computes MikkTSpace `TANGENT` orthonormal to exported normals, embeds PNG textures, `JOINTS_0`/`WEIGHTS_0`, 26 `EA_*` morphs (`extras.targetNames`, with 3-tier `ZeroOnly` [bufferView-less zero-byte] + glTF 2.0 `Sparse` [`5123`/`5125`] + `Dense` accessor encoding and zero-delta `morphTargetBinds` filtering), `KHR_materials_emissive_strength` auto-emission when `emissiveFactor > 1.0`, `VRMC_vrm` 1.0, `VRMC_materials_mtoon` 1.0, `VRMC_springBone` 1.0 + `VRMC_springBone_extended_collider`, and stages synchronized `.vrm` + PBR `.glb` mirrors before replacing either output. |
| `subdiv.hpp` | `avatar::` (`V`, `Mesh`, `Parts`, `Quad`, `Loop`, `Grid`, `at`, `extend`, `cord`, `ellipsoid`, `quadEllipsoid`, `writeGLB`) | Welded quad cage (`Mesh::strip()`, `Mesh::bridge()`) + Catmull-Clark `subdivide(levels, budget)` (safe `levels <= 0`, smooth `val == 2` rule, NaN-safe UVs, full DeRose–Kass–Truong 1998 semi-sharp `setCrease(a, b, sharpness)` supporting interior + boundary+crease corner rules, fractional sharpness, and `O(E + C)` monotonic crease sweep with zero overhead when unused) + crease-preserving `append()` & `splitLongBands()` (zero-T-junction isotropic band refinement) + `thinBands()` + `gridCap()` (pole-free Coons-patch all-quad cap, max valence `<= 4`) + `quadEllipsoid()` (cube-sphere all-quad ellipsoid) + `orient(requireClosed)` (only volume-flips closed shells `boundaryEdges == 0`; open flared garments stay outward!) + winding-matched `cap()` + safe negative wrapping `at()`. |
| `cpu_bvh.hpp` | `avatar::cpu_bvh::` (`Tri`, `Ray`, `Hit`, `Branch`, `LinearNode`, `CpuBvh`, `CpuBvh::{build, refit, linearNodes, traceClosest, traceAny, fromMesh}`) | Clean-room C++17 2-wide 12-bucket SAH BVH with 64-byte aligned `Branch` nodes, conservatively padded float32 child AABBs (zero false misses vs double64 triangles), SSE2/ARM NEON dual-slab pruning, exact double-precision Möller–Trumbore `traceClosest()` (deterministic `triIndex` tie-breaking) & early-out `traceAny()`, bottom-up O(N) `refit()`, stackless `linearNodes()` export (`missIndex`), and direct `fromMesh()` quad/triangle ingestion. |
| `topology_kit.hpp` | `avatar::topology_kit::` (`buildShoulderSpiralBranch`, `buildPelvisBriefsBranch`, `BustArchetype`, `BustParams`, `makeBustPreset`, `carveSymmetricChestHoles`, `insetChestLoops`, `addJointFlexRings`, `evalSagittalSpineOffsetMm` / `evalSagittalSpineProfile`, `makeIsotropicCloth` / `resampleGridIsotropic`, `encodeOctahedralNormal`) | Production body, joint, and cloth topology builders on `subdiv.hpp` passing `check_topology.py` gates T1–T6: oblique shoulder/pelvis redirect loops; **commercial circular-teardrop bust engine** calibrated to high-poly bare bodies (Eve `w_body_001` & Char01 `o_upper_type04`) with 6 presets (`FlatChest`, `Petite`, `AnimeStandard`, `Curvy`, `FullBust`, `AthleticMalePec`), `carveSymmetricChestHoles()` guaranteed sternum bridge (`sternumGapCols >= 1`), regularized 2D quadric ribcage fit, fold-free Möbius-warped circular concentric rings (`sin(phi)` equal-arc spacing, silky C¹ upper slope, lush hemispherical lower teardrop, equatorial fullness swell, automatic `X = 0` sternum clearance, dome-projected pole-free `gridCap()` max valence `<= 5`, non-degenerate radial UVs, plus backward-compatible 6-arg overload); outer-dense/inner-tapered 5-loop bending joints; style-scalable sagittal S-curve; MagicaCloth 2 / XPBD isotropic cloth splitting; and octahedral smooth outline normal encoding (`TEXCOORD_2`). |
| `head_template.hpp` | `avatar::head_template::` (`HeadArchetype`, `NoseStyle`, `EyeApertureShape`, `EyeLashPreset`, `LidContourControl`, `CustomLashTuft`, `HeadParams`, `HeadPack`, `RbfLandmarkPair`, `makeHeadPreset`, `applyEyeLashPreset`, `build`, `computeStylizedFaceNormals`, `applySymmetricRbfResidual`, `addCrownWhorlLock`, `buildSoftBeret`) | Parametric 3D head on `subdiv.hpp` passing `check_topology.py` T1–T3 with 0 failures: 4 calibrated archetype presets via `makeHeadPreset(HeadArchetype)` (`AnimeStandard`, `AnimeMoeChibi`, `AnimeSharpMale`, `SemiRealistic`) + **8 one-call commercial eye/lash presets via `applyEyeLashPreset(hp, EyeLashPreset)`** (`ClassicAnime`, `BoldMoeDoll`, `SleekCatEye`, `IdolGraphic`, `DramaticDoubleWing`, `DreamyFeathered`, `CoolHalfLidded`, `RealisticCurled`, all 100% editable afterward with zero preset lock-in!); soft moe/chibi cheek/jaw & side-profile controls (`chinBowlRoundness`, `jawLiftFrac`, `lowerCheekPuffMm`, `cheekTaperStartFrac`, `foreheadBulgeMm`, `glabellaDipMm`, `chinRecessionMm`, `muzzleFullnessMm`, `profileLipReliefScale`, `NoseStyle::MoeButton`/`DaintyAnime`/`DefinedBridge`, `mouthSmileMm`); **unlocked 5-shape eye aperture (`EyeApertureShape`: `ClassicAlmond`, `RoundMoe`, `SharpAlmond`, `SoftFlatTop`, `IdolOval`)** with uniform controls across all 5 shapes (`eyeUpperPeakShiftU`, `eyeLowerPeakShiftU`, `eyeUpperArchFullness`, `eyeUpperOuterSlope`, `eyeUpperFlatness`, `eyeLowerFlatness`, `eyeInnerCornerSharpness`, `eyeOuterCornerSharpness`, `eyeInnerCanthusDropMm`, `eyeOuterCanthusDropMm`) **+ freeform `customLidContour` (`vector<LidContourControl>`)** Gaussian contour overrides for arbitrary concept-art eye shapes with exact `0.00e+00 mm` 3D parity against `eye_template::detail::evalCantLidRim()`, `irisOffsetXMm`, and `outerCanthusWrapDeg`; `useLensEyeball` truncated-posterior lens mode; mirrored `gridCap()` orbital vault (`0.000000 mm` bilateral symmetry across all `eyeSpanCols`), pole-free 8×10 `gridCap()` cranial dome, isotropic 6-ring neck transition, `buildEars`, `openNeckBottom`, full unlocked 8-style lash/accent-band/center-V-cluster/freeform-tuft pass-through fields (`lashStyle` `0..7`, `lashUpperAccentBand`, `lashFeatherTriangular`, `lashCurlOutMm`, `lowerLashTriangular`, `lowerCenterCluster`, `customLashTufts`, `lashWing*`, `lashFeather*`, `lowerEyeliner*`, `lowerLash*`, `doubleLid*`), exact `< 1e-6 mm` `±X` symmetry, post-subdivision `neckBottomLoop`, `>= 0.95 mm` eyelid clearance, prolate `computeStylizedFaceNormals()`, and neck-pinned 3D biharmonic RBF fitter `applySymmetricRbfResidual()`. |
| `eye_template.hpp` | `avatar::eye_template::` (`EyeParams`, `EyePack`, `LashStyle`, `EyeApertureShape`, `LidContourControl`, `CustomLashTuft`, `IrisBakeParams`, `IrisMapSet`, `CatchlightSpec`, `ImageRGBA8`, `PupilShape`, `SurfaceProjectFn`, `fromHeadParams`, `makeSurfaceProjector`, `makeOrbitalSurfaceProjector`, `build`, `detachRearCapUVSeam`, `bakeIrisMaps`) | Commercial multi-layer anime & semi-realistic eye geometry & Stage 4 optical map synthesizer on `subdiv.hpp` working natively in standard VRM 1.0 / glTF 2.0 with **zero custom shaders**: pole-free concave-dish eyeballs (`Eye_L`/`Eye_R`, `qMaxDeg <= 5`, `0.0%` slivers, oval anime iris aspect + concave bowl + pupil pit, supporting both full spherical AND `useLensEyeball = true` truncated spherical-cap lens eyeballs, plus `splitRearUvSeam`/`detachRearCapUVSeam()`); **unlocked 5-shape eye aperture (`ClassicAlmond`, `RoundMoe`, `SharpAlmond`, `SoftFlatTop`, `IdolOval`) + `eyeUpperFlatness` + freeform `customLidContour`** matching `head_template.hpp` to `0.00e+00 mm`; convex wet cornea domes (`Cornea_L`/`Cornea_R`, auto-expanded for `irisOffsetXMm`); optional stationary `Eye_Shadow` (uniform-U sliver-free `20×6` crescent at `eyeShadowClearMm = 0.18 mm` guaranteeing `>= +0.12 mm` gaze clearance across `±30° yaw / ±20° pitch`, bind to `head`, keep texture opacity `<= 0.45`); **`makeOrbitalSurfaceProjector(face, leftEyeCenter, rightEyeCenter)`** (48×48 grid 2D-DDA orbital radial + displacement-smoothed `fitRibbonToSurface()` + monotone outward `3×3` back-face & 4-corner cornea clearance + auto-verified positive signed-volume closed ribbons); **fully unlocked 8-style 3D sculpted lashes (`LashStyle`: `ClassicWinged`, `BoldMoeCrescent`, `DelicateNatural`, `SleekCatEye`, `IdolGraphicArch`, `DramaticDoubleWing`, `FeatheredLayered`, `CurledRealisticFringe`) + zero-lock-in freeform compositor** — parameterized wing pitch/curve/wrap, `lashBladeWedgeProfile = true` sculpted knife-edge cross-section, stepped 2nd upper highlight/accent lash band (`lashUpperAccentBand`), 3D forward-and-upward curled fanned lash fringe (`lashCurlOutMm`), wide-root triangular graphic spikes (`lashFeatherTriangular` / `lowerLashTriangular`), iconic center-bottom V-spike cluster (`lowerCenterCluster`), outer-corner-closing `buildLowerEyeliner`, customizable `buildDoubleLid` / `buildBrows` / `separateBrowsMesh`, **AND `customLashTufts` (`vector<CustomLashTuft>`)** for arbitrary artist-placed spikes, swallowtail twin-wings, or doll tufts at any angle; duck-typed C++17 `if constexpr` `fromHeadParams()`; plus `bakeIrisMaps()`. |
| `hair_field.hpp` + `hair_field.cu` | `avatar::hair_cuda::` (`GpuCsrGraph`, `HairAtlasGpuParams`, `solveTensorDiffusionGPU`, `solveOrientationDiffusionGPU`, `transferNormalsAndSpatialAoGPU`, `bakeHairAtlasV2GPU`) | Pure CUDA acceleration backend for Hair Engine v2 (compile with `nvcc -std=c++17 -O2 -I src -Xcompiler "/W4 /wd4211 /WX /utf-8" -c src/hair_field.cu` and define `/DAVATAR_USE_HAIR_CUDA` in C++): warm-started FP64 Stage I 6-channel Symmetric Direction Tensor & Stage III 3-channel Volumetric Orientation Diffusion Jacobi-PCG (single-block cooperative kernel for `nNodes <= 2048`), shared-memory tiled L1 Macro Proxy Gaussian Spatial Normal Transfer + 3D Inter-Layer/Face/Scalp Proximity AO (`transferNormalsAndSpatialAoGPU(..., headCenter3)` matching CPU spherical fallback), and single-pass analytical-derivative 1024×1024 8-slot Multi-Variant Domain-Warped FBM Painterly Hair Atlas kernel (Slots `5..6` multi-wisp Alpha-feathered Hair Cards with `outlineMask = 0`). |
| `hair_template.hpp` | `avatar::hair_template::` (`HairArchetype`, `CardProfile`, `HairZone`, `HairSegment`, `HairSegmentBit`, `HairFourPartMeshes`, `HairControlPoint`, `GuideCurve`, `PartingBarrier`, `TieZone`, `SpringChainSpec`, `MacroSurfaceProxy`, `HairFlowField`, `HairSpec`, `HairPack`, `ScalpAnchor`, `StrandBuildSpec`, `MacroCanopySpec`, `ShingledFluffSpec`, `ClumpTierSpec`, `AiryBangsSpec`, `CheekLocksSpec`, `CatEarSpec`, `CrownArchSpec`, `FlyawayCardSpec`, `TailSpec`, `AhogeSpec`, `BraidSpec`, `HairBunSpec`, `HairCurveBasis`, `HairCoordMode`, `HairPlanStrandIR`, `HairPlanIR`, `FinalizeOptions`, `HairBakeSpec`, `HairMapSet`, `atlasSlotUvBounds`, `segmentOfHairZone`, `segmentBitOfHairZone`, `hairSegmentName`, `combineClearanceFns`, `makeSurfaceClearanceFn`, `evalScalpAnchor`, `makeScalpParting`, `buildHairBaseAndField`, `addSculptedStrand`, `addFlowMacroCanopy`, `addShingledFluffLayers`, `addCoupledClumpTier`, `addAiryBangs`, `addCheekFramingLocks`, `addCatEarPeaks`, `addCrownPartingArches`, `addAlphaFlyawayCards`, `addFlowTailBundle`, `addAhoge`, `addBraidStrand`, `addHairBun`, `relaxHairSurfaceClearance`, `finalizeHairPack`, `buildHairPreset`, `buildHairFromPlanIR`, `parseHairPlanIRJson`, `loadHairPlanIRFile`, `buildHairFromJsonFile`, `filterMeshByHairSegments`, `filterHairPackBySegments`, `splitHairPackToFourParts`, `bakeHairMapsV2`) | **Hair Engine v2 (C++17 + CUDA, ~10k–30k tris, passes `clearance.cu` with 0 hits & 0 gaps and `audit_avatar.py` with 0 warnings across all 7 presets + declarative Hair IR!)**: grounded in Hao et al. 2026 (`arXiv:2608.13679` Quad-Strip Parting Barrier k-NN edge pruning + 3-stage Sparse PCG volumetric orientation field + RK4 tracing), HairCS (`arXiv:2609.16465` incremental Rodrigues parallel-transport + proximal root smoothing + Appendix C helix operator), CHARM (`arXiv:2509.21114`) & HairDeck (`arXiv:2610.40599` high-DOF control-point ribbons + explicit root normal + grouped VRM SpringBone chains), and Mesh2Hair (singularity-free right-handed Bishop frame + 5-pass Laplacian proxy normal transfer + 3D cavity AO). Builds tightly coupled 4-tier real-time hair: **L0 `Hair_Base`** watertight double-walled chord-cleared scalp canopy (~1,712 tris, `qMaxDeg <= 4`, `nm = 0`), **L1 `addFlowMacroCanopy()`** RK4 flow-advected C²-smooth occiput-drape silhouette cloud (crown `rootElev` up to `0.45*pi`) + `MacroSurfaceProxy` + **watertight staggered V-notch split-hem multi-lobe cutouts** (`hemNotchDepthMm` up to `0.72 * dropMm`, `hemSplitStartT` clamped `[0.28..0.84]` — activates when `hemNotchDepthMm > 0 && scallopCount >= 3`, `hemTipWidthFrac` clamped `[0.08..0.48]`, `hemWaveCurlXMm`, `hemWaveCurlZMm`, **`hemTipCurlUpMm`** buoyant upward+outward anime feather-hook curl with plush mid-lobe fullness — 1-column capped notch gaps yielding 100% closed 2-manifold `nm = 0, bd = 0, maxV <= 5` single component with air-gapped tapered S-wave tips instead of a solid bell hem, plus optional `isInnerLayer = true` phase-offset nested `Hair_Inner` on Slot 7), **L1 Multi-Tier `addShingledFluffLayers()` (`ShingledFluffSpec`)** stacking 2–4 vertically staggered, phase-offset, outward-shingled watertight split-hem cloud-fluff tiers (with lower-tier-only T-pose `armTuckRearMm` and deep-notched `addInnerFluff` in `Hair_Inner` / Slot 7 — eliminating both smooth balloon/bib silhouettes AND 60+ micro-strip pileups!), **L2 `addCoupledClumpTier()` / `addAiryBangs()` / `addCheekFramingLocks()`** (non-overlapping 4-segment azimuth partition: Front `±54°`, Side `rootAzDeg = 62°` with `cheekClearRearZMm = 12.0`, `cheekFlareOutMm = 5.5`, `tipForwardZMm = 4.0`, Back `80°–280°` + `rootYFrac = 0.92–0.95`) / **`addCrownPartingArches()` (`CrownArchSpec`)** (voluminous watertight M-parting / heart-arch twin crown arches with dome-compensated loft sweeping from a crisp front center V-cleft over the entire forehead & temple corners and feathering flush into `Hair_Back` + curved contrasting inner-arch crescent lining in `Hair_Top_Inner` / Slot 7 / `GroupCrownInner`, `nm = 0, bd = 0, maxV <= 4`, zero slivers — name standalone `CrownArch` exports `Hair_Crown_Arch`; replacing tiny isolated `addCatEarPeaks()` flaps when the full upper-head silhouette splits from a center scalp parting!) / `addCatEarPeaks()` / `addFlowTailBundle()` / `addAhoge()` / **`addBraidStrand()` (`BraidSpec`)** (true 3-strand interwoven figure-8 Lissajous braid + tie cuff in `pack.tieCuff` + feathered tassel + `SpringChainSpec`, optional `mirrorSymmetric`) / **`addHairBun()` (`HairBunSpec`)** (pole-free `gridCap` helically fluted odango/chignon core + wrapped sculpted outer hair coils + optional base tie ring, `nm = 0, bd = 0, maxV <= 5`), with bilateral `MacroSurfaceProxy` binding (ZERO mid-back diving AND ZERO spider-leg divergence), forked/split sub-tips (`forkCount = 1..3`), varied Atlas Slots `0..4`, separate **`HairPack::tieCuff` (`"TieCuff"`)** accessory mesh for tied ponytails/twintails/braids/buns (`separateCuffMesh = true`; bind to `Tex_Costume_*`, not `Tex_Hair`), and **L3 `Hair_Cards`** (`CardProfile::AlphaCard`, 3-vert curved single-sheet open quad cards mapped to Slots `5..6`, `doubleSided: true`, `alphaMode: "MASK"`, `outlineMask = 0`, `nm = 0`), plus 7 out-of-the-box presets via `buildHairPreset()` including **`HairArchetype::HeartArchFluffyMane`**. Includes **`evalScalpAnchor(p, azDeg, elevFrac, extraLoftMm)`** (normalized scalp UV root anchoring resilient to head resizes) AND **Declarative Hair IR (`HairPlanIR`, `config/hair_plan.json`, `buildHairFromJsonFile()` / `buildHairFromPlanIR()`)** supporting `UsdGeomBasisCurves` bases (`CatmullRom`/`CubicBezier`/`BSpline`/`Linear`), `"scalp_offset_mm"`/`"head_relative_mm"`/`"world_mm"`, per-point `widths_mm`/`thicks_mm`/`rolls_deg`, and `mirror: true` powered by bundled `third_party/json.hpp` (`parseHairPlanIRJson()` / `buildHairFromJsonFile()` require `third_party/json.hpp` on `-I` so `AVATAR_HAIR_HAS_JSON` is enabled; `parseHairPlanIRJson()` also parses optional `"canopies"`, `"clump_tiers"`, `buns[*].name`, full `shingled_fluff` [`root_y_frac`, `inner_inset_mm`, `record_chains`], and `flyaway_cards` keys cleanly with type guards). Includes native **4-Segment Hair Partition & Toggle Export** (`HairSpec::enabledSegments` filters built-in tier builders + `HairPlanIR` strands, not low-level `addSculptedStrand()`; `filterHairPackBySegments(pack, segMask)`; `splitHairPackToFourParts(pack)` -> `HairFourPartMeshes` emitting `Hair_Front[_Inner|_Cards]`, `Hair_Side[_Inner|_Cards]`, `Hair_Back[_Inner|_Cards]`, `Hair_Top[_Inner|_Cards]`, `TieCuff` — optional `Hair_Front_Inner` / `Hair_Side_Inner` / `Hair_Top_Cards` emitted in `appendTo()` only when non-empty — while preserving optional transferred normals, 3D AO, and `springChains`) — intended for per-segment Stage 3B debug comparison against concept art; merge back to L0–L3 (`Hair_Base`/`Hair_Dynamic`/`Hair_Inner`/`Hair_Cards`) for Stage 4–7 VRM export to preserve draw-call budget. `finalizeHairPack()` executes Bærentzen–Aanæs clearance (re-projecting `springChains` & `tieCuff`) + GPU/CPU Spatial Normal Transfer (`dynamicNormals`/`innerNormals`/`cardsNormals`) + real 3D Spatial AO (`dynamicAo`/`innerAo`/`cardsAo`); `bakeHairMapsV2()` synthesizes the `size×size` (default `1024×1024`; optionally downsample `ormMap`/`outlineMask` to `512²` for minimal VRAM) 8-slot painterly FBM atlas + 256×256 dual-band Kajiya-Kay Angel-Ring Matcap (bit-compatible GPU & CPU paths). |
| `hand_template.hpp` | `avatar::hand_template::` (`HandParams`, `HandPack`, `FingerJoints`, `HandFaceGroup`, `build`, `attachToBody`) | Commercial parametric 5-finger anime hand on `subdiv.hpp` (`~4,400 tris/hand` at level 1, `qMaxDeg <= 6`, `sliver ~0.1%`, `0` non-manifold edges, `0.000 mm` exact L/R mirror symmetry): exact 16-vert open wrist loop (`32` post-subdiv) welding seamlessly to forearms via `attachToBody(body, forearmEndLoop, hp)` before unified `body.subdivide(1)`; all-quad `28 → 16` (`3→1`) metacarpal flow; transverse dorsal arch, palmar hollow, thenar/hypothenar pads; true 3D opposed thumb (`thumbAbductionDeg`, `thumbPalmarDropDeg`, `thumbOppositionRollDeg` ~48° pronation + smooth U-shaped purlicue web — zero flat 90°-hook cutout); 3-ring flex knuckles; sculpted cuticle recess + convex almond nail plates tagged `GroupNail`; pole-free `gridCap()` fingertips; non-overlapping partitioned planar finger UV bands on the welded quad cage (zero cross-finger overlap or thumb streak; Stage 4 baking uses `uv_harmonic.hpp`); arbitrary A-pose frame support (`axisOutward`/`axisDorsal`/`axisRadial`); returns all 16 exact VRM 1.0 hand/finger joint positions per hand. |
| `uv_harmonic.hpp` | `avatar::uv_engine::` (`Topology`, `OpenDisk`, `GeodesicPaths`, `openToDisk`, `unwrapHarmonic`, `packBinary`, `applyBoxes`) | Disconnected-component splitting & orientation enforcement, scale-invariant edge weights, CCW square boundary + strictly positive `det2 > 0` (zero mirrored charts), Jacobi-preconditioned Conjugate Gradient (PCG) solver with Tutte fallback, safe `packBinary(..., gutter=12)`, and `applyBoxes(charts, sheetW, sheetH, gutter=12, normalizeToUnit=true)` outputting `[0, 1]` glTF UVs by default. |
| `clearance.cu` | `avatar::inspect(const Parts&, const string& path)` | CUDA GPU uniform 3D spatial grid + block-reduced exact triangle-triangle distance/intersection scanner (`< 6 mm` CSV + `.hits`), 32-bit triangle indices, non-finite/degenerate guards, RAII CUDA buffers, **GPU generalized winding-number interior penetration check** against `Body`/`Face`, **shared `Face`↔`Body` open-neck seam exemption**, **GPU `partClass` classification (`CatEarPeaks`/`Hair_CatEar` classified as hair `partClass = 2`, matching `mesh_roles.py` & `verify_avatar.mjs`) and exemptions for valid `Hair_*` layering/rooting & `Hair_*` around `AnimalEar_*`/`Horn_*`** (while strictly checking `Hair_*` vs `Face`/`Body`/`Eyes` [0-intersection]/garments/hairpins!), and **layer-aware minimum gap thresholds** (`0.8 mm` L5 hardware/trims, `1.0 mm` L1 base, `1.5 mm` Hair vs skin, `2.0 mm` L2–L4 garments). |
| `export_glb.cpp` | `avatar::writeGLB(const string& file, const Parts& parts)` | Stage 3 clay GLB exporter (non-mutating `const Parts&`, orients local copy so caller vertex/loop handles stay intact). Uses `m.orient(false)` so `openNeckBottom = true` `Face` exports cleanly while still rejecting non-manifold (`valence > 2`) / disconnected anatomy; auto-exports `TEXCOORD_0` for ANY mesh with populated UVs; `UNSIGNED_SHORT` indices for `< 65535` verts; 17-digit IEEE-754 exact `min`/`max` bounds (`gltf-validator` compliant), 4-byte BIN `\0` padding, `std::locale::classic()`, UTF-8 Windows paths, JSON string escaping, safe empty-mesh skipping. |
| `png_io.hpp` | `avatar::` & `avatar::png_io::` (`ImageRGBA`, `loadPngRGBA`, `savePngRGBA`) | POSIX libpng 1.6 or Windows WIC RGBA8 PNG loader/saver (`withAlpha` for 32bpp RGBA `MASK` tips vs 24bpp RGB). POSIX saves via a temporary file and atomic rename. On Windows: per-call balanced RAII `ComScope`, pixel-format negotiation verification, `size_t` overflow guards, batched 64-row WIC writes, strict UTF-8 & `\\?\` extended-length path conversion, atomic `.tmp + MoveFileExW` save. |
| `texture_bake.hpp` | `avatar::tex_bake::` (`OrthoViewImage`, `OrthoViewImage::{load, sampleBilinear, sampleBilinearLinear}`, `SampleRejectFn`, `OrthoProjectionRig`, `OrthoProjectionRig::{setWorldBounds, loadViewsDir, sampleProjectedRgb, rejectSample, useImageCenterCx, delightStrength}`, `AtlasCanvas`, `AtlasCanvas::{isValid, init, writePixel, blendDetail}`, `GarmentBakeStyle`, `SurfaceUvLookup`, `worldToNearestUv`, `worldToAllNearbyUvs`, `rasterizeMeshProjected`, `stampCrossStitchLine`, `stampSeamPiping`, `stampButton`, `stampCrossEmblem`, `stampLaceScallop`, `stampMottledPattern`, `dilateAtlasSeams`, `exportCanvasPngs`) | Pure C++17 Stage 4 garment & prop texture authoring toolkit eliminating guessed solid-hex/plastic cloth maps: loads `views/body_{front,back,left,right}.png` via `OrthoProjectionRig::loadViewsDir()` / `OrthoViewImage::load()` with border-flood foreground masking + 2 px erosion (and narrow-core side-view `cxPx` anchoring), defaults to right-handed glTF 2.0 / VRM 1.0 **`frontLeftIsPosX = true`** (`+X` character left -> image right in `body_front`, image left in `body_back`; `leftViewFrontIsLeft = true`), performs smooth linear-space normal-weighted 4-view orthographic RGB projection via `OrthoProjectionRig::sampleProjectedRgb()` & `rasterizeMeshProjected()` into a synchronized **5-map `AtlasCanvas`** (`BaseColor`, `Shade`, `Normal`, `ORM`, `OutlineMask`; with filmic dark-cloth luminance floor `minBaseSrgb = 0.115` / `~29/255`, configurable `delightStrength`, `useImageCenterCx`, optional `SampleRejectFn` `rejectSample` hair/occluder rejection, and fabric micro-weave relief), maps 3D landmarks to UVs (`worldToNearestUv` / seam-straddling `worldToAllNearbyUvs`, plus cached spatial grid `SurfaceUvLookup` for multi-motif lookups), stamps crisp 2K synchronized **4-map** (`BaseColor` + `Shade` + `Normal` + `ORM` via `blendDetail`) vector garment motifs (`stampCrossStitchLine`, `stampSeamPiping`, `stampButton`, `stampCrossEmblem`, `stampLaceScallop`, `stampMottledPattern`), runs fast frontier BFS **5-map** `dilateAtlasSeams(canvas, 16)` across all 5 channels (`BaseColor`, `Shade`, `Normal`, `ORM`, `OutlineMask`) simultaneously, and atomically exports all 5 PNGs via `exportCanvasPngs()` + `png_io.hpp`. |
| `review_sheet.hpp` | `avatar::review::` (`Plate`, `check`, `readJson`, `number`, `color`, `rgb`) | POSIX: use `tools/build_view_sheet.py` instead. Windows GDI+/WinRT review-plate compositor isolated inside `namespace avatar::review` (ODR-safe `inline` free functions, automatic RAII `GdiplusSession`, strict `#RRGGBB` validation, `Microsoft YaHei → Segoe UI → Arial → GenericSansSerif` fallback, canvas-proportional header/footer). |
| `normal_fit.hpp` | `avatar::normal_fit::` (`Part`, `face`, `writeCage`, `apply`) | Optional Stage 3A/3B **head-only** position-only quad-cage bridge for Stage 2.5 normal fitting (requires `third_party/json.hpp`): snapshots neutral oriented head/hair/headwear quad cages (`avatar-normal-cage-v1`) with automatic orbital/lip/chin/nose/neck-ring/boundary/crease pinning and bilateral `±X` symmetry flags via `face()` & `writeCage()`, and applies hash-verified `REVIEW` vertex offsets from `fit_normal_cage.py` via `apply()` while rejecting stale bases, inverted triangles, or flipped export quad diagonals. |

### Portable CPU profile

See [setup, headless validation and delivery rules](cpu.md). Run `python -B tools/run_cpu.py --stage N [-- driver-args...]` from the avatar workspace with a stage-specific `src/main.cpp`. Stage 4 requires `src/bake.cpp`. CPU builds use C++17, no CUDA runtime, and only skip static clearance. Use `python -B tools/build_view_sheet.py` for Stage 2 on Linux/macOS.

### Reference Build Commands (Windows MSVC + CUDA)
Use distinct regular-file paths and a single publisher for `writeVrmAndGlb`. Each rename is atomic. A failed second rename restores the old VRM (or removes a newly created VRM). If the OS also blocks restoration, stop publication and recover from the backup named in the error. Two separate paths are not crash-atomic or simultaneously visible to readers.

```powershell
# Common prerequisite for either build, from x64 Developer PowerShell.
New-Item -ItemType Directory -Force -Path build | Out-Null
$cudaLib = Join-Path $env:CUDA_PATH 'lib\x64'
nvcc -std=c++17 -O2 -I src -Xcompiler "/W4 /wd4211 /WX /utf-8" -c src/clearance.cu -o build/clearance.obj
if ($LASTEXITCODE) { throw 'clearance.cu failed' }

# Stage 3: the driver calls avatar::inspect(parts, reportPath) before writeGLB.
cl /nologo /std:c++17 /EHsc /W4 /O2 /utf-8 /I src src/main.cpp src/export_glb.cpp build/clearance.obj /Fobuild/ /Fe:build/avatar_gen.exe /link "/LIBPATH:$cudaLib" cudart.lib
if ($LASTEXITCODE) { throw 'Stage 3 build failed' }

# Stages 4-7: run the common prerequisite above, then compile the character baker too.
nvcc -std=c++17 -O2 -I src -Xcompiler "/W4 /wd4211 /WX /utf-8" -c src/hair_field.cu -o build/hair_field.obj
if ($LASTEXITCODE) { throw 'hair_field.cu failed' }
nvcc -std=c++17 -O2 -I src -Xcompiler "/W4 /wd4211 /WX /utf-8" -c src/skinning.cu -o build/skinning.obj
if ($LASTEXITCODE) { throw 'skinning.cu failed' }
nvcc -std=c++17 -O2 -I src -DAVATAR_USE_HAIR_CUDA -DAVATAR_USE_SKINNING_CUDA -Xcompiler "/W4 /wd4211 /utf-8" -c src/bake.cu -o build/bake.obj
if ($LASTEXITCODE) { throw 'bake.cu failed' }
cl /nologo /O2 /c src/third_party/mikktspace.c /Fo:build/mikktspace.obj
if ($LASTEXITCODE) { throw 'mikktspace.c failed' }
cl /nologo /std:c++17 /EHsc /W4 /O2 /utf-8 /DAVATAR_USE_HAIR_CUDA /DAVATAR_USE_SKINNING_CUDA /I src src/main.cpp src/export_glb.cpp src/export_vrm.cpp build/mikktspace.obj build/hair_field.obj build/clearance.obj build/skinning.obj build/bake.obj /Fobuild/ /Fe:build/avatar_cuda.exe /link "/LIBPATH:$cudaLib" cudart.lib
if ($LASTEXITCODE) { throw 'Stage 4-7 build failed' }
```
Use a stage-specific `src/main.cpp` and compile `src/bake.cu` as a separate translation unit (no second `main`). Put the CUDA runtime DLL directory on `PATH`. A failed CUDA inspection is a failure. CPU production uses the separate profile above.

> Note: If `/WX` is enabled on C++ sources, compile the third-party C file `src/third_party/mikktspace.c` separately without `/WX` (e.g. `/W0` or default `/O2 /c` as above) to avoid third-party C4456/C4201 warnings.

**Skill regression tests** (not avatar QA): run `python -B -m unittest discover -s tests -v` and `node --test tests/head_calibration.test.mjs` (install `scripts/node_modules` first via `npm install --prefix scripts --ignore-scripts`) from the skill root with the selected C++ toolchain (POSIX C++17 or x64 Developer PowerShell). The tests build the examples in temporary directories. Skipped native tests do not count as a verified build.

---

## 2. Verification & Preview Scripts (`scripts/`)

Always copy **ALL files recursively** from `scripts/` (including the entire `scripts/qa_lib/` package: `qa_lib/{audit,cv,textures,topology}/*.py`) into `<avatar_workspace>/tools/` and install Node dependencies once (`npm install --prefix tools --ignore-scripts`):
- Python: `run_cpu.py`, `build_view_sheet.py`, `_common_cv.py`, `audit_avatar.py`, `check_topology.py`, `check_silhouette.py`, `check_face_priors.py`, `check_face_likeness.py`, `check_body_likeness.py`, **`check_textures.py`**, plus optional Stage 2.5 head-only normal tools `prepare_reference_normals.py`, `build_normal_draft.py`, `fit_normal_cage.py`, `check_normals.py`
- C++ draft helper (optional Stage 2.5): `export_normal_draft.cpp`
- Shared Python package: **`qa_lib/`** (`gltf_io.py`, `mesh_geom.py`, `mesh_roles.py`, `normal_cage.py`, `reports.py`, `audit/*.py`, `cv/*.py`, `textures/*.py`, `topology/*.py`)
- Node/Web (7): `verify_avatar.mjs`, `mtoon_tangents.mjs`, `build_preview.mjs`, `report_paths.mjs`, `preview.html`, `preview.mjs`, `package.json`

Run the checks from the avatar workspace. Reports use workspace-relative paths with forward slashes. Files outside that workspace are identified by filename only. This does not change the paths supplied to the file readers.

### `check_topology.py`
```bash
python -B tools/check_topology.py <model.vrm|glb> \
  [--stage {3,4,5,6,7}] \
  [--profile {anime,realistic}] \
  [--anatomy-mode {full,culled}] \
  [--json <topology.json>]
```
- **Exit codes**: `0` PASS, `1` FAIL, `2` corrupt/unreadable input.
- Enforces 6 production topology gates (T1 zero star poles, T2 body isotropy, T3 face isotropy/crown pole/jaw+nasolabial flow, T4 cloth isotropy, T5 joint ring density + oblique shoulder/pelvis redirect flow, T6 polygon density allocation & attribute readiness). Automatically invoked by `audit_avatar.py`.

### `audit_avatar.py`
```bash
python -B tools/audit_avatar.py <model.vrm|glb> \
  [--stage {3,4,5,6,7}] \
  [--preserve-from <prev.vrm>] \
  [--preserve-scope {non-face,materials-only,physics-only,all}] \
  [--topology-profile {anime,realistic}] \
  [--anatomy-mode {full,culled}] \
  [--hair-style {layered,volumetric-cloud}] \
  [--no-topology] \
  [--json <report.json>]
```
- **Exit codes**: `0` PASS, `1` FAIL, `2` corrupt/unreadable input.
- Applies full scene node world transforms, supports interleaved `byteStride`, `sparse` accessors, normalized `int8`/`int16`, `data:` image URIs, exact 6-region Eberly point-to-triangle clearance, and true split-normal cheek crease checks.
- With `--preserve-from`, the default scope is `non-face` through Stage 6 and `all` at Stage 7. Use an explicit scope for Stage 8 revisions. Skin checks resolve active `JOINTS_0/1` slots to stable bone identities; reordering a palette requires remapping the vertex indices and inverse binds together.

**Batch input contract**: Supply both reference and rendered PNGs for every required view: silhouette (8), face (3), body (5), texture views (4 body views). Missing input exits `2` even in clay mode. For partial diagnostics use single-pair mode where supported, or `check_textures.py --model` alone for atlas inspection.

### `check_silhouette.py`
```bash
# Batch 8-view mode
python -B tools/check_silhouette.py --views-dir views --renders-dir <dir> \
  --height-m <H> --head-height-m <HH> --out-dir <out> \
  [--pose {auto,tpose,apose}] [--conflicts config/traits.json] [--out <report.json>] [--json <report.json>]

# Single-pair mode
python -B tools/check_silhouette.py --ref <ref.png> --render <ren.png> \
  --kind {head,body} [--view <head_front|body_front|...>] [--pose {auto,tpose,apose}] \
  [--conflicts config/traits.json] --height-m <H> --head-height-m <HH> \
  [--out <diff.png>] [--out-dir <dir>] [--json <report.json>]
```
- **Exit codes**: `0` PASS, `1` FAIL, `2` error. Short `--view` side names (`front`, `back`, `left`, `right`) auto-prefix `<kind>_` so `--conflicts` canonical-view lookup always resolves cleanly. Bands with `< 3` unmasked rows report `status: "insufficient_rows"` and `null` mm (never silent `0.0 mm`).

### `check_face_priors.py` (Stage 3A only)

See [inputs, measurement conventions, CLI and blocking conditions](face-priors.md). Use `--prepare` before modeling and `--model` before adding hair. Do not reuse the combined head as a bare model.

### `check_face_likeness.py`
```bash
# Batch 3-view mode (head_front, head_left, head_right; auto-discovers ../config/{face_anchors.json,traits.json})
python -B tools/check_face_likeness.py --views-dir views --renders-dir <dir> \
  --masks-dir <dir>/masks [--traits config/traits.json] [--anchors config/face_anchors.json] \
  [--ref-masks-dir <ref_masks>] [--ref-skin-hex "#FEE4DF"] \
  --head-height-m <HH> --out-dir <out> [--allow-clay] [--strict-pixel-gates] [--json <report.json>]

# Single-view mode
python -B tools/check_face_likeness.py --ref <ref.png> --render <ren.png> \
  [--mask <mask.png>] [--ref-mask <ref_mask.png>] [--traits config/traits.json] [--anchors config/face_anchors.json] \
  [--ref-skin-hex "#FEE4DF"] --view {front,left,right} --head-height-m <HH> \
  [--front-ref <f.png> --front-render <fr.png>] [--allow-clay] [--strict-pixel-gates] [--out <diff.png>] [--json <report.json>]
```
- **Exit codes**: `0` PASS, `1` FAIL, `2` error. Uses a **4-tier reference face segmentation hierarchy** (`--ref-masks-dir` → LLM `--anchors config/face_anchors.json` [resolving both `front` and `head_front` keys] → `--traits config/traits.json` multi-tone skin/hair palette → eye-first CV fallback with `Ref_Skin_Seg_Suspect` sanity warning), with expanded dark/dyed-iris sclera-flanked eye-cavity bridging and anterior-orbital + same-color-hair/iris-safe profile eye extraction (`extract_side_eye_mask`). Enforces strict **front & 90° profile eye-shape/eyelash & framing fidelity** (`Upper_Lash_Shape IoU`, `Upper_Lash_Weight` [`upper_lash_area_ratio`], `Lash_Outer_Wing_Pitch` wing elevation drift in mm, `Eye_Opening_Aspect`, `Iris_Size_Position` [`iris_iou`], `Iris_Gaze_Vergence`, `Catchlight_Center_Drift`, `Side_Hair_Framing` [`exposed_area_ratio`], `Nose_Tip_Height` [`nose_tip_dy_mm`], `Side_Eye_Shape IoU`, `Side_Eye_Structure L-NCC`, `Side_Eye_Height` [`side_eye_dy_mm`, `side_eye_height_ratio`], and `Side_Lash_Block` profile dark-brick ratio) alongside Stage 3 `--allow-clay` structural eye-band alignment (`clay_eye_area_ratio`, `clay_eye_y_shift_mm`, `clay_eye_x_span_ratio`) when `--masks-dir` is provided.

### `check_body_likeness.py`
```bash
# Batch 5-view mode (head_back + body_front/back/left/right)
python -B tools/check_body_likeness.py --views-dir views --renders-dir <dir> \
  --height-m <H> [--head-height-m <HH>] [--pose {auto,tpose,apose}] \
  --out-dir <out> [--allow-clay] [--strict-pixel-gates] [--json <report.json>]

# Single-view mode
python -B tools/check_body_likeness.py --ref <ref.png> --render <ren.png> \
  --view {head_back,body_front,body_back,body_left,body_right} \
  --height-m <H> [--head-height-m <HH>] [--pose {auto,tpose,apose}] \
  [--allow-clay] [--strict-pixel-gates] [--out <diff.png>] [--json <report.json>]
```
- **Exit codes**: `0` PASS, `1` FAIL, `2` error. Uses full-`Lab` 2–4 cluster accent recall (chromatic + black/white/grey + 50/50 split garments), Chibi/A-pose adaptive bands, narrow-band 2 px erosion for footwear/calves/sleeves, and adaptive canvas width for wide wings/capes. `--allow-clay` unconditionally skips color/chroma/accent checks (including Stage 3 tinted clay).

### `check_textures.py`
Layer A reads embedded images by default. For an authorized asset tree, pass `--texture-root <dir>` with `--model`. Relative image URIs resolve inside that directory only; external files are limited to 64 MiB and 4096 x 4096 pixels per image before decoding. These are input limits, not higher QA thresholds. For Layer C, omitting a manifest remains valid when none was requested or discovered. A supplied or discovered manifest must have a nonempty list of evaluable motifs; invalid inputs exit 2 with an ERROR report.

```bash
# Full Stage 4-7 Texture Atlas + High-Res 1024px Garment Detail + Motif Gate (auto-discovers ../config/garment_details.json)
python -B tools/check_textures.py --model <model.vrm|glb> \
  [--texture-root <dir>] \
  --views-dir views --renders-dir <ortho_dir> \
  [--details config/garment_details.json] \
  [--out-dir <out>] [--stage 4] [--height-m <H>] [--head-height-m <HH>] [--pose {auto,tpose,apose}] [--strict-pixel-gates] [--json <report.json>]

# Layer A model-only atlas/UV/channel forensics
python -B tools/check_textures.py --model <model.vrm|glb> [--texture-root <dir>] [--out-dir <out>] [--stage 4] [--strict-pixel-gates]

# Stage 3 clay structural motif audit (checks geometry_and_texture motifs before Stage 4 texturing!)
python -B tools/check_textures.py --views-dir views --renders-dir build/qa/stage3 \
  --details config/garment_details.json --allow-clay [--out-dir build/qa/stage3/textures] [--strict-pixel-gates]
```
- **Exit codes**: `0` PASS, `1` FAIL, `2` error. `--out-dir` is optional (defaults to `<renders_dir>/textures` when `--renders-dir` is supplied, or `<dirname(model)>/textures_qa` for model-only runs).
- **Outputs**: `texture_report.json`, `texture_atlas_review.png` (BaseColor + UV wireframe + overlap/stretch overlay | Shade | Normal | ORM), `texture_detail_diff_{front,back,left,right}.png` (1024px Ref | Render | High-Freq Missing/Matched/Extra Edge Diff | Sub-Tile ΔE Heatmap), and `garment_details_sheet.png` (zoomed per-motif inspection rows).

### `run_cpu.py`
```bash
python -B tools/run_cpu.py --stage {3,4,5,6,7,8} [-- <driver_args...>]
```
- Compiles and executes the stage C++17 driver with `AVATAR_CPU_ONLY` (no CUDA runtime; links `src/export_vrm.cpp`, `src/third_party/mikktspace.c`, and `src/bake.cpp` on Stage 4+). For Stages 3, 4, and 8, records `build/qa/stageN/clearance.json` with `status: "SKIPPED"` and exits non-zero if existing CUDA clearance evidence would be overwritten.

### `build_view_sheet.py`
```bash
python -B tools/build_view_sheet.py [--views <dir>] [--anchors <path>]
```
- Portable Stage 2 review-plate generator (defaults: `--views views`, `--anchors config/face_anchors.json`). Composes `views/stage2_8views_review.png` from the 8 square `head_*`/`body_*` PNGs with common-row horizontal guide lines from `head_front`/`body_front` (plus `chin_xy` and `eye_boxes` when present in `face_anchors.json`).

### `prepare_reference_normals.py` (optional — Stage 2.5 off by default, head-only)
```bash
python -B tools/prepare_reference_normals.py --source <original> [--crop L T R B] [--views-dir views] [--model <onnx> | --normals-dir <dir> | --check]
```
- [Stage 2.5](reference-normals.md) (**head-only**, off by default) reads the original concept and the **four approved head views** `views/head_{front,left,right,back}.png` (5 normal maps total; `body_*` normal inference is omitted), never the annotated review plate. Outputs 5 camera-space normal PNGs and a comparison sheet under `build/qa/stage2_5/`. Exit 0 means REVIEW or current hashes, not geometry approval. Exit 2 blocks use.

### `build_normal_draft.py` and `export_normal_draft.cpp` (optional — Stage 2.5 off by default, head-only)

[Normal-driven head draft](normal-draft.md): use Stage 2.5 source arguments plus `--config config/normal_draft.json` and optional `--head-res` (default `160`; head-only, no `body_*` shell). Produces independent head silhouette (`seed.obj`) and normal-integrated (`sculpt.obj`) quad meshes under `build/normal_draft/`. Compile `export_normal_draft.cpp` with `export_glb.cpp` for GLB output. Never publish these proxies as approved Stage 3 geometry.

### `fit_normal_cage.py` and `normal_fit.hpp` (optional — Stage 2.5 off by default, head-only)
```sh
python -B tools/fit_normal_cage.py --part head --source <original> [--crop L T R B] [--views-dir views] [--cage build/head_cage.json] [--job <name>] [--config config/normal_draft.json] [--anchors config/face_anchors.json] [--traits config/traits.json] [--holdout right] [--check]
```
- [Direct head cage fit](normal-fit.md): pass an oriented C++ head/hair/headwear cage (`build/head_cage.json` by default, withholding `head_right`). Writes review sheet, report and a position-only proposal under `build/normal_fit/head/` (or `build/normal_fit/head/<job>/`). Exit 0 means REVIEW or current hashes. Nonzero means do not use this proposal; it is not a Stage 3 gate.

### `check_normals.py` (optional — Stage 2.5 off by default, head-only)
```bash
python -B tools/check_normals.py --source <original> [--crop L T R B] [--views-dir views] [--head-height-m <HH>] [--model build/stage3_assembled.glb] [--renders-dir build/qa/stage3]
```
- On a non-VRM GLB, combining `clay` and `ortho` in one verification session captures the **4 head normal maps** `normals/head_{front,left,right,back}.png` and records `clayNormals.modelSha256` and `clayNormals.views` (4 head view hashes) in `verify_report.json`. Reuse the same render directory. [Comparison](reference-normals.md#stage-3-clay-comparison) writes 4-head-view heatmaps and 16-bit angle maps under `normal_comparison/` separately. Exit 0 for REVIEW or UNAVAILABLE; neither result changes any gate.

### `verify_avatar.mjs` & `verify_report.json`
```bash
node tools/verify_avatar.mjs <model.vrm|glb> \
  --mode <clay|ortho|hair_segments|strip|stage4|rig|expressions|motion|all|comma,list> \
  --out <dir> \
  [--vrma <clip.vrma>] \
  [--software] [--channel <auto|msedge|chrome|chromium|bundled>] \
  [--skip-validate] \
  [--head-only-portrait] \
  [--head-frame-mode <auto|tight|full>] \
  [--hair-segments <all|none|nobase|front,side,back,top[,base|nobase]>] \
  [--report <path>]
```
- **Exit codes**: `0` PASS (`ok: true`), `1` QA/runtime failure, `2` CLI usage error.
- Supports **multi-mode single-session batching** (`--mode clay,ortho,hair_segments,strip`, `--mode ortho,stage4`, or `--mode all`), **`--mode hair_segments`** (renders the 5-row × 4-view `stage3_hair_segments.png` contact sheet for Front/Side/Back/Top/All + individual pixel-locked 1024px `hair_segments/{front,side,back,top}/head_{front,left,right,back}.png`), and **`--hair-segments <all|none|nobase|front,side,back,top[,base|nobase]>`** live visibility filtering applied globally across modes (`clay`/`ortho`/`stage4`/`strip`/`rig`/`expressions`/`motion`; `nobase` alone means `all,nobase` = `front,side,back,top`, while conflicting combinations fail validation; `Headwear_*`, `TieCuff`, and hair accessories share the `'top'` [`呆毛/头饰`] visibility toggle group so `--hair-segments back` or `none` hides them too). `verify_report.json` always includes `hairSegmentsDetected` and `hairSegmentsFilter`. `--mode clay` additionally emits **`stage3_oblique_face.png`** (high-angle `+35°/+45°`俯视 oblique face closeups for cheek-volume and hair-root inspection); `--mode ortho` uses neutral `NoToneMapping` (while showcase sheets keep `ACESFilmicToneMapping`) for 1:1 color parity against 2D concept art; `--mode stage4` emits `stage4_ortho_turnaround.png`, `stage4_perspective_angles.png`, **`stage4_oblique_face.png`** (`+35°/+45°`俯视 textured oblique face closeups), `stage4_dynamic_3light.png`, AND the zoomed 6-tile **`stage4_garment_closeups.png`** (front chest/collar/bow, waist/corset/skirt, sleeve cuff, back torso/skirt, legs/stockings/hem, footwear/straps); `--mode expressions` sweeps quarter-step **`blink@0.25/0.5/0.75/1.0`** alongside `0.5/1.0` expression weights, `lookUp/Down/Left/Right` gaze, and override blocks. Auto-rotates VRM 0.x, disables `frustumCulled` on `SkinnedMesh`, hides MToon `isOutline` duplicates in clay/ortho/masks, renders semantic masks into an MSAA-disabled (`samples: 0`) `WebGLRenderTarget` with full skinning/morph support, excludes non-human animal ears (`AnimalEar_*` plus geometric auto-detection of oversized generic `Ear_L/R` meshes!) from Green face skin masks, supports adaptive anti-crop `--head-frame-mode auto|full|tight` for lush manes/wide ears under `--head-only-portrait`, checks `isBinary` sub-0.5 snapping plus `brow_*` / `blink@0.25` geometric 3D morph displacement as a warning fallback when occluded by front bangs/eyewear, dynamically tracks `hips` world translation in `motion` mode, and runs `gltf-validator` with unlimited issue capture (`maxIssues: 0`).
#### `verify_report.json` schema

```json
{
  "ok": true,
  "modes": ["ortho", "stage4"],
  "softwareRenderer": "ANGLE (Google, Vulkan 1.3.0 (SwiftShader Device (Subzero)))",
  "hasVrm": true,
  "vrmVersion": "1",
  "bounds": { "height": 1.68, "width": 1.42, "depth": 0.34, "minY": 0.0, "maxY": 1.68 },
  "tangentAudit": { "patched": 8, "repairedTangents": 0, "missingTangents": [], "missingMorphTangents": [], "skippedUnsupported": [] },
  "headCalibration": { "head_front": { "chinX": 0.5, "chinY": 0.72, "spanMm": 310.0, "sha256": "...", "maskSha256": "..." } },
  "gltfValidator": { "skipped": false, "numErrors": 0, "numWarnings": 0, "numInfos": 0, "numHints": 0, "reportPath": "build/qa/gltf_validator.json" },
  "missingBones": [],
  "missingExpressions": [],
  "expressionDeltas": { "happy@1.0": { "meanAbsDiff": 4.2, "maxChannelDiff": 92, "changedPixels": 8412, "defined": true, "passed": true } },
  "overrideChecks": { "happy+blink": { "expression": "happy", "blockedExpression": "blink", "overrideProperty": "overrideBlink", "overrideValue": "block", "soloBaseDiff": 4.2, "soloBlockedDiff": 2.1, "comboDiffFromBase": 0.0, "comboChangedPixelsFromBase": 0, "passed": true } },
  "hairSegmentsDetected": { "base": ["Hair_Base"], "front": [], "side": [], "back": ["Hair_Dynamic", "Hair_Inner", "Hair_Cards"], "top": [] },
  "hairSegmentsFilter": null,
  "warnings": [],
  "errors": [],
  "files": ["head_front.png", "masks/head_front.png", "stage4_perspective_angles.png"]
}
```

> Note: `gltfValidator.reportPath` is omitted from `verify_report.json` when `--skip-validate` is passed (`"skipped": true`). `softwareRenderer` is emitted when `--software` (or `AVATAR_SOFTWARE_RENDERING=1`) is active, and `headCalibration` is emitted when orthographic head views are rendered.

### `build_preview.mjs` (and live `preview/preview_server.mjs` viewer)
```bash
node tools/build_preview.mjs <model.vrm|glb> <out.html> [--title "Avatar Review"]
```
- Produces a zero-server standalone WebGL 2 offline HTML viewer (inline SVGs, zero `lucide` dependency, genuine ORM/AO/roughness/metalness MToon↔PBR live toggle, headwear-immune bone-anchored camera presets including **`oblique` (`斜俯`)** high-angle `+35°/+45°` face-volume framing, a **transparent PNG snapshot** button, key-light azimuth slider, resize-preserving orbit controls, and auto-shown **4-Segment Hair Toggle + Shift/Double-Click Solo Bar** `全部/无发/底壳/前发/侧发/后发/呆毛/头饰` whenever hair meshes are present!). Both the offline `build_preview.mjs` viewer and the live `preview/preview_server.mjs` QA viewer expose the `oblique` (`斜俯`) camera preset and transparent PNG snapshot capture button for instant oblique cheek, gaze/catchlight, and hair-root inspection. Individual `前发`/`侧发`/`后发`/`呆毛/头饰` toggles work per-segment on Stage 3B `stage3_hair_4parts.glb`, whereas merged Stage 4–7 VRMs group `Hair_Dynamic`/`Hair_Inner`/`Hair_Cards` under `后发` (disabling `前发`/`侧发`) while `Headwear_*`, `TieCuff`, and hair accessories remain toggleable under `'top'` (`呆毛/头饰`); clicking `#reset` also restores all `#hair-segs` toggles back to shown.
