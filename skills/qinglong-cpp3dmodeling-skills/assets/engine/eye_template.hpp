#pragma once
#ifndef AVATAR_EYE_TEMPLATE_HPP
#define AVATAR_EYE_TEMPLATE_HPP
// Commercial-Grade Parametric Anime Eye Geometry & Optical Map Module (C++17, built on subdiv.hpp)
//
// Calibrated to AAA anime eye rendering architectures (multi-layer physical parallax +
// glossy refractive cornea dome + stationary upper-lid cast shadow + caustic concave-bowl
// normal map + lower-iris crescent emission + dynamic dual-lobe MToon matcap), working
// natively in standard VRM 1.0 (MToon 1.0 + PBR) and glTF 2.0 with ZERO custom shaders:
//
//   1. Concave-Dish Eyeball (`Eye_L`, `Eye_R`):
//      - Pole-free all-quad topology (`gridCap()`, max vertex valence <= 5, 0 slivers).
//      - Physically recessed concave iris bowl (`irisConcaveMm` = 2.4-3.2 mm) + subtle central
//        pupil pit (`pupilPitMm`) + oval anime iris aspect (`irisAspectY` ~1.10-1.18) -> genuine
//        3D optical parallax from 3/4 and 90-deg side views in EVERY WebGL/Unity/Unreal viewer.
//      - Undistorted planar-frontal iris UVs centered at (0.5, 0.5) with semantic face groups
//        (`GroupSclera`, `GroupLimbal`, `GroupIris`, `GroupPupil`).
//   2. Convex Wet Cornea Dome (`Cornea_L`, `Cornea_R`, optional via `buildCorneaShell = true`):
//      - Smooth convex refractive cap bulging `+0.35..+0.73 mm` over the sclera sphere above the
//        concave iris bowl (forming a ~6.4 mm physical optical chamber for dynamic specular and
//        MToon matcap highlights, while keeping >= +0.35 mm blink lid clearance outside `maxCorneaRadiusMm`).
//   3. Stationary Upper-Lid Cast-Shadow Crescent (`Eye_Shadow`, optional via `buildEyeShadowOverlay`):
//      - Thin translucent shadow overlay anchored to the `head` bone (NOT `leftEye`/`rightEye`!)
//        so upper-eyelid shadows never weirdly rotate with eyeball gaze (`lookUp/Down/Left/Right`).
//   4. Commercial Multi-Tier Lashes, Feather Tufts, Double-Lid Crease & Brows (`Brows_Lashes`):
//      - Bold tapered upper lash arch with flared outer wing, layered outer feather tufts,
//        crisp double-eyelid crease line, delicate tapered lower-lash ticks, and arched brows
//        (accepts optional custom skull/eyelid surface projection callback for exact seating).
//   5. Reference-Driven Commercial Eye Optical Texture Synthesizer (`bakeIrisMaps()`):
//      - Synthesizes aligned RGBA8 `BaseColor`, `Shade`, concave-caustic `Normal`, `ORM`,
//        lower-iris crescent `Emissive`, and dual-lobe studio `CorneaMatcap` ready to save
//        via `png_io.hpp::savePngRGBA` or composite directly into `Tex_Face_Eyes`.
//
// Usage (Geometry - standalone or paired with head_template.hpp in 3 lines):
//   auto ep = avatar::eye_template::fromHeadParams(hp, head.leftEyeCenter, /*enableShadowOverlay=*/true);
//   ep.surfaceProject = avatar::eye_template::makeSurfaceProjector(head.face, head.leftEyeCenter.z - 25.0);
//   auto eyes = avatar::eye_template::build(ep);
//
// Usage (Stage 4 Optical Textures):
//   avatar::eye_template::IrisBakeParams bp;
//   bp.irisMidRgb = {0.82, 0.14, 0.18}; // Sampled from views/head_front.png
//   auto maps = avatar::eye_template::bakeIrisMaps(bp, 512, 256);
//   // maps.baseColor, maps.shadeColor, maps.normalMap, maps.ormMap,
//   // maps.emissiveMap, maps.corneaMatcap, maps.eyeShadowMap

#include "subdiv.hpp"
#include "eye_common.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif

namespace avatar::eye_template {

enum EyeFaceGroup : int {
    GroupSclera    = 0,
    GroupLimbal    = 1,
    GroupIris      = 2,
    GroupPupil     = 3,
    GroupCornea    = 4,
    GroupEyeShadow = 5,
    GroupUpperLash = 10,
    GroupLowerLash = 11,
    GroupDoubleLid = 12,
    GroupBrow      = 13,
};

enum class PupilShape : int {
    Round   = 0,
    Oval    = 1, // Classic taller anime oval pupil
    Slit    = 2, // Feline / vertical slit
    Diamond = 3, // Stylized faceted diamond / jewel pupil
    Star    = 4, // Stylized 4-point star pupil
};

using avatar::eye_common::LashStyle;
using avatar::eye_common::EyeApertureShape;
using avatar::eye_common::LidContourControl;
using avatar::eye_common::CustomLashTuft;

inline double rad(double deg) { return deg * pi / 180.0; }
inline double smooth(double a, double b, double x) {
    if (std::abs(b - a) < 1e-12) return (x >= b) ? 1.0 : 0.0;
    double t = sat((x - a) / (b - a));
    return t * t * (3.0 - 2.0 * t);
}
inline double gauss(double x, double w) {
    if (!std::isfinite(w)) return 0.0;
    const double aw = std::abs(w);
    if (aw <= 1e-12) return 0.0;
    return bell(x / (std::max)(aw, 1e-12));
}
inline double effectiveIrisUvRadius(double irisUvRadius, double irisAspectY) {
    return (std::max)(0.05, (std::min)(irisUvRadius, 0.460 / (std::max)(1.0, (std::max)(0.75, irisAspectY))));
}

// Callback projecting a target (x, y) point onto the character's anterior facial/eyelid surface
// plus outward clearance `offsetMm`. Leave empty to use the built-in analytical canted orbit shell.
using SurfaceProjectFn = std::function<V(double x, double y, double offsetMm)>;

struct EyeParams {
    // Orbital placement & cant (mm, Y-up, +Z forward)
    V      leftEyeCenter   = {31.5, 1522.8, 76.5}; // Exact leftEye bone center (+X)
    double eyeHalfW        = 16.8;                 // Visible horizontal opening half-width (mm)
    double eyeUpperH       = 11.2;                 // Upper lid arch height above eye center (mm)
    double eyeLowerH       = 8.0;                  // Lower lid depth below eye center (mm)
    double eyeTiltDeg          = 3.5;                 // Outer-corner almond lift (deg)
    double eyeCantDeg          = 17.5;                // Outward orbital cant around cheek (14-20 deg)
    double outerCanthusWrapDeg = 0.0;                 // Extra asymmetric sphere wrap on outer half (u > 0, 8-16 deg) for full 90-deg profile eye depth!
    double gazeCantFactor      = 0.58;                // Scales cant & outer wrap follow for focused forward eye contact!
    double irisOffsetXMm       = 0.0;                 // Medial/inward horizontal pupil shift toward nose (+mm = convergent focus, -mm = outward)
    double eyeUpperPeakShiftU      = 0.0;               // Horizontal shift of upper lid arch peak ([-0.35..+0.35]; all shapes)
    double eyeUpperArchFullness    = 0.0;               // Upper-lid shoulder fullness ([-0.45..+0.90]; all shapes)
    double eyeUpperOuterSlope      = 0.0;               // Outer upper-lid downward/upward slope ([-0.45..+0.45]; all shapes)
    double eyeUpperFlatness        = 0.0;               // Upper-lid ceiling flattening ([0..0.65]: soft flat-top / dreamy / half-lidded!)
    double eyeLowerFlatness        = 0.0;               // Lower-lid bowl flattening ([-0.25..+0.60]; all shapes)
    double eyeLowerPeakShiftU      = 0.0;               // Horizontal shift of lower-lid lowest point ([-0.35..+0.35]; all shapes)
    double eyeInnerCornerSharpness = 0.0;               // Inner tear-duct corner pinch ([0..1]: 0=round, 0.7=crisp pointed almond; SharpAlmond>=0.60)
    double eyeOuterCornerSharpness = 0.0;               // Outer canthus corner pinch ([0..1]: 0=round, 0.8=razor cat-eye corner; SharpAlmond>=0.75)
    double eyeInnerCanthusDropMm   = 0.0;               // Soft vertical offset at inner tear-duct corner ([-5.0..+6.0] mm; all shapes)
    double eyeOuterCanthusDropMm   = 0.0;               // Soft vertical offset at outer canthus corner ([-5.0..+6.0] mm; all shapes)
    vector<LidContourControl> customLidContour{};       // Optional freeform Gaussian lid contour overrides (empty = pure analytical shape)

    // Eyeball & physical concave-dish parallax chamber
    double eyeballRadius   = 21.5;                 // Base sclera sphere radius (mm)
    double irisAngleDeg    = 28.5;                 // Horizontal limbal cone half-angle (deg)
    double irisAspectY     = 1.12;                 // Vertical oval stretch of iris (1.0=circle, 1.12=anime oval)
    double irisOffsetYMm   = 1.10;                 // Gentle upward iris centering so lower rim kisses lid cleanly
    double irisConcaveMm   = 2.65;                 // Physical concave iris dish depth (mm) for real 3D parallax
    double pupilPitMm      = 0.60;                 // Extra central pupil recess depth (mm)
    double limbalBevelMm   = 0.30;                 // Subtle anatomical corneal-scleral limbal step (mm)
    double irisUvRadius    = 0.42;                 // Normalized iris radius in [0..1] planar UV space (center 0.5)
    // Detach rear-cap UV seam into pure-sclera corner [0.012, 0.072]^2 so eyeL/eyeR are export-ready
    // with zero rear UV folding. Leave true unless calling orient(true) or subdivide() after build(),
    // in which case set false, run orient(true)/subdivide(), then call detachRearCapUVSeam().
    bool   splitRearUvSeam = true;

    // Layer 2: Convex wet refractive cornea dome (standard glTF/VRM BLEND material, roughness ~0.05)
    // With default 0.25 + 0.35 = +0.60 mm over sclera sphere (and Eye_Shadow at +0.78 mm), both stay
    // strictly clear of head_template's +0.95 mm inner & outer eyelid turn-in across +-30 deg yaw / +-20 deg pitch!
    bool   buildCorneaShell   = true;
    double corneaLimbusGapMm  = 0.25;              // Positive clearance outside sclera at limbus (0 intersections!)
    double corneaApexBulgeMm  = 0.35;              // Subtle anatomical corneal dome bulge over concave iris (mm)
    double corneaHalfAngleDeg = 60.0;              // Angular coverage of front cornea dome cap (deg; auto-expanded to clear outer canthus)

    // Layer 3: Stationary upper-lid cast-shadow crescent (bind to `head` bone in Stage 5, BLEND material)
    // Set false for Stage 3 clay, true for Stage 4+ textured translucent shadow overlay.
    // Default 0.18 mm clearance over maxCorneaRadiusMm (22.10 -> 22.28 mm, with fine 20x6 chord tessellation)
    // keeps Eye_Shadow strictly outside rotating Cornea_L/R at ALL gaze angles (+/-30 deg yaw / +/-20 deg pitch)
    // with >= +0.12 mm true surface clearance AND strictly inside Face eyelids (+0.95 mm)!
    bool   buildEyeShadowOverlay = false;
    double eyeShadowClearMm      = 0.18;           // Positive clearance outside maxCorneaRadiusMm envelope (mm)
    double eyeShadowBandFrac     = 0.26;           // Upper fraction of visible eye height shaded by lid shadow

    // Layer 4: Multi-tier 3D lashes, feather tufts, double-lid crease & brows
    bool   buildBrowsLashes      = true;
    double lashThicknessMm       = 2.35;           // Crisp solid upper lash core thickness (mm)
    double lashWingLenMm         = 5.8;            // Smooth tangential outer anime lash wing extension (mm)
    int    outerLashFeathers     = 2;              // Soft tangential outer lash feather tips (0..3)
    int    lowerLashTicks        = 3;              // Rim-anchored delicate lower-lash accents (0..5)
    double doubleLidOffsetMm     = 3.1;            // Delicate double-eyelid crease offset above upper lash (mm)
    double browOffsetYMm         = 19.5;           // Brow arch height above eye center (mm)
    double browSlopeDeg          = 5.0;            // Positive = gentle upward arch, negative = worried slope
    double browHalfWFrac         = 1.05;           // Brow half-width relative to eyeHalfW
    double lashStandOffMm        = 1.55;           // Radial clearance outside eyeball when no surfaceProject is set

    SurfaceProjectFn surfaceProject{};             // Optional exact head surface projection callback

    // Extended moe/chibi lens-eyeball, aperture shape, lash blade, lower-liner & brow customization
    EyeApertureShape eyeApertureShape      = EyeApertureShape::ClassicAlmond;
    bool             useLensEyeball        = false; // Truncated anterior spherical-cap lens eyeball
    double           lensCapHalfAngleDeg   = 66.0;  // Anterior spherical cap angle (clamped to [max(irisAngleDeg+14, 48), 118])
    bool             buildDoubleLid        = true;  // Optional double-eyelid crease line
    bool             buildBrows            = true;  // Optional eyebrow strips
    bool             separateBrowsMesh     = false; // True emits brows into EyePack::brows ("Brows") instead of Brows_Lashes
    bool             buildLowerEyeliner    = true;  // Clean lower eyelid rim liner (decoupled from lowerLashTicks!)
    double           lowerEyelinerSpanFrac = 0.42;  // Fraction of lower lid arc lined from outer canthus inward
    LashStyle        lashStyle             = LashStyle::ClassicWinged;
    double           lashBladeDepthMm      = 0.85;  // Anterior-posterior extrusion thickness of sculpted lash blade (clamped [0.30..2.60])
    double           lashOuterStopPhiDeg   = 0.0;   // Upper lash lid-arc stop angle before wing handoff (deg; 0=auto: 9.0 deg BoldMoeCrescent, 4.0 SleekCatEye, 0 Classic)
    double           lashForwardProjMm     = 0.0;   // Extra 3D visor overhang for crisp 90-deg side-profile lash readability (0=auto: 0.60 mm BoldMoeCrescent, 0 Classic)
    // Unlocked lash wing, blade profile, feather & lower-liner controls (NaN = smart style default; zero hardcoded lock-in!)
    double           lashWingPitchDeg          = std::numeric_limits<double>::quiet_NaN(); // Outer wing elevation angle [-20..+40] deg (0..+8 = sleek horizontal cat-eye!)
    double           lashWingCurve             = std::numeric_limits<double>::quiet_NaN(); // Outer wing vertical curvature [-0.35..+0.45] (0=straight razor, +=upturned, -=drooping)
    double           lashWingWrapFactor        = 0.78;                                     // Outer wing -Z wrap around temple [0..1.35] for crisp 90-deg profile cat-eye tail
    double           lashInnerThickFrac        = std::numeric_limits<double>::quiet_NaN(); // Inner canthus thickness fraction [0.06..0.55]
    double           lashPeakPosFrac           = std::numeric_limits<double>::quiet_NaN(); // Upper lash max-thickness position along lid [0.35..0.90]
    double           lashTipEndTaper           = std::numeric_limits<double>::quiet_NaN(); // Tip blade thickness taper [0.06..0.55] (low = razor knife-edge tip!)
    bool             lashBladeWedgeProfile     = true;                                     // True = thin skin-flush inner edge + sculpted outer crest (eliminates side-view brick!)
    double           lashFeatherAngleDeg       = std::numeric_limits<double>::quiet_NaN(); // Outer feather sweep angle [-15..+55] deg (auto = tangential 6-10 deg, never vertical prongs!)
    double           lashFeatherSpreadDeg      = std::numeric_limits<double>::quiet_NaN(); // Angular spread between outer feathers [2..20] deg
    double           lashFeatherStartPhiDeg    = std::numeric_limits<double>::quiet_NaN(); // Lid anchor angle for outer feathers [0..35] deg
    double           lashFeatherLenFrac        = std::numeric_limits<double>::quiet_NaN(); // Feather length relative to lashWingLenMm [0.15..0.85]
    double           lashFeatherCurve          = std::numeric_limits<double>::quiet_NaN(); // Feather curvature [-0.20..+0.30]
    int              lashFeatherTriangular     = -1;                                       // -1=auto (true on IdolGraphicArch/DramaticDoubleWing), 0=fine wisp, 1=wide triangular spike
    int              lashUpperAccentBand       = -1;                                       // -1=auto (true on FeatheredLayered), 0=off, 1=stepped 2nd upper highlight/accent lash band
    double           lashAccentBandOffsetMm    = 1.15;                                     // Vertical offset of 2nd upper lash accent band above main lash (mm)
    double           lashAccentBandWidthMm     = 0.72;                                     // Width of 2nd upper lash accent band (mm)
    double           lashCurlOutMm             = std::numeric_limits<double>::quiet_NaN(); // Forward +Z/+Y 3D curl projection (NaN=auto: 2.8 mm on CurledRealisticFringe, 0 otherwise)
    double           lowerEyelinerOuterStopDeg = std::numeric_limits<double>::quiet_NaN(); // Outer stop angle of lower eyeliner [0..30] deg (1.5 deg on SleekCatEye joins outer pocket!)
    double           lowerEyelinerWidthMm      = std::numeric_limits<double>::quiet_NaN(); // Lower eyeliner stroke half-width (mm)
    double           lowerLashStartPhiDeg      = std::numeric_limits<double>::quiet_NaN(); // Lower-lash tick span start (deg, e.g. -98)
    double           lowerLashEndPhiDeg        = std::numeric_limits<double>::quiet_NaN(); // Lower-lash tick span end (deg, e.g. -34)
    double           lowerLashSweepDeg         = std::numeric_limits<double>::quiet_NaN(); // Lower-lash outward sweep angle (deg)
    double           lowerLashLenMm            = std::numeric_limits<double>::quiet_NaN(); // Lower-lash tick length (mm)
    int              lowerLashTriangular       = -1;                                       // -1=auto (true on IdolGraphicArch/DramaticDoubleWing), 0=delicate hair, 1=triangular anime spike
    double           lowerLashRootWidthMm      = std::numeric_limits<double>::quiet_NaN(); // Root half-width of lower lash ticks/spikes (mm)
    int              lowerCenterCluster        = -1;                                       // -1=auto (true on DramaticDoubleWing), 0=off, 1=center-bottom V-spike cluster under iris!
    double           lowerCenterSpikeLenMm     = 3.0;                                      // Main center-bottom V-spike length (mm)
    double           lowerCenterSpikeWidthMm   = 1.25;                                     // Main center-bottom V-spike root width (mm)
    double           lowerCenterSpikePhiDeg    = -92.0;                                    // Lid angle of center-bottom V-spike cluster (deg)
    double           doubleLidSpanStartDeg     = 144.0;                                    // Double-lid inner start angle (deg)
    double           doubleLidSpanEndDeg       = 20.0;                                     // Double-lid outer end angle (deg)
    double           doubleLidWidthMm          = 0.30;                                     // Double-lid crease stroke width (mm)
    double           doubleLidOuterLiftMm      = 0.0;                                      // Extra outer-tail vertical lift/drop on double-lid crease (mm)
    vector<CustomLashTuft> customLashTufts{};                                              // Optional artist-placed bespoke upper/lower lash spikes, twin-wings, or doll tufts!
    double           browWidthMm           = 1.28;  // Brow ribbon width (mm; use 0.65-1.0 for delicate bangs-covered anime line brows)
    double           browThickMm           = 0.68;  // Brow anterior-posterior thickness (mm)
    double           browArchMm            = 2.8;   // Brow arch peak height (mm)
    double           browTailTaper         = 0.44;  // Outer brow tail width taper factor
};

struct EyePack {
    // When EyeParams::splitRearUvSeam == true (default), eyeL/eyeR are export-ready with a split UV seam
    // around the posterior cap (do NOT call orient(true) or subdivide() afterward; if post-build()
    // subdivision or re-orientation is needed, set splitRearUvSeam = false, run orient(true)/subdivide(),
    // then call detachRearCapUVSeam()).
    Mesh   eyeL{"Eye_L"};
    Mesh   eyeR{"Eye_R"};
    Mesh   corneaL{"Cornea_L"};
    Mesh   corneaR{"Cornea_R"};
    Mesh   eyeShadow{"Eye_Shadow"};
    Mesh   browsLashes{"Brows_Lashes"};
    Mesh   brows{"Brows"};

    V      leftEyeCenter{};
    V      rightEyeCenter{};
    V      leftGazeDir{};
    V      rightGazeDir{};
    double maxCorneaRadiusMm     = 0.0; // Max radial extent of eyeball + cornea dome from eye center
    double maxEyeOverlayRadiusMm = 0.0; // Max radial extent including Eye_Shadow overlay when enabled
};

struct CatchlightSpec {
    double u = 0.38;         // Normalized iris-space U in [0..1] (0.5 = center, <0.5 = upper-left)
    double v = 0.36;         // Normalized iris-space V in [0..1] (<0.5 = upper)
    double rx = 0.075;       // Horizontal semi-axis in UV
    double ry = 0.060;       // Vertical semi-axis in UV
    double angleDeg = -18.0; // Rotation in degrees
    double intensity = 0.95; // Brightness [0..1.5]
    double softness = 0.22;  // Edge feather fraction [0.05..0.8]
};

struct IrisBakeParams {
    // Base sclera & iris colors (linear-friendly sRGB [0..1] - sample directly from views/head_front.png!)
    V scleraRgb        = {0.96, 0.95, 0.96}; // Clean soft off-white sclera
    V scleraEdgeRgb    = {0.83, 0.80, 0.86}; // Gentle peripheral cool-lavender scleral shading
    V limbalRgb        = {0.10, 0.06, 0.12}; // Crisp dark outer limbal ring
    V irisUpperRgb     = {0.26, 0.12, 0.22}; // Richer upper-iris jewel tone (under upper-lid shade)
    V irisMidRgb       = {0.72, 0.18, 0.26}; // Primary vibrant mid-iris hue
    V irisLowerGlowRgb = {0.98, 0.54, 0.56}; // Luminous lower-iris caustic crescent color
    V collaretteRgb    = {0.92, 0.68, 0.72}; // Subtle inner iris fiber ring around pupil
    V pupilRgb         = {0.07, 0.04, 0.08}; // Deep rich pupil core (never flat pure #000)
    V eyeShadowRgb     = {0.14, 0.12, 0.24}; // Cool-tinted upper-eyelid cast-shadow color (AAA anime style)
    double eyeShadowOpacity = 0.45;          // Peak alpha of stationary upper-lid cast-shadow crescent [0..0.85]

    // Geometric & optical parameters (match EyeParams::irisUvRadius, irisAspectY & irisAngleDeg!)
    double     irisUvRadius    = 0.42;
    double     irisAspectY     = 1.12;
    double     irisAngleDeg    = 28.5;       // Matches EyeParams::irisAngleDeg for consistent effectiveIrisAspectY clamping
    double     limbalWidth     = 0.11;       // Limbal ring thickness as fraction of iris radius
    double     pupilRadiusFrac = 0.32;       // Pupil radius as fraction of iris radius
    PupilShape pupilShape      = PupilShape::Oval;
    double     fiberStrength   = 0.28;       // Organic radial iris stroma fibers [0..0.6]
    double     upperLidShade   = 0.38;       // Intrinsic upper-iris shadow gradient [0..0.7]
    double     lowerGlowPower  = 0.58;       // Lower-iris caustic crescent brightness [0..1.0]
    double     emissiveGain    = 0.55;       // Emissive map gain for lower-iris crescent [0..1.0]
    double     concaveNormalK  = 0.42;       // Tangent-space concave bowl tilt for caustic lighting [0..0.75]
    double     baseRoughness   = 0.14;       // Glossy eye surface roughness (ORM.G)

    // Reference-matched catchlights: leave EMPTY when dynamic Cornea/Matcap supplies highlights,
    // or add 1-2 explicit catchlights matching views/head_front.png 1:1.
    vector<CatchlightSpec> catchlights{};
};

struct ImageRGBA8 {
    int                  width  = 0;
    int                  height = 0;
    vector<std::uint8_t> rgba{}; // Row-major top-to-bottom RGBA8 (ready for png_io.hpp::savePngRGBA)
};

struct IrisMapSet {
    ImageRGBA8 baseColor{};    // sRGB Albedo (sclera + limbal + stroma + pupil + optional catchlights)
    ImageRGBA8 shadeColor{};   // sRGB MToon 1.0 calibrated cool-shifted shade map
    ImageRGBA8 normalMap{};    // Linear tangent-space concave-caustic + radial fiber normal map
    ImageRGBA8 ormMap{};       // Linear ORM (R=limbal AO, G=roughness, B=0 metallic)
    ImageRGBA8 emissiveMap{};  // sRGB lower-iris crescent luminescence (AAA stylized anime optics)
    ImageRGBA8 corneaMatcap{}; // sRGB dual-lobe specular + rim-bounce matcap for VRM 1.0 MToon
    ImageRGBA8 eyeShadowMap{}; // sRGB+Alpha stationary upper-eyelid cast-shadow crescent for Eye_Shadow
};

// Build a reusable +Z raycast surface projector onto any Face mesh (e.g., head_template::HeadPack::face)
// so Brows_Lashes snap strictly proud of facial skin with guaranteed clearance and zero skin clipping.
// Uses a flat CSR 48x48 XY uniform grid for O(1) lookup with zero per-cell heap allocations and returns
// NaN Z on raycast miss (supports Z <= 0 meshes).
inline SurfaceProjectFn makeSurfaceProjector(const Mesh& face, double minZ = -1e9) {
    struct TriBox { V a, b, c; double minX, maxX, minY, maxY; };
    struct GridAccel {
        enum : int { kGridN = 48 };
        vector<TriBox> boxes;
        vector<int> cellOffsets;
        vector<int> cellTris;
        double gMinX = 0.0, gMaxX = 0.0, gMinY = 0.0, gMaxY = 0.0;
        double invCellX = 1.0, invCellY = 1.0;
    };
    constexpr int kGridN = GridAccel::kGridN;
    constexpr int kNumCells = kGridN * kGridN;
    auto accel = std::make_shared<GridAccel>();
    accel->boxes.reserve(face.faces.size() * 2);
    double minX =  std::numeric_limits<double>::infinity();
    double maxX = -std::numeric_limits<double>::infinity();
    double minY =  std::numeric_limits<double>::infinity();
    double maxY = -std::numeric_limits<double>::infinity();
    auto pushTri = [&](const V& a, const V& p1, const V& p2) {
        if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z) ||
            !std::isfinite(p1.x) || !std::isfinite(p1.y) || !std::isfinite(p1.z) ||
            !std::isfinite(p2.x) || !std::isfinite(p2.y) || !std::isfinite(p2.z)) return;
        if ((std::max)({a.z, p1.z, p2.z}) < minZ) return;
        double x0 = (std::min)({a.x, p1.x, p2.x}) - 1e-4, x1 = (std::max)({a.x, p1.x, p2.x}) + 1e-4;
        double y0 = (std::min)({a.y, p1.y, p2.y}) - 1e-4, y1 = (std::max)({a.y, p1.y, p2.y}) + 1e-4;
        accel->boxes.push_back({a, p1 - a, p2 - a, x0, x1, y0, y1});
        minX = (std::min)(minX, x0); maxX = (std::max)(maxX, x1);
        minY = (std::min)(minY, y0); maxY = (std::max)(maxY, y1);
    };
    const int nv = face.num();
    for (const auto& fc : face.faces) {
        int a = fc[0], b = fc[1], c = fc[2], d = fc[3];
        if (a < 0 || a >= nv || b < 0 || b >= nv || c < 0 || c >= nv || d < 0 || d >= nv) continue;
        const V& pa = face.p[size_t(a)];
        const V& pb = face.p[size_t(b)];
        const V& pc = face.p[size_t(c)];
        const V& pd = face.p[size_t(d)];
        if (std::isfinite(pa.z) && std::isfinite(pb.z) && std::isfinite(pc.z) && std::isfinite(pd.z) &&
            (std::max)({pa.z, pb.z, pc.z, pd.z}) < minZ) {
            continue;
        }
        bool useBD = mag2(pb - pd) < mag2(pc - pa);
        const V nBD0 = cross(pb - pa, pd - pa);
        const V nBD1 = cross(pc - pb, pd - pb);
        const V nAC0 = cross(pb - pa, pc - pa);
        const V nAC1 = cross(pc - pa, pd - pa);
        const double dotBD = dot(nBD0, nBD1);
        const double dotAC = dot(nAC0, nAC1);
        const double minBD = (std::min)(mag2(nBD0), mag2(nBD1));
        const double minAC = (std::min)(mag2(nAC0), mag2(nAC1));
        if (useBD && ((dotBD < 0.0 && dotAC >= 0.0) || (minBD < 1e-18 && minAC >= 1e-18 && dotAC >= 0.0))) useBD = false;
        else if (!useBD && ((dotAC < 0.0 && dotBD >= 0.0) || (minAC < 1e-18 && minBD >= 1e-18 && dotBD >= 0.0))) useBD = true;
        if (useBD) {
            pushTri(pa, pb, pd);
            pushTri(pb, pc, pd);
        } else {
            pushTri(pa, pb, pc);
            pushTri(pa, pc, pd);
        }
    }
    if (!accel->boxes.empty()) {
        accel->gMinX = minX; accel->gMaxX = maxX;
        accel->gMinY = minY; accel->gMaxY = maxY;
        accel->invCellX = double(kGridN) / (std::max)(1e-3, maxX - minX);
        accel->invCellY = double(kGridN) / (std::max)(1e-3, maxY - minY);
        accel->cellOffsets.assign(size_t(kNumCells + 1), 0);
        for (const auto& t : accel->boxes) {
            int ix0 = std::clamp(int((t.minX - minX) * accel->invCellX), 0, kGridN - 1);
            int ix1 = std::clamp(int((t.maxX - minX) * accel->invCellX), 0, kGridN - 1);
            int iy0 = std::clamp(int((t.minY - minY) * accel->invCellY), 0, kGridN - 1);
            int iy1 = std::clamp(int((t.maxY - minY) * accel->invCellY), 0, kGridN - 1);
            for (int cy = iy0; cy <= iy1; ++cy) {
                size_t rowOff = size_t(cy) * size_t(kGridN);
                for (int cx = ix0; cx <= ix1; ++cx) {
                    accel->cellOffsets[rowOff + size_t(cx) + 1]++;
                }
            }
        }
        for (int c = 1; c <= kNumCells; ++c) {
            accel->cellOffsets[size_t(c)] += accel->cellOffsets[size_t(c - 1)];
        }
        accel->cellTris.resize(size_t(accel->cellOffsets[size_t(kNumCells)]));
        vector<int> writePos(accel->cellOffsets.begin(), accel->cellOffsets.begin() + kNumCells);
        for (int ti = 0; ti < int(accel->boxes.size()); ++ti) {
            const auto& t = accel->boxes[ti];
            int ix0 = std::clamp(int((t.minX - minX) * accel->invCellX), 0, kGridN - 1);
            int ix1 = std::clamp(int((t.maxX - minX) * accel->invCellX), 0, kGridN - 1);
            int iy0 = std::clamp(int((t.minY - minY) * accel->invCellY), 0, kGridN - 1);
            int iy1 = std::clamp(int((t.maxY - minY) * accel->invCellY), 0, kGridN - 1);
            for (int cy = iy0; cy <= iy1; ++cy) {
                size_t rowOff = size_t(cy) * size_t(kGridN);
                for (int cx = ix0; cx <= ix1; ++cx) {
                    size_t cellIdx = rowOff + size_t(cx);
                    accel->cellTris[size_t(writePos[cellIdx]++)] = ti;
                }
            }
        }
    }
    return [accel = std::move(accel)](double x, double y, double offsetMm) -> V {
        if (accel->boxes.empty() || !std::isfinite(x) || !std::isfinite(y) ||
            x < accel->gMinX || x > accel->gMaxX || y < accel->gMinY || y > accel->gMaxY) {
            return {x, y, std::numeric_limits<double>::quiet_NaN()};
        }
        int cx = std::clamp(int((x - accel->gMinX) * accel->invCellX), 0, GridAccel::kGridN - 1);
        int cy = std::clamp(int((y - accel->gMinY) * accel->invCellY), 0, GridAccel::kGridN - 1);
        size_t cellIdx = size_t(cy) * size_t(GridAccel::kGridN) + size_t(cx);
        int beg = accel->cellOffsets[cellIdx];
        int end = accel->cellOffsets[cellIdx + 1];
        bool hit = false;
        double bestZ = -std::numeric_limits<double>::infinity();
        for (int idx = beg; idx < end; ++idx) {
            const auto& t = accel->boxes[size_t(accel->cellTris[size_t(idx)])];
            if (x < t.minX || x > t.maxX || y < t.minY || y > t.maxY) continue;
            double d = t.b.x * t.c.y - t.b.y * t.c.x;
            // Reject back-facing (d <= 0) and nearly edge-on grazing triangles
            if (d <= 1e-6) continue;
            double u = ((x - t.a.x) * t.c.y - (y - t.a.y) * t.c.x) / d;
            double v = ((y - t.a.y) * t.b.x - (x - t.a.x) * t.b.y) / d;
            if (u >= -1e-4 && v >= -1e-4 && u + v <= 1.0001) {
                bestZ = (std::max)(bestZ, t.a.z + t.b.z * u + t.c.z * v);
                hit = true;
            }
        }
        return {x, y, hit ? (bestZ + offsetMm) : std::numeric_limits<double>::quiet_NaN()};
    };
}

// Build an orbital-normal surface projector onto `face` (e.g., head_template::HeadPack::face).
// Projects queries near the eye along the local outward orbital radial direction with 2D-DDA
// traversal, falling back cleanly to +Z raycast or outward cranial raycast on steep/grazing sides,
// and offsets along the local outward skin/orbital normal so lashes hug 15-22 deg canted lids tightly!
inline SurfaceProjectFn makeOrbitalSurfaceProjector(
    const Mesh& face, V leftEyeCenter, V rightEyeCenter, double minZ = -1e9
) {
    struct TriBox {
        V a, b, c, n;
        double minX, maxX, minY, maxY;
    };
    struct GridAccel {
        enum : int { kGridN = 48 };
        vector<TriBox> boxes;
        vector<int> cellOffsets;
        vector<int> cellTris;
        double gMinX = 0.0, gMaxX = 0.0, gMinY = 0.0, gMaxY = 0.0;
        double invCellX = 1.0, invCellY = 1.0;
        V leftEye{};
        V rightEye{};
        double orbRadL = 22.0;
        double orbRadR = 22.0;
    };
    constexpr int kGridN = GridAccel::kGridN;
    constexpr int kNumCells = kGridN * kGridN;
    auto accel = std::make_shared<GridAccel>();
    accel->leftEye  = leftEyeCenter;
    accel->rightEye = rightEyeCenter;

    double minDL = 1e18, minDR = 1e18;
    double zMin =  std::numeric_limits<double>::infinity();
    double zMax = -std::numeric_limits<double>::infinity();
    for (const V& pt : face.p) {
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
        zMin = (std::min)(zMin, pt.z);
        zMax = (std::max)(zMax, pt.z);
        if (pt.x >= 0.0) {
            V rel = pt - leftEyeCenter;
            double d = std::sqrt(mag2(rel));
            if (d > 0.5 && rel.z > 0.25 * d && rel.x > -0.85 * std::abs(leftEyeCenter.x)) {
                minDL = (std::min)(minDL, d);
            }
        }
        if (pt.x <= 0.0) {
            V rel = pt - rightEyeCenter;
            double d = std::sqrt(mag2(rel));
            if (d > 0.5 && rel.z > 0.25 * d && rel.x < 0.85 * std::abs(rightEyeCenter.x)) {
                minDR = (std::min)(minDR, d);
            }
        }
    }
    if (minDL < 1e17) accel->orbRadL = (std::max)(1.5, minDL);
    if (minDR < 1e17) accel->orbRadR = (std::max)(1.5, minDR);
    if (minDR >= 1e17 && minDL < 1e17) accel->orbRadR = accel->orbRadL;
    else if (minDL >= 1e17 && minDR < 1e17) accel->orbRadL = accel->orbRadR;

    const double maxOrbRad = (std::max)(accel->orbRadL, accel->orbRadR);
    double defaultMinZ = (std::min)(leftEyeCenter.z, rightEyeCenter.z) - 4.0 * maxOrbRad;
    if (std::isfinite(zMin) && std::isfinite(zMax) && zMax >= zMin) {
        defaultMinZ = (std::min)(defaultMinZ, zMax - 0.55 * (zMax - zMin));
    }
    const double effMinZ = (minZ <= -1e8) ? defaultMinZ : minZ;

    accel->boxes.reserve(face.faces.size());
    double minX =  std::numeric_limits<double>::infinity();
    double maxX = -std::numeric_limits<double>::infinity();
    double minY =  std::numeric_limits<double>::infinity();
    double maxY = -std::numeric_limits<double>::infinity();
    auto pushTri = [&](const V& a, const V& p1, const V& p2) {
        if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z) ||
            !std::isfinite(p1.x) || !std::isfinite(p1.y) || !std::isfinite(p1.z) ||
            !std::isfinite(p2.x) || !std::isfinite(p2.y) || !std::isfinite(p2.z)) return;
        if ((std::max)({a.z, p1.z, p2.z}) < effMinZ) return;
        V e1 = p1 - a, e2 = p2 - a;
        V nrm = unit(cross(e1, e2));
        if (mag2(nrm) < 1e-12) return;
        double x0 = (std::min)({a.x, p1.x, p2.x}) - 1e-4, x1 = (std::max)({a.x, p1.x, p2.x}) + 1e-4;
        double y0 = (std::min)({a.y, p1.y, p2.y}) - 1e-4, y1 = (std::max)({a.y, p1.y, p2.y}) + 1e-4;
        accel->boxes.push_back({a, e1, e2, nrm, x0, x1, y0, y1});
        minX = (std::min)(minX, x0); maxX = (std::max)(maxX, x1);
        minY = (std::min)(minY, y0); maxY = (std::max)(maxY, y1);
    };
    const int nv = face.num();
    for (const auto& fc : face.faces) {
        int a = fc[0], b = fc[1], c = fc[2], d = fc[3];
        if (a < 0 || a >= nv || b < 0 || b >= nv || c < 0 || c >= nv || d < 0 || d >= nv) continue;
        const V& pa = face.p[size_t(a)];
        const V& pb = face.p[size_t(b)];
        const V& pc = face.p[size_t(c)];
        const V& pd = face.p[size_t(d)];
        if (std::isfinite(pa.z) && std::isfinite(pb.z) && std::isfinite(pc.z) && std::isfinite(pd.z) &&
            (std::max)({pa.z, pb.z, pc.z, pd.z}) < effMinZ) {
            continue;
        }
        bool useBD = mag2(pb - pd) < mag2(pc - pa);
        const V nBD0 = cross(pb - pa, pd - pa);
        const V nBD1 = cross(pc - pb, pd - pb);
        const V nAC0 = cross(pb - pa, pc - pa);
        const V nAC1 = cross(pc - pa, pd - pa);
        const double dotBD = dot(nBD0, nBD1);
        const double dotAC = dot(nAC0, nAC1);
        const double minBD = (std::min)(mag2(nBD0), mag2(nBD1));
        const double minAC = (std::min)(mag2(nAC0), mag2(nAC1));
        if (useBD && ((dotBD < 0.0 && dotAC >= 0.0) || (minBD < 1e-18 && minAC >= 1e-18 && dotAC >= 0.0))) useBD = false;
        else if (!useBD && ((dotAC < 0.0 && dotBD >= 0.0) || (minAC < 1e-18 && minBD >= 1e-18 && dotBD >= 0.0))) useBD = true;
        if (useBD) {
            pushTri(pa, pb, pd);
            pushTri(pb, pc, pd);
        } else {
            pushTri(pa, pb, pc);
            pushTri(pa, pc, pd);
        }
    }

    if (!accel->boxes.empty()) {
        accel->gMinX = minX; accel->gMaxX = maxX;
        accel->gMinY = minY; accel->gMaxY = maxY;
        accel->invCellX = double(kGridN) / (std::max)(1e-3, maxX - minX);
        accel->invCellY = double(kGridN) / (std::max)(1e-3, maxY - minY);
        accel->cellOffsets.assign(size_t(kNumCells + 1), 0);
        for (const auto& t : accel->boxes) {
            int ix0 = std::clamp(int((t.minX - minX) * accel->invCellX), 0, kGridN - 1);
            int ix1 = std::clamp(int((t.maxX - minX) * accel->invCellX), 0, kGridN - 1);
            int iy0 = std::clamp(int((t.minY - minY) * accel->invCellY), 0, kGridN - 1);
            int iy1 = std::clamp(int((t.maxY - minY) * accel->invCellY), 0, kGridN - 1);
            for (int cy = iy0; cy <= iy1; ++cy) {
                size_t rowOff = size_t(cy) * size_t(kGridN);
                for (int cx = ix0; cx <= ix1; ++cx) {
                    accel->cellOffsets[rowOff + size_t(cx) + 1]++;
                }
            }
        }
        for (int c = 1; c <= kNumCells; ++c) {
            accel->cellOffsets[size_t(c)] += accel->cellOffsets[size_t(c - 1)];
        }
        accel->cellTris.resize(size_t(accel->cellOffsets[size_t(kNumCells)]));
        vector<int> writePos(accel->cellOffsets.begin(), accel->cellOffsets.begin() + kNumCells);
        for (int ti = 0; ti < int(accel->boxes.size()); ++ti) {
            const auto& t = accel->boxes[size_t(ti)];
            int ix0 = std::clamp(int((t.minX - minX) * accel->invCellX), 0, kGridN - 1);
            int ix1 = std::clamp(int((t.maxX - minX) * accel->invCellX), 0, kGridN - 1);
            int iy0 = std::clamp(int((t.minY - minY) * accel->invCellY), 0, kGridN - 1);
            int iy1 = std::clamp(int((t.maxY - minY) * accel->invCellY), 0, kGridN - 1);
            for (int cy = iy0; cy <= iy1; ++cy) {
                size_t rowOff = size_t(cy) * size_t(kGridN);
                for (int cx = ix0; cx <= ix1; ++cx) {
                    size_t cellIdx = rowOff + size_t(cx);
                    accel->cellTris[size_t(writePos[cellIdx]++)] = ti;
                }
            }
        }
    }

    return [accel = std::move(accel)](double x, double y, double offsetMm) -> V {
        if (accel->boxes.empty() || !std::isfinite(x) || !std::isfinite(y)) {
            return {x, y, std::numeric_limits<double>::quiet_NaN()};
        }
        auto raycastZ = [&](double qx, double qy, double& outZ, V& outN) -> bool {
            if (qx < accel->gMinX || qx > accel->gMaxX || qy < accel->gMinY || qy > accel->gMaxY) {
                return false;
            }
            int cx = std::clamp(int((qx - accel->gMinX) * accel->invCellX), 0, GridAccel::kGridN - 1);
            int cy = std::clamp(int((qy - accel->gMinY) * accel->invCellY), 0, GridAccel::kGridN - 1);
            size_t cellIdx = size_t(cy) * size_t(GridAccel::kGridN) + size_t(cx);
            int beg = accel->cellOffsets[cellIdx];
            int end = accel->cellOffsets[cellIdx + 1];
            bool hit = false;
            double bestZ = -std::numeric_limits<double>::infinity();
            V bestN{0.0, 0.0, 1.0};
            for (int idx = beg; idx < end; ++idx) {
                const auto& tri = accel->boxes[size_t(accel->cellTris[size_t(idx)])];
                if (qx < tri.minX || qx > tri.maxX || qy < tri.minY || qy > tri.maxY) continue;
                double d = tri.b.x * tri.c.y - tri.b.y * tri.c.x;
                if (d <= 1e-6) continue;
                double u = ((qx - tri.a.x) * tri.c.y - (qy - tri.a.y) * tri.c.x) / d;
                double v = ((qy - tri.a.y) * tri.b.x - (qx - tri.a.x) * tri.b.y) / d;
                if (u >= -1e-4 && v >= -1e-4 && u + v <= 1.0001) {
                    double zVal = tri.a.z + tri.b.z * u + tri.c.z * v;
                    if (!hit || zVal > bestZ) {
                        bestZ = zVal;
                        bestN = tri.n;
                        hit = true;
                    }
                }
            }
            outZ = bestZ;
            outN = bestN;
            return hit;
        };

        auto raycast3D = [&](V orig, V dir, double tMin, double tMax, bool findClosest, double& outT, V& outP, V& outN) -> bool {
            double t0 = tMin;
            double t1 = tMax;
            if (t0 > t1) return false;
            if (std::abs(dir.x) < 1e-12) {
                if (orig.x < accel->gMinX || orig.x > accel->gMaxX) return false;
            } else {
                double tx0 = (accel->gMinX - orig.x) / dir.x;
                double tx1 = (accel->gMaxX - orig.x) / dir.x;
                if (tx0 > tx1) std::swap(tx0, tx1);
                t0 = (std::max)(t0, tx0);
                t1 = (std::min)(t1, tx1);
            }
            if (std::abs(dir.y) < 1e-12) {
                if (orig.y < accel->gMinY || orig.y > accel->gMaxY) return false;
            } else {
                double ty0 = (accel->gMinY - orig.y) / dir.y;
                double ty1 = (accel->gMaxY - orig.y) / dir.y;
                if (ty0 > ty1) std::swap(ty0, ty1);
                t0 = (std::max)(t0, ty0);
                t1 = (std::min)(t1, ty1);
            }
            if (t0 > t1) return false;

            double px = orig.x + t0 * dir.x;
            double py = orig.y + t0 * dir.y;
            int cx = std::clamp(int((px - accel->gMinX) * accel->invCellX), 0, GridAccel::kGridN - 1);
            int cy = std::clamp(int((py - accel->gMinY) * accel->invCellY), 0, GridAccel::kGridN - 1);
            int stepX = (dir.x > 1e-12) ? 1 : (dir.x < -1e-12 ? -1 : 0);
            int stepY = (dir.y > 1e-12) ? 1 : (dir.y < -1e-12 ? -1 : 0);
            double cellW = (std::max)(1e-3, accel->gMaxX - accel->gMinX) / double(GridAccel::kGridN);
            double cellH = (std::max)(1e-3, accel->gMaxY - accel->gMinY) / double(GridAccel::kGridN);
            double nextX = accel->gMinX + double(cx + (stepX > 0 ? 1 : 0)) * cellW;
            double nextY = accel->gMinY + double(cy + (stepY > 0 ? 1 : 0)) * cellH;
            double tMaxX = (stepX != 0) ? (std::max)(t0, (nextX - orig.x) / dir.x) : 1e30;
            double tMaxY = (stepY != 0) ? (std::max)(t0, (nextY - orig.y) / dir.y) : 1e30;
            double tDeltaX = (stepX != 0) ? std::abs(cellW / dir.x) : 1e30;
            double tDeltaY = (stepY != 0) ? std::abs(cellH / dir.y) : 1e30;

            // Stack-allocated per-query deduplication mailbox (100% thread-safe, zero heap allocs)
            std::array<int, 128> seenTri;
            seenTri.fill(-1);

            bool hit = false;
            double bestT = findClosest ? 1e30 : -1e30;
            V bestP{}, bestN{};
            for (int iter = 0; iter < GridAccel::kGridN * 2 + 4; ++iter) {
                size_t cellIdx = size_t(cy) * size_t(GridAccel::kGridN) + size_t(cx);
                int beg = accel->cellOffsets[cellIdx];
                int end = accel->cellOffsets[cellIdx + 1];
                for (int idx = beg; idx < end; ++idx) {
                    const int triIdx = accel->cellTris[size_t(idx)];
                    const size_t slot = size_t(triIdx) & 127u;
                    if (seenTri[slot] == triIdx) continue;
                    seenTri[slot] = triIdx;
                    const auto& tri = accel->boxes[size_t(triIdx)];
                    V h = cross(dir, tri.c);
                    double det = dot(tri.b, h);
                    if (std::abs(det) < 1e-9) continue;
                    double invDet = 1.0 / det;
                    V s = orig - tri.a;
                    double u = dot(s, h) * invDet;
                    if (u < -1e-4 || u > 1.0001) continue;
                    V q = cross(s, tri.b);
                    double v = dot(dir, q) * invDet;
                    if (v < -1e-4 || u + v > 1.0001) continue;
                    double tHit = dot(tri.c, q) * invDet;
                    if (tHit < tMin || tHit > tMax || dot(tri.n, dir) <= 0.04) continue;
                    if (!hit || (findClosest ? (tHit < bestT) : (tHit > bestT))) {
                        bestT = tHit;
                        bestP = orig + dir * tHit;
                        bestN = tri.n;
                        hit = true;
                        if (findClosest && bestT < t1) t1 = bestT;
                    }
                }
                double tStep = (std::min)(tMaxX, tMaxY);
                if (hit && findClosest && bestT <= tStep) break;
                if (tStep > t1) break;
                if (tMaxX < tMaxY) {
                    tMaxX += tDeltaX;
                    cx += stepX;
                } else {
                    tMaxY += tDeltaY;
                    cy += stepY;
                }
                if (cx < 0 || cx >= GridAccel::kGridN || cy < 0 || cy >= GridAccel::kGridN) break;
            }
            outT = bestT;
            outP = bestP;
            outN = bestN;
            return hit;
        };

        const bool isLeft = (std::abs(x - accel->leftEye.x) <= std::abs(x - accel->rightEye.x));
        const V eye = isLeft ? accel->leftEye : accel->rightEye;
        const double rOrb = isLeft ? accel->orbRadL : accel->orbRadR;
        const double dx = x - eye.x, dy = y - eye.y;
        const double rXY = std::hypot(dx, dy);

        bool found = false;
        V pHit{}, nHit{};

        // 1. Exact (x, y) +Z lookup first when non-grazing & outside deep socket (eliminates XY drift on folds/brows)
        double zHit = 0.0;
        V nZ{};
        bool hitZ = raycastZ(x, y, zHit, nZ);
        double minNz = (rXY < 0.88 * rOrb) ? 0.45 : 0.20;
        if (hitZ && nZ.z >= minNz && !(rXY < 0.90 * rOrb && zHit < eye.z + 0.25 * rOrb)) {
            pHit = {x, y, zHit};
            nHit = nZ;
            found = true;
        }

        // 2. Orbital radial raycast from eye on grazing lateral eyelids (15-22+ deg cant) or +Z misses
        if (!found && rXY < 1.05 * rOrb) {
            double dzEst = hitZ && zHit >= eye.z + 0.15 * rOrb
                ? (zHit - eye.z)
                : std::sqrt((std::max)(0.09 * rOrb * rOrb, rOrb * rOrb - (std::min)(rOrb * rOrb, rXY * rXY)));
            V orbDir = unit({dx, dy, dzEst});
            double tOrb = 0.0;
            V pOrb{}, nOrb{};
            if (raycast3D(eye, orbDir, 0.72 * rOrb, 1.28 * rOrb, true, tOrb, pOrb, nOrb) &&
                tOrb <= 1.28 * rOrb && dot(nOrb, orbDir) > 0.25 && pOrb.z >= eye.z + 0.10 * rOrb &&
                std::hypot(pOrb.x - x, pOrb.y - y) <= (std::max)(2.2, 0.08 * rOrb)) {
                pHit = pOrb;
                nHit = nOrb;
                found = true;
            }
        }

        // 3. Outward cranial/orbital raycast fallback strictly outside the open eye socket (rXY >= 0.90*rOrb)
        // for steep lateral temples, outer lash wings & brow tails (bounded lateral drift prevents teleporting across socket!)
        if (!found) {
            if (rXY >= 0.90 * rOrb) {
                V orig{eye.x * 0.35, mix(eye.y, y, 0.75), eye.z - 0.15 * rOrb};
                double missZ = mix(eye.z + 0.15 * rOrb, eye.z - 1.20 * rOrb, smooth(0.85 * rOrb, 1.35 * rOrb, rXY));
                V target{x, y, hitZ ? zHit : missZ};
                V toTarget = target - orig;
                double targetDist = std::sqrt((std::max)(0.0, mag2(toTarget)));
                V cranDir = (targetDist > 1e-6) ? (toTarget * (1.0 / targetDist)) : V{};
                double maxCranT = (std::max)(rOrb * 1.45, targetDist * 1.35 + 8.0);
                double tCran = 0.0;
                V pCran{}, nCran{};
                if (mag2(cranDir) > 1e-12 &&
                    raycast3D(orig, cranDir, 0.25 * rOrb, maxCranT, true, tCran, pCran, nCran) &&
                    tCran <= maxCranT &&
                    std::hypot(pCran.x - x, pCran.y - y) <= 0.45 * rOrb) {
                    pHit = pCran;
                    nHit = nCran;
                    found = true;
                }
            }
            if (!found && hitZ && !(rXY < 0.90 * rOrb && zHit < eye.z + 0.25 * rOrb)) {
                pHit = {x, y, zHit};
                nHit = (nZ.z > 0.0) ? nZ : V{0.0, 0.0, 1.0};
                found = true;
            }
        }

        if (!found) return {x, y, std::numeric_limits<double>::quiet_NaN()};

        V radDir = unit(pHit - eye);
        double distFromEye = std::sqrt((std::max)(1e-6, mag2(pHit - eye)));
        double wOrb = smooth(1.45 * rOrb, 1.05 * rOrb, distFromEye);
        V outDir = (dot(radDir, nHit) > 0.05) ? unit(mix(nHit, radDir, 0.42 * wOrb)) : nHit;
        if (mag2(outDir) < 1e-12) outDir = {0.0, 0.0, 1.0};
        // Compensate oblique outDir vs local skin normal nHit gently so perpendicular clearance stays accurate without over-inflating
        double nCos = (std::max)(0.78, dot(outDir, nHit));
        return pHit + outDir * (offsetMm / nCos);
    };
}

namespace detail {

inline std::uint8_t toU8(double v) {
    double cv = std::isfinite(v) ? sat(v) : 0.0;
    return static_cast<std::uint8_t>(std::clamp(std::lround(cv * 255.0), 0L, 255L));
}

// Cap effective vertical iris aspect so extreme chibi irisAngleDeg (>= 48 deg) + irisAspectY (>= 1.20)
// never overflows the front hemisphere, bleeds iris UVs onto sclera, or pokes outside Cornea_L/R.
inline double effectiveIrisAspectY(double irisAngleDeg, double irisAspectY) {
    double aLimbDeg = std::clamp(irisAngleDeg, 8.0, 56.0);
    double aLimb = rad(aLimbDeg);
    double ay = (std::max)(0.75, irisAspectY);
    return (std::min)(ay, 0.88 / (std::max)(0.1, std::sin(aLimb)));
}

// Compute iris-normalized radial distance accounting for vertical oval anime aspect ratio.
inline double ovalRadius(double lx, double ly, double rLimb, double aspectY) {
    double ay = (std::max)(0.75, aspectY);
    return std::hypot(lx, ly / ay) / (std::max)(1e-4, rLimb);
}

// Evaluate concave iris dish axial Z coordinate at local (lx, ly) inside the eyeball frame.
inline double evalEyeballZ(const EyeParams& p, double lx, double ly, double rLimb, double zLimb) {
    double R = p.eyeballRadius;
    double effAy = effectiveIrisAspectY(p.irisAngleDeg, p.irisAspectY);
    double rn = ovalRadius(lx, ly, rLimb, effAy);
    double rSph = std::hypot(lx, ly);
    double zSph = std::sqrt((std::max)(0.0, R * R - (std::min)(R * R * 0.9999, rSph * rSph)));

    if (rn >= 1.12) return zSph;

    // Smooth anatomical concave iris dish + subtle central pupil recess + gentle limbal transition collar
    // Clamped >= 0.05*R so extreme irisConcaveMm + pupilPitMm never drops into rear-hemisphere sclera UV space.
    double dishT = smooth(1.06, 0.0, rn);
    double dishZ = (std::max)(
        0.05 * R,
        zLimb - p.irisConcaveMm * (1.0 - sq((std::min)(1.0, rn)))
              - p.pupilPitMm * gauss(rn / 0.34, 1.0)
    );
    // Subtle limbal bevel notch at rn ~ 1.0
    double limbalDip = p.limbalBevelMm * gauss((rn - 1.0) / 0.12, 1.0);
    return (std::max)(0.05 * R, mix(zSph, dishZ, dishT) - limbalDip);
}

// Monotonic hemisphere-aware eye UV mapper:
// - Inside iris/limbus (rn <= 1.04, lz >= 0): exact linear planar UV matching bakeIrisMaps 1:1.
// - Outer front sclera (rn > 1.04, lz >= 0) & Cornea: monotonic radial compression into [rInner .. rFrontMax].
// - Rear hemisphere (lz < 0): continues monotonically outward into [rFrontMax .. rRearMax] on pure sclera.
inline V evalEyeUVHemisphere(const EyeParams& p, double lx, double ly, double lz, double rLimb) {
    double ay = effectiveIrisAspectY(p.irisAngleDeg, p.irisAspectY);
    double rL = (std::max)(1e-4, rLimb);
    double rn = ovalRadius(lx, ly, rL, ay);
    double effUvR = (std::max)(0.05, effectiveIrisUvRadius(p.irisUvRadius, ay));
    double scale = effUvR / rL;
    if (rn <= 1.04 && lz >= 0.0) {
        return {0.5 + lx * scale, 0.5 - ly * scale, 0.0};
    }
    double rXY = std::hypot(lx, ly);
    double ux = (rXY > 1e-9) ? (lx / rXY) : 1.0;
    double uy = (rXY > 1e-9) ? (-ly / rXY) : 0.0;
    double invEllip = (std::max)(1e-6, std::hypot(ux, uy / ay));
    double rXYInner = 1.04 * rL / invEllip;
    double rInner = rXYInner * scale;
    double rScleraSafe = 1.052 * effUvR / invEllip;
    double rFrontMax = (std::min)(0.495, (std::max)(0.494, rScleraSafe));
    double rRearMax  = (std::min)(0.498, rFrontMax + 0.003);
    double r3d = std::sqrt(lx * lx + ly * ly + lz * lz);
    double theta = std::atan2(rXY, lz);
    double rUV;
    if (lz >= 0.0) {
        double lzInner = std::sqrt((std::max)(0.0, r3d * r3d - rXYInner * rXYInner));
        double thetaInner = std::atan2(rXYInner, lzInner);
        double t = sat((theta - thetaInner) / (std::max)(0.05, 0.5 * pi - thetaInner));
        rUV = mix(rInner, rFrontMax, t);
    } else {
        double tRear = sat((theta - 0.5 * pi) / (0.5 * pi));
        rUV = mix(rFrontMax, rRearMax, std::pow(tRear, 0.45));
    }
    return {0.5 + ux * rUV, 0.5 + uy * rUV, 0.0};
}

inline V evalEyeUV(const EyeParams& p, double lx, double ly, double rLimb) {
    double R = p.eyeballRadius;
    double lz = std::sqrt((std::max)(0.0, R * R - (std::min)(R * R, lx * lx + ly * ly)));
    return evalEyeUVHemisphere(p, lx, ly, lz, rLimb);
}

// Evaluate exact outward-canted anime eyelid aperture point on sphere of radius (eyeballRadius + clearanceMm)
// around `eye` - delegates to canonical avatar::eye_common::evalCantLidRim() for bit-exact orbital alignment!
inline V evalCantLidRim(const EyeParams& p, V eye, double sign, double phi, double clearanceMm, double expandMm = 0.0) {
    return avatar::eye_common::evalCantLidRim(p, eye, sign, phi, clearanceMm, expandMm);
}

// Build a clean manifold curved ribbon strip (zero high-aspect slivers, exact +-X mirror symmetry!).
// Supports smooth axial tip-taper ramp (not abrupt single-vertex chops!) AND optional sculpted wedge
// blade cross-section (`bladeWedge=true`: inner eyelid-adjacent rim sits sleek & flush while outer crest
// lifts cleanly -> razor-sharp 90-deg profile lashes with zero thick black rectangular brick!).
inline void addCurvedRibbon(
    Mesh& m,
    const vector<V>& centerPath,
    const vector<V>& upDir,
    const vector<double>& halfWidth,
    const vector<V>& outNormal,
    double thicknessMm,
    bool mirrored,
    int groupId,
    double endTaper = 0.26,
    bool bladeWedge = false
) {
    int n = int(centerPath.size());
    if (n < 2) return;
    const size_t faceStart = m.cursor();
    Grid g;
    V prevU{};
    for (int i = 0; i < n; ++i) {
        V c = centerPath[i];
        V nrm = unit(outNormal[i]);
        if (mag2(nrm) < 1e-12) nrm = {0.0, 0.0, 1.0};
        V uRaw = upDir[i] - nrm * dot(upDir[i], nrm);
        if (mag2(uRaw) < 1e-6) {
            V tan = unit(centerPath[(std::min)(n - 1, i + 1)] - centerPath[(std::max)(0, i - 1)]);
            uRaw = cross(nrm, tan);
            if (mag2(uRaw) < 1e-6) {
                V fb = (std::abs(nrm.y) < 0.85) ? V{0.0, 1.0, 0.0} : V{1.0, 0.0, 0.0};
                uRaw = cross(nrm, fb);
            }
        }
        V u = unit(uRaw);
        if (i > 0 && dot(u, prevU) < 0.0) u = u * -1.0;
        prevU = u;
        double hw = (std::max)(0.04, halfWidth[i]);
        double ht = (std::max)(0.04, thicknessMm * 0.5);
        double tv = double(i) / double(n - 1);
        // Smooth axial thickness taper at inner start (0..0.14) and outer wing tip (0.76..1.0)!
        double taperIn  = mix(endTaper, 1.0, smooth(0.0, 0.14, tv));
        double taperOut = mix(1.0, endTaper, smooth(0.76, 1.0, tv));
        double hti = (std::max)(0.04, ht * (std::min)(taperIn, taperOut));
        double htOuter = hti;
        double htInner = bladeWedge ? (std::max)(0.04, hti * 0.42) : hti;
        Loop row;
        row.reserve(4);
        V p0 = c + u * hw + nrm * htOuter;
        V p1 = c - u * hw + nrm * htInner;
        V p2 = c - u * hw - nrm * htInner;
        V p3 = c + u * hw - nrm * htOuter;
        if (!mirrored) {
            row.push_back(m.add(p0, {0.1, tv, 0.0}));
            row.push_back(m.add(p1, {0.4, tv, 0.0}));
            row.push_back(m.add(p2, {0.6, tv, 0.0}));
            row.push_back(m.add(p3, {0.9, tv, 0.0}));
        } else {
            row.push_back(m.add(p0, {0.1, tv, 0.0}));
            row.push_back(m.add(p3, {0.9, tv, 0.0}));
            row.push_back(m.add(p2, {0.6, tv, 0.0}));
            row.push_back(m.add(p1, {0.4, tv, 0.0}));
        }
        size_t before = m.cursor();
        extend(m, g, row, true);
        if (m.cursor() > before) m.mark(before, groupId);
    }
    size_t c0 = m.cursor();
    m.cap(g.front());
    m.mark(c0, groupId);
    size_t c1 = m.cursor();
    m.cap(g.back());
    m.mark(c1, groupId);

    // Guarantee strictly positive outward signed volume on every emitted closed lash/brow ribbon
    // (immune to arbitrary artist CustomLashTuft angles or extreme 3D curled-lash tangents!)
    if (m.faces.size() > faceStart) {
        V ctr{};
        int vc = 0;
        for (size_t fi = faceStart; fi < m.faces.size(); ++fi) {
            const auto& fc = m.faces[fi];
            for (int k = 0; k < 4; ++k) { ctr += m.p[fc[k]]; ++vc; }
        }
        if (vc > 0) ctr = ctr * (1.0 / double(vc));
        double vol6 = 0.0;
        for (size_t fi = faceStart; fi < m.faces.size(); ++fi) {
            const auto& fc = m.faces[fi];
            V a = m.p[fc[0]] - ctr, b = m.p[fc[1]] - ctr, c = m.p[fc[2]] - ctr, d = m.p[fc[3]] - ctr;
            vol6 += dot(a, cross(b, c)) + dot(a, cross(c, d));
        }
        if (vol6 < 0.0) {
            for (size_t fi = faceStart; fi < m.faces.size(); ++fi) {
                std::swap(m.faces[fi][1], m.faces[fi][3]);
            }
        }
    }
}

// Unified local-to-world eyeball & orbital coordinate frame shared across Eye/Cornea/Eye_Shadow/Lashes.
struct EyeFrame {
    V      origin{};
    double sign = 1.0;
    double cy = 1.0, sy = 0.0;
    double cp = 1.0, sp = 0.0;
    V      gazeDir{0.0, 0.0, 1.0};
    V      cantDir{0.0, 0.0, 1.0};

    V localToWorld(double lx, double ly, double lz) const {
        // Pitch up around X (+ly shifts upward), then yaw outward around Y
        double py =  ly * cp + lz * sp;
        double pz = -ly * sp + lz * cp;
        double wx =  lx * cy + pz * sy;
        double wz = -lx * sy + pz * cy;
        return origin + V{wx, py, wz};
    }
    V worldToLocal(V rel) const {
        double lx =  rel.x * cy - rel.z * sy;
        double pz =  rel.x * sy + rel.z * cy;
        double ly =  rel.y * cp - pz * sp;
        double lz =  rel.y * sp + pz * cp;
        return {lx, ly, lz};
    }
};

inline EyeFrame makeEyeFrame(const EyeParams& p, V eye, double sign) {
    EyeFrame f;
    f.origin = eye;
    f.sign = sign;
    const double gcf = std::clamp(p.gazeCantFactor, 0.0, 1.0);
    const double wrapFollow = 0.16 * std::clamp(p.outerCanthusWrapDeg, 0.0, 24.0) * gcf;
    const double offsetYawRad = std::asin(std::clamp(p.irisOffsetXMm / (std::max)(1.0, p.eyeballRadius), -0.35, 0.35));
    double gazeYaw   = (rad(p.eyeCantDeg * gcf + wrapFollow) - offsetYawRad) * sign;
    double gazePitch = std::asin(std::clamp(p.irisOffsetYMm / (std::max)(1.0, p.eyeballRadius), -0.25, 0.25));
    f.cy = std::cos(gazeYaw);   f.sy = std::sin(gazeYaw);
    f.cp = std::cos(gazePitch); f.sp = std::sin(gazePitch);
    f.gazeDir = unit(V{f.cp * f.sy, f.sp, f.cp * f.cy});
    double cant = rad(p.eyeCantDeg) * sign;
    f.cantDir = {std::sin(cant), 0.0, std::cos(cant)};
    return f;
}

inline void detachRearCapUVSeamFaces(Mesh& eye, const EyeFrame& f, const vector<bool>& isRearFace) {
    if (eye.faces.empty() || isRearFace.size() != eye.faces.size()) return;
    const int nv = eye.num();
    if (nv <= 0) return;
    if (eye.uv.size() < size_t(nv)) eye.uv.resize(size_t(nv), V{});

    vector<bool> usedInRear(size_t(nv), false);
    vector<bool> usedInFront(size_t(nv), false);
    bool anyRear = false;
    for (size_t fi = 0; fi < eye.faces.size(); ++fi) {
        const bool rear = isRearFace[fi];
        anyRear = anyRear || rear;
        for (int vi : eye.faces[fi]) {
            if (vi >= 0 && vi < nv) {
                if (rear) usedInRear[size_t(vi)] = true;
                else usedInFront[size_t(vi)] = true;
            }
        }
    }
    if (!anyRear) return;

    // Map all detached rear-cap vertices linearly into pure-sclera corner [0.012, 0.072]^2.
    double maxExtent = 1e-6;
    for (int vi = 0; vi < nv; ++vi) {
        if (!usedInRear[size_t(vi)]) continue;
        V loc = f.worldToLocal(eye.p[vi] - f.origin);
        maxExtent = (std::max)(maxExtent, (std::max)(std::abs(loc.x), std::abs(loc.y)));
    }
    auto mapRearCornerUV = [&](int vi) -> V {
        V loc = f.worldToLocal(eye.p[vi] - f.origin);
        return {
            0.042 + 0.029 * (loc.x / maxExtent),
            0.042 + 0.029 * (loc.y / maxExtent),
            0.0
        };
    };

    vector<int> capRimMap(size_t(nv), -1);
    for (int vi = 0; vi < nv; ++vi) {
        if (!usedInRear[size_t(vi)]) continue;
        if (!usedInFront[size_t(vi)]) {
            eye.uv[vi] = mapRearCornerUV(vi);
        } else {
            capRimMap[size_t(vi)] = eye.add(eye.p[vi], mapRearCornerUV(vi));
        }
    }
    for (size_t fi = 0; fi < eye.faces.size(); ++fi) {
        if (!isRearFace[fi]) continue;
        for (int& idx : eye.faces[fi]) {
            if (idx >= 0 && size_t(idx) < capRimMap.size() && capRimMap[size_t(idx)] >= 0) {
                idx = capRimMap[size_t(idx)];
            }
        }
    }
}

// Build one complete concave-dish eyeball (left sign=+1 or right sign=-1) with exact +-X symmetry.
// Optical axis aligns to aperture center horizontally (subtle locked-on gazeCantFactor) and applies
inline double effectiveLensCapHalfAngleDeg(const EyeParams& p) {
    return avatar::eye_common::effectiveLensCapHalfAngleDeg(p);
}

// gentle vertical pitch (`irisOffsetYMm`) so the iris sits with commercial anime framing in the lid!
inline Mesh buildSingleEyeball(const EyeParams& p, const EyeFrame& f, const string& name) {
    Mesh m{name};
    Grid bg;
    const double R = (std::isfinite(p.eyeballRadius) && p.eyeballRadius > 1e-3) ? p.eyeballRadius : 12.0;
    const double aLimbDeg = std::clamp(p.irisAngleDeg, 8.0, 56.0);
    const double aLimb = rad(aLimbDeg);
    const double rLimb = R * std::sin(aLimb);
    const double zLimb = R * std::cos(aLimb);
    const double ay = effectiveIrisAspectY(p.irisAngleDeg, p.irisAspectY);
    const double maxDeg = p.useLensEyeball
        ? effectiveLensCapHalfAngleDeg(p)
        : 160.0;
    const double irisZoneCap = p.useLensEyeball ? (std::min)(78.0, maxDeg - 4.0) : 78.0;

    // Parametric latitude rings: dense inside pupil/iris/limbus, uniform spacing across sclera & rear
    constexpr std::array<double, 9> kIrisMults{{0.27, 0.45, 0.63, 0.79, 0.90, 0.96, 1.04, 1.18, 1.38}};
    vector<double> degs;
    degs.reserve(20);
    double prevDeg = 0.0;
    for (size_t k = 0; k < kIrisMults.size(); ++k) {
        double maxAllowed = irisZoneCap - 1.2 * double(kIrisMults.size() - 1 - k);
        double d = std::clamp(kIrisMults[k] * aLimbDeg, prevDeg + 1.0, maxAllowed);
        degs.push_back(d);
        prevDeg = d;
    }
    const double lastIrisZone = degs.back();
    const double ringStepDeg = p.useLensEyeball ? 7.5 : 13.5;
    const int minSclera = p.useLensEyeball ? 2 : 6;
    const int nSclera = std::clamp(int(std::round((maxDeg - lastIrisZone) / ringStepDeg)), minSclera, 14);
    for (int si = 1; si <= nSclera; ++si) {
        degs.push_back(mix(lastIrisZone, maxDeg, double(si) / double(nSclera)));
    }

    // Precompute ring radii with guaranteed front-hemisphere radial monotonicity (0 crossovers even on chibi ovals!)
    int nFront = 0;
    for (double d : degs) {
        if (d <= 89.5) ++nFront;
    }
    vector<double> rxList(degs.size()), ryList(degs.size());
    double prevRy = 0.0;
    const double maxFrontRy = 0.995 * R;
    const double ovalFadeDeg = p.useLensEyeball
        ? (std::min)(maxDeg - 1.0, (std::min)(84.0, aLimbDeg + 28.0))
        : (std::min)(84.0, aLimbDeg + 28.0);
    for (size_t ri = 0; ri < degs.size(); ++ri) {
        double deg = degs[ri];
        double a = rad(deg);
        double rBase = R * std::sin(a);
        double ovalBlend = smooth(ovalFadeDeg, aLimbDeg * 1.05, deg);
        double yScale = mix(1.0, ay, ovalBlend);
        double rx = rBase;
        double ry = rBase * yScale;
        if (deg <= 89.5) {
            double ringMaxRy = (std::max)(0.0, maxFrontRy - 0.004 * R * double((std::max)(0, nFront - 1 - int(ri))));
            if (ri > 0) {
                double minLo = prevRy + (std::min)(0.012 * R, 0.5 * (std::max)(0.0, ringMaxRy - prevRy));
                if (minLo > ringMaxRy) {
                    ry = ringMaxRy;
                } else {
                    ry = std::clamp(ry, minLo, ringMaxRy);
                }
            } else {
                ry = (std::min)(ry, ringMaxRy);
            }
            prevRy = ry;
        }
        rxList[ri] = rx;
        ryList[ri] = ry;
    }

    const int segs = 24;
    for (size_t ri = 0; ri < degs.size(); ++ri) {
        double deg = degs[ri];
        double a = rad(deg);
        double rx = rxList[ri];
        double ry = ryList[ri];

        Loop row;
        row.reserve(segs);
        for (int j = 0; j < segs; ++j) {
            double u = tau * j / double(segs);
            double lx = rx * std::cos(u);
            double ly = ry * std::sin(u);
            double z = (deg <= 89.5 && !(p.useLensEyeball && ri + 1 == degs.size()))
                ? evalEyeballZ(p, lx, ly, rLimb, zLimb)
                : (R * std::cos(a));
            V uv = evalEyeUVHemisphere(p, lx, ly, z, rLimb);
            row.push_back(m.add(f.localToWorld(lx, ly, z), uv));
        }

        int grp = GroupSclera;
        if (deg <= aLimbDeg * 0.36) grp = GroupPupil;
        else if (deg <= aLimbDeg * 0.94) grp = GroupIris;
        else if (deg <= aLimbDeg * 1.08) grp = GroupLimbal;

        size_t before = m.cursor();
        extend(m, bg, row, true);
        if (m.cursor() > before && grp != 0) m.mark(before, grp);
    }

    size_t fStart = m.cursor();
    Loop frontVerts = m.gridCap(bg.front(), 0.0, 6);
    m.mark(fStart, GroupPupil);
    for (int vi : frontVerts) {
        V loc = f.worldToLocal(m.p[vi] - f.origin);
        double z = evalEyeballZ(p, loc.x, loc.y, rLimb, zLimb);
        m.p[vi]  = f.localToWorld(loc.x, loc.y, z);
        m.uv[vi] = evalEyeUVHemisphere(p, loc.x, loc.y, z, rLimb);
    }

    size_t backCapFaceStart = m.cursor();
    if (p.useLensEyeball) {
        const double domeDepth = -0.18 * R * std::sin(rad(maxDeg));
        m.gridCap(bg.back(), domeDepth, 6);
        m.mark(backCapFaceStart, GroupSclera);
    } else {
        Loop backVerts = m.gridCap(bg.back(), 0.0, 6);
        for (int vi : backVerts) {
            V rel = unit(m.p[vi] - f.origin) * R;
            m.p[vi] = f.origin + rel;
        }
    }

    // Orient watertight single-index sphere FIRST so every face (including rear cap) has outward winding.
    m.orient(true);

    if (p.splitRearUvSeam) {
        // Detach ONLY the UV seam along bg.back() for rear-cap faces [backCapFaceStart .. m.faces.size()).
        vector<bool> isRearFace(m.faces.size(), false);
        for (size_t fi = backCapFaceStart; fi < m.faces.size(); ++fi) {
            isRearFace[fi] = true;
        }
        detachRearCapUVSeamFaces(m, f, isRearFace);
    }
    return m;
}

inline Mesh buildSingleEyeball(const EyeParams& p, V eye, double sign, const string& name) {
    return buildSingleEyeball(p, makeEyeFrame(p, eye, sign), name);
}

// Build convex transparent wet cornea dome strictly outside sclera/iris (0 interpenetration!).
inline Mesh buildCorneaDome(const EyeParams& p, const EyeFrame& f, const string& name) {
    Mesh m{name};
    Grid cgGrid;
    const double R = (std::isfinite(p.eyeballRadius) && p.eyeballRadius > 1e-3) ? p.eyeballRadius : 12.0;
    const double aLimbDeg = std::clamp(p.irisAngleDeg, 8.0, 56.0);
    const double aLimb = rad(aLimbDeg);
    const double rLimb = R * std::sin(aLimb);
    const double ay = effectiveIrisAspectY(p.irisAngleDeg, p.irisAspectY);
    const double minOvalDeg = std::asin((std::min)(0.92, std::sin(aLimb) * ay)) * 180.0 / pi + 8.0;
    // Ensure cornea dome extends strictly past the visible lateral canthus (including outerCanthusWrapDeg & irisOffsetXMm!)
    const double offsetYawDeg = std::asin(std::clamp(p.irisOffsetXMm / (std::max)(1.0, R), -0.35, 0.35)) * 180.0 / pi;
    const double outerCantSlackDeg = (std::max)(0.0, p.eyeCantDeg * (1.0 - std::clamp(p.gazeCantFactor, 0.0, 1.0)))
                                   + std::clamp(p.outerCanthusWrapDeg, 0.0, 24.0)
                                   + (std::max)(0.0, offsetYawDeg);
    const double minOuterLidDeg = std::asin((std::min)(0.95, p.eyeHalfW / (std::max)(1.0, R))) * 180.0 / pi + outerCantSlackDeg + 6.0;
    double maxDeg = std::clamp((std::max)({p.corneaHalfAngleDeg, minOvalDeg, minOuterLidDeg}), aLimbDeg + 8.0, 114.0);
    if (p.useLensEyeball) {
        double capLim = effectiveLensCapHalfAngleDeg(p);
        maxDeg = std::clamp(maxDeg, aLimbDeg + 8.0, (std::max)(aLimbDeg + 8.0, (std::min)(capLim, 114.0)));
    } else {
        maxDeg = (std::min)(maxDeg, 86.0);
    }
    const int nRings = (maxDeg > 85.0) ? 9 : 7;
    const int segs = 24;

    auto corneaZ = [&](double deg, double lx, double ly) {
        double a = rad(deg);
        double rSph = R + p.corneaLimbusGapMm;
        double rn = ovalRadius(lx, ly, rLimb, ay);
        double bulge = (deg <= 90.0) ? (p.corneaApexBulgeMm * sq(smooth(1.35, 0.0, rn))) : 0.0;
        return (rSph + bulge) * std::cos(a);
    };

    for (int ri = 0; ri < nRings; ++ri) {
        double frac = double(ri + 1) / double(nRings);
        double deg = mix(8.0, maxDeg, frac);
        double a = rad(deg);
        double rCyl = (R + p.corneaLimbusGapMm) * std::sin(a);
        Loop row;
        row.reserve(segs);
        for (int j = 0; j < segs; ++j) {
            double u = tau * j / double(segs);
            double lx = rCyl * std::cos(u);
            double ly = rCyl * std::sin(u);
            double z = corneaZ(deg, lx, ly);
            V uv = evalEyeUVHemisphere(p, lx, ly, z, rLimb);
            row.push_back(m.add(f.localToWorld(lx, ly, z), uv));
        }
        size_t before = m.cursor();
        extend(m, cgGrid, row, true);
        if (m.cursor() > before) m.mark(before, GroupCornea);
    }

    size_t capStart = m.cursor();
    Loop apexVerts = m.gridCap(cgGrid.front(), 0.0, 6);
    m.mark(capStart, GroupCornea);
    for (int vi : apexVerts) {
        V loc = f.worldToLocal(m.p[vi] - f.origin);
        double rSph = R + p.corneaLimbusGapMm;
        double sinA = (std::min)(0.95, std::hypot(loc.x, loc.y) / (std::max)(1e-4, rSph));
        double deg = std::asin(sinA) * 180.0 / pi;
        double z = corneaZ(deg, loc.x, loc.y);
        m.p[vi] = f.localToWorld(loc.x, loc.y, z);
        m.uv[vi] = evalEyeUVHemisphere(p, loc.x, loc.y, z, rLimb);
    }

    m.orient(false);
    if (!m.faces.empty()) {
        double align = 0.0;
        for (const auto& fc : m.faces) {
            V n = cross(m.p[fc[1]] - m.p[fc[0]], m.p[fc[2]] - m.p[fc[0]]);
            align += dot(n, f.gazeDir);
        }
        if (align < 0.0) {
            for (auto& fc : m.faces) std::swap(fc[1], fc[3]);
        }
    }
    return m;
}

inline Mesh buildCorneaDome(const EyeParams& p, V eye, double sign, const string& name) {
    return buildCorneaDome(p, makeEyeFrame(p, eye, sign), name);
}

// Build stationary upper-eyelid cast-shadow translucent crescent (anchored to `head` bone in Stage 5!).
// Follows the exact canted upper eyelid arch and sits on a concentric spherical envelope at
// (maxCorneaRadiusMm + eyeShadowClearMm) so rotating Cornea_L/R NEVER clips through Eye_Shadow
// during +/-30 deg yaw / +/-20 deg pitch gaze sweeps, while remaining inside Face upper eyelid (+0.95 mm)!
inline void appendEyeShadowCrescent(Mesh& out, const EyeParams& p, const EyeFrame& f) {
    const double R = (std::isfinite(p.eyeballRadius) && p.eyeballRadius > 1e-3) ? p.eyeballRadius : 12.0;
    const double maxEyeR = R + (p.buildCorneaShell ? (p.corneaLimbusGapMm + p.corneaApexBulgeMm) : 0.0);
    const double rTarget = maxEyeR + (std::max)(0.06, p.eyeShadowClearMm);

    const int nCols = 20;
    const int nRows = 6;
    Grid g;
    const size_t faceStart = out.cursor();
    double bandH = (p.eyeUpperH + p.eyeLowerH) * std::clamp(p.eyeShadowBandFrac, 0.15, 0.55);

    // Precompute upper-lid anchor curve with uniform horizontal U spacing (prevents cos(phi) corner bunching
    // and guarantees clean low-aspect quads across ClassicAlmond, RoundMoe, AND SharpAlmond apertures!)
    vector<V> rimAnchors(size_t(nCols + 1));
    vector<double> colDrop(size_t(nCols + 1), 0.0);
    for (int c = 0; c <= nCols; ++c) {
        double s = double(c) / double(nCols);
        double u = mix(-0.92, 0.92, s);
        double phi = std::acos(std::clamp(u, -1.0, 1.0));
        // Tuck top edge (+0.40 mm) cleanly behind upper eyelid so zero bright hairline gap appears!
        rimAnchors[size_t(c)] = evalCantLidRim(p, f.origin, f.sign, phi, 0.55, +0.40);
        double arch = std::sin(phi);
        colDrop[size_t(c)] = bandH * (0.48 + 0.52 * arch);
    }

    for (int r = 0; r < nRows; ++r) {
        double rv = double(r) / double(nRows - 1); // 0 = upper lid arch, 1 = soft lower shadow edge
        Loop row;
        row.reserve(nCols + 1);
        for (int c = 0; c <= nCols; ++c) {
            double s = double(c) / double(nCols); // 0 inner canthus -> 1 outer canthus
            V pt = rimAnchors[size_t(c)];
            pt.y -= colDrop[size_t(c)] * rv;
            // Project smoothly onto concentric gaze-safe (maxEyeR + eyeShadowClearMm) radial shell
            V dir = unit(pt - f.origin);
            V world = f.origin + dir * rTarget;
            row.push_back(out.add(world, {s, rv, 0.0}));
        }
        size_t before = out.cursor();
        extend(out, g, row, false);
        if (out.cursor() > before) out.mark(before, GroupEyeShadow);
    }

    // Explicitly guarantee BOTH left (+1) and right (-1) crescents face outward along gazeDir!
    double align = 0.0;
    for (size_t fi = faceStart; fi < out.faces.size(); ++fi) {
        const auto& fc = out.faces[fi];
        V n = cross(out.p[fc[1]] - out.p[fc[0]], out.p[fc[2]] - out.p[fc[0]]);
        align += dot(n, f.gazeDir);
    }
    if (align < 0.0) {
        for (size_t fi = faceStart; fi < out.faces.size(); ++fi) {
            std::swap(out.faces[fi][1], out.faces[fi][3]);
        }
    }
}

// Cant- and outer-wrap-aware normalized orbital aperture radius (~1.0 symmetrically at BOTH inner and outer canthi).
inline double evalApertureNormR(const EyeParams& p, const EyeFrame& f, V qPt) {
    const double apHalfW = (std::max)(1.0, p.eyeHalfW);
    const double apHalfH = (std::max)(1.0, (std::max)(p.eyeUpperH, p.eyeLowerH));
    const double cantRad = rad(p.eyeCantDeg);
    const double cCant = std::cos(cantRad), sCant = std::sin(cantRad);
    const double relX = (qPt.x - f.origin.x) * f.sign;
    const double relZ = qPt.z - f.origin.z;
    double locX = relX * cCant - relZ * sCant;
    const double wrapRad = rad(std::clamp(p.outerCanthusWrapDeg, 0.0, 24.0));
    if (wrapRad > 1e-6) {
        double uEst = std::clamp(locX / apHalfW, -1.0, 1.0);
        for (int it = 0; it < 2; ++it) {
            const double effC = cantRad + wrapRad * smooth(-0.35, 1.0, uEst);
            locX = relX * std::cos(effC) - relZ * std::sin(effC);
            uEst = 0.65 * std::clamp(locX / apHalfW, -1.0, 1.0) + 0.35 * uEst;
        }
        const double effC = cantRad + wrapRad * smooth(-0.35, 1.0, uEst);
        locX = relX * std::cos(effC) - relZ * std::sin(effC);
    }
    return std::hypot(locX / apHalfW, (qPt.y - f.origin.y) / apHalfH);
}

// Build commercial multi-tier 3D lashes (upper core + outer wing + feather tufts + optional double-lid
// + decoupled lower eyeliner + tapered lower-lash ticks) and customizable brows for one side.
inline void appendLashesAndBrowsSide(Mesh& lashOut, Mesh& browOut, const EyeParams& p, const EyeFrame& f) {
    const V eye = f.origin;
    const double sign = f.sign;
    const double tilt = rad(p.eyeTiltDeg);
    const double ct = std::cos(tilt), st = std::sin(tilt);
    const V gazeN = f.cantDir;
    const bool mirrored = (sign < 0.0);
    const double rScale = std::clamp(p.eyeballRadius / 21.5, 0.22, 1.50);
    const double rShrink = (std::min)(1.0, rScale);
    const double lidStandOff = p.surfaceProject ? (1.05 * rShrink) : p.lashStandOffMm;

    auto apertureNormR = [&](V qPt) -> double {
        return evalApertureNormR(p, f, qPt);
    };

    auto isInsideSocketHole = [&](V basePt, V sp) -> bool {
        return (apertureNormR(basePt) < 0.92) && (dot(sp - eye, f.cantDir) < p.eyeballRadius * 0.25);
    };

    // Strict drift cap inside socket aperture; relax outside (rBaseAp >= 0.95) so valid Stage-3
    // cranial raycast hits on steep lateral temples (3-6 mm XY drift) are accepted cleanly!
    const double innerSurfDriftXY = (std::max)(2.2 * rShrink, 0.085 * p.eyeballRadius);
    const double outerSurfDriftXY = (std::max)(5.5 * rShrink, 0.28 * p.eyeballRadius);
    auto maxSurfDriftForPt = [&](V qPt) -> double {
        double rBaseAp = apertureNormR(qPt);
        if (rBaseAp >= 0.95) return outerSurfDriftXY;
        return mix(innerSurfDriftXY, outerSurfDriftXY, smooth(0.85, 0.95, rBaseAp));
    };

    struct ExactSurfMemo {
        vector<std::array<double, 2>> qxy;
        vector<V> sp;
        void clear() { qxy.clear(); sp.clear(); }
    };
    ExactSurfMemo ribbonSnapMemo;
    auto projectSurf0 = [&](double x, double y, bool recordForSnap) -> V {
        const double tol2 = sq(1e-4 * rShrink);
        for (size_t k = ribbonSnapMemo.qxy.size(); k > 0; --k) {
            const double dx = x - ribbonSnapMemo.qxy[k - 1][0];
            const double dy = y - ribbonSnapMemo.qxy[k - 1][1];
            if (dx * dx + dy * dy <= tol2) return ribbonSnapMemo.sp[k - 1];
        }
        V res = p.surfaceProject(x, y, 0.0);
        if (recordForSnap) {
            if (ribbonSnapMemo.qxy.size() >= 128) ribbonSnapMemo.clear();
            ribbonSnapMemo.qxy.push_back({x, y});
            ribbonSnapMemo.sp.push_back(res);
        }
        return res;
    };

    auto snapWithNormal = [&](V basePt, double hti, double skinClearMm) -> std::pair<V, V> {
        if (!p.surfaceProject) return {basePt, gazeN};
        const double targetOff = hti + skinClearMm;
        const double eyeOuterR = p.eyeballRadius
            + (p.buildCorneaShell ? (p.corneaLimbusGapMm + p.corneaApexBulgeMm) : 0.0)
            + (p.buildEyeShadowOverlay ? (std::max)(0.06, p.eyeShadowClearMm) : 0.0);
        auto enforceEyeFloor = [&](V pt) -> V {
            double rBase = std::sqrt(mag2(basePt - eye));
            if (rBase < p.eyeballRadius * 1.18) {
                V rel = pt - eye;
                double dEye = std::sqrt((std::max)(1e-6, mag2(rel)));
                double minEyeR = eyeOuterR + 0.14 * rShrink + hti;
                if (dEye < minEyeR) pt = eye + rel * (minEyeR / dEye);
            }
            return pt;
        };
        // Single un-offset skin surface query (memoized at exact XY so fitRibbonToSurface Pass-1 cSkin
        // never repeats the identical raycast!); local surface normal is refined in fitRibbonToSurface.
        V sp0 = projectSurf0(basePt.x, basePt.y, true);
        if (!std::isfinite(sp0.x) || !std::isfinite(sp0.y) || !std::isfinite(sp0.z) ||
            isInsideSocketHole(basePt, sp0) ||
            std::hypot(sp0.x - basePt.x, sp0.y - basePt.y) > maxSurfDriftForPt(basePt)) {
            return {enforceEyeFloor(basePt + gazeN * targetOff), gazeN};
        }
        return {enforceEyeFloor(sp0 + gazeN * targetOff), gazeN};
    };

    auto snapWideWithNormal = [&](V basePt, V /*upDirHint*/, double /*hw*/, double hti, double skinClearMm) -> std::pair<V, V> {
        return snapWithNormal(basePt, hti, skinClearMm);
    };

    // Fit a ribbon's back-face plane directly to the projected skin surface along BOTH edges
    // (center - u*hw and center + u*hw) so curved eyelid/cheek/brow surfaces never clip OR hover!
    // `rawPath` carries the unsnapped analytical basePath in a consistent space across hits & misses.
    auto fitRibbonToSurface = [&](
        const vector<V>& rawPath,
        vector<V>& path, vector<V>& upD, vector<double>& hw, vector<V>& outN,
        double ribbonThick, double endTaper, double skinClearMm
    ) {
        if (!p.surfaceProject || path.size() < 2 || rawPath.size() != path.size()) return;
        const size_t n = path.size();
        const double ht = (std::max)(0.04, ribbonThick * 0.5);
        auto ribbonHalfThick = [&](size_t idx) -> double {
            double tv = (n > 1) ? double(idx) / double(n - 1) : 0.5;
            double tIn = mix(endTaper, 1.0, smooth(0.0, 0.14, tv));
            double tOut = mix(1.0, endTaper, smooth(0.76, 1.0, tv));
            return (std::max)(0.04, ht * (std::min)(tIn, tOut));
        };
        vector<V> newPath(n), newUp(n), newOut(n);
        vector<double> newHw(n);
        vector<std::uint8_t> hitValid(n, 0);
        // OPT-16: Cache all 3 Pass-1 surface projections per station (qA, cSkin, qB) with actual queried XY
        // so Pass-2 back-face verification reuses them whenever within spmTol without redundant raycasts!
        vector<std::array<V, 3>> cachedQ(n), cachedSp(n);
        vector<std::array<std::uint8_t, 3>> cachedOk(n, std::array<std::uint8_t, 3>{{0, 0, 0}});
        for (size_t i = 0; i < n; ++i) {
            double hti = ribbonHalfThick(i);
            V c = path[i];
            V u = unit(upD[i]);
            V nrm = unit(outN[i]);
            double w = (std::max)(0.04, hw[i]);

            auto projEdge = [&](V qPt, V fallbackPt, bool& usedMid, V& outQueriedPt) -> std::pair<bool, V> {
                usedMid = false;
                outQueriedPt = qPt;
                V sp0 = projectSurf0(qPt.x, qPt.y, false);
                if (!std::isfinite(sp0.x) || !std::isfinite(sp0.y) || !std::isfinite(sp0.z) ||
                    isInsideSocketHole(qPt, sp0) ||
                    std::hypot(sp0.x - qPt.x, sp0.y - qPt.y) > maxSurfDriftForPt(qPt)) {
                    if (mag2(qPt - fallbackPt) < 1e-12) {
                        return {false, fallbackPt - nrm * hti};
                    }
                    V qMid = mix(qPt, fallbackPt, 0.55);
                    outQueriedPt = qMid;
                    V spM0 = projectSurf0(qMid.x, qMid.y, false);
                    if (!std::isfinite(spM0.x) || !std::isfinite(spM0.y) || !std::isfinite(spM0.z) ||
                        isInsideSocketHole(qMid, spM0) ||
                        std::hypot(spM0.x - qMid.x, spM0.y - qMid.y) > maxSurfDriftForPt(qMid)) {
                        return {false, fallbackPt - nrm * hti};
                    }
                    usedMid = true;
                    return {true, spM0};
                }
                return {true, sp0};
            };

            auto computeStableNFit = [&](V uFit, V fallbackNrm) -> V {
                V nStable = unit(fallbackNrm - uFit * dot(fallbackNrm, uFit));
                if (mag2(nStable) < 1e-12) nStable = fallbackNrm;
                size_t iP = (i > 0) ? (i - 1) : 0;
                size_t iN = (std::min)(n - 1, i + 1);
                V tanRaw  = rawPath[iN] - rawPath[iP];
                V tanPath = path[iN]    - path[iP];
                double lenRaw2  = mag2(tanRaw);
                double lenPath2 = mag2(tanPath);
                V tan = (lenPath2 > 1e-12 && lenRaw2 > 1e-12 &&
                         dot(tanPath, tanRaw) > 0.5 * std::sqrt(lenPath2 * lenRaw2) &&
                         lenPath2 < 4.0 * lenRaw2)
                    ? tanPath : (lenRaw2 > 1e-12 ? tanRaw : tanPath);
                V tanU = unit(tan);
                if (mag2(tanU) < 1e-12) return nStable;
                V cr = cross(tanU, uFit);
                double crLen = std::sqrt(mag2(cr));
                if (crLen < 0.25) return nStable;
                V nRaw = cr * (1.0 / crLen);
                if (dot(nRaw, nStable) < 0.0) nRaw = nRaw * -1.0;
                // Smoothly fall back toward nStable when tanU becomes nearly collinear with uFit (e.g., wing pullback flank)
                double trust = smooth(0.25, 0.55, crLen) * smooth(0.20, 0.55, dot(nRaw, nStable));
                V nBlend = unit(mix(nStable, nRaw, trust));
                return (mag2(nBlend) > 1e-12) ? nBlend : nStable;
            };

            V cSkin = c - nrm * (hti + skinClearMm);
            V qA = cSkin - u * w;
            V qB = cSkin + u * w;
            bool midA = false, midB = false, midM = false;
            V qActM{}, qActA{}, qActB{};
            bool okM = false;
            V spM{};
            bool usedSnapM = false;
            // Exact reuse of snapWithNormal's rawPath[i] projection when cSkin stayed within spmTol (zero duplicate center raycast!)
            {
                const double tol2 = sq(1e-4 * rShrink);
                for (size_t k = ribbonSnapMemo.qxy.size(); k > 0; --k) {
                    const double dx = rawPath[i].x - ribbonSnapMemo.qxy[k - 1][0];
                    const double dy = rawPath[i].y - ribbonSnapMemo.qxy[k - 1][1];
                    if (dx * dx + dy * dy <= tol2) {
                        const V sp0 = ribbonSnapMemo.sp[k - 1];
                        const bool hitSnap = std::isfinite(sp0.x) && std::isfinite(sp0.y) && std::isfinite(sp0.z);
                        const double dRaw = std::hypot(cSkin.x - rawPath[i].x, cSkin.y - rawPath[i].y);
                        const double dSp  = hitSnap ? std::hypot(cSkin.x - sp0.x, cSkin.y - sp0.y) : 1e30;
                        if ((std::min)(dRaw, dSp) <= 0.06 * rShrink) {
                            qActM = (dSp < dRaw) ? V{sp0.x, sp0.y, cSkin.z} : V{rawPath[i].x, rawPath[i].y, cSkin.z};
                            okM = hitSnap &&
                                  !isInsideSocketHole(cSkin, sp0) &&
                                  std::hypot(sp0.x - cSkin.x, sp0.y - cSkin.y) <= maxSurfDriftForPt(cSkin);
                            spM = okM ? sp0 : (cSkin - nrm * hti);
                            usedSnapM = true;
                        }
                        break;
                    }
                }
            }
            if (!usedSnapM) {
                auto resM = projEdge(cSkin, cSkin, midM, qActM);
                okM = resM.first; spM = resM.second;
            }
            bool okA = false, okB = false;
            V spA{}, spB{};
            if (okM && w <= 0.06 * rShrink) {
                okA = okB = true;
                spA = spB = spM;
                qActA = qActB = qActM;
            } else {
                auto resA = projEdge(qA, cSkin, midA, qActA);
                auto resB = projEdge(qB, cSkin, midB, qActB);
                okA = resA.first; spA = resA.second;
                okB = resB.first; spB = resB.second;
            }

            // Reject socket-lip cliff drop-offs (e.g., inner lash edge falling into turned-in eyelid socket wall!)
            const double maxDrop = -(std::max)(0.75 * rShrink, 0.58 * w);
            if (okM && okA && apertureNormR(qA) < 1.08 && dot(spA - spM, nrm) < maxDrop) okA = false;
            if (okM && okB && apertureNormR(qB) < 1.08 && dot(spB - spM, nrm) < maxDrop) okB = false;

            // P2-9: Record cache flags AFTER cliff-drop rejection so rejected socket-lip drops are never cached as valid hits!
            cachedQ[i][0]  = qActA; cachedSp[i][0] = spA; cachedOk[i][0] = okA ? 1 : 2;
            cachedQ[i][1]  = qActM; cachedSp[i][1] = spM; cachedOk[i][1] = okM ? 1 : 2;
            cachedQ[i][2]  = qActB; cachedSp[i][2] = spB; cachedOk[i][2] = okB ? 1 : 2;

            const double surfOffset = skinClearMm + hti + 0.14 * rShrink;
            if (okA && okB) {
                V span = spB - spA;
                double spanLen = std::sqrt(mag2(span));
                // On hair-thin (< 0.28 mm) eyeliners/creases, span (spB - spA) amplifies local polygon slope noise;
                // keep the smooth analytical tangent-orthogonal `u` so thin ribbons never twist or collapse volume!
                V uFit = (w >= 0.28 && spanLen > 1e-4) ? (span / spanLen) : u;
                if (dot(uFit, u) < 0.0) uFit = uFit * -1.0;
                V nFit = computeStableNFit(uFit, nrm);
                V mid = (spA + spB) * 0.5;
                // Guarantee the ribbon back face clears ALL sampled skin points (spA, spM, spB) across convex eyelid lips!
                double maxCrown = 0.0;
                if (okM) maxCrown = (std::max)(maxCrown, dot(spM - mid, nFit));
                if (midA != midB && okM) {
                    mid = spM;
                    maxCrown = (std::max)(0.0, (std::max)(dot(spA - mid, nFit), dot(spB - mid, nFit)));
                }
                if (maxCrown > 0.0) mid += nFit * (std::min)(maxCrown, 2.5);
                newPath[i] = mid + nFit * surfOffset;
                newUp[i]   = uFit;
                newHw[i]   = (midA || midB) ? w : std::clamp(0.5 * spanLen, 0.94 * w, 1.08 * w);
                newOut[i]  = nFit;
                hitValid[i] = 1;
            } else if (okM && (okA || okB)) {
                // One edge dropped into the orbital aperture: orient strictly tangent to the valid outer eyelid edge!
                V validPt = okB ? spB : spA;
                V dirEdge = okB ? (validPt - spM) : (spM - validPt);
                double edgeLen = std::sqrt(mag2(dirEdge));
                V uFit = (edgeLen > 1e-4) ? (dirEdge / edgeLen) : u;
                if (dot(uFit, u) < 0.0) uFit = uFit * -1.0;
                V nFit = computeStableNFit(uFit, nrm);
                double edgeBump = (std::max)(0.0, dot(validPt - spM, nFit));
                newPath[i] = spM + nFit * (surfOffset + (std::min)(edgeBump, 2.5));
                newUp[i]   = uFit;
                newHw[i]   = w;
                newOut[i]  = nFit;
                hitValid[i] = 1;
            } else if (okM) {
                V nFit = computeStableNFit(u, nrm);
                newPath[i] = spM + nFit * surfOffset;
                newUp[i]   = u;
                newHw[i]   = w;
                newOut[i]  = nFit;
                hitValid[i] = 1;
            } else {
                newPath[i] = c;
                newUp[i]   = u;
                newHw[i]   = w;
                newOut[i]  = nrm;
            }
        }
        // Smoothly bridge any socket-opening miss samples from their nearest valid skin-hit neighbors
        // using consistent unsnapped `rawPath` displacements so missed samples never plunge into skin!
        for (size_t i = 0; i < n; ++i) {
            if (hitValid[i]) continue;
            int iL = int(i) - 1;
            while (iL >= 0 && !hitValid[size_t(iL)]) --iL;
            int iR = int(i) + 1;
            while (iR < int(n) && !hitValid[size_t(iR)]) ++iR;
            V uCand = upD[i];
            if (iL >= 0 && iR < int(n)) {
                double t = double(int(i) - iL) / double(iR - iL);
                V offL = newPath[size_t(iL)] - rawPath[size_t(iL)];
                V offR = newPath[size_t(iR)] - rawPath[size_t(iR)];
                newPath[i] = rawPath[i] + mix(offL, offR, t);
                V nBlend = unit(mix(newOut[size_t(iL)], newOut[size_t(iR)], t));
                if (mag2(nBlend) > 1e-6) newOut[i] = nBlend;
                V uL = newUp[size_t(iL)];
                V uR = newUp[size_t(iR)];
                // Only linearly blend neighbor ups when they lie within the same <75 deg cone;
                // across wide (>90 deg) curved eyelid gaps (e.g. BoldMoeCrescent ~178 deg arch),
                // keep the smooth analytical radial upD[i] to prevent 180 deg ribbon twist!
                uCand = (dot(uL, uR) > 0.25) ? mix(uL, uR, t) : upD[i];
            } else if (iL >= 0) {
                newPath[i] = rawPath[i] + (newPath[size_t(iL)] - rawPath[size_t(iL)]);
                newOut[i] = newOut[size_t(iL)];
                V uL = newUp[size_t(iL)];
                double dAlign = dot(uL, upD[i]);
                uCand = (dAlign > 0.25) ? mix(upD[i], uL, smooth(0.25, 0.90, dAlign)) : upD[i];
            } else if (iR < int(n)) {
                newPath[i] = rawPath[i] + (newPath[size_t(iR)] - rawPath[size_t(iR)]);
                newOut[i] = newOut[size_t(iR)];
                V uR = newUp[size_t(iR)];
                double dAlign = dot(uR, upD[i]);
                uCand = (dAlign > 0.25) ? mix(upD[i], uR, smooth(0.25, 0.90, dAlign)) : upD[i];
            }
            V nCur = unit(newOut[i]);
            if (mag2(nCur) > 1e-12) newOut[i] = nCur;
            V uOrth = uCand - newOut[i] * dot(uCand, newOut[i]);
            if (mag2(uOrth) > 1e-10) {
                uOrth = unit(uOrth);
            } else {
                size_t iP = (i > 0) ? (i - 1) : 0;
                size_t iN = (std::min)(n - 1, i + 1);
                V tan = unit(rawPath[iN] - rawPath[iP]);
                if (mag2(tan) < 1e-12) tan = unit(path[iN] - path[iP]);
                uOrth = unit(cross(tan, newOut[i]));
                if (mag2(uOrth) < 1e-10) {
                    V ref = (std::abs(newOut[i].y) < 0.9) ? V{0.0, 1.0, 0.0} : V{1.0, 0.0, 0.0};
                    uOrth = unit(cross(ref, newOut[i]));
                }
            }
            const V& uRef = upD[i];
            if (mag2(uOrth) > 1e-10) {
                if (dot(uOrth, uRef) < 0.0) uOrth = uOrth * -1.0;
                newUp[i] = uOrth;
            }
        }
        // Smooth projection-displacement deltas (newPath - rawPath) + frame (newUp, newOut, newHw) unconditionally
        // so curved eyelid-margin polygon facets NEVER cause scalloped sawtooth edges, while preserving 100% of
        // the analytical curve's sharp wing tips and outer-canthus corners!
        for (int pass = 0; pass < 4; ++pass) {
            vector<V> smPath = newPath;
            vector<V> smUp   = newUp;
            vector<V> smOut  = newOut;
            vector<double> smHw = newHw;
            for (size_t i = 1; i + 1 < n; ++i) {
                V origPrev = rawPath[i] - rawPath[i - 1];
                V origNext = rawPath[i + 1] - rawPath[i];
                V curPrev  = newPath[i] - newPath[i - 1];
                V curNext  = newPath[i + 1] - newPath[i];
                V dPrev    = newPath[i - 1] - rawPath[i - 1];
                V dCur     = newPath[i]     - rawPath[i];
                V dNext    = newPath[i + 1] - rawPath[i + 1];
                V dAvg     = (dPrev + dNext) * 0.5;
                bool revSeg = (dot(curPrev, origPrev) <= 0.0) || (dot(curNext, origNext) <= 0.0);
                double wSm = revSeg ? 0.85 : 0.45;
                smPath[i] = rawPath[i] + mix(dCur, dAvg, wSm);
                V nAvg = unit(newOut[i - 1] + newOut[i + 1]);
                if (mag2(nAvg) > 1e-10 && dot(nAvg, newOut[i]) > 0.25) {
                    smOut[i] = unit(mix(newOut[i], nAvg, 0.40));
                }
                V uAvg = unit(newUp[i - 1] + newUp[i + 1]);
                if (mag2(uAvg) > 1e-10 && dot(uAvg, newUp[i]) > 0.25) {
                    V uBl = mix(newUp[i], uAvg, 0.40);
                    uBl = uBl - smOut[i] * dot(uBl, smOut[i]);
                    if (mag2(uBl) > 1e-10) smUp[i] = unit(uBl);
                }
                smHw[i] = mix(newHw[i], 0.5 * (newHw[i - 1] + newHw[i + 1]), 0.35);
            }
            newPath.swap(smPath);
            newUp.swap(smUp);
            newOut.swap(smOut);
            newHw.swap(smHw);
        }
        // Enforce post-fit 3x3 back-face clearance (with monotone outward envelope smoothing so local lid ridges
        // lift neighbors smoothly without jagged steps) & eyeball/cornea spherical clearance!
        // OPT-16: Evaluate each station cross-section ONCE (reusing Pass-1 cached hits & misses within spmTol)
        // and each interior mid-segment cross-section ONCE shared across stations (i, i+1) — eliminating all
        // duplicate neighbor/endpoint queries (<= 6n-3 worst-case, ~2n-3n typical vs 9n naive)!
        vector<double> pushNeedVec(n, 0.0);
        vector<V> cBackArr(n);
        for (size_t i = 0; i < n; ++i) {
            cBackArr[i] = newPath[i] - newOut[i] * ribbonHalfThick(i);
        }
        const double spmTol     = 0.06 * rShrink; // P2-9: tight hit reuse so smoothed shifts & curved mid-segments re-project freshly
        const double missSpmTol = 0.03 * rShrink; // P2-9: never reuse a cached socket-hole miss after smoothing shifts outward onto skin
        const double chkClear = skinClearMm + 0.16 * rShrink;
        const double maxPushCap = (std::max)(4.5 * rShrink, (ribbonThick + skinClearMm) * 2.5);
        constexpr std::array<double, 3> kSFracs{{-1.0, 0.0, 1.0}};

        auto queryCachedOrProject = [&](const V& q, size_t idxA, size_t idxB, size_t si, bool updateCache, V& outSp) -> bool {
            const size_t nCands = (idxA == idxB) ? 1 : 2;
            const size_t cands[2] = {idxA, idxB};
            for (size_t cIdx = 0; cIdx < nCands; ++cIdx) {
                const size_t ci = cands[cIdx];
                for (size_t k = 0; k < 3; ++k) {
                    const size_t slot = (k == 0) ? si : ((k == 1) ? (si == 1 ? 0 : 1) : (si == 1 ? 2 : (2 - si)));
                    const std::uint8_t st = cachedOk[ci][slot];
                    if (st == 0) continue;
                    const double tol = (st == 1) ? spmTol : missSpmTol;
                    if (std::hypot(q.x - cachedQ[ci][slot].x, q.y - cachedQ[ci][slot].y) <= tol) {
                        if (st == 1) {
                            outSp = cachedSp[ci][slot];
                            return true;
                        }
                        return false; // Cached socket-hole / out-of-range miss
                    }
                }
            }
            V sp = p.surfaceProject(q.x, q.y, 0.0);
            const bool ok = std::isfinite(sp.x) && std::isfinite(sp.y) && std::isfinite(sp.z) &&
                            !isInsideSocketHole(q, sp) &&
                            std::hypot(sp.x - q.x, sp.y - q.y) <= maxSurfDriftForPt(q);
            if (updateCache) {
                cachedQ[idxA][si]  = q;
                cachedSp[idxA][si] = sp;
                cachedOk[idxA][si] = ok ? 1 : 2;
            }
            if (ok) outSp = sp;
            return ok;
        };

        // 1. Station cross-sections (i = 0..n-1; evaluate center si=1 first so hair-thin tips reuse fresh center within spmTol!)
        for (size_t i = 0; i < n; ++i) {
            for (size_t si : {size_t(1), size_t(0), size_t(2)}) {
                const V q = cBackArr[i] + newUp[i] * (kSFracs[si] * newHw[i]);
                V spChk0{};
                if (queryCachedOrProject(q, i, i, si, true, spChk0)) {
                    const V spChk = spChk0 + newOut[i] * chkClear;
                    const double deficit = dot(spChk - q, newOut[i]);
                    if (deficit > pushNeedVec[i] && deficit < maxPushCap) pushNeedVec[i] = deficit;
                }
            }
        }
        // 2. Shared interior mid-segment cross-sections (evaluated ONCE per segment, applied to both i and i+1)
        for (size_t i = 0; i + 1 < n; ++i) {
            const V midBack = (cBackArr[i] + cBackArr[i + 1]) * 0.5;
            const V midUpHw = (newUp[i] * newHw[i] + newUp[i + 1] * newHw[i + 1]) * 0.5;
            V midCtrQ{}, midCtrSp{};
            std::uint8_t midCtrSt = 0;
            for (size_t si : {size_t(1), size_t(0), size_t(2)}) {
                const V q = midBack + midUpHw * kSFracs[si];
                V spChk0{};
                bool hit = false;
                if (si != 1 && midCtrSt != 0 &&
                    std::hypot(q.x - midCtrQ.x, q.y - midCtrQ.y) <= ((midCtrSt == 1) ? spmTol : missSpmTol)) {
                    hit = (midCtrSt == 1);
                    spChk0 = midCtrSp;
                } else {
                    hit = queryCachedOrProject(q, i, i + 1, si, false, spChk0);
                    if (si == 1) {
                        midCtrQ = q;
                        midCtrSp = spChk0;
                        midCtrSt = hit ? 1 : 2;
                    }
                }
                if (hit) {
                    const double def0 = dot((spChk0 + newOut[i] * chkClear) - q, newOut[i]);
                    if (def0 > pushNeedVec[i] && def0 < maxPushCap) pushNeedVec[i] = def0;
                    const double def1 = dot((spChk0 + newOut[i + 1] * chkClear) - q, newOut[i + 1]);
                    if (def1 > pushNeedVec[i + 1] && def1 < maxPushCap) pushNeedVec[i + 1] = def1;
                }
            }
        }
        ribbonSnapMemo.clear();
        vector<double> pushVec(n, 0.0);
        for (size_t i = 0; i < n; ++i) {
            pushVec[i] = (pushNeedVec[i] > 0.0) ? (pushNeedVec[i] + 0.06 * rShrink) : 0.0;
        }
        for (int pass = 0; pass < 2; ++pass) {
            vector<double> smP = pushVec;
            for (size_t i = 1; i + 1 < n; ++i) {
                double nbr = 0.5 * (pushVec[i - 1] + pushVec[i + 1]);
                smP[i] = (std::max)(pushVec[i], nbr * 0.85);
            }
            pushVec.swap(smP);
        }
        for (size_t i = 0; i < n; ++i) {
            double hti = ribbonHalfThick(i);
            if (pushVec[i] > 0.0) newPath[i] += newOut[i] * pushVec[i];
            double rOrig = std::sqrt(mag2(rawPath[i] - eye));
            if (rOrig < p.eyeballRadius * 1.28) {
                const double eyeOuterR = p.eyeballRadius
                    + (p.buildCorneaShell ? (p.corneaLimbusGapMm + p.corneaApexBulgeMm) : 0.0)
                    + (p.buildEyeShadowOverlay ? (std::max)(0.06, p.eyeShadowClearMm) : 0.0);
                const double minEyeSurfR = eyeOuterR + 0.36 * rScale;
                for (int iter = 0; iter < 2; ++iter) {
                    double maxDef = 0.0;
                    V worstDir{};
                    for (double sN : {-1.0, 1.0}) {
                        for (double sU : {-1.0, 0.0, 1.0}) {
                            V corner = newPath[i] + newOut[i] * (sN * hti) + newUp[i] * (sU * newHw[i]);
                            V relC = corner - eye;
                            double dC = std::sqrt((std::max)(1e-6, mag2(relC)));
                            if (dC < minEyeSurfR && (minEyeSurfR - dC) > maxDef) {
                                maxDef = minEyeSurfR - dC;
                                worstDir = relC * (1.0 / dC);
                            }
                        }
                    }
                    if (maxDef <= 0.0) break;
                    newPath[i] += worstDir * (maxDef + 0.05 * rShrink);
                }
            }
        }
        path.swap(newPath);
        upD.swap(newUp);
        hw.swap(newHw);
        outN.swap(newOut);
    };

    // 1. Style-aware anime & semi-realistic upper lash arch + fully parameterized outer wing
    const bool hasWing         = (p.lashWingLenMm > 0.1);
    const bool isMoeCrescent   = (p.lashStyle == LashStyle::BoldMoeCrescent);
    const bool isSleekCatEye   = (p.lashStyle == LashStyle::SleekCatEye);
    const bool isIdolGraphic   = (p.lashStyle == LashStyle::IdolGraphicArch);
    const bool isDramaticWing  = (p.lashStyle == LashStyle::DramaticDoubleWing);
    const bool isFeatheredLay  = (p.lashStyle == LashStyle::FeatheredLayered);
    const bool isCurledFringe  = (p.lashStyle == LashStyle::CurledRealisticFringe);
    const bool isIntegratedWedge = (isMoeCrescent || isSleekCatEye || isIdolGraphic || isDramaticWing);
    const double eyeScale = std::clamp(p.eyeHalfW / 16.8, 0.20, 2.15);
    const double outerPhi = (p.lashOuterStopPhiDeg > 0.0)
        ? rad(std::clamp(p.lashOuterStopPhiDeg, 0.5, 26.0))
        : (isMoeCrescent ? rad(9.0)
            : (isIdolGraphic ? rad(6.0)
                : (isDramaticWing ? rad(5.0)
                    : (isSleekCatEye ? rad(4.0) : 0.0))));
    // Resolve unlocked lash wing/taper knobs (NaN = smart style-appropriate auto default)
    const double wingPitchDeg = std::isfinite(p.lashWingPitchDeg)
        ? std::clamp(p.lashWingPitchDeg, -20.0, 40.0)
        : (isSleekCatEye ? 5.5
            : (isIdolGraphic ? 8.0
                : (isDramaticWing ? 9.0
                    : (isFeatheredLay ? -2.5
                        : (isMoeCrescent ? 12.0
                            : (p.lashStyle == LashStyle::DelicateNatural ? 6.0 : 10.0))))));
    const double wingCurveK = std::isfinite(p.lashWingCurve)
        ? std::clamp(p.lashWingCurve, -0.35, 0.45)
        : (isSleekCatEye ? 0.04
            : (isIdolGraphic ? 0.06
                : (isDramaticWing ? 0.08
                    : (isFeatheredLay ? -0.05
                        : (p.lashStyle == LashStyle::DelicateNatural ? 0.06 : 0.10)))));
    const double wingWrapK = std::clamp(p.lashWingWrapFactor, 0.0, 1.35);
    const double innerFracCfg = std::isfinite(p.lashInnerThickFrac)
        ? std::clamp(p.lashInnerThickFrac, 0.06, 0.55)
        : (isIdolGraphic ? 0.22
            : (isDramaticWing ? 0.18
                : (isIntegratedWedge ? 0.16
                    : (p.lashStyle == LashStyle::DelicateNatural ? 0.22 : 0.28))));
    const double peakPosCfg = std::isfinite(p.lashPeakPosFrac)
        ? std::clamp(p.lashPeakPosFrac, 0.35, 0.90)
        : (isIdolGraphic ? 0.68
            : (isDramaticWing ? 0.78
                : (isSleekCatEye ? 0.76
                    : (isMoeCrescent ? 0.78 : 0.62))));
    const double curlOutCfg = std::isfinite(p.lashCurlOutMm)
        ? std::clamp(p.lashCurlOutMm, 0.0, 6.0 * (std::max)(1.0, rScale))
        : (isCurledFringe ? (2.8 * rScale) : 0.0);
    // Recorded fitted upper lash ribbon samples so outerLashFeathers / accent bands / custom tufts seat cleanly
    vector<V> upperFittedPath, upperFittedUpD, upperFittedOutN;
    vector<double> upperFittedHw;
    double upperLidEndT = hasWing ? 0.78 : 1.0;
    double upperPhiStart = isIntegratedWedge ? (pi * 0.968) : (pi * 0.96);
    double upperPhiEnd   = (isSleekCatEye || isDramaticWing) ? rad(-2.5)
                         : ((isMoeCrescent || isIdolGraphic) ? rad(-4.5) : outerPhi);
    {
        const bool isNatural = (p.lashStyle == LashStyle::DelicateNatural || isCurledFringe);
        const int nPts = isIntegratedWedge ? 48 : (hasWing ? 30 : 24);
        const double lidEndT = upperLidEndT;
        const double rawDepth = std::clamp(p.lashBladeDepthMm, 0.30 * rShrink, 2.60 * (std::max)(1.0, rScale));
        const double fwdVisor = (p.lashForwardProjMm > 0.0)
            ? std::clamp(p.lashForwardProjMm, 0.0, 1.80 * (std::max)(1.0, rScale))
            : (isMoeCrescent ? (0.60 * rShrink) : 0.0);
        const double baseDepth = isMoeCrescent ? (std::max)(rawDepth, 1.25 * rShrink)
                               : ((isSleekCatEye || isIdolGraphic || isDramaticWing)
                                   ? std::clamp(rawDepth * 0.85, 0.35 * rShrink, 1.45 * (std::max)(1.0, rScale)) : rawDepth);
        const double upperThick = isNatural
            ? std::clamp(rawDepth * 0.78, 0.30 * rShrink, 0.90 * (std::max)(1.0, rScale))
            : std::clamp(baseDepth + fwdVisor, 0.30 * rShrink, 2.60 * (std::max)(1.0, rScale));
        const double upperSkinClear = ((isSleekCatEye || isIdolGraphic || isDramaticWing) ? 0.48 : 0.54) * rShrink;
        const double effWingLen = isNatural ? (p.lashWingLenMm * 0.65) : p.lashWingLenMm;
        const double endTaper = std::isfinite(p.lashTipEndTaper)
            ? std::clamp(p.lashTipEndTaper, 0.06, 0.55)
            : ((isSleekCatEye || isIdolGraphic || isDramaticWing) ? 0.14 : (isMoeCrescent ? 0.22 : 0.24));

        vector<V> rawPath, path, upD, outN, wedgeOutDirs, upHints;
        vector<double> hw;
        rawPath.reserve(size_t(nPts)); path.reserve(size_t(nPts)); upD.reserve(size_t(nPts)); hw.reserve(size_t(nPts)); outN.reserve(size_t(nPts));
        if (isIntegratedWedge) wedgeOutDirs.reserve(size_t(nPts));
        else upHints.reserve(size_t(nPts));
        V baseUp{-sign * st, ct, 0.0};

        if (isIntegratedWedge) {
            const double phiStart = upperPhiStart;
            const double phiEnd   = upperPhiEnd;
            const double sPeak    = std::clamp((phiStart - outerPhi) / (std::max)(1e-4, phiStart - phiEnd), 0.65, 0.93);
            const double outerCantRad = rad(p.eyeCantDeg + std::clamp(p.outerCanthusWrapDeg, 0.0, 24.0) * 0.85);
            const double wpRad = rad(wingPitchDeg + p.eyeTiltDeg * 0.35);
            const V wingDir3D = unit(V{
                sign * std::cos(wpRad) * std::cos(outerCantRad),
                std::sin(wpRad),
                -std::cos(wpRad) * std::sin(outerCantRad) * wingWrapK
            });

            for (int i = 0; i < nPts; ++i) {
                double s = double(i) / double(nPts - 1);
                double phi = mix(phiStart, phiEnd, s);
                double taperIn  = mix(endTaper, 1.0, smooth(0.0, 0.14, s));
                double taperOut = mix(1.0, endTaper, smooth(0.76, 1.0, s));
                double hti = (upperThick * 0.5) * (std::min)(taperIn, taperOut);
                V pInner = evalCantLidRim(p, eye, sign, phi, lidStandOff, 0.02);
                double effCantPhi = rad(p.eyeCantDeg + std::clamp(p.outerCanthusWrapDeg, 0.0, 24.0) * smooth(-0.35, 1.0, std::cos(phi)));
                V radOut = unit(V{sign * std::cos(phi) * std::cos(effCantPhi), std::sin(phi), -std::cos(phi) * std::sin(effCantPhi)});
                if (mag2(radOut) < 1e-6) radOut = baseUp;

                const double peakBoost = isIdolGraphic ? 0.34 : (isDramaticWing ? 0.30 : (isSleekCatEye ? 0.24 : 0.18));
                const double peakSpread = isIdolGraphic ? 0.23 : 0.19;
                double archEnv = mix(innerFracCfg, 1.00, std::pow(smooth(0.0, 0.18, s), 0.68))
                               + peakBoost * gauss((s - peakPosCfg) / peakSpread, 1.0);
                archEnv *= mix(1.0, (isSleekCatEye || isDramaticWing) ? 0.14 : 0.26, smooth((std::min)(0.95, sPeak + 0.02), 1.0, s));
                double baseW = p.lashThicknessMm * archEnv;

                double wingW = 0.0;
                double wingBlend = 0.0;
                if (hasWing) {
                    const double riseSpan = isDramaticWing ? 0.24 : ((isSleekCatEye || isIdolGraphic) ? 0.20 : 0.15);
                    const double risePow  = isDramaticWing ? 1.65 : ((isSleekCatEye || isIdolGraphic) ? 1.85 : 2.20);
                    const double fallPow  = isDramaticWing ? 0.58 : ((isSleekCatEye || isIdolGraphic) ? 0.65 : 0.78);
                    if (s <= sPeak) {
                        double uRise = smooth((std::max)(0.0, sPeak - riseSpan), sPeak, s);
                        wingW = effWingLen * std::pow(uRise, risePow);
                        wingBlend = std::pow(uRise, isDramaticWing ? 1.25 : 1.38);
                    } else {
                        double uFall = 1.0 - smooth(sPeak, 1.0, s);
                        wingW = effWingLen * std::pow(uFall, fallPow);
                        wingBlend = std::pow(uFall, 0.72);
                    }
                }

                const double blendAmt = (isSleekCatEye || isDramaticWing) ? 0.92 : (isIdolGraphic ? 0.86 : 0.78);
                V outDir = unit(mix(radOut, wingDir3D, wingBlend * blendAmt));
                double totalW = baseW + wingW;
                V pt = pInner + outDir * (0.48 * totalW);
                if ((isSleekCatEye || isIdolGraphic || isDramaticWing) && hasWing && wingBlend > 0.05) {
                    pt.y += effWingLen * wingCurveK * wingBlend * 0.35;
                }
                double halfW = totalW * 0.50;
                auto snapped = snapWideWithNormal(pt, outDir, halfW, hti, upperSkinClear);
                rawPath.push_back(pt);
                path.push_back(snapped.first);
                hw.push_back(halfW);
                outN.push_back(snapped.second);
                wedgeOutDirs.push_back(outDir);
            }
        } else {
            // ClassicWinged / DelicateNatural: wing direction strictly obeys `lashWingPitchDeg` & `lashWingCurve`
            // (zero forced +31 deg upturned fishhook; clean horizontal or subtly lifted cat-eye wings!)
            V rimOuter = evalCantLidRim(p, eye, sign, outerPhi, lidStandOff + (p.surfaceProject ? 0.0 : 0.28), 0.40);
            const double outerCantRad = rad(p.eyeCantDeg + std::clamp(p.outerCanthusWrapDeg, 0.0, 24.0) * 0.85);
            const double wpRad = rad(wingPitchDeg + p.eyeTiltDeg * 0.35);
            V wingTan = unit(V{
                sign * std::cos(wpRad) * std::cos(outerCantRad),
                std::sin(wpRad),
                -std::cos(wpRad) * std::sin(outerCantRad) * wingWrapK
            });
            const double baseFrac     = innerFracCfg;
            const double ampFrac      = isNatural ? 0.46 : 0.72;
            const double wingRootFrac = isNatural ? 0.56 : 0.76;
            const double endFrac      = hasWing ? wingRootFrac : baseFrac;
            const double outerEndThick = p.lashThicknessMm * endFrac;
            V wingStartPt = rimOuter;
            if (p.surfaceProject) {
                V outerRad = unit(V{std::cos(outerPhi) * sign, std::sin(outerPhi), 0.0});
                if (mag2(outerRad) > 1e-6) wingStartPt += outerRad * (0.40 * outerEndThick);
            }
            V wingUpHint = unit(cross(gazeN, wingTan));
            if (mag2(wingUpHint) < 1e-12) wingUpHint = baseUp;
            else if (dot(wingUpHint, baseUp) < 0.0) wingUpHint = wingUpHint * -1.0;

            for (int i = 0; i < nPts; ++i) {
                double t = double(i) / double(nPts - 1);
                double taperIn  = mix(endTaper, 1.0, smooth(0.0, 0.14, t));
                double taperOut = mix(1.0, endTaper, smooth(0.76, 1.0, t));
                double hti = (upperThick * 0.5) * (std::min)(taperIn, taperOut);
                V pt;
                V upHint = baseUp;
                double thick;
                if (!hasWing || t <= lidEndT) {
                    double s = t / lidEndT;
                    double phi = mix(pi * 0.96, outerPhi, s);
                    double rimExtra = p.surfaceProject ? 0.0 : (0.28 * smooth(0.55, 1.0, s));
                    pt = evalCantLidRim(p, eye, sign, phi, lidStandOff + rimExtra, 0.40);
                    V radOut = unit(V{std::cos(phi) * sign, std::sin(phi), 0.0});
                    if (mag2(radOut) > 1e-6) upHint = unit(mix(baseUp, radOut, 0.65));
                    double baseline = mix(baseFrac, endFrac, smooth(0.42, 1.0, s));
                    double peakPow = std::clamp(std::log(0.5) / std::log(std::clamp(peakPosCfg, 0.35, 0.90)), 0.45, 2.2);
                    thick = p.lashThicknessMm * (baseline + ampFrac * std::sin(pi * std::pow(s, peakPow)));
                    if (p.surfaceProject && mag2(radOut) > 1e-6) {
                        pt += radOut * (0.40 * thick);
                    }
                } else {
                    double wt = (t - lidEndT) / (1.0 - lidEndT);
                    pt = wingStartPt + wingTan * (effWingLen * wt);
                    upHint = wingUpHint;
                    pt.y += effWingLen * (wingCurveK * wt * wt);
                    thick = p.lashThicknessMm * mix(wingRootFrac, 0.09, std::pow(wt, 0.82));
                }
                double halfW = thick * 0.50;
                auto snapped = snapWideWithNormal(pt, upHint, halfW, hti, upperSkinClear);
                rawPath.push_back(pt);
                path.push_back(snapped.first);
                hw.push_back(halfW);
                outN.push_back(snapped.second);
                upHints.push_back(upHint);
            }
        }
        if (isIntegratedWedge) {
            for (int i = 0; i < nPts; ++i) {
                const V& od = wedgeOutDirs[size_t(i)];
                const V& on = outN[size_t(i)];
                V u = unit(od - on * dot(od, on));
                if (mag2(u) < 1e-12) u = (i > 0) ? upD[size_t(i - 1)] : baseUp;
                else if (i > 0 && dot(u, upD[size_t(i - 1)]) < -0.25) u = u * -1.0;
                upD.push_back(u);
            }
        } else {
            const V initRefUp = (!upHints.empty() && mag2(upHints[0]) > 1e-12) ? upHints[0] : baseUp;
            for (int i = 0; i < nPts; ++i) {
                V tan = path[size_t((std::min)(nPts - 1, i + 1))] - path[size_t((std::max)(0, i - 1))];
                V u = unit(cross(outN[size_t(i)], tan));
                const V refUp = (i > 0) ? upD[size_t(i - 1)] : initRefUp;
                if (mag2(u) < 1e-12) u = refUp;
                else if (dot(u, refUp) < 0.0) u = u * -1.0;
                upD.push_back(u);
            }
        }
        fitRibbonToSurface(rawPath, path, upD, hw, outN, upperThick, endTaper, upperSkinClear);
        addCurvedRibbon(lashOut, path, upD, hw, outN, upperThick, mirrored, GroupUpperLash, endTaper, p.lashBladeWedgeProfile);
        upperFittedPath = std::move(path);
        upperFittedUpD  = std::move(upD);
        upperFittedOutN = std::move(outN);
        upperFittedHw   = std::move(hw);
    }

    auto orthogonalizeUp = [&](const vector<V>& path, const vector<V>& outN, vector<V>& upD) {
        const size_t n = path.size();
        if (n < 2) return;
        for (size_t i = 0; i < n; ++i) {
            V tan = unit(path[(std::min)(n - 1, i + 1)] - path[i > 0 ? i - 1 : 0]);
            if (mag2(tan) < 1e-12) continue;
            V uOrth = unit(cross(outN[i], tan));
            if (mag2(uOrth) < 1e-12) continue;
            const V refUp = (i > 0) ? upD[i - 1] : upD[i];
            if (dot(uOrth, refUp) < 0.0) uOrth = uOrth * -1.0;
            upD[i] = uOrth;
        }
    };

    // Helper: sample exact point, up-direction, outward normal, and half-width along fitted upper lash at angle phi
    auto sampleUpperLashAtPhi = [&](double phi, V& outC, V& outU, V& outN, double& outHw) -> bool {
        if (upperFittedPath.size() < 2 || upperFittedUpD.size() != upperFittedPath.size() ||
            upperFittedOutN.size() != upperFittedPath.size() || upperFittedHw.size() != upperFittedPath.size()) {
            return false;
        }
        if (phi < -0.5 * pi) phi += 2.0 * pi;
        double sPhi = sat((upperPhiStart - phi) / (std::max)(1e-4, upperPhiStart - upperPhiEnd));
        double tSample = isIntegratedWedge ? sPhi : (sPhi * upperLidEndT);
        double fIdx = sat(tSample) * double(upperFittedPath.size() - 1);
        size_t i0 = (std::min)(upperFittedPath.size() - 2, size_t(fIdx));
        double frac = fIdx - double(i0);
        outC  = mix(upperFittedPath[i0], upperFittedPath[i0 + 1], frac);
        outU  = unit(mix(upperFittedUpD[i0], upperFittedUpD[i0 + 1], frac));
        outN  = unit(mix(upperFittedOutN[i0], upperFittedOutN[i0 + 1], frac));
        outHw = mix(upperFittedHw[i0], upperFittedHw[i0 + 1], frac);
        return true;
    };

    // Helper: emit a sculpted triangular or feathered 3D lash tuft (supports flush skin-fit OR +Z curled 3D projection!)
    auto emitSculptedTuft = [&](
        V anchor, V rootNormal, double angleDeg, double lenMm, double rootHalfW, double tipFrac,
        double curveK, double curlMm, double thickMm, double cantDegLocal, int groupId,
        bool anchorPreSnapped = false
    ) {
        if (lenMm <= 0.25 * rShrink || rootHalfW <= 0.04 * rShrink) return;
        const double ang = rad(angleDeg);
        const double fCant = rad(cantDegLocal);
        const double hti = (std::max)(0.12 * rShrink, thickMm * 0.5);
        const double tuftSkinClear = 0.46 * rShrink;
        const double minTipHw = (std::max)(0.08 * rShrink, rootHalfW * std::clamp(tipFrac, 0.10, 0.65));
        if (p.surfaceProject && curlMm > 0.08 && !anchorPreSnapped) {
            auto snappedRoot = snapWithNormal(anchor, hti, tuftSkinClear);
            anchor = snappedRoot.first;
            if (mag2(snappedRoot.second) > 1e-12) rootNormal = snappedRoot.second;
        }
        V dirBase = unit(V{
            sign * std::cos(ang) * std::cos(fCant),
            std::sin(ang),
            -std::cos(ang) * std::sin(fCant) * wingWrapK
        });
        V upHint{-sign * std::sin(ang), std::cos(ang), 0.0};
        vector<V> rawPath, path, upD, outN;
        vector<double> hw;
        const int nK = 5;
        const double eyeOuterR = p.eyeballRadius
            + (p.buildCorneaShell ? (p.corneaLimbusGapMm + p.corneaApexBulgeMm) : 0.0)
            + (p.buildEyeShadowOverlay ? (std::max)(0.06, p.eyeShadowClearMm) : 0.0) + 0.38 * rScale;
        const double curlYScale = (groupId == GroupLowerLash || std::sin(ang) < -0.15) ? -0.35 : 1.0;
        for (int k = 0; k < nK; ++k) {
            double t = double(k) / double(nK - 1);
            V fp = anchor + dirBase * (lenMm * t);
            fp.y += lenMm * (curveK * t * t);
            double curHw = mix(rootHalfW, minTipHw, std::pow(t, 0.88));
            if (curlMm > 0.08) {
                // Free-projecting 3D curled lash blade: projects outward along rootNormal and curls smoothly!
                double curlZ = curlMm * std::sin(pi * 0.55 * t);
                double curlY = curlMm * 0.42 * (t * t) * curlYScale;
                fp += rootNormal * curlZ;
                fp.y += curlY;
                V rel = fp - eye;
                double dR = std::sqrt((std::max)(1e-6, mag2(rel)));
                if (dR < eyeOuterR) fp = eye + rel * (eyeOuterR / dR);
                rawPath.push_back(fp);
                path.push_back(fp);
                upD.push_back(upHint);
                hw.push_back(curHw);
                outN.push_back(rootNormal);
            } else {
                auto snapped = snapWideWithNormal(fp, upHint, curHw, hti * mix(1.0, 0.24, t), tuftSkinClear);
                rawPath.push_back(fp);
                path.push_back(snapped.first);
                upD.push_back(upHint);
                hw.push_back(curHw);
                outN.push_back(snapped.second);
            }
        }
        if (curlMm <= 0.08) {
            fitRibbonToSurface(rawPath, path, upD, hw, outN, thickMm, 0.24, tuftSkinClear);
            orthogonalizeUp(path, outN, upD);
        } else {
            // Singularity-free orthonormal ribbon frame for 3D forward-curled lashes (zero twist or collapse!)
            for (size_t i = 0; i < path.size(); ++i) {
                V tan = unit(path[(std::min)(path.size() - 1, i + 1)] - path[i > 0 ? i - 1 : 0]);
                if (mag2(tan) < 1e-12) continue;
                V uRef = (i > 0) ? upD[i - 1] : upHint;
                V uAxis = uRef - tan * dot(uRef, tan);
                if (mag2(uAxis) < 1e-8) {
                    V fallback = (std::abs(tan.x) < 0.85) ? V{1.0, 0.0, 0.0} : V{0.0, 1.0, 0.0};
                    uAxis = cross(tan, fallback);
                }
                uAxis = unit(uAxis);
                if (i > 0 && dot(uAxis, upD[i - 1]) < 0.0) uAxis = uAxis * -1.0;
                V nAxis = unit(cross(tan, uAxis));
                if (dot(nAxis, rootNormal) < 0.0) nAxis = nAxis * -1.0;
                upD[i] = uAxis;
                outN[i] = nAxis;
            }
            // Enforce 4-corner (+ face-center) eyeOuterR clearance along k = 0..nK-1 so back-face corners never clip eye/cornea!
            const double htRibbon = (std::max)(0.04, thickMm * 0.5);
            for (size_t i = 0; i < path.size(); ++i) {
                double tv = (path.size() > 1) ? (double(i) / double(path.size() - 1)) : 0.5;
                double tIn  = mix(0.24, 1.0, smooth(0.0, 0.14, tv));
                double tOut = mix(1.0, 0.24, smooth(0.76, 1.0, tv));
                double htiK = (std::max)(0.04, htRibbon * (std::min)(tIn, tOut));
                double hwK  = (std::max)(0.04, hw[i]);
                for (int iter = 0; iter < 2; ++iter) {
                    double maxDef = 0.0;
                    V worstDir{};
                    for (double sN : {-1.0, 1.0}) {
                        for (double sU : {-1.0, 0.0, 1.0}) {
                            V corner = path[i] + outN[i] * (sN * htiK) + upD[i] * (sU * hwK);
                            V relC = corner - eye;
                            double dC = std::sqrt((std::max)(1e-6, mag2(relC)));
                            if (dC < eyeOuterR && (eyeOuterR - dC) > maxDef) {
                                maxDef = eyeOuterR - dC;
                                worstDir = relC * (1.0 / dC);
                            }
                        }
                    }
                    if (maxDef <= 0.0) break;
                    path[i] += worstDir * (maxDef + 0.02 * rShrink);
                }
            }
        }
        addCurvedRibbon(lashOut, path, upD, hw, outN, thickMm, mirrored, groupId, 0.24, false);
    };

    // 1b. Optional stepped 2nd upper lash accent / layered highlight band (auto on FeatheredLayered; toggleable on ANY style!)
    const bool buildAccentBand = (p.lashUpperAccentBand > 0) || (p.lashUpperAccentBand < 0 && isFeatheredLay);
    if (buildAccentBand) {
        const int nAcc = 28;
        const double accThick = 0.34 * rShrink;
        const double accHti = accThick * 0.5;
        const double accOff = std::clamp(std::isfinite(p.lashAccentBandOffsetMm) ? p.lashAccentBandOffsetMm : (1.15 * rShrink), 0.35 * rShrink, 3.2 * (std::max)(1.0, rScale));
        const double accW   = std::clamp(std::isfinite(p.lashAccentBandWidthMm) ? p.lashAccentBandWidthMm : (0.72 * rShrink), 0.22 * rShrink, 1.8 * (std::max)(1.0, rScale));
        const double accSkinClear = 0.42 * rShrink;
        V aUp{-sign * st, ct, 0.0};
        vector<V> rawPath, path, upD, outN;
        vector<double> hw;
        for (int i = 0; i < nAcc; ++i) {
            double s = double(i) / double(nAcc - 1);
            double phi = mix(pi * 0.84, rad(10.0), s);
            V cL{}, uL{}, nL{};
            double hwL = 0.0;
            V base{};
            if (sampleUpperLashAtPhi(phi, cL, uL, nL, hwL)) {
                base = cL + uL * (hwL * 0.85 + accOff * (0.65 + 0.35 * std::sin(pi * s)));
            } else {
                base = evalCantLidRim(p, eye, sign, phi, lidStandOff, 0.4 * rShrink);
                base.y += p.lashThicknessMm + accOff;
            }
            double curHw = (accW * 0.5) * (0.28 + 0.72 * std::sin(pi * std::pow(s, 0.85)));
            auto snapped = snapWideWithNormal(base, aUp, curHw, accHti * ((i == 0 || i == nAcc - 1) ? 0.25 : 1.0), accSkinClear);
            rawPath.push_back(base);
            path.push_back(snapped.first);
            upD.push_back(aUp);
            hw.push_back(curHw);
            outN.push_back(snapped.second);
        }
        orthogonalizeUp(path, outN, upD);
        fitRibbonToSurface(rawPath, path, upD, hw, outN, accThick, 0.25, accSkinClear);
        addCurvedRibbon(lashOut, path, upD, hw, outN, accThick, mirrored, GroupUpperLash, 0.25, false);
    }

    // 1c. 3D Forward-and-Upward Curled Fanned Upper Eyelash Fringe (CurledRealisticFringe style!)
    if (isCurledFringe) {
        const int nFringe = 11;
        const double fCurl = (std::max)(1.8 * rShrink, curlOutCfg);
        for (int k = 0; k < nFringe; ++k) {
            double frac = double(k) / double(nFringe - 1);
            double phi = mix(pi * 0.84, rad(6.0), frac);
            V cL{}, uL{}, nL{};
            double hwL = 0.0;
            V anc{};
            V rN = gazeN;
            bool ancPreSnapped = false;
            if (sampleUpperLashAtPhi(phi, cL, uL, nL, hwL)) {
                anc = cL + uL * (hwL * 0.45);
                rN = nL;
                ancPreSnapped = true;
            } else {
                anc = evalCantLidRim(p, eye, sign, phi, lidStandOff, 0.15 * rShrink);
            }
            // Natural human/semi-realistic lash fan: shorter inner lashes fanning to longer swept outer lashes
            double len = (2.6 + 2.8 * std::sin(pi * std::pow(frac, 0.72)) + 1.4 * smooth(0.55, 1.0, frac)) * std::pow(eyeScale, 0.45);
            double angDeg = mix(108.0, 26.0, frac);
            double rootHw = (0.36 + 0.18 * smooth(0.35, 0.90, frac)) * std::pow(eyeScale, 0.35);
            double cantLoc = p.eyeCantDeg + std::clamp(p.outerCanthusWrapDeg, 0.0, 24.0) * smooth(0.2, 1.0, frac);
            emitSculptedTuft(anc, rN, angDeg, len, rootHw, 0.22, 0.14, fCurl * (0.65 + 0.35 * frac), 0.34 * rShrink, cantLoc, GroupUpperLash, ancPreSnapped);
        }
    }

    // 2. Parameterized outer lash feathers / wide-root graphic spikes (0..3; zero hardcoded vertical antennae!)
    int nFeathers = hasWing ? std::clamp(p.outerLashFeathers, 0, 3) : 0;
    const bool triFeathers = (p.lashFeatherTriangular > 0)
        || (p.lashFeatherTriangular < 0 && (isIdolGraphic || isDramaticWing));
    const double fBaseAngDeg = std::isfinite(p.lashFeatherAngleDeg)
        ? std::clamp(p.lashFeatherAngleDeg, -15.0, 55.0)
        : (isIdolGraphic ? 24.0
            : (isDramaticWing ? 28.0
                : (isFeatheredLay ? 22.0
                    : (isSleekCatEye ? (wingPitchDeg + 4.0) : (wingPitchDeg + 6.0)))));
    const double fSpreadDeg = std::isfinite(p.lashFeatherSpreadDeg)
        ? std::clamp(p.lashFeatherSpreadDeg, 2.0, 20.0)
        : (isDramaticWing ? 11.0 : (isFeatheredLay ? 9.0 : 6.5));
    const double fStartPhiDeg = std::isfinite(p.lashFeatherStartPhiDeg)
        ? std::clamp(p.lashFeatherStartPhiDeg, 0.0, 38.0)
        : (isFeatheredLay ? 26.0 : (isDramaticWing ? 22.0 : (isIdolGraphic ? 18.0 : (isSleekCatEye ? 9.0 : 12.0))));
    const double fLenFrac = std::isfinite(p.lashFeatherLenFrac)
        ? std::clamp(p.lashFeatherLenFrac, 0.15, 0.85)
        : (isIdolGraphic ? 0.50 : (isDramaticWing ? 0.45 : (isFeatheredLay ? 0.44 : 0.36)));
    const double fCurveK = std::isfinite(p.lashFeatherCurve)
        ? std::clamp(p.lashFeatherCurve, -0.20, 0.30)
        : 0.05;
    for (int fi = 0; fi < nFeathers; ++fi) {
        double fRatio = (nFeathers == 1) ? 0.5 : (double(fi) / double(nFeathers - 1));
        double phiBase = outerPhi + rad(mix(fStartPhiDeg, (std::max)(2.0, fStartPhiDeg * 0.38), fRatio));
        V anchor{};
        V rN = gazeN;
        V cL{}, uL{}, nL{};
        double hwL = 0.0;
        bool ancPreSnapped = false;
        if (sampleUpperLashAtPhi(phiBase, cL, uL, nL, hwL)) {
            anchor = cL + uL * (hwL * (triFeathers ? 0.24 : 0.68));
            rN = nL;
            ancPreSnapped = true;
        } else {
            double rimOutShift = isIntegratedWedge ? (0.85 * p.lashThicknessMm) : (0.45 * rShrink + 0.65 * p.lashThicknessMm);
            anchor = evalCantLidRim(p, eye, sign, phiBase, lidStandOff + (p.surfaceProject ? 0.0 : (0.24 * rShrink)), rimOutShift);
        }
        double fLen = std::clamp(p.lashWingLenMm * (fLenFrac - 0.05 * fi), 1.4 * rScale, 6.2 * (std::max)(1.0, rScale));
        double fAngDeg = fBaseAngDeg + fSpreadDeg * fi;
        double fRootHw = triFeathers
            ? std::clamp(p.lashThicknessMm * (0.34 - 0.04 * fi), 0.55 * rScale, 1.35 * (std::max)(1.0, rScale))
            : (std::min)(0.54 * (std::max)(0.25, rScale), p.lashThicknessMm * 0.17);
        double fThick = (triFeathers ? 0.52 : 0.44) * std::pow(eyeScale, 0.35);
        double fCantDeg = p.eyeCantDeg + std::clamp(p.outerCanthusWrapDeg, 0.0, 24.0) * 0.80;
        emitSculptedTuft(anchor, rN, fAngDeg, fLen, fRootHw, triFeathers ? 0.12 : 0.16, fCurveK, curlOutCfg * 0.5, fThick, fCantDeg, GroupUpperLash, ancPreSnapped);
    }

    // 3. Parameterized fine double-eyelid crease line perched cleanly above upper lash arch
    if (p.buildDoubleLid) {
        const int nPts = 30;
        const double dThick = 0.30 * rShrink;
        const double dHti = dThick * 0.5;
        const double dlStartDeg = std::isfinite(p.doubleLidSpanStartDeg) ? p.doubleLidSpanStartDeg : 144.0;
        const double dlEndDeg   = std::isfinite(p.doubleLidSpanEndDeg) ? p.doubleLidSpanEndDeg : 20.0;
        const double dlStart = rad(std::clamp(dlStartDeg, 95.0, 172.0));
        const double dlEnd   = rad(std::clamp(dlEndDeg, 2.0, 65.0));
        const double dlW     = std::clamp(std::isfinite(p.doubleLidWidthMm) ? p.doubleLidWidthMm : (0.30 * rShrink), 0.10 * rShrink, 0.90 * (std::max)(1.0, rScale));
        const double dlOff   = std::isfinite(p.doubleLidOffsetMm) ? p.doubleLidOffsetMm : (3.1 * rShrink);
        const double dlLift  = std::isfinite(p.doubleLidOuterLiftMm) ? p.doubleLidOuterLiftMm : 0.0;
        const double dlSkinClear = 0.38 * rShrink;
        V baseUp{-sign * st, ct, 0.0};
        vector<V> rawPath, path, upD, outN;
        vector<double> hw;
        for (int i = 0; i < nPts; ++i) {
            double s = double(i) / double(nPts - 1);
            double phi = mix(dlStart, dlEnd, s);
            V base = evalCantLidRim(p, eye, sign, phi, lidStandOff + (p.surfaceProject ? 0.0 : (0.05 * rShrink)), 0.15 * rShrink);
            base.y += dlOff * (0.76 + 0.28 * std::sin(pi * s))
                    + dlLift * smooth(0.45, 1.0, s);
            V radOut = unit(V{std::cos(phi) * sign, std::sin(phi), 0.0});
            V dUpHint = (mag2(radOut) > 1e-6) ? unit(mix(baseUp, radOut, 0.65)) : baseUp;
            double dHw = dlW * (0.35 + 0.65 * std::sin(pi * s));
            auto snapped = snapWideWithNormal(base, dUpHint, dHw, dHti * ((i == 0 || i == nPts - 1) ? 0.25 : 1.0), dlSkinClear);
            rawPath.push_back(base);
            path.push_back(snapped.first);
            upD.push_back(dUpHint);
            hw.push_back(dHw);
            outN.push_back(snapped.second);
        }
        orthogonalizeUp(path, outN, upD);
        fitRibbonToSurface(rawPath, path, upD, hw, outN, dThick, 0.25, dlSkinClear);
        addCurvedRibbon(lashOut, path, upD, hw, outN, dThick, mirrored, GroupDoubleLid, 0.25, false);
    }

    // 4a. Clean lower eyelid rim liner (supports closing outer cat-eye canthus via lowerEyelinerOuterStopDeg!)
    if (p.buildLowerEyeliner) {
        const int nLo = 36;
        const double span = std::clamp(p.lowerEyelinerSpanFrac, 0.15, 0.94);
        const bool isMoe = (p.lashStyle == LashStyle::BoldMoeCrescent);
        const double loStopDeg = std::isfinite(p.lowerEyelinerOuterStopDeg)
            ? std::clamp(p.lowerEyelinerOuterStopDeg, 0.0, 30.0)
            : ((isSleekCatEye || isIdolGraphic || isDramaticWing) ? 1.5 : 10.0);
        const double loWScale = std::isfinite(p.lowerEyelinerWidthMm)
            ? std::clamp(p.lowerEyelinerWidthMm / (0.36 * rShrink), 0.30, 3.0)
            : 1.0;
        const double loThick = (isIntegratedWedge ? 0.34 : 0.32) * rShrink;
        const double loHti = loThick * 0.5;
        const double loSkinClear = 0.50 * rShrink;
        V loUp{-sign * st, ct, 0.0};
        vector<V> rawPath, path, upD, outN;
        vector<double> hw;
        rawPath.reserve(nLo); path.reserve(nLo); upD.reserve(nLo); hw.reserve(nLo); outN.reserve(nLo);
        for (int i = 0; i < nLo; ++i) {
            double s = double(i) / double(nLo - 1);
            double phi = -mix(pi * span, rad(loStopDeg), s);
            double rimClear = p.surfaceProject ? (1.18 * rShrink) : (p.lashStandOffMm - 0.15 * rShrink);
            V base = evalCantLidRim(p, eye, sign, phi, rimClear, 0.08 * rShrink);
            double w = (isMoe || isSleekCatEye)
                ? ((0.14 + 0.24 * smooth(0.0, 0.45, s) * (0.75 + 0.25 * std::sin(pi * s))) * rShrink)
                : ((0.14 + 0.18 * std::sin(pi * s)) * rShrink);
            w = (std::max)(0.14 * rScale, w * loWScale);
            V radOut = unit(V{std::cos(phi) * sign, std::sin(phi), 0.0});
            if (p.surfaceProject && mag2(radOut) > 1e-6) {
                base += radOut * (0.48 * w);
            }
            V localUpHint = (mag2(radOut) > 1e-6) ? (radOut * -1.0) : loUp;
            auto snapped = snapWideWithNormal(base, localUpHint, w, loHti * ((i == 0 || i == nLo - 1) ? 0.25 : 1.0), loSkinClear);
            rawPath.push_back(base);
            path.push_back(snapped.first);
            upD.push_back(localUpHint);
            hw.push_back(w);
            outN.push_back(snapped.second);
        }
        orthogonalizeUp(path, outN, upD);
        fitRibbonToSurface(rawPath, path, upD, hw, outN, loThick, 0.25, loSkinClear);
        orthogonalizeUp(path, outN, upD);
        addCurvedRibbon(lashOut, path, upD, hw, outN, loThick, mirrored, GroupLowerLash, 0.25, false);
    }

    // 4b. Parameterized tapered OR triangular graphic lower-lash ticks anchored directly into lower eyelid margin
    int nTicks = std::clamp(p.lowerLashTicks, 0, 7);
    const bool triLower = (p.lowerLashTriangular > 0)
        || (p.lowerLashTriangular < 0 && (isIdolGraphic || isDramaticWing));
    const double lowerLinearScale = (eyeScale < 0.75)
        ? (eyeScale * std::pow(0.75, 0.42 - 1.0))
        : std::pow(eyeScale, 0.42);
    if (nTicks > 0) {
        const double tickScale = lowerLinearScale;
        const double tickThick = (triLower ? 0.34 : 0.30) * tickScale;
        const double loTickStartDeg = std::isfinite(p.lowerLashStartPhiDeg)
            ? std::clamp(p.lowerLashStartPhiDeg, -145.0, -25.0)
            : (isIdolGraphic ? -58.0 : (isDramaticWing ? -78.0 : -100.0));
        const double loTickEndDeg = std::isfinite(p.lowerLashEndPhiDeg)
            ? std::clamp(p.lowerLashEndPhiDeg, -120.0, -8.0)
            : ((isIdolGraphic || isDramaticWing) ? -24.0 : -38.0);
        const double loSweepBase = std::isfinite(p.lowerLashSweepDeg)
            ? std::clamp(p.lowerLashSweepDeg, -20.0, 75.0) : 24.0;
        const bool hasExplicitLowerLen = std::isfinite(p.lowerLashLenMm) && p.lowerLashLenMm > 0.0;
        const double loBaseLen = hasExplicitLowerLen
            ? std::clamp(p.lowerLashLenMm, 0.5 * rShrink, 4.5 * (std::max)(1.0, rScale))
            : (isDramaticWing ? 2.2 : (isIdolGraphic ? 1.65 : 1.35)) * tickScale;
        const double loRootHw = std::isfinite(p.lowerLashRootWidthMm)
            ? std::clamp(p.lowerLashRootWidthMm, 0.12 * rShrink, 1.40 * (std::max)(1.0, rScale))
            : (triLower ? 0.44 : 0.20) * tickScale;
        for (int ti = 0; ti < nTicks; ++ti) {
            double frac = (nTicks == 1) ? 0.5 : (double(ti) / double(nTicks - 1));
            double phi = rad(mix(loTickStartDeg, loTickEndDeg, frac));
            double rimClear = p.surfaceProject ? (1.02 * rShrink) : (p.lashStandOffMm - 0.22 * rShrink);
            V anchor = evalCantLidRim(p, eye, sign, phi, rimClear, 0.04 * rShrink);
            double tLen = loBaseLen + 0.52 * frac * (hasExplicitLowerLen ? rScale : tickScale);
            double swDeg = loSweepBase + 22.0 * frac;
            double xyAngDeg = -90.0 + swDeg; // -90 = straight down, positive swDeg sweeps outward
            double cantLoc = p.eyeCantDeg + std::clamp(p.outerCanthusWrapDeg, 0.0, 24.0) * smooth(-0.35, 1.0, std::cos(phi));
            V rN = unit(anchor - eye);
            emitSculptedTuft(anchor, rN, xyAngDeg, tLen, loRootHw, triLower ? 0.16 : 0.30, -0.04, curlOutCfg * 0.45, tickThick, cantLoc, GroupLowerLash, false);
        }
    }

    // 4c. Optional iconic anime center-bottom V-spike cluster under iris (auto on DramaticDoubleWing; toggleable on ANY style!)
    const bool buildCenterV = (p.lowerCenterCluster > 0) || (p.lowerCenterCluster < 0 && isDramaticWing);
    if (buildCenterV) {
        const double cScale = lowerLinearScale;
        const double cPhiDeg = std::clamp(p.lowerCenterSpikePhiDeg, -125.0, -60.0);
        const double cLen    = std::clamp(std::isfinite(p.lowerCenterSpikeLenMm) ? p.lowerCenterSpikeLenMm : (3.0 * rShrink), 1.2 * rShrink, 5.5 * (std::max)(1.0, rScale));
        const double cRootHw = std::clamp((std::isfinite(p.lowerCenterSpikeWidthMm) ? p.lowerCenterSpikeWidthMm : (1.25 * rShrink)) * 0.5, 0.25 * rShrink, 1.4 * (std::max)(1.0, rScale));
        struct SubSpike { double dPhi; double lenMul; double wMul; double angOff; };
        const SubSpike spikes[3] = {
            {-11.0, 0.62, 0.68, -14.0},
            {  0.0, 1.00, 1.00,  -2.0},
            {+11.0, 0.66, 0.72, +14.0},
        };
        for (const auto& sp : spikes) {
            double phi = rad(cPhiDeg + sp.dPhi);
            double rimClear = p.surfaceProject ? (1.02 * rShrink) : (p.lashStandOffMm - 0.22 * rShrink);
            V anchor = evalCantLidRim(p, eye, sign, phi, rimClear, 0.04 * rShrink);
            V rN = unit(anchor - eye);
            double cantLoc = p.eyeCantDeg + std::clamp(p.outerCanthusWrapDeg, 0.0, 24.0) * smooth(-0.35, 1.0, std::cos(phi));
            emitSculptedTuft(anchor, rN, -90.0 + sp.angOff, cLen * sp.lenMul, cRootHw * sp.wMul, 0.15, 0.0, curlOutCfg * 0.35, 0.36 * cScale, cantLoc, GroupLowerLash, false);
        }
    }

    // 4d. Freeform artist-placed custom lash tufts / spikes / twin-wings (zero preset lock-in!)
    for (const auto& tuft : p.customLashTufts) {
        if (!std::isfinite(tuft.phiDeg) || !std::isfinite(tuft.lengthMm) ||
            !std::isfinite(tuft.rootWidthMm) || !std::isfinite(tuft.tipWidthFrac) ||
            !std::isfinite(tuft.angleDeg) || !std::isfinite(tuft.curve) ||
            !std::isfinite(tuft.curlOutMm) || !std::isfinite(tuft.thickMm)) {
            continue;
        }
        double phi = rad(std::clamp(tuft.phiDeg, -180.0, 180.0));
        V anchor{};
        V rN = gazeN;
        bool ancPreSnapped = false;
        if (!tuft.isLower && tuft.anchorOnLash) {
            V cL{}, uL{}, nL{};
            double hwL = 0.0;
            if (sampleUpperLashAtPhi(phi, cL, uL, nL, hwL)) {
                anchor = cL + uL * (hwL * 0.65);
                rN = nL;
                ancPreSnapped = true;
            } else {
                anchor = evalCantLidRim(p, eye, sign, phi, lidStandOff, 0.25 * rShrink);
                rN = unit(anchor - eye);
            }
        } else {
            double rimClear = p.surfaceProject ? (1.02 * rShrink) : (p.lashStandOffMm - 0.15 * rShrink);
            anchor = evalCantLidRim(p, eye, sign, phi, rimClear, 0.22 * rShrink);
            rN = unit(anchor - eye);
        }
        double cantLoc = p.eyeCantDeg + std::clamp(p.outerCanthusWrapDeg, 0.0, 24.0) * smooth(-0.35, 1.0, std::cos(phi));
        emitSculptedTuft(
            anchor, rN,
            std::clamp(tuft.angleDeg, -165.0, 165.0),
            std::clamp(tuft.lengthMm, 0.5 * rShrink, 14.0 * (std::max)(1.0, rScale)),
            std::clamp(tuft.rootWidthMm * 0.5, 0.10 * rShrink, 3.0 * (std::max)(1.0, rScale)),
            std::clamp(tuft.tipWidthFrac, 0.10, 0.65),
            std::clamp(tuft.curve, -0.35, 0.45),
            std::clamp(tuft.curlOutMm, 0.0, 6.0 * (std::max)(1.0, rScale)),
            std::clamp(tuft.thickMm, 0.24 * rShrink, 1.60 * (std::max)(1.0, rScale)),
            cantLoc,
            tuft.isLower ? GroupLowerLash : GroupUpperLash,
            ancPreSnapped
        );
    }

    // 5. Customizable tapered arched anime eyebrow (optional via buildBrows)
    if (p.buildBrows) {
        const double browThick = (std::max)(0.24 * rShrink, p.browThickMm);
        const double browEndTaper = 0.78;
        const double tailTaper = std::clamp(p.browTailTaper, 0.10, 1.0);
        const double browSlope = std::isfinite(p.browSlopeDeg) ? std::clamp(p.browSlopeDeg, -45.0, 45.0) : 0.0;
        const double browSkinClear = 0.42 * rShrink;
        double bSlope = rad(browSlope);
        double outerCantRad = rad(p.eyeCantDeg + std::clamp(p.outerCanthusWrapDeg, 0.0, 24.0));
        V innerRef = evalCantLidRim(p, eye, sign, pi * 0.96, lidStandOff + (p.surfaceProject ? 0.0 : (0.25 * rShrink)), 0.0);
        V outerRim = evalCantLidRim(p, eye, sign, 0.04, lidStandOff + (p.surfaceProject ? 0.0 : (0.25 * rShrink)), 0.0);
        double extraW = p.eyeHalfW * (p.browHalfWFrac - 1.0) + 2.5 * rShrink;
        V outerRef = outerRim + V{sign * std::cos(outerCantRad), 0.0, -std::sin(outerCantRad)} * extraW;
        double approxLen = std::sqrt((std::max)(1.0 * rShrink, mag2(outerRef - innerRef)));
        const double effBrowW = std::isfinite(p.browWidthMm) ? p.browWidthMm : (1.28 * rShrink);
        double minCross = (std::max)(0.28 * rShrink, (std::min)(effBrowW * 0.65, browThick));
        const int nPts = std::clamp(int(std::ceil(approxLen / (std::max)(0.75 * rShrink, minCross * 2.4))) + 1, 32, 64);
        vector<V> rawPath, path, upD, outN;
        vector<double> hw;
        for (int i = 0; i < nPts; ++i) {
            double s = double(i) / double(nPts - 1);
            double u = mix(-1.0, 1.0, s);
            V bp = mix(innerRef, outerRef, s);
            double archY = p.browArchMm * std::sin(pi * std::pow(s, 0.78)) + u * p.eyeHalfW * std::tan(bSlope) * 0.55;
            bp.y = eye.y + p.browOffsetYMm + archY;
            bp.z += 2.2 * rShrink * std::sin(pi * s);
            double w = effBrowW * (0.28 + 0.72 * std::sin(pi * std::pow(s, 0.62))) * mix(1.0, tailTaper, smooth(0.55, 1.0, s));
            double halfW = (std::max)(0.14 * rScale, w * 0.56);
            double hti = (browThick * 0.5) * ((i == 0 || i == nPts - 1) ? browEndTaper : 1.0);
            auto snapped = snapWideWithNormal(bp, {0.0, 1.0, 0.0}, halfW, hti, browSkinClear);
            rawPath.push_back(bp);
            path.push_back(snapped.first);
            upD.push_back({0.0, 1.0, 0.0});
            hw.push_back(halfW);
            outN.push_back(snapped.second);
        }
        orthogonalizeUp(path, outN, upD);
        fitRibbonToSurface(rawPath, path, upD, hw, outN, browThick, browEndTaper, browSkinClear);
        addCurvedRibbon(browOut, path, upD, hw, outN, browThick, mirrored, GroupBrow, browEndTaper);
    }
}

inline void appendLashesAndBrowsSide(Mesh& out, const EyeParams& p, const EyeFrame& f) {
    appendLashesAndBrowsSide(out, out, p, f);
}

template <typename T, typename = void> struct has_irisConcaveMm : std::false_type {};
template <typename T> struct has_irisConcaveMm<T, std::void_t<decltype(std::declval<const T&>().irisConcaveMm)>> : std::true_type {};

template <typename T, typename = void> struct has_useLensEyeball : std::false_type {};
template <typename T> struct has_useLensEyeball<T, std::void_t<decltype(std::declval<const T&>().useLensEyeball)>> : std::true_type {};

template <typename T, typename = void> struct has_lensCapHalfAngleDeg : std::false_type {};
template <typename T> struct has_lensCapHalfAngleDeg<T, std::void_t<decltype(std::declval<const T&>().lensCapHalfAngleDeg)>> : std::true_type {};

template <typename T, typename = void> struct has_buildDoubleLid : std::false_type {};
template <typename T> struct has_buildDoubleLid<T, std::void_t<decltype(std::declval<const T&>().buildDoubleLid)>> : std::true_type {};

template <typename T, typename = void> struct has_buildBrows : std::false_type {};
template <typename T> struct has_buildBrows<T, std::void_t<decltype(std::declval<const T&>().buildBrows)>> : std::true_type {};

template <typename T, typename = void> struct has_separateBrowsMesh : std::false_type {};
template <typename T> struct has_separateBrowsMesh<T, std::void_t<decltype(std::declval<const T&>().separateBrowsMesh)>> : std::true_type {};

template <typename T, typename = void> struct has_buildLowerEyeliner : std::false_type {};
template <typename T> struct has_buildLowerEyeliner<T, std::void_t<decltype(std::declval<const T&>().buildLowerEyeliner)>> : std::true_type {};

template <typename T, typename = void> struct has_lowerEyelinerSpanFrac : std::false_type {};
template <typename T> struct has_lowerEyelinerSpanFrac<T, std::void_t<decltype(std::declval<const T&>().lowerEyelinerSpanFrac)>> : std::true_type {};

template <typename T, typename = void> struct has_lashStyle : std::false_type {};
template <typename T> struct has_lashStyle<T, std::void_t<decltype(std::declval<const T&>().lashStyle)>> : std::true_type {};

template <typename T, typename = void> struct has_outerLashFeathers : std::false_type {};
template <typename T> struct has_outerLashFeathers<T, std::void_t<decltype(std::declval<const T&>().outerLashFeathers)>> : std::true_type {};

template <typename T, typename = void> struct has_irisAngleDeg : std::false_type {};
template <typename T> struct has_irisAngleDeg<T, std::void_t<decltype(std::declval<const T&>().irisAngleDeg)>> : std::true_type {};

template <typename T, typename = void> struct has_eyeApertureShape : std::false_type {};
template <typename T> struct has_eyeApertureShape<T, std::void_t<decltype(std::declval<const T&>().eyeApertureShape)>> : std::true_type {};

template <typename T, typename = void> struct has_lashBladeDepthMm : std::false_type {};
template <typename T> struct has_lashBladeDepthMm<T, std::void_t<decltype(std::declval<const T&>().lashBladeDepthMm)>> : std::true_type {};

template <typename T, typename = void> struct has_lashOuterStopPhiDeg : std::false_type {};
template <typename T> struct has_lashOuterStopPhiDeg<T, std::void_t<decltype(std::declval<const T&>().lashOuterStopPhiDeg)>> : std::true_type {};

template <typename T, typename = void> struct has_lashForwardProjMm : std::false_type {};
template <typename T> struct has_lashForwardProjMm<T, std::void_t<decltype(std::declval<const T&>().lashForwardProjMm)>> : std::true_type {};

template <typename T, typename = void> struct has_outerCanthusWrapDeg : std::false_type {};
template <typename T> struct has_outerCanthusWrapDeg<T, std::void_t<decltype(std::declval<const T&>().outerCanthusWrapDeg)>> : std::true_type {};

template <typename T, typename = void> struct has_irisOffsetXMm : std::false_type {};
template <typename T> struct has_irisOffsetXMm<T, std::void_t<decltype(std::declval<const T&>().irisOffsetXMm)>> : std::true_type {};

template <typename T, typename = void> struct has_eyeUpperPeakShiftU : std::false_type {};
template <typename T> struct has_eyeUpperPeakShiftU<T, std::void_t<decltype(std::declval<const T&>().eyeUpperPeakShiftU)>> : std::true_type {};

template <typename T, typename = void> struct has_eyeUpperArchFullness : std::false_type {};
template <typename T> struct has_eyeUpperArchFullness<T, std::void_t<decltype(std::declval<const T&>().eyeUpperArchFullness)>> : std::true_type {};

template <typename T, typename = void> struct has_eyeLowerFlatness : std::false_type {};
template <typename T> struct has_eyeLowerFlatness<T, std::void_t<decltype(std::declval<const T&>().eyeLowerFlatness)>> : std::true_type {};

template <typename T, typename = void> struct has_eyeInnerCanthusDropMm : std::false_type {};
template <typename T> struct has_eyeInnerCanthusDropMm<T, std::void_t<decltype(std::declval<const T&>().eyeInnerCanthusDropMm)>> : std::true_type {};

template <typename T, typename = void> struct has_eyeOuterCanthusDropMm : std::false_type {};
template <typename T> struct has_eyeOuterCanthusDropMm<T, std::void_t<decltype(std::declval<const T&>().eyeOuterCanthusDropMm)>> : std::true_type {};

template <typename T, typename = void> struct has_headHeight : std::false_type {};
template <typename T> struct has_headHeight<T, std::void_t<decltype(std::declval<const T&>().headHeight)>> : std::true_type {};

template <typename T, typename = void> struct has_gazeCantFactor : std::false_type {};
template <typename T> struct has_gazeCantFactor<T, std::void_t<decltype(std::declval<const T&>().gazeCantFactor)>> : std::true_type {};

template <typename T, typename = void> struct has_browWidthMm : std::false_type {};
template <typename T> struct has_browWidthMm<T, std::void_t<decltype(std::declval<const T&>().browWidthMm)>> : std::true_type {};

#define AVATAR_EYE_HAS_FIELD(F) \
    template <typename T, typename = void> struct has_##F : std::false_type {}; \
    template <typename T> struct has_##F<T, std::void_t<decltype(std::declval<const T&>().F)>> : std::true_type {}

AVATAR_EYE_HAS_FIELD(eyeUpperOuterSlope);
AVATAR_EYE_HAS_FIELD(eyeUpperFlatness);
AVATAR_EYE_HAS_FIELD(eyeLowerPeakShiftU);
AVATAR_EYE_HAS_FIELD(eyeInnerCornerSharpness);
AVATAR_EYE_HAS_FIELD(eyeOuterCornerSharpness);
AVATAR_EYE_HAS_FIELD(customLidContour);
AVATAR_EYE_HAS_FIELD(lashWingPitchDeg);
AVATAR_EYE_HAS_FIELD(lashWingCurve);
AVATAR_EYE_HAS_FIELD(lashWingWrapFactor);
AVATAR_EYE_HAS_FIELD(lashInnerThickFrac);
AVATAR_EYE_HAS_FIELD(lashPeakPosFrac);
AVATAR_EYE_HAS_FIELD(lashTipEndTaper);
AVATAR_EYE_HAS_FIELD(lashBladeWedgeProfile);
AVATAR_EYE_HAS_FIELD(lashFeatherAngleDeg);
AVATAR_EYE_HAS_FIELD(lashFeatherSpreadDeg);
AVATAR_EYE_HAS_FIELD(lashFeatherStartPhiDeg);
AVATAR_EYE_HAS_FIELD(lashFeatherLenFrac);
AVATAR_EYE_HAS_FIELD(lashFeatherCurve);
AVATAR_EYE_HAS_FIELD(lashFeatherTriangular);
AVATAR_EYE_HAS_FIELD(lashUpperAccentBand);
AVATAR_EYE_HAS_FIELD(lashAccentBandOffsetMm);
AVATAR_EYE_HAS_FIELD(lashAccentBandWidthMm);
AVATAR_EYE_HAS_FIELD(lashCurlOutMm);
AVATAR_EYE_HAS_FIELD(lowerEyelinerOuterStopDeg);
AVATAR_EYE_HAS_FIELD(lowerEyelinerWidthMm);
AVATAR_EYE_HAS_FIELD(lowerLashStartPhiDeg);
AVATAR_EYE_HAS_FIELD(lowerLashEndPhiDeg);
AVATAR_EYE_HAS_FIELD(lowerLashSweepDeg);
AVATAR_EYE_HAS_FIELD(lowerLashLenMm);
AVATAR_EYE_HAS_FIELD(lowerLashTriangular);
AVATAR_EYE_HAS_FIELD(lowerLashRootWidthMm);
AVATAR_EYE_HAS_FIELD(lowerCenterCluster);
AVATAR_EYE_HAS_FIELD(lowerCenterSpikeLenMm);
AVATAR_EYE_HAS_FIELD(lowerCenterSpikeWidthMm);
AVATAR_EYE_HAS_FIELD(lowerCenterSpikePhiDeg);
AVATAR_EYE_HAS_FIELD(doubleLidOffsetMm);
AVATAR_EYE_HAS_FIELD(doubleLidSpanStartDeg);
AVATAR_EYE_HAS_FIELD(doubleLidSpanEndDeg);
AVATAR_EYE_HAS_FIELD(doubleLidWidthMm);
AVATAR_EYE_HAS_FIELD(doubleLidOuterLiftMm);
AVATAR_EYE_HAS_FIELD(customLashTufts);
#undef AVATAR_EYE_HAS_FIELD

} // namespace detail

// Detach the posterior polar cap UV seam into pure-sclera corner [0.012, 0.072]^2.
// Use when building with EyeParams::splitRearUvSeam = false so eyeL/eyeR can run orient(true) or
// subdivide() as watertight single-index meshes before splitting the rear UV seam for export.
inline void detachRearCapUVSeam(Mesh& eye, const EyeParams& p, V eyeCenter, double sign) {
    if (eye.faces.empty() || eye.num() <= 0) return;
    detail::EyeFrame f = detail::makeEyeFrame(p, eyeCenter, sign);
    const double R = (std::max)(1e-4, p.eyeballRadius);
    const double maxDeg = detail::effectiveLensCapHalfAngleDeg(p);
    const double lensRimZ = R * std::cos(rad(maxDeg));
    const double nzRimBisector = 0.5 * (std::cos(rad(maxDeg)) - 1.0);
    const double zThresh = -0.92 * R;
    const int nv = eye.num();
    const bool hasUv = (eye.uv.size() >= size_t(nv));

    auto faceUvSignedArea = [&](const Quad& fc) -> double {
        const V& a = eye.uv[fc[0]];
        const V& b = eye.uv[fc[1]];
        const V& c = eye.uv[fc[2]];
        const V& d = eye.uv[fc[3]];
        double a1 = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
        double a2 = (c.x - a.x) * (d.y - a.y) - (c.y - a.y) * (d.x - a.x);
        return 0.5 * (a1 + a2);
    };

    // Detect canonical front-hemisphere 2D UV winding from the anterior-most face.
    // Because Catmull-Clark subdivide() refines UVs bilinearly without moving base UV islands,
    // EVERY outer sclera face (even past 90 deg after subdivide(2)) preserves frontSign, while
    // EVERY rear gridCap face spanning back across the disk carries inverted 2D UV winding!
    double frontSign = 0.0;
    if (hasUv) {
        double bestFrontZ = -std::numeric_limits<double>::infinity();
        for (size_t fi = 0; fi < eye.faces.size(); ++fi) {
            const auto& fc = eye.faces[fi];
            if (fc[0] < 0 || fc[0] >= nv || fc[1] < 0 || fc[1] >= nv ||
                fc[2] < 0 || fc[2] >= nv || fc[3] < 0 || fc[3] >= nv) continue;
            V centroid = (eye.p[fc[0]] + eye.p[fc[1]] + eye.p[fc[2]] + eye.p[fc[3]]) * 0.25;
            double lz = f.worldToLocal(centroid - f.origin).z;
            double ua = faceUvSignedArea(fc);
            if (lz > bestFrontZ && std::isfinite(ua) && std::abs(ua) > 1e-12) {
                bestFrontZ = lz;
                frontSign = (ua > 0.0) ? 1.0 : -1.0;
            }
        }
    }

    vector<bool> isRearFace(eye.faces.size(), false);
    bool anyUvRear = false;
    if (frontSign != 0.0) {
        const double maxRearZ = p.useLensEyeball ? (lensRimZ + 0.08 * R) : (-0.50 * R);
        for (size_t fi = 0; fi < eye.faces.size(); ++fi) {
            const auto& fc = eye.faces[fi];
            if (fc[0] < 0 || fc[0] >= nv || fc[1] < 0 || fc[1] >= nv ||
                fc[2] < 0 || fc[2] >= nv || fc[3] < 0 || fc[3] >= nv) continue;
            // Skip faces already detached into the pure-sclera corner [0.012, 0.072]^2 (keeps repeated calls idempotent).
            V uvC = (eye.uv[fc[0]] + eye.uv[fc[1]] + eye.uv[fc[2]] + eye.uv[fc[3]]) * 0.25;
            if (uvC.x < 0.10 && uvC.y < 0.10) continue;
            V centroid = (eye.p[fc[0]] + eye.p[fc[1]] + eye.p[fc[2]] + eye.p[fc[3]]) * 0.25;
            V loc = f.worldToLocal(centroid - f.origin);
            double ua = faceUvSignedArea(fc);
            if (std::isfinite(ua) && (ua * frontSign < 0.0) && loc.z <= maxRearZ) {
                isRearFace[fi] = true;
                anyUvRear = true;
            }
        }
    }

    // Geometric fallback for UV-less meshes (uses exact sclera-vs-cap normal bisector on lens eyeballs
    // so maxDeg > 90 deg outer sclera rings never trigger dot(fn, gazeDir) < 0 falsely).
    if (!anyUvRear && frontSign == 0.0) {
        for (size_t fi = 0; fi < eye.faces.size(); ++fi) {
            const auto& fc = eye.faces[fi];
            if (fc[0] < 0 || fc[0] >= nv || fc[1] < 0 || fc[1] >= nv ||
                fc[2] < 0 || fc[2] >= nv || fc[3] < 0 || fc[3] >= nv) continue;
            V centroid = (eye.p[fc[0]] + eye.p[fc[1]] + eye.p[fc[2]] + eye.p[fc[3]]) * 0.25;
            V loc = f.worldToLocal(centroid - f.origin);
            if (p.useLensEyeball) {
                V fn = unit(cross(eye.p[fc[2]] - eye.p[fc[0]], eye.p[fc[3]] - eye.p[fc[1]]));
                isRearFace[fi] = (dot(fn, f.gazeDir) < nzRimBisector && loc.z <= lensRimZ + 0.05 * R);
            } else {
                isRearFace[fi] = (loc.z < zThresh);
            }
        }
    }
    detail::detachRearCapUVSeamFaces(eye, f, isRearFace);
}

// Convenience adapter populating EyeParams directly from any HeadParams-like struct (duck-typed
// to avoid header coupling with head_template.hpp) plus the computed leftEyeCenter.
template <typename HeadParamsT>
inline EyeParams fromHeadParams(const HeadParamsT& hp, V leftEyeCenter, bool enableShadowOverlay = false) {
    EyeParams ep;
    ep.leftEyeCenter         = leftEyeCenter;
    ep.eyeHalfW              = hp.eyeHalfW;
    ep.eyeUpperH             = hp.eyeUpperH;
    ep.eyeLowerH             = hp.eyeLowerH;
    ep.eyeTiltDeg            = hp.eyeTiltDeg;
    ep.eyeCantDeg            = hp.eyeCantDeg;
    ep.eyeballRadius         = hp.eyeballRadius;
    ep.lashThicknessMm       = hp.lashThicknessMm;
    ep.lashWingLenMm         = hp.lashWingLenMm;
    ep.lowerLashTicks        = hp.lowerLashTicks;
    ep.browOffsetYMm         = hp.browOffsetYMm;
    ep.browSlopeDeg          = hp.browSlopeDeg;
    if constexpr (detail::has_irisAngleDeg<HeadParamsT>::value) {
        ep.irisAngleDeg = hp.irisAngleDeg;
    }
    if constexpr (detail::has_irisConcaveMm<HeadParamsT>::value) {
        ep.irisConcaveMm = hp.irisConcaveMm;
    }
    if constexpr (detail::has_useLensEyeball<HeadParamsT>::value) {
        ep.useLensEyeball = hp.useLensEyeball;
    }
    if constexpr (detail::has_lensCapHalfAngleDeg<HeadParamsT>::value) {
        ep.lensCapHalfAngleDeg = hp.lensCapHalfAngleDeg;
    }
    if constexpr (detail::has_buildDoubleLid<HeadParamsT>::value) {
        ep.buildDoubleLid = hp.buildDoubleLid;
    }
    if constexpr (detail::has_buildBrows<HeadParamsT>::value) {
        ep.buildBrows = hp.buildBrows;
    }
    if constexpr (detail::has_separateBrowsMesh<HeadParamsT>::value) {
        ep.separateBrowsMesh = hp.separateBrowsMesh;
    }
    if constexpr (detail::has_buildLowerEyeliner<HeadParamsT>::value) {
        ep.buildLowerEyeliner = hp.buildLowerEyeliner;
    }
    if constexpr (detail::has_lowerEyelinerSpanFrac<HeadParamsT>::value) {
        ep.lowerEyelinerSpanFrac = hp.lowerEyelinerSpanFrac;
    }
    if constexpr (detail::has_lashStyle<HeadParamsT>::value) {
        int ls = static_cast<int>(hp.lashStyle);
        switch (ls) {
            case 1: ep.lashStyle = LashStyle::BoldMoeCrescent; break;
            case 2: ep.lashStyle = LashStyle::DelicateNatural; break;
            case 3: ep.lashStyle = LashStyle::SleekCatEye; break;
            case 4: ep.lashStyle = LashStyle::IdolGraphicArch; break;
            case 5: ep.lashStyle = LashStyle::DramaticDoubleWing; break;
            case 6: ep.lashStyle = LashStyle::FeatheredLayered; break;
            case 7: ep.lashStyle = LashStyle::CurledRealisticFringe; break;
            default: ep.lashStyle = LashStyle::ClassicWinged; break;
        }
    }
    if constexpr (detail::has_outerLashFeathers<HeadParamsT>::value) {
        ep.outerLashFeathers = hp.outerLashFeathers;
    }
    if constexpr (detail::has_eyeApertureShape<HeadParamsT>::value) {
        int as = static_cast<int>(hp.eyeApertureShape);
        switch (as) {
            case 1: ep.eyeApertureShape = EyeApertureShape::RoundMoe; break;
            case 2: ep.eyeApertureShape = EyeApertureShape::SharpAlmond; break;
            case 3: ep.eyeApertureShape = EyeApertureShape::SoftFlatTop; break;
            case 4: ep.eyeApertureShape = EyeApertureShape::IdolOval; break;
            default: ep.eyeApertureShape = EyeApertureShape::ClassicAlmond; break;
        }
    }
    if constexpr (detail::has_lashBladeDepthMm<HeadParamsT>::value) {
        ep.lashBladeDepthMm = hp.lashBladeDepthMm;
    }
    if constexpr (detail::has_lashOuterStopPhiDeg<HeadParamsT>::value) {
        ep.lashOuterStopPhiDeg = hp.lashOuterStopPhiDeg;
    }
    if constexpr (detail::has_lashForwardProjMm<HeadParamsT>::value) {
        ep.lashForwardProjMm = hp.lashForwardProjMm;
    }
    if constexpr (detail::has_outerCanthusWrapDeg<HeadParamsT>::value) {
        ep.outerCanthusWrapDeg = hp.outerCanthusWrapDeg;
    }
    if constexpr (detail::has_gazeCantFactor<HeadParamsT>::value) {
        ep.gazeCantFactor = hp.gazeCantFactor;
    }
    const double scH = [&]() -> double {
        if constexpr (detail::has_headHeight<HeadParamsT>::value) {
            return std::clamp(hp.headHeight / 218.0, 0.10, 4.0);
        } else {
            return 1.0;
        }
    }();
    if constexpr (detail::has_browWidthMm<HeadParamsT>::value) {
        ep.browWidthMm = std::isfinite(hp.browWidthMm) ? hp.browWidthMm : (1.28 * scH);
    } else {
        ep.browWidthMm *= scH;
    }
    if constexpr (detail::has_irisOffsetXMm<HeadParamsT>::value) {
        ep.irisOffsetXMm = hp.irisOffsetXMm;
    }
    if constexpr (detail::has_eyeUpperPeakShiftU<HeadParamsT>::value) {
        ep.eyeUpperPeakShiftU = hp.eyeUpperPeakShiftU;
    }
    if constexpr (detail::has_eyeUpperArchFullness<HeadParamsT>::value) {
        ep.eyeUpperArchFullness = hp.eyeUpperArchFullness;
    }
    if constexpr (detail::has_eyeLowerFlatness<HeadParamsT>::value) {
        ep.eyeLowerFlatness = hp.eyeLowerFlatness;
    }
    if constexpr (detail::has_eyeInnerCanthusDropMm<HeadParamsT>::value) {
        ep.eyeInnerCanthusDropMm = hp.eyeInnerCanthusDropMm;
    }
    if constexpr (detail::has_eyeOuterCanthusDropMm<HeadParamsT>::value) {
        ep.eyeOuterCanthusDropMm = hp.eyeOuterCanthusDropMm;
    }
    if constexpr (detail::has_eyeUpperOuterSlope<HeadParamsT>::value) ep.eyeUpperOuterSlope = hp.eyeUpperOuterSlope;
    if constexpr (detail::has_eyeUpperFlatness<HeadParamsT>::value) ep.eyeUpperFlatness = hp.eyeUpperFlatness;
    if constexpr (detail::has_eyeLowerPeakShiftU<HeadParamsT>::value) ep.eyeLowerPeakShiftU = hp.eyeLowerPeakShiftU;
    if constexpr (detail::has_eyeInnerCornerSharpness<HeadParamsT>::value) ep.eyeInnerCornerSharpness = hp.eyeInnerCornerSharpness;
    if constexpr (detail::has_eyeOuterCornerSharpness<HeadParamsT>::value) ep.eyeOuterCornerSharpness = hp.eyeOuterCornerSharpness;
    if constexpr (detail::has_customLidContour<HeadParamsT>::value) {
        ep.customLidContour.clear();
        ep.customLidContour.reserve(hp.customLidContour.size());
        for (const auto& c : hp.customLidContour) {
            ep.customLidContour.push_back({c.phiDeg, c.sigmaDeg, c.dXmm, c.dYmm});
        }
    }
    if constexpr (detail::has_lashWingPitchDeg<HeadParamsT>::value) ep.lashWingPitchDeg = hp.lashWingPitchDeg;
    if constexpr (detail::has_lashWingCurve<HeadParamsT>::value) ep.lashWingCurve = hp.lashWingCurve;
    if constexpr (detail::has_lashWingWrapFactor<HeadParamsT>::value) ep.lashWingWrapFactor = hp.lashWingWrapFactor;
    if constexpr (detail::has_lashInnerThickFrac<HeadParamsT>::value) ep.lashInnerThickFrac = hp.lashInnerThickFrac;
    if constexpr (detail::has_lashPeakPosFrac<HeadParamsT>::value) ep.lashPeakPosFrac = hp.lashPeakPosFrac;
    if constexpr (detail::has_lashTipEndTaper<HeadParamsT>::value) ep.lashTipEndTaper = hp.lashTipEndTaper;
    if constexpr (detail::has_lashBladeWedgeProfile<HeadParamsT>::value) ep.lashBladeWedgeProfile = hp.lashBladeWedgeProfile;
    if constexpr (detail::has_lashFeatherAngleDeg<HeadParamsT>::value) ep.lashFeatherAngleDeg = hp.lashFeatherAngleDeg;
    if constexpr (detail::has_lashFeatherSpreadDeg<HeadParamsT>::value) ep.lashFeatherSpreadDeg = hp.lashFeatherSpreadDeg;
    if constexpr (detail::has_lashFeatherStartPhiDeg<HeadParamsT>::value) ep.lashFeatherStartPhiDeg = hp.lashFeatherStartPhiDeg;
    if constexpr (detail::has_lashFeatherLenFrac<HeadParamsT>::value) ep.lashFeatherLenFrac = hp.lashFeatherLenFrac;
    if constexpr (detail::has_lashFeatherCurve<HeadParamsT>::value) ep.lashFeatherCurve = hp.lashFeatherCurve;
    if constexpr (detail::has_lashFeatherTriangular<HeadParamsT>::value) ep.lashFeatherTriangular = hp.lashFeatherTriangular;
    if constexpr (detail::has_lashUpperAccentBand<HeadParamsT>::value) ep.lashUpperAccentBand = hp.lashUpperAccentBand;
    if constexpr (detail::has_lashAccentBandOffsetMm<HeadParamsT>::value) {
        ep.lashAccentBandOffsetMm = std::isfinite(hp.lashAccentBandOffsetMm) ? hp.lashAccentBandOffsetMm : (1.15 * scH);
    } else {
        ep.lashAccentBandOffsetMm *= scH;
    }
    if constexpr (detail::has_lashAccentBandWidthMm<HeadParamsT>::value) {
        ep.lashAccentBandWidthMm = std::isfinite(hp.lashAccentBandWidthMm) ? hp.lashAccentBandWidthMm : (0.72 * scH);
    } else {
        ep.lashAccentBandWidthMm *= scH;
    }
    if constexpr (detail::has_lashCurlOutMm<HeadParamsT>::value) ep.lashCurlOutMm = hp.lashCurlOutMm;
    if constexpr (detail::has_lowerEyelinerOuterStopDeg<HeadParamsT>::value) ep.lowerEyelinerOuterStopDeg = hp.lowerEyelinerOuterStopDeg;
    if constexpr (detail::has_lowerEyelinerWidthMm<HeadParamsT>::value) ep.lowerEyelinerWidthMm = hp.lowerEyelinerWidthMm;
    if constexpr (detail::has_lowerLashStartPhiDeg<HeadParamsT>::value) ep.lowerLashStartPhiDeg = hp.lowerLashStartPhiDeg;
    if constexpr (detail::has_lowerLashEndPhiDeg<HeadParamsT>::value) ep.lowerLashEndPhiDeg = hp.lowerLashEndPhiDeg;
    if constexpr (detail::has_lowerLashSweepDeg<HeadParamsT>::value) ep.lowerLashSweepDeg = hp.lowerLashSweepDeg;
    if constexpr (detail::has_lowerLashLenMm<HeadParamsT>::value) ep.lowerLashLenMm = hp.lowerLashLenMm;
    if constexpr (detail::has_lowerLashTriangular<HeadParamsT>::value) ep.lowerLashTriangular = hp.lowerLashTriangular;
    if constexpr (detail::has_lowerLashRootWidthMm<HeadParamsT>::value) ep.lowerLashRootWidthMm = hp.lowerLashRootWidthMm;
    if constexpr (detail::has_lowerCenterCluster<HeadParamsT>::value) ep.lowerCenterCluster = hp.lowerCenterCluster;
    if constexpr (detail::has_lowerCenterSpikeLenMm<HeadParamsT>::value) {
        ep.lowerCenterSpikeLenMm = std::isfinite(hp.lowerCenterSpikeLenMm) ? hp.lowerCenterSpikeLenMm : (3.0 * scH);
    } else {
        ep.lowerCenterSpikeLenMm *= scH;
    }
    if constexpr (detail::has_lowerCenterSpikeWidthMm<HeadParamsT>::value) {
        ep.lowerCenterSpikeWidthMm = std::isfinite(hp.lowerCenterSpikeWidthMm) ? hp.lowerCenterSpikeWidthMm : (1.25 * scH);
    } else {
        ep.lowerCenterSpikeWidthMm *= scH;
    }
    if constexpr (detail::has_lowerCenterSpikePhiDeg<HeadParamsT>::value) ep.lowerCenterSpikePhiDeg = hp.lowerCenterSpikePhiDeg;
    if constexpr (detail::has_customLashTufts<HeadParamsT>::value) {
        ep.customLashTufts.clear();
        ep.customLashTufts.reserve(hp.customLashTufts.size());
        for (const auto& t : hp.customLashTufts) {
            ep.customLashTufts.push_back({
                t.phiDeg, t.lengthMm, t.rootWidthMm, t.tipWidthFrac, t.angleDeg,
                t.curve, t.curlOutMm, t.thickMm, t.isLower, t.anchorOnLash
            });
        }
    }
    if constexpr (detail::has_doubleLidSpanStartDeg<HeadParamsT>::value) ep.doubleLidSpanStartDeg = hp.doubleLidSpanStartDeg;
    if constexpr (detail::has_doubleLidSpanEndDeg<HeadParamsT>::value) ep.doubleLidSpanEndDeg = hp.doubleLidSpanEndDeg;
    if constexpr (detail::has_doubleLidWidthMm<HeadParamsT>::value) {
        ep.doubleLidWidthMm = std::isfinite(hp.doubleLidWidthMm) ? hp.doubleLidWidthMm : (0.30 * scH);
    } else {
        ep.doubleLidWidthMm *= scH;
    }
    if constexpr (detail::has_doubleLidOuterLiftMm<HeadParamsT>::value) ep.doubleLidOuterLiftMm = hp.doubleLidOuterLiftMm;
    if constexpr (detail::has_doubleLidOffsetMm<HeadParamsT>::value) {
        if (std::isfinite(hp.doubleLidOffsetMm)) {
            ep.doubleLidOffsetMm = hp.doubleLidOffsetMm;
        } else {
            ep.doubleLidOffsetMm *= scH;
        }
    } else {
        ep.doubleLidOffsetMm *= scH;
    }
    if constexpr (detail::has_headHeight<HeadParamsT>::value) {
        ep.lashStandOffMm          *= scH;
        ep.browThickMm             *= scH;
        ep.browArchMm              *= scH;
        ep.corneaLimbusGapMm       *= scH;
        ep.corneaApexBulgeMm       *= scH;
        ep.eyeShadowClearMm        *= scH;
        ep.irisOffsetYMm           *= scH;
        ep.pupilPitMm              *= scH;
        ep.limbalBevelMm           *= scH;
    }
    ep.buildCorneaShell      = true;
    ep.buildEyeShadowOverlay = enableShadowOverlay;
    ep.buildBrowsLashes      = true;
    return ep;
}

// Build complete bilateral commercial anime eye assembly (Eye_L, Eye_R, optional Cornea_L/R,
// optional stationary Eye_Shadow overlay, and multi-tier Brows_Lashes + optional separate Brows).
inline EyePack build(const EyeParams& p = {}) {
    using namespace detail;
    EyePack pack;
    pack.leftEyeCenter  = p.leftEyeCenter;
    pack.rightEyeCenter = {-p.leftEyeCenter.x, p.leftEyeCenter.y, p.leftEyeCenter.z};

    EyeFrame leftF  = makeEyeFrame(p, pack.leftEyeCenter,  +1.0);
    EyeFrame rightF = makeEyeFrame(p, pack.rightEyeCenter, -1.0);
    pack.leftGazeDir  = leftF.gazeDir;
    pack.rightGazeDir = rightF.gazeDir;

    pack.eyeL = buildSingleEyeball(p, leftF,  "Eye_L");
    pack.eyeR = buildSingleEyeball(p, rightF, "Eye_R");

    pack.maxCorneaRadiusMm = p.eyeballRadius;
    if (p.buildCorneaShell) {
        pack.corneaL = buildCorneaDome(p, leftF,  "Cornea_L");
        pack.corneaR = buildCorneaDome(p, rightF, "Cornea_R");
        pack.maxCorneaRadiusMm += p.corneaLimbusGapMm + p.corneaApexBulgeMm;
    }
    pack.maxEyeOverlayRadiusMm = pack.maxCorneaRadiusMm;
    if (p.buildEyeShadowOverlay) {
        pack.maxEyeOverlayRadiusMm += (std::max)(0.06, p.eyeShadowClearMm);
        appendEyeShadowCrescent(pack.eyeShadow, p, leftF);
        appendEyeShadowCrescent(pack.eyeShadow, p, rightF);
    }

    if (p.buildBrowsLashes) {
        Mesh& browTarget = p.separateBrowsMesh ? pack.brows : pack.browsLashes;
        appendLashesAndBrowsSide(pack.browsLashes, browTarget, p, leftF);
        appendLashesAndBrowsSide(pack.browsLashes, browTarget, p, rightF);
        if (!pack.browsLashes.faces.empty()) pack.browsLashes.orient(true);
        if (p.separateBrowsMesh && !pack.brows.faces.empty()) pack.brows.orient(true);
    }

    return pack;
}

// =============================================================================
// COMMERCIAL EYE OPTICAL TEXTURE & MAP SYNTHESIZER (Stage 4 PBR + MToon 1.0)
// Generates BaseColor, MToon Shade, Concave-Caustic Normal, ORM, Lower-Iris
// Crescent Emissive, and Dual-Lobe Cornea Matcap directly from IrisBakeParams.
// =============================================================================
inline IrisMapSet bakeIrisMaps(const IrisBakeParams& bp = {}, int size = 512, int matcapSize = 256) {
    using detail::toU8;
    int W = (std::max)(64, size);
    int H = W;
    IrisMapSet out;
    auto allocImg = [](ImageRGBA8& img, int w, int h) {
        img.width = w; img.height = h;
        img.rgba.assign(size_t(w) * size_t(h) * 4, 255);
    };
    allocImg(out.baseColor,   W, H);
    allocImg(out.shadeColor,  W, H);
    allocImg(out.normalMap,   W, H);
    allocImg(out.ormMap,      W, H);
    allocImg(out.emissiveMap, W, H);

    const double invW = 1.0 / double(W);
    const double ay = detail::effectiveIrisAspectY(bp.irisAngleDeg, bp.irisAspectY);
    const double rLimb = (std::max)(0.05, effectiveIrisUvRadius(bp.irisUvRadius, ay));
    const double invAy = 1.0 / ay;
    const double invRLimb = 1.0 / rLimb;
    const double invRLimbAy = invRLimb * invAy;
    const double rPupil = std::clamp(bp.pupilRadiusFrac, 0.10, 0.65);

    auto evalPupilField = [&](double nx, double ny, double r, double c4) -> double {
        switch (bp.pupilShape) {
            case PupilShape::Oval:    return std::sqrt((nx * 1.15) * (nx * 1.15) + (ny * 0.90) * (ny * 0.90));
            case PupilShape::Slit:    return std::sqrt((nx * 2.65) * (nx * 2.65) + (ny * 0.72) * (ny * 0.72));
            case PupilShape::Diamond: return (std::abs(nx) * 1.15 + std::abs(ny) * 0.92) * 0.85;
            case PupilShape::Star:    return r * (1.0 + 0.32 * c4);
            case PupilShape::Round:
            default:                  return r;
        }
    };

    struct PreparedCatchlight {
        double u, v, ca, sa, invRx, invRy, intensity, rOuter, rInner;
        bool hardEdge;
    };
    vector<PreparedCatchlight> preparedCL;
    preparedCL.reserve(bp.catchlights.size());
    for (const auto& cl : bp.catchlights) {
        double a = rad(cl.angleDeg);
        double rOut = 1.0 + cl.softness;
        double rIn  = (std::max)(0.0, 1.0 - cl.softness);
        preparedCL.push_back({
            cl.u, cl.v, std::cos(a), std::sin(a),
            1.0 / (std::max)(1e-4, cl.rx), 1.0 / (std::max)(1e-4, cl.ry),
            cl.intensity, rOut, rIn, (cl.softness <= 1e-6 || std::abs(rOut - rIn) <= 1e-6)
        });
    }
    const bool hasCatchlights = !preparedCL.empty();
    const bool hasLimbal = (bp.limbalWidth > 1e-6);
    const double limbLo = 1.0 - bp.limbalWidth * 1.35;
    const double limbHi = 1.0 - bp.limbalWidth * 0.55;

    // Precompute column-invariant u / nx / nx^2 arrays outside y loop
    const size_t wSz = size_t(W);
    vector<double> uTab(wSz), nxTab(wSz), nx2Tab(wSz);
    for (int x = 0; x < W; ++x) {
        double u = (x + 0.5) * invW;
        double nx = (u - 0.5) * invRLimb;
        uTab[size_t(x)]   = u;
        nxTab[size_t(x)]  = nx;
        nx2Tab[size_t(x)] = nx * nx;
    }

    // Precompute compact 512-entry linear-interpolated radial & s3 trig LUTs (max interp error < 1.5e-5,
    // eliminating ALL std::sin / std::cos / std::atan2 calls inside the W*H inner pixel loop!)
    constexpr int kLutN = 512;
    constexpr double kMaxR = 1.04;
    constexpr double kInvMaxR = double(kLutN) / kMaxR;
    struct RadTrig {
        double s16, c16;   // sin/cos(1.6 * r)
        double s19, c19;   // sin/cos(0.7 - 3.1 * r)
        double s44, c44;   // sin/cos(4.4 * r)
        double s50, c50;   // sin/cos(5.0 * r)
        double s24, c24;   // sin/cos(2.4 * r)
        double s18, c18;   // sin/cos(1.8 * r)
    };
    vector<RadTrig> radLut(size_t(kLutN + 2));
    for (int i = 0; i <= kLutN + 1; ++i) {
        double rVal = double((std::min)(i, kLutN)) * (kMaxR / double(kLutN));
        radLut[size_t(i)] = {
            std::sin(1.6 * rVal),        std::cos(1.6 * rVal),
            std::sin(0.7 - 3.1 * rVal),  std::cos(0.7 - 3.1 * rVal),
            std::sin(4.4 * rVal),        std::cos(4.4 * rVal),
            std::sin(5.0 * rVal),        std::cos(5.0 * rVal),
            std::sin(2.4 * rVal),        std::cos(2.4 * rVal),
            std::sin(1.8 * rVal),        std::cos(1.8 * rVal)
        };
    }
    struct S3Trig { double s, c; };
    vector<S3Trig> s3Lut(size_t(kLutN + 2));
    for (int i = 0; i <= kLutN + 1; ++i) {
        double tVal = -1.0 + 2.0 * (double((std::min)(i, kLutN)) / double(kLutN));
        s3Lut[size_t(i)] = {std::sin(2.2 * tVal), std::cos(2.2 * tVal)};
    }

    auto fastU8 = [](double val) -> std::uint8_t {
        double cv = std::isfinite(val) ? sat(val) : 0.0;
        return static_cast<std::uint8_t>(std::clamp(int(cv * 255.0 + 0.5), 0, 255));
    };

    auto bakeRowRange = [&](int yBeg, int yEnd) {
    for (int y = yBeg; y < yEnd; ++y) {
        double v = (y + 0.5) * invW; // 0 = top, 1 = bottom
        double dy = v - 0.5;         // +dy = lower iris, -dy = upper iris
        double ny = dy * invRLimbAy;
        double ny2 = ny * ny;
        bool rowCouldHitIris = (std::abs(ny) < 1.03);

        // Row-invariant iris color & shading precomputations
        double yGrad = sat(0.5 + 0.5 * ny);
        V irisBaseCol = mix(bp.irisUpperRgb, bp.irisMidRgb, smooth(0.10, 0.62, yGrad));
        double lowerNy = smooth(0.08, 0.74, ny);
        double topShade = smooth(0.15, -0.78, ny) * bp.upperLidShade;
        double oneMinusTopShade = 1.0 - topShade;

        const size_t rowOff = size_t(y) * size_t(W) * 4;
        for (int x = 0; x < W; ++x) {
            const size_t sx = size_t(x);
            double nx = nxTab[sx];
            double r  = std::sqrt(nx2Tab[sx] + ny2);

            // 1. Sclera base (gentle soft cool vignette reaching full shading inside [0, 1]^2)
            double scleraEdge = smooth(0.98, 1.25, r);
            V col = mix(bp.scleraRgb, bp.scleraEdgeRgb, scleraEdge * 0.65);

            // 2. Iris interior mask (smooth 2-pixel anti-aliased limbal boundary)
            double irisMask = rowCouldHitIris ? smooth(1.03, 0.96, r) : 0.0;
            double emitStrength = 0.0;
            double ao = (r < 1.35) ? (1.0 - 0.14 * gauss((r - 0.99) / 0.10, 1.0)) : 1.0; // Subtle limbal sulcus micro-AO
            double rough = bp.baseRoughness;
            V nrm{0.0, 0.0, 1.0};

            if (irisMask > 1e-4) {
                double limbalBand = hasLimbal
                    ? (smooth(1.02, 0.97, r) * smooth(limbLo, limbHi, r))
                    : 0.0;

                // Exact Chebyshev angle recurrences from (c1, s1) = (nx/r, ny/r) -> ZERO atan2 / sin / cos!
                double invR = (r > 1e-9) ? (1.0 / r) : 0.0;
                double c1 = (r > 1e-9) ? (nx * invR) : 1.0;
                double s1 = (r > 1e-9) ? (ny * invR) : 0.0;
                double c2 = 2.0 * c1 * c1 - 1.0,  s2 = 2.0 * s1 * c1;
                double c3 = 2.0 * c1 * c2 - c1,   s3 = 2.0 * c1 * s2 - s1;
                double c4 = 2.0 * c2 * c2 - 1.0,  s4 = 2.0 * s2 * c2;
                double c7 = c4 * c3 - s4 * s3,    s7 = s4 * c3 + c4 * s3;
                double c8 = 2.0 * c4 * c4 - 1.0,  s8 = 2.0 * s4 * c4;
                double c9 = c7 * c2 - s7 * s2,    s9 = s7 * c2 + c7 * s2;
                double c11 = c9 * c2 - s9 * s2,   s11 = s9 * c2 + c9 * s2;
                double c14 = 2.0 * c7 * c7 - 1.0, s14 = 2.0 * s7 * c7;
                double c19 = c11 * c8 - s11 * s8, s19 = s11 * c8 + c11 * s8;
                double c26 = c19 * c7 - s19 * s7, s26 = s19 * c7 + c19 * s7;
                double c37 = c26 * c11 - s26 * s11, s37 = s26 * c11 + c26 * s11;

                // Linear-interpolated radial & s3 phase lookups
                double rPos = std::clamp(r * kInvMaxR, 0.0, double(kLutN));
                int rIdx = int(rPos);
                double rFrac = rPos - double(rIdx);
                const RadTrig& rt0 = radLut[size_t(rIdx)];
                const RadTrig& rt1 = radLut[size_t(rIdx + 1)];
                double s16 = mix(rt0.s16, rt1.s16, rFrac), c16 = mix(rt0.c16, rt1.c16, rFrac);
                double s19r = mix(rt0.s19, rt1.s19, rFrac), c19r = mix(rt0.c19, rt1.c19, rFrac);
                double s44 = mix(rt0.s44, rt1.s44, rFrac), c44 = mix(rt0.c44, rt1.c44, rFrac);
                double s50 = mix(rt0.s50, rt1.s50, rFrac), c50 = mix(rt0.c50, rt1.c50, rFrac);
                double s24 = mix(rt0.s24, rt1.s24, rFrac), c24 = mix(rt0.c24, rt1.c24, rFrac);
                double s18 = mix(rt0.s18, rt1.s18, rFrac), c18 = mix(rt0.c18, rt1.c18, rFrac);

                double s3Pos = std::clamp((s3 + 1.0) * (0.5 * double(kLutN)), 0.0, double(kLutN));
                int s3Idx = int(s3Pos);
                double s3Frac = s3Pos - double(s3Idx);
                double sA = mix(s3Lut[size_t(s3Idx)].s, s3Lut[size_t(s3Idx + 1)].s, s3Frac);
                double cA = mix(s3Lut[size_t(s3Idx)].c, s3Lut[size_t(s3Idx + 1)].c, s3Frac);
                double sP11 = sA * c16 + cA * s16;
                double cP11 = cA * c16 - sA * s16;

                // Layered commercial anime iris stroma: broad jewel petals + fine organic fibers
                double petal = 0.55 * (s11 * cP11 + c11 * sP11)
                             + 0.30 * (c19 * c19r - s19 * s19r)
                             + 0.15 * (s37 * c44  + c37 * s44);
                double crypt = 0.5 + 0.5 * (s7 * c50 + c7 * s50);
                double fiberEnv = smooth(rPupil * 0.88, rPupil + 0.15, r) * smooth(0.98, 0.74, r);
                double fiberMod = 1.0 + bp.fiberStrength * (petal * (0.65 + 0.35 * crypt)) * fiberEnv;
                V irisCol{sat(irisBaseCol.x * fiberMod), sat(irisBaseCol.y * fiberMod), sat(irisBaseCol.z * fiberMod)};

                // Delicate crystalline collarette / jewel ring encircling the pupil + lower sparkle flecks
                double colRing = gauss((r - (rPupil + 0.16)) / 0.075, 1.0) * (0.72 + 0.28 * c9);
                irisCol = mix(irisCol, bp.collaretteRgb, colRing * 0.36);

                // Lower-iris stylized caustic crescent glow (AAA anime jewel-eye signature!)
                double lowerArc = lowerNy * smooth(0.94, 0.70, r) * smooth(rPupil * 0.96, rPupil + 0.22, r);
                double crescent = lowerArc * (0.76 - 0.24 * c2); // cos(2*(ang - pi/2)) == -cos(2*ang)
                // Subtle crystalline lower-arc shimmer nodes
                double st = sat(0.5 + 0.5 * (c14 * c24 + s14 * s24));
                double st3 = st * st * st;
                double sparkle = lowerArc * (st3 * st3) * 0.30;
                irisCol = mix(irisCol, bp.irisLowerGlowRgb, sat((crescent + sparkle) * bp.lowerGlowPower));
                emitStrength = sat((crescent + sparkle * 0.6) * bp.emissiveGain);

                // Intrinsic soft upper-lid iris darkening (enhances jewel contrast under top lashes)
                irisCol = irisCol * oneMinusTopShade;

                // Crisp dark outer limbal ring
                irisCol = mix(irisCol, bp.limbalRgb, limbalBand * 0.88);

                // Configurable pupil core
                double pDist = evalPupilField(nx, ny, r, c4);
                double pupilMask = smooth(rPupil + 0.04, rPupil - 0.03, pDist);
                irisCol = mix(irisCol, bp.pupilRgb, pupilMask);
                emitStrength *= (1.0 - pupilMask);

                col = mix(col, irisCol, irisMask);

                // Concave-dish caustic tangent-space normal with exact elliptical /ay vertical derivative!
                // Because evalEyeUV maps +Y_local to v=0 (PNG top), MikkTSpace bitangent B=dP/dv points
                // downward (-Y_local). Scaling ty by invAy = 1/ay matches the true UV-space gradient of
                // the elliptical iris dish and angular stroma fibers.
                double bowlSlope = bp.concaveNormalK * smooth(1.02, 0.82, r) * smooth(0.05, 0.35, r);
                double invRNormal = (r > 1e-4) ? invR : 0.0;
                double fiberDeriv = bp.fiberStrength * 0.22 * fiberEnv * (c26 * c18 - s26 * s18);
                double tx = (-nx * invRNormal) * bowlSlope + (-ny * invRNormal) * fiberDeriv;
                double ty = ((-ny * invRNormal) * bowlSlope + (+nx * invRNormal) * fiberDeriv) * invAy;
                double tz = std::sqrt((std::max)(0.15, 1.0 - (std::min)(0.85, tx * tx + ty * ty)));
                nrm = unit(V{tx, ty, tz});
                ao = mix(ao, 0.84, pupilMask * 0.5 + topShade * 0.4);
                rough = mix(bp.baseRoughness, bp.baseRoughness * 0.72, irisMask);
            }

            // 3. Optional explicit reference-matched catchlights (strictly opt-in!)
            if (hasCatchlights) {
                double u = uTab[sx];
                for (const auto& cl : preparedCL) {
                    double lx = u - cl.u, ly = v - cl.v;
                    double rx = (lx * cl.ca - ly * cl.sa) * cl.invRx;
                    double ry = (lx * cl.sa + ly * cl.ca) * cl.invRy;
                    double d = std::sqrt(rx * rx + ry * ry);
                    double aaW = (std::max)(1e-3, invW * (std::max)(cl.invRx, cl.invRy));
                    double rOut = (std::max)(cl.rOuter, 1.0 + aaW);
                    double rIn  = (std::min)(cl.rInner, (std::max)(0.0, 1.0 - aaW));
                    double mask = cl.hardEdge ? smooth(1.0 + aaW, 1.0 - aaW, d) : smooth(rOut, rIn, d);
                    double hl = mask * cl.intensity;
                    col = {sat(col.x + hl), sat(col.y + hl), sat(col.z + hl)};
                    emitStrength = sat(emitStrength + hl * 0.35);
                }
            }

            // 4. MToon 1.0 cool-shifted shade color (keeps lower iris glowing gently in shadow!)
            const bool hasEmit = (emitStrength > 0.0) || hasCatchlights;
            V shade = hasEmit
                ? V{
                    sat(col.x * 0.74 + bp.irisLowerGlowRgb.x * emitStrength * 0.18),
                    sat(col.y * 0.75 + bp.irisLowerGlowRgb.y * emitStrength * 0.18),
                    sat(col.z * 0.84 + bp.irisLowerGlowRgb.z * emitStrength * 0.22)
                  }
                : V{sat(col.x * 0.74), sat(col.y * 0.75), sat(col.z * 0.84)};

            const size_t idx = rowOff + sx * 4;
            out.baseColor.rgba[idx + 0]   = fastU8(col.x);
            out.baseColor.rgba[idx + 1]   = fastU8(col.y);
            out.baseColor.rgba[idx + 2]   = fastU8(col.z);
            out.baseColor.rgba[idx + 3]   = 255;

            out.shadeColor.rgba[idx + 0]  = fastU8(shade.x);
            out.shadeColor.rgba[idx + 1]  = fastU8(shade.y);
            out.shadeColor.rgba[idx + 2]  = fastU8(shade.z);
            out.shadeColor.rgba[idx + 3]  = 255;

            out.normalMap.rgba[idx + 0]   = fastU8(nrm.x * 0.5 + 0.5);
            out.normalMap.rgba[idx + 1]   = fastU8(nrm.y * 0.5 + 0.5);
            out.normalMap.rgba[idx + 2]   = fastU8(nrm.z * 0.5 + 0.5);
            out.normalMap.rgba[idx + 3]   = 255;

            out.ormMap.rgba[idx + 0]      = fastU8(ao);
            out.ormMap.rgba[idx + 1]      = fastU8(rough);
            out.ormMap.rgba[idx + 2]      = 0;
            out.ormMap.rgba[idx + 3]      = 255;

            if (hasEmit && emitStrength > 0.0) {
                out.emissiveMap.rgba[idx + 0] = fastU8(bp.irisLowerGlowRgb.x * emitStrength);
                out.emissiveMap.rgba[idx + 1] = fastU8(bp.irisLowerGlowRgb.y * emitStrength);
                out.emissiveMap.rgba[idx + 2] = fastU8(bp.irisLowerGlowRgb.z * emitStrength);
            } else {
                out.emissiveMap.rgba[idx + 0] = 0;
                out.emissiveMap.rgba[idx + 1] = 0;
                out.emissiveMap.rgba[idx + 2] = 0;
            }
            out.emissiveMap.rgba[idx + 3] = 255;
        }
    }
    };

    auto detectEyeBakeWorkers = []() -> unsigned {
        auto parseEnv = [](const char* raw, unsigned& outThreads) -> bool {
            if (raw == nullptr || *raw == '\0') return false;
            char* endp = nullptr;
            const long parsed = std::strtol(raw, &endp, 10);
            if (endp == raw) return false;
            while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
            if (*endp != '\0' || parsed < 0L) return false;
            outThreads = (parsed == 0L) ? 1u : ((parsed >= 16L) ? 16u : static_cast<unsigned>(parsed));
            return true;
        };
#if defined(_MSC_VER)
        {
            char* raw = nullptr;
            size_t len = 0;
            if (_dupenv_s(&raw, &len, "AVATAR_THREADS") == 0 && raw != nullptr) {
                std::string val(raw);
                std::free(raw);
                unsigned envThreads = 1u;
                if (parseEnv(val.c_str(), envThreads)) return envThreads;
            } else if (raw != nullptr) {
                std::free(raw);
            }
        }
#else
        if (const char* raw = std::getenv("AVATAR_THREADS"); raw != nullptr) {
            unsigned envThreads = 1u;
            if (parseEnv(raw, envThreads)) return envThreads;
        }
#endif
        unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0u) hw = 4u;
#if defined(__linux__)
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);
        if (sched_getaffinity(0, sizeof(cpuset), &cpuset) == 0) {
            const int affCount = CPU_COUNT(&cpuset);
            if (affCount > 0) hw = (std::min)(hw, static_cast<unsigned>(affCount));
        }
#endif
        return (std::min)(16u, (std::max)(1u, hw));
    };

    const unsigned nThreads = (H >= 64 && int64_t(W) * int64_t(H) >= 16384LL) ? detectEyeBakeWorkers() : 1u;
    if (nThreads <= 1u) {
        bakeRowRange(0, H);
    } else {
        struct ThreadJoinGuard {
            vector<std::thread>& workers;
            explicit ThreadJoinGuard(vector<std::thread>& w) noexcept : workers(w) {}
            ~ThreadJoinGuard() noexcept {
                for (auto& th : workers) {
                    if (th.joinable()) {
                        try { th.join(); } catch (...) {}
                    }
                }
            }
            ThreadJoinGuard(const ThreadJoinGuard&) = delete;
            ThreadJoinGuard& operator=(const ThreadJoinGuard&) = delete;
        };
        const int targetChunks = static_cast<int>(nThreads * 4u);
        const int grain = (std::min)(H, (std::max)(4, H / (std::max)(1, targetChunks)));
        const unsigned maxUseful = static_cast<unsigned>(1 + (H - 1) / grain);
        const unsigned activeThreads = (std::min)(nThreads, maxUseful);
        if (activeThreads <= 1u) {
            bakeRowRange(0, H);
        } else {
            std::atomic<int> nextY{0};
            std::atomic<bool> errClaimed{false};
            std::exception_ptr workerErr;
            auto runWorker = [&]() noexcept {
                try {
                    while (!errClaimed.load(std::memory_order_relaxed)) {
                        const int beg = nextY.fetch_add(grain, std::memory_order_relaxed);
                        if (beg >= H) break;
                        const int end = (std::min)(H, beg + grain);
                        bakeRowRange(beg, end);
                    }
                } catch (...) {
                    if (!errClaimed.exchange(true, std::memory_order_acq_rel)) {
                        workerErr = std::current_exception();
                    }
                }
            };
            {
                vector<std::thread> workers;
                workers.reserve(activeThreads - 1u);
                ThreadJoinGuard joinGuard(workers);
                for (unsigned t = 0; t + 1u < activeThreads; ++t) {
                    try {
                        workers.emplace_back(runWorker);
                    } catch (const std::system_error&) {
                        break;
                    }
                }
                runWorker();
            }
            if (workerErr) std::rethrow_exception(workerErr);
        }
    }

    // 5. Dual-lobe Studio Cornea Matcap (VRM 1.0 MToon matcapTexture for dynamic eye sparkle!)
    int MW = (std::max)(64, matcapSize);
    allocImg(out.corneaMatcap, MW, MW);
    const double invMW = 1.0 / double(MW);
    const size_t mwSz = static_cast<size_t>(MW);
    vector<double> mNx(mwSz), mNx2(mwSz);
    for (int x = 0; x < MW; ++x) {
        double nx = 2.0 * ((x + 0.5) * invMW) - 1.0;
        mNx[size_t(x)] = nx;
        mNx2[size_t(x)] = nx * nx;
    }
    for (int y = 0; y < MW; ++y) {
        double ny = 1.0 - 2.0 * ((y + 0.5) * invMW); // +1 top, -1 bottom
        double ny2 = ny * ny;
        double rimY = 0.28 * smooth(-0.15, 0.72, ny);
        double d1y2 = sq((ny - 0.36) / 0.15);
        double d2y2 = sq((ny + 0.34) / 0.09);
        const size_t rowOff = size_t(y) * size_t(MW) * 4;
        for (int x = 0; x < MW; ++x) {
            const size_t sx = size_t(x);
            double r2 = mNx2[sx] + ny2;
            const size_t idx = rowOff + sx * 4;
            if (r2 >= 1.0201) {
                out.corneaMatcap.rgba[idx + 0] = 0;
                out.corneaMatcap.rgba[idx + 1] = 0;
                out.corneaMatcap.rgba[idx + 2] = 0;
                out.corneaMatcap.rgba[idx + 3] = 255;
                continue;
            }
            double nx = mNx[sx];
            double radLen = std::sqrt(r2);
            double diskMask = smooth(1.01, 0.91, radLen);
            double nz = std::sqrt((std::max)(0.0, 1.0 - (std::min)(1.0, r2)));
            double fres = std::pow(1.0 - nz, 3.4) * diskMask;

            // Primary crisp upper-left studio window catchlight
            double d1 = std::sqrt(sq((nx + 0.34) / 0.21) + d1y2);
            double hl1 = smooth(1.12, 0.30, d1) * 0.95 * diskMask;
            // Secondary subtle lower-right bounce sparkle
            double d2 = std::sqrt(sq((nx - 0.30) / 0.12) + d2y2);
            double hl2 = smooth(1.15, 0.30, d2) * 0.44 * diskMask;
            // Soft wet Fresnel rim + gentle horizon sky sheen (zero corner bleed outside sphere!)
            double val = sat(hl1 + hl2 + fres * rimY);

            out.corneaMatcap.rgba[idx + 0] = fastU8(val);
            out.corneaMatcap.rgba[idx + 1] = fastU8(sat(val * 0.99));
            out.corneaMatcap.rgba[idx + 2] = fastU8(sat(val * 1.02));
            out.corneaMatcap.rgba[idx + 3] = 255;
        }
    }

    // 6. Stationary Upper-Eyelid Cast-Shadow Map (RGBA8 BLEND texture for Eye_Shadow overlay)
    int SW = 128;
    allocImg(out.eyeShadowMap, SW, SW);
    const double invSW = 1.0 / double(SW);
    vector<double> uFeatherTab(static_cast<size_t>(SW));
    for (int x = 0; x < SW; ++x) {
        double u = (x + 0.5) * invSW; // 0 inner canthus -> 1 outer canthus
        uFeatherTab[size_t(x)] = smooth(0.0, 0.16, u) * smooth(1.0, 0.84, u);
    }
    const std::uint8_t shR = toU8(bp.eyeShadowRgb.x);
    const std::uint8_t shG = toU8(bp.eyeShadowRgb.y);
    const std::uint8_t shB = toU8(bp.eyeShadowRgb.z);
    for (int y = 0; y < SW; ++y) {
        double v = (y + 0.5) * invSW; // 0 = upper lid arch (strongest shadow), 1 = soft fade to 0
        double vAlpha = std::pow(smooth(1.0, 0.04, v), 1.85) * bp.eyeShadowOpacity;
        const size_t rowOff = size_t(y) * size_t(SW) * 4;
        for (int x = 0; x < SW; ++x) {
            const size_t sx = size_t(x);
            const size_t idx = rowOff + sx * 4;
            out.eyeShadowMap.rgba[idx + 0] = shR;
            out.eyeShadowMap.rgba[idx + 1] = shG;
            out.eyeShadowMap.rgba[idx + 2] = shB;
            out.eyeShadowMap.rgba[idx + 3] = fastU8(sat(vAlpha * uFeatherTab[sx]));
        }
    }

    return out;
}

} // namespace avatar::eye_template

#endif // AVATAR_EYE_TEMPLATE_HPP
