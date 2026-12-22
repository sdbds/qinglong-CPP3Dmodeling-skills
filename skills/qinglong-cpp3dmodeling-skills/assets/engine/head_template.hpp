#pragma once
#ifndef AVATAR_HEAD_TEMPLATE_HPP
#define AVATAR_HEAD_TEMPLATE_HPP
// Commercial-Grade Parametric Anime Base Head Quad-Cage Module (C++17, built on subdiv.hpp)
//
// Provides a reusable, 100% character-agnostic commercial anime head foundation so new
// avatars never start from crude sphere/cylinder approximations. Calibrated to standard
// AAA anime head anatomy (all coordinates in millimetres, Y-up, +Z forward):
//   - Spherical cranial dome (zero flat top truncation) & seamless submental jaw-to-neck
//     transition (zero horizontal rear skull step; supports open neck ring for Stage 4 bridge).
//   - Smooth anime midline S-profile: rounded forehead -> gentle glabella dip -> dainty
//     rounded nose tip -> concave philtrum -> upper lip peak -> soft lip parting ->
//     lower lip cushion -> subtle labiomental dip -> soft rounded V-chin.
//   - Continuously convex anime cheek-to-jaw cross-sections (zero concave gaunt pinch,
//     zero needle chin, < 10 deg cheek normal transition).
//   - Outward-canted recessed 3D orbital vaults (14-22 deg cant; exact sphere-clearance
//     eyelid rim flush with lower cheek -> zero eyebag shadow, full 3/4 & 90 deg visibility).
//   - Independent spherical eyeballs with physically recessed concave-dish iris bowls
//     (1.8-2.4 mm depth) for natural optical parallax + undistorted planar-frontal iris UVs.
//   - Sculpted 3D anatomical anime ears (optional via buildEars=false for kemonomimi).
//   - Recessed 3D oral cavity with curved upper/lower dental arches & tongue.
//   - Surface-projected flared winged upper lashes, double-eyelid crease, lower-lash ticks,
//     and arched brow strips with guaranteed positive clearance.
//   - C1-smooth stylized anime face normal solver (eliminates 90 deg side-light cheek scars).
//   - Crown-whorl hair-lock & soft-beret headwear helpers preventing blunt exposed root stubs
//     and oversized helmet-like hats.
//
// Usage:
//   avatar::head_template::HeadParams hp;
//   // Fit hp fields directly from views/head_front.png & views/head_left.png measurements:
//   hp.chinY = 1425.0; hp.headHeight = 216.0; hp.eyeCantDeg = 18.0; ...
//   auto pack = avatar::head_template::build(hp);
//   // pack.face, pack.eyeL, pack.eyeR, pack.mouthInner, pack.browsLashes, pack.leftEyeCenter, ...

#include "subdiv.hpp"
#include "eye_common.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

namespace avatar::head_template {

inline double rad(double deg) { return deg * pi / 180.0; }
inline double smooth(double a, double b, double x) {
    if (std::abs(b - a) < 1e-12) return (x >= b) ? 1.0 : 0.0;
    double t = sat((x - a) / (b - a));
    return t * t * (3.0 - 2.0 * t);
}
inline double smootherstep(double a, double b, double x) {
    if (std::abs(b - a) < 1e-12) return (x >= b) ? 1.0 : 0.0;
    double t = sat((x - a) / (b - a));
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}
inline double gauss(double x, double w) {
    if (!std::isfinite(w)) return 0.0;
    const double aw = std::abs(w);
    if (aw <= 1e-12) return 0.0;
    return bell(x / (std::max)(aw, 1e-12));
}

enum class HeadArchetype : int {
    AnimeStandard  = 0,
    AnimeMoeChibi  = 1,
    AnimeSharpMale = 2,
    SemiRealistic  = 3
};

enum class NoseStyle : int {
    DaintyAnime   = 0,
    MoeButton     = 1,
    DefinedBridge = 2
};

using avatar::eye_common::EyeApertureShape;
using avatar::eye_common::LidContourControl;
using avatar::eye_common::CustomLashTuft;

enum class EyeLashPreset : int {
    ClassicAnime       = 0, // Balanced classic anime almond + soft winged upper lash
    BoldMoeDoll        = 1, // Plump big-eyed moe dome + plush continuous crescent lash
    SleekCatEye        = 2, // Sharp pointed almond + sleek razor horizontal cat-eye wing & closed outer pocket
    IdolGraphic        = 3, // Bright upturned idol oval + bold graphic sculpted arch, outer wing & upper accent horn
    DramaticDoubleWing = 4, // Wide dramatic fox/cat-eye + extended graphic wing, wide spikes & center-bottom V-cluster
    DreamyFeathered    = 5, // Soft flat-top dreamy eye + 2-tier layered upper band, diagonal feathers & soft drooping tail
    CoolHalfLidded     = 6, // Slender horizontal cool/stoic almond + whisper-thin minimal lash & crisp short flick
    RealisticCurled    = 7  // Semi-realistic eye + 3D forward-and-upward curling fanned multi-tuft eyelash fringe
};

struct HeadParams {
    // Primary cranial envelope (mm, Y-up, +Z forward)
    double chinY          = 1428.0; // Lowest anterior chin Y
    double headHeight     = 218.0;  // Chin apex to bare skull crown (hair adds +12-20 mm above)
    double headHalfW      = 71.0;   // Bizygomatic / temple half-width
    double craniumCenterZ = 16.0;   // Sagittal center Z of cranium
    double faceFrontZ     = 104.0;  // Anterior cheek/forehead plane Z (before nose tip projection)
    double occiputBackZ   = -74.0;  // Rear occiput Z

    // Cheek & jawline styling (0..1)
    double jawVSharpness     = 0.48;   // 0 = soft round oval, 0.48 = commercial anime V-oval, 1.0 = slender V
    double cheekFullness     = 0.56;   // Smooth convex lower-cheek crescent fullness (prevents gaunt pinch)
    double chinRoundness     = 0.62;   // Soft rounded chin apex (>0.65 also gently rounds frontal chin arc)
    double chinBowlRoundness = 0.0;    // [0..1] blends frontal lower-jaw curve from anime V-parabola toward circular U-shaped moe/chibi baby chin!

    // Dainty anime nose & philtrum profile (mm relative to faceFrontZ)
    double noseHeightFrac = 0.285;  // Fraction of headHeight above chinY (~62 mm)
    double noseProjection = 11.8;   // Dainty nose tip proud of philtrum (keep 10-14 mm; never 22 mm wedge!)
    double noseUpturnMm   = 1.2;    // Subtle youthful tip lift
    double noseWidthMm    = 7.8;    // Soft nasal tip half-width

    // Sculpted delicate anime lips & mouth
    double mouthHeightFrac = 0.148; // Fraction of headHeight above chinY (~32 mm)
    double mouthHalfW      = 11.2;  // Delicate neutral anime mouth half-width (22.4 mm full width)
    double upperLipPeakMm  = 4.2;   // Upper lip forward of lower lip (graceful anime profile overbite)
    double lowerLipProjMm  = 5.8;   // Lower lip cushion forward of chin

    // Outward-canted 3D orbital sockets & concave-dish eyeballs
    double eyeHeightFrac   = 0.435; // Eye center height fraction above chinY (~95 mm)
    double eyeCenterX      = 31.5;  // Interpupillary half-distance
    double eyeHalfW        = 16.8;  // Visible eye opening half-width (~33.6 mm wide)
    double eyeUpperH       = 11.2;  // Tall expressive anime upper lid height above eye center
    double eyeLowerH       = 8.0;   // Lower lid depth below eye center (~19.2 mm total height)
    double           eyeTiltDeg            = 3.5;   // Subtle almond outer-corner lift (0 = level, 5-7 = sharp/cool)
    double           eyeCantDeg            = 17.5;  // Outward orbital sweep (14-20 deg; keep moderate for symmetrical front view!)
    double           outerCanthusWrapDeg   = 0.0;   // Extra asymmetric sphere wrap on outer half (u > 0, 8-16 deg): full 90-deg profile eye depth without skewing front view!
    double           gazeCantFactor        = 0.58;  // Scales cant & outer wrap follow for focused forward eye contact!
    double           irisOffsetXMm         = 0.0;   // Medial/inward horizontal pupil shift toward nose (+mm = convergent front focus, -mm = outward)
    double           eyeUpperPeakShiftU      = 0.0;   // Horizontal shift of upper lid arch peak ([-0.35..+0.35]: + = outer, - = inner; all shapes)
    double           eyeUpperArchFullness    = 0.0;   // Upper-lid shoulder fullness ([-0.45..+0.90]: + = broader dome, - = sharper taper; all shapes)
    double           eyeUpperOuterSlope      = 0.0;   // Outer upper-lid downward/upward slope ([-0.45..+0.45]: - = sleek sharp drop, + = open lift)
    double           eyeUpperFlatness        = 0.0;   // Upper-lid ceiling flattening ([0..0.65]: + = soft flat-top / dreamy / half-lidded upper rim!)
    double           eyeLowerFlatness        = 0.0;   // Lower-lid bowl flattening ([-0.25..+0.60]: + = sleek flat anime lower rim, - = deeper round bowl)
    double           eyeLowerPeakShiftU      = 0.0;   // Horizontal shift of lower-lid lowest point ([-0.35..+0.35]: - = medial cat-eye sweep, + = lateral tareme)
    double           eyeInnerCornerSharpness = 0.0;   // Inner tear-duct corner pinch ([0..1]: 0=round ellipse, 0.7=crisp pointed almond; SharpAlmond defaults >=0.60)
    double           eyeOuterCornerSharpness = 0.0;   // Outer canthus corner pinch ([0..1]: 0=round ellipse, 0.8=razor cat-eye corner; SharpAlmond defaults >=0.75)
    double           eyeInnerCanthusDropMm   = 0.0;   // Vertical offset at inner tear-duct corner ([-5.0..+6.0] mm; + = downward drop)
    double           eyeOuterCanthusDropMm   = 0.0;   // Vertical offset at outer canthus corner ([-5.0..+6.0] mm; + = tareme drop, - = tsurime lift)
    vector<LidContourControl> customLidContour{};     // Optional freeform Gaussian lid contour overrides (empty = pure analytical shape)
    double eyeballRadius   = 21.5;  // Eyeball sphere radius (mm)
    double irisAngleDeg    = 27.0;  // Half-cone angle of colored iris disc on eyeball
    double irisConcaveMm   = 2.1;   // Physical concave-dish iris bowl depth (mm) for optical parallax

    // Lashes, double-lid crease & brows
    double lashThicknessMm = 2.3;   // Crisp bold anime upper lash core thickness
    double lashWingLenMm   = 6.8;   // Outer anime wing extension past outer canthus
    int    lowerLashTicks  = 3;     // Tapered lower-lash ticks per eye (0..5)
    double browOffsetYMm   = 19.5;  // Brow arch height above eye center
    double browSlopeDeg    = 5.0;   // Positive = gentle upward arch, negative = soft worried slope
    double browWidthMm     = std::numeric_limits<double>::quiet_NaN(); // Brow ribbon width (mm; NaN = auto 1.28 * scH; use 0.65-1.0 for delicate bangs-covered anime line brows)

    // Sculpted 3D anatomical ears (tucked close to temporal plane, never wide jug handles)
    bool   buildEars       = true;  // Set false for kemonomimi/non-human characters without human temporal ears
    double earHeightFrac   = 0.425; // Ear vertical center above chinY
    double earHeightMm     = 45.0;  // Vertical ear height (~nose base to brow)
    double earDepthMm      = 22.0;  // Anterior-posterior ear span
    double earProjectionMm = 11.8;  // Natural lateral projection beyond temporal skull
    double earTiltDeg      = 13.0;  // Natural backward ear tilt

    // Seamless anatomical submental jaw & neck stub (supports Stage 4 torso bridge!)
    bool   openNeckBottom  = false; // True leaves open neck ring for body bridge; false caps cleanly
    double neckBottomY     = std::numeric_limits<double>::quiet_NaN(); // NaN = auto (chinY - headHeight * 0.23)
    double neckCenterZ     = 5.0;   // Neck axis Z (slightly behind cranium center)
    double neckRadiusX     = 33.5;  // Graceful anime neck half-width (~67 mm diameter)
    double neckRadiusZ     = 34.5;

    // Subdivision & mesh detail
    int    faceSubdivLevels = 1;    // 1 = ~13k Face tris (silky commercial hero quality); 2 = ~52k

    // Archetype, cheek/jaw fullness, side-profile relief, expression & large-eye lens tuning
    // (Defaults preserve 100% backward-compatible standard anime HeadParams{} behavior!)
    double           jawLiftFrac           = 0.185; // 0.10-0.13 for moe/chibi soft round jaw, 0.185 for standard anime
    double           lowerCheekPuffMm      = 0.0;   // Extra convex mochi/baby-cheek lateral & anterior fullness in yRel [0.08..0.38] (e.g. 4.0-8.0 mm)
    double           cheekTaperStartFrac   = 0.46;  // Height frac where jaw starts narrowing (0.34-0.38 for round moe cheeks, 0.46 standard)
    double           profileLipReliefScale = 1.0;   // Scales philtrum/labiomental/lip-shelf & buildOral anterior lip protrusion (0.20-0.35 for flush moe profile)
    double           foreheadBulgeMm       = 3.6;   // Anterior forehead crest bulge at yRel~0.59 (0.5-2.0 for flatter moe forehead)
    double           glabellaDipMm         = 4.2;   // Eye-bridge concavity at yRel~0.44 (6.0-10.0 for recessed moe eye-bridge above button nose)
    double           chinRecessionMm       = 23.0;  // Lower-face taper from mid-cheek to chin (11.0-16.0 for plump forward moe/chibi lower face)
    double           muzzleFullnessMm      = 0.0;   // Smooth rounded lower-face/baby-cheek anterior curve in yRel [0.03..0.29] (0 standard, 4.0-10.0 plush moe)
    NoseStyle        noseStyle             = NoseStyle::DaintyAnime;
    EyeApertureShape eyeApertureShape      = EyeApertureShape::ClassicAlmond;
    double           mouthSmileMm          = 0.0;   // Gentle 3D upward lift at mouth corners (e.g. 1.8-3.5 mm for resting anime smile)
    bool             useLensEyeball        = false; // Truncated anterior spherical-cap lens eyeball: large gentle R without nasal-bridge medial collision
    double           lensCapHalfAngleDeg   = 66.0;  // Anterior spherical dome angular coverage when useLensEyeball=true

    // Lash/brow & eyelid controls:
    //   buildDoubleLid, buildBrows, buildLowerEyeliner, lowerEyelinerSpanFrac, lashStyle, and lashOuterStopPhiDeg
    //   are used by BOTH head_template::build() (built-in browsLashes) and eye_template::fromHeadParams().
    //   separateBrowsMesh, outerLashFeathers, lashBladeDepthMm, lashForwardProjMm, and the fine lash wing / feather /
    //   accent-band / curl / lower-lash / double-lid / customLashTufts fields below are forwarded through
    //   eye_template::fromHeadParams() -> eye_template::build().
    bool      buildLegacyEyeBrows   = true;  // Set false when delegating Eye_L/R & Brows_Lashes exclusively to eye_template::build() (prevents wasted work / duplicate meshes)
    bool      buildDoubleLid        = true;
    bool      buildBrows            = true;
    bool      separateBrowsMesh     = false;
    bool      buildLowerEyeliner    = true;
    double    lowerEyelinerSpanFrac = 0.42;
    int       lashStyle             = 0;     // 0=ClassicWinged, 1=BoldMoeCrescent, 2=DelicateNatural, 3=SleekCatEye, 4=IdolGraphicArch, 5=DramaticDoubleWing, 6=FeatheredLayered, 7=CurledRealisticFringe
    int       outerLashFeathers     = 2;
    double    lashBladeDepthMm      = 0.85;  // Anterior-posterior depth of sculpted 3D lash blade (0.45-1.6 mm; tapered to thin knife edge at tips!)
    double    lashOuterStopPhiDeg   = 0.0;   // Upper lash lid-arc stop angle before wing handoff (0=auto per lashStyle)
    double    lashForwardProjMm     = 0.0;   // Extra 3D visor overhang for 90-deg side-profile readability (0=auto per lashStyle)
    // Unlocked lash wing, cross-section, feather, accent-band, lower-cluster & freeform controls (NaN = smart style default!)
    double    lashWingPitchDeg         = std::numeric_limits<double>::quiet_NaN(); // Outer wing elevation angle [-20..+40] deg (0..+8 = sleek horizontal cat-eye!)
    double    lashWingCurve            = std::numeric_limits<double>::quiet_NaN(); // Outer wing vertical curvature [-0.35..+0.45] (0=straight razor, +=upturned, -=drooping)
    double    lashWingWrapFactor       = 0.78;                                     // Outer wing -Z wrap around cheek [0..1.35] for crisp 90-deg profile wing
    double    lashInnerThickFrac       = std::numeric_limits<double>::quiet_NaN(); // Inner canthus thickness fraction [0.06..0.55]
    double    lashPeakPosFrac          = std::numeric_limits<double>::quiet_NaN(); // Upper lash max-thickness position along lid [0.35..0.90]
    double    lashTipEndTaper          = std::numeric_limits<double>::quiet_NaN(); // Tip depth/blade taper [0.06..0.55] (low = sharp knife tip!)
    bool      lashBladeWedgeProfile    = true;                                     // True = thin skin-flush inner edge + sculpted outer edge (zero blocky brick!)
    double    lashFeatherAngleDeg      = std::numeric_limits<double>::quiet_NaN(); // Outer feather sweep angle [-15..+55] deg (auto = silky tangential!)
    double    lashFeatherSpreadDeg     = std::numeric_limits<double>::quiet_NaN(); // Angular spread between feathers [2..20] deg
    double    lashFeatherStartPhiDeg   = std::numeric_limits<double>::quiet_NaN(); // Starting lid angle for feathers [0..35] deg
    double    lashFeatherLenFrac       = std::numeric_limits<double>::quiet_NaN(); // Feather length relative to lashWingLenMm [0.15..0.85]
    double    lashFeatherCurve         = std::numeric_limits<double>::quiet_NaN(); // Feather curvature [-0.20..+0.30]
    int       lashFeatherTriangular    = -1;                                       // -1=auto (true on IdolGraphicArch/DramaticDoubleWing), 0=fine wisp, 1=wide-root triangular graphic spike
    int       lashUpperAccentBand      = -1;                                       // -1=auto (true on FeatheredLayered), 0=off, 1=stepped 2nd upper highlight/accent lash band
    double    lashAccentBandOffsetMm   = std::numeric_limits<double>::quiet_NaN(); // Vertical offset of 2nd upper lash accent band above main lash (mm; NaN = auto 1.15 * scH)
    double    lashAccentBandWidthMm    = std::numeric_limits<double>::quiet_NaN(); // Width of 2nd upper lash accent band (mm; NaN = auto 0.72 * scH)
    double    lashCurlOutMm            = std::numeric_limits<double>::quiet_NaN(); // Forward +Z/+Y 3D curl projection (NaN=auto: 2.8 mm on CurledRealisticFringe, 0 on flat graphic)
    double    lowerEyelinerOuterStopDeg = std::numeric_limits<double>::quiet_NaN(); // Outer stop angle of lower eyeliner [0..30] deg (0-2 deg joins outer cat-eye!)
    double    lowerEyelinerWidthMm     = std::numeric_limits<double>::quiet_NaN(); // Lower eyeliner stroke half-width (mm)
    double    lowerLashStartPhiDeg     = std::numeric_limits<double>::quiet_NaN(); // Lower-lash tick span start (deg, e.g. -98)
    double    lowerLashEndPhiDeg       = std::numeric_limits<double>::quiet_NaN(); // Lower-lash tick span end (deg, e.g. -34)
    double    lowerLashSweepDeg        = std::numeric_limits<double>::quiet_NaN(); // Lower-lash outward sweep angle (deg)
    double    lowerLashLenMm           = std::numeric_limits<double>::quiet_NaN(); // Lower-lash tick length (mm)
    int       lowerLashTriangular      = -1;                                       // -1=auto (true on IdolGraphicArch/DramaticDoubleWing), 0=delicate hair, 1=sculpted triangular anime spike
    double    lowerLashRootWidthMm     = std::numeric_limits<double>::quiet_NaN(); // Root half-width of lower lash ticks/spikes (mm)
    int       lowerCenterCluster       = -1;                                       // -1=auto (true on DramaticDoubleWing), 0=off, 1=iconic anime center-bottom V-spike cluster under iris!
    double    lowerCenterSpikeLenMm    = std::numeric_limits<double>::quiet_NaN(); // Main center-bottom V-spike length (mm; NaN = auto 3.0 * scH)
    double    lowerCenterSpikeWidthMm  = std::numeric_limits<double>::quiet_NaN(); // Main center-bottom V-spike root width (mm; NaN = auto 1.25 * scH)
    double    lowerCenterSpikePhiDeg   = -92.0;                                    // Lid angle of center-bottom V-spike cluster (deg)
    double    doubleLidOffsetMm        = std::numeric_limits<double>::quiet_NaN(); // Double-lid crease offset above upper lash (mm)
    double    doubleLidSpanStartDeg    = 144.0;                                    // Double-lid inner start angle (deg)
    double    doubleLidSpanEndDeg      = 20.0;                                     // Double-lid outer end angle (deg)
    double    doubleLidWidthMm         = std::numeric_limits<double>::quiet_NaN(); // Double-lid crease stroke width (mm; NaN = auto 0.30 * scH)
    double    doubleLidOuterLiftMm     = 0.0;                                      // Extra outer-tail vertical lift/drop on double-lid crease (mm)
    vector<CustomLashTuft> customLashTufts{};                                      // Optional artist-placed bespoke upper/lower lash spikes, twin-wings, or doll tufts!
    // Internal preset-switch baseline tracking so applyEyeLashPreset() reconcile never leaks eyeCenterX across preset switches.
    double    presetBaseEyeCenterX_    = std::numeric_limits<double>::quiet_NaN();
    double    presetLastEyeCenterX_    = std::numeric_limits<double>::quiet_NaN();
};

// Factory returning well-calibrated HeadParams presets for commercial anime & stylized archetypes.
inline HeadParams makeHeadPreset(HeadArchetype arch) {
    HeadParams p;
    switch (arch) {
        case HeadArchetype::AnimeMoeChibi:
            p.headHeight            = 210.0;
            p.headHalfW             = 84.0;
            p.faceFrontZ            = 104.0;
            p.occiputBackZ          = -78.0;
            p.jawVSharpness         = 0.24;
            p.cheekFullness         = 0.80;
            p.chinRoundness         = 0.84;
            p.chinBowlRoundness     = 0.55;
            p.jawLiftFrac           = 0.085;
            p.lowerCheekPuffMm      = 5.0;
            p.cheekTaperStartFrac   = 0.36;
            p.profileLipReliefScale = 0.25;
            p.foreheadBulgeMm       = 1.6;
            p.glabellaDipMm         = 6.5;
            p.chinRecessionMm       = 14.5;
            p.muzzleFullnessMm      = 4.5;
            p.noseStyle             = NoseStyle::MoeButton;
            p.eyeApertureShape      = EyeApertureShape::RoundMoe;
            p.noseHeightFrac        = 0.270;
            p.noseProjection        = 8.8;
            p.noseUpturnMm          = 1.6;
            p.noseWidthMm           = 7.4;
            p.mouthHeightFrac       = 0.138;
            p.mouthHalfW            = 10.5;
            p.upperLipPeakMm        = 2.6;
            p.lowerLipProjMm        = 3.8;
            p.mouthSmileMm          = 2.2;
            p.eyeHeightFrac         = 0.425;
            p.eyeCenterX            = 40.5;
            p.eyeHalfW              = 22.5;
            p.eyeUpperH             = 19.5;
            p.eyeLowerH             = 16.5;
            p.eyeTiltDeg            = 1.5;
            p.eyeCantDeg            = 16.0;
            p.outerCanthusWrapDeg   = 12.0;
            p.irisOffsetXMm         = 1.6;
            p.eyeUpperArchFullness  = 0.14;
            p.eyeLowerFlatness      = 0.16;
            p.eyeballRadius         = 31.0;
            p.irisAngleDeg          = 31.0;
            p.irisConcaveMm         = 2.4;
            p.useLensEyeball        = true;
            p.lensCapHalfAngleDeg   = 68.0;
            p.lashThicknessMm       = 2.6;
            p.lashWingLenMm         = 5.2;
            p.lowerLashTicks        = 0;
            p.browOffsetYMm         = 28.5;
            p.browSlopeDeg          = 2.0;
            p.buildDoubleLid        = false;
            p.buildBrows            = true;
            p.buildLowerEyeliner    = true;
            p.lowerEyelinerSpanFrac = 0.82;
            p.lashStyle             = 1;
            p.outerLashFeathers     = 2;
            p.lashBladeDepthMm      = 1.25;
            p.lashOuterStopPhiDeg   = 9.0;
            p.lashForwardProjMm     = 0.60;
            p.neckRadiusX           = 30.5;
            p.neckRadiusZ           = 31.5;
            break;
        case HeadArchetype::AnimeSharpMale:
            p.headHeight            = 226.0;
            p.headHalfW             = 70.0;
            p.faceFrontZ            = 106.0;
            p.occiputBackZ          = -74.0;
            p.jawVSharpness         = 0.76;
            p.cheekFullness         = 0.28;
            p.chinRoundness         = 0.35;
            p.jawLiftFrac           = 0.215;
            p.lowerCheekPuffMm      = 0.0;
            p.cheekTaperStartFrac   = 0.49;
            p.profileLipReliefScale = 1.10;
            p.noseStyle             = NoseStyle::DefinedBridge;
            p.noseHeightFrac        = 0.280;
            p.noseProjection        = 14.5;
            p.noseUpturnMm          = 0.4;
            p.noseWidthMm           = 7.2;
            p.mouthHeightFrac       = 0.140;
            p.mouthHalfW            = 11.8;
            p.upperLipPeakMm        = 4.4;
            p.lowerLipProjMm        = 6.0;
            p.mouthSmileMm          = 0.0;
            p.eyeHeightFrac         = 0.445;
            p.eyeCenterX            = 31.5;
            p.eyeHalfW              = 16.0;
            p.eyeUpperH             = 8.4;
            p.eyeLowerH             = 6.2;
            p.eyeTiltDeg            = 6.0;
            p.eyeCantDeg            = 16.5;
            p.eyeballRadius         = 21.0;
            p.irisAngleDeg          = 25.0;
            p.irisConcaveMm         = 2.0;
            p.lashThicknessMm       = 1.8;
            p.lashWingLenMm         = 3.2;
            p.lowerLashTicks        = 1;
            p.browOffsetYMm         = 16.5;
            p.browSlopeDeg          = 7.5;
            p.buildLowerEyeliner    = false;
            p.lashStyle             = 2;
            p.outerLashFeathers     = 1;
            p.neckRadiusX           = 39.5;
            p.neckRadiusZ           = 39.5;
            break;
        case HeadArchetype::SemiRealistic:
            p.headHeight            = 224.0;
            p.headHalfW             = 72.5;
            p.faceFrontZ            = 107.0;
            p.occiputBackZ          = -76.0;
            p.jawVSharpness         = 0.54;
            p.cheekFullness         = 0.46;
            p.chinRoundness         = 0.56;
            p.jawLiftFrac           = 0.195;
            p.lowerCheekPuffMm      = 0.0;
            p.cheekTaperStartFrac   = 0.47;
            p.profileLipReliefScale = 1.18;
            p.noseStyle             = NoseStyle::DefinedBridge;
            p.noseHeightFrac        = 0.288;
            p.noseProjection        = 16.0;
            p.noseUpturnMm          = 0.5;
            p.noseWidthMm           = 8.6;
            p.mouthHeightFrac       = 0.145;
            p.mouthHalfW            = 13.0;
            p.upperLipPeakMm        = 5.0;
            p.lowerLipProjMm        = 6.8;
            p.mouthSmileMm          = 0.4;
            p.eyeHeightFrac         = 0.455;
            p.eyeCenterX            = 31.5;
            p.eyeHalfW              = 14.8;
            p.eyeUpperH             = 7.6;
            p.eyeLowerH             = 5.8;
            p.eyeTiltDeg            = 3.0;
            p.eyeCantDeg            = 16.0;
            p.eyeballRadius         = 18.0;
            p.irisAngleDeg          = 24.5;
            p.irisConcaveMm         = 1.8;
            p.lashThicknessMm       = 1.45;
            p.lashWingLenMm         = 2.4;
            p.lowerLashTicks        = 2;
            p.browOffsetYMm         = 15.5;
            p.browSlopeDeg          = 4.5;
            p.buildLowerEyeliner    = false;
            p.lashStyle             = 2;
            p.outerLashFeathers     = 0;
            p.neckRadiusX           = 36.5;
            p.neckRadiusZ           = 37.5;
            break;
        case HeadArchetype::AnimeStandard:
        default:
            break;
    }
    return p;
}

// Apply one of 8 calibrated commercial eye-shape & eyelash presets onto any HeadParams (without locking
// out subsequent per-knob overrides, customLidContour points, or customLashTufts!).
// Defined below namespace detail so preset dimensions scale cleanly with detail::scaleH(p) and stay
// safely bounded inside cranial eye-socket & brow clearances.
inline void applyEyeLashPreset(HeadParams& p, EyeLashPreset preset);

struct HeadPack {
    Mesh face{"Face"};
    Mesh eyeL{"Eye_L"};
    Mesh eyeR{"Eye_R"};
    Mesh mouthInner{"MouthInner"};
    Mesh browsLashes{"Brows_Lashes"};
    Loop neckBottomLoop{};          // Vertex indices of bottom neck ring (post-subdiv & orient)
    V    leftEyeCenter{};
    V    rightEyeCenter{};
    V    noseTip{};
    V    chinApex{};
    V    crownCenter{};
};

namespace detail {

inline double scaleH(const HeadParams& p) { return (std::max)(0.1, p.headHeight / 218.0); }
inline double scaleW(const HeadParams& p) { return (std::max)(0.1, p.headHalfW / 71.0); }
inline double scaleZ(const HeadParams& p) { return (std::max)(0.1, (p.faceFrontZ - p.occiputBackZ) / 178.0); }
inline double resolveNeckBottomY(const HeadParams& p) {
    return std::isnan(p.neckBottomY) ? (p.chinY - p.headHeight * 0.23) : p.neckBottomY;
}
inline double resolveBaseEyeClear(const HeadParams& p) {
    const double raw = (std::max)(0.95, 0.95 * scaleH(p));
    return (std::min)(raw, (std::max)(0.25, p.eyeballRadius * 0.1));
}

inline constexpr std::array<double, 20> kSkullYRels{{
    0.014, 0.045, 0.082, 0.118, 0.148, 0.180, 0.222, 0.268,
    0.312, 0.354, 0.394, 0.435, 0.476, 0.518, 0.562, 0.606,
    0.660, 0.720, 0.785, 0.858
}};

struct FaceRowBounds {
    int eyeLoIdx = 9;
    int eyeHiIdx = 13;
    int mouthLoIdx = 3;
    int mouthHiIdx = 5;
    double effMouthFrac = 0.148;
};

inline FaceRowBounds resolveFaceRowBounds(const HeadParams& p) {
    FaceRowBounds b;
    const double safeH = (std::max)(1.0, p.headHeight);
    const double tiltSpanY = std::abs(std::sin(rad(p.eyeTiltDeg))) * p.eyeHalfW * 0.45;
    const double slopeUpY  = (std::max)(0.0, p.eyeUpperOuterSlope) * p.eyeUpperH * 0.35;
    const double dropDnY   = (std::max)(0.0, (std::max)(p.eyeInnerCanthusDropMm, p.eyeOuterCanthusDropMm)) * 0.50;
    const double eyeLoRel  = p.eyeHeightFrac - (p.eyeLowerH + tiltSpanY + dropDnY) / safeH;
    const double eyeHiRel  = p.eyeHeightFrac + (p.eyeUpperH + tiltSpanY + slopeUpY) / safeH;
    b.eyeLoIdx = 9;
    b.eyeHiIdx = 13;
    if (eyeLoRel < kSkullYRels[9] + 0.014 || eyeHiRel > kSkullYRels[13] - 0.014) {
        b.eyeLoIdx = 6;
        for (int k = 6; k <= 9; ++k) {
            if (kSkullYRels[size_t(k)] <= eyeLoRel - 0.014) b.eyeLoIdx = k;
        }
        b.eyeHiIdx = 15;
        for (int k = 15; k >= b.eyeLoIdx + 4; --k) {
            if (kSkullYRels[size_t(k)] >= eyeHiRel + 0.014) b.eyeHiIdx = k;
        }
    }

    const double mouthHalfRel = 0.024;
    const double mouthLoRel = p.mouthHeightFrac - mouthHalfRel;
    const double mouthHiRel = p.mouthHeightFrac + mouthHalfRel;
    const int maxMouthHi = b.eyeLoIdx - 1;
    b.mouthLoIdx = 3;
    b.mouthHiIdx = (std::min)(5, maxMouthHi);
    if (mouthLoRel < kSkullYRels[3] - 0.010 || mouthHiRel > kSkullYRels[size_t(b.mouthHiIdx)] + 0.010) {
        b.mouthLoIdx = 1;
        for (int k = 1; k <= maxMouthHi - 2; ++k) {
            if (kSkullYRels[size_t(k)] <= mouthLoRel) b.mouthLoIdx = k;
        }
        b.mouthHiIdx = maxMouthHi;
        for (int k = maxMouthHi; k >= b.mouthLoIdx + 2; --k) {
            if (kSkullYRels[size_t(k)] >= mouthHiRel) b.mouthHiIdx = k;
        }
    }
    b.mouthLoIdx = std::clamp(b.mouthLoIdx, 1, maxMouthHi - 2);
    b.mouthHiIdx = std::clamp(b.mouthHiIdx, b.mouthLoIdx + 2, maxMouthHi);
    const double yMouthLo = kSkullYRels[size_t(b.mouthLoIdx)];
    const double yMouthHi = kSkullYRels[size_t(b.mouthHiIdx)];
    const double mouthPad = (std::min)(0.020, 0.30 * (yMouthHi - yMouthLo));
    b.effMouthFrac = std::clamp(p.mouthHeightFrac, yMouthLo + mouthPad, yMouthHi - mouthPad);
    return b;
}

inline double resolveEffMouthFrac(const HeadParams& p) {
    return resolveFaceRowBounds(p).effMouthFrac;
}

// Cranial spherical dome scale for yRel in [0.60..1.00] -> smoothly hits 0 at crown pole (ZERO flat top!).
inline double crownDomeScale(double yRel) {
    if (yRel <= 0.60) return 1.0;
    double u = sat((yRel - 0.60) / 0.40);
    return std::sqrt((std::max)(0.0, 1.0 - u * u));
}

// Midline anterior Z contour defining the commercial anime side S-profile (below crown dome).
inline double midlineFrontBaseZ(const HeadParams& p, double yRel) {
    double scZ = scaleZ(p);
    double z = p.faceFrontZ;

    // 1. Forehead fullness crest (yRel ~ 0.56..0.68) & gentle glabella/eye-bridge dip (yRel ~ 0.41..0.48)
    z += p.foreheadBulgeMm * scZ * gauss(yRel - 0.59, 0.10);
    z -= p.glabellaDipMm * scZ * gauss(yRel - 0.44, 0.082);

    // 2. Smooth lower-face taper from mid-cheek down to chin apex + optional plush moe muzzle curve
    z -= p.chinRecessionMm * scZ * std::pow(smooth(0.42, 0.00, yRel), 1.22);
    if (p.muzzleFullnessMm > 1e-6) {
        double mT = sat((yRel - 0.025) / 0.265);
        z += p.muzzleFullnessMm * scZ * std::sin(pi * mT);
    }

    // 3. Sculpted lower-lip cushion, labiomental dip, soft rounded chin apex
    double lipScale = std::clamp(p.profileLipReliefScale, 0.10, 1.4);
    double yMouth = p.mouthHeightFrac;
    double yLower = yMouth - 0.023;
    double yUpper = yMouth + 0.023;
    double yLabio = yMouth - 0.050;
    z += lipScale * p.lowerLipProjMm * 0.70 * gauss(yRel - yLower, 0.025);
    z -= lipScale * 2.1 * scZ * gauss(yRel - yLabio, 0.021);
    z += (2.5 + 1.5 * p.chinRoundness) * scZ * gauss(yRel - 0.042, 0.036);

    // 4. Sculpted upper-lip peak + soft lip parting + concave philtrum
    z += lipScale * (p.lowerLipProjMm * 0.70 + p.upperLipPeakMm * 0.76) * gauss(yRel - yUpper, 0.023);
    z -= lipScale * 2.2 * scZ * gauss(yRel - yMouth, 0.013);
    z -= lipScale * 2.5 * scZ * gauss(yRel - (yMouth + 0.066), 0.032);

    // 5. Soft nasal-base bridge swell (tighter & subtler on MoeButton so button nose stays crisp and petite!)
    double noseBaseAmp = (p.noseStyle == NoseStyle::MoeButton) ? 1.2 : 3.0;
    double noseBaseSig = (p.noseStyle == NoseStyle::MoeButton) ? 0.032 : 0.052;
    z += noseBaseAmp * scZ * gauss(yRel - p.noseHeightFrac, noseBaseSig);
    return z;
}

// Midline front Z including seamless spherical crown dome closure above yRel = 0.60.
inline double midlineFrontZ(const HeadParams& p, double yRel) {
    double zCrown = p.craniumCenterZ - 4.0 * scaleZ(p);
    if (yRel <= 0.60) return midlineFrontBaseZ(p, yRel);
    double z60 = midlineFrontBaseZ(p, 0.60);
    return zCrown + (z60 - zCrown) * crownDomeScale(yRel);
}

// Rear occiput Z contour including seamless spherical crown dome closure above yRel = 0.60.
inline double sectionBackZ(const HeadParams& p, double yRel) {
    double scZ = scaleZ(p);
    double zCrown = p.craniumCenterZ - 4.0 * scZ;
    if (yRel >= 0.60) {
        return zCrown + (p.occiputBackZ - zCrown) * crownDomeScale(yRel);
    }
    // Below yRel = 0.60, smoothly curve lower occiput inward into nape with zero step
    double tuck = std::pow(smooth(0.56, 0.00, yRel), 1.35);
    return mix(p.occiputBackZ, p.neckCenterZ - p.neckRadiusZ - 14.0 * scZ, tuck * 0.85);
}

inline double effectiveChinBowlRoundness(const HeadParams& p) {
    double explicitK = std::clamp(p.chinBowlRoundness, 0.0, 1.0);
    double autoK = 0.45 * smooth(0.65, 1.0, p.chinRoundness) * (1.0 - 0.50 * sat(p.jawVSharpness));
    return std::clamp(explicitK + (1.0 - explicitK) * autoK, 0.0, 1.0);
}

// Strictly convex commercial anime half-width curve calibrated to AAA anime heads:
//   Classic anime (bowlK=0): yRel=0.02 -> ~12 mm, 0.05 -> ~21 mm, 0.16 -> ~44 mm, 0.55 -> 71 mm.
//   Round moe/chibi (bowlK>0): blends smoothly toward circular U-bowl sqrt(2*t - t^2) so baby chins
//   form a wide, plush horizontal-bottomed arc instead of a diagonal pointed V-cone!
inline double sectionHalfWidth(const HeadParams& p, double yRel) {
    double minW = 0.5 * scaleW(p);
    if (yRel >= 0.60) {
        return (std::max)(minW, p.headHalfW * crownDomeScale(yRel));
    }
    double taperTop = std::clamp(p.cheekTaperStartFrac, 0.25, 0.56);
    double t = sat(yRel / taperTop);
    // Power exponent strictly < 0.62 -> strictly CONVEX silhouette (ZERO needle pinch!)
    double jawPow = mix(0.49, 0.61, p.jawVSharpness);
    double baseV = std::pow((std::max)(1e-4, t), jawPow);
    double baseU = std::sqrt((std::max)(1e-4, 1.0 - sq(1.0 - t)));
    double bowlK = effectiveChinBowlRoundness(p);
    double base = mix(baseV, baseU, bowlK);
    // Smooth convex cheek fullness arc that preserves strict convexity everywhere
    double fullness = 1.0 + (0.04 + 0.06 * p.cheekFullness) * std::sin(pi * t);
    double lower = (std::min)(1.0, base * fullness);
    double blendLo = (std::max)(0.42, taperTop - 0.04);
    double midBlend = mix(lower, 1.0, smooth(blendLo, 0.60, yRel));
    double wBase = p.headHalfW * midBlend;
    double puff = (std::max)(0.0, p.lowerCheekPuffMm) * std::sin(pi * sat((yRel - 0.04) / 0.36));
    double bridgeExcess = std::clamp(p.lowerCheekPuffMm * 0.38, 0.0, (std::max)(0.0, p.headHalfW * 0.04))
                        * smooth(0.30, 0.36, yRel) * (1.0 - smooth(0.36, 0.60, yRel));
    double w = (std::min)(p.headHalfW * 1.04, (std::max)(wBase + puff, wBase + bridgeExcess));
    return (std::max)(minW, w);
}

// Evaluate a vertex on the smooth commercial anime skull shell (for yRel in [0..1]).
inline V evalSkull(const HeadParams& p, double yRel, double theta) {
    double scZ = scaleZ(p);
    double s = std::sin(theta);
    double c = std::cos(theta);
    if (std::abs(s) < 1e-12) s = 0.0;
    if (std::abs(c) < 1e-12) c = 0.0;

    // Natural upward anime jawline slope from chin front (theta=0) back toward ear/nape (theta=180).
    // On round U-chins (bowlK>0 or low jawLiftFrac), keep the anterior chin/cheek bowl low & round
    // while preserving a healthy posterior sub-occipital lift (>=0.145*H) behind the ear so 90-deg
    // side profiles curve smoothly into the neck with ZERO boxy rear jaw shelf!
    double jawLiftFront = std::clamp(p.jawLiftFrac, 0.02, 0.24) * p.headHeight;
    double jawLiftBack  = (std::max)(jawLiftFront, 0.145 * p.headHeight);
    double rearBlend    = smooth(0.10, -0.65, c); // 0 across entire front face/cheek, 1 behind ear/nape
    double jawLiftMax   = mix(jawLiftFront, jawLiftBack, rearBlend);
    double bowlK = effectiveChinBowlRoundness(p);
    double halfOneMinusC = 0.5 * (1.0 - c);
    double azLift = mix(halfOneMinusC, std::pow((std::max)(0.0, halfOneMinusC), 1.65), bowlK * (1.0 - rearBlend));
    double jawLift = jawLiftMax * std::pow(smooth(0.44, 0.00, yRel), 1.35) * azLift;
    double y = p.chinY + yRel * p.headHeight + jawLift;
    double yActualRel = sat((y - p.chinY) / (std::max)(1.0, p.headHeight));

    // Evaluate cross-section half-width using actual height yActualRel so the front silhouette matches
    // the exact commercial anime cheek/jaw width at every Y!
    double hw = sectionHalfWidth(p, yActualRel);
    double zFront = midlineFrontZ(p, yRel);
    double zBack  = sectionBackZ(p, yRel);
    double zCrown = p.craniumCenterZ - 4.0 * scZ;
    double zMid   = mix(zCrown, 0.5 * (zFront + zBack), smooth(0.58, 0.96, yRel));

    double x = hw * s;
    double z = 0.0;
    if (c > 0.0) {
        // Softly flattened anterior anime face & chin plane (cPow=0.76 all the way down to chin apex
        // so 3/4 and perspective views read as a soft rounded anime chin pad, never a sharp triangular keel!)
        double flatAmt = 1.0 - smooth(0.54, 0.78, yRel);
        double cPow = mix(0.92, 0.76, flatAmt);
        double cf = std::pow(c, cPow);
        z = zMid + (zFront - zMid) * cf;

        // Fade anterior facial relief smoothly to 0 at c=0 so +/-90 deg lateral seams are C1 continuous & symmetric
        double antMask = smooth(0.0, 0.18, c);

        // Smooth convex zygomatic / buccal cheek crescent below outer eye
        double cheekY = p.noseHeightFrac - 0.015;
        double cheekFalloffX = (std::max)(1.0, p.headHalfW * 0.254);
        z += antMask * (2.4 + 2.4 * p.cheekFullness) * scZ * gauss(yActualRel - cheekY, 0.115) * gauss(std::abs(x) - p.headHalfW * 0.50, cheekFalloffX);

        // Gentle anterior lower-cheek mochi/baby-cheek fullness in yActualRel ~ [0.16..0.34]
        if (p.lowerCheekPuffMm > 1e-6) {
            double mochiFalloffX = (std::max)(1.0, p.headHalfW * 0.26);
            z += antMask * (0.48 * p.lowerCheekPuffMm) * gauss(yActualRel - 0.245, 0.088) * gauss(std::abs(x) - p.headHalfW * 0.48, mochiFalloffX);
        }

        // Subtle orbital hollow at eye center so socket sits cleanly inside the brow/cheek plane (zero bulging bag!)
        double orbFalloffX = (std::max)(1.0, (std::max)(p.eyeHalfW * 1.04, p.headHalfW * 0.246));
        double orbHollow = gauss(yActualRel - p.eyeHeightFrac, 0.068) * gauss(std::abs(x) - p.eyeCenterX, orbFalloffX);
        z -= antMask * 3.2 * scZ * orbHollow;

        // Gentle brow-ridge arch softness above eye
        double browFalloffX = (std::max)(1.0, p.headHalfW * 0.310);
        z += antMask * 2.0 * scZ * gauss(yActualRel - (p.eyeHeightFrac + 0.11), 0.052) * gauss(std::abs(x) - p.eyeCenterX, browFalloffX);

        // Style-aware anime nose tip, nasal bridge & philtrum relief (narrow X-falloff!)
        double yNose = p.noseHeightFrac;
        double noseW = (std::max)(0.5, p.noseWidthMm);
        switch (p.noseStyle) {
            case NoseStyle::MoeButton: {
                double lipScale = std::clamp(p.profileLipReliefScale, 0.10, 1.40);
                double noseTipEnv = gauss(yRel - yNose, 0.024) * gauss(x, noseW * 1.05);
                double noseBridgeEnv = smooth(yNose + 0.09, yNose + 0.01, yRel) * smooth(yNose - 0.022, yNose + 0.01, yRel)
                                     * gauss(x, noseW * 0.85);
                double philtrumDip = gauss(yRel - (yNose - 0.044), 0.020) * gauss(x, noseW * 0.95);
                z += antMask * (p.noseProjection * 0.92 * noseTipEnv + p.noseProjection * 0.04 * noseBridgeEnv - 0.45 * lipScale * scZ * philtrumDip);
                y += antMask * (p.noseUpturnMm + 0.75 * scaleH(p)) * noseTipEnv;
                break;
            }
            case NoseStyle::DefinedBridge: {
                double noseTipEnv = gauss(yRel - yNose, 0.036) * gauss(x, noseW * 0.92);
                double noseBridgeEnv = smooth(yNose + 0.16, yNose + 0.01, yRel) * smooth(yNose - 0.035, yNose + 0.01, yRel)
                                     * gauss(x, noseW * 0.72);
                double philtrumDip = gauss(yRel - (yNose - 0.056), 0.025) * gauss(x, noseW * 0.90);
                z += antMask * (p.noseProjection * 0.86 * noseTipEnv + p.noseProjection * 0.48 * noseBridgeEnv - 1.7 * scZ * philtrumDip);
                y += antMask * p.noseUpturnMm * noseTipEnv;
                break;
            }
            case NoseStyle::DaintyAnime:
            default: {
                double noseTipEnv = gauss(yRel - yNose, 0.034) * gauss(x, noseW);
                double noseBridgeEnv = smooth(yNose + 0.13, yNose + 0.01, yRel) * smooth(yNose - 0.035, yNose + 0.01, yRel)
                                     * gauss(x, noseW * 0.78);
                double philtrumDip = gauss(yRel - (yNose - 0.056), 0.025) * gauss(x, noseW * 0.92);
                z += antMask * (p.noseProjection * 0.84 * noseTipEnv + p.noseProjection * 0.26 * noseBridgeEnv - 1.5 * scZ * philtrumDip);
                y += antMask * p.noseUpturnMm * noseTipEnv;
                break;
            }
        }
    } else {
        // Smooth posterior cranium hemisphere
        z = zMid + (zMid - zBack) * c;
    }
    return {x, y, z};
}

// Evaluate seamless neck & submental under-chin transition rings (idx 0..3 below skull jaw ring yRel=0.014).
inline V evalNeckRing(const HeadParams& p, int ringIdx, double theta) {
    double scH = scaleH(p);
    double scZ = scaleZ(p);
    double s = std::sin(theta);
    double c = std::cos(theta);
    if (std::abs(s) < 1e-12) s = 0.0;
    if (std::abs(c) < 1e-12) c = 0.0;
    V jawPt = evalSkull(p, 0.014, theta);

    // Pure neck cylinder point at height yNeck
    auto neckCyl = [&](double yN, double rScale) -> V {
        return {
            p.neckRadiusX * rScale * s,
            yN,
            p.neckCenterZ + p.neckRadiusZ * rScale * c
        };
    };

    double y0 = resolveNeckBottomY(p);
    bool submentalSplit = (y0 >= p.chinY + 4.0 * scH);
    double yTopCyl = submentalSplit ? (y0 + 4.5 * scH) : mix(y0, p.chinY + 16.0 * scH, 0.78);
    // 5 evenly spaced neck cylinder rings (idx 0..4, ~10-12 mm vertical spacing matching ~6 mm
    // circumferential spacing -> near-isotropic quads with zero neck slivers!) + ringIdx 5 submental floor.
    if (ringIdx >= 0 && ringIdx <= 3) {
        double frac = double(ringIdx) / 4.0;
        double yN = mix(y0, yTopCyl, frac);
        double rScale = 1.00 - 0.015 * std::sin(pi * frac);
        return neckCyl(yN, rScale);
    }
    if (ringIdx == 4) {
        V base = neckCyl(yTopCyl, 1.00);
        // Rear nape starts lifting smoothly toward occiput base
        base.y += (submentalSplit ? 8.0 : 12.0) * scH * (0.5 * (1.0 - c));
        base.z -= (submentalSplit ? 2.0 : 4.0) * scZ * (std::max)(0.0, -c);
        return base;
    }
    // ringIdx == 5: smooth submental floor midway between upper throat and chin/jawline
    // Guarded strictly monotonic so high submental splits (neckBottomY >= chinY) NEVER dip into a crease!
    V throat = neckCyl(yTopCyl + (submentalSplit ? 4.5 : 12.0) * scH, 1.03);
    throat.y += (submentalSplit ? 10.0 : 18.0) * scH * (0.5 * (1.0 - c));
    throat.z -= 5.0 * scZ * (std::max)(0.0, -c);
    V sub = mix(throat, jawPt, 0.56);
    sub.y += (submentalSplit ? 2.5 : 4.0) * scH * (std::max)(0.0, c);
    if (submentalSplit && c > 0.0) {
        // Keep anterior under-chin monotonically sloping from chin tip up into throat (zero downward fold!)
        double minY = mix(jawPt.y, throat.y, 0.35);
        sub.y = (std::max)(sub.y, minY);
    }
    return sub;
}

// Shared effective lens-cap half-angle (delegates to canonical avatar::eye_common::effectiveLensCapHalfAngleDeg).
inline double effectiveLensCapHalfAngleDeg(const HeadParams& p) {
    return avatar::eye_common::effectiveLensCapHalfAngleDeg(p);
}

// Evaluate an outward-canted anime eyelid margin point on a sphere of EXACT radius (eyeballRadius + clearance)
// around eyePos (+X local space; delegates to canonical avatar::eye_common::evalCantLidRim for bit-exact parity).
inline V evalLidRim(const HeadParams& p, V eyePos, double phi, double clearanceMm = 0.95, double expandMm = 0.0) {
    return avatar::eye_common::evalCantLidRim(p, eyePos, +1.0, phi, clearanceMm, expandMm);
}

// Compute the exact 3D eye center behind the orbital socket so the canted iris center aligns with p.eyeCenterX
// and the rotated eyelid rim maintains exact constant radial clearance around the eyeball (ZERO clipping!).
inline V computeEyeCenter(const HeadParams& p, double sign) {
    double scW = scaleW(p);
    double scH = scaleH(p);
    double yEye = p.chinY + p.eyeHeightFrac * p.headHeight;
    double tEst = std::asin(sat(p.eyeCenterX / (std::max)(1.0 * scW, sectionHalfWidth(p, p.eyeHeightFrac))));
    V surf = evalSkull(p, p.eyeHeightFrac, tEst);
    // Because the orbital rim + iris rotate outward by eyeCantDeg around eyePos, shift eyePos slightly
    // medial (-R * sin(cant)) so the visible front iris center sits DEAD-ON p.eyeCenterX, while keeping
    // the medial sclera strictly clear of the nasal septum even on large eyeballs!
    double cant = rad(p.eyeCantDeg);
    double wrapDeg = std::clamp(p.outerCanthusWrapDeg, 0.0, 24.0);
    double wrapRad = rad(wrapDeg);
    double baseClear = resolveBaseEyeClear(p);
    double Rrim = p.eyeballRadius + baseClear;
    double dx0 = (std::min)(p.eyeHalfW, Rrim * 0.90);
    double dz0 = std::sqrt((std::max)(1e-4, Rrim * Rrim - dx0 * dx0));
    // Account for asymmetric outerCanthusWrapDeg shifting visible aperture midpoint (rx_in + rx_out)/2
    // outward so the visible front eye opening stays dead-on p.eyeCenterX (zero when wrapDeg == 0).
    double deltaWrapX = 0.5 * (dx0 * (std::cos(cant + wrapRad) - std::cos(cant))
                             + dz0 * (std::sin(cant + wrapRad) - std::sin(cant)));
    double minEyeX = p.eyeballRadius + 1.8 * scW;
    if (p.useLensEyeball) {
        double capDeg = effectiveLensCapHalfAngleDeg(p);
        double capRad = rad(capDeg);
        // EyeFrame yaws by gazeCantFactor*(cant + 0.16*wrap) - offsetYaw; include full +-30 deg gaze sweep so Eye_L NEVER
        // crosses x=0 or compresses the medial orbital vault against the nasal septum during inward gaze!
        double offsetYawRad = std::asin(std::clamp(p.irisOffsetXMm / (std::max)(1.0, p.eyeballRadius), -0.35, 0.35));
        double effCant = rad((p.eyeCantDeg + 0.16 * wrapDeg) * std::clamp(p.gazeCantFactor, 0.0, 1.0)) - offsetYawRad;
        double worstMedialAng = (std::min)(pi * 0.5, (std::max)(0.0, capRad - effCant + rad(30.0)));
        minEyeX = p.eyeballRadius * std::sin(worstMedialAng) + 2.5 * scW;
    }
    // Keep inner eyelid rim safely lateral to cranial col 1 (theta = 10 deg) so inner orbit quads never fold over nasal wall!
    double minInnerRx = std::numeric_limits<double>::infinity();
    for (double phi : {pi - pi / 6.0, pi, pi + pi / 6.0}) {
        minInnerRx = (std::min)(minInnerRx, evalLidRim(p, V{}, phi, baseClear + 0.10, 0.0).x);
    }
    const double col1WallX = (std::max)(evalSkull(p, p.eyeHeightFrac, rad(10.0)).x, p.headHalfW * std::sin(rad(10.0)));
    minEyeX = (std::max)(minEyeX, col1WallX + 0.8 * scH - minInnerRx);
    double xEye = (std::max)(minEyeX, p.eyeCenterX - p.eyeballRadius * std::sin(cant) * 0.72 - deltaWrapX);
    double zEye = surf.z - p.eyeballRadius * std::cos(cant) * 0.94;
    return {sign * xEye, yEye, zEye};
}

// Compute exact per-vertex polar angle phi for any excised rectangular boundary loop (ZERO quad twist!).
inline vector<double> computeLoopAngles(const Mesh& m, const Loop& window, V center, double sign, double scaleX, double scaleY) {
    vector<double> phis;
    phis.reserve(window.size());
    double sx = (std::max)(1e-4, scaleX);
    double sy = (std::max)(1e-4, scaleY);
    for (int idx : window) {
        V pt = m.p[idx];
        pt.x *= sign;
        phis.push_back(std::atan2((pt.y - center.y) / sy, (pt.x - center.x) / sx));
    }
    return phis;
}

inline void buildOrbit(Mesh& m, const Loop& window, const HeadParams& p, V eyePos, double sign) {
    double scH = scaleH(p);
    double scZ = scaleZ(p);
    double scW = scaleW(p);
    Grid g{window};
    int n = int(window.size());
    V apertureCenter{p.eyeCenterX, eyePos.y, eyePos.z + p.eyeballRadius};
    auto phis = computeLoopAngles(m, window, apertureCenter, sign, p.eyeHalfW, 0.5 * (p.eyeUpperH + p.eyeLowerH));
    // Gently relax rectangular hole corner-bunching toward uniform monotonic spacing (cleaner round eyelid arcs!)
    if (n >= 8) {
        double meanStep = 0.0;
        for (int i = 0; i < n; ++i) meanStep += std::remainder(phis[(i + 1) % n] - phis[i], tau);
        double dir = (meanStep >= 0.0 ? 1.0 : -1.0);
        double phase = 0.0;
        for (int i = 0; i < n; ++i) phase += std::remainder(phis[i] - (phis[0] + dir * tau * i / n), tau);
        double basePhi = phis[0] + phase / n;
        for (int i = 0; i < n; ++i) {
            double ideal = basePhi + dir * tau * i / n;
            phis[i] = ideal + 0.72 * std::remainder(phis[i] - ideal, tau);
        }
    }

    auto bnd = [&](int i) {
        V pt = m.p[window[i]];
        pt.x *= sign;
        return pt;
    };
    auto makeRow = [&](auto fn) {
        Loop row;
        row.reserve(n);
        for (int i = 0; i < n; ++i) {
            V pt = fn(phis[i], i);
            pt.x *= sign;
            row.push_back(m.add(pt));
        }
        extend(m, g, row);
    };

    const double baseClear = resolveBaseEyeClear(p);
    // Smooth monotonic transition from cheek cage directly to canted lid margin (ZERO outward eyebag puff,
    // balanced inset spacing {0.32, 0.64, 0.86, 1.00} prevents tight margin slivers on wide RoundMoe + outerCanthusWrap eyes!)
    for (double t : {0.32, 0.64, 0.86, 1.00}) {
        makeRow([&](double a, int i) {
            V lid = evalLidRim(p, eyePos, a, baseClear + 0.10, 0.0);
            V pt = mix(bnd(i), lid, t);
            // Guarantee every intermediate eyelid ring stays strictly outside eyeball sphere (>= baseClear)!
            V rel = pt - eyePos;
            double dist = std::sqrt((std::max)(1e-6, mag2(rel)));
            double minR = p.eyeballRadius + baseClear;
            if (dist < minR) pt = eyePos + rel * (minR / dist);
            // Subtle crisp upper-eyelid fold thickness ONLY on upper lid (flush tangent transition on lower lid!)
            double upperMask = smooth(0.05, 0.55, std::sin(a));
            if (t > 0.65 && t < 0.98) {
                pt += unit(pt - eyePos) * (0.65 * scZ * upperMask);
                pt.y += 0.30 * scH * upperMask;
            }
            return pt;
        });
    }
    // Crisp eyelid margin turn-in along sphere radial: >= baseClear guarantees safe clearance
    // over both Cornea apex (+0.60*scH mm) and Eye_Shadow (+0.78*scH mm) across +-30 deg yaw / +-20 deg pitch gaze & blink.
    makeRow([&](double a, int) {
        V pt = evalLidRim(p, eyePos, a, baseClear - 0.05, 0.0);
        pt.z -= 1.65 * scZ;
        V rel = pt - eyePos;
        double dist = std::sqrt((std::max)(1e-6, mag2(rel)));
        if (dist < p.eyeballRadius + baseClear) pt = eyePos + rel * ((p.eyeballRadius + baseClear) / dist);
        return pt;
    });

    // Recessed blind spherical orbital vault wrapping cleanly behind eyeball
    double lensMaxVaultBeta = pi;
    if (p.useLensEyeball) {
        double capRad = rad(effectiveLensCapHalfAngleDeg(p));
        // Clear full +-30 deg yaw / +-20 deg pitch gaze rotation sweep around leftEye/rightEye!
        lensMaxVaultBeta = (std::min)(pi * 0.96, capRad + rad(38.0));
    }
    const double rVaultStart = p.eyeballRadius + (std::max)(baseClear, 0.95 * scW);
    const double rVaultEnd   = p.eyeballRadius + (std::max)({1.5, 2.1 * scW, baseClear + 0.55});
    for (double t : {0.16, 0.36, 0.60, 0.84}) {
        makeRow([&](double a, int) {
            V rim = evalLidRim(p, eyePos, a, baseClear - 0.05, 0.0);
            V d = rim - eyePos;
            double polar = std::acos(sat(unit(d).z));
            double betaEnd = p.useLensEyeball ? (std::max)(polar + 0.24, lensMaxVaultBeta) : pi;
            double beta = mix(polar, betaEnd, t);
            V lat = unit({d.x, d.y, 0.0});
            V ax = unit(mix(lat, V{std::cos(a), std::sin(a), 0.0}, smooth(0.0, 0.55, t)));
            double rVault = mix(rVaultStart, rVaultEnd, smooth(0.0, 0.40, t));
            V pt = eyePos + (ax * std::sin(beta) + V{0.0, 0.0, std::cos(beta)}) * rVault;
            if (p.useLensEyeball) {
                double minX = 1.5 * scW;
                if (pt.x < minX) {
                    pt.x = minX;
                    double dx = pt.x - eyePos.x;
                    double rem2 = sq(rVault) - dx * dx;
                    if (rem2 > 1e-6) {
                        double dy = pt.y - eyePos.y;
                        double dz = pt.z - eyePos.z;
                        double yzLen = std::hypot(dy, dz);
                        double needYZ = std::sqrt(rem2);
                        if (yzLen < needYZ) {
                            if (yzLen > 1e-6) {
                                double sc = needYZ / yzLen;
                                pt.y = eyePos.y + dy * sc;
                                pt.z = eyePos.z + dz * sc;
                            } else {
                                pt.z = eyePos.z - needYZ;
                            }
                        }
                    }
                }
            }
            return pt;
        });
    }
    if (g.back().size() >= 12 && (g.back().size() % 2) == 0) {
        int halfN = int(g.back().size()) / 2;
        int cBase = std::clamp(int(g.back().size()) / 4, 3, 6);
        int capCols = (sign > 0.0) ? cBase : (std::max)(1, halfN - cBase);
        Loop vaultCap = m.gridCap(g.back(), 0.0, capCols);
        for (int vi : vaultCap) {
            V pt = m.p[vi];
            pt.x *= sign;
            V rel = pt - eyePos;
            // Push rear vault cap strictly onto the rear spherical dome behind eyePos (zero flat disk intrusion!)
            if (mag2(rel) < 1e-6) rel = {0.0, 0.0, -1.0};
            V dir = unit(rel);
            if (dir.z > -0.15) dir = unit({dir.x, dir.y, -0.35});
            V outPt = eyePos + dir * rVaultEnd;
            if (p.useLensEyeball) {
                double minX = 1.5 * scW;
                if (outPt.x < minX) {
                    outPt.x = minX;
                    double dx = outPt.x - eyePos.x;
                    double rem2 = sq(rVaultEnd) - dx * dx;
                    if (rem2 > 1e-6) {
                        double dy = outPt.y - eyePos.y;
                        double dz = outPt.z - eyePos.z;
                        double yzLen = std::hypot(dy, dz);
                        double needYZ = std::sqrt(rem2);
                        if (yzLen < needYZ) {
                            if (yzLen > 1e-6) {
                                double sc = needYZ / yzLen;
                                outPt.y = eyePos.y + dy * sc;
                                outPt.z = eyePos.z + dz * sc;
                            } else {
                                outPt.z = eyePos.z - needYZ;
                            }
                        }
                    }
                }
            }
            outPt.x *= sign;
            m.p[vi] = outPt;
        }
    } else {
        m.cap(g.back());
    }
}

inline void buildOral(Mesh& m, const Loop& hole, const HeadParams& p) {
    double scH = scaleH(p);
    double scZ = scaleZ(p);
    Grid g{hole};
    int n = int(hole.size());
    double yM = p.chinY + p.mouthHeightFrac * p.headHeight;
    double zLip = midlineFrontZ(p, p.mouthHeightFrac);
    double wM = (std::max)(1.0, p.mouthHalfW);

    auto phis = computeLoopAngles(m, hole, {0.0, yM, zLip}, 1.0, wM, 5.0 * scH);

    // Delicate commercial anime lip profile: flush cheek blend -> soft vermilion roll -> crisp lip parting -> oral cavity
    // Scale anterior vermilion protrusion & border thickness smoothly with profileLipReliefScale so moe/chibi profiles
    // stay flush and plush without protruding human double-lip bumps, while preserving full oral cavity depth for visemes!
    const double lipRelief = std::clamp(p.profileLipReliefScale, 0.10, 1.40);
    const double lipBulgeScale = mix(0.22, 1.0, sat((lipRelief - 0.15) / 0.85));
    const double lipPadHScale  = mix(0.62, 1.0, sat((lipRelief - 0.15) / 0.85));

    // Self-defending vertical lip fit: keep exterior lip rings & smile corners strictly within the excised
    // mouth hole even on miniature smiling heads or when mouthHeightFrac sits close to hole boundaries!
    double upFit = 1.0;
    double dnFit = 1.0;
    double padUpFit = 1.0;
    double padDnFit = 1.0;
    if (!hole.empty()) {
        double holeMinY =  std::numeric_limits<double>::infinity();
        double holeMaxY = -std::numeric_limits<double>::infinity();
        const double midXLimit = (std::max)(2.0 * scH, wM * 0.30);
        bool foundMid = false;
        for (int idx : hole) {
            if (std::abs(m.p[idx].x) <= midXLimit) {
                holeMinY = (std::min)(holeMinY, m.p[idx].y);
                holeMaxY = (std::max)(holeMaxY, m.p[idx].y);
                foundMid = true;
            }
        }
        if (!foundMid) {
            for (int idx : hole) {
                holeMinY = (std::min)(holeMinY, m.p[idx].y);
                holeMaxY = (std::max)(holeMaxY, m.p[idx].y);
            }
        }
        const double availUp = (std::max)(0.25 * scH, holeMaxY - yM);
        const double availDn = (std::max)(0.25 * scH, yM - holeMinY);
        const double smileUp = (std::max)(0.0, p.mouthSmileMm);
        const double smileDn = (std::max)(0.0, -p.mouthSmileMm);
        padUpFit = (std::min)(1.0, (availUp * 0.92) / (std::max)(1e-6, 4.2 * lipPadHScale * scH + 0.50 * lipBulgeScale * scH + 0.72 * scH));
        padDnFit = (std::min)(1.0, (availDn * 0.92) / (std::max)(1e-6, 4.4 * lipPadHScale * scH));
        upFit = (std::min)(1.0, (availUp * 0.92) / (std::max)(1e-6, 4.2 * lipPadHScale * scH + 0.50 * lipBulgeScale * scH + 0.72 * scH + smileUp));
        dnFit = (std::min)(1.0, (availDn * 0.92) / (std::max)(1e-6, 4.4 * lipPadHScale * scH + smileDn));
    }

    struct LipRing { double bndBlend, wFac, hUp, hDn, dz; };
    const std::array<LipRing, 10> rings{{
        {0.50, 1.18, 4.2 * lipPadHScale * scH, 4.4 * lipPadHScale * scH,   0.4 * lipBulgeScale * scZ}, // Flush soft transition from cheek into vermilion border
        {0.15, 1.02, 2.3 * lipPadHScale * scH, 2.6 * lipPadHScale * scH,   1.2 * lipBulgeScale * scZ}, // Delicate sculpted lip crest
        {0.00, 0.92, 0.80 * scH,               0.85 * scH,                 0.9 * lipBulgeScale * scZ}, // Inner lip margin
        {0.00, 0.86, 0.26 * scH,               0.26 * scH,                 0.1 * lipBulgeScale * scZ}, // Subtle closed/parted anime mouth line
        {0.00, 0.84, 0.30 * scH,               0.30 * scH,                -1.2 * scZ},
        {0.00, 0.92, 1.4 * scH,                1.4 * scH,                 -4.2 * scZ},                 // Inner lip turn-in
        {0.00, 1.15, 5.2 * scH,                5.2 * scH,                 -9.5 * scZ},                 // Anterior oral cavity
        {0.00, 1.40, 9.5 * scH,                9.5 * scH,                -18.5 * scZ},
        {0.00, 1.32, 9.8 * scH,                9.8 * scH,                -29.0 * scZ},
        {0.00, 0.80, 5.8 * scH,                5.8 * scH,                -36.0 * scZ}
    }};

    const bool smileConstrained = (upFit < 0.9999 || dnFit < 0.9999);
    const double maxCornerUp = 0.95 * (2.3 * lipPadHScale * scH * padUpFit);
    const double maxCornerDn = 0.95 * (2.6 * lipPadHScale * scH * padDnFit);
    for (const auto& r : rings) {
        const bool isExteriorRing = (r.dz > -0.5 * scZ);
        const double ringUp = isExteriorRing ? (r.hUp * padUpFit) : r.hUp;
        const double ringDn = isExteriorRing ? (r.hDn * padDnFit) : r.hDn;
        const double ringCupidScale = isExteriorRing ? padUpFit : 1.0;
        const double cornerWidthScale = smileConstrained ? (std::min)(1.0, r.wFac * r.wFac) : 1.0;
        Loop row;
        row.reserve(n);
        for (int i = 0; i < n; ++i) {
            double a = phis[i];
            double u = std::cos(a), v = std::sin(a);
            double x = wM * r.wFac * u;
            // Subtle Cupid's bow on upper lip + delicate upturned neutral anime smile corners
            double cupid = (v > 0.0) ? lipBulgeScale * (0.48 * scH * gauss(std::abs(u) - 0.24, 0.16) - 0.30 * scH * gauss(u, 0.14)) : 0.0;
            double smileDecay = smooth(-14.0 * scZ, -1.5 * scZ, r.dz);
            double smileLift = p.mouthSmileMm * (u * u) * smileDecay;
            double cornerLift = 0.72 * scH * u * u + smileLift;
            if (cornerLift > 0.0) {
                cornerLift *= upFit * cornerWidthScale;
                if (smileConstrained) cornerLift = (std::min)(cornerLift, maxCornerUp * (u * u) * cornerWidthScale);
            } else if (cornerLift < 0.0) {
                cornerLift *= dnFit * cornerWidthScale;
                if (smileConstrained) cornerLift = (std::max)(cornerLift, -maxCornerDn * (u * u) * cornerWidthScale);
            }
            double y = yM + (v > 0.0 ? ringUp : ringDn) * v + cornerLift + cupid * sat(r.hUp / (2.5 * scH)) * ringCupidScale;
            // Graceful upper-lip profile overbite fading cleanly to 0 at corners (scaled by lipBulgeScale!)
            double overbite = (v > 0.0 ? 0.42 * lipBulgeScale * p.upperLipPeakMm : 0.0) * sat(1.0 - u * u) * smooth(-3.0 * scZ, 1.2 * scZ, r.dz);
            double z = zLip + r.dz + overbite - 2.2 * scZ * u * u;
            V target{x, y, z};
            if (r.bndBlend > 0.0) target = mix(target, m.p[hole[i]], r.bndBlend);
            row.push_back(m.add(target));
        }
        extend(m, g, row);
    }
    m.cap(g.back());
}

// Sculpted 3D anatomical anime ear: naturally seated on temporal plane, soft helix/antihelix/concha/tragus/lobe.
// Proportional ring offsets + local skull surface clamping guarantee small earProjectionMm (< 8 mm) never self-intersects!
inline void buildEar(Mesh& m, const Loop& hole, const HeadParams& p, double sign) {
    double scZ = scaleZ(p);
    Grid g{hole};
    int n = int(hole.size());
    double yEar = p.chinY + p.earHeightFrac * p.headHeight;
    double halfH = (std::max)(2.0, p.earHeightMm * 0.5);
    double halfD = (std::max)(1.5, p.earDepthMm * 0.5);
    double proj = (std::max)(1.5, p.earProjectionMm);
    double dScale = (std::max)(0.25, p.earDepthMm / 22.0);
    double baseX = sectionHalfWidth(p, p.earHeightFrac) * 0.95;
    double baseZ = p.craniumCenterZ - 5.0 * scZ;
    double tilt = rad(p.earTiltDeg);

    // Exact per-vertex polar angle in YZ plane -> ZERO quad twist around ear root!
    vector<double> phis;
    phis.reserve(n);
    for (int idx : hole) {
        V pt = m.p[idx];
        // Note: -Z is rear helix (+ct), +Z is anterior tragus (-ct)
        phis.push_back(std::atan2((pt.y - yEar) / halfH, -(pt.z - baseZ) / halfD));
    }

    struct EarRing { double bndBlend, dxFrac, dzOff, radZ, radY, pushFrac, minSkullFrac; };
    const std::array<EarRing, 7> rings{{
        {0.45, 0.13, -0.8 * dScale, 0.78, 0.82,  0.00, 0.00}, // Smooth temporal root blend
        {0.00, 0.53, -3.0 * dScale, 0.98, 0.98,  0.00, 0.25}, // Outer pinna back flare
        {0.00, 1.00, -4.2 * dScale, 1.02, 1.00,  0.00, 0.45}, // Rolled helix crest
        {0.00, 0.86, -3.2 * dScale, 0.82, 0.84, -0.13, 0.35}, // Inner helix fold
        {0.00, 0.68, -2.0 * dScale, 0.62, 0.66,  0.10, 0.28}, // Soft antihelix ridge
        {0.00, 0.37, -0.6 * dScale, 0.38, 0.42, -0.17, 0.14}, // Soft concha bowl (clamped proud of skull)
        {0.00, 0.25,  0.2 * dScale, 0.16, 0.20, -0.10, 0.07}, // Concha floor (clamped proud of skull)
    }};

    for (const auto& r : rings) {
        Loop row;
        row.reserve(n);
        double rdx = proj * r.dxFrac;
        double rPush = proj * r.pushFrac;
        for (int i = 0; i < n; ++i) {
            double a = phis[i];
            double ct = std::cos(a); // +1 rear helix, -1 anterior tragus
            double st = std::sin(a); // +1 top apex, -1 earlobe
            double lobeScale = mix(1.0, 0.68, smooth(0.1, -0.95, st));
            double lz = -halfD * r.radZ * ct * lobeScale;
            double ly = halfH * r.radY * st;
            double ry = ly * std::cos(tilt) - lz * std::sin(tilt);
            double rz = ly * std::sin(tilt) + lz * std::cos(tilt);
            double yPt = yEar + ry;
            double zPt = baseZ + r.dzOff + rz;

            // Flare posterior rim gently outward while keeping anterior edge hugged to cheek!
            double flare = 0.22 + 0.78 * smooth(-0.95, 0.65, ct);
            double tragus = 1.8 * (proj / 11.8) * gauss(ct + 0.82, 0.35) * gauss(st + 0.24, 0.35)
                          * smooth(proj * 0.34, proj * 0.76, rdx);
            double lx = baseX + rdx * flare + rPush * smooth(-0.2, 0.8, ct) + tragus;

            if (r.bndBlend == 0.0) {
                double yRelPt = sat((yPt - p.chinY) / (std::max)(1.0, p.headHeight));
                double zFrontPt = midlineFrontZ(p, yRelPt);
                double zBackPt  = sectionBackZ(p, yRelPt);
                double zCrownPt = p.craniumCenterZ - 4.0 * scZ;
                double zMidPt   = mix(zCrownPt, 0.5 * (zFrontPt + zBackPt), smooth(0.58, 0.96, yRelPt));
                double halfZPt  = (std::max)(1.0, (zPt >= zMidPt) ? (zFrontPt - zMidPt) : (zMidPt - zBackPt));
                double cEst     = std::clamp((zPt - zMidPt) / halfZPt, -1.0, 1.0);
                double skullX   = std::abs(evalSkull(p, yRelPt, std::acos(cEst)).x);
                double minClear = (std::max)(0.35 * (r.minSkullFrac / 0.07), proj * r.minSkullFrac);
                if (r.minSkullFrac >= 0.14) minClear = (std::max)(0.65, proj * r.minSkullFrac);
                lx = (std::max)(lx, skullX + minClear);
            }

            V target{sign * lx, yPt, zPt};
            if (r.bndBlend > 0.0) target = mix(target, m.p[hole[i]], r.bndBlend);
            row.push_back(m.add(target));
        }
        extend(m, g, row);
    }
    m.cap(g.back());
}

// Fast 32x32 XY CSR raycast grid along +Z onto Face mesh (50-100x faster than O(Q*T) scan).
// Returns NaN on raycast miss so callers leave fallback Z unmodified instead of snapping forward.
struct FaceRayGrid {
    static constexpr int kGridN = 32;
    static constexpr int kNumCells = kGridN * kGridN;
    struct TriBox { V a, b, c, n; double minX, maxX, minY, maxY; };
    vector<TriBox> boxes;
    vector<int> cellOffsets;
    vector<int> cellTris;
    double gMinX = 0.0, gMaxX = 0.0, gMinY = 0.0, gMaxY = 0.0;
    double invCellX = 1.0, invCellY = 1.0;

    void build(
        const Mesh& face,
        double minZ = -1e9,
        double roiMinX = -1e9,
        double roiMaxX =  1e9,
        double roiMinY = -1e9,
        double roiMaxY =  1e9
    ) {
        boxes.clear();
        cellOffsets.clear();
        cellTris.clear();
        const int nv = face.num();
        if (nv <= 0 || face.faces.empty()) return;
        boxes.reserve(face.faces.size());
        double minX =  std::numeric_limits<double>::infinity();
        double maxX = -std::numeric_limits<double>::infinity();
        double minY =  std::numeric_limits<double>::infinity();
        double maxY = -std::numeric_limits<double>::infinity();
        auto addTri = [&](const V& a, const V& p1, const V& p2) {
            if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z) ||
                !std::isfinite(p1.x) || !std::isfinite(p1.y) || !std::isfinite(p1.z) ||
                !std::isfinite(p2.x) || !std::isfinite(p2.y) || !std::isfinite(p2.z)) return;
            if ((std::max)({a.z, p1.z, p2.z}) < minZ) return;
            double x0 = (std::min)({a.x, p1.x, p2.x}) - 1e-4, x1 = (std::max)({a.x, p1.x, p2.x}) + 1e-4;
            if (x1 < roiMinX || x0 > roiMaxX) return;
            double y0 = (std::min)({a.y, p1.y, p2.y}) - 1e-4, y1 = (std::max)({a.y, p1.y, p2.y}) + 1e-4;
            if (y1 < roiMinY || y0 > roiMaxY) return;
            V e1 = p1 - a, e2 = p2 - a;
            V nrm = unit(cross(e1, e2));
            boxes.push_back({a, e1, e2, nrm, x0, x1, y0, y1});
            minX = (std::min)(minX, x0); maxX = (std::max)(maxX, x1);
            minY = (std::min)(minY, y0); maxY = (std::max)(maxY, y1);
        };
        for (const auto& [i, j, k, l] : face.faces) {
            if (i < 0 || i >= nv || j < 0 || j >= nv || k < 0 || k >= nv || l < 0 || l >= nv) continue;
            const V& pa = face.p[size_t(i)];
            const V& pb = face.p[size_t(j)];
            const V& pc = face.p[size_t(k)];
            const V& pd = face.p[size_t(l)];
            if ((std::max)({pa.z, pb.z, pc.z, pd.z}) < minZ) continue;
            if ((std::max)({pa.x, pb.x, pc.x, pd.x}) + 1e-4 < roiMinX ||
                (std::min)({pa.x, pb.x, pc.x, pd.x}) - 1e-4 > roiMaxX) continue;
            if ((std::max)({pa.y, pb.y, pc.y, pd.y}) + 1e-4 < roiMinY ||
                (std::min)({pa.y, pb.y, pc.y, pd.y}) - 1e-4 > roiMaxY) continue;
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
                addTri(pa, pb, pd);
                addTri(pb, pc, pd);
            } else {
                addTri(pa, pb, pc);
                addTri(pa, pc, pd);
            }
        }
        if (boxes.empty()) return;
        gMinX = minX; gMaxX = maxX;
        gMinY = minY; gMaxY = maxY;
        invCellX = double(kGridN) / (std::max)(1e-3, maxX - minX);
        invCellY = double(kGridN) / (std::max)(1e-3, maxY - minY);
        cellOffsets.assign(size_t(kNumCells + 1), 0);
        for (const auto& t : boxes) {
            int ix0 = std::clamp(int((t.minX - minX) * invCellX), 0, kGridN - 1);
            int ix1 = std::clamp(int((t.maxX - minX) * invCellX), 0, kGridN - 1);
            int iy0 = std::clamp(int((t.minY - minY) * invCellY), 0, kGridN - 1);
            int iy1 = std::clamp(int((t.maxY - minY) * invCellY), 0, kGridN - 1);
            for (int cy = iy0; cy <= iy1; ++cy) {
                size_t rowOff = size_t(cy) * size_t(kGridN);
                for (int cx = ix0; cx <= ix1; ++cx) {
                    cellOffsets[rowOff + size_t(cx) + 1]++;
                }
            }
        }
        for (int c = 1; c <= kNumCells; ++c) {
            cellOffsets[size_t(c)] += cellOffsets[size_t(c - 1)];
        }
        cellTris.resize(size_t(cellOffsets[size_t(kNumCells)]));
        vector<int> writePos(cellOffsets.begin(), cellOffsets.begin() + kNumCells);
        for (int ti = 0; ti < int(boxes.size()); ++ti) {
            const auto& t = boxes[size_t(ti)];
            int ix0 = std::clamp(int((t.minX - minX) * invCellX), 0, kGridN - 1);
            int ix1 = std::clamp(int((t.maxX - minX) * invCellX), 0, kGridN - 1);
            int iy0 = std::clamp(int((t.minY - minY) * invCellY), 0, kGridN - 1);
            int iy1 = std::clamp(int((t.maxY - minY) * invCellY), 0, kGridN - 1);
            for (int cy = iy0; cy <= iy1; ++cy) {
                size_t rowOff = size_t(cy) * size_t(kGridN);
                for (int cx = ix0; cx <= ix1; ++cx) {
                    size_t cellIdx = rowOff + size_t(cx);
                    cellTris[size_t(writePos[cellIdx]++)] = ti;
                }
            }
        }
    }

    double queryZ(double x, double y) const {
        if (boxes.empty() || !std::isfinite(x) || !std::isfinite(y) ||
            x < gMinX || x > gMaxX || y < gMinY || y > gMaxY) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        int cx = std::clamp(int((x - gMinX) * invCellX), 0, kGridN - 1);
        int cy = std::clamp(int((y - gMinY) * invCellY), 0, kGridN - 1);
        size_t cellIdx = size_t(cy) * size_t(kGridN) + size_t(cx);
        int beg = cellOffsets[cellIdx];
        int end = cellOffsets[cellIdx + 1];
        bool hit = false;
        double bestZ = -std::numeric_limits<double>::infinity();
        for (int idx = beg; idx < end; ++idx) {
            const auto& t = boxes[size_t(cellTris[size_t(idx)])];
            if (x < t.minX || x > t.maxX || y < t.minY || y > t.maxY) continue;
            double d = t.b.x * t.c.y - t.b.y * t.c.x;
            if (d <= 1e-9) continue; // front-facing CCW exterior triangles only (matches querySurface)
            double u = ((x - t.a.x) * t.c.y - (y - t.a.y) * t.c.x) / d;
            double v = ((y - t.a.y) * t.b.x - (x - t.a.x) * t.b.y) / d;
            if (u >= -1e-4 && v >= -1e-4 && u + v <= 1.0001) {
                bestZ = (std::max)(bestZ, t.a.z + t.b.z * u + t.c.z * v);
                hit = true;
            }
        }
        return hit ? bestZ : std::numeric_limits<double>::quiet_NaN();
    }

    bool querySurface(double x, double y, double& outZ, V& outN) const {
        if (boxes.empty() || !std::isfinite(x) || !std::isfinite(y) ||
            x < gMinX || x > gMaxX || y < gMinY || y > gMaxY) {
            return false;
        }
        int cx = std::clamp(int((x - gMinX) * invCellX), 0, kGridN - 1);
        int cy = std::clamp(int((y - gMinY) * invCellY), 0, kGridN - 1);
        size_t cellIdx = size_t(cy) * size_t(kGridN) + size_t(cx);
        int beg = cellOffsets[cellIdx];
        int end = cellOffsets[cellIdx + 1];
        bool hit = false;
        double bestZ = -std::numeric_limits<double>::infinity();
        V bestN{0.0, 0.0, 1.0};
        for (int idx = beg; idx < end; ++idx) {
            const auto& t = boxes[size_t(cellTris[size_t(idx)])];
            if (x < t.minX || x > t.maxX || y < t.minY || y > t.maxY) continue;
            double d = t.b.x * t.c.y - t.b.y * t.c.x;
            if (d <= 1e-9) continue; // front-facing CCW exterior skin triangles only
            double u = ((x - t.a.x) * t.c.y - (y - t.a.y) * t.c.x) / d;
            double v = ((y - t.a.y) * t.b.x - (x - t.a.x) * t.b.y) / d;
            if (u >= -1e-4 && v >= -1e-4 && u + v <= 1.0001) {
                double zVal = t.a.z + t.b.z * u + t.c.z * v;
                if (!hit || zVal > bestZ) {
                    bestZ = zVal;
                    bestN = (mag2(t.n) > 1e-12 && t.n.z > 0.0) ? t.n : V{0.0, 0.0, 1.0};
                    hit = true;
                }
            }
        }
        if (!hit) return false;
        outZ = bestZ;
        outN = bestN;
        return true;
    }
};

// Bilaterally symmetric C1 eyeball clearance clamp.
// Evaluates against the nearer eye (+X -> eyeL, -X -> eyeR) and preserves v.x == 0.0 strictly on
// midline vertices even on small heads whose left/right eye clearance bands overlap!
inline void clampSymmetricEyeClearance(
    Mesh& face, V eyeL, V eyeR, double eyeballRadius, double eyeClear,
    bool useLensEyeball = false, double lensCapHalfAngleDeg = 66.0,
    double eyeCantDeg = 17.5, double irisAngleDeg = 27.0,
    double outerCanthusWrapDeg = 0.0, double irisOffsetXMm = 0.0,
    double gazeCantFactor = 0.58, double scW = 1.0
) {
    double clear = (std::max)(0.25, eyeClear);
    double bandMax = clear + 0.90;
    double bandR = eyeballRadius + bandMax;
    double bandR2 = bandR * bandR;
    double invBandSpan = 1.0 / (std::max)(1e-6, bandMax - 0.05);

    double lensCapZ = -eyeballRadius;
    double lensRearMinZ = -eyeballRadius;
    V gazeDirL{0.0, 0.0, 1.0}, gazeDirR{0.0, 0.0, 1.0};
    if (useLensEyeball) {
        double aLimbDeg = std::clamp(irisAngleDeg, 8.0, 56.0);
        double capRad = rad(std::clamp(lensCapHalfAngleDeg, (std::max)(aLimbDeg + 14.0, 48.0), 118.0));
        // Include full +-30 deg yaw / +-20 deg pitch gaze sweep margin in lens clearance envelope!
        double gazeCapRad = (std::min)(pi * 0.96, capRad + rad(36.0));
        lensCapZ = eyeballRadius * std::cos(gazeCapRad);
        lensRearMinZ = lensCapZ - 0.18 * eyeballRadius * std::sin(capRad);
        double offsetYawRad = std::asin(std::clamp(irisOffsetXMm / (std::max)(1.0, eyeballRadius), -0.35, 0.35));
        double gazeYaw = rad((eyeCantDeg + 0.16 * std::clamp(outerCanthusWrapDeg, 0.0, 24.0)) * std::clamp(gazeCantFactor, 0.0, 1.0)) - offsetYawRad;
        gazeDirL = { std::sin(gazeYaw), 0.0, std::cos(gazeYaw)};
        gazeDirR = {-std::sin(gazeYaw), 0.0, std::cos(gazeYaw)};
    }

    auto pushMinAbsXYZ = [](V v, V eye, double targetR, double clampedX) -> V {
        double dx = clampedX - eye.x;
        double reqYZ2 = (std::max)(0.0, targetR * targetR - dx * dx);
        double dy = v.y - eye.y;
        double dz = v.z - eye.z;
        double curYZ2 = dy * dy + dz * dz;
        if (curYZ2 < reqYZ2) {
            double reqYZ = std::sqrt(reqYZ2);
            if (curYZ2 > 1e-12) {
                double sc = reqYZ / std::sqrt(curYZ2);
                return {clampedX, eye.y + dy * sc, eye.z + dz * sc};
            }
            return {clampedX, eye.y, eye.z + reqYZ};
        }
        return {clampedX, v.y, v.z};
    };

    for (V& v : face.p) {
        if (std::abs(v.x) < 1e-9) {
            // Exact midline vertex: keep v.x == 0.0 and push symmetrically in YZ to clear both eyes
            V mid{0.0, v.y, v.z};
            V relMid = mid - eyeL;
            double r2 = mag2(relMid);
            if (r2 < bandR2) {
                double capMask = useLensEyeball ? smooth(lensRearMinZ - 2.0, lensCapZ, dot(relMid, gazeDirL)) : 1.0;
                if (capMask > 1e-5) {
                    double r = std::sqrt((std::max)(1e-9, r2));
                    double d = r - eyeballRadius;
                    double t = sat((d - 0.05) * invBandSpan);
                    double rawR = (std::max)(r, eyeballRadius + clear + 0.90 * t * t);
                    double targetR = mix(r, rawR, capMask);
                    v = pushMinAbsXYZ(mid, eyeL, targetR, 0.0);
                }
            }
            continue;
        }
        bool isLeft = (v.x > 0.0);
        V eye = isLeft ? eyeL : eyeR;
        V rel = v - eye;
        double r2 = mag2(rel);
        if (r2 >= bandR2) continue;
        double capMask = useLensEyeball ? smooth(lensRearMinZ - 2.0, lensCapZ, dot(rel, isLeft ? gazeDirL : gazeDirR)) : 1.0;
        if (capMask <= 1e-5) continue;
        double r = std::sqrt((std::max)(1e-9, r2));
        double d = r - eyeballRadius;
        double t = sat((d - 0.05) * invBandSpan);
        double rawR = (std::max)(r, eyeballRadius + clear + 0.90 * t * t);
        double targetR = mix(r, rawR, capMask);
        V cand = eye + rel * (targetR / r);
        // Prevent non-midline vertices from crossing OR collapsing onto x=0 (avoids left/right vault welding!)
        // Scale floor by scW and never push a vertex further from x=0 than its original |v.x| (prevents chibi nasal-bridge pinch).
        const double floorX = (std::min)(std::abs(v.x), 0.8 * (std::max)(0.1, scW));
        if (isLeft && cand.x < floorX) {
            cand = pushMinAbsXYZ(v, eye, targetR, floorX);
        } else if (!isLeft && cand.x > -floorX) {
            cand = pushMinAbsXYZ(v, eye, targetR, -floorX);
        }
        v = cand;
    }
}

// Extract ordered open boundary ring from a mesh (picks lowest-Y boundary cycle if multiple exist).
// Flat packed uint64_t sorted-edge scan + direct-indexed next-vertex table (zero RB-tree allocations!).
inline Loop extractLowestBoundaryLoop(const Mesh& m) {
    const int nv = m.num();
    if (nv <= 0 || m.faces.empty()) return {};
    struct DirEdge {
        uint64_t key;
        int a;
        int b;
    };
    vector<DirEdge> edges;
    edges.reserve(m.faces.size() * 4);
    for (const auto& f : m.faces) {
        for (int j = 0; j < 4; ++j) {
            int a = f[j], b = f[(j + 1) & 3];
            if (a >= 0 && a < nv && b >= 0 && b < nv && a != b) {
                edges.push_back({packEdge(a, b), a, b});
            }
        }
    }
    if (edges.empty()) return {};
    std::sort(edges.begin(), edges.end(), [](const DirEdge& x, const DirEdge& y) {
        return x.key < y.key;
    });
    vector<int> nextV(size_t(nv), -1);
    vector<int> bndStarts;
    for (size_t lo = 0; lo < edges.size(); ) {
        size_t hi = lo + 1;
        while (hi < edges.size() && edges[hi].key == edges[lo].key) ++hi;
        if (hi - lo == 1) {
            int a = edges[lo].a;
            int b = edges[lo].b;
            if (nextV[size_t(a)] < 0) bndStarts.push_back(a);
            nextV[size_t(a)] = b;
        }
        lo = hi;
    }
    if (bndStarts.empty()) return {};
    vector<uint8_t> visited(size_t(nv), 0);
    Loop bestLoop;
    double bestY = 1e30;
    for (int start : bndStarts) {
        if (visited[size_t(start)] || nextV[size_t(start)] < 0) continue;
        Loop cycle;
        int cur = start;
        bool closed = false;
        while (cur >= 0 && !visited[size_t(cur)]) {
            visited[size_t(cur)] = 1;
            cycle.push_back(cur);
            int nxt = nextV[size_t(cur)];
            if (nxt == start) {
                closed = true;
                break;
            }
            cur = nxt;
        }
        if (closed && cycle.size() >= 3) {
            double avgY = 0.0;
            for (int v : cycle) avgY += m.p[size_t(v)].y;
            avgY /= double(cycle.size());
            if (avgY < bestY) {
                bestY = avgY;
                bestLoop = std::move(cycle);
            }
        }
    }
    return bestLoop;
}

// Advance a closed vertex ring across one Catmull-Clark subdivide(1) pass by inserting each edge midpoint.
// Single allocation-free face scan using flat inRing/ringPos/firstSeg arrays (zero nested vector allocations!).
inline Loop advanceSubdivRing(const Mesh& m, const Loop& ring) {
    if (ring.empty()) return {};
    const int nv = m.num();
    const int n = int(ring.size());
    vector<uint8_t> inRing(size_t(nv), 0);
    vector<int> ringPos(size_t(nv), -1);
    for (int i = 0; i < n; ++i) {
        int vi = ring[size_t(i)];
        if (vi >= 0 && vi < nv) {
            inRing[size_t(vi)] = 1;
            ringPos[size_t(vi)] = i;
        }
    }
    vector<int> firstSeg(size_t(nv), -1);
    vector<int> segMid(size_t(n), -1);
    auto recordAdj = [&](int rVert, int other) {
        int ri = ringPos[size_t(rVert)];
        int prev = firstSeg[size_t(other)];
        if (prev < 0) {
            firstSeg[size_t(other)] = ri;
        } else if (prev != ri) {
            if ((prev + 1) % n == ri) segMid[size_t(prev)] = other;
            else if ((ri + 1) % n == prev) segMid[size_t(ri)] = other;
        }
    };
    for (const auto& f : m.faces) {
        for (int j = 0; j < 4; ++j) {
            int a = f[j], b = f[(j + 1) & 3];
            if (a < 0 || a >= nv || b < 0 || b >= nv) continue;
            if (inRing[size_t(a)] && !inRing[size_t(b)]) recordAdj(a, b);
            else if (inRing[size_t(b)] && !inRing[size_t(a)]) recordAdj(b, a);
        }
    }
    Loop out;
    out.reserve(size_t(n) * 2);
    for (int i = 0; i < n; ++i) {
        out.push_back(ring[size_t(i)]);
        if (segMid[size_t(i)] >= 0) out.push_back(segMid[size_t(i)]);
    }
    return out;
}

} // namespace detail

inline void applyEyeLashPreset(HeadParams& p, EyeLashPreset preset) {
    const double kNaN = std::numeric_limits<double>::quiet_NaN();
    const double scH = detail::scaleH(p);
    const HeadParams kDef{};
    // Preserve caller/archetype eyeCenterX baseline across preset switches so reconcile never leaks
    // a prior preset's shifted eyeCenterX into the next preset (P1-17), while honoring manual overrides.
    if (!std::isfinite(p.presetBaseEyeCenterX_) || !std::isfinite(p.presetLastEyeCenterX_) ||
        std::abs(p.eyeCenterX - p.presetLastEyeCenterX_) > 1e-9) {
        p.presetBaseEyeCenterX_ = p.eyeCenterX;
    } else {
        p.eyeCenterX = p.presetBaseEyeCenterX_;
    }
    // Cleanly reset all preset-controlled eyeball, cant, iris & brow-offset fields aligned with
    // HeadParams{} defaults (17.5 deg cant / 27.0 deg iris) scaled by scH so preset switching never leaks.
    p.eyeCantDeg                = kDef.eyeCantDeg;
    p.outerCanthusWrapDeg       = 0.0;
    p.useLensEyeball            = false;
    p.eyeballRadius             = kDef.eyeballRadius * scH;
    p.irisAngleDeg              = kDef.irisAngleDeg;
    p.irisOffsetXMm             = 0.0;
    p.browOffsetYMm             = kDef.browOffsetYMm * scH;
    p.browWidthMm               = kNaN;
    p.eyeUpperPeakShiftU        = 0.0;
    p.eyeUpperArchFullness      = 0.0;
    p.eyeUpperOuterSlope        = 0.0;
    p.eyeUpperFlatness          = 0.0;
    p.eyeLowerFlatness          = 0.0;
    p.eyeLowerPeakShiftU        = 0.0;
    p.eyeInnerCornerSharpness   = 0.0;
    p.eyeOuterCornerSharpness   = 0.0;
    p.eyeInnerCanthusDropMm     = 0.0;
    p.eyeOuterCanthusDropMm     = 0.0;
    p.lashWingPitchDeg          = kNaN;
    p.lashWingCurve             = kNaN;
    p.lashWingWrapFactor        = 0.78;
    p.lashInnerThickFrac        = kNaN;
    p.lashPeakPosFrac           = kNaN;
    p.lashTipEndTaper           = kNaN;
    p.lashBladeWedgeProfile     = true;
    p.lashOuterStopPhiDeg       = 0.0;
    p.lashForwardProjMm         = 0.0;
    p.lashFeatherAngleDeg       = kNaN;
    p.lashFeatherSpreadDeg      = kNaN;
    p.lashFeatherStartPhiDeg    = kNaN;
    p.lashFeatherLenFrac        = kNaN;
    p.lashFeatherCurve          = kNaN;
    p.lashFeatherTriangular     = -1;
    p.lashUpperAccentBand       = -1;
    p.lashAccentBandOffsetMm    = kNaN;
    p.lashAccentBandWidthMm     = kNaN;
    p.lashCurlOutMm             = kNaN;
    p.lowerEyelinerOuterStopDeg = kNaN;
    p.lowerEyelinerWidthMm      = kNaN;
    p.lowerLashStartPhiDeg      = kNaN;
    p.lowerLashEndPhiDeg        = kNaN;
    p.lowerLashSweepDeg         = kNaN;
    p.lowerLashLenMm            = kNaN;
    p.lowerLashTriangular       = -1;
    p.lowerLashRootWidthMm      = kNaN;
    p.lowerCenterCluster        = -1;
    p.lowerCenterSpikeLenMm     = kNaN;
    p.lowerCenterSpikeWidthMm   = kNaN;
    p.lowerCenterSpikePhiDeg    = -92.0;
    p.doubleLidOffsetMm         = kNaN;
    p.doubleLidSpanStartDeg     = 144.0;
    p.doubleLidSpanEndDeg       = 20.0;
    p.doubleLidWidthMm          = kNaN;
    p.doubleLidOuterLiftMm      = 0.0;
    p.customLidContour.clear();
    p.customLashTufts.clear();

    switch (preset) {
        case EyeLashPreset::BoldMoeDoll:
            p.eyeApertureShape         = EyeApertureShape::RoundMoe;
            p.eyeHalfW                 = 21.5 * scH;
            p.eyeUpperH                = 18.2 * scH;
            p.eyeLowerH                = 15.2 * scH;
            p.eyeTiltDeg               = 1.5;
            p.eyeCantDeg               = 16.0;
            p.outerCanthusWrapDeg      = 12.0;
            p.useLensEyeball           = true;
            p.eyeballRadius            = 34.0 * scH;
            p.irisAngleDeg             = 24.5;
            p.irisOffsetXMm            = 1.5 * scH;
            p.lashStyle                = 1; // BoldMoeCrescent
            p.lashThicknessMm          = 3.2 * scH;
            p.lashWingLenMm            = 6.4 * scH;
            p.lashBladeDepthMm         = 1.05 * scH;
            p.lashTipEndTaper          = 0.14;
            p.outerLashFeathers        = 2;
            p.buildLowerEyeliner       = true;
            p.lowerEyelinerSpanFrac    = 0.44;
            p.lowerLashTicks           = 2;
            p.buildDoubleLid           = true;
            p.doubleLidOffsetMm        = 2.6 * scH;
            p.browWidthMm              = 1.05 * scH;
            break;

        case EyeLashPreset::SleekCatEye:
            p.eyeApertureShape         = EyeApertureShape::SharpAlmond;
            p.eyeHalfW                 = 20.5 * scH;
            p.eyeUpperH                = 14.2 * scH;
            p.eyeLowerH                = 10.0 * scH;
            p.eyeTiltDeg               = 4.5;
            p.eyeCantDeg               = 14.0;
            p.irisAngleDeg             = 22.0;
            p.eyeUpperPeakShiftU       = -0.06;
            p.eyeUpperArchFullness     = 0.85;
            p.eyeUpperOuterSlope       = 0.14;
            p.eyeInnerCanthusDropMm    = 2.4 * scH;
            p.eyeOuterCanthusDropMm    = -1.2 * scH;
            p.eyeInnerCornerSharpness  = 0.62;
            p.eyeOuterCornerSharpness  = 0.78;
            p.lashStyle                = 3; // SleekCatEye
            p.lashThicknessMm          = 2.65 * scH;
            p.lashWingLenMm            = 8.4 * scH;
            p.lashWingPitchDeg         = 4.5;
            p.lashWingCurve            = 0.04;
            p.lashBladeDepthMm         = 0.72 * scH;
            p.lashTipEndTaper          = 0.12;
            p.outerLashFeathers        = 1;
            p.lashFeatherAngleDeg      = 10.0;
            p.lashFeatherLenFrac       = 0.34;
            p.buildLowerEyeliner       = true;
            p.lowerEyelinerSpanFrac    = 0.56;
            p.lowerEyelinerOuterStopDeg = 1.5;
            p.lowerLashTicks           = 3;
            p.buildDoubleLid           = true;
            p.doubleLidOffsetMm        = 2.7 * scH;
            p.doubleLidWidthMm         = 0.24 * scH;
            p.browWidthMm              = 0.95 * scH;
            break;

        case EyeLashPreset::IdolGraphic:
            p.eyeApertureShape         = EyeApertureShape::IdolOval;
            p.eyeHalfW                 = 20.5 * scH;
            p.eyeUpperH                = 16.5 * scH;
            p.eyeLowerH                = 12.8 * scH;
            p.eyeTiltDeg               = 4.0;
            p.eyeCantDeg               = 16.5;
            p.outerCanthusWrapDeg      = 10.0;
            p.irisAngleDeg             = 22.0;
            p.eyeUpperPeakShiftU       = -0.08;
            p.eyeUpperArchFullness     = 0.35;
            p.eyeInnerCanthusDropMm    = 1.2 * scH;
            p.eyeOuterCanthusDropMm    = -0.6 * scH;
            p.eyeOuterCornerSharpness  = 0.68;
            p.lashStyle                = 4; // IdolGraphicArch
            p.lashThicknessMm          = 3.4 * scH;
            p.lashWingLenMm            = 7.8 * scH;
            p.lashWingPitchDeg         = 8.0;
            p.lashWingCurve            = 0.06;
            p.lashBladeDepthMm         = 0.78 * scH;
            p.lashTipEndTaper          = 0.12;
            p.outerLashFeathers        = 1;
            p.lashFeatherAngleDeg      = 24.0;
            p.lashFeatherStartPhiDeg   = 18.0;
            p.lashFeatherLenFrac       = 0.52;
            p.lashFeatherTriangular    = 1;
            p.buildLowerEyeliner       = true;
            p.lowerEyelinerSpanFrac    = 0.30;
            p.lowerEyelinerOuterStopDeg = 2.0;
            p.lowerEyelinerWidthMm     = 0.24 * scH;
            p.lowerLashTicks           = 2;
            p.lowerLashStartPhiDeg     = -56.0;
            p.lowerLashEndPhiDeg       = -24.0;
            p.lowerLashLenMm           = 1.65 * scH;
            p.lowerLashTriangular      = 1;
            p.buildDoubleLid           = true;
            p.doubleLidOffsetMm        = 3.0 * scH;
            p.doubleLidWidthMm         = 0.22 * scH;
            p.browWidthMm              = 1.15 * scH;
            break;

        case EyeLashPreset::DramaticDoubleWing:
            p.eyeApertureShape         = EyeApertureShape::SharpAlmond;
            p.eyeHalfW                 = 21.2 * scH;
            p.eyeUpperH                = 13.8 * scH;
            p.eyeLowerH                = 10.2 * scH;
            p.eyeTiltDeg               = 5.5;
            p.eyeCantDeg               = 16.5;
            p.outerCanthusWrapDeg      = 10.0;
            p.irisAngleDeg             = 22.0;
            p.eyeInnerCanthusDropMm    = 2.6 * scH;
            p.eyeOuterCanthusDropMm    = -1.4 * scH;
            p.eyeInnerCornerSharpness  = 0.72;
            p.eyeOuterCornerSharpness  = 0.85;
            p.eyeLowerFlatness         = 0.16;
            p.lashStyle                = 5; // DramaticDoubleWing
            p.lashThicknessMm          = 3.35 * scH;
            p.lashWingLenMm            = 10.2 * scH;
            p.lashWingPitchDeg         = 9.0;
            p.lashWingCurve            = 0.08;
            p.lashBladeDepthMm         = 0.82 * scH;
            p.lashTipEndTaper          = 0.12;
            p.outerLashFeathers        = 2;
            p.lashFeatherAngleDeg      = 28.0;
            p.lashFeatherSpreadDeg     = 11.0;
            p.lashFeatherStartPhiDeg   = 22.0;
            p.lashFeatherLenFrac       = 0.46;
            p.lashFeatherTriangular    = 1;
            p.buildLowerEyeliner       = true;
            p.lowerEyelinerSpanFrac    = 0.62;
            p.lowerEyelinerOuterStopDeg = 1.0;
            p.lowerEyelinerWidthMm     = 0.42 * scH;
            p.lowerLashTicks           = 4;
            p.lowerLashStartPhiDeg     = -78.0;
            p.lowerLashEndPhiDeg       = -24.0;
            p.lowerLashLenMm           = 2.35 * scH;
            p.lowerLashTriangular      = 1;
            p.lowerCenterCluster       = 1;
            p.lowerCenterSpikeLenMm    = 3.1 * scH;
            p.lowerCenterSpikeWidthMm  = 1.30 * scH;
            p.buildDoubleLid           = true;
            p.doubleLidOffsetMm        = 2.5 * scH;
            p.doubleLidWidthMm         = 0.28 * scH;
            p.browWidthMm              = 1.05 * scH;
            break;

        case EyeLashPreset::DreamyFeathered:
            p.eyeApertureShape         = EyeApertureShape::SoftFlatTop;
            p.eyeHalfW                 = 20.0 * scH;
            p.eyeUpperH                = 14.5 * scH;
            p.eyeLowerH                = 11.8 * scH;
            p.eyeTiltDeg               = -1.5;
            p.eyeCantDeg               = 16.5;
            p.outerCanthusWrapDeg      = 8.0;
            p.irisAngleDeg             = 22.0;
            p.eyeUpperFlatness         = 0.42;
            p.eyeLowerFlatness         = 0.22;
            p.eyeOuterCanthusDropMm    = 1.8 * scH;
            p.lashStyle                = 6; // FeatheredLayered
            p.lashThicknessMm          = 2.75 * scH;
            p.lashWingLenMm            = 6.6 * scH;
            p.lashWingPitchDeg         = -3.0;
            p.lashWingCurve            = -0.05;
            p.lashBladeDepthMm         = 0.72 * scH;
            p.lashTipEndTaper          = 0.14;
            p.lashUpperAccentBand      = 1;
            p.lashAccentBandOffsetMm   = 1.15 * scH;
            p.lashAccentBandWidthMm    = 0.72 * scH;
            p.outerLashFeathers        = 3;
            p.lashFeatherAngleDeg      = 24.0;
            p.lashFeatherSpreadDeg     = 9.0;
            p.lashFeatherStartPhiDeg   = 28.0;
            p.lashFeatherLenFrac       = 0.44;
            p.lashFeatherTriangular    = 0;
            p.buildLowerEyeliner       = true;
            p.lowerEyelinerSpanFrac    = 0.50;
            p.lowerEyelinerOuterStopDeg = 3.0;
            p.lowerEyelinerWidthMm     = 0.28 * scH;
            p.lowerLashTicks           = 4;
            p.lowerLashStartPhiDeg     = -110.0;
            p.lowerLashEndPhiDeg       = -28.0;
            p.lowerLashLenMm           = 1.95 * scH;
            p.lowerLashTriangular      = 0;
            p.buildDoubleLid           = true;
            p.doubleLidOffsetMm        = 3.4 * scH;
            p.doubleLidWidthMm         = 0.24 * scH;
            p.doubleLidOuterLiftMm     = -0.6 * scH;
            p.browWidthMm              = 1.10 * scH;
            break;

        case EyeLashPreset::CoolHalfLidded:
            p.eyeApertureShape         = EyeApertureShape::SoftFlatTop;
            p.eyeHalfW                 = 20.5 * scH;
            p.eyeUpperH                = 11.2 * scH;
            p.eyeLowerH                = 8.6 * scH;
            p.eyeTiltDeg               = 2.0;
            p.eyeCantDeg               = 14.0;
            p.irisAngleDeg             = 22.0;
            p.eyeUpperFlatness         = 0.46;
            p.eyeLowerFlatness         = 0.34;
            p.eyeInnerCornerSharpness  = 0.48;
            p.eyeOuterCornerSharpness  = 0.46;
            p.eyeInnerCanthusDropMm    = 1.8 * scH;
            p.lashStyle                = 2; // DelicateNatural
            p.lashThicknessMm          = 1.90 * scH;
            p.lashWingLenMm            = 4.6 * scH;
            p.lashWingPitchDeg         = 1.5;
            p.lashWingCurve            = 0.02;
            p.lashBladeDepthMm         = 0.52 * scH;
            p.lashTipEndTaper          = 0.12;
            p.outerLashFeathers        = 0;
            p.buildLowerEyeliner       = true;
            p.lowerEyelinerSpanFrac    = 0.34;
            p.lowerEyelinerOuterStopDeg = 3.0;
            p.lowerLashTicks           = 0;
            p.buildDoubleLid           = true;
            p.doubleLidOffsetMm        = 2.3 * scH;
            p.doubleLidWidthMm         = 0.22 * scH;
            p.browWidthMm              = 1.25 * scH;
            break;

        case EyeLashPreset::RealisticCurled:
            p.eyeApertureShape         = EyeApertureShape::ClassicAlmond;
            p.eyeHalfW                 = 18.2 * scH;
            p.eyeUpperH                = 10.4 * scH;
            p.eyeLowerH                = 7.6 * scH;
            p.eyeTiltDeg               = 2.5;
            p.eyeCantDeg               = 14.0;
            p.irisAngleDeg             = 22.0;
            p.eyeInnerCornerSharpness  = 0.38;
            p.eyeOuterCornerSharpness  = 0.42;
            p.eyeInnerCanthusDropMm    = 1.4 * scH;
            p.lashStyle                = 7; // CurledRealisticFringe
            p.lashThicknessMm          = 1.35 * scH;
            p.lashWingLenMm            = 3.4 * scH;
            p.lashWingPitchDeg         = 8.0;
            p.lashWingCurve            = 0.08;
            p.lashBladeDepthMm         = 0.52 * scH;
            p.lashTipEndTaper          = 0.16;
            p.lashCurlOutMm            = 3.0 * scH;
            p.outerLashFeathers        = 0;
            p.buildLowerEyeliner       = true;
            p.lowerEyelinerSpanFrac    = 0.42;
            p.lowerEyelinerWidthMm     = 0.22 * scH;
            p.lowerLashTicks           = 5;
            p.lowerLashStartPhiDeg     = -118.0;
            p.lowerLashEndPhiDeg       = -24.0;
            p.lowerLashLenMm           = 1.9 * scH;
            p.buildDoubleLid           = true;
            p.doubleLidOffsetMm        = 3.1 * scH;
            p.doubleLidWidthMm         = 0.20 * scH;
            p.browWidthMm              = 1.45 * scH;
            break;

        case EyeLashPreset::ClassicAnime:
        default:
            p.eyeApertureShape         = EyeApertureShape::ClassicAlmond;
            p.eyeHalfW                 = 19.5 * scH;
            p.eyeUpperH                = 14.2 * scH;
            p.eyeLowerH                = 10.5 * scH;
            p.eyeTiltDeg               = 3.0;
            p.eyeCantDeg               = 14.0;
            p.irisAngleDeg             = 22.0;
            p.lashStyle                = 0; // ClassicWinged
            p.lashThicknessMm          = 2.45 * scH;
            p.lashWingLenMm            = 6.4 * scH;
            p.lashWingPitchDeg         = 8.0;
            p.lashWingCurve            = 0.08;
            p.lashBladeDepthMm         = 0.78 * scH;
            p.lashTipEndTaper          = 0.14;
            p.outerLashFeathers        = 2;
            p.buildLowerEyeliner       = true;
            p.lowerEyelinerSpanFrac    = 0.44;
            p.lowerLashTicks           = 3;
            p.buildDoubleLid           = true;
            p.doubleLidOffsetMm        = 3.0 * scH;
            p.browWidthMm              = 1.15 * scH;
            break;
    }

    // 1. Keep eyebrow arch strictly above upper lid + double-eyelid crease (zero brow/crease collision!)
    const double dlOff = std::isfinite(p.doubleLidOffsetMm) ? p.doubleLidOffsetMm : 0.0;
    p.browOffsetYMm = (std::max)(p.browOffsetYMm, p.eyeUpperH + (std::max)(7.5 * scH, dlOff + 3.5 * scH));

    // 2. Eyeball/aperture ratio safety (prevents 0.90*R corner blunting and full-sphere clearance warnings!)
    {
        const double apMax = (std::max)(p.eyeHalfW, p.eyeUpperH);
        if (apMax > 0.72 * (std::max)(1.0, p.eyeballRadius)) {
            p.useLensEyeball = true;
            p.eyeballRadius = (std::max)(p.eyeballRadius, apMax / 0.72);
        }
    }

    // 3. Reconcile eyeCenterX / eyeballRadius / aperture against actual cranial eyeHole walls
    //    so innerRimX > col1X + 1.0*scH and outerRimX < colOuterX - 1.5*scH on any headHalfW / headHeight!
    const int maxEyeCols = p.buildEars ? 6 : 7;
    const double col1X = (std::max)(
        detail::evalSkull(p, p.eyeHeightFrac, rad(10.0)).x,
        p.headHalfW * std::sin(rad(10.0))
    );
    const double colOuterX = detail::evalSkull(p, p.eyeHeightFrac, rad(double(1 + maxEyeCols) * 10.0)).x;
    const double minInnerTarget = col1X + 1.05 * scH;
    const double maxOuterTarget = colOuterX - 1.55 * scH;
    if (maxOuterTarget > minInnerTarget + 2.0 * scH) {
        auto measureRimX = [&]() -> std::pair<double, double> {
            const double bc = detail::resolveBaseEyeClear(p);
            const V eyeL = detail::computeEyeCenter(p, +1.0);
            double inX = std::numeric_limits<double>::infinity();
            double outX = -std::numeric_limits<double>::infinity();
            for (double phi : {pi - pi / 6.0, pi, pi + pi / 6.0}) {
                inX = (std::min)(inX, detail::evalLidRim(p, eyeL, phi, bc + 0.10, 0.0).x);
            }
            for (double phi : {-pi / 6.0, 0.0, pi / 6.0}) {
                outX = (std::max)(outX, detail::evalLidRim(p, eyeL, phi, bc + 0.10, 0.0).x);
            }
            return {inX, outX};
        };

        if (p.eyeCenterX < minInnerTarget || p.eyeCenterX > maxOuterTarget) {
            p.eyeCenterX = 0.5 * (minInnerTarget + maxOuterTarget);
        }
        auto [inX, outX] = measureRimX();

        auto tryShiftEyeCenterX = [&](double delta) -> bool {
            if (std::abs(delta) <= 1e-12) return false;
            const double prevCenterX = p.eyeCenterX;
            const double prevInX = inX;
            const double prevOutX = outX;
            const double prevEyeX = detail::computeEyeCenter(p, +1.0).x;
            p.eyeCenterX += delta;
            auto rim = measureRimX();
            const double newInX = rim.first;
            const double newOutX = rim.second;
            if (std::abs(newInX - prevInX) < 1e-6 && std::abs(newOutX - prevOutX) < 1e-6) {
                p.eyeCenterX = prevCenterX;
                return false;
            }
            const double newEyeX = detail::computeEyeCenter(p, +1.0).x;
            const double actualDelta = newEyeX - prevEyeX;
            if (delta < 0.0 && actualDelta > delta + 1e-6) {
                // Partially pinned at minEyeX: land p.eyeCenterX cleanly at exact effective shift
                p.eyeCenterX = prevCenterX + actualDelta;
                rim = measureRimX();
                inX = rim.first;
                outX = rim.second;
            } else {
                inX = newInX;
                outX = newOutX;
            }
            return true;
        };

        // First try shifting eyeCenterX inward ONLY if shifting p.eyeCenterX actually moves xEye
        // (if computeEyeCenter pins xEye at minEyeX, revert p.eyeCenterX and tighten eyeballRadius first!)
        if (outX > maxOuterTarget) {
            const double shiftIn = outX - maxOuterTarget;
            const double slackIn = (std::max)(0.0, inX - minInnerTarget);
            const double slackGuard = (std::max)(1e-4 * scH, 1e-5);
            if (slackIn > slackGuard) {
                const double reqShift = (shiftIn < slackIn - 0.5 * slackGuard)
                    ? (shiftIn + 0.1 * slackGuard)
                    : (slackIn - 0.5 * slackGuard);
                tryShiftEyeCenterX(-reqShift);
            }
        }
        // Second, if outer rim still overflows because eyeballRadius > apMax/0.72 pins minEyeX outward,
        // tighten eyeballRadius cleanly toward apMax/0.72 while keeping aperture full-size!
        if (outX > maxOuterTarget) {
            const double minR = (std::max)(p.eyeHalfW, p.eyeUpperH) / 0.72;
            if (p.eyeballRadius > minR + 1e-4) {
                double hiR = p.eyeballRadius;
                p.useLensEyeball = true;
                p.eyeballRadius = minR;
                auto [inLo, outLo] = measureRimX();
                if (outLo > maxOuterTarget) {
                    // Tightening R toward minR can lower minEyeX and unpin an overly-wide eyeCenterX;
                    // try shifting eyeCenterX inward now before falling back to aperture shrinking so
                    // repeated calls converge bit-identically.
                    inX = inLo; outX = outLo;
                    const double shiftIn2 = outX - maxOuterTarget;
                    const double slackIn2 = (std::max)(0.0, inX - minInnerTarget);
                    const double slackGuard = (std::max)(1e-4 * scH, 1e-5);
                    if (slackIn2 > slackGuard) {
                        const double reqShift2 = (shiftIn2 < slackIn2 - 0.5 * slackGuard)
                            ? (shiftIn2 + 0.1 * slackGuard)
                            : (slackIn2 - 0.5 * slackGuard);
                        if (tryShiftEyeCenterX(-reqShift2)) {
                            inLo = inX; outLo = outX;
                        }
                    }
                }
                if (outLo <= maxOuterTarget) {
                    double loR = minR;
                    for (int it = 0; it < 12; ++it) {
                        double midR = 0.5 * (loR + hiR);
                        p.eyeballRadius = midR;
                        auto [inM, outM] = measureRimX();
                        if (outM <= maxOuterTarget && inM >= minInnerTarget) loR = midR;
                        else hiR = midR;
                    }
                    p.eyeballRadius = loR;
                }
                auto rim = measureRimX(); inX = rim.first; outX = rim.second;
            }
        }
        // Third, if outer rim STILL overflows (e.g. extra-narrow headHalfW), scale aperture + eyeball proportionally
        for (int iter = 0; iter < 16 && (outX > maxOuterTarget || inX < minInnerTarget); ++iter) {
            if (inX < minInnerTarget && outX + (minInnerTarget - inX) <= maxOuterTarget) {
                if (tryShiftEyeCenterX((minInnerTarget - inX) + 0.10 * scH)) {
                    continue;
                }
            }
            const double availSpan = maxOuterTarget - minInnerTarget;
            const double curSpan = (std::max)(1e-3, outX - inX);
            const double fit = std::clamp((availSpan / curSpan) * 0.96, 0.70, 0.96);
            p.eyeHalfW *= fit;
            p.eyeUpperH *= fit;
            p.eyeLowerH *= fit;
            p.eyeballRadius *= fit;
            p.irisOffsetXMm *= fit;
            p.eyeCenterX = 0.5 * (minInnerTarget + maxOuterTarget);
            auto rim = measureRimX(); inX = rim.first; outX = rim.second;
        }
        // Re-verify eyeball/aperture ratio safety after any proportional scaling
        const double apMaxFinal = (std::max)(p.eyeHalfW, p.eyeUpperH);
        if (apMaxFinal > 0.72 * (std::max)(1.0, p.eyeballRadius)) {
            p.useLensEyeball = true;
            p.eyeballRadius = (std::max)(p.eyeballRadius, apMaxFinal / 0.72);
        }
        p.browOffsetYMm = (std::max)(p.browOffsetYMm, p.eyeUpperH + (std::max)(7.5 * scH, dlOff + 3.5 * scH));
    }
    p.presetLastEyeCenterX_ = p.eyeCenterX;
}

// Build the complete commercial-grade parametric anime base head (Face, Eye_L, Eye_R, MouthInner, Brows_Lashes).
inline HeadPack build(const HeadParams& p = {}) {
    double scH = detail::scaleH(p);
    double scZ = detail::scaleZ(p);
    double neckBotY = detail::resolveNeckBottomY(p);

    HeadPack pack;
    pack.leftEyeCenter  = detail::computeEyeCenter(p, +1.0);
    pack.rightEyeCenter = detail::computeEyeCenter(p, -1.0);
    pack.noseTip        = detail::evalSkull(p, p.noseHeightFrac, 0.0);
    pack.chinApex       = detail::evalSkull(p, 0.014, 0.0);
    pack.crownCenter    = {0.0, p.chinY + p.headHeight, p.craniumCenterZ - 4.0 * scZ};

    // 1. Welded Quad Control Cage for Face (4 neck/submental rings + 20 cranial rings x 36 columns + pole-free 8x10 gridCap dome!)
    // Stopping skull latitude rings at yRel=0.858 and closing the dome with gridCap() eliminates the
    // UV-sphere crown star pole (max valence = 4!) and cuts Face sliver triangles well below 8%.
    const auto& yRels = detail::kSkullYRels;
    Mesh& face = pack.face;
    Grid g;
    // If capping the neck bottom, prepend one flat concentric inset ring so Catmull-Clark subdiv
    // produces a crisp flat neck base with ZERO scalloped edge ripples!
    int neckRowOffset = 0;
    if (!p.openNeckBottom) {
        extend(face, g, face.ring(36, [&](double t) {
            return V{p.neckRadiusX * 0.62 * std::sin(t), neckBotY, p.neckCenterZ + p.neckRadiusZ * 0.62 * std::cos(t)};
        }));
        neckRowOffset = 1;
    }
    for (int nr = 0; nr < 6; ++nr) {
        extend(face, g, face.ring(36, [&](double t) { return detail::evalNeckRing(p, nr, t); }));
    }
    for (double yr : yRels) {
        extend(face, g, face.ring(36, [&](double t) { return detail::evalSkull(p, yr, t); }));
    }
    Loop trackedNeckRing = g[neckRowOffset];
    if (!p.openNeckBottom) {
        Loop botRot = g.front();
        std::rotate(botRot.begin(), botRot.begin() + 32, botRot.end());
        face.gridCap(botRot, 0.0, 8);
    }
    // Pole-free 8x10 Coons-patch cranial dome closure with exact +-X bilateral symmetry
    // (rotating 36-vert ring by 32 = -4 places corners symmetrically at +-40 deg and +-140 deg!).
    {
        Loop crownRot = g.back();
        std::rotate(crownRot.begin(), crownRot.begin() + 32, crownRot.end());
        Loop domeVerts = face.gridCap(crownRot, 0.0, 8);
        // Project interior gridCap vertices smoothly onto the exact analytical cranial ellipsoid dome
        // continued from yRel = 0.60 (C1 continuous at yRel = 0.858, exact +-X symmetry).
        double rxMax = 1e-6, zMin = 1e30, zMax = -1e30;
        for (int vi : crownRot) {
            rxMax = (std::max)(rxMax, std::abs(face.p[vi].x));
            zMin = (std::min)(zMin, face.p[vi].z);
            zMax = (std::max)(zMax, face.p[vi].z);
        }
        const double ringCenterZ = 0.5 * (zMin + zMax);
        const double rzMax = (std::max)(1e-6, 0.5 * (zMax - zMin));
        const double ringYRel = yRels.back();
        const double y60 = p.chinY + 0.60 * p.headHeight;
        const double domeRadY = 0.40 * p.headHeight;
        const double sRing = std::sqrt((std::max)(1e-6, 1.0 - sq((ringYRel - 0.60) / 0.40)));
        for (int vi : domeVerts) {
            V& pt = face.p[vi];
            double nx = pt.x / rxMax;
            double nz = (pt.z - ringCenterZ) / rzMax;
            double r2 = (std::min)(1.0, nx * nx + nz * nz);
            double r60 = (std::min)(0.9999, sRing * std::sqrt(r2));
            pt.y = y60 + domeRadY * std::sqrt((std::max)(0.0, 1.0 - r60 * r60));
            if (std::abs(pt.x) < 1e-9) pt.x = 0.0;
        }
    }

    // Excavate mouth, symmetric outward-canted eye sockets, and optional sculpted 3D ears BEFORE subdiv!
    int baseRow = 6 + neckRowOffset;

    const auto rowBnd = detail::resolveFaceRowBounds(p);
    const int eyeLoRow = baseRow + rowBnd.eyeLoIdx;
    const int eyeHiRow = baseRow + rowBnd.eyeHiIdx;

    HeadParams pMouth = p;
    pMouth.mouthHeightFrac = rowBnd.effMouthFrac;
    Loop mouthHole = face.hole(g, baseRow + rowBnd.mouthLoIdx, baseRow + rowBnd.mouthHiIdx, -2, 4);
    detail::buildOral(face, mouthHole, pMouth);

    // Dynamically enclose both inner and outer canthus arcs so buildOrbit never folds over nasal or cheek columns!
    const double baseClear = detail::resolveBaseEyeClear(p);
    double outerRimX = -std::numeric_limits<double>::infinity();
    for (double phi : {-pi / 6.0, 0.0, pi / 6.0}) {
        outerRimX = (std::max)(outerRimX, detail::evalLidRim(p, pack.leftEyeCenter, phi, baseClear + 0.10, 0.0).x);
    }
    double innerRimX = std::numeric_limits<double>::infinity();
    for (double phi : {pi - pi / 6.0, pi, pi + pi / 6.0}) {
        innerRimX = (std::min)(innerRimX, detail::evalLidRim(p, pack.leftEyeCenter, phi, baseClear + 0.10, 0.0).x);
    }
    const double hwEye = (std::max)(1.0, detail::sectionHalfWidth(p, p.eyeHeightFrac));
    const double outerReqDeg = std::asin(sat((outerRimX + 4.5 * detail::scaleW(p)) / hwEye)) * 180.0 / pi;
    const int maxEyeCols = p.buildEars ? 6 : 7;
    const int eyeStartCol = 1;
    int eyeSpanCols = std::clamp(int(std::ceil(outerReqDeg / 10.0)) - eyeStartCol, 4, maxEyeCols);
    // Verify the actual cranial cage outer wall encloses outerRimX across the eye rows
    const int midEyeRow = (eyeLoRow + eyeHiRow) / 2;
    while (eyeSpanCols < maxEyeCols) {
        const double wallX = face.p[g[midEyeRow][eyeStartCol + eyeSpanCols]].x;
        if (wallX >= outerRimX + 1.5 * detail::scaleW(p)) break;
        ++eyeSpanCols;
    }
    (void)innerRimX; // guarded strictly lateral to col 1 via computeEyeCenter::minEyeX
    for (int s : {+1, -1}) {
        Loop eyeHole = face.hole(g, eyeLoRow, eyeHiRow, s == 1 ? eyeStartCol : -(eyeStartCol + eyeSpanCols), eyeSpanCols);
        if (s < 0) {
            // Rotate WITHOUT std::reverse so -X hole keeps consistent outward CCW cage winding
            // while aligning index 0 to (lo, -1), the exact mirror of +X's (lo, +1)!
            std::rotate(eyeHole.begin(), eyeHole.begin() + eyeSpanCols, eyeHole.end());
        }
        detail::buildOrbit(face, eyeHole, p, pack.leftEyeCenter, double(s));

        if (p.buildEars) {
            Loop earHole = face.hole(g, baseRow + 8, baseRow + 13, s == 1 ? 8 : -11, 3);
            if (s < 0) {
                std::rotate(earHole.begin(), earHole.begin() + 3, earHole.end());
            }
            detail::buildEar(face, earHole, p, double(s));
        }
    }

    auto computeCompactPerm = [](const Mesh& m) {
        const int nv = m.num();
        vector<int> perm(size_t(nv), -1);
        for (const auto& fc : m.faces) {
            for (int vi : fc) {
                if (vi >= 0 && vi < nv) perm[size_t(vi)] = 0;
            }
        }
        int nextIdx = 0;
        for (int i = 0; i < nv; ++i) {
            if (perm[size_t(i)] == 0) perm[size_t(i)] = nextIdx++;
        }
        return perm;
    };
    auto remapTrackedLoop = [](Loop& lp, const vector<int>& perm) {
        Loop remapped;
        remapped.reserve(lp.size());
        for (int vi : lp) {
            if (vi >= 0 && size_t(vi) < perm.size() && perm[size_t(vi)] >= 0) {
                remapped.push_back(perm[size_t(vi)]);
            }
        }
        lp.swap(remapped);
    };

    if (p.faceSubdivLevels > 0) {
        for (int lv = 0; lv < p.faceSubdivLevels; ++lv) {
            if (!p.openNeckBottom) {
                auto compactPerm = computeCompactPerm(face);
                remapTrackedLoop(trackedNeckRing, compactPerm);
            }
            face.subdivide(1);
            if (!p.openNeckBottom) {
                trackedNeckRing = detail::advanceSubdivRing(face, trackedNeckRing);
            }
        }
        // 1. Recover delicate anime nose-tip crispness slightly softened by Catmull-Clark averaging
        double noseY = p.chinY + p.headHeight * p.noseHeightFrac;
        double noseW = (std::max)(0.5, p.noseWidthMm);
        double tipBoost = (p.noseStyle == NoseStyle::MoeButton) ? 1.35 : 1.5;
        double tipSigY  = (p.noseStyle == NoseStyle::MoeButton) ? 4.2 : 5.5;
        double tipWidthScale = (p.noseStyle == NoseStyle::MoeButton) ? 1.00 : 0.85;
        for (V& v : face.p) {
            if (v.z > p.faceFrontZ - 12.0 * scZ) {
                v.z += tipBoost * scZ * gauss(v.y - noseY, tipSigY * scH) * gauss(v.x, noseW * tipWidthScale)
                     * smooth(p.faceFrontZ - 12.0 * scZ, p.faceFrontZ, v.z);
            }
        }
    }
    // 2. C1-smooth symmetric eyeball clearance clamp (runs for ALL faceSubdivLevels including 0!):
    //    guarantees >= max(0.95, 0.95*scH) mm eyelid-to-eyeball clearance for ANY HeadParams::eyeballRadius
    //    (scales gently for large-radius lens eyeballs to absorb sphere-chord sag across 24-seg rings)!
    {
        double sagPad = p.useLensEyeball ? (std::max)(0.0, (p.eyeballRadius - 22.0) * 0.012) : 0.0;
        double minEyeClear = (std::min)(baseClear + sagPad, (std::max)(0.25, p.eyeballRadius * 0.1));
        detail::clampSymmetricEyeClearance(
            face, pack.leftEyeCenter, pack.rightEyeCenter, p.eyeballRadius, minEyeClear,
            p.useLensEyeball, detail::effectiveLensCapHalfAngleDeg(p), p.eyeCantDeg, p.irisAngleDeg, p.outerCanthusWrapDeg, p.irisOffsetXMm, p.gazeCantFactor,
            detail::scaleW(p)
        );
    }
    if (!p.openNeckBottom) {
        auto compactPerm = computeCompactPerm(face);
        remapTrackedLoop(trackedNeckRing, compactPerm);
    }
    face.orient(!p.openNeckBottom);

    // Recompute pack.neckBottomLoop AFTER subdivide() and orient() so Stage 4 torso bridge
    // gets the exact post-subdivision ordered vertex ring!
    if (p.openNeckBottom) {
        Loop bnd = detail::extractLowestBoundaryLoop(face);
        if (!bnd.empty()) {
            // Canonicalize start at anterior midline (x ~ 0, +Z) and +theta direction (+X at index 1)
            size_t startIdx = 0;
            double bestScore = 1e30;
            for (size_t i = 0; i < bnd.size(); ++i) {
                V pt = face.p[bnd[i]];
                double score = std::abs(std::atan2(pt.x, pt.z - p.neckCenterZ));
                if (score < bestScore) { bestScore = score; startIdx = i; }
            }
            std::rotate(bnd.begin(), bnd.begin() + std::ptrdiff_t(startIdx), bnd.end());
            if (bnd.size() >= 3 && face.p[bnd[1]].x < face.p[bnd.back()].x) {
                std::reverse(bnd.begin() + 1, bnd.end());
            }
        }
        pack.neckBottomLoop = std::move(bnd);
    } else {
        pack.neckBottomLoop = std::move(trackedNeckRing);
    }

    // 2. Concave-Dish Eyeballs (Eye_L, Eye_R) with outward cant alignment & planar-frontal iris UV
    auto buildBall = [&](V eye, double sign, const string& nm) {
        Mesh m{nm};
        Grid bg;
        double R = p.eyeballRadius;
        double aLimbDeg = std::clamp(p.irisAngleDeg, 8.0, 56.0);
        double aLimb = rad(aLimbDeg);
        double rLimb = R * std::sin(aLimb);
        double zLimb = R * std::cos(aLimb);
        vector<double> degs;
        double maxDeg = 158.0;
        if (p.useLensEyeball) {
            maxDeg = detail::effectiveLensCapHalfAngleDeg(p);
            for (double mult : {0.38, 0.65, 0.82, 0.93, 1.00, 1.08, 1.24}) {
                double d = (std::min)(maxDeg - 3.0, mult * aLimbDeg);
                if (degs.empty() || d > degs.back() + 1.0) degs.push_back(d);
            }
            double lastD = degs.back();
            int nScl = std::clamp(int(std::round((maxDeg - lastD) / 7.5)), 2, 12);
            for (int si = 1; si <= nScl; ++si) {
                degs.push_back(mix(lastD, maxDeg, double(si) / double(nScl)));
            }
        } else {
            degs = {11., 18., 23., 26., 27.5, 30., 36., 45., 56., 68., 81., 95., 110., 125., 140., 158.};
        }
        // Align iris center with outward orbital cant + scaled wrap follow - medial irisOffsetXMm (exact parity with eye_template!)
        double offsetYawRad = std::asin(std::clamp(p.irisOffsetXMm / (std::max)(1.0, R), -0.35, 0.35));
        double gazeCant = (rad((p.eyeCantDeg + 0.16 * std::clamp(p.outerCanthusWrapDeg, 0.0, 24.0)) * std::clamp(p.gazeCantFactor, 0.0, 1.0)) - offsetYawRad) * sign;
        double cg = std::cos(gazeCant), sg = std::sin(gazeCant);
        const double uvDen = (std::max)(2.35 * (std::max)(1e-3, rLimb), 2.08 * R * std::sin(rad((std::min)(maxDeg, 90.0))));
        const double rUvFrontMax = (std::min)(0.485, R / uvDen);
        auto detachRearCapUVSeamFaces = [&](Mesh& eyeMesh, const vector<bool>& isRearFace) {
            if (eyeMesh.faces.empty() || isRearFace.size() != eyeMesh.faces.size()) return;
            const int nvEye = eyeMesh.num();
            if (nvEye <= 0) return;
            if (eyeMesh.uv.size() < size_t(nvEye)) eyeMesh.uv.resize(size_t(nvEye), V{});

            vector<bool> usedInRear(size_t(nvEye), false);
            vector<bool> usedInFront(size_t(nvEye), false);
            bool anyRear = false;
            for (size_t fi = 0; fi < eyeMesh.faces.size(); ++fi) {
                const bool rear = isRearFace[fi];
                anyRear = anyRear || rear;
                for (int vi : eyeMesh.faces[fi]) {
                    if (vi >= 0 && vi < nvEye) {
                        if (rear) usedInRear[size_t(vi)] = true;
                        else usedInFront[size_t(vi)] = true;
                    }
                }
            }
            if (!anyRear) return;

            auto worldToLocalXY = [&](int vi) -> std::pair<double, double> {
                V rel = eyeMesh.p[size_t(vi)] - eye;
                return {rel.x * cg - rel.z * sg, rel.y};
            };
            double maxExtent = 1e-6;
            for (int vi = 0; vi < nvEye; ++vi) {
                if (!usedInRear[size_t(vi)]) continue;
                auto [lx, ly] = worldToLocalXY(vi);
                maxExtent = (std::max)(maxExtent, (std::max)(std::abs(lx), std::abs(ly)));
            }
            auto mapRearCornerUV = [&](int vi) -> V {
                auto [lx, ly] = worldToLocalXY(vi);
                return {
                    0.042 + 0.029 * (lx / maxExtent),
                    0.042 - 0.029 * (ly / maxExtent),
                    0.0
                };
            };

            vector<int> capRimMap(size_t(nvEye), -1);
            for (int vi = 0; vi < nvEye; ++vi) {
                if (!usedInRear[size_t(vi)]) continue;
                if (!usedInFront[size_t(vi)]) {
                    eyeMesh.uv[size_t(vi)] = mapRearCornerUV(vi);
                } else {
                    capRimMap[size_t(vi)] = eyeMesh.add(eyeMesh.p[size_t(vi)], mapRearCornerUV(vi));
                }
            }
            for (size_t fi = 0; fi < eyeMesh.faces.size(); ++fi) {
                if (!isRearFace[fi]) continue;
                for (int& idx : eyeMesh.faces[fi]) {
                    if (idx >= 0 && size_t(idx) < capRimMap.size() && capRimMap[size_t(idx)] >= 0) {
                        idx = capRimMap[size_t(idx)];
                    }
                }
            }
        };

        const double effConcave = std::isfinite(p.irisConcaveMm) ? (std::max)(0.0, p.irisConcaveMm) : 0.0;
        for (size_t ri = 0; ri < degs.size(); ++ri) {
            double deg = degs[ri];
            double a = rad(deg);
            double r = R * std::sin(a);
            double z = (deg <= aLimbDeg && !(p.useLensEyeball && ri + 1 == degs.size()))
                ? (std::max)(0.05 * R, zLimb - effConcave * (1.0 - sq(r / (std::max)(1e-3, rLimb))))
                : (R * std::cos(a));
            Loop row;
            for (int j = 0; j < 24; ++j) {
                double u = tau * j / 24.0;
                double lx = r * std::cos(u), ly = r * std::sin(u);
                double wx =  lx * cg + z * sg;
                double wz = -lx * sg + z * cg;
                double tu = 0.05, tv = 0.05;
                if (deg > 90.0) {
                    // Continue past-90-deg rings strictly monotonically outward in sclera UV space (zero UV foldover/iris crossing!)
                    double tPast = sat((deg - 90.0) / (std::max)(1.0, maxDeg - 90.0));
                    double rUv = mix(rUvFrontMax, (std::min)(0.496, rUvFrontMax + 0.015), tPast);
                    tu = sat(0.5 + rUv * std::cos(u));
                    tv = sat(0.5 - rUv * std::sin(u));
                } else {
                    // Preserve clean radial sclera UV mapping past equatorial rings without collapsing onto [0,1] borders!
                    tu = sat(0.5 + lx / uvDen);
                    tv = sat(0.5 - ly / uvDen);
                }
                row.push_back(m.add(eye + V{wx, ly, wz}, {tu, tv, 0.0}));
            }
            extend(m, bg, row);
        }
        // Pole-free all-quad caps on anterior iris center & posterior eyeball
        Loop frontVerts = m.gridCap(bg.front(), 0.0, 6);
        for (int vi : frontVerts) {
            V rel = m.p[vi] - eye;
            double lx = rel.x * cg - rel.z * sg;
            double ly = rel.y;
            double r = std::hypot(lx, ly);
            double z = (std::max)(0.05 * R, zLimb - effConcave * (1.0 - sq((std::min)(1.0, r / (std::max)(1e-3, rLimb)))));
            m.p[vi] = eye + V{lx * cg + z * sg, ly, -lx * sg + z * cg};
            m.uv[vi] = {sat(0.5 + lx / uvDen),
                        sat(0.5 - ly / uvDen), 0.0};
        }
        size_t backCapFaceStart = m.cursor();
        if (p.useLensEyeball) {
            m.gridCap(bg.back(), -0.18 * R * std::sin(rad(maxDeg)), 6);
        } else {
            Loop backVerts = m.gridCap(bg.back(), 0.0, 6);
            for (int vi : backVerts) {
                V rel = m.p[vi] - eye;
                m.p[vi] = eye + unit(rel) * R;
            }
        }
        // Orient watertight single-index sphere FIRST so every face (including rear cap) has outward winding,
        // then detach rear-cap UV seam along bg.back() onto clean sclera corner patch [0.013, 0.071]^2.
        m.orient(true);
        vector<bool> isRearFace(m.faces.size(), false);
        for (size_t fi = backCapFaceStart; fi < m.faces.size(); ++fi) {
            isRearFace[fi] = true;
        }
        detachRearCapUVSeamFaces(m, isRearFace);
        return m;
    };
    if (p.buildLegacyEyeBrows) {
        pack.eyeL = buildBall(pack.leftEyeCenter, +1.0, "Eye_L");
        pack.eyeR = buildBall(pack.rightEyeCenter, -1.0, "Eye_R");
    }

    // 3. Recessed Oral Cavity Anatomy (curved upper/lower dental arches + tongue, scaled to mouthHalfW/headHeight)
    {
        Mesh& mi = pack.mouthInner;
        double yM = pMouth.chinY + pMouth.mouthHeightFrac * pMouth.headHeight;
        double zM = detail::midlineFrontZ(pMouth, pMouth.mouthHeightFrac) - 14.5 * scZ;
        double archHalfW = (std::max)(1.0, p.mouthHalfW * 0.90);
        for (int s : {+1, -1}) {
            Grid tg;
            for (int k = 0; k <= 10; ++k) {
                double t = k / 10.0;
                double x = mix(-archHalfW, archHalfW, t);
                double archZ = zM - 3.6 * scZ * sq(x / archHalfW);
                extend(mi, tg, mi.ring(8, [&](double u) {
                    return V{x, yM + s * (3.0 * scH + 2.0 * scH * std::cos(u)), archZ + 1.5 * scZ * std::sin(u)};
                }));
            }
            mi.cap(tg.front());
            mi.cap(tg.back());
        }
        ellipsoid(mi, {0.0, yM - 4.8 * scH, zM - 11.0 * scZ}, {p.mouthHalfW * 0.85, 3.6 * scH, 8.5 * scZ});
        mi.orient(true);
    }

    // 4. Surface-Projected Solid-Core Winged Upper Lashes, Crease, Lower-Lash Ticks & Brows
    if (p.buildLegacyEyeBrows) {
        Mesh& bl = pack.browsLashes;
        detail::FaceRayGrid faceRay;
        const double scW = detail::scaleW(p);
        const double roiPadX = (std::max)(12.0 * scW, p.lashWingLenMm + 6.0 * scH);
        const double roiMaxX = (std::max)(p.headHalfW + 4.0 * scW, p.eyeCenterX + p.eyeHalfW * 1.35 + roiPadX);
        const double browSlopeSpanY = std::abs(std::tan(rad(std::clamp(p.browSlopeDeg, -65.0, 65.0)))) * (p.eyeHalfW * 1.35);
        const double roiMinY = pack.leftEyeCenter.y - p.eyeLowerH - (std::max)(14.0 * scH, 8.0);
        const double roiMaxY = pack.leftEyeCenter.y + (std::max)(p.eyeUpperH + 14.0 * scH, p.browOffsetYMm + browSlopeSpanY + 12.0 * scH) + 6.0 * scH;
        faceRay.build(face, p.craniumCenterZ, -roiMaxX, roiMaxX, roiMinY, roiMaxY);

        auto sweepRibbon = [&](const vector<std::array<double, 4>>& guide, double sign, int segs, int groupId) {
            if (guide.size() < 2) return;
            const size_t faceStart = bl.cursor();
            vector<V> centers(size_t(segs + 1));
            vector<double> widths(size_t(segs + 1)), radii(size_t(segs + 1));
            for (int k = 0; k <= segs; ++k) {
                double f = double(k) / segs * (guide.size() - 1);
                int i0 = (std::min)(int(guide.size()) - 2, int(f));
                double t = f - i0;
                double gx = mix(guide[i0][0], guide[i0 + 1][0], t);
                double gy = mix(guide[i0][1], guide[i0 + 1][1], t);
                double gz = mix(guide[i0][2], guide[i0 + 1][2], t);
                double gw = mix(guide[i0][3], guide[i0 + 1][3], t);
                double gr = 0.20 * scZ + (std::min)(0.95 * scZ, gw * 0.44);
                // Multi-point surface clearance projection across ribbon height -> zero brow/lash skin clipping!
                // On ray miss (NaN), gz stays unmodified instead of snapping forward to faceFrontZ!
                for (int sy = -1; sy <= 1; ++sy) {
                    double sz = faceRay.queryZ(sign * gx, gy + 0.55 * sy * gw);
                    if (std::isfinite(sz)) gz = (std::max)(gz, sz + gr + 0.45 * scZ);
                }
                centers[size_t(k)] = V{sign * gx, gy, gz};
                widths[size_t(k)]  = gw;
                radii[size_t(k)]   = gr;
            }
            // Orient each cross-section ring using local parallel-transported frame (tan, up, out) so temple-clamped
            // lash wings wrapping along -Z and steep lower-lash ticks never flip or collapse flat!
            Grid rg;
            V prevOut{0.0, 0.0, 1.0};
            V prevUp{0.0, 1.0, 0.0};
            bool hasPrevUp = false;
            for (int k = 0; k <= segs; ++k) {
                V tan = centers[size_t((std::min)(segs, k + 1))] - centers[size_t((std::max)(0, k - 1))];
                if (mag2(tan) < 1e-10) tan = V{sign, 0.0, 0.0};
                else tan = unit(tan);
                V upHint = hasPrevUp ? prevUp : V{0.0, 1.0, 0.0};
                V outDir = cross(upHint, tan * sign);
                if (mag2(outDir) < 1e-8) {
                    outDir = prevOut - tan * dot(prevOut, tan);
                    if (mag2(outDir) < 1e-8) outDir = V{0.0, 0.0, 1.0};
                    else outDir = unit(outDir);
                } else {
                    outDir = unit(outDir);
                }
                if (dot(outDir, prevOut) < 0.0) outDir = outDir * -1.0;
                V upDir = unit(cross(tan * sign, outDir));
                if (mag2(upDir) < 1e-8) upDir = prevUp;
                if (hasPrevUp) {
                    if (dot(upDir, prevUp) < 0.0) { upDir = upDir * -1.0; outDir = outDir * -1.0; }
                } else {
                    if (upDir.y < 0.0) { upDir = upDir * -1.0; outDir = outDir * -1.0; }
                }
                prevOut = outDir;
                prevUp = upDir;
                hasPrevUp = true;
                const V& c = centers[size_t(k)];
                const double gw = widths[size_t(k)], gr = radii[size_t(k)];
                extend(bl, rg, bl.ring(8, [&](double u) {
                    return c + upDir * (gw * std::cos(u)) + outDir * (sign * gr * std::sin(u));
                }));
            }
            bl.cap(rg.front());
            bl.cap(rg.back());
            bl.mark(faceStart, groupId);
        };

        for (double sign : {+1.0, -1.0}) {
            // (a) Bold continuous winged anime upper eyelash hugging the canted upper lid rim
            const double outerPhi = (p.lashOuterStopPhiDeg > 0.0)
                ? rad(std::clamp(p.lashOuterStopPhiDeg, 0.5, 26.0))
                : ((p.lashStyle == 1) ? rad(9.0) : 0.0);
            vector<std::array<double, 4>> lash;
            for (int i = 0; i <= 14; ++i) {
                double t = i / 14.0;
                double phi = mix(pi, outerPhi, t);
                V rim = detail::evalLidRim(p, pack.leftEyeCenter, phi, baseClear + 0.60 * scH, 0.45 * scH);
                V outDir = unit(rim - pack.leftEyeCenter);
                V pt = rim + outDir * ((0.95 + 0.45 * smooth(0.55, 1.0, t)) * scH);
                double sz = faceRay.queryZ(sign * pt.x, pt.y + 0.5 * scH);
                if (std::isfinite(sz)) pt.z = (std::max)(pt.z, sz + 0.95 * scZ);
                double w = (std::max)(0.10 * scH, 0.42 * scH + (p.lashThicknessMm - 0.42 * scH) * smooth(0.05, 0.55, t) * (1.0 - 0.10 * smooth(0.88, 1.0, t)));
                lash.push_back({pt.x, pt.y + 0.50 * scH, pt.z, w});
            }
            // Crisp sweeping anime outer wing continuing smoothly from outer corner along temple curve
            // (clamped strictly inside lateral temple width so large moe/chibi eyes never float past headHalfW!)
            if (p.lashWingLenMm > 0.1 && !lash.empty()) {
                // Anchor wing root exactly on the clamped lash endpoint (matching Y shift & faceRay Z)
                V oc{lash.back()[0], lash.back()[1], lash.back()[2]};
                auto clampWingPt = [&](double rawX, double rawY, double rawZ, double extraBackZ, double zOff) -> V {
                    double yRel = sat((rawY - p.chinY) / (std::max)(1.0, p.headHeight));
                    double skullMaxX = (std::max)(1.0, detail::sectionHalfWidth(p, yRel) - 0.8 * scW);
                    double excess = (std::max)(0.0, rawX - skullMaxX);
                    double wx = (std::min)(rawX, skullMaxX);
                    // Wrap any lateral excess cleanly backward along the temple tangent (-Z)
                    double wz = rawZ - extraBackZ - excess * 0.95;
                    double szW = faceRay.queryZ(sign * wx, rawY);
                    if (std::isfinite(szW)) wz = (std::max)(wz, szW + zOff * scZ);
                    return {wx, rawY, wz};
                };
                V w1 = clampWingPt(oc.x + p.lashWingLenMm * 0.50, oc.y + 1.6 * scH, oc.z, 2.0 * scZ, 1.4);
                V w2 = clampWingPt(oc.x + p.lashWingLenMm,        oc.y + 3.5 * scH, oc.z, 5.2 * scZ, 1.3);
                lash.push_back({w1.x, w1.y, w1.z, p.lashThicknessMm * 0.68});
                lash.push_back({w2.x, w2.y, w2.z, 0.20 * scH});
            }
            sweepRibbon(lash, sign, 30, 10); // GroupUpperLash = 10

            // (b) Delicate upper double-eyelid crease line (optional via buildDoubleLid)
            if (p.buildDoubleLid) {
                vector<std::array<double, 4>> crease;
                for (int i = 0; i <= 10; ++i) {
                    double t = i / 10.0;
                    V rim = detail::evalLidRim(p, pack.leftEyeCenter, mix(pi * 0.85, pi * 0.12, t), baseClear + 0.45 * scH, 3.6 * scH);
                    double cz = rim.z + 0.5 * scZ;
                    double sz = faceRay.queryZ(sign * rim.x, rim.y + 0.8 * scH);
                    if (std::isfinite(sz)) cz = (std::max)(cz, sz + 0.85 * scZ);
                    double w = (0.16 + 0.26 * std::sin(pi * t)) * scH;
                    crease.push_back({rim.x, rim.y + 0.8 * scH, cz, w});
                }
                sweepRibbon(crease, sign, 16, 12); // GroupDoubleLid = 12
            }

            // (c) Tapered lower-lash ticks along outer lower lid
            if (p.lowerLashTicks > 0) {
                for (int k = 0; k < p.lowerLashTicks; ++k) {
                    double frac = mix(0.32, 0.84, p.lowerLashTicks > 1 ? double(k) / (p.lowerLashTicks - 1) : 0.6);
                    double phi = mix(-pi * 0.68, -pi * 0.16, frac);
                    V rim = detail::evalLidRim(p, pack.leftEyeCenter, phi, baseClear + 0.45 * scH, 0.45 * scH);
                    V base = rim + unit(rim - pack.leftEyeCenter) * (0.85 * scZ);
                    double tickLen = mix(2.0, 3.2, frac) * scH;
                    V tip{base.x + 0.8 * scH * frac, base.y - tickLen, base.z - 0.5 * scZ};
                    double bz = base.z;
                    double szB = faceRay.queryZ(sign * base.x, base.y);
                    if (std::isfinite(szB)) bz = (std::max)(bz, szB + 0.95 * scZ);
                    double tz = tip.z;
                    double szT = faceRay.queryZ(sign * tip.x, tip.y);
                    if (std::isfinite(szT)) tz = (std::max)(tz, szT + 0.80 * scZ);
                    vector<std::array<double, 4>> tick{
                        {base.x, base.y, bz, 0.36 * scH},
                        {tip.x,  tip.y,  tz, 0.10 * scH}
                    };
                    sweepRibbon(tick, sign, 4, 11); // GroupLowerLash = 11
                }
            }
            // (c2) Clean lower eyelid rim liner (decoupled from lowerLashTicks, matching eye_template.hpp)
            if (p.buildLowerEyeliner) {
                vector<std::array<double, 4>> loLiner;
                double span = std::clamp(p.lowerEyelinerSpanFrac, 0.15, 0.94);
                for (int i = 0; i <= 12; ++i) {
                    double t = i / 12.0;
                    double phi = -mix(pi * span, pi * 0.10, t);
                    V rim = detail::evalLidRim(p, pack.leftEyeCenter, phi, baseClear + 0.35 * scH, 0.08 * scH);
                    double lz = rim.z + 0.3 * scZ;
                    double sz = faceRay.queryZ(sign * rim.x, rim.y);
                    if (std::isfinite(sz)) lz = (std::max)(lz, sz + 0.55 * scZ);
                    double w = (0.12 + 0.20 * std::sin(pi * t)) * scH;
                    loLiner.push_back({rim.x, rim.y, lz, w});
                }
                sweepRibbon(loLiner, sign, 16, 11); // GroupLowerLash = 11
            }

            // (d) Arched expressive eyebrow strip projected cleanly onto brow ridge (optional via buildBrows)
            if (p.buildBrows) {
                vector<std::array<double, 4>> brow;
                double yBrowBase = pack.leftEyeCenter.y + p.browOffsetYMm;
                double browSlope = std::tan(rad(std::clamp(p.browSlopeDeg, -65.0, 65.0)));
                for (int i = 0; i <= 14; ++i) {
                    double t = i / 14.0;
                    double bx = mix(p.eyeCenterX - p.eyeHalfW * 1.02, p.eyeCenterX + p.eyeHalfW * 1.24, t);
                    double by = yBrowBase + (bx - p.eyeCenterX) * browSlope + 2.6 * scH * std::sin(pi * t);
                    double sz = faceRay.queryZ(sign * bx, by);
                    double browZ;
                    if (std::isfinite(sz)) {
                        browZ = sz + 1.10 * scZ;
                    } else {
                        double yRelB = sat((by - p.chinY) / (std::max)(1.0, p.headHeight));
                        double hwB = detail::sectionHalfWidth(p, yRelB);
                        double thB = std::asin(std::clamp(bx / (std::max)(1.0, hwB), -0.98, 0.98));
                        browZ = detail::evalSkull(p, yRelB, thB).z + 1.10 * scZ;
                    }
                    const double effBrowW = std::isfinite(p.browWidthMm) ? p.browWidthMm : (1.28 * scH);
                    double browScale = std::clamp(effBrowW / (1.28 * scH), 0.25, 4.0);
                    double bw = (0.24 + 0.82 * std::pow(std::sin(pi * t), 0.75)) * scH * browScale;
                    brow.push_back({bx, by, browZ, bw});
                }
                sweepRibbon(brow, sign, 20, 13); // GroupBrow = 13
            }
        }
        bl.orient(true);
    }

    return pack;
}

// Compute C1-continuous commercial anime stylized vertex normals for `Face`.
// Blends geometric vertex normals smoothly toward a head-proportioned vertically elongated (prolate /
// egg-capsule) proxy ellipsoid centered behind the nose bridge:
//   n_proxy(x) = normalize((x - c) / (ax^2, ay^2, az^2)),  with ay > ax.
// Commercial NPR standard (MToon 1.0 / Guilty Gear / Blender Data Transfer): dampening N_y relative to
// N_x, N_z produces clean near-vertical cel shadow sweeps across forehead/cheek/chin under side & 3/4
// lights without plunging the lower face/chin into dark shadow under elevated studio key lighting,
// while auto-scaling semi-axes across anime, chibi, and tall/slender HeadParams.
// Stage 4/6 contract: compute BEFORE MikkTSpace TANGENT generation; in Stage 6 expressions, either omit
// targets[k].NORMAL (freezing rest stylized normals) or export stylized(morphed) - stylized(rest).
inline vector<V> computeStylizedFaceNormals(
    const Mesh& face,
    const HeadParams& p,
    double blend = 0.80,
    const V* eyeCenterOverride = nullptr,
    const double* mouthFrontZOverride = nullptr,
    const V* proxyCenterOverride = nullptr
) {
    double scH = detail::scaleH(p);
    double scW = detail::scaleW(p);
    double scZ = detail::scaleZ(p);
    int nv = face.num();
    vector<V> geo(static_cast<size_t>(nv), V{});
    for (const auto& [a, b, c, d] : face.faces) {
        if (a < 0 || a >= nv || b < 0 || b >= nv || c < 0 || c >= nv || d < 0 || d >= nv) continue;
        const V& pa = face.p[size_t(a)];
        const V& pb = face.p[size_t(b)];
        const V& pc = face.p[size_t(c)];
        const V& pd = face.p[size_t(d)];
        const V nBD0 = cross(pb - pa, pd - pa);
        const V nBD1 = cross(pc - pb, pd - pb);
        const V nAC0 = cross(pb - pa, pc - pa);
        const V nAC1 = cross(pc - pa, pd - pa);
        bool useBD = mag2(pb - pd) < mag2(pc - pa);
        const double dotBD = dot(nBD0, nBD1);
        const double dotAC = dot(nAC0, nAC1);
        const double minBD = (std::min)(mag2(nBD0), mag2(nBD1));
        const double minAC = (std::min)(mag2(nAC0), mag2(nAC1));
        if (useBD && ((dotBD < 0.0 && dotAC >= 0.0) || (minBD < 1e-18 && minAC >= 1e-18 && dotAC >= 0.0))) useBD = false;
        else if (!useBD && ((dotAC < 0.0 && dotBD >= 0.0) || (minAC < 1e-18 && minBD >= 1e-18 && dotBD >= 0.0))) useBD = true;
        if (useBD) {
            geo[size_t(a)] += nBD0; geo[size_t(b)] += nBD0; geo[size_t(d)] += nBD0;
            geo[size_t(b)] += nBD1; geo[size_t(c)] += nBD1; geo[size_t(d)] += nBD1;
        } else {
            geo[size_t(a)] += nAC0; geo[size_t(b)] += nAC0; geo[size_t(c)] += nAC0;
            geo[size_t(a)] += nAC1; geo[size_t(c)] += nAC1; geo[size_t(d)] += nAC1;
        }
    }
    const V defaultEyeL = detail::computeEyeCenter(p, +1.0);
    const V eyeL = eyeCenterOverride
        ? V{std::abs(eyeCenterOverride->x), eyeCenterOverride->y, eyeCenterOverride->z}
        : defaultEyeL;
    // Post-RBF shift alignment (P2-15): derive vertical/anterior offset from eyeCenterOverride when provided
    // so proxyCenter, anterior fade band, and mouth cavity box track applySymmetricRbfResidual deformations.
    const V rbfShift = eyeCenterOverride ? (eyeL - defaultEyeL) : V{};

    const double defaultProxyY = p.chinY + (p.eyeHeightFrac - 0.045) * p.headHeight;
    const double defaultProxyZ = (std::min)(p.faceFrontZ - 76.0 * scZ, p.craniumCenterZ + 8.0 * scZ);
    const V proxyCenter = proxyCenterOverride
        ? *proxyCenterOverride
        : V{0.0, defaultProxyY + rbfShift.y, defaultProxyZ + rbfShift.z};
    const double yShift = proxyCenterOverride ? (proxyCenter.y - defaultProxyY) : rbfShift.y;
    const double zShift = proxyCenterOverride ? (proxyCenter.z - defaultProxyZ) : rbfShift.z;
    // Head-proportioned prolate ellipsoid semi-axes (scale-adaptive floors avoid distorting tiny heads).
    double ax = (std::max)(10.0 * scW, p.headHalfW);
    double ay = (std::max)(ax * 1.12, p.headHeight * 0.39);
    double az = (std::max)(10.0 * scZ, (p.faceFrontZ - p.craniumCenterZ) * 0.82);
    double invAx2 = 1.0 / (ax * ax);
    double invAy2 = 1.0 / (ay * ay);
    double invAz2 = 1.0 / (az * az);

    // Ensure anterior Z fade starts cleanly ahead of proxyCenter.z so anterior jawlines never get pn.z < 0!
    double antZStart = (std::max)(p.craniumCenterZ - 12.0 * scZ + zShift, proxyCenter.z + 2.0 * scZ);
    double antZEnd   = (std::max)(p.craniumCenterZ + 38.0 * scZ + zShift, antZStart + 28.0 * scZ);

    // Localized 3D orbital vault bounds around leftEyeCenter / rightEyeCenter (preserves smooth
    // cel shading across lateral cheeks and forehead while keeping recessed eye vaults geometric).
    // Under useLensEyeball, clamp orbital box by actual aperture dimensions so large lens R (38-54 mm)
    // never bleeds across the nasal bridge or lower cheekbones!
    double orbRxBase = p.useLensEyeball ? (std::min)(p.eyeballRadius, p.eyeHalfW * 1.15) : p.eyeballRadius;
    double orbRyBase = p.useLensEyeball ? (std::min)(p.eyeballRadius, (std::max)(p.eyeUpperH, p.eyeLowerH) * 1.25) : p.eyeballRadius;
    double orbRzBase = p.useLensEyeball ? (std::min)(p.eyeballRadius, (std::max)(p.eyeHalfW, p.eyeUpperH) * 1.15) : p.eyeballRadius;
    double invOrbRx = 1.0 / (std::max)(4.0 * scW, orbRxBase + 3.8 * scW);
    double invOrbRy = 1.0 / (std::max)(4.0 * scH, orbRyBase + 3.2 * scH);
    double invOrbRz = 1.0 / (std::max)(4.0 * scZ, orbRzBase + 4.2 * scZ);
    double orbDepthLo = eyeL.z + p.eyeballRadius * (p.useLensEyeball ? 0.65 : 0.35);
    double orbDepthHi = eyeL.z + p.eyeballRadius * (p.useLensEyeball ? 0.90 : 0.72);

    HeadParams pMouth = p;
    pMouth.mouthHeightFrac = detail::resolveEffMouthFrac(p);
    double mouthY = pMouth.chinY + pMouth.mouthHeightFrac * pMouth.headHeight + yShift;
    double mouthFrontZ = mouthFrontZOverride
        ? *mouthFrontZOverride
        : (detail::midlineFrontZ(pMouth, pMouth.mouthHeightFrac) - 2.0 * scZ + zShift);

    vector<V> out(nv);
    for (int i = 0; i < nv; ++i) {
        V gn = unit(geo[i]);
        V pt = face.p[i];
        V d = pt - proxyCenter;
        V pn = unit({d.x * invAx2, d.y * invAy2, d.z * invAz2});

        double antZ = smootherstep(antZStart, antZEnd, pt.z);
        double antX = 1.0 - smootherstep(p.headHalfW * 0.82, p.headHalfW * 1.06, std::abs(pt.x));
        // Full chin-tip coverage (antY == 1.0 all the way down to chinY + 2*scH!) eliminates harsh
        // cone-chin light/shadow ridges under 3D perspective & directional side lighting.
        double antY = smootherstep(p.chinY + yShift - 22.0 * scH, p.chinY + yShift + 2.0 * scH, pt.y)
                    * (1.0 - smootherstep(p.chinY + yShift + p.headHeight * 0.78, p.chinY + yShift + p.headHeight * 0.96, pt.y));

        // Mask ONLY the localized 3D elliptical orbital vaults around left/right eyes (not lateral cheeks/forehead!)
        double ex = (std::abs(pt.x) - eyeL.x) * invOrbRx;
        double ey = (pt.y - eyeL.y) * invOrbRy;
        double ez = (pt.z - eyeL.z) * invOrbRz;
        double orbDist = std::sqrt(ex * ex + ey * ey + ez * ez);
        double inOrbitalVault = (1.0 - smootherstep(0.96, 1.24, orbDist))
                              * (1.0 - smootherstep(orbDepthLo, orbDepthHi, pt.z));
        double notDeepSocket = 1.0 - inOrbitalVault;

        // Gently preserve inner lip-parting cavity depth without affecting smooth cheek zone (|x| > 0.30*hw)
        double inMouthBox = (1.0 - smootherstep(p.mouthHalfW * 0.75, p.mouthHalfW * 1.15, std::abs(pt.x)))
                          * (1.0 - smootherstep(3.0 * scH, 7.5 * scH, std::abs(pt.y - mouthY)));
        double deepLipRecess = inMouthBox * (1.0 - smootherstep(mouthFrontZ - 7.0 * scZ, mouthFrontZ - 1.5 * scZ, pt.z));
        double cavityPreserve = (0.35 + 0.65 * notDeepSocket) * (1.0 - 0.65 * deepLipRecess);

        double w = blend * antZ * antX * antY * cavityPreserve;
        V blended = mix(gn, pn, w);
        // Guard anti-parallel (gn ~= -pn) blends symmetrically so midline (nx==0) & +/-X mirror symmetry stay exact
        if (dot(gn, pn) < -0.92 && mag2(blended) < 1e-4) {
            if (std::abs(pt.x) < 1e-9) {
                V pivot = cross(pn, V{1.0, 0.0, 0.0});
                blended = blended + unit(pivot) * 0.05 + pn * 0.05;
            } else {
                const double sx = (pt.x >= 0.0) ? 1.0 : -1.0;
                V pnAbs{pn.x * sx, pn.y, pn.z};
                V pivot = unit(cross(pnAbs, std::abs(pnAbs.y) < 0.9 ? V{0.0, 1.0, 0.0} : V{1.0, 0.0, 0.0}));
                pivot.x *= sx;
                blended = blended + pivot * 0.05 + pn * 0.05;
            }
        }
        V n = unit(blended);
        out[i] = (mag2(n) > 1e-12) ? n : ((mag2(pn) > 1e-12) ? pn : V{0.0, 0.0, 1.0});
    }
    return out;
}

// Landmark displacement pair for bounded 3D biharmonic RBF residual refinement on `HeadPack::face`.
struct RbfLandmarkPair {
    V src{};
    V dst{};
};

// Bounded, symmetric, neck-pinned 3D biharmonic RBF residual deformation (`phi(r) = r` in R^3).
// NOTE: Refines `pack.face.p` in place; call `eye_template::makeOrbitalSurfaceProjector(pack.face, pack.leftEyeCenter, pack.rightEyeCenter)` afterward
// if eyebrows/lashes will be projected onto the deformed face surface.
// CRITICAL SIGN NOTE: In 3D, `phi(r) = +r` is conditionally NEGATIVE definite on ker(P^T), so Tikhonov
// smoothing MUST subtract `- regLambda * I` (`(Phi - lambda*I) W + P C = dst - src`), NEVER `+ lambda*I`!
// Automatically:
//   1. Pairs opposite-side landmarks & mirrors unpaired off-midline landmarks (< 1e-6 mm bilateral symmetry),
//   2. Deduplicates coincident landmarks (`mag2 < 1e-4`) and pins `pack.neckBottomLoop` with zero displacement
//      (hard neck pin overrides coincident landmarks) so Stage 4 Face/Body neck welding never drifts,
//   3. Re-enforces C1 post-deformation eyeball/cornea clearance (scales default 0.95 mm up to max(0.95, 0.95*scH) on tall heads).
inline bool applySymmetricRbfResidual(
    HeadPack& pack,
    const HeadParams& p,
    const vector<RbfLandmarkPair>& landmarks,
    double regLambda = 1e-2,
    double minEyeClearMm = 0.95,
    bool updateAuxParts = true
) {
    auto isFiniteV = [](V v) {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    };
    if (!std::isfinite(regLambda) || !std::isfinite(minEyeClearMm)) return false;
    for (const auto& lm : landmarks) {
        if (!isFiniteV(lm.src) || !isFiniteV(lm.dst)) return false;
    }
    if (landmarks.empty() || pack.face.num() == 0) return true;

    // Unified midline snap (0.05 mm) & mirror-pair / deduplication radius^2 (1e-4 mm^2 = (0.01 mm)^2)
    constexpr double kMidTol = 0.05;
    constexpr double kPairD2 = 1e-4;

    // 1. Canonicalize, deduplicate, and apply neck-ring pins strictly in x >= 0 half-space BEFORE
    //    expanding exact +-X pairs (guarantees < 1e-12 mm midline symmetry for any input/neck loop).
    vector<V> halfSrc, halfDisp;
    vector<int> halfCnt;
    vector<bool> halfPinned;
    halfSrc.reserve(landmarks.size() + 16);
    halfDisp.reserve(landmarks.size() + 16);
    halfCnt.reserve(landmarks.size() + 16);
    halfPinned.reserve(landmarks.size() + 16);

    auto addHalf = [&](V s, V d, bool isNeckPin) {
        if (std::abs(s.x) < kMidTol) {
            s.x = 0.0;
            d.x = 0.0;
        } else if (s.x < 0.0) {
            s.x = -s.x;
            d.x = -d.x;
        }
        for (size_t k = 0; k < halfSrc.size(); ++k) {
            if (mag2(halfSrc[k] - s) < kPairD2) {
                if (isNeckPin) {
                    halfDisp[k] = V{};
                    halfPinned[k] = true;
                } else if (!halfPinned[k]) {
                    bool eitherMid = (halfSrc[k].x == 0.0 || s.x == 0.0);
                    double w = double(halfCnt[k]);
                    halfSrc[k] = (halfSrc[k] * w + s) / (w + 1.0);
                    halfDisp[k] = (halfDisp[k] * w + d) / (w + 1.0);
                    if (eitherMid) {
                        halfSrc[k].x = 0.0;
                        halfDisp[k].x = 0.0;
                    }
                    halfCnt[k] += 1;
                }
                return;
            }
        }
        halfSrc.push_back(s);
        halfDisp.push_back(isNeckPin ? V{} : d);
        halfCnt.push_back(1);
        halfPinned.push_back(isNeckPin);
    };

    vector<bool> consumed(landmarks.size(), false);
    for (size_t i = 0; i < landmarks.size(); ++i) {
        if (consumed[i]) continue;
        const auto& a = landmarks[i];
        consumed[i] = true;
        if (std::abs(a.src.x) < kMidTol) {
            V sMid{0.0, a.src.y, a.src.z};
            V dMid{0.0, a.dst.y - a.src.y, a.dst.z - a.src.z};
            addHalf(sMid, dMid, false);
            continue;
        }
        int bestJ = -1;
        double bestD2 = kPairD2;
        V mirA{-a.src.x, a.src.y, a.src.z};
        for (size_t j = i + 1; j < landmarks.size(); ++j) {
            if (consumed[j] || std::abs(landmarks[j].src.x) < kMidTol) continue;
            if (a.src.x * landmarks[j].src.x >= 0.0) continue;
            double d2 = mag2(landmarks[j].src - mirA);
            if (d2 < bestD2) {
                bestD2 = d2;
                bestJ = int(j);
            }
        }
        double sgnA = (a.src.x >= 0.0) ? 1.0 : -1.0;
        V da = a.dst - a.src;
        V sCan, dCan;
        if (bestJ >= 0) {
            const auto& b = landmarks[size_t(bestJ)];
            consumed[size_t(bestJ)] = true;
            double sgnB = (b.src.x >= 0.0) ? 1.0 : -1.0;
            V db = b.dst - b.src;
            sCan = {0.5 * (std::abs(a.src.x) + std::abs(b.src.x)), 0.5 * (a.src.y + b.src.y), 0.5 * (a.src.z + b.src.z)};
            dCan = {0.5 * (sgnA * da.x + sgnB * db.x), 0.5 * (da.y + db.y), 0.5 * (da.z + db.z)};
        } else {
            sCan = {std::abs(a.src.x), a.src.y, a.src.z};
            dCan = {sgnA * da.x, da.y, da.z};
        }
        addHalf(sCan, dCan, false);
    }

    // Pin evenly sampled neck-ring anchors at zero displacement (hard neck pin overrides coincident landmarks)
    if (!pack.neckBottomLoop.empty()) {
        int step = (std::max)(1, int(pack.neckBottomLoop.size()) / 8);
        for (size_t i = 0; i < pack.neckBottomLoop.size(); i += size_t(step)) {
            int vi = pack.neckBottomLoop[i];
            if (vi >= 0 && vi < pack.face.num()) {
                V anchor = pack.face.p[vi];
                if (!isFiniteV(anchor)) return false;
                V anchorCan{std::abs(anchor.x) < kMidTol ? 0.0 : std::abs(anchor.x), anchor.y, anchor.z};
                addHalf(anchorCan, V{}, true);
            }
        }
    }

    vector<V> srcPts, dispPts;
    srcPts.reserve(halfSrc.size() * 2);
    dispPts.reserve(halfSrc.size() * 2);
    for (size_t k = 0; k < halfSrc.size(); ++k) {
        srcPts.push_back(halfSrc[k]);
        dispPts.push_back(halfDisp[k]);
        if (halfSrc[k].x > 0.0) {
            srcPts.push_back({-halfSrc[k].x, halfSrc[k].y, halfSrc[k].z});
            dispPts.push_back({-halfDisp[k].x, halfDisp[k].y, halfDisp[k].z});
        }
    }

    int L = int(srcPts.size());
    if (L < 4) return false;
    int N = L + 4;
    double lam = (std::max)(0.0, regLambda);

    // 2. Center & normalize coordinates (mean.x == 0 by exact +-X symmetry!) so all blocks of the
    //    augmented (L+4)x(L+4) saddle-point matrix are O(1) even when world-Y ~ 1500 mm:
    //    [ (Phi - lam*I)/s,  P_norm ] [ s*W ] = [ dQ ]
    //    [ P_norm^T,         0      ] [ C   ]   [  0 ]
    V mean{0.0, 0.0, 0.0};
    for (int i = 0; i < L; ++i) {
        mean.y += srcPts[size_t(i)].y;
        mean.z += srcPts[size_t(i)].z;
    }
    mean.y /= double(L);
    mean.z /= double(L);
    double rMax = 0.0;
    for (int i = 0; i < L; ++i) {
        rMax = (std::max)(rMax, std::sqrt(mag2(srcPts[size_t(i)] - mean)));
    }
    const double polyScale = (std::max)(1.0, rMax);
    const double invPolyScale = 1.0 / polyScale;

    vector<double> A(size_t(N) * size_t(N), 0.0);
    vector<double> B(size_t(N) * 3, 0.0);
    auto atA = [&](int r, int c) -> double& { return A[size_t(r) * size_t(N) + size_t(c)]; };
    auto atB = [&](int r, int c) -> double& { return B[size_t(r) * 3 + size_t(c)]; };

    for (int i = 0; i < L; ++i) {
        for (int j = 0; j < L; ++j) {
            double r = std::sqrt(mag2(srcPts[size_t(i)] - srcPts[size_t(j)]));
            atA(i, j) = ((i == j) ? (r - lam) : r) * invPolyScale; // Correct NEGATIVE regularization sign for 3D phi(r) = +r!
        }
        const double uxi = srcPts[size_t(i)].x * invPolyScale;
        const double uyi = (srcPts[size_t(i)].y - mean.y) * invPolyScale;
        const double uzi = (srcPts[size_t(i)].z - mean.z) * invPolyScale;
        atA(i, L + 0) = 1.0; atA(L + 0, i) = 1.0;
        atA(i, L + 1) = uxi; atA(L + 1, i) = uxi;
        atA(i, L + 2) = uyi; atA(L + 2, i) = uyi;
        atA(i, L + 3) = uzi; atA(L + 3, i) = uzi;
        atB(i, 0) = dispPts[size_t(i)].x;
        atB(i, 1) = dispPts[size_t(i)].y;
        atB(i, 2) = dispPts[size_t(i)].z;
    }

    // 3. FP64 Gaussian elimination with partial pivoting (zero external deps)
    for (int col = 0; col < N; ++col) {
        int piv = col;
        double maxVal = std::abs(atA(col, col));
        for (int r = col + 1; r < N; ++r) {
            double v = std::abs(atA(r, col));
            if (!std::isfinite(v)) return false;
            if (v > maxVal) { maxVal = v; piv = r; }
        }
        if (!std::isfinite(maxVal) || maxVal < 1e-12) return false;
        if (piv != col) {
            for (int c = col; c < N; ++c) std::swap(atA(col, c), atA(piv, c));
            for (int c = 0; c < 3; ++c) std::swap(atB(col, c), atB(piv, c));
        }
        double invP = 1.0 / atA(col, col);
        for (int r = col + 1; r < N; ++r) {
            double f = atA(r, col) * invP;
            if (std::abs(f) < 1e-15) continue;
            for (int c = col; c < N; ++c) atA(r, c) -= f * atA(col, c);
            for (int c = 0; c < 3; ++c) atB(r, c) -= f * atB(col, c);
        }
    }
    vector<double> X(size_t(N) * 3, 0.0);
    auto atX = [&](int r, int c) -> double& { return X[size_t(r) * 3 + size_t(c)]; };
    for (int r = N - 1; r >= 0; --r) {
        if (!std::isfinite(atA(r, r)) || std::abs(atA(r, r)) < 1e-12) return false;
        double invD = 1.0 / atA(r, r);
        for (int c = 0; c < 3; ++c) {
            double s = atB(r, c);
            for (int k = r + 1; k < N; ++k) s -= atA(r, k) * atX(k, c);
            atX(r, c) = s * invD;
        }
    }
    for (double xv : X) {
        if (!std::isfinite(xv)) return false;
    }

    // 4. Pack symmetrized SoA midline & mirrored-pair centers/weights (bit-exact +-X symmetry + ~40% fewer flops!)
    vector<double> midSy, midSz, midWy, midWz;
    vector<double> pairSx, pairSy, pairSz, pairWx, pairWy, pairWz;
    midSy.reserve(halfSrc.size());  midSz.reserve(halfSrc.size());
    midWy.reserve(halfSrc.size());  midWz.reserve(halfSrc.size());
    pairSx.reserve(halfSrc.size()); pairSy.reserve(halfSrc.size()); pairSz.reserve(halfSrc.size());
    pairWx.reserve(halfSrc.size()); pairWy.reserve(halfSrc.size()); pairWz.reserve(halfSrc.size());
    int jIdx = 0;
    for (size_t k = 0; k < halfSrc.size(); ++k) {
        if (halfSrc[k].x > 0.0) {
            const double wAx = atX(jIdx, 0) * invPolyScale,     wBx = atX(jIdx + 1, 0) * invPolyScale;
            const double wAy = atX(jIdx, 1) * invPolyScale,     wBy = atX(jIdx + 1, 1) * invPolyScale;
            const double wAz = atX(jIdx, 2) * invPolyScale,     wBz = atX(jIdx + 1, 2) * invPolyScale;
            pairSx.push_back(halfSrc[k].x);
            pairSy.push_back(halfSrc[k].y);
            pairSz.push_back(halfSrc[k].z);
            pairWx.push_back(0.5 * (wAx - wBx));
            pairWy.push_back(0.5 * (wAy + wBy));
            pairWz.push_back(0.5 * (wAz + wBz));
            jIdx += 2;
        } else {
            midSy.push_back(halfSrc[k].y);
            midSz.push_back(halfSrc[k].z);
            midWy.push_back(atX(jIdx, 1) * invPolyScale);
            midWz.push_back(atX(jIdx, 2) * invPolyScale);
            jIdx += 1;
        }
    }
    const double c1x = atX(L + 1, 0);
    const double c0y = atX(L + 0, 1), c2y = atX(L + 2, 1), c3y = atX(L + 3, 1);
    const double c0z = atX(L + 0, 2), c2z = atX(L + 2, 2), c3z = atX(L + 3, 2);
    const size_t nMid = midSy.size();
    const size_t nPair = pairSx.size();
    const double* pMidSy = midSy.data();
    const double* pMidSz = midSz.data();
    const double* pMidWy = midWy.data();
    const double* pMidWz = midWz.data();
    const double* pPairSx = pairSx.data();
    const double* pPairSy = pairSy.data();
    const double* pPairSz = pairSz.data();
    const double* pPairWx = pairWx.data();
    const double* pPairWy = pairWy.data();
    const double* pPairWz = pairWz.data();

    auto evalRbfDisp = [&](V pt) -> V {
        const double px = pt.x, py = pt.y, pz = pt.z;
        const double ux = px * invPolyScale;
        const double uy = (py - mean.y) * invPolyScale;
        const double uz = (pz - mean.z) * invPolyScale;
        double dxAcc = c1x * ux;
        double dyAcc = c0y + c2y * uy + c3y * uz;
        double dzAcc = c0z + c2z * uy + c3z * uz;
        for (size_t j = 0; j < nMid; ++j) {
            const double ey = py - pMidSy[j];
            const double ez = pz - pMidSz[j];
            const double r = std::sqrt(px * px + ey * ey + ez * ez);
            dyAcc += r * pMidWy[j];
            dzAcc += r * pMidWz[j];
        }
        for (size_t j = 0; j < nPair; ++j) {
            const double sxj = pPairSx[j];
            const double ey = py - pPairSy[j];
            const double ez = pz - pPairSz[j];
            const double yz2 = ey * ey + ez * ez;
            const double exA = px - sxj;
            const double exB = px + sxj;
            const double rA = std::sqrt(exA * exA + yz2);
            const double rB = std::sqrt(exB * exB + yz2);
            dxAcc += (rA - rB) * pPairWx[j];
            dyAcc += (rA + rB) * pPairWy[j];
            dzAcc += (rA + rB) * pPairWz[j];
        }
        if (px == 0.0) dxAcc = 0.0;
        return {dxAcc, dyAcc, dzAcc};
    };

    double scH = detail::scaleH(p);
    double neckY = detail::resolveNeckBottomY(p);
    bool submentalNeck = (neckY >= p.chinY - 2.0 * scH);
    double neckSpan = (std::max)(8.0, p.chinY - neckY);
    double fadeLo = neckY + 0.04 * neckSpan;
    double fadeHi = neckY + (std::min)(18.0 * scH, 0.45 * neckSpan);
    vector<V> neckLoopPts;
    neckLoopPts.reserve(pack.neckBottomLoop.size());
    double neckMaxAbsX = 0.0;
    V neckLo{1e30, 1e30, 1e30}, neckHi{-1e30, -1e30, -1e30};
    for (int vi : pack.neckBottomLoop) {
        if (vi >= 0 && vi < pack.face.num()) {
            const V& np = pack.face.p[size_t(vi)];
            neckLoopPts.push_back(np);
            neckMaxAbsX = (std::max)(neckMaxAbsX, std::abs(np.x));
            neckLo.y = (std::min)(neckLo.y, np.y); neckLo.z = (std::min)(neckLo.z, np.z);
            neckHi.y = (std::max)(neckHi.y, np.y); neckHi.z = (std::max)(neckHi.z, np.z);
        }
    }
    const double neckFadeRad = 16.0 * scH;
    const double neckCapRx = (std::max)(4.0, p.neckRadiusX + 1.5);
    const double neckCapRz = (std::max)(4.0, p.neckRadiusZ + 1.5);
    auto evalNeckFadePt = [&](V pt) -> double {
        if (!submentalNeck || neckLoopPts.empty()) {
            return smooth(fadeLo, fadeHi, pt.y);
        }
        // Pin closed bottom neck cap interior when !openNeckBottom so gridCap center never warps away from perimeter
        if (!p.openNeckBottom && pt.y <= neckY + 0.5 * scH) {
            double ell2 = sq(pt.x / neckCapRx) + sq((pt.z - p.neckCenterZ) / neckCapRz);
            if (ell2 <= 1.05) return 0.0;
        }
        // O(1) strictly +-X symmetric AABB reject for vertices further than neckFadeRad from the neck loop
        const double absX = std::abs(pt.x);
        if (absX > neckMaxAbsX + neckFadeRad ||
            pt.y < neckLo.y - neckFadeRad || pt.y > neckHi.y + neckFadeRad ||
            pt.z < neckLo.z - neckFadeRad || pt.z > neckHi.z + neckFadeRad) {
            return 1.0;
        }
        // Under high submental neck cuts (neckBottomY >= chinY), fade purely by symmetrized 3D distance to neckBottomLoop
        // so chin/jawline vertices sitting below neckBottomY are never frozen and +-X symmetry stays bit-exact!
        double minD2 = 1e30;
        for (const V& np : neckLoopPts) {
            const double dx = absX - std::abs(np.x);
            const double dy = pt.y - np.y;
            const double dz = pt.z - np.z;
            minD2 = (std::min)(minD2, dx * dx + dy * dy + dz * dz);
        }
        return smooth(1.5 * scH, neckFadeRad, std::sqrt((std::max)(0.0, minD2)));
    };

    vector<bool> isNeckPin(size_t(pack.face.num()), false);
    for (int vi : pack.neckBottomLoop) {
        if (vi >= 0 && vi < pack.face.num()) isNeckPin[size_t(vi)] = true;
    }
    for (int vi = 0; vi < pack.face.num(); ++vi) {
        if (isNeckPin[size_t(vi)]) continue;
        V pt = pack.face.p[size_t(vi)];
        double neckFade = evalNeckFadePt(pt);
        if (neckFade <= 1e-5) continue;
        pack.face.p[size_t(vi)] = pt + evalRbfDisp(pt) * neckFade;
    }

    // Update HeadPack anatomical landmarks & auxiliary parts consistently BEFORE eyeball clearance clamp!
    auto shiftMidLandmark = [&](V& pt) {
        V d = evalRbfDisp(pt) * evalNeckFadePt(pt);
        d.x = 0.0;
        pt += d;
    };
    shiftMidLandmark(pack.noseTip);
    shiftMidLandmark(pack.chinApex);
    shiftMidLandmark(pack.crownCenter);

    if (updateAuxParts) {
        V dEyeL = evalRbfDisp(pack.leftEyeCenter) * evalNeckFadePt(pack.leftEyeCenter);
        V dEyeR = evalRbfDisp(pack.rightEyeCenter) * evalNeckFadePt(pack.rightEyeCenter);
        V dEyeSym{0.5 * (dEyeL.x - dEyeR.x), 0.5 * (dEyeL.y + dEyeR.y), 0.5 * (dEyeL.z + dEyeR.z)};
        dEyeL = dEyeSym;
        dEyeR = {-dEyeSym.x, dEyeSym.y, dEyeSym.z};

        pack.leftEyeCenter  += dEyeL;
        pack.rightEyeCenter += dEyeR;
        for (V& ev : pack.eyeL.p) ev += dEyeL;
        for (V& ev : pack.eyeR.p) ev += dEyeR;

        // Deform mouthInner per-vertex (1-call exact +-X symmetric RBF & neckFade!)
        auto warpAuxSym = [&](Mesh& aux) {
            for (V& mv : aux.p) {
                mv += evalRbfDisp(mv) * evalNeckFadePt(mv);
            }
        };
        if (!pack.mouthInner.p.empty()) warpAuxSym(pack.mouthInner);
    }

    // 5. Re-enforce symmetric C1 eyeball/cornea clearance clamp on Face FIRST using effective lens cap angle!
    const double baseClear = detail::resolveBaseEyeClear(p);
    const double sagPad = p.useLensEyeball ? (std::max)(0.0, (p.eyeballRadius - 22.0) * 0.012) : 0.0;
    const double defaultEyeClear = (std::min)(baseClear + sagPad, (std::max)(0.25, p.eyeballRadius * 0.1));
    const double effMinEyeClear = (std::abs(minEyeClearMm - 0.95) <= 1e-9)
        ? defaultEyeClear
        : minEyeClearMm;
    detail::clampSymmetricEyeClearance(
        pack.face, pack.leftEyeCenter, pack.rightEyeCenter, p.eyeballRadius, effMinEyeClear,
        p.useLensEyeball, detail::effectiveLensCapHalfAngleDeg(p), p.eyeCantDeg, p.irisAngleDeg, p.outerCanthusWrapDeg, p.irisOffsetXMm, p.gazeCantFactor,
        detail::scaleW(p)
    );

    // 6. Warp & re-clear browsLashes AFTER clampSymmetricEyeClearance so Face clearance push never buries lashes!
    //    Runs radial eyeball push BEFORE normal-aware, thickness-preserving skin clearance (plus a soft final
    //    eyeball guard) so eyeball clearance never pushes vertices into skin and ribbons never flatten onto surfZ!
    if (updateAuxParts && !pack.browsLashes.p.empty()) {
        for (V& mv : pack.browsLashes.p) {
            mv += evalRbfDisp(mv) * evalNeckFadePt(mv);
        }
        const int blNv = pack.browsLashes.num();
        vector<uint64_t> blEdgePairs;
        blEdgePairs.reserve(pack.browsLashes.faces.size() * 8);
        for (const auto& f : pack.browsLashes.faces) {
            for (int k = 0; k < 4; ++k) {
                int a = f[k], b = f[(k + 1) & 3];
                if (a >= 0 && a < blNv && b >= 0 && b < blNv && a != b) {
                    blEdgePairs.push_back((uint64_t(uint32_t(a)) << 32) | uint64_t(uint32_t(b)));
                    blEdgePairs.push_back((uint64_t(uint32_t(b)) << 32) | uint64_t(uint32_t(a)));
                }
            }
        }
        std::sort(blEdgePairs.begin(), blEdgePairs.end());
        blEdgePairs.erase(std::unique(blEdgePairs.begin(), blEdgePairs.end()), blEdgePairs.end());
        vector<int> blOff(size_t(blNv + 1), 0);
        vector<int> blNbr(blEdgePairs.size());
        for (size_t ei = 0; ei < blEdgePairs.size(); ++ei) {
            int a = int(blEdgePairs[ei] >> 32);
            int b = int(blEdgePairs[ei] & 0xFFFFFFFFu);
            blOff[size_t(a + 1)]++;
            blNbr[ei] = b;
        }
        for (int vi = 1; vi <= blNv; ++vi) blOff[size_t(vi)] += blOff[size_t(vi - 1)];

        // Partition browsLashes into connected components so small disconnected feathers/ticks
        // translate coherently with their root or adjacent pushed wing without misclassifying
        // short lowerEyeliner ribbons as rigid small components!
        vector<int> compId(size_t(blNv), -1);
        vector<vector<int>> comps;
        for (int vi = 0; vi < blNv; ++vi) {
            if (compId[size_t(vi)] >= 0) continue;
            int cid = int(comps.size());
            comps.emplace_back();
            vector<int> q{vi};
            compId[size_t(vi)] = cid;
            for (size_t qi = 0; qi < q.size(); ++qi) {
                int cur = q[qi];
                comps.back().push_back(cur);
                for (int ei = blOff[size_t(cur)]; ei < blOff[size_t(cur + 1)]; ++ei) {
                    int nb = blNbr[size_t(ei)];
                    if (compId[size_t(nb)] < 0) {
                        compId[size_t(nb)] = cid;
                        q.push_back(nb);
                    }
                }
            }
        }
        const double smallCompMaxDiag = (std::min)(9.0 * scH, 0.45 * p.eyeHalfW);
        vector<bool> isSmallComp(comps.size(), false);
        vector<int> bfsDist(size_t(blNv), -1);
        auto compHopDiameter = [&](const vector<int>& comp) -> int {
            if (comp.size() <= 1) return 0;
            auto runBfs = [&](int startV) -> std::pair<int, int> {
                for (int v : comp) bfsDist[size_t(v)] = -1;
                vector<int> q{startV};
                bfsDist[size_t(startV)] = 0;
                int farV = startV, maxD = 0;
                for (size_t qi = 0; qi < q.size(); ++qi) {
                    int u = q[qi];
                    int du = bfsDist[size_t(u)];
                    if (du > maxD) { maxD = du; farV = u; }
                    for (int ei = blOff[size_t(u)]; ei < blOff[size_t(u + 1)]; ++ei) {
                        int nb = blNbr[size_t(ei)];
                        if (bfsDist[size_t(nb)] < 0) {
                            bfsDist[size_t(nb)] = du + 1;
                            q.push_back(nb);
                        }
                    }
                }
                return {farV, maxD};
            };
            auto [endA, d1] = runBfs(comp[0]);
            (void)d1;
            auto [endB, diam] = runBfs(endA);
            (void)endB;
            return diam;
        };
        for (size_t cid = 0; cid < comps.size(); ++cid) {
            V bMin{1e30, 1e30, 1e30}, bMax{-1e30, -1e30, -1e30};
            for (int vi : comps[cid]) {
                const V& pt = pack.browsLashes.p[size_t(vi)];
                bMin.x = (std::min)(bMin.x, pt.x); bMin.y = (std::min)(bMin.y, pt.y); bMin.z = (std::min)(bMin.z, pt.z);
                bMax.x = (std::max)(bMax.x, pt.x); bMax.y = (std::max)(bMax.y, pt.y); bMax.z = (std::max)(bMax.z, pt.z);
            }
            double diag = std::sqrt(mag2(bMax - bMin));
            if (diag <= smallCompMaxDiag) {
                // Guard against ultra-short lowerEyeliner ribbons (e.g. lowerEyelinerSpanFrac = 0.15..0.25):
                // liners sit below the eye center and carry many longitudinal rings (hop diameter >= 14),
                // whereas true outerLashFeathers / lowerLashTicks are short low-ring tufts.
                const double eyeY = 0.5 * (pack.leftEyeCenter.y + pack.rightEyeCenter.y);
                const bool belowEye = (0.5 * (bMin.y + bMax.y) < eyeY);
                const int hopDiam = belowEye ? compHopDiameter(comps[cid]) : 0;
                isSmallComp[cid] = !(belowEye && hopDiam >= 14);
            }
        }

        // Geodesic thickness-preserving outward clearance propagation (scaled by scH!):
        //   1. Smooth geodesic decay smooth(11.0*scH, 5.0*scH, dGeo) cleanly covers 5-10 mm BoldMoeCrescent
        //      wing blades regardless of mesh subdivision density or head scale.
        //   2. Forward-normal thickness floor (up to 8 directed hops along outward normal edges <= 6.0*scH mm)
        //      guarantees front ribbon faces always shift >= back faces (zero flattening/inversion even on subdivided ribbons!).
        //   3. Small disconnected feather/tick components shift coherently if hit OR within 4.0*scH mm
        //      of a pushed wing vertex so outerLashFeathers never detach!
        const double geoMaxDist = 11.0 * scH;
        const double geoFadeStart = 5.0 * scH;
        const double maxHopEdge = 6.0 * scH;
        const double smallNbrRad = 4.0 * scH;
        const double smallNbrRad2 = smallNbrRad * smallNbrRad;
        const double smallNbrFade = 1.5 * scH;
        auto applyThicknessPreservingPush = [&](const vector<double>& rawDef, const vector<V>& rawDir) {
            vector<double> curMag = rawDef;
            vector<V> curDir = rawDir;
            bool anyPush = false;
            for (double d : rawDef) {
                if (d > 1e-6) { anyPush = true; break; }
            }
            if (!anyPush) return;

            // (1) Multi-source geodesic propagation up to 11.0*scH mm with smooth(11.0*scH, 5.0*scH, d)
            //     Breaks flat-plateau (nd <= 5.0*scH) magnitude ties by shortest geodesic distance and
            //     averages exact (mag, dist) ties for permutation-invariant exact +-X symmetry!
            struct PropNode {
                double effM;
                int    vi;
                double srcM;
                double dist;
                V      dir;
                bool operator<(const PropNode& o) const {
                    const long long qA = std::llround(effM * 1e10);
                    const long long qB = std::llround(o.effM * 1e10);
                    if (qA != qB) return qA < qB;
                    return dist > o.dist;
                }
            };
            vector<V> curDirSum = curDir;
            vector<double> curDist(static_cast<size_t>(blNv), 1e30);
            std::priority_queue<PropNode> pq;
            for (int vi = 0; vi < blNv; ++vi) {
                if (rawDef[size_t(vi)] > 1e-6 && mag2(rawDir[size_t(vi)]) > 1e-12) {
                    curDist[size_t(vi)] = 0.0;
                    pq.push({rawDef[size_t(vi)], vi, rawDef[size_t(vi)], 0.0, rawDir[size_t(vi)]});
                }
            }
            while (!pq.empty()) {
                PropNode cur = pq.top();
                pq.pop();
                if (cur.effM < curMag[size_t(cur.vi)] - 1e-9) continue;
                if (std::abs(cur.effM - curMag[size_t(cur.vi)]) <= 1e-9 && cur.dist > curDist[size_t(cur.vi)] + 1e-9) continue;
                const V& pCur = pack.browsLashes.p[size_t(cur.vi)];
                for (int ei = blOff[size_t(cur.vi)]; ei < blOff[size_t(cur.vi + 1)]; ++ei) {
                    int nb = blNbr[size_t(ei)];
                    double eLen = std::sqrt(mag2(pack.browsLashes.p[size_t(nb)] - pCur));
                    double nd = cur.dist + eLen;
                    if (nd >= geoMaxDist) continue;
                    double propM = cur.srcM * smooth(geoMaxDist, geoFadeStart, nd);
                    if (propM > curMag[size_t(nb)] + 1e-9 ||
                        (propM > 1e-6 && std::abs(propM - curMag[size_t(nb)]) <= 1e-9 && nd < curDist[size_t(nb)] - 1e-9)) {
                        curMag[size_t(nb)] = propM;
                        curDist[size_t(nb)] = nd;
                        curDirSum[size_t(nb)] = cur.dir;
                        curDir[size_t(nb)] = cur.dir;
                        pq.push({propM, nb, cur.srcM, nd, cur.dir});
                    } else if (propM > 1e-6 && std::abs(propM - curMag[size_t(nb)]) <= 1e-9 && std::abs(nd - curDist[size_t(nb)]) <= 1e-9) {
                        curDirSum[size_t(nb)] += cur.dir;
                        V avgD = unit(curDirSum[size_t(nb)]);
                        if (mag2(avgD) > 1e-12) curDir[size_t(nb)] = avgD;
                    }
                }
            }

            // (2) Forward-normal thickness-preservation pass (up to 8 hops along outward-facing cross-section edges):
            //     guarantees every front-face vertex shifts at least as far outward as the back-face vertex behind it!
            vector<double> nxtMag(static_cast<size_t>(blNv), 0.0);
            vector<V> nxtDir(static_cast<size_t>(blNv), V{});
            vector<V> nxtDirSum(static_cast<size_t>(blNv), V{});
            for (int hop = 0; hop < 8; ++hop) {
                nxtMag = curMag;
                nxtDir = curDir;
                nxtDirSum = curDir;
                bool changed = false;
                for (int vi = 0; vi < blNv; ++vi) {
                    double mU = curMag[size_t(vi)];
                    if (mU <= 1e-6 || mag2(curDir[size_t(vi)]) <= 1e-12) continue;
                    const V& pU = pack.browsLashes.p[size_t(vi)];
                    const V dU = unit(curDir[size_t(vi)]);
                    for (int ei = blOff[size_t(vi)]; ei < blOff[size_t(vi + 1)]; ++ei) {
                        int nb = blNbr[size_t(ei)];
                        V diff = pack.browsLashes.p[size_t(nb)] - pU;
                        double eLen = std::sqrt(mag2(diff));
                        if (eLen <= 1e-6 || eLen > maxHopEdge || dot(diff, dU) <= 0.15 * eLen) continue;
                        if (mU > nxtMag[size_t(nb)] + 1e-9) {
                            nxtMag[size_t(nb)] = mU;
                            nxtDirSum[size_t(nb)] = dU;
                            nxtDir[size_t(nb)] = dU;
                            changed = true;
                        } else if (std::abs(mU - nxtMag[size_t(nb)]) <= 1e-9) {
                            nxtDirSum[size_t(nb)] += dU;
                            V avgD = unit(nxtDirSum[size_t(nb)]);
                            if (mag2(avgD) > 1e-12) nxtDir[size_t(nb)] = avgD;
                        }
                    }
                }
                curMag.swap(nxtMag);
                curDir.swap(nxtDir);
                if (!changed) break;
            }

            // (3) Small-component coherent push (for outerLashFeathers / lowerLashTicks)
            vector<int> pushedVerts;
            pushedVerts.reserve(size_t(blNv));
            for (int vi = 0; vi < blNv; ++vi) {
                if (curMag[size_t(vi)] > 1e-6 && mag2(curDir[size_t(vi)]) > 1e-12) {
                    pushedVerts.push_back(vi);
                }
            }
            for (size_t cid = 0; cid < comps.size(); ++cid) {
                if (!isSmallComp[cid]) continue;
                double bestM = 0.0;
                V bestDSum{};
                for (int vi : comps[cid]) {
                    if (mag2(curDir[size_t(vi)]) <= 1e-12) continue;
                    if (curMag[size_t(vi)] > bestM + 1e-9) {
                        bestM = curMag[size_t(vi)];
                        bestDSum = curDir[size_t(vi)];
                    } else if (bestM > 1e-6 && std::abs(curMag[size_t(vi)] - bestM) <= 1e-9) {
                        bestDSum += curDir[size_t(vi)];
                    }
                }
                if (bestM <= 1e-6) {
                    // Disconnected feather not directly clipping skin: follow adjacent pushed wing within 4.0*scH mm
                    for (int vi : comps[cid]) {
                        const V& pt = pack.browsLashes.p[size_t(vi)];
                        for (int pv : pushedVerts) {
                            if (compId[size_t(pv)] == int(cid)) continue;
                            double d2 = mag2(pack.browsLashes.p[size_t(pv)] - pt);
                            if (d2 < smallNbrRad2) {
                                double followM = curMag[size_t(pv)] * smooth(smallNbrRad, smallNbrFade, std::sqrt(d2));
                                if (followM > bestM + 1e-9) {
                                    bestM = followM;
                                    bestDSum = curDir[size_t(pv)];
                                } else if (bestM > 1e-6 && std::abs(followM - bestM) <= 1e-9) {
                                    bestDSum += curDir[size_t(pv)];
                                }
                            }
                        }
                    }
                }
                V bestD = unit(bestDSum);
                if (bestM > 1e-6 && mag2(bestD) > 1e-12) {
                    for (int vi : comps[cid]) {
                        curMag[size_t(vi)] = bestM;
                        curDir[size_t(vi)] = bestD;
                    }
                }
            }

            for (int vi = 0; vi < blNv; ++vi) {
                double mAmt = curMag[size_t(vi)];
                if (mAmt > 1e-6 && mag2(curDir[size_t(vi)]) > 1e-12) {
                    pack.browsLashes.p[size_t(vi)] += curDir[size_t(vi)] * mAmt;
                }
            }
        };

        const double lashMinEyeR = p.eyeballRadius + (std::max)(0.85, effMinEyeClear + 0.35);
        auto runEyeballClearPass = [&]() {
            vector<double> eyeDef(size_t(blNv), 0.0);
            vector<V> eyeDir(size_t(blNv), V{0.0, 0.0, 1.0});
            for (int vi = 0; vi < blNv; ++vi) {
                const V& mv = pack.browsLashes.p[size_t(vi)];
                V eye = (mv.x >= 0.0) ? pack.leftEyeCenter : pack.rightEyeCenter;
                V rel = mv - eye;
                double dEye = std::sqrt((std::max)(1e-8, mag2(rel)));
                if (dEye < lashMinEyeR) {
                    eyeDef[size_t(vi)] = lashMinEyeR - dEye;
                    eyeDir[size_t(vi)] = rel * (1.0 / dEye);
                }
            }
            applyThicknessPreservingPush(eyeDef, eyeDir);
        };

        // 6a. Radial eyeball push FIRST (so it never pushes skin-cleared vertices back inside eyelid skin!)
        runEyeballClearPass();

        // 6b. Normal-aware, thickness-preserving skin clearance push along Face outward surface normal
        double blMinX =  std::numeric_limits<double>::infinity();
        double blMaxX = -std::numeric_limits<double>::infinity();
        double blMinY =  std::numeric_limits<double>::infinity();
        double blMaxY = -std::numeric_limits<double>::infinity();
        for (const V& mv : pack.browsLashes.p) {
            blMinX = (std::min)(blMinX, mv.x); blMaxX = (std::max)(blMaxX, mv.x);
            blMinY = (std::min)(blMinY, mv.y); blMaxY = (std::max)(blMaxY, mv.y);
        }
        const double blPad = 4.0 * scH;
        detail::FaceRayGrid postRay;
        postRay.build(pack.face, p.craniumCenterZ, blMinX - blPad, blMaxX + blPad, blMinY - blPad, blMaxY + blPad);
        const double apHalfW = (std::max)(1.0, p.eyeHalfW);
        const double apHalfH = (std::max)(1.0, (std::max)(p.eyeUpperH, p.eyeLowerH));
        vector<double> skinDef(size_t(blNv), 0.0);
        vector<V> skinDir(size_t(blNv), V{0.0, 0.0, 1.0});
        for (int vi = 0; vi < blNv; ++vi) {
            const V& mv = pack.browsLashes.p[size_t(vi)];
            double surfZ = 0.0;
            V surfN{0.0, 0.0, 1.0};
            // Front-facing CCW exterior skin triangles ONLY, symmetrized across +-X to avoid shared-edge/diagonal tie-break drift!
            bool hitPos = postRay.querySurface(mv.x, mv.y, surfZ, surfN);
            if (std::abs(mv.x) > 1e-9) {
                double mirZ = 0.0;
                V mirN{0.0, 0.0, 1.0};
                if (postRay.querySurface(-mv.x, mv.y, mirZ, mirN)) {
                    V mirNRefl{-mirN.x, mirN.y, mirN.z};
                    if (hitPos) {
                        surfZ = 0.5 * (surfZ + mirZ);
                        V avgN = unit(surfN + mirNRefl);
                        if (mag2(avgN) > 1e-12) surfN = avgN;
                    } else {
                        surfZ = mirZ;
                        surfN = mirNRefl;
                        hitPos = true;
                    }
                }
            }
            if (!hitPos) continue;
            V eye = (mv.x >= 0.0) ? pack.leftEyeCenter : pack.rightEyeCenter;
            double rAp = std::hypot((mv.x - eye.x) / apHalfW, (mv.y - eye.y) / apHalfH);
            if (rAp < 0.95 && surfZ < eye.z + p.eyeballRadius * 0.30) continue; // ignore deep socket vault
            V outN = unit(V{surfN.x, surfN.y, (std::max)(0.28, surfN.z)});
            if (mag2(outN) < 1e-12) outN = V{0.0, 0.0, 1.0};
            // Perpendicular signed depth from local skin tangent plane at (mv.x, mv.y, surfZ)
            double signedDepth = (mv.z - surfZ) * outN.z;
            const double minSkinClear = 0.45 * scH;
            if (signedDepth < minSkinClear) {
                skinDef[size_t(vi)] = (std::min)(6.0 * scH, minSkinClear - signedDepth);
                skinDir[size_t(vi)] = outN;
            }
        }
        applyThicknessPreservingPush(skinDef, skinDir);

        // 6c. Soft final eyeball guard in case a lateral orbital rim normal drifted closer to eyeball
        runEyeballClearPass();
    }
    return true;
}

// Reusable Crown-Whorl Hair Lock Builder:
// Guarantees every hair lock smoothly tapers at BOTH ends and seats its root inside the crown
// whorl of Hair_Base (preventing flat-truncated top roof spikes & floating side root stubs!).
struct WhorlLockSpec {
    double startAzDeg = 0.0;   // Azimuth at crown (0 = +Z front, 90 = +X left, 180 = -Z back)
    double midAzDeg   = 0.0;
    double endAzDeg   = 0.0;
    double tipY       = 1440.0;// Tip world Y (mm)
    double widthDeg   = 14.0;  // Angular half-width at mid-strand
    double shellOffset= 8.0;   // Radial clearance outside scalp canopy (mm)
    double flareMm    = 0.0;   // Optional outward tip flare (mm)
    double swayDeg    = 0.0;   // Subtle S-wave angular sway
    double thickMm    = 3.8;   // Strand cross-section thickness (mm)
};

// Extensible overload: supply custom point evaluator fn(t, u, azDeg, wDeg, thickMm, taper)
// while automatically preserving monotonic root-to-tip UV.v in [0..1], seam-free continuous UV.u,
// and manifold closed outward caps!
template<class Fn>
inline void addCrownWhorlLock(Mesh& m, const HeadParams& /*hp*/, const WhorlLockSpec& s, int rows, int sides, Fn evalPoint) {
    if (rows < 1 || sides < 4 || (sides % 2) != 0) return;
    Mesh lock{m.name};
    Grid g;
    for (int r = 0; r <= rows; ++r) {
        double t = double(r) / rows;
        double rootEnv = 0.12 + 0.88 * smootherstep(0.0, 0.20, t);
        double tipEnv  = std::pow((std::max)(0.0, 1.0 - smootherstep(0.52, 1.0, t)), 0.62);
        double wDeg = (std::max)(0.5, s.widthDeg * rootEnv * tipEnv);
        double th = (std::max)(0.35, s.thickMm * rootEnv * (0.18 + 0.82 * tipEnv));
        double azDeg = mix(s.startAzDeg, s.endAzDeg, t)
                     + std::sin(pi * t) * (s.midAzDeg - 0.5 * (s.startAzDeg + s.endAzDeg))
                     + s.swayDeg * std::sin(tau * t);
        Loop row;
        for (int j = 0; j < sides; ++j) {
            double u = tau * j / sides;
            V pt = evalPoint(t, u, azDeg, wDeg, th, tipEnv);
            // Continuous periodic UV.u in [0..1] avoids wrap-around seam jump between j=sides-1 and j=0
            double uvU = 0.5 - 0.5 * std::cos(u);
            row.push_back(lock.add(pt, {uvU, t, 0.0}));
        }
        extend(lock, g, row);
    }
    lock.cap(g.front());
    lock.cap(g.back());
    lock.orient(true);
    m.append(lock);
}

inline void addCrownWhorlLock(Mesh& m, const HeadParams& hp, const WhorlLockSpec& s, int rows = 20, int sides = 8) {
    double scH = detail::scaleH(hp);
    double scZ = detail::scaleZ(hp);
    // Anchor whorl strictly inside Hair_Base canopy (never protruding above bare skull crown!)
    V whorl{0.0, hp.chinY + hp.headHeight + 1.0 * scH, hp.craniumCenterZ - 4.0 * scZ};
    double rx = hp.headHalfW + s.shellOffset;
    double rzF = (hp.faceFrontZ - hp.craniumCenterZ) + s.shellOffset + 4.0 * scZ;
    double rzB = (hp.craniumCenterZ - hp.occiputBackZ) + s.shellOffset + 6.0 * scZ;
    double yTop = whorl.y;
    addCrownWhorlLock(m, hp, s, rows, sides, [&](double t, double u, double azDeg, double wDeg, double th, double) {
        double y = mix(yTop, s.tipY, std::pow(t, 1.08));
        double hNorm = sat((y - (hp.chinY + hp.headHeight * 0.56)) / (std::max)(1.0, hp.headHeight * 0.46));
        double domeR = std::sqrt((std::max)(0.04, 1.0 - sq((std::max)(0.0, hNorm))));
        if (y < hp.chinY + hp.headHeight * 0.56) {
            domeR = mix(1.0, 0.96, sat((hp.chinY + hp.headHeight * 0.56 - y) / (140.0 * scH)));
        }
        double seat = 1.0 - smootherstep(0.0, 0.20, t);
        double radScale = 1.0 - 0.94 * seat;
        double thRad = rad(azDeg + wDeg * std::cos(u));
        double st = std::sin(thRad), ct = std::cos(thRad);
        double rz = (ct >= 0.0 ? rzF : rzB);
        double radOut = (s.flareMm * smooth(0.45, 1.0, t)) + th * std::sin(u);
        return V{
            (rx * domeR + radOut) * st * radScale,
            y,
            mix(whorl.z, hp.craniumCenterZ + (rz * domeR + radOut) * ct, radScale)
        };
    });
}

// Reusable Soft Fabric Beret / Tilted Cap Builder:
// Builds a slim, softly curved fabric beret seated cleanly on the cranial tangent plane
// (thickness ~16-24 mm, tucked band rim -- never balloons into a giant 60 mm dome helmet!).
inline Mesh buildSoftBeret(
    const HeadParams& hp,
    V tiltNormal = {0.52, 0.82, -0.22}, // Tilted left-rear by default (+X = character left)
    double crownRadiusMm = 86.0,
    double thicknessMm   = 21.0,
    double seatOffsetMm  = std::numeric_limits<double>::quiet_NaN()
) {
    double scH = detail::scaleH(hp);
    double scZ = detail::scaleZ(hp);
    Mesh m{"Headwear_Beret"};
    V n = unit(tiltNormal);
    if (mag2(n) <= 1e-12) n = V{0.0, 1.0, 0.0};
    V t1 = unit(cross(n, std::abs(n.z) < 0.9 ? V{0, 0, 1} : V{1, 0, 0}));
    V t2 = unit(cross(n, t1));
    double zCrown = hp.craniumCenterZ - 4.0 * scZ;
    V skullCenter{0.0, hp.chinY + hp.headHeight * 0.62, zCrown};
    double resolvedOffset = seatOffsetMm;
    if (std::isnan(resolvedOffset)) {
        double rx = (std::max)(1.0, hp.headHalfW);
        double ry = (std::max)(1.0, hp.headHeight * 0.40);
        double rz = (std::max)(1.0, (n.z >= 0.0) ? (detail::midlineFrontZ(hp, 0.60) - zCrown) : (zCrown - hp.occiputBackZ));
        double invR = std::sqrt(sq(n.x / rx) + sq(n.y / ry) + sq(n.z / rz));
        double skullRadiusAlongN = (invR > 1e-9) ? (1.0 / invR) : ry;
        resolvedOffset = skullRadiusAlongN + 5.0 * scH;
    }
    V origin = skullCenter + n * resolvedOffset;

    struct CapRing { double radFrac, hFrac; };
    const std::array<CapRing, 7> prof{{
        {0.68, -0.18}, // Inner tucked band
        {0.76, -0.06}, // Rim tuck
        {0.92,  0.04}, // Soft lower edge
        {1.00,  0.22}, // Outer rounded pancake rim
        {0.97,  0.46}, // Upper brim curve
        {0.84,  0.70},
        {0.64,  0.86}
    }};

    Grid g;
    double drapeAmp = 2.2 * (thicknessMm / 21.0);
    for (int r = 0; r < int(prof.size()); ++r) {
        double rr = crownRadiusMm * prof[r].radFrac;
        double hh = thicknessMm * prof[r].hFrac;
        Loop row;
        for (int j = 0; j < 32; ++j) {
            double a = tau * j / 32.0;
            double drape = drapeAmp * std::sin(2.0 * a + 0.6) * smooth(0.55, 1.0, prof[r].radFrac);
            V pt = origin + (t1 * std::cos(a) + t2 * std::sin(a)) * rr + n * (hh + drape);
            double uvU = 0.5 - 0.5 * std::cos(a);
            row.push_back(m.add(pt, {uvU, double(r) / (prof.size() - 1), 0.0}));
        }
        extend(m, g, row);
    }
    // Negative domeHeight on g.front() bows upward along +n (reverseWinding flips Newell normal to -n)
    m.gridCap(g.front(), -thicknessMm * 0.55, 8);
    m.gridCap(g.back(), thicknessMm * 0.14, 8);
    m.orient(true);
    return m;
}

} // namespace avatar::head_template
#endif // AVATAR_HEAD_TEMPLATE_HPP
