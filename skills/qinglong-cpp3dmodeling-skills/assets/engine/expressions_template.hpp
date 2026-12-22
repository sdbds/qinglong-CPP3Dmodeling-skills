#pragma once
#ifndef AVATAR_EXPRESSIONS_TEMPLATE_HPP
#define AVATAR_EXPRESSIONS_TEMPLATE_HPP
// Reusable 26-Key (`EA_*`) Facial Morph Target & 32+4 VRM 1.0 Expression Builder (C++17).
//
// Generates all 26 canonical `EA_*` morph targets on `Face` (and optionally synchronized
// active non-zero `Brows_Lashes`, standalone `Brows`, and `MouthInner` targets — omitting
// `NORMAL` morph deltas per `vrm1-schema-contract.md` so stylized rest normals remain
// flicker-free), enforces exact quadratic w* chord-safe cornea/overlay spherical clearance
// across ALL w in [0, 1] on all eye and downward brow morphs, preserves exact X = 0 bilateral
// symmetry and zero neck-seam drift across 60..280 mm heads (including submental neck cuts),
// and outputs the full VRM 1.0 preset + custom expression table with mandatory `override*` rules.

#include "subdiv.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace avatar::expressions_template {

inline constexpr std::array<const char*, 26> kRequired26EaMorphs{{
    // Eyes (11)
    "EA_blink", "EA_blink_L", "EA_blink_R",
    "EA_blink_smile", "EA_blink_smile_L", "EA_blink_smile_R",
    "EA_happy_eye", "EA_angry_eye", "EA_sad_eye", "EA_relaxed_eye", "EA_surprised_eye",
    // Mouth (10)
    "EA_aa", "EA_ih", "EA_ou", "EA_ee", "EA_oh",
    "EA_happy_mouth", "EA_angry_mouth", "EA_sad_mouth", "EA_relaxed_mouth", "EA_surprised_mouth",
    // Brows (5)
    "EA_brow_happy", "EA_brow_angry", "EA_brow_sad", "EA_brow_relaxed", "EA_brow_surprised",
}};

struct MorphTarget {
    string    name;
    vector<V> deltaPosMm; // Per-vertex displacement in mm (same length as target Mesh::p)
};

struct VrmExpressionDef {
    string                           name;
    bool                             isPreset = true;
    vector<std::pair<string, float>> morphWeights; // (EA_* morph name, weight in [0..1])
    string                           overrideBlink  = "none";
    string                           overrideLookAt = "none";
    string                           overrideMouth  = "none";
};

struct ExpressionPack {
    vector<MorphTarget>      faceMorphs;        // All 26 required EA_* targets on Face
    vector<MorphTarget>      browsLashesMorphs; // Optional active non-zero eye/brow EA_* targets on Brows_Lashes (empty if not provided)
    vector<MorphTarget>      browsMorphs;       // Optional active non-zero EA_brow_* targets on standalone Brows (empty if not provided)
    vector<MorphTarget>      mouthInnerMorphs;  // Optional active non-zero mouth EA_* targets on MouthInner (empty if not provided)
    vector<VrmExpressionDef> expressions;       // 14 required presets + 18 required custom (+ optional 4 look*)
    V                        lookAtOffsetFromHeadM{0.0, 0.06, 0.0};
    double                   lookAtOutputScaleDeg = 10.0;
};

struct FaceExpressionParams {
    V         leftEyeCenterMm{31.5, 1522.8, 76.5};
    V         rightEyeCenterMm{-31.5, 1522.8, 76.5};
    V         noseTipMm{0.0, 1490.0, 116.0};
    V         chinApexMm{0.0, 1428.0, 88.0};
    double    headHeightMm        = 218.0;
    double    eyeHalfWMm          = 16.8;
    double    eyeUpperHMm         = 11.2;
    double    eyeLowerHMm         = 8.0;
    double    eyeballRadiusMm     = 21.5;
    double    maxCorneaRadiusMm   = -1.0;  // If > 0, overrides eyeballRadiusMm + corneaBulgeMm (respects max(maxCorneaRadiusMm, maxEyeOverlayRadiusMm))
    double    blinkClearMarginMm  = 0.55;  // Extra radial safety outside cornea/overlay radius (scaled by scH in fromHeadParams)
    double    mouthHalfWMm        = 11.2;
    double    mouthHeightFrac     = 0.148;
    double    mouthSmileMm        = 0.0;   // Resting 3D mouth-corner smile lift (mm, matches HeadParams::mouthSmileMm for curved lip-parting split!)
    double    effOralCornerLiftMm = std::numeric_limits<double>::quiet_NaN(); // Exact buildOral Ring-3 corner lift at u=1 (mm, incl. 0.72*scH base + clamps; NaN = auto fallback)
    double    browOffsetYMm       = 19.5;
    double    chinYMm             = 1428.0; // Exact HeadParams::chinY (NOT chinApexMm.y!)
    double    corneaBulgeMm       = 0.80;   // Default cornea dome bulge above eyeballRadiusMm (scaled by scH in fromHeadParams)
    double    eyeTiltDeg          = 3.5;    // Subtle almond outer-corner lift (deg)
    double    eyeCantDeg          = 14.0;   // Outward orbital cant around cheek (deg)
    double    outerCanthusWrapDeg = 0.0;    // Extra asymmetric sphere wrap on outer eye half (deg)
    double    neckBottomYMm       = std::numeric_limits<double>::quiet_NaN(); // Exact neckBottomLoop Y (NaN = chinYMm - 0.23 * headHeightMm)
    vector<V> neckBottomPts{};              // Optional neckBottomLoop vertex positions for submental neck-cut 3D distance guard
};

namespace detail {

#define AVATAR_EXPR_HAS_FIELD(F) \
    template <typename T, typename = void> struct has_##F : std::false_type {}; \
    template <typename T> struct has_##F<T, std::void_t<decltype(std::declval<const T&>().F)>> : std::true_type {}

AVATAR_EXPR_HAS_FIELD(chinY);
AVATAR_EXPR_HAS_FIELD(eyeTiltDeg);
AVATAR_EXPR_HAS_FIELD(eyeCantDeg);
AVATAR_EXPR_HAS_FIELD(outerCanthusWrapDeg);
AVATAR_EXPR_HAS_FIELD(eyeUpperOuterSlope);
AVATAR_EXPR_HAS_FIELD(eyeInnerCanthusDropMm);
AVATAR_EXPR_HAS_FIELD(eyeOuterCanthusDropMm);
AVATAR_EXPR_HAS_FIELD(eyeHeightFrac);
AVATAR_EXPR_HAS_FIELD(mouthSmileMm);
AVATAR_EXPR_HAS_FIELD(profileLipReliefScale);
AVATAR_EXPR_HAS_FIELD(neckBottomY);
AVATAR_EXPR_HAS_FIELD(neckBottomLoop);
AVATAR_EXPR_HAS_FIELD(face);
AVATAR_EXPR_HAS_FIELD(maxCorneaRadiusMm);
AVATAR_EXPR_HAS_FIELD(maxEyeOverlayRadiusMm);
#undef AVATAR_EXPR_HAS_FIELD

inline double rad(double deg) { return deg * pi / 180.0; }

inline double smooth(double a, double b, double x) {
    if (std::abs(b - a) < 1e-12) return (x >= b) ? 1.0 : 0.0;
    const double t = sat((x - a) / (b - a));
    return t * t * (3.0 - 2.0 * t);
}

inline double smoothBell(double x, double sigma) {
    const double s = (std::max)(1e-4, sigma);
    const double u = x / s;
    return std::exp(-0.5 * u * u);
}

inline double scaleH(double headHeightMm) {
    return (std::max)(0.1, headHeightMm / 218.0);
}

inline double effectiveCorneaRadiusMm(const FaceExpressionParams& fp) {
    if (std::isfinite(fp.maxCorneaRadiusMm) && fp.maxCorneaRadiusMm > 0.0) {
        return fp.maxCorneaRadiusMm;
    }
    const double scH = scaleH(fp.headHeightMm);
    const double bulge = std::isfinite(fp.corneaBulgeMm) ? (std::max)(0.0, fp.corneaBulgeMm) : (0.80 * scH);
    return fp.eyeballRadiusMm + bulge;
}

inline double effectiveNeckBottomYMm(const FaceExpressionParams& fp) {
    return std::isfinite(fp.neckBottomYMm) ? fp.neckBottomYMm : (fp.chinYMm - 0.23 * fp.headHeightMm);
}

// Submental-aware neck-seam pin evaluator (P2-12): uses standard flat-Y guard on normal necks,
// and exact +-X symmetrized 3D distance to neckBottomPts when neckBottomY >= chinY - 2*scH
// so chin/lower-lip vertices below a high submental cut deform freely while neckBottomLoop stays pinned at 0.0 mm!
struct NeckGuardEval {
    double    neckY   = 0.0;
    double    scH     = 1.0;
    bool      use3D   = false;
    double    maxAbsX = 0.0;
    double    minY    = 1e30;
    double    maxY    = -1e30;
    double    minZ    = 1e30;
    double    maxZ    = -1e30;
    double    fadeRad = 14.0;
    vector<V> symPts;

    static NeckGuardEval build(const FaceExpressionParams& fp) {
        NeckGuardEval ng;
        ng.scH     = scaleH(fp.headHeightMm);
        ng.neckY   = effectiveNeckBottomYMm(fp);
        ng.fadeRad = 14.0 * ng.scH;
        if (ng.neckY >= fp.chinYMm - 2.0 * ng.scH && !fp.neckBottomPts.empty()) {
            ng.use3D = true;
            ng.symPts.reserve(fp.neckBottomPts.size());
            for (const V& np : fp.neckBottomPts) {
                if (!std::isfinite(np.x) || !std::isfinite(np.y) || !std::isfinite(np.z)) continue;
                const double ax = std::abs(np.x);
                ng.symPts.push_back(V{ax, np.y, np.z});
                ng.maxAbsX = (std::max)(ng.maxAbsX, ax);
                ng.minY = (std::min)(ng.minY, np.y);
                ng.maxY = (std::max)(ng.maxY, np.y);
                ng.minZ = (std::min)(ng.minZ, np.z);
                ng.maxZ = (std::max)(ng.maxZ, np.z);
            }
            if (ng.symPts.empty()) ng.use3D = false;
        }
        return ng;
    }

    double eval(const V& p) const {
        if (!use3D) {
            return sat((p.y - (neckY + 2.0 * scH)) / (12.0 * scH));
        }
        const double absX = std::abs(p.x);
        if (absX > maxAbsX + fadeRad ||
            p.y < minY - fadeRad || p.y > maxY + fadeRad ||
            p.z < minZ - fadeRad || p.z > maxZ + fadeRad) {
            return 1.0;
        }
        double minD2 = 1e30;
        for (const V& np : symPts) {
            const double dx = absX - np.x;
            const double dy = p.y - np.y;
            const double dz = p.z - np.z;
            minD2 = (std::min)(minD2, dx * dx + dy * dy + dz * dz);
        }
        return sat((std::sqrt((std::max)(0.0, minD2)) - 2.0 * scH) / (12.0 * scH));
    }
};

inline bool hasNonZeroDelta(const vector<V>& d, double eps2 = 1e-18) {
    for (const V& v : d) {
        if (mag2(v) > eps2) return true;
    }
    return false;
}

// Replicate head_template::detail::resolveFaceRowBounds + buildOral Ring-3 corner lift so mouthY
// and curved lip-parting split match buildOral to 0.00 mm even on negative/constrained smiles (P1-9).
struct MouthRowBounds {
    int    mouthLoIdx   = 3;
    int    mouthHiIdx   = 5;
    double yMouthLo     = 0.118;
    double yMouthHi     = 0.180;
    double effMouthFrac = 0.148;
};

template <class HeadParamsT>
inline MouthRowBounds resolveMouthRowBounds(const HeadParamsT& p) {
    constexpr std::array<double, 20> kSkullYRels{{
        0.014, 0.045, 0.082, 0.118, 0.148, 0.180, 0.222, 0.268,
        0.312, 0.354, 0.394, 0.435, 0.476, 0.518, 0.562, 0.606,
        0.660, 0.720, 0.785, 0.858
    }};
    const double safeH = (std::max)(1.0, double(p.headHeight));
    double tiltDeg = 3.5;
    if constexpr (has_eyeTiltDeg<HeadParamsT>::value) tiltDeg = p.eyeTiltDeg;
    double upperSlope = 0.0;
    if constexpr (has_eyeUpperOuterSlope<HeadParamsT>::value) upperSlope = p.eyeUpperOuterSlope;
    double inDrop = 0.0;
    if constexpr (has_eyeInnerCanthusDropMm<HeadParamsT>::value) inDrop = p.eyeInnerCanthusDropMm;
    double outDrop = 0.0;
    if constexpr (has_eyeOuterCanthusDropMm<HeadParamsT>::value) outDrop = p.eyeOuterCanthusDropMm;
    double eyeHFrac = 0.435;
    if constexpr (has_eyeHeightFrac<HeadParamsT>::value) eyeHFrac = p.eyeHeightFrac;

    const double tiltSpanY = std::abs(std::sin(rad(tiltDeg))) * p.eyeHalfW * 0.45;
    const double slopeUpY  = (std::max)(0.0, upperSlope) * p.eyeUpperH * 0.35;
    const double dropDnY   = (std::max)(0.0, (std::max)(inDrop, outDrop)) * 0.50;
    const double eyeLoRel  = eyeHFrac - (p.eyeLowerH + tiltSpanY + dropDnY) / safeH;
    const double eyeHiRel  = eyeHFrac + (p.eyeUpperH + tiltSpanY + slopeUpY) / safeH;
    int eyeLoIdx = 9;
    int eyeHiIdx = 13;
    if (eyeLoRel < kSkullYRels[9] + 0.014 || eyeHiRel > kSkullYRels[13] - 0.014) {
        eyeLoIdx = 6;
        for (int k = 6; k <= 9; ++k) {
            if (kSkullYRels[size_t(k)] <= eyeLoRel - 0.014) eyeLoIdx = k;
        }
        eyeHiIdx = 15;
        for (int k = 15; k >= eyeLoIdx + 4; --k) {
            if (kSkullYRels[size_t(k)] >= eyeHiRel + 0.014) eyeHiIdx = k;
        }
    }

    const double mouthHalfRel = 0.024;
    const double mouthLoRel = p.mouthHeightFrac - mouthHalfRel;
    const double mouthHiRel = p.mouthHeightFrac + mouthHalfRel;
    const int maxMouthHi = eyeLoIdx - 1;
    int mouthLoIdx = 3;
    int mouthHiIdx = (std::min)(5, maxMouthHi);
    if (mouthLoRel < kSkullYRels[3] - 0.010 || mouthHiRel > kSkullYRels[size_t(mouthHiIdx)] + 0.010) {
        mouthLoIdx = 1;
        for (int k = 1; k <= maxMouthHi - 2; ++k) {
            if (kSkullYRels[size_t(k)] <= mouthLoRel) mouthLoIdx = k;
        }
        mouthHiIdx = maxMouthHi;
        for (int k = maxMouthHi; k >= mouthLoIdx + 2; --k) {
            if (kSkullYRels[size_t(k)] >= mouthHiRel) mouthHiIdx = k;
        }
    }
    mouthLoIdx = std::clamp(mouthLoIdx, 1, maxMouthHi - 2);
    mouthHiIdx = std::clamp(mouthHiIdx, mouthLoIdx + 2, maxMouthHi);
    const double yMouthLo = kSkullYRels[size_t(mouthLoIdx)];
    const double yMouthHi = kSkullYRels[size_t(mouthHiIdx)];
    const double mouthPad = (std::min)(0.020, 0.30 * (yMouthHi - yMouthLo));
    MouthRowBounds rb;
    rb.mouthLoIdx   = mouthLoIdx;
    rb.mouthHiIdx   = mouthHiIdx;
    rb.yMouthLo     = yMouthLo;
    rb.yMouthHi     = yMouthHi;
    rb.effMouthFrac = std::clamp(double(p.mouthHeightFrac), yMouthLo + mouthPad, yMouthHi - mouthPad);
    return rb;
}

template <class HeadParamsT>
inline double resolveEffMouthFrac(const HeadParamsT& p) {
    return resolveMouthRowBounds(p).effMouthFrac;
}

inline double computeBuildOralRing3CornerLiftMm(double headHeightMm, double mouthSmileMm,
                                                double availUpMm, double availDnMm,
                                                double profileLipReliefScale) {
    const double scH = scaleH(headHeightMm);
    const double smile = std::isfinite(mouthSmileMm) ? mouthSmileMm : 0.0;
    const double lipRelief = std::clamp(std::isfinite(profileLipReliefScale) ? profileLipReliefScale : 1.0, 0.10, 1.40);
    const double lipT = sat((lipRelief - 0.15) / 0.85);
    const double lipBulgeScale = mix(0.22, 1.0, lipT);
    const double lipPadHScale  = mix(0.62, 1.0, lipT);

    const double availUp = (std::max)(0.25 * scH, availUpMm);
    const double availDn = (std::max)(0.25 * scH, availDnMm);
    const double smileUp = (std::max)(0.0, smile);
    const double smileDn = (std::max)(0.0, -smile);
    const double padUpFit = (std::min)(1.0, (availUp * 0.92) / (std::max)(1e-6, 4.2 * lipPadHScale * scH + 0.50 * lipBulgeScale * scH + 0.72 * scH));
    const double padDnFit = (std::min)(1.0, (availDn * 0.92) / (std::max)(1e-6, 4.4 * lipPadHScale * scH));
    const double upFit    = (std::min)(1.0, (availUp * 0.92) / (std::max)(1e-6, 4.2 * lipPadHScale * scH + 0.50 * lipBulgeScale * scH + 0.72 * scH + smileUp));
    const double dnFit    = (std::min)(1.0, (availDn * 0.92) / (std::max)(1e-6, 4.4 * lipPadHScale * scH + smileDn));

    const bool smileConstrained = (upFit < 0.9999 || dnFit < 0.9999);
    const double maxCornerUp = 0.95 * (2.3 * lipPadHScale * scH * padUpFit);
    const double maxCornerDn = 0.95 * (2.6 * lipPadHScale * scH * padDnFit);
    constexpr double kRing3WFac2 = 0.86 * 0.86; // 0.7396 (matches head_template::buildOral Ring 3 wFac=0.86!)
    const double cornerWidthScale = smileConstrained ? kRing3WFac2 : 1.0;

    double cornerLift = 0.72 * scH + smile;
    if (cornerLift > 0.0) {
        cornerLift *= upFit * cornerWidthScale;
        if (smileConstrained) cornerLift = (std::min)(cornerLift, maxCornerUp * cornerWidthScale);
    } else if (cornerLift < 0.0) {
        cornerLift *= dnFit * cornerWidthScale;
        if (smileConstrained) cornerLift = (std::max)(cornerLift, -maxCornerDn * cornerWidthScale);
    }
    return cornerLift;
}

template <class HeadParamsT>
inline double resolveEffOralCornerLiftMm(const HeadParamsT& p, const MouthRowBounds& rb) {
    const double safeH = (std::max)(1.0, double(p.headHeight));
    double smileMm = 0.0;
    if constexpr (has_mouthSmileMm<HeadParamsT>::value) {
        if (std::isfinite(p.mouthSmileMm)) smileMm = p.mouthSmileMm;
    }
    double lipRelief = 1.0;
    if constexpr (has_profileLipReliefScale<HeadParamsT>::value) {
        if (std::isfinite(p.profileLipReliefScale)) lipRelief = p.profileLipReliefScale;
    }
    const double availUp = (rb.yMouthHi - rb.effMouthFrac) * safeH;
    const double availDn = (rb.effMouthFrac - rb.yMouthLo) * safeH;
    return computeBuildOralRing3CornerLiftMm(safeH, smileMm, availUp, availDn, lipRelief);
}

// Project (p - eyeCenter) into the canted & outer-wrapped orbital frame (matches eye_template::evalApertureNormR)
// so uLat in [-1, +1] is symmetric across both inner and outer canthi even under heavy eyeCantDeg + outerCanthusWrapDeg.
inline void projectCantedOrbit(V p, V eyeCenter, double signX, double eyeSpanW,
                               double cantRad, double wrapRad,
                               double& outLocX, double& outLocZ, double& outEffCant) {
    const double relX = (p.x - eyeCenter.x) * signX;
    const double relZ = p.z - eyeCenter.z;
    double effC = cantRad;
    double locX = relX * std::cos(effC) - relZ * std::sin(effC);
    if (wrapRad > 1e-6) {
        double uEst = std::clamp(locX / eyeSpanW, -1.0, 1.0);
        for (int it = 0; it < 2; ++it) {
            effC = cantRad + wrapRad * smooth(-0.35, 1.0, uEst);
            locX = relX * std::cos(effC) - relZ * std::sin(effC);
            uEst = 0.65 * std::clamp(locX / eyeSpanW, -1.0, 1.0) + 0.35 * uEst;
        }
        effC = cantRad + wrapRad * smooth(-0.35, 1.0, uEst);
        locX = relX * std::cos(effC) - relZ * std::sin(effC);
    }
    const double locZ = relX * std::sin(effC) + relZ * std::cos(effC);
    outLocX = locX;
    outLocZ = locZ;
    outEffCant = effC;
}

// Enforce exact quadratic chord-safe spherical clearance across ALL w in [0, 1] (P1-15):
// - Enforces |r(1)| >= safeRadiusMm at w = 1.0,
// - Evaluates exact quadratic minimizer w* = clamp(-dot(r0, d) / |d|^2, 0, 1) and analytically pushes
//   delta along horizontal XZ-radial (preserving exact vertical Y closure line in anterior band!)
//   so |r(w)| >= chordR at w* and EVERY w in [0, 1] (0.1, 0.25, 0.5, 0.75, 0.9, 1.0).
inline V enforceCorneaSafeArc(V restPos, V delta, V eyeCenter, double safeRadiusMm,
                              double chordRadiusMm = -1.0, V fwdHint = V{0.0, 0.0, 1.0}) {
    if (!std::isfinite(safeRadiusMm) || safeRadiusMm <= 1e-6 || mag2(delta) <= 1e-18) {
        return delta;
    }
    const V rel0 = restPos - eyeCenter;
    V rel1 = rel0 + delta;
    const double safe2 = safeRadiusMm * safeRadiusMm;
    const double chordR = (std::isfinite(chordRadiusMm) && chordRadiusMm > 1e-6)
        ? (std::min)(safeRadiusMm, chordRadiusMm)
        : safeRadiusMm;
    const double chord2 = chordR * chordR;
    const double zGate = -0.25 * safeRadiusMm;
    const V fwdDir = (mag2(fwdHint) > 1e-12) ? unit(fwdHint) : V{0.0, 0.0, 1.0};

    auto pushOutXZOrRadial = [&](V rel, double targetR) -> V {
        const double r2 = mag2(rel);
        const double t2 = targetR * targetR;
        if (r2 >= t2) return rel;
        if (r2 <= 1e-12) return fwdDir * targetR;
        const double xz2 = rel.x * rel.x + rel.z * rel.z;
        const double reqXZ2 = t2 - rel.y * rel.y;
        if (reqXZ2 > 0.0 && xz2 > 0.0625 * t2 && std::abs(rel.y) < 0.96 * targetR) {
            const double sc = std::sqrt(reqXZ2 / xz2);
            return V{rel.x * sc, rel.y, rel.z * sc};
        }
        const double r = std::sqrt(r2);
        return rel * (targetR / r);
    };

    auto pickPushDir = [&](V rel, double refR) -> V {
        const double ref2 = refR * refR;
        const double xz2 = rel.x * rel.x + rel.z * rel.z;
        if (xz2 > 0.0625 * ref2 && std::abs(rel.y) < 0.96 * refR) {
            const double invXZ = 1.0 / std::sqrt(xz2);
            return V{rel.x * invXZ, 0.0, rel.z * invXZ};
        }
        const double r2 = mag2(rel);
        return (r2 > 1e-12) ? (rel * (1.0 / std::sqrt(r2))) : fwdDir;
    };

    // 1. Enforce w = 1.0 endpoint clearance
    if (rel1.z > zGate) {
        rel1 = pushOutXZOrRadial(rel1, safeRadiusMm);
    }

    // 2. Enforce exact quadratic minimizer w* in [0, 1] clearance (guarantees protection across ALL w in [0, 1]!)
    const double r02 = mag2(rel0);
    const double e0 = (std::max)(0.0, r02 - chord2);
    for (int iter = 0; iter < 5; ++iter) {
        const V d = rel1 - rel0;
        const double d2 = mag2(d);
        if (d2 <= 1e-18) break;
        const double a0 = dot(rel0, d);
        const double wStar = std::clamp(-a0 / d2, 0.0, 1.0);
        const V relStar = rel0 + d * wStar;
        bool pushed = false;
        if (wStar > 1e-9 && relStar.z > zGate && mag2(relStar) < chord2 - 1e-9) {
            const double rStar2 = mag2(relStar);
            V pushDir = (rStar2 > 1e-12) ? pickPushDir(relStar, chordR) : fwdDir;
            double a1 = dot(rel0, pushDir);
            if (a1 <= 1e-5 && rStar2 > 1e-12) {
                pushDir = relStar * (1.0 / std::sqrt(rStar2));
                a1 = dot(rel0, pushDir);
            }
            if (a0 < 0.0 && a1 > 1e-5) {
                // Exact closed-form tangent push along pushDir:
                // ensures min_{w >= 0} |rel0 + w*(d + alpha*pushDir)|^2 >= chord2 (or monotonically >= |rel0|^2 if |rel0| <= chordR).
                double alpha = 0.0;
                const double alphaZero = -a0 / a1;
                if (e0 <= 1e-12) {
                    alpha = alphaZero;
                } else {
                    const double du = dot(d, pushDir);
                    const double qa = a1 * a1 - e0;
                    const double qb = a0 * a1 - e0 * du;
                    const double qc = a0 * a0 - e0 * d2;
                    if (qc > 0.0) {
                        const double disc = (std::max)(0.0, qb * qb - qa * qc);
                        const double den = -qb + std::sqrt(disc);
                        alpha = (den > 1e-12) ? (qc / den) : alphaZero;
                        alpha = std::clamp(alpha, 0.0, alphaZero);
                    }
                }
                if (alpha > 1e-12) {
                    rel1 += pushDir * alpha;
                    pushed = true;
                }
            }
            // Fallback push if rest point started inside chordR, chord passes through eye origin (rStar2 <= 1e-12),
            // or grazing geometry prevented tangent push (P2-8): push directly at relStar along safe forward/radial dir!
            if (!pushed) {
                const double wDiv = (std::max)(wStar, 0.15);
                if (rStar2 <= 1e-12) {
                    const V relM = (rel0 + rel1) * 0.5;
                    const double dInv = 1.0 / std::sqrt(d2);
                    const V dUnit = d * dInv;
                    V dirO = fwdDir;
                    if (mag2(relM) > 1e-12 && std::abs(dot(unit(relM), dUnit)) < 0.95) {
                        dirO = pickPushDir(relM, chordR);
                    }
                    rel1 += dirO * ((chordR + 1e-3 * chordR) / wDiv);
                    pushed = true;
                } else {
                    const V dirS = pickPushDir(relStar, chordR);
                    const double b = dot(relStar, dirS);
                    const double c = rStar2 - chord2;
                    const double u = (std::max)(0.0, -b + std::sqrt((std::max)(0.0, b * b - c)));
                    if (u > 1e-12) {
                        rel1 += dirS * (u / wDiv);
                        pushed = true;
                    }
                }
            }
        }
        // Re-verify w = 1.0 endpoint clearance
        if (rel1.z > zGate && mag2(rel1) < safe2 - 1e-9) {
            rel1 = pushOutXZOrRadial(rel1, safeRadiusMm);
            pushed = true;
        }
        if (!pushed) break;
    }

    return rel1 - rel0;
}

// Smooth lateral lid arch height profile: exact sqrt(1 - u^2) across [-0.78, +0.78] with C1 exponential
// tail past |u| > 0.78 so outer lash wings, feathers, and corners stay C1 continuous without steep cliff gradients.
inline double lidArchProfile(double absU) {
    constexpr double kKnee = 0.78;
    if (absU <= kKnee) {
        return std::sqrt((std::max)(0.0, 1.0 - absU * absU));
    }
    constexpr double kA0 = 0.6257795138864807; // sqrt(1 - 0.78^2)
    constexpr double kDecay = 1.9918283963227783; // 0.78 / (1 - 0.78^2)
    return kA0 * std::exp(-kDecay * (absU - kKnee));
}

struct EyeBasis {
    int          idx        = 0;
    std::uint8_t role       = 0;
    double       wx         = 0.0;
    double       wz         = 0.0;
    double       dyRel      = 0.0;
    double       yUpRim     = 0.0;
    double       yLoRim     = 0.0;
    double       wyUpAbove  = 0.0;
    double       wyLoBelow  = 0.0;
    double       upMask     = 0.0;
    double       loMask     = 0.0;
    double       uLat       = 0.0;
    double       archCanth  = 0.0;
    double       fwdX       = 0.0;
    double       fwdZ       = 1.0;
    double       r0         = 0.0;
};

struct MouthBasis {
    int    idx     = 0;
    double signX   = 1.0;
    double adx     = 0.0;
    double jawW    = 0.0;
    double upW     = 0.0;
    double cornerW = 0.0;
    double widthW  = 0.0;
    double puckerW = 0.0;
};

struct BrowBasis {
    int    idx     = 0;
    int    side    = 0; // 0 = left (+X), 1 = right (-X), 2 = exact midline (|x| < 1e-6)
    double signX   = 1.0;
    double absX    = 0.0;
    double u       = 0.0;
    double w       = 0.0;
    double midFade = 0.0;
    double r0      = 0.0;
};

struct FaceBasisCache {
    vector<EyeBasis>   eyeL;
    vector<EyeBasis>   eyeR;
    vector<size_t>     eyeFacesL;
    vector<size_t>     eyeFacesR;
    vector<Edge>       eyeEdgesL; // Deduplicated active edges (a < b) for eyeFacesL (OPT-13)
    vector<Edge>       eyeEdgesR; // Deduplicated active edges (a < b) for eyeFacesR (OPT-13)
    vector<MouthBasis> mouth;
    vector<BrowBasis>  brow;
};

// Vertex semantic mask bits for optional Brows_Lashes / standalone Brows classification
enum VertexRoleBit : std::uint8_t {
    RoleAuto      = 0,
    RoleUpperLash = 1,
    RoleLowerLash = 2,
    RoleBrow      = 4,
    RoleDoubleLid = 8,
};

inline vector<std::uint8_t> classifyBrowsLashesRoles(const Mesh& m, const FaceExpressionParams& fp) {
    const int nv = m.num();
    vector<std::uint8_t> roles(size_t(nv), RoleAuto);
    bool hasSemanticGroups = false;
    if (m.group.size() == m.faces.size()) {
        for (int g : m.group) {
            if (g == 10 || g == 11 || g == 12 || g == 13) {
                hasSemanticGroups = true;
                break;
            }
        }
    }
    if (hasSemanticGroups) {
        for (size_t fi = 0; fi < m.faces.size(); ++fi) {
            const int g = m.group[fi];
            std::uint8_t bit = RoleAuto;
            if (g == 10) bit = RoleUpperLash;
            else if (g == 11) bit = RoleLowerLash;
            else if (g == 12) bit = RoleDoubleLid;
            else if (g == 13) bit = RoleBrow;
            if (bit == RoleAuto) continue;
            for (int k = 0; k < 4; ++k) {
                const int vi = m.faces[fi][size_t(k)];
                if (vi >= 0 && vi < nv) roles[size_t(vi)] |= bit;
            }
        }
    }
    // Spatial Y fallback for any ungrouped vertices (e.g., head_template::build legacy browsLashes)
    const double scH = scaleH(fp.headHeightMm);
    const double upH = (std::max)(1.5 * scH, fp.eyeUpperHMm);
    for (int i = 0; i < nv; ++i) {
        if (roles[size_t(i)] != RoleAuto) continue;
        const V& p = m.p[size_t(i)];
        const double ecY = (p.x >= 0.0) ? fp.leftEyeCenterMm.y : fp.rightEyeCenterMm.y;
        const double browY = ecY + fp.browOffsetYMm;
        const double splitY = ecY + upH + 0.55 * (browY - ecY - upH);
        if (p.y >= splitY) {
            roles[size_t(i)] = RoleBrow;
        }
    }
    return roles;
}

// Shared per-vertex basis evaluators (OPT-15) used identically by BOTH standalone `build*BasisInto`
// and single-pass `buildFaceBasisCache` (zero duplicate weight/ROI logic!).
struct EyeBasisCtx {
    double scH = 1.0, effCorneaR = 22.0, eyeSpanW = 16.8, upH = 11.2, loH = 8.0;
    double upSig = 9.5, loSig = 6.4, cantRad = 0.0, wrapRad = 0.0, sinTilt = 0.0;
    double midFloorX = 1.5, midSpanX = 3.0, crossHalf = 0.8, crossInv = 0.625;
    double vaultZ0 = 2.2, vaultZSpan = 8.8;
    double zCantPad = 16.0, tiltPadY = 0.0;

    static EyeBasisCtx make(const FaceExpressionParams& fp) {
        EyeBasisCtx c;
        c.scH = scaleH(fp.headHeightMm);
        c.effCorneaR = effectiveCorneaRadiusMm(fp);
        c.eyeSpanW = (std::max)(2.0 * c.scH, fp.eyeHalfWMm);
        c.upH = (std::max)(1.5 * c.scH, fp.eyeUpperHMm);
        c.loH = (std::max)(1.2 * c.scH, fp.eyeLowerHMm);
        c.upSig = (std::max)(2.0 * c.scH, c.upH * 0.85);
        c.loSig = (std::max)(1.8 * c.scH, c.loH * 0.80);
        c.cantRad = rad(fp.eyeCantDeg);
        c.wrapRad = rad(std::clamp(fp.outerCanthusWrapDeg, 0.0, 24.0));
        c.sinTilt = std::sin(rad(fp.eyeTiltDeg));
        c.midFloorX = 1.5 * c.scH;
        c.midSpanX = 3.0 * c.scH;
        c.crossHalf = 0.8 * c.scH;
        c.crossInv = 1.0 / (1.6 * c.scH);
        c.vaultZ0 = 0.10 * c.effCorneaR;
        c.vaultZSpan = (std::max)(1e-4, 0.40 * c.effCorneaR);
        // Cant-aware orbital Z pad (P1-13): never clip canted outer-temple vertices!
        c.zCantPad = c.eyeSpanW * 1.65 * std::sin(std::clamp(std::abs(c.cantRad) + c.wrapRad, 0.0, 0.5 * pi))
                   + 16.0 * c.scH;
        c.tiltPadY = std::abs(c.sinTilt) * c.eyeSpanW;
        return c;
    }

    bool evalVertex(int idx, const V& p, std::uint8_t role, double neckGuard,
                    double signX, double absX, const V& ec,
                    double locX, double locZ, double effCant, double r0,
                    bool applyVaultBlend, EyeBasis& out) const {
        if (absX <= midFloorX) return false;
        const double wzExt = sat((locZ + 4.0 * scH) / (10.0 * scH));
        const double wzVault = sat((locZ - vaultZ0) / vaultZSpan);
        const double vaultBlend = applyVaultBlend ? smooth(effCorneaR + 2.4 * scH, effCorneaR + 1.2 * scH, r0) : 0.0;
        const double wz = mix(wzExt, wzVault, vaultBlend);
        if (wz <= 1e-4) return false;

        const double uRaw = locX / eyeSpanW;
        const double absU = std::abs(uRaw);
        const double midGuard = sat((absX - midFloorX) / midSpanX);
        const double wxLat = (absU <= 0.92) ? 1.0 : smoothBell(absU - 0.92, 0.42);
        const double wx = wxLat * midGuard * neckGuard;
        if (wx <= 1e-4) return false;

        const double uLat = std::clamp(uRaw, -1.0, 1.0);
        const double tiltLineY = uLat * eyeSpanW * sinTilt;
        const double dyRel = (p.y - ec.y) - tiltLineY;

        const double archEff = lidArchProfile(absU);
        const double yUpRim = upH * 1.04 * archEff;
        const double yLoRim = -loH * 1.04 * archEff;
        const double wyUpAbove = (dyRel > yUpRim) ? smoothBell(dyRel - yUpRim, upSig) : 1.0;
        const double wyLoBelow = (dyRel < yLoRim) ? smoothBell(yLoRim - dyRel, loSig) : 1.0;
        if ((std::max)(wyUpAbove, wyLoBelow) * wx * wz < 1e-4) return false;

        double upMask = 0.0;
        double loMask = 0.0;
        if (((role & (RoleUpperLash | RoleDoubleLid)) != 0) && !(role & RoleLowerLash)) {
            upMask = 1.0;
            loMask = 0.0;
        } else if ((role & RoleLowerLash) && !(role & (RoleUpperLash | RoleDoubleLid))) {
            upMask = 0.0;
            loMask = 1.0;
        } else {
            upMask = sat((dyRel + crossHalf) * crossInv);
            loMask = 1.0 - upMask;
        }

        out.idx       = idx;
        out.role      = role;
        out.wx        = wx;
        out.wz        = wz;
        out.dyRel     = dyRel;
        out.yUpRim    = yUpRim;
        out.yLoRim    = yLoRim;
        out.wyUpAbove = wyUpAbove;
        out.wyLoBelow = wyLoBelow;
        out.upMask    = upMask;
        out.loMask    = loMask;
        out.uLat      = uLat;
        out.archCanth = std::sqrt((std::max)(0.0, 1.0 - uLat * uLat));
        out.fwdX      = signX * std::sin(effCant);
        out.fwdZ      = std::cos(effCant);
        out.r0        = r0;
        return true;
    }
};

struct MouthBasisCtx {
    double scH = 1.0, mouthY = 1460.0, mouthZ = 108.0, mw = 11.2;
    double effCornerLift = 0.72, midLift = 0.0;
    double zCut = 73.0, zStart = 76.0, invZSpan = 1.0 / 24.0;
    double invPartSpanX = 1.0 / (11.2 * 0.86);

    static MouthBasisCtx make(const FaceExpressionParams& fp) {
        MouthBasisCtx c;
        c.scH = scaleH(fp.headHeightMm);
        c.mouthY = fp.chinYMm + fp.headHeightMm * fp.mouthHeightFrac;
        c.mouthZ = fp.noseTipMm.z - 8.0 * c.scH;
        c.mw = (std::max)(2.0 * c.scH, fp.mouthHalfWMm);
        if (std::isfinite(fp.effOralCornerLiftMm)) {
            c.effCornerLift = fp.effOralCornerLiftMm;
        } else {
            // Direct FaceExpressionParams construction fallback (without fromHeadParams): apply exact buildOral clamps
            const double safeH = (std::max)(1.0, fp.headHeightMm);
            const double availUpRel = (fp.mouthHeightFrac > 0.118 && fp.mouthHeightFrac < 0.180)
                ? (0.180 - fp.mouthHeightFrac) : 0.032;
            const double availDnRel = (fp.mouthHeightFrac > 0.118 && fp.mouthHeightFrac < 0.180)
                ? (fp.mouthHeightFrac - 0.118) : 0.030;
            c.effCornerLift = computeBuildOralRing3CornerLiftMm(
                safeH, fp.mouthSmileMm, availUpRel * safeH, availDnRel * safeH, 1.0);
        }
        // Catmull-Clark midline smile shift bounded safely below 0.5*0.26*scH on frowns so midline Ring-3 lower lip
        // NEVER flips even on miniature frowning heads, while matching positive AnimeMoeChibi/HighSmile (P1-9).
        c.midLift = std::clamp(0.13 * (c.effCornerLift - 0.72 * c.scH), -0.10 * c.scH, +0.35 * c.scH);
        c.zCut = c.mouthZ - 35.0 * c.scH;
        c.zStart = c.mouthZ - 32.0 * c.scH;
        c.invZSpan = 1.0 / (24.0 * c.scH);
        c.invPartSpanX = 1.0 / (std::max)(1e-3, c.mw * 0.86);
        return c;
    }

    bool evalVertex(int idx, const V& p, double neckGuard, MouthBasis& out) const {
        if (p.z < zCut) return false;
        const double absX = std::abs(p.x);
        const double dy = p.y - mouthY;
        // Widened mouth ROI pre-filter (P2-13): strictly encloses full 1e-4 bell tails!
        if (dy < -105.0 * scH || dy > 90.0 * scH || absX > mw * 7.5) return false;

        const double wx = smoothBell(absX, mw * 1.65);
        const double wy = smoothBell(dy, 16.0 * scH);
        const double wz = sat((p.z - zStart) * invZSpan);
        const double env = wx * wy * wz;
        const double jawWy = smoothBell(dy + 8.0 * scH, 22.0 * scH);
        if (env < 1e-4 && (wx * jawWy * wz) < 1e-4) return false;

        // Exact buildOral-matched curved lip-parting split across positive, negative, and constrained smiles (P1-9):
        // keeps Ring 2/3 lower-lip & upper-lip vertices cleanly separated with ZERO lip foldover!
        const double uLip = sat(absX * invPartSpanX);
        const double yPart = mouthY + midLift + (effCornerLift - midLift) * uLip * uLip;
        const double dySplit = p.y - yPart;
        const double lowerMask = sat((-dySplit + 0.06 * scH) / (0.22 * scH));
        const double upperMask = 1.0 - lowerMask;

        const double wzGuard = wz * neckGuard;
        out.idx     = idx;
        out.signX   = (p.x >= 0.0) ? 1.0 : -1.0;
        out.adx     = absX;
        out.jawW    = lowerMask * smoothBell(absX, mw * 1.45) * jawWy * wzGuard;
        out.upW     = upperMask * smoothBell(absX, mw * 1.05) * smoothBell(dy - 3.0 * scH, 8.0 * scH) * wzGuard;
        out.cornerW = smoothBell(absX - mw * 0.85, mw * 0.65) * smoothBell(dy, 10.0 * scH) * wzGuard;
        out.widthW  = (absX > 1e-6) ? (sat(absX / mw) * env * neckGuard) : 0.0;
        out.puckerW = smoothBell(absX, mw * 1.05) * smoothBell(dy, 11.0 * scH) * wzGuard;
        return !(out.jawW < 1e-5 && out.upW < 1e-5 && out.cornerW < 1e-5 && out.widthW < 1e-5 && out.puckerW < 1e-5);
    }
};

struct BrowBasisCtx {
    double scH = 1.0, effCorneaR = 22.0, eyeSpanW = 16.8, upH = 11.2, browOffsetYMm = 19.5;
    double wySigma = 5.5, lidGateStart = 13.0, lidGateSpan = 2.4;
    double cantRad = 0.0, wrapRad = 0.0, sinTilt = 0.0, zCantPad = 16.0;
    V      ecAvg{};

    static BrowBasisCtx make(const FaceExpressionParams& fp) {
        BrowBasisCtx c;
        c.scH = scaleH(fp.headHeightMm);
        c.effCorneaR = effectiveCorneaRadiusMm(fp);
        c.eyeSpanW = (std::max)(2.0 * c.scH, fp.eyeHalfWMm);
        c.upH = (std::max)(1.5 * c.scH, fp.eyeUpperHMm);
        c.browOffsetYMm = fp.browOffsetYMm;
        c.wySigma = (std::min)(5.5 * c.scH, (std::max)(2.0 * c.scH, 0.42 * fp.browOffsetYMm));
        // Ramp brow influence strictly above upper blink zone so blink@1.0 + brow_angry@1.0 stays cornea-safe (P1-15)
        c.lidGateStart = (std::min)(c.upH * 1.18, (std::max)(c.upH * 1.08, fp.browOffsetYMm - 2.5 * c.scH));
        c.lidGateSpan = (std::max)(1.2 * c.scH, 0.22 * c.upH);
        c.cantRad = rad(fp.eyeCantDeg);
        c.wrapRad = rad(std::clamp(fp.outerCanthusWrapDeg, 0.0, 24.0));
        c.sinTilt = std::sin(rad(fp.eyeTiltDeg));
        c.zCantPad = c.eyeSpanW * 1.65 * std::sin(std::clamp(std::abs(c.cantRad) + c.wrapRad, 0.0, 0.5 * pi))
                   + 16.0 * c.scH;
        c.ecAvg = V{
            0.5 * (std::abs(fp.leftEyeCenterMm.x) + std::abs(fp.rightEyeCenterMm.x)),
            0.5 * (fp.leftEyeCenterMm.y + fp.rightEyeCenterMm.y),
            0.5 * (fp.leftEyeCenterMm.z + fp.rightEyeCenterMm.z)
        };
        return c;
    }

    bool evalVertex(int idx, const V& p, double neckGuard,
                    int side, double signX, double absX, bool isMid,
                    const V& ec, double locX, double locZ, double r0,
                    bool applyLidGuard, BrowBasis& out) const {
        if (p.z < ec.z - zCantPad) return false;
        const double uLat = std::clamp(locX / eyeSpanW, -1.0, 1.0);
        const double tiltPad = (std::max)(0.0, uLat * eyeSpanW * sinTilt);
        const double lidGuard = applyLidGuard
            ? sat(((p.y - ec.y - tiltPad) - lidGateStart) / lidGateSpan)
            : 1.0;
        if (lidGuard <= 1e-5) return false;

        // Isolate blind internal orbital vault behind brow ridge so brow morphs only move exterior brow skin
        const double vaultGuard = applyLidGuard
            ? (smooth(effCorneaR + 2.2 * scH, effCorneaR + 4.8 * scH, r0) * sat((locZ - 0.15 * effCorneaR) / (0.35 * effCorneaR)))
            : 1.0;
        if (vaultGuard <= 1e-5) return false;

        const double dyBrow = p.y - (ec.y + browOffsetYMm);
        const double wy = smoothBell(dyBrow, wySigma);
        const double wx = smoothBell(locX, eyeSpanW * 1.25);
        const double w = wx * wy * lidGuard * vaultGuard * neckGuard;
        if (w < 1e-4) return false;

        out.idx     = idx;
        out.side    = side;
        out.signX   = signX;
        out.absX    = absX;
        out.u       = uLat;
        out.w       = w;
        out.midFade = isMid ? 0.0 : sat(absX / (std::max)(1e-3, 0.35 * std::abs(ec.x)));
        out.r0      = r0;
        return true;
    }
};

inline void buildEyeBasisInto(const Mesh& mesh, const FaceExpressionParams& fp,
                              int sideMask,
                              const vector<std::uint8_t>* roles,
                              vector<EyeBasis>& outL, vector<EyeBasis>& outR) {
    const EyeBasisCtx ctx = EyeBasisCtx::make(fp);
    const NeckGuardEval neckEval = NeckGuardEval::build(fp);
    const int nv = mesh.num();
    for (int i = 0; i < nv; ++i) {
        const std::uint8_t role = (roles && size_t(i) < roles->size()) ? (*roles)[size_t(i)] : RoleAuto;
        if (role == RoleBrow) continue;

        const V& p = mesh.p[size_t(i)];
        const double neckGuard = neckEval.eval(p);
        if (neckGuard <= 1e-6) continue;

        const int s = (p.x >= 0.0) ? 0 : 1;
        if (s == 0 && !(sideMask & 1)) continue;
        if (s == 1 && !(sideMask & 2)) continue;
        const double signX = (s == 0) ? 1.0 : -1.0;
        const double absX = p.x * signX;
        if (absX <= ctx.midFloorX) continue;

        const V& ec = (s == 0) ? fp.leftEyeCenterMm : fp.rightEyeCenterMm;
        double locX = 0.0, locZ = 0.0, effCant = ctx.cantRad;
        projectCantedOrbit(p, ec, signX, ctx.eyeSpanW, ctx.cantRad, ctx.wrapRad, locX, locZ, effCant);
        const double r0 = std::sqrt(mag2(p - ec));

        EyeBasis eb;
        if (ctx.evalVertex(i, p, role, neckGuard, signX, absX, ec, locX, locZ, effCant, r0, roles == nullptr, eb)) {
            if (s == 0) outL.push_back(eb);
            else outR.push_back(eb);
        }
    }
}

inline void buildMouthBasisInto(const Mesh& mesh, const FaceExpressionParams& fp,
                                vector<MouthBasis>& outMouth) {
    const MouthBasisCtx ctx = MouthBasisCtx::make(fp);
    const NeckGuardEval neckEval = NeckGuardEval::build(fp);
    const int nv = mesh.num();
    for (int i = 0; i < nv; ++i) {
        const V& p = mesh.p[size_t(i)];
        if (p.z < ctx.zCut) continue;
        const double neckGuard = neckEval.eval(p);
        if (neckGuard <= 1e-6) continue;
        MouthBasis mb;
        if (ctx.evalVertex(i, p, neckGuard, mb)) {
            outMouth.push_back(mb);
        }
    }
}

inline void buildBrowBasisInto(const Mesh& mesh, const FaceExpressionParams& fp,
                               bool applyLidGuard,
                               const vector<std::uint8_t>* roles,
                               vector<BrowBasis>& outBrow) {
    const BrowBasisCtx ctx = BrowBasisCtx::make(fp);
    const NeckGuardEval neckEval = NeckGuardEval::build(fp);
    const int nv = mesh.num();
    for (int i = 0; i < nv; ++i) {
        if (roles && size_t(i) < roles->size()) {
            if (((*roles)[size_t(i)] & RoleBrow) == 0) continue;
        }
        const V& p = mesh.p[size_t(i)];
        const double neckGuard = neckEval.eval(p);
        if (neckGuard <= 1e-6) continue;

        const double absX = std::abs(p.x);
        const bool isMid = (absX < 1e-6);
        const int side = isMid ? 2 : ((p.x > 0.0) ? 0 : 1);
        const double signX = (side == 1) ? -1.0 : 1.0;
        const V& ec = isMid ? ctx.ecAvg : ((side == 0) ? fp.leftEyeCenterMm : fp.rightEyeCenterMm);
        if (p.z < ec.z - ctx.zCantPad) continue;

        const double r0 = std::sqrt(mag2(p - ec));
        double locX = 0.0, locZ = 0.0, effCant = ctx.cantRad;
        if (isMid) {
            projectCantedOrbit(V{0.0, p.y, p.z}, ctx.ecAvg, 1.0, ctx.eyeSpanW, ctx.cantRad, ctx.wrapRad, locX, locZ, effCant);
        } else {
            projectCantedOrbit(p, ec, signX, ctx.eyeSpanW, ctx.cantRad, ctx.wrapRad, locX, locZ, effCant);
        }

        BrowBasis bb;
        if (ctx.evalVertex(i, p, neckGuard, side, signX, absX, isMid, ec, locX, locZ, r0, applyLidGuard, bb)) {
            outBrow.push_back(bb);
        }
    }
}

inline void collectActiveSideFaces(const Mesh& mesh, const FaceExpressionParams& fp,
                                   const vector<EyeBasis>& basis, double signX,
                                   vector<size_t>& outFaces,
                                   vector<Edge>* outEdges = nullptr) {
    outFaces.clear();
    if (outEdges) outEdges->clear();
    const int nv = mesh.num();
    if (nv <= 0 || mesh.faces.empty() || basis.empty()) return;
    const double scH = scaleH(fp.headHeightMm);
    const double effCorneaR = effectiveCorneaRadiusMm(fp);
    const double orbMaxR2 = sq(effCorneaR + 4.5 * scH);
    const double zGate = -0.35 * effCorneaR;
    const V& ec = (signX >= 0.0) ? fp.leftEyeCenterMm : fp.rightEyeCenterMm;
    const double midFloorX = 1.5 * scH;
    const NeckGuardEval neckEval = NeckGuardEval::build(fp);
    vector<std::uint8_t> inBasis(size_t(nv), 0);
    for (const EyeBasis& eb : basis) {
        if (eb.idx >= 0 && eb.idx < nv) inBasis[size_t(eb.idx)] = 1;
    }
    outFaces.reserve(basis.size() * 2);
    for (size_t fi = 0; fi < mesh.faces.size(); ++fi) {
        const Quad& fc = mesh.faces[fi];
        bool touches = false;
        bool inOrbShell = false;
        bool validSide = true;
        for (int k = 0; k < 4; ++k) {
            const int vi = fc[size_t(k)];
            if (vi < 0 || vi >= nv) { validSide = false; break; }
            if (inBasis[size_t(vi)]) touches = true;
            const V& p = mesh.p[size_t(vi)];
            if (p.x * signX <= midFloorX || neckEval.eval(p) <= 1e-6) {
                validSide = false;
                break;
            }
            const V rel = p - ec;
            if (rel.z > zGate && mag2(rel) <= orbMaxR2) inOrbShell = true;
        }
        if ((touches || inOrbShell) && validSide) outFaces.push_back(fi);
    }
    // P3-5: Canonical mirrored-coordinate ordering of active faces and edges by (abs(ctr.x), ctr.y, ctr.z)
    // with deterministic tie-breaks so Gauss-Seidel cornea clearance has bit-exact L/R symmetry!
    auto canonV = [](const V& p) -> V {
        return V{std::abs(p.x), p.y, p.z};
    };
    auto nanSafeLess = [](double a, double b) -> bool {
        const bool na = std::isnan(a);
        const bool nb = std::isnan(b);
        if (na != nb) return !na;
        if (na) return false;
        return a < b;
    };
    auto nanSafeDiff = [](double a, double b) -> bool {
        const bool na = std::isnan(a);
        const bool nb = std::isnan(b);
        if (na != nb) return true;
        if (na) return false;
        return a != b;
    };
    auto canonVLess = [&](const V& u, const V& v) -> bool {
        if (nanSafeDiff(u.x, v.x)) return nanSafeLess(u.x, v.x);
        if (nanSafeDiff(u.y, v.y)) return nanSafeLess(u.y, v.y);
        return nanSafeLess(u.z, v.z);
    };
    auto canonVDiff = [&](const V& u, const V& v) -> bool {
        return nanSafeDiff(u.x, v.x) || nanSafeDiff(u.y, v.y) || nanSafeDiff(u.z, v.z);
    };
    if (outFaces.size() > 1) {
        struct FaceCanonKey {
            V                ctr;
            std::array<V, 4> corners;
            size_t           fi;
        };
        vector<FaceCanonKey> fKeys;
        fKeys.reserve(outFaces.size());
        for (size_t fi : outFaces) {
            const Quad& fc = mesh.faces[fi];
            std::array<V, 4> c{
                canonV(mesh.p[size_t(fc[0])]), canonV(mesh.p[size_t(fc[1])]),
                canonV(mesh.p[size_t(fc[2])]), canonV(mesh.p[size_t(fc[3])])
            };
            if (canonVLess(c[1], c[0])) std::swap(c[0], c[1]);
            if (canonVLess(c[3], c[2])) std::swap(c[2], c[3]);
            if (canonVLess(c[2], c[0])) std::swap(c[0], c[2]);
            if (canonVLess(c[3], c[1])) std::swap(c[1], c[3]);
            if (canonVLess(c[2], c[1])) std::swap(c[1], c[2]);
            const V ctr = (c[0] + c[1] + c[2] + c[3]) * 0.25;
            fKeys.push_back({ctr, c, fi});
        }
        std::sort(fKeys.begin(), fKeys.end(), [&](const FaceCanonKey& a, const FaceCanonKey& b) {
            if (canonVDiff(a.ctr, b.ctr)) return canonVLess(a.ctr, b.ctr);
            for (size_t k = 0; k < 4; ++k) {
                if (canonVDiff(a.corners[k], b.corners[k])) return canonVLess(a.corners[k], b.corners[k]);
            }
            return a.fi < b.fi;
        });
        for (size_t i = 0; i < fKeys.size(); ++i) outFaces[i] = fKeys[i].fi;
    }
    // OPT-13: Pre-extract deduplicated active edges (a < b) once so interior edges are never double-pushed!
    if (outEdges && !outFaces.empty()) {
        outEdges->reserve(outFaces.size() * 4);
        for (size_t fi : outFaces) {
            const Quad& fc = mesh.faces[fi];
            for (int k = 0; k < 4; ++k) {
                const int a = fc[size_t(k)];
                const int b = fc[size_t((k + 1) & 3)];
                outEdges->push_back(edge(a, b));
            }
        }
        std::sort(outEdges->begin(), outEdges->end());
        outEdges->erase(std::unique(outEdges->begin(), outEdges->end()), outEdges->end());
        if (outEdges->size() > 1) {
            struct EdgeCanonKey {
                V    ctr;
                V    p0;
                V    p1;
                Edge e;
            };
            vector<EdgeCanonKey> eKeys;
            eKeys.reserve(outEdges->size());
            for (const Edge& e : *outEdges) {
                V p0 = canonV(mesh.p[size_t(e.first)]);
                V p1 = canonV(mesh.p[size_t(e.second)]);
                if (canonVLess(p1, p0)) std::swap(p0, p1);
                const V ctr = (p0 + p1) * 0.5;
                eKeys.push_back({ctr, p0, p1, e});
            }
            std::sort(eKeys.begin(), eKeys.end(), [&](const EdgeCanonKey& a, const EdgeCanonKey& b) {
                if (canonVDiff(a.ctr, b.ctr)) return canonVLess(a.ctr, b.ctr);
                if (canonVDiff(a.p0, b.p0)) return canonVLess(a.p0, b.p0);
                if (canonVDiff(a.p1, b.p1)) return canonVLess(a.p1, b.p1);
                return a.e < b.e;
            });
            for (size_t i = 0; i < eKeys.size(); ++i) (*outEdges)[i] = eKeys[i].e;
        }
    }
}

// Single-pass Face ROI pre-filter + cached basis builder (OPT-8 + OPT-15 + P1-13 + P2-13).
inline FaceBasisCache buildFaceBasisCache(const Mesh& face, const FaceExpressionParams& fp) {
    FaceBasisCache cache;
    const int nv = face.num();
    const size_t estEye = size_t((std::max)(16, nv / 10));
    cache.eyeL.reserve(estEye);
    cache.eyeR.reserve(estEye);
    cache.mouth.reserve(estEye);
    cache.brow.reserve(estEye);

    const EyeBasisCtx   eyeCtx   = EyeBasisCtx::make(fp);
    const MouthBasisCtx mouthCtx = MouthBasisCtx::make(fp);
    const BrowBasisCtx  browCtx  = BrowBasisCtx::make(fp);
    const NeckGuardEval neckEval = NeckGuardEval::build(fp);

    const double orbLoOffY = eyeCtx.loH + 5.0 * eyeCtx.loSig + eyeCtx.tiltPadY;
    const double orbHiOffY = (std::max)(eyeCtx.upH + 5.0 * eyeCtx.upSig + eyeCtx.tiltPadY,
                                        fp.browOffsetYMm + 5.0 * browCtx.wySigma);

    for (int i = 0; i < nv; ++i) {
        const V& p = face.p[size_t(i)];
        const double neckGuard = neckEval.eval(p);
        if (neckGuard <= 1e-6) continue;

        const double absX = std::abs(p.x);
        const bool isMid = (absX < 1e-6);
        const int side = isMid ? 2 : ((p.x > 0.0) ? 0 : 1);
        const double signX = (side == 1) ? -1.0 : 1.0;
        const V& ec = isMid ? browCtx.ecAvg : ((side == 0) ? fp.leftEyeCenterMm : fp.rightEyeCenterMm);

        // Shared cant-aware orbital projection for both eye & brow ROI (computed at most ONCE per vertex!)
        const bool nearOrbY = (p.y >= ec.y - orbLoOffY) && (p.y <= ec.y + orbHiOffY);
        const bool nearOrbZ = (p.z >= ec.z - eyeCtx.zCantPad);
        if (nearOrbY && nearOrbZ) {
            double locX = 0.0, locZ = 0.0, effCant = eyeCtx.cantRad;
            if (isMid) {
                projectCantedOrbit(V{0.0, p.y, p.z}, browCtx.ecAvg, 1.0, eyeCtx.eyeSpanW, eyeCtx.cantRad, eyeCtx.wrapRad, locX, locZ, effCant);
            } else {
                projectCantedOrbit(p, ec, signX, eyeCtx.eyeSpanW, eyeCtx.cantRad, eyeCtx.wrapRad, locX, locZ, effCant);
            }
            const double r0 = std::sqrt(mag2(p - ec));

            // 1. Eye ROI
            if (!isMid) {
                EyeBasis eb;
                if (eyeCtx.evalVertex(i, p, RoleAuto, neckGuard, signX, absX, ec, locX, locZ, effCant, r0, true, eb)) {
                    if (side == 0) cache.eyeL.push_back(eb);
                    else cache.eyeR.push_back(eb);
                }
            }

            // 2. Brow ROI (isolates blind internal orbital vault & upper blink margin from brow morphs!)
            BrowBasis bb;
            if (browCtx.evalVertex(i, p, neckGuard, side, signX, absX, isMid, ec, locX, locZ, r0, true, bb)) {
                cache.brow.push_back(bb);
            }
        }

        // 3. Mouth ROI
        MouthBasis mb;
        if (mouthCtx.evalVertex(i, p, neckGuard, mb)) {
            cache.mouth.push_back(mb);
        }
    }
    collectActiveSideFaces(face, fp, cache.eyeL, +1.0, cache.eyeFacesL, &cache.eyeEdgesL);
    collectActiveSideFaces(face, fp, cache.eyeR, -1.0, cache.eyeFacesR, &cache.eyeEdgesR);
    return cache;
}

// Enforce deduplicated active-edge midpoint & quad centroid cornea clearance at BOTH exact quadratic w*
// AND w = 1.0 (P1-15 + OPT-13): preserves pinned zero-delta corners and horizontal XZ push preserves yClose!
inline void enforceActiveFaceCorneaClearance(const Mesh& mesh,
                                             const vector<size_t>& activeFaces,
                                             const vector<Edge>& activeEdges,
                                             V ec, double effCorneaR, double edgeSafeR, double edgeChordR, double scH,
                                             vector<V>& deltas) {
    if ((activeFaces.empty() && activeEdges.empty()) || edgeSafeR <= 1e-6) return;
    const double effChordR = (edgeChordR > 1e-6) ? (std::min)(edgeSafeR, edgeChordR) : edgeSafeR;
    const double minClearFloor = (effCorneaR > 1e-6) ? (effCorneaR + 0.04 * scH) : effChordR;
    const double zGate = -0.25 * edgeSafeR;
    const double maxPushStep = 6.0 * scH;

    auto computePushDirAndNeed = [&](V rel, double targetR, V& outDir, double& outNeed) -> bool {
        if (rel.z <= zGate) return false;
        const double r2 = mag2(rel);
        const double t2 = targetR * targetR;
        if (r2 >= t2) return false;
        const double goalR = targetR + 0.02 * scH;
        if (r2 <= 1e-12) {
            outDir = V{0.0, 0.0, 1.0};
            outNeed = goalR;
            return (outNeed > 1e-9);
        }
        const double xz2 = rel.x * rel.x + rel.z * rel.z;
        if (std::abs(rel.y) < 0.96 * targetR && xz2 > 0.0625 * t2) {
            const double invXZ = 1.0 / std::sqrt(xz2);
            outDir = V{rel.x * invXZ, 0.0, rel.z * invXZ};
        } else {
            outDir = rel * (1.0 / std::sqrt(r2));
        }
        const double b = dot(rel, outDir);
        const double c = r2 - goalR * goalR;
        const double disc = (std::max)(0.0, b * b - c);
        outNeed = (std::max)(0.0, -b + std::sqrt(disc));
        return (outNeed > 1e-9);
    };

    auto canonPtLess = [](const V& u, const V& v) -> bool {
        const double ux = std::abs(u.x), vx = std::abs(v.x);
        if (ux != vx) return ux < vx;
        if (u.y != v.y) return u.y < v.y;
        return u.z < v.z;
    };

    for (int iter = 0; iter < 6; ++iter) {
        bool anyAdjusted = false;

        // 1. Unique active edges (each interior edge evaluated ONCE per iter; endpoints canonically ordered for bit-exact L/R symmetry!)
        for (const Edge& e : activeEdges) {
            int a = e.first;
            int b = e.second;
            if (canonPtLess(mesh.p[size_t(b)], mesh.p[size_t(a)])) std::swap(a, b);
            const double d2A = mag2(deltas[size_t(a)]);
            const double d2B = mag2(deltas[size_t(b)]);
            const bool movA = (d2A >= 1e-12);
            const bool movB = (d2B >= 1e-12);
            if (!movA && !movB) continue;

            double wA = 0.5, wB = 0.5;
            if (!movA) {
                wA = 0.0; wB = 1.0; // Pin unmoved corner vertex strictly at zero delta!
            } else if (!movB) {
                wA = 1.0; wB = 0.0;
            } else {
                const double magA = std::sqrt(d2A);
                const double magB = std::sqrt(d2B);
                wA = std::clamp(0.30 + 0.40 * (magA / (magA + magB)), 0.30, 0.70);
                wB = 1.0 - wA;
            }

            const V rM0 = (mesh.p[size_t(a)] + mesh.p[size_t(b)]) * 0.5 - ec;
            const double rM0Len = std::sqrt(mag2(rM0));
            const double edgeChordTarget = (rM0Len >= minClearFloor) ? (std::min)(effChordR, rM0Len) : effChordR;
            auto pushEdgeAtW = [&](double w, double targetR) {
                const V dM = (deltas[size_t(a)] + deltas[size_t(b)]) * 0.5;
                const V relM = rM0 + dM * w;
                V dir{};
                double need = 0.0;
                if (!computePushDirAndNeed(relM, targetR, dir, need)) return;
                const double wEff = (std::max)(w, 0.15);
                const double totPush = (std::min)(maxPushStep, (2.0 * need) / wEff);
                if (wA > 0.0) deltas[size_t(a)] += dir * (totPush * wA);
                if (wB > 0.0) deltas[size_t(b)] += dir * (totPush * wB);
                anyAdjusted = true;
            };

            // Check w = 1.0 first, then exact quadratic minimum w* along the updated chord
            pushEdgeAtW(1.0, edgeSafeR);
            const V dM = (deltas[size_t(a)] + deltas[size_t(b)]) * 0.5;
            const double dM2 = mag2(dM);
            if (dM2 > 1e-18) {
                const double wStar = std::clamp(-dot(rM0, dM) / dM2, 0.0, 1.0);
                if (wStar > 1e-4 && wStar < 0.9999) {
                    if (rM0Len < minClearFloor) {
                        if (wStar < 0.50) {
                            const double lowWTarget = (std::max)(effCorneaR, (std::min)(rM0Len, effChordR));
                            pushEdgeAtW(wStar, lowWTarget);
                        }
                        pushEdgeAtW((std::max)(wStar, 0.50), effChordR);
                    } else {
                        pushEdgeAtW(wStar, edgeChordTarget);
                    }
                }
            }
        }

        // 2. Active quad centroids (push ONLY moved vertices, keeping pinned corners at zero; corners canonically ordered for bit-exact L/R symmetry!)
        for (size_t fi : activeFaces) {
            const Quad& fc = mesh.faces[fi];
            std::array<int, 4> fv{fc[0], fc[1], fc[2], fc[3]};
            auto sortPair = [&](size_t i, size_t j) {
                if (canonPtLess(mesh.p[size_t(fv[j])], mesh.p[size_t(fv[i])])) std::swap(fv[i], fv[j]);
            };
            sortPair(0, 1); sortPair(2, 3); sortPair(0, 2); sortPair(1, 3); sortPair(1, 2);
            bool moved[4] = {false, false, false, false};
            int nMoved = 0;
            for (int k = 0; k < 4; ++k) {
                if (mag2(deltas[size_t(fv[size_t(k)])]) >= 1e-12) {
                    moved[k] = true;
                    ++nMoved;
                }
            }
            if (nMoved == 0) continue;

            const V rC0 = (mesh.p[size_t(fv[0])] + mesh.p[size_t(fv[1])]
                         + mesh.p[size_t(fv[2])] + mesh.p[size_t(fv[3])]) * 0.25 - ec;
            const double rC0Len = std::sqrt(mag2(rC0));
            const double cenChordTarget = (rC0Len >= minClearFloor) ? (std::min)(effChordR, rC0Len) : effChordR;
            const double movedShare = 4.0 / double(nMoved);

            auto pushCentroidAtW = [&](double w, double targetR) {
                const V dC = (deltas[size_t(fv[0])] + deltas[size_t(fv[1])]
                            + deltas[size_t(fv[2])] + deltas[size_t(fv[3])]) * 0.25;
                const V relC = rC0 + dC * w;
                V dir{};
                double need = 0.0;
                if (!computePushDirAndNeed(relC, targetR, dir, need)) return;
                const double wEff = (std::max)(w, 0.15);
                const double pushV = (std::min)(maxPushStep, (movedShare * need) / wEff);
                for (int k = 0; k < 4; ++k) {
                    if (moved[k]) deltas[size_t(fv[size_t(k)])] += dir * pushV;
                }
                anyAdjusted = true;
            };

            pushCentroidAtW(1.0, edgeSafeR);
            const V dC = (deltas[size_t(fv[0])] + deltas[size_t(fv[1])]
                        + deltas[size_t(fv[2])] + deltas[size_t(fv[3])]) * 0.25;
            const double dC2 = mag2(dC);
            if (dC2 > 1e-18) {
                const double wStar = std::clamp(-dot(rC0, dC) / dC2, 0.0, 1.0);
                if (wStar > 1e-4 && wStar < 0.9999) {
                    if (rC0Len < minClearFloor) {
                        if (wStar < 0.50) {
                            const double lowWTarget = (std::max)(effCorneaR, (std::min)(rC0Len, effChordR));
                            pushCentroidAtW(wStar, lowWTarget);
                        }
                        pushCentroidAtW((std::max)(wStar, 0.50), effChordR);
                    } else {
                        pushCentroidAtW(wStar, cenChordTarget);
                    }
                }
            }
        }
        if (!anyAdjusted) break;
    }
}

inline void evalEyeSideBasis(const Mesh& mesh, const FaceExpressionParams& fp,
                             const vector<EyeBasis>& basis, V ec,
                             double upperDropFrac, double lowerLiftFrac,
                             double outerLiftMm, double innerLiftMm, double smileArchMm,
                             double extraSafeMm,
                             vector<V>& outDeltas) {
    const double scH = scaleH(fp.headHeightMm);
    const double effCorneaR = effectiveCorneaRadiusMm(fp);
    const double clearMargin = (std::max)(0.05 * scH, fp.blinkClearMarginMm) + (std::max)(0.0, extraSafeMm);
    const double safeR = effCorneaR + clearMargin;
    const double minSafeR = effCorneaR + (std::max)(0.20 * scH, extraSafeMm);
    const double maxConcentricR = effCorneaR + 9.5 * scH;
    const double upH = (std::max)(1.5 * scH, fp.eyeUpperHMm);
    const double loH = (std::max)(1.2 * scH, fp.eyeLowerHMm);
    const double eyeHScale = (upH + loH) / 19.2;
    const bool isFullClose = (upperDropFrac > 0.85 && lowerLiftFrac > 0.85);
    const double yClosePeak = -0.18 * loH + smileArchMm * eyeHScale;
    const double maxArcZ = 3.5 * scH;
    const double rampDen = (std::max)(1e-4, 1.0 * scH);

    for (const EyeBasis& eb : basis) {
        const double tiltOff = ((eb.uLat > 0.0) ? (outerLiftMm * eb.uLat) : (innerLiftMm * (-eb.uLat))) * scH;
        const double yClose = (yClosePeak + (isFullClose ? (tiltOff * 0.65) : 0.0)) * eb.archCanth;

        double dYUp = 0.0;
        if (eb.upMask > 1e-6 && std::abs(upperDropFrac) > 1e-5) {
            const bool isUpperLashHanging = ((eb.role & RoleUpperLash) != 0) && !(eb.role & RoleLowerLash);
            if (isUpperLashHanging && eb.dyRel <= eb.yUpRim && eb.dyRel >= eb.yUpRim - 4.0 * scH) {
                // Keep hanging front visor edge of sculpted 3D eyelash rigid with the lid rim (zero blade squish!)
                dYUp = -upperDropFrac * (eb.yUpRim - yClose);
            } else if (eb.dyRel <= eb.yUpRim) {
                dYUp = -upperDropFrac * (eb.dyRel - yClose);
            } else {
                dYUp = -upperDropFrac * (eb.yUpRim - yClose) * eb.wyUpAbove;
            }
        }
        double dYLo = 0.0;
        if (eb.loMask > 1e-6 && std::abs(lowerLiftFrac) > 1e-5) {
            if (eb.dyRel >= eb.yLoRim) {
                dYLo = lowerLiftFrac * (yClose - eb.dyRel);
            } else {
                dYLo = lowerLiftFrac * (yClose - eb.yLoRim) * eb.wyLoBelow;
            }
        }

        double dY = (dYUp * eb.upMask + dYLo * eb.loMask) * eb.wx * eb.wz;
        if (!isFullClose && (std::abs(tiltOff) > 1e-6 || std::abs(smileArchMm) > 1e-6)) {
            const double exprOff = tiltOff + (smileArchMm * eyeHScale * 0.35 * eb.archCanth);
            dY += exprOff * eb.wx * eb.wz * (eb.wyUpAbove * eb.upMask + 0.55 * eb.wyLoBelow * eb.loMask);
        }

        V rawDelta{0.0, dY, 0.0};
        const double dMag2 = dY * dY;
        if (dMag2 > 1e-12) {
            if (dY < 0.0 && eb.upMask > 0.25) {
                const double arcF = (std::min)(maxArcZ, std::abs(dY) * 0.22);
                rawDelta.x += eb.fwdX * arcF;
                rawDelta.z += eb.fwdZ * arcF;
            }
            const double dMag = std::sqrt(mag2(rawDelta));
            const double moveT = sat(dMag / rampDen);
            const double baseR = (std::max)(minSafeR, (std::min)(eb.r0, safeR));
            double targetR = mix(baseR, safeR, moveT);
            double chordBaseR = effCorneaR + (std::max)(0.10 * scH, extraSafeMm);
            double chordR = (std::min)(targetR, chordBaseR);
            // Unified concentric-shell spherical arc shared identically by Face & Brows_Lashes
            // so lashes and exterior eyelid skin rotate around the eyeball in parallel concentric layers
            // with near-zero 3D relative detachment and zero eyelash burial!
            if (eb.r0 > safeR && eb.r0 < maxConcentricR + 3.0 * scH) {
                const double excess = (std::min)(eb.r0, maxConcentricR) - safeR;
                const double shellFade = smooth(maxConcentricR + 3.0 * scH, maxConcentricR, eb.r0);
                const double shellOff = excess * shellFade * moveT;
                targetR += shellOff;
                chordR = (std::min)(targetR, chordBaseR + shellOff);
            }
            rawDelta = enforceCorneaSafeArc(mesh.p[size_t(eb.idx)], rawDelta, ec, targetR, chordR,
                                            V{eb.fwdX, 0.0, eb.fwdZ});
            outDeltas[size_t(eb.idx)] += rawDelta;
        }
    }
}

inline vector<V> evalEyeMorphFromBasis(const Mesh& mesh, const FaceExpressionParams& fp,
                                       const vector<EyeBasis>& eyeL, const vector<EyeBasis>& eyeR,
                                       const vector<size_t>* facesL, const vector<size_t>* facesR,
                                       const vector<Edge>* edgesL, const vector<Edge>* edgesR,
                                       int sideMask,
                                       double upperDropFrac, double lowerLiftFrac,
                                       double outerLiftMm, double innerLiftMm, double smileArchMm,
                                       double extraSafeMm = 0.0) {
    vector<V> d(size_t(mesh.num()), V{});
    const double scH = scaleH(fp.headHeightMm);
    const double effCorneaR = effectiveCorneaRadiusMm(fp);
    const double edgeSafeR  = effCorneaR + (std::max)(0.42 * scH, extraSafeMm + 0.42 * scH);
    const double edgeChordR = effCorneaR + (std::max)(0.16 * scH, extraSafeMm + 0.16 * scH);
    static const vector<Edge> kEmptyEdges{};
    if (sideMask & 1) {
        evalEyeSideBasis(mesh, fp, eyeL, fp.leftEyeCenterMm,
                         upperDropFrac, lowerLiftFrac, outerLiftMm, innerLiftMm, smileArchMm,
                         extraSafeMm, d);
        if (facesL && !facesL->empty()) {
            enforceActiveFaceCorneaClearance(mesh, *facesL, edgesL ? *edgesL : kEmptyEdges,
                                             fp.leftEyeCenterMm, effCorneaR, edgeSafeR, edgeChordR, scH, d);
        }
    }
    if (sideMask & 2) {
        evalEyeSideBasis(mesh, fp, eyeR, fp.rightEyeCenterMm,
                         upperDropFrac, lowerLiftFrac, outerLiftMm, innerLiftMm, smileArchMm,
                         extraSafeMm, d);
        if (facesR && !facesR->empty()) {
            enforceActiveFaceCorneaClearance(mesh, *facesR, edgesR ? *edgesR : kEmptyEdges,
                                             fp.rightEyeCenterMm, effCorneaR, edgeSafeR, edgeChordR, scH, d);
        }
    }
    return d;
}

inline vector<V> combineDisjointDeltas(const vector<V>& a, const vector<V>& b) {
    const size_t n = (std::max)(a.size(), b.size());
    vector<V> out(n, V{});
    for (size_t i = 0; i < a.size(); ++i) out[i] += a[i];
    for (size_t i = 0; i < b.size(); ++i) out[i] += b[i];
    return out;
}

inline vector<V> evalMouthMorphFromBasis(int nv, const FaceExpressionParams& fp,
                                         const vector<MouthBasis>& basis,
                                         double jawOpenMm, double upperLiftMm, double widthScaleMm,
                                         double cornerLiftMm, double puckerForwardMm) {
    vector<V> d(size_t(nv), V{});
    const double scH = scaleH(fp.headHeightMm);
    const double jawS = jawOpenMm * scH;
    const double upS = upperLiftMm * scH;
    const double widthS = widthScaleMm * scH;
    const double cornerS = cornerLiftMm * scH;
    const double puckerS = puckerForwardMm * scH;

    for (const MouthBasis& mb : basis) {
        V dm{};
        dm.y = -jawS * mb.jawW + upS * mb.upW + cornerS * mb.cornerW;
        if (mb.widthW > 0.0 && std::abs(widthS) > 1e-9) {
            const double rawDx = mb.signX * widthS * mb.widthW;
            // Prevent extreme mouth narrowing from ever crossing X = 0 (zero width inversion!)
            if (rawDx * mb.signX < 0.0) {
                dm.x = -mb.signX * (std::min)(std::abs(rawDx), 0.65 * mb.adx);
            } else {
                dm.x = rawDx;
            }
        }
        dm.z = puckerS * mb.puckerW;
        d[size_t(mb.idx)] = dm;
    }
    return d;
}

inline vector<V> evalBrowMorphFromBasis(const Mesh& mesh, const FaceExpressionParams& fp,
                                        const vector<BrowBasis>& basis,
                                        double innerLiftMm, double midLiftMm,
                                        double outerLiftMm, double pinchInMm) {
    vector<V> d(size_t(mesh.num()), V{});
    const double scH = scaleH(fp.headHeightMm);
    const double inS = innerLiftMm * scH;
    const double midS = midLiftMm * scH;
    const double outS = outerLiftMm * scH;
    const double pinchS = pinchInMm * scH;
    const double effCorneaR = effectiveCorneaRadiusMm(fp);
    const double safeR = effCorneaR + (std::max)(0.05 * scH, fp.blinkClearMarginMm);
    const double minSafeR = effCorneaR + 0.20 * scH;
    const double maxConcentricR = effCorneaR + 9.5 * scH;
    const double rampDen = (std::max)(1e-4, 1.0 * scH);

    for (const BrowBasis& bb : basis) {
        const double lift = midS * (1.0 - bb.u * bb.u)
                          + (bb.u < 0.0 ? inS * (-bb.u) : outS * bb.u);
        V dm{};
        dm.y = lift * bb.w;
        // Apply lateral 0.65*absX medial clamp BEFORE cornea arc enforcement (P3-8)
        if (bb.side == 2) {
            dm.x = 0.0;
        } else {
            const double rawDx = -bb.signX * pinchS * (bb.u < 0.0 ? (-bb.u) : 0.0) * bb.w * bb.midFade;
            dm.x = (rawDx * bb.signX < 0.0)
                ? (-bb.signX * (std::min)(std::abs(rawDx), 0.65 * bb.absX))
                : rawDx;
        }
        // Protect cornea against any downward brow-region displacement (e.g., EA_brow_angry + EA_blink superposition!)
        if (dm.y < -1e-6 && bb.side != 2) {
            const V& ec = (bb.side == 0) ? fp.leftEyeCenterMm : fp.rightEyeCenterMm;
            const double dMag = std::sqrt(mag2(dm));
            const double moveT = sat(dMag / rampDen);
            const double baseR = (std::max)(minSafeR, (std::min)(bb.r0, safeR));
            double effSafeR = mix(baseR, safeR, moveT);
            double shellOff = 0.0;
            if (bb.r0 > safeR && bb.r0 < maxConcentricR + 3.0 * scH) {
                const double excess = (std::min)(bb.r0, maxConcentricR) - safeR;
                const double shellFade = smooth(maxConcentricR + 3.0 * scH, maxConcentricR, bb.r0);
                shellOff = excess * shellFade * moveT;
                effSafeR += shellOff;
            }
            const double effChordR = (std::min)(effSafeR, effCorneaR + 0.20 * scH + shellOff);
            const double bCant = rad(fp.eyeCantDeg);
            dm = enforceCorneaSafeArc(mesh.p[size_t(bb.idx)], dm, ec, effSafeR, effChordR,
                                      V{bb.signX * std::sin(bCant), 0.0, std::cos(bCant)});
            if (dm.x * bb.signX < 0.0 && std::abs(dm.x) > 0.65 * bb.absX) {
                // Clamp medial X without eroding cornea clearance by compensating strictly along +Z (P3-8)!
                dm.x = -bb.signX * 0.65 * bb.absX;
                const V rel0 = mesh.p[size_t(bb.idx)] - ec;
                V rel1 = rel0 + dm;
                const double zGate = -0.25 * effSafeR;
                if (rel1.z > zGate) {
                    const double reqZ2 = effSafeR * effSafeR - (rel1.x * rel1.x + rel1.y * rel1.y);
                    if (reqZ2 > 0.0) rel1.z = (std::max)(rel1.z, std::sqrt(reqZ2));
                }
                const V dNow = rel1 - rel0;
                const double d2 = mag2(dNow);
                if (d2 > 1e-18) {
                    const double a0 = dot(rel0, dNow);
                    const double wStar = std::clamp(-a0 / d2, 0.0, 1.0);
                    const V rStar = rel0 + dNow * wStar;
                    if (wStar > 1e-9 && rStar.z > zGate && mag2(rStar) < effChordR * effChordR && a0 < 0.0 && rel0.z > 1e-5) {
                        const double e0 = (std::max)(0.0, mag2(rel0) - effChordR * effChordR);
                        const double a1 = rel0.z;
                        const double alphaZero = -a0 / a1;
                        double alpha = alphaZero;
                        if (e0 > 1e-12) {
                            const double qa = a1 * a1 - e0;
                            const double qb = a0 * a1 - e0 * dNow.z;
                            const double qc = a0 * a0 - e0 * d2;
                            if (qc > 0.0) {
                                const double den = -qb + std::sqrt((std::max)(0.0, qb * qb - qa * qc));
                                alpha = (den > 1e-12) ? std::clamp(qc / den, 0.0, alphaZero) : alphaZero;
                            } else {
                                alpha = 0.0;
                            }
                        }
                        rel1.z += alpha;
                    }
                }
                dm = rel1 - rel0;
            }
        }
        d[size_t(bb.idx)] = dm;
    }
    return d;
}

// Closest-point barycentric coordinates on triangle (a, b, c) for exact Face -> Brows_Lashes surface wrap.
inline double closestTriBary(V p, V a, V b, V c, double& uOut, double& vOut) {
    const V ab = b - a;
    const V ac = c - a;
    const V ap = p - a;
    const double d1 = dot(ab, ap);
    const double d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { uOut = 0.0; vOut = 0.0; return mag2(ap); }
    const V bp = p - b;
    const double d3 = dot(ab, bp);
    const double d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { uOut = 1.0; vOut = 0.0; return mag2(bp); }
    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        const double denom = d1 - d3;
        const double v = (denom > 1e-18) ? (d1 / denom) : 0.0;
        uOut = v; vOut = 0.0;
        return mag2(p - (a + ab * v));
    }
    const V cp = p - c;
    const double d5 = dot(ab, cp);
    const double d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { uOut = 0.0; vOut = 1.0; return mag2(cp); }
    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        const double denom = d2 - d6;
        const double w = (denom > 1e-18) ? (d2 / denom) : 0.0;
        uOut = 0.0; vOut = w;
        return mag2(p - (a + ac * w));
    }
    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const double denom = (d4 - d3) + (d5 - d6);
        const double w = (denom > 1e-18) ? ((d4 - d3) / denom) : 0.0;
        uOut = 1.0 - w; vOut = w;
        return mag2(p - (b + (c - b) * w));
    }
    const double sum = va + vb + vc;
    if (sum <= 1e-18) { uOut = 0.0; vOut = 0.0; return mag2(ap); }
    const double invSum = 1.0 / sum;
    uOut = vb * invSum;
    vOut = vc * invSum;
    return mag2(p - (a + ab * uOut + ac * vOut));
}

struct LashFaceBind {
    int    lashIdx = 0;
    int    side    = 0; // 0 = left (+X), 1 = right (-X)
    int    v0      = -1;
    int    v1      = -1;
    int    v2      = -1;
    double w0      = 0.0;
    double w1      = 0.0;
    double w2      = 0.0;
};

struct LashWrapCache {
    vector<LashFaceBind> leftBinds;
    vector<LashFaceBind> rightBinds;
    vector<EyeBasis>     fallbackEyeL;
    vector<EyeBasis>     fallbackEyeR;
};

// Bind non-brow Brows_Lashes vertices onto nearest exterior anterior Face eyelid triangles (upper->upper,
// lower->lower) so sculpted 3D eyelashes & double-lid creases ride locked to Face with ~0 mm detachment,
// falling back cleanly to analytical EyeBasis if Face has no matching exterior eyelid triangle nearby.
inline LashWrapCache buildLashWrapCache(const Mesh& face, const Mesh& bl,
                                        const FaceExpressionParams& fp,
                                        const vector<std::uint8_t>& roles) {
    LashWrapCache out;
    const double scH = scaleH(fp.headHeightMm);
    const double eyeSpanW = (std::max)(2.0 * scH, fp.eyeHalfWMm);
    const double upH = (std::max)(1.5 * scH, fp.eyeUpperHMm);
    const double loH = (std::max)(1.2 * scH, fp.eyeLowerHMm);
    const double cantRad = rad(fp.eyeCantDeg);
    const double wrapRad = rad(std::clamp(fp.outerCanthusWrapDeg, 0.0, 24.0));
    const double sinTilt = std::sin(rad(fp.eyeTiltDeg));
    const double maxBindD2 = sq(8.0 * scH);

    struct SurfTri {
        int a, b, c;
        V pa, pb, pc;
        double minX, maxX, minY, maxY;
    };
    // OPT-12: Lightweight 16x16 CSR 2D spatial grid over upTris/loTris with expanding Chebyshev ring search
    struct TriGrid2D {
        enum : int { kN = 16, kCells = kN * kN };
        vector<SurfTri> tris;
        vector<int>     cellOff;
        vector<int>     cellIdx;
        double          gMinX = 0.0, gMaxX = 0.0, gMinY = 0.0, gMaxY = 0.0;
        double          invX = 1.0, invY = 1.0;

        static int toCell(double val, double gMin, double inv) {
            const double scaled = (val - gMin) * inv;
            if (!std::isfinite(scaled) || scaled <= 0.0) return 0;
            if (scaled >= double(kN - 1)) return kN - 1;
            return std::clamp(int(scaled), 0, kN - 1);
        }

        void build() {
            if (tris.empty()) return;
            gMinX = 1e30; gMaxX = -1e30; gMinY = 1e30; gMaxY = -1e30;
            for (const SurfTri& t : tris) {
                if (std::isfinite(t.minX)) gMinX = (std::min)(gMinX, t.minX);
                if (std::isfinite(t.maxX)) gMaxX = (std::max)(gMaxX, t.maxX);
                if (std::isfinite(t.minY)) gMinY = (std::min)(gMinY, t.minY);
                if (std::isfinite(t.maxY)) gMaxY = (std::max)(gMaxY, t.maxY);
            }
            if (gMinX > gMaxX) { gMinX = 0.0; gMaxX = 0.0; }
            if (gMinY > gMaxY) { gMinY = 0.0; gMaxY = 0.0; }
            invX = double(kN) / (std::max)(1e-3, gMaxX - gMinX);
            invY = double(kN) / (std::max)(1e-3, gMaxY - gMinY);
            cellOff.assign(size_t(kCells + 1), 0);
            for (const SurfTri& t : tris) {
                const int ix0 = toCell(t.minX, gMinX, invX);
                const int ix1 = toCell(t.maxX, gMinX, invX);
                const int iy0 = toCell(t.minY, gMinY, invY);
                const int iy1 = toCell(t.maxY, gMinY, invY);
                for (int cy = iy0; cy <= iy1; ++cy) {
                    const size_t row = size_t(cy) * size_t(kN);
                    for (int cx = ix0; cx <= ix1; ++cx) cellOff[row + size_t(cx) + 1]++;
                }
            }
            for (int c = 1; c <= kCells; ++c) cellOff[size_t(c)] += cellOff[size_t(c - 1)];
            cellIdx.resize(size_t(cellOff[size_t(kCells)]));
            vector<int> wr(cellOff.begin(), cellOff.begin() + kCells);
            for (int ti = 0; ti < int(tris.size()); ++ti) {
                const SurfTri& t = tris[size_t(ti)];
                const int ix0 = toCell(t.minX, gMinX, invX);
                const int ix1 = toCell(t.maxX, gMinX, invX);
                const int iy0 = toCell(t.minY, gMinY, invY);
                const int iy1 = toCell(t.maxY, gMinY, invY);
                for (int cy = iy0; cy <= iy1; ++cy) {
                    const size_t row = size_t(cy) * size_t(kN);
                    for (int cx = ix0; cx <= ix1; ++cx) {
                        cellIdx[size_t(wr[row + size_t(cx)]++)] = ti;
                    }
                }
            }
        }

        double queryNearest(const V& p, double maxD2, vector<int>& stamp, int curStamp, LashFaceBind& bind) const {
            if (tris.empty()) return maxD2;
            double bestD2 = maxD2;
            const int cx0 = toCell(p.x, gMinX, invX);
            const int cy0 = toCell(p.y, gMinY, invY);
            auto evalCell = [&](int cx, int cy) {
                const size_t cid = size_t(cy) * size_t(kN) + size_t(cx);
                const int beg = cellOff[cid];
                const int end = cellOff[cid + 1];
                for (int k = beg; k < end; ++k) {
                    const int ti = cellIdx[size_t(k)];
                    if (stamp[size_t(ti)] == curStamp) continue;
                    stamp[size_t(ti)] = curStamp;
                    const SurfTri& tr = tris[size_t(ti)];
                    const double dx = (p.x < tr.minX) ? (tr.minX - p.x) : ((p.x > tr.maxX) ? (p.x - tr.maxX) : 0.0);
                    const double dy = (p.y < tr.minY) ? (tr.minY - p.y) : ((p.y > tr.maxY) ? (p.y - tr.maxY) : 0.0);
                    if (dx * dx + dy * dy >= bestD2) continue;
                    double bu = 0.0, bv = 0.0;
                    const double d2 = closestTriBary(p, tr.pa, tr.pb, tr.pc, bu, bv);
                    if (d2 < bestD2) {
                        bestD2 = d2;
                        bind.v0 = tr.a; bind.v1 = tr.b; bind.v2 = tr.c;
                        bind.w0 = 1.0 - bu - bv; bind.w1 = bu; bind.w2 = bv;
                    }
                }
            };

            for (int ring = 0; ring < kN; ++ring) {
                const double r = std::sqrt((std::max)(0.0, bestD2));
                const int rx0 = toCell(p.x - r, gMinX, invX);
                const int rx1 = toCell(p.x + r, gMinX, invX);
                const int ry0 = toCell(p.y - r, gMinY, invY);
                const int ry1 = toCell(p.y + r, gMinY, invY);
                if (ring == 0) {
                    if (cx0 >= rx0 && cx0 <= rx1 && cy0 >= ry0 && cy0 <= ry1) evalCell(cx0, cy0);
                    continue;
                }
                const int lx = cx0 - ring, hx = cx0 + ring;
                const int ly = cy0 - ring, hy = cy0 + ring;
                if (hx < rx0 || lx > rx1 || hy < ry0 || ly > ry1) break;
                bool anyInBox = false;
                if (ly >= ry0 && ly <= ry1) {
                    const int xA = (std::max)(lx, rx0), xB = (std::min)(hx, rx1);
                    for (int cx = xA; cx <= xB; ++cx) { evalCell(cx, ly); anyInBox = true; }
                }
                if (hy >= ry0 && hy <= ry1) {
                    const int xA = (std::max)(lx, rx0), xB = (std::min)(hx, rx1);
                    for (int cx = xA; cx <= xB; ++cx) { evalCell(cx, hy); anyInBox = true; }
                }
                if (lx >= rx0 && lx <= rx1) {
                    const int yA = (std::max)(ly + 1, ry0), yB = (std::min)(hy - 1, ry1);
                    for (int cy = yA; cy <= yB; ++cy) { evalCell(lx, cy); anyInBox = true; }
                }
                if (hx >= rx0 && hx <= rx1) {
                    const int yA = (std::max)(ly + 1, ry0), yB = (std::min)(hy - 1, ry1);
                    for (int cy = yA; cy <= yB; ++cy) { evalCell(hx, cy); anyInBox = true; }
                }
                if (!anyInBox && lx <= rx0 && hx >= rx1 && ly <= ry0 && hy >= ry1) break;
            }
            return bestD2;
        }
    };

    TriGrid2D upGrid[2], loGrid[2];
    auto pushTri = [](vector<SurfTri>& dst, int a, int b, int c, const V& pa, const V& pb, const V& pc) {
        dst.push_back({
            a, b, c, pa, pb, pc,
            (std::min)({pa.x, pb.x, pc.x}), (std::max)({pa.x, pb.x, pc.x}),
            (std::min)({pa.y, pb.y, pc.y}), (std::max)({pa.y, pb.y, pc.y})
        });
    };
    const int fnv = face.num();
    if (fnv > 0 && !face.faces.empty()) {
        for (const Quad& fc : face.faces) {
            if (fc[0] < 0 || fc[0] >= fnv || fc[1] < 0 || fc[1] >= fnv ||
                fc[2] < 0 || fc[2] >= fnv || fc[3] < 0 || fc[3] >= fnv) continue;
            const V& p0 = face.p[size_t(fc[0])];
            const V& p1 = face.p[size_t(fc[1])];
            const V& p2 = face.p[size_t(fc[2])];
            const V& p3 = face.p[size_t(fc[3])];
            const V ctr = (p0 + p1 + p2 + p3) * 0.25;
            if (std::abs(ctr.x) <= 1.0 * scH) continue;
            const int s = (ctr.x >= 0.0) ? 0 : 1;
            const double signX = (s == 0) ? 1.0 : -1.0;
            const V& ec = (s == 0) ? fp.leftEyeCenterMm : fp.rightEyeCenterMm;
            double locX = 0.0, locZ = 0.0, effC = cantRad;
            projectCantedOrbit(ctr, ec, signX, eyeSpanW, cantRad, wrapRad, locX, locZ, effC);
            if (locZ < fp.eyeballRadiusMm * 0.35 || std::abs(locX) > eyeSpanW * 1.95) continue;
            const double uLat = std::clamp(locX / eyeSpanW, -1.0, 1.0);
            const double dyRel = (ctr.y - ec.y) - uLat * eyeSpanW * sinTilt;
            if (dyRel < -(loH + 10.0 * scH) || dyRel > (upH + 12.0 * scH)) continue;

            // Exact subdiv.hpp::triangles() shortest / non-fold useBD diagonal split (P2-14)
            const V nBD0 = cross(p1 - p0, p3 - p0);
            const V nBD1 = cross(p2 - p1, p3 - p1);
            const V nAC0 = cross(p1 - p0, p2 - p0);
            const V nAC1 = cross(p2 - p0, p3 - p0);
            bool useBD = mag2(p1 - p3) < mag2(p2 - p0);
            const double dotBD = dot(nBD0, nBD1);
            const double dotAC = dot(nAC0, nAC1);
            const double minBD = (std::min)(mag2(nBD0), mag2(nBD1));
            const double minAC = (std::min)(mag2(nAC0), mag2(nAC1));
            if (useBD && ((dotBD < 0.0 && dotAC >= 0.0) || (minBD < 1e-18 && minAC >= 1e-18 && dotAC >= 0.0))) useBD = false;
            else if (!useBD && ((dotAC < 0.0 && dotBD >= 0.0) || (minAC < 1e-18 && minBD >= 1e-18 && dotBD >= 0.0))) useBD = true;

            // Require front-facing exterior eyelid/cheek triangles (reject internal blind vault back faces!)
            const V fwd{signX * std::sin(effC), 0.0, std::cos(effC)};
            const V nAvg = useBD ? (nBD0 + nBD1) : (nAC0 + nAC1);
            if (dot(nAvg, fwd) <= 0.0) continue;

            auto& dst = (dyRel >= 0.0) ? upGrid[s].tris : loGrid[s].tris;
            if (useBD) {
                pushTri(dst, fc[0], fc[1], fc[3], p0, p1, p3);
                pushTri(dst, fc[1], fc[2], fc[3], p1, p2, p3);
            } else {
                pushTri(dst, fc[0], fc[1], fc[2], p0, p1, p2);
                pushTri(dst, fc[0], fc[2], fc[3], p0, p2, p3);
            }
        }
    }
    size_t maxPoolSize = 0;
    for (int s = 0; s < 2; ++s) {
        upGrid[s].build();
        loGrid[s].build();
        maxPoolSize = (std::max)(maxPoolSize, upGrid[s].tris.size());
        maxPoolSize = (std::max)(maxPoolSize, loGrid[s].tris.size());
    }
    vector<int> triStamp(maxPoolSize, 0);
    int curStamp = 0;

    vector<EyeBasis> allFallbackL, allFallbackR;
    const int bnv = bl.num();
    vector<std::uint8_t> isBound(size_t(bnv), 0);
    for (int i = 0; i < bnv; ++i) {
        const std::uint8_t role = (size_t(i) < roles.size()) ? roles[size_t(i)] : RoleAuto;
        if (role == RoleBrow) continue;
        const V& p = bl.p[size_t(i)];
        if (std::abs(p.x) <= 1.5 * scH) continue;
        const int s = (p.x >= 0.0) ? 0 : 1;
        const double signX = (s == 0) ? 1.0 : -1.0;
        const V& ec = (s == 0) ? fp.leftEyeCenterMm : fp.rightEyeCenterMm;
        double locX = 0.0, locZ = 0.0, effC = cantRad;
        projectCantedOrbit(p, ec, signX, eyeSpanW, cantRad, wrapRad, locX, locZ, effC);
        const double uLat = std::clamp(locX / eyeSpanW, -1.0, 1.0);
        const double dyRel = (p.y - ec.y) - uLat * eyeSpanW * sinTilt;

        LashFaceBind bind;
        bind.lashIdx = i;
        bind.side = s;
        if (role == RoleAuto && uLat > 0.60 && dyRel < 0.0 && dyRel > -loH * 0.45) {
            // P2-10: For ungrouped RoleAuto vertices in the outer-canthus droop band, query BOTH upGrid
            // and loGrid and pick the closer 3D surface (with mild upper-lid bias above outer-canthus chord)
            // so drooping outer upper-lash wings never snap onto the lower eyelid!
            LashFaceBind bindUp = bind, bindLo = bind;
            double d2Up = maxBindD2, d2Lo = maxBindD2;
            if (!upGrid[s].tris.empty()) {
                ++curStamp;
                d2Up = upGrid[s].queryNearest(p, maxBindD2, triStamp, curStamp, bindUp);
            }
            if (!loGrid[s].tris.empty()) {
                ++curStamp;
                d2Lo = loGrid[s].queryNearest(p, maxBindD2, triStamp, curStamp, bindLo);
            }
            if (bindUp.v0 >= 0 && bindLo.v0 >= 0) {
                const double outerChordY = -loH * 0.22 * smooth(0.60, 1.0, uLat);
                const double upBias2 = (dyRel >= outerChordY) ? 0.72 : 1.0;
                bind = (d2Up * upBias2 <= d2Lo) ? bindUp : bindLo;
            } else if (bindUp.v0 >= 0) {
                bind = bindUp;
            } else if (bindLo.v0 >= 0) {
                bind = bindLo;
            }
        } else {
            bool wantUpper = (dyRel >= 0.0);
            if (((role & (RoleUpperLash | RoleDoubleLid)) != 0) && !(role & RoleLowerLash)) wantUpper = true;
            else if ((role & RoleLowerLash) && !(role & (RoleUpperLash | RoleDoubleLid))) wantUpper = false;

            const TriGrid2D& grid = wantUpper ? upGrid[s] : loGrid[s];
            if (!grid.tris.empty()) {
                ++curStamp;
                grid.queryNearest(p, maxBindD2, triStamp, curStamp, bind);
            }
        }
        if (bind.v0 >= 0) {
            isBound[size_t(i)] = 1;
            if (s == 0) out.leftBinds.push_back(bind);
            else out.rightBinds.push_back(bind);
        }
    }

    // Build analytical fallback basis only for any unbound non-brow vertices (e.g. empty/distant Face)
    bool anyUnbound = false;
    for (int i = 0; i < bnv; ++i) {
        const std::uint8_t role = (size_t(i) < roles.size()) ? roles[size_t(i)] : RoleAuto;
        if (role != RoleBrow && !isBound[size_t(i)]) { anyUnbound = true; break; }
    }
    if (anyUnbound) {
        buildEyeBasisInto(bl, fp, 3, &roles, allFallbackL, allFallbackR);
        for (const EyeBasis& eb : allFallbackL) if (!isBound[size_t(eb.idx)]) out.fallbackEyeL.push_back(eb);
        for (const EyeBasis& eb : allFallbackR) if (!isBound[size_t(eb.idx)]) out.fallbackEyeR.push_back(eb);
    }
    return out;
}

inline vector<V> evalLashWrappedMorph(const Mesh& bl, const FaceExpressionParams& fp,
                                      const LashWrapCache& wrap,
                                      const vector<V>& faceDelta,
                                      int sideMask,
                                      double upperDropFrac, double lowerLiftFrac,
                                      double outerLiftMm, double innerLiftMm, double smileArchMm) {
    vector<V> d(size_t(bl.num()), V{});
    const double scH = scaleH(fp.headHeightMm);
    const double effCorneaR = effectiveCorneaRadiusMm(fp);
    const double safeR = effCorneaR + (std::max)(0.05 * scH, fp.blinkClearMarginMm);
    const double chordR = effCorneaR + 0.14 * scH;
    const int fnv = int(faceDelta.size());

    const double cantRad = rad(fp.eyeCantDeg);
    auto applySide = [&](const vector<LashFaceBind>& binds, const vector<EyeBasis>& fb, V ec, double signX) {
        const V fwdHint{signX * std::sin(cantRad), 0.0, std::cos(cantRad)};
        for (const LashFaceBind& b : binds) {
            if (b.v0 < 0 || b.v0 >= fnv || b.v1 < 0 || b.v1 >= fnv || b.v2 < 0 || b.v2 >= fnv) continue;
            V dl = faceDelta[size_t(b.v0)] * b.w0
                 + faceDelta[size_t(b.v1)] * b.w1
                 + faceDelta[size_t(b.v2)] * b.w2;
            if (mag2(dl) > 1e-12) {
                dl = enforceCorneaSafeArc(bl.p[size_t(b.lashIdx)], dl, ec, safeR, chordR, fwdHint);
                d[size_t(b.lashIdx)] = dl;
            }
        }
        if (!fb.empty()) {
            evalEyeSideBasis(bl, fp, fb, ec,
                             upperDropFrac, lowerLiftFrac, outerLiftMm, innerLiftMm, smileArchMm, 0.0, d);
        }
    };
    if (sideMask & 1) applySide(wrap.leftBinds, wrap.fallbackEyeL, fp.leftEyeCenterMm, +1.0);
    if (sideMask & 2) applySide(wrap.rightBinds, wrap.fallbackEyeR, fp.rightEyeCenterMm, -1.0);
    return d;
}

// Precomputed MouthInner lower-arch/tongue weights (OPT-14 + P2-12): evaluated once across all 10 mouth specs!
struct MouthInnerWeight {
    int    idx    = 0;
    double loMask = 0.0;
};

inline vector<MouthInnerWeight> buildMouthInnerWeights(const Mesh& mouthInner, const FaceExpressionParams& fp) {
    vector<MouthInnerWeight> out;
    const int nv = mouthInner.num();
    if (nv <= 0) return out;
    const double scH = scaleH(fp.headHeightMm);
    const double mouthY = fp.chinYMm + fp.headHeightMm * fp.mouthHeightFrac;
    const double hiCut = 0.25 * scH;
    const double invSpan = 1.0 / (std::max)(1e-4, 1.0 * scH);
    const NeckGuardEval neckEval = NeckGuardEval::build(fp);
    out.reserve(size_t(nv));
    for (int i = 0; i < nv; ++i) {
        const V& p = mouthInner.p[size_t(i)];
        const double dy = p.y - mouthY;
        if (dy > hiCut) continue;
        const double neckGuard = neckEval.eval(p);
        if (neckGuard <= 1e-6) continue;
        const double loMask = sat((hiCut - dy) * invSpan) * neckGuard;
        if (loMask > 1e-6) out.push_back({i, loMask});
    }
    return out;
}

inline vector<V> evalMouthInnerMorphFromWeights(int nv, const FaceExpressionParams& fp,
                                                const vector<MouthInnerWeight>& weights,
                                                double jawOpenMm) {
    vector<V> d(size_t((std::max)(0, nv)), V{});
    const double scH = scaleH(fp.headHeightMm);
    if (std::abs(jawOpenMm) <= 1e-6 || nv <= 0 || weights.empty()) return d;
    const double dropY = -0.78 * jawOpenMm * scH;
    const double backZ = -0.15 * jawOpenMm * scH;
    for (const MouthInnerWeight& w : weights) {
        d[size_t(w.idx)] = V{0.0, dropY * w.loMask, backZ * w.loMask};
    }
    return d;
}

// Lower dental arch + tongue jaw-opening morph for MouthInner (upper teeth stay strictly fixed!).
inline vector<V> evalMouthInnerMorph(const Mesh& mouthInner, const FaceExpressionParams& fp,
                                     double jawOpenMm) {
    const auto weights = buildMouthInnerWeights(mouthInner, fp);
    return evalMouthInnerMorphFromWeights(mouthInner.num(), fp, weights, jawOpenMm);
}

inline vector<V> makeEyeMorph(const Mesh& face, const FaceExpressionParams& fp,
                              int sideMask, // 1=left(+X), 2=right(-X), 3=both
                              double upperDropFrac, double lowerLiftFrac,
                              double outerLiftMm, double innerLiftMm, double smileArchMm) {
    vector<EyeBasis> eyeL, eyeR;
    buildEyeBasisInto(face, fp, sideMask, nullptr, eyeL, eyeR);
    vector<size_t> facesL, facesR;
    vector<Edge> edgesL, edgesR;
    if (sideMask & 1) collectActiveSideFaces(face, fp, eyeL, +1.0, facesL, &edgesL);
    if (sideMask & 2) collectActiveSideFaces(face, fp, eyeR, -1.0, facesR, &edgesR);
    return evalEyeMorphFromBasis(face, fp, eyeL, eyeR, &facesL, &facesR, &edgesL, &edgesR, sideMask,
                                 upperDropFrac, lowerLiftFrac, outerLiftMm, innerLiftMm, smileArchMm, 0.0);
}

inline vector<V> makeMouthMorph(const Mesh& face, const FaceExpressionParams& fp,
                                double jawOpenMm, double upperLiftMm, double widthScaleMm,
                                double cornerLiftMm, double puckerForwardMm) {
    vector<MouthBasis> mouth;
    buildMouthBasisInto(face, fp, mouth);
    return evalMouthMorphFromBasis(face.num(), fp, mouth,
                                   jawOpenMm, upperLiftMm, widthScaleMm, cornerLiftMm, puckerForwardMm);
}

inline vector<V> makeBrowMorph(const Mesh& face, const FaceExpressionParams& fp,
                               double innerLiftMm, double midLiftMm, double outerLiftMm, double pinchInMm) {
    vector<BrowBasis> brow;
    buildBrowBasisInto(face, fp, true, nullptr, brow);
    return evalBrowMorphFromBasis(face, fp, brow, innerLiftMm, midLiftMm, outerLiftMm, pinchInMm);
}

} // namespace detail

template <class HeadParamsT, class HeadPackT>
inline FaceExpressionParams fromHeadParams(const HeadParamsT& hp, const HeadPackT& pack,
                                           double corneaBulgeMm = -1.0) {
    const double scH = detail::scaleH(hp.headHeight);
    FaceExpressionParams fp;
    fp.leftEyeCenterMm    = pack.leftEyeCenter;
    fp.rightEyeCenterMm   = pack.rightEyeCenter;
    fp.noseTipMm          = pack.noseTip;
    fp.chinApexMm         = pack.chinApex;
    if constexpr (detail::has_chinY<HeadParamsT>::value) {
        fp.chinYMm = hp.chinY;
    } else {
        fp.chinYMm = pack.chinApex.y;
    }
    fp.headHeightMm       = hp.headHeight;
    fp.eyeHalfWMm         = hp.eyeHalfW;
    fp.eyeUpperHMm        = hp.eyeUpperH;
    fp.eyeLowerHMm        = hp.eyeLowerH;
    fp.eyeballRadiusMm    = hp.eyeballRadius;
    fp.corneaBulgeMm      = (corneaBulgeMm >= 0.0) ? (std::max)(0.25 * scH, corneaBulgeMm) : (0.80 * scH);
    fp.maxCorneaRadiusMm  = -1.0; // Use eyeballRadiusMm + corneaBulgeMm unless overridden by EyePack overload
    fp.blinkClearMarginMm = 0.55 * scH;
    fp.mouthHalfWMm       = hp.mouthHalfW;
    const auto mouthBounds = detail::resolveMouthRowBounds(hp);
    fp.mouthHeightFrac    = mouthBounds.effMouthFrac;
    if constexpr (detail::has_mouthSmileMm<HeadParamsT>::value) {
        if (std::isfinite(hp.mouthSmileMm)) fp.mouthSmileMm = hp.mouthSmileMm;
    }
    fp.effOralCornerLiftMm = detail::resolveEffOralCornerLiftMm(hp, mouthBounds);
    fp.browOffsetYMm      = hp.browOffsetYMm;
    if constexpr (detail::has_eyeTiltDeg<HeadParamsT>::value) {
        fp.eyeTiltDeg = hp.eyeTiltDeg;
    }
    if constexpr (detail::has_eyeCantDeg<HeadParamsT>::value) {
        fp.eyeCantDeg = hp.eyeCantDeg;
    }
    if constexpr (detail::has_outerCanthusWrapDeg<HeadParamsT>::value) {
        fp.outerCanthusWrapDeg = hp.outerCanthusWrapDeg;
    }

    bool foundNeckLoopY = false;
    if constexpr (detail::has_neckBottomLoop<HeadPackT>::value && detail::has_face<HeadPackT>::value) {
        if (!pack.neckBottomLoop.empty()) {
            double maxNeckY = -std::numeric_limits<double>::infinity();
            const int nv = pack.face.num();
            fp.neckBottomPts.reserve(pack.neckBottomLoop.size());
            for (int vi : pack.neckBottomLoop) {
                if (vi >= 0 && vi < nv) {
                    const V& np = pack.face.p[size_t(vi)];
                    if (std::isfinite(np.x) && std::isfinite(np.y) && std::isfinite(np.z)) {
                        maxNeckY = (std::max)(maxNeckY, np.y);
                        fp.neckBottomPts.push_back(np);
                        foundNeckLoopY = true;
                    }
                }
            }
            if (foundNeckLoopY) fp.neckBottomYMm = maxNeckY;
        }
    }
    if (!foundNeckLoopY) {
        if constexpr (detail::has_neckBottomY<HeadParamsT>::value) {
            if (std::isfinite(hp.neckBottomY)) fp.neckBottomYMm = hp.neckBottomY;
        }
    }
    return fp;
}

template <class HeadParamsT, class HeadPackT, class EyePackT,
          std::enable_if_t<!std::is_arithmetic_v<EyePackT>, int> = 0>
inline FaceExpressionParams fromHeadParams(const HeadParamsT& hp, const HeadPackT& headPack,
                                           const EyePackT& eyePack) {
    FaceExpressionParams fp = fromHeadParams(hp, headPack);
    double maxEyeR = -1.0;
    if constexpr (detail::has_maxCorneaRadiusMm<EyePackT>::value) {
        if (std::isfinite(eyePack.maxCorneaRadiusMm) && eyePack.maxCorneaRadiusMm > 0.0) {
            maxEyeR = (std::max)(maxEyeR, eyePack.maxCorneaRadiusMm);
        }
    }
    // P1-16: Also respect EyePack::maxEyeOverlayRadiusMm so Face & Brows_Lashes clear Eye_Shadow cleanly!
    if constexpr (detail::has_maxEyeOverlayRadiusMm<EyePackT>::value) {
        if (std::isfinite(eyePack.maxEyeOverlayRadiusMm) && eyePack.maxEyeOverlayRadiusMm > 0.0) {
            maxEyeR = (std::max)(maxEyeR, eyePack.maxEyeOverlayRadiusMm);
        }
    }
    if (maxEyeR > 0.0) {
        fp.maxCorneaRadiusMm = maxEyeR;
    }
    return fp;
}

inline ExpressionPack buildDefaultExpressions(const Mesh& face, const FaceExpressionParams& fp,
                                              const Mesh* browsLashes,
                                              const Mesh* brows = nullptr,
                                              const Mesh* mouthInner = nullptr,
                                              bool includeLookPresets = false) {
    ExpressionPack pack;
    const double scH = detail::scaleH(fp.headHeightMm);
    pack.lookAtOffsetFromHeadM = V{0.0, 0.06 * scH, 0.0};
    pack.faceMorphs.reserve(26);

    // Single-pass active-ROI pre-filtering & cached basis evaluation on Face (OPT-8 + OPT-13)
    const detail::FaceBasisCache fCache = detail::buildFaceBasisCache(face, fp);

    auto addFace = [&](const char* name, vector<V> deltas) {
        pack.faceMorphs.push_back(MorphTarget{name, std::move(deltas)});
    };

    // 11 Eye morphs on Face (EA_blink == EA_blink_L + EA_blink_R, EA_blink_smile == _L + _R bit-identically!)
    vector<V> fBlinkL = detail::evalEyeMorphFromBasis(face, fp, fCache.eyeL, fCache.eyeR, &fCache.eyeFacesL, &fCache.eyeFacesR, &fCache.eyeEdgesL, &fCache.eyeEdgesR, 1, 0.995, 0.995,  0.0,  0.0,  0.0);
    vector<V> fBlinkR = detail::evalEyeMorphFromBasis(face, fp, fCache.eyeL, fCache.eyeR, &fCache.eyeFacesL, &fCache.eyeFacesR, &fCache.eyeEdgesL, &fCache.eyeEdgesR, 2, 0.995, 0.995,  0.0,  0.0,  0.0);
    vector<V> fBlink  = detail::combineDisjointDeltas(fBlinkL, fBlinkR);

    vector<V> fSmileL = detail::evalEyeMorphFromBasis(face, fp, fCache.eyeL, fCache.eyeR, &fCache.eyeFacesL, &fCache.eyeFacesR, &fCache.eyeEdgesL, &fCache.eyeEdgesR, 1, 0.995, 0.995,  1.0,  0.3,  2.6);
    vector<V> fSmileR = detail::evalEyeMorphFromBasis(face, fp, fCache.eyeL, fCache.eyeR, &fCache.eyeFacesL, &fCache.eyeFacesR, &fCache.eyeEdgesL, &fCache.eyeEdgesR, 2, 0.995, 0.995,  1.0,  0.3,  2.6);
    vector<V> fSmile  = detail::combineDisjointDeltas(fSmileL, fSmileR);

    addFace("EA_blink",         std::move(fBlink));
    addFace("EA_blink_L",       std::move(fBlinkL));
    addFace("EA_blink_R",       std::move(fBlinkR));
    addFace("EA_blink_smile",   std::move(fSmile));
    addFace("EA_blink_smile_L", std::move(fSmileL));
    addFace("EA_blink_smile_R", std::move(fSmileR));
    addFace("EA_happy_eye",     detail::evalEyeMorphFromBasis(face, fp, fCache.eyeL, fCache.eyeR, &fCache.eyeFacesL, &fCache.eyeFacesR, &fCache.eyeEdgesL, &fCache.eyeEdgesR, 3,  0.48,  0.62,  0.8,  0.2,  2.2));
    addFace("EA_angry_eye",     detail::evalEyeMorphFromBasis(face, fp, fCache.eyeL, fCache.eyeR, &fCache.eyeFacesL, &fCache.eyeFacesR, &fCache.eyeEdgesL, &fCache.eyeEdgesR, 3,  0.34,  0.22,  1.4, -2.4, -0.4));
    addFace("EA_sad_eye",       detail::evalEyeMorphFromBasis(face, fp, fCache.eyeL, fCache.eyeR, &fCache.eyeFacesL, &fCache.eyeFacesR, &fCache.eyeEdgesL, &fCache.eyeEdgesR, 3,  0.24,  0.14, -2.0,  1.6,  0.2));
    addFace("EA_relaxed_eye",   detail::evalEyeMorphFromBasis(face, fp, fCache.eyeL, fCache.eyeR, &fCache.eyeFacesL, &fCache.eyeFacesR, &fCache.eyeEdgesL, &fCache.eyeEdgesR, 3,  0.46,  0.18, -0.5, -0.2,  0.6));
    addFace("EA_surprised_eye", detail::evalEyeMorphFromBasis(face, fp, fCache.eyeL, fCache.eyeR, &fCache.eyeFacesL, &fCache.eyeFacesR, &fCache.eyeEdgesL, &fCache.eyeEdgesR, 3, -0.26, -0.18,  0.6,  0.4,  0.3));

    struct MouthSpec { const char* name; double jaw, up, width, corner, pucker; };
    constexpr std::array<MouthSpec, 10> kMouthSpecs{{
        {"EA_aa",              11.5,  1.4, -0.8,  0.0,  0.4},
        {"EA_ih",               4.2,  1.0,  3.8,  1.0, -0.4},
        {"EA_ou",               6.2,  0.4, -4.6, -0.4,  3.2},
        {"EA_ee",               6.8,  1.2,  4.4,  1.2, -0.2},
        {"EA_oh",               9.5,  0.8, -3.2, -0.3,  2.4},
        {"EA_happy_mouth",      3.2,  0.8,  3.0,  4.2,  0.2},
        {"EA_angry_mouth",      2.2, -0.6, -1.6, -3.4,  0.6},
        {"EA_sad_mouth",        1.4, -0.4, -1.8, -3.8, -0.2},
        {"EA_relaxed_mouth",    1.0,  0.3,  1.8,  2.4,  0.1},
        {"EA_surprised_mouth", 10.2,  1.0, -2.8, -0.5,  1.8},
    }};
    for (const auto& ms : kMouthSpecs) {
        addFace(ms.name, detail::evalMouthMorphFromBasis(face.num(), fp, fCache.mouth,
                                                         ms.jaw, ms.up, ms.width, ms.corner, ms.pucker));
    }

    struct BrowSpec { const char* name; double inLift, midLift, outLift, pinchIn; };
    constexpr std::array<BrowSpec, 5> kBrowSpecs{{
        {"EA_brow_happy",      1.8,  2.4,  1.2,  0.0},
        {"EA_brow_angry",     -4.2, -1.4,  2.2,  2.4},
        {"EA_brow_sad",        3.6,  1.2, -2.6,  1.2},
        {"EA_brow_relaxed",    0.8,  1.0, -0.4,  0.0},
        {"EA_brow_surprised",  4.2,  4.8,  3.0, -0.8},
    }};
    for (const auto& bs : kBrowSpecs) {
        addFace(bs.name, detail::evalBrowMorphFromBasis(face, fp, fCache.brow,
                                                        bs.inLift, bs.midLift, bs.outLift, bs.pinchIn));
    }

    // Optional synchronized active non-zero eye/brow morphs on Brows_Lashes (P1-14 + OPT-4:
    // omit the 10 guaranteed-zero mouth targets and prune any all-zero targets!)
    if (browsLashes != nullptr && browsLashes->num() > 0) {
        const Mesh& bl = *browsLashes;
        const auto roles = detail::classifyBrowsLashesRoles(bl, fp);
        const detail::LashWrapCache lashWrap = detail::buildLashWrapCache(face, bl, fp, roles);
        vector<detail::BrowBasis> blBrow;
        detail::buildBrowBasisInto(bl, fp, false, &roles, blBrow);

        pack.browsLashesMorphs.reserve(16);
        auto addBL = [&](const char* name, vector<V> deltas) {
            if (detail::hasNonZeroDelta(deltas)) {
                pack.browsLashesMorphs.push_back(MorphTarget{name, std::move(deltas)});
            }
        };

        // Indices in pack.faceMorphs match kRequired26EaMorphs order (0..10 are the 11 eye morphs)
        vector<V> blBlinkL = detail::evalLashWrappedMorph(bl, fp, lashWrap, pack.faceMorphs[1].deltaPosMm, 1, 0.995, 0.995,  0.0,  0.0,  0.0);
        vector<V> blBlinkR = detail::evalLashWrappedMorph(bl, fp, lashWrap, pack.faceMorphs[2].deltaPosMm, 2, 0.995, 0.995,  0.0,  0.0,  0.0);
        vector<V> blBlink  = detail::combineDisjointDeltas(blBlinkL, blBlinkR);

        vector<V> blSmileL = detail::evalLashWrappedMorph(bl, fp, lashWrap, pack.faceMorphs[4].deltaPosMm, 1, 0.995, 0.995,  1.0,  0.3,  2.6);
        vector<V> blSmileR = detail::evalLashWrappedMorph(bl, fp, lashWrap, pack.faceMorphs[5].deltaPosMm, 2, 0.995, 0.995,  1.0,  0.3,  2.6);
        vector<V> blSmile  = detail::combineDisjointDeltas(blSmileL, blSmileR);

        addBL("EA_blink",         std::move(blBlink));
        addBL("EA_blink_L",       std::move(blBlinkL));
        addBL("EA_blink_R",       std::move(blBlinkR));
        addBL("EA_blink_smile",   std::move(blSmile));
        addBL("EA_blink_smile_L", std::move(blSmileL));
        addBL("EA_blink_smile_R", std::move(blSmileR));
        addBL("EA_happy_eye",     detail::evalLashWrappedMorph(bl, fp, lashWrap, pack.faceMorphs[6].deltaPosMm,  3,  0.48,  0.62,  0.8,  0.2,  2.2));
        addBL("EA_angry_eye",     detail::evalLashWrappedMorph(bl, fp, lashWrap, pack.faceMorphs[7].deltaPosMm,  3,  0.34,  0.22,  1.4, -2.4, -0.4));
        addBL("EA_sad_eye",       detail::evalLashWrappedMorph(bl, fp, lashWrap, pack.faceMorphs[8].deltaPosMm,  3,  0.24,  0.14, -2.0,  1.6,  0.2));
        addBL("EA_relaxed_eye",   detail::evalLashWrappedMorph(bl, fp, lashWrap, pack.faceMorphs[9].deltaPosMm,  3,  0.46,  0.18, -0.5, -0.2,  0.6));
        addBL("EA_surprised_eye", detail::evalLashWrappedMorph(bl, fp, lashWrap, pack.faceMorphs[10].deltaPosMm, 3, -0.26, -0.18,  0.6,  0.4,  0.3));

        for (const auto& bs : kBrowSpecs) {
            addBL(bs.name, detail::evalBrowMorphFromBasis(bl, fp, blBrow,
                                                          bs.inLift, bs.midLift, bs.outLift, bs.pinchIn));
        }
    }

    // Optional standalone Brows morphs (active non-zero EA_brow_* targets, P1-14 + OPT-4)
    if (brows != nullptr && brows->num() > 0) {
        const Mesh& br = *brows;
        vector<detail::BrowBasis> brBasis;
        detail::buildBrowBasisInto(br, fp, false, nullptr, brBasis);
        pack.browsMorphs.reserve(5);
        for (const auto& bs : kBrowSpecs) {
            vector<V> dBr = detail::evalBrowMorphFromBasis(br, fp, brBasis, bs.inLift, bs.midLift, bs.outLift, bs.pinchIn);
            if (detail::hasNonZeroDelta(dBr)) {
                pack.browsMorphs.push_back(MorphTarget{bs.name, std::move(dBr)});
            }
        }
    }

    // Optional MouthInner morphs (precomputed loMask weights OPT-14 + active non-zero pruning P1-14/OPT-4)
    if (mouthInner != nullptr && mouthInner->num() > 0) {
        const Mesh& mi = *mouthInner;
        const auto miWeights = detail::buildMouthInnerWeights(mi, fp);
        pack.mouthInnerMorphs.reserve(10);
        for (const auto& ms : kMouthSpecs) {
            vector<V> dMi = detail::evalMouthInnerMorphFromWeights(mi.num(), fp, miWeights, ms.jaw);
            if (detail::hasNonZeroDelta(dMi)) {
                pack.mouthInnerMorphs.push_back(MorphTarget{ms.name, std::move(dMi)});
            }
        }
    }

    // 14 Required VRM 1.0 Preset Expressions
    pack.expressions.push_back({"neutral",    true, {}, "none", "none", "none"});
    pack.expressions.push_back({"aa",         true, {{"EA_aa", 1.0f}}, "none", "none", "none"});
    pack.expressions.push_back({"ih",         true, {{"EA_ih", 1.0f}}, "none", "none", "none"});
    pack.expressions.push_back({"ou",         true, {{"EA_ou", 1.0f}}, "none", "none", "none"});
    pack.expressions.push_back({"ee",         true, {{"EA_ee", 1.0f}}, "none", "none", "none"});
    pack.expressions.push_back({"oh",         true, {{"EA_oh", 1.0f}}, "none", "none", "none"});
    pack.expressions.push_back({"blink",      true, {{"EA_blink",   1.0f}}, "none", "none", "none"});
    pack.expressions.push_back({"blinkLeft",  true, {{"EA_blink_L", 1.0f}}, "none", "none", "none"});
    pack.expressions.push_back({"blinkRight", true, {{"EA_blink_R", 1.0f}}, "none", "none", "none"});

    for (const char* emo : {"happy", "angry", "sad", "relaxed", "surprised"}) {
        string e(emo);
        pack.expressions.push_back({
            e, true,
            {{"EA_" + e + "_eye", 1.0f}, {"EA_" + e + "_mouth", 1.0f}, {"EA_brow_" + e, 1.0f}},
            "block", "block", "block"
        });
    }

    if (includeLookPresets) {
        for (const char* lk : {"lookUp", "lookDown", "lookLeft", "lookRight"}) {
            pack.expressions.push_back({lk, true, {}, "none", "none", "none"});
        }
    }

    // 18 Required Custom Decomposed Expressions
    pack.expressions.push_back({"blink_smile",   false, {{"EA_blink_smile",   1.0f}}, "block", "block", "none"});
    pack.expressions.push_back({"blink_smile_L", false, {{"EA_blink_smile_L", 1.0f}}, "block", "block", "none"});
    pack.expressions.push_back({"blink_smile_R", false, {{"EA_blink_smile_R", 1.0f}}, "block", "block", "none"});

    for (const char* emo : {"happy", "angry", "sad", "relaxed", "surprised"}) {
        string e(emo);
        pack.expressions.push_back({e + "_eye",   false, {{"EA_" + e + "_eye",   1.0f}}, "block", "block", "none"});
        pack.expressions.push_back({e + "_mouth", false, {{"EA_" + e + "_mouth", 1.0f}}, "none",  "none",  "block"});
        pack.expressions.push_back({"brow_" + e,  false, {{"EA_brow_" + e,       1.0f}}, "none",  "none",  "none"});
    }

    return pack;
}

inline ExpressionPack buildDefaultExpressions(const Mesh& face, const FaceExpressionParams& fp,
                                              bool includeLookPresets = false) {
    return buildDefaultExpressions(face, fp, nullptr, nullptr, nullptr, includeLookPresets);
}

} // namespace avatar::expressions_template

#endif // AVATAR_EXPRESSIONS_TEMPLATE_HPP
