#pragma once
#ifndef AVATAR_EYE_COMMON_HPP
#define AVATAR_EYE_COMMON_HPP
// Shared canonical eye aperture, lash style, freeform contour/tuft types, and exact spherical
// eyelid/lens-cap evaluators used by BOTH `head_template.hpp` and `eye_template.hpp`
// (eliminates duplicate cross-namespace definitions and guarantees bit-exact parity).

#include "subdiv.hpp"
#include <algorithm>
#include <cmath>
#include <vector>

namespace avatar::eye_common {

enum class EyeApertureShape : int {
    ClassicAlmond = 0, // Commercial anime rounded-almond upper/lower lid curve
    RoundMoe      = 1, // Plump symmetrical rounded-dome superellipse for large moe/chibi eyes
    SharpAlmond   = 2, // Pointed sharp anime cat-eye / tsurime / cool almond with pinched canthus corners
    SoftFlatTop   = 3, // Soft flat-ceiling / dreamy half-lidded / cool horizontal-upper oval
    IdolOval      = 4  // Tall bright expressive idol oval: rounded inner arch + crisp pointed outer pocket
};

enum class LashStyle : int {
    ClassicWinged         = 0,
    BoldMoeCrescent       = 1,
    DelicateNatural       = 2,
    SleekCatEye           = 3, // Razor-sharp pointed cat-eye triangular outer wing + seamless outer canthus return
    IdolGraphicArch       = 4, // Bold sculpted high-contrast idol crescent + outer wing + triangular upper accent horn
    DramaticDoubleWing    = 5, // Extended graphic fox/cat wing + wide upper spikes + center-bottom V-cluster + lower spikes
    FeatheredLayered      = 6, // Two-tier layered upper lash core + stepped upper accent band + delicate diagonal outer feathers
    CurledRealisticFringe = 7  // 3D forward-and-upward curling fanned multi-tuft upper & lower eyelash fringe
};

// Freeform additive eyelid contour control point layered cleanly onto ANY EyeApertureShape.
// Evaluated prior to exact spherical clearance projection so arbitrary concept-art eye shapes never clip eyeballs.
struct LidContourControl {
    double phiDeg   = 90.0; // Polar angle around eye (-180..+180 deg; 0=outer, 90=upper center, 180=inner, -90=lower center)
    double sigmaDeg = 28.0; // Gaussian angular influence half-width (deg; clamped [8..120])
    double dXmm     = 0.0;  // Additive local horizontal offset (+outward, -inward, mm)
    double dYmm     = 0.0;  // Additive local vertical offset (+up, -down, mm)
};

// Freeform artist-placed 3D eyelash spike / swallowtail wing / accent tuft layered onto ANY LashStyle.
struct CustomLashTuft {
    double phiDeg       = 25.0;  // Lid anchor angle (-180..+180 deg; >0 upper lid, <0 lower lid)
    double lengthMm     = 4.2;   // Sculpted tuft length (mm)
    double rootWidthMm  = 1.6;   // Root width at lid margin (mm; wide root + low tipWidthFrac = graphic triangular spike)
    double tipWidthFrac = 0.14;  // Tip width fraction relative to rootWidthMm [0.08..0.60]
    double angleDeg     = 28.0;  // Direction in XY plane (deg; 0=+outer, +90=+up, -90=-down)
    double curve        = 0.06;  // Parabolic vertical curvature [-0.35..+0.45]
    double curlOutMm    = 0.0;   // Optional +Z forward/outward 3D curl projection (mm; >0 = curled 3D lashes)
    double thickMm      = 0.50;  // Anterior-posterior blade depth (mm)
    bool   isLower      = false; // True anchors on lower rim / GroupLowerLash; false on upper rim / GroupUpperLash
    bool   anchorOnLash = true;  // True seats root flush on upper lash crest; false anchors directly on lid rim
};

namespace detail {

inline double rad(double deg) { return deg * pi / 180.0; }

inline double smooth(double a, double b, double x) {
    if (std::abs(b - a) < 1e-12) return (x >= b) ? 1.0 : 0.0;
    const double t = sat((x - a) / (b - a));
    return t * t * (3.0 - 2.0 * t);
}

} // namespace detail

// Shared effective lens-cap half-angle (accounts for outer canthus & cant wrap expansion consistently
// across head_template and eye_template!).
template <typename ParamsT>
inline double effectiveLensCapHalfAngleDeg(const ParamsT& p) {
    const double R = (std::max)(1.0, double(p.eyeballRadius));
    const double aLimbDeg = std::clamp(double(p.irisAngleDeg), 8.0, 56.0);
    const double offsetYawDeg = std::asin(std::clamp(double(p.irisOffsetXMm) / R, -0.35, 0.35)) * 180.0 / pi;
    const double outerCantSlackDeg = (std::max)(0.0, double(p.eyeCantDeg) * (1.0 - std::clamp(double(p.gazeCantFactor), 0.0, 1.0)))
                                   + std::clamp(double(p.outerCanthusWrapDeg), 0.0, 24.0)
                                   + (std::max)(0.0, offsetYawDeg);
    const double minOuterCanthusDeg = std::asin((std::min)(0.95, double(p.eyeHalfW) / R)) * 180.0 / pi
                                    + outerCantSlackDeg + 6.0;
    return std::clamp((std::max)(double(p.lensCapHalfAngleDeg), minOuterCanthusDeg), (std::max)(aLimbDeg + 14.0, 48.0), 118.0);
}

// Evaluate an outward-canted anime eyelid margin point on a sphere of EXACT radius (eyeballRadius + clearanceMm)
// around `eyePos` (with lateral sign = +1.0 for left/+X eye, -1.0 for right/-X eye).
// Pure rigid sphere rotation -> ZERO eyeball clipping, ZERO eyebag overhang, bit-exact head/eye parity!
template <typename ParamsT>
inline V evalCantLidRim(const ParamsT& p, V eyePos, double sign, double phi,
                        double clearanceMm = 0.95, double expandMm = 0.0) {
    using detail::rad;
    using detail::smooth;

    const double u = std::cos(phi); // -1 inner canthus, +1 outer canthus
    const double v = std::sin(phi); // +1 upper lid, -1 lower lid
    const double tilt = rad(p.eyeTiltDeg);
    const double cant = rad(p.eyeCantDeg);

    double lx = 0.0;
    double ly = 0.0;
    const bool isRoundMoe    = (p.eyeApertureShape == EyeApertureShape::RoundMoe);
    const bool isSharpAlmond = (p.eyeApertureShape == EyeApertureShape::SharpAlmond);
    const bool isSoftFlatTop = (p.eyeApertureShape == EyeApertureShape::SoftFlatTop);
    const bool isIdolOval    = (p.eyeApertureShape == EyeApertureShape::IdolOval);
    const double uShiftUp    = std::clamp(double(p.eyeUpperPeakShiftU), -0.35, 0.35);
    const double uShiftLo    = std::clamp(double(p.eyeLowerPeakShiftU), -0.35, 0.35);
    const double upperFull   = std::clamp(double(p.eyeUpperArchFullness), -0.45, 0.90);
    const double upperSlope  = std::clamp(double(p.eyeUpperOuterSlope), -0.45, 0.45);
    const double upperFlat   = std::clamp(
        isSoftFlatTop ? (std::max)(0.34, double(p.eyeUpperFlatness)) : double(p.eyeUpperFlatness),
        0.0, 0.65
    );
    const double lowerFlat   = std::clamp(double(p.eyeLowerFlatness), -0.25, 0.60);
    const double inSharp     = std::clamp(
        isSharpAlmond ? (std::max)(0.60, double(p.eyeInnerCornerSharpness)) : double(p.eyeInnerCornerSharpness),
        0.0, 1.0
    );
    const double outSharp    = std::clamp(
        isSharpAlmond ? (std::max)(0.75, double(p.eyeOuterCornerSharpness))
                      : (isIdolOval ? (std::max)(0.62, double(p.eyeOuterCornerSharpness)) : double(p.eyeOuterCornerSharpness)),
        0.0, 1.0
    );

    if (isRoundMoe || isSharpAlmond || isSoftFlatTop || isIdolOval) {
        double uShift = (v >= 0.0) ? uShiftUp : uShiftLo;
        if (isIdolOval && v >= 0.0 && std::abs(uShift) < 1e-6) uShift = -0.10;
        const double baseUpExp = isSharpAlmond ? 1.88 : (isSoftFlatTop ? 2.45 : (isIdolOval ? 2.18 : 2.04));
        const double pUp = (std::max)(1.35, baseUpExp + 0.65 * upperFull);
        const double pLo = (std::max)(1.35, (isSoftFlatTop ? 2.15 : 2.00) - 0.15 * (std::max)(0.0, lowerFlat));
        const double pExp = mix(pLo, pUp, smooth(-0.15, 0.15, v));
        const double rSuper = std::pow(
            (std::max)(1e-9, std::pow(std::abs(u), pExp) + std::pow(std::abs(v), pExp)),
            -1.0 / pExp
        );
        const double hY = (v >= 0.0 ? double(p.eyeUpperH) : double(p.eyeLowerH));
        const double x0 = rSuper * u;
        const double xNorm = x0 + uShift * (1.0 - x0 * x0) * smooth(0.0, 0.45, std::abs(v));
        double yNorm = rSuper * v;
        if (v > 0.0 && upperFlat > 1e-4) {
            const double ceilPeak = std::pow((std::max)(0.0, yNorm), 1.85);
            yNorm -= upperFlat * 0.34 * ceilPeak * (1.0 - 0.42 * xNorm * xNorm);
        }
        if (v > 0.0 && std::abs(upperSlope) > 1e-5) {
            yNorm *= (1.0 + upperSlope * smooth(-0.15, 0.90, u) * smooth(0.0, 0.45, v));
        }
        if (v < 0.0 && std::abs(lowerFlat) > 1e-4) {
            const double belly = std::pow((std::max)(0.0, -yNorm), 1.65);
            yNorm += lowerFlat * 0.36 * belly * (1.0 - 0.35 * xNorm * xNorm);
        }
        const double cornerSharp = mix(inSharp, outSharp, smooth(-0.35, 0.35, u));
        if (cornerSharp > 1e-5) {
            yNorm = std::copysign(std::pow((std::max)(1e-9, std::abs(yNorm)), 1.0 + 0.85 * cornerSharp), yNorm);
        }
        lx = (p.eyeHalfW + expandMm) * xNorm;
        ly = (hY + expandMm * 0.85) * yNorm;
    } else {
        // Classic commercial anime eye aperture (100% backward compatible when extra shape knobs are 0,
        // while honoring upper/lower peak shift, fullness, slope, flatness, corner pinch & canthus drops!)
        const double uShift = (v >= 0.0) ? uShiftUp : uShiftLo;
        const double uEff = (std::abs(uShift) > 1e-6)
            ? std::clamp(u - uShift * (1.0 - u * u) * smooth(0.0, 0.45, std::abs(v)), -1.0, 1.0)
            : u;
        const double upperShape = 1.0 - (0.16 - 0.14 * upperFull) * uEff * uEff + (0.08 + 0.22 * upperSlope) * uEff;
        const double lowerShape = 1.0 - (0.22 - 0.12 * (std::min)(0.0, lowerFlat)) * uEff * uEff - 0.05 * uEff;
        double yNorm = v;
        if (v > 0.0 && upperFlat > 1e-4) {
            const double ceilPeak = std::pow((std::max)(0.0, yNorm), 1.85);
            yNorm -= upperFlat * 0.32 * ceilPeak * (1.0 - 0.42 * u * u);
        }
        if (v < 0.0 && std::abs(lowerFlat) > 1e-4) {
            const double belly = std::pow((std::max)(0.0, -yNorm), 1.65);
            yNorm += lowerFlat * 0.34 * belly * (1.0 - 0.35 * u * u);
        }
        const double cornerSharp = mix(inSharp, outSharp, smooth(-0.35, 0.35, u));
        if (cornerSharp > 1e-5) {
            yNorm = std::copysign(std::pow((std::max)(1e-9, std::abs(yNorm)), 1.0 + 0.85 * cornerSharp), yNorm);
        }
        const double hY = (v >= 0.0 ? p.eyeUpperH * (std::max)(0.25, upperShape) : p.eyeLowerH * (std::max)(0.25, lowerShape));
        lx = (p.eyeHalfW + expandMm) * u;
        ly = (hY + expandMm * 0.85) * yNorm;
    }
    if (std::abs(p.eyeInnerCanthusDropMm) > 1e-6 || std::abs(p.eyeOuterCanthusDropMm) > 1e-6) {
        const double wIn  = smooth(0.25, 1.0, -u) * (1.0 - 0.55 * std::abs(v));
        const double wOut = smooth(0.25, 1.0,  u) * (1.0 - 0.55 * std::abs(v));
        ly -= std::clamp(double(p.eyeInnerCanthusDropMm), -5.0, 6.0) * wIn;
        ly -= std::clamp(double(p.eyeOuterCanthusDropMm), -5.0, 6.0) * wOut;
    }
    if (!p.customLidContour.empty()) {
        const double phiDeg = phi * 180.0 / pi;
        for (const auto& ctrl : p.customLidContour) {
            if (!std::isfinite(ctrl.phiDeg) || !std::isfinite(ctrl.sigmaDeg) ||
                !std::isfinite(ctrl.dXmm) || !std::isfinite(ctrl.dYmm) ||
                ctrl.sigmaDeg <= 0.0) {
                continue;
            }
            const double sig = std::clamp(ctrl.sigmaDeg, 8.0, 120.0);
            const double dDeg = std::remainder(phiDeg - ctrl.phiDeg, 360.0);
            const double w = std::exp(-0.5 * sq(dDeg / sig));
            lx += std::clamp(ctrl.dXmm, -10.0, 10.0) * w;
            ly += std::clamp(ctrl.dYmm, -10.0, 10.0) * w;
        }
    }

    // Apply subtle upward almond tilt in XY
    double dx = lx * std::cos(tilt) - ly * std::sin(tilt);
    double dy = lx * std::sin(tilt) + ly * std::cos(tilt);

    // Project onto exact sphere of radius R around eyePos, then rigidly rotate outward around Y by effCant!
    // Exact rigid rotation preserves |pt - eyePos| == R at EVERY angle phi (ZERO clipping EVER!).
    const double R = p.eyeballRadius + clearanceMm;
    const double maxR2 = sq(R * 0.90);
    const double d2 = dx * dx + dy * dy;
    if (d2 > maxR2) {
        const double sc = std::sqrt(maxR2 / d2);
        dx *= sc;
        dy *= sc;
    }
    const double dz = std::sqrt((std::max)(1e-4, R * R - dx * dx - dy * dy));

    // Smooth outer wrap starting at u=-0.35 (eliminates flat upper-lid roof in 90-deg side profiles!)
    const double outerWrap = rad(std::clamp(double(p.outerCanthusWrapDeg), 0.0, 24.0)) * smooth(-0.35, 1.0, u);
    const double effCant = cant + outerWrap;
    const double cc = std::cos(effCant), ss = std::sin(effCant);
    const double rx =  dx * cc + dz * ss;
    const double rz = -dx * ss + dz * cc;

    return {eyePos.x + sign * rx, eyePos.y + dy, eyePos.z + rz};
}

} // namespace avatar::eye_common

#endif // AVATAR_EYE_COMMON_HPP
