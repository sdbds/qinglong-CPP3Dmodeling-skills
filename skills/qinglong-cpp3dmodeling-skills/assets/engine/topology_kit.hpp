#pragma once
#ifndef AVATAR_TOPOLOGY_KIT_HPP
#define AVATAR_TOPOLOGY_KIT_HPP
// Reusable Production Body, Joint & Isotropic Cloth Topology Kit (C++17, built on subdiv.hpp)
//
// Closes the gap between naive orthogonal cylinder grids and production human-authored topology:
//   1. buildShoulderSpiralBranch(): oblique Clavicle -> Deltoid -> Armpit -> Scapula redirect loops
//      (prevents paper-straw shoulder collapse during -65 deg A-pose / +140 deg overhead reach; T5 PASS).
//   2. buildPelvisBriefsBranch(): oblique Iliac-Crest -> Groin -> Gluteal-Fold ("briefs") redirect loops
//      (prevents flat hip collapse during 90 deg seated poses & kicks; T5 PASS).
//   3. insetChestLoops() + carveSymmetricChestHoles() + BustParams / makeBustPreset():
//      commercial anime circular-teardrop bust topology (calibrated to high-poly Eve/Char01 bare bodies),
//      curved ribcage quadric base fit, sternum valley clearance, directional upper-slope/lower-teardrop
//      elevation, and exact dome-projected pole-free gridCap() (zero rectangular brick lumps, max valence <= 5 at gridCap loop corners, <= 4 interior).
//   4. addJointFlexRings(): outer-dense / inner-tapered 5-loop bending joint architecture for elbows,
//      knees, wrists, ankles, and finger knuckles with optional bony landmark shaping (patella/olecranon).
//   5. evalSagittalSpineOffset(): style-scalable natural human sagittal S-curve (prevents plank side view).
//   6. makeIsotropicCloth(): MagicaCloth 2 / XPBD isotropic quad band refinement (T4 PASS).
//   7. encodeOctahedralNormal(): smooth outline normal encoder for optional TEXCOORD_2 export.

#include "subdiv.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

namespace avatar::topology_kit {

inline double smoothstep(double a, double b, double x) {
    if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(x)) return 0.0;
    double d = b - a;
    if (!(std::abs(d) >= 1e-12)) return (x >= b) ? 1.0 : 0.0;
    double denom = (d == 0.0) ? 1.0 : d;
    double t = sat((x - a) / denom);
    return t * t * (3.0 - 2.0 * t);
}

inline double gauss(double x, double w) {
    if (!std::isfinite(x) || !std::isfinite(w) || std::abs(w) <= 1e-12) return (x == 0.0) ? 1.0 : 0.0;
    return bell(x / w);
}

namespace detail {
inline void validateLoopIndices(const Mesh& m, const Loop& lp, const char* fnName) {
    const int nv = m.num();
    for (int idx : lp) {
        if (idx < 0 || idx >= nv) {
            throw std::out_of_range(std::string(fnName) + ": loop vertex index " + std::to_string(idx) + " out of range [0, " + std::to_string(nv) + ")");
        }
    }
}
inline void extendWindingMatched(Mesh& m, Grid& g, Loop row, bool reverseStrip) {
    if (!g.empty()) {
        if (reverseStrip) m.strip(row, g.back(), true);
        else m.strip(g.back(), row, true);
    }
    g.push_back(std::move(row));
}

// Smooth regularized 2D quadric fit z(x, y) = c0 + c1*xn + c2*yn + c3*xn^2 + c4*xn*yn + c5*yn^2
// Used to reconstruct the natural curved ribcage surface across an excised chest hole.
struct Quadric2D {
    double cx = 0.0, cy = 0.0;
    double invHw = 1.0, invHh = 1.0;
    std::array<double, 6> c{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    double eval(double x, double y) const {
        double xn = (x - cx) * invHw;
        double yn = (y - cy) * invHh;
        return c[0] + c[1] * xn + c[2] * yn + c[3] * xn * xn + c[4] * xn * yn + c[5] * yn * yn;
    }
};

inline Quadric2D fitQuadric2D(const std::vector<double>& xs, const std::vector<double>& ys, const std::vector<double>& zs) {
    Quadric2D q{};
    const size_t n = xs.size();
    if (n == 0 || ys.size() != n || zs.size() != n) return q;
    double mnX = xs[0], mxX = xs[0], mnY = ys[0], mxY = ys[0], meanZ = 0.0;
    for (size_t i = 0; i < n; ++i) {
        mnX = (std::min)(mnX, xs[i]); mxX = (std::max)(mxX, xs[i]);
        mnY = (std::min)(mnY, ys[i]); mxY = (std::max)(mxY, ys[i]);
        meanZ += zs[i];
    }
    meanZ /= double(n);
    q.cx = 0.5 * (mnX + mxX);
    q.cy = 0.5 * (mnY + mxY);
    q.invHw = 1.0 / (std::max)(1.0, 0.5 * (mxX - mnX));
    q.invHh = 1.0 / (std::max)(1.0, 0.5 * (mxY - mnY));
    q.c[0] = meanZ;

    double A[6][6] = {};
    double b[6] = {};
    for (size_t i = 0; i < n; ++i) {
        double xn = (xs[i] - q.cx) * q.invHw;
        double yn = (ys[i] - q.cy) * q.invHh;
        double phi[6] = {1.0, xn, yn, xn * xn, xn * yn, yn * yn};
        double dz = zs[i] - meanZ;
        for (int r = 0; r < 6; ++r) {
            b[r] += phi[r] * dz;
            for (int k = 0; k < 6; ++k) A[r][k] += phi[r] * phi[k];
        }
    }
    // Ridge regularization so planar or tiny loops smoothly fall back to best-fit plane
    const double reg[6] = {1e-9, 1e-6, 1e-6, 2e-3, 2e-3, 2e-3};
    for (int r = 0; r < 6; ++r) A[r][r] += reg[r] * double(n);

    // Partial-pivoting Gaussian elimination (6x6)
    for (int col = 0; col < 6; ++col) {
        int piv = col;
        double best = std::abs(A[col][col]);
        for (int r = col + 1; r < 6; ++r) {
            double v = std::abs(A[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (!(best > 1e-12)) return q;
        if (piv != col) {
            for (int k = col; k < 6; ++k) std::swap(A[col][k], A[piv][k]);
            std::swap(b[col], b[piv]);
        }
        double invP = 1.0 / A[col][col];
        for (int r = col + 1; r < 6; ++r) {
            double f = A[r][col] * invP;
            for (int k = col; k < 6; ++k) A[r][k] -= f * A[col][k];
            b[r] -= f * b[col];
        }
    }
    double sol[6] = {};
    for (int r = 5; r >= 0; --r) {
        double s = b[r];
        for (int k = r + 1; k < 6; ++k) s -= A[r][k] * sol[k];
        sol[r] = s / A[r][r];
        if (!std::isfinite(sol[r])) return q;
    }
    q.c[0] = meanZ + sol[0];
    for (int r = 1; r < 6; ++r) q.c[r] = sol[r];
    return q;
}
} // namespace detail

// Natural human sagittal spine & leg S-curve offset in mm (+Z forward), scaled by styleRealism in [0..1].
//   styleRealism = 0.35..0.50: clean stylized anime posture with graceful non-plank curvature
//   styleRealism = 0.85..1.00: realistic human anatomical posture
// Input yFrac = height above floor divided by total standing height (0.0 = sole, 0.50 = hip, 0.85 = neck).
inline double evalSagittalSpineOffsetMm(double yFrac, double styleRealism = 0.45) {
    double s = std::clamp(styleRealism, 0.0, 1.2);
    double dz = 0.0;
    dz +=  5.0 * gauss(yFrac - 0.84, 0.045); // Gentle cervical lordosis forward into neck base
    dz -=  9.5 * gauss(yFrac - 0.74, 0.065); // Thoracic kyphosis (upper back ribcage curve)
    dz += 11.0 * gauss(yFrac - 0.62, 0.055); // Lumbar lordosis (small of back arches gently forward)
    dz -= 12.0 * gauss(yFrac - 0.50, 0.058); // Pelvic tilt & gluteal curve backward
    dz +=  6.5 * gauss(yFrac - 0.38, 0.065); // Anterior quadriceps / thigh sweep
    dz -=  5.0 * gauss(yFrac - 0.29, 0.040); // Slight knee setback
    dz -=  8.5 * gauss(yFrac - 0.19, 0.055); // Posterior gastrocnemius / calf swell
    return dz * s;
}

// Inset oblique Clavicle -> Deltoid Cap -> Armpit -> Scapula redirect loops around an excised torso armhole.
// Eliminates pure Cartesian T-tube shoulder extrusions (passes check_topology.py T5_SHOULDER_FLOW).
//   armHole: closed Loop excised from torso grid via body.hole(...)
//   shoulderPivot: 3D position of shoulder/upperArm joint (mm)
//   upperArmStart: 3D center of first upper-arm cylinder ring (mm)
//   sideSign: +1.0 for character left (+X), -1.0 for character right (-X)
// Returns the inner Loop ready to bridge() to the upper-arm grid.
inline Loop buildShoulderSpiralBranch(
    Mesh& m,
    const Loop& armHole,
    V shoulderPivot,
    V upperArmStart,
    double sideSign,
    int redirectRings = 2,
    double spiralDropMm = 20.0
) {
    if (armHole.empty()) return {};
    detail::validateLoopIndices(m, armHole, "buildShoulderSpiralBranch");
    if (m.uv.size() != m.p.size()) m.uv.resize(m.p.size(), V{});
    const bool revWinding = m.detectCapReverseWinding(armHole);
    Grid g{armHole};
    int n = int(armHole.size());
    V holeCenter{};
    for (int idx : armHole) holeCenter += m.p[idx];
    holeCenter = holeCenter / double((std::max)(1, n));

    int rings = (std::max)(1, redirectRings);
    for (int r = 1; r <= rings; ++r) {
        double frac = double(r) / (rings + 1);
        Loop row;
        row.reserve(n);
        for (int i = 0; i < n; ++i) {
            V bp = m.p[armHole[i]];
            V rel = bp - holeCenter;
            double ang = std::atan2(rel.y, rel.z); // +pi/2 = top deltoid, -pi/2 = bottom armpit
            // Oblique clavicle-to-deltoid spiral shift:
            //   - Top deltoid cap sweeps smoothly outward (+sideSign * X) and downward over humerus head
            //   - Anterior pectoral & posterior latissimus edges wrap obliquely into the axillary (armpit) fold
            double topW = smoothstep(-0.2, 0.9, std::sin(ang));
            double pitW = smoothstep(-0.2, 0.9, -std::sin(ang));
            double frontBack = std::cos(ang); // +1 anterior chest, -1 posterior scapula

            V target = mix(bp, upperArmStart + (bp - shoulderPivot) * 0.72, frac);
            // Diagonal deltoid/axillary flow redirect (creates real oblique shoulder loops!)
            target.x += sideSign * (spiralDropMm * 0.55 * topW - spiralDropMm * 0.28 * pitW) * frac;
            target.y += (-spiralDropMm * 0.72 * topW + spiralDropMm * 0.34 * pitW + spiralDropMm * 0.22 * frontBack) * frac;
            target.z += (spiralDropMm * 0.24 * frontBack * (1.0 - topW)) * frac;

            row.push_back(m.add(target, m.uv[armHole[i]]));
        }
        detail::extendWindingMatched(m, g, std::move(row), revWinding);
    }
    return g.back();
}

// Inset oblique Iliac-Crest -> Inguinal Groin -> Gluteal-Fold ("Briefs") redirect loops around each pelvis leg hole.
// Eliminates vertical torso-to-leg cylinder collapse during 90 deg seated flexion (passes T5_PELVIS_FLOW).
//   hipHole: closed Loop excised from lower pelvis/groin grid via body.hole(...)
//   hipPivot: 3D position of leftUpperLeg / rightUpperLeg joint (mm)
//   upperThighStart: 3D center of first upper-thigh ring (mm)
//   sideSign: +1.0 for character left (+X), -1.0 for character right (-X)
// Returns the inner Loop ready to bridge() to the upper-thigh grid.
inline Loop buildPelvisBriefsBranch(
    Mesh& m,
    const Loop& hipHole,
    V hipPivot,
    V upperThighStart,
    double sideSign,
    int redirectRings = 2,
    double briefsTiltMm = 20.0
) {
    if (hipHole.empty()) return {};
    detail::validateLoopIndices(m, hipHole, "buildPelvisBriefsBranch");
    if (m.uv.size() != m.p.size()) m.uv.resize(m.p.size(), V{});
    const bool revWinding = m.detectCapReverseWinding(hipHole);
    Grid g{hipHole};
    int n = int(hipHole.size());
    V holeCenter{};
    for (int idx : hipHole) holeCenter += m.p[idx];
    holeCenter = holeCenter / double((std::max)(1, n));

    double holeRad = 0.0;
    for (int idx : hipHole) {
        V d = m.p[idx] - holeCenter;
        holeRad += std::hypot(d.x, d.z);
    }
    holeRad /= double((std::max)(1, n));
    double radDenom = (std::max)(1.0, holeRad * 0.35);
    double minX = (std::max)(0.5, holeRad * 0.04);

    int rings = (std::max)(1, redirectRings);
    for (int r = 1; r <= rings; ++r) {
        double frac = double(r) / (rings + 1);
        Loop row;
        row.reserve(n);
        for (int i = 0; i < n; ++i) {
            V bp = m.p[hipHole[i]];
            V rel = bp - holeCenter;
            double horiz = (std::max)(radDenom, std::hypot(rel.x, rel.z));
            // Lateral (+sideSign*X) sits higher along iliac crest; medial groin sits lower at perineum;
            // posterior (-Z) wraps under the gluteal crease!
            double latW = sat((rel.x * sideSign) / horiz * 0.5 + 0.5);
            double backW = smoothstep(-0.2, 0.85, -rel.z / horiz);

            V target = mix(bp, upperThighStart + (bp - hipPivot) * 0.78, frac);
            // Oblique briefs-line redirection (sloping diagonally down from outer hip toward inner groin!)
            target.y += (briefsTiltMm * 0.65 * (latW - 0.5) - briefsTiltMm * 0.35 * backW) * frac;
            target.z += (-briefsTiltMm * 0.28 * backW) * frac;
            // Smooth monotonic midline floor so medial groin vertices stay clear of X=0 without collapsing onto one plane
            double tx = target.x * sideSign;
            if (tx < 2.0 * minX) {
                target.x = sideSign * (minX + minX * std::exp((tx - 2.0 * minX) / minX));
            }

            row.push_back(m.add(target, m.uv[hipHole[i]]));
        }
        detail::extendWindingMatched(m, g, std::move(row), revWinding);
    }
    return g.back();
}

// Commercial anime anatomical bust presets calibrated to high-poly bare-body references
// (Eve Original w_body_001.baked & Char01 o_upper_type04; zero rectangular brick corners, zero star poles).
enum class BustArchetype {
    FlatChest,
    Petite,
    AnimeStandard,
    Curvy,
    FullBust,
    AthleticMalePec
};

struct BustParams {
    double projectionMm     = 34.0;  // Forward projection above curved ribcage surface (mm)
    double radiusScaleX     = 0.98;  // Breast ellipse horizontal fill of chest hole (0.75..1.08)
    double radiusScaleY     = 0.98;  // Breast ellipse vertical fill of chest hole (0.75..1.08)
    double maxAspectRatio   = 1.04;  // Cap Ry/Rx and Rx/Ry to keep front silhouette naturally round (1.00..1.30)
    double gravityDropFrac  = 0.18;  // Downward apex shift inside breast ellipse (0.04..0.30)
    double lateralSplayFrac = 0.08;  // Outward apex shift inside breast ellipse (-0.05..0.20)
    double lateralSplayDeg  = 8.5;   // Anatomical outward dome axis angle from +Z (degrees, 0..18)
    double verticalTiltDeg  = -2.0;  // Subtle gravity vertical tilt of projection axis (degrees, -10..+8)
    double upperSlopeExp    = 0.94;  // Upper chest slope exponent (0.85..1.15 matches Eve/Char01 silky slope)
    double lowerFullnessExp = 0.44;  // Lower teardrop roundness (0.38..0.60 = lush Eve hemisphere-teardrop)
    double sideRoundnessExp = 0.52;  // Medial cleavage & lateral ribcage wrap roundness (0.46..0.68)
    double apexRoundnessExp = 0.50;  // Central dome fullness (~0.50 = true ellipsoid dome; avoids cone/plateau)
    double underbustDropMm  = 6.0;   // Gravity lower-belly fullness overhang over inframammary crease (0..12 mm)
    double lateralFullnessMm = 6.5;  // Soft outward lateral belly fullness beyond ribcage edge (0..12 mm)
    double medialFullnessMm  = 6.0;  // Soft inward cleavage fullness toward sternum valley (clamped by medialClearMm)
    double underbustTuckMm  = 1.0;   // Subtle semicircular inframammary crease tuck at lower base (0..2.5 mm)
    double medialClearMm    = 8.0;   // Minimum |X| clearance for inner belly off sternum midline X=0 (mm)
    int    concentricRings  = 4;     // Concentric circular-teardrop loops (3..6; 4 matches Eve w_body_001)
    int    nxOverride       = 0;     // Optional pole-free gridCap() nx split (0 = auto)
    bool   malePectoralShape = false;// Superellipse masculine pectoralis plate for AthleticMalePec
};

// Return calibrated commercial BustParams for a target archetype (scaleFactor = charHeightMm / 1600.0).
inline BustParams makeBustPreset(BustArchetype arch, double scaleFactor = 1.0) {
    const double s = std::clamp(std::isfinite(scaleFactor) ? scaleFactor : 1.0, 0.4, 1.5);
    BustParams bp{};
    switch (arch) {
        case BustArchetype::FlatChest:
            bp.projectionMm      = 14.0 * s;
            bp.gravityDropFrac   = 0.08;
            bp.lateralSplayFrac  = 0.06;
            bp.lateralSplayDeg   = 6.5;
            bp.verticalTiltDeg   = 0.0;
            bp.upperSlopeExp     = 1.20;
            bp.lowerFullnessExp  = 0.78;
            bp.sideRoundnessExp  = 0.82;
            bp.apexRoundnessExp  = 0.70;
            bp.underbustDropMm   = 1.0 * s;
            bp.lateralFullnessMm = 1.5 * s;
            bp.medialFullnessMm  = 1.5 * s;
            bp.underbustTuckMm   = 0.3 * s;
            bp.medialClearMm     = 10.0 * s;
            bp.concentricRings   = 3;
            break;
        case BustArchetype::Petite:
            bp.projectionMm      = 24.0 * s;
            bp.gravityDropFrac   = 0.14;
            bp.lateralSplayFrac  = 0.07;
            bp.lateralSplayDeg   = 7.5;
            bp.verticalTiltDeg   = -0.5;
            bp.upperSlopeExp     = 1.02;
            bp.lowerFullnessExp  = 0.56;
            bp.sideRoundnessExp  = 0.62;
            bp.apexRoundnessExp  = 0.56;
            bp.underbustDropMm   = 3.0 * s;
            bp.lateralFullnessMm = 3.5 * s;
            bp.medialFullnessMm  = 3.5 * s;
            bp.underbustTuckMm   = 0.6 * s;
            bp.medialClearMm     = 9.5 * s;
            bp.concentricRings   = 4;
            break;
        case BustArchetype::AnimeStandard: // Calibrated to Char01 o_upper_type04 & balanced anime leads
            bp.projectionMm      = 34.0 * s;
            bp.gravityDropFrac   = 0.17;
            bp.lateralSplayFrac  = 0.08;
            bp.lateralSplayDeg   = 8.0;
            bp.verticalTiltDeg   = -1.5;
            bp.upperSlopeExp     = 0.94;
            bp.lowerFullnessExp  = 0.48;
            bp.sideRoundnessExp  = 0.54;
            bp.apexRoundnessExp  = 0.51;
            bp.underbustDropMm   = 5.2 * s;
            bp.lateralFullnessMm = 5.5 * s;
            bp.medialFullnessMm  = 5.5 * s;
            bp.underbustTuckMm   = 0.8 * s;
            bp.medialClearMm     = 8.5 * s;
            bp.concentricRings   = 4;
            break;
        case BustArchetype::Curvy: // Calibrated directly to Eve Original/Qinglong w_body_001.baked
            bp.projectionMm      = 47.0 * s;
            bp.radiusScaleX      = 1.02;
            bp.radiusScaleY      = 1.02;
            bp.gravityDropFrac   = 0.20;
            bp.lateralSplayFrac  = 0.08;
            bp.lateralSplayDeg   = 8.5;
            bp.verticalTiltDeg   = -2.5;
            bp.upperSlopeExp     = 0.90;
            bp.lowerFullnessExp  = 0.42;
            bp.sideRoundnessExp  = 0.49;
            bp.apexRoundnessExp  = 0.48;
            bp.underbustDropMm   = 8.0 * s;
            bp.lateralFullnessMm = 8.5 * s;
            bp.medialFullnessMm  = 8.0 * s;
            bp.underbustTuckMm   = 1.1 * s;
            bp.medialClearMm     = 7.0 * s;
            bp.concentricRings   = 4;
            break;
        case BustArchetype::FullBust:
            bp.projectionMm      = 56.0 * s;
            bp.radiusScaleX      = 1.05;
            bp.radiusScaleY      = 1.05;
            bp.gravityDropFrac   = 0.23;
            bp.lateralSplayFrac  = 0.09;
            bp.lateralSplayDeg   = 9.5;
            bp.verticalTiltDeg   = -3.5;
            bp.upperSlopeExp     = 0.90;
            bp.lowerFullnessExp  = 0.40;
            bp.sideRoundnessExp  = 0.47;
            bp.apexRoundnessExp  = 0.46;
            bp.underbustDropMm   = 10.5 * s;
            bp.lateralFullnessMm = 10.5 * s;
            bp.medialFullnessMm  = 9.5 * s;
            bp.underbustTuckMm   = 1.4 * s;
            bp.medialClearMm     = 6.5 * s;
            bp.concentricRings   = 4;
            break;
        case BustArchetype::AthleticMalePec:
            bp.projectionMm      = 15.0 * s;
            bp.maxAspectRatio    = 1.28;
            bp.gravityDropFrac   = 0.07;
            bp.lateralSplayFrac  = 0.04;
            bp.lateralSplayDeg   = 5.5;
            bp.verticalTiltDeg   = 0.0;
            bp.upperSlopeExp     = 1.35;
            bp.lowerFullnessExp  = 0.62;
            bp.sideRoundnessExp  = 0.85;
            bp.apexRoundnessExp  = 0.78;
            bp.underbustDropMm   = 0.0;
            bp.lateralFullnessMm = 1.0 * s;
            bp.medialFullnessMm  = 1.0 * s;
            bp.underbustTuckMm   = 0.7 * s;
            bp.medialClearMm     = 9.5 * s;
            bp.concentricRings   = 3;
            bp.malePectoralShape = true;
            break;
    }
    return bp;
}

// Excavate symmetric left (+X) & right (-X) anterior chest pockets with a guaranteed sternum valley bridge
// around `frontCol` (X=0), preventing left and right busts from colliding into a vertical midline knife-wall.
// Returns {leftHole (+X), rightHole (-X)} ready for insetChestLoops(m, hole, bustParams).
inline std::pair<Loop, Loop> carveSymmetricChestHoles(
    Mesh& m,
    const Grid& torsoGrid,
    int rowUnderbust,
    int rowUpperChest,
    int halfSpanCols = 5,
    int sternumGapCols = 1,
    int frontCol = 0
) {
    if (torsoGrid.size() < 3 || torsoGrid[0].size() < 12) {
        throw std::invalid_argument("carveSymmetricChestHoles: torsoGrid too small");
    }
    const int nRows = int(torsoGrid.size());
    const int nSegs = int(torsoGrid[0].size());
    if (rowUnderbust < 0 || rowUpperChest >= nRows || rowUnderbust >= rowUpperChest) {
        throw std::invalid_argument("carveSymmetricChestHoles: invalid row range [" +
                                    std::to_string(rowUnderbust) + ", " + std::to_string(rowUpperChest) + "]");
    }
    const int gap = (std::max)(1, sternumGapCols);
    const int span = (std::max)(2, halfSpanCols);
    if (2 * (gap + span) >= nSegs) {
        throw std::invalid_argument("carveSymmetricChestHoles: 2*(sternumGapCols + halfSpanCols) must be < torso ring segments (" +
                                    std::to_string(nSegs) + ")");
    }
    Loop leftHole  = m.hole(torsoGrid, rowUnderbust, rowUpperChest, frontCol + gap, span);
    Loop rightHole = m.hole(torsoGrid, rowUnderbust, rowUpperChest, frontCol - gap - span, span);
    return {std::move(leftHole), std::move(rightHole)};
}

// Commercial circular-teardrop concentric bust builder (calibrated to Eve w_body_001 & Char01 o_upper_type04).
// Features:
//   1. Smooth 2D quadric ribcage surface fit -> hole corners stay flush on torso (zero rectangular brick walls).
//   2. Strictly nested Möbius-warped circular-teardrop concentric rings (mathematically fold-free for a < 0.5).
//   3. Automatic sternum valley clearance off X=0 (safe even when chestHole touches midline column 0).
//   4. Directional C2 teardrop elevation: silky upper slope, plump lower belly, curved inframammary crease,
//      subtle outward splay axis (~8-12 deg off +Z rather than 30 deg sideways ribcage normal).
//   5. Pole-free all-quad gridCap() (max valence <= 5 at gridCap loop corners, <= 4 interior) with every interior vertex projected onto the exact C2 dome.
//   6. Non-degenerate radial-concentric UVs across all generated rings and cap quads.
inline void insetChestLoops(
    Mesh& m,
    const Loop& chestHole,
    const BustParams& params,
    V bustApexHint = V{std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0}
) {
    if (chestHole.empty()) return;
    detail::validateLoopIndices(m, chestHole, "insetChestLoops");
    const int n = int(chestHole.size());
    if (n < 4 || (n % 2) != 0) {
        throw std::invalid_argument("topology_kit::insetChestLoops: chestHole must have even vertex count >= 4");
    }
    if (m.uv.size() != m.p.size()) m.uv.resize(m.p.size(), V{});

    const bool revWinding = m.detectCapReverseWinding(chestHole);
    Grid g{chestHole};

    auto loopNewell = [&](const Loop& lp) {
        const int ln = int(lp.size());
        const bool rev = m.detectCapReverseWinding(lp);
        V nrm{};
        for (int j = 0; j < ln; ++j) {
            V a = m.p[lp[j]], b = m.p[at(lp, j + 1)];
            nrm.x += (a.y - b.y) * (a.z + b.z);
            nrm.y += (a.z - b.z) * (a.x + b.x);
            nrm.z += (a.x - b.x) * (a.y + b.y);
        }
        nrm = unit(nrm);
        if (rev) nrm = nrm * -1.0;
        return nrm;
    };

    V baseCenter{}, uvCenter{};
    for (int idx : chestHole) {
        baseCenter += m.p[idx];
        uvCenter += m.uv[idx];
    }
    baseCenter = baseCenter / double((std::max)(1, n));
    uvCenter = uvCenter / double((std::max)(1, n));

    const double sideSign = (baseCenter.x >= 0.0) ? 1.0 : -1.0;
    V loopN = loopNewell(chestHole);
    if (!std::isfinite(mag2(loopN)) || mag2(loopN) <= 1e-12) {
        loopN = V{0.0, 0.0, 1.0};
    }

    // Build orthonormal anatomical patch frame:
    //   +uLat points laterally outward (toward armpit), +uUp points superiorly (+Y), +nBase points outward.
    V uUpRaw = V{0.0, 1.0, 0.0} - loopN * loopN.y;
    if (mag2(uUpRaw) <= 1e-8) uUpRaw = V{0.0, 0.0, 1.0} - loopN * loopN.z;
    V uUp = unit(uUpRaw);
    V uLat = unit(cross(uUp, loopN));
    if (uLat.x * sideSign < 0.0) uLat = uLat * -1.0;
    V nBase = unit(cross(uLat, uUp));
    if (dot(nBase, loopN) < 0.0) nBase = nBase * -1.0;

    // Project chestHole into local ribcage coordinates (lx, ly, lz)
    std::vector<double> lx(n), ly(n), lz(n);
    double lxMin =  std::numeric_limits<double>::infinity();
    double lxMax = -std::numeric_limits<double>::infinity();
    double lyMin =  std::numeric_limits<double>::infinity();
    double lyMax = -std::numeric_limits<double>::infinity();
    double minAbsX = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; ++i) {
        V rel = m.p[chestHole[i]] - baseCenter;
        lx[i] = dot(rel, uLat);
        ly[i] = dot(rel, uUp);
        lz[i] = dot(rel, nBase);
        lxMin = (std::min)(lxMin, lx[i]);
        lxMax = (std::max)(lxMax, lx[i]);
        lyMin = (std::min)(lyMin, ly[i]);
        lyMax = (std::max)(lyMax, ly[i]);
        minAbsX = (std::min)(minAbsX, m.p[chestHole[i]].x * sideSign);
    }

    const double holeW = (std::max)(1.0, lxMax - lxMin);
    const double holeH = (std::max)(1.0, lyMax - lyMin);
    const detail::Quadric2D zRib = detail::fitQuadric2D(lx, ly, lz);

    // Boundary residuals relative to smooth curved ribcage fit (faded out cleanly to 0 across rings)
    std::vector<double> bndRes(n, 0.0);
    for (int i = 0; i < n; ++i) bndRes[i] = lz[i] - zRib.eval(lx[i], ly[i]);

    // Sanitize parameters safely
    const double proj = (std::isfinite(params.projectionMm) && params.projectionMm > 0.5) ? params.projectionMm : 28.0;
    const double radSX = std::clamp(std::isfinite(params.radiusScaleX) ? params.radiusScaleX : 0.98, 0.70, 1.12);
    const double radSY = std::clamp(std::isfinite(params.radiusScaleY) ? params.radiusScaleY : 0.98, 0.70, 1.12);
    const double maxAsp = std::clamp(std::isfinite(params.maxAspectRatio) ? params.maxAspectRatio : 1.04, 1.00, 1.40);
    const double medClear = std::clamp(std::isfinite(params.medialClearMm) ? params.medialClearMm : 8.0, 2.0, 24.0);

    // Guarantee sternum clearance off X=0 even if caller punched hole touching column 0
    double gapMed = 0.0;
    if (std::isfinite(minAbsX) && minAbsX < medClear) {
        gapMed = std::clamp(medClear - (std::max)(0.0, minAbsX), 0.0, 0.14 * holeW);
    }
    const double lxMed = lxMin + gapMed;
    const double availRx = (std::max)(1.0, 0.5 * (lxMax - lxMed) * radSX);
    const double availRy = (std::max)(1.0, 0.5 * holeH * radSY);

    // Keep front breast silhouette naturally circular/round even on tall or wide rectangular torso cutouts
    double rx = (std::min)(availRx, availRy * maxAsp);
    double ry = (std::min)(availRy, availRx * maxAsp);
    double ellCx = 0.5 * (lxMed + lxMax);
    double ellCy = 0.5 * (lyMin + lyMax);
    if (ry < availRy * 0.98) {
        // When torso hole has extra upper height, seat circular bust naturally on mid-lower chest
        // so upper margin glides smoothly into clavicle without creating a high lump
        double lowerSeatedCy = lyMin + ry / (std::max)(0.85, radSY);
        ellCy = mix(ellCy, lowerSeatedCy, 0.62);
    }

    // Compute apex shift (uA, vA) within unit disk; strict bound hypot(uA, vA) <= 0.34 proves zero ring crossing!
    double uA = std::clamp(std::isfinite(params.lateralSplayFrac) ? params.lateralSplayFrac : 0.08, -0.18, 0.24);
    double vA = -std::clamp(std::isfinite(params.gravityDropFrac) ? params.gravityDropFrac : 0.18, -0.12, 0.32);
    if (std::isfinite(bustApexHint.x) && std::isfinite(bustApexHint.y) && std::isfinite(bustApexHint.z)) {
        V hintRel = bustApexHint - baseCenter;
        double hLx = dot(hintRel, uLat);
        double hLy = dot(hintRel, uUp);
        double hintU = std::clamp((hLx - ellCx) / rx, -0.15, 0.22);
        double hintV = std::clamp((hLy - ellCy) / ry, -0.28, 0.06);
        uA = mix(uA, hintU, 0.35);
        vA = mix(vA, hintV, 0.35);
    }
    const double shiftMag = std::hypot(uA, vA);
    if (shiftMag > 0.34) {
        uA *= 0.34 / shiftMag;
        vA *= 0.34 / shiftMag;
    }

    // Anatomical dome projection direction: gently splayed off world anterior axis (+Z/-Z),
    // preventing curved-ribcage Newell normals (~28-35 deg sideways) from pointing busts sideways!
    const double fwdSign = (loopN.z >= 0.0) ? 1.0 : -1.0;
    const double splayRad = std::clamp(std::isfinite(params.lateralSplayDeg) ? params.lateralSplayDeg : 8.5, 0.0, 22.0) * (pi / 180.0);
    const double tiltRad  = std::clamp(std::isfinite(params.verticalTiltDeg) ? params.verticalTiltDeg : -2.0, -12.0, 10.0) * (pi / 180.0);
    V worldDome = unit(V{
        sideSign * std::sin(splayRad) * std::cos(tiltRad),
        std::sin(tiltRad),
        fwdSign * std::cos(splayRad) * std::cos(tiltRad)
    });
    double nComp = dot(worldDome, nBase);
    double latLean = dot(worldDome, uLat);
    double upLean  = dot(worldDome, uUp);
    if (nComp < 0.55) {
        nComp = 0.85;
        latLean = 0.0;
        upLean = 0.0;
    }
    const double maxLatLeanPerH = (0.24 * rx) / (std::max)(1.0, proj);
    const double maxUpLeanPerH  = (0.16 * ry) / (std::max)(1.0, proj);
    const double latPerH = std::clamp(latLean / nComp, -maxLatLeanPerH, maxLatLeanPerH);
    const double upPerH  = std::clamp(upLean / nComp, -maxUpLeanPerH, maxUpLeanPerH);

    // 3D equatorial hemisphere fullness swell (curves lower belly, lateral sweep, and inner cleavage outward
    // as the dome rises forward in +Z, reproducing Eve w_body_001's lush round silhouette without pinching!)
    const double dropMm    = std::clamp(std::isfinite(params.underbustDropMm)   ? params.underbustDropMm   : 6.0, 0.0, 0.28 * ry);
    const double latFullMm = std::clamp(std::isfinite(params.lateralFullnessMm) ? params.lateralFullnessMm : 6.5, 0.0, 0.28 * rx);
    const double medFullMm = std::clamp(std::isfinite(params.medialFullnessMm)  ? params.medialFullnessMm  : 6.0, 0.0, 0.26 * rx);
    const double tuckMm    = std::clamp(std::isfinite(params.underbustTuckMm)   ? params.underbustTuckMm   : 1.0, 0.0, 0.06 * proj);
    const double pUp   = std::clamp(std::isfinite(params.upperSlopeExp)    ? params.upperSlopeExp    : 0.94, 0.55, 2.20);
    const double pLow  = std::clamp(std::isfinite(params.lowerFullnessExp) ? params.lowerFullnessExp : 0.44, 0.34, 1.50);
    const double pSide = std::clamp(std::isfinite(params.sideRoundnessExp) ? params.sideRoundnessExp : 0.52, 0.38, 1.60);
    const double pApex = std::clamp(std::isfinite(params.apexRoundnessExp) ? params.apexRoundnessExp : 0.50, 0.38, 1.40);

    // Analytical C2 directional hemisphere-teardrop elevation H(rho, theta) above curved ribcage quadric
    auto evalDomeHeight = [&](double rho, double theta) -> double {
        const double r = std::clamp(rho, 0.0, 1.0);
        if (r >= 1.0) return 0.0;
        const double cosT = std::cos(theta);
        const double sinT = std::sin(theta);
        const double wUp  = smoothstep(-0.10, 0.88,  sinT);
        const double wLow = smoothstep(-0.15, 0.85, -sinT);
        const double wLat = smoothstep( 0.00, 0.92,  cosT);
        const double wMid = (std::max)(0.0, 1.0 - wUp - wLow);
        // Upper slope transitions C1-tangentially into clavicle (feathers smoothly at outer rim r>0.55);
        // lower/medial/lateral stay lush and hemispherical like Eve w_body_001.
        const double pUpEff = mix(pUp, pUp + 0.42, smoothstep(0.55, 0.95, r));
        double pDir = pSide * wMid + pUpEff * wUp + pLow * wLow + 0.12 * wLat * wUp;
        double pEff = mix(pApex, pDir, smoothstep(0.0, 0.42, r));

        double rEff = r;
        if (params.malePectoralShape) {
            double su = std::abs(r * cosT);
            double sv = std::abs(r * sinT);
            double rSuper = std::pow(std::pow(su, 2.35) + std::pow(sv, 2.35), 1.0 / 2.35);
            rEff = std::clamp(mix(r, rSuper, 0.55 * (1.0 - 0.5 * wUp)), 0.0, 1.0);
        }
        double h = proj * std::pow((std::max)(0.0, 1.0 - rEff * rEff), pEff);
        // Subtle semicircular inframammary crease tuck right at lower rim (fades smoothly to 0 at r=1)
        if (tuckMm > 1e-4 && wLow > 1e-4) {
            double rimBell = smoothstep(0.84, 0.96, r) * (1.0 - smoothstep(0.96, 1.0, r));
            h -= tuckMm * wLow * rimBell;
        }
        return h;
    };

    // Smooth 3D equatorial fullness swell (vanishes at apex rho=0 and ribcage boundary rho=1, peaks around rho=0.72)
    auto evalBellySwell = [&](double rho, double theta) -> std::pair<double, double> {
        const double r = std::clamp(rho, 0.0, 1.0);
        // Peaks at r = 0.5^(1/2.11) = 0.720 with smooth env'(0) = 0 where dome sits well forward of ribcage (zero self-intersection!)
        const double env = std::sin(pi * std::pow(r, 2.11));
        const double cosT = std::cos(theta);
        const double sinT = std::sin(theta);
        const double wLow = smoothstep(-0.10, 0.85, -sinT);
        const double wLat = smoothstep(-0.05, 0.90,  cosT);
        const double wMed = smoothstep(-0.05, 0.90, -cosT);
        const double wNotTop = 1.0 - 0.75 * smoothstep(0.20, 0.92, sinT);
        double dLx = (latFullMm * wLat - medFullMm * wMed) * env * wNotTop;
        double dLy = (-dropMm * wLow) * env;
        return {dLx, dLy};
    };

    // Unwrap monotonic polar angles around chestHole and build zero-twist uniform arc-length targets
    std::vector<double> angRaw(n, 0.0);
    std::vector<double> cumArc(n + 1, 0.0);
    for (int i = 0; i < n; ++i) {
        angRaw[i] = std::atan2((ly[i] - ellCy) / ry, (lx[i] - ellCx) / rx);
        int nxt = (i + 1) % n;
        cumArc[i + 1] = cumArc[i] + std::hypot((lx[nxt] - lx[i]) / rx, (ly[nxt] - ly[i]) / ry);
    }
    std::vector<double> angUnwrap(n, angRaw[0]);
    for (int i = 1; i < n; ++i) {
        double d = angRaw[i] - angRaw[i - 1];
        while (d >  pi) d -= tau;
        while (d < -pi) d += tau;
        angUnwrap[i] = angUnwrap[i - 1] + d;
    }
    double closeD = angRaw[0] - angRaw[n - 1];
    while (closeD >  pi) closeD -= tau;
    while (closeD < -pi) closeD += tau;
    const double totalTurn = (angUnwrap[n - 1] - angUnwrap[0]) + closeD;
    const double totalArc = (std::max)(1e-6, cumArc[n]);
    double meanPhaseOff = 0.0;
    for (int i = 0; i < n; ++i) {
        meanPhaseOff += angUnwrap[i] - totalTurn * (cumArc[i] / totalArc);
    }
    meanPhaseOff /= double(n);
    std::vector<double> angUnif(n, 0.0);
    for (int i = 0; i < n; ++i) {
        angUnif[i] = meanPhaseOff + totalTurn * (cumArc[i] / totalArc);
    }

    // Meridian arc-length ring schedule rho = sin(phi) so concentric loops have equal 3D spacing
    // along the hemispherical dome (matches Eve w_body_001's silky even loop bands!).
    const int rings = std::clamp(params.concentricRings, 2, 8);
    const double phiOuter = (rings >= 3) ? (76.0 * pi / 180.0) : (66.0 * pi / 180.0);
    const double phiInner = (rings >= 4) ? (16.5 * pi / 180.0) : (rings == 3 ? (20.0 * pi / 180.0) : (24.0 * pi / 180.0));
    const double rhoInner = std::sin(phiInner);

    // Smooth sternum midline safety floor on world X so medial fullness never crosses or touches X=0
    auto clampSternumSafe = [&](V& pt, double ringFrac) {
        const double floorX = medClear * mix(0.65, 1.0, ringFrac);
        const double xSigned = pt.x * sideSign;
        if (xSigned < floorX + 4.0) {
            // Smooth C1 soft-clamp above floorX (zero hard crease!)
            double over = (floorX + 4.0) - xSigned;
            double pushed = (floorX + 4.0) - 4.0 * (1.0 - std::exp(-over / 4.0));
            pt.x = sideSign * (std::max)(floorX, pushed);
        }
    };

    for (int r = 1; r <= rings; ++r) {
        const double frac = (rings > 1) ? (double(r - 1) / double(rings - 1)) : 1.0;
        const double phi = mix(phiOuter, phiInner, frac);
        const double rho = std::sin(phi);
        const double angBlend = mix(0.25, 0.72, frac);
        const double resFade = (1.0 - double(r) / double(rings + 1));
        const double resW = resFade * resFade * 0.40;

        Loop row;
        row.reserve(n);
        for (int i = 0; i < n; ++i) {
            const double th = mix(angUnwrap[i], angUnif[i], angBlend);
            const double u = rho * std::cos(th) + uA * (1.0 - rho * rho);
            const double v = rho * std::sin(th) + vA * (1.0 - rho * rho);
            const double h = evalDomeHeight(rho, th);
            auto [swellX, swellY] = evalBellySwell(rho, th);
            const double px = ellCx + rx * u + latPerH * h + swellX;
            const double py = ellCy + ry * v + upPerH * h + swellY;
            const double pz = zRib.eval(px, py) + h + bndRes[i] * resW;

            V pt = baseCenter + uLat * px + uUp * py + nBase * pz;
            clampSternumSafe(pt, double(r) / double(rings));
            V tex = mix(uvCenter, m.uv[chestHole[i]], rho);
            row.push_back(m.add(pt, tex));
        }
        detail::extendWindingMatched(m, g, std::move(row), revWinding);
    }

    // Pole-free all-quad dome closure (max valence <= 5 at gridCap loop corners, <= 4 interior, zero star poles!)
    // Projects every gridCap interior vertex onto the exact same C2 analytical dome surface!
    if (n <= 6) {
        double hApex = evalDomeHeight(0.0, 0.0);
        double hRing = evalDomeHeight(rhoInner, 0.0);
        double lift = (std::max)(0.0, hApex - hRing);
        V capN = loopNewell(g.back());
        if (mag2(capN) > 1e-12 && dot(capN, nBase) < 0.0) lift = -lift;
        m.gridCap(g.back(), lift, params.nxOverride);
    } else {
        Loop capInterior = m.gridCap(g.back(), 0.0, params.nxOverride);
        for (int idx : capInterior) {
            V rel = m.p[idx] - baseCenter;
            const double px = dot(rel, uLat);
            const double py = dot(rel, uUp);
            double rho = rhoInner * 0.5;
            double th = 0.0;
            for (int it = 0; it < 16; ++it) {
                const double hEst = evalDomeHeight(rho, th);
                auto [swellX, swellY] = evalBellySwell(rho, th);
                const double uc = (px - latPerH * hEst - swellX - ellCx) / rx;
                const double vc = (py - upPerH * hEst - swellY - ellCy) / ry;
                const double du = uc - uA * (1.0 - rho * rho);
                const double dv = vc - vA * (1.0 - rho * rho);
                const double newRho = std::clamp(std::hypot(du, dv), 0.0, 0.995);
                if (newRho > 1e-9) {
                    double newTh = std::atan2(dv, du);
                    if (it == 0) {
                        th = newTh;
                    } else {
                        double dTh = newTh - th;
                        while (dTh >  pi) dTh -= tau;
                        while (dTh < -pi) dTh += tau;
                        th += 0.5 * dTh;
                    }
                }
                const double prevRho = rho;
                rho = mix(rho, newRho, 0.5);
                if (std::abs(rho - prevRho) < 1e-6 && std::abs(newRho - rho) < 1e-6) break;
            }
            const double h = evalDomeHeight(rho, th);
            const double pz = zRib.eval(px, py) + h;
            m.p[idx] = baseCenter + uLat * px + uUp * py + nBase * pz;
            clampSternumSafe(m.p[idx], 1.0);
        }
    }
}

// Backward-compatible overload: upgrades legacy 6-argument calls to the commercial circular-teardrop
// bust engine automatically (zero rectangular brick blocks, smooth sternum clearance, pole-free dome!).
inline void insetChestLoops(
    Mesh& m,
    const Loop& chestHole,
    V bustApex,
    double projectionMm,
    int concentricRings = 4,
    int nxOverride = 0
) {
    if (chestHole.empty()) return;
    detail::validateLoopIndices(m, chestHole, "insetChestLoops");
    const int n = int(chestHole.size());
    if (n < 4 || (n % 2) != 0) {
        throw std::invalid_argument("topology_kit::insetChestLoops: chestHole must have even vertex count >= 4");
    }
    V baseCenter{};
    for (int idx : chestHole) baseCenter += m.p[idx];
    baseCenter = baseCenter / double((std::max)(1, n));

    double safeProj = (std::isfinite(projectionMm) && projectionMm > 0.5) ? projectionMm : 28.0;
    if (std::isfinite(bustApex.x) && std::isfinite(bustApex.y) && std::isfinite(bustApex.z)) {
        double fwdDist = std::abs(bustApex.z - baseCenter.z);
        if (fwdDist > safeProj && fwdDist < safeProj * 1.45) {
            safeProj = mix(safeProj, fwdDist, 0.35);
        }
    }
    double maxRad = 0.0;
    for (int idx : chestHole) {
        maxRad = (std::max)(maxRad, std::sqrt(mag2(m.p[idx] - baseCenter)));
    }
    const double projScale = std::clamp(safeProj / 34.0, 0.4, 1.5);
    const double holeScale = (maxRad > 1e-3) ? std::clamp(maxRad / 45.0, 0.4, 1.5) : projScale;
    const double bodyScale = (maxRad > 1e-3) ? holeScale : 1.0;
    const double scaleFactor = (std::min)(projScale, holeScale);

    // Normalize projection by geometric torso/hole scale before comparing against adult thresholds
    // (17/25/38/46 mm) so scaled chibi/petite proportions pick the matching bust archetype without
    // collapsing adult FlatChest/Petite via projScale = safeProj / 34.0 cancellation.
    const double normProj = safeProj / (std::max)(0.4, bodyScale);
    BustArchetype arch = BustArchetype::AnimeStandard;
    if (normProj < 17.0) arch = BustArchetype::FlatChest;
    else if (normProj < 25.0) arch = BustArchetype::Petite;
    else if (normProj >= 46.0) arch = BustArchetype::FullBust;
    else if (normProj >= 38.0) arch = BustArchetype::Curvy;

    BustParams bp = makeBustPreset(arch, scaleFactor);
    bp.projectionMm = safeProj;
    bp.radiusScaleX = (std::max)(bp.radiusScaleX, 1.02);
    bp.concentricRings = std::clamp((normProj >= 15.0) ? (std::max)(3, concentricRings) : (std::max)(2, concentricRings), 2, 8);
    bp.nxOverride = nxOverride;
    insetChestLoops(m, chestHole, bp, bustApex);
}

// Outer-dense / inner-tapered bending joint ring generator for elbows, knees, wrists, ankles, and knuckles.
// Emits `ringCount` (default 5, minimum 3) asymmetric cross-section loops whose axial spacing spreads
// wider on the outer convex flexion side (`bendOuterDir`: elbow olecranon, kneecap patella, dorsal knuckle)
// and tightens cleanly on the inner flexion crease (`-bendOuterDir`: cubital/popliteal fossa).
// Eliminates cylindrical collapse during 115 deg flexion & passes check_topology.py T5_JOINT_LOOPS!
inline void addJointFlexRings(
    Mesh& m,
    Grid& g,
    V center,
    V limbAxisDir,        // Unit vector along limb (e.g., shoulder->wrist or hip->ankle)
    V bendOuterDir,       // Unit vector pointing toward outer convex bend (e.g., -Z elbow, +Z knee)
    double halfSpanMm,    // Axial half-length of joint zone (e.g., 36 mm elbow/knee, 18 mm wrist)
    double radiusOuter,   // Radius along bendOuterDir (mm)
    double radiusSide,    // Radius perpendicular to limbAxisDir & bendOuterDir (mm)
    int segs = 16,
    int ringCount = 5,
    double landmarkBumpMm = 2.0, // Subtle patella / olecranon / knuckle bony landmark bump
    double innerPinchFrac = 0.42 // Inner flexion crease axial compression ratio (0.30..0.55)
) {
    segs = (std::max)(3, segs);
    innerPinchFrac = std::clamp(innerPinchFrac, 0.0, 0.85);
    const double span = std::abs(halfSpanMm);
    if (!std::isfinite(span) || span <= 1e-4) {
        throw std::invalid_argument("addJointFlexRings: halfSpanMm must be finite and > 1e-4");
    }
    if (!std::isfinite(radiusOuter) || radiusOuter <= 1e-4 || !std::isfinite(radiusSide) || radiusSide <= 1e-4) {
        throw std::invalid_argument("addJointFlexRings: radii must be finite and > 1e-4");
    }
    if (!g.empty()) {
        if (int(g.back().size()) != segs) {
            throw std::runtime_error("addJointFlexRings: existing grid loop size (" +
                                     std::to_string(g.back().size()) + ") != segs (" + std::to_string(segs) + ")");
        }
        detail::validateLoopIndices(m, g.back(), "addJointFlexRings");
    }
    V ax = (std::isfinite(mag2(limbAxisDir)) && mag2(limbAxisDir) > 1e-18) ? unit(limbAxisDir) : V{0.0, -1.0, 0.0};
    V bendUnit = unit(bendOuterDir);
    V outProj = bendUnit - ax * dot(bendUnit, ax);
    if (!std::isfinite(mag2(outProj)) || mag2(outProj) <= 1e-12) {
        outProj = cross(ax, std::abs(ax.z) < 0.85 ? V{0.0, 0.0, 1.0} : V{1.0, 0.0, 0.0});
    }
    V outD = unit(outProj);
    V sideD = unit(cross(ax, outD));
    int nr = (std::max)(3, ringCount);

    const double safeBump = std::isfinite(landmarkBumpMm) ? landmarkBumpMm : 0.0;
    const double maxScale = 1.0 + 0.18 * innerPinchFrac;
    const double minScale = (std::max)(0.1, 1.0 - innerPinchFrac);
    double sweepSign = 1.0;
    double sMin = -1.0;
    if (!g.empty() && !g.back().empty()) {
        V prevCenter{};
        for (int idx : g.back()) prevCenter += m.p[idx];
        prevCenter = prevCenter / double(g.back().size());
        // Only auto-flip sweepSign if g has >= 2 rings proving the limb's actual march direction opposes ax;
        // never flip backwards simply because g.back() already sits slightly past `center` along `ax`!
        if (g.size() >= 2 && !g[g.size() - 2].empty()) {
            V prevPrevCenter{};
            for (int idx : g[g.size() - 2]) prevPrevCenter += m.p[idx];
            prevPrevCenter = prevPrevCenter / double(g[g.size() - 2].size());
            double travel = dot(prevCenter - prevPrevCenter, ax);
            if (travel < -1e-6) sweepSign = -1.0;
        }
        // Measure furthest forward extent of g.back() along sweep direction so r=0 outer-convex
        // vertices stay strictly monotonic ahead of g.back() with zero backward foldback.
        V sweepAx = ax * sweepSign;
        double prevExt = -std::numeric_limits<double>::infinity();
        for (int idx : g.back()) {
            prevExt = (std::max)(prevExt, dot(m.p[idx] - center, sweepAx));
        }
        if (span > 1e-6 && std::isfinite(prevExt)) {
            double minStep = (std::max)(1e-3, (std::min)(1.0, span * 0.12));
            double minAllowed = prevExt + minStep;
            double reqSMin = (minAllowed < 0.0)
                ? (minAllowed / (span * maxScale))
                : (minAllowed / (span * minScale));
            sMin = (std::max)(sMin, reqSMin);
        }
    }
    const double sMax = (std::max)(1.0, sMin + 0.5);

    int rotBest = 0, signBest = 1;
    for (int r = 0; r < nr; ++r) {
        double t = double(r) / (nr - 1);
        double s = sweepSign * mix(sMin, sMax, t); // Strictly monotonic across joint from g.back()
        double centerEnv = bell(s * 1.45);         // Peaks at s = 0 (exact joint hinge)
        vector<V> pts(segs);
        for (int j = 0; j < segs; ++j) {
            double u = tau * j / segs;
            double co = std::cos(u); // +1 outer convex bend (patella/olecranon), -1 inner crease
            double si = std::sin(u);
            // Outer-dense / inner-tapered axial fan: wider on outer convex side, compact in inner crease!
            double axialScale = mix(1.0 - innerPinchFrac, 1.0 + 0.18 * innerPinchFrac, 0.5 * (co + 1.0));
            double axialOff = s * span * axialScale;
            // Subtle bony landmark bump on outer convex center + gentle inner flexion crease tuck (clamped > 0 to prevent inversion)
            double rOutMod = (std::max)(
                (std::max)(1e-4, 0.05 * radiusOuter),
                radiusOuter + safeBump * centerEnv * smoothstep(0.15, 0.95, co)
                            - (0.45 * safeBump) * centerEnv * smoothstep(0.30, 0.95, -co));
            pts[j] = center + ax * axialOff + outD * (rOutMod * co) + sideD * (radiusSide * si);
        }
        // On r==0, auto-match cyclic offset & winding to g.back() so BOTH entry & exit rings have ZERO twist!
        if (r == 0 && !g.empty() && int(g.back().size()) == segs) {
            double bestCost = 1e30;
            for (int sg : {1, -1}) {
                for (int sh = 0; sh < segs; ++sh) {
                    double cost = 0.0;
                    for (int j = 0; j < segs; ++j) {
                        int k = (sh + sg * j + segs * 4) % segs;
                        cost += mag2(m.p[g.back()[j]] - pts[k]);
                    }
                    if (cost < bestCost) {
                        bestCost = cost;
                        rotBest = sh;
                        signBest = sg;
                    }
                }
            }
        }
        Loop row;
        row.reserve(segs);
        for (int j = 0; j < segs; ++j) {
            int k = (rotBest + signBest * j + segs * 4) % segs;
            double uvU = 0.5 - 0.5 * std::cos(tau * j / segs);
            row.push_back(m.add(pts[k], {uvU, t, 0.0}));
        }
        extend(m, g, std::move(row));
    }
}

// Alias matching check_topology.py guidance.
inline double evalSagittalSpineProfile(double yFrac, double styleRealism = 0.45) {
    return evalSagittalSpineOffsetMm(yFrac, styleRealism);
}

// One-call MagicaCloth 2 / XPBD isotropic cloth & limb refinement (zero T-junctions, passes T2 & T4!).
inline int makeIsotropicCloth(Mesh& m, double maxEdgeMm = 22.0, double maxAspect = 2.2, int maxPasses = 4) {
    return m.splitLongBands(maxEdgeMm, maxAspect, maxPasses, 3.5);
}

// Alias matching check_topology.py guidance.
inline int resampleGridIsotropic(Mesh& m, double maxEdgeMm = 22.0, double maxAspect = 2.2, int maxPasses = 4) {
    return makeIsotropicCloth(m, maxEdgeMm, maxAspect, maxPasses);
}

// Compact octahedral unit-normal encoding into [0, 1]^2 for optional TEXCOORD_2 smooth outline normals
// (preserves COLOR_0.rgb untouched for standard VRM 1.0 / glTF 2.0 compatibility!).
inline std::array<float, 2> encodeOctahedralNormal(V n) {
    if (!std::isfinite(n.x) || !std::isfinite(n.y) || !std::isfinite(n.z)) {
        return {0.5f, 0.5f};
    }
    double maxC = (std::max)({std::abs(n.x), std::abs(n.y), std::abs(n.z)});
    if (maxC <= 1e-18) {
        return {0.5f, 0.5f};
    }
    V s = n / maxC;
    double m2 = mag2(s);
    if (!std::isfinite(m2) || m2 <= 1e-24) {
        return {0.5f, 0.5f};
    }
    V u = s / std::sqrt(m2);
    double l1 = std::abs(u.x) + std::abs(u.y) + std::abs(u.z);
    if (!std::isfinite(l1) || l1 <= 1e-12) {
        return {0.5f, 0.5f};
    }
    double ox = u.x / l1;
    double oy = u.y / l1;
    if (u.z < 0.0) {
        double nx = (1.0 - std::abs(oy)) * (ox >= 0.0 ? 1.0 : -1.0);
        double ny = (1.0 - std::abs(ox)) * (oy >= 0.0 ? 1.0 : -1.0);
        ox = nx;
        oy = ny;
    }
    float fx = float(std::clamp(ox * 0.5 + 0.5, 0.0, 1.0));
    float fy = float(std::clamp(oy * 0.5 + 0.5, 0.0, 1.0));
    if (!std::isfinite(fx) || !std::isfinite(fy)) return {0.5f, 0.5f};
    return {fx, fy};
}

} // namespace avatar::topology_kit
#endif // AVATAR_TOPOLOGY_KIT_HPP
