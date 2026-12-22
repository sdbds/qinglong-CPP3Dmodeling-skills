#pragma once
#ifndef AVATAR_HAND_TEMPLATE_HPP
#define AVATAR_HAND_TEMPLATE_HPP
// Commercial-Grade Parametric Anime Base Hand Quad-Cage Module (C++17, built on subdiv.hpp)
//
// Provides a reusable, 100% character-agnostic commercial anime 5-finger hand foundation
// (all coordinates in millimetres, right-handed, +Y up, +Z forward) calibrated to
// production game/anime hand anatomy:
//   - Zero-star-pole all-quad topology (max vertex valence <= 6 across the entire cage,
//     0 triangles, 0 T-junctions, 0 non-manifold edges, 0.000 mm L/R mirror symmetry).
//   - Exact 16-vertex open wrist boundary ring (subdivides to 32 verts at level 1) for
//     C2-continuous Catmull-Clark welding directly onto any forearm loop via attachToBody()
//     or bridge(), plus optional closed wrist cap for standalone Stage 3 inspection.
//   - True 3D anatomical palm: smooth transverse dorsal metacarpal arch, subtle palmar
//     hollow, lush rounded thenar eminence (thumb muscle pad), soft hypothenar cushion,
//     and clean all-quad 3->1 metacarpal flow transitions (28 distal knuckle verts -> 16 wrist).
//   - True 3D opposed anatomical thumb branching directly from the radial-palmar border
//     of the proximal palm (never a flat coplanar 90-degree cutout or overhanging flap!):
//     natural radial abduction, downward palmar opposition drop, ~45 deg axial pronation
//     roll so the thumbnail faces dorsal-radially, and a smooth U-shaped purlicue web.
//   - 4 slender tapered anime fingers (8-vert cage -> 16-vert smooth subdivision rings,
//     pre-compensated for Catmull-Clark radial shrinkage) with arched knuckle heights,
//     sloped dorsal-to-palmar interdigital webs, subtle mid-phalanx waist tapering,
//     3-ring outer-dense/inner-tight flex knuckles (Stage 5 fist-ready), crisp recessed
//     cuticle/nail-fold grooves with convex sculpted almond nail plates (tagged with
//     semantic face group = GroupNail), and pole-free gridCap() rounded fingertips.
//   - Outputs all 16 exact VRM 1.0 Humanoid hand/finger joint landmarks (wrist + 3 thumb +
//     4x3 finger joints + 5 fingertips) dead-center inside every sculpted knuckle loop.
//   - UV Layout: Stage 3 / base single-vertex welded quad cage assigns mutually disjoint
//     partitioned planar finger UV bands across `uv.y` (`thumb: [0.03, 0.18]`,
//     `index: [0.22, 0.37]`, `middle: [0.41, 0.56]`, `ring: [0.60, 0.75]`,
//     `pinky: [0.79, 0.94]`, smooth continuous palm/wrist across `[0.03, 0.955]`, and
//     `uv.x` increasing monotonically from wrist `0.04` -> palm `0.38` -> fingertip `0.985`),
//     eliminating cross-finger overlap & vertical side streaks; Stage 4 high-res texture baking
//     re-unwraps via `uv_harmonic.hpp` into seam-cut dorsal/palmar islands.
//
// Usage (Unified Body Cage Weld - RECOMMENDED):
//   avatar::hand_template::HandParams hp;
//   hp.wristCenter  = {550.0, 1340.0, 0.0};
//   hp.sideSign     = +1.0; // +1 = character left (+X), -1 = character right (-X)
//   hp.handLength   = 162.0;
//   hp.subdivLevels = 0;    // Weld raw 16-vert cage to forearm, then subdivide Body once!
//   auto handL = avatar::hand_template::attachToBody(bodyMesh, leftForearmEndLoop, hp);
//
// Usage (Standalone Subdivided Hand):
//   hp.subdivLevels  = 1;
//   hp.openWristLoop = false;
//   auto pack = avatar::hand_template::build(hp);

#include "subdiv.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace avatar::hand_template {

enum HandFaceGroup : int {
    GroupSkin = 0,
    GroupNail = 1,
};

inline double rad(double deg) { return deg * pi / 180.0; }
inline double smooth(double a, double b, double x) {
    if (std::abs(b - a) <= 1e-12) return (x >= b) ? 1.0 : 0.0;
    double t = sat((x - a) / (b - a));
    return t * t * (3.0 - 2.0 * t);
}
inline double gauss(double x, double w) {
    if (!std::isfinite(w)) return 0.0;
    const double aw = std::abs(w);
    if (aw <= 1e-12) return 0.0;
    return bell(x / (std::max)(aw, 1e-12));
}

struct HandParams {
    // Placement & orientation (mm, Y-up, +Z forward)
    V      wristCenter   = {550.0, 1340.0, 0.0}; // World position of wrist joint center
    double sideSign      = +1.0;                 // +1.0 = character left (+X), -1.0 = character right (-X)

    // Optional custom orthonormal frame for A-pose / angled arms.
    // Leave at (0,0,0) for standard T-pose:
    //   outward = (+sideSign, 0, 0), dorsal = (0, +1, 0), radial/thumb = (0, 0, +1).
    V      axisOutward   = {0.0, 0.0, 0.0};      // Wrist -> middle fingertip direction
    V      axisDorsal    = {0.0, 0.0, 0.0};      // Back-of-hand outward normal
    V      axisRadial    = {0.0, 0.0, 0.0};      // Thumb-side (+Z in standard T-pose)

    // Primary anatomical envelope (all internal offsets scale proportionally with handLength)
    double handLength    = 162.0; // Wrist center to middle fingertip (mm; female anime ~152-168, male ~175-195)
    double palmWidthFrac = 0.435; // Palm width across knuckles / handLength (~70.5 mm at 162 mm)
    double palmThickFrac = 0.148; // Central palm dorsal-palmar thickness / handLength (~24.0 mm)

    // Wrist cross-section radii (mm; <= 0 auto-scales proportionally from handLength)
    double wristRadiusDorsal = 0.0;  // Half-thickness along dorsal/palmar axis (auto ~17.0 mm at 162 mm)
    double wristRadiusRadial = 0.0;  // Half-width along radial/ulnar axis (auto ~23.5 mm at 162 mm)
    double wristSleeveLenMm  = 18.0; // Proximal wrist transition length behind wrist crease (auto-scaled)

    // Stylization & anatomical refinement
    double fingerSlenderness     = 0.96;  // 0.85 = ultra-delicate anime, 0.96 = commercial anime, 1.15 = male
    double knuckleDefinition     = 0.48;  // 0.0 = smooth chibi, 0.48 = commercial anime, 1.0 = defined knuckles
    double nailReliefMm          = 0.85;  // Sculpted nailbed groove + convex nail plate relief (0.0 = smooth)
    double nailLengthFrac        = 1.00;  // 0.75 = short trimmed, 1.0 = natural anime, 1.25 = manicured almond

    // True 3D thumb opposition & natural T-pose finger relaxation
    double thumbAbductionDeg      = 35.0; // Radial splay angle in palm plane (28..45 deg; zero 90-deg hook!)
    double thumbPalmarDropDeg     = 20.0; // Downward palmar opposition angle below palm plane (12..32 deg)
    double thumbOppositionRollDeg = 48.0; // Axial pronation roll so thumb pad faces fingers & nail faces forward-up
    double fingerSplayDeg         = 3.8;  // Gentle gap between adjacent fingers (clean baking/gloves/skinning)
    double naturalCurlDeg         = 3.5;  // Subtle relaxed palmar curl per phalanx (0.0 for ruler-straight T-pose)

    // Topology & seam integration
    bool   openWristLoop = true;  // True leaves wrist ring open (for forearm bridge); false caps with gridCap()
    int    subdivLevels  = 1;     // 0 = raw 16-wrist all-quad cage (for unified Body subdiv), 1 = ~4,400 tris hero
};

struct FingerJoints {
    V proximal{};     // MCP (or thumb CMC metacarpal)
    V intermediate{}; // PIP (or thumb MCP proximal)
    V distal{};       // DIP (or thumb IP distal)
    V tip{};          // Fingertip apex
};

struct HandPack {
    Mesh         mesh{"Hand"};
    Loop         wristLoop{}; // Ordered boundary vertex indices around wrist (16 * 2^subdivLevels verts)
    V            wrist{};
    FingerJoints thumb{};
    FingerJoints index{};
    FingerJoints middle{};
    FingerJoints ring{};
    FingerJoints little{};
};

namespace detail {

struct HandFrame {
    V    origin{};
    V    uAxis{}; // Wrist -> fingertips
    V    vAxis{}; // Dorsal (+Y in standard T-pose)
    V    wAxis{}; // Radial / thumb (+Z in standard T-pose)
    bool mirrored = false;

    V toWorld(V loc) const {
        return origin + uAxis * loc.x + vAxis * loc.y + wAxis * loc.z;
    }
};

inline HandFrame resolveFrame(const HandParams& p) {
    HandFrame f;
    f.origin = p.wristCenter;
    double s = (p.sideSign < 0.0) ? -1.0 : 1.0;

    V u = (mag2(p.axisOutward) > 1e-12) ? unit(p.axisOutward) : V{s, 0.0, 0.0};
    V vDorsProj{};
    if (mag2(p.axisDorsal) > 1e-12) {
        V dInit = unit(p.axisDorsal);
        vDorsProj = dInit - u * dot(dInit, u);
    }
    V wRadProj{};
    if (mag2(p.axisRadial) > 1e-12) {
        V rInit = unit(p.axisRadial);
        wRadProj = rInit - u * dot(rInit, u);
    }

    V v, w;
    if (mag2(vDorsProj) > 1e-12) {
        v = unit(vDorsProj);
        V wNat = unit(cross(u, v));
        if (mag2(wRadProj) > 1e-12) {
            V wOrth = wRadProj - v * dot(wRadProj, v);
            w = (mag2(wOrth) > 1e-12) ? unit(wOrth) : (wNat * s);
        } else {
            w = wNat * s;
        }
    } else if (mag2(wRadProj) > 1e-12) {
        w = unit(wRadProj);
        v = unit(cross(w, u) * s);
    } else {
        // Shortest-arc parallel transport from canonical T-pose (u0 = {s,0,0}, v0 = {0,1,0}, w0 = {0,0,1}):
        //   - Exact dorsal = {-u.y*s, u.x*s, 0}, thumb = {0,0,+1} everywhere in the XY coronal plane
        //     (T-pose, A-pose, arm-down, crossed-inward, overhead) with ZERO XY collinearity singularity.
        //   - Exact dorsal = {0,+1,0}, thumb = {-u.z*s, 0, u.x*s} everywhere in the XZ horizontal plane
        //     (including arm-forward +Z), and C-infinity smooth across all of S^2 \ {(-s, 0, 0)}.
        const double denom = 1.0 + s * u.x;
        if (denom > 1e-6) {
            const double invD = 1.0 / denom;
            V vTrans{
                -(s + u.x) * u.y * invD,
                1.0 - u.y * u.y * invD,
                -u.z * u.y * invD
            };
            V vOrth = vTrans - u * dot(vTrans, u);
            v = (mag2(vOrth) > 1e-12) ? unit(vOrth) : V{0.0, 1.0, 0.0};
        } else {
            // Isolated antipole u == (-s, 0, 0) (horizontal forearm crossed straight across torso):
            // match the horizontal forward-cross limit (dorsal +Y, thumb -Z).
            V vOrth = V{0.0, 1.0, 0.0} - u * u.y;
            v = (mag2(vOrth) > 1e-12) ? unit(vOrth) : V{0.0, 0.0, 1.0};
        }
        w = unit(cross(u, v)) * s;
    }

    f.uAxis = u;
    f.vAxis = v;
    f.wAxis = w;
    f.mirrored = (dot(cross(u, v), w) < 0.0);
    return f;
}

inline double scaleL(const HandParams& p) { return (std::max)(0.2, p.handLength / 162.0); }

inline void emitQuad(Mesh& m, int a, int b, int c, int d, bool mirrored, int grp = GroupSkin) {
    size_t cur = m.cursor();
    if (mirrored) m.quad(a, d, c, b);
    else m.quad(a, b, c, d);
    if (grp != 0) m.mark(cur, grp);
}

inline void emitStrip(Mesh& m, const Loop& distal, const Loop& prox, bool mirrored, int grp = GroupSkin) {
    if (distal.size() != prox.size()) {
        throw std::runtime_error("hand_template::emitStrip: loop size mismatch (" +
                                 std::to_string(distal.size()) + " vs " + std::to_string(prox.size()) + ")");
    }
    int n = int(distal.size());
    for (int i = 0; i < n; ++i) {
        emitQuad(m, distal[i], at(distal, i + 1), at(prox, i + 1), prox[i], mirrored, grp);
    }
}

// Compute smooth anatomical palm surface point in local (u, v, w) space.
//   u in [-wristSleeve..knuckleU]: longitudinal position (0 = wrist crease, ~80 = knuckles)
//   s in [-1..+1]: lateral parameter (+1 = radial/index edge, -1 = ulnar/pinky edge)
//   ySign in [-1..+1]: +1 dorsal, 0 mid-edge, -1 palmar
inline V evalPalmPoint(const HandParams& p, double u, double s, double ySign) {
    double S = scaleL(p);
    double effLen = 162.0 * S;
    double palmW = effLen * (std::max)(0.15, p.palmWidthFrac); // ~70.5 mm at 162 mm
    double palmT = effLen * (std::max)(0.05, p.palmThickFrac); // ~24.0 mm at 162 mm
    double wrV = (p.wristRadiusDorsal > 0.0) ? p.wristRadiusDorsal : (17.0 * S);
    double wrW = (p.wristRadiusRadial > 0.0) ? p.wristRadiusRadial : (23.5 * S);

    double uRaw = u / (80.0 * S);
    double uNorm = sat(uRaw); // 0 at wrist crease, 1 at knuckle line
    double proxFade = smooth(-0.08, 0.12, uRaw);

    // 1. Sleek tapered palm silhouette:
    //    - Radial (+s) widens smoothly at proximal thenar (uNorm ~0.2..0.5) and tucks neatly into
    //      the index metacarpal at knuckles (ZERO overhanging shelf above thumb!).
    //    - Ulnar (-s) glides in a single smooth curve from wrist -> hypothenar -> pinky knuckle
    //      (ZERO sudden lateral bulge!).
    double halfW = mix(wrW, palmW * 0.50, smooth(0.0, 0.88, uNorm));
    double radialThenarFlare = 3.2 * S * gauss(uNorm - 0.34, 0.28) * smooth(0.15, 1.0, s) * proxFade;
    double radialIndexTuck   = -2.2 * S * smooth(0.55, 1.0, uNorm) * smooth(0.40, 1.0, s);
    double ulnarSmoothTaper  = -3.4 * S * smooth(0.50, 1.0, uNorm) * smooth(0.35, 1.0, -s);
    double w = s * halfW + radialThenarFlare + radialIndexTuck + ulnarSmoothTaper;

    // 2. Smooth dorsal-palmar thickness envelope (sleek continuous transition to finger roots!)
    double halfT = mix(wrV, palmT * 0.50, smooth(0.0, 0.32, uNorm));
    halfT = mix(halfT, palmT * 0.42, smooth(0.45, 1.0, uNorm));

    // Rounded elliptical cross-section along lateral parameter s
    double edgeRound = std::sqrt((std::max)(0.08, 1.0 - 0.82 * s * s));
    double v = ySign * halfT * edgeRound;

    // 3. Gentle transverse dorsal metacarpal arch (middle highest, pinky softly lowered)
    double archStrength = smooth(0.08, 0.95, uNorm);
    double transArch = (2.2 * S * (1.0 - s * s) - 2.0 * S * smooth(0.25, 1.0, -s)) * archStrength;
    // Smooth gentle dorsal slope toward knuckle line (eliminates abrupt step-down on side profile!)
    double dorsalSlope = -2.2 * S * smooth(0.50, 1.0, uNorm) * smooth(0.0, 1.0, ySign);
    v += transArch + dorsalSlope;

    // 4. Anatomical palmar relief (thenar eminence, hypothenar pad, palmar hollow, distal pad)
    double palmMask = smooth(0.0, 0.72, -ySign);
    double dorsMask = smooth(0.0, 0.72, ySign);
    // Lush thenar eminence on radial-palmar proximal half (faded smoothly to zero at wrist boundary)
    double thenar = gauss(uNorm - 0.32, 0.28) * smooth(-0.05, 0.85, s) * proxFade;
    v -= 5.8 * S * thenar * palmMask;
    w += 2.2 * S * thenar * palmMask;
    // Soft hypothenar cushion along ulnar-palmar border
    double hypo = gauss(uNorm - 0.42, 0.30) * smooth(0.15, 0.95, -s) * proxFade;
    v -= 2.8 * S * hypo * palmMask;
    // Subtle central palmar hollow
    double hollow = gauss(uNorm - 0.56, 0.22) * gauss(s + 0.06, 0.42);
    v += 2.0 * S * hollow * palmMask;
    // Distal palmar knuckle cushion
    double distPad = gauss(uNorm - 0.88, 0.15) * (1.0 - 0.30 * s * s);
    v -= 1.6 * S * distPad * palmMask;

    // 5. Subtle dorsal anatomy (ulnar styloid & soft metacarpal knuckles)
    double styloid = gauss(uRaw - 0.02, 0.12) * smooth(0.45, 1.0, -s);
    v += 1.2 * S * p.knuckleDefinition * styloid * dorsMask;
    double dorsKnuck = gauss(uNorm - 0.95, 0.11) * (1.0 - 0.40 * s * s);
    v += 1.2 * S * p.knuckleDefinition * dorsKnuck * dorsMask;

    // 6. Longitudinal arched knuckle line (middle furthest, pinky stepped back)
    double knuckArc = 0.0;
    knuckArc +=  2.2 * S * gauss(s - 0.18, 0.36);
    knuckArc -=  2.8 * S * smooth(0.45, 1.00, s);
    knuckArc -=  9.5 * S * std::pow(smooth(-0.15, -1.00, s), 1.35);
    double webSlope = 3.0 * S * smooth(0.62, 1.0, uNorm) * smooth(0.0, 1.0, -ySign);

    double uOut = u + knuckArc * smooth(0.32, 1.0, uNorm) + webSlope;
    return V{uOut, v, w};
}

// Partitioned planar UV strip specification per digit on the single-vertex welded quad cage.
// Stage 3/base cage keeps every digit inside its own mutually disjoint [vMin, vMax] uv.y band
// (side seam verts k=3,7 stay at vMax/vMin with zero cross-finger overlap); Stage 4 high-res
// texture baking splits dorsal/palmar islands via `uv_harmonic.hpp`.
struct DigitUV {
    double vD0    = 0.2420;
    double vD1    = 0.3480;
    double vP0    = 0.2420;
    double vP1    = 0.3480;
    double vSeam3 = 0.3700;
    double vSeam7 = 0.2200;
};

inline DigitUV makeBandDigitUV(double vMin, double vMax) {
    constexpr double kCos45 = 0.7071067811865475;
    double vMid  = 0.5 * (vMin + vMax);
    double vHalf = 0.5 * (vMax - vMin);
    double vRad  = vMid - kCos45 * vHalf;
    double vUln  = vMid + kCos45 * vHalf;
    return DigitUV{vRad, vUln, vRad, vUln, vMax, vMin};
}

// 8-vertex cross-section ring around a finger/thumb:
//   0: dorsal-radial (-45 deg), 1: dorsal-mid (0 deg), 2: dorsal-ulnar (+45 deg),
//   3: ulnar-mid (+90 deg), 4: palmar-ulnar (+135 deg), 5: palmar-mid (180 deg),
//   6: palmar-radial (-135 deg), 7: radial-mid (-90 deg).
inline Loop makeDigitRing8(
    Mesh& m, const HandFrame& frm, V center, V D, V R,
    double rW, double rT, double dorsalFlat, double nailArch, double palmarPad,
    double uvU, const DigitUV& uvSpec
) {
    static constexpr double kAng[8] = {
        -0.25 * pi,  0.0,  0.25 * pi,  0.50 * pi,
         0.75 * pi,  pi,  -0.75 * pi, -0.50 * pi
    };
    const double tvRing[8] = {
        uvSpec.vD0,
        0.5 * (uvSpec.vD0 + uvSpec.vD1),
        uvSpec.vD1,
        uvSpec.vSeam3,
        uvSpec.vP1,
        0.5 * (uvSpec.vP0 + uvSpec.vP1),
        uvSpec.vP0,
        uvSpec.vSeam7
    };
    Loop ring;
    ring.reserve(8);
    for (int k = 0; k < 8; ++k) {
        double c = std::cos(kAng[k]); // +1 dorsal, -1 palmar
        double s = std::sin(kAng[k]); // +1 ulnar (-R), -1 radial (+R)

        double dCoord = c * rT;
        double rCoord = -s * rW;

        if (c > 0.0) {
            // Nailbed lateral groove recess (k=0,2) + raised convex nail arch (k=1)
            if (k == 0 || k == 2) {
                dCoord -= dorsalFlat;
                if (dorsalFlat > 0.0) rCoord *= 0.94;
            } else if (k == 1) {
                dCoord += nailArch - dorsalFlat * 0.15;
            }
        } else if (c < 0.0) {
            double padW = (k == 5) ? 1.0 : 0.58;
            dCoord -= palmarPad * padW;
        }

        V loc = center + D * dCoord + R * rCoord;
        ring.push_back(m.add(frm.toWorld(loc), V{uvU, tvRing[k], 0.0}));
    }
    return ring;
}

struct DigitSpec {
    double lProx = 34.0;
    double lInter = 20.5;
    double lDist = 17.0;
    double rBaseW = 7.8, rBaseT = 7.4;
    double rPipW = 6.7,  rPipT = 6.3;
    double rDipW = 5.7,  rDipT = 5.3;
    double rTipW = 4.6,  rTipT = 3.9;
    double splayDeg = 0.0;      // Yaw in (u, w) plane (+ toward radial/+w, - toward ulnar/-w)
    double mcpCurlDeg = 3.5;    // Subtle downward palmar droop at MCP
    double pipCurlDeg = 4.5;    // Subtle downward palmar droop at PIP
    double dipCurlDeg = 2.5;    // Subtle downward palmar droop at DIP
    double tipUpturnDeg = 0.0;  // Optional gentle thumb tip dorsal lift
    double rollDeg = 0.0;       // Axial roll around tangent (+ rolls dorsal toward radial)
    bool   isThumb = false;
};

struct DigitTrack {
    Loop proxRing{};
    Loop interRing{};
    Loop distRing{};
    int  tipVert = -1;
};

// Extrude a complete 8-vertex quad-cage finger (or thumb) from its welded root loop,
// with 3-ring outer-dense/inner-tight flex joints, crisp sculpted cuticle recess &
// convex almond nail plate, and pole-free gridCap() rounded fingertip.
inline FingerJoints extrudeDigit(
    Mesh& m, const HandFrame& frm, const HandParams& p,
    const Loop& rootLoop, V mcpCenter, V initDir, V initDorsal,
    const DigitSpec& ds, double uvUStart, double uvUEnd, const DigitUV& uvSpec,
    DigitTrack* trackOut = nullptr
) {
    double S = scaleL(p);
    double sl = (std::max)(0.25, p.fingerSlenderness);
    double slSqrt = std::sqrt(sl);
    double kd = p.knuckleDefinition;
    double nr = (std::max)(0.0, p.nailReliefMm) * S;
    double nl = std::clamp(p.nailLengthFrac, 0.4, 1.5);

    V T0 = unit(initDir);
    V D0 = unit(initDorsal - T0 * dot(initDorsal, T0));
    V R0 = unit(cross(T0, D0));

    double sy = rad(ds.splayDeg);
    V T1 = unit(T0 * std::cos(sy) + R0 * std::sin(sy));
    V R1 = unit(R0 * std::cos(sy) - T0 * std::sin(sy));
    V D1 = D0;

    auto applyRoll = [&](V& D, V& R, double deg) {
        double a = rad(deg);
        V Dn = unit(D * std::cos(a) + R * std::sin(a));
        V Rn = unit(R * std::cos(a) - D * std::sin(a));
        D = Dn; R = Rn;
    };
    auto pitchDown = [&](V& T, V& D, double deg) {
        double a = rad(deg);
        V Tn = unit(T * std::cos(a) - D * std::sin(a));
        V Dn = unit(D * std::cos(a) + T * std::sin(a));
        T = Tn; D = Dn;
    };

    V T_p = T1, D_p = D1, R_p = R1;
    applyRoll(D_p, R_p, ds.rollDeg * 0.65);
    pitchDown(T_p, D_p, ds.mcpCurlDeg);

    V jProx = mcpCenter;
    V jInter = jProx + T_p * ds.lProx;

    V T_m = T_p, D_m = D_p, R_m = R_p;
    applyRoll(D_m, R_m, ds.rollDeg * 0.25);
    pitchDown(T_m, D_m, ds.pipCurlDeg);
    V jDist = jInter + T_m * ds.lInter;

    V T_d = T_m, D_d = D_m, R_d = R_m;
    applyRoll(D_d, R_d, ds.rollDeg * 0.10);
    pitchDown(T_d, D_d, ds.dipCurlDeg - ds.tipUpturnDeg);
    V jTip = jDist + T_d * ds.lDist;

    struct RingSample {
        V center, D, R;
        double rW, rT;
        double dorsalFlat = 0.0;
        double nailArch = 0.0;
        double palmarPad = 0.0;
        double uvU = 0.0;
        bool   isNailBand = false;
    };
    std::vector<RingSample> samples;
    samples.reserve(10);

    auto addSegSample = [&](V c, V D, V R, double rW, double rT,
                            double df, double na, double pp, bool nail = false) {
        double rWs = rW * sl;
        double rTs = rT * sl;
        double dfClamped = (std::min)((std::max)(0.0, df) * slSqrt, 0.45 * 0.70710678 * rTs);
        double naClamped = std::clamp(na * slSqrt, -0.45 * rTs, 0.45 * rTs);
        double ppScaled  = pp * sl;
        samples.push_back({c, D, R, rWs, rTs, dfClamped, naClamped, ppScaled, 0.0, nail});
    };

    double rPipBump = 0.45 * S * kd;
    double rDipBump = ds.isThumb ? 0.0 : (0.35 * S * kd);
    size_t interSampleIdx = 0;
    size_t distSampleIdx  = 0;

    // 1. Proximal phalanx: tight MCP distal collar -> delicate waist -> 3-ring PIP flex joint
    double maxRootHalfW = 1e9;
    if (!ds.isThumb && rootLoop.size() == 8) {
        V spanW = m.p[rootLoop[7]] - m.p[rootLoop[3]];
        V spanLoc{dot(spanW, frm.uAxis), dot(spanW, frm.vAxis), dot(spanW, frm.wAxis)};
        double rootHalfW = 0.5 * std::abs(dot(spanLoc, R_p));
        if (std::isfinite(rootHalfW) && rootHalfW > 1e-3) {
            maxRootHalfW = (rootHalfW * 0.96) / sl;
        }
    }
    // Smoothly ramp root lateral half-width clamp along proximal/PIP/DIP rings so narrow palms
    // with thick fingers never balloon past neighboring sockets at samples[2] or form tall vertical blades.
    auto clampWidthAndThick = [&](double rawW, double rawT, double limScale) -> std::pair<double, double> {
        double limW = maxRootHalfW * limScale;
        double cw = (std::min)(rawW, limW);
        double ct = (cw < rawW) ? (std::min)(rawT, cw * 1.25) : rawT;
        return {cw, ct};
    };

    // High-curl palmar crease foldover protection (inactive for standard T-pose curl <= 18-20 deg!)
    const double mcpCurlPos = (std::max)(0.0, ds.mcpCurlDeg);
    const double pipCurlPos = (std::max)(0.0, ds.pipCurlDeg);
    const double dipCurlPos = (std::max)(0.0, ds.dipCurlDeg);
    const double mcpCurlW = ds.isThumb ? 0.0 : smooth(18.0, 45.0, mcpCurlPos);
    const double pipCurlW = ds.isThumb ? 0.0 : smooth(20.0, 48.0, pipCurlPos);
    const double dipCurlW = ds.isThumb ? 0.0 : smooth(20.0, 48.0, dipCurlPos);
    const double mcpPalmarScale = 1.0 - 0.80 * mcpCurlW;
    const double pipPalmarScale = 1.0 - 0.85 * pipCurlW;
    const double dipPalmarScale = 1.0 - 0.85 * dipCurlW;

    double tCollar = 0.14;
    if (!ds.isThumb) {
        // Measure actual local lateral half-width of the welded knuckle socket so thick/male presets
        // (fingerSlenderness >= 1.15, narrow palms) never bulge samples[0..2] into neighboring MCP webs.
        auto [collarRW, collarRT] = clampWidthAndThick(
            mix(ds.rBaseW, ds.rPipW, 0.14) * 0.99,
            mix(ds.rBaseT, ds.rPipT, 0.14) * 0.99,
            1.00
        );
        const double collarCreaseRT = collarRT * (1.0 - 0.18 * mcpCurlW);
        const double mcpDorsShift = 0.14 * (collarRT * sl) * mcpCurlW;
        if (mcpCurlW > 1e-6) {
            const double mcpSafeD = (collarRT * sl) * std::sin(0.5 * rad((std::min)(120.0, mcpCurlPos))) * 2.4 + 1.2 * S;
            const double tCollarRaw = std::clamp(mcpSafeD / (std::max)(1.0, ds.lProx), 0.14, 0.36);
            tCollar = mix(0.14, tCollarRaw, mcpCurlW);
        }
        V D_collar = (mcpCurlW > 1e-6) ? unit(mix(D_p, D1, 0.55 * mcpCurlW)) : D_p;
        addSegSample(
            mix(jProx, jInter, tCollar) + D_collar * mcpDorsShift, D_collar, R_p,
            collarRW, collarCreaseRT,
            0.0, 0.0, 0.25 * S * mcpPalmarScale
        );
    }
    {
        auto [waistRW, waistRT] = clampWidthAndThick(
            mix(ds.rBaseW, ds.rPipW, 0.44) * 0.95,
            mix(ds.rBaseT, ds.rPipT, 0.44) * 0.96,
            1.06
        );
        double tWaist = (std::max)(mix(0.44, 0.50, mcpCurlW), tCollar + 0.14);
        addSegSample(
            mix(jProx, jInter, tWaist), D_p, R_p,
            waistRW, waistRT,
            0.0, 0.0, 0.55 * S * (std::min)(mcpPalmarScale, pipPalmarScale)
        );
    }
    V D_pipMid = unit(D_p + D_m);
    V R_pipMid = unit(R_p + R_m);
    auto [prePipRW, prePipRT] = clampWidthAndThick(ds.rPipW * 0.98, ds.rPipT * 0.98, 1.16);
    auto [pipRW, pipRT] = clampWidthAndThick(ds.rPipW + 0.34 * rPipBump, ds.rPipT + 0.62 * rPipBump, 1.24);
    double pipCreaseRT = pipRT * (1.0 - 0.22 * pipCurlW);
    double pipDorsShift = 0.18 * (pipRT * sl) * pipCurlW;
    double pipPalmarEff = (std::max)(0.1, pipCreaseRT * sl - pipDorsShift);
    double pipSafeD = pipPalmarEff * std::sin(0.5 * rad((std::min)(120.0, pipCurlPos))) * 1.18 + 0.55 * S;
    double tPrePip = (pipCurlW > 1e-6)
        ? std::clamp(1.0 - pipSafeD / (std::max)(1.0, ds.lProx), 0.56, 0.84)
        : 0.84;
    double tPostPip = ds.isThumb
        ? 0.46
        : ((pipCurlW > 1e-6)
            ? std::clamp(pipSafeD / (std::max)(1.0, ds.lInter), 0.26, 0.46)
            : 0.26);

    addSegSample(
        mix(jProx, jInter, tPrePip), D_p, R_p,
        prePipRW, prePipRT,
        0.0, 0.16 * rPipBump, 0.22 * S * pipPalmarScale
    );
    interSampleIdx = samples.size();
    addSegSample(
        jInter + D_pipMid * pipDorsShift, D_pipMid, R_pipMid,
        pipRW, pipCreaseRT,
        0.0, 0.85 * rPipBump, 0.0
    );
    {
        auto [postPipRW, postPipRT] = clampWidthAndThick(
            mix(ds.rPipW, ds.rDipW, ds.isThumb ? 0.46 : 0.22),
            mix(ds.rPipT, ds.rDipT, ds.isThumb ? 0.46 : 0.22),
            1.28
        );
        addSegSample(
            mix(jInter, jDist, tPostPip), D_m, R_m,
            postPipRW, postPipRT,
            0.0, 0.12 * rPipBump, 0.32 * S * pipPalmarScale
        );
    }

    // 2. Intermediate phalanx (or thumb distal shaft): subtle waist -> DIP flex joint
    if (!ds.isThumb) {
        V D_dipMid = unit(D_m + D_d);
        V R_dipMid = unit(R_m + R_d);
        auto [preDipRW, preDipRT] = clampWidthAndThick(
            mix(ds.rPipW, ds.rDipW, 0.76) * 0.96,
            mix(ds.rPipT, ds.rDipT, 0.76) * 0.97,
            1.30
        );
        auto [dipRW, dipRT] = clampWidthAndThick(ds.rDipW + 0.30 * rDipBump, ds.rDipT + 0.52 * rDipBump, 1.32);
        double dipCreaseRT = dipRT * (1.0 - 0.20 * dipCurlW);
        double dipDorsShift = 0.16 * (dipRT * sl) * dipCurlW;
        double dipPalmarEff = (std::max)(0.1, dipCreaseRT * sl - dipDorsShift);
        double dipSafeD = dipPalmarEff * std::sin(0.5 * rad((std::min)(120.0, dipCurlPos))) * 1.18 + 0.45 * S;
        double tPreDip = (dipCurlW > 1e-6)
            ? std::clamp(1.0 - dipSafeD / (std::max)(1.0, ds.lInter), (std::min)(0.72, tPostPip + 0.14), 0.72)
            : 0.72;
        addSegSample(
            mix(jInter, jDist, tPreDip), D_m, R_m,
            preDipRW, preDipRT,
            0.0, 0.08 * rDipBump, 0.38 * S * dipPalmarScale
        );
        distSampleIdx = samples.size();
        addSegSample(
            jDist + D_dipMid * dipDorsShift, D_dipMid, R_dipMid,
            dipRW, dipCreaseRT,
            0.0, 0.68 * rDipBump, 0.0
        );
    } else {
        distSampleIdx = samples.size();
        addSegSample(
            jDist, D_d, R_d,
            ds.rDipW, ds.rDipT,
            0.0, 0.0, 0.65 * S
        );
    }

    // 3. Distal phalanx: cuticle recess -> convex almond nail plate -> sleek tip (isotropic 3-ring nailbed!)
    double cutRootT = std::clamp(0.32 - 0.06 * (nl - 1.0), 0.20, 0.42);
    double nailMidT = std::clamp(cutRootT + 0.32 * nl, cutRootT + 0.18, 0.76);
    double nailEndT = std::clamp(cutRootT + 0.58 * nl, nailMidT + 0.14, 0.94);

    // Cuticle groove recess (crisp subtle dorsal step separating skin from nail root)
    addSegSample(
        mix(jDist, jTip, cutRootT), D_d, R_d,
        mix(ds.rDipW, ds.rTipW, cutRootT * 0.78), mix(ds.rDipT, ds.rTipT, cutRootT * 0.78),
        1.15 * nr, -0.55 * nr, 0.80 * S, false
    );
    // Mid-nail convex sculpted almond plate + plump palmar fingertip pulp cushion
    addSegSample(
        mix(jDist, jTip, nailMidT), D_d, R_d,
        mix(ds.rDipW, ds.rTipW, nailMidT * 0.84), mix(ds.rDipT, ds.rTipT, nailMidT * 0.82),
        1.20 * nr, 1.25 * nr, 1.15 * S, true
    );
    // Distal nail free edge + sleek rounded almond tip ring
    addSegSample(
        mix(jDist, jTip, nailEndT), D_d, R_d,
        ds.rTipW * 0.88, ds.rTipT * 0.82,
        0.70 * nr, 0.90 * nr, 0.52 * S, true
    );

    // Strictly monotonic arc-length UV progression from uvUStart -> uvUEnd
    if (!samples.empty()) {
        double totalArc = 0.0;
        std::vector<double> cumArc(samples.size(), 0.0);
        V prevPos = mcpCenter;
        for (size_t si = 0; si < samples.size(); ++si) {
            double stepLen = std::sqrt(mag2(samples[si].center - prevPos));
            totalArc += (std::max)(1e-4, stepLen);
            cumArc[si] = totalArc;
            prevPos = samples[si].center;
        }
        double baseArc = cumArc.front();
        double spanArc = (std::max)(1e-6, totalArc - baseArc);
        for (size_t si = 0; si < samples.size(); ++si) {
            double t = (samples.size() <= 1) ? 1.0 : ((cumArc[si] - baseArc) / spanArc);
            samples[si].uvU = mix(uvUStart, uvUEnd, t);
        }
    }

    Loop prev = rootLoop;
    if (trackOut) {
        trackOut->proxRing = rootLoop;
        trackOut->interRing.clear();
        trackOut->distRing.clear();
        trackOut->tipVert = -1;
    }
    for (size_t si = 0; si < samples.size(); ++si) {
        const auto& smp = samples[si];
        Loop cur = makeDigitRing8(
            m, frm, smp.center, smp.D, smp.R,
            smp.rW, smp.rT, smp.dorsalFlat, smp.nailArch, smp.palmarPad,
            smp.uvU, uvSpec
        );
        if (trackOut) {
            if (si == interSampleIdx) trackOut->interRing = cur;
            if (si == distSampleIdx)  trackOut->distRing  = cur;
        }
        for (int k = 0; k < 8; ++k) {
            int grp = (smp.isNailBand && (k == 0 || k == 1)) ? GroupNail : GroupSkin;
            emitQuad(m, cur[k], at(cur, k + 1), at(prev, k + 1), prev[k], frm.mirrored, grp);
        }
        prev = cur;
    }

    // Pole-free rounded almond fingertip cap
    double tipDome = ds.rTipT * sl * 0.74;
    Loop tipInterior = m.gridCap(prev, tipDome, 2);
    for (int vi : tipInterior) {
        m.uv[vi].x = (std::min)(0.992, uvUEnd + 0.025);
    }
    if (trackOut && !tipInterior.empty()) {
        trackOut->tipVert = tipInterior[0];
    }

    FingerJoints out;
    out.proximal     = frm.toWorld(jProx);
    out.intermediate = frm.toWorld(jInter);
    out.distal       = frm.toWorld(jDist);
    out.tip          = !tipInterior.empty()
        ? m.p[tipInterior[0]]
        : frm.toWorld(mix(jDist, jTip, nailEndT) + T_d * tipDome);
    return out;
}

} // namespace detail

// Build a complete commercial-grade all-quad anime hand (left or right).
inline HandPack build(const HandParams& p) {
    using namespace detail;
    HandPack pack;
    pack.mesh.name = (p.sideSign >= 0.0) ? "Hand_L" : "Hand_R";
    Mesh& m = pack.mesh;
    m.p.reserve(600);
    m.uv.reserve(600);
    m.faces.reserve(600);
    m.group.reserve(600);

    HandFrame frm = resolveFrame(p);
    double S = scaleL(p);
    double sl = (std::max)(0.25, p.fingerSlenderness);
    double wristSleeve = (std::max)(6.0 * S, p.wristSleeveLenMm * S);

    // -------------------------------------------------------------------------
    // 1. DISTAL PALM (28-vert knuckle cross-section: 12 dorsal + 2 ulnar + 12 palmar + 2 radial)
    //    Cols [0..12] map s from +1.0 (radial purlicue) -> -1.0 (ulnar pinky):
    //      0..1  : smooth radial purlicue margin (hugs index metacarpal, zero overhang!)
    //      1..3  : Index   (center col 2)
    //      3..4  : Web 0-1
    //      4..6  : Middle  (center col 5)
    //      6..7  : Web 1-2
    //      7..9  : Ring    (center col 8)
    //      9..10 : Web 2-3
    //      10..12: Little  (center col 11)
    // -------------------------------------------------------------------------
    static constexpr double kDistS[13] = {
        +1.00, +0.88, +0.69, +0.50,
        +0.36, +0.18,  0.00,
        -0.14, -0.32, -0.50,
        -0.64, -0.82, -1.00
    };

    static constexpr double kBandMin[4] = {0.22, 0.41, 0.60, 0.79};
    static constexpr double kBandMax[4] = {0.37, 0.56, 0.75, 0.94};
    auto distalColV = [&](int c) -> double {
        if (c <= 0) return 0.20;
        int f = (c - 1) / 3;
        int local = (c - 1) % 3;
        DigitUV duv = makeBandDigitUV(kBandMin[f], kBandMax[f]);
        if (local == 0) return duv.vD0;
        if (local == 1) return 0.5 * (duv.vD0 + duv.vD1);
        return duv.vD1;
    };

    auto makeDistalRing28 = [&](double uPos, double uvU) {
        Loop ring;
        ring.reserve(28);
        for (int c = 0; c <= 12; ++c) {
            V pt = evalPalmPoint(p, uPos, kDistS[c], +1.0);
            ring.push_back(m.add(frm.toWorld(pt), V{uvU, distalColV(c), 0.0}));
        }
        {
            V pt = evalPalmPoint(p, uPos, -1.0, 0.0);
            ring.push_back(m.add(frm.toWorld(pt), V{uvU, 0.955, 0.0}));
        }
        for (int c = 12; c >= 0; --c) {
            V pt = evalPalmPoint(p, uPos, kDistS[c], -1.0);
            ring.push_back(m.add(frm.toWorld(pt), V{uvU, distalColV(c), 0.0}));
        }
        {
            V pt = evalPalmPoint(p, uPos, +1.0, 0.0);
            ring.push_back(m.add(frm.toWorld(pt), V{uvU, 0.19, 0.0}));
        }
        return ring;
    };

    double uKnuckDist = 80.0 * S;
    double uKnuckProx = 67.0 * S;
    double uMidPalm   = 50.0 * S;

    Loop ringKnuckDist = makeDistalRing28(uKnuckDist, 0.45);
    Loop ringKnuckProx = makeDistalRing28(uKnuckProx, 0.38);
    emitStrip(m, ringKnuckDist, ringKnuckProx, frm.mirrored);

    // -------------------------------------------------------------------------
    // 2. ALL-QUAD 3->1 PALM FLOW REDUCTION (28 verts -> 16 verts, max valence <= 5!)
    // -------------------------------------------------------------------------
    static constexpr double kProxS[7] = {
        +1.00, +0.76, +0.48, +0.06, -0.36, -0.76, -1.00
    };

    auto makeProxRing16 = [&](double uPos, double uvU) {
        double uNorm = sat(uPos / (50.0 * S));
        double vRad = mix(0.04, 0.18, uNorm);
        // Place uMidPalm radial mid-edge at (u=0.320, v=0.180) with thumbUV in [0.03, 0.175]:
        // satisfies strict convexity simultaneously on both the radial palm wall and the thumb socket,
        // with zero bowtie UV quads and zero overlap into the Index strip [0.22, 0.37].
        const bool isMidPalm = (uPos > 40.0 * S);
        double uRadMid = isMidPalm ? (uvU + 0.020) : uvU;
        double vRadMid = (uPos <= 16.0 * S) ? 0.03 : (isMidPalm ? 0.180 : (std::max)(0.03, vRad - 0.025));
        auto proxColV = [&](int c) -> double {
            return mix(vRad, 0.94, 0.5 * (1.0 - kProxS[c]));
        };
        Loop ring;
        ring.reserve(16);
        for (int c = 0; c <= 6; ++c) {
            V pt = evalPalmPoint(p, uPos, kProxS[c], +1.0);
            ring.push_back(m.add(frm.toWorld(pt), V{uvU, proxColV(c), 0.0}));
        }
        {
            V pt = evalPalmPoint(p, uPos, -1.0, 0.0);
            ring.push_back(m.add(frm.toWorld(pt), V{uvU, 0.955, 0.0}));
        }
        for (int c = 6; c >= 0; --c) {
            V pt = evalPalmPoint(p, uPos, kProxS[c], -1.0);
            ring.push_back(m.add(frm.toWorld(pt), V{uvU, proxColV(c), 0.0}));
        }
        {
            V pt = evalPalmPoint(p, uPos, +1.0, 0.0);
            ring.push_back(m.add(frm.toWorld(pt), V{uRadMid, vRadMid, 0.0}));
        }
        return ring;
    };

    Loop ringMidPalm = makeProxRing16(uMidPalm, 0.30);

    auto emitReduce3to1 = [&](int t0, int t1, int t2, int t3, int b0, int b1) {
        V p0 = (m.p[t1] * 0.48 + m.p[b0] * 0.32 + m.p[t0] * 0.10 + m.p[t2] * 0.10);
        V p1 = (m.p[t2] * 0.48 + m.p[b1] * 0.32 + m.p[t3] * 0.10 + m.p[t1] * 0.10);
        V uv0 = (m.uv[t1] + m.uv[b0]) * 0.5;
        V uv1 = (m.uv[t2] + m.uv[b1]) * 0.5;
        int m0 = m.add(p0, uv0);
        int m1 = m.add(p1, uv1);
        emitQuad(m, t0, t1, m0, b0, frm.mirrored);
        emitQuad(m, t1, t2, m1, m0, frm.mirrored);
        emitQuad(m, t2, t3, b1, m1, frm.mirrored);
        emitQuad(m, m0, m1, b1, b0, frm.mirrored);
    };

    // Dorsal 12 -> 6
    emitQuad(m, ringKnuckProx[0], ringKnuckProx[1], ringMidPalm[1], ringMidPalm[0], frm.mirrored);
    emitQuad(m, ringKnuckProx[1], ringKnuckProx[2], ringMidPalm[2], ringMidPalm[1], frm.mirrored);
    emitReduce3to1(ringKnuckProx[2], ringKnuckProx[3], ringKnuckProx[4], ringKnuckProx[5],
                   ringMidPalm[2], ringMidPalm[3]);
    emitReduce3to1(ringKnuckProx[5], ringKnuckProx[6], ringKnuckProx[7], ringKnuckProx[8],
                   ringMidPalm[3], ringMidPalm[4]);
    emitReduce3to1(ringKnuckProx[8], ringKnuckProx[9], ringKnuckProx[10], ringKnuckProx[11],
                   ringMidPalm[4], ringMidPalm[5]);
    emitQuad(m, ringKnuckProx[11], ringKnuckProx[12], ringMidPalm[6], ringMidPalm[5], frm.mirrored);

    // Ulnar wall (2 quads)
    emitQuad(m, ringKnuckProx[12], ringKnuckProx[13], ringMidPalm[7], ringMidPalm[6], frm.mirrored);
    emitQuad(m, ringKnuckProx[13], ringKnuckProx[14], ringMidPalm[8], ringMidPalm[7], frm.mirrored);

    // Palmar 12 -> 6
    emitQuad(m, ringKnuckProx[14], ringKnuckProx[15], ringMidPalm[9], ringMidPalm[8], frm.mirrored);
    emitReduce3to1(ringKnuckProx[15], ringKnuckProx[16], ringKnuckProx[17], ringKnuckProx[18],
                   ringMidPalm[9], ringMidPalm[10]);
    emitReduce3to1(ringKnuckProx[18], ringKnuckProx[19], ringKnuckProx[20], ringKnuckProx[21],
                   ringMidPalm[10], ringMidPalm[11]);
    emitReduce3to1(ringKnuckProx[21], ringKnuckProx[22], ringKnuckProx[23], ringKnuckProx[24],
                   ringMidPalm[11], ringMidPalm[12]);
    emitQuad(m, ringKnuckProx[24], ringKnuckProx[25], ringMidPalm[13], ringMidPalm[12], frm.mirrored);
    emitQuad(m, ringKnuckProx[25], ringKnuckProx[26], ringMidPalm[14], ringMidPalm[13], frm.mirrored);

    // Radial wall (2 quads)
    emitQuad(m, ringKnuckProx[26], ringKnuckProx[27], ringMidPalm[15], ringMidPalm[14], frm.mirrored);
    emitQuad(m, ringKnuckProx[27], ringKnuckProx[0],  ringMidPalm[0],  ringMidPalm[15], frm.mirrored);

    // -------------------------------------------------------------------------
    // 3. PROXIMAL PALM + 3-LOOP WRIST COLLAR (16-vert rings)
    //    Store in Grid palmProx (rows 0..5, distal -> proximal) so we can excise
    //    the 2x2 radial-border thumb socket (rows 0..2, cols 14..16 wrapping 14->15->0)!
    // -------------------------------------------------------------------------
    Grid palmProx;
    palmProx.push_back(ringMidPalm); // row 0: u = 50 mm
    const double proxUs[5] = {
        32.0 * S,          // row 1: mid-thenar
        14.0 * S,          // row 2: proximal thenar / carpal base
         4.0 * S,          // row 3: wrist distal flex ring
        -4.5 * S,          // row 4: wrist center flex ring
        -wristSleeve       // row 5: wrist boundary ring (matches forearm end!)
    };
    const double proxUv[5] = {0.23, 0.16, 0.11, 0.07, 0.04};
    for (int r = 0; r < 5; ++r) {
        Loop row = makeProxRing16(proxUs[r], proxUv[r]);
        emitStrip(m, palmProx.back(), row, frm.mirrored);
        palmProx.push_back(std::move(row));
    }

    // -------------------------------------------------------------------------
    // 4. DISTAL KNUCKLE WEBS + PURLICUE BEVEL + 4 SLENDER ANIME FINGERS
    // -------------------------------------------------------------------------
    auto D = [&](int c) { return ringKnuckDist[c]; };
    auto P = [&](int c) { return ringKnuckDist[26 - c]; };
    int M_uln = ringKnuckDist[13];
    int M_rad = ringKnuckDist[27];
    // Give M_rad a slight +0.006 U offset off 0.45 so radial bevel quads (D(1),D(0),M_rad,mIdxRad)
    // and (mIdxRad,M_rad,P(0),P(1)) stay strictly convex with zero 3-collinear zero-area UV triangles!
    m.uv[size_t(M_rad)].x += 0.006;

    auto makeWebMid = [&](int dIdx, int pIdx, double uPushMm, double vShiftMm, double uvV) {
        V pos = (m.p[dIdx] + m.p[pIdx]) * 0.5
              + frm.uAxis * (uPushMm * S)
              + frm.vAxis * (vShiftMm * S);
        V tex{0.475, uvV, 0.0};
        return m.add(pos, tex);
    };

    int mIdxRad = makeWebMid(D(1), P(1), 2.5, -0.5, kBandMin[0]);
    emitQuad(m, D(1), D(0), M_rad, mIdxRad, frm.mirrored);
    emitQuad(m, mIdxRad, M_rad, P(0), P(1), frm.mirrored);

    int webMR[3], webML[3];
    const int webCR[3] = {3, 6, 9};
    for (int w = 0; w < 3; ++w) {
        int cR = webCR[w], cL = cR + 1;
        webMR[w] = makeWebMid(D(cR), P(cR), 4.0, -1.0, kBandMax[w]);
        webML[w] = makeWebMid(D(cL), P(cL), 4.0, -1.0, kBandMin[w + 1]);
        emitQuad(m, D(cL), D(cR), webMR[w], webML[w], frm.mirrored);
        emitQuad(m, webML[w], webMR[w], P(cR), P(cL), frm.mirrored);
    }

    const Loop fingerRoots[4] = {
        {D(1),  D(2),  D(3),  webMR[0], P(3),  P(2),  P(1),  mIdxRad},  // Index
        {D(4),  D(5),  D(6),  webMR[1], P(6),  P(5),  P(4),  webML[0]}, // Middle
        {D(7),  D(8),  D(9),  webMR[2], P(9),  P(8),  P(7),  webML[1]}, // Ring
        {D(10), D(11), D(12), M_uln,    P(12), P(11), P(10), webML[2]}  // Little
    };

    // Finger radii pre-compensated (~+14%) for Catmull-Clark level-1 radial shrinkage so
    // subdivided fingers have lush, graceful commercial anime thickness (never thin sticks!).
    // Auto-expand fingerSplayDeg whenever fingerSlenderness is thick relative to palmWidthFrac
    // so proximal knuckles never interpenetrate on muscular/chubby or narrow-palm hands.
    double widthRatio = sl * (0.435 / (std::max)(0.15, p.palmWidthFrac));
    const double thumbAbdDeg = std::isfinite(p.thumbAbductionDeg) ? p.thumbAbductionDeg : 35.0;
    double sp = p.fingerSplayDeg;
    if (widthRatio > 1.05) {
        double minSplay = 2.0 + (widthRatio - 1.05) * 18.0;
        if (widthRatio > 1.10) {
            minSplay = (std::max)(minSplay, 4.2 + (widthRatio - 1.10) * 26.0);
        }
        // Cap auto-splay safely against thumbAbductionDeg (preventing Index from colliding into Thumb)
        // and against excessive lateral Little finger kick on narrow-palm + thick-finger presets.
        double maxSafeAutoSplay = std::clamp((thumbAbdDeg * 0.55 - 4.0) / 1.30, 3.0, 10.5);
        minSplay = (std::min)(minSplay, maxSafeAutoSplay);
        sp = (std::max)(sp, minSplay);
    }
    double nc = p.naturalCurlDeg;
    const DigitSpec fingerSpecs[4] = {
        // Index
        {32.5 * S, 20.0 * S, 17.0 * S,  8.0 * S, 7.5 * S,  6.8 * S, 6.3 * S,  5.8 * S, 5.3 * S,  4.6 * S, 3.9 * S,
         +1.30 * sp, nc * 0.85, nc * 1.15, nc * 0.65, 0.0,  2.5, false},
        // Middle
        {36.5 * S, 23.0 * S, 18.0 * S,  8.3 * S, 7.8 * S,  7.0 * S, 6.5 * S,  6.0 * S, 5.5 * S,  4.8 * S, 4.1 * S,
         +0.15 * sp, nc * 0.95, nc * 1.25, nc * 0.70, 0.0,  0.0, false},
        // Ring
        {33.5 * S, 20.5 * S, 17.0 * S,  7.8 * S, 7.3 * S,  6.6 * S, 6.1 * S,  5.6 * S, 5.1 * S,  4.5 * S, 3.8 * S,
         -0.95 * sp, nc * 1.05, nc * 1.35, nc * 0.75, 0.0, -2.0, false},
        // Little
        {26.5 * S, 16.0 * S, 14.5 * S,  6.9 * S, 6.4 * S,  5.8 * S, 5.4 * S,  4.9 * S, 4.5 * S,  3.9 * S, 3.3 * S,
         -2.10 * sp, nc * 1.15, nc * 1.45, nc * 0.80, 0.0, -4.5, false},
    };

    FingerJoints* fOut[4] = {&pack.index, &pack.middle, &pack.ring, &pack.little};
    DigitTrack fingerTracks[4];
    for (int f = 0; f < 4; ++f) {
        V rootWorld{};
        for (int idx : fingerRoots[f]) rootWorld += m.p[idx];
        rootWorld = rootWorld / 8.0;
        V rel = rootWorld - frm.origin;
        V locCenter{dot(rel, frm.uAxis), dot(rel, frm.vAxis), dot(rel, frm.wAxis)};
        double archTilt = (f == 0) ? 0.04 : (f == 1) ? 0.0 : (f == 2) ? -0.05 : -0.10;
        V locDorsal = unit(V{0.0, std::cos(archTilt), std::sin(archTilt)});
        DigitUV fUV = makeBandDigitUV(kBandMin[f], kBandMax[f]);
        *fOut[f] = extrudeDigit(
            m, frm, p, fingerRoots[f], locCenter, V{1.0, 0.0, 0.0}, locDorsal,
            fingerSpecs[f], 0.50, 0.96, fUV, &fingerTracks[f]
        );
    }

    // -------------------------------------------------------------------------
    // 5. TRUE 3D OPPOSED ANATOMICAL THUMB (2x2 socket excised right on the radial palm border!)
    //    Excising rows 0..2 (u=50..14 mm), cols 14..16 (14 -> 15 -> 0, i.e., palmar-radial +
    //    dorsal-radial wall!) eliminates any overhanging dorsal shelf and creates a continuous
    //    commercial anime sweep from wrist -> thenar -> purlicue U-web -> thumb tip!
    // -------------------------------------------------------------------------
    Loop thumbHole = m.hole(palmProx, 0, 2, 14, 2);

    // Trace exact 8 vertices of thumbHole = m.hole(palmProx, 0, 2, 14, 2):
    //   h[0] = r0, c14 (dist palmar-radial -> palmar side of purlicue web)
    //   h[1] = r0, c15 (dist mid-radial    -> center of purlicue U-web!)
    //   h[2] = r0, c0  (dist dorsal-radial -> dorsal side of purlicue web!)
    //   h[3] = r1, c0  (mid dorsal-radial  -> dorsal ridge of thumb!)
    //   h[4] = r2, c0  (prox dorsal-radial -> dorsal-outer base of thumb!)
    //   h[5] = r2, c15 (prox mid-radial    -> outer radial base of thumb!)
    //   h[6] = r2, c14 (prox palmar-radial -> palmar base of thenar!)
    //   h[7] = r1, c14 (mid palmar-radial  -> palmar ridge of thenar!)
    // Reversed starting at h[4] maps 1-to-1 onto makeDigitRing8's 8-vert clock face:
    //   0: h[4] (dorsal-radial), 1: h[3] (dorsal-mid), 2: h[2] (dorsal-ulnar / web),
    //   3: h[1] (ulnar-mid / web), 4: h[0] (palmar-ulnar), 5: h[7] (palmar-mid),
    //   6: h[6] (palmar-radial), 7: h[5] (radial-mid).
    Loop thumbRoot = {
        thumbHole[4], thumbHole[3], thumbHole[2], thumbHole[1],
        thumbHole[0], thumbHole[7], thumbHole[6], thumbHole[5]
    };

    double abd = rad(thumbAbdDeg);
    double drp = rad(p.thumbPalmarDropDeg);
    V tDir = unit(V{
        std::cos(abd) * std::cos(drp),
        -std::sin(drp),
        std::sin(abd) * std::cos(drp)
    });
    V tDors0 = unit(V{0.0, 1.0, 0.0} - tDir * (-std::sin(drp)));
    V tRad0  = unit(cross(tDir, tDors0));

    // Smoothly ramp axial opposition pronation from base (35%) -> MCP (70%) -> thumbnail (100%)
    double r0a = rad(p.thumbOppositionRollDeg * 0.35);
    V tDorsC = unit(tDors0 * std::cos(r0a) + tRad0 * std::sin(r0a));
    V tRadC  = unit(tRad0  * std::cos(r0a) - tDors0 * std::sin(r0a));

    // Compute exact local center of the excised radial-border thumb socket so the metacarpal
    // extrudes seamlessly along the true radial-palmar edge with ZERO kink or shelf!
    V holeW{};
    for (int idx : thumbRoot) holeW += m.p[idx];
    holeW = holeW / 8.0;
    V holeRel = holeW - frm.origin;
    V thumbSocketCenter{dot(holeRel, frm.uAxis), dot(holeRel, frm.vAxis), dot(holeRel, frm.wAxis)};

    // Derive thumbCMC proportionally from palmWidthFrac & palmThickFrac so wide/slender hands stay anatomical
    double effLen = 162.0 * S;
    double palmW  = effLen * (std::max)(0.15, p.palmWidthFrac);
    double palmT  = effLen * (std::max)(0.05, p.palmThickFrac);
    V thumbCMC = V{20.0 * S, -0.217 * palmT, 0.291 * palmW};

    // Ensure the thumb cuff & MCP purlicue web (ulnar side k=2,3,4, along -tRad) clear the radial
    // palm border cleanly so grazing abduction angles never plunge thumbCuff1 into the radial palm wall.
    const double cuffRW = 12.0 * S * sl;
    const double cuffRT = 10.8 * S * sl;
    const double cuffPad = 2.0 * S * sl;
    const double mcpRW  = 10.2 * S * sl;
    const double mcpRT  =  9.1 * S * sl;
    const double mcpPad =  0.9 * S * sl;

    double r1a = rad(p.thumbOppositionRollDeg * 0.72);
    V tDorsM = unit(tDors0 * std::cos(r1a) + tRad0 * std::sin(r1a));
    V tRadM  = unit(tRad0  * std::cos(r1a) - tDors0 * std::sin(r1a));

    auto radialPalmClearPush = [&](V ctr, V D, V R, double rW, double rT, double pad, double margin) -> double {
        static constexpr double kWebAng[3] = {0.25 * pi, 0.50 * pi, 0.75 * pi}; // k = 2, 3, 4
        double push = 0.0;
        for (int wi = 0; wi < 3; ++wi) {
            double c = std::cos(kWebAng[wi]);
            double s = std::sin(kWebAng[wi]);
            double dCoord = c * rT - ((c < 0.0) ? pad * 0.58 : 0.0);
            V pt = ctr + D * dCoord - R * (s * rW);
            double palmEdgeW = evalPalmPoint(p, std::clamp(pt.x, 0.0, 80.0 * S), +1.0, std::clamp(c, -1.0, 1.0)).z;
            double deficit = (palmEdgeW + margin) - pt.z;
            if (deficit > push) push = deficit;
        }
        return push;
    };

    V thumbCuffCenter = thumbSocketCenter + tDir * (11.5 * S) + V{0.0, -1.6 * S, 0.6 * S};
    double cuffPushW = radialPalmClearPush(thumbCuffCenter, tDorsC, tRadC, cuffRW, cuffRT, cuffPad, 2.2 * S);
    thumbCuffCenter.z += cuffPushW;

    V thumbMCP = thumbSocketCenter + tDir * (23.5 * S) + V{0.0, -3.2 * S, 0.8 * S + cuffPushW * 0.75};
    double mcpPushW = radialPalmClearPush(thumbMCP, tDorsM, tRadM, mcpRW, mcpRT, mcpPad, 2.8 * S);
    thumbMCP.z += mcpPushW;

    // Thumb-shaft/tip vs Index-MCP/proximal separation guard (protects low thumbAbductionDeg <= 18 deg
    // and thick-finger narrow-palm presets from thumb IP/tip grazing Index MCP!).
    auto toLocalPt = [&](V worldPt) -> V {
        V rel = worldPt - frm.origin;
        return {dot(rel, frm.uAxis), dot(rel, frm.vAxis), dot(rel, frm.wAxis)};
    };
    const V idxProxLoc  = toLocalPt(pack.index.proximal);
    const V idxInterLoc = toLocalPt(pack.index.intermediate);
    double idxRootHalfW = fingerSpecs[0].rBaseW * sl;
    if (fingerRoots[0].size() == 8) {
        V spanW = m.p[fingerRoots[0][7]] - m.p[fingerRoots[0][3]];
        double hwMeas = 0.5 * std::sqrt(mag2(spanW));
        if (std::isfinite(hwMeas) && hwMeas > 1e-3) idxRootHalfW = (std::min)(idxRootHalfW, hwMeas * 1.05);
    }
    const double thumbTotalLen = (22.5 + 11.5 + 9.0) * S;
    double thumbAbdScale = sat((thumbAbdDeg - 18.0) / 8.0);
    double baseThumbSplay = -8.5 * thumbAbdScale;
    double extraThumbSplayDeg = 0.0;
    {
        V idxSeg = idxInterLoc - idxProxLoc;
        double idxSegLen2 = (std::max)(1e-6, mag2(idxSeg));
        auto closestOnIdx = [&](V q) -> V {
            double tSeg = sat(dot(q - idxProxLoc, idxSeg) / idxSegLen2);
            return idxProxLoc + idxSeg * tSeg;
        };
        // First ensure thumbMCP itself stays radially clear of Index MCP socket
        {
            V ci = closestOnIdx(thumbMCP);
            double dMcp = std::sqrt(mag2(thumbMCP - ci));
            double reqMcp = mcpRW + idxRootHalfW + 1.8 * S;
            if (dMcp < reqMcp && (thumbMCP.z - ci.z) < reqMcp) {
                double mcpIdxPush = (std::min)(12.0 * S, reqMcp - dMcp);
                thumbMCP.z += mcpIdxPush;
                thumbCuffCenter.z += mcpIdxPush * 0.45;
            }
        }
        // Then check predicted thumb IP / distal shaft / tip along current splay and boost outward splay if needed
        const double rThumbProf[4] = {10.0 * S * sl, 9.1 * S * sl, 8.5 * S * sl, 6.7 * S * sl};
        const double lThumbFrac[4] = {0.25, 0.52, 0.79, 1.00};
        for (int iter = 0; iter < 3; ++iter) {
            double syT = rad(baseThumbSplay + extraThumbSplayDeg);
            V tDirEff = unit(tDir * std::cos(syT) + tRadM * std::sin(syT));
            double worstAngNeedDeg = 0.0;
            for (int k = 0; k < 4; ++k) {
                double distAlong = lThumbFrac[k] * thumbTotalLen;
                V qT = thumbMCP + tDirEff * distAlong;
                V qI = closestOnIdx(qT);
                double d3 = std::sqrt(mag2(qT - qI));
                double reqD = rThumbProf[k] + idxRootHalfW + 2.0 * S;
                if (d3 < reqD) {
                    double def = reqD - d3;
                    double angDeg = std::atan2(def, (std::max)(6.0 * S, distAlong)) * 180.0 / pi;
                    if (angDeg > worstAngNeedDeg) worstAngNeedDeg = angDeg;
                }
            }
            if (worstAngNeedDeg <= 0.1) break;
            extraThumbSplayDeg = (std::min)(28.0, extraThumbSplayDeg + worstAngNeedDeg * 1.15 + 1.0);
        }
    }

    // Smooth U-shaped purlicue saddle + muscular thenar transition into thumb MCP (0.03..0.175 < 0.22 Index strip)
    const DigitUV thumbUV = makeBandDigitUV(0.03, 0.175);
    Loop thumbCuff1 = makeDigitRing8(
        m, frm, thumbCuffCenter, tDorsC, tRadC,
        cuffRW, cuffRT,
        0.0, 0.0, cuffPad, 0.34, thumbUV
    );
    emitStrip(m, thumbCuff1, thumbRoot, frm.mirrored);

    Loop thumbMcpRing = makeDigitRing8(
        m, frm, thumbMCP, tDorsM, tRadM,
        mcpRW, mcpRT,
        0.0, 0.42 * S * p.knuckleDefinition, mcpPad, 0.40, thumbUV
    );
    emitStrip(m, thumbMcpRing, thumbCuff1, frm.mirrored);

    // Commercial anime thumb proportions: compact, fuller oval shaft reaching ~40% of index proximal phalanx!
    DigitSpec thumbSpec;
    thumbSpec.lProx        = 22.5 * S; // MCP -> IP
    thumbSpec.lInter       = 11.5 * S; // IP -> mid-distal shaft (2-phalanx thumb, no extra knuckle)
    thumbSpec.lDist        =  9.0 * S; // Mid-distal -> thumbnail tip (total distal = 20.5 mm)
    thumbSpec.rBaseW       = 10.0 * S; thumbSpec.rBaseT = 9.0 * S;
    thumbSpec.rPipW        =  9.1 * S; thumbSpec.rPipT  = 8.1 * S; // Thumb IP joint
    thumbSpec.rDipW        =  8.5 * S; thumbSpec.rDipT  = 7.3 * S; // Distal nail base
    thumbSpec.rTipW        =  6.7 * S; thumbSpec.rTipT  = 5.0 * S; // Broad oval almond thumbnail tip
    // Gentle organic convergence toward index finger, attenuated & pushed radially under tight thumbAbductionDeg to prevent index clipping
    thumbSpec.splayDeg     = baseThumbSplay + extraThumbSplayDeg;
    thumbSpec.mcpCurlDeg   =  3.0;
    thumbSpec.pipCurlDeg   = -3.5;     // Subtle graceful anime thumb back-curve
    thumbSpec.dipCurlDeg   =  0.0;
    thumbSpec.tipUpturnDeg =  2.5;
    thumbSpec.rollDeg      = p.thumbOppositionRollDeg * 0.28;
    thumbSpec.isThumb      = true;

    HandParams pThumb = p;
    pThumb.knuckleDefinition = p.knuckleDefinition * 0.65;
    DigitTrack thumbTrack;
    FingerJoints rawThumb = extrudeDigit(
        m, frm, pThumb, thumbMcpRing, thumbMCP, tDir, tDorsM,
        thumbSpec, 0.46, 0.78, thumbUV, &thumbTrack
    );
    pack.thumb.proximal     = frm.toWorld(thumbCMC);
    pack.thumb.intermediate = rawThumb.proximal;     // MCP joint
    pack.thumb.distal       = rawThumb.intermediate; // IP joint
    pack.thumb.tip          = rawThumb.tip;

    pack.wrist = frm.toWorld(V{0.0, 0.0, 0.0});

    // -------------------------------------------------------------------------
    // 6. OPTIONAL WRIST CAP, MANIFOLD ORIENTATION CHECK, SUBDIVISION & WRIST LOOP EXTRACTION
    // -------------------------------------------------------------------------
    Loop rawWristLoop = palmProx.back();
    if (!p.openWristLoop) {
        Loop wristCapInt = m.gridCap(rawWristLoop, 2.0 * S, 4);
        V capCtr{};
        for (int vi : rawWristLoop) capCtr += m.p[vi];
        capCtr = capCtr / double(rawWristLoop.size());
        double invDome = 1.0 / (std::max)(1e-6, 2.0 * S);
        for (int vi : wristCapInt) {
            double depth = sat(dot(capCtr - m.p[vi], frm.uAxis) * invDome);
            m.uv[vi].x = mix(0.032, 0.015, depth);
        }
    }

    // Record exact pre-compact index mapping & ring centroids so HandPack joints stay accurate after subdiv!
    auto ringCentroid = [](const Mesh& mesh, const Loop& lp) -> V {
        if (lp.empty()) return V{};
        V acc{};
        for (int vi : lp) acc += mesh.p[size_t(vi)];
        return acc / double(lp.size());
    };
    vector<int> compactPerm;
    V preWristCtr{};
    V preThumbCmcCtr{};
    std::array<std::array<V, 3>, 4> preFingerCtrs{};
    std::array<V, 2> preThumbCtrs{};
    if (p.subdivLevels > 0) {
        compactPerm.assign(size_t(m.num()), -1);
        for (const auto& fc : m.faces) {
            for (int vi : fc) {
                if (vi >= 0 && vi < m.num()) compactPerm[size_t(vi)] = 0;
            }
        }
        int nextIdx = 0;
        for (int i = 0; i < m.num(); ++i) {
            if (compactPerm[size_t(i)] == 0) compactPerm[size_t(i)] = nextIdx++;
        }
        preWristCtr = ringCentroid(m, palmProx[4]);
        preThumbCmcCtr = ringCentroid(m, thumbRoot);
        for (int f = 0; f < 4; ++f) {
            preFingerCtrs[size_t(f)][0] = ringCentroid(m, fingerTracks[f].proxRing);
            preFingerCtrs[size_t(f)][1] = ringCentroid(m, fingerTracks[f].interRing);
            preFingerCtrs[size_t(f)][2] = ringCentroid(m, fingerTracks[f].distRing);
        }
        preThumbCtrs[0] = ringCentroid(m, thumbTrack.proxRing);
        preThumbCtrs[1] = ringCentroid(m, thumbTrack.interRing);
    }

    m.orient(!p.openWristLoop);

    if (p.subdivLevels > 0) {
        auto remapLoop = [&](Loop& lp) {
            for (int& vi : lp) {
                vi = (vi >= 0 && size_t(vi) < compactPerm.size()) ? compactPerm[size_t(vi)] : -1;
            }
        };
        auto remapVert = [&](int vi) -> int {
            return (vi >= 0 && size_t(vi) < compactPerm.size()) ? compactPerm[size_t(vi)] : -1;
        };
        Loop wristFlexRing = palmProx[4];
        Loop thumbCmcRing = thumbRoot;
        remapLoop(wristFlexRing);
        remapLoop(thumbCmcRing);
        for (int f = 0; f < 4; ++f) {
            remapLoop(fingerTracks[f].proxRing);
            remapLoop(fingerTracks[f].interRing);
            remapLoop(fingerTracks[f].distRing);
            fingerTracks[f].tipVert = remapVert(fingerTracks[f].tipVert);
        }
        remapLoop(thumbTrack.proxRing);
        remapLoop(thumbTrack.interRing);
        thumbTrack.tipVert = remapVert(thumbTrack.tipVert);

        m.subdivide(p.subdivLevels);

        // Update joint positions to match the post-subdivision Catmull-Clark geometry accurately!
        auto ringCentroidSafe = [&](const Loop& lp, V fallback) -> V {
            if (lp.empty()) return fallback;
            V acc{};
            int cnt = 0;
            for (int vi : lp) {
                if (vi >= 0 && vi < m.num()) { acc += m.p[size_t(vi)]; ++cnt; }
            }
            return (cnt > 0) ? (acc / double(cnt)) : fallback;
        };
        pack.wrist += ringCentroidSafe(wristFlexRing, preWristCtr) - preWristCtr;
        for (int f = 0; f < 4; ++f) {
            fOut[f]->proximal     += ringCentroidSafe(fingerTracks[f].proxRing,  preFingerCtrs[size_t(f)][0]) - preFingerCtrs[size_t(f)][0];
            fOut[f]->intermediate += ringCentroidSafe(fingerTracks[f].interRing, preFingerCtrs[size_t(f)][1]) - preFingerCtrs[size_t(f)][1];
            fOut[f]->distal       += ringCentroidSafe(fingerTracks[f].distRing,  preFingerCtrs[size_t(f)][2]) - preFingerCtrs[size_t(f)][2];
            if (fingerTracks[f].tipVert >= 0 && fingerTracks[f].tipVert < m.num()) {
                fOut[f]->tip = m.p[size_t(fingerTracks[f].tipVert)];
            }
        }
        pack.thumb.proximal     += ringCentroidSafe(thumbCmcRing,        preThumbCmcCtr)  - preThumbCmcCtr;
        pack.thumb.intermediate += ringCentroidSafe(thumbTrack.proxRing, preThumbCtrs[0]) - preThumbCtrs[0];
        pack.thumb.distal       += ringCentroidSafe(thumbTrack.interRing, preThumbCtrs[1]) - preThumbCtrs[1];
        if (thumbTrack.tipVert >= 0 && thumbTrack.tipVert < m.num()) {
            pack.thumb.tip = m.p[size_t(thumbTrack.tipVert)];
        }
    }

    if (p.openWristLoop) {
        const int nv = m.num();
        std::vector<uint64_t> edges;
        edges.reserve(m.faces.size() * 4);
        for (const auto& f : m.faces) {
            for (int k = 0; k < 4; ++k) {
                int a = f[k], b = f[(k + 1) % 4];
                if (a == b) continue;
                uint32_t u = uint32_t((std::min)(a, b));
                uint32_t v = uint32_t((std::max)(a, b));
                edges.push_back((uint64_t(u) << 32) | uint64_t(v));
            }
        }
        std::sort(edges.begin(), edges.end());

        std::vector<std::array<int, 2>> bAdj(size_t(nv), {-1, -1});
        int bVertCount = 0;
        for (size_t i = 0; i < edges.size(); ) {
            size_t j = i + 1;
            while (j < edges.size() && edges[j] == edges[i]) ++j;
            if (j - i == 1) {
                int a = int(edges[i] >> 32);
                int b = int(edges[i] & 0xFFFFFFFFu);
                auto addNbr = [&](int u, int v) {
                    if (bAdj[u][0] < 0) { bAdj[u][0] = v; ++bVertCount; }
                    else if (bAdj[u][1] < 0) { bAdj[u][1] = v; }
                };
                addNbr(a, b);
                addNbr(b, a);
            }
            i = j;
        }

        if (bVertCount > 0) {
            int start = -1;
            double bestScore = -1e30;
            for (int vi = 0; vi < nv; ++vi) {
                if (bAdj[vi][0] < 0) continue;
                V rel = m.p[vi] - frm.origin;
                double sc = dot(rel, frm.vAxis) + dot(rel, frm.wAxis);
                if (sc > bestScore) { bestScore = sc; start = vi; }
            }
            if (start >= 0) {
                Loop ordered;
                ordered.reserve(size_t(bVertCount));
                int prevV = -1, curV = start;
                for (int step = 0; step < bVertCount; ++step) {
                    ordered.push_back(curV);
                    const auto& nb = bAdj[curV];
                    int nextV = (nb[0] != prevV) ? nb[0] : nb[1];
                    if (nextV < 0 || nextV == start) break;
                    prevV = curV;
                    curV = nextV;
                }
                pack.wristLoop = std::move(ordered);
            }
        }
    }

    return pack;
}

// Seamlessly attach a parametric hand cage directly onto an existing Body forearm boundary loop.
// Automatically matches wristRadiusDorsal / wristRadiusRadial to forearmEndLoop when left <= 0.
// Recommended: call with hp.subdivLevels = 0 on a 16-vertex forearm ring, then subdivide Body once!
inline HandPack attachToBody(Mesh& body, const Loop& forearmEndLoop, HandParams hp) {
    if (forearmEndLoop.empty()) throw std::runtime_error("hand_template::attachToBody: empty forearmEndLoop");
    const int bodyNv = body.num();
    for (int idx : forearmEndLoop) {
        if (idx < 0 || idx >= bodyNv) {
            throw std::out_of_range("hand_template::attachToBody: forearmEndLoop vertex index out of range");
        }
    }
    hp.openWristLoop = true;

    V fc{};
    for (int idx : forearmEndLoop) fc += body.p[idx];
    fc = fc / double(forearmEndLoop.size());

    // If caller omitted axisOutward on an angled A-pose or vertical arm-down forearm, infer it from the loop Newell normal.
    if (mag2(hp.axisOutward) <= 1e-12 && forearmEndLoop.size() >= 3) {
        V nrm{};
        const int ln = int(forearmEndLoop.size());
        for (int j = 0; j < ln; ++j) {
            V a = body.p[forearmEndLoop[j]], b = body.p[forearmEndLoop[(j + 1) % ln]];
            nrm.x += (a.y - b.y) * (a.z + b.z);
            nrm.y += (a.z - b.z) * (a.x + b.x);
            nrm.z += (a.x - b.x) * (a.y + b.y);
        }
        nrm = unit(nrm);
        if (mag2(nrm) > 1e-6) {
            // Prefer exact forearm travel direction (fc - adjacent proximal ring centroid) to orient nrm distally
            // on ANY pose (T-pose, A-pose, vertical arm-down, or raised overhead!).
            vector<std::uint8_t> inLoop(size_t(bodyNv), 0);
            for (int idx : forearmEndLoop) inLoop[size_t(idx)] = 1;
            vector<std::uint8_t> seenAdj(size_t(bodyNv), 0);
            V adjSum{};
            int adjCnt = 0;
            for (const auto& f : body.faces) {
                bool touchesLoop = false;
                for (int k = 0; k < 4; ++k) {
                    if (f[k] >= 0 && f[k] < bodyNv && inLoop[size_t(f[k])]) { touchesLoop = true; break; }
                }
                if (!touchesLoop) continue;
                for (int k = 0; k < 4; ++k) {
                    int vi = f[k];
                    if (vi >= 0 && vi < bodyNv && !inLoop[size_t(vi)] && !seenAdj[size_t(vi)]) {
                        seenAdj[size_t(vi)] = 1;
                        adjSum += body.p[size_t(vi)];
                        ++adjCnt;
                    }
                }
            }
            const double sideS = (hp.sideSign >= 0.0) ? 1.0 : -1.0;
            if (adjCnt > 0) {
                V travelDir = fc - (adjSum / double(adjCnt));
                if (mag2(travelDir) > 1e-8 && dot(nrm, travelDir) < 0.0) nrm = nrm * -1.0;
            } else {
                if (std::abs(nrm.x) > 0.25) {
                    if (nrm.x * sideS < 0.0) nrm = nrm * -1.0;
                } else if (std::abs(nrm.y) > 0.25) {
                    if (nrm.y > 0.0) nrm = nrm * -1.0; // default vertical fallback = relaxed arm-down (-Y)
                } else if (nrm.z < 0.0) {
                    nrm = nrm * -1.0;
                }
            }
            // Adopt inferred normal whenever forearm tilts noticeably away from canonical +sideS*X
            // (including vertical arm-down AND crossed-inward horizontal forearms where nrm.x * sideS < 0!)
            if (nrm.x * sideS < 0.985) {
                hp.axisOutward = nrm;
            }
        }
    }

    detail::HandFrame frm = detail::resolveFrame(hp);
    if (hp.wristRadiusDorsal <= 0.0 || hp.wristRadiusRadial <= 0.0) {
        double maxV = 0.0, maxW = 0.0;
        for (int idx : forearmEndLoop) {
            V rel = body.p[idx] - fc;
            maxV = (std::max)(maxV, std::abs(dot(rel, frm.vAxis)));
            maxW = (std::max)(maxW, std::abs(dot(rel, frm.wAxis)));
        }
        if (hp.wristRadiusDorsal <= 0.0 && maxV > 3.0) hp.wristRadiusDorsal = maxV;
        if (hp.wristRadiusRadial <= 0.0 && maxW > 3.0) hp.wristRadiusRadial = maxW;
    }

    HandPack pack = build(hp);
    if (pack.wristLoop.size() != forearmEndLoop.size()) {
        throw std::runtime_error(
            "hand_template::attachToBody: loop size mismatch (forearm=" +
            std::to_string(forearmEndLoop.size()) + " vs hand wrist=" +
            std::to_string(pack.wristLoop.size()) +
            "; pass 16-vert forearm ring with subdivLevels=0 or 32-vert ring with subdivLevels=1)"
        );
    }

    // Fix 18 mm wrist-center convention ambiguity: inspect axial projection of wristLoop centroid
    // relative to forearmEndLoop centroid `fc` along frm.uAxis. If gap < 1.0 mm (e.g. caller passed
    // wristCenter == fc causing -18 mm foldback overlap, or offset by +18 mm causing 0-length
    // degenerate bridge), automatically shift the hand & all landmarks forward along frm.uAxis!
    if (!pack.wristLoop.empty()) {
        V wc{};
        for (int idx : pack.wristLoop) wc += pack.mesh.p[size_t(idx)];
        wc = wc / double(pack.wristLoop.size());
        double gap = dot(wc - fc, frm.uAxis);
        if (gap < 1.0) {
            double S = detail::scaleL(hp);
            double desiredGap = (std::max)(4.0 * S, 0.35 * (std::max)(0.0, hp.wristSleeveLenMm) * S);
            V delta = frm.uAxis * (desiredGap - gap);
            for (V& pt : pack.mesh.p) pt += delta;
            auto shiftJoints = [&](FingerJoints& fj) {
                fj.proximal     += delta;
                fj.intermediate += delta;
                fj.distal       += delta;
                fj.tip          += delta;
            };
            pack.wrist += delta;
            shiftJoints(pack.thumb);
            shiftJoints(pack.index);
            shiftJoints(pack.middle);
            shiftJoints(pack.ring);
            shiftJoints(pack.little);
        }
    }

    // Match bridge winding to existing faces in body sharing forearmEndLoop (same half-edge check as gridCap).
    bool foundBodyEdge = false;
    bool reverseBridge = false;
    for (size_t fi = body.faces.size(); fi-- > 0 && !foundBodyEdge;) {
        const auto& f = body.faces[fi];
        for (int k = 0; k < 4 && !foundBodyEdge; ++k) {
            int u = f[k], v = f[(k + 1) % 4];
            for (size_t j = 0; j < forearmEndLoop.size(); ++j) {
                int lj = forearmEndLoop[j];
                int lj1 = at(forearmEndLoop, int(j) + 1);
                if (u == lj && v == lj1) { reverseBridge = true; foundBodyEdge = true; break; }
                if (u == lj1 && v == lj) { reverseBridge = false; foundBodyEdge = true; break; }
            }
        }
    }

    int baseVert = body.num();
    size_t handStart = body.cursor();
    body.append(pack.mesh);
    Loop shiftedWrist = pack.wristLoop;
    for (int& idx : shiftedWrist) idx += baseVert;

    size_t bridgeStart = body.cursor();
    body.bridge(forearmEndLoop, shiftedWrist);
    if (foundBodyEdge && reverseBridge) {
        for (size_t fi = bridgeStart; fi < body.faces.size(); ++fi) {
            std::swap(body.faces[fi][1], body.faces[fi][3]);
        }
    }

    // Also verify half-edge consistency across shiftedWrist between bridge faces and hand faces.
    bool foundWristEdge = false;
    bool handInvertedVsBridge = false;
    for (size_t bfi = bridgeStart; bfi < body.faces.size() && !foundWristEdge; ++bfi) {
        const auto& bf = body.faces[bfi];
        for (int k = 0; k < 4 && !foundWristEdge; ++k) {
            int bu = bf[k], bv = bf[(k + 1) % 4];
            if (bu < baseVert || bv < baseVert) continue;
            for (size_t hfi = handStart; hfi < bridgeStart && !foundWristEdge; ++hfi) {
                const auto& hf = body.faces[hfi];
                for (int hk = 0; hk < 4; ++hk) {
                    int hu = hf[hk], hv = hf[(hk + 1) % 4];
                    if (hu == bu && hv == bv) { handInvertedVsBridge = true; foundWristEdge = true; break; }
                    if (hu == bv && hv == bu) { handInvertedVsBridge = false; foundWristEdge = true; break; }
                }
            }
        }
    }
    if (foundWristEdge && handInvertedVsBridge) {
        if (foundBodyEdge) {
            for (size_t fi = handStart; fi < bridgeStart; ++fi) {
                std::swap(body.faces[fi][1], body.faces[fi][3]);
            }
        } else {
            for (size_t fi = bridgeStart; fi < body.faces.size(); ++fi) {
                std::swap(body.faces[fi][1], body.faces[fi][3]);
            }
        }
    }

    pack.wristLoop = std::move(shiftedWrist);
    return pack;
}

} // namespace avatar::hand_template

#endif // AVATAR_HAND_TEMPLATE_HPP
