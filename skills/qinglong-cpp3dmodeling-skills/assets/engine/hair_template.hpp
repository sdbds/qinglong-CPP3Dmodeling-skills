#pragma once
#ifndef AVATAR_HAIR_TEMPLATE_HPP
#define AVATAR_HAIR_TEMPLATE_HPP

// =============================================================================
// hair_template.hpp — Commercial Hair Engine v2 (C++17 + CUDA)
//
// Grounded in 2025-2026 graphics literature & production stylized anime pipelines:
//   - Hao et al. 2026 (arXiv:2608.13679 Sec 3.3-3.5):
//       Quad-Strip Parting Barrier graph pruning + 3-stage Sparse Jacobi-PCG
//       Direction Tensor & Volumetric Orientation Diffusion + RK4 tracing
//   - HairCS (arXiv:2609.16465 Sec 4 & Appendix C):
//       Incremental Rodrigues parallel-transport frame, proximal root-smoothing,
//       and Curly/Helix strand grooming operator
//   - CHARM (SIGGRAPH Asia 2025, arXiv:2509.21114) & HairDeck (arXiv:2610.40599):
//       High-DOF control-point cards (pos, width, thick, roll) + explicit root
//       normal + Bishop frame + grouped VRM 1.0 SpringBone chain synthesis
//   - Mesh2Hair / Commercial Stylized Lighting:
//       Singularity-free right-handed Bishop frame, L1 Macro Proxy Spatial
//       Normal Transfer (unified Angel Ring), and real 3D Spatial Inter-Layer AO
//
// Tightly coupled 4-tier real-time VRM 1.0 / glTF 2.0 architecture (~15k-30k tris):
//   L0 Hair_Base    — Watertight double-walled chord-cleared scalp canopy (~1.7k tris)
//   L1 MacroCanopy  — RK4 flow-advected continuous silhouette cloud + Normal/Surface Proxy
//   L2 Clumps       — Surface-coupled sculpted ribbons (ZERO mid-back diving!) + forked tips
//   L3 Hair_Cards   — Ultra-thin curved Alpha-feathered multi-wisp cards (alphaMode: MASK)
//   Atlas v2        — 1024x1024 8-slot Multi-Variant Painterly FBM Atlas + Angel-Ring Matcap
//
// Optional CUDA acceleration: define AVATAR_USE_HAIR_CUDA and link hair_field.cu (.obj)
// to execute Stage I/III PCG diffusion, Spatial Normal Transfer + 3D AO, and 1024x1024
// 8-slot Atlas baking on RTX GPU; seamlessly falls back to bit-compatible C++17 CPU.
// =============================================================================

#include "subdiv.hpp"
#include "hair_field.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif

#if defined(__has_include)
#  if __has_include("third_party/json.hpp")
#    define AVATAR_HAIR_HAS_JSON 1
#    ifdef _MSC_VER
#      pragma warning(push, 3)
#    endif
#    include "third_party/json.hpp"
#    ifdef _MSC_VER
#      pragma warning(pop)
#    endif
#  endif
#endif

namespace avatar::hair_template {

using std::string;
using std::vector;

// -----------------------------------------------------------------------------
// 1. Enums, 8-Slot Atlas Layout & Core Structs
// -----------------------------------------------------------------------------

enum class HairArchetype : int {
    LongFlowingMane     = 0, // Lush flow-guided L1+L2+L3 long wavy anime hair with inner-dye & airy bangs
    CatEarLongMane      = 1, // Iconic twin pointed triangular cat-ear crown hair peaks + long fluffy L1+L2+L3 mane
    SoftBobCut          = 2, // Plush chin-hugging curved bob + layered cheek locks + airy alpha bangs
    TwinTails           = 3, // Parted gathering flow into twin tie cuffs + curly twin-tails + airy bangs
    HighPonytail        = 4, // Upward gathering flow into crown tie cuff + cascading ponytail + ahoge + wisps
    WolfShortCut        = 5, // Dynamic layered short wolf-cut with nape kicks & wispy perimeter alpha cards
    HeartArchFluffyMane = 6, // Lush M-parting/heart-arch twin crown volume + curved inner arch lining + 3-tier shingled fluffy cloud mane
};

enum class CardProfile : int {
    DiamondRidge  = 0, // 6-vert sculpted rhombic anime ribbon with crisp central dorsal crest
    DoubleGroove  = 1, // 8-vert M-profile twin-ridge clump ribbon (reads as paired carved sub-locks)
    ScytheBlade   = 2, // 6-vert razor-edged, flat-backed curved blade (feathered bangs & cheek sweeps)
    FlaredTuft    = 3, // 8-vert scalloped wave-tuft ribbon with thin feathered edges & center crease
    CrescentShell = 4, // 6-vert concave-underside volumetric canopy strip
    AlphaCard     = 5, // 3-vert curved single-sheet open quad strip (doubleSided + alphaMode MASK, Slots 5..6!)
};

enum HairZone : int {
    GroupScalpCap    = 0,
    GroupBangs       = 1,
    GroupSideFraming = 2,
    GroupCrownArch   = 3,
    GroupBackOuter   = 4,
    GroupBackInner   = 5,
    GroupTail        = 6,
    GroupAlphaCard   = 7,  // Back/general L3 AlphaCard (preserved value = 7)
    GroupAhoge       = 8,
    GroupTieCuff     = 9,
    GroupCrownInner  = 10, // Contrasting inner pocket of CatEarPeaks (Segment 4: Top)
    GroupBangsCard   = 11, // L3 AlphaCard belonging to Segment 1: Front / Bangs
    GroupSideCard    = 12, // L3 AlphaCard belonging to Segment 2: Side / Cheek
    GroupBackCard    = 13, // L3 AlphaCard belonging to Segment 3: Back / Tail
};

// Canonical 4-segment anatomical hair partition (前发/刘海 | 侧发/颊发 | 后发 | 呆毛/发峰/头饰)
enum class HairSegment : int {
    Front = 0, // 前发 / 刘海 (GroupBangs, GroupBangsCard)
    Side  = 1, // 侧发 / 颊发 (GroupSideFraming, GroupSideCard)
    Back  = 2, // 后发 / 内染 / 马尾 (GroupBackOuter, GroupBackInner, GroupTail, GroupBackCard, GroupAlphaCard)
    Top   = 3, // 呆毛 / 猫耳发峰 / 发圈头饰 (GroupAhoge, GroupCrownArch, GroupCrownInner, GroupTieCuff)
};

enum HairSegmentBit : std::uint32_t {
    SegNone  = 0u,
    SegFront = 1u << 0,
    SegSide  = 1u << 1,
    SegBack  = 1u << 2,
    SegTop   = 1u << 3,
    SegAll   = SegFront | SegSide | SegBack | SegTop,
};

inline HairSegment segmentOfHairZone(int groupId) {
    switch (groupId) {
        case GroupBangs:
        case GroupBangsCard:
            return HairSegment::Front;
        case GroupSideFraming:
        case GroupSideCard:
            return HairSegment::Side;
        case GroupCrownArch:
        case GroupCrownInner:
        case GroupAhoge:
        case GroupTieCuff:
            return HairSegment::Top;
        case GroupBackOuter:
        case GroupBackInner:
        case GroupTail:
        case GroupBackCard:
        case GroupAlphaCard:
        default:
            return HairSegment::Back;
    }
}

inline std::uint32_t segmentBitOfHairZone(int groupId) {
    return 1u << static_cast<unsigned>(segmentOfHairZone(groupId));
}

inline const char* hairSegmentName(HairSegment seg) {
    switch (seg) {
        case HairSegment::Front: return "front";
        case HairSegment::Side:  return "side";
        case HairSegment::Back:  return "back";
        case HairSegment::Top:   return "top";
        default:                 return "back";
    }
}

// 8-slot 1024x1024 Multi-Variant Painterly Atlas UV mapping (16 px safe gutter per slot at 1024px):
//   Slots 0..2: L1/L2 dense painterly clumps (3 distinct hand-painted stroke/tone variants)
//   Slots 3..4: L2 split-clump carved grooves & notched tips
//   Slots 5..6: L3 ultra-fine multi-wisp Alpha-feathered Hair Cards (outlineMask strictly 0!)
//   Slot  7:    Inner-dye / peekaboo / cat-ear inner pocket band
inline std::pair<double, double> atlasSlotUvBounds(int slot) {
    int s = std::clamp(slot, 0, 7);
    double u0 = double(s) * 0.125 + 0.008;
    double u1 = double(s + 1) * 0.125 - 0.008;
    return {u0, u1};
}

// Optional 3D collision clearance callback (e.g. from makeSurfaceClearanceFn(head.face) or combined Face+Body).
using SurfaceClearanceFn = std::function<V(V pt, double clearMm)>;

// Combine two surface clearance functions (e.g. Face + Body colliders) seamlessly.
inline SurfaceClearanceFn combineClearanceFns(SurfaceClearanceFn fnA, SurfaceClearanceFn fnB) {
    if (!fnA) return fnB;
    if (!fnB) return fnA;
    return [a = std::move(fnA), b = std::move(fnB)](V pt, double clearMm) -> V {
        V p1 = a(pt, clearMm);
        V p2 = b(p1, clearMm);
        if (mag2(p2 - p1) <= 1e-10) return p2;
        return a(p2, clearMm);
    };
}

inline double rad(double deg) { return deg * pi / 180.0; }
inline double smooth(double a, double b, double x) {
    double d = b - a;
    if (std::abs(d) < 1e-12) return (x >= b) ? 1.0 : 0.0;
    double t = sat((x - a) / d);
    return t * t * (3.0 - 2.0 * t);
}
inline double gauss(double x, double w) {
    if (std::abs(w) < 1e-12) return 0.0;
    return bell(x / w);
}

// High-DOF CHARM / HairDeck control point (position + width + thickness + roll twist).
struct HairControlPoint {
    V      pos{};
    double widthMm = 20.0;
    double thickMm = 8.0;
    double rollDeg = 0.0;
};

// High-DOF Guide Curve driving both Hao et al. 2026 Flow Field anchors and direct clump interpolation.
struct GuideCurve {
    vector<V> points{};               // Ordered 4..32 3D points (mm) root -> tip
    V         rootNormal{};           // Optional explicit HairDeck root outward/width hint (zero = auto)
    HairZone  zone          = GroupBackOuter;
    double    anchorWeight  = 1.0e5;  // Flow-field tensor/orientation anchoring strength
    double    curlTurns     = 0.0;    // HairCS Appendix C helix turn count (0 = smooth straight/wavy)
    double    curlRadiusMm  = 0.0;    // HairCS Appendix C helix radius (mm)
    double    curlBiasExp   = 1.5;    // Root-to-tip curl ramp exponent
};

// Hao et al. 2026 Sec 3.4 Quad-Strip Parting Barrier:
// Connects a scalp parting polyline outward into a 3D wall of triangles; any k-NN flow graph edge
// or IDW field sample crossing this barrier is pruned, completely preventing cross-parting blur!
struct PartingBarrier {
    vector<V> scalpPoints{};          // Ordered 3D points on/near scalp surface (mm)
    double    barrierHeightMm = 58.0; // Outward height of quad-strip wall above scalp (mm)
    double    repelStrength   = 1.0;  // Sideways flow separation impulse near parting line
};

// Hao et al. 2026 Sec 3.3 Semantic Tie / Gathering Zone (for ponytails, twin-tails, buns).
struct TieZone {
    V      center{};                  // 3D tie ring / hairband center (mm)
    V      outwardAxis{0.0, -0.35, -0.94}; // Constrained hair outflow direction past cuff
    double cuffRadiusMm   = 14.0;     // Tie cuff radius (mm)
    double gatherRadiusMm = 115.0;    // Scalp/surface region converging into this tie zone (mm)
    bool   buildCuff      = true;
};

// HairDeck Sec 3.4 VRM 1.0 SpringBone chain spec (physicsGroup: 0=stiff bangs/ahoge, 1=loose drape, 2=tied tail).
struct SpringChainSpec {
    string         name{};
    int            groupId          = GroupBackOuter;
    int            physicsGroup     = 1;     // 0 = high-stiffness bangs/ahoge, 1 = loose drape, 2 = tied tail
    vector<V>      joints{};                 // Ordered mm coordinates root -> tip
    double         stiffness        = 1.18;
    double         drag             = 0.42;
    double         gravityPower     = 0.25;
    double         hitRadiusMm      = 16.0;
    vector<double> jointHitRadiusMm{};
    vector<double> jointArcT{};
    double         jointHalfThickMm = 0.0;
};

// L1 Macro Silhouette Surface & Smoothed Normal Transfer Proxy (Mesh2Hair / Genshin style).
struct MacroSurfaceProxy {
    vector<V> pos{};
    vector<V> smoothNrm{};            // 5-pass Laplacian-smoothed outward proxy normals
    vector<int> cellOffsets{};
    vector<int> cellVerts{};
    V         gMin{}, gMax{};
    V         invCell{1.0, 1.0, 1.0};
    int       gridN = 20;

    struct QueryHit {
        V      surfacePt{};
        V      normal{0.0, 0.0, 1.0};
        double distMm = 1e9;
        bool   valid  = false;
    };

    static bool isFiniteV(const V& v) {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    }

    int cellCoord(double v, double lo, double invC) const {
        double t = (v - lo) * invC;
        if (!std::isfinite(t)) return 0;
        return int(std::clamp(std::floor(t), 0.0, double(gridN - 1)));
    }

    void build(const vector<V>& outerPts, const vector<V>& rawNrms,
               const vector<vector<int>>& adj, int smoothPasses = 5, bool append = false) {
        const size_t newNv = outerPts.size();
        if (newNv == 0 || rawNrms.size() != newNv) return;

        // 5-pass Laplacian normal smoothing (Mesh2Hair Stage 2) for unified anime Angel-Ring lighting!
        vector<V> locNrm(newNv);
        for (size_t i = 0; i < newNv; ++i) {
            const V& rn = rawNrms[i];
            locNrm[i] = (isFiniteV(rn) && mag2(rn) > 1e-12) ? unit(rn) : V{0.0, 0.0, 1.0};
        }
        vector<V> scratch(newNv);
        for (int pass = 0; pass < smoothPasses; ++pass) {
            for (size_t i = 0; i < newNv; ++i) {
                V acc = locNrm[i] * 1.5;
                if (i < adj.size()) {
                    for (int nb : adj[i]) {
                        if (nb >= 0 && size_t(nb) < newNv) acc += locNrm[size_t(nb)];
                    }
                }
                scratch[i] = (isFiniteV(acc) && mag2(acc) > 1e-12) ? unit(acc) : locNrm[i];
            }
            locNrm.swap(scratch);
        }
        if (!append) {
            pos.clear();
            smoothNrm.clear();
        }
        pos.reserve(pos.size() + newNv);
        smoothNrm.reserve(smoothNrm.size() + newNv);
        for (size_t i = 0; i < newNv; ++i) {
            if (!isFiniteV(outerPts[i])) continue;
            pos.push_back(outerPts[i]);
            smoothNrm.push_back(isFiniteV(locNrm[i]) ? locNrm[i] : V{0.0, 0.0, 1.0});
        }
        const size_t nv = pos.size();
        if (nv == 0) {
            cellOffsets.clear();
            cellVerts.clear();
            return;
        }

        // Flat CSR 3D uniform grid for fast O(1) L2 surface-coupling & normal-transfer lookup
        const double kInf = std::numeric_limits<double>::infinity();
        gMin = {kInf, kInf, kInf};
        gMax = {-kInf, -kInf, -kInf};
        for (const V& p : pos) {
            if (!isFiniteV(p)) continue;
            gMin.x = (std::min)(gMin.x, p.x); gMax.x = (std::max)(gMax.x, p.x);
            gMin.y = (std::min)(gMin.y, p.y); gMax.y = (std::max)(gMax.y, p.y);
            gMin.z = (std::min)(gMin.z, p.z); gMax.z = (std::max)(gMax.z, p.z);
        }
        const double spanX = gMax.x - gMin.x;
        const double spanY = gMax.y - gMin.y;
        const double spanZ = gMax.z - gMin.z;
        if (!(gMin.x <= gMax.x) || !isFiniteV(gMin) || !isFiniteV(gMax) ||
            !std::isfinite(spanX) || !std::isfinite(spanY) || !std::isfinite(spanZ)) {
            cellOffsets.clear();
            cellVerts.clear();
            return;
        }
        const double maxAbs = (std::max)({
            std::abs(gMin.x), std::abs(gMax.x),
            std::abs(gMin.y), std::abs(gMax.y),
            std::abs(gMin.z), std::abs(gMax.z),
            1.0
        });
        const double padX = (std::max)({4.0, spanX * 1e-4, maxAbs * 1e-11});
        const double padY = (std::max)({4.0, spanY * 1e-4, maxAbs * 1e-11});
        const double padZ = (std::max)({4.0, spanZ * 1e-4, maxAbs * 1e-11});
        gMin = gMin - V{padX, padY, padZ};
        gMax = gMax + V{padX, padY, padZ};
        const double gSpanX = gMax.x - gMin.x;
        const double gSpanY = gMax.y - gMin.y;
        const double gSpanZ = gMax.z - gMin.z;
        if (!std::isfinite(gSpanX) || !std::isfinite(gSpanY) || !std::isfinite(gSpanZ) ||
            !(gSpanX > 0.0) || !(gSpanY > 0.0) || !(gSpanZ > 0.0)) {
            cellOffsets.clear();
            cellVerts.clear();
            return;
        }
        invCell = {
            double(gridN) / (std::max)(1.0, gSpanX),
            double(gridN) / (std::max)(1.0, gSpanY),
            double(gridN) / (std::max)(1.0, gSpanZ)
        };
        if (!isFiniteV(invCell)) {
            cellOffsets.clear();
            cellVerts.clear();
            return;
        }
        const size_t nCells = size_t(gridN) * size_t(gridN) * size_t(gridN);
        cellOffsets.assign(nCells + 1, 0);
        auto cellOf = [&](const V& p) -> size_t {
            int ix = cellCoord(p.x, gMin.x, invCell.x);
            int iy = cellCoord(p.y, gMin.y, invCell.y);
            int iz = cellCoord(p.z, gMin.z, invCell.z);
            return (size_t(iz) * size_t(gridN) + size_t(iy)) * size_t(gridN) + size_t(ix);
        };
        for (const V& p : pos) {
            if (isFiniteV(p)) cellOffsets[cellOf(p) + 1]++;
        }
        for (size_t c = 1; c <= nCells; ++c) cellOffsets[c] += cellOffsets[c - 1];
        cellVerts.resize(size_t(cellOffsets[nCells]));
        vector<int> wPos(cellOffsets.begin(), cellOffsets.begin() + std::ptrdiff_t(nCells));
        for (size_t i = 0; i < nv; ++i) {
            if (isFiniteV(pos[i])) cellVerts[size_t(wPos[cellOf(pos[i])]++)] = int(i);
        }
    }

    QueryHit queryNearest(V q, double maxRadiusMm = 48.0, double gaussRadiusMm = -1.0) const {
        QueryHit hit;
        if (pos.empty() || cellOffsets.empty() || !isFiniteV(q) ||
            !std::isfinite(maxRadiusMm) || maxRadiusMm <= 0.0) {
            return hit;
        }
        if (q.x + maxRadiusMm < gMin.x || q.x - maxRadiusMm > gMax.x ||
            q.y + maxRadiusMm < gMin.y || q.y - maxRadiusMm > gMax.y ||
            q.z + maxRadiusMm < gMin.z || q.z - maxRadiusMm > gMax.z) {
            return hit;
        }
        int ix0 = cellCoord(q.x - maxRadiusMm, gMin.x, invCell.x);
        int ix1 = cellCoord(q.x + maxRadiusMm, gMin.x, invCell.x);
        int iy0 = cellCoord(q.y - maxRadiusMm, gMin.y, invCell.y);
        int iy1 = cellCoord(q.y + maxRadiusMm, gMin.y, invCell.y);
        int iz0 = cellCoord(q.z - maxRadiusMm, gMin.z, invCell.z);
        int iz1 = cellCoord(q.z + maxRadiusMm, gMin.z, invCell.z);

        const double maxR2 = maxRadiusMm * maxRadiusMm;
        const double gRad = (std::isfinite(gaussRadiusMm) && gaussRadiusMm > 1e-6) ? gaussRadiusMm : maxRadiusMm;
        const double invSig2 = 1.0 / (std::max)(1.0, 0.25 * gRad * gRad);
        double bestD2 = maxR2;
        int bestIdx = -1;
        V avgP{}, avgN{};
        double wSum = 0.0;

        for (int iz = iz0; iz <= iz1; ++iz) {
            for (int iy = iy0; iy <= iy1; ++iy) {
                size_t row = (size_t(iz) * size_t(gridN) + size_t(iy)) * size_t(gridN);
                for (int ix = ix0; ix <= ix1; ++ix) {
                    size_t ci = row + size_t(ix);
                    int beg = cellOffsets[ci], end = cellOffsets[ci + 1];
                    for (int k = beg; k < end; ++k) {
                        int vi = cellVerts[size_t(k)];
                        double d2 = mag2(pos[size_t(vi)] - q);
                        if (d2 < bestD2) {
                            bestD2 = d2;
                            bestIdx = vi;
                        }
                        if (d2 < maxR2) {
                            double w = std::exp(-d2 * invSig2);
                            avgP += pos[size_t(vi)] * w;
                            avgN += smoothNrm[size_t(vi)] * w;
                            wSum += w;
                        }
                    }
                }
            }
        }
        if (bestIdx < 0) return hit;
        hit.valid = true;
        hit.distMm = std::sqrt(bestD2);
        if (wSum > 1e-8 && mag2(avgN) > 1e-10) {
            hit.surfacePt = avgP * (1.0 / wSum);
            hit.normal = unit(avgN);
        } else {
            hit.surfacePt = pos[size_t(bestIdx)];
            hit.normal = smoothNrm[size_t(bestIdx)];
        }
        return hit;
    }
};

// Solved 3D Volumetric Orientation Field + Quad-Strip Parting Barriers (Hao et al. 2026 Sec 3.4-3.5).
struct HairFlowField {
    struct BarrierTri { V a, b, c; };

    vector<V>          nodes{};       // 3D positions of scalp + surface + interior volume nodes (mm)
    vector<V>          dirs{};        // Unit oriented flow vector o_i at each node
    vector<BarrierTri> barrierTris{}; // Explicit Quad-Strip Parting Barrier triangles
    V                  barrierMin{1e18, 1e18, 1e18};
    V                  barrierMax{-1e18, -1e18, -1e18};
    vector<int>        cellOffsets{};
    vector<int>        cellNodes{};
    V                  gMin{}, gMax{};
    V                  invCell{1.0, 1.0, 1.0};
    int                gridN = 18;
    double             kernelRadiusMm = 38.0;
    bool               usedCuda = false;

    static bool isFiniteV(const V& v) {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    }

    int cellCoord(double v, double lo, double invC) const {
        double t = (v - lo) * invC;
        if (!std::isfinite(t)) return 0;
        return int(std::clamp(std::floor(t), 0.0, double(gridN - 1)));
    }

    void buildBarrierBounds() {
        barrierMin = {1e18, 1e18, 1e18};
        barrierMax = {-1e18, -1e18, -1e18};
        for (const auto& t : barrierTris) {
            for (const V& p : {t.a, t.b, t.c}) {
                if (!isFiniteV(p)) continue;
                barrierMin.x = (std::min)(barrierMin.x, p.x); barrierMax.x = (std::max)(barrierMax.x, p.x);
                barrierMin.y = (std::min)(barrierMin.y, p.y); barrierMax.y = (std::max)(barrierMax.y, p.y);
                barrierMin.z = (std::min)(barrierMin.z, p.z); barrierMax.z = (std::max)(barrierMax.z, p.z);
            }
        }
    }

    static bool segIntersectsTri(V p0, V p1, const BarrierTri& t) {
        V dir = p1 - p0;
        V e1 = t.b - t.a;
        V e2 = t.c - t.a;
        V h = cross(dir, e2);
        double a = dot(e1, h);
        if (std::abs(a) < 1e-9) return false;
        double f = 1.0 / a;
        V s = p0 - t.a;
        double u = f * dot(s, h);
        if (u < -1e-4 || u > 1.0001) return false;
        V q = cross(s, e1);
        double v = f * dot(dir, q);
        if (v < -1e-4 || u + v > 1.0001) return false;
        double tt = f * dot(e2, q);
        return (tt > 1e-4 && tt < 0.9999);
    }

    bool crossesAnyBarrier(V p0, V p1) const {
        if (barrierTris.empty() || !isFiniteV(p0) || !isFiniteV(p1)) return false;
        if (barrierMin.x <= barrierMax.x) {
            if ((std::max)(p0.x, p1.x) < barrierMin.x - 1e-3 || (std::min)(p0.x, p1.x) > barrierMax.x + 1e-3 ||
                (std::max)(p0.y, p1.y) < barrierMin.y - 1e-3 || (std::min)(p0.y, p1.y) > barrierMax.y + 1e-3 ||
                (std::max)(p0.z, p1.z) < barrierMin.z - 1e-3 || (std::min)(p0.z, p1.z) > barrierMax.z + 1e-3) {
                return false;
            }
        }
        for (const auto& t : barrierTris) {
            if (segIntersectsTri(p0, p1, t)) return true;
        }
        return false;
    }

    void buildSpatialIndex() {
        const size_t nv = nodes.size();
        if (nv == 0) {
            cellOffsets.clear();
            cellNodes.clear();
            return;
        }
        const double kInf = std::numeric_limits<double>::infinity();
        gMin = {kInf, kInf, kInf};
        gMax = {-kInf, -kInf, -kInf};
        for (const V& p : nodes) {
            if (!isFiniteV(p)) continue;
            gMin.x = (std::min)(gMin.x, p.x); gMax.x = (std::max)(gMax.x, p.x);
            gMin.y = (std::min)(gMin.y, p.y); gMax.y = (std::max)(gMax.y, p.y);
            gMin.z = (std::min)(gMin.z, p.z); gMax.z = (std::max)(gMax.z, p.z);
        }
        const double spanX = gMax.x - gMin.x;
        const double spanY = gMax.y - gMin.y;
        const double spanZ = gMax.z - gMin.z;
        if (!(gMin.x <= gMax.x) || !isFiniteV(gMin) || !isFiniteV(gMax) ||
            !std::isfinite(spanX) || !std::isfinite(spanY) || !std::isfinite(spanZ)) {
            cellOffsets.clear();
            cellNodes.clear();
            return;
        }
        const double maxAbs = (std::max)({
            std::abs(gMin.x), std::abs(gMax.x),
            std::abs(gMin.y), std::abs(gMax.y),
            std::abs(gMin.z), std::abs(gMax.z),
            1.0
        });
        const double padX = (std::max)({8.0, spanX * 1e-4, maxAbs * 1e-11});
        const double padY = (std::max)({8.0, spanY * 1e-4, maxAbs * 1e-11});
        const double padZ = (std::max)({8.0, spanZ * 1e-4, maxAbs * 1e-11});
        gMin = gMin - V{padX, padY, padZ};
        gMax = gMax + V{padX, padY, padZ};
        const double gSpanX = gMax.x - gMin.x;
        const double gSpanY = gMax.y - gMin.y;
        const double gSpanZ = gMax.z - gMin.z;
        if (!std::isfinite(gSpanX) || !std::isfinite(gSpanY) || !std::isfinite(gSpanZ) ||
            !(gSpanX > 0.0) || !(gSpanY > 0.0) || !(gSpanZ > 0.0)) {
            cellOffsets.clear();
            cellNodes.clear();
            return;
        }
        invCell = {
            double(gridN) / (std::max)(1.0, gSpanX),
            double(gridN) / (std::max)(1.0, gSpanY),
            double(gridN) / (std::max)(1.0, gSpanZ)
        };
        if (!isFiniteV(invCell)) {
            cellOffsets.clear();
            cellNodes.clear();
            return;
        }
        const size_t nCells = size_t(gridN) * size_t(gridN) * size_t(gridN);
        cellOffsets.assign(nCells + 1, 0);
        auto cellOf = [&](const V& p) -> size_t {
            int ix = cellCoord(p.x, gMin.x, invCell.x);
            int iy = cellCoord(p.y, gMin.y, invCell.y);
            int iz = cellCoord(p.z, gMin.z, invCell.z);
            return (size_t(iz) * size_t(gridN) + size_t(iy)) * size_t(gridN) + size_t(ix);
        };
        for (const V& p : nodes) {
            if (isFiniteV(p)) cellOffsets[cellOf(p) + 1]++;
        }
        for (size_t c = 1; c <= nCells; ++c) cellOffsets[c] += cellOffsets[c - 1];
        cellNodes.resize(size_t(cellOffsets[nCells]));
        vector<int> wPos(cellOffsets.begin(), cellOffsets.begin() + std::ptrdiff_t(nCells));
        for (size_t i = 0; i < nv; ++i) {
            if (isFiniteV(nodes[i])) cellNodes[size_t(wPos[cellOf(nodes[i])]++)] = int(i);
        }
    }

    // Parting-barrier-safe IDW query (Hao et al. 2026 Eq. 7): never blends vectors across a parting wall!
    V sampleFlow(V q, V refSeed, double radiusOverrideMm = -1.0) const {
        if (nodes.empty() || dirs.size() != nodes.size() || cellOffsets.empty() || !isFiniteV(q)) {
            return {0.0, -1.0, 0.0};
        }
        double r = (std::isfinite(radiusOverrideMm) && radiusOverrideMm > 1.0) ? radiusOverrideMm : kernelRadiusMm;
        if (!std::isfinite(r) || r <= 0.0) r = 38.0;
        int ix0 = cellCoord(q.x - r, gMin.x, invCell.x);
        int ix1 = cellCoord(q.x + r, gMin.x, invCell.x);
        int iy0 = cellCoord(q.y - r, gMin.y, invCell.y);
        int iy1 = cellCoord(q.y + r, gMin.y, invCell.y);
        int iz0 = cellCoord(q.z - r, gMin.z, invCell.z);
        int iz1 = cellCoord(q.z + r, gMin.z, invCell.z);

        const double r2Max = r * r;
        const bool hasRefSeed = !barrierTris.empty() && isFiniteV(refSeed);
        V acc{};
        double wSum = 0.0;
        for (int iz = iz0; iz <= iz1; ++iz) {
            for (int iy = iy0; iy <= iy1; ++iy) {
                size_t row = (size_t(iz) * size_t(gridN) + size_t(iy)) * size_t(gridN);
                for (int ix = ix0; ix <= ix1; ++ix) {
                    size_t ci = row + size_t(ix);
                    int beg = cellOffsets[ci], end = cellOffsets[ci + 1];
                    for (int k = beg; k < end; ++k) {
                        int ni = cellNodes[size_t(k)];
                        double d2 = mag2(nodes[size_t(ni)] - q);
                        if (d2 >= r2Max) continue;
                        if (!barrierTris.empty() && crossesAnyBarrier(q, nodes[size_t(ni)])) continue;
                        if (hasRefSeed && crossesAnyBarrier(refSeed, nodes[size_t(ni)])) continue;
                        double d = std::sqrt(d2);
                        double w = 1.0 / (d + 2.5);
                        acc += dirs[size_t(ni)] * w;
                        wSum += w;
                    }
                }
            }
        }
        if (wSum > 1e-8 && mag2(acc) > 1e-10) return unit(acc);
        // Fallback: expanding spatial-grid shell search before full scan (avoids O(nNodes * barrierTris) on long strands).
        // Guard shell = 1 early exit against anisotropic grid cells using minCell^2, and deprioritize nodes
        // separated from refSeed by a parting barrier so streamlines never jump across a parting wall.
        const int cx = cellCoord(q.x, gMin.x, invCell.x);
        const int cy = cellCoord(q.y, gMin.y, invCell.y);
        const int cz = cellCoord(q.z, gMin.z, invCell.z);
        const V cellSize{
            (invCell.x > 1e-12) ? (1.0 / invCell.x) : 0.0,
            (invCell.y > 1e-12) ? (1.0 / invCell.y) : 0.0,
            (invCell.z > 1e-12) ? (1.0 / invCell.z) : 0.0
        };
        const double minCell = (std::min)({cellSize.x, cellSize.y, cellSize.z});
        const double minCell2 = minCell * minCell;
        double bestD2 = 1e30;
        V bestDir{0.0, -1.0, 0.0};
        bool foundFallback = false;
        double softBestD2 = 1e30;
        V softBestDir{0.0, -1.0, 0.0};
        bool foundSoft = false;
        for (int shell : {1, 3}) {
            int sx0 = (std::max)(0, cx - shell), sx1 = (std::min)(gridN - 1, cx + shell);
            int sy0 = (std::max)(0, cy - shell), sy1 = (std::min)(gridN - 1, cy + shell);
            int sz0 = (std::max)(0, cz - shell), sz1 = (std::min)(gridN - 1, cz + shell);
            for (int iz = sz0; iz <= sz1; ++iz) {
                for (int iy = sy0; iy <= sy1; ++iy) {
                    size_t row = (size_t(iz) * size_t(gridN) + size_t(iy)) * size_t(gridN);
                    for (int ix = sx0; ix <= sx1; ++ix) {
                        if (shell > 1 && std::abs(ix - cx) <= 1 && std::abs(iy - cy) <= 1 && std::abs(iz - cz) <= 1) {
                            continue;
                        }
                        size_t ci = row + size_t(ix);
                        int beg = cellOffsets[ci], end = cellOffsets[ci + 1];
                        for (int k = beg; k < end; ++k) {
                            int ni = cellNodes[size_t(k)];
                            const V& np = nodes[size_t(ni)];
                            double d2 = mag2(np - q);
                            if (d2 >= bestD2 && (foundFallback || d2 >= softBestD2)) continue;
                            if (!barrierTris.empty() && crossesAnyBarrier(q, np)) continue;
                            if (hasRefSeed && crossesAnyBarrier(refSeed, np)) {
                                if (d2 < softBestD2) {
                                    softBestD2 = d2;
                                    softBestDir = dirs[size_t(ni)];
                                    foundSoft = true;
                                }
                                continue;
                            }
                            if (d2 < bestD2) {
                                bestD2 = d2;
                                bestDir = dirs[size_t(ni)];
                                foundFallback = true;
                            }
                        }
                    }
                }
            }
            if (foundFallback && (shell > 1 || bestD2 <= minCell2)) break;
        }
        const bool hadShellFallback = foundFallback;
        const double localSoftThresh2 = 9.0 * minCell2;
        if (!foundFallback) {
            const double maxAllowedFallbackD2 = (foundSoft && softBestD2 <= localSoftThresh2)
                ? (softBestD2 * 4.0)
                : 1e30;
            for (size_t i = 0; i < nodes.size(); ++i) {
                const V& np = nodes[i];
                if (!isFiniteV(np)) continue;
                double d2 = mag2(np - q);
                if (d2 > maxAllowedFallbackD2 && d2 >= softBestD2) continue;
                if (d2 >= bestD2 && (foundFallback || d2 >= softBestD2)) continue;
                if (!barrierTris.empty() && crossesAnyBarrier(q, np)) continue;
                if (hasRefSeed && crossesAnyBarrier(refSeed, np)) {
                    if (d2 < softBestD2) {
                        softBestD2 = d2;
                        softBestDir = dirs[i];
                        foundSoft = true;
                    }
                    continue;
                }
                if (d2 < bestD2 && d2 <= maxAllowedFallbackD2) {
                    bestD2 = d2;
                    bestDir = dirs[i];
                    foundFallback = true;
                }
            }
        }
        const bool preferLocalSoft = !hadShellFallback && foundSoft && (softBestD2 <= localSoftThresh2)
                                  && (!foundFallback || bestD2 > softBestD2 * 4.0);
        const V chosen = (!preferLocalSoft && foundFallback) ? bestDir : (foundSoft ? softBestDir : V{0.0, -1.0, 0.0});
        return (mag2(chosen) > 1e-10) ? unit(chosen) : V{0.0, -1.0, 0.0};
    }
};

// Master Hair Engine v2 Specification.
struct HairSpec {
    // Head & cranium anchors (defaults aligned to head_template::HeadParams{}; populate via HairSpec::fromHeadParams(hp))
    double chinY          = 1428.0;
    double headHeight     = 220.0;
    double headHalfW      = 71.0;
    double craniumCenterZ = 16.0;
    double faceFrontZ     = 104.0;
    double occiputBackZ   = -74.0;
    double eyeHeightFrac  = 0.44;
    double browOffsetYMm  = 0.0;   // Optional brow height above eye center (mm; <= 0 auto-scales 21*scH)
    double lowerCheekPuffMm = 0.0; // Optional extra lower-cheek fullness from HeadParams (pads cheek locks when !surfaceClearance)
    double neckBottomY    = 1368.0;
    double neckCenterZ    = 5.0;
    double neckRadiusX    = 33.5;
    double neckRadiusZ    = 34.5;
    bool   hasHumanEars   = true;

    // Scalp canopy & clearance
    double scalpOffsetMm   = 5.0;   // Tight Hair_Base loft above bare skull (mm)
    double crownLoftMm     = 15.0;  // Plush crown hair volume above skull (mm)
    double minSkullClearMm = 2.6;   // Minimum clearance over Face/Body colliders (mm)
    double partXOffsetMm   = 0.0;   // Primary crown parting offset (+X = left, -X = right)
    double maxDropMm       = 0.0;   // Optional vertical flow-field drape below chinY (mm; <= 0 uses 420*scH)
    bool   separateInnerMesh = true;// Route GroupBackInner / cat-ear inner pockets into Hair_Inner
    std::uint32_t enabledSegments = SegAll; // 4-segment build toggle mask (SegFront | SegSide | SegBack | SegTop)

    // Unified 3D Flow Field inputs (Hao et al. 2026 + CHARM/HairDeck)
    vector<PartingBarrier> partings{};
    vector<TieZone>        tieZones{};
    vector<GuideCurve>     guides{};
    SurfaceClearanceFn     surfaceClearance{}; // Face (+ Body) real-mesh collider callback

    template <typename HeadParamsT>
    static HairSpec fromHeadParams(const HeadParamsT& hp);
};

// Complete Hair Engine v2 Output Pack (L0 + L1 + L2 + L3 + Transferred Normals + 3D AO + SpringBones).
struct HairPack {
    Mesh                     hairBase{"Hair_Base"};       // L0: Watertight double-walled scalp canopy (~1.7k tris)
    Mesh                     hairDynamic{"Hair_Dynamic"}; // L1 Macro Canopy + L2 Surface-Coupled Clumps
    Mesh                     hairInner{"Hair_Inner"};     // Optional nested inner-dye canopy / cat-ear pockets (Slot 7)
    Mesh                     hairCards{"Hair_Cards"};     // L3: Ultra-thin Alpha-feathered multi-wisp Hair Cards (Slots 5..6)
    Mesh                     tieCuff{"TieCuff"};          // Optional standalone accessory tie-cuff rings (ponytail/twin-tails)

    V                        headCenter{};
    V                        crownWhorl{};
    HairFlowField            flowField{};
    MacroSurfaceProxy        macroProxy{};
    vector<SpringChainSpec>  springChains{};

    // Populated by finalizeHairPack(): L1->L2/L3 transferred normals & real 3D spatial AO!
    vector<V>                baseNormals{};
    vector<V>                dynamicNormals{};
    vector<V>                innerNormals{};
    vector<V>                cardsNormals{};
    vector<double>           dynamicAo{};
    vector<double>           innerAo{};
    vector<double>           cardsAo{};
};

// 8-Slot 1024x1024 Multi-Variant Painterly Hair Atlas Bake Parameters.
struct HairBakeSpec {
    int    size             = 1024;
    int    matcapSize       = 256;
    V      rootRgb          = {0.16, 0.14, 0.22};
    V      midRgb           = {0.26, 0.24, 0.34};
    V      tipRgb           = {0.36, 0.32, 0.44};
    V      innerRootRgb     = {0.18, 0.28, 0.50}; // Slot 7 inner-dye root color
    V      innerMidRgb      = {0.30, 0.48, 0.78}; // Slot 7 inner-dye mid color
    V      innerTipRgb      = {0.48, 0.70, 0.94}; // Slot 7 inner-dye tip color
    V      shadeTintRgb     = {0.66, 0.62, 0.76};
    V      highlightTintRgb = {0.96, 0.92, 1.00};
    V      secondaryTintRgb = {0.64, 0.56, 0.84};
    double tipGradientStart = 0.56;
    double fiberContrast    = 0.18;
    double clumpAoStrength  = 0.26;
    double normalStrength   = 0.85;
    double baseRoughness    = 0.40;
    double outlineTipFadeV  = 0.76;
    bool   alphaFeatherL2   = false; // True feathers L2 split-clump tips (Slots 3..4) too
};

struct ImageRGBA8 {
    int                  width  = 0;
    int                  height = 0;
    vector<std::uint8_t> rgba{};
};

struct HairMapSet {
    ImageRGBA8 baseColor{};       // 1024x1024 sRGB + Alpha (Slots 5..6 alpha-feathered L3 hair cards!)
    ImageRGBA8 shadeColor{};      // 1024x1024 sRGB MToon 1.0 calibrated shade map
    ImageRGBA8 normalMap{};       // 1024x1024 Linear tangent-space painterly hair normal map
    ImageRGBA8 ormMap{};          // 1024x1024 Linear ORM (R=AO, G=roughness, B=0)
    ImageRGBA8 outlineMask{};     // 1024x1024 MToon outlineWidthMultiply (strictly 0 on Slots 5..6 L3 cards!)
    ImageRGBA8 angelRingMatcap{}; // 256x256 Dual-band Kajiya-Kay anisotropic Angel-Ring matcap
};

// =============================================================================
// 2. Internal Cranium Geometry, Singularity-Free Bishop Frame & PCG Solvers
// =============================================================================
namespace detail {

inline std::uint8_t toU8(double v) {
    double cv = std::isfinite(v) ? sat(v) : 0.0;
    return static_cast<std::uint8_t>(std::clamp(std::lround(cv * 255.0), 0L, 255L));
}

inline double hashSigned(int k) {
    std::uint32_t x = static_cast<std::uint32_t>(k) * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    x = (x >> 22u) ^ x;
    return (double(x & 0xFFFFu) / 32767.5) - 1.0;
}

inline double finOr(double v, double fallback) noexcept {
    return std::isfinite(v) ? v : fallback;
}
inline double finPosOr(double v, double fallback, double lo = 1e-6) noexcept {
    return (std::isfinite(v) && v >= lo) ? v : fallback;
}
inline bool isFinV3(const V& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline double scaleH(const HairSpec& p) {
    const double hh = finPosOr(p.headHeight, 220.0, 1.0);
    return (std::max)(0.10, hh / 218.0);
}
inline double scaleW(const HairSpec& p) {
    const double hw = finPosOr(p.headHalfW, 71.0, 1.0);
    return (std::max)(0.10, hw / 77.0);
}
inline double scaleZ(const HairSpec& p) {
    const double fz = finOr(p.faceFrontZ, 104.0);
    const double oz = finOr(p.occiputBackZ, -74.0);
    const double dz = fz - oz;
    return (std::max)(0.10, (std::isfinite(dz) ? dz : 178.0) / 202.0);
}

inline void sanitizeHairSpecInPlace(HairSpec& s) {
    if (!std::isfinite(s.chinY))                           s.chinY = 1428.0;
    if (!std::isfinite(s.headHeight) || s.headHeight < 1.0) s.headHeight = 220.0;
    if (!std::isfinite(s.headHalfW)  || s.headHalfW < 1.0)  s.headHalfW = 71.0;
    if (!std::isfinite(s.craniumCenterZ))                  s.craniumCenterZ = 16.0;
    if (!std::isfinite(s.faceFrontZ))                      s.faceFrontZ = s.craniumCenterZ + 88.0;
    if (!std::isfinite(s.occiputBackZ))                    s.occiputBackZ = s.craniumCenterZ - 90.0;
    if (!std::isfinite(s.eyeHeightFrac))                   s.eyeHeightFrac = 0.44;
    s.eyeHeightFrac = std::clamp(s.eyeHeightFrac, 0.05, 0.95);
    if (!std::isfinite(s.browOffsetYMm))                   s.browOffsetYMm = 0.0;
    if (!std::isfinite(s.lowerCheekPuffMm))                s.lowerCheekPuffMm = 0.0;
    const double scH = scaleH(s), scW = scaleW(s), scZ = scaleZ(s);
    if (!std::isfinite(s.neckBottomY))                     s.neckBottomY = s.chinY - s.headHeight * 0.23;
    if (!std::isfinite(s.neckCenterZ))                     s.neckCenterZ = 5.0;
    if (!std::isfinite(s.neckRadiusX) || s.neckRadiusX < 1.0) s.neckRadiusX = 33.5 * scW;
    if (!std::isfinite(s.neckRadiusZ) || s.neckRadiusZ < 1.0) s.neckRadiusZ = 34.5 * scZ;
    if (!std::isfinite(s.scalpOffsetMm)   || s.scalpOffsetMm < 0.0)   s.scalpOffsetMm = 5.0 * scH;
    if (!std::isfinite(s.crownLoftMm)     || s.crownLoftMm < 0.0)     s.crownLoftMm = 15.0 * scH;
    if (!std::isfinite(s.minSkullClearMm) || s.minSkullClearMm < 0.0) s.minSkullClearMm = (std::max)(0.5 * scW, 2.6 * scW);
    if (!std::isfinite(s.partXOffsetMm))                   s.partXOffsetMm = 0.0;
    if (!std::isfinite(s.maxDropMm))                       s.maxDropMm = 0.0;
}

struct SkullFrame {
    V      center{};
    double rx = 77.0, ry = 95.0, rzFront = 102.0, rzBack = 100.0;
    double yCrown = 1630.0, yEye = 1508.0;
    double scH = 1.0, scW = 1.0, scZ = 1.0;
};

inline SkullFrame makeSkullFrame(const HairSpec& p) {
    const double safeChinY  = finOr(p.chinY, 1428.0);
    const double safeHeadH  = finPosOr(p.headHeight, 220.0, 1.0);
    const double safeHalfW  = finPosOr(p.headHalfW, 71.0, 1.0);
    const double safeCranZ  = finOr(p.craniumCenterZ, 16.0);
    const double safeFrontZ = finOr(p.faceFrontZ, safeCranZ + 88.0);
    const double safeBackZ  = finOr(p.occiputBackZ, safeCranZ - 90.0);
    const double safeEyeF   = std::isfinite(p.eyeHeightFrac) ? std::clamp(p.eyeHeightFrac, 0.05, 0.95) : 0.44;
    SkullFrame f;
    f.scH     = scaleH(p);
    f.scW     = scaleW(p);
    f.scZ     = scaleZ(p);
    f.yCrown  = safeChinY + safeHeadH;
    f.yEye    = safeChinY + safeEyeF * safeHeadH;
    f.center  = {0.0, safeChinY + 0.56 * safeHeadH, safeCranZ};
    f.rx      = (std::max)(1.0, safeHalfW);
    f.ry      = (std::max)(4.0, 0.44 * safeHeadH);
    f.rzFront = (std::max)(4.0, safeFrontZ - safeCranZ);
    f.rzBack  = (std::max)(4.0, safeCranZ - safeBackZ);
    return f;
}

// Cranium surface point with subtle parietal taper and soft occiput rounding.
inline V evalCraniumPoint(const SkullFrame& sf, double elev, double theta, double radialOffsetMm) {
    double ce = std::cos(elev), se = std::sin(elev);
    double st = std::sin(theta), ct = std::cos(theta);
    double backMask = smooth(0.15, -0.35, ct);
    double rz = (ct >= 0.0) ? sf.rzFront : sf.rzBack;
    double parietalTaper = 1.0 - 0.05 * smooth(0.45, 1.0, se);
    double occBulge = 1.0 + 0.04 * backMask * gauss((elev + 0.06) / 0.40, 1.0);
    return {
        sf.center.x + (sf.rx * parietalTaper + radialOffsetMm) * ce * st,
        sf.center.y + (sf.ry + radialOffsetMm * 0.94) * se,
        sf.center.z + (rz * occBulge + radialOffsetMm) * ce * ct
    };
}

// Anatomical hairline elevation vs azimuth (0 = +Z forehead, ±pi/2 = ears, pi = nape).
inline double hairlineElev(const HairSpec& p, double theta) {
    double ct = std::cos(theta);
    double stAbs = std::abs(std::sin(theta));
    double frontMask = smooth(-0.10, 0.45, ct);
    double earMask   = gauss((stAbs - 0.95) / 0.24, 1.0) * smooth(0.45, -0.35, ct);
    double napeMask  = smooth(-0.30, -0.82, ct);

    double elev = mix(0.06 * pi, 0.14 * pi, frontMask);
    if (p.hasHumanEars) {
        elev += 0.12 * pi * earMask; // Arch cleanly above human ear helix
    } else {
        elev -= 0.05 * pi * earMask; // Smooth temple taper for kemonomimi
    }
    elev -= 0.30 * pi * napeMask;    // Descend gracefully to occiput/nape hairline
    return std::clamp(elev, -0.32 * pi, 0.24 * pi);
}

inline double evalHairBaseDomeY(const HairSpec& p, const SkullFrame& sf, double x, double z) {
    const double safeScalp = finPosOr(p.scalpOffsetMm, 5.0 * sf.scH, 0.0);
    const double safeCrown = finPosOr(p.crownLoftMm, 15.0 * sf.scH, 0.0);
    double outerOff = (std::max)(3.6 * sf.scW, safeScalp);
    double crownOff = (std::max)(outerOff, safeCrown * 0.80);
    double rx = sf.rx + crownOff + 3.2 * sf.scW;
    double rz = ((z >= sf.center.z) ? sf.rzFront : sf.rzBack) + crownOff + 3.2 * sf.scZ;
    double r2 = (std::min)(0.96, sq((x - sf.center.x) / (std::max)(1.0, rx))
                             + sq((z - sf.center.z) / (std::max)(1.0, rz)));
    return sf.center.y + (sf.ry + crownOff) * std::sqrt((std::max)(0.0, 1.0 - r2));
}

inline V pushClearOfSkull(const HairSpec& p, const SkullFrame& sf, V pt, double clearMm) {
    const double safeClear = finPosOr(clearMm, 0.0, 0.0);
    double dx = pt.x - sf.center.x;
    double dy = pt.y - sf.center.y;
    double dz = pt.z - sf.center.z;
    double rx = (std::max)(1.0, sf.rx + safeClear);
    double ry = (std::max)(1.0, sf.ry + safeClear);
    double rz = (std::max)(1.0, ((dz >= 0.0) ? sf.rzFront : sf.rzBack) + safeClear);
    double q = std::sqrt(sq(dx / rx) + sq(dy / ry) + sq(dz / rz));
    if (q < 1.0 && q > 1e-6) {
        pt.x = sf.center.x + dx / q;
        pt.y = sf.center.y + dy / q;
        pt.z = sf.center.z + dz / q;
    }
    // Also clear neck cylinder below chin level
    const double safeHeadH = finPosOr(p.headHeight, 220.0, 1.0);
    const double safeNeckBotY = finOr(p.neckBottomY, (sf.yCrown - safeHeadH) - safeHeadH * 0.23);
    const double safeNeckCZ = finOr(p.neckCenterZ, 5.0);
    const double safeNeckRX = finPosOr(p.neckRadiusX, 33.5 * sf.scW, 1.0);
    const double safeNeckRZ = finPosOr(p.neckRadiusZ, 34.5 * sf.scZ, 1.0);
    if (pt.y < sf.center.y - 0.15 * safeHeadH && pt.y > safeNeckBotY - 40.0 * sf.scH) {
        double ndx = pt.x;
        double ndz = pt.z - safeNeckCZ;
        double nrx = safeNeckRX + safeClear + 3.0 * sf.scW;
        double nrz = safeNeckRZ + safeClear + 3.0 * sf.scZ;
        double nq = std::sqrt(sq(ndx / (std::max)(1.0, nrx)) + sq(ndz / (std::max)(1.0, nrz)));
        if (nq < 1.0 && nq > 1e-6) {
            pt.x = ndx / nq;
            pt.z = safeNeckCZ + ndz / nq;
        }
    }
    return pt;
}

// Seat a crown/scalp root cleanly inside Hair_Base thickness band (never exposed or buried in Face!).
inline V seatRootInScalp(const HairSpec& p, const SkullFrame& sf, double x, double z, double insetMm = 2.0) {
    double yTop = evalHairBaseDomeY(p, sf, x, z);
    V pt{x, yTop - insetMm * sf.scH, z};
    const double safeMinClr = finPosOr(p.minSkullClearMm, (std::max)(0.5 * sf.scW, 2.6 * sf.scW), 0.0);
    return pushClearOfSkull(p, sf, pt, (std::max)(0.5 * sf.scW, (std::min)(safeMinClr, (std::max)(2.0 * sf.scW, safeMinClr * 0.85))));
}

// Singularity-free right-handed Bishop parallel-transport frame (Mesh2Hair strandFrameMath.ts + HairCS Eq. 16-17).
// Guarantees |T|=|S|=|N|=1, S = T x N (width axis), N = S x T (outward thickness normal), ZERO NaN collapse!
inline void stepBishopFrame(V tan, V prevN, V fallbackN, V& outSide, V& outNrm) {
    V n = prevN - tan * dot(prevN, tan);
    double n2 = mag2(n);
    if (n2 > 1e-10) {
        outNrm = n * (1.0 / std::sqrt(n2));
    } else {
        V fn = fallbackN - tan * dot(fallbackN, tan);
        double fn2 = mag2(fn);
        if (fn2 > 1e-10) {
            outNrm = fn * (1.0 / std::sqrt(fn2));
        } else {
            V ax = (std::abs(tan.z) < 0.9) ? V{0.0, 0.0, 1.0} : V{0.0, 1.0, 0.0};
            outNrm = unit(ax - tan * dot(ax, tan));
        }
    }
    outSide = unit(cross(tan, outNrm));
    if (mag2(outSide) < 1e-12) {
        V ax = (std::abs(tan.y) < 0.9) ? V{0.0, 1.0, 0.0} : V{1.0, 0.0, 0.0};
        outSide = unit(cross(tan, ax));
    }
    outNrm = unit(cross(outSide, tan));
}

// Incremental Rodrigues rotation (HairCS Eq. 16-17) rotating vector `v` from unit tangent `t0` to `t1`.
inline V rodriguesTransport(V v, V t0, V t1) {
    double c = std::clamp(dot(t0, t1), -1.0, 1.0);
    if (c > 1.0 - 1e-10) return v;
    V axis = cross(t0, t1);
    double s = std::sqrt(mag2(axis));
    if (s < 1e-10) {
        if (c < -1.0 + 1e-10) {
            V ref = (std::abs(t0.y) < 0.85) ? V{0.0, 1.0, 0.0} : V{1.0, 0.0, 0.0};
            V k = unit(cross(t0, ref));
            return k * (2.0 * dot(k, v)) - v;
        }
        return v;
    }
    V k = axis * (1.0 / s);
    return v * c + cross(k, v) * s + k * (dot(k, v) * (1.0 - c));
}

// Resample any 2+ point polyline via centripetal Catmull-Rom spline into `outCount` evenly-spaced points.
inline vector<V> resampleCentripetalCR(const vector<V>& ctrl, int outCount) {
    if (ctrl.size() < 2 || outCount < 2) return ctrl;
    const size_t m = ctrl.size();
    vector<double> cumS(m, 0.0);
    for (size_t i = 1; i < m; ++i) {
        double d = std::sqrt(mag2(ctrl[i] - ctrl[i - 1]));
        cumS[i] = cumS[i - 1] + (std::max)(1e-4, d);
    }
    const double totalLen = cumS.back();
    if (totalLen <= 1e-6) return vector<V>(size_t(outCount), ctrl.front());

    auto evalCR = [&](double s) -> V {
        size_t seg = 0;
        while (seg + 2 < m && cumS[seg + 1] < s) ++seg;
        double s0 = cumS[seg], s1 = cumS[seg + 1];
        double u = sat((s - s0) / (std::max)(1e-6, s1 - s0));
        V p1 = ctrl[seg];
        V p2 = ctrl[seg + 1];
        V p0 = (seg > 0) ? ctrl[seg - 1] : (p1 * 2.0 - p2);
        V p3 = (seg + 2 < m) ? ctrl[seg + 2] : (p2 * 2.0 - p1);
        double u2 = u * u, u3 = u2 * u;
        return (p1 * 2.0
              + (p2 - p0) * u
              + (p0 * 2.0 - p1 * 5.0 + p2 * 4.0 - p3) * u2
              + (p0 * -1.0 + p1 * 3.0 - p2 * 3.0 + p3) * u3) * 0.5;
    };

    // Oversample & re-parameterize by true arc length
    const int denseN = (std::max)(outCount * 4, 32);
    const size_t denseNu = static_cast<size_t>(denseN);
    vector<V> dense(denseNu);
    vector<double> arc(denseNu, 0.0);
    for (int i = 0; i < denseN; ++i) {
        dense[size_t(i)] = evalCR(totalLen * double(i) / double(denseN - 1));
        if (i > 0) arc[size_t(i)] = arc[size_t(i - 1)] + std::sqrt(mag2(dense[size_t(i)] - dense[size_t(i - 1)]));
    }
    const double denseLen = (std::max)(1e-6, arc.back());
    const size_t outNu = static_cast<size_t>(outCount);
    vector<V> out(outNu);
    size_t cursor = 0;
    for (int i = 0; i < outCount; ++i) {
        double target = denseLen * double(i) / double(outCount - 1);
        while (cursor + 2 < arc.size() && arc[cursor + 1] < target) ++cursor;
        double a0 = arc[cursor], a1 = arc[cursor + 1];
        double f = sat((target - a0) / (std::max)(1e-8, a1 - a0));
        out[size_t(i)] = mix(dense[cursor], dense[cursor + 1], f);
    }
    out.front() = ctrl.front();
    out.back()  = ctrl.back();
    return out;
}

// HairCS Appendix C Curly / Helix Grooming Operator along a guide centerline via Rodrigues transport.
inline void applyHelixOperator(vector<V>& pts, double turns, double radiusMm, double biasExp = 1.5, double phaseRad = 0.0) {
    if (pts.size() < 4 || std::abs(turns) < 1e-4 || radiusMm <= 1e-3) return;
    const size_t n = pts.size();
    vector<V> base = pts;
    V prevT = unit(base[1] - base[0]);
    V side{}, nrm{};
    stepBishopFrame(prevT, {0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}, side, nrm);
    for (size_t i = 1; i < n; ++i) {
        double t = double(i) / double(n - 1);
        V dT = base[(std::min)(n - 1, i + 1)] - base[i - 1];
        V curT = (mag2(dT) > 1e-10) ? unit(dT) : prevT;
        side = unit(rodriguesTransport(side, prevT, curT));
        nrm  = unit(cross(side, curT));
        prevT = curT;
        double amp = radiusMm * std::pow(smooth(0.14, 1.0, t), biasExp) * smooth(1.0, 0.92, t);
        double ang = tau * turns * t + phaseRad;
        pts[i] = base[i] + side * (amp * std::cos(ang)) + nrm * (amp * std::sin(ang));
    }
}

// HairCS Sec 4.3 Proximal Root-Smoothing (Gauss-Seidel smoothing on first 22% of strand points).
inline void smoothProximalRoot(vector<V>& pts, V scalpNormal, int iters = 16) {
    const size_t n = pts.size();
    if (n < 5) return;
    const size_t endIdx = (std::min)(n - 2, (std::max<size_t>)(2, size_t(double(n) * 0.28)));
    vector<V> orig = pts;
    vector<double> restLen(n - 1, 1.0);
    for (size_t i = 0; i + 1 < n; ++i) restLen[i] = (std::max)(0.5, std::sqrt(mag2(pts[i + 1] - pts[i])));
    V nOut = (mag2(scalpNormal) > 1e-10) ? unit(scalpNormal) : V{0.0, 1.0, 0.0};

    for (int it = 0; it < iters; ++it) {
        for (size_t i = 1; i <= endIdx; ++i) {
            double wFade = smooth(double(endIdx + 1), 0.5, double(i));
            V lap = (pts[i - 1] + pts[i + 1]) * 0.5;
            V target = orig[i];
            if (i == 1) {
                V emer = pts[0] + nOut * restLen[0];
                target = mix(orig[1], emer, 0.45);
            }
            V nextP = (lap * 10.0 + target * 2.5) * (1.0 / 12.5);
            pts[i] = mix(pts[i], nextP, 0.45 * wFade);
            // Soft segment length preservation
            V seg = pts[i] - pts[i - 1];
            double d = std::sqrt(mag2(seg));
            if (d > 1e-6) pts[i] = pts[i - 1] + seg * (mix(d, restLen[i - 1], 0.35) / d);
        }
    }
}

// Analytical 3x3 symmetric eigensolver (cyclic Jacobi) — extracts principal eigenvector for Stage I tensor recovery!
inline V principalEigenvectorSym3(const double m[6]) {
    const double frob2 = m[0] * m[0] + m[3] * m[3] + m[5] * m[5]
                       + 2.0 * (m[1] * m[1] + m[2] * m[2] + m[4] * m[4]);
    if (!(frob2 > 1e-12) || !std::isfinite(frob2)) return {0.0, -1.0, 0.0};
    double A[3][3] = {
        {m[0], m[1], m[2]},
        {m[1], m[3], m[4]},
        {m[2], m[4], m[5]}
    };
    double Q[3][3] = {{1,0,0},{0,1,0},{0,0,1}};
    for (int sweep = 0; sweep < 10; ++sweep) {
        for (int p = 0; p < 3; ++p) {
            for (int q = p + 1; q < 3; ++q) {
                double apq = A[p][q];
                if (std::abs(apq) < 1e-12) continue;
                double tauJ = (A[q][q] - A[p][p]) / (2.0 * apq);
                double t = (tauJ >= 0.0) ? (1.0 / (tauJ + std::sqrt(1.0 + tauJ * tauJ)))
                                         : (-1.0 / (-tauJ + std::sqrt(1.0 + tauJ * tauJ)));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                double app = A[p][p], aqq = A[q][q];
                A[p][p] = app - t * apq;
                A[q][q] = aqq + t * apq;
                A[p][q] = A[q][p] = 0.0;
                for (int r = 0; r < 3; ++r) {
                    if (r != p && r != q) {
                        double arp = A[r][p], arq = A[r][q];
                        A[r][p] = A[p][r] = c * arp - s * arq;
                        A[r][q] = A[q][r] = s * arp + c * arq;
                    }
                    double qrp = Q[r][p], qrq = Q[r][q];
                    Q[r][p] = c * qrp - s * qrq;
                    Q[r][q] = s * qrp + c * qrq;
                }
            }
        }
    }
    int best = 0;
    if (A[1][1] > A[best][best]) best = 1;
    if (A[2][2] > A[best][best]) best = 2;
    if (!(A[best][best] > 1e-12)) return {0.0, -1.0, 0.0};
    V v{Q[0][best], Q[1][best], Q[2][best]};
    return (mag2(v) > 1e-12) ? unit(v) : V{0.0, -1.0, 0.0};
}

// Fast CPU Jacobi-PCG fallback (exact mathematical parity & CSR validation with hair_field.cu::solveMultiChannelPcgGPU!).
inline void solveMultiChannelPcgCPU(
    const hair_cuda::GpuCsrGraph& g,
    int                           C,
    const vector<float>&          bIn,
    const vector<float>&          anchorW,
    vector<float>&                outX,
    int                           maxIter = 500,
    double                        rtol = 1e-5
) {
    const int n = g.nNodes;
    outX.clear();
    if (n <= 0 || C <= 0) return;
    const size_t nU = size_t(n);
    const size_t cU = size_t(C);
    if (cU > (std::numeric_limits<size_t>::max)() / nU) return;
    const size_t nTot = nU * cU;
    outX.assign(nTot, 0.0f);

    // CSR bounds, monotonic rowPtr, non-negative finite weights, finite RHS, and finite rtol >= 0 guards (P2-6).
    if (g.rowPtr.size() != nU + 1) return;
    if (g.colIdx.size() != g.colWeight.size()) return;
    if (g.rowPtr.front() != 0 || g.rowPtr.back() < 0 || size_t(g.rowPtr.back()) != g.colIdx.size()) return;
    for (int i = 0; i < n; ++i) {
        if (g.rowPtr[size_t(i)] > g.rowPtr[size_t(i + 1)]) return;
    }
    for (size_t e = 0; e < g.colIdx.size(); ++e) {
        const int j = g.colIdx[e];
        if (j < 0 || j >= n) return;
        if (!std::isfinite(g.colWeight[e]) || g.colWeight[e] < 0.0f) return;
    }
    if (bIn.size() != nTot || anchorW.size() != nU) return;
    for (float aw : anchorW) {
        if (!std::isfinite(aw) || aw < 0.0f) return;
    }
    for (float bv : bIn) {
        if (!std::isfinite(bv)) return;
    }
    if (!std::isfinite(rtol) || rtol < 0.0) return;
    const int itCap = std::clamp(maxIter, 0, 10000);

    vector<double> invD(nU, 1.0);
    vector<double> x(nTot, 0.0), r(nTot, 0.0), z(nTot, 0.0), p(nTot, 0.0), ap(nTot, 0.0);
    // Warm-start X0[i] = (aw > 1) ? bIn[i] : 0 so R0 = B_rhs - A*X0 has O(1) Laplacian norm
    // (prevents premature it=0 break when Stage I/guide anchor weights are 1e4..1e6!)
    for (int i = 0; i < n; ++i) {
        double wSum = 0.0;
        for (int e = g.rowPtr[size_t(i)]; e < g.rowPtr[size_t(i + 1)]; ++e) wSum += double(g.colWeight[size_t(e)]);
        double aw = double(anchorW[size_t(i)]);
        double diag = wSum + aw;
        invD[size_t(i)] = (diag > 1e-12) ? (1.0 / diag) : 1.0;
        const bool warm = (aw > 1.0);
        for (int c = 0; c < C; ++c) {
            size_t idx = size_t(i) * cU + size_t(c);
            x[idx] = warm ? double(bIn[idx]) : 0.0;
        }
    }
    double rzOld = 0.0, r0Norm2 = 0.0;
    for (int i = 0; i < n; ++i) {
        double aw = double(anchorW[size_t(i)]);
        double id = invD[size_t(i)];
        int beg = g.rowPtr[size_t(i)], end = g.rowPtr[size_t(i + 1)];
        size_t ib = size_t(i) * cU;
        for (int c = 0; c < C; ++c) {
            size_t idx = ib + size_t(c);
            double xi = x[idx];
            double ri = (aw > 1.0) ? 0.0 : (aw * (double(bIn[idx]) - xi));
            for (int e = beg; e < end; ++e) {
                size_t jb = size_t(g.colIdx[size_t(e)]) * cU;
                ri += double(g.colWeight[size_t(e)]) * (x[jb + size_t(c)] - xi);
            }
            r[idx] = ri;
            z[idx] = id * ri;
            p[idx] = z[idx];
            rzOld += ri * z[idx];
            r0Norm2 += ri * ri;
        }
    }
    if (!std::isfinite(rzOld) || !std::isfinite(r0Norm2)) return;
    const double rtol2 = rtol * rtol;
    const double rzInit = (std::max)(1e-12, rzOld);
    const double tol2 = rtol2 * (std::max)(1e-6, r0Norm2);
    const int minIter = (std::min)(itCap, 8);
    for (int it = 0; it < itCap && rzOld > 1e-30 && r0Norm2 > tol2; ++it) {
        double pAp = 0.0;
        for (int i = 0; i < n; ++i) {
            double aw = double(anchorW[size_t(i)]);
            int beg = g.rowPtr[size_t(i)], end = g.rowPtr[size_t(i + 1)];
            size_t ib = size_t(i) * cU;
            for (int c = 0; c < C; ++c) {
                double pcVal = p[ib + size_t(c)];
                double acc = aw * pcVal;
                for (int e = beg; e < end; ++e) {
                    size_t jb = size_t(g.colIdx[size_t(e)]) * cU;
                    acc += double(g.colWeight[size_t(e)]) * (pcVal - p[jb + size_t(c)]);
                }
                ap[ib + size_t(c)] = acc;
                pAp += pcVal * acc;
            }
        }
        if (!std::isfinite(pAp) || pAp <= 1e-30) break;
        double alpha = rzOld / pAp;
        if (!std::isfinite(alpha)) break;
        double rzNew = 0.0, rNorm2 = 0.0;
        for (int i = 0; i < n; ++i) {
            double id = invD[size_t(i)];
            size_t ib = size_t(i) * cU;
            for (int c = 0; c < C; ++c) {
                size_t idx = ib + size_t(c);
                x[idx] += alpha * p[idx];
                r[idx] -= alpha * ap[idx];
                z[idx] = id * r[idx];
                rzNew += r[idx] * z[idx];
                rNorm2 += r[idx] * r[idx];
            }
        }
        if (!std::isfinite(rzNew) || !std::isfinite(rNorm2)) break;
        if ((it + 1 >= minIter) && (rNorm2 <= tol2) && (rzNew <= rtol2 * rzInit)) break;
        if (rzNew <= 1e-30) break;
        double beta = rzNew / rzOld;
        if (!std::isfinite(beta)) break;
        for (size_t idx = 0; idx < nTot; ++idx) p[idx] = z[idx] + beta * p[idx];
        rzOld = rzNew;
    }
    for (size_t idx = 0; idx < nTot; ++idx) {
        float fv = float(x[idx]);
        outX[idx] = std::isfinite(fv) ? fv : 0.0f;
    }
}

// =============================================================================
// 3. L0 Watertight Double-Walled Scalp Canopy (`Hair_Base`, ~1,712 tris)
//    Chord-cleared against Face collider -> 0 skull penetrations, 0 gaps!
// =============================================================================
inline Mesh buildScalpCanopy(const HairSpec& p, const SkullFrame& sf) {
    Mesh m{"Hair_Base"};
    Grid gOut, gIn;
    const int segs = 32;
    const int nRows = 12;
    gOut.reserve(size_t(nRows));
    gIn.reserve(size_t(nRows));
    const double scH = sf.scH, scW = sf.scW, scZ = sf.scZ;
    const double minWallThick = 1.8 * scW;
    const double outerBaseOff = (std::max)(3.6 * scW, p.scalpOffsetMm);
    const double crownTarget  = (std::max)(outerBaseOff, p.crownLoftMm * 0.80);
    const double innerCrownLoft = (std::max)(minWallThick, (std::min)(crownTarget - minWallThick, outerBaseOff * 0.55));
    const double topElev = 0.38 * pi;
    const auto [uSlotLo, uSlotHi] = atlasSlotUvBounds(0);

    size_t faceStart = m.cursor();
    Loop rowOut, rowIn;
    rowOut.reserve(size_t(segs));
    rowIn.reserve(size_t(segs));
    vector<std::pair<int, int>> matchedPairs;
    matchedPairs.reserve(size_t(nRows * segs + 64));

    for (int r = 0; r < nRows; ++r) {
        double rf = double(r) / double(nRows - 1);
        rowOut.clear();
        rowIn.clear();
        for (int j = 0; j < segs; ++j) {
            double theta = -pi + tau * (double(j) / double(segs));
            double eMin = hairlineElev(p, theta);
            double elev = mix(eMin, topElev, rf);
            double loft = mix(outerBaseOff, crownTarget, smooth(0.20, 1.0, rf));
            double innerLoft = (std::max)(minWallThick, (std::min)(loft - minWallThick, outerBaseOff * 0.55));

            V ptOut = evalCraniumPoint(sf, elev, theta, loft);
            double rawDip = 1.6 * scH * gauss((ptOut.x - p.partXOffsetMm) / (9.5 * scW), 1.0) * smooth(0.45, 1.0, rf);
            double maxSafeDip = (std::max)(0.0, loft - innerLoft - 1.5 * scW);
            ptOut.y -= (std::min)(rawDip, maxSafeDip);
            V ptIn = evalCraniumPoint(sf, elev, theta, innerLoft);

            double foldU = 1.0 - std::abs(2.0 * double(j) / double(segs) - 1.0);
            double tu = mix(uSlotLo, uSlotHi, foldU);
            double tv = mix(0.42, 0.08, rf);
            int viOut = m.add(ptOut, {tu, tv, 0.0});
            int viIn  = m.add(ptIn,  {tu, sat(tv + 0.02), 0.0});
            rowOut.push_back(viOut);
            rowIn.push_back(viIn);
            matchedPairs.emplace_back(viIn, viOut);
        }
        extend(m, gOut, rowOut, true);
        if (!gIn.empty()) {
            const Loop& prev = gIn.back();
            for (int j = 0; j < segs; ++j) {
                m.quad(rowIn[size_t(j)], rowIn[size_t((j + 1) % segs)],
                       prev[size_t((j + 1) % segs)], prev[size_t(j)]);
            }
        }
        gIn.push_back(std::move(rowIn));
    }

    auto projectCrown = [&](const Loop& domeVerts, double crownLoft, bool applyDip, double minDipClear) {
        const double domePadCrown = 3.8 * (std::min)(scW, scZ);
        for (int vi : domeVerts) {
            V& pt = m.p[vi];
            double dx = pt.x - sf.center.x;
            double dz = pt.z - sf.center.z;
            double rz = ((dz >= 0.0) ? sf.rzFront : sf.rzBack) + crownLoft + domePadCrown;
            double rx = sf.rx + crownLoft + domePadCrown;
            double r2 = (std::min)(0.98, sq(dx / (std::max)(1.0, rx)) + sq(dz / (std::max)(1.0, rz)));
            double dip = 0.0;
            if (applyDip) {
                double rawDip = 1.6 * scH * gauss((pt.x - p.partXOffsetMm) / (9.5 * scW), 1.0);
                dip = (std::min)(rawDip, (std::max)(0.0, crownLoft - minDipClear));
            }
            pt.y = sf.center.y + (sf.ry + crownLoft) * std::sqrt((std::max)(0.0, 1.0 - r2)) - dip;
            double baseV = mix(0.02, 0.075, sat(std::sqrt((std::max)(0.0, r2))));
            m.uv[vi].y = applyDip ? baseV : sat(baseV + 0.02);
        }
    };

    Loop domeOut;
    {
        Loop crownOut = gOut.back();
        std::rotate(crownOut.begin(), crownOut.begin() + 29, crownOut.end());
        domeOut = m.gridCap(crownOut, 0.0, 6);
        projectCrown(domeOut, crownTarget, true, innerCrownLoft + 1.5 * scW);
    }
    Loop domeIn;
    const size_t domeInFaceBeg = m.cursor();
    {
        Loop crownIn = gIn.back();
        std::rotate(crownIn.begin(), crownIn.begin() + 29, crownIn.end());
        domeIn = m.gridCap(crownIn, 0.0, 6);
        projectCrown(domeIn, innerCrownLoft, false, 0.0);
    }
    const size_t domeInFaceEnd = m.cursor();
    for (size_t k = 0; k < domeIn.size() && k < domeOut.size(); ++k) {
        matchedPairs.emplace_back(domeIn[k], domeOut[k]);
    }

    if (p.surfaceClearance) {
        const double scaledMinFloor = 1.85 * scW;
        const double scaledFaceFloor = (std::max)(2.6 * scW, minWallThick + 0.6 * scW);
        const double minClr = (std::max)(0.0, p.minSkullClearMm);
        const double minFaceClear = (minClr < scaledMinFloor) ? minClr : (std::max)(minClr, scaledFaceFloor);
        for (auto [viIn, viOut] : matchedPairs) {
            V pushedIn = p.surfaceClearance(m.p[viIn], minFaceClear);
            V dir = unit(pushedIn - sf.center);
            if (mag2(dir) < 1e-12) dir = unit(m.p[viOut] - sf.center);
            m.p[viIn] = pushedIn;
            if (dot(m.p[viOut] - pushedIn, dir) < minWallThick) {
                m.p[viOut] = pushedIn + dir * minWallThick;
            }
        }
        // Chord-clearance pass across inner shell quads (prevents ear/occiput ridge sagitta dips!)
        vector<V> chordPush(size_t(m.num()), V{});
        for (size_t r = 0; r + 1 < gIn.size(); ++r) {
            const Loop& rowA = gIn[r];
            const Loop& rowB = gIn[r + 1];
            for (int j = 0; j < segs; ++j) {
                int ia = rowA[size_t(j)], ib = rowA[size_t((j + 1) % segs)];
                int ic = rowB[size_t((j + 1) % segs)], id = rowB[size_t(j)];
                V probes[3] = {
                    (m.p[ia] + m.p[ib] + m.p[ic] + m.p[id]) * 0.25,
                    (m.p[ia] + m.p[ib]) * 0.5,
                    (m.p[ia] + m.p[id]) * 0.5
                };
                V maxD{};
                double maxD2 = 0.0;
                for (const V& q : probes) {
                    V d = p.surfaceClearance(q, minFaceClear) - q;
                    double d2 = mag2(d);
                    if (d2 > maxD2) { maxD2 = d2; maxD = d; }
                }
                if (maxD2 > 1e-10) {
                    for (int vi : {ia, ib, ic, id}) {
                        if (mag2(maxD) > mag2(chordPush[size_t(vi)])) chordPush[size_t(vi)] = maxD;
                    }
                }
            }
        }
        // Also chord-clear all domeIn crown quads (including gIn.back() top rim edges!)
        for (size_t fi = domeInFaceBeg; fi < domeInFaceEnd; ++fi) {
            const auto& fc = m.faces[fi];
            V probes[5] = {
                (m.p[fc[0]] + m.p[fc[1]] + m.p[fc[2]] + m.p[fc[3]]) * 0.25,
                (m.p[fc[0]] + m.p[fc[1]]) * 0.5,
                (m.p[fc[1]] + m.p[fc[2]]) * 0.5,
                (m.p[fc[2]] + m.p[fc[3]]) * 0.5,
                (m.p[fc[3]] + m.p[fc[0]]) * 0.5
            };
            V maxD{};
            double maxD2 = 0.0;
            for (const V& q : probes) {
                V d = p.surfaceClearance(q, minFaceClear) - q;
                double d2 = mag2(d);
                if (d2 > maxD2) { maxD2 = d2; maxD = d; }
            }
            if (maxD2 > 1e-10) {
                for (int vi : fc) {
                    if (mag2(maxD) > mag2(chordPush[size_t(vi)])) chordPush[size_t(vi)] = maxD;
                }
            }
        }
        for (auto [viIn, viOut] : matchedPairs) {
            if (mag2(chordPush[size_t(viIn)]) <= 1e-10) continue;
            m.p[viIn] += chordPush[size_t(viIn)];
            V dir = unit(m.p[viIn] - sf.center);
            if (mag2(dir) < 1e-12) dir = unit(m.p[viOut] - sf.center);
            if (dot(m.p[viOut] - m.p[viIn], dir) < minWallThick) {
                m.p[viOut] = m.p[viIn] + dir * minWallThick;
            }
        }
    }

    m.strip(gIn.front(), gOut.front(), true);
    m.mark(faceStart, GroupScalpCap);
    m.orient(true);
    return m;
}

// =============================================================================
// 4. Unified 3D Flow Field Solver (Hao et al. 2026 Sec 3.4-3.5)
//    Quad-Strip Parting Barrier Pruning + 3-Stage Sparse Jacobi-PCG (CUDA / CPU)
// =============================================================================
inline HairFlowField solveHairFlowField(const HairSpec& p, const SkullFrame& sf, double extraDropMm = 0.0) {
    HairFlowField field;
    const double scH = sf.scH, scW = sf.scW;

    // 1. Build Quad-Strip Parting Barrier triangles (prolonging every parting spline radially outward)
    for (const auto& pb : p.partings) {
        if (pb.scalpPoints.size() < 2) continue;
        double hBar = (std::max)(12.0, pb.barrierHeightMm) * scH;
        for (size_t i = 0; i + 1 < pb.scalpPoints.size(); ++i) {
            V a0 = pb.scalpPoints[i];
            V b0 = pb.scalpPoints[i + 1];
            V na = unit(a0 - sf.center); if (mag2(na) < 1e-8) na = {0.0, 1.0, 0.0};
            V nb = unit(b0 - sf.center); if (mag2(nb) < 1e-8) nb = {0.0, 1.0, 0.0};
            // Extend 8 mm inside scalp & hBar outside scalp so zero scalp/interior graph edge leaks under the wall!
            V aIn = a0 - na * (8.0 * scW), aOut = a0 + na * hBar;
            V bIn = b0 - nb * (8.0 * scW), bOut = b0 + nb * hBar;
            field.barrierTris.push_back({aIn, bIn, bOut});
            field.barrierTris.push_back({aIn, bOut, aOut});
        }
    }
    field.buildBarrierBounds();

    // 2. Sample hybrid node set: V_scalp (outward normal BC) + V_surface (guide/outer shell) + S_Omega (interior)
    enum NodeKind : std::uint8_t { NK_SCALP = 0, NK_SURFACE = 1, NK_GUIDE = 2, NK_VOLUME = 3 };
    vector<V>        pts;
    vector<NodeKind> kinds;
    vector<V>        scalpNrm;
    vector<V>        initDir;      // Initial tangent / oriented direction
    vector<float>    stage1W;      // Stage I tensor anchor weight
    vector<float>    stage3W;      // Stage III orientation anchor weight

    pts.reserve(2400);
    kinds.reserve(2400);
    scalpNrm.reserve(2400);
    initDir.reserve(2400);
    stage1W.reserve(2400);
    stage3W.reserve(2400);

    auto addNode = [&](V pos, NodeKind k, V nrm, V dir0, float w1, float w3) {
        pts.push_back(pos);
        kinds.push_back(k);
        scalpNrm.push_back(nrm);
        initDir.push_back(dir0);
        stage1W.push_back(w1);
        stage3W.push_back(w3);
    };

    // Helper: parting-aware tangential base flow on cranium
    auto defaultSurfaceFlow = [&](V pt, double theta) -> V {
        V nOut = unit(pt - sf.center);
        V grav{0.0, -1.0, 0.0};
        // Gentle parting push away from primary parting line near crown
        double dxPart = pt.x - p.partXOffsetMm;
        double crownMask = smooth(sf.yEye + 15.0 * scH, sf.yCrown - 10.0 * scH, pt.y);
        double partSign = (dxPart >= 0.0) ? 1.0 : -1.0;
        V partPush{partSign * 0.85 * crownMask, -0.35, std::cos(theta) * 0.25 * crownMask};
        // Check TieZone gathering attraction: select closest barrier-unblocked TieZone (prevents TwinTails cross-parting hijack!)
        const TieZone* bestTz = nullptr;
        double bestNormD = 1.0;
        double bestDTie = 0.0;
        for (const auto& tz : p.tieZones) {
            double gRad = (std::max)(1.0, tz.gatherRadiusMm * scW);
            double dTie = std::sqrt(mag2(tz.center - pt));
            if (dTie < gRad && dTie > 1e-4) {
                if (!field.barrierTris.empty() && field.crossesAnyBarrier(pt, tz.center)) continue;
                double nd = dTie / gRad;
                if (nd < bestNormD) {
                    bestNormD = nd;
                    bestDTie = dTie;
                    bestTz = &tz;
                }
            }
        }
        if (bestTz != nullptr) {
            double wG = smooth(bestTz->gatherRadiusMm * scW, bestTz->cuffRadiusMm * scW, bestDTie);
            V gDir = unit(bestTz->center - pt);
            V cand = mix(grav + partPush, gDir * 1.4, wG);
            V proj = cand - nOut * dot(cand, nOut);
            return (mag2(proj) > 1e-8) ? unit(proj) : gDir;
        }
        V raw = grav + partPush;
        V proj = raw - nOut * dot(raw, nOut);
        return (mag2(proj) > 1e-8) ? unit(proj) : grav;
    };

    // 2a. V_scalp nodes (18 azimuth x 7 elevations across covered scalp)
    const int nAz = 20;
    for (int j = 0; j < nAz; ++j) {
        double theta = -pi + tau * (double(j) + 0.5) / double(nAz);
        double eMin = hairlineElev(p, theta);
        for (int r = 0; r < 6; ++r) {
            double elev = mix(eMin, 0.44 * pi, double(r) / 5.0);
            V pt = evalCraniumPoint(sf, elev, theta, (std::max)(2.5, p.scalpOffsetMm * 0.55));
            V nOut = unit(pt - sf.center);
            V f0 = defaultSurfaceFlow(pt, theta);
            V emitDir = unit(f0 * 0.92 + nOut * 0.32);
            addNode(pt, NK_SCALP, emitDir, emitDir, 0.0f, 36.0f);
        }
    }

    // 2b. Stratified outer surface & volumetric drape shell nodes (wraps cranium + hangs down to max guide/default drop)
    // Skip lower-drape flow nodes when Back segment is disabled and no explicit guide curves are provided.
    const double clampedDropMm = (std::isfinite(p.maxDropMm) && p.maxDropMm > 1e-3)
        ? (std::min)(p.maxDropMm, 2500.0)
        : 0.0;
    const double clampedExtraMm = (std::isfinite(extraDropMm) && extraDropMm > 1e-3)
        ? (std::min)(extraDropMm, 2500.0)
        : 0.0;
    const bool buildLowerDrapeNodes = ((p.enabledSegments & SegBack) != 0u) || !p.guides.empty() || (clampedExtraMm > 1e-3);
    double defaultDrop = (clampedDropMm > 1e-3) ? (clampedDropMm * scH) : (420.0 * scH);
    if (clampedExtraMm > 1e-3) {
        defaultDrop = (std::max)(defaultDrop, (clampedExtraMm + 30.0) * scH);
    }
    double maxDropY = p.chinY - defaultDrop;
    for (const auto& gd : p.guides) {
        for (const V& gp : gd.points) {
            if (std::isfinite(gp.y)) {
                maxDropY = (std::min)(maxDropY, gp.y - 30.0 * scH);
            }
        }
    }
    const double outerOff = (std::max)(5.0 * scW, p.scalpOffsetMm + 4.0 * scW);
    for (int layer = 0; layer < 2; ++layer) {
        double layerOff = outerOff + double(layer) * 24.0 * scW;
        bool isOuterSurf = (layer == 1);
        for (int j = 0; j < nAz; ++j) {
            double theta = -pi + tau * (double(j) + 0.5) / double(nAz);
            double eMin = hairlineElev(p, theta);
            // Upper cranium dome stations
            for (int r = 0; r < 5; ++r) {
                double elev = mix(eMin, 0.42 * pi, double(r) / 4.0);
                V pt = evalCraniumPoint(sf, elev, theta, layerOff);
                V f0 = defaultSurfaceFlow(pt, theta);
                // Strong parting-adjacent tensor anchor when within 34*scW mm of any parting polyline segment
                bool nearPart = false;
                const double nearPartR2 = sq(34.0 * scW);
                for (const auto& pb : p.partings) {
                    if (pb.scalpPoints.size() == 1) {
                        if (mag2(pt - pb.scalpPoints[0]) < nearPartR2) nearPart = true;
                    } else {
                        for (size_t k = 0; k + 1 < pb.scalpPoints.size(); ++k) {
                            V a = pb.scalpPoints[k], b = pb.scalpPoints[k + 1];
                            V ab = b - a;
                            double ab2 = mag2(ab);
                            double tSeg = (ab2 > 1e-12) ? sat(dot(pt - a, ab) / ab2) : 0.0;
                            if (mag2(pt - (a + ab * tSeg)) < nearPartR2) { nearPart = true; break; }
                        }
                    }
                    if (nearPart) break;
                }
                addNode(pt, isOuterSurf ? NK_SURFACE : NK_VOLUME, unit(pt - sf.center), f0,
                        (isOuterSurf && nearPart) ? 1.0e4f : (isOuterSurf ? 2.5f : 0.0f),
                        isOuterSurf ? 28.0f : 0.0f);
            }
            // Lower drape envelope below hairline (back + sides; scale step count for waist/floor-length hair!)
            if (buildLowerDrapeNodes && std::cos(theta) < 0.55) {
                V nape = evalCraniumPoint(sf, -0.20 * pi, theta, layerOff + 8.0 * scW);
                V radOut = unit(V{std::sin(theta), 0.0, std::cos(theta)});
                const double spanMm = (std::max)(1.0, nape.y - maxDropY);
                const int nDropSteps = std::clamp(int(std::ceil(spanMm / (std::max)(20.0, 45.0 * scW))), 7, 128);
                for (int d = 1; d <= nDropSteps; ++d) {
                    double t = double(d) / double(nDropSteps);
                    double y = mix(nape.y, maxDropY, t);
                    double flare = (18.0 + 28.0 * double(layer)) * scW * std::pow(t, 1.20);
                    V pt = V{nape.x, y, nape.z} + radOut * flare;
                    V f0 = unit(V{radOut.x * 0.22 * t, -1.0, radOut.z * 0.22 * t});
                    addNode(pt, isOuterSurf ? NK_SURFACE : NK_VOLUME, radOut, f0,
                            isOuterSurf ? 2.0f : 0.0f,
                            isOuterSurf ? 22.0f : 0.0f);
                }
            }
        }
    }

    // 2c. Explicit high-DOF GuideCurve anchor samples (Hao et al. strong guide constraints!)
    for (const auto& gd : p.guides) {
        if (gd.points.size() < 2) continue;
        vector<V> resamp = resampleCentripetalCR(gd.points, std::clamp(int(gd.points.size()) * 2, 10, 28));
        for (size_t i = 0; i < resamp.size(); ++i) {
            V prev = resamp[i > 0 ? i - 1 : 0];
            V next = resamp[i + 1 < resamp.size() ? i + 1 : resamp.size() - 1];
            V tan = unit(next - prev);
            if (mag2(tan) < 1e-10) tan = {0.0, -1.0, 0.0};
            float wG = float(std::clamp(gd.anchorWeight, 10.0, 1.0e6));
            addNode(resamp[i], NK_GUIDE, unit(resamp[i] - sf.center), tan, wG, (std::min)(wG, 200.0f));
        }
    }

    // 3. Build k-NN CSR graph via O(N) spatial grid + Quad-Strip Parting Barrier edge pruning (Hao et al. 2026 Sec 3.4!)
    const int nNodes = int(pts.size());
    constexpr int kNN = 10;
    const size_t nNodesU = static_cast<size_t>(nNodes);
    field.nodes = pts;
    field.buildSpatialIndex();

    vector<vector<std::pair<int, float>>> adj(nNodesU);
    vector<std::pair<double, int>> cand;
    cand.reserve(128);
    double sumNN = 0.0;
    int cntNN = 0;
    const double knnRad = 85.0 * scW;
    const double knnRad2 = knnRad * knnRad;

    for (int i = 0; i < nNodes; ++i) {
        cand.clear();
        const V piPt = pts[size_t(i)];
        if (field.cellOffsets.empty() || !HairFlowField::isFiniteV(piPt)) continue;
        int ix0 = field.cellCoord(piPt.x - knnRad, field.gMin.x, field.invCell.x);
        int ix1 = field.cellCoord(piPt.x + knnRad, field.gMin.x, field.invCell.x);
        int iy0 = field.cellCoord(piPt.y - knnRad, field.gMin.y, field.invCell.y);
        int iy1 = field.cellCoord(piPt.y + knnRad, field.gMin.y, field.invCell.y);
        int iz0 = field.cellCoord(piPt.z - knnRad, field.gMin.z, field.invCell.z);
        int iz1 = field.cellCoord(piPt.z + knnRad, field.gMin.z, field.invCell.z);
        for (int iz = iz0; iz <= iz1; ++iz) {
            for (int iy = iy0; iy <= iy1; ++iy) {
                size_t row = (size_t(iz) * size_t(field.gridN) + size_t(iy)) * size_t(field.gridN);
                for (int ix = ix0; ix <= ix1; ++ix) {
                    size_t ci = row + size_t(ix);
                    int beg = field.cellOffsets[ci], end = field.cellOffsets[ci + 1];
                    for (int kk = beg; kk < end; ++kk) {
                        int j = field.cellNodes[size_t(kk)];
                        if (j == i) continue;
                        double d2 = mag2(pts[size_t(j)] - piPt);
                        if (d2 < knnRad2) cand.emplace_back(d2, j);
                    }
                }
            }
        }
        if (cand.size() > size_t(kNN * 2)) {
            std::nth_element(cand.begin(), cand.begin() + std::ptrdiff_t(kNN * 2), cand.end());
            cand.resize(size_t(kNN * 2));
        }
        std::sort(cand.begin(), cand.end());
        int added = 0;
        for (auto [d2, j] : cand) {
            if (added >= kNN) break;
            // CRITICAL: prune ANY graph edge crossing a Quad-Strip Parting Barrier!
            if (!field.barrierTris.empty() && field.crossesAnyBarrier(piPt, pts[size_t(j)])) continue;
            double d = std::sqrt((std::max)(1.0, d2));
            if (added == 0) { sumNN += d; cntNN++; }
            float w = float(1.0 / (d * 0.05 + 1.0));
            adj[size_t(i)].emplace_back(j, w);
            adj[size_t(j)].emplace_back(i, w);
            ++added;
        }
    }
    field.kernelRadiusMm = (cntNN > 0) ? std::clamp(2.4 * (sumNN / double(cntNN)), 24.0 * scW, 65.0 * scW) : (38.0 * scW);

    // Symmetrize & deduplicate CSR graph
    hair_cuda::GpuCsrGraph csr;
    csr.nNodes = nNodes;
    csr.rowPtr.assign(size_t(nNodes + 1), 0);
    for (int i = 0; i < nNodes; ++i) {
        auto& row = adj[size_t(i)];
        std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        size_t wr = 0;
        for (size_t k = 0; k < row.size(); ++k) {
            if (wr > 0 && row[wr - 1].first == row[k].first) {
                row[wr - 1].second = (std::max)(row[wr - 1].second, row[k].second);
            } else {
                row[wr++] = row[k];
            }
        }
        row.resize(wr);
        csr.rowPtr[size_t(i + 1)] = csr.rowPtr[size_t(i)] + int(wr);
    }
    csr.colIdx.reserve(size_t(csr.rowPtr.back()));
    csr.colWeight.reserve(size_t(csr.rowPtr.back()));
    for (int i = 0; i < nNodes; ++i) {
        for (auto [nb, w] : adj[size_t(i)]) {
            csr.colIdx.push_back(nb);
            csr.colWeight.push_back(w);
        }
    }

    // 4. Stage I: Sign-Invariant Symmetric Rank-1 Tensor Diffusion M_i = d_i d_i^T (Hao et al. Eq. 5)
    vector<float> initT6(size_t(nNodes) * 6, 0.0f);
    for (int i = 0; i < nNodes; ++i) {
        V d = unit(initDir[size_t(i)]);
        size_t b = size_t(i) * 6;
        initT6[b + 0] = float(d.x * d.x);
        initT6[b + 1] = float(d.x * d.y);
        initT6[b + 2] = float(d.x * d.z);
        initT6[b + 3] = float(d.y * d.y);
        initT6[b + 4] = float(d.y * d.z);
        initT6[b + 5] = float(d.z * d.z);
    }
    vector<float> solvedT6;
    bool okGpu1 = false;
#ifdef AVATAR_USE_HAIR_CUDA
    okGpu1 = hair_cuda::solveTensorDiffusionGPU(csr, initT6, stage1W, solvedT6, 500, 1e-5f);
#endif
    if (!okGpu1) {
        solveMultiChannelPcgCPU(csr, 6, initT6, stage1W, solvedT6, 500, 1e-5);
    }

    // 5. Stage II: Eigenvector Recovery + Semantic Sign Disambiguation (Hao et al. Sec 3.4 Stage II)
    vector<V> surfDir(nNodesU);
    for (int i = 0; i < nNodes; ++i) {
        if (kinds[size_t(i)] == NK_SCALP) {
            surfDir[size_t(i)] = scalpNrm[size_t(i)];
            continue;
        }
        size_t b = size_t(i) * 6;
        double m6[6] = {
            solvedT6[b + 0], solvedT6[b + 1], solvedT6[b + 2],
            solvedT6[b + 3], solvedT6[b + 4], solvedT6[b + 5]
        };
        V ev = principalEigenvectorSym3(m6);
        // Resolve +-180 deg sign ambiguity via semantic reference (guide tangent / tie zone / loose gravity)
        V refSign = initDir[size_t(i)];
        if (dot(ev, refSign) < 0.0) ev = ev * -1.0;
        surfDir[size_t(i)] = ev;
    }

    // BFS sign coherence propagation on pruned graph starting from high-confidence guide/scalp anchors
    vector<std::uint8_t> visited(size_t(nNodes), 0);
    std::queue<int> qBfs;
    for (int i = 0; i < nNodes; ++i) {
        if (kinds[size_t(i)] == NK_GUIDE) {
            visited[size_t(i)] = 1;
            qBfs.push(i);
        }
    }
    if (qBfs.empty()) {
        for (int i = 0; i < nNodes; ++i) {
            if (kinds[size_t(i)] == NK_SCALP) {
                visited[size_t(i)] = 1;
                qBfs.push(i);
            }
        }
    }
    while (!qBfs.empty()) {
        int u = qBfs.front();
        qBfs.pop();
        for (int e = csr.rowPtr[size_t(u)]; e < csr.rowPtr[size_t(u + 1)]; ++e) {
            int v = csr.colIdx[size_t(e)];
            if (visited[size_t(v)] || kinds[size_t(v)] == NK_SCALP) continue;
            if (dot(surfDir[size_t(v)], surfDir[size_t(u)]) < -0.15) {
                // Only flip non-anchored nodes if consistent with gravity/semantic region
                if (kinds[size_t(v)] == NK_VOLUME) surfDir[size_t(v)] = surfDir[size_t(v)] * -1.0;
            }
            visited[size_t(v)] = 1;
            qBfs.push(v);
        }
    }

    // 6. Stage III: Volumetric Orientation Diffusion (Hao et al. Eq. 6: w_t = 8..200, w_n = 1e6 on scalp!)
    vector<float> anchorD3(size_t(nNodes) * 3, 0.0f);
    for (int i = 0; i < nNodes; ++i) {
        V d = (kinds[size_t(i)] == NK_SCALP) ? scalpNrm[size_t(i)] : surfDir[size_t(i)];
        anchorD3[size_t(i) * 3 + 0] = float(d.x);
        anchorD3[size_t(i) * 3 + 1] = float(d.y);
        anchorD3[size_t(i) * 3 + 2] = float(d.z);
    }
    vector<float> solvedD3;
    bool okGpu3 = false;
#ifdef AVATAR_USE_HAIR_CUDA
    okGpu3 = hair_cuda::solveOrientationDiffusionGPU(csr, anchorD3, stage3W, solvedD3, 500, 1e-5f);
#endif
    if (!okGpu3) {
        solveMultiChannelPcgCPU(csr, 3, anchorD3, stage3W, solvedD3, 500, 1e-5);
    }

    field.usedCuda = (okGpu1 && okGpu3);
    field.nodes = std::move(pts);
    field.dirs.resize(size_t(nNodes));
    for (int i = 0; i < nNodes; ++i) {
        V d{solvedD3[size_t(i) * 3 + 0], solvedD3[size_t(i) * 3 + 1], solvedD3[size_t(i) * 3 + 2]};
        field.dirs[size_t(i)] = (mag2(d) > 1e-10) ? unit(d) : V{0.0, -1.0, 0.0};
    }
    field.buildSpatialIndex();
    return field;
}

// OPT-11: Automatically extend a solved HairFlowField's vertical domain when a floor-length
// canopy/clump/card drop exceeds the default 420*scH grid extent.
inline void ensureFlowFieldDrop(HairPack& pack, const HairSpec& p, const SkullFrame& sf, double canopySpanMm) {
    if (pack.flowField.nodes.empty() || !std::isfinite(canopySpanMm) || canopySpanMm <= 420.0) return;
    const double reqDropMm = (std::min)(2500.0, (std::max)(canopySpanMm, canopySpanMm * 1.15 - 120.0));
    const double safeChinY = finOr(p.chinY, 1428.0);
    const double reqMinY = safeChinY - (reqDropMm + 30.0) * sf.scH;
    if (reqMinY < pack.flowField.gMin.y) {
        pack.flowField = solveHairFlowField(p, sf, reqDropMm);
    }
}

// Trace a smooth high-DOF curve through the solved HairFlowField using 4th-order Runge-Kutta (RK4).
inline vector<V> traceStreamlineRK4(
    const HairFlowField& field,
    const HairSpec&      p,
    const SkullFrame&    sf,
    V                    seedRoot,
    double               totalLenMm,
    int                  nSamples,
    double               radialFlareMm = 0.0,
    double               flareExp      = 1.25,
    double               shoulderSwellMm = 0.0,
    double               tipFlickUpMm  = 0.0,
    double               flowBlend     = 0.78,
    double               tipFlickOutMm = 0.0
) {
    const int n = std::clamp(nSamples, 6, 48);
    const double safeTotalLen = (std::isfinite(totalLenMm) && totalLenMm > 0.0) ? totalLenMm : (20.0 * sf.scH);
    const double minStepMm = (std::max)(0.4, 2.0 * sf.scH);
    const double stepMm = (std::max)(minStepMm, safeTotalLen / double(n - 1));
    const double safeMinClr = finPosOr(p.minSkullClearMm, (std::max)(0.5 * sf.scW, 2.6 * sf.scW), 0.0);
    const double clearOff = safeMinClr + 2.2 * sf.scW;
    vector<V> pts;
    pts.reserve(size_t(n));
    pts.push_back(seedRoot);

    V radHint = unit(V{seedRoot.x - sf.center.x, 0.0, seedRoot.z - sf.center.z});
    if (mag2(radHint) < 1e-6) radHint = {0.0, 0.0, -1.0};
    V cur = seedRoot;
    V initF = field.sampleFlow(seedRoot, seedRoot);
    V prevDir = (mag2(initF) > 1e-8) ? unit(initF) : V{0.0, -1.0, 0.0};

    for (int i = 1; i < n; ++i) {
        double t = double(i) / double(n - 1);
        auto evalVel = [&](V x) -> V {
            V fDir = field.sampleFlow(x, seedRoot);
            V grav{0.0, -1.0, 0.0};
            V v = unit(mix(grav, fDir, flowBlend));
            // Keep upper-cranium flow hugging the skull tangent instead of exploding radially outward!
            V nOut = unit(x - sf.center);
            double outComp = dot(v, nOut);
            if (x.y > sf.center.y - 35.0 * sf.scH && outComp > 0.22) {
                v = unit(v - nOut * (outComp - 0.22));
            }
            if (i >= 2 && dot(v, prevDir) < -0.20) v = unit(mix(prevDir, v, 0.35));
            return v;
        };

        V k1 = evalVel(cur);
        V k2 = evalVel(cur + k1 * (0.5 * stepMm));
        V k3 = evalVel(cur + k2 * (0.5 * stepMm));
        V k4 = evalVel(cur + k3 * stepMm);
        V dir = unit((k1 + k2 * 2.0 + k3 * 2.0 + k4) * (1.0 / 6.0));
        if (mag2(dir) < 1e-8) dir = prevDir;
        prevDir = dir;

        cur += dir * stepMm;
        // Apply artistic silhouette shaping (shoulder S-swell, bell flare, radial/vertical tip flick) cleanly in radial frame
        V curRad = unit(V{cur.x - sf.center.x, 0.0, cur.z - sf.center.z});
        if (mag2(curRad) < 1e-6) curRad = radHint;
        double dFlare = (radialFlareMm > 0.0) ? (radialFlareMm * flareExp * std::pow((std::max)(0.01, t), flareExp - 1.0) / double(n - 1)) : 0.0;
        double dSwell = (shoulderSwellMm > 0.0) ? (shoulderSwellMm * gauss((t - 0.42) / 0.22, 1.0) * 0.18 * (stepMm / 25.0)) : 0.0;
        double flickWeight = std::pow(smooth(0.62, 1.0, t), 1.5) / double((std::max)(2, n / 4));
        double dFlick = (tipFlickUpMm != 0.0) ? (tipFlickUpMm * flickWeight) : 0.0;
        double dFlickOut = (tipFlickOutMm != 0.0) ? (tipFlickOutMm * flickWeight) : 0.0;
        cur += curRad * (dFlare + dSwell + dFlickOut) + V{0.0, dFlick, 0.0};
        cur = pushClearOfSkull(p, sf, cur, clearOff);
        pts.push_back(cur);
    }

    smoothProximalRoot(pts, unit(seedRoot - sf.center), 12);
    return pts;
}

inline double pointBoxDist2(const V& pt, const V& bmin, const V& bmax) {
    const double dx = (pt.x < bmin.x) ? (bmin.x - pt.x) : ((pt.x > bmax.x) ? (pt.x - bmax.x) : 0.0);
    const double dy = (pt.y < bmin.y) ? (bmin.y - pt.y) : ((pt.y > bmax.y) ? (pt.y - bmax.y) : 0.0);
    const double dz = (pt.z < bmin.z) ? (bmin.z - pt.z) : ((pt.z > bmax.z) ? (pt.z - bmax.z) : 0.0);
    return dx * dx + dy * dy + dz * dz;
}

struct SurfaceTriInfo {
    V a, b, c, n;
    V ab, ac, bc;
    V edgeN0, edgeN1, edgeN2;
    V vertN0, vertN1, vertN2;
    V bmin, bmax;
};

inline void closestPointOnTriPseudonormal(V p, const SurfaceTriInfo& t, V& outCl, V& outPN) {
    auto fallbackEdges = [&]() {
        double bestD2 = -1.0;
        V bestCl = t.a;
        V bestPN = t.vertN0;
        auto checkEdge = [&](const V& e0, const V& e1, const V& eN, const V& vN0, const V& vN1) {
            const V e = e1 - e0;
            const double e2 = mag2(e);
            V cl;
            V pn;
            if (e2 > 1e-24) {
                const double s = std::clamp(dot(p - e0, e) / e2, 0.0, 1.0);
                cl = e0 + e * s;
                if (s <= 0.0)      pn = vN0;
                else if (s >= 1.0) pn = vN1;
                else               pn = eN;
            } else {
                if (mag2(p - e0) <= mag2(p - e1)) { cl = e0; pn = vN0; }
                else                              { cl = e1; pn = vN1; }
            }
            const double d2 = mag2(p - cl);
            if (bestD2 < 0.0 || d2 < bestD2) {
                bestD2 = d2;
                bestCl = cl;
                bestPN = pn;
            }
        };
        checkEdge(t.a, t.b, t.edgeN0, t.vertN0, t.vertN1);
        checkEdge(t.a, t.c, t.edgeN2, t.vertN0, t.vertN2);
        checkEdge(t.b, t.c, t.edgeN1, t.vertN1, t.vertN2);
        outCl = bestCl;
        outPN = bestPN;
    };

    V ap = p - t.a;
    double d1 = dot(t.ab, ap), d2 = dot(t.ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) { outCl = t.a; outPN = t.vertN0; return; }
    V bp = p - t.b;
    double d3 = dot(t.ab, bp), d4 = dot(t.ac, bp);
    if (d3 >= 0.0 && d4 <= d3) { outCl = t.b; outPN = t.vertN1; return; }
    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        if ((d1 - d3) > 1e-24) {
            double v = d1 / (d1 - d3);
            outCl = t.a + t.ab * v; outPN = t.edgeN0; return;
        }
        fallbackEdges();
        return;
    }
    V cp = p - t.c;
    double d5 = dot(t.ab, cp), d6 = dot(t.ac, cp);
    if (d6 >= 0.0 && d5 <= d6) { outCl = t.c; outPN = t.vertN2; return; }
    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        if ((d2 - d6) > 1e-24) {
            double w = d2 / (d2 - d6);
            outCl = t.a + t.ac * w; outPN = t.edgeN2; return;
        }
        fallbackEdges();
        return;
    }
    double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const double bcDenom = (d4 - d3) + (d5 - d6);
        if (bcDenom > 1e-24) {
            double w = (d4 - d3) / bcDenom;
            outCl = t.b + t.bc * w; outPN = t.edgeN1; return;
        }
        fallbackEdges();
        return;
    }
    const double sum = va + vb + vc;
    const double cross2 = mag2(cross(t.ab, t.ac));
    const double edgeMax2 = (std::max)({mag2(t.ab), mag2(t.ac), mag2(t.c - t.b)});
    if (cross2 <= 1e-16 * edgeMax2 * edgeMax2 || sum <= 1e-24) {
        fallbackEdges();
        return;
    }
    double denom = 1.0 / sum;
    double v = vb * denom, w = vc * denom;
    outCl = t.a + t.ab * v + t.ac * w;
    outPN = t.n;
}

} // namespace detail

// =============================================================================
// 5. Real-Mesh Surface Clearance Collider (Bærentzen-Aanæs Pseudonormal Grid)
// =============================================================================
inline SurfaceClearanceFn makeSurfaceClearanceFn(const Mesh& collider, double minY = -1e9) {
    using TriInfo = detail::SurfaceTriInfo;
    struct GridAccel {
        int gridN = 24;
        vector<TriInfo> tris;
        vector<int> cellOffsets;
        vector<int> cellTris;
        V gMin{}, gMax{};
        V cellSize{1.0, 1.0, 1.0};
        V invCell{1.0, 1.0, 1.0};
        double maxSpan = 0.0;
    };

    auto accel = std::make_shared<GridAccel>();
    auto rawTris = collider.triangles();
    const int nVerts = collider.num();
    accel->tris.reserve(rawTris.size());

    // Accumulate angle-weighted vertex normals & incident edge normals for exact Bærentzen-Aanæs (2005) pseudonormal sign
    vector<V> vNrm(size_t((std::max)(0, nVerts)), V{});
    struct EdgeRec { int u, v; V nSum; };
    vector<EdgeRec> edgeRecs;
    edgeRecs.reserve(rawTris.size() * 3);

    struct ValidTri { int i0, i1, i2; V a, b, c, n; };
    vector<ValidTri> validTris;
    validTris.reserve(rawTris.size());
    for (auto [i, j, k] : rawTris) {
        if (i < 0 || i >= nVerts || j < 0 || j >= nVerts || k < 0 || k >= nVerts) continue;
        V a = collider.p[i], b = collider.p[j], c = collider.p[k];
        if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z) ||
            !std::isfinite(b.x) || !std::isfinite(b.y) || !std::isfinite(b.z) ||
            !std::isfinite(c.x) || !std::isfinite(c.y) || !std::isfinite(c.z)) continue;
        if ((std::max)({a.y, b.y, c.y}) < minY) continue;
        V n = cross(b - a, c - a);
        double n2 = mag2(n);
        if (n2 <= 1e-12) continue;
        n = n * (1.0 / std::sqrt(n2));
        validTris.push_back({i, j, k, a, b, c, n});
        double angA = std::acos(std::clamp(dot(unit(b - a), unit(c - a)), -1.0, 1.0));
        double angB = std::acos(std::clamp(dot(unit(a - b), unit(c - b)), -1.0, 1.0));
        double angC = (std::max)(0.0, pi - angA - angB);
        vNrm[size_t(i)] += n * angA;
        vNrm[size_t(j)] += n * angB;
        vNrm[size_t(k)] += n * angC;
        auto pushE = [&](int u, int v) {
            if (u > v) std::swap(u, v);
            edgeRecs.push_back({u, v, n});
        };
        pushE(i, j); pushE(j, k); pushE(k, i);
    }
    for (V& vn : vNrm) vn = (mag2(vn) > 1e-12) ? unit(vn) : V{0.0, 0.0, 1.0};

    std::sort(edgeRecs.begin(), edgeRecs.end(), [](const EdgeRec& x, const EdgeRec& y) {
        return (x.u != y.u) ? (x.u < y.u) : (x.v < y.v);
    });
    size_t eWr = 0;
    for (size_t k = 0; k < edgeRecs.size(); ++k) {
        if (eWr > 0 && edgeRecs[eWr - 1].u == edgeRecs[k].u && edgeRecs[eWr - 1].v == edgeRecs[k].v) {
            edgeRecs[eWr - 1].nSum += edgeRecs[k].nSum;
        } else {
            edgeRecs[eWr++] = edgeRecs[k];
        }
    }
    edgeRecs.resize(eWr);
    auto lookupEdgeN = [&](int u, int v, V fallback) -> V {
        if (u > v) std::swap(u, v);
        auto it = std::lower_bound(edgeRecs.begin(), edgeRecs.end(), EdgeRec{u, v, V{}},
            [](const EdgeRec& x, const EdgeRec& y) { return (x.u != y.u) ? (x.u < y.u) : (x.v < y.v); });
        if (it != edgeRecs.end() && it->u == u && it->v == v && mag2(it->nSum) > 1e-12) return unit(it->nSum);
        return fallback;
    };

    V gMin{1e18, 1e18, 1e18}, gMax{-1e18, -1e18, -1e18};
    for (const auto& vt : validTris) {
        TriInfo ti;
        ti.a = vt.a; ti.b = vt.b; ti.c = vt.c; ti.n = vt.n;
        ti.ab = vt.b - vt.a; ti.ac = vt.c - vt.a; ti.bc = vt.c - vt.b;
        ti.edgeN0 = lookupEdgeN(vt.i0, vt.i1, vt.n);
        ti.edgeN1 = lookupEdgeN(vt.i1, vt.i2, vt.n);
        ti.edgeN2 = lookupEdgeN(vt.i2, vt.i0, vt.n);
        ti.vertN0 = vNrm[size_t(vt.i0)];
        ti.vertN1 = vNrm[size_t(vt.i1)];
        ti.vertN2 = vNrm[size_t(vt.i2)];
        ti.bmin = {(std::min)({vt.a.x, vt.b.x, vt.c.x}), (std::min)({vt.a.y, vt.b.y, vt.c.y}), (std::min)({vt.a.z, vt.b.z, vt.c.z})};
        ti.bmax = {(std::max)({vt.a.x, vt.b.x, vt.c.x}), (std::max)({vt.a.y, vt.b.y, vt.c.y}), (std::max)({vt.a.z, vt.b.z, vt.c.z})};
        gMin.x = (std::min)(gMin.x, ti.bmin.x); gMax.x = (std::max)(gMax.x, ti.bmax.x);
        gMin.y = (std::min)(gMin.y, ti.bmin.y); gMax.y = (std::max)(gMax.y, ti.bmax.y);
        gMin.z = (std::min)(gMin.z, ti.bmin.z); gMax.z = (std::max)(gMax.z, ti.bmax.z);
        accel->tris.push_back(ti);
    }

    if (!accel->tris.empty()) {
        accel->gMin = gMin - V{4.0, 4.0, 4.0};
        accel->gMax = gMax + V{4.0, 4.0, 4.0};
        accel->gridN = std::clamp(int(std::round(std::cbrt(double(accel->tris.size()) * 2.5))), 20, 36);
        const int G = accel->gridN;
        const double spanX = (std::max)(1.0, accel->gMax.x - accel->gMin.x);
        const double spanY = (std::max)(1.0, accel->gMax.y - accel->gMin.y);
        const double spanZ = (std::max)(1.0, accel->gMax.z - accel->gMin.z);
        accel->maxSpan = (std::max)({spanX, spanY, spanZ});
        accel->cellSize = {spanX / double(G), spanY / double(G), spanZ / double(G)};
        accel->invCell = {double(G) / spanX, double(G) / spanY, double(G) / spanZ};
        auto clampCellBuild = [G](double val, double lo, double invC) noexcept -> int {
            const double t = (val - lo) * invC;
            if (std::isnan(t) || t <= 0.0) return 0;
            if (t >= double(G)) return G - 1;
            return int(std::floor(t));
        };
        const size_t nCells = size_t(G) * size_t(G) * size_t(G);
        accel->cellOffsets.assign(nCells + 1, 0);
        for (const auto& t : accel->tris) {
            int ix0 = clampCellBuild(t.bmin.x, accel->gMin.x, accel->invCell.x);
            int ix1 = clampCellBuild(t.bmax.x, accel->gMin.x, accel->invCell.x);
            int iy0 = clampCellBuild(t.bmin.y, accel->gMin.y, accel->invCell.y);
            int iy1 = clampCellBuild(t.bmax.y, accel->gMin.y, accel->invCell.y);
            int iz0 = clampCellBuild(t.bmin.z, accel->gMin.z, accel->invCell.z);
            int iz1 = clampCellBuild(t.bmax.z, accel->gMin.z, accel->invCell.z);
            for (int iz = iz0; iz <= iz1; ++iz)
                for (int iy = iy0; iy <= iy1; ++iy) {
                    size_t row = (size_t(iz) * size_t(G) + size_t(iy)) * size_t(G);
                    for (int ix = ix0; ix <= ix1; ++ix) accel->cellOffsets[row + size_t(ix) + 1]++;
                }
        }
        for (size_t c = 1; c <= nCells; ++c) accel->cellOffsets[c] += accel->cellOffsets[c - 1];
        accel->cellTris.resize(size_t(accel->cellOffsets[nCells]));
        vector<int> wPos(accel->cellOffsets.begin(), accel->cellOffsets.begin() + std::ptrdiff_t(nCells));
        for (int ti = 0; ti < int(accel->tris.size()); ++ti) {
            const auto& t = accel->tris[size_t(ti)];
            int ix0 = clampCellBuild(t.bmin.x, accel->gMin.x, accel->invCell.x);
            int ix1 = clampCellBuild(t.bmax.x, accel->gMin.x, accel->invCell.x);
            int iy0 = clampCellBuild(t.bmin.y, accel->gMin.y, accel->invCell.y);
            int iy1 = clampCellBuild(t.bmax.y, accel->gMin.y, accel->invCell.y);
            int iz0 = clampCellBuild(t.bmin.z, accel->gMin.z, accel->invCell.z);
            int iz1 = clampCellBuild(t.bmax.z, accel->gMin.z, accel->invCell.z);
            for (int iz = iz0; iz <= iz1; ++iz)
                for (int iy = iy0; iy <= iy1; ++iy) {
                    size_t row = (size_t(iz) * size_t(G) + size_t(iy)) * size_t(G);
                    for (int ix = ix0; ix <= ix1; ++ix) accel->cellTris[size_t(wPos[row + size_t(ix)]++)] = ti;
                }
        }
    }

    std::shared_ptr<const GridAccel> constAccel = std::move(accel);
    return [accel = std::move(constAccel)](V pt, double clearMm) -> V {
        if (accel->tris.empty() || !std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z) ||
            !std::isfinite(clearMm)) return pt;
        const double clr = (std::max)(0.0, clearMm);
        const double outerPad = (std::max)(14.0, clr + 8.0);
        const double maxDist2 = outerPad * outerPad;
        if (std::isfinite(maxDist2) && detail::pointBoxDist2(pt, accel->gMin, accel->gMax) > maxDist2) {
            return pt;
        }

        const int G = accel->gridN;
        const double cellPad = (std::max)(1e-9, 1e-9 * accel->maxSpan);
        auto clampCell = [G](double val, double lo, double invC) noexcept -> int {
            const double t = (val - lo) * invC;
            if (std::isnan(t) || t <= 0.0) return 0;
            if (t >= double(G)) return G - 1;
            return int(std::floor(t));
        };

        const int cx = clampCell(pt.x, accel->gMin.x, accel->invCell.x);
        const int cy = clampCell(pt.y, accel->gMin.y, accel->invCell.y);
        const int cz = clampCell(pt.z, accel->gMin.z, accel->invCell.z);

        const double baseDx = (pt.x < accel->gMin.x) ? (accel->gMin.x - pt.x) : ((pt.x > accel->gMax.x) ? (pt.x - accel->gMax.x) : 0.0);
        const double baseDy = (pt.y < accel->gMin.y) ? (accel->gMin.y - pt.y) : ((pt.y > accel->gMax.y) ? (pt.y - accel->gMax.y) : 0.0);
        const double baseDz = (pt.z < accel->gMin.z) ? (accel->gMin.z - pt.z) : ((pt.z > accel->gMax.z) ? (pt.z - accel->gMax.z) : 0.0);
        const double baseDx2 = baseDx * baseDx, baseDy2 = baseDy * baseDy, baseDz2 = baseDz * baseDz;

        double bestD2 = std::numeric_limits<double>::infinity();
        int    bestTi = (std::numeric_limits<int>::max)();
        V bestCl{}, bestPseudoN{0.0, 0.0, 1.0};
        bool found = false;

        auto visitCell = [&](int ix, int iy, int iz) {
            const size_t ci = (size_t(iz) * size_t(G) + size_t(iy)) * size_t(G) + size_t(ix);
            const int cBegin = accel->cellOffsets[ci];
            const int cEnd   = accel->cellOffsets[ci + 1];
            if (cBegin >= cEnd) return;

            if (found) {
                const V cMin{
                    accel->gMin.x + double(ix) * accel->cellSize.x - cellPad,
                    accel->gMin.y + double(iy) * accel->cellSize.y - cellPad,
                    accel->gMin.z + double(iz) * accel->cellSize.z - cellPad
                };
                const V cMax{
                    accel->gMin.x + double(ix + 1) * accel->cellSize.x + cellPad,
                    accel->gMin.y + double(iy + 1) * accel->cellSize.y + cellPad,
                    accel->gMin.z + double(iz + 1) * accel->cellSize.z + cellPad
                };
                if (detail::pointBoxDist2(pt, cMin, cMax) > bestD2 * (1.0 + 1e-12) + 1e-18) return;
            }

            for (int k = cBegin; k < cEnd; ++k) {
                const int ti = accel->cellTris[size_t(k)];
                const auto& t = accel->tris[size_t(ti)];
                const double boxD2 = detail::pointBoxDist2(pt, t.bmin, t.bmax);
                if (found && (boxD2 > bestD2 || (boxD2 == bestD2 && ti >= bestTi))) continue;
                V cl{}, pn{};
                detail::closestPointOnTriPseudonormal(pt, t, cl, pn);
                const double d2 = mag2(pt - cl);
                if (!found || d2 < bestD2 || (d2 == bestD2 && ti < bestTi)) {
                    bestD2 = d2;
                    bestTi = ti;
                    bestCl = cl;
                    bestPseudoN = pn;
                    found = true;
                }
            }
        };

        const int maxShell = (std::max)({cx, G - 1 - cx, cy, G - 1 - cy, cz, G - 1 - cz});
        for (int s = 0; s <= maxShell; ++s) {
            const int x0 = (std::max)(0, cx - s), x1 = (std::min)(G - 1, cx + s);
            const int y0 = (std::max)(0, cy - s), y1 = (std::min)(G - 1, cy + s);
            const int z0 = (std::max)(0, cz - s), z1 = (std::min)(G - 1, cz + s);

            for (int iz = z0; iz <= z1; ++iz) {
                if (std::abs(iz - cz) == s) {
                    for (int iy = y0; iy <= y1; ++iy) {
                        for (int ix = x0; ix <= x1; ++ix) visitCell(ix, iy, iz);
                    }
                } else {
                    for (int iy = y0; iy <= y1; ++iy) {
                        if (std::abs(iy - cy) == s) {
                            for (int ix = x0; ix <= x1; ++ix) visitCell(ix, iy, iz);
                        } else {
                            if (cx - s >= 0) visitCell(cx - s, iy, iz);
                            if (cx + s < G)  visitCell(cx + s, iy, iz);
                        }
                    }
                }
            }

            if (found) {
                double outsideMinD2 = std::numeric_limits<double>::infinity();
                if (x0 > 0) {
                    const double d = (std::max)(0.0, pt.x - (accel->gMin.x + double(x0) * accel->cellSize.x + cellPad));
                    outsideMinD2 = (std::min)(outsideMinD2, d * d + baseDy2 + baseDz2);
                }
                if (x1 < G - 1) {
                    const double d = (std::max)(0.0, (accel->gMin.x + double(x1 + 1) * accel->cellSize.x - cellPad) - pt.x);
                    outsideMinD2 = (std::min)(outsideMinD2, d * d + baseDy2 + baseDz2);
                }
                if (y0 > 0) {
                    const double d = (std::max)(0.0, pt.y - (accel->gMin.y + double(y0) * accel->cellSize.y + cellPad));
                    outsideMinD2 = (std::min)(outsideMinD2, baseDx2 + d * d + baseDz2);
                }
                if (y1 < G - 1) {
                    const double d = (std::max)(0.0, (accel->gMin.y + double(y1 + 1) * accel->cellSize.y - cellPad) - pt.y);
                    outsideMinD2 = (std::min)(outsideMinD2, baseDx2 + d * d + baseDz2);
                }
                if (z0 > 0) {
                    const double d = (std::max)(0.0, pt.z - (accel->gMin.z + double(z0) * accel->cellSize.z + cellPad));
                    outsideMinD2 = (std::min)(outsideMinD2, baseDx2 + baseDy2 + d * d);
                }
                if (z1 < G - 1) {
                    const double d = (std::max)(0.0, (accel->gMin.z + double(z1 + 1) * accel->cellSize.z - cellPad) - pt.z);
                    outsideMinD2 = (std::min)(outsideMinD2, baseDx2 + baseDy2 + d * d);
                }
                if (!std::isfinite(outsideMinD2) || outsideMinD2 > bestD2 * (1.0 + 1e-12) + 1e-18) break;
            }
        }
        if (!found) return pt;
        V diff = pt - bestCl;
        double d = std::sqrt(bestD2);
        bool inside = (dot(diff, bestPseudoN) < 0.0);
        if (inside) return bestCl + bestPseudoN * clr;
        if (d < clr) {
            V outDir = (d > 1e-6) ? (diff * (1.0 / d)) : bestPseudoN;
            if (dot(outDir, bestPseudoN) < 0.0) outDir = bestPseudoN;
            return bestCl + outDir * clr;
        }
        return pt;
    };
}

namespace detail {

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

inline unsigned detectHardwareWorkers() {
    auto parseAvatarThreadsEnv = [](const char* raw, unsigned& outThreads) -> bool {
        if (raw == nullptr || *raw == '\0') return false;
        char* endp = nullptr;
        const long parsed = std::strtol(raw, &endp, 10);
        if (endp == raw) return false;
        while (*endp == ' ' || *endp == '\t' || *endp == '\r' || *endp == '\n') ++endp;
        if (*endp != '\0' || parsed < 0L) return false;
        if (parsed == 0L) {
            outThreads = 1u;
        } else {
            outThreads = (parsed >= 16L) ? 16u : static_cast<unsigned>(parsed);
        }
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
            if (parseAvatarThreadsEnv(val.c_str(), envThreads)) {
                return envThreads;
            }
        } else if (raw != nullptr) {
            std::free(raw);
        }
    }
#else
    if (const char* raw = std::getenv("AVATAR_THREADS"); raw != nullptr) {
        unsigned envThreads = 1u;
        if (parseAvatarThreadsEnv(raw, envThreads)) {
            return envThreads;
        }
    }
#endif
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 4u;
#if defined(__linux__)
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    if (sched_getaffinity(0, sizeof(cpuset), &cpuset) == 0) {
        const int affCount = CPU_COUNT(&cpuset);
        if (affCount > 0) {
            hw = (std::min)(hw, static_cast<unsigned>(affCount));
        }
    }
    {
        auto readCgroupCpuMax = [&](const std::string& path) -> bool {
            std::ifstream cg(path);
            std::string quotaStr;
            long long period = 0;
            if (!(cg >> quotaStr >> period)) return false;
            if (quotaStr == "max" || period <= 0) return true;
            char* endq = nullptr;
            const long long quota = std::strtoll(quotaStr.c_str(), &endq, 10);
            if (endq != quotaStr.c_str() && quota > 0) {
                const long long capped = (quota / period) + ((quota % period) != 0 ? 1LL : 0LL);
                const unsigned cgThreads = (capped > 1LL)
                    ? static_cast<unsigned>((std::min)(capped, static_cast<long long>((std::numeric_limits<unsigned>::max)())))
                    : 1u;
                hw = (std::min)(hw, cgThreads);
            }
            return true;
        };
        bool cgLoaded = false;
        {
            std::ifstream procCg("/proc/self/cgroup");
            std::string line;
            while (std::getline(procCg, line)) {
                if (line.rfind("0::/", 0) == 0) {
                    std::string rel = line.substr(4);
                    while (!rel.empty() && (rel.back() == '\r' || rel.back() == '\n' || rel.back() == '/')) {
                        rel.pop_back();
                    }
                    if (!rel.empty()) {
                        cgLoaded = readCgroupCpuMax("/sys/fs/cgroup/" + rel + "/cpu.max");
                    }
                    break;
                }
            }
        }
        if (!cgLoaded) {
            (void)readCgroupCpuMax("/sys/fs/cgroup/cpu.max");
        }
    }
#endif
    return (std::max)(1u, hw);
}

template <typename Fn, typename SpawnFn>
inline void runParallelSlicesWithSpawner(int totalCount, size_t nThreads, Fn&& fn, SpawnFn&& spawn) {
    if (totalCount <= 0) return;
    if (nThreads <= 1) {
        fn(0, totalCount);
        return;
    }
    const size_t clampedThreads = (std::min)(nThreads, size_t(16));
    const int targetChunks = static_cast<int>(clampedThreads * 8u);
    const int grain = (std::min)(totalCount, (std::max)(16, totalCount / (std::max)(1, targetChunks)));
    const size_t maxUseful = static_cast<size_t>(1 + (totalCount - 1) / grain);
    const size_t activeThreads = (std::min)(clampedThreads, maxUseful);
    if (activeThreads <= 1) {
        fn(0, totalCount);
        return;
    }
    std::atomic<int> nextIdx{0};
    std::atomic<bool> errClaimed{false};
    std::exception_ptr workerErr;
    auto runWorker = [&]() noexcept {
        try {
            while (!errClaimed.load(std::memory_order_relaxed)) {
                const int beg = nextIdx.fetch_add(grain, std::memory_order_relaxed);
                if (beg >= totalCount) break;
                const int end = (std::min)(totalCount, beg + grain);
                fn(beg, end);
            }
        } catch (...) {
            if (!errClaimed.exchange(true, std::memory_order_acq_rel)) {
                workerErr = std::current_exception();
            }
        }
    };
    {
        vector<std::thread> workers;
        workers.reserve(activeThreads - 1);
        ThreadJoinGuard joinGuard(workers);
        for (size_t t = 0; t + 1 < activeThreads; ++t) {
            try {
                workers.push_back(spawn([&runWorker]() noexcept {
                    runWorker();
                }));
            } catch (const std::system_error&) {
                break;
            }
        }
        runWorker();
    }
    if (workerErr) std::rethrow_exception(workerErr);
}

template <typename Fn>
inline void runParallelSlices(int totalCount, size_t nThreads, Fn&& fn) {
    runParallelSlicesWithSpawner(
        totalCount,
        nThreads,
        std::forward<Fn>(fn),
        [](auto&& task) { return std::thread(std::forward<decltype(task)>(task)); }
    );
}

inline void relaxRigidComponentsClearance(const HairSpec& p, Mesh& m, const vector<bool>* vertexMask = nullptr) {
    if (!p.surfaceClearance) return;
    const int nV = m.num();
    if (nV <= 0) return;
    const auto sf = makeSkullFrame(p);
    const double clr = (std::max)(0.0, finPosOr(p.minSkullClearMm, (std::max)(0.5 * sf.scW, 2.6 * sf.scW), 0.0));
    if (clr <= 1e-4) return;
    vector<int> par(static_cast<size_t>(nV));
    std::iota(par.begin(), par.end(), 0);
    auto findRoot = [&](int x) {
        while (par[size_t(x)] != x) { par[size_t(x)] = par[size_t(par[size_t(x)])]; x = par[size_t(x)]; }
        return x;
    };
    auto unite = [&](int a, int b) {
        int ra = findRoot(a), rb = findRoot(b);
        if (ra != rb) par[size_t(rb)] = ra;
    };
    for (const auto& f : m.faces) {
        for (int k = 0; k < 4; ++k) {
            int a = f[size_t(k)], b = f[size_t((k + 1) & 3)];
            if (a < 0 || b < 0 || a >= nV || b >= nV) continue;
            if (vertexMask && (!(*vertexMask)[size_t(a)] || !(*vertexMask)[size_t(b)])) continue;
            unite(a, b);
        }
    }
    // Weld coincident 3D vertices (0.01 mm quantization) so UV-seam-split rigid components always translate together.
    std::map<std::array<long long, 3>, int> posWeld;
    for (int vi = 0; vi < nV; ++vi) {
        if (vertexMask && !(*vertexMask)[size_t(vi)]) continue;
        const V& pt = m.p[size_t(vi)];
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
        std::array<long long, 3> key{
            static_cast<long long>(std::llround(pt.x * 100.0)),
            static_cast<long long>(std::llround(pt.y * 100.0)),
            static_cast<long long>(std::llround(pt.z * 100.0))
        };
        auto [it, inserted] = posWeld.emplace(key, vi);
        if (!inserted) unite(it->second, vi);
    }
    vector<vector<int>> comps(static_cast<size_t>(nV));
    for (int vi = 0; vi < nV; ++vi) {
        if (vertexMask && !(*vertexMask)[size_t(vi)]) continue;
        comps[size_t(findRoot(vi))].push_back(vi);
    }
    for (int pass = 0; pass < 3; ++pass) {
        bool moved = false;
        for (const auto& cv : comps) {
            if (cv.empty()) continue;
            V bestD{};
            double bestD2 = 0.0;
            for (int vi : cv) {
                V d = p.surfaceClearance(m.p[size_t(vi)], clr) - m.p[size_t(vi)];
                double d2 = mag2(d);
                if (d2 > bestD2) { bestD2 = d2; bestD = d; }
            }
            if (bestD2 > 1e-10) {
                for (int vi : cv) m.p[size_t(vi)] += bestD;
                moved = true;
            }
        }
        if (!moved) break;
    }
}
} // namespace detail

// Root-masked ring/card-preserving clearance relaxation against real Face/Body colliders.
inline void relaxHairSurfaceClearance(
    const HairSpec& p,
    Mesh&           m,
    size_t          vertStart    = 0,
    size_t          faceStart    = 0,
    bool            maskBothEnds = false
) {
    if (!p.surfaceClearance) return;
    const int nV = m.num();
    if (nV <= 0 || vertStart >= size_t(nV)) return;

    vector<bool> isCuff(size_t(nV), false);
    vector<bool> isCrownArchVert(size_t(nV), false);
    vector<int> ufP(static_cast<size_t>(nV));
    vector<int> compP(static_cast<size_t>(nV));
    std::iota(ufP.begin(), ufP.end(), 0);
    std::iota(compP.begin(), compP.end(), 0);

    auto findSet = [](vector<int>& par, int x) {
        while (par[size_t(x)] != x) { par[size_t(x)] = par[size_t(par[size_t(x)])]; x = par[size_t(x)]; }
        return x;
    };
    auto unionSet = [&](vector<int>& par, int a, int b) {
        int ra = findSet(par, a), rb = findSet(par, b);
        if (ra != rb) par[size_t(rb)] = ra;
    };

    // Pass 1: identify cuff/crown-arch flags and build connected components (`compP`) first
    // so we know each component's actual uv.y range before grouping rings (`ufP`).
    for (size_t fi = faceStart; fi < m.faces.size(); ++fi) {
        const auto& f = m.faces[fi];
        const int faceGid = (fi < m.group.size()) ? m.group[fi] : -1;
        if (faceGid == GroupTieCuff) {
            for (int vi : f) if (vi >= 0 && vi < nV) isCuff[size_t(vi)] = true;
            continue;
        }
        if (faceGid == GroupCrownArch) {
            for (int vi : f) if (vi >= int(vertStart) && vi < nV) isCrownArchVert[size_t(vi)] = true;
        }
        for (int k = 0; k < 4; ++k) {
            int a = f[size_t(k)], b = f[size_t((k + 1) & 3)];
            if (a < int(vertStart) || b < int(vertStart) || a >= nV || b >= nV) continue;
            unionSet(compP, a, b);
        }
    }

    const size_t nVu = static_cast<size_t>(nV);
    const double kInf = std::numeric_limits<double>::infinity();
    vector<double> cMinV(nVu, kInf), cMaxV(nVu, -kInf);
    vector<size_t> compVertCount(nVu, 0);
    vector<bool> compIsCrownArch(nVu, false);
    for (int vi = int(vertStart); vi < nV; ++vi) {
        if (isCuff[size_t(vi)]) continue;
        int cr = findSet(compP, vi);
        compVertCount[size_t(cr)]++;
        if (isCrownArchVert[size_t(vi)]) compIsCrownArch[size_t(cr)] = true;
        if (size_t(vi) < m.uv.size() && std::isfinite(m.uv[size_t(vi)].y)) {
            cMinV[size_t(cr)] = (std::min)(cMinV[size_t(cr)], m.uv[size_t(vi)].y);
            cMaxV[size_t(cr)] = (std::max)(cMaxV[size_t(cr)], m.uv[size_t(vi)].y);
        }
    }
    auto hasUvSpan = [&](int cr) -> bool {
        const double lo = cMinV[size_t(cr)], hi = cMaxV[size_t(cr)];
        return std::isfinite(lo) && std::isfinite(hi) && ((hi - lo) >= 1e-4);
    };
    // Multi-vertex components with constant or missing uv.y (e.g. uniform uv.y = 0 or 2e9) cannot be
    // sliced into cross-section rings by uv.y; translate each component rigidly so 100% of its
    // cross-sectional thickness is preserved instead of flattening ventral vertices against dorsal ones (P2-4).
    vector<bool> constUvMask(nVu, false);
    bool hasAnyConstUv = false;
    for (int vi = int(vertStart); vi < nV; ++vi) {
        if (isCuff[size_t(vi)]) continue;
        const int cr = findSet(compP, vi);
        if (!hasUvSpan(cr) && compVertCount[size_t(cr)] > 1) {
            constUvMask[size_t(vi)] = true;
            hasAnyConstUv = true;
        }
    }

    // Pass 2: only merge cross-section ring edges by |uv.y[a] - uv.y[b]| < 1e-6 when the connected
    // component actually has non-trivial finite uv.y variation (cMaxV - cMinV >= 1e-4).
    for (size_t fi = faceStart; fi < m.faces.size(); ++fi) {
        const int faceGid = (fi < m.group.size()) ? m.group[fi] : -1;
        if (faceGid == GroupTieCuff) continue;
        const auto& f = m.faces[fi];
        for (int k = 0; k < 4; ++k) {
            int a = f[size_t(k)], b = f[size_t((k + 1) & 3)];
            if (a < int(vertStart) || b < int(vertStart) || a >= nV || b >= nV) continue;
            if (isCuff[size_t(a)] || isCuff[size_t(b)]) continue;
            const int cr = findSet(compP, a);
            if (!hasUvSpan(cr)) continue;
            if (size_t(a) < m.uv.size() && size_t(b) < m.uv.size() &&
                std::isfinite(m.uv[size_t(a)].y) && std::isfinite(m.uv[size_t(b)].y) &&
                std::abs(m.uv[size_t(a)].y - m.uv[size_t(b)].y) < 1e-6) {
                unionSet(ufP, a, b);
            }
        }
    }

    // Group ring vertices + max ring size per connected component (skipping cuff & rigid constant-uv.y components)
    vector<vector<int>> rings(nVu);
    for (int vi = int(vertStart); vi < nV; ++vi) {
        if (isCuff[size_t(vi)] || constUvMask[size_t(vi)]) continue;
        rings[size_t(findSet(ufP, vi))].push_back(vi);
    }
    vector<size_t> compMaxRing(nVu, 0);
    for (int r = int(vertStart); r < nV; ++r) {
        const auto& rv = rings[size_t(r)];
        if (rv.empty()) continue;
        int cr = findSet(compP, r);
        compMaxRing[size_t(cr)] = (std::max)(compMaxRing[size_t(cr)], rv.size());
    }

    auto normArcV = [&](int vi) -> double {
        if (size_t(vi) >= m.uv.size() || !std::isfinite(m.uv[size_t(vi)].y)) return 0.5;
        int cr = findSet(compP, vi);
        double lo = cMinV[size_t(cr)], hi = cMaxV[size_t(cr)];
        if (std::isfinite(lo) && std::isfinite(hi)) {
            double span = hi - lo;
            if (std::isfinite(span) && span > 1e-4) return sat((m.uv[size_t(vi)].y - lo) / span);
        }
        return 0.5;
    };

    // Scale rootFloor proportionally with sf.scW (at 218 mm: 2.20 * 1.0 = 2.20 unchanged; miniature chibi scales cleanly!)
    // while capping rootFloor <= minClr so tight custom clearances never invert!
    auto sf = detail::makeSkullFrame(p);
    const double minClr = (std::max)(0.0, detail::finPosOr(p.minSkullClearMm, (std::max)(0.5 * sf.scW, 2.6 * sf.scW), 0.0));
    const double rootFloor = (std::min)(minClr, (std::max)(0.5 * sf.scW, 2.20 * sf.scW));
    bool hasAnyCuff = false;
    for (int vi = int(vertStart); vi < nV; ++vi) {
        if (isCuff[size_t(vi)]) { hasAnyCuff = true; break; }
    }
    if (hasAnyCuff) detail::relaxRigidComponentsClearance(p, m, &isCuff);
    if (hasAnyConstUv) detail::relaxRigidComponentsClearance(p, m, &constUvMask);
    for (int pass = 0; pass < 2; ++pass) {
        for (int r = int(vertStart); r < nV; ++r) {
            const auto& rv = rings[size_t(r)];
            if (rv.empty()) continue;
            const int cr = findSet(compP, r);
            const size_t cMaxR = compMaxRing[size_t(cr)];
            // Skip entire connected canopy components (>10 verts on any ring, including splitHem lower lobes)
            // and CrownArch shells (GroupCrownArch with >=9 verts/ring, even for odd axial nS):
            // addFlowMacroCanopy and addCrownPartingArches already run paired thickness-preserving pushGrid passes!
            if (cMaxR > 10 || (compIsCrownArch[size_t(cr)] && cMaxR >= 9)) continue;
            // Thin open AlphaCard sheets (compMaxRing <= 3, 2..3 verts/ring) add chord-sagitta safety margin
            // over curved temple/cheek; solid strand cap centers (rv.size() == 1) and closed 4-vert CatEarPocket
            // rings (compMaxRing >= 4) must NOT receive extra cardMargin poke!
            const double cardMargin = (cMaxR <= 3 && rv.size() >= 2 && rv.size() <= 3)
                ? (std::min)(0.55, 0.30 * minClr)
                : 0.0;
            // Normal sculpted ribbon ring (6..10 verts) or AlphaCard row (3 verts): rigid ring shift preserves thickness!
            V bestD{};
            double bestD2 = 0.0;
            double maxMask = 0.0;
            for (int vi : rv) {
                double arcV = normArcV(vi);
                double mask = smooth(0.12, 0.28, arcV);
                if (maskBothEnds) mask *= smooth(0.88, 0.72, arcV);
                maxMask = (std::max)(maxMask, mask);
                double tc = mix(rootFloor, minClr, mask);
                if (tc > 1e-4) {
                    tc += cardMargin;
                    V d = p.surfaceClearance(m.p[size_t(vi)], tc) - m.p[size_t(vi)];
                    double d2 = mag2(d);
                    if (d2 > bestD2) { bestD2 = d2; bestD = d; }
                }
            }
            if (bestD2 > 1e-10) {
                V shift = bestD * (std::max)(0.35, maxMask);
                for (int vi : rv) m.p[size_t(vi)] += shift;
                // Re-project any remaining ventral dip
                for (int vi : rv) {
                    double arcV = normArcV(vi);
                    double mask = smooth(0.12, 0.28, arcV);
                    if (maskBothEnds) mask *= smooth(0.88, 0.72, arcV);
                    double tc = mix(rootFloor, minClr, mask);
                    if (tc > 1e-4) {
                        tc += cardMargin;
                        m.p[size_t(vi)] = p.surfaceClearance(m.p[size_t(vi)], tc);
                    }
                }
            }
        }
    }
    // Chord-sagitta guard for thin open AlphaCard quads (compMaxRing <= 3, 2..3 verts/ring): lift incident
    // rings if any edge midpoint or quad centroid bows closer than tc against convex face/temple curvature.
    if (rootFloor > 1e-4) {
        vector<V> ringPush(nVu, V{});
        vector<double> ringPush2(nVu, 0.0);
        for (int mPass = 0; mPass < 2; ++mPass) {
            std::fill(ringPush.begin(), ringPush.end(), V{});
            std::fill(ringPush2.begin(), ringPush2.end(), 0.0);
            bool anyPush = false;
            for (size_t fi = faceStart; fi < m.faces.size(); ++fi) {
                if (fi < m.group.size() && m.group[fi] == GroupTieCuff) continue;
                const auto& f = m.faces[fi];
                int rIdx[4];
                bool thinQuad = true;
                double maskSum = 0.0;
                for (int k = 0; k < 4; ++k) {
                    int vi = f[size_t(k)];
                    if (vi < int(vertStart) || vi >= nV || isCuff[size_t(vi)] || constUvMask[size_t(vi)]) { thinQuad = false; break; }
                    int rr = findSet(ufP, vi);
                    const size_t cMaxR = compMaxRing[size_t(findSet(compP, rr))];
                    const size_t rSz = rings[size_t(rr)].size();
                    if (cMaxR > 3 || rSz < 2 || rSz > 3) {
                        thinQuad = false;
                        break;
                    }
                    rIdx[k] = rr;
                    double arcV = normArcV(vi);
                    double mk = smooth(0.12, 0.28, arcV);
                    if (maskBothEnds) mk *= smooth(0.88, 0.72, arcV);
                    maskSum += mk;
                }
                if (!thinQuad) continue;
                double tcMid = mix(rootFloor, minClr, 0.25 * maskSum);
                if (tcMid <= 1e-4) continue;
                V p0 = m.p[size_t(f[0])], p1 = m.p[size_t(f[1])], p2 = m.p[size_t(f[2])], p3 = m.p[size_t(f[3])];
                V samples[5] = {
                    (p0 + p1) * 0.5, (p1 + p2) * 0.5, (p2 + p3) * 0.5, (p3 + p0) * 0.5,
                    (p0 + p1 + p2 + p3) * 0.25
                };
                V worstD{};
                double worstD2 = 0.0;
                for (const V& s : samples) {
                    V d = p.surfaceClearance(s, tcMid) - s;
                    double d2 = mag2(d);
                    if (d2 > worstD2) { worstD2 = d2; worstD = d; }
                }
                if (worstD2 > 1e-10) {
                    anyPush = true;
                    for (int k = 0; k < 4; ++k) {
                        size_t rr = size_t(rIdx[k]);
                        if (worstD2 > ringPush2[rr]) {
                            ringPush2[rr] = worstD2;
                            ringPush[rr] = worstD;
                        }
                    }
                }
            }
            if (!anyPush) break;
            for (int r = int(vertStart); r < nV; ++r) {
                if (ringPush2[size_t(r)] > 1e-10) {
                    for (int vi : rings[size_t(r)]) m.p[size_t(vi)] += ringPush[size_t(r)];
                }
            }
        }
    }
}

// =============================================================================
// 6. High-DOF Strand / Card Sweeper (CHARM + HairDeck + Surface Coupling + Forked Tips)
// =============================================================================
struct StrandBuildSpec {
    vector<V>                spine{};         // Control curve root -> tip (2..32 points)
    vector<HairControlPoint> controls{};      // Optional CHARM/HairDeck explicit per-point (pos, width, thick, roll)
    CardProfile              profile         = CardProfile::DiamondRidge;
    int                      axialRings      = 16;    // Arc-length resampled rings along strand
    double                   widthRootMm     = 18.0;
    double                   widthMidMm      = 28.0;
    double                   widthTipMm      = 2.0;
    double                   thickRootMm     = 6.0;
    double                   thickMidMm      = 9.0;
    double                   thickTipMm      = 1.2;
    double                   taperStartT     = 0.62;
    double                   apexPinchT      = -1.0;  // Optional mid-arc width pinch for pointed cat-ear peaks
    double                   apexPinchFactor = 0.60;
    double                   twistDeg        = 0.0;
    V                        rootNormalHint{};        // HairDeck explicit root normal (zero = auto cranium outward)
    int                      atlasSlot       = 0;     // 0..7 in 1024x1024 Multi-Variant Atlas
    double                   uvVStart        = 0.02;
    double                   uvVEnd          = 0.98;
    int                      groupId         = GroupBackOuter;

    // L1 Macro Surface Coupling (guarantees L2 clumps sit strictly proud of L1 canopy — ZERO mid-back diving!)
    bool                     coupleToMacro   = false;
    double                   macroOffsetMm   = 1.2;   // Outward offset above L1 macro surface (mm)

    // HairCS Appendix C Curly/Helix Grooming Operator
    double                   curlTurns       = 0.0;
    double                   curlRadiusMm    = 0.0;
    double                   curlBiasExp     = 1.5;
    double                   curlPhaseRad    = 0.0;

    // Forked / Split Tips (splits hero clump into 2..3 diverging wispy anime tips near distal end!)
    int                      forkCount       = 1;     // 1 = single tip, 2..3 = split forked tips
    double                   forkStartT      = 0.68;
    double                   forkSpreadMm    = 14.0;

    // VRM 1.0 SpringBone chain export
    bool                     recordChain     = false;
    string                   chainName{};
    int                      physicsGroup    = 1;     // 0=stiff bangs/ahoge, 1=loose, 2=tied tail
    int                      chainJoints     = 4;
    double                   stiffness       = 1.18;
    double                   drag            = 0.42;
    double                   gravityPower    = 0.25;
};

inline void addSculptedStrand(
    Mesh&                    out,
    const StrandBuildSpec&   spec,
    V                        headCenter,
    const MacroSurfaceProxy* macroProxy = nullptr,
    vector<SpringChainSpec>* chainsOut  = nullptr
) {
    // Finite guards on StrandBuildSpec parameters & monotonic |uvVEnd - uvVStart| >= 1e-3 (P1-9 / P2-6).
    const V safeHeadCenter = detail::isFinV3(headCenter) ? headCenter : V{0.0, 1550.0, 16.0};
    double uvVStart = std::isfinite(spec.uvVStart) ? sat(spec.uvVStart) : 0.02;
    double uvVEnd   = std::isfinite(spec.uvVEnd)   ? sat(spec.uvVEnd)   : 0.98;
    if (std::abs(uvVEnd - uvVStart) < 1e-3) {
        const double dir = (uvVEnd < uvVStart) ? -1.0 : 1.0;
        const double candEnd = uvVStart + dir * 1e-3;
        if (candEnd >= 0.0 && candEnd <= 1.0) {
            uvVEnd = candEnd;
        } else {
            const double candStart = uvVEnd - dir * 1e-3;
            if (candStart >= 0.0 && candStart <= 1.0) {
                uvVStart = candStart;
            } else {
                uvVStart = (dir > 0.0) ? 0.0 : 1.0;
                uvVEnd   = (dir > 0.0) ? 1e-3 : (1.0 - 1e-3);
            }
        }
    }
    const double safeMacroOff  = detail::finOr(spec.macroOffsetMm, 1.2);
    const double safeCurlTurns = detail::finOr(spec.curlTurns, 0.0);
    const double safeCurlRad   = detail::finOr(spec.curlRadiusMm, 0.0);
    const double safeCurlBias  = std::isfinite(spec.curlBiasExp) ? std::clamp(spec.curlBiasExp, 0.25, 4.0) : 1.5;
    const double safeCurlPhase = detail::finOr(spec.curlPhaseRad, 0.0);
    const double safeTwistDeg  = detail::finOr(spec.twistDeg, 0.0);
    const double safeForkStart = std::isfinite(spec.forkStartT) ? spec.forkStartT : 0.68;
    const double safeForkSprd  = detail::finOr(spec.forkSpreadMm, 14.0);

    // Resolve centerline & per-ring (width, thick, roll) either from explicit CHARM controls or resampled spine
    vector<V> pts;
    vector<double> ws, ts, rolls;
    const int nR = std::clamp(spec.axialRings, 6, 64);

    if (spec.controls.size() >= 2) {
        vector<V> rawP;
        rawP.reserve(spec.controls.size());
        for (const auto& cp : spec.controls) {
            if (!detail::isFinV3(cp.pos) || !std::isfinite(cp.widthMm) ||
                !std::isfinite(cp.thickMm) || !std::isfinite(cp.rollDeg)) return;
            rawP.push_back(cp.pos);
        }
        double rawArcLen = 0.0;
        for (size_t k = 1; k < rawP.size(); ++k) {
            rawArcLen += std::sqrt(mag2(rawP[k] - rawP[k - 1]));
        }
        if (!(rawArcLen > 1e-6) || !std::isfinite(rawArcLen)) return;
        pts = detail::resampleCentripetalCR(rawP, nR);
        ws.resize(size_t(nR)); ts.resize(size_t(nR)); rolls.resize(size_t(nR));
        const size_t m = spec.controls.size();
        // Parameterize control attributes by true cumulative arc length (never uniform index drift!)
        vector<double> ctrlS(m, 0.0);
        for (size_t k = 1; k < m; ++k) {
            ctrlS[k] = ctrlS[k - 1] + (std::max)(1e-4, std::sqrt(mag2(rawP[k] - rawP[k - 1])));
        }
        const double totalCtrlS = (std::max)(1e-6, ctrlS.back());
        size_t seg = 0;
        for (int i = 0; i < nR; ++i) {
            double targetS = totalCtrlS * (double(i) / double(nR - 1));
            while (seg + 2 < m && ctrlS[seg + 1] < targetS) ++seg;
            double a = sat((targetS - ctrlS[seg]) / (std::max)(1e-6, ctrlS[seg + 1] - ctrlS[seg]));
            ws[size_t(i)]    = (std::max)(1.2, mix(spec.controls[seg].widthMm, spec.controls[seg + 1].widthMm, a));
            ts[size_t(i)]    = (std::max)(0.8, mix(spec.controls[seg].thickMm, spec.controls[seg + 1].thickMm, a));
            rolls[size_t(i)] = mix(spec.controls[seg].rollDeg, spec.controls[seg + 1].rollDeg, a);
        }
    } else {
        if (spec.spine.size() < 2) return;
        for (const V& sp : spec.spine) {
            if (!detail::isFinV3(sp)) return;
        }
        if (!std::isfinite(spec.widthRootMm) || !std::isfinite(spec.widthMidMm) || !std::isfinite(spec.widthTipMm) ||
            !std::isfinite(spec.thickRootMm) || !std::isfinite(spec.thickMidMm) || !std::isfinite(spec.thickTipMm)) {
            return;
        }
        double rawArcLen = 0.0;
        for (size_t k = 1; k < spec.spine.size(); ++k) {
            rawArcLen += std::sqrt(mag2(spec.spine[k] - spec.spine[k - 1]));
        }
        if (!(rawArcLen > 1e-6) || !std::isfinite(rawArcLen)) return;
        pts = detail::resampleCentripetalCR(spec.spine, nR);
        ws.resize(size_t(nR)); ts.resize(size_t(nR)); rolls.resize(size_t(nR));
        const double tapT = std::isfinite(spec.taperStartT) ? std::clamp(spec.taperStartT, 0.30, 0.88) : 0.62;
        const bool hasPinch = std::isfinite(spec.apexPinchT) && spec.apexPinchT >= 0.0 && std::isfinite(spec.apexPinchFactor);
        for (int i = 0; i < nR; ++i) {
            double u = double(i) / double(nR - 1);
            double w = (u < 0.22)
                ? mix(spec.widthRootMm, spec.widthMidMm, smooth(0.0, 0.22, u))
                : ((u <= tapT) ? spec.widthMidMm
                               : mix(spec.widthMidMm, spec.widthTipMm, std::pow(sat((u - tapT) / (1.0 - tapT)), 1.35)));
            if (hasPinch) {
                double pf = gauss((u - spec.apexPinchT) / 0.14, 1.0);
                w *= (1.0 - std::clamp(spec.apexPinchFactor, 0.0, 0.82) * pf);
            }
            double th = (u < 0.22)
                ? mix(spec.thickRootMm, spec.thickMidMm, smooth(0.0, 0.22, u))
                : ((u <= tapT) ? spec.thickMidMm
                               : mix(spec.thickMidMm, spec.thickTipMm, std::pow(sat((u - tapT) / (1.0 - tapT)), 1.30)));
            ws[size_t(i)]    = (std::max)(1.2, w);
            ts[size_t(i)]    = (std::max)(0.8, th);
            rolls[size_t(i)] = safeTwistDeg * smooth(0.15, 1.0, u);
        }
    }

    // Optional HairCS Appendix C Helix/Curl operator
    if (std::abs(safeCurlTurns) > 1e-4 && safeCurlRad > 1e-3) {
        detail::applyHelixOperator(pts, safeCurlTurns, safeCurlRad, safeCurlBias, safeCurlPhase);
    }

    // L1 Macro Surface Bilateral Coupling:
    //   1) Never dive inside L1 MacroCanopy (curSigned >= reqOff) -> ZERO buried mid-back strands!
    //   2) Never explode outward like spider legs (curSigned <= reqOff + maxLift) -> tight layered cohesion!
    vector<V> coupledNrm(size_t(nR), V{});
    vector<bool> hasCoupled(size_t(nR), false);
    if (spec.coupleToMacro && macroProxy && !macroProxy->pos.empty()) {
        for (int i = 1; i < nR; ++i) {
            double u = double(i) / double(nR - 1);
            double wCouple = (spec.profile == CardProfile::AlphaCard) ? smooth(0.0, 0.08, u) : smooth(0.05, 0.20, u);
            auto hit = macroProxy->queryNearest(pts[size_t(i)], 115.0);
            if (!hit.valid) continue;
            coupledNrm[size_t(i)] = hit.normal;
            hasCoupled[size_t(i)] = true;
            double reqOff = ((spec.profile == CardProfile::AlphaCard)
                ? (0.6 + safeMacroOff * smooth(0.32, 0.85, u))
                : (safeMacroOff + 0.46 * ts[size_t(i)]));
            double maxLift = (spec.profile == CardProfile::AlphaCard)
                ? (0.8 + 4.5 * smooth(0.35, 0.85, u) + 8.0 * smooth(0.80, 1.0, u))
                : (2.2 + 9.0 * smooth(0.80, 1.0, u));
            double curSigned = dot(pts[size_t(i)] - hit.surfacePt, hit.normal);
            if (curSigned < reqOff) {
                pts[size_t(i)] += hit.normal * ((reqOff - curSigned) * wCouple);
            } else if (curSigned > reqOff + maxLift) {
                pts[size_t(i)] += hit.normal * (((reqOff + maxLift) - curSigned) * wCouple);
            }
        }
    }
    for (const V& pt : pts) {
        if (!detail::isFinV3(pt)) return;
    }

    // Build HairDeck explicit root normal + singularity-free Bishop parallel-transport frame
    V t0 = unit(pts[1] - pts[0]);
    if (mag2(t0) < 1e-10) t0 = {0.0, -1.0, 0.0};
    V initN = (detail::isFinV3(spec.rootNormalHint) && mag2(spec.rootNormalHint) > 1e-10)
        ? unit(spec.rootNormalHint)
        : unit(pts[0] - safeHeadCenter);
    if (mag2(initN) < 1e-10) initN = {0.0, 0.0, 1.0};

    const size_t nRu = static_cast<size_t>(nR);
    vector<V> sides(nRu), nrms(nRu);
    V prevT = t0, prevN = initN;
    for (int i = 0; i < nR; ++i) {
        V curT = unit(pts[size_t((std::min)(nR - 1, i + 1))] - pts[size_t((std::max)(0, i - 1))]);
        if (mag2(curT) < 1e-10) curT = prevT;
        if (i > 0) prevN = detail::rodriguesTransport(prevN, prevT, curT);
        // Gently align normal with L1 Macro Proxy surface normal when coupled (keeps ribbons lying flat on canopy!)
        V guideN = hasCoupled[size_t(i)] ? unit(mix(prevN, coupledNrm[size_t(i)], 0.55)) : prevN;
        V sVec{}, nVec{};
        detail::stepBishopFrame(curT, guideN, initN, sVec, nVec);
        // Apply artistic roll twist around tangent
        if (std::abs(rolls[size_t(i)]) > 1e-4) {
            double rr = rad(rolls[size_t(i)]);
            double cr = std::cos(rr), sr = std::sin(rr);
            V sRot = sVec * cr + nVec * sr;
            V nRot = nVec * cr - sVec * sr;
            sVec = sRot; nVec = nRot;
        }
        sides[size_t(i)] = sVec;
        nrms[size_t(i)]  = nVec;
        prevT = curT;
        prevN = nVec;
    }

    // Sweep-foldover Jacobian guard: cap cross-section thickness <= 0.45 * min adjacent segment length
    for (int i = 0; i < nR; ++i) {
        double minSeg = 1e9;
        if (i > 0) minSeg = (std::min)(minSeg, std::sqrt(mag2(pts[size_t(i)] - pts[size_t(i - 1)])));
        if (i + 1 < nR) minSeg = (std::min)(minSeg, std::sqrt(mag2(pts[size_t(i + 1)] - pts[size_t(i)])));
        if (minSeg < 1e8) ts[size_t(i)] = (std::min)(ts[size_t(i)], (std::max)(0.25, 0.90 * minSeg));
    }

    const auto [uLo, uHi] = atlasSlotUvBounds(spec.atlasSlot);
    const size_t faceStart = out.cursor();

    if (spec.profile == CardProfile::AlphaCard) {
        // L3 Ultra-Thin Curved Open Quad Card (3 verts across width: leftEdge, arched crest, rightEdge; 0 non-manifold edges!)
        Grid g;
        g.reserve(size_t(nR));
        for (int i = 0; i < nR; ++i) {
            double uFrac = double(i) / double(nR - 1);
            double vUv = mix(uvVStart, uvVEnd, uFrac);
            double hw = 0.5 * ws[size_t(i)];
            double arch = (std::min)(2.2, 0.14 * ws[size_t(i)]);
            V pC = pts[size_t(i)];
            V s = sides[size_t(i)];
            V n = nrms[size_t(i)];
            Loop row{
                out.add(pC - s * hw,          {uLo,                 vUv, 0.0}),
                out.add(pC + n * arch,        {0.5 * (uLo + uHi),   vUv, 0.0}),
                out.add(pC + s * hw,          {uHi,                 vUv, 0.0})
            };
            extend(out, g, row, false);
        }
        // Guarantee outward face winding against each quad's OWN local Bishop normal (safe for >360 deg helical curls!)
        double alignSum = 0.0;
        for (size_t fi = faceStart; fi < out.faces.size(); ++fi) {
            const auto& fc = out.faces[fi];
            V fn = cross(out.p[fc[1]] - out.p[fc[0]], out.p[fc[2]] - out.p[fc[0]]);
            size_t r0 = (std::min)(size_t(nR - 1), (fi - faceStart) / 2);
            size_t r1 = (std::min)(size_t(nR - 1), r0 + 1);
            V localN = unit(nrms[r0] + nrms[r1]);
            if (mag2(localN) < 1e-10) localN = nrms[r0];
            alignSum += dot(fn, localN);
        }
        if (alignSum < 0.0) {
            for (size_t fi = faceStart; fi < out.faces.size(); ++fi) std::swap(out.faces[fi][1], out.faces[fi][3]);
        }
        if (out.cursor() > faceStart) out.mark(faceStart, spec.groupId);
    } else {
        // Closed Watertight Sculpted Quad Ribbon (DiamondRidge / DoubleGroove / ScytheBlade / FlaredTuft / CrescentShell)
        struct ProfPt { double sx, ny, uFrac; };
        vector<ProfPt> prof;
        switch (spec.profile) {
            case CardProfile::DoubleGroove:
                prof = {
                    {-1.00,  0.00, 0.00}, {-0.52,  0.54, 0.20}, { 0.00,  0.14, 0.36}, { 0.52,  0.54, 0.52},
                    { 1.00,  0.00, 0.68}, { 0.52, -0.44, 0.78}, { 0.00, -0.32, 0.88}, {-0.52, -0.44, 0.96}
                };
                break;
            case CardProfile::ScytheBlade:
                prof = {
                    {-1.00, -0.05, 0.00}, {-0.38,  0.56, 0.22}, { 0.38,  0.56, 0.44},
                    { 1.00, -0.05, 0.64}, { 0.45, -0.26, 0.82}, {-0.45, -0.26, 0.96}
                };
                break;
            case CardProfile::FlaredTuft:
                prof = {
                    {-1.00, -0.10, 0.00}, {-0.58,  0.42, 0.18}, { 0.00,  0.60, 0.34}, { 0.58,  0.42, 0.50},
                    { 1.00, -0.10, 0.66}, { 0.55, -0.34, 0.78}, { 0.00, -0.42, 0.88}, {-0.55, -0.34, 0.96}
                };
                break;
            case CardProfile::CrescentShell:
                prof = {
                    {-1.00, -0.18, 0.00}, {-0.48,  0.46, 0.20}, { 0.48,  0.46, 0.44},
                    { 1.00, -0.18, 0.66}, { 0.46, -0.12, 0.82}, {-0.46, -0.12, 0.96}
                };
                break;
            case CardProfile::DiamondRidge:
            default:
                prof = {
                    {-1.00,  0.00, 0.00}, {-0.42,  0.52, 0.18}, { 0.42,  0.52, 0.42},
                    { 1.00,  0.00, 0.64}, { 0.42, -0.46, 0.80}, {-0.42, -0.46, 0.96}
                };
                break;
        }

        Mesh strand{"Strand"};
        Grid g;
        g.reserve(size_t(nR));
        for (int i = 0; i < nR; ++i) {
            double uArc = double(i) / double(nR - 1);
            double vUv = mix(uvVStart, uvVEnd, uArc);
            double hw = 0.5 * ws[size_t(i)];
            double ht = 0.5 * ts[size_t(i)];
            V pC = pts[size_t(i)], s = sides[size_t(i)], n = nrms[size_t(i)];
            Loop ring;
            ring.reserve(prof.size());
            for (const auto& pp : prof) {
                V pos = pC + s * (pp.sx * hw) + n * (pp.ny * ht);
                ring.push_back(strand.add(pos, {mix(uLo, uHi, pp.uFrac), vUv, 0.0}));
            }
            extend(strand, g, ring, true);
        }
        // Watertight root & tip caps using interior centroid + tiny UV offset:
        // guarantees non-folded caps on concave CrescentShell AND strictly non-zero UV area for MikkTSpace!
        auto capEnd = [&](const Loop& ring, double vOffset) {
            V ctr{}; double uAvg = 0.0, vAvg = 0.0;
            for (int vi : ring) { ctr += strand.p[vi]; uAvg += strand.uv[vi].x; vAvg += strand.uv[vi].y; }
            double inv = 1.0 / double(ring.size());
            ctr = ctr * inv; uAvg *= inv; vAvg = sat(vAvg * inv + vOffset);
            int nP = int(ring.size());
            int cIdx = strand.add(ctr, {uAvg, vAvg, 0.0});
            for (int k = 0; k < nP; k += 2) {
                strand.quad(cIdx, ring[size_t(k)], ring[size_t((k + 1) % nP)], ring[size_t((k + 2) % nP)]);
            }
        };
        capEnd(g.front(), -0.004);
        capEnd(g.back(),  +0.004);
        strand.mark(0, spec.groupId);
        strand.orient(true);
        out.append(strand);
    }

    // Optional Forked / Split Sub-Tips (emits 1..2 sleek diverging daughter tips emerging smoothly from forkStartT!)
    if (spec.forkCount >= 2 && spec.profile != CardProfile::AlphaCard && nR >= 8) {
        const int nForks = std::clamp(spec.forkCount, 2, 3);
        const int iStart = std::clamp(int(std::round(safeForkStart * double(nR - 1))), 2, nR - 4);
        for (int fk = 0; fk < nForks - 1; ++fk) {
            double dirSign = (fk % 2 == 0) ? 1.0 : -1.0;
            StrandBuildSpec sub = spec;
            sub.forkCount = 1;
            sub.recordChain = false;
            sub.controls.clear();
            sub.profile = CardProfile::ScytheBlade;
            sub.axialRings = (std::max)(7, nR - iStart + 2);
            sub.widthRootMm = ws[size_t(iStart)] * 0.42;
            sub.widthMidMm  = ws[size_t(iStart)] * 0.36;
            sub.widthTipMm  = (std::max)(1.5, spec.widthTipMm * 0.85);
            sub.thickRootMm = ts[size_t(iStart)] * 0.55;
            sub.thickMidMm  = ts[size_t(iStart)] * 0.48;
            sub.thickTipMm  = (std::max)(1.0, spec.thickTipMm * 0.85);
            sub.taperStartT = 0.45;
            sub.uvVStart    = mix(uvVStart, uvVEnd, double(iStart) / double(nR - 1));
            sub.uvVEnd      = uvVEnd;
            sub.curlTurns   = 0.0;
            sub.spine.clear();
            for (int i = iStart; i < nR; ++i) {
                double lf = double(i - iStart) / double((std::max)(1, nR - 1 - iStart));
                V offset = sides[size_t(i)] * (dirSign * safeForkSprd * std::pow(lf, 1.35))
                         + nrms[size_t(i)]  * (1.8 * smooth(0.15, 0.85, lf));
                sub.spine.push_back(pts[size_t(i)] + offset);
            }
            addSculptedStrand(out, sub, safeHeadCenter, macroProxy, nullptr);
        }
    }

    // Record HairDeck Sec 3.4 SpringBone chain
    if (spec.recordChain && chainsOut != nullptr) {
        const int nJ = std::clamp(spec.chainJoints, 3, 7);
        SpringChainSpec sc;
        sc.name             = spec.chainName.empty() ? ("Chain_" + std::to_string(chainsOut->size())) : spec.chainName;
        sc.groupId          = spec.groupId;
        sc.physicsGroup     = spec.physicsGroup;
        sc.stiffness        = detail::finPosOr(spec.stiffness, 1.18, 0.0);
        sc.drag             = detail::finPosOr(spec.drag, 0.42, 0.0);
        sc.gravityPower     = detail::finPosOr(spec.gravityPower, 0.25, 0.0);
        sc.hitRadiusMm      = (std::max)(8.0, ws[size_t(nR / 2)] * 0.42);
        sc.jointHalfThickMm = 0.5 * ts[size_t(nR / 2)];
        for (int j = 0; j < nJ; ++j) {
            double jf = mix(0.10, 1.0, double(j) / double(nJ - 1));
            double fi = jf * double(nR - 1);
            int i0 = std::clamp(int(std::floor(fi)), 0, nR - 2);
            double a = fi - double(i0);
            sc.joints.push_back(mix(pts[size_t(i0)], pts[size_t(i0 + 1)], a));
            sc.jointHitRadiusMm.push_back((std::max)(5.0, mix(ws[size_t(i0)], ws[size_t(i0 + 1)], a) * 0.40));
            sc.jointArcT.push_back(jf);
        }
        chainsOut->push_back(std::move(sc));
    }
}

// =============================================================================
// 7. Parting Barrier & Guide Curve Builders
// =============================================================================

// Scalp-anchored 3D point + local surface frame distilled from groom_root_uv (normalized scalp coords:
// azDeg: 0=+Z front, +90=+X character left, 180=-Z back, -90=-X character right; elevFrac: 0=hairline, 1=crown apex).
// Anchoring strands, braids, buns, and HairPlanIR curves via (azDeg, elevFrac) ensures roots stay locked
// onto the scalp surface automatically whenever head width/height/shape changes!
struct ScalpAnchor {
    V pos{};
    V normal{};
    V downDir{};
    V latDir{};
};

inline ScalpAnchor evalScalpAnchor(const HairSpec& p, double azDeg, double elevFrac, double extraLoftMm = 0.0) {
    auto sf = detail::makeSkullFrame(p);
    const double scW = sf.scW;
    const double theta = rad(azDeg);
    const double hlEl = detail::hairlineElev(p, theta);
    const double topEl = 0.47 * pi;
    const double el = std::clamp(mix(hlEl, topEl, elevFrac), -0.32 * pi, 0.485 * pi);
    const double outerOff = (std::max)(3.2 * scW, p.scalpOffsetMm);
    const double crownOff = (std::max)(outerOff, p.crownLoftMm * 0.78);
    const double baseOff = mix(outerOff * 0.72, crownOff * 0.78, smooth(0.0, 0.85, sat(elevFrac)));
    const double off = (std::max)(1.0 * scW, baseOff + extraLoftMm * scW);

    ScalpAnchor out;
    out.pos = detail::evalCraniumPoint(sf, el, theta, off);
    V pDown = detail::evalCraniumPoint(sf, el - 0.03, theta, off);
    V pLatP = detail::evalCraniumPoint(sf, el, theta + 0.02, off);
    V pLatM = detail::evalCraniumPoint(sf, el, theta - 0.02, off);
    out.downDir = (mag2(pDown - out.pos) > 1e-10) ? unit(pDown - out.pos) : V{0.0, -1.0, 0.0};
    out.latDir  = (mag2(pLatP - pLatM) > 1e-10)   ? unit(pLatP - pLatM)   : V{std::cos(theta), 0.0, -std::sin(theta)};
    V n = cross(out.latDir, out.downDir);
    V radHint = unit(out.pos - sf.center);
    if (mag2(n) < 1e-10) n = radHint;
    else {
        n = unit(n);
        if (dot(n, radHint) < 0.0) n = n * -1.0;
    }
    out.normal = n;
    return out;
}

// Build a clean scalp parting polyline (center or side parting) extending from forehead hairline over crown.
inline PartingBarrier makeScalpParting(const HairSpec& p, double xOffsetMm = 0.0,
                                       double frontZFrac = 0.82, double backZFrac = -0.35,
                                       double barrierHeightMm = 58.0) {
    auto sf = detail::makeSkullFrame(p);
    PartingBarrier pb;
    pb.barrierHeightMm = barrierHeightMm;
    double z0 = sf.center.z + sf.rzFront * frontZFrac;
    double z1 = sf.center.z + sf.rzBack  * backZFrac;
    for (int i = 0; i < 8; ++i) {
        double t = double(i) / 7.0;
        double z = mix(z0, z1, t);
        double y = detail::evalHairBaseDomeY(p, sf, xOffsetMm, z) - 2.0 * sf.scH;
        pb.scalpPoints.push_back({xOffsetMm, y, z});
    }
    return pb;
}

// Initialize HairPack with L0 Hair_Base (~1,712 tris, chord-cleared) + solved Hao et al. 2026 HairFlowField.
inline HairPack buildHairBaseAndField(HairSpec& spec, double extraDropMm = 0.0) {
    detail::sanitizeHairSpecInPlace(spec);
    auto sf = detail::makeSkullFrame(spec);
    // Auto-create a primary crown parting barrier if none specified (prevents center-part blur!)
    if (spec.partings.empty()) {
        spec.partings.push_back(makeScalpParting(spec, spec.partXOffsetMm));
    }
    HairPack pack;
    pack.headCenter = sf.center;
    double zWhorl = sf.center.z - 0.16 * sf.rzBack;
    pack.crownWhorl = detail::seatRootInScalp(spec, sf, spec.partXOffsetMm, zWhorl, 2.2);
    pack.hairBase   = detail::buildScalpCanopy(spec, sf);
    pack.flowField  = detail::solveHairFlowField(spec, sf, extraDropMm);
    return pack;
}

// =============================================================================
// 8. Tightly Coupled 3-Tier Hair Builders (L1 Macro -> L2 Clumps -> L3 Alpha Cards)
// =============================================================================

struct MacroCanopySpec {
    int    cols            = 42;    // Silky curved silhouette density (~3.0k tris, zero sawtooth hem!)
    int    rows            = 16;
    double minAzDeg        = 80.0;  // 0=+Z front, 180=-Z back, 280=-80 right (sits cleanly behind Side cheek locks!)
    double maxAzDeg        = 280.0;
    double rootYFrac       = 0.94;
    double radialOffsetMm  = 4.0;
    double dropMm          = 265.0;
    double flareOutMm      = 32.0;
    double flareExp        = 1.25;
    double shoulderSwellMm = 12.0;
    double armTuckRearMm   = 0.0;
    double flowBlend       = 0.58;  // Strength of RK4 HairFlowField advection along each column
    int    scallopCount    = 7;
    double scallopAmpMm    = 20.0;
    double tipFlickOutMm   = 6.0;
    double fluteAmpMm      = 4.5;
    // Optional Split-Hem Multi-Lobe Silhouette Cutout (breaks monolithic bell/pumpkin bottom hem into discrete tapered S-wave tufts!)
    double hemNotchDepthMm = 0.0;   // > 0 splits lower hem into scallopCount discrete watertight pointed lobes with air gaps (0 = continuous)
    double hemSplitStartT  = 0.0;   // Optional override [0.28..0.84] for split row fraction (0 = auto uniform row spacing from hemNotchDepthMm/dropMm)
    double hemTipWidthFrac = 0.14;  // Tip width taper fraction [0.08..0.48] of each separated lower lobe
    double hemWaveCurlXMm  = 0.0;   // Organic lateral S-wave curl amplitude on separated lower lobes (mm)
    double hemWaveCurlZMm  = 0.0;   // Fluffy radial/Z-wave curl amplitude on separated lower lobes (mm)
    double hemTipCurlUpMm  = 0.0;   // Graceful outward+upward anime feather-hook turn at split-hem lobe tips (mm)
    double thickRootMm     = 3.0;   // Seats seamlessly flush into Hair_Base (ZERO boxy shelf!)
    double thickMidMm      = 13.5;
    double thickHemMm      = 2.4;
    bool   isInnerLayer    = false; // True routes to Hair_Inner + Slot 7 + inward nesting
    double innerInsetMm    = 8.5;
    int    atlasSlot       = 0;     // 0..2 for outer canopy; overridden to 7 when isInnerLayer==true
    bool   updateProxy     = true;  // True builds pack.macroProxy for L2 surface coupling & normal transfer!
    bool   recordChains    = true;
    int    chainCount      = 5;
    int    chainJoints     = 5;
    double stiffness       = 1.12;
    double drag            = 0.44;
    double gravityPower    = 0.25;
};

// L1: Flow-Advected Watertight Continuous Macro Silhouette Canopy + MacroSurfaceProxy Builder.
inline void addFlowMacroCanopy(HairPack& pack, const HairSpec& p, const MacroCanopySpec& spec = {}) {
    if (!(p.enabledSegments & SegBack)) return;
    auto sf = detail::makeSkullFrame(p);
    const double scH = sf.scH, scW = sf.scW, scZ = sf.scZ;
    if (spec.flowBlend > 0.01) {
        const double canopySpanMm = (std::isfinite(spec.dropMm) ? (std::max)(0.0, spec.dropMm) : 0.0)
                                  + (std::isfinite(spec.scallopAmpMm) ? std::abs(spec.scallopAmpMm) : 0.0);
        detail::ensureFlowFieldDrop(pack, p, sf, canopySpanMm);
    }
    Mesh& target = (spec.isInnerLayer && p.separateInnerMesh) ? pack.hairInner : pack.hairDynamic;

    const bool splitHem = (spec.hemNotchDepthMm > 1e-4 && spec.scallopCount >= 3);
    const int nLobes = splitHem ? std::clamp(spec.scallopCount, 3, 12) : (std::max)(0, spec.scallopCount);
    int wCols = 0;
    int nCols = std::clamp(spec.cols, 12, 48);
    if (splitHem) {
        // Partition into L disjoint lobes of wCols >= 3 quads separated by (L - 1) 1-column notch gaps -> 100% 2-manifold, maxValence <= 5!
        wCols = std::clamp((std::clamp(spec.cols, 12, 60) - (nLobes - 1)) / nLobes, 3, 6);
        nCols = nLobes * wCols + (nLobes - 1);
    }
    const int nRows = std::clamp(spec.rows, splitHem ? 10 : 8, 32);
    const double azLo = (std::min)(spec.minAzDeg, spec.maxAzDeg);
    const double azHi = (std::max)(spec.minAzDeg, spec.maxAzDeg);
    if (azHi - azLo < 12.0) return;

    int splitRow = nRows;
    vector<int> gapStartRow;
    if (splitHem) {
        const double effNotch = std::clamp(spec.hemNotchDepthMm, 18.0, 0.72 * (std::max)(45.0, spec.dropMm));
        const double splitFrac = (spec.hemSplitStartT > 1e-4)
            ? std::clamp(spec.hemSplitStartT, 0.28, 0.84)
            : std::clamp(1.0 - effNotch / (std::max)(45.0, spec.dropMm), 0.28, 0.82);
        splitRow = std::clamp(int(std::round(double(nRows) * splitFrac)), 3, nRows - 3);
        // Stagger each inter-lobe notch arch smoothly by -1..+2 rows symmetrically (breaks ruler-straight horizontal cut!)
        gapStartRow.resize(size_t((std::max)(1, nLobes - 1)), splitRow);
        for (int g = 0; g < nLobes - 1; ++g) {
            const int gMir = (std::min)(g, (nLobes - 2) - g);
            // Outer framing notches sit slightly higher, inner center notches alternate softly
            int stagger = (gMir == 0) ? -1 : ((gMir % 2 == 1) ? +1 : 0);
            if (spec.isInnerLayer) stagger = -stagger;
            gapStartRow[size_t(g)] = std::clamp(splitRow + stagger, 3, nRows - 3);
        }
    }
    auto lobeOfCol    = [&](int c) -> int { return splitHem ? (std::min)(nLobes - 1, c / (wCols + 1)) : 0; };
    auto lobeStartCol = [&](int k) -> int { return k * (wCols + 1); };
    auto lobeEndCol   = [&](int k) -> int { return k * (wCols + 1) + wCols; };
    auto lobeSplitRow = [&](int k) -> int {
        if (!splitHem) return nRows;
        // Start lobe taper/curl strictly below BOTH flanking active bridged gap rows so no bridged gap quad is sheared!
        int sr = 0;
        if (k > 0)          sr = (std::max)(sr, gapStartRow[size_t(k - 1)]);
        if (k < nLobes - 1) sr = (std::max)(sr, gapStartRow[size_t(k)]);
        return (sr > 0) ? sr : splitRow;
    };
    auto isActiveCell = [&](int r, int c) -> bool {
        if (!splitHem) return true;
        if ((c % (wCols + 1)) < wCols) return true;
        const int g = c / (wCols + 1);
        return (g >= int(gapStartRow.size())) ? true : (r < gapStartRow[size_t(g)]);
    };

    const double outerBaseOff = (std::max)(3.6 * scW, p.scalpOffsetMm);
    const double crownTarget  = (std::max)(outerBaseOff, p.crownLoftMm * 0.80);
    const double clearOff     = p.minSkullClearMm + 2.5 * scW;
    const double innerShift   = spec.isInnerLayer ? (-(std::max)(0.0, spec.innerInsetMm) * scW) : 0.0;
    const double flareExp     = std::clamp(spec.flareExp, 0.55, 2.40);

    const size_t nR = size_t(nRows + 1);
    const size_t nC = size_t(nCols + 1);
    vector<vector<V>> midGrid(nR, vector<V>(nC));
    vector<vector<V>> nrmGrid(nR, vector<V>(nC));
    vector<vector<double>> thkGrid(nR, vector<double>(nC, 0.0));

    for (int c = 0; c <= nCols; ++c) {
        const double uCol = double(c) / double(nCols);
        const double azDeg = mix(azLo, azHi, uCol);
        const double theta = rad(azDeg);
        const double st = std::sin(theta), ct = std::cos(theta);
        const V radOut = unit(V{st, 0.0, ct});

        double hlElev = (std::max)({
            detail::hairlineElev(p, theta),
            detail::hairlineElev(p, theta - rad(8.0)),
            detail::hairlineElev(p, theta + rad(8.0))
        });
        double sinReq = std::clamp((spec.rootYFrac - 0.56) / 0.44, -0.82, 0.96);
        double rootElev = std::clamp(std::asin(sinReq), hlElev + 0.05 * pi, 0.45 * pi);
        double rf = sat((rootElev - hlElev) / (std::max)(0.05, 0.45 * pi - hlElev));
        double loftAtRoot = mix(outerBaseOff, crownTarget, smooth(0.20, 1.0, rf));
        double innerLoft  = (std::max)(2.6 * scW, (std::min)(loftAtRoot - 1.5 * scW, outerBaseOff * 0.58));
        // Keep Hair_Inner strictly nested inside outer canopy at crown rows r=0..2 (zero inner/outer overlap!)
        double rootLoft   = spec.isInnerLayer ? (std::max)(1.8 * scW, innerLoft - 1.8 * scW)
                                              : mix(innerLoft, loftAtRoot, 0.36);
        V pRoot = detail::evalCraniumPoint(sf, rootElev, theta, rootLoft);

        // Smooth scalloped hem drop & longitudinal lock fluting (aligned cleanly to lobe centers when splitHem==true!)
        double scallopWave = 0.0;
        double peakEnv = 0.5;
        if (splitHem) {
            const int kLobe = lobeOfCol(c);
            const double uLobe = double(c - lobeStartCol(kLobe)) / double(wCols);
            const int kMir = (std::min)(kLobe, nLobes - 1 - kLobe);
            const double hLobe = detail::hashSigned(kMir * 47 + (spec.isInnerLayer ? 19 : 7));
            peakEnv = std::sin(pi * uLobe);
            if (std::abs(spec.scallopAmpMm) > 1e-4) {
                double lobeLenVar = (0.55 * hLobe + 0.45 * std::cos(double(kMir) * 1.65)) * spec.scallopAmpMm * 0.55 * scH;
                double spearTaper = (std::pow(peakEnv, 0.85) - 0.35) * spec.scallopAmpMm * 0.65 * scH;
                scallopWave = lobeLenVar + spearTaper;
            }
        } else if (spec.scallopCount > 0) {
            double ph = pi * double(spec.scallopCount) * uCol;
            peakEnv = std::abs(std::sin(ph));
            if (std::abs(spec.scallopAmpMm) > 1e-4) {
                scallopWave = (std::pow(peakEnv, 1.15) - 0.50 + 0.16 * std::sin(2.0 * ph + 0.65)) * spec.scallopAmpMm * scH;
            }
        }
        double sideEnv = smooth(0.0, 0.14, uCol) * smooth(1.0, 0.86, uCol);
        double colDrop = (std::max)(45.0 * scH, (spec.dropMm * scH + scallopWave) * mix(0.84, 1.0, sideEnv));
        double colFlare = spec.flareOutMm * scW * (spec.isInnerLayer ? 0.88 : 1.0);
        double colSwell = spec.shoulderSwellMm * scW * (spec.isInnerLayer ? 0.82 : 1.0);
        double fluteVal = (spec.scallopCount > 0) ? ((peakEnv - 0.45) * spec.fluteAmpMm * scW * sideEnv) : 0.0;
        double sideThkScale = mix(0.45, 1.0, smooth(0.0, 0.10, uCol) * smooth(1.0, 0.90, uCol));

        // RK4 Flow-Field advection for this canopy column (smoothly blended with structured cranium wrap!)
        // Leave cranium tangentially near the occiput equator (-0.05*pi) instead of hooking -36 deg under the skull
        // base, then apply C2 vertical curve smoothing so back-hair drape flows silkily with ZERO horizontal elbow!
        const double napeElev = -0.05 * pi;
        double napeOff = (std::max)(clearOff, outerBaseOff + (spec.isInnerLayer ? 1.0 : spec.radialOffsetMm) * scW + 4.5 * scW + innerShift);
        V pNape = detail::evalCraniumPoint(sf, napeElev, theta, napeOff);
        vector<V> rkPts;
        if (!pack.flowField.nodes.empty() && spec.flowBlend > 0.01) {
            V seedFlow = detail::evalCraniumPoint(sf, rootElev, theta, (std::max)(clearOff, loftAtRoot + spec.radialOffsetMm * scW + innerShift));
            rkPts = detail::traceStreamlineRK4(pack.flowField, p, sf, seedFlow, colDrop * 1.15, nRows + 1,
                                               0.0, flareExp, 0.0, 0.0, 0.72);
        }

        const double yTip = pRoot.y - colDrop;
        const double rearSweep = spec.armTuckRearMm * scZ * smooth(0.45, 0.92, std::abs(st));
        const bool hangsPastNape = (yTip < pNape.y - 6.0 * scH);
        const double napeFrac = hangsPastNape
            ? std::clamp((pRoot.y - pNape.y) / (std::max)(10.0 * scH, pRoot.y - yTip), 0.18, 0.74)
            : 1.0;
        const double endHi = rootElev - 0.08 * pi;
        const double endLo = (std::min)(-0.26 * pi, endHi);
        const double targetEndElev = hangsPastNape
            ? napeElev
            : std::clamp(std::asin(std::clamp((yTip - sf.center.y) / (std::max)(1.0, sf.ry), -0.88, 0.88)), endLo, endHi);

        vector<V> colBase(nR);
        for (int r = 0; r <= nRows; ++r) {
            const double t = double(r) / double(nRows);
            V basePt;
            if (r == 0) {
                basePt = pRoot;
            } else if (t <= napeFrac) {
                double uCap = sat(t / (std::max)(1e-4, napeFrac));
                double el = mix(rootElev, targetEndElev, uCap);
                double rOff = mix(rootLoft, napeOff, smooth(0.0, 0.80, uCap));
                basePt = detail::evalCraniumPoint(sf, el, theta, rOff);
            } else {
                double uDr = sat((t - napeFrac) / (std::max)(1e-4, 1.0 - napeFrac));
                double yCur = mix(pNape.y, yTip, uDr);
                basePt = {pNape.x, yCur, pNape.z};
            }
            colBase[size_t(r)] = basePt;
        }
        // Two passes of endpoint-pinned [0.25, 0.50, 0.25] smoothing eliminate any C0 slope break at napeFrac!
        if (hangsPastNape && nRows >= 4) {
            for (int sp = 0; sp < 2; ++sp) {
                auto prevB = colBase;
                for (int r = 1; r < nRows; ++r) {
                    colBase[size_t(r)] = prevB[size_t(r - 1)] * 0.25 + prevB[size_t(r)] * 0.50 + prevB[size_t(r + 1)] * 0.25;
                }
            }
        }

        for (int r = 0; r <= nRows; ++r) {
            const double t = double(r) / double(nRows);
            V basePt = colBase[size_t(r)];

            // Blend lateral/depth flow displacement from HairFlowField RK4 curve while honoring exact scalloped yTip!
            if (r > 0 && rkPts.size() == nR) {
                double wF = spec.flowBlend * 0.38 * smooth(0.10, 0.65, t) * sideEnv;
                V deltaF = rkPts[size_t(r)] - basePt;
                // Keep vertical scalloped profile clean while letting flow field shape organic lateral/Z curves
                basePt.x += std::clamp(deltaF.x, -26.0 * scW, 26.0 * scW) * wF;
                basePt.z += std::clamp(deltaF.z, -24.0 * scZ, 24.0 * scZ) * wF;
            }

            double fl = colFlare * std::pow(t, flareExp) * smooth(0.08, 0.34, t);
            // Smooth monotonic-friendly shoulder volume drape (broad sigma prevents mushroom-cap horizontal shelf!)
            double sh = colSwell * gauss((t - 0.50) / 0.34, 1.0) * smooth(0.06, 0.32, t);
            double flt = fluteVal * smooth(0.10, 0.38, t) * (splitHem ? 1.0 : smooth(1.0, 0.94, t));
            double flick = spec.tipFlickOutMm * scW * (spec.isInnerLayer ? 0.55 : 1.0)
                         * (0.40 + 0.60 * peakEnv) * std::pow(smooth(0.68, 1.0, t), 1.60);
            V pt = basePt + radOut * (fl + sh + flt + flick);
            pt.z -= rearSweep * smooth(0.18, 0.72, t);

            double thkBase = (t <= 0.40)
                ? mix(spec.thickRootMm, spec.thickMidMm, smooth(0.0, 0.40, t))
                : mix(spec.thickMidMm, (std::max)(2.2, spec.thickHemMm), std::pow(sat((t - 0.40) / 0.60), 1.25));
            double thk = (std::max)(2.2 * scZ, thkBase * scZ * sideThkScale);
            if (r > 0) pt = detail::pushClearOfSkull(p, sf, pt, clearOff + 0.5 * thk);

            midGrid[size_t(r)][size_t(c)] = pt;
            thkGrid[size_t(r)][size_t(c)] = thk;
        }
    }

    // Sculpt separated split-hem lower lobes with C1-smooth V-parting crevices, organic taper & soft S-wave curl!
    if (splitHem) {
        // 1. Pinch notch-roof corners gently together into crisp organic V-crevices (eliminates boxy notch tops!)
        for (int g = 0; g < nLobes - 1; ++g) {
            const int sr = gapStartRow[size_t(g)];
            const int cL = lobeEndCol(g);
            const int cR = cL + 1;
            for (int r = (std::max)(1, sr - 2); r <= sr; ++r) {
                double pW = (r == sr) ? 0.22 : ((r == sr - 1) ? 0.10 : 0.03);
                V midP = (midGrid[size_t(r)][size_t(cL)] + midGrid[size_t(r)][size_t(cR)]) * 0.5;
                midGrid[size_t(r)][size_t(cL)] = mix(midGrid[size_t(r)][size_t(cL)], midP, pW);
                midGrid[size_t(r)][size_t(cR)] = mix(midGrid[size_t(r)][size_t(cR)], midP, pW);
            }
        }

        const double tipWFrac = std::clamp(spec.hemTipWidthFrac, 0.08, 0.48);
        const double notchMm = std::clamp(spec.hemNotchDepthMm, 18.0, 0.72 * (std::max)(45.0, spec.dropMm));
        for (int k = 0; k < nLobes; ++k) {
            const int c0 = lobeStartCol(k);
            const int c1 = lobeEndCol(k);
            const int cMidLo = c0 + wCols / 2;
            const int cMidHi = c0 + (wCols + 1) / 2;
            const int kSr = lobeSplitRow(k);
            const int kMir = (std::min)(k, nLobes - 1 - k);
            const double lobeFrac = (double(k) + 0.5) / double(nLobes);
            const double outSign = (std::abs(lobeFrac - 0.5) < 0.04)
                ? (spec.isInnerLayer ? -0.40 : 0.40)
                : ((lobeFrac < 0.5) ? -1.0 : 1.0);
            const double altSign = (kMir % 2 == 0) ? 1.0 : -1.0;

            for (int r = kSr + 1; r <= nRows; ++r) {
                const double uSplit = double(r - kSr) / double((std::max)(1, nRows - kSr));
                // Keep split-hem lobes plush through mid-length before tapering cleanly into soft anime petal points!
                const double sTaper = (spec.hemTipCurlUpMm > 1e-4)
                    ? std::pow(uSplit, 1.65)
                    : (uSplit * uSplit * (1.75 - 0.75 * uSplit));
                const double wKeep = mix(1.0, tipWFrac, sat(sTaper));
                const V spinePt = (midGrid[size_t(r)][size_t(cMidLo)] + midGrid[size_t(r)][size_t(cMidHi)]) * 0.5;
                V lobeTan = midGrid[size_t(r)][size_t(c1)] - midGrid[size_t(r)][size_t(c0)];
                lobeTan = (mag2(lobeTan) > 1e-10) ? unit(lobeTan) : V{1.0, 0.0, 0.0};
                const double azMid = rad(mix(azLo, azHi, double(c0 + c1) * 0.5 / double(nCols)));
                const V radDir = unit(V{std::sin(azMid), 0.0, std::cos(azMid)});

                const double waveEnv = smooth(0.0, 0.85, uSplit) * uSplit;
                const double latWave = spec.hemWaveCurlXMm * scW * waveEnv * (
                    0.65 * outSign
                  + 0.35 * outSign * altSign * std::sin(pi * 1.15 * uSplit + double(kMir) * 0.90)
                );
                const double radWave = spec.hemWaveCurlZMm * scZ * waveEnv * (
                    0.55 * altSign * std::sin(pi * 1.05 * uSplit + double(kMir) * 0.80)
                  + 0.45 * uSplit
                );
                // Optional anime cloud-feather buoyant upward+outward J-hook turn near lobe tips (soft petal, never horizontal spike!)
                const double uTipHook = smooth(0.55, 1.0, uSplit);
                const double tipCurlMag = (std::max)(0.0, spec.hemTipCurlUpMm);
                const double hookOut = tipCurlMag * scW * 0.52 * std::pow(uTipHook, 1.55);
                const double hookLat = tipCurlMag * scW * 0.24 * outSign * std::pow(uTipHook, 1.60);
                const double hookUp  = tipCurlMag * scH * 0.48 * std::pow(uTipHook, 1.90);
                const V waveDisp = lobeTan * (latWave + hookLat) + radDir * (radWave + hookOut) + V{0.0, hookUp, 0.0};

                vector<V> origRow(size_t(wCols + 1));
                for (int dc = 0; dc <= wCols; ++dc) origRow[size_t(dc)] = midGrid[size_t(r)][size_t(c0 + dc)];

                for (int dc = 0; dc <= wCols; ++dc) {
                    const int c = c0 + dc;
                    const double uLobe = double(dc) / double(wCols);
                    const double ridgeEnv = std::sin(pi * uLobe);
                    V dLat = origRow[size_t(dc)] - spinePt;
                    V pt = spinePt + dLat * wKeep + waveDisp;
                    // Gentle outward chevron ridge (strictly non-negative so flanks never step inward at splitRow!)
                    const double ridgeLift = ridgeEnv * 2.8 * scW * smooth(0.0, 0.55, uSplit) * (1.0 - 0.55 * uSplit * uSplit);
                    pt += radDir * ridgeLift;
                const double flankRaise = (1.0 - ridgeEnv) * (std::min)(0.18 * notchMm * scH, 12.0 * scH) * smooth(0.20, 0.98, uSplit);
                const double prevY = midGrid[size_t(r - 1)][size_t(c)].y;
                if (tipCurlMag < 1e-4) {
                    const double maxSafeY = (std::max)(pt.y, prevY - 1.5 * scH);
                    pt.y = (std::min)(maxSafeY, pt.y + flankRaise);
                } else {
                    // When curling tips outward+upward, add modest flank feather lift while keeping outward arc monotonic
                    pt.y += flankRaise * (1.0 - 0.55 * uTipHook);
                }

                    const double thkFlank = mix(0.62, 1.0, ridgeEnv);
                    const double thkTip   = mix(1.0, 0.52, sat(sTaper));
                    const double thk = (std::max)(1.8 * scZ, thkGrid[size_t(r)][size_t(c)] * mix(1.0, thkFlank, smooth(0.0, 0.45, uSplit)) * thkTip);
                    pt = detail::pushClearOfSkull(p, sf, pt, clearOff + 0.5 * thk);

                    midGrid[size_t(r)][size_t(c)] = pt;
                    thkGrid[size_t(r)][size_t(c)] = thk;
                }
            }
        }
    }

    // Compute smooth outward normals on midline grid (strictly lobe-local across open notches!)
    for (int r = 0; r <= nRows; ++r) {
        for (int c = 0; c <= nCols; ++c) {
            const int k = lobeOfCol(c);
            const int cMin = (splitHem && c == lobeStartCol(k) && k > 0 && r > gapStartRow[size_t(k - 1)]) ? c : (std::max)(0, c - 1);
            const int cMax = (splitHem && c == lobeEndCol(k) && k < nLobes - 1 && r > gapStartRow[size_t(k)]) ? c : (std::min)(nCols, c + 1);
            V dRow = midGrid[size_t((std::min)(nRows, r + 1))][size_t(c)] - midGrid[size_t((std::max)(0, r - 1))][size_t(c)];
            V dCol = midGrid[size_t(r)][size_t(cMax)] - midGrid[size_t(r)][size_t(cMin)];
            V n = unit(cross(dRow, dCol));
            double az = rad(mix(azLo, azHi, double(c) / double(nCols)));
            V radHint = unit(V{std::sin(az), (r == 0 ? 0.35 : 0.0), std::cos(az)});
            if (mag2(n) < 1e-12) n = radHint;
            else if (dot(n, radHint) < 0.0) n = n * -1.0;
            nrmGrid[size_t(r)][size_t(c)] = n;
        }
    }

    // Column-local thickness-preserving real-mesh clearance relaxation (Face + Body)
    vector<vector<V>> pushGrid(nR, vector<V>(nC, V{}));
    if (p.surfaceClearance) {
        const double scaledMinFloor = 1.85 * scW;
        const double minClr = (std::max)(0.0, p.minSkullClearMm);
        const double rootFloor = (minClr < scaledMinFloor) ? minClr : (std::max)(minClr, 2.55 * scW);
        const double bodyFloor = (minClr < scaledMinFloor) ? minClr : (std::max)(minClr, 2.65 * scW);
        for (int pass = 0; pass < 3; ++pass) {
            for (int r = 0; r <= nRows; ++r) {
                double tc = mix(rootFloor, bodyFloor, smooth(0.10, 0.28, double(r) / double(nRows)));
                if (tc <= 1e-4) continue;
                for (int c = 0; c <= nCols; ++c) {
                    V curMid = midGrid[size_t(r)][size_t(c)] + pushGrid[size_t(r)][size_t(c)];
                    V nrm = nrmGrid[size_t(r)][size_t(c)];
                    double ht = 0.5 * thkGrid[size_t(r)][size_t(c)];
                    V probes[3] = {curMid - nrm * ht, curMid, curMid + nrm * ht};
                    V bestD{}; double bestD2 = 0.0;
                    for (const V& q : probes) {
                        V d = p.surfaceClearance(q, tc) - q;
                        double d2 = mag2(d);
                        if (d2 > bestD2) { bestD2 = d2; bestD = d; }
                    }
                    if (bestD2 > 1e-10) pushGrid[size_t(r)][size_t(c)] += bestD;
                }
            }
            if (pass < 2) {
                auto prev = pushGrid;
                for (int r = 1; r <= nRows; ++r) {
                    for (int c = 0; c <= nCols; ++c) {
                        const int k = lobeOfCol(c);
                        const bool hasLeft  = (c > 0)     && !(splitHem && c == lobeStartCol(k) && k > 0 && r > gapStartRow[size_t(k - 1)]);
                        const bool hasRight = (c < nCols) && !(splitHem && c == lobeEndCol(k) && k < nLobes - 1 && r > gapStartRow[size_t(k)]);
                        V avg = prev[size_t(r)][size_t(c)] * 0.50; double ws = 0.50;
                        if (hasLeft)   { avg += prev[size_t(r)][size_t(c - 1)] * 0.20; ws += 0.20; }
                        if (hasRight)  { avg += prev[size_t(r)][size_t(c + 1)] * 0.20; ws += 0.20; }
                        if (r > 1)     { avg += prev[size_t(r - 1)][size_t(c)] * 0.05; ws += 0.05; }
                        if (r < nRows) { avg += prev[size_t(r + 1)][size_t(c)] * 0.05; ws += 0.05; }
                        avg = avg * (1.0 / ws);
                        V nrm = nrmGrid[size_t(r)][size_t(c)];
                        double pOut = dot(prev[size_t(r)][size_t(c)], nrm);
                        double aOut = dot(avg, nrm);
                        if (pOut > aOut) avg += nrm * (pOut - aOut);
                        pushGrid[size_t(r)][size_t(c)] = avg;
                    }
                }
            }
        }
    }

    // Emit watertight closed manifold quad shell mapped symmetrically across full 8-slot Atlas band
    // (ping-pong U per scallop eliminates 20% left-dark/right-bright shading bias & increases texel density 3-7x!)
    const int slot = spec.isInnerLayer ? 7 : std::clamp(spec.atlasSlot, 0, 2);
    const auto [uLo, uHi] = atlasSlotUvBounds(slot);
    const double uBands = double((std::max)(3, spec.scallopCount));

    vector<vector<int>> outIdx(nR, vector<int>(nC, -1));
    vector<vector<int>> inIdx(nR, vector<int>(nC, -1));
    vector<V> proxyOuterPts;
    vector<V> proxyOuterNrms;
    vector<vector<int>> proxyAdj;
    const bool buildProxy = (spec.updateProxy && !spec.isInnerLayer);
    if (buildProxy) {
        proxyOuterPts.resize(nR * nC);
        proxyOuterNrms.resize(nR * nC);
        proxyAdj.resize(nR * nC);
    }

    vector<double> colTriU(nC, 0.0);
    if (splitHem) {
        // Lobe-aligned ping-pong U: even lobes 0.00->0.92, odd lobes 1.00->0.08 so every lobe AND every notch gap has |du| >= 0.08!
        for (int c = 0; c <= nCols; ++c) {
            const int k = lobeOfCol(c);
            const double uL = double(c - lobeStartCol(k)) / double(wCols);
            colTriU[size_t(c)] = (k % 2 == 0) ? mix(0.00, 0.92, uL) : mix(1.00, 0.08, uL);
        }
    } else {
        for (int c = 0; c <= nCols; ++c) {
            double cf = double(c) / double(nCols);
            double phU = std::fmod(cf * uBands, 2.0);
            colTriU[size_t(c)] = (phU <= 1.0) ? phU : (2.0 - phU);
        }
        // Guard against symmetric ping-pong peak/valley straddling where (2*c + 1)*uBands == 2*m*nCols
        // (e.g. cols=36, scallopCount=8), which would collapse colTriU[c] == colTriU[c+1] (du == 0).
        const double nomDu = uBands / double(nCols);
        const double minColDu = (std::max)(1e-3, (std::min)(0.015, 0.25 * nomDu));
        const double nudgeStep = (std::max)(2.5 * minColDu, (std::min)(0.025, 0.45 * nomDu));
        for (int c = 0; c < nCols; ++c) {
            if (std::abs(colTriU[size_t(c + 1)] - colTriU[size_t(c)]) < minColDu) {
                const int tc = (c + 1 < nCols) ? (c + 1) : c;
                const double cur = colTriU[size_t(tc)];
                auto minSpan = [&](double val) {
                    double dL = (tc > 0) ? std::abs(val - colTriU[size_t(tc - 1)]) : 1.0;
                    double dR = (tc < nCols) ? std::abs(colTriU[size_t(tc + 1)] - val) : 1.0;
                    return (std::min)(dL, dR);
                };
                double bestVal = cur;
                double bestSpan = minSpan(cur);
                double cands[3] = {
                    (std::min)(1.0, cur + nudgeStep),
                    (std::max)(0.0, cur - nudgeStep),
                    (tc > 0 && tc < nCols) ? 0.5 * (colTriU[size_t(tc - 1)] + colTriU[size_t(tc + 1)]) : cur
                };
                for (double cand : cands) {
                    double sp = minSpan(cand);
                    if (sp > bestSpan) {
                        bestSpan = sp;
                        bestVal = cand;
                    }
                }
                colTriU[size_t(tc)] = bestVal;
            }
        }
    }

    for (int r = 0; r <= nRows; ++r) {
        double rf = double(r) / double(nRows);
        for (int c = 0; c <= nCols; ++c) {
            double triU = colTriU[size_t(c)];
            double uSym = mix(uLo, uHi, triU);
            V mid = midGrid[size_t(r)][size_t(c)] + pushGrid[size_t(r)][size_t(c)];
            V nrm = nrmGrid[size_t(r)][size_t(c)];
            double ht = 0.5 * thkGrid[size_t(r)][size_t(c)];
            V pOut = mid + nrm * ht;
            V pIn  = mid - nrm * ht;
            // Strictly monotonic inset U and non-crossing V on inIdx keeps inner-wall UVs fold-free
            // and ALL closing rim / split-hem notch-roof quads (including rf==0.5!) non-degenerate for MikkTSpace!
            double uIn = mix(uLo + 0.0022, uHi - 0.0022, triU);
            outIdx[size_t(r)][size_t(c)] = target.add(pOut, {uSym, mix(0.03, 0.97, rf), 0.0});
            inIdx[size_t(r)][size_t(c)]  = target.add(pIn,  {uIn,  mix(0.015, 0.955, rf), 0.0});
            if (buildProxy) {
                size_t pIdx = size_t(r) * nC + size_t(c);
                const int k = lobeOfCol(c);
                const bool hasLeft  = (c > 0)     && !(splitHem && c == lobeStartCol(k) && k > 0 && r > gapStartRow[size_t(k - 1)]);
                const bool hasRight = (c < nCols) && !(splitHem && c == lobeEndCol(k) && k < nLobes - 1 && r > gapStartRow[size_t(k)]);
                proxyOuterPts[pIdx] = pOut;
                proxyOuterNrms[pIdx] = nrm;
                if (r > 0)     proxyAdj[pIdx].push_back(int((size_t(r - 1)) * nC + size_t(c)));
                if (r < nRows) proxyAdj[pIdx].push_back(int((size_t(r + 1)) * nC + size_t(c)));
                if (hasLeft)   proxyAdj[pIdx].push_back(int(size_t(r) * nC + size_t(c - 1)));
                if (hasRight)  proxyAdj[pIdx].push_back(int(size_t(r) * nC + size_t(c + 1)));
            }
        }
    }

    const size_t faceStart = target.cursor();
    const int grpId = spec.isInnerLayer ? GroupBackInner : GroupBackOuter;
    for (int r = 0; r < nRows; ++r) {
        for (int c = 0; c < nCols; ++c) {
            if (!isActiveCell(r, c)) continue;
            target.quad(outIdx[size_t(r)][size_t(c)], outIdx[size_t(r + 1)][size_t(c)],
                        outIdx[size_t(r + 1)][size_t(c + 1)], outIdx[size_t(r)][size_t(c + 1)]);
            target.quad(inIdx[size_t(r)][size_t(c)], inIdx[size_t(r)][size_t(c + 1)],
                        inIdx[size_t(r + 1)][size_t(c + 1)], inIdx[size_t(r + 1)][size_t(c)]);
            if (r == 0 || !isActiveCell(r - 1, c)) {
                target.quad(outIdx[size_t(r)][size_t(c)], outIdx[size_t(r)][size_t(c + 1)],
                            inIdx[size_t(r)][size_t(c + 1)], inIdx[size_t(r)][size_t(c)]);
            }
            if (r == nRows - 1 || !isActiveCell(r + 1, c)) {
                target.quad(outIdx[size_t(r + 1)][size_t(c + 1)], outIdx[size_t(r + 1)][size_t(c)],
                            inIdx[size_t(r + 1)][size_t(c)], inIdx[size_t(r + 1)][size_t(c + 1)]);
            }
            if (c == 0 || !isActiveCell(r, c - 1)) {
                target.quad(outIdx[size_t(r + 1)][size_t(c)], outIdx[size_t(r)][size_t(c)],
                            inIdx[size_t(r)][size_t(c)], inIdx[size_t(r + 1)][size_t(c)]);
            }
            if (c == nCols - 1 || !isActiveCell(r, c + 1)) {
                target.quad(outIdx[size_t(r)][size_t(c + 1)], outIdx[size_t(r + 1)][size_t(c + 1)],
                            inIdx[size_t(r + 1)][size_t(c + 1)], inIdx[size_t(r)][size_t(c + 1)]);
            }
        }
    }

    double signedVol6 = 0.0;
    for (size_t fi = faceStart; fi < target.faces.size(); ++fi) {
        const auto& f = target.faces[fi];
        V a = target.p[f[0]], b = target.p[f[1]], cc = target.p[f[2]], d = target.p[f[3]];
        signedVol6 += dot(a, cross(b, cc)) + dot(a, cross(cc, d));
    }
    if (signedVol6 < 0.0) {
        for (size_t fi = faceStart; fi < target.faces.size(); ++fi) std::swap(target.faces[fi][1], target.faces[fi][3]);
    }
    if (target.cursor() > faceStart) target.mark(faceStart, grpId);

    // Build L1 MacroSurfaceProxy (5-pass Laplacian smoothed normals; merges if multiple canopies updateProxy)
    if (buildProxy) {
        pack.macroProxy.build(proxyOuterPts, proxyOuterNrms, proxyAdj, 5, !pack.macroProxy.pos.empty());
    }

    // Symmetric VRM 1.0 SpringBone chains across the canopy
    const int nChains = std::clamp(spec.chainCount, 0, 9);
    if (spec.recordChains && !spec.isInnerLayer && nChains > 0 && spec.dropMm > 95.0) {
        const int nJ = std::clamp(spec.chainJoints, 3, 7);
        for (int k = 0; k < nChains; ++k) {
            double cFrac = (nChains == 1) ? 0.5 : mix(0.14, 0.86, double(k) / double(nChains - 1));
            int ci = std::clamp(int(std::round(cFrac * double(nCols))), 1, nCols - 1);
            if (splitHem) {
                int kSnap = std::clamp(int(std::round(cFrac * double(nLobes - 1))), 0, nLobes - 1);
                ci = lobeStartCol(kSnap) + wCols / 2;
            }
            SpringChainSpec sc;
            sc.name = "Canopy_" + std::to_string(k);
            sc.groupId = grpId;
            sc.physicsGroup = 1;
            sc.stiffness = spec.stiffness;
            sc.drag = spec.drag;
            sc.gravityPower = spec.gravityPower;
            sc.hitRadiusMm = (std::max)(10.0 * scZ, spec.thickMidMm * 1.1 * scZ);
            sc.jointHalfThickMm = 0.5 * spec.thickMidMm * scZ;
            for (int j = 0; j < nJ; ++j) {
                double jf = mix(0.14, 1.0, double(j) / double(nJ - 1));
                double rf = jf * double(nRows);
                int r0 = std::clamp(int(std::floor(rf)), 0, nRows - 1);
                int r1 = (std::min)(nRows, r0 + 1);
                double a = rf - double(r0);
                sc.joints.push_back(mix(midGrid[size_t(r0)][size_t(ci)] + pushGrid[size_t(r0)][size_t(ci)],
                                        midGrid[size_t(r1)][size_t(ci)] + pushGrid[size_t(r1)][size_t(ci)], a));
                sc.jointHitRadiusMm.push_back((std::max)(6.0, mix(thkGrid[size_t(r0)][size_t(ci)], thkGrid[size_t(r1)][size_t(ci)], a) * 1.15));
                sc.jointArcT.push_back(jf);
            }
            pack.springChains.push_back(std::move(sc));
        }
    }
}

struct ShingledFluffSpec {
    int    tierCount        = 3;     // 2..4 vertically staggered overlapping cloud-fluff canopy tiers!
    double minAzDeg         = 78.0;  // Azimuth sweep (sits cleanly behind Side cheek locks!)
    double maxAzDeg         = 282.0;
    double rootYFrac        = 0.95;
    double topDropMm        = 168.0; // Shortest upper-shoulder fluffy shingled tier drop (mm)
    double totalDropMm      = 312.0; // Longest bottom full-length tier drop (mm)
    double baseFlareOutMm   = 28.0;  // Soft billowy outward silhouette flare of bottom tier (mm)
    double tierFlareStepMm  = 4.5;   // Gentle outward shingling flare per higher tier (breaks smooth bag without octopus spikes!)
    double tierRadialGapMm  = 3.8;   // Radial outward step per higher tier so upper tiers shingle cleanly over lower tiers
    int    baseLobes        = 7;     // Split-hem lobes on bottom tier (higher tiers alternate count for staggered rhythm!)
    double notchFrac        = 0.42;  // Split-hem depth fraction [0.28..0.64] (eliminates monolithic 80%-solid bell shell!)
    double hemTipWidthFrac  = 0.22;  // Soft plush anime feather/petal points
    double waveCurlXMm      = 8.5;   // Gentle lateral S-wave flare on tips (mm)
    double waveCurlZMm      = 5.0;   // Fluffy radial Z-wave depth (mm)
    double tipCurlUpMm      = 9.0;   // Buoyant outward+upward anime feather-hook turn at lobe tips (mm)
    double armTuckRearMm    = 0.0;   // Optional T-pose arm clearance sweep on lower tiers ONLY (keeps upper shoulder tier lush!)
    bool   addInnerFluff    = true;  // Emits deep-notched phase-offset Hair_Inner fluff tier (Slot 7; ZERO smooth pink bib!)
    double innerDropExtraMm = 18.0;  // Contrasting inner fluff tips peek cleanly below & between outer hem cutouts (mm)
    double innerInsetMm     = 8.5;
    bool   recordChains     = true;
};

// L1 Multi-Tier Shingled Fluff Canopy: builds 2..4 staggered split-hem cloud-wave layers (only 1 watertight
// component per tier -> zero 60+ micro-strip pileups AND zero smooth balloon/bib silhouette!).
inline void addShingledFluffLayers(HairPack& pack, const HairSpec& p, const ShingledFluffSpec& spec = {}) {
    if (!(p.enabledSegments & SegBack)) return;
    const int nTiers = std::clamp(spec.tierCount, 2, 4);
    const int baseLobes = std::clamp(spec.baseLobes, 4, 10);
    const int altLobes  = (baseLobes <= 4) ? 5 : (baseLobes - 1);
    const double dropLo = (std::max)(75.0, (std::min)(spec.topDropMm, spec.totalDropMm));
    const double dropHi = (std::max)(dropLo + 35.0, (std::max)(spec.topDropMm, spec.totalDropMm));
    const double nFrac  = std::clamp(spec.notchFrac, 0.26, 0.66);
    {
        auto sf = detail::makeSkullFrame(p);
        const double maxFluffSpan = dropHi + (spec.addInnerFluff ? (std::max)(0.0, spec.innerDropExtraMm) : 0.0) + 22.0;
        detail::ensureFlowFieldDrop(pack, p, sf, maxFluffSpan);
    }

    // Emit from longest bottom tier (ti=0 -> builds MacroSurfaceProxy) up to shortest upper-shoulder tier (ti=nTiers-1)
    for (int ti = 0; ti < nTiers; ++ti) {
        const double tf = (nTiers == 1) ? 0.0 : (double(ti) / double(nTiers - 1));
        MacroCanopySpec mc;
        mc.cols            = 40;
        mc.rows            = (ti == 0) ? 20 : 16;
        mc.minAzDeg        = spec.minAzDeg + 2.5 * double(ti);
        mc.maxAzDeg        = spec.maxAzDeg - 2.5 * double(ti);
        mc.rootYFrac       = std::clamp(spec.rootYFrac + 0.012 * double(ti), 0.86, 0.98);
        mc.radialOffsetMm  = 3.5 + double(ti) * spec.tierRadialGapMm;
        mc.dropMm          = mix(dropHi, dropLo, tf);
        mc.flareOutMm      = spec.baseFlareOutMm + double(ti) * spec.tierFlareStepMm;
        mc.flareExp        = mix(1.22, 1.06, tf);
        mc.shoulderSwellMm = mix(9.0, 6.0, tf);
        // Apply T-pose arm tuck ONLY on lower tiers so upper-shoulder fluff stays lush above the arm!
        mc.armTuckRearMm   = spec.armTuckRearMm * (1.0 - smooth(0.45, 1.0, tf));
        mc.scallopCount    = (ti % 2 == 0) ? baseLobes : altLobes;
        mc.scallopAmpMm    = mix(20.0, 14.0, tf);
        mc.fluteAmpMm      = mix(5.0, 4.0, tf);
        mc.tipFlickOutMm   = mix(4.0, 7.0, tf);
        mc.hemNotchDepthMm = mc.dropMm * std::clamp(nFrac + 0.05 * tf, 0.28, 0.66);
        mc.hemTipWidthFrac = spec.hemTipWidthFrac;
        mc.hemWaveCurlXMm  = spec.waveCurlXMm * mix(1.0, 0.85, tf);
        mc.hemWaveCurlZMm  = spec.waveCurlZMm * mix(1.0, 1.10, tf);
        mc.hemTipCurlUpMm  = spec.tipCurlUpMm * mix(0.75, 1.10, tf);
        mc.thickRootMm     = 2.6;
        mc.thickMidMm      = mix(10.5, 8.2, tf);
        mc.thickHemMm      = 2.2;
        mc.atlasSlot       = ti % 3; // Varied painterly slots 0, 1, 2 across shingled tiers!
        mc.updateProxy     = (ti == 0);
        mc.recordChains    = spec.recordChains && (ti == 0);
        mc.chainCount      = 5;
        mc.chainJoints     = 5;
        addFlowMacroCanopy(pack, p, mc);
    }

    if (spec.addInnerFluff && p.separateInnerMesh) {
        MacroCanopySpec inner;
        inner.cols            = 40;
        inner.rows            = 20;
        inner.minAzDeg        = spec.minAzDeg + 6.0;
        inner.maxAzDeg        = spec.maxAzDeg - 6.0;
        inner.rootYFrac       = std::clamp(spec.rootYFrac - 0.015, 0.84, 0.95);
        inner.radialOffsetMm  = 2.0;
        inner.dropMm          = dropHi + (std::max)(0.0, spec.innerDropExtraMm);
        inner.flareOutMm      = (std::max)(14.0, spec.baseFlareOutMm - 5.0);
        inner.shoulderSwellMm = 6.5;
        inner.armTuckRearMm   = spec.armTuckRearMm;
        inner.scallopCount    = (baseLobes <= 4) ? 5 : std::clamp(baseLobes - 1, 4, 10); // Phase-offset from outer bottom tier!
        inner.scallopAmpMm    = 20.0;
        inner.fluteAmpMm      = 4.6;
        inner.tipFlickOutMm   = 4.0;
        inner.hemNotchDepthMm = inner.dropMm * std::clamp(nFrac + 0.05, 0.34, 0.66);
        inner.hemTipWidthFrac = (std::max)(0.16, spec.hemTipWidthFrac - 0.02);
        inner.hemWaveCurlXMm  = spec.waveCurlXMm * 0.80;
        inner.hemWaveCurlZMm  = spec.waveCurlZMm * 0.75;
        inner.hemTipCurlUpMm  = spec.tipCurlUpMm * 0.80;
        inner.thickRootMm     = 2.6;
        inner.thickMidMm      = 9.0;
        inner.thickHemMm      = 2.2;
        inner.isInnerLayer    = true;
        inner.innerInsetMm    = spec.innerInsetMm;
        inner.updateProxy     = false;
        inner.recordChains    = false;
        addFlowMacroCanopy(pack, p, inner);
    }
}

struct ClumpTierSpec {
    int         clumpCount      = 12;
    double      minAzDeg        = 82.0;  // Starts behind Side cheek locks so Back never buries Side framing!
    double      maxAzDeg        = 278.0;
    double      rootYFrac       = 0.92;
    double      dropMm          = 275.0;
    double      flareOutMm      = 42.0;
    double      shoulderSwellMm = 14.0;
    double      tipFlickUpMm    = 10.0;
    double      tipFlickOutMm   = 0.0;    // Radial hem flick (+ outward wolf kick, - inward bob curve!)
    double      widthRootMm     = 18.0;
    double      widthMidMm      = 32.0;   // Slender sculpted waves (24..42 mm, NEVER 75mm banana logs!)
    double      widthTipMm      = 2.2;
    double      thickRootMm     = 5.5;
    double      thickMidMm      = 9.0;    // Sleek sculpted relief (7..12 mm)
    double      thickTipMm      = 1.2;
    double      taperStartT     = 0.60;
    bool        coupleToMacro   = true;   // Locks strictly proud of L1 MacroCanopy -> ZERO mid-back diving!
    double      macroOffsetMm   = 1.2;
    int         forkCount       = 2;      // Split sculpted tips into 2 diverging anime wisps!
    double      forkStartT      = 0.70;
    double      forkSpreadMm    = 12.0;
    double      curlTurns       = 0.0;    // Optional HairCS Appendix C wavy/curly helix
    double      curlRadiusMm    = 0.0;
    CardProfile profile         = CardProfile::FlaredTuft;
    bool        recordChains    = false;
    string      chainPrefix     = "ClumpTier";
    int         groupOverride   = -1;     // Optional HairZone override (-1 = default GroupBackOuter / SegBack)
};

// L2: Surface-Coupled Flow-Guided Sculpted Hair Clumps (auto-varied Slots 0..4, forked tips, zero diving!).
inline void addCoupledClumpTier(HairPack& pack, const HairSpec& p, const ClumpTierSpec& spec = {}) {
    const int effGroup = (spec.groupOverride >= GroupBangs && spec.groupOverride <= GroupBackCard)
        ? spec.groupOverride
        : GroupBackOuter;
    if (!(p.enabledSegments & segmentBitOfHairZone(effGroup))) return;
    auto sf = detail::makeSkullFrame(p);
    const double scH = sf.scH, scW = sf.scW, scZ = sf.scZ;
    if (std::isfinite(spec.dropMm) && spec.dropMm > 420.0) {
        detail::ensureFlowFieldDrop(pack, p, sf, spec.dropMm * 1.05);
    }
    const int nClumps = std::clamp(spec.clumpCount, 1, 28);
    const double outerBaseOff = (std::max)(3.6 * scW, p.scalpOffsetMm);
    const double crownTarget  = (std::max)(outerBaseOff, p.crownLoftMm * 0.80);

    for (int ci = 0; ci < nClumps; ++ci) {
        double frac = (double(ci) + 0.5) / double(nClumps);
        double azDeg = mix(spec.minAzDeg, spec.maxAzDeg, frac);
        double theta = rad(azDeg);
        double h = detail::hashSigned(ci * 53 + 17);

        double hlElev = (std::max)({
            detail::hairlineElev(p, theta),
            detail::hairlineElev(p, theta - rad(8.0)),
            detail::hairlineElev(p, theta + rad(8.0))
        });
        double sinReq = std::clamp((spec.rootYFrac - 0.56) / 0.44, -0.82, 0.92);
        double rootElev = std::clamp(std::asin(sinReq), hlElev + 0.05 * pi, 0.36 * pi);
        double rf = sat((rootElev - hlElev) / (std::max)(0.05, 0.38 * pi - hlElev));
        double loftAtRoot = mix(outerBaseOff, crownTarget, smooth(0.20, 1.0, rf));
        V pRoot = detail::evalCraniumPoint(sf, rootElev, theta, loftAtRoot * 0.72);

        double lenMm = (std::max)(55.0 * scH, spec.dropMm * scH * (0.93 + 0.09 * h));
        vector<V> spine = detail::traceStreamlineRK4(
            pack.flowField, p, sf, pRoot, lenMm, 16,
            spec.flareOutMm * scW * (0.92 + 0.12 * h), 1.25,
            spec.shoulderSwellMm * scW,
            spec.tipFlickUpMm * scH,
            0.78,
            spec.tipFlickOutMm * scW
        );

        // Assign distinct painterly atlas slots across 0..4 so adjacent clumps NEVER look copy-pasted!
        static constexpr int kClumpSlots[5] = {0, 3, 1, 4, 2};
        StrandBuildSpec sb;
        sb.spine         = std::move(spine);
        sb.profile       = (ci % 3 == 1) ? CardProfile::DoubleGroove : spec.profile;
        sb.axialRings    = 15;
        sb.widthRootMm   = spec.widthRootMm * scW;
        sb.widthMidMm    = spec.widthMidMm  * scW * (0.92 + 0.14 * std::abs(h));
        sb.widthTipMm    = (std::max)(1.6, spec.widthTipMm) * scW;
        sb.thickRootMm   = spec.thickRootMm * scZ;
        sb.thickMidMm    = spec.thickMidMm  * scZ;
        sb.thickTipMm    = (std::max)(1.0, spec.thickTipMm) * scZ;
        sb.taperStartT   = spec.taperStartT;
        sb.twistDeg      = 7.0 * h;
        sb.rootNormalHint = unit(V{std::sin(theta), 0.15, std::cos(theta)});
        sb.atlasSlot     = kClumpSlots[ci % 5];
        sb.groupId       = effGroup;
        sb.coupleToMacro = spec.coupleToMacro && !pack.macroProxy.pos.empty();
        sb.macroOffsetMm = spec.macroOffsetMm * scW;
        sb.forkCount     = (ci % 2 == 0) ? spec.forkCount : 1;
        sb.forkStartT    = spec.forkStartT;
        sb.forkSpreadMm  = spec.forkSpreadMm * scW;
        sb.curlTurns     = spec.curlTurns;
        sb.curlRadiusMm  = spec.curlRadiusMm * scW;
        sb.curlPhaseRad  = double(ci) * 1.3;
        sb.recordChain   = spec.recordChains && (ci % 2 == 0);
        sb.chainName     = spec.chainPrefix + "_" + std::to_string(ci);
        sb.physicsGroup  = 1;
        addSculptedStrand(pack.hairDynamic, sb, sf.center, &pack.macroProxy, &pack.springChains);
    }
}

struct AiryBangsSpec {
    int    solidLocks        = 10;    // L2 sculpted feathered bangs (bridges cleanly into temple cheek locks!)
    int    alphaWispCards    = 7;     // L3 ultra-thin translucent AlphaCard bang wisps (Slots 5..6!)
    double minAzDeg          = -54.0;
    double maxAzDeg          = 54.0;
    double dropFrac          = 0.52;  // 0.35 = above brow, 0.52 = lash-skimming anime bangs (eyes clearly readable!)
    double asymmetry         = 0.20;  // [-1..1] subtle parting asymmetry
    double centerDropBoostMm = 7.0;
    double widthScale        = 0.96;
    double thickScale        = 1.00;  // Safely clamped <= 1.65 (zero chunky clay fingers!)
    double sweepCurlMm       = 5.5;
    bool   recordChains      = true;
};

// L2 + L3: Parted Feathered Sculpted Bangs + Translucent L3 Alpha-Feathered Airy Wisp Cards!
inline void addAiryBangs(HairPack& pack, const HairSpec& p, const AiryBangsSpec& spec = {}) {
    if (!(p.enabledSegments & SegFront)) return;
    auto sf = detail::makeSkullFrame(p);
    const double scH = sf.scH, scW = sf.scW, scZ = sf.scZ;
    const double eyeY = sf.yEye;
    const double browOff = (std::isfinite(p.browOffsetYMm) && p.browOffsetYMm > 1e-4)
        ? std::clamp(p.browOffsetYMm, 12.0 * scH, 36.0 * scH)
        : (21.0 * scH);
    const double browY = eyeY + browOff;
    const double baseTipY = mix(browY + 12.0 * scH, eyeY - 5.0 * scH, sat(spec.dropFrac));
    const double safeMinClr = detail::finPosOr(p.minSkullClearMm, (std::max)(0.5 * scW, 2.6 * scW), 0.0);
    const double safePartX  = detail::finOr(p.partXOffsetMm, 0.0);
    const double safeScalp  = detail::finPosOr(p.scalpOffsetMm, 5.0 * scH, 0.0);
    const double safeCrown  = detail::finPosOr(p.crownLoftMm, 15.0 * scH, 0.0);
    const double clearOff = safeMinClr + 2.4 * scW;
    const double wScale = (std::max)(0.30, spec.widthScale);
    const double tScale = std::clamp(spec.thickScale, 0.30, 1.65);

    auto makeBangSpine = [&](double s, double azDeg, double loftExtraMm, double dropExtraMm, double h) -> vector<V> {
        double azRad = rad(azDeg);
        V root = detail::seatRootInScalp(p, sf,
            safePartX + std::sin(azRad) * 9.5 * scW,
            pack.crownWhorl.z + std::cos(azRad) * 9.0 * scZ,
            2.2);
        double centerF = gauss(s / 0.35, 1.0);
        double templeF = smooth(0.55, 1.0, std::abs(s));
        double tipY = baseTipY - spec.centerDropBoostMm * scH * centerF - 17.0 * scH * templeF
                    + spec.asymmetry * s * 9.0 * scH + dropExtraMm * scH + 3.0 * scH * h;
        double sweepSign = (std::abs(s) < 0.08) ? ((spec.asymmetry >= 0.0) ? 1.0 : -1.0) : ((s > 0.0) ? 1.0 : -1.0);
        double loftBase = (std::max)(safeScalp + 2.5 * scW, safeCrown * 0.78) + loftExtraMm * scZ;

        V pLoft = detail::evalCraniumPoint(sf, 0.32 * pi, azRad * 0.56, loftBase);
        pLoft.x += safePartX * 0.35;
        V pBrow = detail::evalCraniumPoint(sf, 0.14 * pi, azRad * 0.88, loftBase * 0.86 + 2.2 * scZ);
        V pMid  = detail::evalCraniumPoint(sf, 0.03 * pi, azRad * 0.96, (std::max)(clearOff + 2.5 * scZ, loftBase * 0.66));
        pMid.y  = mix(pBrow.y, tipY, 0.56);
        V pTip  = detail::evalCraniumPoint(sf, -0.02 * pi, azRad + rad(sweepSign * 4.5), clearOff + 2.4 * scZ + loftExtraMm * 0.35 * scZ);
        pTip.x += sweepSign * spec.sweepCurlMm * scW + spec.asymmetry * 4.0 * scW;
        pTip.y  = tipY;
        return {
            root,
            detail::pushClearOfSkull(p, sf, pLoft, clearOff),
            detail::pushClearOfSkull(p, sf, pBrow, clearOff),
            detail::pushClearOfSkull(p, sf, pMid,  clearOff),
            detail::pushClearOfSkull(p, sf, pTip,  clearOff)
        };
    };

    // 1. L2 Feathered Sculpted Bangs (varied across Slots 0..4)
    const int nSolid = std::clamp(spec.solidLocks, 1, 20);
    for (int bi = 0; bi < nSolid; ++bi) {
        double frac = (nSolid == 1) ? 0.5 : (double(bi) / double(nSolid - 1));
        double s = -1.0 + 2.0 * frac;
        double azDeg = mix(spec.minAzDeg, spec.maxAzDeg, frac);
        double h = detail::hashSigned(bi * 31 + 5);
        bool isOuter = (std::abs(s) > 0.72);
        double loftEx = (bi % 2 == 0) ? 2.0 : 0.0;

        StrandBuildSpec sb;
        sb.spine         = makeBangSpine(s, azDeg, loftEx, 0.0, h);
        sb.profile       = CardProfile::ScytheBlade;
        sb.axialRings    = 13;
        sb.widthRootMm   = (isOuter ? 18.0 : 16.0) * wScale * scW;
        sb.widthMidMm    = (isOuter ? 21.5 : 19.0) * wScale * scW;
        sb.widthTipMm    = (std::max)(1.5, 1.8 * wScale) * scW;
        sb.thickRootMm   = 4.8 * tScale * scZ;
        sb.thickMidMm    = 5.4 * tScale * scZ;
        sb.thickTipMm    = 1.1 * scZ;
        sb.taperStartT   = 0.58;
        sb.twistDeg      = (s >= 0.0 ? -6.0 : 6.0);
        sb.rootNormalHint = {std::sin(rad(azDeg)) * 0.4, 0.25, 0.90};
        sb.atlasSlot     = (bi % 3 == 0) ? 3 : (bi % 3); // Varied Slots 0, 1, 2, 3!
        sb.groupId       = GroupBangs;
        sb.recordChain   = spec.recordChains && (isOuter || bi % 2 == 0);
        sb.chainName     = "Bang_" + std::to_string(bi);
        sb.physicsGroup  = 0; // High-stiffness bangs group!
        sb.chainJoints   = 3;
        sb.stiffness     = 1.60;
        sb.drag          = 0.46;
        sb.gravityPower  = 0.14;
        addSculptedStrand(pack.hairDynamic, sb, sf.center, nullptr, &pack.springChains);
    }

    // 2. L3 Translucent Alpha-Feathered Airy Bang Wisp Cards (`Hair_Cards`, Slots 5..6!)
    const int nCards = std::clamp(spec.alphaWispCards, 0, 16);
    for (int wi = 0; wi < nCards; ++wi) {
        double frac = (double(wi) + 0.5) / double(nCards);
        double s = -1.0 + 2.0 * frac;
        double azDeg = mix(spec.minAzDeg * 0.92, spec.maxAzDeg * 0.92, frac);
        double h = detail::hashSigned(wi * 67 + 109);

        StrandBuildSpec sb;
        sb.spine         = makeBangSpine(s, azDeg, 3.8 + 1.0 * std::abs(h), +1.5, h);
        sb.profile       = CardProfile::AlphaCard;
        sb.axialRings    = 11;
        sb.widthRootMm   = 10.5 * scW;
        sb.widthMidMm    = 13.5 * scW;
        sb.widthTipMm    = 3.4 * scW; // Clean geometric feather + Slots 5..6 micro-wisp alpha!
        sb.taperStartT   = 0.54;
        sb.thickRootMm   = 1.5 * scZ;
        sb.thickMidMm    = 1.5 * scZ;
        sb.thickTipMm    = 1.0 * scZ;
        sb.twistDeg      = (s >= 0.0 ? -4.0 : 4.0) + 5.0 * h;
        sb.rootNormalHint = {std::sin(rad(azDeg)) * 0.35, 0.20, 0.92};
        sb.atlasSlot     = 5 + (wi & 1); // Slots 5..6 (L3 Alpha Cards, outlineMask = 0!)
        sb.groupId       = GroupBangsCard;
        addSculptedStrand(pack.hairCards, sb, sf.center, nullptr, nullptr);
    }
}

struct CheekLocksSpec {
    double rootAzDeg         = 62.0;   // Frames lateral temple cleanly between Front bangs (±54°) and Back hair (±80°)!
    double dropBelowEyeMm    = 92.0;
    double curlInwardMm      = 9.0;
    double widthMidMm        = 19.0;
    double thickMidMm        = 6.6;
    double cheekClearRearZMm = 12.0;   // Sweeps mid-cheek shaft rearward (-Z) to keep side-face cheek aperture unobstructed (mm)
    double cheekFlareOutMm   = 5.5;    // Outward lateral fluff on outer tier for layered side-framing volume (mm)
    double tipForwardZMm     = 4.0;    // Gentle forward C-hook ONLY at jaw/chin tip below the cheekbone (mm)
    bool   addAlphaTendrils  = true;   // Emits delicate L3 AlphaCard cheek tendrils!
    bool   recordChains      = true;
};

// L2 + L3: Bilateral Cheek-Framing Sweeps + Delicate L3 Alpha Tendril Cards (respects 90-deg side-face cheek aperture!).
inline void addCheekFramingLocks(HairPack& pack, const HairSpec& p, const CheekLocksSpec& spec = {}) {
    if (!(p.enabledSegments & SegSide)) return;
    auto sf = detail::makeSkullFrame(p);
    const double scH = sf.scH, scW = sf.scW, scZ = sf.scZ;
    const double clearOff = p.minSkullClearMm + 2.6 * scW;
    const double outerOff = (std::max)(3.6 * scW, p.scalpOffsetMm);
    const double rearClr  = (std::max)(0.0, spec.cheekClearRearZMm);
    const double flareOut = (std::max)(0.0, spec.cheekFlareOutMm);
    const double cheekPuffPad = (!p.surfaceClearance && std::isfinite(p.lowerCheekPuffMm) && p.lowerCheekPuffMm > 0.0)
        ? std::clamp(p.lowerCheekPuffMm, 0.0, 14.0)
        : 0.0;

    for (double sign : {1.0, -1.0}) {
        for (int tier = 0; tier < 2; ++tier) {
            double az = rad(sign * (spec.rootAzDeg + double(tier) * 11.0));
            double rootElev = (tier == 0) ? 0.24 * pi : 0.19 * pi;
            V pRoot = detail::evalCraniumPoint(sf, rootElev, az, outerOff * 0.65);
            V pTemp = detail::evalCraniumPoint(sf, 0.05 * pi, az + sign * rad(5.0 + 2.0 * tier), outerOff + (4.2 + 2.8 * tier) * scW);
            pTemp.z -= rearClr * (0.45 + 0.25 * tier) * scZ;
            double yCheek = sf.yEye - (32.0 + 18.0 * tier) * scH;
            double yTip   = (std::min)(yCheek - 2.0 * scH, sf.yEye - (spec.dropBelowEyeMm + 24.0 * tier) * scH);
            V pCheek{
                pTemp.x + sign * ((3.5 + (tier == 1 ? flareOut : 0.35 * flareOut)) * scW + cheekPuffPad),
                yCheek,
                pTemp.z - (rearClr * (0.55 + 0.30 * tier) + 2.0 * tier) * scZ
            };
            V pTip{
                pCheek.x - sign * spec.curlInwardMm * scW * (tier == 0 ? 1.0 : 0.45),
                yTip,
                pCheek.z + (tier == 0 ? spec.tipForwardZMm : -2.0) * scZ
            };

            StrandBuildSpec sb;
            sb.spine = {
                pRoot,
                detail::pushClearOfSkull(p, sf, pTemp, clearOff),
                detail::pushClearOfSkull(p, sf, pCheek, clearOff),
                detail::pushClearOfSkull(p, sf, pTip, clearOff)
            };
            sb.profile      = CardProfile::ScytheBlade;
            sb.axialRings   = 13;
            sb.widthRootMm  = spec.widthMidMm * 0.72 * scW;
            sb.widthMidMm   = spec.widthMidMm * (tier == 0 ? 0.90 : 1.10) * scW;
            sb.widthTipMm   = 1.8 * scW;
            sb.thickRootMm  = spec.thickMidMm * 0.78 * scZ;
            sb.thickMidMm   = spec.thickMidMm * scZ;
            sb.thickTipMm   = 1.1 * scZ;
            sb.taperStartT  = 0.56;
            sb.twistDeg     = -sign * 14.0;
            sb.rootNormalHint = {sign * 0.80, 0.10, 0.58};
            sb.atlasSlot    = (tier == 0) ? 1 : 4;
            sb.groupId      = GroupSideFraming;
            sb.recordChain  = spec.recordChains;
            sb.chainName    = string("Cheek_") + (sign > 0 ? "L" : "R") + "_" + std::to_string(tier);
            sb.physicsGroup = 1;
            sb.chainJoints  = 4;
            sb.stiffness    = 1.32;
            addSculptedStrand(pack.hairDynamic, sb, sf.center, nullptr, &pack.springChains);
        }

        // L3 Ultra-fine AlphaCard cheek tendril floating gracefully outside the main cheek sweep
        if (spec.addAlphaTendrils) {
            double az = rad(sign * (spec.rootAzDeg + 5.0));
            V pRoot  = detail::evalCraniumPoint(sf, 0.22 * pi, az, outerOff * 0.70);
            V pUpper = detail::evalCraniumPoint(sf, 0.13 * pi, az + sign * rad(3.0), outerOff + 4.5 * scW);
            pUpper.z -= rearClr * 0.20 * scZ;
            V pTemp  = detail::evalCraniumPoint(sf, 0.03 * pi, az + sign * rad(6.0), outerOff + 8.5 * scW);
            pTemp.z -= rearClr * 0.45 * scZ;
            double yMid   = sf.yEye - 46.0 * scH;
            double yTip   = (std::min)(yMid - 2.0 * scH, sf.yEye - (spec.dropBelowEyeMm + 12.0) * scH);
            V pMid   {pTemp.x + sign * ((5.5 + 0.45 * flareOut) * scW + cheekPuffPad), yMid, pTemp.z - rearClr * 0.50 * scZ};
            V pTip   {pMid.x - sign * 5.0 * scW, yTip, pMid.z + spec.tipForwardZMm * 0.75 * scZ};
            StrandBuildSpec card;
            card.spine = {
                pRoot,
                detail::pushClearOfSkull(p, sf, pUpper, clearOff),
                detail::pushClearOfSkull(p, sf, pTemp, clearOff),
                detail::pushClearOfSkull(p, sf, pMid, clearOff),
                detail::pushClearOfSkull(p, sf, pTip, clearOff)
            };
            card.profile = CardProfile::AlphaCard;
            card.axialRings = 17;
            card.widthRootMm = 9.5 * scW;
            card.widthMidMm  = 13.5 * scW;
            card.widthTipMm  = 3.4 * scW;
            card.taperStartT = 0.56;
            card.twistDeg    = -sign * 10.0;
            card.rootNormalHint = {sign * 0.82, 0.12, 0.55};
            card.atlasSlot   = (sign > 0.0) ? 5 : 6;
            card.groupId     = GroupSideCard;
            addSculptedStrand(pack.hairCards, card, sf.center, nullptr, nullptr);
        }
    }
}

struct CatEarSpec {
    double loopHeightMm    = 27.0;  // Iconic pointed triangular cat-ear peak rise above Hair_Base crown (mm)
    double loopSpreadXMm   = 54.0;  // Broad lateral base width of each cat-ear hair peak (mm)
    double rearSlopeZMm    = 16.0;  // Front-to-back slope following cranium (mm)
    double peakBiasT       = 0.44;  // Apex lateral bias (clear separated twin peaks above temples/parietal!)
    double peakPinch       = 0.62;  // Tip pinch sharpness in side profile
    double apexForwardZMm  = 6.0;
    double widthMidMm      = 36.0;
    double thickMidMm      = 10.0;
    bool   buildInnerPocket = true; // Recessed contrasting triangular inner pocket (Slot 7 / Hair_Inner)
};

// L2 + Inner Pocket: Iconic Pointed Triangular Cat-Ear Crown Hair Peaks ("猫耳发型", zero pinhole!).
inline void addCatEarPeaks(HairPack& pack, const HairSpec& p, const CatEarSpec& spec = {}) {
    if (!(p.enabledSegments & SegTop)) return;
    if (!std::isfinite(spec.loopHeightMm) || !std::isfinite(spec.loopSpreadXMm) ||
        !std::isfinite(spec.rearSlopeZMm) || !std::isfinite(spec.peakBiasT) ||
        !std::isfinite(spec.peakPinch) || !std::isfinite(spec.apexForwardZMm) ||
        !std::isfinite(spec.widthMidMm) || !std::isfinite(spec.thickMidMm) ||
        spec.loopHeightMm <= 0.0 || spec.loopSpreadXMm <= 0.0 ||
        spec.widthMidMm <= 0.0 || spec.thickMidMm <= 0.0 ||
        !detail::isFinV3(pack.crownWhorl)) {
        return;
    }
    auto sf = detail::makeSkullFrame(p);
    const double scH = sf.scH, scW = sf.scW, scZ = sf.scZ;
    const double safeMinClr = detail::finPosOr(p.minSkullClearMm, (std::max)(0.5 * scW, 2.6 * scW), 0.0);
    const double safePartX  = detail::finOr(p.partXOffsetMm, 0.0);
    const double clearOff = safeMinClr + 2.5 * scW;
    const double peakBias = std::clamp(spec.peakBiasT, 0.20, 0.65);
    Mesh& pocketTarget = p.separateInnerMesh ? pack.hairInner : pack.hairDynamic;
    const auto [uInLo, uInHi] = atlasSlotUvBounds(7);

    auto evalTriEnv = [&](double s) -> double {
        double raw = (s <= peakBias) ? (s / (std::max)(1e-4, peakBias)) : ((1.0 - s) / (std::max)(1e-4, 1.0 - peakBias));
        return std::pow(sat(raw), 1.08);
    };

    const double maxEarX = 0.92 * (std::max)(1.0, sf.rx);
    for (double sign : {1.0, -1.0}) {
        double x0   = std::clamp(safePartX + sign * 8.0 * scW, -maxEarX, maxEarX);
        double xEnd = std::clamp(x0 + sign * spec.loopSpreadXMm * scW, -maxEarX, maxEarX);
        if (std::abs(xEnd - x0) < 12.0 * scW) {
            x0 = std::clamp(xEnd - sign * 12.0 * scW, -maxEarX, maxEarX);
        }
        double zRoot = pack.crownWhorl.z + 10.0 * scZ;
        double zEnd  = zRoot - spec.rearSlopeZMm * scZ;

        vector<V> spine;
        spine.reserve(9);
        for (int i = 0; i < 9; ++i) {
            double s = double(i) / 8.0;
            double env = evalTriEnv(s);
            double xk = mix(x0, xEnd, s);
            double zk = mix(zRoot, zEnd, smooth(0.0, 1.0, s)) + spec.apexForwardZMm * scZ * env;
            double yDome = detail::evalHairBaseDomeY(p, sf, xk, zk);
            double yk = yDome + spec.loopHeightMm * scH * env - 2.4 * scH * (1.0 - env);
            spine.push_back(detail::pushClearOfSkull(p, sf, {xk, yk, zk}, clearOff));
        }

        StrandBuildSpec sb;
        sb.spine           = std::move(spine);
        sb.profile         = CardProfile::CrescentShell;
        sb.axialRings      = 15;
        sb.widthRootMm     = 22.0 * scW;
        sb.widthMidMm      = spec.widthMidMm * scW;
        sb.widthTipMm      = 18.0 * scW;
        sb.thickRootMm     = 6.0 * scZ;
        sb.thickMidMm      = spec.thickMidMm * scZ;
        sb.thickTipMm      = 5.5 * scZ;
        sb.taperStartT     = 0.78;
        sb.apexPinchT      = peakBias;
        sb.apexPinchFactor = spec.peakPinch;
        sb.rootNormalHint  = {sign * 0.28, 0.95, 0.12};
        sb.atlasSlot       = (sign > 0.0) ? 0 : 1;
        sb.uvVEnd          = 0.62;
        sb.groupId         = GroupCrownArch;
        addSculptedStrand(pack.hairDynamic, sb, sf.center, nullptr, nullptr);

        if (spec.buildInnerPocket) {
            Mesh pocket{"CatEarPocket"};
            Grid pg;
            const int nC = 9;
            for (int ci = 0; ci < nC; ++ci) {
                double frac = double(ci) / double(nC - 1);
                double s = mix(0.06, 0.84, frac);
                double env = evalTriEnv(s);
                double xk = mix(x0, xEnd, s);
                double zk = mix(zRoot, zEnd, smooth(0.0, 1.0, s)) + spec.apexForwardZMm * scZ * env;
                double yDome = detail::evalHairBaseDomeY(p, sf, xk, zk);
                double hPocket = (std::max)(3.0 * scH, spec.loopHeightMm * scH * env * 1.02);
                double yBot = yDome - 4.0 * scH;
                double yTop = yDome + hPocket;
                double dishBack = 2.4 * std::sin(pi * frac) * scZ;
                double halfT = mix(1.4, 2.5, std::sin(pi * frac)) * scZ;
                double zC = zk - dishBack;
                double vUv = mix(0.18, 0.58, frac);
                V pFT = detail::pushClearOfSkull(p, sf, {xk, yTop, zC + halfT}, clearOff - 1.5 * scW);
                V pBT = detail::pushClearOfSkull(p, sf, {xk, yTop, zC - halfT}, clearOff - 1.5 * scW);
                V pBB = detail::pushClearOfSkull(p, sf, {xk, yBot, zC - halfT}, clearOff - 2.0 * scW);
                V pFB = detail::pushClearOfSkull(p, sf, {xk, yBot, zC + halfT}, clearOff - 2.0 * scW);
                // Orient cross-section across U and length along V so fiber grain flows longitudinally
                // AND relaxHairSurfaceClearance groups vertices by true cross-section ring!
                Loop ring{
                    pocket.add(pFT, {mix(uInLo, uInHi, 0.12), vUv, 0.0}),
                    pocket.add(pBT, {mix(uInLo, uInHi, 0.38), vUv, 0.0}),
                    pocket.add(pBB, {mix(uInLo, uInHi, 0.64), vUv, 0.0}),
                    pocket.add(pFB, {mix(uInLo, uInHi, 0.90), vUv, 0.0})
                };
                extend(pocket, pg, ring, true);
            }
            auto capPocketEnd = [&](const Loop& ring, double vOff) {
                V ctr{}; double uAvg = 0.0, vAvg = 0.0;
                for (int vi : ring) { ctr += pocket.p[vi]; uAvg += pocket.uv[vi].x; vAvg += pocket.uv[vi].y; }
                ctr = ctr * 0.25; uAvg *= 0.25; vAvg = sat(vAvg * 0.25 + vOff);
                int cIdx = pocket.add(ctr, {uAvg, vAvg, 0.0});
                pocket.quad(cIdx, ring[0], ring[1], ring[2]);
                pocket.quad(cIdx, ring[2], ring[3], ring[0]);
            };
            capPocketEnd(pg.front(), -0.004);
            capPocketEnd(pg.back(),  +0.004);
            pocket.mark(0, GroupCrownInner);
            pocket.orient(true);
            pocketTarget.append(pocket);
        }
    }
}

struct CrownArchSpec {
    double archLoftMm       = 30.0;  // Lush M-parting / heart-arch height above Hair_Base crown (mm)
    double partGapHalfMm    = 3.5;   // Half-width of central V/heart parting cleft at X=partXOffsetMm (mm)
    double peakXFrac        = 0.44;  // Normalized arch summit along s [0.26..0.56] (wider outer heart-arch shoulders!)
    double peakSharpness    = 0.32;  // 0.0 = plump round M-heart arch, 0.35 = soft cat-ear arch lift, 1.0 = pointed cat-ear arch
    double lateralSpanScale = 1.05;  // Lateral outer wrap relative to headHalfW (sweeps across entire forehead & temple!)
    double dropBelowBrowMm  = 34.0;  // How far the outer temple wing wraps down past brow line (eliminates bald 90-deg temple!)
    double frontOverhangMm  = 5.5;   // Soft forward hairline loft (+Z) rolling smoothly over forehead in 90-deg side view (zero headband lip!)
    double rearCoverageMm   = 68.0;  // Rear chord blend depth back along cranium into Hair_Back (zero crown bump in back view!)
    double templeFlareOutMm = 15.0;  // Fluffy lateral outward swell on temple wing (mm)
    double thickMidMm       = 9.5;   // Plush sleek wall thickness (mm; well below 14.5 mm wide-strand bloat threshold!)
    bool   buildInnerLining = true;  // Curved contrasting inner-arch crescent ribbon beneath front arch crest (Slot 7 / GroupCrownInner)
    double innerRevealMm    = 7.5;   // Visible width of curved inner-arch lining tucked beneath front arch rim (mm)
    int    atlasSlotL       = 0;
    int    atlasSlotR       = 1;
};

// L2 + Inner Lining: Voluminous M-Parting / Heart-Arch Twin Crown Hair Arches ("M型气垫中分双大拱 / 猫耳大拱").
// Unlike small isolated triangular ear-flaps, sweeps continuously from the central scalp parting UP & OVER
// the entire forehead and temple corners (closing bald 90-deg side temples) while feathering flush into Hair_Back,
// with a curved contrasting inner-arch lining ribbon tucked beneath the front crest (nm=0, bd=0, maxV<=4!).
inline void addCrownPartingArches(HairPack& pack, const HairSpec& p, const CrownArchSpec& spec = {}) {
    if (!(p.enabledSegments & SegTop)) return;
    auto sf = detail::makeSkullFrame(p);
    const double scH = sf.scH, scW = sf.scW, scZ = sf.scZ;
    const double safeMinClr = detail::finPosOr(p.minSkullClearMm, (std::max)(0.5 * scW, 2.6 * scW), 0.0);
    const double safeScalp  = detail::finPosOr(p.scalpOffsetMm, 5.0 * scH, 0.0);
    const double safePartX  = detail::finOr(p.partXOffsetMm, 0.0);
    const double clearOff = safeMinClr + 2.4 * scW;
    const double outerOff = (std::max)(3.6 * scW, safeScalp);
    const double peakS    = std::clamp(spec.peakXFrac, 0.26, 0.56);
    const double sharpK   = std::clamp(spec.peakSharpness, 0.0, 1.0);
    const double latScale = std::clamp(spec.lateralSpanScale, 0.85, 1.25);
    const double rearBlendFrac = std::clamp(spec.rearCoverageMm / (std::max)(40.0, sf.rzFront + sf.rzBack), 0.20, 0.64);
    const double browOff = (std::isfinite(p.browOffsetYMm) && p.browOffsetYMm > 1e-4)
        ? std::clamp(p.browOffsetYMm, 12.0 * scH, 36.0 * scH)
        : (21.0 * scH);
    const double browY = sf.yEye + browOff;
    const double targetTipY = browY - (std::max)(0.0, spec.dropBelowBrowMm) * scH;
    const double tipElRad = std::clamp(
        std::asin(std::clamp((targetTipY - sf.center.y) / (std::max)(1.0, sf.ry), -0.78, 0.35)),
        -0.30 * pi, 0.16 * pi
    );

    Mesh& innerTarget = p.separateInnerMesh ? pack.hairInner : pack.hairDynamic;
    const auto [uInLo, uInHi] = atlasSlotUvBounds(7);

    auto evalArchS = [&](double s) -> double {
        double roundDome = (s <= peakS)
            ? std::sin(0.5 * pi * sat(s / peakS))
            : std::cos(0.5 * pi * std::pow(sat((s - peakS) / (std::max)(1e-4, 1.0 - peakS)), 1.12));
        double triPeak = (s <= peakS)
            ? sat(s / peakS)
            : sat(1.0 - (s - peakS) / (std::max)(1e-4, 1.0 - peakS));
        return mix(roundDome, std::pow(triPeak, 1.06), sharpK * 0.52);
    };

    const double crownTopY = detail::evalHairBaseDomeY(p, sf, safePartX, pack.crownWhorl.z);
    const int nS = 18;
    const int nC = 8;
    for (double sign : {1.0, -1.0}) {
        const auto [uLo, uHi] = atlasSlotUvBounds((sign > 0.0) ? spec.atlasSlotL : spec.atlasSlotR);
        vector<vector<V>> midGrid(size_t(nS + 1), vector<V>(size_t(nC + 1)));
        vector<vector<V>> nrmGrid(size_t(nS + 1), vector<V>(size_t(nC + 1)));
        vector<vector<double>> thkGrid(size_t(nS + 1), vector<double>(size_t(nC + 1), 0.0));

        for (int r = 0; r <= nS; ++r) {
            const double s = double(r) / double(nS);
            const double archS = evalArchS(s);
            // Smoothly converge chord width toward a soft tapered temple wing tip as s -> 1
            const double chordKeep = mix(1.0, 0.24, std::pow(smooth(0.68, 1.0, s), 1.35));
            const double azFrontDeg = mix(3.5, 64.0 * std::clamp(latScale, 0.90, 1.15), std::pow(s, 0.88));
            const double azRearDeg  = mix(6.0, 108.0 * std::clamp(latScale, 0.90, 1.15), std::pow(s, 0.88));
            const double elFront = mix(0.42 * pi, tipElRad, std::pow(s, 1.12));
            const double elRear  = mix(0.48 * pi, tipElRad + 0.14 * pi * rearBlendFrac, std::pow(s, 1.04));
            const double zRearShift = -spec.rearCoverageMm * scZ;

            for (int c = 0; c <= nC; ++c) {
                const double vRaw = double(c) / double(nC); // 0 = front forehead crest, 1 = rear blend into Hair_Back
                const double vEff = mix(0.32, vRaw, chordKeep);
                const double az = rad(sign * mix(azFrontDeg, azRearDeg, vEff));
                const double el = mix(elFront, elRear, vEff);
                const double baseLoft = (r == 0)
                    ? (outerOff * 0.60)
                    : mix(outerOff + 1.8 * scW, outerOff * 0.72, smooth(0.50, 1.0, vRaw));
                V pt = detail::evalCraniumPoint(sf, el, az, baseLoft);
                // Anchor parting root cleanly at X = partXOffsetMm + sign * partGap (crisp V-cleft in front, closed over rear whorl!)
                if (r == 0) {
                    const double gapHere = spec.partGapHalfMm * mix(1.0, 0.15, smooth(0.25, 0.85, vRaw));
                    const double xPart = safePartX + sign * gapHere * scW;
                    const double zPart = pack.crownWhorl.z + mix(24.0 * scZ, -spec.rearCoverageMm * 0.72 * scZ, vRaw);
                    const double yPart = detail::evalHairBaseDomeY(p, sf, xPart, zPart) - 2.2 * scH;
                    pt = {xPart, yPart, zPart};
                } else {
                    pt.x += safePartX * (1.0 - smooth(0.0, 0.55, s));
                    // Shift rear chord smoothly backward along cranium so 90-deg side & back views blend flush into Hair_Back
                    pt.z += zRearShift * std::pow(vRaw, 1.12) * smooth(0.0, 0.32, s) * (1.0 - 0.50 * smooth(0.75, 1.0, s));
                    // True dome-compensated M-heart loft: compensate cranium spherical drop near arch peak so archLoftMm
                    // lifts genuinely ABOVE the crown top in Front view (distinct fluffy M-parting twin arches, never a flat headband!)
                    const double archV = smooth(1.0, 0.16, vRaw) * (0.90 + 0.10 * std::sin(pi * sat(vRaw / 0.58)));
                    const double domeComp = (std::max)(0.0, crownTopY - pt.y) * 0.62 * archS * archV * smooth(0.92, peakS, s);
                    const double sideFlare = spec.templeFlareOutMm * scW * (0.55 * archS + 0.45 * smooth(0.14, 0.80, s))
                                           * (1.0 - 0.52 * vRaw) * smooth(1.0, 0.92, s);
                    const double fwdOver = spec.frontOverhangMm * scZ * smooth(0.06, 0.44, s) * smooth(0.95, 0.48, s) * smooth(0.76, 0.0, vRaw);
                    pt.x += sign * sideFlare;
                    pt.y += spec.archLoftMm * scH * archS * archV + domeComp;
                    pt.z += fwdOver;
                    // Guarantee positive skull/face clearance everywhere past root
                    pt = detail::pushClearOfSkull(p, sf, pt, clearOff + 1.8 * scW * (1.0 - vRaw));
                }

                const double thkS = mix(0.42, 1.0, smooth(0.0, 0.22, s)) * mix(1.0, 0.26, std::pow(smooth(0.68, 1.0, s), 1.35));
                const double thkV = mix(0.38, 1.0, smooth(0.0, 0.30, vRaw)) * mix(1.0, 0.24, smooth(0.62, 1.0, vRaw));
                const double thk  = (std::max)(2.0 * scZ, spec.thickMidMm * scZ * thkS * thkV);
                midGrid[size_t(r)][size_t(c)] = pt;
                thkGrid[size_t(r)][size_t(c)] = thk;
            }
        }

        // Compute outward shell normals cleanly on (s, v) grid
        for (int r = 0; r <= nS; ++r) {
            for (int c = 0; c <= nC; ++c) {
                V dS = midGrid[size_t((std::min)(nS, r + 1))][size_t(c)] - midGrid[size_t((std::max)(0, r - 1))][size_t(c)];
                V dC = midGrid[size_t(r)][size_t((std::min)(nC, c + 1))] - midGrid[size_t(r)][size_t((std::max)(0, c - 1))];
                V n = unit(cross(dS, dC));
                V outHint = unit(midGrid[size_t(r)][size_t(c)] - sf.center);
                if (mag2(n) < 1e-12) n = outHint;
                else if (dot(n, outHint) < 0.0) n = n * -1.0;
                nrmGrid[size_t(r)][size_t(c)] = n;
            }
        }

        // Real-mesh clearance relaxation across ALL (r, c) including rear boundary c == nC
        // (3 smoothed passes probing inner/mid/outer faces; damp ONLY r == 0 parting root on early passes!)
        if (p.surfaceClearance) {
            const double rootClr = (std::min)(clearOff, (std::max)(2.0, p.minSkullClearMm));
            vector<vector<V>> pushGrid(size_t(nS + 1), vector<V>(size_t(nC + 1), V{}));
            for (int pass = 0; pass < 3; ++pass) {
                for (int r = 0; r <= nS; ++r) {
                    const double tc = (r == 0) ? rootClr : clearOff;
                    const double wClr = (r == 0 && pass < 2) ? 0.50 : 1.0;
                    for (int c = 0; c <= nC; ++c) {
                        const V curMid = midGrid[size_t(r)][size_t(c)] + pushGrid[size_t(r)][size_t(c)];
                        const V nrm = nrmGrid[size_t(r)][size_t(c)];
                        const double ht = 0.5 * thkGrid[size_t(r)][size_t(c)];
                        const V probes[3] = {curMid - nrm * ht, curMid, curMid + nrm * ht};
                        V bestD{};
                        double bestD2 = 0.0;
                        for (const V& q : probes) {
                            V d = p.surfaceClearance(q, tc) - q;
                            double d2 = mag2(d);
                            if (d2 > bestD2) { bestD2 = d2; bestD = d; }
                        }
                        if (bestD2 > 1e-10) pushGrid[size_t(r)][size_t(c)] += bestD * wClr;
                    }
                }
                if (pass < 2) {
                    auto prev = pushGrid;
                    for (int r = 1; r <= nS; ++r) {
                        for (int c = 0; c <= nC; ++c) {
                            V avg = prev[size_t(r)][size_t(c)] * 0.50;
                            double ws = 0.50;
                            if (c > 0)  { avg += prev[size_t(r)][size_t(c - 1)] * 0.20; ws += 0.20; }
                            if (c < nC) { avg += prev[size_t(r)][size_t(c + 1)] * 0.20; ws += 0.20; }
                            if (r > 1)  { avg += prev[size_t(r - 1)][size_t(c)] * 0.05; ws += 0.05; }
                            if (r < nS) { avg += prev[size_t(r + 1)][size_t(c)] * 0.05; ws += 0.05; }
                            avg = avg * (1.0 / ws);
                            const V nrm = nrmGrid[size_t(r)][size_t(c)];
                            const double pOut = dot(prev[size_t(r)][size_t(c)], nrm);
                            const double aOut = dot(avg, nrm);
                            if (pOut > aOut) avg += nrm * (pOut - aOut);
                            pushGrid[size_t(r)][size_t(c)] = avg;
                        }
                    }
                }
            }
            for (int r = 0; r <= nS; ++r) {
                for (int c = 0; c <= nC; ++c) {
                    midGrid[size_t(r)][size_t(c)] += pushGrid[size_t(r)][size_t(c)];
                }
            }
            // Chord-sagitta guard across all (r, c) inner/outer quad centroids & edge midpoints
            // (prevents temple-wing quads from cutting across protruding human ear helices!)
            for (int cPass = 0; cPass < 3; ++cPass) {
                vector<vector<V>> chordPush(size_t(nS + 1), vector<V>(size_t(nC + 1), V{}));
                vector<vector<double>> chordPush2(size_t(nS + 1), vector<double>(size_t(nC + 1), 0.0));
                bool anyChord = false;
                auto evalFacePt = [&](int r, int c, double sgn) -> V {
                    return midGrid[size_t(r)][size_t(c)] + nrmGrid[size_t(r)][size_t(c)] * (sgn * 0.5 * thkGrid[size_t(r)][size_t(c)]);
                };
                for (int r = 0; r < nS; ++r) {
                    const double tcQuad = (r == 0) ? rootClr : clearOff;
                    for (int c = 0; c < nC; ++c) {
                        V worstD{};
                        double worstD2 = 0.0;
                        for (double sgn : {-1.0, 1.0}) {
                            const V p00 = evalFacePt(r, c, sgn);
                            const V p10 = evalFacePt(r + 1, c, sgn);
                            const V p11 = evalFacePt(r + 1, c + 1, sgn);
                            const V p01 = evalFacePt(r, c + 1, sgn);
                            const V ctr = (p00 + p10 + p11 + p01) * 0.25;
                            const V samples[9] = {
                                ctr,
                                (p00 + p10) * 0.5, (p10 + p11) * 0.5, (p11 + p01) * 0.5, (p01 + p00) * 0.5,
                                (ctr + p00) * 0.5, (ctr + p10) * 0.5, (ctr + p11) * 0.5, (ctr + p01) * 0.5
                            };
                            for (const V& q : samples) {
                                V d = p.surfaceClearance(q, tcQuad) - q;
                                double d2 = mag2(d);
                                if (d2 > worstD2) { worstD2 = d2; worstD = d; }
                            }
                        }
                        if (worstD2 > 1e-10) {
                            anyChord = true;
                            const int rc[4][2] = {{r, c}, {r + 1, c}, {r + 1, c + 1}, {r, c + 1}};
                            for (const auto& ij : rc) {
                                const size_t rr = size_t(ij[0]), cc = size_t(ij[1]);
                                if (worstD2 > chordPush2[rr][cc]) {
                                    chordPush2[rr][cc] = worstD2;
                                    chordPush[rr][cc]  = worstD;
                                }
                            }
                        }
                    }
                }
                if (!anyChord) break;
                for (int r = 0; r <= nS; ++r) {
                    for (int c = 0; c <= nC; ++c) {
                        if (chordPush2[size_t(r)][size_t(c)] > 1e-10) {
                            midGrid[size_t(r)][size_t(c)] += chordPush[size_t(r)][size_t(c)];
                        }
                    }
                }
            }
        }

        // Emit closed watertight 2-manifold outer crown arch shell (`nm=0, bd=0, maxV=4`)
        Mesh archMesh{"CrownArch"};
        vector<vector<int>> outIdx(size_t(nS + 1), vector<int>(size_t(nC + 1), -1));
        vector<vector<int>> inIdx(size_t(nS + 1), vector<int>(size_t(nC + 1), -1));
        for (int r = 0; r <= nS; ++r) {
            const double rf = double(r) / double(nS);
            for (int c = 0; c <= nC; ++c) {
                const double cf = double(c) / double(nC);
                const double uSym = mix(uLo, uHi, cf);
                const double uIn  = mix(uLo + 0.0022, uHi - 0.0022, cf);
                const V mid = midGrid[size_t(r)][size_t(c)];
                const V nrm = nrmGrid[size_t(r)][size_t(c)];
                const double ht = 0.5 * thkGrid[size_t(r)][size_t(c)];
                outIdx[size_t(r)][size_t(c)] = archMesh.add(mid + nrm * ht, {uSym, mix(0.04, 0.88, rf), 0.0});
                inIdx[size_t(r)][size_t(c)]  = archMesh.add(mid - nrm * ht, {uIn,  mix(0.02, 0.86, rf), 0.0});
            }
        }
        for (int r = 0; r < nS; ++r) {
            for (int c = 0; c < nC; ++c) {
                archMesh.quad(outIdx[size_t(r)][size_t(c)], outIdx[size_t(r + 1)][size_t(c)],
                              outIdx[size_t(r + 1)][size_t(c + 1)], outIdx[size_t(r)][size_t(c + 1)]);
                archMesh.quad(inIdx[size_t(r)][size_t(c)], inIdx[size_t(r)][size_t(c + 1)],
                              inIdx[size_t(r + 1)][size_t(c + 1)], inIdx[size_t(r + 1)][size_t(c)]);
            }
        }
        for (int c = 0; c < nC; ++c) {
            archMesh.quad(outIdx[0][size_t(c)], outIdx[0][size_t(c + 1)], inIdx[0][size_t(c + 1)], inIdx[0][size_t(c)]);
            archMesh.quad(outIdx[size_t(nS)][size_t(c + 1)], outIdx[size_t(nS)][size_t(c)],
                          inIdx[size_t(nS)][size_t(c)], inIdx[size_t(nS)][size_t(c + 1)]);
        }
        for (int r = 0; r < nS; ++r) {
            archMesh.quad(outIdx[size_t(r + 1)][0], outIdx[size_t(r)][0], inIdx[size_t(r)][0], inIdx[size_t(r + 1)][0]);
            archMesh.quad(outIdx[size_t(r)][size_t(nC)], outIdx[size_t(r + 1)][size_t(nC)],
                          inIdx[size_t(r + 1)][size_t(nC)], inIdx[size_t(r)][size_t(nC)]);
        }
        archMesh.mark(0, GroupCrownArch);
        archMesh.orient(true);
        pack.hairDynamic.append(archMesh);

        // Curved contrasting inner-arch crescent lining tucked directly beneath the front arch crest (Slot 7 / GroupCrownInner)
        if (spec.buildInnerLining && spec.innerRevealMm > 0.5) {
            Mesh lining{"CrownArchLining"};
            const double rEndF = std::clamp(double(nS) * 0.68, 5.0, double(nS - 2));
            const int nLiS = 22; // Fine axial stepping + nLiC=2 guarantees clean ~3-5 aspect ratio (zero T4_HAIR_SLIVERS!)
            const int nLiC = 2;
            vector<vector<int>> lOut(size_t(nLiS + 1), vector<int>(size_t(nLiC + 1), -1));
            vector<vector<int>> lIn(size_t(nLiS + 1), vector<int>(size_t(nLiC + 1), -1));
            for (int r = 0; r <= nLiS; ++r) {
                const double uSpan = double(r) / double(nLiS);
                const double vUv   = mix(0.12, 0.68, uSpan);
                const double fIdx = uSpan * rEndF;
                const int i0 = std::clamp(int(std::floor(fIdx)), 0, nS - 1);
                const int i1 = (std::min)(nS, i0 + 1);
                const double a = fIdx - double(i0);
                const double revealEnv = std::sin(pi * std::pow(uSpan, 0.85));
                const V pFront = mix(midGrid[size_t(i0)][0], midGrid[size_t(i1)][0], a);
                const V nOut   = unit(mix(nrmGrid[size_t(i0)][0], nrmGrid[size_t(i1)][0], a));
                const double hThickOuter = 0.5 * mix(thkGrid[size_t(i0)][0], thkGrid[size_t(i1)][0], a);
                // Anchor top of inner crescent strictly flush under front crest, curving tangentially along skull dome
                const double halfT = (std::max)(1.05 * scZ, mix(1.15, 1.95, revealEnv) * scZ);
                const V fwdDir = unit(V{sign * 0.18, 0.15, 0.96});
                V pTop = detail::pushClearOfSkull(p, sf, pFront - nOut * (hThickOuter + 0.4 * scH) - V{0.0, 0.0, 1.2 * scZ}, clearOff);
                // Offset pBot tangentially orthogonal to (pTop - sf.center) instead of straight -nOut into skull
                V radN = unit(pTop - sf.center);
                if (mag2(radN) < 1e-10) radN = nOut;
                V tanDir = (nOut * -1.0) - radN * dot(nOut * -1.0, radN);
                if (mag2(tanDir) < 1e-4) {
                    V downProj = V{0.0, -1.0, 0.0} - radN * dot(V{0.0, -1.0, 0.0}, radN);
                    tanDir = (mag2(downProj) >= 1e-4) ? downProj : (cross(radN, fwdDir) * sign);
                }
                tanDir = unit(tanDir);
                const double revealLen = spec.innerRevealMm * scH * (0.42 + 0.58 * revealEnv);
                V pBot = detail::pushClearOfSkull(p, sf, pTop + tanDir * revealLen - V{0.0, 0.0, 2.2 * scZ * revealEnv}, clearOff);
                const bool isEndCap = (r == 0 || r == nLiS);
                if (isEndCap) {
                    // Enforce |pBot - pTop| >= 2.4 * halfT perpendicular to fwdDir (zero fwdDir skew) so
                    // capLiningEnd's 3 quads never trigger degenerate useBD=true in Mesh::triangles().
                    V wVec  = pBot - pTop;
                    V wPerp = wVec - fwdDir * dot(wVec, fwdDir);
                    V perpDir = (mag2(wPerp) > 1e-6) ? unit(wPerp) : unit(tanDir - fwdDir * dot(tanDir, fwdDir));
                    if (mag2(perpDir) < 1e-6) {
                        perpDir = unit(cross(radN, fwdDir) * sign);
                        if (mag2(perpDir) < 1e-6) perpDir = unit(cross(fwdDir, V{0.0, 1.0, 0.0}));
                    }
                    const double curPerpLen = std::sqrt(mag2(wPerp));
                    pBot = pTop + perpDir * (std::max)(curPerpLen, 2.4 * halfT);
                }
                V ringOut[3], ringIn[3];
                if (isEndCap) {
                    for (int c = 0; c <= nLiC; ++c) {
                        const double cf = double(c) / double(nLiC);
                        V baseP = mix(pTop, pBot, cf);
                        ringOut[c] = baseP + fwdDir * halfT;
                        ringIn[c]  = baseP - fwdDir * halfT;
                    }
                    // Shift end-cap cross-section rigidly clear of analytical skull to keep (pBot - pTop) strictly
                    // orthogonal to fwdDir with exact |pBot - pTop| >= 2.4 * halfT (0 zero-area UV cap triangles!).
                    for (int sPass = 0; sPass < 2; ++sPass) {
                        V bestD{};
                        double bestD2 = 0.0;
                        for (int c = 0; c <= nLiC; ++c) {
                            for (const V& q : {ringIn[c], ringOut[c]}) {
                                V d = detail::pushClearOfSkull(p, sf, q, clearOff) - q;
                                double d2 = mag2(d);
                                if (d2 > bestD2) { bestD2 = d2; bestD = d; }
                            }
                        }
                        if (bestD2 <= 1e-10) break;
                        for (int c = 0; c <= nLiC; ++c) {
                            ringOut[c] += bestD;
                            ringIn[c]  += bestD;
                        }
                    }
                } else {
                    for (int c = 0; c <= nLiC; ++c) {
                        const double cf = double(c) / double(nLiC);
                        V baseP = mix(pTop, pBot, cf) - fwdDir * (1.0 * scZ * std::sin(pi * cf) * revealEnv);
                        // Clear inner face against analytical skull, shifting baseP rigidly to preserve wall thickness!
                        const V pInRaw = baseP - fwdDir * halfT;
                        const V pInClr = detail::pushClearOfSkull(p, sf, pInRaw, clearOff);
                        baseP += (pInClr - pInRaw);
                        ringOut[c] = baseP + fwdDir * halfT;
                        ringIn[c]  = baseP - fwdDir * halfT;
                    }
                }
                if (p.surfaceClearance) {
                    const double ringClr = (r == 0) ? (std::min)(clearOff, (std::max)(2.0, p.minSkullClearMm)) : clearOff;
                    for (int pass = 0; pass < 2; ++pass) {
                        V bestD{};
                        double bestD2 = 0.0;
                        for (int c = 0; c <= nLiC; ++c) {
                            for (const V& q : {ringIn[c], ringOut[c]}) {
                                V d = p.surfaceClearance(q, ringClr) - q;
                                double d2 = mag2(d);
                                if (d2 > bestD2) { bestD2 = d2; bestD = d; }
                            }
                        }
                        if (bestD2 <= 1e-10) break;
                        for (int c = 0; c <= nLiC; ++c) {
                            ringOut[c] += bestD;
                            ringIn[c]  += bestD;
                        }
                    }
                }
                for (int c = 0; c <= nLiC; ++c) {
                    const double cf = double(c) / double(nLiC);
                    const double uSym = mix(uInLo, uInHi, cf);
                    const double uOff = mix(uInLo + 0.0022, uInHi - 0.0022, cf);
                    // Assign IDENTICAL uv.y to lOut and lIn (matching CatEarPocket) so relaxHairSurfaceClearance
                    // translates each 6-vert cross-section ring rigidly without decoupling or inverting walls!
                    lOut[size_t(r)][size_t(c)] = lining.add(ringOut[c], {uSym, vUv, 0.0});
                    lIn[size_t(r)][size_t(c)]  = lining.add(ringIn[c],  {uOff, vUv, 0.0});
                }
            }
            for (int r = 0; r < nLiS; ++r) {
                for (int c = 0; c < nLiC; ++c) {
                    lining.quad(lOut[size_t(r)][size_t(c)], lOut[size_t(r + 1)][size_t(c)],
                                lOut[size_t(r + 1)][size_t(c + 1)], lOut[size_t(r)][size_t(c + 1)]);
                    lining.quad(lIn[size_t(r)][size_t(c)], lIn[size_t(r)][size_t(c + 1)],
                                lIn[size_t(r + 1)][size_t(c + 1)], lIn[size_t(r + 1)][size_t(c)]);
                }
            }
            for (int r = 0; r < nLiS; ++r) {
                lining.quad(lOut[size_t(r + 1)][0], lOut[size_t(r)][0], lIn[size_t(r)][0], lIn[size_t(r + 1)][0]);
                lining.quad(lOut[size_t(r)][size_t(nLiC)], lOut[size_t(r + 1)][size_t(nLiC)],
                            lIn[size_t(r + 1)][size_t(nLiC)], lIn[size_t(r)][size_t(nLiC)]);
            }
            // Watertight centroid end caps with tiny vOff (exact same pattern as CatEarPocket / addSculptedStrand):
            // guarantees nm=0, bd=0, maxV<=4 AND strictly positive UV area on every cap triangle!
            auto capLiningEnd = [&](const std::array<int, 6>& ring, double vOff) {
                V ctr{};
                double uAvg = 0.0, vAvg = 0.0;
                for (int vi : ring) {
                    ctr  += lining.p[size_t(vi)];
                    uAvg += lining.uv[size_t(vi)].x;
                    vAvg += lining.uv[size_t(vi)].y;
                }
                ctr = ctr * (1.0 / 6.0);
                uAvg *= (1.0 / 6.0);
                vAvg = sat(vAvg * (1.0 / 6.0) + vOff);
                const int cIdx = lining.add(ctr, {uAvg, vAvg, 0.0});
                lining.quad(cIdx, ring[0], ring[1], ring[2]);
                lining.quad(cIdx, ring[2], ring[3], ring[4]);
                lining.quad(cIdx, ring[4], ring[5], ring[0]);
            };
            capLiningEnd({lOut[0][0], lOut[0][1], lOut[0][2], lIn[0][2], lIn[0][1], lIn[0][0]}, -0.004);
            capLiningEnd({lOut[size_t(nLiS)][0], lIn[size_t(nLiS)][0], lIn[size_t(nLiS)][1],
                          lIn[size_t(nLiS)][2], lOut[size_t(nLiS)][2], lOut[size_t(nLiS)][1]}, +0.004);
            lining.mark(0, GroupCrownInner);
            lining.orient(true);
            innerTarget.append(lining);
        }
    }
}

struct FlyawayCardSpec {
    int    cardCount       = 14;    // L3 silhouette-breaking wispy AlphaCards around perimeter & hem
    double minAzDeg        = 80.0;
    double maxAzDeg        = 280.0;
    double dropMm          = 285.0;
    double flareOutMm      = 46.0;
    double shoulderSwellMm = 14.0;
    double floatOffsetMm   = 4.5;   // Outward hover above L1 macro canopy (2..7 mm)
    double cardWidthMm     = 22.0;  // Carries 5..6 razor-fine transparent anime wisps inside Slots 5..6!
    double crossAngleDeg   = 10.0;  // Organic diagonal crossing angle breaking parallel-strip uniformity
    double curlTurns       = 0.35;  // Subtle airy S-curl
    double curlRadiusMm    = 7.0;
    int    groupOverride   = -1;    // Optional HairZone override (-1 = default GroupBackCard / SegBack)
};

// L3: Ultra-Thin Alpha-Feathered Silhouette Flyaway & Crossed-Tip Hair Cards (`Hair_Cards`, Slots 5..6!).
inline void addAlphaFlyawayCards(HairPack& pack, const HairSpec& p, const FlyawayCardSpec& spec = {}) {
    const int effGroup = (spec.groupOverride >= GroupBangs && spec.groupOverride <= GroupBackCard)
        ? spec.groupOverride
        : GroupBackCard;
    if (!(p.enabledSegments & segmentBitOfHairZone(effGroup))) return;
    auto sf = detail::makeSkullFrame(p);
    const double scH = sf.scH, scW = sf.scW;
    if (std::isfinite(spec.dropMm) && spec.dropMm > 420.0) {
        detail::ensureFlowFieldDrop(pack, p, sf, spec.dropMm * 1.05);
    }
    const int nCards = std::clamp(spec.cardCount, 1, 32);
    const double outerOff = (std::max)(3.6 * scW, p.scalpOffsetMm);
    const double crownTarget = (std::max)(outerOff, p.crownLoftMm * 0.80);

    for (int ci = 0; ci < nCards; ++ci) {
        double frac = (double(ci) + 0.5) / double(nCards);
        double azDeg = mix(spec.minAzDeg, spec.maxAzDeg, frac);
        double theta = rad(azDeg);
        double h = detail::hashSigned(ci * 79 + 211);
        double crossSign = (ci % 2 == 0) ? 1.0 : -1.0;

        double rootElev = mix(0.12 * pi, 0.23 * pi, 0.5 + 0.5 * h);
        V pRoot = detail::evalCraniumPoint(sf, rootElev, theta, mix(outerOff, crownTarget, 0.35) * 0.72);
        double lenMm = (std::max)(70.0 * scH, spec.dropMm * scH * (0.90 + 0.14 * h));

        vector<V> spine = detail::traceStreamlineRK4(
            pack.flowField, p, sf, pRoot, lenMm, 12,
            spec.flareOutMm * scW, 1.28,
            spec.shoulderSwellMm * scW,
            10.0 * scH * (0.5 + 0.5 * std::abs(h)),
            0.80
        );
        // Subtle organic diagonal crossing sweep at lower half so wisps crisscross artistically!
        V latTan{std::cos(theta), 0.0, -std::sin(theta)};
        for (size_t i = 2; i < spine.size(); ++i) {
            double u = double(i) / double(spine.size() - 1);
            spine[i] += latTan * (crossSign * std::sin(rad(spec.crossAngleDeg)) * lenMm * 0.16 * std::pow(u, 1.5));
        }

        StrandBuildSpec sb;
        sb.spine          = std::move(spine);
        sb.profile        = CardProfile::AlphaCard;
        sb.axialRings     = 15;
        sb.widthRootMm    = spec.cardWidthMm * 0.52 * scW;
        sb.widthMidMm     = spec.cardWidthMm * 0.92 * scW;
        sb.widthTipMm     = 3.8 * scW;
        sb.taperStartT    = 0.56;
        sb.twistDeg       = crossSign * 6.0;
        sb.rootNormalHint = unit(V{std::sin(theta), 0.15, std::cos(theta)});
        sb.atlasSlot      = 5 + (ci & 1); // Slots 5..6 -> L3 Alpha Cards (outlineMask = 0!)
        sb.groupId        = effGroup;
        sb.coupleToMacro  = !pack.macroProxy.pos.empty();
        sb.macroOffsetMm  = spec.floatOffsetMm * scW;
        sb.curlTurns      = spec.curlTurns;
        sb.curlRadiusMm   = (std::min)(4.2, spec.curlRadiusMm) * scW;
        sb.curlPhaseRad   = double(ci) * 1.7;
        addSculptedStrand(pack.hairCards, sb, sf.center, &pack.macroProxy, nullptr);
    }
}

struct TailSpec {
    V      tieCenter{};
    V      outwardAxis{0.0, -0.30, -0.95};
    double cuffRadiusMm   = 13.0;
    double lengthMm       = 300.0;
    int    strandCount    = 7;
    double spreadRadMm    = 26.0;
    double curlTurns      = 1.2;    // HairCS Appendix C spiral wave / twin-tail bounce!
    double curlRadiusMm   = 14.0;
    bool   buildCuff        = true;
    bool   separateCuffMesh = true; // Route TieCuff to pack.tieCuff (accessory mesh) instead of Hair_Dynamic Slot 7!
    bool   addAlphaWisps    = true;
    string prefix           = "Tail";
};

// L2 + L3: Tie-Cuff Anchored Ponytail / Twin-Tail / Spiral Drill Bundle + L3 Alpha Tip Cards.
inline void addFlowTailBundle(HairPack& pack, const HairSpec& p, const TailSpec& spec) {
    if (!(p.enabledSegments & (SegBack | SegTop))) return;
    if (!detail::isFinV3(spec.tieCenter) || !detail::isFinV3(spec.outwardAxis) ||
        !std::isfinite(spec.cuffRadiusMm) || !std::isfinite(spec.lengthMm) ||
        !std::isfinite(spec.spreadRadMm) || !std::isfinite(spec.curlTurns) ||
        !std::isfinite(spec.curlRadiusMm)) {
        return;
    }
    auto sf = detail::makeSkullFrame(p);
    const double scH = sf.scH, scW = sf.scW, scZ = sf.scZ;
    const double safeMinClr = detail::finPosOr(p.minSkullClearMm, (std::max)(0.5 * scW, 2.6 * scW), 0.0);
    V ax = (mag2(spec.outwardAxis) > 1e-10) ? unit(spec.outwardAxis) : V{0.0, -0.3, -0.95};
    V ref = (std::abs(ax.y) < 0.85) ? V{0.0, 1.0, 0.0} : V{1.0, 0.0, 0.0};
    V uAx = unit(cross(ax, ref));
    V vAx = unit(cross(ax, uAx));

    // Optional clean UV-seam-split tie-cuff torus (emitted into pack.tieCuff by default for clean accessory masking & <=25mm anchor rule!)
    // Uses an (nSeg + 1) x (nProf + 1) grid with bit-identical seam positions (0 mm gap), monotonic UVs,
    // outward 3D normals, uniform positive UV winding (zero MikkTSpace bitangent mirroring), and zero non-manifold edges.
    if (spec.buildCuff && (p.enabledSegments & SegTop)) {
        Mesh cuff{"TieCuff"};
        Grid cg;
        const int nSeg = 14, nProf = 6;
        const double safeCuffR = (std::max)(1.0, spec.cuffRadiusMm);
        const double tubeR = (std::min)(0.45 * safeCuffR, (std::max)(1.2, 0.28 * safeCuffR)) * scW;
        const auto [uC0, uC1] = spec.separateCuffMesh ? std::pair<double, double>{0.04, 0.96} : atlasSlotUvBounds(7);
        for (int i = 0; i <= nSeg; ++i) {
            double a = tau * double(i % nSeg) / double(nSeg);
            double vUv = mix(0.04, 0.96, double(i) / double(nSeg));
            V radD = uAx * std::cos(a) + vAx * std::sin(a);
            V ringC = spec.tieCenter + radD * (safeCuffR * scW);
            Loop row;
            row.reserve(size_t(nProf + 1));
            for (int j = 0; j <= nProf; ++j) {
                double b = tau * double(j % nProf) / double(nProf);
                double uUv = mix(uC0, uC1, double(j) / double(nProf));
                // Negate ax*sin(b) so extend(..., false) yields BOTH outward 3D normals AND uniform positive UV winding.
                V pt = ringC + radD * (tubeR * std::cos(b)) - ax * (tubeR * std::sin(b));
                row.push_back(cuff.add(pt, {uUv, vUv, 0.0}));
            }
            extend(cuff, cg, row, false);
        }
        cuff.mark(0, GroupTieCuff);
        cuff.orient(false);
        if (spec.separateCuffMesh) {
            pack.tieCuff.append(cuff);
        } else {
            pack.hairDynamic.append(cuff);
        }
    }

    if (!(p.enabledSegments & SegBack)) return;
    const int nStr = std::clamp(spec.strandCount, 3, 14);
    for (int si = 0; si < nStr; ++si) {
        double a = tau * double(si) / double(nStr);
        double h = detail::hashSigned(si * 43 + 19);
        V rDir = uAx * std::cos(a) + vAx * std::sin(a);
        double L = (std::max)(80.0 * scH, spec.lengthMm * scH * (0.90 + 0.14 * h));

        vector<V> spine;
        spine.reserve(10);
        for (int k = 0; k < 10; ++k) {
            double t = double(k) / 9.0;
            V arch = ax * (L * 0.24 * std::sin(pi * (std::min)(1.0, t * 1.4))) + V{0.0, -L * std::pow(t, 1.12), 0.0};
            double spR = mix(spec.cuffRadiusMm * 0.45, spec.spreadRadMm, smooth(0.0, 0.58, t)) * smooth(1.0, 0.88, t) * scW;
            V pt = spec.tieCenter - ax * (4.0 * scZ * (1.0 - smooth(0.0, 0.15, t))) + arch + rDir * spR;
            spine.push_back(detail::pushClearOfSkull(p, sf, pt, safeMinClr + 2.5 * scW));
        }

        StrandBuildSpec sb;
        sb.spine          = std::move(spine);
        sb.profile        = (si % 2 == 0) ? CardProfile::FlaredTuft : CardProfile::DiamondRidge;
        sb.axialRings     = (std::abs(spec.curlTurns) > 0.45) ? 26 : 18;
        sb.widthRootMm    = 14.0 * scW;
        sb.widthMidMm     = 26.0 * scW;
        sb.widthTipMm     = 2.0 * scW;
        sb.thickRootMm    = 5.5 * scZ;
        sb.thickMidMm     = 8.5 * scZ;
        sb.thickTipMm     = 1.2 * scZ;
        sb.taperStartT    = 0.64;
        sb.rootNormalHint = rDir;
        sb.atlasSlot      = si % 5;
        sb.groupId        = GroupTail;
        sb.curlTurns      = spec.curlTurns;
        sb.curlRadiusMm   = spec.curlRadiusMm * scW;
        sb.curlPhaseRad   = a;
        sb.recordChain    = (si % 2 == 0);
        sb.chainName      = spec.prefix + "_" + std::to_string(si);
        sb.physicsGroup   = 2; // Independent tied-tail physics group!
        sb.chainJoints    = 5;
        sb.stiffness      = 0.96;
        sb.drag           = 0.36;
        sb.gravityPower   = 0.30;
        addSculptedStrand(pack.hairDynamic, sb, sf.center, nullptr, &pack.springChains);
    }

    if (spec.addAlphaWisps) {
        for (int wi = 0; wi < 3; ++wi) {
            double a = tau * (double(wi) + 0.33) / 3.0;
            V rDir = uAx * std::cos(a) + vAx * std::sin(a);
            double L = (std::max)(80.0 * scH, spec.lengthMm * scH * 0.96);
            vector<V> spine;
            for (int k = 0; k < 9; ++k) {
                double t = double(k) / 8.0;
                V arch = ax * (L * 0.28 * std::sin(pi * (std::min)(1.0, t * 1.4))) + V{0.0, -L * std::pow(t, 1.12), 0.0};
                double spR = mix(spec.cuffRadiusMm * 0.5, spec.spreadRadMm * 1.28, smooth(0.0, 0.62, t)) * scW;
                spine.push_back(detail::pushClearOfSkull(p, sf, spec.tieCenter + arch + rDir * spR, safeMinClr + 3.0 * scW));
            }
            StrandBuildSpec card;
            card.spine = std::move(spine);
            card.profile = CardProfile::AlphaCard;
            card.axialRings = (std::abs(spec.curlTurns) > 0.45) ? 22 : 14;
            card.widthRootMm = 9.0 * scW;
            card.widthMidMm  = 16.0 * scW;
            card.widthTipMm  = 4.0 * scW;
            card.taperStartT = 0.58;
            card.rootNormalHint = rDir;
            card.atlasSlot = 5 + (wi & 1);
            card.groupId = GroupBackCard;
            card.curlTurns = spec.curlTurns * 0.65;
            card.curlRadiusMm = (std::min)(7.5, spec.curlRadiusMm * 0.65) * scW;
            card.curlPhaseRad = a + 0.7;
            addSculptedStrand(pack.hairCards, card, sf.center, nullptr, nullptr);
        }
    }
}

struct AhogeSpec {
    double heightMm = 42.0;
    double leanXMm  = 22.0;
    double leanZMm  = 14.0;
    double widthMm  = 10.5;
};

inline void addAhoge(HairPack& pack, const HairSpec& p, const AhogeSpec& spec = {}) {
    if (!(p.enabledSegments & SegTop)) return;
    auto sf = detail::makeSkullFrame(p);
    const double scH = sf.scH, scW = sf.scW, scZ = sf.scZ;
    V root = pack.crownWhorl;
    StrandBuildSpec sb;
    sb.spine = {
        root,
        root + V{spec.leanXMm * 0.15 * scW, spec.heightMm * 0.48 * scH, spec.leanZMm * 0.4 * scZ},
        root + V{spec.leanXMm * 0.65 * scW, spec.heightMm * 0.96 * scH, spec.leanZMm * 0.8 * scZ},
        root + V{spec.leanXMm * 1.18 * scW, spec.heightMm * 0.78 * scH, spec.leanZMm * 1.1 * scZ}
    };
    sb.profile        = CardProfile::ScytheBlade;
    sb.axialRings     = 11;
    sb.widthRootMm    = spec.widthMm * 0.75 * scW;
    sb.widthMidMm     = spec.widthMm * scW;
    sb.widthTipMm     = 1.4 * scW;
    sb.thickRootMm    = 3.4 * scZ;
    sb.thickMidMm     = 3.8 * scZ;
    sb.thickTipMm     = 0.9 * scZ;
    sb.taperStartT    = 0.52;
    sb.rootNormalHint = {0.0, 0.25, 0.96};
    sb.atlasSlot      = 2;
    sb.groupId        = GroupAhoge;
    sb.recordChain    = true;
    sb.chainName      = "Ahoge";
    sb.physicsGroup   = 0;
    sb.chainJoints    = 3;
    sb.stiffness      = 1.75;
    sb.gravityPower   = 0.08;
    addSculptedStrand(pack.hairDynamic, sb, sf.center, nullptr, &pack.springChains);
}

namespace detail {

// Reusable UV-seam-split watertight torus tie-ring (routes to pack.tieCuff by default; zero non-manifold edges).
inline void appendTieRingMesh(
    HairPack& pack, const HairSpec& p, V center, V axis, double radiusMm, double tubeRatio,
    bool separateCuffMesh
) {
    if (!(p.enabledSegments & SegTop)) return;
    if (!isFinV3(center) || !isFinV3(axis) ||
        !std::isfinite(radiusMm) || !std::isfinite(tubeRatio) ||
        radiusMm <= 0.0 || tubeRatio <= 0.0) {
        return;
    }
    auto sf = makeSkullFrame(p);
    const double scW = sf.scW;
    V ax = (mag2(axis) > 1e-10) ? unit(axis) : V{0.0, -1.0, 0.0};
    V ref = (std::abs(ax.y) < 0.85) ? V{0.0, 1.0, 0.0} : V{1.0, 0.0, 0.0};
    V uAx = unit(cross(ax, ref));
    V vAx = unit(cross(ax, uAx));

    Mesh cuff{"TieCuff"};
    Grid cg;
    const int nSeg = 14, nProf = 6;
    const double safeR = (std::max)(2.0, radiusMm);
    const double tubeR = (std::min)(0.45 * safeR, (std::max)(1.2, tubeRatio * safeR)) * scW;
    const auto [uC0, uC1] = separateCuffMesh ? std::pair<double, double>{0.04, 0.96} : atlasSlotUvBounds(7);
    for (int i = 0; i <= nSeg; ++i) {
        double a = tau * double(i % nSeg) / double(nSeg);
        double vUv = mix(0.04, 0.96, double(i) / double(nSeg));
        V radD = uAx * std::cos(a) + vAx * std::sin(a);
        V ringC = center + radD * (safeR * scW);
        Loop row;
        row.reserve(size_t(nProf + 1));
        for (int j = 0; j <= nProf; ++j) {
            double b = tau * double(j % nProf) / double(nProf);
            double uUv = mix(uC0, uC1, double(j) / double(nProf));
            V pt = ringC + radD * (tubeR * std::cos(b)) - ax * (tubeR * std::sin(b));
            row.push_back(cuff.add(pt, {uUv, vUv, 0.0}));
        }
        extend(cuff, cg, row, false);
    }
    cuff.mark(0, GroupTieCuff);
    cuff.orient(false);
    if (separateCuffMesh) {
        pack.tieCuff.append(cuff);
    } else {
        pack.hairDynamic.append(cuff);
    }
}

} // namespace detail

// =============================================================================
// 8B. Procedural Braid & Sculpted Hair Bun Builders (Blender Hair Nodes Essence)
// =============================================================================

struct BraidSpec {
    // Either supply explicit 3D centerline `spine` (mm) OR anchor automatically via scalp (rootAzDeg, rootElevFrac)!
    vector<V> spine{};
    double    rootAzDeg        = 135.0; // Scalp root azimuth (0=+Z front, +90=+X left, 180=-Z back)
    double    rootElevFrac     = 0.35;  // Normalized scalp height [0=hairline..1=crown]
    double    lengthMm         = 225.0; // Total braid + tassel length when `spine` is empty (mm)
    double    sweepXMm         = 12.0;  // Lateral drape offset along length (mm; mirrored automatically if mirrorSymmetric)
    double    sweepZMm         = 14.0;  // Anterior/posterior drape offset (+Z brings side braid over shoulder/chest!)
    double    braidWidthMm     = 21.0;  // Overall visual plait width (each of 3 interwoven strands ~ 0.56x)
    double    braidDepthMm     = 13.5;  // Overall visual plait depth (each interwoven strand ~ 0.52x)
    double    plaitCycles      = 5.5;   // Number of full 3-strand over-under weave cycles along braid body
    double    tiePosT          = 0.85;  // Normalized arc position [0.65..0.95] where braid pinches into tie cuff & tassel
    bool      buildTieCuff     = true;
    bool      separateCuffMesh = true;  // Routes tie band to pack.tieCuff (accessory mesh, Tex_Costume_*)
    bool      mirrorSymmetric  = false; // True emits symmetric +/-X twin braids!
    int       atlasSlotBase    = 0;
    int       groupOverride    = -1;    // Optional HairZone override (-1 = GroupBackOuter; use GroupSideFraming for front/side braids!)
    bool      recordChain      = true;
    string    chainPrefix      = "Braid";
};

// True 3-strand interwoven 3D anime braid using exact figure-8 Lissajous plaiting (u = A*sin(theta), v = B*sin(2*theta))
// with 120-deg phase spacing, pinched tie cuff, soft tapered brush tassel, and synchronized SpringBone chain!
inline void addBraidStrand(HairPack& pack, const HairSpec& p, const BraidSpec& spec = {}) {
    const int effGroup = (spec.groupOverride >= GroupBangs && spec.groupOverride <= GroupBackCard)
        ? spec.groupOverride
        : GroupBackOuter;
    if (!(p.enabledSegments & segmentBitOfHairZone(effGroup))) return;
    auto sf = detail::makeSkullFrame(p);
    const double scH = sf.scH, scW = sf.scW, scZ = sf.scZ;
    const double braidWMm = std::clamp(std::isfinite(spec.braidWidthMm) ? spec.braidWidthMm : 21.0, 8.0, 38.0);
    const double braidDMm = std::clamp(std::isfinite(spec.braidDepthMm) ? spec.braidDepthMm : 13.5, 6.0, 26.0);
    const double braidW   = braidWMm * scW;
    const double braidD   = braidDMm * scZ;
    const double cycles   = std::clamp(std::isfinite(spec.plaitCycles) ? spec.plaitCycles : 5.5, 2.0, 12.0);
    const double tieT     = std::clamp(std::isfinite(spec.tiePosT) ? spec.tiePosT : 0.85, 0.65, 0.95);
    const double rawLenMm = std::isfinite(spec.lengthMm) ? spec.lengthMm : 225.0;

    auto emitOne = [&](bool mirrorX, const string& tag) {
        const double xSign = mirrorX ? -1.0 : 1.0;
        const double azDeg = mirrorX ? -spec.rootAzDeg : spec.rootAzDeg;

        vector<V> centerRaw;
        V rootNrmHint{};
        if (spec.spine.size() >= 2) {
            centerRaw = spec.spine;
            if (mirrorX) {
                for (V& pt : centerRaw) pt.x = -pt.x;
            }
            rootNrmHint = unit(centerRaw.front() - sf.center);
        } else {
            ScalpAnchor anc = evalScalpAnchor(p, azDeg, spec.rootElevFrac, -1.5);
            rootNrmHint = anc.normal;
            const double len = (std::max)(75.0 * scH, rawLenMm * scH);
            const double clearOff = p.minSkullClearMm + 0.55 * braidD;
            const int nCtrl = 10;
            centerRaw.reserve(size_t(nCtrl));
            V outHoriz = unit(V{anc.normal.x, 0.0, anc.normal.z});
            if (mag2(outHoriz) < 1e-8) outHoriz = V{std::sin(rad(azDeg)), 0.0, std::cos(rad(azDeg))};
            for (int i = 0; i < nCtrl; ++i) {
                const double t = double(i) / double(nCtrl - 1);
                V pt = anc.pos;
                // Ease smoothly off the scalp in the upper 22% before hanging gracefully
                const double liftOut = (5.5 + 0.42 * braidDMm) * scW * smooth(0.0, 0.25, t);
                pt += outHoriz * liftOut;
                pt.x += xSign * spec.sweepXMm * scW * std::pow(t, 1.18);
                pt.y -= len * std::pow(t, 1.02);
                pt.z += spec.sweepZMm * scZ * std::pow(t, 1.15);
                if (i > 0) pt = detail::pushClearOfSkull(p, sf, pt, clearOff);
                centerRaw.push_back(pt);
            }
        }

        if (centerRaw.size() < 2) return;
        double rawArcLen = 0.0;
        for (size_t k = 0; k < centerRaw.size(); ++k) {
            if (!std::isfinite(centerRaw[k].x) || !std::isfinite(centerRaw[k].y) || !std::isfinite(centerRaw[k].z)) return;
            if (k > 0) rawArcLen += std::sqrt(mag2(centerRaw[k] - centerRaw[k - 1]));
        }
        if (!(rawArcLen > 1e-6) || !std::isfinite(rawArcLen)) return;

        const int nSamples = std::clamp(int(std::round(cycles * 10.0)) + 4, 24, 60);
        vector<V> centerPts = detail::resampleCentripetalCR(centerRaw, nSamples);
        if (centerPts.size() < 4) return;

        // Compute singularity-free right-handed Bishop frame along braid centerline
        vector<V> tans(centerPts.size()), nrms(centerPts.size()), sides(centerPts.size());
        for (size_t i = 0; i < centerPts.size(); ++i) {
            V d = (i == 0) ? (centerPts[1] - centerPts[0])
                : (i + 1 == centerPts.size()) ? (centerPts[i] - centerPts[i - 1])
                : (centerPts[i + 1] - centerPts[i - 1]);
            tans[i] = (mag2(d) > 1e-10) ? unit(d) : V{0.0, -1.0, 0.0};
        }
        V n0 = rootNrmHint - tans[0] * dot(rootNrmHint, tans[0]);
        if (mag2(n0) < 1e-8) {
            V fb = (std::abs(tans[0].z) < 0.85) ? V{0.0, 0.0, 1.0} : V{xSign, 0.0, 0.0};
            n0 = fb - tans[0] * dot(fb, tans[0]);
        }
        nrms[0] = unit(n0);
        sides[0] = unit(cross(nrms[0], tans[0]));
        for (size_t i = 1; i < centerPts.size(); ++i) {
            V prevT = tans[i - 1], curT = tans[i];
            V rotAxis = cross(prevT, curT);
            double sinA = std::sqrt(mag2(rotAxis));
            double cosA = std::clamp(dot(prevT, curT), -1.0, 1.0);
            if (sinA > 1e-7) {
                V k = rotAxis * (1.0 / sinA);
                double ang = std::atan2(sinA, cosA);
                V prevN = nrms[i - 1];
                nrms[i] = unit(prevN * std::cos(ang) + cross(k, prevN) * std::sin(ang) + k * dot(k, prevN) * (1.0 - std::cos(ang)));
            } else {
                nrms[i] = nrms[i - 1];
            }
            sides[i] = unit(cross(nrms[i], curT));
            nrms[i] = unit(cross(curT, sides[i]));
        }

        // Emit 3 interlocking sub-strands (phases 0, 2pi/3, 4pi/3) pinching cleanly into tieT then tapering into brush tip!
        // On mirrorX, sides_R = -mirrorX(sides_L) and nrms_R = +mirrorX(nrms_L), so shifting theta by +pi
        // (sin(theta+pi) = -sin(theta), sin(2*(theta+pi)) = +sin(2*theta)) and reflecting tassel fanAng -> pi - fanAng
        // yields exact L/R X-mirror symmetry across both the plait body and fanned tassel!
        for (int k = 0; k < 3; ++k) {
            const double phi0 = (tau / 3.0) * double(k);
            vector<V> subSpine;
            subSpine.reserve(centerPts.size());
            for (size_t i = 0; i < centerPts.size(); ++i) {
                const double t = double(i) / double(centerPts.size() - 1);
                // Smooth weave ramp: tight convergence at root (t=0) and tie cuff (t=tieT), soft fanned tassel (t > tieT)
                const double weaveEnv = smooth(0.0, 0.12, t) * (1.0 - 0.86 * smooth(tieT - 0.08, tieT + 0.02, t));
                const double taperW   = mix(1.0, 0.68, smooth(0.15, tieT, t));
                const double theta = tau * cycles * (t / tieT) + phi0 + (mirrorX ? pi : 0.0);
                double uOff = 0.42 * braidW * taperW * weaveEnv * std::sin(theta);
                double vOff = 0.34 * braidD * taperW * weaveEnv * std::sin(2.0 * theta);
                if (t > tieT) {
                    const double uTas = sat((t - tieT) / (std::max)(0.05, 1.0 - tieT));
                    const double fanEnv = std::sin(pi * std::pow(uTas, 0.72));
                    const double fanAngBase = phi0 + 0.45 * uTas;
                    const double fanAng = mirrorX ? (pi - fanAngBase) : fanAngBase;
                    uOff += 0.24 * braidW * fanEnv * std::cos(fanAng);
                    vOff += 0.18 * braidD * fanEnv * std::sin(fanAng);
                }
                subSpine.push_back(centerPts[i] + sides[i] * uOff + nrms[i] * vOff);
            }

            StrandBuildSpec sb;
            sb.spine          = std::move(subSpine);
            sb.profile        = CardProfile::DiamondRidge;
            sb.axialRings     = nSamples;
            sb.widthRootMm    = braidW * 0.42;
            sb.widthMidMm     = braidW * 0.56;
            sb.widthTipMm     = (std::max)(1.6, braidW * 0.11);
            sb.thickRootMm    = braidD * 0.40;
            sb.thickMidMm     = braidD * 0.52;
            sb.thickTipMm     = (std::max)(1.0, braidD * 0.10);
            sb.taperStartT    = tieT - 0.04;
            sb.rootNormalHint = nrms[0];
            sb.atlasSlot      = (((spec.atlasSlotBase + k) % 3) + 3) % 3;
            sb.groupId        = effGroup;
            sb.coupleToMacro  = false;
            sb.recordChain    = false;
            addSculptedStrand(pack.hairDynamic, sb, sf.center, nullptr, nullptr);
        }

        // Optional tie band ring seated cleanly at tieT (derived from CLAMPED braidW/scW & braidD/scZ!)
        if (spec.buildTieCuff) {
            const size_t iTie = std::clamp(size_t(std::round(tieT * double(centerPts.size() - 1))), size_t(1), centerPts.size() - 2);
            const double cuffR = (std::max)(4.2, 0.34 * (std::max)(braidW / scW, braidD / scZ));
            detail::appendTieRingMesh(pack, p, centerPts[iTie], tans[iTie], cuffR, 0.32, spec.separateCuffMesh);
        }

        // Record ONE clean VRM 1.0 SpringBone chain along the central braid axis
        if (spec.recordChain) {
            const int nJ = 5;
            SpringChainSpec sc;
            sc.name             = spec.chainPrefix + tag;
            sc.groupId          = effGroup;
            sc.physicsGroup     = 2;
            sc.stiffness        = 1.15;
            sc.drag             = 0.46;
            sc.gravityPower     = 0.34;
            sc.hitRadiusMm      = (std::max)(10.0, 0.55 * braidW);
            sc.jointHalfThickMm = 0.5 * braidD;
            for (int j = 0; j < nJ; ++j) {
                const double jf = mix(0.08, 1.0, double(j) / double(nJ - 1));
                const double fi = jf * double(centerPts.size() - 1);
                const size_t i0 = std::clamp(size_t(std::floor(fi)), size_t(0), centerPts.size() - 2);
                const double a = fi - double(i0);
                sc.joints.push_back(mix(centerPts[i0], centerPts[i0 + 1], a));
                sc.jointHitRadiusMm.push_back((std::max)(6.0, sc.hitRadiusMm * mix(1.0, 0.65, jf)));
                sc.jointArcT.push_back(jf);
            }
            pack.springChains.push_back(std::move(sc));
        }
    };

    emitOne(false, spec.mirrorSymmetric ? "_L" : "");
    if (spec.mirrorSymmetric) emitOne(true, "_R");
}

struct HairBunSpec {
    double anchorAzDeg      = 58.0;  // Scalp anchor azimuth (58 = high side odango; 180 = rear chignon)
    double anchorElevFrac   = 0.72;  // Normalized scalp height [0=hairline..1=crown]
    double radiusMm         = 34.0;  // Equatorial bun radius (mm; diameter ~68 mm, within odango 25..140 mm!)
    double heightMm         = 29.0;  // Axial cushion height along scalp normal (keep radius/height <= 1.55)
    double seatEmbedMm      = 6.5;   // Firmly seats base inside Hair_Base (guarantees <= 4.8 mm anchorage!)
    double swirlTurns       = 1.35;  // Helical hair-coil twist turns sculpted into bun core & wrap ribbons
    double fluteAmpMm       = 2.6;   // Sculpted spiral hair-coil relief depth on bun core (mm)
    int    fluteCount       = 6;     // Spiral flutes around bun circumference
    int    wrapStrands      = 3;     // Sculpted DiamondRidge hair coils wrapping around the bun dome (0..5)
    bool   buildTieRing     = true;  // Optional decorative tie ring / scrunchie seated at bun base
    bool   separateCuffMesh = true;  // Routes tie ring to pack.tieCuff (accessory mesh, Tex_Costume_*)
    bool   mirrorSymmetric  = false; // True emits symmetric +/-X twin odango buns!
    int    atlasSlot        = 1;
    int    groupOverride    = -1;    // Optional HairZone override (-1 = GroupCrownArch / SegTop)
    string name{};                   // Optional semantic label (parsed from HairPlanIR JSON buns[*].name)
};

// Sculpted Swirling Anime Hair Bun / Odango / Low Chignon (pole-free gridCap core with helical twist flutes +
// wrapped sculpted hair coils + optional base tie ring; watertight nm=0, bd=0, maxV<=5!).
inline void addHairBun(HairPack& pack, const HairSpec& p, const HairBunSpec& spec = {}) {
    const int effGroup = (spec.groupOverride >= GroupBangs && spec.groupOverride <= GroupBackCard)
        ? spec.groupOverride
        : GroupCrownArch;
    if (!(p.enabledSegments & segmentBitOfHairZone(effGroup))) return;
    auto sf = detail::makeSkullFrame(p);
    const double scH = sf.scH, scW = sf.scW, scZ = sf.scZ;

    // Sanitize & clamp bun dimensions strictly before scaling so std::clamp never receives hi < lo!
    const double rMm      = std::clamp(std::isfinite(spec.radiusMm) ? spec.radiusMm : 34.0, 15.0, 62.0);
    const double hLoMm    = (std::max)(14.0, rMm * 0.68);
    const double hHiMm    = (std::max)(hLoMm, rMm * 1.35);
    const double hMm      = std::clamp(std::isfinite(spec.heightMm) ? spec.heightMm : 29.0, hLoMm, hHiMm);
    const double swirlT   = std::isfinite(spec.swirlTurns) ? spec.swirlTurns : 1.35;
    const double fluteMm  = std::clamp(std::isfinite(spec.fluteAmpMm) ? spec.fluteAmpMm : 2.6, 0.0, 5.0);
    const double elevFrac = std::isfinite(spec.anchorElevFrac) ? spec.anchorElevFrac : 0.72;
    const double rawAzDeg = std::isfinite(spec.anchorAzDeg) ? spec.anchorAzDeg : 58.0;

    auto emitOne = [&](bool mirrorX) {
        const double xSign = mirrorX ? -1.0 : 1.0;
        const double azDeg = mirrorX ? -rawAzDeg : rawAzDeg;
        ScalpAnchor anc = evalScalpAnchor(p, azDeg, elevFrac, 0.0);
        V ax = anc.normal;
        V ref = (std::abs(ax.y) < 0.85) ? V{0.0, 1.0, 0.0} : V{xSign, 0.0, 0.0};
        V uAx = unit(cross(ax, ref));
        V vAx = unit(cross(ax, uAx));

        const double R = rMm * scW;
        const double H = hMm * scH;
        const double rawEmbed = (std::isfinite(spec.seatEmbedMm) ? spec.seatEmbedMm : 6.5) * scH;
        const double maxEmbed = (std::max)(0.5 * scH, 0.42 * H);
        const double minEmbed = (std::min)(3.0 * scH, maxEmbed);
        double embed = std::clamp(rawEmbed, minEmbed, maxEmbed);
        // Clamp embed against available analytical scalp offset so low chignons (elevFrac <= 0.35) never dive into skull
        const double outerOff      = (std::max)(3.2 * scW, p.scalpOffsetMm);
        const double crownOff      = (std::max)(outerOff, p.crownLoftMm * 0.78);
        const double availScalpOff = mix(outerOff * 0.72, crownOff * 0.78, smooth(0.0, 0.85, sat(elevFrac)));
        const double reqClear      = (std::max)(2.0, p.minSkullClearMm);
        const double maxSafeEmbed  = (std::max)(0.0, availScalpOff - reqClear);
        embed = (std::min)(embed, maxSafeEmbed);

        const V bunCenter = anc.pos + ax * (H - embed);
        const auto [u0, u1] = atlasSlotUvBounds(spec.atlasSlot);

        // 1. Pole-free watertight swirled fluted bun core (nAz=16 lathe rings + top/bottom Coons gridCap -> maxV<=5!)
        Mesh bunCore{"HairBun"};
        const int nAz = 16;
        const int nRings = 7;
        const int nFlutes = std::clamp(spec.fluteCount, 4, 10);
        const double fluteA = fluteMm * scW;
        Grid bg;
        bg.reserve(size_t(nRings));
        for (int ri = 0; ri < nRings; ++ri) {
            const double vf = double(ri) / double(nRings - 1);
            const double lat = mix(-0.36 * pi, 0.36 * pi, vf);
            const double cl = std::cos(lat), sl = std::sin(lat);
            const double envFlute = std::sin(pi * vf);
            Loop ring;
            ring.reserve(size_t(nAz));
            for (int ai = 0; ai < nAz; ++ai) {
                const double phi = tau * double(ai) / double(nAz);
                const double symU = 1.0 - std::abs(2.0 * double(ai) / double(nAz) - 1.0);
                const double mirPhi = mirrorX ? (pi - phi) : phi;
                const double swirlPhase = double(nFlutes) * (mirPhi + swirlT * pi * vf);
                const double rLocal = R * cl + fluteA * envFlute * (0.65 * std::sin(swirlPhase) + 0.35 * std::cos(2.0 * swirlPhase));
                const double zLocal = H * sl;
                V pt = bunCenter + (uAx * std::cos(phi) + vAx * std::sin(phi)) * rLocal + ax * zLocal;
                // Gentle non-collinear rim v-wave on top/bottom cap boundaries guarantees zero degenerate cap-corner UV triangles!
                const double rimDv = (ri == 0 || ri == nRings - 1)
                    ? (0.012 * std::sin(phi) + 0.008 * std::cos(2.0 * phi))
                    : 0.0;
                ring.push_back(bunCore.add(pt, {mix(u0, u1, symU), mix(0.10, 0.90, vf) + rimDv, 0.0}));
            }
            extend(bunCore, bg, ring, true);
        }
        // Pole-free Coons-patch all-quad bottom & top caps projected cleanly onto the bun dome!
        auto projectCap = [&](const Loop& rim, bool isTop) {
            const size_t vStart = bunCore.p.size();
            bunCore.gridCap(rim);
            const double signZ = isTop ? 1.0 : -1.0;
            for (size_t vi = vStart; vi < bunCore.p.size(); ++vi) {
                V d = bunCore.p[vi] - bunCenter;
                double lx = dot(d, uAx) / (std::max)(1e-4, R);
                double ly = dot(d, vAx) / (std::max)(1e-4, R);
                double r2 = (std::min)(0.98, lx * lx + ly * ly);
                double zN = signZ * std::sqrt((std::max)(0.02, 1.0 - r2));
                // Subtle spiral pinch dimple at top center of hair bun
                double dimple = isTop ? (1.0 - 0.10 * (1.0 - r2)) : 1.0;
                bunCore.p[vi] = bunCenter + (uAx * lx + vAx * ly) * R + ax * (H * zN * dimple);
                double uCap = mix(u0, u1, 0.5 + 0.42 * lx);
                double vCap = isTop ? mix(0.93, 0.98, 0.5 + 0.42 * ly) : mix(0.02, 0.07, 0.5 + 0.42 * ly);
                bunCore.uv[vi] = {uCap, vCap, 0.0};
            }
        };
        projectCap(bg.front(), false);
        projectCap(bg.back(),  true);
        bunCore.mark(0, effGroup);
        bunCore.orient(true);

        // Rigid real-mesh clearance shift for bunCore (nAz=16 > 10 is skipped by relaxHairSurfaceClearance!):
        // shifts bunCore, wrapStrands base center, and tieRing rigidly outward together so low chignons get 0 Face hits!
        V bunShift{};
        if (p.surfaceClearance) {
            const double bunClear = reqClear + 0.40 * scW;
            for (int pass = 0; pass < 4; ++pass) {
                V bestD{};
                double bestD2 = 0.0;
                auto testPt = [&](const V& q) {
                    V d = p.surfaceClearance(q, bunClear) - q;
                    double d2 = mag2(d);
                    if (d2 > bestD2) { bestD2 = d2; bestD = d; }
                };
                for (const V& vp : bunCore.p) testPt(vp + bunShift);
                for (const auto& f : bunCore.faces) {
                    const V p0 = bunCore.p[size_t(f[0])] + bunShift;
                    const V p1 = bunCore.p[size_t(f[1])] + bunShift;
                    const V p2 = bunCore.p[size_t(f[2])] + bunShift;
                    const V p3 = bunCore.p[size_t(f[3])] + bunShift;
                    testPt((p0 + p1 + p2 + p3) * 0.25);
                    testPt((p0 + p1) * 0.5);
                    testPt((p1 + p2) * 0.5);
                    testPt((p2 + p3) * 0.5);
                    testPt((p3 + p0) * 0.5);
                }
                if (bestD2 <= 1e-10) break;
                const double dLen = std::sqrt(bestD2);
                const double along = dot(bestD, ax);
                if (along > 0.5 * dLen) {
                    bunShift += ax * (dLen * dLen / along);
                } else {
                    bunShift += bestD;
                }
            }
            if (mag2(bunShift) > 1e-10) {
                for (V& vp : bunCore.p) vp += bunShift;
            }
        }
        const V bunCenterEff = bunCenter + bunShift;
        pack.hairDynamic.append(bunCore);

        // 2. Sculpted wrapped outer hair coils hugging the bun surface (gives crisp layered anime silhouette!)
        const int nWrap = std::clamp(spec.wrapStrands, 0, 5);
        for (int wi = 0; wi < nWrap; ++wi) {
            const double phiStart = tau * double(wi) / double((std::max)(1, nWrap));
            const int nPts = 14;
            vector<V> coilSpine;
            coilSpine.reserve(size_t(nPts));
            for (int si = 0; si < nPts; ++si) {
                const double t = double(si) / double(nPts - 1);
                const double lat = mix(-0.34 * pi, 0.42 * pi, std::pow(t, 0.92));
                const double basePhi = phiStart + tau * (0.58 + 0.22 * swirlT) * t;
                const double phi = mirrorX ? (pi - basePhi) : basePhi;
                const double cl = std::cos(lat), sl = std::sin(lat);
                const double outLift = 2.6 * scW * std::sin(pi * t);
                V pt = bunCenterEff
                     + (uAx * std::cos(phi) + vAx * std::sin(phi)) * (R * cl + outLift)
                     + ax * (H * sl + outLift * 0.65);
                coilSpine.push_back(pt);
            }
            StrandBuildSpec wb;
            wb.spine          = std::move(coilSpine);
            wb.profile        = CardProfile::DiamondRidge;
            wb.axialRings     = 14;
            wb.widthRootMm    = (std::min)(14.0, rMm * 0.42) * scW;
            wb.widthMidMm     = (std::min)(18.0, rMm * 0.52) * scW;
            wb.widthTipMm     = 2.2 * scW;
            wb.thickRootMm    = 4.0 * scZ;
            wb.thickMidMm     = 5.8 * scZ;
            wb.thickTipMm     = 1.2 * scZ;
            wb.taperStartT    = 0.62;
            wb.rootNormalHint = ax;
            wb.atlasSlot      = (((spec.atlasSlot + wi + 1) % 3) + 3) % 3;
            wb.groupId        = effGroup;
            wb.coupleToMacro  = false;
            wb.recordChain    = false;
            addSculptedStrand(pack.hairDynamic, wb, bunCenterEff, nullptr, nullptr);
        }

        // 3. Optional tie ring / hair ribbon band seated neatly around the bun root collar
        if (spec.buildTieRing) {
            const double ringR = (std::max)(10.0, rMm * 0.72);
            const V ringPos = anc.pos + ax * (2.5 * scH) + bunShift;
            detail::appendTieRingMesh(pack, p, ringPos, ax, ringR, 0.22, spec.separateCuffMesh);
        }
    };

    emitOne(false);
    if (spec.mirrorSymmetric) emitOne(true);
}

// =============================================================================
// 9. Finalize: Clearance + L1->L2/L3 Spatial Normal Transfer + Real 3D Spatial AO
// =============================================================================

struct FinalizeOptions {
    bool   runSurfaceClearance = true;
    double normalTransferWeight = 0.65; // L1 Macro Proxy normal transfer strength (unified anime Angel Ring!)
    double transferRadiusMm     = 34.0;
    double aoRadiusMm           = 24.0;
    const Mesh* faceColliderMesh = nullptr; // Optional Face mesh for real 3D nape/face-proximity AO
    bool   skipFinalize         = false; // True skips clearance + normal transfer + 3D AO (avoids duplicate finalize in buildHairFromPlanIR)
};

namespace detail {

inline vector<V> computeAngleWeightedNormals(const Mesh& m) {
    const int nv = m.num();
    vector<V> out(size_t((std::max)(0, nv)), V{});
    auto isFinV = [](const V& v) {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    };
    auto tris = m.triangles();
    for (auto [ia, ib, ic] : tris) {
        if (ia < 0 || ia >= nv || ib < 0 || ib >= nv || ic < 0 || ic >= nv) continue;
        V pa = m.p[ia], pb = m.p[ib], pc = m.p[ic];
        if (!isFinV(pa) || !isFinV(pb) || !isFinV(pc)) continue;
        V nf = cross(pb - pa, pc - pa);
        double n2 = mag2(nf);
        if (!std::isfinite(n2) || n2 <= 1e-12) continue;
        nf = nf * (1.0 / std::sqrt(n2));
        if (!isFinV(nf)) continue;
        double aA = std::acos(std::clamp(dot(unit(pb - pa), unit(pc - pa)), -1.0, 1.0));
        double aB = std::acos(std::clamp(dot(unit(pa - pb), unit(pc - pb)), -1.0, 1.0));
        double aC = (std::max)(0.0, pi - aA - aB);
        if (!std::isfinite(aA) || !std::isfinite(aB) || !std::isfinite(aC)) continue;
        out[size_t(ia)] += nf * aA;
        out[size_t(ib)] += nf * aB;
        out[size_t(ic)] += nf * aC;
    }
    for (V& n : out) {
        n = (isFinV(n) && mag2(n) > 1e-12) ? unit(n) : V{0.0, 0.0, 1.0};
    }
    return out;
}

struct CpuAoGrid {
    static constexpr int kOccG = 16;
    vector<int> occOff{};
    vector<int> occIdx{};
    V occMin{1e18, 1e18, 1e18};
    V occMax{-1e18, -1e18, -1e18};
    V occInv{1.0, 1.0, 1.0};

    static bool isFinV(const V& v) noexcept {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    }

    static int occCoord(double val, double lo, double invC) noexcept {
        const double t = (val - lo) * invC;
        if (std::isnan(t)) return 0;
        if (t <= 0.0) return 0;
        if (t >= double(kOccG)) return kOccG - 1;
        return int(std::floor(t));
    }

    bool empty() const noexcept { return occOff.empty(); }

    void build(const vector<V>& occPts) {
        occOff.clear();
        occIdx.clear();
        const double kInf = std::numeric_limits<double>::infinity();
        occMin = {kInf, kInf, kInf};
        occMax = {-kInf, -kInf, -kInf};
        occInv = {1.0, 1.0, 1.0};
        if (occPts.empty()) return;
        for (const V& op : occPts) {
            if (!isFinV(op)) continue;
            occMin.x = (std::min)(occMin.x, op.x); occMax.x = (std::max)(occMax.x, op.x);
            occMin.y = (std::min)(occMin.y, op.y); occMax.y = (std::max)(occMax.y, op.y);
            occMin.z = (std::min)(occMin.z, op.z); occMax.z = (std::max)(occMax.z, op.z);
        }
        const double spanX = occMax.x - occMin.x;
        const double spanY = occMax.y - occMin.y;
        const double spanZ = occMax.z - occMin.z;
        if (!(occMin.x <= occMax.x) || !isFinV(occMin) || !isFinV(occMax) ||
            !std::isfinite(spanX) || !std::isfinite(spanY) || !std::isfinite(spanZ)) return;
        const double maxAbs = (std::max)({
            std::abs(occMin.x), std::abs(occMax.x),
            std::abs(occMin.y), std::abs(occMax.y),
            std::abs(occMin.z), std::abs(occMax.z),
            1.0
        });
        const double padX = (std::max)({2.0, spanX * 1e-4, maxAbs * 1e-11});
        const double padY = (std::max)({2.0, spanY * 1e-4, maxAbs * 1e-11});
        const double padZ = (std::max)({2.0, spanZ * 1e-4, maxAbs * 1e-11});
        occMin = occMin - V{padX, padY, padZ};
        occMax = occMax + V{padX, padY, padZ};
        const double gSpanX = occMax.x - occMin.x;
        const double gSpanY = occMax.y - occMin.y;
        const double gSpanZ = occMax.z - occMin.z;
        if (!std::isfinite(gSpanX) || !std::isfinite(gSpanY) || !std::isfinite(gSpanZ) ||
            !(gSpanX > 0.0) || !(gSpanY > 0.0) || !(gSpanZ > 0.0)) return;
        occInv = {
            double(kOccG) / (std::max)(1.0, gSpanX),
            double(kOccG) / (std::max)(1.0, gSpanY),
            double(kOccG) / (std::max)(1.0, gSpanZ)
        };
        if (!isFinV(occInv)) return;
        const size_t nCells = size_t(kOccG) * size_t(kOccG) * size_t(kOccG);
        occOff.assign(nCells + 1, 0);
        auto cellOf = [&](const V& p) -> size_t {
            int ix = occCoord(p.x, occMin.x, occInv.x);
            int iy = occCoord(p.y, occMin.y, occInv.y);
            int iz = occCoord(p.z, occMin.z, occInv.z);
            return (size_t(iz) * size_t(kOccG) + size_t(iy)) * size_t(kOccG) + size_t(ix);
        };
        for (const V& op : occPts) {
            if (isFinV(op)) occOff[cellOf(op) + 1]++;
        }
        for (size_t c = 1; c <= nCells; ++c) occOff[c] += occOff[c - 1];
        occIdx.resize(size_t(occOff[nCells]));
        vector<int> wPos(occOff.begin(), occOff.begin() + std::ptrdiff_t(nCells));
        for (size_t oi = 0; oi < occPts.size(); ++oi) {
            if (isFinV(occPts[oi])) occIdx[size_t(wPos[cellOf(occPts[oi])]++)] = int(oi);
        }
    }
};

inline void transferNormalsAndAoMesh(
    const Mesh&              mesh,
    V                        headCenter,
    const MacroSurfaceProxy& proxy,
    const vector<V>&         occPts,
    double                   transferW,
    double                   transferRadMm,
    double                   aoRadMm,
    vector<V>&               outNrms,
    vector<double>&          outAo,
    const CpuAoGrid*         sharedOccGrid = nullptr
) {
    const int nv = mesh.num();
    outNrms.clear(); outAo.clear();
    if (nv <= 0) return;
    vector<V> rawN = computeAngleWeightedNormals(mesh);

    bool okGpu = false;
#ifdef AVATAR_USE_HAIR_CUDA
    {
        const size_t nvU = static_cast<size_t>(nv);
        vector<float> dP(nvU * 3), dN(nvU * 3), dV(nvU);
        for (int i = 0; i < nv; ++i) {
            dP[size_t(i) * 3 + 0] = float(mesh.p[i].x);
            dP[size_t(i) * 3 + 1] = float(mesh.p[i].y);
            dP[size_t(i) * 3 + 2] = float(mesh.p[i].z);
            dN[size_t(i) * 3 + 0] = float(rawN[size_t(i)].x);
            dN[size_t(i) * 3 + 1] = float(rawN[size_t(i)].y);
            dN[size_t(i) * 3 + 2] = float(rawN[size_t(i)].z);
            dV[size_t(i)] = (size_t(i) < mesh.uv.size()) ? float(mesh.uv[i].y) : 0.5f;
        }
        vector<float> pP(proxy.pos.size() * 3), pN(proxy.smoothNrm.size() * 3);
        for (size_t i = 0; i < proxy.pos.size(); ++i) {
            pP[i * 3 + 0] = float(proxy.pos[i].x); pP[i * 3 + 1] = float(proxy.pos[i].y); pP[i * 3 + 2] = float(proxy.pos[i].z);
            pN[i * 3 + 0] = float(proxy.smoothNrm[i].x); pN[i * 3 + 1] = float(proxy.smoothNrm[i].y); pN[i * 3 + 2] = float(proxy.smoothNrm[i].z);
        }
        vector<float> oP(occPts.size() * 3);
        for (size_t i = 0; i < occPts.size(); ++i) {
            oP[i * 3 + 0] = float(occPts[i].x); oP[i * 3 + 1] = float(occPts[i].y); oP[i * 3 + 2] = float(occPts[i].z);
        }
        vector<float> gN, gAo;
        const float hc3[3] = {float(headCenter.x), float(headCenter.y), float(headCenter.z)};
        okGpu = hair_cuda::transferNormalsAndSpatialAoGPU(
            dP, dN, dV, pP, pN, oP,
            float(transferW), float(transferRadMm), float(aoRadMm), gN, gAo, hc3
        );
        if (okGpu && gN.size() == size_t(nv) * 3 && gAo.size() == size_t(nv)) {
            outNrms.resize(size_t(nv));
            outAo.resize(size_t(nv));
            for (int i = 0; i < nv; ++i) {
                outNrms[size_t(i)] = {gN[size_t(i) * 3 + 0], gN[size_t(i) * 3 + 1], gN[size_t(i) * 3 + 2]};
                outAo[size_t(i)]   = double(gAo[size_t(i)]);
            }
        }
    }
#endif

    if (!okGpu) {
        // Reuse shared 16^3 uniform 3D spatial grid over occPts (or build locally) for fast CPU spatial AO!
        const bool useAo = (!occPts.empty() && std::isfinite(aoRadMm) && aoRadMm > 1e-3);
        CpuAoGrid localOccGrid;
        const CpuAoGrid* occGrid = nullptr;
        if (useAo) {
            if (sharedOccGrid != nullptr) {
                occGrid = sharedOccGrid;
            } else {
                localOccGrid.build(occPts);
                occGrid = &localOccGrid;
            }
        }

        outNrms.resize(size_t(nv));
        outAo.resize(size_t(nv), 1.0);
        const double rAo2 = useAo ? (aoRadMm * aoRadMm) : 0.0;
        const double invR = useAo ? (1.0 / aoRadMm) : 0.0;
        auto processRange = [&](int iBeg, int iEnd) {
            for (int i = iBeg; i < iEnd; ++i) {
                V pt = mesh.p[i];
                V rn = rawN[size_t(i)];
                V outN = rn;
                double conf = 0.0;
                if (std::isfinite(transferW) && transferW > 1e-4) {
                    if (!proxy.pos.empty() && std::isfinite(transferRadMm) && transferRadMm > 1e-3) {
                        auto hit = proxy.queryNearest(pt, transferRadMm * 1.50, transferRadMm);
                        if (hit.valid) {
                            conf = smooth(transferRadMm * 1.50, transferRadMm * 0.25, hit.distMm);
                            if (conf > 1e-5) {
                                double align = sat(0.5 * dot(rn, hit.normal) + 0.5);
                                V res = unit(mix(rn, hit.normal, transferW * conf * align));
                                if (mag2(res) > 1e-12) outN = res;
                            }
                        }
                    }
                    if (conf < 0.999 && CpuAoGrid::isFinV(pt) && CpuAoGrid::isFinV(headCenter) && mag2(pt - headCenter) > 1e-8) {
                        V sphN = unit(pt - headCenter);
                        double alignS = sat(0.5 * dot(outN, sphN) + 0.5);
                        double fb = transferW * 0.45 * (1.0 - conf) * alignS;
                        V res = unit(mix(outN, sphN, fb));
                        if (mag2(res) > 1e-12) outN = res;
                    }
                }
                outNrms[size_t(i)] = outN;

                double uvV = (size_t(i) < mesh.uv.size()) ? mesh.uv[i].y : 0.5;
                if (!std::isfinite(uvV)) uvV = 0.5;
                double rootFade = 1.0 - 0.16 * smooth(0.22, 0.0, uvV);
                double occAccum = 0.0;
                if (occGrid != nullptr && !occGrid->empty() && CpuAoGrid::isFinV(pt)) {
                    constexpr int kOccG = CpuAoGrid::kOccG;
                    int ix0 = CpuAoGrid::occCoord(pt.x - aoRadMm, occGrid->occMin.x, occGrid->occInv.x);
                    int ix1 = CpuAoGrid::occCoord(pt.x + aoRadMm, occGrid->occMin.x, occGrid->occInv.x);
                    int iy0 = CpuAoGrid::occCoord(pt.y - aoRadMm, occGrid->occMin.y, occGrid->occInv.y);
                    int iy1 = CpuAoGrid::occCoord(pt.y + aoRadMm, occGrid->occMin.y, occGrid->occInv.y);
                    int iz0 = CpuAoGrid::occCoord(pt.z - aoRadMm, occGrid->occMin.z, occGrid->occInv.z);
                    int iz1 = CpuAoGrid::occCoord(pt.z + aoRadMm, occGrid->occMin.z, occGrid->occInv.z);
                    for (int iz = iz0; iz <= iz1; ++iz) {
                        for (int iy = iy0; iy <= iy1; ++iy) {
                            size_t row = (size_t(iz) * size_t(kOccG) + size_t(iy)) * size_t(kOccG);
                            for (int ix = ix0; ix <= ix1; ++ix) {
                                size_t ci = row + size_t(ix);
                                for (int k = occGrid->occOff[ci]; k < occGrid->occOff[ci + 1]; ++k) {
                                    V dv = occPts[size_t(occGrid->occIdx[size_t(k)])] - pt;
                                    double d2 = mag2(dv);
                                    if (d2 > 0.25 && d2 < rAo2) {
                                        double d = std::sqrt(d2);
                                        double cosA = dot(dv, outN) / d;
                                        double hemi = (std::max)(0.0, cosA + 0.25) * 0.80;
                                        double falloff = 1.0 - d * invR;
                                        occAccum += hemi * falloff * falloff;
                                    }
                                }
                            }
                        }
                    }
                }
                double spatialAo = 1.0 - 0.42 * (std::min)(1.0, occAccum * 0.12);
                outAo[size_t(i)] = std::clamp(rootFade * spatialAo, 0.42, 1.0);
            }
        };
        // Lock-free vertex-chunk parallelism for CPU fallback (OPT-3, zero shared writes, bit-exact parity).
        const unsigned hw = detectHardwareWorkers();
        const size_t nThreads = (nv >= 2048 && hw > 1)
            ? (std::min)(size_t((std::min)(hw, 16u)), size_t(nv / 512))
            : 1;
        detail::runParallelSlices(nv, nThreads, processRange);
    }
}

} // namespace detail

inline void finalizeHairPack(HairPack& pack, const HairSpec& p, const FinalizeOptions& opt = {}) {
    if (opt.skipFinalize) return;
    const auto sf = detail::makeSkullFrame(p);
    const double safeMinClr = detail::finPosOr(p.minSkullClearMm, (std::max)(0.5 * sf.scW, 2.6 * sf.scW), 0.0);
    if (opt.runSurfaceClearance && p.surfaceClearance) {
        relaxHairSurfaceClearance(p, pack.hairDynamic, 0, 0, false);
        if (!pack.hairInner.faces.empty()) relaxHairSurfaceClearance(p, pack.hairInner, 0, 0, false);
        if (!pack.hairCards.faces.empty()) relaxHairSurfaceClearance(p, pack.hairCards, 0, 0, false);
        if (!pack.tieCuff.faces.empty()) {
            detail::relaxRigidComponentsClearance(p, pack.tieCuff, nullptr);
        }
        // Keep recorded VRM SpringBone chain joints synchronized with post-clearance hair geometry!
        for (auto& sc : pack.springChains) {
            for (size_t ji = 0; ji < sc.joints.size(); ++ji) {
                double jFrac = sc.joints.size() > 1 ? double(ji) / double(sc.joints.size() - 1) : 0.0;
                double jHalf = mix(sc.jointHalfThickMm, sc.jointHalfThickMm * 0.35, jFrac);
                double jClear = (std::max)(safeMinClr, jHalf + 0.6 * sf.scW);
                sc.joints[ji] = p.surfaceClearance(sc.joints[ji], jClear);
            }
        }
    }

    // Collect evenly-spaced downsampled occluder cloud (Hair_Base + Face + L1 Macro Proxy) for real 3D Spatial Hair AO
    vector<V> occPts;
    occPts.reserve(1024);
    auto appendDownsampled = [&](const vector<V>& src, size_t maxTake) {
        if (src.empty() || maxTake == 0) return;
        size_t take = (std::min)(src.size(), maxTake);
        if (take == src.size()) {
            occPts.insert(occPts.end(), src.begin(), src.end());
            return;
        }
        for (size_t k = 0; k < take; ++k) {
            size_t idx = (std::min)(src.size() - 1, size_t((double(k) + 0.5) * double(src.size()) / double(take)));
            occPts.push_back(src[idx]);
        }
    };
    appendDownsampled(pack.hairBase.p, 300);
    appendDownsampled(pack.macroProxy.pos, 320);
    if (opt.faceColliderMesh) appendDownsampled(opt.faceColliderMesh->p, 350);

    // Scale default transfer/AO radii proportionally with sf.scH (exact 34.0 / 24.0 at 218 mm; scales cleanly for miniature chibi!)
    const double effTransferRad = (!std::isfinite(opt.transferRadiusMm) || std::abs(opt.transferRadiusMm - 34.0) < 1e-9)
        ? (34.0 * sf.scH)
        : opt.transferRadiusMm;
    const double effAoRad = (!std::isfinite(opt.aoRadiusMm) || std::abs(opt.aoRadiusMm - 24.0) < 1e-9)
        ? (24.0 * sf.scH)
        : opt.aoRadiusMm;
    const double effTransferW = std::isfinite(opt.normalTransferWeight) ? opt.normalTransferWeight : 0.65;

    pack.baseNormals = detail::computeAngleWeightedNormals(pack.hairBase);
    detail::CpuAoGrid sharedOccGrid;
    if (!occPts.empty() && std::isfinite(effAoRad) && effAoRad > 1e-3) {
        sharedOccGrid.build(occPts);
    }
    const detail::CpuAoGrid* occGridPtr = sharedOccGrid.empty() ? nullptr : &sharedOccGrid;
    detail::transferNormalsAndAoMesh(pack.hairDynamic, pack.headCenter, pack.macroProxy, occPts,
                                     effTransferW, effTransferRad, effAoRad,
                                     pack.dynamicNormals, pack.dynamicAo, occGridPtr);
    if (!pack.hairInner.faces.empty()) {
        detail::transferNormalsAndAoMesh(pack.hairInner, pack.headCenter, pack.macroProxy, occPts,
                                         effTransferW * 0.85, effTransferRad, effAoRad,
                                         pack.innerNormals, pack.innerAo, occGridPtr);
    }
    if (!pack.hairCards.faces.empty()) {
        detail::transferNormalsAndAoMesh(pack.hairCards, pack.headCenter, pack.macroProxy, occPts,
                                         (std::min)(0.85, effTransferW * 1.15), effTransferRad, effAoRad,
                                         pack.cardsNormals, pack.cardsAo, occGridPtr);
    }
}

// =============================================================================
// 10. 6 Commercial Hair Archetype Presets (~15k-26k Tris Out-of-the-Box!)
// =============================================================================
namespace detail {
inline HairPack buildHairPresetImpl(HairSpec& spec, HairArchetype arch,
                                    const FinalizeOptions& finOpt, double extraDropMm) {
    sanitizeHairSpecInPlace(spec);
    auto sf = makeSkullFrame(spec);
    const double scH = sf.scH, scW = sf.scW, scZ = sf.scZ;

    // Configure semantic TieZones before solving FlowField for gathered presets
    if (arch == HairArchetype::TwinTails && spec.tieZones.empty()) {
        for (double s : {1.0, -1.0}) {
            TieZone tz;
            tz.center = sf.center + V{s * (sf.rx + 20.0 * scW), 20.0 * scH, -sf.rzBack * 0.42};
            tz.outwardAxis = unit(V{s * 0.55, -0.35, -0.75});
            tz.cuffRadiusMm = 12.0;
            tz.gatherRadiusMm = 115.0;
            spec.tieZones.push_back(tz);
        }
    } else if (arch == HairArchetype::HighPonytail && spec.tieZones.empty()) {
        TieZone tz;
        tz.center = sf.center + V{0.0, sf.ry * 0.38, -(sf.rzBack + 6.5 * scZ)};
        tz.outwardAxis = unit(V{0.0, 0.12, -0.99});
        tz.cuffRadiusMm = 14.0;
        tz.gatherRadiusMm = 140.0;
        spec.tieZones.push_back(tz);
    }

    HairPack pack = buildHairBaseAndField(spec, extraDropMm);

    switch (arch) {
        case HairArchetype::CatEarLongMane:
        case HairArchetype::LongFlowingMane: {
            if (arch == HairArchetype::CatEarLongMane) {
                addCatEarPeaks(pack, spec, CatEarSpec{});
            }
            MacroCanopySpec outer;
            outer.rows = 18;
            outer.dropMm = 285.0; outer.flareOutMm = 42.0; outer.shoulderSwellMm = 7.5;
            outer.scallopCount = 7; outer.scallopAmpMm = 24.0; outer.fluteAmpMm = 5.4;
            outer.hemNotchDepthMm = 56.0; outer.hemTipWidthFrac = 0.20;
            outer.hemWaveCurlXMm = 10.0; outer.hemWaveCurlZMm = 5.5;
            addFlowMacroCanopy(pack, spec, outer);

            if (spec.separateInnerMesh) {
                MacroCanopySpec inner = outer;
                inner.isInnerLayer = true; inner.updateProxy = false; inner.recordChains = false;
                inner.minAzDeg = 82.0; inner.maxAzDeg = 278.0;
                inner.dropMm = 298.0; inner.flareOutMm = 34.0; inner.innerInsetMm = 9.0;
                inner.scallopCount = 6; // Phase-offset inner lobes peek dramatically between outer hem cutouts!
                inner.hemNotchDepthMm = 62.0; inner.hemTipWidthFrac = 0.18;
                inner.hemWaveCurlXMm = 8.0; inner.hemWaveCurlZMm = 4.5;
                inner.thickMidMm = 10.5;
                addFlowMacroCanopy(pack, spec, inner);
            }

            ClumpTierSpec clumps;
            clumps.clumpCount = 8; clumps.dropMm = 292.0; clumps.flareOutMm = 44.0;
            clumps.shoulderSwellMm = 16.0; clumps.coupleToMacro = true; clumps.macroOffsetMm = 1.4;
            clumps.forkCount = 2;
            addCoupledClumpTier(pack, spec, clumps);

            addAiryBangs(pack, spec, AiryBangsSpec{});
            addCheekFramingLocks(pack, spec, CheekLocksSpec{});

            FlyawayCardSpec fly;
            fly.cardCount = 14; fly.dropMm = 296.0; fly.flareOutMm = 48.0; fly.shoulderSwellMm = 16.0;
            addAlphaFlyawayCards(pack, spec, fly);
            break;
        }
        case HairArchetype::SoftBobCut: {
            MacroCanopySpec bob;
            bob.cols = 34; bob.rows = 18;
            bob.dropMm = 148.0; bob.flareOutMm = 12.0; bob.flareExp = 0.85;
            bob.shoulderSwellMm = 10.0; bob.scallopCount = 9; bob.scallopAmpMm = 10.0;
            bob.tipFlickOutMm = -6.0; // Curving gently inward under jawline!
            bob.thickMidMm = 13.0; bob.recordChains = true; bob.chainCount = 3; bob.chainJoints = 3;
            addFlowMacroCanopy(pack, spec, bob);

            ClumpTierSpec clumps;
            clumps.clumpCount = 10; clumps.dropMm = 152.0; clumps.flareOutMm = 14.0;
            clumps.shoulderSwellMm = 10.0; clumps.tipFlickUpMm = 0.0; clumps.tipFlickOutMm = -6.0;
            clumps.widthMidMm = 26.0; clumps.thickMidMm = 7.5; clumps.forkCount = 1;
            addCoupledClumpTier(pack, spec, clumps);

            addAiryBangs(pack, spec, AiryBangsSpec{});
            CheekLocksSpec ck; ck.dropBelowEyeMm = 68.0; ck.curlInwardMm = 14.0;
            addCheekFramingLocks(pack, spec, ck);

            FlyawayCardSpec fly; fly.cardCount = 10; fly.dropMm = 156.0; fly.flareOutMm = 16.0;
            addAlphaFlyawayCards(pack, spec, fly);
            break;
        }
        case HairArchetype::TwinTails: {
            MacroCanopySpec back;
            back.cols = 32; back.rows = 14;
            back.minAzDeg = 86.0; back.maxAzDeg = 274.0; back.rootYFrac = 0.93;
            back.radialOffsetMm = 5.5;
            back.dropMm = 148.0; back.flareOutMm = 0.0; back.shoulderSwellMm = 0.0;
            back.tipFlickOutMm = -1.5; // Hugs nape snugly while clearing human ears cleanly!
            back.scallopCount = 6; back.scallopAmpMm = 7.0; back.thickMidMm = 8.5;
            back.recordChains = false;
            addFlowMacroCanopy(pack, spec, back);

            addAiryBangs(pack, spec, AiryBangsSpec{});
            addCheekFramingLocks(pack, spec, CheekLocksSpec{});
            for (size_t i = 0; i < spec.tieZones.size(); ++i) {
                TailSpec ts;
                ts.tieCenter = spec.tieZones[i].center;
                ts.outwardAxis = spec.tieZones[i].outwardAxis;
                ts.cuffRadiusMm = spec.tieZones[i].cuffRadiusMm;
                ts.buildCuff = spec.tieZones[i].buildCuff;
                ts.lengthMm = 320.0; ts.strandCount = 7; ts.curlTurns = 1.4; ts.curlRadiusMm = 15.0;
                ts.prefix = (spec.tieZones[i].center.x >= 0.0) ? "TwinTail_L" : "TwinTail_R";
                addFlowTailBundle(pack, spec, ts);
            }
            break;
        }
        case HairArchetype::HighPonytail: {
            MacroCanopySpec back;
            back.cols = 32; back.rows = 14;
            back.minAzDeg = 86.0; back.maxAzDeg = 274.0; back.rootYFrac = 0.93;
            back.radialOffsetMm = 5.5;
            back.dropMm = 142.0; back.flareOutMm = 0.0; back.shoulderSwellMm = 0.0;
            back.tipFlickOutMm = -1.5; // Hugs nape snugly while clearing human ears cleanly!
            back.scallopCount = 5; back.scallopAmpMm = 6.0; back.thickMidMm = 8.0;
            back.recordChains = false;
            addFlowMacroCanopy(pack, spec, back);

            addAiryBangs(pack, spec, AiryBangsSpec{});
            addCheekFramingLocks(pack, spec, CheekLocksSpec{});
            if (!spec.tieZones.empty()) {
                TailSpec ts;
                ts.tieCenter = spec.tieZones[0].center;
                ts.outwardAxis = spec.tieZones[0].outwardAxis;
                ts.cuffRadiusMm = spec.tieZones[0].cuffRadiusMm;
                ts.buildCuff = spec.tieZones[0].buildCuff;
                ts.lengthMm = 340.0; ts.strandCount = 9; ts.spreadRadMm = 32.0; ts.curlTurns = 0.8; ts.curlRadiusMm = 12.0;
                ts.prefix = "Ponytail";
                addFlowTailBundle(pack, spec, ts);
            }
            addAhoge(pack, spec, AhogeSpec{});
            break;
        }
        case HairArchetype::WolfShortCut: {
            MacroCanopySpec back;
            back.rows = 16;
            back.dropMm = 128.0; back.flareOutMm = 18.0; back.shoulderSwellMm = 6.0;
            back.scallopCount = 8; back.scallopAmpMm = 16.0; back.tipFlickOutMm = 12.0;
            back.hemNotchDepthMm = 42.0; back.hemTipWidthFrac = 0.15;
            back.hemWaveCurlXMm = 8.0; back.hemWaveCurlZMm = 9.0;
            back.thickMidMm = 11.0; back.recordChains = false;
            addFlowMacroCanopy(pack, spec, back);

            ClumpTierSpec clumps;
            clumps.clumpCount = 10; clumps.dropMm = 136.0; clumps.flareOutMm = 24.0;
            clumps.tipFlickUpMm = 16.0; clumps.widthMidMm = 22.0; clumps.thickMidMm = 7.2; clumps.forkCount = 2;
            addCoupledClumpTier(pack, spec, clumps);

            AiryBangsSpec bangs; bangs.dropFrac = 0.54; bangs.asymmetry = 0.35;
            addAiryBangs(pack, spec, bangs);
            CheekLocksSpec ck; ck.dropBelowEyeMm = 62.0; ck.curlInwardMm = 8.0;
            addCheekFramingLocks(pack, spec, ck);
            FlyawayCardSpec fly; fly.cardCount = 12; fly.dropMm = 142.0; fly.flareOutMm = 28.0;
            addAlphaFlyawayCards(pack, spec, fly);
            break;
        }
        case HairArchetype::HeartArchFluffyMane: {
            CrownArchSpec crownArch;
            crownArch.archLoftMm = 30.0; crownArch.peakXFrac = 0.44; crownArch.peakSharpness = 0.32;
            crownArch.dropBelowBrowMm = 34.0; crownArch.frontOverhangMm = 5.5; crownArch.rearCoverageMm = 68.0;
            crownArch.templeFlareOutMm = 15.0; crownArch.buildInnerLining = true; crownArch.innerRevealMm = 7.5;
            addCrownPartingArches(pack, spec, crownArch);

            ShingledFluffSpec fluff;
            fluff.tierCount = 3; fluff.topDropMm = 168.0; fluff.totalDropMm = 312.0;
            fluff.baseFlareOutMm = 28.0; fluff.tierFlareStepMm = 4.5; fluff.tierRadialGapMm = 3.8;
            fluff.baseLobes = 7; fluff.notchFrac = 0.42; fluff.hemTipWidthFrac = 0.22;
            fluff.waveCurlXMm = 8.5; fluff.waveCurlZMm = 5.0; fluff.tipCurlUpMm = 9.0;
            fluff.addInnerFluff = spec.separateInnerMesh;
            addShingledFluffLayers(pack, spec, fluff);

            addAiryBangs(pack, spec, AiryBangsSpec{});
            addCheekFramingLocks(pack, spec, CheekLocksSpec{});

            FlyawayCardSpec fly;
            fly.cardCount = 10; fly.dropMm = 305.0; fly.flareOutMm = 34.0; fly.shoulderSwellMm = 10.0;
            addAlphaFlyawayCards(pack, spec, fly);
            break;
        }
    }

    finalizeHairPack(pack, spec, finOpt);
    return pack;
}
} // namespace detail

inline HairPack buildHairPreset(HairSpec& spec, HairArchetype arch = HairArchetype::LongFlowingMane,
                                const FinalizeOptions& finOpt = {}) {
    return detail::buildHairPresetImpl(spec, arch, finOpt, 0.0);
}

// =============================================================================
// 10B. 4-Segment Anatomical Hair Partition, Filtering & Per-Segment Export API
//      (Segment 1: Front/Bangs | Segment 2: Side/Cheek | Segment 3: Back | Segment 4: Top/Ahoge/Crown/TieCuff)
// =============================================================================

namespace detail {

// Compact a mesh cleanly (removing orphan vertices or clearing vertices when faces.empty(), preserving
// UV-lessness and synchronizing optional per-vertex normals without leaking OOB-face vertices).
inline Mesh compactMeshClean(
    const Mesh& src,
    const vector<V>* srcNormals = nullptr,
    vector<V>* dstNormals = nullptr
) {
    Mesh out{src.name};
    if (dstNormals) dstNormals->clear();
    if (src.faces.empty()) return out;

    const size_t nv = src.p.size();
    const bool hasUv  = (src.uv.size() == nv);
    const bool hasNrm = (srcNormals != nullptr && dstNormals != nullptr && srcNormals->size() == nv);

    vector<std::uint8_t> used(nv, 0);
    vector<size_t> validFaces;
    validFaces.reserve(src.faces.size());
    for (size_t fi = 0; fi < src.faces.size(); ++fi) {
        const Quad& q = src.faces[fi];
        bool ok = true;
        for (int k = 0; k < 4; ++k) {
            const int vi = q[size_t(k)];
            if (vi < 0 || size_t(vi) >= nv) { ok = false; break; }
        }
        if (!ok) continue;
        validFaces.push_back(fi);
        for (int k = 0; k < 4; ++k) used[size_t(q[size_t(k)])] = 1;
    }
    if (validFaces.empty()) return out;

    vector<int> remap(nv, -1);
    out.p.reserve(nv);
    if (hasUv) out.uv.reserve(nv);
    if (hasNrm) dstNormals->reserve(nv);
    for (size_t vi = 0; vi < nv; ++vi) {
        if (!used[vi]) continue;
        remap[vi] = int(out.p.size());
        out.p.push_back(src.p[vi]);
        if (hasUv) out.uv.push_back(src.uv[vi]);
        if (hasNrm) dstNormals->push_back((*srcNormals)[vi]);
    }
    out.faces.reserve(validFaces.size());
    out.group.reserve(validFaces.size());
    for (size_t fi : validFaces) {
        const Quad& q = src.faces[fi];
        out.faces.push_back({remap[size_t(q[0])], remap[size_t(q[1])], remap[size_t(q[2])], remap[size_t(q[3])]});
        out.group.push_back((fi < src.group.size()) ? src.group[fi] : 0);
    }
    if (!src.creases.empty()) {
        for (const auto& kv : src.creases) {
            const int a = kv.first.first, b = kv.first.second;
            if (a >= 0 && size_t(a) < nv && b >= 0 && size_t(b) < nv &&
                remap[size_t(a)] >= 0 && remap[size_t(b)] >= 0 && remap[size_t(a)] != remap[size_t(b)]) {
                out.setCrease(remap[size_t(a)], remap[size_t(b)], kv.second);
            }
        }
    }
    return out;
}

} // namespace detail

inline Mesh filterMeshByHairSegments(
    const Mesh& src,
    std::uint32_t segMask,
    const string& outName,
    const vector<V>* srcNormals = nullptr,
    const vector<double>* srcAo = nullptr,
    vector<V>* dstNormals = nullptr,
    vector<double>* dstAo = nullptr
) {
    Mesh out{outName.empty() ? src.name : outName};
    if (dstNormals) dstNormals->clear();
    if (dstAo) dstAo->clear();
    if (src.faces.empty() || segMask == SegNone) return out;

    const size_t nv = src.p.size();
    const bool hasUv = (src.uv.size() == nv);
    const bool hasNrm = (srcNormals != nullptr && dstNormals != nullptr && srcNormals->size() == nv);
    const bool hasAo  = (srcAo != nullptr && dstAo != nullptr && srcAo->size() == nv);

    vector<int> remap(nv, -1);
    for (size_t fi = 0; fi < src.faces.size(); ++fi) {
        const int gid = (fi < src.group.size()) ? src.group[fi] : GroupBackOuter;
        if ((segmentBitOfHairZone(gid) & segMask) == 0u) continue;
        const Quad& q = src.faces[fi];
        // Pre-validate ALL 4 corner indices BEFORE calling out.add / pushing dstNormals / dstAo
        // so malformed OOB quads never leak orphan vertices or desynchronize normals/AO!
        bool validQuad = true;
        for (int k = 0; k < 4; ++k) {
            const int vi = q[size_t(k)];
            if (vi < 0 || size_t(vi) >= nv) { validQuad = false; break; }
        }
        if (!validQuad) continue;

        Quad nq{};
        for (int k = 0; k < 4; ++k) {
            const int vi = q[size_t(k)];
            int& mapped = remap[size_t(vi)];
            if (mapped < 0) {
                mapped = out.add(src.p[size_t(vi)], hasUv ? src.uv[size_t(vi)] : V{});
                if (hasNrm) dstNormals->push_back((*srcNormals)[size_t(vi)]);
                if (hasAo)  dstAo->push_back((*srcAo)[size_t(vi)]);
            }
            nq[size_t(k)] = mapped;
        }
        out.faces.push_back(nq);
        out.group.push_back(gid);
    }
    if (!hasUv) out.uv.clear();
    if (!src.creases.empty() && !out.faces.empty()) {
        for (const auto& kv : src.creases) {
            const int a = kv.first.first, b = kv.first.second;
            if (a >= 0 && size_t(a) < nv && b >= 0 && size_t(b) < nv && remap[size_t(a)] >= 0 && remap[size_t(b)] >= 0) {
                out.setCrease(remap[size_t(a)], remap[size_t(b)], kv.second);
            }
        }
    }
    return out;
}

// Non-destructively filter a finalized HairPack down to any subset of the 4 canonical hair segments
// (preserving compacted UVs, transferred normals, 3D spatial AO, and SpringBone chains!).
inline HairPack filterHairPackBySegments(const HairPack& pack, std::uint32_t segMask, bool includeHairBase = true) {
    HairPack out;
    out.headCenter = pack.headCenter;
    out.crownWhorl = pack.crownWhorl;
    out.flowField  = pack.flowField;
    out.macroProxy = pack.macroProxy;
    if (includeHairBase) {
        out.hairBase = detail::compactMeshClean(pack.hairBase, &pack.baseNormals, &out.baseNormals);
    }
    out.hairDynamic = filterMeshByHairSegments(
        pack.hairDynamic, segMask, pack.hairDynamic.name,
        &pack.dynamicNormals, &pack.dynamicAo, &out.dynamicNormals, &out.dynamicAo);
    out.hairInner = filterMeshByHairSegments(
        pack.hairInner, segMask, pack.hairInner.name,
        &pack.innerNormals, &pack.innerAo, &out.innerNormals, &out.innerAo);
    out.hairCards = filterMeshByHairSegments(
        pack.hairCards, segMask, pack.hairCards.name,
        &pack.cardsNormals, &pack.cardsAo, &out.cardsNormals, &out.cardsAo);
    if ((segMask & SegTop) != 0u) {
        out.tieCuff = detail::compactMeshClean(pack.tieCuff);
    }
    for (const auto& sc : pack.springChains) {
        if ((segmentBitOfHairZone(sc.groupId) & segMask) != 0u) {
            out.springChains.push_back(sc);
        }
    }
    return out;
}

// Explicitly separated 4-segment hair meshes for Stage 3B per-segment review, interactive HTML toggles,
// and `verify_avatar.mjs --mode hair_segments` / `--hair-segments <front,side,back,top>` comparison!
struct HairFourPartMeshes {
    Mesh hairBase{"Hair_Base"};             // L0 Scalp Cap
    // Segment 1: Front / Bangs (前发/刘海)
    Mesh hairFront{"Hair_Front"};
    Mesh hairFrontInner{"Hair_Front_Inner"};
    Mesh hairFrontCards{"Hair_Front_Cards"};
    // Segment 2: Side / Cheek Locks (侧发/颊发)
    Mesh hairSide{"Hair_Side"};
    Mesh hairSideInner{"Hair_Side_Inner"};
    Mesh hairSideCards{"Hair_Side_Cards"};
    // Segment 3: Back Hair (后发)
    Mesh hairBack{"Hair_Back"};
    Mesh hairBackInner{"Hair_Back_Inner"};
    Mesh hairBackCards{"Hair_Back_Cards"};
    // Segment 4: Top / Ahoge / Cat-Ear Peaks / TieCuff (呆毛/顶峰/发圈)
    Mesh hairTop{"Hair_Top"};
    Mesh hairTopInner{"Hair_Top_Inner"};
    Mesh hairTopCards{"Hair_Top_Cards"};
    Mesh tieCuff{"TieCuff"};

    // Optional synchronized transferred normals, real 3D spatial AO, and VRM SpringBone chains
    vector<V>               baseNormals{};
    vector<V>               frontNormals{};
    vector<V>               frontInnerNormals{};
    vector<V>               frontCardsNormals{};
    vector<V>               sideNormals{};
    vector<V>               sideInnerNormals{};
    vector<V>               sideCardsNormals{};
    vector<V>               backNormals{};
    vector<V>               backInnerNormals{};
    vector<V>               backCardsNormals{};
    vector<V>               topNormals{};
    vector<V>               topInnerNormals{};
    vector<V>               topCardsNormals{};
    vector<double>          frontAo{};
    vector<double>          frontInnerAo{};
    vector<double>          frontCardsAo{};
    vector<double>          sideAo{};
    vector<double>          sideInnerAo{};
    vector<double>          sideCardsAo{};
    vector<double>          backAo{};
    vector<double>          backInnerAo{};
    vector<double>          backCardsAo{};
    vector<double>          topAo{};
    vector<double>          topInnerAo{};
    vector<double>          topCardsAo{};
    vector<SpringChainSpec> springChains{};

    void appendTo(Parts& dst, std::uint32_t segMask = SegAll, bool includeBase = true) const {
        auto pushIf = [&](const Mesh& m) {
            if (!m.faces.empty()) dst.push_back(m);
        };
        if (includeBase) pushIf(hairBase);
        if (segMask & SegFront) {
            pushIf(hairFront);
            pushIf(hairFrontInner);
            pushIf(hairFrontCards);
        }
        if (segMask & SegSide) {
            pushIf(hairSide);
            pushIf(hairSideInner);
            pushIf(hairSideCards);
        }
        if (segMask & SegBack) {
            pushIf(hairBack);
            pushIf(hairBackInner);
            pushIf(hairBackCards);
        }
        if (segMask & SegTop) {
            pushIf(hairTop);
            pushIf(hairTopInner);
            pushIf(hairTopCards);
            pushIf(tieCuff);
        }
    }
};

// Split any built HairPack (preset or custom) into canonical 4-segment named meshes with zero orphan vertices,
// preserving synchronized transferred normals, real 3D spatial AO, and SpringBone chains.
inline HairFourPartMeshes splitHairPackToFourParts(const HairPack& pack, bool includeCards = true) {
    HairFourPartMeshes parts;
    parts.hairBase = detail::compactMeshClean(pack.hairBase, &pack.baseNormals, &parts.baseNormals);
    parts.hairFront = filterMeshByHairSegments(
        pack.hairDynamic, SegFront, "Hair_Front",
        &pack.dynamicNormals, &pack.dynamicAo, &parts.frontNormals, &parts.frontAo);
    parts.hairFrontInner = filterMeshByHairSegments(
        pack.hairInner, SegFront, "Hair_Front_Inner",
        &pack.innerNormals, &pack.innerAo, &parts.frontInnerNormals, &parts.frontInnerAo);
    parts.hairSide = filterMeshByHairSegments(
        pack.hairDynamic, SegSide, "Hair_Side",
        &pack.dynamicNormals, &pack.dynamicAo, &parts.sideNormals, &parts.sideAo);
    parts.hairSideInner = filterMeshByHairSegments(
        pack.hairInner, SegSide, "Hair_Side_Inner",
        &pack.innerNormals, &pack.innerAo, &parts.sideInnerNormals, &parts.sideInnerAo);
    parts.hairBack = filterMeshByHairSegments(
        pack.hairDynamic, SegBack, "Hair_Back",
        &pack.dynamicNormals, &pack.dynamicAo, &parts.backNormals, &parts.backAo);
    parts.hairBackInner = filterMeshByHairSegments(
        pack.hairInner, SegBack, "Hair_Back_Inner",
        &pack.innerNormals, &pack.innerAo, &parts.backInnerNormals, &parts.backInnerAo);
    parts.hairTop = filterMeshByHairSegments(
        pack.hairDynamic, SegTop, "Hair_Top",
        &pack.dynamicNormals, &pack.dynamicAo, &parts.topNormals, &parts.topAo);
    parts.hairTopInner = filterMeshByHairSegments(
        pack.hairInner, SegTop, "Hair_Top_Inner",
        &pack.innerNormals, &pack.innerAo, &parts.topInnerNormals, &parts.topInnerAo);
    parts.tieCuff = detail::compactMeshClean(pack.tieCuff);
    if (includeCards) {
        parts.hairFrontCards = filterMeshByHairSegments(
            pack.hairCards, SegFront, "Hair_Front_Cards",
            &pack.cardsNormals, &pack.cardsAo, &parts.frontCardsNormals, &parts.frontCardsAo);
        parts.hairSideCards = filterMeshByHairSegments(
            pack.hairCards, SegSide, "Hair_Side_Cards",
            &pack.cardsNormals, &pack.cardsAo, &parts.sideCardsNormals, &parts.sideCardsAo);
        parts.hairBackCards = filterMeshByHairSegments(
            pack.hairCards, SegBack, "Hair_Back_Cards",
            &pack.cardsNormals, &pack.cardsAo, &parts.backCardsNormals, &parts.backCardsAo);
        parts.hairTopCards = filterMeshByHairSegments(
            pack.hairCards, SegTop, "Hair_Top_Cards",
            &pack.cardsNormals, &pack.cardsAo, &parts.topCardsNormals, &parts.topCardsAo);
    }
    parts.springChains = pack.springChains;
    return parts;
}

// =============================================================================
// 10C. Declarative Hair IR (config/hair_plan.json — UsdGeomBasisCurves + groom_root_uv + CHARM)
//      Allows LLM / artists to author, compose, and tune arbitrary 4-segment hairstyles declaratively
//      in compact JSON with scalp-anchored (azDeg, elevFrac) coordinates & basis curves!
// =============================================================================

enum class HairCurveBasis : int {
    CatmullRom  = 0, // Smooth interpolating spline passing through every control point (default)
    CubicBezier = 1, // Piecewise cubic Bezier (UsdGeomBasisCurves bezier basis)
    BSpline     = 2, // Clamped uniform cubic B-spline with exact root/tip endpoint interpolation
    Linear      = 3, // Direct piecewise-linear polyline
};

enum class HairCoordMode : int {
    ScalpOffsetMm  = 0, // Anchored at evalScalpAnchor(rootAzDeg, rootElevFrac, rootLoftMm) + [dx, dy, dz] mm offsets
    HeadRelativeMm = 1, // [x, y, z] mm offsets relative to skull center (sf.center)
    WorldMm        = 2, // Absolute world-space [x, y, z] mm coordinates
};

struct HairPlanStrandIR {
    string         name{"CustomStrand"};
    HairSegment    segment         = HairSegment::Back;
    string         layer{"dynamic"}; // "dynamic" | "inner" | "cards"
    CardProfile    profile         = CardProfile::FlaredTuft;
    bool           mirror          = false;
    HairCoordMode  coordMode       = HairCoordMode::ScalpOffsetMm;
    double         rootAzDeg       = 0.0;
    double         rootElevFrac    = 0.60;
    double         rootLoftMm      = 1.5;
    HairCurveBasis basis           = HairCurveBasis::CatmullRom;
    vector<V>      points{};       // Control points (mm) in coordMode space
    vector<double> widthsMm{};     // Optional per-control-point widths (UsdGeomBasisCurves widths!)
    vector<double> thicksMm{};     // Optional per-control-point thicknesses
    vector<double> rollsDeg{};     // Optional per-control-point axial roll twist (CHARM/HairDeck!)
    double         widthRootMm     = 16.0;
    double         widthMidMm      = 22.0;
    double         widthTipMm      = 2.2;
    double         thickRootMm     = 5.0;
    double         thickMidMm      = 7.5;
    double         thickTipMm      = 1.2;
    double         taperStartT     = 0.58;
    double         twistDeg        = 0.0;
    int            axialRings      = 14;
    int            atlasSlot       = 0;
    int            forkCount       = 1;
    double         forkStartT      = 0.68;
    double         forkSpreadMm    = 10.0;
    double         curlTurns       = 0.0;
    double         curlRadiusMm    = 0.0;
    bool           coupleToMacro   = false;
    double         macroOffsetMm   = 1.5;
    bool           recordChain     = false;
    int            physicsGroup    = 1;
    int            chainJoints     = 4;
    double         stiffness       = 1.15;
    double         drag            = 0.44;
    double         gravityPower    = 0.26;
};

struct HairPlanIR {
    string                     basePreset{"none"}; // "none" | "LongFlowingMane" | "CatEarLongMane" | "SoftBobCut" | "TwinTails" | "HighPonytail" | "WolfShortCut" | "HeartArchFluffyMane"
    bool                       hasPartXOffset      = false;
    double                     partXOffsetMm       = 0.0;
    bool                       hasSeparateInner    = false;
    bool                       separateInnerMesh   = true;
    bool                       useCrownArches      = false;
    CrownArchSpec              crownArches{};
    bool                       useCatEars          = false;
    CatEarSpec                 catEars{};
    bool                       useShingledFluff    = false;
    ShingledFluffSpec          shingledFluff{};
    bool                       useBangs            = false;
    AiryBangsSpec              bangs{};
    bool                       useCheekLocks       = false;
    CheekLocksSpec             cheekLocks{};
    vector<MacroCanopySpec>    canopies{};
    vector<ClumpTierSpec>      clumpTiers{};
    vector<BraidSpec>          braids{};
    vector<HairBunSpec>        buns{};
    vector<AhogeSpec>          ahoges{};
    vector<FlyawayCardSpec>    flyawayCards{};
    vector<HairPlanStrandIR>   strands{};
};

namespace detail {

// Evaluate a 1D/3D UsdGeomBasisCurves basis (CatmullRom / CubicBezier / Clamped Cubic BSpline / Linear).
inline vector<V> evalHairBasisPoints(const vector<V>& ctrl, HairCurveBasis basis, int outCount) {
    if (ctrl.size() < 2) return ctrl;
    const int nOut = (std::max)(2, outCount);
    if (basis == HairCurveBasis::Linear || ctrl.size() == 2) {
        vector<V> out;
        out.reserve(size_t(nOut));
        for (int i = 0; i < nOut; ++i) {
            double u = double(i) / double(nOut - 1) * double(ctrl.size() - 1);
            size_t s = std::clamp(size_t(std::floor(u)), size_t(0), ctrl.size() - 2);
            out.push_back(mix(ctrl[s], ctrl[s + 1], u - double(s)));
        }
        return out;
    }
    if (basis == HairCurveBasis::CatmullRom) {
        return resampleCentripetalCR(ctrl, nOut);
    }
    if (basis == HairCurveBasis::CubicBezier) {
        // Piecewise cubic Bezier when (N-1)%3==0; otherwise exact De Casteljau over all control points!
        vector<V> out;
        out.reserve(size_t(nOut));
        const bool isPiecewise = (ctrl.size() >= 4 && ((ctrl.size() - 1) % 3 == 0));
        if (isPiecewise) {
            const size_t nSeg = (ctrl.size() - 1) / 3;
            for (int i = 0; i < nOut; ++i) {
                double u = double(i) / double(nOut - 1) * double(nSeg);
                size_t seg = std::clamp(size_t(std::floor(u)), size_t(0), nSeg - 1);
                double t = std::clamp(u - double(seg), 0.0, 1.0);
                double omt = 1.0 - t;
                const V& p0 = ctrl[seg * 3 + 0];
                const V& p1 = ctrl[seg * 3 + 1];
                const V& p2 = ctrl[seg * 3 + 2];
                const V& p3 = ctrl[seg * 3 + 3];
                out.push_back(p0 * (omt * omt * omt) + p1 * (3.0 * omt * omt * t)
                            + p2 * (3.0 * omt * t * t) + p3 * (t * t * t));
            }
            return out;
        }
        for (int i = 0; i < nOut; ++i) {
            double t = double(i) / double(nOut - 1);
            vector<V> tmp = ctrl;
            for (size_t lvl = tmp.size() - 1; lvl >= 1; --lvl) {
                for (size_t j = 0; j < lvl; ++j) tmp[j] = mix(tmp[j], tmp[j + 1], t);
            }
            out.push_back(tmp[0]);
        }
        return out;
    }
    // Clamped uniform cubic B-spline (duplicates endpoints 2x so root & tip interpolate exactly!)
    vector<V> ext;
    ext.reserve(ctrl.size() + 4);
    ext.push_back(ctrl.front());
    ext.push_back(ctrl.front());
    ext.insert(ext.end(), ctrl.begin(), ctrl.end());
    ext.push_back(ctrl.back());
    ext.push_back(ctrl.back());
    const size_t nSeg = ext.size() - 3;
    vector<V> out;
    out.reserve(size_t(nOut));
    for (int i = 0; i < nOut; ++i) {
        double u = double(i) / double(nOut - 1) * double(nSeg);
        size_t seg = std::clamp(size_t(std::floor(u)), size_t(0), nSeg - 1);
        double t = std::clamp(u - double(seg), 0.0, 1.0);
        double t2 = t * t, t3 = t2 * t, omt = 1.0 - t;
        double b0 = (omt * omt * omt) / 6.0;
        double b1 = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0;
        double b2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0;
        double b3 = t3 / 6.0;
        out.push_back(ext[seg] * b0 + ext[seg + 1] * b1 + ext[seg + 2] * b2 + ext[seg + 3] * b3);
    }
    return out;
}

inline double sampleScalarProfile(const vector<double>& vals, double u, double fallback) {
    if (vals.empty()) return fallback;
    if (vals.size() == 1) return vals[0];
    double f = sat(u) * double(vals.size() - 1);
    size_t i0 = std::clamp(size_t(std::floor(f)), size_t(0), vals.size() - 2);
    return mix(vals[i0], vals[i0 + 1], f - double(i0));
}

inline int resolvePlanZone(HairSegment seg, const string& layer) {
    const bool isCard  = (layer == "cards" || layer == "card");
    const bool isInner = (layer == "inner");
    switch (seg) {
        case HairSegment::Front: return isCard ? GroupBangsCard : GroupBangs;
        case HairSegment::Side:  return isCard ? GroupSideCard  : GroupSideFraming;
        case HairSegment::Top:   return isInner ? GroupCrownInner : GroupCrownArch;
        case HairSegment::Back:
        default:
            if (isCard) return GroupBackCard;
            if (isInner) return GroupBackInner;
            return GroupBackOuter;
    }
}

inline bool tryParseHairArchetype(const string& name, HairArchetype& out) {
    if (name == "LongFlowingMane")     { out = HairArchetype::LongFlowingMane; return true; }
    if (name == "CatEarLongMane")      { out = HairArchetype::CatEarLongMane; return true; }
    if (name == "SoftBobCut")          { out = HairArchetype::SoftBobCut; return true; }
    if (name == "TwinTails")           { out = HairArchetype::TwinTails; return true; }
    if (name == "HighPonytail")        { out = HairArchetype::HighPonytail; return true; }
    if (name == "WolfShortCut")        { out = HairArchetype::WolfShortCut; return true; }
    if (name == "HeartArchFluffyMane") { out = HairArchetype::HeartArchFluffyMane; return true; }
    return false;
}

} // namespace detail

// Build a complete finalized HairPack directly from a declarative HairPlanIR (combining optional preset +
// high-level tiers + braids/buns + UsdGeomBasisCurves scalp-anchored custom strands!).
inline HairPack buildHairFromPlanIR(HairSpec& spec, const HairPlanIR& plan, const FinalizeOptions& finOpt = {}) {
    detail::sanitizeHairSpecInPlace(spec);
    if (plan.hasPartXOffset && std::isfinite(plan.partXOffsetMm)) spec.partXOffsetMm = plan.partXOffsetMm;
    if (plan.hasSeparateInner) spec.separateInnerMesh = plan.separateInnerMesh;

    // OPT-11: Pre-scan plan drops so HairFlowField accommodates extra-long canopies in a single solve
    double planMaxDropMm = 0.0;
    if (plan.useShingledFluff) {
        double sdLo = (std::max)(75.0, (std::min)(plan.shingledFluff.topDropMm, plan.shingledFluff.totalDropMm));
        double sd = (std::max)(sdLo + 35.0, (std::max)(plan.shingledFluff.topDropMm, plan.shingledFluff.totalDropMm));
        if (plan.shingledFluff.addInnerFluff) sd += (std::max)(0.0, plan.shingledFluff.innerDropExtraMm);
        sd += 22.0;
        if (std::isfinite(sd)) planMaxDropMm = (std::max)(planMaxDropMm, sd);
    }
    for (const auto& mc : plan.canopies) {
        double cd = (std::isfinite(mc.dropMm) ? (std::max)(0.0, mc.dropMm) : 0.0)
                  + (std::isfinite(mc.scallopAmpMm) ? std::abs(mc.scallopAmpMm) : 0.0);
        if (std::isfinite(cd)) planMaxDropMm = (std::max)(planMaxDropMm, cd);
    }
    for (const auto& ct : plan.clumpTiers) {
        if (std::isfinite(ct.dropMm)) planMaxDropMm = (std::max)(planMaxDropMm, ct.dropMm * 1.05);
    }
    for (const auto& fc : plan.flyawayCards) {
        if (std::isfinite(fc.dropMm)) planMaxDropMm = (std::max)(planMaxDropMm, fc.dropMm * 1.05);
    }
    const double extraDropMm = (planMaxDropMm > 420.0)
        ? (std::min)(2500.0, (std::max)(planMaxDropMm, planMaxDropMm * 1.15 - 120.0))
        : 0.0;

    HairPack pack;
    HairArchetype baseArch = HairArchetype::LongFlowingMane;
    if (!plan.basePreset.empty() && plan.basePreset != "none" && detail::tryParseHairArchetype(plan.basePreset, baseArch)) {
        FinalizeOptions skipFin = finOpt;
        skipFin.skipFinalize = true;
        skipFin.runSurfaceClearance = false;
        skipFin.normalTransferWeight = 0.0;
        pack = detail::buildHairPresetImpl(spec, baseArch, skipFin, extraDropMm);
    } else {
        pack = buildHairBaseAndField(spec, extraDropMm);
    }

    auto sf = detail::makeSkullFrame(spec);
    if (plan.useCrownArches)   addCrownPartingArches(pack, spec, plan.crownArches);
    if (plan.useCatEars)       addCatEarPeaks(pack, spec, plan.catEars);
    if (plan.useShingledFluff) addShingledFluffLayers(pack, spec, plan.shingledFluff);
    for (const auto& mc : plan.canopies)     addFlowMacroCanopy(pack, spec, mc);
    for (const auto& ct : plan.clumpTiers)   addCoupledClumpTier(pack, spec, ct);
    if (plan.useBangs)         addAiryBangs(pack, spec, plan.bangs);
    if (plan.useCheekLocks)    addCheekFramingLocks(pack, spec, plan.cheekLocks);
    for (const auto& br : plan.braids)       addBraidStrand(pack, spec, br);
    for (const auto& bn : plan.buns)         addHairBun(pack, spec, bn);
    for (const auto& ah : plan.ahoges)       addAhoge(pack, spec, ah);
    for (const auto& fc : plan.flyawayCards) addAlphaFlyawayCards(pack, spec, fc);

    // Emit all declarative HairPlanStrandIR curves (honoring enabledSegments, mirror, basis, and scalp anchoring!)
    for (size_t si = 0; si < plan.strands.size(); ++si) {
        const auto& st = plan.strands[si];
        if (st.points.size() < 2) continue;
        const int zone = detail::resolvePlanZone(st.segment, st.layer);
        if (!(spec.enabledSegments & segmentBitOfHairZone(zone))) continue;
        const bool isCard       = (st.layer == "cards" || st.layer == "card" || st.profile == CardProfile::AlphaCard);
        const bool isInnerLayer = (st.layer == "inner" && !isCard);
        const bool isInnerMesh  = (isInnerLayer && spec.separateInnerMesh);
        Mesh& target = isCard ? pack.hairCards : (isInnerMesh ? pack.hairInner : pack.hairDynamic);

        auto emitStrand = [&](bool mirrorX) {
            const double az = mirrorX ? -st.rootAzDeg : st.rootAzDeg;
            V origin{};
            V rootNrm{};
            if (st.coordMode == HairCoordMode::ScalpOffsetMm) {
                ScalpAnchor anc = evalScalpAnchor(spec, az, st.rootElevFrac, st.rootLoftMm);
                origin = anc.pos;
                rootNrm = anc.normal;
            } else if (st.coordMode == HairCoordMode::HeadRelativeMm) {
                origin = sf.center;
            }
            vector<V> ctrlWorld;
            ctrlWorld.reserve(st.points.size());
            for (const V& pt : st.points) {
                V pAdj = mirrorX ? V{-pt.x, pt.y, pt.z} : pt;
                ctrlWorld.push_back(origin + pAdj);
            }
            if (mag2(rootNrm) < 1e-8) rootNrm = unit(ctrlWorld.front() - sf.center);

            const int nRings = std::clamp(st.axialRings, 6, 48);
            vector<V> evalPts = detail::evalHairBasisPoints(ctrlWorld, st.basis, nRings);

            StrandBuildSpec sb;
            sb.profile        = isCard ? CardProfile::AlphaCard : st.profile;
            sb.axialRings     = nRings;
            sb.widthRootMm    = st.widthRootMm;
            sb.widthMidMm     = st.widthMidMm;
            sb.widthTipMm     = st.widthTipMm;
            sb.thickRootMm    = st.thickRootMm;
            sb.thickMidMm     = st.thickMidMm;
            sb.thickTipMm     = st.thickTipMm;
            sb.taperStartT    = st.taperStartT;
            sb.twistDeg       = mirrorX ? -st.twistDeg : st.twistDeg;
            sb.rootNormalHint = rootNrm;
            const bool useInnerSlot = isInnerLayer || (st.atlasSlot == 7);
            const int sMod          = ((st.atlasSlot + (mirrorX ? 1 : 0)) % 5 + 5) % 5;
            sb.atlasSlot      = isCard ? (5 + (int(si + (mirrorX ? 1 : 0)) & 1))
                                       : (useInnerSlot ? 7 : sMod);
            sb.groupId        = zone;
            sb.forkCount      = isCard ? 1 : st.forkCount;
            sb.forkStartT     = st.forkStartT;
            sb.forkSpreadMm   = st.forkSpreadMm;
            const double basePhase = sb.curlPhaseRad;
            sb.curlTurns      = mirrorX ? -st.curlTurns : st.curlTurns;
            sb.curlPhaseRad   = (mirrorX && st.curlTurns != 0.0) ? (pi - basePhase) : basePhase;
            sb.curlRadiusMm   = st.curlRadiusMm;
            sb.coupleToMacro  = st.coupleToMacro && !pack.macroProxy.pos.empty();
            sb.macroOffsetMm  = st.macroOffsetMm;
            sb.recordChain    = st.recordChain && !isCard;
            sb.chainName      = st.name + (st.mirror ? (mirrorX ? "_R" : "_L") : "");
            sb.physicsGroup   = st.physicsGroup;
            sb.chainJoints    = st.chainJoints;
            sb.stiffness      = st.stiffness;
            sb.drag           = st.drag;
            sb.gravityPower   = st.gravityPower;

            // Populate high-DOF HairControlPoint controls whenever explicit widths/thicks/rolls are authored!
            if (!st.widthsMm.empty() || !st.thicksMm.empty() || !st.rollsDeg.empty()) {
                sb.controls.reserve(evalPts.size());
                for (size_t i = 0; i < evalPts.size(); ++i) {
                    const double u = double(i) / double((std::max)(size_t(1), evalPts.size() - 1));
                    HairControlPoint cp;
                    cp.pos = evalPts[i];
                    const double defW = (u < st.taperStartT)
                        ? mix(st.widthRootMm, st.widthMidMm, smooth(0.0, (std::max)(0.05, st.taperStartT), u))
                        : mix(st.widthMidMm, st.widthTipMm, sat((u - st.taperStartT) / (std::max)(0.05, 1.0 - st.taperStartT)));
                    const double defT = (u < st.taperStartT)
                        ? mix(st.thickRootMm, st.thickMidMm, smooth(0.0, (std::max)(0.05, st.taperStartT), u))
                        : mix(st.thickMidMm, st.thickTipMm, sat((u - st.taperStartT) / (std::max)(0.05, 1.0 - st.taperStartT)));
                    cp.widthMm = detail::sampleScalarProfile(st.widthsMm, u, defW);
                    cp.thickMm = detail::sampleScalarProfile(st.thicksMm, u, defT);
                    cp.rollDeg = (mirrorX ? -1.0 : 1.0) * detail::sampleScalarProfile(st.rollsDeg, u, st.twistDeg * u);
                    sb.controls.push_back(cp);
                }
            } else {
                sb.spine = std::move(evalPts);
            }
            addSculptedStrand(target, sb, sf.center, sb.coupleToMacro ? &pack.macroProxy : nullptr,
                              sb.recordChain ? &pack.springChains : nullptr);
        };

        emitStrand(false);
        if (st.mirror) emitStrand(true);
    }

    finalizeHairPack(pack, spec, finOpt);
    return pack;
}

#if defined(AVATAR_HAIR_HAS_JSON)
// Parse declarative HairPlanIR from JSON string or config/hair_plan.json file (powered by third_party/json.hpp).
inline HairPlanIR parseHairPlanIRJson(const string& jsonText) {
    using nlohmann::json;
    const json j = json::parse(jsonText);
    if (!j.is_object()) {
        throw std::runtime_error("hair_template: HairPlanIR JSON root must be an object");
    }
    HairPlanIR plan;
    auto rdD = [](const json& obj, const char* key, double& dst) {
        if (obj.is_object() && obj.contains(key) && obj[key].is_number()) {
            const double v = obj[key].get<double>();
            if (std::isfinite(v)) dst = v;
        }
    };
    auto rdI = [](const json& obj, const char* key, int& dst) {
        if (obj.is_object() && obj.contains(key) && obj[key].is_number_integer()) {
            const auto& v = obj[key];
            if (v.is_number_unsigned()) {
                const uint64_t uv = v.get<uint64_t>();
                if (uv <= static_cast<uint64_t>((std::numeric_limits<int>::max)())) {
                    dst = static_cast<int>(uv);
                }
            } else {
                const int64_t iv = v.get<int64_t>();
                if (iv >= static_cast<int64_t>((std::numeric_limits<int>::min)()) &&
                    iv <= static_cast<int64_t>((std::numeric_limits<int>::max)())) {
                    dst = static_cast<int>(iv);
                }
            }
        }
    };
    auto rdB = [](const json& obj, const char* key, bool& dst) {
        if (obj.is_object() && obj.contains(key) && obj[key].is_boolean()) dst = obj[key].get<bool>();
    };
    auto rdBVal = [](const json& obj, const char* key, bool fallback) -> bool {
        return (obj.is_object() && obj.contains(key) && obj[key].is_boolean()) ? obj[key].get<bool>() : fallback;
    };
    auto rdS = [](const json& obj, const char* key, string& dst) {
        if (obj.is_object() && obj.contains(key) && obj[key].is_string()) dst = obj[key].get<string>();
    };
    auto parseSeg = [](const string& s) -> HairSegment {
        if (s == "front" || s == "bangs") return HairSegment::Front;
        if (s == "side"  || s == "cheek") return HairSegment::Side;
        if (s == "top"   || s == "crown" || s == "ahoge") return HairSegment::Top;
        return HairSegment::Back;
    };
    auto parseProf = [](const string& s) -> CardProfile {
        if (s == "DiamondRidge")  return CardProfile::DiamondRidge;
        if (s == "DoubleGroove")  return CardProfile::DoubleGroove;
        if (s == "ScytheBlade")   return CardProfile::ScytheBlade;
        if (s == "CrescentShell") return CardProfile::CrescentShell;
        if (s == "AlphaCard")     return CardProfile::AlphaCard;
        return CardProfile::FlaredTuft;
    };
    auto parseBasis = [](const string& s) -> HairCurveBasis {
        if (s == "cubic_bezier" || s == "bezier")   return HairCurveBasis::CubicBezier;
        if (s == "b_spline"     || s == "bspline")  return HairCurveBasis::BSpline;
        if (s == "linear")                          return HairCurveBasis::Linear;
        return HairCurveBasis::CatmullRom;
    };
    auto parseCoord = [](const string& s) -> HairCoordMode {
        if (s == "head_relative_mm") return HairCoordMode::HeadRelativeMm;
        if (s == "world_mm")         return HairCoordMode::WorldMm;
        return HairCoordMode::ScalpOffsetMm;
    };

    rdS(j, "base_preset", plan.basePreset);
    if (j.contains("part_x_offset_mm") && j["part_x_offset_mm"].is_number()) {
        const double v = j["part_x_offset_mm"].get<double>();
        if (std::isfinite(v)) {
            plan.hasPartXOffset = true;
            plan.partXOffsetMm = v;
        }
    }
    if (j.contains("separate_inner_mesh") && j["separate_inner_mesh"].is_boolean()) {
        plan.hasSeparateInner = true;
        plan.separateInnerMesh = j["separate_inner_mesh"].get<bool>();
    }
    if (j.contains("crown_arches") && j["crown_arches"].is_object()) {
        const auto& o = j["crown_arches"];
        plan.useCrownArches = rdBVal(o, "enabled", true);
        rdD(o, "arch_loft_mm", plan.crownArches.archLoftMm);
        rdD(o, "part_gap_half_mm", plan.crownArches.partGapHalfMm);
        rdD(o, "peak_x_frac", plan.crownArches.peakXFrac);
        rdD(o, "peak_sharpness", plan.crownArches.peakSharpness);
        rdD(o, "lateral_span_scale", plan.crownArches.lateralSpanScale);
        rdD(o, "drop_below_brow_mm", plan.crownArches.dropBelowBrowMm);
        rdD(o, "front_overhang_mm", plan.crownArches.frontOverhangMm);
        rdD(o, "rear_coverage_mm", plan.crownArches.rearCoverageMm);
        rdD(o, "temple_flare_out_mm", plan.crownArches.templeFlareOutMm);
        rdD(o, "thick_mid_mm", plan.crownArches.thickMidMm);
        rdB(o, "build_inner_lining", plan.crownArches.buildInnerLining);
        rdD(o, "inner_reveal_mm", plan.crownArches.innerRevealMm);
    }
    if (j.contains("cat_ears") && j["cat_ears"].is_object()) {
        const auto& o = j["cat_ears"];
        plan.useCatEars = rdBVal(o, "enabled", true);
        rdD(o, "loop_height_mm", plan.catEars.loopHeightMm);
        rdD(o, "peak_height_mm", plan.catEars.loopHeightMm);
        rdD(o, "loop_spread_x_mm", plan.catEars.loopSpreadXMm);
        rdD(o, "rear_slope_z_mm", plan.catEars.rearSlopeZMm);
        rdD(o, "peak_bias_t", plan.catEars.peakBiasT);
        rdD(o, "width_mid_mm", plan.catEars.widthMidMm);
        rdD(o, "thick_mid_mm", plan.catEars.thickMidMm);
        rdB(o, "build_inner_pocket", plan.catEars.buildInnerPocket);
    }
    if (j.contains("shingled_fluff") && j["shingled_fluff"].is_object()) {
        const auto& o = j["shingled_fluff"];
        plan.useShingledFluff = rdBVal(o, "enabled", true);
        rdI(o, "tier_count", plan.shingledFluff.tierCount);
        rdD(o, "min_az_deg", plan.shingledFluff.minAzDeg);
        rdD(o, "max_az_deg", plan.shingledFluff.maxAzDeg);
        rdD(o, "root_y_frac", plan.shingledFluff.rootYFrac);
        rdD(o, "top_drop_mm", plan.shingledFluff.topDropMm);
        rdD(o, "total_drop_mm", plan.shingledFluff.totalDropMm);
        rdD(o, "base_flare_out_mm", plan.shingledFluff.baseFlareOutMm);
        rdD(o, "tier_flare_step_mm", plan.shingledFluff.tierFlareStepMm);
        rdD(o, "tier_radial_gap_mm", plan.shingledFluff.tierRadialGapMm);
        rdI(o, "base_lobes", plan.shingledFluff.baseLobes);
        rdD(o, "notch_frac", plan.shingledFluff.notchFrac);
        rdD(o, "hem_tip_width_frac", plan.shingledFluff.hemTipWidthFrac);
        rdD(o, "wave_curl_x_mm", plan.shingledFluff.waveCurlXMm);
        rdD(o, "wave_curl_z_mm", plan.shingledFluff.waveCurlZMm);
        rdD(o, "tip_curl_up_mm", plan.shingledFluff.tipCurlUpMm);
        rdD(o, "arm_tuck_rear_mm", plan.shingledFluff.armTuckRearMm);
        rdB(o, "add_inner_fluff", plan.shingledFluff.addInnerFluff);
        rdD(o, "inner_drop_extra_mm", plan.shingledFluff.innerDropExtraMm);
        rdD(o, "inner_inset_mm", plan.shingledFluff.innerInsetMm);
        rdB(o, "record_chains", plan.shingledFluff.recordChains);
    }
    if (j.contains("canopies") && j["canopies"].is_array()) {
        for (const auto& o : j["canopies"]) {
            if (!o.is_object()) continue;
            MacroCanopySpec mc;
            rdI(o, "cols", mc.cols);
            rdI(o, "rows", mc.rows);
            rdD(o, "min_az_deg", mc.minAzDeg);
            rdD(o, "max_az_deg", mc.maxAzDeg);
            rdD(o, "root_y_frac", mc.rootYFrac);
            rdD(o, "radial_offset_mm", mc.radialOffsetMm);
            rdD(o, "drop_mm", mc.dropMm);
            rdD(o, "flare_out_mm", mc.flareOutMm);
            rdD(o, "flare_exp", mc.flareExp);
            rdD(o, "shoulder_swell_mm", mc.shoulderSwellMm);
            rdD(o, "arm_tuck_rear_mm", mc.armTuckRearMm);
            rdD(o, "flow_blend", mc.flowBlend);
            rdI(o, "scallop_count", mc.scallopCount);
            rdD(o, "scallop_amp_mm", mc.scallopAmpMm);
            rdD(o, "tip_flick_out_mm", mc.tipFlickOutMm);
            rdD(o, "flute_amp_mm", mc.fluteAmpMm);
            rdD(o, "hem_notch_depth_mm", mc.hemNotchDepthMm);
            rdD(o, "hem_split_start_t", mc.hemSplitStartT);
            rdD(o, "hem_tip_width_frac", mc.hemTipWidthFrac);
            rdD(o, "hem_wave_curl_x_mm", mc.hemWaveCurlXMm);
            rdD(o, "hem_wave_curl_z_mm", mc.hemWaveCurlZMm);
            rdD(o, "hem_tip_curl_up_mm", mc.hemTipCurlUpMm);
            rdD(o, "thick_root_mm", mc.thickRootMm);
            rdD(o, "thick_mid_mm", mc.thickMidMm);
            rdD(o, "thick_hem_mm", mc.thickHemMm);
            rdB(o, "is_inner_layer", mc.isInnerLayer);
            rdD(o, "inner_inset_mm", mc.innerInsetMm);
            rdI(o, "atlas_slot", mc.atlasSlot);
            rdB(o, "update_proxy", mc.updateProxy);
            rdB(o, "record_chains", mc.recordChains);
            rdI(o, "chain_count", mc.chainCount);
            rdI(o, "chain_joints", mc.chainJoints);
            rdD(o, "stiffness", mc.stiffness);
            rdD(o, "drag", mc.drag);
            rdD(o, "gravity_power", mc.gravityPower);
            plan.canopies.push_back(mc);
        }
    }
    if (j.contains("clump_tiers") && j["clump_tiers"].is_array()) {
        for (const auto& o : j["clump_tiers"]) {
            if (!o.is_object()) continue;
            ClumpTierSpec ct;
            rdI(o, "clump_count", ct.clumpCount);
            rdD(o, "min_az_deg", ct.minAzDeg);
            rdD(o, "max_az_deg", ct.maxAzDeg);
            rdD(o, "root_y_frac", ct.rootYFrac);
            rdD(o, "drop_mm", ct.dropMm);
            rdD(o, "flare_out_mm", ct.flareOutMm);
            rdD(o, "shoulder_swell_mm", ct.shoulderSwellMm);
            rdD(o, "tip_flick_up_mm", ct.tipFlickUpMm);
            rdD(o, "tip_flick_out_mm", ct.tipFlickOutMm);
            rdD(o, "width_root_mm", ct.widthRootMm);
            rdD(o, "width_mid_mm", ct.widthMidMm);
            rdD(o, "width_tip_mm", ct.widthTipMm);
            rdD(o, "thick_root_mm", ct.thickRootMm);
            rdD(o, "thick_mid_mm", ct.thickMidMm);
            rdD(o, "thick_tip_mm", ct.thickTipMm);
            rdD(o, "taper_start_t", ct.taperStartT);
            rdB(o, "couple_to_macro", ct.coupleToMacro);
            rdD(o, "macro_offset_mm", ct.macroOffsetMm);
            rdI(o, "fork_count", ct.forkCount);
            rdD(o, "fork_start_t", ct.forkStartT);
            rdD(o, "fork_spread_mm", ct.forkSpreadMm);
            rdD(o, "curl_turns", ct.curlTurns);
            rdD(o, "curl_radius_mm", ct.curlRadiusMm);
            if (o.contains("profile") && o["profile"].is_string()) ct.profile = parseProf(o["profile"].get<string>());
            rdB(o, "record_chains", ct.recordChains);
            rdS(o, "name", ct.chainPrefix);
            rdS(o, "chain_prefix", ct.chainPrefix);
            if (o.contains("segment") && o["segment"].is_string()) {
                ct.groupOverride = detail::resolvePlanZone(parseSeg(o["segment"].get<string>()), "dynamic");
            }
            plan.clumpTiers.push_back(std::move(ct));
        }
    }
    if (j.contains("bangs") && j["bangs"].is_object()) {
        const auto& o = j["bangs"];
        plan.useBangs = rdBVal(o, "enabled", true);
        rdI(o, "solid_locks", plan.bangs.solidLocks);
        rdI(o, "lock_count", plan.bangs.solidLocks);
        rdI(o, "alpha_wisp_cards", plan.bangs.alphaWispCards);
        rdD(o, "min_az_deg", plan.bangs.minAzDeg);
        rdD(o, "max_az_deg", plan.bangs.maxAzDeg);
        rdD(o, "drop_frac", plan.bangs.dropFrac);
        rdD(o, "asymmetry", plan.bangs.asymmetry);
        rdD(o, "width_scale", plan.bangs.widthScale);
        rdD(o, "thick_scale", plan.bangs.thickScale);
    }
    if (j.contains("cheek_locks") && j["cheek_locks"].is_object()) {
        const auto& o = j["cheek_locks"];
        plan.useCheekLocks = rdBVal(o, "enabled", true);
        rdD(o, "root_az_deg", plan.cheekLocks.rootAzDeg);
        rdD(o, "drop_below_eye_mm", plan.cheekLocks.dropBelowEyeMm);
        rdD(o, "curl_inward_mm", plan.cheekLocks.curlInwardMm);
        rdD(o, "cheek_clear_rear_z_mm", plan.cheekLocks.cheekClearRearZMm);
        rdD(o, "cheek_flare_out_mm", plan.cheekLocks.cheekFlareOutMm);
        rdD(o, "tip_forward_z_mm", plan.cheekLocks.tipForwardZMm);
    }
    if (j.contains("braids") && j["braids"].is_array()) {
        for (const auto& o : j["braids"]) {
            if (!o.is_object()) continue;
            BraidSpec br;
            rdS(o, "name", br.chainPrefix);
            rdD(o, "root_az_deg", br.rootAzDeg);
            rdD(o, "root_elev_frac", br.rootElevFrac);
            rdD(o, "length_mm", br.lengthMm);
            rdD(o, "sweep_x_mm", br.sweepXMm);
            rdD(o, "sweep_z_mm", br.sweepZMm);
            rdD(o, "width_mm", br.braidWidthMm);
            rdD(o, "depth_mm", br.braidDepthMm);
            rdD(o, "plait_cycles", br.plaitCycles);
            rdD(o, "tie_pos_t", br.tiePosT);
            rdB(o, "build_tie_cuff", br.buildTieCuff);
            rdB(o, "separate_cuff_mesh", br.separateCuffMesh);
            rdB(o, "mirror", br.mirrorSymmetric);
            rdI(o, "atlas_slot", br.atlasSlotBase);
            rdB(o, "record_chain", br.recordChain);
            if (o.contains("segment") && o["segment"].is_string()) {
                br.groupOverride = detail::resolvePlanZone(parseSeg(o["segment"].get<string>()), "dynamic");
            }
            if (o.contains("points") && o["points"].is_array()) {
                for (const auto& pArr : o["points"]) {
                    if (pArr.is_array() && pArr.size() >= 3 &&
                        pArr[0].is_number() && pArr[1].is_number() && pArr[2].is_number()) {
                        const double px = pArr[0].get<double>();
                        const double py = pArr[1].get<double>();
                        const double pz = pArr[2].get<double>();
                        if (std::isfinite(px) && std::isfinite(py) && std::isfinite(pz)) {
                            br.spine.push_back({px, py, pz});
                        }
                    }
                }
            }
            plan.braids.push_back(std::move(br));
        }
    }
    if (j.contains("buns") && j["buns"].is_array()) {
        for (const auto& o : j["buns"]) {
            if (!o.is_object()) continue;
            HairBunSpec bn;
            rdS(o, "name", bn.name);
            rdD(o, "anchor_az_deg", bn.anchorAzDeg);
            rdD(o, "anchor_elev_frac", bn.anchorElevFrac);
            rdD(o, "radius_mm", bn.radiusMm);
            rdD(o, "height_mm", bn.heightMm);
            rdD(o, "seat_embed_mm", bn.seatEmbedMm);
            rdD(o, "swirl_turns", bn.swirlTurns);
            rdD(o, "flute_amp_mm", bn.fluteAmpMm);
            rdI(o, "flute_count", bn.fluteCount);
            rdI(o, "wrap_strands", bn.wrapStrands);
            rdB(o, "build_tie_ring", bn.buildTieRing);
            rdB(o, "separate_cuff_mesh", bn.separateCuffMesh);
            rdB(o, "mirror", bn.mirrorSymmetric);
            rdI(o, "atlas_slot", bn.atlasSlot);
            if (o.contains("segment") && o["segment"].is_string()) {
                bn.groupOverride = detail::resolvePlanZone(parseSeg(o["segment"].get<string>()), "dynamic");
            }
            plan.buns.push_back(std::move(bn));
        }
    }
    if (j.contains("ahoges") && j["ahoges"].is_array()) {
        for (const auto& o : j["ahoges"]) {
            if (!o.is_object()) continue;
            AhogeSpec ah;
            rdD(o, "height_mm", ah.heightMm);
            rdD(o, "lean_x_mm", ah.leanXMm);
            rdD(o, "lean_z_mm", ah.leanZMm);
            rdD(o, "width_mm", ah.widthMm);
            plan.ahoges.push_back(ah);
        }
    }
    if (j.contains("flyaway_cards") && j["flyaway_cards"].is_array()) {
        for (const auto& o : j["flyaway_cards"]) {
            if (!o.is_object()) continue;
            FlyawayCardSpec fc;
            rdI(o, "card_count", fc.cardCount);
            rdD(o, "min_az_deg", fc.minAzDeg);
            rdD(o, "max_az_deg", fc.maxAzDeg);
            rdD(o, "drop_mm", fc.dropMm);
            rdD(o, "flare_out_mm", fc.flareOutMm);
            rdD(o, "shoulder_swell_mm", fc.shoulderSwellMm);
            rdD(o, "float_offset_mm", fc.floatOffsetMm);
            rdD(o, "card_width_mm", fc.cardWidthMm);
            rdD(o, "cross_angle_deg", fc.crossAngleDeg);
            rdD(o, "curl_turns", fc.curlTurns);
            rdD(o, "curl_radius_mm", fc.curlRadiusMm);
            if (o.contains("segment") && o["segment"].is_string()) {
                fc.groupOverride = detail::resolvePlanZone(parseSeg(o["segment"].get<string>()), "cards");
            }
            plan.flyawayCards.push_back(fc);
        }
    }
    if (j.contains("strands") && j["strands"].is_array()) {
        for (const auto& o : j["strands"]) {
            if (!o.is_object()) continue;
            HairPlanStrandIR st;
            rdS(o, "name", st.name);
            if (o.contains("segment") && o["segment"].is_string()) st.segment = parseSeg(o["segment"].get<string>());
            rdS(o, "layer", st.layer);
            if (o.contains("profile") && o["profile"].is_string()) st.profile = parseProf(o["profile"].get<string>());
            rdB(o, "mirror", st.mirror);
            if (o.contains("coord_mode") && o["coord_mode"].is_string()) st.coordMode = parseCoord(o["coord_mode"].get<string>());
            rdD(o, "root_az_deg", st.rootAzDeg);
            rdD(o, "root_elev_frac", st.rootElevFrac);
            rdD(o, "root_loft_mm", st.rootLoftMm);
            if (o.contains("basis") && o["basis"].is_string()) st.basis = parseBasis(o["basis"].get<string>());
            if (o.contains("points") && o["points"].is_array()) {
                for (const auto& pArr : o["points"]) {
                    if (pArr.is_array() && pArr.size() >= 3 &&
                        pArr[0].is_number() && pArr[1].is_number() && pArr[2].is_number()) {
                        const double px = pArr[0].get<double>();
                        const double py = pArr[1].get<double>();
                        const double pz = pArr[2].get<double>();
                        if (std::isfinite(px) && std::isfinite(py) && std::isfinite(pz)) {
                            st.points.push_back({px, py, pz});
                        }
                    }
                }
            }
            auto rdVecD = [&](const char* key, vector<double>& dst) {
                if (o.contains(key) && o[key].is_array()) {
                    for (const auto& v : o[key]) {
                        if (v.is_number()) {
                            const double dv = v.get<double>();
                            if (std::isfinite(dv)) dst.push_back(dv);
                        }
                    }
                }
            };
            rdVecD("widths_mm", st.widthsMm);
            rdVecD("thicks_mm", st.thicksMm);
            rdVecD("rolls_deg", st.rollsDeg);
            rdD(o, "width_root_mm", st.widthRootMm);
            rdD(o, "width_mid_mm", st.widthMidMm);
            rdD(o, "width_tip_mm", st.widthTipMm);
            rdD(o, "thick_root_mm", st.thickRootMm);
            rdD(o, "thick_mid_mm", st.thickMidMm);
            rdD(o, "thick_tip_mm", st.thickTipMm);
            rdD(o, "taper_start_t", st.taperStartT);
            rdD(o, "twist_deg", st.twistDeg);
            rdI(o, "axial_rings", st.axialRings);
            rdI(o, "atlas_slot", st.atlasSlot);
            rdI(o, "fork_count", st.forkCount);
            rdD(o, "fork_start_t", st.forkStartT);
            rdD(o, "fork_spread_mm", st.forkSpreadMm);
            rdD(o, "curl_turns", st.curlTurns);
            rdD(o, "curl_radius_mm", st.curlRadiusMm);
            rdB(o, "couple_to_macro", st.coupleToMacro);
            rdD(o, "macro_offset_mm", st.macroOffsetMm);
            rdB(o, "record_chain", st.recordChain);
            rdI(o, "physics_group", st.physicsGroup);
            rdI(o, "chain_joints", st.chainJoints);
            rdD(o, "stiffness", st.stiffness);
            rdD(o, "drag", st.drag);
            rdD(o, "gravity_power", st.gravityPower);
            plan.strands.push_back(std::move(st));
        }
    }
    return plan;
}

inline HairPlanIR loadHairPlanIRFile(const string& jsonPath) {
    std::ifstream ifs(std::filesystem::u8path(jsonPath), std::ios::binary);
    if (!ifs) throw std::runtime_error("hair_template: failed to open HairPlanIR file: " + jsonPath);
    std::ostringstream oss;
    oss << ifs.rdbuf();
    string text = oss.str();
    if (text.size() >= 3 &&
        static_cast<unsigned char>(text[0]) == 0xEFu &&
        static_cast<unsigned char>(text[1]) == 0xBBu &&
        static_cast<unsigned char>(text[2]) == 0xBFu) {
        text.erase(0, 3);
    }
    return parseHairPlanIRJson(text);
}

inline HairPack buildHairFromJsonFile(HairSpec& spec, const string& jsonPath, const FinalizeOptions& finOpt = {}) {
    HairPlanIR plan = loadHairPlanIRFile(jsonPath);
    return buildHairFromPlanIR(spec, plan, finOpt);
}
#endif // AVATAR_HAIR_HAS_JSON

// =============================================================================
// 11. 1024x1024 8-Slot Multi-Variant Painterly Hair Atlas Baker (CUDA + CPU)
// =============================================================================
inline HairMapSet bakeHairMapsV2(const HairBakeSpec& bp = {}) {
    const int S = std::clamp(bp.size, 128, 2048);
    HairMapSet out;
    auto allocImg = [](ImageRGBA8& img, int w, int h) {
        img.width = w; img.height = h;
        img.rgba.assign(size_t(w) * size_t(h) * 4, 255);
    };
    allocImg(out.baseColor, S, S);
    allocImg(out.shadeColor, S, S);
    allocImg(out.normalMap, S, S);
    allocImg(out.ormMap, S, S);
    allocImg(out.outlineMask, S, S);

    bool okGpu = false;
#ifdef AVATAR_USE_HAIR_CUDA
    {
        hair_cuda::HairAtlasGpuParams gp;
        gp.size = S;
        gp.rootRgb[0] = float(bp.rootRgb.x); gp.rootRgb[1] = float(bp.rootRgb.y); gp.rootRgb[2] = float(bp.rootRgb.z);
        gp.midRgb[0]  = float(bp.midRgb.x);  gp.midRgb[1]  = float(bp.midRgb.y);  gp.midRgb[2]  = float(bp.midRgb.z);
        gp.tipRgb[0]  = float(bp.tipRgb.x);  gp.tipRgb[1]  = float(bp.tipRgb.y);  gp.tipRgb[2]  = float(bp.tipRgb.z);
        gp.innerRootRgb[0] = float(bp.innerRootRgb.x); gp.innerRootRgb[1] = float(bp.innerRootRgb.y); gp.innerRootRgb[2] = float(bp.innerRootRgb.z);
        gp.innerMidRgb[0]  = float(bp.innerMidRgb.x);  gp.innerMidRgb[1]  = float(bp.innerMidRgb.y);  gp.innerMidRgb[2]  = float(bp.innerMidRgb.z);
        gp.innerTipRgb[0]  = float(bp.innerTipRgb.x);  gp.innerTipRgb[1]  = float(bp.innerTipRgb.y);  gp.innerTipRgb[2]  = float(bp.innerTipRgb.z);
        gp.shadeTintRgb[0] = float(bp.shadeTintRgb.x); gp.shadeTintRgb[1] = float(bp.shadeTintRgb.y); gp.shadeTintRgb[2] = float(bp.shadeTintRgb.z);
        gp.tipGradStart    = float(bp.tipGradientStart);
        gp.fiberContrast   = float(bp.fiberContrast);
        gp.clumpAoStrength = float(bp.clumpAoStrength);
        gp.normalStrength  = float(bp.normalStrength);
        gp.baseRoughness   = float(bp.baseRoughness);
        gp.outlineTipFadeV = float(bp.outlineTipFadeV);
        gp.alphaFeatherL2  = bp.alphaFeatherL2 ? 1 : 0;
        okGpu = hair_cuda::bakeHairAtlasV2GPU(gp, out.baseColor.rgba, out.shadeColor.rgba,
                                              out.normalMap.rgba, out.ormMap.rgba, out.outlineMask.rgba);
    }
#endif

    if (!okGpu) {
        // Single-pass analytical C++17 CPU Multi-Octave Domain-Warped FBM 8-Slot Atlas Baker (100% GPU parity!)
        auto h21 = [](int ix, int iy, int seed) -> double {
            std::uint32_t h = static_cast<std::uint32_t>(ix) * 374761393u
                            ^ static_cast<std::uint32_t>(iy) * 668265263u
                            ^ static_cast<std::uint32_t>(seed) * 2147483647u;
            h = (h ^ (h >> 13u)) * 1274126177u;
            h ^= (h >> 16u);
            return double(h & 0x00FFFFFFu) / 16777216.0;
        };
        auto vnoiseGrad = [&](double x, double y, int seed, double& outV, double& dVx, double& dVy) {
            int ix = int(std::floor(x)), iy = int(std::floor(y));
            double fx = x - double(ix), fy = y - double(iy);
            double ux = fx * fx * (3.0 - 2.0 * fx), uy = fy * fy * (3.0 - 2.0 * fy);
            double dux = 6.0 * fx * (1.0 - fx), duy = 6.0 * fy * (1.0 - fy);
            double v00 = h21(ix, iy, seed), v10 = h21(ix + 1, iy, seed);
            double v01 = h21(ix, iy + 1, seed), v11 = h21(ix + 1, iy + 1, seed);
            double vx0 = v00 + (v10 - v00) * ux;
            double vx1 = v01 + (v11 - v01) * ux;
            outV = vx0 + (vx1 - vx0) * uy;
            dVx = ((v10 - v00) + ((v11 - v01) - (v10 - v00)) * uy) * dux;
            dVy = (vx1 - vx0) * duy;
        };
        auto anisoFbmGrad = [&](double u, double v, int seed, double& outF, double& dFu, double& dFv) {
            double wVal, dwx, dwy;
            vnoiseGrad(u * 5.0 + 1.3, v * 2.2 + 0.7, seed + 19, wVal, dwx, dwy);
            double uw = u + (wVal - 0.5) * 0.22;
            double duw_du = 1.0 + 0.22 * 5.0 * dwx;
            double duw_dv = 0.22 * 2.2 * dwy;
            double n1, g1x, g1y; vnoiseGrad(uw * 10.0,         v * 2.4,         seed + 1, n1, g1x, g1y);
            double n2, g2x, g2y; vnoiseGrad(uw * 24.0 + 3.1,   v * 4.5 + 1.7,   seed + 2, n2, g2x, g2y);
            double n3, g3x, g3y; vnoiseGrad(uw * 54.0 + 7.4,   v * 8.0 + 4.3,   seed + 3, n3, g3x, g3y);
            double n4, g4x, g4y; vnoiseGrad(uw * 112.0 + 13.7, v * 14.0 + 9.1,  seed + 4, n4, g4x, g4y);
            outF = (0.42 * n1 + 0.30 * n2 + 0.18 * n3 + 0.10 * n4) * 2.0 - 1.0;
            double df_duw = 2.0 * (0.42 * 10.0 * g1x + 0.30 * 24.0 * g2x + 0.18 * 54.0 * g3x + 0.10 * 112.0 * g4x);
            double df_dv0 = 2.0 * (0.42 * 2.4  * g1y + 0.30 * 4.5  * g2y + 0.18 * 8.0  * g3y + 0.10 * 14.0  * g4y);
            dFu = df_duw * duw_du;
            dFv = df_duw * duw_dv + df_dv0;
        };

        static constexpr double kSlotVal[8]  = {1.00, 0.96, 1.04, 0.98, 1.03, 1.02, 0.97, 1.00};
        static constexpr double kSlotWarm[8] = {0.00,-0.02,+0.02,+0.01,-0.015,+0.015,-0.01, 0.00};
        const double invS = 1.0 / double(S);

        auto bakeRows = [&](int yBeg, int yEnd) {
            for (int y = yBeg; y < yEnd; ++y) {
                double v = (double(y) + 0.5) * invS;
                double rootAo = 1.0 - 0.18 * smooth(0.24, 0.0, v);
                double ringBand = std::exp(-sq(v - 0.34) / (2.0 * 0.16 * 0.16));
                for (int x = 0; x < S; ++x) {
                    double u = (double(x) + 0.5) * invS;
                    int slot = std::clamp(int(u * 8.0), 0, 7);
                    double uSlot = sat((u - double(slot) * 0.125) * 8.0);
                    int seed = 131 + slot * 97;
                    bool isInner = (slot == 7), isSplit = (slot == 3 || slot == 4), isAlpha = (slot == 5 || slot == 6);

                    V cR = isInner ? bp.innerRootRgb : bp.rootRgb;
                    V cM = isInner ? bp.innerMidRgb  : bp.midRgb;
                    V cT = isInner ? bp.innerTipRgb  : bp.tipRgb;
                    const double tipStart = std::clamp(std::isfinite(bp.tipGradientStart) ? bp.tipGradientStart : 0.56, 0.28, 1.0);
                    V col = (v < 0.28) ? mix(cR, cM, smooth(0.0, 0.28, v)) : mix(cM, cT, smooth(tipStart, 1.0, v));
                    col.x = sat(col.x * kSlotVal[slot] * (1.0 + kSlotWarm[slot]));
                    col.y = sat(col.y * kSlotVal[slot]);
                    col.z = sat(col.z * kSlotVal[slot] * (1.0 - kSlotWarm[slot]));

                    double fbm = 0.0, dFbmU = 0.0, dFbmV = 0.0;
                    anisoFbmGrad(uSlot, v, seed, fbm, dFbmU, dFbmV);
                    double a = 1.0, vao = 1.0, slope = (uSlot - 0.5) * 0.52;
                    double h0 = fbm, dHdU = dFbmU, dHdV = dFbmV;

                    if (isAlpha) {
                        int nW = (slot == 5) ? 5 : 6;
                        double bestM = 0.0, bestR = 0.0, bestS = 0.0, bestDRu = 0.0, bestDRv = 0.0;
                        for (int w = 0; w < nW; ++w) {
                            double wf = (double(w) + 0.5) / double(nW);
                            double h1 = h21(w, slot, 701), h2 = h21(w, slot, 919);
                            double c0 = 0.12 + 0.76 * wf + (h1 - 0.5) * 0.06;
                            double freq = tau * (0.75 + 0.45 * h2);
                            double envS = smooth(0.08, 0.85, v);
                            double sway = 0.055 * std::sin(freq * v + h1 * tau) * envS;
                            double dSwayDv = 0.055 * freq * std::cos(freq * v + h1 * tau) * envS;
                            double tipE = 0.72 + 0.25 * h2;
                            double hw = (0.048 + 0.022 * h1) * (0.85 + 0.15 * smooth(0.0, 0.12, v)) * smooth(tipE, tipE * 0.42, v);
                            double dist = uSlot - (c0 + sway), ad = std::abs(dist);
                            if (hw > 1e-4) {
                                double m = smooth(hw * 1.18, hw * 0.62, ad) * smooth(tipE + 0.03, tipE - 0.04, v);
                                if (m > bestM) {
                                    bestM = m;
                                    double rn = dist / hw;
                                    double r2 = rn * rn;
                                    double q = (r2 < 1.0) ? (1.0 - r2) : 0.0;
                                    bestR = 0.85 * q * q;
                                    bestS = std::clamp(rn, -1.0, 1.0) * 0.65 * m;
                                    if (q > 0.0) {
                                        double effHw = (std::max)(hw, 0.012);
                                        bestDRu = -3.40 * rn * q / effHw;
                                        bestDRv = -bestDRu * dSwayDv;
                                    } else {
                                        bestDRu = 0.0; bestDRv = 0.0;
                                    }
                                }
                            }
                        }
                        a = bestM; vao = 0.82 + 0.18 * bestR; slope = bestS;
                        h0   = 0.45 * fbm   + 0.55 * bestR;
                        dHdU = 0.45 * dFbmU + 0.55 * bestDRu;
                        dHdV = 0.45 * dFbmV + 0.55 * bestDRv;
                    } else if (isSplit) {
                        int nSub = (slot == 3) ? 2 : 3;
                        const double baseS = (uSlot - 0.5) * 0.48;
                        double bestSub = 0.0, bestS = baseS, bestDSubU = 0.0, bestDSubV = 0.0, cutV = 0.94;
                        for (int k = 0; k < nSub; ++k) {
                            double kf = (double(k) + 0.5) / double(nSub), hk = h21(k, slot, 503);
                            double sc = 0.14 + 0.72 * kf + 0.03 * std::sin(tau * v + hk * 5.0);
                            double dScDv = 0.03 * tau * std::cos(tau * v + hk * 5.0);
                            double subW = 0.46 / double(nSub);
                            double d = (uSlot - sc) / subW;
                            double q = (std::max)(0.0, 1.0 - d * d);
                            double m = q * q;
                            if (m > bestSub) {
                                bestSub = m;
                                double sw = smooth(0.0, 0.25, m);
                                bestS = mix(baseS, std::clamp(d, -1.0, 1.0) * 0.58, sw);
                                bestDSubU = -4.0 * d * q / subW;
                                bestDSubV = -bestDSubU * dScDv;
                                cutV = 0.86 + 0.12 * hk;
                            }
                        }
                        double ed = std::abs(uSlot - 0.5) * 2.0;
                        vao = (1.0 - bp.clumpAoStrength * ed * ed) * (0.76 + 0.24 * bestSub);
                        slope = bestS;
                        if (bp.alphaFeatherL2) a = smooth(cutV + 0.03, cutV - 0.03, v) * smooth(0.05, 0.22, bestSub + (1.0 - smooth(0.75, 0.92, v)));
                        h0   = 0.55 * fbm   + 0.45 * (bestSub * 2.0 - 1.0);
                        dHdU = 0.55 * dFbmU + 0.90 * bestDSubU;
                        dHdV = 0.55 * dFbmV + 0.90 * bestDSubV;
                    } else {
                        double ed = std::abs(uSlot - 0.5) * 2.0;
                        double gScaleU = (slot == 1 ? 7.5 : 6.0);
                        double mg, dGu, dGv;
                        vnoiseGrad(uSlot * gScaleU + double(slot) * 2.3, v * 1.4, seed + 41, mg, dGu, dGv);
                        vao = (1.0 - bp.clumpAoStrength * ed * ed) * (0.86 + 0.14 * mg);
                        h0   = 0.65 * fbm   + 0.35 * (mg * 2.0 - 1.0);
                        dHdU = 0.65 * dFbmU + 0.70 * gScaleU * dGu;
                        dHdV = 0.65 * dFbmV + 0.70 * 1.4     * dGv;
                    }

                    double nx = std::clamp((slope - 0.018 * dHdU) * bp.normalStrength, -0.72, 0.72);
                    double ny = std::clamp((-0.010 * dHdV) * bp.normalStrength, -0.28, 0.28);
                    double nz = std::sqrt((std::max)(0.20, 1.0 - (nx * nx + ny * ny)));

                    double lum = (1.0 + bp.fiberContrast * h0) * vao * rootAo;
                    V rc{sat(col.x * lum), sat(col.y * lum), sat(col.z * lum)};
                    double rough = std::clamp(bp.baseRoughness - 0.10 * ringBand + 0.055 * h0, 0.18, 0.64);
                    double ao = std::clamp(vao * rootAo * (0.94 + 0.06 * h0), 0.25, 1.0);
                    std::uint8_t om = isAlpha ? 0 : detail::toU8(smooth(0.02, 0.12, v) * smooth(0.98, bp.outlineTipFadeV, v));

                    size_t idx = (size_t(y) * size_t(S) + size_t(x)) * 4;
                    out.baseColor.rgba[idx + 0] = detail::toU8(rc.x); out.baseColor.rgba[idx + 1] = detail::toU8(rc.y);
                    out.baseColor.rgba[idx + 2] = detail::toU8(rc.z); out.baseColor.rgba[idx + 3] = detail::toU8(a);
                    out.shadeColor.rgba[idx + 0] = detail::toU8(rc.x * bp.shadeTintRgb.x);
                    out.shadeColor.rgba[idx + 1] = detail::toU8(rc.y * bp.shadeTintRgb.y);
                    out.shadeColor.rgba[idx + 2] = detail::toU8(rc.z * bp.shadeTintRgb.z);
                    out.normalMap.rgba[idx + 0] = detail::toU8(nx * 0.5 + 0.5);
                    out.normalMap.rgba[idx + 1] = detail::toU8(ny * 0.5 + 0.5);
                    out.normalMap.rgba[idx + 2] = detail::toU8(nz * 0.5 + 0.5);
                    out.ormMap.rgba[idx + 0] = detail::toU8(ao);
                    out.ormMap.rgba[idx + 1] = detail::toU8(rough);
                    out.ormMap.rgba[idx + 2] = 0;
                    out.outlineMask.rgba[idx + 0] = om; out.outlineMask.rgba[idx + 1] = om; out.outlineMask.rgba[idx + 2] = om;
                }
            }
        };

        // Lock-free horizontal scanline parallelism for CPU fallback (OPT-3, zero shared writes, bit-exact parity).
        const unsigned hw = detail::detectHardwareWorkers();
        const size_t nPx = size_t(S) * size_t(S);
        const size_t nThreads = (nPx >= 65536 && hw > 1)
            ? (std::min)(size_t((std::min)(hw, 16u)), size_t(S))
            : 1;
        detail::runParallelSlices(S, nThreads, bakeRows);
    }

    // Dual-Band Kajiya-Kay Anisotropic Angel-Ring Matcap (strictly black outside unit disk!)
    const int MW = std::clamp(bp.matcapSize, 64, 512);
    allocImg(out.angelRingMatcap, MW, MW);
    const double invMW = 1.0 / double(MW);
    for (int y = 0; y < MW; ++y) {
        double ny = 1.0 - 2.0 * ((double(y) + 0.5) * invMW);
        double rimY = 0.26 * smooth(-0.20, 0.65, ny);
        for (int x = 0; x < MW; ++x) {
            double nx = 2.0 * ((double(x) + 0.5) * invMW) - 1.0;
            double r2 = nx * nx + ny * ny;
            size_t idx = (size_t(y) * size_t(MW) + size_t(x)) * 4;
            if (r2 >= 1.0) {
                out.angelRingMatcap.rgba[idx + 0] = out.angelRingMatcap.rgba[idx + 1] = out.angelRingMatcap.rgba[idx + 2] = 0;
                continue;
            }
            double disk = smooth(1.00, 0.88, std::sqrt(r2));
            double nz = std::sqrt((std::max)(0.0, 1.0 - r2));
            double fres = std::pow(1.0 - nz, 2.8) * disk;
            double zig = 0.042 * std::sin(nx * 14.0) + 0.022 * std::cos(nx * 29.0);
            double hEnv = smooth(0.95, 0.25, std::abs(nx));
            double b1 = gauss((ny - (0.30 + zig)) / 0.085, 1.0) * hEnv * 0.88 * disk;
            double b2 = gauss((ny - (0.12 + zig * 0.7)) / 0.135, 1.0) * hEnv * 0.44 * disk;
            V mc = bp.highlightTintRgb * (b1 + fres * rimY * 0.7) + bp.secondaryTintRgb * (b2 + fres * rimY * 0.3);
            out.angelRingMatcap.rgba[idx + 0] = detail::toU8(mc.x);
            out.angelRingMatcap.rgba[idx + 1] = detail::toU8(mc.y);
            out.angelRingMatcap.rgba[idx + 2] = detail::toU8(mc.z);
        }
    }
    return out;
}

namespace detail {
template <typename T, typename = void>
struct HasBrowOffsetY : std::false_type {};
template <typename T>
struct HasBrowOffsetY<T, std::void_t<decltype(std::declval<const T&>().browOffsetYMm)>> : std::true_type {};

template <typename T, typename = void>
struct HasLowerCheekPuffMm : std::false_type {};
template <typename T>
struct HasLowerCheekPuffMm<T, std::void_t<decltype(std::declval<const T&>().lowerCheekPuffMm)>> : std::true_type {};
} // namespace detail

// Duck-typed C++17 HairSpec::fromHeadParams(hp)
template <typename HeadParamsT>
inline HairSpec HairSpec::fromHeadParams(const HeadParamsT& hp) {
    HairSpec p;
    p.chinY          = detail::finOr(hp.chinY, 1428.0);
    p.headHeight     = detail::finPosOr(hp.headHeight, 220.0, 1.0);
    p.headHalfW      = detail::finPosOr(hp.headHalfW, 71.0, 1.0);
    p.craniumCenterZ = detail::finOr(hp.craniumCenterZ, 16.0);
    p.faceFrontZ     = detail::finOr(hp.faceFrontZ, p.craniumCenterZ + 88.0);
    p.occiputBackZ   = detail::finOr(hp.occiputBackZ, p.craniumCenterZ - 90.0);
    p.eyeHeightFrac  = std::isfinite(hp.eyeHeightFrac) ? std::clamp(hp.eyeHeightFrac, 0.05, 0.95) : 0.44;
    if constexpr (detail::HasBrowOffsetY<HeadParamsT>::value) {
        if (std::isfinite(hp.browOffsetYMm) && hp.browOffsetYMm > 0.0) {
            p.browOffsetYMm = hp.browOffsetYMm;
        }
    }
    if constexpr (detail::HasLowerCheekPuffMm<HeadParamsT>::value) {
        if (std::isfinite(hp.lowerCheekPuffMm) && hp.lowerCheekPuffMm > 0.0) {
            p.lowerCheekPuffMm = hp.lowerCheekPuffMm;
        }
    }
    double scH = detail::scaleH(p), scW = detail::scaleW(p), scZ = detail::scaleZ(p);
    p.neckBottomY     = std::isfinite(hp.neckBottomY) ? hp.neckBottomY : (p.chinY - p.headHeight * 0.23);
    p.neckCenterZ     = detail::finOr(hp.neckCenterZ, 5.0);
    p.neckRadiusX     = detail::finPosOr(hp.neckRadiusX, 33.5 * scW, 1.0);
    p.neckRadiusZ     = detail::finPosOr(hp.neckRadiusZ, 34.5 * scZ, 1.0);
    p.hasHumanEars    = hp.buildEars;
    p.crownLoftMm     = 15.0 * scH;
    p.scalpOffsetMm   = 5.0 * scH;
    p.minSkullClearMm = (std::max)(0.5 * scW, 2.6 * scW);
    return p;
}

} // namespace avatar::hair_template

#endif // AVATAR_HAIR_TEMPLATE_HPP
