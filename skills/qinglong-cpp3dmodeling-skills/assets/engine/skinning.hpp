#pragma once
#ifndef AVATAR_SKINNING_HPP
#define AVATAR_SKINNING_HPP
// Built-in 54-Bone Anatomical Skinning, Garment Surface Weight Transfer & Rigid Binding
// (C++17 with optional CUDA acceleration via `skinning.cu` under `-DAVATAR_USE_SKINNING_CUDA`).
//
// Guarantees normalized WEIGHTS_0 (sum == 1.0 ± 1e-6, zero negative weights), sorted top-4
// influences, and valid in-bounds JOINTS_0 indices for every vertex.

#include "skeleton_template.hpp"
#include "subdiv.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <limits>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif

namespace avatar::skinning {

struct VertexSkin {
    std::array<uint16_t, 4> joints{0, 0, 0, 0};
    std::array<float, 4>    weights{1.0f, 0.0f, 0.0f, 0.0f};
};

struct MeshSkin {
    vector<VertexSkin> verts;
    bool empty() const { return verts.empty(); }
    size_t size() const { return verts.size(); }
};

#if defined(AVATAR_USE_SKINNING_CUDA) || defined(AVATAR_USE_SKIN_CUDA)
// GPU k-NN surface weight transfer kernels & reusable reference-surface handle defined in `skinning.cu`.
struct GpuReferenceSurfaceHandle;

GpuReferenceSurfaceHandle* createGpuReferenceSurfaceCUDA(
    const float* srcPosMm, const uint16_t* srcJoints4, const float* srcWeights4, int nSrc, int numJoints);

void destroyGpuReferenceSurfaceCUDA(GpuReferenceSurfaceHandle* handle) noexcept;

bool transferWeightsWithGpuRefCUDA(
    const GpuReferenceSurfaceHandle* handle,
    const float* dstPosMm, int nDst,
    int kNearest, float sigmaMm,
    uint16_t* outJoints4, float* outWeights4);

bool transferWeightsGpuCUDA(
    const float* dstPosMm, int nDst,
    const float* srcPosMm, const uint16_t* srcJoints4, const float* srcWeights4, int nSrc,
    int kNearest, float sigmaMm, int numJoints,
    uint16_t* outJoints4, float* outWeights4);

void releaseThreadLocalSkinBuffersCUDA() noexcept;
#else
inline void releaseThreadLocalSkinBuffersCUDA() noexcept {}
#endif

inline void normalizeVertexSkin(VertexSkin& vs, int numJoints, int fallbackJoint = 0) {
    const int maxJ = (std::max)(1, numJoints);
    const uint16_t fb = uint16_t(std::clamp(fallbackJoint, 0, maxJ - 1));
    std::array<std::pair<float, uint16_t>, 4> pairs{};
    for (int k = 0; k < 4; ++k) {
        const float rawW = vs.weights[size_t(k)];
        const float w = (std::isfinite(rawW) && rawW > 0.0f) ? rawW : 0.0f;
        const uint16_t j = (int(vs.joints[size_t(k)]) < maxJ) ? vs.joints[size_t(k)] : fb;
        pairs[size_t(k)] = {w, j};
    }
    // P2-9: Merge duplicate joint indices BEFORE zeroing weights <= 1e-6f
    for (int i = 0; i < 4; ++i) {
        if (pairs[size_t(i)].first <= 0.0f) continue;
        for (int j = i + 1; j < 4; ++j) {
            if (pairs[size_t(j)].first > 0.0f && pairs[size_t(j)].second == pairs[size_t(i)].second) {
                pairs[size_t(i)].first += pairs[size_t(j)].first;
                pairs[size_t(j)].first = 0.0f;
            }
        }
    }
    for (int i = 0; i < 4; ++i) {
        if (pairs[size_t(i)].first <= 1e-6f) {
            pairs[size_t(i)].first = 0.0f;
        }
    }
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    float sum = 0.0f;
    for (int k = 0; k < 4; ++k) sum += pairs[size_t(k)].first;
    if (!(sum > 1e-6f) || !std::isfinite(sum)) {
        vs.joints = {fb, 0, 0, 0};
        vs.weights = {1.0f, 0.0f, 0.0f, 0.0f};
        return;
    }
    const float inv = 1.0f / sum;
    float accum = 0.0f;
    for (int k = 0; k < 4; ++k) {
        if (pairs[size_t(k)].first > 0.0f) {
            const float nw = pairs[size_t(k)].first * inv;
            if (nw > 0.0f) {
                vs.joints[size_t(k)] = pairs[size_t(k)].second;
                vs.weights[size_t(k)] = nw;
                accum += nw;
            } else {
                vs.joints[size_t(k)] = 0;
                vs.weights[size_t(k)] = 0.0f;
            }
        } else {
            vs.joints[size_t(k)] = 0;
            vs.weights[size_t(k)] = 0.0f;
        }
    }
    // P0-4: Apply FP32 normalization residual to slot 0 (dominant weight >= 0.25f, guaranteed positive)
    vs.weights[0] += (1.0f - accum);
}

namespace detail {

inline double smoothstep01(double x) {
    const double t = sat(x);
    return t * t * (3.0 - 2.0 * t);
}

inline double smoothrange(double edge0, double edge1, double x) {
    if (std::abs(edge1 - edge0) <= 1e-12) return (x >= edge1) ? 1.0 : 0.0;
    return smoothstep01((x - edge0) / (edge1 - edge0));
}

} // namespace detail

inline MeshSkin skinRigid(const Mesh& m, int jointIndex, int numJoints) {
    MeshSkin out;
    out.verts.resize(size_t(m.num()));
    const int j = std::clamp(jointIndex, 0, (std::max)(1, numJoints) - 1);
    for (auto& vs : out.verts) {
        vs.joints = {uint16_t(j), 0, 0, 0};
        vs.weights = {1.0f, 0.0f, 0.0f, 0.0f};
    }
    return out;
}

inline MeshSkin skinFace(const Mesh& face, const skeleton_template::SkeletonPack& skel, double neckBlendSpanMm = 32.0) {
    MeshSkin out;
    out.verts.resize(size_t(face.num()));
    const int nJ = int(skel.joints.size());
    const int headIdx = skel.findJoint("head");
    const int neckIdx = skel.findJoint("neck");
    const int ucIdx   = skel.findJoint("upperChest");
    if (headIdx < 0) return skinRigid(face, 0, nJ);

    const double s     = (std::max)(0.1, skel.standingHeightM / 1.68);
    const double sh    = (std::max)(0.1, skel.headHeightM / 0.220);
    const double headY = skel.joints[size_t(headIdx)].worldPosMm.y;
    const double neckY = (neckIdx >= 0) ? skel.joints[size_t(neckIdx)].worldPosMm.y : (headY - 65.0 * s);
    const double neckZ = (neckIdx >= 0) ? skel.joints[size_t(neckIdx)].worldPosMm.z : skel.joints[size_t(headIdx)].worldPosMm.z;
    const double chinY = (std::max)(neckY + 12.0 * s, headY - 12.0 * sh);
    const double jawCutY = chinY - 4.0 * s;
    const double span  = (std::max)(12.0 * s, neckBlendSpanMm);
    const double ucLead = 14.0 * s;
    const double ucTopY = neckY + ucLead;
    const double ucDenom = (std::max)(1.0, ucLead + span);

    for (int i = 0; i < face.num(); ++i) {
        const V p = face.p[size_t(i)];
        VertexSkin vs{};

        if (neckIdx < 0) {
            vs.joints = {uint16_t(headIdx), 0, 0, 0};
            vs.weights = {1.0f, 0.0f, 0.0f, 0.0f};
        } else {
            // P1-6: Smooth 2D jaw/neck transition (anterior jaw/chin reaches 1.0 head smoothly; zero binary cliff)
            const double baseHeadY = detail::smoothrange(neckY, jawCutY, p.y);
            const double jawMask   = detail::smoothrange(neckZ + 6.0 * s, neckZ + 26.0 * s, p.z) *
                                     detail::smoothrange(neckY - 4.0 * s, neckY + 14.0 * s, p.y);
            const double wHead     = (std::max)(baseHeadY, jawMask);
            const double ucFrac    = (ucIdx >= 0) ? (0.45 * detail::smoothstep01((ucTopY - p.y) / ucDenom)) : 0.0;
            const double rem       = (std::max)(0.0, 1.0 - wHead);
            const double wUc       = rem * ucFrac;
            const double wNeck     = rem * (1.0 - ucFrac);
            vs.joints = {uint16_t(headIdx), uint16_t(neckIdx), uint16_t(ucIdx >= 0 ? ucIdx : neckIdx), 0};
            vs.weights = {float(wHead), float(wNeck), float(wUc), 0.0f};
        }
        normalizeVertexSkin(vs, nJ, headIdx);
        out.verts[size_t(i)] = vs;
    }
    return out;
}

namespace detail {

struct BoneSegment {
    int    jointIdx   = 0;
    V      a{};
    V      b{};
    double sigmaMm    = 38.0;
    int    region     = 0;     // 0=trunk/head, 1=leftArm/Hand, 2=rightArm/Hand, 3=leftLeg, 4=rightLeg
    int    fingerId   = -1;    // -1=non-finger, 0=Thumb, 1=Index, 2=Middle, 3=Ring, 4=Little
    bool   isHand     = false;
    bool   isLowerLeg = false;
    bool   isFoot     = false;
    bool   isShoulderOrUpperArm = false;
};

inline double pointSegmentDistMm(V p, V a, V b) {
    const V ab = b - a;
    const double l2 = mag2(ab);
    if (l2 <= 1e-9) return std::sqrt(mag2(p - a));
    const double t = sat(dot(p - a, ab) / l2);
    const V proj = a + ab * t;
    return std::sqrt(mag2(p - proj));
}

inline std::pair<double, double> pointSegmentDistAndT(V p, V a, V b) {
    const V ab = b - a;
    const double l2 = mag2(ab);
    if (l2 <= 1e-9) return {std::sqrt(mag2(p - a)), 0.0};
    const double t = sat(dot(p - a, ab) / l2);
    const V proj = a + ab * t;
    return {std::sqrt(mag2(p - proj)), t};
}

inline int classifyBoneRegion(const string& name) {
    if (name.rfind("left", 0) == 0) {
        if (name.find("Leg") != string::npos || name.find("Foot") != string::npos || name.find("Toes") != string::npos) return 3;
        if (name == "leftEye") return 0;
        return 1;
    }
    if (name.rfind("right", 0) == 0) {
        if (name.find("Leg") != string::npos || name.find("Foot") != string::npos || name.find("Toes") != string::npos) return 4;
        if (name == "rightEye") return 0;
        return 2;
    }
    return 0;
}

inline int classifyFingerId(const string& name) {
    if (name.find("Thumb")  != string::npos) return 0;
    if (name.find("Index")  != string::npos) return 1;
    if (name.find("Middle") != string::npos) return 2;
    if (name.find("Ring")   != string::npos) return 3;
    if (name.find("Little") != string::npos) return 4;
    return -1;
}

inline V computeHandDir(const skeleton_template::SkeletonPack& skel, bool isLeft) {
    const int handIdx = skel.findJoint(isLeft ? "leftHand" : "rightHand");
    const int midIdx  = skel.findJoint(isLeft ? "leftMiddleProximal" : "rightMiddleProximal");
    const int lowIdx  = skel.findJoint(isLeft ? "leftLowerArm" : "rightLowerArm");
    const V fallback{isLeft ? 1.0 : -1.0, 0.0, 0.0};
    if (handIdx >= 0 && midIdx >= 0) {
        const V d = unit(skel.joints[size_t(midIdx)].worldPosMm - skel.joints[size_t(handIdx)].worldPosMm);
        if (mag2(d) > 1e-8) return d;
    }
    if (handIdx >= 0 && lowIdx >= 0) {
        const V d = unit(skel.joints[size_t(handIdx)].worldPosMm - skel.joints[size_t(lowIdx)].worldPosMm);
        if (mag2(d) > 1e-8) return d;
    }
    return fallback;
}

inline vector<BoneSegment> buildAnatomicalSegments(const skeleton_template::SkeletonPack& skel) {
    vector<BoneSegment> segs;
    const double s = (std::max)(0.1, skel.standingHeightM / 1.68);
    // Build child-centroid map for each humanoid bone
    vector<vector<int>> children(skel.joints.size());
    for (size_t i = 0; i < skel.joints.size(); ++i) {
        if (!skel.joints[i].isHumanoid) continue;
        const int p = skel.joints[i].parentIndex;
        if (p >= 0 && p < int(skel.joints.size()) && skel.joints[size_t(p)].isHumanoid) {
            children[size_t(p)].push_back(int(i));
        }
    }

    const V leftHandDir  = computeHandDir(skel, true);
    const V rightHandDir = computeHandDir(skel, false);

    for (size_t i = 0; i < skel.joints.size(); ++i) {
        const auto& j = skel.joints[i];
        if (!j.isHumanoid) continue;
        if (j.humanoidName == "leftEye" || j.humanoidName == "rightEye") continue;

        BoneSegment bs;
        bs.jointIdx = int(i);
        bs.a = j.worldPosMm;
        bs.region = classifyBoneRegion(j.humanoidName);
        bs.fingerId = classifyFingerId(j.humanoidName);
        bs.isHand = (j.humanoidName == "leftHand" || j.humanoidName == "rightHand");
        bs.isLowerLeg = (j.humanoidName == "leftLowerLeg" || j.humanoidName == "rightLowerLeg");
        bs.isFoot = (j.humanoidName == "leftFoot" || j.humanoidName == "rightFoot");
        bs.isShoulderOrUpperArm = (j.humanoidName == "leftShoulder" || j.humanoidName == "leftUpperArm" ||
                                   j.humanoidName == "rightShoulder" || j.humanoidName == "rightUpperArm");

        const bool isFinger = (bs.fingerId >= 0);
        const bool isDistal = (j.humanoidName.find("Distal") != string::npos);

        if (j.humanoidName == "head") {
            bs.b = bs.a + V{0.0, 150.0 * s, 0.0};
            bs.sigmaMm = 42.0 * s;
        } else if (j.humanoidName == "hips") {
            const int sp = skel.findJoint("spine");
            bs.b = (sp >= 0) ? skel.joints[size_t(sp)].worldPosMm : (bs.a + V{0.0, 90.0 * s, 0.0});
            bs.sigmaMm = 52.0 * s;
        } else if (j.humanoidName == "upperChest") {
            const int nk = skel.findJoint("neck");
            bs.b = (nk >= 0) ? skel.joints[size_t(nk)].worldPosMm : (bs.a + V{0.0, 95.0 * s, 0.0});
            bs.sigmaMm = 48.0 * s;
        } else if (bs.isHand) {
            const V hDir = (j.humanoidName == "leftHand") ? leftHandDir : rightHandDir;
            bs.b = bs.a + hDir * (66.0 * s);
            bs.sigmaMm = 20.0 * s;
        } else if (j.humanoidName == "leftToes" || j.humanoidName == "rightToes") {
            bs.b = bs.a + V{0.0, 0.0, 58.0 * s};
            bs.sigmaMm = 22.0 * s;
        } else if (isFinger && isDistal) {
            const V pPos = (j.parentIndex >= 0 && j.parentIndex < int(skel.joints.size()))
                               ? skel.joints[size_t(j.parentIndex)].worldPosMm
                               : (bs.a - ((bs.region == 1) ? leftHandDir : rightHandDir));
            V dir = unit(bs.a - pPos);
            if (mag2(dir) < 1e-8) dir = (bs.region == 1) ? leftHandDir : rightHandDir;
            bs.b = bs.a + dir * (22.0 * s);
            bs.sigmaMm = 4.0 * s;
        } else if (!children[i].empty()) {
            V avg{};
            for (int c : children[i]) avg += skel.joints[size_t(c)].worldPosMm;
            bs.b = avg * (1.0 / double(children[i].size()));
            if (isFinger) bs.sigmaMm = 4.0 * s;
            else if (j.humanoidName.find("Arm") != string::npos || j.humanoidName.find("Shoulder") != string::npos) bs.sigmaMm = 28.0 * s;
            else if (bs.isFoot) bs.sigmaMm = 26.0 * s;
            else if (j.humanoidName.find("Leg") != string::npos) bs.sigmaMm = 36.0 * s;
            else bs.sigmaMm = 44.0 * s;
        } else {
            bs.b = bs.a;
            bs.sigmaMm = isFinger ? (4.0 * s) : (28.0 * s);
        }
        segs.push_back(bs);

        // P0-5 + P1-7: Add heel sub-segment on leftFoot/rightFoot anchored relative to bareFootSoleYM
        if (bs.isFoot) {
            BoneSegment heel = bs;
            heel.a = j.worldPosMm;
            const double soleYMm = (std::isfinite(skel.bareFootSoleYM) && skel.bareFootSoleYM > 0.0)
                                       ? (skel.bareFootSoleYM * 1000.0)
                                       : 0.0;
            const double footY = j.worldPosMm.y;
            double heelBY = (std::max)(0.0, (std::min)(footY * 0.35, 25.0 * s));
            if (soleYMm > 1.0) {
                if (soleYMm < footY) {
                    heelBY = (std::max)(soleYMm, (std::min)(footY - 8.0 * s, soleYMm + 25.0 * s));
                } else {
                    heelBY = (std::max)(0.0, footY - 10.0 * s);
                }
            }
            heel.b = V{j.worldPosMm.x, heelBY, j.worldPosMm.z - 38.0 * s};
            heel.sigmaMm = 26.0 * s;
            segs.push_back(heel);
        }
    }
    return segs;
}

// Exact 3D uniform spatial grid (CSR flat array) for deterministic k-NN parity with brute-force.
// OPT-4: Borrows `const vector<V>*` by default (zero copy), with optional ownership only for rvalue builds.
struct UniformSpatialGrid3D {
    V      minP{};
    double cellSize    = 36.0;
    double maxAbsCoord = 0.0;
    int    nx = 1;
    int    ny = 1;
    int    nz = 1;
    int    validCount = 0;
    bool   useBruteForce = false;
    vector<uint32_t> cellOffsets;
    vector<int>      cellVerts;
    vector<int>      validVerts;
    vector<V>        ownedPts_;
    const vector<V>* ptsPtr = nullptr;

    UniformSpatialGrid3D() = default;

    UniformSpatialGrid3D(const UniformSpatialGrid3D& o)
        : minP(o.minP),
          cellSize(o.cellSize),
          maxAbsCoord(o.maxAbsCoord),
          nx(o.nx),
          ny(o.ny),
          nz(o.nz),
          validCount(o.validCount),
          useBruteForce(o.useBruteForce),
          cellOffsets(o.cellOffsets),
          cellVerts(o.cellVerts),
          validVerts(o.validVerts),
          ownedPts_(o.ownedPts_),
          ptsPtr((o.ptsPtr == &o.ownedPts_) ? &ownedPts_ : o.ptsPtr) {}

    UniformSpatialGrid3D& operator=(const UniformSpatialGrid3D& o) {
        if (this != &o) {
            minP = o.minP;
            cellSize = o.cellSize;
            maxAbsCoord = o.maxAbsCoord;
            nx = o.nx;
            ny = o.ny;
            nz = o.nz;
            validCount = o.validCount;
            useBruteForce = o.useBruteForce;
            cellOffsets = o.cellOffsets;
            cellVerts = o.cellVerts;
            validVerts = o.validVerts;
            ownedPts_ = o.ownedPts_;
            ptsPtr = (o.ptsPtr == &o.ownedPts_) ? &ownedPts_ : o.ptsPtr;
        }
        return *this;
    }

    UniformSpatialGrid3D(UniformSpatialGrid3D&& o) noexcept
        : minP(o.minP),
          cellSize(o.cellSize),
          maxAbsCoord(o.maxAbsCoord),
          nx(o.nx),
          ny(o.ny),
          nz(o.nz),
          validCount(o.validCount),
          useBruteForce(o.useBruteForce),
          cellOffsets(std::move(o.cellOffsets)),
          cellVerts(std::move(o.cellVerts)),
          validVerts(std::move(o.validVerts)),
          ownedPts_(std::move(o.ownedPts_)),
          ptsPtr((o.ptsPtr == &o.ownedPts_) ? &ownedPts_ : o.ptsPtr) {
        o.ptsPtr = nullptr;
        o.validCount = 0;
    }

    UniformSpatialGrid3D& operator=(UniformSpatialGrid3D&& o) noexcept {
        if (this != &o) {
            const bool owned = (o.ptsPtr == &o.ownedPts_);
            minP = o.minP;
            cellSize = o.cellSize;
            maxAbsCoord = o.maxAbsCoord;
            nx = o.nx;
            ny = o.ny;
            nz = o.nz;
            validCount = o.validCount;
            useBruteForce = o.useBruteForce;
            cellOffsets = std::move(o.cellOffsets);
            cellVerts = std::move(o.cellVerts);
            validVerts = std::move(o.validVerts);
            ownedPts_ = std::move(o.ownedPts_);
            ptsPtr = owned ? &ownedPts_ : o.ptsPtr;
            o.ptsPtr = nullptr;
            o.validCount = 0;
        }
        return *this;
    }

    static int safeDim(double ext, double c) {
        if (!std::isfinite(ext) || !std::isfinite(c) || c <= 0.0 || ext <= 0.0) return 1;
        const double q = std::floor(ext / c);
        if (!std::isfinite(q) || q <= 0.0) return 1;
        if (q >= 131072.0) return 131072;
        return int(q) + 1;
    }

    static int clampCellCoord(double v, double lo, double c, int nAxis) {
        if (nAxis <= 1 || !std::isfinite(v) || !std::isfinite(lo) || !std::isfinite(c) || c <= 0.0) return 0;
        const double rel = (v - lo) / c;
        if (!std::isfinite(rel) || rel <= 0.0) return 0;
        const double maxIdx = double(nAxis - 1);
        if (rel >= maxIdx) return nAxis - 1;
        return std::clamp(int(std::floor(rel)), 0, nAxis - 1);
    }

    void build(const vector<V>& srcPts, double hintSigmaMm) {
        ownedPts_.clear();
        ptsPtr = &srcPts;
        buildFromBound(srcPts, hintSigmaMm);
    }

    void build(vector<V>&& srcPts, double hintSigmaMm) {
        ownedPts_ = std::move(srcPts);
        ptsPtr = &ownedPts_;
        buildFromBound(ownedPts_, hintSigmaMm);
    }

    void buildFromBound(const vector<V>& srcPts, double hintSigmaMm) {
        const int n = int(srcPts.size());
        cellOffsets.clear();
        cellVerts.clear();
        validVerts.clear();
        validCount = 0;
        maxAbsCoord = 0.0;
        useBruteForce = false;
        nx = ny = nz = 1;
        if (n <= 0) return;

        V bMin{std::numeric_limits<double>::infinity(),
               std::numeric_limits<double>::infinity(),
               std::numeric_limits<double>::infinity()};
        V bMax{-std::numeric_limits<double>::infinity(),
               -std::numeric_limits<double>::infinity(),
               -std::numeric_limits<double>::infinity()};
        validVerts.reserve(size_t(n));
        for (int i = 0; i < n; ++i) {
            const V& q = srcPts[size_t(i)];
            if (!std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z)) continue;
            bMin.x = (std::min)(bMin.x, q.x);
            bMin.y = (std::min)(bMin.y, q.y);
            bMin.z = (std::min)(bMin.z, q.z);
            bMax.x = (std::max)(bMax.x, q.x);
            bMax.y = (std::max)(bMax.y, q.y);
            bMax.z = (std::max)(bMax.z, q.z);
            maxAbsCoord = (std::max)(maxAbsCoord, (std::max)({std::abs(q.x), std::abs(q.y), std::abs(q.z)}));
            validVerts.push_back(i);
        }
        validCount = int(validVerts.size());
        if (validCount == 0) {
            cellOffsets.assign(2, 0u);
            return;
        }
        if (validCount < 64) {
            useBruteForce = true;
            return;
        }

        minP = bMin;
        const double ex = (std::max)(0.0, bMax.x - bMin.x);
        const double ey = (std::max)(0.0, bMax.y - bMin.y);
        const double ez = (std::max)(0.0, bMax.z - bMin.z);
        if (!std::isfinite(ex) || !std::isfinite(ey) || !std::isfinite(ez)) {
            useBruteForce = true;
            return;
        }

        // P2-6: Scale cell-size floor smoothly with maxExt so meter-scale meshes don't collapse to 1 cell.
        const double maxExt = (std::max)({ex, ey, ez});
        const double csFloor = (std::min)(4.0, (std::max)(1e-5, maxExt * 0.02));
        const double safeHint = (std::isfinite(hintSigmaMm) && hintSigmaMm > 0.0) ? hintSigmaMm : (csFloor * 0.5);
        double cs = (std::max)(csFloor, 2.0 * safeHint);
        if (maxExt > 0.0) {
            if (cs > maxExt * 0.25 && maxExt < 40.0) {
                cs = (std::max)(csFloor, maxExt * 0.125);
            }
            cs = (std::max)(cs, maxExt / 128.0);
        }
        if (!std::isfinite(cs) || cs <= 0.0) {
            useBruteForce = true;
            return;
        }

        auto calcDims = [&](double c) {
            return std::array<int, 3>{safeDim(ex, c), safeDim(ey, c), safeDim(ez, c)};
        };

        auto dims = calcDims(cs);
        int iterGuard = 0;
        while (int64_t(dims[0]) * int64_t(dims[1]) * int64_t(dims[2]) > 131072LL && ++iterGuard < 128) {
            cs *= 1.35;
            if (!std::isfinite(cs)) {
                useBruteForce = true;
                return;
            }
            dims = calcDims(cs);
        }
        if (int64_t(dims[0]) * int64_t(dims[1]) * int64_t(dims[2]) > 131072LL) {
            useBruteForce = true;
            return;
        }
        cellSize = cs;
        nx = dims[0];
        ny = dims[1];
        nz = dims[2];

        const size_t nCells = size_t(nx) * size_t(ny) * size_t(nz);
        cellOffsets.assign(nCells + 1, 0u);

        auto cellOf = [&](const V& q) -> size_t {
            const int gx = clampCellCoord(q.x, minP.x, cellSize, nx);
            const int gy = clampCellCoord(q.y, minP.y, cellSize, ny);
            const int gz = clampCellCoord(q.z, minP.z, cellSize, nz);
            return (size_t(gz) * size_t(ny) + size_t(gy)) * size_t(nx) + size_t(gx);
        };

        for (int i : validVerts) {
            cellOffsets[cellOf(srcPts[size_t(i)]) + 1] += 1u;
        }
        for (size_t c = 0; c < nCells; ++c) {
            cellOffsets[c + 1] += cellOffsets[c];
        }
        cellVerts.resize(cellOffsets[nCells]);
        vector<uint32_t> writePos = cellOffsets;
        for (int i : validVerts) {
            const size_t cid = cellOf(srcPts[size_t(i)]);
            cellVerts[writePos[cid]++] = i;
        }
    }

    // Exact k-NN with deterministic ascending index tie-breaking (bit-identical to brute-force scan).
    void queryKnn(const V& p, int kUse, std::pair<double, int>* knn) const {
        if (kUse <= 0) return;
        for (int k = 0; k < kUse; ++k) {
            knn[k] = {std::numeric_limits<double>::infinity(), (std::numeric_limits<int>::max)()};
        }
        if (!ptsPtr || validCount <= 0 || !std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
            return;
        }
        const vector<V>& pts = *ptsPtr;

        const int kEff = (std::min)(kUse, validCount);
        auto insertCand = [&](double d2, int j) {
            if (!std::isfinite(d2)) return;
            const auto& worst = knn[kEff - 1];
            if (d2 < worst.first || (d2 == worst.first && j < worst.second)) {
                knn[kEff - 1] = {d2, j};
                for (int k = kEff - 1; k > 0; --k) {
                    const auto& a = knn[k];
                    const auto& b = knn[k - 1];
                    if (a.first < b.first || (a.first == b.first && a.second < b.second)) {
                        std::swap(knn[k], knn[k - 1]);
                    } else {
                        break;
                    }
                }
            }
        };

        if (useBruteForce || validCount < 64 || cellVerts.empty()) {
            for (int j : validVerts) {
                insertCand(mag2(p - pts[size_t(j)]), j);
            }
            return;
        }

        // P2-6: Coordinate-scale-aware squared pruning slack guarantees exact parity even at 1e12+ offsets.
        const double queryMaxAbs = (std::max)({maxAbsCoord, std::abs(p.x), std::abs(p.y), std::abs(p.z)});
        const double epsPos = queryMaxAbs * 1e-12;
        const double slack = (std::max)(1e-9, epsPos * epsPos * 16.0);

        const int cx0 = clampCellCoord(p.x, minP.x, cellSize, nx);
        const int cy0 = clampCellCoord(p.y, minP.y, cellSize, ny);
        const int cz0 = clampCellCoord(p.z, minP.z, cellSize, nz);

        auto cellAabbD2 = [&](int gx, int gy, int gz) -> double {
            const double x0 = minP.x + double(gx) * cellSize;
            const double x1 = x0 + cellSize;
            const double y0 = minP.y + double(gy) * cellSize;
            const double y1 = y0 + cellSize;
            const double z0 = minP.z + double(gz) * cellSize;
            const double z1 = z0 + cellSize;
            const double dx = (p.x < x0) ? (x0 - p.x) : ((p.x > x1) ? (p.x - x1) : 0.0);
            const double dy = (p.y < y0) ? (y0 - p.y) : ((p.y > y1) ? (p.y - y1) : 0.0);
            const double dz = (p.z < z0) ? (z0 - p.z) : ((p.z > z1) ? (p.z - z1) : 0.0);
            return dx * dx + dy * dy + dz * dz;
        };

        auto scanCell = [&](int gx, int gy, int gz) {
            const size_t cid = (size_t(gz) * size_t(ny) + size_t(gy)) * size_t(nx) + size_t(gx);
            const uint32_t beg = cellOffsets[cid];
            const uint32_t end = cellOffsets[cid + 1];
            if (beg == end) return;
            const double curWorst = knn[kEff - 1].first;
            if (std::isfinite(curWorst)) {
                const double cD2 = cellAabbD2(gx, gy, gz);
                if (std::isfinite(cD2) && cD2 > curWorst * (1.0 + 1e-7) + slack) return;
            }
            for (uint32_t idx = beg; idx < end; ++idx) {
                const int j = cellVerts[idx];
                insertCand(mag2(p - pts[size_t(j)]), j);
            }
        };

        const int maxR = (std::max)({(std::max)(cx0, nx - 1 - cx0),
                                     (std::max)(cy0, ny - 1 - cy0),
                                     (std::max)(cz0, nz - 1 - cz0)});

        for (int r = 0; r <= maxR; ++r) {
            if (r == 0) {
                scanCell(cx0, cy0, cz0);
            } else {
                const int xLo = (std::max)(0, cx0 - r);
                const int xHi = (std::min)(nx - 1, cx0 + r);
                const int yLo = (std::max)(0, cy0 - r);
                const int yHi = (std::min)(ny - 1, cy0 + r);
                const int zLo = (std::max)(0, cz0 - r);
                const int zHi = (std::min)(nz - 1, cz0 + r);

                for (int gz = zLo; gz <= zHi; ++gz) {
                    const bool onZ = (gz == cz0 - r || gz == cz0 + r);
                    for (int gy = yLo; gy <= yHi; ++gy) {
                        const bool onY = (gy == cy0 - r || gy == cy0 + r);
                        if (onZ || onY) {
                            for (int gx = xLo; gx <= xHi; ++gx) {
                                scanCell(gx, gy, gz);
                            }
                        } else {
                            if (cx0 - r >= 0) scanCell(cx0 - r, gy, gz);
                            if (cx0 + r < nx) scanCell(cx0 + r, gy, gz);
                        }
                    }
                }
            }

            // Exact termination check against minimum possible distance to any unvisited cell in shells >= r + 1
            const double curWorst = knn[kEff - 1].first;
            if (std::isfinite(curWorst)) {
                double minUnvisited = std::numeric_limits<double>::infinity();
                if (cx0 + r + 1 < nx) {
                    minUnvisited = (std::min)(minUnvisited, (std::max)(0.0, (minP.x + double(cx0 + r + 1) * cellSize) - p.x));
                }
                if (cx0 - r - 1 >= 0) {
                    minUnvisited = (std::min)(minUnvisited, (std::max)(0.0, p.x - (minP.x + double(cx0 - r) * cellSize)));
                }
                if (cy0 + r + 1 < ny) {
                    minUnvisited = (std::min)(minUnvisited, (std::max)(0.0, (minP.y + double(cy0 + r + 1) * cellSize) - p.y));
                }
                if (cy0 - r - 1 >= 0) {
                    minUnvisited = (std::min)(minUnvisited, (std::max)(0.0, p.y - (minP.y + double(cy0 - r) * cellSize)));
                }
                if (cz0 + r + 1 < nz) {
                    minUnvisited = (std::min)(minUnvisited, (std::max)(0.0, (minP.z + double(cz0 + r + 1) * cellSize) - p.z));
                }
                if (cz0 - r - 1 >= 0) {
                    minUnvisited = (std::min)(minUnvisited, (std::max)(0.0, p.z - (minP.z + double(cz0 - r) * cellSize)));
                }
                if (!std::isfinite(minUnvisited)) break;
                const double minUnv2 = minUnvisited * minUnvisited;
                if (std::isfinite(minUnv2) && curWorst * (1.0 + 1e-7) + slack < minUnv2) break;
            }
        }
    }
};

inline VertexSkin accumulateKnnSkinCpu(const std::pair<double, int>* knn, int kUse,
                                       const MeshSkin& srcSkin, int numJoints, double inv2Sig2) {
    const int maxJ = (std::max)(1, numJoints);
    const double minD2 = knn[0].first;
    std::array<std::pair<double, uint16_t>, 32> acc{};
    int nAcc = 0;
    for (int k = 0; k < kUse; ++k) {
        if (!std::isfinite(knn[k].first)) continue;
        const double gw = std::exp(-(knn[k].first - minD2) * inv2Sig2);
        const auto& ss = srcSkin.verts[size_t(knn[k].second)];
        for (int c = 0; c < 4; ++c) {
            const float sw = ss.weights[size_t(c)];
            if (!(sw > 1e-6f) || !std::isfinite(sw)) continue;
            const double w = gw * double(sw);
            if (!(w > 0.0) || !std::isfinite(w)) continue;
            const uint16_t rawJ = ss.joints[size_t(c)];
            const uint16_t jIdx = (int(rawJ) < maxJ) ? rawJ : uint16_t(0);
            bool merged = false;
            for (int a = 0; a < nAcc; ++a) {
                if (acc[size_t(a)].second == jIdx) {
                    acc[size_t(a)].first += w;
                    merged = true;
                    break;
                }
            }
            if (!merged && nAcc < 32) {
                acc[size_t(nAcc++)] = {w, jIdx};
            }
        }
    }
    std::sort(acc.begin(), acc.begin() + nAcc, [](const auto& a, const auto& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });
    VertexSkin vs{};
    for (int c = 0; c < (std::min)(4, nAcc); ++c) {
        vs.joints[size_t(c)] = acc[size_t(c)].second;
        vs.weights[size_t(c)] = float(acc[size_t(c)].first);
    }
    normalizeVertexSkin(vs, maxJ, 0);
    return vs;
}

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

inline unsigned chooseThreadCount(int count, int minParallelCount, int minChunkPerThread = 1024) {
    if (count < minParallelCount || count <= 0) return 1u;
    const unsigned hw = detectHardwareWorkers();
    if (hw <= 1u) return 1u;
    const int safeChunk = (std::max)(1, minChunkPerThread);
    const unsigned byWork = unsigned((std::max)(1, count / safeChunk));
    return (std::min)(hw, (std::min)(16u, byWork));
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
} // namespace detail

template <typename Fn>
inline void parallelForIndexed(int count, unsigned nThreads, Fn&& fn) {
    if (count <= 0) return;
    if (nThreads <= 1u) {
        fn(0u, 0, count);
        return;
    }
    const int targetChunks = static_cast<int>(nThreads * 8u);
    const int grain = (std::min)(count, (std::max)(64, count / (std::max)(1, targetChunks)));
    const unsigned maxUseful = static_cast<unsigned>(1 + (count - 1) / grain);
    const unsigned activeThreads = (std::min)(nThreads, maxUseful);
    if (activeThreads <= 1u) {
        fn(0u, 0, count);
        return;
    }
    std::atomic<int> nextIdx{0};
    std::atomic<bool> errClaimed{false};
    std::exception_ptr workerErr;
    auto runWorker = [&](unsigned t) noexcept {
        try {
            while (!errClaimed.load(std::memory_order_relaxed)) {
                const int beg = nextIdx.fetch_add(grain, std::memory_order_relaxed);
                if (beg >= count) break;
                const int end = (std::min)(count, beg + grain);
                fn(t, beg, end);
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
        detail::ThreadJoinGuard joinGuard(workers);
        for (unsigned t = 0; t + 1u < activeThreads; ++t) {
            try {
                workers.emplace_back(runWorker, t);
            } catch (const std::system_error&) {
                break;
            }
        }
        runWorker(activeThreads - 1u);
    }
    if (workerErr) std::rethrow_exception(workerErr);
}

template <typename Fn>
inline void parallelForRange(int count, int minParallelCount, Fn&& fn, int minChunkPerThread = 1024) {
    const unsigned nThreads = chooseThreadCount(count, minParallelCount, minChunkPerThread);
    parallelForIndexed(count, nThreads, [&](unsigned /*tIdx*/, int beg, int end) {
        fn(beg, end);
    });
}

struct HostTransferScratch {
    vector<float>    dstF;
    vector<float>    srcF;
    vector<uint16_t> srcJ;
    vector<float>    srcW;
    vector<uint16_t> outJ;
    vector<float>    outW;
};

inline HostTransferScratch& getHostTransferScratch() {
    static thread_local HostTransferScratch scratch;
    return scratch;
}

inline void packDstForGpu(const Mesh& dst, HostTransferScratch& scratch) {
    const int nDst = dst.num();
    scratch.dstF.resize(size_t(nDst) * 3u);
    parallelForRange(nDst, 16384, [&](int beg, int end) {
        for (int i = beg; i < end; ++i) {
            const V& p = dst.p[size_t(i)];
            const size_t b3 = size_t(i) * 3u;
            scratch.dstF[b3 + 0u] = float(p.x);
            scratch.dstF[b3 + 1u] = float(p.y);
            scratch.dstF[b3 + 2u] = float(p.z);
        }
    }, 8192);
}

inline void packSourceForGpu(const Mesh& src, const MeshSkin& srcSkin, HostTransferScratch& scratch) {
    const int nSrc = src.num();
    scratch.srcF.resize(size_t(nSrc) * 3u);
    scratch.srcJ.resize(size_t(nSrc) * 4u);
    scratch.srcW.resize(size_t(nSrc) * 4u);
    parallelForRange(nSrc, 16384, [&](int beg, int end) {
        for (int i = beg; i < end; ++i) {
            const V& p = src.p[size_t(i)];
            const size_t b3 = size_t(i) * 3u;
            scratch.srcF[b3 + 0u] = float(p.x);
            scratch.srcF[b3 + 1u] = float(p.y);
            scratch.srcF[b3 + 2u] = float(p.z);
            const VertexSkin& vs = srcSkin.verts[size_t(i)];
            const size_t b4 = size_t(i) * 4u;
            for (int c = 0; c < 4; ++c) {
                scratch.srcJ[b4 + size_t(c)] = vs.joints[size_t(c)];
                scratch.srcW[b4 + size_t(c)] = vs.weights[size_t(c)];
            }
        }
    }, 8192);
}

inline void packGpuTransferOutput(const uint16_t* outJ, const float* outW,
                                  int nDst, int maxJ, MeshSkin& out) {
    out.verts.resize(size_t(nDst));
    parallelForRange(nDst, 16384, [&](int beg, int end) {
        for (int i = beg; i < end; ++i) {
            VertexSkin& vs = out.verts[size_t(i)];
            const size_t base = size_t(i) * 4u;
            float sum = 0.0f;
            float prevW = std::numeric_limits<float>::infinity();
            bool fastOk = true;
            for (int c = 0; c < 4; ++c) {
                const uint16_t j = outJ[base + size_t(c)];
                const float w = outW[base + size_t(c)];
                vs.joints[size_t(c)] = j;
                vs.weights[size_t(c)] = w;
                if (!std::isfinite(w) || w < 0.0f || int(j) >= maxJ || w > prevW) {
                    fastOk = false;
                }
                prevW = w;
                sum += w;
            }
            if (fastOk && std::abs(sum - 1.0f) <= 1e-6f) {
                for (int a = 0; a < 4 && vs.weights[size_t(a)] > 0.0f; ++a) {
                    for (int b = a + 1; b < 4 && vs.weights[size_t(b)] > 0.0f; ++b) {
                        if (vs.joints[size_t(a)] == vs.joints[size_t(b)]) {
                            fastOk = false;
                            break;
                        }
                    }
                    if (!fastOk) break;
                }
            } else {
                fastOk = false;
            }
            if (!fastOk) {
                normalizeVertexSkin(vs, maxJ, 0);
            }
        }
    }, 8192);
}

} // namespace detail

// Anatomical 54-bone body skinning with bone-frame A-pose arm/hand detection, strict single-finger
// isolation, heel-extended foot binding, bounded pelvis blending, and full hip/thigh L/R leg isolation.
inline MeshSkin skinBodyAnatomical(const Mesh& body, const skeleton_template::SkeletonPack& skel) {
    MeshSkin out;
    out.verts.resize(size_t(body.num()));
    const int nJ = int(skel.joints.size());
    const auto segs = detail::buildAnatomicalSegments(skel);

    const int lSh      = skel.findJoint("leftShoulder");
    const int rSh      = skel.findJoint("rightShoulder");
    const int lUa      = skel.findJoint("leftUpperArm");
    const int rUa      = skel.findJoint("rightUpperArm");
    const int lLa      = skel.findJoint("leftLowerArm");
    const int rLa      = skel.findJoint("rightLowerArm");
    const int lHa      = skel.findJoint("leftHand");
    const int rHa      = skel.findJoint("rightHand");
    const int hipsIdx  = skel.findJoint("hips");
    const int lLegIdx  = skel.findJoint("leftUpperLeg");
    const int rLegIdx  = skel.findJoint("rightUpperLeg");
    const int lFootIdx = skel.findJoint("leftFoot");
    const int rFootIdx = skel.findJoint("rightFoot");
    const double s = (std::max)(0.1, skel.standingHeightM / 1.68);

    const double hipsY    = (hipsIdx  >= 0) ? skel.joints[size_t(hipsIdx)].worldPosMm.y  : (900.0 * s);
    const double lShY     = (lSh      >= 0) ? skel.joints[size_t(lSh)].worldPosMm.y      : (1345.0 * s);
    const double rShY     = (rSh      >= 0) ? skel.joints[size_t(rSh)].worldPosMm.y      : (1345.0 * s);
    const double crotchYL = (lLegIdx  >= 0) ? (skel.joints[size_t(lLegIdx)].worldPosMm.y - 30.0 * s) : (830.0 * s);
    const double crotchYR = (rLegIdx  >= 0) ? (skel.joints[size_t(rLegIdx)].worldPosMm.y - 30.0 * s) : (830.0 * s);
    const double lFootY   = (lFootIdx >= 0) ? skel.joints[size_t(lFootIdx)].worldPosMm.y : (78.0 * s);
    const double rFootY   = (rFootIdx >= 0) ? skel.joints[size_t(rFootIdx)].worldPosMm.y : (78.0 * s);

    const V lUaPos = (lUa >= 0) ? skel.joints[size_t(lUa)].worldPosMm : V{136.0 * s, 1345.0 * s, -8.0 * s};
    const V rUaPos = (rUa >= 0) ? skel.joints[size_t(rUa)].worldPosMm : V{-136.0 * s, 1345.0 * s, -8.0 * s};
    const V lLaPos = (lLa >= 0) ? skel.joints[size_t(lLa)].worldPosMm : V{386.0 * s, 1345.0 * s, -8.0 * s};
    const V rLaPos = (rLa >= 0) ? skel.joints[size_t(rLa)].worldPosMm : V{-386.0 * s, 1345.0 * s, -8.0 * s};
    const V lHaPos = (lHa >= 0) ? skel.joints[size_t(lHa)].worldPosMm : V{616.0 * s, 1345.0 * s, -4.0 * s};
    const V rHaPos = (rHa >= 0) ? skel.joints[size_t(rHa)].worldPosMm : V{-616.0 * s, 1345.0 * s, -4.0 * s};

    V uArmDirL = unit(lLaPos - lUaPos);
    if (mag2(uArmDirL) < 1e-8) uArmDirL = {1.0, 0.0, 0.0};
    V uArmDirR = unit(rLaPos - rUaPos);
    if (mag2(uArmDirR) < 1e-8) uArmDirR = {-1.0, 0.0, 0.0};
    const V leftHandDir  = detail::computeHandDir(skel, true);
    const V rightHandDir = detail::computeHandDir(skel, false);

    // P1-7: Compute actual left/right hand scale from hand->middleProximal distance
    auto computeHandScale = [&](bool isLeft) -> double {
        const int hIdx = isLeft ? lHa : rHa;
        const int mIdx = skel.findJoint(isLeft ? "leftMiddleProximal" : "rightMiddleProximal");
        if (hIdx >= 0 && mIdx >= 0) {
            const double d = std::sqrt(mag2(skel.joints[size_t(mIdx)].worldPosMm -
                                            skel.joints[size_t(hIdx)].worldPosMm));
            if (std::isfinite(d) && d > 1e-3) {
                return std::clamp(d / 76.0, 0.35 * s, 2.5 * s);
            }
        }
        return s;
    };
    const double lHandScale = computeHandScale(true);
    const double rHandScale = computeHandScale(false);

    // Pre-index bone-frame capsule groups for fast O(1)-style per-vertex classification
    struct KnuckleRef {
        bool valid = false;
        V    pos{};
        V    dir{1.0, 0.0, 0.0};
    };
    std::array<KnuckleRef, 5> lKnuckles{};
    std::array<KnuckleRef, 5> rKnuckles{};
    auto initKnuckle = [&](bool isLeft, int fId, const char* proxName, const char* nextName) {
        const int pIdx = skel.findJoint(proxName);
        const int nIdx = skel.findJoint(nextName);
        if (pIdx < 0) return;
        KnuckleRef kr;
        kr.valid = true;
        kr.pos = skel.joints[size_t(pIdx)].worldPosMm;
        kr.dir = (nIdx >= 0) ? unit(skel.joints[size_t(nIdx)].worldPosMm - kr.pos) : V{};
        if (mag2(kr.dir) < 1e-8) kr.dir = isLeft ? leftHandDir : rightHandDir;
        (isLeft ? lKnuckles : rKnuckles)[size_t(fId)] = kr;
    };
    initKnuckle(true,  0, "leftThumbMetacarpal",  "leftThumbProximal");
    initKnuckle(true,  1, "leftIndexProximal",    "leftIndexIntermediate");
    initKnuckle(true,  2, "leftMiddleProximal",   "leftMiddleIntermediate");
    initKnuckle(true,  3, "leftRingProximal",     "leftRingIntermediate");
    initKnuckle(true,  4, "leftLittleProximal",   "leftLittleIntermediate");
    initKnuckle(false, 0, "rightThumbMetacarpal", "rightThumbProximal");
    initKnuckle(false, 1, "rightIndexProximal",   "rightIndexIntermediate");
    initKnuckle(false, 2, "rightMiddleProximal",  "rightMiddleIntermediate");
    initKnuckle(false, 3, "rightRingProximal",    "rightRingIntermediate");
    initKnuckle(false, 4, "rightLittleProximal",  "rightLittleIntermediate");

    vector<size_t> torsoSegIdx;
    vector<size_t> legSegIdx;
    vector<size_t> armChainLIdx;
    vector<size_t> armChainRIdx;
    vector<size_t> handChainLIdx;
    vector<size_t> handChainRIdx;
    vector<size_t> fingerSegsLIdx;
    vector<size_t> fingerSegsRIdx;

    for (size_t si = 0; si < segs.size(); ++si) {
        const auto& bs = segs[si];
        if (bs.region == 0) {
            torsoSegIdx.push_back(si);
        } else if (bs.region == 3 || bs.region == 4) {
            legSegIdx.push_back(si);
        } else if (bs.region == 1) {
            if (bs.fingerId >= 0) {
                handChainLIdx.push_back(si);
                fingerSegsLIdx.push_back(si);
            } else if (bs.isHand) {
                handChainLIdx.push_back(si);
            } else if (bs.jointIdx == lUa || bs.jointIdx == lLa) {
                armChainLIdx.push_back(si);
            }
        } else if (bs.region == 2) {
            if (bs.fingerId >= 0) {
                handChainRIdx.push_back(si);
                fingerSegsRIdx.push_back(si);
            } else if (bs.isHand) {
                handChainRIdx.push_back(si);
            } else if (bs.jointIdx == rUa || bs.jointIdx == rLa) {
                armChainRIdx.push_back(si);
            }
        }
    }

    auto minDistToList = [&](const V& p, const vector<size_t>& idxList) -> double {
        double best = std::numeric_limits<double>::infinity();
        for (size_t si : idxList) {
            const auto& bs = segs[si];
            best = (std::min)(best, detail::pointSegmentDistMm(p, bs.a, bs.b));
        }
        return best;
    };

    // OPT-1: Parallelize anatomical body skinning across vertices
    detail::parallelForRange(body.num(), 1024, [&](int beg, int end) {
        for (int i = beg; i < end; ++i) {
            const V p = body.p[size_t(i)];

            const double dTorso      = minDistToList(p, torsoSegIdx);
            const double dLegs       = minDistToList(p, legSegIdx);
            // P1-7: Tighter core surface margin prevents steep 45-55 deg A-pose arms from stealing ribcage/hip vertices
            const double dCoreSurf   = (std::min)(dTorso - 115.0 * s, dLegs - 75.0 * s);
            const double dArmChainL  = minDistToList(p, armChainLIdx);
            const double dArmChainR  = minDistToList(p, armChainRIdx);
            const double dHandChainL = minDistToList(p, handChainLIdx);
            const double dHandChainR = minDistToList(p, handChainRIdx);

            const double armProjL  = dot(p - lUaPos, uArmDirL);
            const double armProjR  = dot(p - rUaPos, uArmDirR);
            const double handProjL = dot(p - lHaPos, leftHandDir);
            const double handProjR = dot(p - rHaPos, rightHandDir);

            // P0-5 + P1-7: Pose-invariant bone-frame hand detection scaled by actual handScale
            const bool inLeftHand  = (lHa >= 0) && (handProjL > -8.0 * lHandScale) &&
                                     (dHandChainL < 85.0 * lHandScale) &&
                                     (dHandChainL - 24.0 * lHandScale < dCoreSurf) &&
                                     (dHandChainL <= dHandChainR + 1e-6);
            const bool inRightHand = !inLeftHand && (rHa >= 0) && (handProjR > -8.0 * rHandScale) &&
                                     (dHandChainR < 85.0 * rHandScale) &&
                                     (dHandChainR - 24.0 * rHandScale < dCoreSurf) &&
                                     (dHandChainR < dHandChainL + 1e-6);

            // P1-7: Smooth arm dominance masks (eliminates binary inLeftArm/inRightArm cliff in 50 deg A-pose)
            const double armSideL = detail::smoothrange(-10.0 * s, 10.0 * s, dArmChainR - dArmChainL);
            const double armMaskL = (lUa >= 0)
                ? (armSideL *
                   detail::smoothrange(-30.0 * s, 0.0 * s, armProjL) *
                   (1.0 - detail::smoothrange(90.0 * s, 145.0 * s, dArmChainL)) *
                   detail::smoothrange(-30.0 * s, 30.0 * s, dCoreSurf - (dArmChainL - 36.0 * s)))
                : 0.0;
            const double armMaskR = (rUa >= 0)
                ? ((1.0 - armSideL) *
                   detail::smoothrange(-30.0 * s, 0.0 * s, armProjR) *
                   (1.0 - detail::smoothrange(90.0 * s, 145.0 * s, dArmChainR)) *
                   detail::smoothrange(-30.0 * s, 30.0 * s, dCoreSurf - (dArmChainR - 36.0 * s)))
                : 0.0;
            const double armDominance = (std::max)(armMaskL, armMaskR);

            // P1-7: Continuous per-finger smooth intro & interdigital web blending (zero binary inFingerZone cliff)
            int winFinger = -1;
            double activeHandScale = s;
            double bestFingerD = std::numeric_limits<double>::infinity();
            std::array<double, 5> fingerMinD{
                std::numeric_limits<double>::infinity(),
                std::numeric_limits<double>::infinity(),
                std::numeric_limits<double>::infinity(),
                std::numeric_limits<double>::infinity(),
                std::numeric_limits<double>::infinity()
            };
            std::array<double, 5> fingerIntro{0.0, 0.0, 0.0, 0.0, 0.0};
            double sharedIntro = 0.0;
            double webLongitudinal = 0.0;
            double handSig = 20.0 * s;
            double handAtten = 1.0;
            double wristArmAtten = 0.0;
            if (inLeftHand || inRightHand) {
                const bool isLeftSide = inLeftHand;
                activeHandScale = isLeftSide ? lHandScale : rHandScale;
                const double hs = activeHandScale;
                const double hProj = isLeftSide ? handProjL : handProjR;
                const auto& fSegs = isLeftSide ? fingerSegsLIdx : fingerSegsRIdx;
                const auto& knuckles = isLeftSide ? lKnuckles : rKnuckles;
                for (size_t si : fSegs) {
                    const auto& bs = segs[si];
                    const double fd = detail::pointSegmentDistMm(p, bs.a, bs.b);
                    if (bs.fingerId >= 0 && bs.fingerId < 5) {
                        fingerMinD[size_t(bs.fingerId)] = (std::min)(fingerMinD[size_t(bs.fingerId)], fd);
                    }
                    if (fd < bestFingerD) {
                        bestFingerD = fd;
                        winFinger = bs.fingerId;
                    }
                }
                const double invPkSig = 1.0 / (4.5 * hs);
                double pkNum = 0.0;
                double pkDen = 0.0;
                double maxNearIntro = 0.0;
                for (int f = 0; f < 5; ++f) {
                    const double fd = fingerMinD[size_t(f)];
                    const auto& kr = knuckles[size_t(f)];
                    if (kr.valid) {
                        const double pk = dot(p - kr.pos, kr.dir);
                        fingerIntro[size_t(f)] = detail::smoothrange(-4.0 * hs, 4.0 * hs, pk);
                        if (std::isfinite(fd)) {
                            const double dd = (fd - bestFingerD) * invPkSig;
                            const double gw = std::exp(-0.5 * dd * dd);
                            pkNum += gw * pk;
                            pkDen += gw;
                        }
                    } else if (std::isfinite(fd)) {
                        fingerIntro[size_t(f)] = 1.0 - detail::smoothrange(10.0 * hs, 18.0 * hs, fd);
                    }
                    if (std::isfinite(fd)) {
                        const double nearF = 1.0 - detail::smoothrange(12.0 * hs, 24.0 * hs, fd);
                        maxNearIntro = (std::max)(maxNearIntro, fingerIntro[size_t(f)] * nearF);
                    }
                }
                const double nearAnyFinger = std::isfinite(bestFingerD)
                    ? (1.0 - detail::smoothrange(12.0 * hs, 24.0 * hs, bestFingerD))
                    : 0.0;
                if (pkDen > 1e-12) {
                    const double sharedPk = pkNum / pkDen;
                    sharedIntro     = detail::smoothrange(-4.0 * hs, 4.0 * hs, sharedPk);
                    webLongitudinal = 1.0 - detail::smoothrange(4.0 * hs, 12.0 * hs, sharedPk);
                    handAtten       = 1.0 - detail::smoothrange(-2.0 * hs, 20.0 * hs, sharedPk) * nearAnyFinger;
                } else {
                    sharedIntro     = maxNearIntro;
                    webLongitudinal = 0.0;
                    handAtten       = 1.0 - maxNearIntro;
                }
                const double maxIntro = (std::max)(maxNearIntro, sharedIntro * nearAnyFinger);
                handSig = mix(20.0 * hs, 12.0 * hs, maxIntro);
                if (hProj < 16.0 * hs) {
                    wristArmAtten = 1.0 - detail::smoothrange(-4.0 * hs, 16.0 * hs, hProj);
                }
            }

            // P2-4: Vertically gated bilateral leg blend (smooth +/-10*s at pelvis/crotch, 0% cross-bleed below sideCrotchY - 45*s)
            const double crotchRefT = detail::smoothrange(-10.0 * s, 10.0 * s, p.x);
            const double sideCrotchY = mix(crotchYR, crotchYL, crotchRefT);
            const double crotchBlend = detail::smoothrange(sideCrotchY - 45.0 * s, sideCrotchY - 5.0 * s, p.y);
            const double legHalfBand = 0.5 * s + 9.5 * s * crotchBlend;
            const double legRightToLeftT = detail::smoothrange(-legHalfBand, legHalfBand, p.x);

            std::array<std::pair<double, int>, 4> best{{{-1.0, 0}, {-1.0, 0}, {-1.0, 0}, {-1.0, 0}}};
            auto recordScore = [&](double sc, int jIdx) {
                if (!(sc > 0.0) || !std::isfinite(sc)) return;
                // Deduplicate multi-segment bones (e.g. leftFoot ankle->toes + ankle->heel) by max score
                for (int k = 0; k < 4; ++k) {
                    if (best[size_t(k)].first >= 0.0 && best[size_t(k)].second == jIdx) {
                        if (sc > best[size_t(k)].first) {
                            best[size_t(k)].first = sc;
                            for (int m = k; m > 0 && best[size_t(m)].first > best[size_t(m - 1)].first; --m) {
                                std::swap(best[size_t(m)], best[size_t(m - 1)]);
                            }
                        }
                        return;
                    }
                }
                if (sc > best[3].first) {
                    best[3] = {sc, jIdx};
                    for (int k = 3; k > 0 && best[size_t(k)].first > best[size_t(k - 1)].first; --k) {
                        std::swap(best[size_t(k)], best[size_t(k - 1)]);
                    }
                }
            };

            for (const auto& bs : segs) {
                double sig = (std::max)(2.0, bs.sigmaMm);
                double weightScale = 1.0;

                if (inLeftHand || inRightHand) {
                    const int activeRegion = inLeftHand ? 1 : 2;
                    const int activeLaIdx  = inLeftHand ? lLa : rLa;
                    if (bs.region != activeRegion) continue;
                    if (bs.fingerId >= 0) {
                        if (winFinger < 0) continue;
                        const double fScale = mix(fingerIntro[size_t(bs.fingerId)], sharedIntro, webLongitudinal);
                        if (fScale <= 1e-6) continue;
                        sig = (std::max)(2.0, 4.0 * activeHandScale);
                        if (bs.fingerId == winFinger) {
                            weightScale = fScale;
                        } else if (std::abs(bs.fingerId - winFinger) == 1 && webLongitudinal > 1e-6) {
                            const double dDelta = (std::max)(0.0, fingerMinD[size_t(bs.fingerId)] - bestFingerD);
                            const double webLat = 1.0 - detail::smoothrange(0.0, 9.0 * activeHandScale, dDelta);
                            weightScale = fScale * webLongitudinal * webLat;
                            if (weightScale <= 1e-6) continue;
                        } else {
                            continue;
                        }
                    } else if (bs.isHand) {
                        sig = (std::max)(2.0, handSig);
                        weightScale = handAtten;
                        if (weightScale <= 1e-6) continue;
                    } else if (bs.jointIdx == activeLaIdx && wristArmAtten > 1e-6) {
                        weightScale = wristArmAtten;
                    } else {
                        continue;
                    }
                } else {
                    // Unified smooth torso / arm / pelvis / leg zones (P0-6 + P1-7 + P2-4)
                    if (bs.fingerId >= 0) continue;
                    if (bs.region == 1) {
                        const double shTorsoL = bs.isShoulderOrUpperArm
                            ? (detail::smoothrange(lShY - 110.0 * s, lShY - 60.0 * s, p.y) *
                               detail::smoothrange(-10.0 * s, 30.0 * s, p.x))
                            : 0.0;
                        weightScale *= (std::max)(armMaskL, shTorsoL);
                        if (weightScale <= 1e-6) continue;
                    } else if (bs.region == 2) {
                        const double shTorsoR = bs.isShoulderOrUpperArm
                            ? (detail::smoothrange(rShY - 110.0 * s, rShY - 60.0 * s, p.y) *
                               detail::smoothrange(10.0 * s, -30.0 * s, p.x))
                            : 0.0;
                        weightScale *= (std::max)(armMaskR, shTorsoR);
                        if (weightScale <= 1e-6) continue;
                    } else if (bs.region == 0) {
                        double torsoVert = 1.0;
                        if (bs.jointIdx == hipsIdx) {
                            torsoVert = detail::smoothrange(hipsY - 140.0 * s, hipsY - 80.0 * s, p.y);
                        } else {
                            torsoVert = detail::smoothrange(sideCrotchY - 25.0 * s, sideCrotchY + 15.0 * s, p.y);
                        }
                        const double torsoSuppressL = armMaskL * detail::smoothrange(22.0 * s, 58.0 * s, armProjL);
                        const double torsoSuppressR = armMaskR * detail::smoothrange(22.0 * s, 58.0 * s, armProjR);
                        const double torsoArmAtten  = (std::max)(0.0, 1.0 - (std::max)(torsoSuppressL, torsoSuppressR));
                        weightScale *= torsoVert * torsoArmAtten;
                        if (weightScale <= 1e-6) continue;
                    } else if (bs.region == 3 || bs.region == 4) {
                        const double legSideAtten = (bs.region == 3) ? legRightToLeftT : (1.0 - legRightToLeftT);
                        const double legTopAtten  = 1.0 - detail::smoothrange(hipsY + 15.0 * s, hipsY + 65.0 * s, p.y);
                        weightScale *= (1.0 - armDominance) * legSideAtten * legTopAtten;
                        if (weightScale <= 1e-6) continue;
                    }
                }

                // P0-5: Smoothly suppress LowerLeg below ankle (footY - 10*s) so bare heels bind >85% to Foot
                if (bs.isLowerLeg) {
                    const double footY = (bs.region == 3) ? lFootY : rFootY;
                    if (p.y < footY - 10.0 * s) {
                        weightScale *= detail::smoothrange(footY - 45.0 * s, footY - 10.0 * s, p.y);
                        if (weightScale <= 1e-6) continue;
                    }
                }

                const double d = detail::pointSegmentDistMm(p, bs.a, bs.b);
                const double r = d / sig;
                const double score = weightScale * std::exp(-0.5 * r * r) / (1.0 + r * r * 0.25);
                recordScore(score, bs.jointIdx);
            }

            VertexSkin vs{};
            double sum = 0.0;
            for (int k = 0; k < 4; ++k) {
                if (best[size_t(k)].first > 1e-8) {
                    vs.joints[size_t(k)] = uint16_t(best[size_t(k)].second);
                    vs.weights[size_t(k)] = float(best[size_t(k)].first);
                    sum += best[size_t(k)].first;
                }
            }
            if (sum <= 1e-8) {
                vs.joints = {uint16_t(hipsIdx >= 0 ? hipsIdx : 0), 0, 0, 0};
                vs.weights = {1.0f, 0.0f, 0.0f, 0.0f};
            }
            normalizeVertexSkin(vs, nJ, hipsIdx >= 0 ? hipsIdx : 0);
            out.verts[size_t(i)] = vs;
        }
    }, 512);
    return out;
}

// OPT-7: Reusable reference-surface cache (builds CPU 3D spatial grid once and uploads Body to GPU once).
class SurfaceWeightCache {
public:
    SurfaceWeightCache() = default;

    SurfaceWeightCache(const Mesh& src, const MeshSkin& srcSkin, int numJoints, double hintSigmaMm = 18.0) {
        build(src, srcSkin, numJoints, hintSigmaMm);
    }

    ~SurfaceWeightCache() {
        releaseGpu();
    }

    SurfaceWeightCache(const SurfaceWeightCache&) = delete;
    SurfaceWeightCache& operator=(const SurfaceWeightCache&) = delete;

    SurfaceWeightCache(SurfaceWeightCache&& other) noexcept
        : srcSkin_(std::move(other.srcSkin_)),
          grid_(std::move(other.grid_)),
          numJoints_(other.numJoints_),
          nSrc_(other.nSrc_)
#if defined(AVATAR_USE_SKINNING_CUDA) || defined(AVATAR_USE_SKIN_CUDA)
          , gpuHandle_(other.gpuHandle_)
#endif
    {
        other.nSrc_ = 0;
#if defined(AVATAR_USE_SKINNING_CUDA) || defined(AVATAR_USE_SKIN_CUDA)
        other.gpuHandle_ = nullptr;
#endif
    }

    SurfaceWeightCache& operator=(SurfaceWeightCache&& other) noexcept {
        if (this != &other) {
            releaseGpu();
            srcSkin_ = std::move(other.srcSkin_);
            grid_ = std::move(other.grid_);
            numJoints_ = other.numJoints_;
            nSrc_ = other.nSrc_;
            other.nSrc_ = 0;
#if defined(AVATAR_USE_SKINNING_CUDA) || defined(AVATAR_USE_SKIN_CUDA)
            gpuHandle_ = other.gpuHandle_;
            other.gpuHandle_ = nullptr;
#endif
        }
        return *this;
    }

    void build(const Mesh& src, const MeshSkin& srcSkin, int numJoints, double hintSigmaMm = 18.0) {
        releaseGpu();
        numJoints_ = (std::max)(1, numJoints);
        nSrc_ = src.num();
        if (nSrc_ <= 0 || int(srcSkin.size()) != nSrc_) {
            nSrc_ = 0;
            srcSkin_.verts.clear();
            grid_ = detail::UniformSpatialGrid3D{};
            return;
        }
        srcSkin_ = srcSkin;
        // OPT-4: Store a single owned copy of src.p inside grid_ (zero duplicate srcPts storage)
        grid_.build(vector<V>(src.p), hintSigmaMm);

#if defined(AVATAR_USE_SKINNING_CUDA) || defined(AVATAR_USE_SKIN_CUDA)
        if (nSrc_ >= 64) {
            auto& scratch = detail::getHostTransferScratch();
            detail::packSourceForGpu(src, srcSkin, scratch);
            gpuHandle_ = createGpuReferenceSurfaceCUDA(
                scratch.srcF.data(), scratch.srcJ.data(), scratch.srcW.data(), nSrc_, numJoints_);
        }
#endif
    }

    bool valid() const { return nSrc_ > 0 && int(srcSkin_.size()) == nSrc_; }
    bool hasGpuUpload() const {
#if defined(AVATAR_USE_SKINNING_CUDA) || defined(AVATAR_USE_SKIN_CUDA)
        return gpuHandle_ != nullptr;
#else
        return false;
#endif
    }

    MeshSkin transferTo(const Mesh& dst, int kNearest = 4, double sigmaMm = 18.0, bool forceCpu = false) const {
        if (dst.num() == 0 || !valid()) {
            return skinRigid(dst, 0, numJoints_);
        }
        const int kUse = std::clamp(kNearest, 1, 8);
        const double sig = (std::max)(2.0, sigmaMm);

#if defined(AVATAR_USE_SKINNING_CUDA) || defined(AVATAR_USE_SKIN_CUDA)
        // OPT-2 + OPT-3 + OPT-8 + OPT-9: Dispatch GPU only above crossover threshold; reuse thread-local scratch
        const int nDst = dst.num();
        if (!forceCpu && gpuHandle_ != nullptr &&
            nDst >= 1024 && nSrc_ >= 64 && int64_t(nDst) * int64_t(nSrc_) >= 2000000LL) {
            auto& scratch = detail::getHostTransferScratch();
            detail::packDstForGpu(dst, scratch);
            scratch.outJ.resize(size_t(nDst) * 4u);
            scratch.outW.resize(size_t(nDst) * 4u);
            if (transferWeightsWithGpuRefCUDA(gpuHandle_, scratch.dstF.data(), nDst, kUse, float(sig),
                                              scratch.outJ.data(), scratch.outW.data())) {
                MeshSkin out;
                detail::packGpuTransferOutput(scratch.outJ.data(), scratch.outW.data(), nDst, numJoints_, out);
                return out;
            }
        }
#else
        (void)forceCpu;
#endif

        // OPT-6: Exact 3D spatial grid + deterministic multithreaded CPU transfer
        MeshSkin out;
        out.verts.resize(size_t(dst.num()));
        const double inv2Sig2 = 0.5 / (sig * sig);
        detail::parallelForRange(dst.num(), 2048, [&](int beg, int end) {
            std::array<std::pair<double, int>, 8> knn{};
            for (int i = beg; i < end; ++i) {
                grid_.queryKnn(dst.p[size_t(i)], kUse, knn.data());
                out.verts[size_t(i)] = detail::accumulateKnnSkinCpu(knn.data(), kUse, srcSkin_, numJoints_, inv2Sig2);
            }
        });
        return out;
    }

private:
    void releaseGpu() noexcept {
#if defined(AVATAR_USE_SKINNING_CUDA) || defined(AVATAR_USE_SKIN_CUDA)
        if (gpuHandle_ != nullptr) {
            destroyGpuReferenceSurfaceCUDA(gpuHandle_);
            gpuHandle_ = nullptr;
        }
#endif
    }

    MeshSkin                   srcSkin_{};
    detail::UniformSpatialGrid3D grid_{};
    int                        numJoints_ = 1;
    int                        nSrc_      = 0;
#if defined(AVATAR_USE_SKINNING_CUDA) || defined(AVATAR_USE_SKIN_CUDA)
    GpuReferenceSurfaceHandle* gpuHandle_ = nullptr;
#endif
};

using GpuReferenceSkin = SurfaceWeightCache;

// OPT-7 convenience overload using a reusable SurfaceWeightCache / GpuReferenceSkin.
inline MeshSkin transferWeightsFromSurface(const Mesh& dst, const SurfaceWeightCache& cache,
                                           int kNearest = 4, double sigmaMm = 18.0) {
    return cache.transferTo(dst, kNearest, sigmaMm);
}

// Transfer smooth skinning weights from a skinned reference surface (e.g. Body) onto a garment mesh.
// Dispatches to GPU (`skinning.cu`) when compiled with `-DAVATAR_USE_SKINNING_CUDA`, with exact
// spatial-grid + multithreaded CPU fallback.
inline MeshSkin transferWeightsFromSurface(const Mesh& dst, const Mesh& src, const MeshSkin& srcSkin,
                                           int numJoints, int kNearest = 4, double sigmaMm = 18.0) {
    MeshSkin out;
    out.verts.resize(size_t(dst.num()));
    if (dst.num() == 0 || src.num() == 0 || int(srcSkin.size()) != src.num()) {
        return skinRigid(dst, 0, numJoints);
    }
    const int kUse = std::clamp(kNearest, 1, 8);
    const double sig = (std::max)(2.0, sigmaMm);
    const int maxJ = (std::max)(1, numJoints);

#if defined(AVATAR_USE_SKINNING_CUDA) || defined(AVATAR_USE_SKIN_CUDA)
    // OPT-2 + OPT-3 + OPT-8 + OPT-9: Combined source/dst packing into thread-local scratch
    if (dst.num() >= 1024 && src.num() >= 64 && int64_t(dst.num()) * int64_t(src.num()) >= 2000000LL) {
        const int nDst = dst.num();
        const int nSrc = src.num();
        auto& scratch = detail::getHostTransferScratch();
        detail::packDstForGpu(dst, scratch);
        detail::packSourceForGpu(src, srcSkin, scratch);
        scratch.outJ.resize(size_t(nDst) * 4u);
        scratch.outW.resize(size_t(nDst) * 4u);
        if (transferWeightsGpuCUDA(scratch.dstF.data(), nDst,
                                   scratch.srcF.data(), scratch.srcJ.data(), scratch.srcW.data(), nSrc,
                                   kUse, float(sig), maxJ, scratch.outJ.data(), scratch.outW.data())) {
            detail::packGpuTransferOutput(scratch.outJ.data(), scratch.outW.data(), nDst, maxJ, out);
            return out;
        }
    }
#endif

    // OPT-6: Exact 3D spatial grid + deterministic std::thread batching CPU fallback
    const double inv2Sig2 = 0.5 / (sig * sig);
    if (src.num() >= 64) {
        detail::UniformSpatialGrid3D grid;
        grid.build(src.p, sig);
        detail::parallelForRange(dst.num(), 2048, [&](int beg, int end) {
            std::array<std::pair<double, int>, 8> knn{};
            for (int i = beg; i < end; ++i) {
                grid.queryKnn(dst.p[size_t(i)], kUse, knn.data());
                out.verts[size_t(i)] = detail::accumulateKnnSkinCpu(knn.data(), kUse, srcSkin, maxJ, inv2Sig2);
            }
        });
    } else {
        detail::parallelForRange(dst.num(), 2048, [&](int beg, int end) {
            std::array<std::pair<double, int>, 8> knn{};
            for (int i = beg; i < end; ++i) {
                const V p = dst.p[size_t(i)];
                for (int k = 0; k < kUse; ++k) {
                    knn[size_t(k)] = {std::numeric_limits<double>::infinity(), (std::numeric_limits<int>::max)()};
                }
                for (int j = 0; j < src.num(); ++j) {
                    const double d2 = mag2(p - src.p[size_t(j)]);
                    if (!std::isfinite(d2)) continue;
                    if (d2 < knn[size_t(kUse - 1)].first ||
                        (d2 == knn[size_t(kUse - 1)].first && j < knn[size_t(kUse - 1)].second)) {
                        knn[size_t(kUse - 1)] = {d2, j};
                        for (int k = kUse - 1; k > 0; --k) {
                            const auto& a = knn[size_t(k)];
                            const auto& b = knn[size_t(k - 1)];
                            if (a.first < b.first || (a.first == b.first && a.second < b.second)) {
                                std::swap(knn[size_t(k)], knn[size_t(k - 1)]);
                            } else {
                                break;
                            }
                        }
                    }
                }
                out.verts[size_t(i)] = detail::accumulateKnnSkinCpu(knn.data(), kUse, srcSkin, maxJ, inv2Sig2);
            }
        });
    }
    return out;
}

// Bind hair meshes smoothly to `head` (pinned near each chain's root / cranial cap) and hair SpringBone chains.
// P0-2 + P1-8 + P3-5 + P3-6 + OPT-10: Connected-component strand locking (zero mid-strand Voronoi tearing),
// smooth Gaussian top-2 blending across wide multi-chain curtains with exact bilateral L/R symmetry at x=0,
// single-pass per-segment distance computation, and cranial/root pinning honoring rootPinYOffsetMm.
inline MeshSkin skinHairWithSpringChains(const Mesh& hair, const skeleton_template::SkeletonPack& skel,
                                         double rootPinYOffsetMm = 35.0, double chainSigmaMm = 55.0) {
    const int nJ = int(skel.joints.size());
    const int headIdx = skel.findJoint("head");
    if (headIdx < 0) return skinRigid(hair, 0, nJ);
    const int nV = hair.num();
    if (nV <= 0) return MeshSkin{};

    struct HairSeg {
        int    jIdx     = 0;
        V      a{};
        V      b{};
        double len      = 0.0;
        double cumStart = 0.0;
    };
    struct HairChain {
        V               rootPos{};
        V               centroid{};
        double          totalLen = 0.0;
        vector<HairSeg> segs;
    };

    vector<HairChain> chains;
    for (const auto& sp : skel.springs) {
        if (sp.joints.size() < 2) continue;
        const int rootJ = sp.joints[0].jointIndex;
        if (rootJ < 0 || rootJ >= nJ) continue;
        if (!skel.isStrictAncestor(headIdx, rootJ)) continue;

        HairChain hc;
        hc.rootPos = skel.joints[size_t(rootJ)].worldPosMm;
        double cumLen = 0.0;
        V weightedMid{};
        for (size_t k = 0; k + 1 < sp.joints.size(); ++k) {
            const int j0 = sp.joints[k].jointIndex;
            const int j1 = sp.joints[k + 1].jointIndex;
            if (j0 < 0 || j0 >= nJ || j1 < 0 || j1 >= nJ) continue;
            const V a = skel.joints[size_t(j0)].worldPosMm;
            const V b = skel.joints[size_t(j1)].worldPosMm;
            const double segLen = std::sqrt(mag2(b - a));
            hc.segs.push_back({j0, a, b, segLen, cumLen});
            weightedMid += (a + b) * (0.5 * segLen);
            cumLen += segLen;
        }
        hc.totalLen = cumLen;
        hc.centroid = (cumLen > 1e-6) ? (weightedMid * (1.0 / cumLen)) : hc.rootPos;
        if (!hc.segs.empty()) {
            chains.push_back(std::move(hc));
        }
    }
    if (chains.empty()) return skinRigid(hair, headIdx, nJ);

    const size_t nC = chains.size();
    const double sh  = (std::max)(0.1, skel.headHeightM / 0.220);
    const double sig = (std::max)(15.0 * sh, chainSigmaMm * sh);
    const double invSig = 1.0 / sig;
    const double safePinMm = (std::isfinite(rootPinYOffsetMm) && rootPinYOffsetMm > 0.0) ? rootPinYOffsetMm : 0.0;
    const V headPos = skel.joints[size_t(headIdx)].worldPosMm;
    const V skullCenter = headPos + V{0.0, 65.0 * sh, -8.0 * sh};

    // 1. Build vertex connected components on hair.faces (ignoring degenerate / out-of-range indices)
    vector<int> dsuParent(static_cast<size_t>(nV));
    for (int i = 0; i < nV; ++i) dsuParent[size_t(i)] = i;
    auto dsuFind = [&](int x) {
        int r = x;
        while (dsuParent[size_t(r)] != r) r = dsuParent[size_t(r)];
        while (dsuParent[size_t(x)] != r) {
            int nxt = dsuParent[size_t(x)];
            dsuParent[size_t(x)] = r;
            x = nxt;
        }
        return r;
    };
    auto dsuUnion = [&](int a, int b) {
        int ra = dsuFind(a);
        int rb = dsuFind(b);
        if (ra != rb) {
            if (ra < rb) dsuParent[size_t(rb)] = ra;
            else dsuParent[size_t(ra)] = rb;
        }
    };
    for (const auto& f : hair.faces) {
        int firstValid = -1;
        for (int k = 0; k < 4; ++k) {
            const int v = f[size_t(k)];
            if (v < 0 || v >= nV) continue;
            if (firstValid < 0) firstValid = v;
            else if (v != firstValid) dsuUnion(firstValid, v);
        }
    }
    vector<int> rootToComp(size_t(nV), -1);
    vector<int> compOfVert(size_t(nV), 0);
    int nComps = 0;
    for (int i = 0; i < nV; ++i) {
        const int r = dsuFind(i);
        if (rootToComp[size_t(r)] < 0) rootToComp[size_t(r)] = nComps++;
        compOfVert[size_t(i)] = rootToComp[size_t(r)];
    }

    // Compact indexing for multi-vertex components (OPT-3: avoids allocating per-vertex nV*nC matrix)
    vector<int> compVertCount(size_t(nComps), 0);
    for (int i = 0; i < nV; ++i) {
        ++compVertCount[size_t(compOfVert[size_t(i)])];
    }
    vector<int> multiCompId(size_t(nComps), -1);
    int nMultiComps = 0;
    for (int c = 0; c < nComps; ++c) {
        if (compVertCount[size_t(c)] >= 2) {
            multiCompId[size_t(c)] = nMultiComps++;
        }
    }

    // 2. Single-pass per-vertex distance & segment-score evaluation across all chains (OPT-3 + OPT-10)
    struct ChainEval {
        size_t chainIdx  = 0;
        double minD      = std::numeric_limits<double>::infinity();
        double arcLen    = 0.0;
        int    bestJoint = 0;
        std::array<std::pair<double, int>, 3> topSegs{{{-1.0, 0}, {-1.0, 0}, {-1.0, 0}}};
    };

    auto evalOneChain = [&](const V& p, size_t ci) -> ChainEval {
        ChainEval ev;
        ev.chainIdx = ci;
        ev.bestJoint = chains[ci].segs[0].jIdx;
        ev.topSegs = {{{-1.0, headIdx}, {-1.0, headIdx}, {-1.0, headIdx}}};
        for (const auto& seg : chains[ci].segs) {
            const auto [d, t] = detail::pointSegmentDistAndT(p, seg.a, seg.b);
            if (d < ev.minD) {
                ev.minD = d;
                ev.arcLen = seg.cumStart + t * seg.len;
                ev.bestJoint = seg.jIdx;
            }
            const double ds = d * invSig;
            const double sc = std::exp(-0.5 * ds * ds);
            if (sc > ev.topSegs[2].first) {
                ev.topSegs[2] = {sc, seg.jIdx};
                for (int k = 2; k > 0 && ev.topSegs[size_t(k)].first > ev.topSegs[size_t(k - 1)].first; --k) {
                    std::swap(ev.topSegs[size_t(k)], ev.topSegs[size_t(k - 1)]);
                }
            }
        }
        return ev;
    };

    auto preferChain = [&](double dA, size_t ciA, double dB, size_t ciB, double refX) -> bool {
        if (dA < dB - 1e-9) return true;
        if (dB < dA - 1e-9) return false;
        const double rxA = chains[ciA].rootPos.x;
        const double rxB = chains[ciB].rootPos.x;
        if (refX > 1e-9 && std::abs(rxA - rxB) > 1e-9) return rxA > rxB;
        if (refX < -1e-9 && std::abs(rxA - rxB) > 1e-9) return rxA < rxB;
        return ciA < ciB;
    };

    vector<ChainEval> best1(static_cast<size_t>(nV));
    vector<ChainEval> best2(static_cast<size_t>(nV));
    const size_t multiTableSize = size_t(nMultiComps) * nC;
    vector<double> compSumDist(multiTableSize, 0.0);

    unsigned evalThreads = detail::chooseThreadCount(nV, 2048, 1024);
    if (multiTableSize > 0 && size_t(evalThreads) * multiTableSize > 4000000u) {
        evalThreads = (std::max)(1u, unsigned(4000000u / multiTableSize));
    }
    auto evalRange = [&](int beg, int end, double* localSum) {
        for (int i = beg; i < end; ++i) {
            const V p = hair.p[size_t(i)];
            const int mc = multiCompId[size_t(compOfVert[size_t(i)])];
            ChainEval b1;
            ChainEval b2;
            bool has1 = false;
            bool has2 = false;
            for (size_t ci = 0; ci < nC; ++ci) {
                ChainEval ev = evalOneChain(p, ci);
                if (mc >= 0 && localSum != nullptr) {
                    localSum[size_t(mc) * nC + ci] += ev.minD;
                }
                if (!has1 || preferChain(ev.minD, ci, b1.minD, b1.chainIdx, p.x)) {
                    if (has1) {
                        b2 = b1;
                        has2 = true;
                    }
                    b1 = ev;
                    has1 = true;
                } else if (!has2 || preferChain(ev.minD, ci, b2.minD, b2.chainIdx, p.x)) {
                    b2 = ev;
                    has2 = true;
                }
            }
            best1[size_t(i)] = b1;
            best2[size_t(i)] = has2 ? b2 : b1;
        }
    };

    if (evalThreads <= 1u || nV <= 0) {
        evalRange(0, nV, multiTableSize > 0 ? compSumDist.data() : nullptr);
    } else {
        // Deterministic static chunk partitioning + fixed-order chunk reduction so FP64
        // accumulation order in compSumDist never varies with OS thread scheduling.
        const unsigned nChunks = evalThreads;
        vector<vector<double>> chunkSumDist(multiTableSize > 0 ? nChunks : 0u);
        std::atomic<unsigned> nextChunk{0u};
        std::atomic<bool> errClaimed{false};
        std::exception_ptr workerErr;
        auto runWorker = [&]() noexcept {
            try {
                while (!errClaimed.load(std::memory_order_relaxed)) {
                    const unsigned c = nextChunk.fetch_add(1u, std::memory_order_relaxed);
                    if (c >= nChunks) break;
                    const int beg = static_cast<int>((static_cast<int64_t>(nV) * static_cast<int64_t>(c)) / static_cast<int64_t>(nChunks));
                    const int end = static_cast<int>((static_cast<int64_t>(nV) * static_cast<int64_t>(c + 1u)) / static_cast<int64_t>(nChunks));
                    if (beg >= end) continue;
                    double* localSum = nullptr;
                    if (multiTableSize > 0) {
                        chunkSumDist[c].assign(multiTableSize, 0.0);
                        localSum = chunkSumDist[c].data();
                    }
                    evalRange(beg, end, localSum);
                }
            } catch (...) {
                if (!errClaimed.exchange(true, std::memory_order_acq_rel)) {
                    workerErr = std::current_exception();
                }
            }
        };
        {
            vector<std::thread> workers;
            workers.reserve(evalThreads - 1u);
            detail::detail::ThreadJoinGuard joinGuard(workers);
            for (unsigned t = 0; t + 1u < evalThreads; ++t) {
                try {
                    workers.emplace_back(runWorker);
                } catch (const std::system_error&) {
                    break;
                }
            }
            runWorker();
        }
        if (workerErr) std::rethrow_exception(workerErr);
        if (multiTableSize > 0) {
            for (unsigned c = 0; c < nChunks; ++c) {
                const auto& loc = chunkSumDist[c];
                if (loc.size() == multiTableSize) {
                    for (size_t idx = 0; idx < multiTableSize; ++idx) {
                        compSumDist[idx] += loc[idx];
                    }
                }
            }
        }
    }

    // 3. Classify each connected component as discrete strand lock vs wide multi-chain curtain
    struct CompInfo {
        int    count = 0;
        double sumX  = 0.0;
        bool   lockSingle = true;
        size_t winChain   = 0;
        size_t secondChain = 0;
        V      axis12{1.0, 0.0, 0.0};
        double dChain12 = 0.0;
        double minProj  = std::numeric_limits<double>::infinity();
        double maxProj  = -std::numeric_limits<double>::infinity();
    };
    vector<CompInfo> comps(static_cast<size_t>(nComps));
    vector<int>      compVotes(multiTableSize, 0);

    for (int i = 0; i < nV; ++i) {
        const int c = compOfVert[size_t(i)];
        auto& ci = comps[size_t(c)];
        ++ci.count;
        ci.sumX += hair.p[size_t(i)].x;
        const size_t vBest = best1[size_t(i)].chainIdx;
        const int mc = multiCompId[size_t(c)];
        if (mc >= 0) {
            compVotes[size_t(mc) * nC + vBest] += 1;
        } else {
            ci.winChain = vBest;
        }
    }

    for (int c = 0; c < nComps; ++c) {
        auto& ci = comps[size_t(c)];
        const int mc = multiCompId[size_t(c)];
        if (nC <= 1 || ci.count <= 1 || mc < 0) {
            ci.lockSingle = true;
            if (nC <= 1) ci.winChain = 0;
            continue;
        }
        const double meanX = ci.sumX / double(ci.count);
        const double invCnt = 1.0 / double(ci.count);
        auto rankChainBetter = [&](size_t a, size_t b) -> bool {
            const int va = compVotes[size_t(mc) * nC + a];
            const int vb = compVotes[size_t(mc) * nC + b];
            if (va != vb) return va > vb;
            const double ma = compSumDist[size_t(mc) * nC + a] * invCnt;
            const double mb = compSumDist[size_t(mc) * nC + b] * invCnt;
            return preferChain(ma, a, mb, b, meanX);
        };
        size_t c1 = 0;
        size_t c2 = 1;
        if (!rankChainBetter(c1, c2)) std::swap(c1, c2);
        for (size_t ch = 2; ch < nC; ++ch) {
            if (rankChainBetter(ch, c1)) {
                c2 = c1;
                c1 = ch;
            } else if (rankChainBetter(ch, c2)) {
                c2 = ch;
            }
        }
        ci.winChain = c1;
        ci.secondChain = c2;

        V diff = chains[c2].centroid - chains[c1].centroid;
        double d12 = std::sqrt(mag2(diff));
        if (d12 <= 1e-3) {
            diff = chains[c2].rootPos - chains[c1].rootPos;
            d12 = std::sqrt(mag2(diff));
        }
        ci.dChain12 = d12;
        ci.axis12 = (d12 > 1e-6) ? (diff * (1.0 / d12)) : V{1.0, 0.0, 0.0};
    }

    // Measure component chord spread along axis12 for multi-vertex components
    if (nC >= 2) {
        for (int i = 0; i < nV; ++i) {
            auto& ci = comps[size_t(compOfVert[size_t(i)])];
            if (ci.count < 2) continue;
            const double proj = dot(hair.p[size_t(i)], ci.axis12);
            ci.minProj = (std::min)(ci.minProj, proj);
            ci.maxProj = (std::max)(ci.maxProj, proj);
        }
        for (int c = 0; c < nComps; ++c) {
            auto& ci = comps[size_t(c)];
            const int mc = multiCompId[size_t(c)];
            if (ci.count < 2 || mc < 0) continue;
            const double invCnt = 1.0 / double(ci.count);
            const double meanX = ci.sumX * invCnt;
            const double voteFrac1 = double(compVotes[size_t(mc) * nC + ci.winChain]) * invCnt;
            const double m1 = compSumDist[size_t(mc) * nC + ci.winChain] * invCnt;
            const double m2 = compSumDist[size_t(mc) * nC + ci.secondChain] * invCnt;
            const double projSpan12 = (ci.maxProj >= ci.minProj) ? (ci.maxProj - ci.minProj) : 0.0;

            // Exact symmetric straddle between two mirrored chains -> smooth curtain blend for bilateral symmetry
            if (std::abs(meanX) <= 1e-6 && std::abs(m1 - m2) <= 1e-6) {
                ci.lockSingle = false;
            } else if (voteFrac1 >= 0.78 || projSpan12 < 0.9 * ci.dChain12) {
                ci.lockSingle = true;
            } else {
                ci.lockSingle = false;
            }
        }
    }

    // P1-6: Clean root + upper-crown cranial-cap pinning strictly gated on safePinMm > 1e-6
    // (no ev.minD vertical high-pass band; crown dome strictly above brows/ears).
    auto computeHeadPin = [&](const V& p, const ChainEval& ev) -> double {
        if (safePinMm <= 1e-6) return 0.0;
        const auto& ch = chains[ev.chainIdx];
        const double pinSpan = (std::max)(8.0 * sh, (std::min)(safePinMm * 1.15 * sh, 0.75 * ch.totalLen));
        const double wArc = 1.0 - detail::smoothrange(0.0, pinSpan, ev.arcLen);
        double wRoot = 0.0;
        const double rootSphereSpan = (std::min)(safePinMm * sh, 0.70 * ch.totalLen);
        if (rootSphereSpan > 1e-6) {
            const double dRoot = std::sqrt(mag2(p - ch.rootPos));
            wRoot = 1.0 - detail::smoothrange(0.0, rootSphereSpan, dRoot);
        }
        const double dSkull = std::sqrt(mag2(p - skullCenter));
        const double crownFloorY = headPos.y + (safePinMm + 35.0) * sh;
        const double skullMask =
            (1.0 - detail::smoothrange(78.0 * sh, 92.0 * sh, dSkull)) *
            detail::smoothrange(crownFloorY, crownFloorY + 28.0 * sh, p.y);
        return (std::max)({wArc, wRoot, skullMask});
    };

    // 4. Final parallel weight assembly
    MeshSkin out;
    out.verts.resize(size_t(nV));
    detail::parallelForRange(nV, 2048, [&](int beg, int end) {
        struct ActiveChainHit {
            ChainEval ev;
            double    rawW  = 0.0;
            double    wHead = 0.0;
        };
        vector<ActiveChainHit> activeChains;
        activeChains.reserve(nC);
        vector<std::pair<double, int>> acc;
        acc.reserve(nC * 2u + 2u);

        for (int i = beg; i < end; ++i) {
            const V p = hair.p[size_t(i)];
            const auto& ci = comps[size_t(compOfVert[size_t(i)])];
            const auto& ev1 = best1[size_t(i)];
            const auto& ev2 = best2[size_t(i)];

            // Exact symmetric midline point in a 1-vertex component blends active symmetric chains equally
            const bool singleVertMidlineTie =
                (nC >= 2 && ci.count == 1 && std::abs(p.x) <= 1e-6 &&
                 ev1.chainIdx != ev2.chainIdx && std::abs(ev1.minD - ev2.minD) <= 1e-6);

            VertexSkin vs{};
            if (ci.lockSingle && !singleVertMidlineTie) {
                // Discrete strand lock: reuse cached ChainEval whenever possible (zero redundant work)
                ChainEval lockedEv;
                if (ci.winChain == ev1.chainIdx) {
                    lockedEv = ev1;
                } else if (nC >= 2 && ci.winChain == ev2.chainIdx) {
                    lockedEv = ev2;
                } else {
                    lockedEv = evalOneChain(p, ci.winChain);
                }

                const double wHead = computeHeadPin(p, lockedEv);
                double sSum = 0.0;
                for (int k = 0; k < 3; ++k) {
                    if (lockedEv.topSegs[size_t(k)].first > 1e-4) sSum += lockedEv.topSegs[size_t(k)].first;
                }
                if (wHead >= 0.999) {
                    vs.joints = {uint16_t(headIdx), 0, 0, 0};
                    vs.weights = {1.0f, 0.0f, 0.0f, 0.0f};
                } else if (sSum <= 1e-4) {
                    const double rem = 1.0 - wHead;
                    vs.joints = {uint16_t(lockedEv.bestJoint), uint16_t(headIdx), 0, 0};
                    vs.weights = {float(rem), float(wHead), 0.0f, 0.0f};
                } else {
                    const double rem = 1.0 - wHead;
                    vs.joints[0] = uint16_t(headIdx);
                    vs.weights[0] = float(wHead);
                    for (int k = 0; k < 3; ++k) {
                        if (lockedEv.topSegs[size_t(k)].first > 1e-4) {
                            vs.joints[size_t(k + 1)] = uint16_t(lockedEv.topSegs[size_t(k)].second);
                            vs.weights[size_t(k + 1)] = float(rem * (lockedEv.topSegs[size_t(k)].first / sSum));
                        }
                    }
                }
            } else {
                // P1-5 + P2-5: Wide multi-chain curtain: accumulate smooth Gaussian weights across ALL
                // active chains within minD + 2.2 * sig, contributing up to top-2 segments per chain,
                // with C1-smooth scale-invariant soft-gating when > 4 joints compete for the 4 VRM slots.
                activeChains.clear();
                const double globalMinD = ev1.minD;
                double sumRawW = 0.0;
                for (size_t chIdx = 0; chIdx < nC; ++chIdx) {
                    ChainEval ev = (chIdx == ev1.chainIdx) ? ev1
                                 : ((nC >= 2 && chIdx == ev2.chainIdx) ? ev2 : evalOneChain(p, chIdx));
                    const double deltaD = (std::max)(0.0, ev.minD - globalMinD);
                    if (deltaD >= 2.2 * sig) continue;
                    const double u = deltaD * invSig;
                    const double rawW = std::exp(-0.5 * u * u) *
                                        (1.0 - detail::smoothrange(1.5 * sig, 2.2 * sig, deltaD));
                    if (rawW > 1e-9 && std::isfinite(rawW)) {
                        activeChains.push_back({ev, rawW, computeHeadPin(p, ev)});
                        sumRawW += rawW;
                    }
                }
                if (activeChains.empty() || !(sumRawW > 1e-9)) {
                    activeChains.clear();
                    activeChains.push_back({ev1, 1.0, computeHeadPin(p, ev1)});
                    sumRawW = 1.0;
                }

                const double invSumRawW = 1.0 / sumRawW;
                double top1RawW = 0.0;
                double top2RawW = 0.0;
                double top3RawW = 0.0;
                double wHead = 0.0;
                for (const auto& hit : activeChains) {
                    const double rw = hit.rawW;
                    if (rw >= top1RawW) {
                        top3RawW = top2RawW;
                        top2RawW = top1RawW;
                        top1RawW = rw;
                    } else if (rw >= top2RawW) {
                        top3RawW = top2RawW;
                        top2RawW = rw;
                    } else if (rw > top3RawW) {
                        top3RawW = rw;
                    }
                    wHead += (rw * invSumRawW) * hit.wHead;
                }

                if (wHead >= 0.999) {
                    vs.joints = {uint16_t(headIdx), 0, 0, 0};
                    vs.weights = {1.0f, 0.0f, 0.0f, 0.0f};
                } else {
                    acc.clear();
                    auto addWeight = [&](int jIdx, double w) {
                        if (!(w > 1e-9) || !std::isfinite(w)) return;
                        for (auto& kv : acc) {
                            if (kv.second == jIdx) {
                                kv.first += w;
                                return;
                            }
                        }
                        acc.push_back({w, jIdx});
                    };

                    if (wHead > 1e-6) addWeight(headIdx, wHead);

                    // Smooth slot-budget attenuation for secondary segments when a 3rd chain or head pin
                    // enters the 4-slot glTF/VRM skinning budget: keeps 2-chain distal curtains at full
                    // 2-seg/chain fidelity while eliminating >4-slot ridges and joint-boundary dips on 3+ chains.
                    const double safeMaxRawW = (std::max)(1e-12, top1RawW);
                    const double headSlotUse = detail::smoothrange(0.0, 0.06, wHead);
                    const double thirdChainUse = detail::smoothrange(0.0, 0.06, top3RawW / safeMaxRawW);
                    const double globalSec = 1.0 - (std::max)(headSlotUse, thirdChainUse);

                    for (const auto& hit : activeChains) {
                        const double f_c = hit.rawW * invSumRawW;
                        const double wHead_c = hit.wHead;
                        const double rem = f_c * (1.0 - wHead_c);
                        if (rem <= 1e-9) continue;

                        double segW[2]{0.0, 0.0};
                        segW[0] = (hit.ev.topSegs[0].first > 1e-4) ? hit.ev.topSegs[0].first : 0.0;
                        segW[1] = (hit.ev.topSegs[1].first > 1e-4) ? (hit.ev.topSegs[1].first * globalSec) : 0.0;
                        const double sSum = segW[0] + segW[1];
                        if (sSum <= 1e-4) {
                            addWeight(hit.ev.bestJoint, rem);
                        } else {
                            const double invS = rem / sSum;
                            for (int k = 0; k < 2; ++k) {
                                if (segW[k] > 0.0) {
                                    addWeight(hit.ev.topSegs[size_t(k)].second, segW[k] * invS);
                                }
                            }
                        }
                    }

                    std::sort(acc.begin(), acc.end(), [](const auto& a, const auto& b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                    });

                    const int nAcc = int(acc.size());
                    if (nAcc <= 4) {
                        for (int k = 0; k < nAcc; ++k) {
                            vs.joints[size_t(k)] = uint16_t(acc[size_t(k)].second);
                            vs.weights[size_t(k)] = float(acc[size_t(k)].first);
                        }
                    } else {
                        // C1-smooth scale-invariant soft-gating around the 5th weight (gateFloor = acc[4].first):
                        // guarantees zero truncation cliffs and exact bilateral x=0 symmetry when pairs tie.
                        const double gateFloor = acc[4].first;
                        double keptSum = 0.0;
                        std::array<double, 4> gatedW{0.0, 0.0, 0.0, 0.0};
                        if (gateFloor > 1e-12) {
                            const double invGateFloor = 1.0 / gateFloor;
                            for (int k = 0; k < 4; ++k) {
                                const double w = acc[size_t(k)].first;
                                if (w > gateFloor) {
                                    const double gw = w * detail::smoothstep01((w - gateFloor) * invGateFloor);
                                    gatedW[size_t(k)] = gw;
                                    keptSum += gw;
                                }
                            }
                        }
                        if (keptSum > 1e-9) {
                            const double invKept = 1.0 / keptSum;
                            for (int k = 0; k < 4; ++k) {
                                if (gatedW[size_t(k)] > 0.0) {
                                    vs.joints[size_t(k)] = uint16_t(acc[size_t(k)].second);
                                    vs.weights[size_t(k)] = float(gatedW[size_t(k)] * invKept);
                                }
                            }
                        } else {
                            // Degenerate >=5-way exact tie: fall back cleanly without dividing by zero
                            for (int k = 0; k < 4; ++k) {
                                vs.joints[size_t(k)] = uint16_t(acc[size_t(k)].second);
                                vs.weights[size_t(k)] = float(acc[size_t(k)].first);
                            }
                        }
                    }
                }
            }
            normalizeVertexSkin(vs, nJ, headIdx);
            out.verts[size_t(i)] = vs;
        }
    });
    return out;
}

// OPT-11: Copy exact neck seam skinning weights from nearest Body vertices onto Face's neck boundary loop
// using UniformSpatialGrid3D, and smoothly blend the 1-ring adjacent vertices above faceNeckLoop (50/50).
inline void matchNeckSeamWeights(MeshSkin& faceSkin, const Loop& faceNeckLoop,
                                 const Mesh& face, const Mesh& body, const MeshSkin& bodySkin) {
    if (int(faceSkin.size()) != face.num() || int(bodySkin.size()) != body.num() ||
        body.num() == 0 || faceNeckLoop.empty()) {
        return;
    }

    int maxJ = 1;
    for (const auto& vs : bodySkin.verts) {
        for (int c = 0; c < 4; ++c) maxJ = (std::max)(maxJ, int(vs.joints[size_t(c)]) + 1);
    }
    for (const auto& vs : faceSkin.verts) {
        for (int c = 0; c < 4; ++c) maxJ = (std::max)(maxJ, int(vs.joints[size_t(c)]) + 1);
    }

    detail::UniformSpatialGrid3D bodyGrid;
    bodyGrid.build(body.p, 18.0);

    const int nF = face.num();
    vector<uint8_t> onSeam(size_t(nF), 0u);
    double seamMinY = std::numeric_limits<double>::infinity();
    for (int fIdx : faceNeckLoop) {
        if (fIdx < 0 || fIdx >= nF) continue;
        onSeam[size_t(fIdx)] = 1u;
        const double py = face.p[size_t(fIdx)].y;
        if (std::isfinite(py)) seamMinY = (std::min)(seamMinY, py);
        std::pair<double, int> nn{};
        bodyGrid.queryKnn(face.p[size_t(fIdx)], 1, &nn);
        if (std::isfinite(nn.first) && nn.second >= 0 && nn.second < body.num()) {
            faceSkin.verts[size_t(fIdx)] = bodySkin.verts[size_t(nn.second)];
        }
    }

    if (face.faces.empty()) return;

    // Collect 1-ring edge-adjacent vertices above/next to faceNeckLoop (P3-5: exclude downward collar/cap verts)
    vector<vector<int>> seamNeighbors(static_cast<size_t>(nF));
    for (const auto& q : face.faces) {
        for (int e = 0; e < 4; ++e) {
            const int u = q[size_t(e)];
            const int v = q[size_t((e + 1) & 3)];
            if (u < 0 || u >= nF || v < 0 || v >= nF || u == v) continue;
            if (onSeam[size_t(u)] && !onSeam[size_t(v)]) {
                if (!std::isfinite(seamMinY) || face.p[size_t(v)].y >= seamMinY - 1.0) {
                    auto& nb = seamNeighbors[size_t(v)];
                    if (std::find(nb.begin(), nb.end(), u) == nb.end()) nb.push_back(u);
                }
            } else if (onSeam[size_t(v)] && !onSeam[size_t(u)]) {
                if (!std::isfinite(seamMinY) || face.p[size_t(u)].y >= seamMinY - 1.0) {
                    auto& nb = seamNeighbors[size_t(u)];
                    if (std::find(nb.begin(), nb.end(), v) == nb.end()) nb.push_back(v);
                }
            }
        }
    }

    for (int u = 0; u < nF; ++u) {
        const auto& nb = seamNeighbors[size_t(u)];
        if (nb.empty()) continue;

        std::array<std::pair<double, uint16_t>, 16> acc{};
        int nAcc = 0;
        auto addW = [&](uint16_t j, double w) {
            if (!(w > 1e-7) || !std::isfinite(w)) return;
            for (int a = 0; a < nAcc; ++a) {
                if (acc[size_t(a)].second == j) {
                    acc[size_t(a)].first += w;
                    return;
                }
            }
            if (nAcc < 16) acc[size_t(nAcc++)] = {w, j};
        };

        const VertexSkin orig = faceSkin.verts[size_t(u)];
        for (int c = 0; c < 4; ++c) {
            addW(orig.joints[size_t(c)], 0.5 * double(orig.weights[size_t(c)]));
        }
        const double seamShare = 0.5 / double(nb.size());
        for (int sIdx : nb) {
            const VertexSkin& ss = faceSkin.verts[size_t(sIdx)];
            for (int c = 0; c < 4; ++c) {
                addW(ss.joints[size_t(c)], seamShare * double(ss.weights[size_t(c)]));
            }
        }

        std::sort(acc.begin(), acc.begin() + nAcc, [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        VertexSkin blended{};
        for (int c = 0; c < (std::min)(4, nAcc); ++c) {
            blended.joints[size_t(c)] = acc[size_t(c)].second;
            blended.weights[size_t(c)] = float(acc[size_t(c)].first);
        }
        normalizeVertexSkin(blended, maxJ, int(orig.joints[0]));
        faceSkin.verts[size_t(u)] = blended;
    }
}

} // namespace avatar::skinning

#endif // AVATAR_SKINNING_HPP
