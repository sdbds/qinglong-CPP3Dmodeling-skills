#pragma once
#ifndef AVATAR_CPU_BVH_HPP
#define AVATAR_CPU_BVH_HPP
// Clean-room C++17 SIMD-Accelerated 2-Wide SAH BVH for Exact Double-Precision Ray Queries.
//
// Features:
//   - 12-bucket Surface Area Heuristic (SAH) binned builder with midpoint fallback (leaf size <= 4).
//   - 64-byte cache-line aligned 2-wide Branch nodes with conservatively padded float32 child AABBs
//     (zero false misses against double64 triangles) and SSE2 / ARM NEON dual-slab pruning.
//   - Exact double-precision Moller-Trumbore triangle intersection with deterministic tie-breaking
//     on original triangle index (`Hit::triIndex`), plus early-out `traceAny()` occlusion queries.
//   - Topology-preserving O(N) bottom-up `refit()` for animated/deformed meshes.
//   - Stackless depth-first flattened `LinearNode` export (`linearNodes()`) with `missIndex`.
//   - Direct `fromMesh(const Mesh&)` quad/triangle ingestion with non-finite vertex filtering.

#include "subdiv.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#if !defined(__CUDA_ARCH__) && (defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#  define AVATAR_CPU_BVH_SSE2 1
#  include <emmintrin.h>
#elif !defined(__CUDA_ARCH__) && (defined(__ARM_NEON) || defined(__aarch64__))
#  define AVATAR_CPU_BVH_NEON 1
#  include <arm_neon.h>
#endif

namespace avatar::cpu_bvh {

struct Tri {
    V a{};
    V b{};
    V c{};
    int32_t id = -1;
};

struct Ray {
    V origin{};
    V dir{};
};

struct Hit {
    double t = std::numeric_limits<double>::infinity();
    double u = 0.0;
    double v = 0.0;
    int32_t triIndex = -1;
    int32_t id = -1;

    bool hit() const { return triIndex >= 0; }
};

struct alignas(64) Branch {
    float bMinX[2] = { 1e30f,  1e30f};
    float bMaxX[2] = {-1e30f, -1e30f};
    float bMinY[2] = { 1e30f,  1e30f};
    float bMaxY[2] = {-1e30f, -1e30f};
    float bMinZ[2] = { 1e30f,  1e30f};
    float bMaxZ[2] = {-1e30f, -1e30f};
    int32_t child[2] = {-1, -1};  // Internal: branch index >= 0 (when count == 0); Leaf: start index in tris()
    uint32_t count[2] = {0u, 0u}; // > 0 => leaf triangle count; 0 => internal (child >= 0) or empty (child < 0)

    bool isEmpty(int slot) const { return count[slot] == 0u && child[slot] < 0; }
    bool isLeaf(int slot) const { return count[slot] > 0u; }
    bool isInternal(int slot) const { return count[slot] == 0u && child[slot] >= 0; }
};

static_assert(sizeof(Branch) == 64, "avatar::cpu_bvh::Branch must occupy exactly one 64-byte cache line");

struct LinearNode {
    float bMin[3] = { 1e30f,  1e30f,  1e30f};
    float bMax[3] = {-1e30f, -1e30f, -1e30f};
    int32_t triStart = 0;
    int32_t triCount = 0;   // > 0 for leaf, 0 for internal
    int32_t missIndex = -1; // Next node index on AABB miss (or after leaf), -1 to terminate
};

namespace detail {

struct BoxD {
    V lo{ std::numeric_limits<double>::infinity(),
          std::numeric_limits<double>::infinity(),
          std::numeric_limits<double>::infinity()};
    V hi{-std::numeric_limits<double>::infinity(),
         -std::numeric_limits<double>::infinity(),
         -std::numeric_limits<double>::infinity()};

    void expand(const V& p) {
        lo.x = (std::min)(lo.x, p.x);
        lo.y = (std::min)(lo.y, p.y);
        lo.z = (std::min)(lo.z, p.z);
        hi.x = (std::max)(hi.x, p.x);
        hi.y = (std::max)(hi.y, p.y);
        hi.z = (std::max)(hi.z, p.z);
    }

    void expand(const BoxD& o) {
        lo.x = (std::min)(lo.x, o.lo.x);
        lo.y = (std::min)(lo.y, o.lo.y);
        lo.z = (std::min)(lo.z, o.lo.z);
        hi.x = (std::max)(hi.x, o.hi.x);
        hi.y = (std::max)(hi.y, o.hi.y);
        hi.z = (std::max)(hi.z, o.hi.z);
    }

    bool valid() const {
        return lo.x <= hi.x && lo.y <= hi.y && lo.z <= hi.z &&
               std::isfinite(lo.x) && std::isfinite(lo.y) && std::isfinite(lo.z) &&
               std::isfinite(hi.x) && std::isfinite(hi.y) && std::isfinite(hi.z);
    }

    double halfArea() const {
        if (!valid()) return 0.0;
        const double dx = (std::max)(0.0, hi.x - lo.x);
        const double dy = (std::max)(0.0, hi.y - lo.y);
        const double dz = (std::max)(0.0, hi.z - lo.z);
        return dx * dy + dy * dz + dz * dx;
    }
};

inline bool isFiniteV(const V& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline double axisCoord(const V& v, int axis) {
    return (axis == 0) ? v.x : ((axis == 1) ? v.y : v.z);
}

inline BoxD triBounds(const Tri& t) {
    BoxD b;
    if (isFiniteV(t.a) && isFiniteV(t.b) && isFiniteV(t.c)) {
        b.expand(t.a);
        b.expand(t.b);
        b.expand(t.c);
    }
    return b;
}

inline V triCentroid(const Tri& t) {
    if (!isFiniteV(t.a) || !isFiniteV(t.b) || !isFiniteV(t.c)) return V{};
    return (t.a + t.b + t.c) * (1.0 / 3.0);
}

inline float padMinF(double v) {
    constexpr double kLim = 1e30;
    if (!std::isfinite(v)) return -1e30f;
    const float f = static_cast<float>(std::clamp(v, -kLim, kLim));
    const float eps = 1e-5f * (std::max)(std::abs(f), 1.0f);
    return f - eps;
}

inline float padMaxF(double v) {
    constexpr double kLim = 1e30;
    if (!std::isfinite(v)) return 1e30f;
    const float f = static_cast<float>(std::clamp(v, -kLim, kLim));
    const float eps = 1e-5f * (std::max)(std::abs(f), 1.0f);
    return f + eps;
}

inline void storeBoxInSlot(Branch& br, int slot, const BoxD& b) {
    if (!b.valid()) {
        br.bMinX[slot] =  1e30f; br.bMaxX[slot] = -1e30f;
        br.bMinY[slot] =  1e30f; br.bMaxY[slot] = -1e30f;
        br.bMinZ[slot] =  1e30f; br.bMaxZ[slot] = -1e30f;
        return;
    }
    br.bMinX[slot] = padMinF(b.lo.x); br.bMaxX[slot] = padMaxF(b.hi.x);
    br.bMinY[slot] = padMinF(b.lo.y); br.bMaxY[slot] = padMaxF(b.hi.y);
    br.bMinZ[slot] = padMinF(b.lo.z); br.bMaxZ[slot] = padMaxF(b.hi.z);
}

inline void storeFloatBoxInSlot(Branch& br, int slot, const float lo[3], const float hi[3]) {
    br.bMinX[slot] = lo[0]; br.bMaxX[slot] = hi[0];
    br.bMinY[slot] = lo[1]; br.bMaxY[slot] = hi[1];
    br.bMinZ[slot] = lo[2]; br.bMaxZ[slot] = hi[2];
}

inline float safeInvDirF(double d) {
    return static_cast<float>(1.0 / d);
}

inline float conservativeTMinF(double tMin) {
    const double clamped = std::clamp(tMin, -1e30, 1e30);
    const float f = static_cast<float>(clamped);
    const float eps = 1e-4f * (std::max)(std::abs(f), 1.0f);
    return f - eps;
}

inline float conservativeTMaxF(double tMax) {
    const double clamped = std::clamp(tMax, -1e30, 1e30);
    const float f = static_cast<float>(clamped);
    const float eps = 1e-4f * (std::max)(std::abs(f), 1.0f);
    return f + eps;
}

inline int intersectBranch2(
    const Branch& br,
    float ox, float oy, float oz,
    float ix, float iy, float iz,
    float tMinF, float tMaxF,
    float& tNear0, float& tNear1
) {
    const bool negX = std::signbit(ix);
    const bool negY = std::signbit(iy);
    const bool negZ = std::signbit(iz);
#if defined(AVATAR_CPU_BVH_SSE2)
    const __m128 vOx = _mm_set1_ps(ox);
    const __m128 vOy = _mm_set1_ps(oy);
    const __m128 vOz = _mm_set1_ps(oz);
    const __m128 vIx = _mm_set1_ps(ix);
    const __m128 vIy = _mm_set1_ps(iy);
    const __m128 vIz = _mm_set1_ps(iz);

    const __m128 minX = _mm_castpd_ps(_mm_load_sd(reinterpret_cast<const double*>(br.bMinX)));
    const __m128 maxX = _mm_castpd_ps(_mm_load_sd(reinterpret_cast<const double*>(br.bMaxX)));
    const __m128 minY = _mm_castpd_ps(_mm_load_sd(reinterpret_cast<const double*>(br.bMinY)));
    const __m128 maxY = _mm_castpd_ps(_mm_load_sd(reinterpret_cast<const double*>(br.bMaxY)));
    const __m128 minZ = _mm_castpd_ps(_mm_load_sd(reinterpret_cast<const double*>(br.bMinZ)));
    const __m128 maxZ = _mm_castpd_ps(_mm_load_sd(reinterpret_cast<const double*>(br.bMaxZ)));

    const __m128 xNear = _mm_mul_ps(_mm_sub_ps(negX ? maxX : minX, vOx), vIx);
    const __m128 xFar  = _mm_mul_ps(_mm_sub_ps(negX ? minX : maxX, vOx), vIx);
    const __m128 yNear = _mm_mul_ps(_mm_sub_ps(negY ? maxY : minY, vOy), vIy);
    const __m128 yFar  = _mm_mul_ps(_mm_sub_ps(negY ? minY : maxY, vOy), vIy);
    const __m128 zNear = _mm_mul_ps(_mm_sub_ps(negZ ? maxZ : minZ, vOz), vIz);
    const __m128 zFar  = _mm_mul_ps(_mm_sub_ps(negZ ? minZ : maxZ, vOz), vIz);

    // Put tNear/tMinF and tFar/tMaxF as the SECOND operand so SSE2 min/max absorbs 0 * inf = NaN safely.
    __m128 tNear = _mm_max_ps(xNear, _mm_set1_ps(tMinF));
    tNear = _mm_max_ps(yNear, tNear);
    tNear = _mm_max_ps(zNear, tNear);

    __m128 tFar = _mm_min_ps(xFar, _mm_set1_ps(tMaxF));
    tFar = _mm_min_ps(yFar, tFar);
    tFar = _mm_min_ps(zFar, tFar);

    const __m128 valid = _mm_and_ps(
        _mm_and_ps(_mm_cmple_ps(minX, maxX), _mm_cmple_ps(minY, maxY)),
        _mm_cmple_ps(minZ, maxZ));
    const int mask = _mm_movemask_ps(_mm_and_ps(valid, _mm_cmple_ps(tNear, tFar))) & 3;
    alignas(16) float nearArr[4];
    _mm_store_ps(nearArr, tNear);
    tNear0 = nearArr[0];
    tNear1 = nearArr[1];
    return mask;
#elif defined(AVATAR_CPU_BVH_NEON)
    const float32x2_t vOx = vdup_n_f32(ox);
    const float32x2_t vOy = vdup_n_f32(oy);
    const float32x2_t vOz = vdup_n_f32(oz);
    const float32x2_t vIx = vdup_n_f32(ix);
    const float32x2_t vIy = vdup_n_f32(iy);
    const float32x2_t vIz = vdup_n_f32(iz);

    const float32x2_t minX = vld1_f32(br.bMinX);
    const float32x2_t maxX = vld1_f32(br.bMaxX);
    const float32x2_t minY = vld1_f32(br.bMinY);
    const float32x2_t maxY = vld1_f32(br.bMaxY);
    const float32x2_t minZ = vld1_f32(br.bMinZ);
    const float32x2_t maxZ = vld1_f32(br.bMaxZ);

    const float32x2_t xNear = vmul_f32(vsub_f32(negX ? maxX : minX, vOx), vIx);
    const float32x2_t xFar  = vmul_f32(vsub_f32(negX ? minX : maxX, vOx), vIx);
    const float32x2_t yNear = vmul_f32(vsub_f32(negY ? maxY : minY, vOy), vIy);
    const float32x2_t yFar  = vmul_f32(vsub_f32(negY ? minY : maxY, vOy), vIy);
    const float32x2_t zNear = vmul_f32(vsub_f32(negZ ? maxZ : minZ, vOz), vIz);
    const float32x2_t zFar  = vmul_f32(vsub_f32(negZ ? minZ : maxZ, vOz), vIz);

#if defined(__aarch64__)
    float32x2_t tNear = vmaxnm_f32(xNear, vdup_n_f32(tMinF));
    tNear = vmaxnm_f32(yNear, tNear);
    tNear = vmaxnm_f32(zNear, tNear);

    float32x2_t tFar = vminnm_f32(xFar, vdup_n_f32(tMaxF));
    tFar = vminnm_f32(yFar, tFar);
    tFar = vminnm_f32(zFar, tFar);
#else
    auto nanSafeMax = [](float32x2_t val, float32x2_t acc) -> float32x2_t {
        return vbsl_f32(vceq_f32(val, val), vmax_f32(val, acc), acc);
    };
    auto nanSafeMin = [](float32x2_t val, float32x2_t acc) -> float32x2_t {
        return vbsl_f32(vceq_f32(val, val), vmin_f32(val, acc), acc);
    };
    float32x2_t tNear = nanSafeMax(xNear, vdup_n_f32(tMinF));
    tNear = nanSafeMax(yNear, tNear);
    tNear = nanSafeMax(zNear, tNear);

    float32x2_t tFar = nanSafeMin(xFar, vdup_n_f32(tMaxF));
    tFar = nanSafeMin(yFar, tFar);
    tFar = nanSafeMin(zFar, tFar);
#endif

    const uint32x2_t valid = vand_u32(
        vand_u32(vcle_f32(minX, maxX), vcle_f32(minY, maxY)),
        vcle_f32(minZ, maxZ));
    const uint32x2_t cmp = vand_u32(valid, vcle_f32(tNear, tFar));
    tNear0 = vget_lane_f32(tNear, 0);
    tNear1 = vget_lane_f32(tNear, 1);
    return (vget_lane_u32(cmp, 0) ? 1 : 0) | (vget_lane_u32(cmp, 1) ? 2 : 0);
#else
    int mask = 0;
    float nearOut[2] = {1e30f, 1e30f};
    for (int s = 0; s < 2; ++s) {
        if (!(br.bMinX[s] <= br.bMaxX[s] && br.bMinY[s] <= br.bMaxY[s] && br.bMinZ[s] <= br.bMaxZ[s])) {
            continue;
        }
        const float xNear = ((negX ? br.bMaxX[s] : br.bMinX[s]) - ox) * ix;
        const float xFar  = ((negX ? br.bMinX[s] : br.bMaxX[s]) - ox) * ix;
        const float yNear = ((negY ? br.bMaxY[s] : br.bMinY[s]) - oy) * iy;
        const float yFar  = ((negY ? br.bMinY[s] : br.bMaxY[s]) - oy) * iy;
        const float zNear = ((negZ ? br.bMaxZ[s] : br.bMinZ[s]) - oz) * iz;
        const float zFar  = ((negZ ? br.bMinZ[s] : br.bMaxZ[s]) - oz) * iz;

        float tn = tMinF;
        if (!std::isnan(xNear) && xNear > tn) tn = xNear;
        if (!std::isnan(yNear) && yNear > tn) tn = yNear;
        if (!std::isnan(zNear) && zNear > tn) tn = zNear;

        float tf = tMaxF;
        if (!std::isnan(xFar) && xFar < tf) tf = xFar;
        if (!std::isnan(yFar) && yFar < tf) tf = yFar;
        if (!std::isnan(zFar) && zFar < tf) tf = zFar;

        nearOut[s] = tn;
        if (tn <= tf) mask |= (1 << s);
    }
    tNear0 = nearOut[0];
    tNear1 = nearOut[1];
    return mask;
#endif
}

inline bool intersectTriMT(
    const Tri& tri,
    const Ray& r,
    double tMin,
    double tMax,
    double& outT,
    double& outU,
    double& outV
) {
    const V e1 = tri.b - tri.a;
    const V e2 = tri.c - tri.a;
    const V pvec = cross(r.dir, e2);
    const double det = dot(e1, pvec);
    if (!std::isfinite(det) || std::abs(det) <= 1e-18) return false;
    const double invDet = 1.0 / det;
    const V tvec = r.origin - tri.a;
    const double u = dot(tvec, pvec) * invDet;
    if (!std::isfinite(u) || u < -1e-12 || u > 1.0 + 1e-12) return false;
    const V qvec = cross(tvec, e1);
    const double v = dot(r.dir, qvec) * invDet;
    if (!std::isfinite(v) || v < -1e-12 || u + v > 1.0 + 1e-12) return false;
    const double t = dot(e2, qvec) * invDet;
    if (!std::isfinite(t) || t < tMin || t > tMax) return false;
    outT = t;
    outU = std::clamp(u, 0.0, 1.0);
    outV = std::clamp(v, 0.0, (std::max)(0.0, 1.0 - outU));
    return true;
}

} // namespace detail

class CpuBvh {
public:
    static constexpr int kNumBuckets = 12;
    static constexpr uint32_t kMaxLeafSize = 4u;
    static constexpr int kMaxDepth = 96;

    CpuBvh() = default;

    bool empty() const { return branches_.empty() || tris_.empty(); }
    size_t triangleCount() const { return tris_.size(); }
    size_t branchCount() const { return branches_.size(); }

    const std::vector<Tri>& tris() const { return tris_; }
    std::vector<Tri>& tris() { return tris_; }
    const std::vector<int32_t>& originalIndices() const { return origIndex_; }
    const std::vector<Branch>& branches() const { return branches_; }

    void build(std::vector<Tri> inputTris) {
        branches_.clear();
        tris_.clear();
        origIndex_.clear();
        inputTriCount_ = 0;

        if (inputTris.size() > static_cast<size_t>((std::numeric_limits<int32_t>::max)() / 2)) {
            throw std::overflow_error("avatar::cpu_bvh::CpuBvh::build: triangle count exceeds INT32_MAX / 2");
        }
        if (inputTris.empty()) return;

        struct BuildItem {
            Tri tri;
            detail::BoxD box;
            V centroid{};
            int32_t origIdx = -1;
        };

        std::vector<BuildItem> items;
        items.reserve(inputTris.size());
        for (size_t i = 0; i < inputTris.size(); ++i) {
            const Tri& t = inputTris[i];
            if (!detail::isFiniteV(t.a) || !detail::isFiniteV(t.b) || !detail::isFiniteV(t.c)) continue;
            BuildItem it;
            it.tri = t;
            it.box = detail::triBounds(it.tri);
            if (!it.box.valid()) continue;
            it.centroid = detail::triCentroid(it.tri);
            it.origIdx = static_cast<int32_t>(i);
            items.push_back(it);
        }
        const size_t n = items.size();
        if (n == 0) return;
        inputTriCount_ = inputTris.size();

        branches_.reserve((std::max)(size_t(1), n / 2));

        // Handle tiny meshes (<= kMaxLeafSize) in a single root branch with 1 leaf slot.
        if (n <= kMaxLeafSize) {
            detail::BoxD rootBox;
            for (const auto& it : items) rootBox.expand(it.box);
            Branch root{};
            detail::storeBoxInSlot(root, 0, rootBox);
            root.child[0] = 0;
            root.count[0] = static_cast<uint32_t>(n);
            root.child[1] = -1;
            root.count[1] = 0u;
            branches_.push_back(root);
        } else {
            auto partitionRange = [&](size_t start, size_t end) -> size_t {
                const size_t count = end - start;
                detail::BoxD geomBox;
                detail::BoxD centBox;
                for (size_t i = start; i < end; ++i) {
                    geomBox.expand(items[i].box);
                    if (detail::isFiniteV(items[i].centroid)) {
                        centBox.expand(items[i].centroid);
                    }
                }

                const double parentArea = geomBox.halfArea();
                int bestAxis = -1;
                int bestSplit = -1;
                double bestCost = std::numeric_limits<double>::infinity();

                if (centBox.valid() && parentArea > 1e-24) {
                    struct Bucket {
                        detail::BoxD box;
                        uint32_t count = 0u;
                    };

                    for (int axis = 0; axis < 3; ++axis) {
                        const double cLo = detail::axisCoord(centBox.lo, axis);
                        const double cHi = detail::axisCoord(centBox.hi, axis);
                        const double extent = cHi - cLo;
                        if (!std::isfinite(extent) || extent <= 1e-12) continue;

                        std::array<Bucket, kNumBuckets> buckets{};
                        const double invExtent = static_cast<double>(kNumBuckets) / extent;
                        for (size_t i = start; i < end; ++i) {
                            const double c = detail::axisCoord(items[i].centroid, axis);
                            int b = static_cast<int>((c - cLo) * invExtent);
                            b = std::clamp(b, 0, kNumBuckets - 1);
                            buckets[static_cast<size_t>(b)].box.expand(items[i].box);
                            buckets[static_cast<size_t>(b)].count++;
                        }

                        std::array<detail::BoxD, kNumBuckets - 1> leftBoxes{};
                        std::array<uint32_t, kNumBuckets - 1> leftCounts{};
                        detail::BoxD runBox;
                        uint32_t runCount = 0u;
                        for (int s = 0; s < kNumBuckets - 1; ++s) {
                            if (buckets[static_cast<size_t>(s)].count > 0u) {
                                runBox.expand(buckets[static_cast<size_t>(s)].box);
                                runCount += buckets[static_cast<size_t>(s)].count;
                            }
                            leftBoxes[static_cast<size_t>(s)] = runBox;
                            leftCounts[static_cast<size_t>(s)] = runCount;
                        }

                        detail::BoxD rightBox;
                        uint32_t rightCount = 0u;
                        for (int s = kNumBuckets - 2; s >= 0; --s) {
                            const size_t rb = static_cast<size_t>(s + 1);
                            if (buckets[rb].count > 0u) {
                                rightBox.expand(buckets[rb].box);
                                rightCount += buckets[rb].count;
                            }
                            const uint32_t lc = leftCounts[static_cast<size_t>(s)];
                            if (lc == 0u || rightCount == 0u) continue;
                            const double cost = 0.5 + (static_cast<double>(lc) * leftBoxes[static_cast<size_t>(s)].halfArea() +
                                                       static_cast<double>(rightCount) * rightBox.halfArea()) / parentArea;
                            if (cost < bestCost) {
                                bestCost = cost;
                                bestAxis = axis;
                                bestSplit = s + 1;
                            }
                        }
                    }
                }

                size_t mid = start + count / 2;
                if (bestAxis >= 0 && bestSplit > 0) {
                    const double cLo = detail::axisCoord(centBox.lo, bestAxis);
                    const double cHi = detail::axisCoord(centBox.hi, bestAxis);
                    const double invExtent = static_cast<double>(kNumBuckets) / (cHi - cLo);
                    auto itMid = std::partition(
                        items.begin() + static_cast<std::ptrdiff_t>(start),
                        items.begin() + static_cast<std::ptrdiff_t>(end),
                        [&](const BuildItem& it) {
                            const double c = detail::axisCoord(it.centroid, bestAxis);
                            const int b = std::clamp(static_cast<int>((c - cLo) * invExtent), 0, kNumBuckets - 1);
                            return b < bestSplit;
                        }
                    );
                    const size_t partIdx = static_cast<size_t>(itMid - items.begin());
                    if (partIdx > start && partIdx < end) {
                        mid = partIdx;
                    }
                } else if (centBox.valid()) {
                    // Midpoint fallback along widest centroid axis.
                    const double ex = centBox.hi.x - centBox.lo.x;
                    const double ey = centBox.hi.y - centBox.lo.y;
                    const double ez = centBox.hi.z - centBox.lo.z;
                    int axis = 0;
                    if (ey > ex && ey >= ez) axis = 1;
                    else if (ez > ex && ez > ey) axis = 2;
                    if (detail::axisCoord(centBox.hi, axis) - detail::axisCoord(centBox.lo, axis) > 1e-12) {
                        std::nth_element(
                            items.begin() + static_cast<std::ptrdiff_t>(start),
                            items.begin() + static_cast<std::ptrdiff_t>(mid),
                            items.begin() + static_cast<std::ptrdiff_t>(end),
                            [axis](const BuildItem& a, const BuildItem& b) {
                                return detail::axisCoord(a.centroid, axis) < detail::axisCoord(b.centroid, axis);
                            }
                        );
                    }
                }
                return mid;
            };

            struct SubtreeResult {
                detail::BoxD box;
                int32_t branchIdx = -1;
            };

            auto buildNode = [&](auto&& self, size_t start, size_t end, int depth) -> SubtreeResult {
                const int32_t myIdx = static_cast<int32_t>(branches_.size());
                branches_.push_back(Branch{});

                const size_t mid = partitionRange(start, end);
                const std::array<std::pair<size_t, size_t>, 2> spans = {{{start, mid}, {mid, end}}};

                detail::BoxD totalBox;
                for (int slot = 0; slot < 2; ++slot) {
                    const size_t s0 = spans[static_cast<size_t>(slot)].first;
                    const size_t s1 = spans[static_cast<size_t>(slot)].second;
                    const size_t cnt = s1 - s0;
                    if (cnt == 0) {
                        branches_[static_cast<size_t>(myIdx)].child[slot] = -1;
                        branches_[static_cast<size_t>(myIdx)].count[slot] = 0u;
                    } else if (cnt <= kMaxLeafSize || depth >= kMaxDepth) {
                        detail::BoxD leafBox;
                        for (size_t i = s0; i < s1; ++i) leafBox.expand(items[i].box);
                        detail::storeBoxInSlot(branches_[static_cast<size_t>(myIdx)], slot, leafBox);
                        branches_[static_cast<size_t>(myIdx)].child[slot] = static_cast<int32_t>(s0);
                        branches_[static_cast<size_t>(myIdx)].count[slot] = static_cast<uint32_t>(cnt);
                        totalBox.expand(leafBox);
                    } else {
                        const SubtreeResult sub = self(self, s0, s1, depth + 1);
                        detail::storeBoxInSlot(branches_[static_cast<size_t>(myIdx)], slot, sub.box);
                        branches_[static_cast<size_t>(myIdx)].child[slot] = sub.branchIdx;
                        branches_[static_cast<size_t>(myIdx)].count[slot] = 0u;
                        totalBox.expand(sub.box);
                    }
                }
                return SubtreeResult{totalBox, myIdx};
            };

            (void)buildNode(buildNode, 0, n, 0);
        }

        tris_.reserve(n);
        origIndex_.reserve(n);
        for (const auto& it : items) {
            tris_.push_back(it.tri);
            origIndex_.push_back(it.origIdx);
        }
    }

    // Bottom-up topology-preserving AABB refit after mutating `tris()` in place.
    void refit() {
        if (branches_.empty()) return;
        for (int32_t bi = static_cast<int32_t>(branches_.size()) - 1; bi >= 0; --bi) {
            Branch& br = branches_[static_cast<size_t>(bi)];
            for (int slot = 0; slot < 2; ++slot) {
                if (br.isEmpty(slot)) {
                    detail::BoxD emptyBox;
                    detail::storeBoxInSlot(br, slot, emptyBox);
                } else if (br.isLeaf(slot)) {
                    detail::BoxD leafBox;
                    const size_t beg = static_cast<size_t>(br.child[slot]);
                    const size_t end = beg + static_cast<size_t>(br.count[slot]);
                    for (size_t ti = beg; ti < end; ++ti) {
                        leafBox.expand(detail::triBounds(tris_[ti]));
                    }
                    detail::storeBoxInSlot(br, slot, leafBox);
                } else {
                    const Branch& ch = branches_[static_cast<size_t>(br.child[slot])];
                    float lo[3] = { 1e30f,  1e30f,  1e30f};
                    float hi[3] = {-1e30f, -1e30f, -1e30f};
                    bool any = false;
                    for (int cs = 0; cs < 2; ++cs) {
                        if (ch.isEmpty(cs)) continue;
                        if (ch.bMinX[cs] <= ch.bMaxX[cs] && ch.bMinY[cs] <= ch.bMaxY[cs] && ch.bMinZ[cs] <= ch.bMaxZ[cs]) {
                            lo[0] = (std::min)(lo[0], ch.bMinX[cs]); hi[0] = (std::max)(hi[0], ch.bMaxX[cs]);
                            lo[1] = (std::min)(lo[1], ch.bMinY[cs]); hi[1] = (std::max)(hi[1], ch.bMaxY[cs]);
                            lo[2] = (std::min)(lo[2], ch.bMinZ[cs]); hi[2] = (std::max)(hi[2], ch.bMaxZ[cs]);
                            any = true;
                        }
                    }
                    if (any) {
                        detail::storeFloatBoxInSlot(br, slot, lo, hi);
                    } else {
                        detail::BoxD emptyBox;
                        detail::storeBoxInSlot(br, slot, emptyBox);
                    }
                }
            }
        }
    }

    // Update triangles from original-order triangle list and perform bottom-up AABB refit.
    // Falls back to full `build()` if triangle count changed.
    void refit(const std::vector<Tri>& updatedOriginalTris) {
        if (updatedOriginalTris.size() != tris_.size() || tris_.size() != inputTriCount_) {
            build(updatedOriginalTris);
            return;
        }
        for (size_t i = 0; i < tris_.size(); ++i) {
            tris_[i] = updatedOriginalTris[static_cast<size_t>(origIndex_[i])];
        }
        refit();
    }

    // Update triangles from a deformed Mesh with matching topology and refit AABBs.
    void refit(const Mesh& mesh) {
        std::vector<Tri> updated = extractMeshTris(mesh);
        refit(updated);
    }

    // Export stackless depth-first flattened nodes with `missIndex` for flat/GPU traversal.
    std::vector<LinearNode> linearNodes() const {
        std::vector<LinearNode> out;
        if (branches_.empty() || tris_.empty()) return out;
        out.reserve(branches_.size() * 2);

        auto slotValid = [](const Branch& br, int slot) -> bool {
            return !br.isEmpty(slot) &&
                   br.bMinX[slot] <= br.bMaxX[slot] &&
                   br.bMinY[slot] <= br.bMaxY[slot] &&
                   br.bMinZ[slot] <= br.bMaxZ[slot];
        };

        auto emitSlot = [&](auto&& self, int32_t branchIdx, int slot) -> void {
            const Branch& br = branches_[static_cast<size_t>(branchIdx)];
            if (!slotValid(br, slot)) return;

            const size_t myPos = out.size();
            LinearNode node{};
            node.bMin[0] = br.bMinX[slot]; node.bMax[0] = br.bMaxX[slot];
            node.bMin[1] = br.bMinY[slot]; node.bMax[1] = br.bMaxY[slot];
            node.bMin[2] = br.bMinZ[slot]; node.bMax[2] = br.bMaxZ[slot];

            if (br.isLeaf(slot)) {
                node.triStart = br.child[slot];
                node.triCount = static_cast<int32_t>(br.count[slot]);
                out.push_back(node);
            } else {
                node.triStart = 0;
                node.triCount = 0;
                out.push_back(node);
                const int32_t childBranch = br.child[slot];
                self(self, childBranch, 0);
                self(self, childBranch, 1);
            }

            out[myPos].missIndex = static_cast<int32_t>(out.size());
        };

        const Branch& root = branches_[0];
        const bool has0 = slotValid(root, 0);
        const bool has1 = slotValid(root, 1);
        if (has0 && has1) {
            // Emit a single root bounding node covering both slots so traversal always starts at index 0.
            LinearNode rootNode{};
            rootNode.bMin[0] = (std::min)(root.bMinX[0], root.bMinX[1]);
            rootNode.bMax[0] = (std::max)(root.bMaxX[0], root.bMaxX[1]);
            rootNode.bMin[1] = (std::min)(root.bMinY[0], root.bMinY[1]);
            rootNode.bMax[1] = (std::max)(root.bMaxY[0], root.bMaxY[1]);
            rootNode.bMin[2] = (std::min)(root.bMinZ[0], root.bMinZ[1]);
            rootNode.bMax[2] = (std::max)(root.bMaxZ[0], root.bMaxZ[1]);
            rootNode.triStart = 0;
            rootNode.triCount = 0;
            out.push_back(rootNode);
            emitSlot(emitSlot, 0, 0);
            emitSlot(emitSlot, 0, 1);
            out[0].missIndex = static_cast<int32_t>(out.size());
        } else if (has0) {
            emitSlot(emitSlot, 0, 0);
        } else if (has1) {
            emitSlot(emitSlot, 0, 1);
        }

        const int32_t total = static_cast<int32_t>(out.size());
        for (auto& n : out) {
            if (n.missIndex >= total) n.missIndex = -1;
        }
        return out;
    }

    // Closest-hit ray query: SIMD dual-slab AABB pruning + exact double-precision Moller-Trumbore.
    // Order-independent closest hit with deterministic tie-breaking on original `triIndex`.
    Hit traceClosest(const Ray& r, double tMin = 1e-9, double tMax = 1e30) const {
        Hit best{};
        if (branches_.empty() || tris_.empty()) return best;
        if (!detail::isFiniteV(r.origin) || !detail::isFiniteV(r.dir) || mag2(r.dir) <= 1e-30) return best;
        if (!std::isfinite(tMin) || !std::isfinite(tMax) || tMax < tMin) return best;

        if (std::abs(r.origin.x) > 1e30 || std::abs(r.origin.y) > 1e30 || std::abs(r.origin.z) > 1e30) {
            double curTMax = tMax;
            for (size_t ti = 0; ti < tris_.size(); ++ti) {
                double t = 0.0, u = 0.0, v = 0.0;
                if (detail::intersectTriMT(tris_[ti], r, tMin, curTMax, t, u, v)) {
                    const int32_t origIdx = origIndex_[ti];
                    if (t < best.t || (t == best.t && (best.triIndex < 0 || origIdx < best.triIndex))) {
                        best.t = t;
                        best.u = u;
                        best.v = v;
                        best.triIndex = origIdx;
                        best.id = tris_[ti].id;
                        curTMax = t;
                    }
                }
            }
            return best;
        }

        const float ox = static_cast<float>(r.origin.x);
        const float oy = static_cast<float>(r.origin.y);
        const float oz = static_cast<float>(r.origin.z);
        const float ix = detail::safeInvDirF(r.dir.x);
        const float iy = detail::safeInvDirF(r.dir.y);
        const float iz = detail::safeInvDirF(r.dir.z);
        const float tMinF = detail::conservativeTMinF(tMin);

        double curTMax = tMax;
        float curTMaxF = detail::conservativeTMaxF(curTMax);

        struct StackEntry {
            int32_t idx;
            uint32_t count; // 0 => internal branch, > 0 => deferred leaf
            float tNear;
        };
        StackEntry stack[128];
        int sp = 0;
        stack[sp++] = {0, 0u, tMinF};

        auto testLeaf = [&](int32_t start, uint32_t cnt) {
            const size_t beg = static_cast<size_t>(start);
            const size_t end = beg + static_cast<size_t>(cnt);
            for (size_t ti = beg; ti < end; ++ti) {
                double t = 0.0, u = 0.0, v = 0.0;
                if (detail::intersectTriMT(tris_[ti], r, tMin, curTMax, t, u, v)) {
                    const int32_t origIdx = origIndex_[ti];
                    if (t < best.t || (t == best.t && (best.triIndex < 0 || origIdx < best.triIndex))) {
                        best.t = t;
                        best.u = u;
                        best.v = v;
                        best.triIndex = origIdx;
                        best.id = tris_[ti].id;
                        curTMax = t;
                        curTMaxF = detail::conservativeTMaxF(curTMax);
                    }
                }
            }
        };

        while (sp > 0) {
            const StackEntry entry = stack[--sp];
            if (entry.tNear > curTMaxF) continue;
            if (entry.count > 0u) {
                testLeaf(entry.idx, entry.count);
                continue;
            }

            const Branch& br = branches_[static_cast<size_t>(entry.idx)];
            float tNear0 = 1e30f;
            float tNear1 = 1e30f;
            const int mask = detail::intersectBranch2(br, ox, oy, oz, ix, iy, iz, tMinF, curTMaxF, tNear0, tNear1);
            const bool hit0 = ((mask & 1) != 0) && !br.isEmpty(0);
            const bool hit1 = ((mask & 2) != 0) && !br.isEmpty(1);

            if (!hit0 && !hit1) continue;

            // Visit closer child first; defer farther child (leaf or internal) so tightened curTMaxF prunes it.
            if (hit0 && hit1) {
                int first = 0;
                int second = 1;
                if (tNear1 < tNear0) {
                    first = 1;
                    second = 0;
                }
                const float nearNear = (first == 0) ? tNear0 : tNear1;
                const float farNear  = (first == 0) ? tNear1 : tNear0;
                if (br.isLeaf(first)) {
                    testLeaf(br.child[first], br.count[first]);
                    if (farNear <= curTMaxF) {
                        if (br.isLeaf(second)) {
                            testLeaf(br.child[second], br.count[second]);
                        } else if (sp < 128) {
                            stack[sp++] = {br.child[second], 0u, farNear};
                        }
                    }
                } else {
                    if (sp < 128) stack[sp++] = {br.child[second], br.count[second], farNear};
                    if (sp < 128) stack[sp++] = {br.child[first], 0u, nearNear};
                }
            } else {
                const int s = hit0 ? 0 : 1;
                const float sNear = (s == 0) ? tNear0 : tNear1;
                if (br.isLeaf(s)) {
                    testLeaf(br.child[s], br.count[s]);
                } else if (sp < 128) {
                    stack[sp++] = {br.child[s], 0u, sNear};
                }
            }
        }

        return best;
    }

    // Early-out occlusion query: returns true as soon as any triangle intersects [tMin, tMax].
    bool traceAny(const Ray& r, double tMin = 1e-9, double tMax = 1e30) const {
        if (branches_.empty() || tris_.empty()) return false;
        if (!detail::isFiniteV(r.origin) || !detail::isFiniteV(r.dir) || mag2(r.dir) <= 1e-30) return false;
        if (!std::isfinite(tMin) || !std::isfinite(tMax) || tMax < tMin) return false;

        if (std::abs(r.origin.x) > 1e30 || std::abs(r.origin.y) > 1e30 || std::abs(r.origin.z) > 1e30) {
            for (size_t ti = 0; ti < tris_.size(); ++ti) {
                double t = 0.0, u = 0.0, v = 0.0;
                if (detail::intersectTriMT(tris_[ti], r, tMin, tMax, t, u, v)) {
                    return true;
                }
            }
            return false;
        }

        const float ox = static_cast<float>(r.origin.x);
        const float oy = static_cast<float>(r.origin.y);
        const float oz = static_cast<float>(r.origin.z);
        const float ix = detail::safeInvDirF(r.dir.x);
        const float iy = detail::safeInvDirF(r.dir.y);
        const float iz = detail::safeInvDirF(r.dir.z);
        const float tMinF = detail::conservativeTMinF(tMin);
        const float tMaxF = detail::conservativeTMaxF(tMax);

        int32_t stack[128];
        int sp = 0;
        stack[sp++] = 0;

        auto testLeafAny = [&](int32_t start, uint32_t cnt) -> bool {
            const size_t beg = static_cast<size_t>(start);
            const size_t end = beg + static_cast<size_t>(cnt);
            for (size_t ti = beg; ti < end; ++ti) {
                double t = 0.0, u = 0.0, v = 0.0;
                if (detail::intersectTriMT(tris_[ti], r, tMin, tMax, t, u, v)) {
                    return true;
                }
            }
            return false;
        };

        while (sp > 0) {
            const Branch& br = branches_[static_cast<size_t>(stack[--sp])];
            float tNear0 = 1e30f;
            float tNear1 = 1e30f;
            const int mask = detail::intersectBranch2(br, ox, oy, oz, ix, iy, iz, tMinF, tMaxF, tNear0, tNear1);
            const bool hit0 = ((mask & 1) != 0) && !br.isEmpty(0);
            const bool hit1 = ((mask & 2) != 0) && !br.isEmpty(1);

            if (hit0) {
                if (br.isLeaf(0)) {
                    if (testLeafAny(br.child[0], br.count[0])) return true;
                } else if (sp < 128) {
                    stack[sp++] = br.child[0];
                }
            }
            if (hit1) {
                if (br.isLeaf(1)) {
                    if (testLeafAny(br.child[1], br.count[1])) return true;
                } else if (sp < 128) {
                    stack[sp++] = br.child[1];
                }
            }
        }

        return false;
    }

    // Build a CpuBvh from an avatar::Mesh, triangulating quads as (0,1,2) + (0,2,3)
    // and triangles cleanly while skipping out-of-range or non-finite vertices.
    static CpuBvh fromMesh(const Mesh& mesh) {
        CpuBvh bvh;
        bvh.build(extractMeshTris(mesh));
        return bvh;
    }

private:
    static std::vector<Tri> extractMeshTris(const Mesh& mesh) {
        std::vector<Tri> out;
        out.reserve(mesh.faces.size() * 2);
        const int nv = mesh.num();
        for (size_t fi = 0; fi < mesh.faces.size(); ++fi) {
            const Quad& q = mesh.faces[fi];
            const int i0 = q[0];
            const int i1 = q[1];
            const int i2 = q[2];
            const int i3 = q[3];
            if (i0 < 0 || i0 >= nv || i1 < 0 || i1 >= nv || i2 < 0 || i2 >= nv) continue;
            const V& p0 = mesh.p[static_cast<size_t>(i0)];
            const V& p1 = mesh.p[static_cast<size_t>(i1)];
            const V& p2 = mesh.p[static_cast<size_t>(i2)];
            if (!detail::isFiniteV(p0) || !detail::isFiniteV(p1) || !detail::isFiniteV(p2)) continue;
            const int32_t faceId = static_cast<int32_t>(fi);
            out.push_back(Tri{p0, p1, p2, faceId});
            if (i3 >= 0 && i3 < nv && i3 != i2 && i3 != i0 && i3 != i1) {
                const V& p3 = mesh.p[static_cast<size_t>(i3)];
                if (detail::isFiniteV(p3)) {
                    out.push_back(Tri{p0, p2, p3, faceId});
                }
            }
        }
        return out;
    }

    std::vector<Branch> branches_{};
    std::vector<Tri> tris_{};
    std::vector<int32_t> origIndex_{};
    size_t inputTriCount_ = 0;
};

} // namespace avatar::cpu_bvh

#endif // AVATAR_CPU_BVH_HPP
