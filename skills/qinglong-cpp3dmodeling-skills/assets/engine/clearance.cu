#include <cuda_runtime.h>
#include "subdiv.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace avatar {
namespace detail_clearance_cuda {

using U64 = unsigned long long;

struct T {
    double3 p[3];
    int ix[3];
    int part;
    float3 lo, hi;
};

struct alignas(16) TriF {
    float3 p[3];
    int ix[3];
};

struct TriSeam {
    int s[3];
};

struct TriBox {
    int cx0, cx1, cy0, cy1, cz0, cz1;
    int qx0, qx1, qy0, qy1, qz0, qz1;
    uint8_t isLarge;
};

struct Pair {
    unsigned count;
    unsigned interiorCount;
    U64 closestKey;        // Surface witness: (U64(dist_um) << 32) | U64(witnessA)
    U64 interiorKey;       // Interior witness: (U64(dist_um) << 32) | U64(interiorWitnessA)
    uint32_t witnessB;
    uint32_t interiorWitnessB;
};

struct alignas(16) SharedPair {
    U64 closestKey;
    unsigned count;
    unsigned pad;
};

struct QueryVert {
    double3 pos;
    int part;
    uint32_t sampleTri;
};

struct AnatBVHNode {
    float3 lo, hi;
    float3 areaNormalSum;
    float3 centroid;
    float radius;
    int left;
    int right;
    int triStart;
    int triCount;
};

struct AnatPartInfo {
    int part;
    int triStart;
    int triEnd;
    int bvhRoot;
    int bndStart;
    int bndEnd;
    bool isClosed;
    double orientSign;
    float3 lo, hi;
};

std::atomic<bool> gClearanceCudaProcessExiting{false};

inline void registerClearanceCudaExitHandler() noexcept {
    static const bool kRegistered = []() noexcept {
        std::atexit([]() noexcept {
            gClearanceCudaProcessExiting.store(true, std::memory_order_relaxed);
        });
        return true;
    }();
    (void)kRegistered;
}

inline void cudaCheck(cudaError_t e) {
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e));
    }
}

struct ScopedNonBlockingStream {
    cudaStream_t handle = nullptr;

    ScopedNonBlockingStream() = default;
    ScopedNonBlockingStream(const ScopedNonBlockingStream&) = delete;
    ScopedNonBlockingStream& operator=(const ScopedNonBlockingStream&) = delete;

    void create() {
        if (gClearanceCudaProcessExiting.load(std::memory_order_relaxed)) {
            throw std::runtime_error("CUDA error: process is exiting");
        }
        cudaCheck(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking));
    }

    void sync() {
        if (!handle) {
            throw std::runtime_error("CUDA error: null stream");
        }
        cudaCheck(cudaStreamSynchronize(handle));
    }

    ~ScopedNonBlockingStream() noexcept {
        if (handle != nullptr && !gClearanceCudaProcessExiting.load(std::memory_order_relaxed)) {
            (void)cudaStreamSynchronize(handle);
            (void)cudaStreamDestroy(handle);
            (void)cudaGetLastError();
        }
        handle = nullptr;
    }
};

struct StreamSyncGuard {
    cudaStream_t handle = nullptr;
    explicit StreamSyncGuard(cudaStream_t s) noexcept : handle(s) {}
    void release() noexcept { handle = nullptr; }
    ~StreamSyncGuard() noexcept {
        if (handle != nullptr && !gClearanceCudaProcessExiting.load(std::memory_order_relaxed)) {
            (void)cudaStreamSynchronize(handle);
            (void)cudaGetLastError();
        }
    }
};

template <typename Elem>
struct CudaBuf {
    Elem* ptr = nullptr;
    size_t count = 0;
    CudaBuf() = default;
    explicit CudaBuf(size_t n) : count(n) {
        if (n > 0) {
            if (n > (std::numeric_limits<size_t>::max)() / sizeof(Elem)) {
                throw std::runtime_error("CUDA error: buffer byte size overflow");
            }
            cudaCheck(cudaMalloc(&ptr, n * sizeof(Elem)));
        }
    }
    ~CudaBuf() {
        if (ptr && !gClearanceCudaProcessExiting.load(std::memory_order_relaxed)) {
            (void)cudaFree(ptr);
            (void)cudaGetLastError();
        }
        ptr = nullptr;
        count = 0;
    }
    CudaBuf(const CudaBuf&) = delete;
    CudaBuf& operator=(const CudaBuf&) = delete;
    CudaBuf(CudaBuf&& o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0;
    }
    CudaBuf& operator=(CudaBuf&& o) noexcept {
        if (this != &o) {
            if (ptr && !gClearanceCudaProcessExiting.load(std::memory_order_relaxed)) {
                (void)cudaFree(ptr);
                (void)cudaGetLastError();
            }
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }
    void zeroAsync(cudaStream_t stream) {
        if (ptr && count > 0) cudaCheck(cudaMemsetAsync(ptr, 0, count * sizeof(Elem), stream));
    }
    void fillByteAsync(int value, cudaStream_t stream) {
        if (ptr && count > 0) cudaCheck(cudaMemsetAsync(ptr, value, count * sizeof(Elem), stream));
    }
    void uploadAsync(const Elem* src, size_t n, cudaStream_t stream) {
        if (n > count) throw std::runtime_error("CudaBuf upload overflow");
        if (n > 0) cudaCheck(cudaMemcpyAsync(ptr, src, n * sizeof(Elem), cudaMemcpyHostToDevice, stream));
    }
    void downloadAsync(Elem* dst, size_t n, cudaStream_t stream) const {
        if (n > count) throw std::runtime_error("CudaBuf download overflow");
        if (n > 0) cudaCheck(cudaMemcpyAsync(dst, ptr, n * sizeof(Elem), cudaMemcpyDeviceToHost, stream));
    }
};

__device__ __forceinline__ double3 operator+(double3 a, double3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ __forceinline__ double3 operator-(double3 a, double3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ __forceinline__ double3 operator*(double3 a, double k) { return {a.x * k, a.y * k, a.z * k}; }
__device__ __forceinline__ double dp(double3 a, double3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ double3 cp(double3 a, double3 b) {
    return {a.y * b.z - b.y * a.z, a.z * b.x - b.z * a.x, a.x * b.y - a.y * b.x};
}
__device__ __forceinline__ double norm2(double3 a) { return dp(a, a); }
__device__ __forceinline__ double clamp1(double a) { return fmax(0.0, fmin(1.0, a)); }

__device__ __forceinline__ float3 operator+(float3 a, float3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ __forceinline__ float3 operator-(float3 a, float3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ __forceinline__ float3 operator*(float3 a, float k) { return {a.x * k, a.y * k, a.z * k}; }
__device__ __forceinline__ float dpF(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ float3 cpF(float3 a, float3 b) {
    return {a.y * b.z - b.y * a.z, a.z * b.x - b.z * a.x, a.x * b.y - a.y * b.x};
}
__device__ __forceinline__ float norm2F(float3 a) { return dpF(a, a); }
__device__ __forceinline__ float clamp1F(float a) { return fmaxf(0.0f, fminf(1.0f, a)); }

// Fast FP32 conservative coarse triangle-triangle squared distance pre-check.
// Shifts vertices to a.p[0] for local precision and returns 0.0f on any degenerate/huge case
// so the caller conservatively falls back to exact FP64 triTriDist2.
__device__ __forceinline__ float segmentFaceF(float3 p, float3 q, float3 b0, float3 b1, float3 b2) {
    float3 u = b1 - b0, v = b2 - b0, e3 = b2 - b1, n = cpF(u, v), w = p - b0;
    float d = norm2F(n);
    float edgeMax2 = fmaxf(norm2F(u), fmaxf(norm2F(v), norm2F(e3)));
    if (d <= 1e-10f || d <= 1e-12f * edgeMax2 * edgeMax2 || !isfinite(d)) return 0.0f;
    float s = dpF(w, n), t = dpF(q - b0, n);
    float st = s - t;
    bool crosses = (s * t <= 0.0f && fabsf(st) > 1e-8f);
    if (crosses) w = w - (p - q) * (s / st);
    float x = dpF(n, cpF(w, v)), y = dpF(n, cpF(u, w));
    float eps = 1e-4f * d;
    if (x >= -eps && y >= -eps && x + y <= d + eps) return crosses ? 0.0f : (s * s) / d;
    return 1e18f;
}

__device__ __forceinline__ float segmentsF(float3 p, float3 q, float3 a, float3 b) {
    float3 u = q - p, v = b - a, w = p - a;
    float A = dpF(u, u), B = dpF(u, v), C = dpF(v, v), D = dpF(u, w), E = dpF(v, w);
    if (!isfinite(A) || !isfinite(C)) return 0.0f;
    if (A <= 1e-10f && C <= 1e-10f) return norm2F(w);
    if (A <= 1e-10f) {
        float y = clamp1F(E / C);
        return norm2F(w - v * y);
    }
    if (C <= 1e-10f) {
        float x = clamp1F(-D / A);
        return norm2F(w + u * x);
    }
    float det = A * C - B * B;
    if (det <= 1e-3f * A * C || !isfinite(det)) {
        float maxAC = fmaxf(A, C);
        if (maxAC > 250000.0f) return 0.0f; // Force exact FP64 verification on huge (> 500 mm) nearly-parallel edges
        float y0 = clamp1F(E / C), d0 = norm2F(w - v * y0);
        float y1 = clamp1F((B + E) / C), d1 = norm2F(w + u - v * y1);
        float x0 = clamp1F(-D / A), d2 = norm2F(w + u * x0);
        float x1 = clamp1F((B - D) / A), d3 = norm2F(w + u * x1 - v);
        // Subtract conservative midpoint slant + FP32 error bound (0.5 * L * sqrt(1e-3) ~= 0.0158 * L < 0.020 * L)
        // so nearly-parallel crossing edges are never falsely culled while large parallel panels cull cleanly in FP32.
        float minD = fminf(fminf(d0, d1), fminf(d2, d3));
        if (!isfinite(minD)) return 0.0f;
        float err = 0.020f * sqrtf(maxAC);
        float r = fmaxf(0.0f, sqrtf(fmaxf(0.0f, minD)) - err);
        return r * r;
    }
    float x = clamp1F((B * E - C * D) / det);
    float y = (B * x + E) / C;
    if (y < 0.0f) { x = clamp1F(-D / A); y = 0.0f; }
    else if (y > 1.0f) { x = clamp1F((B - D) / A); y = 1.0f; }
    return norm2F(w + u * x - v * y);
}

__device__ float triTriDist2F(const TriF& a, const TriF& b) {
    float3 o = a.p[0];
    float3 ap[3] = {{0.0f, 0.0f, 0.0f}, a.p[1] - o, a.p[2] - o};
    float3 bp[3] = {b.p[0] - o, b.p[1] - o, b.p[2] - o};
    float maxC = 0.0f;
    for (int k = 0; k < 3; k++) {
        maxC = fmaxf(maxC, fmaxf(fabsf(ap[k].x), fmaxf(fabsf(ap[k].y), fabsf(ap[k].z))));
        maxC = fmaxf(maxC, fmaxf(fabsf(bp[k].x), fmaxf(fabsf(bp[k].y), fabsf(bp[k].z))));
    }
    if (maxC > 500.0f || !isfinite(maxC)) return 0.0f;
    float d = 1e20f;
    for (int x = 0; x < 3; x++) {
        float3 p = ap[x], q = ap[(x + 1) % 3];
        float3 r = bp[x], s = bp[(x + 1) % 3];
        d = fminf(d, segmentFaceF(p, q, bp[0], bp[1], bp[2]));
        d = fminf(d, segmentFaceF(r, s, ap[0], ap[1], ap[2]));
        for (int y = 0; y < 3; y++) {
            d = fminf(d, segmentsF(p, q, bp[y], bp[(y + 1) % 3]));
        }
        if (d == 0.0f) return 0.0f;
    }
    return isfinite(d) ? d : 0.0f;
}

// A finite segment piercing a face need not approach any of the other triangle's edges.
// Guard degenerate/sliver triangles with scale-relative cross2 threshold (matching pointTriDist2) so 0/0 never produces NaN.
__device__ double segmentFace(double3 p, double3 q, const T& b) {
    auto u = b.p[1] - b.p[0], v = b.p[2] - b.p[0], e3 = b.p[2] - b.p[1];
    auto n = cp(u, v), w = p - b.p[0];
    double d = norm2(n);
    double edgeMax2 = fmax(norm2(u), fmax(norm2(v), norm2(e3)));
    if (d <= 1e-24 || d <= 1e-16 * edgeMax2 * edgeMax2) return 1.e18;
    const double s = dp(w, n), t = dp(q - b.p[0], n);
    const bool crosses = (s * t <= 0.0 && fabs(s - t) > 1e-20);
    if (crosses) w = w - (p - q) * (s / (s - t));
    double x = dp(n, cp(w, v)), y = dp(n, cp(u, w));
    if (x >= 0.0 && y >= 0.0 && x + y <= d) return crosses ? 0.0 : (s * s) / d;
    return 1.e18;
}

// Squared distance between finite 3D segments [p, q] and [a, b], guarding zero-length and near-parallel edges.
__device__ double segments(double3 p, double3 q, double3 a, double3 b) {
    auto u = q - p, v = b - a, w = p - a;
    double A = dp(u, u), B = dp(u, v), C = dp(v, v), D = dp(u, w), E = dp(v, w);
    if (A <= 1e-24 && C <= 1e-24) return norm2(w);
    if (A <= 1e-24) {
        double y = clamp1(E / C);
        return norm2(w - v * y);
    }
    if (C <= 1e-24) {
        double x = clamp1(-D / A);
        return norm2(w + u * x);
    }
    double det = A * C - B * B;
    if (det <= 1e-15 * A * C) {
        double y0 = clamp1(E / C), d0 = norm2(w - v * y0);
        double y1 = clamp1((B + E) / C), d1 = norm2(w + u - v * y1);
        double x0 = clamp1(-D / A), d2 = norm2(w + u * x0);
        double x1 = clamp1((B - D) / A), d3 = norm2(w + u * x1 - v);
        return fmin(fmin(d0, d1), fmin(d2, d3));
    }
    double x = clamp1((B * E - C * D) / det);
    double y = (B * x + E) / C;
    if (y < 0.0) { x = clamp1(-D / A); y = 0.0; }
    else if (y > 1.0) { x = clamp1((B - D) / A); y = 1.0; }
    return norm2(w + u * x - v * y);
}

__device__ double triTriDist2(const T& a, const T& b) {
    double d = 1.e20;
    for (int x = 0; x < 3; x++) {
        double3 ap = a.p[x], aq = a.p[(x + 1) % 3];
        double3 bp = b.p[x], bq = b.p[(x + 1) % 3];
        d = fmin(d, segmentFace(ap, aq, b));
        d = fmin(d, segmentFace(bp, bq, a));
        for (int y = 0; y < 3; y++) {
            d = fmin(d, segments(ap, aq, b.p[y], b.p[(y + 1) % 3]));
        }
    }
    return d;
}

__device__ __forceinline__ double pointSegDist2(
    double3 p, double3 e0, double3 eVec, double3 e0p, double3 e1p
) {
    double e2 = norm2(eVec);
    if (e2 > 1e-24) {
        double s = clamp1(dp(e0p, eVec) / e2);
        return norm2((e0 + eVec * s) - p);
    }
    return fmin(norm2(e0p), norm2(e1p));
}

__device__ __forceinline__ double pointTriEdgesDist2(
    double3 p, double3 a, double3 b, double3 c,
    double3 ab, double3 ac, double3 ap, double3 bp, double3 cp_v
) {
    double3 bc = c - b;
    double edgeMax2 = fmax(norm2(ab), fmax(norm2(ac), norm2(bc)));
    if (edgeMax2 > 1e-24) {
        double dab = pointSegDist2(p, a, ab, ap, bp);
        double dac = pointSegDist2(p, a, ac, ap, cp_v);
        double dbc = pointSegDist2(p, b, bc, bp, cp_v);
        return fmin(dab, fmin(dac, dbc));
    }
    return fmin(norm2(ap), fmin(norm2(bp), norm2(cp_v)));
}

__device__ double pointTriDist2(double3 p, const T& tri) {
    double3 a = tri.p[0], b = tri.p[1], c = tri.p[2];
    double3 ab = b - a, ac = c - a, ap = p - a;
    double d1 = dp(ab, ap), d2 = dp(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) return norm2(ap);
    double3 bp = p - b;
    double d3 = dp(ab, bp), d4 = dp(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) return norm2(bp);
    double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        if ((d1 - d3) > 1e-24) {
            double v = d1 / (d1 - d3);
            return norm2((a + ab * v) - p);
        }
        return pointTriEdgesDist2(p, a, b, c, ab, ac, ap, bp, p - c);
    }
    double3 cp_v = p - c;
    double d5 = dp(ab, cp_v), d6 = dp(ac, cp_v);
    if (d6 >= 0.0 && d5 <= d6) return norm2(cp_v);
    double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        if ((d2 - d6) > 1e-24) {
            double w = d2 / (d2 - d6);
            return norm2((a + ac * w) - p);
        }
        return pointTriEdgesDist2(p, a, b, c, ab, ac, ap, bp, cp_v);
    }
    double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        double bcDenom = (d4 - d3) + (d5 - d6);
        if (bcDenom > 1e-24) {
            double w = (d4 - d3) / bcDenom;
            return norm2((b + (c - b) * w) - p);
        }
        return pointTriEdgesDist2(p, a, b, c, ab, ac, ap, bp, cp_v);
    }
    double denomSum = va + vb + vc;
    double3 bc = c - b;
    double cross2 = norm2(cp(ab, ac));
    double edgeMax2 = fmax(norm2(ab), fmax(norm2(ac), norm2(bc)));
    if (cross2 <= 1e-16 * edgeMax2 * edgeMax2 || denomSum <= 1e-24) {
        return pointTriEdgesDist2(p, a, b, c, ab, ac, ap, bp, cp_v);
    }
    double denom = 1.0 / denomSum;
    double v = vb * denom;
    double w = vc * denom;
    return norm2((a + ab * v + ac * w) - p);
}

// Exempt legitimate seam-matched (Face, Body) neck-ring contacts where both triangles share
// matched open-boundary neck seam vertex IDs AND have no intersection away from the shared seam.
__device__ __forceinline__ bool isExemptPartClassPair(uint8_t classA, uint8_t classB, bool samePart) {
    // Exempt hair <-> hair (both self-intersection inside a hair mesh and distinct hair layers),
    // hair <-> head_appendage (horns / animal ears emerging through hair), and
    // lash_brow self-overlap (branching feather tufts & lower ticks rooted into lash ribbons).
    if (samePart && classA == 5) return true;
    return (classA == 2 && (classB == 2 || classB == 3)) ||
           (classA == 3 && classB == 2);
}

__device__ bool isNeckSeamExempt(const T& a, const T& b, const TriSeam& sa, const TriSeam& sb) {
    int matchA[3] = {0, 0, 0};
    int matchB[3] = {0, 0, 0};
    int sharedA = 0, sharedB = 0;
    for (int x = 0; x < 3; x++) {
        int sid = sa.s[x];
        if (sid < 0) continue;
        bool seen = false;
        for (int px = 0; px < x; ++px) {
            if (sa.s[px] == sid) { seen = true; break; }
        }
        if (seen) continue;
        // Match each distinct shared seam ID once via closest (a, b) vertex pair so a micro-sliver
        // free vertex that fell inside the same seam weld/tolerance cluster is not miscounted as a 3rd shared vertex.
        int bestX = -1, bestY = -1;
        double bestD2 = 1e300;
        for (int ax = 0; ax < 3; ++ax) {
            if (sa.s[ax] != sid) continue;
            for (int by = 0; by < 3; ++by) {
                if (sb.s[by] != sid) continue;
                double d2 = norm2(a.p[ax] - b.p[by]);
                if (d2 < bestD2) {
                    bestD2 = d2;
                    bestX = ax;
                    bestY = by;
                }
            }
        }
        if (bestX >= 0 && bestY >= 0) {
            if (!matchA[bestX]) { matchA[bestX] = 1; sharedA++; }
            if (!matchB[bestY]) { matchB[bestY] = 1; sharedB++; }
        }
    }
    if (sharedA == 0 || sharedB == 0) return false;
    // Two triangles sharing all 3 vertices are coincident overlapping faces (true collision, never exempt!)
    if (sharedA >= 3 || sharedB >= 3) return false;

    // Scale-relative contact tolerance for a vertex/point at squared distance refD2 from the shared seam:
    // preserves exact 1e-12 mm^2 for normal triangles while preventing micro-sliver false positives.
    auto seamTol2 = [](double refD2) -> double {
        return fmin(1e-12, 1e-6 * refD2);
    };

    auto testSubEdge = [&](double3 s, double3 e, double refBase2, const T& other) -> bool {
        double3 d = e - s;
        double len2 = norm2(d);
        if (len2 < 1e-12) return true; // Skip micro-sliver edges (< 1e-6 mm)
        double len = sqrt(len2);
        double t = fmin(0.25, fmax(0.002, 0.08 / len));
        double3 pOff = s + d * t;
        double refD2 = t * t * refBase2;
        if (refD2 <= 1e-24) return true;
        double tol = seamTol2(refD2);
        if (segmentFace(pOff, e, other) < tol) return false;
        for (int k = 0; k < 3; k++) {
            if (segments(pOff, e, other.p[k], other.p[(k + 1) % 3]) < tol) return false;
        }
        return true;
    };

    double d2CaSeam = 0.0;
    if (sharedA == 1) {
        int sA = -1, a0 = -1, a1 = -1;
        for (int k = 0; k < 3; k++) {
            if (matchA[k]) sA = k;
            else if (a0 < 0) a0 = k;
            else a1 = k;
        }
        if (sA >= 0 && a0 >= 0 && a1 >= 0) {
            double d2a0 = norm2(a.p[a0] - a.p[sA]);
            double d2a1 = norm2(a.p[a1] - a.p[sA]);
            if (d2a0 > 1e-24 && pointTriDist2(a.p[a0], b) < seamTol2(d2a0)) return false;
            if (d2a1 > 1e-24 && pointTriDist2(a.p[a1], b) < seamTol2(d2a1)) return false;
            double d2Opp = pointSegDist2(a.p[sA], a.p[a0], a.p[a1] - a.p[a0],
                                         a.p[sA] - a.p[a0], a.p[sA] - a.p[a1]);
            if (d2Opp > 1e-24) {
                double tolOpp = seamTol2(d2Opp);
                if (segmentFace(a.p[a0], a.p[a1], b) < tolOpp) return false;
                for (int e = 0; e < 3; e++) {
                    if (segments(a.p[a0], a.p[a1], b.p[e], b.p[(e + 1) % 3]) < tolOpp) return false;
                }
            }
            if (!testSubEdge(a.p[sA], a.p[a0], d2a0, b)) return false;
            if (!testSubEdge(a.p[sA], a.p[a1], d2a1, b)) return false;
            double3 ca = (a.p[0] + a.p[1] + a.p[2]) * (1.0 / 3.0);
            d2CaSeam = norm2(ca - a.p[sA]);
        }
    } else if (sharedA == 2) {
        int af = -1, s0 = -1, s1 = -1;
        for (int k = 0; k < 3; k++) {
            if (!matchA[k]) af = k;
            else if (s0 < 0) s0 = k;
            else s1 = k;
        }
        if (af >= 0 && s0 >= 0 && s1 >= 0) {
            double h2 = pointSegDist2(a.p[af], a.p[s0], a.p[s1] - a.p[s0],
                                      a.p[af] - a.p[s0], a.p[af] - a.p[s1]);
            if (h2 > 1e-24 && pointTriDist2(a.p[af], b) < seamTol2(h2)) return false;
            if (!testSubEdge(a.p[s0], a.p[af], h2, b)) return false;
            if (!testSubEdge(a.p[s1], a.p[af], h2, b)) return false;
            double3 ca = (a.p[0] + a.p[1] + a.p[2]) * (1.0 / 3.0);
            d2CaSeam = pointSegDist2(ca, a.p[s0], a.p[s1] - a.p[s0],
                                     ca - a.p[s0], ca - a.p[s1]);
        }
    }

    double d2CbSeam = 0.0;
    if (sharedB == 1) {
        int sB = -1, b0 = -1, b1 = -1;
        for (int k = 0; k < 3; k++) {
            if (matchB[k]) sB = k;
            else if (b0 < 0) b0 = k;
            else b1 = k;
        }
        if (sB >= 0 && b0 >= 0 && b1 >= 0) {
            double d2b0 = norm2(b.p[b0] - b.p[sB]);
            double d2b1 = norm2(b.p[b1] - b.p[sB]);
            if (d2b0 > 1e-24 && pointTriDist2(b.p[b0], a) < seamTol2(d2b0)) return false;
            if (d2b1 > 1e-24 && pointTriDist2(b.p[b1], a) < seamTol2(d2b1)) return false;
            double d2Opp = pointSegDist2(b.p[sB], b.p[b0], b.p[b1] - b.p[b0],
                                         b.p[sB] - b.p[b0], b.p[sB] - b.p[b1]);
            if (d2Opp > 1e-24) {
                double tolOpp = seamTol2(d2Opp);
                if (segmentFace(b.p[b0], b.p[b1], a) < tolOpp) return false;
                for (int e = 0; e < 3; e++) {
                    if (segments(b.p[b0], b.p[b1], a.p[e], a.p[(e + 1) % 3]) < tolOpp) return false;
                }
            }
            if (!testSubEdge(b.p[sB], b.p[b0], d2b0, a)) return false;
            if (!testSubEdge(b.p[sB], b.p[b1], d2b1, a)) return false;
            double3 cb = (b.p[0] + b.p[1] + b.p[2]) * (1.0 / 3.0);
            d2CbSeam = norm2(cb - b.p[sB]);
        }
    } else if (sharedB == 2) {
        int bf = -1, s0 = -1, s1 = -1;
        for (int k = 0; k < 3; k++) {
            if (!matchB[k]) bf = k;
            else if (s0 < 0) s0 = k;
            else s1 = k;
        }
        if (bf >= 0 && s0 >= 0 && s1 >= 0) {
            double h2 = pointSegDist2(b.p[bf], b.p[s0], b.p[s1] - b.p[s0],
                                      b.p[bf] - b.p[s0], b.p[bf] - b.p[s1]);
            if (h2 > 1e-24 && pointTriDist2(b.p[bf], a) < seamTol2(h2)) return false;
            if (!testSubEdge(b.p[s0], b.p[bf], h2, a)) return false;
            if (!testSubEdge(b.p[s1], b.p[bf], h2, a)) return false;
            double3 cb = (b.p[0] + b.p[1] + b.p[2]) * (1.0 / 3.0);
            d2CbSeam = pointSegDist2(cb, b.p[s0], b.p[s1] - b.p[s0],
                                     cb - b.p[s0], cb - b.p[s1]);
        }
    }

    // Catch coplanar 180-degree fold-over along a shared neck seam edge/vertex (scale-relative)
    double3 ca = (a.p[0] + a.p[1] + a.p[2]) * (1.0 / 3.0);
    double3 cb = (b.p[0] + b.p[1] + b.p[2]) * (1.0 / 3.0);
    if ((d2CaSeam > 1e-24 && pointTriDist2(ca, b) < seamTol2(d2CaSeam)) ||
        (d2CbSeam > 1e-24 && pointTriDist2(cb, a) < seamTol2(d2CbSeam))) {
        return false;
    }
    return true;
}

__global__ void checkPairsGrid(
    const T* __restrict__ triangles,
    const float4* __restrict__ dLo,
    const float4* __restrict__ dHi,
    const TriF* __restrict__ triF,
    const TriSeam* __restrict__ triSeams,
    const uint8_t* __restrict__ partClass,
    const TriBox* __restrict__ boxes,
    const int* __restrict__ cellStart,
    const int* __restrict__ cellTris,
    const int* __restrict__ largeTris,
    int numLarge,
    int nx, int ny, int nz,
    int n,
    Pair* __restrict__ results,
    int cols,
    uint32_t* __restrict__ hits,
    bool useShared
) {
    extern __shared__ unsigned char smem[];
    SharedPair* sR = reinterpret_cast<SharedPair*>(smem);
    const int totalPairs = cols * cols;
    if (useShared) {
        for (int idx = threadIdx.x; idx < totalPairs; idx += blockDim.x) {
            sR[idx].closestKey = ~U64(0);
            sR[idx].count = 0u;
            sR[idx].pad = 0u;
        }
        __syncthreads();
    }

    int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i < n) {
        const float4 alo = dLo[i];
        const float4 ahi = dHi[i];
        const int aPart = int(alo.w);
        const uint8_t aClass = (partClass != nullptr) ? partClass[aPart] : uint8_t(0);
        const bool aNeck = (ahi.w != 0.0f);
        const TriF af = triF[i];
        const TriSeam aSeam = (aNeck && triSeams != nullptr) ? triSeams[i] : TriSeam{{-1, -1, -1}};
        const TriBox ba = boxes[i];
        const float ac2x = alo.x + ahi.x, ac2y = alo.y + ahi.y, ac2z = alo.z + ahi.z;
        const float adx = ahi.x - alo.x, ady = ahi.y - alo.y, adz = ahi.z - alo.z;
        const float diagA = sqrtf(adx * adx + ady * ady + adz * adz);

        bool aLoaded = false;
        T a{};
        uint32_t localHit = UINT32_MAX;

        auto testCandidate = [&](int j) {
            const float4 blo = dLo[j];
            const float4 bhi = dHi[j];
            const int bPart = int(blo.w);
            const uint8_t bClass = (partClass != nullptr) ? partClass[bPart] : uint8_t(0);
            const bool same = (alo.w == blo.w);
            if (isExemptPartClassPair(aClass, bClass, same)) return;
            const float pad = same ? 0.002f : 6.01f;
            if (ahi.x + pad < blo.x || bhi.x + pad < alo.x ||
                ahi.y + pad < blo.y || bhi.y + pad < alo.y ||
                ahi.z + pad < blo.z || bhi.z + pad < alo.z) return;

            // Fast bounding-sphere cull from already-loaded AABB registers
            const float sdx = ac2x - (blo.x + bhi.x);
            const float sdy = ac2y - (blo.y + bhi.y);
            const float sdz = ac2z - (blo.z + bhi.z);
            const float bdx = bhi.x - blo.x, bdy = bhi.y - blo.y, bdz = bhi.z - blo.z;
            const float diagB = sqrtf(bdx * bdx + bdy * bdy + bdz * bdz);
            const float maxDist2 = diagA + diagB + 2.0f * pad;
            if (sdx * sdx + sdy * sdy + sdz * sdz > maxDist2 * maxDist2) return;

            const TriF bf = triF[j];
            if (same) {
                for (int x = 0; x < 3; x++) {
                    for (int y = 0; y < 3; y++) {
                        if (af.ix[x] == bf.ix[y]) return;
                    }
                }
            }

            // Fast FP32 coarse distance pre-check to bypass RTX 1:64 FP64 throughput bottleneck
            const float d2f = triTriDist2F(af, bf);
            if ((!same && d2f >= 38.0f) || (same && d2f >= 0.05f)) return;

            if (!aLoaded) {
                a = triangles[i];
                aLoaded = true;
            }
            const T b = triangles[j];

            if (!same && aNeck && (bhi.w != 0.0f) && triSeams != nullptr) {
                if (isNeckSeamExempt(a, b, aSeam, triSeams[j])) return;
            }

            double d = triTriDist2(a, b);
            if (d > 36.0 || (same && d >= 1e-12)) return;

            int pLo = min(aPart, bPart);
            int pHi = max(aPart, bPart);
            int rIdx = pLo * cols + pHi;

            if (d < 1.e-12) {
                if (useShared) atomicAdd(&sR[rIdx].count, 1u);
                else atomicAdd(&results[rIdx].count, 1u);
                if (uint32_t(j) < localHit) localHit = uint32_t(j);
            }
            double distMm = sqrt(fmax(0.0, d));
            U64 distUm = U64(fmin(4294967295.0, distMm * 1000.0));
            if (d >= 1.e-12 && distUm == 0ULL) distUm = 1ULL;
            U64 key = (distUm << 32) | U64(uint32_t(i));
            if (useShared) atomicMin(&sR[rIdx].closestKey, key);
            else atomicMin(&results[rIdx].closestKey, key);
        };

        if (ba.isLarge) {
            for (int j = i + 1; j < n; j++) {
                if (dLo[j].y > ahi.y + 6.01f) break;
                if (dHi[j].y + 6.01f < alo.y) continue;
                testCandidate(j);
            }
        } else {
            for (int cz = ba.qz0; cz <= ba.qz1; cz++) {
                for (int cy = ba.qy0; cy <= ba.qy1; cy++) {
                    int rowBase = (cz * ny + cy) * nx;
                    for (int cx = ba.qx0; cx <= ba.qx1; cx++) {
                        int cIdx = rowBase + cx;
                        int start = cellStart[cIdx];
                        int end = cellStart[cIdx + 1];
                        for (int k = start; k < end; k++) {
                            int j = cellTris[k];
                            if (j <= i) continue;
                            const TriBox& bj = boxes[j];
                            // Evaluate pair (i, j) strictly once at its lexicographically smallest shared cell
                            if (cx != max(ba.qx0, bj.cx0) ||
                                cy != max(ba.qy0, bj.cy0) ||
                                cz != max(ba.qz0, bj.cz0)) continue;
                            testCandidate(j);
                        }
                    }
                }
            }
            for (int li = 0; li < numLarge; li++) {
                int j = largeTris[li];
                if (j <= i) continue;
                if (dLo[j].y > ahi.y + 6.01f) break;
                if (dHi[j].y + 6.01f < alo.y) continue;
                testCandidate(j);
            }
        }

        if (localHit != UINT32_MAX) {
            hits[i] = localHit;
        }
    }

    if (useShared) {
        __syncthreads();
        for (int idx = threadIdx.x; idx < totalPairs; idx += blockDim.x) {
            if (sR[idx].count != 0u) atomicAdd(&results[idx].count, sR[idx].count);
            if (sR[idx].closestKey != ~U64(0)) atomicMin(&results[idx].closestKey, sR[idx].closestKey);
        }
    }
}

__device__ __forceinline__ double pointBoxDist2(double3 q, float3 lo, float3 hi) {
    double dx = (q.x < double(lo.x)) ? (double(lo.x) - q.x) : ((q.x > double(hi.x)) ? (q.x - double(hi.x)) : 0.0);
    double dy = (q.y < double(lo.y)) ? (double(lo.y) - q.y) : ((q.y > double(hi.y)) ? (q.y - double(hi.y)) : 0.0);
    double dz = (q.z < double(lo.z)) ? (double(lo.z) - q.z) : ((q.z > double(hi.z)) ? (q.z - double(hi.z)) : 0.0);
    return dx * dx + dy * dy + dz * dz;
}

__device__ __forceinline__ float nodeCentDist2(float3 qf, const AnatBVHNode& nd) {
    float dx = nd.centroid.x - qf.x;
    float dy = nd.centroid.y - qf.y;
    float dz = nd.centroid.z - qf.z;
    return dx * dx + dy * dy + dz * dz;
}

__device__ void closestTriBVH(
    double3 q,
    int root,
    const T* __restrict__ anatTris,
    const int* __restrict__ anatOriginalIdx,
    const AnatBVHNode* __restrict__ anatNodes,
    double& minD2,
    uint32_t& closestTri
) {
    if (root < 0) return;
    int stack[64];
    int sp = 0;
    stack[sp++] = root;
    while (sp > 0) {
        int ni = stack[--sp];
        const AnatBVHNode& nd = anatNodes[ni];
        if (pointBoxDist2(q, nd.lo, nd.hi) >= minD2) continue;
        if (nd.left < 0) {
            for (int ti = nd.triStart; ti < nd.triStart + nd.triCount; ti++) {
                double td2 = pointTriDist2(q, anatTris[ti]);
                if (td2 < minD2) {
                    minD2 = td2;
                    closestTri = uint32_t(anatOriginalIdx[ti]);
                }
            }
        } else {
            double dL = pointBoxDist2(q, anatNodes[nd.left].lo, anatNodes[nd.left].hi);
            double dR = pointBoxDist2(q, anatNodes[nd.right].lo, anatNodes[nd.right].hi);
            if (dL < dR) {
                if (dR < minD2 && sp < 63) stack[sp++] = nd.right;
                if (dL < minD2 && sp < 63) stack[sp++] = nd.left;
            } else {
                if (dL < minD2 && sp < 63) stack[sp++] = nd.left;
                if (dR < minD2 && sp < 63) stack[sp++] = nd.right;
            }
        }
    }
}

// Fast GPU BVH dipole solid-angle winding number penetration check against Body & Face shells.
// Catches garments/accessories buried inside closed or open anatomy without clobbering surface witnesses.
__global__ void checkInteriorPenetration(
    const QueryVert* __restrict__ qVerts,
    int numVerts,
    const T* __restrict__ anatTris,
    const int* __restrict__ anatOriginalIdx,
    const AnatBVHNode* __restrict__ anatNodes,
    const AnatPartInfo* __restrict__ anatInfos,
    int numAnat,
    const float3* __restrict__ bndPts,
    int totalOpenCount,
    float3 openUnionLo,
    float3 openUnionHi,
    Pair* __restrict__ results,
    int cols,
    uint32_t* __restrict__ interiorHits
) {
    int qi = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (qi >= numVerts) return;
    QueryVert qv = qVerts[qi];
    float3 qf{float(qv.pos.x), float(qv.pos.y), float(qv.pos.z)};

    double openSum = 0.0;
    double maxSingleOpenW = -DBL_MAX;
    double secondMaxOpenW = -DBL_MAX;
    bool maxOpenNearBnd = false;
    double maxOpenThresh = 0.58;
    bool maxOpenInBox = false;
    int openCount = 0;
    double bestOpenDist2 = DBL_MAX;
    double bestPosOpenDist2 = DBL_MAX;
    uint32_t bestOpenTri = UINT32_MAX;
    uint32_t bestPosOpenTri = UINT32_MAX;
    int bestOpenPart = -1;
    int bestPosOpenPart = -1;
    int maxOpenAi = -1;

    auto recordInterior = [&](int anatPart, uint32_t anatTri, double d2) {
        int pLo = min(qv.part, anatPart);
        int pHi = max(qv.part, anatPart);
        int rIdx = pLo * cols + pHi;
        atomicAdd(&results[rIdx].interiorCount, 1u);
        double distMm = sqrt(fmax(0.0, d2));
        U64 distUm = U64(fmin(4294967295.0, distMm * 1000.0));
        U64 key = (distUm << 32) | U64(qv.sampleTri);
        atomicMin(&results[rIdx].interiorKey, key);
        atomicMin(&interiorHits[qv.sampleTri], anatTri);
    };

    constexpr float expPad = 2.0f;
    constexpr float seamPad = 60.0f;
    bool inOpenSeam = (totalOpenCount >= 2 &&
                       openUnionLo.x <= openUnionHi.x &&
                       qv.pos.x >= double(openUnionLo.x - seamPad) && qv.pos.x <= double(openUnionHi.x + seamPad) &&
                       qv.pos.y >= double(openUnionLo.y - seamPad) && qv.pos.y <= double(openUnionHi.y + seamPad) &&
                       qv.pos.z >= double(openUnionLo.z - seamPad) && qv.pos.z <= double(openUnionHi.z + seamPad));

    for (int ai = 0; ai < numAnat; ai++) {
        const AnatPartInfo info = anatInfos[ai];
        bool inBox = (qv.pos.x >= double(info.lo.x) && qv.pos.x <= double(info.hi.x) &&
                      qv.pos.y >= double(info.lo.y) && qv.pos.y <= double(info.hi.y) &&
                      qv.pos.z >= double(info.lo.z) && qv.pos.z <= double(info.hi.z));
        bool inExpBox = (qv.pos.x >= double(info.lo.x - expPad) && qv.pos.x <= double(info.hi.x + expPad) &&
                         qv.pos.y >= double(info.lo.y - expPad) && qv.pos.y <= double(info.hi.y + expPad) &&
                         qv.pos.z >= double(info.lo.z - expPad) && qv.pos.z <= double(info.hi.z + expPad));

        bool evalPart = info.isClosed ? inBox : (inExpBox || inOpenSeam);
        if (!evalPart || info.bvhRoot < 0) continue;

        // First pass: winding-only BVH dipole traversal (skip redundant pointTriDist2 until winding triggers).
        double solidAngle = 0.0;

        constexpr float beta2 = 2.4f * 2.4f;
        int stack[64];
        int sp = 0;
        stack[sp++] = info.bvhRoot;
        while (sp > 0) {
            int ni = stack[--sp];
            const AnatBVHNode& nd = anatNodes[ni];
            float dx = nd.centroid.x - qf.x;
            float dy = nd.centroid.y - qf.y;
            float dz = nd.centroid.z - qf.z;
            float d2 = dx * dx + dy * dy + dz * dz;
            if (nd.left < 0) {
                for (int ti = nd.triStart; ti < nd.triStart + nd.triCount; ti++) {
                    const T& tri = anatTris[ti];
                    double3 A = tri.p[0] - qv.pos;
                    double3 B = tri.p[1] - qv.pos;
                    double3 C = tri.p[2] - qv.pos;
                    double la = sqrt(norm2(A)), lb = sqrt(norm2(B)), lc = sqrt(norm2(C));
                    if (la <= 1e-12 || lb <= 1e-12 || lc <= 1e-12) continue;
                    double det = dp(A, cp(B, C));
                    double denom = la * lb * lc + dp(A, B) * lc + dp(B, C) * la + dp(C, A) * lb;
                    double coplanarTol = fmax(1e-24, 1e-14 * la * lb * lc);
                    if (fabs(det) <= coplanarTol && denom <= 0.0) continue;
                    if (fabs(det) > 1e-24 || fabs(denom) > 1e-24) {
                        solidAngle += 2.0 * atan2(det, denom);
                    }
                }
            } else if (d2 > beta2 * nd.radius * nd.radius && d2 > 1e-12f) {
                float d = sqrtf(d2);
                float invD3 = 1.0f / (d2 * d);
                float dotN = nd.areaNormalSum.x * dx + nd.areaNormalSum.y * dy + nd.areaNormalSum.z * dz;
                solidAngle += double(dotN * invD3);
            } else {
                float dL = nodeCentDist2(qf, anatNodes[nd.left]);
                float dR = nodeCentDist2(qf, anatNodes[nd.right]);
                if (dL < dR) {
                    if (sp < 63) stack[sp++] = nd.right;
                    if (sp < 63) stack[sp++] = nd.left;
                } else {
                    if (sp < 63) stack[sp++] = nd.left;
                    if (sp < 63) stack[sp++] = nd.right;
                }
            }
        }

        double w = (solidAngle * info.orientSign) / (4.0 * 3.14159265358979323846);

        if (info.isClosed) {
            if (inBox && w > 0.58) {
                double minD2 = DBL_MAX;
                uint32_t closestTri = UINT32_MAX;
                closestTriBVH(qv.pos, info.bvhRoot, anatTris, anatOriginalIdx, anatNodes, minD2, closestTri);
                if (closestTri != UINT32_MAX) {
                    recordInterior(info.part, closestTri, minD2);
                }
            }
            continue;
        }

        // Open anatomy shell (e.g. open neck on Body/Face): track per-shell near-boundary status and
        // smoothly lower the threshold from 0.68 on the rim (< 4 mm) down to 0.58 across 4..15 mm so
        // shallow open-wrist/ankle penetrations (w ~ 0.62) are caught without discontinuity or rim false positives!
        bool shellNearBnd = false;
        double shellThresh = 0.58;
        if (info.bndEnd > info.bndStart && w > 0.45 && w <= 0.70) {
            float minBndD2 = FLT_MAX;
            for (int bi = info.bndStart; bi < info.bndEnd; bi++) {
                float3 bp = bndPts[bi];
                float bdx = bp.x - qf.x, bdy = bp.y - qf.y, bdz = bp.z - qf.z;
                float bd2 = bdx * bdx + bdy * bdy + bdz * bdz;
                if (bd2 < minBndD2) minBndD2 = bd2;
            }
            if (minBndD2 <= 225.0f) {
                shellNearBnd = true;
                float minBndD = sqrtf(minBndD2);
                double u = fmax(0.0, fmin(1.0, (double(minBndD) - 4.0) / 11.0));
                double s = u * u * (3.0 - 2.0 * u);
                shellThresh = 0.68 - 0.10 * s;
            }
        }

        bool openCand = (inExpBox && w > fmin(0.58, shellThresh)) ||
                        (totalOpenCount >= 2 && w > fmin(0.05, 0.58 / double(totalOpenCount) - 0.01));
        double minD2 = DBL_MAX;
        uint32_t closestTri = UINT32_MAX;
        if (openCand) {
            closestTriBVH(qv.pos, info.bvhRoot, anatTris, anatOriginalIdx, anatNodes, minD2, closestTri);
        }

        openSum += w;
        if (w > maxSingleOpenW) {
            secondMaxOpenW = maxSingleOpenW;
            maxSingleOpenW = w;
            maxOpenAi = ai;
            maxOpenNearBnd = shellNearBnd;
            maxOpenThresh = shellThresh;
            maxOpenInBox = inExpBox;
        } else if (w > secondMaxOpenW) {
            secondMaxOpenW = w;
        }
        openCount++;
        if (closestTri != UINT32_MAX) {
            if (w > 0.35 && minD2 < bestPosOpenDist2) {
                bestPosOpenDist2 = minD2;
                bestPosOpenTri = closestTri;
                bestPosOpenPart = info.part;
            }
            if (minD2 < bestOpenDist2) {
                bestOpenDist2 = minD2;
                bestOpenTri = closestTri;
                bestOpenPart = info.part;
            }
        }
    }

    // Evaluate unified open-shell winding AFTER summing all open shells:
    //   - Single open shell: smooth per-shell near-boundary threshold (0.68 < 4 mm -> 0.58 at 15 mm, 0.58 elsewhere)
    //   - Multi open shells: concave seams cancel cleanly in openSum; require strong secondary shell contribution
    //     (>= 0.15) before relaxing a near-rim shell's 0.68 guard down to 0.58 so exterior neck collars never false-hit.
    bool openTriggered = false;
    if (openCount == 1) {
        openTriggered = maxOpenInBox && (maxSingleOpenW > maxOpenThresh);
    } else if (openCount >= 2) {
        const double effSumThresh = (maxOpenNearBnd && secondMaxOpenW < 0.15) ? maxOpenThresh : 0.58;
        openTriggered = (openSum > effSumThresh);
    }
    if (openTriggered) {
        int winPart = (bestPosOpenPart >= 0) ? bestPosOpenPart : bestOpenPart;
        uint32_t winTri = (bestPosOpenPart >= 0) ? bestPosOpenTri : bestOpenTri;
        double winD2 = (bestPosOpenPart >= 0) ? bestPosOpenDist2 : bestOpenDist2;
        if ((winTri == UINT32_MAX || winPart < 0) && maxOpenAi >= 0) {
            const AnatPartInfo& winInfo = anatInfos[maxOpenAi];
            winD2 = DBL_MAX;
            winTri = UINT32_MAX;
            closestTriBVH(qv.pos, winInfo.bvhRoot, anatTris, anatOriginalIdx, anatNodes, winD2, winTri);
            winPart = winInfo.part;
        }
        if (winTri != UINT32_MAX && winPart >= 0) {
            recordInterior(winPart, winTri, winD2);
        }
    }
}

__device__ uint32_t resolveSingleWitnessB(
    const T* __restrict__ triangles,
    const float4* __restrict__ dLo,
    const float4* __restrict__ dHi,
    const TriF* __restrict__ dTriF,
    const TriSeam* __restrict__ triSeams,
    const uint8_t* __restrict__ partClass,
    const int* __restrict__ partStart,
    const int* __restrict__ partTris,
    int n,
    int x,
    int y,
    uint32_t winI,
    bool allowFar
) {
    if (winI >= uint32_t(n)) return UINT32_MAX;
    const T a = triangles[winI];
    const float4 alo = dLo[winI];
    const float4 ahi = dHi[winI];
    const TriF af = dTriF[winI];
    const bool aNeck = (ahi.w != 0.0f);
    const TriSeam aSeam = (aNeck && triSeams != nullptr) ? triSeams[winI] : TriSeam{{-1, -1, -1}};
    int targetPart = (a.part == x) ? y : x;
    bool same = (x == y);
    if (partClass != nullptr && isExemptPartClassPair(partClass[a.part], partClass[targetPart], same)) {
        return winI;
    }

    const double aMinX = fmin(a.p[0].x, fmin(a.p[1].x, a.p[2].x));
    const double aMaxX = fmax(a.p[0].x, fmax(a.p[1].x, a.p[2].x));
    const double aMinY = fmin(a.p[0].y, fmin(a.p[1].y, a.p[2].y));
    const double aMaxY = fmax(a.p[0].y, fmax(a.p[1].y, a.p[2].y));
    const double aMinZ = fmin(a.p[0].z, fmin(a.p[1].z, a.p[2].z));
    const double aMaxZ = fmax(a.p[0].z, fmax(a.p[1].z, a.p[2].z));

    const int pBeg = partStart[targetPart];
    const int pEnd = partStart[targetPart + 1];
    double localBestD2 = DBL_MAX;
    uint32_t localBestJ = UINT32_MAX;
    for (int idx = pBeg + int(threadIdx.x); idx < pEnd; idx += int(blockDim.x)) {
        int j = partTris[idx];
        if (same && j <= int(winI)) continue;
        if (!allowFar) {
            const float4 blo = dLo[j];
            const float4 bhi = dHi[j];
            float pad = same ? 0.002f : 6.01f;
            if (ahi.x + pad < blo.x || bhi.x + pad < alo.x ||
                ahi.y + pad < blo.y || bhi.y + pad < alo.y ||
                ahi.z + pad < blo.z || bhi.z + pad < alo.z) continue;
            const TriF bf = dTriF[j];
            if (same) {
                bool share = false;
                for (int vx = 0; vx < 3; vx++) {
                    for (int vy = 0; vy < 3; vy++) {
                        if (af.ix[vx] == bf.ix[vy]) share = true;
                    }
                }
                if (share) continue;
            }
            const float d2f = triTriDist2F(af, bf);
            if ((!same && d2f >= 38.0f) || (same && d2f >= 0.05f)) continue;
        } else if (localBestJ != UINT32_MAX) {
            const float4 blo = dLo[j];
            const float4 bhi = dHi[j];
            const double ex = 1e-6 * fmax(fabs(double(blo.x)), fabs(double(bhi.x))) + 1e-12;
            const double ey = 1e-6 * fmax(fabs(double(blo.y)), fabs(double(bhi.y))) + 1e-12;
            const double ez = 1e-6 * fmax(fabs(double(blo.z)), fabs(double(bhi.z))) + 1e-12;
            const double gx = fmax(0.0, fmax(double(blo.x) - aMaxX, aMinX - double(bhi.x)) - ex);
            const double gy = fmax(0.0, fmax(double(blo.y) - aMaxY, aMinY - double(bhi.y)) - ey);
            const double gz = fmax(0.0, fmax(double(blo.z) - aMaxZ, aMinZ - double(bhi.z)) - ez);
            const double aabbD2 = gx * gx + gy * gy + gz * gz;
            if (aabbD2 > localBestD2) continue;
        }
        const T b = triangles[j];
        if (allowFar && same) {
            bool share = false;
            for (int vx = 0; vx < 3; vx++) {
                for (int vy = 0; vy < 3; vy++) {
                    if (a.ix[vx] == b.ix[vy]) share = true;
                }
            }
            if (share) continue;
        }
        if (!same && aNeck && (dHi[j].w != 0.0f) && triSeams != nullptr) {
            if (isNeckSeamExempt(a, b, aSeam, triSeams[j])) continue;
        }
        double d = triTriDist2(a, b);
        if (!allowFar && (d > 36.0 || (same && d >= 1e-12))) continue;
        if (d < localBestD2 || (d == localBestD2 && uint32_t(j) < localBestJ)) {
            localBestD2 = d;
            localBestJ = uint32_t(j);
        }
    }

    __shared__ double sD2[256];
    __shared__ uint32_t sJ[256];
    sD2[threadIdx.x] = localBestD2;
    sJ[threadIdx.x] = localBestJ;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < unsigned(stride)) {
            double oD2 = sD2[threadIdx.x + stride];
            uint32_t oJ = sJ[threadIdx.x + stride];
            if (oJ != UINT32_MAX && (sJ[threadIdx.x] == UINT32_MAX || oD2 < sD2[threadIdx.x] ||
                                     (oD2 == sD2[threadIdx.x] && oJ < sJ[threadIdx.x]))) {
                sD2[threadIdx.x] = oD2;
                sJ[threadIdx.x] = oJ;
            }
        }
        __syncthreads();
    }
    return (sJ[0] == UINT32_MAX) ? winI : sJ[0];
}

// Deterministic second pass: 1 block per active pair finds exact 32-bit witnessB using per-part buckets + FP32 pre-screen + FP64 triTriDist2.
__global__ void resolveWitnessB(
    const T* __restrict__ triangles,
    const float4* __restrict__ dLo,
    const float4* __restrict__ dHi,
    const TriF* __restrict__ dTriF,
    const TriSeam* __restrict__ triSeams,
    const uint8_t* __restrict__ partClass,
    const int* __restrict__ partStart,
    const int* __restrict__ partTris,
    int n,
    Pair* __restrict__ results,
    const int* __restrict__ activePairIdx,
    int numActive,
    int cols
) {
    int pIdx = int(blockIdx.x);
    if (pIdx >= numActive) return;
    int rIdx = activePairIdx[pIdx];
    const Pair r = results[rIdx];
    int x = rIdx / cols;
    int y = rIdx % cols;

    if (r.closestKey != ~U64(0)) {
        uint32_t winB = resolveSingleWitnessB(triangles, dLo, dHi, dTriF, triSeams, partClass, partStart, partTris, n, x, y, uint32_t(r.closestKey & 0xFFFFFFFFULL), false);
        if (threadIdx.x == 0) results[rIdx].witnessB = winB;
        __syncthreads();
    }
    if (r.interiorKey != ~U64(0)) {
        uint32_t iWinB = resolveSingleWitnessB(triangles, dLo, dHi, dTriF, triSeams, partClass, partStart, partTris, n, x, y, uint32_t(r.interiorKey & 0xFFFFFFFFULL), true);
        if (threadIdx.x == 0) results[rIdx].interiorWitnessB = iWinB;
    }
}

int buildAnatBVHRec(
    vector<T>& anatTris,
    vector<int>& anatOrigIdx,
    vector<AnatBVHNode>& nodes,
    int start,
    int end,
    vector<int>& permBuf,
    vector<T>& tmpTBuf,
    vector<int>& tmpIdxBuf
) {
    int nodeIdx = int(nodes.size());
    nodes.push_back(AnatBVHNode{});

    float3 lo{FLT_MAX, FLT_MAX, FLT_MAX}, hi{-FLT_MAX, -FLT_MAX, -FLT_MAX};
    double3 areaNormalSum{0.0, 0.0, 0.0};
    double3 weightedCent{0.0, 0.0, 0.0};
    double3 unweightedCent{0.0, 0.0, 0.0};
    double weightSum = 0.0;

    for (int i = start; i < end; i++) {
        const T& t = anatTris[i];
        lo.x = (std::min)(lo.x, t.lo.x); lo.y = (std::min)(lo.y, t.lo.y); lo.z = (std::min)(lo.z, t.lo.z);
        hi.x = (std::max)(hi.x, t.hi.x); hi.y = (std::max)(hi.y, t.hi.y); hi.z = (std::max)(hi.z, t.hi.z);

        double3 e1{t.p[1].x - t.p[0].x, t.p[1].y - t.p[0].y, t.p[1].z - t.p[0].z};
        double3 e2{t.p[2].x - t.p[0].x, t.p[2].y - t.p[0].y, t.p[2].z - t.p[0].z};
        double3 an{
            0.5 * (e1.y * e2.z - e1.z * e2.y),
            0.5 * (e1.z * e2.x - e1.x * e2.z),
            0.5 * (e1.x * e2.y - e1.y * e2.x)
        };
        areaNormalSum.x += an.x;
        areaNormalSum.y += an.y;
        areaNormalSum.z += an.z;
        double area = std::sqrt(an.x * an.x + an.y * an.y + an.z * an.z);
        double3 c{
            (t.p[0].x + t.p[1].x + t.p[2].x) / 3.0,
            (t.p[0].y + t.p[1].y + t.p[2].y) / 3.0,
            (t.p[0].z + t.p[1].z + t.p[2].z) / 3.0
        };
        unweightedCent.x += c.x; unweightedCent.y += c.y; unweightedCent.z += c.z;
        if (area > 0.0) {
            weightedCent.x += c.x * area;
            weightedCent.y += c.y * area;
            weightedCent.z += c.z * area;
            weightSum += area;
        }
    }

    int count = end - start;
    double3 cent = (weightSum > 1e-18)
        ? double3{weightedCent.x / weightSum, weightedCent.y / weightSum, weightedCent.z / weightSum}
        : double3{unweightedCent.x / (std::max)(1, count), unweightedCent.y / (std::max)(1, count), unweightedCent.z / (std::max)(1, count)};
    float3 centF{float(cent.x), float(cent.y), float(cent.z)};

    double maxR2 = 0.0;
    for (int i = start; i < end; i++) {
        const T& t = anatTris[i];
        for (int k = 0; k < 3; k++) {
            double dx = t.p[k].x - double(centF.x);
            double dy = t.p[k].y - double(centF.y);
            double dz = t.p[k].z - double(centF.z);
            maxR2 = (std::max)(maxR2, dx * dx + dy * dy + dz * dz);
        }
    }

    nodes[nodeIdx].lo = lo;
    nodes[nodeIdx].hi = hi;
    nodes[nodeIdx].areaNormalSum = {float(areaNormalSum.x), float(areaNormalSum.y), float(areaNormalSum.z)};
    nodes[nodeIdx].centroid = centF;
    nodes[nodeIdx].radius = float(std::sqrt(maxR2)) * 1.001f + 1e-3f;

    if (count <= 8) {
        nodes[nodeIdx].left = -1;
        nodes[nodeIdx].right = -1;
        nodes[nodeIdx].triStart = start;
        nodes[nodeIdx].triCount = count;
        return nodeIdx;
    }

    float ex = hi.x - lo.x, ey = hi.y - lo.y, ez = hi.z - lo.z;
    int axis = (ex >= ey && ex >= ez) ? 0 : ((ey >= ez) ? 1 : 2);
    int mid = start + count / 2;

    std::iota(permBuf.begin(), permBuf.begin() + count, start);
    auto centCoord = [&](int idx) {
        const T& t = anatTris[idx];
        if (axis == 0) return t.p[0].x + t.p[1].x + t.p[2].x;
        if (axis == 1) return t.p[0].y + t.p[1].y + t.p[2].y;
        return t.p[0].z + t.p[1].z + t.p[2].z;
    };
    std::nth_element(permBuf.begin(), permBuf.begin() + (mid - start), permBuf.begin() + count, [&](int a, int b) {
        return centCoord(a) < centCoord(b);
    });
    for (int i = 0; i < count; i++) {
        tmpTBuf[i] = anatTris[permBuf[i]];
        tmpIdxBuf[i] = anatOrigIdx[permBuf[i]];
    }
    for (int i = 0; i < count; i++) {
        anatTris[start + i] = tmpTBuf[i];
        anatOrigIdx[start + i] = tmpIdxBuf[i];
    }

    int leftChild = buildAnatBVHRec(anatTris, anatOrigIdx, nodes, start, mid, permBuf, tmpTBuf, tmpIdxBuf);
    int rightChild = buildAnatBVHRec(anatTris, anatOrigIdx, nodes, mid, end, permBuf, tmpTBuf, tmpIdxBuf);
    nodes[nodeIdx].left = leftChild;
    nodes[nodeIdx].right = rightChild;
    nodes[nodeIdx].triStart = -1;
    nodes[nodeIdx].triCount = 0;
    return nodeIdx;
}

int buildAnatBVH(
    vector<T>& anatTris,
    vector<int>& anatOrigIdx,
    vector<AnatBVHNode>& nodes,
    int start,
    int end
) {
    const int count = (std::max)(0, end - start);
    vector<int> permBuf(count);
    vector<T> tmpTBuf(count);
    vector<int> tmpIdxBuf(count);
    return buildAnatBVHRec(anatTris, anatOrigIdx, nodes, start, end, permBuf, tmpTBuf, tmpIdxBuf);
}

struct PosKeyHash {
    size_t operator()(const std::array<int64_t, 3>& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        for (int i = 0; i < 3; i++) {
            uint64_t v = uint64_t(k[i]);
            v ^= v >> 33;
            v *= 0xff51afd7ed558ccdULL;
            v ^= v >> 33;
            h ^= v;
            h *= 1099511628211ULL;
        }
        return size_t(h);
    }
};

void writeEmptyReport(const string& path) {
    // Open main report FIRST so invalid/unwritable `path` never leaves an orphan `path + ".hits"` file behind.
    std::ofstream out(path);
    out.imbue(std::locale::classic());
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open clearance report: " + path);
    }
    const string hitsPath = path + ".hits";
    {
        std::ofstream diag(hitsPath);
        diag.imbue(std::locale::classic());
        if (!diag.is_open() || !diag.good()) {
            diag.close();
            out.close();
            (void)std::remove(hitsPath.c_str());
            (void)std::remove(path.c_str());
            throw std::runtime_error("Failed to open clearance hits file: " + hitsPath);
        }
        diag.flush();
        if (!diag.good()) {
            diag.close();
            out.close();
            (void)std::remove(hitsPath.c_str());
            (void)std::remove(path.c_str());
            throw std::runtime_error("Failed to write clearance hits file: " + hitsPath);
        }
    }
    out << "object_a,object_b,intersecting_pairs,minimum_mm_within_6mm,witness_a,witness_b\n";
    out.flush();
    if (!out.good()) {
        out.close();
        (void)std::remove(hitsPath.c_str());
        (void)std::remove(path.c_str());
        throw std::runtime_error("Failed to write clearance report: " + path);
    }
}

inline string asciiLower(const string& s) {
    string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        out.push_back((c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : char(c));
    }
    return out;
}

inline string compactLowerAlnum(const string& s) {
    string out;
    out.reserve(s.size());
    for (unsigned char c : s) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) out.push_back(char(c));
        else if (c >= 'A' && c <= 'Z') out.push_back(char(c - 'A' + 'a'));
    }
    return out;
}

inline bool startsWithLit(const string& s, const char* prefix) {
    size_t i = 0;
    while (prefix[i] != '\0') {
        if (i >= s.size() || s[i] != prefix[i]) return false;
        ++i;
    }
    return true;
}

struct NameTokens {
    string low;
    string compact;
    vector<string> sep;
    vector<string> camel;
};

inline NameTokens tokenizeMeshName(const string& name) {
    NameTokens nt;
    nt.low = asciiLower(name);
    nt.compact = compactLowerAlnum(name);

    string curSep;
    for (unsigned char c : nt.low) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')) {
            curSep.push_back(char(c));
        } else if (!curSep.empty()) {
            nt.sep.push_back(std::move(curSep));
            curSep.clear();
        }
    }
    if (!curSep.empty()) nt.sep.push_back(std::move(curSep));

    auto isUpper = [](unsigned char c) { return c >= 'A' && c <= 'Z'; };
    auto isLower = [](unsigned char c) { return c >= 'a' && c <= 'z'; };
    auto isDigit = [](unsigned char c) { return c >= '0' && c <= '9'; };
    auto isAlnum = [&](unsigned char c) { return isUpper(c) || isLower(c) || isDigit(c); };
    auto toLow = [&](unsigned char c) { return isUpper(c) ? char(c - 'A' + 'a') : char(c); };

    string curCam;
    for (size_t i = 0; i < name.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(name[i]);
        if (!isAlnum(c)) {
            if (!curCam.empty()) {
                nt.camel.push_back(std::move(curCam));
                curCam.clear();
            }
            continue;
        }
        if (!curCam.empty()) {
            unsigned char prev = static_cast<unsigned char>(name[i - 1]);
            bool split = false;
            if (isUpper(c) && (isLower(prev) || isDigit(prev))) {
                split = true;
            } else if (isUpper(c) && isUpper(prev) && i + 1 < name.size() &&
                       isLower(static_cast<unsigned char>(name[i + 1]))) {
                split = true;
            } else if (isDigit(c) != isDigit(prev)) {
                split = true;
            }
            if (split) {
                nt.camel.push_back(std::move(curCam));
                curCam.clear();
            }
        }
        curCam.push_back(toLow(c));
    }
    if (!curCam.empty()) nt.camel.push_back(std::move(curCam));
    return nt;
}

inline bool isAnatomyName(const string& name) {
    string low = asciiLower(name);
    return low == "body" || low == "face";
}

inline bool isHardwareOrTrimName(const string& name);
inline bool isLashBrowName(const string& nm);
inline bool isHairTieOrCuffName(const string& name);

inline bool isTieBackHairPhrase(const NameTokens& nt) {
    static constexpr const char* kDisqualifiers[] = {
        "cuff", "cuffs", "band", "bands", "ribbon", "ribbons", "ring", "rings",
        "hairring", "hairrings",
        "scrunchie", "scrunchies", "tiecuff", "pin", "pins", "clip", "clips",
        "brooch", "charm", "bell", "bells", "buckle", "ornament", "ornaments",
        "accessory", "accessories", "comb", "combs", "bow", "bows", "barrette"
    };
    static constexpr const char* kDisqPrefixes[] = {
        "scrunchie", "tiecuff", "hairpin", "hairclip", "hairband", "haircuff",
        "hairribbon", "hairbow", "hairtie", "hairornament"
    };
    auto isDisq = [&](const string& tok) -> bool {
        for (const char* d : kDisqualifiers) {
            if (tok == d) return true;
        }
        for (const char* pre : kDisqPrefixes) {
            if (startsWithLit(tok, pre)) return true;
        }
        return false;
    };
    for (const string& tok : nt.sep) if (isDisq(tok)) return false;
    for (const string& tok : nt.camel) if (isDisq(tok)) return false;
    for (size_t i = 0; i + 1 < nt.camel.size(); ++i) {
        if (isDisq(nt.camel[i] + nt.camel[i + 1])) return false;
    }

    int phraseStart = -1;
    int phraseEnd = -1;
    for (size_t i = 0; i < nt.camel.size(); ++i) {
        const string& t = nt.camel[i];
        if (t == "tieback" || t == "backtie" || t == "sidetie") {
            phraseStart = int(i);
            phraseEnd = int(i);
            break;
        }
        if (i + 1 < nt.camel.size()) {
            const string& nxt = nt.camel[i + 1];
            if ((t == "tie" && nxt == "back") ||
                ((t == "back" || t == "side") && nxt == "tie")) {
                phraseStart = int(i);
                phraseEnd = int(i + 1);
                break;
            }
        }
    }
    if (phraseEnd < 0) return false;

    int hairEnd = -1;
    for (size_t i = size_t(phraseEnd + 1); i < nt.camel.size(); ++i) {
        const string& t = nt.camel[i];
        if (t == "hair" || t == "ponytail" || t == "ponytails" ||
            t == "twintail" || t == "twintails" ||
            t == "pigtail" || t == "pigtails" || t == "braid" || t == "braids") {
            hairEnd = int(i);
            break;
        }
        if (i + 1 < nt.camel.size()) {
            string pair = t + nt.camel[i + 1];
            if (pair == "ponytail" || pair == "ponytails" ||
                pair == "twintail" || pair == "twintails" ||
                pair == "pigtail" || pair == "pigtails") {
                hairEnd = int(i + 1);
                break;
            }
        }
    }
    if (hairEnd < 0) return false;

    // Disqualify any extra "tie"/"ties" token outside the leading phrase (e.g. "Tie_Back_Hair_Tie" -> hair accessory).
    for (size_t i = 0; i < nt.camel.size(); ++i) {
        if (int(i) >= phraseStart && int(i) <= phraseEnd) continue;
        if (nt.camel[i] == "tie" || nt.camel[i] == "ties") return false;
    }
    return true;
}

inline bool isEyeLashMouthName(const string& name) {
    if (isLashBrowName(name)) return true;
    string low = asciiLower(name);
    static constexpr const char* kExact[] = {
        "mouthinner", "mouth_inner",
        "eye_l", "eye_r",
        "cornea_l", "cornea_r",
        "eye_shadow", "eyeshadow",
        "brows_lashes", "browslashes",
        "brows", "lashes"
    };
    for (const char* pat : kExact) {
        if (low == pat) return true;
    }
    static constexpr const char* kPrefixes[] = {
        "mouthinner_", "mouth_inner_",
        "eye_l_", "eye_r_",
        "cornea_l_", "cornea_r_",
        "eye_shadow_", "eyeshadow_",
        "brows_lashes_", "brows_", "lashes_"
    };
    for (const char* pre : kPrefixes) {
        if (startsWithLit(low, pre)) return true;
    }
    return false;
}

inline bool hasAnimalEarToken(const NameTokens& nt) {
    static constexpr const char* kAnimalEarPrefixes[] = {
        "animalear", "kemonoear", "kemonomimiear", "bunnyear", "rabbitear",
        "catear", "nekoear", "foxear", "kitsuneear", "wolfear", "lopear",
        "dogear", "inuear", "bearear", "mouseear", "sheepear", "goatear", "deerear",
        "elfear", "demonear"
    };
    for (const char* pre : kAnimalEarPrefixes) {
        if (startsWithLit(nt.compact, pre)) return true;
        for (const string& tok : nt.sep) {
            if (startsWithLit(tok, pre)) return true;
        }
        for (const string& tok : nt.camel) {
            if (startsWithLit(tok, pre)) return true;
        }
    }
    for (size_t i = 0; i + 1 < nt.camel.size(); ++i) {
        string pair = nt.camel[i] + nt.camel[i + 1];
        for (const char* pre : kAnimalEarPrefixes) {
            if (startsWithLit(pair, pre)) return true;
        }
    }
    return false;
}

inline bool hasHairWordToken(const NameTokens& nt) {
    if (nt.low == "hair" || startsWithLit(nt.low, "hair_") || startsWithLit(nt.low, "hair-")) {
        return true;
    }
    for (const string& tok : nt.camel) {
        if (tok == "hair") return true;
    }
    for (const string& tok : nt.sep) {
        if (tok == "hair") return true;
    }
    return false;
}

inline bool isAnimalEarHairTuft(const NameTokens& nt) {
    if (!hasAnimalEarToken(nt)) return false;
    if (hasHairWordToken(nt)) return true;
    for (const string& tok : nt.camel) {
        if (tok == "peak" || tok == "peaks" || tok == "tuft" || tok == "tufts") {
            return true;
        }
    }
    for (const string& tok : nt.sep) {
        if (tok == "peak" || tok == "peaks" || tok == "tuft" || tok == "tufts") {
            return true;
        }
    }
    // Also match unseparated lowercase compounds such as "catearpeaks", "bunnyearstufts", "catearhair".
    static constexpr const char* kAnimalEarPrefixes[] = {
        "animalear", "kemonoear", "kemonomimiear", "bunnyear", "rabbitear",
        "catear", "nekoear", "foxear", "kitsuneear", "wolfear", "lopear",
        "dogear", "inuear", "bearear", "mouseear", "sheepear", "goatear", "deerear",
        "elfear", "demonear"
    };
    auto matchCompactSuffix = [&](const string& s) -> bool {
        for (const char* pre : kAnimalEarPrefixes) {
            if (!startsWithLit(s, pre)) continue;
            size_t pos = 0;
            while (pre[pos] != '\0') ++pos;
            if (pos < s.size() && s[pos] == 's') ++pos; // optional plural "ears"
            if (pos >= s.size()) continue;
            string rem = s.substr(pos);
            static constexpr const char* kTufts[] = {"peaks", "peak", "tufts", "tuft", "hair"};
            for (const char* suf : kTufts) {
                if (!startsWithLit(rem, suf)) continue;
                size_t slen = 0;
                while (suf[slen] != '\0') ++slen;
                if (rem.size() == slen) return true;
                unsigned char nxt = static_cast<unsigned char>(rem[slen]);
                if (nxt >= '0' && nxt <= '9') return true;
            }
        }
        return false;
    };
    if (matchCompactSuffix(nt.compact)) return true;
    for (const string& tok : nt.sep) {
        if (matchCompactSuffix(tok)) return true;
    }
    return false;
}

inline bool isHairMeshName(const string& name) {
    // Hardware/trim hair accessories (Hair_Accessory, Hair_Brooch, Hair_Charm, Hair_Bell, Hair_Buckle, etc.)
    // and hair ties/cuffs (partClass = 3) must NEVER be misclassified as hair (partClass = 2).
    if (isHairTieOrCuffName(name)) return false;
    if (isHardwareOrTrimName(name)) return false;
    const NameTokens nt = tokenizeMeshName(name);
    if (isTieBackHairPhrase(nt)) return true;
    static constexpr const char* kExclCompactPrefixes[] = {
        "hairpin", "hairclip", "hairband", "hairribbon", "hairbow",
        "hairtie", "hairornament", "haircuff", "haircomb"
    };
    for (const char* ex : kExclCompactPrefixes) {
        if (startsWithLit(nt.compact, ex)) return false;
    }
    static constexpr const char* kExclTokens[] = {
        "hairpin", "hairclip", "hairband", "haircomb",
        "pin", "pins", "clip", "clips", "band", "bands",
        "ribbon", "ribbons", "bow", "bows", "tie", "ties", "tiecuff",
        "ornament", "ornaments", "cuff", "cuffs", "comb", "combs"
    };
    for (const string& tok : nt.camel) {
        for (const char* ex : kExclTokens) {
            if (tok == ex) return false;
        }
    }

    if (hasHairWordToken(nt)) {
        return true;
    }
    // Hair tufts shaped like animal ears (CatEarPeaks, CatEar_Tufts, BunnyEar_Tufts, FoxEarPeaks, etc.)
    // align 1:1 with mesh_roles.py & verify_avatar.mjs as hair (partClass = 2).
    if (isAnimalEarHairTuft(nt)) {
        return true;
    }
    static constexpr const char* kHairPrefixes[] = {
        "bangs", "fringe", "ahoge", "ponytail", "twintail", "pigtail", "braid", "sideburn"
    };
    for (const char* hp : kHairPrefixes) {
        if (startsWithLit(nt.compact, hp)) return true;
        for (const string& tok : nt.sep) {
            if (startsWithLit(tok, hp)) return true;
        }
        for (const string& tok : nt.camel) {
            if (startsWithLit(tok, hp)) return true;
        }
    }
    for (size_t i = 0; i + 1 < nt.camel.size(); ++i) {
        string pair = nt.camel[i] + nt.camel[i + 1];
        for (const char* hp : kHairPrefixes) {
            if (startsWithLit(pair, hp)) return true;
        }
    }
    return false;
}

inline bool isHeadAppendageName(const string& name) {
    if (isHardwareOrTrimName(name)) return false;
    if (isHairTieOrCuffName(name)) return false;
    const NameTokens nt = tokenizeMeshName(name);
    // Hair-tuft meshes (Hair_CatEar, CatEarPeaks, CatEar_Tufts, BunnyEar_Tufts, FoxEarPeaks, etc.)
    // belong to hair (partClass = 2), NOT anatomical head appendages (partClass = 3).
    if (hasHairWordToken(nt) || isAnimalEarHairTuft(nt)) return false;
    if (hasAnimalEarToken(nt)) return true;
    static constexpr const char* kHornPrefixes[] = {"horn", "antler"};
    for (const char* pre : kHornPrefixes) {
        if (startsWithLit(nt.compact, pre)) return true;
        for (const string& tok : nt.sep) {
            if (startsWithLit(tok, pre)) return true;
        }
        for (const string& tok : nt.camel) {
            if (startsWithLit(tok, pre)) return true;
        }
    }
    for (size_t i = 0; i + 1 < nt.camel.size(); ++i) {
        string pair = nt.camel[i] + nt.camel[i + 1];
        for (const char* pre : kHornPrefixes) {
            if (startsWithLit(pair, pre)) return true;
        }
    }
    return false;
}

inline bool isBaseLayerName(const string& name) {
    const NameTokens nt = tokenizeMeshName(name);
    static constexpr const char* kPrefixList[] = {
        "underwear", "briefs", "panties", "lingerie",
        "stocking", "hosiery", "tights", "legging", "glove"
    };
    auto matchToken = [&](const string& tok) -> bool {
        for (const char* pre : kPrefixList) {
            if (startsWithLit(tok, pre)) return true;
        }
        if (tok == "sock" || startsWithLit(tok, "socks")) return true;
        if (tok == "bra" || tok == "bras" || startsWithLit(tok, "bralette") || startsWithLit(tok, "bratop")) {
            return true;
        }
        return false;
    };
    for (const string& tok : nt.sep) {
        if (matchToken(tok)) return true;
    }
    for (const string& tok : nt.camel) {
        if (matchToken(tok)) return true;
    }
    return false;
}

inline bool isHardwareOrTrimName(const string& name) {
    const NameTokens nt = tokenizeMeshName(name);
    if (isTieBackHairPhrase(nt)) return false;
    // Match "collar"/"collars" as exact tokens only, and exempt haircut-length/anatomy compounds
    // ("Collar_Length_Hair", "Hair_CollarBone") while still matching garment collars ("Shirt_Collar", "Collar").
    for (size_t ci = 0; ci < nt.camel.size(); ++ci) {
        if (nt.camel[ci] == "collars") return true;
        if (nt.camel[ci] == "collar") {
            bool hairLengthOrBone = (ci + 1 < nt.camel.size() &&
                (nt.camel[ci + 1] == "length" || nt.camel[ci + 1] == "bone" || nt.camel[ci + 1] == "bones"));
            if (!hairLengthOrBone) return true;
        }
    }
    static constexpr const char* kPrefixList[] = {
        "accessories", "accessory", "belt", "waistband",
        "ribbon", "button", "buckle", "strap", "trim",
        "lace", "hardware", "jewelry", "jewellery", "earring",
        "cuff", "charm", "badge", "brooch", "ornament",
        "hairpin", "hairclip", "hairribbon", "hairbow",
        "hairtie", "hairornament", "haircuff", "haircomb", "hairscrunchie",
        "scrunchie", "barrette", "shoelace",
        "bowtie", "bowknot", "necktie"
    };
    static constexpr const char* kExactTokens[] = {
        "bow", "bows", "bell", "bells", "pin", "pins",
        "clip", "clips", "tie", "ties", "tiecuff", "comb", "combs"
    };
    auto matchToken = [&](const string& tok) -> bool {
        for (const char* pre : kPrefixList) {
            if (startsWithLit(tok, pre)) return true;
        }
        for (const char* ex : kExactTokens) {
            if (tok == ex) return true;
        }
        return false;
    };
    for (const string& tok : nt.sep) {
        if (matchToken(tok)) return true;
    }
    for (const string& tok : nt.camel) {
        if (matchToken(tok)) return true;
    }
    for (size_t i = 0; i + 1 < nt.camel.size(); ++i) {
        string pair = nt.camel[i] + nt.camel[i + 1];
        if (matchToken(pair)) return true;
    }
    return false;
}

inline bool isLashBrowName(const string& nm) {
    const NameTokens nt = tokenizeMeshName(nm);
    static constexpr const char* kExact[] = {
        "brows", "brow", "eyebrows", "eyebrow", "lashes", "lash", "eyelashes", "eyelash",
        "browslashes", "lashbrow", "lashesbrows"
    };
    auto matchToken = [&](const string& tok) -> bool {
        for (const char* ex : kExact) {
            if (tok == ex) return true;
        }
        return false;
    };
    for (const string& tok : nt.sep) if (matchToken(tok)) return true;
    for (const string& tok : nt.camel) if (matchToken(tok)) return true;
    for (size_t i = 0; i + 1 < nt.camel.size(); ++i) {
        if (matchToken(nt.camel[i] + nt.camel[i + 1])) return true;
    }
    return false;
}

inline bool isHairTieOrCuffName(const string& name) {
    const NameTokens nt = tokenizeMeshName(name);
    if (isTieBackHairPhrase(nt)) return false;
    static constexpr const char* kPrefixList[] = {
        "tiecuff", "hairtie", "haircuff", "hairband", "hairribbon",
        "scrunchie", "hairscrunchie"
    };
    static constexpr const char* kExactList[] = {
        "hairring", "hairrings"
    };
    auto matchTok = [&](const string& tok) -> bool {
        for (const char* pre : kPrefixList) {
            if (startsWithLit(tok, pre)) return true;
        }
        for (const char* ex : kExactList) {
            if (tok == ex) return true;
        }
        return false;
    };
    for (const string& tok : nt.sep) if (matchTok(tok)) return true;
    for (const string& tok : nt.camel) if (matchTok(tok)) return true;
    for (size_t i = 0; i + 1 < nt.camel.size(); ++i) {
        if (matchTok(nt.camel[i] + nt.camel[i + 1])) return true;
    }

    static constexpr const char* kHairRoots[] = {
        "hair", "ponytail", "ponytails", "twintail", "twintails",
        "pigtail", "pigtails", "braid", "braids"
    };
    static constexpr const char* kTieAccs[] = {
        "tie", "ties", "cuff", "cuffs", "band", "bands",
        "ribbon", "ribbons", "ring", "rings", "scrunchie", "scrunchies"
    };
    bool hasHairRoot = false;
    bool hasTieAcc = false;
    auto checkParts = [&](const string& tok) {
        for (const char* hr : kHairRoots) {
            if (tok == hr) { hasHairRoot = true; break; }
        }
        for (const char* ta : kTieAccs) {
            if (tok == ta) { hasTieAcc = true; break; }
        }
    };
    for (const string& tok : nt.sep) checkParts(tok);
    for (const string& tok : nt.camel) checkParts(tok);
    for (size_t i = 0; i + 1 < nt.camel.size(); ++i) {
        checkParts(nt.camel[i] + nt.camel[i + 1]);
    }
    return hasHairRoot && hasTieAcc;
}

inline double minGapLimitMm(const string& nameA, const string& nameB) {
    if (isEyeLashMouthName(nameA) || isEyeLashMouthName(nameB)) return 0.0;
    if (isAnatomyName(nameA) && isAnatomyName(nameB)) return 0.0;

    bool hairA = isHairMeshName(nameA);
    bool hairB = isHairMeshName(nameB);
    bool appA = isHeadAppendageName(nameA) || isHairTieOrCuffName(nameA);
    bool appB = isHeadAppendageName(nameB) || isHairTieOrCuffName(nameB);
    if ((hairA && hairB) || (hairA && appB) || (appA && hairB)) return 0.0;

    if (isHardwareOrTrimName(nameA) || isHardwareOrTrimName(nameB) ||
        isHairTieOrCuffName(nameA) || isHairTieOrCuffName(nameB)) return 0.8;
    if (isBaseLayerName(nameA) || isBaseLayerName(nameB)) return 1.0;
    if (hairA || hairB) return 1.5;
    return 2.0;
}

} // namespace detail_clearance_cuda

using namespace detail_clearance_cuda;

int inspect(const Parts& parts, const string& path) {
    registerClearanceCudaExitHandler();
    (void)cudaGetLastError();
    int devCount = 0;
    const cudaError_t devErr = cudaGetDeviceCount(&devCount);
    if (devErr != cudaSuccess || devCount <= 0) {
        (void)cudaGetLastError();
        throw std::runtime_error(
            devErr != cudaSuccess
                ? (std::string("CUDA clearance: no usable CUDA device (") + cudaGetErrorString(devErr) + ")")
                : std::string("CUDA clearance: no CUDA device available (deviceCount == 0)")
        );
    }

    if (parts.empty()) {
        writeEmptyReport(path);
        std::cout << "CUDA: 0 triangles, 0 intersecting pairs, 0 garment/hair gaps under layer minimum\n";
        return 0;
    }

    if (parts.size() >= 46340) {
        throw std::runtime_error("CUDA clearance: too many mesh parts (cols*cols would overflow int32)");
    }
    int cols = int(parts.size());

    auto quantizePosMm = [](V p) -> double3 {
        return {
            double(float(p.x / 1000.0)) * 1000.0,
            double(float(p.y / 1000.0)) * 1000.0,
            double(float(p.z / 1000.0)) * 1000.0
        };
    };

    vector<T> triangles;
    int badNonFinite = 0;

    for (int j = 0; j < cols; j++) {
        const Mesh& m = parts[j];
        // Per-part 3D position weld ID (0.1 um tolerance = round(p * 1e4)) mapped to canonical vertex index.
        // Prevents UV-seam-split meshes (Eye_L/Eye_R rear cap seam, Stage 4 UV seams) from producing
        // false 0.0 mm self-intersections or false open-boundary edges.
        vector<int> weldId(size_t((std::max)(0, m.num())), -1);
        std::unordered_map<std::array<int64_t, 3>, int, PosKeyHash> weldMap;
        weldMap.reserve(size_t((std::max)(0, m.num())));
        for (int vi = 0; vi < m.num(); vi++) {
            V p = m.p[vi];
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
            double3 qp = quantizePosMm(p);
            if (!std::isfinite(qp.x) || !std::isfinite(qp.y) || !std::isfinite(qp.z) ||
                !std::isfinite(float(qp.x)) || !std::isfinite(float(qp.y)) || !std::isfinite(float(qp.z))) {
                continue;
            }
            if (std::abs(qp.x) <= 1e11 && std::abs(qp.y) <= 1e11 && std::abs(qp.z) <= 1e11) {
                std::array<int64_t, 3> key{
                    int64_t(std::llround(qp.x * 1e4)),
                    int64_t(std::llround(qp.y * 1e4)),
                    int64_t(std::llround(qp.z * 1e4))
                };
                auto [it, inserted] = weldMap.emplace(key, vi);
                (void)inserted;
                weldId[vi] = it->second;
            } else {
                weldId[vi] = vi;
            }
        }

        for (auto tri : m.triangles()) {
            T t{};
            t.part = j;
            bool ok = true;
            for (int k = 0; k < 3; k++) {
                if (tri[k] < 0 || tri[k] >= m.num()) { ok = false; break; }
                V p = m.p[tri[k]];
                if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) { ok = false; break; }
                t.p[k] = quantizePosMm(p);
                if (!std::isfinite(t.p[k].x) || !std::isfinite(t.p[k].y) || !std::isfinite(t.p[k].z) ||
                    !std::isfinite(float(t.p[k].x)) || !std::isfinite(float(t.p[k].y)) || !std::isfinite(float(t.p[k].z))) {
                    ok = false;
                    break;
                }
                int wIdx = weldId[tri[k]];
                t.ix[k] = (wIdx >= 0) ? wIdx : tri[k];
            }
            if (!ok) {
                ++badNonFinite;
                continue;
            }
            double3 a = t.p[0], b = t.p[1], c = t.p[2];
            t.lo = {float((std::min)({a.x, b.x, c.x})), float((std::min)({a.y, b.y, c.y})), float((std::min)({a.z, b.z, c.z}))};
            t.hi = {float((std::max)({a.x, b.x, c.x})), float((std::max)({a.y, b.y, c.y})), float((std::max)({a.z, b.z, c.z}))};
            if (!std::isfinite(t.lo.x) || !std::isfinite(t.lo.y) || !std::isfinite(t.lo.z) ||
                !std::isfinite(t.hi.x) || !std::isfinite(t.hi.y) || !std::isfinite(t.hi.z)) {
                ++badNonFinite;
                continue;
            }
            triangles.push_back(t);
        }
    }

    if (badNonFinite > 0) {
        std::cerr << "CUDA clearance warning: rejected " << badNonFinite << " triangle(s) with non-finite/invalid vertices\n";
    }

    if (triangles.empty()) {
        writeEmptyReport(path);
        std::cout << "CUDA: 0 triangles, " << badNonFinite << " bad triangles, 0 intersecting pairs, 0 garment/hair gaps under layer minimum\n";
        return badNonFinite;
    }

    if (triangles.size() > size_t(INT_MAX - 128)) {
        throw std::runtime_error("CUDA clearance: triangle count exceeds int32 limit");
    }
    std::sort(triangles.begin(), triangles.end(), [](const T& a, const T& b) { return a.lo.y < b.lo.y; });
    const int n = int(triangles.size());

    // Build uniform 3D spatial grid on host for fast O(N) GPU pruning (robust against extreme outliers)
    vector<double> extList(n), cxList(n), cyList(n), czList(n);
    for (int i = 0; i < n; i++) {
        const T& t = triangles[i];
        extList[i] = (double(t.hi.x) - double(t.lo.x))
                   + (double(t.hi.y) - double(t.lo.y))
                   + (double(t.hi.z) - double(t.lo.z));
        cxList[i] = 0.5 * (double(t.lo.x) + double(t.hi.x));
        cyList[i] = 0.5 * (double(t.lo.y) + double(t.hi.y));
        czList[i] = 0.5 * (double(t.lo.z) + double(t.hi.z));
    }
    auto pctInPlace = [&](vector<double>& vals, double q) {
        size_t idx = (std::min)(vals.size() - 1, size_t(q * double(vals.size() - 1)));
        std::nth_element(vals.begin(), vals.begin() + std::ptrdiff_t(idx), vals.end());
        return vals[idx];
    };
    vector<double> extScratch = extList;
    double medExt = pctInPlace(extScratch, 0.5);
    double q1x = pctInPlace(cxList, 0.25), medX = pctInPlace(cxList, 0.5), q3x = pctInPlace(cxList, 0.75);
    double q1y = pctInPlace(cyList, 0.25), medY = pctInPlace(cyList, 0.5), q3y = pctInPlace(cyList, 0.75);
    double q1z = pctInPlace(czList, 0.25), medZ = pctInPlace(czList, 0.5), q3z = pctInPlace(czList, 0.75);
    double iqrX = (std::max)(50.0, q3x - q1x);
    double iqrY = (std::max)(50.0, q3y - q1y);
    double iqrZ = (std::max)(50.0, q3z - q1z);
    double maxCoreExt = (std::max)(5000.0, medExt * 100.0);

    vector<uint8_t> inCore(n, 0);
    float3 gLo{FLT_MAX, FLT_MAX, FLT_MAX}, gHi{-FLT_MAX, -FLT_MAX, -FLT_MAX};
    double extSum = 0.0;
    int coreCount = 0;
    for (int i = 0; i < n; i++) {
        const T& t = triangles[i];
        bool okCore = (n < 8) || (extList[i] <= maxCoreExt &&
                                  double(t.lo.x) >= medX - 32.0 * iqrX && double(t.hi.x) <= medX + 32.0 * iqrX &&
                                  double(t.lo.y) >= medY - 32.0 * iqrY && double(t.hi.y) <= medY + 32.0 * iqrY &&
                                  double(t.lo.z) >= medZ - 32.0 * iqrZ && double(t.hi.z) <= medZ + 32.0 * iqrZ);
        if (okCore) {
            inCore[i] = 1;
            gLo.x = (std::min)(gLo.x, t.lo.x); gLo.y = (std::min)(gLo.y, t.lo.y); gLo.z = (std::min)(gLo.z, t.lo.z);
            gHi.x = (std::max)(gHi.x, t.hi.x); gHi.y = (std::max)(gHi.y, t.hi.y); gHi.z = (std::max)(gHi.z, t.hi.z);
            extSum += extList[i];
            coreCount++;
        }
    }
    if (coreCount == 0) {
        gLo = triangles[0].lo; gHi = triangles[0].hi;
        extSum = 0.0;
        for (int i = 0; i < n; i++) {
            inCore[i] = 1;
            gLo.x = (std::min)(gLo.x, triangles[i].lo.x); gLo.y = (std::min)(gLo.y, triangles[i].lo.y); gLo.z = (std::min)(gLo.z, triangles[i].lo.z);
            gHi.x = (std::max)(gHi.x, triangles[i].hi.x); gHi.y = (std::max)(gHi.y, triangles[i].hi.y); gHi.z = (std::max)(gHi.z, triangles[i].hi.z);
            extSum += extList[i];
        }
        coreCount = n;
    }

    double meanExt = extSum / (3.0 * double((std::max)(1, coreCount)));
    float targetCell = (std::max)(16.0f, float((std::min)(1e6, meanExt * 2.0 + 6.01)));
    double spanX = (std::max)(0.0, double(gHi.x) - double(gLo.x));
    double spanY = (std::max)(0.0, double(gHi.y) - double(gLo.y));
    double spanZ = (std::max)(0.0, double(gHi.z) - double(gLo.z));
    double dCell = (std::max)(1.0, double(targetCell));
    int nx = int(std::clamp(std::ceil(spanX / dCell) + 1.0, 1.0, 64.0));
    int ny = int(std::clamp(std::ceil(spanY / dCell) + 1.0, 1.0, 128.0));
    int nz = int(std::clamp(std::ceil(spanZ / dCell) + 1.0, 1.0, 64.0));
    float cellX = float((std::max)(dCell, (spanX + 1e-2) / double(nx)));
    float cellY = float((std::max)(dCell, (spanY + 1e-2) / double(ny)));
    float cellZ = float((std::max)(dCell, (spanZ + 1e-2) / double(nz)));
    size_t numCells = size_t(nx) * size_t(ny) * size_t(nz);

    vector<TriBox> boxes(n);
    vector<int> cellCounts(numCells, 0);
    vector<int> largeTris;
    auto cellCoord = [](double v, float origin, float csize, int dim) {
        double c = std::floor((v - double(origin)) / (std::max)(1e-6, double(csize)));
        return int(std::clamp(c, 0.0, double(dim - 1)));
    };

    for (int i = 0; i < n; i++) {
        const T& t = triangles[i];
        TriBox& tb = boxes[i];
        tb.cx0 = cellCoord(double(t.lo.x), gLo.x, cellX, nx);
        tb.cx1 = cellCoord(double(t.hi.x), gLo.x, cellX, nx);
        tb.cy0 = cellCoord(double(t.lo.y), gLo.y, cellY, ny);
        tb.cy1 = cellCoord(double(t.hi.y), gLo.y, cellY, ny);
        tb.cz0 = cellCoord(double(t.lo.z), gLo.z, cellZ, nz);
        tb.cz1 = cellCoord(double(t.hi.z), gLo.z, cellZ, nz);
        tb.qx0 = cellCoord(double(t.lo.x) - 6.01, gLo.x, cellX, nx);
        tb.qx1 = cellCoord(double(t.hi.x) + 6.01, gLo.x, cellX, nx);
        tb.qy0 = cellCoord(double(t.lo.y) - 6.01, gLo.y, cellY, ny);
        tb.qy1 = cellCoord(double(t.hi.y) + 6.01, gLo.y, cellY, ny);
        tb.qz0 = cellCoord(double(t.lo.z) - 6.01, gLo.z, cellZ, nz);
        tb.qz1 = cellCoord(double(t.hi.z) + 6.01, gLo.z, cellZ, nz);

        size_t span = size_t(tb.cx1 - tb.cx0 + 1) * size_t(tb.cy1 - tb.cy0 + 1) * size_t(tb.cz1 - tb.cz0 + 1);
        size_t qSpan = size_t(tb.qx1 - tb.qx0 + 1) * size_t(tb.qy1 - tb.qy0 + 1) * size_t(tb.qz1 - tb.qz0 + 1);
        if (!inCore[i] || span > 64 || qSpan > 216) {
            tb.isLarge = 1;
            largeTris.push_back(i);
        } else {
            tb.isLarge = 0;
            for (int cz = tb.cz0; cz <= tb.cz1; cz++) {
                for (int cy = tb.cy0; cy <= tb.cy1; cy++) {
                    size_t rowBase = (size_t(cz) * size_t(ny) + size_t(cy)) * size_t(nx);
                    for (int cx = tb.cx0; cx <= tb.cx1; cx++) {
                        cellCounts[rowBase + size_t(cx)]++;
                    }
                }
            }
        }
    }

    vector<int> cellStart(numCells + 1, 0);
    uint64_t totalCellRefs = 0;
    for (size_t c = 0; c < numCells; c++) {
        totalCellRefs += static_cast<uint64_t>(cellCounts[c]);
        if (totalCellRefs > static_cast<uint64_t>(INT_MAX)) {
            throw std::runtime_error("CUDA clearance: spatial grid cellStart prefix sum exceeds INT_MAX");
        }
        cellStart[c + 1] = static_cast<int>(totalCellRefs);
    }
    vector<int> cellTris(size_t(cellStart[numCells]), 0);
    vector<int> cellWrite = cellStart;
    for (int i = 0; i < n; i++) {
        const TriBox& tb = boxes[i];
        if (tb.isLarge) continue;
        for (int cz = tb.cz0; cz <= tb.cz1; cz++) {
            for (int cy = tb.cy0; cy <= tb.cy1; cy++) {
                size_t rowBase = (size_t(cz) * size_t(ny) + size_t(cy)) * size_t(nx);
                for (int cx = tb.cx0; cx <= tb.cx1; cx++) {
                    size_t cIdx = rowBase + size_t(cx);
                    cellTris[cellWrite[cIdx]++] = i;
                }
            }
        }
    }

    // Classify each mesh part for layer-aware intersection & clearance checks:
    // 0 = other/garment, 1 = anatomy (Body/Face), 2 = hair, 3 = head_appendage, 4 = eye_mouth, 5 = lash_brow
    vector<uint8_t> partClass(size_t(cols), 0);
    for (int j = 0; j < cols; j++) {
        const string& nm = parts[j].name;
        if (isAnatomyName(nm)) partClass[size_t(j)] = 1;
        else if (isLashBrowName(nm)) partClass[size_t(j)] = 5;
        else if (isEyeLashMouthName(nm)) partClass[size_t(j)] = 4;
        else if (isHeadAppendageName(nm) || isHairTieOrCuffName(nm)) partClass[size_t(j)] = 3;
        else if (isHairMeshName(nm)) partClass[size_t(j)] = 2;
    }

    // Prepare anatomy shells ("Body" and "Face") + BVH for inside/outside generalized winding penetration check
    auto outer = [&](int pIdx) {
        uint8_t c = partClass[size_t(pIdx)];
        return c != 1 && c != 4 && c != 5;
    };

    struct BndVertRec {
        int part;
        int vert;
        double3 pos;
    };
    vector<BndVertRec> faceBndRecs, bodyBndRecs;

    vector<T> anatTris;
    vector<int> anatOrigIdx;
    vector<AnatBVHNode> anatNodes;
    vector<AnatPartInfo> anatInfos;
    vector<float3> anatBndPts;
    int totalOpenCount = 0;
    float3 openUnionLo{FLT_MAX, FLT_MAX, FLT_MAX}, openUnionHi{-FLT_MAX, -FLT_MAX, -FLT_MAX};

    for (int pIdx = 0; pIdx < cols; pIdx++) {
        if (partClass[size_t(pIdx)] != 1) continue;
        const Mesh& am = parts[pIdx];
        if (am.faces.empty()) continue;

        int startT = int(anatTris.size());
        float3 alo{FLT_MAX, FLT_MAX, FLT_MAX}, ahi{-FLT_MAX, -FLT_MAX, -FLT_MAX};
        std::map<Edge, int> edgeCnt;
        double3 shellCent{0.0, 0.0, 0.0};
        int shellTriCnt = 0;

        for (int ti = 0; ti < n; ti++) {
            if (triangles[ti].part != pIdx) continue;
            const T& t = triangles[ti];
            if (t.ix[0] == t.ix[1] || t.ix[1] == t.ix[2] || t.ix[2] == t.ix[0]) continue;
            for (int e = 0; e < 3; e++) edgeCnt[edge(t.ix[e], t.ix[(e + 1) % 3])]++;
            shellCent.x += (t.p[0].x + t.p[1].x + t.p[2].x) / 3.0;
            shellCent.y += (t.p[0].y + t.p[1].y + t.p[2].y) / 3.0;
            shellCent.z += (t.p[0].z + t.p[1].z + t.p[2].z) / 3.0;
            shellTriCnt++;
            alo.x = (std::min)(alo.x, t.lo.x); alo.y = (std::min)(alo.y, t.lo.y); alo.z = (std::min)(alo.z, t.lo.z);
            ahi.x = (std::max)(ahi.x, t.hi.x); ahi.y = (std::max)(ahi.y, t.hi.y); ahi.z = (std::max)(ahi.z, t.hi.z);
            anatTris.push_back(t);
            anatOrigIdx.push_back(ti);
        }
        int endT = int(anatTris.size());
        if (endT > startT) {
            double invCnt = 1.0 / double((std::max)(1, shellTriCnt));
            shellCent.x *= invCnt;
            shellCent.y *= invCnt;
            shellCent.z *= invCnt;
            double signedVol = 0.0;
            for (int ti = startT; ti < endT; ti++) {
                const T& t = anatTris[ti];
                double3 e1{t.p[1].x - t.p[0].x, t.p[1].y - t.p[0].y, t.p[1].z - t.p[0].z};
                double3 e2{t.p[2].x - t.p[0].x, t.p[2].y - t.p[0].y, t.p[2].z - t.p[0].z};
                double3 cr{e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x};
                double3 rel{t.p[0].x - shellCent.x, t.p[0].y - shellCent.y, t.p[0].z - shellCent.z};
                signedVol += rel.x * cr.x + rel.y * cr.y + rel.z * cr.z;
            }

            int bndEdges = 0, nonManifoldEdges = 0;
            std::set<int> bndVerts;
            for (const auto& [ed, cnt] : edgeCnt) {
                if (cnt == 1) {
                    bndEdges++;
                    bndVerts.insert(ed.first);
                    bndVerts.insert(ed.second);
                } else if (cnt > 2) {
                    nonManifoldEdges++;
                }
            }

            AnatPartInfo info{};
            info.part = pIdx;
            info.triStart = startT;
            info.triEnd = endT;
            info.isClosed = (bndEdges == 0 && nonManifoldEdges == 0);
            info.orientSign = (signedVol < 0.0) ? -1.0 : 1.0;
            info.lo = alo;
            info.hi = ahi;
            info.bndStart = int(anatBndPts.size());
            if (!info.isClosed) {
                totalOpenCount++;
                auto& bndRecTarget = (asciiLower(am.name) == "face") ? faceBndRecs : bodyBndRecs;
                for (int vi : bndVerts) {
                    if (vi >= 0 && vi < am.num()) {
                        V vp = am.p[vi];
                        if (std::isfinite(vp.x) && std::isfinite(vp.y) && std::isfinite(vp.z)) {
                            double3 qvp = quantizePosMm(vp);
                            if (std::isfinite(qvp.x) && std::isfinite(qvp.y) && std::isfinite(qvp.z) &&
                                std::isfinite(float(qvp.x)) && std::isfinite(float(qvp.y)) && std::isfinite(float(qvp.z))) {
                                float fx = float(qvp.x), fy = float(qvp.y), fz = float(qvp.z);
                                anatBndPts.push_back({fx, fy, fz});
                                bndRecTarget.push_back({pIdx, vi, qvp});
                                openUnionLo.x = (std::min)(openUnionLo.x, fx);
                                openUnionLo.y = (std::min)(openUnionLo.y, fy);
                                openUnionLo.z = (std::min)(openUnionLo.z, fz);
                                openUnionHi.x = (std::max)(openUnionHi.x, fx);
                                openUnionHi.y = (std::max)(openUnionHi.y, fy);
                                openUnionHi.z = (std::max)(openUnionHi.z, fz);
                            }
                        }
                    }
                }
            }
            info.bndEnd = int(anatBndPts.size());
            info.bvhRoot = buildAnatBVH(anatTris, anatOrigIdx, anatNodes, startT, endT);
            anatInfos.push_back(info);
        }
    }

    // Match open-boundary neck seam vertices between "Face" and "Body" within <= 0.05 mm.
    vector<uint8_t> isNeckSeam(n, 0);
    vector<TriSeam> triSeams;
    bool hasNeckSeam = false;
    bool narrowedOpenUnion = false;
    if (!faceBndRecs.empty() && !bodyBndRecs.empty()) {
        constexpr double kSeamTolMm = 0.05;
        constexpr double kSeamTol2 = kSeamTolMm * kSeamTolMm;
        const int nF = int(faceBndRecs.size());
        const int nB = int(bodyBndRecs.size());
        const int nTot = nF + nB;

        std::unordered_map<std::array<int64_t, 3>, vector<int>, PosKeyHash> bodyBndGrid;
        bodyBndGrid.reserve(size_t(nB) * 2);
        auto cellKey = [&](double3 p) -> std::array<int64_t, 3> {
            return {
                int64_t(std::floor(p.x / kSeamTolMm)),
                int64_t(std::floor(p.y / kSeamTolMm)),
                int64_t(std::floor(p.z / kSeamTolMm))
            };
        };
        for (int bi = 0; bi < nB; bi++) {
            const double3& p = bodyBndRecs[bi].pos;
            if (std::abs(p.x) <= 1e11 && std::abs(p.y) <= 1e11 && std::abs(p.z) <= 1e11) {
                bodyBndGrid[cellKey(p)].push_back(bi);
            }
        }

        vector<int> dsuParent(nTot);
        std::iota(dsuParent.begin(), dsuParent.end(), 0);
        vector<uint8_t> dsuMatched(nTot, 0);
        auto dsuFind = [&](int u) {
            while (dsuParent[u] != u) {
                dsuParent[u] = dsuParent[dsuParent[u]];
                u = dsuParent[u];
            }
            return u;
        };
        auto dsuUnion = [&](int u, int v) {
            int ru = dsuFind(u), rv = dsuFind(v);
            if (ru != rv) dsuParent[rv] = ru;
        };

        int matchedPairs = 0;
        for (int fi = 0; fi < nF; fi++) {
            const double3& fp = faceBndRecs[fi].pos;
            if (std::abs(fp.x) > 1e11 || std::abs(fp.y) > 1e11 || std::abs(fp.z) > 1e11) continue;
            auto base = cellKey(fp);
            for (int dz = -1; dz <= 1; dz++) {
                for (int dy = -1; dy <= 1; dy++) {
                    for (int dx = -1; dx <= 1; dx++) {
                        std::array<int64_t, 3> ck{base[0] + dx, base[1] + dy, base[2] + dz};
                        auto it = bodyBndGrid.find(ck);
                        if (it == bodyBndGrid.end()) continue;
                        for (int bi : it->second) {
                            const double3& bp = bodyBndRecs[bi].pos;
                            double ddx = fp.x - bp.x, ddy = fp.y - bp.y, ddz = fp.z - bp.z;
                            if (ddx * ddx + ddy * ddy + ddz * ddz <= kSeamTol2) {
                                dsuUnion(fi, nF + bi);
                                dsuMatched[fi] = 1;
                                dsuMatched[nF + bi] = 1;
                                matchedPairs++;
                            }
                        }
                    }
                }
            }
        }

        if (matchedPairs > 0) {
            std::unordered_map<int, int> rootToSeamId;
            vector<std::unordered_map<int, int>> partVertSeamId(cols);
            int nextSeamId = 0;
            auto assignSeam = [&](int nodeIdx, int pIdx, int vIdx) {
                if (!dsuMatched[nodeIdx]) return;
                int root = dsuFind(nodeIdx);
                auto [it, inserted] = rootToSeamId.emplace(root, nextSeamId);
                if (inserted) nextSeamId++;
                partVertSeamId[pIdx][vIdx] = it->second;
            };
            for (int fi = 0; fi < nF; fi++) assignSeam(fi, faceBndRecs[fi].part, faceBndRecs[fi].vert);
            for (int bi = 0; bi < nB; bi++) assignSeam(nF + bi, bodyBndRecs[bi].part, bodyBndRecs[bi].vert);

            // Narrow multi-open-shell seam AABB to actual matched seam vertices instead of entire Body+Face union!
            float3 seamLo{FLT_MAX, FLT_MAX, FLT_MAX}, seamHi{-FLT_MAX, -FLT_MAX, -FLT_MAX};
            for (int fi = 0; fi < nF; fi++) {
                if (!dsuMatched[fi]) continue;
                float fx = float(faceBndRecs[fi].pos.x), fy = float(faceBndRecs[fi].pos.y), fz = float(faceBndRecs[fi].pos.z);
                seamLo.x = (std::min)(seamLo.x, fx); seamLo.y = (std::min)(seamLo.y, fy); seamLo.z = (std::min)(seamLo.z, fz);
                seamHi.x = (std::max)(seamHi.x, fx); seamHi.y = (std::max)(seamHi.y, fy); seamHi.z = (std::max)(seamHi.z, fz);
            }
            if (seamLo.x <= seamHi.x) {
                openUnionLo = seamLo;
                openUnionHi = seamHi;
                narrowedOpenUnion = true;
            }

            triSeams.assign(n, TriSeam{{-1, -1, -1}});
            for (int i = 0; i < n; i++) {
                const T& t = triangles[i];
                const auto& sm = partVertSeamId[t.part];
                if (sm.empty()) continue;
                bool touches = false;
                for (int k = 0; k < 3; k++) {
                    auto it = sm.find(t.ix[k]);
                    if (it != sm.end()) {
                        triSeams[i].s[k] = it->second;
                        touches = true;
                    }
                }
                if (touches) {
                    isNeckSeam[i] = 1;
                    hasNeckSeam = true;
                }
            }
        }
    }

    // When >= 2 open shells exist without matched neck seam pairs, restrict openUnionLo..Hi to open
    // boundary vertices within 35 mm of the 3D (X/Y/Z) overlap zone between open shells (never union distant T-pose wrists/ankles!).
    if (totalOpenCount >= 2 && !narrowedOpenUnion) {
        auto axisOverlapKeep = [](float aLo, float aHi, float bLo, float bHi, float& outMin, float& outMax) -> bool {
            float oLo = (std::max)(aLo, bLo);
            float oHi = (std::min)(aHi, bHi);
            float zLo = 0.0f, zHi = 0.0f;
            if (oLo <= oHi) {
                zLo = oLo;
                zHi = oHi;
            } else if (oLo - oHi <= 35.0f) {
                zLo = oHi;
                zHi = oLo;
            } else {
                return false;
            }
            outMin = zLo - 35.0f;
            outMax = zHi + 35.0f;
            return true;
        };
        float3 neckLo{FLT_MAX, FLT_MAX, FLT_MAX}, neckHi{-FLT_MAX, -FLT_MAX, -FLT_MAX};
        for (size_t i = 0; i < anatInfos.size(); ++i) {
            if (anatInfos[i].isClosed) continue;
            for (size_t j = i + 1; j < anatInfos.size(); ++j) {
                if (anatInfos[j].isClosed) continue;
                float xMinKeep = 0.0f, xMaxKeep = 0.0f;
                float yMinKeep = 0.0f, yMaxKeep = 0.0f;
                float zMinKeep = 0.0f, zMaxKeep = 0.0f;
                if (!axisOverlapKeep(anatInfos[i].lo.x, anatInfos[i].hi.x, anatInfos[j].lo.x, anatInfos[j].hi.x, xMinKeep, xMaxKeep) ||
                    !axisOverlapKeep(anatInfos[i].lo.y, anatInfos[i].hi.y, anatInfos[j].lo.y, anatInfos[j].hi.y, yMinKeep, yMaxKeep) ||
                    !axisOverlapKeep(anatInfos[i].lo.z, anatInfos[i].hi.z, anatInfos[j].lo.z, anatInfos[j].hi.z, zMinKeep, zMaxKeep)) {
                    continue;
                }
                for (size_t idx : {i, j}) {
                    for (int bi = anatInfos[idx].bndStart; bi < anatInfos[idx].bndEnd; ++bi) {
                        const float3& bp = anatBndPts[size_t(bi)];
                        if (bp.x >= xMinKeep && bp.x <= xMaxKeep &&
                            bp.y >= yMinKeep && bp.y <= yMaxKeep &&
                            bp.z >= zMinKeep && bp.z <= zMaxKeep) {
                            neckLo.x = (std::min)(neckLo.x, bp.x); neckLo.y = (std::min)(neckLo.y, bp.y); neckLo.z = (std::min)(neckLo.z, bp.z);
                            neckHi.x = (std::max)(neckHi.x, bp.x); neckHi.y = (std::max)(neckHi.y, bp.y); neckHi.z = (std::max)(neckHi.z, bp.z);
                        }
                    }
                }
            }
        }
        openUnionLo = neckLo;
        openUnionHi = neckHi;
    }

    // Build compact SoA float4 AABB arrays and FP32 TriF array for coalesced GPU screening
    vector<float4> hLo(n), hHi(n);
    vector<TriF> hTriF(n);
    for (int i = 0; i < n; i++) {
        const T& t = triangles[i];
        hLo[i] = {t.lo.x, t.lo.y, t.lo.z, float(t.part)};
        hHi[i] = {t.hi.x, t.hi.y, t.hi.z, isNeckSeam[i] ? 1.0f : 0.0f};
        for (int k = 0; k < 3; k++) {
            hTriF[i].p[k] = {float(t.p[k].x), float(t.p[k].y), float(t.p[k].z)};
            hTriF[i].ix[k] = t.ix[k];
        }
    }

    vector<QueryVert> qVerts;
    if (!anatInfos.empty()) {
        // Map each outer-part vertex to one valid triangle index in sorted `triangles`
        vector<vector<uint32_t>> sampleTri(cols);
        for (int pIdx = 0; pIdx < cols; pIdx++) {
            if (outer(pIdx)) sampleTri[pIdx].assign(parts[pIdx].num(), UINT32_MAX);
        }
        for (int ti = 0; ti < n; ti++) {
            int pIdx = triangles[ti].part;
            if (!outer(pIdx)) continue;
            for (int k = 0; k < 3; k++) {
                int vIdx = triangles[ti].ix[k];
                if (vIdx >= 0 && vIdx < int(sampleTri[pIdx].size()) && sampleTri[pIdx][vIdx] == UINT32_MAX) {
                    sampleTri[pIdx][vIdx] = uint32_t(ti);
                }
            }
        }
        for (int pIdx = 0; pIdx < cols; pIdx++) {
            if (!outer(pIdx)) continue;
            const Mesh& pm = parts[pIdx];
            for (int vi = 0; vi < pm.num(); vi++) {
                if (sampleTri[pIdx][vi] == UINT32_MAX) continue;
                V vp = pm.p[vi];
                if (!std::isfinite(vp.x) || !std::isfinite(vp.y) || !std::isfinite(vp.z)) continue;
                double3 pos{
                    double(float(vp.x / 1000.0)) * 1000.0,
                    double(float(vp.y / 1000.0)) * 1000.0,
                    double(float(vp.z / 1000.0)) * 1000.0
                };
                bool insideAny = false;
                for (const auto& ai : anatInfos) {
                    double pad = ai.isClosed ? 0.0 : 2.0;
                    if (pos.x >= double(ai.lo.x) - pad && pos.x <= double(ai.hi.x) + pad &&
                        pos.y >= double(ai.lo.y) - pad && pos.y <= double(ai.hi.y) + pad &&
                        pos.z >= double(ai.lo.z) - pad && pos.z <= double(ai.hi.z) + pad) {
                        insideAny = true;
                        break;
                    }
                }
                if (!insideAny && totalOpenCount >= 2 && openUnionLo.x <= openUnionHi.x) {
                    if (pos.x >= double(openUnionLo.x) - 60.0 && pos.x <= double(openUnionHi.x) + 60.0 &&
                        pos.y >= double(openUnionLo.y) - 60.0 && pos.y <= double(openUnionHi.y) + 60.0 &&
                        pos.z >= double(openUnionLo.z) - 60.0 && pos.z <= double(openUnionHi.z) + 60.0) {
                        insideAny = true;
                    }
                }
                if (insideAny) qVerts.push_back({pos, pIdx, sampleTri[pIdx][vi]});
            }
        }
    }

    if (qVerts.size() > size_t(INT_MAX - 128)) {
        throw std::runtime_error("CUDA clearance: interior query vertex count exceeds int32 limit");
    }

    // Allocate RAII CUDA buffers and launch kernels on a per-call non-blocking stream
    // (declared AFTER top-level CudaBufs so stream sync/destroy always precedes cudaFree on unwind).
    vector<Pair> result(size_t(cols) * cols, Pair{0u, 0u, ~U64(0), ~U64(0), UINT32_MAX, UINT32_MAX});
    vector<uint32_t> hits(n, UINT32_MAX);
    vector<uint32_t> interiorHits(n, UINT32_MAX);

    CudaBuf<T> dT(n);
    CudaBuf<float4> dLo(n);
    CudaBuf<float4> dHi(n);
    CudaBuf<TriF> dTriF(n);
    CudaBuf<TriSeam> dSeams(hasNeckSeam ? size_t(n) : 0);
    CudaBuf<uint8_t> dPartClass(cols);
    CudaBuf<TriBox> dBoxes(n);
    CudaBuf<int> dCellStart(cellStart.size());
    CudaBuf<int> dCellTris((std::max<size_t>)(1, cellTris.size()));
    CudaBuf<int> dLargeTris((std::max<size_t>)(1, largeTris.size()));
    CudaBuf<Pair> dR(result.size());
    CudaBuf<uint32_t> dHits(n);
    CudaBuf<uint32_t> dInteriorHits(n);

    ScopedNonBlockingStream stream;
    stream.create();

    dT.uploadAsync(triangles.data(), triangles.size(), stream.handle);
    dLo.uploadAsync(hLo.data(), hLo.size(), stream.handle);
    dHi.uploadAsync(hHi.data(), hHi.size(), stream.handle);
    dTriF.uploadAsync(hTriF.data(), hTriF.size(), stream.handle);
    if (hasNeckSeam) dSeams.uploadAsync(triSeams.data(), triSeams.size(), stream.handle);
    dPartClass.uploadAsync(partClass.data(), partClass.size(), stream.handle);
    dBoxes.uploadAsync(boxes.data(), boxes.size(), stream.handle);
    dCellStart.uploadAsync(cellStart.data(), cellStart.size(), stream.handle);
    if (!cellTris.empty()) dCellTris.uploadAsync(cellTris.data(), cellTris.size(), stream.handle);
    if (!largeTris.empty()) dLargeTris.uploadAsync(largeTris.data(), largeTris.size(), stream.handle);
    dR.uploadAsync(result.data(), result.size(), stream.handle);
    dHits.fillByteAsync(0xFF, stream.handle); // UINT32_MAX sentinel
    dInteriorHits.fillByteAsync(0xFF, stream.handle);

    const int block = 128;
    const int grid = (n + block - 1) / block;
    const bool useShared = (cols <= 32);
    const size_t smemBytes = useShared ? size_t(cols) * size_t(cols) * sizeof(SharedPair) : 0;

    checkPairsGrid<<<grid, block, smemBytes, stream.handle>>>(
        dT.ptr, dLo.ptr, dHi.ptr, dTriF.ptr, hasNeckSeam ? dSeams.ptr : nullptr,
        dPartClass.ptr, dBoxes.ptr, dCellStart.ptr, dCellTris.ptr, dLargeTris.ptr,
        int(largeTris.size()), nx, ny, nz, n, dR.ptr, cols, dHits.ptr, useShared
    );
    cudaCheck(cudaGetLastError());
    stream.sync();

    if (!qVerts.empty() && !anatTris.empty() && !anatNodes.empty()) {
        CudaBuf<QueryVert> dQ(qVerts.size());
        CudaBuf<T> dAnatTris(anatTris.size());
        CudaBuf<int> dAnatOrig(anatOrigIdx.size());
        CudaBuf<AnatBVHNode> dAnatNodes(anatNodes.size());
        CudaBuf<AnatPartInfo> dAnatInfos(anatInfos.size());
        CudaBuf<float3> dBndPts((std::max<size_t>)(1, anatBndPts.size()));
        StreamSyncGuard subGuard(stream.handle);

        dQ.uploadAsync(qVerts.data(), qVerts.size(), stream.handle);
        dAnatTris.uploadAsync(anatTris.data(), anatTris.size(), stream.handle);
        dAnatOrig.uploadAsync(anatOrigIdx.data(), anatOrigIdx.size(), stream.handle);
        dAnatNodes.uploadAsync(anatNodes.data(), anatNodes.size(), stream.handle);
        dAnatInfos.uploadAsync(anatInfos.data(), anatInfos.size(), stream.handle);
        if (!anatBndPts.empty()) dBndPts.uploadAsync(anatBndPts.data(), anatBndPts.size(), stream.handle);

        int qGrid = (int(qVerts.size()) + block - 1) / block;
        checkInteriorPenetration<<<qGrid, block, 0, stream.handle>>>(
            dQ.ptr, int(qVerts.size()), dAnatTris.ptr, dAnatOrig.ptr, dAnatNodes.ptr,
            dAnatInfos.ptr, int(anatInfos.size()), dBndPts.ptr, totalOpenCount,
            openUnionLo, openUnionHi, dR.ptr, cols, dInteriorHits.ptr
        );
        cudaCheck(cudaGetLastError());
        stream.sync();
        subGuard.release();
    }

    dR.downloadAsync(result.data(), result.size(), stream.handle);
    stream.sync();

    vector<int> activePairs;
    for (int x = 0; x < cols; x++) {
        for (int y = x; y < cols; y++) {
            int idx = x * cols + y;
            if (result[idx].closestKey != ~U64(0) || result[idx].interiorKey != ~U64(0)) {
                activePairs.push_back(idx);
            }
        }
    }
    if (!activePairs.empty()) {
        // Build per-part triangle index buckets so resolveWitnessB scans only targetPart's triangles.
        vector<int> partCounts(size_t(cols), 0);
        for (int i = 0; i < n; ++i) partCounts[size_t(triangles[i].part)]++;
        vector<int> partStart(size_t(cols) + 1, 0);
        for (int p = 0; p < cols; ++p) partStart[size_t(p) + 1] = partStart[size_t(p)] + partCounts[size_t(p)];
        vector<int> partCursor = partStart;
        vector<int> partTris(size_t(n), 0);
        for (int i = 0; i < n; ++i) {
            int p = triangles[i].part;
            partTris[size_t(partCursor[size_t(p)]++)] = i;
        }
        CudaBuf<int> dActive(activePairs.size());
        CudaBuf<int> dPartStart(partStart.size());
        CudaBuf<int> dPartTris((std::max<size_t>)(1, partTris.size()));
        StreamSyncGuard subGuard(stream.handle);

        dActive.uploadAsync(activePairs.data(), activePairs.size(), stream.handle);
        dPartStart.uploadAsync(partStart.data(), partStart.size(), stream.handle);
        if (!partTris.empty()) dPartTris.uploadAsync(partTris.data(), partTris.size(), stream.handle);
        resolveWitnessB<<<int(activePairs.size()), 256, 0, stream.handle>>>(
            dT.ptr, dLo.ptr, dHi.ptr, dTriF.ptr, hasNeckSeam ? dSeams.ptr : nullptr, dPartClass.ptr,
            dPartStart.ptr, dPartTris.ptr, n, dR.ptr, dActive.ptr, int(activePairs.size()), cols
        );
        cudaCheck(cudaGetLastError());
        dR.downloadAsync(result.data(), result.size(), stream.handle);
        stream.sync();
        subGuard.release();
    }

    dHits.downloadAsync(hits.data(), hits.size(), stream.handle);
    dInteriorHits.downloadAsync(interiorHits.data(), interiorHits.size(), stream.handle);
    stream.sync();

    // Verify main report opens cleanly BEFORE creating/writing `path + ".hits"` so an unwritable
    // or invalid `path` never leaves an orphan `.hits` artifact behind.
    std::ofstream out(path);
    out.imbue(std::locale::classic());
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open clearance report: " + path);
    }

    const string hitsPath = path + ".hits";
    {
        std::ofstream diag(hitsPath);
        diag.imbue(std::locale::classic());
        if (!diag.is_open() || !diag.good()) {
            diag.close();
            out.close();
            (void)std::remove(hitsPath.c_str());
            (void)std::remove(path.c_str());
            throw std::runtime_error("Failed to open clearance hits file: " + hitsPath);
        }
        for (int i = 0; i < n; i++) {
            uint32_t hitB = (hits[i] != UINT32_MAX) ? hits[i] : interiorHits[i];
            if (hitB != UINT32_MAX && hitB < uint32_t(n)) {
                for (int ti : {i, int(hitB)}) {
                    const auto& t = triangles[ti];
                    diag << parts[t.part].name << " " << t.ix[0] << " "
                         << std::round(t.p[0].x) << " " << std::round(t.p[0].y) << " " << std::round(t.p[0].z) << " ";
                }
                diag << "\n";
            }
        }
        diag.flush();
        if (!diag.good()) {
            diag.close();
            out.close();
            (void)std::remove(hitsPath.c_str());
            (void)std::remove(path.c_str());
            throw std::runtime_error("Failed to write clearance hits file: " + hitsPath);
        }
    }

    out << "object_a,object_b,intersecting_pairs,minimum_mm_within_6mm,witness_a,witness_b\n";
    int fails = 0, violations = 0;
    for (int x = 0; x < cols; x++) {
        for (int y = x; y < cols; y++) {
            const auto& r = result[x * cols + y];
            if (r.closestKey == ~U64(0) && r.interiorKey == ~U64(0)) continue;
            auto witness = [&](uint32_t ti) {
                if (ti >= uint32_t(n)) return string("invalid");
                const auto& t = triangles[ti];
                std::ostringstream s;
                s.imbue(std::locale::classic());
                s << parts[t.part].name << ":" << t.ix[0] << " ["
                  << std::round(t.p[0].x) << " " << std::round(t.p[0].y) << " " << std::round(t.p[0].z) << "]";
                return s.str();
            };
            bool hasSurface = (r.closestKey != ~U64(0));
            bool useInterior = (!hasSurface || (r.count == 0u && r.interiorCount > 0u));
            uint32_t winA = useInterior ? uint32_t(r.interiorKey & 0xFFFFFFFFULL) : uint32_t(r.closestKey & 0xFFFFFFFFULL);
            uint32_t winB = useInterior ? r.interiorWitnessB : r.witnessB;
            if (x != y && winA < uint32_t(n) && winB < uint32_t(n) &&
                triangles[winA].part > triangles[winB].part) {
                std::swap(winA, winB);
            }
            double mm = useInterior ? 0.0 : double(r.closestKey >> 32) * 0.001;
            unsigned totalCount = r.count + r.interiorCount;
            string a = witness(winA), b = witness(winB);
            out << parts[x].name << "," << parts[y].name << "," << totalCount << "," << mm << "," << a << "," << b << "\n";
            double minAllowedMm = (x != y) ? minGapLimitMm(parts[x].name, parts[y].name) : 0.0;
            bool tooClose = (minAllowedMm > 0.0 && mm < minAllowedMm);
            if (totalCount || tooClose) {
                std::cout << totalCount << " pairs";
                if (r.interiorCount) std::cout << " (" << r.interiorCount << " interior)";
                std::cout << "; " << mm << "mm  " << a << " / " << b << "\n";
            }
            violations += tooClose ? 1 : 0;
            fails += int(totalCount);
        }
    }
    out.flush();
    if (!out.good()) {
        out.close();
        (void)std::remove(hitsPath.c_str());
        (void)std::remove(path.c_str());
        throw std::runtime_error("Failed to write clearance report: " + path);
    }
    std::cout << "CUDA: " << n << " triangles, " << fails << " intersecting pairs, "
              << violations << " garment/hair gaps under layer minimum\n";
    return fails + violations + badNonFinite;
}

} // namespace avatar
