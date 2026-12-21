#pragma once
#ifndef AVATAR_TEXTURE_BAKE_HPP
#define AVATAR_TEXTURE_BAKE_HPP

// =============================================================================
// texture_bake.hpp — Production Multi-View Orthographic Projection, UV Seam
// Dilation & Synchronized 5-Map Vector Garment Detail Stamping Engine (C++17)
//
// Solves outfit/clothing texture mismatch in Stage 4 C++/CUDA avatar pipelines:
//   1. OrthoProjectionRig: loads views/body_{front,back,left,right}.png (via
//      png_io.hpp), auto-extracts foreground bounds (all-4-border consensus
//      alpha & median backdrop, narrow-core side-view midline), and projects
//      3D world points + normals onto smooth normal-weighted linear-RGB
//      4-view de-lit colors (with silhouette erosion guard & occluder filter).
//   2. AtlasCanvas: unified 5-map PBR + MToon 1.0 baking buffer (BaseColor,
//      Shade, tangent-space Normal, ORM [R=AO, G=Roughness, B=Metallic],
//      OutlineMask) + coverage & mesh-ID masks with strict validity guards.
//   3. rasterizeMeshProjected(): 64x64 tile-parallel barycentric UV triangle
//      rasterizer with sub-pixel pinhole rescue, hue-preserving dark-cloth
//      filmic floor, and analytical-derivative fabric micro-weave relief.
//   4. Synchronized 4-Map Vector Garment Detail Stamps (linear-RGB alpha
//      blending, optional island/coverage clipping, multiplicative contact
//      shadows, and normal replacement for opaque hardware):
//        - stampCrossStitchLine()  (cuff/shoulder/stocking ++++ or xxxx stitches)
//        - stampSeamPiping()       (piping borders, princess seams, lapels, hems)
//        - stampButton()           (beveled 3D buttons/rivets with AA dimple holes)
//        - stampCrossEmblem()      (crisp + cross / crest / buckle emblems)
//        - stampLaceScallop()      (arc-normal scalloped lace / ruffle trim bands)
//        - stampMottledPattern()   (organic FBM mottling/spots for tails/prints)
//   5. dilateAtlasSeams(): 8-connected multi-pass frontier seam dilation
//      (>= 16 px) with rounded averaging and re-normalized normal dilation.
// =============================================================================

#include "subdiv.hpp"
#include "png_io.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#ifndef _WIN32
#  include <filesystem>
#  include <unistd.h>
#endif
#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace avatar::tex_bake {

using std::string;
using std::vector;

// -----------------------------------------------------------------------------
// 1. Utility Helpers
// -----------------------------------------------------------------------------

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

#ifdef _WIN32
inline bool moveFileWithRetryW(const std::wstring& src, const std::wstring& dst, DWORD flags, DWORD* outErr = nullptr) noexcept {
    constexpr int kMaxAttempts = 8;
    DWORD lastErr = 0;
    for (int attempt = 0; attempt < kMaxAttempts; ++attempt) {
        if (MoveFileExW(src.c_str(), dst.c_str(), flags)) {
            if (outErr) *outErr = 0;
            return true;
        }
        lastErr = GetLastError();
        if (lastErr != ERROR_SHARING_VIOLATION && lastErr != ERROR_ACCESS_DENIED) {
            break;
        }
        if (attempt + 1 < kMaxAttempts) {
            const int delayMs = (std::min)(40, 10 + attempt * 5);
            std::this_thread::sleep_for(std::chrono::milliseconds(delayMs));
        }
    }
    if (outErr) *outErr = lastErr;
    return false;
}
#endif

inline uint8_t toU8(double v) {
    if (!std::isfinite(v)) return 0;
    return static_cast<uint8_t>(std::clamp(std::lround(sat(v) * 255.0), 0l, 255l));
}

inline int clampCoordFloor(double v, int maxIdx) {
    if (std::isnan(v) || maxIdx <= 0) return 0;
    return static_cast<int>(std::clamp(std::floor(v), 0.0, double(maxIdx)));
}

inline int clampCoordCeil(double v, int maxIdx) {
    if (std::isnan(v) || maxIdx <= 0) return 0;
    return static_cast<int>(std::clamp(std::ceil(v), 0.0, double(maxIdx)));
}

inline double srgbToLinear(double c) {
    double s = sat(c);
    return (s <= 0.04045) ? (s / 12.92) : std::pow((s + 0.055) / 1.055, 2.4);
}

inline double linearToSrgb(double c) {
    double l = sat(c);
    return (l <= 0.0031308) ? (12.92 * l) : (1.055 * std::pow(l, 1.0 / 2.4) - 0.055);
}

inline V srgbToLinear3(V c) {
    return {srgbToLinear(c.x), srgbToLinear(c.y), srgbToLinear(c.z)};
}

inline V linearToSrgb3(V c) {
    return {linearToSrgb(c.x), linearToSrgb(c.y), linearToSrgb(c.z)};
}

inline double smooth(double a, double b, double x) {
    double d = b - a;
    if (std::abs(d) < 1e-12) return (x >= b) ? 1.0 : 0.0;
    double t = sat((x - a) / d);
    return t * t * (3.0 - 2.0 * t);
}

inline double hash21(int ix, int iy, int seed) {
    uint32_t h = static_cast<uint32_t>(ix) * 374761393u
               ^ static_cast<uint32_t>(iy) * 668265263u
               ^ static_cast<uint32_t>(seed) * 2147483647u;
    h = (h ^ (h >> 13u)) * 1274126177u;
    h ^= (h >> 16u);
    return double(h & 0x00FFFFFFu) / 16777216.0;
}

inline double vnoise(double x, double y, int seed) {
    if (!std::isfinite(x) || !std::isfinite(y)) return 0.0;
    if (std::abs(x) > 1e6) x = std::fmod(x, 1e6);
    if (std::abs(y) > 1e6) y = std::fmod(y, 1e6);
    int ix = int(std::floor(x));
    int iy = int(std::floor(y));
    double fx = x - double(ix);
    double fy = y - double(iy);
    double ux = fx * fx * (3.0 - 2.0 * fx);
    double uy = fy * fy * (3.0 - 2.0 * fy);
    double v0 = mix(hash21(ix, iy, seed), hash21(ix + 1, iy, seed), ux);
    double v1 = mix(hash21(ix, iy + 1, seed), hash21(ix + 1, iy + 1, seed), ux);
    return mix(v0, v1, uy);
}

// Single-pass value noise + exact analytical partial derivatives (d/dx, d/dy)
inline double vnoiseGrad(double x, double y, int seed, double& dnx, double& dny) {
    if (!std::isfinite(x) || !std::isfinite(y)) { dnx = 0.0; dny = 0.0; return 0.0; }
    if (std::abs(x) > 1e6) x = std::fmod(x, 1e6);
    if (std::abs(y) > 1e6) y = std::fmod(y, 1e6);
    int ix = int(std::floor(x));
    int iy = int(std::floor(y));
    double fx = x - double(ix);
    double fy = y - double(iy);
    double ux = fx * fx * (3.0 - 2.0 * fx);
    double uy = fy * fy * (3.0 - 2.0 * fy);
    double dux = 6.0 * fx * (1.0 - fx);
    double duy = 6.0 * fy * (1.0 - fy);
    double h00 = hash21(ix,     iy,     seed);
    double h10 = hash21(ix + 1, iy,     seed);
    double h01 = hash21(ix,     iy + 1, seed);
    double h11 = hash21(ix + 1, iy + 1, seed);
    double v0 = mix(h00, h10, ux);
    double v1 = mix(h01, h11, ux);
    dnx = mix(h10 - h00, h11 - h01, uy) * dux;
    dny = (v1 - v0) * duy;
    return mix(v0, v1, uy);
}

inline double fbm2(double x, double y, int seed) {
    return 0.52 * vnoise(x, y, seed + 1)
         + 0.28 * vnoise(x * 2.03 + 3.1, y * 2.07 + 1.7, seed + 2)
         + 0.14 * vnoise(x * 4.11 + 7.4, y * 4.09 + 5.2, seed + 3)
         + 0.06 * vnoise(x * 8.17 + 11.3, y * 8.23 + 9.8, seed + 4);
}

inline double distPointToSegPx(double px, double py, double x0, double y0, double x1, double y1, double* outT = nullptr) {
    double dx = x1 - x0;
    double dy = y1 - y0;
    double l2 = dx * dx + dy * dy;
    double t = (l2 > 1e-12) ? sat(((px - x0) * dx + (py - y0) * dy) / l2) : 0.0;
    if (outT) *outT = t;
    double cx = x0 + dx * t;
    double cy = y0 + dy * t;
    return std::hypot(px - cx, py - cy);
}

inline V applyShadeTint(V baseRgb, V shadeTint) {
    return {sat(baseRgb.x * shadeTint.x), sat(baseRgb.y * shadeTint.y), sat(baseRgb.z * shadeTint.z)};
}

struct PosKey3 {
    int64_t x, y, z;
    bool operator==(const PosKey3& o) const noexcept { return x == o.x && y == o.y && z == o.z; }
};

struct PosKey3Hash {
    size_t operator()(const PosKey3& k) const noexcept {
        uint64_t h = static_cast<uint64_t>(k.x) * 0x9E3779B97F4A7C15ULL;
        h ^= static_cast<uint64_t>(k.y) * 0xBF58476D1CE4E5B9ULL + (h << 6) + (h >> 2);
        h ^= static_cast<uint64_t>(k.z) * 0x94D049BB133111EBULL + (h << 6) + (h >> 2);
        return static_cast<size_t>(h);
    }
};

// Compute angle-weighted vertex normals welded across identical 3D UV-seam vertices
inline vector<V> computeVertexNormals(const Mesh& m) {
    const int nv = m.num();
    const size_t nvU = static_cast<size_t>((std::max)(0, nv));
    vector<V> out(nvU, V{});
    if (nv <= 0) return out;

    // Weld identical 3D positions (0.1 um tolerance) so UV seam cuts share continuous normals
    std::unordered_map<PosKey3, int, PosKey3Hash> posMap;
    posMap.reserve(nvU);
    vector<int> v2w(nvU, 0);
    int nWeld = 0;
    for (int i = 0; i < nv; ++i) {
        const V& pt = m.p[size_t(i)];
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z) ||
            std::abs(pt.x) > 1e11 || std::abs(pt.y) > 1e11 || std::abs(pt.z) > 1e11) {
            v2w[size_t(i)] = nWeld++;
            continue;
        }
        PosKey3 key{
            static_cast<int64_t>(std::llround(pt.x * 1e4)),
            static_cast<int64_t>(std::llround(pt.y * 1e4)),
            static_cast<int64_t>(std::llround(pt.z * 1e4))
        };
        auto [it, inserted] = posMap.emplace(key, nWeld);
        if (inserted) ++nWeld;
        v2w[size_t(i)] = it->second;
    }

    vector<V> weldedNrm(static_cast<size_t>(nWeld), V{});
    auto tris = m.triangles();
    for (auto [ia, ib, ic] : tris) {
        if (ia < 0 || ia >= nv || ib < 0 || ib >= nv || ic < 0 || ic >= nv) continue;
        V pa = m.p[ia], pb = m.p[ib], pc = m.p[ic];
        if (!std::isfinite(pa.x) || !std::isfinite(pa.y) || !std::isfinite(pa.z) ||
            !std::isfinite(pb.x) || !std::isfinite(pb.y) || !std::isfinite(pb.z) ||
            !std::isfinite(pc.x) || !std::isfinite(pc.y) || !std::isfinite(pc.z)) continue;
        V nf = cross(pb - pa, pc - pa);
        double n2 = mag2(nf);
        if (n2 <= 1e-12 || !std::isfinite(n2)) continue;
        nf = nf * (1.0 / std::sqrt(n2));
        double aA = std::acos(std::clamp(dot(unit(pb - pa), unit(pc - pa)), -1.0, 1.0));
        double aB = std::acos(std::clamp(dot(unit(pa - pb), unit(pc - pb)), -1.0, 1.0));
        double aC = (std::max)(0.0, pi - aA - aB);
        weldedNrm[size_t(v2w[size_t(ia)])] += nf * aA;
        weldedNrm[size_t(v2w[size_t(ib)])] += nf * aB;
        weldedNrm[size_t(v2w[size_t(ic)])] += nf * aC;
    }
    for (V& n : weldedNrm) {
        n = (mag2(n) > 1e-12) ? unit(n) : V{0.0, 0.0, 1.0};
    }
    for (size_t i = 0; i < nvU; ++i) {
        out[i] = weldedNrm[size_t(v2w[i])];
    }
    return out;
}

inline void fillRgbaPacked(vector<uint8_t>& buf, size_t nPx, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    buf.resize(nPx * 4);
    uint8_t px[4] = {r, g, b, a};
    uint32_t packed = 0;
    std::memcpy(&packed, px, sizeof(packed));
    uint8_t* dst = buf.data();
    for (size_t i = 0; i < nPx; ++i) {
        std::memcpy(dst + i * 4, &packed, sizeof(packed));
    }
}

inline double closestPointOnTriBary(V q, V a, V b, V c, double& outU, double& outV) {
    V ab = b - a, ac = c - a, ap = q - a;
    double d1 = dot(ab, ap), d2 = dot(ac, ap);
    double u = 0.0, v = 0.0;
    auto fallbackEdges = [&]() {
        const V bc = c - b;
        const double edgeMax2 = (std::max)({mag2(ab), mag2(ac), mag2(bc)});
        if (edgeMax2 > 1e-24) {
            double bestD2 = -1.0;
            auto tryEdge = [&](const V& e0, const V& eVec, double u0, double v0, double u1, double v1) {
                const double e2 = mag2(eVec);
                double cu = u0, cv = v0;
                V cl = e0;
                if (e2 > 1e-24) {
                    const double s = std::clamp(dot(q - e0, eVec) / e2, 0.0, 1.0);
                    cl = e0 + eVec * s;
                    cu = u0 + (u1 - u0) * s;
                    cv = v0 + (v1 - v0) * s;
                } else {
                    const V e1 = e0 + eVec;
                    if (mag2(q - e1) < mag2(q - e0)) {
                        cl = e1; cu = u1; cv = v1;
                    }
                }
                const double d2 = mag2(q - cl);
                if (bestD2 < 0.0 || d2 < bestD2) {
                    bestD2 = d2; u = cu; v = cv;
                }
            };
            tryEdge(a, ab, 0.0, 0.0, 1.0, 0.0);
            tryEdge(a, ac, 0.0, 0.0, 0.0, 1.0);
            tryEdge(b, bc, 1.0, 0.0, 0.0, 1.0);
        } else {
            double da2 = mag2(ap), db2 = mag2(q - b), dc2 = mag2(q - c);
            if (da2 <= db2 && da2 <= dc2) { u = 0.0; v = 0.0; }
            else if (db2 <= dc2)          { u = 1.0; v = 0.0; }
            else                          { u = 0.0; v = 1.0; }
        }
    };
    if (d1 <= 0.0 && d2 <= 0.0) {
        u = 0.0; v = 0.0;
    } else {
        V bp = q - b;
        double d3 = dot(ab, bp), d4 = dot(ac, bp);
        if (d3 >= 0.0 && d4 <= d3) {
            u = 1.0; v = 0.0;
        } else {
            double vc = d1 * d4 - d3 * d2;
            if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
                if ((d1 - d3) > 1e-24) {
                    u = d1 / (d1 - d3); v = 0.0;
                } else {
                    fallbackEdges();
                }
            } else {
                V cp = q - c;
                double d5 = dot(ab, cp), d6 = dot(ac, cp);
                if (d6 >= 0.0 && d5 <= d6) {
                    u = 0.0; v = 1.0;
                } else {
                    double vb = d5 * d2 - d1 * d6;
                    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
                        if ((d2 - d6) > 1e-24) {
                            u = 0.0; v = d2 / (d2 - d6);
                        } else {
                            fallbackEdges();
                        }
                    } else {
                        double va = d3 * d6 - d5 * d4;
                        if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
                            const double bcDenom = (d4 - d3) + (d5 - d6);
                            if (bcDenom > 1e-24) {
                                double w = (d4 - d3) / bcDenom;
                                u = 1.0 - w; v = w;
                            } else {
                                fallbackEdges();
                            }
                        } else {
                            const double sum = va + vb + vc;
                            const V bc = c - b;
                            const double cross2 = mag2(cross(ab, ac));
                            const double edgeMax2 = (std::max)({mag2(ab), mag2(ac), mag2(bc)});
                            if (cross2 <= 1e-16 * edgeMax2 * edgeMax2 || sum <= 1e-24) {
                                fallbackEdges();
                            } else {
                                double denom = 1.0 / sum;
                                u = vb * denom;
                                v = vc * denom;
                            }
                        }
                    }
                }
            }
        }
    }
    outU = u;
    outV = v;
    double w0 = 1.0 - u - v;
    V cl = a * w0 + b * u + c * v;
    return mag2(q - cl);
}

inline double aabbPointDist2(V q, V bMin, V bMax) {
    double dx = (q.x < bMin.x) ? (bMin.x - q.x) : ((q.x > bMax.x) ? (q.x - bMax.x) : 0.0);
    double dy = (q.y < bMin.y) ? (bMin.y - q.y) : ((q.y > bMax.y) ? (q.y - bMax.y) : 0.0);
    double dz = (q.z < bMin.z) ? (bMin.z - q.z) : ((q.z > bMax.z) ? (q.z - bMax.z) : 0.0);
    return dx * dx + dy * dy + dz * dz;
}

inline bool isFiniteV3(const V& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline bool isFiniteUv2(const V& v) noexcept {
    return std::isfinite(v.x) && std::isfinite(v.y);
}

// On-the-fly quad->tri iterator matching Mesh::triangles() shortest-diagonal + scale-relative degeneracy rule
// with zero heap allocation (OPT-4).
template <typename Fn>
inline void forEachMeshTri(const Mesh& mesh, Fn&& fn) {
    const int nv = mesh.num();
    for (const auto& f : mesh.faces) {
        const int a = f[0], b = f[1], c = f[2], d = f[3];
        if (a < 0 || a >= nv || b < 0 || b >= nv || c < 0 || c >= nv || d < 0 || d >= nv) continue;
        const V& pa = mesh.p[size_t(a)];
        const V& pb = mesh.p[size_t(b)];
        const V& pc = mesh.p[size_t(c)];
        const V& pd = mesh.p[size_t(d)];
        bool useBD = mag2(pb - pd) < mag2(pc - pa);
        const V nBD0 = cross(pb - pa, pd - pa);
        const V nBD1 = cross(pc - pb, pd - pb);
        const V nAC0 = cross(pb - pa, pc - pa);
        const V nAC1 = cross(pc - pa, pd - pa);
        const double dotBD = dot(nBD0, nBD1);
        const double dotAC = dot(nAC0, nAC1);
        const double minBD = (std::min)(mag2(nBD0), mag2(nBD1));
        const double minAC = (std::min)(mag2(nAC0), mag2(nAC1));
        const double rawScale2 = (std::max)({mag2(pb - pa), mag2(pc - pb), mag2(pd - pc), mag2(pa - pd)});
        const double eScale2 = (std::isfinite(rawScale2) && rawScale2 > 1e-30) ? rawScale2 : 1e-30;
        const double degThresh = (eScale2 < 1e75) ? (eScale2 * eScale2 * 1e-18) : 1e-18;
        if (useBD && ((dotBD < 0.0 && dotAC >= 0.0) || (minBD < degThresh && minAC >= degThresh && dotAC >= 0.0))) useBD = false;
        else if (!useBD && ((dotAC < 0.0 && dotBD >= 0.0) || (minAC < degThresh && minBD >= degThresh && dotBD >= 0.0))) useBD = true;
        if (useBD) {
            fn(a, b, d);
            fn(b, c, d);
        } else {
            fn(a, b, c);
            fn(a, c, d);
        }
    }
}

} // namespace detail

// -----------------------------------------------------------------------------
// 2. 4-View Orthographic Reference Projection Rig
// -----------------------------------------------------------------------------

struct OrthoViewImage {
    ImageRGBA       img{};
    vector<float>   linearRgb{}; // Pre-converted linear RGB [0..1] (3 * W * H) for fast linear filtering
    vector<uint8_t> fgEroded{};  // 1 = safe interior foreground pixel (eroded from backdrop)
    int             yMinPx = 0;
    int             yMaxPx = 0;
    double          cxPx   = 0.0;
    bool            loaded = false;

    bool load(const string& pngPath, double bgTol = 18.0, int erodePasses = 2, bool isSideView = false) {
        loaded = false;
        img = loadPngRGBA(pngPath);
        const int W = img.width, H = img.height;
        if (W <= 4 || H <= 4 || img.rgba.size() < size_t(W) * size_t(H) * 4) return false;

        auto pxRgb = [&](int x, int y) -> V {
            size_t idx = (size_t(y) * size_t(W) + size_t(x)) * 4;
            return {double(img.rgba[idx]), double(img.rgba[idx + 1]), double(img.rgba[idx + 2])};
        };
        auto pxA = [&](int x, int y) -> uint8_t {
            return img.rgba[(size_t(y) * size_t(W) + size_t(x)) * 4 + 3];
        };

        // Check genuine alpha cutout consensus across ALL 4 image borders
        int borderTrans = 0, borderTotal = 0;
        for (int x = 0; x < W; ++x) {
            borderTrans += (pxA(x, 0) < 128) + (pxA(x, H - 1) < 128);
            borderTotal += 2;
        }
        for (int y = 1; y + 1 < H; ++y) {
            borderTrans += (pxA(0, y) < 128) + (pxA(W - 1, y) < 128);
            borderTotal += 2;
        }
        bool useAlpha = (borderTotal > 0 && double(borderTrans) / double(borderTotal) > 0.35);

        const size_t nPx = size_t(W) * size_t(H);
        vector<uint8_t> fg(nPx, 0);
        if (useAlpha) {
            for (size_t i = 0; i < nPx; ++i) fg[i] = (img.rgba[i * 4 + 3] >= 128) ? 1 : 0;
        } else {
            // Robust per-channel median across all 4 borders (immune to wide skirts/capes touching corners)
            vector<double> bR, bG, bB;
            const int stepX = (std::max)(1, W / 128);
            const int stepY = (std::max)(1, H / 128);
            auto pushBorder = [&](int x, int y) {
                V c = pxRgb(x, y);
                bR.push_back(c.x); bG.push_back(c.y); bB.push_back(c.z);
            };
            for (int x = 0; x < W; x += stepX) { pushBorder(x, 1); pushBorder(x, H - 2); }
            for (int y = 0; y < H; y += stepY) { pushBorder(1, y); pushBorder(W - 2, y); }
            auto medianOf = [](vector<double>& v) -> double {
                if (v.empty()) return 238.0;
                size_t mid = v.size() / 2;
                std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(mid), v.end());
                return v[mid];
            };
            V bg{medianOf(bR), medianOf(bG), medianOf(bB)};

            const double tol2 = bgTol * bgTol * 3.0;
            vector<uint8_t> isBg(nPx, 0);
            std::queue<int> q;
            auto trySeed = [&](int x, int y) {
                int id = y * W + x;
                if (isBg[size_t(id)]) return;
                V d = pxRgb(x, y) - bg;
                if (mag2(d) <= tol2 * 1.44) {
                    isBg[size_t(id)] = 1;
                    q.push(id);
                }
            };
            for (int x = 0; x < W; ++x) { trySeed(x, 0); trySeed(x, H - 1); }
            for (int y = 0; y < H; ++y) { trySeed(0, y); trySeed(W - 1, y); }
            static constexpr int kDx[4] = {1, -1, 0, 0};
            static constexpr int kDy[4] = {0, 0, 1, -1};
            while (!q.empty()) {
                int cur = q.front(); q.pop();
                int cx = cur % W, cy = cur / W;
                for (int d = 0; d < 4; ++d) {
                    int nx = cx + kDx[d], ny = cy + kDy[d];
                    if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
                    int nid = ny * W + nx;
                    if (isBg[size_t(nid)]) continue;
                    V diff = pxRgb(nx, ny) - bg;
                    if (mag2(diff) <= tol2) {
                        isBg[size_t(nid)] = 1;
                        q.push(nid);
                    }
                }
            }
            for (size_t i = 0; i < nPx; ++i) fg[i] = isBg[i] ? 0 : 1;
        }

        // Foreground vertical bounds & robust midline cxPx
        yMinPx = H; yMaxPx = -1;
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                if (fg[size_t(y) * size_t(W) + size_t(x)]) {
                    if (y < yMinPx) yMinPx = y;
                    if (y > yMaxPx) yMaxPx = y;
                }
            }
        }
        if (yMaxPx <= yMinPx + 16) return false;

        if (isSideView) {
            // Side views (body_left/right) have asymmetric back hair/capes/bustles that can span
            // >55% of body height; anchor cxPx to the p20 narrowest rows within the head/neck +
            // lower-ankle core ([0.04..0.18 H] U [0.80..0.95 H]), falling back to p20 across [0.06..0.94 H].
            struct RowSpan { int width; double mid; };
            auto collectSpans = [&](int y0, int y1, vector<RowSpan>& out) {
                y0 = std::clamp(y0, yMinPx, yMaxPx + 1);
                y1 = std::clamp(y1, yMinPx, yMaxPx + 1);
                for (int y = y0; y < y1; ++y) {
                    int xLo = W, xHi = -1;
                    size_t row = size_t(y) * size_t(W);
                    for (int x = 0; x < W; ++x) {
                        if (fg[row + size_t(x)]) {
                            if (x < xLo) xLo = x;
                            if (x > xHi) xHi = x;
                        }
                    }
                    if (xHi > xLo + 4) {
                        out.push_back({xHi - xLo, 0.5 * double(xLo + xHi)});
                    }
                }
            };
            const double fgH = double(yMaxPx - yMinPx);
            vector<RowSpan> spans;
            spans.reserve(size_t((std::max)(1, int(fgH * 0.32))));
            collectSpans(yMinPx + int(fgH * 0.04), yMinPx + int(fgH * 0.18), spans);
            collectSpans(yMinPx + int(fgH * 0.80), yMinPx + int(fgH * 0.95), spans);
            if (spans.size() < 8) {
                spans.clear();
                collectSpans(yMinPx + int(fgH * 0.06), yMinPx + int(fgH * 0.94), spans);
            }
            if (spans.size() >= 8) {
                vector<int> ws;
                ws.reserve(spans.size());
                for (const auto& s : spans) ws.push_back(s.width);
                size_t p20 = (std::max)(size_t(1), (ws.size() * 20) / 100);
                if (p20 >= ws.size()) p20 = ws.size() - 1;
                std::nth_element(ws.begin(), ws.begin() + std::ptrdiff_t(p20), ws.end());
                int wCut = ws[p20];
                vector<double> mids;
                mids.reserve(spans.size());
                for (const auto& s : spans) {
                    if (s.width <= wCut) mids.push_back(s.mid);
                }
                if (!mids.empty()) {
                    size_t midIdx = mids.size() / 2;
                    std::nth_element(mids.begin(), mids.begin() + std::ptrdiff_t(midIdx), mids.end());
                    cxPx = mids[midIdx];
                } else {
                    cxPx = 0.5 * double(W);
                }
            } else {
                cxPx = 0.5 * double(W);
            }
        } else {
            int c0 = yMinPx + int(double(yMaxPx - yMinPx) * 0.25);
            int c1 = yMinPx + int(double(yMaxPx - yMinPx) * 0.90);
            vector<int> cxs;
            cxs.reserve(size_t((std::max)(1, c1 - c0)) * 32);
            for (int y = c0; y < c1; ++y) {
                for (int x = 0; x < W; ++x) {
                    if (fg[size_t(y) * size_t(W) + size_t(x)]) cxs.push_back(x);
                }
            }
            if (!cxs.empty()) {
                std::nth_element(cxs.begin(), cxs.begin() + std::ptrdiff_t(cxs.size() / 2), cxs.end());
                cxPx = double(cxs[cxs.size() / 2]);
            } else {
                cxPx = 0.5 * double(W);
            }
        }

        // Pre-convert sRGB bytes -> linear floats once on load (faster & gamma-accurate bilinear filtering)
        float srgbLut[256];
        for (int i = 0; i < 256; ++i) {
            srgbLut[i] = static_cast<float>(detail::srgbToLinear(double(i) / 255.0));
        }
        linearRgb.resize(nPx * 3);
        for (size_t i = 0; i < nPx; ++i) {
            linearRgb[i * 3 + 0] = srgbLut[img.rgba[i * 4 + 0]];
            linearRgb[i * 3 + 1] = srgbLut[img.rgba[i * 4 + 1]];
            linearRgb[i * 3 + 2] = srgbLut[img.rgba[i * 4 + 2]];
        }

        // Erode foreground mask so backdrop anti-aliasing halos never project onto garment rims
        fgEroded = fg;
        vector<uint8_t> tmp(nPx, 0);
        for (int p = 0; p < erodePasses; ++p) {
            std::fill(tmp.begin(), tmp.end(), uint8_t(0));
            for (int y = 1; y + 1 < H; ++y) {
                size_t row = size_t(y) * size_t(W);
                for (int x = 1; x + 1 < W; ++x) {
                    size_t i = row + size_t(x);
                    if (fgEroded[i] && fgEroded[i - 1] && fgEroded[i + 1] &&
                        fgEroded[i - size_t(W)] && fgEroded[i + size_t(W)]) {
                        tmp[i] = 1;
                    }
                }
            }
            fgEroded.swap(tmp);
        }
        loaded = true;
        return true;
    }

    // Gamma-accurate bilinear sample in linear RGB returning true if inside eroded foreground
    bool sampleBilinearLinear(double fx, double fy, V& outLinRgb) const {
        if (!loaded || linearRgb.size() < size_t(img.width) * size_t(img.height) * 3) return false;
        if (!std::isfinite(fx) || !std::isfinite(fy)) return false;
        if (fx < 0.0 || fy < 0.0 || fx >= double(img.width - 1) || fy >= double(img.height - 1)) return false;
        int ix = int(std::floor(fx));
        int iy = int(std::floor(fy));
        if (ix < 0 || ix + 1 >= img.width || iy < 0 || iy + 1 >= img.height) return false;
        const size_t W = size_t(img.width);
        size_t i00 = size_t(iy) * W + size_t(ix);
        size_t i10 = i00 + 1;
        size_t i01 = i00 + W;
        size_t i11 = i01 + 1;
        if (!fgEroded[i00] || !fgEroded[i10] || !fgEroded[i01] || !fgEroded[i11]) return false;
        double tx = fx - double(ix);
        double ty = fy - double(iy);
        auto getL = [&](size_t idx) -> V {
            return {double(linearRgb[idx * 3 + 0]), double(linearRgb[idx * 3 + 1]), double(linearRgb[idx * 3 + 2])};
        };
        V c0 = mix(getL(i00), getL(i10), tx);
        V c1 = mix(getL(i01), getL(i11), tx);
        outLinRgb = mix(c0, c1, ty);
        return true;
    }

    // Bilinear sample returning sRGB [0..1] (filtered in linear light)
    bool sampleBilinear(double fx, double fy, V& outSrgb) const {
        V lin{};
        if (!sampleBilinearLinear(fx, fy, lin)) return false;
        outSrgb = detail::linearToSrgb3(lin);
        return true;
    }
};

// Optional predicate returning true when a sampled reference sRGB [0..1] should be rejected
// (e.g., rejecting pastel hair pixels from projecting onto the back of a dark blouse!).
using SampleRejectFn = std::function<bool(V worldPosMm, V sampledSrgb)>;

struct OrthoProjectionRig {
    OrthoViewImage front{};
    OrthoViewImage back{};
    OrthoViewImage left{};   // Character +X side viewed from +X (world +Z faces image LEFT in right-handed glTF/VRM)
    OrthoViewImage right{};  // Character -X side viewed from -X (world +Z faces image RIGHT in right-handed glTF/VRM)

    double worldMinY = 0.0;
    double worldMaxY = 1650.0;
    double worldCx   = 0.0;
    double worldCz   = 0.0;
    // Right-handed glTF 2.0 / VRM 1.0 & verify_avatar.mjs convention:
    //   body_front (yaw=0, cam at +Z): camera right = +X -> character anatomical left (+X) is on IMAGE RIGHT (+horiz)
    //   body_back  (yaw=180, cam at -Z): camera right = -X -> character anatomical left (+X) is on IMAGE LEFT (-horiz)
    //   body_left  (yaw=+90, cam at +X): camera right = -Z -> character front (+Z) is on IMAGE LEFT (-horiz)
    //   body_right (yaw=-90, cam at -X): camera right = +Z -> character front (+Z) is on IMAGE RIGHT (+horiz)
    bool   frontLeftIsPosX = true;     // true => +X (character left) maps to +horiz (image right) in body_front!
    bool   leftViewFrontIsLeft = true; // true => +Z (character front) maps to -horiz (image left) in body_left!
    bool   useImageCenterCx = false;   // Set true when views are camera-centered ortho renders (e.g. verify_avatar.mjs)
    double delightStrength = 0.22;     // Gentle shadow-lift / highlight-compress de-lighting [0..0.5]
    SampleRejectFn rejectSample{};     // Optional occluder/hair color filter (receives sRGB [0..1])

    void setWorldBounds(double minYMm, double maxYMm, double cxMm = 0.0, double czMm = 0.0) {
        const double safeMinY = std::isfinite(minYMm) ? minYMm : 0.0;
        const double safeMaxY = std::isfinite(maxYMm) ? maxYMm : (safeMinY + 1650.0);
        worldMinY = safeMinY;
        worldMaxY = (std::max)(safeMinY + 10.0, safeMaxY);
        worldCx   = std::isfinite(cxMm) ? cxMm : 0.0;
        worldCz   = std::isfinite(czMm) ? czMm : 0.0;
    }

    int loadViewsDir(const string& viewsDir, const string& prefix = "body_", double bgTol = 18.0) {
        int count = 0;
        auto tryLoad = [&](OrthoViewImage& dst, const string& fname, bool isSide) {
            try {
                if (dst.load(viewsDir + "/" + prefix + fname + ".png", bgTol, 2, isSide)) ++count;
            } catch (...) {}
        };
        tryLoad(front, "front", false);
        tryLoad(back,  "back",  false);
        tryLoad(left,  "left",  true);
        tryLoad(right, "right", true);
        return count;
    }

    // Linear-RGB 4-view projection sample (avoids redundant sRGB <-> linear conversions in raster loops)
    V sampleProjectedLinear(
        V worldPosMm, V worldNormal, V fallbackLinRgb, double* outConfidence = nullptr,
        double frontW = 1.0, double backW = 1.0, double sideW = 1.0
    ) const {
        if (!detail::isFiniteV3(worldPosMm) || !std::isfinite(worldMinY) || !std::isfinite(worldMaxY) ||
            !std::isfinite(worldCx) || !std::isfinite(worldCz)) {
            if (outConfidence) *outConfidence = 0.0;
            return fallbackLinRgb;
        }
        const double rawSpanY = worldMaxY - worldMinY;
        const double worldH = (std::isfinite(rawSpanY) && rawSpanY > 1.0) ? rawSpanY : 1.0;
        const double yNormFromTop = sat((worldMaxY - worldPosMm.y) / worldH);
        const V n = (detail::isFiniteV3(worldNormal) && mag2(worldNormal) > 1e-12) ? unit(worldNormal) : V{0.0, 0.0, 1.0};

        V accLin{};
        double wSum = 0.0;

        auto evalView = [&](const OrthoViewImage& vw, double horizMm, double viewDot, double viewMul) {
            if (!vw.loaded || !std::isfinite(viewMul) || viewMul <= 1e-4 ||
                !std::isfinite(viewDot) || viewDot <= 0.02 || !std::isfinite(horizMm)) return;
            double pxH = double((std::max)(1, vw.yMaxPx - vw.yMinPx));
            double pxPerMm = pxH / worldH;
            double fy = double(vw.yMinPx) + yNormFromTop * pxH;
            double baseCx = useImageCenterCx ? (0.5 * double(vw.img.width)) : vw.cxPx;
            double fx = baseCx + horizMm * pxPerMm;
            V linRgb{};
            if (!vw.sampleBilinearLinear(fx, fy, linRgb)) return;
            if (rejectSample && rejectSample(worldPosMm, detail::linearToSrgb3(linRgb))) return;
            double vd = sat(viewDot);
            double fade = detail::smooth(0.02, 0.22, vd);
            double w = fade * (vd * vd * std::sqrt(vd)) * viewMul;
            if (!std::isfinite(w) || w <= 1e-8) return;
            accLin += linRgb * w;
            wSum += w;
        };

        // Right-handed projection: frontLeftIsPosX=true maps +X -> +horiz (image right) in front, -horiz in back
        double fSign = frontLeftIsPosX ? 1.0 : -1.0;
        evalView(front, (worldPosMm.x - worldCx) * fSign, n.z, frontW);
        evalView(back,  (worldPosMm.x - worldCx) * (-fSign), -n.z, backW);
        // Left view (+X camera): character +Z faces image left (-horiz) when leftViewFrontIsLeft=true
        double lSign = leftViewFrontIsLeft ? -1.0 : 1.0;
        evalView(left,  (worldPosMm.z - worldCz) * lSign, n.x, sideW);
        evalView(right, (worldPosMm.z - worldCz) * (-lSign), -n.x, sideW);

        if (outConfidence) *outConfidence = sat(wSum);
        if (wSum <= 1e-6) return fallbackLinRgb;

        V resLin = accLin * (1.0 / wSum);
        // Gentle linear-space Rec.709 de-lighting: clamp delightStrength to [0.0, 1.5] so targetLum never extrapolates past kHiLin
        const double safeDelight = std::isfinite(delightStrength) ? std::clamp(delightStrength, 0.0, 1.5) : 0.0;
        if (safeDelight > 1e-4) {
            static const double kHiLin = detail::srgbToLinear(0.92);
            static const double kLoLin = detail::srgbToLinear(0.14);
            static const double kLoTgt = detail::srgbToLinear(0.155);
            double lum = 0.2126 * resLin.x + 0.7152 * resLin.y + 0.0722 * resLin.z;
            double targetLum = lum;
            if (lum > kHiLin) {
                targetLum = mix(lum, kHiLin, sat(safeDelight * 0.65));
            } else if (lum < kLoLin && lum > 1e-6) {
                targetLum = mix(lum, kLoTgt, sat(safeDelight * 0.55));
            }
            double scale = (lum > 1e-6) ? (targetLum / lum) : 1.0;
            resLin = {sat(resLin.x * scale), sat(resLin.y * scale), sat(resLin.z * scale)};
        }
        return resLin;
    }

    V sampleProjectedRgb(
        V worldPosMm, V worldNormal, V fallbackRgb, double* outConfidence = nullptr,
        double frontW = 1.0, double backW = 1.0, double sideW = 1.0
    ) const {
        double conf = 0.0;
        V resLin = sampleProjectedLinear(
            worldPosMm, worldNormal, V{}, &conf, frontW, backW, sideW
        );
        if (outConfidence) *outConfidence = conf;
        if (conf <= 1e-6) return fallbackRgb;
        return detail::linearToSrgb3(resLin);
    }
};

// -----------------------------------------------------------------------------
// 3. Synchronized 5-Map Atlas Canvas + Barycentric Mesh Projection Rasterizer
// -----------------------------------------------------------------------------

struct GarmentBakeStyle {
    V      fallbackRgb      = {0.35, 0.36, 0.40}; // Used where reference views are occluded/rejected
    V      shadeTintRgb     = {0.72, 0.72, 0.80}; // Cool-shifted MToon shade multiplier
    double projectBlend     = 0.92;               // Blend between projected view RGB and fallbackRgb
    double minBaseSrgb      = 0.115;              // Filmic dark-cloth floor (~sRGB 29/255, prevents ACES black crush!)
    double baseRoughness    = 0.82;               // Cloth default 0.78-0.90; leather 0.26-0.38; metal 0.18-0.30
    double baseMetallic     = 0.0;                // 0.0 cloth/skin; 0.85-0.96 metal hardware
    double baseAo           = 0.96;
    double outlineMaskVal   = 1.0;                // 1.0 normal garment silhouette, 0.0 masked interior/cards
    double weaveStrength    = 0.14;               // Subtle fabric micro-weave tangent-space normal relief [0..0.4]
    double weaveFreqPx      = 0.55;               // Weave frequency in texels^-1 (0.4..1.0)
    double weaveRoughAmp    = 0.04;               // Subtle roughness micro-variation
    int    weaveSeed        = 101;
    double frontViewWeight  = 1.0;                // Set 0.0 on inner linings or rear-only panels
    double backViewWeight   = 1.0;                // Set 0.0 when long back hair occludes back torso
    double sideViewWeight   = 1.0;                // Set 0.0 on upper torso in T-pose (avoids hand/arm ghosting!)
};

struct AtlasCanvas {
    int             width  = 0;
    int             height = 0;
    vector<uint8_t> baseColor{};   // RGBA8 (sRGB)
    vector<uint8_t> shadeColor{};  // RGBA8 (sRGB)
    vector<uint8_t> normalMap{};   // RGBA8 (Linear tangent-space matching MikkTSpace/glTF top-left UV: +X=+u right, +Y=+v down, +Z=out)
    vector<uint8_t> ormMap{};      // RGBA8 (Linear R=AO, G=Roughness, B=Metallic)
    vector<uint8_t> outlineMask{}; // RGBA8 (Linear green channel read by VRM 1.0 MToon)
    vector<uint8_t> coverage{};    // 1 = painted by rasterizer
    vector<int32_t> ownerId{};     // meshId owning each texel (-1 = empty)

    inline bool isValid() const {
        if (width <= 0 || height <= 0) return false;
        const size_t n = size_t(width) * size_t(height);
        const size_t n4 = n * 4;
        return baseColor.size() == n4
            && shadeColor.size() == n4
            && normalMap.size() == n4
            && ormMap.size() == n4
            && outlineMask.size() == n4
            && coverage.size() == n
            && ownerId.size() == n;
    }

    void init(int w, int h, V clearBaseRgb = {0.22, 0.22, 0.24}, V clearShadeRgb = {0.16, 0.16, 0.19}) {
        if (w <= 0 || h <= 0) {
            width = 0;
            height = 0;
            baseColor.clear();
            shadeColor.clear();
            normalMap.clear();
            ormMap.clear();
            outlineMask.clear();
            coverage.clear();
            ownerId.clear();
            return;
        }
        width  = std::clamp(w, 64, 4096);
        height = std::clamp(h, 64, 4096);
        const size_t n = size_t(width) * size_t(height);

        uint8_t br = detail::toU8(clearBaseRgb.x), bg = detail::toU8(clearBaseRgb.y), bb = detail::toU8(clearBaseRgb.z);
        uint8_t sr = detail::toU8(clearShadeRgb.x), sg = detail::toU8(clearShadeRgb.y), sb = detail::toU8(clearShadeRgb.z);
        detail::fillRgbaPacked(baseColor,   n, br,  bg,  bb,  255);
        detail::fillRgbaPacked(shadeColor,  n, sr,  sg,  sb,  255);
        detail::fillRgbaPacked(normalMap,   n, 128, 128, 255, 255);
        detail::fillRgbaPacked(ormMap,      n, 245, 210, 0,   255);
        detail::fillRgbaPacked(outlineMask, n, 255, 255, 255, 255);
        coverage.assign(n, 0);
        ownerId.assign(n, -1);
    }

    inline bool inBounds(int x, int y) const {
        return isValid() && x >= 0 && x < width && y >= 0 && y < height;
    }

    inline bool allowStampPixel(size_t p, int targetMeshId, bool clipToCoverage) const {
        if (clipToCoverage && (!coverage[p])) return false;
        if (targetMeshId >= 0 && ownerId[p] != targetMeshId) return false;
        return true;
    }

    inline void writePixel(int x, int y, V baseRgb, V shadeRgb, V nrmTs, double ao, double rough, double metal, double om, int meshId = -2) {
        if (!inBounds(x, y)) return;
        size_t p = size_t(y) * size_t(width) + size_t(x);
        size_t i = p * 4;
        V n = (mag2(nrmTs) > 1e-12) ? unit(nrmTs) : V{0.0, 0.0, 1.0};
        baseColor[i + 0]   = detail::toU8(baseRgb.x);
        baseColor[i + 1]   = detail::toU8(baseRgb.y);
        baseColor[i + 2]   = detail::toU8(baseRgb.z);
        baseColor[i + 3]   = 255;
        shadeColor[i + 0]  = detail::toU8(shadeRgb.x);
        shadeColor[i + 1]  = detail::toU8(shadeRgb.y);
        shadeColor[i + 2]  = detail::toU8(shadeRgb.z);
        shadeColor[i + 3]  = 255;
        normalMap[i + 0]   = detail::toU8(n.x * 0.5 + 0.5);
        normalMap[i + 1]   = detail::toU8(n.y * 0.5 + 0.5);
        normalMap[i + 2]   = detail::toU8(n.z * 0.5 + 0.5);
        normalMap[i + 3]   = 255;
        ormMap[i + 0]      = detail::toU8(ao);
        ormMap[i + 1]      = detail::toU8(rough);
        ormMap[i + 2]      = detail::toU8(metal);
        ormMap[i + 3]      = 255;
        uint8_t omU = detail::toU8(om);
        outlineMask[i + 0] = omU;
        outlineMask[i + 1] = omU;
        outlineMask[i + 2] = omU;
        outlineMask[i + 3] = 255;
        if (meshId >= 0) {
            coverage[p] = 1;
            ownerId[p]  = meshId;
        }
    }

    // Blend a crisp synchronized motif stroke over an existing canvas texel (in linear RGB!)
    inline void blendDetail(int x, int y, double alpha, V colRgb, V shadeTint,
                            double dNx, double dNy, double aoMul = 1.0,
                            double roughOverride = -1.0, double metalOverride = -1.0,
                            bool replaceNormal = false, bool darkenOnly = false,
                            int targetMeshId = -2, bool clipToCoverage = false) {
        if (!inBounds(x, y) || !std::isfinite(alpha) || alpha <= 1e-4) return;
        if (!std::isfinite(dNx)) dNx = 0.0;
        if (!std::isfinite(dNy)) dNy = 0.0;
        size_t p = size_t(y) * size_t(width) + size_t(x);
        if (!allowStampPixel(p, targetMeshId, clipToCoverage)) return;
        double a = sat(alpha);
        size_t i = p * 4;
        V curB{double(baseColor[i + 0]) / 255.0, double(baseColor[i + 1]) / 255.0, double(baseColor[i + 2]) / 255.0};
        V curS{double(shadeColor[i + 0]) / 255.0, double(shadeColor[i + 1]) / 255.0, double(shadeColor[i + 2]) / 255.0};

        V outB{}, outS{};
        if (darkenOnly) {
            // Multiplicative contact shadow darkening (never casts colored halos on dark/contrasting fabric)
            double darkFactor = std::clamp(mix(1.0, sat(colRgb.x), a), 0.15, 1.0);
            V curBLin = detail::srgbToLinear3(curB);
            V curSLin = detail::srgbToLinear3(curS);
            outB = detail::linearToSrgb3(curBLin * darkFactor);
            outS = detail::linearToSrgb3(curSLin * darkFactor);
        } else {
            V dstS = detail::applyShadeTint(colRgb, shadeTint);
            V outBLin = mix(detail::srgbToLinear3(curB), detail::srgbToLinear3(colRgb), a);
            V outSLin = mix(detail::srgbToLinear3(curS), detail::srgbToLinear3(dstS),   a);
            outB = detail::linearToSrgb3(outBLin);
            outS = detail::linearToSrgb3(outSLin);
        }
        baseColor[i + 0]  = detail::toU8(outB.x);
        baseColor[i + 1]  = detail::toU8(outB.y);
        baseColor[i + 2]  = detail::toU8(outB.z);
        shadeColor[i + 0] = detail::toU8(outS.x);
        shadeColor[i + 1] = detail::toU8(outS.y);
        shadeColor[i + 2] = detail::toU8(outS.z);

        // Tangent-space normal update: replace/blend for opaque buttons/emblems, bounded additive for stitches
        if (replaceNormal) {
            double cnx = (double(normalMap[i + 0]) / 255.0) * 2.0 - 1.0;
            double cny = (double(normalMap[i + 1]) / 255.0) * 2.0 - 1.0;
            double cnz = (std::max)(0.25, (double(normalMap[i + 2]) / 255.0) * 2.0 - 1.0);
            double tnx = std::clamp(dNx, -0.88, 0.88);
            double tny = std::clamp(dNy, -0.88, 0.88);
            double tnz = std::sqrt((std::max)(0.12, 1.0 - tnx * tnx - tny * tny));
            V nn = unit({mix(cnx, tnx, a), mix(cny, tny, a), mix(cnz, tnz, a)});
            normalMap[i + 0] = detail::toU8(nn.x * 0.5 + 0.5);
            normalMap[i + 1] = detail::toU8(nn.y * 0.5 + 0.5);
            normalMap[i + 2] = detail::toU8(nn.z * 0.5 + 0.5);
        } else if (std::abs(dNx) > 1e-4 || std::abs(dNy) > 1e-4) {
            double cnx = (double(normalMap[i + 0]) / 255.0) * 2.0 - 1.0;
            double cny = (double(normalMap[i + 1]) / 255.0) * 2.0 - 1.0;
            double cnz = (double(normalMap[i + 2]) / 255.0) * 2.0 - 1.0;
            double nx = std::clamp(cnx + dNx * a, -0.88, 0.88);
            double ny = std::clamp(cny + dNy * a, -0.88, 0.88);
            V nn = unit({nx, ny, (std::max)(0.25, cnz)});
            normalMap[i + 0] = detail::toU8(nn.x * 0.5 + 0.5);
            normalMap[i + 1] = detail::toU8(nn.y * 0.5 + 0.5);
            normalMap[i + 2] = detail::toU8(nn.z * 0.5 + 0.5);
        }
        if (std::isfinite(aoMul) && aoMul < 0.999) {
            double curAo = double(ormMap[i + 0]) / 255.0;
            ormMap[i + 0] = detail::toU8(curAo * mix(1.0, sat(aoMul), a));
        }
        if (std::isfinite(roughOverride) && roughOverride >= 0.0) {
            double curR = double(ormMap[i + 1]) / 255.0;
            ormMap[i + 1] = detail::toU8(mix(curR, sat(roughOverride), a));
        }
        if (std::isfinite(metalOverride) && metalOverride >= 0.0) {
            double curM = double(ormMap[i + 2]) / 255.0;
            ormMap[i + 2] = detail::toU8(mix(curM, sat(metalOverride), a));
        }
    }
};

using UvHit = std::pair<double, double>;

// Reusable 3D uniform spatial grid cache for fast, lock-free repeated 3D->UV queries on a Mesh
// (triangulates once in build(), accelerates both nearestUv and seam-aware allNearbyUvs via
// Chebyshev shell expansion + cell/triangle AABB lower-bound pruning).
struct SurfaceUvLookup {
    using UvHit = avatar::tex_bake::UvHit;

    struct TriRec {
        V a, b, c;
        V uva, uvb, uvc;
        V bMin, bMax;
    };

    vector<TriRec> tris{};
    vector<int>    cellOffsets{};
    vector<int>    cellTris{};
    int            gridN = 0;
    V              gMin{}, gMax{};
    V              cellSize{1.0, 1.0, 1.0};
    V              invCell{1.0, 1.0, 1.0};
    double         maxSpan = 0.0;
    double         maxAbsCoord = 1.0;

    bool isValid() const noexcept {
        return !tris.empty() && gridN > 0 &&
               std::isfinite(invCell.x) && std::isfinite(invCell.y) && std::isfinite(invCell.z) &&
               cellOffsets.size() == size_t(gridN) * size_t(gridN) * size_t(gridN) + 1;
    }

    bool build(const Mesh& m) {
        tris.clear();
        cellOffsets.clear();
        cellTris.clear();
        gridN = 0;
        maxSpan = 0.0;
        maxAbsCoord = 1.0;

        const int nv = m.num();
        if (nv <= 0 || m.uv.size() != size_t(nv)) return false;
        auto rawTris = m.triangles();
        if (rawTris.empty()) return false;

        auto isFinV = [](const V& v) noexcept {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        };

        tris.reserve(rawTris.size());
        V lo{std::numeric_limits<double>::infinity(),
             std::numeric_limits<double>::infinity(),
             std::numeric_limits<double>::infinity()};
        V hi{-std::numeric_limits<double>::infinity(),
             -std::numeric_limits<double>::infinity(),
             -std::numeric_limits<double>::infinity()};

        for (auto [ia, ib, ic] : rawTris) {
            if (ia < 0 || ia >= nv || ib < 0 || ib >= nv || ic < 0 || ic >= nv) continue;
            const V& a = m.p[size_t(ia)];
            const V& b = m.p[size_t(ib)];
            const V& c = m.p[size_t(ic)];
            if (!isFinV(a) || !isFinV(b) || !isFinV(c)) continue;
            const V& uva = m.uv[size_t(ia)];
            const V& uvb = m.uv[size_t(ib)];
            const V& uvc = m.uv[size_t(ic)];
            if (!std::isfinite(uva.x) || !std::isfinite(uva.y) ||
                !std::isfinite(uvb.x) || !std::isfinite(uvb.y) ||
                !std::isfinite(uvc.x) || !std::isfinite(uvc.y)) continue;

            TriRec tr;
            tr.a = a; tr.b = b; tr.c = c;
            tr.uva = uva; tr.uvb = uvb; tr.uvc = uvc;
            tr.bMin = {(std::min)({a.x, b.x, c.x}), (std::min)({a.y, b.y, c.y}), (std::min)({a.z, b.z, c.z})};
            tr.bMax = {(std::max)({a.x, b.x, c.x}), (std::max)({a.y, b.y, c.y}), (std::max)({a.z, b.z, c.z})};
            lo.x = (std::min)(lo.x, tr.bMin.x); hi.x = (std::max)(hi.x, tr.bMax.x);
            lo.y = (std::min)(lo.y, tr.bMin.y); hi.y = (std::max)(hi.y, tr.bMax.y);
            lo.z = (std::min)(lo.z, tr.bMin.z); hi.z = (std::max)(hi.z, tr.bMax.z);
            tris.push_back(tr);
        }
        if (tris.empty()) return false;

        const double spanX = hi.x - lo.x;
        const double spanY = hi.y - lo.y;
        const double spanZ = hi.z - lo.z;
        if (!std::isfinite(spanX) || !std::isfinite(spanY) || !std::isfinite(spanZ)) {
            tris.clear();
            return false;
        }
        const double maxAbs = (std::max)({
            std::abs(lo.x), std::abs(hi.x),
            std::abs(lo.y), std::abs(hi.y),
            std::abs(lo.z), std::abs(hi.z),
            1.0
        });
        maxAbsCoord = maxAbs;
        const double padX = (std::max)({1e-3, spanX * 1e-4, maxAbs * 1e-11});
        const double padY = (std::max)({1e-3, spanY * 1e-4, maxAbs * 1e-11});
        const double padZ = (std::max)({1e-3, spanZ * 1e-4, maxAbs * 1e-11});
        gMin = lo - V{padX, padY, padZ};
        gMax = hi + V{padX, padY, padZ};
        const double gSpanX = gMax.x - gMin.x;
        const double gSpanY = gMax.y - gMin.y;
        const double gSpanZ = gMax.z - gMin.z;
        if (!std::isfinite(gSpanX) || !std::isfinite(gSpanY) || !std::isfinite(gSpanZ) ||
            !(gSpanX > 0.0) || !(gSpanY > 0.0) || !(gSpanZ > 0.0)) {
            tris.clear();
            return false;
        }
        maxSpan = (std::max)({gSpanX, gSpanY, gSpanZ});

        gridN = std::clamp(int(std::round(std::cbrt(double(tris.size()) * 2.0))), 8, 32);
        const int G = gridN;
        cellSize = {
            gSpanX / double(G),
            gSpanY / double(G),
            gSpanZ / double(G)
        };
        invCell = {
            double(G) / gSpanX,
            double(G) / gSpanY,
            double(G) / gSpanZ
        };
        if (!std::isfinite(invCell.x) || !std::isfinite(invCell.y) || !std::isfinite(invCell.z) ||
            !std::isfinite(cellSize.x) || !std::isfinite(cellSize.y) || !std::isfinite(cellSize.z)) {
            tris.clear();
            gridN = 0;
            return false;
        }

        auto clampCell = [G](double val, double minV, double invC) noexcept -> int {
            double t = (val - minV) * invC;
            if (std::isnan(t) || t <= 0.0) return 0;
            if (t >= double(G)) return G - 1;
            return int(std::floor(t));
        };

        const size_t nCells = size_t(G) * size_t(G) * size_t(G);
        cellOffsets.assign(nCells + 1, 0);
        for (const auto& tr : tris) {
            const int ix0 = clampCell(tr.bMin.x, gMin.x, invCell.x);
            const int ix1 = clampCell(tr.bMax.x, gMin.x, invCell.x);
            const int iy0 = clampCell(tr.bMin.y, gMin.y, invCell.y);
            const int iy1 = clampCell(tr.bMax.y, gMin.y, invCell.y);
            const int iz0 = clampCell(tr.bMin.z, gMin.z, invCell.z);
            const int iz1 = clampCell(tr.bMax.z, gMin.z, invCell.z);
            for (int iz = iz0; iz <= iz1; ++iz) {
                for (int iy = iy0; iy <= iy1; ++iy) {
                    const size_t row = (size_t(iz) * size_t(G) + size_t(iy)) * size_t(G);
                    for (int ix = ix0; ix <= ix1; ++ix) {
                        cellOffsets[row + size_t(ix) + 1]++;
                    }
                }
            }
        }
        for (size_t c = 1; c <= nCells; ++c) cellOffsets[c] += cellOffsets[c - 1];
        cellTris.resize(size_t(cellOffsets[nCells]));
        vector<int> writePos(cellOffsets.begin(), cellOffsets.begin() + std::ptrdiff_t(nCells));
        for (int ti = 0; ti < int(tris.size()); ++ti) {
            const auto& tr = tris[size_t(ti)];
            const int ix0 = clampCell(tr.bMin.x, gMin.x, invCell.x);
            const int ix1 = clampCell(tr.bMax.x, gMin.x, invCell.x);
            const int iy0 = clampCell(tr.bMin.y, gMin.y, invCell.y);
            const int iy1 = clampCell(tr.bMax.y, gMin.y, invCell.y);
            const int iz0 = clampCell(tr.bMin.z, gMin.z, invCell.z);
            const int iz1 = clampCell(tr.bMax.z, gMin.z, invCell.z);
            for (int iz = iz0; iz <= iz1; ++iz) {
                for (int iy = iy0; iy <= iy1; ++iy) {
                    const size_t row = (size_t(iz) * size_t(G) + size_t(iy)) * size_t(G);
                    for (int ix = ix0; ix <= ix1; ++ix) {
                        cellTris[size_t(writePos[row + size_t(ix)]++)] = ti;
                    }
                }
            }
        }
        return true;
    }

    bool nearestUv(
        const V& worldPos,
        double   maxDistMm,
        double&  outU,
        double&  outV,
        double*  outDistMm = nullptr
    ) const {
        if (!isValid()) return false;
        if (!std::isfinite(worldPos.x) || !std::isfinite(worldPos.y) || !std::isfinite(worldPos.z)) return false;
        if (std::isnan(maxDistMm) || maxDistMm < 0.0) return false;

        const double limitD2 = std::isfinite(maxDistMm)
            ? (maxDistMm * maxDistMm)
            : std::numeric_limits<double>::infinity();
        if (detail::aabbPointDist2(worldPos, gMin, gMax) > limitD2 * (1.0 + 1e-12) + 1e-18) return false;

        const int G = gridN;
        const double qMaxAbs = (std::max)({
            maxAbsCoord,
            std::abs(worldPos.x), std::abs(worldPos.y), std::abs(worldPos.z)
        });
        const double cellPad = (std::max)({1e-9, 1e-9 * maxSpan, qMaxAbs * 4e-11});
        auto clampCell = [G](double val, double minV, double invC) noexcept -> int {
            double t = (val - minV) * invC;
            if (std::isnan(t) || t <= 0.0) return 0;
            if (t >= double(G)) return G - 1;
            return int(std::floor(t));
        };

        const int cx = clampCell(worldPos.x, gMin.x, invCell.x);
        const int cy = clampCell(worldPos.y, gMin.y, invCell.y);
        const int cz = clampCell(worldPos.z, gMin.z, invCell.z);

        const double baseDx = (worldPos.x < gMin.x) ? (gMin.x - worldPos.x) : ((worldPos.x > gMax.x) ? (worldPos.x - gMax.x) : 0.0);
        const double baseDy = (worldPos.y < gMin.y) ? (gMin.y - worldPos.y) : ((worldPos.y > gMax.y) ? (worldPos.y - gMax.y) : 0.0);
        const double baseDz = (worldPos.z < gMin.z) ? (gMin.z - worldPos.z) : ((worldPos.z > gMax.z) ? (worldPos.z - gMax.z) : 0.0);
        const double baseDx2 = baseDx * baseDx, baseDy2 = baseDy * baseDy, baseDz2 = baseDz * baseDz;

        double bestD2 = std::numeric_limits<double>::infinity();
        int    bestTi = (std::numeric_limits<int>::max)();
        double bestU = 0.0, bestV = 0.0;
        bool   found = false;

        auto visitCell = [&](int ix, int iy, int iz) {
            const size_t ci = (size_t(iz) * size_t(G) + size_t(iy)) * size_t(G) + size_t(ix);
            const int cBegin = cellOffsets[ci];
            const int cEnd   = cellOffsets[ci + 1];
            if (cBegin >= cEnd) return;

            const double curBoundD2 = found ? (std::min)(bestD2, limitD2) : limitD2;
            if (std::isfinite(curBoundD2)) {
                const V cMin{
                    gMin.x + double(ix) * cellSize.x - cellPad,
                    gMin.y + double(iy) * cellSize.y - cellPad,
                    gMin.z + double(iz) * cellSize.z - cellPad
                };
                const V cMax{
                    gMin.x + double(ix + 1) * cellSize.x + cellPad,
                    gMin.y + double(iy + 1) * cellSize.y + cellPad,
                    gMin.z + double(iz + 1) * cellSize.z + cellPad
                };
                if (detail::aabbPointDist2(worldPos, cMin, cMax) > curBoundD2 * (1.0 + 1e-12) + 1e-18) return;
            }

            for (int k = cBegin; k < cEnd; ++k) {
                const int ti = cellTris[size_t(k)];
                const TriRec& tr = tris[size_t(ti)];
                const double boxD2 = detail::aabbPointDist2(worldPos, tr.bMin, tr.bMax);
                if (boxD2 > limitD2) continue;
                if (found && (boxD2 > bestD2 || (boxD2 == bestD2 && ti >= bestTi))) continue;

                double u = 0.0, v = 0.0;
                const double d2c = detail::closestPointOnTriBary(worldPos, tr.a, tr.b, tr.c, u, v);
                if (d2c <= limitD2 && (!found || d2c < bestD2 || (d2c == bestD2 && ti < bestTi))) {
                    bestD2 = d2c;
                    bestTi = ti;
                    const double w0 = 1.0 - u - v;
                    const V uv = tr.uva * w0 + tr.uvb * u + tr.uvc * v;
                    bestU = uv.x;
                    bestV = uv.y;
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

            double outsideMinD2 = std::numeric_limits<double>::infinity();
            if (x0 > 0) {
                const double d = (std::max)(0.0, worldPos.x - (gMin.x + double(x0) * cellSize.x + cellPad));
                outsideMinD2 = (std::min)(outsideMinD2, d * d + baseDy2 + baseDz2);
            }
            if (x1 < G - 1) {
                const double d = (std::max)(0.0, (gMin.x + double(x1 + 1) * cellSize.x - cellPad) - worldPos.x);
                outsideMinD2 = (std::min)(outsideMinD2, d * d + baseDy2 + baseDz2);
            }
            if (y0 > 0) {
                const double d = (std::max)(0.0, worldPos.y - (gMin.y + double(y0) * cellSize.y + cellPad));
                outsideMinD2 = (std::min)(outsideMinD2, baseDx2 + d * d + baseDz2);
            }
            if (y1 < G - 1) {
                const double d = (std::max)(0.0, (gMin.y + double(y1 + 1) * cellSize.y - cellPad) - worldPos.y);
                outsideMinD2 = (std::min)(outsideMinD2, baseDx2 + d * d + baseDz2);
            }
            if (z0 > 0) {
                const double d = (std::max)(0.0, worldPos.z - (gMin.z + double(z0) * cellSize.z + cellPad));
                outsideMinD2 = (std::min)(outsideMinD2, baseDx2 + baseDy2 + d * d);
            }
            if (z1 < G - 1) {
                const double d = (std::max)(0.0, (gMin.z + double(z1 + 1) * cellSize.z - cellPad) - worldPos.z);
                outsideMinD2 = (std::min)(outsideMinD2, baseDx2 + baseDy2 + d * d);
            }

            const double stopBoundD2 = found ? (std::min)(bestD2, limitD2) : limitD2;
            if (!std::isfinite(outsideMinD2) || outsideMinD2 > stopBoundD2 * (1.0 + 1e-12) + 1e-18) break;
        }

        if (!found || !std::isfinite(bestD2) || bestD2 > limitD2) return false;
        outU = bestU;
        outV = bestV;
        if (outDistMm) *outDistMm = std::sqrt(bestD2);
        return true;
    }

    vector<UvHit> allNearbyUvs(
        const V& worldPos,
        double   maxSeamDistMm = 1.0,
        double   uvMergeRadius = 0.015
    ) const {
        vector<UvHit> hits;
        if (!isValid()) return hits;

        double nearU = 0.0, nearV = 0.0, bestD = 0.0;
        if (!nearestUv(worldPos, std::numeric_limits<double>::infinity(), nearU, nearV, &bestD)) return hits;

        double effDist = 0.05;
        bool infSeam = false;
        if (std::isnan(maxSeamDistMm) || maxSeamDistMm <= 0.0) {
            effDist = 0.05;
        } else if (std::isinf(maxSeamDistMm)) {
            effDist = std::numeric_limits<double>::infinity();
            infSeam = true;
        } else {
            effDist = (std::max)(0.05, maxSeamDistMm);
        }
        const double cutoffR   = infSeam ? std::numeric_limits<double>::infinity() : (bestD + effDist);
        const double maxD2     = infSeam ? std::numeric_limits<double>::infinity() : (cutoffR * cutoffR);
        const bool   finiteCut = std::isfinite(maxD2);
        const double cellCutD2 = finiteCut ? (maxD2 * (1.0 + 1e-12) + 1e-18) : std::numeric_limits<double>::infinity();
        const double safeMergeR = (std::isfinite(uvMergeRadius) && uvMergeRadius > 0.0) ? uvMergeRadius : 0.0;
        const double mergeR2 = safeMergeR * safeMergeR;

        const int G = gridN;
        const double qMaxAbs = (std::max)({
            maxAbsCoord,
            std::abs(worldPos.x), std::abs(worldPos.y), std::abs(worldPos.z)
        });
        const double cellPad = (std::max)({1e-9, 1e-9 * maxSpan, qMaxAbs * 4e-11});
        auto clampCell = [G](double val, double minV, double invC) noexcept -> int {
            double t = (val - minV) * invC;
            if (std::isnan(t) || t <= 0.0) return 0;
            if (t >= double(G)) return G - 1;
            return int(std::floor(t));
        };

        const int ix0 = finiteCut ? clampCell(worldPos.x - cutoffR - cellPad, gMin.x, invCell.x) : 0;
        const int ix1 = finiteCut ? clampCell(worldPos.x + cutoffR + cellPad, gMin.x, invCell.x) : (G - 1);
        const int iy0 = finiteCut ? clampCell(worldPos.y - cutoffR - cellPad, gMin.y, invCell.y) : 0;
        const int iy1 = finiteCut ? clampCell(worldPos.y + cutoffR + cellPad, gMin.y, invCell.y) : (G - 1);
        const int iz0 = finiteCut ? clampCell(worldPos.z - cutoffR - cellPad, gMin.z, invCell.z) : 0;
        const int iz1 = finiteCut ? clampCell(worldPos.z + cutoffR + cellPad, gMin.z, invCell.z) : (G - 1);

        vector<int> candTris;
        for (int iz = iz0; iz <= iz1; ++iz) {
            const double cz0 = gMin.z + double(iz) * cellSize.z - cellPad;
            const double cz1 = gMin.z + double(iz + 1) * cellSize.z + cellPad;
            for (int iy = iy0; iy <= iy1; ++iy) {
                const double cy0 = gMin.y + double(iy) * cellSize.y - cellPad;
                const double cy1 = gMin.y + double(iy + 1) * cellSize.y + cellPad;
                const size_t row = (size_t(iz) * size_t(G) + size_t(iy)) * size_t(G);
                for (int ix = ix0; ix <= ix1; ++ix) {
                    const size_t ci = row + size_t(ix);
                    const int cBegin = cellOffsets[ci];
                    const int cEnd   = cellOffsets[ci + 1];
                    if (cBegin >= cEnd) continue;
                    if (finiteCut) {
                        const double cx0 = gMin.x + double(ix) * cellSize.x - cellPad;
                        const double cx1 = gMin.x + double(ix + 1) * cellSize.x + cellPad;
                        if (detail::aabbPointDist2(worldPos, {cx0, cy0, cz0}, {cx1, cy1, cz1}) > cellCutD2) {
                            continue;
                        }
                    }
                    candTris.insert(candTris.end(),
                                    cellTris.begin() + std::ptrdiff_t(cBegin),
                                    cellTris.begin() + std::ptrdiff_t(cEnd));
                }
            }
        }
        std::sort(candTris.begin(), candTris.end());
        candTris.erase(std::unique(candTris.begin(), candTris.end()), candTris.end());

        struct Cand {
            double d2;
            int    ti;
            double u;
            double v;
        };
        vector<Cand> cands;
        cands.reserve(candTris.size());
        for (int ti : candTris) {
            const TriRec& tr = tris[size_t(ti)];
            if (detail::aabbPointDist2(worldPos, tr.bMin, tr.bMax) > maxD2) continue;
            double u = 0.0, v = 0.0;
            const double d2c = detail::closestPointOnTriBary(worldPos, tr.a, tr.b, tr.c, u, v);
            if (d2c <= maxD2) {
                const double w0 = 1.0 - u - v;
                const V uv = tr.uva * w0 + tr.uvb * u + tr.uvc * v;
                cands.push_back({d2c, ti, uv.x, uv.y});
            }
        }

        std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) {
            if (x.d2 != y.d2) return x.d2 < y.d2;
            return x.ti < y.ti;
        });

        for (const auto& cd : cands) {
            bool dup = false;
            for (const auto& ex : hits) {
                const double du = cd.u - ex.first;
                const double dv = cd.v - ex.second;
                if (du * du + dv * dv <= mergeR2) { dup = true; break; }
            }
            if (!dup) hits.emplace_back(cd.u, cd.v);
        }
        return hits;
    }
};

// Map any 3D world point onto a mesh's nearest UV coordinate (cached spatial-grid overload)
inline bool worldToNearestUv(
    const SurfaceUvLookup& lookup, V worldPosMm, double& outU, double& outV, double* outDistMm = nullptr
) {
    return lookup.nearestUv(worldPosMm, std::numeric_limits<double>::infinity(), outU, outV, outDistMm);
}

// Map a 3D world landmark to ALL UV islands within `maxSeamDistMm` (cached spatial-grid overload)
inline vector<UvHit> worldToAllNearbyUvs(
    const SurfaceUvLookup& lookup, V worldPosMm, double maxSeamDistMm = 1.0, double uvMergeRadius = 0.015
) {
    return lookup.allNearbyUvs(worldPosMm, maxSeamDistMm, uvMergeRadius);
}

// Map any 3D world point onto a mesh's nearest UV coordinate (zero-allocation direct quad iteration + AABB pruning)
inline bool worldToNearestUv(const Mesh& mesh, V worldPosMm, double& outU, double& outV, double* outDistMm = nullptr) {
    const int nv = mesh.num();
    if (nv <= 0 || mesh.uv.size() != size_t(nv) || mesh.faces.empty()) return false;
    if (!detail::isFiniteV3(worldPosMm)) return false;
    double bestD2 = std::numeric_limits<double>::infinity();
    double bestU = 0.0, bestV = 0.0;
    bool found = false;

    detail::forEachMeshTri(mesh, [&](int ia, int ib, int ic) {
        const V& a = mesh.p[size_t(ia)];
        const V& b = mesh.p[size_t(ib)];
        const V& c = mesh.p[size_t(ic)];
        if (!detail::isFiniteV3(a) || !detail::isFiniteV3(b) || !detail::isFiniteV3(c)) return;
        const V& uva = mesh.uv[size_t(ia)];
        const V& uvb = mesh.uv[size_t(ib)];
        const V& uvc = mesh.uv[size_t(ic)];
        if (!detail::isFiniteUv2(uva) || !detail::isFiniteUv2(uvb) || !detail::isFiniteUv2(uvc)) return;
        V bMin{(std::min)({a.x, b.x, c.x}), (std::min)({a.y, b.y, c.y}), (std::min)({a.z, b.z, c.z})};
        V bMax{(std::max)({a.x, b.x, c.x}), (std::max)({a.y, b.y, c.y}), (std::max)({a.z, b.z, c.z})};
        if (detail::aabbPointDist2(worldPosMm, bMin, bMax) >= bestD2) return;

        double u = 0.0, v = 0.0;
        double d2c = detail::closestPointOnTriBary(worldPosMm, a, b, c, u, v);
        if (std::isfinite(d2c) && d2c < bestD2) {
            bestD2 = d2c;
            double w0 = 1.0 - u - v;
            V uv = uva * w0 + uvb * u + uvc * v;
            bestU = uv.x;
            bestV = uv.y;
            found = true;
        }
    });
    if (!found || !std::isfinite(bestD2)) return false;
    outU = bestU;
    outV = bestV;
    if (outDistMm) *outDistMm = std::sqrt(bestD2);
    return true;
}

// Map a 3D world landmark to ALL UV islands within `maxSeamDistMm` of the closest surface hit
// (zero-allocation direct quad iteration; prevents motifs near UV seam cuts from stamping on only one side).
inline vector<std::pair<double, double>> worldToAllNearbyUvs(
    const Mesh& mesh, V worldPosMm, double maxSeamDistMm = 1.0, double uvMergeRadius = 0.015
) {
    vector<std::pair<double, double>> hits;
    const int nv = mesh.num();
    if (nv <= 0 || mesh.uv.size() != size_t(nv) || mesh.faces.empty()) return hits;
    if (!detail::isFiniteV3(worldPosMm)) return hits;

    // Single-pass on-the-fly triangle sweep: tracks monotonically tightening running cutoff
    // (sqrt(bestD2) + margin)^2 so every triangle within the final cutoff is guaranteed
    // to be retained, then prunes candidates against the final cutoff before sorting.
    bool infSeam = false;
    double margin = 0.05;
    if (std::isnan(maxSeamDistMm) || maxSeamDistMm <= 0.0) {
        margin = 0.05;
    } else if (std::isinf(maxSeamDistMm)) {
        infSeam = true;
        margin = std::numeric_limits<double>::infinity();
    } else {
        margin = (std::max)(0.05, maxSeamDistMm);
    }
    const double safeMergeR = (std::isfinite(uvMergeRadius) && uvMergeRadius > 0.0) ? uvMergeRadius : 0.0;
    const double mergeR2 = safeMergeR * safeMergeR;
    double bestD2 = std::numeric_limits<double>::infinity();
    double runCutoffD2 = std::numeric_limits<double>::infinity();
    struct Cand { double d2; int ti; double u; double v; };
    vector<Cand> cands;
    int triCounter = 0;
    detail::forEachMeshTri(mesh, [&](int ia, int ib, int ic) {
        const int ti = triCounter++;
        const V& a = mesh.p[size_t(ia)];
        const V& b = mesh.p[size_t(ib)];
        const V& c = mesh.p[size_t(ic)];
        if (!detail::isFiniteV3(a) || !detail::isFiniteV3(b) || !detail::isFiniteV3(c)) return;
        const V& uva = mesh.uv[size_t(ia)];
        const V& uvb = mesh.uv[size_t(ib)];
        const V& uvc = mesh.uv[size_t(ic)];
        if (!detail::isFiniteUv2(uva) || !detail::isFiniteUv2(uvb) || !detail::isFiniteUv2(uvc)) return;
        V bMin{(std::min)({a.x, b.x, c.x}), (std::min)({a.y, b.y, c.y}), (std::min)({a.z, b.z, c.z})};
        V bMax{(std::max)({a.x, b.x, c.x}), (std::max)({a.y, b.y, c.y}), (std::max)({a.z, b.z, c.z})};
        if (detail::aabbPointDist2(worldPosMm, bMin, bMax) > runCutoffD2) return;
        double u = 0.0, v = 0.0;
        double d2c = detail::closestPointOnTriBary(worldPosMm, a, b, c, u, v);
        if (!std::isfinite(d2c)) return;
        if (d2c < bestD2) {
            bestD2 = d2c;
            if (!infSeam) {
                double rc = std::sqrt(bestD2) + margin;
                runCutoffD2 = rc * rc;
            }
        }
        if (d2c <= runCutoffD2) {
            double w0 = 1.0 - u - v;
            V uv = uva * w0 + uvb * u + uvc * v;
            cands.push_back({d2c, ti, uv.x, uv.y});
        }
    });
    if (!std::isfinite(bestD2)) return hits;

    const double cutoffD2 = runCutoffD2;
    cands.erase(
        std::remove_if(cands.begin(), cands.end(),
                       [cutoffD2](const Cand& cd) { return cd.d2 > cutoffD2; }),
        cands.end()
    );
    std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) {
        if (x.d2 != y.d2) return x.d2 < y.d2;
        return x.ti < y.ti;
    });
    for (const auto& cd : cands) {
        bool dup = false;
        for (const auto& ex : hits) {
            double du = cd.u - ex.first, dv = cd.v - ex.second;
            if (du * du + dv * dv <= mergeR2) { dup = true; break; }
        }
        if (!dup) hits.emplace_back(cd.u, cd.v);
    }
    return hits;
}

// Rasterize a mesh onto AtlasCanvas by projecting 4-view orthographic reference images + fabric micro-weave
// Uses 64x64 lock-free tile parallelism + analytical weave derivatives + sub-pixel pinhole rescue.
inline size_t rasterizeMeshProjected(
    AtlasCanvas&              canvas,
    const Mesh&               mesh,
    int                       meshId,
    const OrthoProjectionRig& rig,
    const GarmentBakeStyle&   style = {}
) {
    if (!canvas.isValid()) return 0;
    const int nv = mesh.num();
    if (nv <= 0 || mesh.uv.size() != size_t(nv)) return 0;
    auto tris = mesh.triangles();
    if (tris.empty()) return 0;
    vector<V> vNrms = detail::computeVertexNormals(mesh);

    const int W = canvas.width, H = canvas.height;
    const int safeMeshId = (meshId >= 0) ? meshId : 0;

    struct RasterTri {
        double ax, ay, bx, by, cx, cy, invDet, minAltPx;
        int x0, x1, y0, y1;
        V pa, pb, pc;
        V na, nb, nc;
    };

    vector<RasterTri> rTris;
    rTris.reserve(tris.size());
    for (auto [ia, ib, ic] : tris) {
        if (ia < 0 || ia >= nv || ib < 0 || ib >= nv || ic < 0 || ic >= nv) continue;
        const V& pa = mesh.p[size_t(ia)];
        const V& pb = mesh.p[size_t(ib)];
        const V& pc = mesh.p[size_t(ic)];
        if (!detail::isFiniteV3(pa) || !detail::isFiniteV3(pb) || !detail::isFiniteV3(pc)) continue;
        double ax = mesh.uv[ia].x * double(W), ay = mesh.uv[ia].y * double(H);
        double bx = mesh.uv[ib].x * double(W), by = mesh.uv[ib].y * double(H);
        double cx = mesh.uv[ic].x * double(W), cy = mesh.uv[ic].y * double(H);
        if (!std::isfinite(ax) || !std::isfinite(ay) || !std::isfinite(bx) ||
            !std::isfinite(by) || !std::isfinite(cx) || !std::isfinite(cy)) continue;

        double det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
        if (!std::isfinite(det) || std::abs(det) < 1e-8) continue;

        double minXf = (std::min)({ax, bx, cx});
        double maxXf = (std::max)({ax, bx, cx});
        double minYf = (std::min)({ay, by, cy});
        double maxYf = (std::max)({ay, by, cy});
        if (maxXf < 0.0 || minXf >= double(W) || maxYf < 0.0 || minYf >= double(H)) continue;

        double maxEdge = (std::max)({
            std::hypot(bx - ax, by - ay),
            std::hypot(cx - bx, cy - by),
            std::hypot(ax - cx, ay - cy)
        });
        RasterTri rt;
        rt.ax = ax; rt.ay = ay; rt.bx = bx; rt.by = by; rt.cx = cx; rt.cy = cy;
        rt.invDet = 1.0 / det;
        rt.minAltPx = (maxEdge > 1e-9) ? (std::abs(det) / maxEdge) : 0.0;
        rt.x0 = detail::clampCoordFloor(minXf, W - 1);
        rt.x1 = detail::clampCoordCeil(maxXf,  W - 1);
        rt.y0 = detail::clampCoordFloor(minYf, H - 1);
        rt.y1 = detail::clampCoordCeil(maxYf,  H - 1);
        rt.pa = pa; rt.pb = pb; rt.pc = pc;
        rt.na = vNrms[size_t(ia)]; rt.nb = vNrms[size_t(ib)]; rt.nc = vNrms[size_t(ic)];
        rTris.push_back(rt);
    }
    if (rTris.empty()) return 0;

    const V fallbackLin = detail::srgbToLinear3(style.fallbackRgb);
    const double safeProjectBlend = sat(style.projectBlend);
    const double safeMinBaseSrgb  = std::isfinite(style.minBaseSrgb) ? sat(style.minBaseSrgb) : 0.0;
    const double safeBaseRough    = std::isfinite(style.baseRoughness) ? sat(style.baseRoughness) : 0.82;
    const double safeBaseMetal    = sat(style.baseMetallic);
    const double safeBaseAo       = sat(style.baseAo);
    const double safeOutlineMask  = sat(style.outlineMaskVal);
    const double safeWeaveStr     = (std::isfinite(style.weaveStrength) && std::isfinite(style.weaveFreqPx))
        ? (std::max)(0.0, style.weaveStrength) : 0.0;
    const double safeWeaveFreq    = std::isfinite(style.weaveFreqPx) ? style.weaveFreqPx : 0.55;
    const double safeWeaveRAmp    = std::isfinite(style.weaveRoughAmp) ? style.weaveRoughAmp : 0.0;
    auto shadeTexel = [&](int x, int y, const RasterTri& rt, double w0, double w1, double w2) {
        V wp = rt.pa * w0 + rt.pb * w1 + rt.pc * w2;
        V wn = unit(rt.na * w0 + rt.nb * w1 + rt.nc * w2);

        double conf = 0.0;
        V projLin = rig.sampleProjectedLinear(
            wp, wn, fallbackLin, &conf,
            style.frontViewWeight, style.backViewWeight, style.sideViewWeight
        );
        double blendT = safeProjectBlend * detail::smooth(0.0, 0.06, conf);
        V col = detail::linearToSrgb3(mix(fallbackLin, projLin, blendT));

        // Hue-preserving filmic dark-cloth floor prevents ACES black crush without desaturating dark red/navy
        if (safeMinBaseSrgb > 1e-4) {
            double maxC = (std::max)({col.x, col.y, col.z});
            double minFloor = safeMinBaseSrgb;
            if (maxC < minFloor) {
                if (maxC > 1e-4) {
                    double sc = minFloor / maxC;
                    col = {sat(col.x * sc), sat(col.y * sc), sat(col.z * sc)};
                } else {
                    col = {minFloor, minFloor, minFloor};
                }
            } else {
                double sLum = 0.2126 * col.x + 0.7152 * col.y + 0.0722 * col.z;
                if (sLum < minFloor) {
                    double lift = (minFloor - sLum) * 0.55;
                    col = {sat(col.x + lift), sat(col.y + lift), sat(col.z + lift)};
                }
            }
        }

        // Single-pass analytical-derivative fabric micro-weave tangent-space relief & roughness modulation
        V nTs{0.0, 0.0, 1.0};
        double rough = safeBaseRough;
        if (safeWeaveStr > 1e-4) {
            double wx = double(x) * safeWeaveFreq;
            double wy = double(y) * safeWeaveFreq;
            double phase = (wx + wy) * (tau * 0.5);
            double dnx = 0.0, dny = 0.0;
            double vn = detail::vnoiseGrad(wx * 0.45, wy * 0.45, style.weaveSeed, dnx, dny);
            double twill = std::sin(phase) * 0.55 + (vn - 0.5) * 0.90;
            // Analytical partial derivative wrt 0.5-pixel step (chain-rule scaled by safeWeaveFreq)
            double dSin = std::cos(phase) * (tau * 0.25) * 0.55;
            double dTwillX = (dSin + dnx * 0.45 * 0.90 * 0.5) * safeWeaveFreq;
            double dTwillY = (dSin + dny * 0.45 * 0.90 * 0.5) * safeWeaveFreq;
            double nx = std::clamp(-dTwillX * safeWeaveStr, -0.45, 0.45);
            double ny = std::clamp(-dTwillY * safeWeaveStr, -0.45, 0.45);
            nTs = unit({nx, ny, std::sqrt((std::max)(0.25, 1.0 - nx * nx - ny * ny))});
            rough = std::clamp(safeBaseRough + twill * safeWeaveRAmp, 0.05, 0.98);
        }
        V sh = detail::applyShadeTint(col, style.shadeTintRgb);
        canvas.writePixel(x, y, col, sh, nTs, safeBaseAo, rough, safeBaseMetal, safeOutlineMask, safeMeshId);
    };

    // Bin triangles into 64x64 pixel tiles for lock-free multi-threaded rasterization
    static constexpr int kTile = 64;
    const int nTileX = (W + kTile - 1) / kTile;
    const int nTileY = (H + kTile - 1) / kTile;
    const int nTiles = nTileX * nTileY;
    vector<vector<int>> tileBins(static_cast<size_t>(nTiles));
    for (int ti = 0; ti < int(rTris.size()); ++ti) {
        const auto& rt = rTris[size_t(ti)];
        int tx0 = rt.x0 / kTile, tx1 = rt.x1 / kTile;
        int ty0 = rt.y0 / kTile, ty1 = rt.y1 / kTile;
        for (int ty = ty0; ty <= ty1; ++ty) {
            for (int tx = tx0; tx <= tx1; ++tx) {
                tileBins[size_t(ty * nTileX + tx)].push_back(ti);
            }
        }
    }

    vector<int> activeTiles;
    activeTiles.reserve(size_t(nTiles));
    for (int t = 0; t < nTiles; ++t) {
        if (!tileBins[size_t(t)].empty()) activeTiles.push_back(t);
    }

    auto processTile = [&](int tileIdx) -> size_t {
        int tx = tileIdx % nTileX;
        int ty = tileIdx / nTileX;
        int tileX0 = tx * kTile, tileX1 = (std::min)(W - 1, tileX0 + kTile - 1);
        int tileY0 = ty * kTile, tileY1 = (std::min)(H - 1, tileY0 + kTile - 1);
        size_t localWritten = 0;

        for (int ti : tileBins[size_t(tileIdx)]) {
            const auto& rt = rTris[size_t(ti)];
            int x0 = (std::max)(rt.x0, tileX0);
            int x1 = (std::min)(rt.x1, tileX1);
            int y0 = (std::max)(rt.y0, tileY0);
            int y1 = (std::min)(rt.y1, tileY1);

            int triHits = 0;
            for (int y = y0; y <= y1; ++y) {
                double py = double(y) + 0.5;
                for (int x = x0; x <= x1; ++x) {
                    double px = double(x) + 0.5;
                    double w0 = ((rt.by - rt.cy) * (px - rt.cx) + (rt.cx - rt.bx) * (py - rt.cy)) * rt.invDet;
                    double w1 = ((rt.cy - rt.ay) * (px - rt.cx) + (rt.ax - rt.cx) * (py - rt.cy)) * rt.invDet;
                    double w2 = 1.0 - w0 - w1;
                    if (w0 < -1e-5 || w1 < -1e-5 || w2 < -1e-5) continue;

                    double cw0 = sat(w0), cw1 = sat(w1), cw2 = sat(w2);
                    double ws = cw0 + cw1 + cw2;
                    if (ws > 1e-12) { cw0 /= ws; cw1 /= ws; cw2 /= ws; }
                    size_t p = size_t(y) * size_t(W) + size_t(x);
                    bool wasCov = (canvas.coverage[p] != 0);
                    shadeTexel(x, y, rt, cw0, cw1, cw2);
                    if (!wasCov) ++localWritten;
                    ++triHits;
                }
            }

            // Sub-pixel thin trim/ribbon pinhole rescue: check UNCLIPPED triangle extent/altitude so
            // long thin axis-aligned or diagonal ribbons are rescued while large tile-corner triangles
            // never trigger fallback. Uses exact 2D closest-point barycentrics for distortion-free shading.
            const bool isThinOrTiny = ((rt.x1 - rt.x0) <= 4 || (rt.y1 - rt.y0) <= 4 || rt.minAltPx <= 2.0);
            if (triHits == 0 && isThinOrTiny) {
                const V ta{rt.ax, rt.ay, 0.0};
                const V tb{rt.bx, rt.by, 0.0};
                const V tc{rt.cx, rt.cy, 0.0};
                constexpr double kRescueR2 = 0.65 * 0.65;
                for (int y = y0; y <= y1; ++y) {
                    double py = double(y) + 0.5;
                    for (int x = x0; x <= x1; ++x) {
                        size_t p = size_t(y) * size_t(W) + size_t(x);
                        if (canvas.coverage[p]) continue;
                        double px = double(x) + 0.5;
                        double u = 0.0, v = 0.0;
                        double d2 = detail::closestPointOnTriBary(V{px, py, 0.0}, ta, tb, tc, u, v);
                        if (d2 <= kRescueR2) {
                            double cw0 = 1.0 - u - v, cw1 = u, cw2 = v;
                            shadeTexel(x, y, rt, cw0, cw1, cw2);
                            ++localWritten;
                        }
                    }
                }
            }
        }
        return localWritten;
    };

    const unsigned hw = std::thread::hardware_concurrency();
    const size_t nThreads = (activeTiles.size() >= 8 && rTris.size() >= 64 && hw > 1)
        ? (std::min)(size_t((std::min)(hw, 16u)), activeTiles.size())
        : 1;

    if (nThreads <= 1) {
        size_t total = 0;
        for (int t : activeTiles) total += processTile(t);
        return total;
    }

    std::atomic<size_t> nextIdx{0};
    std::atomic<size_t> totalWritten{0};
    std::atomic<bool> errClaimed{false};
    std::exception_ptr workerErr;
    auto runWorker = [&]() noexcept {
        try {
            size_t loc = 0;
            for (;;) {
                size_t k = nextIdx.fetch_add(1, std::memory_order_relaxed);
                if (k >= activeTiles.size()) break;
                loc += processTile(activeTiles[k]);
            }
            totalWritten.fetch_add(loc, std::memory_order_relaxed);
        } catch (...) {
            if (!errClaimed.exchange(true, std::memory_order_acq_rel)) {
                workerErr = std::current_exception();
            }
        }
    };
    {
        vector<std::thread> workers;
        workers.reserve(nThreads - 1);
        detail::ThreadJoinGuard joinGuard(workers);
        for (size_t wi = 0; wi + 1 < nThreads; ++wi) {
            try {
                workers.emplace_back(runWorker);
            } catch (const std::system_error&) {
                break;
            }
        }
        runWorker();
    }
    if (workerErr) std::rethrow_exception(workerErr);
    return totalWritten.load(std::memory_order_relaxed);
}

// -----------------------------------------------------------------------------
// 4. Synchronized 4-Map Crisp Vector Garment Detail Stamps (2K-Sharp!)
// -----------------------------------------------------------------------------

// Stamp a crisp cross-stitch line (+++++ or xxxxx) — ideal for cuffs, shoulder yokes, stocking tops, seams!
inline void stampCrossStitchLine(
    AtlasCanvas& canvas,
    double       u0, double v0,
    double       u1, double v1,
    int          stitchCount,
    double       crossHalfLenPx = 5.5,
    double       thicknessPx    = 1.8,
    V            threadRgb      = {0.86, 0.87, 0.90},
    V            shadeTint      = {0.72, 0.72, 0.80},
    bool         diagonalX      = false,
    bool         drawCenterRail = true,
    int          targetMeshId   = -2,
    bool         clipToCoverage = true
) {
    if (!canvas.isValid() || stitchCount <= 0) return;
    if (!std::isfinite(u0) || !std::isfinite(v0) || !std::isfinite(u1) || !std::isfinite(v1) ||
        !std::isfinite(crossHalfLenPx) || !std::isfinite(thicknessPx)) return;
    const double x0 = u0 * double(canvas.width),  y0 = v0 * double(canvas.height);
    const double x1 = u1 * double(canvas.width),  y1 = v1 * double(canvas.height);
    const double dx = x1 - x0, dy = y1 - y0;
    const double len = std::hypot(dx, dy);
    if (!std::isfinite(len) || len < 1.0) return;
    const double tx = dx / len, ty = dy / len;
    const double nx = -ty,      ny = tx;

    auto drawSeg = [&](double sx0, double sy0, double sx1, double sy1, double halfW, double bumpH) {
        double pad = halfW + 3.0;
        if ((std::max)(sx0, sx1) + pad < 0.0 || (std::min)(sx0, sx1) - pad >= double(canvas.width) ||
            (std::max)(sy0, sy1) + pad < 0.0 || (std::min)(sy0, sy1) - pad >= double(canvas.height)) return;
        int bx0 = detail::clampCoordFloor((std::min)(sx0, sx1) - pad, canvas.width - 1);
        int bx1 = detail::clampCoordCeil((std::max)(sx0, sx1) + pad,  canvas.width - 1);
        int by0 = detail::clampCoordFloor((std::min)(sy0, sy1) - pad, canvas.height - 1);
        int by1 = detail::clampCoordCeil((std::max)(sy0, sy1) + pad,  canvas.height - 1);
        double sdx = sx1 - sx0, sdy = sy1 - sy0;
        double slen = (std::max)(1e-6, std::hypot(sdx, sdy));
        double pnx = -sdy / slen, pny = sdx / slen;
        for (int y = by0; y <= by1; ++y) {
            double py = double(y) + 0.5;
            for (int x = bx0; x <= bx1; ++x) {
                double px = double(x) + 0.5;
                double tSeg = 0.0;
                double d = detail::distPointToSegPx(px, py, sx0, sy0, sx1, sy1, &tSeg);
                if (d > halfW + 2.2) continue;
                // Multiplicative contact shadow ring just outside thread (zero colored halo!)
                if (d > halfW) {
                    double aoW = detail::smooth(halfW + 2.2, halfW, d);
                    canvas.blendDetail(x, y, aoW * 0.45, V{0.58, 0.58, 0.58}, shadeTint, 0.0, 0.0,
                                       0.78, -1.0, -1.0, false, true, targetMeshId, clipToCoverage);
                    continue;
                }
                double a = detail::smooth(halfW + 0.65, (std::max)(0.0, halfW - 0.55), d);
                double signedSide = (px - (sx0 + sdx * tSeg)) * pnx + (py - (sy0 + sdy * tSeg)) * pny;
                double slope = std::clamp(signedSide / (std::max)(0.5, halfW), -1.0, 1.0);
                canvas.blendDetail(x, y, a, threadRgb, shadeTint, pnx * slope * bumpH, pny * slope * bumpH,
                                   1.0, 0.72, -1.0, false, false, targetMeshId, clipToCoverage);
            }
        }
    };

    const double hw = (std::max)(0.5, 0.5 * thicknessPx);
    if (drawCenterRail) {
        drawSeg(x0, y0, x1, y1, hw * 0.85, 0.35);
    }
    const int nSt = std::clamp(stitchCount, 1, 256);
    for (int i = 0; i < nSt; ++i) {
        double f = (double(i) + 0.5) / double(nSt);
        double cx = x0 + dx * f;
        double cy = y0 + dy * f;
        if (diagonalX) {
            double rx1 = (tx + nx) * 0.70710678 * crossHalfLenPx, ry1 = (ty + ny) * 0.70710678 * crossHalfLenPx;
            double rx2 = (tx - nx) * 0.70710678 * crossHalfLenPx, ry2 = (ty - ny) * 0.70710678 * crossHalfLenPx;
            drawSeg(cx - rx1, cy - ry1, cx + rx1, cy + ry1, hw, 0.45);
            drawSeg(cx - rx2, cy - ry2, cx + rx2, cy + ry2, hw, 0.45);
        } else {
            drawSeg(cx - nx * crossHalfLenPx, cy - ny * crossHalfLenPx,
                    cx + nx * crossHalfLenPx, cy + ny * crossHalfLenPx, hw, 0.45);
        }
    }
}

// Stamp crisp seam groove / contrasting piping border (princess seams, lapels, apron hems, collars)
inline void stampSeamPiping(
    AtlasCanvas& canvas,
    double       u0, double v0,
    double       u1, double v1,
    double       widthPx      = 4.0,
    V            pipingRgb    = {0.16, 0.17, 0.20},
    V            shadeTint    = {0.72, 0.72, 0.80},
    double       grooveDepth  = 0.48,
    bool         doubleStitch = false,
    int          targetMeshId = -2,
    bool         clipToCoverage = true
) {
    if (!canvas.isValid()) return;
    if (!std::isfinite(u0) || !std::isfinite(v0) || !std::isfinite(u1) || !std::isfinite(v1) ||
        !std::isfinite(widthPx) || !std::isfinite(grooveDepth)) return;
    const double x0 = u0 * double(canvas.width),  y0 = v0 * double(canvas.height);
    const double x1 = u1 * double(canvas.width),  y1 = v1 * double(canvas.height);
    const double dx = x1 - x0, dy = y1 - y0;
    const double len = std::hypot(dx, dy);
    if (!std::isfinite(len) || len < 1.0) return;
    const double pnx = -dy / len, pny = dx / len;
    const double halfW = (std::max)(0.8, 0.5 * widthPx);
    const double pad = halfW + 3.5;
    if ((std::max)(x0, x1) + pad < 0.0 || (std::min)(x0, x1) - pad >= double(canvas.width) ||
        (std::max)(y0, y1) + pad < 0.0 || (std::min)(y0, y1) - pad >= double(canvas.height)) return;

    int bx0 = detail::clampCoordFloor((std::min)(x0, x1) - pad, canvas.width - 1);
    int bx1 = detail::clampCoordCeil((std::max)(x0, x1) + pad,  canvas.width - 1);
    int by0 = detail::clampCoordFloor((std::min)(y0, y1) - pad, canvas.height - 1);
    int by1 = detail::clampCoordCeil((std::max)(y0, y1) + pad,  canvas.height - 1);

    for (int y = by0; y <= by1; ++y) {
        double py = double(y) + 0.5;
        for (int x = bx0; x <= bx1; ++x) {
            double px = double(x) + 0.5;
            double tSeg = 0.0;
            double d = detail::distPointToSegPx(px, py, x0, y0, x1, y1, &tSeg);
            if (d > halfW + 2.5) continue;
            double sSide = (px - (x0 + dx * tSeg)) * pnx + (py - (y0 + dy * tSeg)) * pny;
            double uPipe = std::clamp(sSide / halfW, -1.0, 1.0);
            if (d <= halfW) {
                double a = detail::smooth(halfW + 0.5, (std::max)(0.0, halfW - 0.6), d);
                double nSlope = -uPipe * grooveDepth;
                double ao = mix(0.76, 1.0, std::abs(uPipe));
                canvas.blendDetail(x, y, a, pipingRgb, shadeTint, pnx * nSlope, pny * nSlope,
                                   ao, -1.0, -1.0, false, false, targetMeshId, clipToCoverage);
            } else if (doubleStitch && tSeg > 0.001 && tSeg < 0.999) {
                double dashA = detail::smooth(0.15, 0.40, std::sin(tSeg * len * 0.55));
                double ringA = detail::smooth(1.05, 0.35, std::abs(d - (halfW + 1.4)));
                double stA = 0.72 * dashA * ringA;
                if (stA > 1e-3) {
                    V stCol{sat(pipingRgb.x * 1.28), sat(pipingRgb.y * 1.28), sat(pipingRgb.z * 1.28)};
                    canvas.blendDetail(x, y, stA, stCol, shadeTint, 0.0, 0.0,
                                       0.90, -1.0, -1.0, false, false, targetMeshId, clipToCoverage);
                }
            }
        }
    }
}

// Stamp a beveled 3D button / corset rivet / eyelet with AA concave dimple thread holes & contact AO
inline void stampButton(
    AtlasCanvas& canvas,
    double       u, double v,
    double       radiusPx       = 7.0,
    V            bodyRgb        = {0.22, 0.23, 0.27},
    V            rimRgb         = {0.42, 0.44, 0.50},
    V            shadeTint      = {0.72, 0.72, 0.80},
    int          holeCount      = 4,
    double       roughness      = 0.34,
    double       metallic       = 0.15,
    int          targetMeshId   = -2,
    bool         clipToCoverage = true
) {
    if (!canvas.isValid()) return;
    if (!std::isfinite(u) || !std::isfinite(v) || !std::isfinite(radiusPx) || radiusPx <= 0.0 ||
        !std::isfinite(roughness) || !std::isfinite(metallic)) return;
    const double cx = u * double(canvas.width), cy = v * double(canvas.height);
    const double R = (std::max)(1.5, radiusPx);
    const double pad = R + 3.5;
    if (cx + pad < 0.0 || cx - pad >= double(canvas.width) ||
        cy + pad < 0.0 || cy - pad >= double(canvas.height)) return;
    int bx0 = detail::clampCoordFloor(cx - pad, canvas.width - 1);
    int bx1 = detail::clampCoordCeil(cx + pad,  canvas.width - 1);
    int by0 = detail::clampCoordFloor(cy - pad, canvas.height - 1);
    int by1 = detail::clampCoordCeil(cy + pad,  canvas.height - 1);

    const double edgeIn  = (std::max)(0.0, R - 0.7);
    const double edgeOut = R + 0.5;
    for (int y = by0; y <= by1; ++y) {
        double dy = (double(y) + 0.5) - cy;
        for (int x = bx0; x <= bx1; ++x) {
            double dx = (double(x) + 0.5) - cx;
            double r = std::hypot(dx, dy);
            if (r > R + 3.0) continue;
            // Smoothstep AA continuous across r == R: outer rim fades smoothly into the contact shadow ring
            double a = detail::smooth(edgeOut, edgeIn, r);
            if (a < 1.0 - 1e-4) {
                double sh = detail::smooth(R + 3.0, R, r);
                if (sh > 1e-4) {
                    canvas.blendDetail(x, y, sh * (1.0 - a) * 0.55, V{0.48, 0.48, 0.48}, shadeTint, 0.0, 0.0,
                                       0.65, -1.0, -1.0, false, true, targetMeshId, clipToCoverage);
                }
            }
            if (a <= 1e-4) continue;
            double rn = (std::min)(1.0, r / R);
            double isRim = detail::smooth(0.68, 0.84, rn);
            V col = mix(bodyRgb, rimRgb, isRim);
            double dNx = (r > 1e-4) ? (dx / r) * (0.55 * isRim + 0.20 * rn) : 0.0;
            double dNy = (r > 1e-4) ? (dy / r) * (0.55 * isRim + 0.20 * rn) : 0.0;
            double ao = 1.0 - 0.18 * isRim;
            if (holeCount == 2 || holeCount == 4) {
                double hRad = (std::max)(0.9, R * 0.14);
                double hOff = R * 0.28;
                double holes[4][2] = {
                    { hOff,  0.0}, {-hOff,  0.0}, {0.0, 0.0}, {0.0, 0.0}
                };
                if (holeCount == 4) {
                    holes[0][0] =  hOff; holes[0][1] =  hOff;
                    holes[1][0] = -hOff; holes[1][1] =  hOff;
                    holes[2][0] =  hOff; holes[2][1] = -hOff;
                    holes[3][0] = -hOff; holes[3][1] = -hOff;
                }
                double bestHoleA = 0.0;
                double dimpNx = 0.0, dimpNy = 0.0;
                for (int hi = 0; hi < holeCount; ++hi) {
                    double hdx = dx - holes[hi][0], hdy = dy - holes[hi][1];
                    double hr = std::hypot(hdx, hdy);
                    double ha = detail::smooth(hRad + 0.55, (std::max)(0.0, hRad - 0.45), hr);
                    if (ha > bestHoleA) {
                        bestHoleA = ha;
                        if (hr > 1e-4) {
                            dimpNx = -(hdx / hr) * 0.45;
                            dimpNy = -(hdy / hr) * 0.45;
                        }
                    }
                }
                if (bestHoleA > 1e-3) {
                    col = mix(col, bodyRgb * 0.28, bestHoleA);
                    ao  = mix(ao, 0.52, bestHoleA);
                    dNx = mix(dNx, dimpNx, bestHoleA);
                    dNy = mix(dNy, dimpNy, bestHoleA);
                }
            }
            // replaceNormal = true prevents underlying cloth micro-weave from bleeding onto smooth buttons!
            canvas.blendDetail(x, y, a, col, shadeTint, dNx, dNy, ao, roughness, metallic,
                               true, false, targetMeshId, clipToCoverage);
        }
    }
}

// Stamp a crisp geometric `+` cross / badge emblem (e.g. corset waist cross, sleeve crest)
inline void stampCrossEmblem(
    AtlasCanvas& canvas,
    double       u, double v,
    double       halfWidthPx    = 16.0,
    double       halfHeightPx   = 22.0,
    double       barThickPx     = 4.0,
    V            emblemRgb      = {0.88, 0.89, 0.92},
    V            shadeTint      = {0.72, 0.72, 0.80},
    double       bevelStrength  = 0.42,
    int          targetMeshId   = -2,
    bool         clipToCoverage = true
) {
    if (!canvas.isValid()) return;
    if (!std::isfinite(u) || !std::isfinite(v) || !std::isfinite(halfWidthPx) ||
        !std::isfinite(halfHeightPx) || !std::isfinite(barThickPx) || !std::isfinite(bevelStrength)) return;
    const double cx = u * double(canvas.width), cy = v * double(canvas.height);
    const double absHalfW = std::abs(halfWidthPx);
    const double absHalfH = std::abs(halfHeightPx);
    const double hw = (std::max)(1.0, 0.5 * std::abs(barThickPx));
    const double maxR = (std::max)(absHalfW, absHalfH) + hw + 3.0;
    if (cx + maxR < 0.0 || cx - maxR >= double(canvas.width) ||
        cy + maxR < 0.0 || cy - maxR >= double(canvas.height)) return;
    int bx0 = detail::clampCoordFloor(cx - maxR, canvas.width - 1);
    int bx1 = detail::clampCoordCeil(cx + maxR,  canvas.width - 1);
    int by0 = detail::clampCoordFloor(cy - maxR, canvas.height - 1);
    int by1 = detail::clampCoordCeil(cy + maxR,  canvas.height - 1);

    for (int y = by0; y <= by1; ++y) {
        double py = double(y) + 0.5;
        for (int x = bx0; x <= bx1; ++x) {
            double px = double(x) + 0.5;
            double dV = detail::distPointToSegPx(px, py, cx, cy - absHalfH, cx, cy + absHalfH);
            double dH = detail::distPointToSegPx(px, py, cx - absHalfW, cy, cx + absHalfW, cy);
            double d = (std::min)(dV, dH);
            if (d > hw + 2.2) continue;
            if (d > hw) {
                double sh = detail::smooth(hw + 2.2, hw, d);
                canvas.blendDetail(x, y, sh * 0.42, V{0.52, 0.52, 0.52}, shadeTint, 0.0, 0.0,
                                   0.75, -1.0, -1.0, false, true, targetMeshId, clipToCoverage);
                continue;
            }
            double a = detail::smooth(hw + 0.55, (std::max)(0.0, hw - 0.65), d);
            double dNx = (dV <= dH) ? std::clamp((px - cx) / hw, -1.0, 1.0) * bevelStrength : 0.0;
            double dNy = (dH < dV)  ? std::clamp((py - cy) / hw, -1.0, 1.0) * bevelStrength : 0.0;
            canvas.blendDetail(x, y, a, emblemRgb, shadeTint, dNx, dNy, 1.0, 0.62, -1.0,
                               true, false, targetMeshId, clipToCoverage);
        }
    }
}

// Stamp a scalloped lace / ruffle trim band along a UV edge (stocking hems, petticoat borders, aprons)
inline void stampLaceScallop(
    AtlasCanvas& canvas,
    double       u0, double v0,
    double       u1, double v1,
    int          archCount      = 16,
    double       archAmpPx      = 7.0,
    double       bandThickPx    = 4.0,
    V            laceRgb        = {0.84, 0.85, 0.89},
    V            shadeTint      = {0.72, 0.72, 0.80},
    int          targetMeshId   = -2,
    bool         clipToCoverage = true
) {
    if (!canvas.isValid()) return;
    if (!std::isfinite(u0) || !std::isfinite(v0) || !std::isfinite(u1) || !std::isfinite(v1) ||
        !std::isfinite(archAmpPx) || !std::isfinite(bandThickPx)) return;
    const double x0 = u0 * double(canvas.width),  y0 = v0 * double(canvas.height);
    const double x1 = u1 * double(canvas.width),  y1 = v1 * double(canvas.height);
    const double dx = x1 - x0, dy = y1 - y0;
    const double len = std::hypot(dx, dy);
    if (!std::isfinite(len) || len < 2.0) return;
    const double tx = dx / len, ty = dy / len;
    const double nx = -ty,      ny = tx;
    const double safeThick = (std::max)(0.8, std::abs(bandThickPx));
    const double pad = std::abs(archAmpPx) + safeThick + 4.0;
    if ((std::max)(x0, x1) + pad < 0.0 || (std::min)(x0, x1) - pad >= double(canvas.width) ||
        (std::max)(y0, y1) + pad < 0.0 || (std::min)(y0, y1) - pad >= double(canvas.height)) return;
    int bx0 = detail::clampCoordFloor((std::min)(x0, x1) - pad, canvas.width - 1);
    int bx1 = detail::clampCoordCeil((std::max)(x0, x1) + pad,  canvas.width - 1);
    int by0 = detail::clampCoordFloor((std::min)(y0, y1) - pad, canvas.height - 1);
    int by1 = detail::clampCoordCeil((std::max)(y0, y1) + pad,  canvas.height - 1);

    const int nA = std::clamp(archCount, 2, 128);
    const double kFreq = pi * double(nA) / len;
    const double sPad = safeThick + 2.0;
    for (int y = by0; y <= by1; ++y) {
        double py = double(y) + 0.5;
        for (int x = bx0; x <= bx1; ++x) {
            double px = double(x) + 0.5;
            double rx = px - x0, ry = py - y0;
            double s = rx * tx + ry * ty;
            if (s < -sPad || s > len + sPad) continue;
            double endFade = detail::smooth(-1.5, 0.8, s) * detail::smooth(len + 1.5, len - 0.8, s);
            if (endFade <= 1e-3) continue;
            double uAlong = sat(s / len);
            double perp = rx * nx + ry * ny;
            double ang = pi * double(nA) * uAlong;
            double sinA = std::sin(ang);
            double wave = std::abs(sinA) * archAmpPx;
            double dwaveDs = ((sinA >= 0.0) ? 1.0 : -1.0) * std::cos(ang) * kFreq * archAmpPx;
            // Perpendicular distance correction prevents ~2.5x thinning along steep scallop flanks
            double invGrad = 1.0 / std::hypot(1.0, dwaveDs);
            double distEdge = (perp - wave) * invGrad;
            if (distEdge >= -safeThick - 0.85 && distEdge <= 1.25) {
                double a = endFade * detail::smooth(1.25, -0.30, distEdge)
                                   * detail::smooth(-safeThick - 0.85, -safeThick + 0.75, distEdge);
                double slope = std::clamp((distEdge + 0.5 * safeThick) / (std::max)(1.0, 0.5 * safeThick), -1.0, 1.0);
                double nnx = (nx - tx * dwaveDs) * invGrad;
                double nny = (ny - ty * dwaveDs) * invGrad;
                canvas.blendDetail(x, y, a, laceRgb, shadeTint, nnx * slope * 0.35, nny * slope * 0.35,
                                   0.94, 0.78, -1.0, false, false, targetMeshId, clipToCoverage);
            }
        }
    }
}

// Stamp organic domain-warped FBM mottling / blotches inside a UV rectangle (tails, worn fabrics, prints)
inline void stampMottledPattern(
    AtlasCanvas& canvas,
    double       u0, double v0,
    double       u1, double v1,
    V            spotRgb        = {0.28, 0.29, 0.33},
    V            shadeTint      = {0.72, 0.72, 0.80},
    double       scale          = 12.0,
    double       threshold      = 0.56,
    double       softness       = 0.08,
    int          seed           = 73,
    int          targetMeshId   = -2,
    bool         clipToCoverage = true
) {
    if (!canvas.isValid()) return;
    if (!std::isfinite(u0) || !std::isfinite(v0) || !std::isfinite(u1) || !std::isfinite(v1) ||
        !std::isfinite(scale) || !std::isfinite(threshold) || !std::isfinite(softness)) return;
    double minU = (std::min)(u0, u1), maxU = (std::max)(u0, u1);
    double minV = (std::min)(v0, v1), maxV = (std::max)(v0, v1);
    if (maxU <= 0.0 || minU >= 1.0 || maxV <= 0.0 || minV >= 1.0) return;
    int bx0 = detail::clampCoordFloor(minU * double(canvas.width),  canvas.width - 1);
    int bx1 = detail::clampCoordCeil(maxU * double(canvas.width),   canvas.width - 1);
    int by0 = detail::clampCoordFloor(minV * double(canvas.height), canvas.height - 1);
    int by1 = detail::clampCoordCeil(maxV * double(canvas.height),  canvas.height - 1);
    const double invW = 1.0 / double(canvas.width);
    const double invH = 1.0 / double(canvas.height);
    for (int y = by0; y <= by1; ++y) {
        const double v = (double(y) + 0.5) * invH;
        const size_t rowOff = size_t(y) * size_t(canvas.width);
        for (int x = bx0; x <= bx1; ++x) {
            if (!canvas.allowStampPixel(rowOff + size_t(x), targetMeshId, clipToCoverage)) continue;
            double u = (double(x) + 0.5) * invW;
            double wx = (detail::fbm2(u * scale * 0.6 + 1.3, v * scale * 0.6 + 2.7, seed + 19) - 0.5) * 0.35;
            double wy = (detail::fbm2(u * scale * 0.6 + 5.1, v * scale * 0.6 + 4.2, seed + 37) - 0.5) * 0.35;
            double val = detail::fbm2((u + wx) * scale, (v + wy) * scale, seed);
            double a = detail::smooth(threshold - softness, threshold + softness, val);
            if (a > 1e-3) {
                canvas.blendDetail(x, y, a * 0.90, spotRgb, shadeTint, 0.0, 0.0,
                                   1.0, -1.0, -1.0, false, false, targetMeshId, clipToCoverage);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Fast 8-Connected Synchronized 5-Map UV Seam Dilation (>= 16 px bleed)
// -----------------------------------------------------------------------------

inline void dilateAtlasSeams(AtlasCanvas& canvas, int padPx = 16) {
    if (!canvas.isValid() || padPx <= 0) return;
    const int W = canvas.width, H = canvas.height;
    const int steps = std::clamp(padPx, 1, 64);
    const size_t n = size_t(W) * size_t(H);

    // Single-buffer BFS state (0 = empty, 1 = filled, 2 = queued) saves 16 MiB at 4K
    vector<uint8_t> state(n, 0);
    for (size_t i = 0; i < n; ++i) state[i] = canvas.coverage[i] ? uint8_t(1) : uint8_t(0);
    vector<int> frontier;
    frontier.reserve(n / 8);
    static constexpr int kDx[8] = {1, -1, 0, 0, 1, 1, -1, -1};
    static constexpr int kDy[8] = {0, 0, 1, -1, 1, -1, 1, -1};

    // Consistent 8-connected seeding so diagonal triangle corners dilate at step 0 without blur lag
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            size_t p = size_t(y) * size_t(W) + size_t(x);
            if (state[p] != 0) continue;
            for (int d = 0; d < 8; ++d) {
                int nx = x + kDx[d], ny = y + kDy[d];
                if (nx >= 0 && nx < W && ny >= 0 && ny < H && state[size_t(ny) * size_t(W) + size_t(nx)] == 1) {
                    state[p] = 2;
                    frontier.push_back(int(p));
                    break;
                }
            }
        }
    }

    vector<int> nextFrontier;
    vector<int> filledNow;
    filledNow.reserve(frontier.size());

    for (int step = 0; step < steps && !frontier.empty(); ++step) {
        nextFrontier.clear();
        filledNow.clear();

        for (int p : frontier) {
            int x = p % W, y = p / W;
            int cnt = 0;
            int bSum[4] = {}, sSum[4] = {}, oSum[4] = {}, mSum[4] = {};
            double nxSum = 0.0, nySum = 0.0, nzSum = 0.0;
            for (int d = 0; d < 8; ++d) {
                int nx = x + kDx[d], ny = y + kDy[d];
                if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
                size_t np = size_t(ny) * size_t(W) + size_t(nx);
                if (state[np] != 1) continue;
                size_t ni = np * 4;
                for (int c = 0; c < 4; ++c) {
                    bSum[c] += canvas.baseColor[ni + c];
                    sSum[c] += canvas.shadeColor[ni + c];
                    oSum[c] += canvas.ormMap[ni + c];
                    mSum[c] += canvas.outlineMask[ni + c];
                }
                nxSum += (double(canvas.normalMap[ni + 0]) / 255.0) * 2.0 - 1.0;
                nySum += (double(canvas.normalMap[ni + 1]) / 255.0) * 2.0 - 1.0;
                nzSum += (double(canvas.normalMap[ni + 2]) / 255.0) * 2.0 - 1.0;
                ++cnt;
            }
            if (cnt > 0) {
                const int half = cnt / 2;
                size_t di = size_t(p) * 4;
                for (int c = 0; c < 4; ++c) {
                    canvas.baseColor[di + c]   = static_cast<uint8_t>((bSum[c] + half) / cnt);
                    canvas.shadeColor[di + c]  = static_cast<uint8_t>((sSum[c] + half) / cnt);
                    canvas.ormMap[di + c]      = static_cast<uint8_t>((oSum[c] + half) / cnt);
                    canvas.outlineMask[di + c] = static_cast<uint8_t>((mSum[c] + half) / cnt);
                }
                V nn = unit({nxSum, nySum, (std::max)(1e-4, nzSum)});
                canvas.normalMap[di + 0] = detail::toU8(nn.x * 0.5 + 0.5);
                canvas.normalMap[di + 1] = detail::toU8(nn.y * 0.5 + 0.5);
                canvas.normalMap[di + 2] = detail::toU8(nn.z * 0.5 + 0.5);
                canvas.normalMap[di + 3] = 255;
                filledNow.push_back(p);
            }
        }
        for (int p : filledNow) {
            state[size_t(p)] = 1;
            int x = p % W, y = p / W;
            for (int d = 0; d < 8; ++d) {
                int nx = x + kDx[d], ny = y + kDy[d];
                if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
                size_t np = size_t(ny) * size_t(W) + size_t(nx);
                if (state[np] == 0) {
                    state[np] = 2;
                    nextFrontier.push_back(int(np));
                }
            }
        }
        frontier.swap(nextFrontier);
    }
}

// Atomic WIC PNG export of all 5 synchronized maps (stages all 5 via temp files + atomic replace with cleanup on error)
inline void exportCanvasPngs(const AtlasCanvas& canvas, const string& prefixPath, bool withAlpha = false) {
    if (prefixPath.empty()) {
        throw std::invalid_argument("tex_bake::exportCanvasPngs: prefixPath is empty");
    }
    if (!canvas.isValid()) {
        throw std::runtime_error("tex_bake::exportCanvasPngs: AtlasCanvas is uninitialized or invalid");
    }
    struct MapItem {
        string         dstPath;
        const uint8_t* data;
        bool           alpha;
    };
    const std::array<MapItem, 5> items = {{
        {prefixPath + "_BaseColor.png",   canvas.baseColor.data(),   withAlpha},
        {prefixPath + "_Shade.png",       canvas.shadeColor.data(),  false},
        {prefixPath + "_Normal.png",      canvas.normalMap.data(),   false},
        {prefixPath + "_ORM.png",         canvas.ormMap.data(),      false},
        {prefixPath + "_OutlineMask.png", canvas.outlineMask.data(), false}
    }};
    static std::atomic<uint64_t> batchSeq{0};
    const uint64_t seq = batchSeq.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
    const unsigned long pid = static_cast<unsigned long>(GetCurrentProcessId());
    const string tmpTag = ".tmp." + std::to_string(pid) + "." + std::to_string(seq);
    const string bakTag = ".bak." + std::to_string(pid) + "." + std::to_string(seq);

    std::array<string, 5> tmpPaths;
    std::array<string, 5> bakPaths;
    std::array<std::wstring, 5> tmpWide;
    std::array<std::wstring, 5> bakWide;
    std::array<std::wstring, 5> dstWide;
    std::array<bool, 5> created   = {false, false, false, false, false};
    std::array<bool, 5> backedUp  = {false, false, false, false, false};
    std::array<bool, 5> committed = {false, false, false, false, false};

    try {
        for (size_t i = 0; i < 5; ++i) {
            tmpPaths[i] = items[i].dstPath + tmpTag;
            bakPaths[i] = items[i].dstPath + bakTag;
            dstWide[i]  = png_detail::toWide(items[i].dstPath);
            tmpWide[i]  = png_detail::toWide(tmpPaths[i]);
            bakWide[i]  = png_detail::toWide(bakPaths[i]);
            savePngRGBA(tmpPaths[i], canvas.width, canvas.height, items[i].data, items[i].alpha);
            created[i] = true;
        }
        for (size_t i = 0; i < 5; ++i) {
            const DWORD dstAttrs = GetFileAttributesW(dstWide[i].c_str());
            if (dstAttrs != INVALID_FILE_ATTRIBUTES) {
                if ((dstAttrs & FILE_ATTRIBUTE_DIRECTORY) != 0) {
                    throw std::runtime_error("tex_bake::exportCanvasPngs: destination path is a directory: "
                                             + items[i].dstPath);
                }
                DWORD err = 0;
                if (!detail::moveFileWithRetryW(dstWide[i], bakWide[i], MOVEFILE_REPLACE_EXISTING, &err)) {
                    throw std::runtime_error("tex_bake::exportCanvasPngs: backup MoveFileExW failed (Win32 error "
                                             + std::to_string(err) + ") for " + items[i].dstPath);
                }
                backedUp[i] = true;
            }
            DWORD err = 0;
            if (!detail::moveFileWithRetryW(tmpWide[i], dstWide[i], MOVEFILE_REPLACE_EXISTING, &err)) {
                throw std::runtime_error("tex_bake::exportCanvasPngs: atomic MoveFileExW failed (Win32 error "
                                         + std::to_string(err) + ") for " + items[i].dstPath);
            }
            committed[i] = true;
            created[i] = false;
        }
    } catch (...) {
        for (size_t rev = 5; rev > 0; --rev) {
            const size_t i = rev - 1;
            if (committed[i] && backedUp[i]) {
                if (detail::moveFileWithRetryW(bakWide[i], dstWide[i], MOVEFILE_REPLACE_EXISTING)) {
                    backedUp[i] = false;
                    committed[i] = false;
                }
            } else if (committed[i]) {
                DeleteFileW(dstWide[i].c_str());
                committed[i] = false;
            } else if (backedUp[i]) {
                if (detail::moveFileWithRetryW(bakWide[i], dstWide[i], MOVEFILE_REPLACE_EXISTING)) {
                    backedUp[i] = false;
                }
            }
            if (created[i] && !tmpWide[i].empty()) {
                DeleteFileW(tmpWide[i].c_str());
                created[i] = false;
            }
        }
        throw;
    }
    for (size_t i = 0; i < 5; ++i) {
        if (backedUp[i] && !bakWide[i].empty()) {
            DeleteFileW(bakWide[i].c_str());
        }
    }
#else
    const unsigned long pid = static_cast<unsigned long>(::getpid());
    const string tmpTag = ".tmp." + std::to_string(pid) + "." + std::to_string(seq);
    const string bakTag = ".bak." + std::to_string(pid) + "." + std::to_string(seq);

    std::array<string, 5> tmpPaths;
    std::array<string, 5> bakPaths;
    std::array<bool, 5> created   = {false, false, false, false, false};
    std::array<bool, 5> backedUp  = {false, false, false, false, false};
    std::array<bool, 5> committed = {false, false, false, false, false};

    try {
        for (size_t i = 0; i < 5; ++i) {
            tmpPaths[i] = items[i].dstPath + tmpTag;
            bakPaths[i] = items[i].dstPath + bakTag;
            savePngRGBA(tmpPaths[i], canvas.width, canvas.height, items[i].data, items[i].alpha);
            created[i] = true;
        }
        for (size_t i = 0; i < 5; ++i) {
            std::error_code ec;
            if (std::filesystem::exists(items[i].dstPath, ec) && !ec) {
                if (std::filesystem::is_directory(items[i].dstPath, ec) && !ec) {
                    throw std::runtime_error("tex_bake::exportCanvasPngs: destination path is a directory: "
                                             + items[i].dstPath);
                }
                std::filesystem::rename(items[i].dstPath, bakPaths[i]);
                backedUp[i] = true;
            }
            std::filesystem::rename(tmpPaths[i], items[i].dstPath);
            committed[i] = true;
            created[i] = false;
        }
    } catch (...) {
        std::error_code ec;
        for (size_t rev = 5; rev > 0; --rev) {
            const size_t i = rev - 1;
            if (committed[i] && backedUp[i]) {
                std::filesystem::rename(bakPaths[i], items[i].dstPath, ec);
                if (!ec) {
                    backedUp[i] = false;
                    committed[i] = false;
                }
            } else if (committed[i]) {
                std::filesystem::remove(items[i].dstPath, ec);
                committed[i] = false;
            } else if (backedUp[i]) {
                std::filesystem::rename(bakPaths[i], items[i].dstPath, ec);
                if (!ec) backedUp[i] = false;
            }
            if (created[i] && !tmpPaths[i].empty()) {
                std::filesystem::remove(tmpPaths[i], ec);
                created[i] = false;
            }
        }
        throw;
    }
    for (size_t i = 0; i < 5; ++i) {
        if (backedUp[i] && !bakPaths[i].empty()) {
            std::error_code ec;
            std::filesystem::remove(bakPaths[i], ec);
        }
    }
#endif
}

} // namespace avatar::tex_bake

#endif // AVATAR_TEXTURE_BAKE_HPP
