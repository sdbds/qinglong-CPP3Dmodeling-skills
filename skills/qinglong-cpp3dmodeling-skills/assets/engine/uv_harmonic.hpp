#pragma once
#ifndef AVATAR_UV_HARMONIC_HPP
#define AVATAR_UV_HARMONIC_HPP
// Character-agnostic UV seam cutter, strictly-convex harmonic disk unwrapper,
// and binary-partition weighted atlas packer extracted for C++17 avatar pipelines.
#include "subdiv.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

namespace avatar {
namespace uv_engine {

struct Rect { int x = 0, y = 0, w = 0, h = 0; };

struct Chart {
    int part = 0, group = 0, component = 0;
    double area = 0.0;
    vector<Tri> tris;
    vector<std::array<V, 3>> uv;
    Rect box{};
};

struct DSU {
    Loop parent;
    explicit DSU(int n) : parent(n) { std::iota(parent.begin(), parent.end(), 0); }
    int root(int i) {
        while (i != parent[i]) { parent[i] = parent[parent[i]]; i = parent[i]; }
        return i;
    }
    void merge(int i, int j) {
        i = root(i); j = root(j);
        if (i != j) parent[(std::max)(i, j)] = (std::min)(i, j);
    }
};

struct Topology {
    struct EdgeSpan {
        int u = 0;
        int v = 0;
        int begin = 0;
        int end = 0;
    };
    vector<EdgeSpan> edges;       // Unique undirected edges sorted by packEdge(u, v)
    vector<int>      edgeCorners; // Flat CSR of corner indices (3*tri + localEdge), ascending per edge
    int              maxVert = -1;
    bool             sparseMode = false;
    vector<int>      activeVerts; // Sorted unique active vertex IDs when sparseMode == true
    vector<int>      nbrOffsets;  // Flat CSR offsets ([0 .. maxVert + 1] dense, or [0 .. activeVerts.size()] sparse)
    vector<int>      nbrIndices;  // Flat CSR deduplicated vertex neighbors (ascending per vertex, original IDs)

    explicit Topology(const vector<Tri>& tris) {
        const size_t nt = tris.size();
        if (nt == 0) return;

        struct CornerRec {
            uint64_t key;
            int      corner;
        };
        vector<CornerRec> recs;
        recs.reserve(nt * 3);
        int mv = -1;
        for (int i = 0; i < int(nt); ++i) {
            const auto& t = tris[size_t(i)];
            if (t[0] == t[1] || t[1] == t[2] || t[2] == t[0]) {
                throw std::runtime_error("degenerate UV triangle with repeated vertex index");
            }
            if (t[0] < 0 || t[1] < 0 || t[2] < 0) {
                throw std::runtime_error("negative vertex index in UV triangle");
            }
            mv = (std::max)(mv, (std::max)({t[0], t[1], t[2]}));
            for (int j = 0; j < 3; ++j) {
                int u = t[size_t(j)], v = t[size_t((j + 1) % 3)];
                recs.push_back({packEdge(u, v), 3 * i + j});
            }
        }
        std::sort(recs.begin(), recs.end(), [](const CornerRec& a, const CornerRec& b) {
            if (a.key != b.key) return a.key < b.key;
            return a.corner < b.corner;
        });

        maxVert = mv;
        // Compact sparse high vertex IDs (e.g. {0, 1, 10000000}) so we never allocate maxVert-sized arrays (P3-9).
        sparseMode = (size_t(mv) + 1 > (std::max)(size_t(4096), nt * 12));
        size_t nV = 0;
        if (sparseMode) {
            activeVerts.reserve(nt * 3);
            for (const auto& t : tris) {
                activeVerts.push_back(t[0]);
                activeVerts.push_back(t[1]);
                activeVerts.push_back(t[2]);
            }
            std::sort(activeVerts.begin(), activeVerts.end());
            activeVerts.erase(std::unique(activeVerts.begin(), activeVerts.end()), activeVerts.end());
            nV = activeVerts.size();
        } else {
            nV = size_t(mv) + 1;
        }
        auto slotOf = [&](int vertId) noexcept -> size_t {
            if (!sparseMode) return size_t(vertId);
            auto it = std::lower_bound(activeVerts.begin(), activeVerts.end(), vertId);
            return size_t(it - activeVerts.begin());
        };

        edges.reserve(recs.size() / 2 + 1);
        edgeCorners.reserve(recs.size());
        nbrOffsets.assign(nV + 1, 0);

        for (size_t lo = 0; lo < recs.size(); ) {
            size_t hi = lo + 1;
            while (hi < recs.size() && recs[hi].key == recs[lo].key) ++hi;
            const int u = int(recs[lo].key >> 32);
            const int v = int(recs[lo].key & 0xFFFFFFFFu);
            const int cBegin = int(edgeCorners.size());
            for (size_t k = lo; k < hi; ++k) edgeCorners.push_back(recs[k].corner);
            const int cEnd = int(edgeCorners.size());
            edges.push_back({u, v, cBegin, cEnd});
            nbrOffsets[slotOf(u) + 1]++;
            nbrOffsets[slotOf(v) + 1]++;
            lo = hi;
        }

        for (size_t i = 1; i <= nV; ++i) nbrOffsets[i] += nbrOffsets[i - 1];
        nbrIndices.resize(size_t(nbrOffsets[nV]));
        vector<int> writePos(nbrOffsets.begin(), nbrOffsets.begin() + std::ptrdiff_t(nV));
        for (const auto& es : edges) {
            nbrIndices[size_t(writePos[slotOf(es.u)]++)] = es.v;
            nbrIndices[size_t(writePos[slotOf(es.v)]++)] = es.u;
        }
    }

    size_t numSlots() const noexcept {
        return nbrOffsets.empty() ? size_t(0) : (nbrOffsets.size() - 1);
    }
    int lookupVertSlot(int u) const noexcept {
        if (u < 0 || u > maxVert) return -1;
        if (!sparseMode) return u;
        auto it = std::lower_bound(activeVerts.begin(), activeVerts.end(), u);
        if (it == activeVerts.end() || *it != u) return -1;
        return int(it - activeVerts.begin());
    }
    int neighborBegin(int u) const noexcept {
        const int s = lookupVertSlot(u);
        return (s >= 0) ? nbrOffsets[size_t(s)] : 0;
    }
    int neighborEnd(int u) const noexcept {
        const int s = lookupVertSlot(u);
        return (s >= 0) ? nbrOffsets[size_t(s) + 1] : 0;
    }
};

using Cut = std::set<Edge>;

struct OpenDisk {
    vector<Tri> faces;
    Loop original;
    Grid borders;
    OpenDisk(const Chart& chart, const Topology& graph, const Cut& cuts) {
        int n = int(chart.tris.size());
        if (n == 0) return;
        DSU v(3 * n);
        auto next = [](int a) { return a % 3 == 2 ? a - 2 : a + 1; };
        for (const auto& es : graph.edges) {
            const int cnt = es.end - es.begin;
            if (cnt > 2) {
                throw std::runtime_error("non-manifold UV edge (valence=" + std::to_string(cnt)
                    + ") between vertices " + std::to_string(es.u) + " and " + std::to_string(es.v));
            }
            if (cnt == 2 && !cuts.count(Edge{es.u, es.v})) {
                int a = graph.edgeCorners[size_t(es.begin)];
                int b = graph.edgeCorners[size_t(es.begin + 1)];
                int ua = chart.tris[size_t(a / 3)][size_t(a % 3)];
                int va = chart.tris[size_t(a / 3)][size_t((a % 3 + 1) % 3)];
                int ub = chart.tris[size_t(b / 3)][size_t(b % 3)];
                int vb = chart.tris[size_t(b / 3)][size_t((b % 3 + 1) % 3)];
                if (ua == ub && va == vb) {
                    throw std::runtime_error("opposite-winding neighbor triangles across edge ("
                        + std::to_string(es.u) + ", " + std::to_string(es.v) + ")");
                }
                v.merge(a, next(b));
                v.merge(next(a), b);
            }
        }
        Loop compact(size_t(3 * n), -1);
        faces.resize(size_t(n));
        for (int i = 0; i < 3 * n; ++i) {
            auto& id = compact[size_t(v.root(i))];
            if (id < 0) { id = int(original.size()); original.push_back(chart.tris[size_t(i / 3)][size_t(i % 3)]); }
            faces[size_t(i / 3)][size_t(i % 3)] = id;
        }
        const int nOrig = int(original.size());
        vector<int> walk(size_t(nOrig), -1);
        vector<int> inDeg(size_t(nOrig), 0);
        for (const auto& es : graph.edges) {
            const int cnt = es.end - es.begin;
            if (cnt == 1 || cuts.count(Edge{es.u, es.v})) {
                for (int ci = es.begin; ci < es.end; ++ci) {
                    int a = graph.edgeCorners[size_t(ci)];
                    int x = compact[size_t(v.root(a))], y = compact[size_t(v.root(next(a)))];
                    if (x == y) throw std::runtime_error("degenerate zero-length UV perimeter edge");
                    if (walk[size_t(x)] >= 0 || inDeg[size_t(y)] > 0) {
                        throw std::runtime_error("branched or bowtie UV perimeter at vertex " + std::to_string(original[size_t(x)]));
                    }
                    walk[size_t(x)] = y;
                    inDeg[size_t(y)]++;
                }
            }
        }
        for (int start = 0; start < nOrig; ++start) {
            if (walk[size_t(start)] < 0) continue;
            int x = start;
            Loop contour;
            do {
                contour.push_back(x);
                int y = walk[size_t(x)];
                if (y < 0) {
                    throw std::runtime_error("unclosed UV perimeter at vertex " + std::to_string(original[size_t(x)]));
                }
                walk[size_t(x)] = -1;
                x = y;
            } while (x != start);
            borders.push_back(std::move(contour));
        }
    }
};

struct GeodesicPaths {
    vector<int> prev;
    vector<double> dist;
    int farthest = -1;
    bool sparse = false;
    vector<int> activeVerts;

    int slotOf(int u) const noexcept {
        if (u < 0) return -1;
        if (!sparse) return (size_t(u) < prev.size()) ? u : -1;
        auto it = std::lower_bound(activeVerts.begin(), activeVerts.end(), u);
        if (it == activeVerts.end() || *it != u) return -1;
        return int(it - activeVerts.begin());
    }
    double distOf(int u) const noexcept {
        const int s = slotOf(u);
        return (s >= 0 && size_t(s) < dist.size()) ? dist[size_t(s)] : std::numeric_limits<double>::infinity();
    }
    int prevOf(int u) const noexcept {
        const int s = slotOf(u);
        return (s >= 0 && size_t(s) < prev.size()) ? prev[size_t(s)] : -1;
    }

    GeodesicPaths(const Mesh& m, const Topology& g, const Loop& starts)
        : sparse(g.sparseMode) {
        const int vn = m.num();
        const double inf = std::numeric_limits<double>::infinity();
        if (vn <= 0) return;
        const size_t nSlots = sparse ? g.numSlots() : size_t(vn);
        if (sparse) activeVerts = g.activeVerts;
        prev.assign(nSlots, -1);
        dist.assign(nSlots, inf);
        if (nSlots == 0) return;

        auto vertSlot = [&](int u) noexcept -> int {
            if (!sparse) return (u >= 0 && u < vn) ? u : -1;
            const int s = g.lookupVertSlot(u);
            return (s >= 0 && size_t(s) < nSlots) ? s : -1;
        };

        using Step = std::pair<double, int>;
        std::priority_queue<Step, vector<Step>, std::greater<Step>> todo;
        for (int x : starts) {
            if (x < 0 || x >= vn) continue;
            const int sx = vertSlot(x);
            if (sx < 0) continue;
            if (dist[size_t(sx)] == 0.0) continue;
            dist[size_t(sx)] = 0.0;
            prev[size_t(sx)] = -1;
            todo.push({0.0, x});
        }
        while (!todo.empty()) {
            auto [d, u] = todo.top();
            todo.pop();
            const int su = vertSlot(u);
            if (su < 0 || d > dist[size_t(su)]) continue;
            farthest = u;
            const int nBegin = sparse ? g.nbrOffsets[size_t(su)] : g.neighborBegin(u);
            const int nEnd   = sparse ? g.nbrOffsets[size_t(su) + 1] : g.neighborEnd(u);
            if (nBegin >= nEnd) continue;
            const V& pu = m.p[size_t(u)];
            for (int ni = nBegin; ni < nEnd; ++ni) {
                int j = g.nbrIndices[size_t(ni)];
                if (j < 0 || j >= vn) continue;
                const int sj = vertSlot(j);
                if (sj < 0) continue;
                double d2 = mag2(m.p[size_t(j)] - pu);
                double w = (std::isfinite(d2) && d2 > 0.0) ? std::sqrt(d2) : 0.0;
                double cost = d + (std::max)(1e-12, w);
                if (cost < dist[size_t(sj)]) {
                    dist[size_t(sj)] = cost;
                    prev[size_t(sj)] = u;
                    todo.push({cost, j});
                }
            }
        }
    }
    void trace(int x, Cut& cut, Loop* visitedVerts = nullptr) const {
        const int limit = int(prev.size());
        int sx = slotOf(x);
        if (sx < 0 || sx >= limit) return;
        if (visitedVerts) visitedVerts->push_back(x);
        int steps = 0;
        while (sx >= 0 && sx < limit && prev[size_t(sx)] != -1 && steps++ < limit) {
            int p = prev[size_t(sx)];
            cut.insert(edge(x, p));
            x = p;
            if (visitedVerts) visitedVerts->push_back(x);
            sx = slotOf(x);
        }
    }
};

inline double det2(V a, V b, V c) { return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x); }

// Strictly convex CCW square boundary in [0, 1]^2 matching OpenDisk interior boundary winding.
inline V convexSquareBoundary(double u, double bow) {
    bow = std::isfinite(bow) ? std::clamp(bow, 1e-4, 0.16) : 0.026;
    if (!std::isfinite(u)) u = 0.0;
    u = std::fmod(u, 4.0);
    if (u < 0.0) u += 4.0;
    int side = (std::min)(3, int(u));
    double t = u - side;
    // Bottom edge (left -> right), bowed slightly outward toward y = 0
    V v{bow + t * (1.0 - 2.0 * bow), bow * (1.0 - 4.0 * t * (1.0 - t)), 0.0};
    // Rotate counter-clockwise 90 degrees around (0.5, 0.5): (x, y) -> (1 - y, x)
    for (int j = 0; j < side; ++j) v = {1.0 - v.y, v.x, 0.0};
    return v;
}

namespace detail {

inline void validateChartVertices(const Mesh& m, const Chart& ch) {
    const int vn = m.num();
    for (const auto& t : ch.tris) {
        for (int idx : t) {
            if (idx < 0 || idx >= vn) {
                throw std::runtime_error(m.name + " UV triangle vertex index out of range: " + std::to_string(idx));
            }
            const V& vp = m.p[idx];
            if (!std::isfinite(vp.x) || !std::isfinite(vp.y) || !std::isfinite(vp.z)) {
                throw std::runtime_error(m.name + " non-finite 3D vertex in UV chart at " + std::to_string(idx));
            }
        }
    }
}

inline int diskEulerChi(const OpenDisk& d) {
    const int vCnt = int(d.original.size());
    const int fCnt = int(d.faces.size());
    size_t bndEdges = 0;
    for (const auto& b : d.borders) bndEdges += b.size();
    const int eCnt = int((3 * size_t(fCnt) + bndEdges) / 2);
    return vCnt - eCnt + fCnt;
}

struct DiskIntEdge {
    int u = -1, v = -1;
    int f0 = -1, f1 = -1;
    double len = 1e-12;
    bool inCotree = false;
};

inline void extractDiskInteriorEdgesInto(const Mesh& m, const OpenDisk& d,
                                         vector<std::pair<uint64_t, int>>& he,
                                         vector<DiskIntEdge>& out) {
    const int fCnt = int(d.faces.size());
    he.clear();
    if (he.capacity() < size_t(fCnt) * 3) he.reserve(size_t(fCnt) * 3);
    for (int fi = 0; fi < fCnt; ++fi) {
        const auto& f = d.faces[fi];
        for (int j = 0; j < 3; ++j) {
            he.push_back({packEdge(f[j], f[(j + 1) % 3]), fi});
        }
    }
    std::sort(he.begin(), he.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    out.clear();
    if (out.capacity() < he.size() / 2) out.reserve(he.size() / 2);
    for (size_t lo = 0; lo < he.size(); ) {
        size_t hi = lo + 1;
        while (hi < he.size() && he[hi].first == he[lo].first) ++hi;
        if (hi - lo == 2) {
            int u = int(he[lo].first >> 32);
            int v = int(he[lo].first & 0xFFFFFFFFu);
            double d2 = mag2(m.p[d.original[u]] - m.p[d.original[v]]);
            double w = (std::isfinite(d2) && d2 > 0.0) ? std::sqrt(d2) : 0.0;
            out.push_back({u, v, he[lo].second, he[lo + 1].second, (std::max)(1e-12, w), false});
        }
        lo = hi;
    }
}

inline vector<DiskIntEdge> extractDiskInteriorEdges(const Mesh& m, const OpenDisk& d) {
    vector<std::pair<uint64_t, int>> he;
    vector<DiskIntEdge> out;
    extractDiskInteriorEdgesInto(m, d, he, out);
    return out;
}

inline OpenDisk openToDiskValidated(const Mesh& m, const Chart& ch, const Topology& graph,
                                    bool forceSlitDeepCap, bool preValidated) {
    Cut cuts;
    if (ch.tris.empty()) return OpenDisk(ch, graph, cuts);
    if (!preValidated) validateChartVertices(m, ch);
    OpenDisk disk(ch, graph, cuts);

    // Verify dual-face connectivity: openToDisk operates on a single connected component
    // (unwrapHarmonic() pre-splits components via splitAndOrientComponents).
    const int initFaces = int(ch.tris.size());
    if (initFaces > 1) {
        DSU faceDsu(initFaces);
        int compCount = initFaces;
        for (const auto& es : graph.edges) {
            if (es.end - es.begin == 2) {
                const int f0 = graph.edgeCorners[size_t(es.begin)] / 3;
                const int f1 = graph.edgeCorners[size_t(es.begin + 1)] / 3;
                if (f0 >= 0 && f0 < initFaces && f1 >= 0 && f1 < initFaces) {
                    const int r0 = faceDsu.root(f0);
                    const int r1 = faceDsu.root(f1);
                    if (r0 != r1) {
                        faceDsu.merge(r0, r1);
                        --compCount;
                    }
                }
            }
        }
        if (compCount != 1) {
            throw std::runtime_error("openToDisk requires a single connected component");
        }
    }

    if (disk.borders.empty()) {
        int start = GeodesicPaths(m, graph, {ch.tris.front()[0]}).farthest;
        GeodesicPaths path(m, graph, {start});
        path.trace(path.farthest, cuts);
        if (cuts.empty()) {
            cuts.insert(edge(ch.tris.front()[0], ch.tris.front()[1]));
        }
        // Guarantee a >=2-edge open slit so perimeter b.size() >= 4 (prevents 2-vertex slit on tetrahedra)
        if (cuts.size() == 1) {
            Edge e0 = *cuts.begin();
            int bestU = -1, bestW = -1;
            double bestLen2 = -1.0;
            for (int endV : {e0.first, e0.second}) {
                int other = (endV == e0.first) ? e0.second : e0.first;
                for (int ni = graph.neighborBegin(endV), nEnd = graph.neighborEnd(endV); ni < nEnd; ++ni) {
                    int w = graph.nbrIndices[size_t(ni)];
                    if (w == other || w == endV) continue;
                    double l2 = mag2(m.p[size_t(w)] - m.p[size_t(endV)]);
                    if (l2 > bestLen2) { bestLen2 = l2; bestU = endV; bestW = w; }
                }
            }
            if (bestU >= 0 && bestW >= 0) cuts.insert(edge(bestU, bestW));
        }
        disk = OpenDisk(ch, graph, cuts);
    } else if (disk.borders.size() == 1 && forceSlitDeepCap) {
        Loop seeds;
        seeds.reserve(disk.borders[0].size());
        for (int i : disk.borders[0]) seeds.push_back(disk.original[i]);
        GeodesicPaths path(m, graph, seeds);
        path.trace(path.farthest, cuts);
        disk = OpenDisk(ch, graph, cuts);
    }

    const double inf = std::numeric_limits<double>::infinity();
    using Step = std::pair<double, int>;

    // Hoisted scratch containers reused across multi-boundary & genus-reduction iterations (OPT-5).
    vector<std::pair<uint64_t, int>> heScratch;
    vector<DiskIntEdge> intEdges;
    vector<int> csrOff, csrNbr, csrCur, csrAux, orderScratch, prevV, prevE;
    vector<double> csrW, distScratch;

    // Unified topology-reduction loop:
    //   1) Merge multiple boundary loops along a strict geodesic forest (adding traced intermediate
    //      vertices to seeds before each step so cuts never form a separating cycle).
    //   2) Check Euler characteristic chi = V - E + F; while chi < 1 (genus >= 1 handles/tunnels),
    //      find a shortest non-separating homology cut via primal/dual Tree-Cotree complement.
    for (int iter = 0; iter < 64; ++iter) {
        if (disk.borders.size() > 1) {
            const int vn = int(disk.original.size());
            extractDiskInteriorEdgesInto(m, disk, heScratch, intEdges);
            csrOff.assign(size_t(vn) + 1, 0);
            for (const auto& ie : intEdges) {
                csrOff[size_t(ie.u) + 1]++;
                csrOff[size_t(ie.v) + 1]++;
            }
            for (int i = 1; i <= vn; ++i) csrOff[size_t(i)] += csrOff[size_t(i - 1)];
            const size_t adjTot = size_t(csrOff[size_t(vn)]);
            csrNbr.resize(adjTot);
            csrW.resize(adjTot);
            csrCur.assign(csrOff.begin(), csrOff.begin() + std::ptrdiff_t(vn));
            for (const auto& ie : intEdges) {
                const int pU = csrCur[size_t(ie.u)]++;
                csrNbr[size_t(pU)] = ie.v;
                csrW[size_t(pU)]   = ie.len;
                const int pV = csrCur[size_t(ie.v)]++;
                csrNbr[size_t(pV)] = ie.u;
                csrW[size_t(pV)]   = ie.len;
            }
            auto loops = disk.borders;
            std::sort(loops.begin(), loops.end(), [](const Loop& a, const Loop& b) { return a.size() > b.size(); });
            Loop seeds = loops[0];
            distScratch.assign(size_t(vn), inf);
            prevV.assign(size_t(vn), -1);
            for (int step = 1; step < int(loops.size()); ++step) {
                std::fill(distScratch.begin(), distScratch.end(), inf);
                std::fill(prevV.begin(), prevV.end(), -1);
                std::priority_queue<Step, vector<Step>, std::greater<Step>> pq;
                for (int s : seeds) {
                    if (s >= 0 && s < vn && distScratch[size_t(s)] > 0.0) {
                        distScratch[size_t(s)] = 0.0;
                        pq.push({0.0, s});
                    }
                }
                while (!pq.empty()) {
                    auto [du, u] = pq.top();
                    pq.pop();
                    if (du > distScratch[size_t(u)]) continue;
                    for (int e = csrOff[size_t(u)], eEnd = csrOff[size_t(u + 1)]; e < eEnd; ++e) {
                        const int v = csrNbr[size_t(e)];
                        const double cost = du + csrW[size_t(e)];
                        if (cost < distScratch[size_t(v)]) {
                            distScratch[size_t(v)] = cost;
                            prevV[size_t(v)] = u;
                            pq.push({cost, v});
                        }
                    }
                }
                int end = -1, choice = step;
                double best = inf;
                for (int j = step; j < int(loops.size()); ++j) {
                    for (int x : loops[j]) {
                        if (x >= 0 && x < vn && distScratch[size_t(x)] < best) {
                            best = distScratch[size_t(x)];
                            end = x;
                            choice = j;
                        }
                    }
                }
                if (end < 0 || !std::isfinite(best)) {
                    throw std::runtime_error(m.name + " disconnected chart component in openToDisk");
                }
                // Trace cut path and add ALL intermediate vertices into seeds so subsequent steps
                // form a strict forest (never a separating cycle).
                int cur = end;
                int guard = 0;
                seeds.push_back(cur);
                while (cur >= 0 && prevV[size_t(cur)] >= 0 && guard++ < vn) {
                    int p = prevV[size_t(cur)];
                    cuts.insert(edge(disk.original[size_t(cur)], disk.original[size_t(p)]));
                    cur = p;
                    seeds.push_back(cur);
                }
                std::swap(loops[choice], loops[step]);
                for (int x : loops[step]) seeds.push_back(x);
            }
            disk = OpenDisk(ch, graph, cuts);
        }

        if (disk.borders.size() == 1 && diskEulerChi(disk) >= 1) {
            return disk;
        }

        if (disk.borders.size() == 1 && diskEulerChi(disk) < 1) {
            // Genus >= 1 handle/tunnel detected: primal/dual Tree-Cotree homology cut.
            const int vn = int(disk.original.size());
            const int fCnt = int(disk.faces.size());
            extractDiskInteriorEdgesInto(m, disk, heScratch, intEdges);
            // Build max-length dual spanning tree (cotree T*) so shortest edges stay in primal complement G_cut
            orderScratch.resize(intEdges.size());
            std::iota(orderScratch.begin(), orderScratch.end(), 0);
            std::sort(orderScratch.begin(), orderScratch.end(), [&](int a, int b) {
                return intEdges[size_t(a)].len > intEdges[size_t(b)].len;
            });
            DSU dualDsu(fCnt);
            int cotreeCount = 0;
            for (int ei : orderScratch) {
                int r0 = dualDsu.root(intEdges[size_t(ei)].f0);
                int r1 = dualDsu.root(intEdges[size_t(ei)].f1);
                if (r0 != r1) {
                    dualDsu.merge(r0, r1);
                    intEdges[size_t(ei)].inCotree = true;
                    cotreeCount++;
                }
            }
            if (cotreeCount != fCnt - 1) {
                throw std::runtime_error(m.name + " disconnected chart component in openToDisk");
            }

            csrOff.assign(size_t(vn) + 1, 0);
            for (int ei = 0; ei < int(intEdges.size()); ++ei) {
                if (intEdges[size_t(ei)].inCotree) continue;
                csrOff[size_t(intEdges[size_t(ei)].u) + 1]++;
                csrOff[size_t(intEdges[size_t(ei)].v) + 1]++;
            }
            for (int i = 1; i <= vn; ++i) csrOff[size_t(i)] += csrOff[size_t(i - 1)];
            const size_t cutTot = size_t(csrOff[size_t(vn)]);
            csrNbr.resize(cutTot);
            csrAux.resize(cutTot);
            csrCur.assign(csrOff.begin(), csrOff.begin() + std::ptrdiff_t(vn));
            for (int ei = 0; ei < int(intEdges.size()); ++ei) {
                if (intEdges[size_t(ei)].inCotree) continue;
                const int pU = csrCur[size_t(intEdges[size_t(ei)].u)]++;
                csrNbr[size_t(pU)] = intEdges[size_t(ei)].v;
                csrAux[size_t(pU)] = ei;
                const int pV = csrCur[size_t(intEdges[size_t(ei)].v)]++;
                csrNbr[size_t(pV)] = intEdges[size_t(ei)].u;
                csrAux[size_t(pV)] = ei;
            }

            distScratch.assign(size_t(vn), inf);
            prevV.assign(size_t(vn), -1);
            prevE.assign(size_t(vn), -1);
            std::priority_queue<Step, vector<Step>, std::greater<Step>> pq;
            for (int bv : disk.borders[0]) {
                if (bv >= 0 && bv < vn && distScratch[size_t(bv)] > 0.0) {
                    distScratch[size_t(bv)] = 0.0;
                    pq.push({0.0, bv});
                }
            }
            while (!pq.empty()) {
                auto [du, u] = pq.top();
                pq.pop();
                if (du > distScratch[size_t(u)]) continue;
                for (int k = csrOff[size_t(u)], kEnd = csrOff[size_t(u + 1)]; k < kEnd; ++k) {
                    const int v = csrNbr[size_t(k)];
                    const int ei = csrAux[size_t(k)];
                    const double cost = du + intEdges[size_t(ei)].len;
                    if (cost < distScratch[size_t(v)]) {
                        distScratch[size_t(v)] = cost;
                        prevV[size_t(v)] = u;
                        prevE[size_t(v)] = ei;
                        pq.push({cost, v});
                    }
                }
            }

            int bestEi = -1;
            double bestCost = inf;
            for (int ei = 0; ei < int(intEdges.size()); ++ei) {
                if (intEdges[size_t(ei)].inCotree) continue;
                int u = intEdges[size_t(ei)].u, v = intEdges[size_t(ei)].v;
                if (prevE[size_t(u)] == ei || prevE[size_t(v)] == ei) continue;
                if (!std::isfinite(distScratch[size_t(u)]) || !std::isfinite(distScratch[size_t(v)])) continue;
                double c = distScratch[size_t(u)] + intEdges[size_t(ei)].len + distScratch[size_t(v)];
                if (c < bestCost) {
                    bestCost = c;
                    bestEi = ei;
                }
            }
            if (bestEi < 0) {
                throw std::runtime_error(m.name + " failed to find non-separating homology cut in openToDisk");
            }
            cuts.insert(edge(disk.original[size_t(intEdges[size_t(bestEi)].u)],
                             disk.original[size_t(intEdges[size_t(bestEi)].v)]));
            for (int startV : {intEdges[size_t(bestEi)].u, intEdges[size_t(bestEi)].v}) {
                int cur = startV;
                int guard = 0;
                while (cur >= 0 && prevV[size_t(cur)] >= 0 && guard++ < vn) {
                    cuts.insert(edge(disk.original[size_t(cur)], disk.original[size_t(prevV[size_t(cur)])]));
                    cur = prevV[size_t(cur)];
                }
            }
            disk = OpenDisk(ch, graph, cuts);
        } else {
            break;
        }
    }
    return disk;
}

} // namespace detail

// Automatically cuts a closed shell, deep cap, multi-boundary tube, or high-genus handle/tunnel
// surface into a single topological disk (borders == 1 and Euler characteristic chi == 1).
inline OpenDisk openToDisk(const Mesh& m, const Chart& ch, const Topology& graph, bool forceSlitDeepCap = false) {
    return detail::openToDiskValidated(m, ch, graph, forceSlitDeepCap, false);
}

namespace detail {

// Orient each connected triangle component consistently in-place (may swap tris[nb][1] and tris[nb][2]
// to fix opposite-winding neighbors); returns the list of connected triangle index lists.
inline vector<Loop> splitAndOrientComponents(vector<Tri>& tris, const string& name) {
    const int nt = int(tris.size());
    if (nt == 0) return {};

    struct TriEdgeRef {
        uint64_t key;
        int      tri;
        int      slot;
    };
    vector<TriEdgeRef> he;
    he.reserve(size_t(nt) * 3);
    for (int i = 0; i < nt; ++i) {
        const auto& t = tris[size_t(i)];
        if (t[0] == t[1] || t[1] == t[2] || t[2] == t[0]) {
            throw std::runtime_error(name + " degenerate UV triangle with repeated vertex index");
        }
        if (t[0] < 0 || t[1] < 0 || t[2] < 0) {
            throw std::runtime_error(name + " negative vertex index in UV triangle");
        }
        for (int j = 0; j < 3; ++j) {
            he.push_back({packEdge(t[size_t(j)], t[size_t((j + 1) % 3)]), i, j});
        }
    }
    std::sort(he.begin(), he.end(), [](const TriEdgeRef& a, const TriEdgeRef& b) {
        if (a.key != b.key) return a.key < b.key;
        if (a.tri != b.tri) return a.tri < b.tri;
        return a.slot < b.slot;
    });

    // Direct flat per-triangle neighbor table (-1 = boundary, -2 = non-manifold valence > 2)
    vector<std::array<int, 3>> nbTri(size_t(nt), {-1, -1, -1});
    for (size_t lo = 0; lo < he.size(); ) {
        size_t hi = lo + 1;
        while (hi < he.size() && he[hi].key == he[lo].key) ++hi;
        const size_t cnt = hi - lo;
        if (cnt == 2) {
            const int t0 = he[lo].tri,     s0 = he[lo].slot;
            const int t1 = he[lo + 1].tri, s1 = he[lo + 1].slot;
            nbTri[size_t(t0)][size_t(s0)] = t1;
            nbTri[size_t(t1)][size_t(s1)] = t0;
        } else if (cnt > 2) {
            for (size_t k = lo; k < hi; ++k) {
                nbTri[size_t(he[k].tri)][size_t(he[k].slot)] = -2;
            }
        }
        lo = hi;
    }

    vector<bool> seen(size_t(nt), false);
    vector<Loop> comps;
    for (int start = 0; start < nt; ++start) {
        if (seen[size_t(start)]) continue;
        Loop comp{start};
        seen[size_t(start)] = true;
        for (size_t q = 0; q < comp.size(); ++q) {
            int tIdx = comp[q];
            for (int j = 0; j < 3; ++j) {
                int u = tris[size_t(tIdx)][size_t(j)], v = tris[size_t(tIdx)][size_t((j + 1) % 3)];
                int nb = nbTri[size_t(tIdx)][size_t(j)];
                if (nb == -2) {
                    throw std::runtime_error(name + " non-manifold UV edge between vertices "
                        + std::to_string(u) + " and " + std::to_string(v));
                }
                if (nb < 0) continue;
                // Find matching edge in nb
                bool sameDir = false;
                for (int k = 0; k < 3; ++k) {
                    int nu = tris[size_t(nb)][size_t(k)], nv = tris[size_t(nb)][size_t((k + 1) % 3)];
                    if (nu == u && nv == v) { sameDir = true; break; }
                    if (nu == v && nv == u) { sameDir = false; break; }
                }
                if (!seen[size_t(nb)]) {
                    if (sameDir) {
                        std::swap(tris[size_t(nb)][1], tris[size_t(nb)][2]);
                        std::swap(nbTri[size_t(nb)][0], nbTri[size_t(nb)][2]);
                    }
                    seen[size_t(nb)] = true;
                    comp.push_back(nb);
                } else if (sameDir) {
                    throw std::runtime_error(name + " non-orientable UV chart component");
                }
            }
        }
        comps.push_back(std::move(comp));
    }
    return comps;
}

inline void solveSingleDiskHarmonic(Chart& ch, const Mesh& m, bool forceSlitDeepCap, bool preValidated = false) {
    if (!preValidated) validateChartVertices(m, ch);
    Topology graph(ch.tris);
    OpenDisk d = openToDiskValidated(m, ch, graph, forceSlitDeepCap, true);
    if (d.borders.size() != 1 || diskEulerChi(d) != 1)
        throw std::runtime_error(m.name + " could not open to single disk: borders="
            + std::to_string(d.borders.size()) + " chi=" + std::to_string(diskEulerChi(d)));
    const auto& b = d.borders[0];
    if (b.size() < 3)
        throw std::runtime_error(m.name + " degenerate UV boundary loop");
    const int n = int(d.original.size());

    // Scale-invariant harmonic edge weights normalized by mean squared edge length.
    // Deduplicate undirected disk edges first and evaluate mag2() ONCE per unique edge (OPT-5).
    vector<uint64_t> heKeys;
    heKeys.reserve(d.faces.size() * 3);
    for (const auto& t : d.faces) for (int j = 0; j < 3; ++j) {
        int u = t[j], v = t[(j + 1) % 3];
        if (u != v) heKeys.push_back(packEdge(u, v));
    }
    std::sort(heKeys.begin(), heKeys.end());
    struct UniqueEdgeRec {
        uint64_t key;
        double   len2;
    };
    vector<UniqueEdgeRec> uniqueEdges;
    uniqueEdges.reserve(heKeys.size() / 2 + 1);
    double sumLen2 = 0.0;
    size_t edgeCnt = 0;
    for (size_t lo = 0; lo < heKeys.size(); ) {
        size_t hi = lo + 1;
        while (hi < heKeys.size() && heKeys[hi] == heKeys[lo]) ++hi;
        const uint64_t key = heKeys[lo];
        const int u = int(key >> 32);
        const int v = int(key & 0xFFFFFFFFu);
        const double l2 = mag2(m.p[d.original[size_t(u)]] - m.p[d.original[size_t(v)]]);
        const size_t mult = hi - lo;
        sumLen2 += l2 * double(mult);
        edgeCnt += mult;
        uniqueEdges.push_back({key, l2});
        lo = hi;
    }

    double meanLen2 = (edgeCnt > 0 && std::isfinite(sumLen2)) ? (sumLen2 / double(edgeCnt)) : 1.0;
    double eps = (std::max)(1e-12, meanLen2 * 1e-3);
    double scaleRef = (std::max)(1e-12, meanLen2);

    auto buildAndSolve = [&](bool uniformTutte) -> bool {
        auto weightFromLen2 = [&](double len2, double& outW) -> bool {
            if (uniformTutte) {
                outW = 1.0;
                return true;
            }
            double w = std::pow((len2 + eps) / scaleRef, -0.55);
            if (!std::isfinite(w) || w <= 0.0) return false;
            outW = w;
            return true;
        };
        auto lookupEdgeLen2 = [&](int u, int v) -> double {
            const uint64_t key = packEdge(u, v);
            auto it = std::lower_bound(uniqueEdges.begin(), uniqueEdges.end(), key,
                                       [](const UniqueEdgeRec& rec, uint64_t k) { return rec.key < k; });
            if (it != uniqueEdges.end() && it->key == key) return it->len2;
            return mag2(m.p[d.original[size_t(u)]] - m.p[d.original[size_t(v)]]);
        };

        vector<bool> fixed(n, false);
        vector<double> bSteps(b.size(), 1.0);
        double rawLen = 0.0;
        for (int i = 0; i < int(b.size()); ++i) {
            int j = b[size_t(i)], k = at(b, i + 1);
            fixed[size_t(j)] = true;
            double wRaw = 1.0;
            if (!weightFromLen2(lookupEdgeLen2(j, k), wRaw)) return false;
            double wjk = (std::max)(1e-12, wRaw);
            double stepLen = std::pow(1.0 / wjk, 0.72);
            bSteps[size_t(i)] = (std::isfinite(stepLen) && stepLen > 0.0) ? stepLen : 0.0;
            rawLen += bSteps[size_t(i)];
        }
        vector<double> arc(b.size(), 0.0);
        double length = 0.0;
        if (rawLen <= 1e-30 || !std::isfinite(rawLen)) {
            length = double(b.size());
            for (int i = 0; i < int(b.size()); ++i) arc[size_t(i)] = double(i);
        } else {
            // Enforce minimum boundary edge arc-length step >= 1e-12 * totalLen so micro-edges never collapse UVs (P2-7).
            const double minStep = (std::max)(1.0001e-12 * rawLen, 1e-30);
            for (int i = 0; i < int(b.size()); ++i) {
                arc[size_t(i)] = length;
                length += (std::max)(minStep, bSteps[size_t(i)]);
            }
        }

        Loop freeVerts;
        Loop freeIdx(n, -1);
        for (int i = 0; i < n; ++i) {
            if (!fixed[i]) {
                freeIdx[i] = int(freeVerts.size());
                freeVerts.push_back(i);
            }
        }
        const int nf = int(freeVerts.size());

        // Build cache-friendly SPD graph Laplacian CSR directly from deduplicated undirected edges
        // (reuses cached len2 from uniqueEdges and stores fixed-boundary coupling in flat CSR).
        struct DirEdge {
            int row;
            int nbr;
            double w;
        };
        vector<DirEdge> dirEdges;
        dirEdges.reserve(uniqueEdges.size() * 2);
        for (const auto& ue : uniqueEdges) {
            const int u = int(ue.key >> 32);
            const int v = int(ue.key & 0xFFFFFFFFu);
            const int fu = freeIdx[size_t(u)];
            const int fv = freeIdx[size_t(v)];
            if (fu < 0 && fv < 0) continue;
            double w = 1.0;
            if (!weightFromLen2(ue.len2, w)) return false;
            if (fu >= 0) dirEdges.push_back({fu, v, w});
            if (fv >= 0) dirEdges.push_back({fv, u, w});
        }
        std::sort(dirEdges.begin(), dirEdges.end(), [](const DirEdge& a, const DirEdge& b) {
            if (a.row != b.row) return a.row < b.row;
            return a.nbr < b.nbr;
        });

        vector<double> diag(nf, 0.0), invDiag(nf, 0.0);
        vector<int> rowPtr(nf + 1, 0), colIdx;
        vector<double> colVal;
        vector<int> fixedPtr(nf + 1, 0), fixedCol;
        vector<double> fixedVal;
        colIdx.reserve(dirEdges.size());
        colVal.reserve(dirEdges.size());
        size_t deIdx = 0;
        const size_t deCount = dirEdges.size();
        for (int r = 0; r < nf; ++r) {
            double dSum = 0.0;
            while (deIdx < deCount && dirEdges[deIdx].row == r) {
                const int j = dirEdges[deIdx].nbr;
                const double w = dirEdges[deIdx].w;
                ++deIdx;
                while (deIdx < deCount && dirEdges[deIdx].row == r && dirEdges[deIdx].nbr == j) {
                    ++deIdx;
                }
                dSum += w;
                if (freeIdx[j] >= 0) {
                    colIdx.push_back(freeIdx[j]);
                    colVal.push_back(w);
                } else {
                    fixedCol.push_back(j);
                    fixedVal.push_back(w);
                }
            }
            rowPtr[r + 1] = int(colIdx.size());
            fixedPtr[r + 1] = int(fixedCol.size());
            if (!std::isfinite(dSum) || dSum <= 1e-30) return false;
            diag[r] = dSum;
            invDiag[r] = 1.0 / dSum;
        }

        // Hoist PCG workspace buffers outside the bow loop so capacity is reused across bows.
        vector<double> rU(nf), zU(nf), pU(nf), ApU(nf);
        vector<double> rV(nf), zV(nf), pV(nf), ApV(nf);

        auto solvePCG2 = [&](const vector<double>& rhsU, vector<double>& xU,
                             const vector<double>& rhsV, vector<double>& xV) {
            if (nf == 0) return;

            auto applyA2 = [&](const vector<double>& inU, const vector<double>& inV,
                               vector<double>& outU, vector<double>& outV) {
                for (int i = 0; i < nf; ++i) {
                    double sU = diag[i] * inU[i];
                    double sV = diag[i] * inV[i];
                    const int end = rowPtr[i + 1];
                    for (int e = rowPtr[i]; e < end; ++e) {
                        int col = colIdx[e];
                        double w = colVal[e];
                        sU -= w * inU[col];
                        sV -= w * inV[col];
                    }
                    outU[i] = sU;
                    outV[i] = sV;
                }
            };
            auto applyA1 = [&](const vector<double>& in, vector<double>& out) {
                for (int i = 0; i < nf; ++i) {
                    double s = diag[i] * in[i];
                    const int end = rowPtr[i + 1];
                    for (int e = rowPtr[i]; e < end; ++e) {
                        s -= colVal[e] * in[colIdx[e]];
                    }
                    out[i] = s;
                }
            };

            double bzU = 0.0, bzV = 0.0;
            for (int i = 0; i < nf; ++i) {
                if (!std::isfinite(xU[i])) xU[i] = 0.5;
                if (!std::isfinite(xV[i])) xV[i] = 0.5;
                bzU += rhsU[i] * invDiag[i] * rhsU[i];
                bzV += rhsV[i] * invDiag[i] * rhsV[i];
            }

            applyA2(xU, xV, ApU, ApV);
            double rzU = 0.0, rzV = 0.0;
            double errU = 0.0, errV = 0.0;
            for (int i = 0; i < nf; ++i) {
                rU[i] = rhsU[i] - ApU[i];
                zU[i] = invDiag[i] * rU[i];
                pU[i] = zU[i];
                rzU += rU[i] * zU[i];
                errU = (std::max)(errU, std::abs(zU[i]));

                rV[i] = rhsV[i] - ApV[i];
                zV[i] = invDiag[i] * rV[i];
                pV[i] = zV[i];
                rzV += rV[i] * zV[i];
                errV = (std::max)(errV, std::abs(zV[i]));
            }

            // Scale-invariant relative preconditioned residual + dimensionless UV-space error tolerance
            const double tolRZU = 1e-24 * (std::max)(1e-12, bzU);
            const double tolRZV = 1e-24 * (std::max)(1e-12, bzV);
            const double looseRZU = 1e-18 * (std::max)(1e-12, bzU);
            const double looseRZV = 1e-18 * (std::max)(1e-12, bzV);
            const double tolUV = 1e-12;
            const int maxIters = (std::max)(250, (std::min)(12000, nf * 6 + 250));

            bool convU = (rzU <= tolRZU && errU <= 1e-9) || (rzU <= looseRZU && errU <= tolUV);
            bool convV = (rzV <= tolRZV && errV <= 1e-9) || (rzV <= looseRZV && errV <= tolUV);
            bool activeU = !convU;
            bool activeV = !convV;

            auto stepChannel = [&](vector<double>& x, vector<double>& r, vector<double>& z,
                                   vector<double>& p, const vector<double>& Ap,
                                   double& rz, double tolRZ, double looseRZ, bool& conv, bool& active) {
                double pAp = 0.0;
                for (int i = 0; i < nf; ++i) pAp += p[i] * Ap[i];
                if (pAp <= 1e-30 || !std::isfinite(pAp)) {
                    if (std::isfinite(rz) && rz <= tolRZ) conv = true;
                    active = false;
                    return;
                }
                double alpha = rz / pAp;
                if (!std::isfinite(alpha)) { active = false; return; }
                double rzNew = 0.0;
                double maxErr = 0.0;
                bool stepFinite = true;
                for (int i = 0; i < nf; ++i) {
                    const double nx = x[i] + alpha * p[i];
                    const double nr = r[i] - alpha * Ap[i];
                    const double nz = invDiag[i] * nr;
                    if (!std::isfinite(nx) || !std::isfinite(nr) || !std::isfinite(nz)) {
                        stepFinite = false;
                        break;
                    }
                    rzNew += nr * nz;
                    maxErr = (std::max)(maxErr, std::abs(nz));
                }
                if (!stepFinite || !std::isfinite(rzNew)) { active = false; return; }
                for (int i = 0; i < nf; ++i) {
                    x[i] += alpha * p[i];
                    r[i] -= alpha * Ap[i];
                    z[i] = invDiag[i] * r[i];
                }
                if ((rzNew <= tolRZ && maxErr <= 1e-9) || (rzNew <= looseRZ && maxErr <= tolUV)) {
                    conv = true;
                    active = false;
                    return;
                }
                double beta = rzNew / (std::max)(1e-30, rz);
                if (!std::isfinite(beta)) { active = false; return; }
                for (int i = 0; i < nf; ++i) p[i] = z[i] + beta * p[i];
                rz = rzNew;
            };

            for (int iter = 0; iter < maxIters && (activeU || activeV); ++iter) {
                if (activeU && activeV) {
                    applyA2(pU, pV, ApU, ApV);
                    stepChannel(xU, rU, zU, pU, ApU, rzU, tolRZU, looseRZU, convU, activeU);
                    stepChannel(xV, rV, zV, pV, ApV, rzV, tolRZV, looseRZV, convV, activeV);
                } else if (activeU) {
                    applyA1(pU, ApU);
                    stepChannel(xU, rU, zU, pU, ApU, rzU, tolRZU, looseRZU, convU, activeU);
                } else {
                    applyA1(pV, ApV);
                    stepChannel(xV, rV, zV, pV, ApV, rzV, tolRZV, looseRZV, convV, activeV);
                }
            }

            // SOR relaxation (omega=1.60) converges much faster than plain GS on high-aspect strips while staying SPD-safe (0 < omega < 2)
            const int sorSweeps = (nf > 1500) ? 2000 : 500;
            auto gsPolish = [&](const vector<double>& rhs, vector<double>& x) {
                constexpr double omega = 1.60;
                for (int sweep = 0; sweep < sorSweeps; ++sweep) {
                    double maxStep = 0.0;
                    for (int i = 0; i < nf; ++i) {
                        double s = rhs[i];
                        const int end = rowPtr[i + 1];
                        for (int e = rowPtr[i]; e < end; ++e) {
                            s += colVal[e] * x[colIdx[e]];
                        }
                        double gs = s * invDiag[i];
                        double nx = x[i] + omega * (gs - x[i]);
                        if (std::isfinite(nx)) {
                            maxStep = (std::max)(maxStep, std::abs(nx - x[i]));
                            x[i] = nx;
                        }
                    }
                    if (maxStep < 1e-11) break;
                }
            };
            if (!convU) gsPolish(rhsU, xU);
            if (!convV) gsPolish(rhsV, xV);
        };

        const std::array<double, 3> bows = uniformTutte ? std::array<double, 3>{0.026, 0.07, 0.007}
                                                        : std::array<double, 3>{0.007, 0.026, 0.07};
        vector<V> uv(n, {0.5, 0.5, 0.0});
        // Warm-start interior UV solution across boundary bow iterations
        vector<double> solU(nf, 0.5), solV(nf, 0.5);
        vector<double> rhsU(nf, 0.0), rhsV(nf, 0.0);
        for (double bow : bows) {
            for (int j = 0; j < int(b.size()); ++j) {
                uv[b[j]] = convexSquareBoundary(4.0 * arc[j] / length, bow);
            }
            if (nf > 0) {
                for (int r = 0; r < nf; ++r) {
                    double ru = 0.0, rv = 0.0;
                    for (int e = fixedPtr[r], eEnd = fixedPtr[r + 1]; e < eEnd; ++e) {
                        const int bndV = fixedCol[e];
                        const double w = fixedVal[e];
                        ru += w * uv[bndV].x;
                        rv += w * uv[bndV].y;
                    }
                    rhsU[r] = ru;
                    rhsV[r] = rv;
                }
                solvePCG2(rhsU, solU, rhsV, solV);
                for (int r = 0; r < nf; ++r) {
                    uv[freeVerts[r]] = {solU[r], solV[r], 0.0};
                }
            }
            double minPos = std::numeric_limits<double>::infinity();
            for (auto [u, v, w] : d.faces) {
                double a = det2(uv[u], uv[v], uv[w]);
                if (!std::isfinite(a)) { minPos = -1.0; break; }
                minPos = (std::min)(minPos, a);
            }
            if (minPos <= 0.0) continue; // enforce strictly positive CCW orientation on every triangle
            ch.uv.clear();
            ch.uv.reserve(d.faces.size());
            for (auto [u, v, w] : d.faces) ch.uv.push_back({uv[u], uv[v], uv[w]});
            return true;
        }
        return false;
    };

    if (buildAndSolve(false)) return;
    // Uniform-weight Tutte fallback guarantees injective strictly-convex solution if extreme weights stalled
    if (buildAndSolve(true)) return;
    throw std::runtime_error(m.name + " harmonic UV inverted on component " + std::to_string(ch.component));
}

} // namespace detail

struct WeightedChart { Chart* chart; double weight; };

namespace detail {

inline double rectAspectDistortion(const Rect& r, int chartCount, int gutter) {
    int64_t g = (std::max)(int64_t(0), int64_t(gutter));
    double uw = (std::max)(1.0, double(int64_t(r.w) - 2 * g));
    double uh = (std::max)(1.0, double(int64_t(r.h) - 2 * g));
    if (chartCount <= 1) {
        return (std::max)(uw / uh, uh / uw);
    }
    double longS = (std::max)(uw, uh);
    double shortS = (std::min)(uw, uh);
    double idealCols = std::sqrt(double(chartCount) * (longS / shortS));
    int c0 = std::clamp(int(std::floor(idealCols)), 1, chartCount);
    int c1 = std::clamp(int(std::ceil(idealCols)), 1, chartCount);
    auto evalCols = [&](int cols) {
        int rows = (chartCount + cols - 1) / cols;
        double cw = longS / double(cols);
        double ch = shortS / double(rows);
        return (std::max)(cw / ch, ch / cw);
    };
    return (std::min)(evalCols(c0), evalCols(c1));
}

inline void packBinaryImpl(vector<WeightedChart>& nodes, int first, int last, Rect box, int gutter) {
    if (last <= first) return;
    if (box.x < 0 || box.y < 0) {
        throw std::invalid_argument(
            "packBinary: atlas rect origin (" + std::to_string(box.x) + ", " +
            std::to_string(box.y) + ") must be non-negative");
    }
    int count = last - first;
    int64_t g64 = (std::max)(int64_t(0), int64_t(gutter));
    int64_t minDim64 = (std::max)(int64_t(1), 2 * g64 + 8);
    constexpr int64_t kMaxInt64 = int64_t((std::numeric_limits<int>::max)());
    if (minDim64 > kMaxInt64 || box.w < minDim64 || box.h < minDim64 ||
        int64_t(box.x) + int64_t(box.w) > kMaxInt64 || int64_t(box.y) + int64_t(box.h) > kMaxInt64) {
        throw std::runtime_error(
            "packBinary: atlas rect " + std::to_string(box.w) + "x" + std::to_string(box.h) +
            " (minDim=" + std::to_string(minDim64) + ", gutter=" + std::to_string(gutter) +
            ") cannot fit " + std::to_string(count) + " charts");
    }
    int g = int(g64);
    int minDim = int(minDim64);
    int capW = box.w / minDim;
    int capH = box.h / minDim;
    if (size_t(capW) * size_t(capH) < size_t(count)) {
        throw std::runtime_error(
            "packBinary: atlas rect " + std::to_string(box.w) + "x" + std::to_string(box.h) +
            " (capacity " + std::to_string(size_t(capW) * size_t(capH)) +
            " charts at minDim=" + std::to_string(minDim) + ", gutter=" + std::to_string(gutter) +
            ") cannot fit " + std::to_string(count) + " charts");
    }
    if (count == 1) {
        if (nodes[first].chart) nodes[first].chart->box = box;
        return;
    }

    auto wAt = [&](int idx) {
        return (std::isfinite(nodes[idx].weight) && nodes[idx].weight > 0.0) ? nodes[idx].weight : 0.0;
    };
    double total = 0.0;
    for (int i = first; i < last; ++i) total += wAt(i);
    int k = first;
    double frac = 0.5;
    if (!std::isfinite(total) || total <= 0.0) {
        k = first + count / 2;
        frac = double(k - first) / double(count);
    } else {
        double part = 0.0;
        do {
            part += wAt(k++);
        } while (k < last - 1 && part + wAt(k) * 0.5 < total * 0.5);
        frac = part / total;
        if (!std::isfinite(frac)) frac = double(k - first) / double(count);
    }

    auto canW = [&](int lc, int rc, int& minL, int& minR) -> bool {
        if (capW < 2 || capH < 1) return false;
        int colsL = (lc + capH - 1) / capH;
        int colsR = (rc + capH - 1) / capH;
        minL = colsL * minDim;
        minR = colsR * minDim;
        return (colsL + colsR <= capW) && (minL + minR <= box.w);
    };
    auto canH = [&](int lc, int rc, int& minL, int& minR) -> bool {
        if (capH < 2 || capW < 1) return false;
        int rowsL = (lc + capW - 1) / capW;
        int rowsR = (rc + capW - 1) / capW;
        minL = rowsL * minDim;
        minR = rowsR * minDim;
        return (rowsL + rowsR <= capH) && (minL + minR <= box.h);
    };

    int leftCount = k - first;
    int rightCount = last - k;
    int minLW = 0, minRW = 0, minLH = 0, minRH = 0;
    bool okW = canW(leftCount, rightCount, minLW, minRW);
    bool okH = canH(leftCount, rightCount, minLH, minRH);

    bool splitW = (box.w >= box.h);
    if (okW && okH) {
        // Pick split axis minimizing resulting rectangle aspect distortion
        Rect aW = box, bW = box;
        aW.w = std::clamp(int(std::round(box.w * frac)), minLW, box.w - minRW);
        bW.x += aW.w; bW.w -= aW.w;
        double dAW = rectAspectDistortion(aW, leftCount, g);
        double dBW = rectAspectDistortion(bW, rightCount, g);
        double costW = (std::max)(dAW, dBW) + 0.25 * (frac * dAW + (1.0 - frac) * dBW);

        Rect aH = box, bH = box;
        aH.h = std::clamp(int(std::round(box.h * frac)), minLH, box.h - minRH);
        bH.y += aH.h; bH.h -= aH.h;
        double dAH = rectAspectDistortion(aH, leftCount, g);
        double dBH = rectAspectDistortion(bH, rightCount, g);
        double costH = (std::max)(dAH, dBH) + 0.25 * (frac * dAH + (1.0 - frac) * dBH);

        if (std::abs(costW - costH) > 1e-9) {
            splitW = (costW < costH);
        }
    } else if (okW && !okH) {
        splitW = true;
    } else if (!okW && okH) {
        splitW = false;
    }

    if ((splitW && !okW) || (!splitW && !okH)) {
        splitW = (capW >= capH);
        if (splitW) {
            int splitCols = std::clamp(int(std::round(capW * frac)), 1, capW - 1);
            int leftCap = splitCols * capH;
            int rightCap = (capW - splitCols) * capH;
            k = std::clamp(k, (std::max)(first + 1, last - rightCap), (std::min)(last - 1, first + leftCap));
            canW(k - first, last - k, minLW, minRW);
        } else {
            int splitRows = std::clamp(int(std::round(capH * frac)), 1, capH - 1);
            int leftCap = splitRows * capW;
            int rightCap = (capH - splitRows) * capW;
            k = std::clamp(k, (std::max)(first + 1, last - rightCap), (std::min)(last - 1, first + leftCap));
            canH(k - first, last - k, minLH, minRH);
        }
        if (std::isfinite(total) && total > 0.0) {
            double partAdj = 0.0;
            for (int i = first; i < k; ++i) partAdj += wAt(i);
            frac = partAdj / total;
            if (!std::isfinite(frac)) frac = double(k - first) / double(count);
        } else {
            frac = double(k - first) / double(count);
        }
    }

    Rect a = box, b = box;
    if (splitW) {
        int raw = std::clamp(int(std::round(box.w * frac)), minLW, box.w - minRW);
        a.w = raw;
        b.x += a.w;
        b.w -= a.w;
    } else {
        int raw = std::clamp(int(std::round(box.h * frac)), minLH, box.h - minRH);
        a.h = raw;
        b.y += a.h;
        b.h -= a.h;
    }
    packBinaryImpl(nodes, first, k, a, gutter);
    packBinaryImpl(nodes, k, last, b, gutter);
}

} // namespace detail

// Tutte / positive length-weighted harmonic parameterization into [0,1]^2 with fold verification.
// IMPORTANT API CONTRACT: Internally calls `detail::splitAndOrientComponents(ch.tris, m.name)`,
// which may reorient inconsistent triangle windings in `ch.tris` IN-PLACE (swapping corner [1] <-> [2]).
// Callers MUST read back the final triangles from `ch.tris` paired 1:1 with `ch.uv` (never reusing a
// pre-call copy of the triangle list whose vertex corner order may diverge from `ch.uv`).
inline void unwrapHarmonic(Chart& ch, const Mesh& m, bool forceSlitDeepCap = false) {
    if (ch.tris.empty()) { ch.area = 0.0; ch.uv.clear(); return; }
    detail::validateChartVertices(m, ch);
    vector<Loop> comps = detail::splitAndOrientComponents(ch.tris, m.name);
    if (comps.size() == 1) {
        double aSum = 0.0;
        for (const Tri& t : ch.tris) {
            double ta = 0.5 * std::sqrt(mag2(cross(m.p[t[1]] - m.p[t[0]], m.p[t[2]] - m.p[t[0]])));
            if (std::isfinite(ta) && ta > 0.0) aSum += ta;
        }
        ch.area = aSum;
        detail::solveSingleDiskHarmonic(ch, m, forceSlitDeepCap, true);
        return;
    }
    // Pre-split disconnected components so each component unwraps cleanly and packs area-proportionally into [0, 1]^2
    const int k = int(comps.size());
    vector<Chart> subs(k);
    vector<double> areas(k, 1e-6);
    double totalArea = 0.0;
    for (int ci = 0; ci < k; ++ci) {
        subs[ci].part = ch.part;
        subs[ci].group = ch.group;
        subs[ci].component = ci;
        subs[ci].tris.reserve(comps[ci].size());
        double aSum = 0.0;
        for (int ti : comps[ci]) {
            const Tri& t = ch.tris[ti];
            subs[ci].tris.push_back(t);
            double ta = 0.5 * std::sqrt(mag2(cross(m.p[t[1]] - m.p[t[0]], m.p[t[2]] - m.p[t[0]])));
            if (std::isfinite(ta) && ta > 0.0) aSum += ta;
        }
        subs[ci].area = aSum;
        totalArea += aSum;
        areas[ci] = (std::max)(1e-6, aSum);
        detail::solveSingleDiskHarmonic(subs[ci], m, forceSlitDeepCap, true);
    }
    ch.area = totalArea;
    // Area-proportional binary packing into a virtual [0..10000]^2 canvas (falls back to grid if k is huge)
    constexpr int kVirt = 10000;
    constexpr int kVirtGutter = 40;
    bool packedProportional = false;
    if (k <= 64) {
        try {
            vector<WeightedChart> wnodes;
            wnodes.reserve(k);
            for (int ci = 0; ci < k; ++ci) wnodes.push_back({&subs[ci], areas[ci]});
            std::stable_sort(wnodes.begin(), wnodes.end(),
                             [](const WeightedChart& a, const WeightedChart& b) { return a.weight > b.weight; });
            detail::packBinaryImpl(wnodes, 0, k, Rect{0, 0, kVirt, kVirt}, kVirtGutter);
            packedProportional = true;
        } catch (...) {
            packedProportional = false;
        }
    }
    ch.uv.resize(ch.tris.size());
    int cols = int(std::ceil(std::sqrt(double(k))));
    int rows = (k + cols - 1) / cols;
    double cellW = 1.0 / double(cols), cellH = 1.0 / double(rows);
    double padX = cellW * 0.04, padY = cellH * 0.04;
    for (int ci = 0; ci < k; ++ci) {
        double ox, oy, sx, sy;
        if (packedProportional && subs[ci].box.w > 2 * kVirtGutter + 4 && subs[ci].box.h > 2 * kVirtGutter + 4) {
            ox = double(subs[ci].box.x + kVirtGutter) / double(kVirt);
            oy = double(subs[ci].box.y + kVirtGutter) / double(kVirt);
            sx = double(subs[ci].box.w - 2 * kVirtGutter) / double(kVirt);
            sy = double(subs[ci].box.h - 2 * kVirtGutter) / double(kVirt);
        } else {
            int gx = ci % cols, gy = ci / cols;
            ox = gx * cellW + padX;
            oy = gy * cellH + padY;
            sx = cellW - 2.0 * padX;
            sy = cellH - 2.0 * padY;
        }
        for (size_t li = 0; li < comps[ci].size(); ++li) {
            auto triUV = subs[ci].uv[li];
            for (auto& v : triUV) {
                v.x = ox + v.x * sx;
                v.y = oy + v.y * sy;
            }
            ch.uv[comps[ci][li]] = triUV;
        }
    }
}

inline void packBinary(vector<WeightedChart>& nodes, int first, int last, Rect box, int gutter = 12) {
    if (first < 0 || last < 0 || first > int(nodes.size()) || last > int(nodes.size())) {
        throw std::out_of_range("packBinary: [first, last) out of range");
    }
    if (last <= first) return;
    auto wVal = [](const WeightedChart& wc) {
        return (std::isfinite(wc.weight) && wc.weight > 0.0) ? wc.weight : 0.0;
    };
    std::stable_sort(nodes.begin() + first, nodes.begin() + last,
                     [&](const WeightedChart& a, const WeightedChart& b) {
                         return wVal(a) > wVal(b);
                     });
    detail::packBinaryImpl(nodes, first, last, box, gutter);
}

inline double applyBoxes(vector<Chart>& charts, int sheetW, int sheetH, int gutter = 12, bool normalizeToUnit = true) {
    if (sheetW <= 0 || sheetH <= 0)
        throw std::invalid_argument("applyBoxes: sheet dimensions must be positive");
    gutter = (std::max)(0, gutter);
    double fill = 0.0;
    for (auto& ch : charts) {
        if (ch.uv.empty()) continue;
        auto r = ch.box;
        if (int64_t((std::min)(r.w, r.h)) <= int64_t(gutter) * 2 + 4)
            throw std::runtime_error("chart rect too small for bleed gutter");
        if (r.x < 0 || r.y < 0 ||
            int64_t(r.x) + int64_t(r.w) > int64_t(sheetW) ||
            int64_t(r.y) + int64_t(r.h) > int64_t(sheetH))
            throw std::out_of_range("applyBoxes: chart rect lies outside atlas sheet bounds");
        for (auto& tri : ch.uv) {
            for (auto& v : tri) {
                double ux = std::isfinite(v.x) ? v.x : 0.0;
                double uy = std::isfinite(v.y) ? v.y : 0.0;
                v.x = r.x + gutter + (r.w - 2 * gutter) * ux;
                v.y = r.y + gutter + (r.h - 2 * gutter) * uy;
            }
            double area = std::abs(det2(tri[0], tri[1], tri[2])) * 0.5;
            if (std::isfinite(area)) fill += area;
            if (normalizeToUnit) {
                for (auto& v : tri) {
                    v.x /= double(sheetW);
                    v.y /= double(sheetH);
                }
            }
        }
    }
    return fill * 100.0 / (double(sheetW) * double(sheetH));
}

} // namespace uv_engine
} // namespace avatar
#endif // AVATAR_UV_HARMONIC_HPP
