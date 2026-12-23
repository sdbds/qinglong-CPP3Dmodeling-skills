// Optional Stage 3 position-only bridge. Work on the neutral, oriented cages, before binding.
#pragma once
#ifndef AVATAR_NORMAL_FIT_HPP
#define AVATAR_NORMAL_FIT_HPP

#include "head_template.hpp"
#include "third_party/json.hpp"
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <set>
#include <vector>

namespace avatar::normal_fit {

struct Part {
    Mesh& mesh;
    string region{};       // Empty: participates in visibility, never moves.
    double maxMm = 0;
    Loop pins{};
    bool symmetricX = false;
};

inline Part face(head_template::HeadPack& head, const head_template::HeadParams& p, double maxMm = 0.8) {
    Part part{head.face, "skin", maxMm, head.neckBottomLoop, true};
    const double pad = 5.0 * p.headHeight / 218.0;
    const double mouthY = p.chinY + p.headHeight * head_template::detail::resolveEffMouthFrac(p);
    for (int i = 0; i < head.face.num(); ++i) {
        V v = head.face.p[i], eye = v.x < 0 ? head.rightEyeCenter : head.leftEyeCenter;
        double dy = v.y - eye.y;
        bool orbital = v.z >= eye.z - p.eyeHalfW - pad &&
                       std::abs(v.x - eye.x) <= p.eyeHalfW + pad &&
                       dy >= -p.eyeLowerH - pad && dy <= (std::max)(p.eyeUpperH, p.browOffsetYMm) + pad;
        bool lips = v.z >= 0.0 &&
                    std::abs(v.x) <= p.mouthHalfW + pad && std::abs(v.y - mouthY) <= 2 * pad;
        if (orbital || lips || v.y <= p.chinY + pad || mag2(v - head.noseTip) <= pad * pad)
            part.pins.push_back(i);
    }
    return part;
}

namespace detail {
inline void require(bool condition, const string& message) {
    if (!condition) throw std::runtime_error("normal_fit: " + message);
}

inline std::filesystem::path fsPath(const string& path) {
#if defined(__cpp_lib_char8_t) && __cpp_lib_char8_t >= 201811L
    return std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(path.data()), path.size()));
#else
    return std::filesystem::u8path(path);
#endif
}

inline Loop locked(const Part& part) {
    const auto& m = part.mesh;
    std::set<int> pins(part.pins.begin(), part.pins.end());
    std::map<Edge, int> count;
    for (auto q : m.faces)
        for (int i = 0; i < 4; ++i) ++count[edge(q[i], q[(i + 1) % 4])];
    for (const auto& [e, n] : count) {
        require(n <= 2, m.name + ": non-manifold edge");
        if (n == 1 || m.creases.count(e)) {
            pins.insert(e.first);
            pins.insert(e.second);
        }
    }
    for (int i : pins) require(i >= 0 && i < m.num(), m.name + ": invalid pin");
    return Loop(pins.begin(), pins.end());
}

inline string snapshot(const vector<Part>& parts, vector<Loop>* outPins = nullptr) {
    if (outPins) {
        outPins->clear();
        outPins->reserve(parts.size());
    }
    nlohmann::json meshes = nlohmann::json::array();
    std::set<string> names;
    for (const auto& part : parts) {
        const auto& m = part.mesh;
        require(!m.name.empty() && names.insert(m.name).second,
                "need unique named meshes");
        require(!m.faces.empty(), m.name + ": omit empty meshes");
        require(part.region.empty() ? part.maxMm == 0 : (part.maxMm > 0 && std::isfinite(part.maxMm)),
                m.name + ": specify both a region and a positive displacement limit");
        nlohmann::json xyz = nlohmann::json::array();
        for (V v : m.p) {
            require(std::isfinite(mag2(v)), m.name + ": invalid position");
            xyz.push_back({v.x, v.y, v.z});
        }
        Loop pins = locked(part);
        if (outPins) outPins->push_back(pins);
        meshes.push_back({{"name", m.name}, {"region", part.region}, {"max_mm", part.maxMm},
                          {"symmetric_x", part.symmetricX}, {"pins", std::move(pins)}, {"xyz_mm", std::move(xyz)},
                          {"quads", m.faces}, {"triangles", m.triangles()}});
    }
    return nlohmann::json{{"format", "avatar-normal-cage-v1"}, {"meshes", std::move(meshes)}}.dump();
}

inline bool samePos(V a, V b) {
    return a.x == b.x && a.y == b.y && a.z == b.z;
}

inline void checkFaces(const Mesh& m, const vector<V>& next) {
    const auto original = m.triangles();
    for (auto [a, b, c] : original) {
        if (samePos(next[a], m.p[a]) && samePos(next[b], m.p[b]) && samePos(next[c], m.p[c])) continue;
        V n = cross(m.p[b] - m.p[a], m.p[c] - m.p[a]);
        V t = cross(next[b] - next[a], next[c] - next[a]);
        require(mag2(n) > 1e-18 && dot(n, t) >= 0.5 * mag2(n) && mag2(t) <= 4 * mag2(n),
                m.name + ": inverted or distorted triangle");
    }
    // The GLB writer can choose the other diagonal once the positions change.
    Mesh candidate{m.name};
    candidate.p = next;
    candidate.faces = m.faces;
    const auto exported = candidate.triangles();
    for (size_t i = 0; i < exported.size(); ++i) {
        if (exported[i] == original[i]) continue;
        auto [a, b, c] = exported[i];
        auto [u, v, w, x] = m.faces[i / 2];
        const double rawScale2 = (std::max)({mag2(next[v] - next[u]), mag2(next[w] - next[v]),
                                             mag2(next[x] - next[w]), mag2(next[u] - next[x])});
        const double eScale2 = (std::isfinite(rawScale2) && rawScale2 > 1e-30) ? rawScale2 : 1e-30;
        const double degThresh = (eScale2 < 1e75) ? (eScale2 * eScale2 * 1e-18) : 1e-18;
        V n = cross(m.p[w] - m.p[u], m.p[x] - m.p[v]);
        V t = cross(next[b] - next[a], next[c] - next[a]);
        require(mag2(t) > degThresh && dot(n, t) > 0, m.name + ": invalid export diagonal");
    }
}
} // namespace detail

inline void writeCage(const string& path, const vector<Part>& parts) {
    auto data = detail::snapshot(parts);
    std::ofstream file(detail::fsPath(path), std::ios::binary);
    file << data;
    file.close();
    detail::require(bool(file), "could not write cage");
}

inline void apply(const string& path, const vector<Part>& parts, const std::set<string>& only = {}) {
    using detail::require;
    std::ifstream file(detail::fsPath(path), std::ios::binary);
    require(bool(file), "could not open patch");
    const auto patch = nlohmann::json::parse(file);
    vector<Loop> allPins;
    require(patch.at("status") == "REVIEW" && patch.at("cage") == detail::snapshot(parts, &allPins),
            "stale patch; re-export the unchanged base and re-fit");
    const auto& edits = patch.at("offsets_mm");
    require(edits.is_object() && edits.size() == parts.size(), "wrong mesh set");
    for (const auto& name : only) require(edits.contains(name), "unknown selected mesh " + name);
    vector<vector<V>> next;
    next.reserve(parts.size());
    for (size_t idx = 0; idx < parts.size(); ++idx) {
        const auto& part = parts[idx];
        const auto& m = part.mesh;
        const auto& rows = edits.at(m.name);
        require(rows.is_array() && (!part.region.empty() || rows.empty()), m.name + ": unexpected edits");
        auto& xyz = next.emplace_back(m.p);
        std::vector<uint8_t> blocked(m.p.size(), 0);
        for (int pin : allPins[idx]) blocked[static_cast<size_t>(pin)] = 1;
        for (const auto& row : rows) {
            require(row.is_array() && row.size() == 4 && row[0].is_number_unsigned() &&
                    row[0].get<uint64_t>() < m.p.size(), m.name + ": invalid index");
            const size_t i = static_cast<size_t>(row[0].get<uint64_t>());
            require(!blocked[i], m.name + ": pinned or duplicate index");
            blocked[i] = 1;
            V d{row[1].get<double>(), row[2].get<double>(), row[3].get<double>()};
            require(std::isfinite(mag2(d)) && mag2(d) <= sq(part.maxMm + 1e-9), m.name + ": excessive offset");
            xyz[i] += d;
        }
        if (!rows.empty()) detail::checkFaces(m, xyz);
    }
    // No partial application on stale or malformed input. No reindex, resubdivision or UV rewrite.
    for (size_t i = 0; i < parts.size(); ++i) {
        auto& m = parts[i].mesh;
        if ((only.empty() || only.count(m.name)) && !edits.at(m.name).empty()) m.p.swap(next[i]);
    }
}
} // namespace avatar::normal_fit

#endif // AVATAR_NORMAL_FIT_HPP
