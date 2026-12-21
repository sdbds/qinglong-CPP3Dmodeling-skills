#include "subdiv.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <thread>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace avatar {
namespace {

#ifdef _WIN32
inline std::wstring utf8ToWide(const string& p) {
    if (p.empty()) return {};
    if (p.find('\0') != string::npos) {
        throw std::invalid_argument("writeGLB: output file path contains embedded NUL byte");
    }
    if (p.size() > size_t((std::numeric_limits<int>::max)())) {
        throw std::invalid_argument("writeGLB: output file path exceeds maximum length");
    }
    const int len = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, p.c_str(), int(p.size()), nullptr, 0);
    if (len <= 0) {
        throw std::runtime_error("writeGLB: invalid UTF-8 output path: " + p);
    }
    std::wstring w(size_t(len), L'\0');
    MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, p.c_str(), int(p.size()), w.data(), len);
    return w;
}

inline std::wstring applyWinLongPathPrefix(std::wstring w) {
    for (wchar_t& ch : w) {
        if (ch == L'/') ch = L'\\';
    }
    if (w.compare(0, 4, L"\\\\?\\") != 0 && w.compare(0, 4, L"\\\\.\\") != 0) {
        const DWORD needed = GetFullPathNameW(w.c_str(), 0, nullptr, nullptr);
        if (needed > 0) {
            std::wstring full(size_t(needed), L'\0');
            const DWORD got = GetFullPathNameW(w.c_str(), needed, full.data(), nullptr);
            if (got > 0 && got < needed) {
                full.resize(size_t(got));
                w.swap(full);
            }
        }
        if (w.size() >= 220) {
            if (w.size() >= 2 && w[0] == L'\\' && w[1] == L'\\') {
                w = L"\\\\?\\UNC\\" + w.substr(2);
            } else if (w.size() >= 3 && w[1] == L':' && w[2] == L'\\') {
                w = L"\\\\?\\" + w;
            }
        }
    }
    return w;
}
#endif

inline std::filesystem::path toFsPath(const string& file) {
    if (file.empty()) {
        throw std::invalid_argument("writeGLB: output file path is empty");
    }
    if (file.find('\0') != string::npos) {
        throw std::invalid_argument("writeGLB: output file path contains embedded NUL byte");
    }
#ifdef _WIN32
    return std::filesystem::path(applyWinLongPathPrefix(utf8ToWide(file)));
#else
    return std::filesystem::path(file);
#endif
}

struct GlbTempGuard {
    std::filesystem::path path;
    bool active = false;
    ~GlbTempGuard() {
        if (active && !path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
    void dismiss() noexcept { active = false; }
};

inline string jsonEscape(const string& s) {
    string out;
    out.reserve(s.size() + 8);
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80u) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20u) {
                        char buf[7];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                        out += buf;
                    } else {
                        out += char(c);
                    }
                    break;
            }
            ++i;
        } else {
            uint32_t cp = 0;
            size_t extra = 0;
            if ((c & 0xE0u) == 0xC0u) {
                cp = c & 0x1Fu;
                extra = 1;
            } else if ((c & 0xF0u) == 0xE0u) {
                cp = c & 0x0Fu;
                extra = 2;
            } else if ((c & 0xF8u) == 0xF0u) {
                cp = c & 0x07u;
                extra = 3;
            } else {
                throw std::runtime_error("writeGLB: invalid UTF-8 lead byte in mesh name at offset " +
                                         std::to_string(i));
            }
            if (i + extra >= n) {
                throw std::runtime_error("writeGLB: truncated UTF-8 sequence in mesh name at offset " +
                                         std::to_string(i));
            }
            for (size_t k = 1; k <= extra; ++k) {
                const unsigned char cc = static_cast<unsigned char>(s[i + k]);
                if ((cc & 0xC0u) != 0x80u) {
                    throw std::runtime_error("writeGLB: invalid UTF-8 continuation byte in mesh name at offset " +
                                             std::to_string(i + k));
                }
                cp = (cp << 6) | (cc & 0x3Fu);
            }
            if ((extra == 1 && cp < 0x80u) ||
                (extra == 2 && cp < 0x800u) ||
                (extra == 3 && (cp < 0x10000u || cp > 0x10FFFFu)) ||
                (cp >= 0xD800u && cp <= 0xDFFFu)) {
                throw std::runtime_error("writeGLB: invalid/overlong/surrogate UTF-8 codepoint in mesh name at offset " +
                                         std::to_string(i));
            }
            out.append(s, i, 1 + extra);
            i += 1 + extra;
        }
    }
    return out;
}

} // namespace

using std::to_string;
using std::ostringstream;
using U = uint32_t;

void writeGLB(const string& file, const Parts& parts) {
    const uint64_t maxU32 = uint64_t((std::numeric_limits<uint32_t>::max)());
    vector<char> bytes;
    uint64_t estBytes = 0;
    for (const auto& src : parts) {
        if (src.faces.empty() || src.num() == 0) continue;
        const uint64_t nv = uint64_t(src.num());
        const uint64_t nIdx = uint64_t(src.faces.size()) * 6ull;
        const uint64_t idxSize = (src.num() < 65535) ? sizeof(uint16_t) : sizeof(uint32_t);
        estBytes += nv * (3ull + 3ull + 2ull) * sizeof(float) + nIdx * idxSize + 32ull;
    }
    if (estBytes > 0ull && estBytes <= maxU32 &&
        estBytes <= uint64_t((std::numeric_limits<size_t>::max)())) {
        bytes.reserve(static_cast<size_t>(estBytes));
    }

    ostringstream access, views, meshes, nodes, scene;
    access.imbue(std::locale::classic());
    views.imbue(std::locale::classic());
    meshes.imbue(std::locale::classic());
    nodes.imbue(std::locale::classic());
    scene.imbue(std::locale::classic());

    int id = 0, mi = 0;
    auto push = [&](const auto& values, int n, int components, int componentType, const string& bounds = "") {
        const bool indices = (components == 1);
        const uint64_t len = uint64_t(values.size()) * uint64_t(sizeof(values[0]));
        const uint64_t pad = (4ull - (len % 4ull)) % 4ull;
        if (uint64_t(bytes.size()) + len + pad > maxU32) {
            throw std::runtime_error("GLB binary buffer exceeds 4 GiB limit");
        }
        if (id) { views << ','; access << ','; }
        views << "{\"buffer\":0,\"byteOffset\":" << bytes.size() << ",\"byteLength\":" << len
              << ",\"target\":" << (indices ? 34963 : 34962) << '}';
        access << "{\"bufferView\":" << id << ",\"componentType\":" << componentType
               << ",\"count\":" << n << ",\"type\":\"" << (indices ? "SCALAR" : components == 2 ? "VEC2" : "VEC3")
               << "\"" << bounds << "}";
        const char* data = reinterpret_cast<const char*>(values.data());
        bytes.insert(bytes.end(), data, data + static_cast<size_t>(len));
        while (bytes.size() % 4 != 0) bytes.push_back('\0');
        return id++;
    };

    size_t total = 0;
    // Hoist reusable staging buffers across parts to eliminate per-part heap reallocations
    Mesh m;
    vector<V> normals;
    vector<uint16_t> idx16;
    vector<uint32_t> idx32;
    vector<float> pos, nrm, uv;
    for (const auto& src : parts) {
        if (src.faces.empty() || src.num() == 0) {
            std::cout << src.name << ": 0 tris (skipped)\n";
            continue;
        }
        // Validate face vertex indices before orienting and copy only geometry fields (skip creases/group maps).
        const int srcNv = src.num();
        for (size_t fi = 0; fi < src.faces.size(); ++fi) {
            const auto& q = src.faces[fi];
            for (int k = 0; k < 4; ++k) {
                if (q[k] < 0 || q[k] >= srcNv) {
                    throw std::out_of_range(src.name + " face " + to_string(fi) + " vertex index out of range");
                }
                if (q[k] == q[(k + 1) & 3]) {
                    throw std::runtime_error(src.name + " face " + to_string(fi) + " has collapsed zero-length edge");
                }
            }
            if (q[0] == q[2] || q[1] == q[3]) {
                throw std::runtime_error(src.name + " face " + to_string(fi) + " has degenerate diagonal vertex");
            }
        }
        m.name = src.name;
        m.p = src.p;
        m.uv.clear();
        if (src.uv.size() == size_t(srcNv)) m.uv = src.uv;
        m.faces = src.faces;
        m.group.clear();
        m.creases.clear();
        bool anatomy = (m.name == "Face" || m.name == "Body");
        // Use orient(false) so open-neck Face (openNeckBottom=true) is oriented consistently
        // without crashing, while true non-manifold edges (valence > 2) and non-orientable
        // shells are still rejected.
        int shells = m.orient(false);
        if (m.faces.empty() || m.num() == 0) {
            std::cout << m.name << ": 0 tris (skipped)\n";
            continue;
        }
        if (anatomy && shells != 1) {
            throw std::runtime_error(m.name + " disconnected (" + to_string(shells) + " components)");
        }
        auto tris = m.triangles();
        if (tris.empty()) {
            std::cout << m.name << ": 0 tris (skipped)\n";
            continue;
        }
        total += tris.size();

        for (int vIdx = 0; vIdx < m.num(); ++vIdx) {
            const V& vp = m.p[vIdx];
            if (!std::isfinite(vp.x) || !std::isfinite(vp.y) || !std::isfinite(vp.z)) {
                throw std::runtime_error(m.name + " non-finite vertex at " + to_string(vIdx));
            }
            if (!std::isfinite(float(vp.x / 1000.0)) ||
                !std::isfinite(float(vp.y / 1000.0)) ||
                !std::isfinite(float(vp.z / 1000.0))) {
                throw std::runtime_error(m.name + " vertex overflows float32 at " + to_string(vIdx));
            }
        }

        const bool useShortIdx = (m.num() < 65535);
        normals.assign(size_t(m.num()), V{});
        idx16.clear();
        idx32.clear();
        if (useShortIdx) idx16.reserve(tris.size() * 3);
        else idx32.reserve(tris.size() * 3);

        for (auto [i, j, k] : tris) {
            V n = cross(m.p[j] - m.p[i], m.p[k] - m.p[i]);
            double n2 = mag2(n);
            if (!std::isfinite(n2) || n2 < 1e-18) {
                throw std::runtime_error(m.name + " tiny triangle at " + to_string(i));
            }
            for (int a : {i, j, k}) normals[a] += n;
            if (useShortIdx) {
                idx16.push_back(uint16_t(i));
                idx16.push_back(uint16_t(j));
                idx16.push_back(uint16_t(k));
            } else {
                idx32.push_back(uint32_t(i));
                idx32.push_back(uint32_t(j));
                idx32.push_back(uint32_t(k));
            }
        }

        bool hasPopulatedUV = false;
        if (m.uv.size() == size_t(m.num())) {
            for (int vIdx = 0; vIdx < m.num(); ++vIdx) {
                const V& t = m.uv[size_t(vIdx)];
                if (!std::isfinite(t.x) || !std::isfinite(t.y)) {
                    throw std::runtime_error("writeGLB: " + m.name + " non-finite UV at vertex " + to_string(vIdx));
                }
                const float fx = float(t.x);
                const float fy = float(t.y);
                if (!std::isfinite(fx) || !std::isfinite(fy)) {
                    throw std::runtime_error("writeGLB: " + m.name + " UV overflows float32 at vertex " + to_string(vIdx));
                }
                if (std::abs(t.x) > 1e-12 || std::abs(t.y) > 1e-12) {
                    hasPopulatedUV = true;
                }
            }
        }

        pos.clear(); nrm.clear(); uv.clear();
        pos.reserve(size_t(m.num()) * 3);
        nrm.reserve(size_t(m.num()) * 3);
        if (hasPopulatedUV) uv.reserve(size_t(m.num()) * 2);

        std::array<float, 3> mn{
            (std::numeric_limits<float>::max)(),
            (std::numeric_limits<float>::max)(),
            (std::numeric_limits<float>::max)()
        };
        std::array<float, 3> mx{
            -(std::numeric_limits<float>::max)(),
            -(std::numeric_limits<float>::max)(),
            -(std::numeric_limits<float>::max)()
        };

        for (int i = 0; i < m.num(); i++) {
            int axis = 0;
            V v = m.p[i] / 1000.0;
            for (double c : {v.x, v.y, v.z}) {
                float fc = float(c);
                if (!std::isfinite(fc)) {
                    throw std::runtime_error(m.name + " vertex overflows float32 at " + to_string(i));
                }
                if (fc == 0.0f) fc = 0.0f;
                pos.push_back(fc);
                mn[axis] = (std::min)(mn[axis], fc);
                mx[axis] = (std::max)(mx[axis], fc);
                axis++;
            }
            double nMag2 = mag2(normals[i]);
            V n = (!std::isfinite(nMag2) || nMag2 < 1e-24) ? V{0.0, 1.0, 0.0} : unit(normals[i]);
            float nx = float(n.x), ny = float(n.y), nz = float(n.z);
            if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz) ||
                (nx * nx + ny * ny + nz * nz) < 1e-12f) {
                nx = 0.0f; ny = 1.0f; nz = 0.0f;
            }
            nrm.push_back(nx);
            nrm.push_back(ny);
            nrm.push_back(nz);
            if (hasPopulatedUV) {
                float ux = float(m.uv[size_t(i)].x);
                float uy = float(m.uv[size_t(i)].y);
                if (ux == 0.0f) ux = 0.0f;
                if (uy == 0.0f) uy = 0.0f;
                uv.push_back(ux);
                uv.push_back(uy);
            }
        }

        auto triple = [](const std::array<float, 3>& v) {
            ostringstream s;
            s.imbue(std::locale::classic());
            s << std::setprecision(std::numeric_limits<double>::max_digits10)
              << "[" << (v[0] == 0.0f ? 0.0 : double(v[0]))
              << "," << (v[1] == 0.0f ? 0.0 : double(v[1]))
              << "," << (v[2] == 0.0f ? 0.0 : double(v[2])) << "]";
            return s.str();
        };
        int pAcc = push(pos, m.num(), 3, 5126, ",\"min\":" + triple(mn) + ",\"max\":" + triple(mx));
        int nAcc = push(nrm, m.num(), 3, 5126);
        int uvAcc = hasPopulatedUV ? push(uv, m.num(), 2, 5126) : -1;
        int idxAcc = useShortIdx
            ? push(idx16, int(idx16.size()), 1, 5123)
            : push(idx32, int(idx32.size()), 1, 5125);

        string safeName = jsonEscape(m.name);
        if (mi) { meshes << ','; nodes << ','; scene << ','; }
        scene << mi;
        nodes << "{\"name\":\"" << safeName << "\",\"mesh\":" << mi++ << "}";
        meshes << "{\"name\":\"" << safeName << "\",\"primitives\":[{\"attributes\":{\"POSITION\":" << pAcc
               << ",\"NORMAL\":" << nAcc;
        if (uvAcc >= 0) meshes << ",\"TEXCOORD_0\":" << uvAcc;
        meshes << "},\"indices\":" << idxAcc << ",\"material\":0}]}";
        std::cout << m.name << ": " << tris.size() << " tris, " << shells << " component(s)\n";
    }

    while (bytes.size() % 4 != 0) bytes.push_back('\0');

    ostringstream header;
    header.imbue(std::locale::classic());
    if (mi == 0 || bytes.empty()) {
        header << "{\"asset\":{\"version\":\"2.0\",\"generator\":\"Stage 3 / C++17 quad cage\"},\"scene\":0,\"scenes\":[{}]}";
    } else {
        header << "{\"asset\":{\"version\":\"2.0\",\"generator\":\"Stage 3 / C++17 quad cage\"},\"scene\":0,\"scenes\":[{\"nodes\":["
               << scene.str() << "]}],\"nodes\":[" << nodes.str() << "],\"meshes\":[" << meshes.str()
               << "],\"materials\":[{\"name\":\"Clay\",\"doubleSided\":true,\"pbrMetallicRoughness\":{\"baseColorFactor\":[0.55,0.57,0.61,1],\"metallicFactor\":0,\"roughnessFactor\":0.79}}],"
               << "\"accessors\":[" << access.str() << "],\"bufferViews\":[" << views.str() << "],\"buffers\":[{\"byteLength\":" << bytes.size() << "}]}";
    }
    string json = header.str();
    while (json.size() % 4 != 0) json += ' ';

    const uint64_t jsonBytes    = uint64_t(json.size());
    const uint64_t binBytes     = uint64_t(bytes.size());
    const uint64_t binChunkSize = (binBytes == 0ull) ? 0ull : (8ull + binBytes);
    const uint64_t totalBytes   = 12ull + 8ull + jsonBytes + binChunkSize;
    if (jsonBytes > maxU32 || binBytes > maxU32 || totalBytes > maxU32) {
        throw std::runtime_error("GLB file exceeds 4 GiB limit");
    }

    const std::filesystem::path dstPath = toFsPath(file);
    if (dstPath.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(dstPath.parent_path(), ec);
        if (ec) {
            throw std::runtime_error("writeGLB: failed to create output directory for " +
                                     file + " (" + ec.message() + ")");
        }
    }
    static std::atomic<uint64_t> tmpSeq{0};
    const uint64_t seq = tmpSeq.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
    std::wstring tmpNative = dstPath.native() + L".tmp." + std::to_wstring(GetCurrentProcessId()) + L"." + std::to_wstring(seq);
    const std::filesystem::path tmpPath(applyWinLongPathPrefix(std::move(tmpNative)));
#else
    const std::filesystem::path tmpPath = dstPath.string() + ".tmp." + to_string(static_cast<long long>(::getpid())) + "." + to_string(seq);
#endif
    GlbTempGuard tmpGuard{tmpPath, false};
    {
        std::ofstream f(tmpPath, std::ios::binary);
        if (!f.is_open()) {
            throw std::runtime_error("writeGLB: cannot open temp file for " + file);
        }
        tmpGuard.active = true;
        auto word = [&](U v) {
            unsigned char b[4] = {
                static_cast<unsigned char>(v & 0xFFu),
                static_cast<unsigned char>((v >> 8) & 0xFFu),
                static_cast<unsigned char>((v >> 16) & 0xFFu),
                static_cast<unsigned char>((v >> 24) & 0xFFu)
            };
            f.write(reinterpret_cast<const char*>(b), 4);
        };
        word(0x46546c67);
        word(2);
        word(U(totalBytes));
        word(U(jsonBytes));
        word(0x4e4f534a);
        f.write(json.data(), std::streamsize(json.size()));
        if (binBytes > 0ull) {
            word(U(binBytes));
            word(0x004e4942);
            f.write(bytes.data(), std::streamsize(bytes.size()));
        }
        f.flush();
        f.close();
        if (!f) {
            throw std::runtime_error("writeGLB: failed writing/closing " + file);
        }
    }
#ifdef _WIN32
    DWORD lastErr = 0;
    bool moved = false;
    for (int attempt = 0; attempt < 8; ++attempt) {
        if (MoveFileExW(tmpPath.c_str(), dstPath.c_str(), MOVEFILE_REPLACE_EXISTING)) {
            moved = true;
            break;
        }
        lastErr = GetLastError();
        if (lastErr != ERROR_SHARING_VIOLATION && lastErr != ERROR_ACCESS_DENIED) {
            break;
        }
        if (attempt + 1 < 8) {
            std::this_thread::sleep_for(std::chrono::milliseconds((std::min)(40, 10 + attempt * 5)));
        }
    }
    if (!moved) {
        throw std::runtime_error("writeGLB: atomic MoveFileExW failed (Win32 error " +
                                 to_string(lastErr) + ") for " + file);
    }
#else
    std::filesystem::rename(tmpPath, dstPath);
#endif
    tmpGuard.dismiss();
    std::cout << file << " total: " << total << "\n";
}

} // namespace avatar
