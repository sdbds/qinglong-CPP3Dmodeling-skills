// Native glTF 2.0 + VRM 1.0 Binary Serializer Implementation (C++17).
// Compile alongside `third_party/mikktspace.c`.

#include "export_vrm.hpp"
#include "engine_version.hpp"
#include "third_party/json.hpp"
#include "third_party/mikktspace.h"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace avatar::vrm_export {

namespace {

using json = nlohmann::json;

inline string trimAsciiWs(const string& s) {
    size_t lo = 0;
    while (lo < s.size() && (s[lo] == ' ' || s[lo] == '\t' || s[lo] == '\r' || s[lo] == '\n')) ++lo;
    size_t hi = s.size();
    while (hi > lo && (s[hi - 1] == ' ' || s[hi - 1] == '\t' || s[hi - 1] == '\r' || s[hi - 1] == '\n')) --hi;
    return s.substr(lo, hi - lo);
}

inline void requireFinite(double v, const string& label) {
    if (!std::isfinite(v)) {
        throw std::runtime_error("export_vrm: non-finite numeric value in " + label);
    }
}

inline void requireFiniteVec3(const V& v, const string& label) {
    if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z)) {
        throw std::runtime_error("export_vrm: non-finite vec3 in " + label);
    }
}

inline string toLowerAscii(const string& s) {
    string out = s;
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

template <typename SkelT, typename = void>
struct HasValidateVrm1InvariantsWithEyeFlag : std::false_type {};

template <typename SkelT>
struct HasValidateVrm1InvariantsWithEyeFlag<
    SkelT,
    std::void_t<decltype(std::declval<const SkelT&>().validateVrm1Invariants(std::declval<bool>()))>
> : std::true_type {};

template <typename SkelT>
inline void callValidateVrm1Invariants(const SkelT& skel, bool requireEyeBones) {
    if constexpr (HasValidateVrm1InvariantsWithEyeFlag<SkelT>::value) {
        skel.validateVrm1Invariants(requireEyeBones);
    } else {
        (void)requireEyeBones;
        skel.validateVrm1Invariants();
    }
}

inline void requireRange(double v, double lo, double hi, const string& label) {
    requireFinite(v, label);
    if (v < lo || v > hi) {
        throw std::runtime_error("export_vrm: " + label + " (" + std::to_string(v) +
                                 ") out of range [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
    }
}

inline void requireNonNeg(double v, const string& label) {
    requireFinite(v, label);
    if (v < 0.0) {
        throw std::runtime_error("export_vrm: " + label + " (" + std::to_string(v) + ") must be >= 0");
    }
}

template <size_t N>
inline void requireArrayRange(const std::array<double, N>& a, double lo, double hi, const string& label) {
    for (size_t i = 0; i < N; ++i) {
        requireRange(a[i], lo, hi, label + "[" + std::to_string(i) + "]");
    }
}

template <size_t N>
inline void requireArrayNonNeg(const std::array<double, N>& a, const string& label) {
    for (size_t i = 0; i < N; ++i) {
        requireNonNeg(a[i], label + "[" + std::to_string(i) + "]");
    }
}

inline void requireEnum(const string& val, std::initializer_list<const char*> allowed, const string& label) {
    for (const char* opt : allowed) {
        if (val == opt) return;
    }
    string opts;
    for (const char* opt : allowed) {
        if (!opts.empty()) opts += ", ";
        opts += "'";
        opts += opt;
        opts += "'";
    }
    throw std::runtime_error("export_vrm: invalid " + label + " '" + val + "' (allowed: " + opts + ")");
}

inline string stripPngSuffix(const string& s) {
    if (s.size() >= 4) {
        const size_t n = s.size();
        const unsigned char c0 = static_cast<unsigned char>(s[n - 4]);
        const unsigned char c1 = static_cast<unsigned char>(s[n - 3]);
        const unsigned char c2 = static_cast<unsigned char>(s[n - 2]);
        const unsigned char c3 = static_cast<unsigned char>(s[n - 1]);
        if (c0 == '.' &&
            (c1 == 'p' || c1 == 'P') &&
            (c2 == 'n' || c2 == 'N') &&
            (c3 == 'g' || c3 == 'G')) {
            return s.substr(0, n - 4);
        }
    }
    return s;
}

inline uint64_t hashBytesFnv1a(const vector<uint8_t>& data) noexcept {
    uint64_t h = 14695981039346656037ull;
    for (uint8_t b : data) {
        h ^= uint64_t(b);
        h *= 1099511628211ull;
    }
    return h;
}

inline string jsonStringOr(const json& obj, const char* key, const string& fallback) {
    auto it = obj.find(key);
    if (it != obj.end() && it->is_string()) return it->get<string>();
    return fallback;
}

inline double jsonDoubleOr(const json& obj, const char* key, double fallback) {
    auto it = obj.find(key);
    if (it != obj.end() && it->is_number()) {
        double v = it->get<double>();
        if (std::isfinite(v)) return v;
    }
    return fallback;
}

inline int jsonIntOr(const json& obj, const char* key, int fallback) {
    auto it = obj.find(key);
    if (it != obj.end() && it->is_number_integer()) return it->get<int>();
    return fallback;
}

inline bool jsonBoolOr(const json& obj, const char* key, bool fallback) {
    auto it = obj.find(key);
    if (it != obj.end() && it->is_boolean()) return it->get<bool>();
    return fallback;
}

template <size_t N>
inline void jsonReadArrayOr(const json& obj, const char* key, std::array<double, N>& dst) {
    auto it = obj.find(key);
    if (it == obj.end() || !it->is_array() || it->size() < N) return;
    std::array<double, N> tmp{};
    for (size_t i = 0; i < N; ++i) {
        if (!(*it)[i].is_number()) return;
        double v = (*it)[i].get<double>();
        if (!std::isfinite(v)) return;
        tmp[i] = v;
    }
    dst = tmp;
}

#ifdef _WIN32
inline std::wstring utf8ToWide(const string& p) {
    if (p.empty()) return {};
    if (p.find('\0') != string::npos) {
        throw std::invalid_argument("export_vrm: path contains embedded NUL byte");
    }
    if (p.size() > size_t((std::numeric_limits<int>::max)())) {
        throw std::runtime_error("export_vrm: UTF-8 path exceeds maximum length");
    }
    const int len = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, p.c_str(), int(p.size()), nullptr, 0);
    if (len <= 0) throw std::runtime_error("export_vrm: invalid UTF-8 path: " + p);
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

inline std::wstring foldWinInvariantLower(std::wstring ws) {
    if (ws.empty()) return ws;
    if (ws.size() <= size_t((std::numeric_limits<int>::max)())) {
        const int srcLen = static_cast<int>(ws.size());
        const int dstLen = LCMapStringEx(
            LOCALE_NAME_INVARIANT, LCMAP_LOWERCASE,
            ws.data(), srcLen, nullptr, 0, nullptr, nullptr, 0);
        if (dstLen > 0) {
            std::wstring out(static_cast<size_t>(dstLen), L'\0');
            const int written = LCMapStringEx(
                LOCALE_NAME_INVARIANT, LCMAP_LOWERCASE,
                ws.data(), srcLen, out.data(), dstLen, nullptr, nullptr, 0);
            if (written > 0) {
                if (written < dstLen) {
                    out.resize(static_cast<size_t>(written));
                }
                return out;
            }
        }
    }
    for (wchar_t& ch : ws) {
        if (ch >= L'A' && ch <= L'Z') {
            ch = static_cast<wchar_t>(ch - L'A' + L'a');
        }
    }
    return ws;
}
#endif

inline std::filesystem::path toFsPath(const string& p) {
    if (p.empty()) throw std::invalid_argument("export_vrm: empty path");
    if (p.find('\0') != string::npos) throw std::invalid_argument("export_vrm: path contains embedded NUL byte");
#ifdef _WIN32
    return std::filesystem::path(applyWinLongPathPrefix(utf8ToWide(p)));
#else
    return std::filesystem::path(p);
#endif
}

inline vector<uint8_t> readFileBytes(const string& path) {
    std::ifstream ifs(toFsPath(path), std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        throw std::runtime_error("export_vrm: failed to open file " + path);
    }
    const std::streampos szPos = ifs.tellg();
    if (szPos <= 0) throw std::runtime_error("export_vrm: empty or unreadable file " + path);
    const std::streamsize sz = static_cast<std::streamsize>(szPos);
    ifs.seekg(0, std::ios::beg);
    vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.read(reinterpret_cast<char*>(buf.data()), sz);
    if (!ifs.good() || ifs.gcount() != sz) {
        throw std::runtime_error("export_vrm: short read or I/O error reading " + path);
    }
    return buf;
}

json parseJsonFile(const string& path, const char* callerName) {
    std::ifstream ifs(toFsPath(path), std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        throw std::runtime_error(string(callerName) + ": cannot open " + path);
    }
    const std::streampos szPos = ifs.tellg();
    if (szPos < 0) {
        throw std::runtime_error(string(callerName) + ": failed to determine file size of " + path);
    }
    const std::streamsize sz = static_cast<std::streamsize>(szPos);
    ifs.seekg(0, std::ios::beg);
    string text(static_cast<size_t>(sz), '\0');
    if (sz > 0) {
        ifs.read(text.data(), sz);
        if (!ifs.good() || ifs.gcount() != sz) {
            throw std::runtime_error(string(callerName) + ": short read or I/O error reading " + path);
        }
    }
    size_t start = 0;
    if (text.size() >= 3 &&
        static_cast<unsigned char>(text[0]) == 0xEFu &&
        static_cast<unsigned char>(text[1]) == 0xBBu &&
        static_cast<unsigned char>(text[2]) == 0xBFu) {
        start = 3;
    }
    try {
        return json::parse(text.begin() + std::ptrdiff_t(start), text.end());
    } catch (const json::parse_error& e) {
        throw std::runtime_error(string(callerName) + ": JSON parse error in '" + path + "': " + e.what());
    }
}

struct VrmTempGuard {
    std::filesystem::path path;
    bool active = false;
    ~VrmTempGuard() {
        if (active && !path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }
    void dismiss() noexcept { active = false; }
};

void stageGlbFile(const string& file, const string& jsonStr, const vector<uint8_t>& bin,
                  VrmTempGuard& tmpGuard) {
    const size_t jsonPad = (4u - (jsonStr.size() % 4u)) % 4u;
    const size_t binPad  = (4u - (bin.size() % 4u)) % 4u;
    const uint64_t jsonChunkLen = uint64_t(jsonStr.size()) + uint64_t(jsonPad);
    const uint64_t binChunkLen  = bin.empty() ? 0ull : (uint64_t(bin.size()) + uint64_t(binPad));
    const uint64_t totalLen     = 12ull + 8ull + jsonChunkLen + (binChunkLen > 0ull ? (8ull + binChunkLen) : 0ull);
    const uint64_t maxU32       = uint64_t((std::numeric_limits<uint32_t>::max)());
    if (jsonChunkLen > maxU32 || binChunkLen > maxU32 || totalLen > maxU32) {
        throw std::runtime_error("export_vrm: GLB file exceeds 4 GiB uint32_t limit for " + file);
    }

    const std::filesystem::path dstPath = toFsPath(file);
    if (dstPath.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(dstPath.parent_path(), ec);
        if (ec) {
            throw std::runtime_error("export_vrm: failed to create output directory for " +
                                     file + " (" + ec.message() + ")");
        }
    }
    static std::atomic<uint64_t> tmpSeq{0};
    const uint64_t seq = tmpSeq.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
    std::wstring tmpNative = dstPath.native() + L".tmp." + std::to_wstring(GetCurrentProcessId()) + L"." + std::to_wstring(seq);
    const std::filesystem::path tmpPath(applyWinLongPathPrefix(std::move(tmpNative)));
#else
    const std::filesystem::path tmpPath = dstPath.string() + ".tmp." + std::to_string(static_cast<long long>(::getpid())) + "." + std::to_string(seq);
#endif

    tmpGuard.path = tmpPath;
    {
        std::ofstream f(tmpPath, std::ios::binary);
        if (!f.is_open()) throw std::runtime_error("export_vrm: cannot open temp file for " + file);
        tmpGuard.active = true;

        auto writeU32 = [&](uint32_t v) {
            const char b[4] = {
                static_cast<char>(v & 0xFFu),
                static_cast<char>((v >> 8) & 0xFFu),
                static_cast<char>((v >> 16) & 0xFFu),
                static_cast<char>((v >> 24) & 0xFFu)
            };
            f.write(b, 4);
        };

        // 12-byte GLB header + 8-byte JSON chunk header
        writeU32(0x46546C67u); // "glTF"
        writeU32(2u);
        writeU32(static_cast<uint32_t>(totalLen));
        writeU32(static_cast<uint32_t>(jsonChunkLen));
        writeU32(0x4E4F534Au); // "JSON"
        if (!jsonStr.empty()) {
            f.write(jsonStr.data(), static_cast<std::streamsize>(jsonStr.size()));
        }
        if (jsonPad > 0) {
            static constexpr char kSpaces[3] = {' ', ' ', ' '};
            f.write(kSpaces, static_cast<std::streamsize>(jsonPad));
        }

        // Optional BIN chunk
        if (binChunkLen > 0ull) {
            writeU32(static_cast<uint32_t>(binChunkLen));
            writeU32(0x004E4942u); // "BIN\0"
            f.write(reinterpret_cast<const char*>(bin.data()), static_cast<std::streamsize>(bin.size()));
            if (binPad > 0) {
                static constexpr char kZeros[3] = {0, 0, 0};
                f.write(kZeros, static_cast<std::streamsize>(binPad));
            }
        }

        f.flush();
        f.close();
        if (!f) {
            throw std::runtime_error("export_vrm: failed writing/closing " + file);
        }
    }
}

void publishGlbFile(VrmTempGuard& tmpGuard, const string& file) {
    const auto& tmpPath = tmpGuard.path;
    const auto dstPath = toFsPath(file);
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
        throw std::runtime_error("export_vrm: atomic MoveFileExW failed (Win32 error " +
                                 std::to_string(lastErr) + ") for " + file);
    }
#else
    std::filesystem::rename(tmpPath, dstPath);
#endif
    tmpGuard.dismiss();
}

struct MikkCornerScratch {
    vector<float>   cornerT;
    vector<float>   cornerW;
    vector<uint8_t> cornerValid;
    vector<int>     headCluster;
    struct TangentCluster {
        int    outVertIdx  = -1;
        int    nextCluster = -1;
        float  signW       = 1.0f;
        double refTx = 0.0, refTy = 0.0, refTz = 0.0;
        double sumTx = 0.0, sumTy = 0.0, sumTz = 0.0;
    };
    vector<TangentCluster> clusters;
    vector<uint8_t>        written;
};

struct MikkContextData {
    const vector<Tri>*   tris        = nullptr;
    const vector<float>* pos         = nullptr; // meters, 3*nv
    const vector<float>* nrm         = nullptr; // 3*nv
    const vector<float>* uv          = nullptr; // 2*nv
    vector<float>*       cornerT     = nullptr; // 3 * (3*nFaces)
    vector<float>*       cornerW     = nullptr; // 3*nFaces
    vector<uint8_t>*     cornerValid = nullptr; // 3*nFaces
};

int mikkGetNumFaces(const SMikkTSpaceContext* ctx) {
    const auto* d = static_cast<const MikkContextData*>(ctx->m_pUserData);
    return int(d->tris->size());
}

int mikkGetNumVerts(const SMikkTSpaceContext*, const int) { return 3; }

void mikkGetPos(const SMikkTSpaceContext* ctx, float out[3], const int iFace, const int iVert) {
    const auto* d = static_cast<const MikkContextData*>(ctx->m_pUserData);
    const int vi = (*d->tris)[size_t(iFace)][size_t(iVert)];
    out[0] = (*d->pos)[size_t(vi) * 3 + 0];
    out[1] = (*d->pos)[size_t(vi) * 3 + 1];
    out[2] = (*d->pos)[size_t(vi) * 3 + 2];
}

void mikkGetNorm(const SMikkTSpaceContext* ctx, float out[3], const int iFace, const int iVert) {
    const auto* d = static_cast<const MikkContextData*>(ctx->m_pUserData);
    const int vi = (*d->tris)[size_t(iFace)][size_t(iVert)];
    out[0] = (*d->nrm)[size_t(vi) * 3 + 0];
    out[1] = (*d->nrm)[size_t(vi) * 3 + 1];
    out[2] = (*d->nrm)[size_t(vi) * 3 + 2];
}

void mikkGetUV(const SMikkTSpaceContext* ctx, float out[2], const int iFace, const int iVert) {
    const auto* d = static_cast<const MikkContextData*>(ctx->m_pUserData);
    const int vi = (*d->tris)[size_t(iFace)][size_t(iVert)];
    out[0] = (*d->uv)[size_t(vi) * 2 + 0];
    out[1] = (*d->uv)[size_t(vi) * 2 + 1];
}

void mikkSetBasic(const SMikkTSpaceContext* ctx, const float fvTangent[3], const float fSign,
                  const int iFace, const int iVert) {
    auto* d = static_cast<MikkContextData*>(ctx->m_pUserData);
    if (!std::isfinite(fvTangent[0]) || !std::isfinite(fvTangent[1]) || !std::isfinite(fvTangent[2]) ||
        !std::isfinite(fSign)) {
        return;
    }
    const double len2 = double(fvTangent[0]) * double(fvTangent[0]) +
                        double(fvTangent[1]) * double(fvTangent[1]) +
                        double(fvTangent[2]) * double(fvTangent[2]);
    if (!std::isfinite(len2) || len2 < 1e-10) return;

    const size_t ci = size_t(iFace) * 3 + size_t(iVert);
    (*d->cornerT)[ci * 3 + 0] = fvTangent[0];
    (*d->cornerT)[ci * 3 + 1] = fvTangent[1];
    (*d->cornerT)[ci * 3 + 2] = fvTangent[2];
    (*d->cornerW)[ci]         = (fSign < 0.0f) ? -1.0f : 1.0f;
    (*d->cornerValid)[ci]     = 1u;
}

inline void orthonormalizeTangentAgainstNormal(double nx, double ny, double nz,
                                               double tx, double ty, double tz,
                                               double& outTx, double& outTy, double& outTz) {
    const double ndt = nx * tx + ny * ty + nz * tz;
    tx -= nx * ndt;
    ty -= ny * ndt;
    tz -= nz * ndt;
    const double len2 = tx * tx + ty * ty + tz * tz;
    if (!std::isfinite(len2) || len2 < 1e-10) {
        V up = (std::abs(ny) < 0.9) ? V{0.0, 1.0, 0.0} : V{1.0, 0.0, 0.0};
        V fb = unit(cross(up, V{nx, ny, nz}));
        if (mag2(fb) < 1e-10) fb = {1.0, 0.0, 0.0};
        outTx = fb.x;
        outTy = fb.y;
        outTz = fb.z;
    } else {
        const double inv = 1.0 / std::sqrt(len2);
        outTx = tx * inv;
        outTy = ty * inv;
        outTz = tz * inv;
    }
}

// Compute MikkTSpace tangents orthonormal to exported normals, cleanly splitting vertices
// across mirrored UV seams (conflicting handedness w_a != w_b) or sharp tangent breaks
// (dot(T_a, T_b) < 0.5) while keeping smooth single-sign vertices unsplit.
void computeOrthonormalMikkTangents(int nv, vector<Tri>& tris,
                                    vector<float>& pos, vector<float>& nrm, vector<float>& uv,
                                    vector<float>& outTang, vector<int>& outSplitSrcVert,
                                    MikkCornerScratch& sc) {
    outSplitSrcVert.clear();
    const size_t nFaces   = tris.size();
    const size_t nCorners = nFaces * 3;

    sc.cornerT.assign(nCorners * 3, 0.0f);
    sc.cornerW.assign(nCorners, 1.0f);
    sc.cornerValid.assign(nCorners, 0u);

    if (!tris.empty() && int(uv.size()) == nv * 2) {
        MikkContextData data{&tris, &pos, &nrm, &uv, &sc.cornerT, &sc.cornerW, &sc.cornerValid};
        SMikkTSpaceInterface iface{};
        iface.m_getNumFaces          = mikkGetNumFaces;
        iface.m_getNumVerticesOfFace = mikkGetNumVerts;
        iface.m_getPosition          = mikkGetPos;
        iface.m_getNormal            = mikkGetNorm;
        iface.m_getTexCoord          = mikkGetUV;
        iface.m_setTSpaceBasic       = mikkSetBasic;
        SMikkTSpaceContext ctx{&iface, &data};
        genTangSpaceDefault(&ctx);
    }

    sc.headCluster.assign(size_t(nv), -1);
    sc.clusters.clear();
    sc.clusters.reserve(size_t(nv) + size_t(nv) / 8 + 16);

    // Pass 1: Cluster valid corners per original vertex vi; split on w mismatch or dot(T_a, T_b) < 0.5.
    for (size_t fi = 0; fi < nFaces; ++fi) {
        for (size_t ciLocal = 0; ciLocal < 3; ++ciLocal) {
            const size_t ci = fi * 3 + ciLocal;
            if (!sc.cornerValid[ci]) continue;
            const int vi = tris[fi][ciLocal];

            const double nx = nrm[size_t(vi) * 3 + 0];
            const double ny = nrm[size_t(vi) * 3 + 1];
            const double nz = nrm[size_t(vi) * 3 + 2];
            double tx = sc.cornerT[ci * 3 + 0];
            double ty = sc.cornerT[ci * 3 + 1];
            double tz = sc.cornerT[ci * 3 + 2];
            const double ndt = nx * tx + ny * ty + nz * tz;
            tx -= nx * ndt;
            ty -= ny * ndt;
            tz -= nz * ndt;
            const double len2 = tx * tx + ty * ty + tz * tz;
            if (!std::isfinite(len2) || len2 < 1e-10) {
                sc.cornerValid[ci] = 0u;
                continue;
            }
            const double inv = 1.0 / std::sqrt(len2);
            tx *= inv;
            ty *= inv;
            tz *= inv;

            const float w = sc.cornerW[ci];
            int bestCl = -1;
            double bestDot = 0.5;

            for (int clIdx = sc.headCluster[size_t(vi)]; clIdx >= 0; clIdx = sc.clusters[size_t(clIdx)].nextCluster) {
                const auto& cl = sc.clusters[size_t(clIdx)];
                if (cl.signW != w) continue;
                const double dotRef = tx * cl.refTx + ty * cl.refTy + tz * cl.refTz;
                if (dotRef < 0.5) continue;
                const double sumL2 = cl.sumTx * cl.sumTx + cl.sumTy * cl.sumTy + cl.sumTz * cl.sumTz;
                double dotAvg = dotRef;
                if (sumL2 > 1e-12) {
                    const double invS = 1.0 / std::sqrt(sumL2);
                    dotAvg = (tx * cl.sumTx + ty * cl.sumTy + tz * cl.sumTz) * invS;
                }
                if (dotAvg >= 0.5 && (bestCl < 0 || dotAvg > bestDot)) {
                    bestCl = clIdx;
                    bestDot = dotAvg;
                }
            }

            if (bestCl >= 0) {
                auto& cl = sc.clusters[size_t(bestCl)];
                cl.sumTx += tx;
                cl.sumTy += ty;
                cl.sumTz += tz;
                tris[fi][ciLocal] = cl.outVertIdx;
            } else {
                MikkCornerScratch::TangentCluster cl;
                if (sc.headCluster[size_t(vi)] < 0) {
                    cl.outVertIdx = vi;
                } else {
                    cl.outVertIdx = nv + int(outSplitSrcVert.size());
                    outSplitSrcVert.push_back(vi);
                }
                cl.nextCluster = sc.headCluster[size_t(vi)];
                cl.signW       = w;
                cl.refTx       = tx;
                cl.refTy       = ty;
                cl.refTz       = tz;
                cl.sumTx       = tx;
                cl.sumTy       = ty;
                cl.sumTz       = tz;
                const int newClIdx = int(sc.clusters.size());
                sc.clusters.push_back(cl);
                sc.headCluster[size_t(vi)] = newClIdx;
                tris[fi][ciLocal] = cl.outVertIdx;
            }
        }
    }
    // Invalid/degenerate corners keep their original index vi (inheriting vi's first cluster or fallback).

    const int outNv = nv + int(outSplitSrcVert.size());
    if (!outSplitSrcVert.empty()) {
        pos.resize(size_t(outNv) * 3);
        nrm.resize(size_t(outNv) * 3);
        uv.resize(size_t(outNv) * 2);
        for (size_t k = 0; k < outSplitSrcVert.size(); ++k) {
            const size_t src = size_t(outSplitSrcVert[k]);
            const size_t dst = size_t(nv) + k;
            pos[dst * 3 + 0] = pos[src * 3 + 0];
            pos[dst * 3 + 1] = pos[src * 3 + 1];
            pos[dst * 3 + 2] = pos[src * 3 + 2];
            nrm[dst * 3 + 0] = nrm[src * 3 + 0];
            nrm[dst * 3 + 1] = nrm[src * 3 + 1];
            nrm[dst * 3 + 2] = nrm[src * 3 + 2];
            uv[dst * 2 + 0]  = uv[src * 2 + 0];
            uv[dst * 2 + 1]  = uv[src * 2 + 1];
        }
    }

    outTang.assign(size_t(outNv) * 4, 0.0f);
    sc.written.assign(size_t(outNv), 0u);

    for (const auto& cl : sc.clusters) {
        const size_t oi = size_t(cl.outVertIdx);
        double otx = 0.0, oty = 0.0, otz = 0.0;
        orthonormalizeTangentAgainstNormal(nrm[oi * 3 + 0], nrm[oi * 3 + 1], nrm[oi * 3 + 2],
                                           cl.sumTx, cl.sumTy, cl.sumTz,
                                           otx, oty, otz);
        outTang[oi * 4 + 0] = float(otx);
        outTang[oi * 4 + 1] = float(oty);
        outTang[oi * 4 + 2] = float(otz);
        outTang[oi * 4 + 3] = cl.signW;
        sc.written[oi] = 1u;
    }

    for (int i = 0; i < outNv; ++i) {
        const size_t oi = size_t(i);
        if (sc.written[oi]) continue;
        double otx = 0.0, oty = 0.0, otz = 0.0;
        orthonormalizeTangentAgainstNormal(nrm[oi * 3 + 0], nrm[oi * 3 + 1], nrm[oi * 3 + 2],
                                           0.0, 0.0, 0.0,
                                           otx, oty, otz);
        outTang[oi * 4 + 0] = float(otx);
        outTang[oi * 4 + 1] = float(oty);
        outTang[oi * 4 + 2] = float(otz);
        outTang[oi * 4 + 3] = 1.0f;
    }
}

void validateMaterialSpec(const MaterialSpec& ms, const string& ctx, bool validateMtoon) {
    requireEnum(ms.alphaMode, {"OPAQUE", "MASK", "BLEND"}, ctx + ".alphaMode");
    requireNonNeg(ms.alphaCutoff, ctx + ".alphaCutoff");
    requireArrayRange(ms.baseColorFactor, 0.0, 1.0, ctx + ".baseColorFactor");
    requireRange(ms.roughnessFactor, 0.0, 1.0, ctx + ".roughnessFactor");
    requireRange(ms.metallicFactor, 0.0, 1.0, ctx + ".metallicFactor");
    requireArrayNonNeg(ms.emissiveFactor, ctx + ".emissiveFactor");
    requireRange(ms.occlusionStrength, 0.0, 1.0, ctx + ".occlusionStrength");
    requireNonNeg(ms.normalScale, ctx + ".normalScale");
    if (validateMtoon) {
        requireEnum(ms.outlineWidthMode, {"none", "worldCoordinates", "screenCoordinates"}, ctx + ".outlineWidthMode");
        if (ms.renderQueueOffsetNumber < -9 || ms.renderQueueOffsetNumber > 9) {
            throw std::runtime_error("export_vrm: " + ctx + ".renderQueueOffsetNumber (" +
                                     std::to_string(ms.renderQueueOffsetNumber) + ") out of range [-9, 9]");
        }
        requireArrayRange(ms.shadeColorFactor, 0.0, 1.0, ctx + ".shadeColorFactor");
        requireRange(ms.shadingShiftFactor, -1.0, 1.0, ctx + ".shadingShiftFactor");
        requireRange(ms.shadingToonyFactor, 0.0, 1.0, ctx + ".shadingToonyFactor");
        requireRange(ms.giEqualizationFactor, 0.0, 1.0, ctx + ".giEqualizationFactor");
        requireArrayNonNeg(ms.matcapFactor, ctx + ".matcapFactor");
        requireArrayNonNeg(ms.parametricRimColorFactor, ctx + ".parametricRimColorFactor");
        requireNonNeg(ms.parametricRimFresnelPowerFactor, ctx + ".parametricRimFresnelPowerFactor");
        requireFinite(ms.parametricRimLiftFactor, ctx + ".parametricRimLiftFactor");
        requireRange(ms.rimLightingMixFactor, 0.0, 1.0, ctx + ".rimLightingMixFactor");
        requireNonNeg(ms.outlineWidthFactor, ctx + ".outlineWidthFactor");
        requireArrayRange(ms.outlineColorFactor, 0.0, 1.0, ctx + ".outlineColorFactor");
        requireRange(ms.outlineLightingMixFactor, 0.0, 1.0, ctx + ".outlineLightingMixFactor");
    }
}

enum class MorphStorage : uint8_t {
    ZeroOnly = 0, // nnz == 0: glTF 2.0 sec 3.6.2.1 bufferView-less zero-initialized accessor
    Sparse   = 1, // 0 < nnz && sparseBytes < (denseBytes * 3) / 4
    Dense    = 2, // Dense VEC3 float buffer
};

struct PreparedMorphTarget {
    string               name;
    MorphStorage         storage         = MorphStorage::ZeroOnly;
    bool                 hasNonZeroDelta = false;
    int                  nnz             = 0;
    bool                 sparseUseU32    = false;
    std::array<float, 3> dmn{0.0f, 0.0f, 0.0f};
    std::array<float, 3> dmx{0.0f, 0.0f, 0.0f};
    vector<uint16_t>     sparseIdx16;
    vector<uint32_t>     sparseIdx32;
    vector<float>        sparseVal;
    vector<float>        densePos;

    uint64_t estimatedBinBytes() const noexcept {
        if (storage == MorphStorage::ZeroOnly) return 0ull;
        if (storage == MorphStorage::Sparse) {
            const uint64_t idxBytes = sparseUseU32 ? 4ull : 2ull;
            const uint64_t idxPad   = ((uint64_t(nnz) * idxBytes) + 3ull) & ~3ull;
            return idxPad + uint64_t(nnz) * 12ull + 8ull;
        }
        return uint64_t(densePos.size()) * sizeof(float) + 4ull;
    }
};

struct PreparedPart {
    size_t                      srcPartIdx  = 0;
    string                      name;
    string                      materialName;
    int                         compactedNv = 0;
    int                         outNv       = 0;
    vector<int>                 compactedToOrig; // Empty when identity (uncompacted)
    vector<int>                 splitSrcVert;    // Maps outV >= compactedNv -> compacted index in [0, compactedNv)
    vector<float>               pos;
    vector<float>               nrm;
    vector<float>               uv;
    vector<float>               tang; // Empty when !computeTangents
    bool                        useU32Idx = false;
    vector<uint16_t>            idx16;
    vector<uint32_t>            idx32;
    vector<uint16_t>            jBuf; // Pre-normalized JOINTS_0 (4 * outNv when hasRig)
    vector<float>               wBuf; // Pre-normalized WEIGHTS_0 (4 * outNv when hasRig)
    vector<PreparedMorphTarget> morphs;
    std::array<float, 3>        mn{0.0f, 0.0f, 0.0f};
    std::array<float, 3>        mx{0.0f, 0.0f, 0.0f};
};

struct PreparedVrmExport {
    vector<PreparedPart>    parts;
    vector<vector<uint8_t>> cachedPngBytes;
    vector<uint64_t>        cachedPngHash;
    vector<uint8_t>         pngLoaded;
    vector<uint8_t>         pngHashed;
    vector<uint8_t>         texIsDup;

    const vector<uint8_t>& getPngBytes(const VrmScene& scene, size_t texIdx) {
        const auto& ta = scene.textures[texIdx];
        if (!ta.pngBytes.empty()) return ta.pngBytes;
        if (!pngLoaded[texIdx]) {
            cachedPngBytes[texIdx] = readFileBytes(ta.pngPath);
            pngLoaded[texIdx] = 1u;
        }
        return cachedPngBytes[texIdx];
    }

    uint64_t getPngHash(const VrmScene& scene, size_t texIdx) {
        if (!pngHashed[texIdx]) {
            cachedPngHash[texIdx] = hashBytesFnv1a(getPngBytes(scene, texIdx));
            pngHashed[texIdx] = 1u;
        }
        return cachedPngHash[texIdx];
    }
};

PreparedVrmExport prepareVrmExport(const VrmScene& scene) {
    // Validate core PBR MaterialSpec fields/enums/bounds & reject duplicate names upfront (MToon fields validated on VRM serialize).
    std::unordered_set<string> seenMatNames;
    seenMatNames.reserve(scene.materials.size());
    for (const auto& ms : scene.materials) {
        validateMaterialSpec(ms, "MaterialSpec '" + ms.name + "'", /*validateMtoon=*/false);
        if (!seenMatNames.insert(ms.name).second) {
            throw std::runtime_error("export_vrm: duplicate MaterialSpec name '" + ms.name + "'");
        }
    }

    PreparedVrmExport prep;
    prep.cachedPngBytes.resize(scene.textures.size());
    prep.cachedPngHash.assign(scene.textures.size(), 0ull);
    prep.pngLoaded.assign(scene.textures.size(), 0u);
    prep.pngHashed.assign(scene.textures.size(), 0u);
    prep.texIsDup.assign(scene.textures.size(), 0u);
    prep.parts.reserve(scene.parts.size());

    // Reject duplicate TextureAsset::name unless identical path/bytes (skip cleanly) (P2-1).
    {
        std::unordered_map<string, size_t> seenTexName;
        seenTexName.reserve(scene.textures.size());
        for (size_t ti = 0; ti < scene.textures.size(); ++ti) {
            const auto& ta = scene.textures[ti];
            auto it = seenTexName.find(ta.name);
            if (it == seenTexName.end()) {
                seenTexName.emplace(ta.name, ti);
                continue;
            }
            const auto& prev = scene.textures[it->second];
            bool identical = false;
            if (!ta.pngBytes.empty() || !prev.pngBytes.empty()) {
                identical = (!ta.pngBytes.empty() && !prev.pngBytes.empty() && ta.pngBytes == prev.pngBytes);
            } else if (ta.pngPath == prev.pngPath) {
                identical = true;
            } else if (!ta.pngPath.empty() && !prev.pngPath.empty()) {
                auto normalizeTexPath = [](const string& rawPath) -> std::filesystem::path {
                    const std::filesystem::path p = toFsPath(rawPath);
                    std::error_code ec;
                    const std::filesystem::path absP = std::filesystem::absolute(p, ec);
                    std::filesystem::path norm = (ec ? p : absP).lexically_normal();
#ifdef _WIN32
                    return std::filesystem::path(foldWinInvariantLower(norm.native()));
#else
                    return norm;
#endif
                };
                identical = (normalizeTexPath(ta.pngPath) == normalizeTexPath(prev.pngPath));
            }
            if (!identical) {
                throw std::runtime_error("export_vrm: duplicate TextureAsset name '" + ta.name +
                                         "' with conflicting path/bytes");
            }
            prep.texIsDup[ti] = 1u;
        }
    }

    const bool hasRig = scene.exportRig && !scene.skeleton.joints.empty();
    const int  nJ     = int(scene.skeleton.joints.size());

    // Hoisted per-part scratch buffers (OPT-2, OPT-4).
    Mesh              orientedMesh;
    vector<int>       perm;
    vector<V>         vNorms;
    vector<Tri>       tris;
    vector<float>     tmpDPos;
    MikkCornerScratch mikkScratch;

    const float fltMax = (std::numeric_limits<float>::max)();

    for (size_t partIdx = 0; partIdx < scene.parts.size(); ++partIdx) {
        const auto& part = scene.parts[partIdx];
        if (part.mesh.faces.empty() || part.mesh.num() == 0) continue;

        const int origNv = part.mesh.num();
        if (!part.mesh.uv.empty() && int(part.mesh.uv.size()) != origNv) {
            throw std::runtime_error("export_vrm: mesh part '" + part.mesh.name + "' uv count (" +
                                     std::to_string(part.mesh.uv.size()) + ") != vertex count (" +
                                     std::to_string(origNv) + ")");
        }
        if (!part.customNormals.empty() && int(part.customNormals.size()) != origNv) {
            throw std::runtime_error("export_vrm: mesh part '" + part.mesh.name + "' customNormals count (" +
                                     std::to_string(part.customNormals.size()) + ") != vertex count (" +
                                     std::to_string(origNv) + ")");
        }
        if (!part.skin.empty() && int(part.skin.size()) != origNv) {
            throw std::runtime_error("export_vrm: mesh part '" + part.mesh.name + "' skin vertex count (" +
                                     std::to_string(part.skin.size()) + ") != vertex count (" +
                                     std::to_string(origNv) + ")");
        }
        std::unordered_set<string> seenMorphNames;
        seenMorphNames.reserve(part.morphTargets.size());
        for (const auto& mt : part.morphTargets) {
            if (!seenMorphNames.insert(mt.name).second) {
                throw std::runtime_error("export_vrm: mesh part '" + part.mesh.name +
                                         "' has duplicate morph target name '" + mt.name + "'");
            }
            if (!mt.deltaPosMm.empty() && int(mt.deltaPosMm.size()) != origNv) {
                throw std::runtime_error("export_vrm: mesh part '" + part.mesh.name + "' morph '" + mt.name +
                                         "' delta count (" + std::to_string(mt.deltaPosMm.size()) +
                                         ") != vertex count (" + std::to_string(origNv) + ")");
            }
        }

        // P2-2: Validate quad vertex indices, collapsed edges, and diagonals unconditionally
        // before orientMesh branching so orientMesh=false also rejects corrupt faces.
        if (part.orientMesh) {
            perm.assign(size_t(origNv), -1);
        }
        for (size_t fi = 0; fi < part.mesh.faces.size(); ++fi) {
            const auto& f = part.mesh.faces[fi];
            for (int k = 0; k < 4; ++k) {
                const int vi = f[size_t(k)];
                if (vi < 0 || vi >= origNv) {
                    throw std::out_of_range("export_vrm: " + part.mesh.name +
                                            " face vertex index out of range in face " + std::to_string(fi));
                }
                if (vi == f[size_t((k + 1) & 3)]) {
                    throw std::runtime_error("export_vrm: " + part.mesh.name +
                                             " degenerate collapsed edge in face " + std::to_string(fi));
                }
                if (part.orientMesh) {
                    perm[size_t(vi)] = 0;
                }
            }
            if (f[0] == f[2] || f[1] == f[3]) {
                throw std::runtime_error("export_vrm: " + part.mesh.name +
                                         " degenerate diagonal vertex in face " + std::to_string(fi));
            }
        }

        const Mesh* mPtr = nullptr;
        vector<int> compactedToOrig;

        if (part.orientMesh) {
            // Replicate subdiv.hpp::Mesh::compact() exact vertex permutation before calling orient(false).
            int compactedNv = 0;
            for (int i = 0; i < origNv; ++i) {
                if (perm[size_t(i)] == 0) {
                    perm[size_t(i)] = compactedNv++;
                }
            }

            orientedMesh.name = part.mesh.name;
            orientedMesh.p    = part.mesh.p;
            orientedMesh.uv.clear();
            if (part.mesh.uv.size() == size_t(origNv)) {
                orientedMesh.uv = part.mesh.uv;
            }
            orientedMesh.faces = part.mesh.faces;
            orientedMesh.group.clear();
            orientedMesh.creases.clear();
            orientedMesh.orient(false);

            if (orientedMesh.num() != compactedNv) {
                throw std::runtime_error("export_vrm: internal compaction vertex count mismatch on '" +
                                         part.mesh.name + "'");
            }
            if (compactedNv != origNv) {
                compactedToOrig.resize(size_t(compactedNv));
                for (int i = 0; i < origNv; ++i) {
                    if (perm[size_t(i)] >= 0) {
                        compactedToOrig[size_t(perm[size_t(i)])] = i;
                    }
                }
            }
            mPtr = &orientedMesh;
        } else {
            // OPT-4: avoid copying part.mesh when !part.orientMesh.
            mPtr = &part.mesh;
        }

        const Mesh& mRef = *mPtr;
        tris = mRef.triangles();
        if (tris.empty() || mRef.num() == 0) continue;

        const int nv = mRef.num();
        PreparedPart pp;
        pp.srcPartIdx      = partIdx;
        pp.name            = mRef.name;
        pp.materialName    = part.materialName;
        pp.compactedNv     = nv;
        pp.compactedToOrig = std::move(compactedToOrig);

        if (!part.customNormals.empty()) {
            vNorms.resize(size_t(nv));
            if (pp.compactedToOrig.empty()) {
                vNorms = part.customNormals;
            } else {
                for (int i = 0; i < nv; ++i) {
                    vNorms[size_t(i)] = part.customNormals[size_t(pp.compactedToOrig[size_t(i)])];
                }
            }
        } else {
            vNorms.assign(size_t(nv), V{});
            for (const auto& t : tris) {
                const V fn = cross(mRef.p[size_t(t[1])] - mRef.p[size_t(t[0])],
                                   mRef.p[size_t(t[2])] - mRef.p[size_t(t[0])]);
                vNorms[size_t(t[0])] += fn;
                vNorms[size_t(t[1])] += fn;
                vNorms[size_t(t[2])] += fn;
            }
        }

        pp.pos.resize(size_t(nv) * 3);
        pp.nrm.resize(size_t(nv) * 3);
        pp.uv.resize(size_t(nv) * 2);
        pp.mn = { fltMax,  fltMax,  fltMax};
        pp.mx = {-fltMax, -fltMax, -fltMax};

        const bool hasUv = (mRef.uv.size() == size_t(nv));
        for (int i = 0; i < nv; ++i) {
            const V& vp = mRef.p[size_t(i)];
            if (!std::isfinite(vp.x) || !std::isfinite(vp.y) || !std::isfinite(vp.z)) {
                throw std::runtime_error("export_vrm: " + mRef.name + " non-finite vertex position at " +
                                         std::to_string(i));
            }
            const V pm = vp / 1000.0;
            float px = float(pm.x);
            float py = float(pm.y);
            float pz = float(pm.z);
            if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) {
                throw std::runtime_error("export_vrm: " + mRef.name + " vertex position overflows float32 at " +
                                         std::to_string(i));
            }
            if (px == 0.0f) px = 0.0f;
            if (py == 0.0f) py = 0.0f;
            if (pz == 0.0f) pz = 0.0f;
            pp.pos[size_t(i) * 3 + 0] = px;
            pp.pos[size_t(i) * 3 + 1] = py;
            pp.pos[size_t(i) * 3 + 2] = pz;
            pp.mn[0] = (std::min)(pp.mn[0], px);
            pp.mn[1] = (std::min)(pp.mn[1], py);
            pp.mn[2] = (std::min)(pp.mn[2], pz);
            pp.mx[0] = (std::max)(pp.mx[0], px);
            pp.mx[1] = (std::max)(pp.mx[1], py);
            pp.mx[2] = (std::max)(pp.mx[2], pz);

            // P2-3: Reject non-finite (and zero-length) customNormals; keep (0,1,0) fallback
            // ONLY for zero-length computed normals of degenerate faces.
            if (!part.customNormals.empty()) {
                const V& cn = vNorms[size_t(i)];
                if (!std::isfinite(cn.x) || !std::isfinite(cn.y) || !std::isfinite(cn.z)) {
                    throw std::runtime_error("export_vrm: " + mRef.name + " non-finite customNormal at vertex " +
                                             std::to_string(i));
                }
                const V un = unit(cn);
                const float nx = float(un.x);
                const float ny = float(un.y);
                const float nz = float(un.z);
                if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz) ||
                    (nx * nx + ny * ny + nz * nz) < 1e-12f) {
                    throw std::runtime_error("export_vrm: " + mRef.name + " zero-length customNormal at vertex " +
                                             std::to_string(i));
                }
                pp.nrm[size_t(i) * 3 + 0] = nx;
                pp.nrm[size_t(i) * 3 + 1] = ny;
                pp.nrm[size_t(i) * 3 + 2] = nz;
            } else {
                const V un = unit(vNorms[size_t(i)]);
                float nx = float(un.x);
                float ny = float(un.y);
                float nz = float(un.z);
                if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz) ||
                    (nx * nx + ny * ny + nz * nz) < 1e-12f) {
                    nx = 0.0f;
                    ny = 1.0f;
                    nz = 0.0f;
                }
                pp.nrm[size_t(i) * 3 + 0] = nx;
                pp.nrm[size_t(i) * 3 + 1] = ny;
                pp.nrm[size_t(i) * 3 + 2] = nz;
            }

            float ux = 0.0f;
            float uy = 0.0f;
            if (hasUv) {
                const V& vt = mRef.uv[size_t(i)];
                if (!std::isfinite(vt.x) || !std::isfinite(vt.y)) {
                    throw std::runtime_error("export_vrm: " + mRef.name + " non-finite UV at vertex " +
                                             std::to_string(i));
                }
                const float fx = float(vt.x);
                const float fy = float(vt.y);
                if (!std::isfinite(fx) || !std::isfinite(fy)) {
                    throw std::runtime_error("export_vrm: " + mRef.name + " UV overflows float32 at vertex " +
                                             std::to_string(i));
                }
                ux = fx;
                uy = fy;
            }
            pp.uv[size_t(i) * 2 + 0] = ux;
            pp.uv[size_t(i) * 2 + 1] = uy;
        }

        if (part.computeTangents) {
            computeOrthonormalMikkTangents(nv, tris, pp.pos, pp.nrm, pp.uv,
                                           pp.tang, pp.splitSrcVert, mikkScratch);
        }
        pp.outNv = int(pp.pos.size() / 3);

        // OPT-2: Pre-pack triangle indices once for both .vrm and .glb.
        pp.useU32Idx = (pp.outNv >= 65535);
        if (!pp.useU32Idx) {
            pp.idx16.reserve(tris.size() * 3);
            for (const auto& t : tris) {
                pp.idx16.push_back(uint16_t(t[0]));
                pp.idx16.push_back(uint16_t(t[1]));
                pp.idx16.push_back(uint16_t(t[2]));
            }
        } else {
            pp.idx32.reserve(tris.size() * 3);
            for (const auto& t : tris) {
                pp.idx32.push_back(uint32_t(t[0]));
                pp.idx32.push_back(uint32_t(t[1]));
                pp.idx32.push_back(uint32_t(t[2]));
            }
        }

        // OPT-2: Pre-normalize VertexSkin ONCE per compactedNv (copying to split vertices).
        if (hasRig) {
            pp.jBuf.resize(size_t(pp.outNv) * 4);
            pp.wBuf.resize(size_t(pp.outNv) * 4);
            if (!part.skin.empty()) {
                for (int i = 0; i < pp.compactedNv; ++i) {
                    const int origV = pp.compactedToOrig.empty() ? i : pp.compactedToOrig[size_t(i)];
                    skinning::VertexSkin vs = part.skin.verts[size_t(origV)];
                    skinning::normalizeVertexSkin(vs, nJ, 0);
                    for (int c = 0; c < 4; ++c) {
                        pp.jBuf[size_t(i) * 4 + size_t(c)] = vs.joints[size_t(c)];
                        pp.wBuf[size_t(i) * 4 + size_t(c)] = vs.weights[size_t(c)];
                    }
                }
                for (size_t k = 0; k < pp.splitSrcVert.size(); ++k) {
                    const size_t src = size_t(pp.splitSrcVert[k]);
                    const size_t dst = size_t(pp.compactedNv) + k;
                    for (size_t c = 0; c < 4; ++c) {
                        pp.jBuf[dst * 4 + c] = pp.jBuf[src * 4 + c];
                        pp.wBuf[dst * 4 + c] = pp.wBuf[src * 4 + c];
                    }
                }
            } else {
                std::fill(pp.jBuf.begin(), pp.jBuf.end(), uint16_t(0));
                std::fill(pp.wBuf.begin(), pp.wBuf.end(), 0.0f);
                for (int i = 0; i < pp.outNv; ++i) {
                    pp.wBuf[size_t(i) * 4 + 0] = 1.0f;
                }
            }
        }

        // OPT-1, OPT-2, P1-14, P2-3: Validate & pre-pack morph targets (ZeroOnly / Sparse / Dense) once.
        if (!part.morphTargets.empty()) {
            pp.morphs.reserve(part.morphTargets.size());
            const size_t outFloats = size_t(pp.outNv) * 3;
            for (const auto& mt : part.morphTargets) {
                PreparedMorphTarget pmt;
                pmt.name = mt.name;
                if (mt.deltaPosMm.empty()) {
                    pmt.storage         = MorphStorage::ZeroOnly;
                    pmt.hasNonZeroDelta = false;
                    pmt.nnz             = 0;
                    pmt.dmn             = {0.0f, 0.0f, 0.0f};
                    pmt.dmx             = {0.0f, 0.0f, 0.0f};
                    pp.morphs.push_back(std::move(pmt));
                    continue;
                }

                tmpDPos.resize(outFloats);
                int nnz = 0;
                for (int i = 0; i < pp.compactedNv; ++i) {
                    const int origV = pp.compactedToOrig.empty() ? i : pp.compactedToOrig[size_t(i)];
                    const V& dv = mt.deltaPosMm[size_t(origV)];
                    if (!std::isfinite(dv.x) || !std::isfinite(dv.y) || !std::isfinite(dv.z)) {
                        throw std::runtime_error("export_vrm: " + pp.name + " morph '" + mt.name +
                                                 "' non-finite deltaPosMm at vertex " + std::to_string(i));
                    }
                    float dx = float(dv.x / 1000.0);
                    float dy = float(dv.y / 1000.0);
                    float dz = float(dv.z / 1000.0);
                    if (!std::isfinite(dx) || !std::isfinite(dy) || !std::isfinite(dz)) {
                        throw std::runtime_error("export_vrm: " + pp.name + " morph '" + mt.name +
                                                 "' deltaPosMm overflows float32 at vertex " + std::to_string(i));
                    }
                    if (dx == 0.0f) dx = 0.0f;
                    if (dy == 0.0f) dy = 0.0f;
                    if (dz == 0.0f) dz = 0.0f;
                    tmpDPos[size_t(i) * 3 + 0] = dx;
                    tmpDPos[size_t(i) * 3 + 1] = dy;
                    tmpDPos[size_t(i) * 3 + 2] = dz;
                    if (std::abs(dx) > 1e-9f || std::abs(dy) > 1e-9f || std::abs(dz) > 1e-9f) {
                        ++nnz;
                    }
                }
                for (size_t k = 0; k < pp.splitSrcVert.size(); ++k) {
                    const size_t src = size_t(pp.splitSrcVert[k]);
                    const size_t dst = size_t(pp.compactedNv) + k;
                    const float dx = tmpDPos[src * 3 + 0];
                    const float dy = tmpDPos[src * 3 + 1];
                    const float dz = tmpDPos[src * 3 + 2];
                    tmpDPos[dst * 3 + 0] = dx;
                    tmpDPos[dst * 3 + 1] = dy;
                    tmpDPos[dst * 3 + 2] = dz;
                    if (std::abs(dx) > 1e-9f || std::abs(dy) > 1e-9f || std::abs(dz) > 1e-9f) {
                        ++nnz;
                    }
                }

                if (nnz == 0) {
                    pmt.storage         = MorphStorage::ZeroOnly;
                    pmt.hasNonZeroDelta = false;
                    pmt.nnz             = 0;
                    pmt.dmn             = {0.0f, 0.0f, 0.0f};
                    pmt.dmx             = {0.0f, 0.0f, 0.0f};
                } else {
                    pmt.hasNonZeroDelta = true;
                    pmt.nnz             = nnz;
                    const bool sparseU32     = (pp.outNv >= 65535);
                    const uint64_t idxBytes  = sparseU32 ? 4ull : 2ull;
                    const uint64_t alignedId = ((uint64_t(nnz) * idxBytes) + 3ull) & ~3ull;
                    const uint64_t sparseB   = alignedId + uint64_t(nnz) * 12ull;
                    const uint64_t denseB    = uint64_t(pp.outNv) * 12ull;

                    if (sparseB < (denseB * 3ull) / 4ull) {
                        pmt.storage      = MorphStorage::Sparse;
                        pmt.sparseUseU32 = sparseU32;
                        if (sparseU32) pmt.sparseIdx32.reserve(size_t(nnz));
                        else           pmt.sparseIdx16.reserve(size_t(nnz));
                        pmt.sparseVal.reserve(size_t(nnz) * 3);
                        pmt.dmn = { fltMax,  fltMax,  fltMax};
                        pmt.dmx = {-fltMax, -fltMax, -fltMax};
                        for (int i = 0; i < pp.outNv; ++i) {
                            const float dx = tmpDPos[size_t(i) * 3 + 0];
                            const float dy = tmpDPos[size_t(i) * 3 + 1];
                            const float dz = tmpDPos[size_t(i) * 3 + 2];
                            if (std::abs(dx) > 1e-9f || std::abs(dy) > 1e-9f || std::abs(dz) > 1e-9f) {
                                if (sparseU32) pmt.sparseIdx32.push_back(uint32_t(i));
                                else           pmt.sparseIdx16.push_back(uint16_t(i));
                                pmt.sparseVal.push_back(dx);
                                pmt.sparseVal.push_back(dy);
                                pmt.sparseVal.push_back(dz);
                                pmt.dmn[0] = (std::min)(pmt.dmn[0], dx);
                                pmt.dmn[1] = (std::min)(pmt.dmn[1], dy);
                                pmt.dmn[2] = (std::min)(pmt.dmn[2], dz);
                                pmt.dmx[0] = (std::max)(pmt.dmx[0], dx);
                                pmt.dmx[1] = (std::max)(pmt.dmx[1], dy);
                                pmt.dmx[2] = (std::max)(pmt.dmx[2], dz);
                            }
                        }
                        // Include implicit 0.0f from unpatched vertices in accessor min/max (glTF 2.0 sec 3.6.2.3).
                        if (nnz < pp.outNv) {
                            for (size_t c = 0; c < 3; ++c) {
                                pmt.dmn[c] = (std::min)(pmt.dmn[c], 0.0f);
                                pmt.dmx[c] = (std::max)(pmt.dmx[c], 0.0f);
                            }
                        }
                    } else {
                        pmt.storage  = MorphStorage::Dense;
                        pmt.densePos = tmpDPos;
                        pmt.dmn = { fltMax,  fltMax,  fltMax};
                        pmt.dmx = {-fltMax, -fltMax, -fltMax};
                        for (int i = 0; i < pp.outNv; ++i) {
                            const float dx = pmt.densePos[size_t(i) * 3 + 0];
                            const float dy = pmt.densePos[size_t(i) * 3 + 1];
                            const float dz = pmt.densePos[size_t(i) * 3 + 2];
                            pmt.dmn[0] = (std::min)(pmt.dmn[0], dx);
                            pmt.dmn[1] = (std::min)(pmt.dmn[1], dy);
                            pmt.dmn[2] = (std::min)(pmt.dmn[2], dz);
                            pmt.dmx[0] = (std::max)(pmt.dmx[0], dx);
                            pmt.dmx[1] = (std::max)(pmt.dmx[1], dy);
                            pmt.dmx[2] = (std::max)(pmt.dmx[2], dz);
                        }
                    }
                }
                pp.morphs.push_back(std::move(pmt));
            }
        }

        prep.parts.push_back(std::move(pp));
    }

    return prep;
}

void serializeContainer(const string& outPath, const VrmScene& scene, PreparedVrmExport& prep,
                        bool isVrm, VrmTempGuard& staged) {
    if (prep.parts.empty()) {
        if (isVrm) {
            throw std::runtime_error("Cannot export VRM with zero valid meshes");
        }
    }
    const bool hasRig = scene.exportRig && !scene.skeleton.joints.empty();
    const bool hasMeshes = !prep.parts.empty();
    if (isVrm && !hasRig) {
        throw std::runtime_error(
            "export_vrm: VRM 1.0 export requires exportRig=true and a non-empty humanoid skeleton");
    }

    // Prepare material list (omitted on empty-mesh PBR GLB for glTF 2.0 compliance).
    vector<MaterialSpec> matList;
    if (hasMeshes) {
        matList = scene.materials;
        if (matList.empty()) matList.push_back(MaterialSpec{});
        for (const auto& ms : matList) {
            validateMaterialSpec(ms, "MaterialSpec '" + ms.name + "'", /*validateMtoon=*/isVrm);
        }
    }

    // P2-1: Collect only texture names actively referenced by matList (for BOTH .vrm and .glb,
    // omitting outlineMaskTex when outlineWidthMode == "none" so unreferenced atlases are never embedded).
    std::unordered_set<string> usedTex;
    if (hasMeshes) {
        usedTex.reserve(matList.size() * (isVrm ? 7u : 4u) + 8u);
        for (const auto& ms : matList) {
            if (!ms.baseColorTex.empty()) usedTex.insert(ms.baseColorTex);
            if (!ms.normalTex.empty())    usedTex.insert(ms.normalTex);
            if (!ms.ormTex.empty())       usedTex.insert(ms.ormTex);
            if (!ms.emissiveTex.empty())  usedTex.insert(ms.emissiveTex);
            if (isVrm) {
                if (!ms.shadeTex.empty())  usedTex.insert(ms.shadeTex);
                if (!ms.matcapTex.empty()) usedTex.insert(ms.matcapTex);
                if (!ms.outlineMaskTex.empty() && ms.outlineWidthMode != "none") {
                    usedTex.insert(ms.outlineMaskTex);
                }
            }
        }
    }

    // Load required PNG bytes once via PreparedVrmExport cache, deduplicate identical PNG payloads (OPT-6),
    // and compute exact bin.reserve / JSON array reserve estimates (OPT-2, OPT-7).
    vector<size_t> uniqueTexIndices;
    vector<std::pair<size_t, size_t>> aliasedTex; // (aliasSrcTexIdx, canonicalSrcTexIdx)
    uint64_t estBin = 0;
    size_t estBufferViews = 0;
    size_t estAccessors   = 0;
    if (hasMeshes) {
        uniqueTexIndices.reserve(scene.textures.size());
        std::unordered_map<uint64_t, vector<size_t>> pngHashBuckets;
        pngHashBuckets.reserve(scene.textures.size());
        for (size_t ti = 0; ti < scene.textures.size(); ++ti) {
            if (prep.texIsDup[ti]) continue;
            const auto& ta = scene.textures[ti];
            if (usedTex.find(ta.name) == usedTex.end()) continue;
            const auto& png = prep.getPngBytes(scene, ti);

            const uint64_t h = prep.getPngHash(scene, ti);
            size_t matchedCanon = size_t(-1);
            auto bIt = pngHashBuckets.find(h);
            if (bIt != pngHashBuckets.end()) {
                for (size_t candTi : bIt->second) {
                    const auto& candPng = prep.getPngBytes(scene, candTi);
                    if (candPng.size() == png.size() &&
                        std::memcmp(candPng.data(), png.data(), png.size()) == 0) {
                        matchedCanon = candTi;
                        break;
                    }
                }
            }
            if (matchedCanon != size_t(-1)) {
                aliasedTex.emplace_back(ti, matchedCanon);
            } else {
                pngHashBuckets[h].push_back(ti);
                uniqueTexIndices.push_back(ti);
                estBin += uint64_t(png.size()) + 4ull;
                ++estBufferViews;
            }
        }
    }
    if (hasRig) {
        estBin += uint64_t(scene.skeleton.joints.size()) * 16ull * sizeof(float) + 4ull;
        ++estBufferViews;
        ++estAccessors;
    }
    size_t totalMorphCount = 0;
    for (const auto& pp : prep.parts) {
        const uint64_t outNvU = uint64_t(pp.outNv);
        estBin += outNvU * (3ull + 3ull + 2ull) * sizeof(float) + 12ull;
        estBufferViews += 4u; // pos, nrm, uv, idx
        estAccessors   += 4u;
        if (!pp.tang.empty()) {
            estBin += outNvU * 4ull * sizeof(float) + 4ull;
            ++estBufferViews;
            ++estAccessors;
        }
        estBin += pp.useU32Idx
            ? (uint64_t(pp.idx32.size()) * sizeof(uint32_t) + 4ull)
            : (uint64_t(pp.idx16.size()) * sizeof(uint16_t) + 4ull);
        if (hasRig) {
            estBin += outNvU * 4ull * (sizeof(uint16_t) + sizeof(float)) + 8ull;
            estBufferViews += 2u;
            estAccessors   += 2u;
        }
        totalMorphCount += pp.morphs.size();
        for (const auto& pmt : pp.morphs) {
            estBin += pmt.estimatedBinBytes();
            ++estAccessors;
            if (pmt.storage == MorphStorage::Sparse) estBufferViews += 2u;
            else if (pmt.storage == MorphStorage::Dense) ++estBufferViews;
        }
    }

    const uint64_t maxU32 = uint64_t((std::numeric_limits<uint32_t>::max)());
    if (estBin > maxU32) {
        throw std::runtime_error("export_vrm: estimated binary buffer exceeds 4 GiB uint32_t limit");
    }

    vector<uint8_t> bin;
    if (estBin > 0) bin.reserve(static_cast<size_t>(estBin));

    json bufferViews = json::array();
    json accessors   = json::array();
    json images      = json::array();
    json samplers    = json::array();
    json textures    = json::array();
    json materials   = json::array();
    json meshes      = json::array();
    json nodes       = json::array();
    json skins       = json::array();
    bufferViews.get_ref<json::array_t&>().reserve(estBufferViews);
    accessors.get_ref<json::array_t&>().reserve(estAccessors);
    images.get_ref<json::array_t&>().reserve(uniqueTexIndices.size());
    textures.get_ref<json::array_t&>().reserve(uniqueTexIndices.size());
    materials.get_ref<json::array_t&>().reserve(matList.size());
    meshes.get_ref<json::array_t&>().reserve(prep.parts.size());
    nodes.get_ref<json::array_t&>().reserve(1u + (hasRig ? scene.skeleton.joints.size() : 0u) + prep.parts.size());

    auto pushRawBytes = [&](const void* ptr, size_t byteLen, int target = 0) -> int {
        const size_t prePad = (4u - (bin.size() % 4u)) % 4u;
        const size_t postPad = (4u - (byteLen % 4u)) % 4u;
        if (uint64_t(bin.size()) + uint64_t(prePad) + uint64_t(byteLen) + uint64_t(postPad) > maxU32) {
            throw std::runtime_error("export_vrm: binary buffer exceeds 4 GiB uint32_t limit");
        }
        while (bin.size() % 4 != 0) bin.push_back(0);
        const size_t offset = bin.size();
        const auto* src = static_cast<const uint8_t*>(ptr);
        bin.insert(bin.end(), src, src + byteLen);
        while (bin.size() % 4 != 0) bin.push_back(0);
        json bv = {{"buffer", 0}, {"byteOffset", offset}, {"byteLength", byteLen}};
        if (target != 0) bv["target"] = target;
        const int bvIdx = int(bufferViews.size());
        bufferViews.push_back(std::move(bv));
        return bvIdx;
    };

    auto pushAccessor = [&](const void* ptr, size_t byteLen, int count, int compType,
                            const string& typeStr, int target = 0,
                            const json* minArr = nullptr, const json* maxArr = nullptr) -> int {
        const int bvIdx = pushRawBytes(ptr, byteLen, target);
        json acc = {
            {"bufferView", bvIdx},
            {"componentType", compType},
            {"count", count},
            {"type", typeStr}
        };
        if (minArr) acc["min"] = *minArr;
        if (maxArr) acc["max"] = *maxArr;
        const int accIdx = int(accessors.size());
        accessors.push_back(std::move(acc));
        return accIdx;
    };

    // 1. Samplers & Embedded PNG Images / Textures (OPT-6 deduplicated payloads)
    std::unordered_map<string, int> texNameToIdx;
    texNameToIdx.reserve(uniqueTexIndices.size() + aliasedTex.size());
    if (!uniqueTexIndices.empty()) {
        samplers.push_back({{"magFilter", 9729}, {"minFilter", 9987}, {"wrapS", 33071}, {"wrapT", 33071}});
        std::unordered_map<size_t, int> canonToEmittedTex;
        canonToEmittedTex.reserve(uniqueTexIndices.size());
        for (size_t ti : uniqueTexIndices) {
            const auto& ta  = scene.textures[ti];
            const auto& png = prep.getPngBytes(scene, ti);
            const int bvIdx  = pushRawBytes(png.data(), png.size(), 0);
            const int imgIdx = int(images.size());
            images.push_back({{"name", ta.name}, {"mimeType", "image/png"}, {"bufferView", bvIdx}});
            const int texIdx = int(textures.size());
            textures.push_back({{"sampler", 0}, {"source", imgIdx}});
            texNameToIdx[ta.name] = texIdx;
            canonToEmittedTex[ti] = texIdx;
        }
        for (const auto& al : aliasedTex) {
            texNameToIdx[scene.textures[al.first].name] = canonToEmittedTex[al.second];
        }
    }

    auto findTex = [&](const string& name) -> int {
        if (name.empty()) return -1;
        auto it = texNameToIdx.find(name);
        return (it != texNameToIdx.end()) ? it->second : -1;
    };

    // 2. Materials (Dual PBR + VRMC_materials_mtoon 1.0 + KHR_materials_emissive_strength for HDR emissive)
    std::unordered_map<string, int> matNameToIdx;
    matNameToIdx.reserve(matList.size());
    bool hasAnyMtoon = false;
    bool usedEmissiveStrength = false;
    for (const auto& ms : matList) {
        const int bcIdx  = findTex(ms.baseColorTex);
        const int ormIdx = findTex(ms.ormTex);
        json pbr = {
            {"baseColorFactor", ms.baseColorFactor},
            {"metallicFactor",  ormIdx < 0 ? ms.metallicFactor  : 1.0},
            {"roughnessFactor", ormIdx < 0 ? ms.roughnessFactor : 1.0}
        };
        if (bcIdx >= 0)  pbr["baseColorTexture"]         = {{"index", bcIdx}};
        if (ormIdx >= 0) pbr["metallicRoughnessTexture"] = {{"index", ormIdx}};

        const double maxEm = (std::max)({ms.emissiveFactor[0], ms.emissiveFactor[1], ms.emissiveFactor[2]});
        std::array<double, 3> emittedEmissive = ms.emissiveFactor;
        const bool useEmStrength = (maxEm > 1.0);
        if (useEmStrength) {
            for (size_t c = 0; c < 3; ++c) {
                emittedEmissive[c] = std::clamp(ms.emissiveFactor[c] / maxEm, 0.0, 1.0);
                if (emittedEmissive[c] == 0.0) emittedEmissive[c] = 0.0;
            }
            usedEmissiveStrength = true;
        }

        json mj = {
            {"name", ms.name},
            {"alphaMode", ms.alphaMode},
            {"doubleSided", ms.doubleSided},
            {"pbrMetallicRoughness", std::move(pbr)},
            {"emissiveFactor", emittedEmissive}
        };
        if (ms.alphaMode == "MASK") mj["alphaCutoff"] = ms.alphaCutoff;
        const int nrmIdx = findTex(ms.normalTex);
        if (nrmIdx >= 0) mj["normalTexture"]    = {{"index", nrmIdx}, {"scale", ms.normalScale}};
        if (ormIdx >= 0) mj["occlusionTexture"] = {{"index", ormIdx}, {"strength", ms.occlusionStrength}};
        const int emIdx = findTex(ms.emissiveTex);
        if (emIdx >= 0)  mj["emissiveTexture"]  = {{"index", emIdx}};

        json matExts = json::object();
        if (useEmStrength) {
            matExts["KHR_materials_emissive_strength"] = {{"emissiveStrength", maxEm}};
        }
        if (isVrm) {
            hasAnyMtoon = true;
            json mtoon = {
                {"specVersion", "1.0"},
                {"transparentWithZWrite", ms.transparentWithZWrite},
                {"renderQueueOffsetNumber", ms.renderQueueOffsetNumber},
                {"shadeColorFactor", ms.shadeColorFactor},
                {"shadingShiftFactor", ms.shadingShiftFactor},
                {"shadingToonyFactor", ms.shadingToonyFactor},
                {"giEqualizationFactor", ms.giEqualizationFactor},
                {"matcapFactor", ms.matcapFactor},
                {"parametricRimColorFactor", ms.parametricRimColorFactor},
                {"parametricRimFresnelPowerFactor", ms.parametricRimFresnelPowerFactor},
                {"parametricRimLiftFactor", ms.parametricRimLiftFactor},
                {"rimLightingMixFactor", ms.rimLightingMixFactor},
                {"outlineWidthMode", ms.outlineWidthMode},
                {"outlineColorFactor", ms.outlineColorFactor},
                {"outlineLightingMixFactor", ms.outlineLightingMixFactor}
            };
            // P3-2: Omit outlineWidthFactor when outlineWidthMode == "none".
            if (ms.outlineWidthMode != "none") {
                mtoon["outlineWidthFactor"] = ms.outlineWidthFactor;
            }
            const int shIdx = findTex(ms.shadeTex);
            if (shIdx >= 0) mtoon["shadeMultiplyTexture"] = {{"index", shIdx}};
            const int mcIdx = findTex(ms.matcapTex);
            if (mcIdx >= 0) mtoon["matcapTexture"] = {{"index", mcIdx}};
            const int omIdx = findTex(ms.outlineMaskTex);
            if (omIdx >= 0 && ms.outlineWidthMode != "none") {
                mtoon["outlineWidthMultiplyTexture"] = {{"index", omIdx}};
            }
            matExts["VRMC_materials_mtoon"] = std::move(mtoon);
        }
        if (!matExts.empty()) {
            mj["extensions"] = std::move(matExts);
        }

        const int matIdx = int(materials.size());
        materials.push_back(std::move(mj));
        matNameToIdx[ms.name] = matIdx;
    }

    // 3. Node Hierarchy: Node 0 = Root (identity TRS; omit "children" until at least one child is pushed)
    nodes.push_back({
        {"name", scene.meta.name.empty() ? "AvatarRoot" : scene.meta.name},
        {"translation", {0.0, 0.0, 0.0}},
        {"rotation",    {0.0, 0.0, 0.0, 1.0}},
        {"scale",       {1.0, 1.0, 1.0}}
    });

    auto pushNodeChild = [&](int parentNode, int childNode) {
        if (!nodes[size_t(parentNode)].contains("children")) {
            nodes[size_t(parentNode)]["children"] = json::array();
        }
        nodes[size_t(parentNode)]["children"].push_back(childNode);
    };

    // Joint nodes (1 .. nJoints)
    vector<int> jointToNode;
    bool hasEyeBones = false;
    if (hasRig) {
        const int nJ = int(scene.skeleton.joints.size());

        // Defense-in-depth BEFORE validateVrm1Invariants: validate joint parent bounds,
        // finite positions, and acyclicity so invalid parentIndex can never OOB-read.
        for (int i = 0; i < nJ; ++i) {
            const auto& j = scene.skeleton.joints[size_t(i)];
            if (j.parentIndex < -1 || j.parentIndex >= nJ || j.parentIndex == i) {
                throw std::runtime_error("export_vrm: joint '" + j.name + "' has invalid parentIndex " +
                                         std::to_string(j.parentIndex));
            }
            requireFiniteVec3(j.worldPosMm, "joint '" + j.name + "'.worldPosMm");
        }
        vector<uint8_t> visitState(size_t(nJ), 0u);
        for (int i = 0; i < nJ; ++i) {
            if (visitState[size_t(i)] == 2u) continue;
            int cur = i;
            while (cur >= 0 && visitState[size_t(cur)] == 0u) {
                visitState[size_t(cur)] = 1u;
                cur = scene.skeleton.joints[size_t(cur)].parentIndex;
            }
            if (cur >= 0 && visitState[size_t(cur)] == 1u) {
                throw std::runtime_error("export_vrm: cyclic joint hierarchy at joint '" +
                                         scene.skeleton.joints[size_t(cur)].name + "'");
            }
            cur = i;
            while (cur >= 0 && visitState[size_t(cur)] == 1u) {
                visitState[size_t(cur)] = 2u;
                cur = scene.skeleton.joints[size_t(cur)].parentIndex;
            }
        }

        // Determine eye-bone presence cleanly from humanoidToJoint; allow eyeless rig ONLY when
        // scene.exportExpressions supplies all 4 lookUp/lookDown/lookLeft/lookRight preset expressions (P2-1).
        const auto lEyeIt = scene.skeleton.humanoidToJoint.find("leftEye");
        const auto rEyeIt = scene.skeleton.humanoidToJoint.find("rightEye");
        hasEyeBones =
            lEyeIt != scene.skeleton.humanoidToJoint.end() && lEyeIt->second >= 0 && lEyeIt->second < nJ &&
            rEyeIt != scene.skeleton.humanoidToJoint.end() && rEyeIt->second >= 0 && rEyeIt->second < nJ;

        bool hasLookUp = false, hasLookDown = false, hasLookLeft = false, hasLookRight = false;
        if (!hasEyeBones && scene.exportExpressions) {
            for (const auto& ex : scene.expressions.expressions) {
                if (!ex.isPreset) continue;
                if (ex.name == "lookUp")         hasLookUp    = true;
                else if (ex.name == "lookDown")  hasLookDown  = true;
                else if (ex.name == "lookLeft")  hasLookLeft  = true;
                else if (ex.name == "lookRight") hasLookRight = true;
            }
        }
        const bool requireEyeBones = hasEyeBones || !(hasLookUp && hasLookDown && hasLookLeft && hasLookRight);
        callValidateVrm1Invariants(scene.skeleton, requireEyeBones);

        jointToNode.resize(size_t(nJ), -1);
        for (int i = 0; i < nJ; ++i) {
            const auto& j = scene.skeleton.joints[size_t(i)];
            V localMm = j.worldPosMm;
            if (j.parentIndex >= 0) {
                localMm = j.worldPosMm - scene.skeleton.joints[size_t(j.parentIndex)].worldPosMm;
            }
            requireFiniteVec3(localMm, "joint '" + j.name + "' local offset mm");
            const V localM = localMm / 1000.0;
            requireFiniteVec3(localM, "joint '" + j.name + "' local translation");
            // P3-3: Verify float32 finiteness on joint local translation.
            if (!std::isfinite(float(localM.x)) || !std::isfinite(float(localM.y)) || !std::isfinite(float(localM.z))) {
                throw std::runtime_error("export_vrm: joint '" + j.name + "' local translation overflows float32");
            }
            const int nodeIdx = int(nodes.size());
            jointToNode[size_t(i)] = nodeIdx;
            nodes.push_back({
                {"name", j.name},
                {"translation", {localM.x, localM.y, localM.z}},
                {"rotation",    {0.0, 0.0, 0.0, 1.0}},
                {"scale",       {1.0, 1.0, 1.0}}
            });
        }
        // Wire joint parent->children
        for (int i = 0; i < nJ; ++i) {
            const int pIdx  = scene.skeleton.joints[size_t(i)].parentIndex;
            const int pNode = (pIdx >= 0) ? jointToNode[size_t(pIdx)] : 0;
            pushNodeChild(pNode, jointToNode[size_t(i)]);
        }

        // Skin 0 with inverseBindMatrices (column-major MAT4)
        vector<float> ibm(size_t(nJ) * 16, 0.0f);
        for (int i = 0; i < nJ; ++i) {
            const V w = scene.skeleton.joints[size_t(i)].worldPosMm / 1000.0;
            const float tx = float(-w.x);
            const float ty = float(-w.y);
            const float tz = float(-w.z);
            if (!std::isfinite(tx) || !std::isfinite(ty) || !std::isfinite(tz)) {
                throw std::runtime_error("export_vrm: joint '" + scene.skeleton.joints[size_t(i)].name +
                                         "' inverseBindMatrix overflows float32");
            }
            float* mat = &ibm[size_t(i) * 16];
            mat[0] = 1.0f; mat[5] = 1.0f; mat[10] = 1.0f; mat[15] = 1.0f;
            mat[12] = tx;
            mat[13] = ty;
            mat[14] = tz;
        }
        const int ibmAcc = pushAccessor(ibm.data(), ibm.size() * sizeof(float), nJ, 5126, "MAT4", 0);
        const int hipsJ = scene.skeleton.findJoint("hips");
        bool hipsIsSoleRoot = (hipsJ >= 0 && hipsJ < nJ &&
                               scene.skeleton.joints[size_t(hipsJ)].parentIndex == -1);
        if (hipsIsSoleRoot) {
            for (int i = 0; i < nJ; ++i) {
                if (i != hipsJ && scene.skeleton.joints[size_t(i)].parentIndex == -1) {
                    hipsIsSoleRoot = false;
                    break;
                }
            }
        }
        json sk = {
            {"name", "AvatarSkin"},
            {"inverseBindMatrices", ibmAcc},
            {"joints", jointToNode},
            {"skeleton", hipsIsSoleRoot ? jointToNode[size_t(hipsJ)] : 0}
        };
        skins.push_back(std::move(sk));
    }

    // 4. Meshes & Mesh Nodes (OPT-1 sparse/zero-only morphs, OPT-2 pre-packed buffers, P1-14 non-zero delta tracking)
    struct MorphNodeTargetRef {
        int  nodeIdx         = -1;
        int  targetIdx       = -1;
        bool hasNonZeroDelta = false;
    };
    std::unordered_map<string, vector<MorphNodeTargetRef>> morphNameToNodeTargets;
    morphNameToNodeTargets.reserve(totalMorphCount);

    for (const auto& pp : prep.parts) {
        const int outNv = pp.outNv;

        int matIdx = 0;
        if (!pp.materialName.empty()) {
            auto mIt = matNameToIdx.find(pp.materialName);
            if (mIt == matNameToIdx.end()) {
                throw std::runtime_error("export_vrm: mesh part '" + pp.name +
                                         "' references unknown material '" + pp.materialName + "'");
            }
            matIdx = mIt->second;
        }

        const json mnJ = {pp.mn[0], pp.mn[1], pp.mn[2]};
        const json mxJ = {pp.mx[0], pp.mx[1], pp.mx[2]};
        const int posAcc = pushAccessor(pp.pos.data(), pp.pos.size() * sizeof(float), outNv, 5126, "VEC3", 34962, &mnJ, &mxJ);
        const int nrmAcc = pushAccessor(pp.nrm.data(), pp.nrm.size() * sizeof(float), outNv, 5126, "VEC3", 34962);
        const int uvAcc  = pushAccessor(pp.uv.data(),  pp.uv.size()  * sizeof(float), outNv, 5126, "VEC2", 34962);

        int tangAcc = -1;
        if (!pp.tang.empty()) {
            tangAcc = pushAccessor(pp.tang.data(), pp.tang.size() * sizeof(float), outNv, 5126, "VEC4", 34962);
        }

        const int idxAcc = pp.useU32Idx
            ? pushAccessor(pp.idx32.data(), pp.idx32.size() * sizeof(uint32_t), int(pp.idx32.size()), 5125, "SCALAR", 34963)
            : pushAccessor(pp.idx16.data(), pp.idx16.size() * sizeof(uint16_t), int(pp.idx16.size()), 5123, "SCALAR", 34963);

        json attrs = {
            {"POSITION",   posAcc},
            {"NORMAL",     nrmAcc},
            {"TEXCOORD_0", uvAcc}
        };
        if (tangAcc >= 0) attrs["TANGENT"] = tangAcc;

        bool isSkinnedPart = false;
        if (hasRig) {
            attrs["JOINTS_0"]  = pushAccessor(pp.jBuf.data(), pp.jBuf.size() * sizeof(uint16_t), outNv, 5123, "VEC4", 34962);
            attrs["WEIGHTS_0"] = pushAccessor(pp.wBuf.data(), pp.wBuf.size() * sizeof(float),    outNv, 5126, "VEC4", 34962);
            isSkinnedPart = true;
        }

        json prim = {{"attributes", std::move(attrs)}, {"indices", idxAcc}, {"material", matIdx}};
        json meshJson = {{"name", pp.name}, {"primitives", json::array()}};

        const int nodeIdx = int(nodes.size());

        // Morph targets (POSITION deltas only; stylized rest normals remain flicker-free).
        // OPT-1: Emit bufferView-less zero-initialized, glTF 2.0 sparse, or dense accessors.
        if (!pp.morphs.empty()) {
            json targetsArr  = json::array();
            json targetNames = json::array();
            json weightsArr  = json::array();
            targetsArr.get_ref<json::array_t&>().reserve(pp.morphs.size());
            targetNames.get_ref<json::array_t&>().reserve(pp.morphs.size());
            weightsArr.get_ref<json::array_t&>().reserve(pp.morphs.size());
            for (size_t ti = 0; ti < pp.morphs.size(); ++ti) {
                const auto& pmt = pp.morphs[ti];
                int dpAcc = -1;
                if (pmt.storage == MorphStorage::ZeroOnly) {
                    // Case 1 (nnz == 0): glTF 2.0 sec 3.6.2.1 zero-initialized accessor (no bufferView, 0 BIN bytes).
                    json acc = {
                        {"componentType", 5126},
                        {"count", outNv},
                        {"type", "VEC3"},
                        {"min", {0.0, 0.0, 0.0}},
                        {"max", {0.0, 0.0, 0.0}}
                    };
                    dpAcc = int(accessors.size());
                    accessors.push_back(std::move(acc));
                } else if (pmt.storage == MorphStorage::Sparse) {
                    // Case 2 (Sparse wins): sparse indices/values bufferViews MUST omit "target" (glTF 2.0 sec 5.11).
                    const int idxBv = pmt.sparseUseU32
                        ? pushRawBytes(pmt.sparseIdx32.data(), pmt.sparseIdx32.size() * sizeof(uint32_t), 0)
                        : pushRawBytes(pmt.sparseIdx16.data(), pmt.sparseIdx16.size() * sizeof(uint16_t), 0);
                    const int valBv = pushRawBytes(pmt.sparseVal.data(), pmt.sparseVal.size() * sizeof(float), 0);
                    json acc = {
                        {"componentType", 5126},
                        {"count", outNv},
                        {"type", "VEC3"},
                        {"min", {pmt.dmn[0], pmt.dmn[1], pmt.dmn[2]}},
                        {"max", {pmt.dmx[0], pmt.dmx[1], pmt.dmx[2]}},
                        {"sparse", {
                            {"count", pmt.nnz},
                            {"indices", {
                                {"bufferView", idxBv},
                                {"byteOffset", 0},
                                {"componentType", pmt.sparseUseU32 ? 5125 : 5123}
                            }},
                            {"values", {
                                {"bufferView", valBv},
                                {"byteOffset", 0}
                            }}
                        }}
                    };
                    dpAcc = int(accessors.size());
                    accessors.push_back(std::move(acc));
                } else {
                    // Case 3 (Dense): standard dense VEC3 accessor.
                    const json dmnJ = {pmt.dmn[0], pmt.dmn[1], pmt.dmn[2]};
                    const json dmxJ = {pmt.dmx[0], pmt.dmx[1], pmt.dmx[2]};
                    dpAcc = pushAccessor(pmt.densePos.data(), pmt.densePos.size() * sizeof(float),
                                         outNv, 5126, "VEC3", 34962, &dmnJ, &dmxJ);
                }
                targetsArr.push_back({{"POSITION", dpAcc}});
                targetNames.push_back(pmt.name);
                weightsArr.push_back(0.0);
                morphNameToNodeTargets[pmt.name].push_back({nodeIdx, int(ti), pmt.hasNonZeroDelta});
            }
            prim["targets"]     = std::move(targetsArr);
            meshJson["weights"] = std::move(weightsArr);
            meshJson["extras"]  = {{"targetNames", std::move(targetNames)}};
        }

        meshJson["primitives"].push_back(std::move(prim));
        const int meshIdx = int(meshes.size());
        meshes.push_back(std::move(meshJson));

        json meshNode = {{"name", pp.name}, {"mesh", meshIdx}};
        if (isSkinnedPart) meshNode["skin"] = 0;
        nodes.push_back(std::move(meshNode));
        pushNodeChild(0, nodeIdx);
    }

    // OPT-7: Compute JSON output capacity estimate BEFORE moving arrays into root.
    const size_t estJson =
        4096u +
        bufferViews.size() * 72u +
        accessors.size() * 144u +
        materials.size() * 640u +
        nodes.size() * 140u +
        meshes.size() * 256u +
        (isVrm ? (16384u + scene.expressions.expressions.size() * 256u) : 0u);

    // 5. Assemble Top-Level glTF 2.0 (+ VRM 1.0 Extensions)
    json root = {
        {"asset", {
            {"version", "2.0"},
            {"generator", string("qinglong-cpp3dmodeling-skills ") + avatar::engineVersionString()}
        }},
        {"scene", 0},
        {"scenes", json::array({{{"nodes", json::array({0})}}})},
        {"nodes", std::move(nodes)}
    };
    if (!meshes.empty())      root["meshes"]      = std::move(meshes);
    if (!materials.empty())   root["materials"]   = std::move(materials);
    if (!accessors.empty())   root["accessors"]   = std::move(accessors);
    if (!bufferViews.empty()) root["bufferViews"] = std::move(bufferViews);
    if (!bin.empty())         root["buffers"]     = json::array({{{"byteLength", bin.size()}}});
    if (!skins.empty())       root["skins"]       = std::move(skins);
    if (!images.empty()) {
        root["samplers"] = std::move(samplers);
        root["images"]   = std::move(images);
        root["textures"] = std::move(textures);
    }

    json extsUsed = json::array();
    if (usedEmissiveStrength) extsUsed.push_back("KHR_materials_emissive_strength");

    if (isVrm) {
        json rootExts = json::object();
        if (hasAnyMtoon) extsUsed.push_back("VRMC_materials_mtoon");

        if (hasRig) {
            const int nJ = int(scene.skeleton.joints.size());
            extsUsed.push_back("VRMC_vrm");

            // Validate required VRMC_vrm.meta fields & schema enums (P1-5)
            if (trimAsciiWs(scene.meta.name).empty()) {
                throw std::runtime_error("export_vrm: VRMC_vrm.meta.name must be non-empty");
            }
            if (trimAsciiWs(scene.meta.licenseUrl).empty()) {
                throw std::runtime_error("export_vrm: VRMC_vrm.meta.licenseUrl must be non-empty");
            }
            vector<string> validAuthors;
            validAuthors.reserve(scene.meta.authors.size());
            for (const auto& a : scene.meta.authors) {
                string trimmed = trimAsciiWs(a);
                if (!trimmed.empty()) validAuthors.push_back(std::move(trimmed));
            }
            if (validAuthors.empty()) {
                throw std::runtime_error("export_vrm: VRMC_vrm.meta.authors must contain at least one non-empty author");
            }
            requireEnum(scene.meta.avatarPermission,
                        {"onlyAuthor", "onlySeparatelyLicensedPerson", "everyone"},
                        "VRMC_vrm.meta.avatarPermission");
            requireEnum(scene.meta.commercialUsage,
                        {"personalNonProfit", "personalProfit", "corporation"},
                        "VRMC_vrm.meta.commercialUsage");
            requireEnum(scene.meta.creditNotation,
                        {"required", "unnecessary"},
                        "VRMC_vrm.meta.creditNotation");
            requireEnum(scene.meta.modification,
                        {"prohibited", "allowModification", "allowModificationRedistribution"},
                        "VRMC_vrm.meta.modification");

            json humanBones = json::object();
            for (const auto& kv : scene.skeleton.humanoidToJoint) {
                if (kv.second < 0 || kv.second >= nJ) {
                    throw std::runtime_error("export_vrm: humanoid bone '" + kv.first +
                                             "' joint index out of range (" + std::to_string(kv.second) + ")");
                }
                humanBones[kv.first] = {{"node", jointToNode[size_t(kv.second)]}};
            }

            json vrmMeta = {
                {"name", scene.meta.name},
                {"version", scene.meta.version},
                {"authors", std::move(validAuthors)},
                {"licenseUrl", scene.meta.licenseUrl},
                {"avatarPermission", scene.meta.avatarPermission},
                {"allowExcessivelyViolentUsage", scene.meta.allowExcessivelyViolentUsage},
                {"allowExcessivelySexualUsage", scene.meta.allowExcessivelySexualUsage},
                {"commercialUsage", scene.meta.commercialUsage},
                {"allowPoliticalOrReligiousUsage", scene.meta.allowPoliticalOrReligiousUsage},
                {"allowAntisocialOrHateUsage", scene.meta.allowAntisocialOrHateUsage},
                {"creditNotation", scene.meta.creditNotation},
                {"allowRedistribution", scene.meta.allowRedistribution},
                {"modification", scene.meta.modification}
            };

            requireFiniteVec3(scene.expressions.lookAtOffsetFromHeadM, "expressions.lookAtOffsetFromHeadM");
            const double outScale = scene.expressions.lookAtOutputScaleDeg;
            requireFinite(outScale, "expressions.lookAtOutputScaleDeg");
            if (outScale < 0.0) {
                throw std::runtime_error("export_vrm: expressions.lookAtOutputScaleDeg must be >= 0");
            }

            // P1-3 / P2-1: Emit lookAt.type="bone" iff both leftEye and rightEye humanoid bones exist; else "expression".
            // Per VRM 1.0 spec, outputScale is in degrees for type="bone" and a normalized weight multiplier (1.0) for type="expression".
            const double effectiveOutScale = hasEyeBones ? outScale : 1.0;
            json lookAt = {
                {"offsetFromHeadBone", {
                    scene.expressions.lookAtOffsetFromHeadM.x,
                    scene.expressions.lookAtOffsetFromHeadM.y,
                    scene.expressions.lookAtOffsetFromHeadM.z
                }},
                {"type", hasEyeBones ? "bone" : "expression"},
                {"rangeMapHorizontalInner", {{"inputMaxValue", 90.0}, {"outputScale", effectiveOutScale}}},
                {"rangeMapHorizontalOuter", {{"inputMaxValue", 90.0}, {"outputScale", effectiveOutScale}}},
                {"rangeMapVerticalDown",    {{"inputMaxValue", 90.0}, {"outputScale", effectiveOutScale}}},
                {"rangeMapVerticalUp",      {{"inputMaxValue", 90.0}, {"outputScale", effectiveOutScale}}}
            };

            json vrmcVrm = {
                {"specVersion", "1.0"},
                {"meta", std::move(vrmMeta)},
                {"humanoid", {{"humanBones", std::move(humanBones)}}},
                {"firstPerson", {{"meshAnnotations", json::array()}}},
                {"lookAt", std::move(lookAt)}
            };

            if (scene.exportExpressions && !scene.expressions.expressions.empty()) {
                json preset = json::object();
                json custom = json::object();
                std::unordered_set<string> seenPresetExprs;
                std::unordered_set<string> seenCustomExprs;
                seenPresetExprs.reserve(scene.expressions.expressions.size());
                seenCustomExprs.reserve(scene.expressions.expressions.size());

                for (const auto& ex : scene.expressions.expressions) {
                    // P2-6 / P2-2: Reject empty, unknown preset, or duplicate (isPreset, name) expressions.
                    if (trimAsciiWs(ex.name).empty()) {
                        throw std::runtime_error("export_vrm: expression name must be non-empty");
                    }
                    if (ex.isPreset) {
                        requireEnum(ex.name,
                                    {"happy", "angry", "sad", "relaxed", "surprised",
                                     "aa", "ih", "ou", "ee", "oh",
                                     "blink", "blinkLeft", "blinkRight",
                                     "lookUp", "lookDown", "lookLeft", "lookRight",
                                     "neutral"},
                                    "VRMC_vrm.expressions.preset key");
                    }
                    auto& seenSet = ex.isPreset ? seenPresetExprs : seenCustomExprs;
                    if (!seenSet.insert(ex.name).second) {
                        throw std::runtime_error(string("export_vrm: duplicate ") +
                                                 (ex.isPreset ? "preset" : "custom") +
                                                 " expression name '" + ex.name + "'");
                    }
                    // P1-5: Validate expression override enums.
                    requireEnum(ex.overrideBlink,  {"none", "block", "blend"}, "expression '" + ex.name + "'.overrideBlink");
                    requireEnum(ex.overrideLookAt, {"none", "block", "blend"}, "expression '" + ex.name + "'.overrideLookAt");
                    requireEnum(ex.overrideMouth,  {"none", "block", "blend"}, "expression '" + ex.name + "'.overrideMouth");

                    json binds = json::array();
                    std::unordered_set<uint64_t> seenBinds;
                    seenBinds.reserve(ex.morphWeights.size() * 2u);
                    for (const auto& mw : ex.morphWeights) {
                        // P1-1: Validate [0, 1 + 1e-6] and clamp emitted weight strictly into [0.0, 1.0].
                        if (!std::isfinite(mw.second) || mw.second < 0.0f || mw.second > 1.0f + 1e-6f) {
                            throw std::runtime_error("export_vrm: expression '" + ex.name +
                                                     "' has invalid morph weight for '" + mw.first + "'");
                        }
                        double clampedWeight = std::clamp(double(mw.second), 0.0, 1.0);
                        if (clampedWeight == 0.0) clampedWeight = 0.0;

                        auto it = morphNameToNodeTargets.find(mw.first);
                        if (it == morphNameToNodeTargets.end() || it->second.empty()) {
                            throw std::runtime_error("export_vrm: expression '" + ex.name +
                                                     "' references unmapped morph target '" + mw.first + "'");
                        }
                        // P1-14: Omit zero-delta mesh targets whenever at least one mesh has non-zero delta for this morph.
                        bool anyNonZero = false;
                        for (const auto& nt : it->second) {
                            if (nt.hasNonZeroDelta) {
                                anyNonZero = true;
                                break;
                            }
                        }
                        for (const auto& nt : it->second) {
                            if (anyNonZero && !nt.hasNonZeroDelta) continue;
                            const uint64_t bindKey =
                                (uint64_t(uint32_t(nt.nodeIdx)) << 32) | uint64_t(uint32_t(nt.targetIdx));
                            if (!seenBinds.insert(bindKey).second) {
                                throw std::runtime_error("export_vrm: expression '" + ex.name +
                                                         "' has duplicate morphTargetBind for (node=" +
                                                         std::to_string(nt.nodeIdx) + ", index=" +
                                                         std::to_string(nt.targetIdx) + ") via morph '" +
                                                         mw.first + "'");
                            }
                            binds.push_back({{"node", nt.nodeIdx}, {"index", nt.targetIdx}, {"weight", clampedWeight}});
                        }
                    }
                    json exObj = {
                        {"isBinary", false},
                        {"overrideBlink",  ex.overrideBlink},
                        {"overrideLookAt", ex.overrideLookAt},
                        {"overrideMouth",  ex.overrideMouth},
                        {"morphTargetBinds", std::move(binds)}
                    };
                    if (ex.isPreset) preset[ex.name] = std::move(exObj);
                    else custom[ex.name] = std::move(exObj);
                }
                vrmcVrm["expressions"] = {{"preset", std::move(preset)}, {"custom", std::move(custom)}};
            }
            rootExts["VRMC_vrm"] = std::move(vrmcVrm);

            // VRMC_springBone 1.0 (defense-in-depth validation, P2-4 normalization, P3-1 deduplication)
            if (!scene.skeleton.springs.empty() || !scene.skeleton.colliders.empty() || !scene.skeleton.colliderGroups.empty()) {
                auto isStrictJointAncestor = [&](int ancIdx, int descIdx) -> bool {
                    if (ancIdx < 0 || descIdx < 0 || ancIdx >= nJ || descIdx >= nJ || ancIdx == descIdx) return false;
                    int cur = scene.skeleton.joints[size_t(descIdx)].parentIndex;
                    int steps = 0;
                    while (cur >= 0 && steps++ < nJ) {
                        if (cur == ancIdx) return true;
                        cur = scene.skeleton.joints[size_t(cur)].parentIndex;
                    }
                    return false;
                };

                extsUsed.push_back("VRMC_springBone");
                bool usedExtPlane = false;
                const int nCols = int(scene.skeleton.colliders.size());
                json sbCols = json::array();
                sbCols.get_ref<json::array_t&>().reserve(size_t(nCols));
                for (int ci = 0; ci < nCols; ++ci) {
                    const auto& c = scene.skeleton.colliders[size_t(ci)];
                    const string cCtx = "SpringCollider[" + std::to_string(ci) + "] '" + c.name + "'";
                    if (c.jointIndex < 0 || c.jointIndex >= nJ) {
                        throw std::runtime_error("export_vrm: " + cCtx + " jointIndex out of range (" +
                                                 std::to_string(c.jointIndex) + ")");
                    }
                    requireFiniteVec3(c.offsetM, cCtx + ".offsetM");
                    json cj = {{"node", jointToNode[size_t(c.jointIndex)]}};
                    if (c.shape == skeleton_template::ColliderShape::Sphere) {
                        requireFinite(c.radiusM, cCtx + ".radiusM");
                        if (c.radiusM < 0.0) throw std::runtime_error("export_vrm: " + cCtx + " negative radiusM");
                        cj["shape"] = {{"sphere", {
                            {"offset", {c.offsetM.x, c.offsetM.y, c.offsetM.z}},
                            {"radius", c.radiusM}
                        }}};
                    } else if (c.shape == skeleton_template::ColliderShape::Capsule) {
                        requireFinite(c.radiusM, cCtx + ".radiusM");
                        if (c.radiusM < 0.0) throw std::runtime_error("export_vrm: " + cCtx + " negative radiusM");
                        requireFiniteVec3(c.tailM, cCtx + ".tailM");
                        cj["shape"] = {{"capsule", {
                            {"offset", {c.offsetM.x, c.offsetM.y, c.offsetM.z}},
                            {"radius", c.radiusM},
                            {"tail",   {c.tailM.x,   c.tailM.y,   c.tailM.z}}
                        }}};
                    } else if (c.shape == skeleton_template::ColliderShape::Plane) {
                        requireFiniteVec3(c.normal, cCtx + ".normal");
                        if (mag2(c.normal) < 1e-8) {
                            throw std::runtime_error("export_vrm: " + cCtx + " plane normal must be non-zero");
                        }
                        // P2-4: Normalize plane collider normal.
                        const V nUnit = unit(c.normal);
                        requireFiniteVec3(nUnit, cCtx + ".normal (unit)");
                        usedExtPlane = true;
                        cj["shape"] = {{"sphere", {
                            {"offset", {c.offsetM.x, c.offsetM.y, c.offsetM.z}},
                            {"radius", 0.001}
                        }}};
                        cj["extensions"] = {{"VRMC_springBone_extended_collider", {
                            {"specVersion", "1.0"},
                            {"shape", {{"plane", {
                                {"offset", {c.offsetM.x, c.offsetM.y, c.offsetM.z}},
                                {"normal", {nUnit.x,     nUnit.y,     nUnit.z}}
                            }}}}
                        }}};
                    } else {
                        throw std::runtime_error("export_vrm: " + cCtx + " unknown collider shape");
                    }
                    sbCols.push_back(std::move(cj));
                }
                if (usedExtPlane) extsUsed.push_back("VRMC_springBone_extended_collider");

                const int nGroups = int(scene.skeleton.colliderGroups.size());
                json sbGroups = json::array();
                sbGroups.get_ref<json::array_t&>().reserve(size_t(nGroups));
                for (int gi = 0; gi < nGroups; ++gi) {
                    const auto& g = scene.skeleton.colliderGroups[size_t(gi)];
                    // P3-1: Deduplicate colliderIndices within each colliderGroup preserving order.
                    vector<int> dedupCols;
                    dedupCols.reserve(g.colliderIndices.size());
                    std::unordered_set<int> seenCols;
                    for (int colIdx : g.colliderIndices) {
                        if (colIdx < 0 || colIdx >= nCols) {
                            throw std::runtime_error("export_vrm: colliderGroup '" + g.name +
                                                     "' references out-of-range collider index " + std::to_string(colIdx));
                        }
                        if (seenCols.insert(colIdx).second) {
                            dedupCols.push_back(colIdx);
                        }
                    }
                    sbGroups.push_back({{"name", g.name}, {"colliders", std::move(dedupCols)}});
                }

                // Validate all spring joints (uniqueness including tail dummy, strict ancestor chain, numeric guards).
                std::unordered_set<int> allSpringJoints;
                vector<std::tuple<size_t, size_t, int>> springJointEntries;
                for (size_t si = 0; si < scene.skeleton.springs.size(); ++si) {
                    const auto& sp = scene.skeleton.springs[si];
                    const string spCtx = "SpringChain[" + std::to_string(si) + "] '" + sp.name + "'";
                    if (sp.joints.size() < 2) {
                        throw std::runtime_error("export_vrm: " + spCtx + " requires >= 2 joints (incl. tail dummy)");
                    }
                    if (sp.centerJointIndex < -1 || sp.centerJointIndex >= nJ) {
                        throw std::runtime_error("export_vrm: " + spCtx + " centerJointIndex out of range (" +
                                                 std::to_string(sp.centerJointIndex) + ")");
                    }
                    for (int cgIdx : sp.colliderGroupIndices) {
                        if (cgIdx < 0 || cgIdx >= nGroups) {
                            throw std::runtime_error("export_vrm: " + spCtx + " colliderGroupIndex out of range (" +
                                                     std::to_string(cgIdx) + ")");
                        }
                    }
                    for (size_t ji = 0; ji < sp.joints.size(); ++ji) {
                        const auto& sj = sp.joints[ji];
                        const string sjCtx = spCtx + ".joints[" + std::to_string(ji) + "]";
                        if (sj.jointIndex < 0 || sj.jointIndex >= nJ) {
                            throw std::runtime_error("export_vrm: " + sjCtx + " jointIndex out of range (" +
                                                     std::to_string(sj.jointIndex) + ")");
                        }
                        if (!allSpringJoints.insert(sj.jointIndex).second) {
                            throw std::runtime_error("export_vrm: " + sjCtx +
                                                     " duplicate joint across or within spring chains (jointIndex=" +
                                                     std::to_string(sj.jointIndex) + ")");
                        }
                        if (ji > 0 && !isStrictJointAncestor(sp.joints[ji - 1].jointIndex, sj.jointIndex)) {
                            throw std::runtime_error("export_vrm: " + sjCtx + " violates strict ancestor chain");
                        }
                        requireFinite(sj.hitRadiusM, sjCtx + ".hitRadiusM");
                        requireFinite(sj.stiffness, sjCtx + ".stiffness");
                        requireFinite(sj.gravityPower, sjCtx + ".gravityPower");
                        requireFinite(sj.dragForce, sjCtx + ".dragForce");
                        requireFiniteVec3(sj.gravityDir, sjCtx + ".gravityDir");
                        if (sj.hitRadiusM < 0.0) throw std::runtime_error("export_vrm: " + sjCtx + " negative hitRadiusM");
                        if (sj.stiffness < 0.0)  throw std::runtime_error("export_vrm: " + sjCtx + " negative stiffness");
                        if (sj.gravityPower < 0.0) throw std::runtime_error("export_vrm: " + sjCtx + " negative gravityPower");
                        if (sj.dragForce < 0.0 || sj.dragForce > 1.0) {
                            throw std::runtime_error("export_vrm: " + sjCtx + " dragForce out of [0, 1]");
                        }
                        if (sj.gravityPower > 1e-6 && mag2(sj.gravityDir) < 1e-8) {
                            throw std::runtime_error("export_vrm: " + sjCtx + " gravityDir must be non-zero when gravityPower > 0");
                        }
                        springJointEntries.emplace_back(si, ji, sj.jointIndex);
                    }
                }

                // Validate spring.center across all chains (center must be own joints[0] or strict ancestor,
                // and must NOT be a joint of another chain, a non-root joint, or a descendant of any spring joint).
                for (size_t si = 0; si < scene.skeleton.springs.size(); ++si) {
                    const auto& sp = scene.skeleton.springs[si];
                    if (sp.centerJointIndex < 0) continue;
                    const int cJ = sp.centerJointIndex;
                    const int j0 = sp.joints[0].jointIndex;
                    if (cJ != j0 && !isStrictJointAncestor(cJ, j0)) {
                        throw std::runtime_error("export_vrm: SpringChain '" + sp.name +
                                                 "' center must be joints[0] or a strict ancestor of joints[0]");
                    }
                    for (const auto& entry : springJointEntries) {
                        const size_t osi = std::get<0>(entry);
                        const size_t oji = std::get<1>(entry);
                        const int    oj  = std::get<2>(entry);
                        if (osi == si && oji == 0 && oj == cJ) continue;
                        if (cJ == oj || isStrictJointAncestor(oj, cJ)) {
                            throw std::runtime_error("export_vrm: SpringChain '" + sp.name +
                                                     "' center cannot be a joint or descendant of any spring chain");
                        }
                    }
                }

                json sbSprings = json::array();
                sbSprings.get_ref<json::array_t&>().reserve(scene.skeleton.springs.size());
                for (const auto& sp : scene.skeleton.springs) {
                    json jArr = json::array();
                    jArr.get_ref<json::array_t&>().reserve(sp.joints.size());
                    for (const auto& sj : sp.joints) {
                        // P2-4: Normalize spring gravityDir (fallback to VRM default downward unit vector if zero when gravityPower==0).
                        const V gUnit = (mag2(sj.gravityDir) > 1e-12) ? unit(sj.gravityDir) : V{0.0, -1.0, 0.0};
                        jArr.push_back({
                            {"node", jointToNode[size_t(sj.jointIndex)]},
                            {"hitRadius", sj.hitRadiusM},
                            {"stiffness", sj.stiffness},
                            {"gravityPower", sj.gravityPower},
                            {"gravityDir", {gUnit.x, gUnit.y, gUnit.z}},
                            {"dragForce", sj.dragForce}
                        });
                    }
                    // P3-1: Deduplicate colliderGroupIndices within each spring preserving order.
                    vector<int> dedupCgs;
                    dedupCgs.reserve(sp.colliderGroupIndices.size());
                    std::unordered_set<int> seenCgs;
                    for (int cgIdx : sp.colliderGroupIndices) {
                        if (seenCgs.insert(cgIdx).second) {
                            dedupCgs.push_back(cgIdx);
                        }
                    }
                    json spj = {
                        {"name", sp.name},
                        {"joints", std::move(jArr)},
                        {"colliderGroups", std::move(dedupCgs)}
                    };
                    if (sp.centerJointIndex >= 0) spj["center"] = jointToNode[size_t(sp.centerJointIndex)];
                    sbSprings.push_back(std::move(spj));
                }
                rootExts["VRMC_springBone"] = {
                    {"specVersion", "1.0"},
                    {"colliders", std::move(sbCols)},
                    {"colliderGroups", std::move(sbGroups)},
                    {"springs", std::move(sbSprings)}
                };
            }
        }
        if (!rootExts.empty()) root["extensions"] = std::move(rootExts);
    }
    if (!extsUsed.empty()) root["extensionsUsed"] = std::move(extsUsed);

    // OPT-7: Pre-reserve JSON output string capacity to avoid reallocation churn.
    string jsonStr;
    jsonStr.reserve(estJson);
    nlohmann::detail::serializer<json> jsonSer(
        nlohmann::detail::output_adapter<char, string>(jsonStr), ' ', json::error_handler_t::strict);
    jsonSer.dump(root, false, false, 0);
    stageGlbFile(outPath, jsonStr, bin, staged);
}

} // namespace

void loadMaterialsJson(VrmScene& scene, const string& materialsJsonPath, const string& texturesDir) {
    const json j = parseJsonFile(materialsJsonPath, "export_vrm::loadMaterialsJson");
    if (!j.is_object()) {
        throw std::runtime_error("export_vrm::loadMaterialsJson: root JSON must be an object in " + materialsJsonPath);
    }

    // P2-3: Map exact t.name, stripped .png stem, and lowercase canonical stem -> exact pre-registered t.name.
    std::unordered_map<string, string> registeredTex;
    registeredTex.reserve(scene.textures.size() * 3u + 32u);
    for (const auto& t : scene.textures) {
        if (!t.name.empty()) registeredTex.try_emplace(t.name, t.name);
    }
    for (const auto& t : scene.textures) {
        const string stripped = stripPngSuffix(t.name);
        if (!stripped.empty()) registeredTex.try_emplace(stripped, t.name);
    }
    for (const auto& t : scene.textures) {
        const string stripped = stripPngSuffix(t.name);
        if (!stripped.empty()) registeredTex.try_emplace(toLowerAscii(stripped), t.name);
    }
    std::unordered_set<string> missingTex; // OPT-4: cache negative filesystem::exists() lookups

    auto joinTexFile = [&](const string& fileName) -> string {
        string joined = texturesDir;
        if (!joined.empty() && joined.back() != '/' && joined.back() != '\\') {
            joined.push_back('/');
        }
        joined += fileName;
        return joined;
    };

    // P1-4 / P2-3: Detect/strip trailing .png case-insensitively and resolve pre-registered textures before disk.
    auto maybeRegisterTex = [&](const string& rawName) -> string {
        if (rawName.empty()) return "";
        if (auto it = registeredTex.find(rawName); it != registeredTex.end()) return it->second;
        const string canonical = stripPngSuffix(rawName);
        if (canonical.empty()) return "";
        if (auto it = registeredTex.find(canonical); it != registeredTex.end()) return it->second;
        const string lowerCanon = toLowerAscii(canonical);
        if (auto it = registeredTex.find(lowerCanon); it != registeredTex.end()) return it->second;
        if (missingTex.count(rawName)) return "";

        const bool hadPngExt = (canonical.size() != rawName.size());
        string foundPath;
        std::error_code ec;
        if (hadPngExt) {
            const string exactPath = joinTexFile(rawName);
            if (std::filesystem::exists(toFsPath(exactPath), ec) && !ec) {
                foundPath = exactPath;
            }
        }
        if (foundPath.empty()) {
            const string canonPath = joinTexFile(canonical + ".png");
            ec.clear();
            if (std::filesystem::exists(toFsPath(canonPath), ec) && !ec) {
                foundPath = canonPath;
            }
        }
        if (!foundPath.empty()) {
            TextureAsset ta;
            ta.name    = canonical;
            ta.pngPath = foundPath;
            scene.textures.push_back(std::move(ta));
            registeredTex.try_emplace(canonical, canonical);
            registeredTex.try_emplace(lowerCanon, canonical);
            return canonical;
        }
        missingTex.insert(rawName);
        return "";
    };

    if (auto atlIt = j.find("atlases"); atlIt != j.end() && atlIt->is_array()) {
        for (const auto& a : *atlIt) {
            if (!a.is_object()) continue;
            const string aname = jsonStringOr(a, "name", "");
            if (aname.empty()) continue;
            for (const char* suf : {"BaseColor", "Shade", "Normal", "ORM", "OutlineMask", "Matcap", "Emissive"}) {
                maybeRegisterTex(aname + "_" + suf);
            }
        }
    }

    if (auto matIt = j.find("materials"); matIt != j.end() && matIt->is_array()) {
        for (const auto& mj : *matIt) {
            if (!mj.is_object()) continue;
            MaterialSpec ms;
            ms.name              = jsonStringOr(mj, "name",              ms.name);
            ms.alphaMode         = jsonStringOr(mj, "alphaMode",         ms.alphaMode);
            ms.alphaCutoff       = jsonDoubleOr(mj, "alphaCutoff",       ms.alphaCutoff);
            ms.doubleSided       = jsonBoolOr  (mj, "doubleSided",       ms.doubleSided);
            ms.roughnessFactor   = jsonDoubleOr(mj, "roughness",
                                                jsonDoubleOr(mj, "roughnessFactor", ms.roughnessFactor));
            ms.metallicFactor    = jsonDoubleOr(mj, "metallic",
                                                jsonDoubleOr(mj, "metallicFactor",  ms.metallicFactor));
            // Parse additional standard PBR material properties with safe JSON type guards
            jsonReadArrayOr<4>(mj, "baseColorFactor", ms.baseColorFactor);
            jsonReadArrayOr<3>(mj, "emissiveFactor",  ms.emissiveFactor);
            ms.occlusionStrength = jsonDoubleOr(mj, "occlusionStrength", ms.occlusionStrength);
            ms.normalScale       = jsonDoubleOr(mj, "normalScale",       ms.normalScale);

            const string atlas = jsonStringOr(mj, "atlas", "");
            if (!atlas.empty()) {
                ms.baseColorTex   = maybeRegisterTex(atlas + "_BaseColor");
                ms.shadeTex       = maybeRegisterTex(atlas + "_Shade");
                ms.normalTex      = maybeRegisterTex(atlas + "_Normal");
                ms.ormTex         = maybeRegisterTex(atlas + "_ORM");
                ms.outlineMaskTex = maybeRegisterTex(atlas + "_OutlineMask");
                ms.matcapTex      = maybeRegisterTex(atlas + "_Matcap");
                ms.emissiveTex    = maybeRegisterTex(atlas + "_Emissive");
            }

            // P1-4 / P3-1: null or "" unbinds an atlas-derived slot; explicit non-empty missing string or wrong JSON type throws.
            auto maybeOverrideTex = [&](const char* key, string& dst) {
                auto it = mj.find(key);
                if (it == mj.end()) return;
                if (it->is_null()) {
                    dst.clear();
                    return;
                }
                if (!it->is_string()) {
                    throw std::runtime_error(
                        "export_vrm::loadMaterialsJson: material '" + ms.name + "' override '" + key +
                        "' must be a string or null (got " + string(it->type_name()) + ")");
                }
                const string raw = it->get<string>();
                if (raw.empty()) {
                    dst.clear();
                    return;
                }
                const string resolved = maybeRegisterTex(raw);
                if (resolved.empty()) {
                    throw std::runtime_error(
                        "export_vrm::loadMaterialsJson: material '" + ms.name + "' override '" + key +
                        "'='" + raw + "' not found in scene.textures or texturesDir '" + texturesDir + "'");
                }
                dst = resolved;
            };
            maybeOverrideTex("baseColorTexture",   ms.baseColorTex);
            maybeOverrideTex("shadeTexture",       ms.shadeTex);
            maybeOverrideTex("normalTexture",      ms.normalTex);
            maybeOverrideTex("ormTexture",         ms.ormTex);
            maybeOverrideTex("outlineMaskTexture", ms.outlineMaskTex);
            maybeOverrideTex("matcapTexture",      ms.matcapTex);
            maybeOverrideTex("emissiveTexture",    ms.emissiveTex);

            if (auto mtIt = mj.find("mtoon"); mtIt != mj.end() && mtIt->is_object()) {
                const auto& mt = *mtIt;
                jsonReadArrayOr<3>(mt, "shadeColorFactor",         ms.shadeColorFactor);
                jsonReadArrayOr<3>(mt, "matcapFactor",             ms.matcapFactor);
                jsonReadArrayOr<3>(mt, "parametricRimColorFactor", ms.parametricRimColorFactor);
                jsonReadArrayOr<3>(mt, "outlineColorFactor",       ms.outlineColorFactor);
                ms.shadingShiftFactor              = jsonDoubleOr(mt, "shadingShiftFactor",              ms.shadingShiftFactor);
                ms.shadingToonyFactor              = jsonDoubleOr(mt, "shadingToonyFactor",              ms.shadingToonyFactor);
                ms.giEqualizationFactor            = jsonDoubleOr(mt, "giEqualizationFactor",            ms.giEqualizationFactor);
                ms.parametricRimFresnelPowerFactor = jsonDoubleOr(mt, "parametricRimFresnelPowerFactor", ms.parametricRimFresnelPowerFactor);
                ms.parametricRimLiftFactor         = jsonDoubleOr(mt, "parametricRimLiftFactor",         ms.parametricRimLiftFactor);
                ms.rimLightingMixFactor            = jsonDoubleOr(mt, "rimLightingMixFactor",            ms.rimLightingMixFactor);
                ms.outlineWidthMode                = jsonStringOr(mt, "outlineWidthMode",                ms.outlineWidthMode);
                ms.outlineWidthFactor              = jsonDoubleOr(mt, "outlineWidthFactor",              ms.outlineWidthFactor);
                ms.outlineLightingMixFactor        = jsonDoubleOr(mt, "outlineLightingMixFactor",        ms.outlineLightingMixFactor);
                ms.transparentWithZWrite           = jsonBoolOr  (mt, "transparentWithZWrite",           ms.transparentWithZWrite);
                ms.renderQueueOffsetNumber         = jsonIntOr   (mt, "renderQueueOffsetNumber",         ms.renderQueueOffsetNumber);
            }
            scene.materials.push_back(std::move(ms));
        }
    }
}

void loadVrmMetaJson(VrmScene& scene, const string& vrmMetaJsonPath) {
    const json j = parseJsonFile(vrmMetaJsonPath, "export_vrm::loadVrmMetaJson");
    if (!j.is_object()) {
        throw std::runtime_error("export_vrm::loadVrmMetaJson: root JSON must be an object in " + vrmMetaJsonPath);
    }
    scene.meta.name       = jsonStringOr(j, "name",       scene.meta.name);
    scene.meta.version    = jsonStringOr(j, "version",    scene.meta.version);
    scene.meta.licenseUrl = jsonStringOr(j, "licenseUrl", scene.meta.licenseUrl);
    // P2-6: When "authors" is present as an array, replace scene.meta.authors even if empty
    // so serializeContainer validation catches an explicitly emptied authors list.
    if (auto it = j.find("authors"); it != j.end() && it->is_array()) {
        vector<string> authorsTmp;
        authorsTmp.reserve(it->size());
        for (const auto& a : *it) {
            if (a.is_string()) {
                string trimmed = trimAsciiWs(a.get<string>());
                if (!trimmed.empty()) authorsTmp.push_back(std::move(trimmed));
            }
        }
        scene.meta.authors = std::move(authorsTmp);
    }
    scene.meta.avatarPermission               = jsonStringOr(j, "avatarPermission",               scene.meta.avatarPermission);
    scene.meta.allowExcessivelyViolentUsage   = jsonBoolOr  (j, "allowExcessivelyViolentUsage",   scene.meta.allowExcessivelyViolentUsage);
    scene.meta.allowExcessivelySexualUsage    = jsonBoolOr  (j, "allowExcessivelySexualUsage",    scene.meta.allowExcessivelySexualUsage);
    scene.meta.commercialUsage                = jsonStringOr(j, "commercialUsage",                scene.meta.commercialUsage);
    scene.meta.allowPoliticalOrReligiousUsage = jsonBoolOr  (j, "allowPoliticalOrReligiousUsage", scene.meta.allowPoliticalOrReligiousUsage);
    scene.meta.allowAntisocialOrHateUsage     = jsonBoolOr  (j, "allowAntisocialOrHateUsage",     scene.meta.allowAntisocialOrHateUsage);
    scene.meta.creditNotation                 = jsonStringOr(j, "creditNotation",                 scene.meta.creditNotation);
    scene.meta.allowRedistribution            = jsonBoolOr  (j, "allowRedistribution",            scene.meta.allowRedistribution);
    scene.meta.modification                   = jsonStringOr(j, "modification",                   scene.meta.modification);
}

void writeVRM(const string& vrmPath, const VrmScene& scene) {
    PreparedVrmExport prep = prepareVrmExport(scene);
    VrmTempGuard vrm;
    serializeContainer(vrmPath, scene, prep, true, vrm);
    publishGlbFile(vrm, vrmPath);
}

void writePbrGLB(const string& glbPath, const VrmScene& scene) {
    PreparedVrmExport prep = prepareVrmExport(scene);
    VrmTempGuard glb;
    serializeContainer(glbPath, scene, prep, false, glb);
    publishGlbFile(glb, glbPath);
}

void writeVrmAndGlb(const string& vrmPath, const string& glbPath, const VrmScene& scene) {
    namespace fs = std::filesystem;
    const auto dstVrm = toFsPath(vrmPath);
    const auto dstGlb = toFsPath(glbPath);
    auto normalized = [](const fs::path& path) {
        const auto full = fs::weakly_canonical(fs::absolute(path));
#ifdef _WIN32
        return foldWinInvariantLower(full.native());
#else
        return full.native();
#endif
    };
    if (normalized(dstVrm) == normalized(dstGlb) ||
        (fs::exists(dstVrm) && fs::exists(dstGlb) && fs::equivalent(dstVrm, dstGlb))) {
        throw std::invalid_argument("writeVrmAndGlb: VRM and GLB require distinct output paths");
    }

    PreparedVrmExport prep = prepareVrmExport(scene);
    VrmTempGuard vrm, glb;
    serializeContainer(vrmPath, scene, prep, true, vrm);
    serializeContainer(glbPath, scene, prep, false, glb);

    // Neither destination changes until both files are closed. Only the first
    // rename needs an undo copy: the second is the last fallible commit step.
    static std::mutex pairMutex;
    const std::lock_guard<std::mutex> lock(pairMutex);
    VrmTempGuard previous;
    const auto status = fs::symlink_status(dstVrm);
    if (fs::exists(status)) {
        if (!fs::is_regular_file(status)) {
            throw std::runtime_error("writeVrmAndGlb: expected regular VRM output: " + vrmPath);
        }
        previous.path = vrm.path;
        previous.path += ".bak";
        std::error_code ec;
        fs::create_hard_link(dstVrm, previous.path, ec);
        if (ec) fs::copy_file(dstVrm, previous.path);
        previous.active = true;
    }
    publishGlbFile(vrm, vrmPath);
    try {
        publishGlbFile(glb, glbPath);
    } catch (...) {
        if (previous.active) {
            previous.dismiss(); // Keep the backup if the filesystem also refuses rollback.
            try {
                publishGlbFile(previous, vrmPath);
            } catch (const std::exception& err) {
                throw std::runtime_error("writeVrmAndGlb: VRM rollback failed; backup retained at " +
                                         previous.path.u8string() + " (" + err.what() + ")");
            }
        } else {
            std::error_code ec;
            fs::remove(dstVrm, ec);
        }
        throw;
    }
}

} // namespace avatar::vrm_export
