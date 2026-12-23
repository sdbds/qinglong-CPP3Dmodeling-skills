// Read quad OBJ meshes written by build_normal_draft.py (or artist-refined quad OBJ).
#include "subdiv.hpp"
#include "third_party/json.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::filesystem::path fsPath(const std::string& path) {
#if defined(__cpp_lib_char8_t) && __cpp_lib_char8_t >= 201811L
    return std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(path.data()), path.size()));
#else
    return std::filesystem::u8path(path);
#endif
}

uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

std::string sha256File(const std::string& path) {
    static constexpr std::array<uint32_t, 64> K = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    std::ifstream file(fsPath(path), std::ios::binary);
    if (!file) throw std::runtime_error("Missing " + path);

    std::array<uint32_t, 8> h = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    auto processBlock = [&](const uint8_t* block) {
        std::array<uint32_t, 64> w{};
        for (size_t i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
                   (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
        }
        for (size_t i = 16; i < 64; ++i) {
            uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (size_t i = 0; i < 64; ++i) {
            uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = S0 + maj;
            hh = g; g = f; f = e; e = d + temp1;
            d = c; c = b; b = a; a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    std::array<uint8_t, 64> buf{};
    uint64_t totalBytes = 0;
    while (true) {
        file.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        const auto got = static_cast<size_t>(file.gcount());
        totalBytes += got;
        if (got == 64) {
            processBlock(buf.data());
        } else {
            if (!file.eof()) throw std::runtime_error("Error reading " + path);
            buf[got] = 0x80u;
            for (size_t i = got + 1; i < 64; ++i) buf[i] = 0;
            if (got >= 56) {
                processBlock(buf.data());
                buf.fill(0);
            }
            const uint64_t totalBits = totalBytes * 8u;
            for (size_t i = 0; i < 8; ++i) {
                buf[56 + i] = static_cast<uint8_t>((totalBits >> (56u - i * 8u)) & 0xffu);
            }
            processBlock(buf.data());
            break;
        }
    }
    std::ostringstream hex;
    hex << std::hex << std::setfill('0');
    for (uint32_t word : h) hex << std::setw(8) << word;
    return hex.str();
}

std::string joinPath(const std::string& dir, const std::string& leaf) {
    if (dir.empty()) return leaf;
    const char back = dir.back();
    if (back == '/' || back == '\\') return dir + leaf;
    return dir + "/" + leaf;
}

void verifyDraftReport(const std::string& draftDir, bool refined) {
    const std::string reportPath = joinPath(draftDir, "draft_report.json");
    std::ifstream file(fsPath(reportPath), std::ios::binary);
    if (!file) throw std::runtime_error("Missing " + reportPath);
    const auto report = nlohmann::json::parse(file);
    if (!report.is_object() || report.value("status", std::string{}) != "REVIEW") {
        throw std::runtime_error("Stale or unreviewed normal draft report");
    }
    if (!refined) {
        const auto& hashes = report.at("obj_sha256");
        if (!hashes.is_object() ||
            hashes.value("seed.obj", std::string{}) != sha256File(joinPath(draftDir, "seed.obj")) ||
            hashes.value("sculpt.obj", std::string{}) != sha256File(joinPath(draftDir, "sculpt.obj"))) {
            throw std::runtime_error("Normal draft OBJ checksum mismatch against draft_report.json");
        }
    }
}

int parseNonZeroInt(const std::string& s) {
    if (s.empty()) throw std::runtime_error("Invalid OBJ index");
    size_t pos = 0;
    int value = 0;
    try {
        value = std::stoi(s, &pos);
    } catch (const std::exception&) {
        throw std::runtime_error("Invalid OBJ index");
    }
    if (pos != s.size() || value == 0) throw std::runtime_error("Invalid OBJ index");
    return value;
}

void checkAuxIndex(const std::string& s, int total) {
    const int idx = parseNonZeroInt(s);
    if (idx < 0 && total + 1 + idx <= 0) throw std::runtime_error("Invalid OBJ index");
}

int parseCornerVertex(const std::string& corner, int base, int count, int totalVt, int totalVn) {
    size_t first = corner.find('/');
    const int rawV = parseNonZeroInt(corner.substr(0, first));
    const int totalV = base - 1 + count;
    const int vIdx = rawV > 0 ? rawV : (totalV + 1 + rawV);
    if (first != std::string::npos) {
        size_t second = corner.find('/', first + 1);
        if (second == std::string::npos) {
            const std::string vt = corner.substr(first + 1);
            if (!vt.empty()) checkAuxIndex(vt, totalVt);
        } else {
            if (corner.find('/', second + 1) != std::string::npos) {
                throw std::runtime_error("Invalid OBJ face token");
            }
            const std::string vt = corner.substr(first + 1, second - first - 1);
            const std::string vn = corner.substr(second + 1);
            if (!vt.empty()) checkAuxIndex(vt, totalVt);
            if (!vn.empty()) checkAuxIndex(vn, totalVn);
        }
    }
    if (vIdx < base || vIdx - base >= count) throw std::runtime_error("Invalid draft quad");
    return vIdx - base;
}

void exportDraft(const std::string& stem) {
    std::ifstream input(fsPath(stem + ".obj"), std::ios::binary);
    if (!input) throw std::runtime_error("Missing " + stem + ".obj");
    avatar::Parts parts;
    std::set<std::string> seen;
    int base = 1;
    int totalVt = 0;
    int totalVn = 0;
    bool implicitDraft = false;
    bool pendingObjectGroup = false;
    std::string line;
    while (std::getline(input, line)) {
        const auto comment = line.find('#');
        if (comment != std::string::npos) line.erase(comment);
        std::istringstream row(line);
        std::string token;
        if (!(row >> token)) continue;
        if (token == "mtllib" || token == "usemtl" || token == "s") {
            std::string arg;
            if (!(row >> arg)) throw std::runtime_error("Malformed OBJ directive: " + token);
        } else if (token == "vt") {
            double u = 0, v = 0, w = 0;
            std::string extra;
            if (!(row >> u >> v) || !std::isfinite(u) || !std::isfinite(v))
                throw std::runtime_error("Invalid OBJ texcoord");
            if ((row >> w) && (!std::isfinite(w) || (row >> extra)))
                throw std::runtime_error("Invalid OBJ texcoord");
            ++totalVt;
        } else if (token == "vn") {
            double nx = 0, ny = 0, nz = 0;
            std::string extra;
            if (!(row >> nx >> ny >> nz) || (row >> extra) ||
                !std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz))
                throw std::runtime_error("Invalid OBJ normal");
            ++totalVn;
        } else if (token == "o" || token == "g") {
            std::string name, extra;
            if (!(row >> name) || (row >> extra))
                throw std::runtime_error("Unexpected draft object");
            if (implicitDraft && !parts.empty() && parts.back().faces.empty()) {
                if (!seen.insert(name).second)
                    throw std::runtime_error("Duplicate draft mesh: " + name);
                parts.back().name = name;
                implicitDraft = false;
                pendingObjectGroup = (token == "o");
            } else if (token == "g" && pendingObjectGroup && !parts.empty() &&
                       parts.back().faces.empty() && parts.back().name == name) {
                pendingObjectGroup = false;
            } else {
                if (!parts.empty() && parts.back().faces.empty())
                    throw std::runtime_error("Unexpected draft object");
                if (!seen.insert(name).second)
                    throw std::runtime_error("Duplicate draft mesh: " + name);
                if (!parts.empty()) base += parts.back().num();
                parts.push_back(avatar::Mesh{name});
                pendingObjectGroup = (token == "o");
            }
        } else if (token == "v") {
            avatar::V p;
            std::string extra;
            if (!(row >> p.x >> p.y >> p.z) || (row >> extra) ||
                !std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
                throw std::runtime_error("Invalid draft vertex");
            if (parts.empty()) {
                parts.push_back(avatar::Mesh{"Draft"});
                implicitDraft = true;
            }
            parts.back().add(p * 1000.0);
        } else if (token == "f" && !parts.empty()) {
            if (implicitDraft) {
                if (!seen.insert("Draft").second)
                    throw std::runtime_error("Duplicate draft mesh: Draft");
                implicitDraft = false;
            }
            pendingObjectGroup = false;
            avatar::Quad q{};
            for (int& index : q) {
                std::string corner;
                if (!(row >> corner)) throw std::runtime_error("Invalid draft quad");
                index = parseCornerVertex(corner, base, parts.back().num(), totalVt, totalVn);
            }
            std::string extra;
            if (row >> extra) throw std::runtime_error("Expected quad faces only");
            parts.back().quad(q[0], q[1], q[2], q[3]);
        } else {
            throw std::runtime_error("Unexpected draft record");
        }
    }
    if (!input.eof()) throw std::runtime_error("Failed while reading " + stem + ".obj");
    if (parts.empty() || parts.back().faces.empty())
        throw std::runtime_error("Incomplete normal draft");
    avatar::writeGLB(stem + ".glb", parts);
}

} // namespace

int main(int argc, char** argv) {
    try {
        bool refined = false;
        std::string draftDir = "build/normal_draft";
        bool dirSet = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--refined" && !refined) {
                refined = true;
            } else if (arg == "--dir" && !dirSet && i + 1 < argc) {
                draftDir = argv[++i];
                if (draftDir.empty()) throw std::runtime_error("Empty --dir path");
                dirSet = true;
            } else if (arg.rfind("--dir=", 0) == 0 && !dirSet && arg.size() > 6) {
                draftDir = arg.substr(6);
                dirSet = true;
            } else {
                throw std::runtime_error("Usage: export_normal_draft [--dir <draft_dir>] [--refined]");
            }
        }
        verifyDraftReport(draftDir, refined);
        if (refined) {
            exportDraft(joinPath(draftDir, "refined"));
        } else {
            exportDraft(joinPath(draftDir, "seed"));
            exportDraft(joinPath(draftDir, "sculpt"));
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
