#pragma once
#ifndef AVATAR_REVIEW_SHEET_HPP
#define AVATAR_REVIEW_SHEET_HPP
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <winrt/Windows.Data.Json.h>
#include <winrt/Windows.Foundation.Collections.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cwchar>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <gdiplus.h>
#ifdef min
#  undef min
#endif
#ifdef max
#  undef max
#endif
#pragma comment(lib, "windowsapp.lib")
#pragma comment(lib, "gdiplus.lib")
#pragma comment(lib, "ole32.lib")

namespace avatar::review {

inline void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

namespace detail {

inline std::string formatHrHex(HRESULT hr) {
    char hex[16];
    std::snprintf(hex, sizeof(hex), "0x%08X", static_cast<unsigned int>(hr));
    return std::string(hex);
}

// Ensures a COM apartment exists for returned WinRT JsonObject without calling CoUninitialize()
// during CRT TLS / DLL teardown (avoids loader-lock deadlocks and dangling returned JsonObject).
// Callers requiring STA on the same thread should initialize STA before invoking readJson().
inline void ensureWinrtApartmentSafe() {
    thread_local bool ownsMta = false;
    if (ownsMta) return;
    HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (hr == S_OK) {
        // Process/thread-lifetime MTA initialized cleanly; intentionally kept alive for returned WinRT objects.
        ownsMta = true;
    } else if (hr == S_FALSE) {
        // Caller already owns an MTA apartment; release our extra refcount immediately without caching ownership.
        CoUninitialize();
    } else if (hr == RPC_E_CHANGED_MODE) {
        // Caller already owns an STA apartment; reuse without touching it or caching ownership.
    } else {
        throw std::runtime_error("CoInitializeEx failed: " + formatHrHex(hr));
    }
}

struct FileCloser {
    void operator()(FILE* fp) const noexcept {
        if (fp) std::fclose(fp);
    }
};

inline std::wstring normalizeWinPath(std::wstring w) {
    if (w.empty()) return w;
    for (wchar_t& ch : w) if (ch == L'/') ch = L'\\';
    if (w.compare(0, 4, L"\\\\?\\") != 0 && w.compare(0, 4, L"\\\\.\\") != 0) {
        DWORD needed = GetFullPathNameW(w.c_str(), 0, nullptr, nullptr);
        if (needed > 0) {
            std::wstring full(size_t(needed), L'\0');
            DWORD got = GetFullPathNameW(w.c_str(), needed, full.data(), nullptr);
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

struct ReviewTempFileGuard {
    std::wstring path;
    bool active = false;
    ~ReviewTempFileGuard() {
        if (active && !path.empty()) {
            DeleteFileW(path.c_str());
        }
    }
    void dismiss() noexcept { active = false; }
};

inline std::wstring makeTempPngPath(const wchar_t* dst) {
    static std::atomic<uint64_t> seq{0};
    return std::wstring(dst) + L".tmp." + std::to_wstring(GetCurrentProcessId()) + L"." +
           std::to_wstring(seq.fetch_add(1, std::memory_order_relaxed));
}

inline std::wstring toWideUtf8(const char* s) {
    check(s != nullptr && *s != '\0', "Invalid UTF-8 path");
    const size_t n = std::char_traits<char>::length(s);
    if (n > size_t((std::numeric_limits<int>::max)())) {
        throw std::runtime_error("Path too long for UTF-8 conversion");
    }
    int len = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, int(n), nullptr, 0);
    if (len <= 0) {
        throw std::runtime_error(std::string("Invalid UTF-8 path (Win32 error ") +
                                 std::to_string(GetLastError()) + "): " + s);
    }
    std::wstring w(size_t(len), L'\0');
    int written = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s, int(n), w.data(), len);
    if (written <= 0) {
        throw std::runtime_error(std::string("UTF-8 path conversion failed (Win32 error ") +
                                 std::to_string(GetLastError()) + "): " + s);
    }
    return normalizeWinPath(std::move(w));
}

inline std::string wideToUtf8Lossy(const wchar_t* ws) {
    if (!ws || !*ws) return {};
    const size_t n = std::wcslen(ws);
    if (n > size_t((std::numeric_limits<int>::max)())) return "<path too long>";
    int len = WideCharToMultiByte(CP_UTF8, 0, ws, int(n), nullptr, 0, nullptr, nullptr);
    if (len <= 0) return "<unconvertible path>";
    std::string out(size_t(len), '\0');
    int written = WideCharToMultiByte(CP_UTF8, 0, ws, int(n), out.data(), len, nullptr, nullptr);
    if (written <= 0) return "<unconvertible path>";
    return out;
}

inline CLSID getPngEncoderClsid() {
    UINT num = 0, size = 0;
    Gdiplus::Status st = Gdiplus::GetImageEncodersSize(&num, &size);
    if (st != Gdiplus::Ok || num == 0 || size == 0) {
        throw std::runtime_error("GDI+ GetImageEncodersSize failed (Gdiplus::Status=" + std::to_string(int(st)) + ")");
    }
    std::vector<BYTE> buf(size);
    auto* codecs = reinterpret_cast<Gdiplus::ImageCodecInfo*>(buf.data());
    st = Gdiplus::GetImageEncoders(num, size, codecs);
    if (st != Gdiplus::Ok) {
        throw std::runtime_error("GDI+ GetImageEncoders failed (Gdiplus::Status=" + std::to_string(int(st)) + ")");
    }
    for (UINT i = 0; i < num; ++i) {
        if (codecs[i].MimeType && std::wcscmp(codecs[i].MimeType, L"image/png") == 0) {
            return codecs[i].Clsid;
        }
    }
    throw std::runtime_error("GDI+ image/png encoder CLSID not found");
}

} // namespace detail

inline winrt::Windows::Data::Json::JsonObject readJson(const char* path) {
    check(path != nullptr && *path != '\0', "Invalid JSON file path");
    detail::ensureWinrtApartmentSafe();
    const std::wstring wpath = detail::toWideUtf8(path);

    FILE* rawFp = nullptr;
    if (_wfopen_s(&rawFp, wpath.c_str(), L"rb") != 0 || !rawFp) {
        throw std::runtime_error(std::string("Failed to open JSON file: ") + path);
    }
    std::unique_ptr<FILE, detail::FileCloser> fp(rawFp);

    std::string bytes;
    char chunk[16384];
    for (;;) {
        const size_t nread = std::fread(chunk, 1, sizeof(chunk), fp.get());
        if (nread > 0) bytes.append(chunk, nread);
        if (nread < sizeof(chunk)) {
            if (std::ferror(fp.get())) {
                throw std::runtime_error(std::string("Failed to read JSON file: ") + path);
            }
            break;
        }
    }
    fp.reset();

    // Strip leading UTF-8 BOM (EF BB BF) if present
    if (bytes.size() >= 3 &&
        static_cast<unsigned char>(bytes[0]) == 0xEF &&
        static_cast<unsigned char>(bytes[1]) == 0xBB &&
        static_cast<unsigned char>(bytes[2]) == 0xBF) {
        bytes.erase(0, 3);
    }
    if (bytes.find('\0') != std::string::npos) {
        throw std::runtime_error(std::string("JSON file contains embedded NUL byte: ") + path);
    }

    // Strict UTF-8 validation (prevent silent U+FFFD corruption from winrt::to_hstring)
    std::wstring wjson;
    if (!bytes.empty()) {
        if (bytes.size() > size_t((std::numeric_limits<int>::max)())) {
            throw std::runtime_error(std::string("JSON file exceeds 2 GiB UTF-8 conversion limit: ") + path);
        }
        int wlen = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, bytes.data(), int(bytes.size()), nullptr, 0);
        if (wlen <= 0) {
            throw std::runtime_error(std::string("Invalid UTF-8 content in JSON file: ") + path);
        }
        wjson.resize(size_t(wlen));
        int written = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, bytes.data(), int(bytes.size()), wjson.data(), wlen);
        if (written <= 0) {
            throw std::runtime_error(std::string("UTF-8 decode failed in JSON file: ") + path);
        }
    }

    try {
        return winrt::Windows::Data::Json::JsonObject::Parse(winrt::hstring(wjson));
    } catch (const winrt::hresult_error& e) {
        throw std::runtime_error(
            std::string("JSON parse error in ") + path + " (HRESULT " +
            detail::formatHrHex(e.code().value) + "): " + winrt::to_string(e.message()));
    }
}

inline std::wstring number(double n, int decimals = 0) {
    if (decimals < 0) decimals = 0;
    if (std::isfinite(n) && (n == 0.0 || std::abs(n) < 0.5 * std::pow(10.0, -decimals))) {
        n = 0.0;
    }
    std::wostringstream s;
    s.imbue(std::locale::classic());
    s << std::fixed << std::setprecision(decimals) << n;
    return s.str();
}

constexpr DWORD ink = 0x182836, grey = 0x506572, blue = 0x126D90, amber = 0xA5512B;
constexpr DWORD paper = 0xEFF4F7, hairline = 0xCAD7DE, white = 0xFFFFFF;

inline Gdiplus::Color color(DWORD rgbVal) { return Gdiplus::Color(0xFF000000u | rgbVal); }

inline DWORD rgb(const winrt::hstring& hex) {
    const std::wstring_view sv(hex.c_str(), hex.size());
    check(sv.size() == 7 && sv[0] == L'#', "Expected #RRGGBB hex color");
    DWORD val = 0;
    for (size_t i = 1; i < 7; ++i) {
        wchar_t ch = sv[i];
        DWORD d = 0;
        if (ch >= L'0' && ch <= L'9') d = DWORD(ch - L'0');
        else if (ch >= L'a' && ch <= L'f') d = DWORD(10 + (ch - L'a'));
        else if (ch >= L'A' && ch <= L'F') d = DWORD(10 + (ch - L'A'));
        else throw std::invalid_argument("Invalid hex color character");
        val = (val << 4) | d;
    }
    return val;
}

struct GdiplusSession {
    ULONG_PTR token = 0;
    bool active = false;
    GdiplusSession() {
        Gdiplus::GdiplusStartupInput input;
        if (Gdiplus::GdiplusStartup(&token, &input, nullptr) == Gdiplus::Ok) {
            active = true;
        }
    }
    ~GdiplusSession() {
        if (active) Gdiplus::GdiplusShutdown(token);
    }
    GdiplusSession(const GdiplusSession&) = delete;
    GdiplusSession& operator=(const GdiplusSession&) = delete;
};

inline std::mutex& gdiplusMutex() {
    static std::mutex mu;
    return mu;
}

inline std::shared_ptr<GdiplusSession> acquireGdiplus() {
    static std::weak_ptr<GdiplusSession> weakSession;
    std::lock_guard<std::mutex> lock(gdiplusMutex());
    auto sp = weakSession.lock();
    if (!sp) {
        auto raw = std::make_unique<GdiplusSession>();
        check(raw->active, "GdiplusStartup failed");
        sp = std::shared_ptr<GdiplusSession>(raw.release(), [](GdiplusSession* p) {
            std::lock_guard<std::mutex> lk(gdiplusMutex());
            delete p;
        });
        weakSession = sp;
    }
    return sp;
}

inline GdiplusSession& ensureGdiplus() {
    static std::shared_ptr<GdiplusSession> session = acquireGdiplus();
    check(session && session->active, "GdiplusStartup failed");
    return *session;
}

inline std::unique_ptr<Gdiplus::Font> makeFont(float size, bool bold) {
    const float safeSize = std::isfinite(size) ? std::clamp(size, 1.0f, 4096.0f) : 1.0f;
    const int style = bold ? Gdiplus::FontStyleBold : Gdiplus::FontStyleRegular;
    for (const wchar_t* familyName : {L"Microsoft YaHei", L"Segoe UI", L"Arial"}) {
        Gdiplus::FontFamily fam(familyName);
        if (fam.GetLastStatus() == Gdiplus::Ok && fam.IsStyleAvailable(style)) {
            auto f = std::make_unique<Gdiplus::Font>(&fam, safeSize, style, Gdiplus::UnitPixel);
            if (f->GetLastStatus() == Gdiplus::Ok) return f;
        }
    }
    auto f = std::make_unique<Gdiplus::Font>(Gdiplus::FontFamily::GenericSansSerif(), safeSize, style, Gdiplus::UnitPixel);
    check(f->GetLastStatus() == Gdiplus::Ok, "No fallback GDI+ font available");
    return f;
}

struct Plate {
    // Shared GDI+ session MUST be first member so it initializes before & outlives bitmap, g, fonts, and StringFormat.
    std::shared_ptr<GdiplusSession> gdiSession_;
    Gdiplus::Bitmap bitmap;
    Gdiplus::Graphics g;
    std::map<std::pair<int, bool>, std::unique_ptr<Gdiplus::Font>> fontCache_;
    Gdiplus::StringFormat textFormat_;

    explicit Plate(int width = 1664, int height = 1360)
        : gdiSession_(acquireGdiplus()),
          bitmap((check(width > 0 && height > 0, "Plate dimensions must be positive"), width), height, PixelFormat32bppARGB),
          g(&bitmap),
          textFormat_(Gdiplus::StringFormat::GenericTypographic()) {
        check(bitmap.GetLastStatus() == Gdiplus::Ok, "GDI+ Bitmap creation failed");
        check(g.GetLastStatus() == Gdiplus::Ok, "GDI+ Graphics creation failed");
        check(textFormat_.GetLastStatus() == Gdiplus::Ok, "GDI+ StringFormat creation failed");
        g.Clear(color(white));
        g.SetSmoothingMode(Gdiplus::SmoothingModeAntiAlias);
        g.SetTextRenderingHint(Gdiplus::TextRenderingHintAntiAliasGridFit);
        g.SetInterpolationMode(Gdiplus::InterpolationModeHighQualityBicubic);
        g.SetPixelOffsetMode(Gdiplus::PixelOffsetModeHalf);
    }

    Gdiplus::Font* getFont(float size, bool bold) {
        const float safeSize = std::isfinite(size) ? std::clamp(size, 1.0f, 4096.0f) : 1.0f;
        const int qSize = int(std::lround(safeSize * 4.0f));
        const std::pair<int, bool> key{qSize, bold};
        auto it = fontCache_.find(key);
        if (it != fontCache_.end()) return it->second.get();
        auto f = makeFont(float(qSize) * 0.25f, bold);
        Gdiplus::Font* ptr = f.get();
        fontCache_.emplace(key, std::move(f));
        return ptr;
    }

    void text(float x, float y, const std::wstring& str, float size, DWORD c = ink,
              bool bold = false, Gdiplus::StringAlignment align = Gdiplus::StringAlignmentNear) {
        Gdiplus::Font* font = getFont(size, bold);
        Gdiplus::SolidBrush b(color(c));
        textFormat_.SetFormatFlags(Gdiplus::StringFormat::GenericTypographic()->GetFormatFlags());
        textFormat_.SetTrimming(Gdiplus::StringTrimmingNone);
        textFormat_.SetAlignment(align);
        textFormat_.SetLineAlignment(Gdiplus::StringAlignmentCenter);
        g.DrawString(str.c_str(), -1, font, Gdiplus::PointF(x, y), &textFormat_, &b);
    }

    void textRect(const Gdiplus::RectF& rect, const std::wstring& str, float size, DWORD c = ink,
                  bool bold = false, Gdiplus::StringAlignment align = Gdiplus::StringAlignmentNear) {
        if (rect.Width <= 0.0f || rect.Height <= 0.0f) return;
        Gdiplus::Font* font = getFont(size, bold);
        Gdiplus::SolidBrush b(color(c));
        const INT baseFlags = Gdiplus::StringFormat::GenericTypographic()->GetFormatFlags();
        textFormat_.SetFormatFlags((baseFlags & ~Gdiplus::StringFormatFlagsNoClip) | Gdiplus::StringFormatFlagsNoWrap);
        textFormat_.SetTrimming(Gdiplus::StringTrimmingEllipsisCharacter);
        textFormat_.SetAlignment(align);
        textFormat_.SetLineAlignment(Gdiplus::StringAlignmentCenter);
        g.DrawString(str.c_str(), -1, font, rect, &textFormat_, &b);
    }

    void box(float x, float y, float w, float h, DWORD c) {
        Gdiplus::SolidBrush b(color(c));
        g.FillRectangle(&b, x, y, w, h);
    }

    void line(Gdiplus::PointF a, Gdiplus::PointF b, DWORD c = hairline, float width = 1, bool dashed = false) {
        Gdiplus::Pen pen(color(c), width);
        if (dashed) pen.SetDashStyle(Gdiplus::DashStyleDash);
        g.DrawLine(&pen, a, b);
    }

    void dot(Gdiplus::PointF p, DWORD c, float r = 6) {
        Gdiplus::SolidBrush b(color(c)), center(color(white));
        g.FillEllipse(&b, p.X - r, p.Y - r, r * 2, r * 2);
        if (r > 3) g.FillEllipse(&center, p.X - r / 2, p.Y - r / 2, r, r);
    }

    void header(const std::wstring& name, const std::wstring& metrics) {
        const float W = float(bitmap.GetWidth());
        const float H = float(bitmap.GetHeight());
        const float sx = W / 1664.0f;
        const float sy = H / 1360.0f;
        const float sf = (std::min)(sx, sy);
        const float mx = 48.0f * sx;
        const float rx = W - mx;
        const float accentW = (std::max)(4.0f, 9.0f * sx);
        const float nameX = mx + accentW + 23.0f * sx;
        const float availW = (std::max)(1.0f, rx - nameX);
        const float nameSize = (std::max)(8.0f, 39.0f * sf);
        const float metricsSize = (std::max)(8.0f, 24.0f * sf);
        const float nameH = (std::max)(nameSize * 1.45f, 54.0f * sy);
        const float metricsH = (std::max)(metricsSize * 1.45f, 44.0f * sy);

        box(mx, 41.0f * sy, accentW, 45.0f * sy, 0x5CB2D7);

        if (metrics.empty()) {
            textRect(Gdiplus::RectF(nameX, 60.0f * sy - 0.5f * nameH, availW, nameH), name, nameSize, ink, true);
        } else {
            const float gap = (std::max)(8.0f, 16.0f * sf);
            Gdiplus::RectF nameBounds{}, metBounds{};
            textFormat_.SetFormatFlags(
                (Gdiplus::StringFormat::GenericTypographic()->GetFormatFlags() & ~Gdiplus::StringFormatFlagsNoClip) |
                Gdiplus::StringFormatFlagsNoWrap);
            textFormat_.SetTrimming(Gdiplus::StringTrimmingNone);
            textFormat_.SetAlignment(Gdiplus::StringAlignmentNear);
            textFormat_.SetLineAlignment(Gdiplus::StringAlignmentCenter);
            g.MeasureString(name.c_str(), -1, getFont(nameSize, true), Gdiplus::PointF(0.0f, 0.0f), &textFormat_, &nameBounds);
            g.MeasureString(metrics.c_str(), -1, getFont(metricsSize, false), Gdiplus::PointF(0.0f, 0.0f), &textFormat_, &metBounds);

            float metW = metBounds.Width + 6.0f;
            float nameW = nameBounds.Width + 6.0f;
            if (nameW + gap + metW > availW) {
                const float maxMetW = (std::max)(0.45f * (availW - gap), availW - gap - nameW);
                metW = (std::min)(metW, (std::max)(1.0f, maxMetW));
                nameW = (std::max)(1.0f, availW - gap - metW);
            } else {
                nameW = (std::max)(1.0f, availW - gap - metW);
            }
            textRect(Gdiplus::RectF(nameX, 60.0f * sy - 0.5f * nameH, nameW, nameH), name, nameSize, ink, true, Gdiplus::StringAlignmentNear);
            textRect(Gdiplus::RectF(rx - metW, 66.0f * sy - 0.5f * metricsH, metW, metricsH), metrics, metricsSize, grey, false, Gdiplus::StringAlignmentFar);
        }
        line({mx, 111.0f * sy}, {rx, 111.0f * sy}, hairline, (std::max)(1.0f, 2.0f * sy));
    }

    void footer(const std::wstring& label, const std::wstring& note) {
        const float W = float(bitmap.GetWidth());
        const float H = float(bitmap.GetHeight());
        const float sx = W / 1664.0f;
        const float sy = H / 1360.0f;
        const float sf = (std::min)(sx, sy);
        const float mx = 48.0f * sx;
        const float rx = W - mx;
        const float fy = H - 79.0f * sy;
        const float fty = H - 41.0f * sy;
        const float labelSize = (std::max)(8.0f, 23.0f * sf);
        const float noteSize = (std::max)(8.0f, 22.0f * sf);
        const float rowH = (std::max)((std::max)(labelSize, noteSize) * 1.45f, 60.0f * sy);
        const float availW = (std::max)(1.0f, rx - mx);
        const float gap = (std::max)(8.0f, 14.0f * sf);

        line({mx, fy}, {rx, fy}, hairline, (std::max)(1.0f, 2.0f * sy));

        Gdiplus::RectF labelBounds{};
        textFormat_.SetFormatFlags(
            (Gdiplus::StringFormat::GenericTypographic()->GetFormatFlags() & ~Gdiplus::StringFormatFlagsNoClip) |
            Gdiplus::StringFormatFlagsNoWrap);
        textFormat_.SetTrimming(Gdiplus::StringTrimmingNone);
        textFormat_.SetAlignment(Gdiplus::StringAlignmentNear);
        textFormat_.SetLineAlignment(Gdiplus::StringAlignmentCenter);
        g.MeasureString(label.c_str(), -1, getFont(labelSize, true), Gdiplus::PointF(0.0f, 0.0f), &textFormat_, &labelBounds);

        const float minLabelSlot = (std::max)(0.0f, 208.0f * sx - mx - gap);
        const float desiredLabelW = (std::max)(minLabelSlot, labelBounds.Width + 6.0f);
        const float labelW = note.empty() ? availW : (std::min)(desiredLabelW, (std::max)(1.0f, 0.35f * (availW - gap)));
        const float noteX = mx + labelW + gap;
        const float noteW = (std::max)(1.0f, rx - noteX);

        textRect(Gdiplus::RectF(mx, fty - 0.5f * rowH, labelW, rowH), label, labelSize, amber, true, Gdiplus::StringAlignmentNear);
        if (!note.empty()) {
            textRect(Gdiplus::RectF(noteX, fty - 0.5f * rowH, noteW, rowH), note, noteSize, grey, false, Gdiplus::StringAlignmentNear);
        }
    }

    void save(const wchar_t* path) {
        check(path != nullptr && *path != L'\0', "Invalid PNG output path");
        const std::wstring normPath = detail::normalizeWinPath(std::wstring(path));
        const CLSID png = detail::getPngEncoderClsid();
        const std::wstring tmp = detail::makeTempPngPath(normPath.c_str());
        detail::ReviewTempFileGuard tmpGuard{tmp, true};
        const Gdiplus::Status st = bitmap.Save(tmp.c_str(), &png, nullptr);
        if (st != Gdiplus::Ok) {
            throw std::runtime_error(
                "PNG write failed (Gdiplus::Status=" + std::to_string(int(st)) + "): " +
                detail::wideToUtf8Lossy(normPath.c_str()));
        }
        if (!MoveFileExW(tmp.c_str(), normPath.c_str(), MOVEFILE_REPLACE_EXISTING)) {
            throw std::runtime_error(
                "PNG atomic rename failed (Win32 error " + std::to_string(GetLastError()) + "): " +
                detail::wideToUtf8Lossy(normPath.c_str()));
        }
        tmpGuard.dismiss();
    }

    void save(const std::string& utf8Path) {
        const std::wstring wpath = detail::toWideUtf8(utf8Path.c_str());
        save(wpath.c_str());
    }
};

} // namespace avatar::review
#endif // AVATAR_REVIEW_SHEET_HPP
