#pragma once
#ifndef AVATAR_PNG_IO_HPP
#define AVATAR_PNG_IO_HPP
// RGBA8 PNG I/O: Windows WIC or the libpng 1.6 simplified API on POSIX.
// Supports both loading reference turnaround PNGs (views/*.png) for de-lit texture sampling
// and saving opaque 24bpp RGB or alpha-masked 32bpp RGBA baked texture maps.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>
#include <chrono>
#include <thread>
#else
#include <png.h>
#include <cerrno>
#include <cstdlib>
#include <unistd.h>
#endif
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef min
#  undef min
#endif
#ifdef max
#  undef max
#endif

#ifdef _WIN32
#pragma comment(lib, "Windowscodecs.lib")
#pragma comment(lib, "ole32.lib")
#endif

namespace avatar {

struct ImageRGBA {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgba; // row-major R,G,B,A (4 bytes/pixel)
};

#ifdef _WIN32
namespace png_detail {

constexpr UINT kMaxPngDimension = 16384u;

inline void checkHr(HRESULT hr, const std::string& ctx) {
    if (FAILED(hr)) {
        char hex[16];
        std::snprintf(hex, sizeof(hex), "0x%08X", static_cast<unsigned int>(hr));
        throw std::runtime_error("WIC error (" + ctx + "): " + hex);
    }
}

struct ComScope {
    bool needsUninit = false;
    ComScope() {
        HRESULT hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        if (SUCCEEDED(hr)) {
            needsUninit = true;
        } else if (hr == RPC_E_CHANGED_MODE) {
            needsUninit = false;
        } else {
            checkHr(hr, "CoInitializeEx");
        }
    }
    ~ComScope() {
        if (needsUninit) CoUninitialize();
    }
    ComScope(const ComScope&) = delete;
    ComScope& operator=(const ComScope&) = delete;
};

inline Microsoft::WRL::ComPtr<IWICImagingFactory> createFactory() {
    Microsoft::WRL::ComPtr<IWICImagingFactory> f;
    checkHr(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&f)), "CreateFactory");
    return f;
}

inline std::wstring normalizeWinPath(std::wstring w) {
    if (w.empty()) return w;
    for (wchar_t& ch : w) if (ch == L'/') ch = L'\\';
    const bool alreadyPrefixed = (w.compare(0, 4, L"\\\\?\\") == 0 || w.compare(0, 4, L"\\\\.\\") == 0);
    if (!alreadyPrefixed) {
        DWORD needed = GetFullPathNameW(w.c_str(), 0, nullptr, nullptr);
        if (needed > 0) {
            std::wstring full(size_t(needed), L'\0');
            DWORD got = GetFullPathNameW(w.c_str(), needed, full.data(), nullptr);
            if (got > 0 && got < needed) {
                full.resize(size_t(got));
                w.swap(full);
            }
        }
        // Leave headroom (~40 chars) for atomic ".tmp.<pid>.<seq>" suffix before MAX_PATH (260).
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

inline std::wstring toWide(const std::string& s) {
    if (s.empty()) return {};
    if (s.find('\0') != std::string::npos) {
        throw std::invalid_argument("Path contains embedded NUL byte");
    }
    if (s.size() > size_t((std::numeric_limits<int>::max)())) {
        throw std::runtime_error("Path too long for UTF-8 conversion");
    }
    int len = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.c_str(), int(s.size()), nullptr, 0);
    if (len <= 0) {
        throw std::runtime_error("Invalid UTF-8 path (Win32 error " + std::to_string(GetLastError()) + "): " + s);
    }
    std::wstring w(size_t(len), L'\0');
    int written = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.c_str(), int(s.size()), w.data(), len);
    if (written <= 0) {
        throw std::runtime_error("UTF-8 conversion failed (Win32 error " + std::to_string(GetLastError()) + "): " + s);
    }
    return normalizeWinPath(std::move(w));
}

inline std::wstring makeTempPath(const std::wstring& dst) {
    static std::atomic<uint64_t> counter{0};
    const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
    return dst + L".tmp." + std::to_wstring(GetCurrentProcessId()) + L"." + std::to_wstring(seq);
}

struct TempFileGuard {
    std::wstring path;
    bool active = false;
    ~TempFileGuard() {
        if (active && !path.empty()) {
            DeleteFileW(path.c_str());
        }
    }
    void dismiss() noexcept { active = false; }
    TempFileGuard(const TempFileGuard&) = delete;
    TempFileGuard& operator=(const TempFileGuard&) = delete;
    TempFileGuard(std::wstring p, bool a) : path(std::move(p)), active(a) {}
};

inline bool isIndexedFormat(const WICPixelFormatGUID& fmt, UINT& maxColors) {
    if (IsEqualGUID(fmt, GUID_WICPixelFormat1bppIndexed)) { maxColors = 2u; return true; }
    if (IsEqualGUID(fmt, GUID_WICPixelFormat2bppIndexed)) { maxColors = 4u; return true; }
    if (IsEqualGUID(fmt, GUID_WICPixelFormat4bppIndexed)) { maxColors = 16u; return true; }
    if (IsEqualGUID(fmt, GUID_WICPixelFormat8bppIndexed)) { maxColors = 256u; return true; }
    maxColors = 0u;
    return false;
}

} // namespace png_detail

inline ImageRGBA loadPngRGBA(const std::string& path) {
    using Microsoft::WRL::ComPtr;
    if (path.empty()) throw std::invalid_argument("loadPngRGBA: path is empty");
    const std::wstring wpath = png_detail::toWide(path);
    png_detail::ComScope com; // Must outlive all local ComPtrs so CoUninitialize runs after Release()
    ComPtr<IWICImagingFactory> fac = png_detail::createFactory();
    ComPtr<IWICBitmapDecoder> dec;
    png_detail::checkHr(fac->CreateDecoderFromFilename(
        wpath.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnDemand, &dec), "decode " + path);
    ComPtr<IWICBitmapFrameDecode> frame;
    png_detail::checkHr(dec->GetFrame(0, &frame), "GetFrame");
    UINT w = 0, h = 0;
    png_detail::checkHr(frame->GetSize(&w, &h), "GetSize");
    if (w == 0 || h == 0) throw std::runtime_error("loadPngRGBA: zero image dimensions in " + path);
    if (w > png_detail::kMaxPngDimension || h > png_detail::kMaxPngDimension) {
        throw std::runtime_error("loadPngRGBA: image dimensions (" + std::to_string(w) + "x" +
                                 std::to_string(h) + ") exceed 16384x16384 limit in " + path);
    }
    const size_t maxPixels = size_t((std::numeric_limits<UINT>::max)()) / 4;
    if (size_t(w) > size_t((std::numeric_limits<int>::max)()) ||
        size_t(h) > size_t((std::numeric_limits<int>::max)()) ||
        size_t(w) > maxPixels / size_t(h)) {
        throw std::overflow_error("loadPngRGBA: image byte size exceeds limits in " + path);
    }
    ComPtr<IWICFormatConverter> conv;
    png_detail::checkHr(fac->CreateFormatConverter(&conv), "CreateConverter");
    png_detail::checkHr(conv->Initialize(
        frame.Get(), GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom), "InitConverter");
    const size_t byteSize = size_t(w) * size_t(h) * 4;
    ImageRGBA out{int(w), int(h), std::vector<uint8_t>(byteSize)};
    png_detail::checkHr(conv->CopyPixels(nullptr, w * 4, UINT(byteSize), out.rgba.data()), "CopyPixels");
    return out;
}

inline void savePngRGBA(const std::string& path, int width, int height, const uint8_t* rgba, bool withAlpha = false) {
    using Microsoft::WRL::ComPtr;
    if (path.empty()) throw std::invalid_argument("savePngRGBA: path is empty");
    if (width <= 0 || height <= 0) throw std::invalid_argument("savePngRGBA: width and height must be positive");
    if (UINT(width) > png_detail::kMaxPngDimension || UINT(height) > png_detail::kMaxPngDimension) {
        throw std::invalid_argument("savePngRGBA: image dimensions exceed 16384x16384 limit");
    }
    if (!rgba) throw std::invalid_argument("savePngRGBA: rgba buffer is null");
    const size_t maxPixels = size_t((std::numeric_limits<UINT>::max)()) / 4;
    if (size_t(width) > maxPixels / size_t(height)) {
        throw std::overflow_error("savePngRGBA: image byte size exceeds UINT_MAX");
    }

    const std::wstring dst = png_detail::toWide(path);
    const std::wstring tmp = png_detail::makeTempPath(dst);
    png_detail::TempFileGuard tmpGuard(tmp, false);

    {
        png_detail::ComScope com; // Must outlive all local ComPtrs so CoUninitialize runs after Release()
        ComPtr<IWICImagingFactory> fac = png_detail::createFactory();
        ComPtr<IWICStream> stream;
        ComPtr<IWICBitmapEncoder> enc;
        ComPtr<IWICBitmapFrameEncode> frame;
        png_detail::checkHr(fac->CreateStream(&stream), "CreateStream");
        tmpGuard.active = true;
        png_detail::checkHr(stream->InitializeFromFilename(tmp.c_str(), GENERIC_WRITE), "OpenWrite " + path);
        png_detail::checkHr(fac->CreateEncoder(GUID_ContainerFormatPng, nullptr, &enc), "CreateEncoder");
        png_detail::checkHr(enc->Initialize(stream.Get(), WICBitmapEncoderNoCache), "InitEncoder");
        png_detail::checkHr(enc->CreateNewFrame(&frame, nullptr), "CreateFrame");
        png_detail::checkHr(frame->Initialize(nullptr), "InitFrame");
        png_detail::checkHr(frame->SetSize(UINT(width), UINT(height)), "SetSize");

        const WICPixelFormatGUID requestedFmt = withAlpha ? GUID_WICPixelFormat32bppBGRA : GUID_WICPixelFormat24bppBGR;
        WICPixelFormatGUID fmt = requestedFmt;
        png_detail::checkHr(frame->SetPixelFormat(&fmt), "SetPixelFormat");

        const size_t bytesPerPixel = withAlpha ? 4 : 3;
        const size_t rowStride = size_t(width) * bytesPerPixel;

        if (IsEqualGUID(fmt, requestedFmt)) {
            // Batched scanline swizzle buffer (64 rows/chunk -> 64x fewer COM WritePixels calls, <= 512 KiB at 2048px RGBA)
            const int chunkRows = (std::min)(height, 64);
            std::vector<BYTE> chunkBuf(size_t(chunkRows) * rowStride);
            for (int y0 = 0; y0 < height; y0 += chunkRows) {
                const int rows = (std::min)(chunkRows, height - y0);
                for (int r = 0; r < rows; ++r) {
                    const uint8_t* srcRow = rgba + size_t(y0 + r) * size_t(width) * 4;
                    BYTE* dstRow = chunkBuf.data() + size_t(r) * rowStride;
                    if (withAlpha) {
                        for (int x = 0; x < width; ++x) {
                            uint32_t px = 0;
                            std::memcpy(&px, srcRow + size_t(x) * 4, 4);
                            uint32_t bgra = (px & 0xFF00FF00u) | ((px & 0x00FF0000u) >> 16) | ((px & 0x000000FFu) << 16);
                            std::memcpy(dstRow + size_t(x) * 4, &bgra, 4);
                        }
                    } else {
                        for (int x = 0; x < width; ++x) {
                            const size_t si = size_t(x) * 4;
                            const size_t di = size_t(x) * 3;
                            dstRow[di + 0] = srcRow[si + 2];
                            dstRow[di + 1] = srcRow[si + 1];
                            dstRow[di + 2] = srcRow[si + 0];
                        }
                    }
                }
                png_detail::checkHr(
                    frame->WritePixels(UINT(rows), UINT(rowStride), UINT(size_t(rows) * rowStride), chunkBuf.data()),
                    withAlpha ? "WriteBGRA" : "WriteBGR");
            }
        } else {
            const size_t n = size_t(width) * size_t(height);
            std::vector<BYTE> buf(n * bytesPerPixel);
            if (withAlpha) {
                for (size_t i = 0; i < n; ++i) {
                    uint32_t px = 0;
                    std::memcpy(&px, rgba + i * 4, 4);
                    uint32_t bgra = (px & 0xFF00FF00u) | ((px & 0x00FF0000u) >> 16) | ((px & 0x000000FFu) << 16);
                    std::memcpy(buf.data() + i * 4, &bgra, 4);
                }
            } else {
                for (size_t i = 0; i < n; ++i) {
                    buf[i * 3 + 0] = rgba[i * 4 + 2];
                    buf[i * 3 + 1] = rgba[i * 4 + 1];
                    buf[i * 3 + 2] = rgba[i * 4 + 0];
                }
            }
            ComPtr<IWICBitmap> srcBmp;
            png_detail::checkHr(
                fac->CreateBitmapFromMemory(UINT(width), UINT(height), requestedFmt, UINT(rowStride), UINT(buf.size()), buf.data(), &srcBmp),
                "CreateBitmapFromMemory");
            ComPtr<IWICFormatConverter> conv;
            png_detail::checkHr(fac->CreateFormatConverter(&conv), "CreateEncodeConverter");
            UINT maxColors = 0u;
            if (png_detail::isIndexedFormat(fmt, maxColors)) {
                ComPtr<IWICPalette> palette;
                png_detail::checkHr(fac->CreatePalette(&palette), "CreateEncodePalette");
                png_detail::checkHr(
                    palette->InitializeFromBitmap(srcBmp.Get(), maxColors, withAlpha ? TRUE : FALSE),
                    "InitEncodePalette");
                png_detail::checkHr(frame->SetPalette(palette.Get()), "SetFramePalette");
                png_detail::checkHr(
                    conv->Initialize(srcBmp.Get(), fmt, WICBitmapDitherTypeErrorDiffusion, palette.Get(), 50.0, WICBitmapPaletteTypeCustom),
                    "InitEncodeConverterIndexed");
            } else {
                png_detail::checkHr(
                    conv->Initialize(srcBmp.Get(), fmt, WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom),
                    "InitEncodeConverter");
            }
            png_detail::checkHr(frame->WriteSource(conv.Get(), nullptr), "WriteSource");
        }

        png_detail::checkHr(frame->Commit(), "CommitFrame");
        png_detail::checkHr(enc->Commit(), "CommitEncoder");
        HRESULT hrCommit = stream->Commit(STGC_DEFAULT);
        if (FAILED(hrCommit) && hrCommit != E_NOTIMPL) {
            png_detail::checkHr(hrCommit, "CommitStream");
        }
    } // All COM pointers released & temp file handle closed before atomic rename or error cleanup

    DWORD lastErr = 0;
    bool moved = false;
    for (int attempt = 0; attempt < 8; ++attempt) {
        if (MoveFileExW(tmp.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING)) {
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
        throw std::runtime_error("savePngRGBA: atomic MoveFileExW failed (Win32 error " +
                                 std::to_string(lastErr) + ") for " + path);
    }
    tmpGuard.dismiss();
}
#else
namespace png_detail {
struct PngImage {
    png_image image{};
    PngImage() { image.version = PNG_IMAGE_VERSION; }
    PngImage(const PngImage&) = delete;
    PngImage& operator=(const PngImage&) = delete;
    ~PngImage() { png_image_free(&image); }
};
constexpr int kMaxPngDimension = 16384;
} // namespace png_detail

inline ImageRGBA loadPngRGBA(const std::string& path) {
    if (path.empty()) throw std::invalid_argument("loadPngRGBA: path is empty");
    png_detail::PngImage handle;
    auto& png = handle.image;
    if (!png_image_begin_read_from_file(&png, path.c_str()))
        throw std::runtime_error("loadPngRGBA: " + path + ": " + png.message);
    if (!png.width || !png.height ||
        png.width > static_cast<png_uint_32>(png_detail::kMaxPngDimension) ||
        png.height > static_cast<png_uint_32>(png_detail::kMaxPngDimension))
        throw std::runtime_error("loadPngRGBA: invalid dimensions in " + path);
    png.format = PNG_FORMAT_RGBA;
    ImageRGBA out{int(png.width), int(png.height), std::vector<uint8_t>(PNG_IMAGE_SIZE(png))};
    if (!png_image_finish_read(&png, nullptr, out.rgba.data(), 0, nullptr))
        throw std::runtime_error("loadPngRGBA: " + path + ": " + png.message);
    return out;
}

inline void savePngRGBA(const std::string& path, int width, int height, const uint8_t* rgba, bool withAlpha = false) {
    if (path.empty() || !rgba || width <= 0 || height <= 0 ||
        width > png_detail::kMaxPngDimension || height > png_detail::kMaxPngDimension)
        throw std::invalid_argument("savePngRGBA: invalid path, dimensions or buffer");
    png_detail::PngImage handle;
    auto& png = handle.image;
    png.width = width;
    png.height = height;
    png.format = withAlpha ? PNG_FORMAT_RGBA : PNG_FORMAT_RGB;
    // Discard alpha rather than compositing: the RGB channels can encode material data.
    std::vector<uint8_t> rgb;
    if (!withAlpha) {
        const size_t pixels = size_t(width) * size_t(height);
        rgb.resize(3 * pixels);
        for (size_t i = 0; i < pixels; ++i)
            std::memcpy(rgb.data() + 3 * i, rgba + 4 * i, 3);
    }
    std::string temp = path + ".tmp.XXXXXX";
    const int fd = ::mkstemp(temp.data());
    if (fd < 0) throw std::runtime_error("savePngRGBA: cannot create temp file for " + path);
    FILE* fp = ::fdopen(fd, "wb");
    if (!fp) {
        ::close(fd);
        std::remove(temp.c_str());
        throw std::runtime_error("savePngRGBA: cannot open temp file for " + path);
    }
    const bool written = png_image_write_to_stdio(&png, fp, 0, withAlpha ? rgba : rgb.data(), 0, nullptr);
    const bool closed = std::fclose(fp) == 0;
    if (!written || !closed) {
        std::remove(temp.c_str());
        throw std::runtime_error("savePngRGBA: failed to write " + path + ": " + png.message);
    }
    if (std::rename(temp.c_str(), path.c_str()) != 0) {
        const int savedErrno = errno;
        std::remove(temp.c_str());
        throw std::runtime_error("savePngRGBA: failed to rename temp file to " + path + ": " +
                                 std::strerror(savedErrno));
    }
}
#endif

// Namespace alias matching references/engine-and-cli.md (`avatar::png_io::loadPngRGBA` / `savePngRGBA`).
namespace png_io {
using avatar::ImageRGBA;
using avatar::loadPngRGBA;
using avatar::savePngRGBA;
} // namespace png_io

} // namespace avatar
#endif // AVATAR_PNG_IO_HPP
