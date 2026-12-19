#pragma once
#ifndef AVATAR_ENGINE_VERSION_HPP
#define AVATAR_ENGINE_VERSION_HPP
// Canonical engine version lock for the C++17 / CUDA VRM 1.0 Avatar Pipeline.
// Compare against skill root `engine_manifest.json` to prevent silent mid-build template drift.

namespace avatar {

inline constexpr int kEngineVersionMajor = 1;
inline constexpr int kEngineVersionMinor = 0;
inline constexpr int kEngineVersionPatch = 0;
inline constexpr const char* kEngineVersionString = "1.0.0-v1";

inline const char* engineVersionString() noexcept {
    return kEngineVersionString;
}

} // namespace avatar

#endif // AVATAR_ENGINE_VERSION_HPP
