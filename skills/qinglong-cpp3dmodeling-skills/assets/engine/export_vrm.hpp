#pragma once
#ifndef AVATAR_EXPORT_VRM_HPP
#define AVATAR_EXPORT_VRM_HPP
// Native glTF 2.0 + VRM 1.0 Binary Serializer (C++17).
//
// Auto-parses `config/materials.json` and `config/vrm_meta.json` (paired with
// `skeleton_template.hpp`'s `config/anatomy.json` + `config/springbones.json`),
// computes MikkTSpace `TANGENT` orthonormal to exported normals, and emits both
// `output/<Name>.vrm` (full VRM 1.0 + MToon 1.0 + SpringBone 1.0) and the
// synchronized standard PBR mirror `output/<Name>.glb`.

#include "expressions_template.hpp"
#include "skeleton_template.hpp"
#include "skinning.hpp"
#include "subdiv.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace avatar::vrm_export {

struct TextureAsset {
    string           name;     // e.g. "Tex_Face_Eyes_BaseColor"
    string           pngPath;  // Path to PNG on disk (read if pngBytes is empty)
    vector<uint8_t>  pngBytes; // Optional in-memory PNG bytes
};

struct MaterialSpec {
    string name = "Mat_Default";
    string alphaMode = "OPAQUE"; // "OPAQUE", "MASK", "BLEND"
    double alphaCutoff = 0.5;
    bool   doubleSided = false;

    std::array<double, 4> baseColorFactor{1.0, 1.0, 1.0, 1.0};
    double                roughnessFactor = 0.85;
    double                metallicFactor  = 0.0;
    std::array<double, 3> emissiveFactor{0.0, 0.0, 0.0};
    double                occlusionStrength = 0.65;
    double                normalScale       = 1.0;

    // Texture names matching TextureAsset::name (empty = unbound)
    string baseColorTex;
    string shadeTex;
    string normalTex;
    string ormTex;
    string outlineMaskTex;
    string matcapTex;
    string emissiveTex;

    // VRMC_materials_mtoon 1.0 properties
    bool                  transparentWithZWrite = false;
    int                   renderQueueOffsetNumber = 0;
    std::array<double, 3> shadeColorFactor{1.0, 1.0, 1.0};
    double                shadingShiftFactor  = -0.04;
    double                shadingToonyFactor  = 0.85;
    double                giEqualizationFactor = 0.85;
    std::array<double, 3> matcapFactor{0.0, 0.0, 0.0};
    std::array<double, 3> parametricRimColorFactor{0.18, 0.18, 0.22};
    double                parametricRimFresnelPowerFactor = 4.5;
    double                parametricRimLiftFactor = 0.05;
    double                rimLightingMixFactor = 0.60;
    string                outlineWidthMode = "worldCoordinates"; // "none", "worldCoordinates", "screenCoordinates"
    double                outlineWidthFactor = 0.0009;
    std::array<double, 3> outlineColorFactor{0.12, 0.12, 0.15}; // Linear RGB!
    double                outlineLightingMixFactor = 0.65;
};

struct VrmMeta {
    string         name = "Avatar";
    string         version = "1.0.0";
    vector<string> authors{"Antigravity C++/CUDA Pipeline"};
    string         licenseUrl = "https://vrm.dev/licenses/1.0/";
    string         avatarPermission = "onlyAuthor";
    bool           allowExcessivelyViolentUsage = false;
    bool           allowExcessivelySexualUsage = false;
    string         commercialUsage = "personalNonProfit";
    bool           allowPoliticalOrReligiousUsage = false;
    bool           allowAntisocialOrHateUsage = false;
    string         creditNotation = "required";
    bool           allowRedistribution = false;
    string         modification = "prohibited";
};

struct MeshPart {
    Mesh                                      mesh;
    string                                    materialName;
    vector<V>                                 customNormals; // Optional per-vertex unit normals (e.g. computeStylizedFaceNormals)
    skinning::MeshSkin                        skin;          // Optional per-vertex JOINTS_0 / WEIGHTS_0
    vector<expressions_template::MorphTarget> morphTargets;  // Optional morph targets (e.g. 26 EA_* across Face/Brows_Lashes/MouthInner)
    bool                                      computeTangents = true;
    bool                                      orientMesh      = true;
};

struct VrmScene {
    vector<TextureAsset>                    textures;
    vector<MaterialSpec>                    materials;
    vector<MeshPart>                        parts;
    skeleton_template::SkeletonPack         skeleton;
    expressions_template::ExpressionPack    expressions;
    VrmMeta                                 meta;
    bool                                    exportRig         = true;
    bool                                    exportExpressions = true;
};

// Auto-parse `config/materials.json` (canonical schema from references/config-schemas.md §3)
// and auto-resolve `<Atlas>_{BaseColor,Shade,Normal,ORM,OutlineMask,Matcap,Emissive}.png` inside `texturesDir`.
// Supports explicit `*Texture` overrides (case-insensitive `.png` suffix stripped; `null` or `""` unbinds slot;
// missing texture string or non-null/non-string override type throws).
void loadMaterialsJson(VrmScene& scene, const string& materialsJsonPath, const string& texturesDir);

// Auto-parse `config/vrm_meta.json` (canonical schema from references/config-schemas.md §5).
void loadVrmMetaJson(VrmScene& scene, const string& vrmMetaJsonPath);

// Write native VRM 1.0 binary (`VRMC_vrm`, `VRMC_materials_mtoon`, `VRMC_springBone`).
// Requires `exportRig == true` with a non-empty humanoid skeleton and at least one non-empty mesh.
void writeVRM(const string& vrmPath, const VrmScene& scene);

// Write standard glTF 2.0 PBR mirror (all `VRMC_*` extensions stripped, identical geometry/rig/morphs/PBR).
void writePbrGLB(const string& glbPath, const VrmScene& scene);

// Stage both files, then replace them with rollback if the second rename fails.
// Separate paths are not a crash-atomic snapshot; use one publisher per output pair.
void writeVrmAndGlb(const string& vrmPath, const string& glbPath, const VrmScene& scene);

} // namespace avatar::vrm_export

#endif // AVATAR_EXPORT_VRM_HPP
