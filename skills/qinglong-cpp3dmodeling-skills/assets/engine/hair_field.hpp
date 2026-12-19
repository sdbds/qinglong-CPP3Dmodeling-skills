#pragma once
#ifndef AVATAR_HAIR_FIELD_HPP
#define AVATAR_HAIR_FIELD_HPP

#include <cstdint>
#include <vector>

namespace avatar::hair_cuda {

// Compressed Sparse Row (CSR) pruned k-NN graph over scalp + surface + interior hair volume samples.
// Graph edges crossing Quad-Strip Parting Barriers (Hao et al. 2026 Sec 3.4) are pruned prior to upload.
struct GpuCsrGraph {
    int                nNodes = 0;
    std::vector<int>   rowPtr{};    // size nNodes + 1
    std::vector<int>   colIdx{};    // neighbor node indices
    std::vector<float> colWeight{}; // symmetric positive edge weights (> 0)
};

// Parameters for the 1024x1024 8-slot Multi-Variant Painterly Hair Atlas (VRM 1.0 MToon + PBR).
struct HairAtlasGpuParams {
    int   size            = 1024;
    float rootRgb[3]      = {0.16f, 0.14f, 0.22f};
    float midRgb[3]       = {0.26f, 0.24f, 0.34f};
    float tipRgb[3]       = {0.36f, 0.32f, 0.44f};
    float innerRootRgb[3] = {0.18f, 0.28f, 0.50f};
    float innerMidRgb[3]  = {0.30f, 0.48f, 0.78f};
    float innerTipRgb[3]  = {0.48f, 0.70f, 0.94f};
    float shadeTintRgb[3] = {0.66f, 0.62f, 0.76f};
    float tipGradStart    = 0.56f;
    float fiberContrast   = 0.18f;
    float clumpAoStrength = 0.26f;
    float normalStrength  = 0.85f;
    float baseRoughness   = 0.40f;
    float outlineTipFadeV = 0.76f;
    int   alphaFeatherL2  = 0; // 1 = feather L2 split-clump tips (slots 3..4) in alpha channel too
};

// Hao et al. 2026 Eq. (5) — Stage I Surface Direction Tensor Diffusion via GPU Jacobi-PCG.
// Solves 6 independent symmetric components (Mxx, Mxy, Mxz, Myy, Myz, Mzz) simultaneously per node:
//   min sum_{(i,j) in G} w_ij ||M_i - M_j||_F^2 + sum_i anchorW[i] ||M_i - M0_i||_F^2
// Returns true on GPU execution success, false if no CUDA device is available.
bool solveTensorDiffusionGPU(
    const GpuCsrGraph&        g,
    const std::vector<float>& initTensors6,  // size 6 * nNodes
    const std::vector<float>& anchorWeights, // size nNodes (e.g. 1e6 at parting/guide anchors, 0 elsewhere)
    std::vector<float>&       outTensors6,   // size 6 * nNodes
    int                       maxIter = 600,
    float                     rtol    = 1e-5f
);

// Hao et al. 2026 Eq. (6) — Stage III Volumetric Orientation Diffusion via GPU Jacobi-PCG.
// Solves 3D oriented unit field o_i = (ox, oy, oz) across the pruned scalp + surface + interior graph:
//   min sum_{(i,j) in G} w_ij ||o_i - o_j||^2 + sum_i anchorW[i] ||o_i - o0_i||^2
// where anchorW[i] = 1e6 on scalp outward normals, 10 on disambiguated surface/guide anchors, 0 in interior.
bool solveOrientationDiffusionGPU(
    const GpuCsrGraph&        g,
    const std::vector<float>& anchorDirs3,   // size 3 * nNodes
    const std::vector<float>& anchorWeights, // size nNodes
    std::vector<float>&       outDirs3,      // size 3 * nNodes (normalized output)
    int                       maxIter = 600,
    float                     rtol    = 1e-5f
);

// GPU Spatial Normal Transfer (Mesh2Hair / Genshin L1->L2/L3 proxy transfer) + 3D Inter-Layer Hair AO.
// Projects each destination hair vertex onto the Laplacian-smoothed L1 Macro Proxy surface within
// `transferRadiusMm` for unified anime Angel-Ring shading, while measuring real 3D proximity occlusion
// against `occPos3` (Face/Hair_Base/overlying hair samples) within `aoRadiusMm`.
bool transferNormalsAndSpatialAoGPU(
    const std::vector<float>& dstPos3,         // 3 * N_dst (mm)
    const std::vector<float>& dstRawNrm3,      // 3 * N_dst (unit)
    const std::vector<float>& dstUvV,          // N_dst (normalized root->tip [0..1])
    const std::vector<float>& proxyPos3,       // 3 * N_proxy (mm)
    const std::vector<float>& proxyNrm3,       // 3 * N_proxy (smoothed unit)
    const std::vector<float>& occPos3,         // 3 * N_occ (mm, e.g. Face + Hair_Base + L1)
    float                     transferWeight,  // [0..0.85]
    float                     transferRadiusMm,// e.g. 32.0 mm
    float                     aoRadiusMm,      // e.g. 24.0 mm
    std::vector<float>&       outNrm3,         // 3 * N_dst
    std::vector<float>&       outAo,           // N_dst in [0.42..1.0]
    const float*              headCenter3 = nullptr // optional 3-float fallback crown center (CPU/GPU parity)
);

// GPU 1024x1024 8-Slot Multi-Variant Painterly Anime Hair Atlas Baker:
//   Slots 0..2: Dense hand-painted multi-octave FBM clump strips (varied warmth/value/brush width)
//   Slots 3..4: Split-strand carved mid-clump strips with forked notches
//   Slots 5..6: Ultra-fine L3 Alpha-feathered multi-wisp Hair Cards (alphaMode MASK, outlineMask=0!)
//   Slot  7:    Contrasting inner-dye / peekaboo / cat-ear inner pocket strip
bool bakeHairAtlasV2GPU(
    const HairAtlasGpuParams&   p,
    std::vector<std::uint8_t>&  outBaseRgba,
    std::vector<std::uint8_t>&  outShadeRgba,
    std::vector<std::uint8_t>&  outNormalRgba,
    std::vector<std::uint8_t>&  outOrmRgba,
    std::vector<std::uint8_t>&  outOutlineRgba
);

} // namespace avatar::hair_cuda

#endif // AVATAR_HAIR_FIELD_HPP
