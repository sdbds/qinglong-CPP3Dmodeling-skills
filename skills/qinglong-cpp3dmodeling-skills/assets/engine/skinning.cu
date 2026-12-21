// GPU-accelerated k-NN surface weight transfer kernel for `skinning.hpp` (CUDA 12+/13+).
// Compile alongside host C++17 sources with `-DAVATAR_USE_SKINNING_CUDA`.

#include <cuda_runtime.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace avatar::skinning {

struct GpuReferenceSurfaceHandle {
    int       deviceId  = -1;
    int       nSrc      = 0;
    int       numJoints = 0;
    float*    dSrc      = nullptr;
    uint16_t* dSrcJ     = nullptr;
    float*    dSrcW     = nullptr;
};

namespace detail_skin_cuda {

constexpr int kSkinTileSize = 256;

__global__ void kTransferWeightsSurface(
    const float* __restrict__ dstPos, int nDst,
    const float* __restrict__ srcPos,
    const uint16_t* __restrict__ srcJ4,
    const float* __restrict__ srcW4,
    int nSrc,
    int kNearest,
    float inv2Sig2,
    int numJoints,
    uint16_t* __restrict__ outJ4,
    float* __restrict__ outW4)
{
    const int tid = int(threadIdx.x);
    const int i = int(blockIdx.x) * int(blockDim.x) + tid;
    const bool active = (i < nDst);

    float px = 0.0f;
    float py = 0.0f;
    float pz = 0.0f;
    if (active) {
        const size_t i3 = size_t(i) * 3u;
        px = dstPos[i3 + 0u];
        py = dstPos[i3 + 1u];
        pz = dstPos[i3 + 2u];
    }

    const int kUse = (kNearest < 1) ? 1 : (kNearest > 8 ? 8 : kNearest);
    const float kInf = __int_as_float(0x7f800000);
    const float kNegInf = __int_as_float(0xff800000);
    const bool scanActive = active && isfinite(px) && isfinite(py) && isfinite(pz);
    float bestD2[8];
    int   bestIdx[8];
    for (int k = 0; k < kUse; ++k) {
        bestD2[k] = kInf;
        bestIdx[k] = 0x7fffffff;
    }

    // Pass 1: Shared-memory tiled k-NN distance scan over srcPos (256 vertices/tile)
    // with OPT-5 shared-memory per-tile 3D AABB culling.
    __shared__ float sPx[kSkinTileSize];
    __shared__ float sPy[kSkinTileSize];
    __shared__ float sPz[kSkinTileSize];
    __shared__ float sWarpMinX[8];
    __shared__ float sWarpMinY[8];
    __shared__ float sWarpMinZ[8];
    __shared__ float sWarpMaxX[8];
    __shared__ float sWarpMaxY[8];
    __shared__ float sWarpMaxZ[8];
    __shared__ float sMinX, sMinY, sMinZ;
    __shared__ float sMaxX, sMaxY, sMaxZ;

    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int base = 0; base < nSrc; base += kSkinTileSize) {
        const int srcIdx = base + tid;
        float lx = kInf,    ly = kInf,    lz = kInf;
        float ux = kNegInf, uy = kNegInf, uz = kNegInf;
        if (srcIdx < nSrc) {
            const size_t s3 = size_t(srcIdx) * 3u;
            const float sx = srcPos[s3 + 0u];
            const float sy = srcPos[s3 + 1u];
            const float sz = srcPos[s3 + 2u];
            sPx[tid] = sx;
            sPy[tid] = sy;
            sPz[tid] = sz;
            if (isfinite(sx) && isfinite(sy) && isfinite(sz)) {
                lx = ux = sx;
                ly = uy = sy;
                lz = uz = sz;
            }
        }
        // Warp-level AABB reduction ignoring non-finite tile vertices
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            lx = fminf(lx, __shfl_down_sync(0xffffffffu, lx, offset));
            ly = fminf(ly, __shfl_down_sync(0xffffffffu, ly, offset));
            lz = fminf(lz, __shfl_down_sync(0xffffffffu, lz, offset));
            ux = fmaxf(ux, __shfl_down_sync(0xffffffffu, ux, offset));
            uy = fmaxf(uy, __shfl_down_sync(0xffffffffu, uy, offset));
            uz = fmaxf(uz, __shfl_down_sync(0xffffffffu, uz, offset));
        }
        if (lane == 0) {
            sWarpMinX[warp] = lx;
            sWarpMinY[warp] = ly;
            sWarpMinZ[warp] = lz;
            sWarpMaxX[warp] = ux;
            sWarpMaxY[warp] = uy;
            sWarpMaxZ[warp] = uz;
        }
        __syncthreads();

        if (tid == 0) {
            float bx0 = sWarpMinX[0], by0 = sWarpMinY[0], bz0 = sWarpMinZ[0];
            float bx1 = sWarpMaxX[0], by1 = sWarpMaxY[0], bz1 = sWarpMaxZ[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                bx0 = fminf(bx0, sWarpMinX[w]);
                by0 = fminf(by0, sWarpMinY[w]);
                bz0 = fminf(bz0, sWarpMinZ[w]);
                bx1 = fmaxf(bx1, sWarpMaxX[w]);
                by1 = fmaxf(by1, sWarpMaxY[w]);
                bz1 = fmaxf(bz1, sWarpMaxZ[w]);
            }
            sMinX = bx0; sMinY = by0; sMinZ = bz0;
            sMaxX = bx1; sMaxY = by1; sMaxZ = bz1;
        }
        __syncthreads();

        if (scanActive && (sMinX <= sMaxX)) {
            bool skipTile = false;
            if (isfinite(bestD2[kUse - 1])) {
                const float dxBox = (px < sMinX) ? (sMinX - px) : ((px > sMaxX) ? (px - sMaxX) : 0.0f);
                const float dyBox = (py < sMinY) ? (sMinY - py) : ((py > sMaxY) ? (py - sMaxY) : 0.0f);
                const float dzBox = (pz < sMinZ) ? (sMinZ - pz) : ((pz > sMaxZ) ? (pz - sMaxZ) : 0.0f);
                const float tileAabbD2 = dxBox * dxBox + dyBox * dyBox + dzBox * dzBox;
                if (tileAabbD2 >= bestD2[kUse - 1]) {
                    skipTile = true;
                }
            }
            if (!skipTile) {
                const int rem = nSrc - base;
                const int tileCount = (rem < kSkinTileSize) ? rem : kSkinTileSize;
                for (int t = 0; t < tileCount; ++t) {
                    const float dx = px - sPx[t];
                    const float dy = py - sPy[t];
                    const float dz = pz - sPz[t];
                    const float d2 = dx * dx + dy * dy + dz * dz;
                    if (isfinite(d2) && d2 < bestD2[kUse - 1]) {
                        bestD2[kUse - 1] = d2;
                        bestIdx[kUse - 1] = base + t;
                        for (int k = kUse - 1; k > 0 && bestD2[k] < bestD2[k - 1]; --k) {
                            const float td = bestD2[k];
                            bestD2[k] = bestD2[k - 1];
                            bestD2[k - 1] = td;
                            const int ti = bestIdx[k];
                            bestIdx[k] = bestIdx[k - 1];
                            bestIdx[k - 1] = ti;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!active) return;

    // Pass 2 (OPT-3): Direct read-only cache (__ldg) gather of top-k srcJ4/srcW4 (4 * kUse loads/thread)
    const float minD2 = bestD2[0];
    uint16_t accJ[32];
    float    accW[32];
    int nAcc = 0;

    if (isfinite(minD2)) {
        for (int k = 0; k < kUse; ++k) {
            if (!isfinite(bestD2[k])) continue;
            const int idx = bestIdx[k];
            if (idx < 0 || idx >= nSrc) continue;
            const float gw = expf(-(bestD2[k] - minD2) * inv2Sig2);
            const size_t base4 = size_t(idx) * 4u;
            for (int c = 0; c < 4; ++c) {
                const float sw = __ldg(&srcW4[base4 + size_t(c)]);
                if (!(sw > 1e-6f) || !isfinite(sw)) continue;
                const uint16_t rawJ = __ldg(&srcJ4[base4 + size_t(c)]);
                const uint16_t j = (int(rawJ) < numJoints) ? rawJ : uint16_t(0);
                const float w = gw * sw;
                if (!(w > 0.0f) || !isfinite(w)) continue;
                bool merged = false;
                for (int a = 0; a < nAcc; ++a) {
                    if (accJ[a] == j) {
                        accW[a] += w;
                        merged = true;
                        break;
                    }
                }
                if (!merged && nAcc < 32) {
                    accJ[nAcc] = j;
                    accW[nAcc] = w;
                    ++nAcc;
                }
            }
        }
    }

    // Selection sort top-4 descending (deterministic tie-break by smaller joint index)
    for (int a = 0; a < nAcc && a < 4; ++a) {
        int bestA = a;
        for (int b = a + 1; b < nAcc; ++b) {
            if (accW[b] > accW[bestA] || (accW[b] == accW[bestA] && accJ[b] < accJ[bestA])) {
                bestA = b;
            }
        }
        if (bestA != a) {
            const float tw = accW[a];
            accW[a] = accW[bestA];
            accW[bestA] = tw;
            const uint16_t tj = accJ[a];
            accJ[a] = accJ[bestA];
            accJ[bestA] = tj;
        }
    }

    const size_t outBase4 = size_t(i) * 4u;
    float sum = 0.0f;
    const int nOut = (nAcc < 4) ? nAcc : 4;
    for (int c = 0; c < nOut; ++c) sum += accW[c];
    if (!(sum > 1e-6f) || !isfinite(sum)) {
        outJ4[outBase4 + 0u] = 0; outW4[outBase4 + 0u] = 1.0f;
        outJ4[outBase4 + 1u] = 0; outW4[outBase4 + 1u] = 0.0f;
        outJ4[outBase4 + 2u] = 0; outW4[outBase4 + 2u] = 0.0f;
        outJ4[outBase4 + 3u] = 0; outW4[outBase4 + 3u] = 0.0f;
        return;
    }

    const float invSum = 1.0f / sum;
    float accum = 0.0f;
    for (int c = 0; c < 4; ++c) {
        if (c < nOut && accW[c] > 0.0f) {
            const float nw = accW[c] * invSum;
            if (nw > 0.0f) {
                outJ4[outBase4 + size_t(c)] = accJ[c];
                outW4[outBase4 + size_t(c)] = nw;
                accum += nw;
            } else {
                outJ4[outBase4 + size_t(c)] = 0;
                outW4[outBase4 + size_t(c)] = 0.0f;
            }
        } else {
            outJ4[outBase4 + size_t(c)] = 0;
            outW4[outBase4 + size_t(c)] = 0.0f;
        }
    }
    // P0-4: Apply FP32 rounding residual to slot 0 (dominant weight >= 0.25f, never negative)
    outW4[outBase4 + 0u] += (1.0f - accum);
}

std::atomic<bool> gSkinCudaProcessExiting{false};

void registerSkinCudaExitHandler() noexcept {
    static const bool kRegistered = []() noexcept {
        std::atexit([]() noexcept {
            gSkinCudaProcessExiting.store(true, std::memory_order_relaxed);
        });
        return true;
    }();
    (void)kRegistered;
}

bool isValidDevicePtrOnDevice(const void* ptr, int expectedDev) noexcept {
    if (!ptr) return false;
    cudaPointerAttributes attr{};
    const cudaError_t e = cudaPointerGetAttributes(&attr, ptr);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return (attr.type == cudaMemoryTypeDevice) && (attr.device == expectedDev);
}

bool isContextResetError(cudaError_t e) noexcept {
    return e == cudaErrorInvalidDevicePointer ||
           e == cudaErrorInvalidResourceHandle ||
           e == cudaErrorContextIsDestroyed;
}

// P0-2: Per-call RAII non-blocking stream so no stale cudaStream_t is ever cached across cudaDeviceReset().
struct ScopedNonBlockingStream {
    cudaStream_t handle = nullptr;
    bool         synced = false;

    ScopedNonBlockingStream() = default;
    ScopedNonBlockingStream(const ScopedNonBlockingStream&) = delete;
    ScopedNonBlockingStream& operator=(const ScopedNonBlockingStream&) = delete;

    bool create(cudaError_t* outErr = nullptr) noexcept {
        if (outErr) *outErr = cudaSuccess;
        if (gSkinCudaProcessExiting.load(std::memory_order_relaxed)) {
            if (outErr) *outErr = cudaErrorCudartUnloading;
            return false;
        }
        const cudaError_t e = cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking);
        if (e != cudaSuccess) {
            handle = nullptr;
            if (outErr) *outErr = e;
            (void)cudaGetLastError();
            return false;
        }
        synced = false;
        return true;
    }

    ~ScopedNonBlockingStream() noexcept {
        if (handle != nullptr && !gSkinCudaProcessExiting.load(std::memory_order_relaxed)) {
            if (!synced) {
                (void)cudaStreamSynchronize(handle);
            }
            (void)cudaStreamDestroy(handle);
            (void)cudaGetLastError();
        }
        handle = nullptr;
    }
};

struct ThreadLocalSkinBuffers {
    int       deviceId  = -1;
    void*     dSentinel = nullptr;
    float*    dDst      = nullptr;
    size_t    capDst    = 0;
    float*    dSrc      = nullptr;
    size_t    capSrc    = 0;
    uint16_t* dSrcJ     = nullptr;
    size_t    capSrcJ   = 0;
    float*    dSrcW     = nullptr;
    size_t    capSrcW   = 0;
    uint16_t* dOutJ     = nullptr;
    size_t    capOutJ   = 0;
    float*    dOutW     = nullptr;
    size_t    capOutW   = 0;

    void resetPointersOnly() noexcept {
        dSentinel = nullptr;
        dDst = nullptr;  capDst  = 0;
        dSrc = nullptr;  capSrc  = 0;
        dSrcJ = nullptr; capSrcJ = 0;
        dSrcW = nullptr; capSrcW = 0;
        dOutJ = nullptr; capOutJ = 0;
        dOutW = nullptr; capOutW = 0;
        deviceId = -1;
    }

    bool allNonNullPointersValid(int expectedDev) const noexcept {
        if (dSentinel && !isValidDevicePtrOnDevice(dSentinel, expectedDev)) return false;
        if (dDst      && !isValidDevicePtrOnDevice(dDst,      expectedDev)) return false;
        if (dSrc      && !isValidDevicePtrOnDevice(dSrc,      expectedDev)) return false;
        if (dSrcJ     && !isValidDevicePtrOnDevice(dSrcJ,     expectedDev)) return false;
        if (dSrcW     && !isValidDevicePtrOnDevice(dSrcW,     expectedDev)) return false;
        if (dOutJ     && !isValidDevicePtrOnDevice(dOutJ,     expectedDev)) return false;
        if (dOutW     && !isValidDevicePtrOnDevice(dOutW,     expectedDev)) return false;
        return true;
    }

    void release(bool allowSetDevice) noexcept {
        if (gSkinCudaProcessExiting.load(std::memory_order_relaxed)) {
            resetPointersOnly();
            return;
        }
        const bool hasAny = (dSentinel != nullptr || dDst != nullptr || dSrc != nullptr ||
                             dSrcJ != nullptr || dSrcW != nullptr || dOutJ != nullptr || dOutW != nullptr);
        if (!hasAny) {
            resetPointersOnly();
            return;
        }
        int curDev = -1;
        const cudaError_t devErr = cudaGetDevice(&curDev);
        if (devErr == cudaErrorCudartUnloading || devErr != cudaSuccess) {
            resetPointersOnly();
            if (devErr != cudaErrorCudartUnloading) {
                (void)cudaGetLastError();
            }
            return;
        }
        bool canFree = (deviceId < 0 || curDev == deviceId);
        bool switched = false;
        if (!canFree && allowSetDevice) {
            if (cudaSetDevice(deviceId) == cudaSuccess) {
                switched = true;
                canFree = true;
            }
        }
        if (canFree) {
            const int activeDev = (deviceId >= 0) ? deviceId : curDev;
            // P0-2: Validate sentinel + ALL non-null pointers; if any pointer is stale (context reset),
            // skip all cudaFree calls and resetPointersOnly() immediately.
            if (allNonNullPointersValid(activeDev)) {
                if (dSentinel) (void)cudaFree(dSentinel);
                if (dDst)      (void)cudaFree(dDst);
                if (dSrc)      (void)cudaFree(dSrc);
                if (dSrcJ)     (void)cudaFree(dSrcJ);
                if (dSrcW)     (void)cudaFree(dSrcW);
                if (dOutJ)     (void)cudaFree(dOutJ);
                if (dOutW)     (void)cudaFree(dOutW);
            }
            if (switched) {
                (void)cudaSetDevice(curDev);
            }
        }
        (void)cudaGetLastError();
        resetPointersOnly();
    }

    ~ThreadLocalSkinBuffers() {
        // P2-7: Skip all CUDA driver calls during Windows ExitProcess / DLL teardown.
        if (gSkinCudaProcessExiting.load(std::memory_order_relaxed)) {
            resetPointersOnly();
            return;
        }
        release(/*allowSetDevice=*/false);
    }

    void bindAndValidateDevice(int curDev) noexcept {
        if (deviceId != curDev) {
            release(/*allowSetDevice=*/true);
            deviceId = curDev;
            return;
        }
        // Detect context reset (e.g. cudaDeviceReset()) invalidating sentinel or any cached device buffer.
        if (!allNonNullPointersValid(curDev)) {
            resetPointersOnly();
            deviceId = curDev;
            return;
        }
    }

    bool ensureSentinel(cudaError_t* outErr = nullptr) noexcept {
        if (outErr) *outErr = cudaSuccess;
        if (dSentinel != nullptr) return true;
        const cudaError_t e = cudaMalloc(&dSentinel, 16u);
        if (e != cudaSuccess) {
            dSentinel = nullptr;
            if (outErr) *outErr = e;
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }

    template <typename T>
    bool ensureBuffer(T*& ptr, size_t& capBytes, size_t needBytes, cudaError_t* outErr = nullptr) noexcept {
        if (outErr) *outErr = cudaSuccess;
        if (needBytes <= capBytes && ptr != nullptr) return true;
        if (ptr != nullptr) {
            if (deviceId >= 0 && isValidDevicePtrOnDevice(ptr, deviceId)) {
                (void)cudaFree(ptr);
            }
            ptr = nullptr;
            capBytes = 0;
        }
        const cudaError_t e = cudaMalloc(&ptr, needBytes);
        if (e != cudaSuccess) {
            ptr = nullptr;
            capBytes = 0;
            if (outErr) *outErr = e;
            (void)cudaGetLastError();
            return false;
        }
        capBytes = needBytes;
        return true;
    }
};

ThreadLocalSkinBuffers& getThreadLocalSkinBuffers() {
    registerSkinCudaExitHandler();
    static thread_local ThreadLocalSkinBuffers bufs;
    return bufs;
}

} // namespace detail_skin_cuda

using namespace detail_skin_cuda;

void releaseThreadLocalSkinBuffersCUDA() noexcept {
    if (gSkinCudaProcessExiting.load(std::memory_order_relaxed)) return;
    getThreadLocalSkinBuffers().release(/*allowSetDevice=*/true);
}

GpuReferenceSurfaceHandle* createGpuReferenceSurfaceCUDA(
    const float* srcPosMm, const uint16_t* srcJoints4, const float* srcWeights4, int nSrc, int numJoints)
{
    registerSkinCudaExitHandler();
    if (gSkinCudaProcessExiting.load(std::memory_order_relaxed)) return nullptr;
    if (!srcPosMm || !srcJoints4 || !srcWeights4 || nSrc <= 0 || numJoints <= 0) return nullptr;

    (void)cudaGetLastError();
    int devCount = 0;
    if (cudaGetDeviceCount(&devCount) != cudaSuccess || devCount <= 0) {
        (void)cudaGetLastError();
        return nullptr;
    }
    int curDev = 0;
    if (cudaGetDevice(&curDev) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }

    auto* h = new GpuReferenceSurfaceHandle();
    h->deviceId = curDev;
    h->nSrc = nSrc;
    h->numJoints = numJoints;

    const size_t szSrc  = size_t(nSrc) * 3u * sizeof(float);
    const size_t szSrcJ = size_t(nSrc) * 4u * sizeof(uint16_t);
    const size_t szSrcW = size_t(nSrc) * 4u * sizeof(float);

    bool ok = false;
    {
        ScopedNonBlockingStream uploadStream;
        ok = uploadStream.create();
        auto chk = [&](cudaError_t e) { if (e != cudaSuccess) ok = false; };
        if (ok) {
            chk(cudaMalloc(&h->dSrc, szSrc));
            chk(cudaMalloc(&h->dSrcJ, szSrcJ));
            chk(cudaMalloc(&h->dSrcW, szSrcW));
        }
        if (ok) {
            chk(cudaMemcpyAsync(h->dSrc, srcPosMm, szSrc, cudaMemcpyHostToDevice, uploadStream.handle));
            chk(cudaMemcpyAsync(h->dSrcJ, srcJoints4, szSrcJ, cudaMemcpyHostToDevice, uploadStream.handle));
            chk(cudaMemcpyAsync(h->dSrcW, srcWeights4, szSrcW, cudaMemcpyHostToDevice, uploadStream.handle));
            chk(cudaStreamSynchronize(uploadStream.handle));
            uploadStream.synced = true;
        }
    }
    if (!ok) {
        if (h->dSrc  && isValidDevicePtrOnDevice(h->dSrc,  curDev)) (void)cudaFree(h->dSrc);
        if (h->dSrcJ && isValidDevicePtrOnDevice(h->dSrcJ, curDev)) (void)cudaFree(h->dSrcJ);
        if (h->dSrcW && isValidDevicePtrOnDevice(h->dSrcW, curDev)) (void)cudaFree(h->dSrcW);
        delete h;
        (void)cudaGetLastError();
        return nullptr;
    }
    return h;
}

void destroyGpuReferenceSurfaceCUDA(GpuReferenceSurfaceHandle* handle) noexcept {
    if (!handle) return;
    if (!gSkinCudaProcessExiting.load(std::memory_order_relaxed)) {
        int curDev = -1;
        const cudaError_t devErr = cudaGetDevice(&curDev);
        if (handle->deviceId >= 0 && devErr == cudaSuccess) {
            bool switched = false;
            bool canFree = (curDev == handle->deviceId);
            if (!canFree && cudaSetDevice(handle->deviceId) == cudaSuccess) {
                switched = true;
                canFree = true;
            }
            if (canFree) {
                if (handle->dSrc  && isValidDevicePtrOnDevice(handle->dSrc,  handle->deviceId)) (void)cudaFree(handle->dSrc);
                if (handle->dSrcJ && isValidDevicePtrOnDevice(handle->dSrcJ, handle->deviceId)) (void)cudaFree(handle->dSrcJ);
                if (handle->dSrcW && isValidDevicePtrOnDevice(handle->dSrcW, handle->deviceId)) (void)cudaFree(handle->dSrcW);
                if (switched) (void)cudaSetDevice(curDev);
            }
            (void)cudaGetLastError();
        } else if (devErr != cudaSuccess && devErr != cudaErrorCudartUnloading) {
            (void)cudaGetLastError();
        }
    }
    delete handle;
}

bool transferWeightsWithGpuRefCUDA(
    const GpuReferenceSurfaceHandle* handle,
    const float* dstPosMm, int nDst,
    int kNearest, float sigmaMm,
    uint16_t* outJoints4, float* outWeights4)
{
    registerSkinCudaExitHandler();
    if (gSkinCudaProcessExiting.load(std::memory_order_relaxed)) return false;
    if (!handle || !handle->dSrc || !handle->dSrcJ || !handle->dSrcW) return false;
    if (!dstPosMm || !outJoints4 || !outWeights4 || nDst <= 0) return false;

    (void)cudaGetLastError();
    int curDev = -1;
    if (cudaGetDevice(&curDev) != cudaSuccess || curDev != handle->deviceId) {
        (void)cudaGetLastError();
        return false;
    }
    auto& bufs = getThreadLocalSkinBuffers();
    const size_t szDst  = size_t(nDst) * 3u * sizeof(float);
    const size_t szOutJ = size_t(nDst) * 4u * sizeof(uint16_t);
    const size_t szOutW = size_t(nDst) * 4u * sizeof(float);

    for (int attempt = 0; attempt < 2; ++attempt) {
        // Guard against stale handle pointers after cudaDeviceReset() (re-checked on retry)
        if (!isValidDevicePtrOnDevice(handle->dSrc, curDev) ||
            !isValidDevicePtrOnDevice(handle->dSrcJ, curDev) ||
            !isValidDevicePtrOnDevice(handle->dSrcW, curDev)) {
            return false;
        }
        bufs.bindAndValidateDevice(curDev);
        cudaError_t allocErr = cudaSuccess;
        if (!bufs.ensureSentinel(&allocErr) ||
            !bufs.ensureBuffer(bufs.dDst, bufs.capDst, szDst, &allocErr) ||
            !bufs.ensureBuffer(bufs.dOutJ, bufs.capOutJ, szOutJ, &allocErr) ||
            !bufs.ensureBuffer(bufs.dOutW, bufs.capOutW, szOutW, &allocErr)) {
            if (isContextResetError(allocErr) || !bufs.allNonNullPointersValid(curDev)) {
                bufs.resetPointersOnly();
                (void)cudaGetLastError();
                if (attempt == 0) continue;
                return false;
            }
            // P1-8: Do NOT leak valid buffers on OOM or non-reset allocation error
            bufs.release(/*allowSetDevice=*/false);
            (void)cudaGetLastError();
            return false;
        }

        cudaError_t firstErr = cudaSuccess;
        {
            ScopedNonBlockingStream stream;
            if (!stream.create(&firstErr)) {
                // Handled below
            } else {
                auto chk = [&](cudaError_t e) {
                    if (e != cudaSuccess && firstErr == cudaSuccess) firstErr = e;
                };

                (void)cudaGetLastError();
                chk(cudaMemcpyAsync(bufs.dDst, dstPosMm, szDst, cudaMemcpyHostToDevice, stream.handle));
                if (firstErr == cudaSuccess) {
                    const float sig = (sigmaMm > 2.0f) ? sigmaMm : 2.0f;
                    const float inv2Sig2 = 0.5f / (sig * sig);
                    const int block = kSkinTileSize;
                    const int grid = static_cast<int>((size_t(nDst) + size_t(block) - 1u) / size_t(block));
                    kTransferWeightsSurface<<<grid, block, 0, stream.handle>>>(
                        bufs.dDst, nDst,
                        handle->dSrc, handle->dSrcJ, handle->dSrcW, handle->nSrc,
                        kNearest, inv2Sig2, handle->numJoints,
                        bufs.dOutJ, bufs.dOutW);
                    chk(cudaGetLastError());
                }
                if (firstErr == cudaSuccess) {
                    chk(cudaMemcpyAsync(outJoints4, bufs.dOutJ, szOutJ, cudaMemcpyDeviceToHost, stream.handle));
                    chk(cudaMemcpyAsync(outWeights4, bufs.dOutW, szOutW, cudaMemcpyDeviceToHost, stream.handle));
                    chk(cudaStreamSynchronize(stream.handle));
                    stream.synced = true;
                }
            }
        }
        if (firstErr == cudaSuccess) {
            return true;
        }
        if (isContextResetError(firstErr) || !bufs.allNonNullPointersValid(curDev)) {
            bufs.resetPointersOnly();
            (void)cudaGetLastError();
            if (attempt == 0) continue;
            return false;
        }
        bufs.release(/*allowSetDevice=*/false);
        (void)cudaGetLastError();
        return false;
    }
    return false;
}

bool transferWeightsGpuCUDA(
    const float* dstPosMm, int nDst,
    const float* srcPosMm, const uint16_t* srcJoints4, const float* srcWeights4, int nSrc,
    int kNearest, float sigmaMm, int numJoints,
    uint16_t* outJoints4, float* outWeights4)
{
    registerSkinCudaExitHandler();
    if (gSkinCudaProcessExiting.load(std::memory_order_relaxed)) return false;
    if (!dstPosMm || !srcPosMm || !srcJoints4 || !srcWeights4 || !outJoints4 || !outWeights4) return false;
    if (nDst <= 0 || nSrc <= 0 || numJoints <= 0) return false;

    (void)cudaGetLastError();
    int devCount = 0;
    if (cudaGetDeviceCount(&devCount) != cudaSuccess || devCount <= 0) {
        (void)cudaGetLastError();
        return false;
    }
    int curDev = 0;
    if (cudaGetDevice(&curDev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }

    auto& bufs = getThreadLocalSkinBuffers();
    const size_t szDst  = size_t(nDst) * 3u * sizeof(float);
    const size_t szSrc  = size_t(nSrc) * 3u * sizeof(float);
    const size_t szSrcJ = size_t(nSrc) * 4u * sizeof(uint16_t);
    const size_t szSrcW = size_t(nSrc) * 4u * sizeof(float);
    const size_t szOutJ = size_t(nDst) * 4u * sizeof(uint16_t);
    const size_t szOutW = size_t(nDst) * 4u * sizeof(float);

    for (int attempt = 0; attempt < 2; ++attempt) {
        bufs.bindAndValidateDevice(curDev);
        cudaError_t allocErr = cudaSuccess;
        if (!bufs.ensureSentinel(&allocErr) ||
            !bufs.ensureBuffer(bufs.dDst, bufs.capDst, szDst, &allocErr) ||
            !bufs.ensureBuffer(bufs.dSrc, bufs.capSrc, szSrc, &allocErr) ||
            !bufs.ensureBuffer(bufs.dSrcJ, bufs.capSrcJ, szSrcJ, &allocErr) ||
            !bufs.ensureBuffer(bufs.dSrcW, bufs.capSrcW, szSrcW, &allocErr) ||
            !bufs.ensureBuffer(bufs.dOutJ, bufs.capOutJ, szOutJ, &allocErr) ||
            !bufs.ensureBuffer(bufs.dOutW, bufs.capOutW, szOutW, &allocErr)) {
            if (isContextResetError(allocErr) || !bufs.allNonNullPointersValid(curDev)) {
                bufs.resetPointersOnly();
                (void)cudaGetLastError();
                if (attempt == 0) continue;
                return false;
            }
            // P1-8: Do NOT leak valid buffers on OOM or non-reset allocation error
            bufs.release(/*allowSetDevice=*/false);
            (void)cudaGetLastError();
            return false;
        }

        cudaError_t firstErr = cudaSuccess;
        {
            ScopedNonBlockingStream stream;
            if (!stream.create(&firstErr)) {
                // Handled below
            } else {
                auto chk = [&](cudaError_t e) {
                    if (e != cudaSuccess && firstErr == cudaSuccess) firstErr = e;
                };

                (void)cudaGetLastError();
                chk(cudaMemcpyAsync(bufs.dDst, dstPosMm, szDst, cudaMemcpyHostToDevice, stream.handle));
                chk(cudaMemcpyAsync(bufs.dSrc, srcPosMm, szSrc, cudaMemcpyHostToDevice, stream.handle));
                chk(cudaMemcpyAsync(bufs.dSrcJ, srcJoints4, szSrcJ, cudaMemcpyHostToDevice, stream.handle));
                chk(cudaMemcpyAsync(bufs.dSrcW, srcWeights4, szSrcW, cudaMemcpyHostToDevice, stream.handle));
                if (firstErr == cudaSuccess) {
                    const float sig = (sigmaMm > 2.0f) ? sigmaMm : 2.0f;
                    const float inv2Sig2 = 0.5f / (sig * sig);
                    const int block = kSkinTileSize;
                    const int grid = static_cast<int>((size_t(nDst) + size_t(block) - 1u) / size_t(block));
                    kTransferWeightsSurface<<<grid, block, 0, stream.handle>>>(
                        bufs.dDst, nDst,
                        bufs.dSrc, bufs.dSrcJ, bufs.dSrcW, nSrc,
                        kNearest, inv2Sig2, numJoints,
                        bufs.dOutJ, bufs.dOutW);
                    chk(cudaGetLastError());
                }
                if (firstErr == cudaSuccess) {
                    chk(cudaMemcpyAsync(outJoints4, bufs.dOutJ, szOutJ, cudaMemcpyDeviceToHost, stream.handle));
                    chk(cudaMemcpyAsync(outWeights4, bufs.dOutW, szOutW, cudaMemcpyDeviceToHost, stream.handle));
                    chk(cudaStreamSynchronize(stream.handle));
                    stream.synced = true;
                }
            }
        }
        if (firstErr == cudaSuccess) {
            return true;
        }
        if (isContextResetError(firstErr) || !bufs.allNonNullPointersValid(curDev)) {
            bufs.resetPointersOnly();
            (void)cudaGetLastError();
            if (attempt == 0) continue;
            return false;
        }
        bufs.release(/*allowSetDevice=*/false);
        (void)cudaGetLastError();
        return false;
    }
    return false;
}

} // namespace avatar::skinning
