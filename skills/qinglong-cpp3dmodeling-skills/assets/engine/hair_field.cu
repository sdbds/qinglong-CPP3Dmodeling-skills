// =============================================================================
// hair_field.cu — CUDA GPU Solver for Hair Engine v2 (C++17 + CUDA)
//
// Implements GPU-accelerated numerical stages grounded in 2025-2026 graphics literature:
//   1. Hao et al. 2026 (arXiv:2608.13679 Sec 3.4):
//      - Stage I 6-channel Symmetric Direction Tensor Diffusion (Eq. 5) via Jacobi-PCG
//      - Stage III 3-channel Volumetric Orientation Diffusion (Eq. 6) via Jacobi-PCG
//   2. Mesh2Hair / Commercial Stylized Hair Lighting:
//      - Spatial Proxy Normal Transfer (L1 Macro Shell -> L2 Clumps & L3 Alpha Cards)
//      - Real 3D Inter-Layer / Scalp-Proximity Hair Spatial AO
//   3. 1024x1024 8-Slot Multi-Variant Painterly Hair Atlas Synthesizer (GPU)
// =============================================================================
#include "hair_field.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace avatar::hair_cuda {

namespace detail_hair_cuda {

std::atomic<bool> gHairCudaProcessExiting{false};

void registerHairCudaExitHandler() noexcept {
    static const bool kRegistered = []() noexcept {
        std::atexit([]() noexcept {
            gHairCudaProcessExiting.store(true, std::memory_order_relaxed);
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

// Per-call RAII non-blocking stream: avoids device-wide cudaDeviceSynchronize() stalls
// and never caches a cudaStream_t across cudaDeviceReset() or Windows ExitProcess teardown.
struct ScopedNonBlockingStream {
    cudaStream_t handle = nullptr;

    ScopedNonBlockingStream() = default;
    ScopedNonBlockingStream(const ScopedNonBlockingStream&) = delete;
    ScopedNonBlockingStream& operator=(const ScopedNonBlockingStream&) = delete;

    bool create(cudaError_t* outErr = nullptr) noexcept {
        if (outErr) *outErr = cudaSuccess;
        if (gHairCudaProcessExiting.load(std::memory_order_relaxed)) {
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
        return true;
    }

    bool sync(cudaError_t* outErr = nullptr) noexcept {
        if (outErr) *outErr = cudaSuccess;
        if (!handle) {
            if (outErr) *outErr = cudaErrorInvalidResourceHandle;
            return false;
        }
        const cudaError_t e = cudaStreamSynchronize(handle);
        if (e != cudaSuccess) {
            if (outErr) *outErr = e;
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }

    void reset() noexcept {
        if (handle != nullptr && !gHairCudaProcessExiting.load(std::memory_order_relaxed)) {
            (void)cudaStreamSynchronize(handle);
            (void)cudaStreamDestroy(handle);
            (void)cudaGetLastError();
        }
        handle = nullptr;
    }

    ~ScopedNonBlockingStream() noexcept {
        reset();
    }
};

template <typename T>
struct DevBuf {
    T*     ptr = nullptr;
    size_t cap = 0;

    DevBuf() = default;
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void resetPointersOnly() noexcept {
        ptr = nullptr;
        cap = 0;
    }

    bool isValidOn(int expectedDev) const noexcept {
        return (!ptr) || isValidDevicePtrOnDevice(ptr, expectedDev);
    }

    void reset(int expectedDev = -1) noexcept {
        if (ptr) {
            if (!gHairCudaProcessExiting.load(std::memory_order_relaxed)) {
                int devToCheck = expectedDev;
                if (devToCheck < 0) {
                    int curDev = -1;
                    if (cudaGetDevice(&curDev) == cudaSuccess && curDev >= 0) {
                        devToCheck = curDev;
                    } else {
                        (void)cudaGetLastError();
                    }
                }
                if (devToCheck >= 0 && isValidDevicePtrOnDevice(ptr, devToCheck)) {
                    (void)cudaFree(ptr);
                    (void)cudaGetLastError();
                }
            }
            ptr = nullptr;
            cap = 0;
        }
    }

    bool ensureCapacity(size_t n, int expectedDev = -1, cudaError_t* outErr = nullptr) noexcept {
        if (outErr) *outErr = cudaSuccess;
        if (n == 0) return true;
        if (n > (std::numeric_limits<size_t>::max)() / sizeof(T)) {
            if (outErr) *outErr = cudaErrorMemoryAllocation;
            return false;
        }
        // Shrink oversized (>32 MiB) cached allocations when demand drops below 25% to keep VRAM bounded.
        if (ptr && cap >= n) {
            if (cap * sizeof(T) > (size_t(32) << 20) && n * 4 < cap) {
                reset(expectedDev);
            } else {
                return true;
            }
        }
        reset(expectedDev);
        const cudaError_t e = cudaMalloc(&ptr, n * sizeof(T));
        if (e != cudaSuccess) {
            ptr = nullptr;
            cap = 0;
            if (outErr) *outErr = e;
            (void)cudaGetLastError();
            return false;
        }
        cap = n;
        return true;
    }

    bool uploadAsync(const T* host, size_t n, cudaStream_t stream, int expectedDev = -1, cudaError_t* outErr = nullptr) noexcept {
        if (outErr) *outErr = cudaSuccess;
        if (n == 0) return true;
        if (!ensureCapacity(n, expectedDev, outErr)) return false;
        const cudaError_t e = cudaMemcpyAsync(ptr, host, n * sizeof(T), cudaMemcpyHostToDevice, stream);
        if (e != cudaSuccess) {
            if (outErr) *outErr = e;
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }

    bool downloadAsync(T* host, size_t n, cudaStream_t stream, cudaError_t* outErr = nullptr) const noexcept {
        if (outErr) *outErr = cudaSuccess;
        if (n == 0) return true;
        if (!ptr || cap < n) {
            if (outErr) *outErr = cudaErrorInvalidValue;
            return false;
        }
        const cudaError_t e = cudaMemcpyAsync(host, ptr, n * sizeof(T), cudaMemcpyDeviceToHost, stream);
        if (e != cudaSuccess) {
            if (outErr) *outErr = e;
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }

    bool zeroAsync(size_t n, cudaStream_t stream, int expectedDev = -1, cudaError_t* outErr = nullptr) noexcept {
        if (outErr) *outErr = cudaSuccess;
        if (n == 0) return true;
        if (!ensureCapacity(n, expectedDev, outErr)) return false;
        const cudaError_t e = cudaMemsetAsync(ptr, 0, n * sizeof(T), stream);
        if (e != cudaSuccess) {
            if (outErr) *outErr = e;
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }
};

// Reusable thread-local CUDA workspace pool: eliminates repeated cudaMalloc/cudaFree churn
// across PCG stages, per-mesh normal/AO passes, and atlas bakes while surviving cudaDeviceReset()
// and Windows ExitProcess/TLS teardown safely.
struct HairCudaWorkspace {
    int deviceId = -1;
    DevBuf<unsigned char> dSentinel;

    struct PcgBufs {
        DevBuf<int>    dRowPtr, dColIdx, dStatus, dChanDone;
        DevBuf<float>  dColW, dAnchorW, dB, dOutF;
        DevBuf<double> dInvDiag, dX, dR, dZ, dP, dAp, dDots;

        bool hasAny() const noexcept {
            return dRowPtr.ptr || dColIdx.ptr || dStatus.ptr || dChanDone.ptr ||
                   dColW.ptr || dAnchorW.ptr || dB.ptr || dOutF.ptr ||
                   dInvDiag.ptr || dX.ptr || dR.ptr || dZ.ptr ||
                   dP.ptr || dAp.ptr || dDots.ptr;
        }

        bool allValid(int expectedDev) const noexcept {
            return dRowPtr.isValidOn(expectedDev) && dColIdx.isValidOn(expectedDev) &&
                   dStatus.isValidOn(expectedDev) && dChanDone.isValidOn(expectedDev) &&
                   dColW.isValidOn(expectedDev) &&
                   dAnchorW.isValidOn(expectedDev) && dB.isValidOn(expectedDev) &&
                   dOutF.isValidOn(expectedDev) && dInvDiag.isValidOn(expectedDev) &&
                   dX.isValidOn(expectedDev) && dR.isValidOn(expectedDev) &&
                   dZ.isValidOn(expectedDev) && dP.isValidOn(expectedDev) &&
                   dAp.isValidOn(expectedDev) && dDots.isValidOn(expectedDev);
        }

        void resetPointersOnly() noexcept {
            dRowPtr.resetPointersOnly(); dColIdx.resetPointersOnly();
            dStatus.resetPointersOnly(); dChanDone.resetPointersOnly();
            dColW.resetPointersOnly(); dAnchorW.resetPointersOnly(); dB.resetPointersOnly(); dOutF.resetPointersOnly();
            dInvDiag.resetPointersOnly(); dX.resetPointersOnly(); dR.resetPointersOnly(); dZ.resetPointersOnly();
            dP.resetPointersOnly(); dAp.resetPointersOnly(); dDots.resetPointersOnly();
        }

        void reset(int expectedDev = -1) noexcept {
            dRowPtr.reset(expectedDev); dColIdx.reset(expectedDev);
            dStatus.reset(expectedDev); dChanDone.reset(expectedDev);
            dColW.reset(expectedDev); dAnchorW.reset(expectedDev); dB.reset(expectedDev); dOutF.reset(expectedDev);
            dInvDiag.reset(expectedDev); dX.reset(expectedDev); dR.reset(expectedDev); dZ.reset(expectedDev);
            dP.reset(expectedDev); dAp.reset(expectedDev); dDots.reset(expectedDev);
        }
    } pcg;

    struct TransferBufs {
        DevBuf<float> dDstP, dDstN, dDstV, dPrxP, dPrxN, dOccP, dOutN, dOutAo;

        bool hasAny() const noexcept {
            return dDstP.ptr || dDstN.ptr || dDstV.ptr ||
                   dPrxP.ptr || dPrxN.ptr || dOccP.ptr ||
                   dOutN.ptr || dOutAo.ptr;
        }

        bool allValid(int expectedDev) const noexcept {
            return dDstP.isValidOn(expectedDev) && dDstN.isValidOn(expectedDev) &&
                   dDstV.isValidOn(expectedDev) && dPrxP.isValidOn(expectedDev) &&
                   dPrxN.isValidOn(expectedDev) && dOccP.isValidOn(expectedDev) &&
                   dOutN.isValidOn(expectedDev) && dOutAo.isValidOn(expectedDev);
        }

        void resetPointersOnly() noexcept {
            dDstP.resetPointersOnly(); dDstN.resetPointersOnly(); dDstV.resetPointersOnly();
            dPrxP.resetPointersOnly(); dPrxN.resetPointersOnly(); dOccP.resetPointersOnly();
            dOutN.resetPointersOnly(); dOutAo.resetPointersOnly();
        }

        void reset(int expectedDev = -1) noexcept {
            dDstP.reset(expectedDev); dDstN.reset(expectedDev); dDstV.reset(expectedDev);
            dPrxP.reset(expectedDev); dPrxN.reset(expectedDev); dOccP.reset(expectedDev);
            dOutN.reset(expectedDev); dOutAo.reset(expectedDev);
        }
    } transfer;

    struct AtlasBufs {
        DevBuf<std::uint8_t> dBase, dShade, dNorm, dOrm, dOutl;

        bool hasAny() const noexcept {
            return dBase.ptr || dShade.ptr || dNorm.ptr || dOrm.ptr || dOutl.ptr;
        }

        bool allValid(int expectedDev) const noexcept {
            return dBase.isValidOn(expectedDev) && dShade.isValidOn(expectedDev) &&
                   dNorm.isValidOn(expectedDev) && dOrm.isValidOn(expectedDev) &&
                   dOutl.isValidOn(expectedDev);
        }

        void resetPointersOnly() noexcept {
            dBase.resetPointersOnly(); dShade.resetPointersOnly(); dNorm.resetPointersOnly();
            dOrm.resetPointersOnly(); dOutl.resetPointersOnly();
        }

        void reset(int expectedDev = -1) noexcept {
            dBase.reset(expectedDev); dShade.reset(expectedDev); dNorm.reset(expectedDev);
            dOrm.reset(expectedDev); dOutl.reset(expectedDev);
        }
    } atlas;

    ~HairCudaWorkspace() {
        if (gHairCudaProcessExiting.load(std::memory_order_relaxed)) {
            resetPointersOnly();
            return;
        }
        release(/*allowSetDevice=*/true);
    }

    bool hasAny() const noexcept {
        return dSentinel.ptr != nullptr || pcg.hasAny() || transfer.hasAny() || atlas.hasAny();
    }

    bool allNonNullPointersValid(int expectedDev) const noexcept {
        return dSentinel.isValidOn(expectedDev) &&
               pcg.allValid(expectedDev) &&
               transfer.allValid(expectedDev) &&
               atlas.allValid(expectedDev);
    }

    void resetPointersOnly() noexcept {
        dSentinel.resetPointersOnly();
        pcg.resetPointersOnly();
        transfer.resetPointersOnly();
        atlas.resetPointersOnly();
        deviceId = -1;
    }

    void release(bool allowSetDevice) noexcept {
        if (gHairCudaProcessExiting.load(std::memory_order_relaxed)) {
            resetPointersOnly();
            return;
        }
        if (!hasAny()) {
            resetPointersOnly();
            return;
        }
        int curDev = -1;
        const cudaError_t devErr = cudaGetDevice(&curDev);
        if (devErr == cudaErrorCudartUnloading || devErr != cudaSuccess || curDev < 0) {
            resetPointersOnly();
            (void)cudaGetLastError();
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
            // Per-buffer validation inside DevBuf::reset(activeDev) guarantees one invalidated
            // pointer never prevents releasing all remaining live device allocations (P3-3).
            pcg.reset(activeDev);
            transfer.reset(activeDev);
            atlas.reset(activeDev);
            dSentinel.reset(activeDev);
            if (switched) {
                (void)cudaSetDevice(curDev);
            }
        }
        (void)cudaGetLastError();
        resetPointersOnly();
    }

    bool prepareDevice() noexcept {
        registerHairCudaExitHandler();
        if (gHairCudaProcessExiting.load(std::memory_order_relaxed)) {
            resetPointersOnly();
            return false;
        }
        int curDev = -1;
        if (cudaGetDevice(&curDev) != cudaSuccess || curDev < 0) {
            resetPointersOnly();
            (void)cudaGetLastError();
            return false;
        }
        if (deviceId != -1 && deviceId != curDev) {
            release(/*allowSetDevice=*/true);
        }
        // Detect cudaDeviceReset() invalidating sentinel or any cached device buffer on the same device:
        // drop dead handles without calling cudaFree, then allocate a fresh 16-byte sentinel.
        if (deviceId == curDev && !allNonNullPointersValid(curDev)) {
            resetPointersOnly();
        }
        deviceId = curDev;
        if (!dSentinel.ptr) {
            if (!dSentinel.ensureCapacity(16u, curDev)) {
                resetPointersOnly();
                (void)cudaGetLastError();
                return false;
            }
        }
        return true;
    }
};

inline HairCudaWorkspace& hairWorkspace() {
    registerHairCudaExitHandler();
    static thread_local HairCudaWorkspace ws;
    return ws;
}

inline bool hasCudaDevice() noexcept {
    if (gHairCudaProcessExiting.load(std::memory_order_relaxed)) return false;
    (void)cudaGetLastError();
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

inline bool cudaLaunchOk(cudaError_t* outErr = nullptr) noexcept {
    const cudaError_t e = cudaGetLastError();
    if (outErr) *outErr = e;
    return e == cudaSuccess;
}

// Clear any sticky CUDA error and reset cached workspace buffers before returning false
// so CPU fallback never poisons subsequent CUDA calls or downstream modules (e.g. clearance.cu).
inline bool failCuda(HairCudaWorkspace* ws = nullptr, cudaError_t err = cudaSuccess) noexcept {
    const cudaError_t sticky = cudaGetLastError();
    const cudaError_t effErr = (err != cudaSuccess) ? err : sticky;
    if (ws) {
        if (isContextResetError(effErr) || gHairCudaProcessExiting.load(std::memory_order_relaxed)) {
            ws->resetPointersOnly();
        } else {
            ws->release(/*allowSetDevice=*/true);
        }
    }
    (void)cudaGetLastError();
    return false;
}

// Device-side FP64 atomic addition (native on sm_60+, lock-free CAS fallback otherwise)
__device__ __forceinline__ double atomicAddDouble(double* address, double val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 600)
    return atomicAdd(address, val);
#else
    unsigned long long int* addressAsUll = reinterpret_cast<unsigned long long int*>(address);
    unsigned long long int old = *addressAsUll;
    unsigned long long int assumed;
    do {
        assumed = old;
        const double sum = val + __longlong_as_double(static_cast<long long int>(assumed));
        old = atomicCAS(
            addressAsUll,
            assumed,
            static_cast<unsigned long long int>(__double_as_longlong(sum))
        );
    } while (assumed != old);
    return __longlong_as_double(static_cast<long long int>(old));
#endif
}

__device__ __forceinline__ double warpSumDouble(double v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

// -----------------------------------------------------------------------------
// 1. GPU Multi-Channel CSR Laplacian + Diagonal Anchor Jacobi-PCG Kernels (FP64)
//    System: (L + diag(anchorW)) * X = diag(anchorW) * B   for C channels (C=3 or 6)
//    Warm-starts X0[i] = (anchorW[i] > 1) ? B[i] : 0 so R0 = B_rhs - A*X0 has O(1)
//    graph-Laplacian norm (eliminating premature it=0/7 exit & 1e6 cancellation!).
// -----------------------------------------------------------------------------
__global__ void kInitWarmX(
    int nNodes, int C,
    const int* __restrict__ rowPtr,
    const int* __restrict__ colIdx,
    const float* __restrict__ colW,
    const float* __restrict__ anchorW,
    const float* __restrict__ bIn,
    double* __restrict__ invDiag,
    double* __restrict__ xOut
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nNodes) return;
    int beg = rowPtr[i];
    int end = rowPtr[i + 1];
    double wSum = 0.0;
    for (int e = beg; e < end; ++e) {
        if (colIdx[e] != i) wSum += double(colW[e]);
    }
    double aw = double(anchorW[i]);
    double diag = wSum + aw;
    invDiag[i] = (diag > 1e-12) ? (1.0 / diag) : 1.0;

    int base = i * C;
    const bool warm = (aw > 1.0);
    for (int c = 0; c < C; ++c) {
        xOut[base + c] = warm ? double(bIn[base + c]) : 0.0;
    }
}

__global__ void kBuildWarmResidualAndDot(
    int nNodes, int C,
    const int* __restrict__ rowPtr,
    const int* __restrict__ colIdx,
    const float* __restrict__ colW,
    const float* __restrict__ anchorW,
    const float* __restrict__ bIn,
    const double* __restrict__ invDiag,
    const double* __restrict__ xIn,
    double* __restrict__ rOut,
    double* __restrict__ zOut,
    double* __restrict__ pOut,
    double* __restrict__ dDotRzOut,
    double* __restrict__ dDotR0Out
) {
    __shared__ double sWarpRz[8][6];
    __shared__ double sWarpR0[8][6];

    const int tid  = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int i    = int(blockIdx.x) * int(blockDim.x) + tid;

    double localRz[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double localR0[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    if (i < nNodes) {
        int beg = rowPtr[i];
        int end = rowPtr[i + 1];
        double aw = double(anchorW[i]);
        double id = invDiag[i];
        int base = i * C;

        double xi[6];
        double ri[6];
        for (int c = 0; c < C; ++c) {
            xi[c] = xIn[base + c];
            // Analytic cancellation: when aw > 1, xi[c] == bIn[base+c] so aw*(b - x) == 0 exactly!
            ri[c] = (aw > 1.0) ? 0.0 : (aw * (double(bIn[base + c]) - xi[c]));
        }
        for (int e = beg; e < end; ++e) {
            int j = colIdx[e];
            if (j == i) continue;
            double w = double(colW[e]);
            int jb = j * C;
            for (int c = 0; c < C; ++c) {
                ri[c] += w * (xIn[jb + c] - xi[c]);
            }
        }
        for (int c = 0; c < C; ++c) {
            rOut[base + c] = ri[c];
            double zv = id * ri[c];
            zOut[base + c] = zv;
            pOut[base + c] = zv;
            localRz[c] = ri[c] * zv;
            localR0[c] = ri[c] * ri[c];
        }
    }

    for (int c = 0; c < C; ++c) {
        double wrz = warpSumDouble(localRz[c]);
        double wr0 = warpSumDouble(localR0[c]);
        if (lane == 0) {
            sWarpRz[warp][c] = wrz;
            sWarpR0[warp][c] = wr0;
        }
    }
    __syncthreads();

    if (tid < C) {
        double sumRz = 0.0;
        double sumR0 = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sumRz += sWarpRz[w][tid];
            sumR0 += sWarpR0[w][tid];
        }
        if (sumRz != 0.0 || !isfinite(sumRz)) atomicAddDouble(&dDotRzOut[tid], sumRz);
        if (sumR0 != 0.0 || !isfinite(sumR0)) atomicAddDouble(&dDotR0Out[tid], sumR0);
    }
}

__global__ void kSpMvGraphAndDot(
    int nNodes, int C,
    const int* __restrict__ rowPtr,
    const int* __restrict__ colIdx,
    const float* __restrict__ colW,
    const float* __restrict__ anchorW,
    const double* __restrict__ pIn,
    double* __restrict__ apOut,
    double* __restrict__ dDotPApOut
) {
    __shared__ double sWarpPAp[8][6];

    const int tid  = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int i    = int(blockIdx.x) * int(blockDim.x) + tid;

    double localPAp[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    if (i < nNodes) {
        int beg = rowPtr[i];
        int end = rowPtr[i + 1];
        double aw = double(anchorW[i]);
        int base = i * C;

        double acc[6];
        double pi[6];
        for (int c = 0; c < C; ++c) {
            pi[c] = pIn[base + c];
            acc[c] = aw * pi[c];
        }
        for (int e = beg; e < end; ++e) {
            int j = colIdx[e];
            if (j == i) continue;
            double w = double(colW[e]);
            int jb = j * C;
            for (int c = 0; c < C; ++c) {
                acc[c] += w * (pi[c] - pIn[jb + c]);
            }
        }
        for (int c = 0; c < C; ++c) {
            apOut[base + c] = acc[c];
            localPAp[c] = pi[c] * acc[c];
        }
    }

    for (int c = 0; c < C; ++c) {
        double wp = warpSumDouble(localPAp[c]);
        if (lane == 0) sWarpPAp[warp][c] = wp;
    }
    __syncthreads();

    if (tid < C) {
        double sumPAp = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sumPAp += sWarpPAp[w][tid];
        if (sumPAp != 0.0 || !isfinite(sumPAp)) atomicAddDouble(&dDotPApOut[tid], sumPAp);
    }
}

__global__ void kPcgUpdateXAndR(
    int nNodes, int C,
    int canFreeze,
    double rtol2,
    const double* __restrict__ invDiag,
    const double* __restrict__ pIn,
    const double* __restrict__ apIn,
    const double* __restrict__ dDotRzCur,
    const double* __restrict__ dDotPAp,
    const double* __restrict__ dDotR2Prev,
    const double* __restrict__ dDotR0,
    const double* __restrict__ dDotRz0,
    const int* __restrict__ dChanDone,
    double* __restrict__ xIO,
    double* __restrict__ rIO,
    double* __restrict__ zOut,
    double* __restrict__ dDotRzNewOut,
    double* __restrict__ dDotR2Out,
    int* __restrict__ dStatus
) {
    __shared__ double sWarpRzNew[8][6];
    __shared__ double sWarpR2[8][6];

    const int tid  = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int i    = int(blockIdx.x) * int(blockDim.x) + tid;

    bool   chanFrozen[6] = {false, false, false, false, false, false};
    double alpha[6]      = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double localRzNew[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double localR2[6]    = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    for (int c = 0; c < C; ++c) {
        if (dChanDone && dChanDone[c] != 0) {
            chanFrozen[c] = true;
            alpha[c] = 0.0;
            continue;
        }
        const double rz     = dDotRzCur[c];
        const double pAp    = dDotPAp[c];
        const double r2Prev = dDotR2Prev[c];
        if (!isfinite(rz) || !isfinite(pAp) || !isfinite(r2Prev)) {
            if (blockIdx.x == 0 && tid == 0 && dStatus) atomicOr(dStatus, 1);
            alpha[c] = 0.0;
            continue;
        }
        const double r0c    = dDotR0[c];
        const double rz0c   = dDotRz0[c];
        const double tol2c  = rtol2 * fmax(1e-6 / double(C), r0c);
        const double rzTolc = rtol2 * fmax(1e-12 / double(C), rz0c);
        if ((rz <= 1e-30 && r2Prev <= tol2c) ||
            (canFreeze != 0 && r2Prev <= tol2c && rz <= rzTolc)) {
            chanFrozen[c] = true;
            alpha[c] = 0.0;
            continue;
        }
        if (rz > 1e-30 && pAp > 1e-30) {
            const double a = rz / pAp;
            if (!isfinite(a)) {
                if (blockIdx.x == 0 && tid == 0 && dStatus) atomicOr(dStatus, 1);
                alpha[c] = 0.0;
            } else {
                alpha[c] = a;
            }
        } else {
            alpha[c] = 0.0;
        }
    }

    if (i < nNodes) {
        double id = invDiag[i];
        int base = i * C;
        for (int c = 0; c < C; ++c) {
            if (chanFrozen[c]) {
                const double rv = rIO[base + c];
                const double zv = id * rv;
                localRzNew[c] = rv * zv;
                localR2[c]    = rv * rv;
                continue;
            }
            const double a = alpha[c];
            if (a != 0.0) {
                xIO[base + c] += a * pIn[base + c];
                rIO[base + c] -= a * apIn[base + c];
            }
            const double rv = rIO[base + c];
            const double zv = id * rv;
            zOut[base + c] = zv;
            localRzNew[c] = rv * zv;
            localR2[c]    = rv * rv;
        }
    }

    for (int c = 0; c < C; ++c) {
        double wrz = warpSumDouble(localRzNew[c]);
        double wr2 = warpSumDouble(localR2[c]);
        if (lane == 0) {
            sWarpRzNew[warp][c] = wrz;
            sWarpR2[warp][c]    = wr2;
        }
    }
    __syncthreads();

    if (tid < C) {
        double sumRzNew = 0.0;
        double sumR2    = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sumRzNew += sWarpRzNew[w][tid];
            sumR2    += sWarpR2[w][tid];
        }
        if (sumRzNew != 0.0 || !isfinite(sumRzNew)) atomicAddDouble(&dDotRzNewOut[tid], sumRzNew);
        if (sumR2 != 0.0 || !isfinite(sumR2))       atomicAddDouble(&dDotR2Out[tid], sumR2);
    }
}

__global__ void kPcgUpdateP(
    int nNodes, int C,
    int canFreeze,
    double rtol2,
    const double* __restrict__ zIn,
    const double* __restrict__ dDotRzCur,
    const double* __restrict__ dDotRzNew,
    const double* __restrict__ dDotPAp,
    const double* __restrict__ dDotR2,
    const double* __restrict__ dDotR0,
    const double* __restrict__ dDotRz0,
    double* __restrict__ pIO,
    const int* __restrict__ dChanDoneCur,
    int* __restrict__ dChanDoneNxt,
    int* __restrict__ dStatus
) {
    int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= nNodes) return;
    int base = i * C;
    for (int c = 0; c < C; ++c) {
        if (dChanDoneCur && dChanDoneCur[c] != 0) {
            if (i == 0 && dChanDoneNxt) dChanDoneNxt[c] = 1;
            continue;
        }
        const double rzOld = dDotRzCur[c];
        const double rzNew = dDotRzNew[c];
        const double pAp   = dDotPAp[c];
        const double r2    = dDotR2[c];
        if (!isfinite(rzOld) || !isfinite(rzNew) || !isfinite(pAp) || !isfinite(r2)) {
            if (i == 0 && dStatus) atomicOr(dStatus, 1);
            if (i == 0 && dChanDoneNxt) dChanDoneNxt[c] = 0;
            pIO[base + c] = zIn[base + c];
            continue;
        }
        const double r0c    = dDotR0[c];
        const double rz0c   = dDotRz0[c];
        const double tol2c  = rtol2 * fmax(1e-6 / double(C), r0c);
        const double rzTolc = rtol2 * fmax(1e-12 / double(C), rz0c);
        if ((rzNew <= 1e-30 && r2 <= tol2c) ||
            (canFreeze != 0 && r2 <= tol2c && rzNew <= rzTolc)) {
            if (i == 0 && dChanDoneNxt) dChanDoneNxt[c] = 1;
            continue;
        }
        if (i == 0 && dChanDoneNxt) dChanDoneNxt[c] = 0;

        double beta = 0.0;
        if (pAp > 1e-30 && rzOld > 1e-30 && rzNew > 1e-30 && (rzNew <= 1e12 * rzOld)) {
            const double b = rzNew / rzOld;
            if (isfinite(b)) {
                beta = b;
            }
        }
        pIO[base + c] = (beta != 0.0) ? (zIn[base + c] + beta * pIO[base + c]) : zIn[base + c];
    }
}

// Single-block fused FP64 Jacobi-PCG for graphs with nNodes <= 2048 (zero per-iteration host syncs!)
// Solves each channel independently with per-channel alpha/beta, convergence freeze, and stall reset.
__global__ void kSolvePcgSingleBlock(
    int nNodes, int C, int itCap, double rtol2, bool normalize3,
    const int* __restrict__ rowPtr,
    const int* __restrict__ colIdx,
    const float* __restrict__ colW,
    const float* __restrict__ anchorW,
    const float* __restrict__ bIn,
    double* __restrict__ invDiag,
    double* __restrict__ xBuf,
    double* __restrict__ rBuf,
    double* __restrict__ zBuf,
    double* __restrict__ pBuf,
    double* __restrict__ apBuf,
    float* __restrict__ outF,
    int* __restrict__ dStatus
) {
    __shared__ double sWarpA[8][6];
    __shared__ double sWarpB[8][6];
    __shared__ double sAlpha[6];
    __shared__ double sBeta[6];
    __shared__ double sPAp[6];
    __shared__ double sRzOld[6];
    __shared__ double sTol2[6];
    __shared__ double sRzTol[6];
    __shared__ double sTotalTol2;
    __shared__ double sTotalRzTol;
    __shared__ int    sChanDone[6];
    __shared__ int    sAllDone;
    __shared__ int    sStalledIters;

    const int tid    = threadIdx.x;
    const int bdim   = blockDim.x;
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int nTotal = nNodes * C;

    // 1. Warm-start X0 & build diagonal preconditioner (skip self-loops)
    for (int i = tid; i < nNodes; i += bdim) {
        int beg = rowPtr[i];
        int end = rowPtr[i + 1];
        double wSum = 0.0;
        for (int e = beg; e < end; ++e) {
            if (colIdx[e] != i) wSum += double(colW[e]);
        }
        double aw = double(anchorW[i]);
        double diag = wSum + aw;
        invDiag[i] = (diag > 1e-12) ? (1.0 / diag) : 1.0;
        int base = i * C;
        const bool warm = (aw > 1.0);
        for (int c = 0; c < C; ++c) {
            xBuf[base + c] = warm ? double(bIn[base + c]) : 0.0;
        }
    }
    __syncthreads();

    // 2. Compute R0 = B_rhs - A * X0, Z0 = M^-1 R0, P0 = Z0, plus per-channel rz0 & r0Norm2
    double localRz[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double localR2[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int i = tid; i < nNodes; i += bdim) {
        int beg = rowPtr[i];
        int end = rowPtr[i + 1];
        double aw = double(anchorW[i]);
        double id = invDiag[i];
        int base = i * C;
        double xi[6], ri[6];
        for (int c = 0; c < C; ++c) {
            xi[c] = xBuf[base + c];
            ri[c] = (aw > 1.0) ? 0.0 : (aw * (double(bIn[base + c]) - xi[c]));
        }
        for (int e = beg; e < end; ++e) {
            int j = colIdx[e];
            if (j == i) continue;
            double w = double(colW[e]);
            int jb = j * C;
            for (int c = 0; c < C; ++c) ri[c] += w * (xBuf[jb + c] - xi[c]);
        }
        for (int c = 0; c < C; ++c) {
            rBuf[base + c] = ri[c];
            double zv = id * ri[c];
            zBuf[base + c] = zv;
            pBuf[base + c] = zv;
            localRz[c] += ri[c] * zv;
            localR2[c] += ri[c] * ri[c];
        }
    }
    for (int c = 0; c < C; ++c) {
        double wrz = warpSumDouble(localRz[c]);
        double wr2 = warpSumDouble(localR2[c]);
        if (lane == 0) {
            sWarpA[warp][c] = wrz;
            sWarpB[warp][c] = wr2;
        }
    }
    __syncthreads();
    if (tid == 0) {
        double rzOldSum = 0.0;
        double r0Norm2  = 0.0;
        bool anyActive  = false;
        bool anyBad     = false;
        for (int c = 0; c < C; ++c) {
            double rz0 = 0.0, r0 = 0.0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                rz0 += sWarpA[w][c];
                r0  += sWarpB[w][c];
            }
            if (!isfinite(rz0) || !isfinite(r0)) {
                atomicOr(dStatus, 1);
                anyBad = true;
                sRzOld[c]    = 0.0;
                sTol2[c]     = 0.0;
                sRzTol[c]    = 0.0;
                sChanDone[c] = 1;
                continue;
            }
            rzOldSum += rz0;
            r0Norm2  += r0;
            sRzOld[c] = rz0;
            sTol2[c]  = rtol2 * fmax(1e-6 / double(C), r0);
            sRzTol[c] = rtol2 * fmax(1e-12 / double(C), rz0);
            const int done0 = (rz0 <= 1e-30 || r0 <= sTol2[c]) ? 1 : 0;
            sChanDone[c] = done0;
            if (!done0) anyActive = true;
        }
        sTotalTol2    = rtol2 * fmax(1e-6, r0Norm2);
        sTotalRzTol   = rtol2 * fmax(1e-12, rzOldSum);
        sStalledIters = 0;
        sAllDone      = (anyBad || !anyActive || rzOldSum <= 1e-30 || r0Norm2 <= sTotalTol2) ? 1 : 0;
    }
    __syncthreads();

    const int minIter = (itCap < 8) ? itCap : 8;
    for (int it = 0; it < itCap && !sAllDone; ++it) {
        int activeChan[6];
        for (int c = 0; c < C; ++c) activeChan[c] = (sChanDone[c] == 0) ? 1 : 0;

        // SpMV: ap = A * p and per-channel pAp = dot(p, ap)
        double localPAp[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (int i = tid; i < nNodes; i += bdim) {
            int beg = rowPtr[i];
            int end = rowPtr[i + 1];
            double aw = double(anchorW[i]);
            int base = i * C;
            double acc[6], pi[6];
            for (int c = 0; c < C; ++c) {
                if (!activeChan[c]) continue;
                pi[c] = pBuf[base + c];
                acc[c] = aw * pi[c];
            }
            for (int e = beg; e < end; ++e) {
                int j = colIdx[e];
                if (j == i) continue;
                double w = double(colW[e]);
                int jb = j * C;
                for (int c = 0; c < C; ++c) {
                    if (!activeChan[c]) continue;
                    acc[c] += w * (pi[c] - pBuf[jb + c]);
                }
            }
            for (int c = 0; c < C; ++c) {
                if (!activeChan[c]) continue;
                apBuf[base + c] = acc[c];
                localPAp[c] += pi[c] * acc[c];
            }
        }
        for (int c = 0; c < C; ++c) {
            double wp = warpSumDouble(localPAp[c]);
            if (lane == 0) sWarpA[warp][c] = wp;
        }
        __syncthreads();
        if (tid == 0) {
            bool anyBad = false;
            for (int c = 0; c < C; ++c) {
                if (sChanDone[c] != 0) {
                    sPAp[c]   = 0.0;
                    sAlpha[c] = 0.0;
                    continue;
                }
                double pAp = 0.0;
                #pragma unroll
                for (int w = 0; w < 8; ++w) pAp += sWarpA[w][c];
                sPAp[c] = pAp;
                if (!isfinite(pAp)) {
                    atomicOr(dStatus, 1);
                    anyBad = true;
                    sAlpha[c] = 0.0;
                } else if (sRzOld[c] > 1e-30 && pAp > 1e-30) {
                    double a = sRzOld[c] / pAp;
                    if (!isfinite(a)) {
                        atomicOr(dStatus, 1);
                        anyBad = true;
                        sAlpha[c] = 0.0;
                    } else {
                        sAlpha[c] = a;
                    }
                } else {
                    sAlpha[c] = 0.0;
                }
            }
            if (anyBad) sAllDone = 1;
        }
        __syncthreads();
        if (sAllDone) break;

        // Update x, r, z and accumulate per-channel rzNew & rNorm2
        double alpha[6];
        for (int c = 0; c < C; ++c) alpha[c] = sAlpha[c];
        double lRzNew[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        double lR2[6]    = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (int i = tid; i < nNodes; i += bdim) {
            double id = invDiag[i];
            int base = i * C;
            for (int c = 0; c < C; ++c) {
                if (!activeChan[c]) {
                    const double rv = rBuf[base + c];
                    const double zv = id * rv;
                    lRzNew[c] += rv * zv;
                    lR2[c]    += rv * rv;
                    continue;
                }
                const double a = alpha[c];
                if (a != 0.0) {
                    xBuf[base + c] += a * pBuf[base + c];
                    rBuf[base + c] -= a * apBuf[base + c];
                }
                const double rv = rBuf[base + c];
                const double zv = id * rv;
                zBuf[base + c] = zv;
                lRzNew[c] += rv * zv;
                lR2[c]    += rv * rv;
            }
        }
        for (int c = 0; c < C; ++c) {
            double wrz = warpSumDouble(lRzNew[c]);
            double wr2 = warpSumDouble(lR2[c]);
            if (lane == 0) {
                sWarpA[warp][c] = wrz;
                sWarpB[warp][c] = wr2;
            }
        }
        __syncthreads();
        if (tid == 0) {
            const bool canFreeze = (it + 1 >= minIter);
            double rzNewSum = 0.0;
            double r2Sum    = 0.0;
            bool anyActive        = false;
            bool anyActivePosCurv = false;
            bool anyBad           = false;
            for (int c = 0; c < C; ++c) {
                double rzNew = 0.0, r2 = 0.0;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    rzNew += sWarpA[w][c];
                    r2    += sWarpB[w][c];
                }
                if (!isfinite(rzNew) || !isfinite(r2)) {
                    atomicOr(dStatus, 1);
                    anyBad   = true;
                    sBeta[c] = 0.0;
                    continue;
                }
                rzNewSum += rzNew;
                r2Sum    += r2;
                if (sChanDone[c] != 0) {
                    sBeta[c] = 0.0;
                    continue;
                }
                if ((rzNew <= 1e-30 && r2 <= sTol2[c]) ||
                    (canFreeze && r2 <= sTol2[c] && rzNew <= sRzTol[c]) ||
                    !(rzNew > 1e-30)) {
                    sChanDone[c] = 1;
                    sBeta[c]     = 0.0;
                    sRzOld[c]    = rzNew;
                    continue;
                }
                anyActive = true;
                const double pAp = sPAp[c];
                if (pAp > 1e-30) anyActivePosCurv = true;
                double beta = 0.0;
                const double rzOld = sRzOld[c];
                if (pAp > 1e-30 && rzOld > 1e-30 && rzNew > 1e-30 && (rzNew <= 1e12 * rzOld)) {
                    const double b = rzNew / rzOld;
                    if (isfinite(b)) {
                        beta = b;
                    }
                }
                sBeta[c]  = beta;
                sRzOld[c] = rzNew;
            }
            if (anyBad || !anyActive) {
                sAllDone = 1;
            } else if (canFreeze && r2Sum <= sTotalTol2 && rzNewSum <= sTotalRzTol) {
                sAllDone = 1;
            } else if (!anyActivePosCurv) {
                if (++sStalledIters >= 2) sAllDone = 1;
            } else {
                sStalledIters = 0;
            }
        }
        __syncthreads();
        if (sAllDone) break;

        double beta[6];
        for (int c = 0; c < C; ++c) {
            activeChan[c] = (sChanDone[c] == 0) ? 1 : 0;
            beta[c] = sBeta[c];
        }
        for (int i = tid; i < nNodes; i += bdim) {
            int base = i * C;
            for (int c = 0; c < C; ++c) {
                if (!activeChan[c]) continue;
                const double b = beta[c];
                pBuf[base + c] = (b != 0.0) ? (zBuf[base + c] + b * pBuf[base + c]) : zBuf[base + c];
            }
        }
        __syncthreads();
    }

    // Export float output (optionally unit-normalized for C == 3), flagging any non-finite entry
    if (normalize3 && C == 3) {
        for (int i = tid; i < nNodes; i += bdim) {
            int b = i * 3;
            double x = xBuf[b + 0], y = xBuf[b + 1], z = xBuf[b + 2];
            if (!isfinite(x) || !isfinite(y) || !isfinite(z)) {
                atomicOr(dStatus, 1);
                outF[b + 0] = 0.0f;
                outF[b + 1] = -1.0f;
                outF[b + 2] = 0.0f;
            } else {
                double len = sqrt(x * x + y * y + z * z);
                if (!isfinite(len)) {
                    atomicOr(dStatus, 1);
                    outF[b + 0] = 0.0f;
                    outF[b + 1] = -1.0f;
                    outF[b + 2] = 0.0f;
                } else if (len > 1e-8) {
                    double inv = 1.0 / len;
                    float fx = float(x * inv), fy = float(y * inv), fz = float(z * inv);
                    if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz)) {
                        atomicOr(dStatus, 1);
                        outF[b + 0] = 0.0f;
                        outF[b + 1] = -1.0f;
                        outF[b + 2] = 0.0f;
                    } else {
                        outF[b + 0] = fx;
                        outF[b + 1] = fy;
                        outF[b + 2] = fz;
                    }
                } else {
                    outF[b + 0] = 0.0f;
                    outF[b + 1] = -1.0f;
                    outF[b + 2] = 0.0f;
                }
            }
        }
    } else {
        for (int idx = tid; idx < nTotal; idx += bdim) {
            double xv = xBuf[idx];
            float fv = float(xv);
            if (!isfinite(xv) || !isfinite(fv)) {
                atomicOr(dStatus, 1);
                outF[idx] = 0.0f;
            } else {
                outF[idx] = fv;
            }
        }
    }
}

__global__ void kExportDoubleToFloat(
    int nNodes, int C, bool normalize3,
    const double* __restrict__ xIn,
    float* __restrict__ outF,
    int* __restrict__ dStatus
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nNodes) return;
    const float qnan = __int_as_float(0x7fc00000);
    if (normalize3 && C == 3) {
        int b = i * 3;
        double x = xIn[b + 0], y = xIn[b + 1], z = xIn[b + 2];
        if (!isfinite(x) || !isfinite(y) || !isfinite(z)) {
            if (dStatus) atomicOr(dStatus, 1);
            outF[b + 0] = qnan;
            outF[b + 1] = qnan;
            outF[b + 2] = qnan;
            return;
        }
        double len = sqrt(x * x + y * y + z * z);
        if (!isfinite(len)) {
            if (dStatus) atomicOr(dStatus, 1);
            outF[b + 0] = qnan;
            outF[b + 1] = qnan;
            outF[b + 2] = qnan;
        } else if (len > 1e-8) {
            double inv = 1.0 / len;
            float fx = float(x * inv), fy = float(y * inv), fz = float(z * inv);
            if (!isfinite(fx) || !isfinite(fy) || !isfinite(fz)) {
                if (dStatus) atomicOr(dStatus, 1);
                outF[b + 0] = qnan;
                outF[b + 1] = qnan;
                outF[b + 2] = qnan;
            } else {
                outF[b + 0] = fx;
                outF[b + 1] = fy;
                outF[b + 2] = fz;
            }
        } else {
            outF[b + 0] = 0.0f;
            outF[b + 1] = -1.0f;
            outF[b + 2] = 0.0f;
        }
    } else {
        int b = i * C;
        for (int c = 0; c < C; ++c) {
            double xv = xIn[b + c];
            float fv = float(xv);
            if (!isfinite(xv) || !isfinite(fv)) {
                if (dStatus) atomicOr(dStatus, 1);
                outF[b + c] = qnan;
            } else {
                outF[b + c] = fv;
            }
        }
    }
}

bool solveMultiChannelPcgGPU(
    const GpuCsrGraph&        g,
    int                       C,
    const std::vector<float>& bIn,
    const std::vector<float>& anchorWeights,
    std::vector<float>&       outX,
    int                       maxIter,
    float                     rtol,
    bool                      normalize3
) {
    registerHairCudaExitHandler();
    if (gHairCudaProcessExiting.load(std::memory_order_relaxed)) return false;

    const int n = g.nNodes;
    if (n <= 0 || C <= 0 || C > 6) return false;
    if (!std::isfinite(rtol) || rtol < 0.0f) return false;
    if (size_t(n) > size_t(INT_MAX - 255) / size_t(C)) return false;
    if (g.rowPtr.size() != size_t(n) + 1 || g.rowPtr.size() > size_t(INT_MAX)) return false;
    if (g.colIdx.size() != g.colWeight.size() || g.colIdx.size() > size_t(INT_MAX)) return false;
    if (g.rowPtr.front() != 0 || g.rowPtr.back() < 0 || size_t(g.rowPtr.back()) != g.colIdx.size()) return false;
    for (int i = 0; i < n; ++i) {
        if (g.rowPtr[size_t(i)] > g.rowPtr[size_t(i + 1)]) return false;
    }
    for (size_t e = 0; e < g.colIdx.size(); ++e) {
        const int j = g.colIdx[e];
        if (j < 0 || j >= n) return false;
        if (!std::isfinite(g.colWeight[e]) || g.colWeight[e] < 0.0f) return false;
    }
    const int nTotal = n * C;
    if (bIn.size() != size_t(nTotal)) return false;
    if (anchorWeights.size() != size_t(n)) return false;
    for (float aw : anchorWeights) {
        if (!std::isfinite(aw) || aw < 0.0f) return false;
    }
    for (float bv : bIn) {
        if (!std::isfinite(bv)) return false;
    }
    if (!hasCudaDevice()) return false;

    const int itCap = std::clamp(maxIter, 1, 4000);
    const double rtol2 = double(rtol) * double(rtol);

    HairCudaWorkspace& ws = hairWorkspace();
    if (!ws.prepareDevice()) return failCuda(&ws);
    const int devId = ws.deviceId;

    ScopedNonBlockingStream stream;
    cudaError_t err = cudaSuccess;
    auto fail = [&](cudaError_t e = cudaSuccess) noexcept {
        const cudaError_t sticky = cudaGetLastError();
        const cudaError_t effErr = (e != cudaSuccess) ? e : sticky;
        stream.reset();
        return failCuda(&ws, effErr);
    };
    if (!stream.create(&err)) return fail(err);

    auto& dRowPtr  = ws.pcg.dRowPtr;
    auto& dColIdx  = ws.pcg.dColIdx;
    auto& dStatus  = ws.pcg.dStatus;
    auto& dColW    = ws.pcg.dColW;
    auto& dAnchorW = ws.pcg.dAnchorW;
    auto& dB       = ws.pcg.dB;
    auto& dOutF    = ws.pcg.dOutF;
    auto& dInvDiag = ws.pcg.dInvDiag;
    auto& dX       = ws.pcg.dX;
    auto& dR       = ws.pcg.dR;
    auto& dZ       = ws.pcg.dZ;
    auto& dP       = ws.pcg.dP;
    auto& dAp      = ws.pcg.dAp;
    auto& dDots    = ws.pcg.dDots;

    if (!dRowPtr.uploadAsync(g.rowPtr.data(), g.rowPtr.size(), stream.handle, devId, &err)) return fail(err);
    if (!g.colIdx.empty()) {
        if (!dColIdx.uploadAsync(g.colIdx.data(), g.colIdx.size(), stream.handle, devId, &err)) return fail(err);
        if (!dColW.uploadAsync(g.colWeight.data(), g.colWeight.size(), stream.handle, devId, &err)) return fail(err);
    } else {
        if (!dColIdx.zeroAsync(1, stream.handle, devId, &err) ||
            !dColW.zeroAsync(1, stream.handle, devId, &err)) {
            return fail(err);
        }
    }
    if (!dAnchorW.uploadAsync(anchorWeights.data(), anchorWeights.size(), stream.handle, devId, &err)) return fail(err);
    if (!dB.uploadAsync(bIn.data(), bIn.size(), stream.handle, devId, &err)) return fail(err);
    if (!dOutF.ensureCapacity(size_t(nTotal), devId, &err) ||
        !dInvDiag.ensureCapacity(size_t(n), devId, &err) ||
        !dX.ensureCapacity(size_t(nTotal), devId, &err) ||
        !dR.ensureCapacity(size_t(nTotal), devId, &err) ||
        !dZ.ensureCapacity(size_t(nTotal), devId, &err) ||
        !dP.ensureCapacity(size_t(nTotal), devId, &err) ||
        !dAp.ensureCapacity(size_t(nTotal), devId, &err) ||
        !dStatus.zeroAsync(1, stream.handle, devId, &err)) {
        return fail(err);
    }

    if (n <= 2048) {
        // Fast single-block FP64 solver: zero host-device syncs across all PCG iterations!
        kSolvePcgSingleBlock<<<1, 256, 0, stream.handle>>>(
            n, C, itCap, rtol2, normalize3,
            dRowPtr.ptr, dColIdx.ptr, dColW.ptr, dAnchorW.ptr, dB.ptr,
            dInvDiag.ptr, dX.ptr, dR.ptr, dZ.ptr, dP.ptr, dAp.ptr, dOutF.ptr, dStatus.ptr
        );
        if (!cudaLaunchOk(&err)) return fail(err);
        int hStatus = 0;
        std::vector<float> tmpOut(static_cast<size_t>(nTotal));
        if (!dStatus.downloadAsync(&hStatus, 1, stream.handle, &err) ||
            !dOutF.downloadAsync(tmpOut.data(), size_t(nTotal), stream.handle, &err) ||
            !stream.sync(&err)) {
            return fail(err);
        }
        if (hStatus != 0) return fail();
        for (float v : tmpOut) {
            if (!std::isfinite(v)) return fail();
        }
        outX = std::move(tmpOut);
        return true;
    }

    // Large-graph (> 2048 nodes) multi-block FP64 solver with device-side FP64 atomic reductions,
    // per-channel convergence freeze (P2-2), steepest-descent stall recovery (P2-1),
    // and batched 8-iteration host polling (eliminates 2-3 PCIe syncs per iteration!).
    // Contiguous 42-double reduction layout:
    //   [ 0.. 5] dDotRzBuf[0]   [ 6..11] dDotRzBuf[1]
    //   [12..17] dDotPAp        [18..23] dDotR2Buf[0]   [24..29] dDotR2Buf[1]
    //   [30..35] dDotR0         [36..41] dDotRz0
    constexpr size_t kDotStride = 6;
    constexpr size_t kDotTotal  = 7 * kDotStride;
    auto& dChanDone = ws.pcg.dChanDone;
    if (!dDots.zeroAsync(kDotTotal, stream.handle, devId, &err)) return fail(err);
    if (!dChanDone.zeroAsync(2 * kDotStride, stream.handle, devId, &err)) return fail(err);

    double* const dDotRzBuf0 = dDots.ptr + 0 * kDotStride;
    double* const dDotRzBuf1 = dDots.ptr + 1 * kDotStride;
    double* const dDotPAp    = dDots.ptr + 2 * kDotStride;
    double* const dDotR2Buf0 = dDots.ptr + 3 * kDotStride;
    double* const dDotR2Buf1 = dDots.ptr + 4 * kDotStride;
    double* const dDotR0     = dDots.ptr + 5 * kDotStride;
    double* const dDotRz0    = dDots.ptr + 6 * kDotStride;
    int* const    dDoneBuf0  = dChanDone.ptr + 0 * kDotStride;
    int* const    dDoneBuf1  = dChanDone.ptr + 1 * kDotStride;

    const int blk   = 256;
    const int gridN = (n + blk - 1) / blk;

    kInitWarmX<<<gridN, blk, 0, stream.handle>>>(
        n, C, dRowPtr.ptr, dColIdx.ptr, dColW.ptr, dAnchorW.ptr, dB.ptr, dInvDiag.ptr, dX.ptr
    );
    if (!cudaLaunchOk(&err)) return fail(err);

    int curSlot = 0;
    double* dDotRzCur = dDotRzBuf0;
    kBuildWarmResidualAndDot<<<gridN, blk, 0, stream.handle>>>(
        n, C, dRowPtr.ptr, dColIdx.ptr, dColW.ptr, dAnchorW.ptr, dB.ptr,
        dInvDiag.ptr, dX.ptr, dR.ptr, dZ.ptr, dP.ptr, dDotRzCur, dDotR0
    );
    if (!cudaLaunchOk(&err)) return fail(err);

    err = cudaMemcpyAsync(dDotR2Buf0, dDotR0, kDotStride * sizeof(double), cudaMemcpyDeviceToDevice, stream.handle);
    if (err != cudaSuccess) return fail(err);
    err = cudaMemcpyAsync(dDotRz0, dDotRzBuf0, kDotStride * sizeof(double), cudaMemcpyDeviceToDevice, stream.handle);
    if (err != cudaSuccess) return fail(err);

    double hDots[kDotTotal]{};
    if (!dDots.downloadAsync(hDots, kDotTotal, stream.handle, &err) || !stream.sync(&err)) {
        return fail(err);
    }

    double rzOldSum = 0.0;
    double r0Norm2  = 0.0;
    double hChanTol2[kDotStride]{};
    double hChanRzTol[kDotStride]{};
    int    hChanDonePair[2 * kDotStride]{};
    bool   anyInitiallyActive = false;
    for (int c = 0; c < C; ++c) {
        const double rz0 = hDots[size_t(c)];
        const double r0  = hDots[5 * kDotStride + size_t(c)];
        if (!std::isfinite(rz0) || !std::isfinite(r0)) return fail();
        rzOldSum += rz0;
        r0Norm2  += r0;
        hChanTol2[c]  = rtol2 * (std::max)(1e-6 / double(C), r0);
        hChanRzTol[c] = rtol2 * (std::max)(1e-12 / double(C), rz0);
        const int done0 = (rz0 <= 1e-30 || r0 <= hChanTol2[c]) ? 1 : 0;
        hChanDonePair[size_t(c)]              = done0;
        hChanDonePair[kDotStride + size_t(c)] = done0;
        if (!done0) anyInitiallyActive = true;
    }
    const double rzInit = (std::max)(1e-12, rzOldSum);
    const double tol2   = rtol2 * (std::max)(1e-6, r0Norm2);
    const int minIter   = (std::min)(itCap, 8);

    if (rzOldSum > 1e-30 && r0Norm2 > tol2 && anyInitiallyActive) {
        if (!dChanDone.uploadAsync(hChanDonePair, 2 * kDotStride, stream.handle, devId, &err)) {
            return fail(err);
        }
        int stalledRestartPolls = 0;
        for (int it = 0; it < itCap; ++it) {
            const int nxtSlot       = 1 - curSlot;
            dDotRzCur               = (curSlot == 0) ? dDotRzBuf0 : dDotRzBuf1;
            double* const dDotRzNxt = (curSlot == 0) ? dDotRzBuf1 : dDotRzBuf0;
            double* const dDotR2Cur = (curSlot == 0) ? dDotR2Buf0 : dDotR2Buf1;
            double* const dDotR2Nxt = (curSlot == 0) ? dDotR2Buf1 : dDotR2Buf0;
            int* const    dDoneCur  = (curSlot == 0) ? dDoneBuf0  : dDoneBuf1;
            int* const    dDoneNxt  = (curSlot == 0) ? dDoneBuf1  : dDoneBuf0;

            err = cudaMemsetAsync(dDotPAp, 0, kDotStride * sizeof(double), stream.handle);
            if (err != cudaSuccess) return fail(err);
            kSpMvGraphAndDot<<<gridN, blk, 0, stream.handle>>>(
                n, C, dRowPtr.ptr, dColIdx.ptr, dColW.ptr, dAnchorW.ptr, dP.ptr, dAp.ptr, dDotPAp
            );
            if (!cudaLaunchOk(&err)) return fail(err);

            err = cudaMemsetAsync(dDotRzNxt, 0, kDotStride * sizeof(double), stream.handle);
            if (err != cudaSuccess) return fail(err);
            err = cudaMemsetAsync(dDotR2Nxt, 0, kDotStride * sizeof(double), stream.handle);
            if (err != cudaSuccess) return fail(err);
            const int canFreezePrev = (it >= minIter) ? 1 : 0;
            kPcgUpdateXAndR<<<gridN, blk, 0, stream.handle>>>(
                n, C, canFreezePrev, rtol2, dInvDiag.ptr, dP.ptr, dAp.ptr,
                dDotRzCur, dDotPAp, dDotR2Cur, dDotR0, dDotRz0, dDoneCur,
                dX.ptr, dR.ptr, dZ.ptr, dDotRzNxt, dDotR2Nxt, dStatus.ptr
            );
            if (!cudaLaunchOk(&err)) return fail(err);

            const bool isLastIter   = (it + 1 >= itCap);
            const bool shouldPoll   = ((it & 7) == 7) || isLastIter;
            const bool canFreezeNow = (it + 1 >= minIter);
            if (shouldPoll) {
                int hDoneCur[kDotStride]{};
                if (!dDots.downloadAsync(hDots, 5 * kDotStride, stream.handle, &err)) {
                    return fail(err);
                }
                err = cudaMemcpyAsync(hDoneCur, dDoneCur, kDotStride * sizeof(int), cudaMemcpyDeviceToHost, stream.handle);
                if (err != cudaSuccess) return fail(err);
                if (!stream.sync(&err)) return fail(err);

                const size_t nxtRzOff = size_t(nxtSlot) * kDotStride;
                const size_t nxtR2Off = size_t(3 + nxtSlot) * kDotStride;
                double rzNewSum = 0.0;
                double rNorm2Sum = 0.0;
                bool anyChannelActive = false;
                bool anyActivePositiveCurvature = false;
                for (int c = 0; c < C; ++c) {
                    const double rzNew = hDots[nxtRzOff + size_t(c)];
                    const double pAp   = hDots[2 * kDotStride + size_t(c)];
                    const double r2    = hDots[nxtR2Off + size_t(c)];
                    if (!std::isfinite(rzNew) || !std::isfinite(pAp) || !std::isfinite(r2)) {
                        return fail();
                    }
                    rzNewSum  += rzNew;
                    rNorm2Sum += r2;
                    const bool isFrozenNow =
                        (hDoneCur[c] != 0) ||
                        (rzNew <= 1e-30 && r2 <= hChanTol2[c]) ||
                        (canFreezeNow && (r2 <= hChanTol2[c]) && (rzNew <= hChanRzTol[c]));
                    if (!isFrozenNow && rzNew > 1e-30) {
                        anyChannelActive = true;
                        if (pAp > 1e-30) {
                            anyActivePositiveCurvature = true;
                        }
                    }
                }
                if (isLastIter || !anyChannelActive) break;
                if (canFreezeNow && (rNorm2Sum <= tol2) && (rzNewSum <= rtol2 * rzInit)) break;
                if (!anyActivePositiveCurvature) {
                    if (++stalledRestartPolls >= 2) break;
                } else {
                    stalledRestartPolls = 0;
                }
            }

            if (!isLastIter) {
                kPcgUpdateP<<<gridN, blk, 0, stream.handle>>>(
                    n, C, canFreezeNow ? 1 : 0, rtol2, dZ.ptr,
                    dDotRzCur, dDotRzNxt, dDotPAp, dDotR2Nxt, dDotR0, dDotRz0,
                    dP.ptr, dDoneCur, dDoneNxt, dStatus.ptr
                );
                if (!cudaLaunchOk(&err)) return fail(err);
                curSlot = nxtSlot;
            }
        }
    }

    kExportDoubleToFloat<<<gridN, blk, 0, stream.handle>>>(n, C, normalize3, dX.ptr, dOutF.ptr, dStatus.ptr);
    if (!cudaLaunchOk(&err)) return fail(err);

    int hStatus = 0;
    std::vector<float> tmpOut(static_cast<size_t>(nTotal));
    if (!dStatus.downloadAsync(&hStatus, 1, stream.handle, &err) ||
        !dOutF.downloadAsync(tmpOut.data(), size_t(nTotal), stream.handle, &err) ||
        !stream.sync(&err)) {
        return fail(err);
    }
    if (hStatus != 0) return fail();
    for (float v : tmpOut) {
        if (!std::isfinite(v)) return fail();
    }
    outX = std::move(tmpOut);
    return true;
}

// -----------------------------------------------------------------------------
// 2. GPU Spatial Normal Transfer + 3D Inter-Layer Hair AO Kernel (Shared-Memory Tiled)
//    Matches CPU transferNormalsAndAoMesh kernel width (0.25*rMax2), smooth C1 confidence
//    falloff across [0.25R, 1.50R], and optional spherical headCenter fallback!
// -----------------------------------------------------------------------------
__device__ __forceinline__ float dSmooth(float a, float b, float x) {
    float d = b - a;
    if (fabsf(d) < 1e-6f) return (x >= b) ? 1.0f : 0.0f;
    float t = fmaxf(0.0f, fminf(1.0f, (x - a) / d));
    return t * t * (3.0f - 2.0f * t);
}

__global__ void kTransferNormalsAndAo(
    int nDst,
    const float* __restrict__ dstPos3,
    const float* __restrict__ dstRawNrm3,
    const float* __restrict__ dstUvV,
    int nProxy,
    const float* __restrict__ proxyPos3,
    const float* __restrict__ proxyNrm3,
    int nOcc,
    const float* __restrict__ occPos3,
    float transferWeight,
    float transferRadiusMm,
    float aoRadiusMm,
    int hasHeadCenter,
    float hcX, float hcY, float hcZ,
    float* __restrict__ outNrm3,
    float* __restrict__ outAo
) {
    __shared__ float sPos[256 * 3];
    __shared__ float sNrm[256 * 3];
    __shared__ float sWarpMinX[8];
    __shared__ float sWarpMinY[8];
    __shared__ float sWarpMinZ[8];
    __shared__ float sWarpMaxX[8];
    __shared__ float sWarpMaxY[8];
    __shared__ float sWarpMaxZ[8];
    __shared__ float sMinX, sMinY, sMinZ;
    __shared__ float sMaxX, sMaxY, sMaxZ;

    const int tid  = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int i    = int(blockIdx.x) * int(blockDim.x) + tid;
    const bool valid = (i < nDst);
    const float kInf    = __int_as_float(0x7f800000);
    const float kNegInf = __int_as_float(0xff800000);

    float px = 0.0f, py = 0.0f, pz = 0.0f;
    float rnx = 0.0f, rny = 0.0f, rnz = 1.0f;
    bool dstPosFin = false;
    if (valid) {
        const size_t i3 = size_t(i) * 3u;
        px  = dstPos3[i3 + 0u];
        py  = dstPos3[i3 + 1u];
        pz  = dstPos3[i3 + 2u];
        rnx = dstRawNrm3[i3 + 0u];
        rny = dstRawNrm3[i3 + 1u];
        rnz = dstRawNrm3[i3 + 2u];
        dstPosFin = isfinite(px) && isfinite(py) && isfinite(pz);
        if (!isfinite(rnx) || !isfinite(rny) || !isfinite(rnz)) {
            rnx = 0.0f; rny = 0.0f; rnz = 1.0f;
        }
    }

    // 1. Gaussian-weighted spatial normal transfer from L1 Macro Silhouette Proxy
    //    (tiled in __shared__ with OPT-2 per-tile 256-vert 3D AABB culling)
    float outNx = rnx, outNy = rny, outNz = rnz;
    float conf = 0.0f;
    float pnx = rnx, pny = rny, pnz = rnz;
    if (nProxy > 0 && isfinite(transferWeight) && transferWeight > 1e-4f &&
        isfinite(transferRadiusMm) && transferRadiusMm > 1e-3f) {
        const float rMax2 = transferRadiusMm * transferRadiusMm;
        const float rSearch2 = rMax2 * 2.25f;
        const float invSig2 = 1.0f / fmaxf(1.0f, 0.25f * rMax2);
        float wSum = 0.0f;
        float sx = 0.0f, sy = 0.0f, sz = 0.0f;
        float bestD2 = 1e30f;
        float bnx = rnx, bny = rny, bnz = rnz;

        for (int tile = 0; tile < nProxy; tile += 256) {
            const int j = tile + tid;
            float lx = kInf,    ly = kInf,    lz = kInf;
            float ux = kNegInf, uy = kNegInf, uz = kNegInf;
            if (j < nProxy) {
                const size_t j3 = size_t(j) * 3u;
                const float spx = proxyPos3[j3 + 0u];
                const float spy = proxyPos3[j3 + 1u];
                const float spz = proxyPos3[j3 + 2u];
                const float snx = proxyNrm3[j3 + 0u];
                const float sny = proxyNrm3[j3 + 1u];
                const float snz = proxyNrm3[j3 + 2u];
                sPos[tid * 3 + 0] = spx;
                sPos[tid * 3 + 1] = spy;
                sPos[tid * 3 + 2] = spz;
                sNrm[tid * 3 + 0] = snx;
                sNrm[tid * 3 + 1] = sny;
                sNrm[tid * 3 + 2] = snz;
                if (isfinite(spx) && isfinite(spy) && isfinite(spz) &&
                    isfinite(snx) && isfinite(sny) && isfinite(snz)) {
                    lx = ux = spx;
                    ly = uy = spy;
                    lz = uz = spz;
                }
            }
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
                sWarpMinX[warp] = lx; sWarpMinY[warp] = ly; sWarpMinZ[warp] = lz;
                sWarpMaxX[warp] = ux; sWarpMaxY[warp] = uy; sWarpMaxZ[warp] = uz;
            }
            __syncthreads();

            if (tid < 32) {
                float bx0 = (tid < 8) ? sWarpMinX[tid] : kInf;
                float by0 = (tid < 8) ? sWarpMinY[tid] : kInf;
                float bz0 = (tid < 8) ? sWarpMinZ[tid] : kInf;
                float bx1 = (tid < 8) ? sWarpMaxX[tid] : kNegInf;
                float by1 = (tid < 8) ? sWarpMaxY[tid] : kNegInf;
                float bz1 = (tid < 8) ? sWarpMaxZ[tid] : kNegInf;
                #pragma unroll
                for (int offset = 4; offset > 0; offset >>= 1) {
                    bx0 = fminf(bx0, __shfl_down_sync(0xffffffffu, bx0, offset));
                    by0 = fminf(by0, __shfl_down_sync(0xffffffffu, by0, offset));
                    bz0 = fminf(bz0, __shfl_down_sync(0xffffffffu, bz0, offset));
                    bx1 = fmaxf(bx1, __shfl_down_sync(0xffffffffu, bx1, offset));
                    by1 = fmaxf(by1, __shfl_down_sync(0xffffffffu, by1, offset));
                    bz1 = fmaxf(bz1, __shfl_down_sync(0xffffffffu, bz1, offset));
                }
                if (tid == 0) {
                    sMinX = bx0; sMinY = by0; sMinZ = bz0;
                    sMaxX = bx1; sMaxY = by1; sMaxZ = bz1;
                }
            }
            __syncthreads();

            if (valid && dstPosFin && (sMinX <= sMaxX)) {
                const float dxBox = (px < sMinX) ? (sMinX - px) : ((px > sMaxX) ? (px - sMaxX) : 0.0f);
                const float dyBox = (py < sMinY) ? (sMinY - py) : ((py > sMaxY) ? (py - sMaxY) : 0.0f);
                const float dzBox = (pz < sMinZ) ? (sMinZ - pz) : ((pz > sMaxZ) ? (pz - sMaxZ) : 0.0f);
                const float tileAabbD2 = dxBox * dxBox + dyBox * dyBox + dzBox * dzBox;
                if (tileAabbD2 < rSearch2) {
                    int lim = nProxy - tile;
                    if (lim > 256) lim = 256;
                    for (int k = 0; k < lim; ++k) {
                        float spx = sPos[k * 3 + 0];
                        float spy = sPos[k * 3 + 1];
                        float spz = sPos[k * 3 + 2];
                        float snx = sNrm[k * 3 + 0];
                        float sny = sNrm[k * 3 + 1];
                        float snz = sNrm[k * 3 + 2];
                        if (!isfinite(spx) || !isfinite(spy) || !isfinite(spz) ||
                            !isfinite(snx) || !isfinite(sny) || !isfinite(snz)) {
                            continue;
                        }
                        float dx = spx - px;
                        float dy = spy - py;
                        float dz = spz - pz;
                        float d2 = dx * dx + dy * dy + dz * dz;
                        if (!isfinite(d2)) continue;
                        if (d2 < bestD2) {
                            bestD2 = d2;
                            bnx = snx;
                            bny = sny;
                            bnz = snz;
                        }
                        if (d2 < rSearch2) {
                            float w = expf(-d2 * invSig2);
                            sx += snx * w;
                            sy += sny * w;
                            sz += snz * w;
                            wSum += w;
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (valid && dstPosFin && bestD2 < rSearch2) {
            float bestD = sqrtf(bestD2);
            conf = dSmooth(transferRadiusMm * 1.50f, transferRadiusMm * 0.25f, bestD);
            if (wSum > 1e-6f) {
                float l = sqrtf(sx * sx + sy * sy + sz * sz);
                if (isfinite(l) && l > 1e-6f) {
                    pnx = sx / l; pny = sy / l; pnz = sz / l;
                } else {
                    pnx = bnx; pny = bny; pnz = bnz;
                }
            } else {
                pnx = bnx; pny = bny; pnz = bnz;
            }
        }
    }

    if (valid && dstPosFin && isfinite(transferWeight) && transferWeight > 1e-4f) {
        if (conf > 1e-5f) {
            float align = fmaxf(0.0f, 0.5f * (rnx * pnx + rny * pny + rnz * pnz) + 0.5f);
            float blend = transferWeight * conf * align;
            float bx = rnx * (1.0f - blend) + pnx * blend;
            float by = rny * (1.0f - blend) + pny * blend;
            float bz = rnz * (1.0f - blend) + pnz * blend;
            float bl = sqrtf(bx * bx + by * by + bz * bz);
            if (isfinite(bl) && bl > 1e-6f) { outNx = bx / bl; outNy = by / bl; outNz = bz / bl; }
        }
        if (hasHeadCenter && conf < 0.999f && isfinite(hcX) && isfinite(hcY) && isfinite(hcZ)) {
            float sx = px - hcX, sy = py - hcY, sz = pz - hcZ;
            float sl = sqrtf(sx * sx + sy * sy + sz * sz);
            if (isfinite(sl) && sl > 1e-4f) {
                sx /= sl; sy /= sl; sz /= sl;
                float alignS = fmaxf(0.0f, 0.5f * (outNx * sx + outNy * sy + outNz * sz) + 0.5f);
                float fb = transferWeight * 0.45f * (1.0f - conf) * alignS;
                float bx = outNx * (1.0f - fb) + sx * fb;
                float by = outNy * (1.0f - fb) + sy * fb;
                float bz = outNz * (1.0f - fb) + sz * fb;
                float bl = sqrtf(bx * bx + by * by + bz * bz);
                if (isfinite(bl) && bl > 1e-6f) { outNx = bx / bl; outNy = by / bl; outNz = bz / bl; }
            }
        }
        const size_t i3 = size_t(i) * 3u;
        outNrm3[i3 + 0u] = outNx;
        outNrm3[i3 + 1u] = outNy;
        outNrm3[i3 + 2u] = outNz;
    } else if (valid) {
        const size_t i3 = size_t(i) * 3u;
        outNrm3[i3 + 0u] = outNx;
        outNrm3[i3 + 1u] = outNy;
        outNrm3[i3 + 2u] = outNz;
    }

    // 2. Real 3D Spatial Inter-Layer & Root-Proximity AO
    //    (tiled in __shared__ with OPT-2 per-tile 256-vert 3D AABB culling)
    float occAccum = 0.0f;
    if (nOcc > 0 && isfinite(aoRadiusMm) && aoRadiusMm > 1e-3f) {
        const float rAo2 = aoRadiusMm * aoRadiusMm;
        const float invR = 1.0f / aoRadiusMm;
        for (int tile = 0; tile < nOcc; tile += 256) {
            const int j = tile + tid;
            float lx = kInf,    ly = kInf,    lz = kInf;
            float ux = kNegInf, uy = kNegInf, uz = kNegInf;
            if (j < nOcc) {
                const size_t j3 = size_t(j) * 3u;
                const float opx = occPos3[j3 + 0u];
                const float opy = occPos3[j3 + 1u];
                const float opz = occPos3[j3 + 2u];
                sPos[tid * 3 + 0] = opx;
                sPos[tid * 3 + 1] = opy;
                sPos[tid * 3 + 2] = opz;
                if (isfinite(opx) && isfinite(opy) && isfinite(opz)) {
                    lx = ux = opx;
                    ly = uy = opy;
                    lz = uz = opz;
                }
            }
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
                sWarpMinX[warp] = lx; sWarpMinY[warp] = ly; sWarpMinZ[warp] = lz;
                sWarpMaxX[warp] = ux; sWarpMaxY[warp] = uy; sWarpMaxZ[warp] = uz;
            }
            __syncthreads();

            if (tid < 32) {
                float bx0 = (tid < 8) ? sWarpMinX[tid] : kInf;
                float by0 = (tid < 8) ? sWarpMinY[tid] : kInf;
                float bz0 = (tid < 8) ? sWarpMinZ[tid] : kInf;
                float bx1 = (tid < 8) ? sWarpMaxX[tid] : kNegInf;
                float by1 = (tid < 8) ? sWarpMaxY[tid] : kNegInf;
                float bz1 = (tid < 8) ? sWarpMaxZ[tid] : kNegInf;
                #pragma unroll
                for (int offset = 4; offset > 0; offset >>= 1) {
                    bx0 = fminf(bx0, __shfl_down_sync(0xffffffffu, bx0, offset));
                    by0 = fminf(by0, __shfl_down_sync(0xffffffffu, by0, offset));
                    bz0 = fminf(bz0, __shfl_down_sync(0xffffffffu, bz0, offset));
                    bx1 = fmaxf(bx1, __shfl_down_sync(0xffffffffu, bx1, offset));
                    by1 = fmaxf(by1, __shfl_down_sync(0xffffffffu, by1, offset));
                    bz1 = fmaxf(bz1, __shfl_down_sync(0xffffffffu, bz1, offset));
                }
                if (tid == 0) {
                    sMinX = bx0; sMinY = by0; sMinZ = bz0;
                    sMaxX = bx1; sMaxY = by1; sMaxZ = bz1;
                }
            }
            __syncthreads();

            if (valid && dstPosFin && (sMinX <= sMaxX)) {
                const float dxBox = (px < sMinX) ? (sMinX - px) : ((px > sMaxX) ? (px - sMaxX) : 0.0f);
                const float dyBox = (py < sMinY) ? (sMinY - py) : ((py > sMaxY) ? (py - sMaxY) : 0.0f);
                const float dzBox = (pz < sMinZ) ? (sMinZ - pz) : ((pz > sMaxZ) ? (pz - sMaxZ) : 0.0f);
                const float tileAabbD2 = dxBox * dxBox + dyBox * dyBox + dzBox * dzBox;
                if (tileAabbD2 < rAo2) {
                    int lim = nOcc - tile;
                    if (lim > 256) lim = 256;
                    for (int k = 0; k < lim; ++k) {
                        float opx = sPos[k * 3 + 0];
                        float opy = sPos[k * 3 + 1];
                        float opz = sPos[k * 3 + 2];
                        if (!isfinite(opx) || !isfinite(opy) || !isfinite(opz)) continue;
                        float dx = opx - px;
                        float dy = opy - py;
                        float dz = opz - pz;
                        float d2 = dx * dx + dy * dy + dz * dz;
                        if (isfinite(d2) && d2 > 0.25f && d2 < rAo2) {
                            float d = sqrtf(d2);
                            float cosA = (dx * outNx + dy * outNy + dz * outNz) / d;
                            float hemi = fmaxf(0.0f, cosA + 0.25f) * 0.80f;
                            float falloff = 1.0f - d * invR;
                            occAccum += hemi * falloff * falloff;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }
    if (valid) {
        float uvV = (dstUvV != nullptr) ? dstUvV[i] : 0.5f;
        if (!isfinite(uvV)) uvV = 0.5f;
        if (!isfinite(occAccum)) occAccum = 0.0f;
        float rootFade = 1.0f - 0.16f * dSmooth(0.22f, 0.0f, uvV);
        float spatialAo = 1.0f - 0.42f * fminf(1.0f, occAccum * 0.12f);
        outAo[i] = fmaxf(0.42f, fminf(1.0f, rootFade * spatialAo));
    }
}

// -----------------------------------------------------------------------------
// 3. GPU 1024x1024 8-Slot Multi-Variant Painterly Hair Atlas Kernel
//    Domain-warped multi-octave value-noise FBM (ZERO periodic sine striping!)
// -----------------------------------------------------------------------------
__device__ __forceinline__ float dHash21(int ix, int iy, int seed) {
    unsigned int h = static_cast<unsigned int>(ix) * 374761393u
                   ^ static_cast<unsigned int>(iy) * 668265263u
                   ^ static_cast<unsigned int>(seed) * 2147483647u;
    h = (h ^ (h >> 13)) * 1274126177u;
    h ^= (h >> 16);
    return float(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ void dValueNoiseGrad(float x, float y, int seed, float& outV, float& dVx, float& dVy) {
    int ix = int(floorf(x));
    int iy = int(floorf(y));
    float fx = x - float(ix);
    float fy = y - float(iy);
    float ux = fx * fx * (3.0f - 2.0f * fx);
    float uy = fy * fy * (3.0f - 2.0f * fy);
    float dux = 6.0f * fx * (1.0f - fx);
    float duy = 6.0f * fy * (1.0f - fy);
    float v00 = dHash21(ix,     iy,     seed);
    float v10 = dHash21(ix + 1, iy,     seed);
    float v01 = dHash21(ix,     iy + 1, seed);
    float v11 = dHash21(ix + 1, iy + 1, seed);
    float vx0 = v00 + (v10 - v00) * ux;
    float vx1 = v01 + (v11 - v01) * ux;
    outV = vx0 + (vx1 - vx0) * uy;
    dVx = ((v10 - v00) + ((v11 - v01) - (v10 - v00)) * uy) * dux;
    dVy = (vx1 - vx0) * duy;
}

__device__ __forceinline__ void dAnisoFbmGrad(float u, float v, int seed, float& outFbm, float& dFu, float& dFv) {
    // Single-pass analytical domain-warped anisotropic painterly hair-stroke FBM (~3x faster than finite differences!)
    float wVal, dwx, dwy;
    dValueNoiseGrad(u * 5.0f + 1.3f, v * 2.2f + 0.7f, seed + 19, wVal, dwx, dwy);
    float uw = u + (wVal - 0.5f) * 0.22f;
    float duw_du = 1.0f + 0.22f * 5.0f * dwx;
    float duw_dv = 0.22f * 2.2f * dwy;

    float n1, g1x, g1y; dValueNoiseGrad(uw * 10.0f,        v * 2.4f,        seed + 1, n1, g1x, g1y);
    float n2, g2x, g2y; dValueNoiseGrad(uw * 24.0f + 3.1f, v * 4.5f + 1.7f, seed + 2, n2, g2x, g2y);
    float n3, g3x, g3y; dValueNoiseGrad(uw * 54.0f + 7.4f, v * 8.0f + 4.3f, seed + 3, n3, g3x, g3y);
    float n4, g4x, g4y; dValueNoiseGrad(uw * 112.0f + 13.7f, v * 14.0f + 9.1f, seed + 4, n4, g4x, g4y);

    outFbm = (0.42f * n1 + 0.30f * n2 + 0.18f * n3 + 0.10f * n4) * 2.0f - 1.0f;
    float df_duw = 2.0f * (0.42f * 10.0f * g1x + 0.30f * 24.0f * g2x + 0.18f * 54.0f * g3x + 0.10f * 112.0f * g4x);
    float df_dv0 = 2.0f * (0.42f * 2.4f  * g1y + 0.30f * 4.5f  * g2y + 0.18f * 8.0f  * g3y + 0.10f * 14.0f  * g4y);
    dFu = df_duw * duw_du;
    dFv = df_duw * duw_dv + df_dv0;
}

__device__ __forceinline__ std::uint8_t dToU8(float v) {
    if (!isfinite(v)) return 0;
    float c = fmaxf(0.0f, fminf(1.0f, v));
    return static_cast<std::uint8_t>(int(c * 255.0f + 0.5f));
}

__global__ void kBakeHairAtlasV2(
    HairAtlasGpuParams p,
    std::uint8_t* __restrict__ baseRgba,
    std::uint8_t* __restrict__ shadeRgba,
    std::uint8_t* __restrict__ normalRgba,
    std::uint8_t* __restrict__ ormRgba,
    std::uint8_t* __restrict__ outlineRgba
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.size || y >= p.size) return;

    const float invS = 1.0f / float(p.size);
    const float u = (float(x) + 0.5f) * invS;
    const float v = (float(y) + 0.5f) * invS;

    // 8 independent 128-px-wide vertical U-slots:
    //   0..2 = L1/L2 dense painterly clumps (varied brush strokes & subtle hue/value shifts)
    //   3..4 = L2 split-clump carved grooves + forked tips
    //   5..6 = L3 ultra-fine Alpha-feathered multi-wisp Hair Cards (outlineMask = 0!)
    //   7    = Inner-dye / peekaboo / cat-ear inner pocket band
    const int slotRaw = int(u * 8.0f);
    const int slot = (slotRaw < 0) ? 0 : ((slotRaw > 7) ? 7 : slotRaw);
    const float uSlot = fmaxf(0.0f, fminf(1.0f, (u - float(slot) * 0.125f) * 8.0f));
    const int seed = 131 + slot * 97;

    const bool isInner    = (slot == 7);
    const bool isSplitL2  = (slot == 3 || slot == 4);
    const bool isAlphaL3  = (slot == 5 || slot == 6);

    // Per-slot subtle organic pigment variation so adjacent clumps NEVER look copy-pasted!
    const float slotValBias[8] = { 1.00f, 0.96f, 1.04f, 0.98f, 1.03f, 1.02f, 0.97f, 1.00f };
    const float slotWarmBias[8]= { 0.00f,-0.02f,+0.02f,+0.01f,-0.015f,+0.015f,-0.01f, 0.00f };

    // Evaluate root -> mid -> tip gradient
    float rBase, gBase, bBase;
    const float* cRoot = isInner ? p.innerRootRgb : p.rootRgb;
    const float* cMid  = isInner ? p.innerMidRgb  : p.midRgb;
    const float* cTip  = isInner ? p.innerTipRgb  : p.tipRgb;
    const float tipStartRaw = isfinite(p.tipGradStart) ? p.tipGradStart : 0.56f;
    const float tipStart = fmaxf(0.28f, fminf(1.0f, tipStartRaw));
    if (v < 0.28f) {
        float t = dSmooth(0.0f, 0.28f, v);
        rBase = cRoot[0] + (cMid[0] - cRoot[0]) * t;
        gBase = cRoot[1] + (cMid[1] - cRoot[1]) * t;
        bBase = cRoot[2] + (cMid[2] - cRoot[2]) * t;
    } else {
        float t = dSmooth(tipStart, 1.0f, v);
        rBase = cMid[0] + (cTip[0] - cMid[0]) * t;
        gBase = cMid[1] + (cTip[1] - cMid[1]) * t;
        bBase = cMid[2] + (cTip[2] - cMid[2]) * t;
    }
    rBase = fmaxf(0.0f, fminf(1.0f, rBase * slotValBias[slot] * (1.0f + slotWarmBias[slot])));
    gBase = fmaxf(0.0f, fminf(1.0f, gBase * slotValBias[slot]));
    bBase = fmaxf(0.0f, fminf(1.0f, bBase * slotValBias[slot] * (1.0f - slotWarmBias[slot])));

    // Single-pass analytical painterly brush heightfield + gradient (zero boundary clamp artifacts, ~3x faster!)
    float fbm = 0.0f, dFbmU = 0.0f, dFbmV = 0.0f;
    dAnisoFbmGrad(uSlot, v, seed, fbm, dFbmU, dFbmV);

    float alpha = 1.0f, valleyAo = 1.0f, domeSlope = (uSlot - 0.5f) * 0.52f;
    float h0 = fbm, dHdU = dFbmU, dHdV = dFbmV;

    if (isAlphaL3) {
        // L3 Ultra-fine multi-wisp Alpha-feathered Hair Cards: 5..6 delicate curved strands!
        // bestRidge initializes at 0.0f (continuous across wisp boundary -> zero dark fringe normal/color cliff!)
        const int nWisps = (slot == 5) ? 5 : 6;
        float bestMask = 0.0f;
        float bestRidge = 0.0f;
        float bestSlope = 0.0f;
        float bestDRu = 0.0f, bestDRv = 0.0f;
        for (int w = 0; w < nWisps; ++w) {
            float wf = (float(w) + 0.5f) / float(nWisps);
            float h1 = dHash21(w, slot, 701);
            float h2 = dHash21(w, slot, 919);
            float center0 = 0.12f + 0.76f * wf + (h1 - 0.5f) * 0.06f;
            float freq = 6.283185f * (0.75f + 0.45f * h2);
            float envS = dSmooth(0.08f, 0.85f, v);
            float sway = 0.055f * sinf(freq * v + h1 * 6.2831853f) * envS;
            float dSwayDv = 0.055f * freq * cosf(freq * v + h1 * 6.2831853f) * envS;
            float center = center0 + sway;
            float tipEnd = 0.72f + 0.25f * h2;
            float halfW = (0.048f + 0.022f * h1) * (0.85f + 0.15f * dSmooth(0.0f, 0.12f, v)) * dSmooth(tipEnd, tipEnd * 0.42f, v);
            float dist = uSlot - center;
            float aDist = fabsf(dist);
            if (halfW > 1e-4f) {
                float m = dSmooth(halfW * 1.18f, halfW * 0.62f, aDist) * dSmooth(tipEnd + 0.03f, tipEnd - 0.04f, v);
                if (m > bestMask) {
                    bestMask = m;
                    float rn = dist / halfW;
                    float r2 = rn * rn;
                    float q = (r2 < 1.0f) ? (1.0f - r2) : 0.0f;
                    bestRidge = 0.85f * q * q;
                    bestSlope = fmaxf(-1.0f, fminf(1.0f, rn)) * 0.65f * m;
                    if (q > 0.0f) {
                        float effHw = fmaxf(halfW, 0.012f);
                        bestDRu = -3.40f * rn * q / effHw;
                        bestDRv = -bestDRu * dSwayDv;
                    } else {
                        bestDRu = 0.0f; bestDRv = 0.0f;
                    }
                }
            }
        }
        alpha = bestMask;
        valleyAo = 0.82f + 0.18f * bestRidge;
        domeSlope = bestSlope;
        h0   = 0.45f * fbm   + 0.55f * bestRidge;
        dHdU = 0.45f * dFbmU + 0.55f * bestDRu;
        dHdV = 0.45f * dFbmV + 0.55f * bestDRv;
    } else if (isSplitL2) {
        // L2 Split-Clump & Forked-Tip Strips: 2..3 carved sub-locks with deep shadow valleys & forked hem notches
        const int nSub = (slot == 3) ? 2 : 3;
        const float baseSlope = (uSlot - 0.5f) * 0.48f;
        float bestSub = 0.0f;
        float bestSlope = baseSlope;
        float bestDSubU = 0.0f, bestDSubV = 0.0f;
        float cutTipV = 0.94f;
        for (int k = 0; k < nSub; ++k) {
            float kf = (float(k) + 0.5f) / float(nSub);
            float hk = dHash21(k, slot, 503);
            float subC = 0.14f + 0.72f * kf + 0.03f * sinf(6.283185f * v + hk * 5.0f);
            float dSubCDv = 0.03f * 6.283185f * cosf(6.283185f * v + hk * 5.0f);
            float subW = 0.46f / float(nSub);
            float d = (uSlot - subC) / subW;
            float q = fmaxf(0.0f, 1.0f - d * d);
            float mound = q * q;
            if (mound > bestSub) {
                bestSub = mound;
                float sw = dSmooth(0.0f, 0.25f, mound);
                bestSlope = baseSlope * (1.0f - sw) + (fmaxf(-1.0f, fminf(1.0f, d)) * 0.58f) * sw;
                bestDSubU = -4.0f * d * q / subW;
                bestDSubV = -bestDSubU * dSubCDv;
                cutTipV = 0.86f + 0.12f * hk;
            }
        }
        float edgeDist = fabsf(uSlot - 0.5f) * 2.0f;
        valleyAo = (1.0f - p.clumpAoStrength * edgeDist * edgeDist) * (0.76f + 0.24f * bestSub);
        domeSlope = bestSlope;
        if (p.alphaFeatherL2 != 0) {
            alpha = dSmooth(cutTipV + 0.03f, cutTipV - 0.03f, v) * dSmooth(0.05f, 0.22f, bestSub + (1.0f - dSmooth(0.75f, 0.92f, v)));
        }
        h0   = 0.55f * fbm   + 0.45f * (bestSub * 2.0f - 1.0f);
        dHdU = 0.55f * dFbmU + 0.90f * bestDSubU;
        dHdV = 0.55f * dFbmV + 0.90f * bestDSubV;
    } else {
        // Slots 0..2 & 7: Dense hand-painted anime main clump with subtle carved micro-grooves
        float edgeDist = fabsf(uSlot - 0.5f) * 2.0f;
        float gScaleU = (slot == 1 ? 7.5f : 6.0f);
        float macroGroove, dGu, dGv;
        dValueNoiseGrad(uSlot * gScaleU + float(slot) * 2.3f, v * 1.4f, seed + 41, macroGroove, dGu, dGv);
        float grooveShade = 0.86f + 0.14f * macroGroove;
        valleyAo = (1.0f - p.clumpAoStrength * edgeDist * edgeDist) * grooveShade;
        h0   = 0.65f * fbm   + 0.35f * (macroGroove * 2.0f - 1.0f);
        dHdU = 0.65f * dFbmU + 0.70f * gScaleU * dGu;
        dHdV = 0.65f * dFbmV + 0.70f * 1.4f    * dGv;
    }

    float nx = fmaxf(-0.72f, fminf(0.72f, (domeSlope - 0.018f * dHdU) * p.normalStrength));
    float ny = fmaxf(-0.28f, fminf(0.28f, (-0.010f * dHdV) * p.normalStrength));
    float nz = sqrtf(fmaxf(0.20f, 1.0f - (nx * nx + ny * ny)));

    float rootAo = 1.0f - 0.18f * dSmooth(0.24f, 0.0f, v);
    float lumMod = (1.0f + p.fiberContrast * h0) * valleyAo * rootAo;
    float rCol = fmaxf(0.0f, fminf(1.0f, rBase * lumMod));
    float gCol = fmaxf(0.0f, fminf(1.0f, gBase * lumMod));
    float bCol = fmaxf(0.0f, fminf(1.0f, bBase * lumMod));

    // Specular roughness band around angel-ring crown height (v ~ 0.34)
    float ringBand = expf(-((v - 0.34f) * (v - 0.34f)) / (2.0f * 0.16f * 0.16f));
    float rough = fmaxf(0.18f, fminf(0.64f, p.baseRoughness - 0.10f * ringBand + 0.055f * h0));
    float ao = fmaxf(0.25f, fminf(1.0f, valleyAo * rootAo * (0.94f + 0.06f * h0)));

    // MToon outline mask: strictly 0 on L3 Alpha Cards (slots 5..6) so inverted-hull never draws black card boxes!
    float omF = isAlphaL3 ? 0.0f : (dSmooth(0.02f, 0.12f, v) * dSmooth(0.98f, p.outlineTipFadeV, v));
    std::uint8_t om = dToU8(omF);

    const size_t idx = (size_t(y) * size_t(p.size) + size_t(x)) * 4;
    baseRgba[idx + 0]    = dToU8(rCol);
    baseRgba[idx + 1]    = dToU8(gCol);
    baseRgba[idx + 2]    = dToU8(bCol);
    baseRgba[idx + 3]    = dToU8(alpha);

    shadeRgba[idx + 0]   = dToU8(rCol * p.shadeTintRgb[0]);
    shadeRgba[idx + 1]   = dToU8(gCol * p.shadeTintRgb[1]);
    shadeRgba[idx + 2]   = dToU8(bCol * p.shadeTintRgb[2]);
    shadeRgba[idx + 3]   = 255;

    normalRgba[idx + 0]  = dToU8(nx * 0.5f + 0.5f);
    normalRgba[idx + 1]  = dToU8(ny * 0.5f + 0.5f);
    normalRgba[idx + 2]  = dToU8(nz * 0.5f + 0.5f);
    normalRgba[idx + 3]  = 255;

    ormRgba[idx + 0]     = dToU8(ao);
    ormRgba[idx + 1]     = dToU8(rough);
    ormRgba[idx + 2]     = 0;
    ormRgba[idx + 3]     = 255;

    outlineRgba[idx + 0] = om;
    outlineRgba[idx + 1] = om;
    outlineRgba[idx + 2] = om;
    outlineRgba[idx + 3] = 255;
}

} // namespace detail_hair_cuda

using namespace detail_hair_cuda;

// =============================================================================
// Public GPU Entry Points
// =============================================================================

void releaseHairCudaWorkspaceCUDA() noexcept {
    if (gHairCudaProcessExiting.load(std::memory_order_relaxed)) return;
    hairWorkspace().release(/*allowSetDevice=*/true);
}

bool solveTensorDiffusionGPU(
    const GpuCsrGraph&        g,
    const std::vector<float>& initTensors6,
    const std::vector<float>& anchorWeights,
    std::vector<float>&       outTensors6,
    int                       maxIter,
    float                     rtol
) {
    return solveMultiChannelPcgGPU(g, 6, initTensors6, anchorWeights, outTensors6, maxIter, rtol, false);
}

bool solveOrientationDiffusionGPU(
    const GpuCsrGraph&        g,
    const std::vector<float>& anchorDirs3,
    const std::vector<float>& anchorWeights,
    std::vector<float>&       outDirs3,
    int                       maxIter,
    float                     rtol
) {
    return solveMultiChannelPcgGPU(g, 3, anchorDirs3, anchorWeights, outDirs3, maxIter, rtol, true);
}

bool transferNormalsAndSpatialAoGPU(
    const std::vector<float>& dstPos3,
    const std::vector<float>& dstRawNrm3,
    const std::vector<float>& dstUvV,
    const std::vector<float>& proxyPos3,
    const std::vector<float>& proxyNrm3,
    const std::vector<float>& occPos3,
    float                     transferWeight,
    float                     transferRadiusMm,
    float                     aoRadiusMm,
    std::vector<float>&       outNrm3,
    std::vector<float>&       outAo,
    const float*              headCenter3
) {
    registerHairCudaExitHandler();
    if (gHairCudaProcessExiting.load(std::memory_order_relaxed)) return false;
    if (!std::isfinite(transferWeight) || !std::isfinite(transferRadiusMm) || !std::isfinite(aoRadiusMm)) {
        return false;
    }
    if (transferWeight < 0.0f || transferRadiusMm < 0.0f || aoRadiusMm < 0.0f) {
        return false;
    }
    if ((dstPos3.size() % 3) != 0 || (dstRawNrm3.size() % 3) != 0 ||
        (proxyPos3.size() % 3) != 0 || (proxyNrm3.size() % 3) != 0 ||
        (occPos3.size() % 3) != 0) {
        return false;
    }
    if (dstRawNrm3.size() != dstPos3.size() || proxyNrm3.size() != proxyPos3.size()) return false;
    if (dstPos3.size() > size_t(INT_MAX) || proxyPos3.size() > size_t(INT_MAX) || occPos3.size() > size_t(INT_MAX)) {
        return false;
    }
    const size_t nDstU   = dstPos3.size() / 3;
    const size_t nProxyU = proxyPos3.size() / 3;
    const size_t nOccU   = occPos3.size() / 3;
    if (nDstU == 0 || nDstU > size_t(INT_MAX - 255) || nProxyU > size_t(INT_MAX) || nOccU > size_t(INT_MAX)) {
        return false;
    }
    if (!hasCudaDevice()) return false;

    const int nDst   = static_cast<int>(nDstU);
    const int nProxy = static_cast<int>(nProxyU);
    const int nOcc   = static_cast<int>(nOccU);

    HairCudaWorkspace& ws = hairWorkspace();
    if (!ws.prepareDevice()) return failCuda(&ws);
    const int devId = ws.deviceId;

    ScopedNonBlockingStream stream;
    cudaError_t err = cudaSuccess;
    auto fail = [&](cudaError_t e = cudaSuccess) noexcept {
        const cudaError_t sticky = cudaGetLastError();
        const cudaError_t effErr = (e != cudaSuccess) ? e : sticky;
        stream.reset();
        return failCuda(&ws, effErr);
    };
    if (!stream.create(&err)) return fail(err);

    auto& dDstP  = ws.transfer.dDstP;
    auto& dDstN  = ws.transfer.dDstN;
    auto& dDstV  = ws.transfer.dDstV;
    auto& dPrxP  = ws.transfer.dPrxP;
    auto& dPrxN  = ws.transfer.dPrxN;
    auto& dOccP  = ws.transfer.dOccP;
    auto& dOutN  = ws.transfer.dOutN;
    auto& dOutAo = ws.transfer.dOutAo;

    if (!dDstP.uploadAsync(dstPos3.data(), dstPos3.size(), stream.handle, devId, &err)) return fail(err);
    if (!dDstN.uploadAsync(dstRawNrm3.data(), dstRawNrm3.size(), stream.handle, devId, &err)) return fail(err);
    const float* dVPtr = nullptr;
    if (dstUvV.size() == nDstU) {
        if (!dDstV.uploadAsync(dstUvV.data(), dstUvV.size(), stream.handle, devId, &err)) return fail(err);
        dVPtr = dDstV.ptr;
    }
    const float* dPPPtr = nullptr;
    const float* dPNPtr = nullptr;
    if (nProxy > 0) {
        if (!dPrxP.uploadAsync(proxyPos3.data(), proxyPos3.size(), stream.handle, devId, &err)) return fail(err);
        if (!dPrxN.uploadAsync(proxyNrm3.data(), proxyNrm3.size(), stream.handle, devId, &err)) return fail(err);
        dPPPtr = dPrxP.ptr;
        dPNPtr = dPrxN.ptr;
    }
    const float* dOccPtr = nullptr;
    if (nOcc > 0) {
        if (!dOccP.uploadAsync(occPos3.data(), occPos3.size(), stream.handle, devId, &err)) return fail(err);
        dOccPtr = dOccP.ptr;
    }
    if (!dOutN.ensureCapacity(nDstU * 3, devId, &err) ||
        !dOutAo.ensureCapacity(nDstU, devId, &err)) {
        return fail(err);
    }

    const int blk = 256;
    const int grid = (nDst + blk - 1) / blk;
    const int hasHC = (headCenter3 != nullptr) ? 1 : 0;
    const float hcX = hasHC ? headCenter3[0] : 0.0f;
    const float hcY = hasHC ? headCenter3[1] : 0.0f;
    const float hcZ = hasHC ? headCenter3[2] : 0.0f;
    kTransferNormalsAndAo<<<grid, blk, 0, stream.handle>>>(
        nDst, dDstP.ptr, dDstN.ptr, dVPtr,
        nProxy, dPPPtr, dPNPtr,
        nOcc, dOccPtr,
        transferWeight, transferRadiusMm, aoRadiusMm,
        hasHC, hcX, hcY, hcZ,
        dOutN.ptr, dOutAo.ptr
    );
    if (!cudaLaunchOk(&err)) return fail(err);

    std::vector<float> tmpNrm(nDstU * 3);
    std::vector<float> tmpAo(nDstU);
    if (!dOutN.downloadAsync(tmpNrm.data(), tmpNrm.size(), stream.handle, &err) ||
        !dOutAo.downloadAsync(tmpAo.data(), tmpAo.size(), stream.handle, &err) ||
        !stream.sync(&err)) {
        return fail(err);
    }
    outNrm3 = std::move(tmpNrm);
    outAo   = std::move(tmpAo);
    return true;
}

bool bakeHairAtlasV2GPU(
    const HairAtlasGpuParams&  p,
    std::vector<std::uint8_t>& outBaseRgba,
    std::vector<std::uint8_t>& outShadeRgba,
    std::vector<std::uint8_t>& outNormalRgba,
    std::vector<std::uint8_t>& outOrmRgba,
    std::vector<std::uint8_t>& outOutlineRgba
) {
    registerHairCudaExitHandler();
    if (gHairCudaProcessExiting.load(std::memory_order_relaxed)) return false;
    if (p.size < 64 || p.size > 4096) return false;
    if (size_t(p.size) > size_t(INT_MAX) / size_t(p.size)) return false;

    auto rgbFinite = [](const float c[3]) noexcept -> bool {
        return std::isfinite(c[0]) && std::isfinite(c[1]) && std::isfinite(c[2]);
    };
    if (!rgbFinite(p.rootRgb) || !rgbFinite(p.midRgb) || !rgbFinite(p.tipRgb) ||
        !rgbFinite(p.innerRootRgb) || !rgbFinite(p.innerMidRgb) || !rgbFinite(p.innerTipRgb) ||
        !rgbFinite(p.shadeTintRgb) ||
        !std::isfinite(p.tipGradStart) || !std::isfinite(p.fiberContrast) ||
        !std::isfinite(p.clumpAoStrength) || !std::isfinite(p.normalStrength) ||
        !std::isfinite(p.baseRoughness) || !std::isfinite(p.outlineTipFadeV)) {
        return false;
    }
    if (!hasCudaDevice()) return false;

    const size_t nBytes = size_t(p.size) * size_t(p.size) * 4ULL;

    HairCudaWorkspace& ws = hairWorkspace();
    if (!ws.prepareDevice()) return failCuda(&ws);
    const int devId = ws.deviceId;

    ScopedNonBlockingStream stream;
    cudaError_t err = cudaSuccess;
    auto fail = [&](cudaError_t e = cudaSuccess) noexcept {
        const cudaError_t sticky = cudaGetLastError();
        const cudaError_t effErr = (e != cudaSuccess) ? e : sticky;
        stream.reset();
        return failCuda(&ws, effErr);
    };
    if (!stream.create(&err)) return fail(err);

    auto& dBase  = ws.atlas.dBase;
    auto& dShade = ws.atlas.dShade;
    auto& dNorm  = ws.atlas.dNorm;
    auto& dOrm   = ws.atlas.dOrm;
    auto& dOutl  = ws.atlas.dOutl;
    if (!dBase.ensureCapacity(nBytes, devId, &err) ||
        !dShade.ensureCapacity(nBytes, devId, &err) ||
        !dNorm.ensureCapacity(nBytes, devId, &err) ||
        !dOrm.ensureCapacity(nBytes, devId, &err) ||
        !dOutl.ensureCapacity(nBytes, devId, &err)) {
        return fail(err);
    }

    dim3 blk(16, 16);
    dim3 grid((unsigned(p.size) + 15u) / 16u, (unsigned(p.size) + 15u) / 16u);
    kBakeHairAtlasV2<<<grid, blk, 0, stream.handle>>>(p, dBase.ptr, dShade.ptr, dNorm.ptr, dOrm.ptr, dOutl.ptr);
    if (!cudaLaunchOk(&err)) return fail(err);

    std::vector<uint8_t> tmpBase(nBytes);
    std::vector<uint8_t> tmpShade(nBytes);
    std::vector<uint8_t> tmpNorm(nBytes);
    std::vector<uint8_t> tmpOrm(nBytes);
    std::vector<uint8_t> tmpOutl(nBytes);
    if (!dBase.downloadAsync(tmpBase.data(), nBytes, stream.handle, &err) ||
        !dShade.downloadAsync(tmpShade.data(), nBytes, stream.handle, &err) ||
        !dNorm.downloadAsync(tmpNorm.data(), nBytes, stream.handle, &err) ||
        !dOrm.downloadAsync(tmpOrm.data(), nBytes, stream.handle, &err) ||
        !dOutl.downloadAsync(tmpOutl.data(), nBytes, stream.handle, &err) ||
        !stream.sync(&err)) {
        return fail(err);
    }
    outBaseRgba    = std::move(tmpBase);
    outShadeRgba   = std::move(tmpShade);
    outNormalRgba  = std::move(tmpNorm);
    outOrmRgba     = std::move(tmpOrm);
    outOutlineRgba = std::move(tmpOutl);

    // P2-3: Immediately evict oversized (>64 MiB total across 5 RGBA maps, e.g. 2K=80 MiB / 4K=320 MiB)
    // cached atlas VRAM after download completes so GPU memory is returned immediately.
    if (nBytes * 5ULL > (64ULL << 20)) {
        ws.atlas.reset(devId);
    }
    return true;
}

} // namespace avatar::hair_cuda
