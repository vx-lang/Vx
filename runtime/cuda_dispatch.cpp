//===- cuda_dispatch.cpp - CUDA backend for the Vx plugin ABI ---*- C++ -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Provider of the vx_plugin_* ABI (include/vx_hardware_runtime.h) for NVIDIA
// GPUs. Device memory is real device memory, and a kernel the compiler
// classified as a matrix multiply runs as a cuBLAS GEMM instead of as the
// outlined loop nest.
//
// Two facts make the routing possible, both of them stated by the compiler
// rather than inferred here (#325): `kind=matmul` says the region is a GEMM,
// and `roles=a:i,b:j,out:k` says which argument is which. Shapes cannot answer
// the second question -- for square operands every assignment of A and B
// conforms, and getting it backwards yields a plausible matrix of wrong
// numbers rather than an error. runtime/vx_dispatch_plan.h does the decoding
// and is tested without a GPU; this file is the part that needs one.
//
// A region that is *not* a recognised GEMM now runs on the device too, from a
// kernel of its own: the compiler compiles every self-contained device region
// to PTX and carries the image in the dispatch payload (#251), and
// `run_device_image` below loads and launches it. cuBLAS still wins the matmul
// -- it is measured faster than anything emitted here (#321) -- so that route
// is tried first and this one is what used to be a refusal.
//
// That refusal was not a performance outcome, which is what makes this a
// correctness fix rather than an optimisation. The old claim was that failing
// to route "costs performance and never correctness", and it held only while
// the operands were host memory. `transfer(x, Memory::GPU_HBM)` is the
// construct that ends that: after one, the pointers are device pointers, and an
// unrouted kernel is handed them and dereferences them on the CPU.
// tests/backend/pass/placed_kernel_four_operands.vx is exactly that shape, and
// it passes in CI because CI has no GPU -- the transfer is a no-op and the
// pointers stay host pointers. On an A100 it segmentation-faulted inside the
// outlined kernel.
//
// What remains unroutable is a region whose result is a slot the kernel
// allocates through: there is no descriptor on this side to launch against.
// That is refused, still with a diagnostic, and is the open half of #251.
//
// Anything with no device image at all still runs on the host through libffi,
// exactly as the portable shim would.
//
// Scope: operands are staged to the device per dispatch and the result staged
// back. Keeping tensors resident across dispatches is what `.to_device()` and
// the placement analysis exist for, and is the next milestone (#321); the
// allocation entry points below already return device pointers, so a resident
// buffer arrives here as one and is used in place.
//
//===----------------------------------------------------------------------===//

#include "vx_arrival_counts.h"
#include "vx_collective.h"
#include "vx_declared_gpu.h"
#include "vx_device_pool.h"
#include "vx_dispatch_plan.h"
#include "vx_host_call.h"
#include "vx_kernel_launch.h"
#include "vx_remote_routing.h"
#include "vx_stream_policy.h"
#include "vx_view_copy.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <cublas_v2.h>
// The driver API, for loading a module the compiler emitted. The runtime API
// has no equivalent before CUDA 12's `cudaLibraryLoadData`, and mixing the two
// is ordinary: driver calls act on the current context, which the runtime
// creates lazily -- `run_device_image` forces it with the usual `cudaFree(0)`.
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

// The CUDA runtime and cuBLAS come through dlopen, as the driver API does
// below. A link would name the libraries of one CUDA version, such as
// `libcudart.so.12`, and the plugin would not load on a machine that has only
// CUDA 13. So this file defines each function of the two libraries that it
// calls, with the name and type of the header, and each one calls the real
// function in the library. The libraries are the pair of CUDA 13, else the pair
// of CUDA 12.
namespace {

/// The CUDA runtime and cuBLAS of one CUDA version. Both are null when no
/// version loads.
struct CudaLibraries {
  void *runtime = nullptr;
  void *blas = nullptr;
};

const CudaLibraries &cuda_libraries() {
  static const CudaLibraries libraries = [] {
    for (const char *version : {"13", "12"}) {
      std::string runtime = std::string("libcudart.so.") + version;
      std::string blas = std::string("libcublas.so.") + version;
      void *r = dlopen(runtime.c_str(), RTLD_NOW | RTLD_LOCAL);
      if (!r)
        continue;
      if (void *b = dlopen(blas.c_str(), RTLD_NOW | RTLD_LOCAL))
        return CudaLibraries{r, b};
      dlclose(r);
    }
    return CudaLibraries{};
  }();
  return libraries;
}

/// The function `name` of cuBLAS, or of the CUDA runtime when `blas` is false.
/// Call it only when the libraries loaded. A library of the right version has
/// each function, so a missing one stops the program.
void *cuda_function(bool blas, const char *name) {
  void *library = blas ? cuda_libraries().blas : cuda_libraries().runtime;
  void *function = library ? dlsym(library, name) : nullptr;
  if (!function) {
    fprintf(stderr, "[Vx CUDA] FATAL: the %s has no %s\n",
            blas ? "cuBLAS library" : "CUDA runtime", name);
    abort();
  }
  return function;
}

} // namespace

#define VX_CUDA_HIDDEN __attribute__((visibility("hidden")))
#define VX_CUDA_STRING(x) #x
#define VX_CUDA_NAME(x) VX_CUDA_STRING(x)
// A function of cuBLAS (`blas` true) or of the CUDA runtime. A name can be a
// macro of the headers, as `cublasSgemm` is for `cublasSgemm_v2`. The
// definition and the lookup both use the name that the macro gives. The plugin
// does not export these functions, so a program that calls cuBLAS or the CUDA
// runtime itself gets the real ones.
//
// With no CUDA runtime, the machine has no device, so each function gives the
// error `missing`, as a runtime that finds no GPU does. The plugin then runs
// kernels on the host.
#define VX_CUDA_FUNCTION(blas, result, missing, name, params, args)            \
  extern "C" VX_CUDA_HIDDEN result name params {                               \
    if (!cuda_libraries().runtime)                                             \
      return missing;                                                          \
    static const auto real = reinterpret_cast<result(*) params>(               \
        cuda_function(blas, VX_CUDA_NAME(name)));                              \
    return real args;                                                          \
  }
#define VX_CUDART(result, name, params, args)                                  \
  VX_CUDA_FUNCTION(false, result, cudaErrorNoDevice, name, params, args)
#define VX_CUBLAS(name, params, args)                                          \
  VX_CUDA_FUNCTION(true, cublasStatus_t, CUBLAS_STATUS_NOT_INITIALIZED, name,  \
                   params, args)

extern "C" VX_CUDA_HIDDEN cudaError_t cudaGetDeviceCount(int *count) {
  if (!cuda_libraries().runtime) {
    *count = 0;
    return cudaErrorNoDevice;
  }
  static const auto real = reinterpret_cast<cudaError_t (*)(int *)>(
      cuda_function(false, "cudaGetDeviceCount"));
  return real(count);
}
extern "C" VX_CUDA_HIDDEN const char *cudaGetErrorString(cudaError_t error) {
  if (!cuda_libraries().runtime)
    return "no CUDA runtime: found neither libcudart.so.13 with "
           "libcublas.so.13, nor libcudart.so.12 with libcublas.so.12";
  static const auto real = reinterpret_cast<const char *(*)(cudaError_t)>(
      cuda_function(false, "cudaGetErrorString"));
  return real(error);
}

VX_CUDART(cudaError_t, cudaDeviceGetAttribute,
          (int *value, enum cudaDeviceAttr attr, int device),
          (value, attr, device))
VX_CUDART(cudaError_t, cudaDeviceReset, (void), ())
VX_CUDART(cudaError_t, cudaDeviceSynchronize, (void), ())
VX_CUDART(cudaError_t, cudaEventCreate, (cudaEvent_t * event), (event))
VX_CUDART(cudaError_t, cudaEventCreateWithFlags,
          (cudaEvent_t * event, unsigned int flags), (event, flags))
VX_CUDART(cudaError_t, cudaEventDestroy, (cudaEvent_t event), (event))
VX_CUDART(cudaError_t, cudaEventElapsedTime,
          (float *ms, cudaEvent_t start, cudaEvent_t end), (ms, start, end))
VX_CUDART(cudaError_t, cudaEventQuery, (cudaEvent_t event), (event))
VX_CUDART(cudaError_t, cudaEventRecord,
          (cudaEvent_t event, cudaStream_t stream), (event, stream))
VX_CUDART(cudaError_t, cudaEventSynchronize, (cudaEvent_t event), (event))
VX_CUDART(cudaError_t, cudaFree, (void *devPtr), (devPtr))
VX_CUDART(cudaError_t, cudaFreeAsync, (void *devPtr, cudaStream_t hStream),
          (devPtr, hStream))
VX_CUDART(cudaError_t, cudaFreeHost, (void *ptr), (ptr))
VX_CUDART(cudaError_t, cudaGetDevice, (int *device), (device))
VX_CUDART(cudaError_t, cudaGetLastError, (void), ())
VX_CUDART(cudaError_t, cudaHostAlloc,
          (void **pHost, size_t size, unsigned int flags), (pHost, size, flags))
VX_CUDART(cudaError_t, cudaIpcCloseMemHandle, (void *devPtr), (devPtr))
VX_CUDART(cudaError_t, cudaIpcGetMemHandle,
          (cudaIpcMemHandle_t * handle, void *devPtr), (handle, devPtr))
VX_CUDART(cudaError_t, cudaIpcOpenMemHandle,
          (void **devPtr, cudaIpcMemHandle_t handle, unsigned int flags),
          (devPtr, handle, flags))
VX_CUDART(cudaError_t, cudaLaunchHostFunc,
          (cudaStream_t stream, cudaHostFn_t fn, void *userData),
          (stream, fn, userData))
VX_CUDART(cudaError_t, cudaMalloc, (void **devPtr, size_t size), (devPtr, size))
VX_CUDART(cudaError_t, cudaMallocAsync,
          (void **devPtr, size_t size, cudaStream_t hStream),
          (devPtr, size, hStream))
VX_CUDART(cudaError_t, cudaMemcpy,
          (void *dst, const void *src, size_t count, enum cudaMemcpyKind kind),
          (dst, src, count, kind))
VX_CUDART(cudaError_t, cudaMemcpy2D,
          (void *dst, size_t dpitch, const void *src, size_t spitch,
           size_t width, size_t height, enum cudaMemcpyKind kind),
          (dst, dpitch, src, spitch, width, height, kind))
VX_CUDART(cudaError_t, cudaMemcpy2DAsync,
          (void *dst, size_t dpitch, const void *src, size_t spitch,
           size_t width, size_t height, enum cudaMemcpyKind kind,
           cudaStream_t stream),
          (dst, dpitch, src, spitch, width, height, kind, stream))
VX_CUDART(cudaError_t, cudaMemcpyAsync,
          (void *dst, const void *src, size_t count, enum cudaMemcpyKind kind,
           cudaStream_t stream),
          (dst, src, count, kind, stream))
VX_CUDART(cudaError_t, cudaMemcpyPeer,
          (void *dst, int dstDevice, const void *src, int srcDevice,
           size_t count),
          (dst, dstDevice, src, srcDevice, count))
VX_CUDART(cudaError_t, cudaMemcpyPeerAsync,
          (void *dst, int dstDevice, const void *src, int srcDevice,
           size_t count, cudaStream_t stream),
          (dst, dstDevice, src, srcDevice, count, stream))
VX_CUDART(cudaError_t, cudaMemset, (void *devPtr, int value, size_t count),
          (devPtr, value, count))
VX_CUDART(cudaError_t, cudaPointerGetAttributes,
          (struct cudaPointerAttributes * attributes, const void *ptr),
          (attributes, ptr))
VX_CUDART(cudaError_t, cudaSetDevice, (int device), (device))
VX_CUDART(cudaError_t, cudaStreamCreateWithFlags,
          (cudaStream_t * pStream, unsigned int flags), (pStream, flags))
VX_CUDART(cudaError_t, cudaStreamIsCapturing,
          (cudaStream_t stream, enum cudaStreamCaptureStatus *pCaptureStatus),
          (stream, pCaptureStatus))
VX_CUDART(cudaError_t, cudaStreamSynchronize, (cudaStream_t stream), (stream))
VX_CUDART(cudaError_t, cudaStreamWaitEvent,
          (cudaStream_t stream, cudaEvent_t event, unsigned int flags),
          (stream, event, flags))

VX_CUBLAS(cublasCreate, (cublasHandle_t * handle), (handle))
VX_CUBLAS(cublasSetStream, (cublasHandle_t handle, cudaStream_t streamId),
          (handle, streamId))
VX_CUBLAS(cublasSetWorkspace,
          (cublasHandle_t handle, void *workspace, size_t workspaceSizeInBytes),
          (handle, workspace, workspaceSizeInBytes))
VX_CUBLAS(cublasSetMathMode, (cublasHandle_t handle, cublasMath_t mode),
          (handle, mode))
VX_CUBLAS(cublasSgemv,
          (cublasHandle_t handle, cublasOperation_t trans, int m, int n,
           const float *alpha, const float *A, int lda, const float *x,
           int incx, const float *beta, float *y, int incy),
          (handle, trans, m, n, alpha, A, lda, x, incx, beta, y, incy))
VX_CUBLAS(cublasSgemm,
          (cublasHandle_t handle, cublasOperation_t transa,
           cublasOperation_t transb, int m, int n, int k, const float *alpha,
           const float *A, int lda, const float *B, int ldb, const float *beta,
           float *C, int ldc),
          (handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C,
           ldc))
VX_CUBLAS(cublasDgemm,
          (cublasHandle_t handle, cublasOperation_t transa,
           cublasOperation_t transb, int m, int n, int k, const double *alpha,
           const double *A, int lda, const double *B, int ldb,
           const double *beta, double *C, int ldc),
          (handle, transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, C,
           ldc))
VX_CUBLAS(cublasGemmEx,
          (cublasHandle_t handle, cublasOperation_t transa,
           cublasOperation_t transb, int m, int n, int k, const void *alpha,
           const void *A, cudaDataType Atype, int lda, const void *B,
           cudaDataType Btype, int ldb, const void *beta, void *C,
           cudaDataType Ctype, int ldc, cublasComputeType_t computeType,
           cublasGemmAlgo_t algo),
          (handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb,
           beta, C, Ctype, ldc, computeType, algo))

namespace {

// Diagnostics are opt-in: the backend test harness compares a program's stdout
// against its `// EXPECT:` lines, so an unconditional banner would fail every
// placed test. Everything below writes to stderr in any case.
bool verbose() {
  static const bool on = [] {
    const char *v = getenv("VX_DISPATCH_VERBOSE");
    return v && v[0] != '\0' && strcmp(v, "0") != 0;
  }();
  return on;
}

// A GPU that reports an error mid-GEMM has produced no result, and the buffer
// it was to write is either untouched or half written. Continuing would hand
// the program numbers it cannot distinguish from an answer, so stop.
#define VX_CUDA_CHECK(expr)                                                    \
  do {                                                                         \
    cudaError_t vx_err_ = (expr);                                              \
    if (vx_err_ != cudaSuccess) {                                              \
      fprintf(stderr, "[Vx CUDA] FATAL: %s failed: %s\n", #expr,               \
              cudaGetErrorString(vx_err_));                                    \
      abort();                                                                 \
    }                                                                          \
  } while (0)

#define VX_CUBLAS_CHECK(expr)                                                  \
  do {                                                                         \
    cublasStatus_t vx_st_ = (expr);                                            \
    if (vx_st_ != CUBLAS_STATUS_SUCCESS) {                                     \
      fprintf(stderr, "[Vx CUDA] FATAL: %s failed with cuBLAS status %d\n",    \
              #expr, (int)vx_st_);                                             \
      abort();                                                                 \
    }                                                                          \
  } while (0)

/// The driver API functions this file calls. They come from libcuda.so.1
/// through dlopen, not from a link: only the NVIDIA driver installs that
/// library, and a build server with the toolkit but no driver must still link
/// every program.
struct DriverApi {
  decltype(&cuGetErrorName) GetErrorName;
  decltype(&cuModuleLoadData) ModuleLoadData;
  decltype(&cuModuleLoadDataEx) ModuleLoadDataEx;
  decltype(&cuModuleGetFunction) ModuleGetFunction;
  decltype(&cuOccupancyMaxActiveBlocksPerMultiprocessor)
      OccupancyMaxActiveBlocksPerMultiprocessor;
  decltype(&cuLaunchKernel) LaunchKernel;
  /// Null on a driver older than CUDA 12. Only `VX_CUDA_PDL=1` needs it.
  decltype(&cuLaunchKernelEx) LaunchKernelEx;
  decltype(&cuFuncSetAttribute) FuncSetAttribute;
  decltype(&cuCtxGetCurrent) CtxGetCurrent;
  decltype(&cuCtxGetDevice) CtxGetDevice;
  decltype(&cuDevicePrimaryCtxRetain) DevicePrimaryCtxRetain;
  decltype(&cuDevicePrimaryCtxRelease) DevicePrimaryCtxRelease;
  /// Null on a driver older than CUDA 12, which has no TMA.
  decltype(&cuTensorMapEncodeTiled) TensorMapEncodeTiled;
};

/// Loads the driver API once. Returns null and says why if it cannot.
const DriverApi *load_driver_api() {
  static const DriverApi *api = []() -> const DriverApi * {
    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
      fprintf(stderr, "[Vx CUDA] cannot load the CUDA driver: %s\n", dlerror());
      return nullptr;
    }
    static DriverApi d;
    bool ok = true;
    auto find = [&](auto &slot, const char *name) {
      slot = reinterpret_cast<std::remove_reference_t<decltype(slot)>>(
          dlsym(lib, name));
      if (!slot) {
        fprintf(stderr, "[Vx CUDA] the CUDA driver has no %s\n", name);
        ok = false;
      }
    };
    find(d.GetErrorName, "cuGetErrorName");
    find(d.ModuleLoadData, "cuModuleLoadData");
    find(d.ModuleLoadDataEx, "cuModuleLoadDataEx");
    find(d.ModuleGetFunction, "cuModuleGetFunction");
    find(d.OccupancyMaxActiveBlocksPerMultiprocessor,
         "cuOccupancyMaxActiveBlocksPerMultiprocessor");
    find(d.LaunchKernel, "cuLaunchKernel");
    find(d.FuncSetAttribute, "cuFuncSetAttribute");
    find(d.CtxGetCurrent, "cuCtxGetCurrent");
    find(d.CtxGetDevice, "cuCtxGetDevice");
    find(d.DevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain");
    // cuda.h maps the name to its second version.
    find(d.DevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2");
    d.TensorMapEncodeTiled =
        reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(
            dlsym(lib, "cuTensorMapEncodeTiled"));
    d.LaunchKernelEx = reinterpret_cast<decltype(&cuLaunchKernelEx)>(
        dlsym(lib, "cuLaunchKernelEx"));
    return ok ? &d : nullptr;
  }();
  return api;
}

/// Whether a usable device exists, decided once.
///
/// A build with the CUDA backend compiled in can still run on a machine with no
/// GPU -- the same binary, a different box. That is a reason to run kernels on
/// the host, not to fail, so it is reported once and then taken as read.
/* A launch does not wait for the GPU (#25). Every launch and copy goes on the
   default stream, so the GPU runs them in program order, and a copy to the
   host waits for the kernels before it. This records the last kernel that
   each GPU started, so that the next wait can name a kernel when the GPU
   reports a fault: before a copy to the host, a free, and at exit.
   `VX_CUDA_SYNC=1` waits after each launch instead, which names the kernel
   that faulted. */
static std::mutex unwaited_mutex;
static std::unordered_map<int, std::string> unwaited;

static bool sync_each_launch() {
  static const bool sync = getenv("VX_CUDA_SYNC") != nullptr;
  return sync;
}

/* The stream that the host program set for this thread with
   `vx_cuda_set_stream` (#1986), or null for the legacy default stream. */
static thread_local cudaStream_t caller_stream = nullptr;
/* The last kernel this thread started on `caller_stream`. */
static thread_local const char *last_on_stream = nullptr;

/* Device memory that `cudaMallocAsync` gave on a caller's stream. Only this
   memory may be freed in stream order. */
static std::mutex on_stream_mutex;
static std::unordered_map<void *, cudaStream_t> on_stream;

/// Whether the caller's stream records a CUDA graph now.
static bool recording() {
  if (!caller_stream) {
    return false;
  }
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  const cudaError_t err = cudaStreamIsCapturing(caller_stream, &status);
  if (err != cudaSuccess) {
    fprintf(stderr,
            "[Vx CUDA] FATAL: Vx could not ask whether the stream from "
            "vx_cuda_set_stream records a CUDA graph: %s.\n",
            cudaGetErrorString(err));
    abort();
  }
  return status != cudaStreamCaptureStatusNone;
}

/// Stops the program: `what` cannot go into the CUDA graph that the caller's
/// stream records. `fix` says what to do instead.
[[noreturn]] static void
refuse_in_recording(const char *what,
                    const char *fix = "Give the function only tensors in "
                                      "device memory, and read its results "
                                      "after the recording ends.") {
  fprintf(stderr,
          "[Vx CUDA] FATAL: %s, while the stream from vx_cuda_set_stream "
          "records a CUDA graph.\n"
          "          A graph cannot hold this. %s\n",
          what, fix);
  abort();
}

/// Waits for every kernel that a GPU started. Stops the program if one
/// faulted.
static void wait_for_device() {
  std::unordered_map<int, std::string> started;
  {
    std::lock_guard<std::mutex> lock(unwaited_mutex);
    started.swap(unwaited);
  }
  if (started.empty()) {
    return;
  }
  int current = 0;
  cudaGetDevice(&current);
  for (const auto &[device, name] : started) {
    cudaSetDevice(device);
    const cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
      fprintf(stderr,
              "[Vx CUDA] FATAL: a kernel faulted on GPU %d: %s.\n"
              "          The last kernel started there is %s. Set "
              "VX_CUDA_SYNC=1 to name the kernel that faulted.\n",
              device, cudaGetErrorString(err), name.c_str());
      abort();
    }
  }
  cudaSetDevice(current);
}

/// Waits for the kernels before `why`: those on the caller's stream when the
/// host program set one, else those of every GPU.
static void wait_for_kernels(const char *why) {
  switch (vx_wait_action_for(caller_stream != nullptr, recording())) {
  case VX_WAIT_DEVICE:
    wait_for_device();
    return;
  case VX_WAIT_REFUSE:
    refuse_in_recording(why);
  case VX_WAIT_STREAM:
    break;
  }
  const cudaError_t err = cudaStreamSynchronize(caller_stream);
  if (err != cudaSuccess) {
    fprintf(stderr,
            "[Vx CUDA] FATAL: a kernel faulted on the stream from "
            "vx_cuda_set_stream: %s.\n"
            "          The last kernel started there is %s. Set "
            "VX_CUDA_SYNC=1 to name the kernel that faulted.\n",
            cudaGetErrorString(err),
            last_on_stream ? last_on_stream : "unknown");
    abort();
  }
}

/// The kernel of `payload` for a message, with the Vx function and the line of
/// its `spawn` when the payload has them.
static std::string label_of(const void *payload, size_t payload_size) {
  char text[512];
  return vx_kernel_label(payload, payload_size, text, sizeof text);
}

/// After a launch of `name` on the current GPU.
static void started_kernel(const char *name) {
  int device = 0;
  cudaGetDevice(&device);
  if (sync_each_launch()) {
    if (recording()) {
      refuse_in_recording("VX_CUDA_SYNC=1 waits after each launch",
                          "Unset VX_CUDA_SYNC for a recording.");
    }
    const cudaError_t err = caller_stream ? cudaStreamSynchronize(caller_stream)
                                          : cudaDeviceSynchronize();
    if (err != cudaSuccess) {
      fprintf(stderr, "[Vx CUDA] FATAL: %s faulted on GPU %d: %s\n", name,
              device, cudaGetErrorString(err));
      abort();
    }
    return;
  }
  if (caller_stream) {
    last_on_stream = name;
  }
  std::lock_guard<std::mutex> lock(unwaited_mutex);
  // A fault of a kernel that nothing waited for is reported at exit.
  static const bool at_exit = atexit(wait_for_device) == 0;
  (void)at_exit;
  unwaited[device] = name;
}

/// Device memory of `bytes`: in stream order on the caller's stream, if the
/// host program set one.
static cudaError_t device_alloc(void **ptr, size_t bytes) {
  if (!caller_stream) {
    return cudaMalloc(ptr, bytes);
  }
  const cudaError_t err = cudaMallocAsync(ptr, bytes, caller_stream);
  if (err == cudaSuccess) {
    std::lock_guard<std::mutex> lock(on_stream_mutex);
    on_stream[*ptr] = caller_stream;
  }
  return err;
}

/* The copies of `transfer_async` that may still run. Each copy goes on a copy
   stream of its GPU and records an event. A use of the device memory waits for
   that event: a launch waits on the GPU, and a read, a peer copy or a free
   waits on the host. */
struct CopyInFlight {
  cudaEvent_t event;
  /// The copy stream that the copy went on.
  cudaStream_t stream;
};
static std::mutex copies_mutex;
static std::unordered_map<void *, CopyInFlight> copies_in_flight;

/// The copy stream of the current GPU. It does not wait for the legacy default
/// stream, so a copy runs while a kernel runs.
static cudaStream_t copy_stream() {
  static std::mutex mutex;
  static std::unordered_map<int, cudaStream_t> streams;
  int device = 0;
  VX_CUDA_CHECK(cudaGetDevice(&device));
  std::lock_guard<std::mutex> lock(mutex);
  cudaStream_t &stream = streams[device];
  if (!stream) {
    VX_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  }
  return stream;
}

/// The event of the copy into `ptr`, or null if no copy into it may still run.
static cudaEvent_t copy_into(void *ptr) {
  std::lock_guard<std::mutex> lock(copies_mutex);
  auto found = copies_in_flight.find(ptr);
  return found == copies_in_flight.end() ? nullptr : found->second.event;
}

/// Makes the work that comes next on `stream` wait for the copy into `ptr`.
static void stream_waits_for_copy(cudaStream_t stream, void *ptr) {
  if (cudaEvent_t event = copy_into(ptr)) {
    VX_CUDA_CHECK(cudaStreamWaitEvent(stream, event, 0));
  }
}

/// Waits on the host for the copy into `ptr`, and forgets the copy.
static void finish_copy_into(void *ptr) {
  cudaEvent_t event = nullptr;
  {
    std::lock_guard<std::mutex> lock(copies_mutex);
    auto found = copies_in_flight.find(ptr);
    if (found == copies_in_flight.end()) {
      return;
    }
    event = found->second.event;
    copies_in_flight.erase(found);
  }
  VX_CUDA_CHECK(cudaEventSynchronize(event));
  VX_CUDA_CHECK(cudaEventDestroy(event));
}

/// Forgets the copies that ended.
static void forget_ended_copies() {
  std::lock_guard<std::mutex> lock(copies_mutex);
  for (auto it = copies_in_flight.begin(); it != copies_in_flight.end();) {
    if (cudaEventQuery(it->second.event) == cudaSuccess) {
      VX_CUDA_CHECK(cudaEventDestroy(it->second.event));
      it = copies_in_flight.erase(it);
    } else {
      ++it;
    }
  }
}

/* A `select` waits for the end of a copy through these two calls. The Vx
   runtime finds them by name when the program runs
   (stdlib/rust_core/src/ffi/copies.rs). */

/// 1 when no copy into `ptr` may still run.
extern "C" int vx_backend_copy_ended(void *ptr) {
  std::lock_guard<std::mutex> lock(copies_mutex);
  auto found = copies_in_flight.find(ptr);
  if (found == copies_in_flight.end()) {
    return 1;
  }
  const cudaError_t state = cudaEventQuery(found->second.event);
  if (state == cudaErrorNotReady) {
    return 0;
  }
  VX_CUDA_CHECK(state);
  return 1;
}

namespace {
struct CopyWake {
  void *ptr;
  void (*wake)(const int64_t *);
};
} // namespace

/// Runs on a thread of CUDA after the copy, so it calls no CUDA function.
static void CUDART_CB wake_after_copy(void *data) {
  auto *w = static_cast<CopyWake *>(data);
  w->wake(static_cast<const int64_t *>(w->ptr));
  delete w;
}

/// Calls `wake(ptr)` once after the copy into `ptr` ended. A function on the
/// copy stream runs after the copy, because a stream runs its work in order.
/// Returns at once when no copy into `ptr` runs.
extern "C" void vx_backend_watch_copy(void *ptr,
                                      void (*wake)(const int64_t *)) {
  std::lock_guard<std::mutex> lock(copies_mutex);
  auto found = copies_in_flight.find(ptr);
  if (found == copies_in_flight.end()) {
    return;
  }
  VX_CUDA_CHECK(cudaLaunchHostFunc(found->second.stream, wake_after_copy,
                                   new CopyWake{ptr, wake}));
}

/* Pinned memory for `transfer_async`. CUDA copies from pageable memory through
   small pinned buffers of its own, and that is slow. The program may reuse its
   host memory when the call returns, so the GPU cannot copy from it later.
   Instead the host copies each chunk into pinned memory of the runtime, and
   the GPU copies one chunk while the host copies the next one.

   On an H200 with PCIe 5, the GPU copies from pinned memory at about 54 GB/s.
   One host thread copies at about 11 GB/s, and four at about 42 GB/s. So a few
   threads copy each chunk. */
static constexpr size_t staging_chunk_bytes = size_t(8) << 20;
static constexpr int staging_chunks = 4;
/// A smaller copy goes through CUDA's own buffers, as before.
static constexpr size_t staging_min_bytes = size_t(1) << 20;

struct StagingChunk {
  void *host = nullptr;
  /// Recorded after the GPU copy from `host`, so the next use waits for it.
  cudaEvent_t copied = nullptr;
};

struct Staging {
  std::mutex mutex;
  StagingChunk chunks[staging_chunks];
  int next = 0;
};

/// The pinned chunks of the current GPU, or null if CUDA could not pin them.
static Staging *staging() {
  static std::mutex mutex;
  static std::unordered_map<int, Staging *> all;
  int device = 0;
  VX_CUDA_CHECK(cudaGetDevice(&device));
  std::lock_guard<std::mutex> lock(mutex);
  auto found = all.find(device);
  if (found != all.end()) {
    return found->second;
  }
  Staging *made = new Staging();
  for (StagingChunk &chunk : made->chunks) {
    if (cudaHostAlloc(&chunk.host, staging_chunk_bytes, cudaHostAllocDefault) !=
        cudaSuccess) {
      // Pinned memory is limited. Without it, the copy still works.
      cudaGetLastError();
      for (StagingChunk &allocated : made->chunks) {
        if (allocated.host) {
          VX_CUDA_CHECK(cudaFreeHost(allocated.host));
        }
        if (allocated.copied) {
          VX_CUDA_CHECK(cudaEventDestroy(allocated.copied));
        }
      }
      delete made;
      made = nullptr;
      break;
    }
    VX_CUDA_CHECK(
        cudaEventCreateWithFlags(&chunk.copied, cudaEventDisableTiming));
  }
  all[device] = made;
  return made;
}

/// Host threads that copy one block of memory together. The calling thread
/// copies the first part.
class CopyThreads {
public:
  CopyThreads() {
    // A quarter of the CPUs, and at most four threads.
    const unsigned cpus = std::thread::hardware_concurrency();
    parts = std::max(1u, std::min(4u, cpus / 4));
    for (unsigned i = 1; i < parts; ++i) {
      std::thread([this, i] { work(i); }).detach();
    }
  }

  void copy(void *dst, const void *src, size_t bytes) {
    std::lock_guard<std::mutex> one_copy(busy);
    {
      std::lock_guard<std::mutex> lock(mutex);
      job = {static_cast<char *>(dst), static_cast<const char *>(src), bytes};
      unfinished = parts - 1;
      ++generation;
    }
    wake.notify_all();
    copy_part(0);
    std::unique_lock<std::mutex> lock(mutex);
    finished.wait(lock, [this] { return unfinished == 0; });
  }

private:
  struct Job {
    char *dst = nullptr;
    const char *src = nullptr;
    size_t bytes = 0;
  };

  void copy_part(unsigned i) {
    const size_t part = (job.bytes / parts + 63) & ~size_t(63);
    const size_t begin = std::min(job.bytes, part * i);
    const size_t end =
        i + 1 == parts ? job.bytes : std::min(job.bytes, begin + part);
    memcpy(job.dst + begin, job.src + begin, end - begin);
  }

  void work(unsigned i) {
    unsigned long long seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lock(mutex);
        wake.wait(lock, [&] { return generation != seen; });
        seen = generation;
      }
      copy_part(i);
      std::lock_guard<std::mutex> lock(mutex);
      if (--unfinished == 0) {
        finished.notify_one();
      }
    }
  }

  unsigned parts = 1;
  std::mutex busy;
  std::mutex mutex;
  std::condition_variable wake;
  std::condition_variable finished;
  Job job;
  unsigned unfinished = 0;
  unsigned long long generation = 0;
};

/// The copy threads. They live until the process ends, so they are never
/// destroyed.
static CopyThreads &copy_threads() {
  static CopyThreads *threads = new CopyThreads();
  return *threads;
}

/// Starts the copy of `bytes` from `host_ptr` to `device_ptr` on `stream`.
/// When it returns, the program may reuse `host_ptr`.
static void copy_to_device_async(void *device_ptr, const void *host_ptr,
                                 size_t bytes, cudaStream_t stream) {
  Staging *pinned = bytes >= staging_min_bytes ? staging() : nullptr;
  if (!pinned) {
    // From pageable memory, CUDA returns after it copied the bytes into its
    // own pinned memory.
    VX_CUDA_CHECK(cudaMemcpyAsync(device_ptr, host_ptr, bytes,
                                  cudaMemcpyHostToDevice, stream));
    return;
  }
  if (verbose()) {
    fprintf(stderr, "[Vx CUDA] copy of %zu bytes through pinned memory\n",
            bytes);
  }
  std::lock_guard<std::mutex> lock(pinned->mutex);
  for (size_t done = 0; done < bytes; done += staging_chunk_bytes) {
    const size_t n = std::min(staging_chunk_bytes, bytes - done);
    StagingChunk &chunk = pinned->chunks[pinned->next];
    pinned->next = (pinned->next + 1) % staging_chunks;
    VX_CUDA_CHECK(cudaEventSynchronize(chunk.copied));
    copy_threads().copy(chunk.host, static_cast<const char *>(host_ptr) + done,
                        n);
    VX_CUDA_CHECK(cudaMemcpyAsync(static_cast<char *>(device_ptr) + done,
                                  chunk.host, n, cudaMemcpyHostToDevice,
                                  stream));
    VX_CUDA_CHECK(cudaEventRecord(chunk.copied, stream));
  }
}

/// Frees device memory, by the rules of `vx_free_action_for`.
static void device_free(void *ptr) {
  finish_copy_into(ptr);
  cudaStream_t from = nullptr;
  bool mine = false;
  {
    std::lock_guard<std::mutex> lock(on_stream_mutex);
    auto found = on_stream.find(ptr);
    if (found != on_stream.end()) {
      from = found->second;
      mine = true;
      on_stream.erase(found);
    }
  }
  switch (vx_free_action_for(caller_stream != nullptr, recording(), mine)) {
  case VX_FREE_ON_STREAM:
    cudaFreeAsync(ptr, from);
    return;
  case VX_FREE_REFUSE:
    refuse_in_recording("Vx freed device memory that needs a wait first");
  case VX_FREE_AFTER_DEVICE_WAIT:
  case VX_FREE_AFTER_STREAM_WAIT:
    wait_for_kernels("Vx freed device memory");
    cudaFree(ptr);
    return;
  }
}

bool cuda_available() {
  static const bool available = [] {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count == 0) {
      fprintf(stderr,
              "[Vx CUDA] no CUDA device (%s); kernels will run on the host\n",
              err == cudaSuccess ? "none present" : cudaGetErrorString(err));
      return false;
    }
    if (!load_driver_api()) {
      fprintf(stderr, "[Vx CUDA] kernels will run on the host\n");
      return false;
    }
    return true;
  }();
  return available;
}

/// The driver API. Call it only after `cuda_available()` returned true.
const DriverApi &driver() {
  const DriverApi *api = load_driver_api();
  if (!api) {
    fprintf(stderr, "[Vx CUDA] FATAL: the driver API was used before "
                    "cuda_available() found a device\n");
    abort();
  }
  return *api;
}

/// Declared ids the program said are local devices (VX_CTRL_LOCAL_DEVICE),
/// each with the built-in id it stands for. A program fills it at the start of
/// `main`, and a library at the start of each `pub fn`, so two threads can add
/// at the same time. A thread writes an entry before the count that shows it.
struct LocalDevice {
  int32_t declared;
  int32_t builtin;
};
LocalDevice local_devices[64];
std::atomic<size_t> local_device_count{0};
std::mutex local_devices_mutex;

/// The GPU whose context is current on the calling thread, or -1 when no
/// context is current.
static int current_context_gpu() {
  const DriverApi *d = load_driver_api();
  CUcontext current = nullptr;
  if (!d || d->CtxGetCurrent(&current) != CUDA_SUCCESS || !current) {
    return -1;
  }
  // The runtime API gives the ordinal of the current context.
  int device = -1;
  return cudaGetDevice(&device) == cudaSuccess ? device : -1;
}

/// The GPU of the declared GPUs of this process, or -1 before the first use
/// chooses it (`vx_declared_gpu_for`).
std::atomic<int> declared_gpu{-1};

/// The GPU ordinal a topology id names, or -1 when it names no GPU. A declared
/// id is looked up in `local_devices` first, and its GPU is as
/// `vx_declared_gpu_for` says. `Topology::GPU[k]` is always GPU k.
int gpu_index(int32_t topology_id) {
  const size_t count = local_device_count.load(std::memory_order_acquire);
  for (size_t i = 0; i < count; ++i) {
    if (local_devices[i].declared == topology_id) {
      int builtin =
          vx_topology_device_index(local_devices[i].builtin, VX_TOPO_GPU_BASE);
      if (builtin < 0) {
        return -1;
      }
      int chosen = declared_gpu.load(std::memory_order_acquire);
      if (chosen < 0 && builtin == 0) {
        int first = vx_declared_gpu_for(-1, current_context_gpu(), builtin);
        // When two threads choose at once, both take the first choice.
        if (declared_gpu.compare_exchange_strong(chosen, first)) {
          chosen = first;
        }
      }
      return vx_declared_gpu_for(chosen, -1, builtin);
    }
  }
  return vx_topology_device_index(topology_id, VX_TOPO_GPU_BASE);
}

/// Select the device this launch targets, and report whether it exists.
///
/// The topology id says which GPU the program asked for -- `Topology::GPU[1]`
/// is 501 -- and honouring it is the whole of running prefill on one device and
/// decode on another. A launch that names a device this machine does not have
/// is a mistake worth stopping for: silently running it on device 0 would
/// produce a correct-looking answer from the wrong half of a disaggregated run.
///
/// An absent or out-of-band id leaves the current device alone, which is what a
/// producer predating the entry means and what a non-GPU topology means.
/// `why` names what the device was selected *for*, and is not decoration.
///
/// This line used to be `[Vx CUDA] device 1` whoever asked, which made an
/// allocation indistinguishable from a dispatch in the trace -- and the
/// disaggregated demo's "did it use two GPUs?" check counts these lines. A
/// short run puts every iteration in prefill, so decode never executes, and the
/// only device-1 lines are the decode replica's weight allocations. The check
/// saw thirteen of them, reported two devices, and the token comparison agreed
/// because it was the same computation run twice on one GPU. Both halves of the
/// evidence passed for a run that never disaggregated anything.
/// Vx works in the primary context of each GPU, the one that the runtime API
/// uses (docs/lang/abi.md, section 3.6). A host program that calls Vx with a
/// context of its own current gives Vx buffers that Vx's kernels cannot use,
/// and `cudaSetDevice` would replace that context with no message. So stop.
static void require_primary_context(const char *why) {
  const DriverApi *d = load_driver_api();
  CUcontext current = nullptr;
  if (!d || d->CtxGetCurrent(&current) != CUDA_SUCCESS || !current) {
    return;
  }
  CUdevice device = 0;
  CUcontext primary = nullptr;
  if (d->CtxGetDevice(&device) != CUDA_SUCCESS ||
      d->DevicePrimaryCtxRetain(&primary, device) != CUDA_SUCCESS) {
    return;
  }
  d->DevicePrimaryCtxRelease(device);
  if (current != primary) {
    fprintf(stderr,
            "[Vx CUDA] FATAL: a %s found a CUDA context that is not the "
            "primary context of GPU %d.\n"
            "          Vx uses the primary context. Make it current with "
            "cuDevicePrimaryCtxRetain and\n"
            "          cuCtxSetCurrent, and allocate the buffers that you give "
            "Vx in it.\n",
            why, (int)device);
    abort();
  }
}

bool select_device(int32_t topology_id, const char *why) {
  if (cuda_available()) {
    require_primary_context(why);
  }
  int index = gpu_index(topology_id);
  if (index < 0) {
    return true;
  }

  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || index >= count) {
    fprintf(stderr,
            "[Vx CUDA] FATAL: launch targets GPU %d, but this machine has %d\n",
            index, count);
    abort();
  }

  VX_CUDA_CHECK(cudaSetDevice(index));
  if (verbose()) {
    fprintf(stderr, "[Vx CUDA] device %d %s\n", index, why);
  }
  return true;
}

/// One handle per device, created on first use of that device.
///
/// A cuBLAS handle belongs to whichever device was current when `cublasCreate`
/// ran, and using it after `cudaSetDevice` has moved elsewhere does not fail --
/// it keeps computing in the original device's context. One handle for the
/// process was therefore correct exactly as long as there was one device. With
/// two, a dispatch to GPU 1 would call `select_device(501)`, print
/// `[Vx CUDA] device 1`, and hand the GEMM to device 0: the arithmetic in the
/// wrong place and every observable saying otherwise (#346).
///
/// Keyed by device index rather than topology id. The id is the program's name
/// for a device and the index is the driver's, and it is the driver that owns a
/// handle; two topologies that resolved to one device must share one.
///
/// Read the current device rather than taking it as an argument, so this cannot
/// disagree with the `cudaSetDevice` that `select_device` already performed --
/// the handle is created in the same context the work will run in, by
/// construction.
cublasHandle_t cublas_handle() {
  static std::unordered_map<int, cublasHandle_t> handles;

  int device = 0;
  VX_CUDA_CHECK(cudaGetDevice(&device));

  auto it = handles.find(device);
  if (it != handles.end()) {
    return it->second;
  }

  if (recording()) {
    refuse_in_recording("The first GEMM on this GPU created a cuBLAS handle",
                        "Call the function once before the recording.");
  }
  cublasHandle_t h = nullptr;
  VX_CUBLAS_CHECK(cublasCreate(&h));
  /* A workspace of its own, so that a GEMM in a CUDA graph recording does not
     allocate one. 32 MiB is what the cuBLAS documentation gives for Hopper. */
  void *workspace = nullptr;
  const size_t workspace_bytes = (size_t)32 << 20;
  VX_CUDA_CHECK(cudaMalloc(&workspace, workspace_bytes));
  VX_CUBLAS_CHECK(cublasSetWorkspace(h, workspace, workspace_bytes));
  /* TF32, opt-in (VX_TF32=1): f32 GEMMs keep f32 storage and f32 accumulation
     but the tensor-core mma truncates input mantissas to 10 bits -- roughly
     8x the FP32 CUDA-core rate at ~3 decimal digits of input precision. An
     environment variable and not a default, because it changes the numbers of
     every routed f32 GEMM in the process, and a numbers change should be a
     decision the user made, not one a library upgrade made for them. */
  const char *tf32 = getenv("VX_TF32");
  if (tf32 && *tf32 && *tf32 != '0') {
    VX_CUBLAS_CHECK(cublasSetMathMode(h, CUBLAS_TF32_TENSOR_OP_MATH));
    fprintf(
        stderr,
        "[Vx CUDA] cuBLAS math mode: TF32 tensor ops (VX_TF32, device %d)\n",
        device);
  }
  handles.emplace(device, h);
  return h;
}

/// True when the pointer is already device-resident, so staging it would copy
/// memory that is where it needs to be. Host pointers are the common case
/// today; `.to_device()` produces the other.
bool is_device_ptr(const void *ptr) {
  if (!ptr) {
    return false;
  }
  cudaPointerAttributes attrs;
  cudaError_t err = cudaPointerGetAttributes(&attrs, ptr);
  if (err != cudaSuccess) {
    // An unregistered host pointer is reported as an error on some versions;
    // clear it so the next real error is not attributed to this call.
    cudaGetLastError();
    return false;
  }
  return attrs.type == cudaMemoryTypeDevice ||
         attrs.type == cudaMemoryTypeManaged;
}

cudaDataType_t cuda_dtype(int32_t dtype) {
  switch (dtype) {
  case VX_DTYPE_F32:
    return CUDA_R_32F;
  case VX_DTYPE_F64:
    return CUDA_R_64F;
  case VX_DTYPE_F16:
    return CUDA_R_16F;
  case VX_DTYPE_BF16:
    return CUDA_R_16BF;
  default:
    // vx_gemm_dtype_supported() gates every caller.
    fprintf(stderr, "[Vx CUDA] FATAL: unsupported GEMM element type %d\n",
            (int)dtype);
    abort();
  }
}

/// Per-dispatch device allocations, cached between dispatches.
///
/// A dispatch stages its operands and frees them again, and a program runs the
/// same shapes in a loop -- so the driver sees the same `cudaMalloc` and
/// `cudaFree` over and over. On an A100 that was ~5.7 ms of an 11.2 ms 2048^2
/// GEMM, 51%, against 1.06 ms for the cuBLAS call itself.
///
/// Only the staging buffers go through here, not `vx_plugin_transfer`: that one
/// is a placement the program asked for and lives until it is freed, whereas
/// these are scratch that exists for one dispatch. A remote worker stages its
/// operands the same way, so this is a fleet-side cost too, not only a local
/// one.
///
/// `VX_CUDA_POOL_MAX_MB=0` turns the cache off and restores the previous
/// behaviour exactly, which is the first thing to try if a dispatch ever
/// returns memory that looks like someone else's.
static vx::DevicePool<void *(*)(size_t), void (*)(void *, size_t)> &
device_pool() {
  static auto raw_alloc = [](size_t bytes) -> void * {
    void *p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
      cudaGetLastError();
      return nullptr;
    }
    return p;
  };
  static auto raw_free = [](void *p, size_t) { cudaFree(p); };
  static vx::DevicePool<void *(*)(size_t), void (*)(void *, size_t)> pool(
      raw_alloc, raw_free, vx::vx_pool_capacity_bytes());
  return pool;
}

/// A device-side operand, staged from host memory or borrowed in place.
///
/// Movable and not copyable, deliberately: a copy would leave two objects each
/// believing it owns the allocation, and the second destructor would free a
/// pointer the first already freed. Returning one by value is the normal case
/// here, and named-return elision is permitted rather than guaranteed.
struct DeviceBuffer {
  void *ptr = nullptr;
  int64_t row_stride = 0; // in elements
  bool owned = false;
  size_t bytes = 0;    // what to hand back to the pool; 0 when borrowed
  bool stream = false; // from `device_alloc` on a caller's stream, not the pool

  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;

  DeviceBuffer(DeviceBuffer &&other) noexcept
      : ptr(other.ptr), row_stride(other.row_stride), owned(other.owned),
        bytes(other.bytes), stream(other.stream) {
    other.ptr = nullptr;
    other.owned = false;
    other.bytes = 0;
  }

  DeviceBuffer &operator=(DeviceBuffer &&other) noexcept {
    if (this != &other) {
      release();
      ptr = other.ptr;
      row_stride = other.row_stride;
      owned = other.owned;
      bytes = other.bytes;
      stream = other.stream;
      other.ptr = nullptr;
      other.owned = false;
      other.bytes = 0;
    }
    return *this;
  }

  ~DeviceBuffer() { release(); }

  void release() {
    if (owned && ptr) {
      if (stream) {
        device_free(ptr);
      } else {
        device_pool().release(ptr, bytes);
      }
    }
  }
};

/// Make `rows x cols` elements available on the device. A device pointer is
/// used where it lies; a host one is copied into a packed buffer, so the device
/// row stride is `cols` whatever the host's padding was.
DeviceBuffer stage(const void *host_data, int64_t rows, int64_t cols,
                   int64_t row_stride, size_t elem_bytes) {
  DeviceBuffer buf;

  // An operand that lives on another machine cannot be staged from here.
  //
  // Falling back to the local path is safe exactly while every operand is
  // local. Once a dispatch has been routed to a worker, its results live there,
  // and a *later* dispatch that declines to route -- for any reason, including
  // a wire failure -- reaches this function holding a handle. The address is
  // minted non-canonical so the fault is immediate rather than silent, and it
  // is: a SIGSEGV inside cudaMemcpy2D, three frames below anything that names
  // the problem. This says it instead. It is still fatal, because there is no
  // correct way to continue, but the message identifies which side the memory
  // is on rather than leaving a backtrace through the driver.
  if (vx_remote_addr_is_handle((uint64_t)(uintptr_t)host_data)) {
    fprintf(stderr,
            "[Vx CUDA] FATAL: operand %p is a remote handle (worker %u), so "
            "this dispatch cannot run locally.\n"
            "          A dispatch declined to route while its operands were "
            "already on a worker (#348).\n",
            host_data, vx_remote_addr_worker((uint64_t)(uintptr_t)host_data));
    abort();
  }

  if (is_device_ptr(host_data)) {
    buf.ptr = const_cast<void *>(host_data);
    buf.row_stride = row_stride;
    buf.owned = false;
    return buf;
  }

  size_t width = (size_t)cols * elem_bytes;
  buf.bytes = (size_t)rows * width;
  if (recording()) {
    refuse_in_recording("Vx copied a tensor in host memory to the GPU");
  }
  if (caller_stream) {
    buf.stream = device_alloc(&buf.ptr, buf.bytes) == cudaSuccess;
    if (!buf.stream) {
      cudaGetLastError();
      buf.ptr = nullptr;
    }
  } else {
    buf.ptr = device_pool().acquire(buf.bytes);
  }
  if (!buf.ptr) {
    fprintf(stderr,
            "[Vx CUDA] FATAL: out of device memory staging %zu bytes "
            "(%lld x %lld).\n",
            buf.bytes, (long long)rows, (long long)cols);
    abort();
  }
  buf.owned = true;
  buf.row_stride = cols;
  if (caller_stream) {
    VX_CUDA_CHECK(cudaMemcpy2DAsync(
        buf.ptr, width, host_data, (size_t)row_stride * elem_bytes, width,
        (size_t)rows, cudaMemcpyHostToDevice, caller_stream));
  } else {
    VX_CUDA_CHECK(cudaMemcpy2D(buf.ptr, width, host_data,
                               (size_t)row_stride * elem_bytes, width,
                               (size_t)rows, cudaMemcpyHostToDevice));
  }
  return buf;
}

/// C = A * B on the device, all three row-major.
///
/// cuBLAS is column-major, and a row-major buffer read as column-major is its
/// own transpose. So computing C^T = B^T * A^T in cuBLAS terms -- swapping the
/// operands and the m/n extents, with no transpose flags -- leaves C correct
/// when read back row-major, and needs no repacking of any operand.
void gemm_on_device(int32_t dtype, int64_t m, int64_t n, int64_t k,
                    const DeviceBuffer &a, const DeviceBuffer &b, void *c_ptr,
                    int64_t c_row_stride) {
  cublasHandle_t handle = cublas_handle();
  VX_CUBLAS_CHECK(cublasSetStream(handle, caller_stream));
  int mi = (int)m, ni = (int)n, ki = (int)k;
  int lda = (int)a.row_stride, ldb = (int)b.row_stride, ldc = (int)c_row_stride;

  if (dtype == VX_DTYPE_F32) {
    const float alpha = 1.0f, beta = 0.0f;
    VX_CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, ni, mi, ki,
                                &alpha, (const float *)b.ptr, ldb,
                                (const float *)a.ptr, lda, &beta,
                                (float *)c_ptr, ldc));
    return;
  }

  if (dtype == VX_DTYPE_F64) {
    const double alpha = 1.0, beta = 0.0;
    VX_CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, ni, mi, ki,
                                &alpha, (const double *)b.ptr, ldb,
                                (const double *)a.ptr, lda, &beta,
                                (double *)c_ptr, ldc));
    return;
  }

  // f16 and bf16 accumulate in f32: the products of a 16-bit GEMM overflow and
  // lose precision far sooner than the inputs do, and f32 accumulation is what
  // the outlined kernel this stands in for would effectively do.
  const float alpha = 1.0f, beta = 0.0f;
  cudaDataType_t ct = cuda_dtype(dtype);
  VX_CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, ni, mi, ki,
                               &alpha, b.ptr, ct, ldb, a.ptr, ct, lda, &beta,
                               c_ptr, ct, ldc, CUBLAS_COMPUTE_32F,
                               CUBLAS_GEMM_DEFAULT));
}

/// Run a decoded plan. Returns false if it could not be run at all, in which
/// case the caller falls back to the outlined kernel.
bool run_gemm(const vx_gemm_plan &plan) {
  if (!cuda_available()) {
    return false;
  }

  size_t esz = vx_dtype_bytes(plan.dtype);
  if (esz == 0) {
    return false;
  }

  if (verbose()) {
    fprintf(stderr, "[Vx CUDA] GEMM %lldx%lldx%lld %s -> %s\n",
            (long long)plan.m, (long long)plan.n, (long long)plan.k,
            vx_dtype_name(plan.dtype),
            plan.out_kind == VX_GEMM_OUT_SLOT ? "slot" : "buffer");
  }

  DeviceBuffer a = stage(plan.a_data, plan.m, plan.k, plan.a_row_stride, esz);
  DeviceBuffer b = stage(plan.b_data, plan.k, plan.n, plan.b_row_stride, esz);

  // The result lands in device memory first whatever its destination: writing
  // straight into host memory would need it to be pinned, which nothing here
  // guarantees.
  DeviceBuffer c;
  bool out_is_device =
      plan.out_kind == VX_GEMM_OUT_BUFFER && is_device_ptr(plan.out_data);
  if (out_is_device) {
    c.ptr = plan.out_data;
    c.row_stride = plan.out_row_stride;
    c.owned = false;
  } else {
    VX_CUDA_CHECK(device_alloc(&c.ptr, (size_t)plan.m * (size_t)plan.n * esz));
    c.owned = true;
    c.stream = caller_stream != nullptr;
    c.row_stride = plan.n;
  }

  /* The same instrument the emitted kernels carry (VX_TIME_KERNEL): a routed
     GEMM is part of the same measured program, and a bench that mixes routed
     and emitted regions needs both on one clock -- device events, because the
     wall includes staging and the JIT. */
  const bool time_kernel = getenv("VX_TIME_KERNEL") != nullptr;
  if (time_kernel && recording()) {
    refuse_in_recording("VX_TIME_KERNEL waits for each kernel",
                        "Unset VX_TIME_KERNEL for a recording.");
  }
  cudaEvent_t t0 = nullptr, t1 = nullptr;
  if (time_kernel) {
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaEventRecord(t0, caller_stream);
  }
  gemm_on_device(plan.dtype, plan.m, plan.n, plan.k, a, b, c.ptr, c.row_stride);
  if (time_kernel) {
    cudaEventRecord(t1, caller_stream);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    fprintf(stderr, "[Vx CUDA] GEMM device time %.3f ms (%lldx%lldx%lld)\n", ms,
            (long long)plan.m, (long long)plan.n, (long long)plan.k);
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
  }
  started_kernel("a GEMM");

  if (out_is_device) {
    return true;
  }
  wait_for_kernels("Vx copied a GEMM result to host memory");

  size_t width = (size_t)plan.n * esz;
  if (plan.out_kind == VX_GEMM_OUT_SLOT) {
    // The kernel would have allocated its result and stored the descriptor
    // through the slot; standing in for it means doing both. The allocation
    // outlives this call by design -- the caller loads the descriptor out of
    // the slot and returns it -- and is freed on the same terms as the
    // kernel's own, which is to say by the program's allocator at exit.
    void *result = malloc((size_t)plan.m * width);
    if (!result) {
      fprintf(stderr, "[Vx CUDA] FATAL: out of memory for a %lldx%lld result\n",
              (long long)plan.m, (long long)plan.n);
      abort();
    }
    VX_CUDA_CHECK(cudaMemcpy(result, c.ptr, (size_t)plan.m * width,
                             cudaMemcpyDeviceToHost));
    vx_gemm_publish_slot(&plan, result);
    return true;
  }

  VX_CUDA_CHECK(cudaMemcpy2D(plan.out_data, (size_t)plan.out_row_stride * esz,
                             c.ptr, width, width, (size_t)plan.m,
                             cudaMemcpyDeviceToHost));
  return true;
}

} // namespace

/// One block of a dense copy of a strided device view, as vx_view_copy_blocks
/// gives it: one cudaMemcpy2D, so one column of a matrix is one call.
static void copy_block_to_host(void *ctx, uint64_t dense, uintptr_t view,
                               uint64_t width, uint64_t pitch,
                               uint64_t height) {
  VX_CUDA_CHECK(cudaMemcpy2D((char *)ctx + dense, width, (const void *)view,
                             pitch, width, height, cudaMemcpyDeviceToHost));
}

static void copy_block_to_device(void *ctx, uint64_t dense, uintptr_t view,
                                 uint64_t width, uint64_t pitch,
                                 uint64_t height) {
  VX_CUDA_CHECK(cudaMemcpy2D((void *)view, pitch, (const char *)ctx + dense,
                             width, width, height, cudaMemcpyHostToDevice));
}

extern "C" {

/// The model said the host may read this space, and we are about to hand out
/// memory it cannot read.
///
/// Reported here rather than left to fail later, because later is a host load
/// of a device pointer with nothing to connect it back to a declaration --
/// which is how it was found: a correct kernel, then a SIGSEGV inside
/// printMemrefF32, on a rented machine, with a program that compiles clean and
/// runs correctly wherever there is no device to stage onto.
///
/// A warning and not an abort, and the reason is what this can see rather than
/// how tidy the declarations are. It fires on a mismatch between the model and
/// the machine; the hazard is a host *read* of the result. A program may
/// declare a space host-readable, stage it here, and never read it from the
/// host -- safe, and what most of this repository's GPU programs actually do.
/// So this is a conservative over-approximation, and aborting on one kills
/// working programs that never commit the error. Re-declaring every model would
/// not change that.
///
/// The precise check is the compile-time one: E6003 at the host read, with a
/// `print`-specific diagnostic. This is the backstop for models that never
/// engaged it. Backstops warn; primary checks refuse. `VX_STRICT_SPACES=1` gets
/// the abort for anyone who wants their own build to hold the stricter line.
///
/// Why a model gets to be quiet about this at all: `Management::Cached` is the
/// `#[default]` in src/syntax/decl.rs, so a space that says nothing about
/// `managed:` claims movement may be implicit, which the checker reads as
/// host-reachable. The absence is not neutral, it is the permissive answer --
/// which is how this was found. Closing the class means either obliging a
/// device space to state `managed:` or flipping that default, neither of which
/// belongs behind this warning.
static void warn_space_access_contradiction(uint32_t topology_id,
                                            size_t bytes) {
  // Keyed by topology rather than a single latch: two spaces on two devices can
  // each be wrong in their own way, and one of them should not silence the
  // other.
  static std::unordered_map<uint32_t, bool> announced;
  const bool strict = getenv("VX_STRICT_SPACES") != nullptr;
  if (announced[topology_id] && !strict) {
    return;
  }
  announced[topology_id] = true;
  fprintf(stderr,
          "[Vx CUDA] staging %zu bytes onto topology %u as device memory, but "
          "the program's machine model says the host may read that space "
          "(`managed:` is absent or `cached`).\n"
          "  Nothing here can honour that: this is cudaMalloc memory. A host "
          "read of it -- `print` on the result, most likely -- will fault.\n"
          "  Declare the space `managed: explicit` and the compiler will "
          "require the transfer home, or keep the operands in a space the host "
          "can read.\n",
          bytes, topology_id);
  if (strict) {
    fprintf(stderr, "  VX_STRICT_SPACES is set; refusing to stage.\n");
    abort();
  }
}

void *vx_plugin_alloc_and_transfer(size_t bytes, void *host_ptr,
                                   uint32_t topology_id,
                                   uint32_t space_access) {
  /* Asked first, because a topology the manifest names is not this machine's
     to allocate in however capable this one is. */
  void *remote = nullptr;
  if (vx_routing_try_alloc(bytes, host_ptr, topology_id, &remote)) {
    return remote;
  }

  // A topology that names no device is host memory. The way home lowers to
  // exactly this call -- null source, topology 0 -- and its contract is
  // "allocate host memory and stop" (src/dialect/VxLowering.cpp). This path
  // used to fall through to `cudaMalloc` whenever a device existed, so the
  // "host" side of a fetch was device memory, the fetch quietly became a
  // device-to-device copy (unified addressing obliges), and the program
  // faulted the first time it looked at a result it had transferred back.
  // Invisible on a device-less box, which is the only place the way home had
  // run before Vx#377.
  if (!cuda_available() || gpu_index((int32_t)topology_id) < 0) {
    void *ptr = malloc(bytes);
    if (ptr && host_ptr) {
      memcpy(ptr, host_ptr, bytes);
    }
    return ptr;
  }

  // The topology is which device's memory the caller asked for, and honouring
  // it is the whole meaning of the parameter. It was discarded, so a buffer
  // "staged onto GPU 1" landed on whichever device happened to be current --
  // accidentally right while there was one GPU, and wrong in the first
  // configuration where the answer mattered (#346).
  select_device((int32_t)topology_id, "stage");

  // Past this point the answer is real device memory, so this is the first
  // moment the model's claim and the machine can be compared.
  if (space_access == VX_SPACE_ACCESS_HOST_READABLE) {
    warn_space_access_contradiction(topology_id, bytes);
  }

  void *device_ptr = nullptr;
  VX_CUDA_CHECK(device_alloc(&device_ptr, bytes));
  if (host_ptr) {
    if (recording()) {
      refuse_in_recording("Vx copied a tensor in host memory to the GPU");
    }
    if (caller_stream) {
      VX_CUDA_CHECK(cudaMemcpyAsync(device_ptr, host_ptr, bytes,
                                    cudaMemcpyHostToDevice, caller_stream));
    } else {
      VX_CUDA_CHECK(
          cudaMemcpy(device_ptr, host_ptr, bytes, cudaMemcpyHostToDevice));
    }
  }
  return device_ptr;
}

void *vx_plugin_alloc_and_transfer_async(size_t bytes, void *host_ptr,
                                         uint32_t topology_id,
                                         uint32_t space_access) {
  // A copy on the caller's stream is already in stream order, and a copy to
  // the host or to another machine has no device memory to wait for.
  if (!host_ptr || !cuda_available() || gpu_index((int32_t)topology_id) < 0 ||
      caller_stream || vx_routing_worker((int32_t)topology_id)) {
    return vx_plugin_alloc_and_transfer(bytes, host_ptr, topology_id,
                                        space_access);
  }
  select_device((int32_t)topology_id, "stage");
  if (space_access == VX_SPACE_ACCESS_HOST_READABLE) {
    warn_space_access_contradiction(topology_id, bytes);
  }
  forget_ended_copies();
  void *device_ptr = nullptr;
  VX_CUDA_CHECK(device_alloc(&device_ptr, bytes));
  cudaStream_t stream = copy_stream();
  copy_to_device_async(device_ptr, host_ptr, bytes, stream);
  cudaEvent_t event = nullptr;
  VX_CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
  VX_CUDA_CHECK(cudaEventRecord(event, stream));
  std::lock_guard<std::mutex> lock(copies_mutex);
  copies_in_flight[device_ptr] = {event, stream};
  return device_ptr;
}

void *vx_plugin_transfer_peer(void *src_device_ptr, uint32_t src_topology_id,
                              uint32_t dst_topology_id, size_t bytes) {
  void *routed = nullptr;
  if (vx_routing_try_peer(src_device_ptr, src_topology_id, dst_topology_id,
                          bytes, &routed)) {
    return routed;
  }
  // No device, or a buffer that never reached one: both topologies name the
  // same host memory, so the movement is a copy. Keeping this path means a
  // disaggregated program is still correct on a machine with no GPUs, which is
  // the property the rest of this ABI already has.
  if (!cuda_available() || !is_device_ptr(src_device_ptr)) {
    vx_routing_refuse_handle("a peer handoff", src_device_ptr, src_topology_id);
    void *dst = malloc(bytes);
    if (dst && src_device_ptr) {
      memcpy(dst, src_device_ptr, bytes);
    }
    return dst;
  }

  int src = gpu_index((int32_t)src_topology_id);
  int dst = gpu_index((int32_t)dst_topology_id);
  if (src < 0 || dst < 0) {
    // This entry point exists to move between two GPUs. A topology that is not
    // one has no device index to copy between, and guessing which device was
    // meant is exactly the class of silence this change removes.
    fprintf(stderr,
            "[Vx CUDA] FATAL: peer transfer between topologies %u and %u, "
            "which are not both GPUs\n",
            src_topology_id, dst_topology_id);
    abort();
  }

  // Allocate in the destination's memory, then copy into it. `cudaMemcpyPeer`
  // needs no peer access enabled and no P2P path to exist: where NVLink or a
  // PCIe switch route allows a direct copy it takes it, and otherwise it stages
  // through the host itself. One call is therefore correct on an NVLink pod and
  // on a PCIe-only one, which matters because a rented pod does not say which
  // it gave you.
  finish_copy_into(src_device_ptr);
  select_device((int32_t)dst_topology_id, "peer");
  void *dst_ptr = nullptr;
  VX_CUDA_CHECK(device_alloc(&dst_ptr, bytes));
  if (caller_stream) {
    VX_CUDA_CHECK(cudaMemcpyPeerAsync(dst_ptr, dst, src_device_ptr, src, bytes,
                                      caller_stream));
  } else {
    VX_CUDA_CHECK(cudaMemcpyPeer(dst_ptr, dst, src_device_ptr, src, bytes));
  }

  if (verbose()) {
    fprintf(stderr, "[Vx CUDA] peer %d -> %d, %zu bytes\n", src, dst, bytes);
  }
  return dst_ptr;
}

/// The bytes of dynamic shared memory that a launch of the payload's kernel
/// passes: its `shared=` field, or 0.
static unsigned dynamic_shared_bytes(const void *payload, size_t payload_size) {
  const char *field = vx_payload_field(payload, payload_size, "shared=");
  return field ? (unsigned)strtoul(field, nullptr, 10) : 0;
}

/// Whether a launch of the payload's kernel may start while the kernel before
/// it on the stream still runs (programmatic dependent launch). The kernel must
/// wait for that kernel itself: vxc gives it the wait and the payload field
/// `waits_for_earlier_kernels=` with `VX_GPU_PDL=1`. The program asks for the
/// early start with `VX_CUDA_PDL=1`.
/* The driver refused to start a kernel early once in this run. */
static std::atomic<bool> early_refused{false};

static bool starts_early(const void *payload, size_t payload_size) {
  static const bool asked = [] {
    const char *on = getenv("VX_CUDA_PDL");
    return on && strcmp(on, "1") == 0;
  }();
  if (!asked || early_refused.load(std::memory_order_relaxed) ||
      !vx_payload_field(payload, payload_size, "waits_for_earlier_kernels="))
    return false;
  if (driver().LaunchKernelEx)
    return true;
  static std::once_flag said;
  std::call_once(said, [] {
    fprintf(stderr, "[Vx CUDA] VX_CUDA_PDL=1 needs a CUDA 12 driver or later. "
                    "Each kernel starts after the kernel before it ends.\n");
  });
  return false;
}

/// Whether the payload's image is PTX. A payload from before `format=` has
/// only PTX.
static bool is_ptx(const void *payload, size_t payload_size) {
  const char *format = vx_payload_field(payload, payload_size, "format=");
  return !format || strcmp(format, "ptx") == 0;
}

/// Run the kernel the payload carries, on this device.
///
/// The compiler compiles every self-contained device region to PTX and puts it
/// in the dispatch payload (#251), so a region no vendor library can stand in
/// for is no longer a region this backend has to refuse. `kind=matmul` still
/// goes to cuBLAS -- it is measured faster than anything emitted here, and this
/// is only reached once that route has declined.
///
/// Returns false when there is no image or it cannot be used, which leaves the
/// caller's existing refusal in place rather than replacing one diagnostic with
/// a worse one.
bool run_device_image(const void *payload, size_t payload_size,
                      void **device_args, const int32_t *arg_tags,
                      int64_t num_args) {
  const char *image = vx_payload_field(payload, payload_size, "image=");
  const char *kernel_name = static_cast<const char *>(payload);
  if (!image || !*image || !cuda_available()) {
    return false;
  }

  /* A module belongs to a context, and this process may serve more than one
     device, so a loaded function is only reusable on the device it was loaded
     for. Keyed by both, because keying by name alone hands GPU 1 a function
     belonging to GPU 0's context -- which fails at launch rather than
     silently, but fails a long way from the cause. The key also has the
     library that holds the payload, because two libraries can use the same
     kernel name. */
  struct Loaded {
    CUfunction fn;
    /* The parameters that the entry declares, read from the image once. */
    int params;
    /* The `.align` of each parameter, also read once. */
    std::vector<long> align;
    /* The kernel with its Vx function and line, for messages. */
    std::string label;
  };
  static std::unordered_map<std::string, Loaded> loaded;
  /* Tasks (#1863) can dispatch from several threads at once. */
  static std::mutex loaded_mutex;
  std::unique_lock<std::mutex> lock(loaded_mutex);

  int device = 0;
  cudaGetDevice(&device);
  char library[32];
  snprintf(library, sizeof library, "%p", vx_payload_library(payload));
  const std::string key =
      std::string(kernel_name) + "@" + std::to_string(device) + "@" + library;

  CUfunction fn = nullptr;
  int declared = 0;
  std::vector<long> align;
  /* The entry in `loaded` keeps the text, so the pointer stays valid. */
  const char *label = nullptr;
  auto found = loaded.find(key);
  if (found != loaded.end()) {
    fn = found->second.fn;
    declared = found->second.params;
    align = found->second.align;
    label = found->second.label.c_str();
  } else {
    const std::string first = label_of(payload, payload_size);
    label = first.c_str();
    if (recording()) {
      char what[256];
      snprintf(what, sizeof what,
               "The first call of %s loaded its kernel image", label);
      refuse_in_recording(what, "Call the function once before the recording.");
    }
    /* The driver API needs a current context. The runtime API creates the
       primary one lazily, and this is the idiom that forces it: without it
       cuModuleLoadData returns CUDA_ERROR_INVALID_CONTEXT on a dispatch that
       happens to be the first CUDA call of the process. */
    cudaFree(nullptr);

    CUmodule mod = nullptr;
    /* PTX, so the driver JITs it here -- once per process per device, which is
       why this is cached rather than done per dispatch. The cost buys an image
       that needs no `ptxas` anywhere and stays loadable on a newer device.

       VX_MAXRREG caps the per-thread registers the JIT may use. The knob
       exists because ptxas took a split-K kernel to 255 registers
       -- the architectural ceiling, with spill traffic in the hot chain -- and
       the register/occupancy trade is a measurement, not a guess: a cap buys
       resident warps at the price of more spills, and only the device clock
       says which side wins. */
    CUresult rc;
    const char *maxrreg = getenv("VX_MAXRREG");
    if (maxrreg && *maxrreg) {
      unsigned int cap = (unsigned int)atoi(maxrreg);
      CUjit_option opts[1] = {CU_JIT_MAX_REGISTERS};
      void *vals[1] = {(void *)(uintptr_t)cap};
      rc = driver().ModuleLoadDataEx(&mod, image, 1, opts, vals);
      if (verbose()) {
        fprintf(stderr, "[Vx CUDA] JIT register cap: %u (VX_MAXRREG)\n", cap);
      }
    } else {
      rc = driver().ModuleLoadData(&mod, image);
    }
    if (rc != CUDA_SUCCESS) {
      const char *name = nullptr;
      driver().GetErrorName(rc, &name);
      // A launch does not wait for the GPU, so a fault of an earlier kernel
      // shows up here, at the next call to the driver.
      if (rc == CUDA_ERROR_ILLEGAL_ADDRESS || rc == CUDA_ERROR_LAUNCH_FAILED ||
          rc == CUDA_ERROR_MISALIGNED_ADDRESS ||
          rc == CUDA_ERROR_ILLEGAL_INSTRUCTION ||
          rc == CUDA_ERROR_HARDWARE_STACK_ERROR ||
          rc == CUDA_ERROR_INVALID_ADDRESS_SPACE ||
          rc == CUDA_ERROR_INVALID_PC || rc == CUDA_ERROR_ASSERT) {
        fprintf(stderr,
                "[Vx CUDA] FATAL: an earlier kernel failed on the GPU: %s.\n"
                "          The error showed when the device image for %s "
                "loaded. A common cause\n"
                "          is a kernel that uses memory the GPU cannot reach, "
                "such as a pointer to\n"
                "          host memory.\n",
                name ? name : "?", label);
        abort();
      }
      fprintf(stderr,
              "[Vx CUDA] FATAL: the device image for %s did not load: %s.\n"
              "          It was compiled for %s. A known cause is an "
              "unresolved `__nv_` symbol\n"
              "          (libdevice was not linked -- set VX_LIBDEVICE).\n",
              label, name ? name : "?",
              vx_payload_field(payload, payload_size, "chip=")
                  ? vx_payload_field(payload, payload_size, "chip=")
                  : "sm_80");
      abort();
    }
    rc = driver().ModuleGetFunction(&fn, mod, kernel_name);
    if (rc != CUDA_SUCCESS) {
      fprintf(stderr,
              "[Vx CUDA] FATAL: the device image loaded but has no entry "
              "named %s.\n",
              label);
      abort();
    }
    /* Dynamic shared memory over 48 KiB needs the kernel's permission, given
       once (#1984). */
    const unsigned shared = dynamic_shared_bytes(payload, payload_size);
    if (shared > 48 * 1024) {
      rc = driver().FuncSetAttribute(
          fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, (int)shared);
      if (rc != CUDA_SUCCESS) {
        int most = 0;
        cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin,
                               device);
        const char *name = nullptr;
        driver().GetErrorName(rc, &name);
        fprintf(stderr,
                "[Vx CUDA] FATAL: %s needs %u bytes of shared memory, and GPU "
                "%d gives a block at most %d: %s.\n",
                label, shared, device, most, name ? name : "?");
        abort();
      }
    }
    declared = vx_launch_entry_param_count(image, kernel_name);
    align.assign(declared > 0 ? declared : 0, 0);
    vx_launch_param_aligns(image, kernel_name, align.data(), (int)align.size());
    found = loaded.emplace(key, Loaded{fn, declared, align, first}).first;
    label = found->second.label.c_str();
  }
  lock.unlock();

  vx_launch_params params;
  if (!vx_launch_build_params(device_args, arg_tags, num_args, &params)) {
    /* Not fatal: a slot output is the one argument shape that cannot be
       marshalled, and that is a known gap rather than a broken program. The
       caller's refusal says so. */
    if (verbose()) {
      fprintf(stderr,
              "[Vx CUDA] %s has an argument this path cannot marshal (a "
              "publication slot); not launching\n",
              label);
    }
    return false;
  }

  /* The signature is right here in the image, so there is no reason to launch
     on faith. `cuLaunchKernel` cannot check a parameter array against the
     kernel it launches: too few, and the kernel reads parameters that were
     never written, which is a wrong answer rather than an error. */
  if (declared != params.count) {
    fprintf(stderr,
            "[Vx CUDA] FATAL: %s declares %d parameters and its arguments "
            "produced %d.\n"
            "          Launching would read past what was supplied. The "
            "compiler's idea of\n"
            "          this kernel's signature and the runtime's have "
            "diverged (#251).\n",
            label, declared, params.count);
    abort();
  }

  const int misaligned =
      vx_launch_misaligned(&params, align.data(), (int)align.size());
  if (misaligned >= 0) {
    uintptr_t at;
    memcpy(&at, params.params[misaligned], sizeof at);
    /* The argument that the PTX parameter is a field of, counted from 0. */
    int64_t arg = 0;
    for (int first = 0; arg < num_args; ++arg) {
      first += vx_launch_param_width(arg_tags[arg]);
      if (misaligned < first)
        break;
    }
    fprintf(stderr,
            "[Vx CUDA] FATAL: argument %lld of %s is at address %p. The "
            "machine file\n"
            "          gives its memory space `alignment: %ld B`, and the "
            "address is not a\n"
            "          multiple of %ld. A tensor view over memory from "
            "elsewhere must start\n"
            "          at a multiple of the alignment of its space.\n",
            (long long)arg, label, (void *)at, align[misaligned],
            align[misaligned]);
    abort();
  }

  /* One thread by default. Nothing in a serial region indexes by thread --
     the outliner produces a serial loop nest -- so a wider launch would run
     the whole computation once per thread over the same output and race.

     `launch=` changes that: it is the trip count of a loop the frontend
     proved disjoint and the device pipeline grid-strided (#251). A strided
     kernel is correct under ANY configuration -- each thread walks
     gtid, gtid+stride, ... -- so the field is a sizing hint with a
     correctness floor. One iteration per thread up to a block of 128, then
     enough blocks to cover the rest; the grid stride absorbs any remainder
     and any cap. */
  unsigned grid = 1, block = 1;
  unsigned shape[3] = {1, 1, 1};
  char why[160];
  const int set_by_program =
      vx_launch_shape(payload, payload_size, device_args, arg_tags, num_args,
                      shape, &block, why, sizeof why);
  if (set_by_program < 0) {
    fprintf(stderr, "[Vx CUDA] FATAL: %s: %s\n", label, why);
    abort();
  }
  if (set_by_program) {
    grid = shape[0];
  } else {
    long t = 0;
    long trip = vx_launch_trip(payload, payload_size, device_args, arg_tags,
                               num_args, &t);
    if (trip < 0 || t < 0) {
      fprintf(stderr,
              "[Vx CUDA] FATAL: %s: `launch=` names a launch value that is "
              "not an i32\n",
              label);
      abort();
    }
    if (t != 0) {
      /* Two-level "B,T" (Vx#379): B is a block count -- the block loop
         strides by gridDim, so capping it is correct, not lossy -- and T is
         the block shape the compiler suggested. */
      if (trip > 0 && t > 0) {
        grid = trip > 4096 ? 4096u : (unsigned)trip;
        block = t > 1024 ? 1024u : (unsigned)t;
      }
    } else if (trip > 1) {
      block = trip < 128 ? (unsigned)trip : 128u;
      unsigned long need = ((unsigned long)trip + block - 1) / block;
      grid = need > 4096 ? 4096u : (unsigned)need;
    }
  }
  /* Device-side timing, on request. Wall clock cannot see this kernel any
     more: at 128 blocks a sweep's whole device time is ~50 ms under
     ~300 ms of rented-pod host jitter, and one outlier fit a NEGATIVE
     per-K slope. CUDA events are stamped by the device, so they are immune
     to everything the host does between enqueue and sync. */
  const bool time_kernel = getenv("VX_TIME_KERNEL") != nullptr;
  if (time_kernel && recording()) {
    refuse_in_recording("VX_TIME_KERNEL waits for each kernel",
                        "Unset VX_TIME_KERNEL for a recording.");
  }
  cudaEvent_t t0 = nullptr, t1 = nullptr;
  if (time_kernel) {
    /* The occupancy the DRIVER computed for this function as it will actually
       launch -- not what ptxas said offline. The 108-vs-109-block cliff on the
       A100 said one block per SM; this is the number that says whether that is
       the driver's decision or contention, without a profiler (rented pods
       refuse the performance counters: ERR_NVGPUCTRPERM). */
    int resident = 0;
    if (driver().OccupancyMaxActiveBlocksPerMultiprocessor(
            &resident, fn, (int)block, 0) == CUDA_SUCCESS) {
      fprintf(stderr,
              "[Vx CUDA] %s occupancy: %d block(s) of %u threads per SM\n",
              label, resident, block);
    }
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaEventRecord(t0, caller_stream);
  }
  CUresult rc = CUDA_SUCCESS;
  bool plain = true;
  const char *early_error = nullptr;
  if (starts_early(payload, payload_size)) {
    CUlaunchAttribute early{};
    early.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
    early.value.programmaticStreamSerializationAllowed = 1;
    CUlaunchConfig config{};
    config.gridDimX = grid;
    config.gridDimY = shape[1];
    config.gridDimZ = shape[2];
    config.blockDimX = block;
    config.blockDimY = 1;
    config.blockDimZ = 1;
    config.sharedMemBytes = dynamic_shared_bytes(payload, payload_size);
    config.hStream = (CUstream)caller_stream;
    config.attrs = &early;
    config.numAttrs = 1;
    rc = driver().LaunchKernelEx(&config, fn, params.params, nullptr);
    plain = rc != CUDA_SUCCESS;
    if (plain) {
      // A plain launch is still correct: the wait in the kernel then finds
      // the kernels before it ended.
      early_refused.store(true, std::memory_order_relaxed);
      driver().GetErrorName(rc, &early_error);
      early_error = early_error ? early_error : "?";
      static std::once_flag said;
      std::call_once(said, [&] {
        fprintf(stderr,
                "[Vx CUDA] VX_CUDA_PDL=1: the driver refused to start %s "
                "early: %s. From now on, each kernel starts after the kernel "
                "before it ends.\n",
                label, early_error);
      });
    }
  }
  if (plain) {
    rc = driver().LaunchKernel(fn, grid, shape[1], shape[2], block, 1, 1,
                               dynamic_shared_bytes(payload, payload_size),
                               (CUstream)caller_stream, params.params, nullptr);
  }
  if (rc != CUDA_SUCCESS) {
    const char *name = nullptr;
    driver().GetErrorName(rc, &name);
    fprintf(stderr, "[Vx CUDA] FATAL: launching %s failed: %s\n", label,
            name ? name : "?");
    if (early_error) {
      fprintf(stderr,
              "          Before that, the driver refused to start it early "
              "(VX_CUDA_PDL=1): %s.\n",
              early_error);
    }
    abort();
  }
  started_kernel(label);

  if (time_kernel) {
    cudaEventRecord(t1, caller_stream);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    /* Always printed when asked for, independent of verbose(): asking to time
       the kernel IS asking for this line, and a harness greps for it. */
    fprintf(stderr, "[Vx CUDA] %s device time %.3f ms (%ux%u threads)\n",
            kernel_name, ms, grid, block);
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
  }

  if (verbose()) {
    fprintf(stderr,
            "[Vx CUDA] %s ran on GPU %d from its own image "
            "(%d params, %ux%u threads)\n",
            label, device, params.count, grid, block);
  }
  return true;
}

uint64_t vx_plugin_dispatch_async(const void *binary_payload,
                                  size_t payload_size, void **device_args,
                                  const int32_t *arg_tags, int64_t num_args) {
  const char *kernel_name = static_cast<const char *>(binary_payload);
  auto label = [&] { return label_of(binary_payload, payload_size); };

  if (vx_routing_try_dispatch(binary_payload, payload_size, device_args,
                              arg_tags, num_args)) {
    return 1;
  }

  // The kernel and every copy below wait for the copies of `transfer_async`
  // into the operands. They all go on the caller's stream.
  if (cuda_available()) {
    for (int64_t i = 0; i < num_args; ++i) {
      if (VX_ABI_KIND(arg_tags[i]) != VX_ABI_KIND_MEMREF || !device_args[i]) {
        continue;
      }
      void *desc = *(void **)device_args[i];
      if (desc && VX_ABI_IS_SLOT(arg_tags[i])) {
        desc = vx_memref_aligned(desc);
      }
      if (desc) {
        stream_waits_for_copy(caller_stream, vx_memref_aligned(desc));
      }
    }
  }

  vx_gemm_plan plan;
  if (vx_gemm_plan_decode(binary_payload, payload_size, device_args, arg_tags,
                          num_args, &plan)) {
    if (cuda_available()) {
      select_device(vx_payload_topology(binary_payload, payload_size),
                    "dispatch");
    }
    if (run_gemm(plan)) {
      return 1;
    }
  } else if (vx_payload_field(binary_payload, payload_size, "image=") &&
             is_ptx(binary_payload, payload_size)) {
    /* Not a matmul, but the compiler emitted a kernel for it. This is the case
       the header of this file said had to run on the host and could not. An
       image for another GPU, such as MSL, runs on the host as if it had none.
     */
    if (cuda_available()) {
      select_device(vx_payload_topology(binary_payload, payload_size),
                    "dispatch");
    }
    if (run_device_image(binary_payload, payload_size, device_args, arg_tags,
                         num_args)) {
      return 1;
    }
  } else if (verbose()) {
    const char *kind = vx_payload_field(binary_payload, payload_size, "kind=");
    fprintf(stderr, "[Vx CUDA] %s (kind=%s) not routed; running on the host\n",
            label().c_str(), kind ? kind : "<unclassified>");
  }

  // A kernel that is not routed runs here, on the host. That is safe exactly
  // while its operands are host memory -- and `transfer(x, Memory::GPU_HBM)`
  // is precisely the construct that makes them not be.
  //
  // The header of this file claims a refusal to route "costs performance and
  // never correctness". That is true for a program whose tensors live in host
  // memory and false for one that declares a memory hierarchy and moves into
  // it. tests/backend/pass/placed_kernel_four_operands.vx does the second: it
  // transfers Q, K, V and O into GPU_HBM and then runs a fused online-softmax
  // loop, which is not a GEMM and is not classified as one. On a machine
  // without this plugin the transfer is a no-op, the pointers stay host
  // pointers, and the test passes -- which is why it passes in CI. On a machine
  // with a GPU the loop dereferences device memory and the process dies inside
  // the outlined kernel, three frames below anything that names the reason.
  //
  // So each operand in device memory is copied to the host for the call, and
  // copied back after it. vx_view_copy.h plans the copies: views that share
  // memory share one copy, and a copy holds only the bytes its views reach.
  //
  // The descriptor argument i refers to, or null. A slot holds a pointer to
  // one.
  auto arg_desc = [&](int64_t i) -> void * {
    if (VX_ABI_KIND(arg_tags[i]) != VX_ABI_KIND_MEMREF || !device_args[i]) {
      return nullptr;
    }
    void *desc = *(void **)device_args[i];
    if (desc && VX_ABI_IS_SLOT(arg_tags[i])) {
      desc = vx_memref_aligned(desc);
    }
    return desc;
  };
  std::vector<vx_view_copy> views;
  std::vector<int64_t> view_arg; // the argument of each view
  for (int64_t i = 0; i < num_args; ++i) {
    void *desc = arg_desc(i);
    if (!desc) {
      continue;
    }
    void *aligned = vx_memref_aligned(desc);
    if (!aligned || !is_device_ptr(aligned)) {
      continue;
    }
    vx_view_copy v = {};
    v.desc = desc;
    v.rank = (int32_t)VX_ABI_RANK(arg_tags[i]);
    v.elem = (int32_t)VX_ABI_ELEM(arg_tags[i]);
    views.push_back(v);
    view_arg.push_back(i);
  }
  std::vector<vx_copy_span> spans(views.size());
  int64_t num_spans = 0, bad = 0;
  if (!vx_view_copy_plan(views.data(), (int64_t)views.size(), spans.data(),
                         &num_spans, &bad)) {
    fprintf(stderr,
            "[Vx CUDA] FATAL: argument %lld of %s has the offset %lld, and "
            "its view does not fit in the address space\n",
            (long long)view_arg[bad], label().c_str(),
            (long long)vx_memref_offset(views[bad].desc));
    abort();
  }
  if (num_spans > 0) {
    wait_for_kernels("Vx copied a tensor to host memory to run a region on "
                     "the CPU");
  }
  for (int64_t s = 0; s < num_spans; ++s) {
    vx_copy_span &span = spans[s];
    span.copy = malloc(span.bytes);
    if (!span.copy) {
      fprintf(stderr,
              "[Vx CUDA] FATAL: out of host memory copying %llu bytes "
              "for %s\n",
              (unsigned long long)span.bytes, label().c_str());
      abort();
    }
    if (span.view >= 0) {
      vx_view_copy_blocks(&views[span.view], copy_block_to_host, span.copy);
    } else {
      VX_CUDA_CHECK(cudaMemcpy(span.copy, (const void *)span.start, span.bytes,
                               cudaMemcpyDeviceToHost));
    }
    if (verbose()) {
      fprintf(stderr,
              "[Vx CUDA] %s runs on the host; %llu bytes are copied from "
              "device memory and back\n",
              label().c_str(), (unsigned long long)span.bytes);
    }
  }
  vx_view_copy_point_at(views.data(), (int64_t)views.size(), spans.data());

  vx_host_refuse_coop(binary_payload, payload_size, "CUDA");
  void *kernel = vx_host_kernel_symbol(kernel_name);
  if (!kernel) {
    fprintf(stderr, "[Vx CUDA] FATAL: outlined kernel %s not found\n",
            label().c_str());
    abort();
  }
  if (!vx_host_call_kernel(
          kernel, device_args, arg_tags, num_args,
          vx_host_worker_count_for(binary_payload, payload_size, device_args,
                                   arg_tags, num_args),
          vx_host_flushes_subnormals(binary_payload, payload_size))) {
    fprintf(stderr, "[Vx CUDA] FATAL: could not build a call for %s\n",
            label().c_str());
    abort();
  }
  for (int64_t s = 0; s < num_spans; ++s) {
    if (spans[s].view >= 0) {
      vx_view_copy_blocks(&views[spans[s].view], copy_block_to_device,
                          spans[s].copy);
    } else {
      VX_CUDA_CHECK(cudaMemcpy((void *)spans[s].start, spans[s].copy,
                               spans[s].bytes, cudaMemcpyHostToDevice));
    }
  }
  // A region that ends in an operand publishes that operand's descriptor, so
  // every descriptor still pointing at a copy gets the device memory back.
  std::vector<void *> descs;
  std::vector<int32_t> ranks;
  for (int64_t i = 0; i < num_args; ++i) {
    descs.push_back(arg_desc(i));
    ranks.push_back((int32_t)VX_ABI_RANK(arg_tags[i]));
  }
  vx_view_copy_restore(views.data(), (int64_t)views.size(), spans.data(),
                       descs.data(), ranks.data(), (int64_t)descs.size());
  for (int64_t s = 0; s < num_spans; ++s) {
    free(spans[s].copy);
  }
  return 1;
}

uint64_t vx_plugin_dispatch_async_flat(float *xout, float *x, float *w, int n,
                                       int d) {
  // The flat path's matvec: xout[i] = sum_j w[i * n + j] * x[j] (#31). Read
  // column-major, the row-major w is its own transpose, so one transposed GEMV
  // computes it with no repacking.
  if (!cuda_available() || n <= 0 || d <= 0) {
    for (int i = 0; i < d; ++i) {
      float acc = 0.0f;
      for (int j = 0; j < n; ++j) {
        acc += w[i * n + j] * x[j];
      }
      xout[i] = acc;
    }
    return 1;
  }

  for (void *operand : {(void *)xout, (void *)x, (void *)w}) {
    stream_waits_for_copy(caller_stream, operand);
  }
  const float alpha = 1.0f, beta = 0.0f;
  DeviceBuffer dw = stage(w, d, n, n, sizeof(float));
  DeviceBuffer dx = stage(x, 1, n, n, sizeof(float));

  DeviceBuffer dy;
  bool out_is_device = is_device_ptr(xout);
  if (out_is_device) {
    dy.ptr = xout;
  } else {
    VX_CUDA_CHECK(device_alloc(&dy.ptr, (size_t)d * sizeof(float)));
    dy.owned = true;
    dy.stream = caller_stream != nullptr;
  }

  VX_CUBLAS_CHECK(cublasSetStream(cublas_handle(), caller_stream));
  VX_CUBLAS_CHECK(cublasSgemv(cublas_handle(), CUBLAS_OP_T, n, d, &alpha,
                              (const float *)dw.ptr, n, (const float *)dx.ptr,
                              1, &beta, (float *)dy.ptr, 1));
  started_kernel("a matrix-vector product");

  if (!out_is_device) {
    wait_for_kernels("Vx copied a matrix-vector product to host memory");
    VX_CUDA_CHECK(cudaMemcpy(xout, dy.ptr, (size_t)d * sizeof(float),
                             cudaMemcpyDeviceToHost));
  }
  return 1;
}

void vx_plugin_await_future(uint64_t future_id) {
  // One future for each GPU: the kernels that it started.
  (void)future_id;
  wait_for_kernels("Vx waited for a GPU region to finish");
}

int32_t vx_plugin_transfer_device_to_host(void *device_ptr, void *host_ptr,
                                          size_t bytes, uint32_t topology_id) {
  if (vx_routing_try_fetch(device_ptr, host_ptr, bytes, topology_id)) {
    return 1;
  }
  // Before `is_device_ptr`, which answers "no" for a handle -- the driver has
  // never seen that address -- and would send this to the memcpy below.
  vx_routing_refuse_handle("a read-back", device_ptr, topology_id);
  if (is_device_ptr(device_ptr)) {
    // Unified addressing lets the driver infer the device from the pointer, so
    // this would mostly work without the parameter. It names the device anyway,
    // because the ABI is the contract a non-CUDA backend implements and nothing
    // guarantees that backend can infer anything from an address (#346).
    select_device((int32_t)topology_id, "fetch");
    finish_copy_into(device_ptr);
    wait_for_kernels("Vx copied a tensor to host memory");
    VX_CUDA_CHECK(
        cudaMemcpy(host_ptr, device_ptr, bytes, cudaMemcpyDeviceToHost));
  } else {
    memcpy(host_ptr, device_ptr, bytes);
  }
  return 1;
}

void vx_plugin_free(void *device_ptr, uint32_t topology_id) {
  if (!device_ptr) {
    return;
  }
  if (vx_routing_try_free(device_ptr, topology_id)) {
    return;
  }
  vx_routing_refuse_handle("a free", device_ptr, topology_id);
  if (is_device_ptr(device_ptr)) {
    select_device((int32_t)topology_id, "free");
    device_free(device_ptr);
  } else {
    free(device_ptr);
  }
}

void vx_plugin_release_future(uint64_t future_id) { (void)future_id; }

/// A tensor map (`CUtensorMap`) in device memory for a `lanes::copy_async`
/// that copies with TMA, or 0. With 0, the kernel copies with `cp.async`. 0
/// comes when there is no device, when the driver has no
/// `cuTensorMapEncodeTiled`, or when the tensor breaks one of its rules: a
/// start at a multiple of 16 bytes, rows of a multiple of 16 bytes, and a last
/// dimension with a stride of 1. `dims`, `strides` (in elements) and `box`
/// start with the outermost dimension, as in the memref. This keeps each map,
/// so a kernel in a loop makes each one once.
int64_t vx_plugin_tensor_map(int64_t base, int64_t rank, int64_t elem_bytes,
                             int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                             int64_t d4, int64_t s0, int64_t s1, int64_t s2,
                             int64_t s3, int64_t s4, int64_t b0, int64_t b1,
                             int64_t b2, int64_t b3, int64_t b4) {
  const int64_t dims[5] = {d0, d1, d2, d3, d4};
  const int64_t strides[5] = {s0, s1, s2, s3, s4};
  const int64_t box[5] = {b0, b1, b2, b3, b4};
  if (!cuda_available() || rank < 1 || rank > 5 ||
      (elem_bytes != 2 && elem_bytes != 4 && elem_bytes != 8) ||
      base % 16 != 0 || strides[rank - 1] != 1 ||
      !is_device_ptr(reinterpret_cast<void *>(base)))
    return 0;
  const DriverApi *api = load_driver_api();
  if (!api || !api->TensorMapEncodeTiled)
    return 0;
  // cuTensorMapEncodeTiled takes the innermost dimension first, and the
  // strides of the other dimensions in bytes.
  cuuint64_t global_dim[5], global_strides[4];
  cuuint32_t box_dim[5], element_strides[5];
  for (int64_t r = 0; r < rank; ++r) {
    const int64_t d = rank - 1 - r;
    if (dims[d] < 1 || box[d] < 1 || box[d] > 256)
      return 0;
    global_dim[r] = static_cast<cuuint64_t>(dims[d]);
    box_dim[r] = static_cast<cuuint32_t>(box[d]);
    element_strides[r] = 1;
    if (r > 0) {
      const int64_t stride = strides[d] * elem_bytes;
      if (stride % 16 != 0)
        return 0;
      global_strides[r - 1] = static_cast<cuuint64_t>(stride);
    }
  }
  CUtensorMap map;
  const CUresult rc = api->TensorMapEncodeTiled(
      &map,
      elem_bytes == 2   ? CU_TENSOR_MAP_DATA_TYPE_UINT16
      : elem_bytes == 4 ? CU_TENSOR_MAP_DATA_TYPE_UINT32
                        : CU_TENSOR_MAP_DATA_TYPE_UINT64,
      static_cast<cuuint32_t>(rank), reinterpret_cast<void *>(base), global_dim,
      global_strides, box_dim, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE,
      CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (rc != CUDA_SUCCESS)
    return 0;
  int device = 0;
  VX_CUDA_CHECK(cudaGetDevice(&device));
  std::string key(reinterpret_cast<const char *>(&map), sizeof(map));
  key.append(reinterpret_cast<const char *>(&device), sizeof(device));
  static std::mutex maps_mutex;
  static std::unordered_map<std::string, void *> maps;
  std::lock_guard<std::mutex> lock(maps_mutex);
  void *&on_device = maps[key];
  if (!on_device) {
    VX_CUDA_CHECK(cudaMalloc(&on_device, sizeof(map)));
    VX_CUDA_CHECK(
        cudaMemcpy(on_device, &map, sizeof(map), cudaMemcpyHostToDevice));
  }
  return reinterpret_cast<int64_t>(on_device);
}

/// Sets the CUDA stream for Vx's GPU work on the calling thread (#1986). Null
/// gives back the legacy default stream. See docs/lang/abi.md section 3.6.
void vx_cuda_set_stream(void *stream) {
  caller_stream = static_cast<cudaStream_t>(stream);
}

/// The stream that `vx_cuda_set_stream` set on the calling thread, or null.
void *vx_cuda_get_stream(void) { return caller_stream; }

/// This process's rank in a job of several GPUs. See docs/lang/abi.md
/// section 3.7.
static vx::NcclCollective &collective() {
  static vx::NcclCollective c(vx::CollectiveDevice{
      [] { return static_cast<void *>(caller_stream); },
      [] { return recording(); },
      [](const void *ptr) { return is_device_ptr(ptr); },
      [] {
        int device = 0;
        VX_CUDA_CHECK(cudaGetDevice(&device));
        return device;
      },
      [](int device) { VX_CUDA_CHECK(cudaSetDevice(device)); },
      [](size_t bytes) -> void * {
        void *ptr = nullptr;
        if (cudaMalloc(&ptr, bytes) != cudaSuccess) {
          return nullptr;
        }
        VX_CUDA_CHECK(cudaMemset(ptr, 0, bytes));
        VX_CUDA_CHECK(cudaDeviceSynchronize());
        return ptr;
      },
      [](void *ptr) { VX_CUDA_CHECK(cudaFree(ptr)); },
      [](void *device, const void *host, size_t bytes) {
        VX_CUDA_CHECK(cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice));
      },
      [](void *host, const void *device, size_t bytes) {
        VX_CUDA_CHECK(cudaMemcpy(host, device, bytes, cudaMemcpyDeviceToHost));
      },
      [](void *stream) {
        VX_CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
      },
      [](void *ptr, void *handle) -> std::string {
        static_assert(sizeof(cudaIpcMemHandle_t) == vx::kPeerHandleBytes,
                      "a CUDA IPC handle is 64 bytes");
        cudaIpcMemHandle_t h;
        cudaError_t e = cudaIpcGetMemHandle(&h, ptr);
        if (e != cudaSuccess) {
          return std::string("cudaIpcGetMemHandle failed: ") +
                 cudaGetErrorString(e);
        }
        memcpy(handle, &h, sizeof h);
        return "";
      },
      [](const void *handle, void **ptr) -> std::string {
        cudaIpcMemHandle_t h;
        memcpy(&h, handle, sizeof h);
        cudaError_t e =
            cudaIpcOpenMemHandle(ptr, h, cudaIpcMemLazyEnablePeerAccess);
        if (e != cudaSuccess) {
          return std::string("cudaIpcOpenMemHandle failed: ") +
                 cudaGetErrorString(e);
        }
        return "";
      },
      [](void *ptr) -> std::string {
        cudaError_t e = cudaIpcCloseMemHandle(ptr);
        return e == cudaSuccess
                   ? ""
                   : std::string("cudaIpcCloseMemHandle failed: ") +
                         cudaGetErrorString(e);
      },
  });
  return c;
}

/// With no GPU, a program runs on the CPU, and a job has one rank.
static vx::OneRankCollective one_rank;

static void collective_check(const std::string &why) {
  if (!why.empty()) {
    fprintf(stderr, "[Vx CUDA] FATAL: %s\n", why.c_str());
    abort();
  }
}

void vx_collective_init(int32_t rank, int32_t ranks) {
  if (!cuda_available()) {
    collective_check(one_rank.init(rank, ranks));
    return;
  }
  const char *lib = getenv("VX_NCCL_LIB");
  const char *id_file = getenv("VX_NCCL_ID_FILE");
  collective_check(collective().init(rank, ranks,
                                     lib && *lib ? lib : "libnccl.so.2",
                                     id_file, std::chrono::seconds(300)));
}

void vx_collective_finish(void) {
  collective_check(cuda_available() ? collective().finish()
                                    : one_rank.finish());
}

int32_t vx_collective_rank(void) {
  return cuda_available() ? collective().rank() : one_rank.rank();
}

int32_t vx_collective_ranks(void) {
  return cuda_available() ? collective().ranks() : one_rank.ranks();
}

void vx_collective_all_reduce_sum_f32(const float *input, float *output,
                                      int64_t count) {
  const char *name = "vx_collective_all_reduce_sum_f32";
  collective_check(cuda_available()
                       ? collective().all_reduce_sum(input, output, count,
                                                     vx::NcclFloat32, name)
                       : one_rank.copy(input, output, count, 4, name));
}

void vx_collective_all_reduce_sum_bf16(const uint16_t *input, uint16_t *output,
                                       int64_t count) {
  const char *name = "vx_collective_all_reduce_sum_bf16";
  collective_check(cuda_available()
                       ? collective().all_reduce_sum(input, output, count,
                                                     vx::NcclBfloat16, name)
                       : one_rank.copy(input, output, count, 2, name));
}

void vx_collective_all_gather_f32(const float *input, float *output,
                                  int64_t count) {
  const char *name = "vx_collective_all_gather_f32";
  collective_check(
      cuda_available()
          ? collective().all_gather(input, output, count, vx::NcclFloat32, name)
          : one_rank.copy(input, output, count, 4, name));
}

void vx_collective_all_gather_bf16(const uint16_t *input, uint16_t *output,
                                   int64_t count) {
  const char *name = "vx_collective_all_gather_bf16";
  collective_check(cuda_available()
                       ? collective().all_gather(input, output, count,
                                                 vx::NcclBfloat16, name)
                       : one_rank.copy(input, output, count, 2, name));
}

void *vx_peer_buffer_create(int64_t bytes) {
  void *buffer = nullptr;
  collective_check(cuda_available()
                       ? collective().peer_buffer_create(bytes, &buffer)
                       : one_rank.peer_buffer_create(bytes, &buffer));
  return buffer;
}

void vx_peer_buffer_pointers(void *buffer, uint64_t *out) {
  collective_check(cuda_available()
                       ? collective().peer_buffer_pointers(buffer, out)
                       : one_rank.peer_buffer_pointers(buffer, out));
}

void vx_peer_buffer_destroy(void *buffer) {
  collective_check(cuda_available() ? collective().peer_buffer_destroy(buffer)
                                    : one_rank.peer_buffer_destroy(buffer));
}

static vx::ArrivalCounts &arrival_counts() {
  static vx::ArrivalCounts counts;
  return counts;
}

void *vx_plugin_arrivals_take(const void *site, size_t bytes, void *zeros,
                              uint32_t topology_id, uint32_t space_access) {
  if (void *kept =
          arrival_counts().take(site, topology_id, caller_stream, bytes)) {
    return kept;
  }
  return vx_plugin_alloc_and_transfer(bytes, zeros, topology_id, space_access);
}

void vx_plugin_arrivals_give(const void *site, void *count, size_t bytes,
                             uint32_t topology_id) {
  // Keep only a count in this process. Free a count on a worker of the fleet.
  void *spare = vx_routing_worker((int32_t)topology_id)
                    ? count
                    : arrival_counts().give(site, topology_id, caller_stream,
                                            count, bytes);
  if (spare) {
    vx_plugin_free(spare, topology_id);
  }
}

int32_t vx_plugin_control(uint32_t opcode, void *payload) {
  switch (opcode) {
  case VX_CTRL_GET_DEVICE_COUNT: {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) {
      return 0;
    }
    return count;
  }
  case VX_CTRL_INIT_DEVICE:
    return cuda_available() ? 1 : 0;
  case VX_CTRL_WAIT:
  case VX_CTRL_WAIT_FOR_TENSORS:
  case VX_CTRL_WAIT_FOR_THREAD:
    if (cuda_available()) {
      wait_for_kernels("a read of GPU memory in place");
    }
    return 1;
  case VX_CTRL_SHUTDOWN:
    if (cuda_available()) {
      cudaDeviceReset();
    }
    return 1;
  case VX_CTRL_LOCAL_DEVICE: {
    const int32_t *pair = static_cast<const int32_t *>(payload);
    if (!pair) {
      return 0;
    }
    // Each call of a `pub fn` tells the same pairs again.
    std::lock_guard<std::mutex> lock(local_devices_mutex);
    const size_t count = local_device_count.load(std::memory_order_relaxed);
    for (size_t i = 0; i < count; ++i) {
      if (local_devices[i].declared != pair[0]) {
        continue;
      }
      if (local_devices[i].builtin != pair[1]) {
        fprintf(stderr,
                "[Vx CUDA] FATAL: the topology %d is declared as two local "
                "devices, %d and %d\n",
                pair[0], local_devices[i].builtin, pair[1]);
        abort();
      }
      return 1;
    }
    if (count == sizeof(local_devices) / sizeof(local_devices[0])) {
      fprintf(stderr, "[Vx CUDA] FATAL: more than %zu declared local devices\n",
              count);
      abort();
    }
    local_devices[count] = {pair[0], pair[1]};
    local_device_count.store(count + 1, std::memory_order_release);
    return 1;
  }
  default:
    return 0;
  }
}

} // extern "C"
