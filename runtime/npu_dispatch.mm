#include "npu_dispatch.h"
#import <Accelerate/Accelerate.h>
#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <cassert>
#include <cstdlib>
#include <cstring>
#include <ffi/ffi.h>
#include <iostream>
#include <malloc/malloc.h>
#include <mutex>
#include <string>
#include <unordered_set>
#include <vector>

/// Whether to narrate what the dispatcher is doing.
///
/// This backend wrote its narration to *stdout*, unconditionally, which for a
/// program whose result is what it prints means the diagnostics and the answer
/// are interleaved character by character and neither can be read. A Llama run
/// on this machine emitted its story shredded through
/// `[Vx Dispatcher] Intercepted kernel dispatch`, so there was no way to check
/// tokens locally -- the check had to be done on rented hardware, where the
/// CUDA backend happens to be quiet.
///
/// Both other backends already had this: runtime/cuda_dispatch.cpp and
/// runtime/host_dispatch_common.h gate on the same variable and write to
/// stderr, the latter with the comment that "an unconditional banner would fail
/// every placed test". This one was the exception.
static bool vx_npu_verbose() {
  static const bool on = [] {
    const char *v = getenv("VX_DISPATCH_VERBOSE");
    return v && v[0] != '\0' && strcmp(v, "0") != 0;
  }();
  return on;
}

/// Narration: stderr, and only when asked for.
#define VX_NPU_LOG(...)                                                        \
  do {                                                                         \
    if (vx_npu_verbose()) {                                                    \
      fprintf(stderr, __VA_ARGS__);                                            \
    }                                                                          \
  } while (0)

/// Why the CoreML route of the current dispatch did not run, or empty. The CPU
/// fallback reports it.
static thread_local std::string vx_ane_miss;

/// Records why a CoreML route stopped, with CoreML's error if it gave one.
static void vx_ane_gave_up(const std::string &why, NSError *error) {
  vx_ane_miss = why;
  if (error) {
    vx_ane_miss += ": ";
    vx_ane_miss += [[error localizedDescription] UTF8String];
  }
  VX_NPU_LOG("[Vx Dispatcher] %s\n", vx_ane_miss.c_str());
}

/// Where a compiled CoreML primitive is looked for.
///
/// These bundles are build output: build.rs compiles them with `coremlc` into
/// `ane-primitives/`. Each load site used to name one with a bare relative
/// path, which resolves against the working directory, so the whole CoreML
/// route quietly became "only when run from the checkout root" -- and for an
/// installed binary, never.
///
/// Most specific first: an explicit setting, then the directory the running
/// binary sits in, then the build output, then the working directory as it
/// behaved before. Returns nil when no candidate has the bundle, which is the
/// caller's signal to fall back to the CPU. It then records the directories
/// that it searched in `vx_ane_miss`.
static NSURL *vx_find_ane_model(NSString *name) {
  NSMutableArray<NSString *> *dirs = [NSMutableArray array];

  const char *configured = getenv("VX_ANE_MODEL_DIR");
  if (configured && configured[0] != '\0') {
    [dirs addObject:@(configured)];
  }
  NSString *exe = [[NSBundle mainBundle] executablePath];
  if (exe) {
    [dirs addObject:[exe stringByDeletingLastPathComponent]];
  }
  [dirs addObject:@"ane-primitives"];
  [dirs addObject:@"."];

  NSFileManager *fm = [NSFileManager defaultManager];
  for (NSString *dir in dirs) {
    NSString *candidate = [dir stringByAppendingPathComponent:name];
    if ([fm fileExistsAtPath:candidate]) {
      return [NSURL fileURLWithPath:candidate];
    }
  }
  // The search reads a relative directory in the working directory, so the
  // message names the full path.
  NSString *cwd = [fm currentDirectoryPath];
  std::string searched;
  for (NSString *dir in dirs) {
    NSString *full = dir;
    if ([dir isEqualToString:@"."]) {
      full = cwd;
    } else if (![dir isAbsolutePath]) {
      full = [cwd stringByAppendingPathComponent:dir];
    }
    searched += searched.empty() ? "" : ", ";
    searched += [full UTF8String];
  }
  vx_ane_gave_up(std::string("no ") + [name UTF8String] + " in " + searched +
                     ". Set VX_ANE_MODEL_DIR to the directory of the model",
                 nil);
  return nil;
}

/// Which device CoreML will actually use for a model, asked rather than assumed.
///
/// `computeUnits = MLComputeUnitsAll` lets CoreML choose among the CPU, the GPU
/// and the Neural Engine, so the fact that this dispatcher took the CoreML route
/// says nothing about the hardware that then ran the work. The two were reported
/// as one for a long time, and they disagreed: a 4x4 fp32 matmul announced the
/// Neural Engine and ran on the CPU.
///
/// `MLComputePlan` is CoreML's own answer. It is a plan rather than an execution
/// trace -- it says where CoreML intends to put each operation -- which is still
/// the difference between a measured statement and a hopeful one. `const`
/// operations carry no device usage and are not counted; they are folded values,
/// not work.
///
/// Logged once per model, at load, because that is when the answer is fixed.
static void vx_log_planned_device(NSURL *url, MLModelConfiguration *config,
                                  const char *name) {
  if (!vx_npu_verbose()) {
    return;
  }
  if (@available(macOS 14.4, *)) {
    __block int ane = 0, gpu = 0, cpu = 0, other = 0;
    __block bool answered = false;
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    [MLComputePlan
        loadContentsOfURL:url
            configuration:config
        completionHandler:^(MLComputePlan *plan, NSError *planError) {
          if (plan) {
            MLModelStructureProgram *program = plan.modelStructure.program;
            MLModelStructureProgramFunction *fn = program.functions[@"main"];
            for (MLModelStructureProgramOperation *op in fn.block.operations) {
              MLComputePlanDeviceUsage *usage =
                  [plan computeDeviceUsageForMLProgramOperation:op];
              if (!usage) {
                continue;
              }
              id<MLComputeDeviceProtocol> device = usage.preferredComputeDevice;
              if ([device isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                ane++;
              } else if ([device isKindOfClass:[MLGPUComputeDevice class]]) {
                gpu++;
              } else if ([device isKindOfClass:[MLCPUComputeDevice class]]) {
                cpu++;
              } else {
                other++;
              }
            }
            answered = true;
          }
          dispatch_semaphore_signal(done);
        }];
    dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);

    if (!answered) {
      VX_NPU_LOG("[Vx Dispatcher] CoreML would not report a plan for %s\n", name);
      return;
    }
    const int total = ane + gpu + cpu + other;
    if (total == 0) {
      VX_NPU_LOG("[Vx Dispatcher] %s has no scheduled operations\n", name);
    } else if (ane == total) {
      VX_NPU_LOG("[Vx Dispatcher] CoreML plans %s on the Neural Engine "
                 "(%d op(s))\n",
                 name, total);
    } else if (cpu == total) {
      VX_NPU_LOG("[Vx Dispatcher] CoreML plans %s on the CPU (%d op(s))\n", name,
                 total);
    } else if (gpu == total) {
      VX_NPU_LOG("[Vx Dispatcher] CoreML plans %s on the GPU (%d op(s))\n", name,
                 total);
    } else {
      VX_NPU_LOG("[Vx Dispatcher] CoreML plans %s across devices "
                 "(%d ANE, %d GPU, %d CPU, %d other)\n",
                 name, ane, gpu, cpu, other);
    }
  } else {
    VX_NPU_LOG("[Vx Dispatcher] cannot say where %s will run: MLComputePlan "
               "needs macOS 14.4\n",
               name);
  }
}

extern "C" int vx_dispatch_amx(float *xout, float *x, float *w, int n, int d) {
  @autoreleasepool {
    // std::cout << "[Vx Dispatcher] Offloading to Apple AMX (Accelerate)..." <<
    // std::endl;

    // cblas_sgemv computes: y = alpha * A * x + beta * y
    // A is d x n, x is n x 1, y is d x 1
    cblas_sgemv(CblasRowMajor, CblasNoTrans, d, n,
                1.0f,     // alpha
                w, n,     // A, lda
                x, 1,     // x, incx
                0.0f,     // beta
                xout, 1); // y, incy

    // std::cout << "[Vx Dispatcher] AMX execution completed successfully." <<
    // std::endl;
    return 1;
  }
}

extern "C" int vx_dispatch_gpu(float *xout, float *x, float *w, int n, int d) {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
      std::cerr << "Failed to acquire Metal device!" << std::endl;
      return 0;
    }

    id<MTLCommandQueue> commandQueue = [device newCommandQueue];
    id<MTLCommandBuffer> commandBuffer = [commandQueue commandBuffer];

    // Wrap input arrays in MTLBuffer (using copy for safety as mmap bounds
    // might not be 4K aligned)
    id<MTLBuffer> buf_w =
        [device newBufferWithBytes:w
                            length:(d * n * sizeof(float))
                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_x =
        [device newBufferWithBytes:x
                            length:(n * sizeof(float))
                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> buf_out =
        [device newBufferWithLength:(d * sizeof(float))
                            options:MTLResourceStorageModeShared];

    MPSMatrixDescriptor *desc_w =
        [MPSMatrixDescriptor matrixDescriptorWithRows:d
                                              columns:n
                                             rowBytes:(n * sizeof(float))
                                             dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor *desc_x =
        [MPSMatrixDescriptor matrixDescriptorWithRows:n
                                              columns:1
                                             rowBytes:(1 * sizeof(float))
                                             dataType:MPSDataTypeFloat32];
    MPSMatrixDescriptor *desc_out =
        [MPSMatrixDescriptor matrixDescriptorWithRows:d
                                              columns:1
                                             rowBytes:(1 * sizeof(float))
                                             dataType:MPSDataTypeFloat32];

    MPSMatrix *mat_w = [[MPSMatrix alloc] initWithBuffer:buf_w
                                              descriptor:desc_w];
    MPSMatrix *mat_x = [[MPSMatrix alloc] initWithBuffer:buf_x
                                              descriptor:desc_x];
    MPSMatrix *mat_out = [[MPSMatrix alloc] initWithBuffer:buf_out
                                                descriptor:desc_out];

    // C = op(A) * op(B)
    MPSMatrixMultiplication *mul =
        [[MPSMatrixMultiplication alloc] initWithDevice:device
                                          transposeLeft:false
                                         transposeRight:false
                                             resultRows:d
                                          resultColumns:1
                                        interiorColumns:n
                                                  alpha:1.0
                                                   beta:0.0];

    [mul encodeToCommandBuffer:commandBuffer
                    leftMatrix:mat_w
                   rightMatrix:mat_x
                  resultMatrix:mat_out];

    [commandBuffer commit];
    [commandBuffer waitUntilCompleted];

    // Copy result back to CPU host memory
    memcpy(xout, [buf_out contents], d * sizeof(float));

    return 1;
  }
}

// Which square f16 matmuls have a CoreML primitive is decided by what
// build.rs generated, not by a constant here (Vx#173).
//
// The dispatcher asks for `matmul_<d>x<d>_fp16.mlmodelc` and falls back to the
// CPU shim when there is no such file, so adding a shape is a line in the build
// list rather than an edit to this file. The old code hardcoded 4 and could
// only ever have run the one primitive it was written against.
//
// Precision is still a real constraint rather than a lookup: asked through
// MLComputePlan which device it prefers, CoreML answers the CPU for every fp32
// matmul up to 512x512 and the GPU at 1024x1024, never the Neural Engine. For
// fp16 it answers the CPU up to 384 and the Neural Engine from 512. So an fp32
// model never reaches the ANE however large, and a small f16 one does not
// either. That is why only f16 is routed here, and why generating a 64x64
// primitive would add a model that runs on the CPU.

// The fp16 matmul, which is the one that reaches the Neural Engine.
//
// Deliberately not a conversion of the fp32 path. Downcasting an f32 program to
// f16 to reach an accelerator would change the arithmetic the program asked for
// without saying so, which is the failure Vx#405 is about -- the element type is
// part of the placement's meaning, and silently altering it to satisfy hardware
// is the thing the machine model should be refusing, not the thing the runtime
// should be doing quietly.
extern "C" int vx_dispatch_ane_f16(void *xout, const void *x, const void *w,
                                   int n, int d) {
  @autoreleasepool {
    // One model per shape, loaded once. A miss is not an error: it means this
    // build shipped no primitive for that size, and the caller falls back.
    static NSMutableDictionary<NSNumber *, MLModel *> *models = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
      models = [NSMutableDictionary dictionary];
    });

    NSError *error = nil;
    NSNumber *key = @(d);
    MLModel *model = models[key];
    if (!model) {
      NSString *name =
          [NSString stringWithFormat:@"matmul_%dx%d_fp16.mlmodelc", d, n];
      NSURL *modelURL = vx_find_ane_model(name);
      if (!modelURL) {
        return 0;
      }
      MLModelConfiguration *config = [[MLModelConfiguration alloc] init];
      config.computeUnits = MLComputeUnitsAll;
      model = [MLModel modelWithContentsOfURL:modelURL
                                configuration:config
                                        error:&error];
      if (!model) {
        vx_ane_gave_up(std::string("CoreML could not load ") +
                           [[modelURL path] UTF8String],
                       error);
        return 0;
      }
      vx_log_planned_device(modelURL, config, [name UTF8String]);
      models[key] = model;
    }

    const size_t elems = (size_t)d * (size_t)n;

    // The model computes in fp16 on the Neural Engine, but its interface is
    // fp32: generate_ane_primitives.py declares fp32 inputs and asks only for
    // fp16 compute, so the model casts at its edges. CoreML itself takes fp16
    // arrays. An fp16 interface needs fp16 input specs and a MIL opset of
    // iOS 16 or later; at the default iOS 15 opset, coremltools turns fp16
    // inputs back into fp32. Until the primitive changes, the halves are
    // widened here and narrowed on the way back. Widening is exact, and the
    // narrowing is over values the ANE already produced in fp16, so nothing is
    // lost that the program did not already ask for by declaring `f16`.
    const __fp16 *w16 = (const __fp16 *)w;
    const __fp16 *x16 = (const __fp16 *)x;
    __fp16 *out16 = (__fp16 *)xout;

    MLMultiArray *arrayW =
        [[MLMultiArray alloc] initWithShape:@[ @(d), @(n) ]
                                   dataType:MLMultiArrayDataTypeFloat32
                                      error:&error];
    if (!arrayW) {
      vx_ane_gave_up("CoreML could not make the array of w", error);
      return 0;
    }
    {
      float *dst = (float *)arrayW.dataPointer;
      for (size_t i = 0; i < elems; i++) {
        dst[i] = (float)w16[i];
      }
    }

    MLMultiArray *arrayX =
        [[MLMultiArray alloc] initWithShape:@[ @(n), @(d) ]
                                   dataType:MLMultiArrayDataTypeFloat32
                                      error:&error];
    if (!arrayX) {
      vx_ane_gave_up("CoreML could not make the array of x", error);
      return 0;
    }
    {
      float *dst = (float *)arrayX.dataPointer;
      for (size_t i = 0; i < elems; i++) {
        dst[i] = (float)x16[i];
      }
    }

    id<MLFeatureProvider> inputFeatures = [[MLDictionaryFeatureProvider alloc]
        initWithDictionary:@{@"w" : arrayW, @"x" : arrayX}
                     error:&error];
    id<MLFeatureProvider> outputFeatures =
        [model predictionFromFeatures:inputFeatures error:&error];
    if (error || !outputFeatures) {
      vx_ane_gave_up("the CoreML prediction of the fp16 matmul failed", error);
      return 0;
    }

    NSString *outputName = [outputFeatures.featureNames anyObject];
    MLMultiArray *outArray =
        [outputFeatures featureValueForName:outputName].multiArrayValue;
    if (!outArray || !outArray.dataPointer) {
      vx_ane_gave_up("CoreML gave no result array for the fp16 matmul", nil);
      return 0;
    }
    {
      const float *src = (const float *)outArray.dataPointer;
      for (size_t i = 0; i < elems; i++) {
        out16[i] = (__fp16)src[i];
      }
    }
    VX_NPU_LOG("--- COREML RAN THE fp16 %dx%d MATMUL ---\n", d, n);
    return 1;
  }
}

extern "C" int vx_dispatch_ane(float *xout, float *x, float *w, int n, int d) {
  @autoreleasepool {
    // Not "executing on the Neural Engine": `computeUnits = MLComputeUnitsAll`
    // asks CoreML to choose, and for this 4x4 fp32 primitive it chooses the CPU
    // every time (Vx#436, measured with MLComputePlan). Claiming the ANE here
    // asserted hardware nobody had checked. The fp16 512x512 path above is the
    // one CoreML does put on the Neural Engine.
    VX_NPU_LOG("--- DISPATCHING VIA COREML (compute unit chosen by CoreML) ---\n");
    static MLModel *model = nil;
    NSError *error = nil;
    if (!model) {
      NSURL *modelURL = vx_find_ane_model(@"matmul_4x4.mlmodelc");
      if (!modelURL) {
        return 0;
      }
      MLModelConfiguration *config = [[MLModelConfiguration alloc] init];
      config.computeUnits = MLComputeUnitsAll;
      model = [MLModel modelWithContentsOfURL:modelURL
                                configuration:config
                                        error:&error];
      if (!model) {
        vx_ane_gave_up(std::string("CoreML could not load ") +
                           [[modelURL path] UTF8String],
                       error);
        return 0;
      }
      vx_log_planned_device(modelURL, config, "matmul_4x4.mlmodelc");
    }

    // Allocate MLMultiArrays directly and copy data into them.
    // CoreML/ANE requires specific memory alignment and mapping (often
    // IOSurface-backed) for DMA access. Using initWithDataPointer on unaligned
    // heap pointers causes the Neural Engine to crash when it attempts to fetch
    // the memory.
    MLMultiArray *arrayW =
        [[MLMultiArray alloc] initWithShape:@[ @(d), @(n) ]
                                   dataType:MLMultiArrayDataTypeFloat32
                                      error:&error];
    if (arrayW) {
      memcpy(arrayW.dataPointer, w, d * n * sizeof(float));
    }

    MLMultiArray *arrayX =
        [[MLMultiArray alloc] initWithShape:@[ @(n), @(d) ]
                                   dataType:MLMultiArrayDataTypeFloat32
                                      error:&error];
    if (arrayX) {
      memcpy(arrayX.dataPointer, x, n * d * sizeof(float));
    }

    id<MLFeatureProvider> inputFeatures = [[MLDictionaryFeatureProvider alloc]
        initWithDictionary:@{@"w" : arrayW, @"x" : arrayX}
                     error:&error];

    id<MLFeatureProvider> outputFeatures =
        [model predictionFromFeatures:inputFeatures error:&error];
    if (error) {
      std::cerr << "[Vx Dispatcher] CoreML prediction failed! Error: " <<
          [[error localizedDescription] UTF8String] << std::endl;
      assert(false && "CoreML prediction failed on ANE");
      abort();
    }

    // The CoreML model might name the output "var_2", "matmul_0", etc.
    // We just grab the first available output feature.
    NSString *outputName = [outputFeatures.featureNames anyObject];
    MLMultiArray *outArray =
        [outputFeatures featureValueForName:outputName].multiArrayValue;

    if (!outArray) {
      std::cerr << "[Vx Dispatcher] FATAL: Failed to extract MLMultiArray from "
                   "output!"
                << std::endl;
      abort();
    }

    if (outArray.dataPointer) {
      memcpy(xout, outArray.dataPointer, d * n * sizeof(float));
    } else {
      for (int i = 0; i < (d * n); i++) {
        NSNumber *val = [outArray objectAtIndexedSubscript:i];
        xout[i] = [val floatValue];
      }
    }

    return 1;
  }
}

extern "C" int vx_dispatch_ane_affine(float *out, float *x, float alpha,
                                      float beta, int length) {
  @autoreleasepool {
    // The fp32 matmul banner was corrected and this one was left claiming the
    // Neural Engine for work MLComputePlan puts entirely on the CPU -- every
    // operation in affine_4, not merely most of them.
    VX_NPU_LOG("--- DISPATCHING VIA COREML (compute unit chosen by CoreML) ---\n");
    static MLModel *affineModel = nil;
    NSError *error = nil;
    if (!affineModel) {
      NSURL *modelURL = vx_find_ane_model(@"affine_4.mlmodelc");
      if (!modelURL) {
        return 0;
      }
      MLModelConfiguration *config = [[MLModelConfiguration alloc] init];
      config.computeUnits = MLComputeUnitsAll;
      affineModel = [MLModel modelWithContentsOfURL:modelURL
                                      configuration:config
                                              error:&error];
      if (!affineModel) {
        vx_ane_gave_up(std::string("CoreML could not load ") +
                           [[modelURL path] UTF8String],
                       error);
        return 0;
      }
      vx_log_planned_device(modelURL, config, "affine_4.mlmodelc");
    }

    MLMultiArray *arrayX =
        [[MLMultiArray alloc] initWithShape:@[ @(length) ]
                                   dataType:MLMultiArrayDataTypeFloat32
                                      error:&error];
    if (arrayX)
      memcpy(arrayX.dataPointer, x, length * sizeof(float));

    MLMultiArray *arrayAlpha =
        [[MLMultiArray alloc] initWithShape:@[ @(1) ]
                                   dataType:MLMultiArrayDataTypeFloat32
                                      error:&error];
    if (arrayAlpha)
      ((float *)arrayAlpha.dataPointer)[0] = alpha;

    MLMultiArray *arrayBeta =
        [[MLMultiArray alloc] initWithShape:@[ @(1) ]
                                   dataType:MLMultiArrayDataTypeFloat32
                                      error:&error];
    if (arrayBeta)
      ((float *)arrayBeta.dataPointer)[0] = beta;

    id<MLFeatureProvider> inputFeatures =
        [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
          @"a" : arrayX,
          @"alpha" : arrayAlpha,
          @"beta" : arrayBeta
        }
                                                          error:&error];

    id<MLFeatureProvider> outputFeatures =
        [affineModel predictionFromFeatures:inputFeatures error:&error];
    if (error) {
      std::cerr << "[Vx Dispatcher] CoreML prediction failed! Error: " <<
          [[error localizedDescription] UTF8String] << std::endl;
      abort();
    }

    NSString *outputName = [outputFeatures.featureNames anyObject];
    MLMultiArray *arrayOut =
        [outputFeatures featureValueForName:outputName].multiArrayValue;
    if (arrayOut) {
      if (arrayOut.dataPointer) {
        memcpy(out, arrayOut.dataPointer, length * sizeof(float));
      } else {
        for (int i = 0; i < length; i++) {
          out[i] = [[arrayOut objectAtIndexedSubscript:i] floatValue];
        }
      }
    }
    return 1;
  }
}

#include "../include/vx_hardware_runtime.h"
#include "vx_arrival_counts.h"
#include "vx_dispatch_plan.h"
#include "vx_host_call.h"
#include "vx_remote_routing.h"
#include <cstdlib>

/// The placement that a topology id names, as the program wrote it.
static std::string vx_placement_name(int32_t topo, const char *name) {
  if (name && name[0] != '\0') {
    return std::string("Topology::") + name;
  }
  int i = vx_topology_device_index(topo, VX_TOPO_NPU_BASE);
  if (i >= 0) {
    return "Topology::NPU[" + std::to_string(i) + "]";
  }
  i = vx_topology_device_index(topo, VX_TOPO_GPU_BASE);
  if (i >= 0) {
    return "Topology::GPU[" + std::to_string(i) + "]";
  }
  if (topo == VX_TOPO_ANE) {
    return "Topology::ANE";
  }
  return "topology " + std::to_string(topo);
}

/// Whether a kernel placed on a device can run on the CPU when nothing here
/// runs it on the device. It is false under `VX_ENABLE_CPU_FALLBACK=0`, for a
/// test or a benchmark that must use the device.
static bool vx_cpu_fallback_enabled() {
  static const bool on = [] {
    const char *v = getenv("VX_ENABLE_CPU_FALLBACK");
    return !v || strcmp(v, "0") != 0;
  }();
  return on;
}

/// The dispatcher calls this before a kernel runs on the CPU in place of its
/// device. It stops the program when the fallback is off. It says when a kernel
/// placed on the Neural Engine runs on the CPU because its CoreML route did not
/// run. It says this once for each kernel, at any verbosity. The answer is the
/// same, so nothing else shows it.
static void vx_note_cpu_fallback(const void *payload, size_t size,
                                 const char *kernel) {
  const int32_t topo = vx_payload_topology(payload, size);
  const std::string where =
      vx_placement_name(topo, vx_payload_field(payload, size, "toponame="));
  // The topology gives its `arch:` when it has one. Otherwise only its id.
  const char *arch = vx_payload_field(payload, size, "arch=");
  const bool on_host =
      topo == VX_TOPO_CPU || topo == VX_TOPO_AMX ||
      topo == VX_TOPO_CPU_AVX512 || topo == VX_TOPO_CPU_NEON ||
      (arch && (strcmp(arch, "x86_64") == 0 || strcmp(arch, "aarch64") == 0));
  if (!on_host && !vx_cpu_fallback_enabled()) {
    fprintf(stderr,
            "[Vx Dispatcher] FATAL: the program places %s on %s, but only the "
            "CPU can run it here%s%s. VX_ENABLE_CPU_FALLBACK is 0, so it does "
            "not run on the CPU.\n",
            kernel, where.c_str(), vx_ane_miss.empty() ? "" : ": ",
            vx_ane_miss.c_str());
    abort();
  }

  const bool on_ane = vx_topology_device_index(topo, VX_TOPO_NPU_BASE) >= 0 ||
                      topo == VX_TOPO_ANE;
  if (!on_ane || vx_ane_miss.empty()) {
    return;
  }
  static std::mutex mu;
  static std::unordered_set<std::string> seen;
  {
    std::lock_guard<std::mutex> guard(mu);
    if (!seen.insert(kernel).second) {
      return;
    }
  }
  fprintf(stderr,
          "[Vx Dispatcher] the program places %s on %s, but it runs on the "
          "CPU: %s.\n",
          kernel, where.c_str(), vx_ane_miss.c_str());
}

extern "C" {
#include <dlfcn.h>

int vx_metal_dispatch(const void *payload, size_t payload_size,
                      void **device_args, const int32_t *arg_tags,
                      int64_t num_args);

// Waits for Apple GPU launches that are still open (runtime/metal_dispatch.mm).
// Each entry point below that can touch the memory of a kernel waits first.
// It waits only for the launches that write the memory it reads, or use the
// memory it writes.
void vx_metal_wait(void);
void vx_metal_wait_for_memory(const void *start, size_t bytes, int written);
void vx_metal_wait_for_tensors(void **args, const int32_t *tags, int64_t count);
void vx_metal_wait_for_thread(void);
void vx_metal_wait_for_launch(const void *payload, size_t payload_size,
                              void **device_args, const int32_t *arg_tags,
                              int64_t num_args);

// GPU memory with one Metal buffer for its whole life. vx_metal_alloc returns
// null for memory that `malloc` gives instead.
void *vx_metal_alloc(size_t bytes);
void *vx_metal_map_copy(const void *source, size_t bytes);
int vx_metal_free(void *memory);

static void *alloc_gpu_memory(size_t bytes) {
  void *ptr = vx_metal_alloc(bytes);
  return ptr ? ptr : malloc(bytes);
}

// `space_access` is accepted and ignored: the Neural Engine's staging is host
// memory this process can read, so a model claiming the host may read it is
// telling the truth. Only a backend handing out memory the host cannot read has
// anything to compare -- see cuda_dispatch.cpp.
void *vx_plugin_alloc_and_transfer(size_t bytes, void *host_ptr,
                                   uint32_t topology_id,
                                   uint32_t space_access) {
  (void)space_access;
  // Placement first, hardware second. Without this the whole fleet story is
  // absent from this backend: a program run on Apple silicon with a manifest
  // naming a worker allocated here instead, dispatched here, and said nothing.
  // Not a wrong answer -- the right answer from the wrong machine, which is
  // worse, because a run that never left the host still prints tokens.
  void *remote = nullptr;
  if (vx_routing_try_alloc(bytes, host_ptr, topology_id, &remote)) {
    return remote;
  }
  // The program frees a tensor in CPU memory with `free`, so CPU memory comes
  // from `malloc` and never from a Metal buffer.
  if (topology_id == VX_TOPO_CPU) {
    void *ptr = malloc(bytes);
    if (ptr && host_ptr) {
      memcpy(ptr, host_ptr, bytes);
    }
    return ptr;
  }
  // A read-only mapping of a file, such as the weights of a model, needs no
  // copy.
  if (void *mapped = vx_metal_map_copy(host_ptr, bytes)) {
    return mapped;
  }
  void *ptr = alloc_gpu_memory(bytes);
  if (host_ptr) {
    memcpy(ptr, host_ptr, bytes);
  }
  return ptr;
}

/// A copy into host memory ends before it returns, so `transfer_async` is a
/// `transfer` here.
void *vx_plugin_alloc_and_transfer_async(size_t bytes, void *host_ptr,
                                         uint32_t topology_id,
                                         uint32_t space_access) {
  return vx_plugin_alloc_and_transfer(bytes, host_ptr, topology_id,
                                      space_access);
}

// Invoke the JIT-compiled kernel through its MLIR C-interface. The producer
// supplies, per argument, a pointer to that argument's value (device_args) plus
// an ABI type tag (arg_tags). libffi uses the tags to place each argument in
// the correct GP/FP register or stack slot, which a fixed void*-array call
// cannot do (e.g. by-value floats must travel in FP registers). See
// docs/lang/abi.md.

extern "C" uint64_t vx_plugin_dispatch_async(const void *binary_payload,
                                             size_t payload_size,
                                             void **device_args,
                                             const int32_t *arg_tags,
                                             int64_t num_args) {
  const char *kernel_name = (const char *)binary_payload;
  const char *format =
      vx_payload_field(binary_payload, payload_size, "format=");
  const bool msl = format && strcmp(format, "msl") == 0;
  // A launch that does not go to this Mac's GPU can read what an open GPU
  // launch writes.
  if (!msl || vx_routing_worker_for_payload(binary_payload, payload_size)) {
    vx_metal_wait_for_launch(binary_payload, payload_size, device_args,
                             arg_tags, num_args);
  }

  // Before anything local: does this placement name another machine?
  if (vx_routing_try_dispatch(binary_payload, payload_size, device_args,
                              arg_tags, num_args)) {
    return 1;
  }

  VX_NPU_LOG("[Vx Dispatcher] Intercepted kernel dispatch: %s with %lld args\n",
             kernel_name, (long long)num_args);

  std::string kernel_str(kernel_name);
  assert(kernel_str.find("vx_npu_kernel_") == 0 &&
         "Expected kernel name to start with vx_npu_kernel_");

  // A kernel that vxc compiled for the Apple GPU runs there
  // (runtime/metal_dispatch.mm). With the GPU turned off, the host copy below
  // runs instead.
  if (msl) {
    if (vx_metal_dispatch(binary_payload, payload_size, device_args, arg_tags,
                          num_args)) {
      return 1;
    }
    // The GPU is off for this thread, so the host copy runs on memory that
    // an open GPU launch can write.
    vx_metal_wait_for_launch(binary_payload, payload_size, device_args,
                             arg_tags, num_args);
  }

  // A matmul the compiler recognised says so, and says which argument is which
  // (#325). That replaces what stood here: collect every memref argument, take
  // the last three, and call them [result, a, b] by convention. The convention
  // was unfalsifiable -- for square operands every assignment conforms, so a
  // wrong one produced a plausible matrix rather than a failure -- and it was
  // wrong for any kernel whose captures did not land in that order.
  //
  // The 4x4 check that remains is a real constraint rather than a heuristic:
  // the ANE primitive is a CoreML model compiled for exactly that shape
  // (scripts/generate_ane_primitives.py). Anything else has no model to run on.
  vx_ane_miss.clear();
  vx_gemm_plan plan;
  bool is_gemm = vx_gemm_plan_decode(binary_payload, payload_size, device_args,
                                     arg_tags, num_args, &plan);
  if (is_gemm) {
    VX_NPU_LOG("[Vx Dispatcher] Recognised GEMM %lldx%lldx%lld %s -> %s\n",
               (long long)plan.m, (long long)plan.n, (long long)plan.k,
               vx_dtype_name(plan.dtype),
               plan.out_kind == VX_GEMM_OUT_SLOT ? "slot" : "buffer");
  }

  // Any square f16 GEMM whose rows are contiguous. Whether a primitive exists
  // for that size is answered by trying to load it, not by a constant here.
  const bool square_f16 =
      is_gemm && plan.dtype == VX_DTYPE_F16 && plan.m == plan.n &&
      plan.n == plan.k && plan.a_row_stride == plan.k &&
      plan.b_row_stride == plan.n && plan.out_row_stride == plan.n;
  if (square_f16) {
    const int dim = (int)plan.m;
    void *result = plan.out_data;
    if (plan.out_kind == VX_GEMM_OUT_SLOT) {
      result = malloc((size_t)dim * dim * sizeof(uint16_t));
    }
    if (result &&
        vx_dispatch_ane_f16(result, plan.b_data, plan.a_data, dim, dim)) {
      if (plan.out_kind == VX_GEMM_OUT_SLOT) {
        vx_gemm_publish_slot(&plan, (float *)result);
      }
      return 1;
    }
    if (plan.out_kind == VX_GEMM_OUT_SLOT) {
      free(result);
    }
  }

  if (is_gemm && plan.dtype == VX_DTYPE_F32 && plan.m == 4 && plan.n == 4 &&
      plan.k == 4 && plan.a_row_stride == 4 && plan.b_row_stride == 4 &&
      plan.out_row_stride == 4) {
    // Every buffer is 16 contiguous floats, which is what the model copies in
    // and out; a padded row stride would need a strided copy it does not do.
    // The model computes w @ x, so `w` is A and `x` is B.
    float *result = (float *)plan.out_data;
    if (plan.out_kind == VX_GEMM_OUT_SLOT) {
      // Standing in for the kernel means allocating the result it would have
      // allocated, and publishing the descriptor it would have stored.
      result = (float *)malloc(16 * sizeof(float));
    }

    if (result &&
        vx_dispatch_ane(result, (float *)const_cast<void *>(plan.b_data),
                        (float *)const_cast<void *>(plan.a_data), 4, 4)) {
      if (plan.out_kind == VX_GEMM_OUT_SLOT) {
        vx_gemm_publish_slot(&plan, result);
      }
      return 1;
    }
    if (plan.out_kind == VX_GEMM_OUT_SLOT) {
      free(result);
    }
  }

  // The affine pattern (`c[i] = a[i] * alpha + beta`) is not classified, so it
  // is still recognised by shape. What has changed is how each argument is
  // read: an operand may arrive as a buffer or as the slot a local tensor lives
  // in, and vx_operand_desc resolves either to the descriptor itself. The code
  // here previously assumed every argument was a slot and dereferenced
  // unconditionally, which was right only while every tensor involved was a
  // local.
  std::vector<const void *> memrefs;
  std::vector<int32_t> memref_elems;
  std::vector<int32_t> memref_ranks;
  VX_NPU_LOG("[Vx Dispatcher] Scanning %lld args:\n", (long long)num_args);
  for (int64_t i = 0; i < num_args; i++) {
    VX_NPU_LOG("  Arg %lld: tag=%d\n", (long long)i, arg_tags[i]);
    if (VX_ABI_KIND(arg_tags[i]) != VX_ABI_KIND_MEMREF) {
      continue;
    }
    const void *desc = vx_operand_desc(device_args, arg_tags, (int)i);
    if (!desc) {
      continue;
    }
    memrefs.push_back(desc);
    memref_elems.push_back(VX_ABI_ELEM(arg_tags[i]));
    memref_ranks.push_back(VX_ABI_RANK(arg_tags[i]));
  }
  VX_NPU_LOG("[Vx Dispatcher] Found %zu MemRefs\n", memrefs.size());

  if (memrefs.size() == 2 && memref_elems[0] == VX_DTYPE_F32 &&
      memref_elems[1] == VX_DTYPE_F32) {
    // Affine scalar math pattern: c[i] = a[i] * alpha + beta
    std::vector<float> scalars;
    for (int64_t i = 0; i < num_args; i++) {
      if (VX_ABI_KIND(arg_tags[i]) == VX_ABI_KIND_F32) {
        scalars.push_back(*(float *)device_args[i]);
      }
    }

    // The model copies 4 adjacent floats in and 4 out, so it can take only a
    // rank-1 view of 4 elements with stride 1. The CPU runs any other view.
    auto is_vector_of_4 = [&](size_t m) {
      return memref_ranks[m] == 1 && vx_memref_sizes(memrefs[m])[0] == 4 &&
             vx_memref_strides(memrefs[m], memref_ranks[m])[0] == 1;
    };

    if (scalars.size() >= 2 && is_vector_of_4(0) && is_vector_of_4(1) &&
        vx_dispatch_ane_affine(
            (float *)vx_memref_data(memrefs[0], VX_DTYPE_F32),
            (float *)vx_memref_data(memrefs[1], VX_DTYPE_F32), scalars[0],
            scalars[1], 4)) {
      return 1;
    }
  }

  vx_note_cpu_fallback(binary_payload, payload_size, kernel_name);
  int workers = vx_host_worker_count_for(binary_payload, payload_size,
                                         device_args, arg_tags, num_args);
  VX_NPU_LOG("[Vx Dispatcher] Hardware backend unsupported for %s. Falling "
             "back to CPU libffi dispatch on %d worker%s!\n",
             kernel_name, workers, workers == 1 ? "" : "s");

  // Both failures below mean the kernel did not run. Neither is recoverable:
  // the buffer the caller expected to be filled holds whatever it held before,
  // and the program cannot tell that from an answer. The other two backends
  // abort here; this one returned 1 for the first case -- "skipping execution"
  // reported as success -- and 0 for the second, which no caller checks.
  vx_host_refuse_coop(binary_payload, payload_size, "Dispatcher");
  void *kernel = vx_host_kernel_symbol(kernel_name);
  if (!kernel) {
    fprintf(stderr, "[Vx Dispatcher] FATAL: outlined kernel %s not found\n",
            kernel_name);
    abort();
  }

  if (!vx_host_call_kernel(
          kernel, device_args, arg_tags, num_args, workers,
          vx_host_flushes_subnormals(binary_payload, payload_size))) {
    fprintf(stderr, "[Vx Dispatcher] FATAL: could not build a call for %s\n",
            kernel_name);
    abort();
  }
  return 1;
}

uint64_t vx_plugin_dispatch_async_flat(float *xout, float *x, float *w, int n,
                                       int d) {
  vx_metal_wait();
  // Dispatch to Apple Neural Engine payload executor
  vx_ane_miss.clear();
  if (!vx_dispatch_ane(xout, x, w, n, d)) {
    fprintf(stderr, "[Vx Dispatcher] the CoreML matmul did not run: %s\n",
            vx_ane_miss.c_str());
  }
  return 1;
}

void vx_plugin_await_future(uint64_t future_id) {
  (void)future_id;
  vx_metal_wait();
}

int32_t vx_plugin_transfer_device_to_host(void *device_ptr, void *host_ptr,
                                          size_t bytes, uint32_t topology_id) {
  vx_metal_wait_for_memory(device_ptr, bytes, 0);
  vx_metal_wait_for_memory(host_ptr, bytes, 1);
  if (vx_routing_try_fetch(device_ptr, host_ptr, bytes, topology_id)) {
    return 1;
  }
  vx_routing_refuse_handle("a read-back", device_ptr, topology_id);
  // The NPE shares the host's memory, so the topology names it and nothing
  // follows from that.
  (void)topology_id;
  memcpy(host_ptr, device_ptr, bytes);
  return 1;
}

void *vx_plugin_transfer_peer(void *src_device_ptr, uint32_t src_topology_id,
                              uint32_t dst_topology_id, size_t bytes) {
  vx_metal_wait_for_memory(src_device_ptr, bytes, 0);
  void *routed = nullptr;
  if (vx_routing_try_peer(src_device_ptr, src_topology_id, dst_topology_id,
                          bytes, &routed)) {
    return routed;
  }
  // One memory here too, so a movement between two topologies is a copy. A
  // disaggregated program therefore runs on this backend and produces the same
  // tokens, which is what gives a two-device run something to be checked
  // against (#347).
  vx_routing_refuse_handle("a peer handoff", src_device_ptr, src_topology_id);
  (void)src_topology_id;
  (void)dst_topology_id;
  void *dst = alloc_gpu_memory(bytes);
  if (dst && src_device_ptr) {
    memcpy(dst, src_device_ptr, bytes);
  }
  return dst;
}

void vx_plugin_free(void *device_ptr, uint32_t topology_id) {
  // A handle of another machine can have the value of a local address.
  if (!vx_routing_worker((int32_t)topology_id) && vx_metal_free(device_ptr)) {
    return;
  }
  // A handle of another machine is not memory of this process, and has no
  // size here.
  const size_t bytes = device_ptr ? malloc_size(device_ptr) : 0;
  if (bytes) {
    vx_metal_wait_for_memory(device_ptr, bytes, 1);
  } else if (device_ptr) {
    vx_metal_wait();
  }
  if (vx_routing_try_free(device_ptr, topology_id)) {
    return;
  }
  vx_routing_refuse_handle("a free", device_ptr, topology_id);
  free(device_ptr);
}

// The same as in host_dispatch_common.h, which this backend does not include.
static vx::ArrivalCounts &arrival_counts() {
  static vx::ArrivalCounts counts;
  return counts;
}

void *vx_plugin_arrivals_take(const void *site, size_t bytes, void *zeros,
                              uint32_t topology_id, uint32_t space_access) {
  if (void *kept = arrival_counts().take(site, topology_id, nullptr, bytes)) {
    return kept;
  }
  return vx_plugin_alloc_and_transfer(bytes, zeros, topology_id, space_access);
}

void vx_plugin_arrivals_give(const void *site, void *count, size_t bytes,
                             uint32_t topology_id) {
  // Keep only a count in this process. Free a count on a worker of the fleet.
  void *spare =
      vx_routing_worker((int32_t)topology_id)
          ? count
          : arrival_counts().give(site, topology_id, nullptr, count, bytes);
  if (spare) {
    vx_plugin_free(spare, topology_id);
  }
}

void vx_plugin_release_future(uint64_t future_id) {
  // No-op for dummy implementation
}

/// No tensor maps without a CUDA GPU: the CPU copy of a kernel never reads the
/// map.
int64_t vx_plugin_tensor_map(int64_t base, int64_t rank, int64_t elem_bytes,
                             int64_t d0, int64_t d1, int64_t d2, int64_t d3,
                             int64_t d4, int64_t s0, int64_t s1, int64_t s2,
                             int64_t s3, int64_t s4, int64_t b0, int64_t b1,
                             int64_t b2, int64_t b3, int64_t b4) {
  (void)base, (void)rank, (void)elem_bytes, (void)d0, (void)d1, (void)d2;
  (void)d3, (void)d4, (void)s0, (void)s1, (void)s2, (void)s3, (void)s4;
  (void)b0, (void)b1, (void)b2, (void)b3, (void)b4;
  return 0;
}

int32_t vx_plugin_control(uint32_t opcode, void *payload) {
  if (opcode == VX_CTRL_GET_DEVICE_COUNT) {
    return 1; // One Apple NPE device available
  }
  if (opcode == VX_CTRL_WAIT) {
    vx_metal_wait();
    return 1;
  }
  if (opcode == VX_CTRL_WAIT_FOR_TENSORS) {
    const vx_wait_for_tensors *tensors =
        static_cast<const vx_wait_for_tensors *>(payload);
    vx_metal_wait_for_tensors(tensors->args, tensors->tags, tensors->count);
    return 1;
  }
  if (opcode == VX_CTRL_WAIT_FOR_THREAD) {
    vx_metal_wait_for_thread();
    return 1;
  }
  return 0;
}
}

#define VX_COLLECTIVE_CPU_BEFORE_COPY(input, output, bytes)                    \
  (vx_metal_wait_for_memory(input, bytes, 0),                                  \
   vx_metal_wait_for_memory(output, bytes, 1))
#include "vx_collective_cpu.h"
