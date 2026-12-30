#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include "SpirvKernelArgs.h"
#include "VxDialect.h"
#include "mlir/Analysis/CFGLoopInfo.h"
#include "mlir/Analysis/CallGraph.h"
#include "mlir/Analysis/Liveness.h"
#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Pass.h"
#include "mlir/Conversion/ArithCommon/AttrToLLVMConverter.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"
#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Dialect/Affine/Analysis/LoopAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/LoopUtils.h"
#include "mlir/Dialect/Affine/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/Async/IR/Async.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/GPU/Transforms/Passes.h"
#include "mlir/Dialect/LLVMIR/FunctionCallUtils.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/NVVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/Utils/MemRefUtils.h"
#include "mlir/Dialect/NVGPU/IR/NVGPUDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Target/LLVM/NVVM/Target.h"
#include "mlir/Target/LLVMIR/Dialect/All.h"
#include "mlir/Target/LLVMIR/Export.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Inliner.h"
#include "mlir/Transforms/InliningUtils.h"
#include "mlir/Transforms/Mem2Reg.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/RegionUtils.h"
#include "vx_hardware_runtime.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Analysis/LoopInfo.h"
#include "llvm/Analysis/ScalarEvolution.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/Config/llvm-config.h"
#include "llvm/IR/ConstantFold.h"
#include "llvm/IR/Dominators.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InlineAsm.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/IR/IntrinsicsNVPTX.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/PatternMatch.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/TargetSelect.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"
#include "llvm/Transforms/InstCombine/InstCombine.h"
#include "llvm/Transforms/Scalar/EarlyCSE.h"
#include "llvm/Transforms/Scalar/SROA.h"
#include "llvm/Transforms/Utils/Cloning.h"
#include "llvm/Transforms/Utils/Local.h"
#include "llvm/Transforms/Utils/LoopUtils.h"

#include <atomic>
#include <limits>
#include <optional>
#include <set>

using namespace mlir;
using namespace mlir::vx;

#define DEBUG_TYPE "vx-lowering"

// The Metal Shading Language of a `gpu.module`'s kernels, for the Apple GPU
// (src/dialect/MetalImage.cpp). Empty with `error` set on failure.
std::string mslImageOf(gpu::GPUModuleOp gpuModule, std::string &error);
llvm::StringMap<std::string> mslImagesOf(gpu::GPUModuleOp gpuModule,
                                         std::string &error);

namespace mlir::vx {
SmallVector<std::pair<StringRef, LLVM::LLVMFunctionType>>
allocatorTypes(MLIRContext *ctx);
LLVM::LLVMFunctionType writeType(MLIRContext *ctx);

// `x`, a float scalar, as an f32 (src/dialect/NarrowFloats.cpp).
Value floatToF32(OpBuilder &b, Location loc, Value x);
} // namespace mlir::vx

namespace {

// Whether `v` is the floating-point constant 0.
static bool isZeroConstant(Value v) {
  Operation *def = v.getDefiningOp();
  if (!def || def->getName().getStringRef() != "arith.constant")
    return false;
  auto attr = def->getAttrOfType<FloatAttr>("value");
  return attr && attr.getValue().isZero();
}

// Whether a transfer moves data into memory the host cannot reach.
//
// `scope` is the machine model's own word for it: a space declared
// `scope: device` in fleet/*.vx is on the far side of a bus, and one declared
// `sm` or `cta` is inside a device rather than on the host. That is the fact
// this lowering turns on, so it is the one to ask about.
//
// `target_topology` is the fallback for a space that declares no scope at all.
// The host is 0 by construction in `topology_dispatch_id`, so a non-zero target
// is another topology; it is a weaker signal because it says where the data is
// going rather than what kind of memory it lands in.
static bool isDeviceTransfer(vx::TransferOp op) {
  if (auto scope = op->getAttrOfType<StringAttr>("scope")) {
    StringRef s = scope.getValue();
    return s == "device" || s == "sm" || s == "cta";
  }
  if (auto topo = op->getAttrOfType<IntegerAttr>("target_topology"))
    return topo.getInt() != 0;
  return false;
}

/// What a variable's slot holds, when one store settles it.
///
/// A `let` binding is an `alloca` of a memref with a store into it, and every
/// mention of the variable afterwards is a load. So `let d = transfer(x, HBM)`
/// puts the device memref in a slot, and the later `transfer(d, CPU_DRAM)`
/// receives a *load*, not the transfer's result.
///
/// Walking back from that load through its single operand lands on the alloca,
/// which no transfer produced -- so provenance is lost at the first variable a
/// value is stored in, and the caller concludes the data came from nowhere.
/// Every binding in a Vx program has this shape, which is why the way home was
/// still compiled into a memcpy after being wired to the fetch: the wiring was
/// only ever reached by a transfer applied directly to another transfer.
///
/// One store, because that is what a binding that is never reassigned has, and
/// because two stores are two answers -- returning either would be a guess
/// about which one ran. Null for anything else, which leaves the caller exactly
/// where it was.
static Value slotContents(Value slot) {
  if (!slot.getDefiningOp<memref::AllocaOp>())
    return nullptr;
  Value stored = nullptr;
  for (Operation *user : slot.getUsers()) {
    auto store = dyn_cast<memref::StoreOp>(user);
    if (!store)
      continue;
    if (!store.getIndices().empty() || store.getMemRef() != slot)
      return nullptr;
    if (stored)
      return nullptr;
    stored = store.getValueToStore();
  }
  return stored;
}

/// The `vx.transfer` that put `v` where it is, if one did.
///
/// Walks back through single-operand ops, because a capture usually reaches a
/// spawn having been cast or reshaped since the transfer produced it, and
/// through the slot of any variable it was bound to on the way. Bounded: a
/// chain longer than this is one this cannot reason about anyway, and answering
/// "no transfer" for it is the safe direction -- it declines to reject rather
/// than rejecting something it has not understood.
static vx::TransferOp definingTransfer(Value v) {
  for (int hops = 0; v && hops < 8; ++hops) {
    Operation *def = v.getDefiningOp();
    if (!def)
      return nullptr;
    if (auto xfer = dyn_cast<vx::TransferOp>(def))
      return xfer;
    if (auto load = dyn_cast<memref::LoadOp>(def)) {
      if (!load.getIndices().empty())
        return nullptr;
      v = slotContents(load.getMemRef());
      continue;
    }
    if (def->getNumOperands() != 1)
      return nullptr;
    v = def->getOperand(0);
  }
  return nullptr;
}

/// The topology a transfer's source is on, or 0 for "here".
///
/// Two ways of knowing, asked in order of how much they know.
///
/// `source_topology` is the checker's answer, stamped on the op by the AST
/// emitter: a placed tensor's type is `Pinned(_, topology)`, so the placement
/// is decided long before this file sees anything, and no analysis is involved.
///
/// The walk is the fallback for producers that do not stamp it. It is weaker in
/// a way that mattered: it can only follow SSA edges, and a value bound to a
/// variable reaches its use through a slot -- so it answers "nowhere" for every
/// program that names its data, which is every program. `slotContents` closes
/// the common case of that, and the attribute closes the rest.
static int32_t sourceTopologyOf(vx::TransferOp op) {
  if (auto a = op->getAttrOfType<IntegerAttr>("source_topology"))
    return static_cast<int32_t>(a.getInt());
  if (vx::TransferOp srcXfer = definingTransfer(op.getOperand())) {
    if (isDeviceTransfer(srcXfer)) {
      if (auto a = srcXfer->getAttrOfType<IntegerAttr>("target_topology"))
        return static_cast<int32_t>(a.getInt());
    }
  }
  return 0;
}

/// Whether a region would actually dereference its operands.
///
/// A `spawn` whose body only yields what it captured moves no data and reads
/// nothing, so running it on the host is harmless however the operands are
/// managed -- `tests/frontend/pass/rubin_disaggregated.vx` is exactly that: two
/// placements and an explicit KV handoff between them, with no arithmetic in
/// either region. Rejecting it would be rejecting a program that cannot fault.
///
/// So the question is not "is this placed on a device" but "would the host
/// fallback read through a device pointer". A load or a store in the body
/// answers yes, and walks nested regions, since the loads that matter are
/// inside loops.
///
/// So does a call that takes a tensor: the helper does its loads and stores in
/// its own body, which this walk does not see, and the host runs the helper
/// just the same.
static bool regionTouchesMemory(Region &body) {
  bool touches = false;
  body.walk([&](Operation *op) {
    StringRef name = op->getName().getStringRef();
    bool readsMemref = name == "memref.load" || name == "memref.store" ||
                       name == "affine.load" || name == "affine.store" ||
                       name == "vector.load" || name == "vector.store" ||
                       name.starts_with("linalg.");
    if (!readsMemref && isa<CallOpInterface>(op))
      readsMemref = llvm::any_of(op->getOperandTypes(), [](Type type) {
        return isa<BaseMemRefType>(type);
      });
    if (readsMemref) {
      touches = true;
      return WalkResult::interrupt();
    }
    return WalkResult::advance();
  });
  return touches;
}

/// Whether the host can read what a transfer produced.
///
/// `managed: explicit` is the declaration saying movement in and out requires
/// an explicit transfer -- which is how a machine model says the CPU cannot
/// simply load from this space. `cached` says the hardware moves it implicitly,
/// so a host read is fine. A space that declares neither makes no claim, and
/// the answer is yes: this predicate exists to reject programs, and it should
/// only do so on the strength of something the program actually said.
static bool hostCanRead(vx::TransferOp op) {
  if (auto managed = op->getAttrOfType<StringAttr>("managed"))
    return managed.getValue() != "explicit";
  return true;
}

/// The operand a host run of this region would read from device memory, or
/// null when running it on the host is safe.
///
/// `operands` are the values the region reads: the captures of a `vx.spawn`
/// before it is outlined, and the operands of the `vx.launch` that replaced it
/// afterwards. Both name the same transfers, and one answer serves the check
/// before the conversion and the device-image step.
static vx::TransferOp captureTheHostCannotRead(Region &body,
                                               ValueRange operands) {
  if (!regionTouchesMemory(body))
    return nullptr;
  for (Value capture : operands) {
    vx::TransferOp xfer = definingTransfer(capture);
    if (xfer && isDeviceTransfer(xfer) && !hostCanRead(xfer))
      return xfer;
  }
  return nullptr;
}

/// The memory space a transfer names, for a diagnostic.
static StringRef spaceOfTransfer(vx::TransferOp xfer) {
  if (auto s = xfer->getAttrOfType<StringAttr>("space"))
    return s.getValue();
  return "a device memory space";
}

/// A topology as the program names it, for a diagnostic: "`Topology::Dev`". A
/// declared topology's id is a hash of its name, so the id is a last resort.
static std::string topologyInWords(int32_t topology, StringAttr name) {
  if (name)
    return ("`Topology::" + name.getValue() + "`").str();
  return "topology id " + std::to_string(topology);
}

/// A placed region as its author knows it, for a diagnostic: "the region placed
/// on `Topology::Dev` in `main` (kernel `vx_npu_kernel_0`)". The compiler makes
/// the kernel name from a counter, so it alone does not say which region it is.
/// A kernel with several launches is named by its first launch.
static std::string regionInWords(vx::KernelOp kernel) {
  vx::LaunchOp launch;
  if (auto module = kernel->getParentOfType<ModuleOp>())
    module.walk([&](vx::LaunchOp l) {
      if (l.getCalleeAttr().getValue() != kernel.getSymName())
        return WalkResult::advance();
      launch = l;
      return WalkResult::interrupt();
    });
  StringAttr name;
  func::FuncOp holder;
  if (launch) {
    name = launch->getAttrOfType<StringAttr>("vx.topology_name");
    holder = launch->getParentOfType<func::FuncOp>();
  }
  std::string text =
      "the region placed on " +
      topologyInWords(static_cast<int32_t>(kernel.getTopology()), name);
  if (holder)
    text += (" in `" + holder.getSymName() + "`").str();
  return text + " (kernel `" + kernel.getSymName().str() + "`)";
}

// Whether `type` is a slot that holds one buffer. The AST code generator keeps
// a tensor variable in such a slot.
static bool isBufferSlotType(Type type) {
  auto slot = dyn_cast<MemRefType>(type);
  return slot && slot.getRank() == 0 &&
         isa<BaseMemRefType>(slot.getElementType());
}

// On a `cf.assert` that checks the size of a tensor allocation.
constexpr StringLiteral allocCheckAttr = "vx.alloc_check";

static std::string matmulRolesOf(Operation *matmul, Region &body,
                                 const SetVector<Value> &captures,
                                 StringRef &outKind);

// Classify what an outlined region computes, for plugins that route to vendor
// kernels. Returns "" when the region is not a single recognised operation,
// which is the common case and carries no attribute.
//
// Deliberately conservative: the region must be one matmul that always runs,
// its zero fill, and setup, because a library call replaces the whole kernel. A
// matmul with a store or a loop after it is not something a plain GEMM call can
// stand in for.
//
// Fills `roles` and `outKind` when the region has a kind.
static StringRef kernelKindOf(Region &body, const SetVector<Value> &captures,
                              std::string &roles, StringRef &outKind) {
  // With a branch or a loop, the matmul may not run, or may run many times. A
  // library call also gives back no value.
  if (!body.hasOneBlock())
    return StringRef();
  if (auto spawn = dyn_cast_or_null<vx::SpawnOp>(body.getParentOp());
      spawn && spawn.getNumResults() != 0)
    return StringRef();

  auto madeHere = [&](Value v) { return v.getParentBlock() == &body.front(); };
  linalg::FillOp fill;
  linalg::MatmulOp matmul;
  memref::AllocOp result;
  bool published = false;
  for (Operation &op : body.front()) {
    if (isa<vx::YieldOp>(op))
      continue;
    // Setup, which nothing outside the region sees.
    if ((isPure(&op) && op.getNumRegions() == 0) || op.hasAttr(allocCheckAttr))
      continue;
    if (auto load = dyn_cast<memref::LoadOp>(op);
        load && isBufferSlotType(load.getMemRefType()))
      continue;
    if (auto slot = dyn_cast<memref::AllocaOp>(op);
        slot && isBufferSlotType(slot.getType()))
      continue;
    if (auto alloc = dyn_cast<memref::AllocOp>(op); alloc && !result) {
      result = alloc;
      continue;
    }
    if (auto f = dyn_cast<linalg::FillOp>(op); f && !fill) {
      fill = f;
      continue;
    }
    // `c = a @ b` is a zero fill of the result and then the matmul, which is
    // GEMM with beta = 0. A matmul adds to its result, so without a zero fill
    // of that result before it, it is not that GEMM.
    if (auto m = dyn_cast<linalg::MatmulOp>(op);
        m && !matmul && fill && fill.getOutputs()[0] == m.getOutputs()[0] &&
        isZeroConstant(fill.getInputs()[0])) {
      matmul = m;
      continue;
    }
    if (auto store = dyn_cast<memref::StoreOp>(op);
        store && isBufferSlotType(store.getMemRefType())) {
      Value slot = store.getMemRef();
      if (madeHere(slot) && slot.getDefiningOp<memref::AllocaOp>())
        continue;
      // The one store that gives the new tensor to the code around the region.
      // `matmulRolesOf` finds no roles when it stores another tensor.
      if (result && !published) {
        published = true;
        continue;
      }
    }
    return StringRef();
  }
  if (!matmul || (result && result.getResult() != matmul.getOutputs()[0]))
    return StringRef();

  // Without the roles no plugin can run the matmul.
  roles = matmulRolesOf(matmul, body, captures, outKind);
  return roles.empty() ? StringRef() : "matmul";
}

// Describe which launch operand plays which role in a recognised matmul, as
// `a:<i>,b:<j>,out:<k>`, indexing the operand list the launch is built from.
//
// This is the half that actually resolves the ambiguity #325 exists for. The
// operation name alone tells a plugin it has a GEMM; it does not say which
// buffer is which, and for square operands nothing about the shapes can, since
// every assignment conforms. linalg names them -- `ins` in order, `outs` -- so
// the mapping is read off rather than guessed.
//
// The result buffer is normally *not* a capture: `c = a @ b` allocates inside
// the kernel and stores the pointer through a captured slot, so `out:` names
// that slot and `outkind=slot` says so. A plugin then knows it must publish the
// result by writing a descriptor there rather than filling a buffer it was
// handed. When the buffer is captured directly, `outkind=buffer`.
//
// Returns "" unless every role resolves. A partial mapping is worse than none:
// it invites a plugin to fill in the rest by convention, which is the guessing
// this is meant to replace.
static std::string matmulRolesOf(Operation *matmul, Region &body,
                                 const SetVector<Value> &captures,
                                 StringRef &outKind) {
  if (!matmul || matmul->getNumOperands() < 3)
    return std::string();

  auto indexOf = [&](Value v) -> int {
    for (auto en : llvm::enumerate(captures)) {
      if (en.value() == v)
        return static_cast<int>(en.index());
    }
    return -1;
  };

  // Where the operand came from, following the one indirection a local tensor
  // introduces. A tensor declared inside the enclosing function lives in a slot
  // -- `memref<memref<?x?xf32>>` -- and the region loads the descriptor out of
  // it before use, so the captured value is the slot and not the buffer. Only
  // function parameters arrive as buffers directly.
  //
  // Without this the roles resolve for parameters and silently do not for
  // locals, which is the common case: the attribute would simply be absent and
  // every plugin would fall back, with nothing to indicate why.
  // The single value stored into `slot` within the region, if there is exactly
  // one. More than one and the slot's contents at the matmul are not decidable
  // by inspection, so no role is claimed.
  auto soleStoreInto = [&](Value slot) -> Value {
    Value stored;
    unsigned count = 0;
    for (Block &block : body) {
      for (Operation &opRef : block) {
        if (opRef.getName().getStringRef() != "memref.store" ||
            opRef.getNumOperands() < 2) {
          continue;
        }
        if (opRef.getOperand(1) == slot) {
          stored = opRef.getOperand(0);
          ++count;
        }
      }
    }
    return count == 1 ? stored : Value();
  };

  auto indexOfSource = [&](Value v) -> int {
    int idx = indexOf(v);
    if (idx >= 0)
      return idx;

    Operation *def = v.getDefiningOp();
    if (!def || def->getName().getStringRef() != "memref.load" ||
        def->getNumOperands() < 1) {
      return -1;
    }

    // A tensor declared in the enclosing function lives in a slot --
    // `memref<memref<?x?xf32>>` -- and the region loads the descriptor out of
    // it, so the captured value is the slot rather than the buffer.
    Value slot = def->getOperand(0);
    idx = indexOf(slot);
    if (idx >= 0)
      return idx;

    // Or the buffer itself was captured and the outliner re-homed it into a
    // slot of the kernel's own: `store %capture, %local ; load %local`. The
    // slot is then local and names nothing, so follow the store that filled it.
    // Both shapes occur -- which one depends on how the tensor was bound in the
    // caller -- and resolving only the first left roles absent on the other,
    // silently, with every plugin falling back and nothing to say why.
    if (Value stored = soleStoreInto(slot))
      return indexOf(stored);

    return -1;
  };

  int aIdx = indexOfSource(matmul->getOperand(0));
  int bIdx = indexOfSource(matmul->getOperand(1));
  int outIdx = indexOfSource(matmul->getOperand(2));
  outKind = "buffer";

  if (outIdx < 0) {
    // Follow the store that publishes the locally allocated result.
    Value resultBuf = matmul->getOperand(2);
    for (Block &block : body) {
      for (Operation &opRef : block) {
        if (opRef.getName().getStringRef() != "memref.store" ||
            opRef.getNumOperands() < 2) {
          continue;
        }
        if (opRef.getOperand(0) == resultBuf) {
          outIdx = indexOf(opRef.getOperand(1));
          outKind = "slot";
        }
      }
    }
  }

  if (aIdx < 0 || bIdx < 0 || outIdx < 0)
    return std::string();

  // A plugin reads the operands out of the slots as they stand when the launch
  // is called, which is before any of the region runs. That matches what the
  // loads above would have produced only if nothing in the region writes to an
  // input's slot first. The region can hold one zero fill, one matmul, one
  // allocation, and one store of the result, so this loop rejects a store into
  // an input slot.
  for (Block &block : body) {
    for (Operation &opRef : block) {
      if (opRef.getName().getStringRef() != "memref.store" ||
          opRef.getNumOperands() < 2) {
        continue;
      }
      int target = indexOf(opRef.getOperand(1));
      if (target == aIdx || target == bIdx)
        return std::string();
    }
  }

  return ("a:" + Twine(aIdx) + ",b:" + Twine(bIdx) + ",out:" + Twine(outIdx))
      .str();
}

// The `math` dialect op for a libm symbol, or empty for one that is not a
// transcendental Vx routes through the stdlib.
//
// `math` is the portable spelling: it lowers to libm on the host (the pipeline
// already runs `convert-math-to-libm`) and to device intrinsics under the NVVM
// pipeline. A `func.call @expf` lowers to neither -- it is a host symbol, and a
// kernel that calls it cannot be loaded.
static StringRef mathOpForLibm(StringRef libm) {
  return llvm::StringSwitch<StringRef>(libm)
      .Cases("expf", "exp", "math.exp")
      .Cases("logf", "log", "math.log")
      .Cases("log2f", "log2", "math.log2")
      .Cases("log10f", "log10", "math.log10")
      .Cases("sqrtf", "sqrt", "math.sqrt")
      .Cases("sinf", "sin", "math.sin")
      .Cases("cosf", "cos", "math.cos")
      .Cases("tanf", "tan", "math.tan")
      .Cases("asinf", "asin", "math.asin")
      .Cases("acosf", "acos", "math.acos")
      .Cases("atanf", "atan", "math.atan")
      .Cases("fabsf", "fabs", "math.absf")
      .Default(StringRef());
}

// The libm symbol a call ultimately reaches, seeing through one layer of Vx
// stdlib wrapper.
//
// `x.exp()` does not call `expf` directly. It calls `@f32$exp`, whose whole
// body is `%0 = call @expf(%arg0); return %0` -- the `impl Math for f32` in
// stdlib/std/math.vx. Recognising the wrapper by that shape rather than by its
// generated name means monomorphization can spell it however it likes, and a
// wrapper that grows a second statement stops being treated as an intrinsic
// instead of being silently mistaken for one.
static StringRef libmSymbolBehind(StringRef callee, ModuleOp module) {
  auto fn = module.lookupSymbol<func::FuncOp>(callee);
  if (!fn)
    return callee;
  if (fn.isExternal())
    return callee;
  Region &body = fn.getBody();
  if (!body.hasOneBlock())
    return StringRef();
  Block &blk = body.front();
  auto ops = blk.without_terminator();
  if (!llvm::hasSingleElement(ops))
    return StringRef();
  auto inner = dyn_cast<func::CallOp>(&*ops.begin());
  auto ret = dyn_cast<func::ReturnOp>(blk.getTerminator());
  if (!inner || !ret)
    return StringRef();
  if (ret->getOperands() != inner->getResults())
    return StringRef();
  if (inner.getArgOperands() != ValueRange(blk.getArguments()))
    return StringRef();
  return inner.getCallee();
}

// The `math` op a call ultimately performs, for a wrapper that already holds
// one.
//
// `core::num` writes `x.exp()` as an `mlir!` block over `math.exp`, and the
// flattener outlines that block into a function of its own: `@f32$exp` calls
// `@vx_macro_mlir_...`, whose body is the single `math.exp`. So the op is
// already the portable spelling and only needs to be found, one call deeper
// than the libm shape above. Following the chain by shape rather than by name
// means the generated wrapper can be called whatever it likes.
//
// Bounded, so a recursive wrapper cannot spin here.
static Operation *mathOpBehind(StringRef callee, ModuleOp module) {
  StringRef name = callee;
  for (int depth = 0; depth < 4; ++depth) {
    auto fn = module.lookupSymbol<func::FuncOp>(name);
    if (!fn || fn.isExternal())
      return nullptr;
    Region &body = fn.getBody();
    if (!body.hasOneBlock())
      return nullptr;
    Block &blk = body.front();
    auto ops = blk.without_terminator();
    if (!llvm::hasSingleElement(ops))
      return nullptr;
    Operation *inner = &*ops.begin();
    auto ret = dyn_cast<func::ReturnOp>(blk.getTerminator());
    if (!ret || ret->getOperands() != inner->getResults())
      return nullptr;
    if (inner->getOperands() != ValueRange(blk.getArguments()))
      return nullptr;
    if (auto innerCall = dyn_cast<func::CallOp>(inner)) {
      name = innerCall.getCallee();
      continue;
    }
    return inner->getName().getStringRef().starts_with("math.") ? inner
                                                                : nullptr;
  }
  return nullptr;
}

// Rewrite host libm calls in an outlined kernel to `math` ops.
static void useDeviceMathIn(Region &kernel, ModuleOp module,
                            PatternRewriter &rewriter) {
  SmallVector<func::CallOp> calls;
  kernel.walk([&](func::CallOp call) { calls.push_back(call); });
  for (func::CallOp call : calls) {
    StringRef libm = libmSymbolBehind(call.getCallee(), module);
    StringRef mathName = libm.empty() ? StringRef() : mathOpForLibm(libm);
    // The op behind a wrapper keeps its attributes, such as the `afn` flag of
    // `fast_tanh`.
    Operation *behind = nullptr;
    if (mathName.empty()) {
      behind = mathOpBehind(call.getCallee(), module);
      if (behind)
        mathName = behind->getName().getStringRef();
    }
    if (mathName.empty())
      continue;
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(call);
    OperationState state(call.getLoc(), mathName);
    state.addOperands(call.getOperands());
    state.addTypes(call.getResultTypes());
    if (behind)
      state.addAttributes(behind->getAttrs());
    Operation *mathOp = rewriter.create(state);
    rewriter.replaceOp(call, mathOp->getResults());
  }
}

static void promoteOwnedBuffers(Region &region, RewriterBase &rewriter);

// Put a kernel's own scratch on the stack.
//
// A `Tensor` declared inside the region -- a kernel's one scratch tile --
// lowers to `memref.alloc`. That is a heap allocation, and in
// a device kernel it becomes a call to device-side `malloc`: a heap the launch
// has to be configured with, and a call on every invocation, for what is a
// 64-byte scratch buffer. Nothing frees it either, so on the host path it leaks
// once per dispatch.
//
// A small tensor that does not escape gets a stack slot with lifetime markers,
// as on the host, so two tensors used one after the other share a slot.
//
// Any other allocation in the entry block with a static shape gets a slot for
// the whole kernel, and its `dealloc` goes. Elsewhere it stays on the heap: the
// analysis cannot tell where its lifetime ends, and a dynamic extent is not a
// stack slot on a device at all.
static void useStackScratchIn(Region &kernel, PatternRewriter &rewriter) {
  if (kernel.empty())
    return;
  promoteOwnedBuffers(kernel, rewriter);
  SmallVector<memref::AllocOp> allocs;
  for (Operation &op : kernel.front())
    if (auto alloc = dyn_cast<memref::AllocOp>(&op))
      allocs.push_back(alloc);

  for (memref::AllocOp alloc : allocs) {
    MemRefType ty = alloc.getType();
    if (!ty.hasStaticShape() || !alloc.getDynamicSizes().empty())
      continue;
    SmallVector<Operation *> deallocs;
    for (Operation *u : alloc->getUsers())
      if (isa<memref::DeallocOp>(u))
        deallocs.push_back(u);
    for (Operation *dealloc : deallocs)
      rewriter.eraseOp(dealloc);
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(alloc);
    auto stack = rewriter.create<memref::AllocaOp>(alloc.getLoc(), ty);
    rewriter.replaceOp(alloc, stack.getResult());
  }
}

/// The block argument that `v` is, or that `v` reads. The AST code generator
/// keeps a reference to a tensor in a slot, and a region reads the tensor from
/// the slot before it starts.
static BlockArgument parameterOf(Value v) {
  if (auto load = v.getDefiningOp<memref::LoadOp>();
      load && load.getIndices().empty() && isa<MemRefType>(v.getType()))
    v = load.getMemRef();
  return dyn_cast<BlockArgument>(v);
}

/// `v` before `spawn`: `v` itself when it is defined outside the region, or a
/// copy of the pure operations in the region that compute it from such values.
/// Null when an operation on the way is not pure.
static Value valueBeforeSpawn(Value v, Operation *spawn, OpBuilder &b,
                              IRMapping &copied, int depth = 0) {
  if (copied.contains(v))
    return copied.lookup(v);
  Operation *def = v.getDefiningOp();
  Operation *owner = def ? def : v.getParentBlock()->getParentOp();
  if (!spawn->isAncestor(owner))
    return v;
  if (!def || depth > 8 || def->getNumRegions() != 0 || !isPure(def))
    return nullptr;
  for (Value operand : def->getOperands())
    if (!valueBeforeSpawn(operand, spawn, b, copied, depth + 1))
      return nullptr;
  b.clone(*def, copied);
  return copied.lookup(v);
}

/// The trip count of a region's parallel loop whose bounds are known only at
/// run time, computed before `spawn` as an `i32` launch value:
/// `max(end - start, 0)`, and at most the largest `i32`. The loop is
/// grid-strided, so a smaller launch still covers every pass. A loop whose
/// start carries `vx.parallel_unsigned` counts in an unsigned type, so the
/// arithmetic is unsigned. Null when the bounds cannot be computed before the
/// region.
static Value runTimeTripBeforeSpawn(Operation *spawn, Region &body,
                                    PatternRewriter &rewriter) {
  SmallVector<Operation *> inits, bounds;
  body.walk([&](Operation *o) {
    if (o->hasAttr("vx.parallel_init"))
      inits.push_back(o);
    if (o->hasAttr("vx.parallel_bound"))
      bounds.push_back(o);
  });
  if (inits.size() != 1 || bounds.size() != 1)
    return nullptr;
  OpBuilder::InsertionGuard guard(rewriter);
  rewriter.setInsertionPoint(spawn);
  IRMapping copied;
  Value start =
      valueBeforeSpawn(inits.front()->getOperand(0), spawn, rewriter, copied);
  Value end =
      valueBeforeSpawn(bounds.front()->getOperand(0), spawn, rewriter, copied);
  if (!start || !end || start.getType() != end.getType() ||
      !start.getType().isSignlessInteger())
    return nullptr;
  Location loc = spawn->getLoc();
  Type type = start.getType();
  bool isUnsigned = inits.front()->hasAttr("vx.parallel_unsigned");
  Value zero = rewriter.create<arith::ConstantIntOp>(loc, type, 0);
  Value trip = rewriter.create<arith::SubIOp>(loc, end, start);
  if (isUnsigned) {
    Value runs = rewriter.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ugt,
                                                end, start);
    trip = rewriter.create<arith::SelectOp>(loc, runs, trip, zero);
  } else {
    trip = rewriter.create<arith::MaxSIOp>(loc, trip, zero);
  }
  unsigned width = type.getIntOrFloatBitWidth();
  Type i32 = rewriter.getI32Type();
  if (width > 32) {
    Value most = rewriter.create<arith::ConstantIntOp>(loc, type, INT32_MAX);
    trip = isUnsigned
               ? rewriter.create<arith::MinUIOp>(loc, trip, most).getResult()
               : rewriter.create<arith::MinSIOp>(loc, trip, most).getResult();
    trip = rewriter.create<arith::TruncIOp>(loc, i32, trip);
  } else if (width < 32) {
    trip = isUnsigned
               ? rewriter.create<arith::ExtUIOp>(loc, i32, trip).getResult()
               : rewriter.create<arith::ExtSIOp>(loc, i32, trip).getResult();
  }
  return trip;
}

/// Gives `body` each captured value in a form that the runtime can pass to a
/// kernel, and changes it back at the start of `body`. The runtime passes a
/// kernel's scalar arguments with libffi and over the network, and both know
/// no integer wider than 64 bits and no 16-bit float. So an integer wider than
/// 64 bits goes as its 64-bit pieces, low piece first, and an `f16` or a
/// `bf16` goes as its bits in an `i16`.
static void makeCapturesPassable(Operation *spawn, Region &body,
                                 PatternRewriter &rewriter) {
  SetVector<Value> captures;
  getUsedValuesDefinedAbove(body, captures);
  Location loc = spawn->getLoc();
  Type i64 = rewriter.getI64Type();
  auto useInBody = [&](Value cap, Value inBody) {
    rewriter.replaceUsesWithIf(cap, inBody, [&](OpOperand &use) {
      return body.isAncestor(use.getOwner()->getParentRegion());
    });
  };
  for (Value cap : captures) {
    if (isa<Float16Type, BFloat16Type>(cap.getType())) {
      Value bits;
      {
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPoint(spawn);
        bits =
            rewriter.create<arith::BitcastOp>(loc, rewriter.getI16Type(), cap);
      }
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&body.front());
      useInBody(cap,
                rewriter.create<arith::BitcastOp>(loc, cap.getType(), bits));
      continue;
    }
    auto type = dyn_cast<IntegerType>(cap.getType());
    if (!type || type.getWidth() <= 64)
      continue;
    unsigned count = (type.getWidth() + 63) / 64;
    SmallVector<Value> pieces;
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(spawn);
      for (unsigned k = 0; k < count; ++k) {
        Value shifted = cap;
        if (k > 0)
          shifted = rewriter.create<arith::ShRUIOp>(
              loc, cap,
              rewriter.create<arith::ConstantIntOp>(loc, type, 64 * k));
        pieces.push_back(rewriter.create<arith::TruncIOp>(loc, i64, shifted));
      }
    }
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(&body.front());
    Value joined;
    for (unsigned k = 0; k < count; ++k) {
      Value piece = rewriter.create<arith::ExtUIOp>(loc, type, pieces[k]);
      if (k == 0) {
        joined = piece;
        continue;
      }
      piece = rewriter.create<arith::ShLIOp>(
          loc, piece, rewriter.create<arith::ConstantIntOp>(loc, type, 64 * k));
      joined = rewriter.create<arith::OrIOp>(loc, joined, piece);
    }
    useInBody(cap, joined);
  }
}

/// A launch size as source text, from the parameters of `func` and numbers,
/// for the `--emit-ptx` manifest: `(rows + 3) / 4`. Empty when the size comes
/// from anything else.
static std::string launchSizeText(Value v, func::FuncOp func, int depth = 0) {
  if (depth > 16)
    return {};
  auto names = func->getAttrOfType<ArrayAttr>("vx.param_names");
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    int64_t k = int64_t(arg.getArgNumber()) -
                (int64_t(func.getNumArguments()) - (names ? names.size() : 0));
    if (names && arg.getOwner() == &func.getBody().front() && k >= 0)
      return cast<StringAttr>(names[k]).getValue().str();
    return {};
  }
  APInt constant;
  if (matchPattern(v, m_ConstantInt(&constant)))
    return std::to_string(constant.getSExtValue());
  Operation *def = v.getDefiningOp();
  if (!def)
    return {};
  if (isa<arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp, arith::IndexCastOp>(
          def))
    return launchSizeText(def->getOperand(0), func, depth + 1);
  // A local with one store, such as `let blocks: i32 = (rows + 3) / 4;`.
  Value slot;
  if (auto load = dyn_cast<memref::LoadOp>(def))
    slot = load.getMemRef();
  else if (auto load = dyn_cast<LLVM::LoadOp>(def))
    slot = load.getAddr();
  if (slot) {
    Value stored;
    int stores = 0;
    for (Operation *user : slot.getUsers()) {
      if (auto store = dyn_cast<memref::StoreOp>(user))
        stored = store.getValue(), ++stores;
      else if (auto store = dyn_cast<LLVM::StoreOp>(user))
        stored = store.getValue(), ++stores;
    }
    return stores == 1 ? launchSizeText(stored, func, depth + 1) : "";
  }
  const char *sign =
      llvm::TypeSwitch<Operation *, const char *>(def)
          .Case<arith::AddIOp>([](auto) { return "+"; })
          .Case<arith::SubIOp>([](auto) { return "-"; })
          .Case<arith::MulIOp>([](auto) { return "*"; })
          .Case<arith::DivSIOp, arith::DivUIOp>([](auto) { return "/"; })
          .Case<arith::RemSIOp, arith::RemUIOp>([](auto) { return "%"; })
          .Default([](auto) { return nullptr; });
  if (!sign)
    return {};
  auto side = [&](Value operand) -> std::string {
    std::string text = launchSizeText(operand, func, depth + 1);
    Operation *d = operand.getDefiningOp();
    bool binary =
        d && isa<arith::AddIOp, arith::SubIOp, arith::MulIOp, arith::DivSIOp,
                 arith::DivUIOp, arith::RemSIOp, arith::RemUIOp>(d);
    return binary && !text.empty() ? "(" + text + ")" : text;
  };
  std::string lhs = side(def->getOperand(0)), rhs = side(def->getOperand(1));
  if (lhs.empty() || rhs.empty())
    return {};
  return lhs + " " + sign + " " + rhs;
}

// Inline `vx.spawn` in place for the CPU topology, or outline it into a
// kernel + `vx.launch` for device topologies.
/// Whether kernels for `chip` copy tiles with TMA: `sm_90a`, and every chip
/// from `sm_100` on. The kernel reads the tensor map from device memory, which
/// needs `fence.proxy.tensormap` and so PTX ISA 8.3. Plain `sm_90` gets 7.8.
static bool chipHasTensorMaps(StringRef chip);

/// The GPU generation that the kernels in `gpuModule` compile for.
static std::string deviceChip(gpu::GPUModuleOp gpuModule);

/// Gives each lane copy in a GPU region a tensor map of its source, which the
/// host makes before the launch, when the GPU can copy the tile with TMA. The
/// copy becomes `vx.lane_copy_async_map`, and the map goes to the kernel as one
/// more captured value. The source must come from outside the region, and the
/// tile must fit a TMA box: at most 5 dimensions of at most 256 elements, and
/// a last dimension of a multiple of 16 bytes. A kernel with a copy in the
/// code of a subgroup gets no maps, because the lanes of different subgroups
/// count different copies. Kernels that `--emit-ptx` writes get no maps
/// either: their launcher passes only the parameters of the function.
static void addLaneCopyTensorMaps(PatternRewriter &rewriter, Operation *spawn,
                                  Region &body) {
  StringRef chip;
  if (const char *env = ::getenv("VX_GPU_CHIP"); env && *env)
    chip = env;
  else if (auto attr = spawn->getAttrOfType<StringAttr>("chip"))
    chip = attr.getValue();
  if (chip.empty() || !chipHasTensorMaps(chip) ||
      spawn->getParentOfType<ModuleOp>()->hasAttr("vx.export_kernels"))
    return;
  SmallVector<vx::LaneCopyAsyncOp> copies;
  bool subgroup = false;
  body.walk([&](vx::LaneCopyAsyncOp c) {
    subgroup |= c.getSubgroup();
    copies.push_back(c);
  });
  if (subgroup)
    return;
  auto module = spawn->getParentOfType<ModuleOp>();
  Location loc = spawn->getLoc();
  Type i64 = rewriter.getI64Type();
  constexpr int64_t most = 5;
  auto encode = module.lookupSymbol<func::FuncOp>("vx_plugin_tensor_map");
  if (!encode) {
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointToStart(module.getBody());
    encode = rewriter.create<func::FuncOp>(
        loc, "vx_plugin_tensor_map",
        rewriter.getFunctionType(SmallVector<Type>(3 + 3 * most, i64), {i64}));
    encode.setPrivate();
  }
  for (vx::LaneCopyAsyncOp copy : copies) {
    auto tile = cast<MemRefType>(copy.getTile().getType());
    int64_t bytes = tile.getElementTypeBitWidth() / 8;
    Value source = copy.getSource();
    if (copy.getSerial() || body.isAncestor(source.getParentRegion()) ||
        tile.getRank() > most ||
        llvm::any_of(tile.getShape(), [](int64_t n) { return n > 256; }) ||
        tile.getShape().back() * bytes % 16 != 0)
      continue;
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(spawn);
    auto meta = rewriter.create<memref::ExtractStridedMetadataOp>(loc, source);
    Value base =
        rewriter.create<memref::ExtractAlignedPointerAsIndexOp>(loc, source);
    Value at = rewriter.create<arith::AddIOp>(
        loc, base,
        rewriter.create<arith::MulIOp>(
            loc, meta.getOffset(),
            rewriter.create<arith::ConstantIndexOp>(loc, bytes)));
    auto asI64 = [&](Value v) -> Value {
      return rewriter.create<arith::IndexCastOp>(loc, i64, v);
    };
    auto constant = [&](int64_t n) -> Value {
      return rewriter.create<arith::ConstantIntOp>(loc, i64, n);
    };
    SmallVector<Value> args{asI64(at), constant(tile.getRank()),
                            constant(bytes)};
    for (auto range : {meta.getSizes(), meta.getStrides()})
      for (int64_t d = 0; d < most; ++d)
        args.push_back(d < tile.getRank() ? asI64(range[d]) : constant(0));
    for (int64_t d = 0; d < most; ++d)
      args.push_back(constant(d < tile.getRank() ? tile.getDimSize(d) : 0));
    Value map = rewriter.create<func::CallOp>(loc, encode, args).getResult(0);
    rewriter.setInsertionPoint(copy);
    auto mapped = rewriter.create<vx::LaneCopyAsyncMapOp>(
        copy.getLoc(), rewriter.getI32Type(), copy.getTile(), source, map,
        copy.getPlace(), copy.getLanesAttr(), copy.getSerialAttr(),
        copy.getSubgroupAttr());
    rewriter.replaceOp(copy, mapped.getToken());
  }
}

/// A host scalar local is a stack slot. Reading it inside a device region
/// captures the slot, but a device can neither use the host `llvm.alloca`
/// pointer nor the descriptor of a rank-0 `memref.alloca`. Hoist the load to
/// just before the spawn so the kernel takes the scalar value instead.
static void hoistScalarSlotCaptures(SpawnOp op, Region &body,
                                    PatternRewriter &rewriter) {
  SetVector<Value> captures;
  getUsedValuesDefinedAbove(body, captures);
  for (Value slot : captures) {
    Operation *def = slot.getDefiningOp();
    if (!def || body.isAncestor(def->getParentRegion()) ||
        !isa<LLVM::AllocaOp, memref::AllocaOp>(def))
      continue;
    SmallVector<Operation *> loads;
    bool safe = true;
    for (Operation *user : slot.getUsers()) {
      if (!body.isAncestor(user->getParentRegion()))
        continue;
      Type loadedType;
      if (auto load = dyn_cast<LLVM::LoadOp>(user)) {
        if (load.getAddr() != slot) {
          safe = false;
          break;
        }
        loadedType = load.getResult().getType();
      } else if (auto load = dyn_cast<memref::LoadOp>(user)) {
        if (load.getMemRef() != slot || !load.getIndices().empty()) {
          safe = false;
          break;
        }
        loadedType = load.getResult().getType();
      } else {
        safe = false;
        break;
      }
      if (!loadedType.isIntOrFloat()) {
        safe = false;
        break;
      }
      loads.push_back(user);
    }
    if (!safe || loads.empty())
      continue;

    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(op);
    Value loaded;
    if (auto llvmLoad = dyn_cast<LLVM::LoadOp>(loads.front())) {
      loaded = LLVM::LoadOp::create(rewriter, op.getLoc(),
                                    llvmLoad.getResult().getType(), slot);
    } else {
      loaded = rewriter.create<memref::LoadOp>(op.getLoc(), slot);
    }
    for (Operation *user : loads) {
      rewriter.replaceAllUsesWith(user->getResult(0), loaded);
      rewriter.eraseOp(user);
    }
  }
}

// "file:line" of a `spawn`, or "" when the line is not known. Both code
// generators put the line in `vx.line` and the file of the function in
// `vx.file`. A `spawn` in an MLIR file has them in its location. The file of
// the module is the last choice.
static std::string sourceLineOf(Operation *op) {
  int64_t line = 0;
  StringRef file;
  if (auto attr = op->getAttrOfType<IntegerAttr>("vx.line"))
    line = attr.getInt();
  if (auto attr = op->getAttrOfType<StringAttr>("vx.file"))
    file = attr.getValue();
  op->getLoc()->walk([&](Location loc) {
    auto at = dyn_cast<FileLineColLoc>(loc);
    if (!at || at.getFilename().getValue() == "-")
      return WalkResult::advance();
    if (line == 0)
      line = at.getLine();
    if (file.empty())
      file = at.getFilename().getValue();
    return WalkResult::interrupt();
  });
  if (file.empty())
    if (auto module = op->getParentOfType<ModuleOp>())
      if (auto attr = module->getAttrOfType<StringAttr>("vx.source"))
        file = attr.getValue();
  if (line == 0)
    return "";
  return file.empty() ? std::to_string(line) : (file + ":" + Twine(line)).str();
}

struct SpawnOpLowering : public OpRewritePattern<SpawnOp> {
  using OpRewritePattern<SpawnOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SpawnOp op,
                                PatternRewriter &rewriter) const override {
    int32_t topology = op.getTopology();

    if (topology == 0) {
      Region &spawnBody = op.getBody();
      if (spawnBody.empty()) {
        rewriter.eraseOp(op);
        return success();
      }

      // The region runs here, in place. It used to be wrapped in
      // `async.execute`, which nothing downstream lowered: the module reached
      // `mlir-translate` still holding an async op, and translation refused it
      // with "Dialect `async' not found" -- so every `spawn on(Topology::CPU)`
      // failed to run at all.
      //
      // Wrapping it was the wrong shape regardless. A spawn states where a
      // region belongs, and for the host there is nothing to dispatch to; the
      // placement is a declaration the checker enforces, not a request for
      // concurrency. Running it sequentially where it was written is what the
      // program means.
      SmallVector<Value> yieldedValues;
      SmallVector<vx::YieldOp> yields;
      spawnBody.walk([&](vx::YieldOp y) { yields.push_back(y); });
      if (!yields.empty())
        llvm::append_range(yieldedValues, yields.front().getOperands());

      // The parent block splits around the spawn: everything after it becomes
      // the continuation, the region's blocks land in between, and each
      // `vx.yield` becomes a branch to the continuation. A region holding any
      // `for` or `if` is more than one block, so this cannot just splice the
      // entry block's operations.
      Block *entry = &spawnBody.front();
      Block *before = rewriter.getInsertionBlock();
      Block *continuation =
          rewriter.splitBlock(before, rewriter.getInsertionPoint());

      for (vx::YieldOp y : yields) {
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPoint(y);
        rewriter.create<cf::BranchOp>(y.getLoc(), continuation);
        rewriter.eraseOp(y);
      }

      rewriter.inlineRegionBefore(spawnBody, continuation);

      {
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointToEnd(before);
        rewriter.create<cf::BranchOp>(op.getLoc(), entry);
      }

      rewriter.replaceOp(op, yieldedValues);
      return success();
    }

    // For NPU (100) or AccCore (200), we lower to an outlined kernel.
    Region &spawnBody = op.getBody();
    if (spawnBody.empty()) {
      rewriter.eraseOp(op);
      return success();
    }

    // A dispatched kernel is called with no return value, so a region that
    // yields one hands it back through a slot the host owns: the region stores
    // into it and the host loads it after the launch. Done before captures are
    // collected, so the slot is passed like any other captured memref.
    Value resultSlot;
    SmallVector<vx::YieldOp> valueYields;
    spawnBody.walk([&](vx::YieldOp y) {
      if (y.getNumOperands() > 0)
        valueYields.push_back(y);
    });
    if (!valueYields.empty()) {
      assert(op.getNumResults() == 1 &&
             "a device spawn yields exactly one value");
      // In the function's entry block, so a spawn inside a loop reuses one
      // slot instead of growing the stack every iteration.
      Operation *scope =
          op->getParentWithTrait<OpTrait::AutomaticAllocationScope>();
      assert(scope && "a spawn sits inside a function");
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&scope->getRegion(0).front());
      resultSlot = rewriter.create<memref::AllocaOp>(
          op.getLoc(), MemRefType::get({}, op.getResult(0).getType()));
      for (vx::YieldOp y : valueYields) {
        assert(y.getNumOperands() == 1 && "a spawn yields one value");
        rewriter.setInsertionPoint(y);
        rewriter.create<memref::StoreOp>(y.getLoc(), y.getOperand(0),
                                         resultSlot);
        rewriter.modifyOpInPlace(y, [&] { y->setOperands({}); });
      }
    }

    // The launch shape that the `across` loops give (#252), as payload text: a
    // number for a constant, and `$j` for launch value j. The `vx.launch_dim`
    // ops go away here, so the kernel does not take a launch value. The launch
    // passes each one after the kernel's arguments, and the runtime reads it
    // there.
    std::string launchGrid, launchBlock;
    SmallVector<Value> launchValues;
    SmallVector<Attribute> launchTexts;
    {
      auto func = op->getParentOfType<func::FuncOp>();
      bool exporting =
          op->getParentOfType<ModuleOp>()->hasAttr("vx.export_kernels");
      SmallVector<vx::LaunchDimOp> dims;
      spawnBody.walk([&](vx::LaunchDimOp d) { dims.push_back(d); });
      for (vx::LaunchDimOp d : dims) {
        std::string text;
        APInt constant;
        if (matchPattern(d.getValue(), m_ConstantInt(&constant))) {
          text = std::to_string(constant.getSExtValue());
        } else {
          text = "$" + std::to_string(launchValues.size());
          launchValues.push_back(d.getValue());
          launchTexts.push_back(rewriter.getStringAttr(
              exporting && func ? launchSizeText(d.getValue(), func) : ""));
        }
        std::string &into = d.getAxis() == 3 ? launchBlock : launchGrid;
        if (!into.empty())
          into += ",";
        into += text;
        rewriter.eraseOp(d);
      }
    }
    // A parallel loop whose bounds are known only at run time (trip 0) passes
    // its trip as a launch value, so the runtime can size the launch.
    std::string launchTrip;
    auto parallelTrip = op->getAttrOfType<IntegerAttr>("vx_parallel_trip");
    if (parallelTrip && parallelTrip.getInt() == 0 &&
        !op->hasAttr("vx_parallel_two_level")) {
      if (Value trip = runTimeTripBeforeSpawn(op, spawnBody, rewriter)) {
        launchTrip = "$" + std::to_string(launchValues.size());
        launchValues.push_back(trip);
        launchTexts.push_back(rewriter.getStringAttr(""));
      }
    }

    addLaneCopyTensorMaps(rewriter, op, spawnBody);
    hoistScalarSlotCaptures(op, spawnBody, rewriter);

    SetVector<Value> captures;
    getUsedValuesDefinedAbove(spawnBody, captures);

    // A constant used inside the region is rematerialized in it rather than
    // passed to it.
    //
    // Vx loop bounds are literals -- `for i in 0..32` -- and they are defined
    // outside the region, so capturing them by value turns every trip count
    // into a runtime argument. That costs twice. It widens the dispatch: the
    // measured kernel took eight scalar arguments that are all constants,
    // 8 of its 36 `.param`s. And it hides the shape from the backend, which is
    // the expensive half -- with the bounds opaque, NVVM cannot unroll the
    // 16-wide inner loops, and the same kernel goes from 306 instructions of
    // straight-line arithmetic to 149 with 19 branches.
    //
    // Constant-like with no operands, so the clone is self-contained and
    // sinking it cannot reorder anything observable.
    {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(&spawnBody.front());
      for (Value cap : captures) {
        Operation *def = cap.getDefiningOp();
        if (!def || def->getNumOperands() != 0 ||
            !def->hasTrait<OpTrait::ConstantLike>())
          continue;
        Operation *inRegion = rewriter.clone(*def);
        rewriter.replaceUsesWithIf(
            cap, inRegion->getResult(0), [&](OpOperand &use) {
              return spawnBody.isAncestor(use.getOwner()->getParentRegion());
            });
      }
      // A kernel that `--emit-ptx` writes keeps its parameter types: another
      // program launches it, and CUDA reads the width from the kernel.
      if (!op->getParentOfType<ModuleOp>()->hasAttr("vx.export_kernels"))
        makeCapturesPassable(op, spawnBody, rewriter);
      captures.clear();
      getUsedValuesDefinedAbove(spawnBody, captures);
    }

    // The kernel takes the parameters of its function first, in the order
    // the function declares them, then the other captured values in the
    // order of their first use. So an edit to the region body does not
    // change the order of the parameters that a launcher passes.
    auto parentFunc = op->getParentOfType<func::FuncOp>();
    {
      auto paramIndex = [&](Value v) -> unsigned {
        auto arg = parameterOf(v);
        if (parentFunc && arg &&
            arg.getOwner() == &parentFunc.getBody().front())
          return arg.getArgNumber();
        return std::numeric_limits<unsigned>::max();
      };
      SmallVector<Value> ordered(captures.begin(), captures.end());
      llvm::stable_sort(ordered, [&](Value a, Value b) {
        return paramIndex(a) < paramIndex(b);
      });
      captures.clear();
      captures.insert(ordered.begin(), ordered.end());
    }

    // Create the outlined function at the module level
    auto module = op->getParentOfType<ModuleOp>();
    auto ip = rewriter.saveInsertionPoint();
    rewriter.setInsertionPointToEnd(module.getBody());

    SmallVector<Type> argTypes;
    for (auto val : captures) {
      argTypes.push_back(val.getType());
    }

    // Determine result types from the yield operation. The yield may live in a
    // nested block (e.g. inside control flow) now that the entire region is
    // inlined, so search the whole region rather than only the entry block's
    // terminator.
    SmallVector<Type> resultTypes;
    vx::YieldOp resultYield;
    spawnBody.walk([&](vx::YieldOp y) {
      if (!resultYield)
        resultYield = y;
    });
    if (resultYield) {
      for (auto val : resultYield.getOperands()) {
        resultTypes.push_back(val.getType());
      }
    }

    // Create the kernel op. The counter is process-global (kernel names must be
    // unique across the module) and the test harness compiles files in
    // parallel, so it must be atomic to avoid a data race / duplicate names.
    auto funcType = rewriter.getFunctionType(argTypes, resultTypes);
    static std::atomic<int> kernelIdx{0};
    std::string funcName =
        "vx_npu_kernel_" + std::to_string(kernelIdx.fetch_add(1));
    auto kernelOp = rewriter.create<vx::KernelOp>(op.getLoc(), funcName,
                                                  funcType, topology);
    // What the kernel may assume about each buffer it takes: a parameter of
    // the function that is `llvm.readonly` (a `&`) or `llvm.noalias` (a
    // `&mut`). The borrow checker proved that nothing else writes such a
    // buffer while the kernel runs. `vx.align` is the `alignment:` of the
    // buffer's memory space, 0 for none. A device kernel puts these on its
    // parameter. A tensor read from a slot parameter has `vx.tensor_access`
    // on the slot in place of the `llvm.` marks.
    {
      SmallVector<Attribute> access;
      SmallVector<int64_t> align;
      for (Value v : captures) {
        auto arg = parameterOf(v);
        StringRef kind;
        int64_t bytes = 0;
        if (parentFunc && arg &&
            arg.getOwner() == &parentFunc.getBody().front()) {
          unsigned i = arg.getArgNumber();
          if (Value(arg) != v) {
            if (auto a = parentFunc.getArgAttrOfType<StringAttr>(
                    i, "vx.tensor_access"))
              kind = a.getValue();
          } else if (parentFunc.getArgAttr(i, "llvm.readonly"))
            kind = "readonly";
          else if (parentFunc.getArgAttr(i, "llvm.noalias"))
            kind = "noalias";
          if (auto a = parentFunc.getArgAttrOfType<IntegerAttr>(i, "vx.align"))
            bytes = a.getInt();
        }
        access.push_back(rewriter.getStringAttr(kind));
        align.push_back(bytes);
      }
      if (llvm::any_of(access, [](Attribute a) {
            return !cast<StringAttr>(a).getValue().empty();
          }))
        kernelOp->setAttr("vx.arg_access", rewriter.getArrayAttr(access));
      if (llvm::any_of(align, [](int64_t a) { return a != 0; }))
        kernelOp->setAttr("vx.arg_align", rewriter.getI64ArrayAttr(align));
    }
    // The declared arch travels from the topology descriptor, via the spawn,
    // onto the outlined kernel -- a discardable attribute, so no dialect
    // change. It is what lets `materializeGpuKernels` gate device compilation
    // on the declared architecture attribute.
    if (auto arch = op->getAttrOfType<StringAttr>("arch"))
      kernelOp->setAttr("arch", arch);
    if (auto chip = op->getAttrOfType<StringAttr>("chip"))
      kernelOp->setAttr("chip", chip);
    if (auto maxnreg = op->getAttrOfType<IntegerAttr>("vx.maxnreg"))
      kernelOp->setAttr("vx.maxnreg", maxnreg);
    if (auto bytes = op->getAttrOfType<IntegerAttr>("shared_bytes"))
      kernelOp->setAttr("shared_bytes", bytes);
    // The function that holds the region, and the function parameter that
    // fills each kernel parameter (-1 for a value that is not a parameter).
    // `--emit-ptx` names the kernel and describes its parameters from these.
    if (parentFunc && module->hasAttr("vx.export_kernels")) {
      kernelOp->setAttr("vx.function", parentFunc.getSymNameAttr());
      // -2 is the count of the passes of a nest of blocks, which the caller of
      // the kernel gives.
      SmallVector<int64_t> paramOf;
      for (Value cap : captures) {
        auto arg = parameterOf(cap);
        auto count = cap.getDefiningOp<vx::TransferOp>();
        if (count && count->hasAttr("vx.arrivals")) {
          kernelOp->setAttr("vx.arrivals", count->getAttr("vx.arrivals"));
          paramOf.push_back(-2);
          continue;
        }
        paramOf.push_back(arg && arg.getOwner() == &parentFunc.getBody().front()
                              ? int64_t(arg.getArgNumber())
                              : -1);
      }
      kernelOp->setAttr("vx.param_of", rewriter.getDenseI64ArrayAttr(paramOf));
    }
    if (!launchGrid.empty()) {
      kernelOp->setAttr("vx.launch_grid", rewriter.getStringAttr(launchGrid));
      kernelOp->setAttr("vx.launch_block", rewriter.getStringAttr(launchBlock));
      if (op->hasAttr("vx.across"))
        kernelOp->setAttr("vx.across", rewriter.getUnitAttr());
      kernelOp->setAttr("vx.launch_text", rewriter.getArrayAttr(launchTexts));
    }
    // Keeps the kernel off the GPU device image: the slot is host stack.
    if (resultSlot)
      kernelOp->setAttr("vx.result_slot", rewriter.getUnitAttr());

    // The trip count `parallel_outer_for` proved for the region's outermost
    // loop, when it proved one. Carried to the kernel so the device clone can
    // grid-stride the loop and the payload can size the launch (#251). Under
    // `vx_parallel_two_level` (Vx#379) the trip is a BLOCK count instead.
    if (auto trip = op->getAttrOfType<IntegerAttr>("vx_parallel_trip"))
      kernelOp->setAttr("vx_parallel_trip", trip);
    if (op->hasAttr("vx_parallel_two_level"))
      kernelOp->setAttr("vx_parallel_two_level", rewriter.getUnitAttr());

    // Name what the region computes, so a plugin can route it to a vendor
    // kernel instead of inferring the operation from buffer shapes (#325).
    // Shape conformance alone cannot do it: for square operands every operand
    // assignment conforms, and swapping them yields a plausible matrix of wrong
    // numbers rather than a failure.
    //
    // Only a region whose whole job is the one op is classified: a matmul with
    // other computation around it is not a matmul the runtime can hand to
    // cuBLAS wholesale.
    //
    // A kernel that is not recognised carries no attribute and dispatches
    // exactly as before -- routing is an optimisation, and a kernel the
    // compiler cannot classify is not an error.
    std::string kernelRoles;
    StringRef outKind;
    StringRef kernelKind =
        kernelKindOf(spawnBody, captures, kernelRoles, outKind);
    if (!kernelKind.empty()) {
      kernelOp->setAttr("vx.kernel_kind", rewriter.getStringAttr(kernelKind));
      kernelOp->setAttr("vx.kernel_roles", rewriter.getStringAttr(kernelRoles));
      kernelOp->setAttr("vx.kernel_out_kind", rewriter.getStringAttr(outKind));
    }

    // Clone the entire region to avoid leaving SpawnOp with an invalid empty
    // region
    Region &kernelRegion = kernelOp.getBody();
    rewriter.cloneRegionBefore(spawnBody, kernelRegion, kernelRegion.end());

    // Fix up the entry block arguments to accept the captured variables
    Block &entryBlock = kernelRegion.front();
    for (auto type : argTypes) {
      entryBlock.addArgument(type, op.getLoc());
    }

    // Replace usages of captured variables inside the region with the block
    // arguments
    for (auto [cap, arg] : llvm::zip(captures, entryBlock.getArguments())) {
      Value capVal = cap;
      rewriter.replaceUsesWithIf(capVal, arg, [&](OpOperand &use) {
        return kernelRegion.isAncestor(use.getOwner()->getParentRegion());
      });
    }

    // The kernel is dispatched, not called from here, so the host's libm is not
    // reachable from inside it. `math` ops are, on either side.
    useDeviceMathIn(kernelRegion, module, rewriter);
    useStackScratchIn(kernelRegion, rewriter);

    // Replace vx.yield with vx.return
    SmallVector<vx::YieldOp> yieldsToErase;
    kernelRegion.walk(
        [&](vx::YieldOp yieldOp) { yieldsToErase.push_back(yieldOp); });
    for (auto y : yieldsToErase) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPoint(y);
      rewriter.create<vx::ReturnOp>(y.getLoc(), y.getOperands());
      rewriter.eraseOp(y);
    }

    // If the region has no terminator in the last block (e.g. empty spawn), add
    // vx.return
    for (Block &block : kernelRegion) {
      if (block.empty() || !block.back().hasTrait<OpTrait::IsTerminator>()) {
        OpBuilder::InsertionGuard guard(rewriter);
        rewriter.setInsertionPointToEnd(&block);
        rewriter.create<vx::ReturnOp>(op.getLoc(), ValueRange{});
      }
    }

    // Restore insertion point to replace vx.spawn with vx.launch
    rewriter.restoreInsertionPoint(ip);

    SmallVector<Value> launchOperands(captures.begin(), captures.end());
    llvm::append_range(launchOperands, launchValues);
    auto launchOp = rewriter.create<vx::LaunchOp>(
        op.getLoc(), resultTypes,
        SymbolRefAttr::get(rewriter.getContext(), funcName),
        rewriter.getI32IntegerAttr(topology), launchOperands);

    // The function that holds the `spawn`, and its file and line, for the
    // errors of the runtime. An inlining copies the launch into callers later,
    // so a copy still names the function that the programmer wrote it in.
    if (parentFunc)
      launchOp->setAttr("vx.source_function", parentFunc.getSymNameAttr());
    if (std::string at = sourceLineOf(op); !at.empty())
      launchOp->setAttr("vx.source_line", rewriter.getStringAttr(at));

    // Carried on the launch as well as the kernel: the launch is what lowers to
    // the dispatch call, so this is where the fact has to be to reach a plugin.
    if (!kernelKind.empty()) {
      launchOp->setAttr("vx.kernel_kind", rewriter.getStringAttr(kernelKind));
      launchOp->setAttr("vx.kernel_roles", rewriter.getStringAttr(kernelRoles));
      launchOp->setAttr("vx.kernel_out_kind", rewriter.getStringAttr(outKind));
    }
    // The trip count too, for the same reason: the launch's payload is how the
    // runtime learns how wide the strided kernel's work is (#251).
    if (auto trip = op->getAttrOfType<IntegerAttr>("vx_parallel_trip"))
      launchOp->setAttr("vx_parallel_trip", trip);
    if (!launchGrid.empty()) {
      launchOp->setAttr("vx.launch_grid", rewriter.getStringAttr(launchGrid));
      launchOp->setAttr("vx.launch_block", rewriter.getStringAttr(launchBlock));
      if (op->hasAttr("vx.across"))
        launchOp->setAttr("vx.across", rewriter.getUnitAttr());
    }
    if (!launchValues.empty())
      launchOp->setAttr("vx.launch_values",
                        rewriter.getI32IntegerAttr(launchValues.size()));
    if (!launchTrip.empty())
      launchOp->setAttr("vx.launch_trip", rewriter.getStringAttr(launchTrip));
    if (op->hasAttr("vx_parallel_two_level"))
      launchOp->setAttr("vx_parallel_two_level", rewriter.getUnitAttr());
    if (auto th = op->getAttrOfType<IntegerAttr>("vx_parallel_threads"))
      launchOp->setAttr("vx_parallel_threads", th);
    // Cooperative (Vx#379 stage C): barriers inside the thread loop. Rides to
    // the payload so every backend can refuse the host schedule, which for
    // this shape computes wrong numbers rather than slow ones.
    if (op->hasAttr("vx_parallel_coop"))
      launchOp->setAttr("vx_parallel_coop", rewriter.getUnitAttr());

    // The topology's name as the program wrote it, forwarded from the spawn.
    // A launch may have none, such as a task's. A plugin then has only the id.
    if (auto topoName = op->getAttrOfType<StringAttr>("topology_name")) {
      launchOp->setAttr("vx.topology_name", topoName);
    }
    // Whether a declared topology may run on a worker of another node. A
    // built-in has no mark, and the runtime lets a manifest send it anywhere.
    if (auto offload = op->getAttrOfType<BoolAttr>("offload")) {
      launchOp->setAttr("vx.offload", offload);
    }
    // The topology's architecture, from its descriptor.
    if (auto arch = op->getAttrOfType<StringAttr>("arch")) {
      launchOp->setAttr("vx.arch", arch);
    }

    if (resultSlot) {
      Value result = rewriter.create<memref::LoadOp>(op.getLoc(), resultSlot);
      rewriter.replaceOp(op, result);
    } else {
      rewriter.replaceOp(op, launchOp.getResults());
    }
    return success();
  }
};

/// Re-type the users of a value that has just moved into a different memory
/// space.
///
/// Only `memref.reinterpret_cast` needs this: it is the one op in the chain
/// whose RESULT type restates the memory space, so leaving it alone makes it a
/// cast between spaces and the verifier rejects it with "different memory
/// spaces specified for source type ... and result memref type". `memref.load`
/// and `memref.store` accept any space and need no change.
///
/// The casts come from the flat code generator, which emits a row view for
/// `t[i][d]` before anything knows the tile will live in shared memory -- so
/// the space cannot be filled in there and has to be threaded through here.
/// Recursive because a view of a view is a chain (#352).
static void propagateMemorySpace(Value v, Attribute space) {
  SmallVector<Operation *> users(v.getUsers().begin(), v.getUsers().end());
  for (Operation *user : users) {
    auto view = dyn_cast<memref::ReinterpretCastOp>(user);
    if (!view)
      continue;
    auto old = llvm::cast<MemRefType>(view.getResult().getType());
    if (old.getMemorySpace() == space)
      continue;
    auto retyped = MemRefType::get(old.getShape(), old.getElementType(),
                                   old.getLayout(), space);
    view.getResult().setType(retyped);
    propagateMemorySpace(view.getResult(), space);
  }
}

struct TransferOpLowering : public OpRewritePattern<TransferOp> {
  using OpRewritePattern<TransferOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(TransferOp op,
                                PatternRewriter &rewriter) const override {
    auto src = op.getOperand();
    auto srcType = dyn_cast<MemRefType>(src.getType());

    // A non-memref operand has no layout to transition: an i32 or an f32 is
    // represented the same way in every space. So when the result restates the
    // operand's type the transfer is an identity and folds to its operand --
    // placement is a type-level fact the checker has already admitted, and what
    // is left for the IR is moving bytes, which a scalar does not have.
    //
    // A non-memref transfer that DOES change type is still refused. That is the
    // implicit conversion this pattern has always been here to reject.
    if (!srcType) {
      if (src.getType() == op.getResult().getType()) {
        rewriter.replaceOp(op, src);
        return success();
      }
      op.emitError("vx.transfer of a scalar cannot change its type, but the "
                   "result type differs from the operand's.");
      return failure();
    }

    auto targetType = cast<MemRefType>(op.getResult().getType());
    LLVM_DEBUG(llvm::errs() << "[VxLowering] TransferOp lowering from "
                            << srcType << " to " << targetType << "\n");

    // A placement into an SM-scoped space is shared memory, and it is the one
    // device transfer this stage CAN express. Everything needed is already on
    // the op -- `scope = "sm"`, plus the space name, granule and slot offset
    // the checker computed -- so it becomes a workgroup-space allocation and a
    // copy into it, right here, in dialects the device pipeline accepts.
    //
    // Doing it here rather than later is what makes the kernel compilable at
    // all. `isDeviceLowerableDialect` allows arith/cf/gpu/math/memref/scf; a
    // surviving `vx.transfer` is none of those, so a kernel containing one is
    // classified not-device-ready and dropped from GPU compilation entirely --
    // silently, and the whole region falls back. That is why a tile placed in
    // SMEM produced no
    // `.shared` in the emitted PTX and no `image=` in the payload: the
    // placement disqualified the very kernel that was supposed to use it
    // (#352).
    if (auto scope = op->getAttrOfType<StringAttr>("scope")) {
      if (scope.getValue() == "sm") {
        // Integer address space 3, not `#gpu.address_space<workgroup>`. The two
        // mean the same thing to NVVM, but the symbolic attribute needs a
        // memory-space conversion registered on the type converter, and the
        // device pipeline here does not install one -- it fails with
        // "conversion of memref memory space #gpu.address_space<workgroup> to
        // integer address space failed". 3 is what NVPTX calls shared, and it
        // converts with no extra plumbing.
        Attribute workgroup = rewriter.getI64IntegerAttr(3);
        auto sharedType =
            MemRefType::get(targetType.getShape(), targetType.getElementType(),
                            targetType.getLayout(), workgroup);
        // The AST codegen path types this transfer as a dynamic memref (`?x?`),
        // so the alloca needs the sizes as SSA values, read off the source --
        // the flat path's shapes are static and contribute none. Measured, not
        // assumed: with the sizes supplied, the AST path's kernel compiles to
        // the same `.shared` PTX as the flat path's (the dims fold to constants
        // by the time NVVM sees them). A tile whose shape stays GENUINELY
        // dynamic at device compilation is untested territory, owned by #353
        // alongside the barrier -- if it fails there, it fails in
        // `deviceImageOf` with a diagnostic, not silently.
        SmallVector<Value> sharedDynSizes;
        for (int i = 0; i < sharedType.getRank(); ++i) {
          if (sharedType.isDynamicDim(i)) {
            auto idx = rewriter.create<arith::ConstantOp>(
                op.getLoc(), rewriter.getIndexAttr(i));
            sharedDynSizes.push_back(
                rewriter.create<memref::DimOp>(op.getLoc(), src, idx));
          }
        }
        // `memref.alloca`, not `alloc`: shared memory is scratch for the
        // lifetime of the kernel, not something anyone frees, and
        // convert-gpu-to-nvvm turns a workgroup-space alloca into a `.shared`
        // global rather than a call into a device allocator. Alignment 16,
        // explicitly, for the same reason the flat path stamps it: the driver
        // packs `.shared` globals by declared alignment, and LLVM's loop
        // vectorizer widens serial tile walks into 16-byte accesses that fault
        // on a 4-aligned placement (Vx#379 R3, found by compute-sanitizer).
        Value shared = rewriter.create<memref::AllocaOp>(
            op.getLoc(), sharedType, sharedDynSizes,
            rewriter.getI64IntegerAttr(16));
        // A site whose transfer carries a user lowering (#353) keeps this
        // allocation half -- the alloca, the offsets, the space propagation --
        // and skips the copy: the user's inlined body does the filling, and its
        // own trailing raw::barrier() is the synchronization (checked, E6021).
        if (!op->hasAttr("user_lowered")) {
          rewriter.create<memref::CopyOp>(op.getLoc(), src, shared);
          // The visibility barrier (#353). Every lane must see the filled tile
          // before any lane reads it; without this the transfer is relaxed and
          // a stale read is reachable -- latent while kernels launch 1x1x1,
          // measured obligation all the same. The host clone of this body gets
          // the same op; the vx-to-llvm stage erases it there (one host thread
          // orders nothing), and the device pipeline lowers it to bar.sync.
          rewriter.create<gpu::BarrierOp>(op.getLoc());
        }
        rewriter.replaceOp(op, shared);
        propagateMemorySpace(shared, workgroup);
        return success();
      }
    }

    // The plugin copies one block of bytes, and the copy keeps the strides of
    // the view. So a result with row-major strides needs a source with them. A
    // view in host memory whose elements are not in one block, such as a
    // broadcast, goes through a row-major copy here first.
    if (isDeviceTransfer(op) && sourceTopologyOf(op) == 0 &&
        targetType.getLayout().isIdentity() &&
        !srcType.getLayout().isIdentity() &&
        !memref::isStaticShapeAndContiguousRowMajor(srcType)) {
      Location loc = op.getLoc();
      SmallVector<Value> sizes;
      for (int64_t i = 0; i < srcType.getRank(); ++i)
        if (srcType.isDynamicDim(i))
          sizes.push_back(rewriter.create<memref::DimOp>(loc, src, i));
      auto rowMajor = MemRefType::get(
          srcType.getShape(), srcType.getElementType(),
          MemRefLayoutAttrInterface(), srcType.getMemorySpace());
      Value copy = rewriter.create<memref::AllocOp>(loc, rowMajor, sizes);
      rewriter.create<memref::CopyOp>(loc, src, copy);
      rewriter.modifyOpInPlace(op, [&] { op->setOperand(0, copy); });
      // The transfer reads host memory before it returns, also when it is
      // `transfer_async`.
      rewriter.setInsertionPointAfter(op);
      rewriter.create<memref::DeallocOp>(loc, copy);
      return success();
    }

    // A transfer into a device space is not a host allocation and a copy. It
    // is the plugin's allocate-and-transfer, so leave the op alone here and let
    // the LLVM stage emit that call -- getting a raw pointer out of a memref is
    // not something this stage can express.
    if (isDeviceTransfer(op))
      return failure();

    // Coming home. `transfer(x, Memory::CPU_DRAM)` where x is on a device is
    // the way back, and it is not a host allocation and a `memref.copy`: the
    // source is not host memory. Locally that copy reads a device pointer;
    // across a fleet it reads a non-canonical handle, which is an address no
    // process owns. Left to the LLVM stage below, which can get a raw pointer
    // out of a memref and call the plugin's fetch.
    //
    // This is why the way home did nothing. The op was lowered here into an
    // allocation and a copy, so no `vx.transfer` survived and nothing ever
    // called `vx_plugin_transfer_device_to_host` -- an entry point that exists,
    // is wired to the fleet routing, and had no caller in generated code.
    if (sourceTopologyOf(op) != 0)
      return failure();

    // Extract dynamic sizes from the source memref
    SmallVector<Value> dynamicSizes;
    for (int i = 0; i < srcType.getRank(); ++i) {
      if (srcType.isDynamicDim(i)) {
        auto indexAttr = rewriter.getIndexAttr(i);
        auto indexVal =
            rewriter.create<arith::ConstantOp>(op.getLoc(), indexAttr);
        auto dimVal =
            rewriter.create<memref::DimOp>(op.getLoc(), src, indexVal);
        dynamicSizes.push_back(dimVal);
      }
    }

    // Emit memref.alloc on target topology with the dynamic sizes
    auto allocOp =
        rewriter.create<memref::AllocOp>(op.getLoc(), targetType, dynamicSizes);

    // Emit memref.copy from src to alloc
    rewriter.create<memref::CopyOp>(op.getLoc(), src, allocOp);

    // The `vx.free` that placeTransferFrees put after its last use becomes a
    // `memref.dealloc` in lowerHostFrees.
    rewriter.replaceOp(op, allocOp.getResult());
    return success();
  }
};

// Every value that names the same memory as `buffer`: the buffer and its views
// and casts. Returns false if the memory can outlive the function's own uses:
// returned, yielded, stored, passed to a block argument, or converted into a
// value the analysis cannot follow, such as a struct field.
static bool collectAliases(Value buffer, SmallVectorImpl<Value> &aliases) {
  SmallVector<Value> work{buffer};
  llvm::DenseSet<Value> seen;
  while (!work.empty()) {
    Value value = work.pop_back_val();
    if (!seen.insert(value).second)
      continue;
    aliases.push_back(value);
    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      if (user->hasTrait<OpTrait::ReturnLike>() ||
          isa<BranchOpInterface, UnrealizedConversionCastOp, LLVM::StoreOp>(
              user))
        return false;
      if (auto store = dyn_cast<memref::StoreOp>(user);
          store && store.getValueToStore() == value) {
        // A `let mut` variable is a stack slot holding the buffer. If nothing
        // else is ever stored there, each read of the slot is the buffer.
        Value slot = store.getMemref();
        const bool onlyThisStoreAndReads =
            slot.getDefiningOp<memref::AllocaOp>() &&
            llvm::all_of(slot.getUsers(), [&](Operation *u) {
              return u == user || isa<memref::LoadOp>(u);
            });
        if (!onlyThisStoreAndReads)
          return false;
        // The slot keeps the buffer live between the store and a read.
        if (seen.insert(slot).second)
          aliases.push_back(slot);
        for (Operation *u : slot.getUsers())
          if (auto load = dyn_cast<memref::LoadOp>(u))
            work.push_back(load.getResult());
        continue;
      }
      if (isa<ViewLikeOpInterface, CastOpInterface>(user))
        for (Value result : user->getResults())
          if (isa<BaseMemRefType>(result.getType()))
            work.push_back(result);
    }
  }
  return true;
}
// The topology a function marks a placed parameter or result with,
// `{vx.placed = 500 : i32}`.
static std::optional<int32_t> placedTopology(Attribute attr) {
  if (auto value = dyn_cast_or_null<IntegerAttr>(attr))
    return static_cast<int32_t>(value.getInt());
  return std::nullopt;
}

// Put a `vx.free` where the buffer made by `transfer` dies.
//
// It dies inside a block that uses it and does not pass it on: the free goes
// after the last use there. It also dies on an edge from a block that passes
// it on to a block that does not need it, such as the exit of a loop that read
// it: the free goes at the start of that block, or on a new block on the edge
// when other paths reach it too. A buffer that escapes is not freed.
static void placeTransferFree(vx::TransferOp transfer) {
  Value buffer = transfer.getResult();
  SmallVector<Value> aliases;
  if (!collectAliases(buffer, aliases))
    return;
  // An owner's drop frees it, a function it is passed to by value does, or a
  // free after its copy for such a function does. What is left is a temporary
  // nothing names, `print(transfer(..))`.
  for (Value alias : aliases)
    for (OpOperand &use : alias.getUses()) {
      if (isa<vx::DropOp, vx::FreeOp>(use.getOwner()))
        return;
      auto call = dyn_cast<func::CallOp>(use.getOwner());
      if (!call)
        continue;
      auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
          call, call.getCalleeAttr());
      if (callee && placedTopology(
                        callee.getArgAttr(use.getOperandNumber(), "vx.placed")))
        return;
    }

  Operation *scope =
      transfer->getParentWithTrait<OpTrait::IsIsolatedFromAbove>();
  Liveness liveness(scope);
  // A `let mut` slot is live before the transfer too; only blocks the
  // transfer dominates can free what it made.
  DominanceInfo dominance(scope);
  auto liveIn = [&](Block *block) {
    return llvm::any_of(aliases, [&](Value a) {
      return liveness.getLiveness(block)->isLiveIn(a);
    });
  };
  auto liveOut = [&](Block *block) {
    return llvm::any_of(aliases, [&](Value a) {
      return liveness.getLiveness(block)->isLiveOut(a);
    });
  };

  Location loc = transfer.getLoc();
  IntegerAttr topology = transfer.getTargetTopologyAttr();
  OpBuilder builder(transfer);
  auto freeAt = [&](Block *block, Block::iterator at) {
    builder.setInsertionPoint(block, at);
    builder.create<vx::FreeOp>(loc, buffer, topology);
  };

  Region *region = buffer.getParentRegion();
  llvm::SmallSetVector<Block *, 4> deadOnEntry;
  llvm::SmallSetVector<std::pair<Block *, Block *>, 4> deadEdges;
  for (Block &block : *region) {
    const bool defined = buffer.getParentBlock() == &block;
    if (!dominance.dominates(buffer.getParentBlock(), &block) ||
        (!defined && !liveIn(&block)))
      continue;
    if (liveOut(&block)) {
      for (Block *succ : block.getSuccessors())
        if (!liveIn(succ)) {
          deadOnEntry.insert(succ);
          deadEdges.insert({&block, succ});
        }
      continue;
    }
    Operation *last = defined ? transfer.getOperation() : nullptr;
    for (Value alias : aliases)
      for (Operation *user : alias.getUsers())
        if (Operation *inBlock = block.findAncestorOpInBlock(*user))
          if (!last || last->isBeforeInBlock(inBlock))
            last = inBlock;
    assert((!last || !last->hasTrait<OpTrait::IsTerminator>()) &&
           "a terminator that uses the buffer keeps it live out of the block");
    freeAt(&block, last ? std::next(Block::iterator(last)) : block.begin());
  }

  for (Block *succ : deadOnEntry) {
    // Every way into `succ` carries the buffer: free it once, on entry.
    const bool everyPredCarriesIt =
        llvm::all_of(succ->getPredecessors(), [&](Block *pred) {
          return deadEdges.contains({pred, succ});
        });
    if (everyPredCarriesIt) {
      freeAt(succ, succ->begin());
      continue;
    }
    // Otherwise free it on a new block on each edge that carries it.
    for (auto [pred, target] : deadEdges) {
      if (target != succ)
        continue;
      SmallVector<Location> argLocs(succ->getNumArguments(), loc);
      Block *edge =
          builder.createBlock(succ, succ->getArgumentTypes(), argLocs);
      builder.create<vx::FreeOp>(loc, buffer, topology);
      builder.create<cf::BranchOp>(loc, succ, edge->getArguments());
      Operation *term = pred->getTerminator();
      for (unsigned i = 0; i < term->getNumSuccessors(); ++i)
        if (term->getSuccessor(i) == succ)
          term->setSuccessor(edge, i);
    }
  }
}

static LLVM::LLVMFuncOp getOrDeclareRuntimeFn(OpBuilder &builder,
                                              ModuleOp module, Location loc,
                                              StringRef name, Type result,
                                              ArrayRef<Type> params);

// `VX_CTRL_WAIT`, `VX_CTRL_WAIT_FOR_TENSORS` and `VX_CTRL_WAIT_FOR_THREAD` in
// include/vx_hardware_runtime.h.
constexpr int32_t kCtrlWait = 0x05;
constexpr int32_t kCtrlWaitForTensors = 0x06;
constexpr int32_t kCtrlWaitForThread = 0x07;

static int32_t dtypeCode(Type t);

// "Warning at file:line:col: " for an operation from the source, else
// "Warning in function `f`: ". The driver prints only the message. The flat
// code generator gives an operation no source position, only a line of its
// own MLIR text, whose file is "-".
static std::string warningAt(Operation *op) {
  std::string prefix;
  op->getLoc()->walk([&](Location loc) {
    auto file = dyn_cast<FileLineColLoc>(loc);
    if (!file || file.getFilename().getValue() == "-")
      return WalkResult::advance();
    prefix = ("Warning at " + file.getFilename().getValue() + ":" +
              Twine(file.getLine()) + ":" + Twine(file.getColumn()) + ": ")
                 .str();
    return WalkResult::interrupt();
  });
  if (prefix.empty())
    if (auto func = op->getParentOfType<func::FuncOp>())
      prefix = ("Warning in function `" + func.getSymName() + "`: ").str();
  return prefix.empty() ? "Warning: " : prefix;
}

// Why `user` needs the copy, which it reaches through `value`.
static std::string whyItNeedsTheCopy(Operation *user, Value value) {
  if (auto store = dyn_cast<memref::StoreOp>(user)) {
    if (store.getMemref() != value)
      return "the program stores the copy somewhere else";
    if (store.getIndices().empty() && value.getDefiningOp<memref::AllocaOp>())
      return "the variable that holds the copy is assigned again";
    return "the program writes an element of the copy";
  }
  if (auto call = dyn_cast<func::CallOp>(user))
    return ("the call to `" + call.getCallee() +
            "` can change the copy or keep it")
        .str();
  if (isa<func::ReturnOp>(user))
    return "the function returns the copy";
  return ("`" + user->getName().getStringRef() +
          "` can change the copy or keep it")
      .str();
}

// The operation that needs the copy a transfer makes, and the value it reaches
// it through. Null when every use of the copy only reads it: an element load,
// a shape read, a view, a `let` that holds it, or a `&` argument of a call.
static std::pair<Operation *, Value>
useThatNeedsTheCopy(Value copy, SmallVectorImpl<vx::DropOp> &drops) {
  SmallVector<Value> work{copy};
  llvm::DenseSet<Value> seen;
  while (!work.empty()) {
    Value value = work.pop_back_val();
    if (!seen.insert(value).second)
      continue;
    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      if (auto drop = dyn_cast<vx::DropOp>(user)) {
        drops.push_back(drop);
        continue;
      }
      if (auto load = dyn_cast<memref::LoadOp>(user);
          load && load.getMemRef() == value)
        continue;
      if (isa<memref::DimOp>(user))
        continue;
      // The offset, sizes and strides are numbers. An index check reads them.
      if (auto meta = dyn_cast<memref::ExtractStridedMetadataOp>(user)) {
        work.push_back(meta.getBaseBuffer());
        continue;
      }
      if (isa<ViewLikeOpInterface, memref::CastOp>(user)) {
        for (Value result : user->getResults())
          work.push_back(result);
        continue;
      }
      if (auto store = dyn_cast<memref::StoreOp>(user);
          store && store.getValueToStore() == value) {
        // A `let` slot whose other users only read it.
        Value slot = store.getMemref();
        if (!slot.getDefiningOp<memref::AllocaOp>())
          return {user, value};
        for (Operation *u : slot.getUsers())
          if (u != user && !isa<memref::LoadOp>(u))
            return {u, slot};
        for (Operation *u : slot.getUsers())
          if (auto load = dyn_cast<memref::LoadOp>(u))
            work.push_back(load.getResult());
        continue;
      }
      if (auto call = dyn_cast<func::CallOp>(user)) {
        auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
            call, call.getCalleeAttr());
        if (callee && !callee.isExternal() &&
            callee.getArgAttr(use.getOperandNumber(), "llvm.readonly"))
          continue;
      }
      return {user, value};
    }
  }
  return {nullptr, nullptr};
}

// Whether the callee of `call` only reads the buffer of operand `n`: its
// parameter is `llvm.readonly`, or a slot with `vx.tensor_access = "readonly"`.
static bool calleeOnlyReads(func::CallOp call, unsigned n) {
  auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
      call, call.getCalleeAttr());
  if (!callee || callee.isExternal())
    return false;
  if (callee.getArgAttr(n, "llvm.readonly"))
    return true;
  auto access = callee.getArgAttrOfType<StringAttr>(n, "vx.tensor_access");
  return access && access.getValue() == "readonly";
}

// Whether code can write the memory of `arg` through it: an element store, an
// atomic, an `mlir!` block, or a call whose parameter is not `llvm.readonly`.
// A load, a shape read, a view and a `let` slot that holds it only read it.
static bool mayWriteThrough(Value arg) {
  SmallVector<Value> work{arg};
  llvm::DenseSet<Value> seen;
  while (!work.empty()) {
    Value value = work.pop_back_val();
    if (!seen.insert(value).second)
      continue;
    for (OpOperand &use : value.getUses()) {
      Operation *user = use.getOwner();
      if (auto load = dyn_cast<memref::LoadOp>(user);
          load && load.getMemRef() == value)
        continue;
      if (isa<memref::DimOp, vx::DropOp>(user))
        continue;
      if (auto meta = dyn_cast<memref::ExtractStridedMetadataOp>(user)) {
        work.push_back(meta.getBaseBuffer());
        continue;
      }
      if (isa<ViewLikeOpInterface, memref::CastOp>(user)) {
        for (Value result : user->getResults())
          work.push_back(result);
        continue;
      }
      if (auto store = dyn_cast<memref::StoreOp>(user)) {
        // The `let` slot of the parameter: its loads are the parameter again.
        Value slot = store.getMemref();
        if (store.getValueToStore() != value ||
            !slot.getDefiningOp<memref::AllocaOp>())
          return true;
        for (OpOperand &u : slot.getUses()) {
          if (auto load = dyn_cast<memref::LoadOp>(u.getOwner()))
            work.push_back(load.getResult());
          // The AST code generator passes a `&` tensor to a call in a slot.
          else if (auto call = dyn_cast<func::CallOp>(u.getOwner());
                   call && !calleeOnlyReads(call, u.getOperandNumber()))
            return true;
        }
        continue;
      }
      if (auto call = dyn_cast<func::CallOp>(user)) {
        if (calleeOnlyReads(call, use.getOperandNumber()))
          continue;
        return true;
      }
      if (auto effects = dyn_cast<MemoryEffectOpInterface>(user)) {
        SmallVector<MemoryEffects::EffectInstance> list;
        effects.getEffectsOnValue(value, list);
        if (llvm::none_of(list, [](const MemoryEffects::EffectInstance &e) {
              return isa<MemoryEffects::Write, MemoryEffects::Free>(
                  e.getEffect());
            }))
          continue;
      }
      return true;
    }
  }
  return false;
}

// Whether code can write the tensor that the slot parameter `slot` holds. The
// AST code generator passes a `&` tensor as a slot.
static bool mayWriteThroughSlot(Value slot) {
  for (OpOperand &use : slot.getUses()) {
    Operation *user = use.getOwner();
    if (auto load = dyn_cast<memref::LoadOp>(user)) {
      if (mayWriteThrough(load.getResult()))
        return true;
      continue;
    }
    if (auto call = dyn_cast<func::CallOp>(user);
        call && calleeOnlyReads(call, use.getOperandNumber()))
      continue;
    return true;
  }
  return false;
}

// A `&` parameter is `llvm.readonly`, as Rust marks a `&T`. But the element
// atomics of `core::sync::atomic` change a tensor through a `&`, and so does a
// function that passes one on to them. Drops the mark from each parameter that
// code can write through, until no mark changes: a call keeps a mark only when
// the callee's parameter has it. A slot parameter has the mark as
// `vx.tensor_access = "readonly"`. A `&` that is not a tensor is also
// `llvm.noalias`, which goes with `llvm.readonly`.
static void dropReadonlyOfWrittenParameters(ModuleOp module) {
  for (bool changed = true; changed;) {
    changed = false;
    module.walk([&](func::FuncOp f) {
      if (f.isExternal())
        return;
      for (unsigned i = 0; i < f.getNumArguments(); ++i) {
        if (f.getArgAttr(i, "llvm.readonly") &&
            mayWriteThrough(f.getArgument(i))) {
          f.removeArgAttr(i, "llvm.readonly");
          f.removeArgAttr(i, "llvm.noalias");
          changed = true;
        }
        auto access = f.getArgAttrOfType<StringAttr>(i, "vx.tensor_access");
        if (access && access.getValue() == "readonly" &&
            mayWriteThroughSlot(f.getArgument(i))) {
          f.removeArgAttr(i, "vx.tensor_access");
          changed = true;
        }
      }
    });
  }
}

// A parameter of the function `v` is in: its block argument, or a load of the
// argument's slot, which is how the AST code generator reads a `&` parameter.
static bool isParameter(Value v) {
  if (auto load = v.getDefiningOp<memref::LoadOp>();
      load && load.getIndices().empty())
    v = load.getMemRef();
  auto arg = dyn_cast<BlockArgument>(v);
  return arg && arg.getOwner()->isEntryBlock() &&
         isa<func::FuncOp>(arg.getOwner()->getParentOp());
}

// A tensor that `tensorsToWaitFor` can describe: a strided memref of elements,
// not a slot.
static bool isTensorToWaitFor(Type t) {
  auto type = dyn_cast<MemRefType>(t);
  return type && !isa<MemRefType>(type.getElementType()) &&
         (type.getLayout().isIdentity() ||
          isa<StridedLayoutAttr>(type.getLayout()));
}

// A `vx_wait_for_tensors` for `vx_plugin_control`, with a descriptor for each
// of `tensors` as a launch passes it. The stack slots go in the entry block of
// `func`, so a wait in a loop does not grow the stack.
static Value tensorsToWaitFor(OpBuilder &b, Location loc, func::FuncOp func,
                              int32_t topology, ValueRange tensors) {
  MLIRContext *ctx = b.getContext();
  auto ptrType = LLVM::LLVMPointerType::get(ctx);
  auto i32Type = b.getI32Type();
  auto i64Type = b.getI64Type();
  auto payloadType = LLVM::LLVMStructType::getLiteral(
      ctx, {i32Type, i32Type, ptrType, ptrType});
  const int32_t count = static_cast<int32_t>(tensors.size());
  SmallVector<Type> descTypes;
  SmallVector<Value> descs, slots;
  Value args, tags, payload;
  {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(&func.getBody().front());
    Value one =
        b.create<LLVM::ConstantOp>(loc, i64Type, b.getI64IntegerAttr(1));
    Value all = b.create<LLVM::ConstantOp>(
        loc, i64Type, b.getI64IntegerAttr(std::max(count, 1)));
    for (Value t : tensors) {
      const int64_t rank = cast<MemRefType>(t.getType()).getRank();
      SmallVector<Type> fields{ptrType, ptrType, i64Type};
      if (rank > 0)
        fields.append(2, LLVM::LLVMArrayType::get(i64Type, rank));
      descTypes.push_back(LLVM::LLVMStructType::getLiteral(ctx, fields));
      descs.push_back(
          b.create<LLVM::AllocaOp>(loc, ptrType, descTypes.back(), one));
      slots.push_back(b.create<LLVM::AllocaOp>(loc, ptrType, ptrType, one));
    }
    args = b.create<LLVM::AllocaOp>(loc, ptrType, ptrType, all);
    tags = b.create<LLVM::AllocaOp>(loc, ptrType, i32Type, all);
    payload = b.create<LLVM::AllocaOp>(loc, ptrType, payloadType, one);
  }
  auto i64 = [&](Value index) -> Value {
    return b.create<arith::IndexCastOp>(loc, i64Type, index);
  };
  auto i32 = [&](int32_t value) -> Value {
    return b.create<LLVM::ConstantOp>(loc, i32Type, b.getI32IntegerAttr(value));
  };
  for (auto [i, t] : llvm::enumerate(tensors)) {
    auto type = cast<MemRefType>(t.getType());
    auto meta = b.create<memref::ExtractStridedMetadataOp>(loc, t);
    Value aligned = b.create<LLVM::IntToPtrOp>(
        loc, ptrType,
        i64(b.create<memref::ExtractAlignedPointerAsIndexOp>(loc, t)));
    Value desc = b.create<LLVM::UndefOp>(loc, descTypes[i]);
    desc =
        b.create<LLVM::InsertValueOp>(loc, desc, aligned, ArrayRef<int64_t>{0});
    desc =
        b.create<LLVM::InsertValueOp>(loc, desc, aligned, ArrayRef<int64_t>{1});
    desc = b.create<LLVM::InsertValueOp>(loc, desc, i64(meta.getOffset()),
                                         ArrayRef<int64_t>{2});
    for (int64_t d = 0; d < type.getRank(); ++d) {
      desc = b.create<LLVM::InsertValueOp>(loc, desc, i64(meta.getSizes()[d]),
                                           ArrayRef<int64_t>{3, d});
      desc = b.create<LLVM::InsertValueOp>(loc, desc, i64(meta.getStrides()[d]),
                                           ArrayRef<int64_t>{4, d});
    }
    b.create<LLVM::StoreOp>(loc, desc, descs[i]);
    b.create<LLVM::StoreOp>(loc, descs[i], slots[i]);
    b.create<LLVM::StoreOp>(
        loc, slots[i],
        b.create<LLVM::GEPOp>(loc, ptrType, ptrType, args,
                              ArrayRef<LLVM::GEPArg>{static_cast<int32_t>(i)}));
    // The tag of a tensor argument of a launch.
    const int32_t tag = static_cast<int32_t>(type.getRank()) << 16 |
                        dtypeCode(type.getElementType()) << 8;
    b.create<LLVM::StoreOp>(
        loc, i32(tag),
        b.create<LLVM::GEPOp>(loc, ptrType, i32Type, tags,
                              ArrayRef<LLVM::GEPArg>{static_cast<int32_t>(i)}));
  }
  auto field = [&](int32_t k) -> Value {
    return b.create<LLVM::GEPOp>(loc, ptrType, payloadType, payload,
                                 ArrayRef<LLVM::GEPArg>{0, k});
  };
  b.create<LLVM::StoreOp>(loc, i32(topology), field(0));
  b.create<LLVM::StoreOp>(loc, i32(count), field(1));
  b.create<LLVM::StoreOp>(loc, args, field(2));
  b.create<LLVM::StoreOp>(loc, tags, field(3));
  return payload;
}

// Waits at each return of `func` for every launch on `topology`, through
// `VX_CTRL_WAIT`.
static void waitForLaunchesAtReturns(func::FuncOp func, int32_t topology) {
  ModuleOp module = func->getParentOfType<ModuleOp>();
  MLIRContext *ctx = module.getContext();
  OpBuilder b = OpBuilder::atBlockBegin(&func.front());
  auto i32Type = b.getI32Type();
  auto ptrType = LLVM::LLVMPointerType::get(ctx);
  getOrDeclareRuntimeFn(b, module, UnknownLoc::get(ctx), "vx_plugin_control",
                        i32Type, {i32Type, ptrType});
  Value one = b.create<LLVM::ConstantOp>(func.getLoc(), b.getI64Type(),
                                         b.getI64IntegerAttr(1));
  Value slot = b.create<LLVM::AllocaOp>(func.getLoc(), ptrType, i32Type, one);
  SmallVector<func::ReturnOp> returns;
  func.walk([&](func::ReturnOp r) { returns.push_back(r); });
  for (func::ReturnOp r : returns) {
    b.setInsertionPoint(r);
    Location loc = r.getLoc();
    b.create<LLVM::StoreOp>(
        loc,
        b.create<LLVM::ConstantOp>(loc, i32Type, b.getI32IntegerAttr(topology)),
        slot);
    Value opcode = b.create<LLVM::ConstantOp>(loc, i32Type,
                                              b.getI32IntegerAttr(kCtrlWait));
    b.create<LLVM::CallOp>(loc, TypeRange{i32Type},
                           SymbolRefAttr::get(ctx, "vx_plugin_control"),
                           ValueRange{opcode, slot});
  }
}

// Skip the copy of a transfer that sema marked `shared`: the edge is `:
// shared`, so the target can read the source's memory. Its source is a `&`
// parameter, a place reached through a shared reference that a parameter holds
// (`source_borrowed_for_call`), or a view of memory from a `*const` pointer
// (`read_only_source`). The caller cannot change the first two during the
// call, and nothing can change memory behind a `*const` pointer. So when every
// use of the copy only reads it, the source can stand in for the copy.
// Otherwise the copy stays, and a warning names what needs it.
//
// A transfer to the CPU then waits for the GPU launches that write the source.
// A transfer to a device reads host memory, which no launch writes. But the
// device can still read a `&` parameter after the call returns, and then the
// caller can change it. So each return of the function waits for the device.
static void elideSharedTransfers(ModuleOp module) {
  SmallVector<vx::TransferOp> transfers;
  module.walk([&](vx::TransferOp t) {
    if (t->hasAttr("shared"))
      transfers.push_back(t);
  });
  // The functions whose returns wait for a device, with its topology.
  llvm::MapVector<func::FuncOp, int32_t> waitAtReturns;
  for (vx::TransferOp t : transfers) {
    Value src = t.getOperand();
    auto srcType = dyn_cast<MemRefType>(src.getType());
    auto copyType = dyn_cast<MemRefType>(t.getResult().getType());
    if (!srcType || !copyType)
      continue;
    const bool toDevice = isDeviceTransfer(t);
    const bool readOnlySource = t->hasAttr("read_only_source");
    StringRef reader = toDevice ? "The device" : "The CPU";
    StringRef transfer =
        toDevice ? "a transfer to device memory" : "a transfer to CPU_DRAM";
    // A parameter that the function owns is freed before the function
    // returns, so a device must not read it after the call. Sema tells a `&`
    // parameter from one taken by value.
    const bool borrowedForCall = t->hasAttr("source_borrowed_for_call") ||
                                 (!toDevice && isParameter(src));
    if (!borrowedForCall && !readOnlySource) {
      t.emitWarning() << warningAt(t) << "this transfer copies the tensor. "
                      << reader
                      << " can read it in place only when it is a `&` "
                         "parameter of this function or reached through one, "
                         "or a view of memory from a `*const` pointer.";
      continue;
    }
    if (srcType.getShape() != copyType.getShape() ||
        srcType.getElementType() != copyType.getElementType() ||
        srcType.getLayout() != copyType.getLayout()) {
      t.emitWarning() << warningAt(t)
                      << "this transfer copies the tensor, because the copy "
                         "has a different shape or layout.";
      continue;
    }
    SmallVector<vx::DropOp> drops;
    auto [user, through] = useThatNeedsTheCopy(t.getResult(), drops);
    if (user) {
      user->emitWarning() << warningAt(user) << transfer
                          << " copies a tensor, because "
                          << whyItNeedsTheCopy(user, through) << ". " << reader
                          << " reads the tensor in place only when every use "
                             "of the copy reads it.";
      continue;
    }

    Location loc = t.getLoc();
    OpBuilder builder(t);
    auto func = t->getParentOfType<func::FuncOp>();
    if (toDevice) {
      if (!readOnlySource)
        waitAtReturns.insert(
            {func, static_cast<int32_t>(t.getTargetTopology())});
    } else {
      // Wait for the GPU launches that write `src`, through
      // `vx_plugin_control(VX_CTRL_WAIT_FOR_TENSORS, ...)`.
      auto ptrType = LLVM::LLVMPointerType::get(module.getContext());
      auto i32Type = builder.getI32Type();
      assert(isTensorToWaitFor(srcType) &&
             "the source is a strided memref of elements");
      Value tensors = tensorsToWaitFor(builder, loc, func, sourceTopologyOf(t),
                                       ValueRange{src});
      Value opcode = builder.create<LLVM::ConstantOp>(
          loc, i32Type, builder.getI32IntegerAttr(kCtrlWaitForTensors));
      // An unknown location: LLVM refuses a declaration with debug info.
      getOrDeclareRuntimeFn(builder, module,
                            UnknownLoc::get(module.getContext()),
                            "vx_plugin_control", i32Type, {i32Type, ptrType});
      builder.create<LLVM::CallOp>(
          loc, TypeRange{i32Type},
          SymbolRefAttr::get(module.getContext(), "vx_plugin_control"),
          ValueRange{opcode, tensors});
    }

    Value inPlace = src;
    if (srcType != copyType)
      inPlace = builder.create<memref::MemorySpaceCastOp>(loc, copyType, src);
    for (vx::DropOp drop : drops)
      drop.erase();
    t.getResult().replaceAllUsesWith(inPlace);
    t.erase();
  }
  for (auto [func, topology] : waitAtReturns)
    waitForLaunchesAtReturns(func, topology);
}

// Give every buffer a transfer allocates a `vx.free` after its last use.
//
// Runs before the transfers are lowered, while it is still clear which values
// they made. A shared-memory tile is scratch on the stack and needs no free,
// and a transfer of a scalar allocates nothing.
static void placeTransferFrees(ModuleOp module) {
  SmallVector<vx::TransferOp> transfers;
  module.walk([&](vx::TransferOp t) {
    auto scope = t->getAttrOfType<StringAttr>("scope");
    if (isa<MemRefType>(t.getResult().getType()) &&
        !(scope && scope.getValue() == "sm"))
      transfers.push_back(t);
  });
  for (vx::TransferOp t : transfers)
    placeTransferFree(t);
}

// Turn a `vx.free` of a host buffer into a `memref.dealloc`. A free of a
// buffer that is still a `vx.transfer` is on a device, and waits for the LLVM
// stage, which lowers it with the transfer.
static LogicalResult lowerHostFrees(ModuleOp module) {
  SmallVector<vx::FreeOp> frees;
  module.walk([&](vx::FreeOp f) { frees.push_back(f); });
  for (vx::FreeOp f : frees) {
    // A transfer's buffer, or a placed one this function was given or a call
    // returned, is freed through the plugin at the LLVM stage.
    Operation *def = f.getBuffer().getDefiningOp();
    auto alloc = dyn_cast_or_null<memref::AllocOp>(def);
    if (!alloc)
      continue;
    OpBuilder builder(f);
    // Memory space 0, so memref-to-llvm can call the standard `free`.
    MemRefType type = alloc.getType();
    auto hostType = MemRefType::get(type.getShape(), type.getElementType());
    Value host =
        builder.create<memref::MemorySpaceCastOp>(f.getLoc(), hostType, alloc);
    builder.create<memref::DeallocOp>(f.getLoc(), host);
    f.erase();
  }
  return success();
}

/// A transfer into shared memory written outside a `spawn on` region. Shared
/// memory belongs to the threads of one block on the device, and the host has
/// none: the transfer's `gpu.barrier` would otherwise reach LLVM translation in
/// a host function, with an error that names the op rather than the mistake.
static LogicalResult diagnoseHostSharedMemoryTransfers(Operation *root) {
  bool failed = false;
  root->walk([&](vx::TransferOp transfer) {
    auto scope = transfer->getAttrOfType<StringAttr>("scope");
    if (!scope || scope.getValue() != "sm" ||
        transfer->getParentOfType<vx::SpawnOp>() ||
        transfer->getParentOfType<vx::KernelOp>())
      return;
    StringRef space = "shared memory";
    if (auto s = transfer->getAttrOfType<StringAttr>("space"))
      space = s.getValue();
    transfer.emitError()
        << "a transfer into " << space
        << " must be inside a `spawn on` region: it is shared memory, which "
           "belongs to the threads of one block on the device, and the host "
           "has none";
    failed = true;
  });
  return failure(failed);
}

/// Reject a placed region the target cannot run and the host cannot either.
///
/// A region runs on the device when it is a matmul the plugin routes
/// (`kernelKindOf`) or when it gets a device copy (`spawnRunsOnDevice`). Any
/// other region falls back to the host, which is not an error on its own. That
/// reasoning holds exactly while the operands are host memory, and
/// stops the moment one has been transferred into a space declared
/// `managed: explicit` -- because the fallback then *is* a host read of memory
/// the declaration says the host cannot read. It is the same access the checker
/// already rejects when a program writes it out; `o[0][0]` after a transfer to
/// GPU_HBM is refused today. The difference is that this one is implicit,
/// created by the fallback rather than by the programmer, so nothing looked at
/// it.
///
/// Unchecked it is not a diagnostic at all. On an A100 the outlined kernel
/// dereferences device memory and the process dies inside vx_npu_kernel_0,
/// three frames below anything naming a cause (#251, #348). On a machine with
/// no device the transfer is a no-op, the pointers stay host pointers and it
/// passes -- which is how a placed kernel sat in the passing set while
/// faulting on every GPU it was written for.
///
/// Run before the conversion rather than inside the rewrite: a pattern that
/// fails is retried, so the same message arrived several times and left behind
/// a half-rewritten region that then produced a dominance error of its own.
/// Deliberately not conditioned on the compiling machine having a GPU. The
/// question is whether this *program* can execute as written, and one asking
/// for a kernel the compiler cannot emit for the device it named cannot, on any
/// machine. Answering it differently per build box is how the fault hid.
static bool spawnRunsOnDevice(vx::SpawnOp spawn,
                              bool valueInDeviceMemory = false,
                              std::string *spirvReason = nullptr);

static LogicalResult diagnoseUnrunnableSpawns(Operation *root) {
  bool failed = false;
  root->walk([&](vx::SpawnOp spawn) {
    int32_t topology = spawn.getTopology();

    // A host region carries control flow like any other code. It used to be
    // refused here, because it was wrapped in `async.execute` and that op takes
    // a single block -- so `spawn on(Topology::CPU) { for ... }` was rejected
    // for a reason that was about the lowering rather than about the program.
    // The region is inlined now, and a loop or branch in it is ordinary.
    if (topology == 0)
      return;

    Region &body = spawn.getBody();
    if (body.empty())
      return;
    SetVector<Value> captures;
    getUsedValuesDefinedAbove(body, captures);
    std::string spirvReason, roles;
    StringRef outKind;
    if (!kernelKindOf(body, captures, roles, outKind).empty() ||
        spawnRunsOnDevice(spawn, /*valueInDeviceMemory=*/false, &spirvReason))
      return;

    vx::TransferOp xfer =
        captureTheHostCannotRead(body, captures.getArrayRef());
    if (!xfer)
      return;

    if (!spirvReason.empty())
      spirvReason =
          "\n  A `spirv64` device image cannot hold it: " + spirvReason + ".";
    spawn.emitError()
        << "this region is placed on "
        << topologyInWords(topology,
                           spawn->getAttrOfType<StringAttr>("topology_name"))
        << ", but the compiler cannot emit a device kernel for it and its "
           "operands are in '"
        << spaceOfTransfer(xfer)
        << "', declared `managed: explicit` -- memory the host cannot read.\n"
        << "  Falling back to the host would dereference device memory "
           "there.\n"
        << "  Either the computation must be one the target can run (a "
           "matmul is routed today; general kernel emission is #251), or its "
           "operands must stay in a space the host can read."
        << spirvReason;
    failed = true;
  });
  return success(!failed);
}

// True if a shape or loop-range list has a static extent of zero or less.
static bool hasNonPositiveStaticExtent(ArrayRef<int64_t> extents) {
  return llvm::any_of(extents, [](int64_t size) {
    return !ShapedType::isDynamic(size) && size <= 0;
  });
}

// True if a loop nest with these extents runs no iteration because one
// extent is a constant zero or less.
static bool hasNonPositiveConstantExtent(ArrayRef<OpFoldResult> extents) {
  return llvm::any_of(extents, [](OpFoldResult extent) {
    std::optional<int64_t> c = getConstantIntValue(extent);
    return c && *c <= 0;
  });
}

// A loop nest runs its outer loop to the end even when an inner loop has no
// iteration. For a tensor of shape [2^62, 0], that outer loop does not end in
// practice. This returns the outer extent, or zero when an inner extent is
// zero, as a bound for the outer loop. It returns a null value when no inner
// extent can be zero, or when the loops outside it run at most 64 times. The
// caller already removed a nest with a constant extent of zero or less.
static Value clampOuterExtent(OpBuilder &b, Location loc,
                              ArrayRef<OpFoldResult> extents) {
  auto isPositiveConstant = [](OpFoldResult extent) {
    std::optional<int64_t> c = getConstantIntValue(extent);
    return c && *c > 0;
  };
  // The last extent after the first that can be zero.
  int64_t last = static_cast<int64_t>(extents.size()) - 1;
  while (last > 0 && isPositiveConstant(extents[last]))
    --last;
  if (last <= 0)
    return Value();
  constexpr int64_t kMaxUnguardedOuterTrips = 64;
  int64_t outerTrips = 1;
  bool outerLoopsAreShort =
      llvm::all_of(extents.take_front(last), [&](OpFoldResult extent) {
        std::optional<int64_t> c = getConstantIntValue(extent);
        if (!c || *c > kMaxUnguardedOuterTrips / outerTrips)
          return false;
        assert(*c > 0 && "the caller removed a nest with an empty extent");
        outerTrips *= *c;
        return true;
      });
  if (outerLoopsAreShort)
    return Value();
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value guard;
  for (OpFoldResult extent : extents.slice(1, last)) {
    if (isPositiveConstant(extent))
      continue;
    Value positive = b.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::sgt,
        getValueOrCreateConstantIndexOp(b, loc, extent), zero);
    guard = guard ? b.create<arith::AndIOp>(loc, guard, positive) : positive;
  }
  return b.create<arith::SelectOp>(
      loc, guard, getValueOrCreateConstantIndexOp(b, loc, extents[0]), zero);
}

/// A `linalg.fill` of a buffer, as loops over its dimensions storing the value
/// in each element, in the `scf` and `memref` a device kernel can hold. A fill
/// of a buffer with no dimensions is one store.
///
/// Each thread fills all of a shared-memory buffer. Without a barrier after
/// the fill, a slow thread can write its zeros over a value that a fast thread
/// already wrote. The barrier is safe only where every thread of the block
/// reaches it: in the first block of the kernel. A fill in a branch or a loop
/// gets a warning instead. In a kernel with `across` loops, lane 0 alone runs
/// the fill, and the frontend put a barrier after it.
static void fillToDeviceLoops(linalg::FillOp fill) {
  Value buffer = fill.getOutputs()[0];
  auto type = dyn_cast<MemRefType>(buffer.getType());
  if (!type)
    return;
  auto space = dyn_cast_or_null<IntegerAttr>(type.getMemorySpace());
  bool shared = space && space.getInt() == 3;
  auto kernel = fill->getParentOfType<vx::KernelOp>();
  bool everyThread = kernel && fill->getBlock() == &kernel.getBody().front();
  bool across = kernel && kernel->hasAttr("vx.across");
  if (shared && !everyThread && !across)
    fill->getParentOp()->emitWarning()
        << "a GPU region sets shared memory to zero in a branch or a loop, so "
           "the compiler adds no barrier after it. Another thread "
           "can write the memory before the zero fill ends. Make the shared "
           "tensor at the start of the region.";
  bool sync = shared && everyThread && !across;
  OpBuilder b(fill);
  Location loc = fill.getLoc();
  Value value = fill.getInputs()[0];
  // A register tensor takes only constant indexes, so its fill is one store
  // for each element.
  auto alloca = buffer.getDefiningOp<memref::AllocaOp>();
  if (alloca && alloca->hasAttr("vx.registers") && type.hasStaticShape()) {
    SmallVector<int64_t> strides = computeSuffixProduct(type.getShape());
    for (int64_t flat = 0; flat < type.getNumElements(); ++flat) {
      SmallVector<Value> at;
      for (int64_t d = 0; d < type.getRank(); ++d)
        at.push_back(b.create<arith::ConstantIndexOp>(
            loc, (flat / strides[d]) % type.getDimSize(d)));
      b.create<memref::StoreOp>(loc, value, buffer, at);
    }
    fill.erase();
    return;
  }
  if (hasNonPositiveStaticExtent(type.getShape())) {
    if (sync)
      b.create<vx::BarrierOp>(loc);
    fill.erase();
    return;
  }
  SmallVector<Value> lower, upper, step;
  SmallVector<OpFoldResult> extents;
  for (int64_t d = 0; d < type.getRank(); ++d) {
    lower.push_back(b.create<arith::ConstantIndexOp>(loc, 0));
    upper.push_back(b.createOrFold<memref::DimOp>(loc, buffer, d));
    step.push_back(b.create<arith::ConstantIndexOp>(loc, 1));
    extents.push_back(upper.back());
  }
  if (!hasNonPositiveConstantExtent(extents)) {
    if (Value clamped = clampOuterExtent(b, loc, extents))
      upper[0] = clamped;
    scf::buildLoopNest(b, loc, lower, upper, step,
                       [&](OpBuilder &nested, Location at, ValueRange ivs) {
                         nested.create<memref::StoreOp>(at, value, buffer, ivs);
                       });
  }
  if (sync)
    b.create<vx::BarrierOp>(loc);
  fill.erase();
}

//===----------------------------------------------------------------------===//
// Lane reductions (`vx.lane_reduce`, `vx.lane_argmax`)
//===----------------------------------------------------------------------===//
//
// docs/lane_reductions.md gives the order. A group of 32 combines `a[i]` and
// `a[i + offset]` for each offset in 16, 8, 4, 2, 1, and keeps `a[0]`. A block
// combines its groups of 32, and then a group of the results. An element is
// one value, or a value and its index for the argmax.

namespace {
/// One lane reduction, read off either op.
struct LaneReduction {
  enum Kind { Sum, Max, ArgMax } kind;
  Location loc;
  SmallVector<Value, 2> inputs;
  Value count;
  bool ordered;
  bool subgroup;
  /// On the GPU, this lane's element of each input, when a register holds it.
  /// Empty when the lanes read the inputs.
  SmallVector<Value, 2> registers = {};
};
using LaneElem = SmallVector<Value, 2>;
} // namespace

static LaneReduction laneReduction(vx::LaneReduceOp op) {
  return {op.getKind() == "max" ? LaneReduction::Max : LaneReduction::Sum,
          op.getLoc(),
          {op.getInput()},
          op.getCount(),
          op.getOrdered(),
          op.getSubgroup()};
}

static LaneReduction laneReduction(vx::LaneArgmaxOp op) {
  return {
      LaneReduction::ArgMax, op.getLoc(),     {op.getValues(), op.getIndices()},
      op.getCount(),         op.getOrdered(), op.getSubgroup()};
}

static Value f32Constant(OpBuilder &b, Location loc, float v) {
  return b.create<arith::ConstantOp>(loc, b.getF32FloatAttr(v));
}

/// The sum, the larger value, or the pair that the argmax keeps. The larger
/// value stays `a` when `other` is not larger, so a NaN in `other` is dropped.
/// The argmax takes `other` when it is not empty (an index of 0 or more) and
/// `a` is empty, or `other` has the larger value, or the same value and a lower
/// index. These are the CUDA kernels' rules.
static LaneElem laneCombine(OpBuilder &b, Location loc,
                            LaneReduction::Kind kind, ValueRange a,
                            ValueRange other) {
  if (kind == LaneReduction::Sum)
    return {b.create<arith::AddFOp>(loc, a[0], other[0])};
  Value larger =
      b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OGT, other[0], a[0]);
  if (kind == LaneReduction::Max)
    return {b.create<arith::SelectOp>(loc, larger, other[0], a[0])};
  Value zero = b.create<arith::ConstantIntOp>(loc, b.getI32Type(), 0);
  Value otherFull =
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, other[1], zero);
  Value ownEmpty =
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, a[1], zero);
  Value same =
      b.create<arith::CmpFOp>(loc, arith::CmpFPredicate::OEQ, other[0], a[0]);
  Value lower =
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, other[1], a[1]);
  Value better = b.create<arith::OrIOp>(
      loc, ownEmpty,
      b.create<arith::OrIOp>(loc, larger,
                             b.create<arith::AndIOp>(loc, same, lower)));
  Value take = b.create<arith::AndIOp>(loc, otherFull, better);
  return {b.create<arith::SelectOp>(loc, take, other[0], a[0]),
          b.create<arith::SelectOp>(loc, take, other[1], a[1])};
}

/// The element that combines with any other to give the other: the start of
/// a loop of the unordered reduction.
static LaneElem laneIdentity(OpBuilder &b, Location loc,
                             LaneReduction::Kind kind) {
  switch (kind) {
  case LaneReduction::Sum:
    return {f32Constant(b, loc, 0.0f)};
  case LaneReduction::Max:
    return {f32Constant(b, loc, -std::numeric_limits<float>::infinity())};
  case LaneReduction::ArgMax:
    return {f32Constant(b, loc, 0.0f),
            b.create<arith::ConstantIntOp>(loc, b.getI32Type(), -1)};
  }
  llvm_unreachable("a kind of lane reduction");
}

/// The count, at least 0 and at most the size of the input, as an index.
static Value laneCount(OpBuilder &b, const LaneReduction &r) {
  Value zero = b.create<arith::ConstantIndexOp>(r.loc, 0);
  auto type = cast<MemRefType>(r.inputs[0].getType());
  Value size =
      type.isDynamicDim(0)
          ? b.create<memref::DimOp>(r.loc, r.inputs[0], zero).getResult()
          : b.create<arith::ConstantIndexOp>(r.loc, type.getDimSize(0))
                .getResult();
  Value n = b.create<arith::IndexCastOp>(r.loc, b.getIndexType(), r.count);
  n = b.create<arith::MaxSIOp>(r.loc, n, zero);
  return b.create<arith::MinSIOp>(r.loc, n, size);
}

/// The element past the count: 0 for a sum, and an empty pair for the argmax.
/// For the larger value, the first element, or negative infinity when the
/// count is 0.
static LaneElem lanePad(OpBuilder &b, const LaneReduction &r, Value n) {
  if (r.kind != LaneReduction::Max)
    return laneIdentity(b, r.loc, r.kind);
  Value zero = b.create<arith::ConstantIndexOp>(r.loc, 0);
  Value first = b.create<memref::LoadOp>(r.loc, r.inputs[0], ValueRange{zero});
  Value any =
      b.create<arith::CmpIOp>(r.loc, arith::CmpIPredicate::sgt, n, zero);
  return {b.create<arith::SelectOp>(
      r.loc, any, first,
      f32Constant(b, r.loc, -std::numeric_limits<float>::infinity()))};
}

/// `lanePad` when each lane holds its element in a register. The first element
/// of the larger value is the register of lane 0. In the code of a block, only
/// a count that is a multiple of 32 gets here, so no lane that counts needs the
/// pad.
static LaneElem registerPad(OpBuilder &b, const LaneReduction &r, Value n) {
  if (r.kind != LaneReduction::Max)
    return laneIdentity(b, r.loc, r.kind);
  Value none = f32Constant(b, r.loc, -std::numeric_limits<float>::infinity());
  // With 32 elements, no lane of a subgroup needs the pad.
  auto count = r.count.getDefiningOp<arith::ConstantIntOp>();
  auto size = cast<MemRefType>(r.inputs[0].getType());
  bool full = count && count.value() >= 32 && !size.isDynamicDim(0) &&
              size.getDimSize(0) >= 32;
  if (!r.subgroup || full)
    return {none};
  Value first = b.create<gpu::ShuffleOp>(r.loc, r.registers[0], 0, 32,
                                         gpu::ShuffleMode::IDX)
                    .getShuffleResult();
  Value zero = b.create<arith::ConstantIndexOp>(r.loc, 0);
  Value any =
      b.create<arith::CmpIOp>(r.loc, arith::CmpIPredicate::sgt, n, zero);
  return {b.create<arith::SelectOp>(r.loc, any, first, none)};
}

static LaneElem laneLoad(OpBuilder &b, Location loc, ValueRange from, Value i) {
  LaneElem e;
  for (Value m : from)
    e.push_back(b.create<memref::LoadOp>(loc, m, ValueRange{i}));
  return e;
}

static void laneStore(OpBuilder &b, Location loc, ValueRange e, ValueRange to,
                      Value i) {
  for (auto [v, m] : llvm::zip(e, to))
    b.create<memref::StoreOp>(loc, v, m, ValueRange{i});
}

/// Element `i` of `from` when `i` is below `n`, and `pad` otherwise. The load
/// is in a branch, so that it never reads past the input.
static LaneElem laneElement(OpBuilder &b, Location loc, ValueRange from,
                            Value i, Value n, ValueRange pad) {
  Value inRange = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, i, n);
  auto pick = b.create<scf::IfOp>(loc, TypeRange(pad), inRange,
                                  /*withElseRegion=*/true);
  {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(&pick.getThenRegion().front());
    b.create<scf::YieldOp>(loc, laneLoad(b, loc, from, i));
    b.setInsertionPointToStart(&pick.getElseRegion().front());
    b.create<scf::YieldOp>(loc, pad);
  }
  return LaneElem(pick.getResults());
}

/// Scratch for 32 elements: one memref of 32 for each part of an element.
static SmallVector<Value, 2> laneScratch(OpBuilder &b, Location loc,
                                         ValueRange like, bool shared) {
  SmallVector<Value, 2> scratch;
  for (Value v : like) {
    if (shared) {
      auto t = MemRefType::get({32}, v.getType(), MemRefLayoutAttrInterface{},
                               b.getI64IntegerAttr(3));
      scratch.push_back(
          b.create<memref::AllocaOp>(loc, t, b.getI64IntegerAttr(16)));
    } else {
      scratch.push_back(
          b.create<memref::AllocaOp>(loc, MemRefType::get({32}, v.getType())));
    }
  }
  return scratch;
}

/// On the CPU: the group of 32 in `a`, in place. The result is `a[0]`.
static LaneElem hostTree(OpBuilder &b, Location loc, ValueRange a,
                         LaneReduction::Kind kind) {
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  for (int64_t offset : {16, 8, 4, 2, 1}) {
    Value off = b.create<arith::ConstantIndexOp>(loc, offset);
    b.create<scf::ForOp>(loc, zero, off, one, ValueRange{},
                         [&](OpBuilder &nb, Location l, Value i, ValueRange) {
                           Value j = nb.create<arith::AddIOp>(l, i, off);
                           LaneElem x = laneLoad(nb, l, a, i);
                           LaneElem y = laneLoad(nb, l, a, j);
                           laneStore(nb, l, laneCombine(nb, l, kind, x, y), a,
                                     i);
                           nb.create<scf::YieldOp>(l);
                         });
  }
  return laneLoad(b, loc, a, zero);
}

/// On the CPU: the group of 32 elements from `base`, with `scratch` to work in.
static LaneElem hostGroup(OpBuilder &b, const LaneReduction &r, Value base,
                          Value n, ValueRange pad, ValueRange scratch) {
  Location loc = r.loc;
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  Value c32 = b.create<arith::ConstantIndexOp>(loc, 32);
  b.create<scf::ForOp>(
      loc, zero, c32, one, ValueRange{},
      [&](OpBuilder &nb, Location l, Value i, ValueRange) {
        Value at = nb.create<arith::AddIOp>(l, base, i);
        laneStore(nb, l, laneElement(nb, l, r.inputs, at, n, pad), scratch, i);
        nb.create<scf::YieldOp>(l);
      });
  return hostTree(b, loc, scratch, r.kind);
}

/// The CPU half of a lane reduction: loops that give the same bits as the
/// shuffles of the device half.
static LaneElem expandLaneReductionOnHost(OpBuilder &b,
                                          const LaneReduction &r) {
  Location loc = r.loc;
  Value n = laneCount(b, r);
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  if (!r.ordered) {
    auto loop = b.create<scf::ForOp>(
        loc, zero, n, one, laneIdentity(b, loc, r.kind),
        [&](OpBuilder &nb, Location l, Value i, ValueRange acc) {
          nb.create<scf::YieldOp>(
              l, laneCombine(nb, l, r.kind, acc, laneLoad(nb, l, r.inputs, i)));
        });
    return LaneElem(loop.getResults());
  }
  LaneElem pad = lanePad(b, r, n);
  SmallVector<Value, 2> scratch = laneScratch(b, loc, pad, /*shared=*/false);
  if (r.subgroup)
    return hostGroup(b, r, zero, n, pad, scratch);
  // The result of each group of 32, then the group of those results.
  Value c31 = b.create<arith::ConstantIndexOp>(loc, 31);
  Value c32 = b.create<arith::ConstantIndexOp>(loc, 32);
  Value groups =
      b.create<arith::DivUIOp>(loc, b.create<arith::AddIOp>(loc, n, c31), c32);
  SmallVector<Value, 2> results = laneScratch(b, loc, pad, /*shared=*/false);
  LaneElem first = hostGroup(b, r, zero, n, pad, scratch);
  laneStore(b, loc, first, results, zero);
  LaneElem pad2 =
      r.kind == LaneReduction::Max ? first : laneIdentity(b, loc, r.kind);
  b.create<scf::ForOp>(
      loc, one, c32, one, ValueRange{},
      [&](OpBuilder &nb, Location l, Value g, ValueRange) {
        Value has =
            nb.create<arith::CmpIOp>(l, arith::CmpIPredicate::ult, g, groups);
        auto pick = nb.create<scf::IfOp>(l, TypeRange(ValueRange(pad2)), has,
                                         /*withElseRegion=*/true);
        {
          OpBuilder::InsertionGuard guard(nb);
          nb.setInsertionPointToStart(&pick.getThenRegion().front());
          Value base = nb.create<arith::MulIOp>(l, g, c32);
          nb.create<scf::YieldOp>(l, hostGroup(nb, r, base, n, pad, scratch));
          nb.setInsertionPointToStart(&pick.getElseRegion().front());
          nb.create<scf::YieldOp>(l, pad2);
        }
        laneStore(nb, l, pick.getResults(), results, g);
        nb.create<scf::YieldOp>(l);
      });
  return hostTree(b, loc, results, r.kind);
}

/// On the GPU: the group of 32 lanes of a warp. Lane 0 of the warp has the
/// result. With `broadcast`, every lane gets it.
///
/// On the Apple GPU, an unordered sum or max uses `gpu.subgroup_reduce`, which
/// Metal prints as `simd_sum` or `simd_max` and broadcasts to every lane.
/// Otherwise a sum uses `shfl.sync.bfly`: lane `i` adds the value of lane
/// `i ^ offset`. Each lane then adds the same two values as lane 0 at each
/// step, only maybe in the other order. On NVIDIA, `a + b` has the bits of
/// `b + a`, also for a NaN, which is always the canonical NaN. So every lane
/// gets the bits of lane 0, with no broadcast. The larger value and the argmax
/// keep the order of their operands, so they use `shfl.sync.down` and a
/// broadcast from lane 0.
static LaneElem deviceTree(OpBuilder &b, Location loc, LaneElem v,
                           LaneReduction::Kind kind, bool broadcast,
                           bool ordered, bool metal) {
  if (metal && !ordered &&
      (kind == LaneReduction::Sum || kind == LaneReduction::Max)) {
    gpu::AllReduceOperation op = kind == LaneReduction::Sum
                                     ? gpu::AllReduceOperation::ADD
                                     : gpu::AllReduceOperation::MAXNUMF;
    Value res =
        b.create<gpu::SubgroupReduceOp>(loc, v[0], op, /*uniform=*/false)
            .getResult();
    return {res};
  }
  bool butterfly = kind == LaneReduction::Sum;
  for (int32_t offset : {16, 8, 4, 2, 1}) {
    LaneElem other;
    for (Value part : v)
      other.push_back(b.create<gpu::ShuffleOp>(loc, part, offset, 32,
                                               butterfly
                                                   ? gpu::ShuffleMode::XOR
                                                   : gpu::ShuffleMode::DOWN)
                          .getShuffleResult());
    v = laneCombine(b, loc, kind, v, other);
  }
  if (!broadcast || butterfly)
    return v;
  LaneElem all;
  for (Value part : v)
    all.push_back(
        b.create<gpu::ShuffleOp>(loc, part, 0, 32, gpu::ShuffleMode::IDX)
            .getShuffleResult());
  return all;
}

/// The GPU half of a lane reduction. The checker made sure that every lane of
/// the block or the subgroup gets here, and that the lanes of a block are a
/// multiple of 32 and at least the elements of the input.
static LaneElem expandLaneReductionOnDevice(OpBuilder &b,
                                            const LaneReduction &r,
                                            bool metal = false) {
  Location loc = r.loc;
  Value n = laneCount(b, r);
  LaneElem pad = r.registers.empty() ? lanePad(b, r, n) : registerPad(b, r, n);
  Value tid =
      b.create<gpu::ThreadIdOp>(loc, b.getIndexType(), gpu::Dimension::x);
  Value c32 = b.create<arith::ConstantIndexOp>(loc, 32);
  Value inWarp = b.create<arith::RemUIOp>(loc, tid, c32);
  Value lane = r.subgroup ? inWarp : tid;
  LaneElem v;
  if (r.registers.empty()) {
    v = laneElement(b, loc, r.inputs, lane, n, pad);
  } else {
    Value inRange =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, lane, n);
    for (auto [reg, p] : llvm::zip(r.registers, pad))
      v.push_back(b.create<arith::SelectOp>(loc, inRange, reg, p));
  }
  v = deviceTree(b, loc, v, r.kind, /*broadcast=*/r.subgroup, r.ordered, metal);
  if (r.subgroup)
    return v;
  // The result of each warp goes to shared memory. Then each warp combines
  // the results, so that every lane has the total.
  SmallVector<Value, 2> shared = laneScratch(b, loc, v, /*shared=*/true);
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value warp = b.create<arith::DivUIOp>(loc, tid, c32);
  Value leader =
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, inWarp, zero);
  auto store = b.create<scf::IfOp>(loc, leader, /*withElseRegion=*/false);
  {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(&store.getThenRegion().front());
    laneStore(b, loc, v, shared, warp);
  }
  b.create<gpu::BarrierOp>(loc);
  Value c31 = b.create<arith::ConstantIndexOp>(loc, 31);
  Value groups =
      b.create<arith::DivUIOp>(loc, b.create<arith::AddIOp>(loc, n, c31), c32);
  LaneElem pad2 = r.kind == LaneReduction::Max ? laneLoad(b, loc, shared, zero)
                                               : laneIdentity(b, loc, r.kind);
  LaneElem q = laneElement(b, loc, shared, inWarp, groups, pad2);
  LaneElem total =
      deviceTree(b, loc, q, r.kind, /*broadcast=*/true, r.ordered, metal);
  // A later reduction in a loop writes the shared memory again.
  b.create<gpu::BarrierOp>(loc);
  return total;
}

/// The value of the op: the value, or the index for the argmax.
static Value laneResult(const LaneReduction &r, const LaneElem &e) {
  return r.kind == LaneReduction::ArgMax ? e[1] : e[0];
}

/// Replaces a lane reduction with its expansion: the host's loops with
/// `serial`, and otherwise the expansion that `device` picks.
template <typename OpTy>
static void expandLaneReduction(OpBuilder &b, OpTy op, bool device,
                                ValueRange registers = {}, bool metal = false) {
  LaneReduction r = laneReduction(op);
  // A subgroup reduction has no barrier, so an unused one does nothing. DCE
  // would keep its `gpu.subgroup_reduce`, which MLIR does not mark as pure. An
  // unused block reduction stays, because its barriers order other accesses.
  if (r.subgroup && op->use_empty()) {
    op.erase();
    return;
  }
  r.registers.assign(registers.begin(), registers.end());
  LaneElem e = device && !op.getSerial()
                   ? expandLaneReductionOnDevice(b, r, metal)
                   : expandLaneReductionOnHost(b, r);
  op.getResult().replaceAllUsesWith(laneResult(r, e));
  op.erase();
}

//===----------------------------------------------------------------------===//
// Lane sorts (`vx.lane_sort`)
//===----------------------------------------------------------------------===//
//
// A bitonic sorting network over `V`, a power of two at least the size of the
// tensor. A position past the count holds the sentinel, the largest `i64` for
// an ascending sort and the smallest for a descending one. So the sentinels go
// to the end, and the first `count` elements are the sorted ones. A sort of
// integers has one result, so the CPU loops and the GPU network agree.

/// The size of the tensor of a lane sort on the GPU. The checker made sure that
/// it is a number and a power of two, and the flat code generator keeps it in
/// the type.
static int64_t laneSortSize(vx::LaneSortOp op) {
  auto type = cast<MemRefType>(op.getInput().getType());
  int64_t size = type.getDimSize(0);
  assert(!type.isDynamicDim(0) && llvm::isPowerOf2_64(size) &&
         "a lane sort of a tensor whose size is a power of two");
  return size;
}

/// The size of the tensor of a lane sort, as an index. The AST code generator
/// can give a type whose size is not a number.
static Value laneSortSizeValue(OpBuilder &b, vx::LaneSortOp op) {
  Location loc = op.getLoc();
  auto type = cast<MemRefType>(op.getInput().getType());
  if (!type.isDynamicDim(0))
    return b.create<arith::ConstantIndexOp>(loc, type.getDimSize(0));
  return b.create<memref::DimOp>(loc, op.getInput(),
                                 b.create<arith::ConstantIndexOp>(loc, 0));
}

static Value laneSortSentinel(OpBuilder &b, vx::LaneSortOp op) {
  int64_t v = op.getDescending() ? std::numeric_limits<int64_t>::min()
                                 : std::numeric_limits<int64_t>::max();
  return b.create<arith::ConstantIntOp>(op.getLoc(), b.getI64Type(), v);
}

/// The value that position `p` keeps of the pair `mine` and `theirs`, at the
/// step of distance `d` in the merge of runs of `size`. The lower position of
/// a pair keeps the smaller value in a run that goes up.
static Value laneSortKeep(OpBuilder &b, Location loc, vx::LaneSortOp op,
                          Value p, Value size, Value d, Value mine,
                          Value theirs) {
  auto bit = [&](Value c) {
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                   b.create<arith::AndIOp>(loc, p, c), zero);
  };
  Value lower = bit(d);
  Value up = bit(size);
  if (op.getDescending())
    up = b.create<arith::XOrIOp>(
        loc, up, b.create<arith::ConstantIntOp>(loc, b.getI1Type(), 1));
  Value keepMin =
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, lower, up);
  return b.create<arith::SelectOp>(loc, keepMin,
                                   b.create<arith::MinSIOp>(loc, mine, theirs),
                                   b.create<arith::MaxSIOp>(loc, mine, theirs));
}

/// The count, at least 0 and at most `size`, as an index.
static Value laneSortCount(OpBuilder &b, vx::LaneSortOp op, Value size) {
  Location loc = op.getLoc();
  Value n = b.create<arith::IndexCastOp>(loc, b.getIndexType(), op.getCount());
  n = b.create<arith::MaxSIOp>(loc, n,
                               b.create<arith::ConstantIndexOp>(loc, 0));
  return b.create<arith::MinSIOp>(loc, n, size);
}

/// Element `p` of `from` when `p` is below `n`, and the sentinel otherwise.
static Value laneSortLoad(OpBuilder &b, vx::LaneSortOp op, Value from, Value p,
                          Value n) {
  Location loc = op.getLoc();
  Value inRange = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, p, n);
  auto pick = b.create<scf::IfOp>(loc, TypeRange{b.getI64Type()}, inRange,
                                  /*withElseRegion=*/true);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(&pick.getThenRegion().front());
  b.create<scf::YieldOp>(
      loc, ValueRange{b.create<memref::LoadOp>(loc, from, ValueRange{p})});
  b.setInsertionPointToStart(&pick.getElseRegion().front());
  b.create<scf::YieldOp>(loc, ValueRange{laneSortSentinel(b, op)});
  return pick.getResult(0);
}

/// `to[p] = v` when `p` is below `n`.
static void laneSortStore(OpBuilder &b, Location loc, Value v, Value to,
                          Value p, Value n) {
  Value inRange = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, p, n);
  auto store = b.create<scf::IfOp>(loc, inRange, /*withElseRegion=*/false);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPointToStart(&store.getThenRegion().front());
  b.create<memref::StoreOp>(loc, v, to, ValueRange{p});
}

/// On the CPU: the network in loops, over a copy of the tensor. A run of the
/// merges is `2^e` long, for each `e` with `2^e` at most the size.
static void expandLaneSortOnHost(OpBuilder &b, vx::LaneSortOp op) {
  Location loc = op.getLoc();
  Value all = laneSortSizeValue(b, op);
  Value n = laneSortCount(b, op, all);
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  Value work = b.create<memref::AllocaOp>(
      loc, MemRefType::get({ShapedType::kDynamic}, b.getI64Type()),
      ValueRange{all});
  b.create<scf::ForOp>(loc, zero, all, one, ValueRange{},
                       [&](OpBuilder &nb, Location l, Value i, ValueRange) {
                         nb.create<memref::StoreOp>(
                             l, laneSortLoad(nb, op, op.getInput(), i, n), work,
                             ValueRange{i});
                         nb.create<scf::YieldOp>(l);
                       });
  // One step: each pair `i` and `i ^ d`, with `i` the lower, in place.
  auto step = [&](OpBuilder &b, Location loc, Value run, Value d) {
    b.create<scf::ForOp>(
        loc, zero, all, one, ValueRange{},
        [&](OpBuilder &nb, Location l, Value i, ValueRange) {
          Value j = nb.create<arith::XOrIOp>(l, i, d);
          Value lower =
              nb.create<arith::CmpIOp>(l, arith::CmpIPredicate::ult, i, j);
          auto pair = nb.create<scf::IfOp>(l, lower, /*withElseRegion=*/false);
          {
            OpBuilder::InsertionGuard guard(nb);
            nb.setInsertionPointToStart(&pair.getThenRegion().front());
            Value mine = nb.create<memref::LoadOp>(l, work, ValueRange{i});
            Value theirs = nb.create<memref::LoadOp>(l, work, ValueRange{j});
            Value keep = laneSortKeep(nb, l, op, i, run, d, mine, theirs);
            Value other = laneSortKeep(nb, l, op, j, run, d, theirs, mine);
            nb.create<memref::StoreOp>(l, keep, work, ValueRange{i});
            nb.create<memref::StoreOp>(l, other, work, ValueRange{j});
          }
          nb.create<scf::YieldOp>(l);
        });
  };
  Value most = b.create<arith::ConstantIndexOp>(loc, 63);
  b.create<scf::ForOp>(
      loc, one, most, one, ValueRange{},
      [&](OpBuilder &nb, Location l, Value e, ValueRange) {
        Value run = nb.create<arith::ShLIOp>(l, one, e);
        Value fits =
            nb.create<arith::CmpIOp>(l, arith::CmpIPredicate::ule, run, all);
        auto merge = nb.create<scf::IfOp>(l, fits, /*withElseRegion=*/false);
        {
          OpBuilder::InsertionGuard guard(nb);
          nb.setInsertionPointToStart(&merge.getThenRegion().front());
          // The distances `run / 2` down to 1.
          nb.create<scf::ForOp>(
              l, zero, e, one, ValueRange{},
              [&](OpBuilder &mb, Location ml, Value f, ValueRange) {
                Value shift = mb.create<arith::AddIOp>(ml, f, one);
                step(mb, ml, run, mb.create<arith::ShRUIOp>(ml, run, shift));
                mb.create<scf::YieldOp>(ml);
              });
        }
        nb.create<scf::YieldOp>(l);
      });
  b.create<scf::ForOp>(loc, zero, n, one, ValueRange{},
                       [&](OpBuilder &nb, Location l, Value i, ValueRange) {
                         nb.create<memref::StoreOp>(
                             l,
                             nb.create<memref::LoadOp>(l, work, ValueRange{i}),
                             op.getInput(), ValueRange{i});
                         nb.create<scf::YieldOp>(l);
                       });
}

/// The `i64` of lane `lane ^ d` of the warp, as two 32-bit shuffles.
static Value laneSortShuffle(OpBuilder &b, Location loc, Value v, int32_t d) {
  Type i32 = b.getI32Type();
  Type i64 = b.getI64Type();
  Value c32 = b.create<arith::ConstantIntOp>(loc, i64, 32);
  Value lo = b.create<arith::TruncIOp>(loc, i32, v);
  Value hi = b.create<arith::TruncIOp>(loc, i32,
                                       b.create<arith::ShRUIOp>(loc, v, c32));
  auto xorShuffle = [&](Value x) {
    return b.create<gpu::ShuffleOp>(loc, x, d, 32, gpu::ShuffleMode::XOR)
        .getShuffleResult();
  };
  Value newLo = b.create<arith::ExtUIOp>(loc, i64, xorShuffle(lo));
  Value newHi = b.create<arith::ExtUIOp>(loc, i64, xorShuffle(hi));
  return b.create<arith::OrIOp>(loc, b.create<arith::ShLIOp>(loc, newHi, c32),
                                newLo);
}

/// On the GPU: lane `x` of the block, or of the subgroup, holds positions
/// `x + k * lanes` of the network in registers. A step of distance below 32
/// takes the other value from a lane of the warp with a shuffle. A step of a
/// distance of at least `lanes` takes it from another register of the lane.
/// Only the steps between them go through shared memory, with barriers.
static void expandLaneSortOnDevice(OpBuilder &b, vx::LaneSortOp op) {
  Location loc = op.getLoc();
  int64_t size = laneSortSize(op);
  int64_t lanes = op.getLanes();
  assert(lanes >= 32 && llvm::isPowerOf2_64(lanes) &&
         "the checker gives a lane sort lanes that are a power of two");
  int64_t span = std::max<int64_t>(size, 32);
  int64_t regs = std::max<int64_t>(1, span / lanes);
  Value n = laneSortCount(b, op, b.create<arith::ConstantIndexOp>(loc, size));
  Value tid =
      b.create<gpu::ThreadIdOp>(loc, b.getIndexType(), gpu::Dimension::x);
  Value x = op.getSubgroup()
                ? b.create<arith::RemUIOp>(
                      loc, tid, b.create<arith::ConstantIndexOp>(loc, 32))
                : tid;
  Value inTensor = b.create<arith::ConstantIndexOp>(loc, size);
  SmallVector<Value> pos, r, kept;
  for (int64_t k = 0; k < regs; ++k) {
    pos.push_back(b.create<arith::AddIOp>(
        loc, x, b.create<arith::ConstantIndexOp>(loc, k * lanes)));
    r.push_back(laneSortLoad(b, op, op.getInput(), pos[k], n));
    // The steps below can exchange keys through the tensor itself, and they
    // write each position of it. So each lane keeps its keys past the count.
    kept.push_back(laneSortLoad(b, op, op.getInput(), pos[k], inTensor));
  }
  // The memory of the steps between: the tensor itself when every lane of the
  // block sees it, and otherwise a tile of shared memory.
  Value shared;
  auto memory = [&]() {
    if (shared)
      return shared;
    auto type = cast<MemRefType>(op.getInput().getType());
    auto space = dyn_cast_or_null<IntegerAttr>(type.getMemorySpace());
    bool own = op.getInput().getDefiningOp<memref::AllocaOp>() &&
               !(space && space.getInt() == 3);
    if (own) {
      OpBuilder::InsertionGuard guard(b);
      auto t =
          MemRefType::get({size}, b.getI64Type(), MemRefLayoutAttrInterface{},
                          b.getI64IntegerAttr(3));
      shared = b.create<memref::AllocaOp>(loc, t, b.getI64IntegerAttr(16));
    } else {
      shared = op.getInput();
    }
    return shared;
  };
  for (int64_t run = 2; run <= span; run *= 2)
    for (int64_t d = run / 2; d >= 1; d /= 2) {
      SmallVector<Value> theirs(regs);
      if (d < 32) {
        for (int64_t k = 0; k < regs; ++k)
          theirs[k] = laneSortShuffle(b, loc, r[k], static_cast<int32_t>(d));
      } else if (d >= lanes) {
        for (int64_t k = 0; k < regs; ++k)
          theirs[k] = r[k ^ (d / lanes)];
      } else {
        Value m = memory();
        for (int64_t k = 0; k < regs; ++k)
          laneSortStore(b, loc, r[k], m, pos[k], inTensor);
        b.create<gpu::BarrierOp>(loc);
        Value dist = b.create<arith::ConstantIndexOp>(loc, d);
        for (int64_t k = 0; k < regs; ++k) {
          Value other = b.create<arith::XOrIOp>(loc, pos[k], dist);
          Value inRange = b.create<arith::CmpIOp>(
              loc, arith::CmpIPredicate::slt, other, inTensor);
          auto pick = b.create<scf::IfOp>(loc, TypeRange{b.getI64Type()},
                                          inRange, /*withElseRegion=*/true);
          OpBuilder::InsertionGuard guard(b);
          b.setInsertionPointToStart(&pick.getThenRegion().front());
          b.create<scf::YieldOp>(loc, ValueRange{b.create<memref::LoadOp>(
                                          loc, m, ValueRange{other})});
          b.setInsertionPointToStart(&pick.getElseRegion().front());
          b.create<scf::YieldOp>(loc, ValueRange{laneSortSentinel(b, op)});
          b.setInsertionPointAfter(pick);
          theirs[k] = pick.getResult(0);
        }
        // The next step writes the memory again.
        b.create<gpu::BarrierOp>(loc);
      }
      Value runValue = b.create<arith::ConstantIndexOp>(loc, run);
      Value dValue = b.create<arith::ConstantIndexOp>(loc, d);
      for (int64_t k = 0; k < regs; ++k)
        r[k] =
            laneSortKeep(b, loc, op, pos[k], runValue, dValue, r[k], theirs[k]);
    }
  for (int64_t k = 0; k < regs; ++k)
    laneSortStore(b, loc, r[k], op.getInput(), pos[k], n);
  // The keys past the count go back where they were. The lane that wrote a
  // position in the steps writes it again, so no other lane races with it.
  if (shared == op.getInput()) {
    for (int64_t k = 0; k < regs; ++k) {
      Value past =
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, pos[k], n);
      auto restore = b.create<scf::IfOp>(loc, past, /*withElseRegion=*/false);
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(&restore.getThenRegion().front());
      laneSortStore(b, loc, kept[k], op.getInput(), pos[k], inTensor);
    }
  }
  // Later code reads what the other lanes wrote.
  if (op.getSubgroup()) {
    auto bar = b.create<vx::BarrierOp>(loc);
    bar->setAttr("subgroup", b.getUnitAttr());
  } else {
    b.create<gpu::BarrierOp>(loc);
  }
}

/// The operands of a lane copy, with a tensor map or without one.
struct LaneCopy {
  Operation *op;
  Value tile, source, map;
  OperandRange place;
  int64_t lanes;
  bool subgroup;
  Value token;
  /// With `ids`, row `r` of the tile is row `ids[place[0] + r]` of the source.
  Value ids = Value();
};

static LaneCopy laneCopyOf(Operation *op) {
  if (auto c = dyn_cast<vx::LaneCopyAsyncMapOp>(op))
    return {op,
            c.getTile(),
            c.getSource(),
            c.getMap(),
            c.getPlace(),
            static_cast<int64_t>(c.getLanes()),
            c.getSubgroup(),
            c.getToken()};
  if (auto c = dyn_cast<vx::LaneCopyRowsAsyncOp>(op))
    return {op,
            c.getTile(),
            c.getSource(),
            Value(),
            c.getPlace(),
            static_cast<int64_t>(c.getLanes()),
            c.getSubgroup(),
            c.getToken(),
            c.getIds()};
  auto c = cast<vx::LaneCopyAsyncOp>(op);
  return {op,
          c.getTile(),
          c.getSource(),
          Value(),
          c.getPlace(),
          static_cast<int64_t>(c.getLanes()),
          c.getSubgroup(),
          c.getToken()};
}

/// The index of the element of the source for dimension `d` of the tile, and
/// whether it is in the source.
static std::pair<Value, Value> laneCopySourceIndex(OpBuilder &b, Location loc,
                                                   const LaneCopy &op,
                                                   unsigned d, Value i) {
  Value at = b.create<arith::IndexCastOp>(loc, b.getIndexType(), op.place[d]);
  Value index = b.create<arith::AddIOp>(loc, at, i);
  Value dim = b.create<memref::DimOp>(loc, op.source, d);
  if (op.ids && d == 0) {
    // The row is the id at `index`, and a row past the end of `ids` is
    // outside the source too. The load reads id 0 for it, which is in `ids`.
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value inIds =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, index,
                                b.create<memref::DimOp>(loc, op.ids, 0));
    Value id = b.create<memref::LoadOp>(
        loc, op.ids,
        ValueRange{b.create<arith::SelectOp>(loc, inIds, index, zero)});
    Value row = b.create<arith::IndexCastOp>(loc, b.getIndexType(), id);
    Value in = b.create<arith::AndIOp>(
        loc, inIds,
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, row, dim));
    return {row, in};
  }
  // A place below zero is a large unsigned number, past the end too.
  Value in =
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, index, dim);
  return {index, in};
}

/// A lane copy on the CPU: a loop over the elements of the tile. The copy ends
/// here, so the token is 0 and the wait does nothing.
static void expandLaneCopyOnHost(OpBuilder &b, const LaneCopy &op) {
  Location loc = op.op->getLoc();
  auto tile = cast<MemRefType>(op.tile.getType());
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  SmallVector<Value> lower(tile.getRank(), zero), upper,
      steps(tile.getRank(), one);
  for (int64_t d = 0; d < tile.getRank(); ++d)
    upper.push_back(b.create<memref::DimOp>(loc, op.tile, d));
  scf::buildLoopNest(
      b, loc, lower, upper, steps,
      [&](OpBuilder &nb, Location l, ValueRange ivs) {
        Value in;
        SmallVector<Value> from;
        for (unsigned d = 0; d < ivs.size(); ++d) {
          auto [index, inside] = laneCopySourceIndex(nb, l, op, d, ivs[d]);
          from.push_back(nb.create<arith::SelectOp>(l, inside, index, zero));
          in = in ? nb.create<arith::AndIOp>(l, in, inside) : inside;
        }
        Type elem = tile.getElementType();
        auto pick = nb.create<scf::IfOp>(l, TypeRange{elem}, in,
                                         /*withElseRegion=*/true);
        {
          OpBuilder::InsertionGuard guard(nb);
          nb.setInsertionPointToStart(&pick.getThenRegion().front());
          nb.create<scf::YieldOp>(
              l, ValueRange{nb.create<memref::LoadOp>(l, op.source, from)});
          nb.setInsertionPointToStart(&pick.getElseRegion().front());
          nb.create<scf::YieldOp>(l, ValueRange{nb.create<arith::ConstantOp>(
                                         l, nb.getZeroAttr(elem))});
        }
        nb.create<memref::StoreOp>(l, pick.getResult(0), op.tile, ivs);
      });
  Value(op.token).replaceAllUsesWith(
      b.create<arith::ConstantIntOp>(loc, b.getI32Type(), 0));
}

/// The number of mbarriers in the ring of a kernel whose copies use TMA. Copy
/// `c` of a lane uses mbarrier `c % 8`, in its phase `c / 8`.
constexpr int64_t laneCopyRing = 8;
/// The bit of a token that says the copy went with TMA.
constexpr int64_t laneCopyTmaBit = int64_t(1) << 30;

/// The state of the lane copies of one kernel: the number of copies that this
/// lane started, in a slot at the start of the kernel. With TMA, also a ring of
/// mbarriers, and the number of copies whose phase thread 0 saw end.
struct LaneCopyState {
  gpu::GPUFuncOp func;
  bool ring = false;
  Value count, done, barriers;
};

/// One PTX instruction, with no result.
static void lanePtx(OpBuilder &b, Location loc, StringRef text,
                    StringRef constraints, ValueRange operands) {
  b.create<LLVM::InlineAsmOp>(loc, Type(), operands, text, constraints,
                              /*has_side_effects=*/true,
                              /*is_align_stack=*/false,
                              LLVM::tailcallkind::TailCallKind::None,
                              LLVM::AsmDialectAttr(), ArrayAttr());
}

/// The address of the first element of `buffer`, as an i64.
static Value laneAddress(OpBuilder &b, Location loc, Value buffer) {
  auto type = cast<MemRefType>(buffer.getType());
  auto meta = b.create<memref::ExtractStridedMetadataOp>(loc, buffer);
  Value base = b.create<memref::ExtractAlignedPointerAsIndexOp>(loc, buffer);
  Value at = b.create<arith::AddIOp>(
      loc, base,
      b.create<arith::MulIOp>(loc, meta.getOffset(),
                              b.create<arith::ConstantIndexOp>(
                                  loc, type.getElementTypeBitWidth() / 8)));
  return b.create<arith::IndexCastOp>(loc, b.getI64Type(), at);
}

/// Code that only thread 0 of the block runs.
static void onThreadZero(OpBuilder &b, Location loc,
                         function_ref<void(OpBuilder &)> body) {
  Value tid =
      b.create<gpu::ThreadIdOp>(loc, b.getIndexType(), gpu::Dimension::x);
  auto first = b.create<scf::IfOp>(
      loc,
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, tid,
                              b.create<arith::ConstantIndexOp>(loc, 0)),
      /*withElseRegion=*/false);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPoint(first.getThenRegion().front().getTerminator());
  body(b);
}

/// The slots of the copies of the kernel, made at its start on the first call.
/// With a ring, thread 0 also makes the mbarriers, and every lane waits for it.
static Value laneCopyCount(LaneCopyState &s) {
  if (s.count)
    return s.count;
  Block &entry = s.func.getBody().front();
  OpBuilder b(&entry, entry.begin());
  Location loc = s.func.getLoc();
  Type i32 = b.getI32Type();
  Value zero = b.create<arith::ConstantIntOp>(loc, i32, 0);
  s.count = b.create<memref::AllocaOp>(loc, MemRefType::get({}, i32));
  b.create<memref::StoreOp>(loc, zero, s.count);
  if (!s.ring)
    return s.count;
  s.done = b.create<memref::AllocaOp>(loc, MemRefType::get({}, i32));
  b.create<memref::StoreOp>(loc, zero, s.done);
  auto ringType =
      MemRefType::get({laneCopyRing}, b.getI64Type(),
                      MemRefLayoutAttrInterface{}, b.getI64IntegerAttr(3));
  s.barriers =
      b.create<memref::AllocaOp>(loc, ringType, b.getI64IntegerAttr(8));
  Value ring = s.barriers;
  onThreadZero(b, loc, [&](OpBuilder &t) {
    Value at = laneAddress(t, loc, ring);
    Value one = t.create<arith::ConstantIntOp>(loc, i32, 1);
    for (int64_t i = 0; i < laneCopyRing; ++i)
      lanePtx(t, loc, "mbarrier.init.shared::cta.b64 [$0], $1;", "l,r",
              {t.create<arith::AddIOp>(
                   loc, at,
                   t.create<arith::ConstantIntOp>(loc, t.getI64Type(), i * 8)),
               one});
    lanePtx(t, loc, "fence.mbarrier_init.release.cluster;", "", {});
  });
  b.create<gpu::BarrierOp>(loc);
  return s.count;
}

/// The address of the mbarrier of copy `c` (an i32).
static Value laneCopyBarrier(OpBuilder &b, Location loc, LaneCopyState &s,
                             Value c) {
  Type i64 = b.getI64Type();
  Value slot = b.create<arith::RemUIOp>(
      loc, b.create<arith::ExtUIOp>(loc, i64, c),
      b.create<arith::ConstantIntOp>(loc, i64, laneCopyRing));
  return b.create<arith::AddIOp>(
      loc, laneAddress(b, loc, s.barriers),
      b.create<arith::MulIOp>(loc, slot,
                              b.create<arith::ConstantIntOp>(loc, i64, 8)));
}

/// On thread 0: waits until the mbarrier phase of each copy up to `last` (an
/// i32) ended, in order. Thread 0 starts copy `c + 8` only after the phase of
/// copy `c` ended, so the mbarrier that it waits on is never a whole phase
/// ahead.
static void laneCopyWaitThrough(OpBuilder &b, Location loc, LaneCopyState &s,
                                Value last) {
  Type i32 = b.getI32Type();
  Value done = b.create<memref::LoadOp>(loc, s.done);
  auto loop = b.create<scf::WhileOp>(
      loc, TypeRange{i32}, ValueRange{done},
      [&](OpBuilder &nb, Location l, ValueRange args) {
        Value more = nb.create<arith::CmpIOp>(l, arith::CmpIPredicate::sle,
                                              args[0], last);
        nb.create<scf::ConditionOp>(l, more, args);
      },
      [&](OpBuilder &nb, Location l, ValueRange args) {
        Value c = args[0];
        Value bar = laneCopyBarrier(nb, l, s, c);
        Value parity = nb.create<arith::AndIOp>(
            l,
            nb.create<arith::DivUIOp>(
                l, c, nb.create<arith::ConstantIntOp>(l, i32, laneCopyRing)),
            nb.create<arith::ConstantIntOp>(l, i32, 1));
        nb.create<scf::WhileOp>(
            l, TypeRange{}, ValueRange{},
            [&](OpBuilder &wb, Location wl, ValueRange) {
              Value ended =
                  wb.create<LLVM::InlineAsmOp>(
                        wl, i32, ValueRange{bar, parity},
                        "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta."
                        "b64 p, [$1], $2; selp.u32 $0, 1, 0, p; }",
                        "=r,l,r", /*has_side_effects=*/true,
                        /*is_align_stack=*/false,
                        LLVM::tailcallkind::TailCallKind::None,
                        LLVM::AsmDialectAttr(), ArrayAttr())
                      .getResult(0);
              Value waiting = wb.create<arith::CmpIOp>(
                  wl, arith::CmpIPredicate::eq, ended,
                  wb.create<arith::ConstantIntOp>(wl, i32, 0));
              wb.create<scf::ConditionOp>(wl, waiting, ValueRange{});
            },
            [&](OpBuilder &wb, Location wl, ValueRange) {
              wb.create<scf::YieldOp>(wl);
            });
        nb.create<scf::YieldOp>(
            l, ValueRange{nb.create<arith::AddIOp>(
                   l, c, nb.create<arith::ConstantIntOp>(l, i32, 1))});
      });
  b.create<memref::StoreOp>(loc, loop.getResult(0), s.done);
}

/// Whether a lane copy can go 16 bytes at a time, `v` elements: the last
/// dimension of the tile and of the source has a stride of 1, every other
/// stride is a multiple of `v`, both start at a multiple of 16 bytes, and so
/// does the place of the tile in its last dimension.
static Value laneCopyGoesWide(OpBuilder &b, Location loc, const LaneCopy &op,
                              int64_t v, int64_t bytes) {
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  Value vValue = b.create<arith::ConstantIndexOp>(loc, v);
  Value sixteen = b.create<arith::ConstantIndexOp>(loc, 16);
  auto isZero = [&](Value x, Value m) {
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                   b.create<arith::RemUIOp>(loc, x, m), zero);
  };
  Value ok;
  auto add = [&](Value c) {
    ok = ok ? b.create<arith::AndIOp>(loc, ok, c) : c;
  };
  for (Value buffer : {op.tile, op.source}) {
    auto meta = b.create<memref::ExtractStridedMetadataOp>(loc, buffer);
    Value base = b.create<memref::ExtractAlignedPointerAsIndexOp>(loc, buffer);
    Value at = b.create<arith::AddIOp>(
        loc, base,
        b.create<arith::MulIOp>(loc, meta.getOffset(),
                                b.create<arith::ConstantIndexOp>(loc, bytes)));
    add(isZero(at, sixteen));
    auto strides = meta.getStrides();
    add(b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, strides.back(),
                                one));
    for (Value stride : strides.drop_back())
      add(isZero(stride, vValue));
  }
  Value last =
      b.create<arith::IndexCastOp>(loc, b.getIndexType(), op.place.back());
  add(isZero(last, vValue));
  return ok;
}

/// The `cp.async`s of a lane copy, `v` elements of the last dimension at a
/// time: each lane starts the copies of slots `lane`, `lane + lanes`, and so
/// on. The source size is the number of the `v` elements in the source, 0 past
/// its end, which fills the rest with zeros.
static void laneCopyLoop(OpBuilder &b, Location loc, const LaneCopy &op,
                         Value lane, int64_t v) {
  auto tile = cast<MemRefType>(op.tile.getType());
  int64_t last = tile.getRank() - 1;
  int64_t slots = tile.getNumElements() / v;
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  b.create<scf::ForOp>(
      loc, lane, b.create<arith::ConstantIndexOp>(loc, slots),
      b.create<arith::ConstantIndexOp>(loc, op.lanes), ValueRange{},
      [&](OpBuilder &nb, Location l, Value e, ValueRange) {
        SmallVector<Value> to(tile.getRank()), from(tile.getRank());
        Value in;
        Value count = nb.create<arith::ConstantIndexOp>(l, 1);
        Value rest = e;
        for (int64_t d = last; d >= 0; --d) {
          int64_t size = tile.getDimSize(d) / (d == last ? v : 1);
          Value sizeValue = nb.create<arith::ConstantIndexOp>(l, size);
          to[d] = nb.create<arith::RemUIOp>(l, rest, sizeValue);
          rest = nb.create<arith::DivUIOp>(l, rest, sizeValue);
          if (d == last && v > 1)
            to[d] = nb.create<arith::MulIOp>(
                l, to[d], nb.create<arith::ConstantIndexOp>(l, v));
          auto [index, inside] = laneCopySourceIndex(nb, l, op, d, to[d]);
          from[d] = nb.create<arith::SelectOp>(l, inside, index, zero);
          in = in ? nb.create<arith::AndIOp>(l, in, inside) : inside;
          if (d == last && v > 1)
            count = nb.create<arith::MinUIOp>(
                l,
                nb.create<arith::SubIOp>(
                    l, nb.create<memref::DimOp>(l, op.source, d), index),
                nb.create<arith::ConstantIndexOp>(l, v));
        }
        if (v * tile.getElementTypeBitWidth() < 32) {
          // `cp.async` copies 4 bytes or more, so a narrower element goes with
          // a load and a store, which end before the wait.
          Type elem = tile.getElementType();
          auto pick = nb.create<scf::IfOp>(l, TypeRange{elem}, in,
                                           /*withElseRegion=*/true);
          OpBuilder::InsertionGuard guard(nb);
          nb.setInsertionPointToStart(&pick.getThenRegion().front());
          nb.create<scf::YieldOp>(
              l, ValueRange{nb.create<memref::LoadOp>(l, op.source, from)});
          nb.setInsertionPointToStart(&pick.getElseRegion().front());
          nb.create<scf::YieldOp>(l, ValueRange{nb.create<arith::ConstantOp>(
                                         l, nb.getZeroAttr(elem))});
          nb.setInsertionPointAfter(pick);
          nb.create<memref::StoreOp>(l, pick.getResult(0), op.tile, to);
          nb.create<scf::YieldOp>(l);
          return;
        }
        Value srcElements = nb.create<arith::SelectOp>(l, in, count, zero);
        nb.create<nvgpu::DeviceAsyncCopyOp>(
            l, nvgpu::DeviceAsyncTokenType::get(nb.getContext()), op.tile, to,
            op.source, from, nb.getIndexAttr(v), srcElements,
            v > 1 ? nb.getUnitAttr() : UnitAttr());
        nb.create<scf::YieldOp>(l);
      });
}

/// The `cp.async`s of a lane copy: 16 bytes at a time when the addresses allow
/// it, and otherwise one element at a time.
static void laneCopyWithCpAsync(OpBuilder &b, Location loc, const LaneCopy &op,
                                Value lane) {
  auto tile = cast<MemRefType>(op.tile.getType());
  int64_t bytes = tile.getElementTypeBitWidth() / 8;
  int64_t v = 16 / bytes;
  if (tile.getDimSize(tile.getRank() - 1) % v != 0) {
    laneCopyLoop(b, loc, op, lane, 1);
    return;
  }
  auto wide = b.create<scf::IfOp>(loc, laneCopyGoesWide(b, loc, op, v, bytes),
                                  /*withElseRegion=*/true);
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPoint(wide.getThenRegion().front().getTerminator());
  laneCopyLoop(b, loc, op, lane, v);
  b.setInsertionPoint(wide.getElseRegion().front().getTerminator());
  laneCopyLoop(b, loc, op, lane, 1);
}

/// The TMA copy of a tile, on thread 0: `cp.async.bulk.tensor` of the box of
/// the tensor map at the place, which completes on the mbarrier of copy `n`.
/// TMA writes zeros for the part of the box outside the tensor. Before it,
/// thread 0 waits for the copy that last used the mbarrier, and orders the
/// reads of the tile by the lanes before the TMA writes.
static void laneCopyWithTma(OpBuilder &b, Location loc, const LaneCopy &op,
                            LaneCopyState &s, Value n, Value dst) {
  auto tile = cast<MemRefType>(op.tile.getType());
  int64_t rank = tile.getRank();
  int64_t bytes = tile.getNumElements() * tile.getElementTypeBitWidth() / 8;
  onThreadZero(b, loc, [&](OpBuilder &t) {
    Type i32 = t.getI32Type();
    laneCopyWaitThrough(
        t, loc, s,
        t.create<arith::SubIOp>(
            loc, n, t.create<arith::ConstantIntOp>(loc, i32, laneCopyRing)));
    Value bar = laneCopyBarrier(t, loc, s, n);
    lanePtx(t, loc, "fence.proxy.tensormap::generic.acquire.sys [$0], 128;",
            "l", {op.map});
    lanePtx(t, loc, "fence.proxy.async.shared::cta;", "", {});
    lanePtx(t, loc,
            "{ .reg .b64 st; mbarrier.arrive.expect_tx.shared::cta.b64 st, "
            "[$0], $1; }",
            "l,r", {bar, t.create<arith::ConstantIntOp>(loc, i32, bytes)});
    // The coordinates start with the innermost dimension.
    SmallVector<Value> operands{dst, op.map};
    std::string coords, constraints = "l,l";
    for (int64_t d = rank - 1; d >= 0; --d) {
      Value at = op.place[d];
      unsigned width = at.getType().getIntOrFloatBitWidth();
      if (width > 32)
        at = t.create<arith::TruncIOp>(loc, i32, at);
      else if (width < 32)
        at = t.create<arith::ExtSIOp>(loc, i32, at);
      if (!coords.empty())
        coords += ", ";
      coords += "$" + std::to_string(operands.size());
      operands.push_back(at);
      constraints += ",r";
    }
    operands.push_back(bar);
    constraints += ",l";
    std::string text =
        "cp.async.bulk.tensor." + std::to_string(rank) +
        "d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [$0], "
        "[$1, {" +
        coords + "}], [$" + std::to_string(operands.size() - 1) + "];";
    lanePtx(t, loc, text, constraints, operands);
  });
}

/// The `memref.alloca` that `tile` is a part of, or null.
static memref::AllocaOp laneCopyTileAlloca(Value tile) {
  while (Operation *def = tile.getDefiningOp()) {
    if (auto alloca = dyn_cast<memref::AllocaOp>(def))
      return alloca;
    if (!isa<memref::ReinterpretCastOp, memref::SubViewOp, memref::CastOp>(def))
      return {};
    tile = def->getOperand(0);
  }
  return {};
}

/// A lane copy on the GPU. With a tensor map that is not 0, and a tile that
/// starts at a multiple of 128 bytes, thread 0 copies the tile with TMA.
/// Otherwise each lane starts a `cp.async` for its elements of the tile. The
/// copies of the lane are one group, empty with TMA, so that the groups of the
/// lanes stay in step. The token is the number of copies that the lane started
/// before this one, with `laneCopyTmaBit` for TMA. In a kernel with TMA, thread
/// 0 also ends the phase of the mbarrier of a `cp.async` copy, so that copy `c`
/// always has phase `c / 8`.
static void expandLaneCopyOnDevice(OpBuilder &b, const LaneCopy &op,
                                   LaneCopyState &s) {
  Location loc = op.op->getLoc();
  Type i32 = b.getI32Type();
  Value count = laneCopyCount(s);
  Value n = b.create<memref::LoadOp>(loc, count);
  Value tid =
      b.create<gpu::ThreadIdOp>(loc, b.getIndexType(), gpu::Dimension::x);
  Value lane = op.subgroup
                   ? b.create<arith::RemUIOp>(
                         loc, tid, b.create<arith::ConstantIndexOp>(loc, 32))
                   : tid;
  auto cpAsync = [&](OpBuilder &nb) {
    laneCopyWithCpAsync(nb, loc, op, lane);
    if (s.ring)
      onThreadZero(nb, loc, [&](OpBuilder &t) {
        laneCopyWaitThrough(
            t, loc, s,
            t.create<arith::SubIOp>(
                loc, n,
                t.create<arith::ConstantIntOp>(loc, i32, laneCopyRing)));
        lanePtx(t, loc,
                "{ .reg .b64 st; mbarrier.arrive.shared::cta.b64 st, [$0]; }",
                "l", {laneCopyBarrier(t, loc, s, n)});
      });
  };
  Value token = n;
  if (op.map) {
    // TMA writes to a multiple of 128 bytes.
    if (memref::AllocaOp alloca = laneCopyTileAlloca(op.tile))
      if (alloca.getAlignment().value_or(0) < 128)
        alloca.setAlignment(128);
    Type i64 = b.getI64Type();
    Value dst = laneAddress(b, loc, op.tile);
    Value tma = b.create<arith::AndIOp>(
        loc,
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, op.map,
                                b.create<arith::ConstantIntOp>(loc, i64, 0)),
        b.create<arith::CmpIOp>(
            loc, arith::CmpIPredicate::eq,
            b.create<arith::RemUIOp>(
                loc, dst, b.create<arith::ConstantIntOp>(loc, i64, 128)),
            b.create<arith::ConstantIntOp>(loc, i64, 0)));
    auto pick = b.create<scf::IfOp>(loc, tma, /*withElseRegion=*/true);
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPoint(pick.getThenRegion().front().getTerminator());
      laneCopyWithTma(b, loc, op, s, n, dst);
      b.setInsertionPoint(pick.getElseRegion().front().getTerminator());
      cpAsync(b);
    }
    token = b.create<arith::SelectOp>(
        loc, tma,
        b.create<arith::OrIOp>(
            loc, n, b.create<arith::ConstantIntOp>(loc, i32, laneCopyTmaBit)),
        n);
  } else {
    cpAsync(b);
  }
  b.create<NVVM::CpAsyncCommitGroupOp>(loc);
  // The count never wraps, which lets LLVM pick the larger of two tokens.
  b.create<memref::StoreOp>(
      loc,
      b.create<arith::AddIOp>(loc, n,
                              b.create<arith::ConstantIntOp>(loc, i32, 1),
                              arith::IntegerOverflowFlags::nuw),
      count);
  Value(op.token).replaceAllUsesWith(token);
}

/// Waits for the `cp.async` groups of the copy of `token`. The groups that the
/// lane started after it may still run: `cp.async.wait_group` takes that number
/// as a constant, so each case of a small number has its own wait, and a
/// larger number waits for all but the last 7, which is earlier than it must.
static void laneCopyWaitGroups(OpBuilder &b, Location loc, Value started,
                               Value token) {
  Value after = b.create<arith::SubIOp>(
      loc, b.create<arith::SubIOp>(loc, started, token),
      b.create<arith::ConstantIntOp>(loc, b.getI32Type(), 1));
  constexpr int64_t most = 7;
  auto cases = b.create<scf::IndexSwitchOp>(
      loc, TypeRange{},
      b.create<arith::IndexCastOp>(loc, b.getIndexType(), after),
      llvm::to_vector(llvm::seq<int64_t>(0, most)), /*caseRegionsCount=*/most);
  auto fill = [&](Region &region, int64_t n) {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(&region.emplaceBlock());
    b.create<NVVM::CpAsyncWaitGroupOp>(loc, static_cast<uint32_t>(n));
    b.create<scf::YieldOp>(loc);
  };
  for (int64_t n = 0; n < most; ++n)
    fill(cases.getCaseRegions()[n], n);
  fill(cases.getDefaultRegion(), most);
}

/// The wait of a lane copy on the GPU: for a `cp.async` copy, its groups, and
/// for a TMA copy, the phases of the mbarriers up to it, on thread 0. Then
/// every lane of the block or the subgroup waits, so each lane sees the whole
/// tile.
static void expandLaneCopyWaitOnDevice(OpBuilder &b, vx::LaneCopyWaitOp op,
                                       LaneCopyState &s) {
  Location loc = op.getLoc();
  Type i32 = b.getI32Type();
  Value started = b.create<memref::LoadOp>(loc, laneCopyCount(s));
  if (s.ring) {
    Value bit = b.create<arith::ConstantIntOp>(loc, i32, laneCopyTmaBit);
    Value c = b.create<arith::AndIOp>(
        loc, op.getToken(),
        b.create<arith::ConstantIntOp>(loc, i32, ~laneCopyTmaBit));
    Value tma = b.create<arith::CmpIOp>(
        loc, arith::CmpIPredicate::ne,
        b.create<arith::AndIOp>(loc, op.getToken(), bit),
        b.create<arith::ConstantIntOp>(loc, i32, 0));
    auto pick = b.create<scf::IfOp>(loc, tma, /*withElseRegion=*/true);
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(pick.getThenRegion().front().getTerminator());
    onThreadZero(b, loc,
                 [&](OpBuilder &t) { laneCopyWaitThrough(t, loc, s, c); });
    b.setInsertionPoint(pick.getElseRegion().front().getTerminator());
    laneCopyWaitGroups(b, loc, started, c);
  } else {
    laneCopyWaitGroups(b, loc, started, op.getToken());
  }
  if (op.getSubgroup()) {
    auto bar = b.create<vx::BarrierOp>(loc);
    bar->setAttr("subgroup", b.getUnitAttr());
  } else {
    b.create<gpu::BarrierOp>(loc);
  }
}

/// The tile of a `vx.lane_copy`, which is in shared memory, and the tensor.
/// `toTensor` says that the copy goes from the tile into the tensor.
struct LaneCopyNow {
  Value tile, tensor;
  bool toTensor;
};

static LaneCopyNow laneCopyNowOf(vx::LaneCopyOp op) {
  auto type = cast<MemRefType>(op.getDst().getType());
  auto space = dyn_cast_or_null<IntegerAttr>(type.getMemorySpace());
  if (space && space.getInt() == 3)
    return {op.getDst(), op.getSrc(), false};
  return {op.getSrc(), op.getDst(), true};
}

/// The copy of element `ivs` of the tile of a `vx.lane_copy`. Into the tile, an
/// element past the end of the tensor copies as zero. Out of the tile, an
/// element past the end of the tensor is not written.
static void laneCopyNowElement(OpBuilder &b, Location loc, vx::LaneCopyOp op,
                               const LaneCopyNow &c, ValueRange ivs) {
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value in;
  SmallVector<Value> at;
  for (auto [d, i] : llvm::enumerate(ivs)) {
    Value index = b.create<arith::AddIOp>(
        loc,
        b.create<arith::IndexCastOp>(loc, b.getIndexType(), op.getPlace()[d]),
        i);
    // A place below zero is a large unsigned number, past the end too.
    Value inside =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, index,
                                b.create<memref::DimOp>(loc, c.tensor, d));
    at.push_back(b.create<arith::SelectOp>(loc, inside, index, zero));
    in = in ? b.create<arith::AndIOp>(loc, in, inside) : inside;
  }
  if (c.toTensor) {
    auto store = b.create<scf::IfOp>(loc, in, /*withElseRegion=*/false);
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(store.getThenRegion().front().getTerminator());
    b.create<memref::StoreOp>(loc, b.create<memref::LoadOp>(loc, c.tile, ivs),
                              c.tensor, at);
    return;
  }
  Type elem = cast<MemRefType>(c.tile.getType()).getElementType();
  auto pick = b.create<scf::IfOp>(loc, TypeRange{elem}, in,
                                  /*withElseRegion=*/true);
  {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPointToStart(&pick.getThenRegion().front());
    b.create<scf::YieldOp>(
        loc, ValueRange{b.create<memref::LoadOp>(loc, c.tensor, at)});
    b.setInsertionPointToStart(&pick.getElseRegion().front());
    b.create<scf::YieldOp>(
        loc, ValueRange{b.create<arith::ConstantOp>(loc, b.getZeroAttr(elem))});
  }
  b.create<memref::StoreOp>(loc, pick.getResult(0), c.tile, ivs);
}

/// A `vx.lane_copy` on the CPU: a loop over the elements of the tile.
static void expandLaneCopyNowOnHost(OpBuilder &b, vx::LaneCopyOp op) {
  Location loc = op.getLoc();
  LaneCopyNow c = laneCopyNowOf(op);
  auto tile = cast<MemRefType>(c.tile.getType());
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  SmallVector<Value> lower(tile.getRank(), zero), upper,
      steps(tile.getRank(), one);
  for (int64_t d = 0; d < tile.getRank(); ++d)
    upper.push_back(b.create<memref::DimOp>(loc, c.tile, d));
  scf::buildLoopNest(b, loc, lower, upper, steps,
                     [&](OpBuilder &nb, Location l, ValueRange ivs) {
                       laneCopyNowElement(nb, l, op, c, ivs);
                     });
}

/// Whether the whole tile of a `vx.lane_copy` is inside its tensor, and the
/// elements of a row of the tensor are next to each other. Then also a view of
/// the tensor whose last stride is the number 1.
static std::pair<Value, Value> laneCopyNowInside(OpBuilder &b, Location loc,
                                                 vx::LaneCopyOp op,
                                                 const LaneCopyNow &c) {
  auto tile = cast<MemRefType>(c.tile.getType());
  auto tensor = cast<MemRefType>(c.tensor.getType());
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  auto meta = b.create<memref::ExtractStridedMetadataOp>(loc, c.tensor);
  int64_t last = tensor.getRank() - 1;
  Value inside = b.create<arith::CmpIOp>(
      loc, arith::CmpIPredicate::eq, meta.getStrides()[last],
      b.create<arith::ConstantIndexOp>(loc, 1));
  for (int64_t d = 0; d <= last; ++d) {
    Value at =
        b.create<arith::IndexCastOp>(loc, b.getIndexType(), op.getPlace()[d]);
    Value end = b.create<arith::AddIOp>(
        loc, at, b.create<arith::ConstantIndexOp>(loc, tile.getDimSize(d)));
    inside = b.create<arith::AndIOp>(
        loc, inside,
        b.create<arith::AndIOp>(
            loc,
            b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, at, zero),
            b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle, end,
                                    meta.getSizes()[d])));
  }
  SmallVector<int64_t> strides(tensor.getRank(), ShapedType::kDynamic);
  strides[last] = 1;
  auto rowsType = MemRefType::get(
      tensor.getShape(), tensor.getElementType(),
      StridedLayoutAttr::get(b.getContext(), ShapedType::kDynamic, strides),
      tensor.getMemorySpace());
  SmallVector<OpFoldResult> sizes;
  for (int64_t d = 0; d <= last; ++d)
    sizes.push_back(tensor.isDynamicDim(d)
                        ? OpFoldResult(meta.getSizes()[d])
                        : OpFoldResult(b.getIndexAttr(tensor.getDimSize(d))));
  SmallVector<OpFoldResult> mixed(meta.getStrides().begin(),
                                  meta.getStrides().end());
  mixed[last] = b.getIndexAttr(1);
  Value rows = b.create<memref::ReinterpretCastOp>(
      loc, rowsType, meta.getBaseBuffer(), OpFoldResult(meta.getOffset()),
      sizes, mixed);
  return {inside, rows};
}

/// A `vx.lane_copy` on the GPU: each lane copies the elements `lane`,
/// `lane + lanes`, and so on, of the tile, and then every lane of the block or
/// the subgroup waits, so each lane sees the whole copy. When the whole tile
/// is inside the tensor and its rows are next to each other, which is the
/// usual case, no element needs a check.
static void expandLaneCopyNowOnDevice(OpBuilder &b, vx::LaneCopyOp op) {
  Location loc = op.getLoc();
  LaneCopyNow c = laneCopyNowOf(op);
  auto tile = cast<MemRefType>(c.tile.getType());
  int64_t lanes = static_cast<int64_t>(op.getLanes());
  Value tid =
      b.create<gpu::ThreadIdOp>(loc, b.getIndexType(), gpu::Dimension::x);
  Value lane = op.getSubgroup()
                   ? b.create<arith::RemUIOp>(
                         loc, tid, b.create<arith::ConstantIndexOp>(loc, lanes))
                   : tid;
  auto elements = [&](OpBuilder &ob, Value rows) {
    ob.create<scf::ForOp>(
        loc, lane,
        ob.create<arith::ConstantIndexOp>(loc, tile.getNumElements()),
        ob.create<arith::ConstantIndexOp>(loc, lanes), ValueRange{},
        [&](OpBuilder &nb, Location l, Value e, ValueRange) {
          SmallVector<Value> ivs(tile.getRank());
          Value rest = e;
          for (int64_t d = tile.getRank() - 1; d >= 0; --d) {
            Value size =
                nb.create<arith::ConstantIndexOp>(l, tile.getDimSize(d));
            ivs[d] = nb.create<arith::RemUIOp>(l, rest, size);
            rest = nb.create<arith::DivUIOp>(l, rest, size);
          }
          if (!rows) {
            laneCopyNowElement(nb, l, op, c, ivs);
          } else {
            SmallVector<Value> at;
            for (auto [d, i] : llvm::enumerate(ivs))
              at.push_back(nb.create<arith::AddIOp>(
                  l,
                  nb.create<arith::IndexCastOp>(l, nb.getIndexType(),
                                                op.getPlace()[d]),
                  i));
            if (c.toTensor)
              nb.create<memref::StoreOp>(
                  l, nb.create<memref::LoadOp>(l, c.tile, ivs), rows, at);
            else
              nb.create<memref::StoreOp>(
                  l, nb.create<memref::LoadOp>(l, rows, at), c.tile, ivs);
          }
          nb.create<scf::YieldOp>(l);
        });
  };
  auto [inside, rows] = laneCopyNowInside(b, loc, op, c);
  auto pick = b.create<scf::IfOp>(loc, inside, /*withElseRegion=*/true);
  {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(pick.getThenRegion().front().getTerminator());
    elements(b, rows);
    b.setInsertionPoint(pick.getElseRegion().front().getTerminator());
    elements(b, Value());
  }
  if (op.getSubgroup()) {
    auto bar = b.create<vx::BarrierOp>(loc);
    bar->setAttr("subgroup", b.getUnitAttr());
  } else {
    b.create<gpu::BarrierOp>(loc);
  }
}

/// A `vx.lane_fill` on the CPU: a loop over the elements of the tile.
static void expandLaneFillOnHost(OpBuilder &b, vx::LaneFillOp op) {
  Location loc = op.getLoc();
  auto tile = cast<MemRefType>(op.getTile().getType());
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  SmallVector<Value> lower(tile.getRank(), zero), upper,
      steps(tile.getRank(), one);
  for (int64_t d = 0; d < tile.getRank(); ++d)
    upper.push_back(b.create<memref::DimOp>(loc, op.getTile(), d));
  scf::buildLoopNest(b, loc, lower, upper, steps,
                     [&](OpBuilder &nb, Location l, ValueRange ivs) {
                       nb.create<memref::StoreOp>(l, op.getValue(),
                                                  op.getTile(), ivs);
                     });
}

static void needPtx(Operation *op, int64_t version);

/// A `vx.lane_prefetch` on an NVIDIA GPU of number `chip`. The part runs from
/// the place to the place plus the shape, cut at the ends of the source. A row
/// of the part, along the last dimension, is one range of bytes. On sm_90 and
/// later, the lanes share the rows, with one `cp.async.bulk.prefetch.L2` for
/// each. On an older chip, they share the 128-byte lines of the rows, with one
/// `prefetch.L2` for each. Both round the range out to their alignment.
/// A page of GPU memory is a multiple of 128 bytes, so the rounding never
/// reaches memory that is not mapped.
static void expandLanePrefetchOnDevice(OpBuilder &b, vx::LanePrefetchOp op,
                                       unsigned chip) {
  Location loc = op.getLoc();
  Value source = op.getSource();
  auto type = cast<MemRefType>(source.getType());
  int64_t rank = type.getRank();
  assert(static_cast<int64_t>(op.getBounds().size()) == 2 * rank &&
         "a prefetch has a place and a shape, each with a number for each "
         "dimension");
  int64_t bits = type.getElementTypeBitWidth();
  auto index = [&](int64_t n) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, n);
  };
  auto asIndex = [&](Value v) -> Value {
    return b.create<arith::IndexCastOp>(loc, b.getIndexType(), v);
  };
  Value zero = index(0);
  auto meta = b.create<memref::ExtractStridedMetadataOp>(loc, source);
  // The element offset of the first element of the part, and its size in each
  // dimension.
  Value first = meta.getOffset();
  SmallVector<Value> sizes;
  for (int64_t d = 0; d < rank; ++d) {
    Value start = asIndex(op.getBounds()[d]);
    Value end =
        b.create<arith::AddIOp>(loc, start, asIndex(op.getBounds()[rank + d]));
    Value lo = b.create<arith::MaxSIOp>(loc, start, zero);
    Value hi = b.create<arith::MinSIOp>(loc, end, meta.getSizes()[d]);
    sizes.push_back(b.create<arith::MaxSIOp>(
        loc, b.create<arith::SubIOp>(loc, hi, lo), zero));
    first = b.create<arith::AddIOp>(
        loc, first, b.create<arith::MulIOp>(loc, lo, meta.getStrides()[d]));
  }
  Value cols = sizes.back();
  Value rows = b.create<arith::SelectOp>(
      loc, b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, cols, zero),
      zero, index(1));
  for (int64_t d = 0; d + 1 < rank; ++d)
    rows = b.create<arith::MulIOp>(loc, rows, sizes[d]);
  // The elements from the first of a row to its last, with a stride.
  Value span = b.create<arith::AddIOp>(
      loc,
      b.create<arith::MulIOp>(loc, b.create<arith::SubIOp>(loc, cols, index(1)),
                              meta.getStrides()[rank - 1]),
      index(1));
  Value base = b.create<memref::ExtractAlignedPointerAsIndexOp>(loc, source);
  Value tid =
      b.create<gpu::ThreadIdOp>(loc, b.getIndexType(), gpu::Dimension::x);
  int64_t lanes = static_cast<int64_t>(op.getLanes());
  Value lane =
      op.getSubgroup() ? b.create<arith::RemUIOp>(loc, tid, index(lanes)) : tid;
  // The first and the end byte of row `r` of the part.
  auto rowBytes = [&](OpBuilder &nb, Location l,
                      Value r) -> std::pair<Value, Value> {
    Value at = first;
    Value rest = r;
    for (int64_t d = rank - 2; d >= 0; --d) {
      // `r` is below the number of rows, so the first index needs no `rem`.
      Value i = d == 0 ? rest : nb.create<arith::RemUIOp>(l, rest, sizes[d]);
      if (d > 0)
        rest = nb.create<arith::DivUIOp>(l, rest, sizes[d]);
      at = nb.create<arith::AddIOp>(
          l, at, nb.create<arith::MulIOp>(l, i, meta.getStrides()[d]));
    }
    auto byteOf = [&](Value element, int64_t roundUp) -> Value {
      Value bit = nb.create<arith::MulIOp>(
          l, element, nb.create<arith::ConstantIndexOp>(l, bits));
      bit = nb.create<arith::AddIOp>(
          l, bit, nb.create<arith::ConstantIndexOp>(l, roundUp));
      return nb.create<arith::AddIOp>(
          l, base,
          nb.create<arith::DivUIOp>(l, bit,
                                    nb.create<arith::ConstantIndexOp>(l, 8)));
    };
    return {byteOf(at, 0), byteOf(nb.create<arith::AddIOp>(l, at, span), 7)};
  };
  auto globalPointer = [&](OpBuilder &nb, Location l, Value byte) -> Value {
    MLIRContext *ctx = nb.getContext();
    Value address = nb.create<arith::IndexCastOp>(l, nb.getI64Type(), byte);
    Value generic = nb.create<LLVM::IntToPtrOp>(
        l, LLVM::LLVMPointerType::get(ctx), address);
    return nb.create<LLVM::AddrSpaceCastOp>(
        l, LLVM::LLVMPointerType::get(ctx, 1), generic);
  };
  auto roundDown = [](OpBuilder &nb, Location l, Value v, int64_t to) {
    return nb.create<arith::AndIOp>(
        l, v, nb.create<arith::ConstantIndexOp>(l, ~(to - 1)));
  };
  if (chip >= 90) {
    needPtx(op, 80);
    b.create<scf::ForOp>(
        loc, lane, rows, index(lanes), ValueRange{},
        [&](OpBuilder &nb, Location l, Value r, ValueRange) {
          auto [from, end] = rowBytes(nb, l, r);
          from = roundDown(nb, l, from, 16);
          Value size = roundDown(nb, l,
                                 nb.create<arith::AddIOp>(
                                     l, nb.create<arith::SubIOp>(l, end, from),
                                     nb.create<arith::ConstantIndexOp>(l, 15)),
                                 16);
          nb.create<NVVM::CpAsyncBulkPrefetchOp>(
              l, globalPointer(nb, l, from),
              nb.create<arith::IndexCastOp>(l, nb.getI32Type(), size), Value());
          nb.create<scf::YieldOp>(l);
        });
    return;
  }
  // A row whose first byte is not at the start of a line covers one more line.
  Value bytesOfSpan = b.create<arith::DivUIOp>(
      loc,
      b.create<arith::AddIOp>(
          loc, b.create<arith::MulIOp>(loc, span, index(bits)), index(7)),
      index(8));
  Value lines = b.create<arith::AddIOp>(
      loc,
      b.create<arith::DivUIOp>(
          loc, b.create<arith::AddIOp>(loc, bytesOfSpan, index(127)),
          index(128)),
      index(1));
  b.create<scf::ForOp>(
      loc, lane, b.create<arith::MulIOp>(loc, rows, lines), index(lanes),
      ValueRange{}, [&](OpBuilder &nb, Location l, Value e, ValueRange) {
        Value r = nb.create<arith::DivUIOp>(l, e, lines);
        Value k = nb.create<arith::RemUIOp>(l, e, lines);
        auto [from, end] = rowBytes(nb, l, r);
        Value line = nb.create<arith::AddIOp>(
            l, roundDown(nb, l, from, 128),
            nb.create<arith::MulIOp>(
                l, k, nb.create<arith::ConstantIndexOp>(l, 128)));
        auto inside = nb.create<scf::IfOp>(
            l,
            nb.create<arith::CmpIOp>(l, arith::CmpIPredicate::ult, line, end),
            /*withElseRegion=*/false);
        OpBuilder::InsertionGuard guard(nb);
        nb.setInsertionPoint(inside.getThenRegion().front().getTerminator());
        // LLVM selects `llvm.nvvm.prefetch` only on sm_90 and later.
        lanePtx(nb, l, "prefetch.L2 [$0];", "l",
                {nb.create<arith::IndexCastOp>(l, nb.getI64Type(), line)});
        nb.setInsertionPointAfter(inside);
        nb.create<scf::YieldOp>(l);
      });
}

/// A `vx.lane_fill` on the GPU: each lane sets the elements `lane`,
/// `lane + lanes`, and so on, of the tile, and then every lane of the block or
/// the subgroup waits.
static void expandLaneFillOnDevice(OpBuilder &b, vx::LaneFillOp op) {
  Location loc = op.getLoc();
  auto tile = cast<MemRefType>(op.getTile().getType());
  int64_t lanes = static_cast<int64_t>(op.getLanes());
  Value tid =
      b.create<gpu::ThreadIdOp>(loc, b.getIndexType(), gpu::Dimension::x);
  Value lane = op.getSubgroup()
                   ? b.create<arith::RemUIOp>(
                         loc, tid, b.create<arith::ConstantIndexOp>(loc, lanes))
                   : tid;
  b.create<scf::ForOp>(
      loc, lane, b.create<arith::ConstantIndexOp>(loc, tile.getNumElements()),
      b.create<arith::ConstantIndexOp>(loc, lanes), ValueRange{},
      [&](OpBuilder &nb, Location l, Value e, ValueRange) {
        SmallVector<Value> ivs(tile.getRank());
        Value rest = e;
        for (int64_t d = tile.getRank() - 1; d >= 0; --d) {
          Value size = nb.create<arith::ConstantIndexOp>(l, tile.getDimSize(d));
          ivs[d] = nb.create<arith::RemUIOp>(l, rest, size);
          rest = nb.create<arith::DivUIOp>(l, rest, size);
        }
        nb.create<memref::StoreOp>(l, op.getValue(), op.getTile(), ivs);
        nb.create<scf::YieldOp>(l);
      });
  if (op.getSubgroup()) {
    auto bar = b.create<vx::BarrierOp>(loc);
    bar->setAttr("subgroup", b.getUnitAttr());
  } else {
    b.create<gpu::BarrierOp>(loc);
  }
}

/// Multiplies element (`i`, `j`) of the tile of `op` by element `i` of its
/// scale.
static void scaleLaneRowElement(OpBuilder &b, Location loc,
                                vx::LaneScaleRowsOp op, Value i, Value j) {
  Value x = b.create<memref::LoadOp>(loc, op.getTile(), ValueRange{i, j});
  Value s = b.create<memref::LoadOp>(loc, op.getScale(), ValueRange{i});
  b.create<memref::StoreOp>(loc, b.create<arith::MulFOp>(loc, x, s),
                            op.getTile(), ValueRange{i, j});
}

/// A `vx.lane_scale_rows` on the CPU: a loop over the elements of the tile.
static void expandLaneScaleRowsOnHost(OpBuilder &b, vx::LaneScaleRowsOp op) {
  Location loc = op.getLoc();
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  SmallVector<Value> upper;
  for (int64_t d = 0; d < 2; ++d)
    upper.push_back(b.create<memref::DimOp>(loc, op.getTile(), d));
  scf::buildLoopNest(b, loc, {zero, zero}, upper, {one, one},
                     [&](OpBuilder &nb, Location l, ValueRange ivs) {
                       scaleLaneRowElement(nb, l, op, ivs[0], ivs[1]);
                     });
}

/// A `vx.lane_scale_rows` on the GPU: each lane scales the elements `lane`,
/// `lane + lanes`, and so on, of the tile, and then every lane of the block or
/// the subgroup waits.
static void expandLaneScaleRowsOnDevice(OpBuilder &b, vx::LaneScaleRowsOp op) {
  Location loc = op.getLoc();
  auto tile = cast<MemRefType>(op.getTile().getType());
  int64_t lanes = static_cast<int64_t>(op.getLanes());
  Value tid =
      b.create<gpu::ThreadIdOp>(loc, b.getIndexType(), gpu::Dimension::x);
  Value lane = op.getSubgroup()
                   ? b.create<arith::RemUIOp>(
                         loc, tid, b.create<arith::ConstantIndexOp>(loc, lanes))
                   : tid;
  b.create<scf::ForOp>(
      loc, lane, b.create<arith::ConstantIndexOp>(loc, tile.getNumElements()),
      b.create<arith::ConstantIndexOp>(loc, lanes), ValueRange{},
      [&](OpBuilder &nb, Location l, Value e, ValueRange) {
        Value columns =
            nb.create<arith::ConstantIndexOp>(l, tile.getDimSize(1));
        scaleLaneRowElement(nb, l, op, nb.create<arith::DivUIOp>(l, e, columns),
                            nb.create<arith::RemUIOp>(l, e, columns));
        nb.create<scf::YieldOp>(l);
      });
  if (op.getSubgroup()) {
    auto bar = b.create<vx::BarrierOp>(loc);
    bar->setAttr("subgroup", b.getUnitAttr());
  } else {
    b.create<gpu::BarrierOp>(loc);
  }
}

/// A scale of a scaled lane matmul, as an f32. The tensor core reads an
/// `f8E4M3FN` scale as unsigned, so its sign bit does not count. An
/// `f8E8M0FNU` scale has no sign bit.
static Value laneMatmulScale(OpBuilder &b, Location loc, Value s) {
  if (isa<Float8E4M3FNType>(s.getType())) {
    Type i8 = b.getI8Type();
    Value bits =
        b.create<arith::AndIOp>(loc, b.create<arith::BitcastOp>(loc, i8, s),
                                b.create<arith::ConstantIntOp>(loc, i8, 0x7F));
    s = b.create<arith::BitcastOp>(loc, s.getType(), bits);
  }
  return vx::floatToF32(b, loc, s);
}

/// Element (i, j) of a scaled lane matmul: the sum of the scaled products from
/// 0, in the order of `k`, and then the old value of the element.
static void laneMatmulScaledElement(OpBuilder &b, Location loc,
                                    vx::LaneMatmulScaledOp op, Value i,
                                    Value j) {
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  Value depth = b.create<memref::DimOp>(loc, op.getLhs(), 1);
  Value block = b.create<arith::DivUIOp>(
      loc, depth, b.create<memref::DimOp>(loc, op.getLhsScale(), 1));
  Value start =
      b.create<arith::ConstantFloatOp>(loc, b.getF32Type(), APFloat(0.0f));
  auto sum = b.create<scf::ForOp>(
      loc, zero, depth, one, ValueRange{start},
      [&](OpBuilder &nb, Location l, Value k, ValueRange s) {
        Value kb = nb.create<arith::DivUIOp>(l, k, block);
        auto scaled = [&](Value values, Value scales, ValueRange at,
                          ValueRange scaleAt) {
          Value v =
              vx::floatToF32(nb, l, nb.create<memref::LoadOp>(l, values, at));
          Value scale = laneMatmulScale(
              nb, l, nb.create<memref::LoadOp>(l, scales, scaleAt));
          return nb.create<arith::MulFOp>(l, v, scale);
        };
        Value x = scaled(op.getLhs(), op.getLhsScale(), {i, k}, {i, kb});
        Value y = scaled(op.getRhs(), op.getRhsScale(), {k, j}, {kb, j});
        Value p = nb.create<arith::MulFOp>(l, x, y);
        nb.create<scf::YieldOp>(
            l, ValueRange{nb.create<arith::AddFOp>(l, s[0], p)});
      });
  Value old = b.create<memref::LoadOp>(loc, op.getAcc(), ValueRange{i, j});
  b.create<memref::StoreOp>(loc,
                            b.create<arith::AddFOp>(loc, old, sum.getResult(0)),
                            op.getAcc(), ValueRange{i, j});
}

/// A scaled lane matmul in loops over the rows and the columns, for the host
/// and for a kernel that runs on one lane.
static void expandLaneMatmulScaledOnHost(OpBuilder &b,
                                         vx::LaneMatmulScaledOp op) {
  Location loc = op.getLoc();
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  SmallVector<Value> upper;
  for (int64_t d = 0; d < 2; ++d)
    upper.push_back(b.create<memref::DimOp>(loc, op.getAcc(), d));
  scf::buildLoopNest(b, loc, {zero, zero}, upper, {one, one},
                     [&](OpBuilder &nb, Location l, ValueRange ivs) {
                       laneMatmulScaledElement(nb, l, op, ivs[0], ivs[1]);
                     });
}

/// A scaled lane matmul on the lanes of a subgroup or a block: lane `l`
/// computes the elements `l`, `l + lanes` and so on, in row order. Then every
/// lane of the subgroup or the block waits, so that each lane can read what the
/// others wrote.
static void expandLaneMatmulScaledOnDevice(OpBuilder &b,
                                           vx::LaneMatmulScaledOp op) {
  Location loc = op.getLoc();
  Value lanes = b.create<arith::ConstantIndexOp>(loc, op.getLanes());
  Value tid =
      b.create<gpu::ThreadIdOp>(loc, b.getIndexType(), gpu::Dimension::x);
  Value lane =
      op.getSubgroup() ? b.create<arith::RemUIOp>(loc, tid, lanes) : tid;
  Value cols = b.create<memref::DimOp>(loc, op.getAcc(), 1);
  Value all = b.create<arith::MulIOp>(
      loc, b.create<memref::DimOp>(loc, op.getAcc(), 0), cols);
  b.create<scf::ForOp>(loc, lane, all, lanes, ValueRange{},
                       [&](OpBuilder &nb, Location l, Value e, ValueRange) {
                         laneMatmulScaledElement(
                             nb, l, op, nb.create<arith::DivUIOp>(l, e, cols),
                             nb.create<arith::RemUIOp>(l, e, cols));
                         nb.create<scf::YieldOp>(l);
                       });
  if (op.getSubgroup()) {
    auto bar = b.create<vx::BarrierOp>(loc);
    bar->setAttr("subgroup", b.getUnitAttr());
  } else {
    b.create<gpu::BarrierOp>(loc);
  }
}

/// The wait right after `wait`, when only ops that touch no memory come between
/// them and both are `cp.async` waits of the same lanes. Copies finish in the
/// order that they started, so a wait there for the later of the two tokens
/// does the work of both.
static vx::LaneCopyWaitOp nextLaneCopyWait(vx::LaneCopyWaitOp wait,
                                           const LaneCopyState &s) {
  if (s.ring || wait.getSerial())
    return {};
  for (Operation *op = wait->getNextNode(); op; op = op->getNextNode()) {
    if (auto next = dyn_cast<vx::LaneCopyWaitOp>(op))
      return !next.getSerial() && next.getSubgroup() == wait.getSubgroup()
                 ? next
                 : vx::LaneCopyWaitOp();
    if (!isMemoryEffectFree(op))
      return {};
  }
  return {};
}

/// Element (i, j) of a lane matmul: the sum of the products from 0, in the
/// order of `k`, and then the old value of the element when the op adds.
static void laneMatmulElement(OpBuilder &b, Location loc, vx::LaneMatmulOp op,
                              Value i, Value j) {
  Type f32 = b.getF32Type();
  auto wide = [&](OpBuilder &nb, Location l, Value v) -> Value {
    return v.getType().isF32() ? v : nb.create<arith::ExtFOp>(l, f32, v);
  };
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  Value depth = b.create<memref::DimOp>(loc, op.getLhs(), 1);
  Value start =
      b.create<arith::ConstantFloatOp>(loc, b.getF32Type(), APFloat(0.0f));
  auto sum = b.create<scf::ForOp>(
      loc, zero, depth, one, ValueRange{start},
      [&](OpBuilder &nb, Location l, Value k, ValueRange s) {
        Value x = wide(
            nb, l, nb.create<memref::LoadOp>(l, op.getLhs(), ValueRange{i, k}));
        Value y = wide(
            nb, l, nb.create<memref::LoadOp>(l, op.getRhs(), ValueRange{k, j}));
        Value p = nb.create<arith::MulFOp>(l, x, y);
        nb.create<scf::YieldOp>(
            l, ValueRange{nb.create<arith::AddFOp>(l, s[0], p)});
      });
  Value result = sum.getResult(0);
  if (op.getAccumulate()) {
    Value old = b.create<memref::LoadOp>(loc, op.getAcc(), ValueRange{i, j});
    result = b.create<arith::AddFOp>(loc, old, result);
  }
  b.create<memref::StoreOp>(loc, result, op.getAcc(), ValueRange{i, j});
}

/// A lane matmul in loops over the rows and the columns, for the host and for a
/// kernel that runs on one lane.
static void expandLaneMatmulOnHost(OpBuilder &b, vx::LaneMatmulOp op) {
  Location loc = op.getLoc();
  Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
  Value one = b.create<arith::ConstantIndexOp>(loc, 1);
  Value rows = b.create<memref::DimOp>(loc, op.getAcc(), 0);
  Value cols = b.create<memref::DimOp>(loc, op.getAcc(), 1);
  b.create<scf::ForOp>(loc, zero, rows, one, ValueRange{},
                       [&](OpBuilder &nb, Location l, Value i, ValueRange) {
                         nb.create<scf::ForOp>(l, zero, cols, one, ValueRange{},
                                               [&](OpBuilder &mb, Location m,
                                                   Value j, ValueRange) {
                                                 laneMatmulElement(mb, m, op, i,
                                                                   j);
                                                 mb.create<scf::YieldOp>(m);
                                               });
                         nb.create<scf::YieldOp>(l);
                       });
}

/// A lane matmul on the lanes of a subgroup: lane `l` computes the elements
/// `l`, `l + 32` and so on, in row order. The subgroup barrier after the op
/// makes the elements visible to the other lanes.
static void expandLaneMatmulOnDevice(OpBuilder &b, vx::LaneMatmulOp op) {
  Location loc = op.getLoc();
  Value lanes = b.create<arith::ConstantIndexOp>(loc, 32);
  Value tid =
      b.create<gpu::ThreadIdOp>(loc, b.getIndexType(), gpu::Dimension::x);
  Value lb = b.create<arith::RemUIOp>(loc, tid, lanes);
  Value step = lanes;
  if (!op.getSubgroup()) {
    lb = tid;
    step = b.create<gpu::BlockDimOp>(loc, b.getIndexType(), gpu::Dimension::x);
  }
  Value cols = b.create<memref::DimOp>(loc, op.getAcc(), 1);
  Value all = b.create<arith::MulIOp>(
      loc, b.create<memref::DimOp>(loc, op.getAcc(), 0), cols);
  b.create<scf::ForOp>(loc, lb, all, step, ValueRange{},
                       [&](OpBuilder &nb, Location l, Value e, ValueRange) {
                         Value i = nb.create<arith::DivUIOp>(l, e, cols);
                         Value j = nb.create<arith::RemUIOp>(l, e, cols);
                         laneMatmulElement(nb, l, op, i, j);
                         nb.create<scf::YieldOp>(l);
                       });
}

/// The number of an NVIDIA chip, such as 89 for `sm_89` and 90 for `sm_90a`,
/// or 0.
static unsigned chipNumber(StringRef chip) {
  unsigned number = 0;
  if (!chip.consume_front("sm_") ||
      chip.take_while(llvm::isDigit).getAsInteger(10, number))
    return 0;
  return number;
}

/// The integer attribute of a GPU module whose code needs at least that PTX
/// version, such as 84 for an fp8 `mma.sync`.
constexpr StringLiteral minPtxAttr = "vx.min_ptx";

/// Raises the least PTX version of the GPU module of `op` to `version`.
static void needPtx(Operation *op, int64_t version) {
  auto module = op->getParentOfType<gpu::GPUModuleOp>();
  auto least = module->getAttrOfType<IntegerAttr>(minPtxAttr);
  if (!least || least.getInt() < version)
    module->setAttr(
        minPtxAttr,
        IntegerAttr::get(IntegerType::get(module.getContext(), 32), version));
}

/// Whether `type` is an fp8 type that `mma.sync.m16n8k32` takes.
static bool isMmaFp8(Type type) {
  return isa<Float8E4M3FNType, Float8E5M2Type>(type);
}

/// The element type that `mma.sync` multiplies for a lane matmul: bf16 or f16
/// when both tiles have it, in multiples of 16 x 8 x 16, and `f8e4m3` or
/// `f8e5m2` when both tiles have it, in multiples of 16 x 8 x 32. When one tile
/// is f16 and the other is fp8, it is f16, in multiples of 16 x 8 x 16: f16
/// holds each fp8 value exactly. The result is f32, and the sizes are static.
/// Otherwise null.
static Type mmaElementOf(vx::LaneMatmulOp op) {
  auto acc = cast<MemRefType>(op.getAcc().getType());
  auto lhs = cast<MemRefType>(op.getLhs().getType());
  auto rhs = cast<MemRefType>(op.getRhs().getType());
  Type a = lhs.getElementType(), b = rhs.getElementType(), elem;
  if (a == b && (a.isBF16() || a.isF16() || isMmaFp8(a)))
    elem = a;
  else if ((a.isF16() && isMmaFp8(b)) || (isMmaFp8(a) && b.isF16()))
    elem = Float16Type::get(op.getContext());
  if (!elem || !acc.getElementType().isF32() || !acc.hasStaticShape() ||
      !lhs.hasStaticShape() || !rhs.hasStaticShape())
    return {};
  int64_t m = acc.getDimSize(0), n = acc.getDimSize(1), k = lhs.getDimSize(1);
  int64_t depth = isMmaFp8(elem) ? 32 : 16;
  if (m % 16 || n % 8 || k % depth || k == 0)
    return {};
  return elem;
}

/// As `mmaElementOf`, when `chip` has the instructions for the types: `sm_80`
/// and later for bf16 and f16, and `sm_89` and later for a tile of fp8, which
/// has `mma.sync` for fp8 and `cvt.rn.f16x2` from fp8.
static Type mmaElementFor(vx::LaneMatmulOp op, StringRef chip) {
  Type elem = mmaElementOf(op);
  auto elemOf = [](Value tile) {
    return cast<MemRefType>(tile.getType()).getElementType();
  };
  bool fp8 = isMmaFp8(elemOf(op.getLhs())) || isMmaFp8(elemOf(op.getRhs()));
  if (!elem || chipNumber(chip) < (fp8 ? 89u : 80u))
    return {};
  return elem;
}

/// The block-scaled `mma.sync` of a scaled lane matmul: its kind, the number
/// of scales in a register, the type of a scale, the values of k that share
/// one scale, and its LLVM intrinsic. LLVM 22 has no intrinsic for `mxf4nvf4`
/// with 4 `ue8m0` scales, so that one form is PTX text.
struct ScaledMma {
  StringRef kind;
  int64_t scales;
  StringRef scaleType;
  int64_t block;
  StringRef intrinsic;
};

/// The block-scaled `mma.sync.m16n8k64` that `chip` has for `op`, if any.
/// `sm_120a`, `sm_121a` and their families have it: NVFP4 with 16 values to
/// a `ue4m3` scale, and MXFP4 with 16 or 32 values to a `ue8m0` scale. The
/// tiles have static sizes, multiples of 16 x 8 x 64.
static std::optional<ScaledMma> scaledMmaFor(vx::LaneMatmulScaledOp op,
                                             StringRef chip) {
  unsigned number = chipNumber(chip);
  if ((number != 120 && number != 121) ||
      !(chip.ends_with("a") || chip.ends_with("f")))
    return std::nullopt;
  auto acc = cast<MemRefType>(op.getAcc().getType());
  auto lhs = cast<MemRefType>(op.getLhs().getType());
  auto lhsScale = cast<MemRefType>(op.getLhsScale().getType());
  for (Value v : op->getOperands())
    if (!cast<MemRefType>(v.getType()).hasStaticShape())
      return std::nullopt;
  int64_t m = acc.getDimSize(0), n = acc.getDimSize(1), k = lhs.getDimSize(1);
  if (m % 16 || n % 8 || k % 64)
    return std::nullopt;
  int64_t block = k / lhsScale.getDimSize(1);
  Type scale = lhsScale.getElementType();
  if (isa<Float8E4M3FNType>(scale) && block == 16)
    return ScaledMma{"mxf4nvf4", 4, "ue4m3", 16,
                     "llvm.nvvm.mma.block.scale.m16n8k64.row.col.mxf4nvf4."
                     "scale.4x.f32.e2m1.e2m1.f32.ue4m3"};
  if (isa<Float8E8M0FNUType>(scale) && block == 16)
    return ScaledMma{"mxf4nvf4", 4, "ue8m0", 16, ""};
  if (isa<Float8E8M0FNUType>(scale) && block == 32)
    return ScaledMma{"mxf4", 2, "ue8m0", 32,
                     "llvm.nvvm.mma.block.scale.m16n8k64.row.col.mxf4."
                     "scale.2x.f32.e2m1.e2m1.f32.ue8m0"};
  return std::nullopt;
}

/// A scaled lane matmul on the tensor cores of `sm_120a`. Each 16 x 8 piece of
/// `acc` is one chain of `mma.sync.m16n8k64`, one for each 64 values of k, from
/// the old value of the piece. With g = l / 4, lane `l` holds the sums of rows
/// g and g + 8, and of columns `2 * (l % 4)` and the one after. It gives 8
/// values of k of `lhs`, from `8 * (l % 4)` and from 32 more, in each of those
/// two rows, and the same values of k of `rhs` in column g. It also gives the
/// scales of row `g + 8 * (l % 2)` of `lhs_scale`, and of column g of
/// `rhs_scale`. The tensor core reads them from lanes 0 and 1 of each 4 for
/// `lhs`, and from lane 0 of each 4 for `rhs` (`{0, 0}` selectors). A register
/// holds 8 values of 4 bits, or the scales of a row or column of 8 bits each,
/// the first in the low bits. The tensor core adds the products in an order of
/// its own, so the last bits can differ from the expansion on the host.
static void expandLaneMatmulScaledWithMma(OpBuilder &b,
                                          vx::LaneMatmulScaledOp op,
                                          const ScaledMma &mma) {
  Location loc = op.getLoc();
  MLIRContext *ctx = b.getContext();
  Type f32 = b.getF32Type(), i32 = b.getI32Type();
  auto acc = cast<MemRefType>(op.getAcc().getType());
  int64_t m = acc.getDimSize(0), n = acc.getDimSize(1);
  int64_t k = cast<MemRefType>(op.getLhs().getType()).getDimSize(1);
  auto index = [&](int64_t v) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, v);
  };
  auto add = [](OpBuilder &nb, Location l, Value x, Value y) -> Value {
    return nb.create<arith::AddIOp>(l, x, y);
  };
  Value tid =
      b.create<gpu::ThreadIdOp>(loc, b.getIndexType(), gpu::Dimension::x);
  Value lane = b.create<arith::RemUIOp>(loc, tid, index(32));
  Value group = b.create<arith::DivUIOp>(loc, lane, index(4));
  Value quad = b.create<arith::RemUIOp>(loc, lane, index(4));
  Value pair = b.create<arith::MulIOp>(loc, quad, index(2));
  Value first = b.create<arith::MulIOp>(loc, quad, index(8));
  Value scaleRow =
      add(b, loc, group,
          b.create<arith::MulIOp>(
              loc, b.create<arith::RemUIOp>(loc, lane, index(2)), index(8)));
  // The values in one register, the first in the low bits. A scale of type
  // f8E4M3FN goes without its sign bit, as the expansion on the host reads it.
  auto pack = [&](OpBuilder &nb, Location l, ArrayRef<Value> values) -> Value {
    Value word;
    for (auto [e, v] : llvm::enumerate(values)) {
      unsigned bits = v.getType().getIntOrFloatBitWidth();
      Value part = nb.create<arith::BitcastOp>(l, nb.getIntegerType(bits), v);
      if (isa<Float8E4M3FNType>(v.getType()))
        part = nb.create<arith::AndIOp>(
            l, part, nb.create<arith::ConstantIntOp>(l, part.getType(), 0x7F));
      part = nb.create<arith::ExtUIOp>(l, i32, part);
      if (e)
        part = nb.create<arith::ShLIOp>(
            l, part, nb.create<arith::ConstantIntOp>(l, i32, e * bits));
      word = word ? nb.create<arith::OrIOp>(l, word, part).getResult() : part;
    }
    return word;
  };
  std::string text =
      ("mma.sync.aligned.m16n8k64.row.col.kind::" + mma.kind +
       ".block_scale.scale_vec::" + std::to_string(mma.scales) +
       "X.f32.e2m1.e2m1.f32." + mma.scaleType +
       " {$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13}, "
       "{$14}, {0, 0}, {$15}, {0, 0};")
          .str();
  Type result = LLVM::LLVMStructType::getLiteral(ctx, {f32, f32, f32, f32});
  auto piece = [&](OpBuilder &nb, Location l, Value top, Value left) {
    Value row0 = add(nb, l, top, group), row1 = add(nb, l, row0, index(8));
    Value col0 = add(nb, l, left, pair), col1 = add(nb, l, col0, index(1));
    Value col = add(nb, l, left, group);
    Value scaleOfRow = add(nb, l, top, scaleRow);
    SmallVector<std::pair<Value, Value>> place = {
        {row0, col0}, {row0, col1}, {row1, col0}, {row1, col1}};
    SmallVector<Value> start;
    for (auto [i, j] : place)
      start.push_back(
          nb.create<memref::LoadOp>(l, op.getAcc(), ValueRange{i, j}));
    auto chain = nb.create<scf::ForOp>(
        l, index(0), index(k), index(64), start,
        [&](OpBuilder &kb, Location kl, Value depth, ValueRange c) {
          Value kA = add(kb, kl, depth, first);
          Value kB = add(kb, kl, kA, index(32));
          auto lhs = [&](Value i, Value from) -> Value {
            SmallVector<Value> values;
            for (int64_t e = 0; e < 8; ++e)
              values.push_back(kb.create<memref::LoadOp>(
                  kl, op.getLhs(), ValueRange{i, add(kb, kl, from, index(e))}));
            return pack(kb, kl, values);
          };
          auto rhs = [&](Value from) -> Value {
            SmallVector<Value> values;
            for (int64_t e = 0; e < 8; ++e)
              values.push_back(kb.create<memref::LoadOp>(
                  kl, op.getRhs(),
                  ValueRange{add(kb, kl, from, index(e)), col}));
            return pack(kb, kl, values);
          };
          Value blocks = kb.create<arith::DivUIOp>(kl, depth, index(mma.block));
          SmallVector<Value> rowScales, colScales;
          for (int64_t e = 0; e < mma.scales; ++e) {
            Value at = add(kb, kl, blocks, index(e));
            rowScales.push_back(kb.create<memref::LoadOp>(
                kl, op.getLhsScale(), ValueRange{scaleOfRow, at}));
            colScales.push_back(kb.create<memref::LoadOp>(kl, op.getRhsScale(),
                                                          ValueRange{at, col}));
          }
          SmallVector<Value> operands = {lhs(row0, kA), lhs(row1, kA),
                                         lhs(row0, kB), lhs(row1, kB),
                                         rhs(kA),       rhs(kB)};
          llvm::append_range(operands, c);
          Value rowScale = pack(kb, kl, rowScales);
          Value colScale = pack(kb, kl, colScales);
          Value sums;
          if (!mma.intrinsic.empty()) {
            // The byte and the thread that each scale comes from: 0 and 0.
            Value none = kb.create<LLVM::ConstantOp>(kl, kb.getI16Type(),
                                                     kb.getI16IntegerAttr(0));
            llvm::append_range(
                operands,
                SmallVector<Value>{rowScale, none, none, colScale, none, none});
            sums = kb.create<LLVM::CallIntrinsicOp>(
                         kl, result, kb.getStringAttr(mma.intrinsic), operands)
                       .getResult(0);
          } else {
            operands.push_back(rowScale);
            operands.push_back(colScale);
            sums = kb.create<LLVM::InlineAsmOp>(
                         kl, result, operands, text,
                         "=f,=f,=f,=f,r,r,r,r,r,r,0,1,2,3,r,r",
                         /*has_side_effects=*/false,
                         /*is_align_stack=*/false,
                         LLVM::tailcallkind::TailCallKind::None,
                         LLVM::AsmDialectAttr(), ArrayAttr())
                       .getResult(0);
          }
          SmallVector<Value> d;
          for (int64_t e = 0; e < 4; ++e)
            d.push_back(kb.create<LLVM::ExtractValueOp>(kl, sums, e));
          kb.create<scf::YieldOp>(kl, d);
        });
    for (auto [e, ij] : llvm::enumerate(place))
      nb.create<memref::StoreOp>(l, chain.getResult(e), op.getAcc(),
                                 ValueRange{ij.first, ij.second});
  };
  b.create<scf::ForOp>(loc, index(0), index(m), index(16), ValueRange{},
                       [&](OpBuilder &rb, Location rl, Value top, ValueRange) {
                         rb.create<scf::ForOp>(rl, index(0), index(n), index(8),
                                               ValueRange{},
                                               [&](OpBuilder &cb, Location cl,
                                                   Value left, ValueRange) {
                                                 piece(cb, cl, top, left);
                                                 cb.create<scf::YieldOp>(cl);
                                               });
                         rb.create<scf::YieldOp>(rl);
                       });
  auto bar = b.create<vx::BarrierOp>(loc);
  bar->setAttr("subgroup", b.getUnitAttr());
}

struct Wgmma {
  std::string kind;
  int64_t kStep;
};

/// The block-scaled `tcgen05.mma` of a scaled lane matmul: its kind, the number
/// of scales of a row or column in one step of 64 values of k, the values of k
/// that share one scale, and the instruction descriptor.
struct Tcgen05Mma {
  std::string kind;
  int64_t scales;
  int64_t block;
  uint32_t idesc;
};

/// The columns of tensor memory that a scaled lane matmul with `n` columns and
/// `steps` steps of k takes, and where its scales start. The sums take columns
/// 0 to n - 1. Step i keeps the scales of `lhs` in the 4 columns from
/// `scaleStart + 32 * i`, and those of `rhs` in the columns from 16 more, as
/// CUTLASS's NVFP4 GEMM places them. An allocation is a power of two from 32 to
/// 512 columns.
static std::pair<int64_t, int64_t> tcgen05Columns(int64_t n, int64_t steps) {
  int64_t scaleStart = llvm::alignTo(n, 16);
  int64_t used = scaleStart + 32 * steps;
  return {std::max<int64_t>(32, llvm::PowerOf2Ceil(used)), scaleStart};
}

/// The block-scaled `tcgen05.mma` that `chip` has for `op`, if any:
/// `sm_100a`, `sm_103a` and `sm_110a`. It is off unless `VX_TCGEN05=1`,
/// because no such kernel of Vx has run on a GPU yet, and a wrong descriptor
/// can hang the GPU. The matmul is in the code of a block of 128 lanes. `acc`
/// has 128 rows and N columns, N a multiple of 8 up to 256, and k is a multiple
/// of 64.
static std::optional<Tcgen05Mma> tcgen05MmaFor(vx::LaneMatmulScaledOp op,
                                               StringRef chip) {
  const char *on = ::getenv("VX_TCGEN05");
  if (!on || StringRef(on) != "1")
    return std::nullopt;
  unsigned number = chipNumber(chip);
  if ((number != 100 && number != 103 && number != 110) || !chip.ends_with("a"))
    return std::nullopt;
  if (op.getSubgroup() || op.getSerial() || op.getLanes() != 128)
    return std::nullopt;
  for (Value v : op->getOperands())
    if (!cast<MemRefType>(v.getType()).hasStaticShape())
      return std::nullopt;
  auto acc = cast<MemRefType>(op.getAcc().getType());
  auto lhsScale = cast<MemRefType>(op.getLhsScale().getType());
  int64_t m = acc.getDimSize(0), n = acc.getDimSize(1);
  int64_t k = cast<MemRefType>(op.getLhs().getType()).getDimSize(1);
  if (m != 128 || n % 8 || n > 256 || k % 64 ||
      tcgen05Columns(n, k / 64).first > 512)
    return std::nullopt;
  int64_t block = k / lhsScale.getDimSize(1);
  Type scale = lhsScale.getElementType();
  // Instruction descriptor of `kind::mxf4` and `kind::mxf4nvf4` (PTX ISA,
  // "Instruction descriptor"): `e2m1` A and B (bits 7 and 10), both K-major,
  // N >> 3 in bits 17-22, the scale type in bits 23-24, M >> 7 in bits 27-28,
  // dense, K = 64, scale data IDs 0, and the scales of A in 32 lanes.
  auto idesc = [&](uint32_t scaleType) -> uint32_t {
    return (1u << 7) | (1u << 10) | (uint32_t(n >> 3) << 17) |
           (scaleType << 23) | (1u << 27);
  };
  if (isa<Float8E4M3FNType>(scale) && block == 16)
    return Tcgen05Mma{"mxf4nvf4.block_scale.scale_vec::4X", 4, 16, idesc(0)};
  if (isa<Float8E8M0FNUType>(scale) && block == 16)
    return Tcgen05Mma{"mxf4nvf4.block_scale.scale_vec::4X", 4, 16, idesc(1)};
  if (isa<Float8E8M0FNUType>(scale) && block == 32)
    return Tcgen05Mma{"mxf4.block_scale.scale_vec::2X", 2, 32, idesc(1)};
  return std::nullopt;
}

/// The `wgmma.mma_async` that `chip` has for `op`, if any: `sm_90a`. It is off
/// unless `VX_WGMMA=1`, because no such kernel of Vx has run on a GPU yet.
/// `acc` has 128 rows and N columns, N a multiple of 8 up to 256. `lhs` and
/// `rhs` are `f16`, `bf16`, `f8e4m3` or `f8e5m2` matrices, and k is a multiple
/// of 16 for the first two and of 32 for the last two.
static std::optional<Wgmma> wgmmaFor(vx::LaneMatmulOp op, StringRef chip) {
  const char *on = ::getenv("VX_WGMMA");
  if (!on || StringRef(on) != "1")
    return std::nullopt;
  if (chipNumber(chip) != 90 || !chip.ends_with("a"))
    return std::nullopt;
  if (op.getSubgroup() || op.getSerial() || op.getLanes() != 128)
    return std::nullopt;
  for (Value v : op->getOperands())
    if (!cast<MemRefType>(v.getType()).hasStaticShape())
      return std::nullopt;
  auto acc = cast<MemRefType>(op.getAcc().getType());
  auto lhs = cast<MemRefType>(op.getLhs().getType());
  auto rhs = cast<MemRefType>(op.getRhs().getType());
  int64_t m = acc.getDimSize(0), n = acc.getDimSize(1);
  int64_t k = lhs.getDimSize(1);
  if (m != 128 || n % 8 || n > 256 || rhs.getDimSize(0) != k ||
      rhs.getDimSize(1) != n)
    return std::nullopt;
  Type elem = lhs.getElementType();
  if (elem != rhs.getElementType())
    return std::nullopt;
  std::string suffix;
  int64_t kStep;
  if (isa<Float16Type>(elem)) {
    suffix = "f16.f16";
    kStep = 16;
  } else if (isa<BFloat16Type>(elem)) {
    suffix = "bf16.bf16";
    kStep = 16;
  } else if (isa<Float8E4M3FNType>(elem)) {
    suffix = "e4m3.e4m3";
    kStep = 32;
  } else if (isa<Float8E5M2Type>(elem)) {
    suffix = "e5m2.e5m2";
    kStep = 32;
  } else {
    return std::nullopt;
  }
  if (k % kStep)
    return std::nullopt;
  return Wgmma{"m64n" + std::to_string(n) + "k" + std::to_string(kStep) +
                   ".row.col.f32." + suffix,
               kStep};
}

static void expandLaneMatmulWithWgmma(OpBuilder &b, vx::LaneMatmulOp op,
                                      const Wgmma &mma) {
  Location loc = op.getLoc();
  MLIRContext *ctx = b.getContext();
  Type i8 = b.getI8Type(), i64 = b.getI64Type(), f32 = b.getF32Type();
  auto acc = cast<MemRefType>(op.getAcc().getType());
  int64_t m = acc.getDimSize(0), n = acc.getDimSize(1);
  int64_t k = cast<MemRefType>(op.getLhs().getType()).getDimSize(1);
  int64_t steps = k / mma.kStep;
  // A 128-byte row of the tile holds `kRow` values of k, 8 rows to a 1024-byte
  // block, and the 128-byte swizzle: chunk c of row r goes to chunk c ^ (r %
  // 8). `groups` is the number of rows of k, and `perRow` the number of k
  // steps of one instruction in one row. A step of k is `kStep` values, 32
  // bytes for both f16 and fp8, so a row holds four steps either way.
  Type elem = cast<MemRefType>(op.getLhs().getType()).getElementType();
  int64_t elemBytes = elem.getIntOrFloatBitWidth() / 8;
  int64_t kRow = 128 / elemBytes;
  int64_t groups = (k + kRow - 1) / kRow;
  int64_t perRow = kRow / mma.kStep;
  auto index = [&](int64_t v) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, v);
  };
  auto ptx = [&](OpBuilder &nb, Location l, StringRef text,
                 StringRef constraints, ValueRange operands) {
    lanePtx(nb, l, text, constraints, operands);
  };

  auto func = op->getParentOfType<gpu::GPUFuncOp>();
  OpBuilder entry(&func.getBody().front(), func.getBody().front().begin());
  auto shared = [&](int64_t count, Type elem, int64_t align) -> Value {
    return entry.create<memref::AllocaOp>(
        loc,
        MemRefType::get({count}, elem, MemRefLayoutAttrInterface{},
                        entry.getI64IntegerAttr(3)),
        entry.getI64IntegerAttr(align));
  };

  int64_t lhsBytes = groups * m * 128, rhsBytes = groups * n * 128;
  Value lhsCopy = shared(lhsBytes, i8, 1024);
  Value rhsCopy = shared(rhsBytes, i8, 1024);

  Value tid =
      b.create<gpu::ThreadIdOp>(loc, b.getIndexType(), gpu::Dimension::x);
  Value warp = b.create<arith::DivUIOp>(loc, tid, index(32));
  Value lane = b.create<arith::RemUIOp>(loc, tid, index(32));

  // A byte past the end of k holds zero.
  Type elemInt = b.getIntegerType(elemBytes * 8);
  Value elemZero =
      b.create<arith::ConstantOp>(loc, elem, b.getFloatAttr(elem, 0.0));

  // Copy one byte of the tile into the swizzled row of shared memory: byte b
  // of row r is byte `b % elemBytes` of the value of k `b / elemBytes`.
  auto copyTile =
      [&](Value copy, int64_t rows,
          function_ref<Value(OpBuilder &, Location, Value, Value)> at) {
        int64_t bytes = groups * rows * 128;
        b.create<scf::ForOp>(
            loc, tid, index(bytes), index(128), ValueRange{},
            [&](OpBuilder &nb, Location l, Value e, ValueRange) {
              Value group = nb.create<arith::DivUIOp>(l, e, index(rows * 128));
              Value rest = nb.create<arith::RemUIOp>(l, e, index(rows * 128));
              Value r = nb.create<arith::DivUIOp>(l, rest, index(128));
              Value byte = nb.create<arith::RemUIOp>(l, rest, index(128));
              Value kk = nb.create<arith::AddIOp>(
                  l, nb.create<arith::MulIOp>(l, group, index(128 / elemBytes)),
                  nb.create<arith::DivUIOp>(l, byte, index(elemBytes)));
              Value inside = nb.create<arith::CmpIOp>(
                  l, arith::CmpIPredicate::ult, kk, index(k));
              Value safe = nb.create<arith::SelectOp>(l, inside, kk, index(0));
              Value v = nb.create<arith::SelectOp>(
                  l, inside, at(nb, l, r, safe), elemZero);
              Value bits = nb.create<arith::BitcastOp>(l, elemInt, v);
              Value out;
              if (elemBytes == 1) {
                out = bits;
              } else {
                Value low = nb.create<arith::TruncIOp>(
                    l, i8,
                    nb.create<arith::AndIOp>(
                        l, bits,
                        nb.create<arith::ConstantIntOp>(l, elemInt, 0xFF)));
                Value high = nb.create<arith::TruncIOp>(
                    l, i8,
                    nb.create<arith::ShRUIOp>(
                        l, bits,
                        nb.create<arith::ConstantIntOp>(l, elemInt, 8)));
                Value isLow = nb.create<arith::CmpIOp>(
                    l, arith::CmpIPredicate::eq,
                    nb.create<arith::RemUIOp>(l, byte, index(elemBytes)),
                    index(0));
                out = nb.create<arith::SelectOp>(l, isLow, low, high);
              }
              // The 128-byte swizzle: chunk c of row r goes to chunk c ^ (r %
              // 8).
              Value chunk = nb.create<arith::XOrIOp>(
                  l, nb.create<arith::DivUIOp>(l, byte, index(16)),
                  nb.create<arith::RemUIOp>(l, r, index(8)));
              Value place = nb.create<arith::AddIOp>(
                  l,
                  nb.create<arith::AddIOp>(
                      l, nb.create<arith::MulIOp>(l, group, index(rows * 128)),
                      nb.create<arith::MulIOp>(l, r, index(128))),
                  nb.create<arith::AddIOp>(
                      l, nb.create<arith::MulIOp>(l, chunk, index(16)),
                      nb.create<arith::RemUIOp>(l, byte, index(16))));
              nb.create<memref::StoreOp>(l, out, copy, ValueRange{place});
              nb.create<scf::YieldOp>(l);
            });
      };

  copyTile(lhsCopy, m, [&](OpBuilder &nb, Location l, Value r, Value kk) {
    return nb.create<memref::LoadOp>(l, op.getLhs(), ValueRange{r, kk})
        .getResult();
  });
  copyTile(rhsCopy, n, [&](OpBuilder &nb, Location l, Value c, Value kk) {
    return nb.create<memref::LoadOp>(l, op.getRhs(), ValueRange{kk, c})
        .getResult();
  });
  ptx(b, loc, "fence.proxy.async.shared::cta;", "", {});
  b.create<gpu::BarrierOp>(loc);
  ptx(b, loc, "wgmma.fence.sync.aligned;", "", {});

  // A 64-bit `wgmma` shared-memory descriptor: the address >> 4 in bits 0-13,
  // 16 bytes between core matrices along the leading dimension (bits 16-29),
  // 1024 bytes between core matrices along the stride dimension (bits 32-45),
  // and the 128-byte swizzle (bits 62-63).
  auto descriptor = [&](Value at, int64_t offset) -> Value {
    Value address = b.create<arith::AddIOp>(
        loc, at, b.create<arith::ConstantIntOp>(loc, i64, offset));
    Value field = b.create<arith::AndIOp>(
        loc,
        b.create<arith::ShRUIOp>(loc, address,
                                 b.create<arith::ConstantIntOp>(loc, i64, 4)),
        b.create<arith::ConstantIntOp>(loc, i64, 0x3FFF));
    return b.create<arith::OrIOp>(
        loc, field,
        b.create<arith::ConstantIntOp>(
            loc, i64, (1ULL << 16) | (64ULL << 32) | (1ULL << 62)));
  };

  Value lhsAt = laneAddress(b, loc, lhsCopy);
  Value rhsAt = laneAddress(b, loc, rhsCopy);
  int64_t regsPerTile = n / 2, tiles = m / 64;
  SmallVector<Value> accRegs(
      tiles * regsPerTile,
      b.create<arith::ConstantOp>(loc, f32, b.getF32FloatAttr(0.0f)));

  // Keep the accumulator ordered across `wgmma.fence` and the wait. LLVM can
  // otherwise move the initialization below the fence, or the reads above the
  // wait, because the asm above mentions none of these registers.
  auto tie = [&](ArrayRef<Value> regs) {
    auto type = LLVM::LLVMStructType::getLiteral(
        ctx, SmallVector<Type>(regs.size(), f32));
    // Each register is an output tied to its own input, as the `mma.sync`
    // constraints do: the empty asm writes no register of its own, so a
    // `=f` with no tie would be a new definition that LLVM may reorder.
    std::string constraints;
    for (size_t r = 0; r < regs.size(); ++r)
      constraints += (r ? ",=f" : "=f");
    for (size_t r = 0; r < regs.size(); ++r)
      constraints += "," + std::to_string(r);
    Value packed =
        b.create<LLVM::InlineAsmOp>(
             loc, type, regs, "", constraints, /*has_side_effects=*/true,
             /*is_align_stack=*/false, LLVM::tailcallkind::TailCallKind::None,
             LLVM::AsmDialectAttr(), ArrayAttr())
            .getResult(0);
    SmallVector<Value> out;
    for (size_t r = 0; r < regs.size(); ++r)
      out.push_back(b.create<LLVM::ExtractValueOp>(loc, packed, r));
    return out;
  };
  accRegs = tie(accRegs);

  for (int64_t i = 0; i < steps; ++i) {
    int64_t within = (i % perRow) * mma.kStep * elemBytes;
    for (int64_t tm = 0; tm < tiles; ++tm) {
      Value descA =
          descriptor(lhsAt, (i / perRow) * m * 128 + tm * 64 * 128 + within);
      Value descB = descriptor(rhsAt, (i / perRow) * n * 128 + within);
      // Each accumulator register is an output tied to its own input: a step
      // after the first reads the sums of the steps before it.
      std::string regList, constraints;
      for (int64_t r = 0; r < regsPerTile; ++r) {
        regList += (r ? ", $" : "$") + std::to_string(r);
        constraints += (r ? ",=f" : "=f");
      }
      for (int64_t r = 0; r < regsPerTile; ++r)
        constraints += "," + std::to_string(r);
      constraints += ",l,l";
      SmallVector<Value> operands(accRegs.begin() + tm * regsPerTile,
                                  accRegs.begin() + (tm + 1) * regsPerTile);
      operands.push_back(descA);
      operands.push_back(descB);
      // `scaleD` is 0 for the first step, so it computes D = A * B, and 1
      // after, so it accumulates. A and B are neither negated (1, 1) nor
      // transposed: the copy already laid them out row-major and column-major.
      // A transpose operand exists only for f16 and bf16, where it says (0, 0)
      // -- no transpose; the fp8 wgmma takes no transpose operands.
      std::string scaleD = (i == 0) ? "0" : "1";
      bool fp8 = mma.kStep == 32;
      size_t descAIdx = 2 * regsPerTile;
      size_t descBIdx = 2 * regsPerTile + 1;
      std::string text = "wgmma.mma_async.sync.aligned." + mma.kind + " {" +
                         regList + "}, $" + std::to_string(descAIdx) + ", $" +
                         std::to_string(descBIdx) + ", " + scaleD + ", 1, 1" +
                         (fp8 ? ";" : ", 0, 0;");
      auto type = LLVM::LLVMStructType::getLiteral(
          ctx, SmallVector<Type>(regsPerTile, f32));
      Value packed = b.create<LLVM::InlineAsmOp>(
                          loc, type, operands, text, constraints,
                          /*has_side_effects=*/true, /*is_align_stack=*/false,
                          LLVM::tailcallkind::TailCallKind::None,
                          LLVM::AsmDialectAttr(), ArrayAttr())
                         .getResult(0);
      for (int64_t r = 0; r < regsPerTile; ++r)
        accRegs[tm * regsPerTile + r] =
            b.create<LLVM::ExtractValueOp>(loc, packed, r);
    }
  }
  ptx(b, loc, "wgmma.commit_group.sync.aligned;", "", {});
  ptx(b, loc, "wgmma.wait_group.sync.aligned 0;", "", {});
  accRegs = tie(accRegs);

  Value groupID = b.create<arith::DivUIOp>(loc, lane, index(4));
  Value threadInGroup = b.create<arith::RemUIOp>(loc, lane, index(4));
  Value warpRowBase = b.create<arith::MulIOp>(loc, warp, index(16));
  Value row0 = b.create<arith::AddIOp>(loc, warpRowBase, groupID);
  Value row1 = b.create<arith::AddIOp>(loc, row0, index(8));
  Value colBase0 = b.create<arith::MulIOp>(loc, threadInGroup, index(2));
  Value colBase1 = b.create<arith::AddIOp>(loc, colBase0, index(1));

  for (int64_t tm = 0; tm < tiles; ++tm) {
    Value tileRowOffset = index(tm * 64);
    Value r0 = b.create<arith::AddIOp>(loc, tileRowOffset, row0);
    Value r1 = b.create<arith::AddIOp>(loc, tileRowOffset, row1);

    for (int64_t c0 = 0; c0 < n; c0 += 8) {
      int64_t regBase = tm * regsPerTile + (c0 / 8) * 4;
      Value cOffset = index(c0);
      Value col0 = b.create<arith::AddIOp>(loc, cOffset, colBase0);
      Value col1 = b.create<arith::AddIOp>(loc, cOffset, colBase1);
      std::array<std::tuple<Value, Value, Value>, 4> coords = {{
          {r0, col0, accRegs[regBase + 0]},
          {r0, col1, accRegs[regBase + 1]},
          {r1, col0, accRegs[regBase + 2]},
          {r1, col1, accRegs[regBase + 3]},
      }};

      for (auto [row, col, sum] : coords) {
        Value insideN = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult,
                                                col, index(n));
        auto ifInBounds =
            b.create<scf::IfOp>(loc, insideN, /*withElseRegion=*/false);
        OpBuilder ib =
            OpBuilder::atBlockTerminator(&ifInBounds.getThenRegion().front());
        Value old =
            ib.create<memref::LoadOp>(loc, op.getAcc(), ValueRange{row, col});
        Value toStore = sum;
        if (op.getAccumulate()) {
          toStore = ib.create<arith::AddFOp>(loc, old, sum);
        }
        ib.create<memref::StoreOp>(loc, toStore, op.getAcc(),
                                   ValueRange{row, col});
      }
    }
  }
}

/// A scaled lane matmul on the tensor cores of the B200, with `tcgen05`. Every
/// lane of the block of 128 runs this, and these are the rules that the B200
/// SASS notes found on silicon for `kind::f16`:
/// - The lanes copy `lhs` and `rhs` into shared memory as the tensor core
///   reads them: two `e2m1` values to a byte, the first in the low bits,
///   K-major rows of 128 bytes with the 128-byte swizzle (16-byte chunk c of
///   row r goes to chunk c ^ (r % 8)), 8 rows to 1024 bytes, and 256 values of
///   k to a group of rows. A `fence.proxy.async` makes the copy visible to the
///   tensor core.
/// - Warp 0 alone allocates and frees the tensor memory, and thread 0 makes an
///   mbarrier that one commit ends.
/// - Each warp writes the scales into its own 32 lanes of tensor memory with
///   `tcgen05.st`, because the tensor core reads them from every 32 lanes.
///   Lane l of column c holds row `32 * c + l` of `lhs_scale`, or column
///   `32 * c + l` of `rhs_scale`, one scale per byte.
/// - Thread 0 issues one `tcgen05.mma` for each 64 values of k, the first one
///   from 0, and commits them to the mbarrier.
/// - Warp 0 waits for the mbarrier, a bounded number of times, and stops the
///   kernel with `trap` if it waits too long. The other warps wait at a block
///   barrier. Then lane l of warp w reads row `32 * w + l` of the sums with
///   `tcgen05.ld`, adds the old value, and stores it to `acc`.
static void expandLaneMatmulScaledWithTcgen05(OpBuilder &b,
                                              vx::LaneMatmulScaledOp op,
                                              const Tcgen05Mma &mma) {
  Location loc = op.getLoc();
  MLIRContext *ctx = b.getContext();
  Type i8 = b.getI8Type(), i32 = b.getI32Type(), i64 = b.getI64Type();
  auto acc = cast<MemRefType>(op.getAcc().getType());
  int64_t m = acc.getDimSize(0), n = acc.getDimSize(1);
  int64_t k = cast<MemRefType>(op.getLhs().getType()).getDimSize(1);
  int64_t steps = k / 64, groups = (k + 255) / 256;
  auto [columns, scaleStart] = tcgen05Columns(n, steps);
  auto index = [&](int64_t v) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, v);
  };
  auto int32 = [&](OpBuilder &nb, Location l, int64_t v) -> Value {
    return nb.create<arith::ConstantIntOp>(l, i32, v);
  };
  auto ptx = [&](OpBuilder &nb, Location l, StringRef text,
                 StringRef constraints, ValueRange operands) {
    lanePtx(nb, l, text, constraints, operands);
  };
  auto syncBlock = [&](OpBuilder &nb, Location l) {
    ptx(nb, l, "tcgen05.fence::before_thread_sync;", "", {});
    nb.create<gpu::BarrierOp>(l);
    ptx(nb, l, "tcgen05.fence::after_thread_sync;", "", {});
  };
  // Shared memory, at the start of the kernel: the copies of the tiles, the
  // address that the allocation gives, and the mbarrier.
  auto func = op->getParentOfType<gpu::GPUFuncOp>();
  OpBuilder entry(&func.getBody().front(), func.getBody().front().begin());
  auto shared = [&](int64_t count, Type elem, int64_t align) -> Value {
    return entry.create<memref::AllocaOp>(
        loc,
        MemRefType::get({count}, elem, MemRefLayoutAttrInterface{},
                        entry.getI64IntegerAttr(3)),
        entry.getI64IntegerAttr(align));
  };
  int64_t lhsBytes = groups * m * 128, rhsBytes = groups * n * 128;
  Value lhsCopy = shared(lhsBytes, i8, 1024);
  Value rhsCopy = shared(rhsBytes, i8, 1024);
  Value slot = shared(1, i32, 16);
  Value barrier = shared(1, i64, 8);

  Value tid =
      b.create<gpu::ThreadIdOp>(loc, b.getIndexType(), gpu::Dimension::x);
  Value warp = b.create<arith::DivUIOp>(loc, tid, index(32));
  Value lane = b.create<arith::RemUIOp>(loc, tid, index(32));
  Value warpZero =
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, warp, index(0));

  // The 4 bits of an `e2m1` value, in an i8.
  auto nibble = [&](OpBuilder &nb, Location l, Value v) -> Value {
    Value bits = nb.create<arith::ExtUIOp>(
        l, i8, nb.create<arith::BitcastOp>(l, nb.getIntegerType(4), v));
    return nb.create<arith::AndIOp>(
        l, bits, nb.create<arith::ConstantIntOp>(l, i8, 0xF));
  };
  // Copies a tile of `rows` rows into `copy`. Row r, value kk of the tile is
  // `at(r, kk)`.
  auto copyTile =
      [&](Value copy, int64_t rows,
          function_ref<Value(OpBuilder &, Location, Value, Value)> at) {
        int64_t bytes = groups * rows * 128;
        b.create<scf::ForOp>(
            loc, tid, index(bytes), index(128), ValueRange{},
            [&](OpBuilder &nb, Location l, Value e, ValueRange) {
              Value group = nb.create<arith::DivUIOp>(l, e, index(rows * 128));
              Value rest = nb.create<arith::RemUIOp>(l, e, index(rows * 128));
              Value r = nb.create<arith::DivUIOp>(l, rest, index(128));
              Value byte = nb.create<arith::RemUIOp>(l, rest, index(128));
              Value kk = nb.create<arith::AddIOp>(
                  l, nb.create<arith::MulIOp>(l, group, index(256)),
                  nb.create<arith::MulIOp>(l, byte, index(2)));
              // A byte past the end of k holds zeros.
              Value inside = nb.create<arith::CmpIOp>(
                  l, arith::CmpIPredicate::ult, kk, index(k));
              Value safe = nb.create<arith::SelectOp>(l, inside, kk, index(0));
              Value low = nibble(nb, l, at(nb, l, r, safe));
              Value high = nibble(
                  nb, l,
                  at(nb, l, r, nb.create<arith::AddIOp>(l, safe, index(1))));
              Value pair = nb.create<arith::OrIOp>(
                  l, low,
                  nb.create<arith::ShLIOp>(
                      l, high, nb.create<arith::ConstantIntOp>(l, i8, 4)));
              pair = nb.create<arith::SelectOp>(
                  l, inside, pair, nb.create<arith::ConstantIntOp>(l, i8, 0));
              // The 128-byte swizzle: chunk c of row r goes to chunk c ^ (r %
              // 8).
              Value chunk = nb.create<arith::XOrIOp>(
                  l, nb.create<arith::DivUIOp>(l, byte, index(16)),
                  nb.create<arith::RemUIOp>(l, r, index(8)));
              Value place = nb.create<arith::AddIOp>(
                  l,
                  nb.create<arith::AddIOp>(
                      l, nb.create<arith::MulIOp>(l, group, index(rows * 128)),
                      nb.create<arith::MulIOp>(l, r, index(128))),
                  nb.create<arith::AddIOp>(
                      l, nb.create<arith::MulIOp>(l, chunk, index(16)),
                      nb.create<arith::RemUIOp>(l, byte, index(16))));
              nb.create<memref::StoreOp>(l, pair, copy, ValueRange{place});
              nb.create<scf::YieldOp>(l);
            });
      };
  copyTile(lhsCopy, m, [&](OpBuilder &nb, Location l, Value r, Value kk) {
    return nb.create<memref::LoadOp>(l, op.getLhs(), ValueRange{r, kk})
        .getResult();
  });
  copyTile(rhsCopy, n, [&](OpBuilder &nb, Location l, Value c, Value kk) {
    return nb.create<memref::LoadOp>(l, op.getRhs(), ValueRange{kk, c})
        .getResult();
  });
  ptx(b, loc, "fence.proxy.async.shared::cta;", "", {});

  // Warp 0 allocates the tensor memory, and thread 0 makes the mbarrier.
  Value slotAt = laneAddress(b, loc, slot);
  Value barrierAt = laneAddress(b, loc, barrier);
  auto onWarpZero = [&](function_ref<void(OpBuilder &)> body) {
    auto inWarp = b.create<scf::IfOp>(loc, warpZero, /*withElseRegion=*/false);
    OpBuilder wb =
        OpBuilder::atBlockTerminator(&inWarp.getThenRegion().front());
    body(wb);
  };
  onWarpZero([&](OpBuilder &wb) {
    ptx(wb, loc,
        "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], " +
            std::to_string(columns) + ";",
        "l", {slotAt});
  });
  onThreadZero(b, loc, [&](OpBuilder &t) {
    ptx(t, loc, "mbarrier.init.shared::cta.b64 [$0], 1;", "l", {barrierAt});
    ptx(t, loc, "fence.mbarrier_init.release.cluster;", "", {});
  });
  syncBlock(b, loc);
  Value base = b.create<memref::LoadOp>(loc, slot, ValueRange{index(0)});
  // The address of the 32 lanes of this warp: the lane in bits 31-16.
  Value warpBase = b.create<arith::AddIOp>(
      loc, base,
      b.create<arith::ShLIOp>(
          loc,
          b.create<arith::MulIOp>(loc,
                                  b.create<arith::IndexCastOp>(loc, i32, warp),
                                  int32(b, loc, 32)),
          int32(b, loc, 16)));

  // The scales, into tensor memory. A register holds the scales of one row or
  // column for one step, the first in the low bits. An `f8E4M3FN` scale loses
  // its sign bit, as the loops on the host read it.
  auto packScales = [&](ArrayRef<Value> values) -> Value {
    Value word;
    for (auto [e, v] : llvm::enumerate(values)) {
      Value part = b.create<arith::BitcastOp>(loc, i8, v);
      if (isa<Float8E4M3FNType>(v.getType()))
        part = b.create<arith::AndIOp>(
            loc, part, b.create<arith::ConstantIntOp>(loc, i8, 0x7F));
      part = b.create<arith::ExtUIOp>(loc, i32, part);
      if (e)
        part = b.create<arith::ShLIOp>(loc, part, int32(b, loc, 8 * e));
      word = word ? b.create<arith::OrIOp>(loc, word, part).getResult() : part;
    }
    return word;
  };
  int64_t rhsColumns = llvm::PowerOf2Ceil((n + 31) / 32);
  auto store = [&](Value at, ArrayRef<Value> regs) {
    std::string list, constraints = "r";
    for (size_t r = 0; r < regs.size(); ++r) {
      list += (r ? ", $" : "$") + std::to_string(r + 1);
      constraints += ",r";
    }
    SmallVector<Value> operands = {at};
    llvm::append_range(operands, regs);
    ptx(b, loc,
        "tcgen05.st.sync.aligned.32x32b.x" + std::to_string(regs.size()) +
            ".b32 [$0], {" + list + "};",
        constraints, operands);
  };
  for (int64_t i = 0; i < steps; ++i) {
    SmallVector<Value> lhsRegs, rhsRegs;
    for (int64_t c = 0; c < 4; ++c) {
      Value row = b.create<arith::AddIOp>(loc, lane, index(32 * c));
      SmallVector<Value> values;
      for (int64_t j = 0; j < mma.scales; ++j)
        values.push_back(b.create<memref::LoadOp>(
            loc, op.getLhsScale(), ValueRange{row, index(i * mma.scales + j)}));
      lhsRegs.push_back(packScales(values));
    }
    for (int64_t c = 0; c < rhsColumns; ++c) {
      Value col = b.create<arith::AddIOp>(loc, lane, index(32 * c));
      Value inside = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult,
                                             col, index(n));
      Value safe = b.create<arith::SelectOp>(loc, inside, col, index(0));
      SmallVector<Value> values;
      for (int64_t j = 0; j < mma.scales; ++j)
        values.push_back(b.create<memref::LoadOp>(
            loc, op.getRhsScale(),
            ValueRange{index(i * mma.scales + j), safe}));
      rhsRegs.push_back(b.create<arith::SelectOp>(
          loc, inside, packScales(values), int32(b, loc, 0)));
    }
    Value lhsAt = b.create<arith::AddIOp>(loc, warpBase,
                                          int32(b, loc, scaleStart + 32 * i));
    store(lhsAt, lhsRegs);
    store(b.create<arith::AddIOp>(loc, lhsAt, int32(b, loc, 16)), rhsRegs);
  }
  ptx(b, loc, "tcgen05.wait::st.sync.aligned;", "", {});
  syncBlock(b, loc);

  // Thread 0 issues the matmuls, and commits them to the mbarrier. Shared
  // memory descriptor: the address >> 4 in bits 0-13, 16 bytes between core
  // matrices along k (bits 16-29), 1024 bytes between groups of 8 rows (bits
  // 32-45), version 1 (bit 46), and the 128-byte swizzle (bits 61-63).
  Value lhsAt = laneAddress(b, loc, lhsCopy);
  Value rhsAt = laneAddress(b, loc, rhsCopy);
  onThreadZero(b, loc, [&](OpBuilder &t) {
    auto descriptor = [&](Value at, int64_t offset) -> Value {
      Value address = t.create<arith::AddIOp>(
          loc, at, t.create<arith::ConstantIntOp>(loc, i64, offset));
      Value field = t.create<arith::AndIOp>(
          loc,
          t.create<arith::ShRUIOp>(loc, address,
                                   t.create<arith::ConstantIntOp>(loc, i64, 4)),
          t.create<arith::ConstantIntOp>(loc, i64, 0x3FFF));
      return t.create<arith::OrIOp>(
          loc, field,
          t.create<arith::ConstantIntOp>(loc, i64, 0x4000404000010000LL));
    };
    Value idesc = t.create<arith::ConstantIntOp>(loc, i32, mma.idesc);
    for (int64_t i = 0; i < steps; ++i) {
      int64_t within = (i % 4) * 32;
      Value scaleAt = t.create<arith::AddIOp>(
          loc, base,
          t.create<arith::ConstantIntOp>(loc, i32, scaleStart + 32 * i));
      ptx(t, loc,
          "{ .reg .pred p; setp.ne.b32 p, $6, 0; "
          "tcgen05.mma.cta_group::1.kind::" +
              mma.kind + " [$0], $1, $2, $3, [$4], [$5], p; }",
          "r,l,l,r,r,r,r",
          {base, descriptor(lhsAt, (i / 4) * m * 128 + within),
           descriptor(rhsAt, (i / 4) * n * 128 + within), idesc, scaleAt,
           t.create<arith::AddIOp>(
               loc, scaleAt, t.create<arith::ConstantIntOp>(loc, i32, 16)),
           t.create<arith::ConstantIntOp>(loc, i32, i ? 1 : 0)});
    }
    ptx(t, loc,
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster."
        "b64 [$0];",
        "l", {barrierAt});
  });

  // Warp 0 waits for the commit, at most 2^24 times, and stops the kernel if
  // the matmuls never end. The other warps wait at the block barrier.
  onWarpZero([&](OpBuilder &wb) {
    auto loop = wb.create<scf::WhileOp>(
        loc, TypeRange{i32, i32},
        ValueRange{int32(wb, loc, 0), int32(wb, loc, 0)},
        [&](OpBuilder &cb, Location l, ValueRange args) {
          Value waiting = cb.create<arith::AndIOp>(
              l,
              cb.create<arith::CmpIOp>(l, arith::CmpIPredicate::eq, args[0],
                                       int32(cb, l, 0)),
              cb.create<arith::CmpIOp>(l, arith::CmpIPredicate::ult, args[1],
                                       int32(cb, l, 1 << 24)));
          cb.create<scf::ConditionOp>(l, waiting, args);
        },
        [&](OpBuilder &cb, Location l, ValueRange args) {
          Value ended =
              cb.create<LLVM::InlineAsmOp>(
                    l, i32, ValueRange{barrierAt},
                    "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 "
                    "p, [$1], 0; selp.u32 $0, 1, 0, p; }",
                    "=r,l", /*has_side_effects=*/true,
                    /*is_align_stack=*/false,
                    LLVM::tailcallkind::TailCallKind::None,
                    LLVM::AsmDialectAttr(), ArrayAttr())
                  .getResult(0);
          cb.create<scf::YieldOp>(
              l, ValueRange{ended, cb.create<arith::AddIOp>(l, args[1],
                                                            int32(cb, l, 1))});
        });
    auto never = wb.create<scf::IfOp>(
        loc,
        wb.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                                 loop.getResult(0), int32(wb, loc, 0)),
        /*withElseRegion=*/false);
    OpBuilder nb = OpBuilder::atBlockTerminator(&never.getThenRegion().front());
    ptx(nb, loc, "trap;", "", {});
  });
  syncBlock(b, loc);

  // Lane l of warp w reads row 32 w + l of the sums, 8 columns at a time.
  Value row = b.create<arith::AddIOp>(
      loc, b.create<arith::MulIOp>(loc, warp, index(32)), lane);
  Type eight = LLVM::LLVMStructType::getLiteral(ctx, SmallVector<Type>(8, i32));
  for (int64_t c0 = 0; c0 < n; c0 += 8) {
    Value sums =
        b.create<LLVM::InlineAsmOp>(
             loc, eight,
             ValueRange{
                 b.create<arith::AddIOp>(loc, warpBase, int32(b, loc, c0))},
             "tcgen05.ld.sync.aligned.32x32b.x8.b32 {$0, $1, $2, $3, $4, $5, "
             "$6, $7}, [$8];",
             "=r,=r,=r,=r,=r,=r,=r,=r,r", /*has_side_effects=*/true,
             /*is_align_stack=*/false, LLVM::tailcallkind::TailCallKind::None,
             LLVM::AsmDialectAttr(), ArrayAttr())
            .getResult(0);
    ptx(b, loc, "tcgen05.wait::ld.sync.aligned;", "", {});
    for (int64_t j = 0; j < 8; ++j) {
      Value sum = b.create<arith::BitcastOp>(
          loc, b.getF32Type(), b.create<LLVM::ExtractValueOp>(loc, sums, j));
      Value col = index(c0 + j);
      Value old =
          b.create<memref::LoadOp>(loc, op.getAcc(), ValueRange{row, col});
      b.create<memref::StoreOp>(loc, b.create<arith::AddFOp>(loc, old, sum),
                                op.getAcc(), ValueRange{row, col});
    }
  }

  // Every lane has read its sums, so warp 0 frees the tensor memory. The block
  // barrier also lets each lane read what the others stored.
  syncBlock(b, loc);
  onWarpZero([&](OpBuilder &wb) {
    ptx(wb, loc,
        "tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, " +
            std::to_string(columns) + ";",
        "r", {base});
  });
}

/// Whether the Metal printer can print a lane matmul with the simdgroup
/// matrices of the Apple GPU: an f32 result, f32 or f16 tiles in shared
/// memory, static sizes that are multiples of 8, and rows whose elements are
/// next to each other (src/dialect/MetalImage.cpp, `laneMatmul`).
static bool fitsSimdgroupMatrices(vx::LaneMatmulOp op) {
  auto fits = [](Value v, bool result) {
    auto t = cast<MemRefType>(v.getType());
    Type elem = t.getElementType();
    auto space = dyn_cast_or_null<IntegerAttr>(t.getMemorySpace());
    SmallVector<int64_t> strides;
    int64_t offset;
    return t.getRank() == 2 && t.hasStaticShape() &&
           (elem.isF32() || (!result && elem.isF16())) && space &&
           space.getInt() == 3 &&
           succeeded(t.getStridesAndOffset(strides, offset)) &&
           strides[1] == 1 && t.getDimSize(0) % 8 == 0 &&
           t.getDimSize(1) % 8 == 0 && t.getDimSize(1) > 0;
  };
  return fits(op.getAcc(), true) && fits(op.getLhs(), false) &&
         fits(op.getRhs(), false);
}

static bool startsAtMultipleOf(Value tile, int64_t n);

/// Collects the allocas that `buffer` views, through views, the base buffer of
/// their metadata, and a choice of two buffers. Returns false when one of them
/// is not an alloca.
static bool allocasBehind(Value buffer,
                          SmallVectorImpl<memref::AllocaOp> &out) {
  if (auto meta = buffer.getDefiningOp<memref::ExtractStridedMetadataOp>())
    return allocasBehind(meta.getSource(), out);
  if (auto pick = buffer.getDefiningOp<arith::SelectOp>())
    return allocasBehind(pick.getTrueValue(), out) &&
           allocasBehind(pick.getFalseValue(), out);
  if (Operation *def = buffer.getDefiningOp();
      isa_and_nonnull<memref::ReinterpretCastOp, memref::SubViewOp,
                      memref::CastOp>(def))
    return allocasBehind(def->getOperand(0), out);
  auto alloca = buffer.getDefiningOp<memref::AllocaOp>();
  if (alloca)
    out.push_back(alloca);
  return alloca != nullptr;
}

/// The one alloca that `buffer` views, or null. A choice of two buffers gives
/// null.
static memref::AllocaOp allocaBehind(Value buffer) {
  SmallVector<memref::AllocaOp> allocas;
  if (!allocasBehind(buffer, allocas) || allocas.size() != 1)
    return nullptr;
  return allocas.front();
}

/// Whether the index `v` is a multiple of `n`: a constant, the offset or a
/// static stride of a view that is one, or a sum or product of such values.
static bool knownMultipleOf(OpFoldResult v, int64_t n) {
  if (std::optional<int64_t> c = getConstantIntValue(v))
    return *c % n == 0;
  Operation *def = cast<Value>(v).getDefiningOp();
  if (auto meta = dyn_cast_or_null<memref::ExtractStridedMetadataOp>(def)) {
    if (v == OpFoldResult(meta.getOffset()))
      return startsAtMultipleOf(meta.getSource(), n);
    SmallVector<int64_t> strides;
    int64_t offset;
    if (failed(cast<MemRefType>(meta.getSource().getType())
                   .getStridesAndOffset(strides, offset)))
      return false;
    for (auto [stride, value] : llvm::zip(strides, meta.getStrides()))
      if (v == OpFoldResult(value))
        return !ShapedType::isDynamic(stride) && stride % n == 0;
    return false;
  }
  if (auto mul = dyn_cast_or_null<arith::MulIOp>(def))
    return knownMultipleOf(mul.getLhs(), n) || knownMultipleOf(mul.getRhs(), n);
  if (auto add = dyn_cast_or_null<arith::AddIOp>(def))
    return knownMultipleOf(add.getLhs(), n) && knownMultipleOf(add.getRhs(), n);
  if (auto cast = dyn_cast_or_null<arith::IndexCastOp>(def))
    return knownMultipleOf(cast.getIn(), n);
  return false;
}

/// Whether the view `tile` of an alloca starts a multiple of `n` elements
/// after the start of the alloca.
static bool startsAtMultipleOf(Value tile, int64_t n) {
  Operation *def = tile.getDefiningOp();
  if (isa_and_nonnull<memref::AllocaOp>(def))
    return true;
  if (auto cast = dyn_cast_or_null<memref::CastOp>(def))
    return startsAtMultipleOf(cast.getSource(), n);
  if (auto pick = dyn_cast_or_null<arith::SelectOp>(def))
    return startsAtMultipleOf(pick.getTrueValue(), n) &&
           startsAtMultipleOf(pick.getFalseValue(), n);
  // The offset of a reinterpret cast counts from the start of the alloca.
  SmallVector<memref::AllocaOp> allocas;
  if (auto view = dyn_cast_or_null<memref::ReinterpretCastOp>(def))
    return allocasBehind(view.getSource(), allocas) &&
           knownMultipleOf(view.getMixedOffsets()[0], n);
  if (auto view = dyn_cast_or_null<memref::SubViewOp>(def)) {
    SmallVector<int64_t> strides;
    int64_t offset;
    if (failed(view.getSourceType().getStridesAndOffset(strides, offset)) ||
        !startsAtMultipleOf(view.getSource(), n))
      return false;
    for (auto [at, stride] : llvm::zip(view.getMixedOffsets(), strides))
      if (ShapedType::isDynamic(stride) ||
          (stride % n && !knownMultipleOf(at, n)))
        return false;
    return true;
  }
  return false;
}

/// Whether `ldmatrix` can read `tile`: a 2-D tile of 16-bit elements in
/// shared memory, in rows of 16-byte multiples that start at a multiple of 16
/// bytes.
static bool ldmatrixFits(Value tile) {
  auto type = cast<MemRefType>(tile.getType());
  auto space = dyn_cast_or_null<IntegerAttr>(type.getMemorySpace());
  SmallVector<int64_t> strides;
  int64_t offset;
  return type.getRank() == 2 && type.getElementTypeBitWidth() == 16 && space &&
         space.getInt() == 3 &&
         succeeded(type.getStridesAndOffset(strides, offset)) &&
         strides[1] == 1 && !ShapedType::isDynamic(strides[0]) &&
         strides[0] % 8 == 0 && startsAtMultipleOf(tile, 8);
}

/// A lane matmul on the tensor cores. Each 16 x 8 piece of `acc` is one chain
/// of `mma.sync`, one for each 16 columns of `lhs` (`m16n8k16`), or for each
/// 32 columns of fp8 tiles (`m16n8k32`). Lane `l` holds the elements of row
/// `l / 4` and `l / 4 + 8`, and of the columns `2 * (l % 4)` and the one after.
/// Each register of an input holds 2 elements of 16 bits or 4 of 8 bits that
/// are next to each other in K. When `ldmatrixFits` accepts a tile, `ldmatrix`
/// loads its fragments, transposed for `rhs`, and otherwise each lane loads its
/// elements one at a time. When `elem` is f16 and a tile is fp8, each lane
/// converts two fp8 elements to f16 with one `cvt.rn.f16x2`. The tensor core
/// adds the products in an order of its own, so the last bits can differ from
/// the expansion on the host.
///
/// A sum over K gives the same result in any order of K, if both tiles use
/// that order. So when `lhs` does not use `ldmatrix`, a lane takes its columns
/// of K for t `mma.sync` from 16 bytes next to each other in a row of `lhs`,
/// and one vector load reads them. With r elements in one register, lane `l`
/// takes the 2 * r * t columns from `(l % 4) * 2 * r * t` in each 8 * r * t
/// columns. When K is not a multiple of 8 * r * t, t is smaller. When
/// `rhs` uses `ldmatrix`, each lane gives it the row of K in that order. This
/// puts the rows of one `ldmatrix` further apart in shared memory, with more
/// bank conflicts, so it happens only when `lhs` is not in shared memory.
static void expandLaneMatmulWithMma(OpBuilder &b, vx::LaneMatmulOp op,
                                    Type elem, Value fragments = {}) {
  Location loc = op.getLoc();
  MLIRContext *ctx = b.getContext();
  Type f32 = b.getF32Type(), i32 = b.getI32Type();
  bool fp8 = isMmaFp8(elem);
  unsigned bits = elem.getIntOrFloatBitWidth();
  // The elements in one register, and the columns of `lhs` in one `mma.sync`.
  int64_t perRegister = 32 / bits, depthStep = fp8 ? 32 : 16;
  auto acc = cast<MemRefType>(op.getAcc().getType());
  int64_t m = acc.getDimSize(0), n = acc.getDimSize(1);
  int64_t k = cast<MemRefType>(op.getLhs().getType()).getDimSize(1);
  auto index = [&](int64_t v) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, v);
  };
  Value tid =
      b.create<gpu::ThreadIdOp>(loc, b.getIndexType(), gpu::Dimension::x);
  Value lane = b.create<arith::RemUIOp>(loc, tid, index(32));
  Value group = b.create<arith::DivUIOp>(loc, lane, index(4));
  Value quad = b.create<arith::RemUIOp>(loc, lane, index(4));
  Value pair = b.create<arith::MulIOp>(loc, quad, index(2));
  bool lhsLdmatrix = ldmatrixFits(op.getLhs());
  bool rhsLdmatrix = ldmatrixFits(op.getRhs());
  auto lhsSpace = dyn_cast_or_null<IntegerAttr>(
      cast<MemRefType>(op.getLhs().getType()).getMemorySpace());
  bool lhsShared = lhsSpace && lhsSpace.getInt() == 3;
  // The `mma.sync` that take their columns of K from one run of a lane, at
  // most 16 bytes of `lhs`. With 0, the lane keeps the order of K that
  // `ldmatrix` needs.
  int64_t lhsBits =
      cast<MemRefType>(op.getLhs().getType()).getElementTypeBitWidth();
  assert(lhsBits >= 8 && "a tile of the tensor cores has bytes");
  int64_t together = 0;
  if (!lhsLdmatrix && !(rhsLdmatrix && lhsShared)) {
    together = 16 * 8 / (2 * perRegister * lhsBits);
    while (together > 1 && k % (depthStep * together))
      together /= 2;
  }
  int64_t steps = std::max<int64_t>(together, 1);
  // The first column of K of this lane in each half of a `mma.sync`, and the
  // distance to its first column in the second half.
  Value first = b.create<arith::MulIOp>(
      loc, quad, index(together ? 2 * together * perRegister : perRegister));
  Value zero = index(0), one = index(1), eight = index(8);
  Value half = index(together ? perRegister : depthStep / 2);
  // With `together`, one vector load reads a run, when the row is contiguous.
  auto lhsType = cast<MemRefType>(op.getLhs().getType());
  SmallVector<int64_t> lhsStrides;
  int64_t lhsOffset;
  bool lhsRuns =
      together &&
      succeeded(lhsType.getStridesAndOffset(lhsStrides, lhsOffset)) &&
      lhsStrides[1] == 1;
  bool lhsWidens = isMmaFp8(lhsType.getElementType()) && !fp8;
  auto runType =
      VectorType::get({2 * perRegister * steps}, lhsType.getElementType());
  Value zeroF =
      b.create<arith::ConstantFloatOp>(loc, b.getF32Type(), APFloat(0.0f));
  // The elements in one register, the first in the low bits. f16 goes to the
  // tensor core as `vector<2xf16>`, and bf16 and fp8 as `i32`.
  auto pack = [&](OpBuilder &nb, Location l, ArrayRef<Value> values) -> Value {
    Type narrow = nb.getIntegerType(bits);
    Value word;
    for (auto [e, v] : llvm::enumerate(values)) {
      Value part = nb.create<arith::ExtUIOp>(
          l, i32, nb.create<arith::BitcastOp>(l, narrow, v));
      if (e)
        part = nb.create<arith::ShLIOp>(
            l, part, nb.create<arith::ConstantIntOp>(l, i32, e * bits));
      word = word ? nb.create<arith::OrIOp>(l, word, part).getResult() : part;
    }
    if (elem.isF16())
      return nb.create<LLVM::BitcastOp>(l, VectorType::get({2}, elem), word);
    return word;
  };
  // Two fp8 elements as the two f16 halves of a register, the first in the low
  // half. f16 holds each fp8 value exactly. The LLVM intrinsic of
  // `cvt.rn.f16x2` from fp8 needs PTX 7.8.
  auto widen = [&](OpBuilder &nb, Location l, ArrayRef<Value> values) -> Value {
    Type i8 = nb.getI8Type(), i16 = nb.getI16Type();
    auto byte = [&](Value v) -> Value {
      return nb.create<arith::ExtUIOp>(l, i16,
                                       nb.create<arith::BitcastOp>(l, i8, v));
    };
    Value pair = nb.create<arith::OrIOp>(
        l, byte(values[0]),
        nb.create<arith::ShLIOp>(l, byte(values[1]),
                                 nb.create<arith::ConstantIntOp>(l, i16, 8)));
    StringRef intrinsic = isa<Float8E4M3FNType>(values[0].getType())
                              ? "llvm.nvvm.e4m3x2.to.f16x2.rn"
                              : "llvm.nvvm.e5m2x2.to.f16x2.rn";
    needPtx(op, 78);
    return nb
        .create<LLVM::CallIntrinsicOp>(l, VectorType::get({2}, elem),
                                       nb.getStringAttr(intrinsic),
                                       ValueRange{pair})
        .getResult(0);
  };
  // Register `r` of a lane from `run`, its columns of K in a row of `lhs`.
  auto fromRun = [&](OpBuilder &nb, Location l, Value run, int64_t r) -> Value {
    if (lhsWidens) {
      SmallVector<Value> values;
      for (int64_t e = 0; e < perRegister; ++e)
        values.push_back(
            nb.create<vector::ExtractOp>(l, run, r * perRegister + e));
      return widen(nb, l, values);
    }
    Value words =
        nb.create<vector::BitCastOp>(l, VectorType::get({2 * steps}, i32), run);
    Value word = nb.create<vector::ExtractOp>(l, words, r);
    if (elem.isF16())
      return nb.create<LLVM::BitcastOp>(l, VectorType::get({2}, elem), word);
    return word;
  };
  auto add = [&](OpBuilder &nb, Location l, Value x, Value y) -> Value {
    return nb.create<arith::AddIOp>(l, x, y);
  };
  // For `ldmatrix`, lane `l` gives the address of row `l % 16` of a 16 x 16
  // part of `lhs`, at column 8 for the lanes from 16 on. In `rhs` it gives
  // the same row, and `.trans` turns the rows of K into the columns of B.
  Value row16 = b.create<arith::RemUIOp>(loc, lane, index(16));
  Value half8 = b.create<arith::MulIOp>(
      loc, b.create<arith::DivUIOp>(loc, lane, index(16)), index(8));
  auto ldmatrix = [&](OpBuilder &nb, Location l, Value tile, Value i, Value j,
                      int32_t num, bool transpose) -> SmallVector<Value> {
    Value loaded =
        nb.create<nvgpu::LdMatrixOp>(l, VectorType::get({num, 2}, elem), tile,
                                     ValueRange{i, j}, transpose, num);
    SmallVector<Value> regs;
    for (int64_t r = 0; r < num; ++r) {
      Value pair = nb.create<vector::ExtractOp>(l, loaded, r);
      regs.push_back(elem.isF16() ? pair
                                  : nb.create<LLVM::BitcastOp>(l, i32, pair));
    }
    return regs;
  };
  Type result = LLVM::LLVMStructType::getLiteral(ctx, {f32, f32, f32, f32});
  // `nvvm.mma.sync` refuses fp8, so the fp8 `mma.sync` is a call of its LLVM
  // intrinsic, which needs PTX 8.4.
  std::string fp8Mma;
  if (fp8) {
    StringRef name = isa<Float8E4M3FNType>(elem) ? "e4m3" : "e5m2";
    fp8Mma =
        ("llvm.nvvm.mma.m16n8k32.row.col.f32." + name + "." + name + ".f32")
            .str();
    needPtx(op, 84);
  }
  std::array<NVVM::MMATypes, 2> types = {
      elem.isF16() ? NVVM::MMATypes::f16 : NVVM::MMATypes::bf16,
      elem.isF16() ? NVVM::MMATypes::f16 : NVVM::MMATypes::bf16};
  std::array<NVVM::MMALayout, 2> layouts = {NVVM::MMALayout::row,
                                            NVVM::MMALayout::col};

  // With `fragments`, piece `p` keeps its 4 elements in `fragments[4 * p]`
  // and the 3 after it, and the pieces are unrolled.
  auto piece = [&](OpBuilder &nb, Location l, Value top, Value left,
                   int64_t p) {
    Value row0 = add(nb, l, top, group), row1 = add(nb, l, row0, eight);
    Value col0 = add(nb, l, left, pair), col1 = add(nb, l, col0, one);
    Value col = add(nb, l, left, group);
    SmallVector<std::pair<Value, Value>> place = {
        {row0, col0}, {row0, col1}, {row1, col0}, {row1, col1}};
    SmallVector<Value> start;
    for (auto [e, ij] : llvm::enumerate(place)) {
      auto [i, j] = ij;
      if (fragments)
        start.push_back(nb.create<memref::LoadOp>(
            l, fragments, ValueRange{index(4 * p + e)}));
      else
        start.push_back(
            op.getAccumulate()
                ? nb.create<memref::LoadOp>(l, op.getAcc(), ValueRange{i, j})
                      .getResult()
                : zeroF);
    }
    auto chain = nb.create<scf::ForOp>(
        l, zero, index(k), index(depthStep * steps), start,
        [&](OpBuilder &kb, Location kl, Value depth, ValueRange carried) {
          SmallVector<Value> c(carried);
          // The runs of this lane in `row0` and `row1` of `lhs`.
          SmallVector<Value> runs;
          if (lhsRuns)
            for (Value i : {row0, row1})
              runs.push_back(kb.create<vector::LoadOp>(
                  kl, runType, op.getLhs(),
                  ValueRange{i, add(kb, kl, depth, first)}));
          for (int64_t step = 0; step < steps; ++step) {
            Value kA = add(kb, kl, depth, first);
            if (step)
              kA = add(kb, kl, kA, index(2 * perRegister * step));
            Value kB = add(kb, kl, kA, half);
            // The elements of one register of `lhs` in row `i`, or of `rhs`.
            auto lhs = [&](Value i, Value from) -> Value {
              SmallVector<Value> values;
              for (int64_t e = 0; e < perRegister; ++e)
                values.push_back(kb.create<memref::LoadOp>(
                    kl, op.getLhs(),
                    ValueRange{i, add(kb, kl, from, index(e))}));
              return isMmaFp8(values[0].getType()) && !fp8
                         ? widen(kb, kl, values)
                         : pack(kb, kl, values);
            };
            auto rhs = [&](Value from) -> Value {
              SmallVector<Value> values;
              for (int64_t e = 0; e < perRegister; ++e)
                values.push_back(kb.create<memref::LoadOp>(
                    kl, op.getRhs(),
                    ValueRange{add(kb, kl, from, index(e)), col}));
              return isMmaFp8(values[0].getType()) && !fp8
                         ? widen(kb, kl, values)
                         : pack(kb, kl, values);
            };
            SmallVector<Value> a =
                lhsLdmatrix
                    ? ldmatrix(kb, kl, op.getLhs(), add(kb, kl, top, row16),
                               add(kb, kl, depth, half8), 4,
                               /*transpose=*/false)
                : lhsRuns
                    ? SmallVector<Value>{fromRun(kb, kl, runs[0], 2 * step),
                                         fromRun(kb, kl, runs[1], 2 * step),
                                         fromRun(kb, kl, runs[0], 2 * step + 1),
                                         fromRun(kb, kl, runs[1], 2 * step + 1)}
                    : SmallVector<Value>{lhs(row0, kA), lhs(row1, kA),
                                         lhs(row0, kB), lhs(row1, kB)};
            // The row of `rhs` that this lane gives `ldmatrix`: row `l % 16`
            // of the 16 rows of this `mma.sync`, in the order of K above.
            auto rhsRow = [&]() -> Value {
              if (!together)
                return add(kb, kl, depth, row16);
              assert(perRegister == 2 && "ldmatrix loads 16-bit elements");
              Value inGroup = kb.create<arith::RemUIOp>(kl, row16, index(8));
              Value q = kb.create<arith::DivUIOp>(kl, inGroup, index(2));
              Value e = kb.create<arith::RemUIOp>(kl, row16, index(2));
              Value s = kb.create<arith::DivUIOp>(kl, row16, index(8));
              Value row = add(kb, kl, depth, index(4 * step));
              row = add(kb, kl, row,
                        kb.create<arith::MulIOp>(kl, q, index(4 * steps)));
              row = add(kb, kl, row, kb.create<arith::MulIOp>(kl, s, index(2)));
              return add(kb, kl, row, e);
            };
            SmallVector<Value> bv =
                rhsLdmatrix ? ldmatrix(kb, kl, op.getRhs(), rhsRow(), left, 2,
                                       /*transpose=*/true)
                            : SmallVector<Value>{rhs(kA), rhs(kB)};
            Value sums;
            if (fp8) {
              SmallVector<Value> operands(a);
              llvm::append_range(operands, bv);
              llvm::append_range(operands, c);
              sums = kb.create<LLVM::CallIntrinsicOp>(
                           kl, result, kb.getStringAttr(fp8Mma), operands)
                         .getResult(0);
            } else {
              sums = kb.create<NVVM::MmaOp>(
                           kl, result, a, bv, c, ArrayRef<int64_t>{16, 8, 16},
                           std::nullopt, std::nullopt, types, layouts)
                         .getRes();
            }
            for (int64_t e = 0; e < 4; ++e)
              c[e] = kb.create<LLVM::ExtractValueOp>(kl, sums, e);
          }
          kb.create<scf::YieldOp>(kl, c);
        });
    for (auto [e, ij] : llvm::enumerate(place)) {
      if (fragments)
        nb.create<memref::StoreOp>(l, chain.getResult(e), fragments,
                                   ValueRange{index(4 * p + e)});
      else
        nb.create<memref::StoreOp>(l, chain.getResult(e), op.getAcc(),
                                   ValueRange{ij.first, ij.second});
    }
  };

  if (fragments) {
    // Each piece of the accumulator is one matrix of the lane: the unrolled
    // loop gives it the slot that `moveLaneFragments` moves.
    for (int64_t top = 0; top < m; top += 16)
      for (int64_t left = 0; left < n; left += 8)
        piece(b, loc, index(top), index(left), (top / 16) * (n / 8) + left / 8);
    return;
  }

  Value outerLb = zero;
  Value outerStep = index(16);
  if (!op.getSubgroup()) {
    Value blockDimX =
        b.create<gpu::BlockDimOp>(loc, b.getIndexType(), gpu::Dimension::x);
    Value numWarps = b.create<arith::DivUIOp>(loc, blockDimX, index(32));
    Value warp = b.create<arith::DivUIOp>(loc, tid, index(32));
    outerLb = b.create<arith::MulIOp>(loc, warp, index(16));
    outerStep = b.create<arith::MulIOp>(loc, numWarps, index(16));
  }

  b.create<scf::ForOp>(loc, outerLb, index(m), outerStep, ValueRange{},
                       [&](OpBuilder &nb, Location l, Value top, ValueRange) {
                         nb.create<scf::ForOp>(l, zero, index(n), index(8),
                                               ValueRange{},
                                               [&](OpBuilder &cb, Location cl,
                                                   Value left, ValueRange) {
                                                 piece(cb, cl, top, left, 0);
                                                 cb.create<scf::YieldOp>(cl);
                                               });
                         nb.create<scf::YieldOp>(l);
                       });
}

/// The most f32 registers that a lane gives to the accumulator of one lane
/// matmul in registers: a 64 x 64 tile in a subgroup.
constexpr int64_t laneMatmulFragmentRegisters = 128;

/// The ops that use `v` or a view of it, other than the views themselves.
static void accessesOf(Value v, SmallVectorImpl<Operation *> &out) {
  for (Operation *user : v.getUsers()) {
    if (isa<memref::ReinterpretCastOp, memref::SubViewOp, memref::CastOp>(user))
      accessesOf(user->getResult(0), out);
    else
      out.push_back(user);
  }
}

/// Calls `each` with the slot in `fragments`, the row and the column of each
/// element of an `m` x `n` accumulator that this lane holds, in the order of
/// `expandLaneMatmulWithMma`.
static void forEachLaneFragment(
    OpBuilder &b, Location loc, int64_t m, int64_t n,
    llvm::function_ref<void(Value slot, Value row, Value col)> each) {
  auto index = [&](int64_t v) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, v);
  };
  Value tid =
      b.create<gpu::ThreadIdOp>(loc, b.getIndexType(), gpu::Dimension::x);
  Value lane = b.create<arith::RemUIOp>(loc, tid, index(32));
  Value group = b.create<arith::DivUIOp>(loc, lane, index(4));
  Value pair = b.create<arith::MulIOp>(
      loc, b.create<arith::RemUIOp>(loc, lane, index(4)), index(2));
  int64_t p = 0;
  for (int64_t top = 0; top < m; top += 16)
    for (int64_t left = 0; left < n; left += 8, ++p) {
      Value row0 = b.create<arith::AddIOp>(loc, index(top), group);
      Value row1 = b.create<arith::AddIOp>(loc, row0, index(8));
      Value col0 = b.create<arith::AddIOp>(loc, index(left), pair);
      Value col1 = b.create<arith::AddIOp>(loc, col0, index(1));
      std::pair<Value, Value> place[] = {
          {row0, col0}, {row0, col1}, {row1, col0}, {row1, col1}};
      for (auto [e, ij] : llvm::enumerate(place))
        each(index(4 * p + e), ij.first, ij.second);
    }
}

/// Moves the lane's elements of `acc` between the tile and `fragments`, in the
/// order of `expandLaneMatmulWithMma`: into `fragments` with `fill`, and back
/// to the tile otherwise.
static void moveLaneFragments(OpBuilder &b, Location loc, Value acc,
                              Value fragments, bool fill) {
  auto type = cast<MemRefType>(acc.getType());
  forEachLaneFragment(
      b, loc, type.getDimSize(0), type.getDimSize(1),
      [&](Value slot, Value row, Value col) {
        if (fill)
          b.create<memref::StoreOp>(
              loc, b.create<memref::LoadOp>(loc, acc, ValueRange{row, col}),
              fragments, slot);
        else
          b.create<memref::StoreOp>(
              loc, b.create<memref::LoadOp>(loc, fragments, slot), acc,
              ValueRange{row, col});
      });
}

/// Erases the views of `v` that nothing uses any more.
static void eraseUnusedViews(Value v) {
  for (Operation *user : llvm::make_early_inc_range(v.getUsers())) {
    if (!isa<memref::ReinterpretCastOp, memref::SubViewOp, memref::CastOp,
             memref::ExtractStridedMetadataOp>(user))
      continue;
    for (Value r : user->getResults())
      eraseUnusedViews(r);
    if (user->use_empty())
      user->erase();
  }
}

/// Keeps the accumulator of a tensor-core lane matmul in registers in the
/// whole kernel, and removes its tile in shared memory, when each other use of
/// the tile is a `vx.lane_fill` of it, a `vx.lane_scale_rows` of it, a
/// `vx.lane_copy` out of it, or another such matmul. They take the row of their
/// subgroup (`subgroup_row`) with one type, so each lane holds the same
/// elements of the row in all of them. A fill gives the value that the
/// elements start at, and the next matmul, scale or copy sets the registers to
/// it. A scale multiplies each register by the scale of its row. A copy
/// stores the registers straight to its tensor. Erases the other matmuls
/// and puts them in `expanded`. Returns false, and changes nothing, when the
/// tile has another use.
static bool
expandLaneMatmulWithoutTile(gpu::GPUFuncOp func, vx::LaneMatmulOp op, Type elem,
                            SmallPtrSetImpl<Operation *> &expanded) {
  Region &body = func.getBody();
  Type accType = op.getAcc().getType();
  auto acc = cast<MemRefType>(accType);
  memref::AllocaOp tile = laneCopyTileAlloca(op.getAcc());
  // A matmul that adds to a row of the tile, and reads no other part of it.
  auto addsToRow = [&](vx::LaneMatmulOp m) {
    return m.getAccumulate() && m.getSubgroupRow() && !m.getSerial() &&
           m.getAcc().getType() == accType &&
           laneCopyTileAlloca(m.getAcc()) == tile &&
           laneCopyTileAlloca(m.getLhs()) != tile &&
           laneCopyTileAlloca(m.getRhs()) != tile && mmaElementOf(m) == elem;
  };
  if (!tile || !addsToRow(op) || acc.getRank() != 2 ||
      acc.getNumElements() / 32 > laneMatmulFragmentRegisters ||
      op->getParentRegion() != &body)
    return false;
  SmallVector<Operation *> uses;
  accessesOf(tile.getResult(), uses);
  SmallVector<vx::LaneFillOp> fills;
  SmallVector<vx::LaneScaleRowsOp> scales;
  SmallVector<vx::LaneCopyOp> copies;
  SmallVector<vx::LaneMatmulOp> matmuls = {op};
  for (Operation *use : uses) {
    if (use->getParentRegion() != &body)
      return false;
    auto other = dyn_cast<vx::LaneMatmulOp>(use);
    if (other && addsToRow(other)) {
      if (!llvm::is_contained(matmuls, other))
        matmuls.push_back(other);
      continue;
    }
    auto fill = dyn_cast<vx::LaneFillOp>(use);
    if (fill && fill.getSubgroupRow() && !fill.getSerial() &&
        fill.getTile().getType() == accType) {
      fills.push_back(fill);
      continue;
    }
    auto scale = dyn_cast<vx::LaneScaleRowsOp>(use);
    if (scale && scale.getSubgroupRow() && !scale.getSerial() &&
        scale.getTile().getType() == accType &&
        laneCopyTileAlloca(scale.getScale()) != tile) {
      if (!llvm::is_contained(scales, scale))
        scales.push_back(scale);
      continue;
    }
    auto copy = dyn_cast<vx::LaneCopyOp>(use);
    if (!copy || !copy.getSubgroupRow() || copy.getSerial())
      return false;
    LaneCopyNow c = laneCopyNowOf(copy);
    if (!c.toTensor || c.tile.getType() != accType ||
        laneCopyTileAlloca(c.tensor) == tile)
      return false;
    if (!llvm::is_contained(copies, copy))
      copies.push_back(copy);
  }

  Location loc = op.getLoc();
  OpBuilder b(&body.front(), body.front().begin());
  int64_t count = acc.getNumElements() / 32;
  Type f32 = b.getF32Type();
  Value fragments =
      b.create<memref::AllocaOp>(loc, MemRefType::get({count}, f32));
  Value valid =
      b.create<memref::AllocaOp>(loc, MemRefType::get({}, b.getI1Type()));
  Value start = b.create<memref::AllocaOp>(loc, MemRefType::get({}, f32));
  // The tile starts with no values, so the registers may start at zero.
  b.create<memref::StoreOp>(
      loc, b.create<arith::ConstantIntOp>(loc, b.getI1Type(), 0), valid);
  b.create<memref::StoreOp>(
      loc, b.create<arith::ConstantFloatOp>(loc, b.getF32Type(), APFloat(0.0f)),
      start);
  // When the registers hold the value of the last fill, not yet set.
  auto ready = [&](OpBuilder &rb, Location l) {
    Value set = rb.create<memref::LoadOp>(l, valid);
    auto unset = rb.create<scf::IfOp>(
        l,
        rb.create<arith::XOrIOp>(
            l, set, rb.create<arith::ConstantIntOp>(l, rb.getI1Type(), 1)),
        /*withElseRegion=*/false);
    OpBuilder::InsertionGuard guard(rb);
    rb.setInsertionPoint(unset.getThenRegion().front().getTerminator());
    Value v = rb.create<memref::LoadOp>(l, start);
    for (int64_t s = 0; s < count; ++s)
      rb.create<memref::StoreOp>(
          l, v, fragments, ValueRange{rb.create<arith::ConstantIndexOp>(l, s)});
    rb.create<memref::StoreOp>(
        l, rb.create<arith::ConstantIntOp>(l, rb.getI1Type(), 1), valid);
  };
  for (vx::LaneFillOp fill : fills) {
    OpBuilder fb(fill);
    fb.create<memref::StoreOp>(fill.getLoc(), fill.getValue(), start);
    fb.create<memref::StoreOp>(
        fill.getLoc(),
        fb.create<arith::ConstantIntOp>(fill.getLoc(), fb.getI1Type(), 0),
        valid);
    fill.erase();
  }
  for (vx::LaneScaleRowsOp scale : scales) {
    Location l = scale.getLoc();
    OpBuilder sb(scale);
    ready(sb, l);
    forEachLaneFragment(
        sb, l, acc.getDimSize(0), acc.getDimSize(1),
        [&](Value slot, Value row, Value) {
          Value x = sb.create<memref::LoadOp>(l, fragments, slot);
          Value s = sb.create<memref::LoadOp>(l, scale.getScale(), row);
          sb.create<memref::StoreOp>(l, sb.create<arith::MulFOp>(l, x, s),
                                     fragments, slot);
        });
    scale.erase();
  }
  for (vx::LaneMatmulOp m : matmuls) {
    OpBuilder mb(m);
    ready(mb, m.getLoc());
    expandLaneMatmulWithMma(mb, m, elem, fragments);
    if (m != op) {
      expanded.insert(m);
      m.erase();
    }
  }
  for (vx::LaneCopyOp copy : copies) {
    Location l = copy.getLoc();
    OpBuilder cb(copy);
    ready(cb, l);
    LaneCopyNow c = laneCopyNowOf(copy);
    forEachLaneFragment(
        cb, l, acc.getDimSize(0), acc.getDimSize(1),
        [&](Value slot, Value row, Value col) {
          Value in;
          SmallVector<Value> at;
          // A ValueRange does not own its values. A local array keeps them.
          Value coords[] = {row, col};
          for (auto [d, i] : llvm::enumerate(coords)) {
            Value index = cb.create<arith::AddIOp>(
                l,
                cb.create<arith::IndexCastOp>(l, cb.getIndexType(),
                                              copy.getPlace()[d]),
                i);
            Value inside = cb.create<arith::CmpIOp>(
                l, arith::CmpIPredicate::ult, index,
                cb.create<memref::DimOp>(l, c.tensor, d));
            at.push_back(index);
            in = in ? cb.create<arith::AndIOp>(l, in, inside) : inside;
          }
          auto store = cb.create<scf::IfOp>(l, in, /*withElseRegion=*/false);
          OpBuilder::InsertionGuard guard(cb);
          cb.setInsertionPoint(store.getThenRegion().front().getTerminator());
          cb.create<memref::StoreOp>(
              l, cb.create<memref::LoadOp>(l, fragments, slot), c.tensor, at);
        });
    if (copy.getSubgroup()) {
      auto bar = cb.create<vx::BarrierOp>(l);
      bar->setAttr("subgroup", cb.getUnitAttr());
    } else {
      cb.create<gpu::BarrierOp>(l);
    }
    copy.erase();
  }
  return true;
}

/// The attribute that marks a lane matmul, fill or copy whose accumulator
/// stays in the simdgroup matrices of the Apple GPU. Its value numbers the
/// tile, so that the Metal printer gives each tile its own matrices.
constexpr StringLiteral simdgroupRegistersAttr = "simdgroup_registers";

/// On the Apple GPU, keeps the accumulator of a lane matmul in the simdgroup
/// matrices of each subgroup in the whole kernel, and gives its tile no shared
/// memory, as `expandLaneMatmulWithoutTile` does on the tensor cores. This
/// happens when each other use of the tile is a `vx.lane_fill` of it, a
/// `vx.lane_scale_rows` of it, a `vx.lane_copy` out of it to an f32 tensor of
/// 2 dimensions, or another matmul that adds to it. Each of them takes the row
/// of its subgroup (`subgroup_row`), so each subgroup holds the same row in all
/// of them. Marks them with `simdgroup_registers` = `number`, and leaves them
/// to the Metal printer (src/dialect/MetalImage.cpp). Puts the other matmuls in
/// `marked`. Returns false, and changes nothing, when the tile has another use.
static bool keepSimdgroupSumsInRegisters(vx::LaneMatmulOp op, int64_t number,
                                         SmallPtrSetImpl<Operation *> &marked) {
  Type accType = op.getAcc().getType();
  auto acc = cast<MemRefType>(accType);
  memref::AllocaOp tile = laneCopyTileAlloca(op.getAcc());
  auto addsToRow = [&](vx::LaneMatmulOp m) {
    return m.getAccumulate() && m.getSubgroupRow() && !m.getSerial() &&
           fitsSimdgroupMatrices(m) && m.getAcc().getType() == accType &&
           laneCopyTileAlloca(m.getAcc()) == tile &&
           laneCopyTileAlloca(m.getLhs()) != tile &&
           laneCopyTileAlloca(m.getRhs()) != tile;
  };
  // Each 8 x 8 piece takes 2 registers of each lane.
  if (!tile || !addsToRow(op) || acc.getRank() != 2 ||
      acc.getNumElements() / 32 > laneMatmulFragmentRegisters)
    return false;
  SmallVector<Operation *> uses;
  accessesOf(tile.getResult(), uses);
  SmallVector<Operation *> others;
  for (Operation *use : uses) {
    if (use == op.getOperation())
      continue;
    auto other = dyn_cast<vx::LaneMatmulOp>(use);
    if (other && addsToRow(other)) {
      others.push_back(other);
      continue;
    }
    auto fill = dyn_cast<vx::LaneFillOp>(use);
    if (fill && fill.getSubgroupRow() && !fill.getSerial() &&
        fill.getTile().getType() == accType) {
      others.push_back(fill);
      continue;
    }
    auto scale = dyn_cast<vx::LaneScaleRowsOp>(use);
    if (scale && scale.getSubgroupRow() && !scale.getSerial() &&
        scale.getTile().getType() == accType &&
        laneCopyTileAlloca(scale.getScale()) != tile) {
      others.push_back(scale);
      continue;
    }
    auto copy = dyn_cast<vx::LaneCopyOp>(use);
    if (!copy || !copy.getSubgroupRow() || copy.getSerial())
      return false;
    LaneCopyNow c = laneCopyNowOf(copy);
    auto tensor = cast<MemRefType>(c.tensor.getType());
    SmallVector<int64_t> strides;
    int64_t offset;
    if (!c.toTensor || c.tile.getType() != accType ||
        laneCopyTileAlloca(c.tensor) == tile || tensor.getRank() != 2 ||
        !tensor.getElementType().isF32() ||
        failed(tensor.getStridesAndOffset(strides, offset)) || strides[1] != 1)
      return false;
    others.push_back(copy);
  }
  Builder b(op.getContext());
  auto mark = b.getI64IntegerAttr(number);
  op->setAttr(simdgroupRegistersAttr, mark);
  for (Operation *other : others) {
    other->setAttr(simdgroupRegistersAttr, mark);
    if (isa<vx::LaneMatmulOp>(other))
      marked.insert(other);
  }
  return true;
}

/// Removes the tile of a matmul that `expandLaneMatmulWithoutTile` rewrote,
/// after the matmul is gone, with the views that nothing uses any more.
static void eraseUnusedTile(memref::AllocaOp tile) {
  eraseUnusedViews(tile.getResult());
  if (tile->use_empty())
    tile.erase();
}

/// Keeps the accumulator of a tensor-core lane matmul in registers through
/// the loop around it, when nothing else in that loop reads or writes the
/// tile. Each lane holds its elements of the tile in `fragments` while
/// `valid` is set, for the view of the tile that starts at `start`. The
/// matmul fills `fragments` when they are not valid, or hold another view. On
/// each edge out of the loop, each lane writes its elements back, and the
/// block waits at a barrier, because the code after the loop may read the
/// elements of other lanes. The loop has a block barrier, so every lane of
/// the block leaves it at the same time. Returns false, and changes nothing,
/// when the matmul does not fit.
static bool expandLaneMatmulInRegisters(gpu::GPUFuncOp func,
                                        vx::LaneMatmulOp op, Type elem) {
  Region &body = func.getBody();
  auto acc = cast<MemRefType>(op.getAcc().getType());
  memref::AllocaOp tile = laneCopyTileAlloca(op.getAcc());
  SmallVector<int64_t> strides;
  int64_t offset;
  if (!op.getAccumulate() || op->getBlock()->getParent() != &body ||
      body.hasOneBlock() || !tile || acc.getRank() != 2 ||
      acc.getNumElements() / 32 > laneMatmulFragmentRegisters ||
      failed(acc.getStridesAndOffset(strides, offset)) ||
      llvm::any_of(strides, ShapedType::isDynamic))
    return false;
  // The loop: the outermost one around the matmul with no other access to
  // the tile, and with a block barrier somewhere in it.
  SmallVector<Operation *> others;
  accessesOf(tile.getResult(), others);
  llvm::erase(others, op.getOperation());
  DominanceInfo dominance(func);
  CFGLoopInfo loops(dominance.getDomTree(&body));
  auto touches = [&](CFGLoop *loop) {
    return llvm::any_of(others, [&](Operation *other) {
      Operation *top = body.findAncestorOpInRegion(*other);
      return !top || loop->contains(top->getBlock());
    });
  };
  CFGLoop *loop = nullptr;
  for (CFGLoop *l = loops.getLoopFor(op->getBlock()); l && !touches(l);
       l = l->getParentLoop())
    loop = l;
  auto blockBarrier = [](Operation &o) {
    return isa<gpu::BarrierOp>(o) ||
           (isa<vx::BarrierOp>(o) && !o.hasAttr("subgroup"));
  };
  if (!loop || llvm::none_of(loop->getBlocks(), [&](Block *block) {
        return llvm::any_of(*block, blockBarrier);
      }))
    return false;

  Location loc = op.getLoc();
  OpBuilder b(&body.front(), body.front().begin());
  int64_t count = acc.getNumElements() / 32;
  Value fragments =
      b.create<memref::AllocaOp>(loc, MemRefType::get({count}, b.getF32Type()));
  Value valid =
      b.create<memref::AllocaOp>(loc, MemRefType::get({}, b.getI1Type()));
  Value start =
      b.create<memref::AllocaOp>(loc, MemRefType::get({}, b.getIndexType()));
  b.create<memref::StoreOp>(
      loc, b.create<arith::ConstantIntOp>(loc, b.getI1Type(), 0), valid);
  // The view of the tile at `at`, as the matmul's.
  auto view = [&](OpBuilder &vb, Value at) -> Value {
    SmallVector<OpFoldResult> sizes, steps;
    for (int64_t d = 0; d < acc.getRank(); ++d) {
      sizes.push_back(vb.getIndexAttr(acc.getDimSize(d)));
      steps.push_back(vb.getIndexAttr(strides[d]));
    }
    return vb.create<memref::ReinterpretCastOp>(loc, acc, tile.getResult(), at,
                                                sizes, steps);
  };
  // Writes the elements back when they are valid, and clears `valid`.
  auto writeBack = [&](OpBuilder &wb) {
    auto held = wb.create<scf::IfOp>(loc, wb.create<memref::LoadOp>(loc, valid),
                                     /*withElseRegion=*/false);
    OpBuilder::InsertionGuard guard(wb);
    wb.setInsertionPoint(held.getThenRegion().front().getTerminator());
    moveLaneFragments(wb, loc, view(wb, wb.create<memref::LoadOp>(loc, start)),
                      fragments, /*fill=*/false);
    wb.create<memref::StoreOp>(
        loc, wb.create<arith::ConstantIntOp>(loc, wb.getI1Type(), 0), valid);
  };

  b.setInsertionPoint(op);
  Value here =
      b.create<memref::ExtractStridedMetadataOp>(loc, op.getAcc()).getOffset();
  Value held = b.create<memref::LoadOp>(loc, valid);
  Value same =
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq,
                              b.create<memref::LoadOp>(loc, start), here);
  Value ready = b.create<arith::AndIOp>(loc, held, same);
  auto fill = b.create<scf::IfOp>(loc, ready, /*withElseRegion=*/true);
  {
    OpBuilder::InsertionGuard guard(b);
    b.setInsertionPoint(fill.getElseRegion().front().getTerminator());
    writeBack(b);
    moveLaneFragments(b, loc, op.getAcc(), fragments, /*fill=*/true);
    b.create<memref::StoreOp>(
        loc, b.create<arith::ConstantIntOp>(loc, b.getI1Type(), 1), valid);
    b.create<memref::StoreOp>(loc, here, start);
  }
  expandLaneMatmulWithMma(b, op, elem, fragments);

  SmallVector<std::pair<Block *, Block *>> exits;
  loop->getExitEdges(exits);
  for (auto [from, to] : exits) {
    Block *edge = new Block();
    body.getBlocks().insert(to->getIterator(), edge);
    SmallVector<Value> args;
    for (BlockArgument a : to->getArguments())
      args.push_back(edge->addArgument(a.getType(), a.getLoc()));
    Operation *branch = from->getTerminator();
    for (unsigned i = 0; i < branch->getNumSuccessors(); ++i)
      if (branch->getSuccessor(i) == to)
        branch->setSuccessor(edge, i);
    OpBuilder eb = OpBuilder::atBlockEnd(edge);
    writeBack(eb);
    eb.create<vx::BarrierOp>(loc);
    eb.create<cf::BranchOp>(loc, to, args);
  }
  return true;
}

/// Replaces a lane matmul with its expansion: the host's loops with `serial`,
/// and otherwise the expansion that `device` picks. `mmaChip` is the NVIDIA
/// chip of the kernel, or empty. `simdgroupMatrices` says
/// that it goes to the Apple GPU, whose printer prints a matmul that fits
/// `fitsSimdgroupMatrices`, so that one stays.
static void expandLaneMatmul(OpBuilder &b, vx::LaneMatmulOp op, bool device,
                             StringRef mmaChip = {},
                             bool simdgroupMatrices = false) {
  if (device && !op.getSerial() && simdgroupMatrices &&
      fitsSimdgroupMatrices(op))
    return;
  if (device && !op.getSerial()) {
    // A matmul in the code of a subgroup loop runs on the lanes of one warp. A
    // block matmul splits over whole warps, so the tensor cores take it only
    // when the lanes make whole warps; any other lane count keeps the generic
    // expansion, which every thread runs.
    if (Type elem = mmaElementFor(op, mmaChip);
        elem && (op.getSubgroup() || op.getLanes() % 32 == 0))
      expandLaneMatmulWithMma(b, op, elem);
    else
      expandLaneMatmulOnDevice(b, op);
  } else {
    expandLaneMatmulOnHost(b, op);
  }
  op.erase();
}

/// Whether `v` only goes into arithmetic that ends in comparisons, as in the
/// alignment test of a lane copy, and never into an address.
static bool onlyCompared(Value v) {
  return llvm::all_of(v.getUsers(), [](Operation *user) {
    if (isa<arith::CmpIOp>(user))
      return true;
    return isa<arith::AddIOp, arith::MulIOp, arith::RemUIOp, arith::AndIOp,
               arith::IndexCastOp>(user) &&
           onlyCompared(user->getResult(0));
  });
}

/// Collects the loads, stores, `cp.async`s and `ldmatrix`s of `buffer`,
/// through its views, and in `partners` the other buffers of each choice of
/// two buffers that it is in. Returns false when `buffer` has another use,
/// such as a raw address.
static bool tileAccesses(Value buffer, llvm::SetVector<Operation *> &out,
                         SmallVectorImpl<Value> &partners) {
  for (OpOperand &use : buffer.getUses()) {
    Operation *user = use.getOwner();
    if (isa<memref::ReinterpretCastOp, memref::SubViewOp, memref::CastOp>(
            user)) {
      if (!tileAccesses(user->getResult(0), out, partners))
        return false;
    } else if (auto pick = dyn_cast<arith::SelectOp>(user)) {
      if (use.getOperandNumber() == 0 ||
          !tileAccesses(pick.getResult(), out, partners))
        return false;
      partners.push_back(use.getOperandNumber() == 1 ? pick.getFalseValue()
                                                     : pick.getTrueValue());
    } else if (auto meta = dyn_cast<memref::ExtractStridedMetadataOp>(user)) {
      if (!tileAccesses(meta.getBaseBuffer(), out, partners))
        return false;
    } else if (auto base =
                   dyn_cast<memref::ExtractAlignedPointerAsIndexOp>(user)) {
      // The layout moves whole 16-byte chunks, so a test of alignment to 16
      // bytes gives the same answer.
      if (!onlyCompared(base.getResult()))
        return false;
    } else if (isa<memref::LoadOp, nvgpu::LdMatrixOp, memref::DimOp>(user) ||
               (isa<memref::StoreOp>(user) &&
                cast<memref::StoreOp>(user).getMemRef() == buffer) ||
               (isa<nvgpu::DeviceAsyncCopyOp>(user) &&
                cast<nvgpu::DeviceAsyncCopyOp>(user).getDst() == buffer)) {
      if (!isa<memref::DimOp>(user))
        out.insert(user);
    } else {
      return false;
    }
  }
  return true;
}

/// Lays out each shared-memory tile that `ldmatrix` reads so that the 8 rows
/// of one `ldmatrix` are in 8 different groups of banks. The 16-byte chunk
/// `c` of each 128-byte line `l` of the tile moves to chunk `c ^ (l % 8)`,
/// with rows in place of lines when a row is longer than 128 bytes. Each
/// access then reads the element at its new place in a flat view of the tile.
/// The two buffers of a tile that a loop copies ahead get the layout together.
/// A tile with another use, such as a TMA copy, keeps its layout.
static void swizzleLdmatrixTiles(gpu::GPUFuncOp func) {
  llvm::SetVector<memref::AllocaOp> tiles;
  func.walk([&](nvgpu::LdMatrixOp op) {
    SmallVector<memref::AllocaOp> allocas;
    if (allocasBehind(op.getSrcMemref(), allocas))
      tiles.insert(allocas.begin(), allocas.end());
  });
  DenseSet<Operation *> done;
  for (memref::AllocaOp first : tiles) {
    if (!done.insert(first).second)
      continue;
    // The tile and the buffers that share its accesses.
    auto type = first.getType();
    int64_t rowBytes = type.getDimSize(type.getRank() - 1) * 2;
    SmallVector<memref::AllocaOp> group = {first};
    llvm::SetVector<Operation *> accesses;
    bool fits = type.hasStaticShape() && type.getElementTypeBitWidth() == 16 &&
                rowBytes >= 32 && llvm::isPowerOf2_64(rowBytes) &&
                type.getNumElements() * 2 % 128 == 0;
    for (size_t g = 0; fits && g < group.size(); ++g) {
      SmallVector<Value> partners;
      fits = tileAccesses(group[g].getResult(), accesses, partners);
      for (Value partner : partners) {
        auto other = partner.getDefiningOp<memref::AllocaOp>();
        fits &= other && other.getType() == type;
        if (other && done.insert(other).second)
          group.push_back(other);
      }
    }
    if (!fits)
      continue;
    // In elements: the line or row number starts at bit `shift`, and the
    // chunk number at bit 3.
    int64_t shift = llvm::Log2_64(std::max<int64_t>(128, rowBytes)) - 1;
    Location loc = first.getLoc();
    DenseMap<Value, Value> flats;
    for (memref::AllocaOp tile : group) {
      OpBuilder b(tile->getBlock(), std::next(tile->getIterator()));
      flats[tile.getResult()] = b.create<memref::ReinterpretCastOp>(
          loc,
          MemRefType::get({type.getNumElements()}, type.getElementType(),
                          nullptr, type.getMemorySpace()),
          tile.getResult(), 0, ArrayRef<int64_t>{type.getNumElements()},
          ArrayRef<int64_t>{1});
    }
    // The flat view of the buffer behind `view`.
    std::function<Value(OpBuilder &, Value)> flatOf = [&](OpBuilder &ab,
                                                          Value view) -> Value {
      if (Value flat = flats.lookup(view))
        return flat;
      if (auto pick = view.getDefiningOp<arith::SelectOp>())
        return ab.create<arith::SelectOp>(loc, pick.getCondition(),
                                          flatOf(ab, pick.getTrueValue()),
                                          flatOf(ab, pick.getFalseValue()));
      if (auto meta = view.getDefiningOp<memref::ExtractStridedMetadataOp>())
        return flatOf(ab, meta.getSource());
      return flatOf(ab, view.getDefiningOp()->getOperand(0));
    };
    // The new place of element `indices` of `view`.
    auto place = [&](OpBuilder &ab, Value view, ValueRange indices) -> Value {
      auto meta = ab.create<memref::ExtractStridedMetadataOp>(loc, view);
      Value at = meta.getOffset();
      for (auto [i, stride] : llvm::zip(indices, meta.getStrides()))
        at = ab.create<arith::AddIOp>(loc, at,
                                      ab.create<arith::MulIOp>(loc, i, stride));
      auto constant = [&](int64_t v) -> Value {
        return ab.create<arith::ConstantIndexOp>(loc, v);
      };
      Value line = ab.create<arith::AndIOp>(
          loc, ab.create<arith::ShRUIOp>(loc, at, constant(shift)),
          constant(7));
      return ab.create<arith::XOrIOp>(
          loc, at, ab.create<arith::ShLIOp>(loc, line, constant(3)));
    };
    for (Operation *access : accesses) {
      OpBuilder ab(access);
      if (auto load = dyn_cast<memref::LoadOp>(access)) {
        Value at = place(ab, load.getMemRef(), load.getIndices());
        load.getMemrefMutable().assign(flatOf(ab, load.getMemRef()));
        load.getIndicesMutable().assign(at);
      } else if (auto store = dyn_cast<memref::StoreOp>(access)) {
        Value at = place(ab, store.getMemRef(), store.getIndices());
        store.getMemrefMutable().assign(flatOf(ab, store.getMemRef()));
        store.getIndicesMutable().assign(at);
      } else if (auto ld = dyn_cast<nvgpu::LdMatrixOp>(access)) {
        Value at = place(ab, ld.getSrcMemref(), ld.getIndices());
        ld.getSrcMemrefMutable().assign(flatOf(ab, ld.getSrcMemref()));
        ld.getIndicesMutable().assign(at);
      } else {
        auto copy = cast<nvgpu::DeviceAsyncCopyOp>(access);
        Value at = place(ab, copy.getDst(), copy.getDstIndices());
        copy.getDstMutable().assign(flatOf(ab, copy.getDst()));
        copy.getDstIndicesMutable().assign(at);
      }
    }
  }
}

/// A loop in the shape that the code generators give a counted `for`: the
/// header compares the loop variable with the bound and leaves the loop when
/// the test fails, and each pass adds the constant `step`. The flat code
/// generator keeps the variable in an alloca, and the AST code generator in an
/// argument of the header, with `first` from the block before the loop.
struct CountedLoop {
  Value variable, step, first;
  arith::CmpIOp test;
  Block *preheader, *latch;

  bool inAlloca() const { return !isa<BlockArgument>(variable); }
};

static std::optional<CountedLoop> countedLoop(CFGLoop *loop) {
  // The block before the loop: its one predecessor outside, which goes only
  // to the header.
  Block *preheader = loop->getLoopPredecessor();
  if (preheader && preheader->getNumSuccessors() != 1)
    preheader = nullptr;
  Block *latch = loop->getLoopLatch();
  Block *header = loop->getHeader();
  auto exit = dyn_cast<cf::CondBranchOp>(header->getTerminator());
  if (!preheader || !latch || !isa<cf::BranchOp>(latch->getTerminator()) ||
      !isa<cf::BranchOp>(preheader->getTerminator()) || !exit ||
      !loop->contains(exit.getTrueDest()) ||
      loop->contains(exit.getFalseDest()))
    return std::nullopt;
  auto test = exit.getCondition().getDefiningOp<arith::CmpIOp>();
  if (!test)
    return std::nullopt;
  Value variable, next, first;
  if (auto argument = dyn_cast<BlockArgument>(test.getLhs());
      argument && argument.getOwner() == header) {
    variable = argument;
    unsigned i = argument.getArgNumber();
    next = cast<cf::BranchOp>(latch->getTerminator()).getDestOperands()[i];
    first = cast<cf::BranchOp>(preheader->getTerminator()).getDestOperands()[i];
  } else if (auto load = test.getLhs().getDefiningOp<memref::LoadOp>();
             load && load.getMemRef().getDefiningOp<memref::AllocaOp>()) {
    variable = load.getMemRef();
    SmallVector<memref::StoreOp> stores;
    for (Operation *user : variable.getUsers())
      if (auto store = dyn_cast<memref::StoreOp>(user);
          store && loop->contains(store->getBlock()))
        stores.push_back(store);
    if (stores.size() != 1)
      return std::nullopt;
    next = stores[0].getValue();
  } else {
    return std::nullopt;
  }
  // The variable plus a step that is a number. The loop of blocks steps by
  // the size of the grid, and a block seldom runs a second pass of it.
  auto add = next.getDefiningOp<arith::AddIOp>();
  if (!add || !add.getRhs().getDefiningOp<arith::ConstantOp>())
    return std::nullopt;
  auto before = add.getLhs().getDefiningOp<memref::LoadOp>();
  if (add.getLhs() != variable && (!before || before.getMemRef() != variable))
    return std::nullopt;
  return CountedLoop{variable, add.getRhs(), first, test, preheader, latch};
}

/// The value of `v` in a pass of `loop` where the loop variable holds `at`, by
/// cloning at `b` the ops that compute it in the loop. `map` gives values that
/// change. Each op cloned must be pure and have no regions, or be a load of an
/// alloca that the loop does not store to. Returns null when one is not, and
/// with `check` it only tests.
static Value valueInPass(OpBuilder &b, Value v, CFGLoop *loop,
                         const CountedLoop &counted, Value at, IRMapping &map,
                         bool check) {
  if (Value known = map.lookupOrNull(v))
    return known;
  if (v == counted.variable)
    return at;
  Operation *def = v.getDefiningOp();
  if (!def)
    return loop->contains(cast<BlockArgument>(v).getOwner()) ? Value() : v;
  Operation *top = loop->getHeader()->getParent()->findAncestorOpInRegion(*def);
  if (!top || !loop->contains(top->getBlock()))
    return v;
  if (auto load = dyn_cast<memref::LoadOp>(def)) {
    if (load.getMemRef() == counted.variable)
      return at;
    if (!load.getMemRef().getDefiningOp<memref::AllocaOp>() ||
        llvm::any_of(load.getMemRef().getUsers(), [&](Operation *user) {
          return !isa<memref::LoadOp>(user) && loop->contains(user->getBlock());
        }))
      return {};
  } else if (!isPure(def) || def->getNumRegions()) {
    return {};
  }
  for (Value operand : def->getOperands()) {
    Value value = valueInPass(b, operand, loop, counted, at, map, check);
    if (!value)
      return {};
    if (!check && value != operand)
      map.map(operand, value);
  }
  if (check)
    return v;
  Operation *copy = b.clone(*def, map);
  return copy->getResult(cast<OpResult>(v).getResultNumber());
}

/// Whether `op` makes every lane of the block wait.
static bool waitsForTheBlock(Operation &op) {
  if (auto wait = dyn_cast<vx::LaneCopyWaitOp>(op))
    return !wait.getSubgroup();
  return isa<gpu::BarrierOp>(op) ||
         (isa<vx::BarrierOp>(op) && !op.hasAttr("subgroup"));
}

/// Whether every path in `loop` from just after `from` to `to`, around the
/// loop, has a barrier of the block.
static bool barrierOnEveryPath(Operation *from, Operation *to, CFGLoop *loop) {
  SmallVector<std::pair<Block *, Block::iterator>> work = {
      {from->getBlock(), std::next(from->getIterator())}};
  DenseSet<Block *> seen;
  while (!work.empty()) {
    auto [block, at] = work.pop_back_val();
    bool stopped = false;
    for (; at != block->end() && !stopped; ++at) {
      if (&*at == to)
        return false;
      stopped = waitsForTheBlock(*at);
    }
    if (stopped)
      continue;
    for (Block *next : block->getSuccessors())
      if (loop->contains(next) && seen.insert(next).second)
        work.push_back({next, next->begin()});
  }
  return true;
}

/// Copies the tiles of a loop one pass ahead, so that the copy of the next
/// pass runs while the lanes work on this one. A tile that a loop fills with
/// `lanes::copy_async` and waits for in the same pass gets a second buffer:
/// each pass uses one, and copies the tile of the next pass into the other.
/// The copy of the first pass goes before the loop. This needs a barrier of
/// the block between the last use of a buffer in a pass and the copy into it
/// in the next pass, and no use of the tile after the loop. A tile that does
/// not fit keeps its copies as they are.
static void pipelineLaneCopies(gpu::GPUFuncOp func) {
  Region &body = func.getBody();
  if (body.hasOneBlock())
    return;
  llvm::MapVector<Operation *, SmallVector<vx::LaneCopyAsyncOp>> byTile;
  func.walk([&](vx::LaneCopyAsyncOp op) {
    if (!op.getSerial() && !op.getSubgroup() && op->getParentRegion() == &body)
      if (memref::AllocaOp tile = laneCopyTileAlloca(op.getTile()))
        byTile[tile].push_back(op);
  });
  if (byTile.empty())
    return;
  DominanceInfo dominance(func);
  CFGLoopInfo loops(dominance.getDomTree(&body));
  DenseMap<CFGLoop *, Value> parities;
  Block &entry = body.front();
  for (auto &[tileOp, copies] : byTile) {
    auto tile = cast<memref::AllocaOp>(tileOp);
    CFGLoop *loop = loops.getLoopFor(copies.front()->getBlock());
    std::optional<CountedLoop> counted =
        loop ? countedLoop(loop) : std::nullopt;
    if (!counted || loop->contains(tile->getBlock()))
      continue;
    // Each copy: in this loop and not a loop in it, with one wait there.
    auto fits = [&](vx::LaneCopyAsyncOp copy) {
      if (loops.getLoopFor(copy->getBlock()) != loop ||
          !copy.getToken().hasOneUse())
        return false;
      auto wait =
          dyn_cast<vx::LaneCopyWaitOp>(*copy.getToken().getUsers().begin());
      IRMapping map;
      return wait && !wait.getSerial() && !wait.getSubgroup() &&
             wait->getParentRegion() == &body &&
             loops.getLoopFor(wait->getBlock()) == loop &&
             llvm::all_of(copy->getOperands(), [&](Value v) {
               OpBuilder none(copy);
               return valueInPass(none, v, loop, *counted, v, map,
                                  /*check=*/true);
             });
    };
    IRMapping testMap;
    OpBuilder none(func);
    if (!llvm::all_of(copies, fits) ||
        !valueInPass(none, counted->test.getResult(), loop, *counted,
                     counted->test.getResult(), testMap, /*check=*/true))
      continue;
    // Each use of the tile: in the loop, or a drop. And a barrier between
    // each use in the loop and each copy into the tile in the next pass.
    bool safe = llvm::all_of(tile->getUsers(), [&](Operation *user) {
      return isa<vx::DropOp>(user) || loop->contains(user->getBlock());
    });
    SmallVector<Operation *> uses;
    accessesOf(tile.getResult(), uses);
    for (Operation *use : uses) {
      Operation *top = body.findAncestorOpInRegion(*use);
      if (!top || isa<vx::DropOp>(use) ||
          llvm::is_contained(copies, dyn_cast<vx::LaneCopyAsyncOp>(use)))
        continue;
      safe &= loop->contains(top->getBlock()) &&
              llvm::all_of(copies, [&](vx::LaneCopyAsyncOp copy) {
                return barrierOnEveryPath(top, copy, loop);
              });
    }
    if (!safe)
      continue;

    Location loc = tile.getLoc();
    OpBuilder b(tile);
    b.setInsertionPointAfter(tile);
    Value other = b.clone(*tile)->getResult(0);
    // `parity` is true in the passes that use `other`.
    Value &parity = parities[loop];
    if (!parity) {
      parity =
          b.create<memref::AllocaOp>(loc, MemRefType::get({}, b.getI1Type()));
      OpBuilder pb(counted->preheader->getTerminator());
      pb.create<memref::StoreOp>(
          loc, pb.create<arith::ConstantIntOp>(loc, pb.getI1Type(), 0), parity);
      OpBuilder lb(counted->latch->getTerminator());
      lb.create<memref::StoreOp>(
          loc,
          lb.create<arith::XOrIOp>(
              loc, lb.create<memref::LoadOp>(loc, parity),
              lb.create<arith::ConstantIntOp>(loc, lb.getI1Type(), 1)),
          parity);
    }
    OpBuilder hb(loop->getHeader(), loop->getHeader()->begin());
    Value odd = hb.create<memref::LoadOp>(loc, parity);
    Value now = hb.create<arith::SelectOp>(loc, odd, other, tile);
    Value next = hb.create<arith::SelectOp>(loc, odd, tile, other);
    tile.getResult().replaceUsesWithIf(now, [&](OpOperand &use) {
      Operation *owner = use.getOwner();
      return loop->contains(owner->getBlock()) &&
             owner != now.getDefiningOp() && owner != next.getDefiningOp();
    });

    for (vx::LaneCopyAsyncOp copy : copies) {
      Value token = OpBuilder(&entry, entry.begin())
                        .create<memref::AllocaOp>(
                            loc, MemRefType::get({}, b.getI32Type()));
      // Starts the copy of the pass where the loop variable holds `at`, into
      // `into`, at `ob`, when that pass runs.
      auto start = [&](OpBuilder &ob, Value at, Value into) {
        IRMapping map;
        map.map(now, into);
        Value runs = valueInPass(ob, counted->test.getResult(), loop, *counted,
                                 at, map, /*check=*/false);
        auto when = ob.create<scf::IfOp>(loc, runs, /*withElseRegion=*/false);
        OpBuilder::InsertionGuard guard(ob);
        ob.setInsertionPoint(when.thenBlock()->getTerminator());
        for (Value operand : copy->getOperands())
          valueInPass(ob, operand, loop, *counted, at, map, /*check=*/false);
        Operation *started = ob.clone(*copy, map);
        ob.create<memref::StoreOp>(loc, started->getResult(0), token);
      };
      OpBuilder pb(counted->preheader->getTerminator());
      start(pb,
            counted->inAlloca()
                ? pb.create<memref::LoadOp>(loc, counted->variable).getResult()
                : counted->first,
            tile);
      OpBuilder cb(copy);
      Value mine = cb.create<memref::LoadOp>(loc, token);
      Value at =
          counted->inAlloca()
              ? cb.create<memref::LoadOp>(loc, counted->variable).getResult()
              : counted->variable;
      start(
          cb,
          cb.create<arith::AddIOp>(
              loc, at, cb.clone(*counted->step.getDefiningOp())->getResult(0)),
          next);
      copy.getToken().replaceAllUsesWith(mine);
      copy.erase();
    }
  }
}

/// The memref that the row `row` is cut from: the source of a cast, or the
/// memref whose strided metadata the cast starts from. `t[w][c]` is a cast of
/// the metadata of the cast `t[w]`.
static Value rowSource(memref::ReinterpretCastOp row) {
  Value source = row.getSource();
  if (auto meta = source.getDefiningOp<memref::ExtractStridedMetadataOp>())
    return meta.getSource();
  return source;
}

/// The tile behind the input of a lane reduction whose lanes can keep their
/// elements in registers: the `memref.alloca` itself, or the alloca of a row in
/// the code of a subgroup. A subgroup needs `own_row`.
template <typename OpTy>
static memref::AllocaOp laneTile(OpTy op, Value input) {
  if (op.getSubgroup() && !op.getOwnRow())
    return {};
  while (auto row = input.getDefiningOp<memref::ReinterpretCastOp>()) {
    if (!op.getSubgroup())
      break;
    input = rowSource(row);
  }
  return input.getDefiningOp<memref::AllocaOp>();
}

/// The row of a subgroup that a lane-element store or a reduction is on:
/// `vx.lane_row`, or 0. Each row of a tile has its own register.
static int64_t laneRow(Operation *op) {
  auto row = op->getAttrOfType<IntegerAttr>("vx.lane_row");
  return row ? row.getInt() : 0;
}

/// Whether every use of `tile` is a store with `vx.lane_element` of `level`, a
/// reduction in `reads`, or a drop. In the code of a subgroup, the uses are on
/// the rows of the tile.
static bool onlyLaneElements(Value tile, StringRef level,
                             const llvm::SmallPtrSetImpl<Operation *> &reads,
                             bool row = false) {
  for (OpOperand &use : tile.getUses()) {
    Operation *user = use.getOwner();
    if (auto store = dyn_cast<memref::StoreOp>(user)) {
      auto attr = store->getAttrOfType<StringAttr>("vx.lane_element");
      if (!attr || attr.getValue() != level || store.getMemRef() != tile)
        return false;
    } else if (auto cast = dyn_cast<memref::ReinterpretCastOp>(user)) {
      if (level != "subgroup" ||
          !onlyLaneElements(cast.getResult(), level, reads, /*row=*/true))
        return false;
    } else if (auto meta = dyn_cast<memref::ExtractStridedMetadataOp>(user)) {
      // `t[w][c]`: the metadata of the row `t[w]`, for a cast of a row in it.
      // The offset and the strides are numbers. Only the base buffer is memory.
      if (!row || !onlyLaneElements(meta.getBaseBuffer(), level, reads,
                                    /*row=*/true))
        return false;
    } else if (!reads.contains(user) && !(isa<vx::DropOp>(user) && !row)) {
      return false;
    }
  }
  return true;
}

/// The ops that use `tile`, and the ops that use its views and their
/// metadata.
static SmallVector<Operation *> laneTileUsers(Operation *tile) {
  SmallVector<Operation *> users;
  std::function<void(Operation *)> collect = [&](Operation *op) {
    for (Operation *user : op->getUsers()) {
      users.push_back(user);
      if (isa<memref::ReinterpretCastOp, memref::ExtractStridedMetadataOp>(
              user))
        collect(user);
    }
  };
  collect(tile);
  return users;
}

/// Erases `tile` and `users`, its users from `laneTileUsers`, after its loads
/// and its reductions are gone or moved: the stores, and what then has no use,
/// such as the casts, the metadata, and the index arithmetic on it.
static void eraseLaneTile(Operation *tile, ArrayRef<Operation *> users) {
  llvm::SetVector<Operation *> left(users.begin(), users.end());
  left.insert(tile);
  for (bool erased = true; erased;) {
    erased = false;
    for (Operation *op : left.takeVector()) {
      if (isa<memref::StoreOp>(op) || op->use_empty()) {
        op->erase();
        erased = true;
      } else {
        left.insert(op);
      }
    }
  }
  assert(left.empty() && "a use of a lane tile that is not a lane element");
}

/// The most elements of a tile that one lane keeps in registers.
static constexpr int64_t laneOwnSlotLimit = 128;

namespace {
/// A tile in shared memory whose every access in a lane loop is an element
/// of the lane that makes it, as `vx.lane_own` says: `t[w][..][l]` in the code
/// of subgroup `w` (`subgroup`), or `t[..][l]` when one block or one subgroup
/// has the whole tile (`whole`), with `l` the lane. Each lane keeps its
/// elements in `slots` places of an array of its own.
struct LaneOwnTile {
  memref::AllocaOp tile;
  StringRef form;
  int64_t lanes = 0;
  int64_t slots = 0;
  SmallVector<Operation *> accesses;
};
} // namespace

/// Adds the loads and the stores of `view`, which is `t.tile` or a view of
/// it, to `t`. Returns false when another op uses the view, or when two marks
/// disagree. A lane reduction in `reductions` may read the tile when it says
/// `vx.lane_own`.
static bool
laneOwnAccesses(Value view, LaneOwnTile &t,
                const llvm::SmallPtrSetImpl<Operation *> &reductions) {
  for (OpOperand &use : view.getUses()) {
    Operation *user = use.getOwner();
    if (isa<memref::ReinterpretCastOp, memref::CastOp>(user) &&
        use.getOperandNumber() == 0) {
      if (!laneOwnAccesses(user->getResult(0), t, reductions))
        return false;
      continue;
    }
    if (auto meta = dyn_cast<memref::ExtractStridedMetadataOp>(user)) {
      // The offset and the strides are numbers. Only the base buffer is
      // memory, and it starts where the tile starts.
      if (!laneOwnAccesses(meta.getBaseBuffer(), t, reductions))
        return false;
      continue;
    }
    if (isa<vx::DropOp>(user) && view == t.tile.getResult())
      continue;
    if (reductions.contains(user)) {
      if (!user->hasAttr("vx.lane_own"))
        return false;
      continue;
    }
    auto store = dyn_cast<memref::StoreOp>(user);
    bool access =
        isa<memref::LoadOp>(user) || (store && store.getMemRef() == view);
    auto form = user->getAttrOfType<StringAttr>("vx.lane_own");
    auto lanes = user->getAttrOfType<IntegerAttr>("vx.lanes");
    if (!access || !form || !lanes)
      return false;
    if (t.form.empty()) {
      t.form = form.getValue();
      t.lanes = lanes.getInt();
    } else if (t.form != form.getValue() || t.lanes != lanes.getInt()) {
      return false;
    }
    SmallVector<int64_t> strides;
    int64_t offset;
    if (failed(cast<MemRefType>(view.getType())
                   .getStridesAndOffset(strides, offset)) ||
        llvm::any_of(strides, ShapedType::isDynamic))
      return false;
    t.accesses.push_back(user);
  }
  return true;
}

/// The places that each lane keeps for `t`, or 0 when the tile cannot stay in
/// registers: the elements of the row of a subgroup, or of the whole tile, over
/// the lanes. The last dimension of the tile is the lane.
static int64_t laneOwnSlots(const LaneOwnTile &t) {
  auto type = cast<MemRefType>(t.tile->getResult(0).getType());
  auto space = dyn_cast_or_null<IntegerAttr>(type.getMemorySpace());
  if (!space || space.getInt() != 3 || !type.hasStaticShape() || t.lanes <= 0 ||
      type.getDimSize(type.getRank() - 1) != t.lanes)
    return 0;
  int64_t slots = type.getNumElements() / t.lanes;
  if (t.form == "subgroup") {
    if (type.getRank() < 2)
      return 0;
    slots /= type.getDimSize(0);
  } else if (t.form != "whole") {
    return 0;
  }
  return slots >= 1 && slots <= laneOwnSlotLimit ? slots : 0;
}

static Value laneOwnViewOffset(OpBuilder &b, Location loc, Value view,
                               int64_t period, IRMapping &known);

/// `v`, an index, made again at `b` without the metadata of a view: the offset
/// of a view comes from `laneOwnViewOffset`, and a stride or a size from its
/// type. The pure ops that use them are made again too. Then the views can go
/// when the tile goes. A product with a multiple of `period` becomes 0, because
/// the place of an element repeats with that period: such a product is the
/// offset of the row of a subgroup. Without it, LLVM can turn each place into a
/// number.
static Value laneOwnIndex(OpBuilder &b, Location loc, Value v, int64_t period,
                          IRMapping &known) {
  if (Value done = known.lookupOrNull(v))
    return done;
  Operation *def = v.getDefiningOp();
  Value out = v;
  auto multiple = [&](Value f) {
    std::optional<int64_t> c = getConstantIntValue(f);
    return c && *c % period == 0;
  };
  if (auto mul = dyn_cast_or_null<arith::MulIOp>(def);
      mul && (multiple(mul.getLhs()) || multiple(mul.getRhs()))) {
    out = b.create<arith::ConstantIndexOp>(loc, 0);
  } else if (auto meta =
                 dyn_cast_or_null<memref::ExtractStridedMetadataOp>(def)) {
    auto type = cast<MemRefType>(meta.getSource().getType());
    SmallVector<int64_t> strides;
    int64_t offset;
    bool strided = succeeded(type.getStridesAndOffset(strides, offset));
    assert(strided && "a view with a strided layout");
    (void)strided;
    if (v == meta.getOffset()) {
      out = laneOwnViewOffset(b, loc, meta.getSource(), period, known);
    } else {
      auto number = [&](ResultRange values, ArrayRef<int64_t> numbers) {
        for (auto [r, n] : llvm::zip(values, numbers))
          if (r == v) {
            assert(!ShapedType::isDynamic(n) && "a view with static strides");
            return b.create<arith::ConstantIndexOp>(loc, n).getResult();
          }
        return Value();
      };
      out = number(meta.getStrides(), strides);
      if (!out)
        out = number(meta.getSizes(), type.getShape());
      assert(out && "the metadata of a view");
    }
  } else if (def && def->getNumRegions() == 0 && isPure(def) &&
             def->getNumResults() == 1) {
    IRMapping operands;
    bool changed = false;
    for (Value o : def->getOperands()) {
      Value n = laneOwnIndex(b, loc, o, period, known);
      operands.map(o, n);
      changed |= n != o;
    }
    if (changed)
      out = b.clone(*def, operands)->getResult(0);
  }
  known.map(v, out);
  return out;
}

/// The offset of `view` from the start of its tile, made at `b`, less a
/// multiple of `period`. A cast keeps the offset of what it casts. The base
/// buffer of a view starts where the tile starts, and the offset of a
/// `reinterpret_cast` counts from there.
static Value laneOwnViewOffset(OpBuilder &b, Location loc, Value view,
                               int64_t period, IRMapping &known) {
  Operation *def = view.getDefiningOp();
  assert(def && "a view of a tile");
  if (isa<memref::AllocaOp, memref::ExtractStridedMetadataOp>(def))
    return b.create<arith::ConstantIndexOp>(loc, 0);
  if (auto cast = dyn_cast<memref::CastOp>(def))
    return laneOwnViewOffset(b, loc, cast.getSource(), period, known);
  auto row = cast<memref::ReinterpretCastOp>(def);
  OpFoldResult offset = row.getMixedOffsets()[0];
  if (auto number = getConstantIntValue(offset))
    return b.create<arith::ConstantIndexOp>(loc, *number % period);
  return laneOwnIndex(b, loc, cast<Value>(offset), period, known);
}

/// The place of the element at `indices` of `view` in the array of its lane:
/// its row over the lanes, past the rows of the other subgroups. The places
/// repeat every `slots` rows, so the offset of the row of a subgroup, a
/// multiple of that, does not count.
static Value laneOwnSlot(OpBuilder &b, Location loc, const LaneOwnTile &t,
                         Value view, ValueRange indices) {
  IRMapping known;
  int64_t period = t.slots * t.lanes;
  Value at = laneOwnViewOffset(b, loc, view, period, known);
  auto viewTy = cast<MemRefType>(view.getType());
  SmallVector<int64_t> strides;
  int64_t offset;
  (void)viewTy.getStridesAndOffset(strides, offset);
  // The last dimension of a `vx.lane_own` tile holds the lane index in
  // `[0, t.lanes)`, which adds 0 to `at / t.lanes`. Dropping it lets MLIR fold
  // constant row slots instead of emitting `((l + k * lanes) / lanes) % slots`.
  bool skipLaneDim = !indices.empty() && viewTy.getRank() > 0 &&
                     viewTy.getDimSize(viewTy.getRank() - 1) == t.lanes;
  for (size_t k = 0; k < indices.size(); ++k) {
    int64_t stride = strides[k];
    if (stride % period == 0 ||
        (skipLaneDim && k + 1 == indices.size() && stride == 1))
      continue;
    at = b.create<arith::AddIOp>(
        loc, at,
        b.create<arith::MulIOp>(loc,
                                laneOwnIndex(b, loc, indices[k], period, known),
                                b.create<arith::ConstantIndexOp>(loc, stride)));
  }
  Value row = b.create<arith::DivUIOp>(
      loc, at, b.create<arith::ConstantIndexOp>(loc, t.lanes));
  return b.create<arith::RemUIOp>(
      loc, row, b.create<arith::ConstantIndexOp>(loc, t.slots));
}

/// The tiles of a lane reduction, which are rows of tiles of shared memory.
static SmallVector<Value, 2> laneReductionInputs(Operation *op) {
  if (auto r = dyn_cast<vx::LaneReduceOp>(op))
    return {r.getInput()};
  auto r = cast<vx::LaneArgmaxOp>(op);
  return {r.getValues(), r.getIndices()};
}

/// docs/lane_reductions.md: a tile in shared memory whose every access is an
/// element of the lane that makes it, or a lane reduction of a row of it,
/// stays in the registers of the lanes. Then lane loops one after another
/// keep a lane's values in registers, and the tile takes no shared memory.
/// Expands the reductions of those tiles, and gives the others back.
static SmallVector<Operation *>
keepLaneOwnTilesInRegisters(gpu::GPUFuncOp f, ArrayRef<Operation *> reductions,
                            bool metal) {
  llvm::SmallPtrSet<Operation *, 8> reductionSet(reductions.begin(),
                                                 reductions.end());
  llvm::MapVector<Operation *, LaneOwnTile> tiles;
  llvm::SmallPtrSet<Operation *, 8> seen;
  f.walk([&](Operation *op) {
    if (!op->hasAttr("vx.lane_own") ||
        !isa<memref::LoadOp, memref::StoreOp>(op))
      return;
    Value memref = isa<memref::LoadOp>(op)
                       ? cast<memref::LoadOp>(op).getMemRef()
                       : cast<memref::StoreOp>(op).getMemRef();
    memref::AllocaOp tile = allocaBehind(memref);
    if (!tile || !seen.insert(tile).second)
      return;
    LaneOwnTile t;
    t.tile = tile;
    if (!laneOwnAccesses(tile.getResult(), t, reductionSet))
      return;
    t.slots = laneOwnSlots(t);
    if (t.slots)
      tiles.insert({tile, std::move(t)});
  });
  // A reduction reads its rows from registers when each of its tiles stays in
  // registers. Otherwise it reads them from memory, and so do the others.
  auto fits = [&](Operation *op) {
    if (!op->hasAttr("vx.lane_own"))
      return false;
    for (Value input : laneReductionInputs(op)) {
      auto it = tiles.find(allocaBehind(input));
      if (it == tiles.end())
        return false;
      // The checker takes a rank-1 tensor, and the last dimension of the
      // tile is the lane.
      auto row = cast<MemRefType>(input.getType());
      assert(row.getRank() == 1 && row.getDimSize(0) == it->second.lanes &&
             "a lane reduction of a row of the lanes");
      (void)row;
    }
    return true;
  };
  for (bool changed = true; changed;) {
    changed = false;
    for (Operation *op : reductions)
      if (op->hasAttr("vx.lane_own") && !fits(op))
        for (Value input : laneReductionInputs(op))
          changed |= tiles.erase(allocaBehind(input)) != 0;
  }
  if (tiles.empty())
    return SmallVector<Operation *>(reductions);

  Block &entry = f.getBody().front();
  OpBuilder atEntry(&entry, entry.begin());
  llvm::DenseMap<Operation *, Value> arrays;
  for (auto &[op, t] : tiles)
    arrays[op] = atEntry.create<memref::AllocaOp>(
        t.tile.getLoc(),
        MemRefType::get({t.slots}, t.tile.getType().getElementType()));
  for (auto &[op, t] : tiles)
    for (Operation *access : t.accesses) {
      OpBuilder b(access);
      Location loc = access->getLoc();
      if (auto load = dyn_cast<memref::LoadOp>(access)) {
        Value slot =
            laneOwnSlot(b, loc, t, load.getMemRef(), load.getIndices());
        load.replaceAllUsesWith(
            b.create<memref::LoadOp>(loc, arrays[op], slot).getResult());
        load.erase();
      } else {
        auto store = cast<memref::StoreOp>(access);
        Value slot =
            laneOwnSlot(b, loc, t, store.getMemRef(), store.getIndices());
        b.create<memref::StoreOp>(loc, store.getValue(), arrays[op], slot);
        store.erase();
      }
    }
  SmallVector<Operation *> rest;
  for (Operation *op : reductions) {
    if (!op->hasAttr("vx.lane_own") || !fits(op)) {
      rest.push_back(op);
      continue;
    }
    OpBuilder b(op);
    SmallVector<Value, 2> registers;
    for (Value input : laneReductionInputs(op)) {
      Operation *tile = allocaBehind(input);
      Value slot = laneOwnSlot(b, op->getLoc(), tiles.find(tile)->second, input,
                               ValueRange{});
      registers.push_back(
          b.create<memref::LoadOp>(op->getLoc(), arrays[tile], slot));
    }
    if (auto r = dyn_cast<vx::LaneReduceOp>(op))
      expandLaneReduction(b, r, /*device=*/true, registers, metal);
    else
      expandLaneReduction(b, cast<vx::LaneArgmaxOp>(op), /*device=*/true,
                          registers, metal);
  }
  // The accesses and the reductions are gone, so only the views are left.
  for (auto &[tile, t] : tiles)
    eraseLaneTile(tile, laneTileUsers(tile));
  return rest;
}

/// docs/lane_reductions.md: a lane that alone writes its element of a tile
/// keeps the element in a register, when the tile is only there for lane
/// reductions. Then the device copy of a kernel has no tile in memory. The
/// `vx.lane_element` stores say which lane writes an element. Expands each of
/// those reductions, and gives the others back.
static SmallVector<Operation *> expandLaneReductionsFromRegisters(
    gpu::GPUFuncOp f, ArrayRef<Operation *> reductions, bool metal) {
  auto tilesOf = [](Operation *op) {
    SmallVector<memref::AllocaOp, 2> tiles;
    auto add = [&](auto r, ValueRange inputs) {
      for (Value v : inputs)
        tiles.push_back(laneTile(r, v));
    };
    if (auto r = dyn_cast<vx::LaneReduceOp>(op))
      add(r, ValueRange{r.getInput()});
    else if (auto r = dyn_cast<vx::LaneArgmaxOp>(op))
      add(r, ValueRange{r.getValues(), r.getIndices()});
    return tiles;
  };
  // In the code of a block, the larger value pads with the first element,
  // which only lane 0 has. A count that is a multiple of 32 needs no pad.
  auto padsWithLane0 = [](Operation *op) {
    auto r = dyn_cast<vx::LaneReduceOp>(op);
    if (!r || r.getKind() != "max" || r.getSubgroup())
      return false;
    auto size = cast<MemRefType>(r.getInput().getType());
    auto count = r.getCount().getDefiningOp<arith::ConstantIntOp>();
    if (!count || size.isDynamicDim(0))
      return true;
    int64_t n = std::clamp<int64_t>(count.value(), 0, size.getDimSize(0));
    return n % 32 != 0;
  };
  llvm::SmallPtrSet<Operation *, 4> chosen;
  for (Operation *op : reductions)
    if (!padsWithLane0(op) &&
        llvm::all_of(tilesOf(op), [](auto t) { return static_cast<bool>(t); }))
      chosen.insert(op);
  // A reduction whose tile has another use reads the tile. So does every other
  // reduction of that tile.
  for (bool changed = true; changed;) {
    changed = false;
    for (Operation *op : reductions) {
      if (!chosen.contains(op))
        continue;
      bool subgroup = isa<vx::LaneReduceOp>(op)
                          ? cast<vx::LaneReduceOp>(op).getSubgroup()
                          : cast<vx::LaneArgmaxOp>(op).getSubgroup();
      StringRef level = subgroup ? "subgroup" : "block";
      for (memref::AllocaOp tile : tilesOf(op))
        if (!onlyLaneElements(tile, level, chosen)) {
          chosen.erase(op);
          changed = true;
          break;
        }
    }
  }
  // One register a row of a tile, as a stack slot in the entry block, which
  // LLVM puts in a register.
  using Row = std::pair<Operation *, int64_t>;
  llvm::MapVector<Row, Value> slots;
  llvm::SetVector<Operation *> tiles;
  Block &entry = f.getBody().front();
  OpBuilder atEntry(&entry, entry.begin());
  for (Operation *op : reductions)
    for (memref::AllocaOp tile : chosen.contains(op)
                                     ? tilesOf(op)
                                     : SmallVector<memref::AllocaOp, 2>{}) {
      tiles.insert(tile);
      Row key{tile, laneRow(op)};
      if (slots.count(key))
        continue;
      Type elem = tile.getType().getElementType();
      Location loc = tile.getLoc();
      Value slot =
          atEntry.create<memref::AllocaOp>(loc, MemRefType::get({}, elem));
      Value zero = isa<FloatType>(elem)
                       ? atEntry.create<arith::ConstantOp>(
                             loc, atEntry.getFloatAttr(elem, 0.0))
                       : atEntry.create<arith::ConstantOp>(
                             loc, atEntry.getIntegerAttr(elem, 0));
      atEntry.create<memref::StoreOp>(loc, zero, slot);
      slots[key] = slot;
    }
  SmallVector<Operation *> rest;
  for (Operation *op : reductions) {
    if (!chosen.contains(op)) {
      rest.push_back(op);
      continue;
    }
    OpBuilder b(op);
    SmallVector<Value, 2> registers;
    for (memref::AllocaOp tile : tilesOf(op))
      registers.push_back(b.create<memref::LoadOp>(
          op->getLoc(), slots[Row{tile, laneRow(op)}], ValueRange{}));
    if (auto r = dyn_cast<vx::LaneReduceOp>(op))
      expandLaneReduction(b, r, /*device=*/true, registers, metal);
    else
      expandLaneReduction(b, cast<vx::LaneArgmaxOp>(op), /*device=*/true,
                          registers, metal);
  }
  // The stores go to the registers of their rows. A store to a row that no
  // reduction reads goes nowhere. Then nothing uses the tiles.
  for (Operation *tile : tiles) {
    SmallVector<Operation *> users = laneTileUsers(tile);
    for (Operation *user : users)
      if (auto store = dyn_cast<memref::StoreOp>(user)) {
        auto slot = slots.find(Row{tile, laneRow(store)});
        if (slot == slots.end())
          continue;
        OpBuilder b(store);
        b.create<memref::StoreOp>(store.getLoc(), store.getValue(),
                                  slot->second);
      }
    eraseLaneTile(tile, users);
  }
  return rest;
}

/// Dialects the NVPTX pipeline in this file can lower to a device.
///
/// An allow-list, not a list of known-bad ops, and deliberately so: a kernel
/// body that grows something new should stop getting a device copy until
/// someone has decided what that op means on a GPU. The other direction fails
/// late and quietly -- an image that compiles but cannot load, blamed at the
/// far end on whatever the worker says last.
static bool isDeviceLowerableDialect(StringRef ns) {
  // `vector` entered the list with Vx#378 R1: the flat path's slice ops
  // (`o[i] = o[i] + v[j] * p`) emit vector.load / elementwise vector arith,
  // and `convert-vector-to-llvm` in deviceImageOf turns those into LLVM
  // vectors that NVPTX renders as wide (v4) loads -- the fix for the measured
  // per-SM load-issue bound. A function that a kernel calls can hold an
  // `affine.for`, which the device pipeline lowers.
  return ns == "affine" || ns == "arith" || ns == "cf" || ns == "gpu" ||
         ns == "math" || ns == "memref" || ns == "nvgpu" || ns == "scf" ||
         ns == "vector";
}

/// `vx.lookup`, or `vx.lookup_or_zero` with `zeroHigh`, as one read for each
/// lane. It stays in the `vector` dialect. In a GPU kernel at `-O1` and up,
/// `canonicalize` runs after this, so a consumer of one lane folds it.
static Value expandLookup(OpBuilder &b, Location loc, Value table, Value idx,
                          bool zeroHigh) {
  auto type = cast<VectorType>(table.getType());
  auto splat = [&](uint8_t v) -> Value {
    return arith::ConstantOp::create(b, loc, type,
                                     DenseElementsAttr::get(type, APInt(8, v)));
  };
  Value low = arith::AndIOp::create(b, loc, idx, splat(15));
  Value lanes = table;
  for (int64_t k = 0; k < type.getNumElements(); ++k) {
    Value i = vector::ExtractOp::create(b, loc, low, k);
    Value at = arith::IndexCastUIOp::create(b, loc, b.getIndexType(), i);
    Value byte = vector::ExtractOp::create(b, loc, table, OpFoldResult(at));
    lanes = vector::InsertOp::create(b, loc, byte, lanes, k);
  }
  if (!zeroHigh)
    return lanes;
  // An index of 128 or more is below 0 as `i8`.
  Value zero = splat(0);
  Value high =
      arith::CmpIOp::create(b, loc, arith::CmpIPredicate::slt, idx, zero);
  return arith::SelectOp::create(b, loc, high, zero, lanes);
}

/// Whether the device pipeline can take `op` as it is. `nvvm` ops are PTX
/// already. An `llvm` op, such as the `getelementptr` and `load` of a raw
/// pointer, lowers on the device too, except one that names a symbol: the
/// symbol is a host function or a host global.
static bool deviceAcceptsOp(Operation *op) {
  // The device module expands both lookups with `expandLookup`.
  if (isa<vx::LookupOp, vx::LookupOrZeroOp>(op))
    return true;
  Dialect *dialect = op->getDialect();
  if (!dialect)
    return false;
  StringRef ns = dialect->getNamespace();
  if (ns == "nvvm")
    return true;
  if (ns == "llvm")
    return !isa<LLVM::CallOp, LLVM::InvokeOp, LLVM::AddressOfOp>(op);
  return isDeviceLowerableDialect(ns);
}

/// What a device kernel needs copied into its `gpu.module` besides its own
/// body: the functions it calls, transitively, and the constant tables
/// (`memref.global constant`) they read. A `gpu.module` is its own symbol
/// table, so a kernel that calls a host function verifies only once the
/// callee is there too.
struct DeviceCallees {
  llvm::SetVector<func::FuncOp> funcs;
  llvm::SetVector<memref::GlobalOp> globals;
};

/// Add what `op`, an operation in a kernel or in one of its callees, needs to
/// `out`. False when it cannot run on the device: a callee without a body (an
/// `extern` or the runtime), recursion, a heap allocation inside a callee
/// (nothing frees it on the device), a global that is not a constant table, or
/// an operation no device pipeline lowers.
static bool collectDeviceCallees(Operation *op, ModuleOp module, bool inCallee,
                                 DeviceCallees &out,
                                 llvm::SmallPtrSetImpl<Operation *> &onStack) {
  if (auto call = dyn_cast<func::CallOp>(op)) {
    auto callee = module.lookupSymbol<func::FuncOp>(call.getCallee());
    if (!callee || callee.isExternal() || onStack.contains(callee))
      return false;
    if (out.funcs.contains(callee))
      return true;
    onStack.insert(callee);
    WalkResult r = callee.getBody().walk([&](Operation *inner) {
      return collectDeviceCallees(inner, module, /*inCallee=*/true, out,
                                  onStack)
                 ? WalkResult::advance()
                 : WalkResult::interrupt();
    });
    onStack.erase(callee);
    if (r.wasInterrupted())
      return false;
    out.funcs.insert(callee);
    return true;
  }
  if (auto get = dyn_cast<memref::GetGlobalOp>(op)) {
    auto global = module.lookupSymbol<memref::GlobalOp>(get.getName());
    if (!global || !global.getConstant() || !global.getInitialValue())
      return false;
    out.globals.insert(global);
    return true;
  }
  // A barrier in a callee becomes `gpu.barrier` in its device copy, as in a
  // kernel body.
  if (inCallee &&
      isa<func::ReturnOp, vx::BarrierOp, vx::SubgroupScheduleBarrierOp>(op))
    return true;
  if (inCallee && isa<memref::AllocOp>(op))
    return false;
  return deviceAcceptsOp(op);
}

/// The device-image pipelines a kernel's declared `arch:` can select.
///
/// `None` is not an error: a topology Vx cannot compile for still type-checks.
/// A row and its pipeline land together: a row without one would clone a body
/// into a `gpu.module` that nothing compiles (docs/gpu_backends.md, item 1).
///
/// `nvptx64` selects the NVVM pipeline in `deviceImageOf`, `spirv64` the
/// SPIR-V pipeline in `spirvImageOf`, and `applegpu` the Metal Shading Language
/// pipeline in `mslImageOf`. `spirv64` is what the Intel Arc's machine file
/// declares (fleet/arc-a770.vx).
enum class DevicePipeline { None, Nvptx, Spirv, Metal };

/// The pipeline a declared architecture names, `None` for one Vx has no
/// pipeline for.
static DevicePipeline pipelineForArch(StringRef arch) {
  if (arch == "nvptx64")
    return DevicePipeline::Nvptx;
  if (arch == "spirv64")
    return DevicePipeline::Spirv;
  if (arch == "applegpu")
    return DevicePipeline::Metal;
  return DevicePipeline::None;
}

/// The pipeline that compiles the placed kernel: determined by the
/// `arch` attribute on the operation.
///
/// Both code generators stamp the `arch` attribute from the topology's
/// descriptor (whether declared or built-in). A kernel with no `arch` attribute
/// or with an unrecognized architecture answers `None`.
///
/// `materializeGpuKernels` asks this to decide whether a kernel gets a device
/// copy, `spawnRunsOnDevice` asks it the same question about the `vx.spawn` the
/// kernel is outlined from, and the device-image step asks it again to decide
/// which pipeline compiles the copy. One answer, so a kernel cannot be admitted
/// for one architecture and compiled for another.
static DevicePipeline pipelineOfKernel(Operation *placed) {
  if (auto arch = placed->getAttrOfType<StringAttr>("arch"))
    return pipelineForArch(arch.getValue());
  return DevicePipeline::None;
}

/// The architecture a pipeline compiles for, as a machine file's `arch:` line
/// spells it: the words a refusal has to name when two kernels disagree.
static StringRef archNameOfPipeline(DevicePipeline pipeline) {
  switch (pipeline) {
  case DevicePipeline::Nvptx:
    return "nvptx64";
  case DevicePipeline::Spirv:
    return "spirv64";
  case DevicePipeline::Metal:
    return "applegpu";
  case DevicePipeline::None:
    // A kernel with no pipeline gets no device copy, so no refusal names it as
    // one of the architectures a program compiled for.
    llvm_unreachable("a kernel with no device pipeline has no architecture");
  }
}

// Read a buffer cell once before a `vx.spawn` when the region only reads it.
// A kernel that captured the cell would read the buffer through a host stack
// slot, which a GPU cannot read. After this, the cell has no uses in the
// region, so `promoteBufferCells` can turn it into a plain value.
static void readCellsBeforeSpawns(ModuleOp module) {
  module.walk([](vx::SpawnOp spawn) {
    llvm::MapVector<Value, SmallVector<memref::LoadOp>> reads;
    llvm::SmallPtrSet<Value, 4> written;
    spawn.getBody().walk([&](Operation *op) {
      for (Value v : op->getOperands()) {
        auto cell = v.getDefiningOp<memref::AllocaOp>();
        if (!cell || !isBufferSlotType(cell.getType()) ||
            spawn->isAncestor(cell))
          continue;
        if (auto load = dyn_cast<memref::LoadOp>(op))
          reads[v].push_back(load);
        else
          written.insert(v);
      }
    });
    OpBuilder builder(spawn);
    for (auto &[cell, loads] : reads) {
      if (written.contains(cell))
        continue;
      Value buffer = memref::LoadOp::create(builder, spawn.getLoc(), cell);
      for (memref::LoadOp load : loads) {
        load.getResult().replaceAllUsesWith(buffer);
        load.erase();
      }
    }
  });
}

// The value from the code around a region that every `vx.yield` of the region
// gives, or null if the region makes its value or yields none.
static Value capturedSpawnResult(vx::SpawnOp spawn) {
  if (spawn.getNumResults() != 1)
    return Value();
  Value value;
  WalkResult r = spawn.getBody().walk([&](vx::YieldOp y) {
    if (y.getNumOperands() == 0)
      return WalkResult::advance();
    if (y.getNumOperands() != 1 || (value && y.getOperand(0) != value))
      return WalkResult::interrupt();
    value = y.getOperand(0);
    return WalkResult::advance();
  });
  if (r.wasInterrupted() || !value ||
      spawn->isAncestor(value.getParentRegion()->getParentOp()))
    return Value();
  return value;
}

// A device region that yields a value from the code around it gives back the
// value the host already has. So the spawn's result is that value, and the
// region yields nothing. Without this, the region hands the value back through
// a host stack slot, which a GPU cannot write, and the region runs on the host.
static void forwardCapturedSpawnResults(ModuleOp module) {
  SmallVector<vx::SpawnOp> spawns;
  module.walk([&](vx::SpawnOp s) { spawns.push_back(s); });
  for (vx::SpawnOp spawn : spawns) {
    Value value = capturedSpawnResult(spawn);
    if (spawn.getTopology() == 0 || !value)
      continue;
    spawn.getBody().walk([](vx::YieldOp y) { y->setOperands({}); });
    OpBuilder builder(spawn);
    auto bare = vx::SpawnOp::create(builder, spawn.getLoc(), TypeRange{},
                                    spawn.getTopologyAttr());
    bare->setDiscardableAttrs(spawn->getDiscardableAttrDictionary());
    bare.getBody().takeBody(spawn.getBody());
    spawn.getResult(0).replaceAllUsesWith(value);
    spawn.erase();
  }
}

// A GPU region that ends in a number it computes gives the number back through
// a buffer of one element in the memory of the GPU. A transfer makes the
// buffer before the region, the region stores the number in it, and a
// transfer copies it back after the region. Without this, the region hands the
// number back through a host stack slot, which a GPU cannot write, and the
// region runs on the host. An `index` goes through the buffer as an `i64`.
static void returnSpawnNumbersThroughDeviceMemory(ModuleOp module) {
  SmallVector<vx::SpawnOp> spawns;
  module.walk([&](vx::SpawnOp s) { spawns.push_back(s); });
  for (vx::SpawnOp spawn : spawns) {
    if (spawn.getTopology() == 0 || spawn.getNumResults() != 1 ||
        !spawn.getResult(0).getType().isIntOrIndexOrFloat() ||
        pipelineOfKernel(spawn) == DevicePipeline::None ||
        !spawnRunsOnDevice(spawn, /*valueInDeviceMemory=*/true))
      continue;
    Location loc = spawn.getLoc();
    Type type = spawn.getResult(0).getType();
    Type elem =
        type.isIndex() ? Type(IntegerType::get(type.getContext(), 64)) : type;
    auto slotType = MemRefType::get({1}, elem);
    OpBuilder builder(spawn);
    // In the entry block, so that a region in a loop does not grow the stack.
    Operation *scope =
        spawn->getParentWithTrait<OpTrait::AutomaticAllocationScope>();
    assert(scope && "a spawn sits inside a function");
    {
      OpBuilder::InsertionGuard guard(builder);
      builder.setInsertionPointToStart(&scope->getRegion(0).front());
      Value host = memref::AllocaOp::create(builder, loc, slotType);
      builder.setInsertionPoint(spawn);
      Value out = vx::TransferOp::create(builder, loc, slotType, host,
                                         spawn.getTopologyAttr());
      spawn.getBody().walk([&](vx::YieldOp y) {
        if (y.getNumOperands() == 0)
          return;
        OpBuilder at(y);
        Value zero = arith::ConstantIndexOp::create(at, y.getLoc(), 0);
        Value value = y.getOperand(0);
        if (type.isIndex())
          value = arith::IndexCastOp::create(at, y.getLoc(), elem, value);
        memref::StoreOp::create(at, y.getLoc(), value, out, ValueRange{zero});
        y->setOperands({});
      });
      builder.setInsertionPointAfter(spawn);
      auto bare = vx::SpawnOp::create(builder, loc, TypeRange{},
                                      spawn.getTopologyAttr());
      bare->setDiscardableAttrs(spawn->getDiscardableAttrDictionary());
      bare.getBody().takeBody(spawn.getBody());
      auto home = vx::TransferOp::create(builder, loc, slotType, out,
                                         builder.getI32IntegerAttr(0));
      home->setAttr("source_topology", spawn.getTopologyAttr());
      Value zero = arith::ConstantIndexOp::create(builder, loc, 0);
      Value number =
          memref::LoadOp::create(builder, loc, home, ValueRange{zero});
      if (type.isIndex())
        number = arith::IndexCastOp::create(builder, loc, type, number);
      spawn.getResult(0).replaceAllUsesWith(number);
      placeTransferFree(cast<vx::TransferOp>(out.getDefiningOp()));
      placeTransferFree(home);
    }
    spawn.erase();
  }
}

/// The most static `.shared` storage a CUDA kernel can declare.
static constexpr int64_t kMaxStaticSharedBytes = 48 * 1024;

/// Why the linked LLVM cannot make a SPIR-V image, or nothing when it can.
///
/// Defined beside the target registration, at the image step, because that is
/// where LLVM's target registry is asked.
static std::optional<std::string> spirvTargetRefusal();

/// Whether `op`, in the body of a placed region, can run on the device.
/// A call or a constant table is added to `callees` when it can come along.
static bool runsOnDevice(Operation *op, ModuleOp module,
                         DevicePipeline pipeline, DeviceCallees &callees) {
  // The SPIR-V path's own rules, from the one place that holds them. NVPTX
  // compiles the shapes they name, so they apply to this pipeline alone.
  if (pipeline == DevicePipeline::Spirv && spirvRefusalOf(op))
    return false;
  // Rewritten to `gpu.return` and `gpu.barrier` in the device clone (Vx#379).
  // A `vx.launch_dim` leaves the region when it is outlined.
  if (isa<vx::YieldOp, vx::ReturnOp, vx::BarrierOp, vx::LaunchDimOp,
          vx::LaneOpInterface, vx::SubgroupScheduleBarrierOp>(op))
    return true;
  // A DYNAMIC shared-memory tile cannot become a `.shared` global (those
  // need a static shape), and leaving the alloca as-is ships a kernel that
  // faults: measured on an A100 as ILLEGAL_ADDRESS, because the stack slot
  // the alloca lowers to is then accessed through shared-typed pointers.
  // Refusing keeps the program on the host path, which computes the right
  // answer. A static one becomes a `.shared` global, which is what NVPTX
  // wants. The SPIR-V path refused every tile above.
  if (auto alloca = dyn_cast<memref::AllocaOp>(op)) {
    auto t = dyn_cast<MemRefType>(alloca.getType());
    auto space =
        t ? dyn_cast_or_null<IntegerAttr>(t.getMemorySpace()) : nullptr;
    if (space && space.getInt() == 3 && !t.hasStaticShape())
      return false;
  }
  if (isa<func::CallOp, memref::GetGlobalOp>(op)) {
    llvm::SmallPtrSet<Operation *, 8> onStack;
    return collectDeviceCallees(op, module, /*inCallee=*/false, callees,
                                onStack);
  }
  return deviceAcceptsOp(op);
}

/// Whether the region outlined from `spawn` can become a device image, by the
/// rules `materializeGpuKernels` applies to it later.
/// Whether `buffer` is a tile that `spawn` makes: an alloc in the region, or a
/// load of a slot of the region that holds only such allocs. The legacy code
/// generator keeps a tensor in a slot.
static bool dropsOwnBuffer(vx::SpawnOp spawn, Value buffer) {
  Operation *def = buffer.getDefiningOp();
  if (!def || !spawn->isProperAncestor(def))
    return false;
  if (isa<memref::AllocOp, memref::AllocaOp>(def))
    return true;
  auto load = dyn_cast<memref::LoadOp>(def);
  auto slot = load ? load.getMemRef().getDefiningOp<memref::AllocaOp>()
                   : memref::AllocaOp();
  if (!slot || !spawn->isProperAncestor(slot))
    return false;
  return llvm::all_of(slot->getUsers(), [&](Operation *user) {
    if (isa<memref::LoadOp>(user))
      return true;
    auto store = dyn_cast<memref::StoreOp>(user);
    if (!store || store.getValue() == slot.getResult())
      return false;
    Operation *from = store.getValue().getDefiningOp();
    return from && isa<memref::AllocOp, memref::AllocaOp>(from) &&
           spawn->isProperAncestor(from);
  });
}

/// With `valueInDeviceMemory`, a value that the region yields counts as a
/// store into GPU memory, as `returnSpawnNumbersThroughDeviceMemory` makes it.
static bool spawnRunsOnDevice(vx::SpawnOp spawn, bool valueInDeviceMemory,
                              std::string *spirvReason) {
  // No pipeline compiles the region, so it gets no device image.
  const DevicePipeline pipeline = pipelineOfKernel(spawn);
  if (pipeline == DevicePipeline::None)
    return false;
  // This LLVM cannot make the image the arch asks for. The region runs on the
  // host, as it did before the SPIR-V pipeline existed -- but say so here, so
  // that a region whose operands the host cannot read is refused with a
  // message rather than run and faulted.
  if (pipeline == DevicePipeline::Spirv && spirvTargetRefusal())
    return false;
  auto module = spawn->getParentOfType<ModuleOp>();
  DeviceCallees callees;
  // A region that yields a value it made hands it back through a host slot,
  // which no device can address whatever the pipeline: a memref of memrefs,
  // the shape a `vx.kernel` carries as `vx.result_slot`. A value from outside
  // the region is given back by `forwardCapturedSpawnResults`.
  bool forwarded =
      valueInDeviceMemory || static_cast<bool>(capturedSpawnResult(spawn));
  WalkResult r = spawn.getBody().walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (auto y = dyn_cast<vx::YieldOp>(op);
        y && y.getNumOperands() > 0 && !forwarded)
      return WalkResult::interrupt();
    // A fill becomes loops before the device clone is made.
    if (isa<linalg::FillOp>(op))
      return WalkResult::skip();
    // A drop of a tensor the region made becomes a `memref.dealloc`. A drop of
    // a stack slot, such as a register or shared tensor, is erased.
    if (auto drop = dyn_cast<vx::DropOp>(op))
      return dropsOwnBuffer(spawn, drop.getBuffer()) ? WalkResult::advance()
                                                     : WalkResult::interrupt();
    if (runsOnDevice(op, module, pipeline, callees))
      return WalkResult::advance();
    // The SPIR-V pipeline can say what keeps the region off the device.
    if (spirvReason && pipeline == DevicePipeline::Spirv)
      if (auto refusal = spirvRefusalOf(op))
        *spirvReason = *refusal;
    return WalkResult::interrupt();
  });
  return !r.wasInterrupted();
}

// Turn each cell that holds a buffer into plain values. The AST code generator
// keeps a tensor local in a cell (`memref<memref<..>>`), which the buffer
// deallocation analysis cannot follow, and which stops being promotable once
// identical blocks are merged and the cell becomes a block argument -- so this
// runs before anything else is rewritten. Only those cells: promoting every
// stack slot, as `mem2reg` does, also rewrote scalar locals, which changed
// what kernel extraction saw. A cell that cannot be promoted (one passed to a
// call) stays a cell.
static void promoteBufferCells(ModuleOp module) {
  module.walk([](func::FuncOp func) {
    SmallVector<PromotableAllocationOpInterface> cells;
    func.walk([&](memref::AllocaOp alloca) {
      if (isBufferSlotType(alloca.getType()))
        cells.push_back(cast<PromotableAllocationOpInterface>(*alloca));
    });
    if (cells.empty())
      return;
    OpBuilder builder(func.getContext());
    DominanceInfo dominance(func);
    (void)tryToPromoteMemorySlots(cells, builder, DataLayout::closest(func),
                                  dominance);
  });
}

// Where a buffer that a drop or a return names came from, under
// drops (a module marked `vx.drops`, as every module the code generators
// write is).
enum class BufferOrigin {
  // A heap buffer this function owns: a `memref.alloc`, a tensor a call
  // returned, or a parameter taken by value (`vx.owned`).
  Heap,
  // A buffer in another memory, freed through the plugin that allocated it: a
  // transfer's copy, a placed parameter taken by value, or a call's placed
  // result. Its topology says which device.
  Placed,
  // Storage a drop does not free: a stack slot, a global, or a shared-memory
  // tile.
  NotFreed,
  // A view of another buffer, or a parameter taken by reference.
  Borrowed,
  // A heap buffer on some paths, and a view on the others: a variable that
  // held a view and then got a tensor of its own. Its drop has a moved flag,
  // which the checker keeps set while the variable holds the view.
  HeapOrView,
  Unknown,
  // Only inside originOf: no path to the value brings a buffer, as for a loop
  // value whose paths are poison or the loop itself. The other paths decide.
  Undecided,
};

// Free a placed buffer through the plugin that allocated it. The legacy code
// generator gives a placed tensor its memory space in the type; the free
// takes the plain memref, as the transfer handed it out.
static void freePlaced(OpBuilder &builder, Location loc, Value buffer,
                       int32_t topology) {
  auto type = cast<MemRefType>(buffer.getType());
  if (type.getMemorySpace()) {
    auto plain = MemRefType::get(type.getShape(), type.getElementType(),
                                 type.getLayout());
    buffer = builder.create<memref::MemorySpaceCastOp>(loc, plain, buffer);
  }
  builder.create<vx::FreeOp>(loc, buffer, topology);
}

// Whether parameter `i` of the function `call` reaches is taken by value.
static bool takesOwnership(func::CallOp call, unsigned i) {
  auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
      call, call.getCalleeAttr());
  return callee && callee.getArgAttr(i, "vx.owned");
}

// The same for a call through a function value, whose operand 0 is the
// function. The code generators list in `vx.owned_args` the arguments that
// its type takes by value.
static bool takesOwnership(func::CallIndirectOp call, unsigned i) {
  auto owned = call->getAttrOfType<DenseI32ArrayAttr>("vx.owned_args");
  return owned && i > 0 &&
         llvm::is_contained(owned.asArrayRef(), static_cast<int32_t>(i - 1));
}

// Whether parameter `i` of the function `call` reaches takes a placed tensor
// by value, which that function then frees through its plugin.
static bool takesPlaced(func::CallOp call, unsigned i) {
  auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
      call, call.getCalleeAttr());
  return callee && placedTopology(callee.getArgAttr(i, "vx.placed"));
}

// Marks where `buffer` starts or stops being used. The marker names the
// buffer by its pointer, because the `llvm.alloca` comes later.
// `vx-lifetime-markers-on-allocas` then puts the alloca in its place.
template <typename Marker>
static void markLifetime(OpBuilder &b, Location loc, Value buffer) {
  Value index = memref::ExtractAlignedPointerAsIndexOp::create(b, loc, buffer);
  Value address = arith::IndexCastOp::create(b, loc, b.getI64Type(), index);
  Value ptr = LLVM::IntToPtrOp::create(
      b, loc, LLVM::LLVMPointerType::get(b.getContext()), address);
  Marker::create(b, loc, ptr);
}

// Under drops a heap buffer has a `memref.dealloc`, which upstream promotion
// refuses, and a buffer passed by value is freed by the function that takes
// it, which upstream promotion does not know. So a small buffer is promoted
// here when nothing takes it by value, returns it or branches with it.
//
// Each dealloc becomes the end of the buffer's lifetime, and the place of the
// allocation its start. The stack slot moves to the entry block later, so
// LLVM can then give two buffers that are not used at the same time one
// slot. A task stack has a fixed size, so this matters there.
static void promoteOwnedBuffers(Region &region, RewriterBase &rewriter) {
  SmallVector<memref::AllocOp> allocs;
  region.walk([&](memref::AllocOp a) { allocs.push_back(a); });
  for (memref::AllocOp alloc : allocs) {
    MemRefType type = alloc.getType();
    if (!type.hasStaticShape() || !type.getLayout().isIdentity() ||
        !type.getElementType().isIntOrIndexOrFloat())
      continue;
    int64_t bits =
        type.getNumElements() * type.getElementType().getIntOrFloatBitWidth();
    if (bits > 4096 * 8)
      continue;
    SmallVector<Value> aliases{alloc.getResult()};
    SmallVector<memref::DeallocOp> deallocs;
    bool escapes = false;
    for (size_t i = 0; i < aliases.size() && !escapes; ++i) {
      for (OpOperand &use : aliases[i].getUses()) {
        Operation *user = use.getOwner();
        if (auto view = dyn_cast<ViewLikeOpInterface>(user);
            view && view.getViewSource() == aliases[i]) {
          aliases.push_back(user->getResult(0));
        } else if (auto d = dyn_cast<memref::DeallocOp>(user)) {
          deallocs.push_back(d);
        } else if (auto call = dyn_cast<func::CallOp>(user)) {
          escapes |= takesOwnership(call, use.getOperandNumber()) ||
                     takesPlaced(call, use.getOperandNumber());
        } else if (auto call = dyn_cast<func::CallIndirectOp>(user)) {
          escapes |= takesOwnership(call, use.getOperandNumber());
        } else if (isa<func::ReturnOp, BranchOpInterface,
                       RegionBranchTerminatorOpInterface,
                       memref::ExtractAlignedPointerAsIndexOp>(user) ||
                   llvm::any_of(user->getResultTypes(), [](Type t) {
                     return isa<BaseMemRefType>(t);
                   })) {
          // A select or a region result can carry the buffer to a dealloc
          // that this loop does not see.
          escapes = true;
        }
      }
    }
    if (escapes)
      continue;
    OpBuilder::InsertionGuard guard(rewriter);
    rewriter.setInsertionPoint(alloc);
    auto alloca = memref::AllocaOp::create(rewriter, alloc.getLoc(), type,
                                           alloc.getAlignmentAttr());
    markLifetime<LLVM::LifetimeStartOp>(rewriter, alloc.getLoc(),
                                        alloca.getResult());
    rewriter.replaceOp(alloc, alloca.getResult());
    for (memref::DeallocOp d : deallocs) {
      rewriter.setInsertionPoint(d);
      markLifetime<LLVM::LifetimeEndOp>(rewriter, d.getLoc(),
                                        alloca.getResult());
      rewriter.eraseOp(d);
    }
  }
}

// The buffer behind `v`: through a `memref.cast`, and through the
// `unrealized_conversion_cast` the legacy code generator uses for the same
// change of memref type.
static Value castSource(Value v) {
  while (true) {
    if (auto cast = v.getDefiningOp<memref::CastOp>()) {
      v = cast.getSource();
      continue;
    }
    if (auto cast = v.getDefiningOp<UnrealizedConversionCastOp>();
        cast && cast->getNumOperands() == 1 &&
        isa<MemRefType>(cast->getOperand(0).getType())) {
      v = cast->getOperand(0);
      continue;
    }
    return v;
  }
}

static BufferOrigin originOf(Value v, llvm::SmallPtrSetImpl<void *> &seen,
                             std::optional<int32_t> &topology);

// The origin of every value in `values`, when they all have the same one.
static BufferOrigin commonOrigin(ArrayRef<Value> values,
                                 llvm::SmallPtrSetImpl<void *> &seen,
                                 std::optional<int32_t> &topology) {
  std::optional<BufferOrigin> common;
  for (Value v : values) {
    // A value already being looked at, round a loop: the other paths decide.
    if (seen.contains(v.getAsOpaquePointer()))
      continue;
    // The poison that promoting a cell gives a path with no store: no buffer
    // arrives that way, so the other paths decide.
    if (v.getDefiningOp<ub::PoisonOp>())
      continue;
    std::optional<int32_t> here;
    BufferOrigin o = originOf(v, seen, here);
    if (o == BufferOrigin::Undecided)
      continue;
    if (topology && here && *topology != *here)
      return BufferOrigin::Unknown;
    if (common && *common != o) {
      auto heapOrView = [](BufferOrigin x) {
        return x == BufferOrigin::Heap || x == BufferOrigin::Borrowed ||
               x == BufferOrigin::HeapOrView;
      };
      if (!heapOrView(*common) || !heapOrView(o))
        return BufferOrigin::Unknown;
      o = BufferOrigin::HeapOrView;
    }
    common = o;
    if (here)
      topology = here;
  }
  return common.value_or(BufferOrigin::Undecided);
}

// The legacy code generator keeps a `let mut` tensor in a cell, a memref of
// memrefs. The origin of the buffers that are stored into `cell`.
static BufferOrigin cellOrigin(Value cell, llvm::SmallPtrSetImpl<void *> &seen,
                               std::optional<int32_t> &topology) {
  if (!cell.getDefiningOp<memref::AllocaOp>())
    return BufferOrigin::Unknown;
  SmallVector<Value> stored;
  for (Operation *user : cell.getUsers()) {
    if (auto store = dyn_cast<memref::StoreOp>(user)) {
      if (store.getMemRef() != cell)
        return BufferOrigin::Unknown;
      stored.push_back(store.getValueToStore());
    } else if (auto call = dyn_cast<func::CallOp>(user)) {
      // `&t`, passed as a pointer to the cell: the function borrows it.
      for (OpOperand &operand : call->getOpOperands())
        if (operand.get() == cell &&
            takesOwnership(call, operand.getOperandNumber()))
          return BufferOrigin::Unknown;
    } else if (auto call = dyn_cast<func::CallIndirectOp>(user)) {
      // `g(&mut t)` with a function value `g`: the function borrows the cell
      // too. A tensor given by value goes as its buffer, never as the cell.
      if (call.getCallee() == cell)
        return BufferOrigin::Unknown;
    } else if (user->hasAttr("vx.task_borrows")) {
      // Handed to a task, which borrows it as a call does.
      continue;
    } else if (!isa<memref::LoadOp>(user)) {
      return BufferOrigin::Unknown; // the cell itself escapes
    }
  }
  return commonOrigin(stored, seen, topology);
}

static BufferOrigin originOf(Value v, llvm::SmallPtrSetImpl<void *> &seen,
                             std::optional<int32_t> &topology) {
  v = castSource(v);
  seen.insert(v.getAsOpaquePointer());
  // What is read back from a cell is one of the buffers stored into it.
  if (auto load = v.getDefiningOp<memref::LoadOp>())
    return cellOrigin(load.getMemRef(), seen, topology);
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    Block *block = arg.getOwner();
    auto func = dyn_cast<func::FuncOp>(block->getParentOp());
    if (func && !block->isEntryBlock()) {
      // A value merged from the branches into this block.
      SmallVector<Value> incoming;
      for (auto it = block->pred_begin(); it != block->pred_end(); ++it) {
        auto branch = dyn_cast<BranchOpInterface>((*it)->getTerminator());
        if (!branch)
          return BufferOrigin::Unknown;
        SuccessorOperands forwarded =
            branch.getSuccessorOperands(it.getSuccessorIndex());
        if (forwarded.isOperandProduced(arg.getArgNumber()))
          return BufferOrigin::Unknown;
        incoming.push_back(forwarded[arg.getArgNumber()]);
      }
      return commonOrigin(incoming, seen, topology);
    }
    if (!func)
      return BufferOrigin::Unknown;
    if (func.getArgAttr(arg.getArgNumber(), "vx.owned"))
      return BufferOrigin::Heap;
    if (Attribute placed = func.getArgAttr(arg.getArgNumber(), "vx.placed")) {
      topology = placedTopology(placed);
      return topology ? BufferOrigin::Placed : BufferOrigin::NotFreed;
    }
    return BufferOrigin::Borrowed;
  }
  Operation *def = v.getDefiningOp();
  // In a task, a heap buffer of the function that started it. After a join,
  // the tensor that the task gave. In the call of a closure, a tensor that the
  // closure holds and its body moves.
  if (def && (def->hasAttr("vx.task_takes") || def->hasAttr("vx.task_gives") ||
              def->hasAttr("vx.closure_takes")))
    return BufferOrigin::Heap;
  // A spawn region's value: a buffer made outside the region and handed out.
  if (auto spawn = dyn_cast_or_null<vx::SpawnOp>(def)) {
    unsigned i = cast<OpResult>(v).getResultNumber();
    Value yielded;
    for (Block &block : spawn.getBody()) {
      auto yield = dyn_cast<vx::YieldOp>(block.getTerminator());
      if (!yield)
        continue;
      Value value = castSource(yield.getOperand(i));
      if (yielded && value != yielded)
        return BufferOrigin::Unknown;
      yielded = value;
    }
    if (!yielded)
      return BufferOrigin::Unknown;
    // Made outside the region, or read from a cell made outside it.
    Value outside = yielded;
    if (auto load = yielded.getDefiningOp<memref::LoadOp>())
      outside = load.getMemRef();
    if (spawn->isAncestor(outside.getParentRegion()->getParentOp()))
      return BufferOrigin::Unknown;
    return originOf(yielded, seen, topology);
  }
  if (auto alloc = dyn_cast_or_null<vx::AllocOp>(def)) {
    topology = alloc.getTargetTopology();
    return BufferOrigin::Placed;
  }
  if (auto transfer = dyn_cast_or_null<vx::TransferOp>(def)) {
    // A shared-memory tile is scratch on the stack.
    auto scope = transfer->getAttrOfType<StringAttr>("scope");
    if (scope && scope.getValue() == "sm")
      return BufferOrigin::NotFreed;
    topology = transfer.getTargetTopology();
    return BufferOrigin::Placed;
  }
  if (auto call = dyn_cast_or_null<func::CallOp>(def)) {
    auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
        call, call.getCalleeAttr());
    if (callee) {
      unsigned i = cast<OpResult>(v).getResultNumber();
      if (std::optional<int32_t> placed =
              placedTopology(callee.getResultAttr(i, "vx.placed"))) {
        topology = placed;
        return BufferOrigin::Placed;
      }
    }
    return BufferOrigin::Heap;
  }
  if (isa<memref::AllocOp>(def))
    return BufferOrigin::Heap;
  if (isa<memref::AllocaOp, memref::GetGlobalOp>(def))
    return BufferOrigin::NotFreed;
  // A view, also one built over memory from elsewhere (`tensor_view_2d`) or
  // read out of a struct field, both of which reach a memref through a cast.
  if (isa<ViewLikeOpInterface, UnrealizedConversionCastOp>(def))
    return BufferOrigin::Borrowed;
  return BufferOrigin::Unknown;
}

static BufferOrigin originOf(Value v, std::optional<int32_t> &topology) {
  llvm::SmallPtrSet<void *, 8> seen;
  BufferOrigin origin = originOf(v, seen, topology);
  return origin == BufferOrigin::Undecided ? BufferOrigin::Unknown : origin;
}

static BufferOrigin originOf(Value v) {
  std::optional<int32_t> topology;
  return originOf(v, topology);
}

// Whether `v` is the cell of a `let mut` tensor, and holds a heap buffer.
static bool holdsHeapBuffer(Value v) {
  auto type = dyn_cast<MemRefType>(v.getType());
  if (!type || type.getRank() != 0 || !isa<MemRefType>(type.getElementType()))
    return false;
  llvm::SmallPtrSet<void *, 8> seen;
  std::optional<int32_t> topology;
  return cellOrigin(v, seen, topology) == BufferOrigin::Heap;
}

// The call that fills `slot`, the stack slot of a statically shaped result: the
// one that takes it first. Null for a stack buffer that no call fills, which is
// not a result.
static func::CallOp resultSlotFill(memref::AllocaOp slot) {
  func::CallOp fill;
  for (Operation *user : slot->getUsers())
    if (auto c = dyn_cast<func::CallOp>(user); c && c.getNumOperands() > 0 &&
                                               c.getOperand(0) == slot &&
                                               c.getNumResults() == 0)
      fill = c;
  return fill;
}

// A statically shaped result comes back in a stack slot the caller allocates
// once, in its entry block. A function that takes it by value frees it, so a
// result that is passed by value gets a heap buffer instead, allocated where
// the call that fills it is.
static LogicalResult giveMovedResultsHeapSlots(ModuleOp module) {
  // The slots a result leaves through: passed by value, or kept somewhere it
  // can meet buffers from the heap -- stored into a cell or a struct field, or
  // passed along a branch. Their drops then see heap buffers only.
  llvm::SetVector<memref::AllocaOp> slots;
  auto slotOf = [](Value v) {
    return castSource(v).getDefiningOp<memref::AllocaOp>();
  };
  module.walk([&](Operation *op) {
    if (auto call = dyn_cast<func::CallOp>(op)) {
      for (unsigned i = 0; i < call.getNumOperands(); ++i)
        if (takesOwnership(call, i))
          if (auto slot = slotOf(call.getOperand(i)))
            slots.insert(slot);
    } else if (auto call = dyn_cast<func::CallIndirectOp>(op)) {
      for (unsigned i = 0; i < call->getNumOperands(); ++i)
        if (takesOwnership(call, i))
          if (auto slot = slotOf(call->getOperand(i)))
            slots.insert(slot);
    } else if (auto store = dyn_cast<memref::StoreOp>(op)) {
      if (isa<MemRefType>(store.getValueToStore().getType()))
        if (auto slot = slotOf(store.getValueToStore()))
          slots.insert(slot);
    } else if (isa<BranchOpInterface>(op)) {
      for (Value v : op->getOperands())
        if (isa<MemRefType>(v.getType()))
          if (auto slot = slotOf(v))
            slots.insert(slot);
    } else if (auto cast = dyn_cast<UnrealizedConversionCastOp>(op)) {
      // Into a struct field's descriptor: the struct frees it when it is
      // dropped. A task that borrows a cell does not free it.
      if (cast->getNumOperands() == 1 && !cast->hasAttr("vx.task_borrows") &&
          isa<MemRefType>(cast->getOperand(0).getType()) &&
          !isa<MemRefType>(cast->getResult(0).getType()))
        if (auto slot = slotOf(cast->getOperand(0)))
          slots.insert(slot);
    }
  });
  for (memref::AllocaOp slot : slots) {
    // checkMovedArguments reports a stack buffer that is not a result and is
    // passed by value.
    func::CallOp fill = resultSlotFill(slot);
    if (!fill)
      continue;
    DominanceInfo dominance(fill->getParentOfType<func::FuncOp>());
    for (Operation *user : slot->getUsers())
      if (user != fill && !dominance.properlyDominates(fill, user))
        return user->emitError("a result slot is used before the call that "
                               "fills it");
    OpBuilder builder(fill);
    auto heap = memref::AllocOp::create(builder, slot.getLoc(), slot.getType());
    slot.replaceAllUsesWith(heap.getResult());
    slot.erase();
  }
  return success();
}

// A function that takes a tensor by value frees it with `free`. A placed
// buffer came from a plugin, and only that plugin can free it. So the call
// gets a heap copy, and the placed buffer is freed after the copy. The
// checker lets only host memory reach such a parameter, so the host can read
// the buffer.
static void copyPlacedArgumentsToTheHeap(ModuleOp module) {
  module.walk([&](func::CallOp call) {
    for (OpOperand &operand : call->getOpOperands()) {
      if (!takesOwnership(call, operand.getOperandNumber()))
        continue;
      auto type = dyn_cast<MemRefType>(operand.get().getType());
      std::optional<int32_t> topology;
      if (!type || type.getMemorySpace() ||
          originOf(operand.get(), topology) != BufferOrigin::Placed ||
          !topology)
        continue;
      OpBuilder builder(call);
      Location loc = call.getLoc();
      SmallVector<Value> sizes;
      for (int64_t d = 0; d < type.getRank(); ++d)
        if (type.isDynamicDim(d))
          sizes.push_back(
              memref::DimOp::create(builder, loc, operand.get(), d));
      auto copy = memref::AllocOp::create(
          builder, loc, MemRefType::get(type.getShape(), type.getElementType()),
          sizes);
      memref::CopyOp::create(builder, loc, operand.get(), copy);
      freePlaced(builder, loc, operand.get(), *topology);
      Value owned = copy.getResult();
      if (owned.getType() != type)
        owned = memref::CastOp::create(builder, loc, type, owned);
      operand.set(owned);
    }
  });
}

// Every tensor passed by value must be a heap buffer: the function that takes
// it frees it.
static LogicalResult checkMovedArguments(ModuleOp module) {
  LogicalResult result = success();
  auto check = [&](auto call) {
    for (unsigned i = 0; i < call->getNumOperands(); ++i)
      if (takesOwnership(call, i) &&
          originOf(call->getOperand(i)) != BufferOrigin::Heap) {
        call.emitError("argument ")
            << i << " is passed by value but is not a heap buffer this "
            << "function owns";
        result = failure();
      }
  };
  module.walk([&](func::CallOp call) { check(call); });
  module.walk([&](func::CallIndirectOp call) { check(call); });
  return result;
}

// A function returns a `?`-shaped tensor by handing back a buffer, which its
// caller then owns and frees. One that returns a view, or a parameter it only
// borrows, returns a copy instead. A `vx.reference` result is a reference to a
// tensor, and is returned as it is.
static LogicalResult returnOwnedBuffers(ModuleOp module) {
  LogicalResult result = success();
  module.walk([&](func::ReturnOp ret) {
    auto func = ret->getParentOfType<func::FuncOp>();
    for (OpOperand &operand : ret->getOpOperands()) {
      auto type = dyn_cast<MemRefType>(operand.get().getType());
      // A tensor placed in another memory is left as it was.
      if (!type || type.getMemorySpace())
        continue;
      if (func &&
          func.getResultAttr(operand.getOperandNumber(), "vx.reference"))
        continue;
      // A placed result moves to the caller as it is. A copy here would read
      // device memory on the host.
      if (func && func.getResultAttr(operand.getOperandNumber(), "vx.placed"))
        continue;
      BufferOrigin origin = originOf(operand.get());
      // A placed buffer goes to the caller, which frees it on its device.
      if (origin == BufferOrigin::Heap || origin == BufferOrigin::Placed)
        continue;
      if (origin == BufferOrigin::Unknown ||
          origin == BufferOrigin::HeapOrView) {
        ret.emitError("returns a buffer whose origin is not known");
        result = failure();
        continue;
      }
      OpBuilder builder(ret);
      Location loc = ret.getLoc();
      SmallVector<Value> sizes;
      for (int64_t d = 0; d < type.getRank(); ++d)
        if (type.isDynamicDim(d))
          sizes.push_back(
              memref::DimOp::create(builder, loc, operand.get(), d));
      auto copy = memref::AllocOp::create(
          builder, loc, MemRefType::get(type.getShape(), type.getElementType()),
          sizes);
      memref::CopyOp::create(builder, loc, operand.get(), copy);
      Value owned = copy.getResult();
      if (owned.getType() != type)
        owned = memref::CastOp::create(builder, loc, type, owned);
      operand.set(owned);
    }
  });
  return result;
}

// Turn each `vx.drop` into a `memref.dealloc` of a heap buffer this function
// owns, guarded by its moved flag when it has one. A drop of storage nobody
// frees is erased. So is a drop inside a `vx.spawn`: freeing inside device
// regions is not done yet.
static LogicalResult lowerDrops(ModuleOp module) {
  SmallVector<vx::DropOp> drops;
  module.walk([&](vx::DropOp d) { drops.push_back(d); });
  for (vx::DropOp d : drops) {
    // A struct owns its tensor fields. A field whose type names a device memory
    // came from that memory's plugin. Every other buffer stored into one is on
    // the heap (see giveMovedResultsHeapSlots).
    std::optional<int32_t> topology;
    BufferOrigin origin = BufferOrigin::Heap;
    if (d.getField() && d.getPlaced()) {
      topology = *d.getPlaced();
      origin = BufferOrigin::Placed;
    } else if (!d.getField()) {
      origin = originOf(d.getBuffer(), topology);
    }
    if (d.getOwnedOnly() && origin != BufferOrigin::Heap &&
        origin != BufferOrigin::Placed)
      origin = BufferOrigin::NotFreed;
    // A variable that holds a view, and can get a tensor of its own later. The
    // checker keeps its moved flag set while it holds the view, so the drop
    // frees only a tensor of its own, and never one that is a view on every
    // path.
    if (origin == BufferOrigin::HeapOrView)
      origin = d.getMoved() ? BufferOrigin::Heap : BufferOrigin::Unknown;
    else if (origin == BufferOrigin::Borrowed && d.getMoved())
      origin = BufferOrigin::NotFreed;
    if (origin == BufferOrigin::Unknown)
      return d.emitError("vx.drop of a buffer whose origin is not known");
    if (origin == BufferOrigin::Borrowed)
      return d.emitError("vx.drop of a buffer this function does not own");
    // A placed buffer is freed through its plugin. A drop inside a device
    // region frees a tensor the region made, so it becomes a `dealloc` that
    // goes into the kernel with the rest of the region.
    auto type = dyn_cast<MemRefType>(d.getBuffer().getType());
    const bool placed = origin == BufferOrigin::Placed && topology;
    if ((origin != BufferOrigin::Heap && !placed) || !type ||
        (!placed && type.getMemorySpace())) {
      d.erase();
      continue;
    }
    OpBuilder builder(d);
    Location loc = d.getLoc();
    if (Value moved = d.getMoved()) {
      Value yes = arith::ConstantIntOp::create(builder, loc, 1, 1);
      Value notMoved = arith::XOrIOp::create(builder, loc, moved, yes);
      auto ifOp = scf::IfOp::create(builder, loc, notMoved);
      builder.setInsertionPointToStart(&ifOp.getThenRegion().front());
    }
    // Placed memory goes back to the plugin that allocated it.
    if (placed)
      freePlaced(builder, loc, d.getBuffer(), *topology);
    else
      memref::DeallocOp::create(builder, loc, d.getBuffer());
    d.erase();
  }
  return success();
}

// A fresh heap buffer that no drop names and that nothing takes is a
// temporary: `g()` in `f(&g())`. It is freed after its last use, when every
// use is in the block that made it; anywhere else it is left unfreed. An owner
// always has a drop or is taken, so this frees no owner.
static void freeTemporaries(ModuleOp module) {
  SmallVector<Value> fresh;
  module.walk([&](Operation *op) {
    if (!op->getParentOfType<func::FuncOp>() ||
        op->getParentOfType<vx::SpawnOp>())
      return;
    // A `vx.reference` result names a tensor that the caller does not own.
    auto call = dyn_cast<func::CallOp>(op);
    auto callee =
        call ? module.lookupSymbol<func::FuncOp>(call.getCallee()) : nullptr;
    if (isa<memref::AllocOp, vx::AllocOp, func::CallOp>(op))
      for (Value r : op->getResults())
        if (auto type = dyn_cast<MemRefType>(r.getType());
            type && !type.getMemorySpace() &&
            !(callee &&
              callee.getResultAttr(cast<OpResult>(r).getResultNumber(),
                                   "vx.reference")))
          fresh.push_back(r);
  });
  for (Value buffer : fresh) {
    Block *home = buffer.getParentBlock();
    SmallVector<Value> aliases{buffer};
    Operation *last = buffer.getDefiningOp();
    bool keep = false;
    for (size_t i = 0; i < aliases.size() && !keep; ++i) {
      for (OpOperand &use : aliases[i].getUses()) {
        Operation *user = use.getOwner();
        Operation *here = home->findAncestorOpInBlock(*user);
        // A drop frees it, or code written by hand (an `mlir!` block) already
        // does.
        if (!here || isa<vx::DropOp, memref::DeallocOp>(user) ||
            user->getParentOfType<vx::SpawnOp>()) {
          keep = true;
          break;
        }
        auto store = dyn_cast<memref::StoreOp>(user);
        if (auto view = dyn_cast<ViewLikeOpInterface>(user);
            view && view.getViewSource() == aliases[i]) {
          aliases.push_back(user->getResult(0));
        } else if (auto load = dyn_cast<memref::LoadOp>(user);
                   load && load.getMemRef() == aliases[i] &&
                   isa<MemRefType>(load.getType())) {
          // A read of the cell below: the buffer again.
          aliases.push_back(load.getResult());
        } else if (store && store.getValueToStore() == aliases[i]) {
          // The legacy code generator passes `&t` as a pointer to a cell
          // holding the buffer. A local cell stored into once is another name
          // for it; anything else keeps it.
          Value cell = store.getMemRef();
          keep = !cell.getDefiningOp<memref::AllocaOp>() ||
                 llvm::count_if(cell.getUsers(), [](Operation *u) {
                   return isa<memref::StoreOp>(u);
                 }) != 1;
          if (!keep)
            aliases.push_back(cell);
        } else if (auto call = dyn_cast<func::CallOp>(user)) {
          keep = takesOwnership(call, use.getOperandNumber()) ||
                 takesPlaced(call, use.getOperandNumber());
        } else if (auto call = dyn_cast<func::CallIndirectOp>(user)) {
          keep = takesOwnership(call, use.getOperandNumber());
        } else if (isa<vx::TransferOp>(user)) {
          // A transfer copies the buffer, so it is only a read.
        } else if (isa<func::ReturnOp, BranchOpInterface,
                       RegionBranchTerminatorOpInterface,
                       memref::ExtractAlignedPointerAsIndexOp,
                       UnrealizedConversionCastOp>(user) ||
                   user->getDialect()->getNamespace() == "vx" ||
                   user->getDialect()->getNamespace() == "llvm") {
          keep = true;
        }
        if (keep)
          break;
        if (last->isBeforeInBlock(here))
          last = here;
      }
    }
    if (keep || last->hasTrait<OpTrait::IsTerminator>())
      continue;
    OpBuilder builder(last->getContext());
    builder.setInsertionPointAfter(last);
    // A call's placed result goes back to the plugin that allocated it.
    std::optional<int32_t> topology;
    if (originOf(buffer, topology) == BufferOrigin::Placed && topology)
      freePlaced(builder, last->getLoc(), buffer, *topology);
    else
      memref::DeallocOp::create(builder, last->getLoc(), buffer);
  }
}

// A `vx.alloc` of host memory, or one inside a `vx.spawn` region, where the
// device allocates from its own memory, is a plain allocation.
static void lowerHostAllocs(ModuleOp module) {
  SmallVector<vx::AllocOp> allocs;
  module.walk([&](vx::AllocOp alloc) {
    if (alloc.getTargetTopology() == 0 || alloc->getParentOfType<vx::SpawnOp>())
      allocs.push_back(alloc);
  });
  for (vx::AllocOp alloc : allocs) {
    OpBuilder builder(alloc);
    auto plain = memref::AllocOp::create(builder, alloc.getLoc(),
                                         cast<MemRefType>(alloc.getType()),
                                         alloc.getDynamicSizes());
    alloc.replaceAllUsesWith(plain.getResult());
    alloc.erase();
  }
}

// `malloc` gives memory aligned for every scalar type: 16 bytes on the 64-bit
// targets Vx builds for.
static constexpr int64_t kMallocAlign = 16;

static Value callCFunction(OpBuilder &b, Location loc,
                           FailureOr<LLVM::LLVMFuncOp> fn, ValueRange args) {
  assert(succeeded(fn) && "a C function must have one matching declaration");
  auto call = LLVM::CallOp::create(b, loc, *fn, args);
  return call.getNumResults() ? call.getResult() : Value();
}

static bool isWasm32Host(ModuleOp module) {
  auto triple = module->getAttrOfType<StringAttr>(
      LLVM::LLVMDialect::getTargetTripleAttrName());
  return triple &&
         llvm::Triple(triple.getValue()).getArch() == llvm::Triple::wasm32;
}

// A program can define its own write or abort. Only call libc if the
// symbol is free or already has a declaration of this type.
static bool canCallLibc(ModuleOp module, StringRef name,
                        LLVM::LLVMFunctionType type) {
  Operation *symbol = module.lookupSymbol(name);
  auto fn = dyn_cast_or_null<LLVM::LLVMFuncOp>(symbol);
  return !symbol || (fn && fn.isExternal() && fn.getFunctionType() == type);
}

static void writeHostError(OpBuilder &b, Location loc, ModuleOp module,
                           const llvm::Twine &name, StringRef message) {
  Value text = LLVM::createGlobalString(loc, b, name.str(), message,
                                        LLVM::Linkage::Internal);
  Type ptr = text.getType(), i32 = b.getI32Type(), i64 = b.getI64Type();
  // Use C's size directly when possible. The ABI pass adapts an existing
  // declaration with Vx's 64-bit sizes on wasm32.
  auto cType = LLVM::LLVMFunctionType::get(i32, {i32, ptr, i32});
  bool use32 = isWasm32Host(module) && canCallLibc(module, "write", cType);
  Type size = use32 ? i32 : i64;
  if (use32 || canCallLibc(module, "write", vx::writeType(b.getContext()))) {
    Value fd = LLVM::ConstantOp::create(b, loc, i32, 2);
    Value len = LLVM::ConstantOp::create(b, loc, size, message.size());
    auto fn =
        LLVM::lookupOrCreateFn(b, module, "write", {i32, ptr, size}, size);
    callCFunction(b, loc, fn, {fd, text, len});
  } else {
    Value len = LLVM::ConstantOp::create(b, loc, i64, message.size());
    auto fn =
        LLVM::lookupOrCreateFn(b, module, "vx_stderr_write", {ptr, i64}, i64);
    callCFunction(b, loc, fn, {text, len});
  }
}

static void stopHost(OpBuilder &b, Location loc, ModuleOp module) {
  Type none = LLVM::LLVMVoidType::get(b.getContext());
  if (canCallLibc(module, "abort", LLVM::LLVMFunctionType::get(none, {}))) {
    callCFunction(b, loc, LLVM::lookupOrCreateFn(b, module, "abort", {}, none),
                  {});
  } else {
    LLVM::Trap::create(b, loc);
  }
  LLVM::UnreachableOp::create(b, loc);
}

// Keep the same alignment rule for a new block and a resize. A known
// alignment needs only one of the two allocation paths.
using AllocateBlock = llvm::function_ref<Value(OpBuilder &, Location)>;
static Value chooseByAlignment(OpBuilder &b, Location loc, Value align,
                               AllocateBlock smallAlign,
                               AllocateBlock largeAlign) {
  APInt known;
  if (matchPattern(align, m_ConstantInt(&known)))
    return known.ule(kMallocAlign) ? smallAlign(b, loc) : largeAlign(b, loc);
  Value limit =
      b.create<arith::ConstantIntOp>(loc, b.getI64Type(), kMallocAlign);
  Value small =
      b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ule, align, limit);
  auto choice = b.create<scf::IfOp>(
      loc, small,
      [&](OpBuilder &b, Location loc) {
        b.create<scf::YieldOp>(loc, smallAlign(b, loc));
      },
      [&](OpBuilder &b, Location loc) {
        b.create<scf::YieldOp>(loc, largeAlign(b, loc));
      });
  return choice.getResult(0);
}

// A host block of `bytes` at `align`. C11's `aligned_alloc` wants a size that
// is a multiple of the alignment, so the size is rounded up for it.
static Value allocateHostBlock(OpBuilder &b, Location loc, ModuleOp module,
                               Value bytes, Value align) {
  Type i64 = b.getI64Type();
  auto withMalloc = [&](OpBuilder &b, Location loc) -> Value {
    return callCFunction(b, loc, LLVM::lookupOrCreateMallocFn(b, module, i64),
                         {bytes});
  };
  auto withAlignedAlloc = [&](OpBuilder &b, Location loc) -> Value {
    Value one = b.create<arith::ConstantIntOp>(loc, i64, 1);
    Value allOnes = b.create<arith::ConstantIntOp>(loc, i64, -1);
    Value mask = b.create<arith::SubIOp>(loc, align, one);
    // ~mask is the largest aligned size. Reject larger requests before
    // rounding can wrap them to zero.
    Value limit = b.create<arith::XOrIOp>(loc, mask, allOnes);
    Value fits =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ule, bytes, limit);
    auto choice = b.create<scf::IfOp>(
        loc, fits,
        [&](OpBuilder &b, Location loc) {
          Value sum = b.create<arith::AddIOp>(loc, bytes, mask);
          Value rounded = b.create<arith::AndIOp>(loc, sum, limit);
          auto fn = LLVM::lookupOrCreateAlignedAllocFn(b, module, i64);
          b.create<scf::YieldOp>(loc,
                                 callCFunction(b, loc, fn, {align, rounded}));
        },
        [&](OpBuilder &b, Location loc) {
          Type ptr = LLVM::LLVMPointerType::get(b.getContext());
          Value null = LLVM::ZeroOp::create(b, loc, ptr);
          b.create<scf::YieldOp>(loc, null);
        });
    return choice.getResult(0);
  };
  return chooseByAlignment(b, loc, align, withMalloc, withAlignedAlloc);
}

// Lowers `vx.heap_alloc`, `vx.heap_grow` and `vx.heap_free`: the one place
// that picks the C function for a heap block. On the host, an alignment that
// `malloc` gives anyway uses `malloc` and `realloc`. A larger one uses
// `aligned_alloc`, and a resize copies into a new block, since `realloc` keeps
// only `malloc`'s alignment. C11 frees both kinds with `free`.
static LogicalResult lowerHeapOps(ModuleOp module) {
  SmallVector<Operation *> ops;
  module.walk([&](Operation *op) {
    if (isa<vx::HeapAllocOp, vx::HeapGrowOp, vx::HeapFreeOp>(op))
      ops.push_back(op);
  });
  for (Operation *op : ops) {
    if (op->getAttrOfType<IntegerAttr>("topology").getInt() != 0)
      return op->emitError(
          "a heap block in a device's memory is not lowered yet");
    OpBuilder b(op);
    Location loc = op->getLoc();
    Type ptr = LLVM::LLVMPointerType::get(module.getContext());
    Type i64 = b.getI64Type();
    if (auto alloc = dyn_cast<vx::HeapAllocOp>(op)) {
      alloc.replaceAllUsesWith(allocateHostBlock(
          b, loc, module, alloc.getBytes(), alloc.getAlign()));
    } else if (auto grow = dyn_cast<vx::HeapGrowOp>(op)) {
      auto withRealloc = [&](OpBuilder &b, Location loc) -> Value {
        return callCFunction(
            b, loc,
            LLVM::lookupOrCreateFn(b, module, "realloc", {ptr, i64}, ptr),
            {grow.getPtr(), grow.getNewBytes()});
      };
      // A new block, the old contents copied into it, and the old block freed.
      // On failure the old block is kept, as `realloc` keeps it.
      auto withCopy = [&](OpBuilder &b, Location loc) -> Value {
        Value fresh = allocateHostBlock(b, loc, module, grow.getNewBytes(),
                                        grow.getAlign());
        Value null = LLVM::ZeroOp::create(b, loc, ptr);
        Value made =
            LLVM::ICmpOp::create(b, loc, LLVM::ICmpPredicate::ne, fresh, null);
        scf::IfOp::create(b, loc, made, [&](OpBuilder &b, Location loc) {
          Value kept = b.create<arith::MinUIOp>(loc, grow.getOldBytes(),
                                                grow.getNewBytes());
          LLVM::MemcpyOp::create(b, loc, fresh, grow.getPtr(), kept,
                                 /*isVolatile=*/false);
          callCFunction(b, loc, LLVM::lookupOrCreateFreeFn(b, module),
                        {grow.getPtr()});
          b.create<scf::YieldOp>(loc);
        });
        return fresh;
      };
      grow.replaceAllUsesWith(
          chooseByAlignment(b, loc, grow.getAlign(), withRealloc, withCopy));
    } else {
      auto heapFree = cast<vx::HeapFreeOp>(op);
      callCFunction(b, loc, LLVM::lookupOrCreateFreeFn(b, module),
                    {heapFree.getPtr()});
    }
    op->erase();
  }
  return success();
}

static LogicalResult placeDrops(ModuleOp module) {
  if (!module->hasAttr("vx.drops"))
    return success();
  if (failed(giveMovedResultsHeapSlots(module)) ||
      failed(checkMovedArguments(module)) || failed(returnOwnedBuffers(module)))
    return failure();
  freeTemporaries(module);
  return lowerDrops(module);
}

// `tasks { .. }` and `spawn { .. }` run on OS threads (#1863). The flat code
// generator makes each a `vx.spawn` region with one of these topologies
// (src/arch.rs TASKS_BLOCK_DISPATCH_ID and TASK_DISPATCH_ID). The runtime
// functions are in stdlib/rust_core/src/ffi/tasks.rs.
static constexpr int32_t kTasksBlockTopology = 10;
static constexpr int32_t kTaskTopology = 11;

static bool isTasksBlock(vx::SpawnOp op) {
  return op.getTopology() == kTasksBlockTopology;
}
static bool isTask(vx::SpawnOp op) { return op.getTopology() == kTaskTopology; }

/// The start of each task environment: the group and the task's number in it.
/// The code after a `spawn` writes them, and a join reads them.
static LLVM::LLVMStructType taskHeaderType(MLIRContext *ctx) {
  return LLVM::LLVMStructType::getLiteral(
      ctx, {LLVM::LLVMPointerType::get(ctx), IntegerType::get(ctx, 64)});
}

/// Where a join finds its task: a stack slot that holds the task's environment.
/// Before the `spawn` and after the end of the block, the slot holds an
/// environment with no group, and a join of it does nothing.
struct TaskSlot {
  Value slot;
  Value none;
};

static TaskSlot makeTaskSlot(func::FuncOp func, Location loc) {
  MLIRContext *ctx = func.getContext();
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  auto i64Ty = IntegerType::get(ctx, 64);
  OpBuilder b = OpBuilder::atBlockBegin(&func.getBody().front());
  Value one = LLVM::ConstantOp::create(b, loc, i64Ty, 1);
  Value none = LLVM::AllocaOp::create(b, loc, ptrTy, taskHeaderType(ctx), one);
  Value null = LLVM::ZeroOp::create(b, loc, ptrTy);
  Value minusOne = LLVM::ConstantOp::create(b, loc, i64Ty, -1);
  Value groupField = LLVM::GEPOp::create(b, loc, ptrTy, taskHeaderType(ctx),
                                         none, ArrayRef<LLVM::GEPArg>{0, 0});
  LLVM::StoreOp::create(b, loc, null, groupField);
  Value indexField = LLVM::GEPOp::create(b, loc, ptrTy, taskHeaderType(ctx),
                                         none, ArrayRef<LLVM::GEPArg>{0, 1});
  LLVM::StoreOp::create(b, loc, minusOne, indexField);
  Value slot = LLVM::AllocaOp::create(b, loc, ptrTy, ptrTy, one);
  LLVM::StoreOp::create(b, loc, none, slot);
  return {slot, none};
}

/// Waits for the task whose environment `slot` holds. Returns the environment.
static Value joinTask(OpBuilder &b, Location loc, ModuleOp module, Value slot) {
  MLIRContext *ctx = module.getContext();
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  auto i64Ty = IntegerType::get(ctx, 64);
  auto join = LLVM::lookupOrCreateFn(b, module, "vx_task_join", {ptrTy, i64Ty},
                                     LLVM::LLVMVoidType::get(ctx));
  assert(succeeded(join) && "vx_task_join has one declaration");
  Value env = LLVM::LoadOp::create(b, loc, ptrTy, slot);
  Value groupField = LLVM::GEPOp::create(b, loc, ptrTy, taskHeaderType(ctx),
                                         env, ArrayRef<LLVM::GEPArg>{0, 0});
  Value group = LLVM::LoadOp::create(b, loc, ptrTy, groupField);
  Value indexField = LLVM::GEPOp::create(b, loc, ptrTy, taskHeaderType(ctx),
                                         env, ArrayRef<LLVM::GEPArg>{0, 1});
  Value index = LLVM::LoadOp::create(b, loc, i64Ty, indexField);
  LLVM::CallOp::create(b, loc, *join, ValueRange{group, index});
  return env;
}

/// A stack slot that a `let` stores the result of `task` into, and nothing
/// else uses the result. Then the task writes its result into the slot, and
/// each use of the slot waits for the task. Without this, the store right
/// after the `spawn` would wait for the task.
static Operation *resultSlotStore(vx::SpawnOp task, Value &slot);

/// Moves the stack slot `slot` that a `let` makes after `task` to before it,
/// with the constant that sizes it, so that the task can take the slot. False
/// when the slot is made in another way.
static bool moveSlotBefore(Value slot, vx::SpawnOp task) {
  Operation *def = slot.getDefiningOp();
  if (def->getBlock() != task->getBlock() || def->isBeforeInBlock(task))
    return def->getBlock() == task->getBlock() ||
           def->getParentRegion()->isAncestor(task->getParentRegion());
  for (Value operand : def->getOperands()) {
    Operation *size = operand.getDefiningOp();
    if (!size || size->getNumOperands() != 0 ||
        !size->hasTrait<OpTrait::ConstantLike>())
      return false;
  }
  for (Value operand : def->getOperands()) {
    Operation *size = operand.getDefiningOp();
    if (size->getBlock() == task->getBlock() && task->isBeforeInBlock(size))
      size->moveBefore(task);
  }
  def->moveBefore(task);
  return true;
}

static Operation *resultSlotStore(vx::SpawnOp task, Value &slot) {
  if (task.getNumResults() != 1 || !task.getResult(0).hasOneUse())
    return nullptr;
  Operation *user = *task.getResult(0).getUsers().begin();
  if (auto store = dyn_cast<LLVM::StoreOp>(user)) {
    if (store.getValue() == task.getResult(0) &&
        store.getAddr().getDefiningOp<LLVM::AllocaOp>() &&
        moveSlotBefore(store.getAddr(), task)) {
      slot = store.getAddr();
      return store;
    }
  }
  if (auto store = dyn_cast<memref::StoreOp>(user)) {
    if (store.getIndices().empty() &&
        store.getMemRef().getDefiningOp<memref::AllocaOp>() &&
        moveSlotBefore(store.getMemRef(), task)) {
      slot = store.getMemRef();
      return store;
    }
  }
  return nullptr;
}

/// The value that a load of the stack slot `capture` gives, when the task
/// only loads it: a scalar local, or the cell of a `let mut` tensor. The task
/// copies such a slot at its `spawn` (T4), because the variable may end, and
/// its slot get a new value, before the task reads it. A null type for any
/// other capture. A slot that the task moves or copies and can reach by its
/// address, such as a struct, has a `vx.take_at_spawn` instead.
static Type copiedAtSpawn(Value capture, Region &body) {
  Type loaded;
  if (auto type = dyn_cast<MemRefType>(capture.getType())) {
    Type element = type.getElementType();
    if (type.getRank() != 0 ||
        !(element.isIntOrIndexOrFloat() || isa<MemRefType>(element)) ||
        !capture.getDefiningOp<memref::AllocaOp>())
      return {};
    loaded = type.getElementType();
  } else if (!capture.getDefiningOp<LLVM::AllocaOp>()) {
    return {};
  }
  for (OpOperand &use : capture.getUses()) {
    Operation *user = use.getOwner();
    if (!body.isAncestor(user->getParentRegion()) || isa<memref::LoadOp>(user))
      continue;
    auto load = dyn_cast<LLVM::LoadOp>(user);
    if (!load || (loaded && loaded != load.getType()))
      return {};
    loaded = load.getType();
  }
  return loaded;
}

/// The loads of `slot` inside `fn`.
static SmallVector<Operation *> loadsIn(Value slot, func::FuncOp fn) {
  SmallVector<Operation *> loads;
  for (Operation *user : slot.getUsers())
    if (isa<memref::LoadOp, LLVM::LoadOp>(user) && fn->isProperAncestor(user))
      loads.push_back(user);
  return loads;
}

/// The blocks of the region of `task` that are on a cycle through the block of
/// `task`: the code of a loop around the `spawn`. Empty when no loop is around
/// it in its region.
static SmallPtrSet<Block *, 8> loopAroundSpawn(vx::SpawnOp task) {
  Block *start = task->getBlock();
  auto walk = [start](bool forward) {
    SmallPtrSet<Block *, 8> seen;
    SmallVector<Block *> work;
    auto next = [&](Block *b) {
      if (forward)
        work.append(b->getSuccessors().begin(), b->getSuccessors().end());
      else
        work.append(b->getPredecessors().begin(), b->getPredecessors().end());
    };
    next(start);
    while (!work.empty()) {
      Block *b = work.pop_back_val();
      if (seen.insert(b).second)
        next(b);
    }
    return seen;
  };
  SmallPtrSet<Block *, 8> after = walk(true);
  SmallPtrSet<Block *, 8> loop;
  if (!after.contains(start))
    return loop;
  for (Block *b : walk(false))
    if (after.contains(b))
      loop.insert(b);
  return loop;
}

/// Whether code outside `task`, in a block of `loop`, gives the stack slot
/// `slot` a new value: a store to it or to a field of it, or a new start of its
/// lifetime, as the `let` of a variable in a loop makes in each pass.
static bool newValueOnLoop(Value slot, vx::SpawnOp task,
                           const SmallPtrSet<Block *, 8> &loop) {
  Region *region = task->getParentRegion();
  SmallVector<Value> places = {slot};
  while (!places.empty()) {
    Value place = places.pop_back_val();
    for (OpOperand &use : place.getUses()) {
      Operation *user = use.getOwner();
      if (task->isAncestor(user))
        continue;
      Block *block = region->findAncestorBlockInRegion(*user->getBlock());
      if (!block || !loop.contains(block))
        continue;
      if (auto gep = dyn_cast<LLVM::GEPOp>(user)) {
        places.push_back(gep.getResult());
        continue;
      }
      auto store = dyn_cast<LLVM::StoreOp>(user);
      auto cellStore = dyn_cast<memref::StoreOp>(user);
      if ((store && store.getAddr() == place) ||
          (cellStore && cellStore.getMemRef() == place) ||
          isa<LLVM::LifetimeStartOp>(user))
        return true;
    }
  }
  return false;
}

/// Outlines `task` into a function that runs on a thread of `group`.
static LogicalResult lowerTask(vx::SpawnOp task, Value group, ModuleOp module,
                               SmallVectorImpl<TaskSlot> &slots) {
  MLIRContext *ctx = module.getContext();
  Location loc = task.getLoc();
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  auto i64Ty = IntegerType::get(ctx, 64);
  LLVMTypeConverter converter(ctx);
  Region &body = task.getBody();
  assert(task.getNumResults() <= 1 && "a task has at most one result");
  auto parentFunc = task->getParentOfType<func::FuncOp>();
  assert(parentFunc && "a task is in a function");

  // A constant is made again in the task, not copied to it.
  {
    SetVector<Value> captures;
    getUsedValuesDefinedAbove(body, captures);
    OpBuilder b = OpBuilder::atBlockBegin(&body.front());
    for (Value capture : captures) {
      Operation *def = capture.getDefiningOp();
      if (!def || def->getNumOperands() != 0 ||
          !def->hasTrait<OpTrait::ConstantLike>())
        continue;
      Operation *copy = b.clone(*def);
      capture.replaceUsesWithIf(copy->getResult(0), [&](OpOperand &use) {
        return body.isAncestor(use.getOwner()->getParentRegion());
      });
    }
  }

  Value result = task.getNumResults() ? task.getResult(0) : Value();
  Value resultSlot;
  Operation *slotStore = resultSlotStore(task, resultSlot);
  SetVector<Value> captures;
  getUsedValuesDefinedAbove(body, captures);
  if (resultSlot)
    captures.insert(resultSlot);

  // The slots that the task moves or copies, which the checker marked with
  // `vx.take_at_spawn`. The `spawn` copies each one into the task, whatever the
  // task does with it. Then the code around the task can give the slot a new
  // value, as the next pass of a loop does, before the task reads it.
  DenseMap<Value, Type> taken;
  SmallVector<vx::TakeAtSpawnOp> takeOps;
  body.walk([&](vx::TakeAtSpawnOp op) {
    if (op->getParentOfType<vx::SpawnOp>() != task)
      return;
    takeOps.push_back(op);
    Value slot = op.getSlot();
    assert(captures.contains(slot) && "a task takes a slot from outside it");
    assert(isa<LLVM::LLVMPointerType>(slot.getType()) &&
           "a task takes a value from a place in memory");
    auto [it, inserted] = taken.try_emplace(slot, op.getValueType());
    assert((inserted || it->second == op.getValueType()) &&
           "a task takes a slot with one type");
    (void)it;
    (void)inserted;
  });

  // The environment: the header, then one field for each captured value, then
  // the result when no slot takes it.
  // A copied slot has the type of its value, and every other capture its own.
  SmallVector<Type> copied;
  SmallVector<Type> fieldTypes = {ptrTy, i64Ty};
  for (Value capture : captures) {
    Type copy;
    if (auto it = taken.find(capture); it != taken.end())
      copy = it->second;
    else if (capture != resultSlot)
      copy = copiedAtSpawn(capture, body);
    copied.push_back(copy);
    Type type = copy ? copy : capture.getType();
    Type field = converter.convertType(type);
    if (!field)
      return task.emitError("a task cannot take a value of type ") << type;
    fieldTypes.push_back(field);
  }
  // A task that nothing joins runs until its `tasks` block ends. When a loop
  // around its `spawn` gives a slot a new value in each pass, the task must
  // copy the slot: with the address, it can read the value of a later pass.
  if (task.getNumResults() == 0) {
    SmallPtrSet<Block *, 8> loop = loopAroundSpawn(task);
    for (auto [i, capture] : llvm::enumerate(captures)) {
      bool slot = capture.getDefiningOp<LLVM::AllocaOp>() ||
                  capture.getDefiningOp<memref::AllocaOp>();
      if (!copied[i] && slot && !loop.empty() &&
          newValueOnLoop(capture, task, loop))
        return task.emitError(
            "the compiler gives this task the address of a variable, and the "
            "loop around the `spawn` gives the variable a new value in each "
            "pass. So the task can read the value of a later pass. This is a "
            "bug in the compiler");
    }
  }
  std::optional<unsigned> resultField;
  Type resultFieldType;
  if (result && !resultSlot) {
    resultFieldType = converter.convertType(result.getType());
    if (!resultFieldType)
      return task.emitError("a task cannot return a value of type ")
             << result.getType();
    resultField = fieldTypes.size();
    fieldTypes.push_back(resultFieldType);
  }
  auto envType = LLVM::LLVMStructType::getLiteral(ctx, fieldTypes);
  auto field = [&](OpBuilder &b, Value env, unsigned i) -> Value {
    return LLVM::GEPOp::create(b, loc, ptrTy, envType, env,
                               ArrayRef<LLVM::GEPArg>{0, int32_t(i)});
  };

  // The function that the thread runs.
  static std::atomic<int> taskIdx{0};
  std::string name = "vx_task_" + std::to_string(taskIdx.fetch_add(1));
  OpBuilder atEnd = OpBuilder::atBlockEnd(module.getBody());
  auto fn = func::FuncOp::create(atEnd, loc, name,
                                 FunctionType::get(ctx, {ptrTy}, {}));
  fn.setPrivate();
  Block *entry = fn.addEntryBlock();
  Value env = entry->getArgument(0);
  OpBuilder b = OpBuilder::atBlockEnd(entry);
  SmallVector<Value> inTask;
  for (auto [i, capture] : llvm::enumerate(captures)) {
    Value v =
        LLVM::LoadOp::create(b, loc, fieldTypes[2 + i], field(b, env, 2 + i));
    Type type = copied[i] ? copied[i] : capture.getType();
    if (v.getType() != type) {
      auto cast = UnrealizedConversionCastOp::create(b, loc, type, v);
      // A heap buffer of the function, or a result slot, which moves to the
      // heap because the task gets it. A task that takes it, as `let b = b;`
      // does, frees it or passes it on by value.
      // The tensor that the cell of a `let mut` tensor held at the `spawn` is
      // such a buffer too.
      auto slot = castSource(capture).getDefiningOp<memref::AllocaOp>();
      bool heap = copied[i] ? isa<MemRefType>(type) && holdsHeapBuffer(capture)
                            : isa<MemRefType>(type) &&
                                  (originOf(capture) == BufferOrigin::Heap ||
                                   (slot && resultSlotFill(slot)));
      if (heap)
        cast->setAttr("vx.task_takes", UnitAttr::get(ctx));
      v = cast.getResult(0);
    }
    // A slot that the task takes: the task gets a slot of its own with the
    // value, and each use in the task goes to that slot.
    if (taken.contains(capture)) {
      Value one = LLVM::ConstantOp::create(b, loc, b.getI32Type(),
                                           b.getI32IntegerAttr(1));
      Value own = LLVM::AllocaOp::create(b, loc, ptrTy, type, one);
      LLVM::StoreOp::create(b, loc, v, own);
      v = own;
    }
    inTask.push_back(v);
  }
  Block *first = &body.front();
  fn.getBody().getBlocks().splice(fn.getBody().end(), body.getBlocks());
  cf::BranchOp::create(b, loc, first);
  for (auto [i, capture] : llvm::enumerate(captures)) {
    if (copied[i] && !taken.contains(capture)) {
      for (Operation *load : loadsIn(capture, fn)) {
        load->getResult(0).replaceAllUsesWith(inTask[i]);
        load->erase();
      }
      continue;
    }
    Value(capture).replaceUsesWithIf(inTask[i], [&](OpOperand &use) {
      return fn->isProperAncestor(use.getOwner());
    });
  }
  for (vx::TakeAtSpawnOp op : takeOps)
    op.erase();
  // A copied capture has no use left in the task: the task never reads the
  // slot outside it.
  for (auto [i, capture] : llvm::enumerate(captures))
    assert((!copied[i] || llvm::none_of(capture.getUsers(),
                                        [&](Operation *user) {
                                          return fn->isProperAncestor(user);
                                        })) &&
           "a task reads a slot outside it that it copied");
  Value slotInTask;
  if (resultSlot)
    slotInTask = inTask[llvm::find(captures, resultSlot) - captures.begin()];
  SmallVector<vx::YieldOp> yields;
  for (Block &block : fn.getBody())
    if (auto yield = dyn_cast<vx::YieldOp>(block.getTerminator()))
      yields.push_back(yield);
  for (vx::YieldOp yield : yields) {
    OpBuilder yb(yield);
    if (result) {
      Value value = yield.getOperand(0);
      if (resultSlot && isa<LLVM::LLVMPointerType>(resultSlot.getType()))
        LLVM::StoreOp::create(yb, loc, value, slotInTask);
      else if (resultSlot)
        memref::StoreOp::create(yb, loc, value, slotInTask);
      else {
        if (value.getType() != resultFieldType)
          value = UnrealizedConversionCastOp::create(yb, loc, resultFieldType,
                                                     value)
                      .getResult(0);
        LLVM::StoreOp::create(yb, loc, value, field(yb, env, *resultField));
      }
    }
    func::ReturnOp::create(yb, loc);
    yield.erase();
  }

  // The `spawn`: copies the captured values into the environment, and starts
  // the thread.
  TaskSlot taskSlot = makeTaskSlot(parentFunc, loc);
  slots.push_back(taskSlot);
  SmallVector<Operation *> slotUsers;
  if (resultSlot)
    for (Operation *user : resultSlot.getUsers())
      if (user != slotStore && !fn->isProperAncestor(user))
        slotUsers.push_back(user);
  b.setInsertionPoint(task);
  auto start =
      LLVM::lookupOrCreateFn(b, module, "vx_task_start_at",
                             {ptrTy, ptrTy, ptrTy, ptrTy, i64Ty}, i64Ty);
  assert(succeeded(start) && "the runtime function has one declaration");
  // Where the `spawn` is, so that an abort in the task can say it: the file of
  // the function from the op, else the file of the module, and the line from
  // the op. A line of 0 is not known.
  Value file = LLVM::ZeroOp::create(b, loc, ptrTy);
  auto source = task->getAttrOfType<StringAttr>("vx.file");
  if (!source)
    source = module->getAttrOfType<StringAttr>("vx.source");
  if (source) {
    // A C string: the runtime reads it up to its 0. One global for each file.
    std::string text = source.getValue().str();
    text.push_back('\0');
    std::string name;
    for (unsigned i = 0;; ++i) {
      name = "__vx_source_file" + (i ? "_" + std::to_string(i) : "");
      auto global = module.lookupSymbol<LLVM::GlobalOp>(name);
      if (!global) {
        file = LLVM::createGlobalString(loc, b, name, text,
                                        LLVM::Linkage::Internal);
        break;
      }
      auto value = dyn_cast_or_null<StringAttr>(global.getValueOrNull());
      if (value && value.getValue() == text) {
        file = LLVM::AddressOfOp::create(b, loc, ptrTy, name);
        break;
      }
    }
  }
  int64_t spawnLine = 0;
  if (auto line = task->getAttrOfType<IntegerAttr>("vx.line"))
    spawnLine = line.getInt();
  Value lineValue =
      LLVM::ConstantOp::create(b, loc, i64Ty, b.getI64IntegerAttr(spawnLine));
  Value null = LLVM::ZeroOp::create(b, loc, ptrTy);
  Value end = LLVM::GEPOp::create(b, loc, ptrTy, envType, null,
                                  ArrayRef<LLVM::GEPArg>{1});
  Value size = LLVM::PtrToIntOp::create(b, loc, i64Ty, end);
  // A host block, which the runtime gives back with C's `free`.
  Value align = LLVM::ConstantOp::create(b, loc, i64Ty,
                                         b.getI64IntegerAttr(kMallocAlign));
  Value newEnv = vx::HeapAllocOp::create(b, loc, ptrTy, size, align,
                                         b.getI32IntegerAttr(0))
                     .getResult();
  for (auto [i, capture] : llvm::enumerate(captures)) {
    Value v = capture;
    if (copied[i] && isa<MemRefType>(capture.getType()))
      v = memref::LoadOp::create(b, loc, capture);
    else if (copied[i])
      v = LLVM::LoadOp::create(b, loc, copied[i], capture);
    if (v.getType() != fieldTypes[2 + i]) {
      auto cast =
          UnrealizedConversionCastOp::create(b, loc, fieldTypes[2 + i], v);
      // The cell of a `let mut` tensor, which the task reads or passes on as
      // `&mut`: the task borrows it until the `tasks` block ends, as a call
      // would.
      auto cell = dyn_cast<MemRefType>(v.getType());
      if (cell && cell.getRank() == 0 && isa<MemRefType>(cell.getElementType()))
        cast->setAttr("vx.task_borrows", UnitAttr::get(ctx));
      v = cast.getResult(0);
    }
    LLVM::StoreOp::create(b, loc, v, field(b, newEnv, 2 + i));
  }
  Value fnRef = func::ConstantOp::create(b, loc, fn.getFunctionType(),
                                         SymbolRefAttr::get(fn));
  Value fnPtr =
      UnrealizedConversionCastOp::create(b, loc, ptrTy, fnRef).getResult(0);
  Value index =
      LLVM::CallOp::create(b, loc, *start,
                           ValueRange{group, fnPtr, newEnv, file, lineValue})
          .getResult();
  LLVM::StoreOp::create(b, loc, group, field(b, newEnv, 0));
  LLVM::StoreOp::create(b, loc, index, field(b, newEnv, 1));
  LLVM::StoreOp::create(b, loc, newEnv, taskSlot.slot);

  // Each use of the result waits for the task first.
  for (Operation *user : slotUsers) {
    if (auto other = user->getParentOfType<vx::SpawnOp>())
      if (isTask(other))
        return user->emitError("a task cannot use the result of another task");
    OpBuilder jb(user);
    joinTask(jb, loc, module, taskSlot.slot);
  }
  if (slotStore)
    slotStore->erase();
  if (result && !resultSlot) {
    SmallVector<OpOperand *> uses;
    for (OpOperand &use : result.getUses())
      uses.push_back(&use);
    for (OpOperand *use : uses) {
      OpBuilder jb(use->getOwner());
      Value doneEnv = joinTask(jb, loc, module, taskSlot.slot);
      Value v = LLVM::LoadOp::create(
          jb, loc, resultFieldType,
          LLVM::GEPOp::create(
              jb, loc, ptrTy, envType, doneEnv,
              ArrayRef<LLVM::GEPArg>{0, int32_t(*resultField)}));
      if (v.getType() != result.getType()) {
        auto cast =
            UnrealizedConversionCastOp::create(jb, loc, result.getType(), v);
        // A tensor that the task gives: the function that joins it owns it.
        if (isa<MemRefType>(result.getType()))
          cast->setAttr("vx.task_gives", UnitAttr::get(ctx));
        v = cast.getResult(0);
      }
      use->set(v);
    }
  }
  task.erase();
  return success();
}

/// A `tasks` block: makes its group, outlines its tasks, and puts its code
/// where the block is. Each way out of the block joins the tasks.
static LogicalResult lowerTasksBlock(vx::SpawnOp block, ModuleOp module) {
  MLIRContext *ctx = module.getContext();
  Location loc = block.getLoc();
  auto ptrTy = LLVM::LLVMPointerType::get(ctx);
  Region &body = block.getBody();
  if (body.empty()) {
    block.erase();
    return success();
  }
  OpBuilder b = OpBuilder::atBlockBegin(&body.front());
  auto begin = LLVM::lookupOrCreateFn(b, module, "vx_tasks_begin", {}, ptrTy);
  auto end = LLVM::lookupOrCreateFn(b, module, "vx_tasks_end", {ptrTy},
                                    LLVM::LLVMVoidType::get(ctx));
  assert(succeeded(begin) && succeeded(end) &&
         "the runtime functions have one declaration each");
  Value group = LLVM::CallOp::create(b, loc, *begin, ValueRange{}).getResult();

  // The tasks of this block, not of a `tasks` block inside one of them.
  SmallVector<vx::SpawnOp> tasks;
  SmallVector<vx::TasksWaitOp> waits;
  body.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (auto spawn = dyn_cast<vx::SpawnOp>(op)) {
      if (isTasksBlock(spawn))
        return WalkResult::skip();
      if (isTask(spawn)) {
        tasks.push_back(spawn);
        return WalkResult::skip();
      }
    }
    if (auto wait = dyn_cast<vx::TasksWaitOp>(op))
      waits.push_back(wait);
    return WalkResult::advance();
  });
  for (vx::TasksWaitOp wait : waits) {
    // An exit cancels the tasks before it joins them. The join at the end of
    // the body cancels none.
    StringRef name = wait.getJoin() ? "vx_tasks_join" : "vx_tasks_wait";
    auto waitFn = LLVM::lookupOrCreateFn(b, module, name, {ptrTy},
                                         LLVM::LLVMVoidType::get(ctx));
    assert(succeeded(waitFn) && "the runtime function has one declaration");
    OpBuilder wb(wait);
    LLVM::CallOp::create(wb, loc, *waitFn, ValueRange{group});
    wait.erase();
  }
  SmallVector<TaskSlot> slots;
  for (vx::SpawnOp task : tasks)
    if (failed(lowerTask(task, group, module, slots)))
      return failure();

  // The code of the block goes where the block is. Each `vx.yield` ends the
  // tasks, and goes on after the block with the block's value.
  Block *before = block->getBlock();
  Block *after = before->splitBlock(block->getNextNode());
  SmallVector<Location> argLocs(block.getNumResults(), loc);
  after->addArguments(block.getResultTypes(), argLocs);
  SmallVector<vx::YieldOp> yields;
  for (Block &inner : body)
    if (auto yield = dyn_cast<vx::YieldOp>(inner.getTerminator()))
      yields.push_back(yield);
  for (vx::YieldOp yield : yields) {
    OpBuilder yb(yield);
    LLVM::CallOp::create(yb, loc, *end, ValueRange{group});
    for (TaskSlot &slot : slots)
      LLVM::StoreOp::create(yb, loc, slot.none, slot.slot);
    cf::BranchOp::create(yb, loc, after, yield.getOperands());
    yield.erase();
  }
  Block *first = &body.front();
  Region *parent = before->getParent();
  parent->getBlocks().splice(Region::iterator(after), body.getBlocks());
  block.replaceAllUsesWith(after->getArguments());
  OpBuilder bb = OpBuilder::atBlockEnd(before);
  cf::BranchOp::create(bb, loc, first);
  block.erase();
  return success();
}

/// Makes the lanes of one subgroup wait for each other, as
/// `nvvm.bar.warp.sync` does on NVIDIA. LLVM's SPIR-V backend writes the call
/// as `OpControlBarrier` with Subgroup scope, and orders the memory of the
/// work-group and of the device. It does not know OpenCL's `sub_group_barrier`.
static void subgroupBarrierForSpirv(OpBuilder &b, Location loc,
                                    gpu::GPUModuleOp gpuModule) {
  constexpr StringLiteral name = "_Z22__spirv_ControlBarrieriii";
  constexpr int64_t subgroupScope = 3;
  constexpr int64_t acquireReleaseOfAllMemory = 0x8 | 0x100 | 0x200;
  Type i32 = b.getI32Type();
  auto barrier = gpuModule.lookupSymbol<func::FuncOp>(name);
  if (!barrier) {
    OpBuilder top = OpBuilder::atBlockBegin(gpuModule.getBody());
    barrier = func::FuncOp::create(
        top, loc, name, FunctionType::get(b.getContext(), {i32, i32, i32}, {}));
    barrier.setPrivate();
  }
  Value scope = arith::ConstantIntOp::create(b, loc, i32, subgroupScope);
  Value semantics =
      arith::ConstantIntOp::create(b, loc, i32, acquireReleaseOfAllMemory);
  func::CallOp::create(b, loc, barrier, ValueRange{scope, scope, semantics});
}

/// Lowers each `tasks` block, the outermost first, so that a block inside a
/// task is lowered in the function of that task.
static LogicalResult lowerTasks(ModuleOp module) {
  while (true) {
    vx::SpawnOp found;
    module.walk<WalkOrder::PreOrder>([&](vx::SpawnOp op) {
      if (!isTasksBlock(op))
        return WalkResult::advance();
      found = op;
      return WalkResult::interrupt();
    });
    if (!found)
      break;
    if (failed(lowerTasksBlock(found, module)))
      return failure();
  }
  WalkResult stray = module.walk([](vx::SpawnOp op) {
    if (!isTask(op))
      return WalkResult::advance();
    op.emitError("a task outside a tasks block");
    return WalkResult::interrupt();
  });
  // Each join waited for its task above, as a use of the task's value.
  SmallVector<vx::TaskJoinOp> joins;
  module.walk([&](vx::TaskJoinOp op) { joins.push_back(op); });
  for (vx::TaskJoinOp op : joins)
    op.erase();
  return failure(stray.wasInterrupted());
}

constexpr StringLiteral divisionCheckAttr = "vx.division_check";
constexpr StringLiteral boundsCheckAttr = "vx.bounds_check";

struct ConvertVxToStandardPass
    : public PassWrapper<ConvertVxToStandardPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertVxToStandardPass)

  llvm::StringRef getArgument() const override {
    return "convert-vx-to-standard";
  }

  llvm::StringRef getDescription() const override {
    return "Lowers Vx dialect operations to standard MLIR dialects";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<async::AsyncDialect, cf::ControlFlowDialect,
                    func::FuncDialect, LLVM::LLVMDialect, memref::MemRefDialect,
                    arith::ArithDialect, gpu::GPUDialect, math::MathDialect,
                    scf::SCFDialect, NVVM::NVVMDialect, nvgpu::NVGPUDialect,
                    vector::VectorDialect>();
  }

  /// Give every device kernel a `gpu.func` beside its `vx.kernel`.
  ///
  /// `vx.kernel` is what the outliner produces and what the plugin ABI
  /// dispatches: a function the host can call, by symbol, in this process. It
  /// is not something a GPU can be handed. The upstream path to a cubin --
  /// `nvvm-attach-target`, `convert-gpu-to-nvvm`, `gpu-module-to-binary` --
  /// starts at `gpu.func` inside a `gpu.module`, and nothing emitted one.
  ///
  /// This edit was done by a text transform outside the compiler for as long
  /// as #251 has been open; the only edit it makes is structural, and that step
  /// is the remaining work.
  /// It is structural because the outliner already did the hard part. The
  /// captures are the entry block's arguments, so the signature is a
  /// transcription; the body is a clone; `vx.return` becomes `gpu.return`.
  ///
  /// Both survive. The `vx.kernel` still carries the host path, so a program
  /// that runs on this machine is unaffected and the classified-matmul route is
  /// untouched. The `gpu.func` is what a device backend compiles: `vx-to-llvm`
  /// compiles it to PTX and puts the result in the dispatch payload, then drops
  /// it. So it is not dead weight any more, but it is still not on the critical
  /// path of a program that runs at home.
  ///
  /// Only device topologies. A region placed on the host has no business
  /// growing a GPU copy.
  void materializeGpuKernels(ModuleOp module) {
    SmallVector<vx::KernelOp> kernels;
    llvm::DenseMap<Operation *, DeviceCallees> callees;
    module.walk([&](vx::KernelOp k) {
      const DevicePipeline pipeline = pipelineOfKernel(k);
      // A kernel no pipeline claims gets no device image: it stops here rather
      // than being cloned into a `gpu.module` that nothing will compile.
      if (pipeline == DevicePipeline::None)
        return;
      // Whether the region can become a SPIR-V image is one question with one
      // set of rules (`spirvRefusalOf`), and the gate above asked it the same
      // way. When the answer is no, the region keeps the host path -- which
      // computes the right answer -- and the warning names the reason.
      //
      // The check above let this kernel through, so a pipeline had claimed it
      // and an image was expected. Say so rather than drop the image in
      // silence: without the message a program that returns a value out of a
      // placed region quietly runs at home while its author believes it runs on
      // the card.
      if (pipeline == DevicePipeline::Spirv) {
        std::optional<std::string> refusal = spirvTargetRefusal();
        if (!refusal && k->hasAttr("vx.result_slot"))
          refusal = "it hands a value back through a host stack slot, which a "
                    "device cannot address";
        if (refusal) {
          k.emitWarning() << regionInWords(k) << " cannot become a `"
                          << archNameOfPipeline(pipeline)
                          << "` device image: " << *refusal
                          << ". It will run on the host instead.";
          return;
        }
      } else if (k->hasAttr("vx.result_slot")) {
        // A host stack slot is out of reach of any device. NVPTX said nothing
        // about it before this warning existed and still says nothing: a
        // `spirv64` machine file is where the author expects an image.
        return;
      }
      // Only a body the device pipeline can actually compile.
      //
      // Two things get excluded, for two different reasons, and both are
      // reasons the region is not ready rather than reasons this transcription
      // is hard.
      //
      // A call the device cannot make. A `gpu.module` is its own symbol table,
      // so a kernel's callees, and the constant tables they read, are copied
      // into it (`collectDeviceCallees`); a callee that cannot come along -- an
      // `extern`, the runtime, recursion, a heap allocation -- keeps the
      // region on the host.
      //
      // `linalg`, because a `linalg.matmul` has not been lowered for anything
      // yet. It survives to here on purpose: it is the classified-matmul route
      // (`kernelKindOf` above), and the plugin turns it into a cuBLAS call. A
      // device copy of it would have to be tiled and mapped to threads first,
      // which is the parallelism work #251 set aside -- and it would lose:
      // cuBLAS runs this at 14389 GFLOP/s on an A100 and the dispatch path
      // already reaches 13888 of that (#321). The kernel worth shipping is the
      // one no library has, which is exactly the one with no `linalg` left in
      // it.
      //
      // Skipping leaves such a program exactly as it was. Nothing downstream
      // requires a copy, and a launch without an image simply carries no
      // `image=` field, as every launch did before this.
      // A fill writes one value into a tensor the kernel makes, as `::new()`
      // does, and has a plain loop form a device can run. Lowered here, so the
      // `linalg` rule below keeps only a matmul, the plugin's route, off the
      // device.
      SmallVector<linalg::FillOp> fills;
      k.getBody().walk([&](linalg::FillOp f) { fills.push_back(f); });
      for (linalg::FillOp f : fills)
        fillToDeviceLoops(f);
      Operation *blocker = nullptr;
      // Outer ops first, so that a blocker is the op the program wrote, such
      // as a `linalg.matmul`, and not the `linalg.yield` inside it.
      k.getBody().walk<WalkOrder::PreOrder>([&](Operation *op) {
        if (runsOnDevice(op, module, pipeline, callees[k]))
          return WalkResult::advance();
        blocker = op;
        return WalkResult::interrupt();
      });
      if (!blocker) {
        kernels.push_back(k);
        return;
      }
      // The SPIR-V path names the op in its own words, and they are the words
      // the gate used to refuse it, because they come from the same function.
      // The region keeps the host path, which computes the right answer.
      if (pipeline == DevicePipeline::Spirv) {
        if (auto refusal = spirvRefusalOf(blocker)) {
          k.emitWarning() << regionInWords(k) << " cannot become a `"
                          << archNameOfPipeline(pipeline)
                          << "` device image: " << *refusal
                          << ". It will run on the host instead.";
          return;
        }
      }
      // Say so, or a program meant for the GPU runs on the CPU in silence. A
      // kernel with the matmul label is one that the plugin sends to cuBLAS.
      // A kernel with `across` loops asked for a launch of its own, so it gets
      // no such route: the checker refuses a whole matmul there (E6032), and
      // this stops what the checker does not see.
      bool across = k->hasAttr("vx.across");
      if (!across && k->hasAttr("vx.kernel_kind"))
        return;
      std::string what =
          "the op '" + blocker->getName().getStringRef().str() + "'";
      if (auto call = dyn_cast<func::CallOp>(blocker))
        what = "the call to '" + call.getCallee().str() +
               "' or something that it calls";
      if (across) {
        k.emitError() << "a GPU region with `across` loops cannot run on the "
                         "GPU, because the GPU code generator cannot take "
                      << what
                      << ". Its loops give its launch, so it may not run on "
                         "the CPU instead";
        signalPassFailure();
        return;
      }
      // The driver prints the message as it is, with no source position, and
      // puts the word "Warning" in front of it.
      k.emitWarning() << "a GPU region runs on the CPU, because the GPU code "
                         "generator cannot take "
                      << what << ".";
    });
    if (kernels.empty())
      return;

    // All kernels go into one device image, so they need one chip.
    StringAttr chip;
    for (vx::KernelOp kernel : kernels) {
      auto mine = kernel->getAttrOfType<StringAttr>("chip");
      if (!mine)
        continue;
      if (chip && chip != mine) {
        kernel.emitError("this GPU kernel is for ")
            << mine.getValue() << ", and another kernel is for "
            << chip.getValue()
            << ". One program can compile GPU kernels for one chip only";
        signalPassFailure();
        return;
      }
      chip = mine;
    }

    OpBuilder builder(module.getBodyRegion());
    builder.setInsertionPointToEnd(module.getBody());
    auto gpuModule =
        builder.create<gpu::GPUModuleOp>(module.getLoc(), "vx_kernels");
    if (chip)
      gpuModule->setAttr("vx.chip", chip);

    // The kernels' callees and constant tables, copied once each. The host
    // keeps its own: only the device clone needs these.
    {
      llvm::StringSet<> copied;
      OpBuilder atStart(gpuModule.getBody(), gpuModule.getBody()->begin());
      OpBuilder atEnd(gpuModule.getBody(), gpuModule.getBody()->end());
      for (vx::KernelOp kernel : kernels) {
        DeviceCallees &c = callees[kernel];
        for (memref::GlobalOp g : c.globals)
          if (copied.insert(g.getSymName()).second)
            atStart.clone(*g.getOperation());
        for (func::FuncOp f : c.funcs)
          if (copied.insert(f.getSymName()).second) {
            // Without the host's debug locations. The legacy code
            // generator fuses a `distinct` DISubprogram into each function's
            // location, and a C wrapper built for the copy would take the
            // same one, which LLVM's verifier rejects.
            Operation *copy = atEnd.clone(*f.getOperation());
            copy->removeAttr("llvm.emit_c_interface");
            // Only the kernels call it, so LLVM may drop it once it is
            // inlined into each of them.
            cast<func::FuncOp>(copy).setPrivate();
            copy->setAttr("llvm.linkage",
                          LLVM::LinkageAttr::get(copy->getContext(),
                                                 LLVM::Linkage::Internal));
            Location unknown = UnknownLoc::get(copy->getContext());
            copy->walk([&](Operation *op) { op->setLoc(unknown); });
            SmallVector<vx::BarrierOp> barriers;
            copy->walk([&](vx::BarrierOp bar) { barriers.push_back(bar); });
            for (vx::BarrierOp bar : barriers) {
              OpBuilder b(bar);
              b.create<gpu::BarrierOp>(bar.getLoc());
              bar.erase();
            }
            // Only the Metal printer has a meaning for this hint.
            if (pipelineOfKernel(kernel) != DevicePipeline::Metal) {
              SmallVector<vx::SubgroupScheduleBarrierOp> hints;
              copy->walk(
                  [&](vx::SubgroupScheduleBarrierOp h) { hints.push_back(h); });
              for (vx::SubgroupScheduleBarrierOp h : hints)
                h.erase();
            }
          }
      }
    }

    for (vx::KernelOp kernel : kernels) {
      Region &body = kernel.getBody();
      if (body.empty())
        continue;

      OpBuilder inner(gpuModule.getBody(), gpuModule.getBody()->end());
      auto funcType = FunctionType::get(
          &getContext(), body.front().getArgumentTypes(), /*results=*/{});
      auto gpuFunc = inner.create<gpu::GPUFuncOp>(
          kernel.getLoc(), kernel.getSymName(), funcType);
      gpuFunc->setAttr(gpu::GPUDialect::getKernelFuncAttrName(),
                       inner.getUnitAttr());
      // `deviceImageOf` puts these on the LLVM parameters of the kernel.
      for (StringRef name : {"vx.arg_access", "vx.arg_align"})
        if (auto a = kernel->getAttr(name))
          gpuFunc->setAttr(name, a);
      // A block size that is a number is the block of every launch. ptxas
      // then uses few enough registers for a block of that size. Without it,
      // a large kernel can get a thread limit below its block. A block of at
      // most 256 threads fits at 255 registers each, the most ptxas gives.
      // The limit also changes how ptxas picks registers, so a smaller block
      // gets none.
      int32_t blockThreads = 0;
      if (auto block = kernel->getAttrOfType<StringAttr>("vx.launch_block")) {
        if (block.getValue().getAsInteger(10, blockThreads))
          blockThreads = 0;
        if (blockThreads > 256)
          gpuFunc->setAttr("nvvm.maxntid",
                           inner.getDenseI32ArrayAttr({blockThreads, 1, 1}));
        // MetalImage.cpp inlines the functions that a kernel calls, such as an
        // `mlir!` block. This gives it the bounds of the ids in them too.
        if (blockThreads > 0 &&
            pipelineOfKernel(kernel) == DevicePipeline::Metal)
          gpuFunc.setKnownBlockSizeAttr(
              inner.getDenseI32ArrayAttr({blockThreads, 1, 1}));
      }

      if (auto maxnreg = kernel->getAttrOfType<IntegerAttr>("vx.maxnreg"))
        gpuFunc->setAttr("nvvm.maxnreg", maxnreg);

      // The whole region, not its entry block. What the outliner produces is
      // raw CFG -- `cf.br` and `cf.cond_br` over a dozen blocks, every
      // induction variable in an `alloca` -- so copying only the first block
      // leaves every branch pointing at a block that was never cloned, and the
      // verifier says "reference to block defined in another region".
      //
      // `GPUFuncOp` builds its own entry block from the signature, so the clone
      // lands after it and the two are then stitched: the cloned entry's
      // arguments are replaced by the real ones and its operations move up.
      // An entry block cannot be a branch target, so nothing is left pointing
      // at the husk that gets erased.
      IRMapping map;
      Region &target = gpuFunc.getBody();
      Block &gpuEntry = target.front();
      body.cloneInto(&target, map);

      Block *clonedEntry = &*std::next(target.begin());
      for (auto [from, to] :
           llvm::zip(clonedEntry->getArguments(), gpuEntry.getArguments()))
        from.replaceAllUsesWith(to);
      gpuEntry.getOperations().splice(gpuEntry.end(),
                                      clonedEntry->getOperations());
      clonedEntry->erase();

      // On a GPU without TMA, the copies of a tile in a loop run one pass
      // ahead. Before the steps below, which expand the copies.
      if (!chipHasTensorMaps(deviceChip(gpuModule)))
        pipelineLaneCopies(gpuFunc);

      // The device half of the lane reductions: shuffles and shared memory.
      // Before the steps below, which make their shared scratch `.shared`
      // storage.
      {
        DevicePipeline pipeline = pipelineOfKernel(kernel);
        bool metal = pipeline == DevicePipeline::Metal;
        SmallVector<Operation *> reductions;
        gpuFunc.walk([&](Operation *op) {
          if (isa<vx::LaneReduceOp, vx::LaneArgmaxOp>(op))
            reductions.push_back(op);
        });
        reductions = keepLaneOwnTilesInRegisters(gpuFunc, reductions, metal);
        reductions =
            expandLaneReductionsFromRegisters(gpuFunc, reductions, metal);
        SmallVector<vx::LaneMatmulOp> matmuls;
        gpuFunc.walk([&](vx::LaneMatmulOp op) { matmuls.push_back(op); });
        std::string mmaChip =
            pipeline == DevicePipeline::Nvptx ? deviceChip(gpuModule) : "";
        bool simdgroupMatrices = metal;
        // A tile in `Memory::REG` that the lanes of a subgroup share: a
        // `vx.registers` slot that a lane op uses. The matmuls below must keep
        // it in registers, so that no use of it is left after them.
        constexpr StringLiteral subgroupRegistersAttr = "vx.subgroup_registers";
        gpuFunc.walk([&](vx::LaneOpInterface lane) {
          for (Value v : lane->getOperands())
            if (memref::AllocaOp a = laneCopyTileAlloca(v);
                a && a->hasAttr("vx.registers"))
              a->setAttr(subgroupRegistersAttr, UnitAttr::get(a.getContext()));
        });
        SmallPtrSet<Operation *, 4> expanded;
        int64_t registerTiles = 0;
        for (vx::LaneMatmulOp op : matmuls) {
          if (expanded.contains(op))
            continue;
          if (simdgroupMatrices && !op.getSerial() &&
              keepSimdgroupSumsInRegisters(op, registerTiles, expanded)) {
            ++registerTiles;
            continue;
          }
          if (std::optional<Wgmma> wg = wgmmaFor(op, mmaChip)) {
            OpBuilder b(op);
            expandLaneMatmulWithWgmma(b, op, *wg);
            op.erase();
            continue;
          }
          Type elem = op.getSerial() ? Type() : mmaElementFor(op, mmaChip);
          memref::AllocaOp tile = laneCopyTileAlloca(op.getAcc());
          if (elem &&
              expandLaneMatmulWithoutTile(gpuFunc, op, elem, expanded)) {
            op.erase();
            eraseUnusedTile(tile);
            continue;
          }
          if (elem && expandLaneMatmulInRegisters(gpuFunc, op, elem)) {
            op.erase();
            continue;
          }
          OpBuilder b(op);
          expandLaneMatmul(b, op, /*device=*/true, mmaChip, simdgroupMatrices);
        }
        // The checker refuses such a tile when it expects it in memory, so this
        // is where the two disagree.
        WalkResult inMemory = gpuFunc.walk([&](memref::AllocaOp a) {
          if (!a->hasAttr(subgroupRegistersAttr))
            return WalkResult::advance();
          SmallVector<Operation *> uses;
          accessesOf(a.getResult(), uses);
          llvm::erase_if(uses, [](Operation *u) {
            return isa<vx::DropOp>(u) || u->hasAttr(simdgroupRegistersAttr);
          });
          if (uses.empty())
            return WalkResult::advance();
          uses.front()
                  ->emitError("the compiler cannot keep a tile in "
                              "`Memory::REG` in registers, "
                              "because this use needs it in memory")
                  .attachNote(a.getLoc())
              << "the tile is made here";
          return WalkResult::interrupt();
        });
        if (inMemory.wasInterrupted()) {
          signalPassFailure();
          return;
        }
        // A scaled lane matmul on tensor cores with a block-scaled
        // `mma.sync`. The others get the loops of `expandInKernel` below.
        SmallVector<vx::LaneMatmulScaledOp> scaled;
        gpuFunc.walk([&](vx::LaneMatmulScaledOp op) { scaled.push_back(op); });
        for (vx::LaneMatmulScaledOp op : scaled) {
          if (std::optional<Tcgen05Mma> tc = tcgen05MmaFor(op, mmaChip)) {
            OpBuilder b(op);
            expandLaneMatmulScaledWithTcgen05(b, op, *tc);
            op.erase();
            continue;
          }
          std::optional<ScaledMma> mma = op.getSerial() || !op.getSubgroup()
                                             ? std::nullopt
                                             : scaledMmaFor(op, mmaChip);
          if (!mma)
            continue;
          OpBuilder b(op);
          expandLaneMatmulScaledWithMma(b, op, *mma);
          op.erase();
        }
        // A prefetch into L2 on an NVIDIA GPU. On the other targets, and on
        // one lane, it does nothing.
        SmallVector<vx::LanePrefetchOp> prefetches;
        gpuFunc.walk([&](vx::LanePrefetchOp op) { prefetches.push_back(op); });
        for (vx::LanePrefetchOp op : prefetches) {
          if (pipeline == DevicePipeline::Nvptx && !op.getSerial()) {
            OpBuilder b(op);
            expandLanePrefetchOnDevice(b, op, chipNumber(mmaChip));
          }
          op.erase();
        }
        // Each lane op whose expansion looks at no other op. After the
        // matmuls, which can keep a tile in registers when its fills and
        // copies are still ops. The Metal printer prints a fill or copy of a
        // tile in simdgroup matrices.
        SmallVector<vx::LaneOpInterface> lanes;
        gpuFunc.walk([&](vx::LaneOpInterface op) { lanes.push_back(op); });
        for (vx::LaneOpInterface op : lanes) {
          if (op->hasAttr(simdgroupRegistersAttr))
            continue;
          OpBuilder b(op);
          FailureOr<Value> v = op.expandInKernel(b);
          if (failed(v))
            continue;
          if (*v)
            op->getResult(0).replaceAllUsesWith(*v);
          op->erase();
        }
        LaneCopyState copies{gpuFunc};
        SmallVector<Operation *> copyOps;
        gpuFunc.walk([&](Operation *op) {
          if (isa<vx::LaneCopyAsyncOp, vx::LaneCopyAsyncMapOp,
                  vx::LaneCopyRowsAsyncOp, vx::LaneCopyWaitOp>(op))
            copyOps.push_back(op);
          copies.ring |= isa<vx::LaneCopyAsyncMapOp>(op);
        });
        for (Operation *op : copyOps) {
          OpBuilder b(op);
          if (auto wait = dyn_cast<vx::LaneCopyWaitOp>(op)) {
            if (vx::LaneCopyWaitOp next = nextLaneCopyWait(wait, copies)) {
              OpBuilder nb(next);
              next.getTokenMutable().assign(nb.create<arith::MaxUIOp>(
                  next.getLoc(), wait.getToken(), next.getToken()));
            } else if (!wait.getSerial()) {
              expandLaneCopyWaitOnDevice(b, wait, copies);
            }
          } else if (op->hasAttr("serial")) {
            expandLaneCopyOnHost(b, laneCopyOf(op));
          } else {
            expandLaneCopyOnDevice(b, laneCopyOf(op), copies);
          }
          op->erase();
        }
        for (Operation *op : reductions) {
          OpBuilder b(op);
          if (auto r = dyn_cast<vx::LaneReduceOp>(op))
            expandLaneReduction(b, r, /*device=*/true, /*registers=*/{}, metal);
          else
            expandLaneReduction(b, cast<vx::LaneArgmaxOp>(op), /*device=*/true,
                                /*registers=*/{}, metal);
        }
        swizzleLdmatrixTiles(gpuFunc);
        // Only what the printer of the Apple GPU prints stays: a matmul, and
        // a fill or copy of a tile in simdgroup matrices.
        gpuFunc.walk([&](vx::LaneOpInterface op) {
          if (!(simdgroupMatrices && (isa<vx::LaneMatmulOp>(op) ||
                                      op->hasAttr(simdgroupRegistersAttr))))
            llvm::report_fatal_error(
                llvm::Twine("the device copy of a kernel did not expand `") +
                op->getName().getStringRef() + "`");
        });
      }

      // Every launch has the block of a `vx.launch_block` that is a number, so
      // the block size is a constant and each lane index is below it. A lane
      // loop of as many passes as the block then runs once, and LLVM removes
      // the loop. `known_block_size` would say the same, but on NVIDIA it also
      // gives the kernel `.maxntid`, which a block of 256 or fewer must not
      // get.
      if (blockThreads > 0) {
        SmallVector<gpu::BlockDimOp> dims;
        gpuFunc.walk([&](gpu::BlockDimOp d) { dims.push_back(d); });
        for (gpu::BlockDimOp d : dims) {
          OpBuilder b(d);
          int64_t size =
              d.getDimension() == gpu::Dimension::x ? blockThreads : 1;
          d.replaceAllUsesWith(
              b.create<arith::ConstantIndexOp>(d.getLoc(), size).getResult());
          d.erase();
        }
        gpuFunc.walk([&](gpu::ThreadIdOp t) {
          int64_t size =
              t.getDimension() == gpu::Dimension::x ? blockThreads : 1;
          t.setUpperBoundAttr(OpBuilder(t).getIndexAttr(size));
        });
      }

      // Shared-memory STORAGE. A space-3 `memref.alloca` is correct on the
      // host path (it lowers to a stack slot and the host runs the region
      // correctly -- verified by the corpus tests), but in the device clone
      // that same lowering is a fault: the PTX gets `ld.shared`/`st.shared`
      // against `cvta.shared` of the LOCAL depot, with no `.shared` storage
      // declared anywhere. Measured on an A100: CUDA_ERROR_ILLEGAL_ADDRESS.
      // The instructions were shared-typed; the storage never was. (The
      // `.shared`-substring check on the PTX passed on the instructions alone,
      // which is the mislabelled-artifact failure one layer deeper.)
      //
      // So in the device clone the storage must BE shared: each static
      // space-3 alloca becomes a module-level `memref.global` in space 3 --
      // NVPTX renders exactly that as a `.shared` declaration -- and the
      // types line up with the alloca's uses with no casts. Dynamic ones were
      // refused above.
      // Every stack slot of a fixed size goes to the entry block. LLVM keeps
      // only entry-block slots in registers, and a variable declared inside an
      // `if` or a loop of the region has its slot there.
      {
        Block &entry = gpuFunc.getBody().front();
        SmallVector<memref::AllocaOp> late;
        gpuFunc.walk([&](memref::AllocaOp a) {
          if (a->getBlock() != &entry && a->getNumOperands() == 0)
            late.push_back(a);
        });
        // In declaration order, so that the shared tensors among them are
        // laid out in that order.
        Operation *previous = nullptr;
        for (memref::AllocaOp a : late) {
          if (previous)
            a->moveAfter(previous);
          else
            a->moveBefore(&entry, entry.begin());
          previous = a;
        }
      }

      {
        SmallVector<memref::AllocaOp> smemAllocas;
        gpuFunc.walk([&](memref::AllocaOp a) {
          auto t = dyn_cast<MemRefType>(a.getType());
          auto space =
              t ? dyn_cast_or_null<IntegerAttr>(t.getMemorySpace()) : nullptr;
          if (space && space.getInt() == 3 && t.hasStaticShape())
            smemAllocas.push_back(a);
        });
        // A tile in simdgroup matrices keeps its alloca, which the Metal
        // printer gives no memory. It becomes a global below, but takes no
        // part in the size of the shared memory.
        SmallVector<memref::AllocaOp> inRegisters;
        llvm::erase_if(smemAllocas, [&](memref::AllocaOp a) {
          SmallVector<Operation *> uses;
          accessesOf(a.getResult(), uses);
          bool registers =
              !uses.empty() && llvm::all_of(uses, [](Operation *u) {
                return u->hasAttr(simdgroupRegistersAttr);
              });
          if (registers)
            inRegisters.push_back(a);
          return registers;
        });
        // Static `.shared` storage is limited to 48 KiB a block. Past that the
        // tensors are views at offsets into dynamic shared memory, and the
        // kernel says how much it needs (`vx.dynamic_shared`), which the
        // launch passes. Metal has no such limit for static `threadgroup`
        // arrays, and the Metal printer checks the limit of the device. Nor
        // has SPIR-V for its Workgroup storage.
        auto alignOf = [](memref::AllocaOp a) -> int64_t {
          return a.getAlignment() ? (int64_t)a.getAlignment().value() : 16;
        };
        auto bytesOf = [](memref::AllocaOp a) -> int64_t {
          auto t = cast<MemRefType>(a.getType());
          return t.getNumElements() *
                 (((int64_t)t.getElementTypeBitWidth() + 7) / 8);
        };
        int64_t total = 0;
        for (memref::AllocaOp a : smemAllocas)
          total = llvm::alignTo(total, alignOf(a)) + bytesOf(a);
        // The checker leaves out a tile of sums that it expects in registers.
        // When the lowering kept such a tile in shared memory, the kernel can
        // need more than the memory has.
        if (auto limit = kernel->getAttrOfType<IntegerAttr>("shared_bytes");
            limit && total > limit.getInt()) {
          kernel.emitError("this GPU kernel needs ")
              << total << " bytes of shared memory, but its memory has "
              << limit.getInt()
              << ". The checker may have expected the sums of a lane matmul "
                 "in registers, which the lowering kept in shared memory";
          signalPassFailure();
          return;
        }
        if (total > kMaxStaticSharedBytes &&
            pipelineOfKernel(kernel) == DevicePipeline::Nvptx) {
          OpBuilder atEntry(&gpuFunc.getBody().front(),
                            gpuFunc.getBody().front().begin());
          Location loc = gpuFunc.getLoc();
          auto workgroup = gpu::AddressSpaceAttr::get(
              atEntry.getContext(), gpu::AddressSpace::Workgroup);
          auto bytesType = MemRefType::get(
              {ShapedType::kDynamic}, atEntry.getI8Type(), nullptr, workgroup);
          int64_t most = 16;
          for (memref::AllocaOp a : smemAllocas)
            most = std::max(most, alignOf(a));
          Value base =
              atEntry.create<gpu::DynamicSharedMemoryOp>(loc, bytesType);
          int64_t offset = 0;
          for (memref::AllocaOp a : smemAllocas) {
            offset = llvm::alignTo(offset, alignOf(a));
            auto t = cast<MemRefType>(a.getType());
            Value at = atEntry.create<arith::ConstantIndexOp>(loc, offset);
            auto view = atEntry.create<memref::ViewOp>(
                a.getLoc(),
                MemRefType::get(t.getShape(), t.getElementType(), nullptr,
                                workgroup),
                base, at, ValueRange{});
            auto shared = atEntry.create<memref::MemorySpaceCastOp>(
                a.getLoc(), t, view.getResult());
            offset += bytesOf(a);
            a.replaceAllUsesWith(shared.getResult());
          }
          // Not in the loop above: the first alloca can be where `atEntry`
          // inserts.
          for (memref::AllocaOp a : smemAllocas)
            a.erase();
          gpuFunc->setAttr("vx.dynamic_shared",
                           atEntry.getI64IntegerAttr(total));
          gpuFunc->setAttr("vx.dynamic_shared_align",
                           atEntry.getI64IntegerAttr(most));
          smemAllocas.clear();
        }
        smemAllocas.append(inRegisters.begin(), inRegisters.end());
        int smemIdx = 0;
        for (memref::AllocaOp a : smemAllocas) {
          std::string gname =
              (kernel.getSymName() + "_smem_" + std::to_string(smemIdx++))
                  .str();
          OpBuilder atModule(gpuModule.getBody(), gpuModule.getBody()->begin());
          // The global's alignment is the alloca's, and 16 when the alloca
          // did not say. It MUST not be left empty: an unaligned `.shared`
          // declaration lets the driver pack the arrays at element
          // granularity, and LLVM's loop vectorizer -- which widens a serial
          // walk over a tile into 16-byte accesses -- then faults with
          // "misaligned address" at an offset like 0x204. Found by
          // compute-sanitizer on the block-per-row softmax (Vx#379 R3): the
          // instructions assumed an alignment the storage never declared.
          IntegerAttr galign = a.getAlignment()
                                   ? atModule.getI64IntegerAttr(
                                         (int64_t)a.getAlignment().value())
                                   : atModule.getI64IntegerAttr(16);
          atModule.create<memref::GlobalOp>(
              a.getLoc(), gname,
              /*sym_visibility=*/atModule.getStringAttr("private"),
              /*type=*/cast<MemRefType>(a.getType()),
              /*initial_value=*/Attribute(), /*constant=*/false,
              /*alignment=*/galign);
          OpBuilder at(a);
          auto gg =
              at.create<memref::GetGlobalOp>(a.getLoc(), a.getType(), gname);
          a.replaceAllUsesWith(gg.getResult());
          a.erase();
        }
      }

      // Grid-stride the loop the frontend proved disjoint (#251).
      //
      // The region reaches here as raw CFG -- recovering "the outer loop" from
      // branches and allocas would be analysis this pass should not be doing.
      // It does not have to: `parallel_outer_for` (hir/flatten.rs) did the
      // proof where the loop was still a loop, and `lower_for` marked the two
      // instructions that define the iteration space -- the induction
      // variable's init store (`vx.parallel_init`) and its latch increment
      // (`vx.parallel_step`). Here those tags are two ops in the clone, and
      // the whole transform is: offset the init by the global thread id,
      // widen the step to the grid stride.
      //
      //   iv = lb            ->  iv = lb + (blockIdx.x * blockDim.x + tid.x)
      //   iv = iv + 1        ->  iv = iv + 1 * (gridDim.x * blockDim.x)
      //
      // Each thread then walks lb+gtid, lb+gtid+stride, ... -- a disjoint
      // cover of the iteration space for ANY launch configuration. A 1x1x1
      // launch has gtid 0 and stride 1: exactly the serial loop, which is why
      // every existing test stays correct without knowing this happened.
      //
      // Only the device clone changes. The `vx.kernel` body the host runs
      // still carries the tags as inert attributes and no thread indexing.
      //
      // Anything unexpected -- no tags, several of each (nested spawns do not
      // exist, so this would be a frontend bug), an index-typed IV -- leaves
      // the clone serial rather than half-strided: correctness does not
      // depend on this transform firing.
      if (kernel->getAttrOfType<IntegerAttr>("vx_parallel_trip")) {
        SmallVector<Operation *> inits, steps, bounds;
        SmallVector<Operation *> binits, bsteps, tinits, tsteps;
        gpuFunc.walk([&](Operation *op) {
          if (op->hasAttr("vx.parallel_init"))
            inits.push_back(op);
          if (op->hasAttr("vx.parallel_step"))
            steps.push_back(op);
          if (op->hasAttr("vx.parallel_bound"))
            bounds.push_back(op);
          if (op->hasAttr("vx.parallel_binit"))
            binits.push_back(op);
          if (op->hasAttr("vx.parallel_bstep"))
            bsteps.push_back(op);
          if (op->hasAttr("vx.parallel_tinit"))
            tinits.push_back(op);
          if (op->hasAttr("vx.parallel_tstep"))
            tsteps.push_back(op);
        });

        // One id/dim read, cast to the induction variable's type. `which`
        // selects the dimension pair: thread (tid/ntid), block (bid/nctaid),
        // or the flat global pair the single-level grid-stride uses.
        auto idCast = [&](OpBuilder &b, Location loc, Type ivTy,
                          bool stride_side, bool block_level) -> Value {
          Type idx = b.getIndexType();
          Value v;
          if (block_level) {
            v = stride_side
                    ? b.create<gpu::GridDimOp>(loc, idx, gpu::Dimension::x)
                          .getResult()
                    : b.create<gpu::BlockIdOp>(loc, idx, gpu::Dimension::x)
                          .getResult();
          } else {
            v = stride_side
                    ? b.create<gpu::BlockDimOp>(loc, idx, gpu::Dimension::x)
                          .getResult()
                    : b.create<gpu::ThreadIdOp>(loc, idx, gpu::Dimension::x)
                          .getResult();
          }
          return b.create<arith::IndexCastOp>(loc, ivTy, v);
        };
        auto offsetInit = [&](Operation *init, bool block_level) {
          Type ivTy = init->getOperand(0).getType();
          if (!ivTy.isIntOrIndex() || isa<IndexType>(ivTy))
            return;
          OpBuilder b(init);
          Location loc = init->getLoc();
          Value id = idCast(b, loc, ivTy, /*stride_side=*/false, block_level);
          init->setOperand(
              0, b.create<arith::AddIOp>(loc, init->getOperand(0), id));
        };
        auto widenStep = [&](Operation *step, bool block_level) {
          Type ivTy = step->getOperand(1).getType();
          if (!ivTy.isIntOrIndex() || isa<IndexType>(ivTy))
            return;
          OpBuilder b(step);
          Location loc = step->getLoc();
          Value dim = idCast(b, loc, ivTy, /*stride_side=*/true, block_level);
          step->setOperand(
              1, b.create<arith::MulIOp>(loc, step->getOperand(1), dim));
        };

        if (kernel->hasAttr("vx_parallel_two_level")) {
          // Two-level (Vx#379): the block loop strides by blockIdx/gridDim
          // alone -- every thread of a block walks the same block iterations,
          // which is the redundant-execution semantics block scope relies on
          // -- and each thread loop strides by threadIdx/blockDim. All of it
          // collapses to the serial nest at 1x1x1.
          if (binits.size() == 1 && bsteps.size() == 1) {
            offsetInit(binits.front(), /*block_level=*/true);
            widenStep(bsteps.front(), /*block_level=*/true);
            for (Operation *ti : tinits)
              offsetInit(ti, /*block_level=*/false);
            for (Operation *ts : tsteps)
              widenStep(ts, /*block_level=*/false);
          }
        } else if (inits.size() == 1 && steps.size() == 1) {
          // Single-level grid-stride (#251): offset by the global thread id,
          // stride by the whole grid. Composed from the same primitives:
          // gtid = bid*bdim+tid, stride = gdim*bdim.
          Operation *init = inits.front();
          Operation *step = steps.front();
          Type ivTy = init->getOperand(0).getType();
          if (isa<IntegerType>(ivTy) && ivTy.getIntOrFloatBitWidth() < 32) {
            // A counter of 8 or 16 bits cannot hold the grid stride, and
            // `iv + stride` can wrap past the end back to a value below it.
            // So compute the next value in 64 bits, and store the end when
            // the next value reaches it. The loop test `iv < end` then stops.
            assert(bounds.size() == 1 &&
                   "a grid-strided loop must have one bound store");
            Value end = bounds.front()->getOperand(0);
            assert(end.getType() == ivTy &&
                   "the loop bound must have the counter's type");
            assert(DominanceInfo(gpuFunc).properlyDominates(end, init) &&
                   "the loop bound must be known before the loop starts");
            bool isUnsigned = init->hasAttr("vx.parallel_unsigned");
            Type i64Ty = IntegerType::get(gpuFunc.getContext(), 64);
            auto widen = [&](OpBuilder &b, Location loc, Value v) -> Value {
              if (isUnsigned)
                return b.create<arith::ExtUIOp>(loc, i64Ty, v);
              return b.create<arith::ExtSIOp>(loc, i64Ty, v);
            };
            auto stopAtEnd = [&](OpBuilder &b, Location loc,
                                 Value wide) -> Value {
              Value pastEnd = b.create<arith::CmpIOp>(
                  loc,
                  isUnsigned ? arith::CmpIPredicate::uge
                             : arith::CmpIPredicate::sge,
                  wide, widen(b, loc, end));
              Value narrow = b.create<arith::TruncIOp>(loc, ivTy, wide);
              return b.create<arith::SelectOp>(loc, pastEnd, end, narrow);
            };
            {
              OpBuilder b(init);
              Location loc = init->getLoc();
              Type idx = b.getIndexType();
              Value bdim =
                  b.create<gpu::BlockDimOp>(loc, idx, gpu::Dimension::x);
              Value bid = b.create<gpu::BlockIdOp>(loc, idx, gpu::Dimension::x);
              Value tid =
                  b.create<gpu::ThreadIdOp>(loc, idx, gpu::Dimension::x);
              Value lin = b.create<arith::AddIOp>(
                  loc, b.create<arith::MulIOp>(loc, bid, bdim), tid);
              Value gtid = b.create<arith::IndexCastUIOp>(loc, i64Ty, lin);
              Value first = b.create<arith::AddIOp>(
                  loc, widen(b, loc, init->getOperand(0)), gtid);
              init->setOperand(0, stopAtEnd(b, loc, first));
            }
            {
              OpBuilder b(step);
              Location loc = step->getLoc();
              Type idx = b.getIndexType();
              Value bdim =
                  b.create<gpu::BlockDimOp>(loc, idx, gpu::Dimension::x);
              Value gdim =
                  b.create<gpu::GridDimOp>(loc, idx, gpu::Dimension::x);
              Value stride = b.create<arith::IndexCastUIOp>(
                  loc, i64Ty, b.create<arith::MulIOp>(loc, gdim, bdim));
              Value wideStep = b.create<arith::MulIOp>(
                  loc, widen(b, loc, step->getOperand(1)), stride);
              Value next = b.create<arith::AddIOp>(
                  loc, widen(b, loc, step->getOperand(0)), wideStep);
              step->getResult(0).replaceAllUsesWith(stopAtEnd(b, loc, next));
              step->erase();
            }
          } else if (ivTy.isIntOrIndex() && !isa<IndexType>(ivTy)) {
            {
              OpBuilder b(init);
              Location loc = init->getLoc();
              Type idx = b.getIndexType();
              Value bdim =
                  b.create<gpu::BlockDimOp>(loc, idx, gpu::Dimension::x);
              Value bid = b.create<gpu::BlockIdOp>(loc, idx, gpu::Dimension::x);
              Value tid =
                  b.create<gpu::ThreadIdOp>(loc, idx, gpu::Dimension::x);
              Value lin = b.create<arith::AddIOp>(
                  loc, b.create<arith::MulIOp>(loc, bid, bdim), tid);
              Value gtid = b.create<arith::IndexCastOp>(loc, ivTy, lin);
              init->setOperand(
                  0, b.create<arith::AddIOp>(loc, init->getOperand(0), gtid));
            }
            {
              OpBuilder b(step);
              Location loc = step->getLoc();
              Type idx = b.getIndexType();
              Value bdim =
                  b.create<gpu::BlockDimOp>(loc, idx, gpu::Dimension::x);
              Value gdim =
                  b.create<gpu::GridDimOp>(loc, idx, gpu::Dimension::x);
              Value stride = b.create<arith::IndexCastOp>(
                  loc, ivTy, b.create<arith::MulIOp>(loc, gdim, bdim));
              step->setOperand(
                  1, b.create<arith::MulIOp>(loc, step->getOperand(1), stride));
            }
          }
        }
      }

      // The device half of `vx.barrier` (Vx#379). The host half is erased by
      // BarrierOpLowering; both halves exist because the op means "block-wide
      // sync" and only the device HAS blocks.
      {
        SmallVector<vx::BarrierOp> barriers;
        gpuFunc.walk([&](vx::BarrierOp bar) { barriers.push_back(bar); });
        for (vx::BarrierOp bar : barriers) {
          OpBuilder b(bar);
          // The end of a lane loop in a subgroup loop: the lanes of one warp
          // wait for each other, and the other warps go on.
          if (bar->hasAttr("subgroup") &&
              pipelineOfKernel(kernel) == DevicePipeline::Spirv) {
            subgroupBarrierForSpirv(b, bar.getLoc(), gpuModule);
          } else if (bar->hasAttr("subgroup")) {
            Value all = b.create<arith::ConstantIntOp>(bar.getLoc(),
                                                       b.getI32Type(), -1);
            b.create<NVVM::SyncWarpOp>(bar.getLoc(), all);
          } else {
            b.create<gpu::BarrierOp>(bar.getLoc());
          }
          bar.erase();
        }
      }

      // `vx.return` is not a terminator a GPU module may contain.
      SmallVector<vx::ReturnOp> returns;
      gpuFunc.walk([&](vx::ReturnOp r) { returns.push_back(r); });
      for (vx::ReturnOp r : returns) {
        OpBuilder at(r);
        at.create<gpu::ReturnOp>(r.getLoc());
        r.erase();
      }

      // A region whose last statement fell through carried no terminator.
      for (Block &b : target) {
        if (b.empty() || !b.back().hasTrait<OpTrait::IsTerminator>()) {
          OpBuilder end(&b, b.end());
          end.create<gpu::ReturnOp>(kernel.getLoc());
        }
      }
    }

    // A kernel can call a host function that checks division, and a kernel
    // can have the tensor index checks of `-fbounds-checks`. Remove only those
    // checks and their unused comparisons and reductions from the copy.
    IRRewriter rewriter(module.getContext());
    bool removed = false;
    gpuModule.walk([&](cf::AssertOp op) {
      if (op->hasAttr(divisionCheckAttr) || op->hasAttr(boundsCheckAttr)) {
        rewriter.eraseOp(op);
        removed = true;
      }
    });
    if (removed)
      (void)runRegionDCE(rewriter, gpuModule->getRegions());

    // Expand each lookup in the device module. The walk also finds the lookups
    // in the functions that the kernels call, because those were copied into
    // the device module.
    gpuModule.walk([](Operation *op) {
      if (!isa<vx::LookupOp, vx::LookupOrZeroOp>(op))
        return;
      OpBuilder b(op);
      op->getResult(0).replaceAllUsesWith(
          expandLookup(b, op->getLoc(), op->getOperand(0), op->getOperand(1),
                       isa<vx::LookupOrZeroOp>(op)));
      op->erase();
    });
  }

  void runOnOperation() override {
    getOperation()->emitRemark("Lowering Vx to Standard dialects");

    // First, so that every later step reads only the `llvm.readonly` marks
    // that hold.
    dropReadonlyOfWrittenParameters(getOperation());

    // First, so that each later step sees a task as a call that starts it, and
    // keeps what the task uses alive until the task is joined.
    if (failed(lowerTasks(getOperation()))) {
      signalPassFailure();
      return;
    }

    // Before anything is rewritten, so the diagnostic describes the program as
    // written rather than a partially converted version of it.
    if (::mlir::failed(diagnoseHostSharedMemoryTransfers(getOperation()))) {
      signalPassFailure();
      return;
    }

    lowerHostAllocs(getOperation());
    if (failed(lowerHeapOps(getOperation()))) {
      signalPassFailure();
      return;
    }
    // Before the frees, so a transfer that copies nothing gets none.
    elideSharedTransfers(getOperation());
    // Before the transfer frees, which then skip the buffers this frees.
    copyPlacedArgumentsToTheHeap(getOperation());
    placeTransferFrees(getOperation());
    readCellsBeforeSpawns(getOperation());
    promoteBufferCells(getOperation());
    // After the cells are promoted, so that a value the region reads from a
    // cell is a plain value.
    forwardCapturedSpawnResults(getOperation());
    // After cell promotion and result forwarding, so `kernelKindOf` sees the
    // promoted region. Before the next step, which would let a region that
    // computes a number pass this check.
    if (failed(diagnoseUnrunnableSpawns(getOperation()))) {
      signalPassFailure();
      return;
    }
    returnSpawnNumbersThroughDeviceMemory(getOperation());
    // After the cells are promoted, so that most buffers a drop names are
    // plain values again.
    if (failed(placeDrops(getOperation()))) {
      signalPassFailure();
      return;
    }

    RewritePatternSet patterns(&getContext());
    patterns.add<SpawnOpLowering, TransferOpLowering>(&getContext());

    // `Normal`, not the default `Aggressive`, which merges blocks. A merge
    // turns two branches that read different tensors into one block that
    // takes the tensor as an argument, which a SPIR-V image cannot do.
    // `Disabled` would also stop the removal of dead block arguments.
    GreedyRewriteConfig config;
    config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns),
                                     config)) ||
        failed(lowerHostFrees(getOperation()))) {
      signalPassFailure();
      return;
    }

    // After the outlining, because that is what produces the kernels this
    // reads.
    materializeGpuKernels(getOperation());
  }
};

// The VX_DTYPE_* code of a type (include/vx_hardware_runtime.h). It is the tag
// of a scalar kernel argument, and for a memref argument the code of its
// element, packed into the tag's high bytes so the plugin can read the
// descriptor without assuming a layout. 0 is a pointer or an unknown type.
static int32_t dtypeCode(Type t) {
  if (isa<Float32Type>(t))
    return 6;
  if (isa<Float64Type>(t))
    return 7;
  if (isa<Float16Type>(t))
    return 8;
  if (isa<BFloat16Type>(t))
    return 9;
  if (auto it = dyn_cast<IntegerType>(t)) {
    switch (it.getWidth()) {
    case 1:
      return 1;
    case 8:
      return 2;
    case 16:
      return 3;
    case 32:
      return 4;
    default:
      return 5; // i64. A wider integer element also gets 5.
    }
  }
  return 0;
}

// The runtime function `name`, declared at the top of the module the first
// time it is needed.
static LLVM::LLVMFuncOp getOrDeclareRuntimeFn(OpBuilder &builder,
                                              ModuleOp module, Location loc,
                                              StringRef name, Type result,
                                              ArrayRef<Type> params) {
  if (auto fn = module.lookupSymbol<LLVM::LLVMFuncOp>(name))
    return fn;
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPointToStart(module.getBody());
  return builder.create<LLVM::LLVMFuncOp>(
      loc, name, LLVM::LLVMFunctionType::get(result, params, false));
}

// Give each count of the passes that ended a site: an address that names its
// `spawn`, so the plugin can keep the count for the next launch of that spawn.
// The transfer that makes the count and each free of it carry the site.
static void markArrivalCounts(ModuleOp module) {
  SmallVector<vx::TransferOp> counts;
  module.walk([&](vx::TransferOp t) {
    if (t->hasAttr("vx.arrivals") && isDeviceTransfer(t) &&
        sourceTopologyOf(t) == 0)
      counts.push_back(t);
  });
  OpBuilder builder(module.getBodyRegion());
  auto i8Type = IntegerType::get(module.getContext(), 8);
  unsigned n = 0;
  for (vx::TransferOp t : counts) {
    std::string name = "vx_arrivals_site_" + std::to_string(n++);
    while (module.lookupSymbol(name))
      name = "vx_arrivals_site_" + std::to_string(n++);
    builder.setInsertionPointToStart(module.getBody());
    LLVM::GlobalOp::create(builder, t.getLoc(), i8Type, /*isConstant=*/false,
                           LLVM::Linkage::Internal, name,
                           builder.getI8IntegerAttr(0));
    auto site = FlatSymbolRefAttr::get(module.getContext(), name);
    t->setAttr("vx.arrivals_site", site);
    SmallVector<Value> work{t.getResult()};
    while (!work.empty()) {
      Value v = work.pop_back_val();
      for (Operation *user : v.getUsers()) {
        if (isa<vx::FreeOp>(user))
          user->setAttr("vx.arrivals_site", site);
        else if (isa<memref::MemorySpaceCastOp, memref::CastOp>(user))
          work.push_back(user->getResult(0));
      }
    }
  }
}

// A program may declare a runtime function itself, as an `extern` it calls
// directly, and a `transfer` then calls the same function. The program's
// declaration is still a `func.func` here, so the lowering would declare an
// `llvm.func` of the same name beside it. Make the program's declaration the
// `llvm.func` first, and its calls `llvm.call`s, so both use one declaration.
static void adoptDeclaredRuntimeFns(ModuleOp module) {
  for (StringRef name :
       {"vx_plugin_alloc_and_transfer", "vx_plugin_transfer_device_to_host",
        "vx_plugin_transfer_peer", "vx_plugin_free",
        "vx_plugin_dispatch_async"}) {
    auto fn = module.lookupSymbol<func::FuncOp>(name);
    if (!fn || !fn.isDeclaration())
      continue;
    FunctionType type = fn.getFunctionType();
    auto compatible = [](TypeRange types) {
      return llvm::all_of(types, LLVM::isCompatibleType);
    };
    if (type.getNumResults() > 1 || !compatible(type.getInputs()) ||
        !compatible(type.getResults()))
      continue;
    Type result = type.getNumResults()
                      ? type.getResult(0)
                      : LLVM::LLVMVoidType::get(module.getContext());
    OpBuilder builder(fn);
    auto llvmFn = LLVM::LLVMFuncOp::create(
        builder, fn.getLoc(), name,
        LLVM::LLVMFunctionType::get(result, type.getInputs()));
    SmallVector<func::CallOp> calls;
    module.walk([&](func::CallOp c) {
      if (c.getCallee() == name)
        calls.push_back(c);
    });
    for (func::CallOp c : calls) {
      OpBuilder at(c);
      auto call = LLVM::CallOp::create(at, c.getLoc(), llvmFn, c.getOperands());
      c.replaceAllUsesWith(call->getResults());
      c.erase();
    }
    fn.erase();
  }
}

// Lower a transfer into a device space to the plugin's allocate-and-transfer.
//
// This is what makes a `transfer` mean something physical. It used to lower to
// `memref.alloc` + `memref.copy` -- a host allocation, whatever placement the
// program declared -- so the compiler planned data movement that never
// happened, and every dispatch then staged its operands across the bus again
// because nothing was ever resident (#319).
//
// The compiler emits a call to the vendor-neutral plugin ABI and never names
// CUDA: `cuda_dispatch.cpp` answers it with cudaMalloc and an H2D copy, the
// Apple path with its own, the portable shim with malloc and memcpy. The same
// program is correct on a laptop and resident on a GPU.
//
// The result is a descriptor over the returned pointer, carrying the source's
// extents and strides. It points at device memory, which the host must not
// dereference -- that is what the placement rules in the checker are for
// (E6003 refuses a device buffer read from the wrong topology).
struct TransferToPluginLowering : public OpRewritePattern<vx::TransferOp> {
  const LLVMTypeConverter &typeConverter;

  TransferToPluginLowering(const LLVMTypeConverter &typeConverter,
                           MLIRContext *context)
      : OpRewritePattern<vx::TransferOp>(context),
        typeConverter(typeConverter) {}

  LogicalResult matchAndRewrite(vx::TransferOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value src = op.getOperand();

    // Two directions, both of them this pattern's business because both need a
    // raw pointer out of a memref.
    //
    //   out    `transfer(x, Memory::GPU_HBM)` -- allocate there, copy into it.
    //   home   `transfer(d, Memory::CPU_DRAM)` where d is on a device --
    //          allocate here, and fetch.
    //
    // The way home used to be handled by TransferOpLowering as an allocation
    // and a `memref.copy`, which reads the source directly: a device pointer
    // locally, and across a fleet a non-canonical handle naming memory in
    // another process. So `vx_plugin_transfer_device_to_host` -- which exists
    // and is wired to the fleet routing -- had no caller in generated code, and
    // a program asking for its data back silently did not get it.
    const int32_t srcTopology = sourceTopologyOf(op);
    const bool goingOut = isDeviceTransfer(op);
    const bool comingHome = !goingOut && srcTopology != 0;
    // And the third direction: device to device, which is neither of the above
    // and was being lowered as though it were the first. `transfer(kv,
    // Memory::HBM4)` where kv is already on another device became
    // `vx_plugin_alloc_and_transfer(bytes, src, dst)`, whose second argument is
    // read as host memory -- so the source's address was dereferenced here. On
    // one machine that is a device pointer and the copy is merely wrong about
    // which memory it names; across a fleet it is a handle, and the process
    // faults inside the staging memcpy.
    //
    // `vx_plugin_transfer_peer` is the entry point for this. It exists in every
    // backend and is wired to the routing, and had no caller in generated code
    // -- the same shape of gap the way home had (#347, #348).
    //
    // A copy within one device memory takes this path too. The host cannot read
    // its source either.
    const bool peerHandoff = goingOut && srcTopology != 0;
    if (!goingOut && !comingHome)
      return failure();

    auto srcType = dyn_cast<MemRefType>(src.getType());
    if (!srcType)
      return failure();

    int64_t rank = srcType.getRank();
    auto llvmPtrType = LLVM::LLVMPointerType::get(getContext());
    auto llvmI64Type = IntegerType::get(getContext(), 64);
    auto llvmI32Type = IntegerType::get(getContext(), 32);

    Type convertedSrc = typeConverter.convertType(srcType);
    Type convertedResult = typeConverter.convertType(op.getResult().getType());
    if (!convertedSrc || !convertedResult)
      return failure();
    Value desc =
        rewriter.create<UnrealizedConversionCastOp>(loc, convertedSrc, src)
            .getResult(0);

    // Field 1 of {allocated, aligned, offset, sizes, strides} is where the
    // tensor starts, and the offset in field 2 counts the elements before the
    // first element of the view: a row or a range starts after the start of
    // its tensor. The plugin copies from the first element. A borrowed device
    // tensor keeps its memory space, so its pointer is cast to a plain one.
    Type fieldPtrType = cast<LLVM::LLVMStructType>(convertedSrc).getBody()[1];
    Value alignedPtr = rewriter.create<LLVM::ExtractValueOp>(
        loc, fieldPtrType, desc, ArrayRef<int64_t>{1});
    if (fieldPtrType != llvmPtrType)
      alignedPtr =
          rewriter.create<LLVM::AddrSpaceCastOp>(loc, llvmPtrType, alignedPtr);
    unsigned elemBits = srcType.getElementType().getIntOrFloatBitWidth();
    Value elemBytes = rewriter.create<LLVM::ConstantOp>(
        loc, llvmI64Type, rewriter.getI64IntegerAttr((elemBits + 7) / 8));
    Value offset = rewriter.create<LLVM::ExtractValueOp>(loc, llvmI64Type, desc,
                                                         ArrayRef<int64_t>{2});
    alignedPtr = rewriter.create<LLVM::GEPOp>(
        loc, llvmPtrType, rewriter.getI8Type(), alignedPtr,
        ValueRange{rewriter.create<LLVM::MulOp>(loc, offset, elemBytes)});

    // The bytes from the first element to the end of the last one, read off
    // the descriptor rather than the type, so a dynamic extent costs nothing
    // extra and the code assumes no shape. The copy keeps the strides of the
    // view. So for a view in one block this is all its elements, and for a
    // broadcast it ends at the last element that the broadcast repeats.
    Value one = rewriter.create<LLVM::ConstantOp>(
        loc, llvmI64Type, rewriter.getI64IntegerAttr(1));
    Value zero = rewriter.create<LLVM::ConstantOp>(
        loc, llvmI64Type, rewriter.getI64IntegerAttr(0));
    Value count = one;
    Value last = zero;
    for (int64_t d = 0; d < rank; ++d) {
      Value size = rewriter.create<LLVM::ExtractValueOp>(
          loc, llvmI64Type, desc, ArrayRef<int64_t>{3, d});
      Value stride = rewriter.create<LLVM::ExtractValueOp>(
          loc, llvmI64Type, desc, ArrayRef<int64_t>{4, d});
      count = rewriter.create<LLVM::MulOp>(loc, count, size);
      Value steps = rewriter.create<LLVM::SubOp>(loc, size, one);
      last = rewriter.create<LLVM::AddOp>(
          loc, last, rewriter.create<LLVM::MulOp>(loc, steps, stride));
    }
    Value span = rewriter.create<LLVM::MulOp>(
        loc, rewriter.create<LLVM::AddOp>(loc, last, one), elemBytes);
    // A view with no elements copies nothing.
    Value empty = rewriter.create<LLVM::ICmpOp>(loc, LLVM::ICmpPredicate::eq,
                                                count, zero);
    Value bytes = rewriter.create<LLVM::SelectOp>(loc, empty, zero, span);

    // Which device, as the machine model named it.
    int32_t topology = 0;
    if (auto topoAttr = op->getAttrOfType<IntegerAttr>("target_topology"))
      topology = static_cast<int32_t>(topoAttr.getInt());
    Value topoVal = rewriter.create<LLVM::ConstantOp>(
        loc, llvmI32Type, rewriter.getI32IntegerAttr(topology));

    ModuleOp module = op->getParentOfType<ModuleOp>();
    StringRef allocName = "vx_plugin_alloc_and_transfer";
    getOrDeclareRuntimeFn(rewriter, module, loc, allocName, llvmPtrType,
                          {llvmI64Type, llvmPtrType, llvmI32Type, llvmI32Type});
    // What the model claims about host access to the target space, carried down
    // so the backend that knows whether a device is really here can compare the
    // two. `hostCanRead` has read this attribute all along; it had nowhere to
    // send it. Values are `vx_space_access` in include/vx_hardware_runtime.h.
    Value spaceAccess = rewriter.create<LLVM::ConstantOp>(
        loc, llvmI32Type, rewriter.getI32IntegerAttr(hostCanRead(op) ? 2 : 1));
    Value devicePtr;
    if (comingHome) {
      // Host memory first, with no copy -- there is nothing here to copy from.
      // A null source is what tells the plugin to allocate and stop.
      Value nullSrc = rewriter.create<LLVM::ZeroOp>(loc, llvmPtrType);
      Value hostTopo = rewriter.create<LLVM::ConstantOp>(
          loc, llvmI32Type, rewriter.getI32IntegerAttr(0));
      devicePtr = rewriter
                      .create<LLVM::CallOp>(
                          loc, TypeRange{llvmPtrType},
                          SymbolRefAttr::get(rewriter.getContext(), allocName),
                          ValueRange{bytes, nullSrc, hostTopo, spaceAccess})
                      .getResult();

      // Then the fetch, addressed to the topology the data is actually on --
      // this op names only where it is going.
      Value srcTopoVal = rewriter.create<LLVM::ConstantOp>(
          loc, llvmI32Type, rewriter.getI32IntegerAttr(srcTopology));

      StringRef fetchName = "vx_plugin_transfer_device_to_host";
      getOrDeclareRuntimeFn(
          rewriter, module, loc, fetchName, llvmI32Type,
          {llvmPtrType, llvmPtrType, llvmI64Type, llvmI32Type});
      rewriter.create<LLVM::CallOp>(
          loc, TypeRange{llvmI32Type},
          SymbolRefAttr::get(rewriter.getContext(), fetchName),
          ValueRange{alignedPtr, devicePtr, bytes, srcTopoVal});
    } else if (peerHandoff) {
      // One call, because only the plugin knows whether the two devices can
      // reach each other: a peer copy where they can, and a read followed by a
      // write where they cannot. Staging it here would force the second on
      // every backend and put the bytes through this process, which for two
      // GPUs on one machine is the thing worth avoiding.
      Value srcTopoVal = rewriter.create<LLVM::ConstantOp>(
          loc, llvmI32Type, rewriter.getI32IntegerAttr(srcTopology));

      StringRef peerName = "vx_plugin_transfer_peer";
      getOrDeclareRuntimeFn(
          rewriter, module, loc, peerName, llvmPtrType,
          {llvmPtrType, llvmI32Type, llvmI32Type, llvmI64Type});
      devicePtr = rewriter
                      .create<LLVM::CallOp>(
                          loc, TypeRange{llvmPtrType},
                          SymbolRefAttr::get(rewriter.getContext(), peerName),
                          ValueRange{alignedPtr, srcTopoVal, topoVal, bytes})
                      .getResult();
    } else if (auto site =
                   op->getAttrOfType<FlatSymbolRefAttr>("vx.arrivals_site")) {
      // The count of the passes that ended: the one the last launch gave back,
      // or a new zeroed one.
      StringRef takeName = "vx_plugin_arrivals_take";
      getOrDeclareRuntimeFn(
          rewriter, module, loc, takeName, llvmPtrType,
          {llvmPtrType, llvmI64Type, llvmPtrType, llvmI32Type, llvmI32Type});
      Value siteAddr =
          rewriter.create<LLVM::AddressOfOp>(loc, llvmPtrType, site);
      devicePtr =
          rewriter
              .create<LLVM::CallOp>(
                  loc, TypeRange{llvmPtrType},
                  SymbolRefAttr::get(rewriter.getContext(), takeName),
                  ValueRange{siteAddr, bytes, alignedPtr, topoVal, spaceAccess})
              .getResult();
    } else {
      // A `transfer_async` copies in the background. The runtime makes each
      // later use of the device memory wait for the copy.
      StringRef name = allocName;
      if (op->hasAttr("async")) {
        name = "vx_plugin_alloc_and_transfer_async";
        getOrDeclareRuntimeFn(
            rewriter, module, loc, name, llvmPtrType,
            {llvmI64Type, llvmPtrType, llvmI32Type, llvmI32Type});
      }
      devicePtr = rewriter
                      .create<LLVM::CallOp>(
                          loc, TypeRange{llvmPtrType},
                          SymbolRefAttr::get(rewriter.getContext(), name),
                          ValueRange{bytes, alignedPtr, topoVal, spaceAccess})
                      .getResult();
    }

    // Rebuild a descriptor over the device pointer, keeping the source's shape.
    Value newDesc = rewriter.create<LLVM::UndefOp>(loc, convertedResult);
    newDesc = rewriter.create<LLVM::InsertValueOp>(loc, newDesc, devicePtr,
                                                   ArrayRef<int64_t>{0});
    newDesc = rewriter.create<LLVM::InsertValueOp>(loc, newDesc, devicePtr,
                                                   ArrayRef<int64_t>{1});
    newDesc = rewriter.create<LLVM::InsertValueOp>(loc, newDesc, zero,
                                                   ArrayRef<int64_t>{2});
    for (int64_t d = 0; d < rank; ++d) {
      Value size = rewriter.create<LLVM::ExtractValueOp>(
          loc, llvmI64Type, desc, ArrayRef<int64_t>{3, d});
      Value stride = rewriter.create<LLVM::ExtractValueOp>(
          loc, llvmI64Type, desc, ArrayRef<int64_t>{4, d});
      newDesc = rewriter.create<LLVM::InsertValueOp>(loc, newDesc, size,
                                                     ArrayRef<int64_t>{3, d});
      newDesc = rewriter.create<LLVM::InsertValueOp>(loc, newDesc, stride,
                                                     ArrayRef<int64_t>{4, d});
    }

    Value result = rewriter
                       .create<UnrealizedConversionCastOp>(
                           loc, op.getResult().getType(), newDesc)
                       .getResult(0);

    // The `vx.free` placeTransferFrees put after its last use becomes a
    // `vx_plugin_free` in FreeOpLowering.
    rewriter.replaceOp(op, result);
    return success();
  }
};

// A placed `uninit()`: the plugin allocates the buffer on its device and
// copies nothing, which is what a null source means to it.
struct AllocOpLowering : public OpRewritePattern<vx::AllocOp> {
  const LLVMTypeConverter &typeConverter;

  AllocOpLowering(const LLVMTypeConverter &typeConverter, MLIRContext *context)
      : OpRewritePattern<vx::AllocOp>(context), typeConverter(typeConverter) {}

  LogicalResult matchAndRewrite(vx::AllocOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto type = cast<MemRefType>(op.getType());
    if (!type.getLayout().isIdentity())
      return op.emitError("vx.alloc of a buffer with a strided layout");
    Type descType = typeConverter.convertType(type);
    if (!descType)
      return failure();
    auto ptrType = LLVM::LLVMPointerType::get(getContext());
    auto i64Type = IntegerType::get(getContext(), 64);
    auto i32Type = IntegerType::get(getContext(), 32);
    auto constant = [&](int64_t v) -> Value {
      return rewriter.create<LLVM::ConstantOp>(loc, i64Type,
                                               rewriter.getI64IntegerAttr(v));
    };

    // The extents: the type's, or the operands' for a `?`.
    SmallVector<Value> sizes;
    auto dynamic = op.getDynamicSizes().begin();
    for (int64_t dim : type.getShape()) {
      if (!ShapedType::isDynamic(dim)) {
        sizes.push_back(constant(dim));
        continue;
      }
      sizes.push_back(
          rewriter.create<UnrealizedConversionCastOp>(loc, i64Type, *dynamic++)
              .getResult(0));
    }
    unsigned elemBits = type.getElementType().getIntOrFloatBitWidth();
    Value bytes = constant((elemBits + 7) / 8);
    for (Value size : sizes)
      bytes = rewriter.create<LLVM::MulOp>(loc, bytes, size);

    ModuleOp module = op->getParentOfType<ModuleOp>();
    StringRef allocName = "vx_plugin_alloc_and_transfer";
    getOrDeclareRuntimeFn(rewriter, module, loc, allocName, ptrType,
                          {i64Type, ptrType, i32Type, i32Type});
    Value nullSrc = rewriter.create<LLVM::ZeroOp>(loc, ptrType);
    Value topology = rewriter.create<LLVM::ConstantOp>(
        loc, i32Type, rewriter.getI32IntegerAttr(op.getTargetTopology()));
    // Device memory the host cannot read, as `vx_space_access` says.
    Value access = rewriter.create<LLVM::ConstantOp>(
        loc, i32Type, rewriter.getI32IntegerAttr(1));
    Value ptr = rewriter
                    .create<LLVM::CallOp>(
                        loc, TypeRange{ptrType},
                        SymbolRefAttr::get(rewriter.getContext(), allocName),
                        ValueRange{bytes, nullSrc, topology, access})
                    .getResult();

    // A row-major descriptor over the new buffer.
    Value desc = rewriter.create<LLVM::UndefOp>(loc, descType);
    desc = rewriter.create<LLVM::InsertValueOp>(loc, desc, ptr,
                                                ArrayRef<int64_t>{0});
    desc = rewriter.create<LLVM::InsertValueOp>(loc, desc, ptr,
                                                ArrayRef<int64_t>{1});
    desc = rewriter.create<LLVM::InsertValueOp>(loc, desc, constant(0),
                                                ArrayRef<int64_t>{2});
    Value stride = constant(1);
    for (int64_t d = type.getRank() - 1; d >= 0; --d) {
      desc = rewriter.create<LLVM::InsertValueOp>(loc, desc, sizes[d],
                                                  ArrayRef<int64_t>{3, d});
      desc = rewriter.create<LLVM::InsertValueOp>(loc, desc, stride,
                                                  ArrayRef<int64_t>{4, d});
      stride = rewriter.create<LLVM::MulOp>(loc, stride, sizes[d]);
    }
    rewriter.replaceOp(
        op, rewriter.create<UnrealizedConversionCastOp>(loc, type, desc)
                .getResult(0));
    return success();
  }
};

// Free a buffer that TransferToPluginLowering allocated, through the same
// plugin. A libc `free` is heap corruption for memory that came from
// cudaMalloc; only the backend that allocated it can release it.
struct FreeOpLowering : public OpRewritePattern<vx::FreeOp> {
  const LLVMTypeConverter &typeConverter;

  FreeOpLowering(const LLVMTypeConverter &typeConverter, MLIRContext *context)
      : OpRewritePattern<vx::FreeOp>(context), typeConverter(typeConverter) {}

  LogicalResult matchAndRewrite(vx::FreeOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto type = cast<MemRefType>(op.getBuffer().getType());
    // The descriptor layout does not depend on the memory space, and the
    // converter cannot convert every space a placed buffer carries.
    Type descType = typeConverter.convertType(
        MemRefType::get(type.getShape(), type.getElementType()));
    Value desc =
        rewriter
            .create<UnrealizedConversionCastOp>(loc, descType, op.getBuffer())
            .getResult(0);
    auto llvmPtrType = LLVM::LLVMPointerType::get(getContext());
    auto llvmI32Type = IntegerType::get(getContext(), 32);
    Value ptr = rewriter.create<LLVM::ExtractValueOp>(loc, llvmPtrType, desc,
                                                      ArrayRef<int64_t>{0});
    Value topology = rewriter.create<LLVM::ConstantOp>(
        loc, llvmI32Type, rewriter.getI32IntegerAttr(op.getTopology()));

    ModuleOp module = op->getParentOfType<ModuleOp>();
    // A count of the passes that ended goes back to the plugin, which keeps it
    // for the next launch.
    if (auto site = op->getAttrOfType<FlatSymbolRefAttr>("vx.arrivals_site")) {
      auto llvmI64Type = IntegerType::get(getContext(), 64);
      unsigned elemBits = type.getElementType().getIntOrFloatBitWidth();
      Value bytes = rewriter.create<LLVM::ConstantOp>(
          loc, llvmI64Type, rewriter.getI64IntegerAttr((elemBits + 7) / 8));
      for (int64_t d = 0; d < type.getRank(); ++d) {
        Value dim = rewriter.create<LLVM::ExtractValueOp>(
            loc, llvmI64Type, desc, ArrayRef<int64_t>{3, d});
        bytes = rewriter.create<LLVM::MulOp>(loc, bytes, dim);
      }
      StringRef giveName = "vx_plugin_arrivals_give";
      getOrDeclareRuntimeFn(
          rewriter, module, loc, giveName,
          LLVM::LLVMVoidType::get(getContext()),
          {llvmPtrType, llvmPtrType, llvmI64Type, llvmI32Type});
      Value siteAddr =
          rewriter.create<LLVM::AddressOfOp>(loc, llvmPtrType, site);
      rewriter.create<LLVM::CallOp>(
          loc, TypeRange{}, SymbolRefAttr::get(rewriter.getContext(), giveName),
          ValueRange{siteAddr, ptr, bytes, topology});
      rewriter.eraseOp(op);
      return success();
    }
    StringRef freeName = "vx_plugin_free";
    getOrDeclareRuntimeFn(rewriter, module, loc, freeName,
                          LLVM::LLVMVoidType::get(getContext()),
                          {llvmPtrType, llvmI32Type});
    rewriter.create<LLVM::CallOp>(
        loc, TypeRange{}, SymbolRefAttr::get(rewriter.getContext(), freeName),
        ValueRange{ptr, topology});
    rewriter.eraseOp(op);
    return success();
  }
};

/// One device image, and the format name the payload reports for it.
///
/// `format` is what the payload's `format=` entry says: `ptx` for NVVM's text,
/// `msl` for Metal Shading Language source, and `spirv` for the SPIR-V
/// pipeline's binary. A text image goes in the payload's `image=` entry. A
/// binary one cannot -- its first word holds NUL bytes, which would end that
/// entry early -- and goes in the section after the text part
/// (`vx_payload_section` in include/vx_hardware_runtime.h).
struct DeviceImage {
  std::string format;
  std::string bytes;
  /// The kernels whose last parameter is the flag a failed `assert` sets.
  llvm::StringSet<> assertFlag;
  /// The kernels that wait for the kernels before them (`VX_GPU_PDL=1`), so a
  /// launch may start them early.
  llvm::StringSet<> waits;

  /// Whether the image can ride in a NUL-terminated `image=` entry.
  bool isText() const { return format == "ptx" || format == "msl"; }
};

struct LaunchOpLowering : public OpRewritePattern<vx::LaunchOp> {
  const LLVMTypeConverter &typeConverter;
  /// Kernel name -> device image, for the kernels that have one. Owned by the
  /// pass; empty for a host launch.
  const llvm::StringMap<DeviceImage> *deviceImages;
  const llvm::StringMap<int64_t> *dynamicShared;

  LaunchOpLowering(const LLVMTypeConverter &typeConverter, MLIRContext *context,
                   const llvm::StringMap<DeviceImage> *deviceImages,
                   const llvm::StringMap<int64_t> *dynamicShared)
      : OpRewritePattern<vx::LaunchOp>(context), typeConverter(typeConverter),
        deviceImages(deviceImages), dynamicShared(dynamicShared) {}

  LogicalResult matchAndRewrite(vx::LaunchOp op,
                                PatternRewriter &rewriter) const override {
    auto &convRewriter = static_cast<ConversionPatternRewriter &>(rewriter);
    Location loc = op.getLoc();
    auto callee = op.getCalleeAttr().getValue();
    ModuleOp module = op->getParentOfType<ModuleOp>();

    auto llvmI8Type = IntegerType::get(getContext(), 8);
    auto llvmPtrType = LLVM::LLVMPointerType::get(getContext());
    auto llvmI64Type = IntegerType::get(getContext(), 64);
    auto llvmI32Type = IntegerType::get(getContext(), 32);

    // 1. Create the payload: a NUL-separated blob whose first entry is the
    //    kernel name, followed by zero or more `key=value` entries, bounded by
    //    the payload_size argument. Reading it as a `const char *` still yields
    //    the kernel name exactly as before, so a consumer that predates the
    //    extra entries is unaffected -- which is why the name leads rather than
    //    a header. See vx_payload_field() in include/vx_hardware_runtime.h.
    std::string payload = callee.str();
    payload.push_back('\0');
    // The format version, first among the entries so a dispatch library reads
    // it before anything it might misread. `VX_PAYLOAD_ABI` lives in the header
    // the dispatch libraries include, so the number has one source. A library
    // that meets a version it does not know refuses rather than guessing, and
    // an older payload with no `abi=` at all stays readable.
    payload += "abi=";
    payload += std::to_string(VX_PAYLOAD_ABI);
    payload.push_back('\0');
    if (auto kindAttr = op->getAttrOfType<StringAttr>("vx.kernel_kind")) {
      payload += "kind=";
      payload += kindAttr.getValue().str();
      payload.push_back('\0');
    }
    if (auto rolesAttr = op->getAttrOfType<StringAttr>("vx.kernel_roles")) {
      payload += "roles=";
      payload += rolesAttr.getValue().str();
      payload.push_back('\0');
    }
    if (auto outAttr = op->getAttrOfType<StringAttr>("vx.kernel_out_kind")) {
      payload += "outkind=";
      payload += outAttr.getValue().str();
      payload.push_back('\0');
    }

    // The device this launch targets. Without it every dispatch reaches a
    // plugin identically and a program cannot say "prefill here, decode there"
    // -- the runtime half of #331. The value is the same topology id
    // `vx.kernel` carries (src/arch.rs `topology_dispatch_id`); a plugin turns
    // it into a device ordinal with vx_topology_device_index().
    payload += "topo=";
    payload += std::to_string(op.getTopology());
    payload.push_back('\0');

    // The name that id was derived from, when the producer knew it.
    //
    // For a topology declared in a machine file the id is a hash of the name
    // (src/arch.rs `fnv_dispatch_id`) -- one-way. A plugin given `topo=1234567`
    // cannot recover `DecodeWorker`, so it cannot resolve the worker against a
    // fleet manifest to find out which machine it is. The name is the identity,
    // the id a shortcut, and this is what a remote placement will key on.
    if (auto nameAttr = op->getAttrOfType<StringAttr>("vx.topology_name")) {
      payload += "toponame=";
      payload += nameAttr.getValue().str();
      payload.push_back('\0');
    }

    // `offload: true` or `false` of a declared topology. The runtime sends a
    // kernel with `offload=0` to no remote worker: the checker let it read
    // `managed: cached` host memory with no transfer.
    if (auto offload = op->getAttrOfType<BoolAttr>("vx.offload")) {
      payload += offload.getValue() ? "offload=1" : "offload=0";
      payload.push_back('\0');
    }

    // The `arch:` of the topology. The runtime counts a topology with
    // a CPU arch as the host, so `VX_ENABLE_CPU_FALLBACK=0` does not stop it.
    if (auto arch = op->getAttrOfType<StringAttr>("vx.arch")) {
      payload += "arch=";
      payload += arch.getValue().str();
      payload.push_back('\0');
    }

    // How many iterations the kernel's grid-strided loop covers, when the
    // frontend proved it stridable (#251). The runtime sizes the launch from
    // this; absent, the kernel is serial and gets the 1x1x1 launch it needs.
    // Grid-striding makes any configuration correct, so this is a sizing
    // hint with a correctness floor, not a contract the runtime must honour
    // exactly.
    // The launch shape (#252): `grid=` with one entry for each axis, and
    // `block=`. An entry `$j` is launch value j, an `i32` that the launch
    // passes after the kernel's arguments. A number is that size.
    if (auto grid = op->getAttrOfType<StringAttr>("vx.launch_grid")) {
      payload += "grid=" + grid.getValue().str();
      payload.push_back('\0');
      payload +=
          "block=" +
          op->getAttrOfType<StringAttr>("vx.launch_block").getValue().str();
      payload.push_back('\0');
      // A loop of blocks steps over the grid, so any grid size covers its
      // passes, and the runtime may launch fewer blocks than it asks for.
      if (op->hasAttr("vx.across")) {
        payload += "grid_loops=1";
        payload.push_back('\0');
      }
      // The host copy takes its blocks of axis x from the host worker.
      if (op->hasAttr("vx.host_blocks")) {
        payload += "host_blocks=1";
        payload.push_back('\0');
      }
    }

    // A trip known only at run time is a launch value, `$j`. With no launch
    // value there is no `launch=`, and the kernel gets one thread.
    auto trip = op->getAttrOfType<IntegerAttr>("vx_parallel_trip");
    bool hasLaunch = false;
    if (auto text = op->getAttrOfType<StringAttr>("vx.launch_trip")) {
      payload += "launch=" + text.getValue().str();
      payload.push_back('\0');
      hasLaunch = true;
    } else if (trip && trip.getInt() > 0) {
      payload += "launch=";
      payload += std::to_string(trip.getInt());
      // Two-level (Vx#379): "B,T" -- B blocks of T threads, where B is the
      // block loop's trip and T is the widest thread-loop trip the frontend
      // measured. The kernel is correct under any block shape (thread loops
      // stride by the actual blockDim); T is the shape that leaves no thread
      // idle and no iteration doubled.
      if (op->hasAttr("vx_parallel_two_level")) {
        int64_t th = 128;
        if (auto ta = op->getAttrOfType<IntegerAttr>("vx_parallel_threads"))
          th = ta.getInt();
        payload += ",";
        payload += std::to_string(th);
      }
      payload.push_back('\0');
      hasLaunch = true;
    }
    // The host copy runs one worker's slice of the loop, whose trip `launch=`
    // gives.
    if (hasLaunch && op->hasAttr("vx.host_split")) {
      payload += "host_split=1";
      payload.push_back('\0');
    }

    // Cooperative kernel (Vx#379 stage C): its barriers are inside the thread
    // loop, so no serial order of that loop computes it -- the entry is what a
    // backend checks before falling back to the host, where this kernel would
    // produce confidently wrong numbers instead of slow right ones.
    if (op->hasAttr("vx_parallel_coop")) {
      payload += "coop=1";
      payload.push_back('\0');
    }

    // The Vx function and the line of the `spawn`, which a runtime error names
    // next to the kernel (vx_kernel_label).
    if (auto function = op->getAttrOfType<StringAttr>("vx.source_function")) {
      payload += "function=" + function.getValue().str();
      payload.push_back('\0');
    }
    if (auto at = op->getAttrOfType<StringAttr>("vx.source_line")) {
      payload += "source=" + at.getValue().str();
      payload.push_back('\0');
    }

    // The kernel itself, last.
    //
    // A dispatch names a kernel; a plugin that does not recognise the name has
    // nothing to run, which is why a region that is not a classified matmul is
    // refused rather than executed. This is the kernel, as an image a plugin
    // which cannot recognise it can still load and launch (#251).
    //
    // In the payload because that is the one channel that already reaches every
    // plugin. The alternative -- another argument on vx_plugin_dispatch_async
    // -- changes the ABI in five backends for a field four of them ignore, and
    // changes it again the first time something else needs carrying.
    //
    // `format=` says what the image is, and the answer decides where it goes:
    // PTX and MSL are text with no NUL, so each is one `image=` entry like any
    // other and vx_payload_field walks past it unchanged, while a binary image
    // -- SPIR-V -- holds NUL bytes in its first word and goes in the section
    // after the entries (vx_payload_section reads it). deviceImageOf refuses a
    // NUL in PTX rather than trusting it.
    //
    // Last, because a reader dumping a payload should meet the small fields
    // first, and because this is the only entry measured in kilobytes.
    //
    // It costs a dispatch nothing: the blob is a constant global, one per
    // kernel, so a launch passes a pointer and a length however large the image
    // is. It costs the object file one copy of the image in .rodata.
    // The bytes of dynamic shared memory that the launch passes.
    if (dynamicShared) {
      auto bytes = dynamicShared->find(callee);
      if (bytes != dynamicShared->end()) {
        payload += "shared=" + std::to_string(bytes->second);
        payload.push_back('\0');
      }
    }
    if (deviceImages) {
      auto image = deviceImages->find(callee);
      if (image != deviceImages->end()) {
        // The kernel takes one more parameter than the program passes: a
        // pointer to a 4-byte flag that a failed `assert` sets.
        if (image->second.assertFlag.contains(callee)) {
          payload += "assert_flag=1";
          payload.push_back('\0');
        }
        // The kernel waits for the kernels before it, so the runtime may
        // start it while they still run (`VX_CUDA_PDL=1`).
        if (image->second.waits.contains(callee)) {
          payload += "waits_for_earlier_kernels=1";
          payload.push_back('\0');
        }
        // What the image is, before the image itself: a dispatch library that
        // meets a format it does not know refuses instead of guessing.
        payload += "format=";
        payload += image->second.format;
        payload.push_back('\0');
        if (image->second.isText()) {
          // PTX and MSL are text with no NUL, so each is one entry like any
          // other and vx_payload_field walks past it unchanged.
          assert(image->second.bytes.find('\0') == std::string::npos &&
                 "a text device image holds no NUL");
          payload += "image=";
          payload += image->second.bytes;
          payload.push_back('\0');
        } else {
          // A binary image cannot be an entry: its first word holds NUL bytes,
          // so it would end its own entry and every entry after it. It goes
          // in the section instead -- an empty entry ending the text part, the
          // image's length as a little-endian 64-bit number, then the bytes.
          // See vx_payload_text_end and vx_payload_section in
          // include/vx_hardware_runtime.h.
          payload.push_back('\0');
          uint64_t size = image->second.bytes.size();
          for (int i = 0; i < 8; ++i)
            payload.push_back(static_cast<char>((size >> (8 * i)) & 0xff));
          payload += image->second.bytes;
        }
      }
    }

    std::string globalName = (callee + "_str").str();
    LLVM::GlobalOp globalOp = module.lookupSymbol<LLVM::GlobalOp>(globalName);
    if (!globalOp) {
      OpBuilder::InsertionGuard guard(rewriter);
      rewriter.setInsertionPointToStart(module.getBody());
      std::string strWithNull = payload;
      auto arrayTy = LLVM::LLVMArrayType::get(llvmI8Type, strWithNull.size());
      globalOp = rewriter.create<LLVM::GlobalOp>(
          loc, arrayTy, /*isConstant=*/true, LLVM::Linkage::Internal,
          globalName,
          rewriter.getStringAttr(
              StringRef(strWithNull.data(), strWithNull.size())));
    }
    Value globalPtr =
        rewriter.create<LLVM::AddressOfOp>(loc, llvmPtrType, globalName);

    // 2. Allocate the device_args array (one pointer per argument) and a
    //    parallel array of ABI type tags. Every device_args[i] points to the
    //    value of the i-th C-interface argument, so the runtime can rebuild the
    //    platform calling convention via libffi (see docs/lang/abi.md):
    //      - scalar param -> pointer to the scalar value
    //      - memref param -> pointer to the (pointer-to-descriptor)
    int numArgs = op.getNumOperands();
    Value countVal = rewriter.create<LLVM::ConstantOp>(
        loc, llvmI32Type,
        rewriter.getI32IntegerAttr(numArgs > 0 ? numArgs : 1));
    Value argsArray = rewriter.create<LLVM::AllocaOp>(
        loc, llvmPtrType, llvmPtrType, countVal, /*alignment=*/0);
    Value tagsArray = rewriter.create<LLVM::AllocaOp>(
        loc, llvmPtrType, llvmI32Type, countVal, /*alignment=*/0);

    Value one = rewriter.create<LLVM::ConstantOp>(
        loc, llvmI32Type, rewriter.getI32IntegerAttr(1));

    for (auto en : llvm::enumerate(op.getOperands())) {
      Value originalArg = en.value();
      Type originalTy = originalArg.getType();
      Type argTy = typeConverter.convertType(originalTy);

      Value arg = originalArg;
      if (originalTy.isIndex()) {
        arg = rewriter.create<arith::IndexCastOp>(loc, rewriter.getI64Type(),
                                                  originalArg);
        argTy = rewriter.getI64Type();
      } else if (argTy && argTy != originalTy) {
        arg =
            rewriter.create<UnrealizedConversionCastOp>(loc, argTy, originalArg)
                .getResult(0);
      }

      Value valuePtr;
      int32_t tag;
      if (isa<MemRefType>(originalTy)) {
        // The C-interface passes a memref as a pointer to its descriptor, so
        // the arg value is that descriptor pointer; device_args[i] points to
        // it.
        Value descAlloc = rewriter.create<LLVM::AllocaOp>(
            loc, llvmPtrType, argTy, one, /*alignment=*/0);
        rewriter.create<LLVM::StoreOp>(loc, arg, descAlloc);
        Value descPtrAlloc = rewriter.create<LLVM::AllocaOp>(
            loc, llvmPtrType, llvmPtrType, one, /*alignment=*/0);
        rewriter.create<LLVM::StoreOp>(loc, descAlloc, descPtrAlloc);
        valuePtr = descPtrAlloc;
        // Kind stays 0 so the calling convention is unchanged; rank and element
        // type ride in the high bytes for plugins that route to vendor kernels.
        auto memrefTy = cast<MemRefType>(originalTy);
        Type elemTy = memrefTy.getElementType();
        int32_t rank = static_cast<int32_t>(memrefTy.getRank());
        int32_t slotBit = 0;

        // A memref whose element is itself a memref is a *slot*: storage
        // holding a descriptor rather than elements. `c = a @ b` allocates its
        // result inside the kernel and stores the descriptor through such a
        // slot, so a plugin standing in for the kernel has to write one there
        // itself.
        //
        // Described verbatim the slot is rank 0 with no scalar element type,
        // which is exactly the encoding of an opaque pointer -- the compiler
        // would be discarding the one fact that makes the argument writable.
        // Describe the pointee instead and set the slot bit to say so. One
        // level only: a slot of slots leaves the element unknown, which is
        // honest.
        if (auto innerTy = dyn_cast<MemRefType>(elemTy)) {
          slotBit = 1 << 24;
          rank = static_cast<int32_t>(innerTy.getRank());
          elemTy = innerTy.getElementType();
        }

        tag = slotBit | (rank << 16) | (dtypeCode(elemTy) << 8);
      } else {
        // Scalar: device_args[i] points directly to the value. The outliner
        // changed each type that the runtime cannot pass. With `--emit-ptx`,
        // it did not, and no program runs this launch.
        bool passable =
            !argTy.isIntOrFloat() || (argTy.getIntOrFloatBitWidth() <= 64 &&
                                      !isa<Float16Type, BFloat16Type>(argTy));
        if (!passable && !module->hasAttr("vx.export_kernels"))
          llvm::report_fatal_error("a kernel scalar argument has a type that "
                                   "the runtime cannot pass");
        Value scalarAlloc = rewriter.create<LLVM::AllocaOp>(
            loc, llvmPtrType, argTy, one, /*alignment=*/0);
        rewriter.create<LLVM::StoreOp>(loc, arg, scalarAlloc);
        valuePtr = scalarAlloc;
        tag = dtypeCode(argTy);
      }

      Value argSlot =
          rewriter.create<LLVM::GEPOp>(loc, llvmPtrType, llvmPtrType, argsArray,
                                       ArrayRef<LLVM::GEPArg>{en.index()});
      rewriter.create<LLVM::StoreOp>(loc, valuePtr, argSlot);

      Value tagVal = rewriter.create<LLVM::ConstantOp>(
          loc, llvmI32Type, rewriter.getI32IntegerAttr(tag));
      Value tagSlot =
          rewriter.create<LLVM::GEPOp>(loc, llvmPtrType, llvmI32Type, tagsArray,
                                       ArrayRef<LLVM::GEPArg>{en.index()});
      rewriter.create<LLVM::StoreOp>(loc, tagVal, tagSlot);
    }

    // 3. Declare vx_plugin_dispatch_async(name, payload_size, device_args,
    //    arg_tags, num_args)
    StringRef dispatchFuncName = "vx_plugin_dispatch_async";
    LLVM::LLVMFuncOp dispatchFunc = getOrDeclareRuntimeFn(
        rewriter, module, loc, dispatchFuncName, llvmI64Type,
        {llvmPtrType, llvmI64Type, llvmPtrType, llvmPtrType, llvmI64Type});

    // 4. Emit the call. payload_size bounds the blob so a consumer can walk the
    //    entries past the kernel name without running off the end; it was
    //    previously passed as 0.
    Value payloadSize = rewriter.create<LLVM::ConstantOp>(
        loc, llvmI64Type,
        rewriter.getI64IntegerAttr(static_cast<int64_t>(payload.size())));
    // The launch values come after the kernel's arguments (#252), so they
    // are not arguments of the kernel.
    int64_t kernelArgs = numArgs;
    if (auto launch = op->getAttrOfType<IntegerAttr>("vx.launch_values"))
      kernelArgs -= launch.getInt();
    Value numArgsVal = rewriter.create<LLVM::ConstantOp>(
        loc, llvmI64Type, rewriter.getI64IntegerAttr(kernelArgs));
    auto callOp = rewriter.create<LLVM::CallOp>(
        loc, dispatchFunc,
        ValueRange{globalPtr, payloadSize, argsArray, tagsArray, numArgsVal});

    // 5. A kernel's value comes back through a result slot (SpawnOpLowering),
    // never as a launch result.
    if (op.getNumResults() > 0)
      return op.emitOpError("a launch cannot return a value; the kernel's "
                            "result must be passed back through a slot");
    rewriter.eraseOp(op);

    return success();
  }
};

/// The declaration of `name`, one of the two runtime queries of a host worker.
/// Each module declares it once.
static func::FuncOp declareHostWorkerQuery(ModuleOp module, StringRef name) {
  if (auto existing = module.lookupSymbol<func::FuncOp>(name))
    return existing;
  OpBuilder b = OpBuilder::atBlockBegin(module.getBody());
  auto decl =
      func::FuncOp::create(b, UnknownLoc::get(module.getContext()), name,
                           b.getFunctionType({}, {b.getI64Type()}));
  decl.setPrivate();
  return decl;
}

/// Give each host worker a contiguous slice of a proved-parallel loop.
///
/// The device clone of the same loop is grid-strided: thread `t` walks
/// `lb + t`, `lb + t + stride`, and so on, so that threads running together
/// read addresses next to each other. On a CPU that is close to the worst
/// arrangement -- with eight-byte elements and eight workers every cache line
/// is fetched by every worker, and any write puts the line into a
/// ping-pong. So the host splits the range instead, and worker `w` owns
/// `[lb + w*chunk, lb + (w+1)*chunk)` with nothing shared but the ends.
///
/// Moving both ends is what makes it a split rather than a stride, which is why
/// the loop's bound carries a marker of its own alongside its start.
///
/// The worker's identity arrives through two calls rather than through extra
/// parameters on the kernel. Appending parameters would change the C interface
/// of every outlined kernel, and there are callers outside this pipeline that
/// know the current shape (the remote worker). A call costs one indirect
/// branch per dispatch, not per iteration.
///
/// The degeneracy is the safety property, and it is the same one the device
/// clone relies on: at one worker, `chunk` is the whole trip, the offsets are 0
/// and `trip`, and the loop is exactly the serial one this function was handed.
/// A runtime that has no thread pool answers 0 and 1 and gets today's behaviour
/// with no special case anywhere.
///
/// Returns true when it split the loop, and false when it left the kernel as it
/// was. That happens on a missing or repeated marker, a non-integer bound, an
/// unreachable store, or an end not known before the start. Each worker of an
/// unsplit kernel would run the whole loop, so the runtime must give it one
/// worker. The caller marks each launch of a split kernel, and the payload then
/// says `host_split=1`.
static bool splitOuterLoopAcrossWorkers(vx::KernelOp kernel) {
  SmallVector<Operation *> inits, bounds;
  kernel.getBody().walk([&](Operation *o) {
    if (o->hasAttr("vx.parallel_init"))
      inits.push_back(o);
    if (o->hasAttr("vx.parallel_bound"))
      bounds.push_back(o);
  });
  if (inits.size() != 1 || bounds.size() != 1)
    return false;

  Operation *initStore = inits.front();
  Operation *boundStore = bounds.front();
  if (initStore->getNumOperands() < 1 || boundStore->getNumOperands() < 1)
    return false;
  Value lb = initStore->getOperand(0);
  Value ub = boundStore->getOperand(0);
  Type ivTy = lb.getType();
  if (!ivTy.isSignlessInteger() || ub.getType() != ivTy)
    return false;

  // The arithmetic goes in front of the start's store. Both stores must sit in
  // the same reachable block, with the start first. Checking reachability
  // avoids MLIR treating every value as dominating an unreachable block. The
  // start is already an operand of its store, so only the end needs a
  // dominance check.
  DominanceInfo dominance(kernel);
  for (Operation *cur = initStore; cur != kernel; cur = cur->getParentOp()) {
    if (!dominance.isReachableFromEntry(cur->getBlock()))
      return false;
  }
  if (initStore->getBlock() != boundStore->getBlock() ||
      !initStore->isBeforeInBlock(boundStore) ||
      !dominance.properlyDominates(ub, initStore))
    return false;

  ModuleOp module = kernel->getParentOfType<ModuleOp>();
  Location loc = initStore->getLoc();
  func::FuncOp idFn = declareHostWorkerQuery(module, "vx_host_worker_id");
  func::FuncOp countFn = declareHostWorkerQuery(module, "vx_host_worker_count");
  OpBuilder builder(initStore);
  Type i64Ty = builder.getI64Type();

  // The arithmetic is in i64, or in the type of the induction variable when it
  // is wider, so `trip + workers - 1` cannot overflow a narrow type. The start
  // of a loop over an unsigned type carries `vx.parallel_unsigned`, and its
  // ends widen with zeros: the trip of `0u8..200u8` is 200, not -56.
  bool isUnsigned = initStore->hasAttr("vx.parallel_unsigned");
  unsigned width = ivTy.getIntOrFloatBitWidth();
  Type calcTy = width < 64 ? i64Ty : ivTy;
  auto widen = [&](Value v, bool fromIv) -> Value {
    if (v.getType() == calcTy)
      return v;
    if (fromIv && isUnsigned)
      return builder.create<arith::ExtUIOp>(loc, calcTy, v);
    return builder.create<arith::ExtSIOp>(loc, calcTy, v);
  };
  auto narrow = [&](Value v) -> Value {
    if (v.getType() == ivTy)
      return v;
    return builder.create<arith::TruncIOp>(loc, ivTy, v);
  };
  auto divide = [&](Value a, Value b) -> Value {
    if (isUnsigned)
      return builder.create<arith::DivUIOp>(loc, a, b);
    return builder.create<arith::DivSIOp>(loc, a, b);
  };
  auto least = [&](Value a, Value b) -> Value {
    if (isUnsigned)
      return builder.create<arith::MinUIOp>(loc, a, b);
    return builder.create<arith::MinSIOp>(loc, a, b);
  };
  Value wid =
      widen(builder.create<func::CallOp>(loc, idFn).getResult(0), false);
  Value wcount =
      widen(builder.create<func::CallOp>(loc, countFn).getResult(0), false);
  Value lbWide = widen(lb, true);
  Value ubWide = widen(ub, true);

  Value zero = builder.create<arith::ConstantOp>(
      loc, calcTy, builder.getIntegerAttr(calcTy, 0));
  Value one = builder.create<arith::ConstantOp>(
      loc, calcTy, builder.getIntegerAttr(calcTy, 1));
  // A loop whose end is not after its start has no passes to share.
  Value trip = builder.create<arith::SubIOp>(loc, ubWide, lbWide);
  if (isUnsigned) {
    Value runs = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ugt,
                                               ubWide, lbWide);
    trip = builder.create<arith::SelectOp>(loc, runs, trip, zero);
  } else {
    trip = builder.create<arith::MaxSIOp>(loc, trip, zero);
  }
  // chunk = ceil(trip / workers), so the last worker takes the short slice and
  // no iteration is left unowned. Rounding down would drop up to workers-1
  // iterations off the end, which is the kind of wrong that still looks right.
  Value wminus1 = builder.create<arith::SubIOp>(loc, wcount, one);
  Value numer = builder.create<arith::AddIOp>(loc, trip, wminus1);
  Value chunk = divide(numer, wcount);

  // Clamping to the trip is what makes a worker past the end harmless: it gets
  // start == end and runs nothing, instead of a range beyond the data.
  Value startOff = builder.create<arith::MulIOp>(loc, wid, chunk);
  Value widPlus1 = builder.create<arith::AddIOp>(loc, wid, one);
  Value endOff = builder.create<arith::MulIOp>(loc, widPlus1, chunk);
  Value startClamped = narrow(least(startOff, trip));
  Value endClamped = narrow(least(endOff, trip));

  Value newLb = builder.create<arith::AddIOp>(loc, lb, startClamped);
  Value newUb = builder.create<arith::AddIOp>(loc, lb, endClamped);

  initStore->setOperand(0, newLb);
  boundStore->setOperand(0, newUb);
  return true;
}

struct KernelOpLowering : public OpRewritePattern<vx::KernelOp> {
  using OpRewritePattern<vx::KernelOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vx::KernelOp op,
                                PatternRewriter &rewriter) const override {
    auto funcOp = rewriter.create<func::FuncOp>(
        op.getLoc(), op.getSymName(), cast<FunctionType>(op.getFunctionType()));
    funcOp->setAttr("llvm.emit_c_interface", rewriter.getUnitAttr());

    // Move the region over
    rewriter.inlineRegionBefore(op.getBody(), funcOp.getBody(), funcOp.end());

    rewriter.eraseOp(op);
    return success();
  }
};

struct ReturnOpLowering : public OpRewritePattern<vx::ReturnOp> {
  using OpRewritePattern<vx::ReturnOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vx::ReturnOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.replaceOpWithNewOp<func::ReturnOp>(op, op.getOperands());
    return success();
  }
};

/// The host half of `vx.barrier` (Vx#379): erased. Serial execution of the
/// region already provides every ordering a block barrier asks for, so the op
/// only means something in the device clone -- which rewrote its copy to
/// `gpu.barrier` before this pattern ever runs.
struct BarrierOpLowering : public OpRewritePattern<vx::BarrierOp> {
  using OpRewritePattern<vx::BarrierOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vx::BarrierOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.eraseOp(op);
    return success();
  }
};

/// A scheduling hint of the Apple GPU means nothing on the CPU.
struct SubgroupScheduleBarrierOpLowering
    : public OpRewritePattern<vx::SubgroupScheduleBarrierOp> {
  using OpRewritePattern<vx::SubgroupScheduleBarrierOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vx::SubgroupScheduleBarrierOp op,
                                PatternRewriter &rewriter) const override {
    rewriter.eraseOp(op);
    return success();
  }
};

/// Register the LLVM target descriptions that `SimdTarget` reads to find the
/// features of a CPU.
static void registerSimdTargets() {
#ifdef VX_LLVM_HAS_X86_TARGET
  LLVMInitializeX86TargetInfo();
  LLVMInitializeX86TargetMC();
#endif
#ifdef VX_LLVM_HAS_AARCH64_TARGET
  LLVMInitializeAArch64TargetInfo();
  LLVMInitializeAArch64TargetMC();
#endif
#ifdef VX_LLVM_HAS_RISCV_TARGET
  LLVMInitializeRISCVTargetInfo();
  LLVMInitializeRISCVTargetMC();
#endif
#ifdef VX_LLVM_HAS_WEBASSEMBLY_TARGET
  LLVMInitializeWebAssemblyTargetInfo();
  LLVMInitializeWebAssemblyTargetMC();
#endif
}

/// The features of the module's CPU, as `llc` finds them. A module with no
/// target, or with `vx.cpu = "native"`, uses the features of this machine.
struct SimdTarget {
  llvm::Triple triple;
  bool native;
  std::unique_ptr<llvm::MCSubtargetInfo> info;

  explicit SimdTarget(Operation *op) {
    auto module = op->getParentOfType<ModuleOp>();
    assert(module && "a SIMD op is inside a module, which names its target");
    auto name = module->getAttrOfType<StringAttr>(
        LLVM::LLVMDialect::getTargetTripleAttrName());
    auto cpu = module->getAttrOfType<StringAttr>("vx.cpu");
    auto flags = module->getAttrOfType<ArrayAttr>("vx.cpu_features");
    native = (!name && !cpu && !flags) || (cpu && cpu.getValue() == "native");
    triple = llvm::Triple(name ? name.str() : llvm::sys::getProcessTriple());
    if (native)
      return;
    std::string error;
    const auto *target = llvm::TargetRegistry::lookupTarget(triple, error);
    if (!target)
      llvm::report_fatal_error("no LLVM target for " +
                               llvm::Twine(triple.str()) + ": " + error);
    std::string features;
    for (Attribute a : flags ? flags.getValue() : ArrayRef<Attribute>()) {
      StringRef f = cast<StringAttr>(a).getValue();
      bool sign = f.starts_with("+") || f.starts_with("-");
      features += (features.empty() ? "" : ",") + std::string(sign ? "" : "+") +
                  f.str();
    }
    info.reset(target->createMCSubtargetInfo(
        triple, cpu ? cpu.getValue() : StringRef(), features));
  }

  /// `checkFeatures` stops the compiler on a feature name that the target does
  /// not know. So check the arch of `triple` before each call.
  bool has(StringRef feature) const {
    if (native) {
      static const auto features = llvm::sys::getHostCPUFeatures();
      return features.lookup(feature);
    }
    return info->checkFeatures(("+" + feature).str());
  }
};

/// `vx.lookup_or_zero` as one instruction where the target has one with the
/// same rule: `pshufb` on x86-64 with SSSE3, `tbl` on AArch64, and `swizzle` on
/// wasm32 with `simd128`. `tbl` and `swizzle` give
/// 0 for an index of 16 or more, so an `and` with 0x8F comes first: an index
/// below 128 becomes one below 16, and the others stay at 128 or more. Any
/// other target gets one lane at a time and a `select`.
/// `vx.lookup` uses the same instructions after an `and` with 15.
///
/// The target is the triple of the module, or else the machine that runs the
/// compiler. `llc` gets `-mcpu=native`, so SSSE3 is a feature of this machine.
template <class Op> struct LookupLowering : public OpRewritePattern<Op> {
  using OpRewritePattern<Op>::OpRewritePattern;
  static constexpr bool zeroHigh = std::is_same_v<Op, vx::LookupOrZeroOp>;

  LogicalResult matchAndRewrite(Op op,
                                PatternRewriter &rewriter) const override {
    SimdTarget target(op);
    auto arch = target.triple.getArch();
    Location loc = op.getLoc();
    auto type = cast<VectorType>(op.getType());
    StringRef intrinsic;
    if (arch == llvm::Triple::wasm32 && target.has("simd128"))
      intrinsic = "llvm.wasm.swizzle";
    else if (arch == llvm::Triple::aarch64) // Every AArch64 target has NEON.
      intrinsic = "llvm.aarch64.neon.tbl1";
    else if (arch == llvm::Triple::x86_64 && target.has("ssse3"))
      intrinsic = "llvm.x86.ssse3.pshuf.b.128";
    else {
      rewriter.replaceOp(op, expandLookup(rewriter, loc, op.getTable(),
                                          op.getIdx(), zeroHigh));
      return success();
    }
    // `pshufb` reads only the low 4 bits and gives 0 when bit 7 is set, so
    // `vx.lookup_or_zero` needs no `and` there.
    Value index = op.getIdx();
    if (!zeroHigh || arch != llvm::Triple::x86_64) {
      Value mask = LLVM::ConstantOp::create(
          rewriter, loc, type,
          DenseElementsAttr::get(type, APInt(8, zeroHigh ? 0x8F : 0x0F)));
      index = LLVM::AndOp::create(rewriter, loc, index, mask);
    }
    rewriter.replaceOpWithNewOp<LLVM::CallIntrinsicOp>(
        op, type, rewriter.getStringAttr(intrinsic),
        ValueRange{op.getTable(), index});
    return success();
  }
};

/// `vx.rsqrt_estimate` as the estimate instruction of the target:
///
/// - x86-64 with AVX-512: `vrsqrt14ps` or `vrsqrt14pd`, with a relative error
///   below 2^-14. A vector of 128 or 256 bits also needs AVX512VL.
/// - other x86-64: `rsqrtps` for 4 `f32` lanes, and for 8 with AVX, with a
///   relative error below 1.5 * 2^-12.
/// - AArch64: `frsqrte` and one step of `frsqrts` for a vector of 128 bits.
///   `frsqrts(a, b)` is `(3 - a * b) / 2`, so `y * frsqrts(x * y, y)` is one
///   step of Newton's method, and the relative error is below 2^-12.
///
/// Any other target or vector gets `1 / sqrt(x)`, which has no error.
///
/// The module attribute `vx.cpu_features`, a list of feature names, gives the
/// features of the target. `SimdTarget` says when they are the features of the
/// machine that runs the compiler, because `llc` gets `-mcpu=native`.
struct RsqrtEstimateOpLowering : public OpRewritePattern<vx::RsqrtEstimateOp> {
  using OpRewritePattern<vx::RsqrtEstimateOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vx::RsqrtEstimateOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Value x = op.getX();
    auto type = cast<VectorType>(op.getType());
    Type element = type.getElementType();
    bool f32 = element.isF32();
    int64_t lanes = type.getNumElements();
    // Only a fixed-size vector has an intrinsic below.
    int64_t bits =
        type.isScalable() ? 0 : lanes * element.getIntOrFloatBitWidth();
    auto call = [&](const Twine &name, ValueRange args) -> Value {
      return LLVM::CallIntrinsicOp::create(rewriter, loc, type,
                                           rewriter.getStringAttr(name), args)
          .getResult(0);
    };

    SimdTarget target(op);
    if (target.triple.getArch() == llvm::Triple::x86_64) {
      if (target.has("avx512f") &&
          (bits == 512 ||
           ((bits == 128 || bits == 256) && target.has("avx512vl")))) {
        // The other two operands are the lanes to keep and a mask: all ones
        // keeps none of them.
        Type maskType = rewriter.getIntegerType(lanes > 8 ? 16 : 8);
        Value all = LLVM::ConstantOp::create(
            rewriter, loc, maskType, rewriter.getIntegerAttr(maskType, -1));
        rewriter.replaceOp(op, call(Twine("llvm.x86.avx512.rsqrt14.") +
                                        (f32 ? "ps." : "pd.") + Twine(bits),
                                    {x, x, all}));
        return success();
      }
      if (f32 && bits == 128 && target.has("sse")) {
        rewriter.replaceOp(op, call("llvm.x86.sse.rsqrt.ps", {x}));
        return success();
      }
      if (f32 && bits == 256 && target.has("avx")) {
        rewriter.replaceOp(op, call("llvm.x86.avx.rsqrt.ps.256", {x}));
        return success();
      }
    }
    if (target.triple.getArch() == llvm::Triple::aarch64 && bits == 128) {
      StringRef suffix = f32 ? "v4f32" : "v2f64";
      Value y = call(Twine("llvm.aarch64.neon.frsqrte.") + suffix, {x});
      Value xy = LLVM::FMulOp::create(rewriter, loc, x, y);
      Value step = call(Twine("llvm.aarch64.neon.frsqrts.") + suffix, {xy, y});
      rewriter.replaceOpWithNewOp<LLVM::FMulOp>(op, y, step);
      return success();
    }
    Value one = LLVM::ConstantOp::create(
        rewriter, loc, type,
        DenseElementsAttr::get(type, rewriter.getFloatAttr(element, 1.0)));
    Value root = LLVM::SqrtOp::create(rewriter, loc, x);
    rewriter.replaceOpWithNewOp<LLVM::FDivOp>(op, one, root);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Selects with no branch on a secret (`vx.ct_select`, `vx.ct_barrier`)
//===----------------------------------------------------------------------===//

/// An inline assembly statement with one result. It has no side effects, so
/// the optimizer may remove it when no code uses the result. But it cannot see
/// what the statement computes.
static Value inlineAsmValue(PatternRewriter &rewriter, Location loc, Type type,
                            ValueRange operands, StringRef text,
                            StringRef constraints) {
  return rewriter
      .create<LLVM::InlineAsmOp>(loc, type, operands, text, constraints,
                                 /*has_side_effects=*/false,
                                 /*is_align_stack=*/false,
                                 LLVM::tailcallkind::TailCallKind::None,
                                 LLVM::AsmDialectAttr(), ArrayAttr())
      .getResult(0);
}

/// `x` through an empty assembly statement that takes it in a register and
/// gives it back. A value of fewer than 32 bits goes through as 32 bits.
static Value valueBarrier(PatternRewriter &rewriter, Location loc, Value x) {
  auto type = cast<IntegerType>(x.getType());
  if (type.getWidth() >= 32)
    return inlineAsmValue(rewriter, loc, type, x, "", "=r,0");
  Type i32 = rewriter.getI32Type();
  Value wide = LLVM::ZExtOp::create(rewriter, loc, i32, x);
  Value hidden = inlineAsmValue(rewriter, loc, i32, wide, "", "=r,0");
  return LLVM::TruncOp::create(rewriter, loc, type, hidden);
}

/// The number of bits of an integer or of a vector of integers.
static unsigned ctBits(Type type) {
  if (auto vec = dyn_cast<VectorType>(type))
    return vec.getNumElements() * vec.getElementType().getIntOrFloatBitWidth();
  return cast<IntegerType>(type).getWidth();
}

/// Whether the ct ops can take a value of `type`: an integer of at most 64
/// bits, or a vector of a multiple of 128 bits.
static bool ctTypeFits(Type type) {
  unsigned bits = ctBits(type);
  return isa<VectorType>(type) ? bits % 128 == 0 : bits <= 64;
}

/// The vector `x` through empty assembly statements, 128 bits at a time. Each
/// piece goes through a vector register on x86-64 and AArch64, and as two
/// 64-bit words through general registers on other targets.
static Value vectorBarrier(PatternRewriter &rewriter, Location loc, Value x,
                           llvm::Triple::ArchType arch) {
  auto type = cast<VectorType>(x.getType());
  unsigned words = ctBits(type) / 64;
  Type i64 = rewriter.getI64Type();
  auto wordsType = VectorType::get({words}, i64);
  auto pieceType = VectorType::get({2}, i64);
  Value in = LLVM::BitcastOp::create(rewriter, loc, wordsType, x);
  Value out = LLVM::PoisonOp::create(rewriter, loc, wordsType);
  auto index = [&](unsigned i) -> Value {
    return LLVM::ConstantOp::create(rewriter, loc, i64,
                                    rewriter.getI64IntegerAttr(i));
  };
  StringRef constraints = arch == llvm::Triple::x86_64    ? "=x,0"
                          : arch == llvm::Triple::aarch64 ? "=w,0"
                                                          : "";
  for (unsigned first = 0; first < words; first += 2) {
    if (constraints.empty()) {
      for (unsigned i = first; i < first + 2; ++i) {
        Value word =
            LLVM::ExtractElementOp::create(rewriter, loc, in, index(i));
        out = LLVM::InsertElementOp::create(
            rewriter, loc, out, valueBarrier(rewriter, loc, word), index(i));
      }
      continue;
    }
    Value piece = LLVM::ShuffleVectorOp::create(
        rewriter, loc, in, in,
        ArrayRef<int32_t>{static_cast<int32_t>(first),
                          static_cast<int32_t>(first + 1)});
    Value hidden =
        inlineAsmValue(rewriter, loc, pieceType, piece, "", constraints);
    for (unsigned i = 0; i < 2; ++i) {
      Value word =
          LLVM::ExtractElementOp::create(rewriter, loc, hidden, index(i));
      out = LLVM::InsertElementOp::create(rewriter, loc, out, word,
                                          index(first + i));
    }
  }
  return LLVM::BitcastOp::create(rewriter, loc, type, out);
}

/// `x`, an integer or a vector of integers, hidden from the optimizer.
static Value ctBarrier(PatternRewriter &rewriter, Location loc, Value x,
                       llvm::Triple::ArchType arch) {
  if (isa<VectorType>(x.getType()))
    return vectorBarrier(rewriter, loc, x, arch);
  return valueBarrier(rewriter, loc, x);
}

/// The integer `value` of `type`, in each lane when `type` is a vector.
static Value ctConstant(PatternRewriter &rewriter, Location loc, Type type,
                        int64_t value) {
  if (auto vec = dyn_cast<VectorType>(type)) {
    Attribute lane = rewriter.getIntegerAttr(vec.getElementType(), value);
    return LLVM::ConstantOp::create(rewriter, loc, type,
                                    DenseElementsAttr::get(vec, lane));
  }
  return LLVM::ConstantOp::create(rewriter, loc, type,
                                  rewriter.getIntegerAttr(type, value));
}

/// `vx.ct_barrier`: the value, hidden from the optimizer.
struct CtBarrierOpLowering : public OpRewritePattern<vx::CtBarrierOp> {
  using OpRewritePattern<vx::CtBarrierOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vx::CtBarrierOp op,
                                PatternRewriter &rewriter) const override {
    if (!ctTypeFits(op.getType()))
      return rewriter.notifyMatchFailure(
          op, "ct_barrier takes an integer of at most 64 bits, or a vector of "
              "a multiple of 128 bits");
    llvm::Triple::ArchType arch = SimdTarget(op).triple.getArch();
    rewriter.replaceOp(op, ctBarrier(rewriter, op.getLoc(), op.getX(), arch));
    return success();
  }
};

/// `vx.ct_select`: `a` when `cond` is not 0, else `b`, with no branch.
///
/// - An integer on x86-64: `test` and `cmov`. The result starts as `b`, and
///   `cmovne` replaces it by `a` when `cond` is not 0.
/// - An integer on AArch64: `tst` and `csel`.
/// - A vector, and an integer on other targets: `(a & m) | (b & ~m)`, where
///   each lane of `m` is all ones when that lane of `cond` is not 0. `m` goes
///   through `ctBarrier`, so the optimizer cannot know that its lanes are 0 or
///   all ones, and cannot turn the arithmetic back into a select.
///
/// `cmov` and `csel` take 32 or 64 bits, so a narrower value goes through
/// them as 32 bits.
struct CtSelectOpLowering : public OpRewritePattern<vx::CtSelectOp> {
  using OpRewritePattern<vx::CtSelectOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(vx::CtSelectOp op,
                                PatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    Type type = op.getType();
    if (!ctTypeFits(type))
      return rewriter.notifyMatchFailure(
          op, "ct_select takes an integer of at most 64 bits, or a vector of "
              "a multiple of 128 bits");
    SimdTarget target(op);
    llvm::Triple::ArchType arch = target.triple.getArch();
    bool vector = isa<VectorType>(type);
    if (!vector &&
        (arch == llvm::Triple::x86_64 || arch == llvm::Triple::aarch64)) {
      bool x86 = arch == llvm::Triple::x86_64;
      bool bits64 = ctBits(type) > 32;
      Type wide = bits64 ? rewriter.getI64Type() : rewriter.getI32Type();
      auto widen = [&](Value v) -> Value {
        return v.getType() == wide
                   ? v
                   : LLVM::ZExtOp::create(rewriter, loc, wide, v);
      };
      StringRef text;
      StringRef constraints;
      if (x86) {
        text = bits64 ? "testq $1, $1\n\tcmovneq $2, $0"
                      : "testl $1, $1\n\tcmovnel $2, $0";
        constraints = "=r,r,r,0,~{flags}";
      } else {
        text = bits64 ? "tst $1, $1\n\tcsel $0, $2, $3, ne"
                      : "tst ${1:w}, ${1:w}\n\tcsel ${0:w}, ${2:w}, ${3:w}, ne";
        constraints = "=r,r,r,r,~{cc}";
      }
      Value result = inlineAsmValue(
          rewriter, loc, wide,
          {widen(op.getCond()), widen(op.getA()), widen(op.getB())}, text,
          constraints);
      if (wide != type)
        result = LLVM::TruncOp::create(rewriter, loc, type, result);
      rewriter.replaceOp(op, result);
      return success();
    }
    Value zero = ctConstant(rewriter, loc, type, 0);
    Value ones = ctConstant(rewriter, loc, type, -1);
    Value set = LLVM::ICmpOp::create(rewriter, loc, LLVM::ICmpPredicate::ne,
                                     op.getCond(), zero);
    Value bit = LLVM::ZExtOp::create(rewriter, loc, type, set);
    Value mask = ctBarrier(rewriter, loc,
                           LLVM::SubOp::create(rewriter, loc, zero, bit), arch);
    Value keepA = LLVM::AndOp::create(rewriter, loc, op.getA(), mask);
    Value notMask = LLVM::XOrOp::create(rewriter, loc, mask, ones);
    Value keepB = LLVM::AndOp::create(rewriter, loc, op.getB(), notMask);
    rewriter.replaceOpWithNewOp<LLVM::OrOp>(op, keepA, keepB);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// The two expansions of each lane op (`LaneOpInterface`)
//===----------------------------------------------------------------------===//

// The methods of the ops are outside the anonymous namespace of this file.
} // namespace

Value vx::LaneReduceOp::expandOnHost(OpBuilder &b) {
  LaneReduction r = laneReduction(*this);
  return laneResult(r, expandLaneReductionOnHost(b, r));
}

Value vx::LaneArgmaxOp::expandOnHost(OpBuilder &b) {
  LaneReduction r = laneReduction(*this);
  return laneResult(r, expandLaneReductionOnHost(b, r));
}

Value vx::LaneSortOp::expandOnHost(OpBuilder &b) {
  expandLaneSortOnHost(b, *this);
  return Value();
}

FailureOr<Value> vx::LaneSortOp::expandInKernel(OpBuilder &b) {
  if (getSerial())
    return expandOnHost(b);
  expandLaneSortOnDevice(b, *this);
  return Value();
}

Value vx::LaneMatmulOp::expandOnHost(OpBuilder &b) {
  expandLaneMatmulOnHost(b, *this);
  return Value();
}

Value vx::LaneCopyAsyncOp::expandOnHost(OpBuilder &b) {
  expandLaneCopyOnHost(b, laneCopyOf(getOperation()));
  return Value();
}

Value vx::LaneCopyRowsAsyncOp::expandOnHost(OpBuilder &b) {
  expandLaneCopyOnHost(b, laneCopyOf(getOperation()));
  return Value();
}

Value vx::LaneCopyAsyncMapOp::expandOnHost(OpBuilder &b) {
  expandLaneCopyOnHost(b, laneCopyOf(getOperation()));
  return Value();
}

/// The copy ended at its start, so there is nothing to wait for.
Value vx::LaneCopyWaitOp::expandOnHost(OpBuilder &) { return Value(); }

/// The CPU has no prefetch into L2, so a prefetch does nothing.
Value vx::LanePrefetchOp::expandOnHost(OpBuilder &) { return Value(); }

Value vx::LaneCopyOp::expandOnHost(OpBuilder &b) {
  expandLaneCopyNowOnHost(b, *this);
  return Value();
}

FailureOr<Value> vx::LaneCopyOp::expandInKernel(OpBuilder &b) {
  if (getSerial())
    return expandOnHost(b);
  expandLaneCopyNowOnDevice(b, *this);
  return Value();
}

Value vx::LaneFillOp::expandOnHost(OpBuilder &b) {
  expandLaneFillOnHost(b, *this);
  return Value();
}

FailureOr<Value> vx::LaneFillOp::expandInKernel(OpBuilder &b) {
  if (getSerial())
    return expandOnHost(b);
  expandLaneFillOnDevice(b, *this);
  return Value();
}

Value vx::LaneScaleRowsOp::expandOnHost(OpBuilder &b) {
  expandLaneScaleRowsOnHost(b, *this);
  return Value();
}

FailureOr<Value> vx::LaneScaleRowsOp::expandInKernel(OpBuilder &b) {
  if (getSerial())
    return expandOnHost(b);
  expandLaneScaleRowsOnDevice(b, *this);
  return Value();
}

Value vx::LaneMatmulScaledOp::expandOnHost(OpBuilder &b) {
  expandLaneMatmulScaledOnHost(b, *this);
  return Value();
}

FailureOr<Value> vx::LaneMatmulScaledOp::expandInKernel(OpBuilder &b) {
  if (getSerial())
    return expandOnHost(b);
  expandLaneMatmulScaledOnDevice(b, *this);
  return Value();
}

namespace {

/// The host half of every lane op: its loops of the CPU.
struct LaneOpLowering : public OpInterfaceRewritePattern<vx::LaneOpInterface> {
  using OpInterfaceRewritePattern<
      vx::LaneOpInterface>::OpInterfaceRewritePattern;

  LogicalResult matchAndRewrite(vx::LaneOpInterface op,
                                PatternRewriter &rewriter) const override {
    if (Value v = op.expandOnHost(rewriter))
      rewriter.replaceOp(op, v);
    else
      rewriter.eraseOp(op);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Device images
//===----------------------------------------------------------------------===//

/// The GPU generation to compile a device kernel for: `VX_GPU_CHIP` if it is
/// set, else the `chip:` of the machine file's topology, else `sm_80`. Code for
/// `sm_80` does not load on an `sm_70` device.
static std::string deviceChip(gpu::GPUModuleOp gpuModule) {
  if (const char *chip = ::getenv("VX_GPU_CHIP"))
    if (*chip)
      return chip;
  if (auto chip = gpuModule->getAttrOfType<StringAttr>("vx.chip"))
    return chip.str();
  return "sm_80";
}

/// The PTX ISA version for `chip`, as an NVPTX feature. 7.6 is what CUDA 11.6
/// and later accept. A newer chip needs a newer version: 7.8 for `sm_89` and
/// `sm_90`, 8.3 for `sm_90a` (which has `wgmma` and the tensor-map fence
/// `fence.proxy.tensormap`), 8.8 for every `sm_10x` and `sm_12x` chip, and 9.0
/// for `sm_110`.
static std::string ptxFeatureFor(StringRef chip) {
  unsigned number = 0;
  chip.drop_front(3).take_while(llvm::isDigit).getAsInteger(10, number);
  bool archSpecific = chip.ends_with("a");
  if (number >= 110 && number < 120)
    return "+ptx90";
  if (number >= 100)
    return "+ptx88";
  if (number >= 90)
    return archSpecific ? "+ptx83" : "+ptx78";
  if (number >= 89)
    return "+ptx78";
  return "+ptx76";
}

static bool chipHasTensorMaps(StringRef chip) {
  unsigned number = 0, version = 0;
  chip.drop_front(3).take_while(llvm::isDigit).getAsInteger(10, number);
  StringRef(ptxFeatureFor(chip)).drop_front(4).getAsInteger(10, version);
  return number >= 90 && version >= 83;
}

/// libdevice.10.bc, if this machine has it.
///
/// Every `math` op lowers to a libdevice call under the NVVM conversion --
/// `__nv_expf` for `.exp()`, and `__nv_sqrtf` too, which has a native PTX
/// instruction. Linking the bitcode resolves and inlines them:
/// `math.exp` becomes a single `ex2.approx.f32` and the module is left with no
/// externals at all, which is what makes it loadable.
///
/// The file is architecture-independent bitcode, so it need not come from the
/// machine that will run the kernel; copying it to a laptop is enough, which is
/// the case that matters here because the host program compiles where the
/// developer is and runs where the GPU is.
///
/// Absent, the kernel is still compiled and still emitted, carrying an
/// unresolved `__nv_expf` that a loader will name. Refusing to emit would
/// suppress the one diagnostic worth having.
static std::string deviceLibdevice() {
  if (const char *path = ::getenv("VX_LIBDEVICE"))
    if (*path)
      return path;
  SmallVector<std::string, 2> candidates;
  if (const char *home = ::getenv("CUDA_HOME"))
    if (*home)
      candidates.push_back(std::string(home) +
                           "/nvvm/libdevice/libdevice.10.bc");
  candidates.push_back("/usr/local/cuda/nvvm/libdevice/libdevice.10.bc");
  for (const std::string &candidate : candidates)
    if (llvm::sys::fs::exists(candidate))
      return candidate;
  return {};
}

/// The memory model forbids load buffering, as RC11 does: a relaxed read and a
/// write after it are not reordered, so no value comes out of thin air
/// (formal/memory_model/tests/load_buffering_relaxed.litmus). PTX and AArch64
/// may move a relaxed load after a later store, so every relaxed read becomes
/// an acquire read: loads, read-modify-writes and compare-and-swaps. A module
/// with `vx.weak_relaxed_atomics`, from `-fweak-relaxed-atomics`, keeps them
/// relaxed.
static void orderRelaxedReads(Operation *root) {
  auto withAcquire = [](LLVM::AtomicOrdering o) {
    if (o == LLVM::AtomicOrdering::monotonic)
      return LLVM::AtomicOrdering::acquire;
    if (o == LLVM::AtomicOrdering::release)
      return LLVM::AtomicOrdering::acq_rel;
    return o;
  };
  root->walk([&](Operation *op) {
    if (auto load = dyn_cast<LLVM::LoadOp>(op)) {
      if (load.getOrdering() == LLVM::AtomicOrdering::monotonic)
        load.setOrdering(LLVM::AtomicOrdering::acquire);
    } else if (auto rmw = dyn_cast<LLVM::AtomicRMWOp>(op)) {
      rmw.setOrdering(withAcquire(rmw.getOrdering()));
    } else if (auto cas = dyn_cast<LLVM::AtomicCmpXchgOp>(op)) {
      cas.setSuccessOrdering(withAcquire(cas.getSuccessOrdering()));
      if (cas.getFailureOrdering() == LLVM::AtomicOrdering::monotonic)
        cas.setFailureOrdering(LLVM::AtomicOrdering::acquire);
    }
  });
}

/// LLVM's NVPTX back end gives each `atomicrmw` the PTX default, a relaxed
/// `atom`, whatever its order. So the order moves into fences around a relaxed
/// one, as in the PTX memory model's mapping for C++: a release fence before it
/// (seq_cst for a seq_cst one) and an acquire fence after it, at its scope.
static void fenceOrderedReadModifyWrites(Operation *root) {
  using LLVM::AtomicOrdering;
  root->walk([&](LLVM::AtomicRMWOp rmw) {
    AtomicOrdering o = rmw.getOrdering();
    bool releases = o == AtomicOrdering::release ||
                    o == AtomicOrdering::acq_rel ||
                    o == AtomicOrdering::seq_cst;
    bool acquires = o == AtomicOrdering::acquire ||
                    o == AtomicOrdering::acq_rel ||
                    o == AtomicOrdering::seq_cst;
    if (!releases && !acquires)
      return;
    StringRef scope = rmw.getSyncscope().value_or(StringRef());
    OpBuilder b(rmw);
    if (releases)
      b.create<LLVM::FenceOp>(rmw.getLoc(),
                              o == AtomicOrdering::seq_cst
                                  ? AtomicOrdering::seq_cst
                                  : AtomicOrdering::release,
                              scope);
    rmw.setOrdering(AtomicOrdering::monotonic);
    if (acquires) {
      b.setInsertionPointAfter(rmw);
      b.create<LLVM::FenceOp>(rmw.getLoc(), AtomicOrdering::acquire, scope);
    }
  });
}

/// Whether `-fweak-relaxed-atomics` was given for the module that holds `op`.
static bool weakRelaxedAtomics(Operation *op) {
  ModuleOp module =
      isa<ModuleOp>(op) ? cast<ModuleOp>(op) : op->getParentOfType<ModuleOp>();
  return module && module->hasAttr("vx.weak_relaxed_atomics");
}

/// The wait for the kernels before this one on the stream (sm_90 and later).
constexpr StringLiteral gridDependencyWait = "griddepcontrol.wait;";

/// Whether the compile asked for kernels that wait for the kernels before them
/// (`VX_GPU_PDL=1`). A launch with programmatic dependent launch can then start
/// such a kernel while the kernel before it still runs.
static bool gridDependenciesRequested() {
  const char *on = ::getenv("VX_GPU_PDL");
  return on && StringRef(on) == "1";
}

/// Whether `v`, a memref or a pointer, may point into global memory, which
/// another kernel can read or write. Shared memory, a lane's own stack slot,
/// and a view of either are not global.
static bool mayBeGlobal(Value v) {
  while (true) {
    Type type = v.getType();
    if (auto m = dyn_cast<MemRefType>(type)) {
      Attribute space = m.getMemorySpace();
      if (auto n = dyn_cast_or_null<IntegerAttr>(space))
        if (n.getInt() == 3 || n.getInt() == 5)
          return false;
      if (auto g = dyn_cast_or_null<gpu::AddressSpaceAttr>(space))
        if (g.getValue() != gpu::AddressSpace::Global)
          return false;
    }
    if (auto p = dyn_cast<LLVM::LLVMPointerType>(type))
      if (p.getAddressSpace() == 3 || p.getAddressSpace() == 5)
        return false;
    Operation *def = v.getDefiningOp();
    if (!def)
      return true;
    if (isa<memref::AllocaOp, LLVM::AllocaOp>(def))
      return false;
    auto view = dyn_cast<ViewLikeOpInterface>(def);
    if (!view)
      return true;
    v = view.getViewSource();
  }
}

/// Whether `op` may read or write global memory. An op with regions answers
/// only for itself, because the ops in its regions answer for themselves. A
/// call answers for its callee. An op whose effects are unknown counts. A
/// prefetch into L2 does not count: it reads no value, so it can come before
/// the wait.
static bool touchesGlobalMemory(Operation *op,
                                DenseMap<Operation *, bool> &callees) {
  if (isa<gpu::BarrierOp, NVVM::Barrier0Op, NVVM::BarrierOp, NVVM::SyncWarpOp,
          NVVM::CpAsyncBulkPrefetchOp>(op) ||
      op->hasTrait<OpTrait::HasRecursiveMemoryEffects>())
    return false;
  if (auto call = dyn_cast<CallOpInterface>(op)) {
    auto callee = dyn_cast_or_null<FunctionOpInterface>(call.resolveCallable());
    if (!callee || callee.isExternal())
      return true;
    // A recursive call counts until its callee is known.
    auto [known, added] = callees.try_emplace(callee, true);
    if (!added)
      return known->second;
    WalkResult walk = callee->walk([&](Operation *inner) {
      if (inner != callee.getOperation() && touchesGlobalMemory(inner, callees))
        return WalkResult::interrupt();
      return WalkResult::advance();
    });
    return callees[callee] = walk.wasInterrupted();
  }
  auto memory = dyn_cast<MemoryEffectOpInterface>(op);
  if (!memory)
    return !op->hasTrait<OpTrait::IsTerminator>();
  SmallVector<MemoryEffects::EffectInstance> effects;
  memory.getEffects(effects);
  return llvm::any_of(effects, [](const MemoryEffects::EffectInstance &e) {
    if (isa<MemoryEffects::Allocate, MemoryEffects::Free>(e.getEffect()))
      return false;
    if (Value v = e.getValue())
      return mayBeGlobal(v);
    return e.getResource() !=
           SideEffects::AutomaticAllocationScopeResource::get();
  });
}

/// Makes each kernel of `device` wait for the kernels before it on the stream,
/// and gives the names of the kernels.
///
/// - The wait goes before the first read or write of global memory, in the
///   block that dominates all of them. It moves out of each loop inside the
///   outermost loop, so it runs once for each pass of the block loop, never in
///   a lane loop.
/// - `griddepcontrol.launch_dependents` follows it, so the next kernel starts
///   only after the kernel before this one ended.
/// - A second wait goes before each return that the first wait does not
///   dominate. This kernel must not end before the kernels before it, because
///   the kernel after it may wait only for this one.
static llvm::StringSet<> waitForEarlierKernels(ModuleOp device) {
  llvm::StringSet<> waiting;
  DenseMap<Operation *, bool> callees;
  device.walk([&](gpu::GPUFuncOp f) {
    if (!f.isKernel() || f.getBody().empty())
      return;
    Region &body = f.getBody();
    DominanceInfo dominance(f);
    // A block that never runs is not in the dominator tree.
    llvm::SmallSetVector<Operation *, 8> touching;
    f.walk([&](Operation *op) {
      if (op == f.getOperation() || !touchesGlobalMemory(op, callees))
        return;
      Operation *outer = body.findAncestorOpInRegion(*op);
      if (dominance.isReachableFromEntry(outer->getBlock()))
        touching.insert(outer);
    });
    OpBuilder b(f.getContext());
    Location loc = f.getLoc();
    Block *at = nullptr;
    if (!touching.empty()) {
      at = &body.front();
      if (!body.hasOneBlock()) {
        at = touching.front()->getBlock();
        for (Operation *op : touching)
          at = dominance.findNearestCommonDominator(at, op->getBlock());
        auto &tree = dominance.getDomTree(&body);
        CFGLoopInfo loops(tree);
        while (loops.getLoopDepth(at) > 1)
          at = tree.getNode(loops.getLoopFor(at)->getHeader())
                   ->getIDom()
                   ->getBlock();
      }
      Operation *before = at->getTerminator();
      for (Operation &op : *at) {
        if (touching.contains(&op)) {
          before = &op;
          break;
        }
      }
      b.setInsertionPoint(before);
      lanePtx(b, loc, gridDependencyWait, "~{memory}", {});
      lanePtx(b, loc, "griddepcontrol.launch_dependents;", "", {});
    }
    f.walk([&](gpu::ReturnOp ret) {
      if (at &&
          (at == ret->getBlock() || dominance.dominates(at, ret->getBlock())))
        return;
      b.setInsertionPoint(ret);
      lanePtx(b, loc, gridDependencyWait, "~{memory}", {});
    });
    waiting.insert(f.getName());
  });
  return waiting;
}

/// Mark the buffers of each kernel in `device`, the lowered copy of
/// `original`. A buffer that nothing writes while the kernel runs is `noalias
/// readonly`, as Rust marks a `&T`, so NVPTX loads it through the read-only
/// cache (`ld.global.nc`). A buffer that only this parameter writes is
/// `noalias`. The NVVM conversion splits a memref parameter into its fields,
/// 3 + 2 * rank of them, and drops these marks, so they go on its two pointers.
/// The alignment of the buffer's memory space goes on the aligned pointer, the
/// one that loads use. The runtime checks it at launch.
///
/// A kernel in `waiting` can run while the kernel before it still writes its
/// buffers, so none of them is `readonly`. LLVM may take the memory of a
/// `noalias readonly` pointer as constant, and then move its loads above the
/// wait. Each wait also takes the aligned pointers as operands. Without them,
/// LLVM finds that a buffer the kernel only reads is `readonly` by itself. So
/// a kernel in `waiting` whose waits are not found is an error.
static LogicalResult markKernelBuffers(gpu::GPUModuleOp original,
                                       ModuleOp device,
                                       const llvm::StringSet<> &waiting,
                                       std::string &error) {
  MLIRContext *ctx = device.getContext();
  WalkResult result = original.walk([&](gpu::GPUFuncOp f) {
    auto access = f->getAttrOfType<ArrayAttr>("vx.arg_access");
    auto align = f->getAttrOfType<ArrayAttr>("vx.arg_align");
    const bool waits = waiting.contains(f.getName());
    if (!access && !align && !waits)
      return WalkResult::advance();
    LLVM::LLVMFuncOp lowered;
    device.walk([&](LLVM::LLVMFuncOp g) {
      if (g.getSymName() == f.getName())
        lowered = g;
    });
    if (!lowered && waits) {
      error =
          "the kernel " + f.getName().str() +
          " waits for the kernels before it, but the NVPTX pipeline lost it";
      return WalkResult::interrupt();
    }
    if (!lowered)
      return WalkResult::advance();
    unsigned at = 0;
    SmallVector<Value> pointers;
    for (auto [i, ty] : llvm::enumerate(f.getArgumentTypes())) {
      auto memref = dyn_cast<MemRefType>(ty);
      StringRef kind = access && i < access.size()
                           ? cast<StringAttr>(access[i]).getValue()
                           : "";
      if (memref && (kind == "readonly" || kind == "noalias")) {
        for (unsigned p : {at, at + 1}) {
          lowered.setArgAttr(p, "llvm.noalias", UnitAttr::get(ctx));
          if (kind == "readonly" && !waits)
            lowered.setArgAttr(p, "llvm.readonly", UnitAttr::get(ctx));
        }
      }
      int64_t bytes =
          align && i < align.size() ? cast<IntegerAttr>(align[i]).getInt() : 0;
      if (memref && bytes != 0)
        lowered.setArgAttr(at + 1, "llvm.align",
                           IntegerAttr::get(IntegerType::get(ctx, 64), bytes));
      if (memref)
        pointers.push_back(lowered.getArgument(at + 1));
      at += memref ? 3 + 2 * memref.getRank() : 1;
    }
    assert(at == lowered.getNumArguments() &&
           "a kernel's memref parameter is 3 + 2 * rank LLVM parameters");
    if (!waits)
      return WalkResult::advance();
    SmallVector<LLVM::InlineAsmOp> waitOps;
    lowered.walk([&](LLVM::InlineAsmOp a) {
      if (a.getAsmString() == gridDependencyWait)
        waitOps.push_back(a);
    });
    if (waitOps.empty()) {
      error = "the kernel " + f.getName().str() +
              " waits for the kernels before it, but its waits are missing";
      return WalkResult::interrupt();
    }
    std::string constraints;
    for (size_t k = 0; k < pointers.size(); ++k)
      constraints += "l,";
    constraints += "~{memory}";
    for (LLVM::InlineAsmOp a : waitOps) {
      OpBuilder b(a);
      lanePtx(b, a.getLoc(), gridDependencyWait, constraints, pointers);
      a.erase();
    }
    return WalkResult::advance();
  });
  return failure(result.wasInterrupted());
}

/// The dialect translations a device module needs in this process, and a copy
/// of it in a module of its own.
///
/// Both image pipelines need the same two things, for the same reasons, so they
/// ask for them here rather than each writing the setup out.
///
/// `#nvvm.target` cannot serialize itself until the external model is attached,
/// and translating a kernel to LLVM IR needs the NVVM and GPU dialects'
/// translation interfaces. melior's `register_all_dialects` supplies neither --
/// in this MLIR neither `registerAllDialects` nor `registerAllExtensions`
/// mentions NVVM -- so this is where they arrive. Appending is idempotent and
/// reaches dialects that are already loaded.
///
/// The copy is in a module of its own because the passes that follow are not
/// scoped to device code: run against the real module they would rewrite the
/// host program that this pass is itself in the middle of converting. And a
/// failure in here cannot then leave the host module half-lowered -- the copy
/// is what gets damaged.
static OwningOpRef<ModuleOp> deviceModuleCopy(gpu::GPUModuleOp gpuModule) {
  DialectRegistry registry;
  registerAllToLLVMIRTranslations(registry);
  NVVM::registerNVVMTargetInterfaceExternalModels(registry);
  gpuModule.getContext()->appendDialectRegistry(registry);

  OwningOpRef<ModuleOp> device = ModuleOp::create(gpuModule.getLoc());
  device->getBody()->push_back(gpuModule->clone());
  return device;
}

static std::unique_ptr<Pass> createLifetimeMarkersOnAllocasPass();

/// Conversions to and from bf16 as integer operations that round to nearest
/// even, as on the CPU. The pipeline expands them only after `vx-to-llvm`, so
/// that an NVIDIA GPU converts with one `cvt.rn.bf16.f32`. The printers of the
/// Apple GPU and of SPIR-V write a conversion as a cast, so they get the
/// expansion here.
static void expandBf16Conversions(gpu::GPUModuleOp gpuModule) {
  RewritePatternSet patterns(gpuModule.getContext());
  arith::populateExpandBFloat16Patterns(patterns);
  // Only the conversions change. A fold here would hide an op that the
  // printers refuse, such as a `memref.cast` of a tensor.
  GreedyRewriteConfig config;
  config.enableFolding(false)
      .enableConstantCSE(false)
      .setRegionSimplificationLevel(GreedySimplifyRegionLevel::Disabled);
  (void)applyPatternsGreedily(gpuModule, std::move(patterns), config);
}

/// Compile a `gpu.module` to a device image, as PTX text.
///
/// This is the pipeline a standalone script established, moved into the
/// compiler. That script drove `convert-vx-to-standard`'s own kernel to
/// sm_80 by hand and reported what was left; running the same passes here is
/// what turns "this kernel can reach PTX" into "every compile produces one".
/// The script still exists and still runs the pipeline externally, so the two
/// transcriptions can be compared -- which is how the first one was checked.
///
/// PTX rather than a cubin, for two reasons. The driver JITs PTX inside
/// `cuModuleLoadData`, so a worker needs no `ptxas` and the compile host needs
/// no CUDA toolkit; and PTX stays loadable on a device newer than the one it
/// was compiled for, which a cubin is not. It costs a JIT on first load, once
/// per worker per kernel, against a dispatch path whose overhead is already
/// tens of microseconds.
///
/// Serialized from a copy in a module of its own -- see `deviceModuleCopy` for
/// why.
///
/// Returns an empty image on failure, with `error` naming the stage.
/// The constant `C` of `v` when it is `or disjoint X, C`, or a `zext` or a
/// `sext` of one, widened to the type of `v`. `rest` gives `X`, or its
/// extension.
struct DisjointConstant {
  llvm::APInt c;
  llvm::Value *x;
  llvm::CastInst *ext;
  llvm::Value *rest(llvm::IRBuilder<> &b, llvm::Type *type) const {
    return ext ? b.CreateCast(ext->getOpcode(), x, type) : x;
  }
};
static std::optional<DisjointConstant> disjointConstant(llvm::Value *v) {
  using namespace llvm::PatternMatch;
  auto *ext = dyn_cast<llvm::CastInst>(v);
  if (ext && !isa<llvm::ZExtInst, llvm::SExtInst>(ext))
    return std::nullopt;
  auto *disjoint =
      dyn_cast<llvm::PossiblyDisjointInst>(ext ? ext->getOperand(0) : v);
  llvm::Value *x;
  const llvm::APInt *c;
  if (!disjoint || !disjoint->isDisjoint() ||
      !match(disjoint, m_Or(m_Value(x), m_APInt(c))) ||
      (isa_and_nonnull<llvm::SExtInst>(ext) && c->isNegative()))
    return std::nullopt;
  return DisjointConstant{c->zext(v->getType()->getScalarSizeInBits()), x, ext};
}

/// Asks LLVM to unroll each loop of a kernel that runs at most 16 times and
/// holds no other loop. LLVM unrolls such a loop by itself only when its body
/// is small. Unrolled, a loop such as `for j in 0..8` that picks one of eight
/// values with `j == 1`, `j == 2` and so on has a constant `j` in each copy,
/// and the picks fold. The Metal code generator unrolls outer loops too, but
/// on NVIDIA that added register spills to a top-k kernel. The loop counters
/// are still in stack slots here, and LLVM cannot count the trips of such a
/// loop. So SROA moves them to registers in a copy of the function, and the
/// trips are counted there. SROA on the function itself, this early, added
/// spills to another kernel.
static void unrollShortLoops(llvm::Module &module) {
  constexpr unsigned maxUnrolledTrips = 16;
  llvm::LoopAnalysisManager loops;
  llvm::FunctionAnalysisManager functions;
  llvm::CGSCCAnalysisManager calls;
  llvm::ModuleAnalysisManager modules;
  llvm::PassBuilder builder;
  builder.registerModuleAnalyses(modules);
  builder.registerCGSCCAnalyses(calls);
  builder.registerFunctionAnalyses(functions);
  builder.registerLoopAnalyses(loops);
  builder.crossRegisterProxies(loops, functions, calls, modules);
  llvm::FunctionPassManager cleanup;
  // The copy keeps the blocks of the function, so a loop of the copy and the
  // loop of the function with the same header are the same loop.
  cleanup.addPass(llvm::SROAPass(llvm::SROAOptions::PreserveCFG));
  llvm::SmallVector<llvm::Function *> kernels;
  for (llvm::Function &f : module)
    if (!f.isDeclaration())
      kernels.push_back(&f);
  for (llvm::Function *f : kernels) {
    llvm::ValueToValueMapTy copied;
    llvm::Function *copy = llvm::CloneFunction(f, copied);
    llvm::DenseMap<llvm::BasicBlock *, llvm::BasicBlock *> original;
    for (llvm::BasicBlock &block : *f)
      original[llvm::cast<llvm::BasicBlock>(copied[&block])] = &block;
    cleanup.run(*copy, functions);
    llvm::DominatorTree dominators(*f);
    llvm::LoopInfo info(dominators);
    llvm::ScalarEvolution &evolution =
        functions.getResult<llvm::ScalarEvolutionAnalysis>(*copy);
    for (llvm::Loop *loop :
         functions.getResult<llvm::LoopAnalysis>(*copy).getLoopsInPreorder()) {
      // A loop that tests its condition at the top runs its header once more
      // than its body.
      unsigned trips = evolution.getSmallConstantTripCount(loop);
      llvm::BasicBlock *latch = loop->getLoopLatch();
      if (trips > 0 && latch && !loop->isLoopExiting(latch))
        --trips;
      if (!loop->isInnermost() || trips == 0 || trips > maxUnrolledTrips)
        continue;
      llvm::BasicBlock *header = original.lookup(loop->getHeader());
      assert(header && "SROA kept the blocks of the copy");
      llvm::Loop *same = info.getLoopFor(header);
      assert(same && same->getHeader() == header && same->isInnermost() &&
             "the copy has the loops of the function");
      llvm::addStringMetadataToLoop(same, "llvm.loop.unroll.full");
    }
    functions.clear(*copy, copy->getName());
    copy->eraseFromParent();
  }
}

/// Moves a constant that a disjoint `or` adds to an index outward, in the LLVM
/// IR of a kernel, where known bits show that this is exact. Here `D` is
/// `or disjoint X, C`, or a `zext` or a `sext` of it, and `Y` is `X` or its
/// extension:
///
/// - `add R, D` (or `or disjoint R, D`) becomes `or disjoint (add R, Y), C`
///   when the bits of `C` are zero in `R + Y`.
/// - `xor D, M` becomes `or disjoint (xor Y, M), C` when the bits of `C` are
///   zero in `M`.
/// - `lshr D, s` becomes `lshr Y, s` when `C` is below `2^s`.
///
/// The swizzle of a tile that `ldmatrix` reads writes element `t[4 * j + k]`
/// to `(R + (4 * j + k)) ^ M`. After these rewrites, InstCombine and CSE give
/// the places of k = 0 to 3 one base plus `k`, and the load-store vectorizer of
/// NVPTX joins the four stores. LLVM does not move the constant by itself
/// when `D` has several uses.
static void moveDisjointConstantsOut(llvm::Module &module) {
  using namespace llvm::PatternMatch;
  const llvm::DataLayout &layout = module.getDataLayout();
  auto knownZero = [&](llvm::Value *v, const llvm::APInt &c) {
    return c.isSubsetOf(llvm::computeKnownBits(v, layout).Zero);
  };
  auto rewrite = [&](llvm::Function &f) {
    bool changed = false;
    for (llvm::Instruction &i :
         llvm::make_early_inc_range(llvm::instructions(f))) {
      llvm::Value *r, *d;
      const llvm::APInt *shift;
      llvm::IRBuilder<> b(&i);
      llvm::Type *type = i.getType();
      llvm::Value *result = nullptr;
      if (match(&i, m_c_Add(m_Value(r), m_Value(d))) ||
          match(&i, m_c_DisjointOr(m_Value(r), m_Value(d)))) {
        std::optional<DisjointConstant> dc = disjointConstant(d);
        if (!dc) {
          std::swap(r, d);
          dc = disjointConstant(d);
        }
        if (!dc)
          continue;
        auto *sum = cast<llvm::Instruction>(b.CreateAdd(r, dc->rest(b, type)));
        if (knownZero(sum, dc->c)) {
          result =
              b.CreateOr(sum, llvm::ConstantInt::get(type, dc->c), "", true);
        } else {
          llvm::Value *y = sum->getOperand(1);
          sum->eraseFromParent();
          if (y != dc->x)
            cast<llvm::Instruction>(y)->eraseFromParent();
        }
      } else if (match(&i, m_Xor(m_Value(d), m_Value(r)))) {
        std::optional<DisjointConstant> dc = disjointConstant(d);
        if (!dc) {
          std::swap(r, d);
          dc = disjointConstant(d);
        }
        if (dc && knownZero(r, dc->c))
          result = b.CreateOr(b.CreateXor(dc->rest(b, type), r),
                              llvm::ConstantInt::get(type, dc->c), "", true);
      } else if (match(&i, m_LShr(m_Value(d), m_APInt(shift)))) {
        std::optional<DisjointConstant> dc = disjointConstant(d);
        if (dc && dc->c.lshr(*shift).isZero())
          result = b.CreateLShr(dc->rest(b, type), *shift);
      }
      if (!result)
        continue;
      i.replaceAllUsesWith(result);
      i.eraseFromParent();
      changed = true;
    }
    return changed;
  };
  llvm::LoopAnalysisManager loops;
  llvm::FunctionAnalysisManager functions;
  llvm::CGSCCAnalysisManager calls;
  llvm::ModuleAnalysisManager modules;
  llvm::PassBuilder builder;
  builder.registerModuleAnalyses(modules);
  builder.registerCGSCCAnalyses(calls);
  builder.registerFunctionAnalyses(functions);
  builder.registerLoopAnalyses(loops);
  builder.crossRegisterProxies(loops, functions, calls, modules);
  for (llvm::Function &f : module) {
    // The second round finds the `xor`s whose mask the first cleanup made
    // equal.
    for (int round = 0; round < 2 && rewrite(f); ++round) {
      // CSE first: InstCombine may simplify a new copy of `ext X` and the
      // old one in two different ways, and then they stop matching.
      llvm::FunctionPassManager cleanup;
      cleanup.addPass(llvm::EarlyCSEPass());
      cleanup.addPass(llvm::InstCombinePass());
      cleanup.addPass(llvm::EarlyCSEPass());
      cleanup.run(f, functions);
    }
  }
}

/// Whether `user` gives a result that does not depend on the sign or the other
/// bits of a NaN operand. LLVM specifies no such bits for a NaN result of
/// arithmetic. An operation that is not in this list costs one instruction, but
/// the result is still correct.
static bool ignoresNanBits(const llvm::Instruction *user) {
  if (isa<llvm::FCmpInst, llvm::FPToSIInst, llvm::FPToUIInst,
          llvm::BinaryOperator>(user))
    return true;
  auto *call = dyn_cast<llvm::CallInst>(user);
  const llvm::Function *callee = call ? call->getCalledFunction() : nullptr;
  if (!callee)
    return false;
  // These are functions of libdevice. On a machine without libdevice, a kernel
  // keeps its calls to them.
  if (llvm::StringSwitch<bool>(callee->getName())
          .Cases({"__nv_fmaf", "__nv_floorf", "__nv_ceilf", "__nv_rintf",
                  "__nv_rint", "__nv_sqrtf"},
                 true)
          .Default(false))
    return true;
  auto *intrinsic = dyn_cast<llvm::IntrinsicInst>(user);
  if (!intrinsic)
    return false;
  switch (intrinsic->getIntrinsicID()) {
  case llvm::Intrinsic::fma:
  case llvm::Intrinsic::sqrt:
  case llvm::Intrinsic::tanh:
  case llvm::Intrinsic::floor:
  case llvm::Intrinsic::ceil:
  case llvm::Intrinsic::trunc:
  case llvm::Intrinsic::vector_reduce_fadd:
  case llvm::Intrinsic::nvvm_round_f:
  case llvm::Intrinsic::nvvm_round_d:
  case llvm::Intrinsic::nvvm_sqrt_rn_f:
  case llvm::Intrinsic::nvvm_sqrt_approx_f:
    return true;
  default:
    return false;
  }
}

static bool isNegOrAbs(const llvm::Instruction *i) {
  auto *intrinsic = dyn_cast<llvm::IntrinsicInst>(i);
  return i->getOpcode() == llvm::Instruction::FNeg ||
         (intrinsic && intrinsic->getIntrinsicID() == llvm::Intrinsic::fabs);
}

/// Whether `changeSignBit` accepts a value of this type. It does not accept an
/// `fp128`, because one PTX integer instruction changes at most 64 bits.
static bool isSupportedSignBitType(llvm::Type *type) {
  if (type->isScalableTy())
    return false;
  llvm::Type *scalar = type->getScalarType();
  return scalar->isHalfTy() || scalar->isBFloatTy() || scalar->isFloatTy() ||
         scalar->isDoubleTy();
}

/// Whether the result of `user` can hold the bits of a NaN operand.
static bool forwardsNanBits(const llvm::Instruction *user) {
  return isNegOrAbs(user) ||
         isa<llvm::PHINode, llvm::SelectInst, llvm::FPExtInst,
             llvm::FPTruncInst, llvm::InsertElementInst,
             llvm::ExtractElementInst, llvm::ShuffleVectorInst>(user);
}

/// `-x`, or the absolute value of `x`, as one integer instruction on the bits
/// of `x`. It is inline assembly because NVPTX turns an LLVM `xor` of the sign
/// bit back into `neg.f32`.
static llvm::Value *changeSignBit(llvm::IRBuilder<> &b, llvm::Value *x,
                                  bool isAbs) {
  llvm::Type *type = x->getType();
  unsigned laneBits = type->getScalarSizeInBits();
  unsigned bits = type->getPrimitiveSizeInBits();
  // Two 16-bit lanes share one 32-bit register. Other vectors go lane by lane.
  if (auto *vector = dyn_cast<llvm::FixedVectorType>(type);
      vector && (laneBits != 16 || bits != 32)) {
    llvm::Value *result = llvm::PoisonValue::get(type);
    for (unsigned lane = 0; lane < vector->getNumElements(); ++lane)
      result = b.CreateInsertElement(
          result, changeSignBit(b, b.CreateExtractElement(x, lane), isAbs),
          lane);
    return result;
  }
  assert(bits == 16 || bits == 32 || bits == 64);
  llvm::APInt mask =
      llvm::APInt::getSplat(bits, llvm::APInt::getSignMask(laneBits));
  if (isAbs)
    mask.flipAllBits();
  std::string text =
      llvm::formatv("{0}.b{1} $0, $1, {2:x};", isAbs ? "and" : "xor", bits,
                    mask.getZExtValue());
  StringRef constraints = bits == 16 ? "=h,h" : bits == 32 ? "=r,r" : "=l,l";
  llvm::Type *integer = b.getIntNTy(bits);
  llvm::CallInst *call = b.CreateCall(
      llvm::InlineAsm::get(llvm::FunctionType::get(integer, {integer}, false),
                           text, constraints, /*hasSideEffects=*/false),
      {b.CreateBitCast(x, integer)});
  call->setDoesNotAccessMemory();
  call->setDoesNotThrow();
  call->addFnAttr(llvm::Attribute::WillReturn);
  return b.CreateBitCast(call, type);
}

/// Makes `-x` and `abs(x)` of a NaN keep its bits except the sign, as on the
/// CPU. The PTX instructions `neg.f32` and `abs.f32` can give any NaN. This
/// changes only an operation whose NaN bits the program can read, such as one
/// that it stores. An operation that only arithmetic uses stays, because
/// `ptxas` folds it into that arithmetic.
static void keepNanBitsInNegAndAbs(llvm::Module &module) {
  for (llvm::Function &f : module) {
    llvm::SetVector<llvm::Instruction *> reached;
    for (llvm::Instruction &i : llvm::instructions(f))
      if (isNegOrAbs(&i) && !i.hasNoNaNs() &&
          isSupportedSignBitType(i.getType()))
        reached.insert(&i);
    llvm::SmallVector<llvm::Instruction *> candidates(reached.begin(),
                                                      reached.end());
    // Follow each result to its uses. `sources` is the way back.
    llvm::DenseMap<llvm::Instruction *, llvm::SmallVector<llvm::Instruction *>>
        sources;
    llvm::SetVector<llvm::Instruction *> observed;
    for (size_t n = 0; n < reached.size(); ++n) {
      llvm::Instruction *i = reached[n];
      for (llvm::User *u : i->users()) {
        auto *user = cast<llvm::Instruction>(u);
        if (ignoresNanBits(user))
          continue;
        if (!forwardsNanBits(user)) {
          observed.insert(i);
          continue;
        }
        sources[user].push_back(i);
        reached.insert(user);
      }
    }
    for (size_t n = 0; n < observed.size(); ++n)
      for (llvm::Instruction *source : sources.lookup(observed[n]))
        observed.insert(source);
    for (llvm::Instruction *i : candidates) {
      if (!observed.contains(i))
        continue;
      llvm::IRBuilder<> b(i);
      i->replaceAllUsesWith(changeSignBit(
          b, i->getOperand(0), i->getOpcode() != llvm::Instruction::FNeg));
      i->eraseFromParent();
    }
  }
}

/// Lowers a copy of `gpuModule` to the NVVM dialect, up to the step before
/// `gpu-module-to-binary`. `waiting` gets the kernels that wait for the kernels
/// before them. Returns null on failure, with `error` naming the stage.
static OwningOpRef<ModuleOp> lowerGpuModuleToNvvm(gpu::GPUModuleOp gpuModule,
                                                  llvm::StringSet<> &waiting,
                                                  std::string &error) {
  MLIRContext *context = gpuModule.getContext();
  OwningOpRef<ModuleOp> device = deviceModuleCopy(gpuModule);

  // A PTX name holds only letters, digits and `_`. A callee such as
  // `f32::from_bits` keeps its name on the host, so only this copy is renamed:
  // each other character becomes `_` and its two hex digits.
  {
    auto copy = cast<gpu::GPUModuleOp>(device->getBody()->front());
    SymbolTable table(copy);
    auto ptxChar = [](char c) { return llvm::isAlnum(c) || c == '_'; };
    SmallVector<func::FuncOp> funcs(copy.getOps<func::FuncOp>());
    for (func::FuncOp f : funcs) {
      StringRef name = f.getSymName();
      if (llvm::all_of(name, ptxChar))
        continue;
      std::string fixed;
      for (char c : name) {
        if (ptxChar(c))
          fixed += c;
        else
          fixed += "_" + llvm::utohexstr((unsigned char)c, /*LowerCase=*/true,
                                         /*Width=*/2);
      }
      while (table.lookup(fixed))
        fixed += "_";
      if (failed(SymbolTable::replaceAllSymbolUses(
              f, StringAttr::get(context, fixed), copy))) {
        error = "renaming " + name.str() + " for PTX";
        return {};
      }
      table.setSymbolName(f, fixed);
    }
  }

  PassManager pm(context, ModuleOp::getOperationName());

  GpuNVVMAttachTargetOptions attach;
  attach.chip = deviceChip(gpuModule);
  if (gridDependenciesRequested() && chipNumber(attach.chip) >= 90)
    waiting = waitForEarlierKernels(*device);
  attach.features = ptxFeatureFor(attach.chip);
  unsigned ptx = 0;
  StringRef(attach.features).drop_front(4).getAsInteger(10, ptx);
  if (auto least = gpuModule->getAttrOfType<IntegerAttr>(minPtxAttr))
    if (ptx < least.getInt())
      attach.features = "+ptx" + std::to_string(least.getInt());
  std::string libdevice = deviceLibdevice();
  if (!libdevice.empty())
    attach.linkLibs.push_back(libdevice);
  pm.addPass(createGpuNVVMAttachTarget(attach));

  // A kernel body can arrive as `scf.for` rather than raw CFG, and a function
  // the kernel calls can hold an `affine.for`. The NVVM conversion has no
  // patterns for either, so they lower to `cf` first or survive as unlowerable
  // ops that fail the whole compile.
  pm.nest<gpu::GPUModuleOp>().addPass(createLowerAffinePass());
  pm.nest<gpu::GPUModuleOp>().addPass(createSCFToControlFlowPass());
  pm.nest<gpu::GPUModuleOp>().addPass(createConvertNVGPUToNVVMPass());
  pm.nest<gpu::GPUModuleOp>().addPass(createConvertGpuOpsToNVVMOps());
  pm.addPass(createArithToLLVMConversionPass());
  pm.addPass(createConvertMathToLLVMPass());
  // Slice ops from the flat path (`dot`, row axpy) arrive as `vector.*`;
  // lowered to LLVM vectors, NVPTX renders their loads as v4 (128-bit) --
  // the whole point of admitting the dialect.
  pm.addPass(createConvertVectorToLLVMPass());
  pm.addPass(createGpuToLLVMConversionPass());
  pm.addPass(createReconcileUnrealizedCastsPass());
  // The host runs this pass after the device code is written, so the
  // lifetime markers of a kernel's stack slots need it here.
  pm.addPass(createLifetimeMarkersOnAllocasPass());

  // A square root must give the same bits as on the CPU. The NVVM conversion
  // turns `math.sqrt` into libdevice's `__nv_sqrtf`, which picks
  // `sqrt.approx.f32`, and `1.0 / sqrt.approx` then becomes `rsqrt.approx.f32`.
  // The intrinsic `llvm.nvvm.sqrt.rn.f` is `sqrt.rn.f32`, which is correctly
  // rounded, and the conversion leaves a call to it as it is.
  {
    SmallVector<Operation *> roots;
    device->walk([&](Operation *op) {
      if (isa<math::SqrtOp, math::RsqrtOp>(op) &&
          (op->getOperand(0).getType().isF32() ||
           op->getOperand(0).getType().isF64()))
        roots.push_back(op);
    });
    for (Operation *op : roots) {
      OpBuilder b(op);
      Value x = op->getOperand(0);
      StringRef intrinsic =
          x.getType().isF32() ? "llvm.nvvm.sqrt.rn.f" : "llvm.nvvm.sqrt.rn.d";
      Value root = b.create<LLVM::CallIntrinsicOp>(op->getLoc(), x.getType(),
                                                   b.getStringAttr(intrinsic),
                                                   ValueRange{x})
                       .getResult(0);
      if (isa<math::RsqrtOp>(op)) {
        Value one = b.create<arith::ConstantOp>(
            op->getLoc(), b.getFloatAttr(getElementTypeOrSelf(x), 1.0));
        root = b.create<arith::DivFOp>(op->getLoc(), one, root);
      }
      op->getResult(0).replaceAllUsesWith(root);
      op->erase();
    }
  }

  // `fast_tanh` is a `math.tanh` with the fast-math flag `afn`, which allows an
  // approximate result. A `math.tanh` without `afn`, such as one a program
  // writes in an `mlir!` block, stays exact. On `sm_75` and newer, an `f32`
  // one with `afn` becomes the single instruction `tanh.approx.f32`, which
  // NVPTX selects for `llvm.tanh` with `afn`. An older chip has no such
  // instruction, so it keeps libdevice's `__nv_tanhf`. NVPTX cannot select
  // `llvm.tanh` without `afn` or for a type other than `f32`.
  if (chipNumber(attach.chip) >= 75) {
    SmallVector<math::TanhOp> tanhs;
    device->walk([&](math::TanhOp op) {
      if (op.getOperand().getType().isF32() &&
          arith::bitEnumContainsAll(op.getFastmath(),
                                    arith::FastMathFlags::afn))
        tanhs.push_back(op);
    });
    for (math::TanhOp op : tanhs) {
      OpBuilder b(op);
      Value approx = b.create<LLVM::TanhOp>(
          op.getLoc(), op.getOperand(),
          LLVM::FastmathFlagsAttr::get(context, LLVM::FastmathFlags::afn));
      op.getResult().replaceAllUsesWith(approx);
      op.erase();
    }
  }

  // The NVVM conversion turns `math.absf` into libdevice's `__nv_fabsf`, and
  // converts an `f16` to `f32` and back for it. Both can change the bits of a
  // NaN. The conversion leaves a call to `llvm.fabs` as it is.
  {
    SmallVector<math::AbsFOp> absolutes;
    device->walk([&](math::AbsFOp op) {
      Type element = getElementTypeOrSelf(op.getType());
      if (LLVM::isCompatibleType(op.getType()) &&
          (element.isF16() || element.isBF16() || element.isF32() ||
           element.isF64()))
        absolutes.push_back(op);
    });
    for (math::AbsFOp op : absolutes) {
      OpBuilder b(op);
      auto fabs = b.create<LLVM::CallIntrinsicOp>(
          op.getLoc(), op.getType(), b.getStringAttr("llvm.fabs"),
          ValueRange{op.getOperand()},
          LLVM::FastmathFlagsAttr::get(
              context,
              arith::convertArithFastMathFlagsToLLVM(op.getFastmath())));
      op.getResult().replaceAllUsesWith(fabs.getResult(0));
      op.erase();
    }
  }

  if (failed(pm.run(*device))) {
    error = "the NVPTX pipeline failed";
    return {};
  }
  if (failed(markKernelBuffers(gpuModule, *device, waiting, error)))
    return {};
  // The conversion gives each function a C wrapper, `_mlir_ciface_<name>`. The
  // host cannot call a device function, and a wrapper is public, so it would
  // keep its callee in the PTX after the kernels inline that callee.
  {
    SmallVector<LLVM::LLVMFuncOp> wrappers;
    device->walk([&](LLVM::LLVMFuncOp f) {
      if (f.getSymName().starts_with("_mlir_ciface_"))
        wrappers.push_back(f);
    });
    for (LLVM::LLVMFuncOp f : wrappers)
      f.erase();
  }
  // Dynamic shared memory must be `.extern .shared .b8 name[]` in the PTX. The
  // NVVM conversion makes its global internal, and LLVM then turns it into a
  // one-byte `.shared` variable of the kernel. The caller sets its alignment
  // (`alignDynamicShared`).
  device->walk([&](LLVM::GlobalOp g) {
    if (g.getSymName().starts_with("__dynamic_shmem__"))
      g.setLinkage(LLVM::Linkage::External);
  });
  if (!weakRelaxedAtomics(gpuModule))
    orderRelaxedReads(*device);
  fenceOrderedReadModifyWrites(*device);
  return device;
}

/// The alignment of dynamic shared memory for the kernels in `kernels`: the
/// largest of the tensors in it, so that each one's offset keeps its own.
static void alignDynamicShared(ModuleOp device,
                               ArrayRef<gpu::GPUFuncOp> kernels) {
  uint64_t align = 16;
  for (gpu::GPUFuncOp f : kernels)
    if (auto a = f->getAttrOfType<IntegerAttr>("vx.dynamic_shared_align"))
      align = std::max<uint64_t>(align, a.getInt());
  if (align <= 16)
    return;
  device.walk([&](LLVM::GlobalOp g) {
    if (g.getSymName().starts_with("__dynamic_shmem__"))
      g.setAlignment(align);
  });
}

/// The PTX of the one `gpu.module` in `device`, which `lowerGpuModuleToNvvm`
/// made. Returns the empty string on failure, with `error` naming the stage.
static std::string serializeNvptxModule(ModuleOp device, std::string &error) {
  // What `gpu-module-to-binary` does, with a step of our own on the optimized
  // LLVM IR. "Assembly" stops at PTX text. A cubin or a fatbin would need
  // `ptxas`, which is a toolkit the compile host is not required to have.
  std::optional<SymbolTable> symbols;
  gpu::TargetOptions binary(
      /*toolkitPath=*/{}, /*librariesToLink=*/{}, /*cmdOptions=*/{},
      /*elfSection=*/{}, gpu::CompilationTarget::Assembly,
      [&]() -> SymbolTable * {
        if (!symbols)
          symbols.emplace(device);
        return &*symbols;
      },
      /*initialLlvmIRCallback=*/{}, unrollShortLoops,
      [](llvm::Module &module) {
        moveDisjointConstantsOut(module);
        keepNanBitsInNegAndAbs(module);
      });
  if (failed(gpu::transformGpuModulesToBinaries(device, nullptr, binary))) {
    error = "the NVPTX pipeline failed";
    return {};
  }

  // `gpu-module-to-binary` replaces the module with a `gpu.binary` holding one
  // object per target. One target was attached, so one object is expected; more
  // than one would mean the attach pass grew a second and the caller's
  // one-image-per-module assumption needs revisiting rather than papering over.
  std::string image;
  unsigned objects = 0;
  device.walk([&](gpu::BinaryOp bin) {
    for (Attribute attr : bin.getObjects()) {
      auto object = dyn_cast<gpu::ObjectAttr>(attr);
      if (!object)
        continue;
      ++objects;
      image = object.getObject().getValue().str();
    }
  });

  if (objects == 0) {
    error = "the pipeline ran but produced no device object";
    return {};
  }
  if (objects > 1) {
    error = "the pipeline produced " + std::to_string(objects) +
            " device objects for one target";
    return {};
  }
  // PTX is text, so a NUL means the serializer stopped producing assembly. It
  // is still worth saying rather than shipping: `format=ptx` promises a
  // NUL-terminated entry, and an image that broke that promise would truncate
  // its own payload.
  if (image.find('\0') != std::string::npos) {
    error = "the device image is not text (it contains a NUL)";
    return {};
  }
  return image;
}

static SmallVector<gpu::GPUFuncOp> kernelsOf(gpu::GPUModuleOp gpuModule) {
  return llvm::to_vector(gpuModule.getOps<gpu::GPUFuncOp>());
}

/// One PTX image that holds every kernel of `gpuModule`, for `--emit-ptx`.
static DeviceImage deviceImageOf(gpu::GPUModuleOp gpuModule,
                                 std::string &error) {
  llvm::StringSet<> waiting;
  OwningOpRef<ModuleOp> device =
      lowerGpuModuleToNvvm(gpuModule, waiting, error);
  if (!device)
    return {};
  alignDynamicShared(*device, kernelsOf(gpuModule));
  std::string image = serializeNvptxModule(*device, error);
  if (image.empty())
    return {};
  return DeviceImage{"ptx", std::move(image), {}, std::move(waiting)};
}

/// A PTX image for each kernel of `gpuModule`, by kernel name. Each image holds
/// one kernel and only the functions and globals that it uses. A program with
/// N kernels then carries N small images, not N copies of one large image.
/// Returns an empty map on failure, with `error` naming the stage.
static llvm::StringMap<DeviceImage> nvptxImagesOf(gpu::GPUModuleOp gpuModule,
                                                  std::string &error) {
  SmallVector<gpu::GPUFuncOp> kernels = kernelsOf(gpuModule);
  llvm::StringSet<> waiting;
  OwningOpRef<ModuleOp> device =
      lowerGpuModuleToNvvm(gpuModule, waiting, error);
  if (!device)
    return {};
  llvm::StringMap<DeviceImage> images;
  auto ownWaits = [&](StringRef kernel) {
    llvm::StringSet<> waits;
    if (waiting.contains(kernel))
      waits.insert(kernel);
    return waits;
  };
  // One kernel: the whole module is already its own image.
  if (kernels.size() <= 1) {
    alignDynamicShared(*device, kernels);
    std::string image = serializeNvptxModule(*device, error);
    if (image.empty())
      return {};
    for (gpu::GPUFuncOp k : kernels)
      images[k.getName()] =
          DeviceImage{"ptx", image, {}, ownWaits(k.getName())};
    return images;
  }

  auto lowered = cast<gpu::GPUModuleOp>(device->getBody()->front());
  SymbolTable symbols(lowered);
  // libdevice's functions arrive as declarations, and the serializer links
  // libdevice only to define them. A kernel that calls none of them skips
  // that link.
  auto needsLink = [](Operation *op) {
    auto f = dyn_cast<LLVM::LLVMFuncOp>(op);
    return f && f.isExternal() && !f.getSymName().starts_with("llvm.") &&
           f.getSymName() != "vprintf";
  };
  // Walk every kernel before serializing any image, so that a refusal
  // costs no serializer work.
  SmallVector<llvm::SmallPtrSet<Operation *, 16>> keptOf;
  // A mutable global outside shared memory lives once per device image. Two
  // kernels in two images would each write their own copy, so they cannot
  // share one.
  llvm::DenseMap<Operation *, StringRef> mutableGlobalUser;
  for (gpu::GPUFuncOp kernel : kernels) {
    Operation *root = symbols.lookup(kernel.getName());
    if (!root) {
      error = "the NVPTX pipeline lost the kernel " + kernel.getName().str();
      return {};
    }
    // The kernel and every symbol that it uses, directly or through another.
    llvm::SmallPtrSet<Operation *, 16> &kept = keptOf.emplace_back();
    kept.insert(root);
    SmallVector<Operation *> work{root};
    while (!work.empty()) {
      Operation *op = work.pop_back_val();
      std::optional<SymbolTable::UseRange> uses =
          SymbolTable::getSymbolUses(op);
      if (!uses) {
        error = "cannot split device images: cannot walk symbol uses of " +
                op->getName().getStringRef().str();
        return {};
      }
      for (const SymbolTable::SymbolUse &use : *uses) {
        Operation *used =
            symbols.lookup(use.getSymbolRef().getRootReference().getValue());
        if (used && kept.insert(used).second)
          work.push_back(used);
      }
    }
    for (auto g : lowered.getOps<LLVM::GlobalOp>()) {
      if (g.getConstant() || g.getAddrSpace() == 3 || !kept.contains(g))
        continue;
      auto [it, first] = mutableGlobalUser.try_emplace(g, kernel.getName());
      if (!first) {
        error = "cannot split device images: the kernels " + it->second.str() +
                " and " + kernel.getName().str() +
                " share the mutable global " + g.getSymName().str();
        return {};
      }
    }
  }

  for (auto [kernel, kept] : llvm::zip_equal(kernels, keptOf)) {
    OwningOpRef<ModuleOp> own = ModuleOp::create(lowered.getLoc());
    auto ownModule = cast<gpu::GPUModuleOp>(lowered->cloneWithoutRegions());
    own->getBody()->push_back(ownModule);
    ownModule.getBodyRegion().emplaceBlock();
    ArrayAttr linked = ownModule.getTargetsAttr();
    if (linked && llvm::none_of(kept, needsLink)) {
      SmallVector<Attribute> targets;
      for (Attribute a : linked) {
        auto t = dyn_cast<NVVM::NVVMTargetAttr>(a);
        targets.push_back(t ? NVVM::NVVMTargetAttr::get(
                                  t.getContext(), t.getO(), t.getTriple(),
                                  t.getChip(), t.getFeatures(), t.getFlags(),
                                  nullptr, t.getVerifyTarget())
                            : a);
      }
      ownModule.setTargetsAttr(ArrayAttr::get(ownModule.getContext(), targets));
    }
    // In the order of the lowered module, so that each compile gives the same
    // bytes.
    OpBuilder b = OpBuilder::atBlockEnd(ownModule.getBody());
    for (Operation &op : lowered.getBody()->getOperations())
      if (kept.contains(&op) || !isa<SymbolOpInterface>(op))
        b.clone(op);
    alignDynamicShared(*own, {kernel});

    std::string image = serializeNvptxModule(*own, error);
    if (image.empty())
      return {};
    images[kernel.getName()] =
        DeviceImage{"ptx", std::move(image), {}, ownWaits(kernel.getName())};
  }
  return images;
}

/// The SPIR-V target, registered once per process.
///
/// Nothing registers a target for us: `llc` makes these same calls for itself.
/// They exist only when the linked LLVM was built with the SPIR-V target, which
/// is not every LLVM -- the one `scripts/provision/build_llvm.sh` builds has
/// it, and a distribution's package may not -- so `build.rs` defines
/// `VX_LLVM_HAS_SPIRV_TARGET` only when `llvm-config --targets-built` lists it.
/// Without the target there is nothing to register, and `spirvTargetRefusal`
/// says so instead of writing an image.
static void registerSpirvTarget() {
#ifdef VX_LLVM_HAS_SPIRV_TARGET
  static const bool registered = [] {
    LLVMInitializeSPIRVTargetInfo();
    LLVMInitializeSPIRVTarget();
    LLVMInitializeSPIRVTargetMC();
    LLVMInitializeSPIRVAsmPrinter();
    return true;
  }();
  (void)registered;
#endif
}

/// The one place that answers whether this LLVM can make a SPIR-V image.
///
/// Asked before a kernel is copied into a device module, so that a build
/// without the target keeps every region on the host as it did before the
/// pipeline existed, and asked again by the serializer below.
static std::optional<std::string> spirvTargetRefusal() {
  static const std::optional<std::string> refusal = []() {
    registerSpirvTarget();
    std::string lookupError;
    if (llvm::TargetRegistry::lookupTarget(
            llvm::Triple("spirv64-unknown-unknown"), lookupError))
      return std::optional<std::string>();
#ifdef VX_LLVM_HAS_SPIRV_TARGET
    return std::optional<std::string>("the linked LLVM has no SPIR-V target: " +
                                      lookupError);
#else
    return std::optional<std::string>(
        "the LLVM this compiler is linked against was built without the SPIR-V "
        "target");
#endif
  }();
  return refusal;
}

#if LLVM_VERSION_MAJOR < 23
/// The SPIR-V backend of LLVM 22 keeps the ids of its blocks in a static map,
/// by the address of the `MachineFunction` and the number of the block, and
/// does not clear the map for the next module (llvm/llvm-project#160613). A
/// later kernel whose `MachineFunction` gets the address of a freed one then
/// takes the old ids, and its image defines an id twice. This pass manager
/// keeps every `MachineFunction`: it drops the pass that frees them, and
/// `serializeSpirv` never deletes it. LLVM 23 has the fix.
class KeepMachineFunctions final : public llvm::legacy::PassManager {
public:
  void add(llvm::Pass *pass) override {
    if (pass->getPassName() == "Free MachineFunction") {
      delete pass;
      droppedTheFree = true;
      return;
    }
    llvm::legacy::PassManager::add(pass);
  }
  bool droppedTheFree = false;
};
#endif

/// Write an LLVM module out as a SPIR-V object, in this process.
///
/// This is what `llc -mtriple=spirv64-unknown-unknown -filetype=obj` does,
/// with the target machine asked for directly instead of through a command
/// line: the same backend, from the LLVM this compiler is already linked
/// against, so producing an image needs no external tool.
static LogicalResult serializeSpirv(std::unique_ptr<llvm::Module> module,
                                    std::string &image, std::string &error) {
  if (auto refusal = spirvTargetRefusal()) {
    error = *refusal;
    return failure();
  }

  const llvm::Triple triple("spirv64-unknown-unknown");
  std::string lookupError;
  const llvm::Target *target =
      llvm::TargetRegistry::lookupTarget(triple, lookupError);
  if (!target) {
    error = "the linked LLVM has no SPIR-V target: " + lookupError;
    return failure();
  }

  // No optimization: loop strength reduction wrote `x % 8` as a zero
  // extension of an `i3`, and the backend masks that with 255 (see
  // `narrowIntegerRefusals`). The driver optimizes the SPIR-V itself.
  llvm::TargetOptions options;
  std::unique_ptr<llvm::TargetMachine> machine(target->createTargetMachine(
      triple, /*CPU=*/"", /*Features=*/"", options, std::nullopt, std::nullopt,
      llvm::CodeGenOptLevel::None));
  if (!machine) {
    error = "the SPIR-V target machine could not be created";
    return failure();
  }

  module->setTargetTriple(triple);
  module->setDataLayout(machine->createDataLayout());

  llvm::SmallVector<char, 0> buffer;
  llvm::raw_svector_ostream stream(buffer);
#if LLVM_VERSION_MAJOR < 23
  // Never deleted: see `KeepMachineFunctions`.
  auto *keep = new KeepMachineFunctions();
  llvm::legacy::PassManager &codegen = *keep;
#else
  llvm::legacy::PassManager codegen;
#endif
  if (machine->addPassesToEmitFile(codegen, stream, nullptr,
                                   llvm::CodeGenFileType::ObjectFile)) {
    error = "the SPIR-V target cannot write an object file";
    return failure();
  }
#if LLVM_VERSION_MAJOR < 23
  if (!keep->droppedTheFree)
    llvm::report_fatal_error(
        "the SPIR-V pipeline has no pass named `Free MachineFunction`");
#endif
  // `legacy::PassManager::run` answers whether a pass *changed* the module,
  // not whether one failed (`llvm/IR/LegacyPassManager.h`), and code generation
  // only reads it. A module the SPIR-V backend cannot encode stops the process
  // through `report_fatal_error`, which no return value here can report. What
  // this function can report is a stage that returned: every one of them ends
  // in an empty image and an `error`, and the caller turns that into a warning
  // and a host run.
  (void)codegen.run(*module);
  if (buffer.empty()) {
    error = "the SPIR-V backend produced an empty image";
    return failure();
  }
  image.assign(buffer.begin(), buffer.end());
  return success();
}

/// Rewrites each `down` and `up` shuffle as a shuffle that names its lane. A
/// lane past the end of the subgroup gets its own value, as on NVIDIA. pocl
/// has no `sub_group_shuffle_down`, so the pocl test can then run the kernel.
static void shuffleDownAndUpByIndex(gpu::GPUModuleOp gpuModule) {
  SmallVector<gpu::ShuffleOp> shuffles;
  gpuModule.walk([&](gpu::ShuffleOp s) {
    if (s.getMode() == gpu::ShuffleMode::DOWN ||
        s.getMode() == gpu::ShuffleMode::UP)
      shuffles.push_back(s);
  });
  for (gpu::ShuffleOp s : shuffles) {
    OpBuilder b(s);
    Location loc = s.getLoc();
    Type i32 = b.getI32Type();
    Value lane = arith::IndexCastOp::create(
        b, loc, i32, gpu::LaneIdOp::create(b, loc, /*upperBound=*/nullptr));
    Value other, valid;
    if (s.getMode() == gpu::ShuffleMode::DOWN) {
      other = arith::AddIOp::create(b, loc, lane, s.getOffset());
      valid = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::ult, other,
                                    s.getWidth());
    } else {
      other = arith::SubIOp::create(b, loc, lane, s.getOffset());
      valid = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::uge, lane,
                                    s.getOffset());
    }
    Value from = arith::SelectOp::create(b, loc, valid, other, lane);
    auto byIndex = gpu::ShuffleOp::create(b, loc, s.getValue(), from,
                                          s.getWidth(), gpu::ShuffleMode::IDX);
    s.getShuffleResult().replaceAllUsesWith(byIndex.getShuffleResult());
    s.getValid().replaceAllUsesWith(valid);
    s.erase();
  }
}

/// Arithmetic on bf16 in f32, rounded to bf16 after each operation, as the CPU
/// does. SPIR-V has a bf16 type only through an extension that not every driver
/// has. An operation that this cannot rewrite keeps its bf16, and
/// `bf16Refusals` then leaves its kernel out of the image.
static void computeBf16InF32(gpu::GPUModuleOp gpuModule) {
  MLIRContext *context = gpuModule.getContext();
  TypeConverter converter;
  arith::populateEmulateUnsupportedFloatsConversions(
      converter, {BFloat16Type::get(context)}, Float32Type::get(context));
  RewritePatternSet patterns(context);
  arith::populateEmulateUnsupportedFloatsPatterns(patterns, converter);
  ConversionTarget target(*context);
  arith::populateEmulateUnsupportedFloatsLegality(target, converter);
  (void)applyPartialConversion(gpuModule, target, std::move(patterns));
  expandBf16Conversions(gpuModule);
}

/// Whether `type` is bf16, or holds bf16.
static bool holdsBf16(llvm::Type *type) {
  if (type->isBFloatTy())
    return true;
  return llvm::any_of(type->subtypes(), holdsBf16);
}

/// Load, store, select and carry bf16 as i16, which holds the same two bytes.
/// The `bitcast` that a conversion makes of a bf16 value then meets a `bitcast`
/// that undoes it, and the two fold away.
static void storeBf16AsI16(llvm::Module &module) {
  auto asI16 = [&](llvm::Type *type) -> llvm::Type * {
    if (!type->getScalarType()->isBFloatTy())
      return nullptr;
    llvm::Type *i16 = llvm::Type::getInt16Ty(module.getContext());
    if (auto *vector = dyn_cast<llvm::VectorType>(type))
      return llvm::VectorType::get(i16, vector->getElementCount());
    return i16;
  };
  SmallVector<llvm::Instruction *> work;
  for (llvm::Function &f : module)
    for (llvm::Instruction &inst : llvm::instructions(f))
      if (isa<llvm::LoadInst, llvm::StoreInst, llvm::GetElementPtrInst,
              llvm::PHINode, llvm::SelectInst>(inst))
        work.push_back(&inst);
  SmallVector<llvm::Instruction *> replaced;
  for (llvm::Instruction *inst : work) {
    if (auto *load = dyn_cast<llvm::LoadInst>(inst)) {
      if (llvm::Type *word = asI16(load->getType())) {
        llvm::IRBuilder<> b(load);
        llvm::Value *bits =
            b.CreateAlignedLoad(word, load->getPointerOperand(),
                                load->getAlign(), load->isVolatile());
        load->replaceAllUsesWith(b.CreateBitCast(bits, load->getType()));
        replaced.push_back(load);
      }
    } else if (auto *store = dyn_cast<llvm::StoreInst>(inst)) {
      llvm::Value *value = store->getValueOperand();
      if (llvm::Type *word = asI16(value->getType())) {
        llvm::IRBuilder<> b(store);
        store->setOperand(0, b.CreateBitCast(value, word));
      }
    } else if (auto *gep = dyn_cast<llvm::GetElementPtrInst>(inst)) {
      llvm::Type *word = asI16(gep->getSourceElementType());
      if (word && gep->getNumIndices() == 1) {
        gep->setSourceElementType(word);
        gep->setResultElementType(word);
      }
    } else if (auto *phi = dyn_cast<llvm::PHINode>(inst)) {
      if (llvm::Type *word = asI16(phi->getType())) {
        auto *bits = llvm::PHINode::Create(word, phi->getNumIncomingValues(),
                                           "", phi->getIterator());
        for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i) {
          llvm::IRBuilder<> b(phi->getIncomingBlock(i)->getTerminator());
          bits->addIncoming(b.CreateBitCast(phi->getIncomingValue(i), word),
                            phi->getIncomingBlock(i));
        }
        llvm::IRBuilder<> b(phi->getParent(),
                            phi->getParent()->getFirstInsertionPt());
        phi->replaceAllUsesWith(b.CreateBitCast(bits, phi->getType()));
        replaced.push_back(phi);
      }
    } else if (auto *select = dyn_cast<llvm::SelectInst>(inst)) {
      if (llvm::Type *word = asI16(select->getType())) {
        llvm::IRBuilder<> b(select);
        llvm::Value *bits =
            b.CreateSelect(select->getCondition(),
                           b.CreateBitCast(select->getTrueValue(), word),
                           b.CreateBitCast(select->getFalseValue(), word));
        select->replaceAllUsesWith(b.CreateBitCast(bits, select->getType()));
        replaced.push_back(select);
      }
    }
  }
  for (llvm::Instruction *inst : replaced)
    inst->eraseFromParent();
  for (bool changed = true; changed;) {
    changed = false;
    for (llvm::Function &f : module) {
      for (llvm::Instruction &inst :
           llvm::make_early_inc_range(llvm::instructions(f))) {
        auto *cast = dyn_cast<llvm::BitCastInst>(&inst);
        if (!cast)
          continue;
        auto *inner = dyn_cast<llvm::BitCastInst>(cast->getOperand(0));
        if (inner && inner->getOperand(0)->getType() == cast->getType()) {
          cast->replaceAllUsesWith(inner->getOperand(0));
          cast->eraseFromParent();
          changed = true;
        } else if (cast->use_empty()) {
          cast->eraseFromParent();
          changed = true;
        }
      }
    }
  }
}

/// The kernels that still use a bf16 value, in themselves or in a function
/// they call, after `storeBf16AsI16`. LLVM's SPIR-V backend stops the process
/// on a bf16 type, so these kernels have to be left out first.
static SmallVector<SpirvKernelRefusal> bf16Refusals(llvm::Module &module) {
  llvm::DenseSet<const llvm::Function *> usesBf16;
  for (llvm::Function &f : module) {
    bool uses = llvm::any_of(
        f.args(), [](llvm::Argument &a) { return holdsBf16(a.getType()); });
    for (llvm::Instruction &inst : llvm::instructions(f)) {
      uses = uses || holdsBf16(inst.getType()) ||
             llvm::any_of(inst.operands(),
                          [](llvm::Use &u) { return holdsBf16(u->getType()); });
      if (auto *gep = dyn_cast<llvm::GetElementPtrInst>(&inst))
        uses = uses || holdsBf16(gep->getSourceElementType());
      if (auto *slot = dyn_cast<llvm::AllocaInst>(&inst))
        uses = uses || holdsBf16(slot->getAllocatedType());
    }
    if (uses)
      usesBf16.insert(&f);
  }
  // A caller of a function that uses bf16 uses it too.
  for (bool changed = true; changed;) {
    changed = false;
    for (llvm::Function &f : module) {
      if (usesBf16.contains(&f))
        continue;
      for (llvm::Instruction &inst : llvm::instructions(f)) {
        auto *call = dyn_cast<llvm::CallBase>(&inst);
        if (call && usesBf16.contains(call->getCalledFunction())) {
          usesBf16.insert(&f);
          changed = true;
          break;
        }
      }
    }
  }
  SmallVector<SpirvKernelRefusal> refused;
  for (llvm::Function &f : module)
    if (f.getCallingConv() == llvm::CallingConv::SPIR_KERNEL &&
        usesBf16.contains(&f))
      refused.push_back({f.getName().str(),
                         "it uses a `bf16` value in a way that a SPIR-V image "
                         "cannot hold yet"});
  return refused;
}

/// Make each atomic load and store of `module` a read-modify-write. LLVM's
/// SPIR-V backend writes an atomic load or store as a plain `OpLoad` or
/// `OpStore`, which is neither atomic nor ordered, so a spin on a flag could
/// read a value that a register holds. A load becomes an `atomicrmw or` with 0,
/// and a store an `atomicrmw xchg` whose old value nothing reads. Both keep the
/// ordering and the scope.
static void atomicLoadsAndStoresAsReadModifyWrite(llvm::Module &module) {
  SmallVector<llvm::Instruction *> atomics;
  for (llvm::Function &f : module)
    for (llvm::Instruction &i : llvm::instructions(f))
      if (i.isAtomic() && isa<llvm::LoadInst, llvm::StoreInst>(i))
        atomics.push_back(&i);
  const llvm::DataLayout &layout = module.getDataLayout();
  for (llvm::Instruction *i : atomics) {
    llvm::IRBuilder<> b(i);
    if (auto *load = dyn_cast<llvm::LoadInst>(i)) {
      llvm::Type *type = load->getType();
      llvm::Type *bits = b.getIntNTy(layout.getTypeSizeInBits(type));
      llvm::Value *old =
          b.CreateAtomicRMW(llvm::AtomicRMWInst::Or, load->getPointerOperand(),
                            llvm::ConstantInt::get(bits, 0), load->getAlign(),
                            load->getOrdering(), load->getSyncScopeID());
      load->replaceAllUsesWith(
          type == bits ? old : b.CreateBitOrPointerCast(old, type));
    } else {
      auto *store = cast<llvm::StoreInst>(i);
      llvm::Value *value = store->getValueOperand();
      llvm::Type *bits =
          b.getIntNTy(layout.getTypeSizeInBits(value->getType()));
      b.CreateAtomicRMW(llvm::AtomicRMWInst::Xchg, store->getPointerOperand(),
                        b.CreateBitOrPointerCast(value, bits),
                        store->getAlign(), store->getOrdering(),
                        store->getSyncScopeID());
    }
    i->eraseFromParent();
  }
}

/// Give each `i1` operation that LLVM's SPIR-V backend cannot write its logic
/// form. The backend writes `mul`, division, remainder and the shifts of `i1`
/// as integer instructions on `bool`, which SPIR-V does not allow, and it
/// cannot lower the min and max of `i1` at all.
static void legalizeOneBitArithmetic(llvm::Module &module) {
  SmallVector<llvm::Instruction *> replaced;
  for (llvm::Function &f : module) {
    for (llvm::Instruction &inst : llvm::instructions(f)) {
      if (!inst.getType()->isIntOrIntVectorTy(1))
        continue;
      llvm::IRBuilder<> b(&inst);
      llvm::Value *logic = nullptr;
      if (auto *op = dyn_cast<llvm::BinaryOperator>(&inst)) {
        llvm::Value *x = op->getOperand(0);
        llvm::Value *y = op->getOperand(1);
        switch (op->getOpcode()) {
        case llvm::Instruction::Mul:
          logic = b.CreateAnd(x, y);
          break;
        // Each division and shift of `i1` that is defined gives `x`: it divides
        // by `true` or shifts by 0.
        case llvm::Instruction::UDiv:
        case llvm::Instruction::SDiv:
        case llvm::Instruction::Shl:
        case llvm::Instruction::LShr:
        case llvm::Instruction::AShr:
          logic = x;
          break;
        case llvm::Instruction::URem:
        case llvm::Instruction::SRem:
          logic = llvm::Constant::getNullValue(inst.getType());
          break;
        // The backend already writes `add` and `sub` of `i1` as
        // `OpLogicalNotEqual`, which is xor.
        default:
          break;
        }
      } else if (auto *call = dyn_cast<llvm::IntrinsicInst>(&inst)) {
        // As a signed number, `true` is -1, so it is the smaller one.
        switch (call->getIntrinsicID()) {
        case llvm::Intrinsic::umax:
        case llvm::Intrinsic::smin:
          logic = b.CreateOr(call->getArgOperand(0), call->getArgOperand(1));
          break;
        case llvm::Intrinsic::umin:
        case llvm::Intrinsic::smax:
          logic = b.CreateAnd(call->getArgOperand(0), call->getArgOperand(1));
          break;
        default:
          break;
        }
      }
      if (logic) {
        inst.replaceAllUsesWith(logic);
        replaced.push_back(&inst);
      }
    }
  }
  for (llvm::Instruction *inst : replaced)
    inst->eraseFromParent();
}

/// Whether `type` is an integer of 2 to 7 bits. Vx's `i4` and `u4` are such
/// integers, and so is the storage of an `f4e2m1`.
static bool isNarrowInteger(llvm::Type *type) {
  auto *integer = dyn_cast<llvm::IntegerType>(type);
  return integer && integer->getBitWidth() > 1 && integer->getBitWidth() < 8;
}

/// Whether `type` holds an integer of 2 to 7 bits anywhere in it.
static bool holdsNarrowInteger(llvm::Type *type) {
  return isNarrowInteger(type) ||
         llvm::any_of(type->subtypes(), holdsNarrowInteger);
}

/// `type` with each integer of 2 to 7 bits in it made 8 bits wide. An
/// integer of 2 to 7 bits takes one byte of memory, so the layout of a vector
/// or an array of them does not change. Null for a struct that holds one.
static llvm::Type *inBytes(llvm::Type *type) {
  if (isNarrowInteger(type))
    return llvm::Type::getInt8Ty(type->getContext());
  if (!holdsNarrowInteger(type))
    return type;
  if (auto *vector = dyn_cast<llvm::VectorType>(type))
    return llvm::VectorType::get(inBytes(vector->getElementType()),
                                 vector->getElementCount());
  if (auto *array = dyn_cast<llvm::ArrayType>(type))
    if (llvm::Type *element = inBytes(array->getElementType()))
      return llvm::ArrayType::get(element, array->getNumElements());
  return nullptr;
}

/// Whether `inst` takes, gives or addresses an integer of 2 to 7 bits.
static bool usesNarrowInteger(llvm::Instruction &inst) {
  if (holdsNarrowInteger(inst.getType()) ||
      llvm::any_of(inst.operands(), [](llvm::Use &use) {
        return holdsNarrowInteger(use->getType());
      }))
    return true;
  if (auto *gep = dyn_cast<llvm::GetElementPtrInst>(&inst))
    return holdsNarrowInteger(gep->getSourceElementType());
  if (auto *slot = dyn_cast<llvm::AllocaInst>(&inst))
    return holdsNarrowInteger(slot->getAllocatedType());
  return false;
}

/// Whether `computeInBytes` can rewrite each use of an integer of 2 to 7
/// bits in `f`. A function that passes one to a call, or that does something
/// else with one that is not listed here, is left as it is.
static bool canComputeInBytes(llvm::Function &f) {
  if (holdsNarrowInteger(f.getFunctionType()))
    return false;
  for (llvm::Instruction &inst : llvm::instructions(f)) {
    if (!usesNarrowInteger(inst))
      continue;
    // A value of a scalar or a vector type, not a struct or an array.
    auto plain = [](llvm::Type *type) {
      return isNarrowInteger(type->getScalarType()) ||
             !holdsNarrowInteger(type);
    };
    if (!plain(inst.getType()) ||
        !llvm::all_of(inst.operands(),
                      [&](llvm::Use &use) { return plain(use->getType()); }))
      return false;
    if (auto *call = dyn_cast<llvm::IntrinsicInst>(&inst)) {
      switch (call->getIntrinsicID()) {
      case llvm::Intrinsic::umin:
      case llvm::Intrinsic::umax:
      case llvm::Intrinsic::smin:
      case llvm::Intrinsic::smax:
      case llvm::Intrinsic::abs:
        continue;
      default:
        return false;
      }
    }
    if (isa<llvm::GetElementPtrInst, llvm::AllocaInst>(inst) &&
        !inBytes(
            isa<llvm::GetElementPtrInst>(inst)
                ? cast<llvm::GetElementPtrInst>(inst).getSourceElementType()
                : cast<llvm::AllocaInst>(inst).getAllocatedType()))
      return false;
    if (auto *gep = dyn_cast<llvm::GetElementPtrInst>(&inst))
      if (llvm::any_of(gep->indices(), [](llvm::Use &use) {
            return holdsNarrowInteger(use->getType());
          }))
        return false;
    switch (inst.getOpcode()) {
    case llvm::Instruction::Load:
    case llvm::Instruction::Store:
    case llvm::Instruction::GetElementPtr:
    case llvm::Instruction::Alloca:
    case llvm::Instruction::Trunc:
    case llvm::Instruction::ZExt:
    case llvm::Instruction::SExt:
    case llvm::Instruction::Add:
    case llvm::Instruction::Sub:
    case llvm::Instruction::Mul:
    case llvm::Instruction::Shl:
    case llvm::Instruction::LShr:
    case llvm::Instruction::AShr:
    case llvm::Instruction::And:
    case llvm::Instruction::Or:
    case llvm::Instruction::Xor:
    case llvm::Instruction::UDiv:
    case llvm::Instruction::SDiv:
    case llvm::Instruction::URem:
    case llvm::Instruction::SRem:
    case llvm::Instruction::ICmp:
    case llvm::Instruction::Select:
    case llvm::Instruction::PHI:
    case llvm::Instruction::SIToFP:
    case llvm::Instruction::UIToFP:
    case llvm::Instruction::FPToSI:
    case llvm::Instruction::FPToUI:
    case llvm::Instruction::Freeze:
    case llvm::Instruction::ExtractElement:
    case llvm::Instruction::InsertElement:
    case llvm::Instruction::ShuffleVector:
      continue;
    default:
      return false;
    }
  }
  return true;
}

/// Compute each integer of 2 to 7 bits in `f` in 8 bits. Each value is held
/// with its upper bits clear, which is how the host stores it, and each
/// operation that can set them clears them again. A signed operation first
/// copies the sign bit into the upper bits.
static void computeInBytes(llvm::Function &f) {
  llvm::removeUnreachableBlocks(f);
  llvm::DenseMap<llvm::Value *, llvm::Value *> held;
  auto get = [&](llvm::Value *v) -> llvm::Value * {
    if (!isNarrowInteger(v->getType()->getScalarType()))
      return v;
    auto found = held.find(v);
    if (found != held.end())
      return found->second;
    llvm::Constant *wide = llvm::ConstantFoldCastInstruction(
        llvm::Instruction::ZExt, cast<llvm::Constant>(v),
        inBytes(v->getType()));
    assert(wide && "a 4-bit constant that does not fold to 8 bits");
    return wide;
  };
  // The 8-bit value with only its low `bits` bits kept.
  auto clear = [](llvm::IRBuilder<> &b, llvm::Value *v, unsigned bits) {
    return b.CreateAnd(v, (1u << bits) - 1);
  };
  // The 8-bit value with bit `bits - 1` copied into the upper bits.
  auto withSign = [](llvm::IRBuilder<> &b, llvm::Value *v, unsigned bits) {
    return b.CreateAShr(b.CreateShl(v, 8 - bits), 8 - bits);
  };
  auto widthOf = [](llvm::Type *type) {
    return type->getScalarType()->getIntegerBitWidth();
  };

  // A phi gets its 8-bit form first, so that a value from a later block can
  // flow into it. Its incoming values are filled in at the end.
  SmallVector<std::pair<llvm::PHINode *, llvm::PHINode *>> phis;
  for (llvm::BasicBlock &block : f)
    for (llvm::PHINode &phi : block.phis())
      if (isNarrowInteger(phi.getType()->getScalarType())) {
        auto *wide = llvm::PHINode::Create(inBytes(phi.getType()),
                                           phi.getNumIncomingValues(), "",
                                           phi.getIterator());
        held[&phi] = wide;
        phis.push_back({&phi, wide});
      }

  SmallVector<llvm::Instruction *> dead;
  llvm::ReversePostOrderTraversal<llvm::Function *> order(&f);
  for (llvm::BasicBlock *block : order) {
    for (llvm::Instruction &inst : llvm::make_early_inc_range(*block)) {
      if (!usesNarrowInteger(inst) || isa<llvm::PHINode>(inst))
        continue;
      if (auto *gep = dyn_cast<llvm::GetElementPtrInst>(&inst)) {
        gep->setSourceElementType(inBytes(gep->getSourceElementType()));
        gep->setResultElementType(inBytes(gep->getResultElementType()));
        continue;
      }
      llvm::IRBuilder<> b(&inst);
      llvm::Value *out = nullptr;
      llvm::Type *type = inst.getType();
      bool narrow = isNarrowInteger(type->getScalarType());
      if (auto *slot = dyn_cast<llvm::AllocaInst>(&inst)) {
        auto *wide =
            b.CreateAlloca(inBytes(slot->getAllocatedType()),
                           slot->getAddressSpace(), slot->getArraySize());
        wide->setAlignment(slot->getAlign());
        out = wide;
      } else if (auto *load = dyn_cast<llvm::LoadInst>(&inst)) {
        auto *wide =
            b.CreateAlignedLoad(inBytes(type), load->getPointerOperand(),
                                load->getAlign(), load->isVolatile());
        out = clear(b, wide, widthOf(type));
      } else if (auto *store = dyn_cast<llvm::StoreInst>(&inst)) {
        out = b.CreateAlignedStore(get(store->getValueOperand()),
                                   store->getPointerOperand(),
                                   store->getAlign(), store->isVolatile());
      } else if (auto *cast = dyn_cast<llvm::CastInst>(&inst)) {
        llvm::Value *from = cast->getOperand(0);
        llvm::Type *fromType = from->getType();
        bool narrowFrom = isNarrowInteger(fromType->getScalarType());
        llvm::Type *to = narrow ? inBytes(type) : type;
        switch (cast->getOpcode()) {
        case llvm::Instruction::Trunc:
        case llvm::Instruction::ZExt:
        case llvm::Instruction::SExt: {
          llvm::Value *v = get(from);
          if (cast->getOpcode() == llvm::Instruction::SExt) {
            if (narrowFrom)
              v = withSign(b, v, widthOf(fromType));
            v = b.CreateSExtOrTrunc(v, to);
          } else {
            v = b.CreateZExtOrTrunc(v, to);
          }
          out = narrow ? clear(b, v, widthOf(type)) : v;
          break;
        }
        case llvm::Instruction::SIToFP:
          out = b.CreateSIToFP(withSign(b, get(from), widthOf(fromType)), type);
          break;
        case llvm::Instruction::UIToFP:
          out = b.CreateUIToFP(get(from), type);
          break;
        case llvm::Instruction::FPToSI:
          out = clear(b, b.CreateFPToSI(from, to), widthOf(type));
          break;
        case llvm::Instruction::FPToUI:
          out = clear(b, b.CreateFPToUI(from, to), widthOf(type));
          break;
        default:
          llvm_unreachable("canComputeInBytes allows no other cast");
        }
      } else if (auto *op = dyn_cast<llvm::BinaryOperator>(&inst)) {
        unsigned bits = widthOf(type);
        llvm::Value *x = get(op->getOperand(0));
        llvm::Value *y = get(op->getOperand(1));
        switch (op->getOpcode()) {
        case llvm::Instruction::Add:
        case llvm::Instruction::Sub:
        case llvm::Instruction::Mul:
        case llvm::Instruction::Shl:
          out = clear(b, b.CreateBinOp(op->getOpcode(), x, y), bits);
          break;
        case llvm::Instruction::SDiv:
        case llvm::Instruction::SRem:
          out = clear(b,
                      b.CreateBinOp(op->getOpcode(), withSign(b, x, bits),
                                    withSign(b, y, bits)),
                      bits);
          break;
        case llvm::Instruction::AShr:
          out = clear(b, b.CreateAShr(withSign(b, x, bits), y), bits);
          break;
        default:
          // And, or, xor, and the unsigned division, remainder and shift keep
          // the upper bits clear.
          out = b.CreateBinOp(op->getOpcode(), x, y);
          break;
        }
      } else if (auto *compare = dyn_cast<llvm::ICmpInst>(&inst)) {
        unsigned bits = widthOf(compare->getOperand(0)->getType());
        llvm::Value *x = get(compare->getOperand(0));
        llvm::Value *y = get(compare->getOperand(1));
        if (compare->isSigned()) {
          x = withSign(b, x, bits);
          y = withSign(b, y, bits);
        }
        out = b.CreateICmp(compare->getPredicate(), x, y);
      } else if (auto *choice = dyn_cast<llvm::SelectInst>(&inst)) {
        out =
            b.CreateSelect(choice->getCondition(), get(choice->getTrueValue()),
                           get(choice->getFalseValue()));
      } else if (auto *frozen = dyn_cast<llvm::FreezeInst>(&inst)) {
        out = b.CreateFreeze(get(frozen->getOperand(0)));
      } else if (auto *extract = dyn_cast<llvm::ExtractElementInst>(&inst)) {
        out = b.CreateExtractElement(get(extract->getVectorOperand()),
                                     extract->getIndexOperand());
      } else if (auto *insert = dyn_cast<llvm::InsertElementInst>(&inst)) {
        out = b.CreateInsertElement(get(insert->getOperand(0)),
                                    get(insert->getOperand(1)),
                                    insert->getOperand(2));
      } else if (auto *shuffle = dyn_cast<llvm::ShuffleVectorInst>(&inst)) {
        out = b.CreateShuffleVector(get(shuffle->getOperand(0)),
                                    get(shuffle->getOperand(1)),
                                    shuffle->getShuffleMask());
      } else if (auto *call = dyn_cast<llvm::IntrinsicInst>(&inst)) {
        unsigned bits = widthOf(type);
        llvm::Value *x = get(call->getArgOperand(0));
        llvm::Intrinsic::ID id = call->getIntrinsicID();
        if (id == llvm::Intrinsic::abs) {
          out = clear(b,
                      b.CreateBinaryIntrinsic(id, withSign(b, x, bits),
                                              call->getArgOperand(1)),
                      bits);
        } else {
          llvm::Value *y = get(call->getArgOperand(1));
          bool isSigned =
              id == llvm::Intrinsic::smin || id == llvm::Intrinsic::smax;
          out = isSigned
                    ? clear(b,
                            b.CreateBinaryIntrinsic(id, withSign(b, x, bits),
                                                    withSign(b, y, bits)),
                            bits)
                    : b.CreateBinaryIntrinsic(id, x, y);
        }
      }
      assert(out && "canComputeInBytes allowed an instruction with no rewrite");
      if (narrow)
        held[&inst] = out;
      else if (!inst.getType()->isVoidTy())
        inst.replaceAllUsesWith(out);
      dead.push_back(&inst);
    }
  }
  for (auto [phi, wide] : phis) {
    for (unsigned i = 0; i < phi->getNumIncomingValues(); ++i)
      wide->addIncoming(get(phi->getIncomingValue(i)),
                        phi->getIncomingBlock(i));
    dead.push_back(phi);
  }
  for (llvm::Instruction *inst : dead)
    inst->dropAllReferences();
  for (llvm::Instruction *inst : dead)
    inst->eraseFromParent();
}

/// The kernels that still use an integer of 2 to 7 bits, each with its
/// reason. LLVM's SPIR-V backend keeps such an integer in 8 bits and never
/// clears the upper bits, so the kernel would compute a wrong answer.
static SmallVector<SpirvKernelRefusal>
narrowIntegerRefusals(llvm::Module &module) {
  llvm::DenseSet<const llvm::Function *> narrow;
  for (llvm::Function &f : module)
    if (holdsNarrowInteger(f.getFunctionType()) ||
        llvm::any_of(llvm::instructions(f), usesNarrowInteger))
      narrow.insert(&f);
  // A caller of such a function uses one too.
  for (bool changed = true; changed;) {
    changed = false;
    for (llvm::Function &f : module) {
      if (narrow.contains(&f))
        continue;
      for (llvm::Instruction &inst : llvm::instructions(f)) {
        auto *call = dyn_cast<llvm::CallBase>(&inst);
        if (call && narrow.contains(call->getCalledFunction())) {
          narrow.insert(&f);
          changed = true;
          break;
        }
      }
    }
  }
  SmallVector<SpirvKernelRefusal> refused;
  for (llvm::Function &f : module)
    if (f.getCallingConv() == llvm::CallingConv::SPIR_KERNEL &&
        narrow.contains(&f))
      refused.push_back({f.getName().str(),
                         "it uses a 4-bit integer in a way that a SPIR-V "
                         "image cannot compute yet"});
  return refused;
}

/// The libm functions that an OpenCL device has under the same name. Each
/// math method of `f32` calls `libm_<name>f`, of `f64` `libm_<name>`, of `f16`
/// `libm_<name>f16`, and of `bf16` `libm_<name>_bf16`.
static constexpr llvm::StringLiteral kOpenClMath[] = {
    "exp",   "exp2",  "exp10", "expm1", "log",   "log2",  "log10",
    "log1p", "sin",   "cos",   "tan",   "sinh",  "cosh",  "tanh",
    "asin",  "acos",  "atan",  "atan2", "asinh", "acosh", "atanh",
    "pow",   "hypot", "cbrt",  "erf",   "rsqrt"};

/// Replace each call to a libm function in `gpuModule` with a call to the
/// OpenCL built-in of the same name, which LLVM's SPIR-V backend writes as the
/// device's own instruction. Vx's libm rounds correctly, but it computes in
/// `f64`, which the Arc does not have, and it reads tables that an image
/// cannot hold. A built-in can differ from the host in the last bits. An `f16`
/// or `bf16` value is computed in `f32`.
static void callOpenClMath(gpu::GPUModuleOp gpuModule) {
  MLIRContext *context = gpuModule.getContext();
  auto known = [](StringRef base) {
    return llvm::is_contained(kOpenClMath, base);
  };
  SmallVector<func::CallOp> calls;
  gpuModule.walk([&](func::CallOp call) { calls.push_back(call); });
  for (func::CallOp call : calls) {
    StringRef base = call.getCallee();
    if (!base.consume_front("libm_"))
      continue;
    Type type;
    if (base.consume_back("_bf16"))
      type = BFloat16Type::get(context);
    else if (base.consume_back("f16"))
      type = Float16Type::get(context);
    else if (base.ends_with("f") && known(base.drop_back()))
      type = Float32Type::get(context), base = base.drop_back();
    else
      type = Float64Type::get(context);
    unsigned arity = call.getNumOperands();
    if (!known(base) || arity < 1 || arity > 2 || call.getNumResults() != 1 ||
        call.getResult(0).getType() != type ||
        llvm::any_of(call.getOperandTypes(), [&](Type t) { return t != type; }))
      continue;
    Type compute = type.isF64() ? type : Float32Type::get(context);
    std::string name = "_Z" + std::to_string(base.size()) + base.str();
    for (unsigned i = 0; i < arity; ++i)
      name += compute.isF64() ? "d" : "f";
    auto builtin = gpuModule.lookupSymbol<func::FuncOp>(name);
    if (!builtin) {
      OpBuilder top = OpBuilder::atBlockBegin(gpuModule.getBody());
      builtin = func::FuncOp::create(
          top, call.getLoc(), name,
          FunctionType::get(context, SmallVector<Type>(arity, compute),
                            {compute}));
      builtin.setPrivate();
    }
    OpBuilder b(call);
    SmallVector<Value> args;
    for (Value v : call.getOperands())
      args.push_back(type == compute
                         ? v
                         : arith::ExtFOp::create(b, call.getLoc(), compute, v));
    Value result =
        func::CallOp::create(b, call.getLoc(), builtin, args).getResult(0);
    if (type != compute)
      result = arith::TruncFOp::create(b, call.getLoc(), type, result);
    call.getResult(0).replaceAllUsesWith(result);
    call.erase();
  }
}

/// The width of the widest integer in `type`, or 0 when it holds none.
static unsigned widestInteger(llvm::Type *type) {
  unsigned widest = 0;
  if (auto *integer = dyn_cast<llvm::IntegerType>(type))
    widest = integer->getBitWidth();
  for (llvm::Type *sub : type->subtypes())
    widest = std::max(widest, widestInteger(sub));
  return widest;
}

/// The kernels that compute with an integer wider than 64 bits, each with its
/// reason. SPIR-V has no such integer, and LLVM's SPIR-V backend stops the
/// whole process when it meets one, so such a kernel must not reach it.
static SmallVector<SpirvKernelRefusal>
wideIntegerRefusals(llvm::Module &module) {
  // For each function that uses one, the widest integer and the function that
  // uses it, which is the function itself or one that it calls.
  llvm::DenseMap<const llvm::Function *,
                 std::pair<unsigned, const llvm::Function *>>
      wide;
  for (llvm::Function &f : module) {
    unsigned widest = widestInteger(f.getFunctionType());
    for (llvm::Instruction &inst : llvm::instructions(f)) {
      widest = std::max(widest, widestInteger(inst.getType()));
      for (llvm::Use &use : inst.operands())
        widest = std::max(widest, widestInteger(use->getType()));
      if (auto *gep = dyn_cast<llvm::GetElementPtrInst>(&inst))
        widest = std::max(widest, widestInteger(gep->getSourceElementType()));
      if (auto *slot = dyn_cast<llvm::AllocaInst>(&inst))
        widest = std::max(widest, widestInteger(slot->getAllocatedType()));
    }
    if (widest > 64)
      wide[&f] = {widest, &f};
  }
  // A caller of such a function puts it in the image too.
  for (bool changed = true; changed;) {
    changed = false;
    for (llvm::Function &f : module) {
      if (wide.contains(&f))
        continue;
      for (llvm::Instruction &inst : llvm::instructions(f)) {
        auto *call = dyn_cast<llvm::CallBase>(&inst);
        auto found = call ? wide.find(call->getCalledFunction()) : wide.end();
        if (found != wide.end()) {
          wide[&f] = found->second;
          changed = true;
          break;
        }
      }
    }
  }
  SmallVector<SpirvKernelRefusal> refused;
  for (llvm::Function &f : module) {
    auto found = wide.find(&f);
    if (f.getCallingConv() != llvm::CallingConv::SPIR_KERNEL ||
        found == wide.end())
      continue;
    auto [bits, where] = found->second;
    std::string reason =
        "it computes with a " + std::to_string(bits) + "-bit integer";
    // A function that runs on any topology has an instance for each one,
    // named `<name>$topology$<key>`. The program wrote `<name>`.
    StringRef name = where->getName();
    name = name.take_front(name.find("$topology$"));
    if (where != &f)
      reason += " in `" + name.str() + "`";
    refused.push_back(
        {f.getName().str(),
         reason + ", and a SPIR-V image holds integers of at most 64 bits"});
  }
  return refused;
}

/// Report each failed `assert` in a SPIR-V kernel through a flag, and return
/// the names of the kernels that take one.
///
/// OpenCL has no `abort`, and LLVM writes `llvm.trap` as OpUnreachable, which
/// a device need not stop at. So a kernel that can fail an assert takes one
/// more parameter, last: a pointer to a 4-byte flag that the dispatch library
/// clears before the launch. A failed assert prints its message with OpenCL's
/// `printf`, sets the flag, and goes on. After the launch the library reads
/// the flag and stops the program. A function that the kernel calls takes the
/// pointer too, when it can fail an assert, and passes it on.
static llvm::StringSet<> reportAssertsThroughAFlag(gpu::GPUModuleOp gpuModule) {
  MLIRContext *context = gpuModule.getContext();
  SmallVector<cf::AssertOp> asserts;
  gpuModule.walk([&](cf::AssertOp a) { asserts.push_back(a); });
  if (asserts.empty())
    return {};
  // The functions that can fail an assert: each one that holds one, and each
  // one that calls such a function.
  llvm::SetVector<Operation *> failing;
  for (cf::AssertOp a : asserts)
    failing.insert(a->getParentOfType<FunctionOpInterface>());
  for (bool changed = true; changed;) {
    changed = false;
    gpuModule.walk([&](func::CallOp call) {
      Operation *callee = gpuModule.lookupSymbol(call.getCalleeAttr());
      if (callee && failing.contains(callee))
        changed |= failing.insert(call->getParentOfType<FunctionOpInterface>());
    });
  }
  auto global = LLVM::LLVMPointerType::get(context, 1);
  for (Operation *op : failing) {
    auto f = cast<FunctionOpInterface>(op);
    (void)f.insertArgument(f.getNumArguments(), global,
                           DictionaryAttr::get(context), f.getLoc());
  }
  auto flagOf = [](Operation *op) {
    auto f = op->getParentOfType<FunctionOpInterface>();
    return f.getArgument(f.getNumArguments() - 1);
  };
  gpuModule.walk([&](func::CallOp call) {
    Operation *callee = gpuModule.lookupSymbol(call.getCalleeAttr());
    if (callee && failing.contains(callee))
      call.getOperandsMutable().append(flagOf(call));
  });

  // OpenCL's `printf` reads its format from constant memory.
  Location loc = gpuModule.getLoc();
  OpBuilder top = OpBuilder::atBlockBegin(gpuModule.getBody());
  auto i8 = IntegerType::get(context, 8);
  auto i32 = IntegerType::get(context, 32);
  auto constant = LLVM::LLVMPointerType::get(context, 2);
  auto printf = gpuModule.lookupSymbol<LLVM::LLVMFuncOp>("printf");
  if (!printf)
    printf = LLVM::LLVMFuncOp::create(
        top, loc, "printf",
        LLVM::LLVMFunctionType::get(i32, {constant}, /*isVarArg=*/true));
  unsigned count = 0;
  for (cf::AssertOp a : asserts) {
    // The message and a newline, as a failed assert on the host prints it,
    // with each `%` doubled so that `printf` prints it as it is.
    std::string text;
    for (char c : a.getMsg()) {
      text += c;
      if (c == '%')
        text += '%';
    }
    text += "\n";
    text.push_back('\0');
    std::string name = "vx_assert_message_" + std::to_string(count++);
    LLVM::GlobalOp::create(top, loc, LLVM::LLVMArrayType::get(i8, text.size()),
                           /*isConstant=*/true, LLVM::Linkage::Internal, name,
                           StringAttr::get(context, text), /*alignment=*/0,
                           /*addrSpace=*/2);
    OpBuilder b(a);
    Value holds = a.getArg();
    Value fails = arith::XOrIOp::create(
        b, a.getLoc(), holds,
        arith::ConstantOp::create(b, a.getLoc(), b.getBoolAttr(true)));
    auto check = scf::IfOp::create(b, a.getLoc(), fails, /*withElse=*/false);
    OpBuilder in = check.getThenBodyBuilder();
    Value message = LLVM::AddressOfOp::create(in, a.getLoc(), constant, name);
    LLVM::CallOp::create(in, a.getLoc(), printf, ValueRange{message});
    Value one =
        LLVM::ConstantOp::create(in, a.getLoc(), i32, in.getI32IntegerAttr(1));
    LLVM::AtomicRMWOp::create(in, a.getLoc(), LLVM::AtomicBinOp::_or, flagOf(a),
                              one, LLVM::AtomicOrdering::monotonic);
    a.erase();
  }
  llvm::StringSet<> kernels;
  for (Operation *op : failing)
    if (auto kernel = dyn_cast<gpu::GPUFuncOp>(op))
      kernels.insert(kernel.getName());
  return kernels;
}

/// Inline each function that calls `printf` into its callers, until every
/// `printf` is in a kernel. LLVM's SPIR-V backend can take the format string
/// of a `printf` in another function as not constant, and it then stops with
/// "SPV_EXT_relaxed_printf_string_address_space is required".
static void inlinePrintfIntoKernels(llvm::Module &module) {
  llvm::Function *printf = module.getFunction("printf");
  if (!printf)
    return;
  auto callsPrintf = [&](llvm::Function &f) {
    return llvm::any_of(printf->users(), [&](llvm::User *user) {
      auto *call = dyn_cast<llvm::CallBase>(user);
      return call && call->getFunction() == &f;
    });
  };
  // Each round moves each `printf` up one call. A recursive function would
  // never end the rounds, so a limit stops them.
  for (int round = 0; round < 16; ++round) {
    SmallVector<llvm::CallBase *> calls;
    for (llvm::Function &f : module)
      for (llvm::Instruction &inst : llvm::instructions(f))
        if (auto *call = dyn_cast<llvm::CallBase>(&inst))
          if (llvm::Function *callee = call->getCalledFunction())
            if (!callee->isDeclaration() &&
                callee->getCallingConv() != llvm::CallingConv::SPIR_KERNEL &&
                callsPrintf(*callee))
              calls.push_back(call);
    if (calls.empty())
      break;
    for (llvm::CallBase *call : calls) {
      llvm::InlineFunctionInfo info;
      (void)llvm::InlineFunction(*call, info);
    }
  }
  for (llvm::Function &f : llvm::make_early_inc_range(module))
    if (!f.isDeclaration() && f.use_empty() && f.hasLocalLinkage())
      f.eraseFromParent();
}

/// Compile a `gpu.module` to a SPIR-V module.
///
/// The pipeline `scripts/tools/spirv_module_check.sh` runs by hand on a `.vx`
/// file, moved into the compiler. The two SPIR-V-dialect conversions were
/// measured first and each lost something Vx has -- a CFG, private stack
/// slots, or the descriptor ABI, which `convert-gpu-to-spirv` replaces with an
/// `rtarray` -- so the kernel goes through the LLVM dialect's SPIR-V flavour
/// and LLVM's own SPIR-V backend instead
/// (docs/implementation_plans/xpu_backend_plan.md).
///
/// Five stages, in this order, and the order is load-bearing:
///
/// 1. `mem2reg`, so the kernel's parallel-loop counters stop being
///    `memref<i32>` slots. A slot is a memref value, and a memref value is what
///    SPIR-V rejects (measured: 5480 bytes to 4328, and the storage-class error
///    goes with the slots).
/// 2. `flattenSpirvKernelArgs`, which gives the kernel the flat argument list
///    the launch ABI already passes. This is the stage that makes the module
///    valid: SPIR-V's typed pointers reject the descriptor struct a memref
///    argument otherwise becomes.
/// 3. `convert-gpu-to-llvm-spv` with 64-bit indices -- the ABI's sizes and
///    strides are `i64`, and without the flag they come out `i32`.
/// 4. The kernel moves up to module scope and the module names the SPIR-V
///    triple. `gpu.module` is not translatable, and the target the serializers
///    read is the module's.
/// 5. `convert-to-llvm`, then the LLVM IR, then LLVM's SPIR-V backend writes
///    the image -- in this process, from the LLVM already linked, so compiling
///    a `.vx` file needs no external `llc`.
///
/// The image holds only the kernels in `gpuModule` that are not in `left`.
/// An empty image on failure, with `error` naming the stage. When kernels are
/// the cause, `refused` names each one with its own reason instead.
static DeviceImage
spirvImageOfKernels(gpu::GPUModuleOp gpuModule, const llvm::StringSet<> &left,
                    std::string &error,
                    SmallVectorImpl<SpirvKernelRefusal> &refused) {
  MLIRContext *context = gpuModule.getContext();
  OwningOpRef<ModuleOp> device = deviceModuleCopy(gpuModule);

  // Remove the kernels that are left out, and give the math methods the
  // device's own functions. Then remove each helper and global that no kernel
  // in the image uses any more, such as a libm table.
  {
    gpu::GPUModuleOp copy = *device->getOps<gpu::GPUModuleOp>().begin();
    for (auto f : llvm::make_early_inc_range(copy.getOps<gpu::GPUFuncOp>()))
      if (left.contains(f.getName()))
        f.erase();
    callOpenClMath(copy);
    for (bool changed = true; changed;) {
      changed = false;
      for (Operation &op : llvm::make_early_inc_range(copy.getOps())) {
        if (isa<gpu::GPUFuncOp>(op) || !isa<SymbolOpInterface>(op))
          continue;
        if (SymbolTable::symbolKnownUseEmpty(&op, copy)) {
          op.erase();
          changed = true;
        }
      }
    }
  }

  {
    gpu::GPUModuleOp copy = *device->getOps<gpu::GPUModuleOp>().begin();
    if (failed(inlineSpirvKernelCalls(copy, error)))
      return {};
  }

  PassManager promote(context, ModuleOp::getOperationName());
  promote.addPass(createMem2Reg());
  if (failed(promote.run(*device))) {
    error = "the mem2reg pass failed";
    return {};
  }

  auto kernels = device->getOps<gpu::GPUModuleOp>();
  if (kernels.empty()) {
    error = "the device module vanished in the pipeline";
    return {};
  }
  computeBf16InF32(*kernels.begin());
  if (failed(flattenSpirvKernelArgs(*kernels.begin(), error, refused)))
    return {};
  llvm::StringSet<> assertFlag = reportAssertsThroughAFlag(*kernels.begin());

  PassManager toCfg(context, ModuleOp::getOperationName());
  toCfg.nest<gpu::GPUModuleOp>().addPass(createSCFToControlFlowPass());
  if (failed(toCfg.run(*device))) {
    error = "the scf-to-cf pass failed";
    return {};
  }
  widenIndexBlockArguments(*device->getOps<gpu::GPUModuleOp>().begin());
  shuffleDownAndUpByIndex(*device->getOps<gpu::GPUModuleOp>().begin());

  // The lane routines take a subgroup to have 32 lanes. `SubgroupSize 32`
  // asks the driver for that, and `convert-gpu-to-llvm-spv` lowers a shuffle
  // only when its width is the size that its function asks for.
  for (auto f :
       (*device->getOps<gpu::GPUModuleOp>().begin()).getOps<gpu::GPUFuncOp>())
    f->setAttr(LLVM::LLVMFuncOp::getIntelReqdSubGroupSizeAttrName(OperationName(
                   LLVM::LLVMFuncOp::getOperationName(), context)),
               IntegerAttr::get(IntegerType::get(context, 32), 32));

  PassManager toSpv(context, ModuleOp::getOperationName());
  ConvertGpuOpsToLLVMSPVOpsOptions spvOptions;
  spvOptions.use64bitIndex = true;
  toSpv.nest<gpu::GPUModuleOp>().addPass(
      createConvertGpuOpsToLLVMSPVOps(spvOptions));
  if (failed(toSpv.run(*device))) {
    error = "the gpu-to-llvm-spv pass failed";
    return {};
  }

  // The kernels leave the gpu.module for module scope: a `gpu.module` is a
  // symbol table of its own and is not translatable, and the target triple and
  // data layout that decide how the module serializes are module attributes.
  auto wrappers = device->getOps<gpu::GPUModuleOp>();
  if (wrappers.empty()) {
    error = "the device module vanished in the pipeline";
    return {};
  }
  gpu::GPUModuleOp wrapper = *wrappers.begin();
  device->getBody()->getOperations().splice(device->getBody()->end(),
                                            wrapper.getBody()->getOperations());
  wrapper.erase();
  ModuleOp spirvModule = *device;
  spirvModule->setAttr(LLVM::LLVMDialect::getTargetTripleAttrName(),
                       StringAttr::get(context, "spirv64-unknown-unknown"));

  PassManager toLLVM(context, ModuleOp::getOperationName());
  toLLVM.addPass(createConvertToLLVMPass());
  toLLVM.addPass(createReconcileUnrealizedCastsPass());
  if (failed(toLLVM.run(*device))) {
    error = "the convert-to-llvm pass failed";
    return {};
  }

  llvm::LLVMContext llvmContext;
  std::unique_ptr<llvm::Module> llvmModule =
      translateModuleToLLVMIR(*device, llvmContext, "vx_spirv");
  if (!llvmModule) {
    error = "the SPIR-V module did not translate to LLVM IR";
    return {};
  }
  legalizeOneBitArithmetic(*llvmModule);
  atomicLoadsAndStoresAsReadModifyWrite(*llvmModule);
  inlinePrintfIntoKernels(*llvmModule);
  storeBf16AsI16(*llvmModule);
  SmallVector<SpirvKernelRefusal> bf16 = bf16Refusals(*llvmModule);
  if (!bf16.empty()) {
    refused.append(bf16.begin(), bf16.end());
    return {};
  }
  for (llvm::Function &f : *llvmModule)
    if (!f.isDeclaration() && canComputeInBytes(f))
      computeInBytes(f);
  SmallVector<SpirvKernelRefusal> narrow = narrowIntegerRefusals(*llvmModule);
  if (!narrow.empty()) {
    refused.append(narrow.begin(), narrow.end());
    return {};
  }
  SmallVector<SpirvKernelRefusal> wide = wideIntegerRefusals(*llvmModule);
  if (!wide.empty()) {
    refused.append(wide.begin(), wide.end());
    return {};
  }

  std::string image;
  if (failed(serializeSpirv(std::move(llvmModule), image, error)))
    return {};
  return DeviceImage{"spirv", std::move(image), std::move(assertFlag)};
}

/// The SPIR-V image of each kernel in `gpuModule` that can become one, by the
/// name of the kernel. Each kernel is a module of its own. LLVM's SPIR-V
/// backend looks up the type of a `printf` format in the function it compiled
/// last, so in a module with two kernels the assert of one stopped the process.
/// An image then also lists only the shared tiles of its own kernel. Each
/// kernel that cannot become an image is named in `refused` with its reason.
static llvm::StringMap<DeviceImage>
spirvImagesOf(gpu::GPUModuleOp gpuModule,
              SmallVectorImpl<SpirvKernelRefusal> &refused) {
  SmallVector<std::string> names;
  gpuModule.walk([&](gpu::GPUFuncOp k) { names.push_back(k.getName().str()); });
  llvm::StringMap<DeviceImage> images;
  for (const std::string &name : names) {
    llvm::StringSet<> others;
    for (const std::string &other : names)
      if (other != name)
        others.insert(other);
    std::string error;
    SmallVector<SpirvKernelRefusal> own;
    DeviceImage image = spirvImageOfKernels(gpuModule, others, error, own);
    if (!image.bytes.empty()) {
      images[name] = std::move(image);
      continue;
    }
    if (own.empty())
      own.push_back({name, error});
    refused.append(own.begin(), own.end());
  }
  return images;
}

// `VX_CTRL_LOCAL_DEVICE` in include/vx_hardware_runtime.h.
constexpr int32_t kCtrlLocalDevice = 0x04;

// Vx reads every tensor as packed. A C caller can pass a tensor with gaps, for
// example rows with padding, so each `pub fn` checks the strides of its tensor
// parameters and stops the program on a gap. The check reads the strides from
// the descriptor, because MLIR takes a stride that the type fixes from the
// type.
static void checkPackedTensorArguments(ModuleOp module) {
  LLVMTypeConverter converter(module.getContext());
  for (auto f : module.getOps<func::FuncOp>()) {
    if (!f->hasAttr("vx.pub") || f.isExternal())
      continue;
    Block &entry = f.front();
    OpBuilder b = OpBuilder::atBlockBegin(&entry);
    Location loc = entry.empty() ? f.getLoc() : entry.front().getLoc();
    Type i64 = b.getI64Type();
    auto eq = [&](Value x, Value y) {
      return arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq, x, y);
    };
    for (BlockArgument arg : f.getArguments()) {
      auto type = dyn_cast<MemRefType>(arg.getType());
      if (!type || type.getRank() == 0 || !type.getLayout().isIdentity())
        continue;
      Value descriptor =
          UnrealizedConversionCastOp::create(
              b, loc, converter.convertType(type), ValueRange{arg})
              .getResult(0);
      Value one = arith::ConstantIntOp::create(b, loc, i64, 1);
      Value zero = arith::ConstantIntOp::create(b, loc, i64, 0);
      Value packed = arith::ConstantIntOp::create(b, loc, b.getI1Type(), 1);
      Value empty = arith::ConstantIntOp::create(b, loc, b.getI1Type(), 0);
      Value expected = one;
      // The stride of a dimension of size 1 is never used, so any value works.
      for (int64_t i = type.getRank() - 1; i >= 0; --i) {
        Value size = LLVM::ExtractValueOp::create(b, loc, descriptor,
                                                  ArrayRef<int64_t>{3, i});
        Value stride = LLVM::ExtractValueOp::create(b, loc, descriptor,
                                                    ArrayRef<int64_t>{4, i});
        Value fits =
            arith::OrIOp::create(b, loc, eq(stride, expected), eq(size, one));
        packed = arith::AndIOp::create(b, loc, packed, fits);
        empty = arith::OrIOp::create(b, loc, empty, eq(size, zero));
        expected = arith::MulIOp::create(b, loc, expected, size);
      }
      Value ok = arith::OrIOp::create(b, loc, packed, empty);
      cf::AssertOp::create(
          b, loc, ok,
          "parameter " + std::to_string(arg.getArgNumber() + 1) + " of `" +
              f.getSymName().str() +
              "` is a tensor with gaps between its elements. Vx needs a "
              "packed tensor: the last stride is 1, and each other stride is "
              "the product of the sizes after it");
    }
  }
}

// Tell the backend which local device each declared GPU topology and its
// memory is. Their ids are hashes of their names, so the backend cannot work it
// out from an id. The pairs (declared id, built-in id) come from the front end
// in the `vx.local_devices` module attribute. A program tells it at the start
// of `main`. A library has no `main`, so each `pub fn` tells it at its start,
// and the backend keeps each pair once. Without the pairs, the backend gives
// host memory for a GPU topology. A static constructor does not work here: the
// object that `--action emit-obj` writes has no constructors.
static void declareLocalDevices(ModuleOp module) {
  auto pairs = module->getAttrOfType<DenseI32ArrayAttr>("vx.local_devices");
  if (!pairs || pairs.empty())
    return;
  assert(pairs.size() % 2 == 0 && "vx.local_devices holds pairs");
  SmallVector<func::FuncOp> entries;
  if (auto main = module.lookupSymbol<func::FuncOp>("main"))
    entries.push_back(main);
  else
    for (auto f : module.getOps<func::FuncOp>())
      if (f->hasAttr("vx.pub"))
        entries.push_back(f);
  MLIRContext *ctx = module.getContext();
  for (func::FuncOp entry : entries) {
    if (entry.isExternal())
      continue;
    OpBuilder b = OpBuilder::atBlockBegin(&entry.front());
    auto i32Type = b.getI32Type();
    auto ptrType = LLVM::LLVMPointerType::get(ctx);
    StringRef controlName = "vx_plugin_control";
    // Not the function's location: on the AST path it carries the function's
    // debug info, and LLVM refuses a declaration with that attached.
    getOrDeclareRuntimeFn(b, module, UnknownLoc::get(ctx), controlName, i32Type,
                          {i32Type, ptrType});
    Location loc =
        entry.front().empty() ? entry.getLoc() : entry.front().front().getLoc();

    Value one =
        b.create<LLVM::ConstantOp>(loc, b.getI64Type(), b.getI64IntegerAttr(1));
    Value pair = b.create<LLVM::AllocaOp>(
        loc, ptrType, LLVM::LLVMArrayType::get(i32Type, 2), one);
    Value second = b.create<LLVM::GEPOp>(loc, ptrType, i32Type, pair,
                                         ArrayRef<LLVM::GEPArg>{1});
    Value opcode = b.create<LLVM::ConstantOp>(
        loc, i32Type, b.getI32IntegerAttr(kCtrlLocalDevice));
    for (size_t i = 0; i < pairs.size(); i += 2) {
      b.create<LLVM::StoreOp>(loc,
                              b.create<LLVM::ConstantOp>(
                                  loc, i32Type, b.getI32IntegerAttr(pairs[i])),
                              pair);
      b.create<LLVM::StoreOp>(
          loc,
          b.create<LLVM::ConstantOp>(loc, i32Type,
                                     b.getI32IntegerAttr(pairs[i + 1])),
          second);
      b.create<LLVM::CallOp>(loc, TypeRange{i32Type},
                             SymbolRefAttr::get(ctx, controlName),
                             ValueRange{opcode, pair});
    }
  }
}

// A C caller reads the tensors of a `pub fn` as soon as it returns, with no
// call into the runtime. So in a library with Apple GPU kernels, each `pub fn`
// waits before each return. It waits for the launches of its thread, through
// `VX_CTRL_WAIT_FOR_THREAD`. It also waits for the launches of other threads
// that write its tensor parameters, through `VX_CTRL_WAIT_FOR_TENSORS`. A
// program with `main` has no C caller, and the runtime waits at exit.
static void waitBeforeReturningToC(ModuleOp module,
                                   ArrayRef<int32_t> topologies) {
  if (topologies.empty() || module.lookupSymbol<func::FuncOp>("main"))
    return;
  MLIRContext *ctx = module.getContext();
  for (auto f : module.getOps<func::FuncOp>()) {
    if (!f->hasAttr("vx.pub") || f.isExternal())
      continue;
    OpBuilder b = OpBuilder::atBlockBegin(&f.front());
    auto i32Type = b.getI32Type();
    auto ptrType = LLVM::LLVMPointerType::get(ctx);
    getOrDeclareRuntimeFn(b, module, UnknownLoc::get(ctx), "vx_plugin_control",
                          i32Type, {i32Type, ptrType});
    Value one = b.create<LLVM::ConstantOp>(f.getLoc(), b.getI64Type(),
                                           b.getI64IntegerAttr(1));
    Value slot = b.create<LLVM::AllocaOp>(f.getLoc(), ptrType, i32Type, one);
    SmallVector<func::ReturnOp> returns;
    f.walk([&](func::ReturnOp r) { returns.push_back(r); });
    // The AST code generator gives a reference to a tensor as a slot that
    // holds the tensor. The wait reads the tensor from the slot.
    SmallVector<Value> params, slotParams;
    for (BlockArgument arg : f.getArguments()) {
      auto slot = dyn_cast<MemRefType>(arg.getType());
      if (isTensorToWaitFor(arg.getType()))
        params.push_back(arg);
      else if (slot && slot.getRank() == 0 &&
               isTensorToWaitFor(slot.getElementType()))
        slotParams.push_back(arg);
    }
    for (func::ReturnOp r : returns) {
      b.setInsertionPoint(r);
      auto opcode = [&](int32_t code) -> Value {
        return b.create<LLVM::ConstantOp>(r.getLoc(), i32Type,
                                          b.getI32IntegerAttr(code));
      };
      auto control = [&](Value code, Value payload) {
        b.create<LLVM::CallOp>(r.getLoc(), TypeRange{i32Type},
                               SymbolRefAttr::get(ctx, "vx_plugin_control"),
                               ValueRange{code, payload});
      };
      SmallVector<Value> tensors = params;
      for (Value slot : slotParams)
        tensors.push_back(b.create<memref::LoadOp>(r.getLoc(), slot));
      for (Value v : r.getOperands())
        if (isTensorToWaitFor(v.getType()))
          tensors.push_back(v);
      Value forThread = opcode(kCtrlWaitForThread);
      for (int32_t topology : topologies) {
        b.create<LLVM::StoreOp>(
            r.getLoc(),
            b.create<LLVM::ConstantOp>(r.getLoc(), i32Type,
                                       b.getI32IntegerAttr(topology)),
            slot);
        control(forThread, slot);
        if (!tensors.empty())
          control(opcode(kCtrlWaitForTensors),
                  tensorsToWaitFor(b, r.getLoc(), f, topology, tensors));
      }
    }
  }
}

// A C function that gets a pointer into GPU memory can read that memory at
// once, before the GPU ran the kernels that write it. The code generators mark
// such a function with `vx.gets_device_pointer`. On an Apple GPU, each call to
// it waits first, through `VX_CTRL_WAIT`. The pointer gives no size, so the
// call waits for every launch.
static void waitBeforeCGetsADevicePointer(ModuleOp module,
                                          ArrayRef<int32_t> topologies) {
  MLIRContext *ctx = module.getContext();
  SmallVector<func::CallOp> calls;
  module.walk([&](func::CallOp call) {
    auto callee = module.lookupSymbol<func::FuncOp>(call.getCalleeAttr());
    if (callee && callee->hasAttr("vx.gets_device_pointer"))
      calls.push_back(call);
  });
  for (auto f : module.getOps<func::FuncOp>())
    if (f->removeAttr("vx.gets_device_pointer"))
      assert(f.isExternal() &&
             "only a declaration gets vx.gets_device_pointer");
  if (topologies.empty() || calls.empty())
    return;
  OpBuilder b(ctx);
  auto i32Type = b.getI32Type();
  auto ptrType = LLVM::LLVMPointerType::get(ctx);
  getOrDeclareRuntimeFn(b, module, UnknownLoc::get(ctx), "vx_plugin_control",
                        i32Type, {i32Type, ptrType});
  for (func::CallOp call : calls) {
    Location loc = call.getLoc();
    Value slot;
    {
      OpBuilder::InsertionGuard guard(b);
      b.setInsertionPointToStart(
          &call->getParentOfType<func::FuncOp>().getBody().front());
      Value one = b.create<LLVM::ConstantOp>(loc, b.getI64Type(),
                                             b.getI64IntegerAttr(1));
      slot = b.create<LLVM::AllocaOp>(loc, ptrType, i32Type, one);
    }
    b.setInsertionPoint(call);
    Value opcode = b.create<LLVM::ConstantOp>(loc, i32Type,
                                              b.getI32IntegerAttr(kCtrlWait));
    for (int32_t topology : topologies) {
      b.create<LLVM::StoreOp>(loc,
                              b.create<LLVM::ConstantOp>(
                                  loc, i32Type, b.getI32IntegerAttr(topology)),
                              slot);
      b.create<LLVM::CallOp>(loc, TypeRange{i32Type},
                             SymbolRefAttr::get(ctx, "vx_plugin_control"),
                             ValueRange{opcode, slot});
    }
  }
}

/// For `--emit-ptx` and `--emit-msl`: gives each kernel in `gpuModule` the
/// name of the function that holds its region, and describes its parameters
/// for a program that launches the kernel. Section 3.5 of `docs/lang/abi.md`
/// gives the format. For MSL, `words` counts 32-bit words in the constant
/// buffer (src/dialect/MetalImage.cpp), and each tensor is also one buffer.
static FailureOr<llvm::json::Array>
nameKernelsForExport(ModuleOp module, gpu::GPUModuleOp gpuModule,
                     DevicePipeline pipeline) {
  const bool msl = pipeline == DevicePipeline::Metal;
  const std::string flag = msl ? "--emit-msl" : "--emit-ptx";
  const std::string language = msl ? "MSL" : "PTX";
  llvm::StringMap<vx::KernelOp> kernelOf;
  module.walk([&](vx::KernelOp k) { kernelOf[k.getSymName()] = k; });
  SmallVector<gpu::GPUFuncOp> funcs;
  gpuModule.walk([&](gpu::GPUFuncOp f) {
    if (f.isKernel())
      funcs.push_back(f);
  });

  llvm::json::Array kernels;
  llvm::StringSet<> taken;
  for (gpu::GPUFuncOp f : funcs) {
    vx::KernelOp kernel = kernelOf.lookup(f.getName());
    StringAttr fnName =
        kernel ? kernel->getAttrOfType<StringAttr>("vx.function") : nullptr;
    auto paramOf = kernel
                       ? kernel->getAttrOfType<DenseI64ArrayAttr>("vx.param_of")
                       : nullptr;
    auto fn = fnName ? module.lookupSymbol<func::FuncOp>(fnName) : nullptr;
    auto names = fn ? fn->getAttrOfType<ArrayAttr>("vx.param_names") : nullptr;
    auto types = fn ? fn->getAttrOfType<ArrayAttr>("vx.param_types") : nullptr;
    if (!paramOf || !names || !types) {
      f.emitError() << flag
                    << " cannot name this GPU kernel, because the code "
                       "generator did not record the function that holds it";
      return failure();
    }
    assert(paramOf.size() == static_cast<int64_t>(f.getNumArguments()) &&
           "one entry for each kernel parameter");
    StringRef name = fnName.getValue();
    Location loc = kernel.getLoc();

    // An instance of a generic function, such as `nn_matvec$...`, gets the name
    // of its function, or that name and `_1`, `_2` and so on when it is taken.
    std::string instanceName;
    if (size_t cut = name.find('$'); cut != StringRef::npos && cut > 0) {
      StringRef base = name.take_front(cut);
      instanceName = base.str();
      for (int k = 1; taken.contains(instanceName) ||
                      SymbolTable::lookupSymbolIn(gpuModule, instanceName);
           ++k)
        instanceName = (base + "_" + Twine(k)).str();
    }
    StringRef function = name;
    if (!instanceName.empty())
      name = instanceName;

    bool ptxName = !name.empty() && (llvm::isAlpha(name[0]) || name[0] == '_');
    for (char c : name)
      ptxName &= llvm::isAlnum(c) || c == '_';
    if (!ptxName) {
      emitError(loc) << "the GPU kernel in function '" << name
                     << "' cannot have that name in " << language
                     << ". Use a function name "
                        "that has only letters, digits and '_'";
      return failure();
    }
    if (!taken.insert(name).second) {
      emitError(loc) << "function '" << name
                     << "' holds more than one GPU kernel. " << flag
                     << " gives a kernel the name of its function, so put each "
                        "kernel in a function of its own";
      return failure();
    }
    Operation *other = SymbolTable::lookupSymbolIn(gpuModule, name);
    if (other && other != f.getOperation()) {
      emitError(loc) << "the GPU kernel in function '" << name
                     << "' cannot have the name '" << name << "' in "
                     << language
                     << ", because the GPU code calls a function "
                        "with that name";
      return failure();
    }

    // A function that returns a tensor through a buffer of the caller has
    // that buffer as its first argument, before the declared parameters.
    int64_t offset = static_cast<int64_t>(fn.getNumArguments()) - names.size();
    llvm::json::Array params;
    for (auto [i, argIndex] : llvm::enumerate(paramOf.asArrayRef())) {
      int64_t k = argIndex - offset;
      if (argIndex == -2) {
        // Code after a nest of blocks counts the passes that ended, one u32 for
        // each group. The caller zeroes the count before the first launch, and
        // the last pass of each group sets it back to 0.
        params.push_back(
            llvm::json::Object{{"name", "arrivals"},
                               {"kind", "arrivals"},
                               {"element", "i32"},
                               {"rank", 1},
                               {"words", msl ? 4 : 5},
                               {"zero_before_first_launch", true}});
        continue;
      }
      if (argIndex < 0 || k < 0) {
        emitError(loc) << "the GPU kernel in function '" << name
                       << "' uses a value that is not a parameter of '" << name
                       << "'. A kernel that " << flag
                       << " writes gets its inputs only from the parameters of "
                          "its function";
        return failure();
      }
      StringRef vxType = cast<StringAttr>(types[k]).getValue();
      llvm::json::Object p{{"name", cast<StringAttr>(names[k]).getValue()},
                           {"type", vxType},
                           {"mutable", vxType.starts_with("&mut ")}};
      Type t = f.getArgumentTypes()[i];
      std::string element;
      llvm::raw_string_ostream os(element);
      if (auto m = dyn_cast<MemRefType>(t)) {
        m.getElementType().print(os);
        p["kind"] = "tensor";
        p["element"] = element;
        p["rank"] = m.getRank();
        p["words"] = (msl ? 2 : 3) + 2 * m.getRank();
      } else if (isa<IntegerType, FloatType, IndexType>(t)) {
        t.print(os);
        p["kind"] = "scalar";
        p["element"] = element;
        p["words"] = msl && t.isInteger(64) ? 2 : 1;
      } else {
        emitError(loc) << "the GPU kernel in function '" << name
                       << "' has a parameter of type " << t << ", which "
                       << flag << " cannot describe";
        return failure();
      }
      params.push_back(std::move(p));
    }
    SymbolTable::setSymbolName(f, name);
    // A json value keeps a reference to a StringRef, and the name of an
    // instance lives only in this loop, so the entry gets copies.
    llvm::json::Object entry{{"name", name.str()},
                             {"params", std::move(params)}};
    if (function != name)
      entry["function"] = function.str();
    // A launch of this kernel passes this many bytes of dynamic shared memory.
    if (auto bytes = f->getAttrOfType<IntegerAttr>("vx.dynamic_shared"))
      entry["dynamic_shared_bytes"] = bytes.getInt();
    // The launch shape that the program set (#252): each size is a parameter
    // of the kernel, by name, or a number.
    if (auto grid = kernel->getAttrOfType<StringAttr>("vx.launch_grid")) {
      auto texts = kernel->getAttrOfType<ArrayAttr>("vx.launch_text");
      bool failedSize = false;
      auto sizes = [&](StringRef text) {
        llvm::json::Array out;
        SmallVector<StringRef> items;
        text.split(items, ',');
        for (StringRef item : items) {
          int64_t n = 0;
          if (item.consume_front("$")) {
            item.getAsInteger(10, n);
            StringRef text = cast<StringAttr>(texts[n]).getValue();
            bool isParam = llvm::any_of(names, [&](Attribute a) {
              return cast<StringAttr>(a).getValue() == text;
            });
            if (text.empty())
              failedSize = true;
            else if (isParam)
              out.push_back(llvm::json::Object{{"param", text}});
            else
              out.push_back(llvm::json::Object{{"computed", text}});
          } else {
            item.getAsInteger(10, n);
            out.push_back(n);
          }
        }
        return out;
      };
      llvm::json::Array block = sizes(
          kernel->getAttrOfType<StringAttr>("vx.launch_block").getValue());
      llvm::json::Array gridSizes = sizes(grid.getValue());
      if (failedSize) {
        emitError(loc)
            << "the GPU kernel in function '" << name
            << "' has a launch size that " << flag
            << " cannot describe. A size can come from parameters and "
               "numbers, with + - * / and %";
        return failure();
      }
      // The count of a group has one element for each block of the first axis.
      if (auto length = kernel->getAttrOfType<StringAttr>("vx.arrivals")) {
        llvm::json::Value elements = length.getValue() == "one"
                                         ? llvm::json::Value(1)
                                         : llvm::json::Value(nullptr);
        if (length.getValue() == "axis0" && !gridSizes.empty())
          elements = gridSizes[0];
        if (elements.kind() == llvm::json::Value::Null) {
          emitError(loc) << "the GPU kernel in function '" << name
                         << "' has code of a group whose outer loop of blocks "
                            "does not go over the whole first axis. For "
                         << flag << ", write it `for h in 0..n across blocks`";
          return failure();
        }
        if (llvm::json::Array *ps = entry.getArray("params"))
          for (llvm::json::Value &p : *ps)
            if (auto *o = p.getAsObject();
                o && o->getString("kind") == "arrivals")
              (*o)["elements"] = elements;
      }
      llvm::json::Object launch{{"grid", std::move(gridSizes)},
                                {"block", std::move(block[0])}};
      // A loop of blocks steps over the grid, so a smaller grid is correct.
      if (kernel->hasAttr("vx.across"))
        launch["grid_loops"] = true;
      entry["launch"] = std::move(launch);
    }
    kernels.push_back(std::move(entry));
  }
  return kernels;
}

/// The kernels of a device module, named for a message that has to say which
/// image it is about: "kernel `k`", or "kernels `a` and `b`" when one image was
/// compiled for several.
static std::string namedKernels(gpu::GPUModuleOp m) {
  SmallVector<StringRef> names;
  m.walk([&](gpu::GPUFuncOp f) { names.push_back(f.getName()); });
  assert(!names.empty() && "a device module with no kernel has no image");
  std::string text = names.size() == 1 ? "kernel " : "kernels ";
  for (auto [i, name] : llvm::enumerate(names)) {
    if (i)
      text += i + 1 == names.size() ? " and " : ", ";
    text += "`" + name.str() + "`";
  }
  return text;
}

struct ConvertVxToLLVMPass
    : public PassWrapper<ConvertVxToLLVMPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ConvertVxToLLVMPass)

  llvm::StringRef getArgument() const override { return "vx-to-llvm"; }

  llvm::StringRef getDescription() const override {
    return "Lowers remaining Vx dialect operations to standard/LLVM dialects";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect, arith::ArithDialect,
                    vector::VectorDialect>();
  }

  void runOnOperation() override {
    // The device copy is compiled and then dropped before the host does its own
    // conversion.
    //
    // `convert-vx-to-standard` gives every GPU kernel a `gpu.func` beside its
    // `vx.kernel`, for a device backend to compile. An unconsumed `gpu.module`
    // reaching this pass is not inert: there is no conversion for it, so the
    // whole module fails to lower and every program with a GPU placement stops
    // compiling. Which is what happened when the emission first landed: seven
    // backend tests, llama2 among them, on a change that was supposed to add
    // something unused.
    //
    // So it is compiled here and then dropped. Compiled here because this is
    // the last point at which it exists -- and dropped rather than never
    // emitted, so the kernel is still visible in the IR between the two passes
    // (`--pass-pipeline=builtin.module(convert-vx-to-standard)` shows it, which
    // is what an out-of-compiler transcription of this pipeline reads).
    SmallVector<gpu::GPUModuleOp> deviceModules;
    getOperation().walk(
        [&](gpu::GPUModuleOp m) { deviceModules.push_back(m); });

    // `--emit-ptx` and `--emit-msl` set this attribute. The driver then writes
    // the image and the description of its kernels, and makes no program.
    ModuleOp module = getOperation();
    bool exporting = module->hasAttr("vx.export_kernels");
    assert((!exporting || deviceModules.size() <= 1) &&
           "the GPU kernels of a module are in one gpu.module");

    // Which kernel each `gpu.func` is the copy of, so the image step asks the
    // same `pipelineOfKernel` the gate did. Only when there is a device module:
    // this walks the whole program, and most have nothing placed on a device.
    llvm::StringMap<vx::KernelOp> kernelsByName;
    if (!deviceModules.empty())
      getOperation().walk(
          [&](vx::KernelOp k) { kernelsByName[k.getSymName()] = k; });

    llvm::StringMap<DeviceImage> deviceImages;
    llvm::StringMap<int64_t> dynamicShared;
    llvm::SmallSetVector<int32_t, 2> appleGpuTopologies;
    for (gpu::GPUModuleOp m : deviceModules) {
      // One image per module, and every kernel in it is an entry point: a
      // loader takes the module and then asks for a function by name. So the
      // kernels have to agree on the pipeline that produces that image.
      //
      // Before `nameKernelsForExport`, which renames each `gpu.func` to the PTX
      // name of the function that holds it: the copy is found by its
      // `vx.kernel` name, and after that rename the two no longer match.
      std::optional<DevicePipeline> pipeline;
      vx::KernelOp disagrees; // the first kernel that asks for another pipeline
      llvm::SmallSetVector<int32_t, 2> topologies;
      WalkResult walk = m.walk([&](gpu::GPUFuncOp f) -> WalkResult {
        auto it = kernelsByName.find(f.getName());
        // A `gpu.func` here is the copy of a `vx.kernel` of the same name: the
        // outliner leaves the kernel behind when it makes one. Hand-written IR
        // reaches this pass with a `gpu.func` of its own, so a name that is not
        // here is refused rather than asserted on.
        if (it == kernelsByName.end()) {
          f.emitError("this gpu.func has no vx.kernel of the same name, so "
                      "there is no pipeline to compile it with");
          return WalkResult::interrupt();
        }
        const DevicePipeline p = pipelineOfKernel(it->second);
        // The gate gives a kernel with no pipeline no device copy, so a copy
        // whose kernel answers `None` means the two answers have disagreed.
        assert(p != DevicePipeline::None &&
               "a kernel with no device pipeline got a device copy");
        topologies.insert(static_cast<int32_t>(it->second.getTopology()));
        if (!pipeline)
          pipeline = p;
        else if (*pipeline != p && !disagrees)
          disagrees = it->second;
        return WalkResult::advance();
      });
      if (walk.wasInterrupted()) {
        signalPassFailure();
        return;
      }
      if (disagrees) {
        const DevicePipeline other = pipelineOfKernel(disagrees);
        // On the `vx.kernel` rather than on the module: the module's location
        // is the whole program, the kernel's is the `spawn` that asked for the
        // other architecture.
        disagrees.emitError()
            << "this kernel is compiled for " << archNameOfPipeline(other)
            << ", and another kernel is compiled for "
            << archNameOfPipeline(*pipeline)
            << ". Kernels for two GPU architectures in one program are not "
               "supported yet.";
        signalPassFailure();
        return;
      }
      if (!pipeline) {
        // No `gpu.func` in this module is the copy of a kernel Vx compiled for
        // a device. Hand-written IR reaches this pass with a device module of
        // its own (`vx-opt --vx-to-llvm`), so this is refused rather than
        // asserted on.
        m.emitError("this device module holds no kernel that Vx compiled for a "
                    "device, so there is no pipeline to compile it with");
        signalPassFailure();
        return;
      }

      // `--emit-ptx` and `--emit-msl` write a text image and the manifest of
      // its kernels. A SPIR-V image is binary and has no file of its own yet,
      // so this arm leaves it unexported rather than writing its bytes into a
      // text file.
      const bool exportingText =
          exporting && *pipeline != DevicePipeline::Spirv;
      llvm::json::Array exported;
      if (exportingText) {
        FailureOr<llvm::json::Array> kernels =
            nameKernelsForExport(module, m, *pipeline);
        if (failed(kernels)) {
          signalPassFailure();
          return;
        }
        exported = std::move(*kernels);
      }
      // `--emit-ptx` and `--emit-msl` write one image with every kernel in
      // it. Otherwise each kernel gets an image of its own, with only the code
      // that it uses: each payload carries its image, and one shared image
      // would make a program of N kernels carry N copies of all N.
      std::string error;
      SmallVector<SpirvKernelRefusal> refused;
      DeviceImage image;
      llvm::StringMap<DeviceImage> ownImages;
      switch (*pipeline) {
      case DevicePipeline::Nvptx:
        if (exportingText)
          image = deviceImageOf(m, error);
        else
          ownImages = nvptxImagesOf(m, error);
        break;
      case DevicePipeline::Metal:
        expandBf16Conversions(m);
        if (exportingText)
          image = DeviceImage{"msl", mslImageOf(m, error)};
        else
          for (auto &msl : mslImagesOf(m, error))
            ownImages[msl.getKey()] =
                DeviceImage{"msl", std::move(msl.getValue())};
        break;
      case DevicePipeline::Spirv:
        expandBf16Conversions(m);
        ownImages = spirvImagesOf(m, refused);
        break;
      case DevicePipeline::None:
        llvm_unreachable("the pipeline was checked to be present above");
      }
      // This one says that there is an image at all.
      if (!ownImages.empty())
        image = ownImages.begin()->second;
      // An NVPTX or Apple GPU refusal is fatal, and so is one that
      // `--emit-ptx` or `--emit-msl` asked for. The program placed a kernel
      // on that device, and carrying on produces a program that compiles,
      // dispatches, and is then refused at the far end for a reason that
      // does not name the cause -- the kernel is missing. The compile is the
      // place where the cause is still legible.
      if (image.bytes.empty() && *pipeline != DevicePipeline::Spirv) {
        m.emitError("cannot compile ") << namedKernels(m) << ": " << error;
        signalPassFailure();
        return;
      }
      // A SPIR-V kernel that is not in the image keeps the host path the
      // program already has: the host copy runs, and the warning names the
      // reason in the same words the check before the conversion uses. A
      // kernel in `refused` is left out of the image, and when there is no
      // image, every kernel is left out.
      llvm::StringMap<std::string> reasons;
      for (const SpirvKernelRefusal &r : refused)
        reasons[r.kernel] = r.reason;
      auto inImage = [&](gpu::GPUFuncOp f) {
        return !image.bytes.empty() && !reasons.contains(f.getName());
      };
      auto cannotBecomeAnImage = [&](vx::KernelOp kernel) {
        std::string text = regionInWords(kernel) + " cannot become a `" +
                           archNameOfPipeline(*pipeline).str() +
                           "` device image: ";
        auto own = reasons.find(kernel.getSymName());
        if (own != reasons.end())
          return text + own->second;
        assert(!error.empty() && "a kernel with no image has a reason");
        return text + error;
      };
      // The host path is safe only while the kernel's operands are host
      // memory. A value transferred into a space declared `managed: explicit`
      // is not, and running on it would read device memory where the host
      // cannot. The spawn is a `vx.launch` by now, so the check asks the
      // launch's operands -- every launch of the kernel, because inlining can
      // copy a function that holds one.
      llvm::StringMap<SmallVector<vx::LaunchOp>> launchesByName;
      module.walk([&](vx::LaunchOp l) {
        launchesByName[l.getCalleeAttr().getValue()].push_back(l);
      });
      bool unreadableOperands = false;
      m.walk(
          [&](gpu::GPUFuncOp f) {
            vx::KernelOp kernel = kernelsByName.lookup(f.getName());
            if (!kernel || inImage(f))
              return;
            vx::TransferOp xfer = nullptr;
            for (vx::LaunchOp launch : launchesByName.lookup(f.getName()))
              if ((xfer = captureTheHostCannotRead(kernel.getBody(),
                                                   launch.getOperands())))
                break;
            if (!xfer)
              return;
            kernel.emitError()
                << cannotBecomeAnImage(kernel)
                << ".\n  This region's operands are in '"
                << spaceOfTransfer(xfer)
                << "', declared `managed: explicit` -- memory the host cannot "
                   "read, so running the region on the host instead would read "
                   "device memory there.\n"
                << "  Change the region so that the target can compile it, or "
                   "keep its operands in a space the host can read.";
            unreadableOperands = true;
          });
      if (unreadableOperands) {
        signalPassFailure();
        return;
      }
      // The kernel name -- already the payload blob's first field -- is what
      // selects the entry in the image.
      m.walk([&](gpu::GPUFuncOp f) {
        if (!inImage(f)) {
          if (vx::KernelOp kernel = kernelsByName.lookup(f.getName()))
            kernel.emitWarning() << cannotBecomeAnImage(kernel)
                                 << ". It will run on the host instead.";
          return;
        }
        deviceImages[f.getName()] =
            exportingText ? image : ownImages.lookup(f.getName());
        if (auto bytes = f->getAttrOfType<IntegerAttr>("vx.dynamic_shared"))
          dynamicShared[f.getName()] = bytes.getInt();
      });
      if (image.bytes.empty())
        continue;
      if (*pipeline == DevicePipeline::Metal)
        appleGpuTopologies.insert(topologies.begin(), topologies.end());
      if (exportingText) {
        std::string target = *pipeline == DevicePipeline::Metal
                                 ? std::string("applegpu")
                                 : deviceChip(m);
        for (llvm::json::Value &kernel : exported) {
          llvm::json::Object *entry = kernel.getAsObject();
          std::optional<StringRef> name = entry->getString("name");
          if (name && image.waits.contains(*name))
            (*entry)["waits_for_earlier_kernels"] = true;
        }
        llvm::json::Object manifest{{"target", target},
                                    {"kernels", std::move(exported)}};
        std::string text;
        llvm::raw_string_ostream os(text);
        os << llvm::formatv("{0:2}", llvm::json::Value(std::move(manifest)));
        module->setAttr(*pipeline == DevicePipeline::Metal ? "vx.exported_msl"
                                                           : "vx.exported_ptx",
                        StringAttr::get(&getContext(), image.bytes));
        module->setAttr("vx.exported_kernels",
                        StringAttr::get(&getContext(), text));
      }
    }

    for (gpu::GPUModuleOp m : deviceModules)
      m.erase();

    // A function that only GPU code calls can hold GPU ops that the CPU
    // cannot run, such as `gpu.shuffle`. Its device copy went with the device
    // module. On the host, only the host copy of a kernel calls it, and that
    // copy runs only when no GPU runs the kernel. So the host copy of such a
    // function stops the program with a message. A function that host code
    // calls keeps its GPU ops, and translation still fails on them.
    {
      ModuleOp module = getOperation();
      // A GPU op is a `gpu` or `nvvm` op, or a call of an `llvm.nvvm.`
      // intrinsic, as `mlir!` can write. The CPU code generator takes none.
      auto holdsGpuOps = [](func::FuncOp f) {
        WalkResult r = f.walk([](Operation *op) {
          Dialect *d = op->getDialect();
          bool gpu =
              d && (d->getNamespace() == "gpu" || d->getNamespace() == "nvvm");
          if (auto call = dyn_cast<LLVM::CallIntrinsicOp>(op))
            gpu |= call.getIntrin().starts_with("llvm.nvvm.");
          return gpu ? WalkResult::interrupt() : WalkResult::advance();
        });
        return r.wasInterrupted();
      };
      // The functions that only kernel bodies reach: each use is in a kernel
      // or in another such function. A function that nothing calls counts
      // too, so that an unused helper neither keeps its GPU ops nor makes a
      // helper that it calls look like host code. `main` and a `pub fn` do
      // not count: code outside the module can call them on the CPU.
      //
      // The users of each function come from one walk of the module body.
      // `getSymbolUses(f, module)` walks that same region for one function,
      // so a call for each function in each round takes quadratic time.
      // `getSymbolUses(module)` finds nothing: it does not walk into the
      // module, because a module is a symbol table. When `uses` is missing,
      // an op that may be an unknown symbol table can hide uses, so no
      // function counts.
      std::optional<SymbolTable::UseRange> uses =
          SymbolTable::getSymbolUses(&module.getBodyRegion());
      llvm::DenseMap<StringAttr, SmallVector<Operation *, 4>> usersByName;
      if (uses)
        for (const SymbolTable::SymbolUse &use : *uses)
          usersByName[use.getSymbolRef().getRootReference()].push_back(
              use.getUser());
      auto usersOf = [&](Operation *f) -> ArrayRef<Operation *> {
        auto it = usersByName.find(SymbolTable::getSymbolName(f));
        if (it == usersByName.end())
          return {};
        return it->second;
      };
      llvm::SmallPtrSet<Operation *, 8> kernelOnly;
      for (func::FuncOp f : module.getOps<func::FuncOp>())
        if (!f.isExternal() && f.getSymName() != "main" &&
            !f->hasAttr("vx.pub"))
          kernelOnly.insert(f);
      for (bool changed = true; changed;) {
        changed = false;
        for (Operation *f :
             SmallVector<Operation *>(kernelOnly.begin(), kernelOnly.end())) {
          bool onlyKernels = uses.has_value();
          for (Operation *user : usersOf(f)) {
            if (user->getParentOfType<vx::KernelOp>())
              continue;
            auto caller = user->getParentOfType<func::FuncOp>();
            if (!caller || !kernelOnly.contains(caller))
              onlyKernels = false;
          }
          if (!onlyKernels) {
            kernelOnly.erase(f);
            changed = true;
          }
        }
      }
      // Of those, the ones that hold GPU ops or call one that does. So the
      // message names the function the program wrote, not an `mlir!` block.
      // An `mlir!` block with `threads` is one too: every thread of a
      // threadgroup runs it together.
      llvm::SmallPtrSet<Operation *, 8> gpuOnly;
      for (Operation *f : kernelOnly)
        if (holdsGpuOps(cast<func::FuncOp>(f)) ||
            f->hasAttr("vx.threadgroup_block"))
          gpuOnly.insert(f);
      for (bool changed = true; changed;) {
        changed = false;
        for (Operation *f :
             SmallVector<Operation *>(gpuOnly.begin(), gpuOnly.end()))
          for (Operation *user : usersOf(f)) {
            auto caller = user->getParentOfType<func::FuncOp>();
            if (caller && kernelOnly.contains(caller) &&
                gpuOnly.insert(caller).second)
              changed = true;
          }
      }
      for (Operation *op : gpuOnly) {
        auto f = cast<func::FuncOp>(op);
        f.getBody().dropAllReferences();
        f.getBody().getBlocks().clear();
        Block *entry = f.addEntryBlock();
        OpBuilder b = OpBuilder::atBlockEnd(entry);
        Location loc = f.getLoc();
        // To stderr with `write`, because `abort` does not flush stdout.
        std::string text = ("vx: '" + f.getSymName() +
                            "' runs only on a GPU, but no GPU ran the kernel "
                            "that calls it, so the CPU did\n")
                               .str();
        if (auto at = f->getAttrOfType<StringAttr>("vx.threadgroup_block"))
          text = ("vx: the `mlir!` block with `threads` at " + at.getValue() +
                  " runs only on a GPU, but no GPU ran its kernel, so the CPU "
                  "did\n")
                     .str();
        writeHostError(b, loc, module, "__vx_gpu_only_" + f.getSymName(), text);
        stopHost(b, loc, module);
      }
    }

    // What remains after the device copy leaves is HOST code -- including the
    // host clone of every kernel body, which KernelOpLowering below inlines
    // into an ordinary func.func that the CPU fallback runs on ONE thread. The
    // gpu ops a kernel body can carry (the builtin SMEM barrier, a user
    // lowering's raw::barrier()/lane()/lanes(), #353) mean this on one
    // thread: the thread id is 0, the block has one thread, and a barrier over
    // one thread orders nothing. Lower them to exactly that here -- the host
    // ConversionTarget below has no gpu story, and the device copy already
    // took its own copy of the body.
    //
    // Scoped to `vx.kernel` bodies, NOT the whole module. A `gpu` op elsewhere
    // is one the user wrote (an `mlir!` block lowers to an ordinary function),
    // and folding that would be this compiler quietly rewriting hand-written
    // code: before this was scoped, `mlir!{ gpu.block_dim x }` stopped failing
    // to translate and started silently returning 1. A gpu op the compiler did
    // not put there still reaches LLVM translation and still fails loudly,
    // which is the right outcome for something nothing here knows how to lower.
    //
    // An `across` loop of blocks starts at the block id and steps by the grid
    // size, so the host workers can share its blocks: worker w of W runs blocks
    // w, w + W, ... of axis x, and the lanes of each block in order. The other
    // axes have one block, the first. Each launch of such a kernel says
    // `host_blocks=1` (`vx_host_worker_count_for` in runtime/vx_host_call.h).
    llvm::StringSet<> sharing;
    module.walk([&](vx::KernelOp kernel) {
      if (!kernel->hasAttr("vx.across"))
        return;
      bool id = false, count = false;
      kernel.walk([&](gpu::BlockIdOp o) {
        id |= o.getDimension() == gpu::Dimension::x;
      });
      kernel.walk([&](gpu::GridDimOp o) {
        count |= o.getDimension() == gpu::Dimension::x;
      });
      if (id && count)
        sharing.insert(kernel.getSymName());
    });
    func::FuncOp workerId, workerCount;
    if (!sharing.empty()) {
      workerId = declareHostWorkerQuery(module, "vx_host_worker_id");
      workerCount = declareHostWorkerQuery(module, "vx_host_worker_count");
      module.walk([&](vx::LaunchOp launch) {
        if (sharing.contains(launch.getCalleeAttr().getValue()))
          launch->setAttr("vx.host_blocks", UnitAttr::get(module.getContext()));
      });
    }

    // A region the frontend proved has disjoint iterations can be shared out
    // across host workers. Single-level only for now: a two-level region maps
    // blocks and threads onto a launch shape, and what a host worker should own
    // there is a separate question from this one. Each launch of a split kernel
    // says `host_split=1`. This runs before the conversion, which lowers a
    // launch without a look at its kernel.
    llvm::StringSet<> hostSplit;
    module.walk([&](vx::KernelOp kernel) {
      if (kernel->hasAttr("vx_parallel_trip") &&
          !kernel->hasAttr("vx_parallel_two_level") &&
          !sharing.contains(kernel.getSymName()) &&
          splitOuterLoopAcrossWorkers(kernel))
        hostSplit.insert(kernel.getSymName());
    });
    if (!hostSplit.empty()) {
      module.walk([&](vx::LaunchOp launch) {
        if (hostSplit.contains(launch.getCalleeAttr().getValue()))
          launch->setAttr("vx.host_split", UnitAttr::get(module.getContext()));
      });
    }

    getOperation().walk([&](vx::KernelOp kernel) {
      kernel.walk([&](gpu::ThreadIdOp t) {
        OpBuilder b(t);
        Value zero = b.create<arith::ConstantOp>(t.getLoc(), b.getIndexAttr(0));
        t.getResult().replaceAllUsesWith(zero);
        t.erase();
      });
      kernel.walk([&](gpu::BlockDimOp d) {
        OpBuilder b(d);
        Value one = b.create<arith::ConstantOp>(d.getLoc(), b.getIndexAttr(1));
        d.getResult().replaceAllUsesWith(one);
        d.erase();
      });
      bool share = sharing.contains(kernel.getSymName());
      // The block id or the grid size of axis x from the worker, else `value`.
      auto blocks = [&](OpBuilder &b, Location loc, gpu::Dimension axis,
                        func::FuncOp query, int64_t value) -> Value {
        if (!share || axis != gpu::Dimension::x)
          return b.create<arith::ConstantOp>(loc, b.getIndexAttr(value));
        Value v = func::CallOp::create(b, loc, query).getResult(0);
        return arith::IndexCastOp::create(b, loc, b.getIndexType(), v);
      };
      kernel.walk([&](gpu::BlockIdOp id) {
        OpBuilder b(id);
        id.getResult().replaceAllUsesWith(
            blocks(b, id.getLoc(), id.getDimension(), workerId, 0));
        id.erase();
      });
      kernel.walk([&](gpu::GridDimOp d) {
        OpBuilder b(d);
        d.getResult().replaceAllUsesWith(
            blocks(b, d.getLoc(), d.getDimension(), workerCount, 1));
        d.erase();
      });
      kernel.walk([](gpu::BarrierOp bar) { bar.erase(); });
    });

    ConversionTarget target(getContext());
    target.addLegalDialect<LLVM::LLVMDialect>();
    // A lane op is illegal, so that `LaneOpLowering` expands it.
    target.addDynamicallyLegalDialect<vx::VxDialect>(
        [](Operation *op) { return !isa<vx::LaneOpInterface>(op); });
    target.addLegalDialect<arith::ArithDialect>();
    // `expandLookup` leaves these for convert-vector-to-llvm.
    target.addLegalOp<vector::ExtractOp, vector::InsertOp>();
    target.addLegalDialect<func::FuncDialect>();
    target.addLegalDialect<memref::MemRefDialect>();
    target.addLegalDialect<scf::SCFDialect>();
    target.addLegalDialect<cf::ControlFlowDialect>();
    target.addLegalDialect<async::AsyncDialect>();
    target.addLegalOp<UnrealizedConversionCastOp>();
    // A device transfer reaches this stage unlowered by design (the standard
    // stage defers it); marking it illegal is what makes the pattern run. Host
    // transfers were already lowered there, so none should be left.
    target.addIllegalOp<vx::TransferOp>();
    target.addIllegalOp<vx::FreeOp>();
    target.addIllegalOp<vx::AllocOp>();
    target.addIllegalOp<vx::LaunchOp>();
    target.addIllegalOp<vx::KernelOp>();
    target.addIllegalOp<vx::ReturnOp>();
    // Erased on the host path (the device clone already swapped its copy for
    // gpu.barrier); illegal so partial conversion actually applies the
    // pattern rather than letting the op leak to mlir-translate, which does
    // not know the vx dialect (Vx#379).
    target.addIllegalOp<vx::BarrierOp>();
    target.addIllegalOp<vx::SubgroupScheduleBarrierOp>();
    target.addIllegalOp<vx::LookupOp, vx::LookupOrZeroOp>();
    target.addIllegalOp<vx::RsqrtEstimateOp>();
    target.addIllegalOp<vx::CtSelectOp, vx::CtBarrierOp>();

    LLVMTypeConverter typeConverter(&getContext());
    RewritePatternSet patterns(&getContext());
    patterns.add<LaunchOpLowering>(typeConverter, &getContext(), &deviceImages,
                                   &dynamicShared);
    patterns.add<TransferToPluginLowering>(typeConverter, &getContext());
    patterns.add<FreeOpLowering>(typeConverter, &getContext());
    patterns.add<AllocOpLowering>(typeConverter, &getContext());
    patterns.add<KernelOpLowering>(&getContext());
    patterns.add<ReturnOpLowering>(&getContext());
    patterns.add<BarrierOpLowering>(&getContext());
    patterns.add<SubgroupScheduleBarrierOpLowering>(&getContext());
    patterns
        .add<LookupLowering<vx::LookupOp>, LookupLowering<vx::LookupOrZeroOp>>(
            &getContext());
    patterns.add<RsqrtEstimateOpLowering>(&getContext());
    patterns.add<CtSelectOpLowering, CtBarrierOpLowering>(&getContext());
    patterns.add<LaneOpLowering>(&getContext());

    adoptDeclaredRuntimeFns(getOperation());
    markArrivalCounts(getOperation());
    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns)))) {
      signalPassFailure();
      return;
    }
    declareLocalDevices(getOperation());
    waitBeforeReturningToC(getOperation(), appleGpuTopologies.getArrayRef());
    waitBeforeCGetsADevicePointer(getOperation(),
                                  appleGpuTopologies.getArrayRef());
    checkPackedTensorArguments(getOperation());
  }
};

// Move a small heap buffer onto the stack, in a function where nothing can
// carry a buffer out of sight of the escape analysis.
//
// `promote-buffers-to-stack` decides that a buffer stays inside its function by
// following it through views and returns. It does not follow it through a
// `builtin.unrealized_conversion_cast`, which is how a tensor becomes the field
// of a struct, or into memory with a `memref.store`. A function that built a
// small tensor and returned it inside a struct therefore got the tensor on its
// own stack, and the struct it returned pointed into a dead frame: a second
// call overwrote the first one's values.
//
// So upstream's pass runs only on a function with neither, and a function that
// has one keeps its buffers on the heap, as it did before promotion existed.
// That costs a leak, which #642's deallocation deals with, never a wrong
// answer.
struct PromoteBuffersToStackPass
    : public PassWrapper<PromoteBuffersToStackPass,
                         OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PromoteBuffersToStackPass)

  llvm::StringRef getArgument() const override {
    return "vx-promote-buffers-to-stack";
  }

  llvm::StringRef getDescription() const override {
    return "Moves small heap buffers to the stack, in functions where no "
           "buffer "
           "can leave through a cast or a store";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, LLVM::LLVMDialect,
                    memref::MemRefDialect>();
  }

  // Why buffers in this function must stay on the heap, or null if they need
  // not.
  static const char *reasonToKeepOnHeap(func::FuncOp func) {
    const char *reason = nullptr;
    auto isMemRef = [](Type t) { return isa<BaseMemRefType>(t); };
    // A parameter is never a buffer that this function allocates.
    auto isLocalMemRef = [&](Value v) {
      auto arg = dyn_cast<BlockArgument>(v);
      return isMemRef(v.getType()) &&
             !(arg && arg.getOwner() == &func.getBody().front());
    };
    func.walk([&](Operation *op) {
      if (isa<UnrealizedConversionCastOp>(op) &&
          llvm::any_of(op->getOperands(), isLocalMemRef))
        reason = "a buffer is converted into a value the analysis cannot "
                 "follow, such as a struct field";
      else if (auto store = dyn_cast<memref::StoreOp>(op);
               store && isMemRef(store.getValueToStore().getType()))
        reason = "a buffer is stored into memory";
      return reason ? WalkResult::interrupt() : WalkResult::advance();
    });
    return reason;
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    if (reasonToKeepOnHeap(func))
      return;
    if (func->getParentOfType<ModuleOp>()->hasAttr("vx.drops")) {
      IRRewriter rewriter(func.getContext());
      promoteOwnedBuffers(func.getBody(), rewriter);
      return;
    }
    OpPassManager pm(func::FuncOp::getOperationName());
    if (failed(parsePassPipeline(
            "promote-buffers-to-stack{max-alloc-size-in-bytes=4096}", pm))) {
      signalPassFailure();
      return;
    }
    if (failed(runPipeline(pm, func)))
      signalPassFailure();
  }
};

// Run `affine-loop-fusion` and `affine-loop-tile` only where they are sound.
//
// Both decide which loops depend on each other by comparing memref values, with
// no alias analysis: two different values are taken to be two different
// buffers. A buffer read through a `reinterpret_cast` view is a second value,
// so fusion moved the loops that computed a matrix below the reads of its rows,
// and the program printed uninitialized memory.
//
// So they run only in a function where every buffer is a fresh allocation, a
// global, or an argument that is `noalias` (a `&mut`) or `readonly` (a `&`: two
// of these may alias, but nothing writes through them). A buffer that is
// viewed, cast, turned into a pointer or stored into memory skips the function.
//
// Fusion also looks at one block at a time. So a buffer that a loop uses, and
// that another block reads or writes, skips the function too.
struct FuseAndTileLoopsPass
    : public PassWrapper<FuseAndTileLoopsPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FuseAndTileLoopsPass)

  llvm::StringRef getArgument() const override {
    return "vx-fuse-and-tile-loops";
  }

  llvm::StringRef getDescription() const override {
    return "Runs affine loop fusion and tiling in functions where no two "
           "memref values can name the same written buffer";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<affine::AffineDialect, arith::ArithDialect,
                    memref::MemRefDialect>();
  }

  // Why fusion and tiling would be unsound in this function, or null.
  static const char *reasonToSkip(func::FuncOp func) {
    auto isMemRef = [](Type t) { return isa<BaseMemRefType>(t); };
    if (func.isExternal())
      return "the function has no body";
    for (BlockArgument arg : func.getArguments()) {
      if (!isMemRef(arg.getType()))
        continue;
      unsigned i = arg.getArgNumber();
      if (!func.getArgAttr(i, "llvm.noalias") &&
          !func.getArgAttr(i, "llvm.readonly"))
        return "an argument buffer may alias another buffer";
    }
    const char *reason = nullptr;
    func.walk([&](Operation *op) {
      // The entry block's arguments are the function's, checked above.
      for (Region &region : op->getRegions())
        for (Block &block : region)
          if (&block != &func.getBody().front() &&
              llvm::any_of(block.getArgumentTypes(), isMemRef))
            reason = "a buffer is passed between blocks or loop iterations";
      if (!isa<memref::AllocOp, memref::AllocaOp, memref::GetGlobalOp>(op) &&
          llvm::any_of(op->getResultTypes(), isMemRef))
        reason = "a buffer is made from another value, such as a view";
      else if (isa<UnrealizedConversionCastOp,
                   memref::ExtractAlignedPointerAsIndexOp>(op) &&
               llvm::any_of(op->getOperandTypes(), isMemRef))
        reason = "a buffer is turned into a pointer";
      else if (auto store = dyn_cast<memref::StoreOp>(op);
               store && isMemRef(store.getValueToStore().getType()))
        reason = "a buffer is stored into memory";
      else if (isa<memref::AllocOp, memref::AllocaOp>(op) &&
               usedByLoopAndByAnotherBlock(op->getResult(0)))
        reason = "a buffer that a loop uses has a user in another block";
      return reason ? WalkResult::interrupt() : WalkResult::advance();
    });
    if (!reason && fusionWouldCompareAnUnknownAccess(func))
      reason = "a loop next to another loop holds an op that reads or writes "
               "memory, and is no load or store";
    if (!reason && anOpBetweenLoopsUsesABuffer(func))
      reason = "an op between two loops, such as a call, can write a buffer";
    return reason;
  }

  // True if an op between two loop nests of a block takes a buffer and reads
  // or writes memory in a way that fusion does not see, such as a call. Fusion
  // takes such an op to write nothing. It then moved a loop that read a buffer
  // above the call that filled it. Fusion puts a joined loop where one of the
  // loops was, so an op above or below all the loops of its block is safe.
  static bool anOpBetweenLoopsUsesABuffer(func::FuncOp func) {
    auto isMemRef = [](Type t) { return isa<BaseMemRefType>(t); };
    WalkResult result = func.walk([&](Block *block) {
      Operation *lastLoop = nullptr;
      for (Operation &op : *block)
        if (isa<affine::AffineForOp>(op))
          lastLoop = &op;
      bool loopAbove = false;
      for (Operation &op : *block) {
        if (&op == lastLoop)
          break;
        if (isa<affine::AffineForOp>(op)) {
          loopAbove = true;
          continue;
        }
        if (!loopAbove)
          continue;
        WalkResult inner = op.walk([&](Operation *nested) {
          // Each check gets a token, see `addTokens`.
          if (isCheck(nested) || fusionKnowsTheBuffer(nested) ||
              llvm::none_of(nested->getOperandTypes(), isMemRef))
            return WalkResult::advance();
          return WalkResult::interrupt();
        });
        if (inner.wasInterrupted())
          return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    return result.wasInterrupted();
  }

  // True if fusion would compare a loop nest that holds an op that reads or
  // writes memory, and is no load or store. Fusion compares the loop nests of
  // a block with two or more of them. For each read and write it finds the
  // buffer, but it knows how only for a load or a store. Any other op, such as
  // a size check, crashed vxc.
  static bool fusionWouldCompareAnUnknownAccess(func::FuncOp func) {
    WalkResult result = func.walk([](Block *block) {
      auto loops = block->getOps<affine::AffineForOp>();
      if (loops.empty() || llvm::hasSingleElement(loops))
        return WalkResult::advance();
      for (affine::AffineForOp loop : loops)
        if (loop.walk([](Operation *op) {
                  return fusionKnowsTheBuffer(op) ? WalkResult::advance()
                                                  : WalkResult::interrupt();
                })
                .wasInterrupted())
          return WalkResult::interrupt();
      return WalkResult::advance();
    });
    return result.wasInterrupted();
  }

  // False if `op` reads or writes memory, and fusion cannot find the buffer.
  static bool fusionKnowsTheBuffer(Operation *op) {
    if (isa<affine::AffineReadOpInterface, affine::AffineWriteOpInterface,
            memref::LoadOp, memref::StoreOp>(op))
      return true;
    auto effects = dyn_cast<MemoryEffectOpInterface>(op);
    if (!effects)
      return op->hasTrait<OpTrait::HasRecursiveMemoryEffects>() ||
             llvm::none_of(op->getOperandTypes(),
                           [](Type t) { return isa<MemRefType>(t); });
    return !effects.hasEffect<MemoryEffects::Read>() &&
           !effects.hasEffect<MemoryEffects::Write>();
  }

  // True if an `affine.for` in one block uses `buffer`, and another block of
  // the same region has a user of it too.
  //
  // Fusion works on one block at a time, and ignores each user of a buffer
  // that is in another block of the region. It then takes the buffer to be
  // private to the loops of its block: it gives the fused loop a copy of its
  // own and deletes the loop that filled the real buffer.
  static bool usedByLoopAndByAnotherBlock(Value buffer) {
    Region *home = buffer.getParentRegion();
    // For each region from a user out to the region that defines the buffer:
    // the block that leads to the user, and if that block is not the only one.
    llvm::SmallDenseMap<Region *, Block *> blockWithUser;
    llvm::SmallPtrSet<Region *, 4> usedInTwoBlocks;
    // The regions where an `affine.for` with a user is one of the ops of a
    // block. Fusion looks for the other users in these regions only.
    llvm::SmallPtrSet<Region *, 4> withLoop;
    for (Operation *user : buffer.getUsers()) {
      // A dealloc does not read the buffer, and fusion keeps the buffer.
      if (isa<memref::DeallocOp>(user))
        continue;
      for (Operation *op = user; op; op = op->getParentOp()) {
        Block *block = op->getBlock();
        Region *region = block->getParent();
        if (isa<affine::AffineForOp>(op))
          withLoop.insert(region);
        if (blockWithUser.try_emplace(region, block).first->second != block)
          usedInTwoBlocks.insert(region);
        if (region == home)
          break;
      }
    }
    return llvm::any_of(withLoop, [&](Region *region) {
      return usedInTwoBlocks.contains(region);
    });
  }

  // A size check, or any `cf.assert`. The check of an integer division and a
  // bounds check are each a `cf.assert`. A loop above a bounds check can read
  // past the end of a tensor, as a loop above a size check can.
  static bool isCheck(Operation *op) {
    return isa<vx::CheckSameSizeOp, cf::AssertOp>(op);
  }

  // The checks right before `loop`, with ops that have no memory effects
  // between them, such as the ops that compute sizes. Another loop or any
  // other op ends them. `vx-linalg-to-affine-loops` put the loops of a linalg
  // op where the op was, so its checks are among them. A check of other code,
  // such as a plain `assert`, can be among them too.
  static SmallVector<Operation *> checksBefore(affine::AffineForOp loop) {
    SmallVector<Operation *> checks;
    for (Operation *op = loop->getPrevNode(); op; op = op->getPrevNode()) {
      if (isCheck(op))
        checks.push_back(op);
      else if (isa<affine::AffineForOp>(op) || !isMemoryEffectFree(op))
        break;
    }
    return checks;
  }

  // Fusion moves a loop as high as the ops that it depends on let it. A check
  // writes no buffer, so no loop depends on it, and fusion could move the loop
  // of the checked op above its check. The loop then read past the end of a
  // tensor, or divided by zero, before the check stopped the program.
  //
  // So each check gets a buffer of its own, a token. A store to the token goes
  // right after the check, and the innermost loop of the loop nest after the
  // check loads the token. That nest then depends on the store, so fusion
  // cannot move it above the check. The load also keeps another loop from
  // joining the nest above the check. Returns the tokens.
  static SmallVector<Value> addTokens(func::FuncOp func) {
    // Find all the checks first. A store that this function adds after a check
    // would end the search of the next loop.
    SmallVector<std::pair<affine::AffineForOp, SmallVector<Operation *>>> found;
    func.walk([&](affine::AffineForOp loop) {
      SmallVector<Operation *> checks = checksBefore(loop);
      if (checks.empty())
        return;
      // A load in the innermost loop keeps the nest perfect.
      SmallVector<affine::AffineForOp> nest;
      affine::getPerfectlyNestedLoops(nest, loop);
      found.push_back({nest.back(), std::move(checks)});
    });
    SmallVector<Value> tokens;
    for (auto &[innermost, checks] : found) {
      for (Operation *check : checks) {
        OpBuilder b(check->getContext());
        b.setInsertionPointAfter(check);
        Location loc = check->getLoc();
        Value token =
            b.create<memref::AllocaOp>(loc, MemRefType::get({}, b.getI8Type()));
        Value zero = b.create<arith::ConstantIntOp>(loc, b.getI8Type(), 0);
        b.create<memref::StoreOp>(loc, zero, token);
        b.setInsertionPointToStart(innermost.getBody());
        b.create<affine::AffineLoadOp>(loc, token);
        tokens.push_back(token);
      }
    }
    return tokens;
  }

  // Removes each token and its users. Fusion can copy a load of a token into
  // another loop, and each copy is a user too.
  static void removeTokens(ArrayRef<Value> tokens) {
    for (Value token : tokens) {
      for (Operation *user : llvm::make_early_inc_range(token.getUsers())) {
        Operation *value = nullptr;
        if (auto store = dyn_cast<memref::StoreOp>(user))
          value = store.getValueToStore().getDefiningOp();
        user->erase();
        if (value && value->use_empty())
          value->erase();
      }
      token.getDefiningOp()->erase();
    }
  }

  // Runs `pipeline` on `func`. Returns false if it failed.
  bool run(func::FuncOp func, StringRef pipeline) {
    OpPassManager pm(func::FuncOp::getOperationName());
    return succeeded(parsePassPipeline(pipeline, pm)) &&
           succeeded(runPipeline(pm, func));
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    if (reasonToSkip(func))
      return;
    SmallVector<Value> tokens = addTokens(func);
    bool fused = run(func, "affine-loop-fusion");
    removeTokens(tokens);
    if (!fused || !run(func, "affine-loop-tile"))
      signalPassFailure();
  }
};

// Unrolls 4 times each innermost affine loop with a constant trip count.
//
// The upstream `affine-loop-unroll` also unrolls a loop whose trip count is not
// a constant. The loop that it adds for the last iterations starts below the
// lower bound when the upper bound is below it, so an empty loop runs. LLVM can
// unroll such loops later.
struct UnrollLoopsPass
    : public PassWrapper<UnrollLoopsPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(UnrollLoopsPass)

  llvm::StringRef getArgument() const override { return "vx-unroll-loops"; }

  llvm::StringRef getDescription() const override {
    return "Unrolls 4 times each innermost affine loop with a constant trip "
           "count";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<affine::AffineDialect>();
  }

  // Whether the trip count of `loop` is a constant. A negative difference of
  // the bounds does not count, because `getConstantTripCount` reads it as a
  // large unsigned number.
  static bool hasConstantTripCount(affine::AffineForOp loop) {
    AffineMap map;
    SmallVector<Value> operands;
    affine::getTripCountMapAndOperands(loop, &map, &operands);
    if (!map || map.getNumResults() == 0)
      return false;
    return llvm::all_of(map.getResults(), [](AffineExpr result) {
      auto count = dyn_cast<AffineConstantExpr>(result);
      return count && count.getValue() >= 0;
    });
  }

  void runOnOperation() override {
    SmallVector<affine::AffineForOp> loops;
    getOperation().walk([&](affine::AffineForOp loop) {
      bool innermost = !loop.getBody()
                            ->walk([](affine::AffineForOp) {
                              return WalkResult::interrupt();
                            })
                            .wasInterrupted();
      if (innermost && hasConstantTripCount(loop))
        loops.push_back(loop);
    });
    for (affine::AffineForOp loop : loops)
      (void)affine::loopUnrollByFactor(loop, 4);
  }
};

// Raise the loads and stores in affine loops to affine ops, so that loop fusion
// and `affine-scalrep` can see them.
//
// `affine-raise-from-memref` also raises an access in a region of several
// blocks, such as an `scf.execute_region` or the function body, where branches
// run between the blocks. `affine-scalrep` assumes that there are no branches:
// it forwarded a store to a load that a branch could reach without the store.
// So an access goes back to `memref` unless it reaches an `affine.for` through
// regions of one block each.
struct RaiseLoopAccessesPass
    : public PassWrapper<RaiseLoopAccessesPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RaiseLoopAccessesPass)

  llvm::StringRef getArgument() const override {
    return "vx-raise-loop-accesses";
  }

  llvm::StringRef getDescription() const override {
    return "Raises the memref accesses in affine loops, outside any region "
           "with branches, to affine accesses";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<affine::AffineDialect, memref::MemRefDialect>();
  }

  static bool inLoopWithoutBranches(Operation *op) {
    for (Region *region = op->getParentRegion(); region;) {
      if (!region->hasOneBlock())
        return false;
      Operation *parent = region->getParentOp();
      if (isa<affine::AffineForOp>(parent))
        return true;
      if (isa<func::FuncOp>(parent))
        return false;
      region = parent->getParentRegion();
    }
    return false;
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    // An exact signed truncation followed by a cast back to index recovers the
    // counter. Fold it before raising accesses, so a[i] stays an affine access.
    unsigned indexBits = DataLayout::closest(func)
                             .getTypeSizeInBits(IndexType::get(&getContext()))
                             .getFixedValue();
    func.walk([&](arith::IndexCastOp cast) {
      auto trunc = cast.getIn().getDefiningOp<arith::TruncIOp>();
      if (!trunc || !trunc.hasNoSignedWrap())
        return;
      auto wide = trunc.getIn().getDefiningOp<arith::IndexCastOp>();
      if (wide && isa<IntegerType>(wide.getType()) &&
          wide.getType().getIntOrFloatBitWidth() >= indexBits &&
          wide.getIn().getType() == cast.getType()) {
        cast.replaceAllUsesWith(wide.getIn());
        cast.erase();
      }
    });
    OpPassManager pm(func::FuncOp::getOperationName());
    if (failed(parsePassPipeline("affine-raise-from-memref", pm)) ||
        failed(runPipeline(pm, func))) {
      signalPassFailure();
      return;
    }
    SmallVector<Operation *> back;
    func.walk([&](Operation *op) {
      if (isa<affine::AffineLoadOp, affine::AffineStoreOp>(op) &&
          !inLoopWithoutBranches(op))
        back.push_back(op);
    });
    for (Operation *op : back) {
      OpBuilder b(op);
      Location loc = op->getLoc();
      if (auto load = dyn_cast<affine::AffineLoadOp>(op)) {
        auto indices = affine::expandAffineMap(b, loc, load.getAffineMap(),
                                               load.getMapOperands());
        if (!indices) {
          signalPassFailure();
          return;
        }
        Value v = b.create<memref::LoadOp>(loc, load.getMemRef(), *indices);
        load.replaceAllUsesWith(v);
        load.erase();
      } else {
        auto store = cast<affine::AffineStoreOp>(op);
        auto indices = affine::expandAffineMap(b, loc, store.getAffineMap(),
                                               store.getMapOperands());
        if (!indices) {
          signalPassFailure();
          return;
        }
        b.create<memref::StoreOp>(loc, store.getValueToStore(),
                                  store.getMemRef(), *indices);
        store.erase();
      }
    }
  }
};

// Upstream's `expand-strided-metadata` with the same patterns, but with
// `Normal` region simplification, not the default `Aggressive`, which merges
// blocks. A merge of two blocks that differ only in which stack slot they use
// makes one block that takes the slot as an argument, and LLVM then cannot keep
// that slot in registers. Each `?` ends in such a block, so a merge left a
// `Result`-returning function with many slots, too large for LLVM to inline.
struct ExpandStridedMetadataPass
    : public PassWrapper<ExpandStridedMetadataPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ExpandStridedMetadataPass)

  llvm::StringRef getArgument() const override {
    return "vx-expand-strided-metadata";
  }

  llvm::StringRef getDescription() const override {
    return "Upstream's expand-strided-metadata, without block merging";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<affine::AffineDialect, arith::ArithDialect,
                    memref::MemRefDialect>();
  }

  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    memref::populateExpandStridedMetadataPatterns(patterns);
    GreedyRewriteConfig config;
    config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);
    if (failed(
            applyPatternsGreedily(getOperation(), std::move(patterns), config)))
      signalPassFailure();
  }
};

// Runs `pipeline` on each function that has an op of `dialect`, and leaves
// the other functions as they are. It is for a pass that has work to do in few
// functions: `vx-linalg-to-loops`, and `convert-vector-to-llvm`, which also
// merges blocks (see `ExpandStridedMetadataPass`).
struct OnFunctionsUsingPass
    : public PassWrapper<OnFunctionsUsingPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OnFunctionsUsingPass)

  OnFunctionsUsingPass() = default;
  OnFunctionsUsingPass(const OnFunctionsUsingPass &other)
      : PassWrapper(other), nested(other.nested) {}

  llvm::StringRef getArgument() const override {
    return "vx-on-functions-using";
  }

  llvm::StringRef getDescription() const override {
    return "Runs a pipeline on each function that has an op of a dialect";
  }

  LogicalResult initializeOptions(
      StringRef options,
      function_ref<LogicalResult(const Twine &)> errorHandler) override {
    if (failed(Pass::initializeOptions(options, errorHandler)))
      return failure();
    nested = OpPassManager(OpPassManager::Nesting::Implicit);
    if (failed(parsePassPipeline(pipeline, nested)))
      return errorHandler("vx-on-functions-using: the pipeline `" + pipeline +
                          "` does not parse");
    return success();
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    nested.getDependentDialects(registry);
  }

  void runOnOperation() override {
    if (dialect.empty() || pipeline.empty()) {
      getOperation().emitError("vx-on-functions-using needs a dialect and a "
                               "pipeline");
      return signalPassFailure();
    }
    auto inDialect = [&](Operation *op) {
      return op->getName().getDialectNamespace() == dialect;
    };
    // An op of the dialect outside every function would not be lowered.
    WalkResult outside = getOperation()->walk([&](Operation *op) {
      if (inDialect(op) && !op->getParentOfType<FunctionOpInterface>()) {
        op->emitError("vx-on-functions-using: this op is outside every "
                      "function, so `")
            << pipeline << "` would not run on it";
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (outside.wasInterrupted())
      return signalPassFailure();

    SmallVector<FunctionOpInterface> users, others;
    getOperation()->walk<WalkOrder::PreOrder>([&](FunctionOpInterface fn) {
      if (fn->walk([&](Operation *op) {
              return inDialect(op) ? WalkResult::interrupt()
                                   : WalkResult::advance();
            }).wasInterrupted())
        users.push_back(fn);
      else
        others.push_back(fn);
      return WalkResult::skip();
    });
    for (FunctionOpInterface fn : users)
      if (failed(runPipeline(nested, fn)))
        return signalPassFailure();
    // The upstream pass would also fold and remove dead ops in the other
    // functions, as its greedy driver does with no pattern to apply. Do the
    // same, without the block merging. `vx-linalg-to-loops` also applies the
    // canonicalization patterns of `memref.dim` and `affine.apply`. Those do
    // not run here. This is probably harmless: `lower-affine` runs next, and
    // the tests pass.
    GreedyRewriteConfig config;
    config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);
    FrozenRewritePatternSet noPatterns{RewritePatternSet(&getContext())};
    for (FunctionOpInterface fn : others)
      (void)applyPatternsGreedily(fn, noPatterns, config);
  }

  Option<std::string> dialect{*this, "dialect",
                              llvm::cl::desc("The namespace of the dialect")};
  Option<std::string> pipeline{
      *this, "pipeline",
      llvm::cl::desc("The pipeline to run on each function that uses it")};
  OpPassManager nested{OpPassManager::Nesting::Implicit};
};

// Lowers a linalg op on buffers to a loop nest, and removes the op. With
// `preferAffine`, the loops are `affine.for` where every bound is an affine
// symbol or dimension, and `scf.for` otherwise. An op with a zero extent
// becomes no loops. Where an inner extent can be zero at run time, the outer
// loop runs to zero instead of to its extent. See `clampOuterExtent`.
static LogicalResult lowerLinalgOpToLoops(PatternRewriter &rewriter,
                                          linalg::LinalgOp op,
                                          bool preferAffine) {
  if (!op.hasPureBufferSemantics())
    return failure();
  if (hasNonPositiveStaticExtent(op.getStaticLoopRanges())) {
    rewriter.eraseOp(op);
    return success();
  }
  // The bound of an `affine.for` must be an affine symbol. A value made in a
  // loop is not one, so make the extents before the outermost loop around
  // the op when its buffers exist there. A buffer made in the loop can have
  // sizes that exist before it. It can also have sizes that are a
  // `memref.dim` of a buffer that exists before it, with a constant index
  // that is in range. Then only the clamped bound moves there.
  OpBuilder::InsertionGuard insertion(rewriter);
  Operation *anchor = nullptr;
  std::optional<DominanceInfo> dominance;
  bool hoisted = false;
  if (preferAffine) {
    if (Operation *scope = op->getParentWithTrait<OpTrait::AffineScope>()) {
      Operation *outermost = op;
      while (outermost->getParentOp() != scope)
        outermost = outermost->getParentOp();
      if (outermost != op) {
        anchor = outermost;
        dominance.emplace(scope);
        hoisted = llvm::all_of(op->getOperands(), [&](Value operand) {
          return !isa<ShapedType>(operand.getType()) ||
                 dominance->properlyDominates(operand, anchor);
        });
        if (hoisted)
          rewriter.setInsertionPoint(anchor);
      }
    }
  }
  Location loc = op.getLoc();
  SmallVector<OpFoldResult> extents;
  bool affine = preferAffine;
  for (Range range : op.createLoopRanges(rewriter, loc)) {
    assert(isZeroInteger(range.offset) && isOneInteger(range.stride) &&
           "a linalg loop starts at 0 and steps by 1");
    extents.push_back(range.size);
    if (Value size = dyn_cast<Value>(range.size))
      affine = affine && affine::isValidDim(size);
  }
  if (hasNonPositiveConstantExtent(extents)) {
    rewriter.eraseOp(op);
    return success();
  }
  auto existsBeforeAnchor = [&](OpFoldResult extent) {
    Value size = dyn_cast<Value>(extent);
    return !size || dominance->properlyDominates(size, anchor);
  };
  auto canHoistExtent = [&](OpFoldResult extent) {
    if (existsBeforeAnchor(extent))
      return true;
    auto dim = cast<Value>(extent).getDefiningOp<memref::DimOp>();
    if (!dim || !existsBeforeAnchor(dim.getSource()))
      return false;
    auto type = dyn_cast<MemRefType>(dim.getSource().getType());
    std::optional<int64_t> index = getConstantIntValue(dim.getIndex());
    return type && index && *index >= 0 && *index < type.getRank();
  };
  if (anchor && !hoisted && llvm::all_of(extents, canHoistExtent)) {
    rewriter.setInsertionPoint(anchor);
    for (OpFoldResult &extent : extents) {
      if (existsBeforeAnchor(extent))
        continue;
      auto dim = cast<Value>(extent).getDefiningOp<memref::DimOp>();
      int64_t index = *getConstantIntValue(dim.getIndex());
      extent =
          rewriter.createOrFold<memref::DimOp>(loc, dim.getSource(), index);
    }
    if (hasNonPositiveConstantExtent(extents)) {
      rewriter.eraseOp(op);
      return success();
    }
  }
  Value clamped = clampOuterExtent(rewriter, loc, extents);
  affine = affine && (!clamped || affine::isValidSymbol(clamped));
  // The IR changed above, so the op must become loops from here on.
  rewriter.setInsertionPoint(op);
  FailureOr<linalg::LinalgLoops> loops =
      affine ? linalg::linalgOpToAffineLoops(rewriter, op)
             : linalg::linalgOpToLoops(rewriter, op);
  if (affine && failed(loops))
    loops = linalg::linalgOpToLoops(rewriter, op);
  if (failed(loops))
    llvm::report_fatal_error("could not lower a linalg op on buffers to loops");
  if (clamped) {
    assert(!loops->empty() && "a nest with a clamped extent has loops");
    Operation *outer = (*loops)[0];
    assert(outer->getNumResults() == 0 && "a loop on buffers has no result");
    assert(llvm::all_of(llvm::drop_begin(*loops),
                        [&](Operation *loop) {
                          return outer->isProperAncestor(loop);
                        }) &&
           "the first loop holds the others");
    rewriter.modifyOpInPlace(outer, [&]() {
      if (auto scfFor = dyn_cast<scf::ForOp>(outer)) {
        scfFor.setUpperBound(clamped);
        return;
      }
      cast<affine::AffineForOp>(outer).setUpperBound(
          clamped, AffineMap::get(0, 1, rewriter.getAffineSymbolExpr(0)));
    });
  }
  rewriter.eraseOp(op);
  return success();
}

// Upstream's `convert-linalg-to-loops`, but an empty inner loop does not make
// the outer loop run. See `lowerLinalgOpToLoops`.
struct LinalgToLoopsPass
    : public PassWrapper<LinalgToLoopsPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LinalgToLoopsPass)

  llvm::StringRef getArgument() const override { return "vx-linalg-to-loops"; }

  llvm::StringRef getDescription() const override {
    return "Lowers linalg ops to scf loops, and skips the loops when an inner "
           "extent is zero";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<affine::AffineDialect, arith::ArithDialect,
                    memref::MemRefDialect, scf::SCFDialect>();
  }

  struct Lower : public OpInterfaceRewritePattern<linalg::LinalgOp> {
    using OpInterfaceRewritePattern::OpInterfaceRewritePattern;

    LogicalResult matchAndRewrite(linalg::LinalgOp op,
                                  PatternRewriter &rewriter) const override {
      return lowerLinalgOpToLoops(rewriter, op, /*preferAffine=*/false);
    }
  };

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);
    patterns.add<Lower>(context);
    memref::DimOp::getCanonicalizationPatterns(patterns, context);
    affine::AffineApplyOp::getCanonicalizationPatterns(patterns, context);
    // `Normal`, not the default `Aggressive`, which merges blocks. See
    // `ExpandStridedMetadataPass`.
    GreedyRewriteConfig config;
    config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);
    (void)applyPatternsGreedily(getOperation(), std::move(patterns), config);
  }
};

// Upstream's `convert-linalg-to-affine-loops` makes an `affine.for` for each
// loop of a linalg op, with a size of an operand as its bound. A size that a
// loop computes, such as that of a tensor made in the loop, is not an affine
// dimension there, and the `affine.for` does not verify. This pass lowers such
// an op to `scf.for` loops instead, and every other op as upstream does. See
// `lowerLinalgOpToLoops` for an extent that is zero.
struct LinalgToAffineLoopsPass
    : public PassWrapper<LinalgToAffineLoopsPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LinalgToAffineLoopsPass)

  llvm::StringRef getArgument() const override {
    return "vx-linalg-to-affine-loops";
  }

  llvm::StringRef getDescription() const override {
    return "Lowers linalg ops to affine loops, or to scf loops where a bound "
           "is not an affine dimension";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<affine::AffineDialect, arith::ArithDialect,
                    memref::MemRefDialect, scf::SCFDialect>();
  }

  struct Lower : public OpInterfaceRewritePattern<linalg::LinalgOp> {
    using OpInterfaceRewritePattern::OpInterfaceRewritePattern;

    LogicalResult matchAndRewrite(linalg::LinalgOp op,
                                  PatternRewriter &rewriter) const override {
      return lowerLinalgOpToLoops(rewriter, op, /*preferAffine=*/true);
    }
  };

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);
    patterns.add<Lower>(context);
    memref::DimOp::getCanonicalizationPatterns(patterns, context);
    affine::AffineApplyOp::getCanonicalizationPatterns(patterns, context);
    // `Normal`, not the default `Aggressive`, which merges blocks. See
    // `ExpandStridedMetadataPass`.
    GreedyRewriteConfig config;
    config.setRegionSimplificationLevel(GreedySimplifyRegionLevel::Normal);
    (void)applyPatternsGreedily(getOperation(), std::move(patterns), config);
  }
};

// Make a stack buffer behave like the heap buffer it replaced:
// `malloc`-compatible alignment, and in the entry block.
//
// `malloc` hands back memory aligned for any type -- 16 bytes on x86-64 -- and
// code that read a heap tensor relied on it. A bare `memref.alloca` is only
// aligned for its element, 4 bytes for an f32, so a `vector.load` of
// `vector<4xf32>` over a promoted buffer reads across a boundary it assumed was
// safe: a rank-1 `sum` over a tensor row aborted this way. Declaring 16 keeps
// every access that was correct against the heap correct against the stack.
//
// `promote-buffers-to-stack` turns a heap buffer that does not escape into a
// stack one, but it rewrites the allocation where it stands. An allocation
// inside a loop therefore becomes an `alloca` inside a loop -- and LLVM only
// gives a constant-size `alloca` a fixed frame slot when it sits in the entry
// block. Anywhere else it is a dynamic stack adjustment, and nothing gives the
// stack pointer back until the function returns, so a loop running a few
// million times exhausts the stack and the program dies having compiled
// cleanly. InstCombine hoists these at -O1 and above, but `--run` compiles at
// -O0, where nothing does.
//
// Hoisting is always valid for an allocation that takes no operands: it depends
// on nothing, so the entry block dominates every use, and a buffer that was
// just allocated holds nothing an iteration could carry forward. One that takes
// a run-time extent is left where it is, because its size operand may not
// dominate the entry block.
//
// The same holds for an `llvm.alloca` whose element count is a constant: the
// flat code generator gives a struct its slot that way, in its function's entry
// block, and inlining at -O1 and above then leaves the callee's slots wherever
// the call was, inside the caller's loop. Such an alloca moves with a copy of
// its constant count, when it sits in a block of the function's own body.
//
// A slot that is already in the entry block can still sit after a call. At
// -O2, LLVM inlines the call and copies the code after it to each exit. The
// copies include the slot, and LLVM merges the copies with a phi value (a
// value selected by the path the program took). `llvm.lifetime.end` then
// names the phi value rather than an alloca, and the LLVM verifier rejects
// the module. Moving the slot before the call keeps the later code from
// copying it.
//
// This runs late, after device regions have been outlined into `gpu.module`, so
// a kernel's own scratch is never lifted out into the host frame.
struct NormalizeStackBuffersPass
    : public PassWrapper<NormalizeStackBuffersPass,
                         OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NormalizeStackBuffersPass)

  // The alignment `malloc` guarantees on the targets Vx emits for. A promoted
  // buffer declares it so that an access which was correct against the heap
  // stays correct against the stack.
  static constexpr uint64_t kMallocAlignment = 16;

  llvm::StringRef getArgument() const override {
    return "vx-normalize-stack-buffers";
  }

  llvm::StringRef getDescription() const override {
    return "Gives every fixed-size memref.alloca malloc-compatible alignment "
           "and moves it, and every llvm.alloca of constant count, to its "
           "function's entry block";
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    if (func.isExternal() || func.getBody().empty())
      return;
    // A `func.func` inside a device module keeps its own allocations.
    if (func->getParentOfType<gpu::GPUModuleOp>())
      return;

    Block &entry = func.getBody().front();
    llvm::SmallVector<memref::AllocaOp, 8> toHoist;
    func.walk([&](memref::AllocaOp alloca) {
      // Alignment applies to every stack buffer, wherever it sits. Never lower
      // one that already asks for more -- a shared-memory tile declares its own
      // and means it.
      if (alloca.getAlignment().value_or(0) < kMallocAlignment)
        alloca.setAlignment(kMallocAlignment);
      if (alloca->getBlock() == &entry && alloca->getPrevNode() == nullptr)
        return;
      if (!alloca->getOperands().empty())
        return; // a run-time extent: its operand may not reach the entry block
      toHoist.push_back(alloca);
    });

    for (memref::AllocaOp alloca : toHoist)
      alloca->moveBefore(&entry, entry.begin());

    llvm::SmallVector<LLVM::AllocaOp, 8> llvmToHoist;
    func.walk([&](LLVM::AllocaOp alloca) {
      if (alloca->getBlock() == &entry && alloca->getPrevNode() == nullptr)
        return;
      // Only from a block of the function's own body: a slot inside a region
      // op, such as a parallel loop, needs one copy per thread.
      if (alloca->getParentRegion() != &func.getBody())
        return;
      Operation *count = alloca.getArraySize().getDefiningOp();
      if (!count || !count->hasTrait<OpTrait::ConstantLike>())
        return; // a run-time count: it may not reach the entry block
      llvmToHoist.push_back(alloca);
    });
    for (LLVM::AllocaOp alloca : llvmToHoist) {
      OpBuilder builder(&entry, entry.begin());
      Operation *count = builder.clone(*alloca.getArraySize().getDefiningOp());
      alloca->moveAfter(count);
      alloca.getArraySizeMutable().assign(count->getResult(0));
    }
  }
};

// `t.reduce(init, f)` may combine elements in any order. The code generators
// emit it as a `linalg.generic` marked `vx.reassoc` whose body calls the
// closure `f`. This gives the floating-point arithmetic in that closure
// `fastmath<reassoc>`, which is what lets LLVM vectorize the loop once the call
// is inlined. Each closure literal has its own function, so no other code is
// affected.
struct ReorderableReductionsPass
    : public PassWrapper<ReorderableReductionsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ReorderableReductionsPass)

  llvm::StringRef getArgument() const override {
    return "vx-reorderable-reductions";
  }

  llvm::StringRef getDescription() const override {
    return "Lets the arithmetic in a reduce's closure happen in any order";
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    llvm::SmallPtrSet<Operation *, 8> callees;
    module.walk([&](Operation *op) {
      if (!op->hasAttr("vx.reassoc"))
        return;
      op->walk([&](func::CallOp call) {
        if (auto callee = SymbolTable::lookupNearestSymbolFrom<func::FuncOp>(
                call, call.getCalleeAttr()))
          callees.insert(callee);
      });
    });
    for (Operation *callee : callees) {
      callee->walk([&](arith::ArithFastMathInterface op) {
        auto flags = op.getFastMathFlagsAttr().getValue() |
                     arith::FastMathFlags::reassoc;
        op->setAttr(op.getFastMathAttrName(),
                    arith::FastMathFlagsAttr::get(op->getContext(), flags));
      });
    }
  }
};

// Integer division and remainder stop the program, as Rust does, when the
// divisor is 0 or a signed `MIN / -1` overflows. LLVM leaves both undefined:
// x86 raises SIGFPE with no message, arm64 answers 0 or `MIN`, and with a
// constant divisor LLVM can give any value.
//
// A scalar or a vector division gets a `cf.assert` before it. On a vector, the
// failing condition of each lane is reduced to one bit. A division in the body
// of a `linalg.generic` gets a loop of its own before the op. The loop reads
// each element and reduces the failing conditions to one bit, and a
// `cf.assert` follows it. So the body stays free of side effects, and MLIR can
// still fuse and tile it. A named op such as `linalg.div` first becomes the
// `linalg.generic` that does the same.
//
// A divisor that is a constant which cannot fail is not checked. Neither is a
// division in a GPU module, nor a vector or tensor division in a device
// spawn or the `vx.kernel` it becomes.
struct CheckIntegerDivisionPass
    : public PassWrapper<CheckIntegerDivisionPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CheckIntegerDivisionPass)

  llvm::StringRef getArgument() const override {
    return "vx-check-integer-division";
  }

  llvm::StringRef getDescription() const override {
    return "Traps on integer division by zero and on signed MIN / -1";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<affine::AffineDialect, arith::ArithDialect,
                    cf::ControlFlowDialect, linalg::LinalgDialect,
                    memref::MemRefDialect, scf::SCFDialect,
                    vector::VectorDialect>();
  }

  // Whether `op` divides integers, or takes the remainder.
  static bool isIntegerDivision(Operation *op) {
    return isa<arith::DivSIOp, arith::RemSIOp, arith::DivUIOp, arith::RemUIOp,
               arith::CeilDivSIOp, arith::CeilDivUIOp, arith::FloorDivSIOp>(
               op) &&
           isa<IntegerType>(getElementTypeOrSelf(op->getResult(0).getType()));
  }

  static StringRef zeroMessage(Operation *div) {
    return isa<arith::RemSIOp, arith::RemUIOp>(div)
               ? "attempt to calculate the remainder with a divisor of zero"
               : "attempt to divide by zero";
  }

  static StringRef overflowMessage(Operation *div) {
    return isa<arith::RemSIOp, arith::RemUIOp>(div)
               ? "attempt to calculate the remainder with overflow"
               : "attempt to divide with overflow";
  }

  // The checks that `div` needs. A constant divisor needs only the check that
  // it can fail.
  struct Checks {
    bool zero = false;
    bool overflow = false;
  };

  static Checks checksOf(Operation *div) {
    Value rhs = div->getOperand(1);
    // Before constant folding, `splat(3)` is still a broadcast of 3.
    if (auto broadcast = rhs.getDefiningOp<vector::BroadcastOp>())
      rhs = broadcast.getSource();
    APInt divisor;
    bool constant = matchPattern(rhs, m_ConstantInt(&divisor));
    bool isSigned = isa<arith::DivSIOp, arith::RemSIOp, arith::CeilDivSIOp,
                        arith::FloorDivSIOp>(div);
    unsigned width = getElementTypeOrSelf(rhs).getIntOrFloatBitWidth();
    Checks checks;
    checks.zero = !constant || divisor.isZero();
    checks.overflow =
        isSigned && width > 1 && (!constant || divisor.isAllOnes());
    return checks;
  }

  // `value` in each lane of `ty`, or `value` itself when `ty` is a scalar.
  static Value splat(OpBuilder &b, Location loc, Type ty, const APInt &value) {
    if (auto lanes = dyn_cast<VectorType>(ty))
      return b.create<arith::ConstantOp>(loc, lanes,
                                         DenseElementsAttr::get(lanes, value));
    return b.create<arith::ConstantOp>(loc, b.getIntegerAttr(ty, value));
  }

  // Whether `rhs` is 0, for each lane of a vector.
  static Value isZero(OpBuilder &b, Location loc, Value rhs) {
    unsigned width = getElementTypeOrSelf(rhs).getIntOrFloatBitWidth();
    Value zero = splat(b, loc, rhs.getType(), APInt::getZero(width));
    return b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, rhs, zero);
  }

  // Whether `lhs / rhs` is a signed `MIN / -1`, for each lane of a vector.
  static Value overflows(OpBuilder &b, Location loc, Value lhs, Value rhs) {
    Type ty = rhs.getType();
    unsigned width = getElementTypeOrSelf(ty).getIntOrFloatBitWidth();
    Value min = splat(b, loc, ty, APInt::getSignedMinValue(width));
    // A -1 from ConstantIntOp has only 64 one bits. An i128 needs 128, or
    // MIN / -1 misses the check.
    Value minusOne = splat(b, loc, ty, APInt::getAllOnes(width));
    Value isMin =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, lhs, min);
    Value isMinusOne =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, rhs, minusOne);
    return b.create<arith::AndIOp>(loc, isMin, isMinusOne);
  }

  // Stops the program with `message` when `failed` holds. `failed` is an i1,
  // or a vector of them that fails when one lane does.
  static void assertNot(OpBuilder &b, Location loc, Value failed,
                        StringRef message) {
    if (auto lanes = dyn_cast<VectorType>(failed.getType())) {
      if (lanes.getRank() != 1)
        failed = b.create<vector::ShapeCastOp>(
            loc, VectorType::get({lanes.getNumElements()}, b.getI1Type()),
            failed);
      failed =
          b.create<vector::ReductionOp>(loc, vector::CombiningKind::OR, failed);
    }
    Value yes = b.create<arith::ConstantIntOp>(loc, b.getI1Type(), 1);
    Value ok = b.create<arith::XOrIOp>(loc, failed, yes);
    auto check = b.create<cf::AssertOp>(loc, ok, message);
    check->setAttr(divisionCheckAttr, b.getUnitAttr());
  }

  // Checks `div`, a division of scalars or of vectors, just before it.
  static void checkBefore(Operation *div) {
    Checks checks = checksOf(div);
    OpBuilder b(div);
    Location loc = div->getLoc();
    Value lhs = div->getOperand(0), rhs = div->getOperand(1);
    if (checks.zero)
      assertNot(b, loc, isZero(b, loc, rhs), zeroMessage(div));
    if (checks.overflow)
      assertNot(b, loc, overflows(b, loc, lhs, rhs), overflowMessage(div));
  }

  // Checks `div`, in the body of `generic`, for each element, in a loop nest
  // of its own just before `generic`. The loop nest loads the operands of
  // `generic` and repeats the part of the body that computes the operands of
  // `div`.
  static LogicalResult checkElements(linalg::GenericOp generic,
                                     Operation *div) {
    Checks checks = checksOf(div);
    if (!checks.zero && !checks.overflow)
      return success();
    if (!generic.hasPureBufferSemantics())
      return div->emitOpError("divides integers in a linalg.generic on "
                              "tensors, and the division check reads buffers "
                              "only");
    Block &body = generic.getRegion().front();
    // The ops of the body that compute the operands of `div`, in order.
    llvm::SetVector<Operation *> slice;
    SmallVector<Value> work(div->getOperands());
    while (!work.empty()) {
      Operation *def = work.pop_back_val().getDefiningOp();
      if (!def || def->getBlock() != &body || !slice.insert(def))
        continue;
      if (!isMemoryEffectFree(def))
        return div->emitOpError("has an operand from an op with side effects, "
                                "and the division check cannot repeat it");
      work.append(def->operand_begin(), def->operand_end());
    }
    SmallVector<Operation *> ordered = slice.takeVector();
    llvm::sort(ordered, [](Operation *x, Operation *y) {
      return x->isBeforeInBlock(y);
    });
    // The arguments of the body that those ops and `div` read.
    llvm::SetVector<BlockArgument> read;
    auto noteArguments = [&](Operation *op) {
      for (Value v : op->getOperands())
        if (auto arg = dyn_cast<BlockArgument>(v);
            arg && arg.getOwner() == &body)
          read.insert(arg);
    };
    for (Operation *op : ordered)
      noteArguments(op);
    noteArguments(div);

    OpBuilder b(generic);
    Location loc = div->getLoc();
    SmallVector<Value> lower, upper, steps;
    auto structured = cast<linalg::LinalgOp>(generic.getOperation());
    for (Range range : structured.createLoopRanges(b, loc)) {
      lower.push_back(getValueOrCreateConstantIndexOp(b, loc, range.offset));
      upper.push_back(getValueOrCreateConstantIndexOp(b, loc, range.size));
      steps.push_back(getValueOrCreateConstantIndexOp(b, loc, range.stride));
    }
    Value no = b.create<arith::ConstantIntOp>(loc, b.getI1Type(), 0);
    SmallVector<Value> none(int(checks.zero) + int(checks.overflow), no);
    scf::LoopNest nest = scf::buildLoopNest(
        b, loc, lower, upper, steps, none,
        [&](OpBuilder &nb, Location at, ValueRange ivs,
            ValueRange found) -> scf::ValueVector {
          IRMapping map;
          for (BlockArgument arg : read) {
            OpOperand *operand = generic.getMatchingOpOperand(arg);
            Value source = operand->get();
            if (!isa<MemRefType>(source.getType())) {
              map.map(arg, source);
              continue;
            }
            AffineMap indexing = generic.getMatchingIndexingMap(operand);
            SmallVector<Value> indices;
            for (unsigned r = 0; r < indexing.getNumResults(); ++r)
              indices.push_back(nb.create<affine::AffineApplyOp>(
                  at, indexing.getSubMap({r}), ivs));
            map.map(arg, nb.create<memref::LoadOp>(at, source, indices));
          }
          for (Operation *op : ordered) {
            if (auto index = dyn_cast<linalg::IndexOp>(op))
              map.map(index.getResult(), ivs[index.getDim()]);
            else
              nb.clone(*op, map);
          }
          Value lhs = map.lookupOrDefault(div->getOperand(0));
          Value rhs = map.lookupOrDefault(div->getOperand(1));
          scf::ValueVector next;
          if (checks.zero)
            next.push_back(nb.create<arith::OrIOp>(at, found[next.size()],
                                                   isZero(nb, at, rhs)));
          if (checks.overflow)
            next.push_back(nb.create<arith::OrIOp>(
                at, found[next.size()], overflows(nb, at, lhs, rhs)));
          return next;
        });
    b.setInsertionPoint(generic);
    unsigned k = 0;
    if (checks.zero)
      assertNot(b, loc, nest.results[k++], zeroMessage(div));
    if (checks.overflow)
      assertNot(b, loc, nest.results[k++], overflowMessage(div));
    return success();
  }

  // Before outlining, a device kernel is still a spawn. CPU spawns and
  // tasks stay on the host and need the same checks as any other host code.
  static bool inDeviceKernel(Operation *op) {
    if (op->getParentOfType<vx::KernelOp>())
      return true;
    auto spawn = op->getParentOfType<vx::SpawnOp>();
    return spawn && spawn.getTopology() != 0 && !isTasksBlock(spawn) &&
           !isTask(spawn);
  }

  void runOnOperation() override {
    // A named op, such as `linalg.div`, becomes the `linalg.generic` that does
    // the same, so the check can read its body.
    SmallVector<linalg::LinalgOp> named;
    getOperation().walk([&](linalg::LinalgOp op) {
      if (!isa<linalg::GenericOp>(op) &&
          !op->getParentOfType<gpu::GPUModuleOp>() && !inDeviceKernel(op) &&
          op->walk([](Operation *inner) {
              return isIntegerDivision(inner) ? WalkResult::interrupt()
                                              : WalkResult::advance();
            }).wasInterrupted())
        named.push_back(op);
    });
    IRRewriter rewriter(&getContext());
    for (linalg::LinalgOp op : named) {
      rewriter.setInsertionPoint(op);
      if (failed(linalg::generalizeNamedOp(rewriter, op))) {
        op->emitOpError("could not become a linalg.generic to check its "
                        "divisor");
        return signalPassFailure();
      }
    }

    SmallVector<Operation *> before;
    SmallVector<std::pair<linalg::GenericOp, Operation *>> elements;
    getOperation().walk([&](Operation *op) {
      if (!isIntegerDivision(op) || op->getParentOfType<gpu::GPUModuleOp>())
        return;
      Type ty = op->getResult(0).getType();
      Operation *parent = op->getParentOp();
      bool inKernel = inDeviceKernel(op);
      if (parent->getDialect()->getNamespace() == "linalg") {
        auto generic = dyn_cast<linalg::GenericOp>(parent);
        if (generic && !inKernel && isa<IntegerType>(ty))
          elements.push_back({generic, op});
        return;
      }
      auto lanes = dyn_cast<VectorType>(ty);
      if (isa<IntegerType>(ty) || (lanes && !lanes.isScalable() && !inKernel))
        before.push_back(op);
    });
    for (Operation *op : before)
      checkBefore(op);
    for (auto [generic, div] : elements)
      if (failed(checkElements(generic, div)))
        return signalPassFailure();
  }
};

// A `linalg` op takes the size of each of its loops from one operand, and uses
// it to index the others. So two tensors with different sizes made safe code
// such as `a @ b` read or write past the end of one of them. The type checker
// and the MLIR verifier compare the sizes that are numbers. This pass compares
// the others, the `?` sizes, before the op, and a difference stops the program.
//
// The pass runs after a placed region became a `vx.kernel`, so the kernel keeps
// its "matmul" label. The device libraries refuse a product with sizes that
// differ, and the CPU copy of the kernel then runs the check. A kernel gets a
// `cf.assert`, which a device can run, and its message does not give the sizes.
struct CheckTensorSizesPass
    : public PassWrapper<CheckTensorSizesPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CheckTensorSizesPass)

  llvm::StringRef getArgument() const override {
    return "vx-check-tensor-sizes";
  }

  llvm::StringRef getDescription() const override {
    return "Traps when the tensors of a linalg op have different sizes";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<cf::ControlFlowDialect, arith::ArithDialect,
                    memref::MemRefDialect, vx::VxDialect>();
  }

  // One dimension of one operand.
  struct Size {
    OpOperand *operand = nullptr;
    int64_t dim = 0;

    int64_t known() const {
      return cast<MemRefType>(operand->get().getType()).getDimSize(dim);
    }
  };

  // Whether both values read the same dimension of the same tensor. A result
  // tensor gets its sizes from an operand, so it needs no check.
  static bool sameValue(Value a, Value b) {
    if (a == b)
      return true;
    auto x = a.getDefiningOp<memref::DimOp>();
    auto y = b.getDefiningOp<memref::DimOp>();
    return x && y && x.getSource() == y.getSource() && x.getConstantIndex() &&
           x.getConstantIndex() == y.getConstantIndex();
  }

  static void check(linalg::LinalgOp op, Size first, Size second) {
    if (!ShapedType::isDynamic(first.known()) &&
        !ShapedType::isDynamic(second.known()))
      return;
    OpBuilder b(op);
    Location loc = op.getLoc();
    Value x =
        b.createOrFold<memref::DimOp>(loc, first.operand->get(), first.dim);
    Value y =
        b.createOrFold<memref::DimOp>(loc, second.operand->get(), second.dim);
    if (sameValue(x, y))
      return;
    const char *message = isa<linalg::MatmulOp>(op) &&
                                  op.isDpsInput(first.operand) &&
                                  op.isDpsInput(second.operand)
                              ? "the inner sizes of a matrix product differ"
                              : "the sizes of two tensors differ";
    if (op->getParentOfType<vx::KernelOp>()) {
      Value ok = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, x, y);
      b.create<cf::AssertOp>(loc, ok, message);
      return;
    }
    b.create<vx::CheckSameSizeOp>(loc, x, y, message);
  }

  void runOnOperation() override {
    SmallVector<linalg::LinalgOp> ops;
    getOperation().walk([&](linalg::LinalgOp op) {
      if (op.hasPureBufferSemantics() &&
          op->getParentOfType<gpu::GPUModuleOp>() == nullptr)
        ops.push_back(op);
    });
    for (linalg::LinalgOp op : ops) {
      // The first operand dimension that each loop indexes.
      SmallVector<Size> firstOfLoop(op.getNumLoops());
      for (OpOperand &operand : op->getOpOperands()) {
        if (!isa<MemRefType>(operand.get().getType()))
          continue;
        AffineMap map = op.getMatchingIndexingMap(&operand);
        for (auto [dim, index] : llvm::enumerate(map.getResults())) {
          auto loop = dyn_cast<AffineDimExpr>(index);
          if (!loop)
            continue;
          Size size{&operand, static_cast<int64_t>(dim)};
          Size &first = firstOfLoop[loop.getPosition()];
          if (first.operand)
            check(op, first, size);
          else
            first = size;
        }
      }
    }
  }
};

// With `-fbounds-checks`, an index outside the shape of a tensor stops the
// program. Each index of a `memref.load` and `memref.store` must be less than
// its dimension. A row `t[i]` or a range of rows `t[a..b]` is a
// `memref.reinterpret_cast` of its source with lower or the same rank, and it
// must stay inside the elements of the source. No size of it can be negative,
// as `b - a` is when `a > b`. The pass runs first, before a pass can remove an
// op that nothing reads, and again after the lowering to standard dialects.
// It marks each op that it checks, so the second run checks only new ops. A
// constant index inside a static dimension is not checked, and neither is an
// operation inside a `linalg` region. The first run checks the kernels too,
// and the copy of each kernel on the GPU loses the checks.
struct CheckTensorIndicesPass
    : public PassWrapper<CheckTensorIndicesPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CheckTensorIndicesPass)

  llvm::StringRef getArgument() const override {
    return "vx-check-tensor-indices";
  }

  llvm::StringRef getDescription() const override {
    return "Traps on a tensor index outside the tensor's shape";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<cf::ControlFlowDialect, arith::ArithDialect,
                    memref::MemRefDialect>();
  }

  static constexpr const char *kMessage =
      "index out of bounds: an index is outside the shape of the tensor";
  static constexpr const char *kChecked = "vx.bounds_checked";

  static Value indexValue(OpBuilder &b, Location loc, OpFoldResult v) {
    if (auto value = dyn_cast<Value>(v))
      return value;
    return b.create<arith::ConstantIndexOp>(
        loc, cast<IntegerAttr>(cast<Attribute>(v)).getInt());
  }

  // Whether a view with these sizes is empty, and its last element: the
  // offset plus (size - 1) * stride for each dimension.
  static std::pair<Value, Value> emptyAndLast(OpBuilder &b, Location loc,
                                              Value offset, ValueRange sizes,
                                              ValueRange strides) {
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value one = b.create<arith::ConstantIndexOp>(loc, 1);
    Value empty = b.create<arith::ConstantIntOp>(loc, b.getI1Type(), 0);
    Value last = offset;
    for (auto [size, stride] : llvm::zip_equal(sizes, strides)) {
      Value isZero =
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, size, zero);
      empty = b.create<arith::OrIOp>(loc, empty, isZero);
      Value steps = b.create<arith::SubIOp>(loc, size, one);
      Value reach = b.create<arith::MulIOp>(loc, steps, stride);
      last = b.create<arith::AddIOp>(loc, last, reach);
    }
    return {empty, last};
  }

  static void checkRow(memref::ReinterpretCastOp row) {
    auto sourceTy = dyn_cast<MemRefType>(row.getSource().getType());
    if (!sourceTy || row.getType().getRank() > sourceTy.getRank() ||
        rowThatLoopKeeps(row))
      return;
    OpBuilder b(row);
    Location loc = row.getLoc();
    auto source =
        b.create<memref::ExtractStridedMetadataOp>(loc, row.getSource());
    auto [sourceEmpty, sourceLast] = emptyAndLast(
        b, loc, source.getOffset(), source.getSizes(), source.getStrides());
    SmallVector<Value> sizes, strides;
    for (OpFoldResult v : row.getMixedSizes())
      sizes.push_back(indexValue(b, loc, v));
    for (OpFoldResult v : row.getMixedStrides())
      strides.push_back(indexValue(b, loc, v));
    Value offset = indexValue(b, loc, row.getMixedOffsets().front());
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value sizesOk = b.create<arith::ConstantIntOp>(loc, b.getI1Type(), 1);
    for (Value size : sizes)
      sizesOk = b.create<arith::AndIOp>(
          loc, sizesOk,
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, size, zero));
    auto [rowEmpty, rowLast] = emptyAndLast(b, loc, offset, sizes, strides);
    Value starts = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge,
                                           offset, source.getOffset());
    Value ends = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sle,
                                         rowLast, sourceLast);
    Value one = b.create<arith::ConstantIntOp>(loc, b.getI1Type(), 1);
    Value sourceHas = b.create<arith::XOrIOp>(loc, sourceEmpty, one);
    Value inside = b.create<arith::AndIOp>(
        loc, sourceHas, b.create<arith::AndIOp>(loc, starts, ends));
    Value ok = b.create<arith::AndIOp>(
        loc, sizesOk, b.create<arith::OrIOp>(loc, rowEmpty, inside));
    b.create<cf::AssertOp>(loc, ok, kMessage)
        ->setAttr(boundsCheckAttr, b.getUnitAttr());
  }

  // Follows `v` back through integer casts to the value that they convert,
  // and sets `narrowest` to the smallest width on the way, 64 for `index`.
  // With `signedOnly`, a cast that extends without the sign stops the walk.
  static Value throughCasts(Value v, unsigned &narrowest, bool signedOnly) {
    auto width = [](Value x) {
      auto ty = dyn_cast<IntegerType>(x.getType());
      return ty ? ty.getWidth() : 64u;
    };
    narrowest = width(v);
    while (Operation *def = v.getDefiningOp()) {
      bool cast = isa<arith::IndexCastOp, arith::ExtSIOp, arith::TruncIOp>(def);
      if (!signedOnly)
        cast = cast || isa<arith::IndexCastUIOp, arith::ExtUIOp>(def);
      if (!cast)
        break;
      v = def->getOperand(0);
      narrowest = std::min(narrowest, width(v));
    }
    return v;
  }

  // The values that a loop gives an index: from `lo`, which is 0 or more,
  // up to below `hi`, or up to below dimension `dim` of `memref`.
  struct LoopRange {
    int64_t lo;
    std::optional<int64_t> hi;
    Value memref;
    int64_t dim;
  };

  // The range of `index` when it is the variable of an `affine.for`, or of an
  // `scf.for` with a positive step, seen through casts that keep each value
  // of the loop. The end of the loop is a number, or `memref.dim` seen
  // through casts that cut it or extend its sign. Such an end is negative,
  // and the loop does not run, or it is at most the size of the dimension.
  static std::optional<LoopRange> loopRange(Value index) {
    unsigned narrowest;
    auto arg = dyn_cast<BlockArgument>(
        throughCasts(index, narrowest, /*signedOnly=*/false));
    if (!arg)
      return std::nullopt;
    Operation *owner = arg.getOwner()->getParentOp();
    LoopRange range{0, std::nullopt, Value(), 0};
    Value end;
    if (auto loop = dyn_cast_or_null<affine::AffineForOp>(owner)) {
      if (loop.getInductionVar() != arg || !loop.hasConstantLowerBound())
        return std::nullopt;
      range.lo = loop.getConstantLowerBound();
      if (loop.hasConstantUpperBound()) {
        range.hi = loop.getConstantUpperBound();
      } else {
        AffineMap map = loop.getUpperBoundMap();
        if (map.getNumResults() != 1 ||
            loop.getUpperBoundOperands().size() != 1 ||
            !(isa<AffineSymbolExpr>(map.getResult(0)) ||
              isa<AffineDimExpr>(map.getResult(0))))
          return std::nullopt;
        end = loop.getUpperBoundOperands().front();
      }
    } else if (auto loop = dyn_cast_or_null<scf::ForOp>(owner)) {
      std::optional<int64_t> step = getConstantIntValue(loop.getStep());
      std::optional<int64_t> lo = getConstantIntValue(loop.getLowerBound());
      if (loop.getInductionVar() != arg || !step || *step <= 0 || !lo)
        return std::nullopt;
      range.lo = *lo;
      range.hi = getConstantIntValue(loop.getUpperBound());
      if (!range.hi)
        end = loop.getUpperBound();
    } else {
      return std::nullopt;
    }
    if (range.lo < 0)
      return std::nullopt;
    if (range.hi) {
      if (*range.hi > range.lo && narrowest < 64 &&
          *range.hi - 1 > (int64_t(1) << (narrowest - 1)) - 1)
        return std::nullopt;
      return range;
    }
    // The end fits in `endWidth` bits, so each value of the loop fits the
    // casts of the index when they are at least as wide.
    unsigned endWidth;
    Value size = throughCasts(end, endWidth, /*signedOnly=*/true);
    auto dim = size.getDefiningOp<memref::DimOp>();
    std::optional<int64_t> k = dim ? dim.getConstantIndex() : std::nullopt;
    if (!k || endWidth > narrowest)
      return std::nullopt;
    range.memref = dim.getSource();
    range.dim = *k;
    return range;
  }

  // Whether the loop around `index` keeps it inside dimension `k` of
  // `memref`.
  static bool loopKeepsInside(Value index, Value memref, unsigned k) {
    std::optional<LoopRange> range = loopRange(index);
    if (!range)
      return false;
    if (range->hi) {
      auto ty = cast<MemRefType>(memref.getType());
      return *range->hi <= range->lo ||
             (!ty.isDynamicDim(k) && *range->hi <= ty.getDimSize(k));
    }
    return range->memref == memref && range->dim == k;
  }

  // Whether the loop around `index` keeps it below `bound`.
  static bool loopKeepsBelow(Value index, int64_t bound) {
    std::optional<LoopRange> range = loopRange(index);
    return range && range->hi &&
           (*range->hi <= range->lo || *range->hi <= bound);
  }

  // Whether `row` is the row `t[i]` of a tensor `t` that has a fixed shape
  // and no offset, at the offset `i` times the size of a row, and the loop
  // around `i` keeps it inside the rows of `t`.
  static bool rowThatLoopKeeps(memref::ReinterpretCastOp row) {
    auto sourceTy = dyn_cast<MemRefType>(row.getSource().getType());
    if (!sourceTy || sourceTy.getRank() < 1 || !sourceTy.hasStaticShape() ||
        !sourceTy.getLayout().isIdentity())
      return false;
    ArrayRef<int64_t> rest = sourceTy.getShape().drop_front();
    if (row.getType().getShape() != rest)
      return false;
    SmallVector<int64_t> strides(rest.size());
    int64_t rowSize = 1;
    for (int64_t d = static_cast<int64_t>(rest.size()) - 1; d >= 0; --d) {
      strides[d] = rowSize;
      rowSize *= rest[d];
    }
    if (row.getStaticStrides() != ArrayRef<int64_t>(strides))
      return false;
    auto offset = dyn_cast<Value>(row.getMixedOffsets().front());
    auto mul = offset ? offset.getDefiningOp<arith::MulIOp>() : nullptr;
    if (!mul)
      return false;
    auto keeps = [&](Value i, Value size) {
      std::optional<int64_t> c = getConstantIntValue(size);
      return c && *c == rowSize && loopKeepsInside(i, row.getSource(), 0);
    };
    return keeps(mul.getLhs(), mul.getRhs()) ||
           keeps(mul.getRhs(), mul.getLhs());
  }

  // Removes each index check `cf.assert (i < size)`, from the code generator
  // or from this pass, when the loop around `i` keeps it below the size. The
  // size is `memref.dim`, or a number when a fold made it one. A check in a
  // loop stops MLIR from fusing the loop.
  static void removeChecksThatLoopsKeep(ModuleOp module) {
    SmallVector<cf::AssertOp> kept;
    module.walk([&](cf::AssertOp check) {
      if (!check->hasAttr(boundsCheckAttr))
        return;
      auto cmp = check.getArg().getDefiningOp<arith::CmpIOp>();
      if (!cmp || cmp.getPredicate() != arith::CmpIPredicate::ult)
        return;
      bool inside = false;
      if (auto dim = cmp.getRhs().getDefiningOp<memref::DimOp>()) {
        std::optional<int64_t> k = dim.getConstantIndex();
        inside = k && loopKeepsInside(cmp.getLhs(), dim.getSource(), *k);
      } else if (std::optional<int64_t> size =
                     getConstantIntValue(cmp.getRhs())) {
        inside = loopKeepsBelow(cmp.getLhs(), *size);
      }
      if (inside)
        kept.push_back(check);
    });
    for (cf::AssertOp check : kept)
      check.erase();
  }

  static void checkElement(Operation *op, Value memref, ValueRange indices) {
    auto ty = cast<MemRefType>(memref.getType());
    OpBuilder b(op);
    Location loc = op->getLoc();
    for (auto [k, index] : llvm::enumerate(indices)) {
      std::optional<int64_t> known = getConstantIntValue(index);
      if (known && !ty.isDynamicDim(k) && *known >= 0 &&
          *known < ty.getDimSize(k))
        continue;
      Value size = b.createOrFold<memref::DimOp>(loc, memref, k);
      // Unsigned, so a negative index is outside too.
      Value ok =
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, index, size);
      b.create<cf::AssertOp>(loc, ok, kMessage)
          ->setAttr(boundsCheckAttr, b.getUnitAttr());
    }
  }

  void runOnOperation() override {
    SmallVector<Operation *> ops;
    getOperation().walk([&](Operation *op) {
      if (isa<memref::LoadOp, memref::StoreOp, memref::ReinterpretCastOp>(op) &&
          !op->hasAttr(kChecked) &&
          op->getParentOfType<gpu::GPUModuleOp>() == nullptr &&
          op->getParentOp()->getDialect()->getNamespace() != "linalg")
        ops.push_back(op);
    });
    for (Operation *op : ops) {
      op->setAttr(kChecked, UnitAttr::get(op->getContext()));
      if (auto load = dyn_cast<memref::LoadOp>(op))
        checkElement(op, load.getMemRef(), load.getIndices());
      else if (auto store = dyn_cast<memref::StoreOp>(op))
        checkElement(op, store.getMemRef(), store.getIndices());
      else
        checkRow(cast<memref::ReinterpretCastOp>(op));
    }
    removeChecksThatLoopsKeep(getOperation());
  }
};

struct CheckTensorAllocsPass
    : public PassWrapper<CheckTensorAllocsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CheckTensorAllocsPass)

  llvm::StringRef getArgument() const override {
    return "vx-check-tensor-allocs";
  }

  llvm::StringRef getDescription() const override {
    return "Traps on a negative tensor extent or an overflowing allocation "
           "size";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<cf::ControlFlowDialect, arith::ArithDialect,
                    memref::MemRefDialect>();
  }

  static constexpr const char *kNegativeMessage =
      "tensor allocation failed: an extent is negative";
  static constexpr const char *kOverflowMessage =
      "tensor allocation failed: the size is more than 2^63 - 1 bytes";
  static constexpr uint64_t kMaxBytes =
      static_cast<uint64_t>(std::numeric_limits<int64_t>::max());

  struct Dim {
    std::optional<uint64_t> constant;
    Value runtime;
  };

  static uint64_t elementByteSize(Operation *op, Type elem) {
    if (elem.isIntOrFloat())
      return (elem.getIntOrFloatBitWidth() + 7) / 8;
    if (isa<IndexType>(elem))
      return 8;
    if (auto inner = dyn_cast<MemRefType>(elem))
      return 8 * (3 + 2 * static_cast<uint64_t>(inner.getRank()));
    if (isa<UnrankedMemRefType>(elem))
      return 16;
    if (isa<DataLayoutTypeInterface>(elem))
      return DataLayout::closest(op).getTypeSize(elem).getFixedValue();
    if (auto vec = dyn_cast<VectorType>(elem))
      return static_cast<uint64_t>(vec.getNumElements()) *
             elementByteSize(op, vec.getElementType());
    llvm_unreachable("unsupported tensor element type");
  }

  using CmpIPredicate = arith::CmpIPredicate;
  static void emitAssert(ImplicitLocOpBuilder &b, Value ok,
                         const char *message) {
    b.create<cf::AssertOp>(ok, message)
        ->setAttr(allocCheckAttr, b.getUnitAttr());
  }

  static void emitFalseAssert(ImplicitLocOpBuilder &b, const char *message) {
    Value f = b.create<arith::ConstantIntOp>(b.getI1Type(), 0);
    emitAssert(b, f, message);
  }

  // Check the source of the cast before a wide extent can lose bits.
  static std::optional<Dim> checkDynamicExtent(ImplicitLocOpBuilder &b,
                                               Value d) {
    auto ui = d.getDefiningOp<arith::IndexCastUIOp>();
    auto si = d.getDefiningOp<arith::IndexCastOp>();
    Value n = ui ? ui.getIn() : si ? si.getIn() : d;
    APInt c;
    if (matchPattern(n, m_ConstantInt(&c))) {
      if (!ui && c.isNegative())
        emitFalseAssert(b, kNegativeMessage);
      else if (c.ugt(kMaxBytes))
        emitFalseAssert(b, kOverflowMessage);
      else
        return Dim{c.getZExtValue(), {}};
      return std::nullopt;
    }

    Type i64 = b.getI64Type();
    if (n.getType().isIndex())
      n = b.create<arith::IndexCastOp>(i64, n);
    unsigned width = n.getType().getIntOrFloatBitWidth();
    if (width < 64)
      n = ui ? b.create<arith::ExtUIOp>(i64, n).getResult()
             : b.create<arith::ExtSIOp>(i64, n).getResult();
    if (!ui) {
      Value zero = b.create<arith::ConstantIntOp>(n.getType(), 0);
      Value ok = b.create<arith::CmpIOp>(CmpIPredicate::sge, n, zero);
      emitAssert(b, ok, kNegativeMessage);
    }
    if (width > 64 || (ui && width == 64)) {
      Value max = b.create<arith::ConstantIntOp>(n.getType(), kMaxBytes);
      Value fits = b.create<arith::CmpIOp>(CmpIPredicate::ule, n, max);
      emitAssert(b, fits, kOverflowMessage);
    }
    if (width > 64)
      n = b.create<arith::TruncIOp>(i64, n);
    return Dim{std::nullopt, n};
  }

  // Check each stride from right to left, even beside a zero outer extent.
  // Only the final element count has to fit the allocation's byte budget.
  static void checkProduct(ImplicitLocOpBuilder &b, ArrayRef<Dim> dims,
                           uint64_t limit, const char *message, bool wasm32) {
    auto number = [&](uint64_t n) -> Value {
      return b.create<arith::ConstantIntOp>(b.getI64Type(), n);
    };
    auto check = [&](Value n, Value max) {
      Value ok = b.create<arith::CmpIOp>(CmpIPredicate::ule, n, max);
      emitAssert(b, ok, message);
    };
    Dim product{1, {}};
    for (Dim factor : llvm::reverse(dims)) {
      if (product.constant == 0 || factor.constant == 1)
        continue;
      if (product.constant == 1 || factor.constant == 0) {
        product = factor;
        continue;
      }
      // Put a known factor on the right so both orders use the same check.
      if (product.constant && !factor.constant)
        std::swap(product, factor);
      if (factor.constant) {
        uint64_t max = kMaxBytes / *factor.constant;
        if (product.constant) {
          if (*product.constant > max)
            return emitFalseAssert(b, message);
          *product.constant *= *factor.constant;
        } else {
          check(product.runtime, number(max));
          product.runtime = b.create<arith::MulIOp>(product.runtime,
                                                    number(*factor.constant));
        }
      } else if (wasm32) {
        // A 128-bit multiply on wasm32 needs compiler-rt's __multi3, so divide.
        Value divisor = b.create<arith::MaxUIOp>(factor.runtime, number(1));
        check(product.runtime,
              b.create<arith::DivUIOp>(number(kMaxBytes), divisor));
        product.runtime =
            b.create<arith::MulIOp>(product.runtime, factor.runtime);
      } else {
        auto mul =
            b.create<arith::MulUIExtendedOp>(product.runtime, factor.runtime);
        Value zero = number(0);
        Value hiZero =
            b.create<arith::CmpIOp>(CmpIPredicate::eq, mul.getHigh(), zero);
        Value loNonNeg =
            b.create<arith::CmpIOp>(CmpIPredicate::sge, mul.getLow(), zero);
        emitAssert(b, b.create<arith::AndIOp>(hiZero, loNonNeg), message);
        product.runtime = mul.getLow();
      }
    }
    if (product.constant) {
      if (*product.constant > limit)
        emitFalseAssert(b, message);
    } else if (limit < kMaxBytes) {
      check(product.runtime, number(limit));
    }
  }

  static void checkAlloc(Operation *op, bool wasm32) {
    auto ty = cast<MemRefType>(op->getResult(0).getType());
    auto alloc = dyn_cast<memref::AllocOp>(op);
    auto sizes = alloc ? alloc.getDynamicSizes()
                       : cast<vx::AllocOp>(op).getDynamicSizes();
    uint64_t align = alloc ? alloc.getAlignment().value_or(0) : 0;
    assert(align <= kMaxBytes && "alignment fits in signed 64-bit integer");
    ImplicitLocOpBuilder b(op->getLoc(), op);
    SmallVector<Dim> dims;
    size_t next = 0;
    for (int64_t size : ty.getShape()) {
      if (!ShapedType::isDynamic(size)) {
        dims.push_back({static_cast<uint64_t>(size), {}});
        continue;
      }
      auto dim = checkDynamicExtent(b, sizes[next++]);
      if (!dim)
        return;
      dims.push_back(*dim);
    }
    uint64_t bytes = elementByteSize(op, ty.getElementType());
    uint64_t limit = bytes ? (kMaxBytes - align) / bytes : kMaxBytes;
    checkProduct(b, dims, limit, kOverflowMessage, wasm32);
  }

  void runOnOperation() override {
    bool wasm32 = isWasm32Host(getOperation());
    getOperation().walk([&](Operation *op) {
      if (!isa<memref::AllocOp, vx::AllocOp>(op) ||
          op->getParentOp()->getDialect()->getNamespace() == "linalg")
        return;
      auto spawn = op->getParentOfType<vx::SpawnOp>();
      bool onDevice =
          op->getParentOfType<gpu::GPUModuleOp>() ||
          (spawn && pipelineOfKernel(spawn) != DevicePipeline::None);
      checkAlloc(op, wasm32 && !onDevice);
    });
  }
};

// The heap allocation of a tensor gives a null pointer when the system has no
// memory for it, and an index into the tensor then writes near the index times
// the element size. So the program stops at a null buffer. The pass runs just
// before finalize-memref-to-llvm, after the small buffers moved to the stack,
// so it checks only what becomes a `malloc`. A buffer with no element can be
// null.
struct CheckHeapAllocsPass
    : public PassWrapper<CheckHeapAllocsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CheckHeapAllocsPass)

  llvm::StringRef getArgument() const override {
    return "vx-check-heap-allocs";
  }

  llvm::StringRef getDescription() const override {
    return "Traps on a tensor allocation that gives a null pointer";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<cf::ControlFlowDialect, arith::ArithDialect,
                    memref::MemRefDialect>();
  }

  static constexpr const char *kMessage =
      "tensor allocation failed: out of memory";

  // finalize-memref-to-llvm computes byte sizes with a GEP from null. On
  // wasm32 that GEP wraps at 4 GiB before malloc sees the 64-bit Vx size.
  // Check the element count before lowering, using LLVM's actual padded
  // element size (including vector, struct and descriptor layout).
  static LogicalResult checkWasmSize(memref::AllocOp alloc,
                                     LLVMTypeConverter &converter,
                                     LLVM::TypeToLLVMIRTranslator &types,
                                     const llvm::DataLayout &layout) {
    MemRefType ty = alloc.getType();
    if (llvm::is_contained(ty.getShape(), 0))
      return success();
    Type elem = converter.convertType(ty.getElementType());
    llvm::Type *lowered = elem ? types.translateType(elem) : nullptr;
    if (!lowered || !lowered->isSized())
      return alloc.emitOpError(
          "cannot determine the allocation's element size");
    llvm::TypeSize size = layout.getTypeAllocSize(lowered);
    if (size.isScalable())
      return alloc.emitOpError(
          "cannot allocate scalable vector elements on wasm32");
    if (!size.getFixedValue())
      return success();
    // MLIR adds one element for non-scalars without explicit alignment.
    uint64_t padding = alloc.getAlignment().value_or(
        ty.getElementType().isSignlessIntOrIndexOrFloat()
            ? 0
            : size.getFixedValue());
    uint64_t limit = padding > UINT32_MAX
                         ? 0
                         : (UINT32_MAX - padding) / size.getFixedValue();
    for (int64_t dim : ty.getShape())
      if (!ShapedType::isDynamic(dim))
        limit /= dim;
    ImplicitLocOpBuilder b(alloc.getLoc(), alloc);
    SmallVector<CheckTensorAllocsPass::Dim> dims;
    for (Value dim : alloc.getDynamicSizes())
      dims.push_back(
          {std::nullopt, b.create<arith::IndexCastUIOp>(b.getI64Type(), dim)});
    CheckTensorAllocsPass::checkProduct(b, dims, limit,
                                        "tensor allocation failed: the size is "
                                        "more than 2^32 - 1 bytes on wasm32",
                                        true);
    return success();
  }

  static void check(memref::AllocOp alloc) {
    MemRefType ty = alloc.getType();
    if (llvm::is_contained(ty.getShape(), 0))
      return;
    OpBuilder b(alloc->getContext());
    b.setInsertionPointAfter(alloc);
    Location loc = alloc.getLoc();
    Value address = b.create<memref::ExtractAlignedPointerAsIndexOp>(
        loc, alloc.getResult());
    Value zero = b.create<arith::ConstantIndexOp>(loc, 0);
    Value ok =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, address, zero);
    for (Value size : alloc.getDynamicSizes())
      ok = b.create<arith::OrIOp>(
          loc, ok,
          b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::eq, size, zero));
    b.create<cf::AssertOp>(loc, ok, kMessage);
  }

  void runOnOperation() override {
    SmallVector<memref::AllocOp> allocs;
    getOperation().walk([&](memref::AllocOp op) {
      if (op->getParentOfType<gpu::GPUModuleOp>() == nullptr)
        allocs.push_back(op);
    });
    if (!allocs.empty() && isWasm32Host(getOperation())) {
      auto attr = getOperation()->getAttrOfType<StringAttr>("llvm.data_layout");
      if (!attr) {
        getOperation().emitError(
            "the wasm32 allocation check requires the target's data layout");
        return signalPassFailure();
      }
      llvm::DataLayout layout(attr.getValue());
      llvm::LLVMContext ctx;
      LLVM::TypeToLLVMIRTranslator types(ctx);
      LLVMTypeConverter converter(&getContext());
      for (auto alloc : allocs)
        if (failed(checkWasmSize(alloc, converter, types, layout)))
          return signalPassFailure();
    }
    for (memref::AllocOp alloc : allocs)
      check(alloc);
  }
};

// A task that parks can continue on another thread. Foreign code that calls a
// Vx function can keep state that belongs to its thread, so the task must stay
// on its thread until the Vx function returns
// (waiting_tasks_channels_and_task_errors.md, W9).
//
// Foreign code gets a Vx function only as a function value. So each function
// value that foreign code can get points to a wrapper. The wrapper calls
// `vx_callback_enter` and `vx_callback_exit` around the function. A direct
// call, or a call from Vx code through a function value that stays in Vx code,
// does not use the wrapper. A closure is the common case: its call function is
// a function value. The function value that autodiff gives to Enzyme stays as
// it is.
//
// The pass runs first, before the task lowering takes the address of each
// task body.
struct CountCallbacksPass
    : public PassWrapper<CountCallbacksPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CountCallbacksPass)

  llvm::StringRef getArgument() const override { return "vx-count-callbacks"; }

  llvm::StringRef getDescription() const override {
    return "Makes each function value tell the runtime when its function "
           "starts and returns";
  }

  static bool isEnzymeCall(Operation *user) {
    auto call = dyn_cast<func::CallOp>(user);
    return call && call.getCallee().starts_with("__enzyme_");
  }

  // Whether foreign code can get `start`, a function value. The walk follows
  // the value through the uses that keep it in Vx code. Any other use counts as
  // one that gives it to foreign code, so an unknown use costs only speed.
  //
  // A closure is a struct of its environment and its call function. So the
  // walk also follows a struct that holds the function value, with the
  // position of the value in it. A field read of another position, such as the
  // environment, does not get the function value.
  static bool
  mayReachForeignCode(Value start, ModuleOp module,
                      const llvm::StringMap<SmallVector<func::CallOp>> &callsTo,
                      const llvm::StringSet<> &hasFunctionValue) {
    using Position = SmallVector<int64_t, 2>;
    SmallVector<std::pair<Value, Position>> work{{start, {}}};
    std::set<std::pair<const void *, std::vector<int64_t>>> seen;
    auto follow = [&](Value v, ArrayRef<int64_t> pos) {
      if (seen.insert({v.getAsOpaquePointer(), {pos.begin(), pos.end()}})
              .second)
        work.push_back({v, Position(pos)});
    };
    // A stack slot, with the field that `addr` points to: the slot itself, or
    // a field that a GEP of constant indices picks. The slot is one that only
    // loads, stores and such GEPs use, so a value in it comes back out only
    // through its loads.
    auto slotField =
        [](Value addr) -> std::optional<std::pair<Value, Position>> {
      Value slot = addr;
      Position field;
      if (auto gep = addr.getDefiningOp<LLVM::GEPOp>()) {
        ArrayRef<int32_t> indices = gep.getRawConstantIndices();
        if (indices.empty() || indices[0] != 0 ||
            llvm::is_contained(indices, LLVM::GEPOp::kDynamicIndex))
          return std::nullopt;
        slot = gep.getBase();
        auto alloca = slot.getDefiningOp<LLVM::AllocaOp>();
        if (!alloca || alloca.getElemType() != gep.getElemType())
          return std::nullopt;
        field.append(indices.begin() + 1, indices.end());
      }
      if (!slot.getDefiningOp<LLVM::AllocaOp>())
        return std::nullopt;
      // A use of the slot, or of a field of it, that only reads or writes it.
      auto isLoadOrStore = [](OpOperand &use) {
        Operation *op = use.getOwner();
        if (isa<LLVM::LoadOp, LLVM::LifetimeStartOp, LLVM::LifetimeEndOp>(op))
          return true;
        auto store = dyn_cast<LLVM::StoreOp>(op);
        return store && store.getValue() != use.get();
      };
      for (OpOperand &use : slot.getUses()) {
        auto gep = dyn_cast<LLVM::GEPOp>(use.getOwner());
        if (gep && gep.getBase() == slot) {
          if (!llvm::all_of(gep.getResult().getUses(), isLoadOrStore))
            return std::nullopt;
        } else if (!isLoadOrStore(use)) {
          return std::nullopt;
        }
      }
      return std::make_pair(slot, field);
    };
    while (!work.empty()) {
      auto [v, pos] = work.pop_back_val();
      for (OpOperand &use : v.getUses()) {
        Operation *user = use.getOwner();
        if (isa<UnrealizedConversionCastOp>(user)) {
          follow(user->getResult(use.getOperandNumber()), pos);
        } else if (auto insert = dyn_cast<LLVM::InsertValueOp>(user)) {
          Position inner(insert.getPosition());
          if (use.get() == insert.getValue())
            inner.append(pos.begin(), pos.end());
          else
            inner = pos;
          follow(insert.getResult(), inner);
        } else if (auto extract = dyn_cast<LLVM::ExtractValueOp>(user)) {
          ArrayRef<int64_t> field = extract.getPosition();
          if (ArrayRef<int64_t>(pos).take_front(field.size()) == field &&
              field.size() <= pos.size())
            follow(extract.getResult(),
                   ArrayRef<int64_t>(pos).drop_front(field.size()));
        } else if (isa<func::CallIndirectOp>(user)) {
          if (use.getOperandNumber() != 0 || !pos.empty())
            return true;
        } else if (auto call = dyn_cast<func::CallOp>(user)) {
          if (isEnzymeCall(user))
            continue;
          auto callee = module.lookupSymbol<func::FuncOp>(call.getCallee());
          if (!callee || callee.isExternal())
            return true;
          follow(callee.getArgument(use.getOperandNumber()), pos);
        } else if (isa<func::ReturnOp>(user)) {
          // Foreign code that calls the function through a function value
          // gets what it returns.
          auto fn = user->getParentOfType<func::FuncOp>();
          if (hasFunctionValue.contains(fn.getSymName()))
            return true;
          auto calls = callsTo.find(fn.getSymName());
          if (calls != callsTo.end())
            for (func::CallOp call : calls->second)
              follow(call.getResult(use.getOperandNumber()), pos);
        } else if (auto store = dyn_cast<LLVM::StoreOp>(user)) {
          auto stored = slotField(store.getAddr());
          if (store.getValue() != v || !stored)
            return true;
          // Where the function value is in the slot.
          Position inSlot = stored->second;
          inSlot.append(pos.begin(), pos.end());
          SmallVector<Value> addrs{stored->first};
          for (Operation *slotUser : stored->first.getUsers())
            if (isa<LLVM::GEPOp>(slotUser))
              addrs.push_back(slotUser->getResult(0));
          for (Value addr : addrs) {
            auto read = slotField(addr);
            if (!read)
              return true;
            Position loaded = read->second;
            if (loaded.size() > inSlot.size() ||
                !llvm::equal(loaded, ArrayRef<int64_t>(inSlot).take_front(
                                         loaded.size())))
              continue;
            for (Operation *addrUser : addr.getUsers())
              if (auto load = dyn_cast<LLVM::LoadOp>(addrUser))
                follow(load.getResult(),
                       ArrayRef<int64_t>(inSlot).drop_front(loaded.size()));
          }
        } else if (auto branch = dyn_cast<BranchOpInterface>(user)) {
          std::optional<BlockArgument> arg =
              branch.getSuccessorBlockArgument(use.getOperandNumber());
          if (!arg)
            return true;
          follow(*arg, pos);
        } else {
          return true;
        }
      }
    }
    return false;
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = module.getContext();
    SmallVector<func::ConstantOp> values;
    llvm::StringMap<SmallVector<func::CallOp>> callsTo;
    llvm::StringSet<> hasFunctionValue;
    for (auto fn : module.getOps<func::FuncOp>())
      fn.walk([&](Operation *op) {
        if (auto c = dyn_cast<func::ConstantOp>(op)) {
          values.push_back(c);
          hasFunctionValue.insert(c.getValue());
        } else if (auto call = dyn_cast<func::CallOp>(op)) {
          callsTo[call.getCallee()].push_back(call);
        }
      });
    auto runtimeFn = [&](llvm::StringRef name) {
      if (auto fn = module.lookupSymbol<func::FuncOp>(name))
        return fn;
      OpBuilder b = OpBuilder::atBlockBegin(module.getBody());
      auto fn = func::FuncOp::create(b, module.getLoc(), name,
                                     FunctionType::get(ctx, {}, {}));
      fn.setPrivate();
      return fn;
    };
    llvm::StringMap<func::FuncOp> wrappers;
    for (func::ConstantOp value : values) {
      auto target = module.lookupSymbol<func::FuncOp>(value.getValue());
      if (!target || target.isExternal() ||
          !mayReachForeignCode(value.getResult(), module, callsTo,
                               hasFunctionValue))
        continue;
      func::FuncOp &wrapper = wrappers[target.getSymName()];
      if (!wrapper) {
        func::FuncOp enter = runtimeFn("vx_callback_enter");
        func::FuncOp exit = runtimeFn("vx_callback_exit");
        // The location of `target` can name its debug-info subprogram, and
        // LLVM refuses two functions with one subprogram.
        Location loc = UnknownLoc::get(ctx);
        OpBuilder b(target);
        b.setInsertionPointAfter(target);
        wrapper = func::FuncOp::create(
            b, loc, (target.getSymName() + ".from_foreign").str(),
            target.getFunctionType());
        wrapper.setPrivate();
        if (ArrayAttr args = target.getAllArgAttrs())
          wrapper.setAllArgAttrs(args);
        if (ArrayAttr results = target.getAllResultAttrs())
          wrapper.setAllResultAttrs(results);
        Block *entry = wrapper.addEntryBlock();
        b.setInsertionPointToStart(entry);
        func::CallOp::create(b, loc, enter, ValueRange{});
        auto call = func::CallOp::create(b, loc, target, entry->getArguments());
        func::CallOp::create(b, loc, exit, ValueRange{});
        func::ReturnOp::create(b, loc, call.getResults());
      }
      value.setValueAttr(FlatSymbolRefAttr::get(wrapper.getSymNameAttr()));
    }
    if (wrappers.empty())
      markAllAnalysesPreserved();
  }
};

// A program can declare a C function that a lowering also calls: `malloc` and
// `free` for a heap buffer or a task, `aligned_alloc` for an aligned buffer,
// `realloc` for `vx.heap_grow`.
// The lowerings look for an `llvm.func`, but the program's declaration is a
// `func.func` until convert-func-to-llvm, so they made a second one. This pass
// turns the program's declaration, and the calls to it, into that `llvm.func`.
// The checker refuses a declaration of another type (E3059), and the pass
// leaves one alone.
struct LibcExternsToLLVMPass
    : public PassWrapper<LibcExternsToLLVMPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LibcExternsToLLVMPass)

  llvm::StringRef getArgument() const override {
    return "vx-libc-externs-to-llvm";
  }

  llvm::StringRef getDescription() const override {
    return "Shares C allocator declarations between Vx code and the lowerings";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = module.getContext();
    Type none = LLVM::LLVMVoidType::get(ctx);
    bool changed = false;
    for (auto [name, type] : vx::allocatorTypes(ctx)) {
      auto decl = module.lookupSymbol<func::FuncOp>(name);
      if (!decl || !decl.isExternal())
        continue;
      FunctionType declType = decl.getFunctionType();
      if (declType.getNumResults() > 1)
        continue;
      Type result = declType.getNumResults() ? declType.getResult(0) : none;
      if (LLVM::LLVMFunctionType::get(result, declType.getInputs()) != type)
        continue;
      auto uses = decl.getSymbolUses(module);
      if (!uses || llvm::any_of(*uses, [](const SymbolTable::SymbolUse &use) {
            return !isa<func::CallOp, func::ConstantOp, LLVM::AddressOfOp>(
                use.getUser());
          }))
        continue;
      OpBuilder b(decl);
      auto fn = LLVM::LLVMFuncOp::create(b, decl.getLoc(), name, type);
      for (const auto &use : *uses) {
        Operation *op = use.getUser();
        b.setInsertionPoint(op);
        if (auto call = dyn_cast<func::CallOp>(op)) {
          auto replacement =
              LLVM::CallOp::create(b, op->getLoc(), fn, call.getOperands());
          call.replaceAllUsesWith(replacement->getResults());
        } else if (auto address = dyn_cast<func::ConstantOp>(op)) {
          Value ptr = LLVM::AddressOfOp::create(b, op->getLoc(), fn);
          auto cast = UnrealizedConversionCastOp::create(
              b, op->getLoc(), address.getType(), ptr);
          address.replaceAllUsesWith(cast.getResult(0));
        } else {
          // An llvm.mlir.addressof names the symbol, so it finds the new
          // function once the old declaration is gone.
          continue;
        }
        op->erase();
      }
      decl.erase();
      changed = true;
    }
    // A module this pass left alone is not verified again here. The pass runs
    // first, and a module that is not valid until convert-vx-to-standard
    // rewrites it was reported here.
    if (!changed)
      markAllAnalysesPreserved();
  }
};

// A failed `cf.assert` in host code writes its message and a newline to
// standard error, and then aborts. `convert-cf-to-llvm` would print it with
// `puts`, to standard output, where it mixes with what the program prints, and
// an empty message printed a newline there. An empty message prints nothing. A
// `cf.assert` in a `gpu.module` is left for `convert-gpu-to-nvvm`, which makes
// it `__assertfail`. The message goes through libc's `write`, so an object that
// `--action emit-obj` builds needs no Vx runtime library for it.
//
// A `vx.check_same_size` becomes a message with both sizes, through libc's
// `dprintf`. In a program that has a `dprintf` of its own, it becomes a
// `cf.assert`, and the message does not give the sizes.
struct LowerHostAssertsPass
    : public PassWrapper<LowerHostAssertsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerHostAssertsPass)

  llvm::StringRef getArgument() const override {
    return "vx-lower-host-asserts";
  }

  llvm::StringRef getDescription() const override {
    return "Lowers a host cf.assert to a message on standard error and abort";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<LLVM::LLVMDialect, cf::ControlFlowDialect,
                    arith::ArithDialect>();
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    SmallVector<cf::AssertOp> asserts;
    module.walk([&](cf::AssertOp op) {
      if (!op->getParentOfType<gpu::GPUModuleOp>())
        asserts.push_back(op);
    });
    SmallVector<vx::CheckSameSizeOp> sizeChecks;
    module.walk([&](vx::CheckSameSizeOp op) {
      // This pass lowers a size check only on the host.
      assert(!op->getParentOfType<gpu::GPUModuleOp>() &&
             "a size check is in a gpu.module");
      sizeChecks.push_back(op);
    });
    if (asserts.empty() && sizeChecks.empty()) {
      markAllAnalysesPreserved();
      return;
    }
    MLIRContext *ctx = module.getContext();
    Type ptr = LLVM::LLVMPointerType::get(ctx);
    Type i32 = IntegerType::get(ctx, 32);
    Type i64 = IntegerType::get(ctx, 64);
    unsigned count = 0;
    const bool ownDprintf = module.lookupSymbol("dprintf") != nullptr;
    for (vx::CheckSameSizeOp op : sizeChecks) {
      Location loc = op.getLoc();
      OpBuilder b(op);
      Value ok = arith::CmpIOp::create(b, loc, arith::CmpIPredicate::eq,
                                       op.getFirst(), op.getSecond());
      if (ownDprintf) {
        asserts.push_back(cf::AssertOp::create(b, loc, ok, op.getMessage()));
        op.erase();
        continue;
      }
      Block *before = op->getBlock();
      Block *after = before->splitBlock(op->getNextNode());
      Block *fail = b.createBlock(after);
      std::string format = (op.getMessage() + ": %lld and %lld\n").str();
      format.push_back('\0');
      Value text = LLVM::createGlobalString(
          loc, b, ("__vx_assert_msg_" + llvm::Twine(count++)).str(), format,
          LLVM::Linkage::Internal);
      auto print = LLVM::lookupOrCreateFn(b, module, "dprintf", {i32, ptr}, i32,
                                          /*isVarArg=*/true);
      assert(succeeded(print) && "dprintf has one declaration");
      Value stderrFd =
          LLVM::ConstantOp::create(b, loc, i32, b.getI32IntegerAttr(2));
      Value first = arith::IndexCastOp::create(b, loc, i64, op.getFirst());
      Value second = arith::IndexCastOp::create(b, loc, i64, op.getSecond());
      LLVM::CallOp::create(b, loc, *print,
                           ValueRange{stderrFd, text, first, second});
      stopHost(b, loc, module);
      b.setInsertionPointToEnd(before);
      cf::CondBranchOp::create(b, loc, ok, after, fail);
      op.erase();
    }
    for (cf::AssertOp op : asserts) {
      Location loc = op.getLoc();
      Block *before = op->getBlock();
      Block *after = before->splitBlock(op->getNextNode());
      OpBuilder b(ctx);
      Block *fail = b.createBlock(after);
      if (!op.getMsg().empty())
        writeHostError(b, loc, module,
                       "__vx_assert_msg_" + llvm::Twine(count++),
                       (op.getMsg() + "\n").str());
      stopHost(b, loc, module);
      b.setInsertionPointToEnd(before);
      cf::CondBranchOp::create(b, loc, op.getArg(), after, fail);
      op.erase();
    }
  }
};

// The host half of `orderRelaxedReads`. The device half runs in
// `deviceImageOf`, which compiles each kernel to PTX before this pass.
struct OrderRelaxedReadsPass
    : public PassWrapper<OrderRelaxedReadsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(OrderRelaxedReadsPass)

  llvm::StringRef getArgument() const override {
    return "vx-order-relaxed-reads";
  }

  llvm::StringRef getDescription() const override {
    return "Makes each relaxed atomic read an acquire read, unless "
           "-fweak-relaxed-atomics was given";
  }

  void runOnOperation() override {
    if (!weakRelaxedAtomics(getOperation()))
      orderRelaxedReads(getOperation());
  }
};

// A function the program defines is hidden and dso_local: the linked
// executable does not export it. An exported `write` replaced libc's for the
// shared runtime library too, so `print`, which calls `write`, called the
// program's function instead. A private function, marked `vx.private`, gets
// internal linkage: no other object file can call it. `main` keeps its C name.
// Each kernel entry point `_mlir_ciface_<kernel>`, which the dispatch runtime
// looks up by name, stays exported as `_vx_ciface_<kernel>`, so every symbol
// Vx exports starts with `_vx_`. Functions in an `extern` block are
// declarations, and keep their C names. An `extern fn` carries `vx.pub` and
// stays exported under its own name.
struct HideProgramSymbolsPass
    : public PassWrapper<HideProgramSymbolsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(HideProgramSymbolsPass)

  llvm::StringRef getArgument() const override {
    return "vx-hide-program-symbols";
  }

  llvm::StringRef getDescription() const override {
    return "Hides the functions a program defines, gives the private ones "
           "internal linkage, and names the ones it exports `_vx_...`";
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    llvm::SmallVector<LLVM::LLVMFuncOp> entryPoints;
    module.walk([&](LLVM::LLVMFuncOp func) {
      llvm::StringRef name = func.getSymName();
      if (func.isExternal() || name == "main")
        return;
      if (name.starts_with("_mlir_ciface_")) {
        entryPoints.push_back(func);
        return;
      }
      if (func->removeAttr("vx.pub"))
        return;
      if (func->removeAttr("vx.private")) {
        func.setLinkage(LLVM::Linkage::Internal);
        return;
      }
      // LLVM requires default visibility for locally linked definitions.
      if (func.getLinkage() == LLVM::Linkage::Internal ||
          func.getLinkage() == LLVM::Linkage::Private)
        return;
      func.setVisibility_(LLVM::Visibility::Hidden);
      func.setDsoLocal(true);
    });
    for (LLVM::LLVMFuncOp func : entryPoints) {
      std::string exported =
          ("_vx_ciface_" + func.getSymName().drop_front(
                               llvm::StringRef("_mlir_ciface_").size()))
              .str();
      auto newName = StringAttr::get(module.getContext(), exported);
      if (failed(SymbolTable::replaceAllSymbolUses(func, newName, module))) {
        func.emitError("cannot rename the kernel entry point to ") << exported;
        return signalPassFailure();
      }
      func.setSymName(exported);
    }
  }
};

// Each function the program defines probes each page of its stack frame
// before it uses it. A task stack has one guard page below it
// (waiting_tasks_channels_and_task_errors.md, W3), and a frame larger than a
// page could otherwise reach past the guard page into other memory.
struct ProbeStackPass
    : public PassWrapper<ProbeStackPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ProbeStackPass)

  llvm::StringRef getArgument() const override { return "vx-probe-stack"; }

  llvm::StringRef getDescription() const override {
    return "Makes each function probe the pages of its stack frame";
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = module.getContext();
    Attribute probe = ArrayAttr::get(ctx, {StringAttr::get(ctx, "probe-stack"),
                                           StringAttr::get(ctx, "inline-asm")});
    for (auto func : module.getOps<LLVM::LLVMFuncOp>()) {
      if (func.isExternal())
        continue;
      llvm::SmallVector<Attribute> attrs;
      if (ArrayAttr passthrough = func.getPassthroughAttr())
        attrs.append(passthrough.begin(), passthrough.end());
      attrs.push_back(probe);
      func.setPassthroughAttr(ArrayAttr::get(ctx, attrs));
    }
  }
};

// Each function the program defines tells LLVM the width in bits of the widest
// vector that it takes, returns or uses, as clang does. Without this attribute,
// the X86 backend assumes that a function may need 512-bit vectors. It then
// uses 512-bit registers even on a CPU that prefers 256-bit vectors, and the
// SLP vectorizer made slower code for `keccak_f1600` on a Xeon.
struct MinLegalVectorWidthPass
    : public PassWrapper<MinLegalVectorWidthPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(MinLegalVectorWidthPass)

  llvm::StringRef getArgument() const override {
    return "vx-min-legal-vector-width";
  }

  llvm::StringRef getDescription() const override {
    return "Gives each function the width of its widest vector";
  }

  // The bits of the widest vector in `type`, inside structs and arrays too. A
  // lane that is not a number counts as 64 bits, so the width is never too
  // small. A lane narrower than a byte counts as a byte: x86 passes a mask of
  // 64 lanes as 64 bytes, and a caller and its callee must agree on that.
  static uint64_t vectorBits(Type type) {
    if (auto vector = dyn_cast<VectorType>(type)) {
      Type lane = vector.getElementType();
      uint64_t laneBits =
          lane.isIntOrFloat() ? lane.getIntOrFloatBitWidth() : 64;
      return std::max<uint64_t>(laneBits, 8) * vector.getNumElements();
    }
    if (auto array = dyn_cast<LLVM::LLVMArrayType>(type))
      return vectorBits(array.getElementType());
    uint64_t widest = 0;
    if (auto structType = dyn_cast<LLVM::LLVMStructType>(type))
      for (Type field : structType.getBody())
        widest = std::max(widest, vectorBits(field));
    return widest;
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    MLIRContext *ctx = module.getContext();
    for (auto func : module.getOps<LLVM::LLVMFuncOp>()) {
      if (func.isExternal())
        continue;
      LLVM::LLVMFunctionType type = func.getFunctionType();
      uint64_t widest = vectorBits(type.getReturnType());
      for (Type param : type.getParams())
        widest = std::max(widest, vectorBits(param));
      // Each vector that the body makes is an operand of a later operation.
      // A call is one too: the caller passes its vector arguments in registers
      // of the same width as the function that it calls.
      func.walk([&](Operation *op) {
        for (Type t : op->getOperandTypes())
          widest = std::max(widest, vectorBits(t));
      });
      llvm::SmallVector<Attribute> attrs;
      if (ArrayAttr passthrough = func.getPassthroughAttr())
        attrs.append(passthrough.begin(), passthrough.end());
      attrs.push_back(
          ArrayAttr::get(ctx, {StringAttr::get(ctx, "min-legal-vector-width"),
                               StringAttr::get(ctx, std::to_string(widest))}));
      func.setPassthroughAttr(ArrayAttr::get(ctx, attrs));
    }
  }
};

// `promoteOwnedBuffers` marks the lifetime of a stack buffer by its pointer.
// LLVM wants the `alloca` itself, so this pass follows the pointer back through
// the memref descriptor to the alloca. A marker that it cannot follow is
// erased: with no markers, the buffer lives for the whole call.
struct LifetimeMarkersOnAllocasPass
    : public PassWrapper<LifetimeMarkersOnAllocasPass,
                         OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LifetimeMarkersOnAllocasPass)

  llvm::StringRef getArgument() const override {
    return "vx-lifetime-markers-on-allocas";
  }

  llvm::StringRef getDescription() const override {
    return "Makes each lifetime marker of a stack buffer name its alloca";
  }

  // The alloca that `ptr` points to, or null.
  static LLVM::AllocaOp allocaOf(Value ptr) {
    if (auto toPtr = ptr.getDefiningOp<LLVM::IntToPtrOp>())
      ptr = toPtr.getArg();
    if (auto toInt = ptr.getDefiningOp<LLVM::PtrToIntOp>())
      ptr = toInt.getArg();
    auto field = ptr.getDefiningOp<LLVM::ExtractValueOp>();
    if (!field)
      return ptr.getDefiningOp<LLVM::AllocaOp>();
    // The aligned pointer is field 1 of a memref descriptor.
    if (field.getPosition() != ArrayRef<int64_t>{1})
      return nullptr;
    Value descriptor = field.getContainer();
    while (auto insert = descriptor.getDefiningOp<LLVM::InsertValueOp>()) {
      if (insert.getPosition() == ArrayRef<int64_t>{1})
        return insert.getValue().getDefiningOp<LLVM::AllocaOp>();
      descriptor = insert.getContainer();
    }
    return nullptr;
  }

  void runOnOperation() override {
    SmallVector<Operation *> markers;
    getOperation().walk([&](Operation *op) {
      if (isa<LLVM::LifetimeStartOp, LLVM::LifetimeEndOp>(op))
        markers.push_back(op);
    });
    for (Operation *marker : markers) {
      if (LLVM::AllocaOp alloca = allocaOf(marker->getOperand(0)))
        marker->setOperand(0, alloca.getResult());
      else
        marker->erase();
    }
  }
};

static std::unique_ptr<Pass> createLifetimeMarkersOnAllocasPass() {
  return std::make_unique<LifetimeMarkersOnAllocasPass>();
}

// Upstream's `inline` pass inlines every call it can. A function that calls
// another three times, which calls another three times, and so on, then holds
// 3^depth copies of the innermost one, and compile time grows the same way.
//
// This pass inlines a call only when the function called has at most
// `kMaxInlinedOps` operations. The inliner works from callees up to callers,
// so a callee is measured after its own calls were inlined, and every inlined
// call adds at most that many operations. LLVM's inliner still runs
// afterwards, at -O1 and above, and weighs the remaining calls itself.
//
// A callee of more than `kMaxCallingOps` operations that still makes calls is
// also left to LLVM. Such a callee is often the slow path of a fast path,
// such as the part of `RefArena::alloc` that allocates a chunk. Inlined here,
// it makes the fast path too large for anything to inline. A callee that makes
// no calls, such as the hash of a key, is inlined here: it folds with the
// values of its caller, which LLVM's inliner does not see in its measure.
struct BoundedInlinerPass
    : public PassWrapper<BoundedInlinerPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BoundedInlinerPass)

  static constexpr unsigned kMaxInlinedOps = 200;
  static constexpr unsigned kMaxCallingOps = 50;

  llvm::StringRef getArgument() const override { return "vx-inline"; }

  llvm::StringRef getDescription() const override {
    return "Inlines calls to small functions";
  }

  static LogicalResult runNested(Pass &pass, OpPassManager &pipeline,
                                 Operation *op) {
    return static_cast<BoundedInlinerPass &>(pass).runPipeline(pipeline, op);
  }

  static bool worthInlining(const Inliner::ResolvedCall &call) {
    Region *body = call.targetNode->getCallableRegion();
    if (!body)
      return false;
    // MLIR's inliner takes the last operation of a `func.func` with one block
    // to be a return. An `mlir!` block that ends in `llvm.unreachable` has that
    // shape, and the inliner lost the `llvm.unreachable`. Such a callee stays a
    // call.
    if (isa<func::FuncOp>(body->getParentOp()) && body->hasOneBlock() &&
        (body->front().empty() || !isa<func::ReturnOp>(body->front().back())))
      return false;
    // A function that LLVM must not inline, such as one declared `-> !`,
    // stays a call here too.
    if (auto passthrough =
            body->getParentOp()->getAttrOfType<ArrayAttr>("passthrough"))
      for (Attribute a : passthrough)
        if (auto name = dyn_cast<StringAttr>(a);
            name && name.getValue() == "noinline")
          return false;
    unsigned ops = 0;
    bool calls = false;
    body->walk([&](Operation *op) {
      ++ops;
      calls |= isa<CallOpInterface>(op);
    });
    return ops <= kMaxInlinedOps && (ops <= kMaxCallingOps || !calls);
  }

  void runOnOperation() override {
    InlinerConfig config;
    config.setDefaultPipeline(
        [](OpPassManager &pm) { pm.addPass(createCanonicalizerPass()); });
    config.setMaxInliningIterations(4);
    Inliner inliner(getOperation(), getAnalysis<CallGraph>(), *this,
                    getAnalysisManager(), runNested, config, worthInlining);
    if (failed(inliner.doInlining()))
      signalPassFailure();
  }
};

// LLVM's inliner and `vx-inline` never inline a function into itself. GCC
// does, and in a function that walks a tree that removes most calls: half the
// nodes of a full binary tree are leaves.
//
// This pass copies the body of a small function into each call that it makes
// to itself, and then into each call in the copies, `kLevels` times. The
// copies come from the body as it was before the pass. A function with two
// such calls then holds 1 + 2 + 4 copies of its body and makes 8 calls, each
// `kLevels + 1` levels further down. The pass stops before the function grows
// past `kMaxGrownOps` operations.
struct RecursionInlinerPass
    : public PassWrapper<RecursionInlinerPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RecursionInlinerPass)

  static constexpr unsigned kLevels = 2;
  static constexpr unsigned kMaxOps = 100;
  static constexpr unsigned kMaxGrownOps = 800;

  llvm::StringRef getArgument() const override { return "vx-inline-recursion"; }

  llvm::StringRef getDescription() const override {
    return "Inlines a small function into the calls it makes to itself, two "
           "levels deep";
  }

  static unsigned countOps(Region &body) {
    unsigned ops = 0;
    body.walk([&](Operation *) { ++ops; });
    return ops;
  }

  static SmallVector<func::CallOp> callsToItself(func::FuncOp f) {
    SmallVector<func::CallOp> calls;
    f.walk([&](func::CallOp call) {
      if (call.getCallee() == f.getSymName())
        calls.push_back(call);
    });
    return calls;
  }

  // The checks of `BoundedInlinerPass::worthInlining`, and the size limit.
  static bool mayCopy(func::FuncOp f) {
    if (f.isExternal())
      return false;
    Region &body = f.getBody();
    if (body.hasOneBlock() &&
        (body.front().empty() || !isa<func::ReturnOp>(body.front().back())))
      return false;
    if (auto passthrough = f->getAttrOfType<ArrayAttr>("passthrough"))
      for (Attribute a : passthrough)
        if (auto name = dyn_cast<StringAttr>(a);
            name && name.getValue() == "noinline")
          return false;
    return countOps(body) <= kMaxOps;
  }

  void runOnOperation() override {
    InlinerInterface interface(&getContext());
    InlinerConfig config;
    for (auto f : getOperation().getOps<func::FuncOp>()) {
      if (!mayCopy(f) || callsToItself(f).empty())
        continue;
      func::FuncOp original = f.clone();
      unsigned originalOps = countOps(original.getBody());
      for (unsigned level = 0; level < kLevels; ++level) {
        SmallVector<func::CallOp> calls = callsToItself(f);
        if (calls.empty() ||
            countOps(f.getBody()) + calls.size() * originalOps > kMaxGrownOps)
          break;
        for (func::CallOp call : calls)
          if (succeeded(inlineCall(interface, config.getCloneCallback(), call,
                                   original, &original.getBody())))
            call.erase();
      }
      original.erase();
    }
  }
};

// A loop that computes a variable from its own value, as `s = (s * A + B) % C`,
// waits for each remainder before it starts the next one. LLVM computes a
// remainder by a constant as `x - (x * magic >> k) * C`, three multiplications
// in a row. When `s * A + B` stays below 2^32, the same remainder is the high
// half of `(s * (A * M) + B * M) * C`, with `M = 2^64 / C + 1` and the first
// products taken modulo 2^64 (Lemire, Kaser and Kurz, "Faster Remainder by
// Direct Computation", 2019). That is two multiplications in a row.
//
// The pass rewrites an `i32` `arith.remui` by a constant that is not a power
// of two, when the remainder goes back to a local variable and its dividend is
// `s * A + B` for a load `s` of the same variable. Each value stored to the
// variable must be a constant or a remainder by a constant, and the largest
// one must keep `s * A + B` below 2^32. Only such a chain changes: no
// vectorizer can vectorize it, and LLVM's own form vectorizes better.
struct RemainderByMultiplyPass
    : public PassWrapper<RemainderByMultiplyPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RemainderByMultiplyPass)

  llvm::StringRef getArgument() const override {
    return "vx-remainder-by-multiply";
  }

  llvm::StringRef getDescription() const override {
    return "Computes a remainder by a constant that a loop feeds back to its "
           "own variable as the high half of a product";
  }

  // `rem` becomes the high half of `(s * a * m + b * m) * c`.
  struct Rewrite {
    arith::RemUIOp rem;
    Value s;
    uint64_t a;
    uint64_t b;
    uint64_t c;
  };

  static std::optional<uint64_t> constantOf(Value v) {
    APInt value;
    if (!matchPattern(v, m_ConstantInt(&value)) || value.getActiveBits() > 64)
      return std::nullopt;
    return value.getZExtValue();
  }

  // The largest value of `variable`, when only loads and stores use it and
  // each stored value is a constant or a remainder by a constant.
  static std::optional<uint64_t> largestValue(memref::AllocaOp variable) {
    uint64_t largest = 0;
    for (Operation *user : variable->getUsers()) {
      if (isa<memref::LoadOp>(user))
        continue;
      auto store = dyn_cast<memref::StoreOp>(user);
      if (!store || store.getMemRef() != variable.getResult())
        return std::nullopt;
      Value stored = store.getValueToStore();
      std::optional<uint64_t> bound;
      if (auto rem = stored.getDefiningOp<arith::RemUIOp>()) {
        if (std::optional<uint64_t> c = constantOf(rem.getRhs()); c && *c > 0)
          bound = *c - 1;
      } else {
        bound = constantOf(stored);
      }
      if (!bound)
        return std::nullopt;
      largest = std::max(largest, *bound);
    }
    return largest;
  }

  // `x` as `s * a + b` for a load `s`, with `a` and `b` constants. The
  // canonicalizer puts the constant on the right of `+` and `*`.
  static std::optional<std::tuple<memref::LoadOp, uint64_t, uint64_t>>
  loadTimesPlus(Value x) {
    uint64_t a = 1;
    uint64_t b = 0;
    if (auto add = x.getDefiningOp<arith::AddIOp>()) {
      std::optional<uint64_t> k = constantOf(add.getRhs());
      if (!k)
        return std::nullopt;
      b = *k;
      x = add.getLhs();
    }
    if (auto mul = x.getDefiningOp<arith::MulIOp>()) {
      std::optional<uint64_t> k = constantOf(mul.getRhs());
      if (!k)
        return std::nullopt;
      a = *k;
      x = mul.getLhs();
    }
    auto load = x.getDefiningOp<memref::LoadOp>();
    if (!load || a == 0)
      return std::nullopt;
    return std::make_tuple(load, a, b);
  }

  void runOnOperation() override {
    SmallVector<Rewrite> rewrites;
    getOperation().walk([&](arith::RemUIOp rem) {
      if (!rem.getType().isInteger(32))
        return;
      std::optional<uint64_t> c = constantOf(rem.getRhs());
      if (!c || *c < 2 || llvm::isPowerOf2_64(*c))
        return;
      auto parts = loadTimesPlus(rem.getLhs());
      if (!parts)
        return;
      auto [load, a, b] = *parts;
      auto variable = load.getMemRef().getDefiningOp<memref::AllocaOp>();
      if (!variable || variable.getType().getRank() != 0)
        return;
      bool storedBack = llvm::any_of(rem->getUsers(), [&](Operation *user) {
        auto store = dyn_cast<memref::StoreOp>(user);
        return store && store.getMemRef() == variable.getResult() &&
               store.getValueToStore() == rem.getResult();
      });
      if (!storedBack)
        return;
      std::optional<uint64_t> largest = largestValue(variable);
      if (!largest || b > UINT32_MAX || *largest > (UINT32_MAX - b) / a)
        return;
      rewrites.push_back({rem, load.getResult(), a, b, *c});
    });

    for (Rewrite &r : rewrites) {
      OpBuilder b(r.rem);
      Location loc = r.rem.getLoc();
      Type i64 = b.getI64Type();
      Type i128 = b.getIntegerType(128);
      uint64_t m = UINT64_MAX / r.c + 1;
      Value t =
          b.create<arith::MulIOp>(loc, b.create<arith::ExtUIOp>(loc, i64, r.s),
                                  b.create<arith::ConstantIntOp>(
                                      loc, i64, static_cast<int64_t>(r.a * m)));
      if (r.b != 0)
        t = b.create<arith::AddIOp>(
            loc, t,
            b.create<arith::ConstantIntOp>(loc, i64,
                                           static_cast<int64_t>(r.b * m)));
      Value product = b.create<arith::MulIOp>(
          loc, b.create<arith::ExtUIOp>(loc, i128, t),
          b.create<arith::ConstantIntOp>(loc, i128, static_cast<int64_t>(r.c)));
      Value high = b.create<arith::ShRUIOp>(
          loc, product, b.create<arith::ConstantIntOp>(loc, i128, 64));
      Value remainder = b.create<arith::TruncIOp>(loc, r.rem.getType(), high);
      r.rem.replaceAllUsesWith(remainder);
      r.rem.erase();
    }
  }
};

} // namespace

namespace mlir {
namespace vx {
std::unique_ptr<Pass> createExpandNarrowFloatsPass();
std::unique_ptr<Pass> createCAbiPass();
std::unique_ptr<Pass> createRemoveUnseenDropScopesPass();

void registerVxPasses() {
  registerSimdTargets();
  mlir::registerPass(createExpandNarrowFloatsPass);
  mlir::registerPass(createCAbiPass);
  mlir::registerPass(createRemoveUnseenDropScopesPass);
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<ConvertVxToStandardPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<ConvertVxToLLVMPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<NormalizeStackBuffersPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<PromoteBuffersToStackPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<FuseAndTileLoopsPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<RaiseLoopAccessesPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<UnrollLoopsPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<ExpandStridedMetadataPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<OnFunctionsUsingPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<LinalgToAffineLoopsPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<LinalgToLoopsPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<ReorderableReductionsPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<CheckIntegerDivisionPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<CheckTensorSizesPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<CheckTensorIndicesPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<CheckTensorAllocsPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<CheckHeapAllocsPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<HideProgramSymbolsPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<ProbeStackPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<MinLegalVectorWidthPass>();
  });
  mlir::registerPass(createLifetimeMarkersOnAllocasPass);
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<OrderRelaxedReadsPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<CountCallbacksPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<LibcExternsToLLVMPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<LowerHostAssertsPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<BoundedInlinerPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<RecursionInlinerPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return std::make_unique<RemainderByMultiplyPass>();
  });
  mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
    return createFlattenSpirvKernelArgsPass();
  });
}
} // namespace vx
} // namespace mlir
