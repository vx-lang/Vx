// Metal Shading Language for the kernels of a `gpu.module`, for the Apple GPU.
//
// A kernel arrives here as the NVPTX pipeline gets it: a CFG, with each local
// in a stack slot. Metal takes structured code. So this inlines the functions
// that a kernel calls, turns the stack slots of numbers into values, and lifts
// the CFG to `scf.while` and `scf.if`. Then it prints MSL. An op that the
// printer does not know is an error that names the op.
//
// The binding convention. runtime/metal_dispatch.mm reads the same one.
// - Each memref parameter is one buffer, `[[buffer(i)]]`, in parameter order.
// - After them, one buffer of 32-bit words holds everything else, in parameter
//   order. A memref takes 2 + 2 * rank words: the index of its aligned pointer
//   in its buffer, its offset, its sizes and its strides. A scalar of up to 32
//   bits takes one word. A 64-bit scalar takes two, the low word first.
// - A comment line `// vx.kernel <name> <param>...` before each kernel gives
//   its parameters: `m<rank>` for a memref, with `r` when the kernel only
//   reads it, and the MLIR type of a scalar (`i32`, `f32`, `index`, ...).
// - A kernel with asserts has a line `// vx.assert <name> <number> <message>`
//   for each, numbered from 1, with the message percent-encoded. It takes one
//   more buffer, a zeroed `uint`. A failed assert stores its number there.
// - `index` is a 32-bit `int`. The runtime refuses a buffer of 2^31 elements
//   or more, so no index can overflow.

#include "RegisterTiles.h"
#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ControlFlowToSCF/ControlFlowToSCF.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/Extensions/InlinerExtension.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/MemRef/IR/MemRefMemorySlot.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/Patterns.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/DataLayoutInterfaces.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/CFGToSCF.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Inliner.h"
#include "mlir/Transforms/InliningUtils.h"
#include "mlir/Transforms/Mem2Reg.h"
#include "mlir/Transforms/Passes.h"
#include "mlir/Transforms/SROA.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"
#include <algorithm>
#include <functional>
#include <map>

#include <string>

using namespace mlir;

namespace {

// Lifts a kernel's CFG. A kernel returns nothing, so the end of a path that
// never returns is a `gpu.return`.
struct KernelToSCF : public ControlFlowToSCFTransformation {
  FailureOr<Operation *> createUnreachableTerminator(Location loc,
                                                     OpBuilder &builder,
                                                     Region &) override {
    return gpu::ReturnOp::create(builder, loc, ValueRange{}).getOperation();
  }
};

// The gpu dialect does not allow a function body in a `gpu.func`. So the
// inliner pass leaves every call in a kernel.
struct KernelInliner : public InlinerInterface {
  KernelInliner(MLIRContext *context) : InlinerInterface(context) {}
  bool isLegalToInline(Region *dest, Region *src, bool wouldBeCloned,
                       IRMapping &mapping) const override {
    return isa<gpu::GPUFuncOp>(dest->getParentOp()) ||
           InlinerInterface::isLegalToInline(dest, src, wouldBeCloned, mapping);
  }
  // The vx dialect has no inliner interface. Its scheduling hint, which an
  // `mlir!` block can hold, depends on no value of the function.
  bool isLegalToInline(Operation *op, Region *dest, bool wouldBeCloned,
                       IRMapping &mapping) const override {
    return op->getName().getStringRef() == "vx.subgroup_schedule_barrier" ||
           InlinerInterface::isLegalToInline(op, dest, wouldBeCloned, mapping);
  }
};

// The threadgroup memory of a threadgroup on every Apple GPU (Metal Feature
// Set Tables, "Maximum total threadgroup memory allocation").
constexpr int64_t metalThreadgroupBytes = 32 * 1024;

// A loop of constant bounds with at most this many passes is unrolled.
constexpr int64_t maxUnrolledTrips = 16;

// The threads of a SIMD-group on every Apple GPU that Vx compiles for.
constexpr int64_t simdgroupThreads = 32;

// Where a memref's elements are: `ptr[origin + i0 * strides[0] + ...]`.
// `origin` is the index of the memref's first element in `ptr`.
struct View {
  std::string ptr;
  std::string origin;
  // The index of the memref's aligned pointer in `ptr`. A reinterpret_cast
  // sets a new offset from that pointer.
  std::string base;
  SmallVector<std::string> sizes;
  SmallVector<std::string> strides;
  // The MSL address space of `ptr`: `device`, `threadgroup`, `constant` or
  // `thread`.
  std::string space;
};

// The element that a pointer of the element atomics points to: `ptr[at]`.
// `type` is the element type of the tensor.
struct Address {
  std::string ptr;
  std::string at;
  std::string space;
  Type type;
};

class Printer {
public:
  Printer(gpu::GPUModuleOp module, bool weakRelaxed)
      : module(module), weakRelaxed(weakRelaxed), os(text) {}

  // Prints the whole module. Returns false with `error` set on failure.
  bool print(std::string &out, std::string &error);
  // Prints each kernel on its own, with the tables of constants that it uses,
  // by kernel name. Returns false with `error` set on failure.
  bool printEach(llvm::StringMap<std::string> &out, std::string &error);

private:
  gpu::GPUModuleOp module;
  // `-fweak-relaxed-atomics`: a Relaxed read gets no acquire fence.
  bool weakRelaxed;
  std::string text;
  llvm::raw_string_ostream os;
  std::string failure;
  int depth = 0;
  unsigned next = 0;
  DenseMap<Value, std::string> names;
  DenseMap<Value, View> views;
  // The number of each assert in the kernel, from 1.
  DenseMap<Operation *, unsigned> asserts;
  // The pointers that the element atomics make, from the aligned pointer of
  // a memref. They are not printed.
  DenseMap<Value, Address> addresses;
  // The value that each compare-and-swap found, and whether it wrote.
  DenseMap<Value, std::pair<std::string, std::string>> exchanges;
  // For each accumulator that stays in the simdgroup matrices of the
  // subgroups (`simdgroup_registers`), the numbers of rows and columns of its
  // 8 x 8 pieces.
  std::map<int64_t, std::pair<int64_t, int64_t>> registerSums;
  // Memrefs (allocas, globals, and their views) whose only accesses are
  // `simdgroup_registers` ops. They take no storage and print no views.
  DenseSet<Value> registerMemrefs;

  bool fail(Operation *op, const Twine &why) {
    if (failure.empty()) {
      std::string where;
      llvm::raw_string_ostream w(where);
      if (op)
        w << "'" << op->getName() << "': ";
      failure = where + why.str();
    }
    return false;
  }

  llvm::raw_ostream &line() {
    os.indent(2 * depth);
    return os;
  }

  std::string fresh(StringRef stem = "v") {
    return (stem + Twine(next++)).str();
  }

  std::string name(Value v) {
    auto it = names.find(v);
    assert(it != names.end() && "a value is used before the printer named it");
    return it->second;
  }

  std::string define(Value v) {
    std::string n = fresh();
    names[v] = n;
    return n;
  }

  bool type(Type t, std::string &out, Operation *op);
  bool unsignedType(Type t, std::string &out, Operation *op);
  void header();
  bool topLevel(Operation &o);
  bool kernel(gpu::GPUFuncOp f);
  bool constantTable(memref::GlobalOp g);
  bool block(Block &b);
  bool op(Operation *op);
  bool arith(Operation *op);
  bool memrefOp(Operation *op);
  bool gpuOp(Operation *op);
  bool mathOp(Operation *op);
  bool vectorOp(Operation *op);
  bool mmaOp(Operation *op);
  bool llvmOp(Operation *op);
  bool atomicOp(Operation *op);
  bool laneMatmul(Operation *op);
  bool laneFill(Operation *op);
  bool laneCopy(Operation *op);
  bool laneScaleRows(Operation *op);
  void laneBarrier(Operation *op);
  bool atomicAt(Operation *op, Value ptr, Type t, Address &out);
  void acquireFence(const Address &a);
  bool ifOp(scf::IfOp op);
  bool whileOp(scf::WhileOp op);
  bool forOp(scf::ForOp op);
  bool switchOp(scf::IndexSwitchOp op);
  bool viewOf(Value memref, View &out, Operation *user);
  std::string element(const View &v, ValueRange indices);
  std::string foldResult(OpFoldResult r);
  bool layoutStrides(MemRefType t, const SmallVector<std::string> &sizes,
                     SmallVector<std::string> &strides, Operation *op);
  bool assignResults(ValueRange results, ValueRange values);
};

bool Printer::type(Type t, std::string &out, Operation *op) {
  if (t.isInteger(1))
    out = "bool";
  else if (t.isInteger(8))
    out = "char";
  else if (t.isInteger(16))
    out = "short";
  else if (t.isInteger(32) || t.isIndex())
    out = "int";
  else if (t.isInteger(64))
    out = "long";
  else if (t.isF16())
    out = "half";
  else if (t.isBF16())
    out = "bfloat";
  else if (t.isF32())
    out = "float";
  else if (auto v = dyn_cast<VectorType>(t)) {
    if (v.getRank() != 1 || v.isScalable() || v.getNumElements() < 2 ||
        v.getNumElements() > 4)
      return fail(op, "a vector of other than 2, 3 or 4 elements, which "
                      "Metal has no type for");
    if (!type(v.getElementType(), out, op))
      return false;
    out += std::to_string(v.getNumElements());
  } else if (auto m = dyn_cast<gpu::MMAMatrixType>(t)) {
    // A simdgroup matrix of the Apple GPU is 8 x 8.
    if (m.getShape() != ArrayRef<int64_t>{8, 8})
      return fail(op, "a simdgroup matrix that is not 8 x 8");
    if (m.getElementType().isF16())
      out = "simdgroup_half8x8";
    else if (m.getElementType().isF32())
      out = "simdgroup_float8x8";
    else
      return fail(op, "a simdgroup matrix of other than f16 or f32");
  } else {
    std::string s;
    llvm::raw_string_ostream ts(s);
    ts << t;
    return fail(op, "Metal has no type for " + s);
  }
  return true;
}

bool Printer::unsignedType(Type t, std::string &out, Operation *op) {
  if (t.isInteger(1))
    out = "bool";
  else if (t.isInteger(8))
    out = "uchar";
  else if (t.isInteger(16))
    out = "ushort";
  else if (t.isInteger(32) || t.isIndex())
    out = "uint";
  else if (t.isInteger(64))
    out = "ulong";
  else if (auto v = dyn_cast<VectorType>(t);
           v && isa<IntegerType, IndexType>(v.getElementType())) {
    if (!type(t, out, op) || !unsignedType(v.getElementType(), out, op))
      return false;
    out += std::to_string(v.getNumElements());
  } else
    return type(t, out, op);
  return true;
}

std::string Printer::foldResult(OpFoldResult r) {
  if (auto v = dyn_cast<Value>(r))
    return name(v);
  return std::to_string(cast<IntegerAttr>(cast<Attribute>(r)).getInt());
}

// The strides of a memref with a static layout, as text.
bool Printer::layoutStrides(MemRefType t, const SmallVector<std::string> &sizes,
                            SmallVector<std::string> &strides, Operation *op) {
  SmallVector<int64_t> s;
  int64_t offset;
  if (failed(t.getStridesAndOffset(s, offset)))
    return fail(op, "a memref layout that is not strided");
  strides.clear();
  if (t.getLayout().isIdentity()) {
    strides.assign(t.getRank(), "1");
    for (int64_t k = t.getRank() - 2; k >= 0; --k)
      strides[k] = "(" + strides[k + 1] + " * " + sizes[k + 1] + ")";
    return true;
  }
  for (int64_t x : s) {
    if (ShapedType::isDynamic(x))
      return fail(op, "a memref with a dynamic stride that no parameter gives");
    strides.push_back(std::to_string(x));
  }
  return true;
}

bool Printer::viewOf(Value memref, View &out, Operation *user) {
  auto it = views.find(memref);
  if (it == views.end())
    return fail(user, "a memref that does not come from a parameter, a "
                      "stack slot, shared memory or a view of one of them");
  out = it->second;
  return true;
}

// An access to shared memory prints as `(ptr + origin + ..)[c]`, with the
// indices that are constants in `c` (`splitSharedOffsets` makes such
// indices). The Metal compiler then puts `c` in the address of the access.
// Device memory keeps `ptr[..]`.
std::string Printer::element(const View &v, ValueRange indices) {
  std::string at = v.origin;
  if (v.space != "threadgroup") {
    for (auto [k, i] : llvm::enumerate(indices))
      at += " + " + name(i) + " * " + v.strides[k];
    return v.ptr + "[" + at + "]";
  }
  int64_t offset = 0;
  for (auto [k, i] : llvm::enumerate(indices)) {
    int64_t stride;
    std::optional<int64_t> c = getConstantIntValue(i);
    if (c && !StringRef(v.strides[k]).getAsInteger(10, stride))
      offset += *c * stride;
    else
      at += " + " + name(i) + " * " + v.strides[k];
  }
  return "(" + v.ptr + " + " + at + ")[" + std::to_string(offset) + "]";
}

bool Printer::assignResults(ValueRange results, ValueRange values) {
  for (auto [r, v] : llvm::zip(results, values))
    line() << name(r) << " = " << name(v) << ";\n";
  return true;
}

void Printer::header() {
  os << "// Written by vxc for the Apple GPU.\n";
  os << "#include <metal_stdlib>\n";
  os << "using namespace metal;\n";
}

// Prints one op at the top of the device module: a table of constants or a
// kernel.
bool Printer::topLevel(Operation &o) {
  if (o.hasTrait<OpTrait::IsTerminator>())
    return true;
  if (auto g = dyn_cast<memref::GlobalOp>(o))
    return constantTable(g);
  if (auto f = dyn_cast<gpu::GPUFuncOp>(o)) {
    if (!f.isKernel())
      return fail(f, "a device function that is not a kernel");
    return kernel(f);
  }
  if (auto f = dyn_cast<func::FuncOp>(o))
    return fail(f, "a function that a kernel calls and that could not be "
                   "inlined: " +
                       f.getSymName());
  return fail(&o, "this op at the top of the device module");
}

bool Printer::print(std::string &out, std::string &error) {
  header();
  bool ok = true;
  for (Operation &o : module.getBody()->getOperations())
    if (!(ok = topLevel(o)))
      break;
  if (!ok || !failure.empty()) {
    error = failure;
    return false;
  }
  out = text;
  return true;
}

bool Printer::printEach(llvm::StringMap<std::string> &out, std::string &error) {
  auto tables = llvm::to_vector(module.getOps<memref::GlobalOp>());
  bool ok = true;
  for (Operation &o : module.getBody()->getOperations()) {
    // A table is checked here, and printed only with the kernels that use it.
    auto f = dyn_cast<gpu::GPUFuncOp>(o);
    if (!f || !f.isKernel()) {
      if (!(ok = topLevel(o)))
        break;
      text.clear();
      continue;
    }
    llvm::StringSet<> used;
    if (auto uses = SymbolTable::getSymbolUses(f))
      for (const SymbolTable::SymbolUse &use : *uses)
        used.insert(use.getSymbolRef().getRootReference().getValue());
    header();
    for (memref::GlobalOp g : tables)
      if (used.contains(g.getSymName()) && !(ok = constantTable(g)))
        break;
    if (!(ok = ok && kernel(f)))
      break;
    out[f.getName()] = std::move(text);
    text.clear();
  }
  if (!ok || !failure.empty()) {
    error = failure;
    return false;
  }
  return true;
}

// A table of constants, at program scope. Shared memory (address space 3) is
// declared in the kernels that use it instead.
bool Printer::constantTable(memref::GlobalOp g) {
  auto t = g.getType();
  auto space = dyn_cast_or_null<IntegerAttr>(t.getMemorySpace());
  if ((space && space.getInt() == 3) ||
      isa_and_nonnull<gpu::AddressSpaceAttr>(t.getMemorySpace()))
    return true;
  auto init = g.getConstantInitValue();
  auto dense = dyn_cast_or_null<DenseElementsAttr>(init);
  if (!g.getConstant() || !dense || !t.hasStaticShape())
    return fail(g, "a global that is not a table of constants");
  std::string elem;
  if (!type(t.getElementType(), elem, g))
    return false;
  os << "\nconstant " << elem << " " << g.getSymName() << "["
     << std::max<int64_t>(t.getNumElements(), 1) << "] = {";
  bool first = true;
  if (dense.getElementType().isIntOrIndex()) {
    for (APInt v : dense.getValues<APInt>()) {
      os << (first ? "" : ", ") << v.getSExtValue();
      first = false;
    }
  } else {
    for (APFloat v : dense.getValues<APFloat>()) {
      os << (first ? "" : ", ") << "as_type<" << elem << ">(("
         << (elem == "float" ? "uint" : "ushort") << ")0x"
         << llvm::utohexstr(v.bitcastToAPInt().getZExtValue()) << "u)";
      first = false;
    }
  }
  os << "};\n";
  return true;
}

// `s` on one line, with `%`, `\` and control characters as `%XX`. A `\` at the
// end of a comment line would join the next line to the comment.
static std::string percentEncoded(StringRef s) {
  std::string out;
  for (unsigned char c : s) {
    if (c == '%' || c == '\\' || c < 0x20 || c == 0x7f)
      out += "%" + llvm::utohexstr(c, /*LowerCase=*/false, /*Width=*/2);
    else
      out += c;
  }
  return out;
}

bool Printer::kernel(gpu::GPUFuncOp f) {
  names.clear();
  views.clear();
  asserts.clear();
  addresses.clear();
  exchanges.clear();
  next = 0;
  SmallVector<cf::AssertOp> checks;
  f.walk([&](cf::AssertOp a) { checks.push_back(a); });
  for (auto [k, a] : llvm::enumerate(checks))
    asserts[a] = k + 1;
  auto access = f->getAttrOfType<ArrayAttr>("vx.arg_access");

  auto readonly = [&](unsigned i) {
    return access && i < access.size() &&
           cast<StringAttr>(access[i]).getValue().contains("readonly");
  };

  // The comment line that the runtime checks the arguments against.
  os << "\n// vx.kernel " << f.getName();
  unsigned buffers = 0;
  for (auto [i, t] : llvm::enumerate(f.getArgumentTypes())) {
    if (auto m = dyn_cast<MemRefType>(t)) {
      os << " m" << m.getRank() << (readonly(i) ? "r" : "");
      ++buffers;
    } else if (t.isIndex()) {
      os << " index";
    } else if (t.isIntOrFloat()) {
      os << " " << t;
    } else {
      return fail(f,
                  "a kernel parameter that is neither a memref nor a number");
    }
  }
  os << "\n";
  for (auto [k, a] : llvm::enumerate(checks))
    os << "// vx.assert " << f.getName() << " " << k + 1 << " "
       << percentEncoded(a.getMsg()) << "\n";
  // Metal binds at most 31 buffers to a kernel. One holds the words, and one
  // holds the number of a failed assert.
  if (buffers > 30)
    return fail(f, "a kernel with more than 30 tensor parameters");
  if (buffers > 29 && !checks.empty())
    return fail(f,
                "a kernel with an assert and more than 29 tensor parameters");

  os << "kernel void " << f.getName() << "(\n";
  unsigned binding = 0;
  for (auto [i, t] : llvm::enumerate(f.getArgumentTypes())) {
    auto m = dyn_cast<MemRefType>(t);
    if (!m)
      continue;
    std::string elem;
    if (!type(m.getElementType(), elem, f))
      return false;
    os << "    device " << (readonly(i) ? "const " : "") << elem << " *p" << i
       << " [[buffer(" << binding++ << ")]],\n";
    names[f.getArgument(i)] = "p" + std::to_string(i);
  }
  os << "    constant uint *vx_w [[buffer(" << buffers << ")]],\n";
  if (!checks.empty())
    os << "    device atomic_uint *vx_fail [[buffer(" << buffers + 1
       << ")]],\n";
  os << "    uint3 vx_tgid [[threadgroup_position_in_grid]],\n";
  os << "    uint3 vx_tid [[thread_position_in_threadgroup]],\n";
  os << "    uint3 vx_ntg [[threadgroups_per_grid]],\n";
  os << "    uint3 vx_tptg [[threads_per_threadgroup]],\n";
  os << "    uint vx_lane [[thread_index_in_simdgroup]],\n";
  os << "    uint vx_simd [[threads_per_simdgroup]]) {\n";
  depth = 1;

  // The accumulators that stay in simdgroup matrices. Each lane matmul, fill
  // and copy of one has `simdgroup_registers`, and its tile has no memory
  // (`keepSimdgroupSumsInRegisters` in src/dialect/VxLowering.cpp).
  registerSums.clear();
  registerMemrefs.clear();
  f.walk([&](Operation *o) {
    auto number = o->getAttrOfType<IntegerAttr>(vx::simdgroupRegistersAttr);
    if (!number)
      return;
    Value tile = o->getOperand(vx::accumulatorOperand(o));
    auto t = cast<MemRefType>(tile.getType());
    registerSums[number.getInt()] = {t.getDimSize(0) / 8, t.getDimSize(1) / 8};
  });
  // Whether only those ops use the memref `v`, through its views.
  std::function<bool(Value)> onlyInRegisters = [&](Value v) {
    for (Operation *user : v.getUsers()) {
      if (auto meta = dyn_cast<memref::ExtractStridedMetadataOp>(user)) {
        if (!meta.getOffset().use_empty() ||
            llvm::any_of(meta.getSizes(),
                         [](Value s) { return !s.use_empty(); }) ||
            llvm::any_of(meta.getStrides(),
                         [](Value s) { return !s.use_empty(); }) ||
            !onlyInRegisters(meta.getBaseBuffer()))
          return false;
        continue;
      }
      if (isa<memref::CastOp, memref::MemorySpaceCastOp,
              memref::ReinterpretCastOp, memref::SubViewOp>(user)) {
        if (!onlyInRegisters(user->getResult(0)))
          return false;
        continue;
      }
      if (!vx::usesTileInRegisters(user, [&](Value o) { return o == v; }))
        return false;
    }
    return true;
  };
  std::function<void(Value)> markRegisterMemref = [&](Value v) {
    if (!registerMemrefs.insert(v).second)
      return;
    for (Operation *user : v.getUsers()) {
      if (auto meta = dyn_cast<memref::ExtractStridedMetadataOp>(user))
        markRegisterMemref(meta.getBaseBuffer());
      else if (isa<memref::CastOp, memref::MemorySpaceCastOp,
                   memref::ReinterpretCastOp, memref::SubViewOp>(user))
        markRegisterMemref(user->getResult(0));
    }
  };
  llvm::StringSet<> used;
  f.walk([&](memref::GetGlobalOp get) {
    if (!get.getResult().use_empty() && onlyInRegisters(get.getResult()))
      markRegisterMemref(get.getResult());
    else
      used.insert(get.getName());
  });
  f.walk([&](memref::AllocaOp alloca) {
    if (!alloca.getResult().use_empty() && onlyInRegisters(alloca.getResult()))
      markRegisterMemref(alloca.getResult());
  });

  // Shared memory that this kernel uses.
  llvm::StringSet<> shared;
  int64_t sharedBytes = 0;
  f.walk([&](memref::GetGlobalOp get) {
    if (!used.contains(get.getName()))
      return;
    auto t = get.getType();
    auto space = dyn_cast_or_null<IntegerAttr>(t.getMemorySpace());
    if (!(space && space.getInt() == 3) &&
        !isa_and_nonnull<gpu::AddressSpaceAttr>(t.getMemorySpace()))
      return;
    if (!shared.insert(get.getName()).second)
      return;
    std::string elem;
    if (!type(t.getElementType(), elem, get))
      return;
    line() << "threadgroup " << elem << " " << get.getName() << "["
           << std::max<int64_t>(t.getNumElements(), 1) << "];\n";
    sharedBytes += std::max<int64_t>(t.getNumElements(), 1) *
                   ((t.getElementTypeBitWidth() + 7) / 8);
  });
  if (!failure.empty())
    return false;
  if (sharedBytes > metalThreadgroupBytes)
    return fail(f, "the kernel needs " + Twine(sharedBytes) +
                       " bytes of threadgroup memory, and the Apple GPU has " +
                       Twine(metalThreadgroupBytes) +
                       " bytes for each threadgroup");
  for (auto [number, pieces] : registerSums) {
    int64_t count = pieces.first * pieces.second;
    line() << "simdgroup_float8x8 vx_sums" << number << "[" << count << "];\n";
    line() << "for (int i = 0; i < " << count << "; i++)\n";
    line() << "  vx_sums" << number << "[i] = simdgroup_float8x8(0);\n";
  }

  // The parameters, from the words.
  unsigned word = 0;
  for (auto [i, arg] : llvm::enumerate(f.getArguments())) {
    std::string p = "p" + std::to_string(i);
    if (auto m = dyn_cast<MemRefType>(arg.getType())) {
      // A stride or an offset that the type fixes comes from the type, and
      // the others from the words, as the CPU code reads them.
      SmallVector<int64_t> fixedStrides;
      int64_t fixedOffset;
      if (failed(m.getStridesAndOffset(fixedStrides, fixedOffset)))
        return fail(f, "a tensor parameter whose layout is not strided");
      auto fromWord = [&](unsigned at) {
        return "as_type<int>(vx_w[" + std::to_string(at) + "])";
      };
      View v;
      v.ptr = p;
      v.base = p + "_b";
      v.space = "device";
      line() << "const int " << p << "_b = " << fromWord(word) << ";\n";
      line() << "const int " << p << "_o = " << p << "_b + "
             << (ShapedType::isDynamic(fixedOffset)
                     ? fromWord(word + 1)
                     : std::to_string(fixedOffset))
             << ";\n";
      v.origin = p + "_o";
      for (int64_t k = 0; k < m.getRank(); ++k) {
        std::string n = p + "_n" + std::to_string(k);
        std::string s = p + "_s" + std::to_string(k);
        line() << "const int " << n << " = " << fromWord(word + 2 + k) << ";\n";
        line() << "const int " << s << " = "
               << (ShapedType::isDynamic(fixedStrides[k])
                       ? fromWord(word + 2 + m.getRank() + k)
                       : std::to_string(fixedStrides[k]))
               << ";\n";
        v.sizes.push_back(n);
        v.strides.push_back(s);
      }
      views[arg] = v;
      word += 2 + 2 * m.getRank();
      continue;
    }
    Type t = arg.getType();
    std::string ty;
    if (!type(t, ty, f))
      return false;
    names[arg] = p;
    if (t.isInteger(1))
      line() << "const bool " << p << " = vx_w[" << word << "] != 0;\n";
    else if (t.isInteger(64))
      line() << "const long " << p << " = as_type<long>(uint2(vx_w[" << word
             << "], vx_w[" << word + 1 << "]));\n";
    else if (t.isInteger(32) || t.isIndex() || t.isF32())
      line() << "const " << ty << " " << p << " = as_type<" << ty << ">(vx_w["
             << word << "]);\n";
    else if (t.isInteger(8) || t.isInteger(16))
      line() << "const " << ty << " " << p << " = (" << ty << ")vx_w[" << word
             << "];\n";
    else if (t.isF16() || t.isBF16())
      line() << "const " << ty << " " << p << " = as_type<" << ty
             << ">((ushort)vx_w[" << word << "]);\n";
    else
      return fail(f, "a scalar parameter that Metal cannot take");
    word += t.isInteger(64) ? 2 : 1;
  }

  if (!f.getBody().hasOneBlock())
    return fail(f, "a kernel whose branches could not be made structured");
  if (!block(f.getBody().front()))
    return false;
  depth = 0;
  os << "}\n";
  return true;
}

bool Printer::block(Block &b) {
  for (Operation &o : b.getOperations())
    if (!op(&o))
      return false;
  return true;
}

bool Printer::op(Operation *o) {
  // A pointer that the element atomics make is only followed to its tensor.
  bool followsPointers =
      isa<arith::IndexCastOp, arith::IndexCastUIOp, LLVM::IntToPtrOp,
          LLVM::GEPOp, LLVM::LoadOp, LLVM::StoreOp, LLVM::AtomicRMWOp,
          LLVM::AtomicCmpXchgOp>(o);
  for (Value v : o->getOperands())
    if ((addresses.count(v) && !followsPointers) ||
        (exchanges.count(v) && !isa<LLVM::ExtractValueOp>(o)))
      return fail(o, "a pointer into a tensor, used in a way that the Metal "
                     "code generator cannot follow");
  if (isa<scf::YieldOp, scf::ConditionOp>(o))
    return true; // The parent op prints what these give.
  if (auto a = dyn_cast<cf::AssertOp>(o)) {
    // Metal cannot stop a kernel. The runtime reads the number when it waits
    // for the launch, and stops the program with the message.
    line() << "if (!" << name(a.getArg()) << ") {\n";
    line() << "  atomic_store_explicit(vx_fail, " << asserts.lookup(o)
           << "u, memory_order_relaxed);\n";
    line() << "  return;\n";
    line() << "}\n";
    return true;
  }
  if (auto i = dyn_cast<scf::IfOp>(o))
    return ifOp(i);
  if (auto w = dyn_cast<scf::WhileOp>(o))
    return whileOp(w);
  if (auto f = dyn_cast<scf::ForOp>(o))
    return forOp(f);
  if (auto s = dyn_cast<scf::IndexSwitchOp>(o))
    return switchOp(s);
  if (isa<gpu::ReturnOp>(o)) {
    line() << "return;\n";
    return true;
  }
  if (auto poison = dyn_cast<ub::PoisonOp>(o)) {
    std::string ty;
    if (!type(poison.getType(), ty, o))
      return false;
    line() << ty << " " << define(poison.getResult()) << " = " << ty
           << "(0);\n";
    return true;
  }
  if (auto call = dyn_cast<func::CallOp>(o))
    return fail(o, "a call to '" + call.getCallee() +
                       "', which could not be inlined");
  StringRef ns = o->getDialect() ? o->getDialect()->getNamespace() : "";
  if (ns == "arith")
    return arith(o);
  if (ns == "memref")
    return memrefOp(o);
  if (ns == "gpu")
    return gpuOp(o);
  if (ns == "llvm")
    return llvmOp(o);
  if (ns == "math")
    return mathOp(o);
  if (ns == "vector")
    return vectorOp(o);
  if (o->getName().getStringRef() == "vx.lane_matmul")
    return laneMatmul(o);
  if (o->getName().getStringRef() == "vx.lane_fill" &&
      o->hasAttr(vx::simdgroupRegistersAttr))
    return laneFill(o);
  if (o->getName().getStringRef() == "vx.lane_copy" &&
      o->hasAttr(vx::simdgroupRegistersAttr))
    return laneCopy(o);
  if (o->getName().getStringRef() == "vx.lane_scale_rows" &&
      o->hasAttr(vx::simdgroupRegistersAttr))
    return laneScaleRows(o);
  if (o->getName().getStringRef() == "vx.subgroup_schedule_barrier") {
    // A hint: the threads of the SIMD-group meet here, and no memory waits.
    line() << "simdgroup_barrier(mem_flags::mem_none);\n";
    return true;
  }
  if (o->getName().getStringRef() == "nvvm.bar.warp.sync") {
    // The end of a lane loop in a subgroup loop. A subgroup is a SIMD-group
    // of 32 threads, and all of them wait, as with the mask of all lanes.
    IntegerAttr mask;
    if (!matchPattern(o->getOperand(0), m_Constant(&mask)) ||
        mask.getInt() != -1)
      return fail(o, "a barrier for only some lanes of a subgroup");
    line() << "simdgroup_barrier(mem_flags::mem_device | "
              "mem_flags::mem_threadgroup);\n";
    return true;
  }
  return fail(o, "the Metal code generator cannot print this op");
}

static bool isSubgroupBarrier(Operation *op) {
  return op->getName().getStringRef() == "nvvm.bar.warp.sync";
}

static bool shouldUnroll(int64_t trips) {
  return trips > 1 && trips <= maxUnrolledTrips;
}

template <typename Fn> static bool allInIfOrForRegions(Operation *op, Fn &&fn) {
  for (Region &r : op->getRegions())
    for (Block &b : r)
      for (Operation &inner : b)
        if (!fn(&inner))
          return false;
  return true;
}

static bool isSharedMemorySpace(Attribute memSpace) {
  auto space = dyn_cast_or_null<IntegerAttr>(memSpace);
  return (space && space.getInt() == 3) ||
         isa_and_nonnull<gpu::AddressSpaceAttr>(memSpace);
}

static bool isPrivateAlloca(Value v) {
  auto alloca = vx::stripMemrefViews(v).getDefiningOp<memref::AllocaOp>();
  if (!alloca)
    return false;
  Attribute ms = alloca.getType().getMemorySpace();
  if (!ms)
    return true;
  auto space = dyn_cast<IntegerAttr>(ms);
  return space && space.getInt() == 0;
}

static bool isReadonlyDeviceArg(Value v, gpu::GPUFuncOp f) {
  auto arg = dyn_cast<BlockArgument>(vx::stripMemrefViews(v));
  if (!f || !arg || arg.getOwner() != &f.getBody().front())
    return false;
  auto access = f->getAttrOfType<ArrayAttr>("vx.arg_access");
  unsigned idx = arg.getArgNumber();
  return access && idx < access.size() &&
         cast<StringAttr>(access[idx]).getValue() == "readonly";
}

static std::optional<StringRef> sharedGlobalName(Value v) {
  auto get = vx::stripMemrefViews(v).getDefiningOp<memref::GetGlobalOp>();
  if (!get || !isSharedMemorySpace(get.getType().getMemorySpace()))
    return std::nullopt;
  return get.getName();
}

// Whether `op` (recursively inside `scf.if` and `scf.for`) touches no shared
// or writable device memory: only pure ops, subgroup shuffles/reductions/hints,
// private alloca accesses, and loads from readonly device arguments.
static bool isThreadLocalOrReadonlyOp(Operation *op, gpu::GPUFuncOp f) {
  if (isa<scf::IfOp, scf::ForOp>(op))
    return allInIfOrForRegions(op, [&](Operation *inner) {
      return isThreadLocalOrReadonlyOp(inner, f);
    });
  if (isa<scf::YieldOp>(op) ||
      (op->getNumRegions() == 0 && isMemoryEffectFree(op)) ||
      isa<gpu::SubgroupReduceOp, gpu::ShuffleOp>(op) ||
      op->getName().getStringRef() == "vx.subgroup_schedule_barrier")
    return true;
  if (auto load = dyn_cast<memref::LoadOp>(op))
    return isPrivateAlloca(load.getMemRef()) ||
           isReadonlyDeviceArg(load.getMemRef(), f);
  if (auto store = dyn_cast<memref::StoreOp>(op))
    return isPrivateAlloca(store.getMemRef());
  return false;
}

// Whether `o` is followed by a block barrier (`gpu.barrier`) with only
// thread-local or readonly-device ops between them. Steps out of enclosing
// `scf.if` and `scf.index_switch` regions because subgroup barriers require
// uniform control flow, and never steps out of loops.
static bool followedByBlockBarrier(Operation *o) {
  auto f = o->getParentOfType<gpu::GPUFuncOp>();
  Operation *cur = o;
  while (cur) {
    for (Operation *n = cur->getNextNode(); n; n = n->getNextNode()) {
      if (isa<gpu::BarrierOp>(n))
        return true;
      if (isa<scf::YieldOp>(n))
        break;
      if (isThreadLocalOrReadonlyOp(n, f))
        continue;
      return false;
    }
    Operation *parent = cur->getParentOp();
    if (isa_and_nonnull<scf::IfOp, scf::IndexSwitchOp>(parent))
      cur = parent;
    else
      return false;
  }
  return false;
}

// A matmul of tiles that the lowering left for the simdgroup matrices
// (`fitsSimdgroupMatrices` in src/dialect/VxLowering.cpp). Each 8 x 8 piece of
// the result is a simdgroup_float8x8. With `accumulate` it starts from the old
// value, and each 8 columns of the left tile add one product to it. The GPU
// adds in an order of its own, so the last bits can differ from the CPU copy.
bool Printer::laneMatmul(Operation *o) {
  // A matmul in the code of a subgroup loop runs on the lanes of one
  // SIMD-group. In the code of a loop of blocks, each SIMD-group of the block
  // would compute the whole tile, and with `accumulate` two of them would read
  // and write the same accumulator: a race. Apple GPU lowering does not split
  // block-level tile matmuls across SIMD-groups, so `laneMatmul` fails the
  // kernel here.
  if (!o->hasAttr("subgroup"))
    return fail(o, "a tile matmul in the code of a loop of blocks, which the "
                   "SIMD-groups of an Apple GPU cannot split");
  // With `simdgroup_registers`, the pieces of the result are the matrices of
  // the kernel that hold the accumulator, and they stay there.
  auto number = o->getAttrOfType<IntegerAttr>(vx::simdgroupRegistersAttr);
  View tiles[3];
  std::string matrix[3], stride[3];
  for (unsigned k = number ? 1 : 0; k < 3; ++k) {
    auto t = cast<MemRefType>(o->getOperand(k).getType());
    SmallVector<int64_t> strides;
    int64_t offset;
    if (!viewOf(o->getOperand(k), tiles[k], o))
      return false;
    bool spaceOk = tiles[k].space == "threadgroup" ||
                   (k > 0 && tiles[k].space == "device");
    if (!spaceOk || t.getRank() != 2 || !t.hasStaticShape() ||
        failed(t.getStridesAndOffset(strides, offset)) || strides[1] != 1)
      return fail(o, "a matmul of tiles whose rows are not next to each "
                     "other in shared or device memory");
    if (t.getElementType().isF32())
      matrix[k] = "simdgroup_float8x8";
    else if (t.getElementType().isF16() && k > 0)
      matrix[k] = "simdgroup_half8x8";
    else
      return fail(o, "a matmul of tiles with a type that has no simdgroup "
                     "matrix");
    stride[k] = "(ulong)" + tiles[k].strides[0];
  }
  auto acc = cast<MemRefType>(o->getOperand(0).getType());
  auto lhs = cast<MemRefType>(o->getOperand(1).getType());
  int64_t rows = acc.getDimSize(0) / 8, cols = acc.getDimSize(1) / 8;
  int64_t inner = lhs.getDimSize(1);
  assert(rows > 0 && cols > 0 && inner % 8 == 0 && acc.getDimSize(0) % 8 == 0 &&
         acc.getDimSize(1) % 8 == 0 &&
         "the lowering left only matmuls of whole 8 x 8 pieces");
  auto at = [&](unsigned k) { return tiles[k].ptr + " + " + tiles[k].origin; };
  std::string c =
      number ? "vx_sums" + std::to_string(number.getInt()) : fresh("mm");
  std::string a = fresh("ma"), b = fresh("mb");
  std::string r = std::to_string(rows), n = std::to_string(cols);
  line() << "{\n";
  ++depth;
  // The lowering marks only a matmul that adds to its accumulator, so the
  // matrices of the kernel already hold the value it starts from.
  if (!number) {
    line() << "simdgroup_float8x8 " << c << "[" << rows * cols << "];\n";
    if (shouldUnroll(rows))
      line() << "#pragma clang loop unroll(full)\n";
    line() << "for (int i = 0; i < " << r << "; i++)\n";
    if (shouldUnroll(cols))
      line() << "  #pragma clang loop unroll(full)\n";
    line() << "  for (int j = 0; j < " << n << "; j++)\n";
    if (o->hasAttr("accumulate"))
      line() << "    simdgroup_load(" << c << "[i * " << n << " + j], " << at(0)
             << " + i * 8 * " << stride[0] << " + j * 8, " << stride[0]
             << ");\n";
    else
      line() << "    " << c << "[i * " << n
             << " + j] = simdgroup_float8x8(0);\n";
  }
  if (shouldUnroll(inner / 8))
    line() << "#pragma clang loop unroll(full)\n";
  line() << "for (int k = 0; k < " << inner << "; k += 8) {\n";
  line() << "  " << matrix[1] << " " << a << "[" << r << "];\n";
  line() << "  " << matrix[2] << " " << b << "[" << n << "];\n";
  if (shouldUnroll(rows))
    line() << "  #pragma clang loop unroll(full)\n";
  line() << "  for (int i = 0; i < " << r << "; i++)\n";
  line() << "    simdgroup_load(" << a << "[i], " << at(1) << " + i * 8 * "
         << stride[1] << " + k, " << stride[1] << ");\n";
  if (shouldUnroll(cols))
    line() << "  #pragma clang loop unroll(full)\n";
  line() << "  for (int j = 0; j < " << n << "; j++)\n";
  line() << "    simdgroup_load(" << b << "[j], " << at(2) << " + k * "
         << stride[2] << " + j * 8, " << stride[2] << ");\n";
  if (shouldUnroll(rows))
    line() << "  #pragma clang loop unroll(full)\n";
  line() << "  for (int i = 0; i < " << r << "; i++)\n";
  if (shouldUnroll(cols))
    line() << "    #pragma clang loop unroll(full)\n";
  line() << "    for (int j = 0; j < " << n << "; j++)\n";
  line() << "      simdgroup_multiply_accumulate(" << c << "[i * " << n
         << " + j], " << a << "[i], " << b << "[j], " << c << "[i * " << n
         << " + j]);\n";
  line() << "}\n";
  if (!number) {
    if (shouldUnroll(rows))
      line() << "#pragma clang loop unroll(full)\n";
    line() << "for (int i = 0; i < " << r << "; i++)\n";
    if (shouldUnroll(cols))
      line() << "  #pragma clang loop unroll(full)\n";
    line() << "  for (int j = 0; j < " << n << "; j++)\n";
    line() << "    simdgroup_store(" << c << "[i * " << n << " + j], " << at(0)
           << " + i * 8 * " << stride[0] << " + j * 8, " << stride[0] << ");\n";
  }
  --depth;
  line() << "}\n";
  return true;
}

// A `vx.lane_fill` of an accumulator in simdgroup matrices: each element of
// each piece gets the value. (`simdgroup_float8x8(v)` sets only the diagonal.)
bool Printer::laneFill(Operation *o) {
  auto number = o->getAttrOfType<IntegerAttr>(vx::simdgroupRegistersAttr);
  auto pieces = registerSums[number.getInt()];
  std::string sums = "vx_sums" + std::to_string(number.getInt());
  int64_t count = pieces.first * pieces.second;
  if (shouldUnroll(count))
    line() << "#pragma clang loop unroll(full)\n";
  line() << "for (int i = 0; i < " << count << "; i++)\n";
  line() << "  " << sums << "[i] = make_filled_simdgroup_matrix<float, 8, 8>("
         << name(o->getOperand(1)) << ");\n";
  return true;
}

// A `vx.lane_copy` of an accumulator in simdgroup matrices to the part of an
// f32 tensor at `place`. A piece that is inside the tensor goes with one
// `simdgroup_store`. Otherwise each lane stores its 2 elements of the piece
// that are inside. Lane l holds row (l / 16) * 4 + (l / 2) % 4 of the piece,
// and the columns from ((l / 8) % 2) * 4 + (l % 2) * 2, in
// `thread_elements()`: the layout of the Apple GPU, which
// tests/optimizations/pass/lane_matmul_sums_stay_in_simdgroup_matrices.vx
// checks. Then the lanes wait, as after the copy that the lowering expands.
bool Printer::laneCopy(Operation *o) {
  auto number = o->getAttrOfType<IntegerAttr>(vx::simdgroupRegistersAttr);
  auto pieces = registerSums[number.getInt()];
  std::string sums = "vx_sums" + std::to_string(number.getInt());
  View dst;
  if (!viewOf(o->getOperand(0), dst, o))
    return false;
  if ((dst.space != "device" && dst.space != "threadgroup") ||
      dst.sizes.size() != 2 || o->getNumOperands() != 4)
    return fail(o, "a copy of simdgroup matrices to a tensor that is not a "
                   "tensor of 2 dimensions in device or shared memory");
  std::string top = fresh("r"), left = fresh("c");
  line() << "{\n";
  ++depth;
  line() << "const int " << top << " = (int)" << name(o->getOperand(2))
         << ";\n";
  line() << "const int " << left << " = (int)" << name(o->getOperand(3))
         << ";\n";
  line() << "for (int i = 0; i < " << pieces.first << "; i++)\n";
  line() << "  for (int j = 0; j < " << pieces.second << "; j++) {\n";
  line() << "    const int r = " << top << " + i * 8, c = " << left
         << " + j * 8;\n";
  line() << "    if (r >= 0 && c >= 0 && r + 8 <= " << dst.sizes[0]
         << " && c + 8 <= " << dst.sizes[1] << ") {\n";
  line() << "      simdgroup_store(" << sums << "[i * " << pieces.second
         << " + j], " << dst.ptr << " + " << dst.origin << " + r * "
         << dst.strides[0] << " + c, (ulong)" << dst.strides[0] << ");\n";
  line() << "    } else {\n";
  line() << "      thread auto &e = " << sums << "[i * " << pieces.second
         << " + j].thread_elements();\n";
  line() << "      const int er = r + (int)(vx_lane / 16) * 4 + (int)(vx_lane "
            "/ 2) % 4;\n";
  line() << "      const int ec = c + (int)((vx_lane / 8) % 2) * 4 + "
            "(int)(vx_lane % 2) * 2;\n";
  line() << "      for (int k = 0; k < 2; k++)\n";
  line() << "        if ((uint)er < (uint)" << dst.sizes[0]
         << " && (uint)(ec + k) < (uint)" << dst.sizes[1] << ")\n";
  line() << "          " << dst.ptr << "[" << dst.origin << " + er * "
         << dst.strides[0] << " + ec + k] = e[k];\n";
  line() << "    }\n";
  line() << "  }\n";
  --depth;
  line() << "}\n";
  laneBarrier(o);
  return true;
}

// The end of a lane op that touches memory: the lanes of the subgroup or of the
// block wait for each other. A block barrier right after a subgroup op does
// this too.
void Printer::laneBarrier(Operation *o) {
  if (!o->hasAttr("subgroup"))
    line() << "threadgroup_barrier(mem_flags::mem_device | "
              "mem_flags::mem_threadgroup);\n";
  else if (!followedByBlockBarrier(o))
    line() << "simdgroup_barrier(mem_flags::mem_device | "
              "mem_flags::mem_threadgroup);\n";
}

// A `vx.lane_scale_rows` of an accumulator in simdgroup matrices: each lane
// multiplies its 2 elements of each piece by the scale of their row. They are
// in row (l / 16) * 4 + (l / 2) % 4 of the piece, as in `laneCopy`. Then the
// lanes wait, because the code after this may write the scales.
bool Printer::laneScaleRows(Operation *o) {
  auto number = o->getAttrOfType<IntegerAttr>(vx::simdgroupRegistersAttr);
  auto pieces = registerSums[number.getInt()];
  std::string sums = "vx_sums" + std::to_string(number.getInt());
  View scale;
  if (!viewOf(o->getOperand(1), scale, o))
    return false;
  if (scale.sizes.size() != 1)
    return fail(o, "a scale of the rows that is not a tensor of 1 dimension");
  std::string row = fresh("r");
  line() << "{\n";
  ++depth;
  line() << "const int " << row
         << " = (int)(vx_lane / 16) * 4 + (int)(vx_lane / 2) % 4;\n";
  if (shouldUnroll(pieces.first))
    line() << "#pragma clang loop unroll(full)\n";
  line() << "for (int i = 0; i < " << pieces.first << "; i++) {\n";
  line() << "  const float s = " << scale.ptr << "[" << scale.origin
         << " + (i * 8 + " << row << ") * " << scale.strides[0] << "];\n";
  if (shouldUnroll(pieces.second))
    line() << "  #pragma clang loop unroll(full)\n";
  line() << "  for (int j = 0; j < " << pieces.second << "; j++) {\n";
  line() << "    thread auto &e = " << sums << "[i * " << pieces.second
         << " + j].thread_elements();\n";
  line() << "    e[0] *= s;\n";
  line() << "    e[1] *= s;\n";
  line() << "  }\n";
  line() << "}\n";
  --depth;
  line() << "}\n";
  laneBarrier(o);
  return true;
}

// MSL promotes `ushort * ushort` to a signed `int`, which can overflow.
static std::string i16Product(const std::string &x, const std::string &y) {
  return "(short)((uint)(ushort)" + x + " * (uint)(ushort)" + y + ")";
}

bool Printer::arith(Operation *o) {
  if (isa<arith::IndexCastOp, arith::IndexCastUIOp>(o)) {
    auto it = addresses.find(o->getOperand(0));
    if (it != addresses.end()) {
      Address a = it->second;
      addresses[o->getResult(0)] = a;
      return true;
    }
  }
  if (auto c = dyn_cast<arith::ConstantOp>(o)) {
    Type t = c.getType();
    std::string ty;
    if (!type(t, ty, o))
      return false;
    // The MSL literal of a number of type `t`, which MSL calls `ty`.
    auto literal = [&](Attribute a, Type t, const std::string &ty,
                       std::string &value) -> bool {
      if (auto i = dyn_cast<IntegerAttr>(a)) {
        APInt v = i.getValue();
        if (t.isIndex()) {
          if (!v.isSignedIntN(32))
            return fail(o, "an index constant that does not fit in 32 bits");
          v = v.trunc(32);
        }
        if (t.isInteger(1))
          value = v.isZero() ? "false" : "true";
        else if (t.isInteger(64))
          value = "(long)" + std::to_string(v.getZExtValue()) + "ul";
        else
          value = "(" + ty + ")" + std::to_string(v.getZExtValue()) + "u";
        return true;
      }
      auto fl = dyn_cast<FloatAttr>(a);
      if (!fl)
        return fail(o, "a constant that is not a number");
      APFloat v = fl.getValue();
      // A decimal literal only when it reads back as the same bits.
      SmallString<32> s;
      bool exact = false;
      if (t.isF32() && v.isFinite()) {
        v.toString(s);
        if (StringRef(s).find_first_of(".eE") == StringRef::npos)
          s += ".0";
        APFloat back(APFloat::IEEEsingle());
        llvm::Expected<APFloat::opStatus> status =
            back.convertFromString(s, APFloat::rmNearestTiesToEven);
        if (status)
          exact = back.bitwiseIsEqual(v);
        else
          llvm::consumeError(status.takeError());
      }
      if (exact) {
        value = (s + "f").str();
      } else {
        unsigned bits = t.getIntOrFloatBitWidth();
        value = "as_type<" + ty + ">((" + (bits == 32 ? "uint" : "ushort") +
                ")0x" + llvm::utohexstr(v.bitcastToAPInt().getZExtValue()) +
                "u)";
      }
      return true;
    };
    std::string value;
    if (auto dense = dyn_cast<DenseElementsAttr>(c.getValue())) {
      // A vector: `float4(a, b, c, d)`.
      Type elem = dense.getElementType();
      std::string ety;
      if (!type(elem, ety, o))
        return false;
      value = ty + "(";
      for (auto [k, a] : llvm::enumerate(dense.getValues<Attribute>())) {
        std::string v;
        if (!literal(a, elem, ety, v))
          return false;
        value += (k ? ", " : "") + v;
      }
      value += ")";
    } else if (!literal(c.getValue(), t, ty, value)) {
      return false;
    }
    line() << ty << " " << define(c.getResult()) << " = " << value << ";\n";
    return true;
  }

  // The low half and the high half of an unsigned product.
  if (auto mul = dyn_cast<arith::MulUIExtendedOp>(o)) {
    Type t = mul.getLow().getType();
    std::string ty, uty;
    if (!type(t, ty, o) || !unsignedType(t, uty, o))
      return false;
    if (getElementTypeOrSelf(t).isInteger(1))
      return fail(o, "this op on i1");
    std::string x = name(mul.getLhs()), y = name(mul.getRhs());
    std::string low = t.isInteger(16) ? i16Product(x, y)
                                      : "(" + ty + ")((" + uty + ")" + x +
                                            " * (" + uty + ")" + y + ")";
    line() << ty << " " << define(mul.getLow()) << " = " << low << ";\n";
    line() << ty << " " << define(mul.getHigh()) << " = (" << ty << ")mulhi(("
           << uty << ")" << x << ", (" << uty << ")" << y << ");\n";
    return true;
  }

  if (o->getNumResults() != 1)
    return fail(o, "the Metal code generator cannot print this op");
  Value r = o->getResult(0);
  Type t = r.getType();
  std::string ty, uty;
  if (!type(t, ty, o) || !unsignedType(t, uty, o))
    return false;
  auto a = [&](unsigned k) { return name(o->getOperand(k)); };
  std::string expr;

  // MSL applies most ops to each element of a vector. Not a comparison that
  // tests for NaN with `||`, nor the ops below.
  if (isa<VectorType>(t) || isa<VectorType>(o->getOperand(0).getType())) {
    bool each = !isa<arith::MaximumFOp, arith::MinimumFOp>(o);
    if (auto cmp = dyn_cast<arith::CmpFOp>(o)) {
      using P = arith::CmpFPredicate;
      P q = cmp.getPredicate();
      each = q == P::OEQ || q == P::OGT || q == P::OGE || q == P::OLT ||
             q == P::OLE || q == P::UNE;
    }
    bool bits = getElementTypeOrSelf(t).isInteger(1) ||
                getElementTypeOrSelf(o->getOperand(0).getType()).isInteger(1);
    if (bits && !isa<arith::CmpIOp, arith::CmpFOp, arith::SelectOp,
                     arith::AndIOp, arith::OrIOp, arith::XOrIOp>(o))
      each = false;
    if (!each && isa<arith::CmpFOp>(o))
      return fail(o, "a comparison of vectors that tests for NaN. Metal "
                     "compares vectors only with ==, !=, <, <=, > and >=");
    if (!each)
      return fail(o, "this op on vectors, which Metal does not apply to each "
                     "element");
    if (isa<arith::SelectOp>(o) &&
        isa<VectorType>(o->getOperand(0).getType())) {
      line() << ty << " " << define(r) << " = select(" << a(2) << ", " << a(1)
             << ", " << a(0) << ");\n";
      return true;
    }
  }

  // Integer arithmetic wraps in MLIR. The printer uses unsigned types for it,
  // because signed overflow is undefined in MSL.
  static const llvm::StringMap<StringRef> wrapping = {
      {"arith.addi", "+"},  {"arith.subi", "-"},  {"arith.muli", "*"},
      {"arith.divui", "/"}, {"arith.remui", "%"}, {"arith.shli", "<<"},
      {"arith.shrui", ">>"}};
  static const llvm::StringMap<StringRef> plain = {
      {"arith.addf", "+"},  {"arith.subf", "-"},  {"arith.mulf", "*"},
      {"arith.divf", "/"},  {"arith.divsi", "/"}, {"arith.remsi", "%"},
      {"arith.andi", "&"},  {"arith.ori", "|"},   {"arith.xori", "^"},
      {"arith.shrsi", ">>"}};
  StringRef opName = o->getName().getStringRef();
  if (auto it = wrapping.find(opName); it != wrapping.end()) {
    if (t.isInteger(1))
      return fail(o, "this op on i1");
    if (isa<arith::MulIOp>(o) && t.isInteger(16))
      expr = i16Product(a(0), a(1));
    else
      expr = "(" + ty + ")((" + uty + ")" + a(0) + " " + it->second.str() +
             " (" + uty + ")" + a(1) + ")";
  } else if (auto it = plain.find(opName); it != plain.end()) {
    expr = a(0) + " " + it->second.str() + " " + a(1);
  } else if (isa<arith::RemFOp>(o)) {
    expr = "fmod(" + a(0) + ", " + a(1) + ")";
  } else if (isa<arith::NegFOp>(o)) {
    expr = "-" + a(0);
  } else if (isa<arith::MinSIOp>(o)) {
    expr = "min(" + a(0) + ", " + a(1) + ")";
  } else if (isa<arith::MaxSIOp>(o)) {
    expr = "max(" + a(0) + ", " + a(1) + ")";
  } else if (isa<arith::MinUIOp>(o)) {
    expr =
        "(" + ty + ")min((" + uty + ")" + a(0) + ", (" + uty + ")" + a(1) + ")";
  } else if (isa<arith::MaxUIOp>(o)) {
    expr =
        "(" + ty + ")max((" + uty + ")" + a(0) + ", (" + uty + ")" + a(1) + ")";
  } else if (isa<arith::MaxNumFOp>(o)) {
    expr = "fmax(" + a(0) + ", " + a(1) + ")";
  } else if (isa<arith::MinNumFOp>(o)) {
    expr = "fmin(" + a(0) + ", " + a(1) + ")";
  } else if (isa<arith::MaximumFOp, arith::MinimumFOp>(o)) {
    // A NaN gives NaN, and -0 is less than +0, as on the CPU.
    bool most = isa<arith::MaximumFOp>(o);
    std::string x = a(0), y = a(1);
    expr = "(isnan(" + x + ") || isnan(" + y + ")) ? (" + x + " + " + y +
           ") : (" + x + " == " + y + " ? (signbit(" + x + ") " +
           (most ? "? " + y + " : " + x : "? " + x + " : " + y) +
           ") : " + (most ? "max(" : "min(") + x + ", " + y + "))";
  } else if (auto cmp = dyn_cast<arith::CmpIOp>(o)) {
    Type ot = cmp.getLhs().getType();
    std::string ou;
    if (!unsignedType(ot, ou, o))
      return false;
    std::string x = a(0), y = a(1);
    std::string ux = "(" + ou + ")" + x, uy = "(" + ou + ")" + y;
    using P = arith::CmpIPredicate;
    bool isBool = ot.isInteger(1);
    switch (cmp.getPredicate()) {
    case P::eq:
      expr = x + " == " + y;
      break;
    case P::ne:
      expr = x + " != " + y;
      break;
    case P::ult:
      expr = ux + " < " + uy;
      break;
    case P::ule:
      expr = ux + " <= " + uy;
      break;
    case P::ugt:
      expr = ux + " > " + uy;
      break;
    case P::uge:
      expr = ux + " >= " + uy;
      break;
    default:
      if (isBool)
        return fail(o, "a signed comparison of i1 values");
      switch (cmp.getPredicate()) {
      case P::slt:
        expr = x + " < " + y;
        break;
      case P::sle:
        expr = x + " <= " + y;
        break;
      case P::sgt:
        expr = x + " > " + y;
        break;
      case P::sge:
        expr = x + " >= " + y;
        break;
      default:
        llvm_unreachable("every predicate is handled");
      }
    }
  } else if (auto cmp = dyn_cast<arith::CmpFOp>(o)) {
    std::string x = a(0), y = a(1);
    std::string nan = "(isnan(" + x + ") || isnan(" + y + "))";
    using P = arith::CmpFPredicate;
    switch (cmp.getPredicate()) {
    case P::AlwaysFalse:
      expr = "false";
      break;
    case P::AlwaysTrue:
      expr = "true";
      break;
    case P::OEQ:
      expr = x + " == " + y;
      break;
    case P::OGT:
      expr = x + " > " + y;
      break;
    case P::OGE:
      expr = x + " >= " + y;
      break;
    case P::OLT:
      expr = x + " < " + y;
      break;
    case P::OLE:
      expr = x + " <= " + y;
      break;
    case P::ONE:
      expr = "(" + x + " < " + y + " || " + x + " > " + y + ")";
      break;
    case P::ORD:
      expr = "!" + nan;
      break;
    case P::UEQ:
      expr = "!(" + x + " < " + y + " || " + x + " > " + y + ")";
      break;
    case P::UGT:
      expr = "!(" + x + " <= " + y + ")";
      break;
    case P::UGE:
      expr = "!(" + x + " < " + y + ")";
      break;
    case P::ULT:
      expr = "!(" + x + " >= " + y + ")";
      break;
    case P::ULE:
      expr = "!(" + x + " > " + y + ")";
      break;
    case P::UNE:
      expr = x + " != " + y;
      break;
    case P::UNO:
      expr = nan;
      break;
    }
  } else if (isa<arith::SelectOp>(o)) {
    if (isa<MemRefType>(t))
      return fail(o, "a choice between two memrefs");
    expr = a(0) + " ? " + a(1) + " : " + a(2);
  } else if (isa<arith::BitcastOp>(o)) {
    expr = "as_type<" + ty + ">(" + a(0) + ")";
  } else if (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtSIOp,
                 arith::ExtUIOp, arith::TruncIOp, arith::SIToFPOp,
                 arith::UIToFPOp, arith::FPToSIOp, arith::FPToUIOp,
                 arith::ExtFOp, arith::TruncFOp>(o)) {
    Type from = o->getOperand(0).getType();
    std::string fromU;
    if (!unsignedType(from, fromU, o))
      return false;
    std::string x = a(0);
    bool zeroExtend =
        isa<arith::IndexCastUIOp, arith::ExtUIOp, arith::UIToFPOp>(o);
    if (from.isInteger(1) && !zeroExtend && !isa<arith::TruncIOp>(o))
      // A signed i1 is -1 or 0.
      expr = "(" + ty + ")(" + x + " ? -1 : 0)";
    else if (t.isInteger(1))
      expr = "((" + x + " & 1) != 0)";
    else if (zeroExtend)
      expr = "(" + ty + ")(" + fromU + ")" + x;
    else if (isa<arith::FPToUIOp>(o))
      expr = "(" + ty + ")(" + uty + ")" + x;
    else
      expr = "(" + ty + ")" + x;
  } else {
    return fail(o, "the Metal code generator cannot print this op");
  }
  line() << ty << " " << define(r) << " = " << expr << ";\n";
  return true;
}

bool Printer::mathOp(Operation *o) {
  if (o->getNumResults() != 1)
    return fail(o, "the Metal code generator cannot print this op");
  Value r = o->getResult(0);
  std::string ty;
  if (!type(r.getType(), ty, o))
    return false;
  auto a = [&](unsigned k) { return name(o->getOperand(k)); };
  std::string expr;
  // `precise::` gives the IEEE result where Metal has one, as the CPU does.
  static const llvm::StringMap<StringRef> unary = {
      {"math.sqrt", "precise::sqrt"},
      {"math.absf", "fabs"},
      {"math.floor", "floor"},
      {"math.ceil", "ceil"},
      {"math.trunc", "trunc"},
      {"math.round", "round"},
      {"math.roundeven", "rint"},
      {"math.exp", "precise::exp"},
      {"math.exp2", "precise::exp2"},
      {"math.log", "precise::log"},
      {"math.log2", "precise::log2"},
      {"math.sin", "precise::sin"},
      {"math.cos", "precise::cos"},
      {"math.tan", "precise::tan"},
      {"math.tanh", "precise::tanh"},
      {"math.atan", "precise::atan"},
      {"math.absi", "abs"}};
  static const llvm::StringMap<StringRef> binary = {
      {"math.powf", "precise::pow"},
      {"math.atan2", "precise::atan2"},
      {"math.copysign", "copysign"}};
  StringRef opName = o->getName().getStringRef();
  if (auto it = unary.find(opName); it != unary.end())
    expr = it->second.str() + "(" + a(0) + ")";
  else if (auto it = binary.find(opName); it != binary.end())
    expr = it->second.str() + "(" + a(0) + ", " + a(1) + ")";
  else if (isa<math::RsqrtOp>(o))
    expr = "(" + ty + ")1 / precise::sqrt(" + a(0) + ")";
  else if (isa<math::FmaOp>(o))
    expr = "fma(" + a(0) + ", " + a(1) + ", " + a(2) + ")";
  else
    return fail(o, "the Metal code generator cannot print this op");
  line() << ty << " " << define(r) << " = " << expr << ";\n";
  return true;
}

// The element atomics of `core::sync::atomic` make a pointer from the aligned
// pointer of a memref. These ops follow it back to the buffer and the index,
// so the cast from an integer to a pointer is not printed.
bool Printer::llvmOp(Operation *o) {
  if (auto c = dyn_cast<LLVM::IntToPtrOp>(o)) {
    auto it = addresses.find(c.getArg());
    if (it == addresses.end())
      return fail(o, "a pointer made from an integer that does not come from "
                     "a tensor");
    Address a = it->second;
    addresses[c.getResult()] = a;
    return true;
  }
  if (auto g = dyn_cast<LLVM::GEPOp>(o)) {
    auto it = addresses.find(g.getBase());
    if (it == addresses.end())
      return fail(o, "a pointer that does not come from a tensor");
    Address a = it->second;
    auto indices = g.getIndices();
    if (indices.size() != 1 || g.getElemType() != a.type)
      return fail(o, "a pointer step that is not a number of elements of its "
                     "tensor");
    auto step = *indices.begin();
    a.at =
        "(" + a.at + " + " +
        (isa<Value>(step) ? name(cast<Value>(step))
                          : std::to_string(cast<IntegerAttr>(step).getInt())) +
        ")";
    addresses[g.getResult()] = a;
    return true;
  }
  if (auto x = dyn_cast<LLVM::ExtractValueOp>(o)) {
    auto it = exchanges.find(x.getContainer());
    if (it == exchanges.end() || x.getPosition().size() != 1)
      return fail(o, "a field of a value that is not a compare-and-swap");
    names[x.getResult()] =
        x.getPosition()[0] == 0 ? it->second.first : it->second.second;
    return true;
  }
  if (isa<LLVM::LoadOp, LLVM::StoreOp, LLVM::AtomicRMWOp,
          LLVM::AtomicCmpXchgOp>(o))
    return atomicOp(o);
  return fail(o, "the Metal code generator cannot print this op");
}

// The Vx name of an atomic order.
static StringRef vxOrder(LLVM::AtomicOrdering o) {
  switch (o) {
  case LLVM::AtomicOrdering::monotonic:
    return "Relaxed";
  case LLVM::AtomicOrdering::acquire:
    return "Acquire";
  case LLVM::AtomicOrdering::release:
    return "Release";
  case LLVM::AtomicOrdering::acq_rel:
    return "AcqRel";
  case LLVM::AtomicOrdering::seq_cst:
    return "SeqCst";
  default:
    return stringifyAtomicOrdering(o);
  }
}

// Sets `out` to the element that `ptr` points to, when Metal has an atomic on
// it that holds a `t`.
bool Printer::atomicAt(Operation *o, Value ptr, Type t, Address &out) {
  auto it = addresses.find(ptr);
  if (it == addresses.end())
    return fail(o, "an atomic on a pointer that does not come from a tensor");
  out = it->second;
  if (t.isInteger(64))
    return fail(o, "a 64-bit atomic. The Apple GPU has 64-bit atomics only "
                   "for min and max, and they do not give the old value");
  if (!t.isInteger(32) || t != out.type) {
    std::string s;
    llvm::raw_string_ostream ts(s);
    ts << t;
    return fail(o, "an atomic on " + s +
                       ". The Metal code generator prints atomics only on "
                       "i32 and u32");
  }
  if (out.space == "thread")
    return fail(o, "an atomic on a tensor in the memory of one thread");
  if (out.space != "device" && out.space != "threadgroup")
    return fail(o, "an atomic on a table of constants");
  return true;
}

// A Relaxed read is an Acquire read in Vx (docs/lang/semantics.md, section
// 2.5). Metal atomics take only `memory_order_relaxed`, so a fence after the
// read gives the Acquire. Metal names `memory_order_acquire` from version 4.1
// only, so the fence takes `memory_order_seq_cst`, which every Metal with
// fences has and which is at least as strong as an acquire fence.
void Printer::acquireFence(const Address &a) {
  if (weakRelaxed)
    return;
  if (a.space == "threadgroup")
    line() << "atomic_thread_fence(mem_flags::mem_threadgroup, "
              "memory_order_seq_cst, thread_scope_threadgroup);\n";
  else
    line() << "atomic_thread_fence(mem_flags::mem_device, "
              "memory_order_seq_cst, thread_scope_device);\n";
}

bool Printer::atomicOp(Operation *o) {
  using LLVM::AtomicOrdering;
  auto relaxedOnly = [&](AtomicOrdering order) {
    if (order == AtomicOrdering::monotonic)
      return true;
    return fail(o, "an atomic with the order " + vxOrder(order) +
                       ". Metal atomics on the Apple GPU take only Relaxed");
  };
  // The element as a Metal atomic, signed or not.
  auto object = [](const Address &a, bool isSigned) {
    return "(" + a.space + (isSigned ? " atomic_int *)&" : " atomic_uint *)&") +
           a.ptr + "[" + a.at + "]";
  };
  constexpr const char *relaxed = "memory_order_relaxed";
  Address a;

  if (auto load = dyn_cast<LLVM::LoadOp>(o)) {
    if (load.getOrdering() == AtomicOrdering::not_atomic)
      return fail(o, "a load through a pointer that is not atomic");
    if (!atomicAt(o, load.getAddr(), load.getType(), a) ||
        !relaxedOnly(load.getOrdering()))
      return false;
    line() << "int " << define(load.getRes()) << " = atomic_load_explicit("
           << object(a, true) << ", " << relaxed << ");\n";
    acquireFence(a);
    return true;
  }

  if (auto store = dyn_cast<LLVM::StoreOp>(o)) {
    if (store.getOrdering() == AtomicOrdering::not_atomic)
      return fail(o, "a store through a pointer that is not atomic");
    if (addresses.count(store.getValue()))
      return fail(o, "a store of a pointer into a tensor");
    if (!atomicAt(o, store.getAddr(), store.getValue().getType(), a) ||
        !relaxedOnly(store.getOrdering()))
      return false;
    line() << "atomic_store_explicit(" << object(a, true) << ", "
           << name(store.getValue()) << ", " << relaxed << ");\n";
    return true;
  }

  if (auto rmw = dyn_cast<LLVM::AtomicRMWOp>(o)) {
    if (addresses.count(rmw.getVal()))
      return fail(o, "an atomic on a pointer into a tensor");
    if (!atomicAt(o, rmw.getPtr(), rmw.getVal().getType(), a) ||
        !relaxedOnly(rmw.getOrdering()))
      return false;
    std::string r = define(rmw.getRes()), x = name(rmw.getVal());
    using LLVM::AtomicBinOp;
    if (rmw.getBinOp() == AtomicBinOp::uinc_wrap) {
      // Metal has no such atomic, so a compare-and-swap writes it. The new
      // value is 0 when the old one is `x` or more, and the old one plus 1
      // otherwise.
      std::string old = fresh("w");
      line() << "int " << r << ";\n";
      line() << "{\n";
      line() << "  uint " << old << " = atomic_load_explicit("
             << object(a, false) << ", " << relaxed << ");\n";
      line() << "  while (!atomic_compare_exchange_weak_explicit("
             << object(a, false) << ", &" << old << ", " << old << " >= (uint)"
             << x << " ? 0u : " << old << " + 1u, " << relaxed << ", "
             << relaxed << ")) {\n";
      line() << "  }\n";
      line() << "  " << r << " = (int)" << old << ";\n";
      line() << "}\n";
      acquireFence(a);
      return true;
    }
    // A signed max or min compares with the sign. The others give the same
    // bits on a signed and an unsigned atomic.
    const char *fn = nullptr;
    bool isSigned = false;
    switch (rmw.getBinOp()) {
    case AtomicBinOp::xchg:
      fn = "atomic_exchange_explicit";
      break;
    case AtomicBinOp::add:
      fn = "atomic_fetch_add_explicit";
      break;
    case AtomicBinOp::sub:
      fn = "atomic_fetch_sub_explicit";
      break;
    case AtomicBinOp::_and:
      fn = "atomic_fetch_and_explicit";
      break;
    case AtomicBinOp::_or:
      fn = "atomic_fetch_or_explicit";
      break;
    case AtomicBinOp::_xor:
      fn = "atomic_fetch_xor_explicit";
      break;
    case AtomicBinOp::max:
      fn = "atomic_fetch_max_explicit";
      isSigned = true;
      break;
    case AtomicBinOp::min:
      fn = "atomic_fetch_min_explicit";
      isSigned = true;
      break;
    case AtomicBinOp::umax:
      fn = "atomic_fetch_max_explicit";
      break;
    case AtomicBinOp::umin:
      fn = "atomic_fetch_min_explicit";
      break;
    default:
      return fail(o, "the atomic operation '" +
                         stringifyAtomicBinOp(rmw.getBinOp()) +
                         "', which Metal does not have");
    }
    line() << "int " << r << " = (int)" << fn << "(" << object(a, isSigned)
           << ", " << (isSigned ? "" : "(uint)") << x << ", " << relaxed
           << ");\n";
    acquireFence(a);
    return true;
  }

  auto cas = cast<LLVM::AtomicCmpXchgOp>(o);
  if (addresses.count(cas.getCmp()) || addresses.count(cas.getVal()))
    return fail(o, "a compare-and-swap of a pointer into a tensor");
  if (!atomicAt(o, cas.getPtr(), cas.getVal().getType(), a) ||
      !relaxedOnly(cas.getSuccessOrdering()) ||
      !relaxedOnly(cas.getFailureOrdering()))
    return false;
  std::string found = fresh(), wrote = fresh(), expected = fresh("e");
  std::string current = name(cas.getCmp());
  line() << "int " << found << ";\n";
  line() << "bool " << wrote << ";\n";
  line() << "{\n";
  line() << "  uint " << expected << " = (uint)" << current << ";\n";
  // MSL has only a weak compare-and-swap, which can fail with no change. Then
  // the value it found is `current`, and it tries again.
  line() << "  do {\n";
  line() << "    " << wrote << " = atomic_compare_exchange_weak_explicit("
         << object(a, false) << ", &" << expected << ", (uint)"
         << name(cas.getVal()) << ", " << relaxed << ", " << relaxed << ");\n";
  line() << "  } while (" << (cas.getWeak() ? "false" : "!" + wrote) << " && "
         << expected << " == (uint)" << current << ");\n";
  line() << "  " << found << " = (int)" << expected << ";\n";
  line() << "}\n";
  exchanges[cas.getRes()] = {found, wrote};
  acquireFence(a);
  return true;
}

bool Printer::gpuOp(Operation *o) {
  auto builtin = [&](StringRef var, gpu::Dimension d, Value r) {
    static const char *axis[] = {"x", "y", "z"};
    line() << "int " << define(r) << " = (int)" << var << "."
           << axis[static_cast<int>(d)] << ";\n";
    return true;
  };
  if (auto i = dyn_cast<gpu::ThreadIdOp>(o))
    return builtin("vx_tid", i.getDimension(), i.getResult());
  if (auto i = dyn_cast<gpu::BlockIdOp>(o))
    return builtin("vx_tgid", i.getDimension(), i.getResult());
  if (auto i = dyn_cast<gpu::GridDimOp>(o))
    return builtin("vx_ntg", i.getDimension(), i.getResult());
  if (auto i = dyn_cast<gpu::BlockDimOp>(o))
    return builtin("vx_tptg", i.getDimension(), i.getResult());
  if (auto i = dyn_cast<gpu::LaneIdOp>(o)) {
    line() << "int " << define(i.getResult()) << " = (int)vx_lane;\n";
    return true;
  }
  if (auto i = dyn_cast<gpu::SubgroupSizeOp>(o)) {
    line() << "int " << define(i.getResult()) << " = (int)vx_simd;\n";
    return true;
  }
  if (isa<gpu::BarrierOp>(o)) {
    // As `bar.sync`: the threads of the block wait, and each sees the writes
    // to device and shared memory that the others made before it.
    line() << "threadgroup_barrier(mem_flags::mem_device | "
              "mem_flags::mem_threadgroup);\n";
    return true;
  }
  if (isa<gpu::SubgroupMmaLoadMatrixOp, gpu::SubgroupMmaStoreMatrixOp,
          gpu::SubgroupMmaComputeOp, gpu::SubgroupMmaConstantMatrixOp>(o))
    return mmaOp(o);
  if (auto i = dyn_cast<gpu::SubgroupIdOp>(o)) {
    line() << "int " << define(i.getResult())
           << " = (int)(vx_tid.x / vx_simd);\n";
    return true;
  }
  if (auto i = dyn_cast<gpu::NumSubgroupsOp>(o)) {
    line() << "int " << define(i.getResult())
           << " = (int)((vx_tptg.x + vx_simd - 1) / vx_simd);\n";
    return true;
  }
  if (auto red = dyn_cast<gpu::SubgroupReduceOp>(o)) {
    // The whole SIMD-group of 32 threads, as `simd_sum` and the others. They
    // take a vector too, and reduce each element on its own.
    if (red.getClusterSize())
      return fail(o, "a subgroup reduction of a cluster");
    std::string ty, uty;
    if (!type(red.getType(), ty, o) || !unsignedType(red.getType(), uty, o))
      return false;
    std::string x = name(red.getValue()), expr;
    using R = gpu::AllReduceOperation;
    switch (red.getOp()) {
    case R::ADD:
      expr = "simd_sum(" + x + ")";
      break;
    case R::MUL:
      expr = "simd_product(" + x + ")";
      break;
    case R::MINNUMF:
    case R::MINSI:
      expr = "simd_min(" + x + ")";
      break;
    case R::MAXNUMF:
    case R::MAXSI:
      expr = "simd_max(" + x + ")";
      break;
    case R::MINUI:
      expr = "(" + ty + ")simd_min((" + uty + ")" + x + ")";
      break;
    case R::MAXUI:
      expr = "(" + ty + ")simd_max((" + uty + ")" + x + ")";
      break;
    case R::AND:
      expr = "simd_and(" + x + ")";
      break;
    case R::OR:
      expr = "simd_or(" + x + ")";
      break;
    case R::XOR:
      expr = "simd_xor(" + x + ")";
      break;
    default:
      return fail(o, "a subgroup reduction that Metal has no function for");
    }
    line() << ty << " " << define(red.getResult()) << " = " << expr << ";\n";
    return true;
  }
  if (auto s = dyn_cast<gpu::ShuffleOp>(o)) {
    // A SIMD-group has 32 threads, so only a shuffle across 32 lanes is the
    // same operation.
    IntegerAttr width;
    if (!matchPattern(s.getWidth(), m_Constant(&width)) || width.getInt() != 32)
      return fail(o, "a shuffle that is not across 32 lanes");
    std::string ty;
    if (!type(s.getShuffleResult().getType(), ty, o))
      return false;
    const char *fn = nullptr;
    switch (s.getMode()) {
    case gpu::ShuffleMode::XOR:
      fn = "simd_shuffle_xor";
      break;
    case gpu::ShuffleMode::DOWN:
      fn = "simd_shuffle_down";
      break;
    case gpu::ShuffleMode::UP:
      fn = "simd_shuffle_up";
      break;
    case gpu::ShuffleMode::IDX:
      fn = "simd_shuffle";
      break;
    }
    line() << ty << " " << define(s.getShuffleResult()) << " = " << fn << "("
           << name(s.getValue()) << ", (ushort)" << name(s.getOffset())
           << ");\n";
    // A shuffle within 32 lanes always finds its lane, except that `down`
    // and `up` can go past the end. The result is then the thread's own
    // value, as on NVIDIA.
    std::string valid = "true";
    if (s.getMode() == gpu::ShuffleMode::DOWN)
      valid = "(int)vx_lane + " + name(s.getOffset()) + " < 32";
    if (s.getMode() == gpu::ShuffleMode::UP)
      valid = "(int)vx_lane >= " + name(s.getOffset());
    line() << "bool " << define(s.getValid()) << " = " << valid << ";\n";
    return true;
  }
  return fail(o, "the Metal code generator cannot print this op");
}

// Whether the type of `memref` says that its last stride is 1.
static bool unitLastStride(Value memref) {
  SmallVector<int64_t> strides;
  int64_t offset;
  auto t = cast<MemRefType>(memref.getType());
  return succeeded(t.getStridesAndOffset(strides, offset)) &&
         !strides.empty() && strides.back() == 1;
}

// The vector ops of an `mlir!` block. A vector has 2, 3 or 4 elements, as the
// vectors of MSL have.
bool Printer::vectorOp(Operation *o) {
  if (isa<vector::LoadOp, vector::StoreOp>(o)) {
    bool load = isa<vector::LoadOp>(o);
    auto ld = dyn_cast<vector::LoadOp>(o);
    auto st = dyn_cast<vector::StoreOp>(o);
    Value memref = load ? ld.getBase() : st.getBase();
    ValueRange indices = load ? ld.getIndices() : st.getIndices();
    VectorType vt = load ? ld.getVectorType() : st.getVectorType();
    std::optional<uint64_t> align =
        load ? ld.getAlignment() : st.getAlignment();
    Type elem = vt.getElementType();
    if (vt.getRank() != 1 ||
        cast<MemRefType>(memref.getType()).getElementType() != elem)
      return fail(o, "a vector load or store of a type other than the "
                     "elements of its memref");
    View v;
    if (!viewOf(memref, v, o))
      return false;
    if (!unitLastStride(memref))
      return fail(o, "a vector load or store from a memref whose type does "
                     "not say that its last stride is 1");
    std::string ty;
    if (!type(vt, ty, o))
      return false;
    // MSL aligns a vector of 3 elements as one of 4. Without the alignment,
    // the packed type reads the elements at any address.
    int64_t n = vt.getNumElements();
    int64_t need = (n == 3 ? 4 : n) * ((elem.getIntOrFloatBitWidth() + 7) / 8);
    bool aligned = align && static_cast<int64_t>(*align) >= need;
    if (!aligned && (elem.isBF16() || elem.isInteger(1) || elem.isInteger(64)))
      return fail(o, "a vector load or store of bf16, i1 or i64 with no "
                     "alignment attribute of the size of the vector");
    std::string target = aligned ? ty : "packed_" + ty;
    std::string at = "*(" + std::string(load ? "const " : "") + v.space + " " +
                     target + " *)&" + element(v, indices);
    if (load)
      line() << ty << " " << define(ld.getResult()) << " = "
             << (aligned ? at : ty + "(" + at + ")") << ";\n";
    else
      line() << at << " = "
             << (aligned ? name(st.getValueToStore())
                         : target + "(" + name(st.getValueToStore()) + ")")
             << ";\n";
    return true;
  }
  if (o->getNumResults() != 1)
    return fail(o, "the Metal code generator cannot print this op");
  Value r = o->getResult(0);
  std::string ty;
  if (!type(r.getType(), ty, o))
    return false;
  // A position of `vector.extract` or `vector.insert` in a vector of rank 1.
  auto position = [&](ArrayRef<OpFoldResult> at, std::string &out) {
    if (at.size() != 1)
      return fail(o, "a position in a vector of more than one dimension");
    out = foldResult(at[0]);
    return true;
  };
  std::string expr;
  if (auto x = dyn_cast<vector::ExtractOp>(o)) {
    std::string at;
    if (!position(x.getMixedPosition(), at))
      return false;
    expr = name(x.getSource()) + "[" + at + "]";
  } else if (auto x = dyn_cast<vector::InsertOp>(o)) {
    std::string at;
    if (!position(x.getMixedPosition(), at))
      return false;
    line() << ty << " " << define(r) << " = " << name(x.getDest()) << ";\n";
    line() << name(r) << "[" << at << "] = " << name(x.getValueToStore())
           << ";\n";
    return true;
  } else if (auto x = dyn_cast<vector::BitCastOp>(o)) {
    expr = "as_type<" + ty + ">(" + name(x.getSource()) + ")";
  } else if (auto x = dyn_cast<vector::BroadcastOp>(o)) {
    if (isa<VectorType>(x.getSource().getType()))
      return fail(o, "a broadcast of a vector");
    expr = ty + "(" + name(x.getSource()) + ")";
  } else if (auto x = dyn_cast<vector::FromElementsOp>(o)) {
    expr = ty + "(";
    for (auto [k, e] : llvm::enumerate(x.getElements()))
      expr += (k ? ", " : "") + name(e);
    expr += ")";
  } else if (auto x = dyn_cast<vector::FMAOp>(o)) {
    expr = "fma(" + name(x.getLhs()) + ", " + name(x.getRhs()) + ", " +
           name(x.getAcc()) + ")";
  } else if (auto x = dyn_cast<vector::ReductionOp>(o)) {
    // In order from the first element, as LLVM reduces a float vector with
    // no fast-math flags.
    std::string uty;
    if (!unsignedType(r.getType(), uty, o))
      return false;
    bool isFloat = isa<FloatType>(r.getType());
    std::string v = name(x.getVector());
    int64_t n = x.getSourceVectorType().getNumElements();
    std::string acc = x.getAcc() ? name(x.getAcc()) : "";
    using K = vector::CombiningKind;
    K kind = x.getKind();
    auto combine = [&](const std::string &l,
                       const std::string &e) -> std::string {
      switch (kind) {
      case K::ADD:
        return isFloat ? "(" + l + " + " + e + ")"
                       : "(" + ty + ")((" + uty + ")" + l + " + (" + uty + ")" +
                             e + ")";
      case K::MUL:
        if (isFloat)
          return "(" + l + " * " + e + ")";
        if (r.getType().isInteger(16))
          return i16Product(l, e);
        return "(" + ty + ")((" + uty + ")" + l + " * (" + uty + ")" + e + ")";
      case K::MAXNUMF:
        return "fmax(" + l + ", " + e + ")";
      case K::MINNUMF:
        return "fmin(" + l + ", " + e + ")";
      case K::MAXSI:
        return "max(" + l + ", " + e + ")";
      case K::MINSI:
        return "min(" + l + ", " + e + ")";
      case K::AND:
        return "(" + l + " & " + e + ")";
      case K::OR:
        return "(" + l + " | " + e + ")";
      case K::XOR:
        return "(" + l + " ^ " + e + ")";
      default:
        return "";
      }
    };
    expr = acc.empty() ? v + "[0]" : combine(acc, v + "[0]");
    for (int64_t k = 1; k < n && !expr.empty(); ++k)
      expr = combine(expr, v + "[" + std::to_string(k) + "]");
    if (expr.empty() || combine("a", "b").empty())
      return fail(o, "a vector reduction that the Metal code generator cannot "
                     "print");
  } else {
    return fail(o, "the Metal code generator cannot print this op");
  }
  line() << ty << " " << define(r) << " = " << expr << ";\n";
  return true;
}

// The simdgroup matrices of an `mlir!` block: the `gpu.subgroup_mma_*` ops.
// The threads of a SIMD-group run each of them together.
bool Printer::mmaOp(Operation *o) {
  // `&p[..]` and the elements of a row, for a matrix at `indices` of `memref`.
  // A `leadDimension` of 0 is the row stride of a memref of 2 dimensions.
  auto place = [&](Value memref, ValueRange indices, int64_t lead, Type elem,
                   std::string &at, std::string &rowLength) {
    View v;
    if (!viewOf(memref, v, o))
      return false;
    if (cast<MemRefType>(memref.getType()).getElementType() != elem)
      return fail(o, "a simdgroup matrix of a type other than the elements "
                     "of its memref");
    if (!unitLastStride(memref))
      return fail(o, "a simdgroup matrix in a memref whose type does not say "
                     "that its last stride is 1");
    if (lead > 0)
      rowLength = std::to_string(lead);
    else if (v.strides.size() == 2)
      rowLength = v.strides[0];
    else
      return fail(o, "`leadDimension = 0` in a memref that does not have 2 "
                     "dimensions");
    at = "&" + element(v, indices);
    return true;
  };
  if (auto c = dyn_cast<gpu::SubgroupMmaConstantMatrixOp>(o)) {
    std::string ty, ety;
    auto m = cast<gpu::MMAMatrixType>(c.getType());
    if (!type(m, ty, o) || !type(m.getElementType(), ety, o))
      return false;
    line() << ty << " " << define(c.getResult())
           << " = make_filled_simdgroup_matrix<" << ety << ", 8, 8>("
           << name(c.getValue()) << ");\n";
    return true;
  }
  if (auto load = dyn_cast<gpu::SubgroupMmaLoadMatrixOp>(o)) {
    auto m = cast<gpu::MMAMatrixType>(load.getRes().getType());
    std::string ty, at, row;
    if (!type(m, ty, o) || !place(load.getSrcMemref(), load.getIndices(),
                                  load.getLeadDimension().getSExtValue(),
                                  m.getElementType(), at, row))
      return false;
    line() << ty << " " << define(load.getRes()) << ";\n";
    line() << "simdgroup_load(" << name(load.getRes()) << ", " << at
           << ", (ulong)" << row << ", ulong2(0, 0), "
           << (load.getTranspose() ? "true" : "false") << ");\n";
    return true;
  }
  if (auto store = dyn_cast<gpu::SubgroupMmaStoreMatrixOp>(o)) {
    auto m = cast<gpu::MMAMatrixType>(store.getSrc().getType());
    std::string at, row;
    if (!place(store.getDstMemref(), store.getIndices(),
               store.getLeadDimension().getSExtValue(), m.getElementType(), at,
               row))
      return false;
    line() << "simdgroup_store(" << name(store.getSrc()) << ", " << at
           << ", (ulong)" << row << ", ulong2(0, 0), "
           << (store.getTranspose() ? "true" : "false") << ");\n";
    return true;
  }
  auto mul = cast<gpu::SubgroupMmaComputeOp>(o);
  if (mul.getATranspose() || mul.getBTranspose())
    return fail(o, "a simdgroup multiply with a transposed operand: load the "
                   "operand with `transpose` instead");
  std::string ty;
  if (!type(mul.getRes().getType(), ty, o))
    return false;
  line() << ty << " " << define(mul.getRes()) << ";\n";
  line() << "simdgroup_multiply_accumulate(" << name(mul.getRes()) << ", "
         << name(mul.getOpA()) << ", " << name(mul.getOpB()) << ", "
         << name(mul.getOpC()) << ");\n";
  return true;
}

bool Printer::memrefOp(Operation *o) {
  if (auto meta = dyn_cast<memref::ExtractStridedMetadataOp>(o)) {
    if (registerMemrefs.contains(meta.getBaseBuffer()))
      return true;
  } else if (o->getNumResults() == 1 &&
             registerMemrefs.contains(o->getResult(0))) {
    return true;
  }
  if (auto load = dyn_cast<memref::LoadOp>(o)) {
    View v;
    if (!viewOf(load.getMemRef(), v, o))
      return false;
    std::string ty;
    if (!type(load.getType(), ty, o))
      return false;
    line() << ty << " " << define(load.getResult()) << " = "
           << element(v, load.getIndices()) << ";\n";
    return true;
  }
  if (auto store = dyn_cast<memref::StoreOp>(o)) {
    View v;
    if (!viewOf(store.getMemRef(), v, o))
      return false;
    line() << element(v, store.getIndices()) << " = "
           << name(store.getValueToStore()) << ";\n";
    return true;
  }
  if (auto dim = dyn_cast<memref::DimOp>(o)) {
    View v;
    if (!viewOf(dim.getSource(), v, o))
      return false;
    std::optional<int64_t> k = dim.getConstantIndex();
    if (!k || *k < 0 || *k >= static_cast<int64_t>(v.sizes.size()))
      return fail(o, "a dimension that is not a constant");
    line() << "int " << define(dim.getResult()) << " = " << v.sizes[*k]
           << ";\n";
    return true;
  }
  if (auto e = dyn_cast<memref::ExtractAlignedPointerAsIndexOp>(o)) {
    View v;
    if (!viewOf(e.getSource(), v, o))
      return false;
    Type elem = cast<MemRefType>(e.getSource().getType()).getElementType();
    addresses[e.getResult()] = {v.ptr, v.base, v.space, elem};
    return true;
  }
  // A cast to another memory space changes only the type. The elements stay
  // in the memory of the source, for example shared memory that a function
  // for a tensor in any memory gets.
  if (isa<memref::CastOp, memref::MemorySpaceCastOp>(o)) {
    View v;
    if (!viewOf(o->getOperand(0), v, o))
      return false;
    views[o->getResult(0)] = v;
    return true;
  }
  if (auto rc = dyn_cast<memref::ReinterpretCastOp>(o)) {
    View src;
    if (!viewOf(rc.getSource(), src, o))
      return false;
    View v;
    v.ptr = src.ptr;
    v.base = src.base;
    v.space = src.space;
    v.origin = fresh("o");
    line() << "const int " << v.origin << " = " << src.base << " + "
           << foldResult(rc.getMixedOffsets()[0]) << ";\n";
    for (OpFoldResult s : rc.getMixedSizes())
      v.sizes.push_back(foldResult(s));
    for (OpFoldResult s : rc.getMixedStrides())
      v.strides.push_back(foldResult(s));
    views[rc.getResult()] = v;
    return true;
  }
  if (auto sv = dyn_cast<memref::SubViewOp>(o)) {
    View src;
    if (!viewOf(sv.getSource(), src, o))
      return false;
    View v;
    v.ptr = src.ptr;
    v.base = src.base;
    v.space = src.space;
    v.origin = fresh("o");
    std::string at = src.origin;
    for (auto [k, off] : llvm::enumerate(sv.getMixedOffsets()))
      at += " + " + foldResult(off) + " * " + src.strides[k];
    line() << "const int " << v.origin << " = " << at << ";\n";
    llvm::SmallBitVector dropped = sv.getDroppedDims();
    for (auto [k, size] : llvm::enumerate(sv.getMixedSizes())) {
      if (dropped.test(k))
        continue;
      v.sizes.push_back(foldResult(size));
      v.strides.push_back("(" + src.strides[k] + " * " +
                          foldResult(sv.getMixedStrides()[k]) + ")");
    }
    views[sv.getResult()] = v;
    return true;
  }
  // The parts of a view. A reinterpret_cast of the base buffer with them gives
  // the view back, as for a row of a row of a tensor of rank 3.
  if (auto meta = dyn_cast<memref::ExtractStridedMetadataOp>(o)) {
    View src;
    if (!viewOf(meta.getSource(), src, o))
      return false;
    View buffer;
    buffer.ptr = src.ptr;
    buffer.base = src.base;
    buffer.origin = src.base;
    buffer.space = src.space;
    views[meta.getBaseBuffer()] = buffer;
    line() << "const int " << define(meta.getOffset()) << " = " << src.origin
           << " - " << src.base << ";\n";
    for (auto [k, size] : llvm::enumerate(meta.getSizes()))
      line() << "const int " << define(size) << " = " << src.sizes[k] << ";\n";
    for (auto [k, stride] : llvm::enumerate(meta.getStrides()))
      line() << "const int " << define(stride) << " = " << src.strides[k]
             << ";\n";
    return true;
  }
  if (auto get = dyn_cast<memref::GetGlobalOp>(o)) {
    MemRefType t = get.getType();
    View v;
    v.ptr = get.getName().str();
    v.base = "0";
    v.origin = "0";
    auto space = dyn_cast_or_null<IntegerAttr>(t.getMemorySpace());
    v.space = (space && space.getInt() == 3) ||
                      isa_and_nonnull<gpu::AddressSpaceAttr>(t.getMemorySpace())
                  ? "threadgroup"
                  : "constant";
    for (int64_t s : t.getShape())
      v.sizes.push_back(std::to_string(s));
    if (!layoutStrides(t, v.sizes, v.strides, o))
      return false;
    views[get.getResult()] = v;
    return true;
  }
  if (auto alloca = dyn_cast<memref::AllocaOp>(o)) {
    MemRefType t = alloca.getType();
    if (!t.hasStaticShape())
      return fail(o, "a stack slot whose size is not known when compiling");
    std::string elem;
    if (!type(t.getElementType(), elem, o))
      return false;
    View v;
    v.ptr = fresh("a");
    v.base = "0";
    v.origin = "0";
    v.space = "thread";
    line() << "thread " << elem << " " << v.ptr << "["
           << std::max<int64_t>(t.getNumElements(), 1) << "];\n";
    for (int64_t s : t.getShape())
      v.sizes.push_back(std::to_string(s));
    if (!layoutStrides(t, v.sizes, v.strides, o))
      return false;
    views[alloca.getResult()] = v;
    return true;
  }
  return fail(o, "the Metal code generator cannot print this op");
}

bool Printer::ifOp(scf::IfOp i) {
  for (Value r : i.getResults()) {
    std::string ty;
    if (!type(r.getType(), ty, i))
      return false;
    line() << ty << " " << define(r) << ";\n";
  }
  line() << "if (" << name(i.getCondition()) << ") {\n";
  ++depth;
  if (!block(i.getThenRegion().front()))
    return false;
  assignResults(i.getResults(), i.thenYield().getOperands());
  --depth;
  if (!i.getElseRegion().empty()) {
    line() << "} else {\n";
    ++depth;
    if (!block(i.getElseRegion().front()))
      return false;
    assignResults(i.getResults(), i.elseYield().getOperands());
    --depth;
  }
  line() << "}\n";
  return true;
}

// `scf.while` as `while (true)`: the before region decides, and the after
// region makes the values of the next turn.
bool Printer::whileOp(scf::WhileOp w) {
  SmallVector<std::string> results, carried, passed;
  for (Value r : w.getResults()) {
    std::string ty;
    if (!type(r.getType(), ty, w))
      return false;
    line() << ty << " " << define(r) << ";\n";
  }
  line() << "{\n";
  ++depth;
  for (Value init : w.getInits()) {
    std::string ty;
    if (!type(init.getType(), ty, w))
      return false;
    carried.push_back(fresh("c"));
    line() << ty << " " << carried.back() << " = " << name(init) << ";\n";
  }
  line() << "while (true) {\n";
  ++depth;
  std::string go = fresh("go");
  line() << "bool " << go << ";\n";
  for (Value r : w.getResults()) {
    std::string ty;
    if (!type(r.getType(), ty, w))
      return false;
    passed.push_back(fresh("d"));
    line() << ty << " " << passed.back() << ";\n";
  }
  line() << "{\n";
  ++depth;
  Block &before = w.getBefore().front();
  for (auto [arg, c] : llvm::zip(before.getArguments(), carried)) {
    std::string ty;
    if (!type(arg.getType(), ty, w))
      return false;
    line() << ty << " " << define(arg) << " = " << c << ";\n";
  }
  if (!block(before))
    return false;
  scf::ConditionOp cond = w.getConditionOp();
  line() << go << " = " << name(cond.getCondition()) << ";\n";
  for (auto [d, v] : llvm::zip(passed, cond.getArgs()))
    line() << d << " = " << name(v) << ";\n";
  --depth;
  line() << "}\n";
  line() << "if (!" << go << ") {\n";
  ++depth;
  for (auto [r, d] : llvm::zip(w.getResults(), passed))
    line() << name(r) << " = " << d << ";\n";
  line() << "break;\n";
  --depth;
  line() << "}\n";
  line() << "{\n";
  ++depth;
  Block &after = w.getAfter().front();
  for (auto [arg, d] : llvm::zip(after.getArguments(), passed)) {
    std::string ty;
    if (!type(arg.getType(), ty, w))
      return false;
    line() << ty << " " << define(arg) << " = " << d << ";\n";
  }
  if (!block(after))
    return false;
  for (auto [c, v] : llvm::zip(carried, w.getYieldOp().getOperands()))
    line() << c << " = " << name(v) << ";\n";
  --depth;
  line() << "}\n";
  --depth;
  line() << "}\n";
  --depth;
  line() << "}\n";
  return true;
}

bool Printer::forOp(scf::ForOp f) {
  std::string ty;
  if (!type(f.getInductionVar().getType(), ty, f))
    return false;
  SmallVector<std::string> carried;
  for (Value r : f.getResults()) {
    std::string rt;
    if (!type(r.getType(), rt, f))
      return false;
    line() << rt << " " << define(r) << ";\n";
  }
  line() << "{\n";
  ++depth;
  for (Value init : f.getInitArgs()) {
    std::string it;
    if (!type(init.getType(), it, f))
      return false;
    carried.push_back(fresh("c"));
    line() << it << " " << carried.back() << " = " << name(init) << ";\n";
  }
  std::string iv = define(f.getInductionVar());
  std::string uty;
  if (!unsignedType(f.getInductionVar().getType(), uty, f))
    return false;
  // The lifted loops that become `for` loops compare with a sign.
  if (f.getUnsignedCmp())
    return fail(f, "a for loop that compares without a sign");
  // The Metal compiler does not unroll a short loop of constant bounds by
  // itself, and llama.cpp's kernels ask for it. In an expert product, that
  // took a kernel from 8.80 to 8.44 ms.
  std::optional<int64_t> lo = getConstantIntValue(f.getLowerBound());
  std::optional<int64_t> hi = getConstantIntValue(f.getUpperBound());
  std::optional<int64_t> step = getConstantIntValue(f.getStep());
  if (lo && hi && step && *step > 0 && *hi > *lo &&
      (*hi - *lo + *step - 1) / *step <= maxUnrolledTrips)
    line() << "#pragma clang loop unroll(full)\n";
  // The step wraps as the integer arithmetic of MLIR does: signed overflow is
  // undefined in MSL.
  line() << "for (" << ty << " " << iv << " = " << name(f.getLowerBound())
         << "; " << iv << " < " << name(f.getUpperBound()) << "; " << iv
         << " = (" << ty << ")((" << uty << ")" << iv << " + (" << uty << ")"
         << name(f.getStep()) << ")) {\n";
  ++depth;
  for (auto [arg, c] : llvm::zip(f.getRegionIterArgs(), carried)) {
    std::string at;
    if (!type(arg.getType(), at, f))
      return false;
    line() << at << " " << define(arg) << " = " << c << ";\n";
  }
  if (!block(*f.getBody()))
    return false;
  auto yield = cast<scf::YieldOp>(f.getBody()->getTerminator());
  for (auto [c, v] : llvm::zip(carried, yield.getOperands()))
    line() << c << " = " << name(v) << ";\n";
  --depth;
  line() << "}\n";
  for (auto [r, c] : llvm::zip(f.getResults(), carried))
    line() << name(r) << " = " << c << ";\n";
  --depth;
  line() << "}\n";
  return true;
}

bool Printer::switchOp(scf::IndexSwitchOp s) {
  for (Value r : s.getResults()) {
    std::string ty;
    if (!type(r.getType(), ty, s))
      return false;
    line() << ty << " " << define(r) << ";\n";
  }
  line() << "switch (" << name(s.getArg()) << ") {\n";
  auto body = [&](Region &region) {
    ++depth;
    line() << "{\n";
    ++depth;
    bool ok = block(region.front());
    if (ok)
      assignResults(
          s.getResults(),
          cast<scf::YieldOp>(region.front().getTerminator()).getOperands());
    line() << "break;\n";
    --depth;
    line() << "}\n";
    --depth;
    return ok;
  };
  for (auto [value, region] : llvm::zip(s.getCases(), s.getCaseRegions())) {
    line() << "case " << value << ":\n";
    if (!body(region))
      return false;
  }
  line() << "default:\n";
  if (!body(s.getDefaultRegion()))
    return false;
  line() << "}\n";
  return true;
}

// Makes each kernel of `m` structured: no calls, numbers in values instead of
// stack slots, and `scf` instead of a CFG.

// The memref and the indices of an access to memory, or none for another op.
static std::optional<std::pair<OpOperand *, MutableOperandRange>>
accessOf(Operation *op) {
  if (auto x = dyn_cast<memref::LoadOp>(op))
    return {{&x.getMemrefMutable(), x.getIndicesMutable()}};
  if (auto x = dyn_cast<memref::StoreOp>(op))
    return {{&x.getMemrefMutable(), x.getIndicesMutable()}};
  if (auto x = dyn_cast<vector::LoadOp>(op))
    return {{&x.getBaseMutable(), x.getIndicesMutable()}};
  if (auto x = dyn_cast<vector::StoreOp>(op))
    return {{&x.getBaseMutable(), x.getIndicesMutable()}};
  if (auto x = dyn_cast<gpu::SubgroupMmaLoadMatrixOp>(op))
    return {{&x.getSrcMemrefMutable(), x.getIndicesMutable()}};
  if (auto x = dyn_cast<gpu::SubgroupMmaStoreMatrixOp>(op))
    return {{&x.getDstMemrefMutable(), x.getIndicesMutable()}};
  return std::nullopt;
}

static bool wideEnoughForRange(Type ty) {
  return ty.isIndex() ||
         (isa<IntegerType>(ty) && ty.getIntOrFloatBitWidth() >= 32);
}

// The threads of a block along `d`, when each launch of the kernel around `o`
// has a block of the same size.
static std::optional<int64_t> knownBlockThreads(Operation *o,
                                                gpu::Dimension d) {
  auto f = o->getParentOfType<gpu::GPUFuncOp>();
  if (!f || !f.getKnownBlockSize())
    return std::nullopt;
  return (*f.getKnownBlockSize())[static_cast<unsigned>(d)];
}

// Inclusive non-negative ranges [lo, hi] of integer and index values, deduced
// from constants, the ids of threads, lanes and subgroups, `scf.for` induction
// variables, casts, bounded addition/multiplication/division/remainder,
// `memref.extract_strided_metadata` offsets, and enclosing `scf.if` guards.
// Every returned bound satisfies `0 <= lo <= hi <= (1 << 30)`.
//
// The ranges stay valid only while no op that they come from changes.
class NonNegativeRanges {
public:
  using Range = std::pair<int64_t, int64_t>;

  // The range of `v` at `at`, or none when there is no proof of one.
  std::optional<Range> of(Value v, Operation *at) {
    // The guards around `at` depend only on its region.
    std::pair<Value, Region *> key(v, at->getParentRegion());
    if (auto it = known.find(key); it != known.end())
      return it->second;
    std::optional<Range> range = compute(v, at);
    known[key] = range;
    return range;
  }

private:
  std::optional<Range> compute(Value v, Operation *at);

  llvm::DenseMap<std::pair<Value, Region *>, std::optional<Range>> known;
};

std::optional<NonNegativeRanges::Range>
NonNegativeRanges::compute(Value v, Operation *at) {
  constexpr int64_t kMaxBound = 1LL << 30;
  auto tighten = [&](Range r) {
    for (Operation *p = at->getParentOp(); p; p = p->getParentOp()) {
      auto ifOp = dyn_cast<scf::IfOp>(p);
      if (!ifOp || !ifOp.getThenRegion().isAncestor(at->getParentRegion()))
        continue;
      auto cmp = ifOp.getCondition().getDefiningOp<arith::CmpIOp>();
      if (!cmp)
        continue;
      auto pred = cmp.getPredicate();
      if ((pred == arith::CmpIPredicate::slt ||
           pred == arith::CmpIPredicate::ult) &&
          cmp.getLhs() == v) {
        if (std::optional<int64_t> k = getConstantIntValue(cmp.getRhs());
            k && *k > 0)
          r.second = std::min(r.second, *k - 1);
      }
    }
    return r;
  };
  if (std::optional<int64_t> c = getConstantIntValue(v)) {
    if (*c < 0 || *c > kMaxBound)
      return std::nullopt;
    return std::make_pair(*c, *c);
  }
  if (auto arg = dyn_cast<BlockArgument>(v)) {
    if (auto forOp =
            dyn_cast_or_null<scf::ForOp>(arg.getOwner()->getParentOp());
        forOp && arg == forOp.getInductionVar() && !forOp.getUnsignedCmp() &&
        wideEnoughForRange(v.getType())) {
      auto lb = of(forOp.getLowerBound(), forOp);
      std::optional<int64_t> ub = getConstantIntValue(forOp.getUpperBound());
      std::optional<int64_t> step = getConstantIntValue(forOp.getStep());
      if (lb && ub && step && *ub > lb->first && *ub <= kMaxBound &&
          *step > 0 && *step <= kMaxBound)
        return tighten({lb->first, *ub - 1});
    }
    return std::nullopt;
  }
  Operation *def = v.getDefiningOp();
  if (!def)
    return std::nullopt;
  // The range of an id that is below `count` and below the `upper_bound` of its
  // op. Each of the two can be missing.
  auto idBelow = [&](std::optional<llvm::APInt> upperBound,
                     std::optional<int64_t> count) -> std::optional<Range> {
    if (upperBound && upperBound->isStrictlyPositive() &&
        upperBound->ule(kMaxBound)) {
      int64_t ub = upperBound->getZExtValue();
      count = count ? std::min(*count, ub) : ub;
    }
    if (!count || *count <= 0 || *count > kMaxBound)
      return std::nullopt;
    return tighten({0, *count - 1});
  };
  if (auto id = dyn_cast<gpu::ThreadIdOp>(def))
    return idBelow(id.getUpperBound(),
                   knownBlockThreads(id, id.getDimension()));
  if (auto id = dyn_cast<gpu::LaneIdOp>(def))
    return idBelow(id.getUpperBound(), simdgroupThreads);
  if (auto id = dyn_cast<gpu::SubgroupIdOp>(def)) {
    // It prints as `vx_tid.x / vx_simd`, so only the x axis counts.
    std::optional<int64_t> count = knownBlockThreads(id, gpu::Dimension::x);
    if (count)
      count = (*count + simdgroupThreads - 1) / simdgroupThreads;
    return idBelow(id.getUpperBound(), count);
  }
  if (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtUIOp,
          arith::ExtSIOp>(def)) {
    if (!wideEnoughForRange(v.getType()))
      return std::nullopt;
    auto inner = of(def->getOperand(0), at);
    if (!inner)
      return std::nullopt;
    return tighten(*inner);
  }
  if (isa<arith::AddIOp>(def)) {
    if (!wideEnoughForRange(v.getType()))
      return std::nullopt;
    auto lhs = of(def->getOperand(0), at);
    auto rhs = of(def->getOperand(1), at);
    int64_t lo = 0, hi = 0;
    if (!lhs || !rhs || llvm::AddOverflow(lhs->first, rhs->first, lo) ||
        llvm::AddOverflow(lhs->second, rhs->second, hi) || hi > kMaxBound)
      return std::nullopt;
    return tighten({lo, hi});
  }
  if (isa<arith::MulIOp>(def)) {
    if (!wideEnoughForRange(v.getType()))
      return std::nullopt;
    auto lhs = of(def->getOperand(0), at);
    auto rhs = of(def->getOperand(1), at);
    int64_t lo = 0, hi = 0;
    if (!lhs || !rhs || llvm::MulOverflow(lhs->first, rhs->first, lo) ||
        llvm::MulOverflow(lhs->second, rhs->second, hi) || hi > kMaxBound)
      return std::nullopt;
    return tighten({lo, hi});
  }
  if (isa<arith::DivUIOp, arith::DivSIOp>(def)) {
    auto lhs = of(def->getOperand(0), at);
    std::optional<int64_t> d = getConstantIntValue(def->getOperand(1));
    if (!lhs || !d || *d <= 0)
      return std::nullopt;
    return tighten({lhs->first / *d, lhs->second / *d});
  }
  if (isa<arith::RemUIOp, arith::RemSIOp>(def)) {
    auto lhs = of(def->getOperand(0), at);
    std::optional<int64_t> d = getConstantIntValue(def->getOperand(1));
    if (!lhs || !d || *d <= 0)
      return std::nullopt;
    return tighten({0, std::min(lhs->second, *d - 1)});
  }
  if (auto meta = dyn_cast<memref::ExtractStridedMetadataOp>(def);
      meta && v == meta.getOffset()) {
    if (auto rc = meta.getSource().getDefiningOp<memref::ReinterpretCastOp>()) {
      OpFoldResult off = rc.getMixedOffsets()[0];
      if (auto attr = dyn_cast<Attribute>(off)) {
        int64_t c = cast<IntegerAttr>(attr).getInt();
        if (c >= 0 && c <= kMaxBound)
          return std::make_pair(c, c);
        return std::nullopt;
      }
      return of(cast<Value>(off), at);
    }
    if (auto srcTy = dyn_cast<MemRefType>(meta.getSource().getType())) {
      SmallVector<int64_t> strides;
      int64_t off;
      if (succeeded(srcTy.getStridesAndOffset(strides, off)) &&
          !ShapedType::isDynamic(off) && off >= 0 && off <= kMaxBound)
        return std::make_pair(off, off);
    }
  }
  return std::nullopt;
}

// Replaces each `scf.for` that is provably single-trip (`step >= ub > 0` and
// `0 <= lb < ub`) with its body. This removes the single-pass `across
// subgroups` and `across lanes` loop wrappers on the Apple GPU so CSE merges
// subgroup and lane index math across consecutive phases.
static void foldSingleTripForLoops(gpu::GPUModuleOp m) {
  SmallVector<scf::ForOp> loops;
  m.walk([&](scf::ForOp f) { loops.push_back(f); });
  for (scf::ForOp f : loops) {
    if (f.getUnsignedCmp() || !f.getInitArgs().empty() ||
        !wideEnoughForRange(f.getInductionVar().getType()))
      continue;
    std::optional<int64_t> ub = getConstantIntValue(f.getUpperBound());
    std::optional<int64_t> step = getConstantIntValue(f.getStep());
    if (!ub || !step || *ub <= 0 || *step < *ub || *ub > (1LL << 30) ||
        *step > (1LL << 30))
      continue;
    // A new analysis for each loop, because this removes the loop.
    auto range = NonNegativeRanges().of(f.getLowerBound(), f);
    if (!range || range->first < 0 || range->second >= *ub)
      continue;
    Block *body = f.getBody();
    auto yield = cast<scf::YieldOp>(body->getTerminator());
    f.getInductionVar().replaceAllUsesWith(f.getLowerBound());
    Block *parent = f->getBlock();
    parent->getOperations().splice(Block::iterator(f), body->getOperations(),
                                   body->begin(), Block::iterator(yield));
    f.erase();
  }
}

// Walks backward from `bar` in the same block until an explicit barrier.
// Returns true iff every intervening op writes no non-private memory and reads
// only private allocas, readonly device args, or shared globals (recorded in
// `sharedReads`). Stops with false at block start so loop backedges stay safe.
static bool collectReadOnlyBeforeBarrier(Operation *bar, gpu::GPUFuncOp f,
                                         llvm::StringSet<> &sharedReads) {
  std::function<bool(Operation *)> scanOp = [&](Operation *op) -> bool {
    if (isa<scf::IfOp, scf::ForOp>(op))
      return allInIfOrForRegions(op, scanOp);
    if (isThreadLocalOrReadonlyOp(op, f))
      return true;
    if (auto load = dyn_cast<memref::LoadOp>(op)) {
      if (std::optional<StringRef> sym = sharedGlobalName(load.getMemRef())) {
        sharedReads.insert(*sym);
        return true;
      }
    }
    return false;
  };
  for (Operation *p = bar->getPrevNode(); p; p = p->getPrevNode()) {
    if (isa<gpu::BarrierOp>(p) || isSubgroupBarrier(p))
      return true;
    if (!scanOp(p))
      return false;
  }
  return false;
}

// Walks forward from `bar` in the same block until `gpu.barrier`. Returns true
// iff every intervening op does only thread-local or readonly-device work, or
// stores to shared globals not in `sharedReads` (with no shared loads).
static bool onlyDisjointSharedWritesBeforeBlockBarrier(
    Operation *bar, gpu::GPUFuncOp f, const llvm::StringSet<> &sharedReads) {
  std::function<bool(Operation *)> scanOp = [&](Operation *op) -> bool {
    if (isa<scf::IfOp, scf::ForOp>(op))
      return allInIfOrForRegions(op, scanOp);
    if (isThreadLocalOrReadonlyOp(op, f))
      return true;
    if (auto store = dyn_cast<memref::StoreOp>(op)) {
      if (std::optional<StringRef> sym = sharedGlobalName(store.getMemRef()))
        return !sharedReads.contains(*sym);
    }
    return false;
  };
  for (Operation *n = bar->getNextNode(); n; n = n->getNextNode()) {
    if (isa<gpu::BarrierOp>(n))
      return true;
    if (!scanOp(n))
      return false;
  }
  return false;
}

// Removes a subgroup barrier (`nvvm.bar.warp.sync`) that orders no two accesses
// to the same memory. A block barrier (`gpu.barrier`) follows it, and one of
// these is true:
// - Between the two barriers, the lanes touch only their own private memory and
//   read-only device memory.
// - Since the barrier before it, the lanes wrote only private memory. Between
//   it and the block barrier, they read no shared memory, and write only shared
//   tiles that they did not read since the barrier before it.
static void elideRedundantSubgroupBarriers(gpu::GPUModuleOp m) {
  SmallVector<Operation *> barriers;
  m.walk([&](Operation *op) {
    if (isSubgroupBarrier(op))
      barriers.push_back(op);
  });
  std::reverse(barriers.begin(), barriers.end());
  for (Operation *bar : barriers) {
    auto f = bar->getParentOfType<gpu::GPUFuncOp>();
    if (followedByBlockBarrier(bar)) {
      bar->erase();
      continue;
    }
    llvm::StringSet<> sharedReads;
    if (collectReadOnlyBeforeBarrier(bar, f, sharedReads) &&
        onlyDisjointSharedWritesBeforeBlockBarrier(bar, f, sharedReads))
      bar->erase();
  }
}

struct SplitOffset {
  Value dyn;
  int64_t constant = 0;
};

// Splits an integer or index value into a non-negative dynamic base and a
// non-negative additive constant (`v == dyn + constant`, with `dyn == nullptr`
// when `v` is a non-negative constant). Only splits an `arith.addi` when
// `ranges` proves that the base is in [0, hi] and `hi + constant <= (1 << 30)`,
// so splitting can never break 32-bit wrapping arithmetic or form an
// out-of-bounds negative base pointer.
static SplitOffset splitConstOffset(Value v, Operation *at,
                                    NonNegativeRanges &ranges) {
  constexpr int64_t kMaxBound = 1LL << 30;
  if (std::optional<int64_t> c = getConstantIntValue(v)) {
    if (*c >= 0 && *c <= kMaxBound)
      return {Value(), *c};
    return {v, 0};
  }
  if (auto cast = v.getDefiningOp<arith::IndexCastOp>()) {
    Type srcTy = cast.getIn().getType();
    if (srcTy.isInteger(32) || srcTy.isInteger(64)) {
      SplitOffset inner = splitConstOffset(cast.getIn(), at, ranges);
      if (!inner.dyn || inner.constant > 0)
        return inner;
    }
    return {v, 0};
  }
  if (auto cast = v.getDefiningOp<arith::IndexCastUIOp>()) {
    Type srcTy = cast.getIn().getType();
    if (srcTy.isInteger(32) || srcTy.isInteger(64)) {
      SplitOffset inner = splitConstOffset(cast.getIn(), at, ranges);
      if (!inner.dyn || inner.constant > 0)
        return inner;
    }
    return {v, 0};
  }
  if (auto add = v.getDefiningOp<arith::AddIOp>();
      add && wideEnoughForRange(v.getType())) {
    Value other;
    int64_t k = 0;
    if (std::optional<int64_t> n = getConstantIntValue(add.getRhs())) {
      other = add.getLhs();
      k = *n;
    } else if (std::optional<int64_t> n = getConstantIntValue(add.getLhs())) {
      other = add.getRhs();
      k = *n;
    }
    if (other && k >= 0 && k <= kMaxBound) {
      if (auto range = ranges.of(other, at);
          range && range->second <= kMaxBound - k) {
        SplitOffset inner = splitConstOffset(other, at, ranges);
        int64_t sum = 0;
        if (!llvm::AddOverflow(inner.constant, k, sum) && sum <= kMaxBound)
          return {inner.dyn, sum};
      }
    }
  }
  return {v, 0};
}

// An access to shared memory at an index `x + c`, with a number `c`, as an
// unrolled loop makes, becomes an access at `c` of a view that starts at `x`.
// The printer then prints `(tile + x)[c]`, and the Metal compiler puts `c` in
// the address. With `tile[x + c]` it computed each address, and an expert
// product took 6% longer. Also folds scalar accesses through strided
// `memref.reinterpret_cast` views of shared memory into a single 1D base view
// plus constant index so CSE shares one base pointer across unrolled offsets.
// Not device memory: there the same form made a flash attention 4% slower.
static void splitSharedOffsets(gpu::GPUModuleOp m) {
  SmallVector<Operation *> accesses;
  m.walk([&](Operation *op) {
    if (accessOf(op))
      accesses.push_back(op);
  });
  // Below, only accesses change, and no range comes from an access.
  NonNegativeRanges ranges;
  // For multi-dimensional identity-layout shared memrefs (used by the legacy
  // code generator), only fold scalar accesses to 1D views in blocks that have
  // at least one constant index or splittable constant offset on that memref.
  DenseSet<std::pair<Block *, Value>> blockMemrefsWithConstOffset;
  for (Operation *op : accesses) {
    if (!isa<memref::LoadOp, memref::StoreOp>(op))
      continue;
    auto [memref, indices] = *accessOf(op);
    auto t = cast<MemRefType>(memref->get().getType());
    if (!isSharedMemorySpace(t.getMemorySpace()) ||
        !t.getLayout().isIdentity() || !t.hasStaticShape() || t.getRank() <= 1)
      continue;
    for (OpOperand &use : indices) {
      SplitOffset s = splitConstOffset(use.get(), op, ranges);
      if (!s.dyn || s.constant > 0) {
        blockMemrefsWithConstOffset.insert({op->getBlock(), memref->get()});
        break;
      }
    }
  }
  for (Operation *op : accesses) {
    auto [memref, indices] = *accessOf(op);
    auto t = cast<MemRefType>(memref->get().getType());
    if (!isSharedMemorySpace(t.getMemorySpace()))
      continue;
    auto rc = memref->get().getDefiningOp<memref::ReinterpretCastOp>();
    bool foldScalarTo1D = isa<memref::LoadOp, memref::StoreOp>(op) &&
                          (rc || (t.getLayout().isIdentity() &&
                                  t.hasStaticShape() && t.getRank() > 1 &&
                                  blockMemrefsWithConstOffset.contains(
                                      {op->getBlock(), memref->get()})));
    if (!foldScalarTo1D && t.getLayout().isIdentity() && t.hasStaticShape()) {
      SmallVector<int64_t> strides;
      int64_t offset;
      if (failed(t.getStridesAndOffset(strides, offset)))
        continue;
      OpBuilder b(op);
      Location loc = op->getLoc();
      Value start;
      SmallVector<Value> rest;
      for (auto [k, use] : llvm::enumerate(indices)) {
        Value i = use.get();
        SplitOffset s = splitConstOffset(i, op, ranges);
        if (!s.dyn || s.constant == 0) {
          rest.push_back(i);
          continue;
        }
        Value x =
            s.dyn.getType().isIndex()
                ? s.dyn
                : arith::IndexCastOp::create(b, loc, b.getIndexType(), s.dyn)
                      .getResult();
        Value scaled =
            strides[k] == 1
                ? x
                : arith::MulIOp::create(
                      b, loc, x,
                      arith::ConstantIndexOp::create(b, loc, strides[k]));
        start = start ? arith::AddIOp::create(b, loc, start, scaled).getResult()
                      : scaled;
        rest.push_back(arith::ConstantIndexOp::create(b, loc, s.constant));
      }
      if (!start)
        continue;
      SmallVector<OpFoldResult> sizes, unit;
      for (int64_t n : t.getShape())
        sizes.push_back(b.getIndexAttr(n));
      for (int64_t st : strides)
        unit.push_back(b.getIndexAttr(st));
      auto viewType = MemRefType::get(
          t.getShape(), t.getElementType(),
          StridedLayoutAttr::get(b.getContext(), ShapedType::kDynamic, strides),
          t.getMemorySpace());
      Value view = memref::ReinterpretCastOp::create(
          b, loc, viewType, memref->get(), OpFoldResult(start), sizes, unit);
      memref->set(view);
      indices.assign(rest);
      continue;
    }

    if (!foldScalarTo1D)
      continue;
    SmallVector<int64_t> strides;
    int64_t offset;
    if (failed(t.getStridesAndOffset(strides, offset)) ||
        llvm::any_of(strides, [](int64_t s) {
          return ShapedType::isDynamic(s) || s < 0;
        }))
      continue;
    // Skip a 1D unit-stride view that already has a single constant index and
    // no constant part in its offset.
    if (rc && t.getRank() == 1 && strides[0] == 1 && indices.size() == 1 &&
        getConstantIntValue(indices[0].get()).has_value()) {
      OpFoldResult rcOff = rc.getMixedOffsets()[0];
      bool hasConstOff = false;
      if (auto attr = dyn_cast<Attribute>(rcOff))
        hasConstOff = cast<IntegerAttr>(attr).getInt() > 0;
      else
        hasConstOff =
            splitConstOffset(cast<Value>(rcOff), op, ranges).constant > 0;
      if (!hasConstOff)
        continue;
    }

    constexpr int64_t kMaxBound = 1LL << 30;
    struct DynTerm {
      Value val;
      int64_t stride;
    };
    SmallVector<DynTerm> dynTerms;
    int64_t constOff = 0;
    bool dynNonNeg = true;
    int64_t dynHi = 0;
    auto recordDyn = [&](Value v, int64_t stride) {
      dynTerms.push_back({v, stride});
      if (!dynNonNeg)
        return;
      auto r = ranges.of(v, op);
      int64_t scaledHi = 0, nextHi = 0;
      if (!r || llvm::MulOverflow(r->second, stride, scaledHi) ||
          llvm::AddOverflow(dynHi, scaledHi, nextHi) || nextHi > kMaxBound)
        dynNonNeg = false;
      else
        dynHi = nextHi;
    };
    if (rc) {
      OpFoldResult rcOff = rc.getMixedOffsets()[0];
      if (auto attr = dyn_cast<Attribute>(rcOff)) {
        int64_t c = cast<IntegerAttr>(attr).getInt();
        if (c < 0 || c > kMaxBound)
          continue;
        constOff = c;
      } else {
        Value v = cast<Value>(rcOff);
        SplitOffset s = splitConstOffset(v, op, ranges);
        constOff = s.constant;
        if (s.dyn)
          recordDyn(s.dyn, 1);
      }
    }
    for (auto [k, use] : llvm::enumerate(indices)) {
      Value idx = use.get();
      SplitOffset s = splitConstOffset(idx, op, ranges);
      int64_t scaledConst = 0, nextConst = 0;
      if (!llvm::MulOverflow(s.constant, strides[k], scaledConst) &&
          !llvm::AddOverflow(constOff, scaledConst, nextConst) &&
          nextConst <= kMaxBound) {
        constOff = nextConst;
        if (s.dyn)
          recordDyn(s.dyn, strides[k]);
      } else {
        recordDyn(idx, strides[k]);
      }
    }
    // Never split a positive constant subscript off a dynamic base unless the
    // base is proven non-negative and `dyn + constOff` cannot overflow;
    // otherwise `source + dyn` could form a pointer before the allocation or
    // break wrapping arithmetic.
    if (constOff > 0 && !dynTerms.empty() &&
        (!dynNonNeg || dynHi > kMaxBound - constOff))
      continue;

    OpBuilder b(op);
    Location loc = op->getLoc();
    auto toIndex = [&](Value x) -> Value {
      if (x.getType().isIndex())
        return x;
      return arith::IndexCastOp::create(b, loc, b.getIndexType(), x);
    };
    Value dyn;
    for (const DynTerm &term : dynTerms) {
      Value d = toIndex(term.val);
      Value scaled = term.stride == 1
                         ? d
                         : arith::MulIOp::create(b, loc, d,
                                                 arith::ConstantIndexOp::create(
                                                     b, loc, term.stride))
                               .getResult();
      dyn =
          dyn ? arith::AddIOp::create(b, loc, dyn, scaled).getResult() : scaled;
    }

    Value source = rc ? rc.getSource() : memref->get();
    int64_t size = 1;
    Value root = vx::stripMemrefViews(source);
    if (auto rootTy = dyn_cast<MemRefType>(root.getType());
        rootTy && rootTy.hasStaticShape() && rootTy.getNumElements() > 0)
      size = rootTy.getNumElements();
    int64_t staticOff = dyn ? ShapedType::kDynamic : 0;
    OpFoldResult offArg =
        dyn ? OpFoldResult(dyn) : OpFoldResult(b.getIndexAttr(0));
    auto viewType =
        MemRefType::get({size}, t.getElementType(),
                        StridedLayoutAttr::get(b.getContext(), staticOff, {1}),
                        t.getMemorySpace());
    Value view = memref::ReinterpretCastOp::create(
        b, loc, viewType, source, offArg,
        SmallVector<OpFoldResult>{b.getIndexAttr(size)},
        SmallVector<OpFoldResult>{b.getIndexAttr(1)});
    memref->set(view);
    indices.assign(
        ValueRange{arith::ConstantIndexOp::create(b, loc, constOff)});
  }
}

// Copies each field of the struct of type `type` at `from` to `to`, and each
// field of a struct in it.
static void copyFields(OpBuilder &b, Location loc, Value from, Value to,
                       LLVM::LLVMStructType type) {
  for (auto [i, field] : llvm::enumerate(type.getBody())) {
    auto at = [&](Value base) -> Value {
      return LLVM::GEPOp::create(b, loc, base.getType(), type, base,
                                 ArrayRef<LLVM::GEPArg>{0, int32_t(i)});
    };
    Value src = at(from);
    Value dst = at(to);
    if (auto inner = dyn_cast<LLVM::LLVMStructType>(field)) {
      copyFields(b, loc, src, dst, inner);
      continue;
    }
    Value value = LLVM::LoadOp::create(b, loc, field, src);
    LLVM::StoreOp::create(b, loc, value, dst);
  }
}

// A copy of a whole struct from one slot to another, a load whose only use is
// a store, becomes a copy of each field. SROA cannot split a slot that a load
// or a store takes whole. Nothing between the load and the store may write
// memory, so the fields read the same values at the store.
static void copyStructsFieldByField(gpu::GPUFuncOp f) {
  SmallVector<LLVM::StoreOp> copies;
  f.walk([&](LLVM::StoreOp store) {
    auto load = store.getValue().getDefiningOp<LLVM::LoadOp>();
    if (!load || !load->hasOneUse() || load->getBlock() != store->getBlock() ||
        !isa<LLVM::LLVMStructType>(load.getType()) || load.getVolatile_() ||
        store.getVolatile_())
      return;
    for (Operation *op = load->getNextNode(); op != store;
         op = op->getNextNode())
      if (!isMemoryEffectFree(op))
        return;
    copies.push_back(store);
  });
  for (LLVM::StoreOp store : copies) {
    auto load = store.getValue().getDefiningOp<LLVM::LoadOp>();
    OpBuilder b(store);
    copyFields(b, store.getLoc(), load.getAddr(), store.getAddr(),
               cast<LLVM::LLVMStructType>(load.getType()));
    store.erase();
    load.erase();
  }
}

LogicalResult structure(gpu::GPUModuleOp m, std::string &error) {
  MLIRContext *context = m.getContext();
  {
    PassManager pm(context, gpu::GPUModuleOp::getOperationName());
    pm.addPass(createLowerAffinePass());
    pm.addPass(createSCFToControlFlowPass());
    // This inlines a call from one function to another. The calls in a kernel
    // come next.
    pm.addPass(createInlinerPass());
    if (failed(pm.run(m))) {
      error = "inlining the functions that a kernel calls failed";
      return failure();
    }
  }
  // A call that stays here, for example a recursive one, is a printer error.
  SmallVector<func::CallOp> calls;
  for (gpu::GPUFuncOp f : m.getOps<gpu::GPUFuncOp>())
    f.walk([&](func::CallOp call) { calls.push_back(call); });
  SymbolTable symbols(m);
  KernelInliner inliner(context);
  InlinerConfig config;
  for (func::CallOp call : calls) {
    auto callee = symbols.lookup<func::FuncOp>(call.getCallee());
    if (!callee || callee.isExternal())
      continue;
    Region &body = callee.getBody();
    if (!body.hasOneBlock() &&
        call->getParentOp()->mightHaveTrait<OpTrait::SingleBlock>())
      continue;
    if (succeeded(inlineCall(inliner, config.getCloneCallback(), call, callee,
                             &body)))
      call.erase();
  }
  // The lifetime of a stack slot means nothing to Metal.
  SmallVector<Operation *> markers;
  m.walk([&](Operation *op) {
    if (isa<LLVM::LifetimeStartOp, LLVM::LifetimeEndOp>(op))
      markers.push_back(op);
  });
  for (Operation *op : markers)
    op->erase();

  for (gpu::GPUFuncOp f : m.getOps<gpu::GPUFuncOp>()) {
    OpBuilder builder(context);
    // mem2reg takes an `llvm.alloca` only in the entry block. The default code
    // generator puts the slot of a struct where the program makes the struct,
    // which can be in a loop. A slot of one value moves to the entry block,
    // and each pass of the loop uses the same slot.
    Block &entry = f.getBody().front();
    SmallVector<LLVM::AllocaOp> inLoops;
    f.walk([&](LLVM::AllocaOp a) {
      if (a->getBlock() != &entry && matchPattern(a.getArraySize(), m_One()))
        inLoops.push_back(a);
    });
    for (LLVM::AllocaOp a : inLoops) {
      OpBuilder at = OpBuilder::atBlockBegin(&entry);
      Type count = a.getArraySize().getType();
      Value one = LLVM::ConstantOp::create(at, a.getLoc(), count,
                                           at.getIntegerAttr(count, 1));
      a->moveAfter(one.getDefiningOp());
      a.getArraySizeMutable().assign(one);
    }
    // A struct or a tuple on the stack, as the default code generator makes
    // one, becomes one slot for each field. Metal has no `llvm.alloca`, and
    // the slots then become values below. A struct in a struct takes a second
    // pass.
    copyStructsFieldByField(f);
    for (bool split = true; split;) {
      SmallVector<DestructurableAllocationOpInterface> structs;
      f.walk([&](LLVM::AllocaOp a) {
        if (auto d = dyn_cast<DestructurableAllocationOpInterface>(*a))
          structs.push_back(d);
      });
      split = succeeded(tryToDestructureMemorySlots(structs, builder,
                                                    DataLayout::closest(f)));
    }
    SmallVector<PromotableAllocationOpInterface> slots;
    f.walk([&](memref::AllocaOp a) {
      if (a.getType().getRank() == 0)
        if (auto p = dyn_cast<PromotableAllocationOpInterface>(*a))
          slots.push_back(p);
    });
    f.walk([&](LLVM::AllocaOp a) {
      if (auto p = dyn_cast<PromotableAllocationOpInterface>(*a))
        slots.push_back(p);
    });
    DominanceInfo dominance(f);
    (void)tryToPromoteMemorySlots(slots, builder, DataLayout::closest(f),
                                  dominance);
  }
  {
    PassManager pm(context, gpu::GPUModuleOp::getOperationName());
    pm.addPass(createSymbolDCEPass());
    pm.addPass(createCanonicalizerPass());
    if (failed(pm.run(m))) {
      error = "simplifying a kernel failed";
      return failure();
    }
  }
  KernelToSCF lift;
  for (gpu::GPUFuncOp f : m.getOps<gpu::GPUFuncOp>()) {
    DominanceInfo dominance(f);
    if (failed(transformCFGToSCF(f.getBody(), lift, dominance))) {
      error = "the branches of kernel '" + f.getName().str() +
              "' could not be made structured";
      return failure();
    }
  }
  {
    PassManager pm(context, gpu::GPUModuleOp::getOperationName());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    if (failed(pm.run(m))) {
      error = "simplifying a structured kernel failed";
      return failure();
    }
  }
  // The lifted loops are `scf.while`. The Metal compiler unrolls a `for` with
  // a constant bound, and it left the same loop as a `while (true)` as it was.
  RewritePatternSet uplift(context);
  scf::populateUpliftWhileToForPatterns(uplift);
  if (failed(applyPatternsGreedily(m, std::move(uplift)))) {
    error = "making the loops of a kernel `for` loops failed";
    return failure();
  }
  foldSingleTripForLoops(m);
  {
    PassManager pm(context, gpu::GPUModuleOp::getOperationName());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    if (failed(pm.run(m))) {
      error = "simplifying folded loops failed";
      return failure();
    }
  }
  elideRedundantSubgroupBarriers(m);
  splitSharedOffsets(m);
  {
    PassManager pm(context, gpu::GPUModuleOp::getOperationName());
    pm.addPass(createCanonicalizerPass());
    pm.addPass(createCSEPass());
    if (failed(pm.run(m))) {
      error = "merging the views of shared memory failed";
      return failure();
    }
  }
  return success();
}

} // namespace

/// A copy of `gpuModule` in the shape that the printer takes, or null with
/// `error` set. `gpuModule` does not change.
static OwningOpRef<ModuleOp> structuredCopy(gpu::GPUModuleOp gpuModule,
                                            std::string &error) {
  MLIRContext *context = gpuModule.getContext();
  DialectRegistry registry;
  func::registerInlinerExtension(registry);
  memref::registerMemorySlotExternalModels(registry);
  context->appendDialectRegistry(registry);
  context->getOrLoadDialect<ub::UBDialect>();
  context->getOrLoadDialect<scf::SCFDialect>();

  OwningOpRef<ModuleOp> holder = ModuleOp::create(gpuModule.getLoc());
  holder->getBody()->push_back(gpuModule->clone());
  if (failed(
          structure(cast<gpu::GPUModuleOp>(holder->getBody()->front()), error)))
    return {};
  return holder;
}

// `-fweak-relaxed-atomics` marks the module that holds the device module.
static bool weakRelaxedAtomics(gpu::GPUModuleOp gpuModule) {
  auto parent = gpuModule->getParentOfType<ModuleOp>();
  return parent && parent->hasAttr("vx.weak_relaxed_atomics");
}

/// The MSL of the kernels in `gpuModule`, or the empty string with `error`
/// set. Works on a copy, so `gpuModule` does not change.
std::string mslImageOf(gpu::GPUModuleOp gpuModule, std::string &error) {
  OwningOpRef<ModuleOp> holder = structuredCopy(gpuModule, error);
  if (!holder)
    return {};
  std::string image;
  Printer printer(cast<gpu::GPUModuleOp>(holder->getBody()->front()),
                  weakRelaxedAtomics(gpuModule));
  if (!printer.print(image, error))
    return {};
  return image;
}

/// The MSL of each kernel in `gpuModule` on its own, by kernel name, or an
/// empty map with `error` set. Each image holds one kernel and the tables of
/// constants that it uses. Works on a copy, so `gpuModule` does not change.
llvm::StringMap<std::string> mslImagesOf(gpu::GPUModuleOp gpuModule,
                                         std::string &error) {
  OwningOpRef<ModuleOp> holder = structuredCopy(gpuModule, error);
  if (!holder)
    return {};
  llvm::StringMap<std::string> images;
  Printer printer(cast<gpu::GPUModuleOp>(holder->getBody()->front()),
                  weakRelaxedAtomics(gpuModule));
  if (!printer.printEach(images, error))
    return {};
  for (auto f : gpuModule.getOps<gpu::GPUFuncOp>()) {
    if (!images.contains(f.getName())) {
      error = "the Apple GPU printer lost the kernel " + f.getName().str();
      return {};
    }
  }
  return images;
}
