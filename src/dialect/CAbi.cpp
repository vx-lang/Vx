// The C ABI for a struct that a program passes to, or gets from, a C function,
// and for a number that is narrower than a register.
//
// A Vx struct reaches an `llvm.call` as one `!llvm.struct` value, and LLVM
// passes such a value one field per register. The C ABI of the platform says
// otherwise, so the C function reads its arguments from the wrong places. This
// pass rewrites each function that the code generators mark `vx.c_abi`, and
// each call to it, as clang does for the same C declaration. The marked
// functions are the declarations of C functions and the `extern fn`s that C
// can call. Such an `extern fn` builds each struct from its C parameters.
//
// - x86-64 (System V): a struct of more than 16 bytes goes on the stack
//   (`byval`). So does a smaller struct when too few registers remain for
//   it. Else each 8 bytes of it go in one register: a float register when the
//   8 bytes hold only floats, else an integer register.
// - AArch64 (AAPCS64): a struct of 1 to 4 floats of one type goes in float
//   registers. Another struct of more than 16 bytes goes as a pointer to a copy
//   that the caller makes. A smaller one goes in one or two 64-bit registers.
//
// On both, a struct result of more than 16 bytes goes in memory that the
// caller gives (`sret`), and a smaller one comes back as the arguments go.
//
// The code generators mark each `u8`, `u16` and `bool` parameter and result of
// these functions `llvm.zeroext`, and each `i8` and `i16` one `llvm.signext`,
// as clang does on x86-64. On AArch64, only Apple's C ABI widens such a number
// to 32 bits. On other AArch64 systems, clang leaves the marks off, and so does
// this pass. A mark there lets a function read bits that its caller did not
// set.
//
// On riscv64, the C ABI also sign-extends each 32-bit integer, signed or
// unsigned, to 64 bits, and a C function reads all 64 bits. So there this pass
// marks each 32-bit integer parameter and result of a `vx.c_abi` function
// `llvm.signext`, as clang does. The code generators mark every C function
// `vx.c_abi`, but they do not know the target.

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/TargetParser/Host.h"
#include "llvm/TargetParser/Triple.h"

#include <optional>

using namespace mlir;

// Both the early libc lowering and the final C ABI pass must recognize
// the same Vx declarations, including a function used through its address.
namespace mlir::vx {
SmallVector<std::pair<StringRef, LLVM::LLVMFunctionType>>
allocatorTypes(MLIRContext *ctx) {
  Type ptr = LLVM::LLVMPointerType::get(ctx), size = IntegerType::get(ctx, 64);
  auto twoSizes = LLVM::LLVMFunctionType::get(ptr, {size, size});
  return {{"malloc", LLVM::LLVMFunctionType::get(ptr, {size})},
          {"calloc", twoSizes},
          {"aligned_alloc", twoSizes},
          {"realloc", LLVM::LLVMFunctionType::get(ptr, {ptr, size})},
          {"free",
           LLVM::LLVMFunctionType::get(LLVM::LLVMVoidType::get(ctx), {ptr})}};
}

LLVM::LLVMFunctionType writeType(MLIRContext *ctx) {
  Type ptr = LLVM::LLVMPointerType::get(ctx), size = IntegerType::get(ctx, 64);
  return LLVM::LLVMFunctionType::get(size,
                                     {IntegerType::get(ctx, 32), ptr, size});
}
} // namespace mlir::vx

namespace {

struct Layout {
  uint64_t size, align;
};

// The C layout of `t`, or nothing for a type that this pass does not model.
std::optional<Layout> layoutOf(Type t) {
  if (auto i = dyn_cast<IntegerType>(t)) {
    if (i.getWidth() > 128)
      return std::nullopt;
    uint64_t bytes = llvm::PowerOf2Ceil((i.getWidth() + 7) / 8);
    return Layout{bytes, bytes};
  }
  if (t.isF16() || t.isBF16())
    return Layout{2, 2};
  if (t.isF32())
    return Layout{4, 4};
  if (t.isF64())
    return Layout{8, 8};
  if (isa<LLVM::LLVMPointerType>(t))
    return Layout{8, 8};
  if (auto a = dyn_cast<LLVM::LLVMArrayType>(t)) {
    std::optional<Layout> e = layoutOf(a.getElementType());
    if (!e)
      return std::nullopt;
    return Layout{e->size * a.getNumElements(), e->align};
  }
  if (auto s = dyn_cast<LLVM::LLVMStructType>(t)) {
    if (s.isPacked() || s.isOpaque())
      return std::nullopt;
    uint64_t size = 0, align = 1;
    for (Type field : s.getBody()) {
      std::optional<Layout> f = layoutOf(field);
      if (!f)
        return std::nullopt;
      size = llvm::alignTo(size, f->align) + f->size;
      align = std::max(align, f->align);
    }
    return Layout{llvm::alignTo(size, align), align};
  }
  return std::nullopt;
}

// A number or a pointer inside a struct, at its byte offset.
struct Leaf {
  uint64_t offset;
  Type type;
};

void leavesOf(Type t, uint64_t at, llvm::SmallVectorImpl<Leaf> &out) {
  if (auto a = dyn_cast<LLVM::LLVMArrayType>(t)) {
    uint64_t step = layoutOf(a.getElementType())->size;
    for (uint64_t i = 0; i < a.getNumElements(); ++i)
      leavesOf(a.getElementType(), at + i * step, out);
    return;
  }
  if (auto s = dyn_cast<LLVM::LLVMStructType>(t)) {
    uint64_t offset = 0;
    for (Type field : s.getBody()) {
      Layout f = *layoutOf(field);
      offset = llvm::alignTo(offset, f.align);
      leavesOf(field, at + offset, out);
      offset += f.size;
    }
    return;
  }
  out.push_back({at, t});
}

// A part of a struct that goes in one register, at its byte offset.
struct Piece {
  Type type;
  uint64_t offset;
};

// How one struct goes to or from a C function.
struct Plan {
  // In memory: `byval` on x86-64, a pointer to a copy on AArch64, and `sret`
  // for a result. Else in the registers of `pieces`.
  bool inMemory = false;
  llvm::SmallVector<Piece, 2> pieces;
  // The integer and float registers that `pieces` need.
  unsigned ints = 0, floats = 0;
};

// The System V plan for a struct of layout `l`, or nothing when the struct
// holds a type that the pass does not model.
std::optional<Plan> x86Plan(Type t, Layout l) {
  Plan plan;
  if (l.size > 16) {
    plan.inMemory = true;
    return plan;
  }
  llvm::SmallVector<Leaf> leaves;
  leavesOf(t, 0, leaves);
  MLIRContext *ctx = t.getContext();
  for (uint64_t lo = 0; lo < l.size; lo += 8) {
    uint64_t hi = std::min(lo + 8, l.size);
    bool any = false, integer = false;
    unsigned f32s = 0, f64s = 0;
    for (const Leaf &leaf : leaves) {
      uint64_t end = leaf.offset + layoutOf(leaf.type)->size;
      if (leaf.offset >= hi || end <= lo)
        continue;
      any = true;
      if (leaf.type.isF32())
        ++f32s;
      else if (leaf.type.isF64())
        ++f64s;
      else if (isa<FloatType>(leaf.type))
        return std::nullopt;
      else
        integer = true;
    }
    if (!any)
      return std::nullopt;
    Type piece;
    if (integer) {
      piece = IntegerType::get(ctx, (hi - lo) * 8);
      ++plan.ints;
    } else {
      if (f64s)
        piece = Float64Type::get(ctx);
      else if (f32s == 1)
        piece = Float32Type::get(ctx);
      else
        piece = VectorType::get({2}, Float32Type::get(ctx));
      ++plan.floats;
    }
    plan.pieces.push_back({piece, lo});
  }
  return plan;
}

// The AAPCS64 plan for a struct of layout `l`.
std::optional<Plan> aarch64Plan(Type t, Layout l) {
  Plan plan;
  MLIRContext *ctx = t.getContext();
  llvm::SmallVector<Leaf> leaves;
  leavesOf(t, 0, leaves);
  Type first = leaves.empty() ? Type() : leaves.front().type;
  bool sameFloats =
      first && isa<FloatType>(first) && leaves.size() <= 4 &&
      llvm::all_of(leaves,
                   [&](const Leaf &leaf) { return leaf.type == first; }) &&
      leaves.size() * layoutOf(first)->size == l.size;
  if (sameFloats) {
    plan.pieces.push_back({LLVM::LLVMArrayType::get(first, leaves.size()), 0});
    plan.floats = leaves.size();
    return plan;
  }
  if (l.size > 16) {
    plan.inMemory = true;
    return plan;
  }
  Type piece;
  if (l.align == 16)
    piece = IntegerType::get(ctx, 128);
  else if (l.size <= 8)
    piece = IntegerType::get(ctx, 64);
  else
    piece = LLVM::LLVMArrayType::get(IntegerType::get(ctx, 64), 2);
  plan.pieces.push_back({piece, 0});
  plan.ints = l.size > 8 ? 2 : 1;
  return plan;
}

// How one parameter of a C function changes.
struct Param {
  enum Kind { Same, Pieces, Memory } kind = Same;
  Type type; // the struct, for Pieces and Memory
  Layout layout{0, 0};
  Plan plan;
};

// Vx declares these C functions with 64-bit sizes, but a C size_t has 32 bits
// on wasm32. Each call, also one through a function pointer, goes to a wrapper
// that checks the sizes. A size that does not fit gives C's error result: null
// from an allocator, and -1 from write. LLVM inlines the wrapper.
LogicalResult adaptWasmSizes(ModuleOp module, SymbolTable &symbols,
                             StringRef name, LLVM::LLVMFunctionType vxType) {
  auto fn = symbols.lookup<LLVM::LLVMFuncOp>(name);
  if (!fn || !fn.isExternal() || fn.getFunctionType() != vxType)
    return success();

  ImplicitLocOpBuilder b(fn.getLoc(), fn);
  auto wrapper = LLVM::LLVMFuncOp::create(b, ("__vx_wasm_" + name).str(),
                                          vxType, LLVM::Linkage::Internal);
  StringAttr wrapperName = symbols.insert(wrapper);
  if (failed(SymbolTable::replaceAllSymbolUses(fn, wrapperName, module)))
    return fn.emitError("cannot adapt all uses of this C function to wasm32");
  wrapper.setAlwaysInline(true);
  SmallVector<Type> params(vxType.getParams());
  for (Type &param : params)
    if (param.isInteger(64))
      param = b.getI32Type();
  Type vxResult = vxType.getReturnType();
  const bool returnsSize = vxResult.isInteger(64);
  fn.setFunctionType(LLVM::LLVMFunctionType::get(
      returnsSize ? b.getI32Type() : vxResult, params));

  Block *entry = wrapper.addEntryBlock(b);
  Block *call = b.createBlock(&wrapper.getBody());
  Block *overflow = b.createBlock(&wrapper.getBody());
  b.setInsertionPointToEnd(entry);
  Value limit = LLVM::ConstantOp::create(b, b.getI64IntegerAttr(UINT32_MAX));
  Value fits;
  SmallVector<Value> args;
  for (Value arg : entry->getArguments()) {
    if (arg.getType().isInteger(64)) {
      Value inRange =
          LLVM::ICmpOp::create(b, LLVM::ICmpPredicate::ule, arg, limit);
      fits = fits ? LLVM::AndOp::create(b, fits, inRange).getResult() : inRange;
      arg = LLVM::TruncOp::create(b, b.getI32Type(), arg);
    }
    args.push_back(arg);
  }
  assert(fits && "each adapted C function takes at least one size");
  LLVM::CondBrOp::create(b, fits, call, ValueRange{}, overflow, ValueRange{});
  b.setInsertionPointToEnd(overflow);
  Value error =
      returnsSize
          ? LLVM::ConstantOp::create(b, b.getI64IntegerAttr(-1)).getResult()
          : LLVM::ZeroOp::create(b, vxResult).getResult();
  LLVM::ReturnOp::create(b, error);
  b.setInsertionPointToEnd(call);
  Value result = LLVM::CallOp::create(b, fn, args).getResult();
  if (returnsSize)
    result = LLVM::SExtOp::create(b, vxResult, result);
  LLVM::ReturnOp::create(b, result);
  return success();
}

struct CAbiPass : public PassWrapper<CAbiPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CAbiPass)

  llvm::StringRef getArgument() const override { return "vx-c-abi"; }

  llvm::StringRef getDescription() const override {
    return "Passes the structs of calls to C functions as the C ABI of the "
           "target says";
  }

  llvm::Triple triple;

  std::optional<Plan> planFor(Type t, Layout l) {
    if (triple.getArch() == llvm::Triple::x86_64)
      return x86Plan(t, l);
    return aarch64Plan(t, l);
  }

  // A stack slot of `size` bytes in the first block of the function that
  // holds `at`. The first block keeps it a frame slot inside a loop too.
  Value slot(Operation *at, uint64_t size, uint64_t align) {
    return slot(at->getParentOfType<LLVM::LLVMFuncOp>(), size, align);
  }

  Value slot(LLVM::LLVMFuncOp func, uint64_t size, uint64_t align) {
    Block &entry = func.getBody().front();
    OpBuilder b(&entry, entry.begin());
    Location loc = func.getLoc();
    MLIRContext *ctx = func.getContext();
    Value one = LLVM::ConstantOp::create(b, loc, IntegerType::get(ctx, 64), 1);
    Type bytes = LLVM::LLVMArrayType::get(IntegerType::get(ctx, 8), size);
    return LLVM::AllocaOp::create(b, loc, LLVM::LLVMPointerType::get(ctx),
                                  bytes, one, align);
  }

  // The body of a function that C calls. It gets the C parameters, builds
  // each struct from them at its start, and gives a struct result back as C
  // expects it.
  void rewriteBody(LLVM::LLVMFuncOp func, const Param &ret,
                   llvm::ArrayRef<Param> params) {
    Block &entry = func.getBody().front();
    Location loc = func.getLoc();
    MLIRContext *ctx = func.getContext();
    Type ptr = LLVM::LLVMPointerType::get(ctx);
    // The new arguments go after the old ones, and then the old ones go.
    Value sret;
    if (ret.kind == Param::Memory)
      sret = entry.addArgument(ptr, loc);
    OpBuilder b(&entry, entry.begin());
    for (auto [i, p] : llvm::enumerate(params)) {
      BlockArgument old = entry.getArgument(i);
      switch (p.kind) {
      case Param::Same:
        old.replaceAllUsesWith(entry.addArgument(old.getType(), old.getLoc()));
        break;
      case Param::Memory:
        old.replaceAllUsesWith(LLVM::LoadOp::create(
            b, loc, p.type, entry.addArgument(ptr, loc), p.layout.align));
        break;
      case Param::Pieces: {
        uint64_t align = std::max<uint64_t>(p.layout.align, 8);
        Value copy = slot(func, llvm::alignTo(p.layout.size, 8), align);
        for (const Piece &piece : p.plan.pieces)
          LLVM::StoreOp::create(b, loc, entry.addArgument(piece.type, loc),
                                at(b, loc, copy, piece.offset));
        old.replaceAllUsesWith(
            LLVM::LoadOp::create(b, loc, p.type, copy, align));
        break;
      }
      }
    }
    entry.eraseArguments(0, params.size());
    if (ret.kind == Param::Same)
      return;
    llvm::SmallVector<LLVM::ReturnOp> returns;
    func.walk([&](LLVM::ReturnOp r) { returns.push_back(r); });
    for (LLVM::ReturnOp r : returns) {
      OpBuilder rb(r);
      Location rloc = r.getLoc();
      Value value = r.getArg();
      if (ret.kind == Param::Memory) {
        LLVM::StoreOp::create(rb, rloc, value, sret, ret.layout.align);
        LLVM::ReturnOp::create(rb, rloc, ValueRange{});
        r.erase();
        continue;
      }
      uint64_t align = std::max<uint64_t>(ret.layout.align, 8);
      Value back = slot(func, llvm::alignTo(ret.layout.size, 8), align);
      LLVM::StoreOp::create(rb, rloc, value, back, align);
      llvm::SmallVector<Value, 2> parts;
      llvm::SmallVector<Type, 2> types;
      for (const Piece &piece : ret.plan.pieces) {
        parts.push_back(LLVM::LoadOp::create(rb, rloc, piece.type,
                                             at(rb, rloc, back, piece.offset)));
        types.push_back(piece.type);
      }
      Value out = parts.front();
      if (parts.size() > 1) {
        out = LLVM::PoisonOp::create(
            rb, rloc, LLVM::LLVMStructType::getLiteral(ctx, types));
        for (auto [i, part] : llvm::enumerate(parts))
          out = LLVM::InsertValueOp::create(
              rb, rloc, out, part,
              llvm::ArrayRef<int64_t>{static_cast<int64_t>(i)});
      }
      LLVM::ReturnOp::create(rb, rloc, out);
      r.erase();
    }
  }

  Value at(OpBuilder &b, Location loc, Value base, uint64_t offset) {
    if (offset == 0)
      return base;
    MLIRContext *ctx = b.getContext();
    return LLVM::GEPOp::create(
        b, loc, LLVM::LLVMPointerType::get(ctx), IntegerType::get(ctx, 8), base,
        llvm::ArrayRef<LLVM::GEPArg>{static_cast<int32_t>(offset)});
  }

  LogicalResult rewrite(LLVM::LLVMFuncOp func,
                        llvm::ArrayRef<LLVM::CallOp> calls) {
    MLIRContext *ctx = func.getContext();
    LLVM::LLVMFunctionType type = func.getFunctionType();
    Type ptr = LLVM::LLVMPointerType::get(ctx);
    Type i64 = IntegerType::get(ctx, 64);
    Type result = type.getReturnType();
    bool structs = isa<LLVM::LLVMStructType>(result) ||
                   llvm::any_of(type.getParams(), [](Type t) {
                     return isa<LLVM::LLVMStructType>(t);
                   });
    if (!structs)
      return success();
    if (triple.isOSWindows() || (triple.getArch() != llvm::Triple::x86_64 &&
                                 triple.getArch() != llvm::Triple::aarch64))
      return func.emitError("this compiler cannot pass a struct by value to "
                            "the C function `")
             << func.getSymName() << "` on " << triple.str();
    auto refuse = [&](Type t) {
      return func.emitError("this compiler cannot pass the struct ")
             << t << " by value to the C function `" << func.getSymName()
             << "`, because the C ABI of one of its fields is not modelled";
    };

    // The result.
    Param ret;
    if (isa<LLVM::LLVMStructType>(result)) {
      std::optional<Layout> l = layoutOf(result);
      if (!l || l->size == 0)
        return refuse(result);
      std::optional<Plan> plan = planFor(result, *l);
      if (!plan)
        return refuse(result);
      ret = {plan->inMemory ? Param::Memory : Param::Pieces, result, *l, *plan};
    }

    // The parameters. System V passes a struct in memory when the registers
    // that are left cannot hold all of it.
    unsigned freeInts = 6, freeFloats = 8;
    if (ret.kind == Param::Memory)
      --freeInts;
    auto take = [](unsigned &free, unsigned n) { free -= std::min(free, n); };
    llvm::SmallVector<Param> params;
    for (Type t : type.getParams()) {
      Param p;
      if (isa<LLVM::LLVMStructType>(t)) {
        std::optional<Layout> l = layoutOf(t);
        if (!l || l->size == 0)
          return refuse(t);
        std::optional<Plan> plan = planFor(t, *l);
        if (!plan)
          return refuse(t);
        bool fits = plan->ints <= freeInts && plan->floats <= freeFloats;
        if (triple.getArch() == llvm::Triple::x86_64 && !fits)
          plan->inMemory = true;
        p = {plan->inMemory ? Param::Memory : Param::Pieces, t, *l, *plan};
        if (!plan->inMemory) {
          take(freeInts, plan->ints);
          take(freeFloats, plan->floats);
        }
      } else if (isa<FloatType, VectorType>(t)) {
        take(freeFloats, 1);
      } else if (auto i = dyn_cast<IntegerType>(t)) {
        take(freeInts, i.getWidth() > 64 ? 2 : 1);
      } else if (isa<LLVM::LLVMPointerType>(t)) {
        take(freeInts, 1);
      }
      params.push_back(p);
    }

    // The new declaration.
    llvm::SmallVector<Type> newParams;
    llvm::SmallVector<Attribute> newAttrs;
    auto empty = DictionaryAttr::get(ctx);
    auto memoryAttrs = [&](llvm::StringRef kind, Type t, uint64_t align) {
      return DictionaryAttr::get(
          ctx, {NamedAttribute(StringAttr::get(ctx, kind), TypeAttr::get(t)),
                NamedAttribute(
                    StringAttr::get(ctx, LLVM::LLVMDialect::getAlignAttrName()),
                    IntegerAttr::get(i64, align))});
    };
    if (ret.kind == Param::Memory) {
      newParams.push_back(ptr);
      newAttrs.push_back(memoryAttrs(LLVM::LLVMDialect::getStructRetAttrName(),
                                     result, ret.layout.align));
    }
    for (auto [i, p] : llvm::enumerate(params)) {
      switch (p.kind) {
      case Param::Same:
        newParams.push_back(type.getParams()[i]);
        newAttrs.push_back(func.getArgAttrDict(i) ? func.getArgAttrDict(i)
                                                  : empty);
        break;
      case Param::Pieces:
        for (const Piece &piece : p.plan.pieces) {
          newParams.push_back(piece.type);
          newAttrs.push_back(empty);
        }
        break;
      case Param::Memory:
        newParams.push_back(ptr);
        if (triple.getArch() == llvm::Triple::x86_64)
          newAttrs.push_back(
              memoryAttrs(LLVM::LLVMDialect::getByValAttrName(), p.type,
                          std::max<uint64_t>(p.layout.align, 8)));
        else
          newAttrs.push_back(empty);
        break;
      }
    }
    Type newResult = result;
    if (ret.kind == Param::Memory) {
      newResult = LLVM::LLVMVoidType::get(ctx);
    } else if (ret.kind == Param::Pieces) {
      llvm::SmallVector<Type, 2> pieces;
      for (const Piece &piece : ret.plan.pieces)
        pieces.push_back(piece.type);
      newResult = pieces.size() == 1
                      ? pieces.front()
                      : LLVM::LLVMStructType::getLiteral(ctx, pieces);
    }
    func.setFunctionTypeAttr(TypeAttr::get(
        LLVM::LLVMFunctionType::get(newResult, newParams, type.isVarArg())));
    func.setArgAttrsAttr(ArrayAttr::get(ctx, newAttrs));
    if (ret.kind != Param::Same)
      func.setResAttrsAttr(nullptr);
    if (!func.isExternal())
      rewriteBody(func, ret, params);

    // Each call.
    for (LLVM::CallOp call : calls) {
      OpBuilder b(call);
      Location loc = call.getLoc();
      llvm::SmallVector<Value> args;
      Value sret;
      if (ret.kind == Param::Memory) {
        sret = slot(call, ret.layout.size,
                    std::max<uint64_t>(ret.layout.align, 8));
        args.push_back(sret);
      }
      auto operands = call.getArgOperands();
      for (auto [i, arg] : llvm::enumerate(operands)) {
        if (i >= params.size()) {
          if (isa<LLVM::LLVMStructType>(arg.getType()))
            return call.emitError("this compiler cannot pass a struct as a "
                                  "variadic argument of a C function");
          args.push_back(arg);
          continue;
        }
        const Param &p = params[i];
        if (p.kind == Param::Same) {
          args.push_back(arg);
          continue;
        }
        uint64_t align = std::max<uint64_t>(p.layout.align, 8);
        Value copy = slot(call, llvm::alignTo(p.layout.size, 8), align);
        LLVM::StoreOp::create(b, loc, arg, copy, align);
        if (p.kind == Param::Memory) {
          args.push_back(copy);
          continue;
        }
        for (const Piece &piece : p.plan.pieces)
          args.push_back(LLVM::LoadOp::create(b, loc, piece.type,
                                              at(b, loc, copy, piece.offset)));
      }
      auto newCall = LLVM::CallOp::create(b, loc, func, args);
      if (ret.kind == Param::Memory) {
        b.setInsertionPointAfter(newCall);
        call.getResult().replaceAllUsesWith(
            LLVM::LoadOp::create(b, loc, result, sret, ret.layout.align));
      } else if (ret.kind == Param::Pieces) {
        b.setInsertionPointAfter(newCall);
        uint64_t align = std::max<uint64_t>(ret.layout.align, 8);
        Value back = slot(call, llvm::alignTo(ret.layout.size, 8), align);
        if (ret.plan.pieces.size() == 1) {
          LLVM::StoreOp::create(b, loc, newCall.getResult(), back, align);
        } else {
          for (auto [i, piece] : llvm::enumerate(ret.plan.pieces)) {
            Value part = LLVM::ExtractValueOp::create(
                b, loc, newCall.getResult(),
                llvm::ArrayRef<int64_t>{static_cast<int64_t>(i)});
            LLVM::StoreOp::create(b, loc, part, at(b, loc, back, piece.offset));
          }
        }
        call.getResult().replaceAllUsesWith(
            LLVM::LoadOp::create(b, loc, result, back, align));
      } else if (call.getNumResults()) {
        call.getResult().replaceAllUsesWith(newCall.getResult());
      }
      call.erase();
    }
    return success();
  }

  // Removes the marks that widen a narrow number, as the comment at the top of
  // this file says.
  static void dropWidening(LLVM::LLVMFuncOp func) {
    for (llvm::StringRef mark : {LLVM::LLVMDialect::getZExtAttrName(),
                                 LLVM::LLVMDialect::getSExtAttrName()}) {
      for (unsigned i = 0, e = func.getNumArguments(); i < e; ++i)
        func.removeArgAttr(i, mark);
      for (unsigned i = 0, e = func.getNumResults(); i < e; ++i)
        func.removeResultAttr(i, mark);
    }
  }

  // Marks each 32-bit integer parameter and result `llvm.signext`, as the
  // comment at the top of this file says for riscv64.
  static void signExtend32(LLVM::LLVMFuncOp func) {
    llvm::StringRef sext = LLVM::LLVMDialect::getSExtAttrName();
    llvm::StringRef zext = LLVM::LLVMDialect::getZExtAttrName();
    UnitAttr unit = UnitAttr::get(func.getContext());
    LLVM::LLVMFunctionType type = func.getFunctionType();
    for (auto [i, t] : llvm::enumerate(type.getParams())) {
      if (!t.isInteger(32))
        continue;
      assert(!func.getArgAttr(i, zext) && "a 32-bit number has no zeroext");
      func.setArgAttr(i, sext, unit);
    }
    if (type.getReturnType().isInteger(32)) {
      assert(!func.getResultAttr(0, zext) && "a 32-bit number has no zeroext");
      func.setResultAttr(0, sext, unit);
    }
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    auto named = module->getAttrOfType<StringAttr>(
        LLVM::LLVMDialect::getTargetTripleAttrName());
    triple = llvm::Triple(named ? named.str() : llvm::sys::getProcessTriple());
    if (triple.getArch() == llvm::Triple::wasm32) {
      SymbolTable symbols(module);
      auto functions = vx::allocatorTypes(&getContext());
      functions.push_back({"write", vx::writeType(&getContext())});
      for (auto [name, type] : functions)
        if (name != "free" &&
            failed(adaptWasmSizes(module, symbols, name, type)))
          return signalPassFailure();
    }
    if (triple.getArch() == llvm::Triple::aarch64 && !triple.isOSDarwin())
      for (auto func : module.getOps<LLVM::LLVMFuncOp>())
        dropWidening(func);
    llvm::StringMap<llvm::SmallVector<LLVM::CallOp>> callsTo;
    module.walk([&](LLVM::CallOp call) {
      if (auto callee = call.getCallee())
        callsTo[*callee].push_back(call);
    });
    for (auto func :
         llvm::make_early_inc_range(module.getOps<LLVM::LLVMFuncOp>())) {
      if (!func->removeAttr("vx.c_abi"))
        continue;
      if (triple.isRISCV64())
        signExtend32(func);
      if (failed(rewrite(func, callsTo.lookup(func.getSymName()))))
        return signalPassFailure();
    }
  }
};

} // namespace

namespace mlir {
namespace vx {
std::unique_ptr<Pass> createCAbiPass() { return std::make_unique<CAbiPass>(); }
} // namespace vx
} // namespace mlir
