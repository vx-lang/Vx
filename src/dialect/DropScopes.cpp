// The calls around a `drop` that no code in it can see.
//
// The code generators put `vx_cancel_off` before each call of a `Drop` impl's
// `drop`, and `vx_cancel_on` after it. Between them, cancellation is off and
// the drop's deadline holds (F6 and F6a in
// docs/discussions/waiting_tasks_channels_and_task_errors.md). Only the runtime
// reads that state: in a wait, `cancelled()`, `within`, a `tasks` block, a
// task and the failure of a task. So when no call between the two can reach a
// function of the runtime, the two calls change nothing, and this pass removes
// them. The `drop` of a `Vec`, a `String` or a `BigInt` only frees memory, and
// the two calls took more time than such a `drop`.
//
// A function can reach the runtime when its body calls a function that has no
// body in the module, through a function value, or has an op that this pass
// does not know. The functions that only allocate or free memory are the
// exception. A function that calls such a function can reach the runtime too.
// The pass reads the whole module and only changes the code that the compiler
// generates, as the analysis of W3 in the same document does.

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"

#include <optional>

using namespace mlir;

namespace {

bool isScopeCall(StringRef name) {
  return name == "vx_cancel_off" || name == "vx_cancel_on";
}

// The functions with no body in the module that only allocate or free memory:
// the C functions that `convert-vx-to-standard` calls for a heap block, and the
// runtime's `vx_string_drop`, which frees the memory of a `String`.
bool isMemoryFunction(StringRef name) {
  return name == "malloc" || name == "calloc" || name == "realloc" ||
         name == "aligned_alloc" || name == "free" || name == "vx_string_drop";
}

// The dialects whose ops, other than calls and inline assembly, compute in the
// function and call no other code.
bool isLocalDialect(StringRef name) {
  return name == "arith" || name == "math" || name == "memref" ||
         name == "scf" || name == "cf" || name == "func" || name == "affine" ||
         name == "index" || name == "llvm" || name == "builtin" ||
         name == "ub" || name == "vector" || name == "linalg" ||
         name == "tensor" || name == "complex";
}

// The callee of a direct call. `std::nullopt` for each other op, and an empty
// name for a call through a function value.
std::optional<StringRef> calleeOf(Operation *op) {
  if (auto call = dyn_cast<func::CallOp>(op))
    return call.getCallee();
  if (auto call = dyn_cast<LLVM::CallOp>(op))
    return call.getCallee().value_or(StringRef());
  if (isa<CallOpInterface>(op))
    return StringRef();
  return std::nullopt;
}

struct RemoveUnseenDropScopesPass
    : public PassWrapper<RemoveUnseenDropScopesPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RemoveUnseenDropScopesPass)

  llvm::StringRef getArgument() const override {
    return "vx-remove-unseen-drop-scopes";
  }

  llvm::StringRef getDescription() const override {
    return "Removes vx_cancel_off and vx_cancel_on around a drop that cannot "
           "reach the runtime";
  }

  // The functions of the module that have a body.
  llvm::StringMap<Operation *> bodies;
  // The functions that can reach the runtime.
  llvm::StringSet<> reaching;

  // Whether `op` itself, without its regions, can reach the runtime. A call of
  // a function with a body counts only when that function is in `reaching`.
  bool reaches(Operation *op) const {
    if (std::optional<StringRef> callee = calleeOf(op)) {
      if (callee->empty())
        return true;
      if (bodies.count(*callee))
        return reaching.contains(*callee);
      return !isScopeCall(*callee) && !isMemoryFunction(*callee);
    }
    if (isa<LLVM::InlineAsmOp>(op))
      return true;
    return !isLocalDialect(op->getDialect() ? op->getDialect()->getNamespace()
                                            : StringRef());
  }

  // Whether `op` or an op in its regions can reach the runtime.
  bool reachesWithin(Operation *op) const {
    bool found = false;
    op->walk([&](Operation *inner) {
      if (reaches(inner)) {
        found = true;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    return found;
  }

  void findReachingFunctions(ModuleOp module) {
    for (Operation &op : module.getBody()->getOperations()) {
      if (auto func = dyn_cast<func::FuncOp>(op)) {
        if (!func.isExternal())
          bodies[func.getSymName()] = &op;
      } else if (auto func = dyn_cast<LLVM::LLVMFuncOp>(op)) {
        if (!func.isExternal())
          bodies[func.getSymName()] = &op;
      }
    }
    // The callers of each function with a body.
    llvm::StringMap<SmallVector<StringRef>> callers;
    SmallVector<StringRef> work;
    for (auto &entry : bodies) {
      StringRef name = entry.getKey();
      bool direct = false;
      entry.getValue()->walk([&](Operation *op) {
        if (op == entry.getValue())
          return;
        std::optional<StringRef> callee = calleeOf(op);
        if (callee && bodies.count(*callee))
          callers[*callee].push_back(name);
        else if (reaches(op))
          direct = true;
      });
      if (direct && reaching.insert(name).second)
        work.push_back(name);
    }
    while (!work.empty()) {
      StringRef name = work.pop_back_val();
      for (StringRef caller : callers.lookup(name))
        if (reaching.insert(caller).second)
          work.push_back(caller);
    }
  }

  static bool isCallOf(Operation &op, StringRef name) {
    std::optional<StringRef> callee = calleeOf(&op);
    return callee && *callee == name;
  }

  // The pairs of `vx_cancel_off` and `vx_cancel_on` in `block` with no op
  // between them that can reach the runtime. A pair whose calls are in two
  // blocks stays.
  void collectUnseenScopes(Block &block,
                           SmallVectorImpl<Operation *> &toErase) const {
    // The open `vx_cancel_off` calls, innermost last, each with whether an op
    // after it can reach the runtime.
    SmallVector<std::pair<Operation *, bool>> open;
    for (Operation &op : block) {
      if (isCallOf(op, "vx_cancel_off")) {
        open.push_back({&op, false});
      } else if (isCallOf(op, "vx_cancel_on")) {
        if (open.empty())
          continue;
        auto [off, seen] = open.pop_back_val();
        if (!seen) {
          toErase.push_back(off);
          toErase.push_back(&op);
        }
      } else if (!open.empty() && reachesWithin(&op)) {
        for (auto &entry : open)
          entry.second = true;
      }
    }
  }

  void runOnOperation() override {
    ModuleOp module = getOperation();
    findReachingFunctions(module);
    SmallVector<Operation *> toErase;
    for (auto &entry : bodies)
      entry.getValue()->walk(
          [&](Block *block) { collectUnseenScopes(*block, toErase); });
    for (Operation *op : toErase)
      op->erase();
  }
};

} // namespace

namespace mlir {
namespace vx {
std::unique_ptr<Pass> createRemoveUnseenDropScopesPass() {
  return std::make_unique<RemoveUnseenDropScopesPass>();
}
} // namespace vx
} // namespace mlir
