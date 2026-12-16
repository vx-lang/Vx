#include "VxDialect.h"
#include "mlir/CAPI/IR.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Remarks.h"
#include "mlir/Transforms/InliningUtils.h"

using namespace mlir;
using namespace mlir::vx;

// Include the auto-generated Dialect CPP.
#include "VxDialect.cpp.inc"
#include "VxOpInterfaces.cpp.inc"

// Include the auto-generated Operation CPP.
#define GET_OP_CLASSES
#include "VxOps.cpp.inc"

#define DEBUG_TYPE "vx-dialect"

// A check of two known sizes that differ always stops the program, so the
// linalg ops after it in its block never run. The check stays, and the pattern
// erases those ops. Their folds can give them operands with known sizes that
// do not match, and MLIR rejects such an op.
LogicalResult CheckSameSizeOp::canonicalize(CheckSameSizeOp op,
                                            PatternRewriter &rewriter) {
  std::optional<int64_t> first = getConstantIntValue(op.getFirst());
  std::optional<int64_t> second = getConstantIntValue(op.getSecond());
  if (!first || !second || *first == *second)
    return failure();
  SmallVector<Operation *> unreached;
  for (Operation *next = op->getNextNode(); next; next = next->getNextNode()) {
    auto linalgOp = dyn_cast<linalg::LinalgOp>(next);
    // An op on tensors has results that other ops use.
    if (linalgOp && linalgOp.hasPureBufferSemantics())
      unreached.push_back(next);
  }
  if (unreached.empty())
    return failure();
  for (Operation *unreachedOp : unreached)
    rewriter.eraseOp(unreachedOp);
  return success();
}

namespace {
// When MLIR prints a module as text, it asks each loaded dialect for a short
// name for each type. The LLVM dialect gives none for a struct, so MLIR writes
// the whole struct at each use. A struct with many fields then makes text that
// grows with the number of fields times the number of uses. This interface
// names such a struct `!vx_struct`, and MLIR writes the struct once. A struct
// with few fields keeps its full type, which is easier to read.
struct VxOpAsmInterface : public OpAsmDialectInterface {
  using OpAsmDialectInterface::OpAsmDialectInterface;

  static constexpr size_t kFewestFieldsToName = 17;

  AliasResult getAlias(Type type, raw_ostream &os) const final {
    auto structTy = dyn_cast<LLVM::LLVMStructType>(type);
    if (!structTy || structTy.isIdentified() ||
        structTy.getBody().size() < kFewestFieldsToName)
      return AliasResult::NoAlias;
    os << "vx_struct";
    return AliasResult::FinalAlias;
  }
};
} // namespace

// A function with a size check can be inlined. A function with any other `vx`
// op cannot.
struct VxInlinerInterface : public DialectInlinerInterface {
  using DialectInlinerInterface::DialectInlinerInterface;

  bool isLegalToInline(Operation *op, Region *, bool,
                       IRMapping &) const override {
    return isa<CheckSameSizeOp>(op);
  }
};

void VxDialect::initialize() {
  addInterfaces<VxInlinerInterface>();
  addOperations<
#define GET_OP_LIST
#include "VxOps.cpp.inc"
      >();
  addInterfaces<VxOpAsmInterface>();
}

extern "C" {
void registerVxDialect(MlirContext ctx) {
  mlir::MLIRContext *cppCtx = unwrap(ctx);
  cppCtx->getOrLoadDialect<VxDialect>();
}

void mlirEnableOptimizationRemarks(MlirContext ctx) {
  mlir::MLIRContext *cppCtx = unwrap(ctx);
  mlir::remark::RemarkCategories cats{/*all=*/".*"};
  std::unique_ptr<mlir::remark::RemarkEmittingPolicyAll> policy =
      std::make_unique<mlir::remark::RemarkEmittingPolicyAll>();
  (void)mlir::remark::enableOptimizationRemarks(*cppCtx, nullptr,
                                                std::move(policy), cats, true);
}
}
