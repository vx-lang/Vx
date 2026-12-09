#include "VxDialect.h"
#include "mlir/CAPI/IR.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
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
