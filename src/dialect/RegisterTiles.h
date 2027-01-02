#ifndef VX_REGISTER_TILES_H
#define VX_REGISTER_TILES_H

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "llvm/ADT/STLExtras.h"

namespace mlir {
namespace vx {

/// The attribute that marks a lane matmul, fill, scale or copy whose
/// accumulator stays in the simdgroup matrices of the Apple GPU. Its value
/// numbers the tile, so that the Metal printer gives each tile its own
/// matrices.
constexpr llvm::StringLiteral simdgroupRegistersAttr = "simdgroup_registers";

/// The operand of a `simdgroup_registers` op that is the accumulator: the
/// source of a `vx.lane_copy`, and the first operand of the others.
inline unsigned accumulatorOperand(Operation *op) {
  return op->getName().getStringRef() == "vx.lane_copy" ? 1 : 0;
}

/// Whether `op` is a `simdgroup_registers` op, and its accumulator is the only
/// operand for which `isTile` holds. Another operand, such as the destination
/// of a copy, needs its tile in memory.
inline bool usesTileInRegisters(Operation *op,
                                llvm::function_ref<bool(Value)> isTile) {
  return op->hasAttr(simdgroupRegistersAttr) &&
         llvm::all_of(llvm::enumerate(op->getOperands()), [&](auto it) {
           return isTile(it.value()) == (it.index() == accumulatorOperand(op));
         });
}

/// The memref that `v` views, through same-element views, casts and strided
/// metadata. Stops at `memref.view`, whose source is a byte pool with a
/// different element type.
inline Value stripMemrefViews(Value v) {
  while (Operation *def = v.getDefiningOp()) {
    if (!isa<memref::ExtractStridedMetadataOp, memref::CastOp,
             memref::MemorySpaceCastOp, memref::ReinterpretCastOp,
             memref::SubViewOp>(def))
      break;
    v = def->getOperand(0);
  }
  return v;
}

} // namespace vx
} // namespace mlir

#endif // VX_REGISTER_TILES_H
