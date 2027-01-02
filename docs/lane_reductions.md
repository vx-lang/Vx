# Lane reductions

A lane reduction combines the elements of a tensor over the lanes of a block or a subgroup,
and gives every lane the result (#260).

<!-- vx-doctest: skip (needs a GPU topology) -->

```vx
for row in 0..rows across blocks {
  let mut part = unsafe { Tensor<f32, [1024], Memory::SMEM>::uninit() };
  for t in 0..1024 across lanes {
    part[t] = x[row][t] * x[row][t];
  }
  let ss = lanes::sum(&part, 1024);
  for t in 0..1024 across lanes {
    y[row][t] = x[row][t] / ss.sqrt();
  }
}
```

## The routines

| Routine | Result |
|---|---|
| `lanes::sum(&t, n)` | the sum, in the order below |
| `lanes::max(&t, n)` | the larger value, in the order below |
| `lanes::sum_unordered(&t, n)` | the sum, in an order that the compiler chooses |
| `lanes::max_unordered(&t, n)` | the larger value, in an order that the compiler chooses |
| `lanes::argmax(&values, &indices, n)` | the index of the larger value, in the order below |
| `lanes::argmax_unordered(&values, &indices, n)` | the index of the larger value, in an order that the compiler chooses |

- `t` is a rank-1 tensor of `f32` with a size `N` that is a number, in any memory. `&rows[w]`,
  one row of a rank-2 tensor, is one too.
- For the argmax, `indices` is a rank-1 tensor of `i32` with the size of `values`. A pair with
  an index below 0 is empty: it never wins. The result is an `i32`, and -1 when no pair is
  full.
- `n` is an `i32`. The routine combines `t[0]` to `t[n - 1]`. An `n` above `N` counts as `N`,
  and one below 0 counts as 0.
- Every lane gets the same bits. So the result is uniform: it can be the condition of an `if`
  around a lane loop.
- `lanes::` is a reserved prefix, as `raw::` is. The compiler types and lowers the calls.

## Where a call can be

A call is the whole value of a `let` in the code of a level: the code of a body of
`across blocks` or `across subgroups`, outside its lane loops. That is where a lane loop can be,
and every lane must get to the call, as to a lane loop (L5, L8, L10). E6032 refuses a call in
any other place. As in a lane loop, the arguments may not read a value that only lane 0 has.

- In the code of a block, `N` is at most 1024. To launch, the lanes of the block are a multiple
  of 32, and at least `N`.
- In the code of a subgroup, `N` is at most 32, and a subgroup has 32 lanes.

The routine is a function of `t` and `n` alone, so a program still means the same without each
`across`.

## The order

`a ⊕ b` is `a + b` for a sum, and `if b > a { b } else { a }` for the larger value. So a NaN in
`b` is dropped. For the argmax, `a ⊕ b` is `b` when `b` is full, and `a` is empty, or `b` has the
larger value, or the same value and a lower index. Otherwise it is `a`.

1. `v[i]` is `t[i]` for `i < n`. Past `n`, it is the pad: `0.0` for a sum, `t[0]` for the
   larger value, or negative infinity when `n` is 0, and an empty pair for the argmax.
1. **A group of 32:** for each offset in 16, 8, 4, 2, 1, `a[i] = a[i] ⊕ a[i + offset]` for each
   `i` below the offset. The result is `a[0]`. On NVIDIA this is `shfl.sync.down`. A sum uses
   `shfl.sync.bfly`: each lane adds the same two values as lane 0, only maybe in the other
   order, and `a + b` has the bits of `b + a` there.
1. **In the code of a subgroup**, the result is the group over `v[0..32]`.
1. **In the code of a block**, `p[w]` is the group over `v[32w..32w + 32]`, for each `w` below
   `W = (n + 31) / 32`. The result is the group over `q`, where `q[i]` is `p[i]` for `i < W`,
   and otherwise `0.0` for a sum, `p[0]` for the larger value, and an empty pair for the
   argmax. A block always takes both steps.

This is the order of the hand-written CUDA kernels of glm-vx, so their results stay the same to
the last bit. The argmax is the router's. The unordered routines may give a sum that differs in
the last bits. On the Apple GPU, `lanes::sum_unordered` and `lanes::max_unordered` use `simd_sum`
and `simd_max`. On other GPUs they use the same tree, and on the CPU they combine from left to
right.

## Lowering

The code generators emit `vx.lane_reduce`, or `vx.lane_argmax` for the argmax. Each copy of a
kernel expands it, and the argmax shuffles a value and an index at each step:

- **GPU, block:** a load for each lane, 5 shuffles, the result of each warp in 32 elements of
  `.shared` memory, a barrier, 5 more shuffles, a broadcast from lane 0, and a barrier, so that a
  loop can use the scratch again. A sum needs no broadcast.
- **GPU, subgroup:** 5 shuffles and a broadcast, with no barrier. A sum needs no broadcast. A
  reduction whose result no code uses emits nothing.
- **Apple GPU, unordered:** `lanes::sum_unordered` is one `simd_sum`, and `lanes::max_unordered` is
  one `simd_max`, in place of each 5 shuffles and their broadcast. A block keeps its shared memory
  and its two barriers.
- **A tensor in registers:** a lane loop from 0 over all the lanes of its level can write
  `part[t]`, or `part[w][t]` in the code of subgroup `w`. Then only lane `t` writes that element.
  When only lane reductions read `part`, the GPU kernel keeps each lane's element in a register,
  and `part` takes no memory. A subgroup can also have several rows, `part[w][c][t]` for a number
  `c`, and each row gets its own register. A row whose `c` is not a number keeps `part`. The larger value in the code of a block also needs a count that is
  a multiple of 32, because its pad is the element of lane 0.
- **A tile whose elements belong to lanes:** every access to `t` is `t[w][..][l]` in the code of
  subgroup `w`, or `t[..][l]` in the code of a block or of a subgroup loop with one subgroup.
  `l` is the index of a lane loop from 0 over all the lanes of its level, and the subgroup loop
  gives each subgroup one pass at most. Then each element belongs to one lane, and the GPU kernel
  keeps the lane's elements in registers through all its lane loops. A lane reduction of a row
  `t[w][c]` in the code of the subgroup reads the registers. The last dimension of `t` is the
  lanes of the loop, and a lane keeps at most 128 elements. The `for` loops whose variables index
  such an element are unrolled, so each index is a number. Flash decoding keeps its query, its
  output sums and the running maximum and sum of its scores this way.
- **CPU:** loops that compute the same tree. The CPU copy of a kernel and
  `-fauto-schedule-levels` use them. So does the AST code generator (`--legacy-codegen`) for a
  kernel with code after its nest of blocks, which it still runs on one lane.

## Sorts

`lanes::sort(&mut t, n)` sorts `t[0]` to `t[n - 1]` from the smallest value up, and
`lanes::sort_descending(&mut t, n)` from the largest value down. The other elements of `t` do not
change. A sort gives no value, so a call is a statement of its own, in the places that a lane
reduction can be.

- `t` is a rank-1 tensor of `i64`, with a size `N` that is a power of two. To sort other values,
  put each value in the high bits of an `i64` key, and its index in the low bits.
- `n` is an `i32`, with the limits of a lane reduction.
- In the code of a block, the lanes of the block are a power of two and at least 32. In the code
  of a subgroup, a subgroup has 32 lanes. Each lane holds at most 8 elements, so `N` is at most
  8 times the lanes.

A sort of integers has one result, so every copy of a kernel gives the same bits. Each copy uses
a bitonic sorting network. On the GPU, each lane holds its elements in registers. A step of the
network with a distance below 32 uses `shfl.sync.bfly`, and a step with a distance of at least
the lanes stays in the registers of a lane. Only the steps between them use shared memory and
barriers: 20 of the 66 steps for 2048 elements on 1024 lanes. The CPU runs the same network in
loops.

## Matmuls of tiles

In the code of a subgroup, outside its lane loops, a matmul of tiles is a statement that every
lane of the subgroup computes together:

```rust
acc[w] = acc[w] + (sa[w] as f32) @ (sb[w] as f32);
last[w] = (sa[w] as f32) @ (sb[w] as f32);
```

- The place on the left is an `f32` matrix, such as the row `acc[w]` of a tile in shared memory.
  With `+`, the same place is the first operand of the sum.
- Each operand of `@` is a matrix of `f32`, or `t as f32` for a matrix `t` of `bf16` or `f16`. A
  product of two `bf16` or two `f16` values is exact in `f32`.
- Every lane of the subgroup must get to the statement, as to a lane loop. A subgroup has 32
  lanes. E6032 refuses a matmul in any other place of a region with `across` loops that launches.

The meaning: each element gets the sum of its products from 0, in the order of `k`. With `+`, the
old value is then added to the sum. The CPU copy of a kernel computes it in this order, in loops, with
both code generators. A subgroup barrier follows the matmul on the GPU.

On an NVIDIA GPU of `sm_80` or later, a matmul goes to the tensor cores when all of these are true:

- Both tiles are `bf16`, or both are `f16`.
- The result has a multiple of 16 rows and a multiple of 8 columns.
- `k` is a multiple of 16.

Each 16 x 8 piece of the result is then a chain of `mma.sync.m16n8k16`, one for each 16 values of
`k`. The tile elements go to the tensor core as they are: the `as f32` makes no copy. The tensor
core adds the products in an order of its own, so a result can differ from the CPU copy in its
last bits. With small integer inputs, each sum is exact and the two results are equal.

The accumulator can stay in the registers of the lanes, with no tile in shared memory. This
happens when each other use of the tile is a `lanes::fill` of `acc[w]`, a `lanes::scale_rows` of
it, or a `lanes::copy` out of it, and `w` is the index of a subgroup loop that gives each subgroup
one pass at most. Then each lane holds the same elements of `acc[w]` in each of them. A fill gives
the value that the registers start at. A scale multiplies each register by the scale of its row,
which flash attention needs between two matmuls. A copy stores the registers straight to its
tensor:

<!-- vx-doctest: skip (needs a GPU topology) -->

```vx
for w in 0..4 across subgroups {
  lanes::fill(&mut acc[w], 0.0);
}
for kt in 0..k / 32 {
  // copies of the tiles of A and B
  for w in 0..4 across subgroups {
    acc[w] = acc[w] + (sa[w] as f32) @ (sb as f32);
  }
}
for w in 0..4 across subgroups {
  lanes::copy(c, &acc[w], [bm * 128 + w * 32, bn * 128]);
}
```

On the Apple GPU, a matmul uses the simdgroup matrices of Metal when all of these are true:

- The result is `f32`, and each tile is `f32` or `f16`.
- Each size is a multiple of 8, and the elements of each row are next to each other.
- The result is in shared memory or in `Memory::REG`.
- Each input is in shared memory. In the code of a subgroup, an input can also be in device memory.

Each 8 x 8 piece of the result is then a `simdgroup_float8x8`. With `+`, it starts from the old
value, and otherwise from 0. Each 8 values of `k` add one `simdgroup_multiply_accumulate` to it.
The GPU adds the products in an order of its own, so a result can differ from the CPU copy in its
last bits, as on the tensor cores.

The accumulator can stay in the simdgroup matrices of the subgroups, with no tile in shared memory,
as on an NVIDIA GPU. This happens when `w` is the index of a subgroup loop that gives each subgroup
one pass at most, and each other use of the tile is one of these:

- a `lanes::fill` of `acc[w]`
- a `lanes::scale_rows` of `acc[w]`
- a `lanes::copy` out of `acc[w]` to an `f32` tensor of 2 dimensions
- another matmul that adds to `acc[w]`

The matmul then neither loads nor stores the matrices. The copy stores each 8 x 8 piece that is
inside the tensor with one `simdgroup_store`. For a piece that goes past the end of the tensor, each
lane stores its elements that are inside.

Each other matmul uses the lanes of the subgroup: they share the elements of the result, and each
lane computes its elements in the order above.

### Matmuls of tiles with block scales

```rust
lanes::matmul_scaled(&mut acc[w], &a[w], &sa[w], &b[w], &sb[w]);
```

This is a matmul of block-scaled `f4e2m1` tiles. In NVFP4, each 16 values along `k` share one
`f8e4m3` scale in `sa` or `sb`. In MXFP4, each 32 values share one `f8e8m0` scale, a power of two.
`sa` and `sb` have the same type.

- With `acc` of [M, N] and `a` of [M, K], `b` is [K, N], `sa` is [M, K / B] and `sb` is
  [K / B, N]. The block size B divides K. The five tensors are in shared memory, and their sizes
  are numbers.
- Each element of `acc` gets the sum over `k` of `a[i][k] * sa[i][k / B] * b[k][j] * sb[k / B][j]`,
  from 0 and in the order of `k`. Then the matmul adds the old value of the element. Each term is
  exact in `f32`.
- An `f8e4m3` scale counts without its sign bit, because the tensor core reads an NVFP4 scale as
  unsigned.
- NVFP4 also has one `f32` scale for each tensor. The program multiplies `acc` by it after the
  matmul.
- The call must be in the code of a block or of a subgroup, outside its lane loops. The lanes of
  the block or the subgroup share the elements of `acc`, and then they wait for each other.

On `sm_120a`, `sm_121a` and their families, the matmul goes to the tensor cores when all of these
are true:

- The result has a multiple of 16 rows and a multiple of 8 columns, and `k` is a multiple of 64.
- The scales are `f8e4m3` for 16 values (NVFP4), or `f8e8m0` for 16 or 32 values (MXFP4).

Each 16 x 8 piece of the result is then a chain of block-scaled `mma.sync.m16n8k64`, one for each
64 values of `k`. The tensor core adds the products in an order of its own, so the last bits of a
sum can differ from the loops on the CPU. Other chips use the lanes of the subgroup.

On `sm_100a` (the B200), `sm_103a` and `sm_110a`, a matmul in the code of a block of 128 lanes can
use `tcgen05.mma` when all of these are true:

- `acc` has 128 rows, and a multiple of 8 columns up to 256. `k` is a multiple of 64.
- The scales are `f8e4m3` for 16 values, or `f8e8m0` for 16 or 32 values.
- The environment variable `VX_TCGEN05` is `1` when the program compiles.

This path is off by default until a B200 runs it
([#3645](https://github.com/vx-lang/Vx/issues/3645)). The lanes copy the tiles into shared memory
in the layout that the tensor core reads, and the sums go through tensor memory.

## Copies

`lanes::copy_async(&mut tile, &x, [i, j])` starts a copy of the tile of `x` that starts at
`[i, j]` into `tile`, and gives a token. `t.wait()` takes the token and waits until the copy
ends. Between the two, the lanes can work on another tile, so the next copy runs while the lanes
use the last one:

<!-- vx-doctest: skip (needs a GPU topology) -->

```vx
let mut tiles = unsafe { Tensor<f32, [2, 64, 64], Memory::SMEM>::uninit() };
for k in 0..steps / 2 {
  let even = lanes::copy_async(&mut tiles[0], x, [0, k * 128]);
  let odd = lanes::copy_async(&mut tiles[1], x, [0, k * 128 + 64]);
  even.wait();
  // The lanes read tiles[0] here, while the copy into tiles[1] goes on.
  odd.wait();
  // The lanes read tiles[1] here.
}
```

- `tile` is a tensor in shared memory with a size that is a number, such as a row of a rank-3
  tensor. Its elements have 2, 4 or 8 bytes. `x` has the same element type and the same number of
  dimensions. The place is a list of integers, one for each dimension.

- An element of the tile past the end of `x`, or before its start, is zero.

- The token holds `tile` as `&mut` until its wait, so the lanes cannot read the tile before the
  copy ends. Two tokens can hold two different rows of one tensor.

- A token must be waited (E6036).

- The copy is the whole value of a `let`, or of an assignment to a token variable, and the wait
  a statement of its own, in the code of a loop of blocks or subgroups. A token variable gets a
  new copy only after the wait of its old one, or the old copy has no wait (E6036). So a pipeline
  can start the next copy before it waits for this one:

  ````vx
  let mut even = lanes::copy_async(&mut tiles[0], x, [0, 0]);
  for k in 0..steps / 2 {
    let odd = lanes::copy_async(&mut tiles[1], x, [0, 128 * k + 64]);
    even.wait();
    // The lanes read tiles[0] here, while tiles[1] fills.
    even = lanes::copy_async(&mut tiles[0], x, [0, 128 * k + 128]);
    odd.wait();
    // The lanes read tiles[1] here, while tiles[0] fills.
  }
  even.wait();
  ``` In the code of a subgroup, the lanes of the subgroup copy the
  tile, and the tile is usually the row of the subgroup, such as `&mut tiles[w]`.

  ````

On the GPU, each lane starts a `cp.async` for its elements of the tile, and the copies of one
call are one group. A copy goes 16 bytes at a time when the last dimension of the tile is a
multiple of 16 bytes, and the rows of `x`, the start of `x` and the place of the tile let each 16
bytes start at a multiple of 16. The kernel checks that when the copy starts, and otherwise copies
one element at a time.

On a GPU with TMA and PTX ISA 8.3 (`sm_90a`, and `sm_100` on), the host makes a tensor map of
`x` before the launch, and thread 0 copies the whole tile with one `cp.async.bulk.tensor`. TMA
writes zeros for the part of the tile outside `x`. The copy waits on an mbarrier, one of a ring of
8\. The kernel uses `cp.async` when the host gives no map, or when the tile does not start at a
multiple of 128 bytes. The host gives no map when there is no GPU, or when `x` does not fit the
rules of TMA:

- `x` comes from outside the `spawn` region, and starts at a multiple of 16 bytes.
- Its rows are multiples of 16 bytes, and its last dimension has a stride of 1.
- The tile has at most 5 dimensions of at most 256 elements, and its last dimension is a multiple
  of 16 bytes.

A kernel with a copy in the code of a subgroup, and a kernel that `--emit-ptx` writes, use
`cp.async` only. The token is the number of groups that the lane started before it. The wait
lets the groups that started after the token go on (`cp.async.wait_group`), and then every lane
of the block or the subgroup waits. The CPU copies the tile at the call, and the wait does
nothing.

`lanes::copy_rows_async(&mut tile, &x, &ids, [first, col])` is a `copy_async` whose rows a list of
ids chooses: row `r` of `tile` gets row `ids[first + r]` of `x`, from column `col`. `tile` and `x`
have 2 dimensions, and `ids` is a tensor of `i32` with 1 dimension, in any memory. A row whose id is
below 0 or not below the number of rows of `x`, or whose place `first + r` is past the end of
`ids`, is zeros, and so is a column past the end of `x`. Its token, its wait and the rules of both
are those of `copy_async`. On the GPU, each lane reads the id of each of its slots of the tile, and
starts a `cp.async` from that row, 16 bytes at a time when the addresses allow it. It never uses
TMA, because TMA on `sm_90` has no gather. The CPU copies the rows at the call.

`lanes::copy(&mut dst, &src, [i, j])` ends before it returns, and gives no token. When `src` is a
tile in `Memory::REG`, the copy goes out of it into the part of `dst` at `[i, j]`, and `dst` can be
in shared memory or in device memory. For any other `src`, when `dst` is a tile in shared memory,
the copy goes into `dst`, as `copy_async` and `.wait()` do. Otherwise `src` is the tile, and the
copy goes into the part of `dst` at `[i, j]`. An element past the end of `dst` is not written. On
the Apple GPU, a tile kept in simdgroup matrices stores each full 8 x 8 piece with `simdgroup_store`
and writes edge elements from each lane's `thread_elements()`. Other copies move elements `lane`,
`lane + lanes`, and so on with plain loads and stores. Every copy ends with a barrier for the block
or the subgroup. The proof that the passes of an `across` loop write apart sees the copy as a write
of each element of that part.

`lanes::fill(&mut tile, v)` sets each element of a tile in shared memory to `v`, which has the
element type of the tile. Each lane sets the elements `lane`, `lane + lanes`, and so on, and then
every lane of the block or the subgroup waits.

`lanes::scale_rows(&mut tile, &scale)` multiplies each element of row `i` of `tile` by `scale[i]`.
`tile` is an `f32` matrix in shared memory or `Memory::REG`, and `scale` is an `f32` tile in
shared memory with one element for each row. On the Apple GPU, an accumulator kept in simdgroup
matrices scales each lane's `thread_elements()` directly, and on NVIDIA tensor cores it scales each
lane's `mma.sync` fragments in registers. Otherwise each lane scales elements `lane`,
`lane + lanes`, and so on. Every path ends with a barrier for the block or the subgroup.

`lanes::prefetch(&x, [i, j], [rows, cols])` asks for a part of `x` to come into the L2 cache, and
reads no value. The part stops at the ends of `x`, and each row of it, along the last dimension,
is one range of bytes. On `sm_90` and later, lane `l` starts one `cp.async.bulk.prefetch.L2` for
each of the rows `l`, `l + lanes`, and so on, with the range rounded out to 16 bytes. On an older
NVIDIA chip, the lanes share the 128-byte lines of the rows, with one `prefetch.L2` for each. Other
targets, and a kernel on one lane, drop it. A kernel that waits for the kernel before it
(`VX_GPU_PDL=1`) keeps a prefetch above the wait.

## Not yet

- `f64` and the integer types.
