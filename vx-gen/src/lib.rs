//! A generator of random valid Vx programs, and oracles that run `vxc` on them.
//!
//! The design is in `docs/discussions/vx_gen_fuzzer.md`.
//!
//! CI runs the other fuzzer, `scripts/tools/differential_fuzz/`, which checks the code
//! generators. It compares each program on both code generators and with a Rust twin, and it
//! counts leaks. vx-gen checks the checker. It finds a valid program that vxc refuses, a
//! mistake that vxc accepts, and a variant that vxc refuses. Its check of the code generators
//! only compares the flat code generator with the AST code generator.

pub mod choices;
pub mod features;
pub mod gen;
pub mod ir;
pub mod mistakes;
pub mod oracle;
pub mod print;
pub mod reduce;
pub mod runner;
pub mod shape;
pub mod shrink;
pub mod validate;
pub mod variants;
