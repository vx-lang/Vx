//! A generator of random valid Vx programs, and oracles that run `vxc` on them.
//!
//! The design is in `docs/discussions/program_generator_how.md`.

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
