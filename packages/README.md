# Vx Ecosystem Packages

This directory contains the first-party ecosystem packages for the Vx programming language.

While the core primitives (like `Tensor`, `Verified`, memory layout intrinsics) live in `stdlib/`, higher-level domain-specific code belongs here. These packages behave as standard third-party libraries, but are maintained natively in-house for the v3.0 release.

## Packages

This is the intended shape of the first-party ecosystem, not a description of what exists today.
**Four of the seven are placeholders**: the directory is there and the implementation is not. Do not
plan against them yet.

| Package | Intended scope | Status |
| --- | --- | --- |
| **`vx_linalg`** | Matrix decompositions, solvers, mathematical operations | Early implementation |
| **`vx_nn`** | Neural network layers (Conv2D, Linear, Transformers, activations) | Placeholder, no implementation |
| **`vx_optim`** | Optimizers (Adam, SGD, RMSProp) and learning-rate schedulers | Placeholder, no implementation |
| **`vx_vision`** | Image loading, pre-processing and augmentation | Placeholder, no implementation |
| **`vx_models`** | Reference architectures | Placeholder, no implementation |
| **[`vx_pqc`](vx_pqc/README.md)** | Post-quantum cryptography (ML-KEM, ML-DSA, SLH-DSA), with proofs that vxc checks | Early implementation: ML-KEM, X25519MLKEM768, X25519, SLH-DSA, the FN-DSA signature check, SHA-3 and SHA-2. No ML-DSA yet |
| **[`vx_crypto`](vx_crypto/README.md)** | Classical cryptography on the CPU for the Vx apps: ciphers, MACs, AEADs, hashes, key derivation, signatures and key encodings, with outside test vectors | Early implementation: ChaCha20, XChaCha20, Poly1305, ChaCha20-Poly1305, XChaCha20-Poly1305, HMAC, HKDF, PBKDF2, scrypt, BLAKE2b, BLAKE2s, BLAKE2X, Ed25519, Bech32 and Bech32m |

For a model that actually runs, see [`examples/llama.vx`](../examples/llama.vx) — a Llama 2
inference port.

## Usage

Currently, these packages can be imported by providing their include paths to the `vxc` compiler via the `-I` flag. As module resolution evolves, they will be importable directly (e.g. `import vx_nn::layers`).

## Ecosystem Guidelines

1. **Self-Contained Testing**: All tests for a specific package must reside within that package's own directory (e.g., `packages/vx_nn/tests/`). Do not place ecosystem package tests in the root `tests/` directory.
1. **Minimal Sibling Dependencies**: Packages should strive to be as standalone as possible, relying primarily on the core `stdlib/`. If a package must depend on a sibling (e.g., `vx_models` depending on `vx_nn`), it should be done thoughtfully.
1. **No Cyclic Dependencies**: Under no circumstances should two ecosystem packages depend on each other cyclically.
1. **Add dependency**: When adding a new library add a dependency graph to `docs/implementation_plans/libraries_design_deps.md`
