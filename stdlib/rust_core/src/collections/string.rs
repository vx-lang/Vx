//===- string.rs - Vx Compiler ---------------------------------*- Rust -*-===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The helpers that `std::string` calls to check UTF-8 and to parse floats. A Vx `String` holds
// its bytes in a Vx `Vec<u8>`, so nothing here allocates a string.
//
//===----------------------------------------------------------------------===//
use crate::instantiate_string_ffi;

instantiate_string_ffi!();
