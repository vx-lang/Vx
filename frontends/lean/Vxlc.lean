--===- Vxlc.lean - Vx Lean frontend ----------------------------*- Lean -*-===--
--
-- Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
-- See LICENSE for license information.
-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
--
--===----------------------------------------------------------------------===--
import Vxlc.IR.VxAST
import Vxlc.Emit.PrintVx
import Vxlc.Build
import Vxlc.Cli
import Vxlc.Fixtures
import Vxlc.SyntaxSamples
import Vxlc.Translate.Program
import Vxlc.Specialize.Infer
