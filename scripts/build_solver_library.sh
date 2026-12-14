#!/bin/bash
# Builds libvx_solver, the library that vxc loads to answer SMT queries with std::algo::smt, and
# puts it beside the vxc that it gets. vxc uses it unless VX_SOLVER is `z3`.
#
# Usage: scripts/build_solver_library.sh <vxc> [-O0|-O1|-O2]
#
# Source config.local first: the script needs clang. The default level is -O2, and the build takes
# about a minute at that level.
#
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -euo pipefail

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    echo "usage: $0 <vxc> [-O0|-O1|-O2]" >&2
    exit 2
fi
vxc=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
level=${2:--O2}
root=$(cd "$(dirname "$0")/.." && pwd)
dir=$(dirname "$vxc")
case "$(uname)" in
    Darwin) suffix=dylib; here='@loader_path'; name="-Wl,-install_name,@rpath/libvx_solver.dylib" ;;
    *) suffix=so; here='$ORIGIN'; name="-Wl,-soname,libvx_solver.so" ;;
esac
runtime="$dir/libvx_std_core.$suffix"
if [ ! -f "$runtime" ]; then
    echo "error: $runtime is missing. Build it with cargo build." >&2
    exit 1
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# vxc reads the standard library of the checkout it runs in.
if ! (cd "$root" && "$vxc" "$level" runtime/vx_solver.vx --action emit-obj -o "$work/vx_solver.o") \
    > "$work/compile.log" 2>&1; then
    cat "$work/compile.log" >&2
    echo "error: vxc could not compile runtime/vx_solver.vx" >&2
    exit 1
fi
# The library needs only libvx_std_core and libc. It finds libvx_std_core in its own folder, as in
# an installed toolchain, or in the folder of the vxc that built it. On Linux, libvx_std_core has no
# SONAME, so a link by its path records that path, and the loader does not search the rpath for a
# path. A link with -l records the file name.
if [ "$suffix" = so ]; then
    std_core=(-L"$dir" -lvx_std_core)
else
    std_core=("$runtime")
fi
clang -shared -fPIC "$name" "$work/vx_solver.o" -o "$work/libvx_solver.$suffix" \
    -Wl,-rpath,"$here" -Wl,-rpath,"$dir" "${std_core[@]}"
mv "$work/libvx_solver.$suffix" "$dir/libvx_solver.$suffix"
echo "built $dir/libvx_solver.$suffix ($level)"
