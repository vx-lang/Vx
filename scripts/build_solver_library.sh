#!/bin/bash
# Builds libvx_solver, the library that vxc loads to answer SMT queries with std::algo::smt, and
# puts it beside the vxc that it gets. vxc uses it unless VX_SOLVER is `z3`.
#
# Usage: scripts/build_solver_library.sh <vxc> [-O0|-O1|-O2]
#
# Source config.local first: the script needs clang. The default level is -O2, and the build takes
# about a minute at that level.
#
# A release ships the library, so it must run on other machines. On Linux x86-64, the script builds
# it for the CPU x86-64-v3 (AVX2), not for every instruction of this machine. VX_SOLVER_CPU names
# another CPU, and VX_SOLVER_CPU=native builds for this machine. On any other system, the script
# builds for this machine.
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

case "$(uname)/$(uname -m)" in
    Linux/x86_64) cpu=${VX_SOLVER_CPU:-x86-64-v3} ;;
    *) cpu=${VX_SOLVER_CPU:-native} ;;
esac

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# vxc builds for the CPU that the `isa:` of a host file names. The triple of a host file is a Linux
# one, so on macOS the script can build only for this machine.
host=()
if [ "$cpu" != native ]; then
    if [ "$(uname)" != Linux ]; then
        echo "error: VX_SOLVER_CPU=$cpu works only on Linux. Use VX_SOLVER_CPU=native." >&2
        exit 1
    fi
    printf 'Topology Host {\n  arch: %s,\n  isa: %s,\n  memory: Memory::CPU_DRAM,\n  visible: [Memory::CPU_DRAM]\n}\n' \
        "$(uname -m)" "$cpu" > "$work/host.vx"
    host=(--host "$work/host.vx")
fi
# vxc reads the standard library of the checkout it runs in.
if ! (cd "$root" && "$vxc" "$level" runtime/vx_solver.vx ${host[@]+"${host[@]}"} --action emit-obj \
    -o "$work/vx_solver.o") > "$work/compile.log" 2>&1; then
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
echo "built $dir/libvx_solver.$suffix ($level, CPU $cpu)"
