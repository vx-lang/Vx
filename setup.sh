#!/usr/bin/env bash
set -e

PROJECT_DIR=$(pwd)

# The LLVM major version mlir-sys is pinned against -- `mlir-sys = "240.x"` means LLVM 24.
# Keep in sync with Cargo.toml and scripts/provision/setup_linux.sh.
LLVM_VERSION="${LLVM_VERSION:-24}"

echo "Locating LLVM installation..."
# The VERSIONED name is tried before the unsuffixed one on purpose. apt.llvm.org installs
# `llvm-config-24` and no unsuffixed `llvm-config` at all, so on Linux every branch this script
# used to have missed: no brew, no `llvm-config` on PATH, no /opt/homebrew. setup_linux.sh would
# install the pinned LLVM correctly and then tell you to run this script, which could not find it.
#
# Preferring the versioned name also picks the PINNED LLVM on a box carrying several. This machine
# had llvm-23 and llvm-24 side by side; an unsuffixed `llvm-config` pointing at 23 would have
# produced a config.local that links against the wrong major version, which surfaces much later as
# undefined MLIR C-API symbols.
# Homebrew keeps older LLVM majors in versioned formulae such as llvm@23. Ask
# for the pinned formula first, and verify the executable exists: `brew --prefix
# llvm` can print its conventional path even when the unversioned formula is not
# installed, which otherwise produces a broken config.local.
LLVM_PATH=""
# The LLVM that scripts/provision/build_llvm.sh builds in this checkout comes before any other.
OWN_LLVM="$PROJECT_DIR/toolchain/install"
if [ -x "$OWN_LLVM/bin/llvm-config" ]; then
    LLVM_PATH="$OWN_LLVM/bin"
elif command -v brew >/dev/null 2>&1; then
    for LLVM_FORMULA in "llvm@${LLVM_VERSION}" llvm; do
        LLVM_PREFIX="$(brew --prefix "$LLVM_FORMULA" 2>/dev/null || true)"
        if [ -n "$LLVM_PREFIX" ] && [ -x "$LLVM_PREFIX/bin/llvm-config" ]; then
            LLVM_PATH="$LLVM_PREFIX/bin"
            break
        fi
    done
fi

if [ -n "$LLVM_PATH" ]; then
    : # Our own LLVM or Homebrew's, found above.
elif command -v "llvm-config-${LLVM_VERSION}" >/dev/null 2>&1; then
    # --bindir, not dirname: /usr/bin/llvm-config-22 is a shim, and the directory that holds the
    # UNSUFFIXED clang++/mlir-translate is /usr/lib/llvm-24/bin. config.template puts this first on
    # PATH precisely so those unsuffixed names resolve to the pinned version.
    LLVM_PATH="$("llvm-config-${LLVM_VERSION}" --bindir)"
elif [ -d "/usr/lib/llvm-${LLVM_VERSION}/bin" ]; then
    LLVM_PATH="/usr/lib/llvm-${LLVM_VERSION}/bin"
elif command -v llvm-config >/dev/null 2>&1; then
    LLVM_PATH=$(dirname $(command -v llvm-config))
elif [ -d "/opt/homebrew/opt/llvm/bin" ]; then
    LLVM_PATH="/opt/homebrew/opt/llvm/bin"
else
    echo "Could not automatically locate LLVM ${LLVM_VERSION}."
    echo "  To build our own: ./scripts/provision/build_llvm.sh"
    echo "  Linux: ./scripts/provision/setup_linux.sh"
    echo "  macOS: Homebrew has no llvm@${LLVM_VERSION} yet; build our own instead."
    echo "Or create config.local by hand from config.template."
    exit 1
fi

# Found a path, but not necessarily the right version. This used to go unchecked, and a mismatch
# only announced itself as undefined MLIR symbols at link time.
FOUND_VERSION="$("$LLVM_PATH/llvm-config" --version 2>/dev/null | cut -d. -f1)"
if [ -n "$FOUND_VERSION" ] && [ "$FOUND_VERSION" != "$LLVM_VERSION" ]; then
    echo "WARNING: found LLVM $FOUND_VERSION at $LLVM_PATH, but mlir-sys is pinned to $LLVM_VERSION." >&2
    echo "         The build will fail to link. Set LLVM_VERSION=$FOUND_VERSION only if you also" >&2
    echo "         changed the mlir-sys pin in Cargo.toml." >&2
fi

echo "LLVM found at: $LLVM_PATH"

# z3 discharges proof obligations (src/hir/seam.rs, src/hir/prover.rs). A version change
# does not say "z3 disagreed". It shows up as a missing W1027 or an expected-failure that
# passes. Record what we found, and warn below the floor that has been seen to work with
# the suite (Ubuntu 24.04's apt z3). Not a hard fail: the build itself does not need z3,
# only the proof tests do. This is the single copy of the floor number. setup_linux.sh
# points here.
Z3_MIN_VERSION="${Z3_MIN_VERSION:-4.8.12}"
if ! command -v z3 >/dev/null 2>&1; then
    echo "WARNING: z3 not on PATH. The proof tests fail with E6024 (no SMT solver)." >&2
    echo "         Install it (apt: z3, brew: z3) and re-run." >&2
else
    Z3_VERSION_LINE="$(z3 --version 2>/dev/null || true)"
    echo "z3: $Z3_VERSION_LINE"
    Z3_FOUND="$(printf '%s\n' "$Z3_VERSION_LINE" | sed -n 's/^Z3 version \([0-9][0-9.]*\).*/\1/p')"
    if [ -z "$Z3_FOUND" ]; then
        echo "WARNING: could not parse a version from: $Z3_VERSION_LINE" >&2
        echo "         Expected a line like 'Z3 version 4.8.12'. The floor check was skipped." >&2
    else
        # Compare dotted triples numerically (4.8.12 vs 4.15.4).
        oldest="$(printf '%s\n%s\n' "$Z3_MIN_VERSION" "$Z3_FOUND" | sort -V | head -n1)"
        if [ "$oldest" != "$Z3_MIN_VERSION" ]; then
            echo "WARNING: z3 $Z3_FOUND is older than the recorded floor $Z3_MIN_VERSION." >&2
            echo "         Solver differences can look like compiler regressions. Upgrade z3," >&2
            echo "         or set Z3_MIN_VERSION=$Z3_FOUND only if you accept that floor." >&2
        fi
    fi
fi

# Homebrew's LLVM reports the extra system libraries it needs -- ask it with
# `llvm-config --system-libs` and it names things like -lzstd and -lxml2. Those libraries live in
# Homebrew's own lib directory, and macOS does not look there by default. Any crate that hands
# those flags to the linker then fails with "ld: library 'zstd' not found".
#
# Which libraries get named depends on how that particular LLVM was built, so this breaks on one
# machine and not the next. One build of a major version may name none, another three. A developer
# on the first version sees nothing wrong, and CI on the second cannot link at all.
#
# Putting the directory on LIBRARY_PATH is enough to fix it, and it costs nothing when the
# libraries were already findable. Linux packages install theirs where the linker already looks,
# so there is nothing to add there.
if [ "$(uname -s)" = "Darwin" ] && command -v brew >/dev/null 2>&1; then
    BREW_LIB="$(brew --prefix)/lib"
    LINK_PATH_EXPORT="export LIBRARY_PATH=\"$BREW_LIB\${LIBRARY_PATH:+:\$LIBRARY_PATH}\""
    echo "Homebrew libraries at: $BREW_LIB"
else
    LINK_PATH_EXPORT="# Not a Homebrew machine, so nothing to add: the libraries LLVM asks for are already on the linker's default path."
fi

# Two separate questions, which this script used to answer as one.
#
# CARGO_HOME/RUSTUP_HOME say where cargo keeps its *state*: the registry cache,
# .cargo/config.toml with the repository's aliases, the extra subcommands in
# .cargo/bin, and the toolchains rustup manages. This checkout carries its own,
# deliberately, and that is what config.template names.
#
# PATH says where the `cargo` *binary* is, which is a different directory and
# frequently a different tree -- the in-repo .cargo/bin holds cargo-format and
# cargo-fuzz but no cargo. Rustup puts its shims in $HOME/.cargo/bin, while a
# Homebrew Rust installation puts cargo in Homebrew's bin directory. Neither
# location follows from CARGO_HOME alone, so config.template must add the
# discovered driver directory to PATH.
if [ -d "$PROJECT_DIR/.cargo" ] && [ -d "$PROJECT_DIR/.rustup" ]; then
    CARGO_DIR="$PROJECT_DIR/.cargo"
    RUSTUP_DIR="$PROJECT_DIR/.rustup"
else
    CARGO_DIR="$HOME/.cargo"
    RUSTUP_DIR="$HOME/.rustup"
fi

# Prefer an explicitly installed rustup driver, then use any executable cargo
# already available on PATH (for example Homebrew's /opt/homebrew/bin/cargo).
# Keep the repository's subcommands reachable in every case.
if [ -x "$PROJECT_DIR/.cargo/bin/cargo" ]; then
    CARGO_BIN="$PROJECT_DIR/.cargo/bin"
elif [ -x "$HOME/.cargo/bin/cargo" ]; then
    CARGO_BIN="$HOME/.cargo/bin:$PROJECT_DIR/.cargo/bin"
elif CARGO_COMMAND="$(command -v cargo 2>/dev/null)" && [ -n "$CARGO_COMMAND" ] && [ -x "$CARGO_COMMAND" ]; then
    CARGO_BIN="$(dirname "$CARGO_COMMAND"):$PROJECT_DIR/.cargo/bin"
else
    echo "Could not find a cargo binary in $PROJECT_DIR/.cargo/bin, $HOME/.cargo/bin, or PATH." >&2
    echo "Install Rust (scripts/provision/setup_linux.sh does this on Linux) and re-run." >&2
    exit 1
fi

echo "Cargo state at: $CARGO_DIR"
echo "Cargo binary on: $CARGO_BIN"

echo "Generating config.local from config.template..."
sed -e "s|{{PROJECT_DIR}}|$PROJECT_DIR|g" \
    -e "s|{{CARGO_DIR}}|$CARGO_DIR|g" \
    -e "s|{{RUSTUP_DIR}}|$RUSTUP_DIR|g" \
    -e "s|{{CARGO_BIN}}|$CARGO_BIN|g" \
    -e "s|{{LLVM_PATH}}|$LLVM_PATH|g" \
    -e "s|{{LINK_PATH_EXPORT}}|$LINK_PATH_EXPORT|g" \
    config.template > config.local

# With our own LLVM, tell mlir-sys and tblgen its location directly rather than leaving them to
# find an llvm-config, and use the Enzyme built against it.
if [ "$LLVM_PATH" = "$OWN_LLVM/bin" ]; then
    {
        echo ""
        echo "# The LLVM built by scripts/provision/build_llvm.sh, and the Enzyme built against it."
        echo "export MLIR_SYS_${LLVM_VERSION}0_PREFIX=\"$OWN_LLVM\""
        echo "export TABLEGEN_${LLVM_VERSION}0_PREFIX=\"$OWN_LLVM\""
        echo "export ENZYME_LIB=\"$(ls "$OWN_LLVM"/lib/enzyme/LLVMEnzyme-${LLVM_VERSION}.* 2>/dev/null | head -n 1)\""
    } >> config.local
    # mlir-sys does not notice that LLVM moved, so a build made before keeps the old LLVM.
    echo "Using the LLVM in $OWN_LLVM. If this checkout was built against another LLVM, run"
    echo "'cargo clean' first."
fi

# A macOS build needs clang. build.rs compiles Objective-C with -fobjc-arc, and the tblgen crate
# compiles with -stdlib=libc++. GCC accepts neither. A Rust program that GCC links cannot unwind a
# panic, so every panic aborts with "failed to initiate panic". A shell can set CC and CXX to GCC,
# or put a GCC named cc first on PATH. So config.local names the compilers that a Mac uses when
# nothing changes them.
if [ "$(uname -s)" = "Darwin" ]; then
    {
        echo ""
        echo "# The compilers of a Mac where the shell sets none. setup.sh says why."
        echo "# build.rs reads CC and CXX, and finds clang and clang++ in the LLVM above."
        echo "# The cc crate reads CC_<target> and CXX_<target> first. Cargo links with the linker below."
        echo "# Sourcing this file in a shell replaces the CC and CXX of that shell."
        echo "export CC=clang"
        echo "export CXX=clang++"
        for TRIPLE in aarch64_apple_darwin x86_64_apple_darwin; do
            echo "export CC_$TRIPLE=/usr/bin/cc"
            echo "export CXX_$TRIPLE=/usr/bin/c++"
            echo "export CARGO_TARGET_$(echo "$TRIPLE" | tr '[:lower:]' '[:upper:]')_LINKER=/usr/bin/cc"
        done
    } >> config.local
fi

echo "config.local successfully generated! You can now source config.local to load the toolchain environment."
