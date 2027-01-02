#!/bin/sh
# Vx toolchain installer, and vxup.
#
#   curl -fsSL https://vxlang.org/install.sh | sh
#
# Downloads a prebuilt Vx toolchain, checks it against its published SHA-256, and unpacks it
# under ~/.vx. Nothing is installed outside that directory and no command needs root.
#
# The installer also copies this script to ~/.vx/bin/vxup. Under that name, the script installs
# more toolchains and chooses the default one. `vxup help` lists its commands.
#
# The Linux toolchains carry the LLVM they need. On macOS the toolchain needs LLVM 22 on the
# system, and every platform needs the z3 binary for --verify-seams. This script does not install
# them for you -- a script piped into a shell should not be quietly running a package manager. It
# checks for them, and if they are missing it prints the exact command to run.
#
# Environment:
#   VX_VERSION     version to install (default: the latest published release)
#   VX_HOME        install prefix (default: $HOME/.vx)
#   VX_NO_MODIFY_PATH=1   skip the shell-profile PATH suggestion
#   VX_SKIP_CHECKSUM=1    install even if the release publishes no checksum to verify against
#   VX_NO_CUDA=1          take the portable Linux build on a machine that has an NVIDIA driver
#
# Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
# See LICENSE for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set -eu

REPO="vx-lang/Vx"
# Where the installer copies vxup from under `curl | sh`, because a script read from a pipe has no
# file to copy.
INSTALLER_URL="https://vxlang.org/install.sh"
LLVM_MAJOR="22"
# The CUDA toolchain opens the CUDA runtime and cuBLAS of the first of these major versions that
# the machine has (runtime/cuda_dispatch.cpp).
CUDA_MAJORS="13 12"
VX_HOME="${VX_HOME:-$HOME/.vx}"
# The links in VX_HOME name their targets by this path, so a relative path would break them.
case "$VX_HOME" in
    /*) ;;
    *) VX_HOME="$(pwd)/${VX_HOME}" ;;
esac

# ------------------------------------------------------------------ output --

if [ -t 1 ] && [ -z "${NO_COLOR:-}" ]; then
    B=$(printf '\033[1m'); DIM=$(printf '\033[2m')
    RED=$(printf '\033[31m'); GRN=$(printf '\033[32m'); YLW=$(printf '\033[33m')
    R=$(printf '\033[0m')
else
    B=''; DIM=''; RED=''; GRN=''; YLW=''; R=''
fi

say()  { printf '%s\n' "$*"; }
step() { printf '%s==>%s %s\n' "$B" "$R" "$*"; }
warn() { printf '%swarning:%s %s\n' "$YLW" "$R" "$*" >&2; }
err()  { printf '%serror:%s %s\n' "$RED" "$R" "$*" >&2; }

die() { err "$@"; exit 1; }

need_cmd() {
    command -v "$1" >/dev/null 2>&1 || die "this installer needs '$1', which was not found"
}

# ---------------------------------------------------------------- platform --

# Whether this machine has an NVIDIA driver, which is what the CUDA backend needs at run time.
#
# ldconfig is asked first because it answers the question that matters -- can a program link
# against libcuda.so.1 -- rather than whether some NVIDIA software is installed. The explicit
# paths cover containers whose ldconfig cache is stale or absent, which is common under Docker.
has_nvidia_driver() {
    if command -v ldconfig >/dev/null 2>&1 && ldconfig -p 2>/dev/null | grep -q 'libcuda\.so\.1'; then
        return 0
    fi
    for d in /usr/lib/x86_64-linux-gnu /usr/lib64 /usr/lib; do
        [ -e "$d/libcuda.so.1" ] && return 0
    done
    return 1
}

# Whether a program can load the CUDA runtime and cuBLAS of one of CUDA_MAJORS, which the CUDA
# toolchain opens. The places are the ones the loader searches for that toolchain: the ldconfig
# cache, LD_LIBRARY_PATH, and /usr/local/cuda/lib64, which the toolchain names as its RUNPATH.
has_cuda_runtime() {
    for major in $CUDA_MAJORS; do
        has_cuda_libraries "$major" && return 0
    done
    return 1
}

# Whether the CUDA runtime and cuBLAS of the major version $1 are both there.
has_cuda_libraries() {
    for lib in "libcudart.so.$1" "libcublas.so.$1"; do
        found=""
        if command -v ldconfig >/dev/null 2>&1 && ldconfig -p 2>/dev/null | grep -q "$lib"; then
            found=1
        fi
        for d in $(printf '%s' "${LD_LIBRARY_PATH:-}" | tr ':' ' ') /usr/local/cuda/lib64; do
            [ -e "$d/$lib" ] && found=1
        done
        [ -n "$found" ] || return 1
    done
    return 0
}

detect_platform() {
    os=$(uname -s)
    arch=$(uname -m)

    case "$os/$arch" in
        Darwin/arm64)
            TARGET="aarch64-apple-darwin"
            PLATFORM_NAME="macOS (Apple Silicon)"
            ;;
        Linux/x86_64)
            TARGET="x86_64-unknown-linux-gnu"
            PLATFORM_NAME="Linux x86_64"
            # An NVIDIA machine gets the CUDA toolchain, which is a separate build rather than a
            # variant: its dispatch backend links against the CUDA runtime and will not load
            # without it, so the portable tarball stays the default for everyone else.
            #
            # Keyed on the driver, not the toolkit. A machine with a GPU has libcuda.so.1 from the
            # driver package; nvidia-smi is a weaker signal, since a GPU-image host without a
            # device attached still has the binary. VX_NO_CUDA takes the portable build anyway.
            #
            # A driver without the CUDA runtime also gets the portable build. The CUDA build would
            # run each kernel on the CPU without it.
            if [ -z "${VX_NO_CUDA:-}" ] && has_nvidia_driver; then
                if has_cuda_runtime; then
                    TARGET="x86_64-unknown-linux-gnu-cuda"
                    PLATFORM_NAME="Linux x86_64 (NVIDIA)"
                else
                    NO_CUDA_RUNTIME=1
                fi
            fi
            ;;
        Darwin/x86_64)
            die "Intel Macs are not supported.
    The Apple accelerator dispatch path and the arm64 runtime assume Apple Silicon.
    Build from source if you need an Intel host: https://vxlang.org/docs/building.html"
            ;;
        Linux/aarch64|Linux/arm64)
            die "Linux on arm64 has no prebuilt toolchain yet.
    Building from source works: https://vxlang.org/docs/building.html"
            ;;
        *)
            die "unsupported platform: $os on $arch
    Prebuilt toolchains exist for macOS on Apple Silicon and Linux x86_64.
    See https://vxlang.org/docs/building.html to build from source."
            ;;
    esac
}

# ------------------------------------------------------------ prerequisites --

# The package-manager line for this platform, so a missing LLVM comes with its cure.
deps_hint() {
    case "$TARGET" in
        aarch64-apple-darwin)
            say "    brew install llvm@${LLVM_MAJOR} z3"
            ;;
        x86_64-unknown-linux-gnu)
            say "    wget https://apt.llvm.org/llvm.sh && chmod +x llvm.sh && sudo ./llvm.sh ${LLVM_MAJOR}"
            say "    sudo apt-get install -y libmlir-${LLVM_MAJOR}-dev mlir-${LLVM_MAJOR}-tools z3 libffi8"
            ;;
    esac
}

z3_hint() {
    case "$TARGET" in
        aarch64-apple-darwin) say "    brew install z3" ;;
        *)                    say "    sudo apt-get install -y z3" ;;
    esac
}

# Tell the user that LLVM is missing, and how to install it.
llvm_missing() {
    err "LLVM ${LLVM_MAJOR} was not found."
    say ""
    say "  Vx lowers through MLIR and runs mlir-translate, opt, llc and clang from LLVM"
    say "  ${LLVM_MAJOR} at compile time. A different major version will not work: the MLIR C API"
    say "  changes between releases."
    say ""
    say "  Install it with:"
    deps_hint
    say ""
}

# Locate an LLVM $LLVM_MAJOR installation and set LLVM_BIN to its bin directory.
#
# Checked in order of specificity: a version-suffixed llvm-config (how apt.llvm.org installs it),
# Homebrew's versioned and unversioned kegs, then whatever plain `llvm-config` resolves to. The
# last one is checked last on purpose -- on macOS it is usually Xcode's, which is not MLIR-capable.
find_llvm() {
    LLVM_BIN=""

    for candidate in \
        "$(command -v llvm-config-${LLVM_MAJOR} 2>/dev/null || true)" \
        "/usr/lib/llvm-${LLVM_MAJOR}/bin/llvm-config" \
        "/opt/homebrew/opt/llvm@${LLVM_MAJOR}/bin/llvm-config" \
        "/opt/homebrew/opt/llvm/bin/llvm-config" \
        "/usr/local/opt/llvm@${LLVM_MAJOR}/bin/llvm-config" \
        "/usr/local/opt/llvm/bin/llvm-config" \
        "$(command -v llvm-config 2>/dev/null || true)"
    do
        [ -n "$candidate" ] && [ -x "$candidate" ] || continue
        v=$("$candidate" --version 2>/dev/null || echo "")
        case "$v" in
            "${LLVM_MAJOR}".*)
                # Homebrew's --bindir is a folder named after the exact version, which `brew
                # upgrade` deletes. Its opt/ link moves to the new version instead.
                case "$candidate" in
                    */opt/llvm*) LLVM_BIN=$(dirname "$candidate") ;;
                    *) LLVM_BIN=$("$candidate" --bindir 2>/dev/null || dirname "$candidate") ;;
                esac
                LLVM_FOUND_VERSION="$v"
                return 0
                ;;
        esac
    done
    return 1
}

check_prereqs() {
    step "Checking prerequisites"

    missing=0

    # The Linux toolchains carry their own LLVM, so LLVM is checked here only on macOS. An older
    # Linux release without one is caught after unpacking, in do_install.
    case "$TARGET" in
        aarch64-apple-darwin)
            if find_llvm; then
                say "    ${GRN}ok${R}  LLVM ${LLVM_FOUND_VERSION}  ${DIM}${LLVM_BIN}${R}"
            else
                llvm_missing
                missing=1
            fi
            ;;
    esac

    # The z3 *binary* is executed, not linked. Installing libz3-dev alone is the usual mistake.
    #
    # A warning rather than an error: seam verification is opt-in behind --verify-seams, so a
    # toolchain without z3 compiles and runs everything else perfectly well. Refusing to install
    # over it would block people who will never turn the flag on.
    if command -v z3 >/dev/null 2>&1; then
        say "    ${GRN}ok${R}  z3 $(z3 --version 2>/dev/null | head -1 | sed 's/Z3 version //')"
    else
        say "    ${YLW}--${R}  z3 not found ${DIM}(optional)${R}"
        Z3_MISSING=1
    fi

    if [ -n "${NO_CUDA_RUNTIME:-}" ]; then
        say "    ${YLW}--${R}  NVIDIA driver found, but no CUDA runtime (libcudart.so and libcublas.so of CUDA 13 or 12)"
        say "        The CUDA build of Vx needs CUDA 13 or CUDA 12, so this installs the build without CUDA."
        say "        To use the GPU, install CUDA 13 or CUDA 12 and run this script again."
    fi

    [ "$missing" -eq 0 ] || die "install the missing prerequisites above, then run this script again"
}

# --------------------------------------------------------------- download ---

resolve_version() {
    if [ -n "${VX_VERSION:-}" ]; then
        VERSION="$VX_VERSION"
        return
    fi
    step "Resolving the latest release"

    # stderr is discarded on purpose. This request is allowed to fail -- a repository with no
    # published release answers 404 -- and curl would otherwise print its own
    # "(22) The requested URL returned error: 404" before we get a chance to say what that means.
    _releases_json=$(
        $DOWNLOAD "https://api.github.com/repos/${REPO}/releases/latest" 2>/dev/null
    ) || _releases_json=""

    VERSION=$(
        printf '%s' "$_releases_json" \
            | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' \
            | head -1
    )

    [ -n "$VERSION" ] || die "no published release found for ${REPO}.

    This usually means no binary release exists yet, rather than anything being wrong on
    your machine. Two ways forward:

      Build from source (works today):
        https://github.com/${REPO}/blob/main/docs/INSTALL.md

      Install a specific version, once one is published:
        curl -fsSL https://vxlang.org/install.sh | VX_VERSION=v0.0.8 sh

    Published releases are listed at https://github.com/${REPO}/releases"
}

setup_downloader() {
    if command -v curl >/dev/null 2>&1; then
        DOWNLOAD="curl -fsSL"
        DOWNLOAD_TO="curl -fL# -o"
    elif command -v wget >/dev/null 2>&1; then
        DOWNLOAD="wget -qO-"
        DOWNLOAD_TO="wget -q --show-progress -O"
    else
        die "this installer needs curl or wget"
    fi
}

verify_checksum() {
    file="$1"; expected="$2"

    if command -v sha256sum >/dev/null 2>&1; then
        actual=$(sha256sum "$file" | cut -d' ' -f1)
    elif command -v shasum >/dev/null 2>&1; then
        actual=$(shasum -a 256 "$file" | cut -d' ' -f1)
    else
        warn "no sha256sum or shasum on this system; skipping checksum verification"
        return 0
    fi

    if [ "$actual" != "$expected" ]; then
        die "checksum mismatch for $(basename "$file")
    expected  $expected
    actual    $actual
  The download was corrupted or tampered with. Nothing has been installed."
    fi
    say "    ${GRN}ok${R}  sha256 verified"
}

# ---------------------------------------------------------------- install ---

# Download VERSION, check it and unpack it into VX_HOME/toolchains/VERSION. This does not change
# the default toolchain.
install_toolchain() {
    ARCHIVE="vx-${VERSION}-${TARGET}.tar.gz"
    BASE_URL="https://github.com/${REPO}/releases/download/${VERSION}"

    TMP=$(mktemp -d 2>/dev/null || mktemp -d -t vx-install)
    trap 'rm -rf "$TMP"' EXIT INT TERM

    step "Downloading Vx ${VERSION} for ${PLATFORM_NAME}"
    $DOWNLOAD_TO "$TMP/$ARCHIVE" "${BASE_URL}/${ARCHIVE}" \
        || die "could not download ${BASE_URL}/${ARCHIVE}
    Check that ${VERSION} publishes an artifact for ${TARGET}:
    https://github.com/${REPO}/releases"

    # Every release publishes a .sha256 beside its archive, so a missing one means something is
    # wrong with the release rather than with this machine. This script is run as `curl | sh`, so
    # it fails closed rather than installing bytes it could not check.
    expected=$($DOWNLOAD "${BASE_URL}/${ARCHIVE}.sha256" 2>/dev/null | cut -d' ' -f1 || true)
    if [ -n "$expected" ]; then
        verify_checksum "$TMP/$ARCHIVE" "$expected"
    elif [ -n "${VX_SKIP_CHECKSUM:-}" ]; then
        warn "no published checksum for ${ARCHIVE}; continuing because VX_SKIP_CHECKSUM is set"
    else
        die "no published checksum for ${ARCHIVE}.

    Every Vx release publishes ${ARCHIVE}.sha256 next to the archive, so this download
    could not be verified and has not been installed.

    Check the release page: https://github.com/${REPO}/releases/tag/${VERSION}
    To install anyway, knowing the archive is unverified: VX_SKIP_CHECKSUM=1"
    fi

    step "Unpacking into ${VX_HOME}"
    DEST="${VX_HOME}/toolchains/${VERSION}"
    rm -rf "$DEST"
    mkdir -p "$DEST"
    tar -xzf "$TMP/$ARCHIVE" -C "$DEST" --strip-components=1

    # The toolchain wrapper uses the LLVM in llvm/ when the toolchain has one. Otherwise it reads
    # etc/llvm-env.sh, written here because the location is a property of this machine, not of
    # the release.
    if [ -x "${DEST}/llvm/bin/llvm-config" ]; then
        say "    ${GRN}ok${R}  LLVM $("${DEST}/llvm/bin/llvm-config" --version) comes with the toolchain"
    else
        if [ -z "${LLVM_BIN:-}" ] && ! find_llvm; then
            rm -rf "$DEST"
            llvm_missing
            die "Vx ${VERSION} does not include LLVM. Install it as above, then run this script again"
        fi
        mkdir -p "${DEST}/etc"
        cat > "${DEST}/etc/llvm-env.sh" <<EOF
# Written by the Vx installer. The LLVM ${LLVM_MAJOR} installation found on this machine.
VX_LLVM_BIN="${LLVM_BIN}"
EOF
    fi
}

# Point VX_HOME/current at the installed toolchain $1, and link its tools into VX_HOME/bin.
make_default() {
    ln -sfn "${VX_HOME}/toolchains/$1" "${VX_HOME}/current"
    link_tools
}

# Give VX_HOME/bin a link for each tool of the default toolchain, and delete each link to a tool
# that the default toolchain does not have. vxup is a copy, not a link, so it stays.
link_tools() {
    mkdir -p "${VX_HOME}/bin"
    for path in "${VX_HOME}/current/bin/"*; do
        tool=$(basename "$path")
        [ -f "$path" ] && [ "$tool" != vxup ] || continue
        ln -sfn "${VX_HOME}/current/bin/${tool}" "${VX_HOME}/bin/${tool}"
    done
    for link in "${VX_HOME}/bin/"*; do
        [ -L "$link" ] && [ ! -e "$link" ] || continue
        case "$(readlink "$link")" in
            "${VX_HOME}/current/bin/"*) rm -f "$link" ;;
        esac
    done
}

# Copy this script to VX_HOME/bin/vxup. Under `curl | sh`, download it again from INSTALLER_URL.
install_vxup() {
    if [ -f "$0" ] && grep -q '^vxup_main()' "$0"; then
        cp "$0" "$TMP/vxup"
    elif ! $DOWNLOAD "$INSTALLER_URL" > "$TMP/vxup" 2>/dev/null; then
        warn "could not download ${INSTALLER_URL}, so vxup is not installed. Run the installer again."
        return 0
    fi
    # An installer from before vxup has no vxup commands. Under the name vxup, it would install
    # Vx again each time it runs.
    if ! grep -q '^vxup_main()' "$TMP/vxup"; then
        warn "${INSTALLER_URL} has no vxup commands, so vxup is not installed."
        return 0
    fi
    chmod 755 "$TMP/vxup"
    mkdir -p "${VX_HOME}/bin"
    mv -f "$TMP/vxup" "${VX_HOME}/bin/vxup"
    say "    ${GRN}ok${R}  vxup is in ${VX_HOME}/bin"
}

# Compile and run a test program with the vxc at $1.
verify_install() {
    step "Verifying the install"

    cat > "$TMP/hello.vx" <<'EOF'
fn main() -> i32 {
  let x : i32 = 21;
  return x * 2;
}
EOF

    # The printed code is the assertion, not vxc's own exit status.
    #
    # `--run` returns a program's non-zero exit as a compiler error, so vxc exits non-zero itself
    # whenever the program does. This program returns 42 deliberately -- it is how we check the
    # arithmetic actually ran -- so vxc always exits non-zero here and a status check could only
    # ever report a working install as a broken one.
    #
    # Match the line vxc prints on stdout, "exited with code: 42". The error text is worded
    # "exited with NON-ZERO code: 42" and does not contain that substring, so the two stay apart.
    out=$("$1" --run "$TMP/hello.vx" 2>&1) || true

    case "$out" in
        *"exited with code: 42"*) say "    ${GRN}ok${R}  compiled and ran a test program" ;;
        *)
            say "$out" >&2
            die "the installed compiler could not run a hello-world program"
            ;;
    esac
}

print_next_steps() {
    say ""
    say "${GRN}${B}Vx ${VERSION} is installed.${R}"
    say ""

    case ":${PATH}:" in
        *":${VX_HOME}/bin:"*)
            say "  ${VX_HOME}/bin is already on your PATH."
            ;;
        *)
            if [ -z "${VX_NO_MODIFY_PATH:-}" ]; then
                say "  Add it to your PATH:"
                say ""
                say "    ${B}export PATH=\"${VX_HOME}/bin:\$PATH\"${R}"
                say ""
                say "  ${DIM}Put that line in ~/.zshrc, ~/.bashrc or your shell's profile to make it stick.${R}"
            fi
            ;;
    esac

    # Scripts find a toolchain outside ~/.vx, and its machine files in current/fleet, only
    # through VX_HOME.
    if [ "$VX_HOME" != "$HOME/.vx" ] && [ -z "${VX_NO_MODIFY_PATH:-}" ]; then
        say ""
        say "  Vx is not in ~/.vx, so keep VX_HOME set for the scripts that look for Vx:"
        say ""
        say "    ${B}export VX_HOME=\"${VX_HOME}\"${R}"
        say ""
        say "  ${DIM}Put that line in your shell's profile too.${R}"
    fi

    if [ -n "${Z3_MISSING:-}" ]; then
        say ""
        say "  ${YLW}Note:${R} z3 was not found, so ${B}--verify-seams${R} is unavailable."
        say "  Everything else works. To enable it later:"
        z3_hint
    fi

    say ""
    say "  Then try:"
    say ""
    say "    ${B}vxc --run hello.vx${R}      compile and run a program"
    say "    ${B}vxc --help${R}              all options"
    if [ -x "${VX_HOME}/bin/vxup" ]; then
        say "    ${B}vxup help${R}               install other versions, and choose the default"
    fi
    say ""
    say "  Getting started:  ${B}https://vxlang.org/docs/getting-started.html${R}"
    say "  Language tour:    ${B}https://vxlang.org/docs/tour.html${R}"
    say ""
}

# ------------------------------------------------------------------- main ---

main() {
    say ""
    say "${B}Vx${R} — one language, every chip"
    say ""

    need_cmd uname
    need_cmd tar
    need_cmd mktemp
    setup_downloader

    detect_platform
    check_prereqs
    resolve_version
    install_toolchain
    make_default "$VERSION"
    install_vxup
    verify_install "${VX_HOME}/bin/vxc"
    print_next_steps
}

# -------------------------------------------------------------------- vxup ---

vxup_usage() {
    say "vxup installs Vx toolchains, and chooses the default one."
    say ""
    say "Usage:"
    say "    vxup list                  show the installed toolchains, and mark the default"
    say "    vxup install [<version>]   install a release (with no version: the latest)"
    say "    vxup default [<version>]   make an installed toolchain the default, or show the default"
    say "    vxup uninstall <version>   delete an installed toolchain"
    say "    vxup help                  show this help"
    say ""
    say "The toolchains are in ${VX_HOME}/toolchains, and ${VX_HOME}/current points at the default."
    say "Set VX_HOME to use a folder other than ~/.vx."
}

# The version that VX_HOME/current points at. Nothing when there is no default.
default_version() {
    if [ -L "${VX_HOME}/current" ] && [ -d "${VX_HOME}/current/" ]; then
        basename "$(readlink "${VX_HOME}/current")"
    fi
}

# The folder name of the toolchain for the version $1: v0.0.8 for 0.0.8. vxup deletes folders by
# this name, so it refuses a name with a slash or a leading dot.
toolchain_name() {
    case "$1" in
        ''|.*|*/*) die "'$1' is not a Vx version, such as v0.0.8" ;;
        [0-9]*) printf 'v%s\n' "$1" ;;
        *) printf '%s\n' "$1" ;;
    esac
}

vxup_list() {
    [ $# -eq 0 ] || die "usage: vxup list"
    names=""
    for path in "${VX_HOME}/toolchains/"*/; do
        [ -d "$path" ] || continue
        names="${names}$(basename "$path")
"
    done
    if [ -z "$names" ]; then
        say "${VX_HOME}/toolchains has no toolchain. Install the latest release with: vxup install"
        return 0
    fi
    default=$(default_version)
    # By version number, so that v0.0.10 comes after v0.0.9.
    printf '%s' "$names" | sort -t. -k1.2,1n -k2,2n -k3,3n | while read -r name; do
        if [ "$name" = "$default" ]; then
            say "${name} (default)"
        else
            say "$name"
        fi
    done
}

vxup_install() {
    [ $# -le 1 ] || die "usage: vxup install [<version>]"
    case "${1:-}" in
        '') ;;
        latest) VX_VERSION="" ;;
        *) VX_VERSION=$(toolchain_name "$1") || exit 1 ;;
    esac

    need_cmd uname
    need_cmd tar
    need_cmd mktemp
    setup_downloader
    detect_platform
    check_prereqs
    resolve_version
    install_toolchain
    verify_install "${DEST}/bin/vxc"

    # The first toolchain becomes the default. A new copy of the default toolchain stays the default.
    default=$(default_version)
    if [ -z "$default" ] || [ "$default" = "$VERSION" ]; then
        make_default "$VERSION"
        say "Installed Vx ${VERSION}. It is the default toolchain."
    else
        say "Installed Vx ${VERSION}. The default toolchain is still ${default}."
        say "To make ${VERSION} the default: vxup default ${VERSION}"
    fi
}

vxup_default() {
    if [ $# -eq 0 ]; then
        default=$(default_version)
        [ -n "$default" ] || die "there is no default toolchain. Choose one with: vxup default <version>"
        say "$default"
        return 0
    fi
    [ $# -eq 1 ] || die "usage: vxup default [<version>]"
    name=$(toolchain_name "$1") || exit 1
    [ -d "${VX_HOME}/toolchains/${name}" ] \
        || die "${VX_HOME}/toolchains has no ${name}. Install it with: vxup install ${name}"
    make_default "$name"
    say "The default toolchain is now ${name}."
}

vxup_uninstall() {
    [ $# -eq 1 ] || die "usage: vxup uninstall <version>"
    name=$(toolchain_name "$1") || exit 1
    [ -d "${VX_HOME}/toolchains/${name}" ] || die "${VX_HOME}/toolchains has no ${name}."
    if [ "$name" = "$(default_version)" ]; then
        die "${name} is the default toolchain, so vxup does not delete it.
    Make another toolchain the default first: vxup default <version>"
    fi
    rm -rf "${VX_HOME}/toolchains/${name}"
    say "Deleted ${name}."
}

vxup_main() {
    cmd="${1:-help}"
    [ $# -eq 0 ] || shift
    case "$cmd" in
        list) vxup_list "$@" ;;
        install) vxup_install "$@" ;;
        default) vxup_default "$@" ;;
        uninstall) vxup_uninstall "$@" ;;
        help|-h|--help) vxup_usage ;;
        *)
            vxup_usage >&2
            die "vxup has no command '${cmd}'"
            ;;
    esac
}

# Under the name vxup, the script manages the installed toolchains. Under another name, such as
# `sh` under `curl | sh`, it installs Vx.
case "$(basename -- "$0")" in
    vxup) vxup_main "$@" ;;
    *) main "$@" ;;
esac
