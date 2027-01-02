//===- device_image_test.rs - the compiler emits a real device kernel -----===//
//
// Part of the Vx Project, under the Apache License v2.0 with LLVM Exceptions.
// See LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// A GPU-placed region that no vendor library can stand in for is compiled to
// PTX and carried in the dispatch payload (#251).
//
// These tests check the two facts that matter: an image exists, and it is the
// kernel rather than something shaped like one.
//
// The negative is as load-bearing as the positive. A classified matmul is left
// at `linalg` level on purpose so the plugin can route it to cuBLAS, which
// beats anything we would emit, and giving it a device copy would be both
// wasted compile time and a worse kernel. That case broke six backend tests
// when the image compile first landed, because the `gpu.func` for it was never
// compilable and dropping it unexamined had hidden that. `test_backend` in
// compile_test.rs is what covers the whole corpus for that regression. These
// two cover the mechanism.
//
// Through the binary rather than the library, because the two codegen paths do
// not lower this region alike. The flat path -- the default, and what ships --
// writes the result into a buffer the caller passed in, so the PTX has 48
// `st.global`. The AST path takes an output slot instead: it allocates on the
// device and stores a descriptor into the slot, so the same program's PTX has
// none, and the result lives in memory only that descriptor names. That is the
// slot-output shape, the part of #251 with a design question still in it, and a
// test that built the module in-process would silently measure whichever path
// the harness happened to use.
//
//===----------------------------------------------------------------------===//

use std::path::{Path, PathBuf};
use std::process::Command;

fn corpus(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/backend/pass")
        .join(name)
}

/// Compile a corpus program to LLVM IR, which is where the dispatch payload has
/// become a global and the device image with it.
fn emit_llvm(name: &str) -> String {
    emit_llvm_of(&corpus(name))
}

fn emit_llvm_of(path: &Path) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_vxc"))
        .arg(path)
        .arg("--emit-llvm")
        .output()
        .unwrap_or_else(|e| panic!("could not run vxc: {e}"));
    assert!(
        out.status.success(),
        "vxc --emit-llvm failed on {}:\n{}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// A placed region with no library equivalent reaches the payload as PTX.
///
/// The assertions are on the *content* rather than on the presence of an
/// `image=` field, because an empty or truncated image would satisfy the field
/// and then fail at the worker, a machine and a wire message away from the
/// cause.
#[test]
fn a_placed_kernel_is_compiled_to_ptx_and_carried_in_the_payload() {
    let ir = emit_llvm("placed_kernel_four_operands.vx");

    assert!(
        ir.contains("image="),
        "the launch payload carries no device image"
    );
    // The PTX lands in the payload constant escaped, but only its
    // non-printables are: directives survive as themselves.
    for want in [
        ".target sm_80",
        ".visible .entry ",
        // The loop, not a stub: operands read, the result written back to the
        // caller's memory, branches kept. A kernel that only writes to a device
        // allocation of its own has computed nothing anyone can collect.
        "ld.global",
        "st.global",
        "bra",
    ] {
        assert!(
            ir.contains(want),
            "the device image has no `{want}` -- this is not the kernel"
        );
    }

    // The payload leads with the kernel name, and that name is what selects an
    // entry point out of a loaded module, so the two have to agree. Read rather
    // than asserted literally: the outliner's counter says which
    // `vx_npu_kernel_N` this is, and that is not this test's business.
    let entry = ir
        .split(".visible .entry ")
        .nth(1)
        .and_then(|rest| rest.split('(').next())
        .expect("no entry point in the device image")
        .to_string();
    assert!(
        entry.starts_with("vx_"),
        "the entry point is named `{entry}`, which is not one of ours"
    );
    assert!(
        ir.contains(&format!("@{entry}_str")),
        "the image's entry point is `{entry}`, but no dispatch payload names it \
         -- a worker would load the module and then ask for a function that is \
         not in it"
    );

    // The signature the kernel declares, counted the way vx_kernel_launch.h
    // counts it: within the parentheses, so `ld.param` uses and externs' return
    // slots are not mistaken for parameters.
    //
    // 28 is four rank-2 memrefs at seven parameters each -- two pointers, an
    // offset, two sizes, two strides. The other half of that equality is
    // asserted in tests/runtime/kernel_launch_test.cpp, which builds a
    // parameter list for this exact signature and gets 28 from the argument
    // side. A launch is only safe while the two agree, and they are computed
    // from different things: this one from the compiler's PTX, that one from
    // the ABI tags.
    let signature = ir
        .split(".visible .entry ")
        .nth(1)
        .and_then(|rest| rest.split(')').next())
        .expect("no entry signature in the device image");
    assert_eq!(
        signature.matches(".param").count(),
        28,
        "the kernel's signature changed; tests/runtime/kernel_launch_test.cpp \
         builds 28 parameters for four rank-2 memrefs and the two must agree"
    );
}

/// A region that calls functions -- `ln` reaches `core::libm`'s `logf`, which reads two
/// constant tables -- still gets a device image: the functions and the tables are copied into
/// the device module beside the kernel. Before, any call kept the region on the host.
#[test]
fn a_placed_kernel_that_calls_functions_gets_a_device_image() {
    let ir = emit_llvm("placed_kernel_calls_core_libm.vx");
    assert!(
        ir.contains("image="),
        "the launch payload carries no device image"
    );
    let image = extract_image(&ir);
    for table in ["__vx_const_LIBM_COMMON_R", "__vx_const_LIBM_COMMON_LOG_R"] {
        assert!(
            image.contains(table),
            "the device image does not hold `{table}`, which `logf` reads"
        );
    }
    // Every call left in the image is to libdevice, which the device pipeline links when the
    // machine has it; none is to a host function the device could not reach.
    for line in image.lines().filter(|l| l.contains(".extern .func")) {
        assert!(
            line.contains("__nv_"),
            "the device image calls a function it does not contain: {line}"
        );
    }
}

/// A classified matmul carries no image, and still says it is a matmul.
/// The PTX out of the payload global: `image=` up to the terminating NUL, unescaped.
fn extract_image(ir: &str) -> String {
    let start = ir.find("image=").expect("payload carries image=") + "image=".len();
    let rest = &ir[start..];
    let end = rest.find("\\00").unwrap_or(rest.len());
    rest[..end]
        .replace("\\0A", "\n")
        .replace("\\09", "\t")
        .replace("\\22", "\"")
}

/// A USER-DECLARED topology whose machine file says `arch: nvptx64` gets a device image,
/// carried in the payload like the built-in GPU's -- and the tile its body places in
/// `Memory::SMEM` materialises as real shared memory in the PTX (Vx#352, #353).
///
/// Before the declared arch travelled onto the outlined kernel, this was impossible by
/// arithmetic, not by omission: eligibility was the dispatch-id band [500, 600), and a custom
/// topology's id is a hash at or above 3000 -- no name can land in the band.
#[test]
fn a_custom_topology_with_a_declared_arch_gets_a_device_image() {
    let ir = emit_llvm("custom_topology_device_image.vx");
    assert!(
        ir.contains("image="),
        "a custom nvptx64 topology must produce a device image"
    );
    let image = extract_image(&ir);
    assert!(
        image.contains(".target sm_80"),
        "the image is real PTX for the default chip:\n{image}"
    );
    // The SMEM placement is not an annotation: the tile lives in `.shared` and is read
    // from there. This is #352's first done-when item, observable.
    assert!(
        image.contains(".shared"),
        "a tile placed in Memory::SMEM must materialise as shared memory:\n{image}"
    );
    assert!(
        image.contains("ld.shared"),
        "the body must READ the tile from shared memory, not re-read global:\n{image}"
    );
    // The visibility barrier, closed in #353: the builtin copy publishes the tile to every
    // lane before any lane reads it. Exactly one -- the count is what separates the
    // builtin from a user lowering (see the user-lowering test below, which checks two).
    assert_eq!(
        image.matches("bar.sync").count(),
        1,
        "the builtin SMEM copy must end in exactly one barrier:\n{image}"
    );
    // What the image must NOT contain yet, pinned so the day it appears the change is
    // deliberate: no cp.async (nothing emits it -- the fact that falsified
    // `crossing: streamed`; raw::async_copy lowers synchronously until
    // the nvgpu route exists).
    assert!(
        !image.contains("cp.async"),
        "nothing emits cp.async today; if this appears, the crossing model wants re-scoring"
    );
}

/// A user-supplied `impl transfer` fills the SMEM tile, and the emitted image proves it
/// ran: TWO `bar.sync` where the builtin has one (Vx#353).
///
/// The discriminator is structural on purpose. A transfer is a move, not a conversion
/// (value preservation), so a faithful user lowering computes exactly what the builtin computes
/// -- the answer cannot distinguish them. The fixture's body says `raw::barrier()` twice,
/// both top-level, and the count survives to PTX.
#[test]
fn a_user_supplied_lowering_is_emitted_instead_of_the_builtin_copy() {
    let ir = emit_llvm("custom_topology_user_lowering.vx");
    assert!(
        ir.contains("image="),
        "a user-lowered transfer must still produce a device image"
    );
    let image = extract_image(&ir);
    // The storage half is unchanged: the site keeps the builtin's allocation, and the
    // static-shape promotion to a real `.shared` global is what made the A100 stop
    // faulting (2b9d4190). A user lowering must not cost that.
    assert!(
        image.contains(".shared .align"),
        "the user-lowered tile must still get real shared STORAGE, not just \
         shared-typed instructions:\n{image}"
    );
    assert!(
        image.contains("ld.shared"),
        "the body must read the tile from shared memory:\n{image}"
    );
    assert_eq!(
        image.matches("bar.sync").count(),
        2,
        "the user lowering's two raw::barrier() calls must both reach the image -- \
         one barrier means the builtin copy ran instead:\n{image}"
    );
}

/// The AST-fallback path now gets a real device image for a statically shaped tile --
/// the flip its predecessor pre-authorized, earned in #353.
///
/// It used to be refused, and the refusal was right at the time: this path typed the SMEM
/// tile as a dynamic memref (`?x?`), a dynamic shared tile cannot become a `.shared`
/// global, and the image it produced carried shared-typed instructions against LOCAL
/// storage -- measured on an A100 as CUDA_ERROR_ILLEGAL_ADDRESS. A3 fixed the cause
/// rather than the symptom: when the source tensor's dims are literals, the transfer's
/// result type is now static here too, so the alloca is static and promotes to real
/// `.shared` storage exactly as on the flat path.
///
/// A tile whose shape stays genuinely dynamic is still refused, and still keeps the
/// program on the host path, which computes the right answer.
#[test]
fn the_ast_codegen_path_materialises_a_static_shared_tile() {
    let path = corpus("custom_topology_device_image.vx");
    let out = Command::new(env!("CARGO_BIN_EXE_vxc"))
        .arg(&path)
        .arg("--legacy-codegen")
        .arg("--emit-llvm")
        .output()
        .unwrap_or_else(|e| panic!("could not run vxc: {e}"));
    assert!(
        out.status.success(),
        "legacy path failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let ir = String::from_utf8_lossy(&out.stdout);
    assert!(
        ir.contains("image="),
        "a statically shaped SMEM tile must now materialise on the AST path too"
    );
    let image = extract_image(&ir);
    // The storage declaration, not the substring: shared-typed instructions over local
    // storage is what faulted on the A100, and a `.shared`-substring check waved it through.
    assert!(
        image.contains(".shared .align"),
        "the AST path's image must declare real shared STORAGE:\n{image}"
    );
}

/// The same program whose topology declares NO arch produces no image: the compiler refuses
/// to guess what code to emit for a machine that did not say. The band fallback covers the
/// built-in GPU; a silent guess here would be the same category error the band was --
/// deciding device compilation on something other than the declaration.
#[test]
fn a_custom_topology_without_an_arch_stays_on_the_host() {
    let ir = emit_llvm("custom_topology_no_arch.vx");
    assert!(
        !ir.contains("image="),
        "no declared arch, no device image -- refusing to guess"
    );
}

#[test]
fn a_matmul_is_left_to_the_vendor_library() {
    let ir = emit_llvm("gpu_matmul_roles.vx");

    assert!(
        ir.contains("kind=matmul"),
        "the launch is no longer classified as a matmul, so this test no longer \
         covers the case it was written for"
    );
    assert!(
        !ir.contains("image="),
        "a classified matmul was given a device image; cuBLAS beats anything we \
         emit today (#321) and its `linalg` body cannot compile for a device \
         anyway"
    );
}

/// Two kernels that ask for the same device architecture -- one placed on the
/// built-in GPU topology, which declares no arch, one on a topology whose machine
/// file says `arch: nvptx64` -- both compile through the NVPTX pipeline, and each
/// payload carries a PTX image with only its own kernel.
///
/// A check on the declared `arch:` text instead of the pipelines those
/// architectures name would refuse a program that has one answer.
#[test]
fn two_kernels_on_one_architecture_each_get_their_own_image() {
    let ir = emit_llvm("two_kernels_on_one_architecture.vx");
    assert_each_payload_holds_only_its_kernel(&ir, ".visible .entry ");
}

/// Two kernels call `ln`, and so read the same constant tables of `core::libm`.
/// A constant table can be copied into each image, so each kernel still gets
/// its own image. Only a global that a kernel can write must not be copied.
#[test]
fn two_kernels_that_read_one_constant_table_each_get_their_own_image() {
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("two_kernels_call_ln.vx");
    std::fs::write(
        &source,
        "import core::num;

fn main() -> i32 {
  let mut a = transfer(unsafe { Tensor<f32, [4]>::uninit() }, Memory::GPU_HBM);
  let mut b = transfer(unsafe { Tensor<f32, [4]>::uninit() }, Memory::GPU_HBM);
  spawn on(Topology::GPU) {
    for i in 0..4 {
      a[i] = ((i + 1) as f32).ln();
    }
  }
  spawn on(Topology::GPU) {
    for i in 0..4 {
      b[i] = ((i + 2) as f32).ln();
    }
  }
  print(transfer(a, Memory::CPU_DRAM));
  print(transfer(b, Memory::CPU_DRAM));
  return 0;
}
",
    )
    .unwrap();
    let ir = emit_llvm_of(&source);
    assert_each_payload_holds_only_its_kernel(&ir, ".visible .entry ");
    for kernel in ["vx_npu_kernel_0", "vx_npu_kernel_1"] {
        assert!(
            payload_image(&ir, kernel).contains("__vx_const_LIBM_COMMON_R"),
            "the image of {kernel} does not hold the table that `logf` reads"
        );
    }
}

/// Two kernels for one GPU: one averages rows of floats, one brightens bytes.
const TWO_KERNELS: &str = "
pub fn blur_rows(dst : &mut Tensor<f32, [?, ?], Memory::HBM>, src : &Tensor<f32, [?, ?], Memory::HBM>, h : i32, w : i32) -> void {
  spawn on(Topology::Device) {
    for y in 0..h across blocks {
      for x in 0..w across lanes(256) {
        dst[y][x] = (src[y][x] + src[y][w - 1 - x]) / 2.0;
      }
    }
  }
  return;
}

pub fn brighten(dst : &mut Tensor<u8, [?, ?], Memory::HBM>, src : &Tensor<u8, [?, ?], Memory::HBM>, h : i32, w : i32, gain : f32) -> void {
  spawn on(Topology::Device) {
    for y in 0..h across blocks {
      for x in 0..w across lanes(256) {
        let mut v = src[y][x] as f32 * gain;
        if v > 255.0 {
          v = 255.0;
        }
        dst[y][x] = v as u8;
      }
    }
  }
  return;
}
";

/// Compiles `TWO_KERNELS` for `machine`. Each payload must carry the code of
/// its own kernel only. A program with N kernels that put one shared image in
/// every payload would carry N copies of all N kernels. `export` (`--emit-ptx`
/// or `--emit-msl`) must still write both kernels into one file.
fn two_kernels_each_get_their_own_image(machine: &str, entry: &str, export: &str) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("kernels.vx");
    std::fs::write(&source, TWO_KERNELS).unwrap();
    let vxc = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_vxc"))
            .args(["--host", "default", "--machine"])
            .arg(root.join(machine))
            .arg(&source)
            .args(args)
            .output()
            .unwrap_or_else(|e| panic!("could not run vxc: {e}"));
        assert!(
            out.status.success(),
            "vxc {args:?} failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8_lossy(&out.stdout).into_owned()
    };

    assert_each_payload_holds_only_its_kernel(&vxc(&["--emit-llvm"]), entry);

    let file = dir.path().join("kernels.txt");
    vxc(&[export, "-o", file.to_str().unwrap()]);
    let exported = std::fs::read_to_string(&file).unwrap();
    for kernel in ["blur_rows", "brighten"] {
        assert_eq!(
            exported.matches(&format!("{entry}{kernel}(")).count(),
            1,
            "{export} must write both kernels into one file:\n{exported}"
        );
    }
}

#[test]
fn two_nvidia_gpu_kernels_each_get_their_own_image() {
    two_kernels_each_get_their_own_image("fleet/a100-80.vx", ".visible .entry ", "--emit-ptx");
}

#[test]
fn two_apple_gpu_kernels_each_get_their_own_image() {
    two_kernels_each_get_their_own_image("fleet/m4-uma.vx", "kernel void ", "--emit-msl");
}

/// The payloads of the two kernels in `ir` each hold one kernel, found by the
/// text `entry` that starts it: their own.
fn assert_each_payload_holds_only_its_kernel(ir: &str, entry: &str) {
    let names = kernel_names(ir);
    assert_eq!(names.len(), 2, "{names:?}");
    for (kernel, other) in [(&names[0], &names[1]), (&names[1], &names[0])] {
        let image = payload_image(ir, kernel);
        assert_eq!(
            image.matches(entry).count(),
            1,
            "the payload of {kernel} must hold one kernel:\n{image}"
        );
        assert!(
            image.contains(&format!("{entry}{kernel}(")),
            "the payload of {kernel} does not hold {kernel}:\n{image}"
        );
        assert!(
            !image.contains(other),
            "the payload of {kernel} also holds {other}:\n{image}"
        );
    }
}

/// The names of the kernels that have a dispatch payload in `ir`. The payload
/// starts with the name. A file without `main` has a hash in its kernel names.
fn kernel_names(ir: &str) -> Vec<String> {
    ir.split("_str(\"")
        .skip(1)
        .filter(|rest| rest.starts_with("vx_npu_kernel_"))
        .map(|rest| rest[..rest.find("\\00").expect("the name ends")].to_string())
        .collect()
}

/// The device image in the dispatch payload of `kernel`: the text of its
/// `image=` entry.
fn payload_image(ir: &str, kernel: &str) -> String {
    let payload = payload_bytes(ir, kernel);
    let entry = payload
        .split(|&b| b == 0)
        .find(|e| e.starts_with(b"image="))
        .unwrap_or_else(|| panic!("the payload of {kernel} has no image= entry"));
    String::from_utf8_lossy(&entry["image=".len()..]).into_owned()
}

/// The dispatch payload global's bytes, decoded from the emitted LLVM IR.
///
/// The payload is one string constant, printed escaped: `\XX` for a byte that
/// is not printable, and `\\` for a backslash, which would otherwise end the
/// literal. A quote inside is printed `\22`, so the literal's own closing quote
/// is the first `"` after it. What is under test is the payload's own format,
/// not MLIR's escaping, so decode it back to bytes rather than match on the
/// text.
fn payload_bytes(ir: &str, kernel: &str) -> Vec<u8> {
    let marker = format!("@{kernel}_str(\"");
    let start = ir
        .find(&marker)
        .unwrap_or_else(|| panic!("no dispatch payload global for {kernel}"))
        + marker.len();
    let rest = &ir[start..];
    let end = rest
        .find('"')
        .expect("the payload global is not terminated");
    let escaped = &rest.as_bytes()[..end];

    let mut bytes = Vec::new();
    let mut i = 0;
    while i < escaped.len() {
        if escaped[i] == b'\\' {
            match &escaped[i + 1..] {
                [b'\\', ..] => {
                    bytes.push(b'\\');
                    i += 2;
                    continue;
                }
                [a, b, ..] => {
                    let digits = [*a, *b];
                    let hex = std::str::from_utf8(&digits).unwrap_or("");
                    if let Ok(byte) = u8::from_str_radix(hex, 16) {
                        bytes.push(byte);
                        i += 3;
                        continue;
                    }
                }
                _ => {}
            }
        }
        bytes.push(escaped[i]);
        i += 1;
    }
    bytes
}

/// The payload's section, walked the way a dispatch library walks it
/// (`vx_payload_text_end` and `vx_payload_section` in
/// include/vx_hardware_runtime.h): the text part is the kernel name and the
/// `key=value` entries, an empty entry ends it, and the section is a
/// little-endian 64-bit length followed by that many bytes.
///
/// Written out here rather than shared with the runtime, so that the two are
/// two statements of the same format rather than one.
fn payload_section(payload: &[u8]) -> &[u8] {
    let mut pos = payload
        .iter()
        .position(|&b| b == 0)
        .expect("the payload's kernel name is unterminated")
        + 1;
    loop {
        let len = payload[pos..]
            .iter()
            .position(|&b| b == 0)
            .expect("the payload's entries are unterminated");
        if len == 0 {
            break; // the empty entry: the section starts after it
        }
        pos += len + 1;
    }
    let start = pos + 1;

    let length = u64::from_le_bytes(
        payload[start..start + 8]
            .try_into()
            .expect("the payload is too short to hold the section's length"),
    ) as usize;
    assert_eq!(
        length,
        payload.len() - start - 8,
        "the section's length does not account for the rest of the payload"
    );
    &payload[start + 8..]
}

/// Ask `spirv-val` about a module, or `None` when this machine has no
/// `spirv-val` to ask.
///
/// The module goes in on standard input rather than through a file: the SPIR-V
/// tests run in parallel, and one shared file name would let either overwrite
/// the other's module between the write and the check.
fn spirv_val(module: &[u8]) -> Option<Result<(), String>> {
    use std::io::Write;
    use std::process::Stdio;

    let mut child = Command::new("spirv-val")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .ok()?;
    // Taking the handle and letting it drop closes the pipe, so the validator
    // sees the end of the module rather than waiting for more.
    child
        .stdin
        .take()
        .expect("spirv-val's stdin was piped")
        .write_all(module)
        .ok()?;
    let out = child.wait_with_output().ok()?;
    if out.status.success() {
        Some(Ok(()))
    } else {
        Some(Err(String::from_utf8_lossy(&out.stderr).into_owned()))
    }
}

/// Compile `fixture` to LLVM IR, then check that the image of `vx_npu_kernel_0` in its
/// dispatch payload is a SPIR-V module the validator accepts.
///
/// These are the claims every SPIR-V fixture makes. `legacy` compiles through the AST code
/// generator instead of the flat one, and `check_stderr` sees what the compiler wrote there,
/// which is where a test's own claim about the path it took lives. The payload and its section
/// come back so a test can check what only its own program shows.
fn assert_valid_spirv_image(
    fixture: &str,
    legacy: bool,
    check_stderr: impl Fn(&str),
) -> (Vec<u8>, Vec<u8>) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_vxc"));
    command.arg(corpus(fixture)).arg("--emit-llvm");
    if legacy {
        command.arg("--legacy-codegen");
    }
    let out = command
        .output()
        .unwrap_or_else(|e| panic!("could not run vxc: {e}"));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "vxc failed on {fixture}:\n{stderr}");
    check_stderr(&stderr);

    let ir = String::from_utf8_lossy(&out.stdout);
    let kernel = "vx_npu_kernel_0";
    let payload = payload_bytes(&ir, kernel);
    let has = |needle: &[u8]| payload.windows(needle.len()).any(|w| w == needle);
    assert!(
        has(b"format=spirv\0"),
        "{fixture}: the payload does not say the image is SPIR-V, so a dispatch library has to \
         guess"
    );
    assert!(
        !has(b"image="),
        "{fixture}: the image is in a NUL-terminated `image=` entry, where its own first word \
         would end it"
    );
    let section = payload_section(&payload).to_vec();
    assert_eq!(
        &section[..4],
        &[0x03, 0x02, 0x23, 0x07],
        "{fixture}: the section does not start with SPIR-V's magic number 0x07230203"
    );
    assert!(
        section
            .windows(kernel.len())
            .any(|w| w == kernel.as_bytes()),
        "{fixture}: the module does not name `{kernel}`, so a loader would load it and then ask \
         for a function that is not in it"
    );
    match spirv_val(&section) {
        Some(Ok(())) => {}
        Some(Err(report)) => {
            panic!("{fixture}: spirv-val rejected the module the compiler emitted:\n{report}")
        }
        None => println!("spirv-val is not installed, so {fixture}'s module was not validated"),
    }
    (payload, section)
}

/// A topology whose machine model declares `arch: spirv64` gets a SPIR-V
/// module, and it is carried in the payload's section rather than in an
/// `image=` entry (#1137).
///
/// The assertions are on the module's *content*, because a section that held
/// four right bytes and then nothing, or a module that never named the kernel
/// it is entered through, would satisfy "a section exists" and then fail at a
/// loader in another process. SPIR-V's own validator is the strongest claim
/// available here -- not "these bytes look like SPIR-V" but "this is a
/// module", which is the thing the memref-carried form of this kernel failed.
///
/// The section is the only shape that can carry the image: its first word is
/// `0x07230203`, which holds NUL bytes, so an `image=` entry would end at the
/// module's first word.
#[test]
fn a_spirv_topology_gets_a_spirv_module_in_the_payload_section() {
    let kernel = "vx_npu_kernel_0";
    let (payload, _) = assert_valid_spirv_image("spirv_device_image.vx", false, |_| {});

    // The text part: the kernel name first, then the entries.
    assert!(
        payload.starts_with(format!("{kernel}\0").as_bytes()),
        "the payload does not lead with the kernel name, which is what selects \
         an entry point out of a loaded module"
    );
}

/// The shape a real placed kernel has -- four rank-2 operands, a loop nest, and
/// each row read through a view -- also reaches the payload's section as a
/// SPIR-V module the validator accepts (#1137).
///
/// `spirv_device_image.vx` proves the mechanism on two 2x2 tensors. This is the
/// corpus shape `placed_kernel_four_operands.vx` has: four rank-2 operands, 28
/// flat parameters once expanded, so the rewrite has to keep four expansions
/// and the accesses into each apart. The loops' counters start in
/// `memref<i32>` slots (`{vx.parallel_init}` / `{vx.parallel_bound}`, which
/// `mem2reg` has to promote before SPIR-V sees them), and every row is read
/// through a `memref.reinterpret_cast` whose offset has to reach the address
/// arithmetic the flat arguments are addressed through.
#[test]
fn a_loop_and_views_kernel_gets_a_spirv_module_in_the_payload_section() {
    assert_valid_spirv_image("spirv_device_image_loop_kernel.vx", false, |_| {});
}

/// A kernel that reads a view of a view -- a strided row -- or a row of a
/// run-time-shaped tensor also reaches the payload's section as a SPIR-V module
/// the validator accepts (#1137).
///
/// These are the shapes the flat emitter builds with
/// `memref.extract_strided_metadata` and `memref.dim`, neither of which the
/// SPIR-V argument flattening knew how to rewrite. It refused them, and the
/// refusal was fatal: the whole compile failed rather than the region taking
/// the host path. The fix teaches the flattening both ops, so the kernel stays
/// on the device and the image has to be a real one.
#[test]
fn a_strided_and_dynamic_row_kernel_gets_a_spirv_module_in_the_payload_section() {
    assert_valid_spirv_image("spirv_device_image_strided_row.vx", false, |_| {});
}

/// A placed `spirv64` region whose body holds a struct-valued local still gets
/// a SPIR-V image, and the validator accepts it (#1137).
///
/// The flat emitter gives such a local an `llvm.alloca` slot and reads it with
/// `llvm.getelementptr`/`llvm.load`/`llvm.store`. The device pipeline takes
/// those ops: a stack slot in address space 0 becomes SPIR-V `Function`
/// storage, and the accesses around it lower through the flattening like any
/// other address arithmetic. This test checks that, because the same fixture was
/// written when the gate refused every `llvm` op and kept such a region at
/// home.
#[test]
fn a_kernel_with_a_struct_local_gets_a_spirv_module() {
    assert_valid_spirv_image("spirv_device_image_struct_local.vx", false, |_| {});
}

/// The flat code generator carries a program that borrows a tensor local, and
/// the kernel that contains the call still gets a SPIR-V image.
///
/// A tensor local given a new value in a function with a branch is kept in a
/// slot holding its memref. The flat emitter had no type for that slot as a call
/// argument, so it declined the whole module and the AST code generator took
/// over. The AST path can image this kernel today, which is why the image alone
/// would not notice the regression: what the decline costs is the shipping code
/// generator for every function in the module. So this checks that no decline
/// happened as well as that the image exists.
#[test]
fn a_borrowed_tensor_local_does_not_cost_the_module_its_device_images() {
    borrowed_tensor_keeps_its_device_image("spirv_device_image_borrowed_tensor_local.vx");
}

/// The same, for a tensor that a `match` takes out of an enum's payload. That
/// binding is a tensor local in a slot too.
#[test]
fn a_borrowed_enum_payload_tensor_does_not_cost_the_module_its_device_images() {
    borrowed_tensor_keeps_its_device_image(
        "spirv_device_image_borrowed_tensor_from_enum_payload.vx",
    );
}

fn borrowed_tensor_keeps_its_device_image(fixture: &str) {
    assert_valid_spirv_image(fixture, false, |stderr| {
        assert!(
            !stderr.contains("emit declined")
                && !stderr.contains("program outside the flat subset"),
            "borrowing a tensor in {fixture} took the whole module off the flat code generator; \
             stderr was:\n{stderr}"
        );
    });
}

/// The OpenCL.std instructions in a SPIR-V module, by their number in that
/// set, and the capabilities that the module declares.
fn opencl_instructions_and_capabilities(module: &[u8]) -> (Vec<u32>, Vec<u32>) {
    let words: Vec<u32> = module
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect();
    let (mut instructions, mut capabilities) = (Vec::new(), Vec::new());
    // The header is five words. Each instruction starts with its word count
    // and its opcode.
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        let opcode = words[at] & 0xffff;
        assert!(
            count > 0 && at + count <= words.len(),
            "a SPIR-V instruction runs past the end of the module"
        );
        let operands = &words[at + 1..at + count];
        match opcode {
            // OpCapability %capability
            17 => capabilities.push(operands[0]),
            // OpExtInst %type %result %set %instruction ...
            12 => instructions.push(operands[3]),
            _ => {}
        }
        at += count;
    }
    (instructions, capabilities)
}

/// A kernel that calls `exp`, `tanh` and other libm methods on `f32` gets a
/// SPIR-V module that computes them with the device's own functions. It needs
/// no `f64`, which Vx's libm computes in and the Arc does not have.
#[test]
fn math_methods_use_the_devices_own_functions() {
    let ir = emit_llvm("spirv_device_image_math_methods.vx");
    let payload = payload_bytes(&ir, "vx_npu_kernel_0");
    let has = |needle: &[u8]| payload.windows(needle.len()).any(|w| w == needle);
    assert!(has(b"format=spirv\0"), "the kernel has no SPIR-V image");
    let section = payload_section(&payload);
    let (instructions, capabilities) = opencl_instructions_and_capabilities(section);
    // OpenCL.std numbers: exp is 19 and tanh is 63.
    for (number, name) in [(19, "exp"), (63, "tanh")] {
        assert!(
            instructions.contains(&number),
            "the module does not use OpenCL's `{name}`. Its OpenCL.std instructions are {instructions:?}"
        );
    }
    // The Float64 capability is number 10.
    assert!(
        !capabilities.contains(&10),
        "the module needs `f64`. Its capabilities are {capabilities:?}"
    );
    match spirv_val(section) {
        Some(Ok(())) => {}
        Some(Err(report)) => panic!("spirv-val rejected the module:\n{report}"),
        None => println!("spirv-val is not installed, so the module was not validated"),
    }
}

/// Kernels that read and write 8-bit and 4-bit floats each get a SPIR-V module
/// that `spirv-val` accepts. LLVM has no type for these floats, so the image
/// must store them as integers.
#[test]
fn fp8_and_fp4_kernels_get_a_valid_spirv_module() {
    let ir = emit_llvm("spirv_device_image_fp8_and_fp4.vx");
    for kernel in ["vx_npu_kernel_0", "vx_npu_kernel_1"] {
        let payload = payload_bytes(&ir, kernel);
        let has = |needle: &[u8]| payload.windows(needle.len()).any(|w| w == needle);
        assert!(
            has(b"format=spirv\0"),
            "{kernel} has no SPIR-V image in its payload"
        );
        match spirv_val(payload_section(&payload)) {
            Some(Ok(())) => {}
            Some(Err(report)) => panic!("spirv-val rejected the module of {kernel}:\n{report}"),
            None => println!("spirv-val is not installed, so the module was not validated"),
        }
    }
}

/// The opcodes of a SPIR-V module, and the OpenCL.std instruction numbers of
/// its `OpExtInst`s.
fn opcodes_and_opencl_instructions(module: &[u8]) -> (Vec<u32>, Vec<u32>) {
    let words: Vec<u32> = module
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect();
    let (mut opcodes, mut opencl) = (Vec::new(), Vec::new());
    // The header is five words. Each instruction starts with its word count
    // and its opcode.
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        let opcode = words[at] & 0xffff;
        assert!(
            count > 0 && at + count <= words.len(),
            "a SPIR-V instruction runs past the end of the module"
        );
        opcodes.push(opcode);
        // OpExtInst %type %result %set %instruction ...
        if opcode == 12 {
            opencl.push(words[at + 4]);
        }
        at += count;
    }
    (opcodes, opencl)
}

/// A kernel that can fail an `assert` gets a SPIR-V module that reports it
/// through a flag: OpenCL's `printf`, then an atomic `or` into the flag. The
/// module calls no `puts` or `abort`, which no OpenCL device has, and only that
/// kernel's payload asks for the flag.
#[test]
fn a_kernel_with_an_assert_reports_it_through_a_flag() {
    let ir = emit_llvm("spirv_device_image_assert.vx");
    let payloads: Vec<Vec<u8>> = ["vx_npu_kernel_0", "vx_npu_kernel_1"]
        .iter()
        .map(|k| payload_bytes(&ir, k))
        .collect();
    let has = |payload: &[u8], needle: &[u8]| payload.windows(needle.len()).any(|w| w == needle);
    let flagged: Vec<&Vec<u8>> = payloads
        .iter()
        .filter(|p| has(p, b"assert_flag=1\0"))
        .collect();
    assert_eq!(
        flagged.len(),
        1,
        "one of the two kernels has an assert, so one payload should ask for the flag"
    );
    let payload = flagged[0];
    assert!(
        has(payload, b"format=spirv\0"),
        "the kernel has no SPIR-V image"
    );
    let section = payload_section(payload);
    for name in [&b"puts\0"[..], &b"abort\0"[..]] {
        assert!(
            !has(section, name),
            "the module names `{}`, which no OpenCL device has",
            String::from_utf8_lossy(&name[..name.len() - 1])
        );
    }
    let (opcodes, opencl) = opcodes_and_opencl_instructions(section);
    // OpenCL.std's printf is 184, and OpAtomicOr is 241.
    assert!(
        opencl.contains(&184),
        "the module does not print the message with `printf`"
    );
    assert!(
        opcodes.contains(&241),
        "the module does not set the flag with OpAtomicOr"
    );
    match spirv_val(section) {
        Some(Ok(())) => {}
        Some(Err(report)) => panic!("spirv-val rejected the module:\n{report}"),
        None => println!("spirv-val is not installed, so the module was not validated"),
    }
}

/// A program with `count` regions on a SPIR-V device. Every second region has an
/// `assert`, so its kernel is larger than the others.
fn kernels_of_two_sizes(count: usize) -> String {
    let mut program = String::from(
        r#"import core::num;

Memory CPU_DRAM {}
Memory DEV_HBM {
  within: Memory::CPU_DRAM, capacity: 40 GiB, bandwidth: 3 TB/s, managed: cached, scope: device
}
Topology Dev {
  arch: spirv64,
  memory: Memory::DEV_HBM,
  visible: [Memory::DEV_HBM],
  transfer Memory::CPU_DRAM -> Memory::DEV_HBM : 63 GB/s,
  transfer Memory::DEV_HBM -> Memory::CPU_DRAM : 63 GB/s
}

fn main() -> i32 {
  let mut a = unsafe { Tensor<f32, [8]>::uninit() };
  for i in 0..8 {
    a[i] = i as f32;
  }
  let ga = transfer(a, Memory::DEV_HBM);
"#,
    );
    let mut regions = String::new();
    let mut sums = String::from("  let mut sum = 0.0;\n");
    for k in 0..count {
        program += &format!(
            "  let mut g{k} = transfer(unsafe {{ Tensor<f32, [8]>::uninit() }}, Memory::DEV_HBM);\n"
        );
        let body = if k % 2 == 1 {
            format!(
                "assert(ga[i] >= 0.0, \"a negative input {k}\");\n      \
                 g{k}[i] = ga[i].clamp({k}.0, {k}.0 + 1.0);"
            )
        } else {
            format!("g{k}[i] = ga[i] - {k}.0;")
        };
        regions += &format!(
            "  spawn on(Topology::Dev) {{\n    for i in 0..8 {{\n      {body}\n    }}\n  }}\n"
        );
        sums +=
            &format!("  let o{k} = transfer(g{k}, Memory::CPU_DRAM);\n  sum = sum + o{k}[7];\n");
    }
    program + &regions + &sums + "  println!(\"{}\", sum);\n  return 0;\n}\n"
}

/// LLVM 22's SPIR-V backend kept the ids that it gave to the blocks of a kernel, by
/// the address of the kernel's `MachineFunction` (llvm/llvm-project#160613). A later
/// kernel at the same address took those ids, so its image defined an id twice. This
/// needs kernels of different sizes. Before the fix, about 85% of the compiles of
/// these 32 kernels had such an image, and each compile gave different images. So
/// three compiles must give the same images, and `spirv-val` must accept them.
#[test]
fn kernels_of_two_sizes_get_the_same_valid_spirv_images_in_each_compile() {
    const COUNT: usize = 32;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("kernels_of_two_sizes.vx");
    std::fs::write(&path, kernels_of_two_sizes(COUNT)).unwrap();
    let images = || -> Vec<Vec<u8>> {
        let ir = emit_llvm_of(&path);
        (0..COUNT)
            .map(|k| {
                let payload = payload_bytes(&ir, &format!("vx_npu_kernel_{k}"));
                assert!(
                    payload.windows(13).any(|w| w == b"format=spirv\0"),
                    "kernel {k} has no SPIR-V image"
                );
                payload_section(&payload).to_vec()
            })
            .collect()
    };
    let first = images();
    for (k, image) in first.iter().enumerate() {
        if let Some(Err(report)) = spirv_val(image) {
            panic!("spirv-val rejected the image of kernel {k}:\n{report}");
        }
    }
    for _ in 0..2 {
        let again = images();
        for k in 0..COUNT {
            assert!(
                again[k] == first[k],
                "the image of kernel {k} changed in another compile"
            );
        }
    }
}

/// An Intel GPU can run a kernel with 8, 16 or 32 lanes in a subgroup, and the lane
/// routines need 32. So the SPIR-V image of each kernel must ask the driver for 32.
/// When the compiler gives LLVM this size under a wrong name, LLVM reports no error
/// and the image asks for nothing.
#[test]
fn spirv_kernels_ask_for_32_lanes_in_a_subgroup() {
    // The four words of `OpExecutionMode %kernel SubgroupSize 32`: the length and the
    // opcode, the kernel, the mode, and the size.
    const OP_EXECUTION_MODE: u32 = (4 << 16) | 16;
    const SUBGROUP_SIZE: u32 = 35;
    let ir = emit_llvm("spirv_subgroups_sum_reverse_and_multiply_rows.vx");
    for k in 0..3 {
        let payload = payload_bytes(&ir, &format!("vx_npu_kernel_{k}"));
        let words: Vec<u32> = payload_section(&payload)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect();
        assert!(
            words
                .windows(4)
                .any(|w| w[0] == OP_EXECUTION_MODE && w[2..] == [SUBGROUP_SIZE, 32]),
            "the image of kernel {k} does not ask for 32 lanes in a subgroup"
        );
    }
}

/// The opcodes of the instructions in a SPIR-V module whose result type is an
/// 8-bit integer.
fn instructions_on_bytes(module: &[u8]) -> Vec<u32> {
    let words: Vec<u32> = module
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect();
    let mut bytes = std::collections::HashSet::new();
    let mut found = Vec::new();
    // The header is five words. Each instruction starts with its word count
    // and its opcode, and a result type comes first after that.
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        let opcode = words[at] & 0xffff;
        assert!(
            count > 0 && at + count <= words.len(),
            "a SPIR-V instruction runs past the end of the module"
        );
        let operands = &words[at + 1..at + count];
        match opcode {
            // OpTypeInt %result 8 %signedness
            21 if operands[1] == 8 => {
                bytes.insert(operands[0]);
            }
            _ if count > 2 && bytes.contains(&operands[0]) => found.push(opcode),
            _ => {}
        }
        at += count;
    }
    found
}

/// A kernel that compares `i4` values, converts them to `i32` and adds `u4`
/// values gets a SPIR-V module that computes them in 8 bits: it copies the
/// sign bit into the upper bits before a signed use, and it clears the upper
/// bits after a sum.
#[test]
fn four_bit_integers_are_computed_in_eight_bits() {
    let ir = emit_llvm("spirv_device_image_four_bit_integers.vx");
    let payload = payload_bytes(&ir, "vx_npu_kernel_0");
    let has = |needle: &[u8]| payload.windows(needle.len()).any(|w| w == needle);
    assert!(has(b"format=spirv\0"), "the kernel has no SPIR-V image");
    let section = payload_section(&payload);
    let on_bytes = instructions_on_bytes(section);
    assert!(
        on_bytes.contains(&195),
        "no OpShiftRightArithmetic on an 8-bit integer, so no `i4` value gets its sign. \
         The 8-bit instructions are {on_bytes:?}"
    );
    assert!(
        on_bytes.contains(&199),
        "no OpBitwiseAnd on an 8-bit integer, so no 4-bit value gets its upper bits cleared. \
         The 8-bit instructions are {on_bytes:?}"
    );
    match spirv_val(section) {
        Some(Ok(())) => {}
        Some(Err(report)) => panic!("spirv-val rejected the module:\n{report}"),
        None => println!("spirv-val is not installed, so the module was not validated"),
    }
}

/// A placed region that calls the runtime -- `print` inside the region -- also
/// reaches no device image, and now says so, naming the callee it could not
/// bring along (#1137).
///
/// A device kernel can call only what the device can run, and the runtime is
/// not that, so the region keeps the host path. The message names the callee
/// rather than the call, because that is the thing the author wrote.
#[test]
fn a_kernel_that_calls_the_runtime_says_it_runs_on_the_host() {
    let path = corpus("spirv_device_image_runtime_call.vx");
    let out = Command::new(env!("CARGO_BIN_EXE_vxc"))
        .arg(&path)
        .arg("--emit-llvm")
        .output()
        .unwrap_or_else(|e| panic!("could not run vxc: {e}"));
    assert!(
        out.status.success(),
        "the flat path failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let ir = String::from_utf8_lossy(&out.stdout);
    assert!(
        !ir.contains("format=spirv"),
        "a kernel that calls the runtime must have no SPIR-V image rather than \
         one that is wrong"
    );

    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("the call to 'vx_print_f32'") && stderr.contains("runs on the CPU"),
        "the compiler dropped this kernel's device copy without naming the \
         callee that kept it at home; stderr was:\n{stderr}"
    );
}

/// A `spirv64` region that ends in a number gets a `format=spirv` image. The
/// kernel stores the number in a buffer in device memory, so the region no
/// longer hands it back through a host stack slot, and the compiler does not
/// warn about one.
#[test]
fn a_spirv_region_that_ends_in_a_number_gets_an_image() {
    let path = corpus("spirv_region_that_ends_in_a_number_gets_an_image.vx");
    let out = Command::new(env!("CARGO_BIN_EXE_vxc"))
        .arg(&path)
        .arg("--emit-llvm")
        .output()
        .unwrap_or_else(|e| panic!("could not run vxc: {e}"));
    assert!(
        out.status.success(),
        "the flat path failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let ir = String::from_utf8_lossy(&out.stdout);
    assert!(
        ir.contains("format=spirv"),
        "a region that ends in a number must get a SPIR-V image"
    );
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains("host stack slot"),
        "a region that ends in a number does not use a host stack slot; stderr \
         was:\n{stderr}"
    );
}

/// A `spirv64` kernel that keeps a scratch array of its own, or copies a tensor
/// into a shared tile, gets no image, and the compile still succeeds: the
/// region runs on the host.
///
/// Both of these used to stop the compile with "cannot compile this device
/// kernel", which turned programs that run on the host into programs that do
/// not build. Their fixtures check the warning and the result. This is the
/// other half, that no image was written for either of them.
#[test]
fn a_kernel_the_spirv_path_cannot_image_still_compiles() {
    for (name, reason) in [
        (
            "spirv_device_image_local_array.vx",
            "it keeps a scratch buffer of its own",
        ),
        (
            "spirv_device_image_shared_tile.vx",
            "it hands a tensor to `memref.copy`",
        ),
    ] {
        let path = corpus(name);
        let out = Command::new(env!("CARGO_BIN_EXE_vxc"))
            .arg(&path)
            .arg("--emit-llvm")
            .output()
            .unwrap_or_else(|e| panic!("could not run vxc: {e}"));
        assert!(
            out.status.success(),
            "vxc failed on {name}, which runs on the host:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let ir = String::from_utf8_lossy(&out.stdout);
        assert!(
            !ir.contains("format=spirv"),
            "{name} must have no SPIR-V image rather than one that is wrong"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(reason) && stderr.contains("It will run on the host instead"),
            "the warning for {name} does not say why the region stays at \
             home; stderr was:\n{stderr}"
        );
    }
}

/// A `--legacy-codegen` compile of the same `spirv64` topology still gets no
/// image, and now says so out loud.
///
/// On the AST code generator, a loop in a `spirv64` region keeps its counter in a
/// stack slot, as on the flat code generator. The SPIR-V conversion cannot take a
/// branch that carries an `index` value, so before this the kernel ran on the host.
/// The kernels that get an image on the flat path get one here too. A `&mut Tensor`
/// parameter reaches the kernel as the tensor it holds, with no memory space.
#[test]
fn a_legacy_compiled_spirv_kernel_gets_a_spirv_module() {
    for name in [
        "spirv_device_image.vx",
        "spirv_device_image_loop_kernel.vx",
        "spirv_device_image_strided_row.vx",
        "spirv_device_image_struct_local.vx",
        "spirv_device_image_tensor_reference.vx",
    ] {
        assert_valid_spirv_image(name, true, |stderr| {
            assert!(
                !stderr.contains("cannot become a `spirv64` device image"),
                "{name}: the kernel runs on the host; stderr was:\n{stderr}"
            );
        });
    }
}

/// A kernel that reads, computes on and writes bf16 gets a SPIR-V module, with
/// no bf16 type in it. LLVM's SPIR-V backend stops the compiler on that type.
#[test]
fn a_bf16_kernel_gets_a_valid_spirv_module() {
    let ir = emit_llvm("spirv_device_image_bf16.vx");
    for kernel in ["vx_npu_kernel_0", "vx_npu_kernel_1"] {
        let payload = payload_bytes(&ir, kernel);
        let section = payload_section(&payload);
        assert_eq!(
            &section[..4],
            &[0x03, 0x02, 0x23, 0x07],
            "{kernel}: the section does not start with SPIR-V's magic number 0x07230203"
        );
        match spirv_val(section) {
            Some(Ok(())) => {}
            Some(Err(report)) => panic!("{kernel}: spirv-val rejected the module:\n{report}"),
            None => println!("spirv-val is not installed, so the module was not validated"),
        }
    }
}

/// The opcodes of the SPIR-V integer instructions that take a result type.
/// SPIR-V allows none of them on `bool`: `OpIAdd`, `OpISub`, `OpIMul`,
/// `OpUDiv`, `OpSDiv`, `OpUMod`, `OpSRem`, `OpSMod` and the three shifts.
const INTEGER_OPCODES: [u32; 11] = [128, 130, 132, 134, 135, 137, 138, 139, 194, 195, 196];

/// The opcode of each integer instruction in a SPIR-V module whose result is a
/// `bool` or a vector of `bool`.
fn integer_instructions_on_bool(module: &[u8]) -> Vec<u32> {
    let words: Vec<u32> = module
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect();
    let mut bools = std::collections::HashSet::new();
    let mut found = Vec::new();
    // The header is five words. Each instruction starts with its word count
    // and its opcode, and a result type comes first after that.
    let mut at = 5;
    while at < words.len() {
        let count = (words[at] >> 16) as usize;
        let opcode = words[at] & 0xffff;
        assert!(
            count > 0 && at + count <= words.len(),
            "a SPIR-V instruction runs past the end of the module"
        );
        let operands = &words[at + 1..at + count];
        match opcode {
            // OpTypeBool %result
            20 => {
                bools.insert(operands[0]);
            }
            // OpTypeVector %result %component %count
            23 if bools.contains(&operands[1]) => {
                bools.insert(operands[0]);
            }
            op if INTEGER_OPCODES.contains(&op) && bools.contains(&operands[0]) => found.push(op),
            _ => {}
        }
        at += count;
    }
    found
}

/// A kernel that does arithmetic on `i1` values gets a SPIR-V module with no
/// integer instruction on `bool`.
#[test]
fn one_bit_arithmetic_gets_a_valid_spirv_module() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/optimizations/pass/spirv_one_bit_arithmetic_becomes_logic.mlr");
    let out = Command::new(env!("CARGO_BIN_EXE_vx-opt"))
        .arg(&path)
        .arg("--vx-to-llvm")
        .output()
        .unwrap_or_else(|e| panic!("could not run vx-opt: {e}"));
    assert!(
        out.status.success(),
        "vx-opt --vx-to-llvm failed on {}:\n{}",
        path.display(),
        String::from_utf8_lossy(&out.stderr)
    );
    let ir = String::from_utf8_lossy(&out.stdout);
    let payload = payload_bytes(&ir, "bits");
    let section = payload_section(&payload);
    assert_eq!(
        &section[..4],
        &[0x03, 0x02, 0x23, 0x07],
        "the section does not start with SPIR-V's magic number 0x07230203"
    );
    assert_eq!(
        integer_instructions_on_bool(section),
        Vec::<u32>::new(),
        "the module has integer instructions on `bool`, which SPIR-V does not allow. `left` lists their opcodes"
    );
    match spirv_val(section) {
        Some(Ok(())) => {}
        Some(Err(report)) => panic!("spirv-val rejected the module:\n{report}"),
        None => println!("spirv-val is not installed, so the module was not validated"),
    }
}
