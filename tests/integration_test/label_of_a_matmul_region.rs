//! The compiler gives a `spawn` region the label `vx.kernel_kind = "matmul"` only when one call of
//! a matmul library can replace all of it. A Vx program cannot write each region here, so the
//! regions are MLIR, the form that the compiler gives a program before it makes machine code.
//! `tests/optimizations/pass/matmul_with_other_work_gets_no_label.vx` checks Vx programs.

use std::io::Write;
use std::process::{Command, Stdio};

/// Compiles a region that ends in `end`. The region can use these values:
/// - the tensors `%a`, `%b`, `%c`, `%d` and `%n`
/// - the numbers `%zero` and `%one`, the index `%i`, and the condition `%flag`
/// - the slots `%e`, `%f` and `%k`. A slot holds one tensor.
/// - `%g`, which holds a slot, and `%arr`, which holds four tensors
///
/// With `explicit`, `%a`, `%b`, `%c` and `%d` are in GPU memory that the host cannot read. The host
/// then cannot run a matmul that has no label, so the compiler reports an error.
fn compile(body: &str, end: &str, explicit: bool) -> Result<String, String> {
    let managed = if explicit { "explicit" } else { "cached" };
    let to_gpu = |to: &str, from: &str| {
        format!(
            "{to} = \"vx.transfer\"({from}) <{{target_topology = 500 : i32}}>
               {{managed = \"{managed}\", space = \"GPU_HBM\"}} : (memref<2x2xf32>) -> memref<2x2xf32>"
        )
    };
    let result_type = end
        .split_once(" : ")
        .map_or(String::new(), |(_, ty)| format!(" : {ty}"));
    let source = format!(
        "func.func @f(%host: memref<2x2xf32>, %e: memref<memref<2x2xf32>>,
                      %f: memref<memref<2x2xf32>>, %g: memref<memref<memref<2x2xf32>>>,
                      %arr: memref<4xmemref<2x2xf32>>, %flag: i1) {{
           {}
           {}
           {}
           {}
           %n = memref.alloc() : memref<2x2xf32>
           %k = memref.alloca() : memref<memref<2x2xf32>>
           memref.store %d, %k[] : memref<memref<2x2xf32>>
           vx.spawn topology(500) {{
             %zero = arith.constant 0.0 : f32
             %one = arith.constant 1.0 : f32
             %i = arith.constant 0 : index
             {body}
             {end}
           }} {{arch = \"nvptx64\"}}{result_type}
           return
         }}",
        to_gpu("%a", "%host"),
        to_gpu("%b", "%host"),
        to_gpu("%c", "%host"),
        to_gpu("%d", "%host"),
    );
    let mut vx_opt = Command::new(env!("CARGO_BIN_EXE_vx-opt"))
        .arg("--pass-pipeline=builtin.module(convert-vx-to-standard)")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("vx-opt starts");
    let mut input = vx_opt.stdin.take().expect("vx-opt has an input");
    input
        .write_all(source.as_bytes())
        .expect("vx-opt reads its input");
    drop(input);
    let output = vx_opt.wait_with_output().expect("vx-opt ends");
    if output.status.success() {
        Ok(String::from_utf8_lossy(&output.stdout).into_owned())
    } else {
        Err(String::from_utf8_lossy(&output.stderr).into_owned())
    }
}

/// The launch that the compiler makes for a region. The launch has the label, if there is one.
fn launch_of(what: &str, body: &str, end: &str, explicit: bool) -> String {
    let output = compile(body, end, explicit)
        .unwrap_or_else(|e| panic!("{what}, explicit = {explicit}: {e}"));
    let launch = output.lines().find(|line| line.contains("vx.launch"));
    launch
        .unwrap_or_else(|| panic!("no launch in\n{output}"))
        .to_string()
}

fn fill(value: &str, tensor: &str) -> String {
    format!("linalg.fill ins({value} : f32) outs({tensor} : memref<2x2xf32>)\n")
}

fn matmul(a: &str, result: &str) -> String {
    format!(
        "linalg.matmul ins({a}, %b : memref<2x2xf32>, memref<2x2xf32>) \
         outs({result} : memref<2x2xf32>)\n"
    )
}

/// `result = a @ b`, with the zero fill that the compiler writes before the matmul.
fn product(a: &str, result: &str) -> String {
    fill("%zero", result) + &matmul(a, result)
}

fn store(tensor: &str, slot: &str) -> String {
    format!("memref.store {tensor}, {slot}[] : memref<memref<2x2xf32>>\n")
}

fn load(tensor: &str, slot: &str) -> String {
    format!("{tensor} = memref.load {slot}[] : memref<memref<2x2xf32>>\n")
}

const NEW: &str = "%new = memref.alloc() : memref<2x2xf32>\n";
const OWN_SLOT: &str = "%own = memref.alloca() : memref<memref<2x2xf32>>\n";

/// The end of a region that gives no value.
const END: &str = "vx.yield";

/// The end of a region that gives the tensor `tensor`.
fn end_in(tensor: &str) -> String {
    format!("vx.yield {tensor} : memref<2x2xf32>")
}

/// Checks that a region is an error when its tensors are in GPU memory that the host cannot read.
fn assert_error_in_gpu_only_memory(what: &str, body: &str, end: &str) {
    match compile(body, end, true) {
        Ok(output) => panic!("{what}: no error, but\n{output}"),
        Err(e) => assert!(e.contains("cannot emit a device kernel"), "{what}: {e}"),
    }
}

#[test]
fn a_region_with_only_a_matmul_gets_the_label() {
    let into_c = product("%a", "%c");
    let into_new = NEW.to_string() + &product("%a", "%new");
    // The launch puts function parameters first, then other captures in order of first use.
    let roles = "a:1,b:2,out:0";
    let regions = [
        ("into %c", into_c.clone(), END.into(), roles, "buffer"),
        (
            "into a new tensor for %e",
            into_new.clone() + &store("%new", "%e"),
            END.into(),
            roles,
            "slot",
        ),
        (
            "%a comes from a slot that the region made",
            OWN_SLOT.to_string()
                + &store("%a", "%own")
                + &load("%x", "%own")
                + &product("%x", "%c"),
            END.into(),
            roles,
            "buffer",
        ),
        (
            "%a comes from a slot that the region made and kept",
            OWN_SLOT.to_string()
                + &store("%a", "%own")
                + "%unused = memref.cast %own : memref<memref<2x2xf32>> to memref<*xmemref<2x2xf32>>\n"
                + &load("%x", "%own")
                + &product("%x", "%c"),
            END.into(),
            "a:0,b:2,out:1",
            "buffer",
        ),
        (
            "the new tensor goes through a slot that the region made",
            OWN_SLOT.to_string()
                + &into_new
                + &store("%new", "%own")
                + &load("%x", "%own")
                + &store("%x", "%e"),
            END.into(),
            roles,
            "slot",
        ),
        // A region can also end in a tensor that the code around it already has.
        ("ends in %c", into_c.clone(), end_in("%c"), roles, "buffer"),
        (
            "ends in the tensor of %k",
            into_c.clone() + &load("%x", "%k"),
            end_in("%x"),
            roles,
            "buffer",
        ),
        (
            "ends in %d, through a slot that the region made",
            OWN_SLOT.to_string() + &store("%d", "%own") + &into_c + &load("%x", "%own"),
            end_in("%x"),
            roles,
            "buffer",
        ),
        (
            "into a new tensor for %e, and ends in the tensor of %k",
            into_new + &store("%new", "%e") + &load("%x", "%k"),
            end_in("%x"),
            roles,
            "slot",
        ),
    ];
    for (what, body, end, roles, out_kind) in regions {
        for explicit in [false, true] {
            let launch = launch_of(what, &body, &end, explicit);
            for text in [
                r#"vx.kernel_kind = "matmul""#.to_string(),
                format!(r#"vx.kernel_roles = "{roles}""#),
                format!(r#"vx.kernel_out_kind = "{out_kind}""#),
            ] {
                assert!(launch.contains(&text), "{what}: no {text} in {launch}");
            }
        }
    }
}

#[test]
fn a_region_that_is_not_one_plain_matmul_gets_no_label() {
    let into_c = product("%a", "%c");
    let into_new = NEW.to_string() + &product("%a", "%new");
    let regions = [
        ("no zero fill, so it adds to %c", matmul("%a", "%c")),
        ("a fill with 1", fill("%one", "%c") + &matmul("%a", "%c")),
        ("a fill of %d", fill("%zero", "%d") + &matmul("%a", "%c")),
        ("two fills", fill("%one", "%d") + &into_c),
        ("two matmuls", into_c.clone() + &matmul("%a", "%c")),
        (
            "a new tensor and no matmul",
            NEW.to_string() + &fill("%zero", "%new") + &store("%new", "%e"),
        ),
        ("a new tensor that nothing outside gets", into_new.clone()),
        (
            "a new tensor that is not the result",
            NEW.to_string() + &into_c + &store("%new", "%e"),
        ),
        (
            "two new tensors",
            "%other = memref.alloc() : memref<2x2xf32>\n".to_string()
                + &store("%other", "%f")
                + &into_new
                + &store("%new", "%e"),
        ),
        (
            "the result goes to two slots",
            into_new.clone() + &store("%new", "%f") + &store("%new", "%e"),
        ),
        (
            "a slot gets a tensor that is not the result",
            NEW.to_string() + &store("%d", "%f") + &product("%a", "%new") + &store("%new", "%e"),
        ),
        (
            "a slot gets %n, which the region did not make",
            product("%a", "%n") + &store("%n", "%e"),
        ),
        (
            "a store into a slot that the region reads from %g",
            "%s = memref.load %g[] : memref<memref<memref<2x2xf32>>>\n".to_string()
                + &store("%d", "%s")
                + &into_c,
        ),
        (
            "a tensor on the stack of the region",
            "%t = memref.alloca() : memref<2x2xf32>
             memref.store %one, %t[%i, %i] : memref<2x2xf32>\n"
                .to_string()
                + &into_c,
        ),
        (
            "a matmul of a part of a tensor",
            "%part = memref.reinterpret_cast %d to offset: [0], sizes: [2, 2], strides: [2, 1]
               : memref<2x2xf32> to memref<2x2xf32>\n"
                .to_string()
                + &product("%part", "%c"),
        ),
        (
            "a matmul that runs only if %flag is true",
            "cf.cond_br %flag, ^yes, ^end\n^yes:\n".to_string() + &into_c + "cf.br ^end\n^end:\n",
        ),
        (
            "a matmul, and then a store that runs only if %flag is true",
            into_c.clone()
                + "cf.cond_br %flag, ^yes, ^end\n^yes:
                   memref.store %one, %d[%i, %i] : memref<2x2xf32>
                   cf.br ^end\n^end:\n",
        ),
        (
            "the result goes to one place of %arr",
            into_new.clone() + "memref.store %new, %arr[%i] : memref<4xmemref<2x2xf32>>\n",
        ),
        (
            "an assert of the program",
            "%no = arith.cmpf oeq, %zero, %one : f32
             cf.assert %no, \"stop\"\n"
                .to_string()
                + &into_c,
        ),
    ];
    for (what, body) in regions {
        let launch = launch_of(what, &body, END, false);
        assert!(!launch.contains("vx.kernel_kind"), "{what}: {launch}");
        // Without a matmul, the GPU can run the region itself.
        if body.contains("linalg.matmul") {
            assert_error_in_gpu_only_memory(what, &body, END);
        }
    }
}

/// A matmul library gives back no value. So a region that ends in a value that it made, or in one
/// that the compiler cannot read before the region, gets no label.
#[test]
fn a_matmul_region_that_must_give_back_a_value_gets_no_label() {
    let into_c = product("%a", "%c");
    let into_new = NEW.to_string() + &product("%a", "%new");
    for (what, body, end) in [
        (
            "ends in a number",
            into_c.clone(),
            "vx.yield %one : f32".to_string(),
        ),
        ("ends in the new tensor", into_new.clone(), end_in("%new")),
        (
            "ends in the new tensor, which %k also gets",
            into_new.clone() + &store("%new", "%k"),
            end_in("%new"),
        ),
        (
            "ends in the tensor of the slot that got the result",
            into_new + &store("%new", "%k") + &load("%x", "%k"),
            end_in("%x"),
        ),
        (
            "ends in the tensor of a slot parameter",
            into_c.clone() + &load("%x", "%e"),
            end_in("%x"),
        ),
        (
            "ends in the tensor of %k, and also uses %k in a cast",
            "%unused = memref.cast %k : memref<memref<2x2xf32>> to memref<*xmemref<2x2xf32>>\n"
                .to_string()
                + &into_c
                + &load("%x", "%k"),
            end_in("%x"),
        ),
    ] {
        let launch = launch_of(what, &body, &end, false);
        assert!(!launch.contains("vx.kernel_kind"), "{what}: {launch}");
        assert_error_in_gpu_only_memory(what, &body, &end);
    }
}

/// The compiler removes code that has no effect, but only after it looks for this error.
#[test]
fn work_with_no_effect_next_to_a_matmul_is_still_an_error_in_gpu_only_memory() {
    let into_c = product("%a", "%c");
    for (what, work) in [
        (
            "reads an element",
            "%x = memref.load %d[%i, %i] : memref<2x2xf32>\n",
        ),
        ("an empty if", "scf.if %flag {\n}\n"),
        (
            "a new tensor with no use",
            "%new = memref.alloc() : memref<2x2xf32>\n",
        ),
    ] {
        let body = work.to_string() + &into_c;
        assert!(compile(&body, END, false).is_ok(), "{what} must compile");
        assert_error_in_gpu_only_memory(what, &body, END);
    }
}

/// A Vx region gives back at most one value, so only MLIR can have this region.
#[test]
fn a_matmul_region_that_ends_in_two_tensors_is_an_error_in_gpu_only_memory() {
    assert_error_in_gpu_only_memory(
        "ends in two tensors",
        &product("%a", "%c"),
        "vx.yield %a, %b : memref<2x2xf32>, memref<2x2xf32>",
    );
}
