// The Rust twin of a_closure_borrows_as_mut_through_a_shared_reference_parameter.vx.
fn set(x: &mut i64) {
    *x = 4;
}

fn a(x: &i64) {
    let mut c1 = || set(&mut *x);
    c1();
}

fn main() {
    let n = 1i64;
    a(&n);
}
