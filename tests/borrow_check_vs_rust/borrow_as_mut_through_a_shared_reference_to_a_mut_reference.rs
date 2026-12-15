// The Rust twin of borrow_as_mut_through_a_shared_reference_to_a_mut_reference.vx.
fn foo4(t0: &&mut i64) {
    let x: &mut i64 = &mut **t0;
    *x += 1;
}

fn main() {
    let mut a = 1i64;
    let r = &mut a;
    foo4(&r);
}
