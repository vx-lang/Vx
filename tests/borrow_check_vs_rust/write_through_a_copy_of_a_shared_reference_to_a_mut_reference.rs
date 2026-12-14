// The Rust twin of write_through_a_copy_of_a_shared_reference_to_a_mut_reference.vx.
fn foo(t0: &&mut i64) {
    let t1 = t0;
    let p: &i64 = &**t0;
    **t1 = 22;
    println!("{}", *p);
}

fn main() {
    let mut x = 1i64;
    let r = &mut x;
    foo(&r);
}
