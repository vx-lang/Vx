// The Rust twin of move_a_mut_reference_while_a_reborrow_of_it_is_in_use.vx.
fn foo(t0: &mut i64) {
    let p: &i64 = &*t0;
    let t1 = t0;
    *t1 = 22;
    println!("{}", *p);
}

fn main() {
    let mut x = 1i64;
    foo(&mut x);
}
