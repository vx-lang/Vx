// The Rust twin of borrow_through_a_mut_reference_while_a_reborrow_of_it_is_in_use.vx.
fn foo3(t0: &mut &mut i64) {
    let t1 = &mut *t0;
    let p: &i64 = &**t0;
    **t1 = 22;
    println!("{}", *p);
}

fn main() {
    let mut x = 1i64;
    let mut r = &mut x;
    foo3(&mut r);
}
