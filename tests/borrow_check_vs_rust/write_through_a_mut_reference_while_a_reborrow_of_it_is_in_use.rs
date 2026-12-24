// The Rust twin of write_through_a_mut_reference_while_a_reborrow_of_it_is_in_use.vx.
fn main() {
    let mut x2 = 1i64;
    let m4 = &mut x2;
    let r5 = &*m4;
    *m4 = 3;
    println!("{}", *r5);
}
