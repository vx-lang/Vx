// The Rust twin of mut_reference_gets_a_new_value_while_a_shared_reborrow_is_in_use.vx.
fn main() {
    let mut x1 = 7i64;
    let mut x2 = 1i64;
    let mut m4 = &mut x2;
    let mut r5 = &*m4;
    m4 = &mut x1;
    println!("{}", *r5);
}
