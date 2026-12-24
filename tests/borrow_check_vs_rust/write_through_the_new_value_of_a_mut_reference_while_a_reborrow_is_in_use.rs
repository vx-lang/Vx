// The Rust twin of write_through_the_new_value_of_a_mut_reference_while_a_reborrow_is_in_use.vx.
fn main() {
    let mut x1 = 7i64;
    let mut x2 = 1i64;
    let mut m4 = &mut x2;
    let r5 = &*m4;
    m4 = &mut x1;
    *m4 = 4;
    println!("{}", *r5);
}
