// The Rust twin of assign_the_target_of_a_reborrow_after_the_reference_variable_gets_a_new_value.vx.
fn main() {
    let mut x1 = 7i64;
    let mut x2 = 1i64;
    let mut m4 = &mut x2;
    let r5 = &*m4;
    m4 = &mut x1;
    x2 = 5;
    println!("{}", *r5);
    println!("{}", *m4);
}
