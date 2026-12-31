// The Rust twin of assign_a_reference_variable_while_a_reference_to_it_is_in_use.vx.
fn main() {
    let mut x1 = 7i64;
    let mut x2 = 1i64;
    let mut m4 = &mut x2;
    let r5 = &m4;
    m4 = &mut x1;
    println!("{}", **r5);
}
