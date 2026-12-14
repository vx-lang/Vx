// The Rust twin of mut_reference_variable_gets_a_new_value_later.vx.
fn main() {
    let mut x2 = 9i64;
    let mut x3 = 2i64;
    let mut m7 = &mut x3;
    x3 = 8i64;
    m7 = &mut x2;
}
