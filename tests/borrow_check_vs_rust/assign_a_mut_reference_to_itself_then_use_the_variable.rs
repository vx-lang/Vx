// The Rust twin of assign_a_mut_reference_to_itself_then_use_the_variable.vx.
fn main() {
    let mut x = 1i64;
    if true {
        let mut y = &mut x;
        y = y;
        *y = 2;
    }
    println!("{}", x);
}
