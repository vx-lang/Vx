// The Rust twin of inner_reference_variable_that_points_outside.vx.
fn main() {
    let mut x = 1i64;
    let mut y = 2i64;
    let mut r = &x;
    if true {
        let mut r2 = &y;
        r = r2;
    }
    println!("{}", *r);
}
