// The Rust twin of assign_while_borrowed.vx.
fn main() {
    let mut x = 1i64;
    let r = &x;
    x = 2;
    println!("{} {}", r, x);
}
