// The Rust twin of borrow_ends_at_its_last_use.vx.
fn main() {
    let mut x = 1i64;
    let m = &mut x;
    *m = 2;
    println!("{}", x);
}
