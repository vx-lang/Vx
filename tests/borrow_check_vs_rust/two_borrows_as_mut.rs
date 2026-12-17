// The Rust twin of two_borrows_as_mut.vx.
fn main() {
    let mut x = 1i64;
    let a = &mut x;
    let b = &mut x;
    *a = 2;
    *b = 3;
}
