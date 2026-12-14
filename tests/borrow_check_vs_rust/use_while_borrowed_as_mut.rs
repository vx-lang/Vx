// The Rust twin of use_while_borrowed_as_mut.vx.
fn main() {
    let mut x = 1i64;
    let m = &mut x;
    let y = x + 1;
    *m = 2;
    println!("{}", y);
}
