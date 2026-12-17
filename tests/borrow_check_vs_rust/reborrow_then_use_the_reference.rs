// The Rust twin of reborrow_then_use_the_reference.vx.
fn main() {
    let mut x = 1i64;
    let m = &mut x;
    let n = &mut *m;
    *n = 2;
    *m = 3;
    println!("{}", x);
}
