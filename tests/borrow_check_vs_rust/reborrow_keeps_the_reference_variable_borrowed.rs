// The Rust twin of reborrow_keeps_the_reference_variable_borrowed.vx.
fn main() {
    let mut x1 = 7i64;
    let mut x2 = 1i64;
    let mut m4 = &mut x2;
    let mut r5 = &*m4;
    m4 = &mut x1;
    println!("{}", *r5);
}
