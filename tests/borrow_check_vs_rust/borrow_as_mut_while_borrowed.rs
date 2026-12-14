// The Rust twin of borrow_as_mut_while_borrowed.vx.
fn main() {
    let mut v = vec![1i64];
    let r = &v;
    v.push(2);
    println!("{}", r.len());
}
