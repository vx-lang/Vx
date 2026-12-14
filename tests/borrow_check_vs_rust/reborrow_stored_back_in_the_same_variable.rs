// The Rust twin of reborrow_stored_back_in_the_same_variable.vx.
fn main() {
    let mut x1 = 0i64;
    let mut r4 = &x1;
    r4 = &*r4;
    r4 = &*r4;
    println!("{}", *r4);
}
