// The Rust twin of assign_a_reference_variable_after_copying_it_through_a_borrow.vx.
fn main() {
    let mut x = 5i64;
    let mut y = 6i64;
    let mut a = &x;
    let r = *&a;
    a = &y;
    println!("{} {}", *r, *a);
}
