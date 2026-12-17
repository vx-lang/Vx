// The Rust twin of assign_what_a_reference_copied_through_a_borrow_points_at.vx.
fn main() {
    let mut x = 5i64;
    let a = &x;
    let r = *&a;
    x = 1i64;
    println!("{}", *r);
}
