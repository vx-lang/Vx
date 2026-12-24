// The Rust twin of assign_what_a_reference_copied_out_of_a_vector_points_at.vx.
fn main() {
    let mut x2 = 5i64;
    let mut w3 = Vec::<&i64>::new();
    w3.push(&x2);
    let r = w3[0];
    x2 = 1i64;
    println!("{}", *r);
}
