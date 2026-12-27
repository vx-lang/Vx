// The Rust twin of reference_copied_out_of_a_vector_before_a_push.vx.
fn main() {
    let mut x2 = 5i64;
    let mut y = 6i64;
    let mut w3 = Vec::<&i64>::new();
    w3.push(&x2);
    let r = w3[0];
    w3.push(&y);
    println!("{}", *r);
}
