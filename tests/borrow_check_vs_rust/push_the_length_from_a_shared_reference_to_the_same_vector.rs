// The Rust twin of push_the_length_from_a_shared_reference_to_the_same_vector.vx.
fn main() {
    let mut v: Vec<usize> = Vec::new();
    v.push(0);
    let shared = &v;
    v.push(shared.len());
    println!("{}", v.len());
}
