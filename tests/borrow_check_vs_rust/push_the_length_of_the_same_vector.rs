// The Rust twin of push_the_length_of_the_same_vector.vx.
fn main() {
    let mut v = vec![1usize];
    v.push(v.len());
    println!("{}", v.len());
}
