// The Rust twin of push_to_a_vector_inside_a_for_loop_over_it.vx.
fn main() {
    let mut v: Vec<i64> = Vec::new();
    v.push(1);
    for x in v.iter() {
        v.push(*x);
    }
}
