// The Rust twin of push_to_a_vector_after_a_for_loop_moved_it.vx.
fn main() {
    let mut letters: Vec<i64> = Vec::new();
    letters.push(1);
    for l in letters {
        println!("{}", l);
    }
    letters.push(2);
}
