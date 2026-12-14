// The Rust twin of use_a_vector_in_a_closure_after_a_for_loop_moved_it.vx.
fn main() {
    let mut orig: Vec<i64> = Vec::new();
    orig.push(1);
    for x in orig {
        println!("{}", x);
    }
    let c = || orig.len();
    println!("{}", c());
}
