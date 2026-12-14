// The Rust twin of move_a_vector_that_a_closure_reads.vx.
fn main() {
    let x: Vec<i64> = Vec::new();
    let f = || x.len();
    let y = x;
    println!("{} {}", f(), y.len());
}
