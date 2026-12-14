// The Rust twin of make_a_closure_that_moves_a_vector_in_every_turn_of_a_loop.vx.
fn consume(v: Vec<i64>) -> usize {
    v.len()
}

fn repeated_move(x: Vec<i64>) {
    for _i in 0..10 {
        let f = || consume(x);
        println!("{}", f());
    }
}

fn main() {
    repeated_move(Vec::new());
}
