// The Rust twin of match_moves_a_vector_out_of_an_option_in_every_turn_of_a_loop.vx.
fn main() {
    let maybe: Option<Vec<i64>> = Some(Vec::new());
    for _i in 0..3 {
        match maybe {
            Some(thing) => {
                println!("{}", thing.len());
            }
            None => {}
        }
    }
}
