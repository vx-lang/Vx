// The Rust twin of match_moves_a_mut_reference_out_of_an_option_in_every_turn_of_a_loop.vx.
fn main() {
    let mut x = 42i64;
    let opt = Some(&mut x);
    for _i in 0..5 {
        match opt {
            Some(r) => {
                *r = *r + 1;
            }
            None => {}
        }
    }
}
