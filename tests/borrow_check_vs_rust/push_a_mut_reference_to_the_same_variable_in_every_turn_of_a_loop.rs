// The Rust twin of push_a_mut_reference_to_the_same_variable_in_every_turn_of_a_loop.vx.
fn main() {
    let mut x = 1i64;
    let mut addr: Vec<&mut i64> = Vec::new();
    for _i in 0..3 {
        addr.push(&mut x);
    }
    println!("{}", addr.len());
}
