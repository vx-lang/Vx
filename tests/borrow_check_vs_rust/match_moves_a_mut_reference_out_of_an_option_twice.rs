// The Rust twin of match_moves_a_mut_reference_out_of_an_option_twice.vx.
fn main() {
    let mut x = 42i64;
    let opt = Some(&mut x);
    let a = match opt {
        Some(r) => r,
        None => panic!("none"),
    };
    let b = match opt {
        Some(r) => r,
        None => panic!("none"),
    };
    *a = 1;
    *b = 2;
    println!("{}", *a);
}
