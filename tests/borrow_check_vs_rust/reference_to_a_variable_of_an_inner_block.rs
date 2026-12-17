// The Rust twin of reference_to_a_variable_of_an_inner_block.vx.
fn main() {
    let w = 1i64;
    let mut r = &w;
    if true {
        let x = 5i64;
        r = &x;
    }
    println!("{}", r);
}
