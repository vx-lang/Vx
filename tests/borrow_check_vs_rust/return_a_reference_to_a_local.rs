// The Rust twin of return_a_reference_to_a_local.vx.
fn dangle<'a>() -> &'a i64 {
    let x = 5i64;
    &x
}

fn main() {
    println!("{}", dangle());
}
