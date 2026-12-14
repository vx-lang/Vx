// The Rust twin of write_through_a_reference_that_unwrap_gives.vx.
fn main() {
    let zero = 0i64;
    let foo = Some(&zero).unwrap();
    *foo = 1;
}
