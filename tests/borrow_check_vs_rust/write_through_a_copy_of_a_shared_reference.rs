// The Rust twin of write_through_a_copy_of_a_shared_reference.vx.
fn main() {
    let n = 16i64;
    let foo = &n;
    let bar = foo;
    *bar = 64;
}
