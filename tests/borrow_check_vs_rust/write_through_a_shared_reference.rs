// The Rust twin of write_through_a_shared_reference.vx.
fn set(r: &i64) {
    *r = 2;
}

fn main() {
    let x = 1i64;
    set(&x);
}
