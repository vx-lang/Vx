// The Rust twin of reference_to_an_inner_variable_not_used_later.vx.
fn main() {
    let mut x1 = 2i64;
    let mut x2 = 1i64;
    let mut r6 = &x1;
    if x2 + x1 > 0i64 {
        let mut x7 = 0i64;
        r6 = &x7;
    }
}
