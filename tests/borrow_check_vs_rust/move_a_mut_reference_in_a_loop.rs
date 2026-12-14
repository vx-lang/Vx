// The Rust twin of move_a_mut_reference_in_a_loop.vx.
fn main() {
    let mut x3 = 7i64;
    let mut m4 = &mut x3;
    let mut i5 = 0i64;
    while i5 < 2i64 {
        let mut m6 = m4;
        i5 = i5 + 1i64;
    }
}
