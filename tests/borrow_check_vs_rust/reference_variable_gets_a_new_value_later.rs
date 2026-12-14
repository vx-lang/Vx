// The Rust twin of reference_variable_gets_a_new_value_later.vx.
fn bump(m: &mut i64) {
    *m = *m + 1i64;
}

fn main() {
    let mut x1 = 9i64;
    let mut r3 = &x1;
    bump(&mut x1);
    r3 = &x1;
}
