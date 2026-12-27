// The Rust twin of read_a_reference_later_in_a_statement_before_a_new_value.vx.
fn bumpret(m: &mut i64) -> i64 {
    *m = *m + 1;
    *m
}

pub fn check() -> i64 {
    let mut x = 1i64;
    let y = 2i64;
    let mut r = &x;
    let z = bumpret(&mut x) + *r;
    r = &y;
    z + *r
}
