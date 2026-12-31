// The Rust twin of read_a_reference_after_an_if_mutates_its_target_before_a_new_value.vx.
fn bump(m: &mut i64) {
    *m = *m + 1;
}

pub fn check(c: bool) -> i64 {
    let mut x = 1i64;
    let y = 2i64;
    let mut r = &x;
    let z = (if c {
        bump(&mut x);
        1i64
    } else {
        2i64
    }) + *r;
    r = &y;
    z + *r
}
