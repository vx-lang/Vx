// The Rust twin of call_argument_stores_a_reference_into_its_returned_struct.vx.
struct W<'a> {
    p: &'a i64,
}

fn keep2<'a, 'b>(w: &'b mut W<'a>, v: &'a i64) -> &'b mut W<'a> {
    w.p = v;
    w
}

fn outer(w: &mut W<'_>, n: i64) -> i64 {
    *w.p + n
}

fn bumpret(m: &mut i64) -> i64 {
    *m = *m + 1;
    *m
}

pub fn check() -> i64 {
    let z = 1i64;
    let mut y = 2i64;
    let m = &y;
    outer(keep2(&mut W { p: &z }, m), bumpret(&mut y))
}
