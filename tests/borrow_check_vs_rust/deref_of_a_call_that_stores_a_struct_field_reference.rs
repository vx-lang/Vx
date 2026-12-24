// The Rust twin of deref_of_a_call_that_stores_a_struct_field_reference.vx.
struct W<'a> {
    p: &'a i64,
}

fn get_p<'a>(w: &W<'a>) -> &'a i64 {
    w.p
}

fn keep5<'a, 'b>(s: &'b mut &'a i64, v: &'a i64) -> &'b mut &'a i64 {
    *s = v;
    s
}

pub fn check() -> i64 {
    let mut x = 1i64;
    let z = 5i64;
    let mut s = &z;
    let c = *keep5(&mut s, get_p(&W { p: &x }));
    x = 7i64;
    *c
}
