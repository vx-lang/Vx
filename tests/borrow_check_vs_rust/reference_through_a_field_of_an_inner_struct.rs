// The Rust twin of reference_through_a_field_of_an_inner_struct.vx.
struct S {
    a: i64,
    b: i64,
}

struct R<'a> {
    p: &'a i64,
    n: i64,
}

fn get_p<'a>(q: &R<'a>) -> &'a i64 {
    return q.p;
}

fn main() {
    let mut x2 = 1i64;
    let mut r4 = &x2;
    let mut s8 = S { a: 2i64, b: x2 };
    let mut i9 = 0i64;
    while i9 < 2i64 {
        let mut q10 = R { p: &s8.a, n: s8.b };
        r4 = get_p(&q10);
        i9 = i9 + 1i64;
    }
}
