// The Rust twin of reference_to_a_field_of_an_inner_struct_outlives_the_loop.vx.
struct S {
    a: i64,
    b: i64,
}

struct R<'a> {
    p: &'a i64,
    n: i64,
}

fn get_n<'b>(q: &'b R) -> &'b i64 {
    return &q.n;
}

fn main() {
    let mut x2 = 1i64;
    let mut r4 = &x2;
    let mut s8 = S { a: 2i64, b: x2 };
    let mut i9 = 0i64;
    while i9 < 2i64 {
        let mut q10 = R { p: &s8.a, n: s8.b };
        r4 = get_n(&q10);
        i9 = i9 + 1i64;
    }
    println!("{}", *r4);
}
