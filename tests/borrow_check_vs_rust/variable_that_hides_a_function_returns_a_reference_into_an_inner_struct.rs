// The Rust twin of variable_that_hides_a_function_returns_a_reference_into_an_inner_struct.vx.
struct R<'a> {
    p: &'a i64,
    n: i64,
}

fn get_p<'a>(q: &R<'a>) -> &'a i64 {
    return q.p;
}

fn get_n<'b>(q: &'b R) -> &'b i64 {
    return &q.n;
}

fn main() {
    let mut x2 = 1i64;
    let mut r4 = &x2;
    let get_p: for<'b, 'a> fn(&'b R<'a>) -> &'b i64 = get_n;
    let mut i9 = 0i64;
    while i9 < 2i64 {
        let mut q10 = R { p: &x2, n: 3i64 };
        r4 = get_p(&q10);
        i9 = i9 + 1i64;
    }
    println!("{}", *r4);
}
