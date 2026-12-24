// The Rust twin of reference_held_by_an_inner_struct_points_at_a_variable_of_the_loop.vx.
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
    let mut i9 = 0i64;
    while i9 < 2i64 {
        let mut x11 = i9;
        let mut q10 = R { p: &x11, n: 3i64 };
        r4 = get_p(&q10);
        i9 = i9 + 1i64;
    }
    println!("{}", *r4);
}
