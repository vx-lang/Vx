// The Rust twin of struct_points_at_its_own_field.vx.
struct R<'a> {
    p: &'a i64,
    n: i64,
}

fn make_r<'a>(x: &'a i64) -> R<'a> {
    return R { p: x, n: 0i64 };
}

fn main() {
    let mut x3 = 2i64;
    let mut q7 = make_r(&x3);
    q7 = R { p: &q7.n, n: x3 };
}
