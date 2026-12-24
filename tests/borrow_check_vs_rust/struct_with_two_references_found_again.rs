// The Rust twin of struct_with_two_references_found_again.vx.
struct R2<'a, 'b> {
    p: &'a i64,
    q: &'b i64,
}

fn first<'a, 'b>(a: &'a i64, b: &'b i64) -> &'a i64 {
    return a;
}

fn make_r2<'a, 'b>(x: &'a i64, y: &'b i64) -> R2<'a, 'b> {
    return R2 { p: x, q: y };
}

fn main() {
    let mut x1 = 8i64;
    let mut x2 = 4i64;
    let mut d7 = make_r2(&x2, &x1);
    let mut d8 = d7;
    let mut r9 = &*d8.q;
    x2 = *first(&x1, r9);
    println!("{}", *r9);
}
