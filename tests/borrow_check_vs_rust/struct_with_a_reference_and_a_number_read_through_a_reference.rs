// The Rust twin of struct_with_a_reference_and_a_number_read_through_a_reference.vx.
struct S<'a> {
    r: &'a i64,
    n: i64,
}

fn id<'a>(a: &'a i64) -> &'a i64 {
    return a;
}

fn main() {
    let mut x2 = 6i64;
    let mut y = 7i64;
    let mut s3 = S { r: &y, n: *id(&x2) };
    let mut m5 = &mut x2;
    *m5 = 1i64;
    println!("{} {}", *s3.r, s3.n);
}
