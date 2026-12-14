// The Rust twin of struct_field_read_through_a_reference.vx.
struct S {
    a: i64,
    b: i64,
}

fn id<'a>(a: &'a i64) -> &'a i64 {
    return a;
}

fn main() {
    let mut x2 = 6i64;
    let mut s3 = S { a: 8i64, b: *id(&x2) };
    let mut m5 = &mut x2;
    println!("{}", s3.b);
}
