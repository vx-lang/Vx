// The Rust twin of struct_holds_a_reference_to_the_variable_it_reads_a_number_from.vx.
struct S<'a> {
    r: &'a i64,
    n: i64,
}

fn id<'a>(a: &'a i64) -> &'a i64 {
    return a;
}

fn main() {
    let mut x2 = 6i64;
    let mut s3 = S { r: &x2, n: *id(&x2) };
    let mut m5 = &mut x2;
    *m5 = 1i64;
    println!("{} {}", *s3.r, s3.n);
}
