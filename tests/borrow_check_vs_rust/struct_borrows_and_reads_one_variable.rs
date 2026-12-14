// The Rust twin of struct_borrows_and_reads_one_variable.vx.
struct R<'a> {
    p: &'a i64,
    n: i64,
}

fn main() {
    let mut x2 = 3i64;
    let mut q3 = R { p: &x2, n: x2 };
    let mut m4 = &mut x2;
    println!("{}", *q3.p);
}
