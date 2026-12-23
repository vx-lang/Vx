// The Rust twin of struct_borrows_and_reads_one_vector.vx.
struct RV<'a> {
    p: &'a i64,
    n: usize,
}

fn main() {
    let mut v = Vec::<i64>::new();
    v.push(1i64);
    let mut q = RV { p: &v[0], n: v.len() };
    v.clear();
    println!("{} {}", *q.p, q.n);
}
