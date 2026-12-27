// The Rust twin of assign_a_struct_after_pushing_the_reference_it_holds.vx.
struct R<'a> {
    p: &'a i64,
    n: i64,
}

fn get_p<'a>(q: &R<'a>) -> &'a i64 {
    return q.p;
}

fn main() {
    let mut x2 = 7i64;
    let mut x3 = 3i64;
    let mut q5 = R { p: &x3, n: 1i64 };
    let mut w4 = Vec::<&i64>::new();
    w4.push(get_p(&q5));
    q5 = R { p: &x2, n: 2i64 };
    println!("{} {}", w4.len(), q5.n);
}
