// The Rust twin of push_of_the_reference_that_a_struct_holds.vx.
struct R<'a> {
    p: &'a i64,
    n: i64,
}

fn get_p<'a>(q: &R<'a>) -> &'a i64 {
    return q.p;
}

fn main() {
    let mut x3 = 3i64;
    let mut q5 = R { p: &x3, n: 1i64 };
    let mut w4 = Vec::<&i64>::new();
    w4.push(get_p(&q5));
    x3 = (w4.len() as i64);
    println!("{}", w4.len());
}
