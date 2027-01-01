// The Rust twin of push_of_the_reference_that_a_returned_struct_argument_holds.vx.
struct R<'a> {
    p: &'a i64,
}

fn make_r<'a>(x: &'a i64) -> R<'a> {
    return R { p: x };
}

fn get_p<'a>(q: R<'a>) -> &'a i64 {
    return q.p;
}

fn main() {
    let mut x = 1i64;
    let mut v = Vec::<&i64>::new();
    v.push(get_p(make_r(&x)));
    x = 2i64;
    println!("{}", v.len());
}
