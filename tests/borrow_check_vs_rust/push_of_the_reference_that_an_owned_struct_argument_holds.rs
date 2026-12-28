// The Rust twin of push_of_the_reference_that_an_owned_struct_argument_holds.vx.
struct R<'a> {
    p: &'a i64,
}

fn get_p<'a>(q: R<'a>) -> &'a i64 {
    return q.p;
}

fn main() {
    let mut x = 1i64;
    let mut v = Vec::<&i64>::new();
    v.push(get_p(R { p: &x }));
    x = 2i64;
    println!("{}", v.len());
}
