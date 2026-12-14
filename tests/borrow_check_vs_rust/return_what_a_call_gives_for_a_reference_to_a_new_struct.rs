// The Rust twin of return_what_a_call_gives_for_a_reference_to_a_new_struct.vx.
struct T {
    n: i64,
}

fn gimme(x: &T) -> &i64 {
    &x.n
}

fn foo<'a>(x: &'a T) -> &'a i64 {
    let v = 22i64;
    gimme(&T { n: v })
}

fn main() {
    let t = T { n: 1 };
    println!("{}", *foo(&t));
}
