// The Rust twin of nested_call_gets_the_same_variable_twice.vx.
fn first<'a, 'b>(a: &'a i64, b: &'b i64) -> &'a i64 {
    return a;
}

fn main() {
    let mut x1 = 9i64;
    let mut x2 = 7i64;
    let mut r3 = first(first(&x1, &x2), &x1);
    x1 = x2;
    println!("{}", *r3);
}
