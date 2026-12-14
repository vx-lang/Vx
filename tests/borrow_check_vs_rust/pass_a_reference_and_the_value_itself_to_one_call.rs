// The Rust twin of pass_a_reference_and_the_value_itself_to_one_call.vx.
struct B {
    n: i64,
}

fn add(v: &i64, w: B) -> i64 {
    *v + w.n
}

fn main() {
    let a = B { n: 1 };
    println!("{}", add(&a.n, a));
}
