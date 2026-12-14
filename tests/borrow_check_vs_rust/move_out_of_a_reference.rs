// The Rust twin of move_out_of_a_reference.vx.
struct S {
    v: i64,
}

fn get(r: &S) -> S {
    *r
}

fn main() {
    let a = S { v: 1 };
    let b = get(&a);
    println!("{}", b.v);
}
