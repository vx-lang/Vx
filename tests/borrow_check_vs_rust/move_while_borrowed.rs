// The Rust twin of move_while_borrowed.vx.
struct S {
    v: i64,
}

fn main() {
    let a = S { v: 1 };
    let r = &a;
    let b = a;
    println!("{} {}", r.v, b.v);
}
