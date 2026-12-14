// The Rust twin of borrow_a_field_after_moving_it.vx.
struct A {
    a: i64,
    b: Vec<i64>,
}

fn take(b: Vec<i64>) -> usize {
    b.len()
}

fn main() {
    let x = A { a: 1, b: Vec::new() };
    let m = take(x.b);
    let p = &x.b;
    println!("{} {} {}", m, p.len(), x.a);
}
