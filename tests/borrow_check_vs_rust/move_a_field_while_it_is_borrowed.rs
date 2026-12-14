// The Rust twin of move_a_field_while_it_is_borrowed.vx.
struct A {
    a: i64,
    b: Vec<i64>,
}

fn take(b: Vec<i64>) -> usize {
    b.len()
}

fn main() {
    let x = A { a: 1, b: Vec::new() };
    let p = &x.b;
    let n = take(x.b);
    println!("{} {} {}", n, p.len(), x.a);
}
