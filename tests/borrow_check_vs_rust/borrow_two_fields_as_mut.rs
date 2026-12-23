// The Rust twin of borrow_two_fields_as_mut.vx.
struct P {
    a: i64,
    b: i64,
}

fn main() {
    let mut p = P { a: 1, b: 2 };
    let x = &mut p.a;
    let y = &mut p.b;
    *x = 3;
    *y = 4;
    println!("{} {}", p.a, p.b);
}
