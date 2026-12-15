// The Rust twin of struct_with_two_references.vx.
struct Pair<'a, 'b> {
    x: &'a i64,
    y: &'b i64,
}

fn pick<'a, 'b>(a: &'a i64, b: &'b i64) -> Pair<'a, 'b> {
    Pair { x: a, y: b }
}

fn main() {
    let mut a = 1i64;
    let b = 2i64;
    let p = pick(&a, &b);
    let y = p.y;
    a = 5;
    println!("{} {}", y, a);
}
