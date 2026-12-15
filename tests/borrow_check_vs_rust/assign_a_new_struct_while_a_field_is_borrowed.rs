// The Rust twin of assign_a_new_struct_while_a_field_is_borrowed.vx.
struct Point {
    x: i64,
    y: i64,
}

fn main() {
    let mut p = Point { x: 3, y: 4 };
    let q = &p.y;
    p = Point { x: 5, y: 7 };
    println!("{} {}", p.x, *q);
}
