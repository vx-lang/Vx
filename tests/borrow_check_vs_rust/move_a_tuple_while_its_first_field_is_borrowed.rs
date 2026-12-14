// The Rust twin of move_a_tuple_while_its_first_field_is_borrowed.vx.
fn main() {
    let x: (Vec<i64>, i64) = (Vec::new(), 2);
    let r = &x.0;
    let y = x;
    println!("{} {}", r.len(), y.1);
}
