// The Rust twin of borrow_a_tuple_field_as_mut_while_it_is_borrowed.vx.
fn main() {
    let mut x = (1i64, 2i64);
    let a = &x.0;
    let b = &mut x.0;
    *b = 3;
    println!("{}", *a);
}
