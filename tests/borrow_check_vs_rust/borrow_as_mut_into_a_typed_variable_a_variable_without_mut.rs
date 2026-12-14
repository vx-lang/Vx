// The Rust twin of borrow_as_mut_into_a_typed_variable_a_variable_without_mut.vx.
fn main() {
    let x: i64 = 3;
    let y: &mut i64 = &mut x;
    *y = 5;
    println!("{}", *y);
}
