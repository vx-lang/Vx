// The Rust twin of write_through_a_shared_reference_parameter_while_it_is_borrowed.vx.
fn f(x: &i64) {
    let g = &x;
    *x = 0;
    println!("{}", **g);
}

fn main() {
    let a = 1i64;
    f(&a);
}
