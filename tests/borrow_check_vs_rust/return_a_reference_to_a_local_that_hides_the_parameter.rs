// The Rust twin of return_a_reference_to_a_local_that_hides_the_parameter.vx.
fn foo(x: &i64) -> &i64 {
    let x = 22i64;
    &x
}

fn main() {
    let a = 1i64;
    println!("{}", *foo(&a));
}
