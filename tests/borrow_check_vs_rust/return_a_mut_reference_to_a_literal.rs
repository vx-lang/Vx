// The Rust twin of return_a_mut_reference_to_a_literal.vx.
fn bar<'a>() -> &'a mut i64 {
    &mut 4
}

fn main() {
    *bar() = 5;
}
