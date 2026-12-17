// The Rust twin of assign_while_a_reference_through_a_reference_to_a_reference_is_in_use.vx.
fn flatten<'a, 'b>(x: &'a &'b i64) -> &'a i64 {
    x
}

fn main() {
    let mut x = 1i64;
    let y = &x;
    let z = &y;
    let w = flatten(z);
    x = 2;
    println!("{}", *w);
}
