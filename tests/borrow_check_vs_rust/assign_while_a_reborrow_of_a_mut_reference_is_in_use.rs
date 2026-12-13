// The Rust twin of assign_while_a_reborrow_of_a_mut_reference_is_in_use.vx.
fn main() {
    let mut a = 3i64;
    let b = &mut a;
    let c = &*b;
    a = 4;
    println!("{}", *c);
    *b = 5;
}
