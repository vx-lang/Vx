// The Rust twin of call_reads_a_number_through_a_reference_then_borrows_it_as_mut.vx.
fn id(a: &i64) -> &i64 {
    return a;
}

fn take(a: i64, b: &mut i64) -> i64 {
    return a + *b;
}

fn main() {
    let mut x2 = 6i64;
    take(*id(&x2), &mut x2);
    println!("{}", take(*id(&x2), &mut x2));
}
