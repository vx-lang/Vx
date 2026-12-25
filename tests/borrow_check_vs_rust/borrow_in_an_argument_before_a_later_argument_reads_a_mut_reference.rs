// The Rust twin of borrow_in_an_argument_before_a_later_argument_reads_a_mut_reference.vx.
fn take(a: &i64, c: bool) -> i64 {
    return *a;
}

fn main() {
    let mut x2 = 5i64;
    let mut m8 = &mut x2;
    let mut n9 = take(&x2, *m8 == 5i64);
}
