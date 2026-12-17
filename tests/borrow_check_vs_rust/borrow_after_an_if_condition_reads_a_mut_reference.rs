// The Rust twin of borrow_after_an_if_condition_reads_a_mut_reference.vx.
fn pick<'a>(c: bool, a: &'a i64, b: &'a i64) -> &'a i64 {
    if c {
        return a;
    }
    return b;
}

fn main() {
    let mut x1 = 9i64;
    let mut x2 = 5i64;
    let mut m8 = &mut x2;
    let mut r9 = pick(true, if *m8 == 5i64 { &x1 } else { &x1 }, &x2);
    println!("{}", *r9);
}
