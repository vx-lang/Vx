// The Rust twin of borrow_after_the_last_use_of_mut_in_one_statement.vx.
fn pick<'a>(c: bool, a: &'a i64, b: &'a i64) -> &'a i64 {
    if c {
        return a;
    }
    return b;
}

fn sum(a: &i64, b: &i64) -> i64 {
    return *a + *b;
}

fn main() {
    let mut x1 = 9i64;
    let mut x2 = 5i64;
    let mut x5 = sum(&x2, pick(x1 == 2i64, &x2, &x1));
    let mut m8 = &mut x2;
    let mut r9 = pick(x1 < 1i64, pick(*m8 == 5i64, &x5, &x1), &x2);
}
