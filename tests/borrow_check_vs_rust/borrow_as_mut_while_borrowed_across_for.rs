// The Rust twin of borrow_as_mut_while_borrowed_across_for.vx.
fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let mut y: i64 = 0;
    let a = &x;
    for _i in 0..2 {
        let m = &mut x;
        *m = 3;
    }
    y = *a;
    x + y
}

fn main() {
    println!("{}", f(1));
}
