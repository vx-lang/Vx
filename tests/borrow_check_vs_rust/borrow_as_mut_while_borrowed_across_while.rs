// The Rust twin of borrow_as_mut_while_borrowed_across_while.vx.
fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let mut y: i64 = 0;
    let a = &x;
    let mut i = 0;
    while i < k {
        let m = &mut x;
        *m = 3;
        i = i + 1;
    }
    y = *a;
    x + y
}

fn main() {
    println!("{}", f(1));
}
