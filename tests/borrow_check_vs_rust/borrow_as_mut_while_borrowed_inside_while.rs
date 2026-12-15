// The Rust twin of borrow_as_mut_while_borrowed_inside_while.vx.
fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let mut y: i64 = 0;
    let mut i = 0;
    while i < k {
        let a = &x;
        let m = &mut x;
        *m = 3;
        y = *a;
        i = i + 1;
    }
    x + y
}

fn main() {
    println!("{}", f(1));
}
