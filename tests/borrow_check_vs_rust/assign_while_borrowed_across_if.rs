// The Rust twin of assign_while_borrowed_across_if.vx.
fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let mut y: i64 = 0;
    let a = &x;
    if k > 0 {
        x = 2;
    }
    y = *a;
    x + y
}

fn main() {
    println!("{}", f(1));
}
