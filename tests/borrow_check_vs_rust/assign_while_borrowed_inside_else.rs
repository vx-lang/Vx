// The Rust twin of assign_while_borrowed_inside_else.vx.
fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let mut y: i64 = 0;
    if k > 5 {
        y = 1;
    } else {
        let a = &x;
        x = 2;
        y = *a;
    }
    x + y
}

fn main() {
    println!("{}", f(1));
}
