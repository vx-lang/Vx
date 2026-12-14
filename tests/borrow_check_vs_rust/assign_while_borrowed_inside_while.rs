// The Rust twin of assign_while_borrowed_inside_while.vx.
fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let mut y: i64 = 0;
    let mut i = 0;
    while i < k {
        let a = &x;
        x = 2;
        y = *a;
        i = i + 1;
    }
    x + y
}

fn main() {
    println!("{}", f(1));
}
