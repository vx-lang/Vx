// The Rust twin of assign_while_borrowed_inside_for.vx.
fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let mut y: i64 = 0;
    for _i in 0..2 {
        let a = &x;
        x = 2;
        y = *a;
    }
    x + y
}

fn main() {
    println!("{}", f(1));
}
