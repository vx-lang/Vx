// The Rust twin of borrow_ends_before_the_assignment_inside_else.vx.
fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let mut y: i64 = 0;
    if k > 5 {
        y = 1;
    } else {
        let a = &x;
        y = *a;
        x = 2;
    }
    x + y
}

fn main() {
    println!("{}", f(1));
}
