// The Rust twin of borrow_ends_before_the_assignment_inside_inner_block.vx.
fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let mut y: i64 = 0;
    if true {
        let a = &x;
        y = *a;
        x = 2;
    }
    x + y
}

fn main() {
    println!("{}", f(1));
}
