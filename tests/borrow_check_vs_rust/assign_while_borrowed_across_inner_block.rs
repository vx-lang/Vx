// The Rust twin of assign_while_borrowed_across_inner_block.vx.
fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let mut y: i64 = 0;
    let a = &x;
    if true {
        x = 2;
    }
    y = *a;
    x + y
}

fn main() {
    println!("{}", f(1));
}
