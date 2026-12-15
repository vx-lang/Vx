// The Rust twin of use_while_borrowed_as_mut_across_else.vx.
fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let mut y: i64 = 0;
    let a = &mut x;
    if k > 5 {
        y = 1;
    } else {
        y = x + 1;
    }
    *a = 4;
    x + y
}

fn main() {
    println!("{}", f(1));
}
