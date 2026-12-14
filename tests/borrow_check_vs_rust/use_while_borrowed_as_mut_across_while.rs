// The Rust twin of use_while_borrowed_as_mut_across_while.vx.
fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let mut y: i64 = 0;
    let a = &mut x;
    let mut i = 0;
    while i < k {
        y = x + 1;
        i = i + 1;
    }
    *a = 4;
    x + y
}

fn main() {
    println!("{}", f(1));
}
