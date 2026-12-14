// The Rust twin of two_borrows_as_mut_inside_else.vx.
fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let mut y: i64 = 0;
    if k > 5 {
        y = 1;
    } else {
        let a = &mut x;
        let m = &mut x;
        *m = 3;
        *a = 4;
    }
    x + y
}

fn main() {
    println!("{}", f(1));
}
