// The Rust twin of two_borrows_as_mut_inside_while.vx.
fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let mut y: i64 = 0;
    let mut i = 0;
    while i < k {
        let a = &mut x;
        let m = &mut x;
        *m = 3;
        *a = 4;
        i = i + 1;
    }
    x + y
}

fn main() {
    println!("{}", f(1));
}
