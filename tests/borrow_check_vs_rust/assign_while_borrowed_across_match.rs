// The Rust twin of assign_while_borrowed_across_match.vx.
fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let mut y: i64 = 0;
    let a = &x;
    match k {
        1 => {
            x = 2;
        }
        _ => {
            y = 1;
        }
    }
    y = *a;
    x + y
}

fn main() {
    println!("{}", f(1));
}
