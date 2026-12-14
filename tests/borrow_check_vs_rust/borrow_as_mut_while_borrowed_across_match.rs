// The Rust twin of borrow_as_mut_while_borrowed_across_match.vx.
fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let mut y: i64 = 0;
    let a = &x;
    match k {
        1 => {
            let m = &mut x;
            *m = 3;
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
