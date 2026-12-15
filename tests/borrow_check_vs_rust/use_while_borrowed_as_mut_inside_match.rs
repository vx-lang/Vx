// The Rust twin of use_while_borrowed_as_mut_inside_match.vx.
fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let mut y: i64 = 0;
    match k {
        1 => {
            let a = &mut x;
            y = x + 1;
            *a = 4;
        }
        _ => {
            y = 1;
        }
    }
    x + y
}

fn main() {
    println!("{}", f(1));
}
