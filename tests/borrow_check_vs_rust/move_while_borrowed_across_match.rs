// The Rust twin of move_while_borrowed_across_match.vx.
struct S {
    v: i64,
}

fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let mut y: i64 = 0;
    let s = S { v: 1 };
    let a = &s;
    match k {
        1 => {
            let t = s;
            y = t.v;
        }
        _ => {
            y = 1;
        }
    }
    y = y + a.v;
    x + y
}

fn main() {
    println!("{}", f(1));
}
