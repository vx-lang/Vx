// The Rust twin of use_after_move_across_match.vx.
struct S {
    v: i64,
}

fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let mut y: i64 = 0;
    let s = S { v: 1 };
    match k {
        1 => {
            let t = s;
            y = t.v;
        }
        _ => {
            y = 1;
        }
    }
    y = y + s.v;
    x + y
}

fn main() {
    println!("{}", f(1));
}
