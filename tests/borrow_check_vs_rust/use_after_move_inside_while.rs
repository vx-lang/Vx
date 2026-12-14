// The Rust twin of use_after_move_inside_while.vx.
struct S {
    v: i64,
}

fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let mut y: i64 = 0;
    let mut i = 0;
    while i < k {
        let s = S { v: 1 };
        let t = s;
        y = t.v;
        y = y + s.v;
        i = i + 1;
    }
    x + y
}

fn main() {
    println!("{}", f(1));
}
