// The Rust twin of use_after_move_inside_if.vx.
struct S {
    v: i64,
}

fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let mut y: i64 = 0;
    if k > 0 {
        let s = S { v: 1 };
        let t = s;
        y = t.v;
        y = y + s.v;
    }
    x + y
}

fn main() {
    println!("{}", f(1));
}
