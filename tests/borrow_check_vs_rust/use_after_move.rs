// The Rust twin of use_after_move.vx.
struct S {
    v: i64,
}

fn take(s: S) -> i64 {
    s.v
}

fn main() {
    let a = S { v: 1 };
    let n = take(a);
    println!("{} {}", n, a.v);
}
