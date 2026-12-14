// The Rust twin of move_while_borrowed_inside_inner_block.vx.
struct S {
    v: i64,
}

fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let mut y: i64 = 0;
    if true {
        let s = S { v: 1 };
        let a = &s;
        let t = s;
        y = t.v;
        y = y + a.v;
    }
    x + y
}

fn main() {
    println!("{}", f(1));
}
