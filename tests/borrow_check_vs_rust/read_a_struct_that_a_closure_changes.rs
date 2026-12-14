// The Rust twin of read_a_struct_that_a_closure_changes.vx.
struct P {
    n: i64,
}

fn main() {
    let mut x = P { n: 1 };
    let mut f = || {
        x.n = 0;
    };
    let y = x.n;
    f();
    println!("{}", y);
}
