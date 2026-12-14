// The Rust twin of assign_a_struct_that_a_closure_reads.vx.
struct P {
    n: i64,
}

fn main() {
    let mut x = P { n: 3 };
    let c2 = || x.n * 5;
    x = P { n: 5 };
    println!("{}", c2());
}
