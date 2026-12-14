// The Rust twin of make_a_closure_that_reads_a_struct_while_another_closure_changes_it.vx.
struct P {
    n: i64,
}

fn main() {
    let mut x = P { n: 3 };
    let mut c1 = || {
        x.n = 4;
    };
    let c2 = || x.n * 5;
    c1();
    println!("{}", c2());
}
