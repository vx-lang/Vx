// The Rust twin of a_call_argument_gives_a_reference_to_a_variable_of_its_own_branch.vx.
struct T {
    n: i64,
}

fn gimme(x: &T) -> &i64 {
    &x.n
}

fn main() {
    let w = T { n: 1 };
    let x = gimme(if true {
        let v = T { n: 22 };
        &v
    } else {
        &w
    });
    println!("{}", *x);
}
