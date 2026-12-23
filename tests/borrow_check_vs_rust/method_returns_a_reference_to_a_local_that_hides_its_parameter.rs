// The Rust twin of method_returns_a_reference_to_a_local_that_hides_its_parameter.vx.
struct Test {
    n: i64,
}

impl Test {
    fn bar(&self, x: &i64) -> &i64 {
        let x = 22i64;
        &x
    }
}

fn main() {
    let t = Test { n: 1 };
    let a = 1i64;
    println!("{} {}", *t.bar(&a), t.n);
}
