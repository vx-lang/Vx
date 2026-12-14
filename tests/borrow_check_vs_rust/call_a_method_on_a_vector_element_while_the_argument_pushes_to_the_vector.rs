// The Rust twin of call_a_method_on_a_vector_element_while_the_argument_pushes_to_the_vector.vx.
struct S {
    n: i64,
}

impl S {
    fn add(&self, k: i64) -> i64 {
        self.n + k
    }
}

fn main() {
    let mut v: Vec<S> = Vec::new();
    v.push(S { n: 1 });
    let r = v[0].add(if true {
        for _i in 0..1000 {
            v.push(S { n: 2 });
        }
        1
    } else {
        1
    });
    println!("{}", r);
}
