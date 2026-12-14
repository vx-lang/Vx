// The Rust twin of call_a_write_method_with_an_argument_from_another_write_method_of_self.vx.
struct Foo {
    n: i64,
}

impl Foo {
    fn foo(&mut self, k: i64) -> i64 {
        self.n = self.n + k;
        self.n
    }

    fn bar(&mut self) -> i64 {
        self.n = self.n + 1;
        self.n
    }

    fn baz(&mut self) -> i64 {
        self.foo(self.bar())
    }
}

fn main() {
    let mut f = Foo { n: 1 };
    println!("{}", f.baz());
}
