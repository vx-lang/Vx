// The Rust twin of pass_a_struct_as_mut_to_its_own_write_method.vx.
struct Foo {
    n: i64,
}

impl Foo {
    fn method(&mut self, foo: &mut Foo) {
        foo.n = self.n + 1;
    }
}

fn main() {
    let mut foo = Foo { n: 1 };
    foo.method(&mut foo);
}
