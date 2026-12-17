// The Rust twin of add_to_a_match_binding_without_mut.vx.
enum E {
    Foo(i64),
}

fn main() {
    match E::Foo(1) {
        E::Foo(x) => {
            x += 1;
            println!("{}", x);
        }
    }
}
