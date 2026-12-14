// The Rust twin of match_on_an_enum_while_a_mut_borrow_of_it_is_in_use.vx.
enum Foo {
    A(i64),
    B,
}

fn main() {
    let mut foo = Foo::B;
    let p = &mut foo;
    let n = match foo {
        Foo::A(x) => x,
        Foo::B => 1,
    };
    *p = Foo::A(2);
    println!("{}", n);
}
