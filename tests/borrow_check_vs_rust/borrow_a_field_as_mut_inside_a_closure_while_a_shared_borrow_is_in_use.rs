// The Rust twin of borrow_a_field_as_mut_inside_a_closure_while_a_shared_borrow_is_in_use.vx.
struct Foo {
    x: i64,
}

fn main() {
    let mut foo = Foo { x: 1 };
    let this = &mut foo;
    let mut r = || {
        let p = &this.x;
        let q = &mut this.x;
        *q = 2;
        println!("{}", *p);
    };
    r();
}
