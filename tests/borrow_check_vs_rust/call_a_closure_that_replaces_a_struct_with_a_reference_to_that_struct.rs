// The Rust twin of call_a_closure_that_replaces_a_struct_with_a_reference_to_that_struct.vx.
struct Foo {
    items: Vec<i64>,
}

fn main() {
    let mut ptr = Foo { items: Vec::new() };
    ptr.items.push(1);
    let mut test = |foo: &Foo| {
        ptr = Foo { items: Vec::new() };
        println!("{}", foo.items.len());
    };
    test(&ptr);
}
