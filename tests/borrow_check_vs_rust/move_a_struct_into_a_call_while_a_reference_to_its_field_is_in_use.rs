// The Rust twin of move_a_struct_into_a_call_while_a_reference_to_its_field_is_in_use.vx.
struct S {
    v: i64,
}

fn free(x: S) {
    println!("{}", x.v);
}

fn foo(x: S) -> i64 {
    let y = &x.v;
    free(x);
    *y
}

fn main() {
    println!("{}", foo(S { v: 1 }));
}
