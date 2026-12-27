// The Rust twin of method_of_a_dereferenced_call_result_keeps_the_struct_borrowed.vx.
struct S {
    a: i64,
    b: i64,
}

impl S {
    fn get_a(self: &S) -> &i64 {
        return &self.a;
    }
}

fn id(s: &S) -> &S {
    return s;
}

fn main() {
    let mut s = S { a: 1i64, b: 2i64 };
    let r = (*id(&s)).get_a();
    s.a = 5i64;
    println!("{}", *r);
}
