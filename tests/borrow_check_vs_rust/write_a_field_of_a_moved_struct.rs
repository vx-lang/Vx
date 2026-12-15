// The Rust twin of write_a_field_of_a_moved_struct.vx.
struct S {
    a: i64,
    b: i64,
}

fn take(s: S) -> i64 {
    return s.a;
}

fn main() {
    let mut x1 = 2i64;
    let mut s6 = S { a: x1, b: x1 };
    s6.b = take(s6);
}
