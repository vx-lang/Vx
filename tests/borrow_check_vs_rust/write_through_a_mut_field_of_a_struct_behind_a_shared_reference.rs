// The Rust twin of write_through_a_mut_field_of_a_struct_behind_a_shared_reference.vx.
struct S<'a> {
    pointer: &'a mut i64,
}

fn a(s: &S) {
    *s.pointer += 1;
}

fn main() {
    let mut x = 1i64;
    let s = S { pointer: &mut x };
    a(&s);
}
