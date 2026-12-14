// The Rust twin of change_through_a_mut_field_while_a_struct_from_a_call_reborrows_it.vx.
struct S<'a> {
    pointer: &'a mut i64,
}

fn copy_borrowed_ptr<'a>(p: &'a mut S<'a>) -> S<'a> {
    S { pointer: &mut *p.pointer }
}

fn main() {
    let mut x = 1i64;
    let mut y = S { pointer: &mut x };
    let z = copy_borrowed_ptr(&mut y);
    *y.pointer += 1;
    *z.pointer += 1;
}
