// The Rust twin of replace_the_mut_reference_in_a_field.vx.
struct M<'a> {
    m: &'a mut i64,
}

fn main() {
    let mut x2 = 9i64;
    let mut x3 = x2;
    let mut t7 = M { m: &mut x3 };
    t7.m = &mut x3;
}
