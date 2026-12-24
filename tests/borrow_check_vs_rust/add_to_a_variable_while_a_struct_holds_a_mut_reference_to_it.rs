// The Rust twin of add_to_a_variable_while_a_struct_holds_a_mut_reference_to_it.vx.
struct Wrap<'a> {
    w: &'a mut i64,
}

fn main() {
    let mut x = 22i64;
    let wrapper = Wrap { w: &mut x };
    x += 1;
    *wrapper.w += 1;
}
