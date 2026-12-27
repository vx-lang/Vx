// The Rust twin of method_gets_a_mut_reference_field_of_its_receiver_as_a_shared_reference.vx.
struct M<'a> {
    p: &'a mut i64,
    n: i64,
}

impl<'a> M<'a> {
    fn set(&mut self, x: &i64) {
        self.n = *x;
    }
}

fn main() {
    let mut x1 = 8i64;
    let mut q4 = M { p: &mut x1, n: 0 };
    q4.set(q4.p);
}
