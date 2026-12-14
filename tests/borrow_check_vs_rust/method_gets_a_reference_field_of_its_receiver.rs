// The Rust twin of method_gets_a_reference_field_of_its_receiver.vx.
struct R<'a> {
    p: &'a i64,
    n: i64,
}

impl<'a> R<'a> {
    fn set(&mut self, x: &'a i64) {
        self.p = x;
    }
}

fn make_r<'a>(x: &'a i64) -> R<'a> {
    return R { p: x, n: 0i64 };
}

fn main() {
    let mut x1 = 8i64;
    let mut q4 = make_r(&x1);
    q4.set(q4.p);
}
