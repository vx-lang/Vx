// The Rust twin of method_gets_a_reference_field_of_its_receiver_and_a_mut_borrow_of_its_target.vx.
struct R<'a> {
    p: &'a i64,
    n: i64,
}

impl<'a> R<'a> {
    fn set(&mut self, x: &'a i64) {
        self.p = x;
    }

    fn set_with(&mut self, m: &mut i64, x: &'a i64) {
        *m = *m + 1;
        self.p = x;
    }
}

fn make_r<'a>(x: &'a i64) -> R<'a> {
    R { p: x, n: 0 }
}

fn main() {
    let mut x1 = 8i64;
    let mut q4 = make_r(&x1);
    q4.set_with(&mut x1, q4.p);
}
