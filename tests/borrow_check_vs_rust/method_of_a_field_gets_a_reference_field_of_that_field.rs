// The Rust twin of method_of_a_field_gets_a_reference_field_of_that_field.vx.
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

struct O<'a> {
    inner: R<'a>,
}

fn main() {
    let mut x1 = 8i64;
    let mut o = O { inner: make_r(&x1) };
    o.inner.set(o.inner.p);
}
