// The Rust twin of borrow_self_as_mut_when_the_self_parameter_has_no_mut.vx.
struct Struct {
    n: i64,
}

impl Struct {
    fn bar(&mut self) {
        self.n = 1;
    }

    fn mtblref(&mut self) {
        (&mut self).bar();
    }
}

fn main() {
    let mut s = Struct { n: 0 };
    s.mtblref();
}
