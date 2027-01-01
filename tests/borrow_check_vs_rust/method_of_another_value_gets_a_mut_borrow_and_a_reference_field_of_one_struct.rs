// The Rust twin of method_of_another_value_gets_a_mut_borrow_and_a_reference_field_of_one_struct.vx.
struct R<'a> {
    p: &'a i64,
    n: i64,
}

struct O {
    k: i64,
}

impl O {
    fn give(&self, r: &mut R, x: &i64) -> i64 {
        r.n = *x;
        self.k
    }
}

fn make_r<'a>(x: &'a i64) -> R<'a> {
    R { p: x, n: 0 }
}

fn main() {
    let x1 = 8i64;
    let o = O { k: 1 };
    let mut q4 = make_r(&x1);
    let z = o.give(&mut q4, q4.p);
    println!("{}", z);
}
