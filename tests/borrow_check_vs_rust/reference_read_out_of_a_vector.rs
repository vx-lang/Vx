// The Rust twin of reference_read_out_of_a_vector.vx.
struct R<'a> {
    p: &'a i64,
    n: i64,
}

fn first<'a, 'b>(a: &'a i64, b: &'b i64) -> &'a i64 {
    return a;
}

fn pick<'a>(c: bool, a: &'a i64, b: &'a i64) -> &'a i64 {
    if c {
        return a;
    }
    return b;
}

fn keep<'a>(out: &mut Vec<&'a i64>, x: &'a i64) {
    out.push(x);
}

fn main() {
    let mut x2 = 5i64;
    let mut w3 = Vec::<&i64>::new();
    let mut q6 = R { p: pick(x2 == 5i64, first(&x2, &x2), w3[0]), n: 4i64 };
    keep(&mut w3, &q6.n);
}
