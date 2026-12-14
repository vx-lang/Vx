// The Rust twin of assign_while_borrowed_as_mut.vx.
struct M<'a> {
    m: &'a mut i64,
}

fn first<'a, 'b>(a: &'a i64, b: &'b i64) -> &'a i64 {
    return a;
}

fn main() {
    let mut x2 = 6i64;
    let mut t3 = M { m: &mut x2 };
    x2 = *first(&*t3.m, &*t3.m);
    println!("{}", *t3.m);
}
