// The Rust twin of borrow_a_field_that_holds_a_mut_reference_after_moving_it.vx.
struct B<'a> {
    r: &'a mut i64,
}

struct A<'a> {
    a: i64,
    b: B<'a>,
}

fn take<'a>(b: B<'a>) -> &'a mut i64 {
    b.r
}

fn main() {
    let mut y = 1i64;
    let x = A { a: 1, b: B { r: &mut y } };
    let m = take(x.b);
    let p = &x.b;
    *m = 5;
    println!("{} {}", *p.r, x.a);
}
