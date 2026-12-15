// The Rust twin of second_mut_borrow_while_a_shared_reborrow_is_used.vx.
struct M<'a> {
    m: &'a mut i64,
}

fn id_mut<'a>(a: &'a mut i64) -> &'a mut i64 {
    return a;
}

fn main() {
    let mut x1 = 9i64;
    let mut m3 = id_mut(&mut x1);
    let mut r5 = &*m3;
    let mut t6 = M { m: id_mut(&mut x1) };
    println!("{}", *r5);
}
