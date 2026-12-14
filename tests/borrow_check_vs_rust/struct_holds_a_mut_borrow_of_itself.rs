// The Rust twin of struct_holds_a_mut_borrow_of_itself.vx.
struct M<'a> {
    m: &'a mut i64,
}

fn id_mut<'a>(a: &'a mut i64) -> &'a mut i64 {
    return a;
}

fn get_m<'a, 'b>(t: &'a mut M<'b>) -> &'a mut i64 {
    return t.m;
}

fn main() {
    let mut x2 = 0i64;
    let mut t8 = M { m: id_mut(&mut x2) };
    t8.m = get_m(&mut t8);
}
