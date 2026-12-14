// The Rust twin of read_while_a_shared_reborrow_of_mut_is_used.vx.
fn id_mut<'a>(a: &'a mut i64) -> &'a mut i64 {
    return a;
}

fn main() {
    let mut x2 = 3i64;
    let mut m5 = id_mut(&mut x2);
    let mut r6 = &*m5;
    println!("{}", x2);
    println!("{}", *r6);
}
