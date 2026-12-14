// The Rust twin of read_the_variable_in_a_write_through_mut.vx.
fn id_mut<'a>(a: &'a mut i64) -> &'a mut i64 {
    return a;
}

fn main() {
    let mut x1 = 4i64;
    let mut m7 = id_mut(&mut x1);
    *m7 = x1;
}
