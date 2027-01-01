// The Rust twin of reborrow_a_mut_reference_into_itself_while_an_older_reborrow_is_in_use.vx.
fn main() {
    let mut x = 1i64;
    let mut m = &mut x;
    let r2 = &mut *m;
    m = &mut *m;
    *r2 = 2;
    *m = 3;
}
