// The Rust twin of a_let_reuses_the_name_of_a_reference_that_is_no_longer_used.vx.
fn bump(x: &mut i64) -> i64 {
    *x = *x + 1;
    *x
}

fn main() {
    let mut x = 1i64;
    let r = &x;
    println!("{}", *r);
    let r = bump(&mut x);
    std::process::exit(r as i32);
}
