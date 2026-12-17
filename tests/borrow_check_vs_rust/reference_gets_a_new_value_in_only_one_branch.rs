// The Rust twin of reference_gets_a_new_value_in_only_one_branch.vx.
fn bump(m: &mut i64) {
    *m = *m + 1;
}

fn f(c: bool) -> i64 {
    let mut x: i64 = 1;
    let y: i64 = 2;
    let mut r = &x;
    bump(&mut x);
    if c {
        r = &y;
    }
    *r
}

fn main() {
    println!("{}", f(true));
}
