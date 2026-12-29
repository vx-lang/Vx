// The Rust twin of loop_condition_reads_a_reference_after_the_body_changes_its_target.vx.
fn bump(m: &mut i64) {
    *m = *m - 1;
}

fn f() -> i64 {
    let mut x: i64 = 3;
    let mut r = &x;
    while *r > 0 {
        r = &x;
        bump(&mut x);
    }
    x
}

fn main() {
    println!("{}", f());
}
