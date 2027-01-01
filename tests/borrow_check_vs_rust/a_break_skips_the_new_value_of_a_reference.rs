// The Rust twin of a_break_skips_the_new_value_of_a_reference.vx.
fn bump(m: &mut i64) {
    *m = *m + 1;
}

fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let y: i64 = 2;
    let mut r = &x;
    let mut i: i64 = 0;
    while i < k {
        bump(&mut x);
        if i == 3 {
            break;
        }
        r = &y;
        i = i + 1;
    }
    *r
}

fn main() {
    println!("{}", f(5));
}
