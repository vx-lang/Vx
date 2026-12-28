// The Rust twin of a_continue_skips_the_new_value_of_a_reference.vx.
fn bump(m: &mut i64) {
    *m = *m + 1;
}

fn f(k: i64) -> i64 {
    let mut x: i64 = 1;
    let y: i64 = 2;
    let mut sum: i64 = 0;
    let mut r = &x;
    let mut i: i64 = 0;
    while i < k {
        sum = sum + *r;
        bump(&mut x);
        i = i + 1;
        if i == 3 {
            continue;
        }
        r = &y;
    }
    sum
}

fn main() {
    println!("{}", f(5));
}
