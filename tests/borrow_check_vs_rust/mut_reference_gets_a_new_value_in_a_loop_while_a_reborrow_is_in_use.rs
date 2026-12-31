// The Rust twin of mut_reference_gets_a_new_value_in_a_loop_while_a_reborrow_is_in_use.vx.
fn f(k: i64) -> i64 {
    let mut x1: i64 = 7;
    let mut x2: i64 = 1;
    let mut sum: i64 = 0;
    let mut m4 = &mut x2;
    let mut i: i64 = 0;
    while i < k {
        let r5 = &*m4;
        m4 = &mut x1;
        *m4 = i;
        sum = sum + *r5;
        m4 = &mut x2;
        i = i + 1;
    }
    sum
}

fn main() {
    println!("{}", f(3));
}
