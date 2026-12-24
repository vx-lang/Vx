// The Rust twin of mut_reference_gets_a_new_value_in_both_branches_while_a_reborrow_is_in_use.vx.
fn f(c: bool) -> i64 {
    let mut x1: i64 = 7;
    let mut x2: i64 = 1;
    let mut x3: i64 = 3;
    let mut m4 = &mut x2;
    let r5 = &*m4;
    if c {
        m4 = &mut x1;
    } else {
        m4 = &mut x3;
    }
    *m4 = 4;
    *r5
}

fn main() {
    println!("{}", f(true));
}
