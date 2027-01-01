// The Rust twin of a_new_variable_with_the_same_name_hides_a_reference.vx.
fn bump(m: &mut i64) {
    *m = *m + 1;
}

fn f(c: bool) -> i64 {
    let mut x: i64 = 1;
    let y: i64 = 2;
    let r = &x;
    if c {
        bump(&mut x);
        let r = &y;
        println!("{}", *r);
    }
    *r
}

fn main() {
    println!("{}", f(true));
}
