// The Rust twin of assign_while_borrowed_after_an_early_return_in_an_if.vx.
fn foo(flag: bool) -> i64 {
    let mut x = 22i64;
    let y = &x;
    if flag {
        return x;
    }
    x += 1;
    println!("{}", *y);
    return 0;
}

fn main() {
    println!("{}", foo(false));
}
