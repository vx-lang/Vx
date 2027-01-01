// The Rust twin of a_branch_that_hides_the_assigned_reference_ends_its_borrow.vx.
fn pick(c: bool) -> i32 {
    let mut x = 1;
    let mut y = 2;
    let mut r = &mut x;
    r = if c {
        r
    } else {
        let r = 4;
        x = r;
        &mut y
    };
    *r = 9;
    x + y
}

fn main() {
    std::process::exit(pick(false));
}
