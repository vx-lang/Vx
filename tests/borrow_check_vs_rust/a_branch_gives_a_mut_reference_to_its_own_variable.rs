// The Rust twin of a_branch_gives_a_mut_reference_to_its_own_variable.vx.
fn main() {
    let mut w = 1i64;
    let y = if true {
        let mut z = 0i64;
        &mut z
    } else {
        &mut w
    };
    *y = 2;
    println!("{}", *y);
}
